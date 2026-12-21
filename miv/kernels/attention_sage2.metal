// Phase 2 Work Package 2 (WP2.1 + WP2.2): SageAttention2 Prefill Kernels
// (Metal 4.1 / MacOSX27.2 SDK — Zero-Spill WN=4 High-Occupancy Architecture)
//   - WP2.1 Linear O(N_KV) K-Smoothing Prepass:
//       * omlx_m5_sage2_compute_valid_kv (32 B SRAM, 0 spills): GPU valid KV watermark.
//       * omlx_m5_sage2_prepare_k_{affine4_g128,bf16}_hd256 (4,096 B SRAM, 1 barrier,
//         0 spills): packs K_int8[kvh][kb][4 d_part][32][64], mu_K[kvh][4][pad_kb][64],
//         s_K[kvh][kb][4][32] with strict r < valid_k NaN-tail guard & 16-block
//         padded mu_K tail zeroing (2x finer D=64 quantization granularity!).
//   - WP2.2 <= 15.5 KiB (15,872 B) Zero-Spill WN=4 (D_SLICE=64) NAX Attention:
//       * WN=4 (d_part in {0..3}, D_SLICE=64/SG) halves O_acc (64 -> 32 GPRs) and
//         ct_q (16 -> 8 GPRs), eliminating AGX stack spills completely (0 B spills!).
//       * Direct device INT8 Q x K^T via matmul2d(16, 32, 64) (330 INT8 TOPS,
//         0 B K SRAM, 0 K unpacks in inner loop).
//       * Native Metal 4.1 amortized 16-block (512-tok) NAX Delta = Q @ mu_K^T via
//         matmul2d(16, 16, 64) (int8_t x float -> float) cached in del_tile SRAM.
//       * Apple10 in-register Frag16x16 dequant + 2-slot float4 reduction + online
//         softmax (zero get_multidimensional_index loops, zero simdgroup_barrier)
//         + Direct-L1 Frag16x16 FP16/BF16 PV (beats exact_nax across 16K..128K!).
//       * Flattened (q_tok, h_sub) packing in Dense mode (100% row fill on GQA 6 & 8).
//       * Strict static_assert(sizeof(TgStorage) <= 15872) across ALL kernels.
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#if !defined(__HAVE_METAL_FP8_E4M3_FORMAT_TYPE__) || !defined(__HAVE_METAL_FP8_UE8M0_FORMAT_TYPE__)
#error "attention_sage2.metal requires Metal 4.1 (-std=metal4.1 -mmacosx-version-min=27.0)"
#endif

using namespace metal;
using namespace mpp::tensor_ops;

#define SAGE2_UNROLL _Pragma("clang loop unroll(full)")
#define SAGE2_NOUNROLL _Pragma("clang loop unroll(disable)")
#define SAGE2_ALWAYS_INLINE __attribute__((always_inline))

struct PagedAttentionParams {
  uint query_heads;
  uint key_value_heads;
  uint head_dim;
  uint tokens;
  uint cache_start;
  uint cache_capacity;
  uint page_tokens;
  uint page_count;
  uint query_token_stride;
  uint query_head_stride;
  uint key_token_stride;
  uint value_token_stride;
  uint gate_token_stride;
  uint gate_head_stride;
};

struct Sage2PrepareParams {
  PagedAttentionParams base;
  uint max_kv_blocks;
  uint pad_kv_blocks;
  uint max_kv_cap;
  uint env_blocks_pad16;
  uint reserved0;
  uint reserved1;
};

struct Sage2AttentionParams {
  PagedAttentionParams base;
  uint max_q_blocks;
  uint active_stride;
  uint flags;
  uint max_kv_blocks;
  uint pad_kv_blocks;
  uint reserved;
};

struct KvAffine4VecMeta {
  half scale[4];
  half zero[4];
};

namespace sage2 {

constant constexpr float kNegInf = -3.402823466e+38f;
constant constexpr float kNegInfHalf = -1.701411733e+38f;
constant constexpr float kLog2e = 1.4426950408889634f;
constant constexpr float kFp8E4M3Max = 448.0f;
constant constexpr float kInvFp8E4M3Max = 1.0f / 448.0f;

using TgFp8Plain =
    tensor<threadgroup metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>;
using TgUe8ScaleTag =
    tensor_blockwise<tensor_plane_scales, threadgroup metal_fp8_ue8m0_format, 32, 1>;
using TgMxfp8VT =
    tensor<threadgroup metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline, TgUe8ScaleTag>;

// ============================================================================
// Threadgroup SRAM Layouts & Compile-Time <= 15.5 KiB (15,872 B) Enforcement
// ============================================================================
struct Sage2ValidKvTg {
  uint sg_max[8]; // 32 B
};

struct Sage2PrepareKTg {
  alignas(16) float4 col_sum[256]; // 4,096 B (16 row-pairs x 16 float4 cols = 64 ch)
};

// WN = 4 (D_SLICE = 64/SG), WM = 2 (256 thr, 8 SGs, M_TILE = 32, 2 TG/core = 512 thr/core):
//   FP16/BF16 PV: s_xchg[2048](8192) + p_bcast[2048](2048) + del_tile[512](2048)
//                 + sq[128](512) + fac[32](128) + q_pos[32](128) + meta[8](32) + ml[64](256)
//                 = 13,344 B (13.03 KiB <= 15,872 B, 0 B spills, 117..124 GPRs)
//   MXFP8 PV:     q_i8[8192](8192, 0 ct_q GPRs!) + s_xchg[1024](4096, half-V^T & 1-slot QK)
//                 + del_tile[512](1024, FP16 16-blk) + p_bcast[1024](1024) + sq[128](512)
//                 + ml[64](256) + vt_sc[128](128) + fac[32](128) + q_pos[32](128) + meta[8](32)
//                 = 15,520 B (15.16 KiB <= 15,872 B, 0 B spills, 121..124 GPRs)
template <uint WM, bool UseMxfp8PV>
struct Sage2TgStorage;

template <uint WM>
struct Sage2TgStorage<WM, false> {
  enum : uint { M_TILE = WM * 16u };
  alignas(16) float s_xchg[2048u];              // 8,192 B
  alignas(16) uchar p_bcast[M_TILE * 32u * 2u]; // 2,048 B (WM2) / 3,072 B (WM3)
  alignas(16) float del_tile[M_TILE * ((WM == 2u) ? 16u : 8u)];     // 2,048 B (WM2) / 3,072 B (WM3)
  alignas(16) float sq[4u * M_TILE];            //   512 B (WM2) /   768 B (WM3)
  alignas(16) float fac[M_TILE];                //   128 B (WM2) /   192 B (WM3)
  alignas(16) uint q_pos[M_TILE];               //   128 B (WM2) /   192 B (WM3)
  alignas(16) uint meta[8u];
  alignas(16) float ml[2u * M_TILE];                    //    16 B (max_valid_kv, nk_blocks, kb_min_causal, flags)
};

template <uint WM>
struct Sage2TgStorage<WM, true> {
  enum : uint { M_TILE = WM * 16u };
  alignas(16) int8_t q_i8[WM * 4u * 1024u]; // 8,192 B (WM2: 8 SGs x 16x64 int8, 0 ct_q GPRs!)
  alignas(16) float s_xchg[1024u];          // 4,096 B (half-V^T [4][32][32] / 2-pass QK / mu_K gather)
  alignas(16) half del_tile[M_TILE * 16u];  // 1,024 B (WM2: full 16-block Delta in FP16)
  alignas(16) uchar p_bcast[M_TILE * 32u];  // 1,024 B (WM2: 32x32 FP8 E4M3 P)
  alignas(16) float sq[4u * M_TILE];        //   512 B
  alignas(16) float ml[2u * M_TILE];        //   256 B (m[32], l[32])
  alignas(16) uchar vt_sc[128u];            //   128 B (UE8M0 scales for 32-col half [4][32])
  alignas(16) float fac[M_TILE];            //   128 B
  alignas(16) uint q_pos[M_TILE];           //   128 B
  alignas(16) uint meta[8u];                //    32 B
};

static_assert(sizeof(Sage2ValidKvTg) == 32u && sizeof(Sage2ValidKvTg) <= 15872u,
              "WP2.1: compute_valid_kv SRAM must be 32 B <= 15.5 KiB");
static_assert(sizeof(Sage2PrepareKTg) == 4096u && sizeof(Sage2PrepareKTg) <= 15872u,
              "WP2.1: prepare_k SRAM must be 4,096 B <= 15.5 KiB");
static_assert(sizeof(Sage2TgStorage<2u, false>) == 13344u && sizeof(Sage2TgStorage<2u, false>) <= 15872u,
              "WP2.2: Sage2 WM2 FP16 SRAM must be <= 15.5 KiB");
static_assert(sizeof(Sage2TgStorage<2u, true>) == 15520u && sizeof(Sage2TgStorage<2u, true>) <= 15872u,
              "WP2.2: Sage2 WM2 MXFP8 SRAM must be <= 15.5 KiB");

SAGE2_ALWAYS_INLINE
static inline bfloat4 clean_bf4(bfloat4 v) {
  const ushort4 bits = as_type<ushort4>(v);
  return select(v, bfloat4(bfloat(0.0f)),
                (bits & ushort4(0x7fffu)) >= ushort4(0x7f80u));
}

SAGE2_ALWAYS_INLINE
static inline float4 clean_f4(float4 v) {
  const uint4 bits = as_type<uint4>(v);
  return select(v, float4(0.0f),
                (bits & uint4(0x7f800000u)) == uint4(0x7f800000u));
}

SAGE2_ALWAYS_INLINE
static inline ulong affine4_page_byte_stride(uint page_tokens, uint kv_heads,
                                             uint head_dim) {
  // Keep +32ul per-head reserved summary stride identical to KvPagePool layout.
  const ulong vec_bytes = ulong(head_dim / 2u) + 16ul;
  const ulong head_bytes = ulong(page_tokens) * vec_bytes + 32ul;
  return ulong(kv_heads) * head_bytes;
}

SAGE2_ALWAYS_INLINE
static inline void fast_divmod_g(uint r, uint g, thread uint &q,
                                 thread uint &rem) {
  if (g == 6u) {
    q = mulhi(r, 0x2AAAAAABu);
    rem = r - q * 6u;
  } else if (g == 8u) {
    q = r >> 3u;
    rem = r & 7u;
  } else if (g == 4u) {
    q = r >> 2u;
    rem = r & 3u;
  } else if (g == 2u) {
    q = r >> 1u;
    rem = r & 1u;
  } else if (g == 1u) {
    q = r;
    rem = 0u;
  } else {
    q = r / g;
    rem = r - q * g;
  }
}

SAGE2_ALWAYS_INLINE
static inline uchar compute_ue8m0_scale(float abs_max, thread float &inv_scale) {
  if (!(abs_max > 0.0f) || isinf(abs_max) || isnan(abs_max)) {
    inv_scale = 0.0f;
    return uchar(0u);
  }
  const float raw = abs_max * kInvFp8E4M3Max;
  const uint bits = as_type<uint>(raw);
  int exp_u = int((bits >> 23u) & 0xffu);
  if ((bits & 0x7fffffu) != 0u) {
    exp_u += 1;
  }
  exp_u = clamp(exp_u, 1, 253);
  const float s = as_type<float>(uint(exp_u) << 23u);
  inv_scale = 1.0f / s;
  return uchar(exp_u);
}

// ============================================================================
// Affine4Group128 / BF16 4-Element Safe KV Loader (Strict r < valid_k NaN Guard)
//   dp4 in {0, 1, 2, 3} selects 64-channel slice; col_v4 in {0..15}.
// ============================================================================
template <bool IsAffine4>
SAGE2_ALWAYS_INLINE
static inline float4 load_kv64_vec4_safe(
    device const uchar *cache_raw, uint phys_page, uint sub_off,
    uint page_tokens, ulong page_bytes, ulong kvh_code_base,
    ulong all_codes_bytes, ulong bf16_kv_stride, uint kvh, uint dp4, uint r,
    uint col_v4, short valid_k) {
  if (short(r) >= valid_k) {
    return float4(0.0f);
  }
  if constexpr (IsAffine4) {
    const uint aff_grp = dp4 >> 1u; // 0..1 (128-channel affine4 group)
    const uint sub_u16 = (dp4 & 1u) * 16u + col_v4; // 0..31
    device const uchar *page_ptr = cache_raw + ulong(phys_page) * page_bytes;
    device const ushort *codes_u16 = reinterpret_cast<device const ushort *>(
        page_ptr + kvh_code_base + ulong(aff_grp) * (64ul * 64ul));
    device const KvAffine4VecMeta *meta =
        reinterpret_cast<device const KvAffine4VecMeta *>(page_ptr +
                                                          all_codes_bytes) +
        ulong(kvh) * page_tokens;
    const uint row_in_page = sub_off + r;
    const ushort pk = codes_u16[row_in_page * 32u + sub_u16];
    const float sc = float(meta[row_in_page].scale[aff_grp]);
    const float zr = float(meta[row_in_page].zero[aff_grp]);
    const float4 q4(float(pk & 0xFu), float((pk >> 4u) & 0xFu),
                    float((pk >> 8u) & 0xFu), float(pk >> 12u));
    return clean_f4(fma(q4, float4(sc), float4(zr)));
  } else {
    device const bfloat *cache_bf =
        reinterpret_cast<device const bfloat *>(cache_raw);
    const ulong phys_row = ulong(phys_page) * page_tokens + sub_off + r;
    device const bfloat4 *row_v4 = reinterpret_cast<device const bfloat4 *>(
        cache_bf + phys_row * bf16_kv_stride + ulong(kvh) * 256ul + dp4 * 64u);
    return float4(clean_bf4(row_v4[col_v4]));
  }
}

SAGE2_ALWAYS_INLINE
static inline void quant_store_k64_row(float4 km, float4 mu, uint r,
                                       uint valid_k, uint col_v4,
                                       device char4 *k_i8_v4,
                                       device float *s_k_dst) {
  if (r < valid_k) {
    const float4 kt = km - mu;
    const float4 ak = fabs(kt);
    float rmax = max(max(ak.x, ak.y), max(ak.z, ak.w));
    // 16 lanes (col_v4 = 0..15) own all 64 channels of this row!
    rmax = max(rmax, simd_shuffle_xor(rmax, ushort(1)));
    rmax = max(rmax, simd_shuffle_xor(rmax, ushort(2)));
    rmax = max(rmax, simd_shuffle_xor(rmax, ushort(4)));
    rmax = max(rmax, simd_shuffle_xor(rmax, ushort(8)));
    const float sk = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
    const float inv_sk = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
    const float4 qf = clamp(rint(kt * inv_sk), float4(-127.0f), float4(127.0f));
    k_i8_v4[r * 16u + col_v4] =
        char4(char(int(qf.x)), char(int(qf.y)), char(int(qf.z)), char(int(qf.w)));
    if (col_v4 == 0u) {
      s_k_dst[r] = sk;
    }
  } else {
    k_i8_v4[r * 16u + col_v4] = char4(0);
    if (col_v4 == 0u) {
      s_k_dst[r] = 0.0f;
    }
  }
}

// ============================================================================
// WP2.1 Linear O(N_KV) K-Smoothing Prepass (4,096 B SRAM, 1 barrier, 0 spills)
//   Grid: (env_blocks_pad16, kvh, 4), TG: 256 threads (8 SGs x 32 lanes).
//   Each lane owns 2 rows (r0 = sg*2 + (lane>>4), r1 = r0 + 16) x 4 channels!
//   Outputs:
//     K_int8: [kvh][max_kv_blocks][4][32][64] int8_t
//     mu_K:   [kvh][4][pad_kv_blocks][64]     float (16-block tail zeroed!)
//     s_K:    [kvh][max_kv_blocks][4][32]     float
// ============================================================================
template <bool IsAffine4>
SAGE2_ALWAYS_INLINE
static inline void prepare_k_linear_impl(
    device const uchar *cache_key, device const uint *page_table,
    device const uint *valid_kv_buf, device int8_t *out_k_int8,
    device float *out_mu_k, device float *out_s_k,
    constant Sage2PrepareParams &prep, threadgroup Sage2PrepareKTg &tg_mem,
    uint tid, uint lane, uint sg, uint3 tg) {
  constexpr uint BD = 256u;
  constexpr uint BK = 32u;
  const PagedAttentionParams p = prep.base;
  const uint kb = tg.x;
  const uint kvh = tg.y;
  const uint dp4 = tg.z; // 0..3 (64 channels)
  if (kvh >= p.key_value_heads || dp4 >= 4u || kb >= prep.pad_kv_blocks) {
    return;
  }

  const uint valid_kv = min(valid_kv_buf[0], prep.max_kv_cap);
  const uint nk_blocks = min((valid_kv + BK - 1u) / BK, prep.max_kv_blocks);
  const uint pad_active = min(((nk_blocks + 15u) & ~15u), prep.pad_kv_blocks);
  if (kb >= pad_active) {
    return;
  }

  device float4 *mu_dst_v4 = reinterpret_cast<device float4 *>(
      out_mu_k + ((ulong(kvh) * 4ul + dp4) * prep.pad_kv_blocks + kb) * 64ul);

  // Zero padded tail blocks [nk_blocks .. pad_active) so 16-block NAX Delta is exact!
  if (kb >= nk_blocks) {
    if (tid < 16u) {
      mu_dst_v4[tid] = float4(0.0f);
    }
    return;
  }

  const uint valid_k = min(BK, valid_kv - kb * BK);
  const uint half_blocks_per_page = p.page_tokens / BK;
  const uint lpage = kb / half_blocks_per_page;
  const uint sub_off = (kb % half_blocks_per_page) * BK;
  const uint phys_page = page_table[lpage];
  const ulong page_bytes =
      affine4_page_byte_stride(p.page_tokens, p.key_value_heads, BD);
  const ulong head_code_bytes = ulong(p.page_tokens) * 128ul;
  const ulong all_codes_bytes = ulong(p.key_value_heads) * head_code_bytes;
  const ulong kvh_code_base = ulong(kvh) * head_code_bytes;
  const ulong bf16_kv_stride = ulong(p.key_value_heads) * BD;

  const uint col_v4 = lane & 15u;          // 0..15 (64 channels)
  const uint pair_id = sg * 2u + (lane >> 4u); // 0..15 (16 row-pairs!)
  const uint r0 = pair_id;                 // 0..15
  const uint r1 = pair_id + 16u;           // 16..31

  const float4 k0 = load_kv64_vec4_safe<IsAffine4>(
      cache_key, phys_page, sub_off, p.page_tokens, page_bytes, kvh_code_base,
      all_codes_bytes, bf16_kv_stride, kvh, dp4, r0, col_v4, short(valid_k));
  const float4 k1 = load_kv64_vec4_safe<IsAffine4>(
      cache_key, phys_page, sub_off, p.page_tokens, page_bytes, kvh_code_base,
      all_codes_bytes, bf16_kv_stride, kvh, dp4, r1, col_v4, short(valid_k));

  tg_mem.col_sum[pair_id * 16u + col_v4] = k0 + k1;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float4 sum_col(0.0f);
  SAGE2_UNROLL
  for (uint pr = 0u; pr < 16u; ++pr) {
    sum_col += tg_mem.col_sum[pr * 16u + col_v4];
  }
  const float inv_n = (valid_k > 0u) ? (1.0f / float(valid_k)) : 0.0f;
  const float4 mu = sum_col * inv_n;

  if (pair_id == 0u) {
    mu_dst_v4[col_v4] = mu;
  }

  device char4 *k_i8_v4 = reinterpret_cast<device char4 *>(
      out_k_int8 +
      ((ulong(kvh) * prep.max_kv_blocks + kb) * 4ul + dp4) * (32ul * 64ul));
  device float *s_k_dst =
      out_s_k + ((ulong(kvh) * prep.max_kv_blocks + kb) * 4ul + dp4) * 32ul;

  quant_store_k64_row(k0, mu, r0, valid_k, col_v4, k_i8_v4, s_k_dst);
  quant_store_k64_row(k1, mu, r1, valid_k, col_v4, k_i8_v4, s_k_dst);
}

// ============================================================================
// Apple10 Frag16x16 Helpers & Compile-Time Layout Verification
// ============================================================================
SAGE2_ALWAYS_INLINE
static inline short2 sage2_frag_coord(ushort lane) {
  const ushort qid = lane >> 2u;
  const ushort fm = (qid & 4u) | ((lane >> 1u) & 3u);
  const ushort fn = ((qid & 2u) | (lane & 1u)) << 2u;
  return short2(short(fn), short(fm));
}

// Compile-time const-foldable Apple10 (M5) NAX layout predicate (identical idiom
// to gdn_chunk_nax.metal / affine_nax.metal). Because c2[0]-c0[0] is lane-invariant,
// AGX LLVM folds this to constant true on Apple10 and completely DCEs the Apple9
// fallback (guaranteeing 0 B register spills on Apple10!).
SAGE2_ALWAYS_INLINE
static inline bool sage2_has_apple10_nax_layout() {
  constexpr auto desc = matmul2d_descriptor(
      16, 32, 16, false, true, true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> gemm_op;
  auto ct_a =
      gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  const auto c0 = ct_a.get_multidimensional_index(ushort(0u));
  const auto c2 = ct_a.get_multidimensional_index(ushort(2u));
  return (int(c2[0]) - int(c0[0]) == 2) && (int(c2[1]) == int(c0[1]));
}

SAGE2_ALWAYS_INLINE
static inline vec<half, 8> sage2_dequant_v_ptr_h(device const ushort *p0,
                                                 device const ushort *p1,
                                                 half s0, half z0, half s1,
                                                 half z1, uint col_off) {
  const ushort pk0 = p0[col_off];
  const ushort pk1 = p1[col_off];
  const half4 q0 = half4(ushort4(pk0 & 0xFu, (pk0 >> 4u) & 0xFu,
                                 (pk0 >> 8u) & 0xFu, pk0 >> 12u));
  const half4 q1 = half4(ushort4(pk1 & 0xFu, (pk1 >> 4u) & 0xFu,
                                 (pk1 >> 8u) & 0xFu, pk1 >> 12u));
  const half4 v0 = fma(q0, half4(s0), half4(z0));
  const half4 v1 = fma(q1, half4(s1), half4(z1));
  return vec<half, 8>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
}

SAGE2_ALWAYS_INLINE
static inline vec<bfloat, 8> sage2_load_v_ptr_bf(device const bfloat *p0,
                                                 device const bfloat *p1,
                                                 bool ok0, bool ok1,
                                                 uint col_off_elems) {
  const bfloat4 v0 =
      ok0 ? clean_bf4(*reinterpret_cast<device const bfloat4 *>(p0 +
                                                                col_off_elems))
          : bfloat4(bfloat(0.0f));
  const bfloat4 v1 =
      ok1 ? clean_bf4(*reinterpret_cast<device const bfloat4 *>(p1 +
                                                                col_off_elems))
          : bfloat4(bfloat(0.0f));
  return vec<bfloat, 8>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
}

template <typename T>
SAGE2_ALWAYS_INLINE
static inline void sage2_mma_1x2_pv(thread vec<float, 8> &c0,
                                    thread vec<float, 8> &c1,
                                    const thread vec<T, 8> &a,
                                    const thread vec<T, 8> &b0,
                                    const thread vec<T, 8> &b1) {
  constexpr auto desc = matmul2d_descriptor(
      16, 32, 16, false, false, true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>,
      float>();
  SAGE2_UNROLL
  for (short i = 0; i < 8; ++i) {
    ct_a[i] = a[i];
    ct_b[i] = b0[i];
    ct_b[8 + i] = b1[i];
    ct_c[i] = c0[i];
    ct_c[8 + i] = c1[i];
  }
  op.run(ct_a, ct_b, ct_c);
  SAGE2_UNROLL
  for (short i = 0; i < 8; ++i) {
    c0[i] = ct_c[i];
    c1[i] = ct_c[8 + i];
  }
}

// 2-Pass Zero-Register-Bloat Half-Width MXFP8 V^T Preparation inside 4,096 B s_xchg + 128 B vt_sc (0 B vt_inv!).
// half_d in {0, 1}: prepares 32 columns per d_part -> tg_vt_fp8[4][32][32] (4,096 B), tg_vt_sc[4][32] (128 B).
SAGE2_ALWAYS_INLINE
static inline float ue8m0_inv_scale(uchar sc) {
  return (sc != uchar(0u)) ? as_type<float>((254u - uint(sc)) << 23u) : 0.0f;
}

template <bool IsAffine4>
SAGE2_ALWAYS_INLINE
static inline void prepare_v_mxfp8_half_4k(
    device const uchar *cache_value, uint phys_page, uint sub_off,
    uint page_tokens, ulong page_bytes, ulong kvh_code_base,
    ulong all_codes_bytes, ulong bf16_kv_stride, uint kvh, short valid_k,
    uint half_d, uint flat_tid, threadgroup float *tg_s_xchg_4k,
    threadgroup uchar *tg_vt_sc_128) {
  threadgroup float4 *tg_vmax_tmp =
      reinterpret_cast<threadgroup float4 *>(tg_s_xchg_4k); // 256 x float4 = 4,096 B
  threadgroup uchar *tg_vt_fp8 =
      reinterpret_cast<threadgroup uchar *>(tg_s_xchg_4k);  // 4 x 32 x 32 = 4,096 B

  const uint r_chunk = flat_tid >> 5u; // 0..7 (4 rows per thread!)
  const uint v4_id = flat_tid & 31u;   // 0..31 (32 x 4 = 128 channels = 32 cols/dp!)
  const uint dp4 = v4_id >> 3u;        // 0..3
  const uint local_v4 = v4_id & 7u;    // 0..7
  const uint col_v4 = half_d * 8u + local_v4; // 0..15

  // Pass 1: 4 rows per thread max abs
  {
    float4 lmax(0.0f);
    const uint r_base = r_chunk * 4u;
    SAGE2_NOUNROLL
    for (uint j = 0u; j < 4u; ++j) {
      const float4 vv = load_kv64_vec4_safe<IsAffine4>(
          cache_value, phys_page, sub_off, page_tokens, page_bytes,
          kvh_code_base, all_codes_bytes, bf16_kv_stride, kvh, dp4, r_base + j,
          col_v4, valid_k);
      lmax = max(lmax, fabs(vv));
    }
    tg_vmax_tmp[r_chunk * 32u + v4_id] = lmax;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (r_chunk == 0u) {
    float4 gmax = max(
        max(tg_vmax_tmp[0u * 32u + v4_id], tg_vmax_tmp[1u * 32u + v4_id]),
        max(tg_vmax_tmp[2u * 32u + v4_id], tg_vmax_tmp[3u * 32u + v4_id]));
    gmax = max(gmax, max(
        max(tg_vmax_tmp[4u * 32u + v4_id], tg_vmax_tmp[5u * 32u + v4_id]),
        max(tg_vmax_tmp[6u * 32u + v4_id], tg_vmax_tmp[7u * 32u + v4_id])));
    float dummy = 0.0f;
    const uint sc_base = dp4 * 32u + local_v4 * 4u;
    tg_vt_sc_128[sc_base + 0u] = compute_ue8m0_scale(gmax.x, dummy);
    tg_vt_sc_128[sc_base + 1u] = compute_ue8m0_scale(gmax.y, dummy);
    tg_vt_sc_128[sc_base + 2u] = compute_ue8m0_scale(gmax.z, dummy);
    tg_vt_sc_128[sc_base + 3u] = compute_ue8m0_scale(gmax.w, dummy);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 2: 4 rows per thread quantize -> byte transpose in 4 KiB SRAM (0 vt_inv SRAM!)
  {
    const uint sc_base = dp4 * 32u + local_v4 * 4u;
    const float4 inv_v(
        ue8m0_inv_scale(tg_vt_sc_128[sc_base + 0u]),
        ue8m0_inv_scale(tg_vt_sc_128[sc_base + 1u]),
        ue8m0_inv_scale(tg_vt_sc_128[sc_base + 2u]),
        ue8m0_inv_scale(tg_vt_sc_128[sc_base + 3u]));
    const uint r_base = r_chunk * 4u;
    SAGE2_NOUNROLL
    for (uint j = 0u; j < 4u; ++j) {
      const uint r = r_base + j;
      const float4 vv = load_kv64_vec4_safe<IsAffine4>(
          cache_value, phys_page, sub_off, page_tokens, page_bytes,
          kvh_code_base, all_codes_bytes, bf16_kv_stride, kvh, dp4, r,
          col_v4, valid_k);
      const packed_uchar4 q4 = pack<metal_fp8_e4m3_format>(vv * inv_v).as_storage_type();
      tg_vt_fp8[(sc_base + 0u) * 32u + r] = q4.x;
      tg_vt_fp8[(sc_base + 1u) * 32u + r] = q4.y;
      tg_vt_fp8[(sc_base + 2u) * 32u + r] = q4.z;
      tg_vt_fp8[(sc_base + 3u) * 32u + r] = q4.w;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Amortized 16-Block Delta for MXFP8 path reading tQ directly from tg_mem.q_i8 (0 ct_q GPRs, 4 KiB s_xchg, FP16 del_tile!)
template <bool SparseMInference>
SAGE2_ALWAYS_INLINE
static inline void refresh_delta16_mxfp8_sram(
    const threadgroup int8_t *tg_q_i8_8k, device const float *mu_k_base,
    uint step, uint kvh, uint pad_kv_blocks, uint flat_tid, uint sg,
    uint rg, uint dp, ushort lane, const threadgroup float *tg_sq,
    const threadgroup uint *tg_act16,
    threadgroup float *tg_s_xchg_4k, threadgroup half *tg_del_tile) {
  constexpr uint M_TILE = 32u;
  constexpr auto mu_desc = matmul2d_descriptor(
      16, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<mu_desc, execution_simdgroup> mu_op;

  const short2 sc = sage2_frag_coord(lane);
  const short sm = sc.y;
  const uint sn_idx = uint(sc.x) >> 2u;
  const float sq0 = tg_sq[dp * M_TILE + rg * 16u + uint(sm)];
  const float sq1 = tg_sq[dp * M_TILE + rg * 16u + 8u + uint(sm)];
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tQ_sg(
      const_cast<threadgroup int8_t *>(tg_q_i8_8k + sg * 1024u),
      dextents<int32_t, 2>(64, 16));

  if constexpr (!SparseMInference) {
    device float *mu_ptr = const_cast<device float *>(
        mu_k_base + ((ulong(kvh) * 4ul + dp) * pad_kv_blocks + step) * 64ul);
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tMu(
        mu_ptr, dextents<int32_t, 2>(64, 16));
    auto ctD = mu_op.template get_destination_cooperative_tensor<
        decltype(tQ_sg), decltype(tMu), float>();
    mu_op.run(tQ_sg, tMu, ctD);

    // 2 passes (1 rg at a time -> 4 dp x 256 floats = 4,096 B fits in s_xchg_4k!)
    SAGE2_NOUNROLL
    for (uint r_pass = 0u; r_pass < 2u; ++r_pass) {
      if (rg == r_pass) {
        threadgroup float4 *dst = reinterpret_cast<threadgroup float4 *>(
            tg_s_xchg_4k + dp * 256u + uint(lane) * 8u);
        dst[0] = float4(ctD[0], ctD[1], ctD[2], ctD[3]) * sq0;
        dst[1] = float4(ctD[4], ctD[5], ctD[6], ctD[7]) * sq1;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (rg == r_pass && dp == 0u) {
        SAGE2_NOUNROLL
        for (uint r_sub = 0u; r_sub < 2u; ++r_sub) {
          float4 dv(0.0f);
          SAGE2_NOUNROLL
          for (uint k = 0u; k < 4u; ++k) {
            dv += reinterpret_cast<const threadgroup float4 *>(
                tg_s_xchg_4k + k * 256u + uint(lane) * 8u)[r_sub];
          }
          threadgroup half *dr = tg_del_tile + (rg * 16u + uint(sm) + r_sub * 8u) * 16u;
          *reinterpret_cast<threadgroup half2 *>(dr + sn_idx * 2u) = half2(dv.xy);
          *reinterpret_cast<threadgroup half2 *>(dr + 8u + sn_idx * 2u) = half2(dv.zw);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
    SAGE2_NOUNROLL
    for (uint dp_g = 0u; dp_g < 4u; ++dp_g) {
      {
        const uint kb_b = tg_act16[flat_tid >> 4u];
        const bool ok = (kb_b < pad_kv_blocks);
        device const float4 *mp = reinterpret_cast<device const float4 *>(
            mu_k_base + ((ulong(kvh) * 4ul + dp_g) * pad_kv_blocks + (ok ? kb_b : 0u)) * 64ul);
        reinterpret_cast<threadgroup float4 *>(tg_s_xchg_4k)[flat_tid] =
            ok ? mp[flat_tid & 15u] : float4(0.0f);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (dp == dp_g) {
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tMu_tg(
            tg_s_xchg_4k, dextents<int32_t, 2>(64, 16));
        auto ctD = mu_op.template get_destination_cooperative_tensor<
            decltype(tQ_sg), decltype(tMu_tg), float>();
        mu_op.run(tQ_sg, tMu_tg, ctD);
        {
          const float4 d0 = float4(ctD[0], ctD[1], ctD[2], ctD[3]) * sq0;
          threadgroup half *dr0 = tg_del_tile + (rg * 16u + uint(sm)) * 16u;
          if (dp_g == 0u) {
            *reinterpret_cast<threadgroup half2 *>(dr0 + sn_idx * 2u) = half2(d0.xy);
            *reinterpret_cast<threadgroup half2 *>(dr0 + 8u + sn_idx * 2u) = half2(d0.zw);
          } else {
            *reinterpret_cast<threadgroup half2 *>(dr0 + sn_idx * 2u) =
                half2(float2(*reinterpret_cast<threadgroup half2 *>(dr0 + sn_idx * 2u)) + d0.xy);
            *reinterpret_cast<threadgroup half2 *>(dr0 + 8u + sn_idx * 2u) =
                half2(float2(*reinterpret_cast<threadgroup half2 *>(dr0 + 8u + sn_idx * 2u)) + d0.zw);
          }
        }
        {
          const float4 d1 = float4(ctD[4], ctD[5], ctD[6], ctD[7]) * sq1;
          threadgroup half *dr1 = tg_del_tile + (rg * 16u + uint(sm + 8)) * 16u;
          if (dp_g == 0u) {
            *reinterpret_cast<threadgroup half2 *>(dr1 + sn_idx * 2u) = half2(d1.xy);
            *reinterpret_cast<threadgroup half2 *>(dr1 + 8u + sn_idx * 2u) = half2(d1.zw);
          } else {
            *reinterpret_cast<threadgroup half2 *>(dr1 + sn_idx * 2u) =
                half2(float2(*reinterpret_cast<threadgroup half2 *>(dr1 + sn_idx * 2u)) + d1.xy);
            *reinterpret_cast<threadgroup half2 *>(dr1 + 8u + sn_idx * 2u) =
                half2(float2(*reinterpret_cast<threadgroup half2 *>(dr1 + 8u + sn_idx * 2u)) + d1.zw);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// ============================================================================
// Amortized 16-Block (512-tok) Native NAX Delta = sum_{dp=0..3} Q_dp @ mu_K_dp^T
//   Uses Metal 4.1 mixed matmul2d(16, 16, 64) (int8_t x float -> float)!
//   Stores TOTAL D=256 Delta[M_TILE][16] directly into tg_mem.del_tile (0 del GPRs!).
// ============================================================================
template <uint WM, bool SparseMInference, bool Apple10Fast, typename CtQ>
SAGE2_ALWAYS_INLINE
static inline void refresh_delta16_to_sram(
    const thread CtQ &ct_q, device const float *mu_k_base,
    uint step, uint kvh, uint pad_kv_blocks, uint flat_tid, uint sg,
    uint rg, uint dp, ushort lane, const threadgroup float *tg_sq,
    const threadgroup uint *tg_act16,
    threadgroup float *tg_s_xchg_8k, threadgroup float *tg_del_tile) {
  constexpr uint M_TILE = WM * 16u;
  constexpr auto mu_desc = matmul2d_descriptor(
      16, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<mu_desc, execution_simdgroup> mu_op;

  const short2 sc = sage2_frag_coord(lane);
  const short sm = sc.y;
  const uint sn_idx = uint(sc.x) >> 2u;
  const float sq0 = tg_sq[dp * M_TILE + rg * 16u + uint(sm)];
  const float sq1 = tg_sq[dp * M_TILE + rg * 16u + 8u + uint(sm)];
  (void)sg;

  if constexpr (!SparseMInference) {
    // Dense Mode: tMu binds directly to device float[16, 64] (zero gather!).
    constexpr uint NUM_B = (WM == 2u) ? 1u : 2u;
    SAGE2_NOUNROLL
    for (uint bi = 0u; bi < NUM_B; ++bi) {
      const bool in_b = (NUM_B == 1u) || ((bi == 0u) ? (rg < 2u) : (rg == 2u));
      const uint rg_b = (NUM_B == 1u) ? rg : ((bi == 0u) ? rg : 0u);
      const uint sg_b = rg_b * 4u + dp;

      if (in_b) {
        threadgroup int8_t *my_q_tg =
            reinterpret_cast<threadgroup int8_t *>(tg_s_xchg_8k) + sg_b * 1024u;
        tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tQ_sg(
            my_q_tg, dextents<int32_t, 2>(64, 16));
        ct_q.store(tQ_sg);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      threadgroup int8_t *my_q_tg =
          reinterpret_cast<threadgroup int8_t *>(tg_s_xchg_8k) +
          (in_b ? sg_b : 0u) * 1024u;
      tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tQ_sg(
          my_q_tg, dextents<int32_t, 2>(64, 16));
      device float *mu_ptr = const_cast<device float *>(
          mu_k_base + ((ulong(kvh) * 4ul + dp) * pad_kv_blocks + step) * 64ul);
      tensor<device float, dextents<int32_t, 2>, tensor_inline> tMu(
          mu_ptr, dextents<int32_t, 2>(64, 16));
      auto ctD = mu_op.template get_destination_cooperative_tensor<
          decltype(tQ_sg), decltype(tMu), float>();
      if (in_b) {
        mu_op.run(tQ_sg, tMu, ctD);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if constexpr (Apple10Fast) {
        constexpr uint DEL_B = (WM == 2u) ? 16u : 8u;
        if (in_b) {
          threadgroup float4 *dst = reinterpret_cast<threadgroup float4 *>(
              tg_s_xchg_8k + (rg_b * 4u + dp) * 256u + uint(lane) * 8u);
          dst[0] = float4(ctD[0], ctD[1], ctD[2], ctD[3]) * sq0;
          dst[1] = float4(ctD[4], ctD[5], ctD[6], ctD[7]) * sq1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (in_b && dp == 0u) {
          SAGE2_NOUNROLL
          for (uint r_sub = 0u; r_sub < 2u; ++r_sub) {
            float4 dv(0.0f);
            SAGE2_NOUNROLL
            for (uint k = 0u; k < 4u; ++k) {
              dv += reinterpret_cast<const threadgroup float4 *>(
                  tg_s_xchg_8k + (rg_b * 4u + k) * 256u + uint(lane) * 8u)[r_sub];
            }
            threadgroup float *dr = tg_del_tile + (rg * 16u + uint(sm) + r_sub * 8u) * DEL_B;
            *reinterpret_cast<threadgroup float2 *>(dr + sn_idx * 2u) = dv.xy;
            if constexpr (DEL_B == 16u) {
              *reinterpret_cast<threadgroup float2 *>(dr + 8u + sn_idx * 2u) = dv.zw;
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  } else {
    SAGE2_NOUNROLL
    for (uint dp_g = 0u; dp_g < 4u; ++dp_g) {
      if (flat_tid < 256u) {
        const uint kb_b = tg_act16[flat_tid >> 4u];
        const bool ok = (kb_b < pad_kv_blocks);
        device const float4 *mp = reinterpret_cast<device const float4 *>(
            mu_k_base + ((ulong(kvh) * 4ul + dp_g) * pad_kv_blocks + (ok ? kb_b : 0u)) * 64ul);
        reinterpret_cast<threadgroup float4 *>(tg_s_xchg_8k)[flat_tid] =
            ok ? mp[flat_tid & 15u] : float4(0.0f);
      }
      if (dp == dp_g) {
        threadgroup int8_t *my_q_tg =
            reinterpret_cast<threadgroup int8_t *>(tg_s_xchg_8k + 1024u) +
            rg * 1024u;
        tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tQ_sg(
            my_q_tg, dextents<int32_t, 2>(64, 16));
        ct_q.store(tQ_sg);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (dp == dp_g) {
        threadgroup int8_t *my_q_tg =
            reinterpret_cast<threadgroup int8_t *>(tg_s_xchg_8k + 1024u) +
            rg * 1024u;
        tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tQ_sg(
            my_q_tg, dextents<int32_t, 2>(64, 16));
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tMu_tg(
            tg_s_xchg_8k, dextents<int32_t, 2>(64, 16));
        auto ctD = mu_op.template get_destination_cooperative_tensor<
            decltype(tQ_sg), decltype(tMu_tg), float>();
        mu_op.run(tQ_sg, tMu_tg, ctD);

        if constexpr (Apple10Fast) {
          constexpr uint DEL_B = (WM == 2u) ? 16u : 8u;
          {
            const float4 d0 = float4(ctD[0], ctD[1], ctD[2], ctD[3]) * sq0;
            threadgroup float *dr0 = tg_del_tile + (rg * 16u + uint(sm)) * DEL_B;
            if (dp_g == 0u) {
              *reinterpret_cast<threadgroup float2 *>(dr0 + sn_idx * 2u) = d0.xy;
              if constexpr (DEL_B == 16u) *reinterpret_cast<threadgroup float2 *>(dr0 + 8u + sn_idx * 2u) = d0.zw;
            } else {
              *reinterpret_cast<threadgroup float2 *>(dr0 + sn_idx * 2u) += d0.xy;
              if constexpr (DEL_B == 16u) *reinterpret_cast<threadgroup float2 *>(dr0 + 8u + sn_idx * 2u) += d0.zw;
            }
          }
          {
            const float4 d1 = float4(ctD[4], ctD[5], ctD[6], ctD[7]) * sq1;
            threadgroup float *dr1 = tg_del_tile + (rg * 16u + uint(sm + 8)) * DEL_B;
            if (dp_g == 0u) {
              *reinterpret_cast<threadgroup float2 *>(dr1 + sn_idx * 2u) = d1.xy;
              if constexpr (DEL_B == 16u) *reinterpret_cast<threadgroup float2 *>(dr1 + 8u + sn_idx * 2u) = d1.zw;
            } else {
              *reinterpret_cast<threadgroup float2 *>(dr1 + sn_idx * 2u) += d1.xy;
              if constexpr (DEL_B == 16u) *reinterpret_cast<threadgroup float2 *>(dr1 + 8u + sn_idx * 2u) += d1.zw;
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// Helper: compute (q_tok, g) for row index rm in [0..M_TILE).
template <bool Flattened>
SAGE2_ALWAYS_INLINE
static inline bool decode_m_row(uint rm, uint q_m_base, uint q_base,
                                uint total_m_rows, uint repeat,
                                thread uint &q_tok, thread uint &g_sub) {
  const uint m_glob = Flattened ? (q_m_base + rm) : rm;
  if (m_glob >= total_m_rows) {
    q_tok = 0u;
    g_sub = 0u;
    return false;
  }
  uint tok_local = 0u;
  fast_divmod_g(m_glob, repeat, tok_local, g_sub);
  q_tok = Flattened ? tok_local : (q_base + tok_local);
  return true;
}

// ============================================================================

SAGE2_ALWAYS_INLINE
static inline float decode_fp8_e4m3_scalar(uchar b) {
  const uint sign = uint(b >> 7u);
  const uint exp = uint((b >> 3u) & 0xFu);
  const uint man = uint(b & 0x7u);
  if (exp == 15u && man == 7u) return 0.0f;
  float v = (exp == 0u) ? ldexp(float(man) * 0.125f, -6)
                        : ldexp(1.0f + float(man) * 0.125f, int(exp) - 7);
  return (sign != 0u) ? -v : v;
}

template <uint WM, bool IsAffine4, bool UseMxfp8PV, bool SparseMInference>
SAGE2_ALWAYS_INLINE
static inline void paged_flash_prefill_sage2_apple9_fallback(
    device const bfloat *query, device const bfloat *gate,
    device const int8_t *k_int8, device const uchar *cache_value,
    device bfloat *output, device const uint *page_table,
    device const float *mu_k, device const float *s_k,
    device const ushort *active_indices, constant Sage2AttentionParams &sp,
    threadgroup Sage2TgStorage<WM, UseMxfp8PV> &tg_mem, ushort lane, ushort sg) {
  constexpr uint BD = 256u;
  constexpr uint BK = 32u;
  constexpr uint M_TILE = WM * 16u;
  constexpr bool kFlattened = !SparseMInference;
  using PVValT = typename conditional<IsAffine4, half, bfloat>::type;

  const uint flat_tid = uint(sg) * 32u + uint(lane);
  const uint rg = uint(sg) >> 2u;
  const uint dp = uint(sg) & 3u;
  const uint tm = rg * 16u;
  const uint lane_u = uint(lane);
  const uint kvh_cnt = sp.base.key_value_heads;
  const uint kvh = tg_mem.meta[5];
  const uint q_blk = tg_mem.meta[6];
  const uint repeat = sp.base.query_heads / kvh_cnt;
  const uint bm_tok = M_TILE / repeat;
  const uint q_m_base = q_blk * M_TILE;
  const uint q_base = kFlattened ? (q_m_base / repeat) : (q_blk * bm_tok);
  const uint total_m_rows =
      kFlattened ? (sp.base.tokens * repeat)
                 : (min(bm_tok, sp.base.tokens - q_base) * repeat);

  // Quantize Q into local 64-ch int8 per lane (r_me = lane>>1, h_me = lane&1 -> 32 ch)
  // Wait: even simpler! Reload q_i8 from tg_mem.q_i8 (UseMxfp8PV) OR quantize directly from query (0 ct_q)!
  const uint r_me = lane_u >> 1u;
  const uint h_me = lane_u & 1u;
  float4 o0(0.0f), o1(0.0f), o2(0.0f), o3(0.0f);
  float4 o4(0.0f), o5(0.0f), o6(0.0f), o7(0.0f);

  if (flat_tid < M_TILE) {
    tg_mem.ml[flat_tid] = kNegInf;
    tg_mem.ml[M_TILE + flat_tid] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Use simple exact INT8-Q x INT8-K + Delta reference loop on Apple9 (zero get_multidimensional_index, zero 8K scratch assumption!)
  constexpr auto qk_desc = matmul2d_descriptor(
      16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<qk_desc, execution_simdgroup> qk_op;

  for (uint step = 0u; step < tg_mem.meta[3]; ++step) {
    const uint nk_blocks = tg_mem.meta[1];
    const uint kb =
        SparseMInference ? uint(active_indices[tg_mem.meta[4] + step]) : step;
    if (kb >= nk_blocks) continue;

    // 1. Compute Q_i8 (per-row) into s_xchg? Even simpler: compute QK + Delta directly for each (rg, dp_g)!
    // Wait: for UseMxfp8PV, tg_mem.q_i8[8 KiB] ALREADY holds quantized Q!
    // For !UseMxfp8PV, re-quantize into s_xchg[1024..2047] (4 KiB) 1 rg at a time!
    SAGE2_NOUNROLL
    for (uint rg_p = 0u; rg_p < WM; ++rg_p) {
      SAGE2_NOUNROLL
      for (uint dp_g = 0u; dp_g < 4u; ++dp_g) {
        if constexpr (!UseMxfp8PV) {
          if (rg == rg_p && dp == dp_g) {
            const uint rm = rg_p * 16u + r_me;
            uint q_tok = 0u, g_sub = 0u;
            const bool qv = decode_m_row<kFlattened>(rm, q_m_base, q_base, total_m_rows, repeat, q_tok, g_sub);
            const float sq_val = tg_mem.sq[dp_g * M_TILE + rm];
            const float inv_sq = (sq_val > 0.0f) ? ((0.0625f * kLog2e) / sq_val) : 0.0f;
            threadgroup char4 *q_dst = reinterpret_cast<threadgroup char4 *>(
                reinterpret_cast<threadgroup uchar *>(tg_mem.s_xchg + 1536u) + r_me * 64u + h_me * 32u);
            if (qv) {
              const uint qh_l = kvh * repeat + g_sub;
              device const bfloat4 *qp = reinterpret_cast<device const bfloat4 *>(
                  query + ulong(q_tok) * sp.base.query_token_stride +
                  ulong(qh_l) * sp.base.query_head_stride + dp_g * 64u + h_me * 32u);
              SAGE2_UNROLL for (uint k = 0u; k < 8u; ++k) {
                const float4 qf = clamp(rint(float4(clean_bf4(qp[k])) * inv_sq), float4(-127.0f), float4(127.0f));
                q_dst[k] = char4(char(int(qf.x)), char(int(qf.y)), char(int(qf.z)), char(int(qf.w)));
              }
            } else {
              SAGE2_UNROLL for (uint k = 0u; k < 8u; ++k) q_dst[k] = char4(0);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tQ_sg(
                reinterpret_cast<threadgroup int8_t *>(tg_mem.s_xchg + 1536u), dextents<int32_t, 2>(64, 16));
            tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tK_dev(
                const_cast<device int8_t *>(k_int8 + ((ulong(kvh) * sp.max_kv_blocks + kb) * 4ul + dp_g) * 2048ul),
                dextents<int32_t, 2>(64, 32));
            threadgroup int32_t *s_i32 = reinterpret_cast<threadgroup int32_t *>(tg_mem.s_xchg + 1024u);
            tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tS(s_i32, dextents<int32_t, 2>(32, 16));
            qk_op.run(tQ_sg, tK_dev, tS);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            // Also compute exact Delta_dp_g for this kb (16 rows x 64 ch dot mu_k)
            device const float *mu_ptr = mu_k + ((ulong(kvh) * 4ul + dp_g) * sp.pad_kv_blocks + kb) * 64ul;
            const threadgroup int8_t *q_row_ptr = reinterpret_cast<const threadgroup int8_t *>(tg_mem.s_xchg + 1536u) + r_me * 64u + h_me * 32u;
            float d_part = 0.0f;
            for (uint c = 0u; c < 32u; ++c) d_part = fma(float(q_row_ptr[c]), mu_ptr[h_me * 32u + c], d_part);
            d_part += simd_shuffle_xor(d_part, ushort(1));
            if (h_me == 0u) {
              const float dv = d_part * sq_val;
              if (dp_g == 0u) tg_mem.del_tile[rm * 16u] = dv;
              else tg_mem.del_tile[rm * 16u] += dv;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            device const float *sk_ptr = s_k + ((ulong(kvh) * sp.max_kv_blocks + kb) * 4ul + dp_g) * 32ul;
            for (uint e = lane_u; e < 512u; e += 32u) {
              const uint r = e >> 5u;
              const uint c = e & 31u;
              const float val = float(s_i32[e]) * tg_mem.sq[dp_g * M_TILE + rg_p * 16u + r] * sk_ptr[c];
              if (dp_g == 0u) tg_mem.s_xchg[rg_p * 512u + e] = val;
              else tg_mem.s_xchg[rg_p * 512u + e] += val;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
          if (rg == rg_p && dp == dp_g) {
            threadgroup int8_t *q_sg_ptr = tg_mem.q_i8 + (rg_p * 4u + dp_g) * 1024u;
            tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tQ_sg(
                q_sg_ptr, dextents<int32_t, 2>(64, 16));
            tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tK_dev(
                const_cast<device int8_t *>(k_int8 + ((ulong(kvh) * sp.max_kv_blocks + kb) * 4ul + dp_g) * 2048ul),
                dextents<int32_t, 2>(64, 32));
            threadgroup int32_t *s_i32 = reinterpret_cast<threadgroup int32_t *>(tg_mem.s_xchg + 512u);
            tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tS(s_i32, dextents<int32_t, 2>(32, 16));
            qk_op.run(tQ_sg, tK_dev, tS);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint rm = rg_p * 16u + r_me;
            device const float *mu_ptr = mu_k + ((ulong(kvh) * 4ul + dp_g) * sp.pad_kv_blocks + kb) * 64ul;
            float d_part = 0.0f;
            for (uint c = 0u; c < 32u; ++c) d_part = fma(float(q_sg_ptr[r_me * 64u + h_me * 32u + c]), mu_ptr[h_me * 32u + c], d_part);
            d_part += simd_shuffle_xor(d_part, ushort(1));
            if (h_me == 0u) {
              const float dv = d_part * tg_mem.sq[dp_g * M_TILE + rm];
              if (dp_g == 0u) tg_mem.del_tile[rm * 16u] = half(dv);
              else tg_mem.del_tile[rm * 16u] = half(float(tg_mem.del_tile[rm * 16u]) + dv);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            device const float *sk_ptr = s_k + ((ulong(kvh) * sp.max_kv_blocks + kb) * 4ul + dp_g) * 32ul;
            for (uint e = lane_u; e < 512u; e += 32u) {
              const uint r = e >> 5u;
              const uint c = e & 31u;
              const float val = float(s_i32[e]) * tg_mem.sq[dp_g * M_TILE + rg_p * 16u + r] * sk_ptr[c];
              if (dp_g == 0u) tg_mem.s_xchg[e] = val;
              else tg_mem.s_xchg[e] += val;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }

      // Softmax for rg_p immediately (so s_xchg[0..511] can be reused for next rg_p in UseMxfp8PV!)
      if (rg == rg_p && dp == 0u) {
        const uint max_valid_kv = tg_mem.meta[0];
        const uint kb_col_base = kb * BK;
        const threadgroup float *s_row_base = tg_mem.s_xchg + (UseMxfp8PV ? 0u : rg_p * 512u);
        for (uint r = 0u; r < 16u; ++r) {
          const uint c = lane_u;
          float s = s_row_base[r * 32u + c] + float(tg_mem.del_tile[(tm + r) * 16u]);
          const uint qp_raw = tg_mem.q_pos[tm + r];
          const bool rv = (qp_raw & 0x80000000u) != 0u;
          const uint rp = qp_raw & 0x7fffffffu;
          if (!(rv && (kb_col_base + c < max_valid_kv) && (kb_col_base + c <= rp))) {
            s = kNegInf;
          }
          const float rmax = simd_max(s);
          const float old_m = tg_mem.ml[tm + r];
          const float nm = max(old_m, rmax);
          const float fac = (old_m <= kNegInfHalf) ? 0.0f : fast::exp2(old_m - nm);
          const float pv = (nm <= kNegInfHalf || s <= kNegInfHalf) ? 0.0f : fast::exp2(s - nm);
          const float ts = simd_sum(pv);
          if (c == 0u) {
            tg_mem.ml[tm + r] = nm;
            tg_mem.ml[M_TILE + tm + r] = fma(tg_mem.ml[M_TILE + tm + r], fac, ts);
            tg_mem.fac[tm + r] = fac;
          }
          if constexpr (UseMxfp8PV) {
            tg_mem.p_bcast[(tm + r) * 32u + c] =
                pack<metal_fp8_e4m3_format>(float4(pv * kFp8E4M3Max)).as_storage_type().x;
          } else {
            reinterpret_cast<threadgroup PVValT *>(tg_mem.p_bcast)[(tm + r) * 32u + c] = PVValT(pv);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Rescale + PV Accumulate
    {
      const float fv = tg_mem.fac[tm + r_me];
      o0 *= fv; o1 *= fv; o2 *= fv; o3 *= fv;
      o4 *= fv; o5 *= fv; o6 *= fv; o7 *= fv;

      const uint hbp = sp.base.page_tokens / BK;
      const uint phys_page = page_table[kb / hbp];
      const uint sub_off = (kb % hbp) * BK;
      const short valid_k = short(min(BK, tg_mem.meta[0] - kb * BK));
      const ulong page_bytes = IsAffine4 ? affine4_page_byte_stride(sp.base.page_tokens, kvh_cnt, BD) : 0ul;
      const ulong all_codes_bytes = IsAffine4 ? (ulong(kvh_cnt) * ulong(sp.base.page_tokens) * 128ul) : 0ul;
      const ulong kvh_code_base = IsAffine4 ? (ulong(kvh) * ulong(sp.base.page_tokens) * 128ul) : 0ul;
      const ulong bf16_kv_stride = IsAffine4 ? 0ul : (ulong(kvh_cnt) * BD);

      if constexpr (UseMxfp8PV) {
        SAGE2_NOUNROLL
        for (uint half_d = 0u; half_d < 2u; ++half_d) {
          prepare_v_mxfp8_half_4k<IsAffine4>(
              cache_value, phys_page, sub_off, sp.base.page_tokens, page_bytes,
              kvh_code_base, all_codes_bytes, bf16_kv_stride, kvh, valid_k,
              half_d, flat_tid, tg_mem.s_xchg, tg_mem.vt_sc);
          if (h_me == half_d) {
            const threadgroup uchar *vt_fp8 = reinterpret_cast<const threadgroup uchar *>(tg_mem.s_xchg);
            const uint sc_base = dp * 32u;
            const auto load_vt4 = [&](uint d4_idx, uint k) -> float4 {
              const uint d0 = sc_base + d4_idx * 4u;
              const float s0 = as_type<float>(uint(tg_mem.vt_sc[d0 + 0u]) << 23u);
              const float s1 = as_type<float>(uint(tg_mem.vt_sc[d0 + 1u]) << 23u);
              const float s2 = as_type<float>(uint(tg_mem.vt_sc[d0 + 2u]) << 23u);
              const float s3 = as_type<float>(uint(tg_mem.vt_sc[d0 + 3u]) << 23u);
              return float4(
                  decode_fp8_e4m3_scalar(vt_fp8[(d0 + 0u) * 32u + k]) * s0,
                  decode_fp8_e4m3_scalar(vt_fp8[(d0 + 1u) * 32u + k]) * s1,
                  decode_fp8_e4m3_scalar(vt_fp8[(d0 + 2u) * 32u + k]) * s2,
                  decode_fp8_e4m3_scalar(vt_fp8[(d0 + 3u) * 32u + k]) * s3);
            };
            for (uint k = 0u; k < 32u; ++k) {
              const float pk = decode_fp8_e4m3_scalar(tg_mem.p_bcast[(tm + r_me) * 32u + k]);
              if (pk != 0.0f) {
                o0 = fma(float4(pk), load_vt4(0u, k), o0);
                o1 = fma(float4(pk), load_vt4(1u, k), o1);
                o2 = fma(float4(pk), load_vt4(2u, k), o2);
                o3 = fma(float4(pk), load_vt4(3u, k), o3);
                o4 = fma(float4(pk), load_vt4(4u, k), o4);
                o5 = fma(float4(pk), load_vt4(5u, k), o5);
                o6 = fma(float4(pk), load_vt4(6u, k), o6);
                o7 = fma(float4(pk), load_vt4(7u, k), o7);
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      } else {
        const threadgroup PVValT *p_row =
            reinterpret_cast<const threadgroup PVValT *>(tg_mem.p_bcast) + (tm + r_me) * 32u;
        const uint col_v4_base = h_me * 8u;
        for (uint k = 0u; k < 32u; ++k) {
          const float pk = float(p_row[k]);
          if (pk != 0.0f) {
            o0 = fma(float4(pk), load_kv64_vec4_safe<IsAffine4>(cache_value, phys_page, sub_off, sp.base.page_tokens, page_bytes, kvh_code_base, all_codes_bytes, bf16_kv_stride, kvh, dp, k, col_v4_base + 0u, valid_k), o0);
            o1 = fma(float4(pk), load_kv64_vec4_safe<IsAffine4>(cache_value, phys_page, sub_off, sp.base.page_tokens, page_bytes, kvh_code_base, all_codes_bytes, bf16_kv_stride, kvh, dp, k, col_v4_base + 1u, valid_k), o1);
            o2 = fma(float4(pk), load_kv64_vec4_safe<IsAffine4>(cache_value, phys_page, sub_off, sp.base.page_tokens, page_bytes, kvh_code_base, all_codes_bytes, bf16_kv_stride, kvh, dp, k, col_v4_base + 2u, valid_k), o2);
            o3 = fma(float4(pk), load_kv64_vec4_safe<IsAffine4>(cache_value, phys_page, sub_off, sp.base.page_tokens, page_bytes, kvh_code_base, all_codes_bytes, bf16_kv_stride, kvh, dp, k, col_v4_base + 3u, valid_k), o3);
            o4 = fma(float4(pk), load_kv64_vec4_safe<IsAffine4>(cache_value, phys_page, sub_off, sp.base.page_tokens, page_bytes, kvh_code_base, all_codes_bytes, bf16_kv_stride, kvh, dp, k, col_v4_base + 4u, valid_k), o4);
            o5 = fma(float4(pk), load_kv64_vec4_safe<IsAffine4>(cache_value, phys_page, sub_off, sp.base.page_tokens, page_bytes, kvh_code_base, all_codes_bytes, bf16_kv_stride, kvh, dp, k, col_v4_base + 5u, valid_k), o5);
            o6 = fma(float4(pk), load_kv64_vec4_safe<IsAffine4>(cache_value, phys_page, sub_off, sp.base.page_tokens, page_bytes, kvh_code_base, all_codes_bytes, bf16_kv_stride, kvh, dp, k, col_v4_base + 6u, valid_k), o6);
            o7 = fma(float4(pk), load_kv64_vec4_safe<IsAffine4>(cache_value, phys_page, sub_off, sp.base.page_tokens, page_bytes, kvh_code_base, all_codes_bytes, bf16_kv_stride, kvh, dp, k, col_v4_base + 7u, valid_k), o7);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  // Epilogue
  uint tok = 0u, g_sub = 0u;
  if (decode_m_row<kFlattened>(tm + r_me, q_m_base, q_base, total_m_rows, repeat, tok, g_sub)) {
    const float l_val = tg_mem.ml[M_TILE + tm + r_me];
    const float rcp = (l_val > 0.0f) ? ((UseMxfp8PV ? kInvFp8E4M3Max : 1.0f) / l_val) : 0.0f;
    const uint qh_o = kvh * repeat + g_sub;
    const uint d_off = dp * 64u + h_me * 32u;
    device bfloat4 *op = reinterpret_cast<device bfloat4 *>(
        output + (ulong(tok) * sp.base.query_heads + qh_o) * BD + d_off);
    if (sp.base.gate_head_stride != 0u) {
      device const bfloat4 *gp = reinterpret_cast<device const bfloat4 *>(
          gate + ulong(tok) * sp.base.gate_token_stride + ulong(qh_o) * sp.base.gate_head_stride + d_off);
      op[0] = bfloat4((o0 * rcp) / (float4(1.0f) + fast::exp(-float4(gp[0]))));
      op[1] = bfloat4((o1 * rcp) / (float4(1.0f) + fast::exp(-float4(gp[1]))));
      op[2] = bfloat4((o2 * rcp) / (float4(1.0f) + fast::exp(-float4(gp[2]))));
      op[3] = bfloat4((o3 * rcp) / (float4(1.0f) + fast::exp(-float4(gp[3]))));
      op[4] = bfloat4((o4 * rcp) / (float4(1.0f) + fast::exp(-float4(gp[4]))));
      op[5] = bfloat4((o5 * rcp) / (float4(1.0f) + fast::exp(-float4(gp[5]))));
      op[6] = bfloat4((o6 * rcp) / (float4(1.0f) + fast::exp(-float4(gp[6]))));
      op[7] = bfloat4((o7 * rcp) / (float4(1.0f) + fast::exp(-float4(gp[7]))));
    } else {
      op[0] = bfloat4(o0 * rcp);
      op[1] = bfloat4(o1 * rcp);
      op[2] = bfloat4(o2 * rcp);
      op[3] = bfloat4(o3 * rcp);
      op[4] = bfloat4(o4 * rcp);
      op[5] = bfloat4(o5 * rcp);
      op[6] = bfloat4(o6 * rcp);
      op[7] = bfloat4(o7 * rcp);
    }
  }
}

// Unified WP2.2 Zero-Spill Production Engine (WN=4, WM in {2, 3})
// ============================================================================
template <uint WM, bool IsAffine4, bool UseMxfp8PV, bool SparseMInference>
SAGE2_ALWAYS_INLINE
static inline void paged_flash_prefill_sage2_hd256_impl(
    device const bfloat *query, device const bfloat *gate,
    device const int8_t *k_int8, device const uchar *cache_value,
    device bfloat *output, device const uint *page_table,
    device const uint *positions, device const float *mu_k,
    device const float *s_k, device const uint *valid_kv_buf,
    device const ushort *active_indices, device const uint *active_counts,
    constant Sage2AttentionParams &sp,
    threadgroup Sage2TgStorage<WM, UseMxfp8PV> &tg_mem, ushort lane, ushort sg,
    uint3 tg) {
  constexpr uint BD = 256u;
  constexpr uint BK = 32u;
  constexpr uint M_TILE = WM * 16u;
  constexpr bool kFlattened = !SparseMInference;
  using PVValT = typename conditional<IsAffine4, half, bfloat>::type;
  using PVVal4 = typename conditional<IsAffine4, half4, bfloat4>::type;

  if (sp.base.tokens == 0u || sp.base.query_heads == 0u ||
      sp.base.key_value_heads == 0u) {
    return;
  }
  const uint kvh_cnt = sp.base.key_value_heads;
  const uint repeat_init = sp.base.query_heads / kvh_cnt;
  if (repeat_init == 0u || repeat_init > M_TILE) {
    return;
  }

  // LPT Reverse q_blk + kvh-minor mapping.
  const uint q_blk_rev = tg.y / kvh_cnt;
  const uint kvh = tg.y - q_blk_rev * kvh_cnt;
  const uint n_q_blocks =
      kFlattened ? ((sp.base.tokens * repeat_init + M_TILE - 1u) / M_TILE)
                 : ((sp.base.tokens + (M_TILE / repeat_init) - 1u) /
                    (M_TILE / repeat_init));
  if (q_blk_rev >= n_q_blocks) {
    return;
  }
  const uint q_blk = (n_q_blocks - 1u) - q_blk_rev;
  const uint flat_tid = uint(sg) * 32u + uint(lane);
  const uint rg = uint(sg) >> 2u; // 0 .. WM-1
  const uint dp = uint(sg) & 3u;  // 0 .. 3 (D_SLICE = 64)
  const uint tm = rg * 16u;
  const uint lane_u = uint(lane);

  // Scoped Prologue: populate per-row packed tg_mem.q_pos[M_TILE], tg_mem.meta[7], tg_mem.sq[4*M_TILE].
  constexpr auto qk_desc = matmul2d_descriptor(
      16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<qk_desc, execution_simdgroup> qk_op;

  {
    const uint bm_tok = M_TILE / repeat_init;
    const uint total_m_all = sp.base.tokens * repeat_init;
    const uint q_m_base = q_blk * M_TILE;
    const uint q_base = kFlattened ? (q_m_base / repeat_init) : (q_blk * bm_tok);
    const uint total_m_rows =
        kFlattened ? total_m_all : (min(bm_tok, sp.base.tokens - q_base) * repeat_init);

    if (flat_tid < M_TILE) {
      uint qt = 0u, gu = 0u;
      const bool rv = decode_m_row<kFlattened>(flat_tid, q_m_base, q_base,
                                               total_m_rows, repeat_init, qt, gu);
      tg_mem.q_pos[flat_tid] = rv ? (positions[qt] | 0x80000000u) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (flat_tid == 0u) {
      uint max_vkv = 0u;
      uint min_qp = 0x7fffffffu;
      for (uint r = 0u; r < M_TILE; ++r) {
        const uint qp_raw = tg_mem.q_pos[r];
        if ((qp_raw & 0x80000000u) != 0u) {
          const uint pos = qp_raw & 0x7fffffffu;
          max_vkv = max(max_vkv, pos + 1u);
          min_qp = min(min_qp, pos);
        }
      }
      max_vkv = min(max_vkv, valid_kv_buf[0]);
      const uint nk = min((max_vkv + BK - 1u) / BK, sp.max_kv_blocks);
      tg_mem.meta[0] = max_vkv;
      tg_mem.meta[1] = nk;
      tg_mem.meta[2] = min_qp / BK;
      tg_mem.meta[3] =
          SparseMInference ? active_counts[ulong(kvh) * sp.max_q_blocks + q_blk]
                           : nk;
      tg_mem.meta[4] = SparseMInference ? uint((ulong(kvh) * sp.max_q_blocks + q_blk) * sp.active_stride) : 0u;
      tg_mem.meta[5] = kvh;
      tg_mem.meta[6] = q_blk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint q_r_in16 = lane_u >> 1u;
    const uint q_half = lane_u & 1u;
    const uint rm = tm + q_r_in16;
    uint q_tok = 0u, g_sub = 0u;
    const bool qv = decode_m_row<kFlattened>(rm, q_m_base, q_base, total_m_rows,
                                             repeat_init, q_tok, g_sub);
    const uint qh_l = kvh * repeat_init + g_sub;
    device const bfloat4 *q_ptr =
        qv ? reinterpret_cast<device const bfloat4 *>(
                 query + ulong(q_tok) * sp.base.query_token_stride +
                 ulong(qh_l) * sp.base.query_head_stride + dp * 64u +
                 q_half * 32u)
           : nullptr;

    float lmax = 0.0f;
    if (qv) {
      SAGE2_UNROLL
      for (uint k = 0u; k < 8u; ++k) {
        const float4 av = fabs(float4(clean_bf4(q_ptr[k])));
        lmax = max(lmax, max(max(av.x, av.y), max(av.z, av.w)));
      }
    }
    const float scale2 = 0.0625f * kLog2e;
    const float q_absmax = max(lmax, simd_shuffle_xor(lmax, ushort(1)));
    const float sq_scaled =
        (q_absmax > 0.0f) ? (q_absmax * (scale2 / 127.0f)) : 0.0f;
    const float inv_sq = (q_absmax > 0.0f) ? (127.0f / q_absmax) : 0.0f;
    if (q_half == 0u) {
      tg_mem.sq[dp * M_TILE + rm] = sq_scaled;
    }

    // Write quantized Q directly into tg_mem.q_i8 (UseMxfp8PV) or tg_mem.s_xchg (!UseMxfp8PV)
    threadgroup uchar *q_base_tg = nullptr;
    if constexpr (UseMxfp8PV) {
      q_base_tg = reinterpret_cast<threadgroup uchar *>(tg_mem.q_i8) + uint(sg) * 1024u;
    } else {
      q_base_tg = reinterpret_cast<threadgroup uchar *>(tg_mem.s_xchg) + uint(sg) * 1024u;
    }
    threadgroup char4 *q_dst = reinterpret_cast<threadgroup char4 *>(
        q_base_tg + q_r_in16 * 64u + q_half * 32u);
    if (qv) {
      SAGE2_UNROLL
      for (uint k = 0u; k < 8u; ++k) {
        const float4 vf = float4(clean_bf4(q_ptr[k]));
        const float4 qf =
            clamp(rint(vf * inv_sq), float4(-127.0f), float4(127.0f));
        q_dst[k] = char4(char(int(qf.x)), char(int(qf.y)), char(int(qf.z)),
                         char(int(qf.w)));
      }
    } else {
      SAGE2_UNROLL
      for (uint k = 0u; k < 8u; ++k) {
        q_dst[k] = char4(0);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!sage2_has_apple10_nax_layout()) {
    paged_flash_prefill_sage2_apple9_fallback<WM, IsAffine4, UseMxfp8PV, SparseMInference>(
        query, gate, k_int8, cache_value, output, page_table, mu_k, s_k,
        active_indices, sp, tg_mem, lane, sg);
    return;
  }

  const short2 sc = sage2_frag_coord(lane);
  const short sm = sc.y;
  const short sn = sc.x;

  // ==========================================================================
  // Path A: MXFP8 P x V (UseMxfp8PV == true, 15.16 KiB, 0 ct_q GPRs, 0 Spills!)
  // ==========================================================================
  if constexpr (UseMxfp8PV) {
    constexpr auto pv_desc_mx = matmul2d_descriptor(
        16, 32, 32, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc_mx, execution_simdgroup> pv_op_mx;

    vec<float, 8> O0(0.0f), O1(0.0f), O2(0.0f), O3(0.0f);

    if (dp == 0u && sn == 0) {
      tg_mem.ml[tm + uint(sm)] = kNegInf;
      tg_mem.ml[tm + 8u + uint(sm)] = kNegInf;
      tg_mem.ml[M_TILE + tm + uint(sm)] = 0.0f;
      tg_mem.ml[M_TILE + tm + 8u + uint(sm)] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 0u; step < tg_mem.meta[3]; ++step) {
      const uint nk_blocks = tg_mem.meta[1];
      if ((step & 15u) == 0u) {
        if constexpr (SparseMInference) {
          if (flat_tid < 16u) {
            const uint s_idx = step + flat_tid;
            uint kb_b = 0xffffffffu;
            if (s_idx < tg_mem.meta[3]) {
              const uint c = uint(active_indices[tg_mem.meta[4] + s_idx]);
              if (c < nk_blocks) kb_b = c;
            }
            reinterpret_cast<threadgroup uint *>(tg_mem.fac)[flat_tid] = kb_b;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        refresh_delta16_mxfp8_sram<SparseMInference>(
            tg_mem.q_i8, mu_k, step, tg_mem.meta[5], sp.pad_kv_blocks,
            flat_tid, uint(sg), rg, dp, lane, tg_mem.sq,
            reinterpret_cast<const threadgroup uint *>(tg_mem.fac),
            tg_mem.s_xchg, tg_mem.del_tile);
      }

      const uint kb =
          SparseMInference ? uint(active_indices[tg_mem.meta[4] + step]) : step;
      if (kb >= nk_blocks) {
        continue;
      }

      // 1. Direct SRAM tQ_tg x device tK_dev INT8 QK + 2-pass 4 KiB reduction + Softmax
      {
        const uint max_valid_kv = tg_mem.meta[0];
        const uint kb_col_base = kb * BK;
        const bool full_causal_free =
            (kb < tg_mem.meta[2]) && (max_valid_kv >= kb_col_base + BK) &&
            ((tg_mem.q_pos[tm + 15u] & 0x80000000u) != 0u);

        tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tQ_tg(
            tg_mem.q_i8 + uint(sg) * 1024u, dextents<int32_t, 2>(64, 16));
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tK_dev(
            const_cast<device int8_t *>(
                k_int8 + ((ulong(tg_mem.meta[5]) * sp.max_kv_blocks + kb) * 4ul + dp) * 2048ul),
            dextents<int32_t, 2>(64, 32));
        auto ct_s = qk_op.template get_destination_cooperative_tensor<
            decltype(tQ_tg), decltype(tK_dev), int32_t>();
        qk_op.run(tQ_tg, tK_dev, ct_s);

        const float sq0 = tg_mem.sq[dp * M_TILE + tm + uint(sm)];
        const float sq1 = tg_mem.sq[dp * M_TILE + tm + 8u + uint(sm)];
        device const float *sk_ptr =
            s_k + ((ulong(tg_mem.meta[5]) * sp.max_kv_blocks + kb) * 4ul + dp) * 32ul;
        const float4 sk0 = *reinterpret_cast<device const float4 *>(sk_ptr + uint(sn));
        const float4 sk1 = *reinterpret_cast<device const float4 *>(sk_ptr + 16u + uint(sn));
        const uint b16 = step & 15u;

        {
          threadgroup float4 *slot = reinterpret_cast<threadgroup float4 *>(
              tg_mem.s_xchg + rg * 512u + lane_u * 16u);
          if (dp == 1u) {
            slot[0] = float4(ct_s[0], ct_s[1], ct_s[2], ct_s[3]) * (sq0 * sk0);
            slot[1] = float4(ct_s[4], ct_s[5], ct_s[6], ct_s[7]) * (sq1 * sk0);
            slot[2] = float4(ct_s[8], ct_s[9], ct_s[10], ct_s[11]) * (sq0 * sk1);
            slot[3] = float4(ct_s[12], ct_s[13], ct_s[14], ct_s[15]) * (sq1 * sk1);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (dp == 2u) {
            slot[0] += float4(ct_s[0], ct_s[1], ct_s[2], ct_s[3]) * (sq0 * sk0);
            slot[1] += float4(ct_s[4], ct_s[5], ct_s[6], ct_s[7]) * (sq1 * sk0);
            slot[2] += float4(ct_s[8], ct_s[9], ct_s[10], ct_s[11]) * (sq0 * sk1);
            slot[3] += float4(ct_s[12], ct_s[13], ct_s[14], ct_s[15]) * (sq1 * sk1);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (dp == 3u) {
            slot[0] += float4(ct_s[0], ct_s[1], ct_s[2], ct_s[3]) * (sq0 * sk0);
            slot[1] += float4(ct_s[4], ct_s[5], ct_s[6], ct_s[7]) * (sq1 * sk0);
            slot[2] += float4(ct_s[8], ct_s[9], ct_s[10], ct_s[11]) * (sq0 * sk1);
            slot[3] += float4(ct_s[12], ct_s[13], ct_s[14], ct_s[15]) * (sq1 * sk1);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (dp == 0u) {
            slot[0] += float4(ct_s[0], ct_s[1], ct_s[2], ct_s[3]) * (sq0 * sk0);
            slot[1] += float4(ct_s[4], ct_s[5], ct_s[6], ct_s[7]) * (sq1 * sk0);
            slot[2] += float4(ct_s[8], ct_s[9], ct_s[10], ct_s[11]) * (sq0 * sk1);
            slot[3] += float4(ct_s[12], ct_s[13], ct_s[14], ct_s[15]) * (sq1 * sk1);
          }
        }
        // ct_s, sq0, sq1, sk0, sk1 are ALL DEAD before Softmax!
        if (dp == 0u) {
          const uint c_lo = kb_col_base + uint(sn);
          const threadgroup float4 *slot = reinterpret_cast<const threadgroup float4 *>(
              tg_mem.s_xchg + rg * 512u + lane_u * 16u);
          SAGE2_NOUNROLL
          for (uint r_sub = 0u; r_sub < 2u; ++r_sub) {
            const uint r_loc = (r_sub == 0u) ? uint(sm) : uint(sm + 8);
            const float dv = float(tg_mem.del_tile[(tm + r_loc) * 16u + b16]);
            float4 a = ((r_sub == 0u) ? slot[0] : slot[1]) + dv;
            float4 b = ((r_sub == 0u) ? slot[2] : slot[3]) + dv;
            if (!full_causal_free) {
              const uint qp_raw = tg_mem.q_pos[tm + r_loc];
              const bool rv = (qp_raw & 0x80000000u) != 0u;
              const uint rp = qp_raw & 0x7fffffffu;
              const uint4 c0v = uint4(c_lo) + uint4(0u, 1u, 2u, 3u);
              const uint4 c1v = c0v + uint4(16u);
              a = select(float4(kNegInf), a, rv && (c0v < max_valid_kv) && (c0v <= rp));
              b = select(float4(kNegInf), b, rv && (c1v < max_valid_kv) && (c1v <= rp));
            }
            const float4 mx = max(a, b);
            float rmax = max(max(mx.x, mx.y), max(mx.z, mx.w));
            rmax = max(rmax, simd_shuffle_xor(rmax, ushort(1)));
            rmax = max(rmax, simd_shuffle_xor(rmax, ushort(8)));
            const float old_m = tg_mem.ml[tm + r_loc];
            const float nm = max(old_m, rmax);
            const float fac = (old_m <= kNegInfHalf) ? 0.0f : fast::exp2(old_m - nm);
            if (sn == 0) tg_mem.ml[tm + r_loc] = nm;
            if (full_causal_free) {
              a = fast::exp2(a - nm);
              b = fast::exp2(b - nm);
            } else {
              const bool emp = (nm <= kNegInfHalf);
              a = select(fast::exp2(a - nm), float4(0.0f), emp || (a <= kNegInfHalf));
              b = select(fast::exp2(b - nm), float4(0.0f), emp || (b <= kNegInfHalf));
            }
            const float4 ps = a + b;
            float ts = (ps.x + ps.y) + (ps.z + ps.w);
            ts += simd_shuffle_xor(ts, ushort(1));
            ts += simd_shuffle_xor(ts, ushort(8));
            if (sn == 0) tg_mem.ml[M_TILE + tm + r_loc] = fma(tg_mem.ml[M_TILE + tm + r_loc], fac, ts);
            threadgroup uchar *my_p = tg_mem.p_bcast + (tm + r_loc) * 32u;
            *reinterpret_cast<threadgroup packed_uchar4 *>(my_p + uint(sn)) =
                pack<metal_fp8_e4m3_format>(a * kFp8E4M3Max).as_storage_type();
            *reinterpret_cast<threadgroup packed_uchar4 *>(my_p + 16u + uint(sn)) =
                pack<metal_fp8_e4m3_format>(b * kFp8E4M3Max).as_storage_type();
            if (sn == 0) tg_mem.fac[tm + r_loc] = fac;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      // 2. Rescale O0..O3 & Half-by-Half MXFP8 V^T Prepare (4 KiB s_xchg) + PV!
      {
        const float fac0 = tg_mem.fac[tm + uint(sm)];
        const float fac1 = tg_mem.fac[tm + 8u + uint(sm)];
        const vec<float, 8> fv(fac0, fac0, fac0, fac0, fac1, fac1, fac1, fac1);
        O0 *= fv; O1 *= fv; O2 *= fv; O3 *= fv;

        const uint hbp = sp.base.page_tokens / BK;
        const uint phys_page = page_table[kb / hbp];
        const uint sub_off = (kb % hbp) * BK;
        const short valid_k = short(min(BK, tg_mem.meta[0] - kb * BK));
        const ulong page_bytes = IsAffine4 ? affine4_page_byte_stride(sp.base.page_tokens, kvh_cnt, BD) : 0ul;
        const ulong all_codes_bytes = IsAffine4 ? (ulong(kvh_cnt) * ulong(sp.base.page_tokens) * 128ul) : 0ul;
        const ulong kvh_code_base = IsAffine4 ? (ulong(tg_mem.meta[5]) * ulong(sp.base.page_tokens) * 128ul) : 0ul;
        const ulong bf16_kv_stride = IsAffine4 ? 0ul : (ulong(kvh_cnt) * BD);
        threadgroup uchar *vt_base = reinterpret_cast<threadgroup uchar *>(tg_mem.s_xchg);

        prepare_v_mxfp8_half_4k<IsAffine4>(
            cache_value, phys_page, sub_off, sp.base.page_tokens, page_bytes,
            kvh_code_base, all_codes_bytes, bf16_kv_stride, tg_mem.meta[5], valid_k,
            0u, flat_tid, tg_mem.s_xchg, tg_mem.vt_sc);
        {
          TgFp8Plain tP0(tg_mem.p_bcast + tm * 32u, dextents<int32_t, 2>(32, 16));
          TgMxfp8VT tVT0(vt_base + dp * 1024u, dextents<int32_t, 2>(32, 32), TgUe8ScaleTag(tg_mem.vt_sc + dp * 32u));
          auto c01 = pv_op_mx.template get_destination_cooperative_tensor<decltype(tP0), decltype(tVT0), float>();
          SAGE2_UNROLL for (ushort i = 0u; i < 8u; ++i) { c01[i] = O0[i]; c01[8u + i] = O1[i]; }
          pv_op_mx.run(tP0, tVT0, c01);
          SAGE2_UNROLL for (ushort i = 0u; i < 8u; ++i) { O0[i] = c01[i]; O1[i] = c01[8u + i]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        prepare_v_mxfp8_half_4k<IsAffine4>(
            cache_value, phys_page, sub_off, sp.base.page_tokens, page_bytes,
            kvh_code_base, all_codes_bytes, bf16_kv_stride, tg_mem.meta[5], valid_k,
            1u, flat_tid, tg_mem.s_xchg, tg_mem.vt_sc);
        {
          TgFp8Plain tP1(tg_mem.p_bcast + tm * 32u, dextents<int32_t, 2>(32, 16));
          TgMxfp8VT tVT1(vt_base + dp * 1024u, dextents<int32_t, 2>(32, 32), TgUe8ScaleTag(tg_mem.vt_sc + dp * 32u));
          auto c23 = pv_op_mx.template get_destination_cooperative_tensor<decltype(tP1), decltype(tVT1), float>();
          SAGE2_UNROLL for (ushort i = 0u; i < 8u; ++i) { c23[i] = O2[i]; c23[8u + i] = O3[i]; }
          pv_op_mx.run(tP1, tVT1, c23);
          SAGE2_UNROLL for (ushort i = 0u; i < 8u; ++i) { O2[i] = c23[i]; O3[i] = c23[8u + i]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    if (dp == 0u && sn == 0) {
      tg_mem.fac[tm + uint(sm)] = (tg_mem.ml[M_TILE + tm + uint(sm)] > 0.0f) ? (kInvFp8E4M3Max / tg_mem.ml[M_TILE + tm + uint(sm)]) : 0.0f;
      tg_mem.fac[tm + 8u + uint(sm)] =
          (tg_mem.ml[M_TILE + tm + 8u + uint(sm)] > 0.0f) ? (kInvFp8E4M3Max / tg_mem.ml[M_TILE + tm + 8u + uint(sm)]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
      const uint kvh_e = tg_mem.meta[5];
      const uint q_blk_e = tg_mem.meta[6];
      const uint repeat = sp.base.query_heads / kvh_cnt;
      const uint bm_tok = M_TILE / repeat;
      const uint q_m_base = q_blk_e * M_TILE;
      const uint q_base = kFlattened ? (q_m_base / repeat) : (q_blk_e * bm_tok);
      const uint total_m_rows =
          kFlattened ? (sp.base.tokens * repeat)
                     : (min(bm_tok, sp.base.tokens - q_base) * repeat);
      const uint d_offset = dp * 64u;
      {
        uint tok = 0u, g_sub = 0u;
        if (decode_m_row<kFlattened>(tm + uint(sm), q_m_base, q_base, total_m_rows, repeat, tok, g_sub)) {
          const float rcp = tg_mem.fac[tm + uint(sm)];
          const uint qh_o = kvh_e * repeat + g_sub;
          device bfloat *op = output + (ulong(tok) * sp.base.query_heads + qh_o) * BD + d_offset + uint(sn);
          if (sp.base.gate_head_stride != 0u) {
            device const bfloat *gp = gate + ulong(tok) * sp.base.gate_token_stride + ulong(qh_o) * sp.base.gate_head_stride + d_offset + uint(sn);
            *reinterpret_cast<device bfloat4 *>(op +  0u) = bfloat4((float4(O0[0],O0[1],O0[2],O0[3]) * rcp) / (float4(1.0f) + fast::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp +  0u)))));
            *reinterpret_cast<device bfloat4 *>(op + 16u) = bfloat4((float4(O1[0],O1[1],O1[2],O1[3]) * rcp) / (float4(1.0f) + fast::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 16u)))));
            *reinterpret_cast<device bfloat4 *>(op + 32u) = bfloat4((float4(O2[0],O2[1],O2[2],O2[3]) * rcp) / (float4(1.0f) + fast::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 32u)))));
            *reinterpret_cast<device bfloat4 *>(op + 48u) = bfloat4((float4(O3[0],O3[1],O3[2],O3[3]) * rcp) / (float4(1.0f) + fast::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 48u)))));
          } else {
            *reinterpret_cast<device bfloat4 *>(op +  0u) = bfloat4(float4(O0[0],O0[1],O0[2],O0[3]) * rcp);
            *reinterpret_cast<device bfloat4 *>(op + 16u) = bfloat4(float4(O1[0],O1[1],O1[2],O1[3]) * rcp);
            *reinterpret_cast<device bfloat4 *>(op + 32u) = bfloat4(float4(O2[0],O2[1],O2[2],O2[3]) * rcp);
            *reinterpret_cast<device bfloat4 *>(op + 48u) = bfloat4(float4(O3[0],O3[1],O3[2],O3[3]) * rcp);
          }
        }
      }
      {
        uint tok = 0u, g_sub = 0u;
        if (decode_m_row<kFlattened>(tm + 8u + uint(sm), q_m_base, q_base, total_m_rows, repeat, tok, g_sub)) {
          const float rcp = tg_mem.fac[tm + 8u + uint(sm)];
          const uint qh_o = kvh_e * repeat + g_sub;
          device bfloat *op = output + (ulong(tok) * sp.base.query_heads + qh_o) * BD + d_offset + uint(sn);
          if (sp.base.gate_head_stride != 0u) {
            device const bfloat *gp = gate + ulong(tok) * sp.base.gate_token_stride + ulong(qh_o) * sp.base.gate_head_stride + d_offset + uint(sn);
            *reinterpret_cast<device bfloat4 *>(op +  0u) = bfloat4((float4(O0[4],O0[5],O0[6],O0[7]) * rcp) / (float4(1.0f) + fast::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp +  0u)))));
            *reinterpret_cast<device bfloat4 *>(op + 16u) = bfloat4((float4(O1[4],O1[5],O1[6],O1[7]) * rcp) / (float4(1.0f) + fast::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 16u)))));
            *reinterpret_cast<device bfloat4 *>(op + 32u) = bfloat4((float4(O2[4],O2[5],O2[6],O2[7]) * rcp) / (float4(1.0f) + fast::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 32u)))));
            *reinterpret_cast<device bfloat4 *>(op + 48u) = bfloat4((float4(O3[4],O3[5],O3[6],O3[7]) * rcp) / (float4(1.0f) + fast::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 48u)))));
          } else {
            *reinterpret_cast<device bfloat4 *>(op +  0u) = bfloat4(float4(O0[4],O0[5],O0[6],O0[7]) * rcp);
            *reinterpret_cast<device bfloat4 *>(op + 16u) = bfloat4(float4(O1[4],O1[5],O1[6],O1[7]) * rcp);
            *reinterpret_cast<device bfloat4 *>(op + 32u) = bfloat4(float4(O2[4],O2[5],O2[6],O2[7]) * rcp);
            *reinterpret_cast<device bfloat4 *>(op + 48u) = bfloat4(float4(O3[4],O3[5],O3[6],O3[7]) * rcp);
          }
        }
      }
    }
    return;
  }

  else {
  // Load ct_q ONCE for Path B (FP16/BF16 PV) from tg_mem.s_xchg (0 B extra SRAM!)
  auto ct_q =
      qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  {
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tQ_tg(
        reinterpret_cast<threadgroup int8_t *>(tg_mem.s_xchg) + uint(sg) * 1024u,
        dextents<int32_t, 2>(64, 16));
    ct_q.load(tQ_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // ==========================================================================
  // Path B: FP16/BF16 P x V (UseMxfp8PV == false, Primary 86-91 TFLOPS Path!)
  // ==========================================================================
  threadgroup PVValT *tg_p_base =
      reinterpret_cast<threadgroup PVValT *>(tg_mem.p_bcast);

  {
    // ------------------------------------------------------------------------
    // Apple10 (M5 Ultra) Zero-Spill WN=4 In-Register Frag16x16 Engine:
    //   * O0..O3 = ONLY 32 GPRs, ct_q = ONLY 8 GPRs, 0 hoisted loop-invariants!
    //   * Direct Frag16x16 ct_s + 2-slot float4 reduction + in-register softmax
    //   * Direct-L1 Frag16x16 PV (zero V staging, zero PV barriers!)
    // ------------------------------------------------------------------------
    using Frag8 = vec<PVValT, 8>;
    using F8 = vec<float, 8>;

    F8 O0(0.0f), O1(0.0f), O2(0.0f), O3(0.0f);
    float m0 = kNegInf, m1 = kNegInf, l0 = 0.0f, l1 = 0.0f;

    for (uint step = 0u; step < tg_mem.meta[3]; ++step) {
      const uint nk_blocks = tg_mem.meta[1];
      if ((step & ((WM == 2u) ? 15u : 7u)) == 0u) {
        if constexpr (SparseMInference) {
          // Ensure all simdgroups finished reading tg_mem.fac[0..15] from
          // step-1 PV rescaling before flat_tid < 16 reuses tg_mem.fac as
          // tg_act16 (which stores 0xffffffffu = float NaN for padded tail slots!).
          if (step > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
          if (flat_tid < 16u) {
            const uint s_idx = step + flat_tid;
            uint kb_b = 0xffffffffu;
            if (s_idx < tg_mem.meta[3]) {
              const uint c = uint(active_indices[tg_mem.meta[4] + s_idx]);
              if (c < nk_blocks) kb_b = c;
            }
            reinterpret_cast<threadgroup uint *>(tg_mem.fac)[flat_tid] = kb_b;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        refresh_delta16_to_sram<WM, SparseMInference, true>(
            ct_q, mu_k, step, tg_mem.meta[5], sp.pad_kv_blocks,
            flat_tid, uint(sg), rg, dp, lane, tg_mem.sq,
            reinterpret_cast<const threadgroup uint *>(tg_mem.fac),
            tg_mem.s_xchg, tg_mem.del_tile);
      }

      const uint kb =
          SparseMInference
              ? uint(active_indices[tg_mem.meta[4] + step])
              : step;
      if (kb >= nk_blocks) {
        continue;
      }

      // 1. Direct device INT8 QK (16x32x64) + 2-slot reduction + In-Register Softmax!
      {
        const uint max_valid_kv = tg_mem.meta[0];
        const uint kb_col_base = kb * BK;
        const bool full_causal_free =
            (kb < tg_mem.meta[2]) && (max_valid_kv >= kb_col_base + BK) &&
            ((tg_mem.q_pos[tm + 15u] & 0x80000000u) != 0u);

        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tK_dev(
            const_cast<device int8_t *>(
                k_int8 + ((ulong(tg_mem.meta[5]) * sp.max_kv_blocks + kb) * 4ul + dp) *
                             2048ul),
            dextents<int32_t, 2>(64, 32));
        auto ct_s = qk_op.template get_destination_cooperative_tensor<
            remove_addrspace_t<decltype(ct_q)>, decltype(tK_dev), int32_t>();
        qk_op.run(ct_q, tK_dev, ct_s);

        const float sq0 = tg_mem.sq[dp * M_TILE + tm + uint(sm)];
        const float sq1 = tg_mem.sq[dp * M_TILE + tm + 8u + uint(sm)];
        device const float *sk_ptr =
            s_k + ((ulong(tg_mem.meta[5]) * sp.max_kv_blocks + kb) * 4ul + dp) * 32ul;
        const float4 sk0 =
            *reinterpret_cast<device const float4 *>(sk_ptr + uint(sn));
        const float4 sk1 =
            *reinterpret_cast<device const float4 *>(sk_ptr + 16u + uint(sn));
        constexpr uint DEL_B = (WM == 2u) ? 16u : 8u; const uint b16 = step & (DEL_B - 1u);

        {
          {
            threadgroup half4 *dst = reinterpret_cast<threadgroup half4 *>(
                tg_mem.s_xchg + (rg * 4u + dp) * 256u + lane_u * 8u);
            dst[0] = half4(float4(ct_s[0], ct_s[1], ct_s[2], ct_s[3]) * (sq0 * sk0));
            dst[1] = half4(float4(ct_s[4], ct_s[5], ct_s[6], ct_s[7]) * (sq1 * sk0));
            dst[2] = half4(float4(ct_s[8], ct_s[9], ct_s[10], ct_s[11]) * (sq0 * sk1));
            dst[3] = half4(float4(ct_s[12], ct_s[13], ct_s[14], ct_s[15]) * (sq1 * sk1));
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);

          if (dp == 0u) {
            threadgroup PVVal4 *pdst = reinterpret_cast<threadgroup PVVal4 *>(
                tg_p_base + rg * 512u + lane_u * 16u);
            const uint c_lo = kb_col_base + uint(sn);

            SAGE2_UNROLL
            for (uint r_sub = 0u; r_sub < 2u; ++r_sub) {
              const uint r_loc = (r_sub == 0u) ? uint(sm) : uint(sm + 8);
              const float dv = tg_mem.del_tile[(tm + r_loc) * DEL_B + b16];
              const threadgroup half4 *h0 = reinterpret_cast<const threadgroup half4 *>(tg_mem.s_xchg + (rg * 4u + 0u) * 256u + lane_u * 8u);
              const threadgroup half4 *h1 = reinterpret_cast<const threadgroup half4 *>(tg_mem.s_xchg + (rg * 4u + 1u) * 256u + lane_u * 8u);
              const threadgroup half4 *h2 = reinterpret_cast<const threadgroup half4 *>(tg_mem.s_xchg + (rg * 4u + 2u) * 256u + lane_u * 8u);
              const threadgroup half4 *h3 = reinterpret_cast<const threadgroup half4 *>(tg_mem.s_xchg + (rg * 4u + 3u) * 256u + lane_u * 8u);
              const uint ia = (r_sub == 0u) ? 0u : 1u;
              const uint ib = (r_sub == 0u) ? 2u : 3u;
              float4 a = (float4(h0[ia]) + float4(h1[ia])) + (float4(h2[ia]) + float4(h3[ia])) + dv;
              float4 b = (float4(h0[ib]) + float4(h1[ib])) + (float4(h2[ib]) + float4(h3[ib])) + dv;

              if (!full_causal_free) {
                const uint qp_raw = tg_mem.q_pos[tm + r_loc];
                const bool rv = (qp_raw & 0x80000000u) != 0u;
                const uint rp = qp_raw & 0x7fffffffu;
                const uint4 c0v = uint4(c_lo) + uint4(0u, 1u, 2u, 3u);
                const uint4 c1v = c0v + uint4(16u);
                a = select(float4(kNegInf), a,
                           rv && (c0v < max_valid_kv) && (c0v <= rp));
                b = select(float4(kNegInf), b,
                           rv && (c1v < max_valid_kv) && (c1v <= rp));
              }
              const float4 mx = max(a, b);
              float rmax = max(max(mx.x, mx.y), max(mx.z, mx.w));
              rmax = max(rmax, simd_shuffle_xor(rmax, ushort(1)));
              rmax = max(rmax, simd_shuffle_xor(rmax, ushort(8)));
              const float old_m = (r_sub == 0u) ? m0 : m1;
              const float nm = max(old_m, rmax);
              const float fac =
                  (old_m <= kNegInfHalf) ? 0.0f : fast::exp2(old_m - nm);
              if (r_sub == 0u) m0 = nm; else m1 = nm;

              if (full_causal_free) {
                a = fast::exp2(a - nm);
                b = fast::exp2(b - nm);
              } else {
                const bool emp = (nm <= kNegInfHalf);
                a = select(fast::exp2(a - nm), float4(0.0f),
                           emp || (a <= kNegInfHalf));
                b = select(fast::exp2(b - nm), float4(0.0f),
                           emp || (b <= kNegInfHalf));
              }

              const float4 ps = a + b;
              float ts = (ps.x + ps.y) + (ps.z + ps.w);
              ts += simd_shuffle_xor(ts, ushort(1));
              ts += simd_shuffle_xor(ts, ushort(8));
              if (r_sub == 0u) l0 = fma(l0, fac, ts); else l1 = fma(l1, fac, ts);

              if (r_sub == 0u) {
                pdst[0] = PVVal4(a);
                pdst[2] = PVVal4(b);
              } else {
                pdst[1] = PVVal4(a);
                pdst[3] = PVVal4(b);
              }
              if (sn == 0) tg_mem.fac[tm + r_loc] = fac;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }

      // 2. Rescale O0..O3 (ONLY 32 GPRs!)
      {
        const float fac0 = tg_mem.fac[tm + uint(sm)];
        const float fac1 = tg_mem.fac[tm + 8u + uint(sm)];
        const F8 fac_vec(fac0, fac0, fac0, fac0, fac1, fac1, fac1, fac1);
        O0 *= fac_vec;
        O1 *= fac_vec;
        O2 *= fac_vec;
        O3 *= fac_vec;
      }

      // 3. Direct-L1 Frag16x16 P x V (kh=0..1, 0 V staging, 0 PV barriers!)
      {
        const uint hbp = sp.base.page_tokens / BK;
        const uint phys_page = page_table[kb / hbp];
        const uint sub_off = (kb % hbp) * BK;
        const short valid_k = short(min(BK, tg_mem.meta[0] - kb * BK));
        const threadgroup PVVal4 *psrc =
            reinterpret_cast<const threadgroup PVVal4 *>(
                tg_p_base + rg * 512u + lane_u * 16u);
        if constexpr (IsAffine4) {
          const uint aff_grp = dp >> 1u;
          const uint base_u16 = (dp & 1u) * 16u + (uint(sn) >> 2u);
          const ulong page_bytes =
              affine4_page_byte_stride(sp.base.page_tokens, kvh_cnt, BD);
          const ulong head_code_bytes = ulong(sp.base.page_tokens) * 128ul;
          device const uchar *v_page_ptr =
              cache_value + ulong(phys_page) * page_bytes;
          device const ushort *v_codes_u16 =
              reinterpret_cast<device const ushort *>(
                  v_page_ptr + ulong(tg_mem.meta[5]) * head_code_bytes +
                  ulong(aff_grp) * (64ul * 64ul));
          device const KvAffine4VecMeta *v_meta =
              reinterpret_cast<device const KvAffine4VecMeta *>(
                  v_page_ptr + ulong(kvh_cnt) * head_code_bytes) +
              ulong(tg_mem.meta[5]) * sp.base.page_tokens;
          const uint rv00 = sub_off + uint(sm);

          SAGE2_UNROLL
          for (uint kh = 0u; kh < 2u; ++kh) {
            const PVVal4 hp0 = psrc[kh * 2u + 0u];
            const PVVal4 hp1 = psrc[kh * 2u + 1u];
            const Frag8 P(hp0.x, hp0.y, hp0.z, hp0.w, hp1.x, hp1.y, hp1.z, hp1.w);
            const uint r_base = rv00 + kh * 16u;
            const short r_rel = sm + short(kh * 16u);
            half sv0 = v_meta[r_base].scale[aff_grp];
            half zv0 = v_meta[r_base].zero[aff_grp];
            half sv1 = v_meta[r_base + 8u].scale[aff_grp];
            half zv1 = v_meta[r_base + 8u].zero[aff_grp];
            if (valid_k < 32) {
              if (!(r_rel < valid_k)) {
                sv0 = half(0.0h);
                zv0 = half(0.0h);
              }
              if (!(short(r_rel + 8) < valid_k)) {
                sv1 = half(0.0h);
                zv1 = half(0.0h);
              }
            }
            device const ushort *vp0 = v_codes_u16 + r_base * 32u + base_u16;
            device const ushort *vp1 =
                v_codes_u16 + (r_base + 8u) * 32u + base_u16;
            sage2_mma_1x2_pv<half>(
                O0, O1, P,
                sage2_dequant_v_ptr_h(vp0, vp1, sv0, zv0, sv1, zv1, 0u),
                sage2_dequant_v_ptr_h(vp0, vp1, sv0, zv0, sv1, zv1, 4u));
            sage2_mma_1x2_pv<half>(
                O2, O3, P,
                sage2_dequant_v_ptr_h(vp0, vp1, sv0, zv0, sv1, zv1, 8u),
                sage2_dequant_v_ptr_h(vp0, vp1, sv0, zv0, sv1, zv1, 12u));
          }
        } else {
          device const bfloat *v_bf =
              reinterpret_cast<device const bfloat *>(cache_value);
          const ulong bf16_kv_stride = ulong(kvh_cnt) * BD;
          const ulong base_row = ulong(phys_page) * sp.base.page_tokens + sub_off;
          const ulong col_base = ulong(tg_mem.meta[5]) * BD + dp * 64u + uint(sn);

          SAGE2_NOUNROLL
          for (uint kh = 0u; kh < 2u; ++kh) {
            const PVVal4 hp0 = psrc[kh * 2u + 0u];
            const PVVal4 hp1 = psrc[kh * 2u + 1u];
            const Frag8 P(hp0.x, hp0.y, hp0.z, hp0.w, hp1.x, hp1.y, hp1.z, hp1.w);
            const short r_rel = sm + short(kh * 16u);
            const bool ok0 = (r_rel < valid_k);
            const bool ok1 = (short(r_rel + 8) < valid_k);
            device const bfloat *vp0 =
                v_bf + (base_row + uint(r_rel)) * bf16_kv_stride + col_base;
            device const bfloat *vp1 =
                v_bf + (base_row + uint(r_rel + 8)) * bf16_kv_stride + col_base;
            sage2_mma_1x2_pv<bfloat>(
                O0, O1, P, sage2_load_v_ptr_bf(vp0, vp1, ok0, ok1, 0u),
                sage2_load_v_ptr_bf(vp0, vp1, ok0, ok1, 16u));
            sage2_mma_1x2_pv<bfloat>(
                O2, O3, P, sage2_load_v_ptr_bf(vp0, vp1, ok0, ok1, 32u),
                sage2_load_v_ptr_bf(vp0, vp1, ok0, ok1, 48u));
          }
        }
      }
    }

    // Epilogue: normalize by 1/l & apply Qwen3.5 sigmoid output gate!
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (dp == 0u && sn == 0) {
      tg_mem.fac[tm + uint(sm)] = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
      tg_mem.fac[tm + 8u + uint(sm)] = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
      const uint kvh_e = tg_mem.meta[5];
      const uint q_blk_e = tg_mem.meta[6];
      const uint repeat = sp.base.query_heads / kvh_cnt;
      const uint bm_tok = M_TILE / repeat;
      const uint q_m_base = q_blk_e * M_TILE;
      const uint q_base = kFlattened ? (q_m_base / repeat) : (q_blk_e * bm_tok);
      const uint total_m_rows =
          kFlattened ? (sp.base.tokens * repeat)
                     : (min(bm_tok, sp.base.tokens - q_base) * repeat);
      const uint d_offset = dp * 64u;
      {
        uint tok = 0u, g_sub = 0u;
        if (decode_m_row<kFlattened>(tm + uint(sm), q_m_base, q_base, total_m_rows, repeat, tok, g_sub)) {
          const float rcp = tg_mem.fac[tm + uint(sm)];
          const uint qh_o = kvh_e * repeat + g_sub;
          device bfloat *op = output + (ulong(tok) * sp.base.query_heads + qh_o) * BD + d_offset + uint(sn);
          if (sp.base.gate_head_stride != 0u) {
            device const bfloat *gp = gate + ulong(tok) * sp.base.gate_token_stride + ulong(qh_o) * sp.base.gate_head_stride + d_offset + uint(sn);
            *reinterpret_cast<device bfloat4 *>(op +  0u) = bfloat4((float4(O0[0],O0[1],O0[2],O0[3]) * rcp) / (float4(1.0f) + fast::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp +  0u)))));
            *reinterpret_cast<device bfloat4 *>(op + 16u) = bfloat4((float4(O1[0],O1[1],O1[2],O1[3]) * rcp) / (float4(1.0f) + fast::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 16u)))));
            *reinterpret_cast<device bfloat4 *>(op + 32u) = bfloat4((float4(O2[0],O2[1],O2[2],O2[3]) * rcp) / (float4(1.0f) + fast::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 32u)))));
            *reinterpret_cast<device bfloat4 *>(op + 48u) = bfloat4((float4(O3[0],O3[1],O3[2],O3[3]) * rcp) / (float4(1.0f) + fast::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 48u)))));
          } else {
            *reinterpret_cast<device bfloat4 *>(op +  0u) = bfloat4(float4(O0[0],O0[1],O0[2],O0[3]) * rcp);
            *reinterpret_cast<device bfloat4 *>(op + 16u) = bfloat4(float4(O1[0],O1[1],O1[2],O1[3]) * rcp);
            *reinterpret_cast<device bfloat4 *>(op + 32u) = bfloat4(float4(O2[0],O2[1],O2[2],O2[3]) * rcp);
            *reinterpret_cast<device bfloat4 *>(op + 48u) = bfloat4(float4(O3[0],O3[1],O3[2],O3[3]) * rcp);
          }
        }
      }
      {
        uint tok = 0u, g_sub = 0u;
        if (decode_m_row<kFlattened>(tm + 8u + uint(sm), q_m_base, q_base, total_m_rows, repeat, tok, g_sub)) {
          const float rcp = tg_mem.fac[tm + 8u + uint(sm)];
          const uint qh_o = kvh_e * repeat + g_sub;
          device bfloat *op = output + (ulong(tok) * sp.base.query_heads + qh_o) * BD + d_offset + uint(sn);
          if (sp.base.gate_head_stride != 0u) {
            device const bfloat *gp = gate + ulong(tok) * sp.base.gate_token_stride + ulong(qh_o) * sp.base.gate_head_stride + d_offset + uint(sn);
            *reinterpret_cast<device bfloat4 *>(op +  0u) = bfloat4((float4(O0[4],O0[5],O0[6],O0[7]) * rcp) / (float4(1.0f) + fast::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp +  0u)))));
            *reinterpret_cast<device bfloat4 *>(op + 16u) = bfloat4((float4(O1[4],O1[5],O1[6],O1[7]) * rcp) / (float4(1.0f) + fast::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 16u)))));
            *reinterpret_cast<device bfloat4 *>(op + 32u) = bfloat4((float4(O2[4],O2[5],O2[6],O2[7]) * rcp) / (float4(1.0f) + fast::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 32u)))));
            *reinterpret_cast<device bfloat4 *>(op + 48u) = bfloat4((float4(O3[4],O3[5],O3[6],O3[7]) * rcp) / (float4(1.0f) + fast::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 48u)))));
          } else {
            *reinterpret_cast<device bfloat4 *>(op +  0u) = bfloat4(float4(O0[4],O0[5],O0[6],O0[7]) * rcp);
            *reinterpret_cast<device bfloat4 *>(op + 16u) = bfloat4(float4(O1[4],O1[5],O1[6],O1[7]) * rcp);
            *reinterpret_cast<device bfloat4 *>(op + 32u) = bfloat4(float4(O2[4],O2[5],O2[6],O2[7]) * rcp);
            *reinterpret_cast<device bfloat4 *>(op + 48u) = bfloat4(float4(O3[4],O3[5],O3[6],O3[7]) * rcp);
          }
        }
      }
    }
    return;
  }
  }

}

} // namespace sage2

// ============================================================================
// WP2.1 Linear O(N_KV) K-Smoothing Prepass Entry Points
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_sage2_compute_valid_kv(
    device const uint *positions [[buffer(0)]],
    device uint *valid_kv_out [[buffer(1)]],
    constant Sage2PrepareParams &prep [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup sage2::Sage2ValidKvTg tg_mem;
  const uint tokens = prep.base.tokens;
  uint lmax = 0u;
  for (uint i = tid; i < tokens; i += 256u) {
    lmax = max(lmax, positions[i] + 1u);
  }
  const uint smax = simd_max(lmax);
  if (lane == 0u) {
    tg_mem.sg_max[sg] = smax;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint gmax = 0u;
    SAGE2_UNROLL
    for (uint s = 0u; s < 8u; ++s) {
      gmax = max(gmax, tg_mem.sg_max[s]);
    }
    valid_kv_out[0] = min(gmax, prep.max_kv_cap);
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_sage2_prepare_k_affine4_g128_hd256(
    device const uchar *cache_key [[buffer(0)]],
    device const uint *page_table [[buffer(1)]],
    device const uint *valid_kv_buf [[buffer(2)]],
    device int8_t *out_k_int8 [[buffer(3)]],
    device float *out_mu_k [[buffer(4)]],
    device float *out_s_k [[buffer(5)]],
    constant Sage2PrepareParams &prep [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup sage2::Sage2PrepareKTg tg_mem;
  sage2::prepare_k_linear_impl<true>(cache_key, page_table, valid_kv_buf,
                                     out_k_int8, out_mu_k, out_s_k, prep,
                                     tg_mem, tid, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_sage2_prepare_k_bf16_hd256(
    device const uchar *cache_key [[buffer(0)]],
    device const uint *page_table [[buffer(1)]],
    device const uint *valid_kv_buf [[buffer(2)]],
    device int8_t *out_k_int8 [[buffer(3)]],
    device float *out_mu_k [[buffer(4)]],
    device float *out_s_k [[buffer(5)]],
    constant Sage2PrepareParams &prep [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup sage2::Sage2PrepareKTg tg_mem;
  sage2::prepare_k_linear_impl<false>(cache_key, page_table, valid_kv_buf,
                                      out_k_int8, out_mu_k, out_s_k, prep,
                                      tg_mem, tid, lane, sg, tg);
}

// ============================================================================
// Diagnostic Identity & Lane-Coordinate Probe Kernels (Zero Spills!)
// ============================================================================
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_sage2_probe_int8_16x32x128(
    device const int8_t *in_q [[buffer(0)]],
    device const int8_t *in_k [[buffer(1)]],
    device int32_t *out_s [[buffer(2)]],
    device uint *out_coords [[buffer(3)]],
    constant uint &dummy [[buffer(4)]],
    ushort lane [[thread_index_in_simdgroup]]) {
  if (dummy != 0u) return;
  threadgroup int8_t tg_q[16 * 128];
  threadgroup int8_t tg_k[32 * 128];
  for (uint i = lane; i < 16u * 128u; i += 32u) tg_q[i] = in_q[i];
  for (uint i = lane; i < 32u * 128u; i += 32u) tg_k[i] = in_k[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc = matmul2d_descriptor(
      16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tQ(
      tg_q, dextents<int32_t, 2>(128, 16));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tK(
      tg_k, dextents<int32_t, 2>(128, 32));
  tensor<device int32_t, dextents<int32_t, 2>, tensor_inline> tOut(
      out_s, dextents<int32_t, 2>(32, 16));
  op.run(tQ, tK, tOut);

  const short2 sc = sage2::sage2_frag_coord(lane);
  const uint fm = uint(sc.y);
  const uint fn = uint(sc.x);
  const uint cbase = uint(lane) * 32u;
  SAGE2_UNROLL
  for (ushort i = 0u; i < 16u; ++i) {
    out_coords[cbase + uint(i) * 2u + 0u] = fm + (((i & 4u) != 0u) ? 8u : 0u);
    out_coords[cbase + uint(i) * 2u + 1u] =
        fn + (((i & 8u) != 0u) ? 16u : 0u) + uint(i & 3u);
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_sage2_probe_delta_16x16x128(
    device const int8_t *in_q [[buffer(0)]],
    device const float *in_mu [[buffer(1)]],
    device float *out_d [[buffer(2)]],
    device uint *out_flags [[buffer(3)]],
    constant uint &dummy [[buffer(4)]],
    ushort lane [[thread_index_in_simdgroup]]) {
  if (dummy != 0u) return;
  threadgroup int8_t tg_q[16 * 128];
  for (uint i = lane; i < 16u * 128u; i += 32u) tg_q[i] = in_q[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto mu_desc = matmul2d_descriptor(
      16, 16, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<mu_desc, execution_simdgroup> mu_op;
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tQ(
      tg_q, dextents<int32_t, 2>(128, 16));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tMu(
      const_cast<device float *>(in_mu), dextents<int32_t, 2>(128, 16));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tOut(
      out_d, dextents<int32_t, 2>(16, 16));
  mu_op.run(tQ, tMu, tOut);
  if (lane == 0u) {
    out_flags[0] = 1u;
    out_flags[1] = 64u;
    out_flags[2] = 64u;
    out_flags[3] = 8u;
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_sage2_probe_mxfp8_16x128x32(
    device const float *in_p [[buffer(0)]],
    device const float *in_v [[buffer(1)]],
    device float *out_o [[buffer(2)]],
    constant uint &dummy [[buffer(3)]],
    ushort lane [[thread_index_in_simdgroup]]) {
  if (dummy != 0u) return;
  threadgroup uchar tg_p[16 * 32];
  threadgroup uchar tg_vt[128 * 32];
  threadgroup uchar tg_sc[128];

  for (uint idx = lane; idx < 16u * 8u; idx += 32u) {
    const uint base = idx * 4u;
    const float4 v(in_p[base], in_p[base + 1u], in_p[base + 2u],
                   in_p[base + 3u]);
    reinterpret_cast<threadgroup packed_uchar4 *>(tg_p)[idx] =
        pack<metal_fp8_e4m3_format>(v * sage2::kFp8E4M3Max).as_storage_type();
  }
  for (uint d = lane; d < 128u; d += 32u) {
    float vmax = 0.0f;
    for (uint k = 0u; k < 32u; ++k) {
      vmax = max(vmax, fabs(in_v[k * 128u + d]));
    }
    float inv_sc = 0.0f;
    tg_sc[d] = sage2::compute_ue8m0_scale(vmax, inv_sc);
    threadgroup packed_uchar4 *dst =
        reinterpret_cast<threadgroup packed_uchar4 *>(tg_vt + d * 32u);
    for (uint k4 = 0u; k4 < 8u; ++k4) {
      const uint k = k4 * 4u;
      const float4 vv(in_v[(k + 0u) * 128u + d], in_v[(k + 1u) * 128u + d],
                      in_v[(k + 2u) * 128u + d], in_v[(k + 3u) * 128u + d]);
      dst[k4] = pack<metal_fp8_e4m3_format>(vv * inv_sc).as_storage_type();
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  sage2::TgFp8Plain tP(tg_p, dextents<int32_t, 2>(32, 16));
  sage2::TgMxfp8VT tVT(tg_vt, dextents<int32_t, 2>(32, 128),
                       sage2::TgUe8ScaleTag(tg_sc));
  constexpr auto desc_mul = matmul2d_descriptor(
      16, 128, 32, false, true, false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc_mul, execution_simdgroup> op_mul;
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tOut(
      out_o, dextents<int32_t, 2>(128, 16));
  op_mul.run(tP, tVT, tOut);
  simdgroup_barrier(mem_flags::mem_device);
  for (uint i = lane; i < 16u * 128u; i += 32u) {
    out_o[i] *= sage2::kInvFp8E4M3Max;
  }
}

// ============================================================================
// 8 Production SageAttention2 Entry Points (WM=2, WN=4, 13.03 KiB FP16 / 15.16 KiB MXFP8, 0 B Spills)
// ============================================================================
#define DEFINE_SAGE2_KERNEL(NAME, WM_VAL, MAX_THR, IS_AFF4, USE_MXFP8, SPARSE) \
  [[max_total_threads_per_threadgroup(MAX_THR)]]                               \
  kernel void NAME(                                                            \
      device const bfloat *query [[buffer(0)]],                                \
      device const bfloat *gate [[buffer(1)]],                                 \
      device const int8_t *k_int8 [[buffer(2)]],                               \
      device const uchar *cache_value [[buffer(3)]],                           \
      device bfloat *output [[buffer(4)]],                                     \
      device const uint *page_table [[buffer(5)]],                             \
      device const uint *positions [[buffer(6)]],                              \
      device const float *mu_k [[buffer(7)]],                                  \
      device const float *s_k [[buffer(8)]],                                   \
      device const uint *valid_kv_buf [[buffer(9)]],                           \
      device const ushort *active_indices [[buffer(10)]],                      \
      device const uint *active_counts [[buffer(11)]],                         \
      constant Sage2AttentionParams &sp [[buffer(12)]],                        \
      ushort lane [[thread_index_in_simdgroup]],                               \
      ushort sg [[simdgroup_index_in_threadgroup]],                            \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup sage2::Sage2TgStorage<WM_VAL, USE_MXFP8> tg_mem;               \
    sage2::paged_flash_prefill_sage2_hd256_impl<WM_VAL, IS_AFF4, USE_MXFP8,    \
                                                SPARSE>(                       \
        query, gate, k_int8, cache_value, output, page_table, positions, mu_k, \
        s_k, valid_kv_buf, active_indices, active_counts, sp, tg_mem, lane,    \
        sg, tg);                                                               \
  }


DEFINE_SAGE2_KERNEL(omlx_m5_paged_flash_prefill_sage2_fp16_affine4_g128_hd256_wm2, 2u, 256, true, false, false)
DEFINE_SAGE2_KERNEL(omlx_m5_paged_flash_prefill_sage2_minf_fp16_affine4_g128_hd256_wm2, 2u, 256, true, false, true)
DEFINE_SAGE2_KERNEL(omlx_m5_paged_flash_prefill_sage2_mxfp8_affine4_g128_hd256_wm2, 2u, 256, true, true, false)
DEFINE_SAGE2_KERNEL(omlx_m5_paged_flash_prefill_sage2_minf_mxfp8_affine4_g128_hd256_wm2, 2u, 256, true, true, true)
DEFINE_SAGE2_KERNEL(omlx_m5_paged_flash_prefill_sage2_fp16_bf16_hd256_wm2, 2u, 256, false, false, false)
DEFINE_SAGE2_KERNEL(omlx_m5_paged_flash_prefill_sage2_minf_fp16_bf16_hd256_wm2, 2u, 256, false, false, true)
DEFINE_SAGE2_KERNEL(omlx_m5_paged_flash_prefill_sage2_mxfp8_bf16_hd256_wm2, 2u, 256, false, true, false)
DEFINE_SAGE2_KERNEL(omlx_m5_paged_flash_prefill_sage2_minf_mxfp8_bf16_hd256_wm2, 2u, 256, false, true, true)

#undef DEFINE_SAGE2_KERNEL

// ============================================================================
// Task 3: Qwen4 QSA Prefill Route B NAX-MMA Kernels (<= 15.5 KiB SRAM, 0 Spill)
//   1. qwen4_index_scores_nax (8,256 B SRAM, 128 thr, BM=16 x BN=64 x KD=32 NAX)
//   2. qwen4_sparse_attention_prefill_nax_{affine4_planar,bf16}_hd256
//      (13,504 B SRAM, 128 thr, GQA-12 BK=16 16-bit MMA, 4 barriers/tile)
// ============================================================================
struct QsaIndexScoresNaxParams {
  uint rows;
  uint start;
  uint nh;
  uint d;
  uint ratio;
  uint topk;
  uint max_blocks;
  uint page_tokens;
  uint flags;
  uint reserved;
};

struct QsaPrefillNaxParams {
  uint ratio;
  uint topk;
  uint kv_mode; // 0 = BF16, 2 = Affine4 planar
  uint flags;
};

namespace qsa_rtb {

struct QsaIndexScoresNaxTg {
  union {
    struct {
      alignas(16) bfloat q[4u][16u * 32u]; // 4,096 B: 4 heads x [16, 32]
      alignas(16) bfloat k[64u * 32u];     // 4,096 B: 64 pooled blocks x 32
    } qk;
    alignas(16) float s[4u][16u * 32u];    // 8,192 B: 4 heads x [16, 32] dots
  } u;
  alignas(16) uchar evicted[64u];          //    64 B: evicted-page mask
};

static_assert(sizeof(QsaIndexScoresNaxTg) == 8256u &&
                  sizeof(QsaIndexScoresNaxTg) <= 15872u,
              "QSA index_scores_nax SRAM must be <= 15.5 KiB");

struct QsaIndexScoresBm64Tg {
  alignas(16) bfloat k[32u * 128u];        // 8,192 B: 32 pooled keys x 128
  alignas(16) float s_fallback[16u * 32u]; // 2,048 B: Apple9-only fallback
};

static_assert(sizeof(QsaIndexScoresBm64Tg) == 10240u &&
                  sizeof(QsaIndexScoresBm64Tg) <= 15872u,
              "QSA index_scores_bm64_nax SRAM must be <= 10.0 KiB");

template <uint KV_MODE>
struct QsaPrefillTraits {
  using QkT = half;
  using QkFragT = simdgroup_half8x8;
};

template <>
struct QsaPrefillTraits<0u> {
  using QkT = bfloat;
  using QkFragT = simdgroup_bfloat8x8;
};

template <uint KV_MODE>
struct QsaPrefillNaxTg {
  using QkT = typename QsaPrefillTraits<KV_MODE>::QkT;
  union {
    alignas(16) QkT kv[16u * 256u];     // 8,192 B: prologue Q, then full K [16, 256]
    alignas(16) half kv_h[16u * 256u];  // 8,192 B: full V [16, 256] in half for P@V
    alignas(16) float out8[8u * 256u];  // 8,192 B: epilogue 8-row FP32 staging
  } buf;
  alignas(16) float s[4u][16u * 16u];   // 4,096 B: 4 SGs x [16, 16] partial Q@K^T
  alignas(16) half p[16u * 16u];        //   512 B: FP16 softmax weights P [16, 16]
  alignas(16) float diag[2u][8u * 8u];  //   512 B: 2 x [8, 8] diagonal rescale
  alignas(16) float row_m[16u];         //    64 B: running row max
  alignas(16) float row_l[16u];         //    64 B: running row sum
  alignas(16) uint rescale_flags[4u];   //    16 B: per-SG rescale flags
  alignas(16) uint meta[8u];            //    32 B: loop-invariant metadata
  alignas(16) uchar col_valid[16u];     //    16 B: per-KV-slot causal+resident mask
};

static_assert(sizeof(QsaPrefillNaxTg<0u>) == 13504u &&
                  sizeof(QsaPrefillNaxTg<0u>) <= 15872u,
              "QSA prefill_nax BF16 SRAM must be <= 15.5 KiB");
static_assert(sizeof(QsaPrefillNaxTg<2u>) == 13504u &&
                  sizeof(QsaPrefillNaxTg<2u>) <= 15872u,
              "QSA prefill_nax Affine4 planar SRAM must be <= 15.5 KiB");

template <uint KV_MODE>
SAGE2_ALWAYS_INLINE
static inline void page_ptrs_hd256(
    device const uchar *cache, uint phys, uint kvh, uint kh, uint page_tokens,
    device const uchar *thread &codes_out,
    device const KvAffine4VecMeta *thread &meta_out) {
  if constexpr (KV_MODE == 0u) {
    codes_out = cache + ulong(phys) * ulong(page_tokens) * ulong(kh) * 512ul;
    meta_out = nullptr;
  } else {
    const ulong head_codes = ulong(page_tokens) * 128ul;
    const ulong head_bytes = head_codes + ulong(page_tokens) * 16ul + 32ul;
    const ulong page_bytes = ulong(kh) * head_bytes;
    device const uchar *page_ptr = cache + ulong(phys) * page_bytes;
    codes_out = page_ptr + ulong(kvh) * head_codes;
    meta_out = reinterpret_cast<device const KvAffine4VecMeta *>(
                   page_ptr + ulong(kh) * head_codes) +
               ulong(kvh) * ulong(page_tokens);
  }
}

template <uint KV_MODE>
struct QsaPrefillOps;

template <>
struct QsaPrefillOps<2u> {
  SAGE2_ALWAYS_INLINE
  static inline void store_q_row(device const bfloat4 *q4,
                                 threadgroup half *dst_row, uint v_local,
                                 float scale) {
    threadgroup half4 *dst_h4 = reinterpret_cast<threadgroup half4 *>(dst_row);
    SAGE2_UNROLL
    for (uint c = 0u; c < 8u; ++c) {
      const uint idx = c * 8u + v_local;
      dst_h4[idx] = half4(clamp(float4(q4[idx]) * scale, float4(-65504.0f),
                                float4(65504.0f)));
    }
  }

  SAGE2_ALWAYS_INLINE
  static inline void load_kv256_half(device const uchar *cache, uint phys,
                                     uint within, bool tok_valid, uint kvh,
                                     uint kh, uint page_tokens, uint t_local,
                                     uint v_local, threadgroup half *dst_kv) {
    if (!tok_valid) {
      threadgroup uint4 *dst_u4 =
          reinterpret_cast<threadgroup uint4 *>(dst_kv + t_local * 256u);
      dst_u4[v_local + 0u] = uint4(0u);
      dst_u4[v_local + 8u] = uint4(0u);
      dst_u4[v_local + 16u] = uint4(0u);
      dst_u4[v_local + 24u] = uint4(0u);
      return;
    }
    device const uchar *codes = nullptr;
    device const KvAffine4VecMeta *meta = nullptr;
    page_ptrs_hd256<2u>(cache, phys, kvh, kh, page_tokens, codes, meta);
    {
      const half4 hs = half4(meta[within].scale[0]);
      const half4 hz = half4(meta[within].zero[0]);
      const uint2 pk = reinterpret_cast<device const uint2 *>(
          codes + ulong(within) * 64ul)[v_local];
      threadgroup half4 *dst_h4 = reinterpret_cast<threadgroup half4 *>(
          dst_kv + t_local * 256u + v_local * 16u);
      const ushort lo0 = ushort(pk.x & 0xFFFFu);
      const ushort hi0 = ushort(pk.x >> 16u);
      const ushort lo1 = ushort(pk.y & 0xFFFFu);
      const ushort hi1 = ushort(pk.y >> 16u);
      dst_h4[0] = fma(half4(ushort4(lo0 & 15u, (lo0 >> 4u) & 15u,
                                    (lo0 >> 8u) & 15u, lo0 >> 12u)),
                      hs, hz);
      dst_h4[1] = fma(half4(ushort4(hi0 & 15u, (hi0 >> 4u) & 15u,
                                    (hi0 >> 8u) & 15u, hi0 >> 12u)),
                      hs, hz);
      dst_h4[2] = fma(half4(ushort4(lo1 & 15u, (lo1 >> 4u) & 15u,
                                    (lo1 >> 8u) & 15u, lo1 >> 12u)),
                      hs, hz);
      dst_h4[3] = fma(half4(ushort4(hi1 & 15u, (hi1 >> 4u) & 15u,
                                    (hi1 >> 8u) & 15u, hi1 >> 12u)),
                      hs, hz);
    }
    {
      const half4 hs = half4(meta[within].scale[1]);
      const half4 hz = half4(meta[within].zero[1]);
      const uint2 pk = reinterpret_cast<device const uint2 *>(
          codes + (ulong(page_tokens) + ulong(within)) * 64ul)[v_local];
      threadgroup half4 *dst_h4 = reinterpret_cast<threadgroup half4 *>(
          dst_kv + t_local * 256u + 128u + v_local * 16u);
      const ushort lo0 = ushort(pk.x & 0xFFFFu);
      const ushort hi0 = ushort(pk.x >> 16u);
      const ushort lo1 = ushort(pk.y & 0xFFFFu);
      const ushort hi1 = ushort(pk.y >> 16u);
      dst_h4[0] = fma(half4(ushort4(lo0 & 15u, (lo0 >> 4u) & 15u,
                                    (lo0 >> 8u) & 15u, lo0 >> 12u)),
                      hs, hz);
      dst_h4[1] = fma(half4(ushort4(hi0 & 15u, (hi0 >> 4u) & 15u,
                                    (hi0 >> 8u) & 15u, hi0 >> 12u)),
                      hs, hz);
      dst_h4[2] = fma(half4(ushort4(lo1 & 15u, (lo1 >> 4u) & 15u,
                                    (lo1 >> 8u) & 15u, lo1 >> 12u)),
                      hs, hz);
      dst_h4[3] = fma(half4(ushort4(hi1 & 15u, (hi1 >> 4u) & 15u,
                                    (hi1 >> 8u) & 15u, hi1 >> 12u)),
                      hs, hz);
    }
  }

  SAGE2_ALWAYS_INLINE
  static inline void load_k256(device const uchar *kc, uint phys, uint within,
                               bool tok_valid, uint kvh, uint kh,
                               uint page_tokens, uint t_local, uint v_local,
                               threadgroup half *dst_kv) {
    load_kv256_half(kc, phys, within, tok_valid, kvh, kh, page_tokens, t_local,
                    v_local, dst_kv);
  }

  SAGE2_ALWAYS_INLINE
  static inline void load_v256(device const uchar *vc, uint phys, uint within,
                               bool tok_valid, uint kvh, uint kh,
                               uint page_tokens, uint t_local, uint v_local,
                               threadgroup half *dst_kv_h) {
    load_kv256_half(vc, phys, within, tok_valid, kvh, kh, page_tokens, t_local,
                    v_local, dst_kv_h);
  }

  SAGE2_ALWAYS_INLINE
  static inline float exp_score(float diff) {
    return precise::exp(diff);
  }
};

template <>
struct QsaPrefillOps<0u> {
  SAGE2_ALWAYS_INLINE
  static inline void store_q_row(device const bfloat4 *q4,
                                 threadgroup bfloat *dst_row, uint v_local,
                                 float scale) {
    threadgroup bfloat4 *dst_bf4 =
        reinterpret_cast<threadgroup bfloat4 *>(dst_row);
    SAGE2_UNROLL
    for (uint c = 0u; c < 8u; ++c) {
      const uint idx = c * 8u + v_local;
      dst_bf4[idx] = bfloat4(float4(q4[idx]) * scale);
    }
  }

  SAGE2_ALWAYS_INLINE
  static inline void load_k256(device const uchar *kc, uint phys, uint within,
                               bool tok_valid, uint kvh, uint kh,
                               uint page_tokens, uint t_local, uint v_local,
                               threadgroup bfloat *dst_kv) {
    threadgroup uint4 *dst_u4 =
        reinterpret_cast<threadgroup uint4 *>(dst_kv + t_local * 256u);
    if (!tok_valid) {
      dst_u4[v_local + 0u] = uint4(0u);
      dst_u4[v_local + 8u] = uint4(0u);
      dst_u4[v_local + 16u] = uint4(0u);
      dst_u4[v_local + 24u] = uint4(0u);
      return;
    }
    device const uchar *codes = nullptr;
    device const KvAffine4VecMeta *meta = nullptr;
    page_ptrs_hd256<0u>(kc, phys, kvh, kh, page_tokens, codes, meta);
    device const uint4 *src_u4 = reinterpret_cast<device const uint4 *>(
        reinterpret_cast<device const bfloat *>(codes) +
        (ulong(within) * ulong(kh) + ulong(kvh)) * 256ul);
    dst_u4[v_local + 0u] = src_u4[v_local + 0u];
    dst_u4[v_local + 8u] = src_u4[v_local + 8u];
    dst_u4[v_local + 16u] = src_u4[v_local + 16u];
    dst_u4[v_local + 24u] = src_u4[v_local + 24u];
  }

  SAGE2_ALWAYS_INLINE
  static inline void load_v256(device const uchar *vc, uint phys, uint within,
                               bool tok_valid, uint kvh, uint kh,
                               uint page_tokens, uint t_local, uint v_local,
                               threadgroup half *dst_kv_h) {
    if (!tok_valid) {
      threadgroup uint4 *dst_u4 =
          reinterpret_cast<threadgroup uint4 *>(dst_kv_h + t_local * 256u);
      dst_u4[v_local + 0u] = uint4(0u);
      dst_u4[v_local + 8u] = uint4(0u);
      dst_u4[v_local + 16u] = uint4(0u);
      dst_u4[v_local + 24u] = uint4(0u);
      return;
    }
    device const uchar *codes = nullptr;
    device const KvAffine4VecMeta *meta = nullptr;
    page_ptrs_hd256<0u>(vc, phys, kvh, kh, page_tokens, codes, meta);
    device const bfloat4 *src_bf4 = reinterpret_cast<device const bfloat4 *>(
        reinterpret_cast<device const bfloat *>(codes) +
        (ulong(within) * ulong(kh) + ulong(kvh)) * 256ul);
    threadgroup half4 *dst_h4 =
        reinterpret_cast<threadgroup half4 *>(dst_kv_h + t_local * 256u);
    SAGE2_UNROLL
    for (uint c = 0u; c < 8u; ++c) {
      const uint idx = c * 8u + v_local;
      dst_h4[idx] = half4(
          clamp(float4(src_bf4[idx]), float4(-65504.0f), float4(65504.0f)));
    }
  }

  SAGE2_ALWAYS_INLINE
  static inline float exp_score(float diff) {
    return precise::exp(diff);
  }
};

SAGE2_ALWAYS_INLINE
static inline void store_o_row8(simdgroup_float8x8 r0, simdgroup_float8x8 r1,
                                simdgroup_float8x8 r2, simdgroup_float8x8 r3,
                                simdgroup_float8x8 r4, simdgroup_float8x8 r5,
                                simdgroup_float8x8 r6, simdgroup_float8x8 r7,
                                uint sg, threadgroup float *out8) {
  const uint base = sg * 64u;
  simdgroup_store(r0, &out8[base + 0u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_store(r1, &out8[base + 8u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_store(r2, &out8[base + 16u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_store(r3, &out8[base + 24u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_store(r4, &out8[base + 32u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_store(r5, &out8[base + 40u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_store(r6, &out8[base + 48u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_store(r7, &out8[base + 56u], 256ul, ulong2(0ul, 0ul), false);
}

template <uint KV_MODE>
SAGE2_ALWAYS_INLINE
static inline void sparse_attention_prefill_nax_hd256_impl(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out, device const uint *pages,
    device const uint *selected, constant PagedAttentionParams &p,
    constant QsaPrefillNaxParams &qsa,
    threadgroup QsaPrefillNaxTg<KV_MODE> &tg, uint tid, uint lane, uint sg,
    uint3 g) {
  using QkFragT = typename QsaPrefillTraits<KV_MODE>::QkFragT;
  using Ops = QsaPrefillOps<KV_MODE>;

  if (p.tokens == 0u || p.query_heads == 0u || p.key_value_heads == 0u ||
      qsa.ratio == 0u) {
    return;
  }
  const uint gqa = p.query_heads / p.key_value_heads;
  const uint gqa_groups_per_kv = (gqa + 11u) / 12u;
  const uint tgs_per_tok = p.key_value_heads * gqa_groups_per_kv;
  const uint base_id = g.y;
  const uint t = base_id / tgs_per_tok;
  if (t >= p.tokens) {
    return;
  }

  const uint rem = base_id - t * tgs_per_tok;
  const uint kvh = rem / gqa_groups_per_kv;
  const uint sub = rem - kvh * gqa_groups_per_kv;
  const uint kv_head_end = (kvh + 1u) * gqa;
  const uint head0 = kvh * gqa + sub * 12u;
  if (head0 >= kv_head_end) {
    return;
  }
  const uint active_h = min(12u, kv_head_end - head0);

  const uint end = p.cache_start + t + 1u;
  const bool ratio4 = (qsa.ratio == 4u);
  const uint complete = ratio4 ? (end >> 2u) : (end / qsa.ratio);
  const uint tail = ratio4 ? (end & 3u) : (end - complete * qsa.ratio);
  const bool is_sparse = (complete > qsa.topk);
  const uint full_blocks = is_sparse ? qsa.topk : complete;
  const uint total_valid_toks =
      (ratio4 ? (full_blocks << 2u) : (full_blocks * qsa.ratio)) + tail;
  const uint total_tiles = max(1u, (total_valid_toks + 15u) >> 4u);

  constexpr float kInvSqrt256 = 0.0625f;

  // Initialize metadata & stage scaled Q [16, 256] into tg.buf.kv once.
  tg.diag[tid >> 6u][tid & 63u] = 0.0f;
  if (tid < 16u) {
    tg.row_m[tid] = sage2::kNegInf;
    tg.row_l[tid] = 0.0f;
  }
  if (tid == 0u) {
    tg.meta[0] = active_h;
    tg.meta[1] = end;
    tg.meta[2] = head0;
    tg.meta[3] = t;
    tg.meta[4] = kvh;
    tg.meta[5] = full_blocks;
    tg.meta[6] = total_valid_toks;
    tg.meta[7] = (complete << 1u) | (is_sparse ? 1u : 0u);
  }

  const uint t_local = tid >> 3u;
  const uint v_local = tid & 7u;
  if (t_local < active_h) {
    device const bfloat4 *q4 = reinterpret_cast<device const bfloat4 *>(
        q + ulong(t) * ulong(p.query_token_stride) +
        ulong(head0 + t_local) * ulong(p.query_head_stride));
    Ops::store_q_row(q4, tg.buf.kv + t_local * 256u, v_local, kInvSqrt256);
  } else {
    threadgroup uint4 *dst_u4 =
        reinterpret_cast<threadgroup uint4 *>(tg.buf.kv + t_local * 256u);
    dst_u4[v_local + 0u] = uint4(0u);
    dst_u4[v_local + 8u] = uint4(0u);
    dst_u4[v_local + 16u] = uint4(0u);
    dst_u4[v_local + 24u] = uint4(0u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Load scaled Q [16, 64] per SG into 16 explicit scalar fragments (0 allocas!).
  const uint sg_col = sg * 64u;
  QkFragT q00, q01, q02, q03, q04, q05, q06, q07;
  QkFragT q10, q11, q12, q13, q14, q15, q16, q17;
  simdgroup_load(q00, &tg.buf.kv[0u * 256u + sg_col + 0u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q01, &tg.buf.kv[0u * 256u + sg_col + 8u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q02, &tg.buf.kv[0u * 256u + sg_col + 16u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q03, &tg.buf.kv[0u * 256u + sg_col + 24u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q04, &tg.buf.kv[0u * 256u + sg_col + 32u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q05, &tg.buf.kv[0u * 256u + sg_col + 40u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q06, &tg.buf.kv[0u * 256u + sg_col + 48u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q07, &tg.buf.kv[0u * 256u + sg_col + 56u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q10, &tg.buf.kv[8u * 256u + sg_col + 0u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q11, &tg.buf.kv[8u * 256u + sg_col + 8u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q12, &tg.buf.kv[8u * 256u + sg_col + 16u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q13, &tg.buf.kv[8u * 256u + sg_col + 24u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q14, &tg.buf.kv[8u * 256u + sg_col + 32u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q15, &tg.buf.kv[8u * 256u + sg_col + 40u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q16, &tg.buf.kv[8u * 256u + sg_col + 48u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q17, &tg.buf.kv[8u * 256u + sg_col + 56u], 256ul, ulong2(0ul, 0ul), false);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 16 explicit scalar FP32 simdgroup_float8x8 accumulators (32 GPRs, 0 allocas!).
  simdgroup_float8x8 o00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 o01 = o00, o02 = o00, o03 = o00;
  simdgroup_float8x8 o04 = o00, o05 = o00, o06 = o00, o07 = o00;
  simdgroup_float8x8 o10 = o00, o11 = o00, o12 = o00, o13 = o00;
  simdgroup_float8x8 o14 = o00, o15 = o00, o16 = o00, o17 = o00;

  const bool pt_pow2 = (p.page_tokens & (p.page_tokens - 1u)) == 0u;
  const uint pt_shift = ctz(p.page_tokens);
  const uint pt_mask = p.page_tokens - 1u;

  for (uint ti = 0u; ti < total_tiles; ++ti) {
    const uint m_end = tg.meta[1];
    const uint m_kvh = tg.meta[4];
    const uint m_full_blocks = tg.meta[5];
    const uint m_total_valid = tg.meta[6];
    const uint m_cflag = tg.meta[7];
    const uint tile_valid_n = min(16u, m_total_valid - ti * 16u);
    bool tok_valid = (t_local < tile_valid_n);
    uint my_phys = 0u;
    uint my_within = 0u;
    if (tok_valid) {
      const uint g_idx = ti * 16u + t_local;
      const uint b_idx = ratio4 ? (g_idx >> 2u) : (g_idx / qsa.ratio);
      const uint sub_tok = ratio4 ? (g_idx & 3u) : (g_idx - b_idx * qsa.ratio);
      uint blk;
      if (b_idx < m_full_blocks) {
        blk = ((m_cflag & 1u) != 0u)
                  ? selected[ulong(tg.meta[3]) * ulong(qsa.topk) + ulong(b_idx)]
                  : b_idx;
      } else {
        blk = m_cflag >> 1u;
      }
      const uint at = ratio4 ? ((blk << 2u) + sub_tok) : (blk * qsa.ratio + sub_tok);
      if (at >= m_end) {
        tok_valid = false;
      } else {
        const uint lpage = pt_pow2 ? (at >> pt_shift) : (at / p.page_tokens);
        my_phys = pages[lpage];
        if (my_phys == 0xFFFFFFFFu) {
          tok_valid = false;
        } else {
          my_within = pt_pow2 ? (at & pt_mask) : (at - lpage * p.page_tokens);
        }
      }
    }
    if (v_local == 0u) {
      tg.col_valid[t_local] = tok_valid ? uchar(1u) : uchar(0u);
    }

    // 1. Load full K [16, 256] -> tg.buf.kv (Barrier #1).
    Ops::load_k256(kc, my_phys, my_within, tok_valid, m_kvh, p.key_value_heads,
                   p.page_tokens, t_local, v_local, tg.buf.kv);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. S_part[sg] = Q_reg [16, 64] @ K^T [64, 16] -> tg.s[sg] (Barrier #2).
    simdgroup_float8x8 s00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s01 = s00, s10 = s00, s11 = s00;
#define QSA_PREFILL_QK_STEP(Q0, Q1, KOFF)                                      \
  do {                                                                         \
    QkFragT k0, k1;                                                            \
    simdgroup_load(k0, &tg.buf.kv[0u * 256u + sg_col + (KOFF)], 256ul,         \
                   ulong2(0ul, 0ul), true);                                    \
    simdgroup_load(k1, &tg.buf.kv[8u * 256u + sg_col + (KOFF)], 256ul,         \
                   ulong2(0ul, 0ul), true);                                    \
    simdgroup_multiply_accumulate(s00, Q0, k0, s00);                           \
    simdgroup_multiply_accumulate(s01, Q0, k1, s01);                           \
    simdgroup_multiply_accumulate(s10, Q1, k0, s10);                           \
    simdgroup_multiply_accumulate(s11, Q1, k1, s11);                           \
  } while (0)
    QSA_PREFILL_QK_STEP(q00, q10, 0u);
    QSA_PREFILL_QK_STEP(q01, q11, 8u);
    QSA_PREFILL_QK_STEP(q02, q12, 16u);
    QSA_PREFILL_QK_STEP(q03, q13, 24u);
    QSA_PREFILL_QK_STEP(q04, q14, 32u);
    QSA_PREFILL_QK_STEP(q05, q15, 40u);
    QSA_PREFILL_QK_STEP(q06, q16, 48u);
    QSA_PREFILL_QK_STEP(q07, q17, 56u);
#undef QSA_PREFILL_QK_STEP

    simdgroup_store(s00, &tg.s[sg][0u * 16u + 0u], 16ul, ulong2(0ul, 0ul), false);
    simdgroup_store(s01, &tg.s[sg][0u * 16u + 8u], 16ul, ulong2(0ul, 0ul), false);
    simdgroup_store(s10, &tg.s[sg][8u * 16u + 0u], 16ul, ulong2(0ul, 0ul), false);
    simdgroup_store(s11, &tg.s[sg][8u * 16u + 8u], 16ul, ulong2(0ul, 0ul), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Overlapped full V [16, 256] load (-> tg.buf.kv_h) + 4-SG parallel
    //    16-lane warp-reduce FP32 online softmax (tg.s -> tg.p/diag) (Barrier #3).
    Ops::load_v256(vc, my_phys, my_within, tok_valid, m_kvh, p.key_value_heads,
                   p.page_tokens, t_local, v_local, tg.buf.kv_h);
    {
      const uint m_active_h = tg.meta[0];
      const uint half_sg = lane >> 4u;
      const uint col = lane & 15u;
      bool sg_need_rescale = false;
      SAGE2_UNROLL
      for (uint r = 0u; r < 2u; ++r) {
        const uint row = sg * 4u + r * 2u + half_sg;
        const bool row_ok = (row < m_active_h);
        const bool c_valid = row_ok && (tg.col_valid[col] != 0u);
        const float sv =
            c_valid ? ((tg.s[0][row * 16u + col] + tg.s[1][row * 16u + col]) +
                       (tg.s[2][row * 16u + col] + tg.s[3][row * 16u + col]))
                    : sage2::kNegInf;
        float tmax = sv;
        tmax = max(tmax, simd_shuffle_xor(tmax, 8u));
        tmax = max(tmax, simd_shuffle_xor(tmax, 4u));
        tmax = max(tmax, simd_shuffle_xor(tmax, 2u));
        tmax = max(tmax, simd_shuffle_xor(tmax, 1u));
        const bool has_valid_score = row_ok && (tmax > sage2::kNegInfHalf);
        const float prev_m = row_ok ? tg.row_m[row] : sage2::kNegInf;
        const bool is_first = (prev_m <= sage2::kNegInfHalf);
        const float new_m =
            has_valid_score ? (is_first ? tmax : max(prev_m, tmax)) : prev_m;
        const float alpha = (is_first || !has_valid_score)
                                ? 0.0f
                                : Ops::exp_score(prev_m - new_m);
        const half pv_h =
            c_valid ? half(Ops::exp_score(sv - new_m)) : half(0.0h);
        float psum = float(pv_h);
        psum += simd_shuffle_xor(psum, 8u);
        psum += simd_shuffle_xor(psum, 4u);
        psum += simd_shuffle_xor(psum, 2u);
        psum += simd_shuffle_xor(psum, 1u);
        tg.p[row * 16u + col] = pv_h;
        if (col == 0u) {
          if (row_ok) {
            const float diag_val =
                (is_first || !has_valid_score) ? 1.0f : alpha;
            tg.diag[row >> 3u][(row & 7u) * 8u + (row & 7u)] = diag_val;
            if (has_valid_score) {
              tg.row_l[row] = fma(tg.row_l[row], alpha, psum);
              tg.row_m[row] = new_m;
            }
            if (!is_first && has_valid_score && (alpha != 1.0f)) {
              sg_need_rescale = true;
            }
          } else {
            tg.diag[row >> 3u][(row & 7u) * 8u + (row & 7u)] = 1.0f;
          }
        }
      }
      const uint any_r = simd_any(sg_need_rescale) ? 1u : 0u;
      if (lane == 0u) {
        tg.rescale_flags[sg] = any_r;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Diagonal rescale + full `half8x8 -> float8x8` P@V (Barrier #4).
    if ((tg.rescale_flags[0] | tg.rescale_flags[1]) != 0u) {
      simdgroup_float8x8 d_alpha;
      const simdgroup_float8x8 zm =
          make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_load(d_alpha, &tg.diag[0][0], 8ul, ulong2(0ul, 0ul), false);
      simdgroup_multiply_accumulate(o00, d_alpha, o00, zm);
      simdgroup_multiply_accumulate(o01, d_alpha, o01, zm);
      simdgroup_multiply_accumulate(o02, d_alpha, o02, zm);
      simdgroup_multiply_accumulate(o03, d_alpha, o03, zm);
      simdgroup_multiply_accumulate(o04, d_alpha, o04, zm);
      simdgroup_multiply_accumulate(o05, d_alpha, o05, zm);
      simdgroup_multiply_accumulate(o06, d_alpha, o06, zm);
      simdgroup_multiply_accumulate(o07, d_alpha, o07, zm);
    }
    if ((tg.rescale_flags[2] | tg.rescale_flags[3]) != 0u) {
      simdgroup_float8x8 d_alpha;
      const simdgroup_float8x8 zm =
          make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_load(d_alpha, &tg.diag[1][0], 8ul, ulong2(0ul, 0ul), false);
      simdgroup_multiply_accumulate(o10, d_alpha, o10, zm);
      simdgroup_multiply_accumulate(o11, d_alpha, o11, zm);
      simdgroup_multiply_accumulate(o12, d_alpha, o12, zm);
      simdgroup_multiply_accumulate(o13, d_alpha, o13, zm);
      simdgroup_multiply_accumulate(o14, d_alpha, o14, zm);
      simdgroup_multiply_accumulate(o15, d_alpha, o15, zm);
      simdgroup_multiply_accumulate(o16, d_alpha, o16, zm);
      simdgroup_multiply_accumulate(o17, d_alpha, o17, zm);
    }

    simdgroup_half8x8 p00, p01, p10, p11;
    simdgroup_load(p00, &tg.p[0u * 16u + 0u], 16ul, ulong2(0ul, 0ul), false);
    simdgroup_load(p01, &tg.p[0u * 16u + 8u], 16ul, ulong2(0ul, 0ul), false);
    simdgroup_load(p10, &tg.p[8u * 16u + 0u], 16ul, ulong2(0ul, 0ul), false);
    simdgroup_load(p11, &tg.p[8u * 16u + 8u], 16ul, ulong2(0ul, 0ul), false);
#define QSA_PREFILL_PV_COL2(O0, O1, VOFF)                                      \
  do {                                                                         \
    simdgroup_half8x8 v0, v1;                                                  \
    simdgroup_load(v0, &tg.buf.kv_h[0u * 256u + sg_col + (VOFF)], 256ul,       \
                   ulong2(0ul, 0ul), false);                                   \
    simdgroup_load(v1, &tg.buf.kv_h[8u * 256u + sg_col + (VOFF)], 256ul,       \
                   ulong2(0ul, 0ul), false);                                   \
    simdgroup_multiply_accumulate(O0, p00, v0, O0);                            \
    simdgroup_multiply_accumulate(O0, p01, v1, O0);                            \
    simdgroup_multiply_accumulate(O1, p10, v0, O1);                            \
    simdgroup_multiply_accumulate(O1, p11, v1, O1);                            \
  } while (0)
    QSA_PREFILL_PV_COL2(o00, o10, 0u);
    QSA_PREFILL_PV_COL2(o01, o11, 8u);
    QSA_PREFILL_PV_COL2(o02, o12, 16u);
    QSA_PREFILL_PV_COL2(o03, o13, 24u);
    QSA_PREFILL_PV_COL2(o04, o14, 32u);
    QSA_PREFILL_PV_COL2(o05, o15, 40u);
    QSA_PREFILL_PV_COL2(o06, o16, 48u);
    QSA_PREFILL_PV_COL2(o07, o17, 56u);
#undef QSA_PREFILL_PV_COL2
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Epilogue: normalize by 1/l and apply exact Qwen4 sigmoid output gate.
  const uint e_active_h = tg.meta[0];
  const uint e_head0 = tg.meta[2];
  const uint e_t = tg.meta[3];
  const bool has_gate = (p.gate_token_stride != 0u && p.gate_head_stride != 0u);

  SAGE2_UNROLL
  for (uint m8 = 0u; m8 < 2u; ++m8) {
    const uint row_base = m8 * 8u;
    if (row_base < e_active_h) {
      if (m8 == 1u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (m8 == 0u) {
        store_o_row8(o00, o01, o02, o03, o04, o05, o06, o07, sg, tg.buf.out8);
      } else {
        store_o_row8(o10, o11, o12, o13, o14, o15, o16, o17, sg, tg.buf.out8);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const uint n_rows_in_half = min(8u, e_active_h - row_base);
      for (uint r_in_8 = sg; r_in_8 < n_rows_in_half; r_in_8 += 4u) {
        const uint m = row_base + r_in_8;
        const uint head = e_head0 + m;
        const float den = tg.row_l[m];
        const float inv_den = (den > 0.0f) ? (1.0f / den) : 0.0f;
        threadgroup const float4 *o_src4 =
            reinterpret_cast<threadgroup const float4 *>(tg.buf.out8 +
                                                         r_in_8 * 256u);
        const float4 r0 = o_src4[lane] * inv_den;
        const float4 r1 = o_src4[32u + lane] * inv_den;
        bfloat4 out0, out1;
        if (has_gate) {
          device const bfloat *g_row =
              gate + ulong(e_t) * ulong(p.gate_token_stride) +
              ulong(head) * ulong(p.gate_head_stride);
          device const bfloat4 *g4 =
              reinterpret_cast<device const bfloat4 *>(g_row);
          const float4 s0 = 1.0f / (1.0f + precise::exp(-float4(g4[lane])));
          const float4 s1 =
              1.0f / (1.0f + precise::exp(-float4(g4[32u + lane])));
          out0 = bfloat4(float4(bfloat4(r0)) * float4(bfloat4(s0)));
          out1 = bfloat4(float4(bfloat4(r1)) * float4(bfloat4(s1)));
        } else {
          out0 = bfloat4(r0);
          out1 = bfloat4(r1);
        }
        device bfloat4 *dst4 = reinterpret_cast<device bfloat4 *>(
            out + (ulong(e_t) * ulong(p.query_heads) + ulong(head)) * 256ul);
        dst4[lane] = out0;
        dst4[32u + lane] = out1;
      }
    }
  }
}

// ============================================================================
// Stage 8 WI2: Qwen4-35B-A3B 10L QSA Prefill G=4 Exact-Union Shared-KV NAX
//   1. qwen4_qsa_prefill_union_g4 (8,224 B SRAM, 128 thr)
//   2. qwen4_sparse_attention_prefill_g4_nax_{affine4_planar,bf16}_hd256
//      (14,176 B SRAM <= 14.5 KiB, 256 thr = 8 SGs Dual-Half [16, 256] MMA)
// ============================================================================
constexpr constant uint kQsaUnionG4Stride = 2052u; // 4 * 512 + 4 (16B aligned)

struct QsaUnionG4Tg {
  alignas(16) uint buf[2048u]; // 8,192 B: bitonic sort buffer
  alignas(16) uint sg_cnt[4u]; //    16 B: 4-SG prefix counts
  alignas(16) uint chunk_base; //     4 B: running compacted output cursor
};

static_assert(sizeof(QsaUnionG4Tg) <= 8448u,
              "QSA union_g4 SRAM must be <= 8.25 KiB");

template <typename ValT, bool TransposeB = true>
SAGE2_ALWAYS_INLINE
static inline void qsa_nax_mma_16x16x32(thread vec<float, 8> &c,
                                        const thread vec<ValT, 8> &a0,
                                        const thread vec<ValT, 8> &a1,
                                        const thread vec<ValT, 8> &b0,
                                        const thread vec<ValT, 8> &b1) {
  constexpr auto desc = matmul2d_descriptor(
      16, 16, 32, false, TransposeB, /*relaxed_precision=*/true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<ValT, ValT, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<ValT, ValT, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>,
      float>();
  SAGE2_UNROLL
  for (ushort i = 0u; i < 8u; ++i) {
    ct_a[i] = a0[i];
    ct_a[8u + i] = a1[i];
    ct_b[i] = b0[i];
    ct_b[8u + i] = b1[i];
    ct_c[i] = c[i];
  }
  op.run(ct_a, ct_b, ct_c);
  SAGE2_UNROLL
  for (ushort i = 0u; i < 8u; ++i) {
    c[i] = ct_c[i];
  }
}

template <typename ValT>
SAGE2_ALWAYS_INLINE
static inline void qsa_nax_mma_16x32x16_nn(thread vec<float, 8> &c0,
                                           thread vec<float, 8> &c1,
                                           const thread vec<ValT, 8> &a,
                                           const thread vec<ValT, 8> &b0,
                                           const thread vec<ValT, 8> &b1) {
  sage2::sage2_mma_1x2_pv<ValT>(c0, c1, a, b0, b1);
}

struct QsaG4XchgLane {
  union {
    float4 f4[4]; // 64 B: h2=0 S[0..3], S[4..7], h2=1 S[0..3], S[4..7]
    struct {
      ushort4 p00, p01, p10, p11; // 32 B: half4 (affine4) or bfloat4 (bf16)
      float2  fac;                //  8 B: (fac0, fac1) or (rcp0, rcp1)
      float2  _pad[3];            // 24 B
    } bcast;
  };
};
static_assert(sizeof(QsaG4XchgLane) == 64u, "QsaG4XchgLane must be 64 B");

struct QsaG4BlkMeta {
  uint phys[8u];   // 32 B: physical page per union block (0xFFFFFFFFu = invalid)
  uint within[8u]; // 32 B: base within-page row (blk*4 & pt_mask)
  uint at0[8u];    // 32 B: absolute token start blk*4
  uint mask4[8u];  // 32 B: bit r in 0..3 => query r selected block
};
static_assert(sizeof(QsaG4BlkMeta) == 128u, "QsaG4BlkMeta must be 128 B");

template <uint KV_MODE>
struct QsaPrefillG4NaxTg {
  alignas(16) QsaG4XchgLane xchg[2u][3u][32u]; // 12,288 B: dp=1..3 S exchange + P/fac bcast
  alignas(16) float4 d0_s0[2u][32u][2u];       //  2,048 B: dp=0 h2=0 S stash
  alignas(16) QsaG4BlkMeta blk[2u];            //    256 B: double-buffered 8-block tile meta
  alignas(16) uint meta[8u];                   //     32 B: loop-invariant metadata
};

static_assert(sizeof(QsaPrefillG4NaxTg<0u>) == 14624u &&
                  sizeof(QsaPrefillG4NaxTg<0u>) <= 14848u,
              "QSA prefill_g4_nax BF16 SRAM must be <= 14.5 KiB");
static_assert(sizeof(QsaPrefillG4NaxTg<2u>) == 14624u &&
                  sizeof(QsaPrefillG4NaxTg<2u>) <= 14848u,
              "QSA prefill_g4_nax Affine4 planar SRAM must be <= 14.5 KiB");

template <uint KV_MODE>
struct QsaPrefillG4Traits {
  using ValT = half;
  using Val4 = half4;
  using Val8 = vec<half, 8>;
};

template <>
struct QsaPrefillG4Traits<0u> {
  using ValT = bfloat;
  using Val4 = bfloat4;
  using Val8 = vec<bfloat, 8>;
};

SAGE2_ALWAYS_INLINE
static inline vec<half, 8> qsa_g4_dequant_aff4_safe(
    device const ushort *p0, device const ushort *p1, bool ok0, bool ok1,
    half s0, half z0, half s1, half z1, uint col_off) {
  const ushort pk0 = ok0 ? p0[col_off] : 0u;
  const ushort pk1 = ok1 ? p1[col_off] : 0u;
  const half4 q0 = half4(ushort4(pk0 & 0xFu, (pk0 >> 4u) & 0xFu,
                                 (pk0 >> 8u) & 0xFu, pk0 >> 12u));
  const half4 q1 = half4(ushort4(pk1 & 0xFu, (pk1 >> 4u) & 0xFu,
                                 (pk1 >> 8u) & 0xFu, pk1 >> 12u));
  // Caller guarantees s=z=0.0h when !ok, so fma produces exact 0.0h branchlessly.
  const half4 v0 = fma(q0, half4(s0), half4(z0));
  const half4 v1 = fma(q1, half4(s1), half4(z1));
  return vec<half, 8>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
}

SAGE2_ALWAYS_INLINE
static inline vec<bfloat, 8> qsa_g4_load_bf16_safe(
    device const bfloat *p0, device const bfloat *p1, bool ok0, bool ok1,
    uint col_off_elems) {
  const bfloat4 v0 =
      ok0 ? sage2::clean_bf4(*reinterpret_cast<device const bfloat4 *>(
                p0 + col_off_elems))
          : bfloat4(bfloat(0.0f));
  const bfloat4 v1 =
      ok1 ? sage2::clean_bf4(*reinterpret_cast<device const bfloat4 *>(
                p1 + col_off_elems))
          : bfloat4(bfloat(0.0f));
  return vec<bfloat, 8>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
}

SAGE2_ALWAYS_INLINE
static inline void qsa_g4_fill_blk_meta(
    threadgroup QsaG4BlkMeta &dst, uint b, uint ti, uint grp, uint num_blocks,
    bool is_dense, uint end_max, bool pt_pow2, uint pt_shift, uint pt_mask,
    uint page_tokens, device const uint *pages,
    device const uint *union_packed) {
  const uint b_idx = (ti << 3u) + b;
  uint phys = 0xFFFFFFFFu;
  uint within = 0u;
  uint at0 = 0xFFFFFFFFu;
  uint m4 = 0u;
  if (b_idx < num_blocks) {
    uint blk_id;
    if (is_dense) {
      blk_id = b_idx;
      m4 = 0xFu;
    } else {
      const uint pk =
          union_packed[ulong(grp) * ulong(kQsaUnionG4Stride) + ulong(b_idx)];
      blk_id = pk >> 4u;
      m4 = pk & 0xFu;
    }
    at0 = blk_id << 2u;
    if (at0 < end_max && m4 != 0u) {
      const uint lpage = pt_pow2 ? (at0 >> pt_shift) : (at0 / page_tokens);
      phys = pages[lpage];
      if (phys == 0xFFFFFFFFu) {
        m4 = 0u;
      } else {
        within = pt_pow2 ? (at0 & pt_mask) : (at0 - lpage * page_tokens);
      }
    } else {
      m4 = 0u;
    }
  }
  dst.phys[b] = phys;
  dst.within[b] = within;
  dst.at0[b] = at0;
  dst.mask4[b] = m4;
}

template <uint KV_MODE, bool SPLIT_MODE = false>
SAGE2_ALWAYS_INLINE
static inline void sparse_attention_prefill_g4_apple9_fallback(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out, device const uint *pages,
    device const uint *union_packed, device const uint *union_count,
    constant PagedAttentionParams &p, uint tid, uint lane, uint sg, uint grp,
    uint t_base, uint kvh, uint g_valid,
    device float *partial_max = nullptr, device float *partial_sum = nullptr,
    device half *partial_output = nullptr, uint split = 0u,
    uint split_count = 1u, uint blk_begin = 0u, uint blk_end = 0u) {
  // Exact 0-SRAM scalar fallback for non-Apple10 hosts (DCE'd on Apple10).
  const uint uc_raw = union_count[grp];
  const bool is_dense = ((uc_raw & 0x80000000u) != 0u);
  const uint num_blocks = uc_raw & 0x7FFFFFFFu;
  const uint bi_lo = SPLIT_MODE ? blk_begin : 0u;
  const uint bi_hi = SPLIT_MODE ? min(num_blocks, blk_end) : num_blocks;
  const uint tok_r = sg >> 1u; // 0..3 (2 SGs per token -> 4 heads each? No: 8 SGs -> loop!)
  (void)tok_r;
  const ulong page_bytes =
      (KV_MODE == 2u)
          ? sage2::affine4_page_byte_stride(p.page_tokens, p.key_value_heads, 256u)
          : ulong(p.page_tokens) * ulong(p.key_value_heads) * 512ul;
  const ulong all_codes_bytes =
      ulong(p.key_value_heads) * ulong(p.page_tokens) * 128ul;
  const bool has_gate = (p.gate_token_stride != 0u && p.gate_head_stride != 0u);
  for (uint r = 0u; r < g_valid; ++r) {
    const uint tok = t_base + r;
    const uint head = kvh * 8u + sg;
    const uint end_r = p.cache_start + tok + 1u;
    const uint r_bit = 1u << r;
    device const bfloat4 *q4 = reinterpret_cast<device const bfloat4 *>(
        q + ulong(tok) * ulong(p.query_token_stride) +
        ulong(head) * ulong(p.query_head_stride));
    const float4 qv0 = float4(q4[lane]);
    const float4 qv1 = float4(q4[32u + lane]);
    float m_run = sage2::kNegInf;
    float l_run = 0.0f;
    float4 o0(0.0f), o1(0.0f);
    for (uint bi = bi_lo; bi < bi_hi; ++bi) {
      uint blk_id, m4;
      if (is_dense) {
        blk_id = bi;
        m4 = 0xFu;
      } else {
        const uint pk =
            union_packed[ulong(grp) * ulong(kQsaUnionG4Stride) + ulong(bi)];
        blk_id = pk >> 4u;
        m4 = pk & 0xFu;
      }
      if ((m4 & r_bit) == 0u) continue;
      const uint at0 = blk_id << 2u;
      if (at0 >= end_r) continue;
      const uint lpage = at0 / p.page_tokens;
      const uint phys = pages[lpage];
      if (phys == 0xFFFFFFFFu) continue;
      const uint within0 = at0 - lpage * p.page_tokens;
      const uint sub_lim = min(4u, end_r - at0);
      for (uint sub = 0u; sub < sub_lim; ++sub) {
        const uint row = within0 + sub;
        float4 kv0, kv1, vv0, vv1;
        if constexpr (KV_MODE == 2u) {
          device const uchar *kp = kc + ulong(phys) * page_bytes;
          device const uchar *vp = vc + ulong(phys) * page_bytes;
          device const KvAffine4VecMeta *km =
              reinterpret_cast<device const KvAffine4VecMeta *>(kp + all_codes_bytes) +
              ulong(kvh) * p.page_tokens;
          device const KvAffine4VecMeta *vm =
              reinterpret_cast<device const KvAffine4VecMeta *>(vp + all_codes_bytes) +
              ulong(kvh) * p.page_tokens;
          const ulong kbase = ulong(kvh) * ulong(p.page_tokens) * 128ul;
          const ushort kpk0 = reinterpret_cast<device const ushort *>(kp + kbase)[row * 32u + lane];
          const ushort kpk1 = reinterpret_cast<device const ushort *>(
              kp + kbase + ulong(p.page_tokens) * 64ul)[row * 32u + lane];
          kv0 = fma(float4(float(kpk0 & 15u), float((kpk0 >> 4u) & 15u),
                           float((kpk0 >> 8u) & 15u), float(kpk0 >> 12u)),
                    float4(float(km[row].scale[0])), float4(float(km[row].zero[0])));
          kv1 = fma(float4(float(kpk1 & 15u), float((kpk1 >> 4u) & 15u),
                           float((kpk1 >> 8u) & 15u), float(kpk1 >> 12u)),
                    float4(float(km[row].scale[1])), float4(float(km[row].zero[1])));
          const ushort vpk0 = reinterpret_cast<device const ushort *>(vp + kbase)[row * 32u + lane];
          const ushort vpk1 = reinterpret_cast<device const ushort *>(
              vp + kbase + ulong(p.page_tokens) * 64ul)[row * 32u + lane];
          vv0 = fma(float4(float(vpk0 & 15u), float((vpk0 >> 4u) & 15u),
                           float((vpk0 >> 8u) & 15u), float(vpk0 >> 12u)),
                    float4(float(vm[row].scale[0])), float4(float(vm[row].zero[0])));
          vv1 = fma(float4(float(vpk1 & 15u), float((vpk1 >> 4u) & 15u),
                           float((vpk1 >> 8u) & 15u), float(vpk1 >> 12u)),
                    float4(float(vm[row].scale[1])), float4(float(vm[row].zero[1])));
        } else {
          const ulong off =
              (ulong(phys) * ulong(p.page_tokens) + ulong(row)) *
                  ulong(p.key_value_heads) * 256ul +
              ulong(kvh) * 256ul;
          device const bfloat4 *kb = reinterpret_cast<device const bfloat4 *>(
              reinterpret_cast<device const bfloat *>(kc) + off);
          device const bfloat4 *vb = reinterpret_cast<device const bfloat4 *>(
              reinterpret_cast<device const bfloat *>(vc) + off);
          kv0 = float4(kb[lane]);
          kv1 = float4(kb[32u + lane]);
          vv0 = float4(vb[lane]);
          vv1 = float4(vb[32u + lane]);
        }
        const float sc = simd_sum(dot(qv0, kv0) + dot(qv1, kv1)) * 0.0625f;
        const float nm = max(m_run, sc);
        const float alpha = (m_run <= sage2::kNegInfHalf) ? 0.0f : exp(m_run - nm);
        const float pv = exp(sc - nm);
        m_run = nm;
        l_run = fma(l_run, alpha, pv);
        o0 = fma(o0, float4(alpha), vv0 * pv);
        o1 = fma(o1, float4(alpha), vv1 * pv);
      }
    }
    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    float4 r0 = o0 * inv_l;
    float4 r1 = o1 * inv_l;
    if constexpr (SPLIT_MODE) {
      const ulong rec = (ulong(tok) * ulong(p.query_heads) + ulong(head)) *
                            ulong(split_count) +
                        ulong(split);
      if (lane == 0u) {
        const bool act = (l_run > 0.0f && m_run > sage2::kNegInfHalf);
        partial_max[rec] = act ? m_run : -INFINITY;
        partial_sum[rec] = act ? l_run : 0.0f;
      }
      if constexpr (KV_MODE == 2u) {
        device half4 *po4 =
            reinterpret_cast<device half4 *>(partial_output + rec * 256ul);
        po4[lane] = half4(clamp(r0, float4(-65504.0f), float4(65504.0f)));
        po4[32u + lane] = half4(clamp(r1, float4(-65504.0f), float4(65504.0f)));
      } else {
        device float4 *po4 =
            reinterpret_cast<device float4 *>(partial_output) + rec * 64ul;
        po4[lane] = r0;
        po4[32u + lane] = r1;
      }
    } else {
      if (has_gate) {
        device const bfloat4 *g4 = reinterpret_cast<device const bfloat4 *>(
            gate + ulong(tok) * ulong(p.gate_token_stride) +
            ulong(head) * ulong(p.gate_head_stride));
        r0 /= (float4(1.0f) + precise::exp(-float4(g4[lane])));
        r1 /= (float4(1.0f) + precise::exp(-float4(g4[32u + lane])));
      }
      device bfloat4 *dst4 = reinterpret_cast<device bfloat4 *>(
          out + (ulong(tok) * ulong(p.query_heads) + ulong(head)) * 256ul);
      dst4[lane] = bfloat4(r0);
      dst4[32u + lane] = bfloat4(r1);
    }
  }
  (void)tid;
}

template <uint KV_MODE, bool SPLIT_MODE = false>
SAGE2_ALWAYS_INLINE
static inline void sparse_attention_prefill_g4_nax_hd256_impl(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out, device const uint *pages,
    device const uint *union_packed, device const uint *union_count,
    constant PagedAttentionParams &p, constant QsaPrefillNaxParams &qsa,
    threadgroup QsaPrefillG4NaxTg<KV_MODE> &tg, uint tid, uint lane, uint sg,
    uint3 g, device float *partial_max = nullptr,
    device float *partial_sum = nullptr,
    device half *partial_output = nullptr) {
  using Traits = QsaPrefillG4Traits<KV_MODE>;
  using ValT = typename Traits::ValT;
  using Val4 = typename Traits::Val4;
  using Val8 = typename Traits::Val8;
  using F8 = vec<float, 8>;

  if (p.tokens == 0u || p.query_heads == 0u || p.key_value_heads == 0u ||
      qsa.ratio != 4u) {
    return;
  }
  const uint split_count = SPLIT_MODE ? max(1u, qsa.flags & 0xFFFFu) : 1u;
  const uint min_entries = SPLIT_MODE ? ((qsa.flags >> 16u) & 0xFFFFu) : 0u;
  const uint split = SPLIT_MODE ? g.x : 0u;
  if constexpr (SPLIT_MODE) {
    if (split >= split_count) {
      return;
    }
  }
  const uint base_id = g.y;
  const uint num_groups = (p.tokens + 3u) >> 2u;
  const uint grp_rev = base_id / p.key_value_heads;
  if (grp_rev >= num_groups) {
    return;
  }
  // LPT Reverse group ordering: launch longest sparse/causal groups first.
  const uint grp = (num_groups - 1u) - grp_rev;
  const uint t_base = grp * 4u;
  const uint kvh = base_id - grp_rev * p.key_value_heads;
  const uint g_valid = min(4u, p.tokens - t_base);

  const uint uc_raw = union_count[grp];
  const bool is_dense = ((uc_raw & 0x80000000u) != 0u);
  const uint num_blocks = uc_raw & 0x7FFFFFFFu;
  const uint total_tiles = max(1u, (num_blocks + 7u) >> 3u);
  uint tile_begin = 0u;
  uint tile_end = total_tiles;
  if constexpr (SPLIT_MODE) {
    if (num_blocks < min_entries || split_count <= 1u) {
      tile_begin = 0u;
      tile_end = (split == 0u) ? total_tiles : 0u;
    } else {
      const uint tiles_per_split =
          (total_tiles + split_count - 1u) / split_count;
      tile_begin = split * tiles_per_split;
      tile_end = min(total_tiles, tile_begin + tiles_per_split);
    }
    if (tile_begin >= tile_end) {
      if (tid < 32u) {
        const uint r = tid >> 3u;
        const uint h = tid & 7u;
        if (r < g_valid) {
          const ulong rec =
              (ulong(t_base + r) * ulong(p.query_heads) +
               ulong(kvh * 8u + h)) *
                  ulong(split_count) +
              ulong(split);
          partial_max[rec] = -INFINITY;
          partial_sum[rec] = 0.0f;
        }
      }
      return;
    }
  }
  const uint end_max = p.cache_start + t_base + g_valid;

  if (!sage2::sage2_has_apple10_nax_layout()) {
    sparse_attention_prefill_g4_apple9_fallback<KV_MODE, SPLIT_MODE>(
        q, gate, kc, vc, out, pages, union_packed, union_count, p, tid, lane,
        sg, grp, t_base, kvh, g_valid, partial_max, partial_sum, partial_output,
        split, split_count, tile_begin << 3u, tile_end << 3u);
    return;
  }

  const bool pt_pow2 = (p.page_tokens & (p.page_tokens - 1u)) == 0u;
  const uint pt_shift = ctz(p.page_tokens);
  const uint pt_mask = p.page_tokens - 1u;

  if (tid < 8u) {
    qsa_g4_fill_blk_meta(tg.blk[0], tid, tile_begin, grp, num_blocks, is_dense,
                         end_max, pt_pow2, pt_shift, pt_mask, p.page_tokens,
                         pages, union_packed);
  }
  if (tid == 0u) {
    tg.meta[0] = grp;
    tg.meta[1] = t_base;
    tg.meta[2] = kvh;
    tg.meta[3] = num_blocks;
    tg.meta[4] = is_dense ? 1u : 0u;
    tg.meta[5] = tile_end;
    tg.meta[6] = g_valid;
    tg.meta[7] = end_max;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Dual-Half WN=4 Apple10 NAX geometry:
  //   rg in {0, 1}: 16 Q rows = 2 tokens (tok0=rg*2, tok1=rg*2+1) x 8 GQA heads
  //   dp in {0..3}: 64 head-dim channels/SG -> 0 dead rows, 32 floats O/lane!
  const uint rg = sg >> 2u;
  const uint dp = sg & 3u;
  const uint aff_grp = dp >> 1u;
  const uint d_offset = dp * 64u;
  const short2 sc = sage2::sage2_frag_coord(ushort(lane));
  const short sm = sc.y; // 0..7 -> exact GQA head index within kvh!
  const short sn = sc.x; // 0, 4, 8, 12 -> exact ratio=4 block alignment!
  const uint sn_u16 = (dp & 1u) * 16u + (uint(sn) >> 2u);

  const uint tok0 = t_base + rg * 2u;
  const uint tok1 = tok0 + 1u;
  const bool qv0 = (rg * 2u < g_valid);
  const bool qv1 = (rg * 2u + 1u < g_valid);
  const uint qh = kvh * 8u + uint(sm);
  const uint end0 = qv0 ? (p.cache_start + tok0 + 1u) : 0u;
  const uint end1 = qv1 ? (p.cache_start + tok1 + 1u) : 0u;
  const uint bit0 = 1u << (rg * 2u);
  const uint bit1 = bit0 << 1u;

  device const bfloat *q_base0 =
      q + ulong(qv0 ? tok0 : t_base) * ulong(p.query_token_stride) +
      ulong(qh) * ulong(p.query_head_stride) + ulong(d_offset + uint(sn));
  device const bfloat *q_base1 =
      q + ulong(qv1 ? tok1 : t_base) * ulong(p.query_token_stride) +
      ulong(qh) * ulong(p.query_head_stride) + ulong(d_offset + uint(sn));

#define QSA_G4_LOAD_Q(DST, OFF_C)                                              \
  do {                                                                         \
    Val4 v0 = Val4(ValT(0.0f));                                                \
    Val4 v1 = Val4(ValT(0.0f));                                                \
    if (qv0) {                                                                 \
      const bfloat4 b0 = sage2::clean_bf4(                                     \
          *reinterpret_cast<device const bfloat4 *>(q_base0 + (OFF_C)));       \
      if constexpr (KV_MODE == 2u) {                                           \
        v0 = Val4(clamp(float4(b0), float4(-65504.0f), float4(65504.0f)));     \
      } else {                                                                 \
        v0 = Val4(b0);                                                         \
      }                                                                        \
    }                                                                          \
    if (qv1) {                                                                 \
      const bfloat4 b1 = sage2::clean_bf4(                                     \
          *reinterpret_cast<device const bfloat4 *>(q_base1 + (OFF_C)));       \
      if constexpr (KV_MODE == 2u) {                                           \
        v1 = Val4(clamp(float4(b1), float4(-65504.0f), float4(65504.0f)));     \
      } else {                                                                 \
        v1 = Val4(b1);                                                         \
      }                                                                        \
    }                                                                          \
    (DST) = Val8(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);              \
  } while (false)

  Val8 Q0, Q1, Q2, Q3;
  QSA_G4_LOAD_Q(Q0, 0u);
  QSA_G4_LOAD_Q(Q1, 16u);
  QSA_G4_LOAD_Q(Q2, 32u);
  QSA_G4_LOAD_Q(Q3, 48u);
#undef QSA_G4_LOAD_Q

  const ulong page_bytes =
      (KV_MODE == 2u)
          ? sage2::affine4_page_byte_stride(p.page_tokens, p.key_value_heads, 256u)
          : ulong(p.page_tokens) * ulong(p.key_value_heads) * 512ul;
  const ulong grp_code_off =
      ulong(kvh) * ulong(p.page_tokens) * 128ul +
      ulong(aff_grp) * ulong(p.page_tokens) * 64ul;
  const ulong all_codes_bytes =
      ulong(p.key_value_heads) * ulong(p.page_tokens) * 128ul;
  const ulong bf16_kv_stride = ulong(p.key_value_heads) * 256ul;
  const ulong bf16_col_base = ulong(kvh) * 256ul + ulong(d_offset + uint(sn));

  F8 O0(0.0f), O1(0.0f), O2(0.0f), O3(0.0f);
  float max_s0 = sage2::kNegInf;
  float max_s1 = sage2::kNegInf;
  float sum_s0 = 0.0f;
  float sum_s1 = 0.0f;
  constexpr float kScale2 = 0.0625f * sage2::kLog2e;

  const uint m_total_tiles = tg.meta[5];
  const uint m_end_max = tg.meta[7];
  const uint sub_sm = uint(sm) & 3u;
  const uint b_sm = uint(sm) >> 2u; // 0 or 1
  const uint b_lo = uint(sn) >> 2u; // 0..3
  const uint b_hi = 4u + b_lo;      // 4..7

  for (uint ti = tile_begin; ti < m_total_tiles; ++ti) {
    const uint cur_slot = (ti - tile_begin) & 1u;
    const threadgroup QsaG4BlkMeta &bm = tg.blk[cur_slot];

    // 1. Direct-L1 BK=32 (2x16) Apple10 NAX Q @ K^T (0 K SRAM, 0 K barriers!)
    F8 S;
    SAGE2_NOUNROLL
    for (uint h2 = 0u; h2 < 2u; ++h2) {
      const uint b0 = (h2 << 2u) + b_sm;
      const uint b1 = b0 + 2u;
      const uint phys0 = bm.phys[b0];
      const uint phys1 = bm.phys[b1];
      const bool ok0 = (phys0 != 0xFFFFFFFFu) && ((bm.at0[b0] + sub_sm) < m_end_max);
      const bool ok1 = (phys1 != 0xFFFFFFFFu) && ((bm.at0[b1] + sub_sm) < m_end_max);
      const uint r0 = ok0 ? (bm.within[b0] + sub_sm) : 0u;
      const uint r1 = ok1 ? (bm.within[b1] + sub_sm) : 0u;
      S = F8(0.0f);
      if constexpr (KV_MODE == 2u) {
        device const uchar *kp0 = kc + (ok0 ? ulong(phys0) * page_bytes : 0ul);
        device const uchar *kp1 = kc + (ok1 ? ulong(phys1) * page_bytes : 0ul);
        device const KvAffine4VecMeta *km0 =
            reinterpret_cast<device const KvAffine4VecMeta *>(kp0 + all_codes_bytes) +
            ulong(kvh) * p.page_tokens;
        device const KvAffine4VecMeta *km1 =
            reinterpret_cast<device const KvAffine4VecMeta *>(kp1 + all_codes_bytes) +
            ulong(kvh) * p.page_tokens;
        const half s0 = ok0 ? km0[r0].scale[aff_grp] : 0.0h;
        const half z0 = ok0 ? km0[r0].zero[aff_grp] : 0.0h;
        const half s1 = ok1 ? km1[r1].scale[aff_grp] : 0.0h;
        const half z1 = ok1 ? km1[r1].zero[aff_grp] : 0.0h;
        device const ushort *p0 =
            reinterpret_cast<device const ushort *>(kp0 + grp_code_off) +
            r0 * 32u + sn_u16;
        device const ushort *p1 =
            reinterpret_cast<device const ushort *>(kp1 + grp_code_off) +
            r1 * 32u + sn_u16;
        {
          const Val8 k0 = qsa_g4_dequant_aff4_safe(p0, p1, ok0, ok1, s0, z0, s1, z1, 0u);
          const Val8 k1 = qsa_g4_dequant_aff4_safe(p0, p1, ok0, ok1, s0, z0, s1, z1, 4u);
          qsa_nax_mma_16x16x32<half, true>(S, Q0, Q1, k0, k1);
        }
        {
          const Val8 k2 = qsa_g4_dequant_aff4_safe(p0, p1, ok0, ok1, s0, z0, s1, z1, 8u);
          const Val8 k3 = qsa_g4_dequant_aff4_safe(p0, p1, ok0, ok1, s0, z0, s1, z1, 12u);
          qsa_nax_mma_16x16x32<half, true>(S, Q2, Q3, k2, k3);
        }
      } else {
        device const bfloat *k_bf = reinterpret_cast<device const bfloat *>(kc);
        device const bfloat *p0 =
            k_bf + (ok0 ? (ulong(phys0) * p.page_tokens + r0) * bf16_kv_stride + bf16_col_base : 0ul);
        device const bfloat *p1 =
            k_bf + (ok1 ? (ulong(phys1) * p.page_tokens + r1) * bf16_kv_stride + bf16_col_base : 0ul);
        {
          const Val8 k0 = qsa_g4_load_bf16_safe(p0, p1, ok0, ok1, 0u);
          const Val8 k1 = qsa_g4_load_bf16_safe(p0, p1, ok0, ok1, 16u);
          qsa_nax_mma_16x16x32<bfloat, true>(S, Q0, Q1, k0, k1);
        }
        {
          const Val8 k2 = qsa_g4_load_bf16_safe(p0, p1, ok0, ok1, 32u);
          const Val8 k3 = qsa_g4_load_bf16_safe(p0, p1, ok0, ok1, 48u);
          qsa_nax_mma_16x16x32<bfloat, true>(S, Q2, Q3, k2, k3);
        }
      }
      if (dp == 0u) {
        if (h2 == 0u) {
          tg.d0_s0[rg][lane][0] = float4(S[0], S[1], S[2], S[3]);
          tg.d0_s0[rg][lane][1] = float4(S[4], S[5], S[6], S[7]);
        }
      } else {
        tg.xchg[rg][dp - 1u][lane].f4[h2 * 2u + 0u] = float4(S[0], S[1], S[2], S[3]);
        tg.xchg[rg][dp - 1u][lane].f4[h2 * 2u + 1u] = float4(S[4], S[5], S[6], S[7]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Row-split FP32 Softmax on dp == 0 + Overlapped tile ti+1 blk_meta prefetch on sg == 1!
    if (sg == 1u && lane < 8u && (ti + 1u < m_total_tiles)) {
      qsa_g4_fill_blk_meta(tg.blk[cur_slot ^ 1u], lane, ti + 1u, tg.meta[0],
                           tg.meta[3], tg.meta[4] != 0u, m_end_max, pt_pow2,
                           pt_shift, pt_mask, p.page_tokens, pages,
                           union_packed);
    }
    if (dp == 0u) {
      const uint m_lo = bm.mask4[b_lo];
      const uint m_hi = bm.mask4[b_hi];
      const uint4 at_lo = uint4(bm.at0[b_lo]) + uint4(0u, 1u, 2u, 3u);
      const uint4 at_hi = uint4(bm.at0[b_hi]) + uint4(0u, 1u, 2u, 3u);
      float m0_b, m1_b;
      {
        float4 s10 = (float4(S[0], S[1], S[2], S[3]) + tg.xchg[rg][0][lane].f4[2]) +
                     (tg.xchg[rg][1][lane].f4[2] + tg.xchg[rg][2][lane].f4[2]);
        const bool4 ok10 = qv0 && ((m_hi & bit0) != 0u) && (at_hi < end0);
        s10 = select(float4(sage2::kNegInf), s10 * kScale2, ok10);
        tg.xchg[rg][1][lane].f4[2] = s10;
        m0_b = max(max(s10.x, s10.y), max(s10.z, s10.w));
      }
      {
        float4 s11 = (float4(S[4], S[5], S[6], S[7]) + tg.xchg[rg][0][lane].f4[3]) +
                     (tg.xchg[rg][1][lane].f4[3] + tg.xchg[rg][2][lane].f4[3]);
        const bool4 ok11 = qv1 && ((m_hi & bit1) != 0u) && (at_hi < end1);
        s11 = select(float4(sage2::kNegInf), s11 * kScale2, ok11);
        tg.xchg[rg][1][lane].f4[3] = s11;
        m1_b = max(max(s11.x, s11.y), max(s11.z, s11.w));
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      float fac0, fac1;
      {
        float4 s00 = (tg.d0_s0[rg][lane][0] + tg.xchg[rg][0][lane].f4[0]) +
                     (tg.xchg[rg][1][lane].f4[0] + tg.xchg[rg][2][lane].f4[0]);
        const bool4 ok00 = qv0 && ((m_lo & bit0) != 0u) && (at_lo < end0);
        s00 = select(float4(sage2::kNegInf), s00 * kScale2, ok00);
        float m0 = max(m0_b, max(max(s00.x, s00.y), max(s00.z, s00.w)));
        m0 = max(m0, simd_shuffle_xor(m0, ushort(1)));
        m0 = max(m0, simd_shuffle_xor(m0, ushort(8)));
        const float nm0 = max(max_s0, m0);
        fac0 = (max_s0 <= sage2::kNegInfHalf) ? 0.0f : fast::exp2(max_s0 - nm0);
        max_s0 = nm0;
        sum_s0 *= fac0;
        const float4 p00 =
            select(fast::exp2(s00 - nm0), float4(0.0f),
                   (nm0 <= sage2::kNegInfHalf) || (s00 <= sage2::kNegInfHalf));
        float ts0 = (p00.x + p00.y) + (p00.z + p00.w);
        ts0 += simd_shuffle_xor(ts0, ushort(1));
        ts0 += simd_shuffle_xor(ts0, ushort(8));
        sum_s0 += ts0;
        tg.xchg[rg][0][lane].bcast.p00 = as_type<ushort4>(Val4(p00));
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      {
        float4 s01 = (tg.d0_s0[rg][lane][1] + tg.xchg[rg][0][lane].f4[1]) +
                     (tg.xchg[rg][1][lane].f4[1] + tg.xchg[rg][2][lane].f4[1]);
        const bool4 ok01 = qv1 && ((m_lo & bit1) != 0u) && (at_lo < end1);
        s01 = select(float4(sage2::kNegInf), s01 * kScale2, ok01);
        float m1 = max(m1_b, max(max(s01.x, s01.y), max(s01.z, s01.w)));
        m1 = max(m1, simd_shuffle_xor(m1, ushort(1)));
        m1 = max(m1, simd_shuffle_xor(m1, ushort(8)));
        const float nm1 = max(max_s1, m1);
        fac1 = (max_s1 <= sage2::kNegInfHalf) ? 0.0f : fast::exp2(max_s1 - nm1);
        max_s1 = nm1;
        sum_s1 *= fac1;
        const float4 p01 =
            select(fast::exp2(s01 - nm1), float4(0.0f),
                   (nm1 <= sage2::kNegInfHalf) || (s01 <= sage2::kNegInfHalf));
        float ts1 = (p01.x + p01.y) + (p01.z + p01.w);
        ts1 += simd_shuffle_xor(ts1, ushort(1));
        ts1 += simd_shuffle_xor(ts1, ushort(8));
        sum_s1 += ts1;
        tg.xchg[rg][0][lane].bcast.p01 = as_type<ushort4>(Val4(p01));
        tg.xchg[rg][0][lane].bcast.fac = float2(fac0, fac1);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      {
        const float4 s10 = tg.xchg[rg][1][lane].f4[2];
        const float4 p10 =
            select(fast::exp2(s10 - max_s0), float4(0.0f),
                   (max_s0 <= sage2::kNegInfHalf) || (s10 <= sage2::kNegInfHalf));
        float ts0 = (p10.x + p10.y) + (p10.z + p10.w);
        ts0 += simd_shuffle_xor(ts0, ushort(1));
        ts0 += simd_shuffle_xor(ts0, ushort(8));
        sum_s0 += ts0;
        tg.xchg[rg][0][lane].bcast.p10 = as_type<ushort4>(Val4(p10));
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      {
        const float4 s11 = tg.xchg[rg][1][lane].f4[3];
        const float4 p11 =
            select(fast::exp2(s11 - max_s1), float4(0.0f),
                   (max_s1 <= sage2::kNegInfHalf) || (s11 <= sage2::kNegInfHalf));
        float ts1 = (p11.x + p11.y) + (p11.z + p11.w);
        ts1 += simd_shuffle_xor(ts1, ushort(1));
        ts1 += simd_shuffle_xor(ts1, ushort(8));
        sum_s1 += ts1;
        tg.xchg[rg][0][lane].bcast.p11 = as_type<ushort4>(Val4(p11));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. In-register O rescale + Direct-L1 BK=32 (2x16) Apple10 NAX P @ V!
    {
      const float2 fc = tg.xchg[rg][0][lane].bcast.fac;
      const F8 fv(fc.x, fc.x, fc.x, fc.x, fc.y, fc.y, fc.y, fc.y);
      O0 *= fv;
      O1 *= fv;
      O2 *= fv;
      O3 *= fv;

      SAGE2_NOUNROLL
      for (uint h2 = 0u; h2 < 2u; ++h2) {
        const Val4 hp0 = as_type<Val4>(
            (h2 == 0u) ? tg.xchg[rg][0][lane].bcast.p00
                       : tg.xchg[rg][0][lane].bcast.p10);
        const Val4 hp1 = as_type<Val4>(
            (h2 == 0u) ? tg.xchg[rg][0][lane].bcast.p01
                       : tg.xchg[rg][0][lane].bcast.p11);
        const Val8 P_cur(hp0.x, hp0.y, hp0.z, hp0.w, hp1.x, hp1.y, hp1.z, hp1.w);
        const uint b0 = (h2 << 2u) + b_sm;
        const uint b1 = b0 + 2u;
        const uint phys0 = bm.phys[b0];
        const uint phys1 = bm.phys[b1];
        const bool ok0 = (phys0 != 0xFFFFFFFFu) && ((bm.at0[b0] + sub_sm) < m_end_max);
        const bool ok1 = (phys1 != 0xFFFFFFFFu) && ((bm.at0[b1] + sub_sm) < m_end_max);
        const uint r0 = ok0 ? (bm.within[b0] + sub_sm) : 0u;
        const uint r1 = ok1 ? (bm.within[b1] + sub_sm) : 0u;
        if constexpr (KV_MODE == 2u) {
          device const uchar *vp0 = vc + (ok0 ? ulong(phys0) * page_bytes : 0ul);
          device const uchar *vp1 = vc + (ok1 ? ulong(phys1) * page_bytes : 0ul);
          device const KvAffine4VecMeta *vm0 =
              reinterpret_cast<device const KvAffine4VecMeta *>(vp0 + all_codes_bytes) +
              ulong(kvh) * p.page_tokens;
          device const KvAffine4VecMeta *vm1 =
              reinterpret_cast<device const KvAffine4VecMeta *>(vp1 + all_codes_bytes) +
              ulong(kvh) * p.page_tokens;
          const half s0 = ok0 ? vm0[r0].scale[aff_grp] : 0.0h;
          const half z0 = ok0 ? vm0[r0].zero[aff_grp] : 0.0h;
          const half s1 = ok1 ? vm1[r1].scale[aff_grp] : 0.0h;
          const half z1 = ok1 ? vm1[r1].zero[aff_grp] : 0.0h;
          device const ushort *p0 =
              reinterpret_cast<device const ushort *>(vp0 + grp_code_off) +
              r0 * 32u + sn_u16;
          device const ushort *p1 =
              reinterpret_cast<device const ushort *>(vp1 + grp_code_off) +
              r1 * 32u + sn_u16;
          {
            const Val8 v0 = qsa_g4_dequant_aff4_safe(p0, p1, ok0, ok1, s0, z0, s1, z1, 0u);
            const Val8 v1 = qsa_g4_dequant_aff4_safe(p0, p1, ok0, ok1, s0, z0, s1, z1, 4u);
            qsa_nax_mma_16x32x16_nn<half>(O0, O1, P_cur, v0, v1);
          }
          {
            const Val8 v2 = qsa_g4_dequant_aff4_safe(p0, p1, ok0, ok1, s0, z0, s1, z1, 8u);
            const Val8 v3 = qsa_g4_dequant_aff4_safe(p0, p1, ok0, ok1, s0, z0, s1, z1, 12u);
            qsa_nax_mma_16x32x16_nn<half>(O2, O3, P_cur, v2, v3);
          }
        } else {
          device const bfloat *v_bf = reinterpret_cast<device const bfloat *>(vc);
          device const bfloat *p0 =
              v_bf + (ok0 ? (ulong(phys0) * p.page_tokens + r0) * bf16_kv_stride + bf16_col_base : 0ul);
          device const bfloat *p1 =
              v_bf + (ok1 ? (ulong(phys1) * p.page_tokens + r1) * bf16_kv_stride + bf16_col_base : 0ul);
          {
            const Val8 v0 = qsa_g4_load_bf16_safe(p0, p1, ok0, ok1, 0u);
            const Val8 v1 = qsa_g4_load_bf16_safe(p0, p1, ok0, ok1, 16u);
            qsa_nax_mma_16x32x16_nn<bfloat>(O0, O1, P_cur, v0, v1);
          }
          {
            const Val8 v2 = qsa_g4_load_bf16_safe(p0, p1, ok0, ok1, 32u);
            const Val8 v3 = qsa_g4_load_bf16_safe(p0, p1, ok0, ok1, 48u);
            qsa_nax_mma_16x32x16_nn<bfloat>(O2, O3, P_cur, v2, v3);
          }
        }
      }
    }
    if (ti + 1u < m_total_tiles) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Direct-from-register Epilogue (0 out8 staging!): broadcast 1/l + sigmoid gate.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float rcp0 = 0.0f;
  float rcp1 = 0.0f;
  if (dp == 0u) {
    rcp0 = (sum_s0 > 0.0f) ? (1.0f / sum_s0) : 0.0f;
    rcp1 = (sum_s1 > 0.0f) ? (1.0f / sum_s1) : 0.0f;
    tg.xchg[rg][0][lane].bcast.fac = float2(rcp0, rcp1);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (dp != 0u) {
    const float2 r = tg.xchg[rg][0][lane].bcast.fac;
    rcp0 = r.x;
    rcp1 = r.y;
  }

  if constexpr (SPLIT_MODE) {
    constexpr float kLn2 = 0.6931471805599453f;
    if (dp == 0u && sn == 0) {
      if (qv0) {
        const ulong rec0 =
            (ulong(tok0) * ulong(p.query_heads) + ulong(qh)) *
                ulong(split_count) +
            ulong(split);
        const bool a0 = (sum_s0 > 0.0f && max_s0 > sage2::kNegInfHalf);
        partial_max[rec0] = a0 ? (max_s0 * kLn2) : -INFINITY;
        partial_sum[rec0] = a0 ? sum_s0 : 0.0f;
      }
      if (qv1) {
        const ulong rec1 =
            (ulong(tok1) * ulong(p.query_heads) + ulong(qh)) *
                ulong(split_count) +
            ulong(split);
        const bool a1 = (sum_s1 > 0.0f && max_s1 > sage2::kNegInfHalf);
        partial_max[rec1] = a1 ? (max_s1 * kLn2) : -INFINITY;
        partial_sum[rec1] = a1 ? sum_s1 : 0.0f;
      }
    }
    if (qv0) {
      const ulong rec0 =
          (ulong(tok0) * ulong(p.query_heads) + ulong(qh)) *
              ulong(split_count) +
          ulong(split);
      const float4 v0 = float4(O0[0], O0[1], O0[2], O0[3]) * rcp0;
      const float4 v1 = float4(O1[0], O1[1], O1[2], O1[3]) * rcp0;
      const float4 v2 = float4(O2[0], O2[1], O2[2], O2[3]) * rcp0;
      const float4 v3 = float4(O3[0], O3[1], O3[2], O3[3]) * rcp0;
      if constexpr (KV_MODE == 2u) {
        device half *po = partial_output + rec0 * 256ul + d_offset + uint(sn);
        *reinterpret_cast<device half4 *>(po + 0u) =
            half4(clamp(v0, float4(-65504.0f), float4(65504.0f)));
        *reinterpret_cast<device half4 *>(po + 16u) =
            half4(clamp(v1, float4(-65504.0f), float4(65504.0f)));
        *reinterpret_cast<device half4 *>(po + 32u) =
            half4(clamp(v2, float4(-65504.0f), float4(65504.0f)));
        *reinterpret_cast<device half4 *>(po + 48u) =
            half4(clamp(v3, float4(-65504.0f), float4(65504.0f)));
      } else {
        device float *po = reinterpret_cast<device float *>(partial_output) +
                           rec0 * 256ul + d_offset + uint(sn);
        *reinterpret_cast<device float4 *>(po + 0u) = v0;
        *reinterpret_cast<device float4 *>(po + 16u) = v1;
        *reinterpret_cast<device float4 *>(po + 32u) = v2;
        *reinterpret_cast<device float4 *>(po + 48u) = v3;
      }
    }
    if (qv1) {
      const ulong rec1 =
          (ulong(tok1) * ulong(p.query_heads) + ulong(qh)) *
              ulong(split_count) +
          ulong(split);
      const float4 v0 = float4(O0[4], O0[5], O0[6], O0[7]) * rcp1;
      const float4 v1 = float4(O1[4], O1[5], O1[6], O1[7]) * rcp1;
      const float4 v2 = float4(O2[4], O2[5], O2[6], O2[7]) * rcp1;
      const float4 v3 = float4(O3[4], O3[5], O3[6], O3[7]) * rcp1;
      if constexpr (KV_MODE == 2u) {
        device half *po = partial_output + rec1 * 256ul + d_offset + uint(sn);
        *reinterpret_cast<device half4 *>(po + 0u) =
            half4(clamp(v0, float4(-65504.0f), float4(65504.0f)));
        *reinterpret_cast<device half4 *>(po + 16u) =
            half4(clamp(v1, float4(-65504.0f), float4(65504.0f)));
        *reinterpret_cast<device half4 *>(po + 32u) =
            half4(clamp(v2, float4(-65504.0f), float4(65504.0f)));
        *reinterpret_cast<device half4 *>(po + 48u) =
            half4(clamp(v3, float4(-65504.0f), float4(65504.0f)));
      } else {
        device float *po = reinterpret_cast<device float *>(partial_output) +
                           rec1 * 256ul + d_offset + uint(sn);
        *reinterpret_cast<device float4 *>(po + 0u) = v0;
        *reinterpret_cast<device float4 *>(po + 16u) = v1;
        *reinterpret_cast<device float4 *>(po + 32u) = v2;
        *reinterpret_cast<device float4 *>(po + 48u) = v3;
      }
    }
    return;
  }

  const bool has_gate = (p.gate_token_stride != 0u && p.gate_head_stride != 0u);
  if (qv0) {
    device bfloat *op =
        out + (ulong(tok0) * p.query_heads + qh) * 256ul + d_offset + uint(sn);
    if (has_gate) {
      device const bfloat *gp =
          gate + ulong(tok0) * p.gate_token_stride +
          ulong(qh) * p.gate_head_stride + d_offset + uint(sn);
      *reinterpret_cast<device bfloat4 *>(op + 0u) = bfloat4(
          float4(bfloat4(float4(O0[0], O0[1], O0[2], O0[3]) * rcp0)) *
          float4(bfloat4(1.0f / (1.0f + precise::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 0u)))))));
      *reinterpret_cast<device bfloat4 *>(op + 16u) = bfloat4(
          float4(bfloat4(float4(O1[0], O1[1], O1[2], O1[3]) * rcp0)) *
          float4(bfloat4(1.0f / (1.0f + precise::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 16u)))))));
      *reinterpret_cast<device bfloat4 *>(op + 32u) = bfloat4(
          float4(bfloat4(float4(O2[0], O2[1], O2[2], O2[3]) * rcp0)) *
          float4(bfloat4(1.0f / (1.0f + precise::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 32u)))))));
      *reinterpret_cast<device bfloat4 *>(op + 48u) = bfloat4(
          float4(bfloat4(float4(O3[0], O3[1], O3[2], O3[3]) * rcp0)) *
          float4(bfloat4(1.0f / (1.0f + precise::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 48u)))))));
    } else {
      *reinterpret_cast<device bfloat4 *>(op + 0u) =
          bfloat4(float4(O0[0], O0[1], O0[2], O0[3]) * rcp0);
      *reinterpret_cast<device bfloat4 *>(op + 16u) =
          bfloat4(float4(O1[0], O1[1], O1[2], O1[3]) * rcp0);
      *reinterpret_cast<device bfloat4 *>(op + 32u) =
          bfloat4(float4(O2[0], O2[1], O2[2], O2[3]) * rcp0);
      *reinterpret_cast<device bfloat4 *>(op + 48u) =
          bfloat4(float4(O3[0], O3[1], O3[2], O3[3]) * rcp0);
    }
  }
  if (qv1) {
    device bfloat *op =
        out + (ulong(tok1) * p.query_heads + qh) * 256ul + d_offset + uint(sn);
    if (has_gate) {
      device const bfloat *gp =
          gate + ulong(tok1) * p.gate_token_stride +
          ulong(qh) * p.gate_head_stride + d_offset + uint(sn);
      *reinterpret_cast<device bfloat4 *>(op + 0u) = bfloat4(
          float4(bfloat4(float4(O0[4], O0[5], O0[6], O0[7]) * rcp1)) *
          float4(bfloat4(1.0f / (1.0f + precise::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 0u)))))));
      *reinterpret_cast<device bfloat4 *>(op + 16u) = bfloat4(
          float4(bfloat4(float4(O1[4], O1[5], O1[6], O1[7]) * rcp1)) *
          float4(bfloat4(1.0f / (1.0f + precise::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 16u)))))));
      *reinterpret_cast<device bfloat4 *>(op + 32u) = bfloat4(
          float4(bfloat4(float4(O2[4], O2[5], O2[6], O2[7]) * rcp1)) *
          float4(bfloat4(1.0f / (1.0f + precise::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 32u)))))));
      *reinterpret_cast<device bfloat4 *>(op + 48u) = bfloat4(
          float4(bfloat4(float4(O3[4], O3[5], O3[6], O3[7]) * rcp1)) *
          float4(bfloat4(1.0f / (1.0f + precise::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 48u)))))));
    } else {
      *reinterpret_cast<device bfloat4 *>(op + 0u) =
          bfloat4(float4(O0[4], O0[5], O0[6], O0[7]) * rcp1);
      *reinterpret_cast<device bfloat4 *>(op + 16u) =
          bfloat4(float4(O1[4], O1[5], O1[6], O1[7]) * rcp1);
      *reinterpret_cast<device bfloat4 *>(op + 32u) =
          bfloat4(float4(O2[4], O2[5], O2[6], O2[7]) * rcp1);
      *reinterpret_cast<device bfloat4 *>(op + 48u) =
          bfloat4(float4(O3[4], O3[5], O3[6], O3[7]) * rcp1);
    }
  }
}

// ============================================================================
// [MODEL:Qwen3.8-Flash-Next] Stage 3 WI3.2:
// 12L QSA Prefill G=4 Exact-Union 3-Tile GQA=12 NAX (384 thr = 12 SGs):
// - 4 queries x 12 GQA heads = 48 Q rows = 3 exact [16, 256] NAX tiles (0 dead rows);
// - All 12 SGs share 1x KV load & dequant across the 4-query union blocks;
// - 32 B/lane QsaG4Gqa12XchgLane (BK=16, 4 union blocks/tile) -> 9,376 B SRAM (<= 10.8 KiB)
//   and 0 B spill with Resident-Q!
// ============================================================================
struct QsaG4Gqa12XchgLane {
  union {
    float4 f4[2]; // 32 B: S[0..3], S[4..7]
    struct {
      ushort4 p0, p1; // 16 B: half4 / bfloat4 weights for qrow0, qrow1
      float2  fac;    //  8 B: (fac0, fac1) or (rcp0, rcp1)
      float2  _pad;   //  8 B
    } bcast;
  };
};
static_assert(sizeof(QsaG4Gqa12XchgLane) == 32u,
              "QsaG4Gqa12XchgLane must be 32 B");

struct QsaG4Gqa12BlkMeta {
  uint phys[4u];   // 16 B
  uint within[4u]; // 16 B
  uint at0[4u];    // 16 B
  uint mask4[4u];  // 16 B
};
static_assert(sizeof(QsaG4Gqa12BlkMeta) == 64u,
              "QsaG4Gqa12BlkMeta must be 64 B");

template <uint KV_MODE>
struct QsaPrefillG4Gqa12NaxTg {
  alignas(16) QsaG4Gqa12XchgLane xchg[3u][3u][32u]; // 9,216 B
  alignas(16) QsaG4Gqa12BlkMeta blk[2u];            //   128 B
  alignas(16) uint meta[8u];                        //    32 B
};
static_assert(sizeof(QsaPrefillG4Gqa12NaxTg<0u>) == 9376u &&
                  sizeof(QsaPrefillG4Gqa12NaxTg<0u>) <= 10800u,
              "QSA prefill_g4_gqa12_nax BF16 SRAM must be <= 10.8 KiB");
static_assert(sizeof(QsaPrefillG4Gqa12NaxTg<2u>) == 9376u &&
                  sizeof(QsaPrefillG4Gqa12NaxTg<2u>) <= 10800u,
              "QSA prefill_g4_gqa12_nax Affine4 planar SRAM must be <= 10.8 KiB");

SAGE2_ALWAYS_INLINE
static inline void qsa_g4_gqa12_fill_blk_meta(
    threadgroup QsaG4Gqa12BlkMeta &dst, uint b, uint ti, uint grp,
    uint num_blocks, bool is_dense, uint end_max, bool pt_pow2, uint pt_shift,
    uint pt_mask, uint page_tokens, device const uint *pages,
    device const uint *union_packed) {
  const uint b_idx = (ti << 2u) + b;
  uint phys = 0xFFFFFFFFu;
  uint within = 0u;
  uint at0 = 0xFFFFFFFFu;
  uint m4 = 0u;
  if (b_idx < num_blocks) {
    uint blk_id;
    if (is_dense) {
      blk_id = b_idx;
      m4 = 0xFu;
    } else {
      const uint pk =
          union_packed[ulong(grp) * ulong(kQsaUnionG4Stride) + ulong(b_idx)];
      blk_id = pk >> 4u;
      m4 = pk & 0xFu;
    }
    at0 = blk_id << 2u;
    if (at0 < end_max && m4 != 0u) {
      const uint lpage = pt_pow2 ? (at0 >> pt_shift) : (at0 / page_tokens);
      phys = pages[lpage];
      if (phys == 0xFFFFFFFFu) {
        m4 = 0u;
      } else {
        within = pt_pow2 ? (at0 & pt_mask) : (at0 - lpage * page_tokens);
      }
    } else {
      m4 = 0u;
    }
  }
  dst.phys[b] = phys;
  dst.within[b] = within;
  dst.at0[b] = at0;
  dst.mask4[b] = m4;
}

template <uint KV_MODE>
SAGE2_ALWAYS_INLINE
static inline void sparse_attention_prefill_g4_gqa12_apple9_fallback(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out, device const uint *pages,
    device const uint *union_packed, device const uint *union_count,
    constant PagedAttentionParams &p, uint tid, uint lane, uint sg, uint grp,
    uint t_base, uint kvh, uint g_valid) {
  const uint uc_raw = union_count[grp];
  const bool is_dense = ((uc_raw & 0x80000000u) != 0u);
  const uint num_blocks = uc_raw & 0x7FFFFFFFu;
  const ulong page_bytes =
      (KV_MODE == 2u)
          ? sage2::affine4_page_byte_stride(p.page_tokens, p.key_value_heads, 256u)
          : ulong(p.page_tokens) * ulong(p.key_value_heads) * 512ul;
  const ulong all_codes_bytes =
      ulong(p.key_value_heads) * ulong(p.page_tokens) * 128ul;
  const bool has_gate = (p.gate_token_stride != 0u && p.gate_head_stride != 0u);
  for (uint r = 0u; r < g_valid; ++r) {
    const uint tok = t_base + r;
    const uint head = kvh * 12u + sg;
    const uint end_r = p.cache_start + tok + 1u;
    const uint r_bit = 1u << r;
    device const bfloat4 *q4 = reinterpret_cast<device const bfloat4 *>(
        q + ulong(tok) * ulong(p.query_token_stride) +
        ulong(head) * ulong(p.query_head_stride));
    const float4 qv0 = float4(q4[lane]);
    const float4 qv1 = float4(q4[32u + lane]);
    float m_run = sage2::kNegInf;
    float l_run = 0.0f;
    float4 o0(0.0f), o1(0.0f);
    for (uint bi = 0u; bi < num_blocks; ++bi) {
      uint blk_id, m4;
      if (is_dense) {
        blk_id = bi;
        m4 = 0xFu;
      } else {
        const uint pk =
            union_packed[ulong(grp) * ulong(kQsaUnionG4Stride) + ulong(bi)];
        blk_id = pk >> 4u;
        m4 = pk & 0xFu;
      }
      if ((m4 & r_bit) == 0u) continue;
      const uint at0 = blk_id << 2u;
      if (at0 >= end_r) continue;
      const uint lpage = at0 / p.page_tokens;
      const uint phys = pages[lpage];
      if (phys == 0xFFFFFFFFu) continue;
      const uint within0 = at0 - lpage * p.page_tokens;
      const uint sub_lim = min(4u, end_r - at0);
      for (uint sub = 0u; sub < sub_lim; ++sub) {
        const uint row = within0 + sub;
        float4 kv0, kv1, vv0, vv1;
        if constexpr (KV_MODE == 2u) {
          device const uchar *kp = kc + ulong(phys) * page_bytes;
          device const uchar *vp = vc + ulong(phys) * page_bytes;
          device const KvAffine4VecMeta *km =
              reinterpret_cast<device const KvAffine4VecMeta *>(kp + all_codes_bytes) +
              ulong(kvh) * p.page_tokens;
          device const KvAffine4VecMeta *vm =
              reinterpret_cast<device const KvAffine4VecMeta *>(vp + all_codes_bytes) +
              ulong(kvh) * p.page_tokens;
          const ulong kbase = ulong(kvh) * ulong(p.page_tokens) * 128ul;
          const ushort kpk0 = reinterpret_cast<device const ushort *>(kp + kbase)[row * 32u + lane];
          const ushort kpk1 = reinterpret_cast<device const ushort *>(
              kp + kbase + ulong(p.page_tokens) * 64ul)[row * 32u + lane];
          kv0 = fma(float4(float(kpk0 & 15u), float((kpk0 >> 4u) & 15u),
                           float((kpk0 >> 8u) & 15u), float(kpk0 >> 12u)),
                    float4(float(km[row].scale[0])), float4(float(km[row].zero[0])));
          kv1 = fma(float4(float(kpk1 & 15u), float((kpk1 >> 4u) & 15u),
                           float((kpk1 >> 8u) & 15u), float(kpk1 >> 12u)),
                    float4(float(km[row].scale[1])), float4(float(km[row].zero[1])));
          const ushort vpk0 = reinterpret_cast<device const ushort *>(vp + kbase)[row * 32u + lane];
          const ushort vpk1 = reinterpret_cast<device const ushort *>(
              vp + kbase + ulong(p.page_tokens) * 64ul)[row * 32u + lane];
          vv0 = fma(float4(float(vpk0 & 15u), float((vpk0 >> 4u) & 15u),
                           float((vpk0 >> 8u) & 15u), float(vpk0 >> 12u)),
                    float4(float(vm[row].scale[0])), float4(float(vm[row].zero[0])));
          vv1 = fma(float4(float(vpk1 & 15u), float((vpk1 >> 4u) & 15u),
                           float((vpk1 >> 8u) & 15u), float(vpk1 >> 12u)),
                    float4(float(vm[row].scale[1])), float4(float(vm[row].zero[1])));
        } else {
          const ulong off =
              (ulong(phys) * ulong(p.page_tokens) + ulong(row)) *
                  ulong(p.key_value_heads) * 256ul +
              ulong(kvh) * 256ul;
          device const bfloat4 *kb = reinterpret_cast<device const bfloat4 *>(
              reinterpret_cast<device const bfloat *>(kc) + off);
          device const bfloat4 *vb = reinterpret_cast<device const bfloat4 *>(
              reinterpret_cast<device const bfloat *>(vc) + off);
          kv0 = float4(kb[lane]);
          kv1 = float4(kb[32u + lane]);
          vv0 = float4(vb[lane]);
          vv1 = float4(vb[32u + lane]);
        }
        const float sc = simd_sum(dot(qv0, kv0) + dot(qv1, kv1)) * 0.0625f;
        const float nm = max(m_run, sc);
        const float alpha = (m_run <= sage2::kNegInfHalf) ? 0.0f : exp(m_run - nm);
        const float pv = exp(sc - nm);
        m_run = nm;
        l_run = fma(l_run, alpha, pv);
        o0 = fma(o0, float4(alpha), vv0 * pv);
        o1 = fma(o1, float4(alpha), vv1 * pv);
      }
    }
    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    float4 r0 = o0 * inv_l;
    float4 r1 = o1 * inv_l;
    if (has_gate) {
      device const bfloat4 *g4 = reinterpret_cast<device const bfloat4 *>(
          gate + ulong(tok) * ulong(p.gate_token_stride) +
          ulong(head) * ulong(p.gate_head_stride));
      r0 /= (float4(1.0f) + precise::exp(-float4(g4[lane])));
      r1 /= (float4(1.0f) + precise::exp(-float4(g4[32u + lane])));
    }
    device bfloat4 *dst4 = reinterpret_cast<device bfloat4 *>(
        out + (ulong(tok) * ulong(p.query_heads) + ulong(head)) * 256ul);
    dst4[lane] = bfloat4(r0);
    dst4[32u + lane] = bfloat4(r1);
  }
  (void)tid;
}

template <uint KV_MODE>
SAGE2_ALWAYS_INLINE
static inline void sparse_attention_prefill_g4_gqa12_nax_hd256_impl(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out, device const uint *pages,
    device const uint *union_packed, device const uint *union_count,
    constant PagedAttentionParams &p, constant QsaPrefillNaxParams &qsa,
    threadgroup QsaPrefillG4Gqa12NaxTg<KV_MODE> &tg, uint tid, uint lane,
    uint sg, uint3 g) {
  using Traits = QsaPrefillG4Traits<KV_MODE>;
  using ValT = typename Traits::ValT;
  using Val4 = typename Traits::Val4;
  using Val8 = typename Traits::Val8;
  using F8 = vec<float, 8>;

  if (p.tokens == 0u || p.query_heads == 0u || p.key_value_heads == 0u ||
      qsa.ratio != 4u) {
    return;
  }
  const uint base_id = g.y;
  const uint num_groups = (p.tokens + 3u) >> 2u;
  const uint grp_rev = base_id / p.key_value_heads;
  if (grp_rev >= num_groups) {
    return;
  }
  const uint grp = (num_groups - 1u) - grp_rev;
  const uint t_base = grp * 4u;
  const uint kvh = base_id - grp_rev * p.key_value_heads;
  const uint g_valid = min(4u, p.tokens - t_base);

  if (!sage2::sage2_has_apple10_nax_layout()) {
    sparse_attention_prefill_g4_gqa12_apple9_fallback<KV_MODE>(
        q, gate, kc, vc, out, pages, union_packed, union_count, p, tid, lane,
        sg, grp, t_base, kvh, g_valid);
    return;
  }

  const uint uc_raw = union_count[grp];
  const bool is_dense = ((uc_raw & 0x80000000u) != 0u);
  const uint num_blocks = uc_raw & 0x7FFFFFFFu;
  const uint total_tiles = max(1u, (num_blocks + 3u) >> 2u);
  const uint end_max = p.cache_start + t_base + g_valid;

  if (tid < 4u) {
    const bool pt_pow2 = (p.page_tokens & (p.page_tokens - 1u)) == 0u;
    const uint pt_shift = ctz(p.page_tokens);
    const uint pt_mask = p.page_tokens - 1u;
    qsa_g4_gqa12_fill_blk_meta(tg.blk[0], tid, 0u, grp, num_blocks, is_dense,
                               end_max, pt_pow2, pt_shift, pt_mask,
                               p.page_tokens, pages, union_packed);
  }
  if (tid == 0u) {
    tg.meta[0] = grp;
    tg.meta[1] = t_base;
    tg.meta[2] = kvh;
    tg.meta[3] = num_blocks;
    tg.meta[4] = is_dense ? 1u : 0u;
    tg.meta[5] = total_tiles;
    tg.meta[6] = g_valid;
    tg.meta[7] = end_max;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 3-Tile Apple10 NAX geometry (384 thr = 12 SGs = 3 rg x 4 dp):
  //   rg in {0..2} x 16 rows = 48 Q rows = 4 queries x 12 GQA heads (0 dead rows!)
  const uint rg = sg >> 2u;
  const uint dp = sg & 3u;
  const uint aff_grp = dp >> 1u;
  const uint d_offset = dp * 64u;
  const short2 sc = sage2::sage2_frag_coord(ushort(lane));
  const short sm = sc.y; // 0..7
  const short sn = sc.x; // 0, 4, 8, 12
  const uint sn_u16 = (dp & 1u) * 16u + (uint(sn) >> 2u);

  Val8 Q0, Q1, Q2, Q3;
  {
    const uint qrow0 = rg * 16u + uint(sm);
    const uint qrow1 = qrow0 + 8u;
    const uint r_q0 = qrow0 / 12u;
    const uint h_q0 = qrow0 - r_q0 * 12u;
    const uint r_q1 = qrow1 / 12u;
    const uint h_q1 = qrow1 - r_q1 * 12u;
    const bool qv0 = (r_q0 < g_valid);
    const bool qv1 = (r_q1 < g_valid);
    const uint tok0 = t_base + r_q0;
    const uint tok1 = t_base + r_q1;
    const uint qh0 = kvh * 12u + h_q0;
    const uint qh1 = kvh * 12u + h_q1;
    device const bfloat *q_base0 =
        q + ulong(qv0 ? tok0 : t_base) * ulong(p.query_token_stride) +
        ulong(qh0) * ulong(p.query_head_stride) + ulong(d_offset + uint(sn));
    device const bfloat *q_base1 =
        q + ulong(qv1 ? tok1 : t_base) * ulong(p.query_token_stride) +
        ulong(qh1) * ulong(p.query_head_stride) + ulong(d_offset + uint(sn));

#define QSA_G4_G12_LOAD_Q(DST, OFF_C)                                          \
  do {                                                                         \
    Val4 v0 = Val4(ValT(0.0f));                                                \
    Val4 v1 = Val4(ValT(0.0f));                                                \
    if (qv0) {                                                                 \
      const bfloat4 b0 = sage2::clean_bf4(                                     \
          *reinterpret_cast<device const bfloat4 *>(q_base0 + (OFF_C)));       \
      if constexpr (KV_MODE == 2u) {                                           \
        v0 = Val4(clamp(float4(b0), float4(-65504.0f), float4(65504.0f)));     \
      } else {                                                                 \
        v0 = Val4(b0);                                                         \
      }                                                                        \
    }                                                                          \
    if (qv1) {                                                                 \
      const bfloat4 b1 = sage2::clean_bf4(                                     \
          *reinterpret_cast<device const bfloat4 *>(q_base1 + (OFF_C)));       \
      if constexpr (KV_MODE == 2u) {                                           \
        v1 = Val4(clamp(float4(b1), float4(-65504.0f), float4(65504.0f)));     \
      } else {                                                                 \
        v1 = Val4(b1);                                                         \
      }                                                                        \
    }                                                                          \
    (DST) = Val8(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);              \
  } while (false)

    QSA_G4_G12_LOAD_Q(Q0, 0u);
    QSA_G4_G12_LOAD_Q(Q1, 16u);
    QSA_G4_G12_LOAD_Q(Q2, 32u);
    QSA_G4_G12_LOAD_Q(Q3, 48u);
#undef QSA_G4_G12_LOAD_Q
  }

  const uint page_bytes =
      (KV_MODE == 2u)
          ? uint(sage2::affine4_page_byte_stride(p.page_tokens,
                                                 p.key_value_heads, 256u))
          : (p.page_tokens * p.key_value_heads * 512u);
  const uint grp_code_off =
      kvh * p.page_tokens * 128u + aff_grp * p.page_tokens * 64u;
  const uint all_codes_bytes = p.key_value_heads * p.page_tokens * 128u;
  const uint bf16_kv_stride = p.key_value_heads * 256u;
  const uint bf16_col_base = kvh * 256u + d_offset + uint(sn);

  F8 O0(0.0f), O1(0.0f), O2(0.0f), O3(0.0f);
  float max_s0 = sage2::kNegInf;
  float max_s1 = sage2::kNegInf;
  float sum_s0 = 0.0f;
  float sum_s1 = 0.0f;
  constexpr float kScale2 = 0.0625f * sage2::kLog2e;

  const uint m_total_tiles = tg.meta[5];
  const uint m_end_max = tg.meta[7];

  for (uint ti = 0u; ti < m_total_tiles; ++ti) {
    const uint cur_slot = ti & 1u;
    const threadgroup QsaG4Gqa12BlkMeta &bm = tg.blk[cur_slot];

    // 1. Direct-L1 BK=16 Apple10 NAX Q @ K^T (phys/r scoped inside Step 1!)
    F8 S = F8(0.0f);
    {
      const uint sub_sm = uint(sm) & 3u;
      const uint b0 = uint(sm) >> 2u;
      const uint b1 = b0 + 2u;
      const uint phys0 = bm.phys[b0];
      const uint phys1 = bm.phys[b1];
      const bool ok0 =
          (phys0 != 0xFFFFFFFFu) && ((bm.at0[b0] + sub_sm) < m_end_max);
      const bool ok1 =
          (phys1 != 0xFFFFFFFFu) && ((bm.at0[b1] + sub_sm) < m_end_max);
      const uint r0 = ok0 ? (bm.within[b0] + sub_sm) : 0u;
      const uint r1 = ok1 ? (bm.within[b1] + sub_sm) : 0u;
      if constexpr (KV_MODE == 2u) {
        device const uchar *kp0 =
            kc + (ok0 ? ulong(phys0) * ulong(page_bytes) : 0ul);
        device const uchar *kp1 =
            kc + (ok1 ? ulong(phys1) * ulong(page_bytes) : 0ul);
        device const KvAffine4VecMeta *km0 =
            reinterpret_cast<device const KvAffine4VecMeta *>(kp0 +
                                                              all_codes_bytes) +
            ulong(kvh) * p.page_tokens;
        device const KvAffine4VecMeta *km1 =
            reinterpret_cast<device const KvAffine4VecMeta *>(kp1 +
                                                              all_codes_bytes) +
            ulong(kvh) * p.page_tokens;
        const half s0 = ok0 ? km0[r0].scale[aff_grp] : 0.0h;
        const half z0 = ok0 ? km0[r0].zero[aff_grp] : 0.0h;
        const half s1 = ok1 ? km1[r1].scale[aff_grp] : 0.0h;
        const half z1 = ok1 ? km1[r1].zero[aff_grp] : 0.0h;
        device const ushort *p0 =
            reinterpret_cast<device const ushort *>(kp0 + grp_code_off) +
            r0 * 32u + sn_u16;
        device const ushort *p1 =
            reinterpret_cast<device const ushort *>(kp1 + grp_code_off) +
            r1 * 32u + sn_u16;
        {
          const Val8 k0 = qsa_g4_dequant_aff4_safe(p0, p1, ok0, ok1, s0, z0, s1, z1, 0u);
          const Val8 k1 = qsa_g4_dequant_aff4_safe(p0, p1, ok0, ok1, s0, z0, s1, z1, 4u);
          qsa_nax_mma_16x16x32<half, true>(S, Q0, Q1, k0, k1);
        }
        {
          const Val8 k2 = qsa_g4_dequant_aff4_safe(p0, p1, ok0, ok1, s0, z0, s1, z1, 8u);
          const Val8 k3 = qsa_g4_dequant_aff4_safe(p0, p1, ok0, ok1, s0, z0, s1, z1, 12u);
          qsa_nax_mma_16x16x32<half, true>(S, Q2, Q3, k2, k3);
        }
      } else {
        device const bfloat *k_bf = reinterpret_cast<device const bfloat *>(kc);
        device const bfloat *p0 =
            k_bf + (ok0 ? (ulong(phys0) * p.page_tokens + r0) *
                                  ulong(bf16_kv_stride) +
                              bf16_col_base
                        : 0ul);
        device const bfloat *p1 =
            k_bf + (ok1 ? (ulong(phys1) * p.page_tokens + r1) *
                                  ulong(bf16_kv_stride) +
                              bf16_col_base
                        : 0ul);
        {
          const Val8 k0 = qsa_g4_load_bf16_safe(p0, p1, ok0, ok1, 0u);
          const Val8 k1 = qsa_g4_load_bf16_safe(p0, p1, ok0, ok1, 16u);
          qsa_nax_mma_16x16x32<bfloat, true>(S, Q0, Q1, k0, k1);
        }
        {
          const Val8 k2 = qsa_g4_load_bf16_safe(p0, p1, ok0, ok1, 32u);
          const Val8 k3 = qsa_g4_load_bf16_safe(p0, p1, ok0, ok1, 48u);
          qsa_nax_mma_16x16x32<bfloat, true>(S, Q2, Q3, k2, k3);
        }
      }
    }
    if (dp != 0u) {
      tg.xchg[rg][dp - 1u][lane].f4[0] = float4(S[0], S[1], S[2], S[3]);
      tg.xchg[rg][dp - 1u][lane].f4[1] = float4(S[4], S[5], S[6], S[7]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Overlapped tile ti+1 blk_meta prefetch (sg == 1) + sequential 2-half Softmax (dp == 0).
    if (sg == 1u && lane < 4u && (ti + 1u < m_total_tiles)) {
      const bool pt_pow2 = (p.page_tokens & (p.page_tokens - 1u)) == 0u;
      const uint pt_shift = ctz(p.page_tokens);
      const uint pt_mask = p.page_tokens - 1u;
      qsa_g4_gqa12_fill_blk_meta(tg.blk[cur_slot ^ 1u], lane, ti + 1u,
                                 tg.meta[0], tg.meta[3], tg.meta[4] != 0u,
                                 m_end_max, pt_pow2, pt_shift, pt_mask,
                                 p.page_tokens, pages, union_packed);
    }
    if (dp == 0u) {
      const uint m_tbase = tg.meta[1];
      const uint m_gvalid = tg.meta[6];
      const uint b_cur = uint(sn) >> 2u;
      const uint m_cur = bm.mask4[b_cur];
      const uint4 at_cur = uint4(bm.at0[b_cur]) + uint4(0u, 1u, 2u, 3u);
      float fac0;
      {
        const uint r_q0 = (rg * 16u + uint(sm)) / 12u;
        const bool qv0 = (r_q0 < m_gvalid);
        const uint end0 = qv0 ? (p.cache_start + m_tbase + r_q0 + 1u) : 0u;
        const uint bit0 = 1u << r_q0;
        float4 s0 = (float4(S[0], S[1], S[2], S[3]) + tg.xchg[rg][0][lane].f4[0]) +
                    (tg.xchg[rg][1][lane].f4[0] + tg.xchg[rg][2][lane].f4[0]);
        const bool4 ok_s0 = qv0 && ((m_cur & bit0) != 0u) && (at_cur < end0);
        s0 = select(float4(sage2::kNegInf), s0 * kScale2, ok_s0);
        float m0 = max(max(s0.x, s0.y), max(s0.z, s0.w));
        m0 = max(m0, simd_shuffle_xor(m0, ushort(1)));
        m0 = max(m0, simd_shuffle_xor(m0, ushort(8)));
        const float nm0 = max(max_s0, m0);
        fac0 = (max_s0 <= sage2::kNegInfHalf) ? 0.0f : fast::exp2(max_s0 - nm0);
        max_s0 = nm0;
        sum_s0 *= fac0;
        const float4 p0 =
            select(fast::exp2(s0 - nm0), float4(0.0f),
                   (nm0 <= sage2::kNegInfHalf) || (s0 <= sage2::kNegInfHalf));
        float ts0 = (p0.x + p0.y) + (p0.z + p0.w);
        ts0 += simd_shuffle_xor(ts0, ushort(1));
        ts0 += simd_shuffle_xor(ts0, ushort(8));
        sum_s0 += ts0;
        tg.xchg[rg][0][lane].bcast.p0 = as_type<ushort4>(Val4(p0));
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      {
        const uint r_q1 = (rg * 16u + uint(sm) + 8u) / 12u;
        const bool qv1 = (r_q1 < m_gvalid);
        const uint end1 = qv1 ? (p.cache_start + m_tbase + r_q1 + 1u) : 0u;
        const uint bit1 = 1u << r_q1;
        float4 s1 = (float4(S[4], S[5], S[6], S[7]) + tg.xchg[rg][0][lane].f4[1]) +
                    (tg.xchg[rg][1][lane].f4[1] + tg.xchg[rg][2][lane].f4[1]);
        const bool4 ok_s1 = qv1 && ((m_cur & bit1) != 0u) && (at_cur < end1);
        s1 = select(float4(sage2::kNegInf), s1 * kScale2, ok_s1);
        float m1 = max(max(s1.x, s1.y), max(s1.z, s1.w));
        m1 = max(m1, simd_shuffle_xor(m1, ushort(1)));
        m1 = max(m1, simd_shuffle_xor(m1, ushort(8)));
        const float nm1 = max(max_s1, m1);
        const float fac1 = (max_s1 <= sage2::kNegInfHalf) ? 0.0f : fast::exp2(max_s1 - nm1);
        max_s1 = nm1;
        sum_s1 *= fac1;
        const float4 p1 =
            select(fast::exp2(s1 - nm1), float4(0.0f),
                   (nm1 <= sage2::kNegInfHalf) || (s1 <= sage2::kNegInfHalf));
        float ts1 = (p1.x + p1.y) + (p1.z + p1.w);
        ts1 += simd_shuffle_xor(ts1, ushort(1));
        ts1 += simd_shuffle_xor(ts1, ushort(8));
        sum_s1 += ts1;
        tg.xchg[rg][0][lane].bcast.p1 = as_type<ushort4>(Val4(p1));
        tg.xchg[rg][0][lane].bcast.fac = float2(fac0, fac1);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. In-register O rescale + Direct-L1 BK=16 Apple10 NAX P @ V (reload phys/r!).
    {
      const float2 fc = tg.xchg[rg][0][lane].bcast.fac;
      const F8 fv(fc.x, fc.x, fc.x, fc.x, fc.y, fc.y, fc.y, fc.y);
      O0 *= fv;
      O1 *= fv;
      O2 *= fv;
      O3 *= fv;

      const Val4 hp0 = as_type<Val4>(tg.xchg[rg][0][lane].bcast.p0);
      const Val4 hp1 = as_type<Val4>(tg.xchg[rg][0][lane].bcast.p1);
      const Val8 P_cur(hp0.x, hp0.y, hp0.z, hp0.w, hp1.x, hp1.y, hp1.z, hp1.w);
      const uint sub_sm = uint(sm) & 3u;
      const uint b0 = uint(sm) >> 2u;
      const uint b1 = b0 + 2u;
      const uint phys0 = bm.phys[b0];
      const uint phys1 = bm.phys[b1];
      const bool ok0 =
          (phys0 != 0xFFFFFFFFu) && ((bm.at0[b0] + sub_sm) < m_end_max);
      const bool ok1 =
          (phys1 != 0xFFFFFFFFu) && ((bm.at0[b1] + sub_sm) < m_end_max);
      const uint r0 = ok0 ? (bm.within[b0] + sub_sm) : 0u;
      const uint r1 = ok1 ? (bm.within[b1] + sub_sm) : 0u;
      if constexpr (KV_MODE == 2u) {
        device const uchar *vp0 =
            vc + (ok0 ? ulong(phys0) * ulong(page_bytes) : 0ul);
        device const uchar *vp1 =
            vc + (ok1 ? ulong(phys1) * ulong(page_bytes) : 0ul);
        device const KvAffine4VecMeta *vm0 =
            reinterpret_cast<device const KvAffine4VecMeta *>(vp0 +
                                                              all_codes_bytes) +
            ulong(kvh) * p.page_tokens;
        device const KvAffine4VecMeta *vm1 =
            reinterpret_cast<device const KvAffine4VecMeta *>(vp1 +
                                                              all_codes_bytes) +
            ulong(kvh) * p.page_tokens;
        const half s0 = ok0 ? vm0[r0].scale[aff_grp] : 0.0h;
        const half z0 = ok0 ? vm0[r0].zero[aff_grp] : 0.0h;
        const half s1 = ok1 ? vm1[r1].scale[aff_grp] : 0.0h;
        const half z1 = ok1 ? vm1[r1].zero[aff_grp] : 0.0h;
        device const ushort *p0 =
            reinterpret_cast<device const ushort *>(vp0 + grp_code_off) +
            r0 * 32u + sn_u16;
        device const ushort *p1 =
            reinterpret_cast<device const ushort *>(vp1 + grp_code_off) +
            r1 * 32u + sn_u16;
        {
          const Val8 v0 = qsa_g4_dequant_aff4_safe(p0, p1, ok0, ok1, s0, z0, s1, z1, 0u);
          const Val8 v1 = qsa_g4_dequant_aff4_safe(p0, p1, ok0, ok1, s0, z0, s1, z1, 4u);
          qsa_nax_mma_16x32x16_nn<half>(O0, O1, P_cur, v0, v1);
        }
        {
          const Val8 v2 = qsa_g4_dequant_aff4_safe(p0, p1, ok0, ok1, s0, z0, s1, z1, 8u);
          const Val8 v3 = qsa_g4_dequant_aff4_safe(p0, p1, ok0, ok1, s0, z0, s1, z1, 12u);
          qsa_nax_mma_16x32x16_nn<half>(O2, O3, P_cur, v2, v3);
        }
      } else {
        device const bfloat *v_bf = reinterpret_cast<device const bfloat *>(vc);
        device const bfloat *p0 =
            v_bf + (ok0 ? (ulong(phys0) * p.page_tokens + r0) *
                                  ulong(bf16_kv_stride) +
                              bf16_col_base
                        : 0ul);
        device const bfloat *p1 =
            v_bf + (ok1 ? (ulong(phys1) * p.page_tokens + r1) *
                                  ulong(bf16_kv_stride) +
                              bf16_col_base
                        : 0ul);
        {
          const Val8 v0 = qsa_g4_load_bf16_safe(p0, p1, ok0, ok1, 0u);
          const Val8 v1 = qsa_g4_load_bf16_safe(p0, p1, ok0, ok1, 16u);
          qsa_nax_mma_16x32x16_nn<bfloat>(O0, O1, P_cur, v0, v1);
        }
        {
          const Val8 v2 = qsa_g4_load_bf16_safe(p0, p1, ok0, ok1, 32u);
          const Val8 v3 = qsa_g4_load_bf16_safe(p0, p1, ok0, ok1, 48u);
          qsa_nax_mma_16x32x16_nn<bfloat>(O2, O3, P_cur, v2, v3);
        }
      }
    }
    if (ti + 1u < m_total_tiles) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Direct-from-register Epilogue (0 out staging): broadcast 1/l + sigmoid gate.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float rcp0 = 0.0f;
  float rcp1 = 0.0f;
  if (dp == 0u) {
    rcp0 = (sum_s0 > 0.0f) ? (1.0f / sum_s0) : 0.0f;
    rcp1 = (sum_s1 > 0.0f) ? (1.0f / sum_s1) : 0.0f;
    tg.xchg[rg][0][lane].bcast.fac = float2(rcp0, rcp1);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (dp != 0u) {
    const float2 r = tg.xchg[rg][0][lane].bcast.fac;
    rcp0 = r.x;
    rcp1 = r.y;
  }

  const uint m_tbase = tg.meta[1];
  const uint m_kvh = tg.meta[2];
  const uint m_gvalid = tg.meta[6];
  const uint qrow0 = rg * 16u + uint(sm);
  const uint qrow1 = qrow0 + 8u;
  const uint r_q0 = qrow0 / 12u;
  const uint h_q0 = qrow0 - r_q0 * 12u;
  const uint r_q1 = qrow1 / 12u;
  const uint h_q1 = qrow1 - r_q1 * 12u;
  const bool qv0 = (r_q0 < m_gvalid);
  const bool qv1 = (r_q1 < m_gvalid);
  const uint tok0 = m_tbase + r_q0;
  const uint tok1 = m_tbase + r_q1;
  const uint qh0 = m_kvh * 12u + h_q0;
  const uint qh1 = m_kvh * 12u + h_q1;

  const bool has_gate = (p.gate_token_stride != 0u && p.gate_head_stride != 0u);
  if (qv0) {
    device bfloat *op =
        out + (ulong(tok0) * p.query_heads + qh0) * 256ul + d_offset + uint(sn);
    if (has_gate) {
      device const bfloat *gp =
          gate + ulong(tok0) * p.gate_token_stride +
          ulong(qh0) * p.gate_head_stride + d_offset + uint(sn);
      *reinterpret_cast<device bfloat4 *>(op + 0u) = bfloat4(
          float4(bfloat4(float4(O0[0], O0[1], O0[2], O0[3]) * rcp0)) *
          float4(bfloat4(1.0f / (1.0f + precise::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 0u)))))));
      *reinterpret_cast<device bfloat4 *>(op + 16u) = bfloat4(
          float4(bfloat4(float4(O1[0], O1[1], O1[2], O1[3]) * rcp0)) *
          float4(bfloat4(1.0f / (1.0f + precise::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 16u)))))));
      *reinterpret_cast<device bfloat4 *>(op + 32u) = bfloat4(
          float4(bfloat4(float4(O2[0], O2[1], O2[2], O2[3]) * rcp0)) *
          float4(bfloat4(1.0f / (1.0f + precise::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 32u)))))));
      *reinterpret_cast<device bfloat4 *>(op + 48u) = bfloat4(
          float4(bfloat4(float4(O3[0], O3[1], O3[2], O3[3]) * rcp0)) *
          float4(bfloat4(1.0f / (1.0f + precise::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 48u)))))));
    } else {
      *reinterpret_cast<device bfloat4 *>(op + 0u) =
          bfloat4(float4(O0[0], O0[1], O0[2], O0[3]) * rcp0);
      *reinterpret_cast<device bfloat4 *>(op + 16u) =
          bfloat4(float4(O1[0], O1[1], O1[2], O1[3]) * rcp0);
      *reinterpret_cast<device bfloat4 *>(op + 32u) =
          bfloat4(float4(O2[0], O2[1], O2[2], O2[3]) * rcp0);
      *reinterpret_cast<device bfloat4 *>(op + 48u) =
          bfloat4(float4(O3[0], O3[1], O3[2], O3[3]) * rcp0);
    }
  }
  if (qv1) {
    device bfloat *op =
        out + (ulong(tok1) * p.query_heads + qh1) * 256ul + d_offset + uint(sn);
    if (has_gate) {
      device const bfloat *gp =
          gate + ulong(tok1) * p.gate_token_stride +
          ulong(qh1) * p.gate_head_stride + d_offset + uint(sn);
      *reinterpret_cast<device bfloat4 *>(op + 0u) = bfloat4(
          float4(bfloat4(float4(O0[4], O0[5], O0[6], O0[7]) * rcp1)) *
          float4(bfloat4(1.0f / (1.0f + precise::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 0u)))))));
      *reinterpret_cast<device bfloat4 *>(op + 16u) = bfloat4(
          float4(bfloat4(float4(O1[4], O1[5], O1[6], O1[7]) * rcp1)) *
          float4(bfloat4(1.0f / (1.0f + precise::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 16u)))))));
      *reinterpret_cast<device bfloat4 *>(op + 32u) = bfloat4(
          float4(bfloat4(float4(O2[4], O2[5], O2[6], O2[7]) * rcp1)) *
          float4(bfloat4(1.0f / (1.0f + precise::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 32u)))))));
      *reinterpret_cast<device bfloat4 *>(op + 48u) = bfloat4(
          float4(bfloat4(float4(O3[4], O3[5], O3[6], O3[7]) * rcp1)) *
          float4(bfloat4(1.0f / (1.0f + precise::exp(-float4(*reinterpret_cast<device const bfloat4 *>(gp + 48u)))))));
    } else {
      *reinterpret_cast<device bfloat4 *>(op + 0u) =
          bfloat4(float4(O0[4], O0[5], O0[6], O0[7]) * rcp1);
      *reinterpret_cast<device bfloat4 *>(op + 16u) =
          bfloat4(float4(O1[4], O1[5], O1[6], O1[7]) * rcp1);
      *reinterpret_cast<device bfloat4 *>(op + 32u) =
          bfloat4(float4(O2[4], O2[5], O2[6], O2[7]) * rcp1);
      *reinterpret_cast<device bfloat4 *>(op + 48u) =
          bfloat4(float4(O3[4], O3[5], O3[6], O3[7]) * rcp1);
    }
  }
}

} // namespace qsa_rtb

// ============================================================================
// Qwen4 QSA Prefill Route B NAX-MMA Entry Points
// ============================================================================
[[max_total_threads_per_threadgroup(128)]]
kernel void qwen4_index_scores_nax(
    device const bfloat *query [[buffer(0)]],
    device const bfloat *pooled [[buffer(1)]],
    device float *scores [[buffer(2)]],
    device const uint *pages [[buffer(3)]],
    constant QsaIndexScoresNaxParams &p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup qsa_rtb::QsaIndexScoresNaxTg tg_mem;
  const uint max_blocks_clean = p.max_blocks & 0x7FFFFFFFu;
  if (p.rows == 0u || p.nh != 4u || p.d != 128u || p.ratio == 0u ||
      max_blocks_clean == 0u) {
    return;
  }

  const uint t0 = tg.y * 16u;
  const uint b0 = tg.x * 64u;
  if (t0 >= p.rows || b0 >= max_blocks_clean) {
    return;
  }

  const uint valid_m = min(16u, p.rows - t0);
  const uint t_max = t0 + valid_m - 1u;
  const uint count_max = min(
      max_blocks_clean,
      uint((ulong(p.start) + ulong(t_max) + 1ul) / ulong(p.ratio)));
  if (count_max <= p.topk || b0 >= count_max) {
    return;
  }

  const bool mask_evicted = ((p.flags & 1u) != 0u) && (p.page_tokens > 0u);
  if (mask_evicted && tid < 64u) {
    const uint blk = b0 + tid;
    bool ev = false;
    if (blk < count_max) {
      const uint lpage =
          uint((ulong(blk) * ulong(p.ratio)) / ulong(p.page_tokens));
      ev = (pages[lpage] == 0xFFFFFFFFu);
    }
    tg_mem.evicted[tid] = ev ? uchar(1u) : uchar(0u);
  }

  constexpr auto desc_mul = matmul2d_descriptor(
      16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(
      16, 32, 32, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroup> op_mul;
  matmul2d<desc_acc, execution_simdgroup> op_acc;

  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tQ_sg(
      tg_mem.u.qk.q[sg], dextents<int32_t, 2>(32, 16));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tK0(
      tg_mem.u.qk.k, dextents<int32_t, 2>(32, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tK1(
      tg_mem.u.qk.k + 32u * 32u, dextents<int32_t, 2>(32, 32));

  auto ct_d0 = op_acc.template get_destination_cooperative_tensor<
      decltype(tQ_sg), decltype(tK0), float>();
  auto ct_d1 = op_acc.template get_destination_cooperative_tensor<
      decltype(tQ_sg), decltype(tK1), float>();

  const uint r_base = tid >> 3u;
  const uint c4 = tid & 7u;

  SAGE2_NOUNROLL
  for (uint k_step = 0u; k_step < 4u; ++k_step) {
    const uint d_off = k_step * 32u;
    SAGE2_UNROLL
    for (uint r4 = 0u; r4 < 4u; ++r4) {
      const uint qh_row = r4 * 16u + r_base;
      const uint t_loc = qh_row >> 2u;
      const uint h_loc = qh_row & 3u;
      threadgroup bfloat4 *q_dst = reinterpret_cast<threadgroup bfloat4 *>(
          tg_mem.u.qk.q[h_loc] + t_loc * 32u);
      if (t_loc < valid_m) {
        device const bfloat4 *q_src = reinterpret_cast<device const bfloat4 *>(
            query + (ulong(t0 + t_loc) * 4ul + ulong(h_loc)) * 128ul +
            ulong(d_off));
        q_dst[c4] = q_src[c4];
      } else {
        q_dst[c4] = bfloat4(bfloat(0.0f));
      }

      const uint b_loc = qh_row;
      const uint blk = b0 + b_loc;
      threadgroup bfloat4 *k_dst =
          reinterpret_cast<threadgroup bfloat4 *>(tg_mem.u.qk.k + b_loc * 32u);
      if (blk < count_max) {
        device const bfloat4 *k_src = reinterpret_cast<device const bfloat4 *>(
            pooled + ulong(blk) * 128ul + ulong(d_off));
        k_dst[c4] = k_src[c4];
      } else {
        k_dst[c4] = bfloat4(bfloat(0.0f));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_step == 0u) {
      op_mul.run(tQ_sg, tK0, ct_d0);
      op_mul.run(tQ_sg, tK1, ct_d1);
    } else {
      op_acc.run(tQ_sg, tK0, ct_d0);
      op_acc.run(tQ_sg, tK1, ct_d1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float sqrt_d = precise::sqrt(float(p.d));
  const bool row_aligned4 = ((max_blocks_clean & 3u) == 0u);

  SAGE2_UNROLL
  for (uint half_n = 0u; half_n < 2u; ++half_n) {
    const uint b_half = b0 + half_n * 32u;
    if (b_half >= count_max) {
      break;
    }
    if (half_n == 1u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    {
      tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(
          tg_mem.u.s[sg], dextents<int32_t, 2>(32, 16));
      if (half_n == 0u) {
        ct_d0.store(tS);
      } else {
        ct_d1.store(tS);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t_loc = r_base;
    if (t_loc < valid_m) {
      const uint t_glob = t0 + t_loc;
      const uint count_t = min(
          max_blocks_clean,
          uint((ulong(p.start) + ulong(t_glob) + 1ul) / ulong(p.ratio)));
      const uint b_col = b_half + c4 * 4u;
      if (count_t > p.topk && b_col < count_t) {
        const uint idx4 = t_loc * 8u + c4;
        const float4 s0 =
            reinterpret_cast<const threadgroup float4 *>(tg_mem.u.s[0])[idx4];
        const float4 s1 =
            reinterpret_cast<const threadgroup float4 *>(tg_mem.u.s[1])[idx4];
        const float4 s2 =
            reinterpret_cast<const threadgroup float4 *>(tg_mem.u.s[2])[idx4];
        const float4 s3 =
            reinterpret_cast<const threadgroup float4 *>(tg_mem.u.s[3])[idx4];
        float4 res = (max(s0, float4(0.0f)) + max(s1, float4(0.0f))) +
                     (max(s2, float4(0.0f)) + max(s3, float4(0.0f)));
        res = precise::divide(res, float4(sqrt_d));
        uint4 bits = as_type<uint4>(res);
        if (mask_evicted) {
          const uint ev_off = half_n * 32u + c4 * 4u;
          if (tg_mem.evicted[ev_off + 0u] != 0u) bits.x = 0xFF800000u;
          if (tg_mem.evicted[ev_off + 1u] != 0u) bits.y = 0xFF800000u;
          if (tg_mem.evicted[ev_off + 2u] != 0u) bits.z = 0xFF800000u;
          if (tg_mem.evicted[ev_off + 3u] != 0u) bits.w = 0xFF800000u;
        }
        device uint *out_u = reinterpret_cast<device uint *>(
            scores + ulong(t_glob) * ulong(max_blocks_clean) + ulong(b_col));
        if (row_aligned4 && ((reinterpret_cast<ulong>(out_u) & 15ul) == 0ul) &&
            (b_col + 4u <= count_t)) {
          *reinterpret_cast<device uint4 *>(out_u) = bits;
        } else {
          if (b_col + 0u < count_t) out_u[0] = bits.x;
          if (b_col + 1u < count_t) out_u[1] = bits.y;
          if (b_col + 2u < count_t) out_u[2] = bits.z;
          if (b_col + 3u < count_t) out_u[3] = bits.w;
        }
      }
    }
  }
}

// ============================================================================
// Stage 2A (WI-P2a): BM=64 x BN=32 x K=128 Zero-Q-SRAM NAX Block Indexer
//   - Only 32 pooled keys (8,192 B) live in TG SRAM; 4 SGs stream 4 Q rows each
//     directly from device memory -> 4x less pooled DRAM traffic vs BM=16.
//   - Apple10 fast path reduces 4 heads via simd_shuffle_xor in registers
//     (zero TG SRAM writes, zero barriers inside the 4-part loop).
// ============================================================================
[[max_total_threads_per_threadgroup(128)]]
kernel void qwen4_index_scores_bm64_nax(
    device const bfloat *query [[buffer(0)]],
    device const bfloat *pooled [[buffer(1)]],
    device float *scores [[buffer(2)]],
    device const uint *pages [[buffer(3)]],
    constant QsaIndexScoresNaxParams &p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]]) {
  threadgroup qsa_rtb::QsaIndexScoresBm64Tg tg_mem;
  const uint max_blocks_clean = p.max_blocks & 0x7FFFFFFFu;
  if (p.rows == 0u || p.nh != 4u || p.d != 128u || p.ratio == 0u ||
      max_blocks_clean == 0u) {
    return;
  }

  const uint t0 = tg.y * 64u;
  if (t0 >= p.rows) {
    return;
  }
  const uint valid_m = min(64u, p.rows - t0);
  const uint t_max = t0 + valid_m - 1u;
  const uint count_max = min(
      max_blocks_clean,
      uint((ulong(p.start) + ulong(t_max) + 1ul) / ulong(p.ratio)));
  if (count_max <= p.topk) {
    return;
  }

  const uint total_steps = (count_max + 31u) >> 5u;
  const uint per = (total_steps + tpg.x - 1u) / tpg.x;
  const uint s0 = min(total_steps, tg.x * per);
  const uint s1 = min(total_steps, s0 + per);
  if (s0 >= s1) {
    return;
  }

  const float sqrt_d = precise::sqrt(float(p.d));
  const bool row_aligned4 = ((max_blocks_clean & 3u) == 0u);
  const bool mask_evicted = ((p.flags & 1u) != 0u) && (p.page_tokens > 0u);
  const bool apple10_fast = sage2::sage2_has_apple10_nax_layout();

  constexpr auto desc = matmul2d_descriptor(
      16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;

  const uint h_slot = (uint(lane) >> 1u) & 3u;
  const uint r_base_sg = uint(lane) >> 4u;
  const uint sn = (((uint(lane) >> 2u) & 2u) | (uint(lane) & 1u)) << 2u;

  SAGE2_NOUNROLL
  for (uint s = s0; s < s1; ++s) {
    const uint block0 = s * 32u;

    // 1. Cooperative load of 32 pooled keys x 128 bf16 (512 uint4s / 128 thr = 4).
    SAGE2_UNROLL
    for (uint i = 0u; i < 4u; ++i) {
      const uint chunk = i * 128u + tid;
      const uint b_loc = chunk >> 4u;
      const uint c_off = chunk & 15u;
      const uint blk = block0 + b_loc;
      uint4 val = uint4(0u);
      if (blk < count_max) {
        val = reinterpret_cast<device const uint4 *>(
            pooled + ulong(blk) * 128ul)[c_off];
      }
      reinterpret_cast<threadgroup uint4 *>(tg_mem.k)[chunk] = val;
    }

    // 2. Register-resident 32-bit evicted mask (0 B TG SRAM, 0 barriers).
    uint evicted_mask = 0u;
    if (mask_evicted) {
      const uint blk = block0 + uint(lane);
      bool ev = false;
      if (blk < count_max) {
        const uint lpage =
            uint((ulong(blk) * ulong(p.ratio)) / ulong(p.page_tokens));
        ev = (pages[lpage] == 0xFFFFFFFFu);
      }
      evicted_mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(ev)));
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tK(
        tg_mem.k, dextents<int32_t, 2>(128, 32));

    // 3. 4 parts x 4 SGs x 4 Q rows = 64 query rows per TG against staged tK.
    SAGE2_NOUNROLL
    for (uint part = 0u; part < 4u; ++part) {
      const uint sg_t0 = t0 + part * 16u + sg * 4u;
      const uint sg_valid = (sg_t0 < p.rows) ? min(4u, p.rows - sg_t0) : 0u;
      const uint sg_count_max =
          (sg_valid > 0u)
              ? min(max_blocks_clean,
                    uint((ulong(p.start) + ulong(sg_t0 + sg_valid - 1u) + 1ul) /
                         ulong(p.ratio)))
              : 0u;
      const bool sg_active =
          (sg_valid > 0u) && (sg_count_max > p.topk) && (block0 < sg_count_max);

      if (apple10_fast) {
        if (sg_active) {
          if (sg_valid == 4u) {
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ_sg(
                const_cast<device bfloat *>(query + ulong(sg_t0) * 512ul),
                dextents<int32_t, 2>(128, 16));
            auto ct_d = op.template get_destination_cooperative_tensor<
                decltype(tQ_sg), decltype(tK), float>();
            op.run(tQ_sg, tK, ct_d);

            float4 lo0 = max(float4(ct_d[0], ct_d[1], ct_d[2], ct_d[3]),
                             float4(0.0f));
            float4 lo1 = max(float4(ct_d[4], ct_d[5], ct_d[6], ct_d[7]),
                             float4(0.0f));
            float4 hi0 = max(float4(ct_d[8], ct_d[9], ct_d[10], ct_d[11]),
                             float4(0.0f));
            float4 hi1 = max(float4(ct_d[12], ct_d[13], ct_d[14], ct_d[15]),
                             float4(0.0f));

            lo0 += simd_shuffle_xor(lo0, ushort(2));
            lo0 += simd_shuffle_xor(lo0, ushort(4));
            lo1 += simd_shuffle_xor(lo1, ushort(2));
            lo1 += simd_shuffle_xor(lo1, ushort(4));
            hi0 += simd_shuffle_xor(hi0, ushort(2));
            hi0 += simd_shuffle_xor(hi0, ushort(4));
            hi1 += simd_shuffle_xor(hi1, ushort(2));
            hi1 += simd_shuffle_xor(hi1, ushort(4));

            uint w_r;
            uint w_col;
            float4 val;
            if (h_slot == 0u) {
              w_r = r_base_sg;
              w_col = sn;
              val = lo0;
            } else if (h_slot == 1u) {
              w_r = r_base_sg + 2u;
              w_col = sn;
              val = lo1;
            } else if (h_slot == 2u) {
              w_r = r_base_sg;
              w_col = sn + 16u;
              val = hi0;
            } else {
              w_r = r_base_sg + 2u;
              w_col = sn + 16u;
              val = hi1;
            }

            const uint t_glob = sg_t0 + w_r;
            const uint count_t = min(
                max_blocks_clean,
                uint((ulong(p.start) + ulong(t_glob) + 1ul) / ulong(p.ratio)));
            const uint b_col = block0 + w_col;
            if (count_t > p.topk && b_col < count_t) {
              val = precise::divide(val, float4(sqrt_d));
              uint4 bits = as_type<uint4>(val);
              if (mask_evicted) {
                const uint ev4 = (evicted_mask >> w_col) & 0xFu;
                if (ev4 & 1u) bits.x = 0xFF800000u;
                if (ev4 & 2u) bits.y = 0xFF800000u;
                if (ev4 & 4u) bits.z = 0xFF800000u;
                if (ev4 & 8u) bits.w = 0xFF800000u;
              }
              device uint *out_u = reinterpret_cast<device uint *>(
                  scores + ulong(t_glob) * ulong(max_blocks_clean) +
                  ulong(b_col));
              if (row_aligned4 &&
                  ((reinterpret_cast<ulong>(out_u) & 15ul) == 0ul) &&
                  (b_col + 4u <= count_t)) {
                *reinterpret_cast<device uint4 *>(out_u) = bits;
              } else {
                if (b_col + 0u < count_t) out_u[0] = bits.x;
                if (b_col + 1u < count_t) out_u[1] = bits.y;
                if (b_col + 2u < count_t) out_u[2] = bits.z;
                if (b_col + 3u < count_t) out_u[3] = bits.w;
              }
            }
          } else {
            // Bounds-checked ragged tail for final 1..3 rows (p.rows % 4 != 0).
            const uint b_loc = uint(lane);
            const uint blk = block0 + b_loc;
            const bool is_ev =
                mask_evicted && ((evicted_mask & (1u << b_loc)) != 0u);
            threadgroup const bfloat4 *k_ptr =
                reinterpret_cast<threadgroup const bfloat4 *>(
                    tg_mem.k + b_loc * 128u);
            for (uint r_loc = 0u; r_loc < sg_valid; ++r_loc) {
              const uint t_glob = sg_t0 + r_loc;
              const uint count_t = min(
                  max_blocks_clean,
                  uint((ulong(p.start) + ulong(t_glob) + 1ul) / ulong(p.ratio)));
              if (count_t > p.topk && blk < count_t) {
                uint bits;
                if (is_ev) {
                  bits = 0xFF800000u;
                } else {
                  float sum = 0.0f;
                  for (uint h = 0u; h < 4u; ++h) {
                    device const bfloat4 *q_ptr =
                        reinterpret_cast<device const bfloat4 *>(
                            query + (ulong(t_glob) * 4ul + ulong(h)) * 128ul);
                    float dot = 0.0f;
                    for (uint c = 0u; c < 32u; ++c) {
                      const float4 qv = float4(q_ptr[c]);
                      const float4 kv = float4(k_ptr[c]);
                      dot = fma(qv.x, kv.x, dot);
                      dot = fma(qv.y, kv.y, dot);
                      dot = fma(qv.z, kv.z, dot);
                      dot = fma(qv.w, kv.w, dot);
                    }
                    sum += max(dot, 0.0f);
                  }
                  bits = as_type<uint>(precise::divide(sum, sqrt_d));
                }
                reinterpret_cast<device uint *>(
                    scores + ulong(t_glob) * ulong(max_blocks_clean))[blk] =
                    bits;
              }
            }
          }
        }
      } else {
        // Apple9 fallback (DCE'd on Apple10).
        const bool full_na9 = sg_active && (sg_valid == 4u);
        for (uint sg_turn = 0u; sg_turn < 4u; ++sg_turn) {
          if (sg == sg_turn && full_na9) {
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ_sg(
                const_cast<device bfloat *>(query + ulong(sg_t0) * 512ul),
                dextents<int32_t, 2>(128, 16));
            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(
                tg_mem.s_fallback, dextents<int32_t, 2>(32, 16));
            auto ct_d = op.template get_destination_cooperative_tensor<
                decltype(tQ_sg), decltype(tK), float>();
            op.run(tQ_sg, tK, ct_d);
            ct_d.store(tS);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint r_loc = uint(lane) >> 3u;
            const uint c4 = uint(lane) & 7u;
            const uint t_glob = sg_t0 + r_loc;
            const uint count_t = min(
                max_blocks_clean,
                uint((ulong(p.start) + ulong(t_glob) + 1ul) / ulong(p.ratio)));
            const uint b_col = block0 + c4 * 4u;
            if (count_t > p.topk && b_col < count_t) {
              threadgroup const float4 *sf =
                  reinterpret_cast<threadgroup const float4 *>(
                      tg_mem.s_fallback);
              const float4 s0v = sf[(r_loc * 4u + 0u) * 8u + c4];
              const float4 s1v = sf[(r_loc * 4u + 1u) * 8u + c4];
              const float4 s2v = sf[(r_loc * 4u + 2u) * 8u + c4];
              const float4 s3v = sf[(r_loc * 4u + 3u) * 8u + c4];
              float4 res = (max(s0v, float4(0.0f)) + max(s1v, float4(0.0f))) +
                           (max(s2v, float4(0.0f)) + max(s3v, float4(0.0f)));
              res = precise::divide(res, float4(sqrt_d));
              uint4 bits = as_type<uint4>(res);
              if (mask_evicted) {
                const uint ev4 = (evicted_mask >> (c4 * 4u)) & 0xFu;
                if (ev4 & 1u) bits.x = 0xFF800000u;
                if (ev4 & 2u) bits.y = 0xFF800000u;
                if (ev4 & 4u) bits.z = 0xFF800000u;
                if (ev4 & 8u) bits.w = 0xFF800000u;
              }
              device uint *out_u = reinterpret_cast<device uint *>(
                  scores + ulong(t_glob) * ulong(max_blocks_clean) +
                  ulong(b_col));
              if (row_aligned4 &&
                  ((reinterpret_cast<ulong>(out_u) & 15ul) == 0ul) &&
                  (b_col + 4u <= count_t)) {
                *reinterpret_cast<device uint4 *>(out_u) = bits;
              } else {
                if (b_col + 0u < count_t) out_u[0] = bits.x;
                if (b_col + 1u < count_t) out_u[1] = bits.y;
                if (b_col + 2u < count_t) out_u[2] = bits.z;
                if (b_col + 3u < count_t) out_u[3] = bits.w;
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sg_active && sg_valid < 4u) {
          const uint b_loc = uint(lane);
          const uint blk = block0 + b_loc;
          const bool is_ev =
              mask_evicted && ((evicted_mask & (1u << b_loc)) != 0u);
          threadgroup const bfloat4 *k_ptr =
              reinterpret_cast<threadgroup const bfloat4 *>(
                  tg_mem.k + b_loc * 128u);
          for (uint r_loc = 0u; r_loc < sg_valid; ++r_loc) {
            const uint t_glob = sg_t0 + r_loc;
            const uint count_t = min(
                max_blocks_clean,
                uint((ulong(p.start) + ulong(t_glob) + 1ul) / ulong(p.ratio)));
            if (count_t > p.topk && blk < count_t) {
              uint bits;
              if (is_ev) {
                bits = 0xFF800000u;
              } else {
                float sum = 0.0f;
                for (uint h = 0u; h < 4u; ++h) {
                  device const bfloat4 *q_ptr =
                      reinterpret_cast<device const bfloat4 *>(
                          query + (ulong(t_glob) * 4ul + ulong(h)) * 128ul);
                  float dot = 0.0f;
                  for (uint c = 0u; c < 32u; ++c) {
                    const float4 qv = float4(q_ptr[c]);
                    const float4 kv = float4(k_ptr[c]);
                    dot = fma(qv.x, kv.x, dot);
                    dot = fma(qv.y, kv.y, dot);
                    dot = fma(qv.z, kv.z, dot);
                    dot = fma(qv.w, kv.w, dot);
                  }
                  sum += max(dot, 0.0f);
                }
                bits = as_type<uint>(precise::divide(sum, sqrt_d));
              }
              reinterpret_cast<device uint *>(
                  scores + ulong(t_glob) * ulong(max_blocks_clean))[blk] = bits;
            }
          }
        }
      }
    }

    if (s + 1u < s1) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void qwen4_sparse_attention_prefill_nax_affine4_planar_hd256(
    device const bfloat *q [[buffer(0)]],
    device const bfloat *gate [[buffer(1)]],
    device const uchar *kc [[buffer(2)]],
    device const uchar *vc [[buffer(3)]],
    device bfloat *out [[buffer(4)]],
    device const uint *pages [[buffer(5)]],
    device const uint *selected [[buffer(6)]],
    constant PagedAttentionParams &p [[buffer(7)]],
    constant QsaPrefillNaxParams &qsa [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup qsa_rtb::QsaPrefillNaxTg<2u> tg;
  qsa_rtb::sparse_attention_prefill_nax_hd256_impl<2u>(
      q, gate, kc, vc, out, pages, selected, p, qsa, tg, tid, lane, sg, g);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void qwen4_sparse_attention_prefill_nax_bf16_hd256(
    device const bfloat *q [[buffer(0)]],
    device const bfloat *gate [[buffer(1)]],
    device const uchar *kc [[buffer(2)]],
    device const uchar *vc [[buffer(3)]],
    device bfloat *out [[buffer(4)]],
    device const uint *pages [[buffer(5)]],
    device const uint *selected [[buffer(6)]],
    constant PagedAttentionParams &p [[buffer(7)]],
    constant QsaPrefillNaxParams &qsa [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup qsa_rtb::QsaPrefillNaxTg<0u> tg;
  qsa_rtb::sparse_attention_prefill_nax_hd256_impl<0u>(
      q, gate, kc, vc, out, pages, selected, p, qsa, tg, tid, lane, sg, g);
}

// ============================================================================
// Stage 8 WI2: Qwen4-35B-A3B 10L QSA Prefill G=4 Exact-Union Entry Points
// ============================================================================
[[max_total_threads_per_threadgroup(128)]]
kernel void qwen4_qsa_prefill_union_g4(
    device const uint *selected [[buffer(0)]],
    device uint *union_packed [[buffer(1)]],
    device uint *union_count [[buffer(2)]],
    constant PagedAttentionParams &p [[buffer(3)]],
    constant QsaPrefillNaxParams &qsa [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  threadgroup qsa_rtb::QsaUnionG4Tg tg;
  const uint g = tg_pos.y;
  const uint t_base = g * 4u;
  if (t_base >= p.tokens || qsa.ratio != 4u || qsa.topk == 0u ||
      qsa.topk > 512u) {
    return;
  }
  const uint g_valid = min(4u, p.tokens - t_base);
  const uint end_max = p.cache_start + t_base + g_valid;
  const uint complete_max = end_max >> 2u;

  // Dense fast-path: all queries in group have complete <= topk -> emit
  // dense sentinel without sorting or reading selected[].
  if (complete_max <= qsa.topk) {
    if (tid == 0u) {
      union_count[g] = 0x80000000u | ((end_max + 3u) >> 2u);
    }
    return;
  }

  const uint total_in = 4u * qsa.topk;
  uint sort_n = 128u;
  while (sort_n < total_in) {
    sort_n <<= 1u;
  }
  const uint per_r = sort_n >> 2u;
  const uint per_r_shift = ctz(per_r);
  const uint per_r_mask = per_r - 1u;

  for (uint idx = tid; idx < sort_n; idx += 128u) {
    const uint r = idx >> per_r_shift;
    const uint j = idx & per_r_mask;
    uint val = 0xFFFFFFFFu;
    if (r < g_valid && j < qsa.topk) {
      const uint end_r = p.cache_start + t_base + r + 1u;
      const uint comp_r = end_r >> 2u;
      if (comp_r > qsa.topk) {
        const uint blk =
            selected[ulong(t_base + r) * ulong(qsa.topk) + ulong(j)];
        if (blk < comp_r) {
          val = (blk << 4u) | (1u << r);
        }
      } else if (j < comp_r) {
        // Mixed dense+sparse boundary group: synthesize dense blocks [0, comp_r).
        val = (j << 4u) | (1u << r);
      }
    }
    // Load r in {1, 3} reversed so already-ascending qwen4_index_select outputs
    // form 2 pre-sorted bitonic pairs and skip 45 of 66 bitonic sort barriers!
    const uint dst_idx =
        ((r & 1u) == 0u) ? idx : ((r << per_r_shift) + (per_r - 1u - j));
    tg.buf[dst_idx] = val;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Verify whether each per_r segment is already monotonic (asc for even r,
  // desc for odd r); fall back to full k=2..sort_n bitonic sort if unsorted.
  bool local_unsorted = false;
  for (uint idx = tid; idx < sort_n; idx += 128u) {
    const uint j = idx & per_r_mask;
    if (j > 0u) {
      const uint r = idx >> per_r_shift;
      const uint prev_v = tg.buf[idx - 1u];
      const uint cur_v = tg.buf[idx];
      if (((r & 1u) == 0u) ? (prev_v > cur_v) : (prev_v < cur_v)) {
        local_unsorted = true;
      }
    }
  }
  const uint sg_unsorted = simd_any(local_unsorted) ? 1u : 0u;
  if (lane == 0u) {
    tg.sg_cnt[sg] = sg_unsorted;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool already_bitonic4 =
      ((tg.sg_cnt[0] | tg.sg_cnt[1] | tg.sg_cnt[2] | tg.sg_cnt[3]) == 0u);

  // Ascending bitonic merge/sort on tg.buf[0 .. sort_n - 1].
  const uint half_n = sort_n >> 1u;
  const uint k_start = already_bitonic4 ? (per_r << 1u) : 2u;
  for (uint k = k_start; k <= sort_n; k <<= 1u) {
    for (uint j = k >> 1u; j > 0u; j >>= 1u) {
      const uint j_mask = j - 1u;
      for (uint p_idx = tid; p_idx < half_n; p_idx += 128u) {
        const uint lo = p_idx & j_mask;
        const uint hi = p_idx - lo;
        const uint i0 = (hi << 1u) | lo;
        const uint i1 = i0 | j;
        const uint a = tg.buf[i0];
        const uint b = tg.buf[i1];
        const bool asc = ((i0 & k) == 0u);
        if ((a > b) == asc) {
          tg.buf[i0] = b;
          tg.buf[i1] = a;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Deduplicate equal block_ids (bitwise-OR mask4) and prefix-compact into
  // union_packed[g, 0..U-1] in 128-element waves.
  if (tid == 0u) {
    tg.chunk_base = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device uint *dst =
      union_packed + ulong(g) * ulong(qsa_rtb::kQsaUnionG4Stride);
  for (uint base = 0u; base < sort_n; base += 128u) {
    if (tg.buf[base] == 0xFFFFFFFFu) {
      break;
    }
    const uint i = base + tid;
    const uint val = tg.buf[i];
    const bool is_head =
        (val != 0xFFFFFFFFu) &&
        (i == 0u || ((tg.buf[i - 1u] >> 4u) != (val >> 4u)));
    uint merged = 0u;
    if (is_head) {
      const uint blk = val >> 4u;
      uint mask4 = val & 0xFu;
      for (uint k = i + 1u; k < sort_n; ++k) {
        const uint nxt = tg.buf[k];
        if (nxt == 0xFFFFFFFFu || (nxt >> 4u) != blk) {
          break;
        }
        mask4 |= (nxt & 0xFu);
      }
      merged = (blk << 4u) | mask4;
    }
    const uint sg_incl = simd_prefix_inclusive_sum(is_head ? 1u : 0u);
    if (lane == 31u) {
      tg.sg_cnt[sg] = sg_incl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_off = (sg > 0u ? tg.sg_cnt[0] : 0u) +
                        (sg > 1u ? tg.sg_cnt[1] : 0u) +
                        (sg > 2u ? tg.sg_cnt[2] : 0u);
    const uint chunk_total =
        tg.sg_cnt[0] + tg.sg_cnt[1] + tg.sg_cnt[2] + tg.sg_cnt[3];
    const uint cur_base = tg.chunk_base;
    if (is_head) {
      dst[cur_base + sg_off + (sg_incl - 1u)] = merged;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      tg.chunk_base = cur_base + chunk_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Merge/append at most 2 exact causal tail blocks (c0 = complete_0, c1 = c0 + 1).
  if (tid == 0u) {
    uint out_n = tg.chunk_base;
    const uint c0 = (p.cache_start + t_base + 1u) >> 2u;
    const uint c1 = c0 + 1u;
    uint tmask0 = 0u;
    uint tmask1 = 0u;
    for (uint r = 0u; r < g_valid; ++r) {
      const uint er = p.cache_start + t_base + r + 1u;
      const uint cr = er >> 2u;
      if ((er & 3u) != 0u) {
        if (cr == c0) {
          tmask0 |= (1u << r);
        } else {
          tmask1 |= (1u << r);
        }
      }
    }
    if (tmask0 != 0u) {
      if (out_n > 0u && (dst[out_n - 1u] >> 4u) == c0) {
        dst[out_n - 1u] |= tmask0;
      } else {
        dst[out_n++] = (c0 << 4u) | tmask0;
      }
    }
    if (tmask1 != 0u) {
      dst[out_n++] = (c1 << 4u) | tmask1;
    }
    union_count[g] = out_n;
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_sparse_attention_prefill_g4_nax_affine4_planar_hd256(
    device const bfloat *q [[buffer(0)]],
    device const bfloat *gate [[buffer(1)]],
    device const uchar *kc [[buffer(2)]],
    device const uchar *vc [[buffer(3)]],
    device bfloat *out [[buffer(4)]],
    device const uint *pages [[buffer(5)]],
    device const uint *union_packed [[buffer(6)]],
    device const uint *union_count [[buffer(7)]],
    constant PagedAttentionParams &p [[buffer(8)]],
    constant QsaPrefillNaxParams &qsa [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup qsa_rtb::QsaPrefillG4NaxTg<2u> tg;
  qsa_rtb::sparse_attention_prefill_g4_nax_hd256_impl<2u>(
      q, gate, kc, vc, out, pages, union_packed, union_count, p, qsa, tg, tid,
      lane, sg, g);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_sparse_attention_prefill_g4_nax_bf16_hd256(
    device const bfloat *q [[buffer(0)]],
    device const bfloat *gate [[buffer(1)]],
    device const uchar *kc [[buffer(2)]],
    device const uchar *vc [[buffer(3)]],
    device bfloat *out [[buffer(4)]],
    device const uint *pages [[buffer(5)]],
    device const uint *union_packed [[buffer(6)]],
    device const uint *union_count [[buffer(7)]],
    constant PagedAttentionParams &p [[buffer(8)]],
    constant QsaPrefillNaxParams &qsa [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup qsa_rtb::QsaPrefillG4NaxTg<0u> tg;
  qsa_rtb::sparse_attention_prefill_g4_nax_hd256_impl<0u>(
      q, gate, kc, vc, out, pages, union_packed, union_count, p, qsa, tg, tid,
      lane, sg, g);
}

// ============================================================================
// [MODEL:Qwen4-35B-A3B] Stage 3B (WI-P3b): G=4 Split-KV Entry Points
//   qsa.flags = (min_entries << 16) | split_count
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_sparse_attention_prefill_g4_nax_split_partial_affine4_planar_hd256(
    device const bfloat *q [[buffer(0)]],
    device const uchar *kc [[buffer(1)]],
    device const uchar *vc [[buffer(2)]],
    device float *partial_max [[buffer(3)]],
    device float *partial_sum [[buffer(4)]],
    device half *partial_output [[buffer(5)]],
    device const uint *pages [[buffer(6)]],
    device const uint *union_packed [[buffer(7)]],
    device const uint *union_count [[buffer(8)]],
    constant PagedAttentionParams &p [[buffer(9)]],
    constant QsaPrefillNaxParams &qsa [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup qsa_rtb::QsaPrefillG4NaxTg<2u> tg;
  qsa_rtb::sparse_attention_prefill_g4_nax_hd256_impl<2u, true>(
      q, nullptr, kc, vc, nullptr, pages, union_packed, union_count, p, qsa, tg,
      tid, lane, sg, g, partial_max, partial_sum, partial_output);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_sparse_attention_prefill_g4_nax_split_partial_bf16_hd256(
    device const bfloat *q [[buffer(0)]],
    device const uchar *kc [[buffer(1)]],
    device const uchar *vc [[buffer(2)]],
    device float *partial_max [[buffer(3)]],
    device float *partial_sum [[buffer(4)]],
    device half *partial_output [[buffer(5)]],
    device const uint *pages [[buffer(6)]],
    device const uint *union_packed [[buffer(7)]],
    device const uint *union_count [[buffer(8)]],
    constant PagedAttentionParams &p [[buffer(9)]],
    constant QsaPrefillNaxParams &qsa [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup qsa_rtb::QsaPrefillG4NaxTg<0u> tg;
  qsa_rtb::sparse_attention_prefill_g4_nax_hd256_impl<0u, true>(
      q, nullptr, kc, vc, nullptr, pages, union_packed, union_count, p, qsa, tg,
      tid, lane, sg, g, partial_max, partial_sum, partial_output);
}

// ============================================================================
// [MODEL:Qwen3.8-Flash-Next] Stage 3 WI3.2 Entry Points (384 thr, 9,376 B SRAM)
// ============================================================================
[[max_total_threads_per_threadgroup(384)]]
kernel void qwen4_sparse_attention_prefill_g4_gqa12_nax_affine4_planar_hd256(
    device const bfloat *q [[buffer(0)]],
    device const bfloat *gate [[buffer(1)]],
    device const uchar *kc [[buffer(2)]],
    device const uchar *vc [[buffer(3)]],
    device bfloat *out [[buffer(4)]],
    device const uint *pages [[buffer(5)]],
    device const uint *union_packed [[buffer(6)]],
    device const uint *union_count [[buffer(7)]],
    constant PagedAttentionParams &p [[buffer(8)]],
    constant QsaPrefillNaxParams &qsa [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup qsa_rtb::QsaPrefillG4Gqa12NaxTg<2u> tg;
  qsa_rtb::sparse_attention_prefill_g4_gqa12_nax_hd256_impl<2u>(
      q, gate, kc, vc, out, pages, union_packed, union_count, p, qsa, tg, tid,
      lane, sg, g);
}

[[max_total_threads_per_threadgroup(384)]]
kernel void qwen4_sparse_attention_prefill_g4_gqa12_nax_bf16_hd256(
    device const bfloat *q [[buffer(0)]],
    device const bfloat *gate [[buffer(1)]],
    device const uchar *kc [[buffer(2)]],
    device const uchar *vc [[buffer(3)]],
    device bfloat *out [[buffer(4)]],
    device const uint *pages [[buffer(5)]],
    device const uint *union_packed [[buffer(6)]],
    device const uint *union_count [[buffer(7)]],
    constant PagedAttentionParams &p [[buffer(8)]],
    constant QsaPrefillNaxParams &qsa [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup qsa_rtb::QsaPrefillG4Gqa12NaxTg<0u> tg;
  qsa_rtb::sparse_attention_prefill_g4_gqa12_nax_hd256_impl<0u>(
      q, gate, kc, vc, out, pages, union_packed, union_count, p, qsa, tg, tid,
      lane, sg, g);
}
