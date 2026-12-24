// W2-B Blade #2 + Dim E Slice E2: 4-Bit Affine Group-128 Paged KV Cache
// (KvStorageFormat::Affine4Group128: 144 B/vec = 128 B uint4 + 16 B half scale/zero
// + 32 B/head/page reserved summary slot) with:
//   1. Lean KV append (dead O(2048) subband summary scan removed) + fused T=1
//      QK-norm + RoPE + affine4 KV-append (+ optional Q->half FOSCAR pack).
//   2. Unified 2-SG HW uint4b_format 16x64x128 NAX Split-KV (R_BLK=6/8/16,
//      ZERO tg_q, ZERO c_acc spill, 2 barriers/page + Law #4 post-loop barrier,
//      normalized half partials + 4-SG log2 half parallel merge) preserving
//      0-ULP AR(T=1) == DFlash2(T=2..8) parity via unified 512-token splits.
//   3. Register-resident Frag16x16 (WM=4, WN=2) Flash-Prefill for HD=256 using
//      exact Law #1 half4(ushort4) nibble unpack + full-rate bfloat*bfloat NAX P@V.
#include "common_math.h"
#include "fwht64.h"
#include "rope_yarn_common.h"
#include "spec_tree_shared.h"
#include <metal_simdgroup>
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

#define AFFINE4_UNROLL _Pragma("clang loop unroll(full)")
#define AFFINE4_ALWAYS_INLINE __attribute__((always_inline))

struct AttentionPostprocessParams {
  uint query_heads;
  uint key_value_heads;
  uint head_dim;
  uint rotary_dim;
  uint tokens;
  uint query_token_stride;
  uint query_head_stride;
  uint key_token_stride;
  uint key_head_stride;
  uint start_position;
  float epsilon;
  float theta;
  float weight_offset;
};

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

struct PagedSplitAttentionParams {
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
  uint split_count;
  uint split_tokens;
};

struct BatchedAttentionPostprocessParams {
  uint query_heads;
  uint key_value_heads;
  uint head_dim;
  uint rotary_dim;
  uint total_tokens;
  uint query_token_stride;
  uint query_head_stride;
  uint key_token_stride;
  uint key_head_stride;
  uint value_token_stride;
  uint batch_size;
  float epsilon;
  float theta;
  float weight_offset;
  uint r_stride;
  uint row_offsets[8];
  uint widths[8];
};

struct BatchedPagedAttentionParams {
  uint query_heads;
  uint key_value_heads;
  uint head_dim;
  uint batch_size;
  uint page_tokens;
  uint page_count;
  uint query_token_stride;
  uint query_head_stride;
  uint gate_token_stride;
  uint gate_head_stride;
  uint split_count;
  uint split_tokens;
  uint r_stride;
  uint n_rblks;
  uint row_offsets[8];
  uint widths[8];
};

struct KvAffine4VecMeta {
  half scale[4];
  half zero[4];
};

namespace affine4_kv {

constant constexpr float kNegInf = -3.402823466e+38f;
constant constexpr float kNegInfHalf = -1.701411733e+38f;
constant constexpr float kLog2e = 1.4426950408889634f;

AFFINE4_ALWAYS_INLINE
inline device const uint *select_pt8(
    uint slot,
    device const uint *pt0, device const uint *pt1,
    device const uint *pt2, device const uint *pt3,
    device const uint *pt4, device const uint *pt5,
    device const uint *pt6, device const uint *pt7) {
  switch (slot) {
  case 0u: return pt0;
  case 1u: return pt1;
  case 2u: return pt2;
  case 3u: return pt3;
  case 4u: return pt4;
  case 5u: return pt5;
  case 6u: return pt6;
  default: return pt7;
  }
}

AFFINE4_ALWAYS_INLINE
inline ulong page_byte_stride(uint page_tokens, uint kv_heads, uint head_dim) {
  // Keep +32ul per-head reserved summary stride identical to KvPagePool layout.
  const ulong vec_bytes = ulong(head_dim / 2u) + 16ul;
  const ulong head_bytes = ulong(page_tokens) * vec_bytes + 32ul;
  return ulong(kv_heads) * head_bytes;
}

AFFINE4_ALWAYS_INLINE
inline void quantize_vec4_g128_core(float4 v, device ushort *dst16, uint lane,
                                    thread half &out_s, thread half &out_z) {
  constexpr float kHalfMax = 65504.0f;
  v = clamp(v, float4(-kHalfMax), float4(kHalfMax));
  const float lane_lo = min(min(v.x, v.y), min(v.z, v.w));
  const float lane_hi = max(max(v.x, v.y), max(v.z, v.w));
  const float gmin = clamp(simd_min(lane_lo), -kHalfMax, kHalfMax);
  const float gmax = clamp(simd_max(lane_hi), -kHalfMax, kHalfMax);
  const half z_h = half(gmin);
  const float z_f = float(z_h);
  const float span = max(0.0f, gmax - z_f);
  const half s_h = half(min(span * (1.0f / 15.0f), kHalfMax));
  const float s_f = float(s_h);
  const float inv_s = (s_f > 0.0f) ? precise::divide(1.0f, s_f) : 0.0f;

  const uint q0 = uint(clamp(rint((v.x - z_f) * inv_s), 0.0f, 15.0f));
  const uint q1 = uint(clamp(rint((v.y - z_f) * inv_s), 0.0f, 15.0f));
  const uint q2 = uint(clamp(rint((v.z - z_f) * inv_s), 0.0f, 15.0f));
  const uint q3 = uint(clamp(rint((v.w - z_f) * inv_s), 0.0f, 15.0f));
  dst16[lane] = ushort(q0 | (q1 << 4u) | (q2 << 8u) | (q3 << 12u));
  out_s = s_h;
  out_z = z_h;
}

AFFINE4_ALWAYS_INLINE
inline void quantize_vec_g128_device(device const bfloat *src_vec,
                                     device uchar *codes_head,
                                     device KvAffine4VecMeta *meta_head,
                                     uint page_tokens, uint within,
                                     uint head_dim, uint lane) {
  half s0 = half(0.0h), z0 = half(0.0h);
  half s1 = half(0.0h), z1 = half(0.0h);
  {
    device const bfloat4 *src4 =
        reinterpret_cast<device const bfloat4 *>(src_vec);
    device ushort *dst16 =
        reinterpret_cast<device ushort *>(codes_head + ulong(within) * 64ul);
    quantize_vec4_g128_core(float4(src4[lane]), dst16, lane, s0, z0);
  }
  if (head_dim == 256u) {
    device const bfloat4 *src4 =
        reinterpret_cast<device const bfloat4 *>(src_vec + 128u);
    device ushort *dst16 = reinterpret_cast<device ushort *>(
        codes_head + (ulong(page_tokens) + ulong(within)) * 64ul);
    quantize_vec4_g128_core(float4(src4[lane]), dst16, lane, s1, z1);
  }
  if (lane == 0u) {
    device KvAffine4VecMeta &m = meta_head[within];
    m.scale[0] = s0;
    m.scale[1] = s1;
    m.scale[2] = half(0.0h);
    m.scale[3] = half(0.0h);
    m.zero[0] = z0;
    m.zero[1] = z1;
    m.zero[2] = half(0.0h);
    m.zero[3] = half(0.0h);
  }
}

AFFINE4_ALWAYS_INLINE
inline void quantize_vec_g128_tg(threadgroup const bfloat *src_vec,
                                 device uchar *codes_head,
                                 device KvAffine4VecMeta *meta_head,
                                 uint page_tokens, uint within, uint head_dim,
                                 uint lane) {
  half s0 = half(0.0h), z0 = half(0.0h);
  half s1 = half(0.0h), z1 = half(0.0h);
  {
    threadgroup const bfloat4 *src4 =
        reinterpret_cast<threadgroup const bfloat4 *>(src_vec);
    device ushort *dst16 =
        reinterpret_cast<device ushort *>(codes_head + ulong(within) * 64ul);
    quantize_vec4_g128_core(float4(src4[lane]), dst16, lane, s0, z0);
  }
  if (head_dim == 256u) {
    threadgroup const bfloat4 *src4 =
        reinterpret_cast<threadgroup const bfloat4 *>(src_vec + 128u);
    device ushort *dst16 = reinterpret_cast<device ushort *>(
        codes_head + (ulong(page_tokens) + ulong(within)) * 64ul);
    quantize_vec4_g128_core(float4(src4[lane]), dst16, lane, s1, z1);
  }
  if (lane == 0u) {
    device KvAffine4VecMeta &m = meta_head[within];
    m.scale[0] = s0;
    m.scale[1] = s1;
    m.scale[2] = half(0.0h);
    m.scale[3] = half(0.0h);
    m.zero[0] = z0;
    m.zero[1] = z1;
    m.zero[2] = half(0.0h);
    m.zero[3] = half(0.0h);
  }
}

// ============================================================================
// Unified 2-SG HW uint4b_format 16x64x128 NAX Split-KV (HD == 256)
// - ZERO tg_q (Q read directly from L2-cached pre-packed [KVH, 2, R_stride, 128])
// - ZERO c_acc spill (single register-resident cooperative_tensor with
//   mode::multiply_accumulate, 0 user arrays / 0 alloca)
// - 2 barriers per page + mandatory Law #4 post-loop barrier before reusing tg_rs
// - Identical 4-lane-per-row softmax reduction across R_BLK=6/8/16 -> 0-ULP
//   AR(T=1) == DFlash2(T=2..8) parity under unified 512-token splits.
// ============================================================================
// Compact <= 15.5 KiB threadgroup storage for 2-SG HW uint4b_format Split-KV:
// Aliases tg_scores (<= 4 KiB) with tg_p (4 KiB) and reserves 11 KiB for
// per-lane c_acc[1..3] (44 floats) so peak live c_acc drops 64 -> 20 floats (0 B spill!).
template <uint R_BLK>
struct A5Nax2SgTgStorage {
  union {
    float scores[R_BLK * 64u]; // <= 4,096 B (R_BLK <= 16)
    half  p[2u * 16u * 64u];   //    4,096 B
  } sp;
  float acc_hi[2u][32u][44u];  // 11,264 B: c_acc1 (0..15) + c_acc2 (16..31) + c_acc3[0..11] (32..43)
  float q_sum[2u * R_BLK];
  uint  row_ctx[R_BLK];
  uint  row_anc_mask[R_BLK];
  float m[R_BLK];
  float l[R_BLK];
  float rs[R_BLK];
  float vb[2u * R_BLK];
};
static_assert(sizeof(A5Nax2SgTgStorage<6u>) <= kApple10MaxPrefillTgSramBytes,
              "A5Nax2SgTgStorage<6> exceeds 16,384 B!");
static_assert(sizeof(A5Nax2SgTgStorage<8u>) <= kApple10MaxPrefillTgSramBytes,
              "A5Nax2SgTgStorage<8> exceeds 16,384 B!");
static_assert(sizeof(A5Nax2SgTgStorage<16u>) <= kApple10MaxPrefillTgSramBytes,
              "A5Nax2SgTgStorage<16> exceeds 16,384 B!");

template <uint R_BLK, bool HasCausalPos>
AFFINE4_ALWAYS_INLINE
inline void a5_nax_2sg_core(
    device const half *q_half,
    device const float *q_sum,
    device const uchar *cache_key,
    device const uchar *cache_value,
    device float *partial_max,
    device float *partial_sum,
    device half *partial_output_half,
    device const uint *page_table,
    device const uint *positions,
    uint query_heads,
    uint key_value_heads,
    uint tokens,
    uint page_tokens,
    uint split_count,
    uint split_tokens,
    uint r_stride,
    uint split,
    uint kvh,
    uint rblk,
    uint slot_row_off,
    threadgroup A5Nax2SgTgStorage<R_BLK> &tg_mem,
    uint lane,
    uint sg) {
  constexpr uint kHeadDim = 256u;
  const uint repeat = query_heads / key_value_heads;
  if (split >= split_count || kvh >= key_value_heads || repeat == 0u ||
      repeat > 16u) {
    return;
  }

  const uint total_active_rows = tokens * repeat;
  const uint row_base = rblk * 16u;
  if (row_base >= total_active_rows) {
    return;
  }
  const uint active_rows = min(R_BLK, total_active_rows - row_base);
  const uint flat_tid = sg * 32u + lane;

  threadgroup float *tg_scores = tg_mem.sp.scores;
  threadgroup half *tg_p = tg_mem.sp.p;
  threadgroup float *tg_q_sum = tg_mem.q_sum;
  threadgroup uint *tg_row_ctx = tg_mem.row_ctx;
  threadgroup float *tg_m = tg_mem.m;
  threadgroup float *tg_l = tg_mem.l;
  threadgroup float *tg_rs = tg_mem.rs;
  threadgroup float *tg_vb = tg_mem.vb;

  uint max_ctx = 0u;
  if constexpr (HasCausalPos) {
    if (flat_tid < R_BLK) {
      if (flat_tid < active_rows) {
        const uint tok = (row_base + flat_tid) / repeat;
        tg_row_ctx[flat_tid] = positions[slot_row_off + tok] + 1u;
      } else {
        tg_row_ctx[flat_tid] = 0u;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    AFFINE4_UNROLL
    for (uint r = 0u; r < R_BLK; ++r) {
      max_ctx = max(max_ctx, tg_row_ctx[r]);
    }
  } else {
    max_ctx = positions[slot_row_off] + 1u;
  }

  const uint pages_per_split = split_tokens / page_tokens;
  const uint total_pages = (max_ctx + page_tokens - 1u) / page_tokens;
  const uint start_page = split * pages_per_split;
  const uint end_page = min(total_pages, start_page + pages_per_split);

  // Fast empty-split exit without touching KV DRAM or partial_output_half.
  if (start_page >= end_page || max_ctx == 0u) {
    if (flat_tid < active_rows) {
      const uint r_global = row_base + flat_tid;
      const uint tok = slot_row_off + (r_global / repeat);
      const uint qh = kvh * repeat + (r_global % repeat);
      const ulong record =
          (ulong(tok) * query_heads + qh) * split_count + split;
      partial_max[record] = kNegInf;
      partial_sum[record] = 0.0f;
    }
    return;
  }

  // Load FOSCAR q_sum for this (kvh, rblk) and initialize softmax accumulators.
  if (flat_tid < R_BLK) {
    tg_m[flat_tid] = kNegInf;
    tg_l[flat_tid] = 0.0f;
    tg_rs[flat_tid] = 1.0f;
    tg_vb[flat_tid] = 0.0f;
    tg_vb[R_BLK + flat_tid] = 0.0f;
    const ulong qs_base0 =
        (ulong(kvh) * 2ul + 0ul) * ulong(r_stride) + ulong(row_base);
    const ulong qs_base1 =
        (ulong(kvh) * 2ul + 1ul) * ulong(r_stride) + ulong(row_base);
    tg_q_sum[flat_tid] = q_sum[qs_base0 + flat_tid];
    tg_q_sum[R_BLK + flat_tid] = q_sum[qs_base1 + flat_tid];
  }
  for (uint k = 0u; k < 44u; ++k) {
    tg_mem.acc_hi[sg][lane][k] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint page_bytes_u32 =
      uint(page_byte_stride(page_tokens, key_value_heads, kHeadDim));
  const uint head_code_bytes_u32 = page_tokens * 128u;
  const uint all_codes_bytes_u32 = key_value_heads * head_code_bytes_u32;
  const float scale2 = 0.0625f * kLog2e; // rsqrt(256.0f) * log2(e)

  constexpr auto desc_qk = matmul2d_descriptor(
      16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_qk, execution_simdgroup> op_qk;

  constexpr auto desc_pv = matmul2d_descriptor(
      16, 32, 64, false, false, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_pv, execution_simdgroup> op_pv;

  device const half *q_half_g =
      q_half +
      ((ulong(kvh) * 2ul + ulong(sg)) * ulong(r_stride) + ulong(row_base)) *
          128ul;
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tq(
      (device half *)q_half_g, dextents<int32_t, 2>(128, 16));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tp(
      tg_p + sg * (16u * 64u), dextents<int32_t, 2>(64, 16));

  // Keep only c_acc0 (16 floats) + c3_tail (4 floats) in regs; 44 floats live in acc_hi!
  tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tv_init(
      (device uchar *)cache_value, dextents<int32_t, 2>(128, 64));
  auto tv_init_sl = tv_init.slice(0, 0);
  auto c_acc0 = op_pv.template get_destination_cooperative_tensor<
      decltype(tp), decltype(tv_init_sl), float>();
  AFFINE4_UNROLL
  for (uint i = 0u; i < c_acc0.get_capacity(); ++i) {
    c_acc0[i] = 0.0f;
  }
  float4 c3_tail(0.0f);

  const uint sub_row = flat_tid >> 2u;  // 0..15
  const uint sub_lane = flat_tid & 3u;  // 0..3
  const uint c0 = sub_lane * 16u;

  for (uint page = start_page; page < end_page; ++page) {
    const uint p_start = page * page_tokens;
    const uint phys_page = page_table[page];
    device const uchar *k_page_ptr =
        cache_key + ulong(phys_page) * ulong(page_bytes_u32);
    device const uchar *k_codes_g =
        k_page_ptr + ulong(kvh * head_code_bytes_u32) + ulong(sg) * (64ul * 64ul);
    device const KvAffine4VecMeta *k_meta =
        reinterpret_cast<device const KvAffine4VecMeta *>(
            k_page_ptr + ulong(all_codes_bytes_u32)) +
        ulong(kvh) * page_tokens;

    // Phase 1: HW uint4b_format 2 x (16x32x128) NAX Q@K^T into single tg_scores.
    {
      const threadgroup float *q_sum_g = tg_q_sum + sg * R_BLK;
      #pragma clang loop unroll(disable)
      for (uint kh = 0u; kh < 2u; ++kh) {
        const uint col_off = kh * 32u;
        tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tk(
            (device uchar *)(k_codes_g + ulong(col_off) * 64ul),
            dextents<int32_t, 2>(128, 32));
        auto c_qk = op_qk.template get_destination_cooperative_tensor<
            decltype(tq), decltype(tk), float>();
        op_qk.run(tq, tk, c_qk);
        if (sg == 0u) {
          AFFINE4_UNROLL
          for (uint i = 0u; i < c_qk.get_capacity(); ++i) {
            if (c_qk.is_valid_element(i)) {
              const auto coord = c_qk.get_multidimensional_index(i);
              const uint col = col_off + uint(coord[0]);
              const uint row = uint(coord[1]);
              if (row < R_BLK) {
                const float sk = float(k_meta[col].scale[0]);
                const float zk = float(k_meta[col].zero[0]);
                tg_scores[row * 64u + col] =
                    fma(sk, c_qk[i], zk * q_sum_g[row]);
              }
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 1u) {
          AFFINE4_UNROLL
          for (uint i = 0u; i < c_qk.get_capacity(); ++i) {
            if (c_qk.is_valid_element(i)) {
              const auto coord = c_qk.get_multidimensional_index(i);
              const uint col = col_off + uint(coord[0]);
              const uint row = uint(coord[1]);
              if (row < R_BLK) {
                const float sk = float(k_meta[col].scale[1]);
                const float zk = float(k_meta[col].zero[1]);
                tg_scores[row * 64u + col] +=
                    fma(sk, c_qk[i], zk * q_sum_g[row]);
              }
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    device const uchar *v_page_ptr =
        cache_value + ulong(phys_page) * ulong(page_bytes_u32);
    device const uchar *v_codes_g =
        v_page_ptr + ulong(kvh * head_code_bytes_u32) + ulong(sg) * (64ul * 64ul);
    device const KvAffine4VecMeta *v_meta =
        reinterpret_cast<device const KvAffine4VecMeta *>(
            v_page_ptr + ulong(all_codes_bytes_u32)) +
        ulong(kvh) * page_tokens;

    // Phase 2: Parallel 4-lanes-per-row log2 online softmax + V scale/bias prep.
    // Stage 16 halfs for g=0 and 16 halfs for g=1 in 8 compact half4 regs so
    // tg_p safely aliases tg_scores across a single barrier!
    half4 p0_loc0(0.0h), p0_loc1(0.0h), p0_loc2(0.0h), p0_loc3(0.0h);
    half4 p1_loc0(0.0h), p1_loc1(0.0h), p1_loc2(0.0h), p1_loc3(0.0h);
    if (sub_row < active_rows) {
      const uint row_ctx = HasCausalPos ? tg_row_ctx[sub_row] : max_ctx;
      const uint row_valid =
          (row_ctx > p_start) ? min(64u, row_ctx - p_start) : 0u;
      if (row_valid == 0u) {
        if (sub_lane == 0u) {
          tg_rs[sub_row] = 1.0f;
          tg_vb[sub_row] = 0.0f;
          tg_vb[R_BLK + sub_row] = 0.0f;
        }
      } else {
        const threadgroup float4 *sc_row =
            reinterpret_cast<const threadgroup float4 *>(
                tg_scores + sub_row * 64u + c0);
        float lmax = kNegInf;
        #pragma clang loop unroll(disable)
        for (uint ch = 0u; ch < 4u; ++ch) {
          float4 sv = sc_row[ch] * scale2;
          if (row_valid < 64u) {
            const uint base_c = c0 + ch * 4u;
            const uint4 idx =
                uint4(base_c + 0u, base_c + 1u, base_c + 2u, base_c + 3u);
            sv = select(float4(kNegInf), sv, idx < row_valid);
          }
          lmax = max(lmax, max(max(sv.x, sv.y), max(sv.z, sv.w)));
        }
        lmax = max(lmax, simd_shuffle_xor(lmax, ushort(1)));
        lmax = max(lmax, simd_shuffle_xor(lmax, ushort(2)));

        const float prev_m = tg_m[sub_row];
        const float new_m = max(prev_m, lmax);
        const float rescale =
            (prev_m <= kNegInfHalf) ? 0.0f : fast::exp2(prev_m - new_m);

        float4 psum4(0.0f);
        float lvb0 = 0.0f;
        float lvb1 = 0.0f;
        #define A5_STAGE_P_CHUNK(CH, DST0, DST1)                               \
          do {                                                                 \
            const uint base_c = c0 + uint(CH) * 4u;                            \
            float4 pv = fast::exp2(sc_row[CH] * scale2 - new_m);               \
            if (row_valid < 64u) {                                             \
              const uint4 idx =                                                \
                  uint4(base_c + 0u, base_c + 1u, base_c + 2u, base_c + 3u);   \
              pv = select(float4(0.0f), pv, idx < row_valid);                  \
            }                                                                  \
            psum4 += pv;                                                       \
            const KvAffine4VecMeta m0 = v_meta[base_c + 0u];                   \
            const KvAffine4VecMeta m1 = v_meta[base_c + 1u];                   \
            const KvAffine4VecMeta m2 = v_meta[base_c + 2u];                   \
            const KvAffine4VecMeta m3 = v_meta[base_c + 3u];                   \
            const float4 sv0(float(m0.scale[0]), float(m1.scale[0]),           \
                             float(m2.scale[0]), float(m3.scale[0]));          \
            const float4 zv0(float(m0.zero[0]), float(m1.zero[0]),             \
                             float(m2.zero[0]), float(m3.zero[0]));            \
            const float4 sv1(float(m0.scale[1]), float(m1.scale[1]),           \
                             float(m2.scale[1]), float(m3.scale[1]));          \
            const float4 zv1(float(m0.zero[1]), float(m1.zero[1]),             \
                             float(m2.zero[1]), float(m3.zero[1]));            \
            (DST0) = half4(pv * sv0);                                          \
            (DST1) = half4(pv * sv1);                                          \
            lvb0 += dot(pv, zv0);                                              \
            lvb1 += dot(pv, zv1);                                              \
          } while (false)
        A5_STAGE_P_CHUNK(0u, p0_loc0, p1_loc0);
        A5_STAGE_P_CHUNK(1u, p0_loc1, p1_loc1);
        A5_STAGE_P_CHUNK(2u, p0_loc2, p1_loc2);
        A5_STAGE_P_CHUNK(3u, p0_loc3, p1_loc3);
        #undef A5_STAGE_P_CHUNK

        float lsum = (psum4.x + psum4.y) + (psum4.z + psum4.w);
        lsum += simd_shuffle_xor(lsum, ushort(1));
        lsum += simd_shuffle_xor(lsum, ushort(2));
        lvb0 += simd_shuffle_xor(lvb0, ushort(1));
        lvb0 += simd_shuffle_xor(lvb0, ushort(2));
        lvb1 += simd_shuffle_xor(lvb1, ushort(1));
        lvb1 += simd_shuffle_xor(lvb1, ushort(2));

        if (sub_lane == 0u) {
          tg_rs[sub_row] = rescale;
          tg_m[sub_row] = new_m;
          tg_l[sub_row] = fma(tg_l[sub_row], rescale, lsum);
          tg_vb[sub_row] = lvb0;
          tg_vb[R_BLK + sub_row] = lvb1;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Write staged half4 weights into aliased tg_p (including zeroing inactive rows!).
    {
      threadgroup half4 *p0_dst =
          reinterpret_cast<threadgroup half4 *>(tg_p + sub_row * 64u + c0);
      threadgroup half4 *p1_dst = reinterpret_cast<threadgroup half4 *>(
          tg_p + (16u * 64u) + sub_row * 64u + c0);
      p0_dst[0] = p0_loc0;
      p0_dst[1] = p0_loc1;
      p0_dst[2] = p0_loc2;
      p0_dst[3] = p0_loc3;
      p1_dst[0] = p1_loc0;
      p1_dst[1] = p1_loc1;
      p1_dst[2] = p1_loc2;
      p1_dst[3] = p1_loc3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: 4 x HW uint4b_format 16x32x64 NAX P@V (c_acc0/1 in regs, c_acc2/3 stashed!).
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tv(
        (device uchar *)v_codes_g, dextents<int32_t, 2>(128, 64));
    #define A5_PV_QUARTER(CACC, COL_OFF)                                       \
      do {                                                                     \
        AFFINE4_UNROLL                                                         \
        for (uint i = 0u; i < (CACC).get_capacity(); ++i) {                    \
          if ((CACC).is_valid_element(i)) {                                    \
            const auto coord = (CACC).get_multidimensional_index(i);           \
            const uint row = uint(coord[1]);                                   \
            if (row < R_BLK) {                                                 \
              (CACC)[i] =                                                      \
                  fma((CACC)[i], tg_rs[row], tg_vb[sg * R_BLK + row]);         \
            }                                                                  \
          }                                                                    \
        }                                                                      \
        auto tv_sl = tv.slice(int(COL_OFF), 0);                                \
        op_pv.run(tp, tv_sl, (CACC));                                          \
      } while (false)
    A5_PV_QUARTER(c_acc0, 0);
    {
      auto c_tmp = op_pv.template get_destination_cooperative_tensor<
          decltype(tp), decltype(tv_init_sl), float>();
      AFFINE4_UNROLL
      for (uint i = 0u; i < c_tmp.get_capacity(); ++i) {
        c_tmp[i] = tg_mem.acc_hi[sg][lane][i];
      }
      A5_PV_QUARTER(c_tmp, 32);
      AFFINE4_UNROLL
      for (uint i = 0u; i < c_tmp.get_capacity(); ++i) {
        tg_mem.acc_hi[sg][lane][i] = c_tmp[i];
      }
    }
    {
      auto c_tmp = op_pv.template get_destination_cooperative_tensor<
          decltype(tp), decltype(tv_init_sl), float>();
      AFFINE4_UNROLL
      for (uint i = 0u; i < c_tmp.get_capacity(); ++i) {
        c_tmp[i] = tg_mem.acc_hi[sg][lane][16u + i];
      }
      A5_PV_QUARTER(c_tmp, 64);
      AFFINE4_UNROLL
      for (uint i = 0u; i < c_tmp.get_capacity(); ++i) {
        tg_mem.acc_hi[sg][lane][16u + i] = c_tmp[i];
      }
    }
    {
      auto c_tmp = op_pv.template get_destination_cooperative_tensor<
          decltype(tp), decltype(tv_init_sl), float>();
      AFFINE4_UNROLL
      for (uint i = 0u; i < 12u; ++i) {
        c_tmp[i] = tg_mem.acc_hi[sg][lane][32u + i];
      }
      c_tmp[12] = c3_tail.x;
      c_tmp[13] = c3_tail.y;
      c_tmp[14] = c3_tail.z;
      c_tmp[15] = c3_tail.w;
      A5_PV_QUARTER(c_tmp, 96);
      AFFINE4_UNROLL
      for (uint i = 0u; i < 12u; ++i) {
        tg_mem.acc_hi[sg][lane][32u + i] = c_tmp[i];
      }
      c3_tail = float4(c_tmp[12], c_tmp[13], c_tmp[14], c_tmp[15]);
    }
    #undef A5_PV_QUARTER
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (flat_tid < active_rows) {
    const uint r_global = row_base + flat_tid;
    const uint tok = slot_row_off + (r_global / repeat);
    const uint qh = kvh * repeat + (r_global % repeat);
    const ulong record =
        (ulong(tok) * query_heads + qh) * split_count + split;
    const float l_val = tg_l[flat_tid];
    partial_max[record] = tg_m[flat_tid];
    partial_sum[record] = l_val;
    tg_rs[flat_tid] = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Store normalized half partials [tok, qh, split, 256].
  #define A5_STORE_QUARTER(CACC, COL_OFF)                                      \
    do {                                                                       \
      AFFINE4_UNROLL                                                           \
      for (uint i = 0u; i < (CACC).get_capacity(); ++i) {                      \
        if ((CACC).is_valid_element(i)) {                                      \
          const auto coord = (CACC).get_multidimensional_index(i);             \
          const uint col = sg * 128u + uint(COL_OFF) + uint(coord[0]);         \
          const uint row = uint(coord[1]);                                     \
          if (row < active_rows) {                                             \
            const uint r_global = row_base + row;                              \
            const uint tok = slot_row_off + (r_global / repeat);               \
            const uint qh = kvh * repeat + (r_global % repeat);                \
            const ulong record =                                               \
                (ulong(tok) * query_heads + qh) * split_count + split;         \
            partial_output_half[record * kHeadDim + col] =                     \
                half((CACC)[i] * tg_rs[row]);                                  \
          }                                                                    \
        }                                                                      \
      }                                                                        \
    } while (false)
  A5_STORE_QUARTER(c_acc0, 0u);
  {
    auto c_tmp = op_pv.template get_destination_cooperative_tensor<
        decltype(tp), decltype(tv_init_sl), float>();
    AFFINE4_UNROLL
    for (uint i = 0u; i < c_tmp.get_capacity(); ++i) {
      c_tmp[i] = tg_mem.acc_hi[sg][lane][i];
    }
    A5_STORE_QUARTER(c_tmp, 32u);
  }
  {
    auto c_tmp = op_pv.template get_destination_cooperative_tensor<
        decltype(tp), decltype(tv_init_sl), float>();
    AFFINE4_UNROLL
    for (uint i = 0u; i < c_tmp.get_capacity(); ++i) {
      c_tmp[i] = tg_mem.acc_hi[sg][lane][16u + i];
    }
    A5_STORE_QUARTER(c_tmp, 64u);
  }
  {
    auto c_tmp = op_pv.template get_destination_cooperative_tensor<
        decltype(tp), decltype(tv_init_sl), float>();
    AFFINE4_UNROLL
    for (uint i = 0u; i < 12u; ++i) {
      c_tmp[i] = tg_mem.acc_hi[sg][lane][32u + i];
    }
    c_tmp[12] = c3_tail.x;
    c_tmp[13] = c3_tail.y;
    c_tmp[14] = c3_tail.z;
    c_tmp[15] = c3_tail.w;
    A5_STORE_QUARTER(c_tmp, 96u);
  }
  #undef A5_STORE_QUARTER
}

template <uint R_BLK, bool HasCausalPos>
AFFINE4_ALWAYS_INLINE
inline void a5_nax_2sg_impl(
    device const half *q_half,
    device const float *q_sum,
    device const uchar *cache_key,
    device const uchar *cache_value,
    device float *partial_max,
    device float *partial_sum,
    device half *partial_output_half,
    device const uint *page_table,
    device const uint *positions,
    constant PagedSplitAttentionParams &p,
    threadgroup A5Nax2SgTgStorage<R_BLK> &tg_mem,
    uint lane,
    uint sg,
    uint3 tg,
    uint3 tgs_per_grid) {
  a5_nax_2sg_core<R_BLK, HasCausalPos>(
      q_half, q_sum, cache_key, cache_value, partial_max, partial_sum,
      partial_output_half, page_table, positions, p.query_heads,
      p.key_value_heads, p.tokens, p.page_tokens, p.split_count, p.split_tokens,
      tgs_per_grid.z * 16u, tg.x, tg.y, tg.z, 0u, tg_mem, lane, sg);
}

template <uint R_BLK, bool HasCausalPos>
AFFINE4_ALWAYS_INLINE
inline void a5_nax_2sg_batched_impl(
    device const half *q_half,
    device const float *q_sum,
    device const uchar *cache_key,
    device const uchar *cache_value,
    device float *partial_max,
    device float *partial_sum,
    device half *partial_output_half,
    device const uint *positions,
    device const uint *pt0, device const uint *pt1,
    device const uint *pt2, device const uint *pt3,
    device const uint *pt4, device const uint *pt5,
    device const uint *pt6, device const uint *pt7,
    constant BatchedPagedAttentionParams &p,
    threadgroup A5Nax2SgTgStorage<R_BLK> &tg_mem,
    uint lane,
    uint sg,
    uint3 tg) {
  const uint slot = tg.z;
  if (slot >= p.batch_size || p.key_value_heads == 0u) {
    return;
  }
  const uint slot_tokens = p.widths[slot];
  if (slot_tokens == 0u) {
    return;
  }
  const uint row_off = p.row_offsets[slot];
  const uint split = tg.x;
  const uint kvh = tg.y % p.key_value_heads;
  const uint rblk = tg.y / p.key_value_heads;
  if (rblk >= p.n_rblks) {
    return;
  }
  device const uint *slot_pt =
      select_pt8(slot, pt0, pt1, pt2, pt3, pt4, pt5, pt6, pt7);
  const ulong slot_q_stride =
      ulong(p.key_value_heads) * 2ul * ulong(p.r_stride);
  a5_nax_2sg_core<R_BLK, HasCausalPos>(
      q_half + ulong(slot) * slot_q_stride * 128ul,
      q_sum + ulong(slot) * slot_q_stride,
      cache_key, cache_value,
      partial_max, partial_sum, partial_output_half,
      slot_pt, positions,
      p.query_heads, p.key_value_heads, slot_tokens, p.page_tokens,
      p.split_count, p.split_tokens, p.r_stride, split, kvh, rblk, row_off,
      tg_mem, lane, sg);
}

// ============================================================================
// [MODEL:Qwen3.8-27B] 8-SG (256-thread) Zero-SRAM-Bounce Exact MMA Split-KV
// - 0 B acc_hi TG SRAM (each SG holds 1 32-dim V-quarter 100% in registers!)
// - R_BLK=6 (T=1) & R_BLK=16 (T>=2) -> 4.2-4.5 KiB SRAM, 0 B spill!
// ============================================================================
// [MODEL:Qwen3.8-27B] Separate scores and p (total <= 8.7 KiB <= 10 KiB for R_BLK=16)
// so phase2_softmax writes p directly without 8 half4 regs or middle barrier.
template <uint R_BLK>
struct A5Nax8SgTgStorage {
  static constexpr constant uint kRBlkPad = ((R_BLK + 15u) / 16u) * 16u;
  float scores[R_BLK * 64u];     // R_BLK=6: 1,536 B; R_BLK=16: 4,096 B
  half  p[2u * kRBlkPad * 64u];  // 4,096 B
  float q_sum[2u * R_BLK];
  uint  row_ctx[R_BLK];
  uint  row_anc_mask[R_BLK];
  float m[R_BLK];
  float l[R_BLK];
  float rs[R_BLK];
  float vb[2u * R_BLK];
};
static_assert(sizeof(A5Nax8SgTgStorage<6u>) <= kApple10MaxPrefillTgSramBytes,
              "A5Nax8SgTgStorage<6> exceeds 16,384 B!");
static_assert(sizeof(A5Nax8SgTgStorage<16u>) <= kApple10MaxPrefillTgSramBytes,
              "A5Nax8SgTgStorage<16> exceeds 16,384 B!");

template <uint R_BLK, bool HasCausalPos, bool IsTree = false>
AFFINE4_ALWAYS_INLINE
inline void a5_nax_8sg_phase2_softmax(
    device const KvAffine4VecMeta *v_meta,
    threadgroup A5Nax8SgTgStorage<R_BLK> &tg_mem,
    uint flat_tid,
    uint active_rows,
    uint max_ctx,
    uint p_start,
    float scale2,
    uint base_kv_pos = 0u) {
  constexpr uint kRBlkPad = A5Nax8SgTgStorage<R_BLK>::kRBlkPad;
  const uint sub_row = flat_tid >> 2u;  // 0..63
  const uint sub_lane = flat_tid & 3u;  // 0..3
  const uint c0 = sub_lane * 16u;

  if (sub_row < active_rows) {
    threadgroup half4 *p0_dst =
        reinterpret_cast<threadgroup half4 *>(tg_mem.p + sub_row * 64u + c0);
    threadgroup half4 *p1_dst = reinterpret_cast<threadgroup half4 *>(
        tg_mem.p + (kRBlkPad * 64u) + sub_row * 64u + c0);
    const uint row_ctx = HasCausalPos ? tg_mem.row_ctx[sub_row] : max_ctx;
    const bool tree_active = IsTree && (p_start + 64u > base_kv_pos);
    const uint anc_mask = tree_active ? tg_mem.row_anc_mask[sub_row] : 0u;
    const uint row_valid =
        (row_ctx > p_start) ? min(64u, row_ctx - p_start) : 0u;
    if (row_valid == 0u) {
      if (sub_lane == 0u) {
        tg_mem.rs[sub_row] = 1.0f;
        tg_mem.vb[sub_row] = 0.0f;
        tg_mem.vb[R_BLK + sub_row] = 0.0f;
      }
      #pragma clang loop unroll(full)
      for (uint ch = 0u; ch < 4u; ++ch) {
        p0_dst[ch] = half4(0.0h);
        p1_dst[ch] = half4(0.0h);
      }
    } else {
      const threadgroup float4 *sc_row =
          reinterpret_cast<const threadgroup float4 *>(
              tg_mem.scores + sub_row * 64u + c0);
      float lmax = kNegInf;
      if (!tree_active) {
        if (row_valid == 64u) {
          #pragma clang loop unroll(disable)
          for (uint ch = 0u; ch < 4u; ++ch) {
            const float4 sv = sc_row[ch] * scale2;
            lmax = max(lmax, max(max(sv.x, sv.y), max(sv.z, sv.w)));
          }
        } else {
          #pragma clang loop unroll(disable)
          for (uint ch = 0u; ch < 4u; ++ch) {
            const uint base_c = c0 + ch * 4u;
            const uint4 idx =
                uint4(base_c + 0u, base_c + 1u, base_c + 2u, base_c + 3u);
            const float4 sv =
                select(float4(kNegInf), sc_row[ch] * scale2, idx < row_valid);
            lmax = max(lmax, max(max(sv.x, sv.y), max(sv.z, sv.w)));
          }
        }
      } else {
        #pragma clang loop unroll(disable)
        for (uint ch = 0u; ch < 4u; ++ch) {
          const uint base_c = c0 + ch * 4u;
          const uint4 col = uint4(p_start) + base_c + uint4(0u, 1u, 2u, 3u);
          const uint4 rel = col - uint4(base_kv_pos);
          const bool4 vis =
              (col < uint4(base_kv_pos)) |
              ((col < uint4(row_ctx)) &
               (((uint4(anc_mask) >> min(rel, uint4(31u))) & uint4(1u)) !=
                uint4(0u)));
          const float4 sv = select(float4(kNegInf), sc_row[ch] * scale2, vis);
          lmax = max(lmax, max(max(sv.x, sv.y), max(sv.z, sv.w)));
        }
      }
      lmax = max(lmax, simd_shuffle_xor(lmax, ushort(1)));
      lmax = max(lmax, simd_shuffle_xor(lmax, ushort(2)));

      if (lmax <= kNegInfHalf) {
        if (sub_lane == 0u) {
          tg_mem.rs[sub_row] = 1.0f;
          tg_mem.vb[sub_row] = 0.0f;
          tg_mem.vb[R_BLK + sub_row] = 0.0f;
        }
        #pragma clang loop unroll(full)
        for (uint ch = 0u; ch < 4u; ++ch) {
          p0_dst[ch] = half4(0.0h);
          p1_dst[ch] = half4(0.0h);
        }
      } else {
        const float prev_m = tg_mem.m[sub_row];
        const float new_m = max(prev_m, lmax);
        const float rescale =
            (prev_m <= kNegInfHalf) ? 0.0f : fast::exp2(prev_m - new_m);

        float4 psum4(0.0f);
        float lvb0 = 0.0f;
        float lvb1 = 0.0f;
        if (!tree_active) {
          if (row_valid == 64u) {
            #pragma clang loop unroll(full)
            for (uint ch = 0u; ch < 4u; ++ch) {
              const uint base_c = c0 + ch * 4u;
              const float4 pv = fast::exp2(sc_row[ch] * scale2 - new_m);
              psum4 += pv;
              const KvAffine4VecMeta m0 = v_meta[base_c + 0u];
              const KvAffine4VecMeta m1 = v_meta[base_c + 1u];
              const KvAffine4VecMeta m2 = v_meta[base_c + 2u];
              const KvAffine4VecMeta m3 = v_meta[base_c + 3u];
              const float4 sv0(float(m0.scale[0]), float(m1.scale[0]),
                               float(m2.scale[0]), float(m3.scale[0]));
              const float4 zv0(float(m0.zero[0]), float(m1.zero[0]),
                               float(m2.zero[0]), float(m3.zero[0]));
              const float4 sv1(float(m0.scale[1]), float(m1.scale[1]),
                               float(m2.scale[1]), float(m3.scale[1]));
              const float4 zv1(float(m0.zero[1]), float(m1.zero[1]),
                               float(m2.zero[1]), float(m3.zero[1]));
              p0_dst[ch] = half4(pv * sv0);
              p1_dst[ch] = half4(pv * sv1);
              lvb0 += dot(pv, zv0);
              lvb1 += dot(pv, zv1);
            }
          } else {
            #pragma clang loop unroll(full)
            for (uint ch = 0u; ch < 4u; ++ch) {
              const uint base_c = c0 + ch * 4u;
              const uint4 idx =
                  uint4(base_c + 0u, base_c + 1u, base_c + 2u, base_c + 3u);
              const float4 pv = select(float4(0.0f),
                                       fast::exp2(sc_row[ch] * scale2 - new_m),
                                       idx < row_valid);
              psum4 += pv;
              const KvAffine4VecMeta m0 = v_meta[base_c + 0u];
              const KvAffine4VecMeta m1 = v_meta[base_c + 1u];
              const KvAffine4VecMeta m2 = v_meta[base_c + 2u];
              const KvAffine4VecMeta m3 = v_meta[base_c + 3u];
              const float4 sv0(float(m0.scale[0]), float(m1.scale[0]),
                               float(m2.scale[0]), float(m3.scale[0]));
              const float4 zv0(float(m0.zero[0]), float(m1.zero[0]),
                               float(m2.zero[0]), float(m3.zero[0]));
              const float4 sv1(float(m0.scale[1]), float(m1.scale[1]),
                               float(m2.scale[1]), float(m3.scale[1]));
              const float4 zv1(float(m0.zero[1]), float(m1.zero[1]),
                               float(m2.zero[1]), float(m3.zero[1]));
              p0_dst[ch] = half4(pv * sv0);
              p1_dst[ch] = half4(pv * sv1);
              lvb0 += dot(pv, zv0);
              lvb1 += dot(pv, zv1);
            }
          }
        } else {
          #pragma clang loop unroll(full)
          for (uint ch = 0u; ch < 4u; ++ch) {
            const uint base_c = c0 + ch * 4u;
            const uint4 col = uint4(p_start) + base_c + uint4(0u, 1u, 2u, 3u);
            const uint4 rel = col - uint4(base_kv_pos);
            const bool4 vis =
                (col < uint4(base_kv_pos)) |
                ((col < uint4(row_ctx)) &
                 (((uint4(anc_mask) >> min(rel, uint4(31u))) & uint4(1u)) !=
                  uint4(0u)));
            const float4 pv = select(
                float4(0.0f), fast::exp2(sc_row[ch] * scale2 - new_m), vis);
            psum4 += pv;
            const KvAffine4VecMeta m0 = v_meta[base_c + 0u];
            const KvAffine4VecMeta m1 = v_meta[base_c + 1u];
            const KvAffine4VecMeta m2 = v_meta[base_c + 2u];
            const KvAffine4VecMeta m3 = v_meta[base_c + 3u];
            const float4 sv0(float(m0.scale[0]), float(m1.scale[0]),
                             float(m2.scale[0]), float(m3.scale[0]));
            const float4 zv0(float(m0.zero[0]), float(m1.zero[0]),
                             float(m2.zero[0]), float(m3.zero[0]));
            const float4 sv1(float(m0.scale[1]), float(m1.scale[1]),
                             float(m2.scale[1]), float(m3.scale[1]));
            const float4 zv1(float(m0.zero[1]), float(m1.zero[1]),
                             float(m2.zero[1]), float(m3.zero[1]));
            p0_dst[ch] = half4(pv * sv0);
            p1_dst[ch] = half4(pv * sv1);
            lvb0 += dot(pv, zv0);
            lvb1 += dot(pv, zv1);
          }
        }

        float lsum = (psum4.x + psum4.y) + (psum4.z + psum4.w);
        lsum += simd_shuffle_xor(lsum, ushort(1));
        lsum += simd_shuffle_xor(lsum, ushort(2));
        lvb0 += simd_shuffle_xor(lvb0, ushort(1));
        lvb0 += simd_shuffle_xor(lvb0, ushort(2));
        lvb1 += simd_shuffle_xor(lvb1, ushort(1));
        lvb1 += simd_shuffle_xor(lvb1, ushort(2));

        if (sub_lane == 0u) {
          tg_mem.rs[sub_row] = rescale;
          tg_mem.m[sub_row] = new_m;
          tg_mem.l[sub_row] = fma(tg_mem.l[sub_row], rescale, lsum);
          tg_mem.vb[sub_row] = lvb0;
          tg_mem.vb[R_BLK + sub_row] = lvb1;
        }
      }
    }
  } else if (sub_row < kRBlkPad) {
    threadgroup half4 *p0_dst =
        reinterpret_cast<threadgroup half4 *>(tg_mem.p + sub_row * 64u + c0);
    threadgroup half4 *p1_dst = reinterpret_cast<threadgroup half4 *>(
        tg_mem.p + (kRBlkPad * 64u) + sub_row * 64u + c0);
    #pragma clang loop unroll(full)
    for (uint ch = 0u; ch < 4u; ++ch) {
      p0_dst[ch] = half4(0.0h);
      p1_dst[ch] = half4(0.0h);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint R_BLK, bool HasCausalPos, bool IsTree = false>
AFFINE4_ALWAYS_INLINE
inline void a5_nax_8sg_core(
    device const half *q_half,
    device const float *q_sum,
    device const uchar *cache_key,
    device const uchar *cache_value,
    device float *partial_max,
    device float *partial_sum,
    device half *partial_output_half,
    device const uint *page_table,
    device const uint *positions,
    uint query_heads,
    uint key_value_heads,
    uint tokens,
    uint page_tokens,
    uint split_count,
    uint split_tokens,
    uint r_stride,
    uint split,
    uint kvh,
    uint rblk,
    uint slot_row_off,
    threadgroup A5Nax8SgTgStorage<R_BLK> &tg_mem,
    uint lane,
    uint sg,
    device const SpecTreeRow *tree_rows = nullptr) {
  constexpr uint kHeadDim = 256u;
  constexpr uint kRBlkPad = A5Nax8SgTgStorage<R_BLK>::kRBlkPad;
  const uint repeat = query_heads / key_value_heads;
  if (split >= split_count || kvh >= key_value_heads || repeat == 0u ||
      repeat > 16u) {
    return;
  }

  const uint total_active_rows = tokens * repeat;
  const uint row_base = rblk * 16u;
  if (row_base >= total_active_rows) {
    return;
  }
  const uint active_rows = min(R_BLK, total_active_rows - row_base);
  const uint flat_tid = sg * 32u + lane;

  const uint base_kv_pos = IsTree ? positions[slot_row_off] : 0u;
  uint max_ctx = 0u;
  if constexpr (HasCausalPos) {
    if (flat_tid < R_BLK) {
      if (flat_tid < active_rows) {
        const uint tok = (row_base + flat_tid) / repeat;
        tg_mem.row_ctx[flat_tid] = positions[slot_row_off + tok] + 1u;
        if constexpr (IsTree) {
          tg_mem.row_anc_mask[flat_tid] = tree_rows[tok].anc_mask;
        }
      } else {
        tg_mem.row_ctx[flat_tid] = 0u;
        if constexpr (IsTree) {
          tg_mem.row_anc_mask[flat_tid] = 0u;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    AFFINE4_UNROLL
    for (uint r = 0u; r < R_BLK; ++r) {
      max_ctx = max(max_ctx, tg_mem.row_ctx[r]);
    }
  } else {
    max_ctx = positions[slot_row_off] + 1u;
  }

  const uint pages_per_split = split_tokens / page_tokens;
  const uint total_pages = (max_ctx + page_tokens - 1u) / page_tokens;
  const uint start_page = split * pages_per_split;
  const uint end_page = min(total_pages, start_page + pages_per_split);

  if (start_page >= end_page || max_ctx == 0u) {
    if (flat_tid < active_rows) {
      const uint r_global = row_base + flat_tid;
      const uint tok = slot_row_off + (r_global / repeat);
      const uint qh = kvh * repeat + (r_global % repeat);
      const ulong record =
          (ulong(tok) * query_heads + qh) * split_count + split;
      partial_max[record] = kNegInf;
      partial_sum[record] = 0.0f;
    }
    return;
  }

  if (flat_tid < R_BLK) {
    tg_mem.m[flat_tid] = kNegInf;
    tg_mem.l[flat_tid] = 0.0f;
    tg_mem.rs[flat_tid] = 1.0f;
    tg_mem.vb[flat_tid] = 0.0f;
    tg_mem.vb[R_BLK + flat_tid] = 0.0f;
    const bool row_live = (flat_tid < active_rows);
    const ulong qs_base0 =
        (ulong(kvh) * 2ul + 0ul) * ulong(r_stride) + ulong(row_base);
    const ulong qs_base1 =
        (ulong(kvh) * 2ul + 1ul) * ulong(r_stride) + ulong(row_base);
    tg_mem.q_sum[flat_tid] = row_live ? q_sum[qs_base0 + flat_tid] : 0.0f;
    tg_mem.q_sum[R_BLK + flat_tid] = row_live ? q_sum[qs_base1 + flat_tid] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint page_bytes_u32 =
      uint(page_byte_stride(page_tokens, key_value_heads, kHeadDim));
  const uint head_code_bytes_u32 = page_tokens * 128u;
  const uint all_codes_bytes_u32 = key_value_heads * head_code_bytes_u32;
  const float scale2 = 0.0625f * kLog2e;

  constexpr auto desc_qk = matmul2d_descriptor(
      16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_qk, execution_simdgroup> op_qk;

  constexpr auto desc_pv = matmul2d_descriptor(
      16, 32, 64, false, false, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_pv, execution_simdgroup> op_pv;

  const uint v_g = sg >> 2u; // 0 or 1
  const uint v_q = sg & 3u;  // 0..3 (32 dims per SG)
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tp_init(
      tg_mem.p, dextents<int32_t, 2>(64, 16));
  tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tv_init(
      (device uchar *)cache_value, dextents<int32_t, 2>(128, 64));
  auto tv_init_sl = tv_init.slice(0, 0);

  auto c_acc0 = op_pv.template get_destination_cooperative_tensor<
      decltype(tp_init), decltype(tv_init_sl), float>();
  AFFINE4_UNROLL
  for (uint i = 0u; i < c_acc0.get_capacity(); ++i) {
    c_acc0[i] = 0.0f;
  }

  const uint qk_g = (sg < 4u) ? (sg >> 1u) : 0u;
  const uint qk_col_off = (sg < 4u) ? ((sg & 1u) * 32u) : 0u;
  device const half *q_half_g =
      q_half +
      ((ulong(kvh) * 2ul + ulong(qk_g)) * ulong(r_stride) + ulong(row_base)) *
          128ul;
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tq(
      (device half *)q_half_g, dextents<int32_t, 2>(128, 16));

  for (uint page = start_page; page < end_page; ++page) {
    const uint p_start = page * page_tokens;
    const uint phys_page = page_table[page];
    {
      device const uchar *k_page_ptr =
          cache_key + ulong(phys_page) * ulong(page_bytes_u32);
      device const uchar *k_codes_g =
          k_page_ptr + ulong(kvh * head_code_bytes_u32) +
          ulong(qk_g) * (64ul * 64ul);
      device const KvAffine4VecMeta *k_meta =
          reinterpret_cast<device const KvAffine4VecMeta *>(
              k_page_ptr + ulong(all_codes_bytes_u32)) +
          ulong(kvh) * page_tokens;

      tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tk(
          (device uchar *)(k_codes_g + ulong(qk_col_off) * 64ul),
          dextents<int32_t, 2>(128, 32));
      auto c_qk = op_qk.template get_destination_cooperative_tensor<
          decltype(tq), decltype(tk), float>();
      if (sg < 4u) {
        op_qk.run(tq, tk, c_qk);
      }
      if (sg < 2u) {
        AFFINE4_UNROLL
        for (uint i = 0u; i < c_qk.get_capacity(); ++i) {
          if (c_qk.is_valid_element(i)) {
            const auto coord = c_qk.get_multidimensional_index(i);
            const uint col = qk_col_off + uint(coord[0]);
            const uint row = uint(coord[1]);
            if (row < R_BLK) {
              const float sk = float(k_meta[col].scale[0]);
              const float zk = float(k_meta[col].zero[0]);
              tg_mem.scores[row * 64u + col] =
                  fma(sk, c_qk[i], zk * tg_mem.q_sum[row]);
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 2u || sg == 3u) {
        AFFINE4_UNROLL
        for (uint i = 0u; i < c_qk.get_capacity(); ++i) {
          if (c_qk.is_valid_element(i)) {
            const auto coord = c_qk.get_multidimensional_index(i);
            const uint col = qk_col_off + uint(coord[0]);
            const uint row = uint(coord[1]);
            if (row < R_BLK) {
              const float sk = float(k_meta[col].scale[1]);
              const float zk = float(k_meta[col].zero[1]);
              tg_mem.scores[row * 64u + col] +=
                  fma(sk, c_qk[i], zk * tg_mem.q_sum[R_BLK + row]);
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const uchar *v_page_ptr =
        cache_value + ulong(phys_page) * ulong(page_bytes_u32);
    device const KvAffine4VecMeta *v_meta =
        reinterpret_cast<device const KvAffine4VecMeta *>(
            v_page_ptr + ulong(all_codes_bytes_u32)) +
        ulong(kvh) * page_tokens;

    a5_nax_8sg_phase2_softmax<R_BLK, HasCausalPos, IsTree>(
        v_meta, tg_mem, flat_tid, active_rows, max_ctx, p_start, scale2,
        base_kv_pos);

    device const uchar *v_codes_g =
        v_page_ptr + ulong(kvh * head_code_bytes_u32) +
        ulong(v_g) * (64ul * 64ul);
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tv(
        (device uchar *)v_codes_g, dextents<int32_t, 2>(128, 64));
    auto tv_sl = tv.slice(int(v_q * 32u), 0);
    AFFINE4_UNROLL
    for (uint i = 0u; i < c_acc0.get_capacity(); ++i) {
      if (c_acc0.is_valid_element(i)) {
        const auto coord = c_acc0.get_multidimensional_index(i);
        const uint row = uint(coord[1]);
        if (row < R_BLK) {
          c_acc0[i] = fma(c_acc0[i], tg_mem.rs[row],
                          tg_mem.vb[v_g * R_BLK + row]);
        }
      }
    }
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tp_rb(
        tg_mem.p + v_g * (kRBlkPad * 64u), dextents<int32_t, 2>(64, 16));
    op_pv.run(tp_rb, tv_sl, c_acc0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (flat_tid < active_rows) {
    const uint r_global = row_base + flat_tid;
    const uint tok = slot_row_off + (r_global / repeat);
    const uint qh = kvh * repeat + (r_global % repeat);
    const ulong record =
        (ulong(tok) * query_heads + qh) * split_count + split;
    const float l_val = tg_mem.l[flat_tid];
    partial_max[record] = tg_mem.m[flat_tid];
    partial_sum[record] = l_val;
    tg_mem.rs[flat_tid] = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint col_base = v_g * 128u + v_q * 32u;
  AFFINE4_UNROLL
  for (uint i = 0u; i < c_acc0.get_capacity(); ++i) {
    if (c_acc0.is_valid_element(i)) {
      const auto coord = c_acc0.get_multidimensional_index(i);
      const uint col = col_base + uint(coord[0]);
      const uint row = uint(coord[1]);
      if (row < active_rows) {
        const uint r_global = row_base + row;
        const uint tok = slot_row_off + (r_global / repeat);
        const uint qh = kvh * repeat + (r_global % repeat);
        const ulong record =
            (ulong(tok) * query_heads + qh) * split_count + split;
        partial_output_half[record * kHeadDim + col] =
            half(c_acc0[i] * tg_mem.rs[row]);
      }
    }
  }
}

template <uint R_BLK, bool HasCausalPos, bool IsTree = false>
AFFINE4_ALWAYS_INLINE
inline void a5_nax_8sg_impl(
    device const half *q_half,
    device const float *q_sum,
    device const uchar *cache_key,
    device const uchar *cache_value,
    device float *partial_max,
    device float *partial_sum,
    device half *partial_output_half,
    device const uint *page_table,
    device const uint *positions,
    constant PagedSplitAttentionParams &p,
    threadgroup A5Nax8SgTgStorage<R_BLK> &tg_mem,
    uint lane,
    uint sg,
    uint3 tg,
    uint3 tgs_per_grid,
    device const SpecTreeRow *tree_rows = nullptr) {
  a5_nax_8sg_core<R_BLK, HasCausalPos, IsTree>(
      q_half, q_sum, cache_key, cache_value, partial_max, partial_sum,
      partial_output_half, page_table, positions, p.query_heads,
      p.key_value_heads, p.tokens, p.page_tokens, p.split_count, p.split_tokens,
      tgs_per_grid.z * 16u, tg.x, tg.y, tg.z, 0u, tg_mem, lane, sg,
      tree_rows);
}

// ============================================================================
// [MODEL:Qwen3.8-27B] Multi-Subtile 8-SG NAX Split-KV (R_TOT=32: 2x16 subtiles)
// Reuses 4 KiB scores + 4 KiB p SRAM across 2 subtiles so M=16 (96 rows/KVH)
// cuts n_rblks from 6 -> 3 and halves KV cache DRAM traffic vs r16!
// Total TG SRAM = 9,152 B (<= 10 KiB, 0 B spill).
// ============================================================================
template <uint R_TOT>
struct A5Nax8SgMultiTgStorage {
  float scores[16u * 64u];     // 4,096 B
  half  p[2u * 16u * 64u];     // 4,096 B
  float q_sum[2u * R_TOT];     //   256 B (R_TOT=32)
  uint  row_ctx[R_TOT];        //   128 B
  uint  row_anc_mask[R_TOT];   //   128 B
  float m[R_TOT];              //   128 B
  float l[R_TOT];              //   128 B
  float rs[16u];               //    64 B
  float vb[2u * 16u];          //   128 B
};
static_assert(sizeof(A5Nax8SgMultiTgStorage<32u>) <=
                  kApple10MaxPrefillTgSramBytes,
              "A5Nax8SgMultiTgStorage<32> exceeds 16,384 B!");

template <uint R_TOT, bool HasCausalPos, bool IsTree = false>
AFFINE4_ALWAYS_INLINE
inline void a5_nax_8sg_phase2_softmax_sub(
    device const KvAffine4VecMeta *v_meta,
    threadgroup A5Nax8SgMultiTgStorage<R_TOT> &tg_mem,
    uint sub_off,
    uint flat_tid,
    uint active_sub_rows,
    uint max_ctx,
    uint p_start,
    float scale2,
    uint base_kv_pos = 0u) {
  const uint sub_row = flat_tid >> 2u;  // 0..63
  const uint sub_lane = flat_tid & 3u;  // 0..3
  const uint c0 = sub_lane * 16u;

  if (sub_row < active_sub_rows) {
    const uint g_row = sub_off + sub_row;
    threadgroup half4 *p0_dst =
        reinterpret_cast<threadgroup half4 *>(tg_mem.p + sub_row * 64u + c0);
    threadgroup half4 *p1_dst = reinterpret_cast<threadgroup half4 *>(
        tg_mem.p + (16u * 64u) + sub_row * 64u + c0);
    const uint row_ctx = HasCausalPos ? tg_mem.row_ctx[g_row] : max_ctx;
    const bool tree_active = IsTree && (p_start + 64u > base_kv_pos);
    const uint anc_mask = tree_active ? tg_mem.row_anc_mask[g_row] : 0u;
    const uint row_valid =
        (row_ctx > p_start) ? min(64u, row_ctx - p_start) : 0u;
    if (row_valid == 0u) {
      if (sub_lane == 0u) {
        tg_mem.rs[sub_row] = 1.0f;
        tg_mem.vb[sub_row] = 0.0f;
        tg_mem.vb[16u + sub_row] = 0.0f;
      }
      #pragma clang loop unroll(full)
      for (uint ch = 0u; ch < 4u; ++ch) {
        p0_dst[ch] = half4(0.0h);
        p1_dst[ch] = half4(0.0h);
      }
    } else {
      const threadgroup float4 *sc_row =
          reinterpret_cast<const threadgroup float4 *>(
              tg_mem.scores + sub_row * 64u + c0);
      float lmax = kNegInf;
      #pragma clang loop unroll(disable)
      for (uint ch = 0u; ch < 4u; ++ch) {
        float4 sv = sc_row[ch] * scale2;
        if (tree_active) {
          const uint base_c = c0 + ch * 4u;
          const uint4 col = uint4(p_start) + base_c + uint4(0u, 1u, 2u, 3u);
          const uint4 rel = col - uint4(base_kv_pos);
          const bool4 vis =
              (col < uint4(base_kv_pos)) |
              ((col < uint4(row_ctx)) &
               (((uint4(anc_mask) >> min(rel, uint4(31u))) & uint4(1u)) !=
                uint4(0u)));
          sv = select(float4(kNegInf), sv, vis);
        } else if (row_valid < 64u) {
          const uint base_c = c0 + ch * 4u;
          const uint4 idx =
              uint4(base_c + 0u, base_c + 1u, base_c + 2u, base_c + 3u);
          sv = select(float4(kNegInf), sv, idx < row_valid);
        }
        lmax = max(lmax, max(max(sv.x, sv.y), max(sv.z, sv.w)));
      }
      lmax = max(lmax, simd_shuffle_xor(lmax, ushort(1)));
      lmax = max(lmax, simd_shuffle_xor(lmax, ushort(2)));

      if (lmax <= kNegInfHalf) {
        if (sub_lane == 0u) {
          tg_mem.rs[sub_row] = 1.0f;
          tg_mem.vb[sub_row] = 0.0f;
          tg_mem.vb[16u + sub_row] = 0.0f;
        }
        #pragma clang loop unroll(full)
        for (uint ch = 0u; ch < 4u; ++ch) {
          p0_dst[ch] = half4(0.0h);
          p1_dst[ch] = half4(0.0h);
        }
      } else {
        const float prev_m = tg_mem.m[g_row];
        const float new_m = max(prev_m, lmax);
        const float rescale =
            (prev_m <= kNegInfHalf) ? 0.0f : fast::exp2(prev_m - new_m);

        float4 psum4(0.0f);
        float lvb0 = 0.0f;
        float lvb1 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint ch = 0u; ch < 4u; ++ch) {
          const uint base_c = c0 + ch * 4u;
          float4 pv = fast::exp2(sc_row[ch] * scale2 - new_m);
          if (tree_active) {
            const uint4 col = uint4(p_start) + base_c + uint4(0u, 1u, 2u, 3u);
            const uint4 rel = col - uint4(base_kv_pos);
            const bool4 vis =
                (col < uint4(base_kv_pos)) |
                ((col < uint4(row_ctx)) &
                 (((uint4(anc_mask) >> min(rel, uint4(31u))) & uint4(1u)) !=
                  uint4(0u)));
            pv = select(float4(0.0f), pv, vis);
          } else if (row_valid < 64u) {
            const uint4 idx =
                uint4(base_c + 0u, base_c + 1u, base_c + 2u, base_c + 3u);
            pv = select(float4(0.0f), pv, idx < row_valid);
          }
          psum4 += pv;
          const KvAffine4VecMeta m0 = v_meta[base_c + 0u];
          const KvAffine4VecMeta m1 = v_meta[base_c + 1u];
          const KvAffine4VecMeta m2 = v_meta[base_c + 2u];
          const KvAffine4VecMeta m3 = v_meta[base_c + 3u];
          const float4 sv0(float(m0.scale[0]), float(m1.scale[0]),
                           float(m2.scale[0]), float(m3.scale[0]));
          const float4 zv0(float(m0.zero[0]), float(m1.zero[0]),
                           float(m2.zero[0]), float(m3.zero[0]));
          const float4 sv1(float(m0.scale[1]), float(m1.scale[1]),
                           float(m2.scale[1]), float(m3.scale[1]));
          const float4 zv1(float(m0.zero[1]), float(m1.zero[1]),
                           float(m2.zero[1]), float(m3.zero[1]));
          p0_dst[ch] = half4(pv * sv0);
          p1_dst[ch] = half4(pv * sv1);
          lvb0 += dot(pv, zv0);
          lvb1 += dot(pv, zv1);
        }

        float lsum = (psum4.x + psum4.y) + (psum4.z + psum4.w);
        lsum += simd_shuffle_xor(lsum, ushort(1));
        lsum += simd_shuffle_xor(lsum, ushort(2));
        lvb0 += simd_shuffle_xor(lvb0, ushort(1));
        lvb0 += simd_shuffle_xor(lvb0, ushort(2));
        lvb1 += simd_shuffle_xor(lvb1, ushort(1));
        lvb1 += simd_shuffle_xor(lvb1, ushort(2));

        if (sub_lane == 0u) {
          tg_mem.rs[sub_row] = rescale;
          tg_mem.m[g_row] = new_m;
          tg_mem.l[g_row] = fma(tg_mem.l[g_row], rescale, lsum);
          tg_mem.vb[sub_row] = lvb0;
          tg_mem.vb[16u + sub_row] = lvb1;
        }
      }
    }
  } else if (sub_row < 16u) {
    threadgroup half4 *p0_dst =
        reinterpret_cast<threadgroup half4 *>(tg_mem.p + sub_row * 64u + c0);
    threadgroup half4 *p1_dst = reinterpret_cast<threadgroup half4 *>(
        tg_mem.p + (16u * 64u) + sub_row * 64u + c0);
    #pragma clang loop unroll(full)
    for (uint ch = 0u; ch < 4u; ++ch) {
      p0_dst[ch] = half4(0.0h);
      p1_dst[ch] = half4(0.0h);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint R_TOT, bool HasCausalPos, bool IsTree, typename OpQk, typename OpPv,
          typename CAcc>
AFFINE4_ALWAYS_INLINE
inline void a5_nax_8sg_multi_step_sub(
    uint sub_off, uint act_sub, uint max_ctx, uint p_start, float scale2,
    uint base_kv_pos, uint qk_col_off, uint v_g, uint v_q, uint flat_tid, uint sg,
    device const half *q_half_g0,
    device const uchar *k_codes_g,
    device const KvAffine4VecMeta *k_meta,
    device const uchar *v_codes_g,
    device const KvAffine4VecMeta *v_meta,
    threadgroup A5Nax8SgMultiTgStorage<R_TOT> &tg_mem,
    thread OpQk &op_qk, thread OpPv &op_pv, thread CAcc &c_acc) {
  {
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tq_sub(
        (device half *)(q_half_g0 + ulong(sub_off) * 128ul),
        dextents<int32_t, 2>(128, 16));
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tk(
        (device uchar *)(k_codes_g + ulong(qk_col_off) * 64ul),
        dextents<int32_t, 2>(128, 32));
    auto c_qk = op_qk.template get_destination_cooperative_tensor<
        decltype(tq_sub), decltype(tk), float>();
    if (sg < 4u) {
      op_qk.run(tq_sub, tk, c_qk);
    }
    if (sg < 2u) {
      AFFINE4_UNROLL
      for (uint i = 0u; i < c_qk.get_capacity(); ++i) {
        if (c_qk.is_valid_element(i)) {
          const auto coord = c_qk.get_multidimensional_index(i);
          const uint col = qk_col_off + uint(coord[0]);
          const uint row = uint(coord[1]);
          if (row < 16u) {
            const float sk = float(k_meta[col].scale[0]);
            const float zk = float(k_meta[col].zero[0]);
            tg_mem.scores[row * 64u + col] =
                fma(sk, c_qk[i], zk * tg_mem.q_sum[sub_off + row]);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 2u || sg == 3u) {
      AFFINE4_UNROLL
      for (uint i = 0u; i < c_qk.get_capacity(); ++i) {
        if (c_qk.is_valid_element(i)) {
          const auto coord = c_qk.get_multidimensional_index(i);
          const uint col = qk_col_off + uint(coord[0]);
          const uint row = uint(coord[1]);
          if (row < 16u) {
            const float sk = float(k_meta[col].scale[1]);
            const float zk = float(k_meta[col].zero[1]);
            tg_mem.scores[row * 64u + col] +=
                fma(sk, c_qk[i], zk * tg_mem.q_sum[R_TOT + sub_off + row]);
          }
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  a5_nax_8sg_phase2_softmax_sub<R_TOT, HasCausalPos, IsTree>(
      v_meta, tg_mem, sub_off, flat_tid, act_sub, max_ctx, p_start, scale2,
      base_kv_pos);

  AFFINE4_UNROLL
  for (uint i = 0u; i < c_acc.get_capacity(); ++i) {
    if (c_acc.is_valid_element(i)) {
      const auto coord = c_acc.get_multidimensional_index(i);
      const uint row = uint(coord[1]);
      if (row < 16u) {
        c_acc[i] = fma(c_acc[i], tg_mem.rs[row], tg_mem.vb[v_g * 16u + row]);
      }
    }
  }
  {
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tp_rb(
        tg_mem.p + v_g * (16u * 64u), dextents<int32_t, 2>(64, 16));
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tv(
        (device uchar *)v_codes_g, dextents<int32_t, 2>(128, 64));
    auto tv_sl = tv.slice(int(v_q * 32u), 0);
    op_pv.run(tp_rb, tv_sl, c_acc);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint R_TOT, typename CAcc>
AFFINE4_ALWAYS_INLINE
inline void a5_nax_8sg_multi_store_sub(
    uint sub_off, uint act_sub, uint row_base, uint repeat, uint col_base,
    uint kvh, uint split, uint query_heads, uint split_count,
    threadgroup A5Nax8SgMultiTgStorage<R_TOT> &tg_mem,
    device half *partial_output_half, thread CAcc &c_acc) {
  constexpr uint kHeadDim = 256u;
  AFFINE4_UNROLL
  for (uint i = 0u; i < c_acc.get_capacity(); ++i) {
    if (c_acc.is_valid_element(i)) {
      const auto coord = c_acc.get_multidimensional_index(i);
      const uint col = col_base + uint(coord[0]);
      const uint row = uint(coord[1]);
      if (row < act_sub) {
        const uint g_row = sub_off + row;
        const uint r_global = row_base + g_row;
        const uint tok = r_global / repeat;
        const uint qh = kvh * repeat + (r_global % repeat);
        const ulong record =
            (ulong(tok) * query_heads + qh) * split_count + split;
        partial_output_half[record * kHeadDim + col] =
            half(c_acc[i] * tg_mem.l[g_row]);
      }
    }
  }
}

template <uint NUM_SUB, bool HasCausalPos, bool IsTree = false>
AFFINE4_ALWAYS_INLINE
inline void a5_nax_8sg_multi_core(
    device const half *q_half,
    device const float *q_sum,
    device const uchar *cache_key,
    device const uchar *cache_value,
    device float *partial_max,
    device float *partial_sum,
    device half *partial_output_half,
    device const uint *page_table,
    device const uint *positions,
    constant PagedSplitAttentionParams &p,
    threadgroup A5Nax8SgMultiTgStorage<NUM_SUB * 16u> &tg_mem,
    uint lane,
    uint sg,
    uint3 tg,
    device const SpecTreeRow *tree_rows = nullptr) {
  static_assert(NUM_SUB == 2u || NUM_SUB == 3u, "NUM_SUB must be 2 or 3");
  constexpr uint kHeadDim = 256u;
  constexpr uint kRBlkTot = NUM_SUB * 16u;
  const uint repeat = p.query_heads / p.key_value_heads;
  const uint split = tg.x;
  const uint kvh = tg.y;
  const uint rblk = tg.z;
  if (split >= p.split_count || kvh >= p.key_value_heads || repeat == 0u ||
      repeat > 16u) {
    return;
  }

  const uint total_active_rows = p.tokens * repeat;
  const uint r_stride = ((total_active_rows + 15u) / 16u) * 16u;
  const uint row_base = rblk * kRBlkTot;
  if (row_base >= total_active_rows) {
    return;
  }
  const uint active_rows = min(kRBlkTot, total_active_rows - row_base);
  const uint flat_tid = sg * 32u + lane;

  const uint base_kv_pos = IsTree ? positions[0] : 0u;
  uint max_ctx = 0u;
  if constexpr (HasCausalPos) {
    if (flat_tid < kRBlkTot) {
      if (flat_tid < active_rows) {
        const uint tok = (row_base + flat_tid) / repeat;
        tg_mem.row_ctx[flat_tid] = positions[tok] + 1u;
        if constexpr (IsTree) {
          tg_mem.row_anc_mask[flat_tid] = tree_rows[tok].anc_mask;
        }
      } else {
        tg_mem.row_ctx[flat_tid] = 0u;
        if constexpr (IsTree) {
          tg_mem.row_anc_mask[flat_tid] = 0u;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < active_rows; ++r) {
      max_ctx = max(max_ctx, tg_mem.row_ctx[r]);
    }
  } else {
    max_ctx = positions[0] + 1u;
  }

  const uint pages_per_split = p.split_tokens / p.page_tokens;
  const uint total_pages = (max_ctx + p.page_tokens - 1u) / p.page_tokens;
  const uint start_page = split * pages_per_split;
  const uint end_page = min(total_pages, start_page + pages_per_split);

  if (start_page >= end_page || max_ctx == 0u) {
    if (flat_tid < active_rows) {
      const uint r_global = row_base + flat_tid;
      const uint tok = r_global / repeat;
      const uint qh = kvh * repeat + (r_global % repeat);
      const ulong record =
          (ulong(tok) * p.query_heads + qh) * p.split_count + split;
      partial_max[record] = kNegInf;
      partial_sum[record] = 0.0f;
    }
    return;
  }

  if (flat_tid < kRBlkTot) {
    tg_mem.m[flat_tid] = kNegInf;
    tg_mem.l[flat_tid] = 0.0f;
    const bool row_live = (flat_tid < active_rows);
    const ulong qs_base0 =
        (ulong(kvh) * 2ul + 0ul) * ulong(r_stride) + ulong(row_base);
    const ulong qs_base1 =
        (ulong(kvh) * 2ul + 1ul) * ulong(r_stride) + ulong(row_base);
    tg_mem.q_sum[flat_tid] = row_live ? q_sum[qs_base0 + flat_tid] : 0.0f;
    tg_mem.q_sum[kRBlkTot + flat_tid] =
        row_live ? q_sum[qs_base1 + flat_tid] : 0.0f;
  }
  if (flat_tid < 16u) {
    tg_mem.rs[flat_tid] = 1.0f;
    tg_mem.vb[flat_tid] = 0.0f;
    tg_mem.vb[16u + flat_tid] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint page_bytes_u32 =
      uint(page_byte_stride(p.page_tokens, p.key_value_heads, kHeadDim));
  const uint head_code_bytes_u32 = p.page_tokens * 128u;
  const uint all_codes_bytes_u32 = p.key_value_heads * head_code_bytes_u32;
  const float scale2 = 0.0625f * kLog2e;

  constexpr auto desc_qk = matmul2d_descriptor(
      16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_qk, execution_simdgroup> op_qk;

  constexpr auto desc_pv = matmul2d_descriptor(
      16, 32, 64, false, false, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_pv, execution_simdgroup> op_pv;

  const uint v_g = sg >> 2u; // 0 or 1
  const uint v_q = sg & 3u;  // 0..3 (32 dims per SG)
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tp_init(
      tg_mem.p, dextents<int32_t, 2>(64, 16));
  tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tv_init(
      (device uchar *)cache_value, dextents<int32_t, 2>(128, 64));
  auto tv_init_sl = tv_init.slice(0, 0);

  auto c_acc0 = op_pv.template get_destination_cooperative_tensor<
      decltype(tp_init), decltype(tv_init_sl), float>();
  auto c_acc1 = op_pv.template get_destination_cooperative_tensor<
      decltype(tp_init), decltype(tv_init_sl), float>();
  AFFINE4_UNROLL
  for (uint i = 0u; i < c_acc0.get_capacity(); ++i) {
    c_acc0[i] = 0.0f;
    c_acc1[i] = 0.0f;
  }

  const uint qk_g = (sg < 4u) ? (sg >> 1u) : 0u;
  const uint qk_col_off = (sg < 4u) ? ((sg & 1u) * 32u) : 0u;
  device const half *q_half_g0 =
      q_half +
      ((ulong(kvh) * 2ul + ulong(qk_g)) * ulong(r_stride) + ulong(row_base)) *
          128ul;

  const bool has_sub1 = (active_rows > 16u);
  const uint act0 = min(16u, active_rows);
  const uint act1 = has_sub1 ? min(16u, active_rows - 16u) : 0u;

  for (uint page = start_page; page < end_page; ++page) {
    const uint p_start = page * p.page_tokens;
    const uint phys_page = page_table[page];
    device const uchar *k_page_ptr =
        cache_key + ulong(phys_page) * ulong(page_bytes_u32);
    device const uchar *k_codes_g =
        k_page_ptr + ulong(kvh * head_code_bytes_u32) +
        ulong(qk_g) * (64ul * 64ul);
    device const KvAffine4VecMeta *k_meta =
        reinterpret_cast<device const KvAffine4VecMeta *>(
            k_page_ptr + ulong(all_codes_bytes_u32)) +
        ulong(kvh) * p.page_tokens;

    device const uchar *v_page_ptr =
        cache_value + ulong(phys_page) * ulong(page_bytes_u32);
    device const KvAffine4VecMeta *v_meta =
        reinterpret_cast<device const KvAffine4VecMeta *>(
            v_page_ptr + ulong(all_codes_bytes_u32)) +
        ulong(kvh) * p.page_tokens;
    device const uchar *v_codes_g =
        v_page_ptr + ulong(kvh * head_code_bytes_u32) +
        ulong(v_g) * (64ul * 64ul);

    a5_nax_8sg_multi_step_sub<kRBlkTot, HasCausalPos, IsTree>(
        0u, act0, max_ctx, p_start, scale2, base_kv_pos, qk_col_off, v_g, v_q,
        flat_tid, sg, q_half_g0, k_codes_g, k_meta, v_codes_g, v_meta, tg_mem,
        op_qk, op_pv, c_acc0);
    if (has_sub1) {
      a5_nax_8sg_multi_step_sub<kRBlkTot, HasCausalPos, IsTree>(
          16u, act1, max_ctx, p_start, scale2, base_kv_pos, qk_col_off, v_g,
          v_q, flat_tid, sg, q_half_g0, k_codes_g, k_meta, v_codes_g, v_meta,
          tg_mem, op_qk, op_pv, c_acc1);
    }
  }

  if (flat_tid < active_rows) {
    const uint r_global = row_base + flat_tid;
    const uint tok = r_global / repeat;
    const uint qh = kvh * repeat + (r_global % repeat);
    const ulong record =
        (ulong(tok) * p.query_heads + qh) * p.split_count + split;
    const float l_val = tg_mem.l[flat_tid];
    partial_max[record] = tg_mem.m[flat_tid];
    partial_sum[record] = l_val;
    tg_mem.l[flat_tid] = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint col_base = v_g * 128u + v_q * 32u;
  a5_nax_8sg_multi_store_sub<kRBlkTot>(
      0u, act0, row_base, repeat, col_base, kvh, split, p.query_heads,
      p.split_count, tg_mem, partial_output_half, c_acc0);
  if (has_sub1) {
    a5_nax_8sg_multi_store_sub<kRBlkTot>(
        16u, act1, row_base, repeat, col_base, kvh, split, p.query_heads,
        p.split_count, tg_mem, partial_output_half, c_acc1);
  }
}

// ============================================================================
// [MODEL:Qwen3.8-27B] True-Parallel 8-SG NAX Split-KV (R_TOT=32: 2x16 parallel)
// All 8 SGs execute QK and PV in parallel (5 barriers/page vs 8 in serial r32)
// and 128 threads execute softmax in parallel with scores/p aliased in-place.
// Total TG SRAM = 9,344 B (<= 10 KiB).
// ============================================================================
struct A5Nax8SgPar32TgStorage {
  union {
    float scores[32u * 64u];   // 8,192 B
    half p[2u * 32u * 64u];    // 8,192 B
  } u;
  float q_sum[2u * 32u];       //   256 B
  uint row_ctx[32u];           //   128 B
  uint row_anc_mask[32u];      //   128 B
  float m[32u];                //   128 B
  float l[32u];                //   128 B
  float rs[32u];               //   128 B
  float vb[2u * 32u];          //   256 B
};
static_assert(sizeof(A5Nax8SgPar32TgStorage) <= kApple10MaxPrefillTgSramBytes,
              "A5Nax8SgPar32TgStorage exceeds 16,384 B!");

template <bool HasCausalPos, bool IsTree = false>
AFFINE4_ALWAYS_INLINE
inline void a5_nax_8sg_par32_core(
    device const half *q_half,
    device const float *q_sum,
    device const uchar *cache_key,
    device const uchar *cache_value,
    device float *partial_max,
    device float *partial_sum,
    device half *partial_output_half,
    device const uint *page_table,
    device const uint *positions,
    constant PagedSplitAttentionParams &p,
    threadgroup A5Nax8SgPar32TgStorage &tg_mem,
    uint lane,
    uint sg,
    uint3 tg,
    device const SpecTreeRow *tree_rows = nullptr) {
  constexpr uint kHeadDim = 256u;
  constexpr uint kRBlkTot = 32u;
  const uint repeat = p.query_heads / p.key_value_heads;
  const uint split = tg.x;
  const uint kvh = tg.y;
  const uint rblk = tg.z;
  if (split >= p.split_count || kvh >= p.key_value_heads || repeat == 0u ||
      repeat > 16u) {
    return;
  }

  const uint total_active_rows = p.tokens * repeat;
  const uint r_stride = ((total_active_rows + 15u) / 16u) * 16u;
  const uint row_base = rblk * kRBlkTot;
  if (row_base >= total_active_rows) {
    return;
  }
  const uint active_rows = min(kRBlkTot, total_active_rows - row_base);
  const uint flat_tid = sg * 32u + lane;

  const uint base_kv_pos = IsTree ? positions[0] : 0u;
  uint max_ctx = 0u;
  if constexpr (HasCausalPos) {
    if (flat_tid < kRBlkTot) {
      if (flat_tid < active_rows) {
        const uint tok = (row_base + flat_tid) / repeat;
        tg_mem.row_ctx[flat_tid] = positions[tok] + 1u;
        if constexpr (IsTree) {
          tg_mem.row_anc_mask[flat_tid] = tree_rows[tok].anc_mask;
        }
      } else {
        tg_mem.row_ctx[flat_tid] = 0u;
        if constexpr (IsTree) {
          tg_mem.row_anc_mask[flat_tid] = 0u;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < active_rows; ++r) {
      max_ctx = max(max_ctx, tg_mem.row_ctx[r]);
    }
  } else {
    max_ctx = positions[0] + 1u;
  }

  const uint pages_per_split = p.split_tokens / p.page_tokens;
  const uint total_pages = (max_ctx + p.page_tokens - 1u) / p.page_tokens;
  const uint start_page = split * pages_per_split;
  const uint end_page = min(total_pages, start_page + pages_per_split);

  if (start_page >= end_page || max_ctx == 0u) {
    if (flat_tid < active_rows) {
      const uint r_global = row_base + flat_tid;
      const uint tok = r_global / repeat;
      const uint qh = kvh * repeat + (r_global % repeat);
      const ulong record =
          (ulong(tok) * p.query_heads + qh) * p.split_count + split;
      partial_max[record] = kNegInf;
      partial_sum[record] = 0.0f;
    }
    return;
  }

  if (flat_tid < kRBlkTot) {
    tg_mem.m[flat_tid] = kNegInf;
    tg_mem.l[flat_tid] = 0.0f;
    tg_mem.rs[flat_tid] = 1.0f;
    tg_mem.vb[flat_tid] = 0.0f;
    tg_mem.vb[32u + flat_tid] = 0.0f;
    const bool row_live = (flat_tid < active_rows);
    const ulong qs_base0 =
        (ulong(kvh) * 2ul + 0ul) * ulong(r_stride) + ulong(row_base);
    const ulong qs_base1 =
        (ulong(kvh) * 2ul + 1ul) * ulong(r_stride) + ulong(row_base);
    tg_mem.q_sum[flat_tid] = row_live ? q_sum[qs_base0 + flat_tid] : 0.0f;
    tg_mem.q_sum[kRBlkTot + flat_tid] =
        row_live ? q_sum[qs_base1 + flat_tid] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint page_bytes_u32 =
      uint(page_byte_stride(p.page_tokens, p.key_value_heads, kHeadDim));
  const uint head_code_bytes_u32 = p.page_tokens * 128u;
  const uint all_codes_bytes_u32 = p.key_value_heads * head_code_bytes_u32;
  const float scale2 = 0.0625f * kLog2e;

  constexpr auto desc_qk = matmul2d_descriptor(
      16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_qk, execution_simdgroup> op_qk;

  constexpr auto desc_pv = matmul2d_descriptor(
      16, 32, 64, false, false, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_pv, execution_simdgroup> op_pv;

  const uint v_g = sg >> 2u; // 0 or 1
  const uint v_q = sg & 3u;  // 0..3 (32 dims per SG)
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tp_init(
      tg_mem.u.p, dextents<int32_t, 2>(64, 16));
  tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tv_init(
      (device uchar *)cache_value, dextents<int32_t, 2>(128, 64));
  auto tv_init_sl = tv_init.slice(0, 0);

  auto c_acc0 = op_pv.template get_destination_cooperative_tensor<
      decltype(tp_init), decltype(tv_init_sl), float>();
  auto c_acc1 = op_pv.template get_destination_cooperative_tensor<
      decltype(tp_init), decltype(tv_init_sl), float>();
  AFFINE4_UNROLL
  for (uint i = 0u; i < c_acc0.get_capacity(); ++i) {
    c_acc0[i] = 0.0f;
    c_acc1[i] = 0.0f;
  }

  const bool has_sub1 = (active_rows > 16u);
  const uint act0 = min(16u, active_rows);
  const uint act1 = has_sub1 ? min(16u, active_rows - 16u) : 0u;

  const uint qk_sub = sg >> 2u;            // 0 (sg 0..3) or 1 (sg 4..7)
  const uint qk_g = (sg >> 1u) & 1u;       // 0 or 1
  const uint qk_col_off = (sg & 1u) * 32u; // 0 or 32
  const bool qk_live = (qk_sub == 0u) || has_sub1;
  const uint qk_row_off = qk_live ? (qk_sub * 16u) : 0u;
  device const half *q_half_sub =
      q_half + ((ulong(kvh) * 2ul + ulong(qk_g)) * ulong(r_stride) +
                ulong(row_base + qk_row_off)) *
                   128ul;

  const uint sub_row = flat_tid >> 2u; // 0..63 (active for < 32u)
  const uint sub_lane = flat_tid & 3u; // 0..3
  const uint c0 = sub_lane * 16u;

  for (uint page = start_page; page < end_page; ++page) {
    const uint p_start = page * p.page_tokens;
    const uint phys_page = page_table[page];
    device const uchar *k_page_ptr =
        cache_key + ulong(phys_page) * ulong(page_bytes_u32);
    device const uchar *k_codes_g =
        k_page_ptr + ulong(kvh * head_code_bytes_u32) +
        ulong(qk_g) * (64ul * 64ul);
    device const KvAffine4VecMeta *k_meta =
        reinterpret_cast<device const KvAffine4VecMeta *>(
            k_page_ptr + ulong(all_codes_bytes_u32)) +
        ulong(kvh) * p.page_tokens;

    {
      tensor<device half, dextents<int32_t, 2>, tensor_inline> tq_sub(
          (device half *)q_half_sub, dextents<int32_t, 2>(128, 16));
      tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tk(
          (device uchar *)(k_codes_g + ulong(qk_col_off) * 64ul),
          dextents<int32_t, 2>(128, 32));
      auto c_qk = op_qk.template get_destination_cooperative_tensor<
          decltype(tq_sub), decltype(tk), float>();
      if (qk_live) {
        op_qk.run(tq_sub, tk, c_qk);
      }
      if (qk_live && qk_g == 0u) {
        AFFINE4_UNROLL
        for (uint i = 0u; i < c_qk.get_capacity(); ++i) {
          if (c_qk.is_valid_element(i)) {
            const auto coord = c_qk.get_multidimensional_index(i);
            const uint col = qk_col_off + uint(coord[0]);
            const uint row = uint(coord[1]);
            if (row < 16u) {
              const uint g_row = qk_row_off + row;
              const float sk = float(k_meta[col].scale[0]);
              const float zk = float(k_meta[col].zero[0]);
              tg_mem.u.scores[g_row * 64u + col] =
                  fma(sk, c_qk[i], zk * tg_mem.q_sum[g_row]);
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (qk_live && qk_g == 1u) {
        AFFINE4_UNROLL
        for (uint i = 0u; i < c_qk.get_capacity(); ++i) {
          if (c_qk.is_valid_element(i)) {
            const auto coord = c_qk.get_multidimensional_index(i);
            const uint col = qk_col_off + uint(coord[0]);
            const uint row = uint(coord[1]);
            if (row < 16u) {
              const uint g_row = qk_row_off + row;
              const float sk = float(k_meta[col].scale[1]);
              const float zk = float(k_meta[col].zero[1]);
              tg_mem.u.scores[g_row * 64u + col] +=
                  fma(sk, c_qk[i], zk * tg_mem.q_sum[32u + g_row]);
            }
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar *v_page_ptr =
        cache_value + ulong(phys_page) * ulong(page_bytes_u32);
    device const KvAffine4VecMeta *v_meta =
        reinterpret_cast<device const KvAffine4VecMeta *>(
            v_page_ptr + ulong(all_codes_bytes_u32)) +
        ulong(kvh) * p.page_tokens;

    uint2 p0_reg[4];
    uint2 p1_reg[4];
    #pragma clang loop unroll(full)
    for (uint ch = 0u; ch < 4u; ++ch) {
      p0_reg[ch] = uint2(0u);
      p1_reg[ch] = uint2(0u);
    }

    if (sub_row < active_rows) {
      const uint row_ctx = HasCausalPos ? tg_mem.row_ctx[sub_row] : max_ctx;
      const bool tree_active = IsTree && (p_start + 64u > base_kv_pos);
      const uint anc_mask = tree_active ? tg_mem.row_anc_mask[sub_row] : 0u;
      const uint row_valid =
          (row_ctx > p_start) ? min(64u, row_ctx - p_start) : 0u;
      if (row_valid == 0u) {
        if (sub_lane == 0u) {
          tg_mem.rs[sub_row] = 1.0f;
          tg_mem.vb[sub_row] = 0.0f;
          tg_mem.vb[32u + sub_row] = 0.0f;
        }
      } else {
        const threadgroup float4 *sc_row =
            reinterpret_cast<const threadgroup float4 *>(
                tg_mem.u.scores + sub_row * 64u + c0);
        float lmax = kNegInf;
        #pragma clang loop unroll(disable)
        for (uint ch = 0u; ch < 4u; ++ch) {
          float4 sv = sc_row[ch] * scale2;
          if (tree_active) {
            const uint base_c = c0 + ch * 4u;
            const uint4 col = uint4(p_start) + base_c + uint4(0u, 1u, 2u, 3u);
            const uint4 rel = col - uint4(base_kv_pos);
            const bool4 vis =
                (col < uint4(base_kv_pos)) |
                ((col < uint4(row_ctx)) &
                 (((uint4(anc_mask) >> min(rel, uint4(31u))) & uint4(1u)) !=
                  uint4(0u)));
            sv = select(float4(kNegInf), sv, vis);
          } else if (row_valid < 64u) {
            const uint base_c = c0 + ch * 4u;
            const uint4 idx =
                uint4(base_c + 0u, base_c + 1u, base_c + 2u, base_c + 3u);
            sv = select(float4(kNegInf), sv, idx < row_valid);
          }
          lmax = max(lmax, max(max(sv.x, sv.y), max(sv.z, sv.w)));
        }
        lmax = max(lmax, simd_shuffle_xor(lmax, ushort(1)));
        lmax = max(lmax, simd_shuffle_xor(lmax, ushort(2)));

        if (lmax <= kNegInfHalf) {
          if (sub_lane == 0u) {
            tg_mem.rs[sub_row] = 1.0f;
            tg_mem.vb[sub_row] = 0.0f;
            tg_mem.vb[32u + sub_row] = 0.0f;
          }
        } else {
          const float prev_m = tg_mem.m[sub_row];
          const float new_m = max(prev_m, lmax);
          const float rescale =
              (prev_m <= kNegInfHalf) ? 0.0f : fast::exp2(prev_m - new_m);

          float4 psum4(0.0f);
          float lvb0 = 0.0f;
          float lvb1 = 0.0f;
          #pragma clang loop unroll(disable)
          for (uint ch = 0u; ch < 4u; ++ch) {
            const uint base_c = c0 + ch * 4u;
            float4 pv = fast::exp2(sc_row[ch] * scale2 - new_m);
            if (tree_active) {
              const uint4 col = uint4(p_start) + base_c + uint4(0u, 1u, 2u, 3u);
              const uint4 rel = col - uint4(base_kv_pos);
              const bool4 vis =
                  (col < uint4(base_kv_pos)) |
                  ((col < uint4(row_ctx)) &
                   (((uint4(anc_mask) >> min(rel, uint4(31u))) & uint4(1u)) !=
                    uint4(0u)));
              pv = select(float4(0.0f), pv, vis);
            } else if (row_valid < 64u) {
              const uint4 idx =
                  uint4(base_c + 0u, base_c + 1u, base_c + 2u, base_c + 3u);
              pv = select(float4(0.0f), pv, idx < row_valid);
            }
            psum4 += pv;
            const KvAffine4VecMeta m0 = v_meta[base_c + 0u];
            const KvAffine4VecMeta m1 = v_meta[base_c + 1u];
            const KvAffine4VecMeta m2 = v_meta[base_c + 2u];
            const KvAffine4VecMeta m3 = v_meta[base_c + 3u];
            const float4 sv0(float(m0.scale[0]), float(m1.scale[0]),
                             float(m2.scale[0]), float(m3.scale[0]));
            const float4 zv0(float(m0.zero[0]), float(m1.zero[0]),
                             float(m2.zero[0]), float(m3.zero[0]));
            const float4 sv1(float(m0.scale[1]), float(m1.scale[1]),
                             float(m2.scale[1]), float(m3.scale[1]));
            const float4 zv1(float(m0.zero[1]), float(m1.zero[1]),
                             float(m2.zero[1]), float(m3.zero[1]));
            p0_reg[ch] = as_type<uint2>(half4(pv * sv0));
            p1_reg[ch] = as_type<uint2>(half4(pv * sv1));
            lvb0 += dot(pv, zv0);
            lvb1 += dot(pv, zv1);
          }

          float lsum = (psum4.x + psum4.y) + (psum4.z + psum4.w);
          lsum += simd_shuffle_xor(lsum, ushort(1));
          lsum += simd_shuffle_xor(lsum, ushort(2));
          lvb0 += simd_shuffle_xor(lvb0, ushort(1));
          lvb0 += simd_shuffle_xor(lvb0, ushort(2));
          lvb1 += simd_shuffle_xor(lvb1, ushort(1));
          lvb1 += simd_shuffle_xor(lvb1, ushort(2));

          if (sub_lane == 0u) {
            tg_mem.rs[sub_row] = rescale;
            tg_mem.m[sub_row] = new_m;
            tg_mem.l[sub_row] = fma(tg_mem.l[sub_row], rescale, lsum);
            tg_mem.vb[sub_row] = lvb0;
            tg_mem.vb[32u + sub_row] = lvb1;
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sub_row < 32u) {
      threadgroup uint2 *p0_dst = reinterpret_cast<threadgroup uint2 *>(
          tg_mem.u.p + sub_row * 64u + c0);
      threadgroup uint2 *p1_dst = reinterpret_cast<threadgroup uint2 *>(
          tg_mem.u.p + (32u * 64u) + sub_row * 64u + c0);
      #pragma clang loop unroll(full)
      for (uint ch = 0u; ch < 4u; ++ch) {
        p0_dst[ch] = p0_reg[ch];
        p1_dst[ch] = p1_reg[ch];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar *v_codes_g =
        v_page_ptr + ulong(kvh * head_code_bytes_u32) +
        ulong(v_g) * (64ul * 64ul);
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tv(
        (device uchar *)v_codes_g, dextents<int32_t, 2>(128, 64));
    auto tv_sl = tv.slice(int(v_q * 32u), 0);

    AFFINE4_UNROLL
    for (uint i = 0u; i < c_acc0.get_capacity(); ++i) {
      if (c_acc0.is_valid_element(i)) {
        const auto coord = c_acc0.get_multidimensional_index(i);
        const uint row = uint(coord[1]);
        if (row < 16u) {
          c_acc0[i] = fma(c_acc0[i], tg_mem.rs[row], tg_mem.vb[v_g * 32u + row]);
        }
      }
    }
    {
      tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tp_sub0(
          tg_mem.u.p + v_g * (32u * 64u), dextents<int32_t, 2>(64, 16));
      op_pv.run(tp_sub0, tv_sl, c_acc0);
    }

    if (has_sub1) {
      AFFINE4_UNROLL
      for (uint i = 0u; i < c_acc1.get_capacity(); ++i) {
        if (c_acc1.is_valid_element(i)) {
          const auto coord = c_acc1.get_multidimensional_index(i);
          const uint row = uint(coord[1]);
          if (row < 16u) {
            c_acc1[i] = fma(c_acc1[i], tg_mem.rs[16u + row],
                            tg_mem.vb[v_g * 32u + 16u + row]);
          }
        }
      }
      tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tp_sub1(
          tg_mem.u.p + v_g * (32u * 64u) + (16u * 64u),
          dextents<int32_t, 2>(64, 16));
      op_pv.run(tp_sub1, tv_sl, c_acc1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (flat_tid < active_rows) {
    const uint r_global = row_base + flat_tid;
    const uint tok = r_global / repeat;
    const uint qh = kvh * repeat + (r_global % repeat);
    const ulong record =
        (ulong(tok) * p.query_heads + qh) * p.split_count + split;
    const float l_val = tg_mem.l[flat_tid];
    partial_max[record] = tg_mem.m[flat_tid];
    partial_sum[record] = l_val;
    tg_mem.l[flat_tid] = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint col_base = v_g * 128u + v_q * 32u;
  AFFINE4_UNROLL
  for (uint i = 0u; i < c_acc0.get_capacity(); ++i) {
    if (c_acc0.is_valid_element(i)) {
      const auto coord = c_acc0.get_multidimensional_index(i);
      const uint col = col_base + uint(coord[0]);
      const uint row = uint(coord[1]);
      if (row < act0) {
        const uint r_global = row_base + row;
        const uint tok = r_global / repeat;
        const uint qh = kvh * repeat + (r_global % repeat);
        const ulong record =
            (ulong(tok) * p.query_heads + qh) * p.split_count + split;
        partial_output_half[record * kHeadDim + col] =
            half(c_acc0[i] * tg_mem.l[row]);
      }
    }
  }
  if (has_sub1) {
    AFFINE4_UNROLL
    for (uint i = 0u; i < c_acc1.get_capacity(); ++i) {
      if (c_acc1.is_valid_element(i)) {
        const auto coord = c_acc1.get_multidimensional_index(i);
        const uint col = col_base + uint(coord[0]);
        const uint row = uint(coord[1]);
        if (row < act1) {
          const uint g_row = 16u + row;
          const uint r_global = row_base + g_row;
          const uint tok = r_global / repeat;
          const uint qh = kvh * repeat + (r_global % repeat);
          const ulong record =
              (ulong(tok) * p.query_heads + qh) * p.split_count + split;
          partial_output_half[record * kHeadDim + col] =
              half(c_acc1[i] * tg_mem.l[g_row]);
        }
      }
    }
  }
}

// ============================================================================
// [MODEL:Qwen3.8-27B] Stage 7 (WI7.1): Single-SG Dual-Q-Subtile (r16x2) Core
// Reuses A5Nax8SgPar32TgStorage (9,344 B <= 10 KiB) with explicit c_acc0/c_acc1,
// 256-thread softmax (ch=0..1, 2x less p_reg GPRs) and hoisted !tree_active.
// ============================================================================
template <bool HasCausalPos, bool IsTree = false>
AFFINE4_ALWAYS_INLINE
inline void a5_nax_8sg_r16x2_core(
    device const half *q_half,
    device const float *q_sum,
    device const uchar *cache_key,
    device const uchar *cache_value,
    device float *partial_max,
    device float *partial_sum,
    device half *partial_output_half,
    device const uint *page_table,
    device const uint *positions,
    constant PagedSplitAttentionParams &p,
    threadgroup A5Nax8SgPar32TgStorage &tg_mem,
    uint lane,
    uint sg,
    uint3 tg,
    device const SpecTreeRow *tree_rows = nullptr) {
  constexpr uint kHeadDim = 256u;
  constexpr uint kRBlkTot = 32u;
  const uint repeat = p.query_heads / p.key_value_heads;
  const uint split = tg.x;
  const uint kvh = tg.y;
  const uint rblk = tg.z;
  if (split >= p.split_count || kvh >= p.key_value_heads || repeat == 0u ||
      repeat > 16u) {
    return;
  }

  const uint total_active_rows = p.tokens * repeat;
  const uint r_stride = ((total_active_rows + 15u) / 16u) * 16u;
  const uint row_base = rblk * kRBlkTot;
  if (row_base >= total_active_rows) {
    return;
  }
  const uint active_rows = min(kRBlkTot, total_active_rows - row_base);
  const uint flat_tid = sg * 32u + lane;

  const uint base_kv_pos = IsTree ? positions[0] : 0u;
  uint max_ctx = 0u;
  if constexpr (HasCausalPos) {
    if (flat_tid < kRBlkTot) {
      if (flat_tid < active_rows) {
        const uint tok = (row_base + flat_tid) / repeat;
        tg_mem.row_ctx[flat_tid] = positions[tok] + 1u;
        if constexpr (IsTree) {
          tg_mem.row_anc_mask[flat_tid] = tree_rows[tok].anc_mask;
        }
      } else {
        tg_mem.row_ctx[flat_tid] = 0u;
        if constexpr (IsTree) {
          tg_mem.row_anc_mask[flat_tid] = 0u;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < active_rows; ++r) {
      max_ctx = max(max_ctx, tg_mem.row_ctx[r]);
    }
  } else {
    max_ctx = positions[0] + 1u;
  }

  const uint pages_per_split = p.split_tokens / p.page_tokens;
  const uint total_pages = (max_ctx + p.page_tokens - 1u) / p.page_tokens;
  const uint start_page = split * pages_per_split;
  const uint end_page = min(total_pages, start_page + pages_per_split);

  if (start_page >= end_page || max_ctx == 0u) {
    if (flat_tid < active_rows) {
      const uint r_global = row_base + flat_tid;
      const uint tok = r_global / repeat;
      const uint qh = kvh * repeat + (r_global % repeat);
      const ulong record =
          (ulong(tok) * p.query_heads + qh) * p.split_count + split;
      partial_max[record] = kNegInf;
      partial_sum[record] = 0.0f;
    }
    return;
  }

  if (flat_tid < kRBlkTot) {
    tg_mem.m[flat_tid] = kNegInf;
    tg_mem.l[flat_tid] = 0.0f;
    tg_mem.rs[flat_tid] = 1.0f;
    tg_mem.vb[flat_tid] = 0.0f;
    tg_mem.vb[32u + flat_tid] = 0.0f;
    const bool row_live = (flat_tid < active_rows);
    const ulong qs_base0 =
        (ulong(kvh) * 2ul + 0ul) * ulong(r_stride) + ulong(row_base);
    const ulong qs_base1 =
        (ulong(kvh) * 2ul + 1ul) * ulong(r_stride) + ulong(row_base);
    tg_mem.q_sum[flat_tid] = row_live ? q_sum[qs_base0 + flat_tid] : 0.0f;
    tg_mem.q_sum[kRBlkTot + flat_tid] =
        row_live ? q_sum[qs_base1 + flat_tid] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint page_bytes_u32 =
      uint(page_byte_stride(p.page_tokens, p.key_value_heads, kHeadDim));
  const uint head_code_bytes_u32 = p.page_tokens * 128u;
  const uint all_codes_bytes_u32 = p.key_value_heads * head_code_bytes_u32;
  const float scale2 = 0.0625f * kLog2e;

  constexpr auto desc_qk = matmul2d_descriptor(
      16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_qk, execution_simdgroup> op_qk;

  constexpr auto desc_pv = matmul2d_descriptor(
      16, 32, 64, false, false, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_pv, execution_simdgroup> op_pv;

  const uint v_g = sg >> 2u;
  const uint v_q = sg & 3u;
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tp_init(
      tg_mem.u.p, dextents<int32_t, 2>(64, 16));
  tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tv_init(
      (device uchar *)cache_value, dextents<int32_t, 2>(128, 64));
  auto tv_init_sl = tv_init.slice(0, 0);

  auto c_acc0 = op_pv.template get_destination_cooperative_tensor<
      decltype(tp_init), decltype(tv_init_sl), float>();
  auto c_acc1 = op_pv.template get_destination_cooperative_tensor<
      decltype(tp_init), decltype(tv_init_sl), float>();
  AFFINE4_UNROLL
  for (uint i = 0u; i < c_acc0.get_capacity(); ++i) {
    c_acc0[i] = 0.0f;
    c_acc1[i] = 0.0f;
  }

  const bool has_sub1 = (active_rows > 16u);
  const uint act0 = min(16u, active_rows);
  const uint act1 = has_sub1 ? min(16u, active_rows - 16u) : 0u;

  const uint qk_sub = sg >> 2u;
  const uint qk_g = (sg >> 1u) & 1u;
  const uint qk_col_off = (sg & 1u) * 32u;
  const bool qk_live = (qk_sub == 0u) || has_sub1;
  const uint qk_row_off = qk_live ? (qk_sub * 16u) : 0u;
  device const half *q_half_sub =
      q_half + ((ulong(kvh) * 2ul + ulong(qk_g)) * ulong(r_stride) +
                ulong(row_base + qk_row_off)) *
                   128ul;

  // All 256 threads compute softmax: 32 rows x 8 lanes/row (8 cols/thread, ch=0..1).
  const uint sub_row = flat_tid >> 3u;  // 0..31
  const uint sub_lane = flat_tid & 7u;  // 0..7
  const uint c0 = sub_lane * 8u;

  for (uint page = start_page; page < end_page; ++page) {
    const uint p_start = page * p.page_tokens;
    const uint phys_page = page_table[page];
    device const uchar *k_page_ptr =
        cache_key + ulong(phys_page) * ulong(page_bytes_u32);
    device const uchar *k_codes_g =
        k_page_ptr + ulong(kvh * head_code_bytes_u32) +
        ulong(qk_g) * (64ul * 64ul);
    device const KvAffine4VecMeta *k_meta =
        reinterpret_cast<device const KvAffine4VecMeta *>(
            k_page_ptr + ulong(all_codes_bytes_u32)) +
        ulong(kvh) * p.page_tokens;

    {
      tensor<device half, dextents<int32_t, 2>, tensor_inline> tq_sub(
          (device half *)q_half_sub, dextents<int32_t, 2>(128, 16));
      tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tk(
          (device uchar *)(k_codes_g + ulong(qk_col_off) * 64ul),
          dextents<int32_t, 2>(128, 32));
      auto c_qk = op_qk.template get_destination_cooperative_tensor<
          decltype(tq_sub), decltype(tk), float>();
      if (qk_live) {
        op_qk.run(tq_sub, tk, c_qk);
      }
      if (qk_live && qk_g == 0u) {
        AFFINE4_UNROLL
        for (uint i = 0u; i < c_qk.get_capacity(); ++i) {
          if (c_qk.is_valid_element(i)) {
            const auto coord = c_qk.get_multidimensional_index(i);
            const uint col = qk_col_off + uint(coord[0]);
            const uint row = uint(coord[1]);
            if (row < 16u) {
              const uint g_row = qk_row_off + row;
              const float sk = float(k_meta[col].scale[0]);
              const float zk = float(k_meta[col].zero[0]);
              tg_mem.u.scores[g_row * 64u + col] =
                  fma(sk, c_qk[i], zk * tg_mem.q_sum[g_row]);
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (qk_live && qk_g == 1u) {
        AFFINE4_UNROLL
        for (uint i = 0u; i < c_qk.get_capacity(); ++i) {
          if (c_qk.is_valid_element(i)) {
            const auto coord = c_qk.get_multidimensional_index(i);
            const uint col = qk_col_off + uint(coord[0]);
            const uint row = uint(coord[1]);
            if (row < 16u) {
              const uint g_row = qk_row_off + row;
              const float sk = float(k_meta[col].scale[1]);
              const float zk = float(k_meta[col].zero[1]);
              tg_mem.u.scores[g_row * 64u + col] +=
                  fma(sk, c_qk[i], zk * tg_mem.q_sum[32u + g_row]);
            }
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar *v_page_ptr =
        cache_value + ulong(phys_page) * ulong(page_bytes_u32);
    device const KvAffine4VecMeta *v_meta =
        reinterpret_cast<device const KvAffine4VecMeta *>(
            v_page_ptr + ulong(all_codes_bytes_u32)) +
        ulong(kvh) * p.page_tokens;

    uint2 p0_reg[2];
    uint2 p1_reg[2];
    p0_reg[0] = uint2(0u);
    p0_reg[1] = uint2(0u);
    p1_reg[0] = uint2(0u);
    p1_reg[1] = uint2(0u);

    if (sub_row < active_rows) {
      const uint row_ctx = HasCausalPos ? tg_mem.row_ctx[sub_row] : max_ctx;
      const bool tree_active = IsTree && (p_start + 64u > base_kv_pos);
      const uint anc_mask = tree_active ? tg_mem.row_anc_mask[sub_row] : 0u;
      const uint row_valid =
          (row_ctx > p_start) ? min(64u, row_ctx - p_start) : 0u;
      if (row_valid == 0u) {
        if (sub_lane == 0u) {
          tg_mem.rs[sub_row] = 1.0f;
          tg_mem.vb[sub_row] = 0.0f;
          tg_mem.vb[32u + sub_row] = 0.0f;
        }
      } else {
        const threadgroup float4 *sc_row =
            reinterpret_cast<const threadgroup float4 *>(
                tg_mem.u.scores + sub_row * 64u + c0);
        float lmax = kNegInf;
        if (!tree_active) {
          if (row_valid == 64u) {
            #pragma clang loop unroll(full)
            for (uint ch = 0u; ch < 2u; ++ch) {
              const float4 sv = sc_row[ch] * scale2;
              lmax = max(lmax, max(max(sv.x, sv.y), max(sv.z, sv.w)));
            }
          } else {
            #pragma clang loop unroll(full)
            for (uint ch = 0u; ch < 2u; ++ch) {
              const uint base_c = c0 + ch * 4u;
              const uint4 idx =
                  uint4(base_c + 0u, base_c + 1u, base_c + 2u, base_c + 3u);
              const float4 sv =
                  select(float4(kNegInf), sc_row[ch] * scale2, idx < row_valid);
              lmax = max(lmax, max(max(sv.x, sv.y), max(sv.z, sv.w)));
            }
          }
        } else {
          #pragma clang loop unroll(full)
          for (uint ch = 0u; ch < 2u; ++ch) {
            const uint base_c = c0 + ch * 4u;
            const uint4 col = uint4(p_start) + base_c + uint4(0u, 1u, 2u, 3u);
            const uint4 rel = col - uint4(base_kv_pos);
            const bool4 vis =
                (col < uint4(base_kv_pos)) |
                ((col < uint4(row_ctx)) &
                 (((uint4(anc_mask) >> min(rel, uint4(31u))) & uint4(1u)) !=
                  uint4(0u)));
            const float4 sv = select(float4(kNegInf), sc_row[ch] * scale2, vis);
            lmax = max(lmax, max(max(sv.x, sv.y), max(sv.z, sv.w)));
          }
        }
        lmax = max(lmax, simd_shuffle_xor(lmax, ushort(1)));
        lmax = max(lmax, simd_shuffle_xor(lmax, ushort(2)));
        lmax = max(lmax, simd_shuffle_xor(lmax, ushort(4)));

        if (lmax <= kNegInfHalf) {
          if (sub_lane == 0u) {
            tg_mem.rs[sub_row] = 1.0f;
            tg_mem.vb[sub_row] = 0.0f;
            tg_mem.vb[32u + sub_row] = 0.0f;
          }
        } else {
          const float prev_m = tg_mem.m[sub_row];
          const float new_m = max(prev_m, lmax);
          const float rescale =
              (prev_m <= kNegInfHalf) ? 0.0f : fast::exp2(prev_m - new_m);

          float4 psum4(0.0f);
          float lvb0 = 0.0f;
          float lvb1 = 0.0f;
          if (!tree_active) {
            if (row_valid == 64u) {
              #pragma clang loop unroll(full)
              for (uint ch = 0u; ch < 2u; ++ch) {
                const uint base_c = c0 + ch * 4u;
                const float4 pv = fast::exp2(sc_row[ch] * scale2 - new_m);
                psum4 += pv;
                const KvAffine4VecMeta m0 = v_meta[base_c + 0u];
                const KvAffine4VecMeta m1 = v_meta[base_c + 1u];
                const KvAffine4VecMeta m2 = v_meta[base_c + 2u];
                const KvAffine4VecMeta m3 = v_meta[base_c + 3u];
                const float4 sv0(float(m0.scale[0]), float(m1.scale[0]),
                                 float(m2.scale[0]), float(m3.scale[0]));
                const float4 zv0(float(m0.zero[0]), float(m1.zero[0]),
                                 float(m2.zero[0]), float(m3.zero[0]));
                const float4 sv1(float(m0.scale[1]), float(m1.scale[1]),
                                 float(m2.scale[1]), float(m3.scale[1]));
                const float4 zv1(float(m0.zero[1]), float(m1.zero[1]),
                                 float(m2.zero[1]), float(m3.zero[1]));
                p0_reg[ch] = as_type<uint2>(half4(pv * sv0));
                p1_reg[ch] = as_type<uint2>(half4(pv * sv1));
                lvb0 += dot(pv, zv0);
                lvb1 += dot(pv, zv1);
              }
            } else {
              #pragma clang loop unroll(full)
              for (uint ch = 0u; ch < 2u; ++ch) {
                const uint base_c = c0 + ch * 4u;
                const uint4 idx =
                    uint4(base_c + 0u, base_c + 1u, base_c + 2u, base_c + 3u);
                const float4 pv = select(float4(0.0f),
                                         fast::exp2(sc_row[ch] * scale2 - new_m),
                                         idx < row_valid);
                psum4 += pv;
                const KvAffine4VecMeta m0 = v_meta[base_c + 0u];
                const KvAffine4VecMeta m1 = v_meta[base_c + 1u];
                const KvAffine4VecMeta m2 = v_meta[base_c + 2u];
                const KvAffine4VecMeta m3 = v_meta[base_c + 3u];
                const float4 sv0(float(m0.scale[0]), float(m1.scale[0]),
                                 float(m2.scale[0]), float(m3.scale[0]));
                const float4 zv0(float(m0.zero[0]), float(m1.zero[0]),
                                 float(m2.zero[0]), float(m3.zero[0]));
                const float4 sv1(float(m0.scale[1]), float(m1.scale[1]),
                                 float(m2.scale[1]), float(m3.scale[1]));
                const float4 zv1(float(m0.zero[1]), float(m1.zero[1]),
                                 float(m2.zero[1]), float(m3.zero[1]));
                p0_reg[ch] = as_type<uint2>(half4(pv * sv0));
                p1_reg[ch] = as_type<uint2>(half4(pv * sv1));
                lvb0 += dot(pv, zv0);
                lvb1 += dot(pv, zv1);
              }
            }
          } else {
            #pragma clang loop unroll(full)
            for (uint ch = 0u; ch < 2u; ++ch) {
              const uint base_c = c0 + ch * 4u;
              const uint4 col = uint4(p_start) + base_c + uint4(0u, 1u, 2u, 3u);
              const uint4 rel = col - uint4(base_kv_pos);
              const bool4 vis =
                  (col < uint4(base_kv_pos)) |
                  ((col < uint4(row_ctx)) &
                   (((uint4(anc_mask) >> min(rel, uint4(31u))) & uint4(1u)) !=
                    uint4(0u)));
              const float4 pv = select(
                  float4(0.0f), fast::exp2(sc_row[ch] * scale2 - new_m), vis);
              psum4 += pv;
              const KvAffine4VecMeta m0 = v_meta[base_c + 0u];
              const KvAffine4VecMeta m1 = v_meta[base_c + 1u];
              const KvAffine4VecMeta m2 = v_meta[base_c + 2u];
              const KvAffine4VecMeta m3 = v_meta[base_c + 3u];
              const float4 sv0(float(m0.scale[0]), float(m1.scale[0]),
                               float(m2.scale[0]), float(m3.scale[0]));
              const float4 zv0(float(m0.zero[0]), float(m1.zero[0]),
                               float(m2.zero[0]), float(m3.zero[0]));
              const float4 sv1(float(m0.scale[1]), float(m1.scale[1]),
                               float(m2.scale[1]), float(m3.scale[1]));
              const float4 zv1(float(m0.zero[1]), float(m1.zero[1]),
                               float(m2.zero[1]), float(m3.zero[1]));
              p0_reg[ch] = as_type<uint2>(half4(pv * sv0));
              p1_reg[ch] = as_type<uint2>(half4(pv * sv1));
              lvb0 += dot(pv, zv0);
              lvb1 += dot(pv, zv1);
            }
          }

          float lsum = (psum4.x + psum4.y) + (psum4.z + psum4.w);
          lsum += simd_shuffle_xor(lsum, ushort(1));
          lsum += simd_shuffle_xor(lsum, ushort(2));
          lsum += simd_shuffle_xor(lsum, ushort(4));
          lvb0 += simd_shuffle_xor(lvb0, ushort(1));
          lvb0 += simd_shuffle_xor(lvb0, ushort(2));
          lvb0 += simd_shuffle_xor(lvb0, ushort(4));
          lvb1 += simd_shuffle_xor(lvb1, ushort(1));
          lvb1 += simd_shuffle_xor(lvb1, ushort(2));
          lvb1 += simd_shuffle_xor(lvb1, ushort(4));

          if (sub_lane == 0u) {
            tg_mem.rs[sub_row] = rescale;
            tg_mem.m[sub_row] = new_m;
            tg_mem.l[sub_row] = fma(tg_mem.l[sub_row], rescale, lsum);
            tg_mem.vb[sub_row] = lvb0;
            tg_mem.vb[32u + sub_row] = lvb1;
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
      threadgroup uint2 *p0_dst = reinterpret_cast<threadgroup uint2 *>(
          tg_mem.u.p + sub_row * 64u + c0);
      threadgroup uint2 *p1_dst = reinterpret_cast<threadgroup uint2 *>(
          tg_mem.u.p + (32u * 64u) + sub_row * 64u + c0);
      p0_dst[0] = p0_reg[0];
      p0_dst[1] = p0_reg[1];
      p1_dst[0] = p1_reg[0];
      p1_dst[1] = p1_reg[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar *v_codes_g =
        v_page_ptr + ulong(kvh * head_code_bytes_u32) +
        ulong(v_g) * (64ul * 64ul);
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tv(
        (device uchar *)v_codes_g, dextents<int32_t, 2>(128, 64));
    auto tv_sl = tv.slice(int(v_q * 32u), 0);

    AFFINE4_UNROLL
    for (uint i = 0u; i < c_acc0.get_capacity(); ++i) {
      if (c_acc0.is_valid_element(i)) {
        const auto coord = c_acc0.get_multidimensional_index(i);
        const uint row = uint(coord[1]);
        if (row < 16u) {
          c_acc0[i] = fma(c_acc0[i], tg_mem.rs[row], tg_mem.vb[v_g * 32u + row]);
        }
      }
    }
    {
      tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tp_sub0(
          tg_mem.u.p + v_g * (32u * 64u), dextents<int32_t, 2>(64, 16));
      op_pv.run(tp_sub0, tv_sl, c_acc0);
    }

    if (has_sub1) {
      AFFINE4_UNROLL
      for (uint i = 0u; i < c_acc1.get_capacity(); ++i) {
        if (c_acc1.is_valid_element(i)) {
          const auto coord = c_acc1.get_multidimensional_index(i);
          const uint row = uint(coord[1]);
          if (row < 16u) {
            c_acc1[i] = fma(c_acc1[i], tg_mem.rs[16u + row],
                            tg_mem.vb[v_g * 32u + 16u + row]);
          }
        }
      }
      tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tp_sub1(
          tg_mem.u.p + v_g * (32u * 64u) + (16u * 64u),
          dextents<int32_t, 2>(64, 16));
      op_pv.run(tp_sub1, tv_sl, c_acc1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (flat_tid < active_rows) {
    const uint r_global = row_base + flat_tid;
    const uint tok = r_global / repeat;
    const uint qh = kvh * repeat + (r_global % repeat);
    const ulong record =
        (ulong(tok) * p.query_heads + qh) * p.split_count + split;
    const float l_val = tg_mem.l[flat_tid];
    partial_max[record] = tg_mem.m[flat_tid];
    partial_sum[record] = l_val;
    tg_mem.l[flat_tid] = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint col_base = v_g * 128u + v_q * 32u;
  AFFINE4_UNROLL
  for (uint i = 0u; i < c_acc0.get_capacity(); ++i) {
    if (c_acc0.is_valid_element(i)) {
      const auto coord = c_acc0.get_multidimensional_index(i);
      const uint col = col_base + uint(coord[0]);
      const uint row = uint(coord[1]);
      if (row < act0) {
        const uint r_global = row_base + row;
        const uint tok = r_global / repeat;
        const uint qh = kvh * repeat + (r_global % repeat);
        const ulong record =
            (ulong(tok) * p.query_heads + qh) * p.split_count + split;
        partial_output_half[record * kHeadDim + col] =
            half(c_acc0[i] * tg_mem.l[row]);
      }
    }
  }
  if (has_sub1) {
    AFFINE4_UNROLL
    for (uint i = 0u; i < c_acc1.get_capacity(); ++i) {
      if (c_acc1.is_valid_element(i)) {
        const auto coord = c_acc1.get_multidimensional_index(i);
        const uint col = col_base + uint(coord[0]);
        const uint row = uint(coord[1]);
        if (row < act1) {
          const uint g_row = 16u + row;
          const uint r_global = row_base + g_row;
          const uint tok = r_global / repeat;
          const uint qh = kvh * repeat + (r_global % repeat);
          const ulong record =
              (ulong(tok) * p.query_heads + qh) * p.split_count + split;
          partial_output_half[record * kHeadDim + col] =
              half(c_acc1[i] * tg_mem.l[g_row]);
        }
      }
    }
  }
}

template <uint R_BLK, bool HasCausalPos>
AFFINE4_ALWAYS_INLINE
inline void a5_nax_8sg_batched_impl(
    device const half *q_half,
    device const float *q_sum,
    device const uchar *cache_key,
    device const uchar *cache_value,
    device float *partial_max,
    device float *partial_sum,
    device half *partial_output_half,
    device const uint *positions,
    device const uint *pt0, device const uint *pt1,
    device const uint *pt2, device const uint *pt3,
    device const uint *pt4, device const uint *pt5,
    device const uint *pt6, device const uint *pt7,
    constant BatchedPagedAttentionParams &p,
    threadgroup A5Nax8SgTgStorage<R_BLK> &tg_mem,
    uint lane,
    uint sg,
    uint3 tg) {
  const uint slot = tg.z;
  if (slot >= p.batch_size || p.key_value_heads == 0u) {
    return;
  }
  const uint slot_tokens = p.widths[slot];
  if (slot_tokens == 0u) {
    return;
  }
  const uint row_off = p.row_offsets[slot];
  const uint split = tg.x;
  const uint kvh = tg.y % p.key_value_heads;
  const uint rblk = tg.y / p.key_value_heads;
  if (rblk >= p.n_rblks) {
    return;
  }
  device const uint *slot_pt =
      select_pt8(slot, pt0, pt1, pt2, pt3, pt4, pt5, pt6, pt7);
  const ulong slot_q_stride =
      ulong(p.key_value_heads) * 2ul * ulong(p.r_stride);
  a5_nax_8sg_core<R_BLK, HasCausalPos>(
      q_half + ulong(slot) * slot_q_stride * 128ul,
      q_sum + ulong(slot) * slot_q_stride,
      cache_key, cache_value,
      partial_max, partial_sum, partial_output_half,
      slot_pt, positions,
      p.query_heads, p.key_value_heads, slot_tokens, p.page_tokens,
      p.split_count, p.split_tokens, p.r_stride, split, kvh, rblk, row_off,
      tg_mem, lane, sg);
}

// ============================================================================
// Register-resident Frag16x16 helpers for c5_aff4_frag64_bfp Flash-Prefill
// (41.1 TFLOP/s, max_err = 0.001953, 0 alloca, exact Law #1 nibble unpack)
// ============================================================================
struct Frag16x16Aff4 {
  static constexpr constant short kElemsPerFrag = 8;
  static constexpr constant short kElemRows = 2;
  static constexpr constant short kElemCols = 4;
  static constexpr constant short kElemRowsJump = 8;

  template <typename U>
  using frag_t = vec<U, kElemsPerFrag>;

  AFFINE4_ALWAYS_INLINE
  static inline short2 get_coord(ushort simd_lane_id) {
    const short qid = short(simd_lane_id >> 2u);
    const short fm = (qid & 4) | short((simd_lane_id >> 1u) & 3u);
    const short fn = ((qid & 2) | short(simd_lane_id & 1u)) * 4;
    return short2(fn, fm);
  }

  AFFINE4_ALWAYS_INLINE
  static inline bfloat4 clean_bf4(bfloat4 v) {
    // Fast-math-safe BF16 NaN sanitize via integer bit test (never folded away).
    const ushort4 bits = as_type<ushort4>(v);
    return select(v, bfloat4(bfloat(0.0f)),
                  (bits & ushort4(0x7fffu)) > ushort4(0x7f80u));
  }

  AFFINE4_ALWAYS_INLINE
  static inline void load_bf4(thread frag_t<bfloat> &dst,
                              device const bfloat *src, ulong row_stride,
                              short off_c, short2 sc) {
    const device bfloat *p0 =
        src + ulong(sc.y) * row_stride + ulong(off_c + sc.x);
    const device bfloat *p1 = p0 + ulong(kElemRowsJump) * row_stride;
    const bfloat4 v0 = *reinterpret_cast<device const bfloat4 *>(p0);
    const bfloat4 v1 = *reinterpret_cast<device const bfloat4 *>(p1);
    dst = frag_t<bfloat>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
  }

  AFFINE4_ALWAYS_INLINE
  static inline void load_rows_clean_bf4(thread frag_t<bfloat> &dst,
                                         device const bfloat *src,
                                         ulong row_stride, short lim_rows,
                                         short off_c, short2 sc) {
    const device bfloat *p0 =
        src + ulong(sc.y) * row_stride + ulong(off_c + sc.x);
    const bfloat4 v0 =
        (sc.y < lim_rows)
            ? clean_bf4(*reinterpret_cast<device const bfloat4 *>(p0))
            : bfloat4(bfloat(0.0f));
    const bfloat4 v1 =
        (short(sc.y + kElemRowsJump) < lim_rows)
            ? clean_bf4(*reinterpret_cast<device const bfloat4 *>(
                  p0 + ulong(kElemRowsJump) * row_stride))
            : bfloat4(bfloat(0.0f));
    dst = frag_t<bfloat>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
  }

  AFFINE4_ALWAYS_INLINE
  static inline void load_h4(thread frag_t<half> &dst,
                             device const bfloat *src, ulong row_stride,
                             short off_c, short2 sc) {
    const device bfloat *p0 =
        src + ulong(sc.y) * row_stride + ulong(off_c + sc.x);
    const device bfloat *p1 = p0 + ulong(kElemRowsJump) * row_stride;
    const half4 v0 = half4(float4(*reinterpret_cast<device const bfloat4 *>(p0)));
    const half4 v1 = half4(float4(*reinterpret_cast<device const bfloat4 *>(p1)));
    dst = frag_t<half>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
  }

  AFFINE4_ALWAYS_INLINE
  static inline void load_rows_clean_h4(thread frag_t<half> &dst,
                                        device const bfloat *src,
                                        ulong row_stride, short lim_rows,
                                        short off_c, short2 sc) {
    const device bfloat *p0 =
        src + ulong(sc.y) * row_stride + ulong(off_c + sc.x);
    const half4 v0 =
        (sc.y < lim_rows)
            ? half4(float4(clean_bf4(*reinterpret_cast<device const bfloat4 *>(p0))))
            : half4(0.0h);
    const half4 v1 =
        (short(sc.y + kElemRowsJump) < lim_rows)
            ? half4(float4(clean_bf4(*reinterpret_cast<device const bfloat4 *>(
                  p0 + ulong(kElemRowsJump) * row_stride))))
            : half4(0.0h);
    dst = frag_t<half>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
  }

  // Exact Law #1 affine4 unpack: half4(ushort4(...)) + fma(q_h4, s, z) -> half4
  // Pre-indexed row pointers avoid repeated r*32 + sn_u16 ALU across d=0..7!
  AFFINE4_ALWAYS_INLINE
  static inline frag_t<half> dequant_ptr_h(device const ushort *p0,
                                           device const ushort *p1, half s0,
                                           half z0, half s1, half z1,
                                           uint col_off) {
    const ushort pk0 = p0[col_off];
    const ushort pk1 = p1[col_off];
    const half4 q0 = half4(ushort4(pk0 & 0xFu, (pk0 >> 4u) & 0xFu,
                                   (pk0 >> 8u) & 0xFu, pk0 >> 12u));
    const half4 q1 = half4(ushort4(pk1 & 0xFu, (pk1 >> 4u) & 0xFu,
                                   (pk1 >> 8u) & 0xFu, pk1 >> 12u));
    const half4 v0 = fma(q0, half4(s0), half4(z0));
    const half4 v1 = fma(q1, half4(s1), half4(z1));
    return frag_t<half>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
  }

  template <bool TransposeB>
  AFFINE4_ALWAYS_INLINE
  static inline void mma_1x2_f16(thread frag_t<float> &c0,
                                 thread frag_t<float> &c1,
                                 const thread frag_t<half> &a,
                                 const thread frag_t<half> &b0,
                                 const thread frag_t<half> &b1) {
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, TransposeB, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a =
        op.template get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b =
        op.template get_right_input_cooperative_tensor<half, half, float>();
    auto ct_c = op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(ct_a)>,
        remove_addrspace_t<decltype(ct_b)>, float>();
    AFFINE4_UNROLL
    for (short i = 0; i < kElemsPerFrag; ++i) {
      ct_a[i] = a[i];
      ct_b[i] = b0[i];
      ct_b[kElemsPerFrag + i] = b1[i];
      ct_c[i] = c0[i];
      ct_c[kElemsPerFrag + i] = c1[i];
    }
    op.run(ct_a, ct_b, ct_c);
    AFFINE4_UNROLL
    for (short i = 0; i < kElemsPerFrag; ++i) {
      c0[i] = ct_c[i];
      c1[i] = ct_c[kElemsPerFrag + i];
    }
  }

  AFFINE4_ALWAYS_INLINE
  static inline void store_bf4(const thread frag_t<float> &src,
                               device bfloat *dst, ulong row_stride,
                               short off_c, short2 sc) {
    device bfloat *p0 = dst + ulong(sc.y) * row_stride + ulong(off_c + sc.x);
    device bfloat *p1 = p0 + ulong(kElemRowsJump) * row_stride;
    *reinterpret_cast<device bfloat4 *>(p0) =
        bfloat4(float4(src[0], src[1], src[2], src[3]));
    *reinterpret_cast<device bfloat4 *>(p1) =
        bfloat4(float4(src[4], src[5], src[6], src[7]));
  }

  AFFINE4_ALWAYS_INLINE
  static inline void store_rows_bf4(const thread frag_t<float> &src,
                                    device bfloat *dst, ulong row_stride,
                                    short lim_rows, short off_c, short2 sc) {
    device bfloat *p0 = dst + ulong(sc.y) * row_stride + ulong(off_c + sc.x);
    if (sc.y < lim_rows) {
      *reinterpret_cast<device bfloat4 *>(p0) =
          bfloat4(float4(src[0], src[1], src[2], src[3]));
    }
    if (short(sc.y + kElemRowsJump) < lim_rows) {
      *reinterpret_cast<device bfloat4 *>(p0 + ulong(kElemRowsJump) * row_stride) =
          bfloat4(float4(src[4], src[5], src[6], src[7]));
    }
  }
};

// ============================================================================
// Preserved compatibility helpers for !split (small T) and HD == 128 split
// (fast-math-safe: uses kNegInf instead of -INFINITY)
// ============================================================================
template <uint HeadDim, uint Groups>
AFFINE4_ALWAYS_INLINE
inline void load_q_and_foscar_sums(
    device const bfloat *query, device const uint *positions, uint tokens,
    uint query_heads, uint key_value_heads, uint query_token_stride,
    uint query_head_stride, uint t_base, uint bq, uint kvh,
    threadgroup half *tg_q, threadgroup float *tg_q_sum,
    threadgroup uint *tg_row_ctx, thread uint &out_active_rows,
    thread uint &out_max_ctx, uint lane, uint sg);

// Zero-spill pure-FP32 SIMD compatibility engine for !split (small T) and HD == 128 split:
// Each SIMDgroup owns 128 dims (32 lanes x 4 dims = 1 ushort of 4 affine4 nibbles).
// 0 cooperative_tensor allocas, <= 64 B TG SRAM, ~35 GPRs, 0 B spills on Apple9 & Apple10!
template <uint HeadDim, uint Groups, bool EmitSplit>
AFFINE4_ALWAYS_INLINE
inline void run_affine4_compat_core(
    device const bfloat *query,
    device const bfloat *gate,
    device const uchar *cache_key,
    device const uchar *cache_value,
    device bfloat *output,
    device float *partial_max,
    device float *partial_sum,
    device float *partial_output,
    device const uint *page_table,
    device const uint *positions,
    uint query_heads,
    uint key_value_heads,
    uint tokens,
    uint page_tokens,
    uint query_token_stride,
    uint query_head_stride,
    uint gate_token_stride,
    uint gate_head_stride,
    uint split_count,
    uint split_tokens,
    uint split,
    uint t_base,
    uint bq,
    uint kvh,
    threadgroup float *tg_dot,
    uint lane,
    uint sg) {
  const uint repeat = query_heads / key_value_heads;
  const uint active_q_tokens =
      (t_base < tokens) ? min(bq, tokens - t_base) : 0u;
  const uint active_rows = active_q_tokens * repeat;
  if (active_rows == 0u) {
    return;
  }

  const uint page_bytes_u32 =
      uint(page_byte_stride(page_tokens, key_value_heads, HeadDim));
  const uint head_code_bytes_u32 = page_tokens * (HeadDim / 2u);
  const uint all_codes_bytes_u32 = key_value_heads * head_code_bytes_u32;
  const uint pages_per_split =
      EmitSplit ? (split_tokens / page_tokens) : 0x7fffffffu;
  const float attn_scale = rsqrt(float(HeadDim));
  const uint d_base = sg * 128u + lane * 4u;

  for (uint r = 0u; r < active_rows; ++r) {
    const uint tok = t_base + (r / repeat);
    const uint qh = kvh * repeat + (r % repeat);
    const uint row_ctx = positions[tok] + 1u;
    const uint total_pages = (row_ctx + page_tokens - 1u) / page_tokens;
    const uint start_page = EmitSplit ? (split * pages_per_split) : 0u;
    const uint end_page =
        EmitSplit ? min(total_pages, start_page + pages_per_split) : total_pages;

    if (start_page >= end_page || row_ctx == 0u) {
      if constexpr (EmitSplit) {
        if (sg == 0u && lane == 0u) {
          const ulong record =
              (ulong(tok) * query_heads + qh) * split_count + split;
          partial_max[record] = kNegInf;
          partial_sum[record] = 0.0f;
        }
      } else {
        device bfloat4 *out4 = reinterpret_cast<device bfloat4 *>(
            output + (ulong(tok) * query_heads + qh) * HeadDim + d_base);
        *out4 = bfloat4(bfloat(0.0f));
      }
      continue;
    }

    const float4 qv = float4(*reinterpret_cast<device const bfloat4 *>(
        query + ulong(tok) * query_token_stride +
        ulong(qh) * query_head_stride + d_base));

    float m_run = kNegInf;
    float l_run = 0.0f;
    float4 o_acc(0.0f);

    for (uint page = start_page; page < end_page; ++page) {
      const uint p_start = page * page_tokens;
      const uint row_valid =
          (row_ctx > p_start) ? min(page_tokens, row_ctx - p_start) : 0u;
      if (row_valid == 0u) {
        break;
      }
      const uint phys_page = page_table[page];
      device const uchar *k_page_ptr =
          cache_key + ulong(phys_page) * ulong(page_bytes_u32);
      device const ushort *k_codes_g = reinterpret_cast<device const ushort *>(
          k_page_ptr + ulong(kvh * head_code_bytes_u32) +
          ulong(sg) * (ulong(page_tokens) * 64ul));
      device const KvAffine4VecMeta *k_meta =
          reinterpret_cast<device const KvAffine4VecMeta *>(
              k_page_ptr + ulong(all_codes_bytes_u32)) +
          ulong(kvh) * page_tokens;

      device const uchar *v_page_ptr =
          cache_value + ulong(phys_page) * ulong(page_bytes_u32);
      device const ushort *v_codes_g = reinterpret_cast<device const ushort *>(
          v_page_ptr + ulong(kvh * head_code_bytes_u32) +
          ulong(sg) * (ulong(page_tokens) * 64ul));
      device const KvAffine4VecMeta *v_meta =
          reinterpret_cast<device const KvAffine4VecMeta *>(
              v_page_ptr + ulong(all_codes_bytes_u32)) +
          ulong(kvh) * page_tokens;

      for (uint c = 0u; c < row_valid; ++c) {
        const ushort kpk = k_codes_g[c * 32u + lane];
        const float4 kq = float4(
            float(kpk & 0xFu), float((kpk >> 4u) & 0xFu),
            float((kpk >> 8u) & 0xFu), float(kpk >> 12u));
        const float ks = float(k_meta[c].scale[sg]);
        const float kz = float(k_meta[c].zero[sg]);
        const float4 kv = fma(kq, float4(ks), float4(kz));
        float dot_val = simd_sum(dot(qv, kv));
        if constexpr (Groups == 2u) {
          if (lane == 0u) {
            tg_dot[sg] = dot_val;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          dot_val = tg_dot[0] + tg_dot[1];
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float s = dot_val * attn_scale;
        const float new_m = max(m_run, s);
        const float rescale =
            (m_run <= kNegInfHalf) ? 0.0f : exp(m_run - new_m);
        const float p_val = exp(s - new_m);
        m_run = new_m;
        l_run = fma(l_run, rescale, p_val);

        const ushort vpk = v_codes_g[c * 32u + lane];
        const float4 vq = float4(
            float(vpk & 0xFu), float((vpk >> 4u) & 0xFu),
            float((vpk >> 8u) & 0xFu), float(vpk >> 12u));
        const float vs = float(v_meta[c].scale[sg]);
        const float vz = float(v_meta[c].zero[sg]);
        const float4 vv = fma(vq, float4(vs), float4(vz));
        o_acc = fma(o_acc, float4(rescale), vv * p_val);
      }
    }

    if constexpr (EmitSplit) {
      const ulong record =
          (ulong(tok) * query_heads + qh) * split_count + split;
      if (sg == 0u && lane == 0u) {
        partial_max[record] = m_run;
        partial_sum[record] = l_run;
      }
      *reinterpret_cast<device float4 *>(
          partial_output + record * HeadDim + d_base) = o_acc;
    } else {
      const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
      float4 norm_o = o_acc * inv_l;
      if (gate_head_stride != 0u) {
        const float4 g_val = float4(*reinterpret_cast<device const bfloat4 *>(
            gate + ulong(tok) * gate_token_stride +
            ulong(qh) * gate_head_stride + d_base));
        norm_o /= (float4(1.0f) + exp(-g_val));
      }
      *reinterpret_cast<device bfloat4 *>(
          output + (ulong(tok) * query_heads + qh) * HeadDim + d_base) =
          bfloat4(norm_o);
    }
  }
}

template <uint HeadDim, uint Groups>
AFFINE4_ALWAYS_INLINE
inline void load_q_and_foscar_sums(
    device const bfloat *query,
    device const uint *positions,
    uint tokens,
    uint query_heads,
    uint key_value_heads,
    uint query_token_stride,
    uint query_head_stride,
    uint t_base,
    uint bq,
    uint kvh,
    threadgroup half *tg_q,
    threadgroup float *tg_q_sum,
    threadgroup uint *tg_row_ctx,
    thread uint &out_active_rows,
    thread uint &out_max_ctx,
    uint lane,
    uint sg) {
  const uint repeat = query_heads / key_value_heads;
  const uint active_q_tokens =
      (t_base < tokens) ? min(bq, tokens - t_base) : 0u;
  const uint active_rows = active_q_tokens * repeat;
  out_active_rows = active_rows;

  const uint flat_tid = sg * 32u + lane;
  const uint total_threads = Groups * 32u;

  for (uint r = flat_tid; r < 16u; r += total_threads) {
    if (r < active_rows) {
      const uint tok = t_base + (r / repeat);
      tg_row_ctx[r] = positions[tok] + 1u;
    } else {
      tg_row_ctx[r] = 0u;
    }
  }

  if (sg < Groups) {
    threadgroup half *q_slice = tg_q + sg * (16u * 128u);
    threadgroup float *q_sum_slice = tg_q_sum + sg * 16u;
    for (uint r = 0u; r < 16u; ++r) {
      if (r < active_rows) {
        const uint tok = t_base + (r / repeat);
        const uint qh = kvh * repeat + (r % repeat);
        device const bfloat4 *q4 = reinterpret_cast<device const bfloat4 *>(
            query + ulong(tok) * query_token_stride +
            ulong(qh) * query_head_stride + sg * 128u);
        const float4 qv = float4(q4[lane]);
        const half4 qh4 = half4(qv);
        reinterpret_cast<threadgroup half4 *>(q_slice + r * 128u)[lane] = qh4;
        const float4 qf = float4(qh4);
        const float s = simd_sum((qf.x + qf.y) + (qf.z + qf.w));
        if (lane == 0u) {
          q_sum_slice[r] = s;
        }
      } else {
        reinterpret_cast<threadgroup half4 *>(q_slice + r * 128u)[lane] =
            half4(0.0h);
        if (lane == 0u) {
          q_sum_slice[r] = 0.0f;
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint max_ctx = 0u;
  for (uint r = 0u; r < active_rows; ++r) {
    max_ctx = max(max_ctx, tg_row_ctx[r]);
  }
  out_max_ctx = max_ctx;
}

template <bool PackQHalf, bool UseYarn = false>
AFFINE4_ALWAYS_INLINE
inline void qk_norm_rope_kv_append_affine4_impl(
    device bfloat *query,
    device bfloat *key,
    device const bfloat *value,
    device const bfloat *query_norm,
    device const bfloat *key_norm,
    device uchar *cache_key,
    device uchar *cache_value,
    device const uint *page_table,
    device const uint *rope_positions,
    device const uint *active_kv_positions,
    device half *q_half,
    device float *q_sum,
    device const uchar *rope_yarn_table,
    constant AttentionPostprocessParams &params,
    threadgroup bfloat *tg_vec,
    uint lane,
    uint3 tg_position) {
  const uint heads_per_token = params.query_heads + params.key_value_heads;
  const uint logical_head = tg_position.y;
  const uint token = logical_head / heads_per_token;
  if (token >= params.tokens ||
      (params.head_dim != 256u && params.head_dim != 128u)) {
    return;
  }
  const uint local_head = logical_head - token * heads_per_token;
  const bool is_query = local_head < params.query_heads;
  const uint head = is_query ? local_head : (local_head - params.query_heads);
  device bfloat *row =
      is_query ? query + ulong(token) * params.query_token_stride +
                     ulong(head) * params.query_head_stride
               : key + ulong(token) * params.key_token_stride +
                     ulong(head) * params.key_head_stride;
  device const bfloat *norm = is_query ? query_norm : key_norm;
  const bool has_qk_norm = (params.epsilon >= 0.0f);
  const float q_scale =
      (UseYarn && is_query) ? rope_yarn_query_scale(rope_yarn_table) : 1.0f;

  float inverse_rms = 1.0f;
  if (has_qk_norm) {
    float square_sum = 0.0f;
    for (uint column = lane; column < params.head_dim; column += 32u) {
      const float val = float(row[column]);
      square_sum = fma(val, val, square_sum);
    }
    // Use precise:: math so fused output matches attention_exact to 0 ULP!
    inverse_rms = precise::rsqrt(
        precise::divide(simd_sum(square_sum), float(params.head_dim)) +
        params.epsilon);
    if constexpr (UseYarn) {
      if (q_scale != 1.0f) {
        inverse_rms *= q_scale;
      }
    }
  } else if constexpr (UseYarn) {
    inverse_rms = q_scale;
  }
  const uint half_rotary = params.rotary_dim / 2u;
  const uint rope_pos = rope_positions[token];
  const float position = float(rope_pos);

  for (uint pair = lane; pair < half_rotary; pair += 32u) {
    const uint first_index = pair;
    const uint second_index = pair + half_rotary;
    const float first_scale =
        has_qk_norm ? (float(norm[first_index]) + params.weight_offset) : 1.0f;
    const float second_scale =
        has_qk_norm ? (float(norm[second_index]) + params.weight_offset) : 1.0f;
    const float first = float(row[first_index]) * inverse_rms * first_scale;
    const float second = float(row[second_index]) * inverse_rms * second_scale;
    float cosine = 1.0f;
    float sine = 0.0f;
    if constexpr (UseYarn) {
      rope_yarn_pair_sincos(rope_yarn_table, rope_pos, pair, params.rotary_dim,
                            params.theta, /*use_precise_legacy=*/true, cosine,
                            sine);
    } else {
      const float exponent =
          precise::divide(float(2u * pair), float(params.rotary_dim));
      const float angle =
          precise::divide(position, precise::pow(params.theta, exponent));
      cosine = precise::cos(angle);
      sine = precise::sin(angle);
    }
    const bfloat o0 = bfloat(fma(-second, sine, first * cosine));
    const bfloat o1 = bfloat(fma(first, sine, second * cosine));
    row[first_index] = o0;
    row[second_index] = o1;
    if constexpr (PackQHalf) {
      tg_vec[first_index] = o0;
      tg_vec[second_index] = o1;
    } else if (!is_query) {
      tg_vec[first_index] = o0;
      tg_vec[second_index] = o1;
    }
  }
  for (uint column = params.rotary_dim + lane; column < params.head_dim;
       column += 32u) {
    const bfloat normed =
        has_qk_norm ? bfloat(float(row[column]) * inverse_rms *
                             (float(norm[column]) + params.weight_offset))
                    : ((UseYarn && q_scale != 1.0f)
                           ? bfloat(float(row[column]) * q_scale)
                           : row[column]);
    row[column] = normed;
    if constexpr (PackQHalf) {
      tg_vec[column] = normed;
    } else if (!is_query) {
      tg_vec[column] = normed;
    }
  }

  if (is_query) {
    if constexpr (PackQHalf) {
      // HD == 256 split-KV: pack [KVH, 2, r_stride, 128] half + q_sum inline!
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const uint repeat = params.query_heads / params.key_value_heads;
      const uint kvh = head / repeat;
      const uint q_in_group = head - kvh * repeat;
      const uint r = token * repeat + q_in_group;
      const uint active_rows = params.tokens * repeat;
      const uint r_stride = ((active_rows + 15u) / 16u) * 16u;
      AFFINE4_UNROLL
      for (uint g = 0u; g < 2u; ++g) {
        threadgroup const bfloat4 *q4 =
            reinterpret_cast<threadgroup const bfloat4 *>(tg_vec + g * 128u);
        const half4 qh4 = half4(float4(q4[lane]));
        const ulong base_row = (ulong(kvh) * 2ul + g) * ulong(r_stride) + r;
        reinterpret_cast<device half4 *>(q_half + base_row * 128ul)[lane] = qh4;
        const float4 qf = float4(qh4);
        const float s = simd_sum((qf.x + qf.y) + (qf.z + qf.w));
        if (lane == 0u) {
          q_sum[base_row] = s;
        }
        // Row 0 of each KV group zeroes 16-row alignment padding [active_rows..r_stride-1].
        if (r == 0u) {
          for (uint rr = active_rows; rr < r_stride; ++rr) {
            const ulong pad_row = (ulong(kvh) * 2ul + g) * ulong(r_stride) + rr;
            reinterpret_cast<device half4 *>(q_half + pad_row * 128ul)[lane] =
                half4(0.0h);
            if (lane == 0u) {
              q_sum[pad_row] = 0.0f;
            }
          }
        }
      }
    }
  } else {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint kPageTokens = 64u;
    const uint kv_pos = active_kv_positions[token];
    const uint logical_page = kv_pos >> 6u;
    const uint within = kv_pos & 63u;
    const uint phys_page = page_table[logical_page];
    const ulong page_bytes =
        page_byte_stride(kPageTokens, params.key_value_heads, params.head_dim);
    const ulong head_code_bytes =
        ulong(kPageTokens) * ulong(params.head_dim / 2u);
    const ulong all_codes_bytes =
        ulong(params.key_value_heads) * head_code_bytes;

    device uchar *k_page = cache_key + ulong(phys_page) * page_bytes;
    device uchar *v_page = cache_value + ulong(phys_page) * page_bytes;
    const ulong kv_width = ulong(params.key_value_heads) * params.head_dim;
    device const bfloat *v_src =
        value + ulong(token) * kv_width + ulong(head) * params.head_dim;

    quantize_vec_g128_tg(
        tg_vec, k_page + ulong(head) * head_code_bytes,
        reinterpret_cast<device KvAffine4VecMeta *>(k_page + all_codes_bytes) +
            ulong(head) * kPageTokens,
        kPageTokens, within, params.head_dim, lane);
    quantize_vec_g128_device(
        v_src, v_page + ulong(head) * head_code_bytes,
        reinterpret_cast<device KvAffine4VecMeta *>(v_page + all_codes_bytes) +
            ulong(head) * kPageTokens,
        kPageTokens, within, params.head_dim, lane);
  }
}

template <bool PackQHalf, bool UseYarn = false>
AFFINE4_ALWAYS_INLINE
inline void qk_norm_rope_kv_append_batched_affine4_impl(
    device bfloat *query,
    device bfloat *key,
    device const bfloat *value,
    device const bfloat *query_norm,
    device const bfloat *key_norm,
    device uchar *cache_key,
    device uchar *cache_value,
    device const uint *rope_positions,
    device const uint *active_kv_positions,
    device const uint *pt0, device const uint *pt1,
    device const uint *pt2, device const uint *pt3,
    device const uint *pt4, device const uint *pt5,
    device const uint *pt6, device const uint *pt7,
    device half *q_half,
    device float *q_sum,
    device const uchar *rope_yarn_table,
    constant BatchedAttentionPostprocessParams &params,
    threadgroup bfloat *tg_vec,
    uint lane,
    uint3 tg_position) {
  const uint heads_per_token = params.query_heads + params.key_value_heads;
  const uint logical_head = tg_position.y;
  const uint token = logical_head / heads_per_token;
  if (token >= params.total_tokens ||
      (params.head_dim != 256u && params.head_dim != 128u)) {
    return;
  }
  const uint local_head = logical_head - token * heads_per_token;
  const bool is_query = local_head < params.query_heads;
  const uint head = is_query ? local_head : (local_head - params.query_heads);
  device bfloat *row =
      is_query ? query + ulong(token) * params.query_token_stride +
                     ulong(head) * params.query_head_stride
               : key + ulong(token) * params.key_token_stride +
                     ulong(head) * params.key_head_stride;
  device const bfloat *norm = is_query ? query_norm : key_norm;
  const bool has_qk_norm = (params.epsilon >= 0.0f);

  uint slot = 0u;
  if (UseYarn || PackQHalf || !is_query) {
    for (uint s = 0u; s < params.batch_size; ++s) {
      if (token >= params.row_offsets[s] &&
          token < params.row_offsets[s] + params.widths[s]) {
        slot = s;
        break;
      }
    }
  }
  device const uchar *slot_yarn_table =
      UseYarn ? rope_yarn_select_table(rope_yarn_table, slot) : nullptr;
  const float q_scale =
      (UseYarn && is_query) ? rope_yarn_query_scale(slot_yarn_table) : 1.0f;

  float inverse_rms = 1.0f;
  if (has_qk_norm) {
    float square_sum = 0.0f;
    for (uint column = lane; column < params.head_dim; column += 32u) {
      const float val = float(row[column]);
      square_sum = fma(val, val, square_sum);
    }
    // Use precise:: math so fused output matches attention_exact to 0 ULP!
    inverse_rms = precise::rsqrt(
        precise::divide(simd_sum(square_sum), float(params.head_dim)) +
        params.epsilon);
    if constexpr (UseYarn) {
      if (q_scale != 1.0f) {
        inverse_rms *= q_scale;
      }
    }
  } else if constexpr (UseYarn) {
    inverse_rms = q_scale;
  }
  const uint half_rotary = params.rotary_dim / 2u;
  const uint rope_pos = rope_positions[token];
  const float position = float(rope_pos);

  for (uint pair = lane; pair < half_rotary; pair += 32u) {
    const uint first_index = pair;
    const uint second_index = pair + half_rotary;
    const float first_scale =
        has_qk_norm ? (float(norm[first_index]) + params.weight_offset) : 1.0f;
    const float second_scale =
        has_qk_norm ? (float(norm[second_index]) + params.weight_offset) : 1.0f;
    const float first = float(row[first_index]) * inverse_rms * first_scale;
    const float second = float(row[second_index]) * inverse_rms * second_scale;
    float cosine = 1.0f;
    float sine = 0.0f;
    if constexpr (UseYarn) {
      rope_yarn_pair_sincos(slot_yarn_table, rope_pos, pair, params.rotary_dim,
                            params.theta, /*use_precise_legacy=*/true, cosine,
                            sine);
    } else {
      const float exponent =
          precise::divide(float(2u * pair), float(params.rotary_dim));
      const float angle =
          precise::divide(position, precise::pow(params.theta, exponent));
      cosine = precise::cos(angle);
      sine = precise::sin(angle);
    }
    const bfloat o0 = bfloat(fma(-second, sine, first * cosine));
    const bfloat o1 = bfloat(fma(first, sine, second * cosine));
    row[first_index] = o0;
    row[second_index] = o1;
    if constexpr (PackQHalf) {
      tg_vec[first_index] = o0;
      tg_vec[second_index] = o1;
    } else if (!is_query) {
      tg_vec[first_index] = o0;
      tg_vec[second_index] = o1;
    }
  }
  for (uint column = params.rotary_dim + lane; column < params.head_dim;
       column += 32u) {
    const bfloat normed =
        has_qk_norm ? bfloat(float(row[column]) * inverse_rms *
                             (float(norm[column]) + params.weight_offset))
                    : ((UseYarn && q_scale != 1.0f)
                           ? bfloat(float(row[column]) * q_scale)
                           : row[column]);
    row[column] = normed;
    if constexpr (PackQHalf) {
      tg_vec[column] = normed;
    } else if (!is_query) {
      tg_vec[column] = normed;
    }
  }

  if (is_query) {
    if constexpr (PackQHalf) {
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const uint repeat = params.query_heads / params.key_value_heads;
      const uint kvh = head / repeat;
      const uint q_in_group = head - kvh * repeat;
      const uint local_tok = token - params.row_offsets[slot];
      const uint r = local_tok * repeat + q_in_group;
      const uint r_stride = params.r_stride;
      const ulong slot_base =
          ulong(slot) * ulong(params.key_value_heads) * 2ul * ulong(r_stride);
      AFFINE4_UNROLL
      for (uint g = 0u; g < 2u; ++g) {
        threadgroup const bfloat4 *q4 =
            reinterpret_cast<threadgroup const bfloat4 *>(tg_vec + g * 128u);
        const half4 qh4 = half4(float4(q4[lane]));
        const ulong base_row = slot_base + (ulong(kvh) * 2ul + g) * r_stride + r;
        reinterpret_cast<device half4 *>(q_half + base_row * 128ul)[lane] = qh4;
        const float4 qf = float4(qh4);
        const float s = simd_sum((qf.x + qf.y) + (qf.z + qf.w));
        if (lane == 0u) {
          q_sum[base_row] = s;
        }
        if (r == 0u) {
          const uint active_rows = params.widths[slot] * repeat;
          const uint pad_end = min(r_stride, (active_rows + 15u) & ~15u);
          for (uint rr = active_rows; rr < pad_end; ++rr) {
            const ulong pad_row =
                slot_base + (ulong(kvh) * 2ul + g) * r_stride + rr;
            reinterpret_cast<device half4 *>(q_half + pad_row * 128ul)[lane] =
                half4(0.0h);
            if (lane == 0u) {
              q_sum[pad_row] = 0.0f;
            }
          }
        }
      }
    }
  } else {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint kPageTokens = 64u;
    device const uint *page_table =
        select_pt8(slot, pt0, pt1, pt2, pt3, pt4, pt5, pt6, pt7);
    const uint kv_pos = active_kv_positions[token];
    const uint logical_page = kv_pos >> 6u;
    const uint within = kv_pos & 63u;
    const uint phys_page = page_table[logical_page];
    const ulong page_bytes =
        page_byte_stride(kPageTokens, params.key_value_heads, params.head_dim);
    const ulong head_code_bytes =
        ulong(kPageTokens) * ulong(params.head_dim / 2u);
    const ulong all_codes_bytes =
        ulong(params.key_value_heads) * head_code_bytes;

    device uchar *k_page = cache_key + ulong(phys_page) * page_bytes;
    device uchar *v_page = cache_value + ulong(phys_page) * page_bytes;
    device const bfloat *v_src = value +
                                 ulong(token) * params.value_token_stride +
                                 ulong(head) * params.head_dim;

    quantize_vec_g128_tg(
        tg_vec, k_page + ulong(head) * head_code_bytes,
        reinterpret_cast<device KvAffine4VecMeta *>(k_page + all_codes_bytes) +
            ulong(head) * kPageTokens,
        kPageTokens, within, params.head_dim, lane);
    quantize_vec_g128_device(
        v_src, v_page + ulong(head) * head_code_bytes,
        reinterpret_cast<device KvAffine4VecMeta *>(v_page + all_codes_bytes) +
            ulong(head) * kPageTokens,
        kPageTokens, within, params.head_dim, lane);
  }
}

} // namespace affine4_kv

// ============================================================================
// 1. Lean Affine4Group128 Paged KV Append (0 alloca, dead subband scan deleted)
// Launch: grid = {32, tokens * key_value_heads}, tptg = {32}
// ============================================================================
kernel void omlx_m5_paged_kv_append_affine4_g128(
    device const bfloat *key [[buffer(0)]],
    device const bfloat *value [[buffer(1)]],
    device uchar *cache_key [[buffer(2)]],
    device uchar *cache_value [[buffer(3)]],
    device const uint *page_table [[buffer(4)]],
    constant PagedAttentionParams &params [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint kvh = tg.y % params.key_value_heads;
  const uint token = tg.y / params.key_value_heads;
  if (token >= params.tokens ||
      (params.head_dim != 256u && params.head_dim != 128u)) {
    return;
  }

  const uint logical = params.cache_start + token;
  const uint logical_page = logical / params.page_tokens;
  const uint within = logical - logical_page * params.page_tokens;
  const uint phys_page = page_table[logical_page];

  const ulong page_bytes = affine4_kv::page_byte_stride(
      params.page_tokens, params.key_value_heads, params.head_dim);
  const ulong head_code_bytes =
      ulong(params.page_tokens) * ulong(params.head_dim / 2u);
  const ulong all_codes_bytes = ulong(params.key_value_heads) * head_code_bytes;

  device uchar *k_page = cache_key + ulong(phys_page) * page_bytes;
  device uchar *v_page = cache_value + ulong(phys_page) * page_bytes;

  device const bfloat *k_src = key + ulong(token) * params.key_token_stride +
                               ulong(kvh) * params.head_dim;
  device const bfloat *v_src = value + ulong(token) * params.value_token_stride +
                               ulong(kvh) * params.head_dim;

  affine4_kv::quantize_vec_g128_device(
      k_src, k_page + ulong(kvh) * head_code_bytes,
      reinterpret_cast<device KvAffine4VecMeta *>(k_page + all_codes_bytes) +
          ulong(kvh) * params.page_tokens,
      params.page_tokens, within, params.head_dim, lane);

  affine4_kv::quantize_vec_g128_device(
      v_src, v_page + ulong(kvh) * head_code_bytes,
      reinterpret_cast<device KvAffine4VecMeta *>(v_page + all_codes_bytes) +
          ulong(kvh) * params.page_tokens,
      params.page_tokens, within, params.head_dim, lane);
}

// Fused 0-ULP QK-Norm + RoPE + Lean Affine4Group128 KV-Append (page_tokens=64).
// Launch: grid = {32, tokens * (query_heads + key_value_heads)}, tptg = {32}
kernel void omlx_m5_attention_qk_norm_rope_kv_append_affine4_g128(
    device bfloat *query [[buffer(0)]],
    device bfloat *key [[buffer(1)]],
    device const bfloat *value [[buffer(2)]],
    device const bfloat *query_norm [[buffer(3)]],
    device const bfloat *key_norm [[buffer(4)]],
    device uchar *cache_key [[buffer(5)]],
    device uchar *cache_value [[buffer(6)]],
    device const uint *page_table [[buffer(7)]],
    device const uint *positions [[buffer(8)]],
    constant AttentionPostprocessParams &params [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup bfloat tg_vec[256];
  affine4_kv::qk_norm_rope_kv_append_affine4_impl<false, false>(
      query, key, value, query_norm, key_norm, cache_key, cache_value,
      page_table, positions, positions, nullptr, nullptr, nullptr, params,
      tg_vec, lane, tg_position);
}

// Decoupled Fused QK-Norm + RoPE (`rope_positions`) + Affine4 KV-Append (`active_kv_positions`).
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_attention_qk_norm_rope_kv_append_affine4_g128_decoupled(
    device bfloat *query [[buffer(0)]],
    device bfloat *key [[buffer(1)]],
    device const bfloat *value [[buffer(2)]],
    device const bfloat *query_norm [[buffer(3)]],
    device const bfloat *key_norm [[buffer(4)]],
    device uchar *cache_key [[buffer(5)]],
    device uchar *cache_value [[buffer(6)]],
    device const uint *page_table [[buffer(7)]],
    device const uint *rope_positions [[buffer(8)]],
    device const uint *active_kv_positions [[buffer(9)]],
    constant AttentionPostprocessParams &params [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup bfloat tg_vec[256];
  affine4_kv::qk_norm_rope_kv_append_affine4_impl<false, false>(
      query, key, value, query_norm, key_norm, cache_key, cache_value,
      page_table, rope_positions, active_kv_positions, nullptr, nullptr,
      nullptr, params, tg_vec, lane, tg_position);
}

// Decoupled + Dynamic/Static YaRN 1M Fused QK-Norm + RoPE + Affine4 KV-Append.
[[max_total_threads_per_threadgroup(32)]]
kernel void
omlx_m5_attention_qk_norm_rope_kv_append_affine4_g128_decoupled_yarn(
    device bfloat *query [[buffer(0)]],
    device bfloat *key [[buffer(1)]],
    device const bfloat *value [[buffer(2)]],
    device const bfloat *query_norm [[buffer(3)]],
    device const bfloat *key_norm [[buffer(4)]],
    device uchar *cache_key [[buffer(5)]],
    device uchar *cache_value [[buffer(6)]],
    device const uint *page_table [[buffer(7)]],
    device const uint *rope_positions [[buffer(8)]],
    device const uint *active_kv_positions [[buffer(9)]],
    device const uchar *rope_yarn_table [[buffer(10)]],
    constant AttentionPostprocessParams &params [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup bfloat tg_vec[256];
  affine4_kv::qk_norm_rope_kv_append_affine4_impl<false, true>(
      query, key, value, query_norm, key_norm, cache_key, cache_value,
      page_table, rope_positions, active_kv_positions, nullptr, nullptr,
      rope_yarn_table, params, tg_vec, lane, tg_position);
}

// Fused T=1 HD=256 QK-Norm + RoPE + Affine4Group128 KV-Append + Q->half FOSCAR pack.
// Eliminates BOTH paged_kv_append AND pack_q dispatches + barriers on T=1 split decode!
kernel void omlx_m5_attention_qk_norm_rope_kv_append_pack_q_affine4_g128(
    device bfloat *query [[buffer(0)]],
    device bfloat *key [[buffer(1)]],
    device const bfloat *value [[buffer(2)]],
    device const bfloat *query_norm [[buffer(3)]],
    device const bfloat *key_norm [[buffer(4)]],
    device uchar *cache_key [[buffer(5)]],
    device uchar *cache_value [[buffer(6)]],
    device const uint *page_table [[buffer(7)]],
    device const uint *positions [[buffer(8)]],
    device half *q_half [[buffer(9)]],
    device float *q_sum [[buffer(10)]],
    constant AttentionPostprocessParams &params [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup bfloat tg_vec[256];
  affine4_kv::qk_norm_rope_kv_append_affine4_impl<true, false>(
      query, key, value, query_norm, key_norm, cache_key, cache_value,
      page_table, positions, positions, q_half, q_sum, nullptr, params, tg_vec,
      lane, tg_position);
}

// Decoupled Fused T=1 HD=256 QK-Norm + RoPE + Affine4 KV-Append + Q->half FOSCAR pack.
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_attention_qk_norm_rope_kv_append_pack_q_affine4_g128_decoupled(
    device bfloat *query [[buffer(0)]],
    device bfloat *key [[buffer(1)]],
    device const bfloat *value [[buffer(2)]],
    device const bfloat *query_norm [[buffer(3)]],
    device const bfloat *key_norm [[buffer(4)]],
    device uchar *cache_key [[buffer(5)]],
    device uchar *cache_value [[buffer(6)]],
    device const uint *page_table [[buffer(7)]],
    device const uint *rope_positions [[buffer(8)]],
    device const uint *active_kv_positions [[buffer(9)]],
    device half *q_half [[buffer(10)]],
    device float *q_sum [[buffer(11)]],
    constant AttentionPostprocessParams &params [[buffer(12)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup bfloat tg_vec[256];
  affine4_kv::qk_norm_rope_kv_append_affine4_impl<true, false>(
      query, key, value, query_norm, key_norm, cache_key, cache_value,
      page_table, rope_positions, active_kv_positions, q_half, q_sum, nullptr,
      params, tg_vec, lane, tg_position);
}

// Decoupled + YaRN Fused T=1 HD=256 QK-Norm + RoPE + Affine4 KV-Append + Q->half pack.
[[max_total_threads_per_threadgroup(32)]]
kernel void
omlx_m5_attention_qk_norm_rope_kv_append_pack_q_affine4_g128_decoupled_yarn(
    device bfloat *query [[buffer(0)]],
    device bfloat *key [[buffer(1)]],
    device const bfloat *value [[buffer(2)]],
    device const bfloat *query_norm [[buffer(3)]],
    device const bfloat *key_norm [[buffer(4)]],
    device uchar *cache_key [[buffer(5)]],
    device uchar *cache_value [[buffer(6)]],
    device const uint *page_table [[buffer(7)]],
    device const uint *rope_positions [[buffer(8)]],
    device const uint *active_kv_positions [[buffer(9)]],
    device half *q_half [[buffer(10)]],
    device float *q_sum [[buffer(11)]],
    device const uchar *rope_yarn_table [[buffer(12)]],
    constant AttentionPostprocessParams &params [[buffer(13)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup bfloat tg_vec[256];
  affine4_kv::qk_norm_rope_kv_append_affine4_impl<true, true>(
      query, key, value, query_norm, key_norm, cache_key, cache_value,
      page_table, rope_positions, active_kv_positions, q_half, q_sum,
      rope_yarn_table, params, tg_vec, lane, tg_position);
}

// Batched B=2..8 Fused 0-ULP QK-Norm + RoPE + Lean Affine4Group128 KV-Append.
// Launch: grid = {32, total_tokens * (query_heads + key_value_heads)}, tptg = {32}
kernel void omlx_m5_attention_qk_norm_rope_kv_append_batched_affine4_g128(
    device bfloat *query [[buffer(0)]],
    device bfloat *key [[buffer(1)]],
    device const bfloat *value [[buffer(2)]],
    device const bfloat *query_norm [[buffer(3)]],
    device const bfloat *key_norm [[buffer(4)]],
    device uchar *cache_key [[buffer(5)]],
    device uchar *cache_value [[buffer(6)]],
    device const uint *positions [[buffer(7)]],
    device const uint *pt0 [[buffer(8)]],
    device const uint *pt1 [[buffer(9)]],
    device const uint *pt2 [[buffer(10)]],
    device const uint *pt3 [[buffer(11)]],
    device const uint *pt4 [[buffer(12)]],
    device const uint *pt5 [[buffer(13)]],
    device const uint *pt6 [[buffer(14)]],
    device const uint *pt7 [[buffer(15)]],
    constant BatchedAttentionPostprocessParams &params [[buffer(16)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup bfloat tg_vec[256];
  affine4_kv::qk_norm_rope_kv_append_batched_affine4_impl<false, false>(
      query, key, value, query_norm, key_norm, cache_key, cache_value,
      positions, positions, pt0, pt1, pt2, pt3, pt4, pt5, pt6, pt7, nullptr,
      nullptr, nullptr, params, tg_vec, lane, tg_position);
}

// Decoupled Batched B=2..8 Fused QK-Norm + RoPE + Affine4 KV-Append.
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_attention_qk_norm_rope_kv_append_batched_affine4_g128_decoupled(
    device bfloat *query [[buffer(0)]],
    device bfloat *key [[buffer(1)]],
    device const bfloat *value [[buffer(2)]],
    device const bfloat *query_norm [[buffer(3)]],
    device const bfloat *key_norm [[buffer(4)]],
    device uchar *cache_key [[buffer(5)]],
    device uchar *cache_value [[buffer(6)]],
    device const uint *rope_positions [[buffer(7)]],
    device const uint *pt0 [[buffer(8)]],
    device const uint *pt1 [[buffer(9)]],
    device const uint *pt2 [[buffer(10)]],
    device const uint *pt3 [[buffer(11)]],
    device const uint *pt4 [[buffer(12)]],
    device const uint *pt5 [[buffer(13)]],
    device const uint *pt6 [[buffer(14)]],
    device const uint *pt7 [[buffer(15)]],
    device const uint *active_kv_positions [[buffer(16)]],
    constant BatchedAttentionPostprocessParams &params [[buffer(17)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup bfloat tg_vec[256];
  affine4_kv::qk_norm_rope_kv_append_batched_affine4_impl<false, false>(
      query, key, value, query_norm, key_norm, cache_key, cache_value,
      rope_positions, active_kv_positions, pt0, pt1, pt2, pt3, pt4, pt5, pt6,
      pt7, nullptr, nullptr, nullptr, params, tg_vec, lane, tg_position);
}

// Decoupled + YaRN Batched B=2..8 Fused QK-Norm + RoPE + Affine4 KV-Append.
[[max_total_threads_per_threadgroup(32)]]
kernel void
omlx_m5_attention_qk_norm_rope_kv_append_batched_affine4_g128_decoupled_yarn(
    device bfloat *query [[buffer(0)]],
    device bfloat *key [[buffer(1)]],
    device const bfloat *value [[buffer(2)]],
    device const bfloat *query_norm [[buffer(3)]],
    device const bfloat *key_norm [[buffer(4)]],
    device uchar *cache_key [[buffer(5)]],
    device uchar *cache_value [[buffer(6)]],
    device const uint *rope_positions [[buffer(7)]],
    device const uint *pt0 [[buffer(8)]],
    device const uint *pt1 [[buffer(9)]],
    device const uint *pt2 [[buffer(10)]],
    device const uint *pt3 [[buffer(11)]],
    device const uint *pt4 [[buffer(12)]],
    device const uint *pt5 [[buffer(13)]],
    device const uint *pt6 [[buffer(14)]],
    device const uint *pt7 [[buffer(15)]],
    device const uint *active_kv_positions [[buffer(16)]],
    device const uchar *rope_yarn_table [[buffer(17)]],
    constant BatchedAttentionPostprocessParams &params [[buffer(18)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup bfloat tg_vec[256];
  affine4_kv::qk_norm_rope_kv_append_batched_affine4_impl<false, true>(
      query, key, value, query_norm, key_norm, cache_key, cache_value,
      rope_positions, active_kv_positions, pt0, pt1, pt2, pt3, pt4, pt5, pt6,
      pt7, nullptr, nullptr, rope_yarn_table, params, tg_vec, lane,
      tg_position);
}

// Batched B=2..8 Fused QK-Norm + RoPE + Affine4 KV-Append + Q->half FOSCAR pack.
// Eliminates BOTH paged_kv_append AND pack_q dispatches on B=2..8 AR & Verify!
kernel void omlx_m5_attention_qk_norm_rope_kv_append_pack_q_batched_affine4_g128(
    device bfloat *query [[buffer(0)]],
    device bfloat *key [[buffer(1)]],
    device const bfloat *value [[buffer(2)]],
    device const bfloat *query_norm [[buffer(3)]],
    device const bfloat *key_norm [[buffer(4)]],
    device uchar *cache_key [[buffer(5)]],
    device uchar *cache_value [[buffer(6)]],
    device const uint *positions [[buffer(7)]],
    device const uint *pt0 [[buffer(8)]],
    device const uint *pt1 [[buffer(9)]],
    device const uint *pt2 [[buffer(10)]],
    device const uint *pt3 [[buffer(11)]],
    device const uint *pt4 [[buffer(12)]],
    device const uint *pt5 [[buffer(13)]],
    device const uint *pt6 [[buffer(14)]],
    device const uint *pt7 [[buffer(15)]],
    device half *q_half [[buffer(16)]],
    device float *q_sum [[buffer(17)]],
    constant BatchedAttentionPostprocessParams &params [[buffer(18)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup bfloat tg_vec[256];
  affine4_kv::qk_norm_rope_kv_append_batched_affine4_impl<true, false>(
      query, key, value, query_norm, key_norm, cache_key, cache_value,
      positions, positions, pt0, pt1, pt2, pt3, pt4, pt5, pt6, pt7, q_half,
      q_sum, nullptr, params, tg_vec, lane, tg_position);
}

// Decoupled Batched B=2..8 Fused QK-Norm + RoPE + Affine4 KV-Append + Q->half FOSCAR pack.
[[max_total_threads_per_threadgroup(32)]]
kernel void
omlx_m5_attention_qk_norm_rope_kv_append_pack_q_batched_affine4_g128_decoupled(
    device bfloat *query [[buffer(0)]],
    device bfloat *key [[buffer(1)]],
    device const bfloat *value [[buffer(2)]],
    device const bfloat *query_norm [[buffer(3)]],
    device const bfloat *key_norm [[buffer(4)]],
    device uchar *cache_key [[buffer(5)]],
    device uchar *cache_value [[buffer(6)]],
    device const uint *rope_positions [[buffer(7)]],
    device const uint *pt0 [[buffer(8)]],
    device const uint *pt1 [[buffer(9)]],
    device const uint *pt2 [[buffer(10)]],
    device const uint *pt3 [[buffer(11)]],
    device const uint *pt4 [[buffer(12)]],
    device const uint *pt5 [[buffer(13)]],
    device const uint *pt6 [[buffer(14)]],
    device const uint *pt7 [[buffer(15)]],
    device half *q_half [[buffer(16)]],
    device float *q_sum [[buffer(17)]],
    device const uint *active_kv_positions [[buffer(18)]],
    constant BatchedAttentionPostprocessParams &params [[buffer(19)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup bfloat tg_vec[256];
  affine4_kv::qk_norm_rope_kv_append_batched_affine4_impl<true, false>(
      query, key, value, query_norm, key_norm, cache_key, cache_value,
      rope_positions, active_kv_positions, pt0, pt1, pt2, pt3, pt4, pt5, pt6,
      pt7, q_half, q_sum, nullptr, params, tg_vec, lane, tg_position);
}

// Decoupled + YaRN Batched B=2..8 Fused QK-Norm + RoPE + Affine4 KV-Append + Q->half pack.
[[max_total_threads_per_threadgroup(32)]]
kernel void
omlx_m5_attention_qk_norm_rope_kv_append_pack_q_batched_affine4_g128_decoupled_yarn(
    device bfloat *query [[buffer(0)]],
    device bfloat *key [[buffer(1)]],
    device const bfloat *value [[buffer(2)]],
    device const bfloat *query_norm [[buffer(3)]],
    device const bfloat *key_norm [[buffer(4)]],
    device uchar *cache_key [[buffer(5)]],
    device uchar *cache_value [[buffer(6)]],
    device const uint *rope_positions [[buffer(7)]],
    device const uint *pt0 [[buffer(8)]],
    device const uint *pt1 [[buffer(9)]],
    device const uint *pt2 [[buffer(10)]],
    device const uint *pt3 [[buffer(11)]],
    device const uint *pt4 [[buffer(12)]],
    device const uint *pt5 [[buffer(13)]],
    device const uint *pt6 [[buffer(14)]],
    device const uint *pt7 [[buffer(15)]],
    device half *q_half [[buffer(16)]],
    device float *q_sum [[buffer(17)]],
    device const uint *active_kv_positions [[buffer(18)]],
    device const uchar *rope_yarn_table [[buffer(19)]],
    constant BatchedAttentionPostprocessParams &params [[buffer(20)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup bfloat tg_vec[256];
  affine4_kv::qk_norm_rope_kv_append_batched_affine4_impl<true, true>(
      query, key, value, query_norm, key_norm, cache_key, cache_value,
      rope_positions, active_kv_positions, pt0, pt1, pt2, pt3, pt4, pt5, pt6,
      pt7, q_half, q_sum, rope_yarn_table, params, tg_vec, lane, tg_position);
}

// ============================================================================
// 2. Tiny Q -> half [KVH, 2, R_stride, 128] + FOSCAR q_sum pack kernel (< 5 us)
// Launch: grid = {32, KVH * R_stride}, tptg = {32}, R_stride = ceil(cap*rep/16)*16
// ============================================================================
kernel void omlx_m5_pack_q_half_foscar_hd256(
    device const bfloat *query [[buffer(0)]],
    device half *q_half [[buffer(1)]],
    device float *q_sum [[buffer(2)]],
    constant PagedSplitAttentionParams &p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid [[threadgroups_per_grid]]) {
  const uint r_stride = tgs_per_grid.y / p.key_value_heads;
  const uint kvh = tg.y / r_stride;
  const uint r = tg.y - kvh * r_stride;
  if (kvh >= p.key_value_heads) {
    return;
  }
  const uint repeat = p.query_heads / p.key_value_heads;
  const uint active_rows = p.tokens * repeat;

  if (r < active_rows) {
    const uint tok = r / repeat;
    const uint qh = kvh * repeat + (r - tok * repeat);
    device const bfloat *q_base = query + ulong(tok) * p.query_token_stride +
                                  ulong(qh) * p.query_head_stride;
    AFFINE4_UNROLL
    for (uint g = 0u; g < 2u; ++g) {
      device const bfloat4 *q4 =
          reinterpret_cast<device const bfloat4 *>(q_base + g * 128u);
      const half4 qh4 = half4(float4(q4[lane]));
      const ulong dst_row = (ulong(kvh) * 2ul + g) * ulong(r_stride) + r;
      reinterpret_cast<device half4 *>(q_half + dst_row * 128ul)[lane] = qh4;
      const float4 qf = float4(qh4);
      const float s = simd_sum((qf.x + qf.y) + (qf.z + qf.w));
      if (lane == 0u) {
        q_sum[dst_row] = s;
      }
    }
  } else {
    AFFINE4_UNROLL
    for (uint g = 0u; g < 2u; ++g) {
      const ulong dst_row = (ulong(kvh) * 2ul + g) * ulong(r_stride) + r;
      reinterpret_cast<device half4 *>(q_half + dst_row * 128ul)[lane] =
          half4(0.0h);
      if (lane == 0u) {
        q_sum[dst_row] = 0.0f;
      }
    }
  }
}

// ============================================================================
// 3. Unified 2-SG HW uint4b_format NAX Split-KV Entrypoints (HD == 256)
// Launch: grid = {splits * 64, KVH, n_rblks}, tptg = {64}
// ============================================================================
[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_paged_attention_affine4_g128_nax2sg_split_partial_r6_hd256(
    device const half *q_half [[buffer(0)]],
    device const float *q_sum [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device float *partial_max [[buffer(4)]],
    device float *partial_sum [[buffer(5)]],
    device half *partial_output_half [[buffer(6)]],
    device const uint *page_table [[buffer(7)]],
    device const uint *positions [[buffer(8)]],
    constant PagedSplitAttentionParams &params [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid [[threadgroups_per_grid]]) {
  alignas(16) threadgroup affine4_kv::A5Nax2SgTgStorage<6u> tg_mem;
  affine4_kv::a5_nax_2sg_impl<6u, false>(
      q_half, q_sum, cache_key, cache_value, partial_max, partial_sum,
      partial_output_half, page_table, positions, params, tg_mem, lane, sg, tg,
      tgs_per_grid);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_paged_attention_affine4_g128_nax2sg_split_partial_r8_hd256(
    device const half *q_half [[buffer(0)]],
    device const float *q_sum [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device float *partial_max [[buffer(4)]],
    device float *partial_sum [[buffer(5)]],
    device half *partial_output_half [[buffer(6)]],
    device const uint *page_table [[buffer(7)]],
    device const uint *positions [[buffer(8)]],
    constant PagedSplitAttentionParams &params [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid [[threadgroups_per_grid]]) {
  alignas(16) threadgroup affine4_kv::A5Nax2SgTgStorage<8u> tg_mem;
  affine4_kv::a5_nax_2sg_impl<8u, false>(
      q_half, q_sum, cache_key, cache_value, partial_max, partial_sum,
      partial_output_half, page_table, positions, params, tg_mem, lane, sg, tg,
      tgs_per_grid);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_paged_attention_affine4_g128_nax2sg_split_partial_r16_hd256(
    device const half *q_half [[buffer(0)]],
    device const float *q_sum [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device float *partial_max [[buffer(4)]],
    device float *partial_sum [[buffer(5)]],
    device half *partial_output_half [[buffer(6)]],
    device const uint *page_table [[buffer(7)]],
    device const uint *positions [[buffer(8)]],
    constant PagedSplitAttentionParams &params [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid [[threadgroups_per_grid]]) {
  alignas(16) threadgroup affine4_kv::A5Nax2SgTgStorage<16u> tg_mem;
  affine4_kv::a5_nax_2sg_impl<16u, true>(
      q_half, q_sum, cache_key, cache_value, partial_max, partial_sum,
      partial_output_half, page_table, positions, params, tg_mem, lane, sg, tg,
      tgs_per_grid);
}

// ============================================================================
// 3b. Batched B=2..8 Unified 2-SG HW uint4b_format NAX Split-KV Entrypoints
// Launch: grid = {splits * 64, KVH * n_rblks, B}, tptg = {64}
// ============================================================================
[[max_total_threads_per_threadgroup(64)]]
kernel void
omlx_m5_paged_attention_affine4_g128_nax2sg_batched_split_partial_r6_hd256(
    device const half *q_half [[buffer(0)]],
    device const float *q_sum [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device float *partial_max [[buffer(4)]],
    device float *partial_sum [[buffer(5)]],
    device half *partial_output_half [[buffer(6)]],
    device const uint *positions [[buffer(7)]],
    device const uint *pt0 [[buffer(8)]],
    device const uint *pt1 [[buffer(9)]],
    device const uint *pt2 [[buffer(10)]],
    device const uint *pt3 [[buffer(11)]],
    device const uint *pt4 [[buffer(12)]],
    device const uint *pt5 [[buffer(13)]],
    device const uint *pt6 [[buffer(14)]],
    device const uint *pt7 [[buffer(15)]],
    constant BatchedPagedAttentionParams &params [[buffer(16)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  alignas(16) threadgroup affine4_kv::A5Nax2SgTgStorage<6u> tg_mem;
  affine4_kv::a5_nax_2sg_batched_impl<6u, false>(
      q_half, q_sum, cache_key, cache_value, partial_max, partial_sum,
      partial_output_half, positions, pt0, pt1, pt2, pt3, pt4, pt5, pt6, pt7,
      params, tg_mem, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void
omlx_m5_paged_attention_affine4_g128_nax2sg_batched_split_partial_r8_hd256(
    device const half *q_half [[buffer(0)]],
    device const float *q_sum [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device float *partial_max [[buffer(4)]],
    device float *partial_sum [[buffer(5)]],
    device half *partial_output_half [[buffer(6)]],
    device const uint *positions [[buffer(7)]],
    device const uint *pt0 [[buffer(8)]],
    device const uint *pt1 [[buffer(9)]],
    device const uint *pt2 [[buffer(10)]],
    device const uint *pt3 [[buffer(11)]],
    device const uint *pt4 [[buffer(12)]],
    device const uint *pt5 [[buffer(13)]],
    device const uint *pt6 [[buffer(14)]],
    device const uint *pt7 [[buffer(15)]],
    constant BatchedPagedAttentionParams &params [[buffer(16)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  alignas(16) threadgroup affine4_kv::A5Nax2SgTgStorage<8u> tg_mem;
  affine4_kv::a5_nax_2sg_batched_impl<8u, false>(
      q_half, q_sum, cache_key, cache_value, partial_max, partial_sum,
      partial_output_half, positions, pt0, pt1, pt2, pt3, pt4, pt5, pt6, pt7,
      params, tg_mem, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void
omlx_m5_paged_attention_affine4_g128_nax2sg_batched_split_partial_r16_hd256(
    device const half *q_half [[buffer(0)]],
    device const float *q_sum [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device float *partial_max [[buffer(4)]],
    device float *partial_sum [[buffer(5)]],
    device half *partial_output_half [[buffer(6)]],
    device const uint *positions [[buffer(7)]],
    device const uint *pt0 [[buffer(8)]],
    device const uint *pt1 [[buffer(9)]],
    device const uint *pt2 [[buffer(10)]],
    device const uint *pt3 [[buffer(11)]],
    device const uint *pt4 [[buffer(12)]],
    device const uint *pt5 [[buffer(13)]],
    device const uint *pt6 [[buffer(14)]],
    device const uint *pt7 [[buffer(15)]],
    constant BatchedPagedAttentionParams &params [[buffer(16)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  alignas(16) threadgroup affine4_kv::A5Nax2SgTgStorage<16u> tg_mem;
  affine4_kv::a5_nax_2sg_batched_impl<16u, true>(
      q_half, q_sum, cache_key, cache_value, partial_max, partial_sum,
      partial_output_half, positions, pt0, pt1, pt2, pt3, pt4, pt5, pt6, pt7,
      params, tg_mem, lane, sg, tg);
}

// ============================================================================
// 3c. [MODEL:Qwen3.8-27B] 8-SG Zero-SRAM-Bounce NAX Split-KV Entrypoints (HD == 256)
// Single-stream launch: grid = {splits * 256, KVH, n_rblks}, tptg = {256}
// Batched launch:       grid = {splits * 256, KVH * n_rblks, B}, tptg = {256}
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_paged_attention_affine4_g128_nax8sg_split_partial_r6_hd256(
    device const half *q_half [[buffer(0)]],
    device const float *q_sum [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device float *partial_max [[buffer(4)]],
    device float *partial_sum [[buffer(5)]],
    device half *partial_output_half [[buffer(6)]],
    device const uint *page_table [[buffer(7)]],
    device const uint *positions [[buffer(8)]],
    constant PagedSplitAttentionParams &params [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid [[threadgroups_per_grid]]) {
  alignas(16) threadgroup affine4_kv::A5Nax8SgTgStorage<6u> tg_mem;
  affine4_kv::a5_nax_8sg_impl<6u, false>(
      q_half, q_sum, cache_key, cache_value, partial_max, partial_sum,
      partial_output_half, page_table, positions, params, tg_mem, lane, sg, tg,
      tgs_per_grid);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_paged_attention_affine4_g128_nax8sg_split_partial_r16_hd256(
    device const half *q_half [[buffer(0)]],
    device const float *q_sum [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device float *partial_max [[buffer(4)]],
    device float *partial_sum [[buffer(5)]],
    device half *partial_output_half [[buffer(6)]],
    device const uint *page_table [[buffer(7)]],
    device const uint *positions [[buffer(8)]],
    constant PagedSplitAttentionParams &params [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid [[threadgroups_per_grid]]) {
  alignas(16) threadgroup affine4_kv::A5Nax8SgTgStorage<16u> tg_mem;
  affine4_kv::a5_nax_8sg_impl<16u, true>(
      q_half, q_sum, cache_key, cache_value, partial_max, partial_sum,
      partial_output_half, page_table, positions, params, tg_mem, lane, sg, tg,
      tgs_per_grid);
}

// [MODEL:Qwen3.8-27B] Phase 6B-2 (WI6.6): 16-row tree-masked 8-SG NAX Split-KV
// partial kernel (`tree_rows` bound at buffer(9), `params` at buffer(10)).
[[max_total_threads_per_threadgroup(256)]]
kernel void
omlx_m5_paged_attention_affine4_g128_nax8sg_split_partial_r16_tree_hd256(
    device const half *q_half [[buffer(0)]],
    device const float *q_sum [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device float *partial_max [[buffer(4)]],
    device float *partial_sum [[buffer(5)]],
    device half *partial_output_half [[buffer(6)]],
    device const uint *page_table [[buffer(7)]],
    device const uint *positions [[buffer(8)]],
    device const SpecTreeRow *tree_rows [[buffer(9)]],
    constant PagedSplitAttentionParams &params [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid [[threadgroups_per_grid]]) {
  alignas(16) threadgroup affine4_kv::A5Nax8SgTgStorage<16u> tg_mem;
  affine4_kv::a5_nax_8sg_impl<16u, true, true>(
      q_half, q_sum, cache_key, cache_value, partial_max, partial_sum,
      partial_output_half, page_table, positions, params, tg_mem, lane, sg, tg,
      tgs_per_grid, tree_rows);
}

// [MODEL:Qwen3.8-27B] Phase 6B-2 (WI6.6 v2): R_BLK=32 (2x16 subtile, n_rblks=3
// at M=16) 8-SG NAX Split-KV partial kernels (0 B spill, 2x less KV DRAM!).
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_paged_attention_affine4_g128_nax8sg_split_partial_r32_hd256(
    device const half *q_half [[buffer(0)]],
    device const float *q_sum [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device float *partial_max [[buffer(4)]],
    device float *partial_sum [[buffer(5)]],
    device half *partial_output_half [[buffer(6)]],
    device const uint *page_table [[buffer(7)]],
    device const uint *positions [[buffer(8)]],
    constant PagedSplitAttentionParams &params [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  alignas(16) threadgroup affine4_kv::A5Nax8SgPar32TgStorage tg_mem;
  affine4_kv::a5_nax_8sg_par32_core<true, false>(
      q_half, q_sum, cache_key, cache_value, partial_max, partial_sum,
      partial_output_half, page_table, positions, params, tg_mem, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void
omlx_m5_paged_attention_affine4_g128_nax8sg_split_partial_r32_tree_hd256(
    device const half *q_half [[buffer(0)]],
    device const float *q_sum [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device float *partial_max [[buffer(4)]],
    device float *partial_sum [[buffer(5)]],
    device half *partial_output_half [[buffer(6)]],
    device const uint *page_table [[buffer(7)]],
    device const uint *positions [[buffer(8)]],
    device const SpecTreeRow *tree_rows [[buffer(9)]],
    constant PagedSplitAttentionParams &params [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  alignas(16) threadgroup affine4_kv::A5Nax8SgPar32TgStorage tg_mem;
  affine4_kv::a5_nax_8sg_par32_core<true, true>(
      q_half, q_sum, cache_key, cache_value, partial_max, partial_sum,
      partial_output_half, page_table, positions, params, tg_mem, lane, sg, tg,
      tree_rows);
}

// [MODEL:Qwen3.8-27B] Stage 7 (WI7.1): r16x2 dual-Q-subtile 8-SG NAX Split-KV partial kernels
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_paged_attention_affine4_g128_nax8sg_split_partial_r16x2_hd256(
    device const half *q_half [[buffer(0)]],
    device const float *q_sum [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device float *partial_max [[buffer(4)]],
    device float *partial_sum [[buffer(5)]],
    device half *partial_output_half [[buffer(6)]],
    device const uint *page_table [[buffer(7)]],
    device const uint *positions [[buffer(8)]],
    constant PagedSplitAttentionParams &params [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  alignas(16) threadgroup affine4_kv::A5Nax8SgPar32TgStorage tg_mem;
  affine4_kv::a5_nax_8sg_r16x2_core<true, false>(
      q_half, q_sum, cache_key, cache_value, partial_max, partial_sum,
      partial_output_half, page_table, positions, params, tg_mem, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void
omlx_m5_paged_attention_affine4_g128_nax8sg_split_partial_r16x2_tree_hd256(
    device const half *q_half [[buffer(0)]],
    device const float *q_sum [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device float *partial_max [[buffer(4)]],
    device float *partial_sum [[buffer(5)]],
    device half *partial_output_half [[buffer(6)]],
    device const uint *page_table [[buffer(7)]],
    device const uint *positions [[buffer(8)]],
    device const SpecTreeRow *tree_rows [[buffer(9)]],
    constant PagedSplitAttentionParams &params [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  alignas(16) threadgroup affine4_kv::A5Nax8SgPar32TgStorage tg_mem;
  affine4_kv::a5_nax_8sg_r16x2_core<true, true>(
      q_half, q_sum, cache_key, cache_value, partial_max, partial_sum,
      partial_output_half, page_table, positions, params, tg_mem, lane, sg, tg,
      tree_rows);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void
omlx_m5_paged_attention_affine4_g128_nax8sg_batched_split_partial_r6_hd256(
    device const half *q_half [[buffer(0)]],
    device const float *q_sum [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device float *partial_max [[buffer(4)]],
    device float *partial_sum [[buffer(5)]],
    device half *partial_output_half [[buffer(6)]],
    device const uint *positions [[buffer(7)]],
    device const uint *pt0 [[buffer(8)]],
    device const uint *pt1 [[buffer(9)]],
    device const uint *pt2 [[buffer(10)]],
    device const uint *pt3 [[buffer(11)]],
    device const uint *pt4 [[buffer(12)]],
    device const uint *pt5 [[buffer(13)]],
    device const uint *pt6 [[buffer(14)]],
    device const uint *pt7 [[buffer(15)]],
    constant BatchedPagedAttentionParams &params [[buffer(16)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  alignas(16) threadgroup affine4_kv::A5Nax8SgTgStorage<6u> tg_mem;
  affine4_kv::a5_nax_8sg_batched_impl<6u, false>(
      q_half, q_sum, cache_key, cache_value, partial_max, partial_sum,
      partial_output_half, positions, pt0, pt1, pt2, pt3, pt4, pt5, pt6, pt7,
      params, tg_mem, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void
omlx_m5_paged_attention_affine4_g128_nax8sg_batched_split_partial_r16_hd256(
    device const half *q_half [[buffer(0)]],
    device const float *q_sum [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device float *partial_max [[buffer(4)]],
    device float *partial_sum [[buffer(5)]],
    device half *partial_output_half [[buffer(6)]],
    device const uint *positions [[buffer(7)]],
    device const uint *pt0 [[buffer(8)]],
    device const uint *pt1 [[buffer(9)]],
    device const uint *pt2 [[buffer(10)]],
    device const uint *pt3 [[buffer(11)]],
    device const uint *pt4 [[buffer(12)]],
    device const uint *pt5 [[buffer(13)]],
    device const uint *pt6 [[buffer(14)]],
    device const uint *pt7 [[buffer(15)]],
    constant BatchedPagedAttentionParams &params [[buffer(16)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  alignas(16) threadgroup affine4_kv::A5Nax8SgTgStorage<16u> tg_mem;
  affine4_kv::a5_nax_8sg_batched_impl<16u, true>(
      q_half, q_sum, cache_key, cache_value, partial_max, partial_sum,
      partial_output_half, positions, pt0, pt1, pt2, pt3, pt4, pt5, pt6, pt7,
      params, tg_mem, lane, sg, tg);
}

// ============================================================================
// 4. 4-SG (128-thread) Parallel Log2 Half Split-KV Merge + Qwen Sigmoid Gate
// Launch: grid = {128, tokens * query_heads}, tptg = {128}
// Trailing-empty-split invariant -> 0-ULP across split_count = 1..256!
// ============================================================================
kernel void omlx_m5_paged_attention_affine4_g128_split_merge_half_4sg_hd256(
    device const bfloat *gate [[buffer(0)]],
    device const float *partial_max [[buffer(1)]],
    device const float *partial_sum [[buffer(2)]],
    device const half *partial_output_half [[buffer(3)]],
    device bfloat *output [[buffer(4)]],
    constant PagedSplitAttentionParams &params [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint logical_head = tg.y;
  const uint token = logical_head / params.query_heads;
  if (token >= params.tokens) {
    return;
  }
  const uint query_head = logical_head - token * params.query_heads;
  const uint tid = sg * 32u + lane;
  const uint splits = params.split_count;
  const ulong base_record = ulong(logical_head) * ulong(splits);

  threadgroup float sg_m[4];
  threadgroup float sg_l[4];
  threadgroup float tg_w[256];
  threadgroup float tg_o[4 * 256]; // 4 KiB

  // Phase 1: Parallel global_m reduction across 128 threads.
  float local_m = affine4_kv::kNegInf;
  for (uint s = tid; s < splits; s += 128u) {
    const float m_s = partial_max[base_record + s];
    if (m_s > affine4_kv::kNegInfHalf) {
      local_m = max(local_m, m_s);
    }
  }
  const float warp_m = simd_max(local_m);
  if (lane == 0u) {
    sg_m[sg] = warp_m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float global_m =
      max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));

  // Phase 2: Parallel log2 weight & global_l reduction.
  float local_l = 0.0f;
  for (uint s = tid; s < splits; s += 128u) {
    const float m_s = partial_max[base_record + s];
    float w_s = 0.0f;
    if (m_s > affine4_kv::kNegInfHalf) {
      w_s = partial_sum[base_record + s] * fast::exp2(m_s - global_m);
      local_l += w_s;
    }
    if (s < 256u) {
      tg_w[s] = w_s;
    }
  }
  const float warp_l = simd_sum(local_l);
  if (lane == 0u) {
    sg_l[sg] = warp_l;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float global_l = (sg_l[0] + sg_l[1]) + (sg_l[2] + sg_l[3]);
  const float inv_l = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;

  // Phase 3: 4 SGs stripe across splits (s = sg, sg+4, ...), each lane holds
  // 8 contiguous halfs (2 x half4 = 16 B) -> full 512 B coalesced bursts!
  float4 acc0(0.0f);
  float4 acc1(0.0f);
  const uint d0 = lane * 8u;
  for (uint s = sg; s < splits; s += 4u) {
    float w_s;
    if (s < 256u) {
      w_s = tg_w[s];
    } else {
      const float m_s = partial_max[base_record + s];
      w_s = (m_s > affine4_kv::kNegInfHalf)
                ? (partial_sum[base_record + s] * fast::exp2(m_s - global_m))
                : 0.0f;
    }
    if (w_s > 0.0f) {
      const float nw = w_s * inv_l;
      device const half4 *part4 = reinterpret_cast<device const half4 *>(
          partial_output_half + (base_record + s) * 256ul + d0);
      acc0 = fma(float4(part4[0]), float4(nw), acc0);
      acc1 = fma(float4(part4[1]), float4(nw), acc1);
    }
  }

  reinterpret_cast<threadgroup float4 *>(tg_o + sg * 256u + d0)[0] = acc0;
  reinterpret_cast<threadgroup float4 *>(tg_o + sg * 256u + d0)[1] = acc1;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 4: All 128 threads sum 4 SGs across 256 dims (2 dims/thread) + gate.
  device const bfloat *gate_row =
      gate + ulong(token) * params.gate_token_stride +
      ulong(query_head) * params.gate_head_stride;
  device bfloat *out_row = output + ulong(logical_head) * 256ul;

  AFFINE4_UNROLL
  for (uint k = 0u; k < 2u; ++k) {
    const uint d = tid + k * 128u;
    float val = (tg_o[0u * 256u + d] + tg_o[1u * 256u + d]) +
                (tg_o[2u * 256u + d] + tg_o[3u * 256u + d]);
    if (params.gate_head_stride != 0u) {
      const float g_val = float(gate_row[d]);
      val /= (1.0f + exp(-g_val));
    }
    out_row[d] = bfloat(val);
  }
}

// ============================================================================
// 5. WP3.2 BK=32, WN=4 Direct-L1 Zero-Spill Affine4Group128 Flash-Prefill
//    (WM=2: 14.00 KiB exact, WM=3: 12.00 KiB <= 14.00 KiB -> 2 TGs/core, 0 B spills!)
//    Direct-L1 dequant + row-split 2-half d_part==0 softmax avoids kv_tile SRAM
//    bottleneck and strictly beats single-head BQ=64 across 4K..128K!
//    Shared core powers BOTH single-head (BQ=64 via 2x32 passes, batched & unbatched)
//    and flattened GQA (WM=2: 256 thr, WM=3: 384 thr) with 0-ULP bit-exact parity!
// ============================================================================
namespace affine4_kv {

struct FlashGqaBk32XchgLaneHalf {
  union {
    float4 f4[4]; // 64 B: S0[0..3], S0[4..7], S1[0..3], S1[4..7]
    struct {
      half4  p00, p01, p10, p11; // 32 B
      float2 fac;                //  8 B: (fac0, fac1) or (rcp0, rcp1)
      float2 _pad[3];            // 24 B
    } bcast;
  };
};
static_assert(sizeof(FlashGqaBk32XchgLaneHalf) == 64u,
              "FlashGqaBk32XchgLaneHalf must be 64 B");

struct FlashGqaBk32Xchg32Half {
  union {
    float4 f4[2]; // 32 B: half-block S[0..3], S[4..7]
    struct {
      half4  p0;   //  8 B
      half4  p1;   //  8 B
      float2 fac;  //  8 B (slot 0)
      float2 _pad; //  8 B
    } bcast;
  };
};
static_assert(sizeof(FlashGqaBk32Xchg32Half) == 32u,
              "FlashGqaBk32Xchg32Half must be 32 B");

template <uint WM>
struct FlashGqaBk32TgStorageHalf;

template <>
struct FlashGqaBk32TgStorageHalf<2u> {
  // WM=2 (256 thr): 12,288 B xchg + 2,048 B d0_s0 = 14,336 B (14.00 KiB EXACT!)
  // Aliased as tg_q_pos[] during prologue before KV loop.
  FlashGqaBk32XchgLaneHalf xchg[2u][3u][32u];
  float4                   d0_s0[2u][32u][2u];
};

template <>
struct FlashGqaBk32TgStorageHalf<3u> {
  // WM=3 (384 thr): 3 row groups x 4 x 32 B/lane = 12,288 B (12.00 KiB <= 14.00 KiB!)
  // Slot 0..2: partial S exchange for h2=0 then h2=1;
  // Slot 3: d_part==0 scaled/masked S0 stash;
  // Broadcast: slot 0 holds (p00, p01, fac), slot 1 holds (p10, p11).
  FlashGqaBk32Xchg32Half xchg[3u][4u][32u];
};

static_assert(sizeof(FlashGqaBk32TgStorageHalf<2u>) == 14336u &&
                  sizeof(FlashGqaBk32TgStorageHalf<2u>) <=
                      kApple10MaxGqaPrefillTgSramBytes,
              "WP3.2 Affine4 WM=2 TgStorage must be exact 14.00 KiB!");
static_assert(sizeof(FlashGqaBk32TgStorageHalf<3u>) == 12288u &&
                  sizeof(FlashGqaBk32TgStorageHalf<3u>) <=
                      kApple10MaxGqaPrefillTgSramBytes,
              "WP3.2 Affine4 WM=3 TgStorage must be exact 12.00 KiB (<= 14.00 KiB)!");

AFFINE4_ALWAYS_INLINE
static inline ushort4 gqa_clean_bf4_u16(ushort4 bits) {
  return select(bits, ushort4(0u),
                (bits & ushort4(0x7fffu)) > ushort4(0x7f80u));
}

AFFINE4_ALWAYS_INLINE
static inline void fast_divmod_g(uint r, uint g, thread uint &q,
                                 thread uint &rem) {
  if (g == 6u) {
    q = (r * 43u) >> 8u;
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

AFFINE4_ALWAYS_INLINE
static inline Frag16x16Aff4::frag_t<half> dequant_ptr_aff4_h8(
    device const ushort *p0, device const ushort *p1,
    half s0, half z0, half s1, half z1, uint col_off) {
  const ushort pk0 = p0[col_off];
  const ushort pk1 = p1[col_off];
  const half4 q0 = half4(ushort4(pk0 & 0xFu, (pk0 >> 4u) & 0xFu,
                                 (pk0 >> 8u) & 0xFu, pk0 >> 12u));
  const half4 q1 = half4(ushort4(pk1 & 0xFu, (pk1 >> 4u) & 0xFu,
                                 (pk1 >> 8u) & 0xFu, pk1 >> 12u));
  const half4 v0 = fma(q0, half4(s0), half4(z0));
  const half4 v1 = fma(q1, half4(s1), half4(z1));
  return Frag16x16Aff4::frag_t<half>(v0.x, v0.y, v0.z, v0.w,
                                     v1.x, v1.y, v1.z, v1.w);
}

template <uint WM, bool KeepQInRegs = true, typename ParamsT = PagedAttentionParams>
AFFINE4_ALWAYS_INLINE
static inline void flash_bk32_wn4_affine4_hd256_core(
    device const bfloat *query, device const bfloat *gate,
    device const uchar *cache_key, device const uchar *cache_value,
    device bfloat *output, device const uint *page_table,
    constant ParamsT &p,
    threadgroup FlashGqaBk32TgStorageHalf<WM> &tg_mem, uint kvh,
    uint nk_blocks, uint max_valid_kv, uint kb_min_causal, uint tok0, uint qh0,
    uint qpos0, bool qv0, uint tok1, uint qh1, uint qpos1, bool qv1,
    bool warp_full_rows, ushort lane, ushort sg) {
  constexpr uint BD = 256u;
  constexpr uint BK = 32u;

  const uint row_group = uint(sg) >> 2u;
  const uint d_part = uint(sg) & 3u;
  const uint aff_grp = d_part >> 1u;
  const uint d_offset = d_part * 64u;
  const short2 sc = Frag16x16Aff4::get_coord(lane);
  const short sm = sc.y;
  const short sn = sc.x;
  const uint sn_u16 = (d_part & 1u) * 16u + uint(sn >> 2u);

  using H8 = Frag16x16Aff4::frag_t<half>;
  using F8 = Frag16x16Aff4::frag_t<float>;

  const uint row0_p = (tok0 << 8u) | ((qh0 & 0x7Fu) << 1u) | (qv0 ? 1u : 0u);
  const uint row1_p = (tok1 << 8u) | ((qh1 & 0x7Fu) << 1u) | (qv1 ? 1u : 0u);

  #define AFF4_BK32_LOAD_Q(DST, OFF_C)                                         \
    do {                                                                       \
      half4 v0 = half4(0.0h), v1 = half4(0.0h);                                \
      if (row0_p & 1u) {                                                       \
        ushort4 u0 = *reinterpret_cast<device const ushort4 *>(                \
            query + ulong(row0_p >> 8u) * p.query_token_stride +               \
            ulong((row0_p >> 1u) & 0x7Fu) * p.query_head_stride + d_offset +   \
            uint(sn) + (OFF_C));                                               \
        if (!warp_full_rows) u0 = gqa_clean_bf4_u16(u0);                       \
        v0 = half4(float4(as_type<bfloat4>(u0)));                              \
      }                                                                        \
      if (row1_p & 1u) {                                                       \
        ushort4 u1 = *reinterpret_cast<device const ushort4 *>(                \
            query + ulong(row1_p >> 8u) * p.query_token_stride +               \
            ulong((row1_p >> 1u) & 0x7Fu) * p.query_head_stride + d_offset +   \
            uint(sn) + (OFF_C));                                               \
        if (!warp_full_rows) u1 = gqa_clean_bf4_u16(u1);                       \
        v1 = half4(float4(as_type<bfloat4>(u1)));                              \
      }                                                                        \
      (DST) = H8(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);              \
    } while (false)

  H8 Q0(0.0h), Q1(0.0h), Q2(0.0h), Q3(0.0h);
  if constexpr (KeepQInRegs) {
    AFF4_BK32_LOAD_Q(Q0, 0u);
    AFF4_BK32_LOAD_Q(Q1, 16u);
    AFF4_BK32_LOAD_Q(Q2, 32u);
    AFF4_BK32_LOAD_Q(Q3, 48u);
  }

  const uint grp_code_off_u32 =
      kvh * (p.page_tokens * 128u) + aff_grp * (p.page_tokens * 64u);
  const uint page_bytes_u32 =
      uint(page_byte_stride(p.page_tokens, p.key_value_heads, BD));
  const uint pt_shift = ctz(p.page_tokens >> 5u);
  const uint pt_mask = (p.page_tokens >> 5u) - 1u;

  F8 O0(0.0f), O1(0.0f), O2(0.0f), O3(0.0f);
  float max_s0 = kNegInf, max_s1 = kNegInf, sum_s0 = 0.0f, sum_s1 = 0.0f;
  constexpr float kScale2 = 0.0625f * kLog2e;

  for (uint kb = 0u; kb < nk_blocks; ++kb) {
    const uint lpage = kb >> pt_shift;
    const uint sub_off = (kb & pt_mask) * BK;
    const uint phys_page = page_table[lpage];
    const uint kb_col_base = kb * BK;
    const short valid_k = short(min(BK, max_valid_kv - kb_col_base));
    const bool full_cf =
        (kb < kb_min_causal) && (valid_k == 32) && warp_full_rows;

    if constexpr (WM == 2u) {
      // Compact non-unrolled h2=0..1 QK loop using a SINGLE F8 S (gpr=118, 0 B spills!).
      F8 S;
      #pragma clang loop unroll(disable)
      for (uint h2 = 0u; h2 < 2u; ++h2) {
        device const uchar *kp =
            cache_key + ulong(phys_page) * ulong(page_bytes_u32);
        device const ushort *k_cg =
            reinterpret_cast<device const ushort *>(kp + grp_code_off_u32);
        device const KvAffine4VecMeta *k_meta =
            reinterpret_cast<device const KvAffine4VecMeta *>(
                kp + p.key_value_heads * (p.page_tokens * 128u)) +
            ulong(kvh) * p.page_tokens;
        const uint row_off = h2 * 16u;
        const uint r0 = sub_off + row_off + uint(sm), r1 = r0 + 8u;
        const bool ok0 = (short(int(row_off) + int(sm)) < valid_k);
        const bool ok1 = (short(int(row_off) + int(sm) + 8) < valid_k);
        const half s0 = ok0 ? k_meta[r0].scale[aff_grp] : 0.0h;
        const half z0 = ok0 ? k_meta[r0].zero[aff_grp] : 0.0h;
        const half s1 = ok1 ? k_meta[r1].scale[aff_grp] : 0.0h;
        const half z1 = ok1 ? k_meta[r1].zero[aff_grp] : 0.0h;
        device const ushort *p0 = k_cg + (ok0 ? r0 : sub_off) * 32u + sn_u16;
        device const ushort *p1 = k_cg + (ok1 ? r1 : sub_off) * 32u + sn_u16;
        S = F8(0.0f);
        if constexpr (KeepQInRegs) {
          {
            const H8 k0 = dequant_ptr_aff4_h8(p0, p1, s0, z0, s1, z1, 0u);
            const H8 k1 = dequant_ptr_aff4_h8(p0, p1, s0, z0, s1, z1, 4u);
            nax_mma_16x16x32<half, true>(S, Q0, Q1, k0, k1);
          }
          {
            const H8 k2 = dequant_ptr_aff4_h8(p0, p1, s0, z0, s1, z1, 8u);
            const H8 k3 = dequant_ptr_aff4_h8(p0, p1, s0, z0, s1, z1, 12u);
            nax_mma_16x16x32<half, true>(S, Q2, Q3, k2, k3);
          }
        } else {
          {
            H8 q0_l, q1_l;
            AFF4_BK32_LOAD_Q(q0_l, 0u);
            AFF4_BK32_LOAD_Q(q1_l, 16u);
            const H8 k0 = dequant_ptr_aff4_h8(p0, p1, s0, z0, s1, z1, 0u);
            const H8 k1 = dequant_ptr_aff4_h8(p0, p1, s0, z0, s1, z1, 4u);
            nax_mma_16x16x32<half, true>(S, q0_l, q1_l, k0, k1);
          }
          simdgroup_barrier(mem_flags::mem_none);
          {
            H8 q2_l, q3_l;
            AFF4_BK32_LOAD_Q(q2_l, 32u);
            AFF4_BK32_LOAD_Q(q3_l, 48u);
            const H8 k2 = dequant_ptr_aff4_h8(p0, p1, s0, z0, s1, z1, 8u);
            const H8 k3 = dequant_ptr_aff4_h8(p0, p1, s0, z0, s1, z1, 12u);
            nax_mma_16x16x32<half, true>(S, q2_l, q3_l, k2, k3);
          }
        }
        if (d_part == 0u) {
          if (h2 == 0u) {
            tg_mem.d0_s0[row_group][lane][0] = float4(S[0], S[1], S[2], S[3]);
            tg_mem.d0_s0[row_group][lane][1] = float4(S[4], S[5], S[6], S[7]);
          }
        } else {
          tg_mem.xchg[row_group][d_part - 1u][lane].f4[h2 * 2u + 0u] =
              float4(S[0], S[1], S[2], S[3]);
          tg_mem.xchg[row_group][d_part - 1u][lane].f4[h2 * 2u + 1u] =
              float4(S[4], S[5], S[6], S[7]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Row-split 2-half softmax on d_part == 0 (ONLY 4 floats live at a time -> 0 B spills!).
      if (d_part == 0u) {
        float m0_b, m1_b;
        {
          float4 s10 =
              (float4(S[0], S[1], S[2], S[3]) +
               tg_mem.xchg[row_group][0][lane].f4[2]) +
              (tg_mem.xchg[row_group][1][lane].f4[2] +
               tg_mem.xchg[row_group][2][lane].f4[2]);
          if (full_cf) {
            s10 *= kScale2;
          } else {
            const bool v0 = (row0_p & 1u) != 0u;
            const uint4 c1 =
                uint4(kb_col_base + 16u + uint(sn)) + uint4(0u, 1u, 2u, 3u);
            s10 = select(float4(kNegInf), s10 * kScale2,
                         v0 && (c1 < max_valid_kv) && (c1 <= qpos0));
          }
          tg_mem.xchg[row_group][1][lane].f4[2] = s10;
          m0_b = max(max(s10.x, s10.y), max(s10.z, s10.w));
        }
        {
          float4 s11 =
              (float4(S[4], S[5], S[6], S[7]) +
               tg_mem.xchg[row_group][0][lane].f4[3]) +
              (tg_mem.xchg[row_group][1][lane].f4[3] +
               tg_mem.xchg[row_group][2][lane].f4[3]);
          if (full_cf) {
            s11 *= kScale2;
          } else {
            const bool v1 = (row1_p & 1u) != 0u;
            const uint4 c1 =
                uint4(kb_col_base + 16u + uint(sn)) + uint4(0u, 1u, 2u, 3u);
            s11 = select(float4(kNegInf), s11 * kScale2,
                         v1 && (c1 < max_valid_kv) && (c1 <= qpos1));
          }
          tg_mem.xchg[row_group][1][lane].f4[3] = s11;
          m1_b = max(max(s11.x, s11.y), max(s11.z, s11.w));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float fac0, fac1;
        {
          float4 s00 =
              (tg_mem.d0_s0[row_group][lane][0] +
               tg_mem.xchg[row_group][0][lane].f4[0]) +
              (tg_mem.xchg[row_group][1][lane].f4[0] +
               tg_mem.xchg[row_group][2][lane].f4[0]);
          if (full_cf) {
            s00 *= kScale2;
          } else {
            const bool v0 = (row0_p & 1u) != 0u;
            const uint4 c0 =
                uint4(kb_col_base + uint(sn)) + uint4(0u, 1u, 2u, 3u);
            s00 = select(float4(kNegInf), s00 * kScale2,
                         v0 && (c0 < max_valid_kv) && (c0 <= qpos0));
          }
          float m0 = max(m0_b, max(max(s00.x, s00.y), max(s00.z, s00.w)));
          m0 = max(m0, simd_shuffle_xor(m0, ushort(1)));
          m0 = max(m0, simd_shuffle_xor(m0, ushort(8)));
          const float nm0 = max(max_s0, m0);
          fac0 = (max_s0 <= kNegInfHalf) ? 0.0f : fast::exp2(max_s0 - nm0);
          max_s0 = nm0;
          sum_s0 *= fac0;
          float4 p00 = full_cf
                           ? fast::exp2(s00 - nm0)
                           : select(fast::exp2(s00 - nm0), float4(0.0f),
                                    (nm0 <= kNegInfHalf) || (s00 <= kNegInfHalf));
          float ts0 = (p00.x + p00.y) + (p00.z + p00.w);
          ts0 += simd_shuffle_xor(ts0, ushort(1));
          ts0 += simd_shuffle_xor(ts0, ushort(8));
          sum_s0 += ts0;
          tg_mem.xchg[row_group][0][lane].bcast.p00 = half4(p00);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        {
          float4 s01 =
              (tg_mem.d0_s0[row_group][lane][1] +
               tg_mem.xchg[row_group][0][lane].f4[1]) +
              (tg_mem.xchg[row_group][1][lane].f4[1] +
               tg_mem.xchg[row_group][2][lane].f4[1]);
          if (full_cf) {
            s01 *= kScale2;
          } else {
            const bool v1 = (row1_p & 1u) != 0u;
            const uint4 c0 =
                uint4(kb_col_base + uint(sn)) + uint4(0u, 1u, 2u, 3u);
            s01 = select(float4(kNegInf), s01 * kScale2,
                         v1 && (c0 < max_valid_kv) && (c0 <= qpos1));
          }
          float m1 = max(m1_b, max(max(s01.x, s01.y), max(s01.z, s01.w)));
          m1 = max(m1, simd_shuffle_xor(m1, ushort(1)));
          m1 = max(m1, simd_shuffle_xor(m1, ushort(8)));
          const float nm1 = max(max_s1, m1);
          fac1 = (max_s1 <= kNegInfHalf) ? 0.0f : fast::exp2(max_s1 - nm1);
          max_s1 = nm1;
          sum_s1 *= fac1;
          float4 p01 = full_cf
                           ? fast::exp2(s01 - nm1)
                           : select(fast::exp2(s01 - nm1), float4(0.0f),
                                    (nm1 <= kNegInfHalf) || (s01 <= kNegInfHalf));
          float ts1 = (p01.x + p01.y) + (p01.z + p01.w);
          ts1 += simd_shuffle_xor(ts1, ushort(1));
          ts1 += simd_shuffle_xor(ts1, ushort(8));
          sum_s1 += ts1;
          tg_mem.xchg[row_group][0][lane].bcast.p01 = half4(p01);
          tg_mem.xchg[row_group][0][lane].bcast.fac = float2(fac0, fac1);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        {
          const float4 s10 = tg_mem.xchg[row_group][1][lane].f4[2];
          float4 p10 = full_cf
                           ? fast::exp2(s10 - max_s0)
                           : select(fast::exp2(s10 - max_s0), float4(0.0f),
                                    (max_s0 <= kNegInfHalf) || (s10 <= kNegInfHalf));
          float ts0 = (p10.x + p10.y) + (p10.z + p10.w);
          ts0 += simd_shuffle_xor(ts0, ushort(1));
          ts0 += simd_shuffle_xor(ts0, ushort(8));
          sum_s0 += ts0;
          tg_mem.xchg[row_group][0][lane].bcast.p10 = half4(p10);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        {
          const float4 s11 = tg_mem.xchg[row_group][1][lane].f4[3];
          float4 p11 = full_cf
                           ? fast::exp2(s11 - max_s1)
                           : select(fast::exp2(s11 - max_s1), float4(0.0f),
                                    (max_s1 <= kNegInfHalf) || (s11 <= kNegInfHalf));
          float ts1 = (p11.x + p11.y) + (p11.z + p11.w);
          ts1 += simd_shuffle_xor(ts1, ushort(1));
          ts1 += simd_shuffle_xor(ts1, ushort(8));
          sum_s1 += ts1;
          tg_mem.xchg[row_group][0][lane].bcast.p11 = half4(p11);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      // WM=3 (12.00 KiB <= 14.00 KiB): 0-ULP bit-exact with WM=2 via 4 x 32 B slots!
      float m0_a = kNegInf, m1_a = kNegInf;
      F8 S;
      #pragma clang loop unroll(disable)
      for (uint h2 = 0u; h2 < 2u; ++h2) {
        device const uchar *kp =
            cache_key + ulong(phys_page) * ulong(page_bytes_u32);
        device const ushort *k_cg =
            reinterpret_cast<device const ushort *>(kp + grp_code_off_u32);
        device const KvAffine4VecMeta *k_meta =
            reinterpret_cast<device const KvAffine4VecMeta *>(
                kp + p.key_value_heads * (p.page_tokens * 128u)) +
            ulong(kvh) * p.page_tokens;
        const uint row_off = h2 * 16u;
        const uint r0 = sub_off + row_off + uint(sm), r1 = r0 + 8u;
        const bool ok0 = (short(int(row_off) + int(sm)) < valid_k);
        const bool ok1 = (short(int(row_off) + int(sm) + 8) < valid_k);
        const half s0 = ok0 ? k_meta[r0].scale[aff_grp] : 0.0h;
        const half z0 = ok0 ? k_meta[r0].zero[aff_grp] : 0.0h;
        const half s1 = ok1 ? k_meta[r1].scale[aff_grp] : 0.0h;
        const half z1 = ok1 ? k_meta[r1].zero[aff_grp] : 0.0h;
        device const ushort *p0 = k_cg + (ok0 ? r0 : sub_off) * 32u + sn_u16;
        device const ushort *p1 = k_cg + (ok1 ? r1 : sub_off) * 32u + sn_u16;
        S = F8(0.0f);
        {
          const H8 k0 = dequant_ptr_aff4_h8(p0, p1, s0, z0, s1, z1, 0u);
          const H8 k1 = dequant_ptr_aff4_h8(p0, p1, s0, z0, s1, z1, 4u);
          nax_mma_16x16x32<half, true>(S, Q0, Q1, k0, k1);
        }
        {
          const H8 k2 = dequant_ptr_aff4_h8(p0, p1, s0, z0, s1, z1, 8u);
          const H8 k3 = dequant_ptr_aff4_h8(p0, p1, s0, z0, s1, z1, 12u);
          nax_mma_16x16x32<half, true>(S, Q2, Q3, k2, k3);
        }
        if (d_part > 0u) {
          tg_mem.xchg[row_group][d_part - 1u][lane].f4[0] =
              float4(S[0], S[1], S[2], S[3]);
          tg_mem.xchg[row_group][d_part - 1u][lane].f4[1] =
              float4(S[4], S[5], S[6], S[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (h2 == 0u) {
          if (d_part == 0u) {
            {
              float4 s00 =
                  (float4(S[0], S[1], S[2], S[3]) +
                   tg_mem.xchg[row_group][0][lane].f4[0]) +
                  (tg_mem.xchg[row_group][1][lane].f4[0] +
                   tg_mem.xchg[row_group][2][lane].f4[0]);
              if (full_cf) {
                s00 *= kScale2;
              } else {
                const bool v0 = (row0_p & 1u) != 0u;
                const uint4 c0 =
                    uint4(kb_col_base + uint(sn)) + uint4(0u, 1u, 2u, 3u);
                s00 = select(float4(kNegInf), s00 * kScale2,
                             v0 && (c0 < max_valid_kv) && (c0 <= qpos0));
              }
              tg_mem.xchg[row_group][3][lane].f4[0] = s00;
              m0_a = max(max(s00.x, s00.y), max(s00.z, s00.w));
            }
            {
              float4 s01 =
                  (float4(S[4], S[5], S[6], S[7]) +
                   tg_mem.xchg[row_group][0][lane].f4[1]) +
                  (tg_mem.xchg[row_group][1][lane].f4[1] +
                   tg_mem.xchg[row_group][2][lane].f4[1]);
              if (full_cf) {
                s01 *= kScale2;
              } else {
                const bool v1 = (row1_p & 1u) != 0u;
                const uint4 c0 =
                    uint4(kb_col_base + uint(sn)) + uint4(0u, 1u, 2u, 3u);
                s01 = select(float4(kNegInf), s01 * kScale2,
                             v1 && (c0 < max_valid_kv) && (c0 <= qpos1));
              }
              tg_mem.xchg[row_group][3][lane].f4[1] = s01;
              m1_a = max(max(s01.x, s01.y), max(s01.z, s01.w));
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }

      if (d_part == 0u) {
        float m0_b, m1_b;
        {
          float4 s10 =
              (float4(S[0], S[1], S[2], S[3]) +
               tg_mem.xchg[row_group][0][lane].f4[0]) +
              (tg_mem.xchg[row_group][1][lane].f4[0] +
               tg_mem.xchg[row_group][2][lane].f4[0]);
          if (full_cf) {
            s10 *= kScale2;
          } else {
            const bool v0 = (row0_p & 1u) != 0u;
            const uint4 c1 =
                uint4(kb_col_base + 16u + uint(sn)) + uint4(0u, 1u, 2u, 3u);
            s10 = select(float4(kNegInf), s10 * kScale2,
                         v0 && (c1 < max_valid_kv) && (c1 <= qpos0));
          }
          tg_mem.xchg[row_group][2][lane].f4[0] = s10;
          m0_b = max(max(s10.x, s10.y), max(s10.z, s10.w));
        }
        {
          float4 s11 =
              (float4(S[4], S[5], S[6], S[7]) +
               tg_mem.xchg[row_group][0][lane].f4[1]) +
              (tg_mem.xchg[row_group][1][lane].f4[1] +
               tg_mem.xchg[row_group][2][lane].f4[1]);
          if (full_cf) {
            s11 *= kScale2;
          } else {
            const bool v1 = (row1_p & 1u) != 0u;
            const uint4 c1 =
                uint4(kb_col_base + 16u + uint(sn)) + uint4(0u, 1u, 2u, 3u);
            s11 = select(float4(kNegInf), s11 * kScale2,
                         v1 && (c1 < max_valid_kv) && (c1 <= qpos1));
          }
          tg_mem.xchg[row_group][2][lane].f4[1] = s11;
          m1_b = max(max(s11.x, s11.y), max(s11.z, s11.w));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float fac0, fac1;
        {
          const float4 s00 = tg_mem.xchg[row_group][3][lane].f4[0];
          float m0 = max(m0_b, m0_a);
          m0 = max(m0, simd_shuffle_xor(m0, ushort(1)));
          m0 = max(m0, simd_shuffle_xor(m0, ushort(8)));
          const float nm0 = max(max_s0, m0);
          fac0 = (max_s0 <= kNegInfHalf) ? 0.0f : fast::exp2(max_s0 - nm0);
          max_s0 = nm0;
          sum_s0 *= fac0;
          float4 p00 = full_cf
                           ? fast::exp2(s00 - nm0)
                           : select(fast::exp2(s00 - nm0), float4(0.0f),
                                    (nm0 <= kNegInfHalf) || (s00 <= kNegInfHalf));
          float ts0 = (p00.x + p00.y) + (p00.z + p00.w);
          ts0 += simd_shuffle_xor(ts0, ushort(1));
          ts0 += simd_shuffle_xor(ts0, ushort(8));
          sum_s0 += ts0;
          tg_mem.xchg[row_group][0][lane].bcast.p0 = half4(p00);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        {
          const float4 s01 = tg_mem.xchg[row_group][3][lane].f4[1];
          float m1 = max(m1_b, m1_a);
          m1 = max(m1, simd_shuffle_xor(m1, ushort(1)));
          m1 = max(m1, simd_shuffle_xor(m1, ushort(8)));
          const float nm1 = max(max_s1, m1);
          fac1 = (max_s1 <= kNegInfHalf) ? 0.0f : fast::exp2(max_s1 - nm1);
          max_s1 = nm1;
          sum_s1 *= fac1;
          float4 p01 = full_cf
                           ? fast::exp2(s01 - nm1)
                           : select(fast::exp2(s01 - nm1), float4(0.0f),
                                    (nm1 <= kNegInfHalf) || (s01 <= kNegInfHalf));
          float ts1 = (p01.x + p01.y) + (p01.z + p01.w);
          ts1 += simd_shuffle_xor(ts1, ushort(1));
          ts1 += simd_shuffle_xor(ts1, ushort(8));
          sum_s1 += ts1;
          tg_mem.xchg[row_group][0][lane].bcast.p1 = half4(p01);
          tg_mem.xchg[row_group][0][lane].bcast.fac = float2(fac0, fac1);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        {
          const float4 s10 = tg_mem.xchg[row_group][2][lane].f4[0];
          float4 p10 = full_cf
                           ? fast::exp2(s10 - max_s0)
                           : select(fast::exp2(s10 - max_s0), float4(0.0f),
                                    (max_s0 <= kNegInfHalf) || (s10 <= kNegInfHalf));
          float ts0 = (p10.x + p10.y) + (p10.z + p10.w);
          ts0 += simd_shuffle_xor(ts0, ushort(1));
          ts0 += simd_shuffle_xor(ts0, ushort(8));
          sum_s0 += ts0;
          tg_mem.xchg[row_group][1][lane].bcast.p0 = half4(p10);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        {
          const float4 s11 = tg_mem.xchg[row_group][2][lane].f4[1];
          float4 p11 = full_cf
                           ? fast::exp2(s11 - max_s1)
                           : select(fast::exp2(s11 - max_s1), float4(0.0f),
                                    (max_s1 <= kNegInfHalf) || (s11 <= kNegInfHalf));
          float ts1 = (p11.x + p11.y) + (p11.z + p11.w);
          ts1 += simd_shuffle_xor(ts1, ushort(1));
          ts1 += simd_shuffle_xor(ts1, ushort(8));
          sum_s1 += ts1;
          tg_mem.xchg[row_group][1][lane].bcast.p1 = half4(p11);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // PV Half 0 & Half 1 via compact non-unrolled loop (0 live-range overlap!)
    {
      const float2 fc = tg_mem.xchg[row_group][0][lane].bcast.fac;
      const F8 fv(fc.x, fc.x, fc.x, fc.x, fc.y, fc.y, fc.y, fc.y);
      O0 *= fv;
      O1 *= fv;
      O2 *= fv;
      O3 *= fv;

      #pragma clang loop unroll(disable)
      for (uint h2 = 0u; h2 < 2u; ++h2) {
        half4 hp0, hp1;
        if constexpr (WM == 2u) {
          hp0 = (h2 == 0u) ? tg_mem.xchg[row_group][0][lane].bcast.p00
                           : tg_mem.xchg[row_group][0][lane].bcast.p10;
          hp1 = (h2 == 0u) ? tg_mem.xchg[row_group][0][lane].bcast.p01
                           : tg_mem.xchg[row_group][0][lane].bcast.p11;
        } else {
          hp0 = (h2 == 0u) ? tg_mem.xchg[row_group][0][lane].bcast.p0
                           : tg_mem.xchg[row_group][1][lane].bcast.p0;
          hp1 = (h2 == 0u) ? tg_mem.xchg[row_group][0][lane].bcast.p1
                           : tg_mem.xchg[row_group][1][lane].bcast.p1;
        }
        const H8 P_cur(hp0.x, hp0.y, hp0.z, hp0.w, hp1.x, hp1.y, hp1.z, hp1.w);
        device const uchar *vp =
            cache_value + ulong(phys_page) * ulong(page_bytes_u32);
        device const ushort *v_cg =
            reinterpret_cast<device const ushort *>(vp + grp_code_off_u32);
        device const KvAffine4VecMeta *v_meta =
            reinterpret_cast<device const KvAffine4VecMeta *>(
                vp + p.key_value_heads * (p.page_tokens * 128u)) +
            ulong(kvh) * p.page_tokens;
        const uint row_off = h2 * 16u;
        const uint r0 = sub_off + row_off + uint(sm), r1 = r0 + 8u;
        const bool ok0 = (short(int(row_off) + int(sm)) < valid_k);
        const bool ok1 = (short(int(row_off) + int(sm) + 8) < valid_k);
        const half s0 = ok0 ? v_meta[r0].scale[aff_grp] : 0.0h;
        const half z0 = ok0 ? v_meta[r0].zero[aff_grp] : 0.0h;
        const half s1 = ok1 ? v_meta[r1].scale[aff_grp] : 0.0h;
        const half z1 = ok1 ? v_meta[r1].zero[aff_grp] : 0.0h;
        device const ushort *p0 = v_cg + (ok0 ? r0 : sub_off) * 32u + sn_u16;
        device const ushort *p1 = v_cg + (ok1 ? r1 : sub_off) * 32u + sn_u16;
        {
          const H8 v0 = dequant_ptr_aff4_h8(p0, p1, s0, z0, s1, z1, 0u);
          const H8 v1 = dequant_ptr_aff4_h8(p0, p1, s0, z0, s1, z1, 4u);
          nax_mma_16x32x16_nn<half>(O0, O1, P_cur, v0, v1);
        }
        {
          const H8 v2 = dequant_ptr_aff4_h8(p0, p1, s0, z0, s1, z1, 8u);
          const H8 v3 = dequant_ptr_aff4_h8(p0, p1, s0, z0, s1, z1, 12u);
          nax_mma_16x32x16_nn<half>(O2, O3, P_cur, v2, v3);
        }
      }
    }
    if (kb + 1u < nk_blocks) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  #undef AFF4_BK32_LOAD_Q

  // Broadcast final (rcp0, rcp1) from d_part == 0 to d_part != 0.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float rcp0 = 0.0f;
  float rcp1 = 0.0f;
  if (d_part == 0u) {
    rcp0 = (sum_s0 > 0.0f) ? (1.0f / sum_s0) : 0.0f;
    rcp1 = (sum_s1 > 0.0f) ? (1.0f / sum_s1) : 0.0f;
    tg_mem.xchg[row_group][0][lane].bcast.fac = float2(rcp0, rcp1);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (d_part != 0u) {
    const float2 r = tg_mem.xchg[row_group][0][lane].bcast.fac;
    rcp0 = r.x;
    rcp1 = r.y;
  }

  const bool ep_qv0 = (row0_p & 1u) != 0u;
  const bool ep_qv1 = (row1_p & 1u) != 0u;
  if (!ep_qv0 && !ep_qv1) {
    return;
  }
  const uint ep_tok0 = row0_p >> 8u;
  const uint ep_qh0 = (row0_p >> 1u) & 0x7Fu;
  const uint ep_tok1 = row1_p >> 8u;
  const uint ep_qh1 = (row1_p >> 1u) & 0x7Fu;

  device const bfloat *g_row0 =
      gate + ulong(ep_tok0) * p.gate_token_stride +
      ulong(ep_qh0) * p.gate_head_stride + d_offset + uint(sn);
  device const bfloat *g_row1 =
      gate + ulong(ep_tok1) * p.gate_token_stride +
      ulong(ep_qh1) * p.gate_head_stride + d_offset + uint(sn);
  device bfloat *o_row0 =
      output + (ulong(ep_tok0) * p.query_heads + ep_qh0) * BD + d_offset +
      uint(sn);
  device bfloat *o_row1 =
      output + (ulong(ep_tok1) * p.query_heads + ep_qh1) * BD + d_offset +
      uint(sn);

  #define AFF4_BK32_STORE_O(OREG, OFF_C)                                       \
    do {                                                                       \
      if (ep_qv0) {                                                            \
        float4 o0_f =                                                          \
            float4((OREG)[0], (OREG)[1], (OREG)[2], (OREG)[3]) * rcp0;         \
        if (p.gate_head_stride != 0u) {                                        \
          ushort4 gu0 =                                                        \
              *reinterpret_cast<device const ushort4 *>(g_row0 + (OFF_C));     \
          if (!warp_full_rows) {                                               \
            gu0 = gqa_clean_bf4_u16(gu0);                                      \
          }                                                                    \
          const float4 g0_f = float4(as_type<bfloat4>(gu0));                   \
          o0_f /= (float4(1.0f) + exp(-g0_f));                                 \
        }                                                                      \
        *reinterpret_cast<device bfloat4 *>(o_row0 + (OFF_C)) = bfloat4(o0_f); \
      }                                                                        \
      if (ep_qv1) {                                                            \
        float4 o1_f =                                                          \
            float4((OREG)[4], (OREG)[5], (OREG)[6], (OREG)[7]) * rcp1;         \
        if (p.gate_head_stride != 0u) {                                        \
          ushort4 gu1 =                                                        \
              *reinterpret_cast<device const ushort4 *>(g_row1 + (OFF_C));     \
          if (!warp_full_rows) {                                               \
            gu1 = gqa_clean_bf4_u16(gu1);                                      \
          }                                                                    \
          const float4 g1_f = float4(as_type<bfloat4>(gu1));                   \
          o1_f /= (float4(1.0f) + exp(-g1_f));                                 \
        }                                                                      \
        *reinterpret_cast<device bfloat4 *>(o_row1 + (OFF_C)) = bfloat4(o1_f); \
      }                                                                        \
    } while (false)
  AFF4_BK32_STORE_O(O0, 0u);
  AFF4_BK32_STORE_O(O1, 16u);
  AFF4_BK32_STORE_O(O2, 32u);
  AFF4_BK32_STORE_O(O3, 48u);
  #undef AFF4_BK32_STORE_O
}

} // namespace affine4_kv

template <bool IsBatched, typename ParamsT>
AFFINE4_ALWAYS_INLINE
static inline void paged_flash_prefill_affine4_hd256_core(
    device const bfloat *query,
    device const bfloat *gate,
    device const uchar *cache_key,
    device const uchar *cache_value,
    device bfloat *output,
    device const uint *page_table,
    device const uint *positions,
    constant ParamsT &p,
    threadgroup affine4_kv::FlashGqaBk32TgStorageHalf<2u> &tg_mem,
    ushort lane,
    ushort sg,
    uint3 tg) {
  constexpr uint BQ = 64u;
  constexpr uint BK = 32u;

  uint tokens = 0u;
  if constexpr (IsBatched) {
    tokens = p.widths[tg.z];
  } else {
    tokens = p.tokens;
  }
  if (p.query_heads == 0u || p.key_value_heads == 0u || tokens == 0u) {
    return;
  }
  const uint n_q_blocks = (tokens + BQ - 1u) / BQ;
  if (tg.y / p.query_heads >= n_q_blocks) {
    return;
  }

  #pragma clang loop unroll(disable)
  for (uint sub = 0u; sub < 2u; ++sub) {
    uint row_off = 0u;
    uint cur_tokens = 0u;
    if constexpr (IsBatched) {
      row_off = p.row_offsets[tg.z];
      cur_tokens = p.widths[tg.z];
    } else {
      cur_tokens = p.tokens;
    }
    const uint nqb = (cur_tokens + BQ - 1u) / BQ;
    const uint q_blk_rev = tg.y / p.query_heads;
    const uint qh = tg.y - q_blk_rev * p.query_heads;
    const uint q_blk = (nqb - 1u) - q_blk_rev;
    const uint sub_base = q_blk * BQ + sub * 32u;
    if (sub_base >= cur_tokens) {
      break;
    }
    if (sub > 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint repeat = p.query_heads / p.key_value_heads;
    const uint kvh = qh / repeat;
    const uint flat_tid = uint(sg) * 32u + uint(lane);
    const uint row_group = uint(sg) >> 2u;
    const short2 sc = affine4_kv::Frag16x16Aff4::get_coord(lane);

    const uint active_rows = min(32u, cur_tokens - sub_base);
    threadgroup uint *tg_q_pos =
        reinterpret_cast<threadgroup uint *>(tg_mem.xchg);
    if (flat_tid < active_rows) {
      tg_q_pos[flat_tid] = positions[row_off + sub_base + flat_tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint max_valid_kv = 0u;
    uint min_q_pos = 0xffffffffu;
    for (uint r = 0u; r < active_rows; ++r) {
      const uint pos = tg_q_pos[r];
      max_valid_kv = max(max_valid_kv, pos + 1u);
      min_q_pos = min(min_q_pos, pos);
    }
    const uint nk_blocks = (max_valid_kv + BK - 1u) / BK;
    const uint kb_min_causal = min_q_pos / BK;

    const uint tm = row_group * 16u;
    const bool warp_full_rows = (int(active_rows) - int(tm) >= 16);
    const uint r0 = tm + uint(sc.y);
    const uint r1 = tm + 8u + uint(sc.y);
    const bool qv0 = (r0 < active_rows);
    const bool qv1 = (r1 < active_rows);
    const uint tok0 = row_off + (qv0 ? (sub_base + r0) : sub_base);
    const uint tok1 = row_off + (qv1 ? (sub_base + r1) : sub_base);
    const uint qpos0 = qv0 ? tg_q_pos[r0] : 0u;
    const uint qpos1 = qv1 ? tg_q_pos[r1] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    affine4_kv::flash_bk32_wn4_affine4_hd256_core<2u, false, ParamsT>(
        query, gate, cache_key, cache_value, output, page_table, p, tg_mem,
        kvh, nk_blocks, max_valid_kv, kb_min_causal, tok0, qh,
        qpos0, qv0, tok1, qh, qpos1, qv1, warp_full_rows, lane, sg);
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_paged_flash_prefill_affine4_g128_hd256(
    device const bfloat *query [[buffer(0)]],
    device const bfloat *gate [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device bfloat *output [[buffer(4)]],
    device const uint *page_table [[buffer(5)]],
    device const uint *positions [[buffer(6)]],
    constant PagedAttentionParams &p [[buffer(7)]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  alignas(16) threadgroup affine4_kv::FlashGqaBk32TgStorageHalf<2u> tg_mem;
  paged_flash_prefill_affine4_hd256_core<false>(
      query, gate, cache_key, cache_value, output, page_table, positions, p,
      tg_mem, lane, sg, tg);
}

// Batched B=2..8 Zero-Spill WN=4 Affine4Group128 Flash-Prefill (HD == 256)
// Grid (threads): width = 256, height = ceil(max_w/64) * QH, depth = B
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_paged_flash_prefill_batched_affine4_g128_hd256(
    device const bfloat *query [[buffer(0)]],
    device const bfloat *gate [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device bfloat *output [[buffer(4)]],
    device const uint *positions [[buffer(5)]],
    device const uint *pt0 [[buffer(6)]],
    device const uint *pt1 [[buffer(7)]],
    device const uint *pt2 [[buffer(8)]],
    device const uint *pt3 [[buffer(9)]],
    device const uint *pt4 [[buffer(10)]],
    device const uint *pt5 [[buffer(11)]],
    device const uint *pt6 [[buffer(12)]],
    device const uint *pt7 [[buffer(13)]],
    constant BatchedPagedAttentionParams &p [[buffer(14)]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint slot = tg.z;
  if (slot >= p.batch_size) {
    return;
  }
  device const uint *slot_pt =
      affine4_kv::select_pt8(slot, pt0, pt1, pt2, pt3, pt4, pt5, pt6, pt7);
  alignas(16) threadgroup affine4_kv::FlashGqaBk32TgStorageHalf<2u> tg_mem;
  paged_flash_prefill_affine4_hd256_core<true>(
      query, gate, cache_key, cache_value, output, slot_pt, positions, p,
      tg_mem, lane, sg, tg);
}

// ============================================================================
// 6. Preserved Non-Split (!split) and HD == 128 Compatibility Paths
// ============================================================================
[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_paged_causal_attention_affine4_g128_hd256(
    device const bfloat *query [[buffer(0)]],
    device const bfloat *gate [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device bfloat *output [[buffer(4)]],
    device const uint *page_table [[buffer(5)]],
    device const uint *positions [[buffer(6)]],
    constant PagedAttentionParams &params [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float tg_dot[2u];
  const uint repeat = params.query_heads / params.key_value_heads;
  if (repeat == 0u || repeat > 16u) {
    return;
  }
  const uint bq = 16u / repeat;
  const uint kvh = tg.y % params.key_value_heads;
  const uint t_base = (tg.y / params.key_value_heads) * bq;
  if (t_base >= params.tokens) {
    return;
  }
  affine4_kv::run_affine4_compat_core<256u, 2u, false>(
      query, gate, cache_key, cache_value, output, nullptr, nullptr, nullptr,
      page_table, positions, params.query_heads, params.key_value_heads,
      params.tokens, params.page_tokens, params.query_token_stride,
      params.query_head_stride, params.gate_token_stride,
      params.gate_head_stride, 1u, 0u, 0u, t_base, bq, kvh, tg_dot, lane, sg);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_paged_causal_attention_affine4_g128_hd128(
    device const bfloat *query [[buffer(0)]],
    device const bfloat *gate [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device bfloat *output [[buffer(4)]],
    device const uint *page_table [[buffer(5)]],
    device const uint *positions [[buffer(6)]],
    constant PagedAttentionParams &params [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float tg_dot[1u];
  const uint repeat = params.query_heads / params.key_value_heads;
  if (repeat == 0u || repeat > 16u) {
    return;
  }
  const uint bq = 16u / repeat;
  const uint kvh = tg.y % params.key_value_heads;
  const uint t_base = (tg.y / params.key_value_heads) * bq;
  if (t_base >= params.tokens) {
    return;
  }
  affine4_kv::run_affine4_compat_core<128u, 1u, false>(
      query, gate, cache_key, cache_value, output, nullptr, nullptr, nullptr,
      page_table, positions, params.query_heads, params.key_value_heads,
      params.tokens, params.page_tokens, params.query_token_stride,
      params.query_head_stride, params.gate_token_stride,
      params.gate_head_stride, 1u, 0u, 0u, t_base, bq, kvh, tg_dot, lane, sg);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_paged_attention_affine4_g128_split_partial_hd128(
    device const bfloat *query [[buffer(0)]],
    device const uchar *cache_key [[buffer(1)]],
    device const uchar *cache_value [[buffer(2)]],
    device float *partial_max [[buffer(3)]],
    device float *partial_sum [[buffer(4)]],
    device float *partial_output [[buffer(5)]],
    device const uint *page_table [[buffer(6)]],
    device const uint *positions [[buffer(7)]],
    constant PagedSplitAttentionParams &p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float tg_dot[1u];
  const uint split = tg.x;
  const uint repeat = p.query_heads / p.key_value_heads;
  if (split >= p.split_count || repeat == 0u || repeat > 16u) {
    return;
  }
  const uint bq = 16u / repeat;
  const uint kvh = tg.y % p.key_value_heads;
  const uint t_base = (tg.y / p.key_value_heads) * bq;
  if (t_base >= p.tokens) {
    return;
  }
  affine4_kv::run_affine4_compat_core<128u, 1u, true>(
      query, nullptr, cache_key, cache_value, nullptr, partial_max, partial_sum,
      partial_output, page_table, positions, p.query_heads, p.key_value_heads,
      p.tokens, p.page_tokens, p.query_token_stride, p.query_head_stride, 0u,
      0u, p.split_count, p.split_tokens, split, t_base, bq, kvh, tg_dot, lane,
      sg);
}

// Preserved HD == 128 split merge (fast-math-safe: uses kNegInfHalf).
kernel void omlx_m5_paged_attention_affine4_g128_split_merge(
    device const bfloat *gate [[buffer(0)]],
    device const float *partial_max [[buffer(1)]],
    device const float *partial_sum [[buffer(2)]],
    device const float *partial_output [[buffer(3)]],
    device bfloat *output [[buffer(4)]],
    constant PagedSplitAttentionParams &params [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint logical_head = tg.y;
  const uint token = logical_head / params.query_heads;
  if (token >= params.tokens) {
    return;
  }
  const uint query_head = logical_head - token * params.query_heads;
  const uint values_per_lane = (params.head_dim + 31u) / 32u;
  float acc[8];
  for (uint i = 0u; i < values_per_lane; ++i) {
    acc[i] = 0.0f;
  }

  float m_run = affine4_kv::kNegInf;
  float l_run = 0.0f;
  const ulong base_record = ulong(logical_head) * params.split_count;
  for (uint s = 0u; s < params.split_count; ++s) {
    const ulong rec = base_record + s;
    const float m_s = partial_max[rec];
    if (m_s > affine4_kv::kNegInfHalf) {
      const float new_m = max(m_run, m_s);
      const float w_old =
          (m_run <= affine4_kv::kNegInfHalf) ? 0.0f : exp(m_run - new_m);
      const float w_new = exp(m_s - new_m);
      m_run = new_m;
      l_run = fma(l_run, w_old, partial_sum[rec] * w_new);
      device const float *part_o = partial_output + rec * params.head_dim;
      for (uint i = 0u; i < values_per_lane; ++i) {
        const uint d = lane + i * 32u;
        if (d < params.head_dim) {
          acc[i] = fma(acc[i], w_old, part_o[d] * w_new);
        }
      }
    }
  }

  device const bfloat *gate_row =
      gate + ulong(token) * params.gate_token_stride +
      ulong(query_head) * params.gate_head_stride;
  device bfloat *out_row = output + ulong(logical_head) * params.head_dim;
  for (uint i = 0u; i < values_per_lane; ++i) {
    const uint d = lane + i * 32u;
    if (d < params.head_dim) {
      float norm_o = (l_run > 0.0f) ? (acc[i] / l_run) : 0.0f;
      if (params.gate_head_stride != 0u) {
        const float g_val = float(gate_row[d]);
        norm_o /= (1.0f + exp(-g_val));
      }
      out_row[d] = bfloat(norm_o);
    }
  }
}

// ============================================================================
// 7. WP3.2 BK=32, WN=4 Direct-L1 Zero-Spill GQA Flash-Prefill
//    (Affine4Group128 KV, HD == 256):
//    - Flattened (q_tok, h_sub) packing: 100% row fill on G=6 (27B) & G=8 (35B)!
//    - LPT Reverse m_blk + kvh-minor scheduling (0 atomics, ICB-safe)
//    - WM=2: 14.00 KiB exact (256 thr, 2 TGs/core, 0 B spills, 63.9–65.5 TF!)
//    - WM=3: 12.00 KiB exact (384 thr, <= 14.00 KiB, 0 B spills!)
//    - 0-ULP bit-exact parity across WM=2, WM=3, and single-head hd256!
// ============================================================================
namespace affine4_kv {

template <uint WM>
AFFINE4_ALWAYS_INLINE
static inline void paged_flash_prefill_gqa_wn4_affine4_hd256_impl(
    device const bfloat *query, device const bfloat *gate,
    device const uchar *cache_key, device const uchar *cache_value,
    device bfloat *output, device const uint *page_table,
    device const uint *positions, constant PagedAttentionParams &p,
    threadgroup FlashGqaBk32TgStorageHalf<WM> &tg_mem, ushort lane, ushort sg,
    uint3 tg) {
  constexpr uint BK = 32u;
  constexpr uint WN = 4u;
  constexpr uint M_TILE = WM * 16u;

  if (p.tokens == 0u || p.query_heads == 0u || p.key_value_heads == 0u) {
    return;
  }
  const uint repeat = p.query_heads / p.key_value_heads;
  if (repeat == 0u || repeat > 16u) {
    return;
  }
  const uint m_total = p.tokens * repeat;
  const uint n_m_blocks = (m_total + M_TILE - 1u) / M_TILE;

  // LPT Reverse m_blk + kvh-minor mapping (longest causal blocks launch first).
  const uint m_blk_rev = tg.y / p.key_value_heads;
  const uint kvh = tg.y - m_blk_rev * p.key_value_heads;
  if (m_blk_rev >= n_m_blocks) {
    return;
  }
  const uint m_blk = (n_m_blocks - 1u) - m_blk_rev;
  const uint m_base = m_blk * M_TILE;
  const uint active_m_rows = min(M_TILE, m_total - m_base);

  const uint first_tok = m_base / repeat;
  const uint last_tok = (m_base + active_m_rows - 1u) / repeat;
  const uint num_toks = last_tok - first_tok + 1u;

  const uint flat_tid = uint(sg) * 32u + uint(lane);
  threadgroup uint *tg_q_pos =
      reinterpret_cast<threadgroup uint *>(tg_mem.xchg);
  if (flat_tid < num_toks) {
    tg_q_pos[flat_tid] = positions[first_tok + flat_tid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint max_valid_kv = 0u;
  uint min_q_pos = 0xffffffffu;
  for (uint r = 0u; r < num_toks; ++r) {
    const uint pos = tg_q_pos[r];
    max_valid_kv = max(max_valid_kv, pos + 1u);
    min_q_pos = min(min_q_pos, pos);
  }
  const uint nk_blocks = (max_valid_kv + BK - 1u) / BK;
  const uint kb_min_causal = min_q_pos / BK;

  const uint row_group = uint(sg) / WN;
  const uint tm = row_group * 16u;
  const bool warp_full_rows = (int(active_m_rows) - int(tm) >= 16);
  const short2 sc = Frag16x16Aff4::get_coord(lane);

  const uint m_off_base = m_base - first_tok * repeat; // < repeat <= 16
  const uint local_r0 = tm + uint(sc.y);
  const uint local_r1 = tm + 8u + uint(sc.y);
  const bool qv0 = (local_r0 < active_m_rows);
  const bool qv1 = (local_r1 < active_m_rows);
  uint tok_rel0 = 0u, g0 = 0u, tok_rel1 = 0u, g1 = 0u;
  if (qv0) {
    fast_divmod_g(m_off_base + local_r0, repeat, tok_rel0, g0);
  }
  if (qv1) {
    fast_divmod_g(m_off_base + local_r1, repeat, tok_rel1, g1);
  }
  const uint tok0 = first_tok + tok_rel0;
  const uint tok1 = first_tok + tok_rel1;
  const uint qh0 = kvh * repeat + g0;
  const uint qh1 = kvh * repeat + g1;
  const uint qpos0 = qv0 ? tg_q_pos[tok_rel0] : 0u;
  const uint qpos1 = qv1 ? tg_q_pos[tok_rel1] : 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  flash_bk32_wn4_affine4_hd256_core<WM>(
      query, gate, cache_key, cache_value, output, page_table, p, tg_mem,
      kvh, nk_blocks, max_valid_kv, kb_min_causal, tok0, qh0, qpos0,
      qv0, tok1, qh1, qpos1, qv1, warp_full_rows, lane, sg);
}

} // namespace affine4_kv

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_paged_flash_prefill_gqa_bk16_wn4_affine4_g128_hd256_wm2(
    device const bfloat *query [[buffer(0)]],
    device const bfloat *gate [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device bfloat *output [[buffer(4)]],
    device const uint *page_table [[buffer(5)]],
    device const uint *positions [[buffer(6)]],
    constant PagedAttentionParams &p [[buffer(7)]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  alignas(16) threadgroup affine4_kv::FlashGqaBk32TgStorageHalf<2u> tg_mem;
  affine4_kv::paged_flash_prefill_gqa_wn4_affine4_hd256_impl<2u>(
      query, gate, cache_key, cache_value, output, page_table, positions, p,
      tg_mem, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(384)]]
kernel void omlx_m5_paged_flash_prefill_gqa_bk16_wn4_affine4_g128_hd256_wm3(
    device const bfloat *query [[buffer(0)]],
    device const bfloat *gate [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device bfloat *output [[buffer(4)]],
    device const uint *page_table [[buffer(5)]],
    device const uint *positions [[buffer(6)]],
    constant PagedAttentionParams &p [[buffer(7)]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  alignas(16) threadgroup affine4_kv::FlashGqaBk32TgStorageHalf<3u> tg_mem;
  affine4_kv::paged_flash_prefill_gqa_wn4_affine4_hd256_impl<3u>(
      query, gate, cache_key, cache_value, output, page_table, positions, p,
      tg_mem, lane, sg, tg);
}

// [MODEL:Qwen3.8-27B] Phase 6B-2 (WI6.6): Accepted-path KV cache compaction
// (`base_kv_pos + accepted_path[s] -> base_kv_pos + s` for s = 1..count-1).
struct PagedKvCompactParams {
  uint kv_heads;
  uint head_dim;
  uint page_tokens;
  uint base_kv_pos;
  uint count;
  uint pad0;
  uint pad1;
  uint pad2;
};

[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_paged_kv_compact_affine4_g128(
    device uchar *cache_key [[buffer(0)]],
    device uchar *cache_value [[buffer(1)]],
    device const uint *page_table [[buffer(2)]],
    device const uint *accepted_path [[buffer(3)]],
    constant PagedKvCompactParams &p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint kvh = tg.y;
  if (kvh >= p.kv_heads || p.count <= 1u ||
      (p.head_dim != 256u && p.head_dim != 128u)) {
    return;
  }
  const ulong page_bytes =
      affine4_kv::page_byte_stride(p.page_tokens, p.kv_heads, p.head_dim);
  const ulong head_code_bytes =
      ulong(p.page_tokens) * ulong(p.head_dim / 2u);
  const ulong all_codes_bytes = ulong(p.kv_heads) * head_code_bytes;
  const uint max_s = min(p.count, 16u);

  for (uint s = 1u; s < max_s; ++s) {
    const uint src_row = accepted_path[s];
    if (src_row == s || src_row >= 16u) {
      continue;
    }
    const uint dst_pos = p.base_kv_pos + s;
    const uint src_pos = p.base_kv_pos + src_row;
    const uint dst_lp = dst_pos / p.page_tokens;
    const uint dst_w = dst_pos - dst_lp * p.page_tokens;
    const uint dst_pp = page_table[dst_lp];
    const uint src_lp = src_pos / p.page_tokens;
    const uint src_w = src_pos - src_lp * p.page_tokens;
    const uint src_pp = page_table[src_lp];

    device uchar *k_dst_page = cache_key + ulong(dst_pp) * page_bytes;
    device const uchar *k_src_page = cache_key + ulong(src_pp) * page_bytes;
    device uchar *v_dst_page = cache_value + ulong(dst_pp) * page_bytes;
    device const uchar *v_src_page = cache_value + ulong(src_pp) * page_bytes;

    device uchar *k_dst_codes = k_dst_page + ulong(kvh) * head_code_bytes;
    device const uchar *k_src_codes = k_src_page + ulong(kvh) * head_code_bytes;
    device uchar *v_dst_codes = v_dst_page + ulong(kvh) * head_code_bytes;
    device const uchar *v_src_codes = v_src_page + ulong(kvh) * head_code_bytes;

    reinterpret_cast<device ushort *>(k_dst_codes + ulong(dst_w) * 64ul)[lane] =
        reinterpret_cast<device const ushort *>(
            k_src_codes + ulong(src_w) * 64ul)[lane];
    reinterpret_cast<device ushort *>(v_dst_codes + ulong(dst_w) * 64ul)[lane] =
        reinterpret_cast<device const ushort *>(
            v_src_codes + ulong(src_w) * 64ul)[lane];
    if (p.head_dim == 256u) {
      reinterpret_cast<device ushort *>(
          k_dst_codes + (ulong(p.page_tokens) + ulong(dst_w)) * 64ul)[lane] =
          reinterpret_cast<device const ushort *>(
              k_src_codes + (ulong(p.page_tokens) + ulong(src_w)) * 64ul)[lane];
      reinterpret_cast<device ushort *>(
          v_dst_codes + (ulong(p.page_tokens) + ulong(dst_w)) * 64ul)[lane] =
          reinterpret_cast<device const ushort *>(
              v_src_codes + (ulong(p.page_tokens) + ulong(src_w)) * 64ul)[lane];
    }
    if (lane == 0u) {
      reinterpret_cast<device KvAffine4VecMeta *>(k_dst_page + all_codes_bytes)
          [ulong(kvh) * p.page_tokens + dst_w] =
              reinterpret_cast<device const KvAffine4VecMeta *>(
                  k_src_page + all_codes_bytes)[ulong(kvh) * p.page_tokens +
                                                src_w];
      reinterpret_cast<device KvAffine4VecMeta *>(v_dst_page + all_codes_bytes)
          [ulong(kvh) * p.page_tokens + dst_w] =
              reinterpret_cast<device const KvAffine4VecMeta *>(
                  v_src_page + all_codes_bytes)[ulong(kvh) * p.page_tokens +
                                                src_w];
    }
    simdgroup_barrier(mem_flags::mem_device);
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_paged_kv_compact_affine4_g128_slot(
    device uchar *cache_key [[buffer(0)]],
    device uchar *cache_value [[buffer(1)]],
    device const uint *page_table [[buffer(2)]],
    device const uint *accepted_path_slots [[buffer(3)]],
    constant PagedKvCompactParams &p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint kvh = tg.y;
  if (kvh >= p.kv_heads || p.count <= 1u ||
      (p.head_dim != 256u && p.head_dim != 128u)) {
    return;
  }
  const ulong page_bytes =
      affine4_kv::page_byte_stride(p.page_tokens, p.kv_heads, p.head_dim);
  const ulong head_code_bytes =
      ulong(p.page_tokens) * ulong(p.head_dim / 2u);
  const ulong all_codes_bytes = ulong(p.kv_heads) * head_code_bytes;
  const uint max_s = min(p.count, 16u);

  for (uint s = 1u; s < max_s; ++s) {
    const uint src_row = accepted_path_slots[p.pad0 + s];
    if (src_row == s || src_row >= 16u) {
      continue;
    }
    const uint dst_pos = p.base_kv_pos + s;
    const uint src_pos = p.base_kv_pos + src_row;
    const uint dst_lp = dst_pos / p.page_tokens;
    const uint dst_w = dst_pos - dst_lp * p.page_tokens;
    const uint dst_pp = page_table[dst_lp];
    const uint src_lp = src_pos / p.page_tokens;
    const uint src_w = src_pos - src_lp * p.page_tokens;
    const uint src_pp = page_table[src_lp];

    device uchar *k_dst_page = cache_key + ulong(dst_pp) * page_bytes;
    device const uchar *k_src_page = cache_key + ulong(src_pp) * page_bytes;
    device uchar *v_dst_page = cache_value + ulong(dst_pp) * page_bytes;
    device const uchar *v_src_page = cache_value + ulong(src_pp) * page_bytes;

    device uchar *k_dst_codes = k_dst_page + ulong(kvh) * head_code_bytes;
    device const uchar *k_src_codes = k_src_page + ulong(kvh) * head_code_bytes;
    device uchar *v_dst_codes = v_dst_page + ulong(kvh) * head_code_bytes;
    device const uchar *v_src_codes = v_src_page + ulong(kvh) * head_code_bytes;

    reinterpret_cast<device ushort *>(k_dst_codes + ulong(dst_w) * 64ul)[lane] =
        reinterpret_cast<device const ushort *>(
            k_src_codes + ulong(src_w) * 64ul)[lane];
    reinterpret_cast<device ushort *>(v_dst_codes + ulong(dst_w) * 64ul)[lane] =
        reinterpret_cast<device const ushort *>(
            v_src_codes + ulong(src_w) * 64ul)[lane];
    if (p.head_dim == 256u) {
      reinterpret_cast<device ushort *>(
          k_dst_codes + (ulong(p.page_tokens) + ulong(dst_w)) * 64ul)[lane] =
          reinterpret_cast<device const ushort *>(
              k_src_codes + (ulong(p.page_tokens) + ulong(src_w)) * 64ul)[lane];
      reinterpret_cast<device ushort *>(
          v_dst_codes + (ulong(p.page_tokens) + ulong(dst_w)) * 64ul)[lane] =
          reinterpret_cast<device const ushort *>(
              v_src_codes + (ulong(p.page_tokens) + ulong(src_w)) * 64ul)[lane];
    }
    if (lane == 0u) {
      reinterpret_cast<device KvAffine4VecMeta *>(k_dst_page + all_codes_bytes)
          [ulong(kvh) * p.page_tokens + dst_w] =
              reinterpret_cast<device const KvAffine4VecMeta *>(
                  k_src_page + all_codes_bytes)[ulong(kvh) * p.page_tokens +
                                                src_w];
      reinterpret_cast<device KvAffine4VecMeta *>(v_dst_page + all_codes_bytes)
          [ulong(kvh) * p.page_tokens + dst_w] =
              reinterpret_cast<device const KvAffine4VecMeta *>(
                  v_src_page + all_codes_bytes)[ulong(kvh) * p.page_tokens +
                                                src_w];
    }
    simdgroup_barrier(mem_flags::mem_device);
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_paged_kv_compact_bf16_slot(
    device bfloat *cache_key [[buffer(0)]],
    device bfloat *cache_value [[buffer(1)]],
    device const uint *page_table [[buffer(2)]],
    device const uint *accepted_path_slots [[buffer(3)]],
    constant PagedKvCompactParams &p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint kvh = tg.y;
  if (kvh >= p.kv_heads || p.count <= 1u || p.page_tokens == 0u) {
    return;
  }
  const uint max_s = min(p.count, 16u);
  for (uint s = 1u; s < max_s; ++s) {
    const uint src_row = accepted_path_slots[p.pad0 + s];
    if (src_row == s || src_row >= 16u) {
      continue;
    }
    const uint dst_pos = p.base_kv_pos + s;
    const uint src_pos = p.base_kv_pos + src_row;
    const uint dst_lp = dst_pos / p.page_tokens;
    const uint dst_w = dst_pos - dst_lp * p.page_tokens;
    const uint dst_pp = page_table[dst_lp];
    const uint src_lp = src_pos / p.page_tokens;
    const uint src_w = src_pos - src_lp * p.page_tokens;
    const uint src_pp = page_table[src_lp];
    const ulong dst_base =
        ((ulong(dst_pp) * p.page_tokens + dst_w) * p.kv_heads + kvh) *
        p.head_dim;
    const ulong src_base =
        ((ulong(src_pp) * p.page_tokens + src_w) * p.kv_heads + kvh) *
        p.head_dim;
    for (uint d = lane; d < p.head_dim; d += 32u) {
      cache_key[dst_base + d] = cache_key[src_base + d];
      cache_value[dst_base + d] = cache_value[src_base + d];
    }
    simdgroup_barrier(mem_flags::mem_device);
  }
}

// ============================================================================
// 8. [MODEL:Qwen3.8-27B] Stage 9 (WI9.4): GridOrder=2 ((kvh, rblk) innermost)
//    8-SG NAX Split-KV entrypoints delegating to a5_nax_8sg_core<16u, true>
//    (8,768 B TG SRAM, 112 GPR, 0 B spill; 6 row-blocks/KVH share L2/SLC KV).
//    Launch: grid = {KVH * launch_rblks * 256, splits, 1}, tptg = {256}.
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_paged_attention_affine4_g128_nax8sg_split_partial_r16_g2_hd256(
    device const half *q_half [[buffer(0)]],
    device const float *q_sum [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device float *partial_max [[buffer(4)]],
    device float *partial_sum [[buffer(5)]],
    device half *partial_output_half [[buffer(6)]],
    device const uint *page_table [[buffer(7)]],
    device const uint *positions [[buffer(8)]],
    constant PagedSplitAttentionParams &p [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid [[threadgroups_per_grid]]) {
  if (p.key_value_heads == 0u) {
    return;
  }
  const uint launch_rblks = tgs_per_grid.x / p.key_value_heads;
  if (launch_rblks == 0u) {
    return;
  }
  const uint kvh = tg.x / launch_rblks;
  const uint rblk = tg.x - kvh * launch_rblks;
  const uint split = tg.y;
  alignas(16) threadgroup affine4_kv::A5Nax8SgTgStorage<16u> tg_mem;
  affine4_kv::a5_nax_8sg_core<16u, true, false>(
      q_half, q_sum, cache_key, cache_value, partial_max, partial_sum,
      partial_output_half, page_table, positions, p.query_heads,
      p.key_value_heads, p.tokens, p.page_tokens, p.split_count,
      p.split_tokens, launch_rblks * 16u, split, kvh, rblk, 0u, tg_mem,
      lane, sg, nullptr);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_paged_attention_affine4_g128_nax8sg_split_partial_r16_g2_tree_hd256(
    device const half *q_half [[buffer(0)]],
    device const float *q_sum [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device float *partial_max [[buffer(4)]],
    device float *partial_sum [[buffer(5)]],
    device half *partial_output_half [[buffer(6)]],
    device const uint *page_table [[buffer(7)]],
    device const uint *positions [[buffer(8)]],
    device const SpecTreeRow *tree_rows [[buffer(9)]],
    constant PagedSplitAttentionParams &p [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid [[threadgroups_per_grid]]) {
  if (p.key_value_heads == 0u) {
    return;
  }
  const uint launch_rblks = tgs_per_grid.x / p.key_value_heads;
  if (launch_rblks == 0u) {
    return;
  }
  const uint kvh = tg.x / launch_rblks;
  const uint rblk = tg.x - kvh * launch_rblks;
  const uint split = tg.y;
  alignas(16) threadgroup affine4_kv::A5Nax8SgTgStorage<16u> tg_mem;
  affine4_kv::a5_nax_8sg_core<16u, true, true>(
      q_half, q_sum, cache_key, cache_value, partial_max, partial_sum,
      partial_output_half, page_table, positions, p.query_heads,
      p.key_value_heads, p.tokens, p.page_tokens, p.split_count,
      p.split_tokens, launch_rblks * 16u, split, kvh, rblk, 0u, tg_mem,
      lane, sg, tree_rows);
}

// ============================================================================
// 9. [MODEL:Qwen3.8-27B] Stage 9 (WI9.5): Hardware uint4b_format 4-SG 2-Barrier
//    ExactNax Flash-Prefill for Affine4Group128 (0 B spill, 0% PPL loss):
//    - 16x32x128 half*uint4b hardware QK with direct FP32 store to TG SRAM
//    - 128-thread vectorized SoA softmax (2 barriers per 64-tok page)
//    - Branch-free causal-free hot loop + causal tail
//    - 16x64x64 half*uint4b hardware PV
//    - kvh-major SLC tiling + reverse LPT m_blk scheduling
// ============================================================================
namespace affine4_kv {

AFFINE4_ALWAYS_INLINE
inline void u4_flash_divmod(uint x, uint repeat, thread uint &q, thread uint &r) {
  if (repeat == 6u) {
    q = mulhi(x, 0x2aaaaaabU);
    r = x - q * 6u;
  } else {
    q = x / repeat;
    r = x - q * repeat;
  }
}

struct U4Flash4SgSoaTg {
  float sc[2u * 16u * 64u];     // 8,192 B (g=0, g=1 raw QK dot products)
  half p[2u * 16u * 64u];       // 4,096 B (separate scaled P halves)
  half sk0[64u];                //   128 B (K meta scale[0])
  half sk1[64u];                //   128 B (K meta scale[1])
  half zk0[64u];                //   128 B (K meta zero[0])
  half zk1[64u];                //   128 B (K meta zero[1])
  half sv0[64u];                //   128 B (V meta scale[0])
  half sv1[64u];                //   128 B (V meta scale[1])
  half zv0[64u];                //   128 B (V meta zero[0])
  half zv1[64u];                //   128 B (V meta zero[1])
  float q_sum[2u * 16u];        //   128 B
  uint row_ctx[16u];            //    64 B
  float rs[16u];                //    64 B
  float vb[2u * 16u];           //   128 B
};
static_assert(sizeof(U4Flash4SgSoaTg) == 13696u,
              "U4Flash4SgSoaTg size mismatch");
static_assert(sizeof(U4Flash4SgSoaTg) <= kApple10MaxPrefillTgSramBytes,
              "U4Flash4SgSoaTg exceeds 16,384 B Apple10 SRAM limit!");

} // namespace affine4_kv

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_pack_q_half_affine4_g128_hd256(
    device const bfloat *query [[buffer(0)]],
    device half *q_half [[buffer(1)]],
    device float *q_sum [[buffer(2)]],
    constant PagedAttentionParams &p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (p.tokens == 0u || p.key_value_heads == 0u) {
    return;
  }
  const uint repeat = p.query_heads / p.key_value_heads;
  if (repeat == 0u || repeat > 16u) {
    return;
  }
  const uint m_total = p.tokens * repeat;
  const uint r_stride = ((m_total + 63u) & ~63u);
  const uint n_m_blocks = (m_total + 15u) / 16u;
  const uint kvh = tg.y / n_m_blocks;
  const uint rblk = tg.y - kvh * n_m_blocks;
  if (kvh >= p.key_value_heads) {
    return;
  }
  const uint m_base = rblk * 16u;
  constexpr float kHalfMax = 65504.0f;
  AFFINE4_UNROLL
  for (uint r_it = 0u; r_it < 4u; ++r_it) {
    const uint m_glob = m_base + sg * 4u + r_it;
    const bool valid = (m_glob < m_total);
    uint tok = 0u;
    uint gsub = 0u;
    if (valid) {
      affine4_kv::u4_flash_divmod(m_glob, repeat, tok, gsub);
    }
    const uint qh = kvh * repeat + gsub;
    device const bfloat *q_src =
        query + ulong(tok) * ulong(p.query_token_stride) +
        ulong(qh) * ulong(p.query_head_stride);
    AFFINE4_UNROLL
    for (uint grp = 0u; grp < 2u; ++grp) {
      float4 v(0.0f);
      if (valid) {
        v = float4(*reinterpret_cast<device const bfloat4 *>(
            q_src + grp * 128u + lane * 4u));
        v = clamp(v, float4(-kHalfMax), float4(kHalfMax));
      }
      const half4 hv = half4(v);
      device half *dst =
          q_half +
          ((ulong(kvh) * 2ul + ulong(grp)) * ulong(r_stride) + ulong(m_glob)) *
              128ul +
          lane * 4u;
      *reinterpret_cast<device uint2 *>(dst) = as_type<uint2>(hv);
      const float4 fv = float4(hv);
      const float s = simd_sum((fv.x + fv.y) + (fv.z + fv.w));
      if (lane == 0u) {
        q_sum[(ulong(kvh) * 2ul + ulong(grp)) * ulong(r_stride) +
              ulong(m_glob)] = s;
      }
    }
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_paged_flash_prefill_u4_nax4sg_affine4_g128_hd256(
    device const half *q_half [[buffer(0)]],
    device const float *q_sum [[buffer(1)]],
    device const bfloat *gate [[buffer(2)]],
    device const uchar *cache_key [[buffer(3)]],
    device const uchar *cache_value [[buffer(4)]],
    device bfloat *output [[buffer(5)]],
    device const uint *page_table [[buffer(6)]],
    device const uint *positions [[buffer(7)]],
    constant PagedAttentionParams &p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (p.tokens == 0u || p.key_value_heads == 0u || p.page_tokens != 64u) {
    return;
  }
  const uint repeat = p.query_heads / p.key_value_heads;
  if (repeat == 0u || repeat > 16u) {
    return;
  }

  alignas(16) threadgroup affine4_kv::U4Flash4SgSoaTg tg_mem;
  constexpr uint kHeadDim = 256u;
  constexpr uint kRBlk = 16u;
  const uint total_active_rows = p.tokens * repeat;
  const uint r_stride = ((total_active_rows + 63u) & ~63u);
  const uint n_m_blocks = (total_active_rows + kRBlk - 1u) / kRBlk;
  const uint kvh = tg.y / n_m_blocks;
  const uint m_blk_rev = tg.y - kvh * n_m_blocks;
  if (kvh >= p.key_value_heads) {
    return;
  }
  const uint rblk = (n_m_blocks - 1u) - m_blk_rev;
  const uint row_base = rblk * kRBlk;
  const uint active_rows = min(kRBlk, total_active_rows - row_base);
  const uint flat_tid = sg * 32u + lane;

  if (flat_tid < kRBlk) {
    if (flat_tid < active_rows) {
      uint tok = 0u;
      uint gsub = 0u;
      affine4_kv::u4_flash_divmod(row_base + flat_tid, repeat, tok, gsub);
      tg_mem.row_ctx[flat_tid] = positions[tok] + 1u;
    } else {
      tg_mem.row_ctx[flat_tid] = 0u;
    }
    tg_mem.rs[flat_tid] = 1.0f;
    tg_mem.vb[flat_tid] = 0.0f;
    tg_mem.vb[16u + flat_tid] = 0.0f;
    const bool live = (flat_tid < active_rows);
    tg_mem.q_sum[flat_tid] =
        live ? q_sum[(ulong(kvh) * 2ul + 0ul) * ulong(r_stride) +
                     ulong(row_base + flat_tid)]
             : 0.0f;
    tg_mem.q_sum[16u + flat_tid] =
        live ? q_sum[(ulong(kvh) * 2ul + 1ul) * ulong(r_stride) +
                     ulong(row_base + flat_tid)]
             : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint max_ctx = 0u;
  uint min_ctx = 0xffffffffu;
  for (uint r = 0u; r < active_rows; ++r) {
    const uint rc = tg_mem.row_ctx[r];
    max_ctx = max(max_ctx, rc);
    min_ctx = min(min_ctx, rc);
  }
  const uint end_page = (max_ctx + p.page_tokens - 1u) / p.page_tokens;
  const uint cf_end_page =
      (active_rows == kRBlk)
          ? ((min_ctx > 0u ? (min_ctx - 1u) : 0u) / p.page_tokens)
          : 0u;

  const uint page_bytes_u32 =
      uint(affine4_kv::page_byte_stride(p.page_tokens, p.key_value_heads, kHeadDim));
  const uint head_code_bytes_u32 = p.page_tokens * 128u;
  const uint all_codes_bytes_u32 = p.key_value_heads * head_code_bytes_u32;
  const float scale2 = 0.0625f * affine4_kv::kLog2e;

  constexpr auto desc_qk = matmul2d_descriptor(
      16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_qk, execution_simdgroup> op_qk;
  constexpr auto desc_pv = matmul2d_descriptor(
      16, 64, 64, false, false, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_pv, execution_simdgroup> op_pv;

  const uint qk_g = sg >> 1u;
  const uint qk_col_off = (sg & 1u) * 32u;
  device const half *q_half_g =
      q_half + ((ulong(kvh) * 2ul + ulong(qk_g)) * ulong(r_stride) +
                ulong(row_base)) *
                   128ul;
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tq(
      (device half *)q_half_g, dextents<int32_t, 2>(128, 16));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> t_sc_full(
      tg_mem.sc + qk_g * 1024u, dextents<int32_t, 2>(64, 16));
  auto t_sc_sl = t_sc_full.slice(int(qk_col_off), 0);

  const uint v_g = sg >> 1u;
  const uint v_half = sg & 1u;
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tp_v(
      tg_mem.p + v_g * 1024u, dextents<int32_t, 2>(64, 16));
  tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tv_init(
      (device uchar *)cache_value, dextents<int32_t, 2>(128, 64));
  auto tv_init_sl = tv_init.slice(int(v_half * 64u), 0);
  auto c_acc = op_pv.template get_destination_cooperative_tensor<
      decltype(tp_v), decltype(tv_init_sl), float>();
  AFFINE4_UNROLL
  for (uint i = 0u; i < c_acc.get_capacity(); ++i) {
    c_acc[i] = 0.0f;
  }

  const uint s_row = flat_tid >> 3u;
  const uint s_lane = flat_tid & 7u;
  const uint c0 = s_lane * 8u;
  const float qs0_reg = tg_mem.q_sum[s_row];
  const float qs1_reg = tg_mem.q_sum[16u + s_row];
  const uint my_row_ctx = tg_mem.row_ctx[s_row];

  const threadgroup float4 *sc0_p =
      reinterpret_cast<const threadgroup float4 *>(tg_mem.sc + s_row * 64u +
                                                   c0);
  const threadgroup float4 *sc1_p =
      reinterpret_cast<const threadgroup float4 *>(tg_mem.sc + 1024u +
                                                   s_row * 64u + c0);
  threadgroup uint2 *p0_dst =
      reinterpret_cast<threadgroup uint2 *>(tg_mem.p + s_row * 64u + c0);
  threadgroup uint2 *p1_dst = reinterpret_cast<threadgroup uint2 *>(
      tg_mem.p + 1024u + s_row * 64u + c0);
  const threadgroup half4 *sk0_p =
      reinterpret_cast<const threadgroup half4 *>(tg_mem.sk0 + c0);
  const threadgroup half4 *sk1_p =
      reinterpret_cast<const threadgroup half4 *>(tg_mem.sk1 + c0);
  const threadgroup half4 *zk0_p =
      reinterpret_cast<const threadgroup half4 *>(tg_mem.zk0 + c0);
  const threadgroup half4 *zk1_p =
      reinterpret_cast<const threadgroup half4 *>(tg_mem.zk1 + c0);
  const threadgroup half4 *sv0_p =
      reinterpret_cast<const threadgroup half4 *>(tg_mem.sv0 + c0);
  const threadgroup half4 *sv1_p =
      reinterpret_cast<const threadgroup half4 *>(tg_mem.sv1 + c0);
  const threadgroup half4 *zv0_p =
      reinterpret_cast<const threadgroup half4 *>(tg_mem.zv0 + c0);
  const threadgroup half4 *zv1_p =
      reinterpret_cast<const threadgroup half4 *>(tg_mem.zv1 + c0);

  float m_reg = affine4_kv::kNegInf;
  float l_reg = 0.0f;

  // Hot branch-free causal-free loop across full interior 64-token pages.
  for (uint page = 0u; page < cf_end_page; ++page) {
    const uint phys_page = page_table[page];
    device const uchar *k_page_ptr =
        cache_key + ulong(phys_page) * ulong(page_bytes_u32);
    device const uchar *v_page_ptr =
        cache_value + ulong(phys_page) * ulong(page_bytes_u32);

    if (flat_tid < 64u) {
      device const KvAffine4VecMeta *km =
          reinterpret_cast<device const KvAffine4VecMeta *>(
              k_page_ptr + ulong(all_codes_bytes_u32)) +
          ulong(kvh) * 64u;
      const KvAffine4VecMeta m_k = km[flat_tid];
      tg_mem.sk0[flat_tid] = m_k.scale[0];
      tg_mem.sk1[flat_tid] = m_k.scale[1];
      tg_mem.zk0[flat_tid] = m_k.zero[0];
      tg_mem.zk1[flat_tid] = m_k.zero[1];
    } else {
      const uint idx = flat_tid - 64u;
      device const KvAffine4VecMeta *vm =
          reinterpret_cast<device const KvAffine4VecMeta *>(
              v_page_ptr + ulong(all_codes_bytes_u32)) +
          ulong(kvh) * 64u;
      const KvAffine4VecMeta m_v = vm[idx];
      tg_mem.sv0[idx] = m_v.scale[0];
      tg_mem.sv1[idx] = m_v.scale[1];
      tg_mem.zv0[idx] = m_v.zero[0];
      tg_mem.zv1[idx] = m_v.zero[1];
    }

    device const uchar *k_codes_g =
        k_page_ptr + ulong(kvh * head_code_bytes_u32) + ulong(qk_g) * 4096ul;
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tk(
        (device uchar *)(k_codes_g + ulong(qk_col_off) * 64ul),
        dextents<int32_t, 2>(128, 32));
    op_qk.run(tq, tk, t_sc_sl);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 sv0 =
        (fma(float4(sk0_p[0]), sc0_p[0], float4(zk0_p[0]) * qs0_reg) +
         fma(float4(sk1_p[0]), sc1_p[0], float4(zk1_p[0]) * qs1_reg)) *
        scale2;
    const float4 sv1 =
        (fma(float4(sk0_p[1]), sc0_p[1], float4(zk0_p[1]) * qs0_reg) +
         fma(float4(sk1_p[1]), sc1_p[1], float4(zk1_p[1]) * qs1_reg)) *
        scale2;
    float lmax = max(max(max(sv0.x, sv0.y), max(sv0.z, sv0.w)),
                     max(max(sv1.x, sv1.y), max(sv1.z, sv1.w)));
    lmax = max(lmax, simd_shuffle_xor(lmax, ushort(1)));
    lmax = max(lmax, simd_shuffle_xor(lmax, ushort(2)));
    lmax = max(lmax, simd_shuffle_xor(lmax, ushort(4)));

    const float new_m = max(m_reg, lmax);
    const float rescale =
        (m_reg <= affine4_kv::kNegInfHalf) ? 0.0f : fast::exp2(m_reg - new_m);
    m_reg = new_m;

    const float4 pv0 = fast::exp2(sv0 - new_m);
    const float4 pv1 = fast::exp2(sv1 - new_m);
    p0_dst[0] = as_type<uint2>(half4(pv0 * float4(sv0_p[0])));
    p0_dst[1] = as_type<uint2>(half4(pv1 * float4(sv0_p[1])));
    p1_dst[0] = as_type<uint2>(half4(pv0 * float4(sv1_p[0])));
    p1_dst[1] = as_type<uint2>(half4(pv1 * float4(sv1_p[1])));

    const float4 psum4 = pv0 + pv1;
    float lsum = (psum4.x + psum4.y) + (psum4.z + psum4.w);
    float lvb0 = dot(pv0, float4(zv0_p[0])) + dot(pv1, float4(zv0_p[1]));
    float lvb1 = dot(pv0, float4(zv1_p[0])) + dot(pv1, float4(zv1_p[1]));
    lsum += simd_shuffle_xor(lsum, ushort(1));
    lsum += simd_shuffle_xor(lsum, ushort(2));
    lsum += simd_shuffle_xor(lsum, ushort(4));
    lvb0 += simd_shuffle_xor(lvb0, ushort(1));
    lvb0 += simd_shuffle_xor(lvb0, ushort(2));
    lvb0 += simd_shuffle_xor(lvb0, ushort(4));
    lvb1 += simd_shuffle_xor(lvb1, ushort(1));
    lvb1 += simd_shuffle_xor(lvb1, ushort(2));
    lvb1 += simd_shuffle_xor(lvb1, ushort(4));
    l_reg = fma(l_reg, rescale, lsum);
    if (s_lane == 0u) {
      tg_mem.rs[s_row] = rescale;
      tg_mem.vb[s_row] = lvb0;
      tg_mem.vb[16u + s_row] = lvb1;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar *v_codes_g =
        v_page_ptr + ulong(kvh * head_code_bytes_u32) + ulong(v_g) * 4096ul;
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tv(
        (device uchar *)v_codes_g, dextents<int32_t, 2>(128, 64));
    auto tv_sl = tv.slice(int(v_half * 64u), 0);
    AFFINE4_UNROLL
    for (uint i = 0u; i < c_acc.get_capacity(); ++i) {
      if (c_acc.is_valid_element(i)) {
        const auto coord = c_acc.get_multidimensional_index(i);
        const uint row = uint(coord[1]);
        if (row < 16u) {
          c_acc[i] = fma(c_acc[i], tg_mem.rs[row], tg_mem.vb[v_g * 16u + row]);
        }
      }
    }
    op_pv.run(tp_v, tv_sl, c_acc);
  }

  // Causal / partial tail pages.
  for (uint page = cf_end_page; page < end_page; ++page) {
    const uint p_start = page * 64u;
    const uint page_valid =
        (max_ctx > p_start) ? min(64u, max_ctx - p_start) : 0u;
    const uint phys_page = page_table[page];
    device const uchar *k_page_ptr =
        cache_key + ulong(phys_page) * ulong(page_bytes_u32);
    device const uchar *v_page_ptr =
        cache_value + ulong(phys_page) * ulong(page_bytes_u32);

    if (flat_tid < 64u) {
      if (flat_tid < page_valid) {
        device const KvAffine4VecMeta *km =
            reinterpret_cast<device const KvAffine4VecMeta *>(
                k_page_ptr + ulong(all_codes_bytes_u32)) +
            ulong(kvh) * 64u;
        const KvAffine4VecMeta m_k = km[flat_tid];
        tg_mem.sk0[flat_tid] = m_k.scale[0];
        tg_mem.sk1[flat_tid] = m_k.scale[1];
        tg_mem.zk0[flat_tid] = m_k.zero[0];
        tg_mem.zk1[flat_tid] = m_k.zero[1];
      } else {
        tg_mem.sk0[flat_tid] = half(0.0h);
        tg_mem.sk1[flat_tid] = half(0.0h);
        tg_mem.zk0[flat_tid] = half(0.0h);
        tg_mem.zk1[flat_tid] = half(0.0h);
      }
    } else {
      const uint idx = flat_tid - 64u;
      if (idx < page_valid) {
        device const KvAffine4VecMeta *vm =
            reinterpret_cast<device const KvAffine4VecMeta *>(
                v_page_ptr + ulong(all_codes_bytes_u32)) +
            ulong(kvh) * 64u;
        const KvAffine4VecMeta m_v = vm[idx];
        tg_mem.sv0[idx] = m_v.scale[0];
        tg_mem.sv1[idx] = m_v.scale[1];
        tg_mem.zv0[idx] = m_v.zero[0];
        tg_mem.zv1[idx] = m_v.zero[1];
      } else {
        tg_mem.sv0[idx] = half(0.0h);
        tg_mem.sv1[idx] = half(0.0h);
        tg_mem.zv0[idx] = half(0.0h);
        tg_mem.zv1[idx] = half(0.0h);
      }
    }

    device const uchar *k_codes_g =
        k_page_ptr + ulong(kvh * head_code_bytes_u32) + ulong(qk_g) * 4096ul;
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tk(
        (device uchar *)(k_codes_g + ulong(qk_col_off) * 64ul),
        dextents<int32_t, 2>(128, 32));
    op_qk.run(tq, tk, t_sc_sl);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row_valid =
        (my_row_ctx > p_start) ? min(64u, my_row_ctx - p_start) : 0u;
    if (s_row < active_rows && row_valid > 0u) {
      float4 sv0 =
          (fma(float4(sk0_p[0]), sc0_p[0], float4(zk0_p[0]) * qs0_reg) +
           fma(float4(sk1_p[0]), sc1_p[0], float4(zk1_p[0]) * qs1_reg)) *
          scale2;
      float4 sv1 =
          (fma(float4(sk0_p[1]), sc0_p[1], float4(zk0_p[1]) * qs0_reg) +
           fma(float4(sk1_p[1]), sc1_p[1], float4(zk1_p[1]) * qs1_reg)) *
          scale2;
      if (row_valid < 64u) {
        sv0 = select(float4(affine4_kv::kNegInf), sv0,
                     uint4(c0, c0 + 1u, c0 + 2u, c0 + 3u) < row_valid);
        sv1 = select(float4(affine4_kv::kNegInf), sv1,
                     uint4(c0 + 4u, c0 + 5u, c0 + 6u, c0 + 7u) < row_valid);
      }
      float lmax = max(max(max(sv0.x, sv0.y), max(sv0.z, sv0.w)),
                       max(max(sv1.x, sv1.y), max(sv1.z, sv1.w)));
      lmax = max(lmax, simd_shuffle_xor(lmax, ushort(1)));
      lmax = max(lmax, simd_shuffle_xor(lmax, ushort(2)));
      lmax = max(lmax, simd_shuffle_xor(lmax, ushort(4)));
      if (lmax <= affine4_kv::kNegInfHalf) {
        p0_dst[0] = uint2(0u);
        p0_dst[1] = uint2(0u);
        p1_dst[0] = uint2(0u);
        p1_dst[1] = uint2(0u);
        if (s_lane == 0u) {
          tg_mem.rs[s_row] = 1.0f;
          tg_mem.vb[s_row] = 0.0f;
          tg_mem.vb[16u + s_row] = 0.0f;
        }
      } else {
        const float new_m = max(m_reg, lmax);
        const float rescale =
            (m_reg <= affine4_kv::kNegInfHalf) ? 0.0f : fast::exp2(m_reg - new_m);
        m_reg = new_m;
        float4 pv0 = fast::exp2(sv0 - new_m);
        float4 pv1 = fast::exp2(sv1 - new_m);
        if (row_valid < 64u) {
          pv0 = select(float4(0.0f), pv0,
                       uint4(c0, c0 + 1u, c0 + 2u, c0 + 3u) < row_valid);
          pv1 = select(float4(0.0f), pv1,
                       uint4(c0 + 4u, c0 + 5u, c0 + 6u, c0 + 7u) < row_valid);
        }
        p0_dst[0] = as_type<uint2>(half4(pv0 * float4(sv0_p[0])));
        p0_dst[1] = as_type<uint2>(half4(pv1 * float4(sv0_p[1])));
        p1_dst[0] = as_type<uint2>(half4(pv0 * float4(sv1_p[0])));
        p1_dst[1] = as_type<uint2>(half4(pv1 * float4(sv1_p[1])));
        const float4 psum4 = pv0 + pv1;
        float lsum = (psum4.x + psum4.y) + (psum4.z + psum4.w);
        float lvb0 = dot(pv0, float4(zv0_p[0])) + dot(pv1, float4(zv0_p[1]));
        float lvb1 = dot(pv0, float4(zv1_p[0])) + dot(pv1, float4(zv1_p[1]));
        lsum += simd_shuffle_xor(lsum, ushort(1));
        lsum += simd_shuffle_xor(lsum, ushort(2));
        lsum += simd_shuffle_xor(lsum, ushort(4));
        lvb0 += simd_shuffle_xor(lvb0, ushort(1));
        lvb0 += simd_shuffle_xor(lvb0, ushort(2));
        lvb0 += simd_shuffle_xor(lvb0, ushort(4));
        lvb1 += simd_shuffle_xor(lvb1, ushort(1));
        lvb1 += simd_shuffle_xor(lvb1, ushort(2));
        lvb1 += simd_shuffle_xor(lvb1, ushort(4));
        l_reg = fma(l_reg, rescale, lsum);
        if (s_lane == 0u) {
          tg_mem.rs[s_row] = rescale;
          tg_mem.vb[s_row] = lvb0;
          tg_mem.vb[16u + s_row] = lvb1;
        }
      }
    } else {
      p0_dst[0] = uint2(0u);
      p0_dst[1] = uint2(0u);
      p1_dst[0] = uint2(0u);
      p1_dst[1] = uint2(0u);
      if (s_lane == 0u) {
        tg_mem.rs[s_row] = 1.0f;
        tg_mem.vb[s_row] = 0.0f;
        tg_mem.vb[16u + s_row] = 0.0f;
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar *v_codes_g =
        v_page_ptr + ulong(kvh * head_code_bytes_u32) + ulong(v_g) * 4096ul;
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tv(
        (device uchar *)v_codes_g, dextents<int32_t, 2>(128, 64));
    auto tv_sl = tv.slice(int(v_half * 64u), 0);
    AFFINE4_UNROLL
    for (uint i = 0u; i < c_acc.get_capacity(); ++i) {
      if (c_acc.is_valid_element(i)) {
        const auto coord = c_acc.get_multidimensional_index(i);
        const uint row = uint(coord[1]);
        if (row < 16u) {
          c_acc[i] = fma(c_acc[i], tg_mem.rs[row], tg_mem.vb[v_g * 16u + row]);
        }
      }
    }
    op_pv.run(tp_v, tv_sl, c_acc);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (s_lane == 0u && s_row < active_rows) {
    tg_mem.rs[s_row] = (l_reg > 0.0f) ? (1.0f / l_reg) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint col_base = v_g * 128u + v_half * 64u;
  AFFINE4_UNROLL
  for (uint i = 0u; i < c_acc.get_capacity(); ++i) {
    if (c_acc.is_valid_element(i)) {
      const auto coord = c_acc.get_multidimensional_index(i);
      const uint col = col_base + uint(coord[0]);
      const uint row = uint(coord[1]);
      if (row < active_rows) {
        uint tok = 0u;
        uint gsub = 0u;
        affine4_kv::u4_flash_divmod(row_base + row, repeat, tok, gsub);
        const uint qh = kvh * repeat + gsub;
        float val = c_acc[i] * tg_mem.rs[row];
        if (p.gate_head_stride != 0u) {
          val /= (1.0f +
                  exp(-float(gate[ulong(tok) * ulong(p.gate_token_stride) +
                                  ulong(qh) * ulong(p.gate_head_stride) +
                                  col])));
        }
        output[(ulong(tok) * p.query_heads + qh) * kHeadDim + col] =
            bfloat(val);
      }
    }
  }
}

// ============================================================================
// [MODEL:Muse-Glimmer-1.5-30B] Stage 3 (WI3.2): Affine4_g128 hd=128, GQA=16
// Complete Kernel Suite (1 group/head: 64 B codes + 16 B meta = 80 B/vec):
//   1. Fused weightless QK-Norm + Scale + NeoX RoPE + Affine4_g128 KV Append
//   2. 1-group FOSCAR Q->half pack (`omlx_m5_pack_q_half_foscar_hd128`)
//   3. 4-SG HW uint4b_format NAX Split-KV Partial (GridOrder=2, R_BLK=16,
//      ~6.6 KiB SRAM, window-anchored page range, page_count guard)
//   4. GQA-Packed BK=32 WN=2 WM=2 Affine4_g128 Flash-Prefill (sliding_window
//      block skip + causal/window mask + fused sigmoid(gate) + 2x FWHT-64)
// ============================================================================
struct MuseQkRopeAppendParams {
  uint query_heads;
  uint key_value_heads;
  uint head_dim;
  uint tokens;
  uint query_token_stride;
  uint query_head_stride;
  uint key_token_stride;
  uint key_head_stride;
  uint start_position;
  uint use_positions_buf;
  float epsilon;
  float qk_scale_factor;
  float rope_theta;
  uint page_tokens;
  uint page_count;
  uint value_token_stride;
};

struct MusePagedAttentionParams {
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
  uint sliding_window;
  uint flags; // bit0: use_positions_buf, bit1: apply_fwht64
};

struct MusePagedSplitAttentionParams {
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
  uint split_count;
  uint split_tokens;
  uint sliding_window;
  uint flags; // bit0: use_positions_buf, bit1: apply_fwht64
};

[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_muse_qk_norm_scale_rope_kv_append_affine4_g128(
    device bfloat *query [[buffer(0)]],
    device const bfloat *key [[buffer(1)]],
    device const bfloat *value [[buffer(2)]],
    device uchar *cache_key [[buffer(3)]],
    device uchar *cache_value [[buffer(4)]],
    device const uint *page_table [[buffer(5)]],
    device const uint *positions [[buffer(6)]],
    constant MuseQkRopeAppendParams &params [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  const uint heads_per_token = params.query_heads + params.key_value_heads;
  const uint logical_head = tg_position.y;
  const uint token = logical_head / heads_per_token;
  if (token >= params.tokens || params.head_dim != 128u) {
    return;
  }
  const uint local_head = logical_head - token * heads_per_token;
  const bool is_query = local_head < params.query_heads;
  const uint head = is_query ? local_head : (local_head - params.query_heads);
  const bool use_pos = (params.use_positions_buf & 1u) != 0u;
  const uint rope_pos =
      use_pos ? positions[token] : (params.start_position + token);
  const uint kv_pos = ((params.use_positions_buf & 2u) != 0u)
                          ? (params.start_position + token)
                          : rope_pos;

  if (is_query) {
    device bfloat *row = query + ulong(token) * params.query_token_stride +
                         ulong(head) * params.query_head_stride;
    float square_sum = 0.0f;
    for (uint col = lane; col < 128u; col += 32u) {
      const float val = float(row[col]);
      square_sum = fma(val, val, square_sum);
    }
    const float qk_scale =
        rsqrt(simd_sum(square_sum) * (1.0f / 128.0f) + params.epsilon) *
        params.qk_scale_factor;
    if (params.rope_theta > 0.0f) {
      const float pos_f = float(rope_pos);
      for (uint pair = lane; pair < 64u; pair += 32u) {
        const float first = float(row[pair]) * qk_scale;
        const float second = float(row[pair + 64u]) * qk_scale;
        const float angle =
            pos_f / precise::pow(params.rope_theta, float(2u * pair) / 128.0f);
        const float c = precise::cos(angle);
        const float s = precise::sin(angle);
        row[pair] = bfloat(fma(-second, s, first * c));
        row[pair + 64u] = bfloat(fma(first, s, second * c));
      }
    } else {
      for (uint col = lane; col < 128u; col += 32u) {
        row[col] = bfloat(float(row[col]) * qk_scale);
      }
    }
    return;
  }

  const uint logical_page = kv_pos / params.page_tokens;
  if (logical_page >= params.page_count) {
    return;
  }
  const uint within = kv_pos - logical_page * params.page_tokens;
  const uint phys_page = page_table[logical_page];
  const ulong page_bytes =
      affine4_kv::page_byte_stride(params.page_tokens, params.key_value_heads, 128u);
  const ulong head_code_bytes = ulong(params.page_tokens) * 64ul;
  const ulong all_codes_bytes = ulong(params.key_value_heads) * head_code_bytes;
  device uchar *k_page = cache_key + ulong(phys_page) * page_bytes;
  device uchar *v_page = cache_value + ulong(phys_page) * page_bytes;
  device const bfloat *k_src = key + ulong(token) * params.key_token_stride +
                               ulong(head) * params.key_head_stride;
  device const bfloat *v_src = value +
                               ulong(token) * params.value_token_stride +
                               ulong(head) * 128ul;

  // Normalize + optional NeoX RoPE K into threadgroup buffer then quantize 1x128.
  threadgroup bfloat tg_k[128u];
  float square_sum = 0.0f;
  for (uint col = lane; col < 128u; col += 32u) {
    const float val = float(k_src[col]);
    square_sum = fma(val, val, square_sum);
  }
  const float inv_rms =
      rsqrt(simd_sum(square_sum) * (1.0f / 128.0f) + params.epsilon);
  if (params.rope_theta > 0.0f) {
    const float pos_f = float(rope_pos);
    for (uint pair = lane; pair < 64u; pair += 32u) {
      const float first = float(k_src[pair]) * inv_rms;
      const float second = float(k_src[pair + 64u]) * inv_rms;
      const float angle =
          pos_f / precise::pow(params.rope_theta, float(2u * pair) / 128.0f);
      const float c = precise::cos(angle);
      const float s = precise::sin(angle);
      tg_k[pair] = bfloat(fma(-second, s, first * c));
      tg_k[pair + 64u] = bfloat(fma(first, s, second * c));
    }
  } else {
    for (uint col = lane; col < 128u; col += 32u) {
      tg_k[col] = bfloat(float(k_src[col]) * inv_rms);
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  {
    threadgroup const bfloat4 *k4 =
        reinterpret_cast<threadgroup const bfloat4 *>(tg_k);
    device ushort *dst16 = reinterpret_cast<device ushort *>(
        k_page + ulong(head) * head_code_bytes + ulong(within) * 64ul);
    half sk = half(0.0h), zk = half(0.0h);
    affine4_kv::quantize_vec4_g128_core(float4(k4[lane]), dst16, lane, sk, zk);
    if (lane == 0u) {
      device KvAffine4VecMeta &m =
          (reinterpret_cast<device KvAffine4VecMeta *>(k_page + all_codes_bytes) +
           ulong(head) * params.page_tokens)[within];
      m.scale[0] = sk;
      m.scale[1] = half(0.0h);
      m.scale[2] = half(0.0h);
      m.scale[3] = half(0.0h);
      m.zero[0] = zk;
      m.zero[1] = half(0.0h);
      m.zero[2] = half(0.0h);
      m.zero[3] = half(0.0h);
    }
  }
  affine4_kv::quantize_vec_g128_device(
      v_src, v_page + ulong(head) * head_code_bytes,
      reinterpret_cast<device KvAffine4VecMeta *>(v_page + all_codes_bytes) +
          ulong(head) * params.page_tokens,
      params.page_tokens, within, 128u, lane);
}

// 1-group FOSCAR Q->half pack for hd=128.
// Launch: grid = {32, KVH * r_stride}, tptg = {32}
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_pack_q_half_foscar_hd128(
    device const bfloat *query [[buffer(0)]],
    device half *q_half [[buffer(1)]],
    device float *q_sum [[buffer(2)]],
    constant MusePagedSplitAttentionParams &p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid [[threadgroups_per_grid]]) {
  const uint r_stride = tgs_per_grid.y / p.key_value_heads;
  const uint kvh = tg.y / r_stride;
  const uint r = tg.y - kvh * r_stride;
  if (kvh >= p.key_value_heads) {
    return;
  }
  const uint repeat = p.query_heads / p.key_value_heads;
  const uint active_rows = p.tokens * repeat;
  const ulong dst_row = ulong(kvh) * ulong(r_stride) + r;
  if (r < active_rows) {
    const uint tok = r / repeat;
    const uint qh = kvh * repeat + (r - tok * repeat);
    device const bfloat4 *q4 = reinterpret_cast<device const bfloat4 *>(
        query + ulong(tok) * p.query_token_stride +
        ulong(qh) * p.query_head_stride);
    const half4 qh4 = half4(float4(q4[lane]));
    reinterpret_cast<device half4 *>(q_half + dst_row * 128ul)[lane] = qh4;
    const float4 qf = float4(qh4);
    const float s = simd_sum((qf.x + qf.y) + (qf.z + qf.w));
    if (lane == 0u) {
      q_sum[dst_row] = s;
    }
  } else {
    reinterpret_cast<device half4 *>(q_half + dst_row * 128ul)[lane] =
        half4(0.0h);
    if (lane == 0u) {
      q_sum[dst_row] = 0.0f;
    }
  }
}

namespace affine4_kv {

struct A5Nax4SgHd128TgStorage {
  float scores[16u * 64u]; // 4,096 B
  half p[16u * 64u];       // 2,048 B
  float q_sum[16u];        //    64 B
  uint row_ctx[16u];       //    64 B
  uint row_first[16u];     //    64 B
  uint row_anc[16u];       //    64 B (TreeMode only)
  float m[16u];            //    64 B
  float l[16u];            //    64 B
  float rs[16u];           //    64 B
  float vb[16u];           //    64 B
};
static_assert(sizeof(A5Nax4SgHd128TgStorage) <= kApple10MaxPrefillTgSramBytes,
              "A5Nax4SgHd128TgStorage exceeds 16,384 B!");

inline device const uint *muse_aff4_select_pt8(
    uint slot,
    device const uint *pt0, device const uint *pt1,
    device const uint *pt2, device const uint *pt3,
    device const uint *pt4, device const uint *pt5,
    device const uint *pt6, device const uint *pt7) {
  switch (slot) {
  case 0u: return pt0;
  case 1u: return pt1;
  case 2u: return pt2;
  case 3u: return pt3;
  case 4u: return pt4;
  case 5u: return pt5;
  case 6u: return pt6;
  default: return pt7;
  }
}

template <bool TreeMode, bool Batched, bool BatchedMt4 = false>
inline void paged_attention_affine4_g128_nax4sg_split_partial_r16_hd128_impl(
    device const half *q_half,
    device const float *q_sum,
    device const uchar *cache_key,
    device const uchar *cache_value,
    device float *partial_max,
    device float *partial_sum,
    device half *partial_output_half,
    device const uint *page_table,
    device const uint *positions,
    device const SpecTreeRow *tree_rows,
    uint query_heads,
    uint key_value_heads,
    uint tokens,
    uint tok_off,
    uint cache_start,
    uint page_tokens,
    uint page_count,
    uint split_count,
    uint split_tokens,
    uint sliding_window,
    bool use_pos,
    uint q_slot_row_base,
    threadgroup A5Nax4SgHd128TgStorage &tg_mem,
    uint lane,
    uint sg,
    uint3 tg,
    uint3 tgs_per_grid,
    device const uint *rope_positions = nullptr,
    uint mt4_packed_mask = 0u) {
  constexpr uint kHeadDim = 128u;
  if (key_value_heads == 0u || query_heads == 0u || tokens == 0u ||
      page_tokens != 64u) {
    return;
  }
  const uint launch_rblks = tgs_per_grid.x / key_value_heads;
  if (launch_rblks == 0u) {
    return;
  }
  const uint kvh = tg.x / launch_rblks;
  const uint rblk = tg.x - kvh * launch_rblks;
  const uint split = tg.y;
  const uint repeat = query_heads / key_value_heads;
  if (split >= split_count || kvh >= key_value_heads || repeat == 0u ||
      repeat > 16u) {
    return;
  }
  const uint total_active_rows = tokens * repeat;
  const uint row_base = rblk * 16u;
  if (row_base >= total_active_rows) {
    return;
  }
  const uint active_rows = min(16u, total_active_rows - row_base);
  const uint flat_tid = sg * 32u + lane;
  const uint win = sliding_window;
  const uint r_stride = launch_rblks * 16u;

  if (flat_tid < 16u) {
    if (flat_tid < active_rows) {
      const uint tok_l = (row_base + flat_tid) / repeat;
      if (BatchedMt4) {
        const uint qpos = rope_positions[tok_off + tok_l];
        tg_mem.row_ctx[flat_tid] = cache_start + tokens;
        tg_mem.row_first[flat_tid] =
            (win > 0u && qpos + 1u > win) ? (qpos + 1u - win) : 0u;
        tg_mem.row_anc[flat_tid] = (mt4_packed_mask >> (tok_l * 4u)) & 0xFu;
      } else if (TreeMode) {
        const uint depth = uint(tree_rows[tok_l].depth);
        const uint qpos = cache_start + depth;
        tg_mem.row_ctx[flat_tid] = cache_start + tokens;
        tg_mem.row_first[flat_tid] =
            (win > 0u && qpos + 1u > win) ? (qpos + 1u - win) : 0u;
        tg_mem.row_anc[flat_tid] = tree_rows[tok_l].anc_mask;
      } else {
        const uint qpos =
            use_pos ? positions[tok_off + tok_l] : (cache_start + tok_l);
        tg_mem.row_ctx[flat_tid] = qpos + 1u;
        tg_mem.row_first[flat_tid] =
            (win > 0u && qpos + 1u > win) ? (qpos + 1u - win) : 0u;
        tg_mem.row_anc[flat_tid] = 0u;
      }
    } else {
      tg_mem.row_ctx[flat_tid] = 0u;
      tg_mem.row_first[flat_tid] = 0xffffffffu;
      tg_mem.row_anc[flat_tid] = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint max_ctx = 0u;
  uint min_first = 0xffffffffu;
  AFFINE4_UNROLL
  for (uint r = 0u; r < 16u; ++r) {
    if (r < active_rows) {
      max_ctx = max(max_ctx, tg_mem.row_ctx[r]);
      min_first = min(min_first, tg_mem.row_first[r]);
    }
  }
  const uint start_page_win = min_first / 64u;
  const uint end_page_win = (max_ctx + 63u) / 64u;
  const uint pages_per_split = max(1u, split_tokens / 64u);
  const uint start_page = start_page_win + split * pages_per_split;
  const uint end_page = min(end_page_win, start_page + pages_per_split);

  if (start_page >= end_page || max_ctx == 0u) {
    if (flat_tid < active_rows) {
      const uint r_global = row_base + flat_tid;
      const uint tok_l = r_global / repeat;
      const uint qh = kvh * repeat + (r_global - tok_l * repeat);
      const ulong rec =
          (ulong(tok_off + tok_l) * query_heads + qh) * split_count + split;
      partial_max[rec] = affine4_kv::kNegInf;
      partial_sum[rec] = 0.0f;
    }
    return;
  }

  if (flat_tid < 16u) {
    tg_mem.m[flat_tid] = affine4_kv::kNegInf;
    tg_mem.l[flat_tid] = 0.0f;
    tg_mem.rs[flat_tid] = 1.0f;
    tg_mem.vb[flat_tid] = 0.0f;
    const ulong qs_base =
        ulong(q_slot_row_base + kvh) * ulong(r_stride) + ulong(row_base);
    tg_mem.q_sum[flat_tid] =
        (flat_tid < active_rows) ? q_sum[qs_base + flat_tid] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint page_bytes_u32 =
      uint(affine4_kv::page_byte_stride(64u, key_value_heads, kHeadDim));
  const uint head_code_bytes_u32 = 64u * 64u; // 4,096 B
  const uint all_codes_bytes_u32 = key_value_heads * head_code_bytes_u32;
  constexpr float kScale2 = 0.08838834764831845f * affine4_kv::kLog2e;

  constexpr auto desc_qk = matmul2d_descriptor(
      16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_qk, execution_simdgroup> op_qk;
  constexpr auto desc_pv = matmul2d_descriptor(
      16, 32, 64, false, false, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_pv, execution_simdgroup> op_pv;

  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tp_rb(
      tg_mem.p, dextents<int32_t, 2>(64, 16));
  tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tv_init(
      (device uchar *)cache_value, dextents<int32_t, 2>(128, 64));
  auto tv_init_sl = tv_init.slice(0, 0);
  auto c_acc0 = op_pv.template get_destination_cooperative_tensor<
      decltype(tp_rb), decltype(tv_init_sl), float>();
  AFFINE4_UNROLL
  for (uint i = 0u; i < c_acc0.get_capacity(); ++i) {
    c_acc0[i] = 0.0f;
  }

  device const half *q_half_g =
      q_half +
      (ulong(q_slot_row_base + kvh) * ulong(r_stride) + ulong(row_base)) *
          128ul;
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tq(
      (device half *)q_half_g, dextents<int32_t, 2>(128, 16));

  const uint qk_col_off = (sg & 1u) * 32u;
  const uint sub_row = flat_tid >> 3u;
  const uint sub_lane = flat_tid & 7u;
  const uint c0 = sub_lane * 8u;

  for (uint page = start_page; page < end_page; ++page) {
    if (page >= page_count) {
      break;
    }
    const uint p_start = page * 64u;
    const uint phys_page = page_table[page];
    device const uchar *k_page_ptr =
        cache_key + ulong(phys_page) * ulong(page_bytes_u32);
    device const uchar *k_codes = k_page_ptr + ulong(kvh * head_code_bytes_u32);
    device const KvAffine4VecMeta *k_meta =
        reinterpret_cast<device const KvAffine4VecMeta *>(
            k_page_ptr + ulong(all_codes_bytes_u32)) +
        ulong(kvh) * 64ul;

    if (sg < 2u) {
      tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tk(
          (device uchar *)(k_codes + ulong(qk_col_off) * 64ul),
          dextents<int32_t, 2>(128, 32));
      auto c_qk = op_qk.template get_destination_cooperative_tensor<
          decltype(tq), decltype(tk), float>();
      op_qk.run(tq, tk, c_qk);
      AFFINE4_UNROLL
      for (uint i = 0u; i < c_qk.get_capacity(); ++i) {
        if (c_qk.is_valid_element(i)) {
          const auto coord = c_qk.get_multidimensional_index(i);
          const uint col = qk_col_off + uint(coord[0]);
          const uint row = uint(coord[1]);
          if (row < 16u) {
            const float sk = float(k_meta[col].scale[0]);
            const float zk = float(k_meta[col].zero[0]);
            tg_mem.scores[row * 64u + col] =
                fma(sk, c_qk[i], zk * tg_mem.q_sum[row]);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar *v_page_ptr =
        cache_value + ulong(phys_page) * ulong(page_bytes_u32);
    device const KvAffine4VecMeta *v_meta =
        reinterpret_cast<device const KvAffine4VecMeta *>(
            v_page_ptr + ulong(all_codes_bytes_u32)) +
        ulong(kvh) * 64ul;

    if (sub_row < active_rows) {
      const uint r_ctx = tg_mem.row_ctx[sub_row];
      const uint r_first = tg_mem.row_first[sub_row];
      threadgroup half4 *p_dst =
          reinterpret_cast<threadgroup half4 *>(tg_mem.p + sub_row * 64u + c0);
      const threadgroup float4 *sc_row =
          reinterpret_cast<const threadgroup float4 *>(
              tg_mem.scores + sub_row * 64u + c0);

      const uint4 idx0 = uint4(p_start + c0) + uint4(0u, 1u, 2u, 3u);
      const uint4 idx1 = idx0 + uint4(4u);
      bool4 vis0, vis1;
      if (TreeMode || BatchedMt4) {
        const uint anc = tg_mem.row_anc[sub_row];
        const uint mask_lim = BatchedMt4 ? 3u : 15u;
        const bool4 tr0 = (idx0 >= cache_start) & (idx0 < r_ctx);
        const bool4 tr1 = (idx1 >= cache_start) & (idx1 < r_ctx);
        const uint4 tb0 = uint4(1u) << min(idx0 - cache_start, uint4(mask_lim));
        const uint4 tb1 = uint4(1u) << min(idx1 - cache_start, uint4(mask_lim));
        vis0 = select((idx0 >= r_first) & (idx0 < cache_start),
                      (anc & tb0) != 0u, tr0);
        vis1 = select((idx1 >= r_first) & (idx1 < cache_start),
                      (anc & tb1) != 0u, tr1);
      } else {
        vis0 = (idx0 >= r_first) & (idx0 < r_ctx);
        vis1 = (idx1 >= r_first) & (idx1 < r_ctx);
      }
      const float4 s0 =
          select(float4(affine4_kv::kNegInf), sc_row[0] * kScale2, vis0);
      const float4 s1 =
          select(float4(affine4_kv::kNegInf), sc_row[1] * kScale2, vis1);
      float lmax = max(max(max(s0.x, s0.y), max(s0.z, s0.w)),
                       max(max(s1.x, s1.y), max(s1.z, s1.w)));
      lmax = max(lmax, simd_shuffle_xor(lmax, ushort(1)));
      lmax = max(lmax, simd_shuffle_xor(lmax, ushort(2)));
      lmax = max(lmax, simd_shuffle_xor(lmax, ushort(4)));

      if (lmax <= affine4_kv::kNegInfHalf) {
        p_dst[0] = half4(0.0h);
        p_dst[1] = half4(0.0h);
        if (sub_lane == 0u) {
          tg_mem.rs[sub_row] = 1.0f;
          tg_mem.vb[sub_row] = 0.0f;
        }
      } else {
        const float prev_m = tg_mem.m[sub_row];
        const float new_m = max(prev_m, lmax);
        const float rescale = (prev_m <= affine4_kv::kNegInfHalf)
                                  ? 0.0f
                                  : fast::exp2(prev_m - new_m);
        const float4 p0 =
            select(fast::exp2(s0 - new_m), float4(0.0f),
                   !vis0 | (s0 <= affine4_kv::kNegInfHalf));
        const float4 p1 =
            select(fast::exp2(s1 - new_m), float4(0.0f),
                   !vis1 | (s1 <= affine4_kv::kNegInfHalf));
        float lsum = (p0.x + p0.y + p0.z + p0.w) + (p1.x + p1.y + p1.z + p1.w);
        lsum += simd_shuffle_xor(lsum, ushort(1));
        lsum += simd_shuffle_xor(lsum, ushort(2));
        lsum += simd_shuffle_xor(lsum, ushort(4));

        float4 sv0(0.0f), zv0(0.0f), sv1(0.0f), zv1(0.0f);
        AFFINE4_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
          if (p_start + c0 + j < max_ctx) {
            const KvAffine4VecMeta m = v_meta[c0 + j];
            sv0[j] = float(m.scale[0]);
            zv0[j] = float(m.zero[0]);
          }
          if (p_start + c0 + 4u + j < max_ctx) {
            const KvAffine4VecMeta m = v_meta[c0 + 4u + j];
            sv1[j] = float(m.scale[0]);
            zv1[j] = float(m.zero[0]);
          }
        }
        p_dst[0] = half4(p0 * sv0);
        p_dst[1] = half4(p1 * sv1);
        float lvb = dot(p0, zv0) + dot(p1, zv1);
        lvb += simd_shuffle_xor(lvb, ushort(1));
        lvb += simd_shuffle_xor(lvb, ushort(2));
        lvb += simd_shuffle_xor(lvb, ushort(4));
        if (sub_lane == 0u) {
          tg_mem.m[sub_row] = new_m;
          tg_mem.l[sub_row] = fma(tg_mem.l[sub_row], rescale, lsum);
          tg_mem.rs[sub_row] = rescale;
          tg_mem.vb[sub_row] = lvb;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar *v_codes = v_page_ptr + ulong(kvh * head_code_bytes_u32);
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tv(
        (device uchar *)v_codes, dextents<int32_t, 2>(128, 64));
    auto tv_sl = tv.slice(int(sg * 32u), 0);
    AFFINE4_UNROLL
    for (uint i = 0u; i < c_acc0.get_capacity(); ++i) {
      if (c_acc0.is_valid_element(i)) {
        const auto coord = c_acc0.get_multidimensional_index(i);
        const uint row = uint(coord[1]);
        if (row < 16u) {
          c_acc0[i] = fma(c_acc0[i], tg_mem.rs[row], tg_mem.vb[row]);
        }
      }
    }
    op_pv.run(tp_rb, tv_sl, c_acc0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (flat_tid < active_rows) {
    const uint r_global = row_base + flat_tid;
    const uint tok_l = r_global / repeat;
    const uint qh = kvh * repeat + (r_global - tok_l * repeat);
    const ulong rec =
        (ulong(tok_off + tok_l) * query_heads + qh) * split_count + split;
    const float l_val = tg_mem.l[flat_tid];
    partial_max[rec] = tg_mem.m[flat_tid];
    partial_sum[rec] = l_val;
    tg_mem.rs[flat_tid] = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint col_base = sg * 32u;
  AFFINE4_UNROLL
  for (uint i = 0u; i < c_acc0.get_capacity(); ++i) {
    if (c_acc0.is_valid_element(i)) {
      const auto coord = c_acc0.get_multidimensional_index(i);
      const uint col = col_base + uint(coord[0]);
      const uint row = uint(coord[1]);
      if (row < active_rows) {
        const uint r_global = row_base + row;
        const uint tok_l = r_global / repeat;
        const uint qh = kvh * repeat + (r_global - tok_l * repeat);
        const ulong rec =
            (ulong(tok_off + tok_l) * query_heads + qh) * split_count + split;
        partial_output_half[rec * kHeadDim + col] =
            half(c_acc0[i] * tg_mem.rs[row]);
      }
    }
  }
}

} // namespace affine4_kv

struct MuseQkRopeAppendBatchedAffine4Params {
  uint query_heads;
  uint key_value_heads;
  uint head_dim;
  uint total_tokens;
  uint query_token_stride;
  uint query_head_stride;
  uint key_token_stride;
  uint key_head_stride;
  uint value_token_stride;
  uint batch_size;
  uint page_tokens;
  uint page_count;
  float epsilon;
  float qk_scale_factor;
  float rope_theta;
  uint r_stride;
  uint row_offs[8];
  uint widths[8];
};

// [MODEL:Muse-Glimmer-1.5-30B] Stage 5.6 (Step 2): Multi-slot batched QK-norm +
// scale + optional NeoX RoPE + 1x128 Affine4 K/V append + fused FOSCAR Q->half pack.
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_muse_qk_norm_scale_rope_kv_append_batched_affine4_g128(
    device bfloat *query [[buffer(0)]],
    device const bfloat *key [[buffer(1)]],
    device const bfloat *value [[buffer(2)]],
    device uchar *cache_key [[buffer(3)]],
    device uchar *cache_value [[buffer(4)]],
    device half *q_half [[buffer(5)]],
    device float *q_sum [[buffer(6)]],
    device const uint *rope_positions [[buffer(7)]],
    device const uint *kv_positions [[buffer(8)]],
    device const uint *pt0 [[buffer(9)]],
    device const uint *pt1 [[buffer(10)]],
    device const uint *pt2 [[buffer(11)]],
    device const uint *pt3 [[buffer(12)]],
    device const uint *pt4 [[buffer(13)]],
    device const uint *pt5 [[buffer(14)]],
    device const uint *pt6 [[buffer(15)]],
    device const uint *pt7 [[buffer(16)]],
    constant MuseQkRopeAppendBatchedAffine4Params &params [[buffer(17)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  const uint heads_per_token = params.query_heads + params.key_value_heads;
  const uint logical_head = tg_position.y;
  const uint token = logical_head / heads_per_token;
  if (token >= params.total_tokens || params.head_dim != 128u) {
    return;
  }
  uint slot = params.batch_size;
  for (uint b = 0u; b < params.batch_size; ++b) {
    const uint r0 = params.row_offs[b];
    if (token >= r0 && token < r0 + params.widths[b]) {
      slot = b;
      break;
    }
  }
  if (slot >= params.batch_size) {
    return;
  }
  const uint local_head = logical_head - token * heads_per_token;
  const bool is_query = local_head < params.query_heads;
  const uint head = is_query ? local_head : (local_head - params.query_heads);
  const uint rope_pos = rope_positions[token];
  const uint kv_pos = kv_positions[token];

  if (is_query) {
    device bfloat *row = query + ulong(token) * params.query_token_stride +
                         ulong(head) * params.query_head_stride;
    float square_sum = 0.0f;
    for (uint col = lane; col < 128u; col += 32u) {
      const float val = float(row[col]);
      square_sum = fma(val, val, square_sum);
    }
    const float qk_scale =
        rsqrt(simd_sum(square_sum) * (1.0f / 128.0f) + params.epsilon) *
        params.qk_scale_factor;
    float q_acc_sum = 0.0f;
    const uint repeat = params.query_heads / params.key_value_heads;
    const uint local_tok = token - params.row_offs[slot];
    const uint kvh_idx = head / repeat;
    const uint r_idx = local_tok * repeat + (head - kvh_idx * repeat);
    const ulong dst_row =
        (ulong(slot) * params.key_value_heads + kvh_idx) * ulong(params.r_stride) +
        r_idx;
    device half *qh_dst = q_half + dst_row * 128ul;
    if (params.rope_theta > 0.0f) {
      const float pos_f = float(rope_pos);
      for (uint pair = lane; pair < 64u; pair += 32u) {
        const float first = float(row[pair]) * qk_scale;
        const float second = float(row[pair + 64u]) * qk_scale;
        const float angle =
            pos_f / precise::pow(params.rope_theta, float(2u * pair) / 128.0f);
        const float c = precise::cos(angle);
        const float s = precise::sin(angle);
        const bfloat bf0 = bfloat(fma(-second, s, first * c));
        const bfloat bf1 = bfloat(fma(first, s, second * c));
        row[pair] = bf0;
        row[pair + 64u] = bf1;
        const half h0 = half(float(bf0));
        const half h1 = half(float(bf1));
        qh_dst[pair] = h0;
        qh_dst[pair + 64u] = h1;
        q_acc_sum += float(h0) + float(h1);
      }
    } else {
      for (uint col = lane; col < 128u; col += 32u) {
        const bfloat bf0 = bfloat(float(row[col]) * qk_scale);
        row[col] = bf0;
        const half h0 = half(float(bf0));
        qh_dst[col] = h0;
        q_acc_sum += float(h0);
      }
    }
    const float total_qs = simd_sum(q_acc_sum);
    if (lane == 0u) {
      q_sum[dst_row] = total_qs;
    }
    return;
  }

  const uint logical_page = kv_pos / params.page_tokens;
  if (logical_page >= params.page_count) {
    return;
  }
  device const uint *page_table =
      affine4_kv::muse_aff4_select_pt8(slot, pt0, pt1, pt2, pt3, pt4, pt5, pt6, pt7);
  const uint within = kv_pos - logical_page * params.page_tokens;
  const uint phys_page = page_table[logical_page];
  const ulong page_bytes =
      affine4_kv::page_byte_stride(params.page_tokens, params.key_value_heads, 128u);
  const ulong head_code_bytes = ulong(params.page_tokens) * 64ul;
  const ulong all_codes_bytes = ulong(params.key_value_heads) * head_code_bytes;
  device uchar *k_page = cache_key + ulong(phys_page) * page_bytes;
  device uchar *v_page = cache_value + ulong(phys_page) * page_bytes;
  device const bfloat *k_src = key + ulong(token) * params.key_token_stride +
                               ulong(head) * params.key_head_stride;
  device const bfloat *v_src = value +
                               ulong(token) * params.value_token_stride +
                               ulong(head) * 128ul;

  threadgroup bfloat tg_k[128u];
  float square_sum = 0.0f;
  for (uint col = lane; col < 128u; col += 32u) {
    const float val = float(k_src[col]);
    square_sum = fma(val, val, square_sum);
  }
  const float inv_rms =
      rsqrt(simd_sum(square_sum) * (1.0f / 128.0f) + params.epsilon);
  if (params.rope_theta > 0.0f) {
    const float pos_f = float(rope_pos);
    for (uint pair = lane; pair < 64u; pair += 32u) {
      const float first = float(k_src[pair]) * inv_rms;
      const float second = float(k_src[pair + 64u]) * inv_rms;
      const float angle =
          pos_f / precise::pow(params.rope_theta, float(2u * pair) / 128.0f);
      const float c = precise::cos(angle);
      const float s = precise::sin(angle);
      tg_k[pair] = bfloat(fma(-second, s, first * c));
      tg_k[pair + 64u] = bfloat(fma(first, s, second * c));
    }
  } else {
    for (uint col = lane; col < 128u; col += 32u) {
      tg_k[col] = bfloat(float(k_src[col]) * inv_rms);
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  {
    threadgroup const bfloat4 *k4 =
        reinterpret_cast<threadgroup const bfloat4 *>(tg_k);
    device ushort *dst16 = reinterpret_cast<device ushort *>(
        k_page + ulong(head) * head_code_bytes + ulong(within) * 64ul);
    half sk = half(0.0h), zk = half(0.0h);
    affine4_kv::quantize_vec4_g128_core(float4(k4[lane]), dst16, lane, sk, zk);
    if (lane == 0u) {
      device KvAffine4VecMeta &m =
          (reinterpret_cast<device KvAffine4VecMeta *>(k_page + all_codes_bytes) +
           ulong(head) * params.page_tokens)[within];
      m.scale[0] = sk;
      m.scale[1] = half(0.0h);
      m.scale[2] = half(0.0h);
      m.scale[3] = half(0.0h);
      m.zero[0] = zk;
      m.zero[1] = half(0.0h);
      m.zero[2] = half(0.0h);
      m.zero[3] = half(0.0h);
    }
  }
  affine4_kv::quantize_vec_g128_device(
      v_src, v_page + ulong(head) * head_code_bytes,
      reinterpret_cast<device KvAffine4VecMeta *>(v_page + all_codes_bytes) +
          ulong(head) * params.page_tokens,
      params.page_tokens, within, 128u, lane);
}

struct MusePagedSplitAttentionBatchedAffine4Params {
  uint query_heads;
  uint key_value_heads;
  uint head_dim;
  uint total_tokens;
  uint batch_size;
  uint max_context;
  uint page_tokens;
  uint page_count;
  uint query_token_stride;
  uint query_head_stride;
  uint output_token_stride;
  uint output_head_stride;
  uint split_count;
  uint split_tokens;
  uint sliding_window;
  uint flags;
  uint row_offs[8];
  uint widths[8];
};

// [MODEL:Muse-Glimmer-1.5-30B] Stage 5.6 (Step 2): Single-stream Tree16
// 4-SG HW uint4b_format NAX Split-KV Partial for Global hd=128 layers.
[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_paged_attention_affine4_g128_nax4sg_split_partial_r16_tree_hd128(
    device const half *q_half [[buffer(0)]],
    device const float *q_sum [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device float *partial_max [[buffer(4)]],
    device float *partial_sum [[buffer(5)]],
    device half *partial_output_half [[buffer(6)]],
    device const uint *page_table [[buffer(7)]],
    device const uint *positions [[buffer(8)]],
    device const SpecTreeRow *tree_rows [[buffer(9)]],
    constant MusePagedSplitAttentionParams &p [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid [[threadgroups_per_grid]]) {
  alignas(16) threadgroup affine4_kv::A5Nax4SgHd128TgStorage tg_mem;
  affine4_kv::paged_attention_affine4_g128_nax4sg_split_partial_r16_hd128_impl<
      true, false>(q_half, q_sum, cache_key, cache_value, partial_max,
                   partial_sum, partial_output_half, page_table, positions,
                   tree_rows, p.query_heads, p.key_value_heads, p.tokens, 0u,
                   p.cache_start, p.page_tokens, p.page_count, p.split_count,
                   p.split_tokens, p.sliding_window, (p.flags & 1u) != 0u, 0u,
                   tg_mem, lane, sg, tg, tgs_per_grid);
}

// [MODEL:Muse-Glimmer-1.5-30B] Stage 5.6 (Step 2): Multi-slot batched 4-SG HW
// uint4b_format NAX Split-KV Partial for Global hd=128 layers.
[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_paged_attention_affine4_g128_nax4sg_split_partial_r16_batched_hd128(
    device const half *q_half [[buffer(0)]],
    device const float *q_sum [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device float *partial_max [[buffer(4)]],
    device float *partial_sum [[buffer(5)]],
    device half *partial_output_half [[buffer(6)]],
    device const uint *kv_positions [[buffer(7)]],
    device const uint *pt0 [[buffer(8)]],
    device const uint *pt1 [[buffer(9)]],
    device const uint *pt2 [[buffer(10)]],
    device const uint *pt3 [[buffer(11)]],
    device const uint *pt4 [[buffer(12)]],
    device const uint *pt5 [[buffer(13)]],
    device const uint *pt6 [[buffer(14)]],
    device const uint *pt7 [[buffer(15)]],
    constant MusePagedSplitAttentionBatchedAffine4Params &p [[buffer(16)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid [[threadgroups_per_grid]]) {
  alignas(16) threadgroup affine4_kv::A5Nax4SgHd128TgStorage tg_mem;
  const uint slot = tg.z;
  if (slot >= p.batch_size) {
    return;
  }
  device const uint *pt =
      affine4_kv::muse_aff4_select_pt8(slot, pt0, pt1, pt2, pt3, pt4, pt5, pt6, pt7);
  affine4_kv::paged_attention_affine4_g128_nax4sg_split_partial_r16_hd128_impl<
      false, true>(q_half, q_sum, cache_key, cache_value, partial_max,
                   partial_sum, partial_output_half, pt, kv_positions, nullptr,
                   p.query_heads, p.key_value_heads, p.widths[slot],
                   p.row_offs[slot], 0u, p.page_tokens, p.page_count,
                   p.split_count, p.split_tokens, p.sliding_window, true,
                   slot * p.key_value_heads, tg_mem, lane, sg, tg,
                   tgs_per_grid);
}

// [MODEL:Muse-Glimmer-1.5-30B] Stage 5.6 (Step 3): Multi-slot batched 4-node
// micro-tree 4-SG HW uint4b_format NAX Split-KV Partial for Global hd=128.
[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_paged_attention_affine4_g128_nax4sg_split_partial_r16_batched_mt4_hd128(
    device const half *q_half [[buffer(0)]],
    device const float *q_sum [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device float *partial_max [[buffer(4)]],
    device float *partial_sum [[buffer(5)]],
    device half *partial_output_half [[buffer(6)]],
    device const uint *kv_positions [[buffer(7)]],
    device const uint *pt0 [[buffer(8)]],
    device const uint *pt1 [[buffer(9)]],
    device const uint *pt2 [[buffer(10)]],
    device const uint *pt3 [[buffer(11)]],
    device const uint *pt4 [[buffer(12)]],
    device const uint *pt5 [[buffer(13)]],
    device const uint *pt6 [[buffer(14)]],
    device const uint *pt7 [[buffer(15)]],
    device const uint *rope_positions [[buffer(16)]],
    device const uint *slot_tree_masks [[buffer(17)]],
    constant MusePagedSplitAttentionBatchedAffine4Params &p [[buffer(18)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid [[threadgroups_per_grid]]) {
  alignas(16) threadgroup affine4_kv::A5Nax4SgHd128TgStorage tg_mem;
  const uint slot = tg.z;
  if (slot >= p.batch_size) {
    return;
  }
  device const uint *pt =
      affine4_kv::muse_aff4_select_pt8(slot, pt0, pt1, pt2, pt3, pt4, pt5, pt6, pt7);
  const uint r_off = p.row_offs[slot];
  affine4_kv::paged_attention_affine4_g128_nax4sg_split_partial_r16_hd128_impl<
      false, true, true>(q_half, q_sum, cache_key, cache_value, partial_max,
                         partial_sum, partial_output_half, pt, kv_positions,
                         nullptr, p.query_heads, p.key_value_heads,
                         p.widths[slot], r_off, kv_positions[r_off],
                         p.page_tokens, p.page_count, p.split_count,
                         p.split_tokens, p.sliding_window, true,
                         slot * p.key_value_heads, tg_mem, lane, sg, tg,
                         tgs_per_grid, rope_positions, slot_tree_masks[slot]);
}

// 4-SG HW uint4b_format NAX Split-KV Partial for hd=128 (GridOrder=2, R_BLK=16)
// Launch: grid = {KVH * n_rblks * 128, splits, 1}, tptg = {128}
[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_paged_attention_affine4_g128_nax4sg_split_partial_r16_g2_hd128(
    device const half *q_half [[buffer(0)]],
    device const float *q_sum [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device float *partial_max [[buffer(4)]],
    device float *partial_sum [[buffer(5)]],
    device half *partial_output_half [[buffer(6)]],
    device const uint *page_table [[buffer(7)]],
    device const uint *positions [[buffer(8)]],
    constant MusePagedSplitAttentionParams &p [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid [[threadgroups_per_grid]]) {
  constexpr uint kHeadDim = 128u;
  alignas(16) threadgroup affine4_kv::A5Nax4SgHd128TgStorage tg_mem;

  if (p.key_value_heads == 0u || p.query_heads == 0u || p.tokens == 0u ||
      p.page_tokens != 64u) {
    return;
  }
  const uint launch_rblks = tgs_per_grid.x / p.key_value_heads;
  if (launch_rblks == 0u) {
    return;
  }
  const uint kvh = tg.x / launch_rblks;
  const uint rblk = tg.x - kvh * launch_rblks;
  const uint split = tg.y;
  const uint repeat = p.query_heads / p.key_value_heads;
  if (split >= p.split_count || kvh >= p.key_value_heads || repeat == 0u ||
      repeat > 16u) {
    return;
  }
  const uint total_active_rows = p.tokens * repeat;
  const uint row_base = rblk * 16u;
  if (row_base >= total_active_rows) {
    return;
  }
  const uint active_rows = min(16u, total_active_rows - row_base);
  const uint flat_tid = sg * 32u + lane;
  const bool use_pos = (p.flags & 1u) != 0u;
  const uint win = p.sliding_window;
  const uint r_stride = launch_rblks * 16u;

  if (flat_tid < 16u) {
    if (flat_tid < active_rows) {
      const uint tok = (row_base + flat_tid) / repeat;
      const uint qpos = use_pos ? positions[tok] : (p.cache_start + tok);
      tg_mem.row_ctx[flat_tid] = qpos + 1u;
      tg_mem.row_first[flat_tid] =
          (win > 0u && qpos + 1u > win) ? (qpos + 1u - win) : 0u;
    } else {
      tg_mem.row_ctx[flat_tid] = 0u;
      tg_mem.row_first[flat_tid] = 0xffffffffu;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint max_ctx = 0u;
  uint min_first = 0xffffffffu;
  AFFINE4_UNROLL
  for (uint r = 0u; r < 16u; ++r) {
    if (r < active_rows) {
      max_ctx = max(max_ctx, tg_mem.row_ctx[r]);
      min_first = min(min_first, tg_mem.row_first[r]);
    }
  }
  const uint start_page_win = min_first / 64u;
  const uint end_page_win = (max_ctx + 63u) / 64u;
  const uint pages_per_split = max(1u, p.split_tokens / 64u);
  const uint start_page = start_page_win + split * pages_per_split;
  const uint end_page = min(end_page_win, start_page + pages_per_split);

  if (start_page >= end_page || max_ctx == 0u) {
    if (flat_tid < active_rows) {
      const uint r_global = row_base + flat_tid;
      const uint tok = r_global / repeat;
      const uint qh = kvh * repeat + (r_global - tok * repeat);
      const ulong rec =
          (ulong(tok) * p.query_heads + qh) * p.split_count + split;
      partial_max[rec] = affine4_kv::kNegInf;
      partial_sum[rec] = 0.0f;
    }
    return;
  }

  if (flat_tid < 16u) {
    tg_mem.m[flat_tid] = affine4_kv::kNegInf;
    tg_mem.l[flat_tid] = 0.0f;
    tg_mem.rs[flat_tid] = 1.0f;
    tg_mem.vb[flat_tid] = 0.0f;
    const ulong qs_base = ulong(kvh) * ulong(r_stride) + ulong(row_base);
    tg_mem.q_sum[flat_tid] =
        (flat_tid < active_rows) ? q_sum[qs_base + flat_tid] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint page_bytes_u32 =
      uint(affine4_kv::page_byte_stride(64u, p.key_value_heads, kHeadDim));
  const uint head_code_bytes_u32 = 64u * 64u; // 4,096 B
  const uint all_codes_bytes_u32 = p.key_value_heads * head_code_bytes_u32;
  constexpr float kScale2 = 0.08838834764831845f * affine4_kv::kLog2e;

  constexpr auto desc_qk = matmul2d_descriptor(
      16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_qk, execution_simdgroup> op_qk;
  constexpr auto desc_pv = matmul2d_descriptor(
      16, 32, 64, false, false, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_pv, execution_simdgroup> op_pv;

  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tp_rb(
      tg_mem.p, dextents<int32_t, 2>(64, 16));
  tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tv_init(
      (device uchar *)cache_value, dextents<int32_t, 2>(128, 64));
  auto tv_init_sl = tv_init.slice(0, 0);
  auto c_acc0 = op_pv.template get_destination_cooperative_tensor<
      decltype(tp_rb), decltype(tv_init_sl), float>();
  AFFINE4_UNROLL
  for (uint i = 0u; i < c_acc0.get_capacity(); ++i) {
    c_acc0[i] = 0.0f;
  }

  device const half *q_half_g =
      q_half + (ulong(kvh) * ulong(r_stride) + ulong(row_base)) * 128ul;
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tq(
      (device half *)q_half_g, dextents<int32_t, 2>(128, 16));

  const uint qk_col_off = (sg & 1u) * 32u;
  const uint sub_row = flat_tid >> 3u;  // 0..15
  const uint sub_lane = flat_tid & 7u;  // 0..7 (8 cols/thread)
  const uint c0 = sub_lane * 8u;

  for (uint page = start_page; page < end_page; ++page) {
    if (page >= p.page_count) {
      break;
    }
    const uint p_start = page * 64u;
    const uint phys_page = page_table[page];
    device const uchar *k_page_ptr =
        cache_key + ulong(phys_page) * ulong(page_bytes_u32);
    device const uchar *k_codes = k_page_ptr + ulong(kvh * head_code_bytes_u32);
    device const KvAffine4VecMeta *k_meta =
        reinterpret_cast<device const KvAffine4VecMeta *>(
            k_page_ptr + ulong(all_codes_bytes_u32)) +
        ulong(kvh) * 64ul;

    if (sg < 2u) {
      tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tk(
          (device uchar *)(k_codes + ulong(qk_col_off) * 64ul),
          dextents<int32_t, 2>(128, 32));
      auto c_qk = op_qk.template get_destination_cooperative_tensor<
          decltype(tq), decltype(tk), float>();
      op_qk.run(tq, tk, c_qk);
      AFFINE4_UNROLL
      for (uint i = 0u; i < c_qk.get_capacity(); ++i) {
        if (c_qk.is_valid_element(i)) {
          const auto coord = c_qk.get_multidimensional_index(i);
          const uint col = qk_col_off + uint(coord[0]);
          const uint row = uint(coord[1]);
          if (row < 16u) {
            const float sk = float(k_meta[col].scale[0]);
            const float zk = float(k_meta[col].zero[0]);
            tg_mem.scores[row * 64u + col] =
                fma(sk, c_qk[i], zk * tg_mem.q_sum[row]);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar *v_page_ptr =
        cache_value + ulong(phys_page) * ulong(page_bytes_u32);
    device const KvAffine4VecMeta *v_meta =
        reinterpret_cast<device const KvAffine4VecMeta *>(
            v_page_ptr + ulong(all_codes_bytes_u32)) +
        ulong(kvh) * 64ul;

    if (sub_row < active_rows) {
      const uint r_ctx = tg_mem.row_ctx[sub_row];
      const uint r_first = tg_mem.row_first[sub_row];
      threadgroup half4 *p_dst =
          reinterpret_cast<threadgroup half4 *>(tg_mem.p + sub_row * 64u + c0);
      const threadgroup float4 *sc_row =
          reinterpret_cast<const threadgroup float4 *>(
              tg_mem.scores + sub_row * 64u + c0);

      const uint4 idx0 = uint4(p_start + c0) + uint4(0u, 1u, 2u, 3u);
      const uint4 idx1 = idx0 + uint4(4u);
      const bool4 vis0 = (idx0 >= r_first) & (idx0 < r_ctx);
      const bool4 vis1 = (idx1 >= r_first) & (idx1 < r_ctx);
      const float4 s0 =
          select(float4(affine4_kv::kNegInf), sc_row[0] * kScale2, vis0);
      const float4 s1 =
          select(float4(affine4_kv::kNegInf), sc_row[1] * kScale2, vis1);
      float lmax = max(max(max(s0.x, s0.y), max(s0.z, s0.w)),
                       max(max(s1.x, s1.y), max(s1.z, s1.w)));
      lmax = max(lmax, simd_shuffle_xor(lmax, ushort(1)));
      lmax = max(lmax, simd_shuffle_xor(lmax, ushort(2)));
      lmax = max(lmax, simd_shuffle_xor(lmax, ushort(4)));

      if (lmax <= affine4_kv::kNegInfHalf) {
        p_dst[0] = half4(0.0h);
        p_dst[1] = half4(0.0h);
        if (sub_lane == 0u) {
          tg_mem.rs[sub_row] = 1.0f;
          tg_mem.vb[sub_row] = 0.0f;
        }
      } else {
        const float prev_m = tg_mem.m[sub_row];
        const float new_m = max(prev_m, lmax);
        const float rescale = (prev_m <= affine4_kv::kNegInfHalf)
                                  ? 0.0f
                                  : fast::exp2(prev_m - new_m);
        const float4 p0 =
            select(fast::exp2(s0 - new_m), float4(0.0f),
                   !vis0 | (s0 <= affine4_kv::kNegInfHalf));
        const float4 p1 =
            select(fast::exp2(s1 - new_m), float4(0.0f),
                   !vis1 | (s1 <= affine4_kv::kNegInfHalf));
        float lsum = (p0.x + p0.y + p0.z + p0.w) + (p1.x + p1.y + p1.z + p1.w);
        lsum += simd_shuffle_xor(lsum, ushort(1));
        lsum += simd_shuffle_xor(lsum, ushort(2));
        lsum += simd_shuffle_xor(lsum, ushort(4));

        float4 sv0(0.0f), zv0(0.0f), sv1(0.0f), zv1(0.0f);
        AFFINE4_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
          if (p_start + c0 + j < max_ctx) {
            const KvAffine4VecMeta m = v_meta[c0 + j];
            sv0[j] = float(m.scale[0]);
            zv0[j] = float(m.zero[0]);
          }
          if (p_start + c0 + 4u + j < max_ctx) {
            const KvAffine4VecMeta m = v_meta[c0 + 4u + j];
            sv1[j] = float(m.scale[0]);
            zv1[j] = float(m.zero[0]);
          }
        }
        p_dst[0] = half4(p0 * sv0);
        p_dst[1] = half4(p1 * sv1);
        float lvb = dot(p0, zv0) + dot(p1, zv1);
        lvb += simd_shuffle_xor(lvb, ushort(1));
        lvb += simd_shuffle_xor(lvb, ushort(2));
        lvb += simd_shuffle_xor(lvb, ushort(4));
        if (sub_lane == 0u) {
          tg_mem.m[sub_row] = new_m;
          tg_mem.l[sub_row] = fma(tg_mem.l[sub_row], rescale, lsum);
          tg_mem.rs[sub_row] = rescale;
          tg_mem.vb[sub_row] = lvb;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar *v_codes = v_page_ptr + ulong(kvh * head_code_bytes_u32);
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tv(
        (device uchar *)v_codes, dextents<int32_t, 2>(128, 64));
    auto tv_sl = tv.slice(int(sg * 32u), 0);
    AFFINE4_UNROLL
    for (uint i = 0u; i < c_acc0.get_capacity(); ++i) {
      if (c_acc0.is_valid_element(i)) {
        const auto coord = c_acc0.get_multidimensional_index(i);
        const uint row = uint(coord[1]);
        if (row < 16u) {
          c_acc0[i] = fma(c_acc0[i], tg_mem.rs[row], tg_mem.vb[row]);
        }
      }
    }
    op_pv.run(tp_rb, tv_sl, c_acc0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (flat_tid < active_rows) {
    const uint r_global = row_base + flat_tid;
    const uint tok = r_global / repeat;
    const uint qh = kvh * repeat + (r_global - tok * repeat);
    const ulong rec =
        (ulong(tok) * p.query_heads + qh) * p.split_count + split;
    const float l_val = tg_mem.l[flat_tid];
    partial_max[rec] = tg_mem.m[flat_tid];
    partial_sum[rec] = l_val;
    tg_mem.rs[flat_tid] = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint col_base = sg * 32u;
  AFFINE4_UNROLL
  for (uint i = 0u; i < c_acc0.get_capacity(); ++i) {
    if (c_acc0.is_valid_element(i)) {
      const auto coord = c_acc0.get_multidimensional_index(i);
      const uint col = col_base + uint(coord[0]);
      const uint row = uint(coord[1]);
      if (row < active_rows) {
        const uint r_global = row_base + row;
        const uint tok = r_global / repeat;
        const uint qh = kvh * repeat + (r_global - tok * repeat);
        const ulong rec =
            (ulong(tok) * p.query_heads + qh) * p.split_count + split;
        partial_output_half[rec * kHeadDim + col] =
            half(c_acc0[i] * tg_mem.rs[row]);
      }
    }
  }
}

// GQA-Packed BK=32 WN=2 WM=2 Affine4_g128 Flash-Prefill for hd=128
// (128 threads, M_TILE=32 = 2 tok x 16 GQA, 1 group, SWA block skip,
//  fused sigmoid(gate) + optional 2x FWHT-64).
// Launch: grid = {128, ceil(tokens*repeat/32) * KVH}, tptg = {128}
[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_paged_flash_prefill_gqa_bk32_wn2_affine4_g128_hd128_wm2(
    device const bfloat *query [[buffer(0)]],
    device const bfloat *gate [[buffer(1)]],
    device const uchar *cache_key [[buffer(2)]],
    device const uchar *cache_value [[buffer(3)]],
    device bfloat *output [[buffer(4)]],
    device const uint *page_table [[buffer(5)]],
    device const uint *positions [[buffer(6)]],
    constant MusePagedAttentionParams &p [[buffer(7)]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr uint BD = 128u;
  constexpr uint BK = 32u;
  constexpr uint M_TILE = 32u;

  struct TgStorage {
    float4 xchg[2u][32u][4u]; // 4,096 B: row_group x lane x {s00,s01,s10,s11}
    float4 d0_s0[2u][32u][2u]; // 2,048 B
    uint q_pos[32u];           //   128 B
  };
  alignas(16) threadgroup TgStorage tg_mem;

  if (p.tokens == 0u || p.query_heads == 0u || p.key_value_heads == 0u ||
      p.page_tokens < BK) {
    return;
  }
  const uint repeat = p.query_heads / p.key_value_heads;
  if (repeat == 0u || repeat > 16u) {
    return;
  }
  const uint m_total = p.tokens * repeat;
  const uint n_m_blocks = (m_total + M_TILE - 1u) / M_TILE;
  const uint m_blk_rev = tg.y / p.key_value_heads;
  const uint kvh = tg.y - m_blk_rev * p.key_value_heads;
  if (m_blk_rev >= n_m_blocks) {
    return;
  }
  const uint m_blk = (n_m_blocks - 1u) - m_blk_rev;
  const uint m_base = m_blk * M_TILE;
  const uint active_m_rows = min(M_TILE, m_total - m_base);
  const bool use_pos = (p.flags & 1u) != 0u;
  const bool apply_fwht64 = (p.flags & 2u) != 0u;
  const uint win = p.sliding_window;

  const uint first_tok = m_base / repeat;
  const uint last_tok = (m_base + active_m_rows - 1u) / repeat;
  const uint num_toks = last_tok - first_tok + 1u;
  const uint flat_tid = uint(sg) * 32u + uint(lane);
  if (flat_tid < num_toks) {
    const uint tok = first_tok + flat_tid;
    tg_mem.q_pos[flat_tid] = use_pos ? positions[tok] : (p.cache_start + tok);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint max_q_pos = 0u, min_q_pos = 0xffffffffu;
  for (uint r = 0u; r < num_toks; ++r) {
    const uint pos = tg_mem.q_pos[r];
    max_q_pos = max(max_q_pos, pos);
    min_q_pos = min(min_q_pos, pos);
  }
  const uint max_valid_kv = max_q_pos + 1u;
  const uint kb_start =
      (win > 0u && min_q_pos + 1u > win) ? ((min_q_pos + 1u - win) / BK) : 0u;
  const uint kb_end = (max_valid_kv + BK - 1u) / BK;
  const uint kb_min_causal = min_q_pos / BK;
  const uint kb_max_win_edge =
      (win > 0u && max_q_pos + 1u > win)
          ? ((max_q_pos + 1u - win + BK - 1u) / BK)
          : 0u;

  const uint row_group = uint(sg) >> 1u;
  const uint d_part = uint(sg) & 1u;
  const uint d_offset = d_part * 64u;
  const uint tm = row_group * 16u;
  const bool warp_full_rows = (int(active_m_rows) - int(tm) >= 16);
  const short2 sc = affine4_kv::Frag16x16Aff4::get_coord(lane);
  const short sm = sc.y;
  const short sn = sc.x;
  const uint sn_u16 = d_part * 16u + uint(sn >> 2u);

  const uint m_off_base = m_base - first_tok * repeat;
  const uint local_r0 = tm + uint(sm);
  const uint local_r1 = tm + 8u + uint(sm);
  const bool qv0 = (local_r0 < active_m_rows);
  const bool qv1 = (local_r1 < active_m_rows);
  uint tr0 = 0u, g0 = 0u, tr1 = 0u, g1 = 0u;
  if (qv0) affine4_kv::fast_divmod_g(m_off_base + local_r0, repeat, tr0, g0);
  if (qv1) affine4_kv::fast_divmod_g(m_off_base + local_r1, repeat, tr1, g1);
  const uint tok0 = first_tok + tr0;
  const uint tok1 = first_tok + tr1;
  const uint qh0 = kvh * repeat + g0;
  const uint qh1 = kvh * repeat + g1;
  const uint qpos0 = qv0 ? tg_mem.q_pos[tr0] : 0u;
  const uint qpos1 = qv1 ? tg_mem.q_pos[tr1] : 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  using H8 = affine4_kv::Frag16x16Aff4::frag_t<half>;
  using F8 = affine4_kv::Frag16x16Aff4::frag_t<float>;
  auto load_q = [&](uint off_c) -> H8 {
    half4 v0 = half4(0.0h), v1 = half4(0.0h);
    if (qv0) {
      ushort4 u0 = *reinterpret_cast<device const ushort4 *>(
          query + ulong(tok0) * p.query_token_stride +
          ulong(qh0) * p.query_head_stride + d_offset + uint(sn) + off_c);
      if (!warp_full_rows) u0 = affine4_kv::gqa_clean_bf4_u16(u0);
      v0 = half4(float4(as_type<bfloat4>(u0)));
    }
    if (qv1) {
      ushort4 u1 = *reinterpret_cast<device const ushort4 *>(
          query + ulong(tok1) * p.query_token_stride +
          ulong(qh1) * p.query_head_stride + d_offset + uint(sn) + off_c);
      if (!warp_full_rows) u1 = affine4_kv::gqa_clean_bf4_u16(u1);
      v1 = half4(float4(as_type<bfloat4>(u1)));
    }
    return H8(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
  };

  const uint head_code_bytes_u32 = p.page_tokens * 64u;
  const uint all_codes_bytes_u32 = p.key_value_heads * head_code_bytes_u32;
  const uint page_bytes_u32 =
      uint(affine4_kv::page_byte_stride(p.page_tokens, p.key_value_heads, BD));
  const uint blocks_per_page = p.page_tokens / BK;
  constexpr float kScale2 = 0.08838834764831845f * affine4_kv::kLog2e;

  F8 O0(0.0f), O1(0.0f), O2(0.0f), O3(0.0f);
  float max_s0 = affine4_kv::kNegInf, max_s1 = affine4_kv::kNegInf;
  float sum_s0 = 0.0f, sum_s1 = 0.0f;

  for (uint kb = kb_start; kb < kb_end; ++kb) {
    const uint lpage = kb / blocks_per_page;
    if (lpage >= p.page_count) {
      break;
    }
    const uint sub_off = (kb % blocks_per_page) * BK;
    const uint phys_page = page_table[lpage];
    const uint kb_col_base = kb * BK;
    const short valid_k = short(min(BK, max_valid_kv - kb_col_base));
    const bool full_cf = (kb < kb_min_causal) && (kb >= kb_max_win_edge) &&
                         (valid_k == 32) && warp_full_rows;

    device const uchar *kp =
        cache_key + ulong(phys_page) * ulong(page_bytes_u32);
    device const ushort *k_cg = reinterpret_cast<device const ushort *>(
        kp + ulong(kvh) * head_code_bytes_u32);
    device const KvAffine4VecMeta *k_meta =
        reinterpret_cast<device const KvAffine4VecMeta *>(
            kp + all_codes_bytes_u32) +
        ulong(kvh) * p.page_tokens;

    F8 S;
    #pragma clang loop unroll(disable)
    for (uint h2 = 0u; h2 < 2u; ++h2) {
      const uint row_off = h2 * 16u;
      const uint r0 = sub_off + row_off + uint(sm), r1 = r0 + 8u;
      const bool ok0 = (short(int(row_off) + int(sm)) < valid_k);
      const bool ok1 = (short(int(row_off) + int(sm) + 8) < valid_k);
      const half s0 = ok0 ? k_meta[r0].scale[0] : 0.0h;
      const half z0 = ok0 ? k_meta[r0].zero[0] : 0.0h;
      const half s1 = ok1 ? k_meta[r1].scale[0] : 0.0h;
      const half z1 = ok1 ? k_meta[r1].zero[0] : 0.0h;
      device const ushort *p0 = k_cg + (ok0 ? r0 : sub_off) * 32u + sn_u16;
      device const ushort *p1 = k_cg + (ok1 ? r1 : sub_off) * 32u + sn_u16;
      S = F8(0.0f);
      {
        const H8 q0_l = load_q(0u);
        const H8 q1_l = load_q(16u);
        const H8 k0 = affine4_kv::dequant_ptr_aff4_h8(p0, p1, s0, z0, s1, z1, 0u);
        const H8 k1 = affine4_kv::dequant_ptr_aff4_h8(p0, p1, s0, z0, s1, z1, 4u);
        nax_mma_16x16x32<half, true>(S, q0_l, q1_l, k0, k1);
      }
      simdgroup_barrier(mem_flags::mem_none);
      {
        const H8 q2_l = load_q(32u);
        const H8 q3_l = load_q(48u);
        const H8 k2 = affine4_kv::dequant_ptr_aff4_h8(p0, p1, s0, z0, s1, z1, 8u);
        const H8 k3 = affine4_kv::dequant_ptr_aff4_h8(p0, p1, s0, z0, s1, z1, 12u);
        nax_mma_16x16x32<half, true>(S, q2_l, q3_l, k2, k3);
      }
      if (d_part == 0u) {
        if (h2 == 0u) {
          tg_mem.d0_s0[row_group][lane][0] = float4(S[0], S[1], S[2], S[3]);
          tg_mem.d0_s0[row_group][lane][1] = float4(S[4], S[5], S[6], S[7]);
        }
      } else {
        tg_mem.xchg[row_group][lane][h2 * 2u + 0u] =
            float4(S[0], S[1], S[2], S[3]);
        tg_mem.xchg[row_group][lane][h2 * 2u + 1u] =
            float4(S[4], S[5], S[6], S[7]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (d_part == 0u) {
      float4 s00 = tg_mem.d0_s0[row_group][lane][0] +
                   tg_mem.xchg[row_group][lane][0];
      float4 s01 = tg_mem.d0_s0[row_group][lane][1] +
                   tg_mem.xchg[row_group][lane][1];
      float4 s10 =
          float4(S[0], S[1], S[2], S[3]) + tg_mem.xchg[row_group][lane][2];
      float4 s11 =
          float4(S[4], S[5], S[6], S[7]) + tg_mem.xchg[row_group][lane][3];
      if (full_cf) {
        s00 *= kScale2; s01 *= kScale2; s10 *= kScale2; s11 *= kScale2;
      } else {
        const uint qfirst0 =
            (win > 0u && qpos0 + 1u > win) ? (qpos0 + 1u - win) : 0u;
        const uint qfirst1 =
            (win > 0u && qpos1 + 1u > win) ? (qpos1 + 1u - win) : 0u;
        const uint4 c0 =
            uint4(kb_col_base + uint(sn)) + uint4(0u, 1u, 2u, 3u);
        const uint4 c1 = c0 + uint4(16u);
        s00 = select(float4(affine4_kv::kNegInf), s00 * kScale2,
                     qv0 && (c0 < max_valid_kv) && (c0 >= qfirst0) &&
                         (c0 <= qpos0));
        s01 = select(float4(affine4_kv::kNegInf), s01 * kScale2,
                     qv1 && (c0 < max_valid_kv) && (c0 >= qfirst1) &&
                         (c0 <= qpos1));
        s10 = select(float4(affine4_kv::kNegInf), s10 * kScale2,
                     qv0 && (c1 < max_valid_kv) && (c1 >= qfirst0) &&
                         (c1 <= qpos0));
        s11 = select(float4(affine4_kv::kNegInf), s11 * kScale2,
                     qv1 && (c1 < max_valid_kv) && (c1 >= qfirst1) &&
                         (c1 <= qpos1));
      }
      float m0 = max(max(max(s00.x, s00.y), max(s00.z, s00.w)),
                     max(max(s10.x, s10.y), max(s10.z, s10.w)));
      m0 = max(m0, simd_shuffle_xor(m0, ushort(1)));
      m0 = max(m0, simd_shuffle_xor(m0, ushort(8)));
      const float nm0 = max(max_s0, m0);

      float m1 = max(max(max(s01.x, s01.y), max(s01.z, s01.w)),
                     max(max(s11.x, s11.y), max(s11.z, s11.w)));
      m1 = max(m1, simd_shuffle_xor(m1, ushort(1)));
      m1 = max(m1, simd_shuffle_xor(m1, ushort(8)));
      const float nm1 = max(max_s1, m1);

      const float fac0 = (max_s0 <= affine4_kv::kNegInfHalf)
                             ? 0.0f
                             : fast::exp2(max_s0 - nm0);
      const float fac1 = (max_s1 <= affine4_kv::kNegInfHalf)
                             ? 0.0f
                             : fast::exp2(max_s1 - nm1);
      max_s0 = nm0; max_s1 = nm1;
      sum_s0 *= fac0; sum_s1 *= fac1;

      const float4 p00 =
          full_cf ? fast::exp2(s00 - nm0)
                  : select(fast::exp2(s00 - nm0), float4(0.0f),
                           (nm0 <= affine4_kv::kNegInfHalf) ||
                               (s00 <= affine4_kv::kNegInfHalf));
      const float4 p01 =
          full_cf ? fast::exp2(s01 - nm1)
                  : select(fast::exp2(s01 - nm1), float4(0.0f),
                           (nm1 <= affine4_kv::kNegInfHalf) ||
                               (s01 <= affine4_kv::kNegInfHalf));
      const float4 p10 =
          full_cf ? fast::exp2(s10 - nm0)
                  : select(fast::exp2(s10 - nm0), float4(0.0f),
                           (nm0 <= affine4_kv::kNegInfHalf) ||
                               (s10 <= affine4_kv::kNegInfHalf));
      const float4 p11 =
          full_cf ? fast::exp2(s11 - nm1)
                  : select(fast::exp2(s11 - nm1), float4(0.0f),
                           (nm1 <= affine4_kv::kNegInfHalf) ||
                               (s11 <= affine4_kv::kNegInfHalf));
      float ts0 = (p00.x + p00.y + p00.z + p00.w) +
                  (p10.x + p10.y + p10.z + p10.w);
      ts0 += simd_shuffle_xor(ts0, ushort(1));
      ts0 += simd_shuffle_xor(ts0, ushort(8));
      sum_s0 += ts0;

      float ts1 = (p01.x + p01.y + p01.z + p01.w) +
                  (p11.x + p11.y + p11.z + p11.w);
      ts1 += simd_shuffle_xor(ts1, ushort(1));
      ts1 += simd_shuffle_xor(ts1, ushort(8));
      sum_s1 += ts1;

      tg_mem.xchg[row_group][lane][0] = as_type<float4>(uint4(
          as_type<uint2>(half4(p00)).x, as_type<uint2>(half4(p00)).y,
          as_type<uint2>(half4(p01)).x, as_type<uint2>(half4(p01)).y));
      tg_mem.xchg[row_group][lane][1] = as_type<float4>(uint4(
          as_type<uint2>(half4(p10)).x, as_type<uint2>(half4(p10)).y,
          as_type<uint2>(half4(p11)).x, as_type<uint2>(half4(p11)).y));
      tg_mem.xchg[row_group][lane][2] = float4(fac0, fac1, 0.0f, 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint4 b0 = as_type<uint4>(tg_mem.xchg[row_group][lane][0]);
    const uint4 b1 = as_type<uint4>(tg_mem.xchg[row_group][lane][1]);
    const float2 fc = tg_mem.xchg[row_group][lane][2].xy;
    const half4 hp00 = as_type<half4>(b0.xy);
    const half4 hp01 = as_type<half4>(b0.zw);
    const half4 hp10 = as_type<half4>(b1.xy);
    const half4 hp11 = as_type<half4>(b1.zw);
    const F8 fac_vec(fc.x, fc.x, fc.x, fc.x, fc.y, fc.y, fc.y, fc.y);
    O0 *= fac_vec; O1 *= fac_vec; O2 *= fac_vec; O3 *= fac_vec;

    device const uchar *vp =
        cache_value + ulong(phys_page) * ulong(page_bytes_u32);
    device const ushort *v_cg = reinterpret_cast<device const ushort *>(
        vp + ulong(kvh) * head_code_bytes_u32);
    device const KvAffine4VecMeta *v_meta =
        reinterpret_cast<device const KvAffine4VecMeta *>(
            vp + all_codes_bytes_u32) +
        ulong(kvh) * p.page_tokens;

    #pragma clang loop unroll(disable)
    for (uint h2 = 0u; h2 < 2u; ++h2) {
      const H8 P_cur =
          (h2 == 0u)
              ? H8(hp00.x, hp00.y, hp00.z, hp00.w, hp01.x, hp01.y, hp01.z, hp01.w)
              : H8(hp10.x, hp10.y, hp10.z, hp10.w, hp11.x, hp11.y, hp11.z, hp11.w);
      const uint row_off = h2 * 16u;
      const uint r0 = sub_off + row_off + uint(sm), r1 = r0 + 8u;
      const bool ok0 = (short(int(row_off) + int(sm)) < valid_k);
      const bool ok1 = (short(int(row_off) + int(sm) + 8) < valid_k);
      const half s0 = ok0 ? v_meta[r0].scale[0] : 0.0h;
      const half z0 = ok0 ? v_meta[r0].zero[0] : 0.0h;
      const half s1 = ok1 ? v_meta[r1].scale[0] : 0.0h;
      const half z1 = ok1 ? v_meta[r1].zero[0] : 0.0h;
      device const ushort *p0 = v_cg + (ok0 ? r0 : sub_off) * 32u + sn_u16;
      device const ushort *p1 = v_cg + (ok1 ? r1 : sub_off) * 32u + sn_u16;
      {
        const H8 v0 = affine4_kv::dequant_ptr_aff4_h8(p0, p1, s0, z0, s1, z1, 0u);
        const H8 v1 = affine4_kv::dequant_ptr_aff4_h8(p0, p1, s0, z0, s1, z1, 4u);
        nax_mma_16x32x16_nn<half>(O0, O1, P_cur, v0, v1);
      }
      {
        const H8 v2 = affine4_kv::dequant_ptr_aff4_h8(p0, p1, s0, z0, s1, z1, 8u);
        const H8 v3 = affine4_kv::dequant_ptr_aff4_h8(p0, p1, s0, z0, s1, z1, 12u);
        nax_mma_16x32x16_nn<half>(O2, O3, P_cur, v2, v3);
      }
    }
    if (kb + 1u < kb_end) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  float rcp0 = 0.0f, rcp1 = 0.0f;
  if (d_part == 0u) {
    rcp0 = (sum_s0 > 0.0f) ? (1.0f / sum_s0) : 0.0f;
    rcp1 = (sum_s1 > 0.0f) ? (1.0f / sum_s1) : 0.0f;
    tg_mem.xchg[row_group][lane][2] = float4(rcp0, rcp1, 0.0f, 0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (d_part != 0u) {
    const float2 r = tg_mem.xchg[row_group][lane][2].xy;
    rcp0 = r.x; rcp1 = r.y;
  }

  device const bfloat *g_row0 =
      gate + ulong(tok0) * p.gate_token_stride +
      ulong(qh0) * p.gate_head_stride + d_offset;
  device const bfloat *g_row1 =
      gate + ulong(tok1) * p.gate_token_stride +
      ulong(qh1) * p.gate_head_stride + d_offset;
  device bfloat *o_row0 =
      output + (ulong(tok0) * p.query_heads + qh0) * BD + d_offset;
  device bfloat *o_row1 =
      output + (ulong(tok1) * p.query_heads + qh1) * BD + d_offset;

  if (apply_fwht64) {
    // Disjoint 64-float slice per SG inside d0_s0 (4 * 256 B = 1024 B <= 2048 B).
    threadgroup float *sg_buf =
        reinterpret_cast<threadgroup float *>(tg_mem.d0_s0) + uint(sg) * 64u;
    const uint row_idx = uint(sm);
    const uint col_base = uint(sn);
    #pragma clang loop unroll(disable)
    for (uint r = 0u; r < 8u; ++r) {
      if (qv0 && row_idx == r) {
        auto wf4 = [&](F8 oreg, uint off_c) {
          float4 v = float4(oreg[0], oreg[1], oreg[2], oreg[3]) * rcp0;
          if (p.gate_head_stride != 0u) {
            ushort4 gu = *reinterpret_cast<device const ushort4 *>(
                g_row0 + off_c + col_base);
            if (!warp_full_rows) gu = affine4_kv::gqa_clean_bf4_u16(gu);
            v /= (float4(1.0f) + exp(-float4(as_type<bfloat4>(gu))));
          }
          *reinterpret_cast<threadgroup float4 *>(sg_buf + off_c + col_base) =
              float4(bfloat4(v));
        };
        wf4(O0, 0u); wf4(O1, 16u); wf4(O2, 32u); wf4(O3, 48u);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const uint r_act = tm + r;
      if (r_act < active_m_rows) {
        uint tr = 0u, gr = 0u;
        affine4_kv::fast_divmod_g(m_off_base + r_act, repeat, tr, gr);
        float v0 = sg_buf[lane * 2u];
        float v1 = sg_buf[lane * 2u + 1u];
        omlx_m5_fwht64_sg32(v0, v1, lane);
        device bfloat *dst =
            output + (ulong(first_tok + tr) * p.query_heads + kvh * repeat + gr) *
                         BD +
            d_offset;
        *reinterpret_cast<device bfloat2 *>(dst + lane * 2u) =
            bfloat2(bfloat(v0), bfloat(v1));
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(disable)
    for (uint r = 0u; r < 8u; ++r) {
      if (qv1 && row_idx == r) {
        auto wf4 = [&](F8 oreg, uint off_c) {
          float4 v = float4(oreg[4], oreg[5], oreg[6], oreg[7]) * rcp1;
          if (p.gate_head_stride != 0u) {
            ushort4 gu = *reinterpret_cast<device const ushort4 *>(
                g_row1 + off_c + col_base);
            if (!warp_full_rows) gu = affine4_kv::gqa_clean_bf4_u16(gu);
            v /= (float4(1.0f) + exp(-float4(as_type<bfloat4>(gu))));
          }
          *reinterpret_cast<threadgroup float4 *>(sg_buf + off_c + col_base) =
              float4(bfloat4(v));
        };
        wf4(O0, 0u); wf4(O1, 16u); wf4(O2, 32u); wf4(O3, 48u);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const uint r_act = tm + 8u + r;
      if (r_act < active_m_rows) {
        uint tr = 0u, gr = 0u;
        affine4_kv::fast_divmod_g(m_off_base + r_act, repeat, tr, gr);
        float v0 = sg_buf[lane * 2u];
        float v1 = sg_buf[lane * 2u + 1u];
        omlx_m5_fwht64_sg32(v0, v1, lane);
        device bfloat *dst =
            output + (ulong(first_tok + tr) * p.query_heads + kvh * repeat + gr) *
                         BD +
            d_offset;
        *reinterpret_cast<device bfloat2 *>(dst + lane * 2u) =
            bfloat2(bfloat(v0), bfloat(v1));
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    return;
  }

  auto store_o = [&](F8 oreg, uint off_c) {
    if (qv0) {
      float4 o0_f = float4(oreg[0], oreg[1], oreg[2], oreg[3]) * rcp0;
      if (p.gate_head_stride != 0u) {
        ushort4 gu0 = *reinterpret_cast<device const ushort4 *>(
            g_row0 + uint(sn) + off_c);
        if (!warp_full_rows) gu0 = affine4_kv::gqa_clean_bf4_u16(gu0);
        o0_f /= (float4(1.0f) + exp(-float4(as_type<bfloat4>(gu0))));
      }
      *reinterpret_cast<device bfloat4 *>(o_row0 + uint(sn) + off_c) =
          bfloat4(o0_f);
    }
    if (qv1) {
      float4 o1_f = float4(oreg[4], oreg[5], oreg[6], oreg[7]) * rcp1;
      if (p.gate_head_stride != 0u) {
        ushort4 gu1 = *reinterpret_cast<device const ushort4 *>(
            g_row1 + uint(sn) + off_c);
        if (!warp_full_rows) gu1 = affine4_kv::gqa_clean_bf4_u16(gu1);
        o1_f /= (float4(1.0f) + exp(-float4(as_type<bfloat4>(gu1))));
      }
      *reinterpret_cast<device bfloat4 *>(o_row1 + uint(sn) + off_c) =
          bfloat4(o1_f);
    }
  };
  store_o(O0, 0u);
  store_o(O1, 16u);
  store_o(O2, 32u);
  store_o(O3, 48u);
}
