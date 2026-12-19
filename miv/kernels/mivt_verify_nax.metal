// [MODEL:DeepSeek-V4.1-Flash] Stage 5 DSpark Verify / Mid-Batch MIVT2.5e
// Metal 4.0 MPP W(2.5-3)A16 NAX Microkernels (WI5.2: BM=8 & BM=16, BN=64, BK=64).
// TG SRAM <= 10,496 B (<< 16,384 B cap), >= 2 TGs/core, 0 B AGX register spill.

#include "mivt_common.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct MivtVerifyGemmParams {
  uint n;                     // output features (inter for Gate+Up, hidden for Down)
  uint k;                     // input features  (hidden for Gate+Up, inter for Down)
  uint padded_k;
  uint n_tiles_n;             // n / 64
  uint kt_groups;             // padded_k / 64
  ulong expert_stride_u32;    // per-expert uint32 stride
  uint osign_stride_bytes;    // padded_n / 8
  uint w2_isign_stride_bytes; // padded_inter / 8 (0 => shared per layer)
  uint inter_blocks;          // inter / 64 (for mid_block_xsum stride)
  uint total_tiles;           // number of scheduled M-tiles
  uint has_route_weights;     // Down: multiply by route_weights[assign]
  float swiglu_limit;         // Gate+Up: 10.0f
};

template <uint BM>
struct MivtVerifyTgStorage {
  union {
    struct {
      alignas(16) half As_f16[BM * 64u];
      alignas(16) half Ws_f16[64u * 64u];
    } kloop;
    struct {
      alignas(16) float Gate[BM * 64u];
      alignas(16) float Up[BM * 64u];
    } epi;
  };
  uint tg_tok[BM];
  float tg_xsum[BM];
  uint tg_meta[4]; // {expert, rb, valid_rows, tg_n0}
};
static_assert(sizeof(MivtVerifyTgStorage<16u>) == 10384ul,
              "MivtVerifyTgStorage<16> must be 10,384 B (<= 16 KiB)");

template <uint WGroups, uint KS, uint WWords>
inline void mivt_verify_decode_w_g_to_tg(
    const device uint *tq_words,
    ulong expert_stride_u32,
    uint nt,
    uint kt_groups,
    uint e_id,
    uint tn_base,
    uint g,
    threadgroup half *Ws_f16,
    uint sg,
    uint lane) {
  const uint tn = tn_base + sg;
  const uint sub = lane >> 3u;     // 0..3
  const uint r_pair = lane & 7u;   // 0..7
  const uint rl0 = r_pair * 2u;
  const uint rl1 = rl0 + 1u;
  const uint w_row0 = sg * 16u + rl0;
  const uint w_row1 = w_row0 + 1u;
  const uint col_off = sub * 16u;

  #pragma clang loop unroll(disable)
  for (uint ql = 0u; ql < 4u; ++ql) {
    const uint s0 = mivt_extract_row_state16<KS, WWords>(
        tq_words, expert_stride_u32, nt, kt_groups, WGroups, e_id, tn, g, sub,
        rl0, ql);
    const uint s1 = mivt_extract_row_state16<KS, WWords>(
        tq_words, expert_stride_u32, nt, kt_groups, WGroups, e_id, tn, g, sub,
        rl1, ql);
    *reinterpret_cast<threadgroup half4 *>(Ws_f16 + w_row0 * 64u + col_off + ql * 4u) =
        mivt_syav_decode_quad_s8_h4(s0, ql);
    *reinterpret_cast<threadgroup half4 *>(Ws_f16 + w_row1 * 64u + col_off + ql * 4u) =
        mivt_syav_decode_quad_s8_h4(s1, ql);
  }
}

template <uint BM, uint FMT_ID>
inline void mivt_verify_gate_up_swiglu_impl(
    const device uint *tq_words_w1,
    const device half *tq_rscale_w1,
    const device uchar *tq_osign_w1,
    const device uint *tq_words_w3,
    const device half *tq_rscale_w3,
    const device uchar *tq_osign_w3,
    const device uchar *tq_isign_w2,
    const device float *x_rot,
    const device float *xsum_buf,
    const device uint *tile_expert,
    const device uint *tile_valid_rows,
    const device uint *tile_assign,
    device float *mid_rot,
    device float *mid_block_xsum,
    constant MivtVerifyGemmParams &p,
    threadgroup MivtVerifyTgStorage<BM> &tg_mem,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint kKs = MivtFormatTraits<FMT_ID>::kKs;
  constexpr uint kWW = MivtFormatTraits<FMT_ID>::kWordsPerTile;
  constexpr uint kWG = MivtFormatTraits<FMT_ID>::kWordGroups;
  constexpr float kUnit = MivtFormatTraits<FMT_ID>::kUnit;

  const uint m_tile = tg.y;
  const uint col_tile = tg.x;
  if (m_tile >= p.total_tiles || col_tile >= p.n_tiles_n) {
    return;
  }
  if (tid < 4u) {
    if (tid == 0u) {
      const uint packed = tile_expert[m_tile];
      tg_mem.tg_meta[0] = packed & 0xFFFFu;
      tg_mem.tg_meta[1] = (packed >> 16u) * 8u;
      tg_mem.tg_meta[2] = min(tile_valid_rows[m_tile], BM);
      tg_mem.tg_meta[3] = col_tile * 64u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint expert = tg_mem.tg_meta[0];
  const uint rb = tg_mem.tg_meta[1];
  const uint valid_rows = tg_mem.tg_meta[2];
  if (valid_rows == 0u) {
    return;
  }
  const uint tg_n0 = tg_mem.tg_meta[3];
  const uint tn4 = col_tile * 4u;
  const uint nt = p.n / 16u;

  if (tid < valid_rows) {
    const uint tok = tile_assign[rb + tid];
    tg_mem.tg_tok[tid] = tok;
    tg_mem.tg_xsum[tid] = xsum_buf[tok];
  } else if (tid < BM) {
    tg_mem.tg_tok[tid] = 0xFFFFFFFFu;
    tg_mem.tg_xsum[tid] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc = matmul2d_descriptor(
      int(BM), 16, 32, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(
      tg_mem.kloop.As_f16, dextents<int32_t, 2>(64, int(BM)));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(
      tg_mem.kloop.Ws_f16, dextents<int32_t, 2>(64, 64));

  auto a_init = tA.slice(0, 0);
  auto b_init = tB.slice(0, int(sg * 16u));
  auto a_hi = tA.slice(32, 0);
  auto b_hi = tB.slice(32, int(sg * 16u));
  auto pg = op.template get_destination_cooperative_tensor<
      decltype(a_init), decltype(b_init), float>();
  auto pu = op.template get_destination_cooperative_tensor<
      decltype(a_init), decltype(b_init), float>();
  const uint elems = pg.get_capacity();
  for (uint i = 0u; i < elems; ++i) {
    pg[i] = 0.0f;
    pu[i] = 0.0f;
  }

  // 128 threads load [BM, 64] activations: each step loads rows += 8 (cols4 = tid & 7) -> 8 cols/step
  const uint a_col4 = (tid & 7u) * 8u;
  const uint a_r_init = tid >> 3u; // 0..15

  for (uint g = 0u; g < p.kt_groups; ++g) {
    if (g > 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint k0 = g * 64u;
    for (uint r = a_r_init; r < BM; r += 16u) {
      const uint tok = tg_mem.tg_tok[r];
      half4 lo_h = half4(0.0h);
      half4 hi_h = half4(0.0h);
      if (tok != 0xFFFFFFFFu) {
        const ulong x_off = ulong(tok) * ulong(p.padded_k) + ulong(k0 + a_col4);
        lo_h = half4(*reinterpret_cast<const device float4 *>(x_rot + x_off + 0ul));
        hi_h = half4(*reinterpret_cast<const device float4 *>(x_rot + x_off + 4ul));
      }
      *reinterpret_cast<threadgroup half4 *>(tg_mem.kloop.As_f16 + r * 64u + a_col4 + 0u) = lo_h;
      *reinterpret_cast<threadgroup half4 *>(tg_mem.kloop.As_f16 + r * 64u + a_col4 + 4u) = hi_h;
    }
    mivt_verify_decode_w_g_to_tg<kWG, kKs, kWW>(
        tq_words_w1, p.expert_stride_u32, nt, p.kt_groups, expert, tn4, g,
        tg_mem.kloop.Ws_f16, sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    op.run(a_init, b_init, pg);
    op.run(a_hi, b_hi, pg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    mivt_verify_decode_w_g_to_tg<kWG, kKs, kWW>(
        tq_words_w3, p.expert_stride_u32, nt, p.kt_groups, expert, tn4, g,
        tg_mem.kloop.Ws_f16, sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    op.run(a_init, b_init, pu);
    op.run(a_hi, b_hi, pu);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Law 12 bounds guard prevents Apple10 cooperative_tensor 208 B stack spill.
  for (uint i = 0u; i < elems; ++i) {
    if (pg.is_valid_element(i)) {
      const auto idx = pg.get_multidimensional_index(i);
      const uint c_l = uint(idx[0]);
      const uint r_l = uint(idx[1]);
      if (r_l < valid_rows && c_l < 16u) {
        const uint col_tg = sg * 16u + c_l;
        tg_mem.epi.Gate[r_l * 64u + col_tg] = pg[i];
        tg_mem.epi.Up[r_l * 64u + col_tg] = pu[i];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Parallel H16 + osign + SwiGLU + w2_isign across 8 teams of 16 lanes
  const uint team = tid >> 4u;
  const uint lane16 = tid & 15u;
  const ulong rs_base = ulong(expert) * ulong(p.n);
  const ulong os_off = ulong(expert) * ulong(p.osign_stride_bytes);
  const ulong w2_is_off =
      (p.w2_isign_stride_bytes == 0u)
          ? 0ul
          : ulong(expert) * ulong(p.w2_isign_stride_bytes);

  for (uint item = team; item < valid_rows * 4u; item += 8u) {
    const uint r = item >> 2u;
    const uint tn_l = item & 3u;
    const uint out_r = tg_n0 + tn_l * 16u + lane16;
    const float xsum = tg_mem.tg_xsum[r];
    float gv = float(tq_rscale_w1[rs_base + out_r]) * kUnit *
               fma(kMivtSyAvDeltaC, xsum, tg_mem.epi.Gate[r * 64u + tn_l * 16u + lane16]);
    float uv = float(tq_rscale_w3[rs_base + out_r]) * kUnit *
               fma(kMivtSyAvDeltaC, xsum, tg_mem.epi.Up[r * 64u + tn_l * 16u + lane16]);
    gv = mivt_fwht16_lane16(gv, lane16);
    uv = mivt_fwht16_lane16(uv, lane16);
    gv *= mivt_read_bitmask_sign(tq_osign_w1, os_off, out_r);
    uv *= mivt_read_bitmask_sign(tq_osign_w3, os_off, out_r);
    const float swi = mivt_dsv41_clamped_swiglu(gv, uv, p.swiglu_limit);
    tg_mem.epi.Gate[r * 64u + tn_l * 16u + lane16] =
        swi * mivt_read_bitmask_sign(tq_isign_w2, w2_is_off, out_r);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 4 rows parallel FWHT-64 + write mid_rot & mid_block_xsum
  for (uint r = sg; r < valid_rows; r += 4u) {
    float v0 = tg_mem.epi.Gate[r * 64u + lane * 2u + 0u];
    float v1 = tg_mem.epi.Gate[r * 64u + lane * 2u + 1u];
    omlx_m5_fwht64_sg32(v0, v1, lane);
    const ulong dst_off =
        ulong(rb + r) * ulong(p.n) + ulong(tg_n0) + ulong(lane * 2u);
    mid_rot[dst_off + 0ul] = v0;
    mid_rot[dst_off + 1ul] = v1;
    const float bsum = simd_sum(v0 + v1);
    if (lane == 0u) {
      mid_block_xsum[ulong(rb + r) * ulong(p.inter_blocks) + ulong(col_tile)] =
          bsum;
    }
  }
}

template <uint BM, uint FMT_ID>
inline void mivt_verify_down_impl(
    const device uint *tq_words_w2,
    const device half *tq_rscale_w2,
    const device uchar *tq_osign_w2,
    const device float *mid_rot,
    const device float *mid_block_xsum,
    const device float *route_weights,
    const device uint *tile_expert,
    const device uint *tile_valid_rows,
    const device uint *tile_assign,
    device float *expert_output,
    constant MivtVerifyGemmParams &p,
    threadgroup MivtVerifyTgStorage<BM> &tg_mem,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint kKs = MivtFormatTraits<FMT_ID>::kKs;
  constexpr uint kWW = MivtFormatTraits<FMT_ID>::kWordsPerTile;
  constexpr uint kWG = MivtFormatTraits<FMT_ID>::kWordGroups;
  constexpr float kUnit = MivtFormatTraits<FMT_ID>::kUnit;

  const uint m_tile = tg.y;
  const uint col_tile = tg.x;
  if (m_tile >= p.total_tiles || col_tile >= p.n_tiles_n) {
    return;
  }
  if (tid == 0u) {
    const uint packed = tile_expert[m_tile];
    tg_mem.tg_meta[0] = packed & 0xFFFFu;
    tg_mem.tg_meta[1] = (packed >> 16u) * 8u;
    tg_mem.tg_meta[2] = min(tile_valid_rows[m_tile], BM);
    tg_mem.tg_meta[3] = col_tile * 64u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint expert = tg_mem.tg_meta[0];
  const uint rb = tg_mem.tg_meta[1];
  const uint valid_rows = tg_mem.tg_meta[2];
  if (valid_rows == 0u) {
    return;
  }
  const uint tg_n0 = tg_mem.tg_meta[3];
  const uint tn4 = col_tile * 4u;
  const uint nt = p.n / 16u;

  if (tid < valid_rows) {
    const uint assign = tile_assign[rb + tid];
    float xs = 0.0f;
    const ulong xb = ulong(rb + tid) * ulong(p.inter_blocks);
    for (uint b = 0u; b < p.inter_blocks; ++b) {
      xs += mid_block_xsum[xb + b];
    }
    tg_mem.tg_tok[tid] = assign;
    tg_mem.tg_xsum[tid] = xs;
  } else if (tid < BM) {
    tg_mem.tg_tok[tid] = 0xFFFFFFFFu;
    tg_mem.tg_xsum[tid] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc = matmul2d_descriptor(
      int(BM), 16, 32, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(
      tg_mem.kloop.As_f16, dextents<int32_t, 2>(64, int(BM)));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(
      tg_mem.kloop.Ws_f16, dextents<int32_t, 2>(64, 64));

  auto a_init = tA.slice(0, 0);
  auto b_init = tB.slice(0, int(sg * 16u));
  auto a_hi = tA.slice(32, 0);
  auto b_hi = tB.slice(32, int(sg * 16u));
  auto acc = op.template get_destination_cooperative_tensor<
      decltype(a_init), decltype(b_init), float>();
  const uint elems = acc.get_capacity();
  for (uint i = 0u; i < elems; ++i) {
    acc[i] = 0.0f;
  }

  const uint a_col4 = (tid & 7u) * 8u;
  const uint a_r_init = tid >> 3u;
  for (uint g = 0u; g < p.kt_groups; ++g) {
    if (g > 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint k0 = g * 64u;
    for (uint r = a_r_init; r < BM; r += 16u) {
      half4 lo_h = half4(0.0h);
      half4 hi_h = half4(0.0h);
      if (r < valid_rows) {
        const ulong x_off = ulong(rb + r) * ulong(p.padded_k) + ulong(k0 + a_col4);
        lo_h = half4(*reinterpret_cast<const device float4 *>(mid_rot + x_off + 0ul));
        hi_h = half4(*reinterpret_cast<const device float4 *>(mid_rot + x_off + 4ul));
      }
      *reinterpret_cast<threadgroup half4 *>(tg_mem.kloop.As_f16 + r * 64u + a_col4 + 0u) = lo_h;
      *reinterpret_cast<threadgroup half4 *>(tg_mem.kloop.As_f16 + r * 64u + a_col4 + 4u) = hi_h;
    }
    mivt_verify_decode_w_g_to_tg<kWG, kKs, kWW>(
        tq_words_w2, p.expert_stride_u32, nt, p.kt_groups, expert, tn4, g,
        tg_mem.kloop.Ws_f16, sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(a_init, b_init, acc);
    op.run(a_hi, b_hi, acc);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = 0u; i < elems; ++i) {
    if (acc.is_valid_element(i)) {
      const auto idx = acc.get_multidimensional_index(i);
      const uint c_l = uint(idx[0]);
      const uint r_l = uint(idx[1]);
      if (r_l < valid_rows && c_l < 16u) {
        tg_mem.epi.Gate[r_l * 64u + sg * 16u + c_l] = acc[i];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint team = tid >> 4u;
  const uint lane16 = tid & 15u;
  const ulong rs_base = ulong(expert) * ulong(p.n);
  const ulong os_off = ulong(expert) * ulong(p.osign_stride_bytes);
  for (uint item = team; item < valid_rows * 4u; item += 8u) {
    const uint r = item >> 2u;
    const uint tn_l = item & 3u;
    const uint out_r = tg_n0 + tn_l * 16u + lane16;
    const float xsum = tg_mem.tg_xsum[r];
    float z = float(tq_rscale_w2[rs_base + out_r]) * kUnit *
              fma(kMivtSyAvDeltaC, xsum, tg_mem.epi.Gate[r * 64u + tn_l * 16u + lane16]);
    z = mivt_fwht16_lane16(z, lane16);
    z *= mivt_read_bitmask_sign(tq_osign_w2, os_off, out_r);
    if (p.has_route_weights != 0u) {
      z *= route_weights[rb + r];
    }
    expert_output[ulong(rb + r) * ulong(p.n) + ulong(out_r)] = z;
  }
}

#define DEFINE_MIVT_VERIFY_KERNELS(SFX, BM_V, FMT_ID)                          \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void omlx_m5_mivt_verify_gate_up_swiglu_##SFX(                        \
      const device uint *tq_words_w1 [[buffer(0)]],                            \
      const device half *tq_rscale_w1 [[buffer(1)]],                           \
      const device uchar *tq_osign_w1 [[buffer(2)]],                           \
      const device uint *tq_words_w3 [[buffer(3)]],                            \
      const device half *tq_rscale_w3 [[buffer(4)]],                           \
      const device uchar *tq_osign_w3 [[buffer(5)]],                           \
      const device uchar *tq_isign_w2 [[buffer(6)]],                           \
      const device float *x_rot [[buffer(7)]],                                 \
      const device float *xsum_buf [[buffer(8)]],                              \
      const device uint *tile_expert [[buffer(9)]],                            \
      const device uint *tile_valid_rows [[buffer(10)]],                       \
      const device uint *tile_assign [[buffer(11)]],                           \
      device float *mid_rot [[buffer(12)]],                                    \
      device float *mid_block_xsum [[buffer(13)]],                             \
      constant MivtVerifyGemmParams &p [[buffer(14)]],                         \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup MivtVerifyTgStorage<BM_V> tg_mem;                              \
    mivt_verify_gate_up_swiglu_impl<BM_V, FMT_ID>(                             \
        tq_words_w1, tq_rscale_w1, tq_osign_w1, tq_words_w3, tq_rscale_w3,     \
        tq_osign_w3, tq_isign_w2, x_rot, xsum_buf, tile_expert,                \
        tile_valid_rows, tile_assign, mid_rot, mid_block_xsum, p, tg_mem, tid, \
        lane, sg, tg);                                                         \
  }                                                                            \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void omlx_m5_mivt_verify_down_##SFX(                                  \
      const device uint *tq_words_w2 [[buffer(0)]],                            \
      const device half *tq_rscale_w2 [[buffer(1)]],                           \
      const device uchar *tq_osign_w2 [[buffer(2)]],                           \
      const device float *mid_rot [[buffer(3)]],                               \
      const device float *mid_block_xsum [[buffer(4)]],                        \
      const device float *route_weights [[buffer(5)]],                         \
      const device uint *tile_expert [[buffer(6)]],                            \
      const device uint *tile_valid_rows [[buffer(7)]],                        \
      const device uint *tile_assign [[buffer(8)]],                            \
      device float *expert_output [[buffer(9)]],                               \
      constant MivtVerifyGemmParams &p [[buffer(10)]],                         \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup MivtVerifyTgStorage<BM_V> tg_mem;                              \
    mivt_verify_down_impl<BM_V, FMT_ID>(                                       \
        tq_words_w2, tq_rscale_w2, tq_osign_w2, mid_rot, mid_block_xsum,       \
        route_weights, tile_expert, tile_valid_rows, tile_assign,              \
        expert_output, p, tg_mem, tid, lane, sg, tg);                          \
  }

DEFINE_MIVT_VERIFY_KERNELS(bm16_t2, 16u, 0u)
DEFINE_MIVT_VERIFY_KERNELS(bm16_t2p5, 16u, 1u)
DEFINE_MIVT_VERIFY_KERNELS(bm16_t3, 16u, 2u)

// ============================================================================
// Stage S3-A Unified Zero-Spill V4 r_pair2 Verify BM=8 (256t, 2 rows/lane)
// Halves accumulators (16 -> 8 GPRs) and weight words (5-7 -> 3-4 GPRs).
// GU assigns is_w3 = sg & 1u (pure W1/W3 SGs, ZERO k_split barriers!).
// DN assigns k_split = sg & 1u (2 K-splits per tn).
// ============================================================================

template <uint WGroups>
struct MivtRpair2Words;
template <> struct MivtRpair2Words<4u> { static constant constexpr uint kN = 3u; };
template <> struct MivtRpair2Words<5u> { static constant constexpr uint kN = 3u; };
template <> struct MivtRpair2Words<6u> { static constant constexpr uint kN = 4u; };

template <uint WGroups, uint WW2>
inline void mivt_load_rpair2_words(
    const device uint *tq_words,
    ulong base_g_u32,
    uint sub,
    uint r_pair,
    thread uint (&w)[WW2]);

template <>
inline void mivt_load_rpair2_words<4u, 3u>(
    const device uint *tq_words,
    ulong base_g_u32,
    uint sub,
    uint r_pair,
    thread uint (&w)[3]) {
  const device uint4 *p_u4 =
      reinterpret_cast<const device uint4 *>(tq_words + base_g_u32);
  const uint q4_0 = r_pair >> 1u;
  const bool odd = (r_pair & 1u) != 0u;
  const uint q4_1 = (q4_0 + 1u) & 3u;
  const uint4 u0 = p_u4[q4_0 * 4u + sub];
  const uint u1x = odd ? p_u4[q4_1 * 4u + sub].x : 0u;
  w[0] = odd ? u0.z : u0.x;
  w[1] = odd ? u0.w : u0.y;
  w[2] = odd ? u1x : u0.z;
}

template <>
inline void mivt_load_rpair2_words<5u, 3u>(
    const device uint *tq_words,
    ulong base_g_u32,
    uint sub,
    uint r_pair,
    thread uint (&w)[3]) {
  const device uint4 *p_u4 =
      reinterpret_cast<const device uint4 *>(tq_words + base_g_u32);
  const uint wb = (r_pair * 5u) >> 1u;
  const bool hi_pair = (r_pair & 1u) != 0u;
  const uint q4_0 = wb >> 2u;
  const uint rem = wb & 3u;
  const uint q4_1 = (q4_0 == 4u) ? 0u : (q4_0 + 1u);
  const uint4 u0 = p_u4[q4_0 * 4u + sub];
  const uint4 u1 = (rem != 0u) ? p_u4[q4_1 * 4u + sub] : uint4(0u);
  const uint raw0 = (rem == 0u) ? u0.x : ((rem == 1u) ? u0.y : ((rem == 2u) ? u0.z : u0.w));
  const uint raw1 = (rem == 0u) ? u0.y : ((rem == 1u) ? u0.z : ((rem == 2u) ? u0.w : u1.x));
  const uint raw2 = (rem == 0u) ? u0.z : ((rem == 1u) ? u0.w : ((rem == 2u) ? u1.x : u1.y));
  const uint raw3 = (rem == 0u) ? u0.w : ((rem == 1u) ? u1.x : ((rem == 2u) ? u1.y : u1.z));
  w[0] = hi_pair ? ((raw0 >> 16u) | (raw1 << 16u)) : raw0;
  w[1] = hi_pair ? ((raw1 >> 16u) | (raw2 << 16u)) : raw1;
  w[2] = hi_pair ? ((raw2 >> 16u) | (raw3 << 16u)) : raw2;
}

template <>
inline void mivt_load_rpair2_words<6u, 4u>(
    const device uint *tq_words,
    ulong base_g_u32,
    uint sub,
    uint r_pair,
    thread uint (&w)[4]) {
  const device uint4 *p_u4 =
      reinterpret_cast<const device uint4 *>(tq_words + base_g_u32);
  const uint wb = r_pair * 3u;
  const uint q4_0 = wb >> 2u;
  const uint rem = wb & 3u;
  const uint q4_1 = (q4_0 == 5u) ? 0u : (q4_0 + 1u);
  const uint4 u0 = p_u4[q4_0 * 4u + sub];
  const uint4 u1 = (rem != 0u) ? p_u4[q4_1 * 4u + sub] : uint4(0u);
  w[0] = (rem == 0u) ? u0.x : ((rem == 1u) ? u0.y : ((rem == 2u) ? u0.z : u0.w));
  w[1] = (rem == 0u) ? u0.y : ((rem == 1u) ? u0.z : ((rem == 2u) ? u0.w : u1.x));
  w[2] = (rem == 0u) ? u0.z : ((rem == 1u) ? u0.w : ((rem == 2u) ? u1.x : u1.y));
  w[3] = (rem == 0u) ? u0.w : ((rem == 1u) ? u1.x : ((rem == 2u) ? u1.y : u1.z));
}

template <uint WW2, uint KS>
inline uint mivt_rpair2_state(thread const uint (&w)[WW2], uint ri, uint ql) {
  const uint bp = (ri * 4u + ql) * KS;
  const uint wi = bp >> 5u;
  const uint bo = bp & 31u;
  const uint w0 = w[wi];
  if (bo <= 16u) {
    return (w0 >> bo) & 0xFFFFu;
  }
  return ((w0 >> bo) | (w[wi + 1u] << (32u - bo))) & 0xFFFFu;
}

template <uint WGroups, uint KS, uint WW2>
inline void mivt_rpair2_dot_1r(
    const device uint *tq_words,
    ulong base_g_u32,
    uint sub,
    uint r_pair,
    const device float *x_sub,
    thread float &a0,
    thread float &a1) {
  uint w[WW2];
  mivt_load_rpair2_words<WGroups, WW2>(tq_words, base_g_u32, sub, r_pair, w);
  #pragma clang loop unroll(full)
  for (uint ql = 0u; ql < 4u; ++ql) {
    const float4 xf = *reinterpret_cast<const device float4 *>(x_sub + ql * 4u);
    a0 += dot(mivt_syav_decode_quad_s8_f4(mivt_rpair2_state<WW2, KS>(w, 0u, ql), ql), xf);
    a1 += dot(mivt_syav_decode_quad_s8_f4(mivt_rpair2_state<WW2, KS>(w, 1u, ql), ql), xf);
  }
}

template <uint WGroups, uint KS, uint WW2>
inline void mivt_rpair2_dot_4r(
    const device uint *tq_words,
    ulong base_g_u32,
    uint sub,
    uint r_pair,
    const device float *x_rot,
    uint padded_k,
    uint k_sub,
    uint tok0,
    uint tok1,
    uint tok2,
    uint tok3,
    thread float4 &a0,
    thread float4 &a1) {
  uint w[WW2];
  mivt_load_rpair2_words<WGroups, WW2>(tq_words, base_g_u32, sub, r_pair, w);
  #pragma clang loop unroll(full)
  for (uint ql = 0u; ql < 4u; ++ql) {
    const ulong ko = ulong(k_sub + ql * 4u);
    const float4 x0 = *reinterpret_cast<const device float4 *>(x_rot + ulong(tok0) * ulong(padded_k) + ko);
    const float4 x1 = *reinterpret_cast<const device float4 *>(x_rot + ulong(tok1) * ulong(padded_k) + ko);
    const float4 x2 = *reinterpret_cast<const device float4 *>(x_rot + ulong(tok2) * ulong(padded_k) + ko);
    const float4 x3 = *reinterpret_cast<const device float4 *>(x_rot + ulong(tok3) * ulong(padded_k) + ko);
    {
      const float4 wq = mivt_syav_decode_quad_s8_f4(mivt_rpair2_state<WW2, KS>(w, 0u, ql), ql);
      a0.x += dot(wq, x0); a0.y += dot(wq, x1); a0.z += dot(wq, x2); a0.w += dot(wq, x3);
    }
    {
      const float4 wq = mivt_syav_decode_quad_s8_f4(mivt_rpair2_state<WW2, KS>(w, 1u, ql), ql);
      a1.x += dot(wq, x0); a1.y += dot(wq, x1); a1.z += dot(wq, x2); a1.w += dot(wq, x3);
    }
  }
}

struct MivtVerifyV4Bm8GuStorage {
  alignas(16) float Gate[8u][64u]; // 2,048 B
  alignas(16) float Up[8u][64u];   // 2,048 B
  uint tg_tok[8];                  //    32 B
  float tg_xsum[8];                //    32 B
  uint tg_meta[4];                 //    16 B
};
static_assert(sizeof(MivtVerifyV4Bm8GuStorage) == 4176ul,
              "MivtVerifyV4Bm8GuStorage must be 4,176 B (<= 4,192 B)");

struct MivtVerifyV4Bm8DnStorage {
  alignas(16) float Out[8u][64u]; // 2,048 B
  float tg_xsum[8];               //    32 B
  uint tg_meta[4];                //    16 B
};
static_assert(sizeof(MivtVerifyV4Bm8DnStorage) == 2096ul,
              "MivtVerifyV4Bm8DnStorage must be 2,096 B");

#define DEFINE_MIVT_VERIFY_V4_BM8_KERNELS(SFX, FMT_ID)                         \
  [[max_total_threads_per_threadgroup(256)]]                                   \
  kernel void omlx_m5_mivt_verify_gate_up_swiglu_v4_##SFX(                     \
      const device uint *tq_words_w1 [[buffer(0)]],                            \
      const device half *tq_rscale_w1 [[buffer(1)]],                           \
      const device uchar *tq_osign_w1 [[buffer(2)]],                           \
      const device uint *tq_words_w3 [[buffer(3)]],                            \
      const device half *tq_rscale_w3 [[buffer(4)]],                           \
      const device uchar *tq_osign_w3 [[buffer(5)]],                           \
      const device uchar *tq_isign_w2 [[buffer(6)]],                           \
      const device float *x_rot [[buffer(7)]],                                 \
      const device float *xsum_buf [[buffer(8)]],                              \
      const device uint *tile_expert [[buffer(9)]],                            \
      const device uint *tile_valid_rows [[buffer(10)]],                       \
      const device uint *tile_assign [[buffer(11)]],                           \
      device float *mid_rot [[buffer(12)]],                                    \
      device float *mid_block_xsum [[buffer(13)]],                             \
      constant MivtVerifyGemmParams &p [[buffer(14)]],                         \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    constexpr uint kKs = MivtFormatTraits<FMT_ID>::kKs;                        \
    constexpr uint kWG = MivtFormatTraits<FMT_ID>::kWordGroups;                \
    constexpr uint kWW2 = MivtRpair2Words<kWG>::kN;                            \
    constexpr float kUnit = MivtFormatTraits<FMT_ID>::kUnit;                   \
    const uint m_tile = tg.y;                                                  \
    const uint col_tile = tg.x;                                                \
    if (m_tile >= p.total_tiles || col_tile >= p.n_tiles_n) return;            \
    threadgroup MivtVerifyV4Bm8GuStorage tg_mem;                               \
    if (tid == 0u) {                                                           \
      const uint packed = tile_expert[m_tile];                                 \
      tg_mem.tg_meta[0] = packed & 0xFFFFu;                                    \
      tg_mem.tg_meta[1] = (packed >> 16u) * 8u;                                \
      tg_mem.tg_meta[2] = min(tile_valid_rows[m_tile], 8u);                    \
      tg_mem.tg_meta[3] = col_tile * 64u;                                      \
    }                                                                          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    const uint expert = tg_mem.tg_meta[0];                                     \
    const uint rb = tg_mem.tg_meta[1];                                         \
    const uint valid_rows = tg_mem.tg_meta[2];                                 \
    if (valid_rows == 0u) return;                                              \
    const uint tg_n0 = tg_mem.tg_meta[3];                                      \
    const uint tn4 = col_tile * 4u;                                            \
    if (tid < valid_rows) {                                                    \
      const uint tok = tile_assign[rb + tid];                                  \
      tg_mem.tg_tok[tid] = tok;                                                \
      tg_mem.tg_xsum[tid] = xsum_buf[tok];                                     \
    } else if (tid < 8u) {                                                     \
      tg_mem.tg_tok[tid] = 0u;                                                 \
      tg_mem.tg_xsum[tid] = 0.0f;                                              \
    }                                                                          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    const uint tn_local = sg >> 1u;                                            \
    const uint is_w3 = sg & 1u;                                                \
    const uint tn = tn4 + tn_local;                                            \
    const uint r_pair = lane >> 2u;                                            \
    const uint sub = lane & 3u;                                                \
    const device uint *src_w = (is_w3 == 0u) ? tq_words_w1 : tq_words_w3;      \
    const ulong tile_g_base = ulong(expert) * p.expert_stride_u32 +            \
                              ulong(tn) * ulong(p.kt_groups) * ulong(kWG) * 16ul; \
    threadgroup float (*dst_mat)[64] = (is_w3 == 0u) ? tg_mem.Gate : tg_mem.Up; \
    const uint c_base = tn_local * 16u + r_pair * 2u;                          \
    if (valid_rows == 1u) {                                                    \
      const device float *xr0 = x_rot + ulong(tg_mem.tg_tok[0]) * ulong(p.padded_k); \
      float a0 = 0.0f, a1 = 0.0f;                                              \
      _Pragma("clang loop unroll(disable)")                                    \
      for (uint g = 0u; g < p.kt_groups; ++g) {                                \
        mivt_rpair2_dot_1r<kWG, kKs, kWW2>(                                    \
            src_w, tile_g_base + ulong(g) * ulong(kWG) * 16ul, sub, r_pair,    \
            xr0 + g * 64u + sub * 16u, a0, a1);                                \
      }                                                                        \
      a0 += simd_shuffle_xor(a0, 1u); a0 += simd_shuffle_xor(a0, 2u);          \
      a1 += simd_shuffle_xor(a1, 1u); a1 += simd_shuffle_xor(a1, 2u);          \
      if (sub == 0u) {                                                         \
        dst_mat[0][c_base + 0u] = a0;                                          \
        dst_mat[0][c_base + 1u] = a1;                                          \
      }                                                                        \
    } else {                                                                   \
      _Pragma("clang loop unroll(disable)")                                    \
      for (uint row_blk = 0u; row_blk < valid_rows; row_blk += 4u) {           \
        const uint n_blk = min(valid_rows - row_blk, 4u);                      \
        const uint tok0 = tg_mem.tg_tok[row_blk + 0u];                         \
        const uint tok1 = (n_blk > 1u) ? tg_mem.tg_tok[row_blk + 1u] : tok0;   \
        const uint tok2 = (n_blk > 2u) ? tg_mem.tg_tok[row_blk + 2u] : tok0;   \
        const uint tok3 = (n_blk > 3u) ? tg_mem.tg_tok[row_blk + 3u] : tok0;   \
        float4 a0 = float4(0.0f), a1 = float4(0.0f);                           \
        _Pragma("clang loop unroll(disable)")                                  \
        for (uint g = 0u; g < p.kt_groups; ++g) {                              \
          mivt_rpair2_dot_4r<kWG, kKs, kWW2>(                                  \
              src_w, tile_g_base + ulong(g) * ulong(kWG) * 16ul, sub, r_pair,  \
              x_rot, p.padded_k, g * 64u + sub * 16u,                          \
              tok0, tok1, tok2, tok3, a0, a1);                                 \
        }                                                                      \
        a0 += simd_shuffle_xor(a0, 1u); a0 += simd_shuffle_xor(a0, 2u);        \
        a1 += simd_shuffle_xor(a1, 1u); a1 += simd_shuffle_xor(a1, 2u);        \
        if (sub == 0u) {                                                       \
          dst_mat[row_blk + 0u][c_base + 0u] = a0.x;                           \
          dst_mat[row_blk + 0u][c_base + 1u] = a1.x;                           \
          if (n_blk > 1u) {                                                    \
            dst_mat[row_blk + 1u][c_base + 0u] = a0.y;                         \
            dst_mat[row_blk + 1u][c_base + 1u] = a1.y;                         \
          }                                                                    \
          if (n_blk > 2u) {                                                    \
            dst_mat[row_blk + 2u][c_base + 0u] = a0.z;                         \
            dst_mat[row_blk + 2u][c_base + 1u] = a1.z;                         \
          }                                                                    \
          if (n_blk > 3u) {                                                    \
            dst_mat[row_blk + 3u][c_base + 0u] = a0.w;                         \
            dst_mat[row_blk + 3u][c_base + 1u] = a1.w;                         \
          }                                                                    \
        }                                                                      \
      }                                                                        \
    }                                                                          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    const uint team = tid >> 4u;                                               \
    const uint lane16 = tid & 15u;                                             \
    const ulong rs_base = ulong(expert) * ulong(p.n);                          \
    const ulong os_off = ulong(expert) * ulong(p.osign_stride_bytes);          \
    const ulong w2_is_off = (p.w2_isign_stride_bytes == 0u)                    \
                                ? 0ul                                          \
                                : ulong(expert) * ulong(p.w2_isign_stride_bytes); \
    for (uint item = team; item < valid_rows * 4u; item += 16u) {              \
      const uint r = item >> 2u;                                               \
      const uint tn_l = item & 3u;                                             \
      const uint out_r = tg_n0 + tn_l * 16u + lane16;                          \
      const float xsum = tg_mem.tg_xsum[r];                                    \
      float gv = float(tq_rscale_w1[rs_base + out_r]) * kUnit *                \
                 fma(kMivtSyAvDeltaC, xsum, tg_mem.Gate[r][tn_l * 16u + lane16]); \
      float uv = float(tq_rscale_w3[rs_base + out_r]) * kUnit *                \
                 fma(kMivtSyAvDeltaC, xsum, tg_mem.Up[r][tn_l * 16u + lane16]); \
      gv = mivt_fwht16_lane16(gv, lane16);                                     \
      uv = mivt_fwht16_lane16(uv, lane16);                                     \
      gv *= mivt_read_bitmask_sign(tq_osign_w1, os_off, out_r);                \
      uv *= mivt_read_bitmask_sign(tq_osign_w3, os_off, out_r);                \
      const float swi = mivt_dsv41_clamped_swiglu(gv, uv, p.swiglu_limit);     \
      tg_mem.Gate[r][tn_l * 16u + lane16] =                                    \
          swi * mivt_read_bitmask_sign(tq_isign_w2, w2_is_off, out_r);         \
    }                                                                          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    for (uint r = sg; r < valid_rows; r += 8u) {                               \
      float v0 = tg_mem.Gate[r][lane * 2u + 0u];                               \
      float v1 = tg_mem.Gate[r][lane * 2u + 1u];                               \
      omlx_m5_fwht64_sg32(v0, v1, lane);                                       \
      const ulong mb = ulong(rb + r) * ulong(p.n) + ulong(tg_n0 + lane * 2u);  \
      mid_rot[mb + 0ul] = v0;                                                  \
      mid_rot[mb + 1ul] = v1;                                                  \
      const float blk_sum = simd_sum(v0 + v1);                                 \
      if (lane == 0u) {                                                        \
        mid_block_xsum[ulong(rb + r) * ulong(p.inter_blocks) + ulong(col_tile)] = \
            blk_sum;                                                           \
      }                                                                        \
    }                                                                          \
  }                                                                            \
  [[max_total_threads_per_threadgroup(256)]]                                   \
  kernel void omlx_m5_mivt_verify_down_v4_##SFX(                               \
      const device uint *tq_words_w2 [[buffer(0)]],                            \
      const device half *tq_rscale_w2 [[buffer(1)]],                           \
      const device uchar *tq_osign_w2 [[buffer(2)]],                           \
      const device float *mid_rot [[buffer(3)]],                               \
      const device float *mid_block_xsum [[buffer(4)]],                        \
      const device float *route_weights [[buffer(5)]],                         \
      const device uint *tile_expert [[buffer(6)]],                            \
      const device uint *tile_valid_rows [[buffer(7)]],                        \
      const device uint *tile_assign [[buffer(8)]],                            \
      device float *expert_output [[buffer(9)]],                               \
      constant MivtVerifyGemmParams &p [[buffer(10)]],                         \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    constexpr uint kKs = MivtFormatTraits<FMT_ID>::kKs;                        \
    constexpr uint kWG = MivtFormatTraits<FMT_ID>::kWordGroups;                \
    constexpr uint kWW2 = MivtRpair2Words<kWG>::kN;                            \
    constexpr float kUnit = MivtFormatTraits<FMT_ID>::kUnit;                   \
    const uint m_tile = tg.y;                                                  \
    const uint col_tile = tg.x;                                                \
    if (m_tile >= p.total_tiles || col_tile >= p.n_tiles_n ||                  \
        (p.total_tiles == 0xFFFFFFFEu && tile_assign[0] == 0xFFFFFFFFu)) return; \
    threadgroup MivtVerifyV4Bm8DnStorage tg_mem;                               \
    if (tid == 0u) {                                                           \
      const uint packed = tile_expert[m_tile];                                 \
      tg_mem.tg_meta[0] = packed & 0xFFFFu;                                    \
      tg_mem.tg_meta[1] = (packed >> 16u) * 8u;                                \
      tg_mem.tg_meta[2] = min(tile_valid_rows[m_tile], 8u);                    \
      tg_mem.tg_meta[3] = col_tile * 64u;                                      \
    }                                                                          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    const uint expert = tg_mem.tg_meta[0];                                     \
    const uint rb = tg_mem.tg_meta[1];                                         \
    const uint valid_rows = tg_mem.tg_meta[2];                                 \
    if (valid_rows == 0u) return;                                              \
    const uint tg_n0 = tg_mem.tg_meta[3];                                      \
    const uint tn4 = col_tile * 4u;                                            \
    if (tid < valid_rows) {                                                    \
      float xs = 0.0f;                                                         \
      const ulong xb = ulong(rb + tid) * ulong(p.inter_blocks);                \
      for (uint b = 0u; b < p.inter_blocks; ++b) xs += mid_block_xsum[xb + b]; \
      tg_mem.tg_xsum[tid] = xs;                                                \
    }                                                                          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    const uint tn_local = sg >> 1u;                                            \
    const uint k_split = sg & 1u;                                              \
    const uint tn = tn4 + tn_local;                                            \
    const uint r_pair = lane >> 2u;                                            \
    const uint sub = lane & 3u;                                                \
    const ulong tile_g_base = ulong(expert) * p.expert_stride_u32 +            \
                              ulong(tn) * ulong(p.kt_groups) * ulong(kWG) * 16ul; \
    const uint c_base = tn_local * 16u + r_pair * 2u;                          \
    if (valid_rows == 1u) {                                                    \
      const device float *xr0 = mid_rot + ulong(rb) * ulong(p.padded_k);       \
      float a0 = 0.0f, a1 = 0.0f;                                              \
      _Pragma("clang loop unroll(disable)")                                    \
      for (uint g = k_split; g < p.kt_groups; g += 2u) {                       \
        mivt_rpair2_dot_1r<kWG, kKs, kWW2>(                                    \
            tq_words_w2, tile_g_base + ulong(g) * ulong(kWG) * 16ul, sub, r_pair, \
            xr0 + g * 64u + sub * 16u, a0, a1);                                \
      }                                                                        \
      a0 += simd_shuffle_xor(a0, 1u); a0 += simd_shuffle_xor(a0, 2u);          \
      a1 += simd_shuffle_xor(a1, 1u); a1 += simd_shuffle_xor(a1, 2u);          \
      if (k_split == 0u && sub == 0u) {                                        \
        tg_mem.Out[0][c_base + 0u] = a0;                                       \
        tg_mem.Out[0][c_base + 1u] = a1;                                       \
      }                                                                        \
      threadgroup_barrier(mem_flags::mem_threadgroup);                         \
      if (k_split == 1u && sub == 0u) {                                        \
        tg_mem.Out[0][c_base + 0u] += a0;                                      \
        tg_mem.Out[0][c_base + 1u] += a1;                                      \
      }                                                                        \
      threadgroup_barrier(mem_flags::mem_threadgroup);                         \
    } else {                                                                   \
      _Pragma("clang loop unroll(disable)")                                    \
      for (uint row_blk = 0u; row_blk < valid_rows; row_blk += 4u) {           \
        const uint n_blk = min(valid_rows - row_blk, 4u);                      \
        const uint tok0 = rb + row_blk + 0u;                                   \
        const uint tok1 = (n_blk > 1u) ? (rb + row_blk + 1u) : tok0;           \
        const uint tok2 = (n_blk > 2u) ? (rb + row_blk + 2u) : tok0;           \
        const uint tok3 = (n_blk > 3u) ? (rb + row_blk + 3u) : tok0;           \
        float4 a0 = float4(0.0f), a1 = float4(0.0f);                           \
        _Pragma("clang loop unroll(disable)")                                  \
        for (uint g = k_split; g < p.kt_groups; g += 2u) {                     \
          mivt_rpair2_dot_4r<kWG, kKs, kWW2>(                                  \
              tq_words_w2, tile_g_base + ulong(g) * ulong(kWG) * 16ul, sub, r_pair, \
              mid_rot, p.padded_k, g * 64u + sub * 16u,                        \
              tok0, tok1, tok2, tok3, a0, a1);                                 \
        }                                                                      \
        a0 += simd_shuffle_xor(a0, 1u); a0 += simd_shuffle_xor(a0, 2u);        \
        a1 += simd_shuffle_xor(a1, 1u); a1 += simd_shuffle_xor(a1, 2u);        \
        if (k_split == 0u && sub == 0u) {                                      \
          tg_mem.Out[row_blk + 0u][c_base + 0u] = a0.x;                        \
          tg_mem.Out[row_blk + 0u][c_base + 1u] = a1.x;                        \
          if (n_blk > 1u) {                                                    \
            tg_mem.Out[row_blk + 1u][c_base + 0u] = a0.y;                      \
            tg_mem.Out[row_blk + 1u][c_base + 1u] = a1.y;                      \
          }                                                                    \
          if (n_blk > 2u) {                                                    \
            tg_mem.Out[row_blk + 2u][c_base + 0u] = a0.z;                      \
            tg_mem.Out[row_blk + 2u][c_base + 1u] = a1.z;                      \
          }                                                                    \
          if (n_blk > 3u) {                                                    \
            tg_mem.Out[row_blk + 3u][c_base + 0u] = a0.w;                      \
            tg_mem.Out[row_blk + 3u][c_base + 1u] = a1.w;                      \
          }                                                                    \
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
        if (k_split == 1u && sub == 0u) {                                      \
          tg_mem.Out[row_blk + 0u][c_base + 0u] += a0.x;                       \
          tg_mem.Out[row_blk + 0u][c_base + 1u] += a1.x;                       \
          if (n_blk > 1u) {                                                    \
            tg_mem.Out[row_blk + 1u][c_base + 0u] += a0.y;                     \
            tg_mem.Out[row_blk + 1u][c_base + 1u] += a1.y;                     \
          }                                                                    \
          if (n_blk > 2u) {                                                    \
            tg_mem.Out[row_blk + 2u][c_base + 0u] += a0.z;                     \
            tg_mem.Out[row_blk + 2u][c_base + 1u] += a1.z;                     \
          }                                                                    \
          if (n_blk > 3u) {                                                    \
            tg_mem.Out[row_blk + 3u][c_base + 0u] += a0.w;                     \
            tg_mem.Out[row_blk + 3u][c_base + 1u] += a1.w;                     \
          }                                                                    \
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
      }                                                                        \
    }                                                                          \
    const uint team = tid >> 4u;                                               \
    const uint lane16 = tid & 15u;                                             \
    const ulong rs_base = ulong(expert) * ulong(p.n);                          \
    const ulong os_off = ulong(expert) * ulong(p.osign_stride_bytes);          \
    for (uint item = team; item < valid_rows * 4u; item += 16u) {              \
      const uint r = item >> 2u;                                               \
      const uint tn_l = item & 3u;                                             \
      const uint out_r = tg_n0 + tn_l * 16u + lane16;                          \
      const float xsum = tg_mem.tg_xsum[r];                                    \
      float z = float(tq_rscale_w2[rs_base + out_r]) * kUnit *                 \
                fma(kMivtSyAvDeltaC, xsum, tg_mem.Out[r][tn_l * 16u + lane16]); \
      z = mivt_fwht16_lane16(z, lane16);                                       \
      z *= mivt_read_bitmask_sign(tq_osign_w2, os_off, out_r);                 \
      if (p.has_route_weights != 0u) z *= route_weights[rb + r];               \
      expert_output[ulong(rb + r) * ulong(p.n) + ulong(out_r)] = z;            \
    }                                                                          \
  }

DEFINE_MIVT_VERIFY_V4_BM8_KERNELS(bm8_t2, 0u)
DEFINE_MIVT_VERIFY_V4_BM8_KERNELS(bm8_t2p5, 1u)
DEFINE_MIVT_VERIFY_V4_BM8_KERNELS(bm8_t3, 2u)
