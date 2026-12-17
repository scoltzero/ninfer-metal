#include "common_math.h"
#include "fp4_codec.h"
#include "fwht64.h"
#include <metal_atomic>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct MoeNaxBucketParams {
  uint tokens;
  uint top_k;
  uint h;
  uint max_tiles;
};

struct MoeNaxGemmParams {
  uint n;
  uint k;
  uint padded_k;
  uint max_tiles;
  uint top_k;
};

inline uint moe_source_token(uint assignment, constant MoeNaxGemmParams &p) {
  const uint tk = p.top_k & 0xFFFFu;
  return tk == 8u ? assignment >> 3u : assignment / tk;
}

// [MODEL:Qwen4-35B-A3B] Bit 31 of MoeNaxGemmParams::top_k selects Qwen4 0-ULP pre-score bfloat rounding.
inline bfloat moe_nax_scale_down_elem(float val, float score, bool qwen4_round) {
  const float ev = qwen4_round ? float(bfloat(val)) : val;
  return bfloat(ev * score);
}

using MoeMxfp4ScaleTag =
    tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
using MoeMxfp4WeightTensor =
    tensor<device metal_fp4_e2m1_format, dextents<int32_t, 2>, tensor_inline, MoeMxfp4ScaleTag>;

// Helper: Exact 0-ULP top-8 logit selection per token inside a 256-thread (8-SG) TG.
// Matches omlx_m5_forward_router_top8_logits bit-for-bit.
inline void moe_nax_router_top8_in_tg(
    device const bfloat *logits,
    device uint *indices,
    device bfloat *scores,
    uint tokens,
    uint lane,
    uint sg) {
  for (uint tok = sg; tok < tokens; tok += 8u) {
    float values[8];
    uint taken_mask = 0u;
#pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
      values[i] = float(logits[ulong(tok) * 256ul + lane * 8u + i]);
    }
    float selected[8];
    uint ids[8];
#pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
      int tier = -1;
      float best = -INFINITY;
      uint best_local = 0u;
#pragma clang loop unroll(full)
      for (uint i = 0u; i < 8u; ++i) {
        if ((taken_mask & (1u << i)) != 0u) {
          continue;
        }
        const int candidate_tier = isnan(values[i]) ? 0 : 1;
        const float candidate_val = candidate_tier == 1 ? values[i] : -INFINITY;
        if (candidate_tier > tier ||
            (candidate_tier == tier && candidate_val >= best)) {
          tier = candidate_tier;
          best = candidate_val;
          best_local = i;
        }
      }
      const int global_tier = simd_max(tier);
      if (global_tier < 0) {
        selected[k] = -INFINITY;
        ids[k] = 0u;
        continue;
      }
      const bool in_tier = (tier == global_tier);
      const float maximum = simd_max(in_tier ? best : -INFINITY);
      const bool is_best = in_tier && (best == maximum);
      const uint id = lane * 8u + best_local;
      const uint winner = simd_max(is_best ? id : 0u);
      if (is_best && id == winner) {
        taken_mask |= (1u << best_local);
      }
      selected[k] = global_tier == 1 ? maximum : -INFINITY;
      ids[k] = winner;
    }
    if (lane == 0u) {
      float sum = 0.0f;
      float probabilities[8];
      const float max_logit = selected[0];
      for (uint k = 0u; k < 8u; ++k) {
        if (max_logit == -INFINITY || isnan(max_logit) || isnan(selected[k])) {
          probabilities[k] = 0.0f;
        } else if (max_logit == INFINITY) {
          probabilities[k] = selected[k] == INFINITY ? 1.0f : 0.0f;
        } else {
          probabilities[k] =
              selected[k] == -INFINITY ? 0.0f : exp(selected[k] - max_logit);
        }
        sum += probabilities[k];
      }
      for (uint k = 0u; k < 8u; ++k) {
        indices[ulong(tok) * 8ul + k] = ids[k];
        scores[ulong(tok) * 8ul + k] =
            sum > 0.0f && isfinite(sum) ? bfloat(probabilities[k] / sum)
                                        : bfloat(0.0f);
      }
    }
  }
}

inline void moe_nax_bucket_schedule_bm8_impl(
    device const uint *route_ids,
    device uint *tile_expert,
    device uint *tile_valid_rows,
    device uint *tile_assign,
    device uint *total_tiles_out,
    constant MoeNaxBucketParams &p,
    threadgroup ushort (&chunk_hist)[256][16],
    threadgroup uint (&tile_starts)[256],
    threadgroup uint (&sg_sums)[8],
    uint tid,
    uint lane,
    uint sg) {
  for (uint c = 0u; c < 16u; ++c) {
    chunk_hist[tid][c] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_assign = p.tokens * p.top_k;
  const uint chunk_len = (total_assign + 15u) / 16u;

  if (tid < 16u && chunk_len > 0u) {
    const uint a0 = min(tid * chunk_len, total_assign);
    const uint a1 = min(a0 + chunk_len, total_assign);
    for (uint a = a0; a < a1; ++a) {
      const uint exp_id = route_ids[a];
      if (exp_id < 256u) {
        chunk_hist[exp_id][tid] = ushort(uint(chunk_hist[exp_id][tid]) + 1u);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint my_count = 0u;
  for (uint c = 0u; c < 16u; ++c) {
    const uint cnt = uint(chunk_hist[tid][c]);
    chunk_hist[tid][c] = ushort(my_count);
    my_count += cnt;
  }
  const uint my_tiles = (my_count + 7u) / 8u;

  const uint prefix_in_sg = simd_prefix_exclusive_sum(my_tiles);
  const uint sg_total = simd_sum(my_tiles);
  if (lane == 0u) {
    sg_sums[sg] = sg_total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint sg_base = 0u;
  for (uint s = 0u; s < sg; ++s) {
    sg_base += sg_sums[s];
  }
  const uint start_tile = sg_base + prefix_in_sg;
  tile_starts[tid] = start_tile;
  if (tid == 255u) {
    const uint capped = min(start_tile + my_tiles, p.max_tiles);
    total_tiles_out[0] = capped;
    total_tiles_out[1] = 1u;
    total_tiles_out[2] = max(capped, 1u);
    total_tiles_out[3] = 1u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint t = 0u; t < my_tiles; ++t) {
    const uint global_t = start_tile + t;
    if (global_t < p.max_tiles) {
      tile_expert[global_t] = tid;
      const uint rem = my_count - t * 8u;
      const uint vr = min(8u, rem);
      tile_valid_rows[global_t] = vr;
      for (uint r = vr; r < 8u; ++r) {
        tile_assign[global_t * 8u + r] = 0xFFFFFFFFu;
      }
    }
  }

  if (tid < 16u && chunk_len > 0u) {
    const uint a0 = min(tid * chunk_len, total_assign);
    const uint a1 = min(a0 + chunk_len, total_assign);
    for (uint a = a0; a < a1; ++a) {
      const uint exp_id = route_ids[a];
      if (exp_id < 256u) {
        const uint cursor = uint(chunk_hist[exp_id][tid]);
        chunk_hist[exp_id][tid] = ushort(cursor + 1u);
        const uint global_t = tile_starts[exp_id] + (cursor / 8u);
        const uint rm = cursor % 8u;
        if (global_t < p.max_tiles) {
          tile_assign[global_t * 8u + rm] = a;
        }
      }
    }
  }
}

template <uint WBM>
inline void moe_nax_bucket_schedule_wide_impl(
    device const uint *route_ids,
    device uint *tile_expert,
    device uint *tile_valid_rows,
    device uint *tile_assign,
    device uint *total_tiles_out,
    constant MoeNaxBucketParams &p,
    threadgroup ushort (&chunk_hist)[256][16],
    threadgroup uint (&tile_starts_8)[256],
    threadgroup uint (&tile_starts_w)[256],
    threadgroup uint (&sg_sums_8)[8],
    threadgroup uint (&sg_sums_w)[8],
    uint tid,
    uint lane,
    uint sg) {
  static_assert(WBM == 32u || WBM == 64u, "WBM must be 32 or 64");
  constexpr uint kEightPerW = WBM / 8u;
  for (uint c = 0u; c < 16u; ++c) {
    chunk_hist[tid][c] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_assign = p.tokens * p.top_k;
  const uint chunk_len = (total_assign + 15u) / 16u;

  if (tid < 16u && chunk_len > 0u) {
    const uint a0 = min(tid * chunk_len, total_assign);
    const uint a1 = min(a0 + chunk_len, total_assign);
    for (uint a = a0; a < a1; ++a) {
      const uint exp_id = route_ids[a];
      if (exp_id < 256u) {
        chunk_hist[exp_id][tid] = ushort(uint(chunk_hist[exp_id][tid]) + 1u);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint my_count = 0u;
  for (uint c = 0u; c < 16u; ++c) {
    const uint cnt = uint(chunk_hist[tid][c]);
    chunk_hist[tid][c] = ushort(my_count);
    my_count += cnt;
  }
  const uint my_8tiles = (my_count + 7u) / 8u;
  const uint my_wtiles = (my_count + (WBM - 1u)) / WBM;

  const uint prefix_8 = simd_prefix_exclusive_sum(my_8tiles);
  const uint sg_total_8 = simd_sum(my_8tiles);
  const uint prefix_w = simd_prefix_exclusive_sum(my_wtiles);
  const uint sg_total_w = simd_sum(my_wtiles);
  if (lane == 0u) {
    sg_sums_8[sg] = sg_total_8;
    sg_sums_w[sg] = sg_total_w;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint sg_base_8 = 0u;
  uint sg_base_w = 0u;
  for (uint s = 0u; s < sg; ++s) {
    sg_base_8 += sg_sums_8[s];
    sg_base_w += sg_sums_w[s];
  }
  const uint start_8tile = sg_base_8 + prefix_8;
  const uint start_wtile = sg_base_w + prefix_w;
  tile_starts_8[tid] = start_8tile;
  tile_starts_w[tid] = start_wtile;
  if (tid == 255u) {
    const uint capped_8 = min(start_8tile + my_8tiles, p.max_tiles);
    const uint capped_w = min(start_wtile + my_wtiles, p.max_tiles);
    total_tiles_out[0] = capped_8;
    total_tiles_out[1] = capped_w;
    total_tiles_out[2] = max(capped_8, 1u);
    total_tiles_out[3] = max(capped_w, 1u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint t8 = 0u; t8 < my_8tiles; ++t8) {
    const uint global_t8 = start_8tile + t8;
    if (global_t8 < p.max_tiles) {
      const uint rem8 = my_count - t8 * 8u;
      const uint vr8 = min(8u, rem8);
      for (uint r = vr8; r < 8u; ++r) {
        tile_assign[global_t8 * 8u + r] = 0xFFFFFFFFu;
      }
    }
  }

  for (uint tw = 0u; tw < my_wtiles; ++tw) {
    const uint global_tw = start_wtile + tw;
    if (global_tw < p.max_tiles) {
      const uint first_8tile = start_8tile + tw * kEightPerW;
      const uint rem_w = my_count - tw * WBM;
      const uint vr_w = (first_8tile < p.max_tiles)
                            ? min(min(WBM, rem_w), (p.max_tiles - first_8tile) * 8u)
                            : 0u;
      tile_expert[global_tw] = (first_8tile << 16u) | tid;
      tile_valid_rows[global_tw] = vr_w;
    }
  }

  if (tid < 16u && chunk_len > 0u) {
    const uint a0 = min(tid * chunk_len, total_assign);
    const uint a1 = min(a0 + chunk_len, total_assign);
    for (uint a = a0; a < a1; ++a) {
      const uint exp_id = route_ids[a];
      if (exp_id < 256u) {
        const uint cursor = uint(chunk_hist[exp_id][tid]);
        chunk_hist[exp_id][tid] = ushort(cursor + 1u);
        const uint global_t8 = tile_starts_8[exp_id] + (cursor / 8u);
        const uint rm = cursor % 8u;
        if (global_t8 < p.max_tiles) {
          tile_assign[global_t8 * 8u + rm] = a;
        }
      }
    }
  }
}

// Step 1: Deterministic parallel 16-chunk bucketing of (tokens * top_k) expert
// assignments into BM=8 tiles per expert (up to 256 experts).
// Avoids 256x redundant full-array scans while preserving exact ascending
// assignment order within every expert tile.
kernel void omlx_m5_moe_nax_bucket_schedule(
    device const uint *route_ids [[buffer(0)]],
    device uint *tile_expert [[buffer(1)]],
    device uint *tile_valid_rows [[buffer(2)]],
    device uint *tile_assign [[buffer(3)]],
    device uint *total_tiles_out [[buffer(4)]],
    constant MoeNaxBucketParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup ushort chunk_hist[256][16];
  threadgroup uint tile_starts[256];
  threadgroup uint sg_sums[8];
  moe_nax_bucket_schedule_bm8_impl(
      route_ids, tile_expert, tile_valid_rows, tile_assign, total_tiles_out, p,
      chunk_hist, tile_starts, sg_sums, tid, lane, sg);
}

kernel void omlx_m5_moe_nax_router_top8_bucket_schedule(
    device const bfloat *router_logits [[buffer(0)]],
    device uint *route_ids [[buffer(1)]],
    device bfloat *route_scores [[buffer(2)]],
    device uint *tile_expert [[buffer(3)]],
    device uint *tile_valid_rows [[buffer(4)]],
    device uint *tile_assign [[buffer(5)]],
    device uint *total_tiles_out [[buffer(6)]],
    constant MoeNaxBucketParams &p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup ushort chunk_hist[256][16];
  threadgroup uint tile_starts[256];
  threadgroup uint sg_sums[8];
  moe_nax_router_top8_in_tg(router_logits, route_ids, route_scores, p.tokens, lane, sg);
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  moe_nax_bucket_schedule_bm8_impl(
      route_ids, tile_expert, tile_valid_rows, tile_assign, total_tiles_out, p,
      chunk_hist, tile_starts, sg_sums, tid, lane, sg);
}

kernel void omlx_m5_moe_nax_bucket_schedule_bm32(
    device const uint *route_ids [[buffer(0)]],
    device uint *tile_expert [[buffer(1)]],
    device uint *tile_valid_rows [[buffer(2)]],
    device uint *tile_assign [[buffer(3)]],
    device uint *total_tiles_out [[buffer(4)]],
    constant MoeNaxBucketParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup ushort chunk_hist[256][16];
  threadgroup uint tile_starts_8[256];
  threadgroup uint tile_starts_w[256];
  threadgroup uint sg_sums_8[8];
  threadgroup uint sg_sums_w[8];
  moe_nax_bucket_schedule_wide_impl<32u>(
      route_ids, tile_expert, tile_valid_rows, tile_assign, total_tiles_out, p,
      chunk_hist, tile_starts_8, tile_starts_w, sg_sums_8, sg_sums_w, tid, lane, sg);
}

kernel void omlx_m5_moe_nax_router_top8_bucket_schedule_bm32(
    device const bfloat *router_logits [[buffer(0)]],
    device uint *route_ids [[buffer(1)]],
    device bfloat *route_scores [[buffer(2)]],
    device uint *tile_expert [[buffer(3)]],
    device uint *tile_valid_rows [[buffer(4)]],
    device uint *tile_assign [[buffer(5)]],
    device uint *total_tiles_out [[buffer(6)]],
    constant MoeNaxBucketParams &p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup ushort chunk_hist[256][16];
  threadgroup uint tile_starts_8[256];
  threadgroup uint tile_starts_w[256];
  threadgroup uint sg_sums_8[8];
  threadgroup uint sg_sums_w[8];
  moe_nax_router_top8_in_tg(router_logits, route_ids, route_scores, p.tokens, lane, sg);
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  moe_nax_bucket_schedule_wide_impl<32u>(
      route_ids, tile_expert, tile_valid_rows, tile_assign, total_tiles_out, p,
      chunk_hist, tile_starts_8, tile_starts_w, sg_sums_8, sg_sums_w, tid, lane, sg);
}

kernel void omlx_m5_moe_nax_bucket_schedule_bm64(
    device const uint *route_ids [[buffer(0)]],
    device uint *tile_expert [[buffer(1)]],
    device uint *tile_valid_rows [[buffer(2)]],
    device uint *tile_assign [[buffer(3)]],
    device uint *total_tiles_out [[buffer(4)]],
    constant MoeNaxBucketParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup ushort chunk_hist[256][16];
  threadgroup uint tile_starts_8[256];
  threadgroup uint tile_starts_w[256];
  threadgroup uint sg_sums_8[8];
  threadgroup uint sg_sums_w[8];
  moe_nax_bucket_schedule_wide_impl<64u>(
      route_ids, tile_expert, tile_valid_rows, tile_assign, total_tiles_out, p,
      chunk_hist, tile_starts_8, tile_starts_w, sg_sums_8, sg_sums_w, tid, lane, sg);
}

kernel void omlx_m5_moe_nax_router_top8_bucket_schedule_bm64(
    device const bfloat *router_logits [[buffer(0)]],
    device uint *route_ids [[buffer(1)]],
    device bfloat *route_scores [[buffer(2)]],
    device uint *tile_expert [[buffer(3)]],
    device uint *tile_valid_rows [[buffer(4)]],
    device uint *tile_assign [[buffer(5)]],
    device uint *total_tiles_out [[buffer(6)]],
    constant MoeNaxBucketParams &p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup ushort chunk_hist[256][16];
  threadgroup uint tile_starts_8[256];
  threadgroup uint tile_starts_w[256];
  threadgroup uint sg_sums_8[8];
  threadgroup uint sg_sums_w[8];
  moe_nax_router_top8_in_tg(router_logits, route_ids, route_scores, p.tokens, lane, sg);
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  moe_nax_bucket_schedule_wide_impl<64u>(
      route_ids, tile_expert, tile_valid_rows, tile_assign, total_tiles_out, p,
      chunk_hist, tile_starts_8, tile_starts_w, sg_sums_8, sg_sums_w, tid, lane, sg);
}

// Step 2 (MXFP4): Gather & cast BF16 norm rows into tiled FP16 [max_tiles * 8, h] with exact power-of-2 row scale.
kernel void omlx_m5_moe_nax_gather_f16(
    device const bfloat *norm [[buffer(0)]],
    device const uint *tile_assign [[buffer(1)]],
    device const uint *total_tiles [[buffer(2)]],
    device half *x_f16 [[buffer(3)]],
    device float *row_scale [[buffer(4)]],
    constant MoeNaxBucketParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint out_row = tg.y;
  const uint active_rows = total_tiles[0] * 8u;
  if (out_row >= active_rows || out_row >= p.max_tiles * 8u) {
    return;
  }
  const uint assign = tile_assign[out_row];
  const uint h4 = p.h / 4u;
  device half4 *dst_row = reinterpret_cast<device half4 *>(x_f16 + ulong(out_row) * p.h);

  if (assign == 0xFFFFFFFFu) {
    for (uint c = tid; c < h4; c += 128u) {
      dst_row[c] = half4(0.0h);
    }
    if (tid == 0u) {
      row_scale[out_row] = 1.0f;
    }
    return;
  }

  const uint token = assign / p.top_k;
  device const bfloat4 *src_row =
      reinterpret_cast<device const bfloat4 *>(norm + ulong(token) * p.h);

  float local_max = 0.0f;
  for (uint c = tid; c < h4; c += 128u) {
    const float4 v = fabs(float4(src_row[c]));
    local_max = max(local_max, max(max(v.x, v.y), max(v.z, v.w)));
  }
  local_max = simd_max(local_max);

  threadgroup float smax[4];
  threadgroup float inv_scale_tg;
  if (tid == 0u) {
    inv_scale_tg = 1.0f;
  }
  if (lane == 0u) {
    smax[sg] = local_max;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    const float gmax = max(max(smax[0], smax[1]), max(smax[2], smax[3]));
    float rs = 1.0f;
    float inv_rs = 1.0f;
    nax_compute_row_scale_f16(gmax, rs, inv_rs);
    row_scale[out_row] = rs;
    inv_scale_tg = inv_rs;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv = inv_scale_tg;
  for (uint c = tid; c < h4; c += 128u) {
    dst_row[c] = half4(float4(src_row[c]) * inv);
  }
}

// Step 3 (MXFP4): Native M5 NAX Fused Gate + Up + SwiGLU across expert tiles (zero weight repack!)
template <uint NSG>
inline void moe_mxfp4_nax_swiglu_n16_sk4_impl(
    device const half *x_f16,
    device const float *row_scale,
    device const uint *tile_expert,
    device const uint *tile_valid_rows,
    device const uint *total_tiles,
    device const uchar *g_codes,
    device const uchar *g_scales,
    device const uchar *u_codes,
    device const uchar *u_scales,
    device half *mid_f16,
    constant MoeNaxGemmParams &p,
    threadgroup float *parts,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint BM = 8u;
  constexpr uint BN = 16u;
  constexpr uint BK = 128u;
  constexpr uint SK = 4u;
  constexpr uint kCap = (16u * BN) / 32u;

  const uint m_tile = tg.y;
  const uint tg_n0 = tg.x * (BN * NSG);
  if (m_tile >= total_tiles[0] || tg_n0 >= p.n) {
    return;
  }
  const uint sg_n = (NSG > 1u) ? (sg / SK) : 0u;
  const uint sg_k = (NSG > 1u) ? (sg % SK) : sg;
  const uint n0 = (tg.x * NSG + sg_n) * BN;
  const bool col_active = (sg_n < NSG) && (n0 < p.n);

  const uint expert = tile_expert[m_tile];
  const uint valid_rows = tile_valid_rows[m_tile];
  const uint rb = m_tile * BM;

  const uint blocks = p.k / BK;
  const uint b0 = (sg_k * blocks) / SK;
  const uint b1 = ((sg_k + 1u) * blocks) / SK;

  constexpr auto desc = matmul2d_descriptor(
      BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;

  tensor<device half, dextents<int32_t, 2>, tensor_inline> a_full(
      (device half *)(x_f16 + ulong(rb) * p.k), dextents<int32_t, 2>(p.k, BM));

  const ulong exp_c_off = ulong(expert) * p.n * (p.padded_k / 2u);
  const ulong exp_s_off = ulong(expert) * p.n * (p.padded_k / 32u);
  MoeMxfp4WeightTensor bg_full(
      (device uchar *)(g_codes + exp_c_off),
      dextents<int32_t, 2>(p.padded_k, p.n),
      MoeMxfp4ScaleTag((device uchar *)(g_scales + exp_s_off)));
  MoeMxfp4WeightTensor bu_full(
      (device uchar *)(u_codes + exp_c_off),
      dextents<int32_t, 2>(p.padded_k, p.n),
      MoeMxfp4ScaleTag((device uchar *)(u_scales + exp_s_off)));

  auto a_init = a_full.slice(0, 0);
  auto bg_init = bg_full.slice(0, 0);
  auto pg = op.template get_destination_cooperative_tensor<decltype(a_init), decltype(bg_init), float>();
  auto pu = op.template get_destination_cooperative_tensor<decltype(a_init), decltype(bg_init), float>();
  const uint elems = pg.get_capacity();
  for (uint i = 0; i < elems; ++i) {
    pg[i] = 0.0f;
    pu[i] = 0.0f;
  }

  if (col_active) {
    for (uint blk = b0; blk < b1; ++blk) {
      const uint k_off = blk * BK;
      auto a = a_full.slice(k_off, 0);
      auto bg = bg_full.slice(k_off, n0);
      auto bu = bu_full.slice(k_off, n0);
      op.run(a, bg, pg);
      op.run(a, bu, pu);
    }
  }

  constexpr uint kPartStride = (SK - 1u) * 2u * kCap * 32u;
  threadgroup float *my_parts = parts + ((NSG > 1u && sg_n < NSG) ? (sg_n * kPartStride) : 0u);
  if (sg_k > 0u && col_active) {
    for (uint i = 0; i < elems; ++i) {
      my_parts[((sg_k - 1u) * (2u * kCap) + i) * 32u + lane] = pg[i];
      my_parts[((sg_k - 1u) * (2u * kCap) + kCap + i) * 32u + lane] = pu[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg_k == 0u && col_active) {
    for (uint s = 1u; s < SK; ++s) {
      for (uint i = 0; i < elems; ++i) {
        pg[i] += my_parts[((s - 1u) * (2u * kCap) + i) * 32u + lane];
        pu[i] += my_parts[((s - 1u) * (2u * kCap) + kCap + i) * 32u + lane];
      }
    }
    for (uint i = 0; i < elems; ++i) {
      if (pg.is_valid_element(i)) {
        const auto idx = pg.get_multidimensional_index(i);
        const uint col = n0 + uint(idx[0]);
        const uint rm = uint(idx[1]);
        if (col < p.n) {
          if (rm < valid_rows) {
            const float rs = row_scale[rb + rm];
            const float gv = float(bfloat(pg[i] * rs));
            const float uv = float(bfloat(pu[i] * rs));
            const float ov = float(bfloat(nax_silu_f32(gv) * uv));
            mid_f16[ulong(rb + rm) * p.n + col] = half(clamp(ov, -65504.0f, 65504.0f));
          } else {
            mid_f16[ulong(rb + rm) * p.n + col] = half(0.0h);
          }
        }
      }
    }
  }
}

kernel void omlx_m5_moe_mxfp4_nax_swiglu_n16_sk4(
    device const half *x_f16 [[buffer(0)]],
    device const float *row_scale [[buffer(1)]],
    device const uint *tile_expert [[buffer(2)]],
    device const uint *tile_valid_rows [[buffer(3)]],
    device const uint *total_tiles [[buffer(4)]],
    device const uchar *g_codes [[buffer(5)]],
    device const uchar *g_scales [[buffer(6)]],
    device const uchar *u_codes [[buffer(7)]],
    device const uchar *u_scales [[buffer(8)]],
    device half *mid_f16 [[buffer(9)]],
    constant MoeNaxGemmParams &p [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float parts[3u * 16u * 32u];
  moe_mxfp4_nax_swiglu_n16_sk4_impl<1u>(
      x_f16, row_scale, tile_expert, tile_valid_rows, total_tiles, g_codes,
      g_scales, u_codes, u_scales, mid_f16, p, parts, lane, sg, tg);
}

kernel void omlx_m5_moe_mxfp4_nax_swiglu_n16_sk4_nsg2(
    device const half *x_f16 [[buffer(0)]],
    device const float *row_scale [[buffer(1)]],
    device const uint *tile_expert [[buffer(2)]],
    device const uint *tile_valid_rows [[buffer(3)]],
    device const uint *total_tiles [[buffer(4)]],
    device const uchar *g_codes [[buffer(5)]],
    device const uchar *g_scales [[buffer(6)]],
    device const uchar *u_codes [[buffer(7)]],
    device const uchar *u_scales [[buffer(8)]],
    device half *mid_f16 [[buffer(9)]],
    constant MoeNaxGemmParams &p [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float parts[2u * 3u * 16u * 32u];
  moe_mxfp4_nax_swiglu_n16_sk4_impl<2u>(
      x_f16, row_scale, tile_expert, tile_valid_rows, total_tiles, g_codes,
      g_scales, u_codes, u_scales, mid_f16, p, parts, lane, sg, tg);
}

// Step 4 (MXFP4): Native M5 NAX Down Projection + Scatter weighted result to expert_output[assignment, col]
template <uint NSG>
inline void moe_mxfp4_nax_down_scatter_n16_sk2_impl(
    device const half *mid_f16,
    device const uint *tile_expert,
    device const uint *tile_valid_rows,
    device const uint *tile_assign,
    device const uint *total_tiles,
    device const bfloat *route_scores,
    device const uchar *d_codes,
    device const uchar *d_scales,
    device bfloat *expert_output,
    constant MoeNaxGemmParams &p,
    threadgroup float *parts,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint BM = 8u;
  constexpr uint BN = 16u;
  constexpr uint BK = 128u;
  constexpr uint SK = 2u;
  constexpr uint kCap = (16u * BN) / 32u;

  const uint m_tile = tg.y;
  const uint tg_n0 = tg.x * (BN * NSG);
  if (m_tile >= total_tiles[0] || tg_n0 >= p.n) {
    return;
  }
  const uint sg_n = (NSG > 1u) ? (sg / SK) : 0u;
  const uint sg_k = (NSG > 1u) ? (sg % SK) : sg;
  const uint n0 = (tg.x * NSG + sg_n) * BN;
  const bool col_active = (sg_n < NSG) && (n0 < p.n);

  const uint expert = tile_expert[m_tile];
  const uint valid_rows = tile_valid_rows[m_tile];
  const uint rb = m_tile * BM;

  const uint blocks = p.k / BK;
  const uint b0 = (sg_k * blocks) / SK;
  const uint b1 = ((sg_k + 1u) * blocks) / SK;

  constexpr auto desc = matmul2d_descriptor(
      BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;

  tensor<device half, dextents<int32_t, 2>, tensor_inline> a_full(
      (device half *)(mid_f16 + ulong(rb) * p.k), dextents<int32_t, 2>(p.k, BM));

  const ulong exp_c_off = ulong(expert) * p.n * (p.padded_k / 2u);
  const ulong exp_s_off = ulong(expert) * p.n * (p.padded_k / 32u);
  MoeMxfp4WeightTensor bd_full(
      (device uchar *)(d_codes + exp_c_off),
      dextents<int32_t, 2>(p.padded_k, p.n),
      MoeMxfp4ScaleTag((device uchar *)(d_scales + exp_s_off)));

  auto a_init = a_full.slice(0, 0);
  auto bd_init = bd_full.slice(0, 0);
  auto pd = op.template get_destination_cooperative_tensor<decltype(a_init), decltype(bd_init), float>();
  const uint elems = pd.get_capacity();
  for (uint i = 0; i < elems; ++i) {
    pd[i] = 0.0f;
  }

  if (col_active) {
    for (uint blk = b0; blk < b1; ++blk) {
      const uint k_off = blk * BK;
      auto a = a_full.slice(k_off, 0);
      auto bd = bd_full.slice(k_off, n0);
      op.run(a, bd, pd);
    }
  }

  constexpr uint kPartStride = (SK - 1u) * kCap * 32u;
  threadgroup float *my_parts = parts + ((NSG > 1u && sg_n < NSG) ? (sg_n * kPartStride) : 0u);
  if (sg_k > 0u && col_active) {
    for (uint i = 0; i < elems; ++i) {
      my_parts[((sg_k - 1u) * kCap + i) * 32u + lane] = pd[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg_k == 0u && col_active) {
    for (uint s = 1u; s < SK; ++s) {
      for (uint i = 0; i < elems; ++i) {
        pd[i] += my_parts[((s - 1u) * kCap + i) * 32u + lane];
      }
    }
    const bool qwen4_round = (p.top_k & 0x80000000u) != 0u;
    for (uint i = 0; i < elems; ++i) {
      if (pd.is_valid_element(i)) {
        const auto idx = pd.get_multidimensional_index(i);
        const uint col = n0 + uint(idx[0]);
        const uint rm = uint(idx[1]);
        if (rm < valid_rows && col < p.n) {
          const uint assign = tile_assign[rb + rm];
          const float score = float(route_scores[assign]);
          expert_output[ulong(assign) * p.n + col] =
              moe_nax_scale_down_elem(pd[i], score, qwen4_round);
        }
      }
    }
  }
}

kernel void omlx_m5_moe_mxfp4_nax_down_scatter_n16_sk2(
    device const half *mid_f16 [[buffer(0)]],
    device const uint *tile_expert [[buffer(1)]],
    device const uint *tile_valid_rows [[buffer(2)]],
    device const uint *tile_assign [[buffer(3)]],
    device const uint *total_tiles [[buffer(4)]],
    device const bfloat *route_scores [[buffer(5)]],
    device const uchar *d_codes [[buffer(6)]],
    device const uchar *d_scales [[buffer(7)]],
    device bfloat *expert_output [[buffer(8)]],
    constant MoeNaxGemmParams &p [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float parts[1u * 8u * 32u];
  moe_mxfp4_nax_down_scatter_n16_sk2_impl<1u>(
      mid_f16, tile_expert, tile_valid_rows, tile_assign, total_tiles,
      route_scores, d_codes, d_scales, expert_output, p, parts, lane, sg, tg);
}

kernel void omlx_m5_moe_mxfp4_nax_down_scatter_n16_sk2_nsg2(
    device const half *mid_f16 [[buffer(0)]],
    device const uint *tile_expert [[buffer(1)]],
    device const uint *tile_valid_rows [[buffer(2)]],
    device const uint *tile_assign [[buffer(3)]],
    device const uint *total_tiles [[buffer(4)]],
    device const bfloat *route_scores [[buffer(5)]],
    device const uchar *d_codes [[buffer(6)]],
    device const uchar *d_scales [[buffer(7)]],
    device bfloat *expert_output [[buffer(8)]],
    constant MoeNaxGemmParams &p [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float parts[2u * 1u * 8u * 32u];
  moe_mxfp4_nax_down_scatter_n16_sk2_impl<2u>(
      mid_f16, tile_expert, tile_valid_rows, tile_assign, total_tiles,
      route_scores, d_codes, d_scales, expert_output, p, parts, lane, sg, tg);
}

// ============================================================================
// Wide Zero-Gather MoE NAX Helpers: Register-Fragment 16x32x16 relaxed_precision
// MMA + Bank-Conflict-Padded (BKP = 72) Cooperative As & Ws Threadgroup Staging
// ============================================================================

inline void moe_nax_mma_16x32x16(
    thread vec<float, 8> &Cn0,
    thread vec<float, 8> &Cn1,
    thread const vec<bfloat, 8> &A,
    thread const vec<bfloat, 8> &Bn0,
    thread const vec<bfloat, 8> &Bn1) {
  constexpr auto desc = matmul2d_descriptor(
      16, 32, 16, false, true, true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> gemm_op;
  auto ct_a =
      gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_b =
      gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_c = gemm_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ct_a)>,
      metal::remove_addrspace_t<decltype(ct_b)>,
      float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0u; i < 8u; ++i) {
    ct_a[i] = A[i];
  }
  #pragma clang loop unroll(full)
  for (ushort i = 0u; i < 8u; ++i) {
    ct_b[i] = Bn0[i];
    ct_b[8u + i] = Bn1[i];
  }
  #pragma clang loop unroll(full)
  for (ushort i = 0u; i < 8u; ++i) {
    ct_c[i] = Cn0[i];
    ct_c[8u + i] = Cn1[i];
  }
  gemm_op.run(ct_a, ct_b, ct_c);
  #pragma clang loop unroll(full)
  for (ushort i = 0u; i < 8u; ++i) {
    Cn0[i] = ct_c[i];
    Cn1[i] = ct_c[8u + i];
  }
}

inline bool moe_has_apple10_nax_layout() {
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

template <uint BKP>
inline vec<bfloat, 8> moe_nax_load_frag_tg(
    const threadgroup bfloat *base,
    uint fm,
    uint fn) {
  const bfloat4 v0 =
      *reinterpret_cast<const threadgroup bfloat4 *>(base + fm * BKP + fn);
  const bfloat4 v1 =
      *reinterpret_cast<const threadgroup bfloat4 *>(base + (fm + 8u) * BKP + fn);
  return vec<bfloat, 8>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
}

inline void moe_nax_fetch_mxfp4_32(
    device const uchar *codes,
    device const uchar *scales,
    ulong expert_row,
    uint padded_k,
    uint k_col,
    bool row_live,
    thread uint4 &raw_out,
    thread float &sc_out) {
  if (row_live) {
    raw_out = *reinterpret_cast<device const uint4 *>(
        codes + expert_row * ulong(padded_k / 2u) + (k_col / 2u));
    sc_out = e8m0_to_float(scales[expert_row * ulong(padded_k / 32u) + (k_col / 32u)]);
  } else {
    raw_out = uint4(0u);
    sc_out = 0.0f;
  }
}

inline void moe_nax_unpack_mxfp4_32(
    uint4 raw,
    float sc,
    threadgroup vec<bfloat, 8> *w_dst8) {
  #pragma clang loop unroll(full)
  for (uint w = 0u; w < 4u; ++w) {
    const uint wd = raw[w];
    vec<bfloat, 8> out;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
      out[j] = bfloat(sc * fp4_nibble_to_float((wd >> (j * 4u)) & 15u));
    }
    w_dst8[w] = out;
  }
}

template <uint WBM>
inline void moe_mxfp4_nax_swiglu_wide_sk1_impl(
    device const bfloat *norm,
    device const uint *tile_assign,
    device const uint *tile_expert,
    device const uint *tile_valid_rows,
    device const uint *total_tiles,
    device const uchar *g_codes,
    device const uchar *g_scales,
    device const uchar *u_codes,
    device const uchar *u_scales,
    device bfloat *mid_bf16,
    constant MoeNaxGemmParams &p,
    threadgroup bfloat *Ws,
    threadgroup uint *tg_tok,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  static_assert(WBM == 32u || WBM == 64u, "WBM must be 32 or 64");
  constexpr uint kBK = 64u;
  constexpr uint kBKP = 72u;
  constexpr uint kOutColsPerTg = 32u;
  constexpr uint kSM = WBM / 2u;
  constexpr uint kTM = kSM / 16u;

  const uint n_cols = (p.n + kOutColsPerTg - 1u) / kOutColsPerTg;
  const bool use_gx32 = (p.max_tiles >> 31u) != 0u;
  const uint m_tile = use_gx32 ? ((tg.y / n_cols) * 32u + tg.x) : tg.y;
  const uint col_tile = use_gx32 ? (tg.y % n_cols) : tg.x;
  const uint tg_n0 = col_tile * kOutColsPerTg;
  if (m_tile >= total_tiles[1] || col_tile >= n_cols || tg_n0 >= p.n) {
    return;
  }
  const uint valid_rows = tile_valid_rows[m_tile];
  if (valid_rows == 0u) {
    return;
  }
  const uint packed = tile_expert[m_tile];
  const uint expert = packed & 0xFFFFu;
  const uint rb = (packed >> 16u) * 8u;

  if (tid < WBM) {
    uint tok = 0xFFFFFFFFu;
    if (tid < valid_rows) {
      const uint assign = tile_assign[rb + tid];
      if (assign != 0xFFFFFFFFu) {
        tok = moe_source_token(assign, p);
      }
    }
    tg_tok[tid] = tok;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint sg_m = sg >> 1u;
  const uint sg_n = sg & 1u;
  const bool compact32 = (WBM == 64u) && (valid_rows <= 32u);
  const uint m_off = sg_m * (compact32 ? 16u : kSM);
  const bool sg_active = (m_off < valid_rows);

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
  const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;

  ulong a_off[kTM][2];
  bool a_ok[kTM][2];
  #pragma clang loop unroll(full)
  for (uint mm = 0u; mm < kTM; ++mm) {
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 2u; ++h) {
      const uint rm = m_off + mm * 16u + fm + h * 8u;
      const uint tok = ((mm == 0u || !compact32) && rm < valid_rows) ? tg_tok[rm] : 0xFFFFFFFFu;
      a_ok[mm][h] = (tok != 0xFFFFFFFFu);
      a_off[mm][h] = a_ok[mm][h] ? (ulong(tok) * p.k + fn) : 0ul;
    }
  }

  vec<float, 8> D[kTM][2];
  #pragma clang loop unroll(full)
  for (uint mm = 0u; mm < kTM; ++mm) {
    D[mm][0] = vec<float, 8>(0.0f);
    D[mm][1] = vec<float, 8>(0.0f);
  }

  const uint w_tile_row = tid >> 1u;
  const uint w_col_sub = (tid & 1u) * 32u;
  const bool is_up = ((w_tile_row >> 4u) & 1u) != 0u;
  const uint out_col = tg_n0 + ((w_tile_row >> 5u) * 16u) + (w_tile_row & 15u);
  const bool w_row_live = (out_col < p.n);
  const ulong expert_row = ulong(expert) * p.n + out_col;
  device const uchar *sel_codes = is_up ? u_codes : g_codes;
  device const uchar *sel_scales = is_up ? u_scales : g_scales;
  threadgroup vec<bfloat, 8> *w_dst8 =
      reinterpret_cast<threadgroup vec<bfloat, 8> *>(Ws + w_tile_row * kBKP + w_col_sub);

  if (!moe_has_apple10_nax_layout()) {
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> gemm_op;
    auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c0 = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    auto ct_c1 = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < 16u; ++i) {
      ct_c0[i] = 0.0f;
      ct_c1[i] = 0.0f;
    }
    for (uint k0 = 0u; k0 < p.k; k0 += kBK) {
      uint4 raw;
      float sc;
      moe_nax_fetch_mxfp4_32(
          sel_codes, sel_scales, expert_row, p.padded_k, k0 + w_col_sub, w_row_live, raw, sc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      moe_nax_unpack_mxfp4_32(raw, sc, w_dst8);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg_active) {
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < kBK; kk += 16u) {
          const threadgroup bfloat *ws_sub = Ws + (sg_n * 32u) * kBKP + kk;
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 16u; ++i) {
            const auto ib = ct_b.get_multidimensional_index(i);
            ct_b[i] = ws_sub[uint(ib[1]) * kBKP + uint(ib[0])];
          }
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 8u; ++i) {
            const auto ia = ct_a.get_multidimensional_index(i);
            const uint rm = m_off + uint(ia[1]);
            const uint tok = (rm < valid_rows) ? tg_tok[rm] : 0xFFFFFFFFu;
            ct_a[i] = (tok != 0xFFFFFFFFu)
                ? norm[ulong(tok) * p.k + k0 + kk + uint(ia[0])]
                : bfloat(0.0f);
          }
          gemm_op.run(ct_a, ct_b, ct_c0);
          if (kTM > 1u && !compact32 && m_off + 16u < valid_rows) {
            #pragma clang loop unroll(full)
            for (ushort i = 0u; i < 8u; ++i) {
              const auto ia = ct_a.get_multidimensional_index(i);
              const uint rm = m_off + 16u + uint(ia[1]);
              const uint tok = (rm < valid_rows) ? tg_tok[rm] : 0xFFFFFFFFu;
              ct_a[i] = (tok != 0xFFFFFFFFu)
                  ? norm[ulong(tok) * p.k + k0 + kk + uint(ia[0])]
                  : bfloat(0.0f);
            }
            gemm_op.run(ct_a, ct_b, ct_c1);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_active) {
      threadgroup bfloat *sg_buf = Ws + sg * 512u;
      const uint col_base = tg_n0 + sg_n * 16u;
      const uint rb_8ceil = (valid_rows + 7u) & ~7u;
      const uint r_out_base = (lane >> 2u) * 2u;
      const uint c_out4 = (lane & 3u) * 4u;
      const uint col = col_base + c_out4;
      #pragma clang loop unroll(full)
      for (uint mm = 0u; mm < kTM; ++mm) {
        if ((mm == 0u || !compact32) && (m_off + mm * 16u < valid_rows)) {
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 16u; ++i) {
            if (ct_c0.is_valid_element(i)) {
              const auto idx = ct_c0.get_multidimensional_index(i);
              sg_buf[uint(idx[1]) * 32u + uint(idx[0])] =
                  bfloat((mm == 0u) ? ct_c0[i] : ct_c1[i]);
            }
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
          if (col < p.n) {
            #pragma clang loop unroll(full)
            for (uint dr = 0u; dr < 2u; ++dr) {
              const uint r = r_out_base + dr;
              const uint rm = m_off + mm * 16u + r;
              if (rm < valid_rows) {
                const bfloat4 g4 = *reinterpret_cast<const threadgroup bfloat4 *>(sg_buf + r * 32u + c_out4);
                const bfloat4 u4 = *reinterpret_cast<const threadgroup bfloat4 *>(sg_buf + r * 32u + 16u + c_out4);
                bfloat4 out_b;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                  out_b[j] = bfloat(nax_silu_f32(float(g4[j])) * float(u4[j]));
                }
                *reinterpret_cast<device bfloat4 *>(mid_bf16 + ulong(rb + rm) * p.n + col) = out_b;
              } else if (rm < rb_8ceil) {
                *reinterpret_cast<device bfloat4 *>(mid_bf16 + ulong(rb + rm) * p.n + col) = bfloat4(bfloat(0.0f));
              }
            }
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
    return;
  }

  const threadgroup bfloat *ws_sg = Ws + (sg_n * 32u + fm) * kBKP + fn;

  for (uint k0 = 0u; k0 < p.k; k0 += kBK) {
    uint4 raw;
    float sc;
    moe_nax_fetch_mxfp4_32(
        sel_codes, sel_scales, expert_row, p.padded_k, k0 + w_col_sub, w_row_live, raw, sc);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    moe_nax_unpack_mxfp4_32(raw, sc, w_dst8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
      #pragma clang loop unroll(disable)
      for (uint kk = 0u; kk < kBK; kk += 32u) {
        vec<bfloat, 8> b00, b01, b10, b11;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
          const bfloat4 vb0 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 0u);
          const bfloat4 vb1 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 16u);
          const bfloat4 vb2 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 0u);
          const bfloat4 vb3 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 16u);
          #pragma clang loop unroll(full)
          for (uint c = 0u; c < 4u; ++c) {
            b00[r * 4u + c] = vb0[c]; b01[r * 4u + c] = vb1[c];
            b10[r * 4u + c] = vb2[c]; b11[r * 4u + c] = vb3[c];
          }
        }
        #pragma clang loop unroll(full)
        for (uint mm = 0u; mm < kTM; ++mm) {
          if ((mm == 0u || !compact32) && (m_off + mm * 16u < valid_rows)) {
            vec<bfloat, 8> a0, a1;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
              const bfloat4 va0 = a_ok[mm][r]
                  ? *reinterpret_cast<device const bfloat4 *>(norm + a_off[mm][r] + k0 + kk + 0u)
                  : bfloat4(bfloat(0.0f));
              const bfloat4 va1 = a_ok[mm][r]
                  ? *reinterpret_cast<device const bfloat4 *>(norm + a_off[mm][r] + k0 + kk + 16u)
                  : bfloat4(bfloat(0.0f));
              #pragma clang loop unroll(full)
              for (uint c = 0u; c < 4u; ++c) {
                a0[r * 4u + c] = va0[c];
                a1[r * 4u + c] = va1[c];
              }
            }
            moe_nax_mma_16x32x16(D[mm][0], D[mm][1], a0, b00, b10);
            moe_nax_mma_16x32x16(D[mm][0], D[mm][1], a1, b01, b11);
          }
        }
      }
    }
  }

  if (sg_active) {
    const uint col_base = tg_n0 + sg_n * 16u;
    const uint rb_8ceil = (valid_rows + 7u) & ~7u;
    if (col_base + fn < p.n) {
      #pragma clang loop unroll(full)
      for (uint mm = 0u; mm < kTM; ++mm) {
        if ((mm == 0u || !compact32) && (m_off + mm * 16u < valid_rows)) {
          #pragma clang loop unroll(full)
          for (uint h = 0u; h < 2u; ++h) {
            const uint rm = m_off + mm * 16u + fm + h * 8u;
            if (rm < valid_rows) {
              bfloat4 out_v;
              #pragma clang loop unroll(full)
              for (uint j = 0u; j < 4u; ++j) {
                const uint e = h * 4u + j;
                const float gv = float(bfloat(D[mm][0][e]));
                const float uv = float(bfloat(D[mm][1][e]));
                out_v[j] = bfloat(nax_silu_f32(gv) * uv);
              }
              *reinterpret_cast<device bfloat4 *>(
                  mid_bf16 + ulong(rb + rm) * p.n + col_base + fn) = out_v;
            } else if (rm < rb_8ceil) {
              *reinterpret_cast<device bfloat4 *>(
                  mid_bf16 + ulong(rb + rm) * p.n + col_base + fn) = bfloat4(bfloat(0.0f));
            }
          }
        }
      }
    }
  }
}

template <uint WBM>
inline void moe_mxfp4_nax_down_scatter_wide_sk1_impl(
    device const bfloat *mid_bf16,
    device const uint *tile_expert,
    device const uint *tile_valid_rows,
    device const uint *tile_assign,
    device const uint *total_tiles,
    device const bfloat *route_scores,
    device const uchar *d_codes,
    device const uchar *d_scales,
    device bfloat *expert_output,
    constant MoeNaxGemmParams &p,
    threadgroup bfloat *Ws,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  static_assert(WBM == 32u || WBM == 64u, "WBM must be 32 or 64");
  constexpr uint kBK = 64u;
  constexpr uint kBKP = 72u;
  constexpr uint kOutColsPerTg = 64u;
  constexpr uint kSM = WBM / 2u;
  constexpr uint kTM = kSM / 16u;

  const uint n_cols = (p.n + kOutColsPerTg - 1u) / kOutColsPerTg;
  const bool use_gx32 = (p.max_tiles >> 31u) != 0u;
  const uint m_tile = use_gx32 ? ((tg.y / n_cols) * 32u + tg.x) : tg.y;
  const uint col_tile = use_gx32 ? (tg.y % n_cols) : tg.x;
  const uint tg_n0 = col_tile * kOutColsPerTg;
  if (m_tile >= total_tiles[1] || col_tile >= n_cols || tg_n0 >= p.n) {
    return;
  }
  const uint valid_rows = tile_valid_rows[m_tile];
  if (valid_rows == 0u) {
    return;
  }
  const uint packed = tile_expert[m_tile];
  const uint expert = packed & 0xFFFFu;
  const uint rb = (packed >> 16u) * 8u;

  const uint sg_m = sg >> 1u;
  const uint sg_n = sg & 1u;
  const bool compact32 = (WBM == 64u) && (valid_rows <= 32u);
  const uint m_off = sg_m * (compact32 ? 16u : kSM);
  const bool sg_active = (m_off < valid_rows);

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
  const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;

  ulong a_off[kTM][2];
  bool a_ok[kTM][2];
  #pragma clang loop unroll(full)
  for (uint mm = 0u; mm < kTM; ++mm) {
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 2u; ++h) {
      const uint rm = m_off + mm * 16u + fm + h * 8u;
      a_ok[mm][h] = (mm == 0u || !compact32) && (rm < valid_rows);
      a_off[mm][h] = a_ok[mm][h] ? (ulong(rb + rm) * p.k + fn) : 0ul;
    }
  }

  vec<float, 8> D[kTM][2];
  #pragma clang loop unroll(full)
  for (uint mm = 0u; mm < kTM; ++mm) {
    D[mm][0] = vec<float, 8>(0.0f);
    D[mm][1] = vec<float, 8>(0.0f);
  }

  const uint w_tile_row = tid >> 1u;
  const uint w_col_sub = (tid & 1u) * 32u;
  const uint out_col = tg_n0 + w_tile_row;
  const bool w_row_live = (out_col < p.n);
  const ulong expert_row = ulong(expert) * p.n + out_col;
  threadgroup vec<bfloat, 8> *w_dst8 =
      reinterpret_cast<threadgroup vec<bfloat, 8> *>(Ws + w_tile_row * kBKP + w_col_sub);

  if (!moe_has_apple10_nax_layout()) {
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> gemm_op;
    auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c0 = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    auto ct_c1 = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < 16u; ++i) {
      ct_c0[i] = 0.0f;
      ct_c1[i] = 0.0f;
    }
    for (uint k0 = 0u; k0 < p.k; k0 += kBK) {
      uint4 raw;
      float sc;
      moe_nax_fetch_mxfp4_32(
          d_codes, d_scales, expert_row, p.padded_k, k0 + w_col_sub, w_row_live, raw, sc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      moe_nax_unpack_mxfp4_32(raw, sc, w_dst8);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg_active) {
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < kBK; kk += 16u) {
          const threadgroup bfloat *ws_sub = Ws + (sg_n * 32u) * kBKP + kk;
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 16u; ++i) {
            const auto ib = ct_b.get_multidimensional_index(i);
            ct_b[i] = ws_sub[uint(ib[1]) * kBKP + uint(ib[0])];
          }
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 8u; ++i) {
            const auto ia = ct_a.get_multidimensional_index(i);
            const uint rm = m_off + uint(ia[1]);
            ct_a[i] = (rm < valid_rows)
                ? mid_bf16[ulong(rb + rm) * p.k + k0 + kk + uint(ia[0])]
                : bfloat(0.0f);
          }
          gemm_op.run(ct_a, ct_b, ct_c0);
          if (kTM > 1u && !compact32 && m_off + 16u < valid_rows) {
            #pragma clang loop unroll(full)
            for (ushort i = 0u; i < 8u; ++i) {
              const auto ia = ct_a.get_multidimensional_index(i);
              const uint rm = m_off + 16u + uint(ia[1]);
              ct_a[i] = (rm < valid_rows)
                  ? mid_bf16[ulong(rb + rm) * p.k + k0 + kk + uint(ia[0])]
                  : bfloat(0.0f);
            }
            gemm_op.run(ct_a, ct_b, ct_c1);
          }
        }
      }
    }
    if (sg_active) {
      const bool qwen4_round = (p.top_k & 0x80000000u) != 0u;
      #pragma clang loop unroll(full)
      for (uint mm = 0u; mm < kTM; ++mm) {
        if ((mm == 0u || !compact32) && (m_off + mm * 16u < valid_rows)) {
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 16u; ++i) {
            if (ct_c0.is_valid_element(i)) {
              const auto idx = ct_c0.get_multidimensional_index(i);
              const uint col = tg_n0 + sg_n * 32u + uint(idx[0]);
              const uint rm = m_off + mm * 16u + uint(idx[1]);
              if (rm < valid_rows && col < p.n) {
                const uint assign = tile_assign[rb + rm];
                const float score = float(route_scores[assign]);
                const float val = (mm == 0u) ? ct_c0[i] : ct_c1[i];
                expert_output[ulong(assign) * p.n + col] =
                    moe_nax_scale_down_elem(val, score, qwen4_round);
              }
            }
          }
        }
      }
    }
    return;
  }

  const threadgroup bfloat *ws_sg = Ws + (sg_n * 32u + fm) * kBKP + fn;

  for (uint k0 = 0u; k0 < p.k; k0 += kBK) {
    uint4 raw;
    float sc;
    moe_nax_fetch_mxfp4_32(
        d_codes, d_scales, expert_row, p.padded_k, k0 + w_col_sub, w_row_live, raw, sc);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    moe_nax_unpack_mxfp4_32(raw, sc, w_dst8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
      #pragma clang loop unroll(disable)
      for (uint kk = 0u; kk < kBK; kk += 32u) {
        vec<bfloat, 8> b00, b01, b10, b11;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
          const bfloat4 vb0 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 0u);
          const bfloat4 vb1 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 16u);
          const bfloat4 vb2 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 0u);
          const bfloat4 vb3 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 16u);
          #pragma clang loop unroll(full)
          for (uint c = 0u; c < 4u; ++c) {
            b00[r * 4u + c] = vb0[c]; b01[r * 4u + c] = vb1[c];
            b10[r * 4u + c] = vb2[c]; b11[r * 4u + c] = vb3[c];
          }
        }
        #pragma clang loop unroll(full)
        for (uint mm = 0u; mm < kTM; ++mm) {
          if ((mm == 0u || !compact32) && (m_off + mm * 16u < valid_rows)) {
            vec<bfloat, 8> a0, a1;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
              const bfloat4 va0 = a_ok[mm][r]
                  ? *reinterpret_cast<device const bfloat4 *>(mid_bf16 + a_off[mm][r] + k0 + kk + 0u)
                  : bfloat4(bfloat(0.0f));
              const bfloat4 va1 = a_ok[mm][r]
                  ? *reinterpret_cast<device const bfloat4 *>(mid_bf16 + a_off[mm][r] + k0 + kk + 16u)
                  : bfloat4(bfloat(0.0f));
              #pragma clang loop unroll(full)
              for (uint c = 0u; c < 4u; ++c) {
                a0[r * 4u + c] = va0[c];
                a1[r * 4u + c] = va1[c];
              }
            }
            moe_nax_mma_16x32x16(D[mm][0], D[mm][1], a0, b00, b10);
            moe_nax_mma_16x32x16(D[mm][0], D[mm][1], a1, b01, b11);
          }
        }
      }
    }
  }

  if (sg_active) {
    const bool qwen4_round = (p.top_k & 0x80000000u) != 0u;
    #pragma clang loop unroll(full)
    for (uint mm = 0u; mm < kTM; ++mm) {
      if ((mm == 0u || !compact32) && (m_off + mm * 16u < valid_rows)) {
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 2u; ++h) {
          const uint rm = m_off + mm * 16u + fm + h * 8u;
          if (rm < valid_rows) {
            const uint assign = tile_assign[rb + rm];
            const float score = float(route_scores[assign]);
            #pragma clang loop unroll(full)
            for (uint nn = 0u; nn < 2u; ++nn) {
              const uint col = tg_n0 + sg_n * 32u + nn * 16u + fn;
              if (col < p.n) {
                const uint e = h * 4u;
                const bfloat4 out_v = bfloat4(
                    moe_nax_scale_down_elem(D[mm][nn][e + 0u], score, qwen4_round),
                    moe_nax_scale_down_elem(D[mm][nn][e + 1u], score, qwen4_round),
                    moe_nax_scale_down_elem(D[mm][nn][e + 2u], score, qwen4_round),
                    moe_nax_scale_down_elem(D[mm][nn][e + 3u], score, qwen4_round));
                *reinterpret_cast<device bfloat4 *>(
                    expert_output + ulong(assign) * p.n + col) = out_v;
              }
            }
          }
        }
      }
    }
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_moe_mxfp4_nax_swiglu_bm32_bn64_sk1(
    device const bfloat *norm [[buffer(0)]],
    device const uint *tile_assign [[buffer(1)]],
    device const uint *tile_expert [[buffer(2)]],
    device const uint *tile_valid_rows [[buffer(3)]],
    device const uint *total_tiles [[buffer(4)]],
    device const uchar *g_codes [[buffer(5)]],
    device const uchar *g_scales [[buffer(6)]],
    device const uchar *u_codes [[buffer(7)]],
    device const uchar *u_scales [[buffer(8)]],
    device bfloat *mid_bf16 [[buffer(9)]],
    constant MoeNaxGemmParams &p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  alignas(16) threadgroup bfloat Ws[64u * 72u];
  threadgroup uint tg_tok[32u];
  moe_mxfp4_nax_swiglu_wide_sk1_impl<32u>(
      norm, tile_assign, tile_expert, tile_valid_rows, total_tiles,
      g_codes, g_scales, u_codes, u_scales, mid_bf16, p, Ws, tg_tok,
      tid, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_moe_mxfp4_nax_down_scatter_bm32_bn64_sk1(
    device const bfloat *mid_bf16 [[buffer(0)]],
    device const uint *tile_expert [[buffer(1)]],
    device const uint *tile_valid_rows [[buffer(2)]],
    device const uint *tile_assign [[buffer(3)]],
    device const uint *total_tiles [[buffer(4)]],
    device const bfloat *route_scores [[buffer(5)]],
    device const uchar *d_codes [[buffer(6)]],
    device const uchar *d_scales [[buffer(7)]],
    device bfloat *expert_output [[buffer(8)]],
    constant MoeNaxGemmParams &p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  alignas(16) threadgroup bfloat Ws[64u * 72u];
  moe_mxfp4_nax_down_scatter_wide_sk1_impl<32u>(
      mid_bf16, tile_expert, tile_valid_rows, tile_assign, total_tiles,
      route_scores, d_codes, d_scales, expert_output, p, Ws,
      tid, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_moe_mxfp4_nax_swiglu_bm64_bn64_sk1(
    device const bfloat *norm [[buffer(0)]],
    device const uint *tile_assign [[buffer(1)]],
    device const uint *tile_expert [[buffer(2)]],
    device const uint *tile_valid_rows [[buffer(3)]],
    device const uint *total_tiles [[buffer(4)]],
    device const uchar *g_codes [[buffer(5)]],
    device const uchar *g_scales [[buffer(6)]],
    device const uchar *u_codes [[buffer(7)]],
    device const uchar *u_scales [[buffer(8)]],
    device bfloat *mid_bf16 [[buffer(9)]],
    constant MoeNaxGemmParams &p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  alignas(16) threadgroup bfloat Ws[64u * 72u];
  threadgroup uint tg_tok[64u];
  moe_mxfp4_nax_swiglu_wide_sk1_impl<64u>(
      norm, tile_assign, tile_expert, tile_valid_rows, total_tiles,
      g_codes, g_scales, u_codes, u_scales, mid_bf16, p, Ws, tg_tok,
      tid, lane, sg, tg);
}

// WP3.1: Compact Ws-Staged 2-Pass (BM=64, BN_out=64, BK=64) Direct-L1-X MoE SwiGLU
// 4 SGs = 128 threads (WM=2, WN=2), SRAM = 9,216 B Ws + 256 B tg_tok = 9,472 B (9.25 KiB <= 10.0 KiB!), 0 spills!
struct MoeOut64TgStorage {
  alignas(16) bfloat Ws[64u * 72u];
  uint tg_tok[64u];
};
static_assert(sizeof(MoeOut64TgStorage) == 9472ul &&
                  sizeof(MoeOut64TgStorage) <= kApple10HighOccTgSramBytes,
              "MoeOut64TgStorage must stay <= 10.0 KiB");

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_moe_mxfp4_nax_swiglu_bm64_out64_sk1(
    device const bfloat *norm [[buffer(0)]],
    device const uint *tile_assign [[buffer(1)]],
    device const uint *tile_expert [[buffer(2)]],
    device const uint *tile_valid_rows [[buffer(3)]],
    device const uint *total_tiles [[buffer(4)]],
    device const uchar *g_codes [[buffer(5)]],
    device const uchar *g_scales [[buffer(6)]],
    device const uchar *u_codes [[buffer(7)]],
    device const uchar *u_scales [[buffer(8)]],
    device bfloat *mid_bf16 [[buffer(9)]],
    constant MoeNaxGemmParams &p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr uint kBK = 64u;
  constexpr uint kBKP = 72u;
  constexpr uint kOutColsPerTg = 32u;

  threadgroup MoeOut64TgStorage tg_mem;

  const uint n_cols = (p.n + kOutColsPerTg - 1u) / kOutColsPerTg;
  const bool use_gx32 = (p.max_tiles >> 31u) != 0u;
  const uint m_tile = use_gx32 ? ((tg.y / n_cols) * 32u + tg.x) : tg.y;
  const uint col_tile = use_gx32 ? (tg.y % n_cols) : tg.x;
  const uint tg_n0 = col_tile * kOutColsPerTg;
  if (m_tile >= total_tiles[1] || col_tile >= n_cols || tg_n0 >= p.n) {
    return;
  }
  const uint valid_rows = tile_valid_rows[m_tile];
  if (valid_rows == 0u) {
    return;
  }
  const uint packed = tile_expert[m_tile];
  const uint expert = packed & 0xFFFFu;
  const uint rb = (packed >> 16u) * 8u;

  if (tid < 64u) {
    uint tok = 0xFFFFFFFFu;
    if (tid < valid_rows) {
      const uint assign = tile_assign[rb + tid];
      if (assign != 0xFFFFFFFFu) {
        tok = moe_source_token(assign, p);
      }
    }
    tg_mem.tg_tok[tid] = tok;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint sg_m = sg >> 1u;
  const uint sg_n = sg & 1u;
  const bool compact32 = (valid_rows <= 32u);
  const uint m_off = sg_m * (compact32 ? 16u : 32u);
  const uint col_base = tg_n0 + sg_n * 16u;
  const bool sg_active = (m_off < valid_rows) && (col_base < p.n);

  const uint w_tile_row = tid >> 1u;
  const uint w_col_sub = (tid & 1u) * 32u;
  const bool is_up = ((w_tile_row >> 4u) & 1u) != 0u;
  const uint out_col = tg_n0 + ((w_tile_row >> 5u) * 16u) + (w_tile_row & 15u);
  const bool w_live = (out_col < p.n);
  device const uchar *w_codes = is_up ? u_codes : g_codes;
  device const uchar *w_scales = is_up ? u_scales : g_scales;
  threadgroup vec<bfloat, 8> *w_dst8 =
      reinterpret_cast<threadgroup vec<bfloat, 8> *>(tg_mem.Ws + w_tile_row * kBKP + w_col_sub);
  const ulong expert_row = ulong(expert) * p.n + out_col;
  const ulong c_stride = ulong(p.padded_k >> 1u);
  const ulong s_stride = ulong(p.padded_k >> 5u);
  const uint k_blocks = p.k / kBK;
  const uint rb_8ceil = (valid_rows + 7u) & ~7u;

  if (!moe_has_apple10_nax_layout()) {
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> gemm_op;
    auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c0 = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    auto ct_c1 = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < 16u; ++i) { ct_c0[i] = 0.0f; ct_c1[i] = 0.0f; }

    for (uint kb = 0u; kb < k_blocks; ++kb) {
      const uint k0 = kb * kBK;
      const uint sub32 = (k0 + w_col_sub) >> 5u;
      const uint4 raw = w_live
          ? *reinterpret_cast<device const uint4 *>(w_codes + expert_row * c_stride + ulong(sub32) * 16ul)
          : uint4(0u);
      const float sc = w_live ? e8m0_to_float(w_scales[expert_row * s_stride + ulong(sub32)]) : 0.0f;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      moe_nax_unpack_mxfp4_32(raw, sc, w_dst8);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg_active) {
        #pragma clang loop unroll(disable)
        for (uint kk = 0u; kk < kBK; kk += 16u) {
          const threadgroup bfloat *ws_sub = tg_mem.Ws + (sg_n * 32u) * kBKP + kk;
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 16u; ++i) {
            const auto ib = ct_b.get_multidimensional_index(i);
            ct_b[i] = ws_sub[uint(ib[1]) * kBKP + uint(ib[0])];
          }
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 8u; ++i) {
            const auto ia = ct_a.get_multidimensional_index(i);
            const uint tok = tg_mem.tg_tok[m_off + uint(ia[1])];
            ct_a[i] = (tok != 0xFFFFFFFFu) ? norm[ulong(tok) * p.k + k0 + kk + uint(ia[0])] : bfloat(0.0f);
          }
          gemm_op.run(ct_a, ct_b, ct_c0);
          if (!compact32 && m_off + 16u < valid_rows) {
            #pragma clang loop unroll(full)
            for (ushort i = 0u; i < 8u; ++i) {
              const auto ia = ct_a.get_multidimensional_index(i);
              const uint tok = tg_mem.tg_tok[m_off + 16u + uint(ia[1])];
              ct_a[i] = (tok != 0xFFFFFFFFu) ? norm[ulong(tok) * p.k + k0 + kk + uint(ia[0])] : bfloat(0.0f);
            }
            gemm_op.run(ct_a, ct_b, ct_c1);
          }
        }
      }
    }

    if (sg_active) {
      #pragma clang loop unroll(full)
      for (uint mm = 0u; mm < 2u; ++mm) {
        if ((mm == 0u || !compact32) && (m_off + mm * 16u < valid_rows)) {
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 16u; ++i) {
            const auto idx_g = ct_c0.get_multidimensional_index(i);
            const uint c_g = uint(idx_g[0]);
            const uint r_g = uint(idx_g[1]);
            if (c_g < 16u) {
              const uint col = col_base + c_g;
              const uint rm = m_off + mm * 16u + r_g;
              if (col < p.n && rm < valid_rows) {
                float gv = (mm == 0u) ? ct_c0[i] : ct_c1[i];
                float uv = 0.0f;
                #pragma clang loop unroll(full)
                for (ushort j = 0u; j < 16u; ++j) {
                  const auto idx_u = ct_c0.get_multidimensional_index(j);
                  if (uint(idx_u[0]) == c_g + 16u && uint(idx_u[1]) == r_g) {
                    uv = (mm == 0u) ? ct_c0[j] : ct_c1[j];
                  }
                }
                mid_bf16[ulong(rb + rm) * p.n + col] =
                    bfloat(nax_silu_f32(float(bfloat(gv))) * float(bfloat(uv)));
              } else if (col < p.n && rm < rb_8ceil) {
                mid_bf16[ulong(rb + rm) * p.n + col] = bfloat(0.0f);
              }
            }
          }
        }
      }
    }
    return;
  }

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
  const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
  const threadgroup bfloat *ws_sg = tg_mem.Ws + (sg_n * 32u + fm) * kBKP + fn;

  ulong a_off[2][2];
  bool a_ok[2][2];
  #pragma clang loop unroll(full)
  for (uint mm = 0u; mm < 2u; ++mm) {
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 2u; ++h) {
      const uint rm = m_off + mm * 16u + fm + h * 8u;
      const uint tok = (mm == 0u || !compact32) ? tg_mem.tg_tok[rm] : 0xFFFFFFFFu;
      a_ok[mm][h] = (tok != 0xFFFFFFFFu);
      a_off[mm][h] = a_ok[mm][h] ? (ulong(tok) * p.k + fn) : 0ul;
    }
  }

  vec<float, 8> D00 = vec<float, 8>(0.0f), D01 = vec<float, 8>(0.0f);
  vec<float, 8> D10 = vec<float, 8>(0.0f), D11 = vec<float, 8>(0.0f);

  uint4 raw = w_live
      ? *reinterpret_cast<device const uint4 *>(w_codes + expert_row * c_stride + ulong(w_col_sub >> 1u))
      : uint4(0u);
  float sc = w_live
      ? e8m0_to_float(w_scales[expert_row * s_stride + ulong(w_col_sub >> 5u)])
      : 0.0f;

  for (uint kb = 0u; kb < k_blocks; ++kb) {
    const uint k0 = kb * kBK;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    moe_nax_unpack_mxfp4_32(raw, sc, w_dst8);
    if (kb + 1u < k_blocks) {
      const uint nsub = ((kb + 1u) * kBK + w_col_sub) >> 5u;
      raw = w_live
          ? *reinterpret_cast<device const uint4 *>(w_codes + expert_row * c_stride + ulong(nsub) * 16ul)
          : uint4(0u);
      sc = w_live
          ? e8m0_to_float(w_scales[expert_row * s_stride + ulong(nsub)])
          : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
      #pragma clang loop unroll(disable)
      for (uint kk = 0u; kk < kBK; kk += 32u) {
        vec<bfloat, 8> b00, b01, b10, b11;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
          const bfloat4 vb0 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 0u);
          const bfloat4 vb1 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 16u);
          const bfloat4 vb2 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 0u);
          const bfloat4 vb3 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 16u);
          #pragma clang loop unroll(full)
          for (uint c = 0u; c < 4u; ++c) {
            b00[r * 4u + c] = vb0[c]; b01[r * 4u + c] = vb1[c];
            b10[r * 4u + c] = vb2[c]; b11[r * 4u + c] = vb3[c];
          }
        }
        {
          vec<bfloat, 8> a0, a1;
          #pragma clang loop unroll(full)
          for (uint r = 0u; r < 2u; ++r) {
            const bfloat4 va0 = a_ok[0][r]
                ? *reinterpret_cast<device const bfloat4 *>(norm + a_off[0][r] + k0 + kk + 0u)
                : bfloat4(bfloat(0.0f));
            const bfloat4 va1 = a_ok[0][r]
                ? *reinterpret_cast<device const bfloat4 *>(norm + a_off[0][r] + k0 + kk + 16u)
                : bfloat4(bfloat(0.0f));
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) { a0[r * 4u + c] = va0[c]; a1[r * 4u + c] = va1[c]; }
          }
          moe_nax_mma_16x32x16(D00, D01, a0, b00, b10);
          moe_nax_mma_16x32x16(D00, D01, a1, b01, b11);
        }
        if (!compact32 && (m_off + 16u < valid_rows)) {
          vec<bfloat, 8> a0, a1;
          #pragma clang loop unroll(full)
          for (uint r = 0u; r < 2u; ++r) {
            const bfloat4 va0 = a_ok[1][r]
                ? *reinterpret_cast<device const bfloat4 *>(norm + a_off[1][r] + k0 + kk + 0u)
                : bfloat4(bfloat(0.0f));
            const bfloat4 va1 = a_ok[1][r]
                ? *reinterpret_cast<device const bfloat4 *>(norm + a_off[1][r] + k0 + kk + 16u)
                : bfloat4(bfloat(0.0f));
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) { a0[r * 4u + c] = va0[c]; a1[r * 4u + c] = va1[c]; }
          }
          moe_nax_mma_16x32x16(D10, D11, a0, b00, b10);
          moe_nax_mma_16x32x16(D10, D11, a1, b01, b11);
        }
      }
    }
  }

  if (sg_active && col_base + fn < p.n) {
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 2u; ++h) {
      const uint e = h * 4u;
      const uint rm0 = m_off + fm + h * 8u;
      if (rm0 < valid_rows) {
        bfloat4 ov;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j)
          ov[j] = bfloat(nax_silu_f32(float(bfloat(D00[e + j]))) * float(bfloat(D01[e + j])));
        *reinterpret_cast<device bfloat4 *>(mid_bf16 + ulong(rb + rm0) * p.n + col_base + fn) = ov;
      } else if (rm0 < rb_8ceil) {
        *reinterpret_cast<device bfloat4 *>(mid_bf16 + ulong(rb + rm0) * p.n + col_base + fn) = bfloat4(bfloat(0.0f));
      }
      if (!compact32 && (m_off + 16u < valid_rows)) {
        const uint rm1 = m_off + 16u + fm + h * 8u;
        if (rm1 < valid_rows) {
          bfloat4 ov;
          #pragma clang loop unroll(full)
          for (uint j = 0u; j < 4u; ++j)
            ov[j] = bfloat(nax_silu_f32(float(bfloat(D10[e + j]))) * float(bfloat(D11[e + j])));
          *reinterpret_cast<device bfloat4 *>(mid_bf16 + ulong(rb + rm1) * p.n + col_base + fn) = ov;
        } else if (rm1 < rb_8ceil) {
          *reinterpret_cast<device bfloat4 *>(mid_bf16 + ulong(rb + rm1) * p.n + col_base + fn) = bfloat4(bfloat(0.0f));
        }
      }
    }
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_moe_mxfp4_nax_down_scatter_bm64_bn64_sk1(
    device const bfloat *mid_bf16 [[buffer(0)]],
    device const uint *tile_expert [[buffer(1)]],
    device const uint *tile_valid_rows [[buffer(2)]],
    device const uint *tile_assign [[buffer(3)]],
    device const uint *total_tiles [[buffer(4)]],
    device const bfloat *route_scores [[buffer(5)]],
    device const uchar *d_codes [[buffer(6)]],
    device const uchar *d_scales [[buffer(7)]],
    device bfloat *expert_output [[buffer(8)]],
    constant MoeNaxGemmParams &p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  alignas(16) threadgroup bfloat Ws[64u * 72u];
  moe_mxfp4_nax_down_scatter_wide_sk1_impl<64u>(
      mid_bf16, tile_expert, tile_valid_rows, tile_assign, total_tiles,
      route_scores, d_codes, d_scales, expert_output, p, Ws,
      tid, lane, sg, tg);
}

// ============================================================================
// Native Zero-Repack oq_affine (q3/q4/q5/q6/q8 x g64/g128) MoE NAX Kernels
// ============================================================================

// Gather BF16 norm rows into tiled BF16 [max_tiles * 8, h] and compute per-64 xsum.
// Grid: width = (h / 64) * 32, height = max_tiles * 8, threads = 32.
kernel void omlx_m5_moe_nax_gather_bf16_xsum_g64(
    device const bfloat *norm [[buffer(0)]],
    device const uint *tile_assign [[buffer(1)]],
    device const uint *total_tiles [[buffer(2)]],
    device bfloat *x_bf16 [[buffer(3)]],
    device float *xsum_out [[buffer(4)]],
    constant MoeNaxBucketParams &p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint g = tg.x;
  const uint out_row = tg.y;
  const uint groups = p.h / 64u;
  const uint active_rows = total_tiles[0] * 8u;
  if (g >= groups || out_row >= active_rows || out_row >= p.max_tiles * 8u) {
    return;
  }
  const uint assign = tile_assign[out_row];
  device bfloat2 *dst_v =
      reinterpret_cast<device bfloat2 *>(x_bf16 + ulong(out_row) * p.h + ulong(g) * 64u);
  if (assign == 0xFFFFFFFFu) {
    dst_v[lane] = bfloat2(bfloat(0.0f));
    if (lane == 0u) {
      xsum_out[ulong(out_row) * groups + g] = 0.0f;
    }
    return;
  }
  const uint token = assign / p.top_k;
  device const bfloat2 *src_v =
      reinterpret_cast<device const bfloat2 *>(norm + ulong(token) * p.h + ulong(g) * 64u);
  const bfloat2 pair = src_v[lane];
  dst_v[lane] = pair;
  const float2 fpair = float2(pair);
  const float sum = simd_sum(fpair.x + fpair.y);
  if (lane == 0u) {
    xsum_out[ulong(out_row) * groups + g] = sum;
  }
}

// Compute per-64 xsum over mid_bf16 [active_rows, f] before affine down_scatter.
// Grid: width = (f / 64) * 32, height = max_tiles * 8, threads = 32.
kernel void omlx_m5_moe_nax_mid_xsum_g64(
    device const bfloat *mid_bf16 [[buffer(0)]],
    device const uint *total_tiles [[buffer(1)]],
    device float *xsum_out [[buffer(2)]],
    constant MoeNaxBucketParams &p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint g = tg.x;
  const uint row = tg.y;
  const uint groups = p.h / 64u;
  const uint active_rows = total_tiles[0] * 8u;
  if (g >= groups || row >= active_rows || row >= p.max_tiles * 8u) {
    return;
  }
  device const bfloat2 *src_v =
      reinterpret_cast<device const bfloat2 *>(mid_bf16 + ulong(row) * p.h + ulong(g) * 64u);
  const float2 fpair = float2(src_v[lane]);
  const float sum = simd_sum(fpair.x + fpair.y);
  if (lane == 0u) {
    xsum_out[ulong(row) * groups + g] = sum;
  }
}

// WP1 Part B: In-place FWHT-64 over MoE BF16 intermediate buffer [active_rows, f].
// Grid: width = (f / 64) * 32, height = max_tiles * 8, threads = 32, 0 B SRAM.
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_moe_nax_mid_fwht64_bf16(
    device bfloat *mid_bf16 [[buffer(0)]],
    device const uint *total_tiles [[buffer(1)]],
    constant MoeNaxBucketParams &p [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint g = tg.x;
  const uint row = tg.y;
  const uint groups = p.h / 64u;
  const uint active_rows = total_tiles[0] * 8u;
  if (g >= groups || row >= active_rows || row >= p.max_tiles * 8u) {
    return;
  }
  device bfloat2 *row_v =
      reinterpret_cast<device bfloat2 *>(mid_bf16 + ulong(row) * p.h + ulong(g) * 64u);
  const float2 fpair = float2(row_v[lane]);
  float v0 = fpair.x;
  float v1 = fpair.y;
  omlx_m5_fwht64_sg32(v0, v1, lane);
  row_v[lane] = bfloat2(bfloat(v0), bfloat(v1));
}

// WP1 Part B: In-place FWHT-64 over MoE FP16 intermediate buffer [active_rows, f] (narrow MXFP4 path).
// Grid: width = (f / 64) * 32, height = max_tiles * 8, threads = 32, 0 B SRAM.
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_moe_nax_mid_fwht64_f16(
    device half *mid_f16 [[buffer(0)]],
    device const uint *total_tiles [[buffer(1)]],
    constant MoeNaxBucketParams &p [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint g = tg.x;
  const uint row = tg.y;
  const uint groups = p.h / 64u;
  const uint active_rows = total_tiles[0] * 8u;
  if (g >= groups || row >= active_rows || row >= p.max_tiles * 8u) {
    return;
  }
  device half2 *row_v =
      reinterpret_cast<device half2 *>(mid_f16 + ulong(row) * p.h + ulong(g) * 64u);
  const float2 fpair = float2(row_v[lane]);
  float v0 = fpair.x;
  float v1 = fpair.y;
  omlx_m5_fwht64_sg32(v0, v1, lane);
  row_v[lane] = half2(half(v0), half(v1));
}

template <uint Bits, typename OpT, typename SliceAT>
inline void moe_affine_nax_dual_step_bn16(
    thread OpT &op,
    thread SliceAT &a,
    device const uchar *g_codes,
    device const uchar *g_high,
    device const uchar *u_codes,
    device const uchar *u_high,
    threadgroup uchar *my_tg_gh2,
    threadgroup uchar *my_tg_uh2,
    uint expert,
    uint n0,
    uint n_max,
    uint padded_k,
    uint g,
    uint lane,
    thread float (&dg_out)[8],
    thread float (&du_out)[8]) {
  constexpr uint BN = 16u;
  constexpr uint GS = 64u;
  if constexpr (Bits == 3u || Bits == 5u) {
    const ulong h_row_bytes = padded_k / 8u;
    const ulong exp_h_base = (ulong(expert) * n_max + ulong(n0)) * h_row_bytes + ulong(g) * 8ul;
    for (uint j = lane; j < BN * 8u; j += 32u) {
      const uint rn = j >> 3u;
      const uint bi = j & 7u;
      const uint gb = (n0 + rn < n_max) ? uint(g_high[exp_h_base + ulong(rn) * h_row_bytes + bi]) : 0u;
      const uint ub = (n0 + rn < n_max) ? uint(u_high[exp_h_base + ulong(rn) * h_row_bytes + bi]) : 0u;
      my_tg_gh2[rn * 16u + bi * 2u] = expand_4x1bit_to_4x2bit(gb & 0x0fu);
      my_tg_gh2[rn * 16u + bi * 2u + 1u] = expand_4x1bit_to_4x2bit(gb >> 4u);
      my_tg_uh2[rn * 16u + bi * 2u] = expand_4x1bit_to_4x2bit(ub & 0x0fu);
      my_tg_uh2[rn * 16u + bi * 2u + 1u] = expand_4x1bit_to_4x2bit(ub >> 4u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  if constexpr (Bits == 4u) {
    const ulong exp_c_off = ulong(expert) * n_max * (padded_k / 2u);
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> bg_full(
        (device uchar *)(g_codes + exp_c_off), dextents<int32_t, 2>(padded_k, n_max));
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> bu_full(
        (device uchar *)(u_codes + exp_c_off), dextents<int32_t, 2>(padded_k, n_max));
    auto bg = bg_full.slice(g * GS, n0);
    auto bu = bu_full.slice(g * GS, n0);
    auto pg = op.template get_destination_cooperative_tensor<decltype(a), decltype(bg), float>();
    auto pu = op.template get_destination_cooperative_tensor<decltype(a), decltype(bu), float>();
    op.run(a, bg, pg);
    op.run(a, bu, pu);
    const uint elems = pg.get_capacity();
    for (uint i = 0u; i < elems; ++i) {
      dg_out[i] = pg[i];
      du_out[i] = pu[i];
    }
  } else if constexpr (Bits == 6u) {
    const ulong exp_c_off = ulong(expert) * n_max * (padded_k / 2u);
    const ulong exp_h_off = ulong(expert) * n_max * (padded_k / 4u);
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> bg4_full(
        (device uchar *)(g_codes + exp_c_off), dextents<int32_t, 2>(padded_k, n_max));
    tensor<device uint2b_format, dextents<int32_t, 2>, tensor_inline> bg2_full(
        (device uchar *)(g_high + exp_h_off), dextents<int32_t, 2>(padded_k, n_max));
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> bu4_full(
        (device uchar *)(u_codes + exp_c_off), dextents<int32_t, 2>(padded_k, n_max));
    tensor<device uint2b_format, dextents<int32_t, 2>, tensor_inline> bu2_full(
        (device uchar *)(u_high + exp_h_off), dextents<int32_t, 2>(padded_k, n_max));
    auto bg4 = bg4_full.slice(g * GS, n0);
    auto bg2 = bg2_full.slice(g * GS, n0);
    auto bu4 = bu4_full.slice(g * GS, n0);
    auto bu2 = bu2_full.slice(g * GS, n0);
    auto pg4 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bg4), float>();
    auto pg2 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bg2), float>();
    auto pu4 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bu4), float>();
    auto pu2 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bu2), float>();
    op.run(a, bg4, pg4);
    op.run(a, bg2, pg2);
    op.run(a, bu4, pu4);
    op.run(a, bu2, pu2);
    const uint elems = pg4.get_capacity();
    for (uint i = 0u; i < elems; ++i) {
      dg_out[i] = fma(16.0f, pg2[i], pg4[i]);
      du_out[i] = fma(16.0f, pu2[i], pu4[i]);
    }
  } else if constexpr (Bits == 5u) {
    const ulong exp_c_off = ulong(expert) * n_max * (padded_k / 2u);
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> bg4_full(
        (device uchar *)(g_codes + exp_c_off), dextents<int32_t, 2>(padded_k, n_max));
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> bu4_full(
        (device uchar *)(u_codes + exp_c_off), dextents<int32_t, 2>(padded_k, n_max));
    tensor<threadgroup uint2b_format, dextents<int32_t, 2>, tensor_inline> bg2(
        my_tg_gh2, dextents<int32_t, 2>(GS, BN));
    tensor<threadgroup uint2b_format, dextents<int32_t, 2>, tensor_inline> bu2(
        my_tg_uh2, dextents<int32_t, 2>(GS, BN));
    auto bg4 = bg4_full.slice(g * GS, n0);
    auto bu4 = bu4_full.slice(g * GS, n0);
    auto pg4 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bg4), float>();
    auto pg2 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bg2), float>();
    auto pu4 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bu4), float>();
    auto pu2 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bu2), float>();
    op.run(a, bg4, pg4);
    op.run(a, bg2, pg2);
    op.run(a, bu4, pu4);
    op.run(a, bu2, pu2);
    const uint elems = pg4.get_capacity();
    for (uint i = 0u; i < elems; ++i) {
      dg_out[i] = fma(16.0f, pg2[i], pg4[i]);
      du_out[i] = fma(16.0f, pu2[i], pu4[i]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  } else if constexpr (Bits == 3u) {
    const ulong exp_c_off = ulong(expert) * n_max * (padded_k / 4u);
    tensor<device uint2b_format, dextents<int32_t, 2>, tensor_inline> bglo_full(
        (device uchar *)(g_codes + exp_c_off), dextents<int32_t, 2>(padded_k, n_max));
    tensor<device uint2b_format, dextents<int32_t, 2>, tensor_inline> bulo_full(
        (device uchar *)(u_codes + exp_c_off), dextents<int32_t, 2>(padded_k, n_max));
    tensor<threadgroup uint2b_format, dextents<int32_t, 2>, tensor_inline> bghi(
        my_tg_gh2, dextents<int32_t, 2>(GS, BN));
    tensor<threadgroup uint2b_format, dextents<int32_t, 2>, tensor_inline> buhi(
        my_tg_uh2, dextents<int32_t, 2>(GS, BN));
    auto bglo = bglo_full.slice(g * GS, n0);
    auto bulo = bulo_full.slice(g * GS, n0);
    auto pglo = op.template get_destination_cooperative_tensor<decltype(a), decltype(bglo), float>();
    auto pghi = op.template get_destination_cooperative_tensor<decltype(a), decltype(bghi), float>();
    auto pulo = op.template get_destination_cooperative_tensor<decltype(a), decltype(bulo), float>();
    auto puhi = op.template get_destination_cooperative_tensor<decltype(a), decltype(buhi), float>();
    op.run(a, bglo, pglo);
    op.run(a, bghi, pghi);
    op.run(a, bulo, pulo);
    op.run(a, buhi, puhi);
    const uint elems = pglo.get_capacity();
    for (uint i = 0u; i < elems; ++i) {
      dg_out[i] = fma(4.0f, pghi[i], pglo[i]);
      du_out[i] = fma(4.0f, puhi[i], pulo[i]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    const ulong exp_c_off = ulong(expert) * n_max * padded_k;
    tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> bg8_full(
        (device uchar *)(g_codes + exp_c_off), dextents<int32_t, 2>(padded_k, n_max));
    tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> bu8_full(
        (device uchar *)(u_codes + exp_c_off), dextents<int32_t, 2>(padded_k, n_max));
    auto bg8 = bg8_full.slice(g * GS, n0);
    auto bu8 = bu8_full.slice(g * GS, n0);
    auto pg8 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bg8), float>();
    auto pu8 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bu8), float>();
    op.run(a, bg8, pg8);
    op.run(a, bu8, pu8);
    const uint elems = pg8.get_capacity();
    for (uint i = 0u; i < elems; ++i) {
      dg_out[i] = pg8[i];
      du_out[i] = pu8[i];
    }
  }
}

template <uint Bits, typename OpT, typename SliceAT>
inline void moe_affine_nax_single_step_bn16(
    thread OpT &op,
    thread SliceAT &a,
    device const uchar *d_codes,
    device const uchar *d_high,
    threadgroup uchar *my_tg_h2,
    uint expert,
    uint n0,
    uint n_max,
    uint padded_k,
    uint g,
    uint lane,
    thread float (&dd_out)[8]) {
  constexpr uint BN = 16u;
  constexpr uint GS = 64u;
  if constexpr (Bits == 3u || Bits == 5u) {
    const ulong h_row_bytes = padded_k / 8u;
    const ulong exp_h_base = (ulong(expert) * n_max + ulong(n0)) * h_row_bytes + ulong(g) * 8ul;
    for (uint j = lane; j < BN * 8u; j += 32u) {
      const uint rn = j >> 3u;
      const uint bi = j & 7u;
      const uint db = (n0 + rn < n_max) ? uint(d_high[exp_h_base + ulong(rn) * h_row_bytes + bi]) : 0u;
      my_tg_h2[rn * 16u + bi * 2u] = expand_4x1bit_to_4x2bit(db & 0x0fu);
      my_tg_h2[rn * 16u + bi * 2u + 1u] = expand_4x1bit_to_4x2bit(db >> 4u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  if constexpr (Bits == 4u) {
    const ulong exp_c_off = ulong(expert) * n_max * (padded_k / 2u);
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> bd_full(
        (device uchar *)(d_codes + exp_c_off), dextents<int32_t, 2>(padded_k, n_max));
    auto bd = bd_full.slice(g * GS, n0);
    auto pd = op.template get_destination_cooperative_tensor<decltype(a), decltype(bd), float>();
    op.run(a, bd, pd);
    const uint elems = pd.get_capacity();
    for (uint i = 0u; i < elems; ++i) {
      dd_out[i] = pd[i];
    }
  } else if constexpr (Bits == 6u) {
    const ulong exp_c_off = ulong(expert) * n_max * (padded_k / 2u);
    const ulong exp_h_off = ulong(expert) * n_max * (padded_k / 4u);
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> bd4_full(
        (device uchar *)(d_codes + exp_c_off), dextents<int32_t, 2>(padded_k, n_max));
    tensor<device uint2b_format, dextents<int32_t, 2>, tensor_inline> bd2_full(
        (device uchar *)(d_high + exp_h_off), dextents<int32_t, 2>(padded_k, n_max));
    auto bd4 = bd4_full.slice(g * GS, n0);
    auto bd2 = bd2_full.slice(g * GS, n0);
    auto pd4 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bd4), float>();
    auto pd2 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bd2), float>();
    op.run(a, bd4, pd4);
    op.run(a, bd2, pd2);
    const uint elems = pd4.get_capacity();
    for (uint i = 0u; i < elems; ++i) {
      dd_out[i] = fma(16.0f, pd2[i], pd4[i]);
    }
  } else if constexpr (Bits == 5u) {
    const ulong exp_c_off = ulong(expert) * n_max * (padded_k / 2u);
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> bd4_full(
        (device uchar *)(d_codes + exp_c_off), dextents<int32_t, 2>(padded_k, n_max));
    tensor<threadgroup uint2b_format, dextents<int32_t, 2>, tensor_inline> bd2(
        my_tg_h2, dextents<int32_t, 2>(GS, BN));
    auto bd4 = bd4_full.slice(g * GS, n0);
    auto pd4 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bd4), float>();
    auto pd2 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bd2), float>();
    op.run(a, bd4, pd4);
    op.run(a, bd2, pd2);
    const uint elems = pd4.get_capacity();
    for (uint i = 0u; i < elems; ++i) {
      dd_out[i] = fma(16.0f, pd2[i], pd4[i]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  } else if constexpr (Bits == 3u) {
    const ulong exp_c_off = ulong(expert) * n_max * (padded_k / 4u);
    tensor<device uint2b_format, dextents<int32_t, 2>, tensor_inline> bdlo_full(
        (device uchar *)(d_codes + exp_c_off), dextents<int32_t, 2>(padded_k, n_max));
    tensor<threadgroup uint2b_format, dextents<int32_t, 2>, tensor_inline> bdhi(
        my_tg_h2, dextents<int32_t, 2>(GS, BN));
    auto bdlo = bdlo_full.slice(g * GS, n0);
    auto pdlo = op.template get_destination_cooperative_tensor<decltype(a), decltype(bdlo), float>();
    auto pdhi = op.template get_destination_cooperative_tensor<decltype(a), decltype(bdhi), float>();
    op.run(a, bdlo, pdlo);
    op.run(a, bdhi, pdhi);
    const uint elems = pdlo.get_capacity();
    for (uint i = 0u; i < elems; ++i) {
      dd_out[i] = fma(4.0f, pdhi[i], pdlo[i]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    const ulong exp_c_off = ulong(expert) * n_max * padded_k;
    tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> bd8_full(
        (device uchar *)(d_codes + exp_c_off), dextents<int32_t, 2>(padded_k, n_max));
    auto bd8 = bd8_full.slice(g * GS, n0);
    auto pd8 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bd8), float>();
    op.run(a, bd8, pd8);
    const uint elems = pd8.get_capacity();
    for (uint i = 0u; i < elems; ++i) {
      dd_out[i] = pd8[i];
    }
  }
}

// Bits: 3, 4, 5, 6, 8; GroupSize: 64 or 128; NSG: 1 or 2
template <uint Bits, uint GroupSize, uint NSG = 1u>
inline void moe_affine_nax_swiglu_n16_sk4_impl(
    device const bfloat *x_bf16,
    device const float *xsum,
    device const uint *tile_expert,
    device const uint *tile_valid_rows,
    device const uint *total_tiles,
    device const uchar *g_codes,
    device const uchar *g_high,
    device const bfloat *g_scales,
    device const bfloat *g_biases,
    device const uchar *u_codes,
    device const uchar *u_high,
    device const bfloat *u_scales,
    device const bfloat *u_biases,
    device bfloat *mid_bf16,
    constant MoeNaxGemmParams &p,
    threadgroup float *parts,
    threadgroup uchar *tg_h2_all,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint BM = 8u;
  constexpr uint BN = 16u;
  constexpr uint GS = 64u;
  constexpr uint SK = 4u;
  constexpr uint kCap = (16u * BN) / 32u;

  const uint m_tile = tg.y;
  const uint tg_n0 = tg.x * (BN * NSG);
  if (m_tile >= total_tiles[0] || tg_n0 >= p.n) {
    return;
  }
  const uint sg_n = (NSG > 1u) ? (sg / SK) : 0u;
  const uint sg_k = (NSG > 1u) ? (sg % SK) : sg;
  const uint n0 = (tg.x * NSG + sg_n) * BN;
  const bool col_active = (sg_n < NSG) && (n0 < p.n);

  const uint expert = tile_expert[m_tile];
  const uint valid_rows = tile_valid_rows[m_tile];
  const uint rb = m_tile * BM;

  const uint groups = p.k / GS;
  const uint g0 = (sg_k * groups) / SK;
  const uint g1 = ((sg_k + 1u) * groups) / SK;

  constexpr auto desc = matmul2d_descriptor(
      BM, BN, GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a_full(
      (device bfloat *)(x_bf16 + ulong(rb) * p.k), dextents<int32_t, 2>(p.k, BM));

  auto a0_lay = a_full.slice(0, 0);
  tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b0_lay(
      (device uchar *)g_codes, dextents<int32_t, 2>(GS, BN));
  auto layout = op.template get_destination_cooperative_tensor<decltype(a0_lay), decltype(b0_lay), float>();
  const uint elems = layout.get_capacity();
  uchar col_off[kCap];
  uchar row_off[kCap];
  uchar valid_elem[kCap];
  float acc_g[kCap];
  float acc_u[kCap];
  for (uint i = 0u; i < kCap; ++i) {
    acc_g[i] = 0.0f;
    acc_u[i] = 0.0f;
    if (i < elems && layout.is_valid_element(i)) {
      const auto coord = layout.get_multidimensional_index(i);
      col_off[i] = uchar(coord[0]);
      row_off[i] = uchar(coord[1]);
      valid_elem[i] = (n0 + uint(coord[0]) < p.n) ? 1u : 0u;
    } else {
      col_off[i] = 0u;
      row_off[i] = 0u;
      valid_elem[i] = 0u;
    }
  }

  const ulong sb_row_stride = p.padded_k / GroupSize;
  const ulong exp_sb_off = ulong(expert) * p.n * sb_row_stride;
  threadgroup uchar *my_tg_gh2 =
      ((Bits == 3u || Bits == 5u) && tg_h2_all != nullptr && sg < (SK * NSG))
          ? (tg_h2_all + sg * (2u * BN * 16u))
          : nullptr;
  threadgroup uchar *my_tg_uh2 =
      ((Bits == 3u || Bits == 5u) && my_tg_gh2 != nullptr)
          ? (my_tg_gh2 + BN * 16u)
          : nullptr;

  if (col_active) {
    for (uint g = g0; g < g1; ++g) {
      auto a = a_full.slice(g * GS, 0);
      const uint sb_g = (GroupSize == 128u) ? (g >> 1u) : g;
      float dg[kCap];
      float du[kCap];
      moe_affine_nax_dual_step_bn16<Bits>(
          op, a, g_codes, g_high, u_codes, u_high, my_tg_gh2, my_tg_uh2,
          expert, n0, p.n, p.padded_k, g, lane, dg, du);
      for (uint i = 0u; i < elems; ++i) {
        if (valid_elem[i] != 0u) {
          const uint col = n0 + uint(col_off[i]);
          const uint rm = uint(row_off[i]);
          const ulong sb_idx = exp_sb_off + ulong(col) * sb_row_stride + sb_g;
          const float xs = xsum[ulong(rb + rm) * groups + g];
          acc_g[i] = fma(float(g_scales[sb_idx]), dg[i], fma(float(g_biases[sb_idx]), xs, acc_g[i]));
          acc_u[i] = fma(float(u_scales[sb_idx]), du[i], fma(float(u_biases[sb_idx]), xs, acc_u[i]));
        }
      }
    }
  }

  constexpr uint kPartStride = (SK - 1u) * 2u * kCap * 32u;
  threadgroup float *my_parts = parts + ((NSG > 1u && sg_n < NSG) ? (sg_n * kPartStride) : 0u);
  if (sg_k > 0u && col_active) {
    for (uint i = 0u; i < kCap; ++i) {
      my_parts[((sg_k - 1u) * (2u * kCap) + i) * 32u + lane] = acc_g[i];
      my_parts[((sg_k - 1u) * (2u * kCap) + kCap + i) * 32u + lane] = acc_u[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg_k == 0u && col_active) {
    for (uint s = 1u; s < SK; ++s) {
      for (uint i = 0u; i < kCap; ++i) {
        acc_g[i] += my_parts[((s - 1u) * (2u * kCap) + i) * 32u + lane];
        acc_u[i] += my_parts[((s - 1u) * (2u * kCap) + kCap + i) * 32u + lane];
      }
    }
    for (uint i = 0u; i < elems; ++i) {
      if (valid_elem[i] != 0u) {
        const uint col = n0 + uint(col_off[i]);
        const uint rm = uint(row_off[i]);
        if (rm < valid_rows) {
          const float gv = float(bfloat(acc_g[i]));
          const float uv = float(bfloat(acc_u[i]));
          mid_bf16[ulong(rb + rm) * p.n + col] = bfloat(nax_silu_f32(gv) * uv);
        } else {
          mid_bf16[ulong(rb + rm) * p.n + col] = bfloat(0.0f);
        }
      }
    }
  }
}

template <uint Bits, uint GroupSize, uint NSG = 1u>
inline void moe_affine_nax_down_scatter_n16_sk2_impl(
    device const bfloat *mid_bf16,
    device const float *mid_xsum,
    device const uint *tile_expert,
    device const uint *tile_valid_rows,
    device const uint *tile_assign,
    device const uint *total_tiles,
    device const bfloat *route_scores,
    device const uchar *d_codes,
    device const uchar *d_high,
    device const bfloat *d_scales,
    device const bfloat *d_biases,
    device bfloat *expert_output,
    constant MoeNaxGemmParams &p,
    threadgroup float *parts,
    threadgroup uchar *tg_h2_all,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint BM = 8u;
  constexpr uint BN = 16u;
  constexpr uint GS = 64u;
  constexpr uint SK = 2u;
  constexpr uint kCap = (16u * BN) / 32u;

  const uint m_tile = tg.y;
  const uint tg_n0 = tg.x * (BN * NSG);
  if (m_tile >= total_tiles[0] || tg_n0 >= p.n) {
    return;
  }
  const uint sg_n = (NSG > 1u) ? (sg / SK) : 0u;
  const uint sg_k = (NSG > 1u) ? (sg % SK) : sg;
  const uint n0 = (tg.x * NSG + sg_n) * BN;
  const bool col_active = (sg_n < NSG) && (n0 < p.n);

  const uint expert = tile_expert[m_tile];
  const uint valid_rows = tile_valid_rows[m_tile];
  const uint rb = m_tile * BM;

  const uint groups = p.k / GS;
  const uint g0 = (sg_k * groups) / SK;
  const uint g1 = ((sg_k + 1u) * groups) / SK;

  constexpr auto desc = matmul2d_descriptor(
      BM, BN, GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a_full(
      (device bfloat *)(mid_bf16 + ulong(rb) * p.k), dextents<int32_t, 2>(p.k, BM));

  auto a0_lay = a_full.slice(0, 0);
  tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b0_lay(
      (device uchar *)d_codes, dextents<int32_t, 2>(GS, BN));
  auto layout = op.template get_destination_cooperative_tensor<decltype(a0_lay), decltype(b0_lay), float>();
  const uint elems = layout.get_capacity();
  uchar col_off[kCap];
  uchar row_off[kCap];
  uchar valid_elem[kCap];
  float acc[kCap];
  for (uint i = 0u; i < kCap; ++i) {
    acc[i] = 0.0f;
    if (i < elems && layout.is_valid_element(i)) {
      const auto coord = layout.get_multidimensional_index(i);
      col_off[i] = uchar(coord[0]);
      row_off[i] = uchar(coord[1]);
      valid_elem[i] = (n0 + uint(coord[0]) < p.n) ? 1u : 0u;
    } else {
      col_off[i] = 0u;
      row_off[i] = 0u;
      valid_elem[i] = 0u;
    }
  }

  const ulong sb_row_stride = p.padded_k / GroupSize;
  const ulong exp_sb_off = ulong(expert) * p.n * sb_row_stride;
  threadgroup uchar *my_tg_h2 =
      ((Bits == 3u || Bits == 5u) && tg_h2_all != nullptr && sg < (SK * NSG))
          ? (tg_h2_all + sg * (BN * 16u))
          : nullptr;

  if (col_active) {
    for (uint g = g0; g < g1; ++g) {
      auto a = a_full.slice(g * GS, 0);
      const uint sb_g = (GroupSize == 128u) ? (g >> 1u) : g;
      float dd[kCap];
      moe_affine_nax_single_step_bn16<Bits>(
          op, a, d_codes, d_high, my_tg_h2, expert, n0, p.n, p.padded_k, g, lane, dd);
      for (uint i = 0u; i < elems; ++i) {
        if (valid_elem[i] != 0u) {
          const uint col = n0 + uint(col_off[i]);
          const uint rm = uint(row_off[i]);
          const ulong sb_idx = exp_sb_off + ulong(col) * sb_row_stride + sb_g;
          const float xs = mid_xsum[ulong(rb + rm) * groups + g];
          acc[i] = fma(float(d_scales[sb_idx]), dd[i], fma(float(d_biases[sb_idx]), xs, acc[i]));
        }
      }
    }
  }

  constexpr uint kPartStride = (SK - 1u) * kCap * 32u;
  threadgroup float *my_parts = parts + ((NSG > 1u && sg_n < NSG) ? (sg_n * kPartStride) : 0u);
  if (sg_k > 0u && col_active) {
    for (uint i = 0u; i < kCap; ++i) {
      my_parts[((sg_k - 1u) * kCap + i) * 32u + lane] = acc[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg_k == 0u && col_active) {
    for (uint s = 1u; s < SK; ++s) {
      for (uint i = 0u; i < kCap; ++i) {
        acc[i] += my_parts[((s - 1u) * kCap + i) * 32u + lane];
      }
    }
    const bool qwen4_round = (p.top_k & 0x80000000u) != 0u;
    for (uint i = 0u; i < elems; ++i) {
      if (valid_elem[i] != 0u) {
        const uint col = n0 + uint(col_off[i]);
        const uint rm = uint(row_off[i]);
        if (rm < valid_rows) {
          const uint assign = tile_assign[rb + rm];
          const float score = float(route_scores[assign]);
          expert_output[ulong(assign) * p.n + col] =
              moe_nax_scale_down_elem(acc[i], score, qwen4_round);
        }
      }
    }
  }
}

// Wide Zero-Gather Affine MoE Prefill: BM=32 / BM=64, BN=64, SK=1 (WM=2, WN=2, 128 threads/TG)
struct MoeAffineRaw32 {
  float sc;
  float bi;
  uint4 r0;
  uint4 r1;
};

template <uint Bits, uint GroupSize>
inline MoeAffineRaw32 moe_nax_fetch_affine_32(
    device const uchar *codes,
    device const uchar *high,
    device const bfloat *scales,
    device const bfloat *biases,
    ulong expert_row,
    uint padded_k,
    uint k_col,
    bool row_live) {
  MoeAffineRaw32 out = {0.0f, 0.0f, uint4(0u), uint4(0u)};
  if (!row_live) {
    return out;
  }
  const ulong sb_idx =
      expert_row * ulong(padded_k / GroupSize) + ulong(k_col / GroupSize);
  out.sc = float(scales[sb_idx]);
  out.bi = float(biases[sb_idx]);
  if constexpr (Bits == 4u) {
    out.r0 = *reinterpret_cast<device const uint4 *>(
        codes + expert_row * ulong(padded_k / 2u) + ulong(k_col / 2u));
  } else if constexpr (Bits == 8u) {
    device const uint4 *p4 = reinterpret_cast<device const uint4 *>(
        codes + expert_row * ulong(padded_k) + ulong(k_col));
    out.r0 = p4[0];
    out.r1 = p4[1];
  } else if constexpr (Bits == 6u) {
    out.r0 = *reinterpret_cast<device const uint4 *>(
        codes + expert_row * ulong(padded_k / 2u) + ulong(k_col / 2u));
    const uint2 hi2 = *reinterpret_cast<device const uint2 *>(
        high + expert_row * ulong(padded_k / 4u) + ulong(k_col / 4u));
    out.r1 = uint4(hi2.x, hi2.y, 0u, 0u);
  } else if constexpr (Bits == 5u) {
    out.r0 = *reinterpret_cast<device const uint4 *>(
        codes + expert_row * ulong(padded_k / 2u) + ulong(k_col / 2u));
    const uint hi1 = *reinterpret_cast<device const uint *>(
        high + expert_row * ulong(padded_k / 8u) + ulong(k_col / 8u));
    out.r1 = uint4(hi1, 0u, 0u, 0u);
  } else {
    const uint2 lo2 = *reinterpret_cast<device const uint2 *>(
        codes + expert_row * ulong(padded_k / 4u) + ulong(k_col / 4u));
    const uint hi1 = *reinterpret_cast<device const uint *>(
        high + expert_row * ulong(padded_k / 8u) + ulong(k_col / 8u));
    out.r0 = uint4(lo2.x, lo2.y, hi1, 0u);
  }
  return out;
}

template <uint Bits>
inline void moe_nax_unpack_affine_32(
    const MoeAffineRaw32 raw,
    threadgroup vec<bfloat, 8> *w_dst8) {
  const float sc = raw.sc;
  const float bi = raw.bi;
  if constexpr (Bits == 4u) {
    #pragma clang loop unroll(full)
    for (uint w = 0u; w < 4u; ++w) {
      const uint wd = raw.r0[w];
      vec<bfloat, 8> out;
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 8u; ++j) {
        out[j] = bfloat(fma(sc, float((wd >> (j * 4u)) & 15u), bi));
      }
      w_dst8[w] = out;
    }
  } else if constexpr (Bits == 8u) {
    #pragma clang loop unroll(full)
    for (uint q16 = 0u; q16 < 2u; ++q16) {
      const uint4 pk = (q16 == 0u) ? raw.r0 : raw.r1;
      #pragma clang loop unroll(full)
      for (uint h8 = 0u; h8 < 2u; ++h8) {
        const uint w0 = pk[h8 * 2u + 0u];
        const uint w1 = pk[h8 * 2u + 1u];
        w_dst8[q16 * 2u + h8] = vec<bfloat, 8>(
            bfloat(fma(sc, float((w0 >>  0u) & 255u), bi)),
            bfloat(fma(sc, float((w0 >>  8u) & 255u), bi)),
            bfloat(fma(sc, float((w0 >> 16u) & 255u), bi)),
            bfloat(fma(sc, float((w0 >> 24u) & 255u), bi)),
            bfloat(fma(sc, float((w1 >>  0u) & 255u), bi)),
            bfloat(fma(sc, float((w1 >>  8u) & 255u), bi)),
            bfloat(fma(sc, float((w1 >> 16u) & 255u), bi)),
            bfloat(fma(sc, float((w1 >> 24u) & 255u), bi)));
      }
    }
  } else if constexpr (Bits == 6u) {
    #pragma clang loop unroll(full)
    for (uint w = 0u; w < 4u; ++w) {
      const uint wd = raw.r0[w];
      const uint hd = (w < 2u) ? (raw.r1.x >> (w * 16u)) : (raw.r1.y >> ((w - 2u) * 16u));
      vec<bfloat, 8> out;
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 8u; ++j) {
        out[j] = bfloat(fma(sc, float(((wd >> (j * 4u)) & 15u) | (((hd >> (j * 2u)) & 3u) << 4u)), bi));
      }
      w_dst8[w] = out;
    }
  } else if constexpr (Bits == 5u) {
    #pragma clang loop unroll(full)
    for (uint w = 0u; w < 4u; ++w) {
      const uint wd = raw.r0[w];
      const uint hb = (raw.r1.x >> (w * 8u)) & 255u;
      vec<bfloat, 8> out;
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 8u; ++j) {
        out[j] = bfloat(fma(sc, float(((wd >> (j * 4u)) & 15u) | (((hb >> j) & 1u) << 4u)), bi));
      }
      w_dst8[w] = out;
    }
  } else {
    #pragma clang loop unroll(full)
    for (uint q16 = 0u; q16 < 2u; ++q16) {
      const uint lword = (q16 == 0u) ? raw.r0.x : raw.r0.y;
      const uint h16 = (raw.r0.z >> (q16 * 16u)) & 0xffffu;
      #pragma clang loop unroll(full)
      for (uint h8 = 0u; h8 < 2u; ++h8) {
        const uint ld = lword >> (h8 * 16u);
        const uint hb = h16 >> (h8 * 8u);
        vec<bfloat, 8> out;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
          out[j] = bfloat(fma(sc, float(((ld >> (j * 2u)) & 3u) | (((hb >> j) & 1u) << 2u)), bi));
        }
        w_dst8[q16 * 2u + h8] = out;
      }
    }
  }
}

template <uint Bits, uint GroupSize, uint WBM>
inline void moe_affine_nax_swiglu_wide_sk1_impl(
    device const bfloat *norm,
    device const uint *tile_assign,
    device const uint *tile_expert,
    device const uint *tile_valid_rows,
    device const uint *total_tiles,
    device const uchar *g_codes,
    device const uchar *g_high,
    device const bfloat *g_scales,
    device const bfloat *g_biases,
    device const uchar *u_codes,
    device const uchar *u_high,
    device const bfloat *u_scales,
    device const bfloat *u_biases,
    device bfloat *mid_bf16,
    constant MoeNaxGemmParams &p,
    threadgroup bfloat *Ws,
    threadgroup uint *tg_tok,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  static_assert(WBM == 32u || WBM == 64u, "WBM must be 32 or 64");
  constexpr uint kBK = 64u;
  constexpr uint kBKP = 72u;
  constexpr uint kOutColsPerTg = 32u;
  constexpr uint kSM = WBM / 2u;
  constexpr uint kTM = kSM / 16u;

  const uint n_cols = (p.n + kOutColsPerTg - 1u) / kOutColsPerTg;
  const bool use_gx32 = (p.max_tiles >> 31u) != 0u;
  const uint m_tile = use_gx32 ? ((tg.y / n_cols) * 32u + tg.x) : tg.y;
  const uint col_tile = use_gx32 ? (tg.y % n_cols) : tg.x;
  const uint tg_n0 = col_tile * kOutColsPerTg;
  if (m_tile >= total_tiles[1] || col_tile >= n_cols || tg_n0 >= p.n) {
    return;
  }
  const uint valid_rows = tile_valid_rows[m_tile];
  if (valid_rows == 0u) {
    return;
  }
  const uint packed = tile_expert[m_tile];
  const uint expert = packed & 0xFFFFu;
  const uint rb = (packed >> 16u) * 8u;

  if (tid < WBM) {
    uint tok = 0xFFFFFFFFu;
    if (tid < valid_rows) {
      const uint assign = tile_assign[rb + tid];
      if (assign != 0xFFFFFFFFu) {
        tok = moe_source_token(assign, p);
      }
    }
    tg_tok[tid] = tok;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint sg_m = sg >> 1u;
  const uint sg_n = sg & 1u;
  const bool compact32 = (WBM == 64u) && (valid_rows <= 32u);
  const uint m_off = sg_m * (compact32 ? 16u : kSM);
  const bool sg_active = (m_off < valid_rows);

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
  const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;

  ulong a_off[kTM][2];
  bool a_ok[kTM][2];
  #pragma clang loop unroll(full)
  for (uint mm = 0u; mm < kTM; ++mm) {
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 2u; ++h) {
      const uint rm = m_off + mm * 16u + fm + h * 8u;
      const uint tok = ((mm == 0u || !compact32) && rm < valid_rows) ? tg_tok[rm] : 0xFFFFFFFFu;
      a_ok[mm][h] = (tok != 0xFFFFFFFFu);
      a_off[mm][h] = a_ok[mm][h] ? (ulong(tok) * p.k + fn) : 0ul;
    }
  }

  vec<float, 8> D[kTM][2];
  #pragma clang loop unroll(full)
  for (uint mm = 0u; mm < kTM; ++mm) {
    D[mm][0] = vec<float, 8>(0.0f);
    D[mm][1] = vec<float, 8>(0.0f);
  }

  const uint w_tile_row = tid >> 1u;
  const uint w_col_sub = (tid & 1u) * 32u;
  const bool is_up = ((w_tile_row >> 4u) & 1u) != 0u;
  const uint out_col = tg_n0 + ((w_tile_row >> 5u) * 16u) + (w_tile_row & 15u);
  const bool w_row_live = (out_col < p.n);
  const ulong expert_row = ulong(expert) * p.n + out_col;
  device const uchar *sel_codes = is_up ? u_codes : g_codes;
  device const uchar *sel_high = is_up ? u_high : g_high;
  device const bfloat *sel_scales = is_up ? u_scales : g_scales;
  device const bfloat *sel_biases = is_up ? u_biases : g_biases;
  threadgroup vec<bfloat, 8> *w_dst8 =
      reinterpret_cast<threadgroup vec<bfloat, 8> *>(Ws + w_tile_row * kBKP + w_col_sub);

  if (!moe_has_apple10_nax_layout()) {
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> gemm_op;
    auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c0 = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    auto ct_c1 = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < 16u; ++i) {
      ct_c0[i] = 0.0f;
      ct_c1[i] = 0.0f;
    }
    for (uint k0 = 0u; k0 < p.k; k0 += kBK) {
      const MoeAffineRaw32 raw = moe_nax_fetch_affine_32<Bits, GroupSize>(
          sel_codes, sel_high, sel_scales, sel_biases, expert_row, p.padded_k,
          k0 + w_col_sub, w_row_live);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      moe_nax_unpack_affine_32<Bits>(raw, w_dst8);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg_active) {
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < kBK; kk += 16u) {
          const threadgroup bfloat *ws_sub = Ws + (sg_n * 32u) * kBKP + kk;
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 16u; ++i) {
            const auto ib = ct_b.get_multidimensional_index(i);
            ct_b[i] = ws_sub[uint(ib[1]) * kBKP + uint(ib[0])];
          }
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 8u; ++i) {
            const auto ia = ct_a.get_multidimensional_index(i);
            const uint rm = m_off + uint(ia[1]);
            const uint tok = (rm < valid_rows) ? tg_tok[rm] : 0xFFFFFFFFu;
            ct_a[i] = (tok != 0xFFFFFFFFu)
                ? norm[ulong(tok) * p.k + k0 + kk + uint(ia[0])]
                : bfloat(0.0f);
          }
          gemm_op.run(ct_a, ct_b, ct_c0);
          if (kTM > 1u && !compact32 && m_off + 16u < valid_rows) {
            #pragma clang loop unroll(full)
            for (ushort i = 0u; i < 8u; ++i) {
              const auto ia = ct_a.get_multidimensional_index(i);
              const uint rm = m_off + 16u + uint(ia[1]);
              const uint tok = (rm < valid_rows) ? tg_tok[rm] : 0xFFFFFFFFu;
              ct_a[i] = (tok != 0xFFFFFFFFu)
                  ? norm[ulong(tok) * p.k + k0 + kk + uint(ia[0])]
                  : bfloat(0.0f);
            }
            gemm_op.run(ct_a, ct_b, ct_c1);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_active) {
      threadgroup bfloat *sg_buf = Ws + sg * 512u;
      const uint col_base = tg_n0 + sg_n * 16u;
      const uint rb_8ceil = (valid_rows + 7u) & ~7u;
      const uint r_out_base = (lane >> 2u) * 2u;
      const uint c_out4 = (lane & 3u) * 4u;
      const uint col = col_base + c_out4;
      #pragma clang loop unroll(full)
      for (uint mm = 0u; mm < kTM; ++mm) {
        if ((mm == 0u || !compact32) && (m_off + mm * 16u < valid_rows)) {
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 16u; ++i) {
            if (ct_c0.is_valid_element(i)) {
              const auto idx = ct_c0.get_multidimensional_index(i);
              sg_buf[uint(idx[1]) * 32u + uint(idx[0])] =
                  bfloat((mm == 0u) ? ct_c0[i] : ct_c1[i]);
            }
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
          if (col < p.n) {
            #pragma clang loop unroll(full)
            for (uint dr = 0u; dr < 2u; ++dr) {
              const uint r = r_out_base + dr;
              const uint rm = m_off + mm * 16u + r;
              if (rm < valid_rows) {
                const bfloat4 g4 = *reinterpret_cast<const threadgroup bfloat4 *>(sg_buf + r * 32u + c_out4);
                const bfloat4 u4 = *reinterpret_cast<const threadgroup bfloat4 *>(sg_buf + r * 32u + 16u + c_out4);
                bfloat4 out_b;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                  out_b[j] = bfloat(nax_silu_f32(float(g4[j])) * float(u4[j]));
                }
                *reinterpret_cast<device bfloat4 *>(mid_bf16 + ulong(rb + rm) * p.n + col) = out_b;
              } else if (rm < rb_8ceil) {
                *reinterpret_cast<device bfloat4 *>(mid_bf16 + ulong(rb + rm) * p.n + col) = bfloat4(bfloat(0.0f));
              }
            }
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
    return;
  }

  const threadgroup bfloat *ws_sg = Ws + (sg_n * 32u + fm) * kBKP + fn;

  for (uint k0 = 0u; k0 < p.k; k0 += kBK) {
    const MoeAffineRaw32 raw = moe_nax_fetch_affine_32<Bits, GroupSize>(
        sel_codes, sel_high, sel_scales, sel_biases, expert_row, p.padded_k,
        k0 + w_col_sub, w_row_live);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    moe_nax_unpack_affine_32<Bits>(raw, w_dst8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
      #pragma clang loop unroll(disable)
      for (uint kk = 0u; kk < kBK; kk += 32u) {
        vec<bfloat, 8> b00, b01, b10, b11;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
          const bfloat4 vb0 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 0u);
          const bfloat4 vb1 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 16u);
          const bfloat4 vb2 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 0u);
          const bfloat4 vb3 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 16u);
          #pragma clang loop unroll(full)
          for (uint c = 0u; c < 4u; ++c) {
            b00[r * 4u + c] = vb0[c]; b01[r * 4u + c] = vb1[c];
            b10[r * 4u + c] = vb2[c]; b11[r * 4u + c] = vb3[c];
          }
        }
        #pragma clang loop unroll(full)
        for (uint mm = 0u; mm < kTM; ++mm) {
          if ((mm == 0u || !compact32) && (m_off + mm * 16u < valid_rows)) {
            vec<bfloat, 8> a0, a1;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
              const bfloat4 va0 = a_ok[mm][r]
                  ? *reinterpret_cast<device const bfloat4 *>(norm + a_off[mm][r] + k0 + kk + 0u)
                  : bfloat4(bfloat(0.0f));
              const bfloat4 va1 = a_ok[mm][r]
                  ? *reinterpret_cast<device const bfloat4 *>(norm + a_off[mm][r] + k0 + kk + 16u)
                  : bfloat4(bfloat(0.0f));
              #pragma clang loop unroll(full)
              for (uint c = 0u; c < 4u; ++c) {
                a0[r * 4u + c] = va0[c];
                a1[r * 4u + c] = va1[c];
              }
            }
            moe_nax_mma_16x32x16(D[mm][0], D[mm][1], a0, b00, b10);
            moe_nax_mma_16x32x16(D[mm][0], D[mm][1], a1, b01, b11);
          }
        }
      }
    }
  }

  if (sg_active) {
    const uint col_base = tg_n0 + sg_n * 16u;
    const uint rb_8ceil = (valid_rows + 7u) & ~7u;
    if (col_base + fn < p.n) {
      #pragma clang loop unroll(full)
      for (uint mm = 0u; mm < kTM; ++mm) {
        if ((mm == 0u || !compact32) && (m_off + mm * 16u < valid_rows)) {
          #pragma clang loop unroll(full)
          for (uint h = 0u; h < 2u; ++h) {
            const uint rm = m_off + mm * 16u + fm + h * 8u;
            if (rm < valid_rows) {
              bfloat4 out_v;
              #pragma clang loop unroll(full)
              for (uint j = 0u; j < 4u; ++j) {
                const uint e = h * 4u + j;
                const float gv = float(bfloat(D[mm][0][e]));
                const float uv = float(bfloat(D[mm][1][e]));
                out_v[j] = bfloat(nax_silu_f32(gv) * uv);
              }
              *reinterpret_cast<device bfloat4 *>(
                  mid_bf16 + ulong(rb + rm) * p.n + col_base + fn) = out_v;
            } else if (rm < rb_8ceil) {
              *reinterpret_cast<device bfloat4 *>(
                  mid_bf16 + ulong(rb + rm) * p.n + col_base + fn) = bfloat4(bfloat(0.0f));
            }
          }
        }
      }
    }
  }
}

template <uint Bits, uint GroupSize, uint WBM>
inline void moe_affine_nax_down_scatter_wide_sk1_impl(
    device const bfloat *mid_bf16,
    device const uint *tile_expert,
    device const uint *tile_valid_rows,
    device const uint *tile_assign,
    device const uint *total_tiles,
    device const bfloat *route_scores,
    device const uchar *d_codes,
    device const uchar *d_high,
    device const bfloat *d_scales,
    device const bfloat *d_biases,
    device bfloat *expert_output,
    constant MoeNaxGemmParams &p,
    threadgroup bfloat *Ws,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  static_assert(WBM == 32u || WBM == 64u, "WBM must be 32 or 64");
  constexpr uint kBK = 64u;
  constexpr uint kBKP = 72u;
  constexpr uint kOutColsPerTg = 64u;
  constexpr uint kSM = WBM / 2u;
  constexpr uint kTM = kSM / 16u;

  const uint n_cols = (p.n + kOutColsPerTg - 1u) / kOutColsPerTg;
  const bool use_gx32 = (p.max_tiles >> 31u) != 0u;
  const uint m_tile = use_gx32 ? ((tg.y / n_cols) * 32u + tg.x) : tg.y;
  const uint col_tile = use_gx32 ? (tg.y % n_cols) : tg.x;
  const uint tg_n0 = col_tile * kOutColsPerTg;
  if (m_tile >= total_tiles[1] || col_tile >= n_cols || tg_n0 >= p.n) {
    return;
  }
  const uint valid_rows = tile_valid_rows[m_tile];
  if (valid_rows == 0u) {
    return;
  }
  const uint packed = tile_expert[m_tile];
  const uint expert = packed & 0xFFFFu;
  const uint rb = (packed >> 16u) * 8u;

  const uint sg_m = sg >> 1u;
  const uint sg_n = sg & 1u;
  const bool compact32 = (WBM == 64u) && (valid_rows <= 32u);
  const uint m_off = sg_m * (compact32 ? 16u : kSM);
  const bool sg_active = (m_off < valid_rows);

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
  const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;

  ulong a_off[kTM][2];
  bool a_ok[kTM][2];
  #pragma clang loop unroll(full)
  for (uint mm = 0u; mm < kTM; ++mm) {
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 2u; ++h) {
      const uint rm = m_off + mm * 16u + fm + h * 8u;
      a_ok[mm][h] = (mm == 0u || !compact32) && (rm < valid_rows);
      a_off[mm][h] = a_ok[mm][h] ? (ulong(rb + rm) * p.k + fn) : 0ul;
    }
  }

  vec<float, 8> D[kTM][2];
  #pragma clang loop unroll(full)
  for (uint mm = 0u; mm < kTM; ++mm) {
    D[mm][0] = vec<float, 8>(0.0f);
    D[mm][1] = vec<float, 8>(0.0f);
  }

  const uint w_tile_row = tid >> 1u;
  const uint w_col_sub = (tid & 1u) * 32u;
  const uint out_col = tg_n0 + w_tile_row;
  const bool w_row_live = (out_col < p.n);
  const ulong expert_row = ulong(expert) * p.n + out_col;
  threadgroup vec<bfloat, 8> *w_dst8 =
      reinterpret_cast<threadgroup vec<bfloat, 8> *>(Ws + w_tile_row * kBKP + w_col_sub);

  if (!moe_has_apple10_nax_layout()) {
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> gemm_op;
    auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c0 = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    auto ct_c1 = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < 16u; ++i) {
      ct_c0[i] = 0.0f;
      ct_c1[i] = 0.0f;
    }
    for (uint k0 = 0u; k0 < p.k; k0 += kBK) {
      const MoeAffineRaw32 raw = moe_nax_fetch_affine_32<Bits, GroupSize>(
          d_codes, d_high, d_scales, d_biases, expert_row, p.padded_k,
          k0 + w_col_sub, w_row_live);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      moe_nax_unpack_affine_32<Bits>(raw, w_dst8);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg_active) {
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < kBK; kk += 16u) {
          const threadgroup bfloat *ws_sub = Ws + (sg_n * 32u) * kBKP + kk;
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 16u; ++i) {
            const auto ib = ct_b.get_multidimensional_index(i);
            ct_b[i] = ws_sub[uint(ib[1]) * kBKP + uint(ib[0])];
          }
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 8u; ++i) {
            const auto ia = ct_a.get_multidimensional_index(i);
            const uint rm = m_off + uint(ia[1]);
            ct_a[i] = (rm < valid_rows)
                ? mid_bf16[ulong(rb + rm) * p.k + k0 + kk + uint(ia[0])]
                : bfloat(0.0f);
          }
          gemm_op.run(ct_a, ct_b, ct_c0);
          if (kTM > 1u && !compact32 && m_off + 16u < valid_rows) {
            #pragma clang loop unroll(full)
            for (ushort i = 0u; i < 8u; ++i) {
              const auto ia = ct_a.get_multidimensional_index(i);
              const uint rm = m_off + 16u + uint(ia[1]);
              ct_a[i] = (rm < valid_rows)
                  ? mid_bf16[ulong(rb + rm) * p.k + k0 + kk + uint(ia[0])]
                  : bfloat(0.0f);
            }
            gemm_op.run(ct_a, ct_b, ct_c1);
          }
        }
      }
    }
    if (sg_active) {
      const bool qwen4_round = (p.top_k & 0x80000000u) != 0u;
      #pragma clang loop unroll(full)
      for (uint mm = 0u; mm < kTM; ++mm) {
        if ((mm == 0u || !compact32) && (m_off + mm * 16u < valid_rows)) {
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 16u; ++i) {
            if (ct_c0.is_valid_element(i)) {
              const auto idx = ct_c0.get_multidimensional_index(i);
              const uint col = tg_n0 + sg_n * 32u + uint(idx[0]);
              const uint rm = m_off + mm * 16u + uint(idx[1]);
              if (rm < valid_rows && col < p.n) {
                const uint assign = tile_assign[rb + rm];
                const float score = float(route_scores[assign]);
                const float val = (mm == 0u) ? ct_c0[i] : ct_c1[i];
                expert_output[ulong(assign) * p.n + col] =
                    moe_nax_scale_down_elem(val, score, qwen4_round);
              }
            }
          }
        }
      }
    }
    return;
  }

  const threadgroup bfloat *ws_sg = Ws + (sg_n * 32u + fm) * kBKP + fn;

  for (uint k0 = 0u; k0 < p.k; k0 += kBK) {
    const MoeAffineRaw32 raw = moe_nax_fetch_affine_32<Bits, GroupSize>(
        d_codes, d_high, d_scales, d_biases, expert_row, p.padded_k,
        k0 + w_col_sub, w_row_live);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    moe_nax_unpack_affine_32<Bits>(raw, w_dst8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
      #pragma clang loop unroll(disable)
      for (uint kk = 0u; kk < kBK; kk += 32u) {
        vec<bfloat, 8> b00, b01, b10, b11;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
          const bfloat4 vb0 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 0u);
          const bfloat4 vb1 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 16u);
          const bfloat4 vb2 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 0u);
          const bfloat4 vb3 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 16u);
          #pragma clang loop unroll(full)
          for (uint c = 0u; c < 4u; ++c) {
            b00[r * 4u + c] = vb0[c]; b01[r * 4u + c] = vb1[c];
            b10[r * 4u + c] = vb2[c]; b11[r * 4u + c] = vb3[c];
          }
        }
        #pragma clang loop unroll(full)
        for (uint mm = 0u; mm < kTM; ++mm) {
          if ((mm == 0u || !compact32) && (m_off + mm * 16u < valid_rows)) {
            vec<bfloat, 8> a0, a1;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
              const bfloat4 va0 = a_ok[mm][r]
                  ? *reinterpret_cast<device const bfloat4 *>(mid_bf16 + a_off[mm][r] + k0 + kk + 0u)
                  : bfloat4(bfloat(0.0f));
              const bfloat4 va1 = a_ok[mm][r]
                  ? *reinterpret_cast<device const bfloat4 *>(mid_bf16 + a_off[mm][r] + k0 + kk + 16u)
                  : bfloat4(bfloat(0.0f));
              #pragma clang loop unroll(full)
              for (uint c = 0u; c < 4u; ++c) {
                a0[r * 4u + c] = va0[c];
                a1[r * 4u + c] = va1[c];
              }
            }
            moe_nax_mma_16x32x16(D[mm][0], D[mm][1], a0, b00, b10);
            moe_nax_mma_16x32x16(D[mm][0], D[mm][1], a1, b01, b11);
          }
        }
      }
    }
  }

  if (sg_active) {
    const bool qwen4_round = (p.top_k & 0x80000000u) != 0u;
    #pragma clang loop unroll(full)
    for (uint mm = 0u; mm < kTM; ++mm) {
      if ((mm == 0u || !compact32) && (m_off + mm * 16u < valid_rows)) {
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 2u; ++h) {
          const uint rm = m_off + mm * 16u + fm + h * 8u;
          if (rm < valid_rows) {
            const uint assign = tile_assign[rb + rm];
            const float score = float(route_scores[assign]);
            #pragma clang loop unroll(full)
            for (uint nn = 0u; nn < 2u; ++nn) {
              const uint col = tg_n0 + sg_n * 32u + nn * 16u + fn;
              if (col < p.n) {
                const uint e = h * 4u;
                const bfloat4 out_v = bfloat4(
                    moe_nax_scale_down_elem(D[mm][nn][e + 0u], score, qwen4_round),
                    moe_nax_scale_down_elem(D[mm][nn][e + 1u], score, qwen4_round),
                    moe_nax_scale_down_elem(D[mm][nn][e + 2u], score, qwen4_round),
                    moe_nax_scale_down_elem(D[mm][nn][e + 3u], score, qwen4_round));
                *reinterpret_cast<device bfloat4 *>(
                    expert_output + ulong(assign) * p.n + col) = out_v;
              }
            }
          }
        }
      }
    }
  }
}

template <uint Bits, uint GroupSize>
inline bfloat moe_nax_decode_affine_elem(
    device const uchar *codes,
    device const uchar *high,
    device const bfloat *scales,
    device const bfloat *biases,
    ulong expert_row,
    uint padded_k,
    uint k_elem,
    bool row_live) {
  if (!row_live) {
    return bfloat(0.0f);
  }
  const ulong sb_idx =
      expert_row * ulong(padded_k / GroupSize) + ulong(k_elem / GroupSize);
  const float sc = float(scales[sb_idx]);
  const float bi = float(biases[sb_idx]);
  uint q = 0u;
  if constexpr (Bits == 4u) {
    const uchar b = codes[expert_row * ulong(padded_k >> 1u) + ulong(k_elem >> 1u)];
    q = (uint(b) >> ((k_elem & 1u) * 4u)) & 15u;
  } else if constexpr (Bits == 8u) {
    q = uint(codes[expert_row * ulong(padded_k) + ulong(k_elem)]);
  } else if constexpr (Bits == 6u) {
    const uchar b = codes[expert_row * ulong(padded_k >> 1u) + ulong(k_elem >> 1u)];
    const uchar h = high[expert_row * ulong(padded_k >> 2u) + ulong(k_elem >> 2u)];
    q = ((uint(b) >> ((k_elem & 1u) * 4u)) & 15u) |
        (((uint(h) >> ((k_elem & 3u) * 2u)) & 3u) << 4u);
  } else if constexpr (Bits == 5u) {
    const uchar b = codes[expert_row * ulong(padded_k >> 1u) + ulong(k_elem >> 1u)];
    const uchar h = high[expert_row * ulong(padded_k >> 3u) + ulong(k_elem >> 3u)];
    q = ((uint(b) >> ((k_elem & 1u) * 4u)) & 15u) |
        (((uint(h) >> (k_elem & 7u)) & 1u) << 4u);
  } else {
    const uchar b = codes[expert_row * ulong(padded_k >> 2u) + ulong(k_elem >> 2u)];
    const uchar h = high[expert_row * ulong(padded_k >> 3u) + ulong(k_elem >> 3u)];
    q = ((uint(b) >> ((k_elem & 3u) * 2u)) & 3u) |
        (((uint(h) >> (k_elem & 7u)) & 1u) << 2u);
  }
  return bfloat(fma(sc, float(q), bi));
}

template <uint Bits>
inline bfloat4 moe_nax_unpack_affine_q4_linear(
    device const uchar *codes,
    device const uchar *high,
    ulong expert_row,
    uint padded_k,
    uint k_elem,
    bool row_live,
    float sc,
    float bi) {
  if (!row_live) {
    return bfloat4(bfloat(0.0f));
  }
  bfloat4 out;
  if constexpr (Bits == 4u) {
    const ushort pk = *reinterpret_cast<device const ushort *>(
        codes + expert_row * ulong(padded_k >> 1u) + ulong(k_elem >> 1u));
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      out[j] = bfloat(fma(sc, float((uint(pk) >> (j * 4u)) & 15u), bi));
    }
  } else if constexpr (Bits == 8u) {
    const uchar4 pk = *reinterpret_cast<device const uchar4 *>(
        codes + expert_row * ulong(padded_k) + ulong(k_elem));
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      out[j] = bfloat(fma(sc, float(pk[j]), bi));
    }
  } else if constexpr (Bits == 6u) {
    const ushort lo = *reinterpret_cast<device const ushort *>(
        codes + expert_row * ulong(padded_k >> 1u) + ulong(k_elem >> 1u));
    const uchar hi = high[expert_row * ulong(padded_k >> 2u) + ulong(k_elem >> 2u)];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      const uint q = ((uint(lo) >> (j * 4u)) & 15u) |
                     (((uint(hi) >> (j * 2u)) & 3u) << 4u);
      out[j] = bfloat(fma(sc, float(q), bi));
    }
  } else if constexpr (Bits == 5u) {
    const ushort lo = *reinterpret_cast<device const ushort *>(
        codes + expert_row * ulong(padded_k >> 1u) + ulong(k_elem >> 1u));
    const uchar hb = high[expert_row * ulong(padded_k >> 3u) + ulong(k_elem >> 3u)];
    const uint h4 = (uint(hb) >> (k_elem & 4u)) & 15u;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      const uint q = ((uint(lo) >> (j * 4u)) & 15u) | (((h4 >> j) & 1u) << 4u);
      out[j] = bfloat(fma(sc, float(q), bi));
    }
  } else {
    const uchar lo = codes[expert_row * ulong(padded_k >> 2u) + ulong(k_elem >> 2u)];
    const uchar hb = high[expert_row * ulong(padded_k >> 3u) + ulong(k_elem >> 3u)];
    const uint h4 = (uint(hb) >> (k_elem & 4u)) & 15u;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      const uint q = ((uint(lo) >> (j * 2u)) & 3u) | (((h4 >> j) & 1u) << 2u);
      out[j] = bfloat(fma(sc, float(q), bi));
    }
  }
  return out;
}

// WP3.1: Compact Ws-Staged 2-Pass (BM=64, BN_out=64, BK=64) Direct-L1-X MoE Affine SwiGLU
// 4 SGs = 128 threads (WM=2, WN=2), SRAM = 9,216 B Ws + 256 B tg_tok = 9,472 B (9.25 KiB <= 10.0 KiB!), 0 spills!
template <uint Bits, uint GroupSize>
inline void moe_affine_nax_swiglu_bm64_out64_impl(
    device const bfloat *norm,
    device const uint *tile_assign,
    device const uint *tile_expert,
    device const uint *tile_valid_rows,
    device const uint *total_tiles,
    device const uchar *g_codes,
    device const uchar *g_high,
    device const bfloat *g_scales,
    device const bfloat *g_biases,
    device const uchar *u_codes,
    device const uchar *u_high,
    device const bfloat *u_scales,
    device const bfloat *u_biases,
    device bfloat *mid_bf16,
    constant MoeNaxGemmParams &p,
    threadgroup MoeOut64TgStorage &tg_mem,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint kBK = 64u;
  constexpr uint kBKP = 72u;
  constexpr uint kOutColsPerTg = 32u;

  const uint n_cols = (p.n + kOutColsPerTg - 1u) / kOutColsPerTg;
  const bool use_gx32 = (p.max_tiles >> 31u) != 0u;
  const uint m_tile = use_gx32 ? ((tg.y / n_cols) * 32u + tg.x) : tg.y;
  const uint col_tile = use_gx32 ? (tg.y % n_cols) : tg.x;
  const uint tg_n0 = col_tile * kOutColsPerTg;
  if (m_tile >= total_tiles[1] || col_tile >= n_cols || tg_n0 >= p.n) {
    return;
  }
  const uint valid_rows = tile_valid_rows[m_tile];
  if (valid_rows == 0u) {
    return;
  }
  const uint packed = tile_expert[m_tile];
  const uint expert = packed & 0xFFFFu;
  const uint rb = (packed >> 16u) * 8u;

  if (tid < 64u) {
    uint tok = 0xFFFFFFFFu;
    if (tid < valid_rows) {
      const uint assign = tile_assign[rb + tid];
      if (assign != 0xFFFFFFFFu) {
        tok = moe_source_token(assign, p);
      }
    }
    tg_mem.tg_tok[tid] = tok;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint sg_m = sg >> 1u;
  const uint sg_n = sg & 1u;
  const bool compact32 = (valid_rows <= 32u);
  const uint m_off = sg_m * (compact32 ? 16u : 32u);
  const uint col_base = tg_n0 + sg_n * 16u;
  const bool sg_active = (m_off < valid_rows) && (col_base < p.n);

  const uint w_tile_row = tid >> 1u;
  const uint w_col_sub = (tid & 1u) * 32u;
  const bool is_up = ((w_tile_row >> 4u) & 1u) != 0u;
  const uint out_col = tg_n0 + ((w_tile_row >> 5u) * 16u) + (w_tile_row & 15u);
  const bool w_live = (out_col < p.n);
  device const uchar *w_codes = is_up ? u_codes : g_codes;
  device const uchar *w_high = is_up ? u_high : g_high;
  device const bfloat *w_scales = is_up ? u_scales : g_scales;
  device const bfloat *w_biases = is_up ? u_biases : g_biases;
  threadgroup vec<bfloat, 8> *w_dst8 =
      reinterpret_cast<threadgroup vec<bfloat, 8> *>(tg_mem.Ws + w_tile_row * kBKP + w_col_sub);
  const ulong expert_row = ulong(expert) * p.n + out_col;
  const uint k_blocks = p.k / kBK;
  const uint rb_8ceil = (valid_rows + 7u) & ~7u;

  if (!moe_has_apple10_nax_layout()) {
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> gemm_op;
    auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c0 = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    auto ct_c1 = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < 16u; ++i) { ct_c0[i] = 0.0f; ct_c1[i] = 0.0f; }

    for (uint kb = 0u; kb < k_blocks; ++kb) {
      const uint k0 = kb * kBK;
      const MoeAffineRaw32 raw = moe_nax_fetch_affine_32<Bits, GroupSize>(
          w_codes, w_high, w_scales, w_biases, expert_row, p.padded_k, k0 + w_col_sub, w_live);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      moe_nax_unpack_affine_32<Bits>(raw, w_dst8);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg_active) {
        #pragma clang loop unroll(disable)
        for (uint kk = 0u; kk < kBK; kk += 16u) {
          const threadgroup bfloat *ws_sub = tg_mem.Ws + (sg_n * 32u) * kBKP + kk;
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 16u; ++i) {
            const auto ib = ct_b.get_multidimensional_index(i);
            ct_b[i] = ws_sub[uint(ib[1]) * kBKP + uint(ib[0])];
          }
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 8u; ++i) {
            const auto ia = ct_a.get_multidimensional_index(i);
            const uint tok = tg_mem.tg_tok[m_off + uint(ia[1])];
            ct_a[i] = (tok != 0xFFFFFFFFu) ? norm[ulong(tok) * p.k + k0 + kk + uint(ia[0])] : bfloat(0.0f);
          }
          gemm_op.run(ct_a, ct_b, ct_c0);
          if (!compact32 && m_off + 16u < valid_rows) {
            #pragma clang loop unroll(full)
            for (ushort i = 0u; i < 8u; ++i) {
              const auto ia = ct_a.get_multidimensional_index(i);
              const uint tok = tg_mem.tg_tok[m_off + 16u + uint(ia[1])];
              ct_a[i] = (tok != 0xFFFFFFFFu) ? norm[ulong(tok) * p.k + k0 + kk + uint(ia[0])] : bfloat(0.0f);
            }
            gemm_op.run(ct_a, ct_b, ct_c1);
          }
        }
      }
    }

    if (sg_active) {
      #pragma clang loop unroll(full)
      for (uint mm = 0u; mm < 2u; ++mm) {
        if ((mm == 0u || !compact32) && (m_off + mm * 16u < valid_rows)) {
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 16u; ++i) {
            const auto idx_g = ct_c0.get_multidimensional_index(i);
            const uint c_g = uint(idx_g[0]);
            const uint r_g = uint(idx_g[1]);
            if (c_g < 16u) {
              const uint col = col_base + c_g;
              const uint rm = m_off + mm * 16u + r_g;
              if (col < p.n && rm < valid_rows) {
                float gv = (mm == 0u) ? ct_c0[i] : ct_c1[i];
                float uv = 0.0f;
                #pragma clang loop unroll(full)
                for (ushort j = 0u; j < 16u; ++j) {
                  const auto idx_u = ct_c0.get_multidimensional_index(j);
                  if (uint(idx_u[0]) == c_g + 16u && uint(idx_u[1]) == r_g) {
                    uv = (mm == 0u) ? ct_c0[j] : ct_c1[j];
                  }
                }
                mid_bf16[ulong(rb + rm) * p.n + col] =
                    bfloat(nax_silu_f32(float(bfloat(gv))) * float(bfloat(uv)));
              } else if (col < p.n && rm < rb_8ceil) {
                mid_bf16[ulong(rb + rm) * p.n + col] = bfloat(0.0f);
              }
            }
          }
        }
      }
    }
    return;
  }

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
  const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
  const threadgroup bfloat *ws_sg = tg_mem.Ws + (sg_n * 32u + fm) * kBKP + fn;

  uint a_tok[2][2];
  #pragma clang loop unroll(full)
  for (uint mm = 0u; mm < 2u; ++mm) {
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 2u; ++h) {
      const uint rm = m_off + mm * 16u + fm + h * 8u;
      a_tok[mm][h] = (mm == 0u || !compact32) ? tg_mem.tg_tok[rm] : 0xFFFFFFFFu;
    }
  }

  vec<float, 8> D00 = vec<float, 8>(0.0f), D01 = vec<float, 8>(0.0f);
  vec<float, 8> D10 = vec<float, 8>(0.0f), D11 = vec<float, 8>(0.0f);

  MoeAffineRaw32 raw = moe_nax_fetch_affine_32<Bits, GroupSize>(
      w_codes, w_high, w_scales, w_biases, expert_row, p.padded_k, w_col_sub, w_live);

  for (uint kb = 0u; kb < k_blocks; ++kb) {
    const uint k0 = kb * kBK;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    moe_nax_unpack_affine_32<Bits>(raw, w_dst8);
    if (kb + 1u < k_blocks) {
      raw = moe_nax_fetch_affine_32<Bits, GroupSize>(
          w_codes, w_high, w_scales, w_biases, expert_row, p.padded_k,
          (kb + 1u) * kBK + w_col_sub, w_live);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
      #pragma clang loop unroll(disable)
      for (uint kk = 0u; kk < kBK; kk += 32u) {
        vec<bfloat, 8> b00, b01, b10, b11;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
          const bfloat4 vb0 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 0u);
          const bfloat4 vb1 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 16u);
          const bfloat4 vb2 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 0u);
          const bfloat4 vb3 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 16u);
          #pragma clang loop unroll(full)
          for (uint c = 0u; c < 4u; ++c) {
            b00[r * 4u + c] = vb0[c]; b01[r * 4u + c] = vb1[c];
            b10[r * 4u + c] = vb2[c]; b11[r * 4u + c] = vb3[c];
          }
        }
        {
          vec<bfloat, 8> a0, a1;
          #pragma clang loop unroll(full)
          for (uint r = 0u; r < 2u; ++r) {
            const uint tok = a_tok[0][r];
            const bfloat4 va0 = (tok != 0xFFFFFFFFu)
                ? *reinterpret_cast<device const bfloat4 *>(norm + ulong(tok) * p.k + k0 + kk + fn)
                : bfloat4(bfloat(0.0f));
            const bfloat4 va1 = (tok != 0xFFFFFFFFu)
                ? *reinterpret_cast<device const bfloat4 *>(norm + ulong(tok) * p.k + k0 + kk + 16u + fn)
                : bfloat4(bfloat(0.0f));
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) { a0[r * 4u + c] = va0[c]; a1[r * 4u + c] = va1[c]; }
          }
          moe_nax_mma_16x32x16(D00, D01, a0, b00, b10);
          moe_nax_mma_16x32x16(D00, D01, a1, b01, b11);
        }
        if (!compact32 && (m_off + 16u < valid_rows)) {
          vec<bfloat, 8> a0, a1;
          #pragma clang loop unroll(full)
          for (uint r = 0u; r < 2u; ++r) {
            const uint tok = a_tok[1][r];
            const bfloat4 va0 = (tok != 0xFFFFFFFFu)
                ? *reinterpret_cast<device const bfloat4 *>(norm + ulong(tok) * p.k + k0 + kk + fn)
                : bfloat4(bfloat(0.0f));
            const bfloat4 va1 = (tok != 0xFFFFFFFFu)
                ? *reinterpret_cast<device const bfloat4 *>(norm + ulong(tok) * p.k + k0 + kk + 16u + fn)
                : bfloat4(bfloat(0.0f));
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) { a0[r * 4u + c] = va0[c]; a1[r * 4u + c] = va1[c]; }
          }
          moe_nax_mma_16x32x16(D10, D11, a0, b00, b10);
          moe_nax_mma_16x32x16(D10, D11, a1, b01, b11);
        }
      }
    }
  }

  if (sg_active && col_base + fn < p.n) {
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 2u; ++h) {
      const uint e = h * 4u;
      const uint rm0 = m_off + fm + h * 8u;
      if (rm0 < valid_rows) {
        bfloat4 ov;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j)
          ov[j] = bfloat(nax_silu_f32(float(bfloat(D00[e + j]))) * float(bfloat(D01[e + j])));
        *reinterpret_cast<device bfloat4 *>(mid_bf16 + ulong(rb + rm0) * p.n + col_base + fn) = ov;
      } else if (rm0 < rb_8ceil) {
        *reinterpret_cast<device bfloat4 *>(mid_bf16 + ulong(rb + rm0) * p.n + col_base + fn) = bfloat4(bfloat(0.0f));
      }
      if (!compact32 && (m_off + 16u < valid_rows)) {
        const uint rm1 = m_off + 16u + fm + h * 8u;
        if (rm1 < valid_rows) {
          bfloat4 ov;
          #pragma clang loop unroll(full)
          for (uint j = 0u; j < 4u; ++j)
            ov[j] = bfloat(nax_silu_f32(float(bfloat(D10[e + j]))) * float(bfloat(D11[e + j])));
          *reinterpret_cast<device bfloat4 *>(mid_bf16 + ulong(rb + rm1) * p.n + col_base + fn) = ov;
        } else if (rm1 < rb_8ceil) {
          *reinterpret_cast<device bfloat4 *>(mid_bf16 + ulong(rb + rm1) * p.n + col_base + fn) = bfloat4(bfloat(0.0f));
        }
      }
    }
  }
}

#define OMLX_M5_MOE_AFFINE_NO_HIGH(BITS, GS)                                   \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void omlx_m5_moe_affine_nax_swiglu_q##BITS##_g##GS##_bm64_out64_sk1(  \
      device const bfloat *norm [[buffer(0)]],                                 \
      device const uint *tile_assign [[buffer(1)]],                            \
      device const uint *tile_expert [[buffer(2)]],                            \
      device const uint *tile_valid_rows [[buffer(3)]],                        \
      device const uint *total_tiles [[buffer(4)]],                            \
      device const uchar *g_codes [[buffer(5)]],                               \
      device const bfloat *g_scales [[buffer(6)]],                             \
      device const bfloat *g_biases [[buffer(7)]],                             \
      device const uchar *u_codes [[buffer(8)]],                               \
      device const bfloat *u_scales [[buffer(9)]],                             \
      device const bfloat *u_biases [[buffer(10)]],                            \
      device bfloat *mid_bf16 [[buffer(11)]],                                  \
      constant MoeNaxGemmParams &p [[buffer(12)]],                             \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup MoeOut64TgStorage tg_mem;                                      \
    moe_affine_nax_swiglu_bm64_out64_impl<BITS, GS>(                           \
        norm, tile_assign, tile_expert, tile_valid_rows, total_tiles, g_codes, \
        nullptr, g_scales, g_biases, u_codes, nullptr, u_scales, u_biases,     \
        mid_bf16, p, tg_mem, tid, lane, sg, tg);                               \
  }                                                                            \
  kernel void omlx_m5_moe_affine_nax_swiglu_q##BITS##_g##GS##_n16_sk4(         \
      device const bfloat *x_bf16 [[buffer(0)]],                               \
      device const float *xsum [[buffer(1)]],                                  \
      device const uint *tile_expert [[buffer(2)]],                            \
      device const uint *tile_valid_rows [[buffer(3)]],                        \
      device const uint *total_tiles [[buffer(4)]],                            \
      device const uchar *g_codes [[buffer(5)]],                               \
      device const bfloat *g_scales [[buffer(6)]],                             \
      device const bfloat *g_biases [[buffer(7)]],                             \
      device const uchar *u_codes [[buffer(8)]],                               \
      device const bfloat *u_scales [[buffer(9)]],                             \
      device const bfloat *u_biases [[buffer(10)]],                            \
      device bfloat *mid_bf16 [[buffer(11)]],                                  \
      constant MoeNaxGemmParams &p [[buffer(12)]],                             \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup float parts[3u * 16u * 32u];                                   \
    moe_affine_nax_swiglu_n16_sk4_impl<BITS, GS, 1u>(                          \
        x_bf16, xsum, tile_expert, tile_valid_rows, total_tiles, g_codes,      \
        nullptr, g_scales, g_biases, u_codes, nullptr, u_scales, u_biases,     \
        mid_bf16, p, parts, nullptr, lane, sg, tg);                            \
  }                                                                            \
  kernel void omlx_m5_moe_affine_nax_swiglu_q##BITS##_g##GS##_n16_sk4_nsg2(    \
      device const bfloat *x_bf16 [[buffer(0)]],                               \
      device const float *xsum [[buffer(1)]],                                  \
      device const uint *tile_expert [[buffer(2)]],                            \
      device const uint *tile_valid_rows [[buffer(3)]],                        \
      device const uint *total_tiles [[buffer(4)]],                            \
      device const uchar *g_codes [[buffer(5)]],                               \
      device const bfloat *g_scales [[buffer(6)]],                             \
      device const bfloat *g_biases [[buffer(7)]],                             \
      device const uchar *u_codes [[buffer(8)]],                               \
      device const bfloat *u_scales [[buffer(9)]],                             \
      device const bfloat *u_biases [[buffer(10)]],                            \
      device bfloat *mid_bf16 [[buffer(11)]],                                  \
      constant MoeNaxGemmParams &p [[buffer(12)]],                             \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup float parts[2u * 3u * 16u * 32u];                              \
    moe_affine_nax_swiglu_n16_sk4_impl<BITS, GS, 2u>(                          \
        x_bf16, xsum, tile_expert, tile_valid_rows, total_tiles, g_codes,      \
        nullptr, g_scales, g_biases, u_codes, nullptr, u_scales, u_biases,     \
        mid_bf16, p, parts, nullptr, lane, sg, tg);                            \
  }                                                                            \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void omlx_m5_moe_affine_nax_swiglu_q##BITS##_g##GS##_bm32_bn64_sk1(   \
      device const bfloat *norm [[buffer(0)]],                                 \
      device const uint *tile_assign [[buffer(1)]],                            \
      device const uint *tile_expert [[buffer(2)]],                            \
      device const uint *tile_valid_rows [[buffer(3)]],                        \
      device const uint *total_tiles [[buffer(4)]],                            \
      device const uchar *g_codes [[buffer(5)]],                               \
      device const bfloat *g_scales [[buffer(6)]],                             \
      device const bfloat *g_biases [[buffer(7)]],                             \
      device const uchar *u_codes [[buffer(8)]],                               \
      device const bfloat *u_scales [[buffer(9)]],                             \
      device const bfloat *u_biases [[buffer(10)]],                            \
      device bfloat *mid_bf16 [[buffer(11)]],                                  \
      constant MoeNaxGemmParams &p [[buffer(12)]],                             \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    alignas(16) threadgroup bfloat Ws[64u * 72u];                              \
    threadgroup uint tg_tok[32u];                                              \
    moe_affine_nax_swiglu_wide_sk1_impl<BITS, GS, 32u>(                        \
        norm, tile_assign, tile_expert, tile_valid_rows, total_tiles, g_codes, \
        nullptr, g_scales, g_biases, u_codes, nullptr, u_scales, u_biases,     \
        mid_bf16, p, Ws, tg_tok, tid, lane, sg, tg);                           \
  }                                                                            \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void omlx_m5_moe_affine_nax_swiglu_q##BITS##_g##GS##_bm64_bn64_sk1(   \
      device const bfloat *norm [[buffer(0)]],                                 \
      device const uint *tile_assign [[buffer(1)]],                            \
      device const uint *tile_expert [[buffer(2)]],                            \
      device const uint *tile_valid_rows [[buffer(3)]],                        \
      device const uint *total_tiles [[buffer(4)]],                            \
      device const uchar *g_codes [[buffer(5)]],                               \
      device const bfloat *g_scales [[buffer(6)]],                             \
      device const bfloat *g_biases [[buffer(7)]],                             \
      device const uchar *u_codes [[buffer(8)]],                               \
      device const bfloat *u_scales [[buffer(9)]],                             \
      device const bfloat *u_biases [[buffer(10)]],                            \
      device bfloat *mid_bf16 [[buffer(11)]],                                  \
      constant MoeNaxGemmParams &p [[buffer(12)]],                             \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    alignas(16) threadgroup bfloat Ws[64u * 72u];                              \
    threadgroup uint tg_tok[64u];                                              \
    moe_affine_nax_swiglu_wide_sk1_impl<BITS, GS, 64u>(                        \
        norm, tile_assign, tile_expert, tile_valid_rows, total_tiles, g_codes, \
        nullptr, g_scales, g_biases, u_codes, nullptr, u_scales, u_biases,     \
        mid_bf16, p, Ws, tg_tok, tid, lane, sg, tg);                           \
  }                                                                            \
  kernel void omlx_m5_moe_affine_nax_down_scatter_q##BITS##_g##GS##_n16_sk2(   \
      device const bfloat *mid_bf16 [[buffer(0)]],                             \
      device const float *mid_xsum [[buffer(1)]],                              \
      device const uint *tile_expert [[buffer(2)]],                            \
      device const uint *tile_valid_rows [[buffer(3)]],                        \
      device const uint *tile_assign [[buffer(4)]],                            \
      device const uint *total_tiles [[buffer(5)]],                            \
      device const bfloat *route_scores [[buffer(6)]],                         \
      device const uchar *d_codes [[buffer(7)]],                               \
      device const bfloat *d_scales [[buffer(8)]],                             \
      device const bfloat *d_biases [[buffer(9)]],                             \
      device bfloat *expert_output [[buffer(10)]],                             \
      constant MoeNaxGemmParams &p [[buffer(11)]],                             \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup float parts[1u * 8u * 32u];                                    \
    moe_affine_nax_down_scatter_n16_sk2_impl<BITS, GS, 1u>(                    \
        mid_bf16, mid_xsum, tile_expert, tile_valid_rows, tile_assign,         \
        total_tiles, route_scores, d_codes, nullptr, d_scales, d_biases,       \
        expert_output, p, parts, nullptr, lane, sg, tg);                       \
  }                                                                            \
  kernel void omlx_m5_moe_affine_nax_down_scatter_q##BITS##_g##GS##_n16_sk2_nsg2(\
      device const bfloat *mid_bf16 [[buffer(0)]],                             \
      device const float *mid_xsum [[buffer(1)]],                              \
      device const uint *tile_expert [[buffer(2)]],                            \
      device const uint *tile_valid_rows [[buffer(3)]],                        \
      device const uint *tile_assign [[buffer(4)]],                            \
      device const uint *total_tiles [[buffer(5)]],                            \
      device const bfloat *route_scores [[buffer(6)]],                         \
      device const uchar *d_codes [[buffer(7)]],                               \
      device const bfloat *d_scales [[buffer(8)]],                             \
      device const bfloat *d_biases [[buffer(9)]],                             \
      device bfloat *expert_output [[buffer(10)]],                             \
      constant MoeNaxGemmParams &p [[buffer(11)]],                             \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup float parts[2u * 1u * 8u * 32u];                               \
    moe_affine_nax_down_scatter_n16_sk2_impl<BITS, GS, 2u>(                    \
        mid_bf16, mid_xsum, tile_expert, tile_valid_rows, tile_assign,         \
        total_tiles, route_scores, d_codes, nullptr, d_scales, d_biases,       \
        expert_output, p, parts, nullptr, lane, sg, tg);                       \
  }                                                                            \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void omlx_m5_moe_affine_nax_down_scatter_q##BITS##_g##GS##_bm32_bn64_sk1(\
      device const bfloat *mid_bf16 [[buffer(0)]],                             \
      device const uint *tile_expert [[buffer(1)]],                            \
      device const uint *tile_valid_rows [[buffer(2)]],                        \
      device const uint *tile_assign [[buffer(3)]],                            \
      device const uint *total_tiles [[buffer(4)]],                            \
      device const bfloat *route_scores [[buffer(5)]],                         \
      device const uchar *d_codes [[buffer(6)]],                               \
      device const bfloat *d_scales [[buffer(7)]],                             \
      device const bfloat *d_biases [[buffer(8)]],                             \
      device bfloat *expert_output [[buffer(9)]],                              \
      constant MoeNaxGemmParams &p [[buffer(10)]],                             \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    alignas(16) threadgroup bfloat Ws[64u * 72u];                              \
    moe_affine_nax_down_scatter_wide_sk1_impl<BITS, GS, 32u>(                  \
        mid_bf16, tile_expert, tile_valid_rows, tile_assign, total_tiles,      \
        route_scores, d_codes, nullptr, d_scales, d_biases, expert_output, p,  \
        Ws, tid, lane, sg, tg);                                                \
  }                                                                            \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void omlx_m5_moe_affine_nax_down_scatter_q##BITS##_g##GS##_bm64_bn64_sk1(\
      device const bfloat *mid_bf16 [[buffer(0)]],                             \
      device const uint *tile_expert [[buffer(1)]],                            \
      device const uint *tile_valid_rows [[buffer(2)]],                        \
      device const uint *tile_assign [[buffer(3)]],                            \
      device const uint *total_tiles [[buffer(4)]],                            \
      device const bfloat *route_scores [[buffer(5)]],                         \
      device const uchar *d_codes [[buffer(6)]],                               \
      device const bfloat *d_scales [[buffer(7)]],                             \
      device const bfloat *d_biases [[buffer(8)]],                             \
      device bfloat *expert_output [[buffer(9)]],                              \
      constant MoeNaxGemmParams &p [[buffer(10)]],                             \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    alignas(16) threadgroup bfloat Ws[64u * 72u];                              \
    moe_affine_nax_down_scatter_wide_sk1_impl<BITS, GS, 64u>(                  \
        mid_bf16, tile_expert, tile_valid_rows, tile_assign, total_tiles,      \
        route_scores, d_codes, nullptr, d_scales, d_biases, expert_output, p,  \
        Ws, tid, lane, sg, tg);                                                \
  }

#define OMLX_M5_MOE_AFFINE_WITH_HIGH(BITS, GS)                                 \
  kernel void omlx_m5_moe_affine_nax_swiglu_q##BITS##_g##GS##_n16_sk4(         \
      device const bfloat *x_bf16 [[buffer(0)]],                               \
      device const float *xsum [[buffer(1)]],                                  \
      device const uint *tile_expert [[buffer(2)]],                            \
      device const uint *tile_valid_rows [[buffer(3)]],                        \
      device const uint *total_tiles [[buffer(4)]],                            \
      device const uchar *g_codes [[buffer(5)]],                               \
      device const uchar *g_high [[buffer(6)]],                                \
      device const bfloat *g_scales [[buffer(7)]],                             \
      device const bfloat *g_biases [[buffer(8)]],                             \
      device const uchar *u_codes [[buffer(9)]],                               \
      device const uchar *u_high [[buffer(10)]],                               \
      device const bfloat *u_scales [[buffer(11)]],                            \
      device const bfloat *u_biases [[buffer(12)]],                            \
      device bfloat *mid_bf16 [[buffer(13)]],                                  \
      constant MoeNaxGemmParams &p [[buffer(14)]],                             \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup float parts[3u * 16u * 32u];                                   \
    threadgroup uchar tg_h2[(BITS == 3u || BITS == 5u) ? (4u * 2u * 256u) : 1u]; \
    moe_affine_nax_swiglu_n16_sk4_impl<BITS, GS, 1u>(                          \
        x_bf16, xsum, tile_expert, tile_valid_rows, total_tiles, g_codes,      \
        g_high, g_scales, g_biases, u_codes, u_high, u_scales, u_biases,       \
        mid_bf16, p, parts, tg_h2, lane, sg, tg);                              \
  }                                                                            \
  kernel void omlx_m5_moe_affine_nax_swiglu_q##BITS##_g##GS##_n16_sk4_nsg2(    \
      device const bfloat *x_bf16 [[buffer(0)]],                               \
      device const float *xsum [[buffer(1)]],                                  \
      device const uint *tile_expert [[buffer(2)]],                            \
      device const uint *tile_valid_rows [[buffer(3)]],                        \
      device const uint *total_tiles [[buffer(4)]],                            \
      device const uchar *g_codes [[buffer(5)]],                               \
      device const uchar *g_high [[buffer(6)]],                                \
      device const bfloat *g_scales [[buffer(7)]],                             \
      device const bfloat *g_biases [[buffer(8)]],                             \
      device const uchar *u_codes [[buffer(9)]],                               \
      device const uchar *u_high [[buffer(10)]],                               \
      device const bfloat *u_scales [[buffer(11)]],                            \
      device const bfloat *u_biases [[buffer(12)]],                            \
      device bfloat *mid_bf16 [[buffer(13)]],                                  \
      constant MoeNaxGemmParams &p [[buffer(14)]],                             \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup float parts[2u * 3u * 16u * 32u];                              \
    threadgroup uchar tg_h2[(BITS == 3u || BITS == 5u) ? (8u * 2u * 256u) : 1u]; \
    moe_affine_nax_swiglu_n16_sk4_impl<BITS, GS, 2u>(                          \
        x_bf16, xsum, tile_expert, tile_valid_rows, total_tiles, g_codes,      \
        g_high, g_scales, g_biases, u_codes, u_high, u_scales, u_biases,       \
        mid_bf16, p, parts, tg_h2, lane, sg, tg);                              \
  }                                                                            \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void omlx_m5_moe_affine_nax_swiglu_q##BITS##_g##GS##_bm32_bn64_sk1(   \
      device const bfloat *norm [[buffer(0)]],                                 \
      device const uint *tile_assign [[buffer(1)]],                            \
      device const uint *tile_expert [[buffer(2)]],                            \
      device const uint *tile_valid_rows [[buffer(3)]],                        \
      device const uint *total_tiles [[buffer(4)]],                            \
      device const uchar *g_codes [[buffer(5)]],                               \
      device const uchar *g_high [[buffer(6)]],                                \
      device const bfloat *g_scales [[buffer(7)]],                             \
      device const bfloat *g_biases [[buffer(8)]],                             \
      device const uchar *u_codes [[buffer(9)]],                               \
      device const uchar *u_high [[buffer(10)]],                               \
      device const bfloat *u_scales [[buffer(11)]],                            \
      device const bfloat *u_biases [[buffer(12)]],                            \
      device bfloat *mid_bf16 [[buffer(13)]],                                  \
      constant MoeNaxGemmParams &p [[buffer(14)]],                             \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    alignas(16) threadgroup bfloat Ws[64u * 72u];                              \
    threadgroup uint tg_tok[32u];                                              \
    moe_affine_nax_swiglu_wide_sk1_impl<BITS, GS, 32u>(                        \
        norm, tile_assign, tile_expert, tile_valid_rows, total_tiles, g_codes, \
        g_high, g_scales, g_biases, u_codes, u_high, u_scales, u_biases,       \
        mid_bf16, p, Ws, tg_tok, tid, lane, sg, tg);                           \
  }                                                                            \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void omlx_m5_moe_affine_nax_swiglu_q##BITS##_g##GS##_bm64_out64_sk1(  \
      device const bfloat *norm [[buffer(0)]],                                 \
      device const uint *tile_assign [[buffer(1)]],                            \
      device const uint *tile_expert [[buffer(2)]],                            \
      device const uint *tile_valid_rows [[buffer(3)]],                        \
      device const uint *total_tiles [[buffer(4)]],                            \
      device const uchar *g_codes [[buffer(5)]],                               \
      device const uchar *g_high [[buffer(6)]],                                \
      device const bfloat *g_scales [[buffer(7)]],                             \
      device const bfloat *g_biases [[buffer(8)]],                             \
      device const uchar *u_codes [[buffer(9)]],                               \
      device const uchar *u_high [[buffer(10)]],                               \
      device const bfloat *u_scales [[buffer(11)]],                            \
      device const bfloat *u_biases [[buffer(12)]],                            \
      device bfloat *mid_bf16 [[buffer(13)]],                                  \
      constant MoeNaxGemmParams &p [[buffer(14)]],                             \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup MoeOut64TgStorage tg_mem;                                      \
    moe_affine_nax_swiglu_bm64_out64_impl<BITS, GS>(                           \
        norm, tile_assign, tile_expert, tile_valid_rows, total_tiles, g_codes, \
        g_high, g_scales, g_biases, u_codes, u_high, u_scales, u_biases,       \
        mid_bf16, p, tg_mem, tid, lane, sg, tg);                               \
  }                                                                            \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void omlx_m5_moe_affine_nax_swiglu_q##BITS##_g##GS##_bm64_bn64_sk1(   \
      device const bfloat *norm [[buffer(0)]],                                 \
      device const uint *tile_assign [[buffer(1)]],                            \
      device const uint *tile_expert [[buffer(2)]],                            \
      device const uint *tile_valid_rows [[buffer(3)]],                        \
      device const uint *total_tiles [[buffer(4)]],                            \
      device const uchar *g_codes [[buffer(5)]],                               \
      device const uchar *g_high [[buffer(6)]],                                \
      device const bfloat *g_scales [[buffer(7)]],                             \
      device const bfloat *g_biases [[buffer(8)]],                             \
      device const uchar *u_codes [[buffer(9)]],                               \
      device const uchar *u_high [[buffer(10)]],                               \
      device const bfloat *u_scales [[buffer(11)]],                            \
      device const bfloat *u_biases [[buffer(12)]],                            \
      device bfloat *mid_bf16 [[buffer(13)]],                                  \
      constant MoeNaxGemmParams &p [[buffer(14)]],                             \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    alignas(16) threadgroup bfloat Ws[64u * 72u];                              \
    threadgroup uint tg_tok[64u];                                              \
    moe_affine_nax_swiglu_wide_sk1_impl<BITS, GS, 64u>(                        \
        norm, tile_assign, tile_expert, tile_valid_rows, total_tiles, g_codes, \
        g_high, g_scales, g_biases, u_codes, u_high, u_scales, u_biases,       \
        mid_bf16, p, Ws, tg_tok, tid, lane, sg, tg);                           \
  }                                                                            \
  kernel void omlx_m5_moe_affine_nax_down_scatter_q##BITS##_g##GS##_n16_sk2(   \
      device const bfloat *mid_bf16 [[buffer(0)]],                             \
      device const float *mid_xsum [[buffer(1)]],                              \
      device const uint *tile_expert [[buffer(2)]],                            \
      device const uint *tile_valid_rows [[buffer(3)]],                        \
      device const uint *tile_assign [[buffer(4)]],                            \
      device const uint *total_tiles [[buffer(5)]],                            \
      device const bfloat *route_scores [[buffer(6)]],                         \
      device const uchar *d_codes [[buffer(7)]],                               \
      device const uchar *d_high [[buffer(8)]],                                \
      device const bfloat *d_scales [[buffer(9)]],                             \
      device const bfloat *d_biases [[buffer(10)]],                            \
      device bfloat *expert_output [[buffer(11)]],                             \
      constant MoeNaxGemmParams &p [[buffer(12)]],                             \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup float parts[1u * 8u * 32u];                                    \
    threadgroup uchar tg_h2[(BITS == 3u || BITS == 5u) ? (2u * 256u) : 1u];    \
    moe_affine_nax_down_scatter_n16_sk2_impl<BITS, GS, 1u>(                    \
        mid_bf16, mid_xsum, tile_expert, tile_valid_rows, tile_assign,         \
        total_tiles, route_scores, d_codes, d_high, d_scales, d_biases,        \
        expert_output, p, parts, tg_h2, lane, sg, tg);                         \
  }                                                                            \
  kernel void omlx_m5_moe_affine_nax_down_scatter_q##BITS##_g##GS##_n16_sk2_nsg2(\
      device const bfloat *mid_bf16 [[buffer(0)]],                             \
      device const float *mid_xsum [[buffer(1)]],                              \
      device const uint *tile_expert [[buffer(2)]],                            \
      device const uint *tile_valid_rows [[buffer(3)]],                        \
      device const uint *tile_assign [[buffer(4)]],                            \
      device const uint *total_tiles [[buffer(5)]],                            \
      device const bfloat *route_scores [[buffer(6)]],                         \
      device const uchar *d_codes [[buffer(7)]],                               \
      device const uchar *d_high [[buffer(8)]],                                \
      device const bfloat *d_scales [[buffer(9)]],                             \
      device const bfloat *d_biases [[buffer(10)]],                            \
      device bfloat *expert_output [[buffer(11)]],                             \
      constant MoeNaxGemmParams &p [[buffer(12)]],                             \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup float parts[2u * 1u * 8u * 32u];                               \
    threadgroup uchar tg_h2[(BITS == 3u || BITS == 5u) ? (4u * 256u) : 1u];    \
    moe_affine_nax_down_scatter_n16_sk2_impl<BITS, GS, 2u>(                    \
        mid_bf16, mid_xsum, tile_expert, tile_valid_rows, tile_assign,         \
        total_tiles, route_scores, d_codes, d_high, d_scales, d_biases,        \
        expert_output, p, parts, tg_h2, lane, sg, tg);                         \
  }                                                                            \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void omlx_m5_moe_affine_nax_down_scatter_q##BITS##_g##GS##_bm32_bn64_sk1(\
      device const bfloat *mid_bf16 [[buffer(0)]],                             \
      device const uint *tile_expert [[buffer(1)]],                            \
      device const uint *tile_valid_rows [[buffer(2)]],                        \
      device const uint *tile_assign [[buffer(3)]],                            \
      device const uint *total_tiles [[buffer(4)]],                            \
      device const bfloat *route_scores [[buffer(5)]],                         \
      device const uchar *d_codes [[buffer(6)]],                               \
      device const uchar *d_high [[buffer(7)]],                                \
      device const bfloat *d_scales [[buffer(8)]],                             \
      device const bfloat *d_biases [[buffer(9)]],                             \
      device bfloat *expert_output [[buffer(10)]],                             \
      constant MoeNaxGemmParams &p [[buffer(11)]],                             \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    alignas(16) threadgroup bfloat Ws[64u * 72u];                              \
    moe_affine_nax_down_scatter_wide_sk1_impl<BITS, GS, 32u>(                  \
        mid_bf16, tile_expert, tile_valid_rows, tile_assign, total_tiles,      \
        route_scores, d_codes, d_high, d_scales, d_biases, expert_output, p,   \
        Ws, tid, lane, sg, tg);                                                \
  }                                                                            \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void omlx_m5_moe_affine_nax_down_scatter_q##BITS##_g##GS##_bm64_bn64_sk1(\
      device const bfloat *mid_bf16 [[buffer(0)]],                             \
      device const uint *tile_expert [[buffer(1)]],                            \
      device const uint *tile_valid_rows [[buffer(2)]],                        \
      device const uint *tile_assign [[buffer(3)]],                            \
      device const uint *total_tiles [[buffer(4)]],                            \
      device const bfloat *route_scores [[buffer(5)]],                         \
      device const uchar *d_codes [[buffer(6)]],                               \
      device const uchar *d_high [[buffer(7)]],                                \
      device const bfloat *d_scales [[buffer(8)]],                             \
      device const bfloat *d_biases [[buffer(9)]],                             \
      device bfloat *expert_output [[buffer(10)]],                             \
      constant MoeNaxGemmParams &p [[buffer(11)]],                             \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    alignas(16) threadgroup bfloat Ws[64u * 72u];                              \
    moe_affine_nax_down_scatter_wide_sk1_impl<BITS, GS, 64u>(                  \
        mid_bf16, tile_expert, tile_valid_rows, tile_assign, total_tiles,      \
        route_scores, d_codes, d_high, d_scales, d_biases, expert_output, p,   \
        Ws, tid, lane, sg, tg);                                                \
  }

OMLX_M5_MOE_AFFINE_WITH_HIGH(3, 64)
OMLX_M5_MOE_AFFINE_WITH_HIGH(3, 128)
OMLX_M5_MOE_AFFINE_NO_HIGH(4, 64)
OMLX_M5_MOE_AFFINE_NO_HIGH(4, 128)
OMLX_M5_MOE_AFFINE_WITH_HIGH(5, 64)
OMLX_M5_MOE_AFFINE_WITH_HIGH(5, 128)
OMLX_M5_MOE_AFFINE_WITH_HIGH(6, 64)
OMLX_M5_MOE_AFFINE_WITH_HIGH(6, 128)
OMLX_M5_MOE_AFFINE_NO_HIGH(8, 64)
OMLX_M5_MOE_AFFINE_NO_HIGH(8, 128)


// ===========================================================================
// Dim B T=1 Pure-AR Fused 9-Expert (Top-8 Routed + 1 Shared) MoE Kernels
// ===========================================================================

struct Moe9RouterParams {
  uint h;                  // hidden size (multiple of 64, e.g. 2048)
  uint router_padded_k;    // row-major q8 router padded_k
  uint router_group_size;  // 64 or 128 for q8 router
  uint router_mode;        // 0 = direct_bf16 [256, h], 1 = oq_nax_tiled q8 (BN=16, GS=64), 2 = row-major q8
  uint sgate_padded_k;     // row-major q8 shared_gate padded_k
  uint sgate_group_size;   // 64 or 128 for q8 shared_gate
  uint sgate_padded_n;     // padded_n for oq_nax_tiled q8 shared_gate (typically 16)
  uint sgate_mode;         // 0 = skip, 1 = direct_bf16 [1, h], 2 = oq_nax_tiled q8, 3 = row-major q8
};

struct Moe9GemmParams {
  uint f;               // intermediate size (e.g. 512, multiple of 16)
  uint h;               // hidden size (e.g. 2048, multiple of 128)
  uint routed_padded_k; // gw.padded_k (Up) or dw.padded_k (Down)
  uint shared_padded_k; // shared_gw.padded_k (Up) or shared_dw.padded_k (Down) when shared_tiled == 0
  uint shared_tiled;    // 1 = mx_nax_tiled_bk128_v1 (BN=16), 0 = mx_rowsplit_k128_v1
  uint num_experts;     // 256
  uint top_k;           // 8
  uint flags;           // Down flags: bit 0 = compute inline BF16 shared_gate dot, bit 1 = add into norm_or_residual
};

// Subnormal-safe branchless FP4 E2M1 -> FP16 decoder (preserves +/-0.5 on Apple GPU).
inline half moe9_fp4_to_h16(uint nib) {
  const float f = float(as_type<half>(ushort((nib & 7u) << 9u))) * 16384.0f;
  return half((nib & 8u) != 0u ? -f : f);
}

// Single-TG (256 threads = 8 SGs) T=1 Fused Router QMV + Softmax + Top-8 + Shared Gate:
// Replaces up to 5 dispatches (xsum + router linear + top8 + shared_gate linear)
// with 1 single TG (~4 us on M5 Ultra, 1,056 B static TG SRAM).
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_moe9_router_top8_shared_gate_t1(
    device const bfloat *norm [[buffer(0)]],
    device const uchar *r_codes [[buffer(1)]],
    device const uchar *r_aux0 [[buffer(2)]],
    device const uchar *r_aux1 [[buffer(3)]],
    device const uchar *sg_codes [[buffer(4)]],
    device const uchar *sg_aux0 [[buffer(5)]],
    device const uchar *sg_aux1 [[buffer(6)]],
    device bfloat *router_logits_out [[buffer(7)]],
    device uint *route_ids_out [[buffer(8)]],
    device bfloat *route_scores_out [[buffer(9)]],
    device bfloat *shared_gate_out [[buffer(10)]],
    constant Moe9RouterParams &p [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_logits[256];
  threadgroup float tg_sgate[8];

  const uint groups64 = p.h >> 6u;
  const uint r_sub = lane >> 3u; // 0..3 (4 rows per SG step)
  const uint k_l = lane & 7u;    // 0..7 (8 elements per lane -> 64 elements per group)

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (uint g64 = 0u; g64 < groups64; ++g64) {
    device const bfloat4 *x4 =
        reinterpret_cast<device const bfloat4 *>(norm + g64 * 64u + k_l * 8u);
    const float4 xf0 = float4(x4[0]);
    const float4 xf1 = float4(x4[1]);

    float xsum64 = (xf0.x + xf0.y + xf0.z + xf0.w) +
                   (xf1.x + xf1.y + xf1.z + xf1.w);
    xsum64 += simd_shuffle_xor(xsum64, 4u);
    xsum64 += simd_shuffle_xor(xsum64, 2u);
    xsum64 += simd_shuffle_xor(xsum64, 1u);

    if (p.router_mode == 1u) {
      // oq_nax_tiled q8 (BN = 16, GS = 64): 32 lanes read 256 B contiguous (2 cache lines)!
      device const uint *sb_all = reinterpret_cast<device const uint *>(r_aux0);
      #pragma clang loop unroll(full)
      for (uint ps = 0u; ps < 8u; ++ps) {
        const uint row = sg * 32u + ps * 4u + r_sub;
        const uint tile_n = row >> 4u;
        const uint rn = row & 15u;
        const ulong idx = ulong(tile_n) * groups64 + g64;
        const uchar4 qw0 = *reinterpret_cast<device const uchar4 *>(
            r_codes + idx * 1024ul + rn * 64ul + k_l * 8ul + 0ul);
        const uchar4 qw1 = *reinterpret_cast<device const uchar4 *>(
            r_codes + idx * 1024ul + rn * 64ul + k_l * 8ul + 4ul);
        const vec<bfloat, 2> sbp =
            as_type<vec<bfloat, 2>>(sb_all[ulong(g64) * 256ul + row]);
        const float dot8 =
            dot(xf0, float4(qw0)) + dot(xf1, float4(qw1));
        acc[ps] = fma(float(sbp[0]), dot8, acc[ps]);
        if (k_l == 0u) {
          acc[ps] = fma(float(sbp[1]), xsum64, acc[ps]);
        }
      }
    } else if (p.router_mode == 2u) {
      // Row-major oq_affine_q8_g{64,128}
      const uint gs_r = ((p.router_group_size & 0x7FFFFFFFu) == 128u) ? 128u : 64u;
      const uint sb_g = (gs_r == 128u) ? (g64 >> 1u) : g64;
      const uint groups_per_row = p.router_padded_k / gs_r;
      device const bfloat *scales = reinterpret_cast<device const bfloat *>(r_aux0);
      device const bfloat *biases = reinterpret_cast<device const bfloat *>(r_aux1);
      #pragma clang loop unroll(full)
      for (uint ps = 0u; ps < 8u; ++ps) {
        const uint row = sg * 32u + ps * 4u + r_sub;
        device const uchar *rc =
            r_codes + ulong(row) * p.router_padded_k + g64 * 64u + k_l * 8u;
        const uchar4 qw0 = *reinterpret_cast<device const uchar4 *>(rc + 0u);
        const uchar4 qw1 = *reinterpret_cast<device const uchar4 *>(rc + 4u);
        const ulong sb_idx = ulong(row) * groups_per_row + sb_g;
        const float sc = float(scales[sb_idx]);
        const float bi = float(biases[sb_idx]);
        const float dot8 =
            dot(xf0, float4(qw0)) + dot(xf1, float4(qw1));
        acc[ps] = fma(sc, dot8, acc[ps]);
        if (k_l == 0u) {
          acc[ps] = fma(bi, xsum64, acc[ps]);
        }
      }
    } else {
      // direct_bf16_v1 [256, h]
      #pragma clang loop unroll(full)
      for (uint ps = 0u; ps < 8u; ++ps) {
        const uint row = sg * 32u + ps * 4u + r_sub;
        device const bfloat4 *w4 = reinterpret_cast<device const bfloat4 *>(
            r_codes + (ulong(row) * p.h + g64 * 64u + k_l * 8u) * 2ul);
        acc[ps] += dot(xf0, float4(w4[0])) + dot(xf1, float4(w4[1]));
      }
    }
  }

  #pragma clang loop unroll(full)
  for (uint ps = 0u; ps < 8u; ++ps) {
    float s = acc[ps];
    s += simd_shuffle_xor(s, 4u);
    s += simd_shuffle_xor(s, 2u);
    s += simd_shuffle_xor(s, 1u);
    if (k_l == 0u) {
      const uint row = sg * 32u + ps * 4u + r_sub;
      const bfloat bf = bfloat(s);
      router_logits_out[row] = bf;
      tg_logits[row] = float(bf);
    }
  }

  // Compute optional shared_gate [1, h] dot across all 256 threads in parallel
  if (p.sgate_mode != 0u) {
    float sg_acc = 0.0f;
    if (p.sgate_mode == 1u) {
      device const bfloat *sgw = reinterpret_cast<device const bfloat *>(sg_codes);
      for (uint col = tid; col < p.h; col += 256u) {
        sg_acc = fma(float(norm[col]), float(sgw[col]), sg_acc);
      }
    } else if (p.sgate_mode == 2u) {
      // oq_nax_tiled q8: row 0 of tile 0 -> tile_idx = g64, rn = 0 (64 B/row, BN=16 -> 1024 B/tile)
      device const uint *sg_sb = reinterpret_cast<device const uint *>(sg_aux0);
      const uint pad_n = max(p.sgate_padded_n, 16u);
      for (uint col = tid; col < p.h; col += 256u) {
        const uint g64 = col >> 6u;
        const float xv = float(norm[col]);
        const float qv = float(sg_codes[ulong(g64) * 1024ul + (col & 63u)]);
        const vec<bfloat, 2> sbp =
            as_type<vec<bfloat, 2>>(sg_sb[ulong(g64) * pad_n]);
        sg_acc = fma(xv, fma(float(sbp[0]), qv, float(sbp[1])), sg_acc);
      }
    } else if (p.sgate_mode == 3u) {
      const uint gs_s = ((p.sgate_group_size & 0x7FFFFFFFu) == 128u) ? 128u : 64u;
      device const bfloat *scales = reinterpret_cast<device const bfloat *>(sg_aux0);
      device const bfloat *biases = reinterpret_cast<device const bfloat *>(sg_aux1);
      for (uint col = tid; col < p.h; col += 256u) {
        const uint g = col / gs_s;
        const float xv = float(norm[col]);
        const float qv = float(sg_codes[col]);
        sg_acc = fma(xv, fma(float(scales[g]), qv, float(biases[g])), sg_acc);
      }
    }
    sg_acc = simd_sum(sg_acc);
    if (lane == 0u) {
      tg_sgate[sg] = sg_acc;
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (p.sgate_mode != 0u && tid == 0u) {
    float gtot = 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
      gtot += tg_sgate[s];
    }
    shared_gate_out[0] = bfloat(gtot);
  }

  // Exact 0-ULP top-8 selection + softmax on SG 0 (matches moe_nax_router_top8_in_tg bit-for-bit)
  if (sg == 0u) {
    float values[8];
    uint taken_mask = 0u;
#pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
      values[i] = tg_logits[lane * 8u + i];
    }
    float selected[8];
    uint ids[8];
#pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
      int tier = -1;
      float best = -INFINITY;
      uint best_local = 0u;
#pragma clang loop unroll(full)
      for (uint i = 0u; i < 8u; ++i) {
        if ((taken_mask & (1u << i)) != 0u) continue;
        const int candidate_tier = isnan(values[i]) ? 0 : 1;
        const float candidate_val = candidate_tier == 1 ? values[i] : -INFINITY;
        if (candidate_tier > tier ||
            (candidate_tier == tier && candidate_val >= best)) {
          tier = candidate_tier;
          best = candidate_val;
          best_local = i;
        }
      }
      const int global_tier = simd_max(tier);
      if (global_tier < 0) {
        selected[k] = -INFINITY;
        ids[k] = 0u;
        continue;
      }
      const bool in_tier = (tier == global_tier);
      const float maximum = simd_max(in_tier ? best : -INFINITY);
      const bool is_best = in_tier && (best == maximum);
      const uint id = lane * 8u + best_local;
      const uint winner = simd_max(is_best ? id : 0u);
      if (is_best && id == winner) {
        taken_mask |= (1u << best_local);
      }
      selected[k] = global_tier == 1 ? maximum : -INFINITY;
      ids[k] = winner;
    }
    if (lane == 0u) {
      float sum = 0.0f;
      float probabilities[8];
      const float max_logit = selected[0];
      for (uint k = 0u; k < 8u; ++k) {
        if (max_logit == -INFINITY || isnan(max_logit) || isnan(selected[k])) {
          probabilities[k] = 0.0f;
        } else if (max_logit == INFINITY) {
          probabilities[k] = selected[k] == INFINITY ? 1.0f : 0.0f;
        } else {
          probabilities[k] =
              selected[k] == -INFINITY ? 0.0f : exp(selected[k] - max_logit);
        }
        sum += probabilities[k];
      }
      for (uint k = 0u; k < 8u; ++k) {
        route_ids_out[k] = ids[k];
        route_scores_out[k] =
            sum > 0.0f && isfinite(sum) ? bfloat(probabilities[k] / sum)
                                        : bfloat(0.0f);
      }
    }
  }
}

// 65-TG (tg.x = 0..63 compute router_logits_out[0..255] across all 64 GPU cores;
// tg.x = 64 computes shared_gate_out[0] concurrently with ZERO single-TG tail serialization!).
[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_moe9_router_qmv_64tg_t1(
    device const bfloat *norm [[buffer(0)]],
    device const uchar *r_codes [[buffer(1)]],
    device const uchar *r_aux0 [[buffer(2)]],
    device const uchar *r_aux1 [[buffer(3)]],
    device const uchar *sg_codes [[buffer(4)]],
    device const uchar *sg_aux0 [[buffer(5)]],
    device const uchar *sg_aux1 [[buffer(6)]],
    device bfloat *router_logits_out [[buffer(7)]],
    device bfloat *shared_gate_out [[buffer(8)]],
    constant Moe9RouterParams &p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint groups64 = p.h >> 6u;
  if (tg.x < 64u) {
    const uint row_sg = (tg.x * 2u + sg) * 2u; // 0..254
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (p.router_mode == 1u) {
      device const uint *sb = reinterpret_cast<device const uint *>(r_aux0);
      const uint tile_n = row_sg >> 4u;
      const uint rn0 = row_sg & 15u;
      const ulong tile_base = ulong(tile_n) * groups64;
      const bool r_lane_v2 = (p.router_group_size >> 31u) != 0u;
      const uint g_sub = lane >> 3u; // 0..3 (4 groups of 64 = 256 K-elems/step!)
      const uint k_l = lane & 7u;    // 0..7 (8 bytes = uint2 per lane!)
      const uint c4_0 = r_lane_v2 ? omlx_m5_pi16(k_l * 2u) : (k_l * 2u);
      const uint c4_1 = r_lane_v2 ? omlx_m5_pi16(k_l * 2u + 1u) : (k_l * 2u + 1u);
      for (uint g = 0u; g < groups64; g += 4u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups64) {
          device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(
              norm + cur_g * 64u + k_l * 8u);
          const float4 xf0 = float4(xb4[0]);
          const float4 xf1 = float4(xb4[1]);
          const float lsum = ((xf0.x + xf0.y) + (xf0.z + xf0.w)) +
                             ((xf1.x + xf1.y) + (xf1.z + xf1.w));
          const ulong idx = tile_base + cur_g;
          device const uchar *c_tile = r_codes + idx * 1024ul;
          device const uint *r0_u32 = reinterpret_cast<device const uint *>(
              c_tile + ulong(rn0 + 0u) * 64ul);
          device const uint *r1_u32 = reinterpret_cast<device const uint *>(
              c_tile + ulong(rn0 + 1u) * 64ul);
          const uint2 cw0 = uint2(r0_u32[c4_0], r0_u32[c4_1]);
          const uint2 cw1 = uint2(r1_u32[c4_0], r1_u32[c4_1]);
          const uint sbp0 = sb[ulong(cur_g) * 256ul + row_sg + 0u];
          const uint sbp1 = sb[ulong(cur_g) * 256ul + row_sg + 1u];
          const float sc0 = as_type<float>((sbp0 & 0xFFFFu) << 16u);
          const float bi0 = as_type<float>(sbp0 & 0xFFFF0000u) - 1024.0f * sc0;
          const float sc1 = as_type<float>((sbp1 & 0xFFFFu) << 16u);
          const float bi1 = as_type<float>(sbp1 & 0xFFFF0000u) - 1024.0f * sc1;
          float d0 = fma(xf0.x, float(as_type<half>(ushort(0x6400u | (cw0.x & 0xFFu)))), 0.0f);
          d0 = fma(xf0.y, float(as_type<half>(ushort(0x6400u | ((cw0.x >> 8u) & 0xFFu)))), d0);
          d0 = fma(xf0.z, float(as_type<half>(ushort(0x6400u | ((cw0.x >> 16u) & 0xFFu)))), d0);
          d0 = fma(xf0.w, float(as_type<half>(ushort(0x6400u | (cw0.x >> 24u)))), d0);
          d0 = fma(xf1.x, float(as_type<half>(ushort(0x6400u | (cw0.y & 0xFFu)))), d0);
          d0 = fma(xf1.y, float(as_type<half>(ushort(0x6400u | ((cw0.y >> 8u) & 0xFFu)))), d0);
          d0 = fma(xf1.z, float(as_type<half>(ushort(0x6400u | ((cw0.y >> 16u) & 0xFFu)))), d0);
          d0 = fma(xf1.w, float(as_type<half>(ushort(0x6400u | (cw0.y >> 24u)))), d0);
          float d1 = fma(xf0.x, float(as_type<half>(ushort(0x6400u | (cw1.x & 0xFFu)))), 0.0f);
          d1 = fma(xf0.y, float(as_type<half>(ushort(0x6400u | ((cw1.x >> 8u) & 0xFFu)))), d1);
          d1 = fma(xf0.z, float(as_type<half>(ushort(0x6400u | ((cw1.x >> 16u) & 0xFFu)))), d1);
          d1 = fma(xf0.w, float(as_type<half>(ushort(0x6400u | (cw1.x >> 24u)))), d1);
          d1 = fma(xf1.x, float(as_type<half>(ushort(0x6400u | (cw1.y & 0xFFu)))), d1);
          d1 = fma(xf1.y, float(as_type<half>(ushort(0x6400u | ((cw1.y >> 8u) & 0xFFu)))), d1);
          d1 = fma(xf1.z, float(as_type<half>(ushort(0x6400u | ((cw1.y >> 16u) & 0xFFu)))), d1);
          d1 = fma(xf1.w, float(as_type<half>(ushort(0x6400u | (cw1.y >> 24u)))), d1);
          acc0 = fma(sc0, d0, fma(bi0, lsum, acc0));
          acc1 = fma(sc1, d1, fma(bi1, lsum, acc1));
        }
      }
    } else if (p.router_mode == 0u) {
      device const bfloat *rw = reinterpret_cast<device const bfloat *>(r_codes);
      const uint g_sub = lane >> 3u;
      const uint k_l = lane & 7u;
      for (uint g = 0u; g < groups64; g += 4u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups64) {
          const uint col = cur_g * 64u + k_l * 8u;
          device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(norm + col);
          device const bfloat4 *w0b = reinterpret_cast<device const bfloat4 *>(rw + ulong(row_sg + 0u) * p.h + col);
          device const bfloat4 *w1b = reinterpret_cast<device const bfloat4 *>(rw + ulong(row_sg + 1u) * p.h + col);
          const float4 xf0 = float4(xb4[0]), xf1 = float4(xb4[1]);
          const float4 w00 = float4(w0b[0]), w01 = float4(w0b[1]);
          const float4 w10 = float4(w1b[0]), w11 = float4(w1b[1]);
          acc0 = fma(xf0.x, w00.x, fma(xf0.y, w00.y, fma(xf0.z, w00.z, fma(xf0.w, w00.w, acc0))));
          acc0 = fma(xf1.x, w01.x, fma(xf1.y, w01.y, fma(xf1.z, w01.z, fma(xf1.w, w01.w, acc0))));
          acc1 = fma(xf0.x, w10.x, fma(xf0.y, w10.y, fma(xf0.z, w10.z, fma(xf0.w, w10.w, acc1))));
          acc1 = fma(xf1.x, w11.x, fma(xf1.y, w11.y, fma(xf1.z, w11.z, fma(xf1.w, w11.w, acc1))));
        }
      }
    } else {
      const uint gs = ((p.router_group_size & 0x7FFFFFFFu) == 128u) ? 128u : 64u;
      const uint sb_stride = p.router_padded_k / gs;
      device const bfloat *scales = reinterpret_cast<device const bfloat *>(r_aux0);
      device const bfloat *biases = reinterpret_cast<device const bfloat *>(r_aux1);
      const uint g_sub = lane >> 4u;
      const uint k_l = lane & 15u;
      for (uint g = 0u; g < groups64; g += 2u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups64) {
          const float4 xf = float4(*reinterpret_cast<device const bfloat4 *>(
              norm + cur_g * 64u + k_l * 4u));
          const float lsum = (xf.x + xf.y) + (xf.z + xf.w);
          const uint g_src = (gs == 128u) ? (cur_g >> 1u) : cur_g;
          const uchar4 cb0 = reinterpret_cast<device const uchar4 *>(
              r_codes + ulong(row_sg + 0u) * p.router_padded_k + cur_g * 64u)[k_l];
          const uchar4 cb1 = reinterpret_cast<device const uchar4 *>(
              r_codes + ulong(row_sg + 1u) * p.router_padded_k + cur_g * 64u)[k_l];
          const float sc0 = float(scales[ulong(row_sg + 0u) * sb_stride + g_src]);
          const float bi0 = float(biases[ulong(row_sg + 0u) * sb_stride + g_src]) - 1024.0f * sc0;
          const float sc1 = float(scales[ulong(row_sg + 1u) * sb_stride + g_src]);
          const float bi1 = float(biases[ulong(row_sg + 1u) * sb_stride + g_src]) - 1024.0f * sc1;
          float d0 = fma(xf.x, float(as_type<half>(ushort(0x6400u | cb0.x))), 0.0f);
          d0 = fma(xf.y, float(as_type<half>(ushort(0x6400u | cb0.y))), d0);
          d0 = fma(xf.z, float(as_type<half>(ushort(0x6400u | cb0.z))), d0);
          d0 = fma(xf.w, float(as_type<half>(ushort(0x6400u | cb0.w))), d0);
          float d1 = fma(xf.x, float(as_type<half>(ushort(0x6400u | cb1.x))), 0.0f);
          d1 = fma(xf.y, float(as_type<half>(ushort(0x6400u | cb1.y))), d1);
          d1 = fma(xf.z, float(as_type<half>(ushort(0x6400u | cb1.z))), d1);
          d1 = fma(xf.w, float(as_type<half>(ushort(0x6400u | cb1.w))), d1);
          acc0 = fma(sc0, d0, fma(bi0, lsum, acc0));
          acc1 = fma(sc1, d1, fma(bi1, lsum, acc1));
        }
      }
    }
    const float v0 = simd_sum(acc0);
    const float v1 = simd_sum(acc1);
    if (lane == 0u) {
      router_logits_out[row_sg + 0u] = bfloat(v0);
      router_logits_out[row_sg + 1u] = bfloat(v1);
    }
    return;
  }

  // Dedicated tg.x == 64: computes shared_gate_out[0] concurrently with router TGs!
  if (p.sgate_mode != 0u) {
    threadgroup float tg_sg[2];
    float sg_acc = 0.0f;
    const uint g_sub = sg * 2u + (lane >> 4u); // 0..3 (4 groups of 64 = 256 K-elems/iter!)
    const uint k_l = lane & 15u;               // 4 elements/lane (bfloat4 / uchar4)
    if (p.sgate_mode == 1u) {
      device const bfloat *sgw = reinterpret_cast<device const bfloat *>(sg_codes);
      for (uint g = 0u; g < groups64; g += 4u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups64) {
          const uint col = cur_g * 64u + k_l * 4u;
          const float4 xf = float4(*reinterpret_cast<device const bfloat4 *>(norm + col));
          const float4 wf = float4(*reinterpret_cast<device const bfloat4 *>(sgw + col));
          sg_acc = fma(xf.x, wf.x, fma(xf.y, wf.y, fma(xf.z, wf.z, fma(xf.w, wf.w, sg_acc))));
        }
      }
    } else if (p.sgate_mode == 2u) {
      device const uint *sg_sb = reinterpret_cast<device const uint *>(sg_aux0);
      const uint pad_n = max(p.sgate_padded_n, 16u);
      for (uint g = 0u; g < groups64; g += 4u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups64) {
          const float4 xf = float4(*reinterpret_cast<device const bfloat4 *>(
              norm + cur_g * 64u + k_l * 4u));
          const float lsum = (xf.x + xf.y) + (xf.z + xf.w);
          const uint sg_c4 = ((p.sgate_group_size >> 31u) != 0u) ? omlx_m5_pi16(k_l) : k_l;
          const uchar4 cb = reinterpret_cast<device const uchar4 *>(
              sg_codes + ulong(cur_g) * 1024ul)[sg_c4];
          const uint sbp = sg_sb[ulong(cur_g) * pad_n];
          const float sc = as_type<float>((sbp & 0xFFFFu) << 16u);
          const float bi = as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
          float d = fma(xf.x, float(as_type<half>(ushort(0x6400u | cb.x))), 0.0f);
          d = fma(xf.y, float(as_type<half>(ushort(0x6400u | cb.y))), d);
          d = fma(xf.z, float(as_type<half>(ushort(0x6400u | cb.z))), d);
          d = fma(xf.w, float(as_type<half>(ushort(0x6400u | cb.w))), d);
          sg_acc = fma(sc, d, fma(bi, lsum, sg_acc));
        }
      }
    } else if (p.sgate_mode == 3u) {
      const uint gs_s = ((p.sgate_group_size & 0x7FFFFFFFu) == 128u) ? 128u : 64u;
      device const bfloat *scales = reinterpret_cast<device const bfloat *>(sg_aux0);
      device const bfloat *biases = reinterpret_cast<device const bfloat *>(sg_aux1);
      for (uint g = 0u; g < groups64; g += 4u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups64) {
          const uint col = cur_g * 64u + k_l * 4u;
          const float4 xf = float4(*reinterpret_cast<device const bfloat4 *>(norm + col));
          const float lsum = (xf.x + xf.y) + (xf.z + xf.w);
          const uchar4 cb = reinterpret_cast<device const uchar4 *>(sg_codes + col)[0];
          const uint g_src = (gs_s == 128u) ? (cur_g >> 1u) : cur_g;
          const float sc = float(scales[g_src]);
          const float bi = float(biases[g_src]) - 1024.0f * sc;
          float d = fma(xf.x, float(as_type<half>(ushort(0x6400u | cb.x))), 0.0f);
          d = fma(xf.y, float(as_type<half>(ushort(0x6400u | cb.y))), d);
          d = fma(xf.z, float(as_type<half>(ushort(0x6400u | cb.z))), d);
          d = fma(xf.w, float(as_type<half>(ushort(0x6400u | cb.w))), d);
          sg_acc = fma(sc, d, fma(bi, lsum, sg_acc));
        }
      }
    }
    sg_acc = simd_sum(sg_acc);
    if (lane == 0u) {
      tg_sg[sg] = sg_acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      shared_gate_out[0] = bfloat(tg_sg[0] + tg_sg[1]);
    }
  }
}

// Specialized zero-branch Q8 pre-tiled 65-TG router + shared_gate for 35B-A3B (r_mode==1, sgate_mode==2)!
[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_moe9_router_q8_pretiled_65tg_t1(
    device const bfloat *norm [[buffer(0)]],
    device const uchar *r_codes [[buffer(1)]],
    device const uchar *r_aux0 [[buffer(2)]],
    device const uchar *r_aux1 [[buffer(3)]],
    device const uchar *sg_codes [[buffer(4)]],
    device const uchar *sg_aux0 [[buffer(5)]],
    device const uchar *sg_aux1 [[buffer(6)]],
    device bfloat *router_logits_out [[buffer(7)]],
    device bfloat *shared_gate_out [[buffer(8)]],
    constant Moe9RouterParams &p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  (void)r_aux1;
  (void)sg_aux1;
  const uint groups64 = p.h >> 6u;
  if (tg.x < 64u) {
    const uint row_sg = (tg.x * 2u + sg) * 2u;
    device const uint *sb = reinterpret_cast<device const uint *>(r_aux0);
    const uint tile_n = row_sg >> 4u;
    const uint rn0 = row_sg & 15u;
    const ulong tile_base = ulong(tile_n) * groups64;
    const uint g_sub = lane >> 3u;
    const uint k_l = lane & 7u;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint g = 0u; g < groups64; g += 4u) {
      const uint cur_g = g + g_sub;
      if (cur_g < groups64) {
        device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(
            norm + cur_g * 64u + k_l * 8u);
        const float4 xf0 = float4(xb4[0]);
        const float4 xf1 = float4(xb4[1]);
        const float lsum = ((xf0.x + xf0.y) + (xf0.z + xf0.w)) +
                           ((xf1.x + xf1.y) + (xf1.z + xf1.w));
        const ulong idx = tile_base + cur_g;
        device const uchar *c_tile = r_codes + idx * 1024ul;
        const bool r_lane_v2 = (p.router_group_size >> 31u) != 0u;
        const uint c4_0 = r_lane_v2 ? omlx_m5_pi16(k_l * 2u) : (k_l * 2u);
        const uint c4_1 = r_lane_v2 ? omlx_m5_pi16(k_l * 2u + 1u) : (k_l * 2u + 1u);
        device const uint *r0_u32 = reinterpret_cast<device const uint *>(
            c_tile + ulong(rn0 + 0u) * 64ul);
        device const uint *r1_u32 = reinterpret_cast<device const uint *>(
            c_tile + ulong(rn0 + 1u) * 64ul);
        const uint2 cw0 = uint2(r0_u32[c4_0], r0_u32[c4_1]);
        const uint2 cw1 = uint2(r1_u32[c4_0], r1_u32[c4_1]);
        const uint sbp0 = sb[ulong(cur_g) * 256ul + row_sg + 0u];
        const uint sbp1 = sb[ulong(cur_g) * 256ul + row_sg + 1u];
        const float sc0 = as_type<float>((sbp0 & 0xFFFFu) << 16u);
        const float bi0 = as_type<float>(sbp0 & 0xFFFF0000u) - 1024.0f * sc0;
        const float sc1 = as_type<float>((sbp1 & 0xFFFFu) << 16u);
        const float bi1 = as_type<float>(sbp1 & 0xFFFF0000u) - 1024.0f * sc1;
        float d0 = fma(xf0.x, float(as_type<half>(ushort(0x6400u | (cw0.x & 0xFFu)))), 0.0f);
        d0 = fma(xf0.y, float(as_type<half>(ushort(0x6400u | ((cw0.x >> 8u) & 0xFFu)))), d0);
        d0 = fma(xf0.z, float(as_type<half>(ushort(0x6400u | ((cw0.x >> 16u) & 0xFFu)))), d0);
        d0 = fma(xf0.w, float(as_type<half>(ushort(0x6400u | (cw0.x >> 24u)))), d0);
        d0 = fma(xf1.x, float(as_type<half>(ushort(0x6400u | (cw0.y & 0xFFu)))), d0);
        d0 = fma(xf1.y, float(as_type<half>(ushort(0x6400u | ((cw0.y >> 8u) & 0xFFu)))), d0);
        d0 = fma(xf1.z, float(as_type<half>(ushort(0x6400u | ((cw0.y >> 16u) & 0xFFu)))), d0);
        d0 = fma(xf1.w, float(as_type<half>(ushort(0x6400u | (cw0.y >> 24u)))), d0);
        float d1 = fma(xf0.x, float(as_type<half>(ushort(0x6400u | (cw1.x & 0xFFu)))), 0.0f);
        d1 = fma(xf0.y, float(as_type<half>(ushort(0x6400u | ((cw1.x >> 8u) & 0xFFu)))), d1);
        d1 = fma(xf0.z, float(as_type<half>(ushort(0x6400u | ((cw1.x >> 16u) & 0xFFu)))), d1);
        d1 = fma(xf0.w, float(as_type<half>(ushort(0x6400u | (cw1.x >> 24u)))), d1);
        d1 = fma(xf1.x, float(as_type<half>(ushort(0x6400u | (cw1.y & 0xFFu)))), d1);
        d1 = fma(xf1.y, float(as_type<half>(ushort(0x6400u | ((cw1.y >> 8u) & 0xFFu)))), d1);
        d1 = fma(xf1.z, float(as_type<half>(ushort(0x6400u | ((cw1.y >> 16u) & 0xFFu)))), d1);
        d1 = fma(xf1.w, float(as_type<half>(ushort(0x6400u | (cw1.y >> 24u)))), d1);
        acc0 = fma(sc0, d0, fma(bi0, lsum, acc0));
        acc1 = fma(sc1, d1, fma(bi1, lsum, acc1));
      }
    }
    const float v0 = simd_sum(acc0);
    const float v1 = simd_sum(acc1);
    if (lane == 0u) {
      router_logits_out[row_sg + 0u] = bfloat(v0);
      router_logits_out[row_sg + 1u] = bfloat(v1);
    }
    return;
  }
  if (p.sgate_mode == 2u) {
    threadgroup float tg_sg[2];
    device const uint *sg_sb = reinterpret_cast<device const uint *>(sg_aux0);
    const uint pad_n = max(p.sgate_padded_n, 16u);
    const uint g_sub = sg * 2u + (lane >> 4u);
    const uint k_l = lane & 15u;
    float sg_acc = 0.0f;
    for (uint g = 0u; g < groups64; g += 4u) {
      const uint cur_g = g + g_sub;
      if (cur_g < groups64) {
        const float4 xf = float4(*reinterpret_cast<device const bfloat4 *>(
            norm + cur_g * 64u + k_l * 4u));
        const float lsum = (xf.x + xf.y) + (xf.z + xf.w);
        const uint sg_c4 = ((p.sgate_group_size >> 31u) != 0u) ? omlx_m5_pi16(k_l) : k_l;
        const uchar4 cb = reinterpret_cast<device const uchar4 *>(
            sg_codes + ulong(cur_g) * 1024ul)[sg_c4];
        const uint sbp = sg_sb[ulong(cur_g) * pad_n];
        const float sc = as_type<float>((sbp & 0xFFFFu) << 16u);
        const float bi = as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
        float d = fma(xf.x, float(as_type<half>(ushort(0x6400u | cb.x))), 0.0f);
        d = fma(xf.y, float(as_type<half>(ushort(0x6400u | cb.y))), d);
        d = fma(xf.z, float(as_type<half>(ushort(0x6400u | cb.z))), d);
        d = fma(xf.w, float(as_type<half>(ushort(0x6400u | cb.w))), d);
        sg_acc = fma(sc, d, fma(bi, lsum, sg_acc));
      }
    }
    sg_acc = simd_sum(sg_acc);
    if (lane == 0u) {
      tg_sg[sg] = sg_acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      shared_gate_out[0] = bfloat(tg_sg[0] + tg_sg[1]);
    }
  }
}

// Grid: ((f + 3) / 4, 9, 1), Threads: (64, 1, 1) (2 SGs x 2 rows/SG = 4 rows/TG -> 1,152 TGs = 36 SGs/core on M5 Ultra, 0 B TG SRAM).
// tg.y = 0..7 reads row-major routed experts [256, f, h] (128 B full cache-line reads across 32 lanes!);
// tg.y = 8 reads shared_expert [f, h] (either pre-tiled mx_nax_tiled_bk128_v1 or row-major).
[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_moe9_mxfp4_kl16_swiglu_t1(
    device const bfloat *norm [[buffer(0)]],
    device const uint *route_ids [[buffer(1)]],
    device const uchar *routed_gc [[buffer(2)]],
    device const uchar *routed_gs [[buffer(3)]],
    device const uchar *routed_uc [[buffer(4)]],
    device const uchar *routed_us [[buffer(5)]],
    device const uchar *shared_gc [[buffer(6)]],
    device const uchar *shared_gs [[buffer(7)]],
    device const uchar *shared_uc [[buffer(8)]],
    device const uchar *shared_us [[buffer(9)]],
    device bfloat *mid_out [[buffer(10)]],
    constant Moe9GemmParams &p [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint slot = tg.y;
  const uint row_sg = tg.x * 4u + sg * 2u;
  if (slot > p.top_k || row_sg >= p.f) {
    return;
  }

  uint exp_id = 0u;
  if (slot < p.top_k) {
    exp_id = route_ids[slot];
    if (exp_id >= p.num_experts) {
      if (lane < 2u && row_sg + lane < p.f) {
        mid_out[ulong(slot) * p.f + row_sg + lane] = bfloat(0.0f);
      }
      return;
    }
  }

  const uint b_sub = lane >> 4u; // 0..1 (2 blocks of 128 = 256 K-elements per step)
  const uint k_l = lane & 15u;   // 0..15 (8 nibbles = 4 B per lane -> 128 B across 32 lanes)
  const uint sub32 = k_l >> 2u;  // 0..3
  const uint blocks = p.h >> 7u;

  float acc_g[2] = {0.0f, 0.0f};
  float acc_u[2] = {0.0f, 0.0f};

  const ulong r_c_stride = ulong(p.routed_padded_k >> 1u);
  const ulong r_s_stride = ulong(p.routed_padded_k >> 5u);
  const ulong s_c_stride = ulong(p.shared_padded_k >> 1u);
  const ulong s_s_stride = ulong(p.shared_padded_k >> 5u);

  for (uint blk = 0u; blk < blocks; blk += 2u) {
    const uint cur_blk = blk + b_sub;
    if (cur_blk < blocks) {
      device const bfloat4 *xb =
          reinterpret_cast<device const bfloat4 *>(norm + cur_blk * 128u + k_l * 8u);
      const half4 h0 = half4(float4(xb[0]));
      const half4 h1 = half4(float4(xb[1]));

      if (slot < p.top_k) {
        const ulong exp_row0 = ulong(exp_id) * p.f + row_sg;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
          if (row_sg + r < p.f) {
            const ulong row_idx = exp_row0 + r;
            const uint gw = reinterpret_cast<device const uint *>(
                routed_gc + row_idx * r_c_stride + cur_blk * 64ul)[k_l];
            const uint uw = reinterpret_cast<device const uint *>(
                routed_uc + row_idx * r_c_stride + cur_blk * 64ul)[k_l];
            const float gsc = e8m0_to_float(
                (routed_gs + row_idx * r_s_stride + cur_blk * 4ul)[sub32]);
            const float usc = e8m0_to_float(
                (routed_us + row_idx * r_s_stride + cur_blk * 4ul)[sub32]);
            const half dg =
                h0.x * moe9_fp4_to_h16(gw) + h0.y * moe9_fp4_to_h16(gw >> 4u) +
                h0.z * moe9_fp4_to_h16(gw >> 8u) + h0.w * moe9_fp4_to_h16(gw >> 12u) +
                h1.x * moe9_fp4_to_h16(gw >> 16u) + h1.y * moe9_fp4_to_h16(gw >> 20u) +
                h1.z * moe9_fp4_to_h16(gw >> 24u) + h1.w * moe9_fp4_to_h16(gw >> 28u);
            const half du =
                h0.x * moe9_fp4_to_h16(uw) + h0.y * moe9_fp4_to_h16(uw >> 4u) +
                h0.z * moe9_fp4_to_h16(uw >> 8u) + h0.w * moe9_fp4_to_h16(uw >> 12u) +
                h1.x * moe9_fp4_to_h16(uw >> 16u) + h1.y * moe9_fp4_to_h16(uw >> 20u) +
                h1.z * moe9_fp4_to_h16(uw >> 24u) + h1.w * moe9_fp4_to_h16(uw >> 28u);
            acc_g[r] = fma(float(dg), gsc, acc_g[r]);
            acc_u[r] = fma(float(du), usc, acc_u[r]);
          }
        }
      } else if (p.shared_tiled != 0u) {
        const uint tile_n = row_sg >> 4u;
        const uint rn0 = row_sg & 15u;
        const ulong idx = ulong(tile_n) * blocks + cur_blk;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
          if (row_sg + r < p.f) {
            const uint rn = rn0 + r;
            const uint gw = reinterpret_cast<device const uint *>(
                shared_gc + idx * 1024ul + rn * 64ul)[k_l];
            const uint uw = reinterpret_cast<device const uint *>(
                shared_uc + idx * 1024ul + rn * 64ul)[k_l];
            const float gsc = e8m0_to_float(
                (shared_gs + idx * 64ul + rn * 4ul)[sub32]);
            const float usc = e8m0_to_float(
                (shared_us + idx * 64ul + rn * 4ul)[sub32]);
            const half dg =
                h0.x * moe9_fp4_to_h16(gw) + h0.y * moe9_fp4_to_h16(gw >> 4u) +
                h0.z * moe9_fp4_to_h16(gw >> 8u) + h0.w * moe9_fp4_to_h16(gw >> 12u) +
                h1.x * moe9_fp4_to_h16(gw >> 16u) + h1.y * moe9_fp4_to_h16(gw >> 20u) +
                h1.z * moe9_fp4_to_h16(gw >> 24u) + h1.w * moe9_fp4_to_h16(gw >> 28u);
            const half du =
                h0.x * moe9_fp4_to_h16(uw) + h0.y * moe9_fp4_to_h16(uw >> 4u) +
                h0.z * moe9_fp4_to_h16(uw >> 8u) + h0.w * moe9_fp4_to_h16(uw >> 12u) +
                h1.x * moe9_fp4_to_h16(uw >> 16u) + h1.y * moe9_fp4_to_h16(uw >> 20u) +
                h1.z * moe9_fp4_to_h16(uw >> 24u) + h1.w * moe9_fp4_to_h16(uw >> 28u);
            acc_g[r] = fma(float(dg), gsc, acc_g[r]);
            acc_u[r] = fma(float(du), usc, acc_u[r]);
          }
        }
      } else {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
          const uint row = row_sg + r;
          if (row < p.f) {
            const uint gw = reinterpret_cast<device const uint *>(
                shared_gc + ulong(row) * s_c_stride + cur_blk * 64ul)[k_l];
            const uint uw = reinterpret_cast<device const uint *>(
                shared_uc + ulong(row) * s_c_stride + cur_blk * 64ul)[k_l];
            const float gsc = e8m0_to_float(
                (shared_gs + ulong(row) * s_s_stride + cur_blk * 4ul)[sub32]);
            const float usc = e8m0_to_float(
                (shared_us + ulong(row) * s_s_stride + cur_blk * 4ul)[sub32]);
            const half dg =
                h0.x * moe9_fp4_to_h16(gw) + h0.y * moe9_fp4_to_h16(gw >> 4u) +
                h0.z * moe9_fp4_to_h16(gw >> 8u) + h0.w * moe9_fp4_to_h16(gw >> 12u) +
                h1.x * moe9_fp4_to_h16(gw >> 16u) + h1.y * moe9_fp4_to_h16(gw >> 20u) +
                h1.z * moe9_fp4_to_h16(gw >> 24u) + h1.w * moe9_fp4_to_h16(gw >> 28u);
            const half du =
                h0.x * moe9_fp4_to_h16(uw) + h0.y * moe9_fp4_to_h16(uw >> 4u) +
                h0.z * moe9_fp4_to_h16(uw >> 8u) + h0.w * moe9_fp4_to_h16(uw >> 12u) +
                h1.x * moe9_fp4_to_h16(uw >> 16u) + h1.y * moe9_fp4_to_h16(uw >> 20u) +
                h1.z * moe9_fp4_to_h16(uw >> 24u) + h1.w * moe9_fp4_to_h16(uw >> 28u);
            acc_g[r] = fma(float(dg), gsc, acc_g[r]);
            acc_u[r] = fma(float(du), usc, acc_u[r]);
          }
        }
      }
    }
  }

  #pragma clang loop unroll(full)
  for (uint r = 0u; r < 2u; ++r) {
    const float gsum = simd_sum(acc_g[r]);
    const float usum = simd_sum(acc_u[r]);
    if (lane == 0u && row_sg + r < p.f) {
      const float gv = float(bfloat(gsum));
      const float uv = float(bfloat(usum));
      mid_out[ulong(slot) * p.f + row_sg + r] = bfloat(nax_silu_f32(gv) * uv);
    }
  }
}

// Grid: ((h + 7) / 8, 1, 1), Threads: (96, 1, 1) (3 SGs x 3 slots/SG = 9 experts in parallel, 140 B TG SRAM).
// Writes combined delta_out[0..h-1] directly for zero-extra-dispatch consumption by add_normalize.
[[max_total_threads_per_threadgroup(96)]]
kernel void omlx_m5_moe9_mxfp4_kl16_down_sk3_r8_t1(
    device const bfloat *mid_in [[buffer(0)]],
    device const uint *route_ids [[buffer(1)]],
    device const bfloat *route_scores [[buffer(2)]],
    device const bfloat *shared_gate_buf [[buffer(3)]],
    device const bfloat *norm_or_residual [[buffer(4)]],
    device const uchar *routed_dc [[buffer(5)]],
    device const uchar *routed_ds [[buffer(6)]],
    device const uchar *shared_dc [[buffer(7)]],
    device const uchar *shared_ds [[buffer(8)]],
    device bfloat *delta_out [[buffer(9)]],
    constant Moe9GemmParams &p [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row_base = tg.x * 8u;
  if (row_base >= p.h || sg >= 3u) {
    return;
  }

  threadgroup float sg_gate_part[3];
  threadgroup float tg_red[3][8];
  threadgroup float tg_shared[8];

  float gate_logit = 0.0f;
  if ((p.flags & 1u) != 0u) {
    const uint tid = sg * 32u + lane;
    const uint h4 = p.h >> 2u;
    device const bfloat4 *gw4 = reinterpret_cast<device const bfloat4 *>(shared_gate_buf);
    device const bfloat4 *xn4 = reinterpret_cast<device const bfloat4 *>(norm_or_residual);
    float g_dot = 0.0f;
    for (uint i = tid; i < h4; i += 96u) {
      g_dot += dot(float4(gw4[i]), float4(xn4[i]));
    }
    g_dot = simd_sum(g_dot);
    if (lane == 0u) sg_gate_part[sg] = g_dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gate_logit = float(bfloat(sg_gate_part[0] + sg_gate_part[1] + sg_gate_part[2]));
  } else {
    gate_logit = float(shared_gate_buf[0]);
  }

  const uint b_sub = lane >> 4u;
  const uint k_l = lane & 15u;
  const uint sub32 = k_l >> 2u;
  const uint blocks = p.f >> 7u;

  const ulong r_c_stride = ulong(p.routed_padded_k >> 1u);
  const ulong r_s_stride = ulong(p.routed_padded_k >> 5u);
  const ulong s_c_stride = ulong(p.shared_padded_k >> 1u);
  const ulong s_s_stride = ulong(p.shared_padded_k >> 5u);

  float partial_routed[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float shared_vals[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  const uint s0 = sg * 3u;
  for (uint slot = s0; slot < s0 + 3u; ++slot) {
    if (slot > p.top_k) continue;

    uint exp_id = 0u;
    float w_score = 1.0f;
    if (slot < p.top_k) {
      exp_id = route_ids[slot];
      w_score = float(route_scores[slot]);
      if (exp_id >= p.num_experts || w_score == 0.0f) {
        continue;
      }
    }

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    device const bfloat *xm = mid_in + ulong(slot) * p.f;

    const bool do_fwht =
        (slot < p.top_k) ? ((p.flags & 4u) != 0u) : ((p.flags & 8u) != 0u);
    for (uint blk = 0u; blk < blocks; blk += 2u) {
      const uint cur_blk = blk + b_sub;
      float4 xf0 = float4(0.0f);
      float4 xf1 = float4(0.0f);
      if (cur_blk < blocks) {
        device const bfloat4 *xb =
            reinterpret_cast<device const bfloat4 *>(xm + cur_blk * 128u + k_l * 8u);
        xf0 = float4(xb[0]);
        xf1 = float4(xb[1]);
      }
      if (do_fwht) {
        omlx_m5_fwht64_sub8(xf0, xf1, lane);
      }
      if (cur_blk < blocks) {
        const half4 h0 = half4(xf0);
        const half4 h1 = half4(xf1);

        if (slot < p.top_k) {
          const ulong exp_row0 = ulong(exp_id) * p.h + row_base;
          #pragma clang loop unroll(full)
          for (uint r = 0u; r < 8u; ++r) {
            if (row_base + r < p.h) {
              const ulong row_idx = exp_row0 + r;
              const uint w = reinterpret_cast<device const uint *>(
                  routed_dc + row_idx * r_c_stride + cur_blk * 64ul)[k_l];
              const float sc = e8m0_to_float(
                  (routed_ds + row_idx * r_s_stride + cur_blk * 4ul)[sub32]);
              const half d =
                  h0.x * moe9_fp4_to_h16(w) + h0.y * moe9_fp4_to_h16(w >> 4u) +
                  h0.z * moe9_fp4_to_h16(w >> 8u) + h0.w * moe9_fp4_to_h16(w >> 12u) +
                  h1.x * moe9_fp4_to_h16(w >> 16u) + h1.y * moe9_fp4_to_h16(w >> 20u) +
                  h1.z * moe9_fp4_to_h16(w >> 24u) + h1.w * moe9_fp4_to_h16(w >> 28u);
              acc[r] = fma(float(d), sc, acc[r]);
            }
          }
        } else if (p.shared_tiled != 0u) {
          const uint tile_n = row_base >> 4u;
          const uint rn0 = row_base & 15u;
          const ulong idx = ulong(tile_n) * blocks + cur_blk;
          #pragma clang loop unroll(full)
          for (uint r = 0u; r < 8u; ++r) {
            if (row_base + r < p.h) {
              const uint rn = rn0 + r;
              const uint w = reinterpret_cast<device const uint *>(
                  shared_dc + idx * 1024ul + rn * 64ul)[k_l];
              const float sc = e8m0_to_float(
                  (shared_ds + idx * 64ul + rn * 4ul)[sub32]);
              const half d =
                  h0.x * moe9_fp4_to_h16(w) + h0.y * moe9_fp4_to_h16(w >> 4u) +
                  h0.z * moe9_fp4_to_h16(w >> 8u) + h0.w * moe9_fp4_to_h16(w >> 12u) +
                  h1.x * moe9_fp4_to_h16(w >> 16u) + h1.y * moe9_fp4_to_h16(w >> 20u) +
                  h1.z * moe9_fp4_to_h16(w >> 24u) + h1.w * moe9_fp4_to_h16(w >> 28u);
              acc[r] = fma(float(d), sc, acc[r]);
            }
          }
        } else {
          #pragma clang loop unroll(full)
          for (uint r = 0u; r < 8u; ++r) {
            const uint row = row_base + r;
            if (row < p.h) {
              const uint w = reinterpret_cast<device const uint *>(
                  shared_dc + ulong(row) * s_c_stride + cur_blk * 64ul)[k_l];
              const float sc = e8m0_to_float(
                  (shared_ds + ulong(row) * s_s_stride + cur_blk * 4ul)[sub32]);
              const half d =
                  h0.x * moe9_fp4_to_h16(w) + h0.y * moe9_fp4_to_h16(w >> 4u) +
                  h0.z * moe9_fp4_to_h16(w >> 8u) + h0.w * moe9_fp4_to_h16(w >> 12u) +
                  h1.x * moe9_fp4_to_h16(w >> 16u) + h1.y * moe9_fp4_to_h16(w >> 20u) +
                  h1.z * moe9_fp4_to_h16(w >> 24u) + h1.w * moe9_fp4_to_h16(w >> 28u);
              acc[r] = fma(float(d), sc, acc[r]);
            }
          }
        }
      }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
      const float s = simd_sum(acc[r]);
      if (lane == 0u) {
        if (slot < p.top_k) {
          partial_routed[r] += float(bfloat(s * w_score));
        } else {
          shared_vals[r] = float(bfloat(s));
        }
      }
    }
  }

  if (lane == 0u) {
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
      tg_red[sg][r] = partial_routed[r];
      if (sg == 2u) {
        tg_shared[r] = shared_vals[r];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u && lane < 8u && row_base + lane < p.h) {
    const uint col = row_base + lane;
    const bfloat routed_bf16 =
        bfloat(tg_red[0][lane] + tg_red[1][lane] + tg_red[2][lane]);
    const float shared_scale = 1.0f / (1.0f + exp(-gate_logit));
    const float delta_f =
        float(routed_bf16) + shared_scale * tg_shared[lane];
    if ((p.flags & 2u) != 0u) {
      delta_out[col] = bfloat(float(norm_or_residual[col]) + delta_f);
    } else {
      delta_out[col] = bfloat(delta_f);
    }
  }
}

// ===========================================================================
// v0.8.0-m5rt.11 Radical Bespoke T=1 MoE 1-Dispatch Router+Top8+SharedGate+Norm
// & Fused Down+Add+RmsSq Epilogue (Eliminates 80 dispatches + 80 barriers on 35B!)
// ===========================================================================

struct Moe9RouterFusedTop8Params {
  uint h;
  uint router_padded_k;
  uint router_group_size;
  uint router_mode;
  uint sgate_padded_k;
  uint sgate_group_size;
  uint sgate_padded_n;
  uint sgate_mode;
  uint sq_slot;
  uint moe_slot;
  float inv_h;
  float eps;
  float w_off;
};

inline void moe9_top8_from_atomic_u32(
    device atomic_uint *logits_u32,
    device uint *indices,
    device bfloat *scores,
    uint lane) {
  const uint u0 = atomic_load_explicit(&logits_u32[lane * 4u + 0u], memory_order_relaxed);
  const uint u1 = atomic_load_explicit(&logits_u32[lane * 4u + 1u], memory_order_relaxed);
  const uint u2 = atomic_load_explicit(&logits_u32[lane * 4u + 2u], memory_order_relaxed);
  const uint u3 = atomic_load_explicit(&logits_u32[lane * 4u + 3u], memory_order_relaxed);
  const ushort raw[8] = {
      ushort(u0 & 0xFFFFu), ushort(u0 >> 16u),
      ushort(u1 & 0xFFFFu), ushort(u1 >> 16u),
      ushort(u2 & 0xFFFFu), ushort(u2 >> 16u),
      ushort(u3 & 0xFFFFu), ushort(u3 >> 16u),
  };
  bool local_nan = false;
#pragma clang loop unroll(full)
  for (uint i = 0u; i < 8u; ++i) {
    local_nan |= ((raw[i] & 0x7FFFu) > 0x7F80u);
  }
  float selected[8];
  uint ids[8];
  if (!simd_any(local_nan)) {
    uint packed[8];
#pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
      const uint bf = ((raw[i] & 0x7FFFu) == 0u) ? 0u : uint(raw[i]);
      const uint key16 =
          (bf & 0x8000u) ? ((~bf) & 0xFFFFu) : (bf | 0x8000u);
      packed[i] = (key16 << 16u) | 0x0100u | (lane * 8u + i);
    }
#pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
      const uint best_p =
          max(max(max(packed[0], packed[1]), max(packed[2], packed[3])),
              max(max(packed[4], packed[5]), max(packed[6], packed[7])));
      const uint win_p = simd_max(best_p);
      const uint winner = win_p & 0xFFu;
      const uint win_key16 = win_p >> 16u;
      const uint orig_bf = (win_key16 & 0x8000u) ? (win_key16 & 0x7FFFu)
                                                 : ((~win_key16) & 0xFFFFu);
      selected[k] = as_type<float>(orig_bf << 16u);
      ids[k] = winner;
      if ((winner >> 3u) == lane) {
        const uint w_slot = winner & 7u;
#pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
          if (i == w_slot) {
            packed[i] = 0u;
          }
        }
      }
    }
  } else {
    float values[8];
    uint taken_mask = 0u;
#pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
      values[i] = as_type<float>(uint(raw[i]) << 16u);
    }
#pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
      int tier = -1;
      float best = -INFINITY;
      uint best_local = 0u;
#pragma clang loop unroll(full)
      for (uint i = 0u; i < 8u; ++i) {
        if ((taken_mask & (1u << i)) != 0u) continue;
        const int candidate_tier = isnan(values[i]) ? 0 : 1;
        const float candidate_val = candidate_tier == 1 ? values[i] : -INFINITY;
        if (candidate_tier > tier ||
            (candidate_tier == tier && candidate_val >= best)) {
          tier = candidate_tier;
          best = candidate_val;
          best_local = i;
        }
      }
      const int global_tier = simd_max(tier);
      if (global_tier < 0) {
        selected[k] = -INFINITY;
        ids[k] = 0u;
        continue;
      }
      const bool in_tier = (tier == global_tier);
      const float maximum = simd_max(in_tier ? best : -INFINITY);
      const bool is_best = in_tier && (best == maximum);
      const uint id = lane * 8u + best_local;
      const uint winner = simd_max(is_best ? id : 0u);
      if (is_best && id == winner) {
        taken_mask |= (1u << best_local);
      }
      selected[k] = global_tier == 1 ? maximum : -INFINITY;
      ids[k] = winner;
    }
  }
  if (lane == 0u) {
    float sum = 0.0f;
    float probabilities[8];
    const float max_logit = selected[0];
    for (uint k = 0u; k < 8u; ++k) {
      if (max_logit == -INFINITY || isnan(max_logit) || isnan(selected[k])) {
        probabilities[k] = 0.0f;
      } else if (max_logit == INFINITY) {
        probabilities[k] = selected[k] == INFINITY ? 1.0f : 0.0f;
      } else {
        probabilities[k] =
            selected[k] == -INFINITY ? 0.0f : exp(selected[k] - max_logit);
      }
      sum += probabilities[k];
    }
    for (uint k = 0u; k < 8u; ++k) {
      indices[k] = ids[k];
      scores[k] = sum > 0.0f && isfinite(sum) ? bfloat(probabilities[k] / sum)
                                              : bfloat(0.0f);
    }
  }
}

// Exact lock-free 64-bit fixed-point atomic sum for rms_sq_buf (scale = 2^24 = 16777216.0f):
// Bitwise associative & 100% deterministic across arbitrary GPU TG scheduling order.
__attribute__((always_inline)) inline void omlx_m5_rms_sq_atomic_add(
    device atomic_uint *rms_sq_buf, uint slot, float sq) {
  const float clamped = min(max(sq, 0.0f), 1.0e11f);
  const ulong q = static_cast<ulong>(clamped * 16777216.0f + 0.5f);
  const uint lo = uint(q & 0xFFFFFFFFul);
  const uint hi = uint(q >> 32u);
  const uint prev = atomic_fetch_add_explicit(
      &rms_sq_buf[slot * 2u], lo, memory_order_relaxed);
  const uint carry = (prev > (0xFFFFFFFFu - lo)) ? 1u : 0u;
  if ((hi + carry) != 0u) {
    atomic_fetch_add_explicit(
        &rms_sq_buf[slot * 2u + 1u], hi + carry, memory_order_relaxed);
  }
}

__attribute__((always_inline)) inline float omlx_m5_rms_sq_load(
    device const uint *rms_sq_buf, uint slot) {
  const uint lo = rms_sq_buf[slot * 2u];
  const uint hi = rms_sq_buf[slot * 2u + 1u];
  return fma(float(hi), 256.0f, float(lo) * 5.9604644775390625e-8f);
}

template <bool PROLOGUE_NORM, bool FAST_Q8_PRETILED>
inline void moe9_router_fused_top8_impl(
    device const bfloat *x_or_hidden,
    device const bfloat *rms_w,
    device const uint *rms_sq_buf,
    device bfloat *norm_out,
    device const uchar *r_codes,
    device const uchar *r_aux0,
    device const uchar *r_aux1,
    device const uchar *sg_codes,
    device const uchar *sg_aux0,
    device const uchar *sg_aux1,
    device atomic_uint *router_logits_u32,
    device uint *route_ids_out,
    device bfloat *route_scores_out,
    device bfloat *shared_gate_out,
    device atomic_uint *moe_tg_done_buf,
    threadgroup float (&tg_sg)[2],
    constant Moe9RouterFusedTop8Params &p,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  float inv_rms = 1.0f;
  float4 off4 = float4(0.0f);
  if constexpr (PROLOGUE_NORM) {
    inv_rms = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot) * p.inv_h + p.eps);
    off4 = float4(p.w_off);
    const uint norm_col4 = tg.x * 64u + tid;
    if (norm_col4 < (p.h >> 2u)) {
      device const bfloat4 *hv4 = reinterpret_cast<device const bfloat4 *>(x_or_hidden);
      device const bfloat4 *wv4 = reinterpret_cast<device const bfloat4 *>(rms_w);
      device bfloat4 *nv4 = reinterpret_cast<device bfloat4 *>(norm_out);
      nv4[norm_col4] =
          bfloat4(float4(hv4[norm_col4]) * inv_rms * (float4(wv4[norm_col4]) + off4));
    }
  } else {
    (void)rms_w;
    (void)rms_sq_buf;
    (void)norm_out;
  }

  const uint groups64 = p.h >> 6u;
  if (tg.x < 64u) {
    const uint row_sg = (tg.x * 2u + sg) * 2u;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (FAST_Q8_PRETILED || p.router_mode == 1u) {
      device const uint *sb = reinterpret_cast<device const uint *>(r_aux0);
      const uint tile_n = row_sg >> 4u;
      const uint rn0 = row_sg & 15u;
      const ulong tile_base = ulong(tile_n) * groups64;
      const uint g_sub = lane >> 3u;
      const uint k_l = lane & 7u;
      for (uint g = 0u; g < groups64; g += 4u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups64) {
          const uint col = cur_g * 64u + k_l * 8u;
          device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x_or_hidden + col);
          float4 xf0, xf1;
          if constexpr (PROLOGUE_NORM) {
            device const bfloat4 *wb4 = reinterpret_cast<device const bfloat4 *>(rms_w + col);
            xf0 = float4(bfloat4(float4(xb4[0]) * inv_rms * (float4(wb4[0]) + off4)));
            xf1 = float4(bfloat4(float4(xb4[1]) * inv_rms * (float4(wb4[1]) + off4)));
          } else {
            xf0 = float4(xb4[0]);
            xf1 = float4(xb4[1]);
          }
          const float lsum = ((xf0.x + xf0.y) + (xf0.z + xf0.w)) +
                             ((xf1.x + xf1.y) + (xf1.z + xf1.w));
          const ulong idx = tile_base + cur_g;
          device const uchar *c_tile = r_codes + idx * 1024ul;
          const bool r_lane_v2 = (p.router_group_size >> 31u) != 0u;
          const uint c4_0 = r_lane_v2 ? omlx_m5_pi16(k_l * 2u) : (k_l * 2u);
          const uint c4_1 = r_lane_v2 ? omlx_m5_pi16(k_l * 2u + 1u) : (k_l * 2u + 1u);
          device const uint *r0_u32 = reinterpret_cast<device const uint *>(
              c_tile + ulong(rn0 + 0u) * 64ul);
          device const uint *r1_u32 = reinterpret_cast<device const uint *>(
              c_tile + ulong(rn0 + 1u) * 64ul);
          const uint2 cw0 = uint2(r0_u32[c4_0], r0_u32[c4_1]);
          const uint2 cw1 = uint2(r1_u32[c4_0], r1_u32[c4_1]);
          const uint sbp0 = sb[ulong(cur_g) * 256ul + row_sg + 0u];
          const uint sbp1 = sb[ulong(cur_g) * 256ul + row_sg + 1u];
          const float sc0 = as_type<float>((sbp0 & 0xFFFFu) << 16u);
          const float bi0 = as_type<float>(sbp0 & 0xFFFF0000u) - 1024.0f * sc0;
          const float sc1 = as_type<float>((sbp1 & 0xFFFFu) << 16u);
          const float bi1 = as_type<float>(sbp1 & 0xFFFF0000u) - 1024.0f * sc1;
          float d0 = fma(xf0.x, float(as_type<half>(ushort(0x6400u | (cw0.x & 0xFFu)))), 0.0f);
          d0 = fma(xf0.y, float(as_type<half>(ushort(0x6400u | ((cw0.x >> 8u) & 0xFFu)))), d0);
          d0 = fma(xf0.z, float(as_type<half>(ushort(0x6400u | ((cw0.x >> 16u) & 0xFFu)))), d0);
          d0 = fma(xf0.w, float(as_type<half>(ushort(0x6400u | (cw0.x >> 24u)))), d0);
          d0 = fma(xf1.x, float(as_type<half>(ushort(0x6400u | (cw0.y & 0xFFu)))), d0);
          d0 = fma(xf1.y, float(as_type<half>(ushort(0x6400u | ((cw0.y >> 8u) & 0xFFu)))), d0);
          d0 = fma(xf1.z, float(as_type<half>(ushort(0x6400u | ((cw0.y >> 16u) & 0xFFu)))), d0);
          d0 = fma(xf1.w, float(as_type<half>(ushort(0x6400u | (cw0.y >> 24u)))), d0);
          float d1 = fma(xf0.x, float(as_type<half>(ushort(0x6400u | (cw1.x & 0xFFu)))), 0.0f);
          d1 = fma(xf0.y, float(as_type<half>(ushort(0x6400u | ((cw1.x >> 8u) & 0xFFu)))), d1);
          d1 = fma(xf0.z, float(as_type<half>(ushort(0x6400u | ((cw1.x >> 16u) & 0xFFu)))), d1);
          d1 = fma(xf0.w, float(as_type<half>(ushort(0x6400u | (cw1.x >> 24u)))), d1);
          d1 = fma(xf1.x, float(as_type<half>(ushort(0x6400u | (cw1.y & 0xFFu)))), d1);
          d1 = fma(xf1.y, float(as_type<half>(ushort(0x6400u | ((cw1.y >> 8u) & 0xFFu)))), d1);
          d1 = fma(xf1.z, float(as_type<half>(ushort(0x6400u | ((cw1.y >> 16u) & 0xFFu)))), d1);
          d1 = fma(xf1.w, float(as_type<half>(ushort(0x6400u | (cw1.y >> 24u)))), d1);
          acc0 = fma(sc0, d0, fma(bi0, lsum, acc0));
          acc1 = fma(sc1, d1, fma(bi1, lsum, acc1));
        }
      }
    } else if (!FAST_Q8_PRETILED && p.router_mode == 0u) {
      device const bfloat *rw = reinterpret_cast<device const bfloat *>(r_codes);
      const uint g_sub = lane >> 3u;
      const uint k_l = lane & 7u;
      for (uint g = 0u; g < groups64; g += 4u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups64) {
          const uint col = cur_g * 64u + k_l * 8u;
          device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x_or_hidden + col);
          float4 xf0, xf1;
          if constexpr (PROLOGUE_NORM) {
            device const bfloat4 *wb4 = reinterpret_cast<device const bfloat4 *>(rms_w + col);
            xf0 = float4(bfloat4(float4(xb4[0]) * inv_rms * (float4(wb4[0]) + off4)));
            xf1 = float4(bfloat4(float4(xb4[1]) * inv_rms * (float4(wb4[1]) + off4)));
          } else {
            xf0 = float4(xb4[0]);
            xf1 = float4(xb4[1]);
          }
          device const bfloat4 *w0b = reinterpret_cast<device const bfloat4 *>(rw + ulong(row_sg + 0u) * p.h + col);
          device const bfloat4 *w1b = reinterpret_cast<device const bfloat4 *>(rw + ulong(row_sg + 1u) * p.h + col);
          const float4 w00 = float4(w0b[0]), w01 = float4(w0b[1]);
          const float4 w10 = float4(w1b[0]), w11 = float4(w1b[1]);
          acc0 = fma(xf0.x, w00.x, fma(xf0.y, w00.y, fma(xf0.z, w00.z, fma(xf0.w, w00.w, acc0))));
          acc0 = fma(xf1.x, w01.x, fma(xf1.y, w01.y, fma(xf1.z, w01.z, fma(xf1.w, w01.w, acc0))));
          acc1 = fma(xf0.x, w10.x, fma(xf0.y, w10.y, fma(xf0.z, w10.z, fma(xf0.w, w10.w, acc1))));
          acc1 = fma(xf1.x, w11.x, fma(xf1.y, w11.y, fma(xf1.z, w11.z, fma(xf1.w, w11.w, acc1))));
        }
      }
    } else if (!FAST_Q8_PRETILED) {
      const uint gs = ((p.router_group_size & 0x7FFFFFFFu) == 128u) ? 128u : 64u;
      const uint sb_stride = p.router_padded_k / gs;
      device const bfloat *scales = reinterpret_cast<device const bfloat *>(r_aux0);
      device const bfloat *biases = reinterpret_cast<device const bfloat *>(r_aux1);
      const uint g_sub = lane >> 4u;
      const uint k_l = lane & 15u;
      for (uint g = 0u; g < groups64; g += 2u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups64) {
          const uint col = cur_g * 64u + k_l * 4u;
          const bfloat4 x_in = *reinterpret_cast<device const bfloat4 *>(x_or_hidden + col);
          float4 xf;
          if constexpr (PROLOGUE_NORM) {
            const bfloat4 w_in = *reinterpret_cast<device const bfloat4 *>(rms_w + col);
            xf = float4(bfloat4(float4(x_in) * inv_rms * (float4(w_in) + off4)));
          } else {
            xf = float4(x_in);
          }
          const float lsum = (xf.x + xf.y) + (xf.z + xf.w);
          const uint g_src = (gs == 128u) ? (cur_g >> 1u) : cur_g;
          const uchar4 cb0 = reinterpret_cast<device const uchar4 *>(
              r_codes + ulong(row_sg + 0u) * p.router_padded_k + cur_g * 64u)[k_l];
          const uchar4 cb1 = reinterpret_cast<device const uchar4 *>(
              r_codes + ulong(row_sg + 1u) * p.router_padded_k + cur_g * 64u)[k_l];
          const float sc0 = float(scales[ulong(row_sg + 0u) * sb_stride + g_src]);
          const float bi0 = float(biases[ulong(row_sg + 0u) * sb_stride + g_src]) - 1024.0f * sc0;
          const float sc1 = float(scales[ulong(row_sg + 1u) * sb_stride + g_src]);
          const float bi1 = float(biases[ulong(row_sg + 1u) * sb_stride + g_src]) - 1024.0f * sc1;
          float d0 = fma(xf.x, float(as_type<half>(ushort(0x6400u | cb0.x))), 0.0f);
          d0 = fma(xf.y, float(as_type<half>(ushort(0x6400u | cb0.y))), d0);
          d0 = fma(xf.z, float(as_type<half>(ushort(0x6400u | cb0.z))), d0);
          d0 = fma(xf.w, float(as_type<half>(ushort(0x6400u | cb0.w))), d0);
          float d1 = fma(xf.x, float(as_type<half>(ushort(0x6400u | cb1.x))), 0.0f);
          d1 = fma(xf.y, float(as_type<half>(ushort(0x6400u | cb1.y))), d1);
          d1 = fma(xf.z, float(as_type<half>(ushort(0x6400u | cb1.z))), d1);
          d1 = fma(xf.w, float(as_type<half>(ushort(0x6400u | cb1.w))), d1);
          acc0 = fma(sc0, d0, fma(bi0, lsum, acc0));
          acc1 = fma(sc1, d1, fma(bi1, lsum, acc1));
        }
      }
    }

    const float v0 = simd_sum(acc0);
    const float v1 = simd_sum(acc1);
    if (lane == 0u) {
      const uint lo16 = uint(as_type<ushort>(bfloat(v0)));
      const uint hi16 = uint(as_type<ushort>(bfloat(v1)));
      atomic_store_explicit(&router_logits_u32[tg.x * 2u + sg],
                            lo16 | (hi16 << 16u), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device);
    uint is_last = 0u;
    if (sg == 0u && lane == 0u) {
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                          thread_scope_device);
      if (atomic_fetch_add_explicit(&moe_tg_done_buf[p.moe_slot], 1u,
                                    memory_order_acq_rel,
                                    mem_flags::mem_device) == 63u) {
        is_last = 1u;
      }
    }
    if (sg == 0u) {
      is_last = simd_broadcast_first(is_last);
      if (is_last != 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                            thread_scope_device);
        if (lane == 0u) {
          atomic_store_explicit(&moe_tg_done_buf[p.moe_slot], 0u,
                                memory_order_relaxed);
        }
        moe9_top8_from_atomic_u32(router_logits_u32, route_ids_out,
                                  route_scores_out, lane);
      }
    }
    return;
  }

  // Concurrent tg.x == 64: computes shared_gate_out[0]
  if (p.sgate_mode != 0u) {
    float sg_acc = 0.0f;
    const uint g_sub = sg * 2u + (lane >> 4u);
    const uint k_l = lane & 15u;
    if (FAST_Q8_PRETILED || p.sgate_mode == 2u) {
      device const uint *sg_sb = reinterpret_cast<device const uint *>(sg_aux0);
      const uint pad_n = max(p.sgate_padded_n, 16u);
      for (uint g = 0u; g < groups64; g += 4u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups64) {
          const uint col = cur_g * 64u + k_l * 4u;
          const bfloat4 x_in = *reinterpret_cast<device const bfloat4 *>(x_or_hidden + col);
          float4 xf;
          if constexpr (PROLOGUE_NORM) {
            const bfloat4 w_in = *reinterpret_cast<device const bfloat4 *>(rms_w + col);
            xf = float4(bfloat4(float4(x_in) * inv_rms * (float4(w_in) + off4)));
          } else {
            xf = float4(x_in);
          }
          const float lsum = (xf.x + xf.y) + (xf.z + xf.w);
          const uint sg_c4 = ((p.sgate_group_size >> 31u) != 0u) ? omlx_m5_pi16(k_l) : k_l;
          const uchar4 cb = reinterpret_cast<device const uchar4 *>(
              sg_codes + ulong(cur_g) * 1024ul)[sg_c4];
          const uint sbp = sg_sb[ulong(cur_g) * pad_n];
          const float sc = as_type<float>((sbp & 0xFFFFu) << 16u);
          const float bi = as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
          float d = fma(xf.x, float(as_type<half>(ushort(0x6400u | cb.x))), 0.0f);
          d = fma(xf.y, float(as_type<half>(ushort(0x6400u | cb.y))), d);
          d = fma(xf.z, float(as_type<half>(ushort(0x6400u | cb.z))), d);
          d = fma(xf.w, float(as_type<half>(ushort(0x6400u | cb.w))), d);
          sg_acc = fma(sc, d, fma(bi, lsum, sg_acc));
        }
      }
    } else if (!FAST_Q8_PRETILED && p.sgate_mode == 1u) {
      device const bfloat *sgw = reinterpret_cast<device const bfloat *>(sg_codes);
      for (uint g = 0u; g < groups64; g += 4u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups64) {
          const uint col = cur_g * 64u + k_l * 4u;
          const bfloat4 x_in = *reinterpret_cast<device const bfloat4 *>(x_or_hidden + col);
          float4 xf;
          if constexpr (PROLOGUE_NORM) {
            const bfloat4 w_in = *reinterpret_cast<device const bfloat4 *>(rms_w + col);
            xf = float4(bfloat4(float4(x_in) * inv_rms * (float4(w_in) + off4)));
          } else {
            xf = float4(x_in);
          }
          const float4 wf = float4(*reinterpret_cast<device const bfloat4 *>(sgw + col));
          sg_acc = fma(xf.x, wf.x, fma(xf.y, wf.y, fma(xf.z, wf.z, fma(xf.w, wf.w, sg_acc))));
        }
      }
    } else if (!FAST_Q8_PRETILED && p.sgate_mode == 3u) {
      const uint gs_s = ((p.sgate_group_size & 0x7FFFFFFFu) == 128u) ? 128u : 64u;
      device const bfloat *scales = reinterpret_cast<device const bfloat *>(sg_aux0);
      device const bfloat *biases = reinterpret_cast<device const bfloat *>(sg_aux1);
      for (uint g = 0u; g < groups64; g += 4u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups64) {
          const uint col = cur_g * 64u + k_l * 4u;
          const bfloat4 x_in = *reinterpret_cast<device const bfloat4 *>(x_or_hidden + col);
          float4 xf;
          if constexpr (PROLOGUE_NORM) {
            const bfloat4 w_in = *reinterpret_cast<device const bfloat4 *>(rms_w + col);
            xf = float4(bfloat4(float4(x_in) * inv_rms * (float4(w_in) + off4)));
          } else {
            xf = float4(x_in);
          }
          const float lsum = (xf.x + xf.y) + (xf.z + xf.w);
          const uchar4 cb = reinterpret_cast<device const uchar4 *>(sg_codes + col)[0];
          const uint g_src = (gs_s == 128u) ? (cur_g >> 1u) : cur_g;
          const float sc = float(scales[g_src]);
          const float bi = float(biases[g_src]) - 1024.0f * sc;
          float d = fma(xf.x, float(as_type<half>(ushort(0x6400u | cb.x))), 0.0f);
          d = fma(xf.y, float(as_type<half>(ushort(0x6400u | cb.y))), d);
          d = fma(xf.z, float(as_type<half>(ushort(0x6400u | cb.z))), d);
          d = fma(xf.w, float(as_type<half>(ushort(0x6400u | cb.w))), d);
          sg_acc = fma(sc, d, fma(bi, lsum, sg_acc));
        }
      }
    }
    sg_acc = simd_sum(sg_acc);
    if (lane == 0u) {
      tg_sg[sg] = sg_acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      shared_gate_out[0] = bfloat(tg_sg[0] + tg_sg[1]);
    }
  }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_moe9_router_q8_pretiled_fused_top8_t1(
    device const bfloat *norm [[buffer(0)]],
    device const uchar *r_codes [[buffer(1)]],
    device const uchar *r_aux0 [[buffer(2)]],
    device const uchar *r_aux1 [[buffer(3)]],
    device const uchar *sg_codes [[buffer(4)]],
    device const uchar *sg_aux0 [[buffer(5)]],
    device const uchar *sg_aux1 [[buffer(6)]],
    device atomic_uint *router_logits_u32 [[buffer(7)]],
    device uint *route_ids_out [[buffer(8)]],
    device bfloat *route_scores_out [[buffer(9)]],
    device bfloat *shared_gate_out [[buffer(10)]],
    device atomic_uint *moe_tg_done_buf [[buffer(11)]],
    constant Moe9RouterFusedTop8Params &p [[buffer(12)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  (void)r_aux1;
  (void)sg_aux1;
  threadgroup float tg_sg[2];
  moe9_router_fused_top8_impl<false, true>(
      norm, nullptr, nullptr, nullptr, r_codes, r_aux0, r_aux1, sg_codes,
      sg_aux0, sg_aux1, router_logits_u32, route_ids_out, route_scores_out,
      shared_gate_out, moe_tg_done_buf, tg_sg, p, tid, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_moe9_router_qmv_fused_top8_t1(
    device const bfloat *norm [[buffer(0)]],
    device const uchar *r_codes [[buffer(1)]],
    device const uchar *r_aux0 [[buffer(2)]],
    device const uchar *r_aux1 [[buffer(3)]],
    device const uchar *sg_codes [[buffer(4)]],
    device const uchar *sg_aux0 [[buffer(5)]],
    device const uchar *sg_aux1 [[buffer(6)]],
    device atomic_uint *router_logits_u32 [[buffer(7)]],
    device uint *route_ids_out [[buffer(8)]],
    device bfloat *route_scores_out [[buffer(9)]],
    device bfloat *shared_gate_out [[buffer(10)]],
    device atomic_uint *moe_tg_done_buf [[buffer(11)]],
    constant Moe9RouterFusedTop8Params &p [[buffer(12)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float tg_sg[2];
  moe9_router_fused_top8_impl<false, false>(
      norm, nullptr, nullptr, nullptr, r_codes, r_aux0, r_aux1, sg_codes,
      sg_aux0, sg_aux1, router_logits_u32, route_ids_out, route_scores_out,
      shared_gate_out, moe_tg_done_buf, tg_sg, p, tid, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_moe9_router_q8_pretiled_norm_fused_top8_t1(
    device const bfloat *hidden [[buffer(0)]],
    device const bfloat *rms_w [[buffer(1)]],
    device const uint *rms_sq_buf [[buffer(2)]],
    device bfloat *norm_out [[buffer(3)]],
    device const uchar *r_codes [[buffer(4)]],
    device const uchar *r_aux0 [[buffer(5)]],
    device const uchar *r_aux1 [[buffer(6)]],
    device const uchar *sg_codes [[buffer(7)]],
    device const uchar *sg_aux0 [[buffer(8)]],
    device const uchar *sg_aux1 [[buffer(9)]],
    device atomic_uint *router_logits_u32 [[buffer(10)]],
    device uint *route_ids_out [[buffer(11)]],
    device bfloat *route_scores_out [[buffer(12)]],
    device bfloat *shared_gate_out [[buffer(13)]],
    device atomic_uint *moe_tg_done_buf [[buffer(14)]],
    constant Moe9RouterFusedTop8Params &p [[buffer(15)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  (void)r_aux1;
  (void)sg_aux1;
  threadgroup float tg_sg[2];
  moe9_router_fused_top8_impl<true, true>(
      hidden, rms_w, rms_sq_buf, norm_out, r_codes, r_aux0, r_aux1, sg_codes,
      sg_aux0, sg_aux1, router_logits_u32, route_ids_out, route_scores_out,
      shared_gate_out, moe_tg_done_buf, tg_sg, p, tid, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_moe9_router_qmv_norm_fused_top8_t1(
    device const bfloat *hidden [[buffer(0)]],
    device const bfloat *rms_w [[buffer(1)]],
    device const uint *rms_sq_buf [[buffer(2)]],
    device bfloat *norm_out [[buffer(3)]],
    device const uchar *r_codes [[buffer(4)]],
    device const uchar *r_aux0 [[buffer(5)]],
    device const uchar *r_aux1 [[buffer(6)]],
    device const uchar *sg_codes [[buffer(7)]],
    device const uchar *sg_aux0 [[buffer(8)]],
    device const uchar *sg_aux1 [[buffer(9)]],
    device atomic_uint *router_logits_u32 [[buffer(10)]],
    device uint *route_ids_out [[buffer(11)]],
    device bfloat *route_scores_out [[buffer(12)]],
    device bfloat *shared_gate_out [[buffer(13)]],
    device atomic_uint *moe_tg_done_buf [[buffer(14)]],
    constant Moe9RouterFusedTop8Params &p [[buffer(15)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float tg_sg[2];
  moe9_router_fused_top8_impl<true, false>(
      hidden, rms_w, rms_sq_buf, norm_out, r_codes, r_aux0, r_aux1, sg_codes,
      sg_aux0, sg_aux1, router_logits_u32, route_ids_out, route_scores_out,
      shared_gate_out, moe_tg_done_buf, tg_sg, p, tid, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(96)]]
kernel void omlx_m5_moe9_mxfp4_kl16_down_sk3_r8_add_sq_t1(
    device const bfloat *mid_in [[buffer(0)]],
    device const uint *route_ids [[buffer(1)]],
    device const bfloat *route_scores [[buffer(2)]],
    device const bfloat *shared_gate_buf [[buffer(3)]],
    device const bfloat *norm_in [[buffer(4)]],
    device const uchar *routed_dc [[buffer(5)]],
    device const uchar *routed_ds [[buffer(6)]],
    device const uchar *shared_dc [[buffer(7)]],
    device const uchar *shared_ds [[buffer(8)]],
    device bfloat *hidden_inout [[buffer(9)]],
    device atomic_uint *rms_sq_buf [[buffer(10)]],
    constant Moe9GemmParams &p [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row_base = tg.x * 8u;
  if (row_base >= p.h || sg >= 3u) {
    return;
  }

  threadgroup float sg_gate_part[3];
  threadgroup float tg_red[3][8];
  threadgroup float tg_shared[8];

  float gate_logit = 0.0f;
  if ((p.flags & 1u) != 0u) {
    const uint tid = sg * 32u + lane;
    const uint h4 = p.h >> 2u;
    device const bfloat4 *gw4 = reinterpret_cast<device const bfloat4 *>(shared_gate_buf);
    device const bfloat4 *xn4 = reinterpret_cast<device const bfloat4 *>(norm_in);
    float g_dot = 0.0f;
    for (uint i = tid; i < h4; i += 96u) {
      g_dot += dot(float4(gw4[i]), float4(xn4[i]));
    }
    g_dot = simd_sum(g_dot);
    if (lane == 0u) sg_gate_part[sg] = g_dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gate_logit = float(bfloat(sg_gate_part[0] + sg_gate_part[1] + sg_gate_part[2]));
  } else {
    gate_logit = float(shared_gate_buf[0]);
  }

  const uint b_sub = lane >> 4u;
  const uint k_l = lane & 15u;
  const uint sub32 = k_l >> 2u;
  const uint blocks = p.f >> 7u;

  const ulong r_c_stride = ulong(p.routed_padded_k >> 1u);
  const ulong r_s_stride = ulong(p.routed_padded_k >> 5u);
  const ulong s_c_stride = ulong(p.shared_padded_k >> 1u);
  const ulong s_s_stride = ulong(p.shared_padded_k >> 5u);

  float partial_routed[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float shared_vals[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  const uint s0 = sg * 3u;
  for (uint slot = s0; slot < s0 + 3u; ++slot) {
    if (slot > p.top_k) continue;

    uint exp_id = 0u;
    float w_score = 1.0f;
    if (slot < p.top_k) {
      exp_id = route_ids[slot];
      w_score = float(route_scores[slot]);
      if (exp_id >= p.num_experts || w_score == 0.0f) {
        continue;
      }
    }

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    device const bfloat *xm = mid_in + ulong(slot) * p.f;

    const bool do_fwht =
        (slot < p.top_k) ? ((p.flags & 4u) != 0u) : ((p.flags & 8u) != 0u);
    for (uint blk = 0u; blk < blocks; blk += 2u) {
      const uint cur_blk = blk + b_sub;
      float4 xf0 = float4(0.0f);
      float4 xf1 = float4(0.0f);
      if (cur_blk < blocks) {
        device const bfloat4 *xb =
            reinterpret_cast<device const bfloat4 *>(xm + cur_blk * 128u + k_l * 8u);
        xf0 = float4(xb[0]);
        xf1 = float4(xb[1]);
      }
      if (do_fwht) {
        omlx_m5_fwht64_sub8(xf0, xf1, lane);
      }
      if (cur_blk < blocks) {
        const half4 h0 = half4(xf0);
        const half4 h1 = half4(xf1);

        if (slot < p.top_k) {
          const ulong exp_row0 = ulong(exp_id) * p.h + row_base;
#pragma clang loop unroll(full)
          for (uint r = 0u; r < 8u; ++r) {
            if (row_base + r < p.h) {
              const ulong row_idx = exp_row0 + r;
              const uint w = reinterpret_cast<device const uint *>(
                  routed_dc + row_idx * r_c_stride + cur_blk * 64ul)[k_l];
              const float sc = e8m0_to_float(
                  (routed_ds + row_idx * r_s_stride + cur_blk * 4ul)[sub32]);
              const half d =
                  h0.x * moe9_fp4_to_h16(w) + h0.y * moe9_fp4_to_h16(w >> 4u) +
                  h0.z * moe9_fp4_to_h16(w >> 8u) + h0.w * moe9_fp4_to_h16(w >> 12u) +
                  h1.x * moe9_fp4_to_h16(w >> 16u) + h1.y * moe9_fp4_to_h16(w >> 20u) +
                  h1.z * moe9_fp4_to_h16(w >> 24u) + h1.w * moe9_fp4_to_h16(w >> 28u);
              acc[r] = fma(float(d), sc, acc[r]);
            }
          }
        } else if (p.shared_tiled != 0u) {
          const uint tile_n = row_base >> 4u;
          const uint rn0 = row_base & 15u;
          const ulong idx = ulong(tile_n) * blocks + cur_blk;
#pragma clang loop unroll(full)
          for (uint r = 0u; r < 8u; ++r) {
            if (row_base + r < p.h) {
              const uint rn = rn0 + r;
              const uint w = reinterpret_cast<device const uint *>(
                  shared_dc + idx * 1024ul + rn * 64ul)[k_l];
              const float sc = e8m0_to_float(
                  (shared_ds + idx * 64ul + rn * 4ul)[sub32]);
              const half d =
                  h0.x * moe9_fp4_to_h16(w) + h0.y * moe9_fp4_to_h16(w >> 4u) +
                  h0.z * moe9_fp4_to_h16(w >> 8u) + h0.w * moe9_fp4_to_h16(w >> 12u) +
                  h1.x * moe9_fp4_to_h16(w >> 16u) + h1.y * moe9_fp4_to_h16(w >> 20u) +
                  h1.z * moe9_fp4_to_h16(w >> 24u) + h1.w * moe9_fp4_to_h16(w >> 28u);
              acc[r] = fma(float(d), sc, acc[r]);
            }
          }
        } else {
#pragma clang loop unroll(full)
          for (uint r = 0u; r < 8u; ++r) {
            const uint row = row_base + r;
            if (row < p.h) {
              const uint w = reinterpret_cast<device const uint *>(
                  shared_dc + ulong(row) * s_c_stride + cur_blk * 64ul)[k_l];
              const float sc = e8m0_to_float(
                  (shared_ds + ulong(row) * s_s_stride + cur_blk * 4ul)[sub32]);
              const half d =
                  h0.x * moe9_fp4_to_h16(w) + h0.y * moe9_fp4_to_h16(w >> 4u) +
                  h0.z * moe9_fp4_to_h16(w >> 8u) + h0.w * moe9_fp4_to_h16(w >> 12u) +
                  h1.x * moe9_fp4_to_h16(w >> 16u) + h1.y * moe9_fp4_to_h16(w >> 20u) +
                  h1.z * moe9_fp4_to_h16(w >> 24u) + h1.w * moe9_fp4_to_h16(w >> 28u);
              acc[r] = fma(float(d), sc, acc[r]);
            }
          }
        }
      }
    }

#pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
      const float s = simd_sum(acc[r]);
      if (lane == 0u) {
        if (slot < p.top_k) {
          partial_routed[r] += float(bfloat(s * w_score));
        } else {
          shared_vals[r] = float(bfloat(s));
        }
      }
    }
  }

  if (lane == 0u) {
#pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
      tg_red[sg][r] = partial_routed[r];
      if (sg == 2u) {
        tg_shared[r] = shared_vals[r];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float sq_lane = 0.0f;
    if (lane < 8u && row_base + lane < p.h) {
      const uint col = row_base + lane;
      const bfloat routed_bf16 =
          bfloat(tg_red[0][lane] + tg_red[1][lane] + tg_red[2][lane]);
      const float shared_scale = 1.0f / (1.0f + exp(-gate_logit));
      const bfloat delta_bf =
          bfloat(float(routed_bf16) + shared_scale * tg_shared[lane]);
      const bfloat h_new = bfloat(float(hidden_inout[col]) + float(delta_bf));
      hidden_inout[col] = h_new;
      const float hf = float(h_new);
      sq_lane = hf * hf;
    }
    const float tg_sq = simd_sum(sq_lane);
    if (lane == 0u) {
      omlx_m5_rms_sq_atomic_add(rms_sq_buf, p.flags >> 8u, tg_sq);
    }
  }
}

// ===========================================================================
// v0.8.0-m5rt.14 Zero-Spill Batched 9-Expert MoE (B in [2, 8], 3 dispatches/L)
//   Dispatch 1: omlx_m5_moe9_router_{q8_pretiled,qmv}[_norm]_fused_top8_bt
//               grid=(65*64, B, 1), tg=(64, 1, 1), self-resetting moe_tg_done_buf
//   Dispatch 2: omlx_m5_moe9_mxfp4_kl16_swiglu_bt
//               grid=((F+3)/4*64, 9*B, 1), tg=(64, 1, 1), 4 KiB tg_x cooperative load
//   Dispatch 3: omlx_m5_moe9_mxfp4_kl16_down_sk3_r8[_add_sq]_bt
//               grid=((H+7)/8*96, B, 1), tg=(96, 1, 1), scalar registers (0 alloca)
// ===========================================================================

struct Moe9RouterFusedTop8BtParams {
  uint h;
  uint router_padded_k;
  uint router_group_size;
  uint router_mode;
  uint sgate_padded_k;
  uint sgate_group_size;
  uint sgate_padded_n;
  uint sgate_mode;
  uint sq_slot;
  uint moe_slot;
  float inv_h;
  float eps;
  float w_off;
  uint rows;
};

struct Moe9GemmBtParams {
  uint f;               // intermediate size (e.g. 512, multiple of 16)
  uint h;               // hidden size (e.g. 2048, multiple of 128)
  uint routed_padded_k; // gw.padded_k (Up) or dw.padded_k (Down)
  uint shared_padded_k; // shared_gw.padded_k (Up) or shared_dw.padded_k (Down) when shared_tiled == 0
  uint shared_tiled;    // 1 = mx_nax_tiled_bk128_v1 (BN=16), 0 = mx_rowsplit_k128_v1
  uint num_experts;     // 256
  uint top_k;           // 8
  uint flags;           // Down flags: bit 0 = inline BF16 shared_gate dot, bit 1 = add residual; add_sq: bits 8..31 = sq_slot
  uint rows;            // B in [1, 8]
};

inline half moe9_dot8_fp4_h16(half4 h0, half4 h1, uint w) {
  return h0.x * moe9_fp4_to_h16(w) + h0.y * moe9_fp4_to_h16(w >> 4u) +
         h0.z * moe9_fp4_to_h16(w >> 8u) + h0.w * moe9_fp4_to_h16(w >> 12u) +
         h1.x * moe9_fp4_to_h16(w >> 16u) + h1.y * moe9_fp4_to_h16(w >> 20u) +
         h1.z * moe9_fp4_to_h16(w >> 24u) + h1.w * moe9_fp4_to_h16(w >> 28u);
}

inline float moe9_mxfp4_row_dot_acc(
    device const uchar *codes,
    device const uchar *scales,
    ulong c_off,
    ulong s_off,
    uint k_l,
    uint sub32,
    half4 h0,
    half4 h1,
    float acc) {
  const uint w = reinterpret_cast<device const uint *>(codes + c_off)[k_l];
  const float sc = e8m0_to_float((scales + s_off)[sub32]);
  const half d = moe9_dot8_fp4_h16(h0, h1, w);
  return fma(float(d), sc, acc);
}

inline uint moe9_bf16_sort_key(ushort raw, uint expert_id) {
  const uint bf = ((raw & 0x7FFFu) == 0u) ? 0u : uint(raw);
  const uint key16 = (bf & 0x8000u) ? ((~bf) & 0xFFFFu) : (bf | 0x8000u);
  return (key16 << 16u) | 0x0100u | expert_id;
}

__attribute__((always_inline))
inline void moe9_fast_pick_one(
    thread uint &p0, thread uint &p1, thread uint &p2, thread uint &p3,
    thread uint &p4, thread uint &p5, thread uint &p6, thread uint &p7,
    uint base,
    thread float &out_sel,
    thread uint &out_id) {
  const uint best_p = max(max(max(p0, p1), max(p2, p3)),
                          max(max(p4, p5), max(p6, p7)));
  const uint win_p = simd_max(best_p);
  const uint winner = win_p & 0xFFu;
  const uint win_key16 = win_p >> 16u;
  const uint orig_bf = (win_key16 & 0x8000u) ? (win_key16 & 0x7FFFu)
                                             : ((~win_key16) & 0xFFFFu);
  out_sel = as_type<float>(orig_bf << 16u);
  out_id = winner;
  if (winner == base + 0u) p0 = 0u;
  if (winner == base + 1u) p1 = 0u;
  if (winner == base + 2u) p2 = 0u;
  if (winner == base + 3u) p3 = 0u;
  if (winner == base + 4u) p4 = 0u;
  if (winner == base + 5u) p5 = 0u;
  if (winner == base + 6u) p6 = 0u;
  if (winner == base + 7u) p7 = 0u;
}

__attribute__((always_inline))
inline void moe9_nan_cand(
    float val,
    uint idx,
    uint taken_mask,
    thread int &tier,
    thread float &best,
    thread uint &best_local) {
  if ((taken_mask & (1u << idx)) != 0u) {
    return;
  }
  const int ct = isnan(val) ? 0 : 1;
  const float cv = (ct == 1) ? val : -INFINITY;
  if (ct > tier || (ct == tier && cv >= best)) {
    tier = ct;
    best = cv;
    best_local = idx;
  }
}

__attribute__((always_inline))
inline void moe9_nan_pick_one(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7,
    thread uint &taken_mask,
    uint lane,
    thread float &out_sel,
    thread uint &out_id) {
  int tier = -1;
  float best = -INFINITY;
  uint best_local = 0u;
  moe9_nan_cand(v0, 0u, taken_mask, tier, best, best_local);
  moe9_nan_cand(v1, 1u, taken_mask, tier, best, best_local);
  moe9_nan_cand(v2, 2u, taken_mask, tier, best, best_local);
  moe9_nan_cand(v3, 3u, taken_mask, tier, best, best_local);
  moe9_nan_cand(v4, 4u, taken_mask, tier, best, best_local);
  moe9_nan_cand(v5, 5u, taken_mask, tier, best, best_local);
  moe9_nan_cand(v6, 6u, taken_mask, tier, best, best_local);
  moe9_nan_cand(v7, 7u, taken_mask, tier, best, best_local);
  const int global_tier = simd_max(tier);
  if (global_tier < 0) {
    out_sel = -INFINITY;
    out_id = 0u;
    return;
  }
  const bool in_tier = (tier == global_tier);
  const float maximum = simd_max(in_tier ? best : -INFINITY);
  const bool is_best = in_tier && (best == maximum);
  const uint id = lane * 8u + best_local;
  const uint winner = simd_max(is_best ? id : 0u);
  if (is_best && id == winner) {
    taken_mask |= (1u << best_local);
  }
  out_sel = (global_tier == 1) ? maximum : -INFINITY;
  out_id = winner;
}

inline float moe9_softmax_prob(float val, float max_logit) {
  if (max_logit == -INFINITY || isnan(max_logit) || isnan(val)) {
    return 0.0f;
  }
  if (max_logit == INFINITY) {
    return val == INFINITY ? 1.0f : 0.0f;
  }
  return val == -INFINITY ? 0.0f : exp(val - max_logit);
}

// Zero-alloca warp-register top-8 selection + softmax matching moe9_top8_from_atomic_u32 bit-for-bit.
inline void moe9_top8_from_atomic_u32_nospill(
    device atomic_uint *logits_u32,
    device uint *indices,
    device bfloat *scores,
    uint lane) {
  const uint u0 = atomic_load_explicit(&logits_u32[lane * 4u + 0u], memory_order_relaxed);
  const uint u1 = atomic_load_explicit(&logits_u32[lane * 4u + 1u], memory_order_relaxed);
  const uint u2 = atomic_load_explicit(&logits_u32[lane * 4u + 2u], memory_order_relaxed);
  const uint u3 = atomic_load_explicit(&logits_u32[lane * 4u + 3u], memory_order_relaxed);
  const ushort r0 = ushort(u0 & 0xFFFFu), r1 = ushort(u0 >> 16u);
  const ushort r2 = ushort(u1 & 0xFFFFu), r3 = ushort(u1 >> 16u);
  const ushort r4 = ushort(u2 & 0xFFFFu), r5 = ushort(u2 >> 16u);
  const ushort r6 = ushort(u3 & 0xFFFFu), r7 = ushort(u3 >> 16u);

  const bool local_nan =
      ((r0 & 0x7FFFu) > 0x7F80u) || ((r1 & 0x7FFFu) > 0x7F80u) ||
      ((r2 & 0x7FFFu) > 0x7F80u) || ((r3 & 0x7FFFu) > 0x7F80u) ||
      ((r4 & 0x7FFFu) > 0x7F80u) || ((r5 & 0x7FFFu) > 0x7F80u) ||
      ((r6 & 0x7FFFu) > 0x7F80u) || ((r7 & 0x7FFFu) > 0x7F80u);

  float sel0 = 0.0f, sel1 = 0.0f, sel2 = 0.0f, sel3 = 0.0f;
  float sel4 = 0.0f, sel5 = 0.0f, sel6 = 0.0f, sel7 = 0.0f;
  uint id0 = 0u, id1 = 0u, id2 = 0u, id3 = 0u;
  uint id4 = 0u, id5 = 0u, id6 = 0u, id7 = 0u;

  if (!simd_any(local_nan)) {
    const uint base = lane * 8u;
    uint p0 = moe9_bf16_sort_key(r0, base + 0u);
    uint p1 = moe9_bf16_sort_key(r1, base + 1u);
    uint p2 = moe9_bf16_sort_key(r2, base + 2u);
    uint p3 = moe9_bf16_sort_key(r3, base + 3u);
    uint p4 = moe9_bf16_sort_key(r4, base + 4u);
    uint p5 = moe9_bf16_sort_key(r5, base + 5u);
    uint p6 = moe9_bf16_sort_key(r6, base + 6u);
    uint p7 = moe9_bf16_sort_key(r7, base + 7u);
    moe9_fast_pick_one(p0, p1, p2, p3, p4, p5, p6, p7, base, sel0, id0);
    moe9_fast_pick_one(p0, p1, p2, p3, p4, p5, p6, p7, base, sel1, id1);
    moe9_fast_pick_one(p0, p1, p2, p3, p4, p5, p6, p7, base, sel2, id2);
    moe9_fast_pick_one(p0, p1, p2, p3, p4, p5, p6, p7, base, sel3, id3);
    moe9_fast_pick_one(p0, p1, p2, p3, p4, p5, p6, p7, base, sel4, id4);
    moe9_fast_pick_one(p0, p1, p2, p3, p4, p5, p6, p7, base, sel5, id5);
    moe9_fast_pick_one(p0, p1, p2, p3, p4, p5, p6, p7, base, sel6, id6);
    moe9_fast_pick_one(p0, p1, p2, p3, p4, p5, p6, p7, base, sel7, id7);
  } else {
    const float v0 = as_type<float>(uint(r0) << 16u);
    const float v1 = as_type<float>(uint(r1) << 16u);
    const float v2 = as_type<float>(uint(r2) << 16u);
    const float v3 = as_type<float>(uint(r3) << 16u);
    const float v4 = as_type<float>(uint(r4) << 16u);
    const float v5 = as_type<float>(uint(r5) << 16u);
    const float v6 = as_type<float>(uint(r6) << 16u);
    const float v7 = as_type<float>(uint(r7) << 16u);
    uint taken_mask = 0u;
    moe9_nan_pick_one(v0, v1, v2, v3, v4, v5, v6, v7, taken_mask, lane, sel0, id0);
    moe9_nan_pick_one(v0, v1, v2, v3, v4, v5, v6, v7, taken_mask, lane, sel1, id1);
    moe9_nan_pick_one(v0, v1, v2, v3, v4, v5, v6, v7, taken_mask, lane, sel2, id2);
    moe9_nan_pick_one(v0, v1, v2, v3, v4, v5, v6, v7, taken_mask, lane, sel3, id3);
    moe9_nan_pick_one(v0, v1, v2, v3, v4, v5, v6, v7, taken_mask, lane, sel4, id4);
    moe9_nan_pick_one(v0, v1, v2, v3, v4, v5, v6, v7, taken_mask, lane, sel5, id5);
    moe9_nan_pick_one(v0, v1, v2, v3, v4, v5, v6, v7, taken_mask, lane, sel6, id6);
    moe9_nan_pick_one(v0, v1, v2, v3, v4, v5, v6, v7, taken_mask, lane, sel7, id7);
  }

  if (lane == 0u) {
    const float max_logit = sel0;
    const float q0 = moe9_softmax_prob(sel0, max_logit);
    const float q1 = moe9_softmax_prob(sel1, max_logit);
    const float q2 = moe9_softmax_prob(sel2, max_logit);
    const float q3 = moe9_softmax_prob(sel3, max_logit);
    const float q4 = moe9_softmax_prob(sel4, max_logit);
    const float q5 = moe9_softmax_prob(sel5, max_logit);
    const float q6 = moe9_softmax_prob(sel6, max_logit);
    const float q7 = moe9_softmax_prob(sel7, max_logit);
    const float sum = ((((((q0 + q1) + q2) + q3) + q4) + q5) + q6) + q7;
    const bool ok = (sum > 0.0f && isfinite(sum));
    indices[0] = id0; scores[0] = ok ? bfloat(q0 / sum) : bfloat(0.0f);
    indices[1] = id1; scores[1] = ok ? bfloat(q1 / sum) : bfloat(0.0f);
    indices[2] = id2; scores[2] = ok ? bfloat(q2 / sum) : bfloat(0.0f);
    indices[3] = id3; scores[3] = ok ? bfloat(q3 / sum) : bfloat(0.0f);
    indices[4] = id4; scores[4] = ok ? bfloat(q4 / sum) : bfloat(0.0f);
    indices[5] = id5; scores[5] = ok ? bfloat(q5 / sum) : bfloat(0.0f);
    indices[6] = id6; scores[6] = ok ? bfloat(q6 / sum) : bfloat(0.0f);
    indices[7] = id7; scores[7] = ok ? bfloat(q7 / sum) : bfloat(0.0f);
  }
}

template <bool PROLOGUE_NORM, bool FAST_Q8_PRETILED>
inline void moe9_router_fused_top8_bt_impl(
    device const bfloat *x_or_hidden,
    device const bfloat *rms_w,
    device const uint *rms_sq_buf,
    device bfloat *norm_out,
    device const uchar *r_codes,
    device const uchar *r_aux0,
    device const uchar *r_aux1,
    device const uchar *sg_codes,
    device const uchar *sg_aux0,
    device const uchar *sg_aux1,
    device atomic_uint *router_logits_u32,
    device uint *route_ids_out,
    device bfloat *route_scores_out,
    device bfloat *shared_gate_out,
    device atomic_uint *moe_tg_done_buf,
    threadgroup float (&tg_sg)[2],
    constant Moe9RouterFusedTop8BtParams &p,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  const uint b = tg.y;
  if (b >= p.rows) {
    return;
  }
  if constexpr (FAST_Q8_PRETILED) {
    (void)r_aux1;
    (void)sg_aux1;
  }

  device const bfloat *x_row = x_or_hidden + ulong(b) * p.h;
  float inv_rms = 1.0f;
  float4 off4 = float4(0.0f);
  if constexpr (PROLOGUE_NORM) {
    inv_rms = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot * 8u + b) * p.inv_h + p.eps);
    off4 = float4(p.w_off);
    const uint norm_col4 = tg.x * 64u + tid;
    if (norm_col4 < (p.h >> 2u)) {
      device const bfloat4 *hv4 = reinterpret_cast<device const bfloat4 *>(x_row);
      device const bfloat4 *wv4 = reinterpret_cast<device const bfloat4 *>(rms_w);
      device bfloat4 *nv4 =
          reinterpret_cast<device bfloat4 *>(norm_out + ulong(b) * p.h);
      nv4[norm_col4] =
          bfloat4(float4(hv4[norm_col4]) * inv_rms * (float4(wv4[norm_col4]) + off4));
    }
  } else {
    (void)rms_w;
    (void)rms_sq_buf;
    (void)norm_out;
  }

  const uint groups64 = p.h >> 6u;
  if (tg.x < 64u) {
    const uint row_sg = (tg.x * 2u + sg) * 2u;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (FAST_Q8_PRETILED || p.router_mode == 1u) {
      device const uint *sb = reinterpret_cast<device const uint *>(r_aux0);
      const uint tile_n = row_sg >> 4u;
      const uint rn0 = row_sg & 15u;
      const ulong tile_base = ulong(tile_n) * groups64;
      const uint g_sub = lane >> 3u;
      const uint k_l = lane & 7u;
      for (uint g = 0u; g < groups64; g += 4u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups64) {
          const uint col = cur_g * 64u + k_l * 8u;
          device const bfloat4 *xb4 =
              reinterpret_cast<device const bfloat4 *>(x_row + col);
          float4 xf0, xf1;
          if constexpr (PROLOGUE_NORM) {
            device const bfloat4 *wb4 =
                reinterpret_cast<device const bfloat4 *>(rms_w + col);
            xf0 = float4(bfloat4(float4(xb4[0]) * inv_rms * (float4(wb4[0]) + off4)));
            xf1 = float4(bfloat4(float4(xb4[1]) * inv_rms * (float4(wb4[1]) + off4)));
          } else {
            xf0 = float4(xb4[0]);
            xf1 = float4(xb4[1]);
          }
          const float lsum = ((xf0.x + xf0.y) + (xf0.z + xf0.w)) +
                             ((xf1.x + xf1.y) + (xf1.z + xf1.w));
          const ulong idx = tile_base + cur_g;
          device const uchar *c_tile = r_codes + idx * 1024ul;
          const bool r_lane_v2 = (p.router_group_size >> 31u) != 0u;
          const uint c4_0 = r_lane_v2 ? omlx_m5_pi16(k_l * 2u) : (k_l * 2u);
          const uint c4_1 = r_lane_v2 ? omlx_m5_pi16(k_l * 2u + 1u) : (k_l * 2u + 1u);
          device const uint *r0_u32 = reinterpret_cast<device const uint *>(
              c_tile + ulong(rn0 + 0u) * 64ul);
          device const uint *r1_u32 = reinterpret_cast<device const uint *>(
              c_tile + ulong(rn0 + 1u) * 64ul);
          const uint2 cw0 = uint2(r0_u32[c4_0], r0_u32[c4_1]);
          const uint2 cw1 = uint2(r1_u32[c4_0], r1_u32[c4_1]);
          const uint sbp0 = sb[ulong(cur_g) * 256ul + row_sg + 0u];
          const uint sbp1 = sb[ulong(cur_g) * 256ul + row_sg + 1u];
          const float sc0 = as_type<float>((sbp0 & 0xFFFFu) << 16u);
          const float bi0 = as_type<float>(sbp0 & 0xFFFF0000u) - 1024.0f * sc0;
          const float sc1 = as_type<float>((sbp1 & 0xFFFFu) << 16u);
          const float bi1 = as_type<float>(sbp1 & 0xFFFF0000u) - 1024.0f * sc1;
          float d0 = fma(xf0.x, float(as_type<half>(ushort(0x6400u | (cw0.x & 0xFFu)))), 0.0f);
          d0 = fma(xf0.y, float(as_type<half>(ushort(0x6400u | ((cw0.x >> 8u) & 0xFFu)))), d0);
          d0 = fma(xf0.z, float(as_type<half>(ushort(0x6400u | ((cw0.x >> 16u) & 0xFFu)))), d0);
          d0 = fma(xf0.w, float(as_type<half>(ushort(0x6400u | (cw0.x >> 24u)))), d0);
          d0 = fma(xf1.x, float(as_type<half>(ushort(0x6400u | (cw0.y & 0xFFu)))), d0);
          d0 = fma(xf1.y, float(as_type<half>(ushort(0x6400u | ((cw0.y >> 8u) & 0xFFu)))), d0);
          d0 = fma(xf1.z, float(as_type<half>(ushort(0x6400u | ((cw0.y >> 16u) & 0xFFu)))), d0);
          d0 = fma(xf1.w, float(as_type<half>(ushort(0x6400u | (cw0.y >> 24u)))), d0);
          float d1 = fma(xf0.x, float(as_type<half>(ushort(0x6400u | (cw1.x & 0xFFu)))), 0.0f);
          d1 = fma(xf0.y, float(as_type<half>(ushort(0x6400u | ((cw1.x >> 8u) & 0xFFu)))), d1);
          d1 = fma(xf0.z, float(as_type<half>(ushort(0x6400u | ((cw1.x >> 16u) & 0xFFu)))), d1);
          d1 = fma(xf0.w, float(as_type<half>(ushort(0x6400u | (cw1.x >> 24u)))), d1);
          d1 = fma(xf1.x, float(as_type<half>(ushort(0x6400u | (cw1.y & 0xFFu)))), d1);
          d1 = fma(xf1.y, float(as_type<half>(ushort(0x6400u | ((cw1.y >> 8u) & 0xFFu)))), d1);
          d1 = fma(xf1.z, float(as_type<half>(ushort(0x6400u | ((cw1.y >> 16u) & 0xFFu)))), d1);
          d1 = fma(xf1.w, float(as_type<half>(ushort(0x6400u | (cw1.y >> 24u)))), d1);
          acc0 = fma(sc0, d0, fma(bi0, lsum, acc0));
          acc1 = fma(sc1, d1, fma(bi1, lsum, acc1));
        }
      }
    } else if (!FAST_Q8_PRETILED && p.router_mode == 0u) {
      device const bfloat *rw = reinterpret_cast<device const bfloat *>(r_codes);
      const uint g_sub = lane >> 3u;
      const uint k_l = lane & 7u;
      for (uint g = 0u; g < groups64; g += 4u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups64) {
          const uint col = cur_g * 64u + k_l * 8u;
          device const bfloat4 *xb4 =
              reinterpret_cast<device const bfloat4 *>(x_row + col);
          float4 xf0, xf1;
          if constexpr (PROLOGUE_NORM) {
            device const bfloat4 *wb4 =
                reinterpret_cast<device const bfloat4 *>(rms_w + col);
            xf0 = float4(bfloat4(float4(xb4[0]) * inv_rms * (float4(wb4[0]) + off4)));
            xf1 = float4(bfloat4(float4(xb4[1]) * inv_rms * (float4(wb4[1]) + off4)));
          } else {
            xf0 = float4(xb4[0]);
            xf1 = float4(xb4[1]);
          }
          device const bfloat4 *w0b = reinterpret_cast<device const bfloat4 *>(
              rw + ulong(row_sg + 0u) * p.h + col);
          device const bfloat4 *w1b = reinterpret_cast<device const bfloat4 *>(
              rw + ulong(row_sg + 1u) * p.h + col);
          const float4 w00 = float4(w0b[0]), w01 = float4(w0b[1]);
          const float4 w10 = float4(w1b[0]), w11 = float4(w1b[1]);
          acc0 = fma(xf0.x, w00.x, fma(xf0.y, w00.y, fma(xf0.z, w00.z, fma(xf0.w, w00.w, acc0))));
          acc0 = fma(xf1.x, w01.x, fma(xf1.y, w01.y, fma(xf1.z, w01.z, fma(xf1.w, w01.w, acc0))));
          acc1 = fma(xf0.x, w10.x, fma(xf0.y, w10.y, fma(xf0.z, w10.z, fma(xf0.w, w10.w, acc1))));
          acc1 = fma(xf1.x, w11.x, fma(xf1.y, w11.y, fma(xf1.z, w11.z, fma(xf1.w, w11.w, acc1))));
        }
      }
    } else if (!FAST_Q8_PRETILED) {
      const uint gs = ((p.router_group_size & 0x7FFFFFFFu) == 128u) ? 128u : 64u;
      const uint sb_stride = p.router_padded_k / gs;
      device const bfloat *scales = reinterpret_cast<device const bfloat *>(r_aux0);
      device const bfloat *biases = reinterpret_cast<device const bfloat *>(r_aux1);
      const uint g_sub = lane >> 4u;
      const uint k_l = lane & 15u;
      for (uint g = 0u; g < groups64; g += 2u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups64) {
          const uint col = cur_g * 64u + k_l * 4u;
          const bfloat4 x_in = *reinterpret_cast<device const bfloat4 *>(x_row + col);
          float4 xf;
          if constexpr (PROLOGUE_NORM) {
            const bfloat4 w_in = *reinterpret_cast<device const bfloat4 *>(rms_w + col);
            xf = float4(bfloat4(float4(x_in) * inv_rms * (float4(w_in) + off4)));
          } else {
            xf = float4(x_in);
          }
          const float lsum = (xf.x + xf.y) + (xf.z + xf.w);
          const uint g_src = (gs == 128u) ? (cur_g >> 1u) : cur_g;
          const uchar4 cb0 = reinterpret_cast<device const uchar4 *>(
              r_codes + ulong(row_sg + 0u) * p.router_padded_k + cur_g * 64u)[k_l];
          const uchar4 cb1 = reinterpret_cast<device const uchar4 *>(
              r_codes + ulong(row_sg + 1u) * p.router_padded_k + cur_g * 64u)[k_l];
          const float sc0 = float(scales[ulong(row_sg + 0u) * sb_stride + g_src]);
          const float bi0 = float(biases[ulong(row_sg + 0u) * sb_stride + g_src]) - 1024.0f * sc0;
          const float sc1 = float(scales[ulong(row_sg + 1u) * sb_stride + g_src]);
          const float bi1 = float(biases[ulong(row_sg + 1u) * sb_stride + g_src]) - 1024.0f * sc1;
          float d0 = fma(xf.x, float(as_type<half>(ushort(0x6400u | cb0.x))), 0.0f);
          d0 = fma(xf.y, float(as_type<half>(ushort(0x6400u | cb0.y))), d0);
          d0 = fma(xf.z, float(as_type<half>(ushort(0x6400u | cb0.z))), d0);
          d0 = fma(xf.w, float(as_type<half>(ushort(0x6400u | cb0.w))), d0);
          float d1 = fma(xf.x, float(as_type<half>(ushort(0x6400u | cb1.x))), 0.0f);
          d1 = fma(xf.y, float(as_type<half>(ushort(0x6400u | cb1.y))), d1);
          d1 = fma(xf.z, float(as_type<half>(ushort(0x6400u | cb1.z))), d1);
          d1 = fma(xf.w, float(as_type<half>(ushort(0x6400u | cb1.w))), d1);
          acc0 = fma(sc0, d0, fma(bi0, lsum, acc0));
          acc1 = fma(sc1, d1, fma(bi1, lsum, acc1));
        }
      }
    }

    device atomic_uint *row_logits_u32 = router_logits_u32 + ulong(b) * 128ul;
    const float v0 = simd_sum(acc0);
    const float v1 = simd_sum(acc1);
    if (lane == 0u) {
      const uint lo16 = uint(as_type<ushort>(bfloat(v0)));
      const uint hi16 = uint(as_type<ushort>(bfloat(v1)));
      atomic_store_explicit(&row_logits_u32[tg.x * 2u + sg],
                            lo16 | (hi16 << 16u), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device);
    uint is_last = 0u;
    const uint done_idx = p.moe_slot * 8u + b;
    if (sg == 0u && lane == 0u) {
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                          thread_scope_device);
      if (atomic_fetch_add_explicit(&moe_tg_done_buf[done_idx], 1u,
                                    memory_order_acq_rel,
                                    mem_flags::mem_device) == 63u) {
        is_last = 1u;
      }
    }
    if (sg == 0u) {
      is_last = simd_broadcast_first(is_last);
      if (is_last != 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                            thread_scope_device);
        if (lane == 0u) {
          atomic_store_explicit(&moe_tg_done_buf[done_idx], 0u,
                                memory_order_relaxed);
        }
        moe9_top8_from_atomic_u32_nospill(row_logits_u32,
                                          route_ids_out + ulong(b) * 8ul,
                                          route_scores_out + ulong(b) * 8ul,
                                          lane);
      }
    }
    return;
  }

  // Concurrent tg.x == 64: computes shared_gate_out[b] for row b
  if (p.sgate_mode != 0u) {
    float sg_acc = 0.0f;
    const uint g_sub = sg * 2u + (lane >> 4u);
    const uint k_l = lane & 15u;
    if (FAST_Q8_PRETILED || p.sgate_mode == 2u) {
      device const uint *sg_sb = reinterpret_cast<device const uint *>(sg_aux0);
      const uint pad_n = max(p.sgate_padded_n, 16u);
      for (uint g = 0u; g < groups64; g += 4u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups64) {
          const uint col = cur_g * 64u + k_l * 4u;
          const bfloat4 x_in = *reinterpret_cast<device const bfloat4 *>(x_row + col);
          float4 xf;
          if constexpr (PROLOGUE_NORM) {
            const bfloat4 w_in = *reinterpret_cast<device const bfloat4 *>(rms_w + col);
            xf = float4(bfloat4(float4(x_in) * inv_rms * (float4(w_in) + off4)));
          } else {
            xf = float4(x_in);
          }
          const float lsum = (xf.x + xf.y) + (xf.z + xf.w);
          const uint sg_c4 = ((p.sgate_group_size >> 31u) != 0u) ? omlx_m5_pi16(k_l) : k_l;
          const uchar4 cb = reinterpret_cast<device const uchar4 *>(
              sg_codes + ulong(cur_g) * 1024ul)[sg_c4];
          const uint sbp = sg_sb[ulong(cur_g) * pad_n];
          const float sc = as_type<float>((sbp & 0xFFFFu) << 16u);
          const float bi = as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
          float d = fma(xf.x, float(as_type<half>(ushort(0x6400u | cb.x))), 0.0f);
          d = fma(xf.y, float(as_type<half>(ushort(0x6400u | cb.y))), d);
          d = fma(xf.z, float(as_type<half>(ushort(0x6400u | cb.z))), d);
          d = fma(xf.w, float(as_type<half>(ushort(0x6400u | cb.w))), d);
          sg_acc = fma(sc, d, fma(bi, lsum, sg_acc));
        }
      }
    } else if (!FAST_Q8_PRETILED && p.sgate_mode == 1u) {
      device const bfloat *sgw = reinterpret_cast<device const bfloat *>(sg_codes);
      for (uint g = 0u; g < groups64; g += 4u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups64) {
          const uint col = cur_g * 64u + k_l * 4u;
          const bfloat4 x_in = *reinterpret_cast<device const bfloat4 *>(x_row + col);
          float4 xf;
          if constexpr (PROLOGUE_NORM) {
            const bfloat4 w_in = *reinterpret_cast<device const bfloat4 *>(rms_w + col);
            xf = float4(bfloat4(float4(x_in) * inv_rms * (float4(w_in) + off4)));
          } else {
            xf = float4(x_in);
          }
          const float4 wf = float4(*reinterpret_cast<device const bfloat4 *>(sgw + col));
          sg_acc = fma(xf.x, wf.x, fma(xf.y, wf.y, fma(xf.z, wf.z, fma(xf.w, wf.w, sg_acc))));
        }
      }
    } else if (!FAST_Q8_PRETILED && p.sgate_mode == 3u) {
      const uint gs_s = ((p.sgate_group_size & 0x7FFFFFFFu) == 128u) ? 128u : 64u;
      device const bfloat *scales = reinterpret_cast<device const bfloat *>(sg_aux0);
      device const bfloat *biases = reinterpret_cast<device const bfloat *>(sg_aux1);
      for (uint g = 0u; g < groups64; g += 4u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups64) {
          const uint col = cur_g * 64u + k_l * 4u;
          const bfloat4 x_in = *reinterpret_cast<device const bfloat4 *>(x_row + col);
          float4 xf;
          if constexpr (PROLOGUE_NORM) {
            const bfloat4 w_in = *reinterpret_cast<device const bfloat4 *>(rms_w + col);
            xf = float4(bfloat4(float4(x_in) * inv_rms * (float4(w_in) + off4)));
          } else {
            xf = float4(x_in);
          }
          const float lsum = (xf.x + xf.y) + (xf.z + xf.w);
          const uchar4 cb = reinterpret_cast<device const uchar4 *>(sg_codes + col)[0];
          const uint g_src = (gs_s == 128u) ? (cur_g >> 1u) : cur_g;
          const float sc = float(scales[g_src]);
          const float bi = float(biases[g_src]) - 1024.0f * sc;
          float d = fma(xf.x, float(as_type<half>(ushort(0x6400u | cb.x))), 0.0f);
          d = fma(xf.y, float(as_type<half>(ushort(0x6400u | cb.y))), d);
          d = fma(xf.z, float(as_type<half>(ushort(0x6400u | cb.z))), d);
          d = fma(xf.w, float(as_type<half>(ushort(0x6400u | cb.w))), d);
          sg_acc = fma(sc, d, fma(bi, lsum, sg_acc));
        }
      }
    }
    sg_acc = simd_sum(sg_acc);
    if (lane == 0u) {
      tg_sg[sg] = sg_acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      shared_gate_out[b] = bfloat(tg_sg[0] + tg_sg[1]);
    }
  }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_moe9_router_q8_pretiled_fused_top8_bt(
    device const bfloat *norm [[buffer(0)]],
    device const uchar *r_codes [[buffer(1)]],
    device const uchar *r_aux0 [[buffer(2)]],
    device const uchar *r_aux1 [[buffer(3)]],
    device const uchar *sg_codes [[buffer(4)]],
    device const uchar *sg_aux0 [[buffer(5)]],
    device const uchar *sg_aux1 [[buffer(6)]],
    device atomic_uint *router_logits_u32 [[buffer(7)]],
    device uint *route_ids_out [[buffer(8)]],
    device bfloat *route_scores_out [[buffer(9)]],
    device bfloat *shared_gate_out [[buffer(10)]],
    device atomic_uint *moe_tg_done_buf [[buffer(11)]],
    constant Moe9RouterFusedTop8BtParams &p [[buffer(12)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  (void)r_aux1;
  (void)sg_aux1;
  threadgroup float tg_sg[2];
  moe9_router_fused_top8_bt_impl<false, true>(
      norm, nullptr, nullptr, nullptr, r_codes, r_aux0, r_aux1, sg_codes,
      sg_aux0, sg_aux1, router_logits_u32, route_ids_out, route_scores_out,
      shared_gate_out, moe_tg_done_buf, tg_sg, p, tid, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_moe9_router_qmv_fused_top8_bt(
    device const bfloat *norm [[buffer(0)]],
    device const uchar *r_codes [[buffer(1)]],
    device const uchar *r_aux0 [[buffer(2)]],
    device const uchar *r_aux1 [[buffer(3)]],
    device const uchar *sg_codes [[buffer(4)]],
    device const uchar *sg_aux0 [[buffer(5)]],
    device const uchar *sg_aux1 [[buffer(6)]],
    device atomic_uint *router_logits_u32 [[buffer(7)]],
    device uint *route_ids_out [[buffer(8)]],
    device bfloat *route_scores_out [[buffer(9)]],
    device bfloat *shared_gate_out [[buffer(10)]],
    device atomic_uint *moe_tg_done_buf [[buffer(11)]],
    constant Moe9RouterFusedTop8BtParams &p [[buffer(12)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float tg_sg[2];
  moe9_router_fused_top8_bt_impl<false, false>(
      norm, nullptr, nullptr, nullptr, r_codes, r_aux0, r_aux1, sg_codes,
      sg_aux0, sg_aux1, router_logits_u32, route_ids_out, route_scores_out,
      shared_gate_out, moe_tg_done_buf, tg_sg, p, tid, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_moe9_router_q8_pretiled_norm_fused_top8_bt(
    device const bfloat *hidden [[buffer(0)]],
    device const bfloat *rms_w [[buffer(1)]],
    device const uint *rms_sq_buf [[buffer(2)]],
    device bfloat *norm_out [[buffer(3)]],
    device const uchar *r_codes [[buffer(4)]],
    device const uchar *r_aux0 [[buffer(5)]],
    device const uchar *r_aux1 [[buffer(6)]],
    device const uchar *sg_codes [[buffer(7)]],
    device const uchar *sg_aux0 [[buffer(8)]],
    device const uchar *sg_aux1 [[buffer(9)]],
    device atomic_uint *router_logits_u32 [[buffer(10)]],
    device uint *route_ids_out [[buffer(11)]],
    device bfloat *route_scores_out [[buffer(12)]],
    device bfloat *shared_gate_out [[buffer(13)]],
    device atomic_uint *moe_tg_done_buf [[buffer(14)]],
    constant Moe9RouterFusedTop8BtParams &p [[buffer(15)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  (void)r_aux1;
  (void)sg_aux1;
  threadgroup float tg_sg[2];
  moe9_router_fused_top8_bt_impl<true, true>(
      hidden, rms_w, rms_sq_buf, norm_out, r_codes, r_aux0, r_aux1, sg_codes,
      sg_aux0, sg_aux1, router_logits_u32, route_ids_out, route_scores_out,
      shared_gate_out, moe_tg_done_buf, tg_sg, p, tid, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_moe9_router_qmv_norm_fused_top8_bt(
    device const bfloat *hidden [[buffer(0)]],
    device const bfloat *rms_w [[buffer(1)]],
    device const uint *rms_sq_buf [[buffer(2)]],
    device bfloat *norm_out [[buffer(3)]],
    device const uchar *r_codes [[buffer(4)]],
    device const uchar *r_aux0 [[buffer(5)]],
    device const uchar *r_aux1 [[buffer(6)]],
    device const uchar *sg_codes [[buffer(7)]],
    device const uchar *sg_aux0 [[buffer(8)]],
    device const uchar *sg_aux1 [[buffer(9)]],
    device atomic_uint *router_logits_u32 [[buffer(10)]],
    device uint *route_ids_out [[buffer(11)]],
    device bfloat *route_scores_out [[buffer(12)]],
    device bfloat *shared_gate_out [[buffer(13)]],
    device atomic_uint *moe_tg_done_buf [[buffer(14)]],
    constant Moe9RouterFusedTop8BtParams &p [[buffer(15)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float tg_sg[2];
  moe9_router_fused_top8_bt_impl<true, false>(
      hidden, rms_w, rms_sq_buf, norm_out, r_codes, r_aux0, r_aux1, sg_codes,
      sg_aux0, sg_aux1, router_logits_u32, route_ids_out, route_scores_out,
      shared_gate_out, moe_tg_done_buf, tg_sg, p, tid, lane, sg, tg);
}

// Dispatch 2: Zero-Spill Batched MXFP4 SwiGLU (grid = ((F+3)/4, 9*B, 1), 64 threads, 4 KiB tg_x).
// Scalar accumulators (0 alloca); supports H <= 2048 in 1 cooperative load and H > 2048 via 2048-elem chunks.
[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_moe9_mxfp4_kl16_swiglu_bt(
    device const bfloat *norm [[buffer(0)]],
    device const uint *route_ids [[buffer(1)]],
    device const uchar *routed_gc [[buffer(2)]],
    device const uchar *routed_gs [[buffer(3)]],
    device const uchar *routed_uc [[buffer(4)]],
    device const uchar *routed_us [[buffer(5)]],
    device const uchar *shared_gc [[buffer(6)]],
    device const uchar *shared_gs [[buffer(7)]],
    device const uchar *shared_uc [[buffer(8)]],
    device const uchar *shared_us [[buffer(9)]],
    device bfloat *mid_out [[buffer(10)]],
    constant Moe9GemmBtParams &p [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint slots = p.top_k + 1u;
  const uint b = tg.y / slots;
  const uint slot = tg.y - b * slots;
  const uint tg_row0 = tg.x * 4u;
  if (b >= p.rows || slot > p.top_k || tg_row0 >= p.f) {
    return;
  }

  uint exp_id = 0u;
  if (slot < p.top_k) {
    exp_id = route_ids[ulong(b) * p.top_k + slot];
    if (exp_id >= p.num_experts) {
      if (tid < 4u && tg_row0 + tid < p.f) {
        mid_out[ulong(tg.y) * p.f + tg_row0 + tid] = bfloat(0.0f);
      }
      return;
    }
  }

  threadgroup bfloat4 tg_x4[512]; // 2048 bfloats = 4 KiB cooperative load

  const uint row_sg = tg_row0 + sg * 2u;
  const bool valid0 = (row_sg + 0u < p.f);
  const bool valid1 = (row_sg + 1u < p.f);
  const uint b_sub = lane >> 4u; // 0..1 (2 blocks of 128 = 256 K-elements per step)
  const uint k_l = lane & 15u;   // 0..15 (8 nibbles = 4 B per lane -> 128 B across 32 lanes)
  const uint sub32 = k_l >> 2u;  // 0..3
  const uint blocks = p.h >> 7u;

  float ag0 = 0.0f, ag1 = 0.0f;
  float au0 = 0.0f, au1 = 0.0f;

  const ulong r_c_stride = ulong(p.routed_padded_k >> 1u);
  const ulong r_s_stride = ulong(p.routed_padded_k >> 5u);
  const ulong s_c_stride = ulong(p.shared_padded_k >> 1u);
  const ulong s_s_stride = ulong(p.shared_padded_k >> 5u);
  device const bfloat *x_row = norm + ulong(b) * p.h;

  for (uint blk_base = 0u; blk_base < blocks; blk_base += 16u) {
    const uint chunk_blks = min(16u, blocks - blk_base);
    const uint chunk_vecs = chunk_blks * 32u;
    device const bfloat4 *x_src4 =
        reinterpret_cast<device const bfloat4 *>(x_row + blk_base * 128u);
    for (uint i = tid; i < chunk_vecs; i += 64u) {
      tg_x4[i] = x_src4[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (slot < p.top_k) {
      const ulong row0 = ulong(exp_id) * p.f + row_sg;
      const ulong row1 = row0 + 1ul;
      for (uint blk = 0u; blk < chunk_blks; blk += 2u) {
        const uint cur_local = blk + b_sub;
        if (cur_local < chunk_blks) {
          const uint cur_blk = blk_base + cur_local;
          const uint x_idx = cur_local * 32u + k_l * 2u;
          const half4 h0 = half4(float4(tg_x4[x_idx + 0u]));
          const half4 h1 = half4(float4(tg_x4[x_idx + 1u]));
          const ulong cb = cur_blk * 64ul;
          const ulong sb = cur_blk * 4ul;
          if (valid0) {
            ag0 = moe9_mxfp4_row_dot_acc(routed_gc, routed_gs, row0 * r_c_stride + cb,
                                         row0 * r_s_stride + sb, k_l, sub32, h0, h1, ag0);
            au0 = moe9_mxfp4_row_dot_acc(routed_uc, routed_us, row0 * r_c_stride + cb,
                                         row0 * r_s_stride + sb, k_l, sub32, h0, h1, au0);
          }
          if (valid1) {
            ag1 = moe9_mxfp4_row_dot_acc(routed_gc, routed_gs, row1 * r_c_stride + cb,
                                         row1 * r_s_stride + sb, k_l, sub32, h0, h1, ag1);
            au1 = moe9_mxfp4_row_dot_acc(routed_uc, routed_us, row1 * r_c_stride + cb,
                                         row1 * r_s_stride + sb, k_l, sub32, h0, h1, au1);
          }
        }
      }
    } else if (p.shared_tiled != 0u) {
      const uint tile_n = row_sg >> 4u;
      const uint rn0 = row_sg & 15u;
      const uint rn1 = rn0 + 1u;
      for (uint blk = 0u; blk < chunk_blks; blk += 2u) {
        const uint cur_local = blk + b_sub;
        if (cur_local < chunk_blks) {
          const uint cur_blk = blk_base + cur_local;
          const uint x_idx = cur_local * 32u + k_l * 2u;
          const half4 h0 = half4(float4(tg_x4[x_idx + 0u]));
          const half4 h1 = half4(float4(tg_x4[x_idx + 1u]));
          const ulong idx = ulong(tile_n) * blocks + cur_blk;
          const ulong c_base = idx * 1024ul;
          const ulong s_base = idx * 64ul;
          if (valid0) {
            ag0 = moe9_mxfp4_row_dot_acc(shared_gc, shared_gs, c_base + rn0 * 64ul,
                                         s_base + rn0 * 4ul, k_l, sub32, h0, h1, ag0);
            au0 = moe9_mxfp4_row_dot_acc(shared_uc, shared_us, c_base + rn0 * 64ul,
                                         s_base + rn0 * 4ul, k_l, sub32, h0, h1, au0);
          }
          if (valid1) {
            ag1 = moe9_mxfp4_row_dot_acc(shared_gc, shared_gs, c_base + rn1 * 64ul,
                                         s_base + rn1 * 4ul, k_l, sub32, h0, h1, ag1);
            au1 = moe9_mxfp4_row_dot_acc(shared_uc, shared_us, c_base + rn1 * 64ul,
                                         s_base + rn1 * 4ul, k_l, sub32, h0, h1, au1);
          }
        }
      }
    } else {
      const ulong row0 = ulong(row_sg);
      const ulong row1 = row0 + 1ul;
      for (uint blk = 0u; blk < chunk_blks; blk += 2u) {
        const uint cur_local = blk + b_sub;
        if (cur_local < chunk_blks) {
          const uint cur_blk = blk_base + cur_local;
          const uint x_idx = cur_local * 32u + k_l * 2u;
          const half4 h0 = half4(float4(tg_x4[x_idx + 0u]));
          const half4 h1 = half4(float4(tg_x4[x_idx + 1u]));
          const ulong cb = cur_blk * 64ul;
          const ulong sb = cur_blk * 4ul;
          if (valid0) {
            ag0 = moe9_mxfp4_row_dot_acc(shared_gc, shared_gs, row0 * s_c_stride + cb,
                                         row0 * s_s_stride + sb, k_l, sub32, h0, h1, ag0);
            au0 = moe9_mxfp4_row_dot_acc(shared_uc, shared_us, row0 * s_c_stride + cb,
                                         row0 * s_s_stride + sb, k_l, sub32, h0, h1, au0);
          }
          if (valid1) {
            ag1 = moe9_mxfp4_row_dot_acc(shared_gc, shared_gs, row1 * s_c_stride + cb,
                                         row1 * s_s_stride + sb, k_l, sub32, h0, h1, ag1);
            au1 = moe9_mxfp4_row_dot_acc(shared_uc, shared_us, row1 * s_c_stride + cb,
                                         row1 * s_s_stride + sb, k_l, sub32, h0, h1, au1);
          }
        }
      }
    }

    if (blk_base + 16u < blocks) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const float gsum0 = simd_sum(ag0);
  const float usum0 = simd_sum(au0);
  const float gsum1 = simd_sum(ag1);
  const float usum1 = simd_sum(au1);
  if (lane == 0u) {
    const ulong out_base = ulong(tg.y) * p.f;
    if (valid0) {
      const float gv = float(bfloat(gsum0));
      const float uv = float(bfloat(usum0));
      mid_out[out_base + row_sg + 0u] = bfloat(nax_silu_f32(gv) * uv);
    }
    if (valid1) {
      const float gv = float(bfloat(gsum1));
      const float uv = float(bfloat(usum1));
      mid_out[out_base + row_sg + 1u] = bfloat(nax_silu_f32(gv) * uv);
    }
  }
}

// Dispatch 3: Zero-Spill Batched MXFP4 Down + Combine (grid = ((H+7)/8, B, 1), 96 threads = 3 SGs x 3 slots).
template <bool ADD_SQ>
inline void moe9_mxfp4_kl16_down_sk3_r8_bt_impl(
    device const bfloat *mid_in,
    device const uint *route_ids,
    device const bfloat *route_scores,
    device const bfloat *shared_gate_buf,
    device const bfloat *norm_or_residual,
    device const uchar *routed_dc,
    device const uchar *routed_ds,
    device const uchar *shared_dc,
    device const uchar *shared_ds,
    device bfloat *out_buf,
    device atomic_uint *rms_sq_buf,
    threadgroup float (&sg_gate_part)[3],
    threadgroup float (&tg_red)[3][8],
    threadgroup float (&tg_shared)[8],
    constant Moe9GemmBtParams &p,
    uint lane,
    uint sg,
    uint3 tg) {
  const uint b = tg.y;
  const uint row_base = tg.x * 8u;
  if (b >= p.rows || row_base >= p.h || sg >= 3u) {
    return;
  }

  if (sg == 2u && lane < 8u) {
    tg_shared[lane] = 0.0f;
  }

  float gate_logit = 0.0f;
  if ((p.flags & 1u) != 0u) {
    const uint tid = sg * 32u + lane;
    const uint h4 = p.h >> 2u;
    device const bfloat4 *gw4 =
        reinterpret_cast<device const bfloat4 *>(shared_gate_buf);
    device const bfloat4 *xn4 = reinterpret_cast<device const bfloat4 *>(
        norm_or_residual + ulong(b) * p.h);
    float g_dot = 0.0f;
    for (uint i = tid; i < h4; i += 96u) {
      g_dot += dot(float4(gw4[i]), float4(xn4[i]));
    }
    g_dot = simd_sum(g_dot);
    if (lane == 0u) {
      sg_gate_part[sg] = g_dot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gate_logit = float(bfloat(sg_gate_part[0] + sg_gate_part[1] + sg_gate_part[2]));
  } else {
    gate_logit = float(shared_gate_buf[b]);
  }

  const uint b_sub = lane >> 4u;
  const uint k_l = lane & 15u;
  const uint sub32 = k_l >> 2u;
  const uint blocks = p.f >> 7u;
  const bool full8 = (row_base + 7u < p.h);

  const ulong r_c_stride = ulong(p.routed_padded_k >> 1u);
  const ulong r_s_stride = ulong(p.routed_padded_k >> 5u);
  const ulong s_c_stride = ulong(p.shared_padded_k >> 1u);
  const ulong s_s_stride = ulong(p.shared_padded_k >> 5u);

  float pr0 = 0.0f, pr1 = 0.0f, pr2 = 0.0f, pr3 = 0.0f;
  float pr4 = 0.0f, pr5 = 0.0f, pr6 = 0.0f, pr7 = 0.0f;

  const uint s0 = sg * 3u;
  for (uint slot = s0; slot < s0 + 3u; ++slot) {
    if (slot > p.top_k) {
      continue;
    }

    uint exp_id = 0u;
    float w_score = 1.0f;
    if (slot < p.top_k) {
      const ulong r_idx = ulong(b) * p.top_k + slot;
      exp_id = route_ids[r_idx];
      w_score = float(route_scores[r_idx]);
      if (exp_id >= p.num_experts || w_score == 0.0f) {
        continue;
      }
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    device const bfloat *xm = mid_in + ulong(b * 9u + slot) * p.f;

    if (slot < p.top_k) {
      const ulong exp_row0 = ulong(exp_id) * p.h + row_base;
      const bool do_fwht =
          (slot < p.top_k) ? ((p.flags & 4u) != 0u) : ((p.flags & 8u) != 0u);
      for (uint blk = 0u; blk < blocks; blk += 2u) {
        const uint cur_blk = blk + b_sub;
        float4 xf0 = float4(0.0f);
        float4 xf1 = float4(0.0f);
        if (cur_blk < blocks) {
          device const bfloat4 *xb =
              reinterpret_cast<device const bfloat4 *>(xm + cur_blk * 128u + k_l * 8u);
          xf0 = float4(xb[0]);
          xf1 = float4(xb[1]);
        }
        if (do_fwht) {
          omlx_m5_fwht64_sub8(xf0, xf1, lane);
        }
        if (cur_blk < blocks) {
          const half4 h0 = half4(xf0);
          const half4 h1 = half4(xf1);
          const ulong cb = cur_blk * 64ul;
          const ulong sb = cur_blk * 4ul;
          if (full8) {
            a0 = moe9_mxfp4_row_dot_acc(routed_dc, routed_ds, (exp_row0 + 0ul) * r_c_stride + cb, (exp_row0 + 0ul) * r_s_stride + sb, k_l, sub32, h0, h1, a0);
            a1 = moe9_mxfp4_row_dot_acc(routed_dc, routed_ds, (exp_row0 + 1ul) * r_c_stride + cb, (exp_row0 + 1ul) * r_s_stride + sb, k_l, sub32, h0, h1, a1);
            a2 = moe9_mxfp4_row_dot_acc(routed_dc, routed_ds, (exp_row0 + 2ul) * r_c_stride + cb, (exp_row0 + 2ul) * r_s_stride + sb, k_l, sub32, h0, h1, a2);
            a3 = moe9_mxfp4_row_dot_acc(routed_dc, routed_ds, (exp_row0 + 3ul) * r_c_stride + cb, (exp_row0 + 3ul) * r_s_stride + sb, k_l, sub32, h0, h1, a3);
            a4 = moe9_mxfp4_row_dot_acc(routed_dc, routed_ds, (exp_row0 + 4ul) * r_c_stride + cb, (exp_row0 + 4ul) * r_s_stride + sb, k_l, sub32, h0, h1, a4);
            a5 = moe9_mxfp4_row_dot_acc(routed_dc, routed_ds, (exp_row0 + 5ul) * r_c_stride + cb, (exp_row0 + 5ul) * r_s_stride + sb, k_l, sub32, h0, h1, a5);
            a6 = moe9_mxfp4_row_dot_acc(routed_dc, routed_ds, (exp_row0 + 6ul) * r_c_stride + cb, (exp_row0 + 6ul) * r_s_stride + sb, k_l, sub32, h0, h1, a6);
            a7 = moe9_mxfp4_row_dot_acc(routed_dc, routed_ds, (exp_row0 + 7ul) * r_c_stride + cb, (exp_row0 + 7ul) * r_s_stride + sb, k_l, sub32, h0, h1, a7);
          } else {
            if (row_base + 0u < p.h) a0 = moe9_mxfp4_row_dot_acc(routed_dc, routed_ds, (exp_row0 + 0ul) * r_c_stride + cb, (exp_row0 + 0ul) * r_s_stride + sb, k_l, sub32, h0, h1, a0);
            if (row_base + 1u < p.h) a1 = moe9_mxfp4_row_dot_acc(routed_dc, routed_ds, (exp_row0 + 1ul) * r_c_stride + cb, (exp_row0 + 1ul) * r_s_stride + sb, k_l, sub32, h0, h1, a1);
            if (row_base + 2u < p.h) a2 = moe9_mxfp4_row_dot_acc(routed_dc, routed_ds, (exp_row0 + 2ul) * r_c_stride + cb, (exp_row0 + 2ul) * r_s_stride + sb, k_l, sub32, h0, h1, a2);
            if (row_base + 3u < p.h) a3 = moe9_mxfp4_row_dot_acc(routed_dc, routed_ds, (exp_row0 + 3ul) * r_c_stride + cb, (exp_row0 + 3ul) * r_s_stride + sb, k_l, sub32, h0, h1, a3);
            if (row_base + 4u < p.h) a4 = moe9_mxfp4_row_dot_acc(routed_dc, routed_ds, (exp_row0 + 4ul) * r_c_stride + cb, (exp_row0 + 4ul) * r_s_stride + sb, k_l, sub32, h0, h1, a4);
            if (row_base + 5u < p.h) a5 = moe9_mxfp4_row_dot_acc(routed_dc, routed_ds, (exp_row0 + 5ul) * r_c_stride + cb, (exp_row0 + 5ul) * r_s_stride + sb, k_l, sub32, h0, h1, a5);
            if (row_base + 6u < p.h) a6 = moe9_mxfp4_row_dot_acc(routed_dc, routed_ds, (exp_row0 + 6ul) * r_c_stride + cb, (exp_row0 + 6ul) * r_s_stride + sb, k_l, sub32, h0, h1, a6);
            if (row_base + 7u < p.h) a7 = moe9_mxfp4_row_dot_acc(routed_dc, routed_ds, (exp_row0 + 7ul) * r_c_stride + cb, (exp_row0 + 7ul) * r_s_stride + sb, k_l, sub32, h0, h1, a7);
          }
        }
      }
    } else if (p.shared_tiled != 0u) {
      const uint tile_n = row_base >> 4u;
      const uint rn0 = row_base & 15u;
      const bool do_fwht =
          (slot < p.top_k) ? ((p.flags & 4u) != 0u) : ((p.flags & 8u) != 0u);
      for (uint blk = 0u; blk < blocks; blk += 2u) {
        const uint cur_blk = blk + b_sub;
        float4 xf0 = float4(0.0f);
        float4 xf1 = float4(0.0f);
        if (cur_blk < blocks) {
          device const bfloat4 *xb =
              reinterpret_cast<device const bfloat4 *>(xm + cur_blk * 128u + k_l * 8u);
          xf0 = float4(xb[0]);
          xf1 = float4(xb[1]);
        }
        if (do_fwht) {
          omlx_m5_fwht64_sub8(xf0, xf1, lane);
        }
        if (cur_blk < blocks) {
          const half4 h0 = half4(xf0);
          const half4 h1 = half4(xf1);
          const ulong idx = ulong(tile_n) * blocks + cur_blk;
          const ulong c_base = idx * 1024ul;
          const ulong s_base = idx * 64ul;
          if (full8) {
            a0 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, c_base + (rn0 + 0u) * 64ul, s_base + (rn0 + 0u) * 4ul, k_l, sub32, h0, h1, a0);
            a1 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, c_base + (rn0 + 1u) * 64ul, s_base + (rn0 + 1u) * 4ul, k_l, sub32, h0, h1, a1);
            a2 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, c_base + (rn0 + 2u) * 64ul, s_base + (rn0 + 2u) * 4ul, k_l, sub32, h0, h1, a2);
            a3 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, c_base + (rn0 + 3u) * 64ul, s_base + (rn0 + 3u) * 4ul, k_l, sub32, h0, h1, a3);
            a4 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, c_base + (rn0 + 4u) * 64ul, s_base + (rn0 + 4u) * 4ul, k_l, sub32, h0, h1, a4);
            a5 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, c_base + (rn0 + 5u) * 64ul, s_base + (rn0 + 5u) * 4ul, k_l, sub32, h0, h1, a5);
            a6 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, c_base + (rn0 + 6u) * 64ul, s_base + (rn0 + 6u) * 4ul, k_l, sub32, h0, h1, a6);
            a7 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, c_base + (rn0 + 7u) * 64ul, s_base + (rn0 + 7u) * 4ul, k_l, sub32, h0, h1, a7);
          } else {
            if (row_base + 0u < p.h) a0 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, c_base + (rn0 + 0u) * 64ul, s_base + (rn0 + 0u) * 4ul, k_l, sub32, h0, h1, a0);
            if (row_base + 1u < p.h) a1 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, c_base + (rn0 + 1u) * 64ul, s_base + (rn0 + 1u) * 4ul, k_l, sub32, h0, h1, a1);
            if (row_base + 2u < p.h) a2 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, c_base + (rn0 + 2u) * 64ul, s_base + (rn0 + 2u) * 4ul, k_l, sub32, h0, h1, a2);
            if (row_base + 3u < p.h) a3 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, c_base + (rn0 + 3u) * 64ul, s_base + (rn0 + 3u) * 4ul, k_l, sub32, h0, h1, a3);
            if (row_base + 4u < p.h) a4 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, c_base + (rn0 + 4u) * 64ul, s_base + (rn0 + 4u) * 4ul, k_l, sub32, h0, h1, a4);
            if (row_base + 5u < p.h) a5 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, c_base + (rn0 + 5u) * 64ul, s_base + (rn0 + 5u) * 4ul, k_l, sub32, h0, h1, a5);
            if (row_base + 6u < p.h) a6 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, c_base + (rn0 + 6u) * 64ul, s_base + (rn0 + 6u) * 4ul, k_l, sub32, h0, h1, a6);
            if (row_base + 7u < p.h) a7 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, c_base + (rn0 + 7u) * 64ul, s_base + (rn0 + 7u) * 4ul, k_l, sub32, h0, h1, a7);
          }
        }
      }
    } else {
      const ulong row0 = ulong(row_base);
      const bool do_fwht =
          (slot < p.top_k) ? ((p.flags & 4u) != 0u) : ((p.flags & 8u) != 0u);
      for (uint blk = 0u; blk < blocks; blk += 2u) {
        const uint cur_blk = blk + b_sub;
        float4 xf0 = float4(0.0f);
        float4 xf1 = float4(0.0f);
        if (cur_blk < blocks) {
          device const bfloat4 *xb =
              reinterpret_cast<device const bfloat4 *>(xm + cur_blk * 128u + k_l * 8u);
          xf0 = float4(xb[0]);
          xf1 = float4(xb[1]);
        }
        if (do_fwht) {
          omlx_m5_fwht64_sub8(xf0, xf1, lane);
        }
        if (cur_blk < blocks) {
          const half4 h0 = half4(xf0);
          const half4 h1 = half4(xf1);
          const ulong cb = cur_blk * 64ul;
          const ulong sb = cur_blk * 4ul;
          if (full8) {
            a0 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, (row0 + 0ul) * s_c_stride + cb, (row0 + 0ul) * s_s_stride + sb, k_l, sub32, h0, h1, a0);
            a1 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, (row0 + 1ul) * s_c_stride + cb, (row0 + 1ul) * s_s_stride + sb, k_l, sub32, h0, h1, a1);
            a2 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, (row0 + 2ul) * s_c_stride + cb, (row0 + 2ul) * s_s_stride + sb, k_l, sub32, h0, h1, a2);
            a3 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, (row0 + 3ul) * s_c_stride + cb, (row0 + 3ul) * s_s_stride + sb, k_l, sub32, h0, h1, a3);
            a4 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, (row0 + 4ul) * s_c_stride + cb, (row0 + 4ul) * s_s_stride + sb, k_l, sub32, h0, h1, a4);
            a5 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, (row0 + 5ul) * s_c_stride + cb, (row0 + 5ul) * s_s_stride + sb, k_l, sub32, h0, h1, a5);
            a6 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, (row0 + 6ul) * s_c_stride + cb, (row0 + 6ul) * s_s_stride + sb, k_l, sub32, h0, h1, a6);
            a7 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, (row0 + 7ul) * s_c_stride + cb, (row0 + 7ul) * s_s_stride + sb, k_l, sub32, h0, h1, a7);
          } else {
            if (row_base + 0u < p.h) a0 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, (row0 + 0ul) * s_c_stride + cb, (row0 + 0ul) * s_s_stride + sb, k_l, sub32, h0, h1, a0);
            if (row_base + 1u < p.h) a1 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, (row0 + 1ul) * s_c_stride + cb, (row0 + 1ul) * s_s_stride + sb, k_l, sub32, h0, h1, a1);
            if (row_base + 2u < p.h) a2 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, (row0 + 2ul) * s_c_stride + cb, (row0 + 2ul) * s_s_stride + sb, k_l, sub32, h0, h1, a2);
            if (row_base + 3u < p.h) a3 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, (row0 + 3ul) * s_c_stride + cb, (row0 + 3ul) * s_s_stride + sb, k_l, sub32, h0, h1, a3);
            if (row_base + 4u < p.h) a4 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, (row0 + 4ul) * s_c_stride + cb, (row0 + 4ul) * s_s_stride + sb, k_l, sub32, h0, h1, a4);
            if (row_base + 5u < p.h) a5 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, (row0 + 5ul) * s_c_stride + cb, (row0 + 5ul) * s_s_stride + sb, k_l, sub32, h0, h1, a5);
            if (row_base + 6u < p.h) a6 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, (row0 + 6ul) * s_c_stride + cb, (row0 + 6ul) * s_s_stride + sb, k_l, sub32, h0, h1, a6);
            if (row_base + 7u < p.h) a7 = moe9_mxfp4_row_dot_acc(shared_dc, shared_ds, (row0 + 7ul) * s_c_stride + cb, (row0 + 7ul) * s_s_stride + sb, k_l, sub32, h0, h1, a7);
          }
        }
      }
    }

    const float v0 = simd_sum(a0);
    const float v1 = simd_sum(a1);
    const float v2 = simd_sum(a2);
    const float v3 = simd_sum(a3);
    const float v4 = simd_sum(a4);
    const float v5 = simd_sum(a5);
    const float v6 = simd_sum(a6);
    const float v7 = simd_sum(a7);
    if (lane == 0u) {
      if (slot < p.top_k) {
        pr0 += float(bfloat(v0 * w_score));
        pr1 += float(bfloat(v1 * w_score));
        pr2 += float(bfloat(v2 * w_score));
        pr3 += float(bfloat(v3 * w_score));
        pr4 += float(bfloat(v4 * w_score));
        pr5 += float(bfloat(v5 * w_score));
        pr6 += float(bfloat(v6 * w_score));
        pr7 += float(bfloat(v7 * w_score));
      } else {
        tg_shared[0] = float(bfloat(v0));
        tg_shared[1] = float(bfloat(v1));
        tg_shared[2] = float(bfloat(v2));
        tg_shared[3] = float(bfloat(v3));
        tg_shared[4] = float(bfloat(v4));
        tg_shared[5] = float(bfloat(v5));
        tg_shared[6] = float(bfloat(v6));
        tg_shared[7] = float(bfloat(v7));
      }
    }
  }

  if (lane == 0u) {
    tg_red[sg][0] = pr0;
    tg_red[sg][1] = pr1;
    tg_red[sg][2] = pr2;
    tg_red[sg][3] = pr3;
    tg_red[sg][4] = pr4;
    tg_red[sg][5] = pr5;
    tg_red[sg][6] = pr6;
    tg_red[sg][7] = pr7;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if constexpr (ADD_SQ) {
    if (sg == 0u) {
      float sq_lane = 0.0f;
      if (lane < 8u && row_base + lane < p.h) {
        const uint col = row_base + lane;
        const bfloat routed_bf16 =
            bfloat(tg_red[0][lane] + tg_red[1][lane] + tg_red[2][lane]);
        const float shared_scale = 1.0f / (1.0f + exp(-gate_logit));
        const bfloat delta_bf =
            bfloat(float(routed_bf16) + shared_scale * tg_shared[lane]);
        const ulong row_off = ulong(b) * p.h + col;
        const bfloat h_new = bfloat(float(out_buf[row_off]) + float(delta_bf));
        out_buf[row_off] = h_new;
        const float hf = float(h_new);
        sq_lane = hf * hf;
      }
      const float tg_sq = simd_sum(sq_lane);
      if (lane == 0u) {
        omlx_m5_rms_sq_atomic_add(rms_sq_buf, (p.flags >> 8u) * 8u + b, tg_sq);
      }
    }
  } else {
    (void)rms_sq_buf;
    if (sg == 0u && lane < 8u && row_base + lane < p.h) {
      const uint col = row_base + lane;
      const bfloat routed_bf16 =
          bfloat(tg_red[0][lane] + tg_red[1][lane] + tg_red[2][lane]);
      const float shared_scale = 1.0f / (1.0f + exp(-gate_logit));
      const float delta_f =
          float(routed_bf16) + shared_scale * tg_shared[lane];
      const ulong row_off = ulong(b) * p.h + col;
      if ((p.flags & 2u) != 0u) {
        out_buf[row_off] = bfloat(float(norm_or_residual[row_off]) + delta_f);
      } else {
        out_buf[row_off] = bfloat(delta_f);
      }
    }
  }
}

[[max_total_threads_per_threadgroup(96)]]
kernel void omlx_m5_moe9_mxfp4_kl16_down_sk3_r8_bt(
    device const bfloat *mid_in [[buffer(0)]],
    device const uint *route_ids [[buffer(1)]],
    device const bfloat *route_scores [[buffer(2)]],
    device const bfloat *shared_gate_buf [[buffer(3)]],
    device const bfloat *norm_or_residual [[buffer(4)]],
    device const uchar *routed_dc [[buffer(5)]],
    device const uchar *routed_ds [[buffer(6)]],
    device const uchar *shared_dc [[buffer(7)]],
    device const uchar *shared_ds [[buffer(8)]],
    device bfloat *delta_out [[buffer(9)]],
    constant Moe9GemmBtParams &p [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float sg_gate_part[3];
  threadgroup float tg_red[3][8];
  threadgroup float tg_shared[8];
  moe9_mxfp4_kl16_down_sk3_r8_bt_impl<false>(
      mid_in, route_ids, route_scores, shared_gate_buf, norm_or_residual,
      routed_dc, routed_ds, shared_dc, shared_ds, delta_out, nullptr,
      sg_gate_part, tg_red, tg_shared, p, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(96)]]
kernel void omlx_m5_moe9_mxfp4_kl16_down_sk3_r8_add_sq_bt(
    device const bfloat *mid_in [[buffer(0)]],
    device const uint *route_ids [[buffer(1)]],
    device const bfloat *route_scores [[buffer(2)]],
    device const bfloat *shared_gate_buf [[buffer(3)]],
    device const bfloat *norm_in [[buffer(4)]],
    device const uchar *routed_dc [[buffer(5)]],
    device const uchar *routed_ds [[buffer(6)]],
    device const uchar *shared_dc [[buffer(7)]],
    device const uchar *shared_ds [[buffer(8)]],
    device bfloat *hidden_inout [[buffer(9)]],
    device atomic_uint *rms_sq_buf [[buffer(10)]],
    constant Moe9GemmBtParams &p [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float sg_gate_part[3];
  threadgroup float tg_red[3][8];
  threadgroup float tg_shared[8];
  moe9_mxfp4_kl16_down_sk3_r8_bt_impl<true>(
      mid_in, route_ids, route_scores, shared_gate_buf, norm_in,
      routed_dc, routed_ds, shared_dc, shared_ds, hidden_inout, rms_sq_buf,
      sg_gate_part, tg_red, tg_shared, p, lane, sg, tg);
}

// ============================================================================
// MIVFP4 3D MoE W4A16 NAX (Narrow Verify BM=8 SK=4 + Wide BM=32/64 Out64)
// & Fused 9-Expert Batched Decode/Verify (moe9_mivfp4_*_bt)
// - Supports both PreTiled (mivfp4_expert_nax_lane_g64_v2) and Untiled
//   (mivfp4_expert_rowsplit_g64_v1), plus mixed mivfp4e Q8 shared_expert!
// - Zero gather_bf16 / xsum dispatches, <= 16.0 KiB narrow / <= 9.25 KiB wide SRAM.
// ============================================================================

struct MoeMivfp4Raw32 {
  uint ms_u;
  uint4 r0;
};

template <bool PreTiled, bool Colocated = false>
inline MoeMivfp4Raw32 moe_nax_fetch_mivfp4_32(
    device const uchar *codes,
    device const uint *ms,
    uint expert,
    uint col,
    uint n_limit,
    uint padded_k,
    uint g,
    uint half_k,
    bool is_up = false) {
  MoeMivfp4Raw32 out = {0u, uint4(0u)};
  if (col >= n_limit) {
    return out;
  }
  const uint groups = padded_k >> 6u;
  if constexpr (Colocated) {
    const uint padded_n = (n_limit + 15u) & ~15u;
    const uint tiles_n = padded_n >> 4u;
    const uint tile_n = col >> 4u;
    const uint rn = col & 15u;
    const ulong idx = (ulong(expert) * ulong(tiles_n) + ulong(tile_n)) * ulong(groups) + ulong(g);
    const ulong half_c = is_up ? 512ul : 0ul;
    out.r0 = reinterpret_cast<device const uint4 *>(
        codes + idx * 1024ul + half_c + ulong(rn) * 32ul)[half_k];
    const ulong n_r4 = ulong(padded_n >> 2u);
    const ulong ms_blk = (ulong(expert) * ulong(groups) + ulong(g)) * n_r4 + ulong(col >> 2u);
    out.ms_u = ms[ms_blk * 8ul + (is_up ? 4ul : 0ul) + ulong(col & 3u)];
  } else if constexpr (PreTiled) {
    (void)is_up;
    const uint padded_n = (n_limit + 15u) & ~15u;
    const uint tiles_n = padded_n >> 4u;
    const uint tile_n = col >> 4u;
    const uint rn = col & 15u;
    const ulong idx = (ulong(expert) * ulong(tiles_n) + ulong(tile_n)) * ulong(groups) + ulong(g);
    out.r0 = reinterpret_cast<device const uint4 *>(
        codes + idx * 512ul + ulong(rn) * 32ul)[half_k];
    out.ms_u = ms[(ulong(expert) * ulong(groups) + ulong(g)) * ulong(padded_n) + ulong(col)];
  } else {
    (void)is_up;
    const ulong erow = ulong(expert) * ulong(n_limit) + ulong(col);
    out.r0 = reinterpret_cast<device const uint4 *>(
        codes + erow * ulong(padded_k >> 1u) + ulong(g) * 32ul)[half_k];
    out.ms_u = ms[erow * ulong(groups) + ulong(g)];
  }
  return out;
}

template <uint Codebook, bool PreTiled>
inline void moe_nax_unpack_mivfp4_32_xor(
    const MoeMivfp4Raw32 raw,
    uint w_row,
    uint half_k,
    threadgroup bfloat4 *ws_sg4) {
  const float sc = omlx_m5_mivfp4_super_scale_f32(raw.ms_u);
  const uint xor_mask = (w_row & 3u) << 2u;
  const uint base_c4 = half_k * 8u;
  if constexpr (PreTiled) {
    #pragma clang loop unroll(full)
    for (uint w = 0u; w < 4u; ++w) {
      const uint wd = raw.r0[w];
      const int8_t u_even = omlx_m5_mivfp4_sub_scale_i8(raw.ms_u, (w & 1u) ? 2u : 0u);
      const int8_t u_odd  = omlx_m5_mivfp4_sub_scale_i8(raw.ms_u, (w & 1u) ? 3u : 1u);
      bfloat4 lo4, hi4;
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        lo4[j] = bfloat(omlx_m5_mivfp4_dequant_f32<Codebook>(wd >> (j * 4u), sc, u_even));
        hi4[j] = bfloat(omlx_m5_mivfp4_dequant_f32<Codebook>(wd >> (16u + j * 4u), sc, u_odd));
      }
      ws_sg4[w_row * 16u + (omlx_m5_pi16(base_c4 + w * 2u + 0u) ^ xor_mask)] = lo4;
      ws_sg4[w_row * 16u + (omlx_m5_pi16(base_c4 + w * 2u + 1u) ^ xor_mask)] = hi4;
    }
  } else {
    #pragma clang loop unroll(full)
    for (uint w = 0u; w < 4u; ++w) {
      const uint wd = raw.r0[w];
      const int8_t u_s = omlx_m5_mivfp4_sub_scale_i8(raw.ms_u, half_k * 2u + (w >> 1u));
      bfloat4 lo4, hi4;
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        lo4[j] = bfloat(omlx_m5_mivfp4_dequant_f32<Codebook>(wd >> (j * 4u), sc, u_s));
        hi4[j] = bfloat(omlx_m5_mivfp4_dequant_f32<Codebook>(wd >> (16u + j * 4u), sc, u_s));
      }
      ws_sg4[w_row * 16u + ((base_c4 + w * 2u + 0u) ^ xor_mask)] = lo4;
      ws_sg4[w_row * 16u + ((base_c4 + w * 2u + 1u) ^ xor_mask)] = hi4;
    }
  }
}

template <uint Codebook, bool PreTiled>
inline void moe_nax_unpack_mivfp4_32_ws72(
    const MoeMivfp4Raw32 raw,
    threadgroup bfloat *w_row_base,
    uint half_k) {
  const float sc = omlx_m5_mivfp4_super_scale_f32(raw.ms_u);
  const uint base_c4 = half_k * 8u;
  threadgroup bfloat4 *w_row_dst4 = reinterpret_cast<threadgroup bfloat4 *>(w_row_base);
  if constexpr (PreTiled) {
    #pragma clang loop unroll(full)
    for (uint w = 0u; w < 4u; ++w) {
      const uint wd = raw.r0[w];
      const int8_t u_even = omlx_m5_mivfp4_sub_scale_i8(raw.ms_u, (w & 1u) ? 2u : 0u);
      const int8_t u_odd  = omlx_m5_mivfp4_sub_scale_i8(raw.ms_u, (w & 1u) ? 3u : 1u);
      bfloat4 lo4, hi4;
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        lo4[j] = bfloat(omlx_m5_mivfp4_dequant_f32<Codebook>(wd >> (j * 4u), sc, u_even));
        hi4[j] = bfloat(omlx_m5_mivfp4_dequant_f32<Codebook>(wd >> (16u + j * 4u), sc, u_odd));
      }
      w_row_dst4[omlx_m5_pi16(base_c4 + w * 2u + 0u)] = lo4;
      w_row_dst4[omlx_m5_pi16(base_c4 + w * 2u + 1u)] = hi4;
    }
  } else {
    #pragma clang loop unroll(full)
    for (uint w = 0u; w < 4u; ++w) {
      const uint wd = raw.r0[w];
      const int8_t u_s = omlx_m5_mivfp4_sub_scale_i8(raw.ms_u, half_k * 2u + (w >> 1u));
      bfloat4 lo4, hi4;
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        lo4[j] = bfloat(omlx_m5_mivfp4_dequant_f32<Codebook>(wd >> (j * 4u), sc, u_s));
        hi4[j] = bfloat(omlx_m5_mivfp4_dequant_f32<Codebook>(wd >> (16u + j * 4u), sc, u_s));
      }
      w_row_dst4[base_c4 + w * 2u + 0u] = lo4;
      w_row_dst4[base_c4 + w * 2u + 1u] = hi4;
    }
  }
}

inline bfloat moe_mivfp4_ws_read_xor(const threadgroup bfloat4 *ws_sg4, uint w_row, uint k_col) {
  const uint c4 = (k_col >> 2u) ^ ((w_row & 3u) << 2u);
  return ws_sg4[w_row * 16u + c4][k_col & 3u];
}

// Narrow BM=8, OUT_N=16, SK=4 MoE SwiGLU (4 SGs = 128 thr, 16,384 B = 16.00 KiB SRAM, 0 gather/xsum!)
template <uint Codebook, bool PreTiled, bool Colocated = false>
inline void moe_mivfp4_nax_swiglu_n16_sk4_impl(
    device const bfloat *norm,
    device const uint *tile_assign,
    device const uint *tile_expert,
    device const uint *tile_valid_rows,
    device const uint *total_tiles,
    device const uchar *g_codes,
    device const uint *g_ms,
    device const uchar *u_codes,
    device const uint *u_ms,
    device bfloat *mid_bf16,
    constant MoeNaxGemmParams &p,
    threadgroup bfloat4 *ws_all4,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint BM = 8u;
  constexpr uint BN = 16u;
  constexpr uint kBK = 64u;
  constexpr uint SK = 4u;

  const uint m_tile = tg.y;
  const uint n0 = tg.x * BN;
  if (m_tile >= total_tiles[0] || n0 >= p.n) {
    return;
  }
  const uint expert = tile_expert[m_tile];
  const uint valid_rows = tile_valid_rows[m_tile];
  const uint rb = m_tile * BM;
  const uint groups = p.k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;
  threadgroup bfloat4 *ws_sg4 = ws_all4 + sg * 512u;

  uint tok_r[8];
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < 8u; ++r) {
    uint t_id = 0xFFFFFFFFu;
    if (r < valid_rows) {
      const uint a = tile_assign[rb + r];
      if (a != 0xFFFFFFFFu) t_id = moe_source_token(a, p);
    }
    tok_r[r] = t_id;
  }

  if (!moe_has_apple10_nax_layout()) {
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> gemm_op;
    auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < 16u; ++i) ct_c[i] = 0.0f;

    for (uint g = g0; g < g1; ++g) {
      const uint k0 = g * kBK;
      MoeMivfp4Raw32 raw[2];
      #pragma clang loop unroll(full)
      for (uint f = 0u; f < 2u; ++f) {
        const uint idx32 = lane + f * 32u;
        const uint wr = idx32 >> 1u;
        const uint hk = idx32 & 1u;
        const bool is_up = (wr >= 16u);
        const uint col = n0 + (wr & 15u);
        raw[f] = moe_nax_fetch_mivfp4_32<PreTiled, Colocated>(
            Colocated ? g_codes : (is_up ? u_codes : g_codes),
            Colocated ? g_ms : (is_up ? u_ms : g_ms),
            expert, col, p.n, p.padded_k, g, hk, is_up);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      #pragma clang loop unroll(full)
      for (uint f = 0u; f < 2u; ++f) {
        const uint idx32 = lane + f * 32u;
        moe_nax_unpack_mivfp4_32_xor<Codebook, PreTiled>(raw[f], idx32 >> 1u, idx32 & 1u, ws_sg4);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      #pragma clang loop unroll(full)
      for (uint kk = 0u; kk < kBK; kk += 16u) {
        #pragma clang loop unroll(full)
        for (ushort i = 0u; i < 16u; ++i) {
          const auto ib = ct_b.get_multidimensional_index(i);
          ct_b[i] = moe_mivfp4_ws_read_xor(ws_sg4, uint(ib[1]), kk + uint(ib[0]));
        }
        #pragma clang loop unroll(full)
        for (ushort i = 0u; i < 8u; ++i) {
          const auto ia = ct_a.get_multidimensional_index(i);
          const uint r0 = uint(ia[1]);
          ct_a[i] = (r0 < 8u && tok_r[r0] != 0xFFFFFFFFu)
              ? norm[ulong(tok_r[r0]) * p.k + k0 + kk + uint(ia[0])]
              : bfloat(0.0f);
        }
        gemm_op.run(ct_a, ct_b, ct_c);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *parts = reinterpret_cast<threadgroup float *>(ws_all4);
    if (sg > 0u) {
      #pragma clang loop unroll(full)
      for (ushort i = 0u; i < 16u; ++i) parts[((sg - 1u) * 16u + i) * 32u + lane] = ct_c[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      for (uint s = 1u; s < SK; ++s) {
        #pragma clang loop unroll(full)
        for (ushort i = 0u; i < 16u; ++i) ct_c[i] += parts[((s - 1u) * 16u + i) * 32u + lane];
      }
      #pragma clang loop unroll(full)
      for (ushort i = 0u; i < 16u; ++i) {
        const auto ig = ct_c.get_multidimensional_index(i);
        const uint cg = uint(ig[0]);
        const uint rg = uint(ig[1]);
        if (cg < 16u && rg < 8u && n0 + cg < p.n) {
          if (rg < valid_rows) {
            float gv = ct_c[i], uv = 0.0f;
            #pragma clang loop unroll(full)
            for (ushort j = 0u; j < 16u; ++j) {
              const auto iu = ct_c.get_multidimensional_index(j);
              if (uint(iu[0]) == cg + 16u && uint(iu[1]) == rg) uv = ct_c[j];
            }
            mid_bf16[ulong(rb + rg) * p.n + n0 + cg] =
                bfloat(nax_silu_f32(float(bfloat(gv))) * float(bfloat(uv)));
          } else {
            mid_bf16[ulong(rb + rg) * p.n + n0 + cg] = bfloat(0.0f);
          }
        }
      }
    }
    return;
  }

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
  const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
  const uint c4_lo = fn >> 2u;
  const uint my_tok = tok_r[fm];
  const bool has_r0 = (my_tok != 0xFFFFFFFFu);
  device const bfloat *x_r0 = norm + ulong(has_r0 ? my_tok : 0u) * p.k + fn;

  vec<float, 8> Dg(0.0f), Du(0.0f);
  for (uint g = g0; g < g1; ++g) {
    const uint k0 = g * kBK;
    MoeMivfp4Raw32 raw[2];
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      const uint idx32 = lane + f * 32u;
      const uint wr = idx32 >> 1u;
      const uint hk = idx32 & 1u;
      const bool is_up = (wr >= 16u);
      const uint col = n0 + (wr & 15u);
      raw[f] = moe_nax_fetch_mivfp4_32<PreTiled, Colocated>(
          Colocated ? g_codes : (is_up ? u_codes : g_codes),
          Colocated ? g_ms : (is_up ? u_ms : g_ms),
          expert, col, p.n, p.padded_k, g, hk, is_up);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      const uint idx32 = lane + f * 32u;
      moe_nax_unpack_mivfp4_32_xor<Codebook, PreTiled>(raw[f], idx32 >> 1u, idx32 & 1u, ws_sg4);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint xor_m = (fm & 3u) << 2u;
    #pragma clang loop unroll(full)
    for (uint kk4 = 0u; kk4 < 16u; kk4 += 8u) {
      const uint k_cur = k0 + kk4 * 4u;
      vec<bfloat, 8> a0(0.0bf), a1(0.0bf), b00, b01, b10, b11;
      const bfloat4 va00 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_r0 + k_cur + 0u) : bfloat4(0.0bf);
      const bfloat4 va01 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_r0 + k_cur + 16u) : bfloat4(0.0bf);
      #pragma clang loop unroll(full)
      for (uint c = 0u; c < 4u; ++c) {
        a0[c] = va00[c];
        a1[c] = va01[c];
      }
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < 2u; ++r) {
        const uint r0 = fm + r * 8u;
        const uint r1 = 16u + fm + r * 8u;
        const bfloat4 vb0 = ws_sg4[r0 * 16u + ((kk4 + 0u + c4_lo) ^ xor_m)];
        const bfloat4 vb1 = ws_sg4[r0 * 16u + ((kk4 + 4u + c4_lo) ^ xor_m)];
        const bfloat4 vb2 = ws_sg4[r1 * 16u + ((kk4 + 0u + c4_lo) ^ xor_m)];
        const bfloat4 vb3 = ws_sg4[r1 * 16u + ((kk4 + 4u + c4_lo) ^ xor_m)];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
          b00[r * 4u + c] = vb0[c]; b01[r * 4u + c] = vb1[c];
          b10[r * 4u + c] = vb2[c]; b11[r * 4u + c] = vb3[c];
        }
      }
      moe_nax_mma_16x32x16(Dg, Du, a0, b00, b10);
      moe_nax_mma_16x32x16(Dg, Du, a1, b01, b11);
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float *parts = reinterpret_cast<threadgroup float *>(ws_all4);
  if (sg > 0u) {
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
      parts[((sg - 1u) * 8u + i) * 32u + lane] = Dg[i];
      parts[((sg - 1u) * 8u + 4u + i) * 32u + lane] = Du[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    for (uint s = 1u; s < SK; ++s) {
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 4u; ++i) {
        Dg[i] += parts[((s - 1u) * 8u + i) * 32u + lane];
        Du[i] += parts[((s - 1u) * 8u + 4u + i) * 32u + lane];
      }
    }
    const uint col = n0 + fn;
    if (col < p.n) {
      if (fm < valid_rows) {
        bfloat4 out_b;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
          const float gv = float(bfloat(Dg[j]));
          const float uv = float(bfloat(Du[j]));
          out_b[j] = bfloat(nax_silu_f32(gv) * uv);
        }
        if (((p.n & 3u) == 0u) && col + 4u <= p.n) {
          *reinterpret_cast<device bfloat4 *>(mid_bf16 + ulong(rb + fm) * p.n + col) = out_b;
        } else {
          for (uint j = 0u; j < 4u; ++j) {
            if (col + j < p.n) mid_bf16[ulong(rb + fm) * p.n + col + j] = out_b[j];
          }
        }
      } else {
        if (((p.n & 3u) == 0u) && col + 4u <= p.n) {
          *reinterpret_cast<device bfloat4 *>(mid_bf16 + ulong(rb + fm) * p.n + col) = bfloat4(0.0bf);
        } else {
          for (uint j = 0u; j < 4u; ++j) {
            if (col + j < p.n) mid_bf16[ulong(rb + fm) * p.n + col + j] = bfloat(0.0f);
          }
        }
      }
    }
  }
}

// Narrow BM=8, BN=32, SK=2/4 MoE Down Scatter (SK SGs, SK*4 KiB <= 16.00 KiB SRAM, 0 xsum!)
template <uint Codebook, bool PreTiled, uint SK>
inline void moe_mivfp4_nax_down_scatter_n32_impl(
    device const bfloat *mid_bf16,
    device const uint *tile_expert,
    device const uint *tile_valid_rows,
    device const uint *tile_assign,
    device const uint *total_tiles,
    device const bfloat *route_scores,
    device const uchar *d_codes,
    device const uint *d_ms,
    device bfloat *expert_output,
    constant MoeNaxGemmParams &p,
    threadgroup bfloat4 *ws_all4,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint BM = 8u;
  constexpr uint BN = 32u;
  constexpr uint kBK = 64u;

  const uint m_tile = tg.y;
  const uint n0 = tg.x * BN;
  if (m_tile >= total_tiles[0] || n0 >= p.n) {
    return;
  }
  const uint expert = tile_expert[m_tile];
  const uint valid_rows = tile_valid_rows[m_tile];
  const uint rb = m_tile * BM;
  const uint groups = p.k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;
  threadgroup bfloat4 *ws_sg4 = ws_all4 + sg * 512u;

  if (!moe_has_apple10_nax_layout()) {
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> gemm_op;
    auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < 16u; ++i) ct_c[i] = 0.0f;

    for (uint g = g0; g < g1; ++g) {
      const uint k0 = g * kBK;
      MoeMivfp4Raw32 raw[2];
      #pragma clang loop unroll(full)
      for (uint f = 0u; f < 2u; ++f) {
        const uint idx32 = lane + f * 32u;
        raw[f] = moe_nax_fetch_mivfp4_32<PreTiled>(
            d_codes, d_ms, expert, n0 + (idx32 >> 1u), p.n, p.padded_k, g, idx32 & 1u);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      #pragma clang loop unroll(full)
      for (uint f = 0u; f < 2u; ++f) {
        const uint idx32 = lane + f * 32u;
        moe_nax_unpack_mivfp4_32_xor<Codebook, PreTiled>(raw[f], idx32 >> 1u, idx32 & 1u, ws_sg4);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      #pragma clang loop unroll(full)
      for (uint kk = 0u; kk < kBK; kk += 16u) {
        #pragma clang loop unroll(full)
        for (ushort i = 0u; i < 16u; ++i) {
          const auto ib = ct_b.get_multidimensional_index(i);
          ct_b[i] = moe_mivfp4_ws_read_xor(ws_sg4, uint(ib[1]), kk + uint(ib[0]));
        }
        #pragma clang loop unroll(full)
        for (ushort i = 0u; i < 8u; ++i) {
          const auto ia = ct_a.get_multidimensional_index(i);
          const uint r0 = uint(ia[1]);
          ct_a[i] = (r0 < valid_rows)
              ? mid_bf16[ulong(rb + r0) * p.k + k0 + kk + uint(ia[0])]
              : bfloat(0.0f);
        }
        gemm_op.run(ct_a, ct_b, ct_c);
      }
    }
    if constexpr (SK > 1u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      threadgroup float *parts = reinterpret_cast<threadgroup float *>(ws_all4);
      if (sg > 0u) {
        #pragma clang loop unroll(full)
        for (ushort i = 0u; i < 16u; ++i) parts[((sg - 1u) * 16u + i) * 32u + lane] = ct_c[i];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        for (uint s = 1u; s < SK; ++s) {
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 16u; ++i) ct_c[i] += parts[((s - 1u) * 16u + i) * 32u + lane];
        }
      }
    }
    if (sg == 0u) {
      const bool qwen4_round = (p.top_k & 0x80000000u) != 0u;
      #pragma clang loop unroll(full)
      for (ushort i = 0u; i < 16u; ++i) {
        const auto ic = ct_c.get_multidimensional_index(i);
        const uint col = n0 + uint(ic[0]);
        const uint rm = uint(ic[1]);
        if (rm < valid_rows && col < p.n) {
          const uint assign = tile_assign[rb + rm];
          const float score = float(route_scores[assign]);
          expert_output[ulong(assign) * p.n + col] =
              moe_nax_scale_down_elem(ct_c[i], score, qwen4_round);
        }
      }
    }
    return;
  }

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
  const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
  const uint c4_lo = fn >> 2u;
  const bool has_r0 = (fm < valid_rows);
  device const bfloat *x_r0 = mid_bf16 + ulong(rb + fm) * p.k + fn;

  vec<float, 8> D0(0.0f), D1(0.0f);
  for (uint g = g0; g < g1; ++g) {
    const uint k0 = g * kBK;
    MoeMivfp4Raw32 raw[2];
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      const uint idx32 = lane + f * 32u;
      raw[f] = moe_nax_fetch_mivfp4_32<PreTiled>(
          d_codes, d_ms, expert, n0 + (idx32 >> 1u), p.n, p.padded_k, g, idx32 & 1u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      const uint idx32 = lane + f * 32u;
      moe_nax_unpack_mivfp4_32_xor<Codebook, PreTiled>(raw[f], idx32 >> 1u, idx32 & 1u, ws_sg4);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint xor_m = (fm & 3u) << 2u;
    #pragma clang loop unroll(full)
    for (uint kk4 = 0u; kk4 < 16u; kk4 += 8u) {
      const uint k_cur = k0 + kk4 * 4u;
      vec<bfloat, 8> a0(0.0bf), a1(0.0bf), b00, b01, b10, b11;
      const bfloat4 va00 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_r0 + k_cur + 0u) : bfloat4(0.0bf);
      const bfloat4 va01 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_r0 + k_cur + 16u) : bfloat4(0.0bf);
      #pragma clang loop unroll(full)
      for (uint c = 0u; c < 4u; ++c) {
        a0[c] = va00[c];
        a1[c] = va01[c];
      }
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < 2u; ++r) {
        const uint r0 = fm + r * 8u;
        const uint r1 = 16u + fm + r * 8u;
        const bfloat4 vb0 = ws_sg4[r0 * 16u + ((kk4 + 0u + c4_lo) ^ xor_m)];
        const bfloat4 vb1 = ws_sg4[r0 * 16u + ((kk4 + 4u + c4_lo) ^ xor_m)];
        const bfloat4 vb2 = ws_sg4[r1 * 16u + ((kk4 + 0u + c4_lo) ^ xor_m)];
        const bfloat4 vb3 = ws_sg4[r1 * 16u + ((kk4 + 4u + c4_lo) ^ xor_m)];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
          b00[r * 4u + c] = vb0[c]; b01[r * 4u + c] = vb1[c];
          b10[r * 4u + c] = vb2[c]; b11[r * 4u + c] = vb3[c];
        }
      }
      moe_nax_mma_16x32x16(D0, D1, a0, b00, b10);
      moe_nax_mma_16x32x16(D0, D1, a1, b01, b11);
    }
  }

  if constexpr (SK > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *parts = reinterpret_cast<threadgroup float *>(ws_all4);
    if (sg > 0u) {
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 4u; ++i) {
        parts[((sg - 1u) * 8u + i) * 32u + lane] = D0[i];
        parts[((sg - 1u) * 8u + 4u + i) * 32u + lane] = D1[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      for (uint s = 1u; s < SK; ++s) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
          D0[i] += parts[((s - 1u) * 8u + i) * 32u + lane];
          D1[i] += parts[((s - 1u) * 8u + 4u + i) * 32u + lane];
        }
      }
    }
  }

  if (sg == 0u && fm < valid_rows) {
    const bool qwen4_round = (p.top_k & 0x80000000u) != 0u;
    const uint assign = tile_assign[rb + fm];
    const float score = float(route_scores[assign]);
    const bool aligned_n = ((p.n & 3u) == 0u);
    const uint col0 = n0 + fn;
    if (col0 < p.n) {
      const bfloat4 out0 = bfloat4(
          moe_nax_scale_down_elem(D0[0], score, qwen4_round),
          moe_nax_scale_down_elem(D0[1], score, qwen4_round),
          moe_nax_scale_down_elem(D0[2], score, qwen4_round),
          moe_nax_scale_down_elem(D0[3], score, qwen4_round));
      if (aligned_n && col0 + 4u <= p.n) {
        *reinterpret_cast<device bfloat4 *>(expert_output + ulong(assign) * p.n + col0) = out0;
      } else {
        for (uint j = 0u; j < 4u; ++j) {
          if (col0 + j < p.n) expert_output[ulong(assign) * p.n + col0 + j] = out0[j];
        }
      }
    }
    const uint col1 = n0 + 16u + fn;
    if (col1 < p.n) {
      const bfloat4 out1 = bfloat4(
          moe_nax_scale_down_elem(D1[0], score, qwen4_round),
          moe_nax_scale_down_elem(D1[1], score, qwen4_round),
          moe_nax_scale_down_elem(D1[2], score, qwen4_round),
          moe_nax_scale_down_elem(D1[3], score, qwen4_round));
      if (aligned_n && col1 + 4u <= p.n) {
        *reinterpret_cast<device bfloat4 *>(expert_output + ulong(assign) * p.n + col1) = out1;
      } else {
        for (uint j = 0u; j < 4u; ++j) {
          if (col1 + j < p.n) expert_output[ulong(assign) * p.n + col1 + j] = out1[j];
        }
      }
    }
  }
}

// Wide BM=32/64 MoE SwiGLU (9,472 B = 9.25 KiB <= 10.0 KiB SRAM, 0 spills!)
template <uint Codebook, bool PreTiled, uint WBM, bool Colocated = false>
inline void moe_mivfp4_nax_swiglu_wide_sk1_impl(
    device const bfloat *norm,
    device const uint *tile_assign,
    device const uint *tile_expert,
    device const uint *tile_valid_rows,
    device const uint *total_tiles,
    device const uchar *g_codes,
    device const uint *g_ms,
    device const uchar *u_codes,
    device const uint *u_ms,
    device bfloat *mid_bf16,
    constant MoeNaxGemmParams &p,
    threadgroup bfloat *Ws,
    threadgroup uint *tg_tok,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  static_assert(WBM == 32u || WBM == 64u, "WBM must be 32 or 64");
  constexpr uint kBK = 64u;
  constexpr uint kBKP = 72u;
  constexpr uint kOutColsPerTg = 32u;
  constexpr uint kSM = WBM / 2u;
  constexpr uint kTM = kSM / 16u;

  const uint n_cols = (p.n + kOutColsPerTg - 1u) / kOutColsPerTg;
  const bool use_gx32 = (p.max_tiles >> 31u) != 0u;
  const uint m_tile = use_gx32 ? ((tg.y / n_cols) * 32u + tg.x) : tg.y;
  const uint col_tile = use_gx32 ? (tg.y % n_cols) : tg.x;
  const uint tg_n0 = col_tile * kOutColsPerTg;
  if (m_tile >= total_tiles[1] || col_tile >= n_cols || tg_n0 >= p.n) {
    return;
  }
  const uint valid_rows = tile_valid_rows[m_tile];
  if (valid_rows == 0u) {
    return;
  }
  const uint packed = tile_expert[m_tile];
  const uint expert = packed & 0xFFFFu;
  const uint rb = (packed >> 16u) * 8u;

  if (tid < WBM) {
    uint tok = 0xFFFFFFFFu;
    if (tid < valid_rows) {
      const uint assign = tile_assign[rb + tid];
      if (assign != 0xFFFFFFFFu) tok = moe_source_token(assign, p);
    }
    tg_tok[tid] = tok;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint sg_m = sg >> 1u;
  const uint sg_n = sg & 1u;
  const bool compact32 = (WBM == 64u) && (valid_rows <= 32u);
  const uint m_off = sg_m * (compact32 ? 16u : kSM);
  const uint col_base = tg_n0 + sg_n * 16u;
  const bool sg_active = (m_off < valid_rows) && (col_base < p.n);

  const uint w_tile_row = tid >> 1u;
  const uint half_k = tid & 1u;
  const bool is_up = ((w_tile_row >> 4u) & 1u) != 0u;
  const uint out_col = tg_n0 + ((w_tile_row >> 5u) * 16u) + (w_tile_row & 15u);
  device const uchar *sel_codes = Colocated ? g_codes : (is_up ? u_codes : g_codes);
  device const uint *sel_ms = Colocated ? g_ms : (is_up ? u_ms : g_ms);
  if constexpr (Colocated) {
    (void)u_codes;
    (void)u_ms;
  }
  threadgroup bfloat *w_row_base = Ws + w_tile_row * kBKP;
  const uint groups = p.k / kBK;
  const uint rb_8ceil = (valid_rows + 7u) & ~7u;

  if (!moe_has_apple10_nax_layout()) {
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> gemm_op;
    auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c0 = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    auto ct_c1 = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < 16u; ++i) { ct_c0[i] = 0.0f; ct_c1[i] = 0.0f; }

    for (uint g = 0u; g < groups; ++g) {
      const uint k0 = g * kBK;
      const MoeMivfp4Raw32 raw = moe_nax_fetch_mivfp4_32<PreTiled, Colocated>(
          sel_codes, sel_ms, expert, out_col, p.n, p.padded_k, g, half_k, is_up);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      moe_nax_unpack_mivfp4_32_ws72<Codebook, PreTiled>(raw, w_row_base, half_k);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg_active) {
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < kBK; kk += 16u) {
          const threadgroup bfloat *ws_sub = Ws + (sg_n * 32u) * kBKP + kk;
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 16u; ++i) {
            const auto ib = ct_b.get_multidimensional_index(i);
            ct_b[i] = ws_sub[uint(ib[1]) * kBKP + uint(ib[0])];
          }
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 8u; ++i) {
            const auto ia = ct_a.get_multidimensional_index(i);
            const uint rm = m_off + uint(ia[1]);
            const uint tok = (rm < valid_rows) ? tg_tok[rm] : 0xFFFFFFFFu;
            const uint x_col = PreTiled ? (omlx_m5_pi16((kk + uint(ia[0])) >> 2u) * 4u + ((kk + uint(ia[0])) & 3u)) : (kk + uint(ia[0]));
            ct_a[i] = (tok != 0xFFFFFFFFu) ? norm[ulong(tok) * p.k + k0 + x_col] : bfloat(0.0f);
          }
          gemm_op.run(ct_a, ct_b, ct_c0);
          if (kTM > 1u && !compact32 && m_off + 16u < valid_rows) {
            #pragma clang loop unroll(full)
            for (ushort i = 0u; i < 8u; ++i) {
              const auto ia = ct_a.get_multidimensional_index(i);
              const uint rm = m_off + 16u + uint(ia[1]);
              const uint tok = (rm < valid_rows) ? tg_tok[rm] : 0xFFFFFFFFu;
              const uint x_col = PreTiled ? (omlx_m5_pi16((kk + uint(ia[0])) >> 2u) * 4u + ((kk + uint(ia[0])) & 3u)) : (kk + uint(ia[0]));
              ct_a[i] = (tok != 0xFFFFFFFFu) ? norm[ulong(tok) * p.k + k0 + x_col] : bfloat(0.0f);
            }
            gemm_op.run(ct_a, ct_b, ct_c1);
          }
        }
      }
    }
    if (sg_active) {
      #pragma clang loop unroll(full)
      for (uint mm = 0u; mm < kTM; ++mm) {
        if ((mm == 0u || !compact32) && (m_off + mm * 16u < valid_rows)) {
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 16u; ++i) {
            const auto idx_g = ct_c0.get_multidimensional_index(i);
            const uint c_g = uint(idx_g[0]);
            const uint r_g = uint(idx_g[1]);
            if (c_g < 16u) {
              const uint col = col_base + c_g;
              const uint rm = m_off + mm * 16u + r_g;
              if (col < p.n && rm < valid_rows) {
                float gv = (mm == 0u) ? ct_c0[i] : ct_c1[i];
                float uv = 0.0f;
                #pragma clang loop unroll(full)
                for (ushort j = 0u; j < 16u; ++j) {
                  const auto idx_u = ct_c0.get_multidimensional_index(j);
                  if (uint(idx_u[0]) == c_g + 16u && uint(idx_u[1]) == r_g)
                    uv = (mm == 0u) ? ct_c0[j] : ct_c1[j];
                }
                mid_bf16[ulong(rb + rm) * p.n + col] =
                    bfloat(nax_silu_f32(float(bfloat(gv))) * float(bfloat(uv)));
              } else if (col < p.n && rm < rb_8ceil) {
                mid_bf16[ulong(rb + rm) * p.n + col] = bfloat(0.0f);
              }
            }
          }
        }
      }
    }
    return;
  }

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
  const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
  const threadgroup bfloat *ws_sg = Ws + (sg_n * 32u + fm) * kBKP + fn;

  ulong a_off[kTM][2];
  bool a_ok[kTM][2];
  #pragma clang loop unroll(full)
  for (uint mm = 0u; mm < kTM; ++mm) {
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 2u; ++h) {
      const uint rm = m_off + mm * 16u + fm + h * 8u;
      const uint tok = ((mm == 0u || !compact32) && rm < valid_rows) ? tg_tok[rm] : 0xFFFFFFFFu;
      a_ok[mm][h] = (tok != 0xFFFFFFFFu);
      a_off[mm][h] = a_ok[mm][h] ? (ulong(tok) * p.k + fn) : 0ul;
    }
  }

  vec<float, 8> D[kTM][2];
  #pragma clang loop unroll(full)
  for (uint mm = 0u; mm < kTM; ++mm) {
    D[mm][0] = vec<float, 8>(0.0f);
    D[mm][1] = vec<float, 8>(0.0f);
  }

  MoeMivfp4Raw32 raw = moe_nax_fetch_mivfp4_32<PreTiled, Colocated>(
      sel_codes, sel_ms, expert, out_col, p.n, p.padded_k, 0u, half_k, is_up);

  for (uint g = 0u; g < groups; ++g) {
    const uint k0 = g * kBK;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    moe_nax_unpack_mivfp4_32_ws72<Codebook, PreTiled>(raw, w_row_base, half_k);
    if (g + 1u < groups) {
      raw = moe_nax_fetch_mivfp4_32<PreTiled, Colocated>(
          sel_codes, sel_ms, expert, out_col, p.n, p.padded_k, g + 1u, half_k, is_up);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
      #pragma clang loop unroll(disable)
      for (uint kk = 0u; kk < kBK; kk += 32u) {
        vec<bfloat, 8> b00, b01, b10, b11;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
          const bfloat4 vb0 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 0u);
          const bfloat4 vb1 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 16u);
          const bfloat4 vb2 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 0u);
          const bfloat4 vb3 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 16u);
          #pragma clang loop unroll(full)
          for (uint c = 0u; c < 4u; ++c) {
            b00[r * 4u + c] = vb0[c]; b01[r * 4u + c] = vb1[c];
            b10[r * 4u + c] = vb2[c]; b11[r * 4u + c] = vb3[c];
          }
        }
        #pragma clang loop unroll(full)
        for (uint mm = 0u; mm < kTM; ++mm) {
          if ((mm == 0u || !compact32) && (m_off + mm * 16u < valid_rows)) {
            vec<bfloat, 8> a0, a1;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
              const bfloat4 va0 = a_ok[mm][r]
                  ? *reinterpret_cast<device const bfloat4 *>(norm + a_off[mm][r] + k0 + kk + 0u)
                  : bfloat4(0.0bf);
              const bfloat4 va1 = a_ok[mm][r]
                  ? *reinterpret_cast<device const bfloat4 *>(norm + a_off[mm][r] + k0 + kk + 16u)
                  : bfloat4(0.0bf);
              #pragma clang loop unroll(full)
              for (uint c = 0u; c < 4u; ++c) {
                a0[r * 4u + c] = va0[c];
                a1[r * 4u + c] = va1[c];
              }
            }
            moe_nax_mma_16x32x16(D[mm][0], D[mm][1], a0, b00, b10);
            moe_nax_mma_16x32x16(D[mm][0], D[mm][1], a1, b01, b11);
          }
        }
      }
    }
  }

  if (sg_active && col_base + fn < p.n) {
    #pragma clang loop unroll(full)
    for (uint mm = 0u; mm < kTM; ++mm) {
      if ((mm == 0u || !compact32) && (m_off + mm * 16u < valid_rows)) {
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 2u; ++h) {
          const uint rm = m_off + mm * 16u + fm + h * 8u;
          if (rm < valid_rows) {
            bfloat4 ov;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
              const uint e = h * 4u + j;
              ov[j] = bfloat(nax_silu_f32(float(bfloat(D[mm][0][e]))) * float(bfloat(D[mm][1][e])));
            }
            *reinterpret_cast<device bfloat4 *>(mid_bf16 + ulong(rb + rm) * p.n + col_base + fn) = ov;
          } else if (rm < rb_8ceil) {
            *reinterpret_cast<device bfloat4 *>(mid_bf16 + ulong(rb + rm) * p.n + col_base + fn) = bfloat4(0.0bf);
          }
        }
      }
    }
  }
}

// Wide BM=32/64 MoE Down Scatter (9,216 B = 9.00 KiB <= 10.0 KiB SRAM, 0 spills!)
template <uint Codebook, bool PreTiled, uint WBM>
inline void moe_mivfp4_nax_down_scatter_wide_sk1_impl(
    device const bfloat *mid_bf16,
    device const uint *tile_expert,
    device const uint *tile_valid_rows,
    device const uint *tile_assign,
    device const uint *total_tiles,
    device const bfloat *route_scores,
    device const uchar *d_codes,
    device const uint *d_ms,
    device bfloat *expert_output,
    constant MoeNaxGemmParams &p,
    threadgroup bfloat *Ws,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  static_assert(WBM == 32u || WBM == 64u, "WBM must be 32 or 64");
  constexpr uint kBK = 64u;
  constexpr uint kBKP = 72u;
  constexpr uint kOutColsPerTg = 64u;
  constexpr uint kSM = WBM / 2u;
  constexpr uint kTM = kSM / 16u;

  const uint n_cols = (p.n + kOutColsPerTg - 1u) / kOutColsPerTg;
  const bool use_gx32 = (p.max_tiles >> 31u) != 0u;
  const uint m_tile = use_gx32 ? ((tg.y / n_cols) * 32u + tg.x) : tg.y;
  const uint col_tile = use_gx32 ? (tg.y % n_cols) : tg.x;
  const uint tg_n0 = col_tile * kOutColsPerTg;
  if (m_tile >= total_tiles[1] || col_tile >= n_cols || tg_n0 >= p.n) {
    return;
  }
  const uint valid_rows = tile_valid_rows[m_tile];
  if (valid_rows == 0u) {
    return;
  }
  const uint packed = tile_expert[m_tile];
  const uint expert = packed & 0xFFFFu;
  const uint rb = (packed >> 16u) * 8u;

  const uint sg_m = sg >> 1u;
  const uint sg_n = sg & 1u;
  const bool compact32 = (WBM == 64u) && (valid_rows <= 32u);
  const uint m_off = sg_m * (compact32 ? 16u : kSM);
  const bool sg_active = (m_off < valid_rows);

  const uint w_tile_row = tid >> 1u;
  const uint half_k = tid & 1u;
  const uint out_col = tg_n0 + w_tile_row;
  threadgroup bfloat *w_row_base = Ws + w_tile_row * kBKP;
  const uint groups = p.k / kBK;

  if (!moe_has_apple10_nax_layout()) {
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> gemm_op;
    auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c0 = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    auto ct_c1 = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < 16u; ++i) { ct_c0[i] = 0.0f; ct_c1[i] = 0.0f; }

    for (uint g = 0u; g < groups; ++g) {
      const uint k0 = g * kBK;
      const MoeMivfp4Raw32 raw = moe_nax_fetch_mivfp4_32<PreTiled>(
          d_codes, d_ms, expert, out_col, p.n, p.padded_k, g, half_k);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      moe_nax_unpack_mivfp4_32_ws72<Codebook, PreTiled>(raw, w_row_base, half_k);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg_active) {
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < kBK; kk += 16u) {
          const threadgroup bfloat *ws_sub = Ws + (sg_n * 32u) * kBKP + kk;
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 16u; ++i) {
            const auto ib = ct_b.get_multidimensional_index(i);
            ct_b[i] = ws_sub[uint(ib[1]) * kBKP + uint(ib[0])];
          }
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 8u; ++i) {
            const auto ia = ct_a.get_multidimensional_index(i);
            const uint rm = m_off + uint(ia[1]);
            const uint x_col = PreTiled ? (omlx_m5_pi16((kk + uint(ia[0])) >> 2u) * 4u + ((kk + uint(ia[0])) & 3u)) : (kk + uint(ia[0]));
            ct_a[i] = (rm < valid_rows) ? mid_bf16[ulong(rb + rm) * p.k + k0 + x_col] : bfloat(0.0f);
          }
          gemm_op.run(ct_a, ct_b, ct_c0);
          if (kTM > 1u && !compact32 && m_off + 16u < valid_rows) {
            #pragma clang loop unroll(full)
            for (ushort i = 0u; i < 8u; ++i) {
              const auto ia = ct_a.get_multidimensional_index(i);
              const uint rm = m_off + 16u + uint(ia[1]);
              const uint x_col = PreTiled ? (omlx_m5_pi16((kk + uint(ia[0])) >> 2u) * 4u + ((kk + uint(ia[0])) & 3u)) : (kk + uint(ia[0]));
              ct_a[i] = (rm < valid_rows) ? mid_bf16[ulong(rb + rm) * p.k + k0 + x_col] : bfloat(0.0f);
            }
            gemm_op.run(ct_a, ct_b, ct_c1);
          }
        }
      }
    }
    if (sg_active) {
      const bool qwen4_round = (p.top_k & 0x80000000u) != 0u;
      #pragma clang loop unroll(full)
      for (uint mm = 0u; mm < kTM; ++mm) {
        if ((mm == 0u || !compact32) && (m_off + mm * 16u < valid_rows)) {
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 16u; ++i) {
            if (ct_c0.is_valid_element(i)) {
              const auto idx = ct_c0.get_multidimensional_index(i);
              const uint col = tg_n0 + sg_n * 32u + uint(idx[0]);
              const uint rm = m_off + mm * 16u + uint(idx[1]);
              if (rm < valid_rows && col < p.n) {
                const uint assign = tile_assign[rb + rm];
                const float score = float(route_scores[assign]);
                const float val = (mm == 0u) ? ct_c0[i] : ct_c1[i];
                expert_output[ulong(assign) * p.n + col] =
                    moe_nax_scale_down_elem(val, score, qwen4_round);
              }
            }
          }
        }
      }
    }
    return;
  }

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
  const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
  const threadgroup bfloat *ws_sg = Ws + (sg_n * 32u + fm) * kBKP + fn;

  ulong a_off[kTM][2];
  bool a_ok[kTM][2];
  #pragma clang loop unroll(full)
  for (uint mm = 0u; mm < kTM; ++mm) {
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 2u; ++h) {
      const uint rm = m_off + mm * 16u + fm + h * 8u;
      a_ok[mm][h] = (mm == 0u || !compact32) && (rm < valid_rows);
      a_off[mm][h] = a_ok[mm][h] ? (ulong(rb + rm) * p.k + fn) : 0ul;
    }
  }

  vec<float, 8> D[kTM][2];
  #pragma clang loop unroll(full)
  for (uint mm = 0u; mm < kTM; ++mm) {
    D[mm][0] = vec<float, 8>(0.0f);
    D[mm][1] = vec<float, 8>(0.0f);
  }

  MoeMivfp4Raw32 raw = moe_nax_fetch_mivfp4_32<PreTiled>(
      d_codes, d_ms, expert, out_col, p.n, p.padded_k, 0u, half_k);

  for (uint g = 0u; g < groups; ++g) {
    const uint k0 = g * kBK;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    moe_nax_unpack_mivfp4_32_ws72<Codebook, PreTiled>(raw, w_row_base, half_k);
    if (g + 1u < groups) {
      raw = moe_nax_fetch_mivfp4_32<PreTiled>(
          d_codes, d_ms, expert, out_col, p.n, p.padded_k, g + 1u, half_k);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
      #pragma clang loop unroll(disable)
      for (uint kk = 0u; kk < kBK; kk += 32u) {
        vec<bfloat, 8> b00, b01, b10, b11;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
          const bfloat4 vb0 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 0u);
          const bfloat4 vb1 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 16u);
          const bfloat4 vb2 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 0u);
          const bfloat4 vb3 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 16u);
          #pragma clang loop unroll(full)
          for (uint c = 0u; c < 4u; ++c) {
            b00[r * 4u + c] = vb0[c]; b01[r * 4u + c] = vb1[c];
            b10[r * 4u + c] = vb2[c]; b11[r * 4u + c] = vb3[c];
          }
        }
        #pragma clang loop unroll(full)
        for (uint mm = 0u; mm < kTM; ++mm) {
          if ((mm == 0u || !compact32) && (m_off + mm * 16u < valid_rows)) {
            vec<bfloat, 8> a0, a1;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
              const bfloat4 va0 = a_ok[mm][r]
                  ? *reinterpret_cast<device const bfloat4 *>(mid_bf16 + a_off[mm][r] + k0 + kk + 0u)
                  : bfloat4(0.0bf);
              const bfloat4 va1 = a_ok[mm][r]
                  ? *reinterpret_cast<device const bfloat4 *>(mid_bf16 + a_off[mm][r] + k0 + kk + 16u)
                  : bfloat4(0.0bf);
              #pragma clang loop unroll(full)
              for (uint c = 0u; c < 4u; ++c) {
                a0[r * 4u + c] = va0[c];
                a1[r * 4u + c] = va1[c];
              }
            }
            moe_nax_mma_16x32x16(D[mm][0], D[mm][1], a0, b00, b10);
            moe_nax_mma_16x32x16(D[mm][0], D[mm][1], a1, b01, b11);
          }
        }
      }
    }
  }

  if (sg_active) {
    const bool qwen4_round = (p.top_k & 0x80000000u) != 0u;
    const bool aligned_n = ((p.n & 3u) == 0u);
    #pragma clang loop unroll(full)
    for (uint mm = 0u; mm < kTM; ++mm) {
      if ((mm == 0u || !compact32) && (m_off + mm * 16u < valid_rows)) {
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 2u; ++h) {
          const uint rm = m_off + mm * 16u + fm + h * 8u;
          if (rm < valid_rows) {
            const uint assign = tile_assign[rb + rm];
            const float score = float(route_scores[assign]);
            #pragma clang loop unroll(full)
            for (uint nn = 0u; nn < 2u; ++nn) {
              const uint col = tg_n0 + sg_n * 32u + nn * 16u + fn;
              if (col < p.n) {
                const uint e = h * 4u;
                const bfloat4 out_v = bfloat4(
                    moe_nax_scale_down_elem(D[mm][nn][e + 0u], score, qwen4_round),
                    moe_nax_scale_down_elem(D[mm][nn][e + 1u], score, qwen4_round),
                    moe_nax_scale_down_elem(D[mm][nn][e + 2u], score, qwen4_round),
                    moe_nax_scale_down_elem(D[mm][nn][e + 3u], score, qwen4_round));
                if (aligned_n && col + 4u <= p.n) {
                  *reinterpret_cast<device bfloat4 *>(expert_output + ulong(assign) * p.n + col) = out_v;
                } else {
                  for (uint j = 0u; j < 4u; ++j) {
                    if (col + j < p.n) expert_output[ulong(assign) * p.n + col + j] = out_v[j];
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

#define OMLX_M5_MOE_MIVFP4_NAX_INSTANTIATE(PREFIX, CB, PRETILED)                \
  [[max_total_threads_per_threadgroup(128)]]                                    \
  kernel void omlx_m5_moe_##PREFIX##_nax_swiglu_n16_sk4(                        \
      device const bfloat *norm [[buffer(0)]],                                  \
      device const uint *tile_assign [[buffer(1)]],                             \
      device const uint *tile_expert [[buffer(2)]],                             \
      device const uint *tile_valid_rows [[buffer(3)]],                         \
      device const uint *total_tiles [[buffer(4)]],                             \
      device const uchar *g_codes [[buffer(5)]],                                \
      device const uint *g_ms [[buffer(6)]],                                    \
      device const uchar *u_codes [[buffer(7)]],                                \
      device const uint *u_ms [[buffer(8)]],                                    \
      device bfloat *mid_bf16 [[buffer(9)]],                                    \
      constant MoeNaxGemmParams &p [[buffer(10)]],                              \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    alignas(16) threadgroup bfloat4 ws[4u * 512u];                              \
    moe_mivfp4_nax_swiglu_n16_sk4_impl<CB, PRETILED>(                           \
        norm, tile_assign, tile_expert, tile_valid_rows, total_tiles, g_codes,  \
        g_ms, u_codes, u_ms, mid_bf16, p, ws, lane, sg, tg);                    \
  }                                                                             \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void omlx_m5_moe_##PREFIX##_nax_down_scatter_n32_sk2(                  \
      device const bfloat *mid_bf16 [[buffer(0)]],                              \
      device const uint *tile_expert [[buffer(1)]],                             \
      device const uint *tile_valid_rows [[buffer(2)]],                         \
      device const uint *tile_assign [[buffer(3)]],                             \
      device const uint *total_tiles [[buffer(4)]],                             \
      device const bfloat *route_scores [[buffer(5)]],                          \
      device const uchar *d_codes [[buffer(6)]],                                \
      device const uint *d_ms [[buffer(7)]],                                    \
      device bfloat *expert_output [[buffer(8)]],                               \
      constant MoeNaxGemmParams &p [[buffer(9)]],                               \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    alignas(16) threadgroup bfloat4 ws[2u * 512u];                              \
    moe_mivfp4_nax_down_scatter_n32_impl<CB, PRETILED, 2u>(                     \
        mid_bf16, tile_expert, tile_valid_rows, tile_assign, total_tiles,       \
        route_scores, d_codes, d_ms, expert_output, p, ws, lane, sg, tg);       \
  }                                                                             \
  [[max_total_threads_per_threadgroup(128)]]                                    \
  kernel void omlx_m5_moe_##PREFIX##_nax_down_scatter_n32_sk4(                  \
      device const bfloat *mid_bf16 [[buffer(0)]],                              \
      device const uint *tile_expert [[buffer(1)]],                             \
      device const uint *tile_valid_rows [[buffer(2)]],                         \
      device const uint *tile_assign [[buffer(3)]],                             \
      device const uint *total_tiles [[buffer(4)]],                             \
      device const bfloat *route_scores [[buffer(5)]],                          \
      device const uchar *d_codes [[buffer(6)]],                                \
      device const uint *d_ms [[buffer(7)]],                                    \
      device bfloat *expert_output [[buffer(8)]],                               \
      constant MoeNaxGemmParams &p [[buffer(9)]],                               \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    alignas(16) threadgroup bfloat4 ws[4u * 512u];                              \
    moe_mivfp4_nax_down_scatter_n32_impl<CB, PRETILED, 4u>(                     \
        mid_bf16, tile_expert, tile_valid_rows, tile_assign, total_tiles,       \
        route_scores, d_codes, d_ms, expert_output, p, ws, lane, sg, tg);       \
  }                                                                             \
  [[max_total_threads_per_threadgroup(128)]]                                    \
  kernel void omlx_m5_moe_##PREFIX##_nax_swiglu_bm32_bn64_sk1(                  \
      device const bfloat *norm [[buffer(0)]],                                  \
      device const uint *tile_assign [[buffer(1)]],                             \
      device const uint *tile_expert [[buffer(2)]],                             \
      device const uint *tile_valid_rows [[buffer(3)]],                         \
      device const uint *total_tiles [[buffer(4)]],                             \
      device const uchar *g_codes [[buffer(5)]],                                \
      device const uint *g_ms [[buffer(6)]],                                    \
      device const uchar *u_codes [[buffer(7)]],                                \
      device const uint *u_ms [[buffer(8)]],                                    \
      device bfloat *mid_bf16 [[buffer(9)]],                                    \
      constant MoeNaxGemmParams &p [[buffer(10)]],                              \
      uint tid [[thread_index_in_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    alignas(16) threadgroup bfloat Ws[64u * 72u];                               \
    threadgroup uint tg_tok[32u];                                               \
    moe_mivfp4_nax_swiglu_wide_sk1_impl<CB, PRETILED, 32u>(                     \
        norm, tile_assign, tile_expert, tile_valid_rows, total_tiles, g_codes,  \
        g_ms, u_codes, u_ms, mid_bf16, p, Ws, tg_tok, tid, lane, sg, tg);       \
  }                                                                             \
  [[max_total_threads_per_threadgroup(128)]]                                    \
  kernel void omlx_m5_moe_##PREFIX##_nax_swiglu_bm64_bn64_sk1(                  \
      device const bfloat *norm [[buffer(0)]],                                  \
      device const uint *tile_assign [[buffer(1)]],                             \
      device const uint *tile_expert [[buffer(2)]],                             \
      device const uint *tile_valid_rows [[buffer(3)]],                         \
      device const uint *total_tiles [[buffer(4)]],                             \
      device const uchar *g_codes [[buffer(5)]],                                \
      device const uint *g_ms [[buffer(6)]],                                    \
      device const uchar *u_codes [[buffer(7)]],                                \
      device const uint *u_ms [[buffer(8)]],                                    \
      device bfloat *mid_bf16 [[buffer(9)]],                                    \
      constant MoeNaxGemmParams &p [[buffer(10)]],                              \
      uint tid [[thread_index_in_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    alignas(16) threadgroup bfloat Ws[64u * 72u];                               \
    threadgroup uint tg_tok[64u];                                               \
    moe_mivfp4_nax_swiglu_wide_sk1_impl<CB, PRETILED, 64u>(                     \
        norm, tile_assign, tile_expert, tile_valid_rows, total_tiles, g_codes,  \
        g_ms, u_codes, u_ms, mid_bf16, p, Ws, tg_tok, tid, lane, sg, tg);       \
  }                                                                             \
  [[max_total_threads_per_threadgroup(128)]]                                    \
  kernel void omlx_m5_moe_##PREFIX##_nax_down_scatter_bm32_bn64_sk1(            \
      device const bfloat *mid_bf16 [[buffer(0)]],                              \
      device const uint *tile_expert [[buffer(1)]],                             \
      device const uint *tile_valid_rows [[buffer(2)]],                         \
      device const uint *tile_assign [[buffer(3)]],                             \
      device const uint *total_tiles [[buffer(4)]],                             \
      device const bfloat *route_scores [[buffer(5)]],                          \
      device const uchar *d_codes [[buffer(6)]],                                \
      device const uint *d_ms [[buffer(7)]],                                    \
      device bfloat *expert_output [[buffer(8)]],                               \
      constant MoeNaxGemmParams &p [[buffer(9)]],                               \
      uint tid [[thread_index_in_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    alignas(16) threadgroup bfloat Ws[64u * 72u];                               \
    moe_mivfp4_nax_down_scatter_wide_sk1_impl<CB, PRETILED, 32u>(               \
        mid_bf16, tile_expert, tile_valid_rows, tile_assign, total_tiles,       \
        route_scores, d_codes, d_ms, expert_output, p, Ws, tid, lane, sg, tg);  \
  }                                                                             \
  [[max_total_threads_per_threadgroup(128)]]                                    \
  kernel void omlx_m5_moe_##PREFIX##_nax_down_scatter_bm64_bn64_sk1(            \
      device const bfloat *mid_bf16 [[buffer(0)]],                              \
      device const uint *tile_expert [[buffer(1)]],                             \
      device const uint *tile_valid_rows [[buffer(2)]],                         \
      device const uint *tile_assign [[buffer(3)]],                             \
      device const uint *total_tiles [[buffer(4)]],                             \
      device const bfloat *route_scores [[buffer(5)]],                          \
      device const uchar *d_codes [[buffer(6)]],                                \
      device const uint *d_ms [[buffer(7)]],                                    \
      device bfloat *expert_output [[buffer(8)]],                               \
      constant MoeNaxGemmParams &p [[buffer(9)]],                               \
      uint tid [[thread_index_in_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    alignas(16) threadgroup bfloat Ws[64u * 72u];                               \
    moe_mivfp4_nax_down_scatter_wide_sk1_impl<CB, PRETILED, 64u>(               \
        mid_bf16, tile_expert, tile_valid_rows, tile_assign, total_tiles,       \
        route_scores, d_codes, d_ms, expert_output, p, Ws, tid, lane, sg, tg);  \
  }

OMLX_M5_MOE_MIVFP4_NAX_INSTANTIATE(mivfp4_e2m1, 0u, true)
OMLX_M5_MOE_MIVFP4_NAX_INSTANTIATE(mivfp4_gauss, 1u, true)
OMLX_M5_MOE_MIVFP4_NAX_INSTANTIATE(mivfp4_e2m1_untiled, 0u, false)
OMLX_M5_MOE_MIVFP4_NAX_INSTANTIATE(mivfp4_gauss_untiled, 1u, false)

#define OMLX_M5_MOE_MIVFP4_NAX_COLOC_SWIGLU(PREFIX, CB)                         \
  [[max_total_threads_per_threadgroup(128)]]                                    \
  kernel void omlx_m5_moe_##PREFIX##_nax_swiglu_n16_sk4(                        \
      device const bfloat *norm [[buffer(0)]],                                  \
      device const uint *tile_assign [[buffer(1)]],                             \
      device const uint *tile_expert [[buffer(2)]],                             \
      device const uint *tile_valid_rows [[buffer(3)]],                         \
      device const uint *total_tiles [[buffer(4)]],                             \
      device const uchar *g_codes [[buffer(5)]],                                \
      device const uint *g_ms [[buffer(6)]],                                    \
      device const uchar *u_codes [[buffer(7)]],                                \
      device const uint *u_ms [[buffer(8)]],                                    \
      device bfloat *mid_bf16 [[buffer(9)]],                                    \
      constant MoeNaxGemmParams &p [[buffer(10)]],                              \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    alignas(16) threadgroup bfloat4 ws[4u * 512u];                              \
    moe_mivfp4_nax_swiglu_n16_sk4_impl<CB, true, true>(                         \
        norm, tile_assign, tile_expert, tile_valid_rows, total_tiles, g_codes,  \
        g_ms, u_codes, u_ms, mid_bf16, p, ws, lane, sg, tg);                    \
  }                                                                             \
  [[max_total_threads_per_threadgroup(128)]]                                    \
  kernel void omlx_m5_moe_##PREFIX##_nax_swiglu_bm32_bn64_sk1(                  \
      device const bfloat *norm [[buffer(0)]],                                  \
      device const uint *tile_assign [[buffer(1)]],                             \
      device const uint *tile_expert [[buffer(2)]],                             \
      device const uint *tile_valid_rows [[buffer(3)]],                         \
      device const uint *total_tiles [[buffer(4)]],                             \
      device const uchar *g_codes [[buffer(5)]],                                \
      device const uint *g_ms [[buffer(6)]],                                    \
      device const uchar *u_codes [[buffer(7)]],                                \
      device const uint *u_ms [[buffer(8)]],                                    \
      device bfloat *mid_bf16 [[buffer(9)]],                                    \
      constant MoeNaxGemmParams &p [[buffer(10)]],                              \
      uint tid [[thread_index_in_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    alignas(16) threadgroup bfloat Ws[64u * 72u];                               \
    threadgroup uint tg_tok[32u];                                               \
    moe_mivfp4_nax_swiglu_wide_sk1_impl<CB, true, 32u, true>(                   \
        norm, tile_assign, tile_expert, tile_valid_rows, total_tiles, g_codes,  \
        g_ms, u_codes, u_ms, mid_bf16, p, Ws, tg_tok, tid, lane, sg, tg);       \
  }                                                                             \
  [[max_total_threads_per_threadgroup(128)]]                                    \
  kernel void omlx_m5_moe_##PREFIX##_nax_swiglu_bm64_bn64_sk1(                  \
      device const bfloat *norm [[buffer(0)]],                                  \
      device const uint *tile_assign [[buffer(1)]],                             \
      device const uint *tile_expert [[buffer(2)]],                             \
      device const uint *tile_valid_rows [[buffer(3)]],                         \
      device const uint *total_tiles [[buffer(4)]],                             \
      device const uchar *g_codes [[buffer(5)]],                                \
      device const uint *g_ms [[buffer(6)]],                                    \
      device const uchar *u_codes [[buffer(7)]],                                \
      device const uint *u_ms [[buffer(8)]],                                    \
      device bfloat *mid_bf16 [[buffer(9)]],                                    \
      constant MoeNaxGemmParams &p [[buffer(10)]],                              \
      uint tid [[thread_index_in_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    alignas(16) threadgroup bfloat Ws[64u * 72u];                               \
    threadgroup uint tg_tok[64u];                                               \
    moe_mivfp4_nax_swiglu_wide_sk1_impl<CB, true, 64u, true>(                   \
        norm, tile_assign, tile_expert, tile_valid_rows, total_tiles, g_codes,  \
        g_ms, u_codes, u_ms, mid_bf16, p, Ws, tg_tok, tid, lane, sg, tg);       \
  }

OMLX_M5_MOE_MIVFP4_NAX_COLOC_SWIGLU(mivfp4_e2m1_coloc, 0u)
OMLX_M5_MOE_MIVFP4_NAX_COLOC_SWIGLU(mivfp4_gauss_coloc, 1u)
#undef OMLX_M5_MOE_MIVFP4_NAX_COLOC_SWIGLU

// ============================================================================
// MIVFP4 9-Expert Fused Batched Decode/Verify (B=1..8, 2 dispatches total!)
// - Supports routed experts in mivfp4 (PreTiled pi64 or Untiled linear)
//   and shared_expert in mivfp4 (e2m1/gauss, tiled or untiled) OR q8_lane_v2 (mivfp4e)!
// ============================================================================

template <uint Codebook>
inline float moe9_mivfp4_dot8_pi64(
    device const uchar *c_row,
    uint ms_u,
    uint q2, // 0..7 (each lane processes 2 quartets = 8 elements in G=64)
    float4 x0,
    float4 x1,
    float acc) {
  const float sc = omlx_m5_mivfp4_super_scale_f32(ms_u);
  const uint c_s0 = omlx_m5_pi16(q2 * 2u + 0u);
  const uint c_s1 = omlx_m5_pi16(q2 * 2u + 1u);
  const uint pk0 = uint(reinterpret_cast<device const ushort *>(c_row)[c_s0]);
  const uint pk1 = uint(reinterpret_cast<device const ushort *>(c_row)[c_s1]);
  const int u_s = int(omlx_m5_mivfp4_sub_scale_i8(ms_u, q2 >> 1u));
  float d = 0.0f;
  d = fma(x0.x, float(int(omlx_m5_mivfp4_decode_unit_i8<Codebook>(pk0 >>  0u)) * u_s), d);
  d = fma(x0.y, float(int(omlx_m5_mivfp4_decode_unit_i8<Codebook>(pk0 >>  4u)) * u_s), d);
  d = fma(x0.z, float(int(omlx_m5_mivfp4_decode_unit_i8<Codebook>(pk0 >>  8u)) * u_s), d);
  d = fma(x0.w, float(int(omlx_m5_mivfp4_decode_unit_i8<Codebook>(pk0 >> 12u)) * u_s), d);
  d = fma(x1.x, float(int(omlx_m5_mivfp4_decode_unit_i8<Codebook>(pk1 >>  0u)) * u_s), d);
  d = fma(x1.y, float(int(omlx_m5_mivfp4_decode_unit_i8<Codebook>(pk1 >>  4u)) * u_s), d);
  d = fma(x1.z, float(int(omlx_m5_mivfp4_decode_unit_i8<Codebook>(pk1 >>  8u)) * u_s), d);
  d = fma(x1.w, float(int(omlx_m5_mivfp4_decode_unit_i8<Codebook>(pk1 >> 12u)) * u_s), d);
  return fma(sc, d, acc);
}

template <uint Codebook>
inline float moe9_mivfp4_dot8_linear(
    device const uchar *c_row,
    uint ms_u,
    uint q2, // 0..7
    float4 x0,
    float4 x1,
    float acc) {
  const float sc = omlx_m5_mivfp4_super_scale_f32(ms_u);
  const uint pk = reinterpret_cast<device const uint *>(c_row)[q2];
  const int u_s = int(omlx_m5_mivfp4_sub_scale_i8(ms_u, q2 >> 1u));
  float d = 0.0f;
  d = fma(x0.x, float(int(omlx_m5_mivfp4_decode_unit_i8<Codebook>(pk >>  0u)) * u_s), d);
  d = fma(x0.y, float(int(omlx_m5_mivfp4_decode_unit_i8<Codebook>(pk >>  4u)) * u_s), d);
  d = fma(x0.z, float(int(omlx_m5_mivfp4_decode_unit_i8<Codebook>(pk >>  8u)) * u_s), d);
  d = fma(x0.w, float(int(omlx_m5_mivfp4_decode_unit_i8<Codebook>(pk >> 12u)) * u_s), d);
  d = fma(x1.x, float(int(omlx_m5_mivfp4_decode_unit_i8<Codebook>(pk >> 16u)) * u_s), d);
  d = fma(x1.y, float(int(omlx_m5_mivfp4_decode_unit_i8<Codebook>(pk >> 20u)) * u_s), d);
  d = fma(x1.z, float(int(omlx_m5_mivfp4_decode_unit_i8<Codebook>(pk >> 24u)) * u_s), d);
  d = fma(x1.w, float(int(omlx_m5_mivfp4_decode_unit_i8<Codebook>(pk >> 28u)) * u_s), d);
  return fma(sc, d, acc);
}

inline float moe9_q8_dot8_pi64(
    device const uchar *c_row,
    uint sb_u,
    uint q2,
    float4 x0,
    float4 x1,
    float lsum8,
    float acc) {
  const float sc = as_type<float>((sb_u & 0xFFFFu) << 16u);
  const float bi = as_type<float>(sb_u & 0xFFFF0000u) - 1024.0f * sc;
  const uint c_s0 = omlx_m5_pi16(q2 * 2u + 0u);
  const uint c_s1 = omlx_m5_pi16(q2 * 2u + 1u);
  const uchar4 b0 = reinterpret_cast<device const uchar4 *>(c_row)[c_s0];
  const uchar4 b1 = reinterpret_cast<device const uchar4 *>(c_row)[c_s1];
  float d = 0.0f;
  d = fma(x0.x, float(as_type<half>(ushort(0x6400u | b0.x))), d);
  d = fma(x0.y, float(as_type<half>(ushort(0x6400u | b0.y))), d);
  d = fma(x0.z, float(as_type<half>(ushort(0x6400u | b0.z))), d);
  d = fma(x0.w, float(as_type<half>(ushort(0x6400u | b0.w))), d);
  d = fma(x1.x, float(as_type<half>(ushort(0x6400u | b1.x))), d);
  d = fma(x1.y, float(as_type<half>(ushort(0x6400u | b1.y))), d);
  d = fma(x1.z, float(as_type<half>(ushort(0x6400u | b1.z))), d);
  d = fma(x1.w, float(as_type<half>(ushort(0x6400u | b1.w))), d);
  return fma(sc, d, fma(bi, lsum8, acc));
}

// p.shared_tiled encodes shared expert mode:
//   1u: mivfp4 Same-Codebook PreTiled (nax_lane_v2)
//   2u: mivfp4 Other-Codebook PreTiled (nax_lane_v2)
//   3u: q8_lane_v2 PreTiled (mivfp4e mixed precision!)
//   0u: mivfp4 Same-Codebook Untiled (rowsplit)
template <uint Codebook, bool PreTiled>
inline void moe9_mivfp4_swiglu_bt_impl(
    device const bfloat *norm,
    device const uint *route_ids,
    device const uchar *routed_gc,
    device const uint *routed_gms,
    device const uchar *routed_uc,
    device const uint *routed_ums,
    device const uchar *shared_gc,
    device const uint *shared_gms,
    device const uchar *shared_uc,
    device const uint *shared_ums,
    device bfloat *mid_out,
    threadgroup bfloat4 (&tg_x4)[512],
    constant Moe9GemmBtParams &p,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  const uint slots = p.top_k + 1u;
  const uint b = tg.y / slots;
  const uint slot = tg.y - b * slots;
  const uint tg_row0 = tg.x * 4u;
  if (b >= p.rows || slot > p.top_k || tg_row0 >= p.f) {
    return;
  }
  uint exp_id = 0u;
  if (slot < p.top_k) {
    exp_id = route_ids[ulong(b) * p.top_k + slot];
    if (exp_id >= p.num_experts) {
      if (tid < 4u && tg_row0 + tid < p.f) {
        mid_out[ulong(tg.y) * p.f + tg_row0 + tid] = bfloat(0.0f);
      }
      return;
    }
  }

  const uint row_sg = tg_row0 + sg * 2u;
  const bool valid0 = (row_sg + 0u < p.f);
  const bool valid1 = (row_sg + 1u < p.f);
  const uint g_sub = lane >> 3u; // 0..3 (4 groups of 64 = 256 K-elems per step!)
  const uint q2 = lane & 7u;     // 0..7 (8 elems per lane)
  const uint groups = p.h >> 6u;
  const uint r_groups = p.routed_padded_k >> 6u;
  const uint s_groups = p.shared_padded_k >> 6u;
  const uint padded_f = (p.f + 15u) & ~15u;
  const uint tiles_f = padded_f >> 4u;

  float ag0 = 0.0f, ag1 = 0.0f;
  float au0 = 0.0f, au1 = 0.0f;
  device const bfloat *x_row = norm + ulong(b) * p.h;

  for (uint g_base = 0u; g_base < groups; g_base += 32u) {
    const uint chunk_gs = min(32u, groups - g_base);
    const uint chunk_vecs = chunk_gs * 16u;
    device const bfloat4 *x_src4 =
        reinterpret_cast<device const bfloat4 *>(x_row + g_base * 64u);
    for (uint i = tid; i < chunk_vecs; i += 64u) {
      tg_x4[i] = x_src4[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint gl = 0u; gl < chunk_gs; gl += 4u) {
      const uint cur_local = gl + g_sub;
      if (cur_local < chunk_gs) {
        const uint cur_g = g_base + cur_local;
        const uint x_idx = cur_local * 16u + q2 * 2u;
        const float4 x0 = float4(tg_x4[x_idx + 0u]);
        const float4 x1 = float4(tg_x4[x_idx + 1u]);
        if (slot < p.top_k) {
          if constexpr (PreTiled) {
            const uint tile_n = row_sg >> 4u;
            const uint rn0 = row_sg & 15u;
            const ulong idx = (ulong(exp_id) * ulong(tiles_f) + ulong(tile_n)) * ulong(r_groups) + ulong(cur_g);
            const ulong ms_base = (ulong(exp_id) * ulong(r_groups) + ulong(cur_g)) * ulong(padded_f);
            if (valid0) {
              ag0 = moe9_mivfp4_dot8_pi64<Codebook>(routed_gc + idx * 512ul + ulong(rn0) * 32ul, routed_gms[ms_base + row_sg], q2, x0, x1, ag0);
              au0 = moe9_mivfp4_dot8_pi64<Codebook>(routed_uc + idx * 512ul + ulong(rn0) * 32ul, routed_ums[ms_base + row_sg], q2, x0, x1, au0);
            }
            if (valid1) {
              ag1 = moe9_mivfp4_dot8_pi64<Codebook>(routed_gc + idx * 512ul + ulong(rn0 + 1u) * 32ul, routed_gms[ms_base + row_sg + 1u], q2, x0, x1, ag1);
              au1 = moe9_mivfp4_dot8_pi64<Codebook>(routed_uc + idx * 512ul + ulong(rn0 + 1u) * 32ul, routed_ums[ms_base + row_sg + 1u], q2, x0, x1, au1);
            }
          } else {
            const ulong r0 = ulong(exp_id) * p.f + row_sg;
            const ulong r1 = r0 + 1ul;
            if (valid0) {
              ag0 = moe9_mivfp4_dot8_linear<Codebook>(routed_gc + r0 * ulong(p.routed_padded_k >> 1u) + cur_g * 32ul, routed_gms[r0 * r_groups + cur_g], q2, x0, x1, ag0);
              au0 = moe9_mivfp4_dot8_linear<Codebook>(routed_uc + r0 * ulong(p.routed_padded_k >> 1u) + cur_g * 32ul, routed_ums[r0 * r_groups + cur_g], q2, x0, x1, au0);
            }
            if (valid1) {
              ag1 = moe9_mivfp4_dot8_linear<Codebook>(routed_gc + r1 * ulong(p.routed_padded_k >> 1u) + cur_g * 32ul, routed_gms[r1 * r_groups + cur_g], q2, x0, x1, ag1);
              au1 = moe9_mivfp4_dot8_linear<Codebook>(routed_uc + r1 * ulong(p.routed_padded_k >> 1u) + cur_g * 32ul, routed_ums[r1 * r_groups + cur_g], q2, x0, x1, au1);
            }
          }
        } else if (p.shared_tiled == 3u) {
          const float lsum8 = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
          const uint tile_n = row_sg >> 4u;
          const uint rn0 = row_sg & 15u;
          const ulong idx = ulong(tile_n) * ulong(s_groups) + ulong(cur_g);
          const ulong sb_base = ulong(cur_g) * ulong(padded_f);
          if (valid0) {
            ag0 = moe9_q8_dot8_pi64(shared_gc + idx * 1024ul + ulong(rn0) * 64ul, shared_gms[sb_base + row_sg], q2, x0, x1, lsum8, ag0);
            au0 = moe9_q8_dot8_pi64(shared_uc + idx * 1024ul + ulong(rn0) * 64ul, shared_ums[sb_base + row_sg], q2, x0, x1, lsum8, au0);
          }
          if (valid1) {
            ag1 = moe9_q8_dot8_pi64(shared_gc + idx * 1024ul + ulong(rn0 + 1u) * 64ul, shared_gms[sb_base + row_sg + 1u], q2, x0, x1, lsum8, ag1);
            au1 = moe9_q8_dot8_pi64(shared_uc + idx * 1024ul + ulong(rn0 + 1u) * 64ul, shared_ums[sb_base + row_sg + 1u], q2, x0, x1, lsum8, au1);
          }
        } else if (p.shared_tiled == 1u || p.shared_tiled == 2u) {
          const uint tile_n = row_sg >> 4u;
          const uint rn0 = row_sg & 15u;
          const ulong idx = ulong(tile_n) * ulong(s_groups) + ulong(cur_g);
          const ulong ms_base = ulong(cur_g) * ulong(padded_f);
          if (p.shared_tiled == 1u) {
            if (valid0) {
              ag0 = moe9_mivfp4_dot8_pi64<Codebook>(shared_gc + idx * 512ul + ulong(rn0) * 32ul, shared_gms[ms_base + row_sg], q2, x0, x1, ag0);
              au0 = moe9_mivfp4_dot8_pi64<Codebook>(shared_uc + idx * 512ul + ulong(rn0) * 32ul, shared_ums[ms_base + row_sg], q2, x0, x1, au0);
            }
            if (valid1) {
              ag1 = moe9_mivfp4_dot8_pi64<Codebook>(shared_gc + idx * 512ul + ulong(rn0 + 1u) * 32ul, shared_gms[ms_base + row_sg + 1u], q2, x0, x1, ag1);
              au1 = moe9_mivfp4_dot8_pi64<Codebook>(shared_uc + idx * 512ul + ulong(rn0 + 1u) * 32ul, shared_ums[ms_base + row_sg + 1u], q2, x0, x1, au1);
            }
          } else {
            constexpr uint kOtherCb = (Codebook == 0u) ? 1u : 0u;
            if (valid0) {
              ag0 = moe9_mivfp4_dot8_pi64<kOtherCb>(shared_gc + idx * 512ul + ulong(rn0) * 32ul, shared_gms[ms_base + row_sg], q2, x0, x1, ag0);
              au0 = moe9_mivfp4_dot8_pi64<kOtherCb>(shared_uc + idx * 512ul + ulong(rn0) * 32ul, shared_ums[ms_base + row_sg], q2, x0, x1, au0);
            }
            if (valid1) {
              ag1 = moe9_mivfp4_dot8_pi64<kOtherCb>(shared_gc + idx * 512ul + ulong(rn0 + 1u) * 32ul, shared_gms[ms_base + row_sg + 1u], q2, x0, x1, ag1);
              au1 = moe9_mivfp4_dot8_pi64<kOtherCb>(shared_uc + idx * 512ul + ulong(rn0 + 1u) * 32ul, shared_ums[ms_base + row_sg + 1u], q2, x0, x1, au1);
            }
          }
        } else {
          if (valid0) {
            ag0 = moe9_mivfp4_dot8_linear<Codebook>(shared_gc + ulong(row_sg) * ulong(p.shared_padded_k >> 1u) + cur_g * 32ul, shared_gms[ulong(row_sg) * s_groups + cur_g], q2, x0, x1, ag0);
            au0 = moe9_mivfp4_dot8_linear<Codebook>(shared_uc + ulong(row_sg) * ulong(p.shared_padded_k >> 1u) + cur_g * 32ul, shared_ums[ulong(row_sg) * s_groups + cur_g], q2, x0, x1, au0);
          }
          if (valid1) {
            ag1 = moe9_mivfp4_dot8_linear<Codebook>(shared_gc + ulong(row_sg + 1u) * ulong(p.shared_padded_k >> 1u) + cur_g * 32ul, shared_gms[ulong(row_sg + 1u) * s_groups + cur_g], q2, x0, x1, ag1);
            au1 = moe9_mivfp4_dot8_linear<Codebook>(shared_uc + ulong(row_sg + 1u) * ulong(p.shared_padded_k >> 1u) + cur_g * 32ul, shared_ums[ulong(row_sg + 1u) * s_groups + cur_g], q2, x0, x1, au1);
          }
        }
      }
    }
    if (g_base + 32u < groups) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const float gsum0 = simd_sum(ag0);
  const float usum0 = simd_sum(au0);
  const float gsum1 = simd_sum(ag1);
  const float usum1 = simd_sum(au1);
  if (lane == 0u) {
    const ulong out_base = ulong(tg.y) * p.f;
    if (valid0) {
      mid_out[out_base + row_sg + 0u] = bfloat(nax_silu_f32(float(bfloat(gsum0))) * float(bfloat(usum0)));
    }
    if (valid1) {
      mid_out[out_base + row_sg + 1u] = bfloat(nax_silu_f32(float(bfloat(gsum1))) * float(bfloat(usum1)));
    }
  }
}

template <uint Codebook, bool PreTiled, bool ADD_SQ>
inline void moe9_mivfp4_down_sk3_r8_bt_impl(
    device const bfloat *mid_in,
    device const uint *route_ids,
    device const bfloat *route_scores,
    device const bfloat *shared_gate_buf,
    device const bfloat *norm_or_residual,
    device const uchar *routed_dc,
    device const uint *routed_dms,
    device const uchar *shared_dc,
    device const uint *shared_dms,
    device bfloat *out_buf,
    device atomic_uint *rms_sq_buf,
    threadgroup float (&sg_gate_part)[3],
    threadgroup float (&tg_red)[3][8],
    threadgroup float (&tg_shared)[8],
    constant Moe9GemmBtParams &p,
    uint lane,
    uint sg,
    uint3 tg) {
  const uint b = tg.y;
  const uint row_base = tg.x * 8u;
  if (b >= p.rows || row_base >= p.h || sg >= 3u) {
    return;
  }
  if (sg == 2u && lane < 8u) {
    tg_shared[lane] = 0.0f;
  }

  float gate_logit = 0.0f;
  if ((p.flags & 1u) != 0u) {
    const uint tid = sg * 32u + lane;
    const uint h4 = p.h >> 2u;
    device const bfloat4 *gw4 = reinterpret_cast<device const bfloat4 *>(shared_gate_buf);
    device const bfloat4 *xn4 = reinterpret_cast<device const bfloat4 *>(norm_or_residual + ulong(b) * p.h);
    float g_dot = 0.0f;
    for (uint i = tid; i < h4; i += 96u) {
      g_dot += dot(float4(gw4[i]), float4(xn4[i]));
    }
    g_dot = simd_sum(g_dot);
    if (lane == 0u) sg_gate_part[sg] = g_dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gate_logit = float(bfloat(sg_gate_part[0] + sg_gate_part[1] + sg_gate_part[2]));
  } else {
    gate_logit = float(shared_gate_buf[b]);
  }

  const uint g_sub = lane >> 3u; // 0..3 (4 groups of 64 = 256 K-elems per iter!)
  const uint q2 = lane & 7u;     // 0..7 (8 elems per lane)
  const uint groups = p.f >> 6u;
  const uint r_groups = p.routed_padded_k >> 6u;
  const uint s_groups = p.shared_padded_k >> 6u;
  const uint padded_h = (p.h + 15u) & ~15u;
  const uint tiles_h = padded_h >> 4u;

  float pr[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const uint slots = p.top_k + 1u;
  const uint slots_per_sg = (slots + 2u) / 3u;
  const uint s0 = sg * slots_per_sg;
  for (uint slot = s0; slot < s0 + slots_per_sg; ++slot) {
    if (slot > p.top_k) continue;
    uint exp_id = 0u;
    float w_score = 1.0f;
    if (slot < p.top_k) {
      const ulong r_idx = ulong(b) * p.top_k + slot;
      exp_id = route_ids[r_idx];
      w_score = float(route_scores[r_idx]);
      if (exp_id >= p.num_experts || w_score == 0.0f) continue;
    }

    float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    device const bfloat *xm = mid_in + ulong(b * slots + slot) * p.f;
    const bool do_fwht = (slot < p.top_k) ? ((p.flags & 4u) != 0u) : ((p.flags & 8u) != 0u);

    for (uint g = 0u; g < groups; g += 4u) {
      const uint cur_g = g + g_sub;
      float4 xf0 = float4(0.0f), xf1 = float4(0.0f);
      if (cur_g < groups) {
        device const bfloat4 *xb = reinterpret_cast<device const bfloat4 *>(xm + cur_g * 64u + q2 * 8u);
        xf0 = float4(xb[0]);
        xf1 = float4(xb[1]);
      }
      if (do_fwht) {
        omlx_m5_fwht64_sub8(xf0, xf1, lane);
      }
      if (cur_g < groups) {
        if (slot < p.top_k) {
          if constexpr (PreTiled) {
            const uint tile_n = row_base >> 4u;
            const uint rn0 = row_base & 15u;
            const ulong idx = (ulong(exp_id) * ulong(tiles_h) + ulong(tile_n)) * ulong(r_groups) + ulong(cur_g);
            const ulong ms_base = (ulong(exp_id) * ulong(r_groups) + ulong(cur_g)) * ulong(padded_h);
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 8u; ++r) {
              if (row_base + r < p.h) {
                a[r] = moe9_mivfp4_dot8_pi64<Codebook>(routed_dc + idx * 512ul + ulong(rn0 + r) * 32ul, routed_dms[ms_base + row_base + r], q2, xf0, xf1, a[r]);
              }
            }
          } else {
            const ulong exp_row0 = ulong(exp_id) * p.h + row_base;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 8u; ++r) {
              if (row_base + r < p.h) {
                const ulong er = exp_row0 + r;
                a[r] = moe9_mivfp4_dot8_linear<Codebook>(routed_dc + er * ulong(p.routed_padded_k >> 1u) + cur_g * 32ul, routed_dms[er * r_groups + cur_g], q2, xf0, xf1, a[r]);
              }
            }
          }
        } else if (p.shared_tiled == 3u) {
          const float lsum8 = (xf0.x + xf0.y) + (xf0.z + xf0.w) + (xf1.x + xf1.y) + (xf1.z + xf1.w);
          const uint tile_n = row_base >> 4u;
          const uint rn0 = row_base & 15u;
          const ulong idx = ulong(tile_n) * ulong(s_groups) + ulong(cur_g);
          const ulong sb_base = ulong(cur_g) * ulong(padded_h);
          #pragma clang loop unroll(full)
          for (uint r = 0u; r < 8u; ++r) {
            if (row_base + r < p.h) {
              a[r] = moe9_q8_dot8_pi64(shared_dc + idx * 1024ul + ulong(rn0 + r) * 64ul, shared_dms[sb_base + row_base + r], q2, xf0, xf1, lsum8, a[r]);
            }
          }
        } else if (p.shared_tiled == 1u || p.shared_tiled == 2u) {
          const uint tile_n = row_base >> 4u;
          const uint rn0 = row_base & 15u;
          const ulong idx = ulong(tile_n) * ulong(s_groups) + ulong(cur_g);
          const ulong ms_base = ulong(cur_g) * ulong(padded_h);
          if (p.shared_tiled == 1u) {
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 8u; ++r) {
              if (row_base + r < p.h) {
                a[r] = moe9_mivfp4_dot8_pi64<Codebook>(shared_dc + idx * 512ul + ulong(rn0 + r) * 32ul, shared_dms[ms_base + row_base + r], q2, xf0, xf1, a[r]);
              }
            }
          } else {
            constexpr uint kOtherCb = (Codebook == 0u) ? 1u : 0u;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 8u; ++r) {
              if (row_base + r < p.h) {
                a[r] = moe9_mivfp4_dot8_pi64<kOtherCb>(shared_dc + idx * 512ul + ulong(rn0 + r) * 32ul, shared_dms[ms_base + row_base + r], q2, xf0, xf1, a[r]);
              }
            }
          }
        } else {
          #pragma clang loop unroll(full)
          for (uint r = 0u; r < 8u; ++r) {
            if (row_base + r < p.h) {
              const ulong sr = row_base + r;
              a[r] = moe9_mivfp4_dot8_linear<Codebook>(shared_dc + sr * ulong(p.shared_padded_k >> 1u) + cur_g * 32ul, shared_dms[sr * s_groups + cur_g], q2, xf0, xf1, a[r]);
            }
          }
        }
      }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
      const float vr = simd_sum(a[r]);
      if (lane == 0u) {
        if (slot < p.top_k) {
          const float ev = ((p.flags & 16u) != 0u) ? float(bfloat(vr)) : vr;
          pr[r] += float(bfloat(ev * w_score));
        } else {
          tg_shared[r] = float(bfloat(vr));
        }
      }
    }
  }

  if (lane == 0u) {
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) tg_red[sg][r] = pr[r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if constexpr (ADD_SQ) {
    if (sg == 0u) {
      float sq_lane = 0.0f;
      if (lane < 8u && row_base + lane < p.h) {
        const uint col = row_base + lane;
        const bfloat routed_bf16 = bfloat(tg_red[0][lane] + tg_red[1][lane] + tg_red[2][lane]);
        const float raw_scale = 1.0f / (1.0f + exp(-gate_logit));
        const float shared_term =
            ((p.flags & 16u) != 0u)
                ? float(bfloat(float(bfloat(raw_scale)) * tg_shared[lane]))
                : (raw_scale * tg_shared[lane]);
        const bfloat delta_bf = bfloat(float(routed_bf16) + shared_term);
        const ulong row_off = ulong(b) * p.h + col;
        const bfloat h_new = bfloat(float(out_buf[row_off]) + float(delta_bf));
        out_buf[row_off] = h_new;
        const float hf = float(h_new);
        sq_lane = hf * hf;
      }
      const float tg_sq = simd_sum(sq_lane);
      if (lane == 0u) {
        omlx_m5_rms_sq_atomic_add(rms_sq_buf, (p.flags >> 8u) * 8u + b, tg_sq);
      }
    }
  } else {
    (void)rms_sq_buf;
    if (sg == 0u && lane < 8u && row_base + lane < p.h) {
      const uint col = row_base + lane;
      const bfloat routed_bf16 = bfloat(tg_red[0][lane] + tg_red[1][lane] + tg_red[2][lane]);
      const float raw_scale = 1.0f / (1.0f + exp(-gate_logit));
      const float shared_term =
          ((p.flags & 16u) != 0u)
              ? float(bfloat(float(bfloat(raw_scale)) * tg_shared[lane]))
              : (raw_scale * tg_shared[lane]);
      const float delta_f = float(routed_bf16) + shared_term;
      const ulong row_off = ulong(b) * p.h + col;
      if ((p.flags & 2u) != 0u) {
        out_buf[row_off] = bfloat(float(norm_or_residual[row_off]) + delta_f);
      } else {
        out_buf[row_off] = bfloat(delta_f);
      }
    }
  }
}

#define OMLX_M5_MOE9_MIVFP4_INSTANTIATE(PREFIX, CB, PRETILED)                   \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void omlx_m5_moe9_##PREFIX##_swiglu_bt(                                \
      device const bfloat *norm [[buffer(0)]],                                  \
      device const uint *route_ids [[buffer(1)]],                               \
      device const uchar *routed_gc [[buffer(2)]],                              \
      device const uint *routed_gms [[buffer(3)]],                              \
      device const uchar *routed_uc [[buffer(4)]],                              \
      device const uint *routed_ums [[buffer(5)]],                              \
      device const uchar *shared_gc [[buffer(6)]],                              \
      device const uint *shared_gms [[buffer(7)]],                              \
      device const uchar *shared_uc [[buffer(8)]],                              \
      device const uint *shared_ums [[buffer(9)]],                              \
      device bfloat *mid_out [[buffer(10)]],                                    \
      constant Moe9GemmBtParams &p [[buffer(11)]],                              \
      uint tid [[thread_index_in_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup bfloat4 tg_x4[512];                                             \
    moe9_mivfp4_swiglu_bt_impl<CB, PRETILED>(                                   \
        norm, route_ids, routed_gc, routed_gms, routed_uc, routed_ums,          \
        shared_gc, shared_gms, shared_uc, shared_ums, mid_out, tg_x4, p,        \
        tid, lane, sg, tg);                                                     \
  }                                                                             \
  [[max_total_threads_per_threadgroup(96)]]                                     \
  kernel void omlx_m5_moe9_##PREFIX##_down_sk3_r8_bt(                           \
      device const bfloat *mid_in [[buffer(0)]],                                \
      device const uint *route_ids [[buffer(1)]],                               \
      device const bfloat *route_scores [[buffer(2)]],                          \
      device const bfloat *shared_gate_buf [[buffer(3)]],                       \
      device const bfloat *norm_or_residual [[buffer(4)]],                      \
      device const uchar *routed_dc [[buffer(5)]],                              \
      device const uint *routed_dms [[buffer(6)]],                              \
      device const uchar *shared_dc [[buffer(7)]],                              \
      device const uint *shared_dms [[buffer(8)]],                              \
      device bfloat *delta_out [[buffer(9)]],                                   \
      constant Moe9GemmBtParams &p [[buffer(10)]],                              \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup float sg_gate_part[3];                                          \
    threadgroup float tg_red[3][8];                                             \
    threadgroup float tg_shared[8];                                             \
    moe9_mivfp4_down_sk3_r8_bt_impl<CB, PRETILED, false>(                       \
        mid_in, route_ids, route_scores, shared_gate_buf, norm_or_residual,     \
        routed_dc, routed_dms, shared_dc, shared_dms, delta_out, nullptr,       \
        sg_gate_part, tg_red, tg_shared, p, lane, sg, tg);                      \
  }                                                                             \
  [[max_total_threads_per_threadgroup(96)]]                                     \
  kernel void omlx_m5_moe9_##PREFIX##_down_sk3_r8_add_sq_bt(                    \
      device const bfloat *mid_in [[buffer(0)]],                                \
      device const uint *route_ids [[buffer(1)]],                               \
      device const bfloat *route_scores [[buffer(2)]],                          \
      device const bfloat *shared_gate_buf [[buffer(3)]],                       \
      device const bfloat *norm_in [[buffer(4)]],                               \
      device const uchar *routed_dc [[buffer(5)]],                              \
      device const uint *routed_dms [[buffer(6)]],                              \
      device const uchar *shared_dc [[buffer(7)]],                              \
      device const uint *shared_dms [[buffer(8)]],                              \
      device bfloat *hidden_inout [[buffer(9)]],                                \
      device atomic_uint *rms_sq_buf [[buffer(10)]],                           \
      constant Moe9GemmBtParams &p [[buffer(11)]],                              \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup float sg_gate_part[3];                                          \
    threadgroup float tg_red[3][8];                                             \
    threadgroup float tg_shared[8];                                             \
    moe9_mivfp4_down_sk3_r8_bt_impl<CB, PRETILED, true>(                        \
        mid_in, route_ids, route_scores, shared_gate_buf, norm_in,              \
        routed_dc, routed_dms, shared_dc, shared_dms, hidden_inout, rms_sq_buf, \
        sg_gate_part, tg_red, tg_shared, p, lane, sg, tg);                      \
  }

OMLX_M5_MOE9_MIVFP4_INSTANTIATE(mivfp4_e2m1, 0u, true)
OMLX_M5_MOE9_MIVFP4_INSTANTIATE(mivfp4_gauss, 1u, true)
OMLX_M5_MOE9_MIVFP4_INSTANTIATE(mivfp4_e2m1_untiled, 0u, false)
OMLX_M5_MOE9_MIVFP4_INSTANTIATE(mivfp4_gauss_untiled, 1u, false)

// ============================================================================
// High-Bandwidth M5 Ultra MIVFP4 MoE9 v2 Kernels (B=1..8, top_k=1..11, E<=512)
// - 256-entry half2 LUT in 1 KiB TG SRAM (0 global constants, 0 scalar nibble ALU)
// - 4 lanes/group (8 groups = 512 K-elems/iter) with coalesced uint2 / uint4 loads
// - swiglu_v2_bt: 4 rows/SG (8 rows/TG), zero tg_x4 copy, 128-bit uint4 ms loads
// - down_v2_bt: flattened (slot, group) 16-quartet work sharing across all slots
//   (eliminates 11-slot/3-SG imbalance & 10-group/4-step lane waste -> 98.2% active),
//   in-register omlx_m5_fwht64_sub4_pi64_noscale, exact qwen4_round (flags & 16u).
// ============================================================================

template <uint Codebook>
inline void moe9_init_miv_lut2(threadgroup half2 *lut2, uint tid, uint tptg) {
  for (uint idx = tid; idx < 256u; idx += tptg) {
    lut2[idx] = half2(
        half(omlx_m5_mivfp4_decode_unit_f32<Codebook>(idx & 0xFu)),
        half(omlx_m5_mivfp4_decode_unit_f32<Codebook>(idx >> 4u)));
  }
}

__attribute__((always_inline)) inline half4 moe9_mivfp4_decode_u4_h4(uint ms_u) {
  return as_type<half4>(ushort4(
      0x6400u | ((ms_u >> 16u) & 0xFu),
      0x6400u | ((ms_u >> 20u) & 0xFu),
      0x6400u | ((ms_u >> 24u) & 0xFu),
      0x6400u | ((ms_u >> 28u) & 0xFu))) - half4(1024.0h);
}

__attribute__((always_inline)) inline float moe9_mivfp4_dot16_f32_lut_pi64(
    device const uchar *c_row,
    uint k_l,
    uint ms_u,
    float4 x0, float4 x1, float4 x2, float4 x3,
    threadgroup const half2 *lut2) {
  const uint2 cw = reinterpret_cast<device const uint2 *>(c_row)[k_l];
  const half4 uh = moe9_mivfp4_decode_u4_h4(ms_u);
  half2 p0 = lut2[cw.x & 0xFFu];
  half2 p1 = lut2[(cw.x >> 8u) & 0xFFu];
  float d = float(uh.x) * fma(x0.w, float(p1.y), fma(x0.z, float(p1.x), fma(x0.y, float(p0.y), x0.x * float(p0.x))));
  p0 = lut2[(cw.x >> 16u) & 0xFFu];
  p1 = lut2[cw.x >> 24u];
  d = fma(float(uh.y), fma(x1.w, float(p1.y), fma(x1.z, float(p1.x), fma(x1.y, float(p0.y), x1.x * float(p0.x)))), d);
  p0 = lut2[cw.y & 0xFFu];
  p1 = lut2[(cw.y >> 8u) & 0xFFu];
  d = fma(float(uh.z), fma(x2.w, float(p1.y), fma(x2.z, float(p1.x), fma(x2.y, float(p0.y), x2.x * float(p0.x)))), d);
  p0 = lut2[(cw.y >> 16u) & 0xFFu];
  p1 = lut2[cw.y >> 24u];
  return fma(float(uh.w), fma(x3.w, float(p1.y), fma(x3.z, float(p1.x), fma(x3.y, float(p0.y), x3.x * float(p0.x)))), d);
}

__attribute__((always_inline)) inline float moe9_mivfp4_dot16_f32_lut_linear(
    device const uchar *c_row,
    uint k_l,
    uint ms_u,
    float4 x0, float4 x1, float4 x2, float4 x3,
    threadgroup const half2 *lut2) {
  const uint2 cw = reinterpret_cast<device const uint2 *>(c_row)[k_l];
  const float us = float(as_type<half>(ushort(0x6400u | ((ms_u >> (16u + k_l * 4u)) & 0xFu))) - 1024.0h);
  half2 p0 = lut2[cw.x & 0xFFu];
  half2 p1 = lut2[(cw.x >> 8u) & 0xFFu];
  float d = fma(x0.w, float(p1.y), fma(x0.z, float(p1.x), fma(x0.y, float(p0.y), x0.x * float(p0.x))));
  p0 = lut2[(cw.x >> 16u) & 0xFFu];
  p1 = lut2[cw.x >> 24u];
  d = fma(x1.w, float(p1.y), fma(x1.z, float(p1.x), fma(x1.y, float(p0.y), fma(x1.x, float(p0.x), d))));
  p0 = lut2[cw.y & 0xFFu];
  p1 = lut2[(cw.y >> 8u) & 0xFFu];
  d = fma(x2.w, float(p1.y), fma(x2.z, float(p1.x), fma(x2.y, float(p0.y), fma(x2.x, float(p0.x), d))));
  p0 = lut2[(cw.y >> 16u) & 0xFFu];
  p1 = lut2[cw.y >> 24u];
  d = fma(x3.w, float(p1.y), fma(x3.z, float(p1.x), fma(x3.y, float(p0.y), fma(x3.x, float(p0.x), d))));
  return us * d;
}

__attribute__((always_inline)) inline float moe9_mivfp4_dot16_bf4_lut_pi64(
    device const uchar *c_row,
    uint k_l,
    uint ms_u,
    bfloat4 b0, bfloat4 b1, bfloat4 b2, bfloat4 b3,
    threadgroup const half2 *lut2) {
  const uint2 cw = reinterpret_cast<device const uint2 *>(c_row)[k_l];
  const half4 uh = moe9_mivfp4_decode_u4_h4(ms_u);
  half2 p0 = lut2[cw.x & 0xFFu];
  half2 p1 = lut2[(cw.x >> 8u) & 0xFFu];
  float d = float(uh.x) * fma(float(b0.w), float(p1.y), fma(float(b0.z), float(p1.x), fma(float(b0.y), float(p0.y), float(b0.x) * float(p0.x))));
  p0 = lut2[(cw.x >> 16u) & 0xFFu];
  p1 = lut2[cw.x >> 24u];
  d = fma(float(uh.y), fma(float(b1.w), float(p1.y), fma(float(b1.z), float(p1.x), fma(float(b1.y), float(p0.y), float(b1.x) * float(p0.x)))), d);
  p0 = lut2[cw.y & 0xFFu];
  p1 = lut2[(cw.y >> 8u) & 0xFFu];
  d = fma(float(uh.z), fma(float(b2.w), float(p1.y), fma(float(b2.z), float(p1.x), fma(float(b2.y), float(p0.y), float(b2.x) * float(p0.x)))), d);
  p0 = lut2[(cw.y >> 16u) & 0xFFu];
  p1 = lut2[cw.y >> 24u];
  return fma(float(uh.w), fma(float(b3.w), float(p1.y), fma(float(b3.z), float(p1.x), fma(float(b3.y), float(p0.y), float(b3.x) * float(p0.x)))), d);
}

__attribute__((always_inline)) inline float moe9_mivfp4_dot16_bf4_lut_linear(
    device const uchar *c_row,
    uint k_l,
    uint ms_u,
    bfloat4 b0, bfloat4 b1, bfloat4 b2, bfloat4 b3,
    threadgroup const half2 *lut2) {
  const uint2 cw = reinterpret_cast<device const uint2 *>(c_row)[k_l];
  const float us = float(as_type<half>(ushort(0x6400u | ((ms_u >> (16u + k_l * 4u)) & 0xFu))) - 1024.0h);
  half2 p0 = lut2[cw.x & 0xFFu];
  half2 p1 = lut2[(cw.x >> 8u) & 0xFFu];
  float d = fma(float(b0.w), float(p1.y), fma(float(b0.z), float(p1.x), fma(float(b0.y), float(p0.y), float(b0.x) * float(p0.x))));
  p0 = lut2[(cw.x >> 16u) & 0xFFu];
  p1 = lut2[cw.x >> 24u];
  d = fma(float(b1.w), float(p1.y), fma(float(b1.z), float(p1.x), fma(float(b1.y), float(p0.y), fma(float(b1.x), float(p0.x), d))));
  p0 = lut2[cw.y & 0xFFu];
  p1 = lut2[(cw.y >> 8u) & 0xFFu];
  d = fma(float(b2.w), float(p1.y), fma(float(b2.z), float(p1.x), fma(float(b2.y), float(p0.y), fma(float(b2.x), float(p0.x), d))));
  p0 = lut2[(cw.y >> 16u) & 0xFFu];
  p1 = lut2[cw.y >> 24u];
  d = fma(float(b3.w), float(p1.y), fma(float(b3.z), float(p1.x), fma(float(b3.y), float(p0.y), fma(float(b3.x), float(p0.x), d))));
  return us * d;
}

template <uint OtherCb>
__attribute__((always_inline)) inline float moe9_mivfp4_dot16_f32_other_pi64(
    device const uchar *c_row,
    uint k_l,
    uint ms_u,
    float4 x0, float4 x1, float4 x2, float4 x3) {
  const uint2 cw = reinterpret_cast<device const uint2 *>(c_row)[k_l];
  const half4 uh = moe9_mivfp4_decode_u4_h4(ms_u);
  float d0 = x0.x * omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.x);
  d0 = fma(x0.y, omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.x >>  4u), d0);
  d0 = fma(x0.z, omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.x >>  8u), d0);
  d0 = fma(x0.w, omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.x >> 12u), d0);
  float d1 = x1.x * omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.x >> 16u);
  d1 = fma(x1.y, omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.x >> 20u), d1);
  d1 = fma(x1.z, omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.x >> 24u), d1);
  d1 = fma(x1.w, omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.x >> 28u), d1);
  float d2 = x2.x * omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.y);
  d2 = fma(x2.y, omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.y >>  4u), d2);
  d2 = fma(x2.z, omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.y >>  8u), d2);
  d2 = fma(x2.w, omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.y >> 12u), d2);
  float d3 = x3.x * omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.y >> 16u);
  d3 = fma(x3.y, omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.y >> 20u), d3);
  d3 = fma(x3.z, omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.y >> 24u), d3);
  d3 = fma(x3.w, omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.y >> 28u), d3);
  return fma(float(uh.x), d0, fma(float(uh.y), d1, fma(float(uh.z), d2, float(uh.w) * d3)));
}

__attribute__((always_inline)) inline float moe9_swiglu_q8_dot16_bf4_pi64(
    device const uchar *c_row,
    uint k_l,
    uint sb_u,
    bfloat4 b0, bfloat4 b1, bfloat4 b2, bfloat4 b3,
    float lsum16,
    float acc) {
  const float sc = as_type<float>((sb_u & 0xFFFFu) << 16u);
  const float bi = as_type<float>(sb_u & 0xFFFF0000u) - 1024.0f * sc;
  device const uint *cw_p = reinterpret_cast<device const uint *>(c_row) + k_l * 4u;
  uint cw = cw_p[0];
  float d = fma(float(b0.x), float(as_type<half>(ushort(0x6400u | (cw & 0xFFu)))), 0.0f);
  d = fma(float(b0.y), float(as_type<half>(ushort(0x6400u | ((cw >> 8u) & 0xFFu)))), d);
  d = fma(float(b0.z), float(as_type<half>(ushort(0x6400u | ((cw >> 16u) & 0xFFu)))), d);
  d = fma(float(b0.w), float(as_type<half>(ushort(0x6400u | (cw >> 24u)))), d);
  cw = cw_p[1];
  d = fma(float(b1.x), float(as_type<half>(ushort(0x6400u | (cw & 0xFFu)))), d);
  d = fma(float(b1.y), float(as_type<half>(ushort(0x6400u | ((cw >> 8u) & 0xFFu)))), d);
  d = fma(float(b1.z), float(as_type<half>(ushort(0x6400u | ((cw >> 16u) & 0xFFu)))), d);
  d = fma(float(b1.w), float(as_type<half>(ushort(0x6400u | (cw >> 24u)))), d);
  cw = cw_p[2];
  d = fma(float(b2.x), float(as_type<half>(ushort(0x6400u | (cw & 0xFFu)))), d);
  d = fma(float(b2.y), float(as_type<half>(ushort(0x6400u | ((cw >> 8u) & 0xFFu)))), d);
  d = fma(float(b2.z), float(as_type<half>(ushort(0x6400u | ((cw >> 16u) & 0xFFu)))), d);
  d = fma(float(b2.w), float(as_type<half>(ushort(0x6400u | (cw >> 24u)))), d);
  cw = cw_p[3];
  d = fma(float(b3.x), float(as_type<half>(ushort(0x6400u | (cw & 0xFFu)))), d);
  d = fma(float(b3.y), float(as_type<half>(ushort(0x6400u | ((cw >> 8u) & 0xFFu)))), d);
  d = fma(float(b3.z), float(as_type<half>(ushort(0x6400u | ((cw >> 16u) & 0xFFu)))), d);
  d = fma(float(b3.w), float(as_type<half>(ushort(0x6400u | (cw >> 24u)))), d);
  return fma(sc, d, fma(bi, lsum16, acc));
}

__attribute__((always_inline)) inline float moe9_q8_dot16_f32_pi64(
    device const uchar *c_row,
    uint k_l,
    uint sb_u,
    float4 x0, float4 x1, float4 x2, float4 x3,
    float lsum16,
    float acc) {
  const float sc = as_type<float>((sb_u & 0xFFFFu) << 16u);
  const float bi = as_type<float>(sb_u & 0xFFFF0000u) - 1024.0f * sc;
  device const uint *cw_p = reinterpret_cast<device const uint *>(c_row) + k_l * 4u;
  uint cw = cw_p[0];
  float d = fma(x0.x, float(as_type<half>(ushort(0x6400u | (cw & 0xFFu)))), 0.0f);
  d = fma(x0.y, float(as_type<half>(ushort(0x6400u | ((cw >> 8u) & 0xFFu)))), d);
  d = fma(x0.z, float(as_type<half>(ushort(0x6400u | ((cw >> 16u) & 0xFFu)))), d);
  d = fma(x0.w, float(as_type<half>(ushort(0x6400u | (cw >> 24u)))), d);
  cw = cw_p[1];
  d = fma(x1.x, float(as_type<half>(ushort(0x6400u | (cw & 0xFFu)))), d);
  d = fma(x1.y, float(as_type<half>(ushort(0x6400u | ((cw >> 8u) & 0xFFu)))), d);
  d = fma(x1.z, float(as_type<half>(ushort(0x6400u | ((cw >> 16u) & 0xFFu)))), d);
  d = fma(x1.w, float(as_type<half>(ushort(0x6400u | (cw >> 24u)))), d);
  cw = cw_p[2];
  d = fma(x2.x, float(as_type<half>(ushort(0x6400u | (cw & 0xFFu)))), d);
  d = fma(x2.y, float(as_type<half>(ushort(0x6400u | ((cw >> 8u) & 0xFFu)))), d);
  d = fma(x2.z, float(as_type<half>(ushort(0x6400u | ((cw >> 16u) & 0xFFu)))), d);
  d = fma(x2.w, float(as_type<half>(ushort(0x6400u | (cw >> 24u)))), d);
  cw = cw_p[3];
  d = fma(x3.x, float(as_type<half>(ushort(0x6400u | (cw & 0xFFu)))), d);
  d = fma(x3.y, float(as_type<half>(ushort(0x6400u | ((cw >> 8u) & 0xFFu)))), d);
  d = fma(x3.z, float(as_type<half>(ushort(0x6400u | ((cw >> 16u) & 0xFFu)))), d);
  d = fma(x3.w, float(as_type<half>(ushort(0x6400u | (cw >> 24u)))), d);
  return fma(sc, d, fma(bi, lsum16, acc));
}

__attribute__((always_inline)) inline float moe9_mivfp4_dot16_lo_pi64(
    device const uchar *c_row,
    uint k_l,
    uint ms_u,
    float4 x0, float4 x1,
    threadgroup const half2 *lut2) {
  const uint cw_lo = reinterpret_cast<device const uint2 *>(c_row)[k_l].x;
  const float ux = float(as_type<half>(ushort(0x6400u | ((ms_u >> 16u) & 0xFu))) - 1024.0h);
  const float uy = float(as_type<half>(ushort(0x6400u | ((ms_u >> 20u) & 0xFu))) - 1024.0h);
  half2 p0 = lut2[cw_lo & 0xFFu];
  half2 p1 = lut2[(cw_lo >> 8u) & 0xFFu];
  float d = ux * fma(x0.w, float(p1.y), fma(x0.z, float(p1.x), fma(x0.y, float(p0.y), x0.x * float(p0.x))));
  p0 = lut2[(cw_lo >> 16u) & 0xFFu];
  p1 = lut2[cw_lo >> 24u];
  return fma(uy, fma(x1.w, float(p1.y), fma(x1.z, float(p1.x), fma(x1.y, float(p0.y), x1.x * float(p0.x)))), d);
}

__attribute__((always_inline)) inline float moe9_mivfp4_dot16_hi_pi64(
    device const uchar *c_row,
    uint k_l,
    uint ms_u,
    float4 x2, float4 x3,
    float d,
    threadgroup const half2 *lut2) {
  const uint cw_hi = reinterpret_cast<device const uint2 *>(c_row)[k_l].y;
  const float uz = float(as_type<half>(ushort(0x6400u | ((ms_u >> 24u) & 0xFu))) - 1024.0h);
  const float uw = float(as_type<half>(ushort(0x6400u | (ms_u >> 28u))) - 1024.0h);
  half2 p0 = lut2[cw_hi & 0xFFu];
  half2 p1 = lut2[(cw_hi >> 8u) & 0xFFu];
  d = fma(uz, fma(x2.w, float(p1.y), fma(x2.z, float(p1.x), fma(x2.y, float(p0.y), x2.x * float(p0.x)))), d);
  p0 = lut2[(cw_hi >> 16u) & 0xFFu];
  p1 = lut2[cw_hi >> 24u];
  return fma(uw, fma(x3.w, float(p1.y), fma(x3.z, float(p1.x), fma(x3.y, float(p0.y), x3.x * float(p0.x)))), d);
}

// [MODEL:Qwen4-35B-A3B] Specialize ColocMiv1 (colocated routed MIVFP4 + pre-tiled MIVFP4 shared expert,
// zero Q8/untiled/other-codebook branches) and pointer-advance K-group loops so Apple10 AGX compiles
// <= 62 GPR (down from 67 GPR cliff, 0 B spill) while keeping full unrolling and 128-bit uint4 scale loads.
template <uint Codebook, bool PreTiled, uint ROWS_SG = 4u, bool Colocated = false, bool ColocMiv1 = false>
inline void moe9_mivfp4_swiglu_v2_bt_impl(
    device const bfloat *norm,
    device const uint *route_ids,
    device const uchar *routed_gc,
    device const uint *routed_gms,
    device const uchar *routed_uc,
    device const uint *routed_ums,
    device const uchar *shared_gc,
    device const uint *shared_gms,
    device const uchar *shared_uc,
    device const uint *shared_ums,
    device bfloat *mid_out,
    threadgroup half2 (&lut2)[256],
    constant Moe9GemmBtParams &p,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  static_assert(ROWS_SG == 2u || ROWS_SG == 4u, "ROWS_SG must be 2 or 4");
  constexpr uint ROWS_TG = ROWS_SG * 2u;
  const uint slots = p.top_k + 1u;
  const uint b = tg.y / slots;
  const uint slot = tg.y - b * slots;
  const uint tg_row0 = tg.x * ROWS_TG;
  if (b >= p.rows || slot > p.top_k || tg_row0 >= p.f) {
    return;
  }
  uint exp_id = 0u;
  if (slot < p.top_k) {
    exp_id = route_ids[ulong(b) * p.top_k + slot];
    if (exp_id >= p.num_experts) {
      if (tid < ROWS_TG && tg_row0 + tid < p.f) {
        mid_out[ulong(tg.y) * p.f + tg_row0 + tid] = bfloat(0.0f);
      }
      return;
    }
  }

  const bool is_shared_q8 = !ColocMiv1 && (slot == p.top_k && p.shared_tiled == 3u);
  if constexpr (ColocMiv1) {
    moe9_init_miv_lut2<Codebook>(lut2, tid, 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    if (!is_shared_q8) {
      if (slot == p.top_k && p.shared_tiled == 2u) {
        constexpr uint kOtherCb = (Codebook == 0u) ? 1u : 0u;
        moe9_init_miv_lut2<kOtherCb>(lut2, tid, 64u);
      } else {
        moe9_init_miv_lut2<Codebook>(lut2, tid, 64u);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const uint row_sg = tg_row0 + sg * ROWS_SG;
  if (row_sg >= p.f) {
    return;
  }
  const uint g_sub = lane >> 2u; // 0..7 (8 groups = 512 K-elems/iter)
  const uint k_l = lane & 3u;    // 0..3 (16 elems/lane)
  const uint groups = p.h >> 6u;
  const uint padded_f = (p.f + 15u) & ~15u;
  const uint tiles_f = padded_f >> 4u;
  const uint tile_n = row_sg >> 4u;
  const uint rn0 = row_sg & 15u;

  float ag[ROWS_SG];
  float au[ROWS_SG];
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < ROWS_SG; ++r) {
    ag[r] = 0.0f;
    au[r] = 0.0f;
  }
  device const bfloat *x_row = norm + ulong(b) * p.h;

  if constexpr (ColocMiv1) {
    (void)routed_uc;
    (void)routed_ums;
    device const bfloat4 *x_base =
        reinterpret_cast<device const bfloat4 *>(x_row) + k_l;
    if (slot < p.top_k) {
      const uint r_groups = p.routed_padded_k >> 6u;
      const ulong tile_base = (ulong(exp_id) * ulong(tiles_f) + ulong(tile_n)) * ulong(r_groups);
      const ulong exp_ms_base = ulong(exp_id) * ulong(r_groups);
      const ulong n_r4 = ulong(padded_f >> 2u);
      const ulong r4_sg = ulong(row_sg >> 2u);
      device const uchar *gc_base = routed_gc + tile_base * 1024ul + ulong(rn0) * 32ul;
      device const uint *ms_base = routed_gms + (exp_ms_base * n_r4 + r4_sg) * 8ul;
      const uint ms_g_stride = padded_f << 1u;
      for (uint cur_g = g_sub; cur_g < groups; cur_g += 8u) {
        device const bfloat4 *xb4 = x_base + ulong(cur_g) * 16ul;
        const bfloat4 b0 = xb4[0u];
        const bfloat4 b1 = xb4[4u];
        const bfloat4 b2 = xb4[8u];
        const bfloat4 b3 = xb4[12u];
        device const uchar *gc_t = gc_base + ulong(cur_g) * 1024ul;
        device const uint *ms_t = ms_base + ulong(cur_g) * ulong(ms_g_stride);
        {
          const uint4 gp4 = *reinterpret_cast<device const uint4 *>(ms_t);
          #pragma clang loop unroll_count(2)
          for (uint r = 0u; r < 4u; ++r) {
            const uint gp = gp4[r];
            ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                        moe9_mivfp4_dot16_bf4_lut_pi64(gc_t + ulong(r) * 32ul, k_l, gp, b0, b1, b2, b3, lut2), ag[r]);
          }
        }
        {
          const uint4 up4 = *reinterpret_cast<device const uint4 *>(ms_t + 4ul);
          #pragma clang loop unroll_count(2)
          for (uint r = 0u; r < 4u; ++r) {
            const uint up = up4[r];
            au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                        moe9_mivfp4_dot16_bf4_lut_pi64(gc_t + 512ul + ulong(r) * 32ul, k_l, up, b0, b1, b2, b3, lut2), au[r]);
          }
        }
      }
    } else {
      const uint s_groups = p.shared_padded_k >> 6u;
      const ulong tile_base = ulong(tile_n) * ulong(s_groups);
      device const uchar *gc_base = shared_gc + tile_base * 512ul + ulong(rn0) * 32ul;
      device const uchar *uc_base = shared_uc + tile_base * 512ul + ulong(rn0) * 32ul;
      device const uint *gms_base = shared_gms + ulong(row_sg);
      device const uint *ums_base = shared_ums + ulong(row_sg);
      for (uint cur_g = g_sub; cur_g < groups; cur_g += 8u) {
        device const bfloat4 *xb4 = x_base + ulong(cur_g) * 16ul;
        const bfloat4 b0 = xb4[0u];
        const bfloat4 b1 = xb4[4u];
        const bfloat4 b2 = xb4[8u];
        const bfloat4 b3 = xb4[12u];
        const ulong c_off = ulong(cur_g) * 512ul;
        const ulong ms_off = ulong(cur_g) * ulong(padded_f);
        {
          const uint4 gp4 = *reinterpret_cast<device const uint4 *>(gms_base + ms_off);
          #pragma clang loop unroll_count(2)
          for (uint r = 0u; r < 4u; ++r) {
            const uint gp = gp4[r];
            ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                        moe9_mivfp4_dot16_bf4_lut_pi64(gc_base + c_off + ulong(r) * 32ul, k_l, gp, b0, b1, b2, b3, lut2), ag[r]);
          }
        }
        {
          const uint4 up4 = *reinterpret_cast<device const uint4 *>(ums_base + ms_off);
          #pragma clang loop unroll_count(2)
          for (uint r = 0u; r < 4u; ++r) {
            const uint up = up4[r];
            au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                        moe9_mivfp4_dot16_bf4_lut_pi64(uc_base + c_off + ulong(r) * 32ul, k_l, up, b0, b1, b2, b3, lut2), au[r]);
          }
        }
      }
    }
  } else if (slot < p.top_k) {
    const uint r_groups = p.routed_padded_k >> 6u;
    if constexpr (Colocated) {
      (void)routed_uc;
      (void)routed_ums;
      const ulong tile_base = (ulong(exp_id) * ulong(tiles_f) + ulong(tile_n)) * ulong(r_groups);
      const ulong exp_ms_base = ulong(exp_id) * ulong(r_groups);
      const ulong n_r4 = ulong(padded_f >> 2u);
      const ulong r4_sg = ulong(row_sg >> 2u);
      for (uint cur_g = g_sub; cur_g < groups; cur_g += 8u) {
        device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
        const bfloat4 b0 = xb4[0u + k_l];
        const bfloat4 b1 = xb4[4u + k_l];
        const bfloat4 b2 = xb4[8u + k_l];
        const bfloat4 b3 = xb4[12u + k_l];
        device const uchar *gc_t = routed_gc + (tile_base + ulong(cur_g)) * 1024ul + ulong(rn0) * 32ul;
        const ulong ms_base = ((exp_ms_base + ulong(cur_g)) * n_r4 + r4_sg) * 8ul;
        if constexpr (ROWS_SG == 4u) {
          {
            const uint4 gp4 = reinterpret_cast<device const uint4 *>(routed_gms + ms_base)[0];
            #pragma clang loop unroll_count(2)
            for (uint r = 0u; r < 4u; ++r) {
              const uint gp = gp4[r];
              ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                          moe9_mivfp4_dot16_bf4_lut_pi64(gc_t + ulong(r) * 32ul, k_l, gp, b0, b1, b2, b3, lut2), ag[r]);
            }
          }
          {
            const uint4 up4 = reinterpret_cast<device const uint4 *>(routed_gms + ms_base)[1];
            #pragma clang loop unroll_count(2)
            for (uint r = 0u; r < 4u; ++r) {
              const uint up = up4[r];
              au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                          moe9_mivfp4_dot16_bf4_lut_pi64(gc_t + 512ul + ulong(r) * 32ul, k_l, up, b0, b1, b2, b3, lut2), au[r]);
            }
          }
        } else {
          const ulong r_off = ulong(row_sg & 3u);
          {
            const uint2 gp2 = *reinterpret_cast<device const uint2 *>(routed_gms + ms_base + r_off);
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
              const uint gp = gp2[r];
              ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                          moe9_mivfp4_dot16_bf4_lut_pi64(gc_t + ulong(r) * 32ul, k_l, gp, b0, b1, b2, b3, lut2), ag[r]);
            }
          }
          {
            const uint2 up2 = *reinterpret_cast<device const uint2 *>(routed_gms + ms_base + 4ul + r_off);
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
              const uint up = up2[r];
              au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                          moe9_mivfp4_dot16_bf4_lut_pi64(gc_t + 512ul + ulong(r) * 32ul, k_l, up, b0, b1, b2, b3, lut2), au[r]);
            }
          }
        }
      }
    } else if constexpr (PreTiled) {
      const ulong tile_base = (ulong(exp_id) * ulong(tiles_f) + ulong(tile_n)) * ulong(r_groups);
      const ulong exp_ms_base = ulong(exp_id) * ulong(r_groups);
      for (uint cur_g = g_sub; cur_g < groups; cur_g += 8u) {
        device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
        const bfloat4 b0 = xb4[0u + k_l];
        const bfloat4 b1 = xb4[4u + k_l];
        const bfloat4 b2 = xb4[8u + k_l];
        const bfloat4 b3 = xb4[12u + k_l];
        const ulong c_off = (tile_base + ulong(cur_g)) * 512ul + ulong(rn0) * 32ul;
        const ulong ms_off = (exp_ms_base + ulong(cur_g)) * ulong(padded_f) + ulong(row_sg);
        if constexpr (ROWS_SG == 4u) {
          {
            const uint4 gp4 = *reinterpret_cast<device const uint4 *>(routed_gms + ms_off);
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
              const uint gp = gp4[r];
              ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                          moe9_mivfp4_dot16_bf4_lut_pi64(routed_gc + c_off + ulong(r) * 32ul, k_l, gp, b0, b1, b2, b3, lut2), ag[r]);
            }
          }
          {
            const uint4 up4 = *reinterpret_cast<device const uint4 *>(routed_ums + ms_off);
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
              const uint up = up4[r];
              au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                          moe9_mivfp4_dot16_bf4_lut_pi64(routed_uc + c_off + ulong(r) * 32ul, k_l, up, b0, b1, b2, b3, lut2), au[r]);
            }
          }
        } else {
          const uint2 gp2 = *reinterpret_cast<device const uint2 *>(routed_gms + ms_off);
          #pragma clang loop unroll(full)
          for (uint r = 0u; r < 2u; ++r) {
            const uint gp = gp2[r];
            ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                        moe9_mivfp4_dot16_bf4_lut_pi64(routed_gc + c_off + ulong(r) * 32ul, k_l, gp, b0, b1, b2, b3, lut2), ag[r]);
          }
          const uint2 up2 = *reinterpret_cast<device const uint2 *>(routed_ums + ms_off);
          #pragma clang loop unroll(full)
          for (uint r = 0u; r < 2u; ++r) {
            const uint up = up2[r];
            au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                        moe9_mivfp4_dot16_bf4_lut_pi64(routed_uc + c_off + ulong(r) * 32ul, k_l, up, b0, b1, b2, b3, lut2), au[r]);
          }
        }
      }
    } else {
      const ulong r_row0 = ulong(exp_id) * p.f + row_sg;
      const ulong r_stride = ulong(p.routed_padded_k >> 1u);
      for (uint cur_g = g_sub; cur_g < groups; cur_g += 8u) {
        device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
        const bfloat4 b0 = xb4[k_l * 4u + 0u];
        const bfloat4 b1 = xb4[k_l * 4u + 1u];
        const bfloat4 b2 = xb4[k_l * 4u + 2u];
        const bfloat4 b3 = xb4[k_l * 4u + 3u];
        #pragma clang loop unroll(disable)
        for (uint r = 0u; r < ROWS_SG; ++r) {
          const ulong rr = r_row0 + r;
          const uint gp = routed_gms[rr * r_groups + cur_g];
          ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                      moe9_mivfp4_dot16_bf4_lut_linear(routed_gc + rr * r_stride + cur_g * 32ul, k_l, gp, b0, b1, b2, b3, lut2), ag[r]);
          const uint up = routed_ums[rr * r_groups + cur_g];
          au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                      moe9_mivfp4_dot16_bf4_lut_linear(routed_uc + rr * r_stride + cur_g * 32ul, k_l, up, b0, b1, b2, b3, lut2), au[r]);
        }
      }
    }
  } else if (is_shared_q8) {
    const uint s_groups = p.shared_padded_k >> 6u;
    const ulong tile_base = ulong(tile_n) * ulong(s_groups);
    for (uint cur_g = g_sub; cur_g < groups; cur_g += 8u) {
      device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
      const bfloat4 b0 = xb4[0u + k_l];
      const bfloat4 b1 = xb4[4u + k_l];
      const bfloat4 b2 = xb4[8u + k_l];
      const bfloat4 b3 = xb4[12u + k_l];
      float lsum16;
      {
        const float4 xs = (float4(b0) + float4(b1)) + (float4(b2) + float4(b3));
        lsum16 = (xs.x + xs.y) + (xs.z + xs.w);
      }
      const ulong c_off = (tile_base + ulong(cur_g)) * 1024ul + ulong(rn0) * 64ul;
      const ulong sb_off = ulong(cur_g) * ulong(padded_f) + ulong(row_sg);
      #pragma clang loop unroll(disable)
      for (uint r = 0u; r < ROWS_SG; ++r) {
        ag[r] = moe9_swiglu_q8_dot16_bf4_pi64(shared_gc + c_off + ulong(r) * 64ul, k_l, shared_gms[sb_off + r], b0, b1, b2, b3, lsum16, ag[r]);
        au[r] = moe9_swiglu_q8_dot16_bf4_pi64(shared_uc + c_off + ulong(r) * 64ul, k_l, shared_ums[sb_off + r], b0, b1, b2, b3, lsum16, au[r]);
      }
    }
  } else if (p.shared_tiled == 1u || p.shared_tiled == 2u) {
    const uint s_groups = p.shared_padded_k >> 6u;
    const ulong tile_base = ulong(tile_n) * ulong(s_groups);
    for (uint cur_g = g_sub; cur_g < groups; cur_g += 8u) {
      device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
      const bfloat4 b0 = xb4[0u + k_l];
      const bfloat4 b1 = xb4[4u + k_l];
      const bfloat4 b2 = xb4[8u + k_l];
      const bfloat4 b3 = xb4[12u + k_l];
      const ulong c_off = (tile_base + ulong(cur_g)) * 512ul + ulong(rn0) * 32ul;
      const ulong ms_off = ulong(cur_g) * ulong(padded_f) + ulong(row_sg);
      #pragma clang loop unroll(disable)
      for (uint r = 0u; r < ROWS_SG; ++r) {
        const uint gp = shared_gms[ms_off + r];
        ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                    moe9_mivfp4_dot16_bf4_lut_pi64(shared_gc + c_off + ulong(r) * 32ul, k_l, gp, b0, b1, b2, b3, lut2), ag[r]);
        const uint up = shared_ums[ms_off + r];
        au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                    moe9_mivfp4_dot16_bf4_lut_pi64(shared_uc + c_off + ulong(r) * 32ul, k_l, up, b0, b1, b2, b3, lut2), au[r]);
      }
    }
  } else {
    const uint s_groups = p.shared_padded_k >> 6u;
    const ulong s_stride = ulong(p.shared_padded_k >> 1u);
    for (uint cur_g = g_sub; cur_g < groups; cur_g += 8u) {
      device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
      const bfloat4 b0 = xb4[k_l * 4u + 0u];
      const bfloat4 b1 = xb4[k_l * 4u + 1u];
      const bfloat4 b2 = xb4[k_l * 4u + 2u];
      const bfloat4 b3 = xb4[k_l * 4u + 3u];
      #pragma clang loop unroll(disable)
      for (uint r = 0u; r < ROWS_SG; ++r) {
        const ulong rr = ulong(row_sg + r);
        const uint gp = shared_gms[rr * s_groups + cur_g];
        ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                    moe9_mivfp4_dot16_bf4_lut_linear(shared_gc + rr * s_stride + cur_g * 32ul, k_l, gp, b0, b1, b2, b3, lut2), ag[r]);
        const uint up = shared_ums[rr * s_groups + cur_g];
        au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                    moe9_mivfp4_dot16_bf4_lut_linear(shared_uc + rr * s_stride + cur_g * 32ul, k_l, up, b0, b1, b2, b3, lut2), au[r]);
      }
    }
  }

  if constexpr (ROWS_SG == 4u) {
    bfloat4 out4;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
      const float gsum = simd_sum(ag[r]);
      const float usum = simd_sum(au[r]);
      out4[r] = bfloat(nax_silu_f32(float(bfloat(gsum))) * float(bfloat(usum)));
    }
    if (lane == 0u) {
      *reinterpret_cast<device bfloat4 *>(mid_out + ulong(tg.y) * p.f + row_sg) = out4;
    }
  } else {
    bfloat2 out2;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 2u; ++r) {
      const float gsum = simd_sum(ag[r]);
      const float usum = simd_sum(au[r]);
      out2[r] = bfloat(nax_silu_f32(float(bfloat(gsum))) * float(bfloat(usum)));
    }
    if (lane == 0u) {
      *reinterpret_cast<device bfloat2 *>(mid_out + ulong(tg.y) * p.f + row_sg) = out2;
    }
  }
}

__attribute__((always_inline)) inline void moe9_fwht64_sub4_linear_regs(
    thread float4 &v0, thread float4 &v1, thread float4 &v2, thread float4 &v3,
    uint lane) {
  v0 = float4(v0.x + v0.y, v0.x - v0.y, v0.z + v0.w, v0.z - v0.w);
  v0 = float4(v0.xy + v0.zw, v0.xy - v0.zw);
  v1 = float4(v1.x + v1.y, v1.x - v1.y, v1.z + v1.w, v1.z - v1.w);
  v1 = float4(v1.xy + v1.zw, v1.xy - v1.zw);
  v2 = float4(v2.x + v2.y, v2.x - v2.y, v2.z + v2.w, v2.z - v2.w);
  v2 = float4(v2.xy + v2.zw, v2.xy - v2.zw);
  v3 = float4(v3.x + v3.y, v3.x - v3.y, v3.z + v3.w, v3.z - v3.w);
  v3 = float4(v3.xy + v3.zw, v3.xy - v3.zw);
  const float4 a0 = v0 + v1;
  const float4 a1 = v0 - v1;
  const float4 a2 = v2 + v3;
  const float4 a3 = v2 - v3;
  v0 = a0 + a2;
  v1 = a1 + a3;
  v2 = a0 - a2;
  v3 = a1 - a3;
  const float s1 = ((lane & 1u) == 0u) ? 1.0f : -1.0f;
  const float s2 = ((lane & 2u) == 0u) ? 1.0f : -1.0f;
  v0 = fma(s1, v0, simd_shuffle_xor(v0, ushort(1u)));
  v1 = fma(s1, v1, simd_shuffle_xor(v1, ushort(1u)));
  v2 = fma(s1, v2, simd_shuffle_xor(v2, ushort(1u)));
  v3 = fma(s1, v3, simd_shuffle_xor(v3, ushort(1u)));
  v0 = fma(s2, v0, simd_shuffle_xor(v0, ushort(2u))) * 0.125f;
  v1 = fma(s2, v1, simd_shuffle_xor(v1, ushort(2u))) * 0.125f;
  v2 = fma(s2, v2, simd_shuffle_xor(v2, ushort(2u))) * 0.125f;
  v3 = fma(s2, v3, simd_shuffle_xor(v3, ushort(2u))) * 0.125f;
}

template <uint Codebook, bool PreTiled, uint ROWS_TG, bool ADD_SQ>
inline void moe9_mivfp4_down_v2_bt_impl(
    device const bfloat *mid_in,
    device const uint *route_ids,
    device const bfloat *route_scores,
    device const bfloat *shared_gate_buf,
    device const bfloat *norm_or_residual,
    device const uchar *routed_dc,
    device const uint *routed_dms,
    device const uchar *shared_dc,
    device const uint *shared_dms,
    device bfloat *out_buf,
    device atomic_uint *rms_sq_buf,
    threadgroup half2 (&lut2)[256],
    threadgroup float (&tg_part)[16][12u * ROWS_TG + 1u],
    threadgroup uint (&tg_exp)[12],
    threadgroup float (&tg_score)[12],
    threadgroup float (&sg_gate_part)[2],
    constant Moe9GemmBtParams &p,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  // ROWS_TG = 2 unlocks full Wave-80 T=1 decode occupancy across both Qwen4 models:
  // - Qwen4-35B-A3B     (h=2048, f=512, shared_f=512, hc_count=4, hc_lowrank=256, 256x8 MoE): 1,024 TGs x 2 SGs = 25.6 SGs/core
  // - Qwen3.8-Flash-Next (h=2560, f=640, shared_f=640, hc_count=4, hc_lowrank=320, 512x10 MoE): 1,280 TGs x 2 SGs = 32.0 SGs/core
  static_assert(ROWS_TG == 2u || ROWS_TG == 4u || ROWS_TG == 8u,
                "ROWS_TG must be 2, 4, or 8");
  const uint b = tg.y;
  const uint row_base = tg.x * ROWS_TG;
  if (b >= p.rows || row_base >= p.h) {
    return;
  }

  moe9_init_miv_lut2<Codebook>(lut2, tid, 64u);
  if (tid < p.top_k) {
    const ulong r_idx = ulong(b) * p.top_k + tid;
    tg_exp[tid] = route_ids[r_idx];
    tg_score[tid] = float(route_scores[r_idx]);
  } else if (tid == p.top_k) {
    tg_exp[tid] = 0u;
    tg_score[tid] = 1.0f;
  }
  if ((p.flags & 1u) != 0u) {
    const uint h4 = p.h >> 2u;
    device const bfloat4 *gw4 = reinterpret_cast<device const bfloat4 *>(shared_gate_buf);
    device const bfloat4 *xn4 = reinterpret_cast<device const bfloat4 *>(norm_or_residual + ulong(b) * p.h);
    float g_dot = 0.0f;
    for (uint i = tid; i < h4; i += 64u) {
      g_dot += dot(float4(gw4[i]), float4(xn4[i]));
    }
    g_dot = simd_sum(g_dot);
    if (lane == 0u) sg_gate_part[sg] = g_dot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    sg_gate_part[0] = ((p.flags & 1u) != 0u)
        ? float(bfloat(sg_gate_part[0] + sg_gate_part[1]))
        : float(shared_gate_buf[b]);
  }

  const uint slots = p.top_k + 1u;
  const uint groups = p.f >> 6u;
  const uint total_tasks = slots * groups;
  const uint task_end = (total_tasks + 15u) & ~15u;
  const uint q_id = tid >> 2u; // 0..15 (16 quartets per TG)
  const uint k_l = tid & 3u;   // 0..3  (4 lanes per group)

  uint slot = q_id / groups;
  uint cur_g = q_id - slot * groups;

  for (uint task = q_id; task < task_end; task += 16u) {
    const bool active = (task < total_tasks);
    const bool is_routed = active && (slot < p.top_k);
    const bool is_shared = active && (slot == p.top_k);
    const uint exp_id = is_routed ? tg_exp[slot] : 0u;
    const float w_score = is_routed ? tg_score[slot] : 1.0f;
    const bool work = is_shared || (is_routed && exp_id < p.num_experts && w_score != 0.0f);
    const bool use_pi64 = PreTiled ? (is_routed || p.shared_tiled != 0u)
                                   : (!is_routed && p.shared_tiled != 0u);
    const bool routed_fwht = (p.flags & 4u) != 0u;
    const bool shared_fwht = (p.flags & 8u) != 0u;
    const bool do_fwht = is_routed ? routed_fwht : shared_fwht;

    float4 x0 = float4(0.0f), x1 = float4(0.0f), x2 = float4(0.0f), x3 = float4(0.0f);
    if (work) {
      device const bfloat *xm = mid_in + ulong(b * slots + slot) * p.f + ulong(cur_g) * 64ul;
      device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(xm);
      if (use_pi64) {
        x0 = float4(xb4[0u + k_l]);
        x1 = float4(xb4[4u + k_l]);
        x2 = float4(xb4[8u + k_l]);
        x3 = float4(xb4[12u + k_l]);
      } else {
        x0 = float4(xb4[k_l * 4u + 0u]);
        x1 = float4(xb4[k_l * 4u + 1u]);
        x2 = float4(xb4[k_l * 4u + 2u]);
        x3 = float4(xb4[k_l * 4u + 3u]);
      }
    }

    if ((p.flags & 12u) != 0u) {
      if constexpr (PreTiled) {
        if (p.shared_tiled != 0u) {
          if (do_fwht) {
            omlx_m5_fwht64_sub4_pi64_noscale(x0, x1, x2, x3, lane);
            x0 *= 0.125f; x1 *= 0.125f; x2 *= 0.125f; x3 *= 0.125f;
          }
        } else {
          if (do_fwht) {
            if (use_pi64) {
              omlx_m5_fwht64_sub4_pi64_noscale(x0, x1, x2, x3, lane);
              x0 *= 0.125f; x1 *= 0.125f; x2 *= 0.125f; x3 *= 0.125f;
            } else {
              moe9_fwht64_sub4_linear_regs(x0, x1, x2, x3, lane);
            }
          }
        }
      } else {
        if (p.shared_tiled == 0u) {
          if (do_fwht) {
            moe9_fwht64_sub4_linear_regs(x0, x1, x2, x3, lane);
          }
        } else {
          if (do_fwht) {
            if (use_pi64) {
              omlx_m5_fwht64_sub4_pi64_noscale(x0, x1, x2, x3, lane);
              x0 *= 0.125f; x1 *= 0.125f; x2 *= 0.125f; x3 *= 0.125f;
            } else {
              moe9_fwht64_sub4_linear_regs(x0, x1, x2, x3, lane);
            }
          }
        }
      }
    }

    float a[ROWS_TG];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < ROWS_TG; ++r) a[r] = 0.0f;

    if (work) {
      const uint r_groups = p.routed_padded_k >> 6u;
      const uint s_groups = p.shared_padded_k >> 6u;
      const uint padded_h = (p.h + 15u) & ~15u;
      const uint tiles_h = padded_h >> 4u;
      const uint tile_n = row_base >> 4u;
      const uint rn0 = row_base & 15u;
      if (is_routed) {
        if constexpr (PreTiled) {
          const ulong idx = (ulong(exp_id) * ulong(tiles_h) + ulong(tile_n)) * ulong(r_groups) + ulong(cur_g);
          const ulong ms_off = (ulong(exp_id) * ulong(r_groups) + ulong(cur_g)) * ulong(padded_h) + ulong(row_base);
          device const uchar *dc_t = routed_dc + idx * 512ul;
          if constexpr (ROWS_TG == 2u) {
            const uint2 ms0 = *reinterpret_cast<device const uint2 *>(routed_dms + ms_off);
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
              const uint ms = ms0[r];
              a[r] = as_type<float>((ms & 0xFFFFu) << 16u) *
                     moe9_mivfp4_dot16_f32_lut_pi64(dc_t + ulong(rn0 + r) * 32ul, k_l, ms, x0, x1, x2, x3, lut2);
            }
          } else {
            const uint4 ms0 = *reinterpret_cast<device const uint4 *>(routed_dms + ms_off);
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
              const uint ms = ms0[r];
              a[r] = as_type<float>((ms & 0xFFFFu) << 16u) *
                     moe9_mivfp4_dot16_f32_lut_pi64(dc_t + ulong(rn0 + r) * 32ul, k_l, ms, x0, x1, x2, x3, lut2);
            }
            if constexpr (ROWS_TG == 8u) {
              const uint4 ms1 = *reinterpret_cast<device const uint4 *>(routed_dms + ms_off + 4ul);
              #pragma clang loop unroll(full)
              for (uint r = 0u; r < 4u; ++r) {
                const uint ms = ms1[r];
                a[4u + r] = as_type<float>((ms & 0xFFFFu) << 16u) *
                            moe9_mivfp4_dot16_f32_lut_pi64(dc_t + ulong(rn0 + 4u + r) * 32ul, k_l, ms, x0, x1, x2, x3, lut2);
              }
            }
          }
        } else {
          const ulong exp_row0 = ulong(exp_id) * p.h + row_base;
          const ulong r_stride = ulong(p.routed_padded_k >> 1u);
          #pragma clang loop unroll(full)
          for (uint r = 0u; r < ROWS_TG; ++r) {
            const ulong er = exp_row0 + r;
            const uint ms = routed_dms[er * r_groups + cur_g];
            a[r] = as_type<float>((ms & 0xFFFFu) << 16u) *
                   moe9_mivfp4_dot16_f32_lut_linear(routed_dc + er * r_stride + cur_g * 32ul, k_l, ms, x0, x1, x2, x3, lut2);
          }
        }
      } else if (p.shared_tiled == 3u) {
        const float4 xs = (x0 + x1) + (x2 + x3);
        const float lsum16 = (xs.x + xs.y) + (xs.z + xs.w);
        const ulong idx = ulong(tile_n) * ulong(s_groups) + ulong(cur_g);
        const ulong sb_off = ulong(cur_g) * ulong(padded_h) + ulong(row_base);
        device const uchar *dc_t = shared_dc + idx * 1024ul;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < ROWS_TG; ++r) {
          a[r] = moe9_q8_dot16_f32_pi64(dc_t + ulong(rn0 + r) * 64ul, k_l, shared_dms[sb_off + r], x0, x1, x2, x3, lsum16, 0.0f);
        }
      } else if (p.shared_tiled == 1u) {
        const ulong idx = ulong(tile_n) * ulong(s_groups) + ulong(cur_g);
        const ulong ms_off = ulong(cur_g) * ulong(padded_h) + ulong(row_base);
        device const uchar *dc_t = shared_dc + idx * 512ul;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < ROWS_TG; ++r) {
          const uint ms = shared_dms[ms_off + r];
          a[r] = as_type<float>((ms & 0xFFFFu) << 16u) *
                 moe9_mivfp4_dot16_f32_lut_pi64(dc_t + ulong(rn0 + r) * 32ul, k_l, ms, x0, x1, x2, x3, lut2);
        }
      } else if (p.shared_tiled == 2u) {
        constexpr uint kOtherCb = (Codebook == 0u) ? 1u : 0u;
        const ulong idx = ulong(tile_n) * ulong(s_groups) + ulong(cur_g);
        const ulong ms_off = ulong(cur_g) * ulong(padded_h) + ulong(row_base);
        device const uchar *dc_t = shared_dc + idx * 512ul;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < ROWS_TG; ++r) {
          const uint ms = shared_dms[ms_off + r];
          a[r] = as_type<float>((ms & 0xFFFFu) << 16u) *
                 moe9_mivfp4_dot16_f32_other_pi64<kOtherCb>(dc_t + ulong(rn0 + r) * 32ul, k_l, ms, x0, x1, x2, x3);
        }
      } else {
        const ulong s_stride = ulong(p.shared_padded_k >> 1u);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < ROWS_TG; ++r) {
          const ulong sr = ulong(row_base + r);
          const uint ms = shared_dms[sr * s_groups + cur_g];
          a[r] = as_type<float>((ms & 0xFFFFu) << 16u) *
                 moe9_mivfp4_dot16_f32_lut_linear(shared_dc + sr * s_stride + cur_g * 32ul, k_l, ms, x0, x1, x2, x3, lut2);
        }
      }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0u; r < ROWS_TG; ++r) {
      float v = a[r];
      v += simd_shuffle_xor(v, 1u);
      v += simd_shuffle_xor(v, 2u);
      if (k_l == 0u && work) {
        const uint g_mod = cur_g & 15u;
        const uint p_idx = slot * ROWS_TG + r;
        if (cur_g < 16u) {
          tg_part[g_mod][p_idx] = v;
        } else {
          tg_part[g_mod][p_idx] += v;
        }
      }
    }

    if (groups >= 8u) {
      cur_g += 16u;
      if (cur_g >= groups) {
        cur_g -= groups;
        ++slot;
        if (cur_g >= groups) {
          cur_g -= groups;
          ++slot;
        }
      }
    } else {
      const uint next_task = task + 16u;
      slot = next_task / groups;
      cur_g = next_task - slot * groups;
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint ng = min(groups, 16u);
  const uint total_sr = slots * ROWS_TG;
  for (uint t = tid; t < total_sr; t += 64u) {
    const uint sl = t / ROWS_TG;
    float vr = 0.0f;
    const bool valid_sl = (sl == p.top_k) || (tg_exp[sl] < p.num_experts && tg_score[sl] != 0.0f);
    if (valid_sl) {
      for (uint j = 0u; j < ng; ++j) {
        vr += tg_part[j][t];
      }
    }
    if (sl < p.top_k) {
      const float ev = ((p.flags & 16u) != 0u) ? float(bfloat(vr)) : vr;
      tg_part[0][t] = valid_sl ? float(bfloat(ev * tg_score[sl])) : 0.0f;
    } else {
      tg_part[0][t] = float(bfloat(vr));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float gate_logit = sg_gate_part[0];
  if constexpr (ADD_SQ) {
    if (sg == 0u) {
      float sq_lane = 0.0f;
      if (lane < ROWS_TG && row_base + lane < p.h) {
        float routed_sum = 0.0f;
        for (uint sl = 0u; sl < p.top_k; ++sl) {
          routed_sum += tg_part[0][sl * ROWS_TG + lane];
        }
        const bfloat routed_bf16 = bfloat(routed_sum);
        const float sh_val = tg_part[0][p.top_k * ROWS_TG + lane];
        const float raw_scale = 1.0f / (1.0f + exp(-gate_logit));
        const float shared_term = ((p.flags & 16u) != 0u)
            ? float(bfloat(float(bfloat(raw_scale)) * sh_val))
            : (raw_scale * sh_val);
        const bfloat delta_bf = bfloat(float(routed_bf16) + shared_term);
        const ulong row_off = ulong(b) * p.h + row_base + lane;
        const bfloat h_new = bfloat(float(out_buf[row_off]) + float(delta_bf));
        out_buf[row_off] = h_new;
        const float hf = float(h_new);
        sq_lane = hf * hf;
      }
      const float tg_sq = simd_sum(sq_lane);
      if (lane == 0u) {
        omlx_m5_rms_sq_atomic_add(rms_sq_buf, (p.flags >> 8u) * 8u + b, tg_sq);
      }
    }
  } else {
    (void)rms_sq_buf;
    if (sg == 0u && lane < ROWS_TG && row_base + lane < p.h) {
      float routed_sum = 0.0f;
      for (uint sl = 0u; sl < p.top_k; ++sl) {
        routed_sum += tg_part[0][sl * ROWS_TG + lane];
      }
      const bfloat routed_bf16 = bfloat(routed_sum);
      const float sh_val = tg_part[0][p.top_k * ROWS_TG + lane];
      const float raw_scale = 1.0f / (1.0f + exp(-gate_logit));
      const float shared_term = ((p.flags & 16u) != 0u)
          ? float(bfloat(float(bfloat(raw_scale)) * sh_val))
          : (raw_scale * sh_val);
      const float delta_f = float(routed_bf16) + shared_term;
      const ulong row_off = ulong(b) * p.h + row_base + lane;
      if ((p.flags & 2u) != 0u) {
        out_buf[row_off] = bfloat(float(norm_or_residual[row_off]) + delta_f);
      } else {
        out_buf[row_off] = bfloat(delta_f);
      }
    }
  }
}

#define OMLX_M5_MOE9_MIVFP4_V2_INSTANTIATE(PREFIX, CB, PRETILED)                \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void omlx_m5_moe9_##PREFIX##_swiglu_v2_bt(                             \
      device const bfloat *norm [[buffer(0)]],                                  \
      device const uint *route_ids [[buffer(1)]],                               \
      device const uchar *routed_gc [[buffer(2)]],                              \
      device const uint *routed_gms [[buffer(3)]],                              \
      device const uchar *routed_uc [[buffer(4)]],                              \
      device const uint *routed_ums [[buffer(5)]],                              \
      device const uchar *shared_gc [[buffer(6)]],                              \
      device const uint *shared_gms [[buffer(7)]],                              \
      device const uchar *shared_uc [[buffer(8)]],                              \
      device const uint *shared_ums [[buffer(9)]],                              \
      device bfloat *mid_out [[buffer(10)]],                                    \
      constant Moe9GemmBtParams &p [[buffer(11)]],                              \
      uint tid [[thread_index_in_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup half2 lut2[256];                                                \
    moe9_mivfp4_swiglu_v2_bt_impl<CB, PRETILED, 4u>(                            \
        norm, route_ids, routed_gc, routed_gms, routed_uc, routed_ums,          \
        shared_gc, shared_gms, shared_uc, shared_ums, mid_out, lut2, p,         \
        tid, lane, sg, tg);                                                     \
  }                                                                             \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void omlx_m5_moe9_##PREFIX##_down_v2_r2_bt(                            \
      device const bfloat *mid_in [[buffer(0)]],                                \
      device const uint *route_ids [[buffer(1)]],                               \
      device const bfloat *route_scores [[buffer(2)]],                          \
      device const bfloat *shared_gate_buf [[buffer(3)]],                       \
      device const bfloat *norm_or_residual [[buffer(4)]],                      \
      device const uchar *routed_dc [[buffer(5)]],                              \
      device const uint *routed_dms [[buffer(6)]],                              \
      device const uchar *shared_dc [[buffer(7)]],                              \
      device const uint *shared_dms [[buffer(8)]],                              \
      device bfloat *delta_out [[buffer(9)]],                                   \
      constant Moe9GemmBtParams &p [[buffer(10)]],                              \
      uint tid [[thread_index_in_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup half2 lut2[256];                                                \
    threadgroup float tg_part[16][25];                                          \
    threadgroup uint tg_exp[12];                                                \
    threadgroup float tg_score[12];                                             \
    threadgroup float sg_gate_part[2];                                          \
    moe9_mivfp4_down_v2_bt_impl<CB, PRETILED, 2u, false>(                       \
        mid_in, route_ids, route_scores, shared_gate_buf, norm_or_residual,     \
        routed_dc, routed_dms, shared_dc, shared_dms, delta_out, nullptr,       \
        lut2, tg_part, tg_exp, tg_score, sg_gate_part, p, tid, lane, sg, tg);   \
  }                                                                             \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void omlx_m5_moe9_##PREFIX##_down_v2_r2_add_sq_bt(                     \
      device const bfloat *mid_in [[buffer(0)]],                                \
      device const uint *route_ids [[buffer(1)]],                               \
      device const bfloat *route_scores [[buffer(2)]],                          \
      device const bfloat *shared_gate_buf [[buffer(3)]],                       \
      device const bfloat *norm_in [[buffer(4)]],                               \
      device const uchar *routed_dc [[buffer(5)]],                              \
      device const uint *routed_dms [[buffer(6)]],                              \
      device const uchar *shared_dc [[buffer(7)]],                              \
      device const uint *shared_dms [[buffer(8)]],                              \
      device bfloat *hidden_inout [[buffer(9)]],                                \
      device atomic_uint *rms_sq_buf [[buffer(10)]],                            \
      constant Moe9GemmBtParams &p [[buffer(11)]],                              \
      uint tid [[thread_index_in_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup half2 lut2[256];                                                \
    threadgroup float tg_part[16][25];                                          \
    threadgroup uint tg_exp[12];                                                \
    threadgroup float tg_score[12];                                             \
    threadgroup float sg_gate_part[2];                                          \
    moe9_mivfp4_down_v2_bt_impl<CB, PRETILED, 2u, true>(                        \
        mid_in, route_ids, route_scores, shared_gate_buf, norm_in,              \
        routed_dc, routed_dms, shared_dc, shared_dms, hidden_inout, rms_sq_buf, \
        lut2, tg_part, tg_exp, tg_score, sg_gate_part, p, tid, lane, sg, tg);   \
  }                                                                             \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void omlx_m5_moe9_##PREFIX##_down_v2_r4_bt(                            \
      device const bfloat *mid_in [[buffer(0)]],                                \
      device const uint *route_ids [[buffer(1)]],                               \
      device const bfloat *route_scores [[buffer(2)]],                          \
      device const bfloat *shared_gate_buf [[buffer(3)]],                       \
      device const bfloat *norm_or_residual [[buffer(4)]],                      \
      device const uchar *routed_dc [[buffer(5)]],                              \
      device const uint *routed_dms [[buffer(6)]],                              \
      device const uchar *shared_dc [[buffer(7)]],                              \
      device const uint *shared_dms [[buffer(8)]],                              \
      device bfloat *delta_out [[buffer(9)]],                                   \
      constant Moe9GemmBtParams &p [[buffer(10)]],                              \
      uint tid [[thread_index_in_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup half2 lut2[256];                                                \
    threadgroup float tg_part[16][49];                                          \
    threadgroup uint tg_exp[12];                                                \
    threadgroup float tg_score[12];                                             \
    threadgroup float sg_gate_part[2];                                          \
    moe9_mivfp4_down_v2_bt_impl<CB, PRETILED, 4u, false>(                       \
        mid_in, route_ids, route_scores, shared_gate_buf, norm_or_residual,     \
        routed_dc, routed_dms, shared_dc, shared_dms, delta_out, nullptr,       \
        lut2, tg_part, tg_exp, tg_score, sg_gate_part, p, tid, lane, sg, tg);   \
  }                                                                             \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void omlx_m5_moe9_##PREFIX##_down_v2_r4_add_sq_bt(                     \
      device const bfloat *mid_in [[buffer(0)]],                                \
      device const uint *route_ids [[buffer(1)]],                               \
      device const bfloat *route_scores [[buffer(2)]],                          \
      device const bfloat *shared_gate_buf [[buffer(3)]],                       \
      device const bfloat *norm_in [[buffer(4)]],                               \
      device const uchar *routed_dc [[buffer(5)]],                              \
      device const uint *routed_dms [[buffer(6)]],                              \
      device const uchar *shared_dc [[buffer(7)]],                              \
      device const uint *shared_dms [[buffer(8)]],                              \
      device bfloat *hidden_inout [[buffer(9)]],                                \
      device atomic_uint *rms_sq_buf [[buffer(10)]],                            \
      constant Moe9GemmBtParams &p [[buffer(11)]],                              \
      uint tid [[thread_index_in_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup half2 lut2[256];                                                \
    threadgroup float tg_part[16][49];                                          \
    threadgroup uint tg_exp[12];                                                \
    threadgroup float tg_score[12];                                             \
    threadgroup float sg_gate_part[2];                                          \
    moe9_mivfp4_down_v2_bt_impl<CB, PRETILED, 4u, true>(                        \
        mid_in, route_ids, route_scores, shared_gate_buf, norm_in,              \
        routed_dc, routed_dms, shared_dc, shared_dms, hidden_inout, rms_sq_buf, \
        lut2, tg_part, tg_exp, tg_score, sg_gate_part, p, tid, lane, sg, tg);   \
  }                                                                             \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void omlx_m5_moe9_##PREFIX##_down_v2_r8_bt(                            \
      device const bfloat *mid_in [[buffer(0)]],                                \
      device const uint *route_ids [[buffer(1)]],                               \
      device const bfloat *route_scores [[buffer(2)]],                          \
      device const bfloat *shared_gate_buf [[buffer(3)]],                       \
      device const bfloat *norm_or_residual [[buffer(4)]],                      \
      device const uchar *routed_dc [[buffer(5)]],                              \
      device const uint *routed_dms [[buffer(6)]],                              \
      device const uchar *shared_dc [[buffer(7)]],                              \
      device const uint *shared_dms [[buffer(8)]],                              \
      device bfloat *delta_out [[buffer(9)]],                                   \
      constant Moe9GemmBtParams &p [[buffer(10)]],                              \
      uint tid [[thread_index_in_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup half2 lut2[256];                                                \
    threadgroup float tg_part[16][97];                                          \
    threadgroup uint tg_exp[12];                                                \
    threadgroup float tg_score[12];                                             \
    threadgroup float sg_gate_part[2];                                          \
    moe9_mivfp4_down_v2_bt_impl<CB, PRETILED, 8u, false>(                       \
        mid_in, route_ids, route_scores, shared_gate_buf, norm_or_residual,     \
        routed_dc, routed_dms, shared_dc, shared_dms, delta_out, nullptr,       \
        lut2, tg_part, tg_exp, tg_score, sg_gate_part, p, tid, lane, sg, tg);   \
  }                                                                             \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void omlx_m5_moe9_##PREFIX##_down_v2_r8_add_sq_bt(                     \
      device const bfloat *mid_in [[buffer(0)]],                                \
      device const uint *route_ids [[buffer(1)]],                               \
      device const bfloat *route_scores [[buffer(2)]],                          \
      device const bfloat *shared_gate_buf [[buffer(3)]],                       \
      device const bfloat *norm_in [[buffer(4)]],                               \
      device const uchar *routed_dc [[buffer(5)]],                              \
      device const uint *routed_dms [[buffer(6)]],                              \
      device const uchar *shared_dc [[buffer(7)]],                              \
      device const uint *shared_dms [[buffer(8)]],                              \
      device bfloat *hidden_inout [[buffer(9)]],                                \
      device atomic_uint *rms_sq_buf [[buffer(10)]],                            \
      constant Moe9GemmBtParams &p [[buffer(11)]],                              \
      uint tid [[thread_index_in_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup half2 lut2[256];                                                \
    threadgroup float tg_part[16][97];                                          \
    threadgroup uint tg_exp[12];                                                \
    threadgroup float tg_score[12];                                             \
    threadgroup float sg_gate_part[2];                                          \
    moe9_mivfp4_down_v2_bt_impl<CB, PRETILED, 8u, true>(                        \
        mid_in, route_ids, route_scores, shared_gate_buf, norm_in,              \
        routed_dc, routed_dms, shared_dc, shared_dms, hidden_inout, rms_sq_buf, \
        lut2, tg_part, tg_exp, tg_score, sg_gate_part, p, tid, lane, sg, tg);   \
  }

OMLX_M5_MOE9_MIVFP4_V2_INSTANTIATE(mivfp4_e2m1, 0u, true)
OMLX_M5_MOE9_MIVFP4_V2_INSTANTIATE(mivfp4_gauss, 1u, true)
OMLX_M5_MOE9_MIVFP4_V2_INSTANTIATE(mivfp4_e2m1_untiled, 0u, false)
OMLX_M5_MOE9_MIVFP4_V2_INSTANTIATE(mivfp4_gauss_untiled, 1u, false)
#undef OMLX_M5_MOE9_MIVFP4_V2_INSTANTIATE

// [MODEL:Qwen4-35B-A3B] Dedicated routed-only (0 shared-expert branches/buffers) and shared-only
// SwiGLU kernels so router+sgate (33 TGs) and shared_expert gate+up (64 TGs) co-execute with
// 0 intervening barrier while routed SwiGLU compiles <= 56 GPR (0 B spill).
template <uint Codebook, bool UnrollRows>
inline void moe9_mivfp4_coloc_routed_swiglu_v2_bt_impl(
    device const bfloat *norm,
    device const uint *route_ids,
    device const uchar *routed_gc,
    device const uint *routed_gms,
    device bfloat *mid_out,
    threadgroup half2 (&lut2)[256],
    constant Moe9GemmBtParams &p,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint ROWS_SG = 4u;
  constexpr uint ROWS_TG = 8u;
  const uint b = tg.y / p.top_k;
  const uint slot = tg.y - b * p.top_k;
  const uint tg_row0 = tg.x * ROWS_TG;
  if (b >= p.rows || slot >= p.top_k || tg_row0 >= p.f) {
    return;
  }
  const uint exp_id = route_ids[ulong(b) * p.top_k + slot];
  const uint slots = p.top_k + 1u;
  if (exp_id >= p.num_experts) {
    if (tid < ROWS_TG && tg_row0 + tid < p.f) {
      mid_out[ulong(b * slots + slot) * p.f + tg_row0 + tid] = bfloat(0.0f);
    }
    return;
  }

  moe9_init_miv_lut2<Codebook>(lut2, tid, 64u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint row_sg = tg_row0 + sg * ROWS_SG;
  if (row_sg >= p.f) {
    return;
  }
  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  const uint groups = p.h >> 6u;
  const uint r_groups = p.routed_padded_k >> 6u;
  const uint padded_f = (p.f + 15u) & ~15u;
  const uint tiles_f = padded_f >> 4u;
  const uint tile_n = row_sg >> 4u;
  const uint rn0 = row_sg & 15u;

  float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  device const bfloat4 *x_base =
      reinterpret_cast<device const bfloat4 *>(norm + ulong(b) * p.h) + k_l;
  const ulong tile_base = (ulong(exp_id) * ulong(tiles_f) + ulong(tile_n)) * ulong(r_groups);
  const ulong exp_ms_base = ulong(exp_id) * ulong(r_groups);
  const ulong n_r4 = ulong(padded_f >> 2u);
  const ulong r4_sg = ulong(row_sg >> 2u);
  device const uchar *gc_base = routed_gc + tile_base * 1024ul + ulong(rn0) * 32ul;
  device const uint *ms_base = routed_gms + (exp_ms_base * n_r4 + r4_sg) * 8ul;
  const uint ms_g_stride = padded_f << 1u;
  device bfloat4 *out_ptr =
      reinterpret_cast<device bfloat4 *>(mid_out + ulong(b * slots + slot) * p.f + row_sg);

  if constexpr (UnrollRows) {
    for (uint cur_g = g_sub; cur_g < groups; cur_g += 8u) {
      device const bfloat4 *xb4 = x_base + ulong(cur_g) * 16ul;
      const bfloat4 b0 = xb4[0u];
      const bfloat4 b1 = xb4[4u];
      const bfloat4 b2 = xb4[8u];
      const bfloat4 b3 = xb4[12u];
      device const uchar *gc_t = gc_base + ulong(cur_g) * 1024ul;
      device const uint *ms_t = ms_base + ulong(cur_g) * ulong(ms_g_stride);
      {
        const uint4 gp4 = *reinterpret_cast<device const uint4 *>(ms_t);
        #pragma clang loop unroll_count(2)
        for (uint r = 0u; r < 4u; ++r) {
          const uint gp = gp4[r];
          ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                      moe9_mivfp4_dot16_bf4_lut_pi64(gc_t + ulong(r) * 32ul, k_l, gp, b0, b1, b2, b3, lut2), ag[r]);
        }
      }
      {
        const uint4 up4 = *reinterpret_cast<device const uint4 *>(ms_t + 4ul);
        #pragma clang loop unroll_count(2)
        for (uint r = 0u; r < 4u; ++r) {
          const uint up = up4[r];
          au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                      moe9_mivfp4_dot16_bf4_lut_pi64(gc_t + 512ul + ulong(r) * 32ul, k_l, up, b0, b1, b2, b3, lut2), au[r]);
        }
      }
    }
  } else {
    for (uint cur_g = g_sub; cur_g < groups; cur_g += 8u) {
      device const bfloat4 *xb4 = x_base + ulong(cur_g) * 16ul;
      const bfloat4 b0 = xb4[0u];
      const bfloat4 b1 = xb4[4u];
      const bfloat4 b2 = xb4[8u];
      const bfloat4 b3 = xb4[12u];
      device const uchar *gc_t = gc_base + ulong(cur_g) * 1024ul;
      device const uint *ms_t = ms_base + ulong(cur_g) * ulong(ms_g_stride);
      #pragma clang loop unroll(disable)
      for (uint r = 0u; r < 4u; ++r) {
        const uint gp = ms_t[r];
        ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                    moe9_mivfp4_dot16_bf4_lut_pi64(gc_t + ulong(r) * 32ul, k_l, gp, b0, b1, b2, b3, lut2), ag[r]);
        const uint up = ms_t[4u + r];
        au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                    moe9_mivfp4_dot16_bf4_lut_pi64(gc_t + 512ul + ulong(r) * 32ul, k_l, up, b0, b1, b2, b3, lut2), au[r]);
      }
    }
  }

  bfloat4 out4;
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < 4u; ++r) {
    const float gsum = simd_sum(ag[r]);
    const float usum = simd_sum(au[r]);
    out4[r] = bfloat(nax_silu_f32(float(bfloat(gsum))) * float(bfloat(usum)));
  }
  if (lane == 0u) {
    *out_ptr = out4;
  }
}

template <uint Codebook>
inline void moe9_mivfp4_shared_only_swiglu_v2_bt_impl(
    device const bfloat *norm,
    device const uchar *shared_gc,
    device const uint *shared_gms,
    device const uchar *shared_uc,
    device const uint *shared_ums,
    device bfloat *mid_out,
    threadgroup half2 (&lut2)[256],
    constant Moe9GemmBtParams &p,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint ROWS_SG = 4u;
  constexpr uint ROWS_TG = 8u;
  const uint b = tg.y;
  const uint tg_row0 = tg.x * ROWS_TG;
  if (b >= p.rows || tg_row0 >= p.f) {
    return;
  }
  moe9_init_miv_lut2<Codebook>(lut2, tid, 64u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint row_sg = tg_row0 + sg * ROWS_SG;
  if (row_sg >= p.f) {
    return;
  }
  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  const uint groups = p.h >> 6u;
  const uint s_groups = p.shared_padded_k >> 6u;
  const uint padded_f = (p.f + 15u) & ~15u;
  const uint tile_n = row_sg >> 4u;
  const uint rn0 = row_sg & 15u;

  float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  device const bfloat4 *x_base =
      reinterpret_cast<device const bfloat4 *>(norm + ulong(b) * p.h) + k_l;
  const ulong tile_base = ulong(tile_n) * ulong(s_groups);
  device bfloat4 *out_ptr = reinterpret_cast<device bfloat4 *>(
      mid_out + ulong(b * (p.top_k + 1u) + p.top_k) * p.f + row_sg);
  device const uchar *gc_base = shared_gc + tile_base * 512ul + ulong(rn0) * 32ul;
  device const uchar *uc_base = shared_uc + tile_base * 512ul + ulong(rn0) * 32ul;
  device const uint *gms_base = shared_gms + ulong(row_sg);
  device const uint *ums_base = shared_ums + ulong(row_sg);

  for (uint cur_g = g_sub; cur_g < groups; cur_g += 8u) {
    device const bfloat4 *xb4 = x_base + ulong(cur_g) * 16ul;
    const bfloat4 b0 = xb4[0u];
    const bfloat4 b1 = xb4[4u];
    const bfloat4 b2 = xb4[8u];
    const bfloat4 b3 = xb4[12u];
    const ulong c_off = ulong(cur_g) * 512ul;
    const ulong ms_off = ulong(cur_g) * ulong(padded_f);
    {
      const uint4 gp4 = *reinterpret_cast<device const uint4 *>(gms_base + ms_off);
      #pragma clang loop unroll_count(2)
      for (uint r = 0u; r < 4u; ++r) {
        const uint gp = gp4[r];
        ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                    moe9_mivfp4_dot16_bf4_lut_pi64(gc_base + c_off + ulong(r) * 32ul, k_l, gp, b0, b1, b2, b3, lut2), ag[r]);
      }
    }
    {
      const uint4 up4 = *reinterpret_cast<device const uint4 *>(ums_base + ms_off);
      #pragma clang loop unroll_count(2)
      for (uint r = 0u; r < 4u; ++r) {
        const uint up = up4[r];
        au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                    moe9_mivfp4_dot16_bf4_lut_pi64(uc_base + c_off + ulong(r) * 32ul, k_l, up, b0, b1, b2, b3, lut2), au[r]);
      }
    }
  }

  bfloat4 out4;
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < 4u; ++r) {
    const float gsum = simd_sum(ag[r]);
    const float usum = simd_sum(au[r]);
    out4[r] = bfloat(nax_silu_f32(float(bfloat(gsum))) * float(bfloat(usum)));
  }
  if (lane == 0u) {
    *out_ptr = out4;
  }
}

#define OMLX_M5_MOE9_MIVFP4_V2_COLOC_SWIGLU(PREFIX, CB)                         \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void omlx_m5_moe9_##PREFIX##_swiglu_v2_bt(                             \
      device const bfloat *norm [[buffer(0)]],                                  \
      device const uint *route_ids [[buffer(1)]],                               \
      device const uchar *routed_gc [[buffer(2)]],                              \
      device const uint *routed_gms [[buffer(3)]],                              \
      device const uchar *routed_uc [[buffer(4)]],                              \
      device const uint *routed_ums [[buffer(5)]],                              \
      device const uchar *shared_gc [[buffer(6)]],                              \
      device const uint *shared_gms [[buffer(7)]],                              \
      device const uchar *shared_uc [[buffer(8)]],                              \
      device const uint *shared_ums [[buffer(9)]],                              \
      device bfloat *mid_out [[buffer(10)]],                                    \
      constant Moe9GemmBtParams &p [[buffer(11)]],                              \
      uint tid [[thread_index_in_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup half2 lut2[256];                                                \
    moe9_mivfp4_swiglu_v2_bt_impl<CB, true, 4u, true, false>(                   \
        norm, route_ids, routed_gc, routed_gms, routed_uc, routed_ums,          \
        shared_gc, shared_gms, shared_uc, shared_ums, mid_out, lut2, p,         \
        tid, lane, sg, tg);                                                     \
  }                                                                             \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void omlx_m5_moe9_##PREFIX##_miv1_swiglu_v2_bt(                        \
      device const bfloat *norm [[buffer(0)]],                                  \
      device const uint *route_ids [[buffer(1)]],                               \
      device const uchar *routed_gc [[buffer(2)]],                              \
      device const uint *routed_gms [[buffer(3)]],                              \
      device const uchar *routed_uc [[buffer(4)]],                              \
      device const uint *routed_ums [[buffer(5)]],                              \
      device const uchar *shared_gc [[buffer(6)]],                              \
      device const uint *shared_gms [[buffer(7)]],                              \
      device const uchar *shared_uc [[buffer(8)]],                              \
      device const uint *shared_ums [[buffer(9)]],                              \
      device bfloat *mid_out [[buffer(10)]],                                    \
      constant Moe9GemmBtParams &p [[buffer(11)]],                              \
      uint tid [[thread_index_in_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup half2 lut2[256];                                                \
    moe9_mivfp4_swiglu_v2_bt_impl<CB, true, 4u, true, true>(                    \
        norm, route_ids, routed_gc, routed_gms, routed_uc, routed_ums,          \
        shared_gc, shared_gms, shared_uc, shared_ums, mid_out, lut2, p,         \
        tid, lane, sg, tg);                                                     \
  }                                                                             \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void omlx_m5_moe9_##PREFIX##_routed_swiglu_v2_bt(                      \
      device const bfloat *norm [[buffer(0)]],                                  \
      device const uint *route_ids [[buffer(1)]],                               \
      device const uchar *routed_gc [[buffer(2)]],                              \
      device const uint *routed_gms [[buffer(3)]],                              \
      device bfloat *mid_out [[buffer(4)]],                                     \
      constant Moe9GemmBtParams &p [[buffer(5)]],                               \
      uint tid [[thread_index_in_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup half2 lut2[256];                                                \
    moe9_mivfp4_coloc_routed_swiglu_v2_bt_impl<CB, true>(                       \
        norm, route_ids, routed_gc, routed_gms, mid_out, lut2, p, tid, lane,    \
        sg, tg);                                                                \
  }                                                                             \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void omlx_m5_moe9_##PREFIX##_routed_swiglu_v2_t1(                      \
      device const bfloat *norm [[buffer(0)]],                                  \
      device const uint *route_ids [[buffer(1)]],                               \
      device const uchar *routed_gc [[buffer(2)]],                              \
      device const uint *routed_gms [[buffer(3)]],                              \
      device bfloat *mid_out [[buffer(4)]],                                     \
      constant Moe9GemmBtParams &p [[buffer(5)]],                               \
      uint tid [[thread_index_in_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup half2 lut2[256];                                                \
    moe9_mivfp4_coloc_routed_swiglu_v2_bt_impl<CB, false>(                      \
        norm, route_ids, routed_gc, routed_gms, mid_out, lut2, p, tid, lane,    \
        sg, tg);                                                                \
  }                                                                             \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void omlx_m5_moe9_##PREFIX##_shared_swiglu_v2_bt(                      \
      device const bfloat *norm [[buffer(0)]],                                  \
      device const uchar *shared_gc [[buffer(1)]],                              \
      device const uint *shared_gms [[buffer(2)]],                              \
      device const uchar *shared_uc [[buffer(3)]],                              \
      device const uint *shared_ums [[buffer(4)]],                              \
      device bfloat *mid_out [[buffer(5)]],                                     \
      constant Moe9GemmBtParams &p [[buffer(6)]],                               \
      uint tid [[thread_index_in_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup half2 lut2[256];                                                \
    moe9_mivfp4_shared_only_swiglu_v2_bt_impl<CB>(                              \
        norm, shared_gc, shared_gms, shared_uc, shared_ums, mid_out, lut2, p,   \
        tid, lane, sg, tg);                                                     \
  }

OMLX_M5_MOE9_MIVFP4_V2_COLOC_SWIGLU(mivfp4_e2m1_coloc, 0u)
OMLX_M5_MOE9_MIVFP4_V2_COLOC_SWIGLU(mivfp4_gauss_coloc, 1u)
#undef OMLX_M5_MOE9_MIVFP4_V2_COLOC_SWIGLU

// ============================================================================
// Stage-3 Node P4d: Fused SwiGLU+FWHT64+pi64 v3 + Full-Tile BN=16 down_v3
// - swiglu_fwht_v3_bt: 1 TG owns 1 full 64-ch FWHT-64 block (4 BN=16 tiles),
//   writes exact BF16-rounded SwiGLU into tg_mid4[16] (256 B), runs ONE single
//   exact omlx_m5_fwht64_sub4_pi64_noscale * 0.125f per (slot, fg) (640x fewer
//   FWHTs/tok!), and writes pi64-ordered float mid_f32 [rows*(top_k+1), f].
//   Respects routed_fwht (flags & 4u) and shared_fwht (flags & 8u) independently.
// - down_v3_bn16_bt: 1 TG owns 1 complete BN=16 (512 B) down_proj NAX tile
//   (160 TGs at T=1 = exact 2.00 waves of 80 cores on M5 Ultra), reads pre-
//   rotated mid_f32 with 0 FWHT instructions and 0-ULP parity vs down_v2_r4_bt.
// - Strict scalar/float4 SSA accumulators: 0 AIR allocas, 0 B spill, 0 dyn shuf.
// ============================================================================

__attribute__((always_inline)) inline void moe9_v3_set_lane(
    thread float4 &v, uint r, float val) {
  if (r == 0u) v.x = val;
  else if (r == 1u) v.y = val;
  else if (r == 2u) v.z = val;
  else v.w = val;
}

__attribute__((always_inline)) inline void moe9_v3_accum2_mivfp4_bf4_pi64_pair(
    device const uchar *gc_t,
    device const uchar *uc_t,
    uint rn,
    uint k_l,
    uint2 gp2,
    uint2 up2,
    bfloat4 b0, bfloat4 b1, bfloat4 b2, bfloat4 b3,
    threadgroup const half2 *lut2,
    uint half_idx,
    thread float4 &ag,
    thread float4 &au) {
  const float dg0 = as_type<float>((gp2.x & 0xFFFFu) << 16u) *
      moe9_mivfp4_dot16_bf4_lut_pi64(gc_t + ulong(rn + 0u) * 32ul, k_l, gp2.x, b0, b1, b2, b3, lut2);
  const float du0 = as_type<float>((up2.x & 0xFFFFu) << 16u) *
      moe9_mivfp4_dot16_bf4_lut_pi64(uc_t + ulong(rn + 0u) * 32ul, k_l, up2.x, b0, b1, b2, b3, lut2);
  const float dg1 = as_type<float>((gp2.y & 0xFFFFu) << 16u) *
      moe9_mivfp4_dot16_bf4_lut_pi64(gc_t + ulong(rn + 1u) * 32ul, k_l, gp2.y, b0, b1, b2, b3, lut2);
  const float du1 = as_type<float>((up2.y & 0xFFFFu) << 16u) *
      moe9_mivfp4_dot16_bf4_lut_pi64(uc_t + ulong(rn + 1u) * 32ul, k_l, up2.y, b0, b1, b2, b3, lut2);
  if (half_idx == 0u) {
    ag.x += dg0;
    au.x += du0;
    ag.y += dg1;
    au.y += du1;
  } else {
    ag.z += dg0;
    au.z += du0;
    ag.w += dg1;
    au.w += du1;
  }
}

__attribute__((always_inline)) inline float moe9_v3_q8_dot16_bf4_pi64(
    device const uchar *c_row,
    uint k_l,
    uint sb_u,
    bfloat4 b0, bfloat4 b1, bfloat4 b2, bfloat4 b3,
    float lsum16,
    float acc) {
  const float sc = as_type<float>((sb_u & 0xFFFFu) << 16u);
  const float bi = as_type<float>(sb_u & 0xFFFF0000u) - 1024.0f * sc;
  const uint4 cw = reinterpret_cast<device const uint4 *>(c_row)[k_l];
  float d = fma(float(b0.x), float(as_type<half>(ushort(0x6400u | (cw.x & 0xFFu)))), 0.0f);
  d = fma(float(b0.y), float(as_type<half>(ushort(0x6400u | ((cw.x >> 8u) & 0xFFu)))), d);
  d = fma(float(b0.z), float(as_type<half>(ushort(0x6400u | ((cw.x >> 16u) & 0xFFu)))), d);
  d = fma(float(b0.w), float(as_type<half>(ushort(0x6400u | (cw.x >> 24u)))), d);
  d = fma(float(b1.x), float(as_type<half>(ushort(0x6400u | (cw.y & 0xFFu)))), d);
  d = fma(float(b1.y), float(as_type<half>(ushort(0x6400u | ((cw.y >> 8u) & 0xFFu)))), d);
  d = fma(float(b1.z), float(as_type<half>(ushort(0x6400u | ((cw.y >> 16u) & 0xFFu)))), d);
  d = fma(float(b1.w), float(as_type<half>(ushort(0x6400u | (cw.y >> 24u)))), d);
  d = fma(float(b2.x), float(as_type<half>(ushort(0x6400u | (cw.z & 0xFFu)))), d);
  d = fma(float(b2.y), float(as_type<half>(ushort(0x6400u | ((cw.z >> 8u) & 0xFFu)))), d);
  d = fma(float(b2.z), float(as_type<half>(ushort(0x6400u | ((cw.z >> 16u) & 0xFFu)))), d);
  d = fma(float(b2.w), float(as_type<half>(ushort(0x6400u | (cw.z >> 24u)))), d);
  d = fma(float(b3.x), float(as_type<half>(ushort(0x6400u | (cw.w & 0xFFu)))), d);
  d = fma(float(b3.y), float(as_type<half>(ushort(0x6400u | ((cw.w >> 8u) & 0xFFu)))), d);
  d = fma(float(b3.z), float(as_type<half>(ushort(0x6400u | ((cw.w >> 16u) & 0xFFu)))), d);
  d = fma(float(b3.w), float(as_type<half>(ushort(0x6400u | (cw.w >> 24u)))), d);
  return fma(sc, d, fma(bi, lsum16, acc));
}

__attribute__((always_inline)) inline float4 moe9_v3_swiglu_reduce4(float4 ag, float4 au) {
  return float4(
      float(bfloat(nax_silu_f32(float(bfloat(simd_sum(ag.x)))) * float(bfloat(simd_sum(au.x))))),
      float(bfloat(nax_silu_f32(float(bfloat(simd_sum(ag.y)))) * float(bfloat(simd_sum(au.y))))),
      float(bfloat(nax_silu_f32(float(bfloat(simd_sum(ag.z)))) * float(bfloat(simd_sum(au.z))))),
      float(bfloat(nax_silu_f32(float(bfloat(simd_sum(ag.w)))) * float(bfloat(simd_sum(au.w))))));
}

template <uint Codebook, bool Colocated, uint NUM_SG = 4u>
__attribute__((always_inline)) inline void moe9_mivfp4_swiglu_fwht_v3_bt_impl(
    device const bfloat *norm,
    device const uint *route_ids,
    device const uchar *routed_gc,
    device const uint *routed_gms,
    device const uchar *routed_uc,
    device const uint *routed_ums,
    device const uchar *shared_gc,
    device const uint *shared_gms,
    device const uchar *shared_uc,
    device const uint *shared_ums,
    device float *mid_f32,
    threadgroup half2 (&lut2)[256],
    threadgroup float4 (&tg_mid4)[16],
    constant Moe9GemmBtParams &p,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  static_assert(NUM_SG == 4u || NUM_SG == 8u, "NUM_SG must be 4 or 8");
  constexpr uint TPTG = NUM_SG * 32u;
  constexpr uint PASS_STRIDE = NUM_SG * 4u; // 16 (1 full BN=16 tile/pass) or 32
  constexpr uint NUM_PASSES = 64u / PASS_STRIDE;

  const uint slots = p.top_k + 1u;
  const uint b = tg.y / slots;
  const uint slot = tg.y - b * slots;
  const uint fg = tg.x;
  const uint tg_row0 = fg * 64u;
  if (b >= p.rows || slot > p.top_k || tg_row0 >= p.f) {
    return;
  }

  uint exp_id = 0u;
  if (slot < p.top_k) {
    exp_id = route_ids[ulong(b) * p.top_k + slot];
    if (exp_id >= p.num_experts) {
      if (tid < 64u) {
        mid_f32[ulong(tg.y) * p.f + ulong(tg_row0) + tid] = 0.0f;
      }
      return;
    }
  }

  const bool is_shared_q8 = (slot == p.top_k && p.shared_tiled == 3u);
  if (!is_shared_q8) {
    if (slot == p.top_k && p.shared_tiled == 2u) {
      constexpr uint kOtherCb = (Codebook == 0u) ? 1u : 0u;
      moe9_init_miv_lut2<kOtherCb>(lut2, tid, TPTG);
    } else {
      moe9_init_miv_lut2<Codebook>(lut2, tid, TPTG);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint g_sub = lane >> 2u; // 0..7 (8 groups = 512 K-elems/iter)
  const uint k_l = lane & 3u;    // 0..3 (16 elems/lane)
  const uint groups = p.h >> 6u;
  const uint padded_f = (p.f + 15u) & ~15u;
  device const bfloat *x_row = norm + ulong(b) * p.h;

  // Hoist branch selection outside pass loop and use 2x2 unroll-disabled row
  // pairs on routed + scalar-row loop on shared so all 4 kernels stay <= 68 GPR
  // (below v2's 68 GPR!) with 0 B spill and 0 AIR allocas.
  if (slot < p.top_k) {
    const uint r_groups = p.routed_padded_k >> 6u;
    const uint tiles_f = padded_f >> 4u;
    const ulong exp_ms_base = ulong(exp_id) * ulong(r_groups);
    const ulong n_r4 = ulong(padded_f >> 2u);
    if constexpr (Colocated) {
      (void)routed_uc;
      (void)routed_ums;
      #pragma clang loop unroll(disable)
      for (uint pass = 0u; pass < NUM_PASSES; ++pass) {
        const uint local_row0 = pass * PASS_STRIDE + sg * 4u;
        const uint row_sg = tg_row0 + local_row0;
        const uint tile_n = row_sg >> 4u;
        const uint rn0 = row_sg & 15u;
        const ulong tile_base =
            (ulong(exp_id) * ulong(tiles_f) + ulong(tile_n)) * ulong(r_groups);
        const ulong r4_sg = ulong(row_sg >> 2u);
        float4 ag = float4(0.0f);
        float4 au = float4(0.0f);
        for (uint g = 0u; g < groups; g += 8u) {
          const uint cur_g = g + g_sub;
          if (cur_g < groups) {
            device const bfloat4 *xb4 =
                reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
            const bfloat4 b0 = xb4[0u + k_l];
            const bfloat4 b1 = xb4[4u + k_l];
            const bfloat4 b2 = xb4[8u + k_l];
            const bfloat4 b3 = xb4[12u + k_l];
            device const uchar *gc_t = routed_gc + (tile_base + ulong(cur_g)) * 1024ul;
            device const uchar *uc_t = gc_t + 512ul;
            device const uint *ms_p =
                routed_gms + ((exp_ms_base + ulong(cur_g)) * n_r4 + r4_sg) * 8ul;
            #pragma clang loop unroll(disable)
            for (uint half_i = 0u; half_i < 2u; ++half_i) {
              const uint r = half_i * 2u;
              moe9_v3_accum2_mivfp4_bf4_pi64_pair(
                  gc_t, uc_t, rn0 + r, k_l,
                  *reinterpret_cast<device const uint2 *>(ms_p + r),
                  *reinterpret_cast<device const uint2 *>(ms_p + 4u + r),
                  b0, b1, b2, b3, lut2, half_i, ag, au);
            }
          }
        }
        const float4 out0 = moe9_v3_swiglu_reduce4(ag, au);
        if (lane == 0u) {
          tg_mid4[local_row0 >> 2u] = out0;
        }
      }
    } else {
      #pragma clang loop unroll(disable)
      for (uint pass = 0u; pass < NUM_PASSES; ++pass) {
        const uint local_row0 = pass * PASS_STRIDE + sg * 4u;
        const uint row_sg = tg_row0 + local_row0;
        const uint tile_n = row_sg >> 4u;
        const uint rn0 = row_sg & 15u;
        const ulong tile_base =
            (ulong(exp_id) * ulong(tiles_f) + ulong(tile_n)) * ulong(r_groups);
        float4 ag = float4(0.0f);
        float4 au = float4(0.0f);
        for (uint g = 0u; g < groups; g += 8u) {
          const uint cur_g = g + g_sub;
          if (cur_g < groups) {
            device const bfloat4 *xb4 =
                reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
            const bfloat4 b0 = xb4[0u + k_l];
            const bfloat4 b1 = xb4[4u + k_l];
            const bfloat4 b2 = xb4[8u + k_l];
            const bfloat4 b3 = xb4[12u + k_l];
            const ulong idx = tile_base + ulong(cur_g);
            const ulong ms_off =
                (exp_ms_base + ulong(cur_g)) * ulong(padded_f) + ulong(row_sg);
            device const uchar *gc_t = routed_gc + idx * 512ul;
            device const uchar *uc_t = routed_uc + idx * 512ul;
            #pragma clang loop unroll(disable)
            for (uint half_i = 0u; half_i < 2u; ++half_i) {
              const uint r = half_i * 2u;
              moe9_v3_accum2_mivfp4_bf4_pi64_pair(
                  gc_t, uc_t, rn0 + r, k_l,
                  *reinterpret_cast<device const uint2 *>(routed_gms + ms_off + r),
                  *reinterpret_cast<device const uint2 *>(routed_ums + ms_off + r),
                  b0, b1, b2, b3, lut2, half_i, ag, au);
            }
          }
        }
        const float4 out0 = moe9_v3_swiglu_reduce4(ag, au);
        if (lane == 0u) {
          tg_mid4[local_row0 >> 2u] = out0;
        }
      }
    }
  } else {
    threadgroup float *tg_mid_s = reinterpret_cast<threadgroup float *>(tg_mid4);
    const uint s_groups = p.shared_padded_k >> 6u;
    const ulong s_stride = ulong(p.shared_padded_k >> 1u);
    #pragma clang loop unroll(disable)
    for (uint pass = 0u; pass < NUM_PASSES; ++pass) {
      const uint local_row0 = pass * PASS_STRIDE + sg * 4u;
      const uint row_sg = tg_row0 + local_row0;
      const uint tile_n = row_sg >> 4u;
      const uint rn0 = row_sg & 15u;
      const ulong tile_base = ulong(tile_n) * ulong(s_groups);
      #pragma clang loop unroll(disable)
      for (uint r = 0u; r < 4u; ++r) {
        const uint row_r = row_sg + r;
        float ag_r = 0.0f;
        float au_r = 0.0f;
        if (is_shared_q8) {
          for (uint g = 0u; g < groups; g += 8u) {
            const uint cur_g = g + g_sub;
            if (cur_g < groups) {
              device const bfloat4 *xb4 =
                  reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
              const bfloat4 b0 = xb4[0u + k_l];
              const bfloat4 b1 = xb4[4u + k_l];
              const bfloat4 b2 = xb4[8u + k_l];
              const bfloat4 b3 = xb4[12u + k_l];
              const float4 xs = (float4(b0) + float4(b1)) + (float4(b2) + float4(b3));
              const float lsum16 = (xs.x + xs.y) + (xs.z + xs.w);
              const ulong idx = tile_base + ulong(cur_g);
              const ulong sb_off = ulong(cur_g) * ulong(padded_f) + ulong(row_r);
              ag_r = moe9_v3_q8_dot16_bf4_pi64(
                  shared_gc + idx * 1024ul + ulong(rn0 + r) * 64ul, k_l,
                  shared_gms[sb_off], b0, b1, b2, b3, lsum16, ag_r);
              au_r = moe9_v3_q8_dot16_bf4_pi64(
                  shared_uc + idx * 1024ul + ulong(rn0 + r) * 64ul, k_l,
                  shared_ums[sb_off], b0, b1, b2, b3, lsum16, au_r);
            }
          }
        } else if (p.shared_tiled == 1u || p.shared_tiled == 2u) {
          for (uint g = 0u; g < groups; g += 8u) {
            const uint cur_g = g + g_sub;
            if (cur_g < groups) {
              device const bfloat4 *xb4 =
                  reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
              const bfloat4 b0 = xb4[0u + k_l];
              const bfloat4 b1 = xb4[4u + k_l];
              const bfloat4 b2 = xb4[8u + k_l];
              const bfloat4 b3 = xb4[12u + k_l];
              const ulong idx = tile_base + ulong(cur_g);
              const ulong ms_off = ulong(cur_g) * ulong(padded_f) + ulong(row_r);
              const uint gp = shared_gms[ms_off];
              const uint up = shared_ums[ms_off];
              ag_r = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                         moe9_mivfp4_dot16_bf4_lut_pi64(shared_gc + idx * 512ul + ulong(rn0 + r) * 32ul, k_l, gp, b0, b1, b2, b3, lut2), ag_r);
              au_r = fma(as_type<float>((up & 0xFFFFu) << 16u),
                         moe9_mivfp4_dot16_bf4_lut_pi64(shared_uc + idx * 512ul + ulong(rn0 + r) * 32ul, k_l, up, b0, b1, b2, b3, lut2), au_r);
            }
          }
        } else {
          for (uint g = 0u; g < groups; g += 8u) {
            const uint cur_g = g + g_sub;
            if (cur_g < groups) {
              device const bfloat4 *xb4 =
                  reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
              const bfloat4 b0 = xb4[k_l * 4u + 0u];
              const bfloat4 b1 = xb4[k_l * 4u + 1u];
              const bfloat4 b2 = xb4[k_l * 4u + 2u];
              const bfloat4 b3 = xb4[k_l * 4u + 3u];
              const ulong rr = ulong(row_r);
              const uint gp = shared_gms[rr * ulong(s_groups) + cur_g];
              const uint up = shared_ums[rr * ulong(s_groups) + cur_g];
              const ulong g_off = ulong(cur_g) * 32ul;
              ag_r = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                         moe9_mivfp4_dot16_bf4_lut_linear(shared_gc + rr * s_stride + g_off, k_l, gp, b0, b1, b2, b3, lut2), ag_r);
              au_r = fma(as_type<float>((up & 0xFFFFu) << 16u),
                         moe9_mivfp4_dot16_bf4_lut_linear(shared_uc + rr * s_stride + g_off, k_l, up, b0, b1, b2, b3, lut2), au_r);
            }
          }
        }
        const float out_r = float(bfloat(
            nax_silu_f32(float(bfloat(simd_sum(ag_r)))) * float(bfloat(simd_sum(au_r)))));
        if (lane == 0u) {
          tg_mid_s[local_row0 + r] = out_r;
        }
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const bool do_fwht =
        (slot < p.top_k) ? ((p.flags & 4u) != 0u) : ((p.flags & 8u) != 0u);
    const uint k4 = lane & 3u;
    float4 x0 = tg_mid4[0u + k4];
    float4 x1 = tg_mid4[4u + k4];
    float4 x2 = tg_mid4[8u + k4];
    float4 x3 = tg_mid4[12u + k4];
    if (do_fwht) {
      omlx_m5_fwht64_sub4_pi64_noscale(x0, x1, x2, x3, lane);
      x0 *= 0.125f;
      x1 *= 0.125f;
      x2 *= 0.125f;
      x3 *= 0.125f;
    }
    if (lane < 4u) {
      device float4 *dst4 = reinterpret_cast<device float4 *>(
          mid_f32 + ulong(tg.y) * p.f + ulong(tg_row0));
      dst4[0u + lane] = x0;
      dst4[4u + lane] = x1;
      dst4[8u + lane] = x2;
      dst4[12u + lane] = x3;
    }
  }
}

__attribute__((always_inline)) inline float4 moe9_v3_down4_mivfp4_lut_pi64(
    device const uchar *dc_t,
    uint rn,
    uint k_l,
    uint4 ms4,
    float4 x0, float4 x1, float4 x2, float4 x3,
    threadgroup const half2 *lut2) {
  return float4(
      as_type<float>((ms4.x & 0xFFFFu) << 16u) *
          moe9_mivfp4_dot16_f32_lut_pi64(dc_t + ulong(rn + 0u) * 32ul, k_l, ms4.x, x0, x1, x2, x3, lut2),
      as_type<float>((ms4.y & 0xFFFFu) << 16u) *
          moe9_mivfp4_dot16_f32_lut_pi64(dc_t + ulong(rn + 1u) * 32ul, k_l, ms4.y, x0, x1, x2, x3, lut2),
      as_type<float>((ms4.z & 0xFFFFu) << 16u) *
          moe9_mivfp4_dot16_f32_lut_pi64(dc_t + ulong(rn + 2u) * 32ul, k_l, ms4.z, x0, x1, x2, x3, lut2),
      as_type<float>((ms4.w & 0xFFFFu) << 16u) *
          moe9_mivfp4_dot16_f32_lut_pi64(dc_t + ulong(rn + 3u) * 32ul, k_l, ms4.w, x0, x1, x2, x3, lut2));
}

template <uint Codebook>
__attribute__((always_inline)) inline float4 moe9_v3_down4_eval_slot(
    bool is_routed,
    uint exp_id,
    uint cur_g,
    uint tile_n,
    uint rn_sg,
    uint row_sg,
    uint k_l,
    constant Moe9GemmBtParams &p,
    float4 x0, float4 x1, float4 x2, float4 x3,
    device const uchar *routed_dc,
    device const uint *routed_dms,
    device const uchar *shared_dc,
    device const uint *shared_dms,
    threadgroup const half2 *lut2) {
  const uint padded_h = (p.h + 15u) & ~15u;

  if (is_routed || p.shared_tiled == 1u) {
    const ulong rg = ulong(p.routed_padded_k >> 6u);
    const ulong sg_g = ulong(p.shared_padded_k >> 6u);
    const ulong idx = is_routed
        ? ((ulong(exp_id) * ulong(padded_h >> 4u) + ulong(tile_n)) * rg +
           ulong(cur_g))
        : (ulong(tile_n) * sg_g + ulong(cur_g));
    const ulong ms_off = is_routed
        ? ((ulong(exp_id) * rg + ulong(cur_g)) * ulong(padded_h) +
           ulong(row_sg))
        : (ulong(cur_g) * ulong(padded_h) + ulong(row_sg));
    device const uchar *dc_t =
        (is_routed ? routed_dc : shared_dc) + idx * 512ul;
    device const uint *dms_ptr =
        (is_routed ? routed_dms : shared_dms) + ms_off;
    return moe9_v3_down4_mivfp4_lut_pi64(
        dc_t, rn_sg, k_l, *reinterpret_cast<device const uint4 *>(dms_ptr), x0,
        x1, x2, x3, lut2);
  }
  float4 res = float4(0.0f);
  const ulong sg_g = ulong(p.shared_padded_k >> 6u);
  const ulong idx = ulong(tile_n) * sg_g + ulong(cur_g);
  const ulong sb_off = ulong(cur_g) * ulong(padded_h) + ulong(row_sg);
  if (p.shared_tiled == 3u) {
    const float4 xs = (x0 + x1) + (x2 + x3);
    const float lsum16 = (xs.x + xs.y) + (xs.z + xs.w);
    device const uchar *dc_t = shared_dc + idx * 1024ul;
    device const uint *sb_p = shared_dms + sb_off;
    #pragma clang loop unroll(disable)
    for (uint r = 0u; r < 4u; ++r) {
      moe9_v3_set_lane(res, r, moe9_q8_dot16_f32_pi64(
          dc_t + ulong(rn_sg + r) * 64ul, k_l, sb_p[r], x0, x1, x2, x3, lsum16, 0.0f));
    }
    return res;
  }
  constexpr uint kOtherCb = (Codebook == 0u) ? 1u : 0u;
  device const uchar *dc_t = shared_dc + idx * 512ul;
  device const uint *ms_p = shared_dms + sb_off;
  #pragma clang loop unroll(disable)
  for (uint r = 0u; r < 4u; ++r) {
    const uint m = ms_p[r];
    moe9_v3_set_lane(res, r, as_type<float>((m & 0xFFFFu) << 16u) *
        moe9_mivfp4_dot16_f32_other_pi64<kOtherCb>(
            dc_t + ulong(rn_sg + r) * 32ul, k_l, m, x0, x1, x2, x3));
  }
  return res;
}

__attribute__((always_inline)) inline void moe9_v3_commit_slot_tg(
    uint sl,
    uint sg,
    uint top_k,
    uint num_experts,
    bool qwen4_round,
    float4 acc,
    threadgroup const uint (&tg_exp)[12],
    threadgroup const float (&tg_score)[12],
    threadgroup float4 (&tg_routed)[4],
    threadgroup float4 (&tg_shared)[4]) {
  if (sl < top_k) {
    const float sc = tg_score[sl];
    if (tg_exp[sl] < num_experts && sc != 0.0f) {
      const float4 ev = qwen4_round
          ? float4(float(bfloat(acc.x)), float(bfloat(acc.y)),
                   float(bfloat(acc.z)), float(bfloat(acc.w)))
          : acc;
      tg_routed[sg] += float4(
          float(bfloat(ev.x * sc)), float(bfloat(ev.y * sc)),
          float(bfloat(ev.z * sc)), float(bfloat(ev.w * sc)));
    }
  } else {
    tg_shared[sg] = float4(
        float(bfloat(acc.x)), float(bfloat(acc.y)),
        float(bfloat(acc.z)), float(bfloat(acc.w)));
  }
}

// Zero-spill streaming BN=16 down_v3_bn16_bt:
// - 128 thr = 4 SGs x 4 rows = 16 rows/TG (160 TGs = exact 2.00 waves on 80c M5 Ultra!)
// - Only 1,328 B TG SRAM (per-SG lane-0 accumulators in 192 B SRAM -> 0 extra barriers,
//   unified loop for all groups>=1 -> <= 64 GPRs, 0 B spill, 0 AIR allocas!)
// - 98.2% active lanes on f=640 (groups=10, slots=11), 1 barrier total (2 for ADD_SQ).
// - All 4 SGs read the exact same 512 B NAX tile & mid block in lockstep!
// - PreRotatedMid=false (Stage-3b default paired with high-occupancy swiglu_v2_bt):
//   reads BF16 mid_bf16 directly and runs 1x inline quartet-local FWHT64 (4x fewer
//   mid reads & FWHTs than down_v2_r4 while keeping swiglu_v2's 880-TG occupancy!).
// - PreRotatedMid=true (opt-in swiglu_fwht_v3_bt): reads pre-rotated FP32 mid_f32.
template <uint Codebook, bool ADD_SQ, bool PreRotatedMid>
__attribute__((always_inline)) inline void moe9_mivfp4_down_v3_bn16_bt_impl(
    device const float *mid_f32,
    device const bfloat *mid_bf16,
    device const uint *route_ids,
    device const bfloat *route_scores,
    device const bfloat *shared_gate_buf,
    device const bfloat *norm_or_residual,
    device const uchar *routed_dc,
    device const uint *routed_dms,
    device const uchar *shared_dc,
    device const uint *shared_dms,
    device bfloat *out_buf,
    device atomic_uint *rms_sq_buf,
    threadgroup half2 (&lut2)[256],
    threadgroup uint (&tg_exp)[12],
    threadgroup float (&tg_score)[12],
    threadgroup float (&sg_scratch)[4],
    threadgroup float4 (&tg_routed)[4],
    threadgroup float4 (&tg_shared)[4],
    threadgroup float4 (&tg_cur)[4],
    constant Moe9GemmBtParams &p,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint TPTG = 128u;
  const uint b = tg.y;
  const uint tile_n = tg.x;
  const uint row_base = tile_n * 16u;
  if (b >= p.rows || row_base >= p.h) {
    return;
  }

  moe9_init_miv_lut2<Codebook>(lut2, tid, TPTG);
  if (tid < p.top_k) {
    const ulong r_idx = ulong(b) * p.top_k + tid;
    tg_exp[tid] = route_ids[r_idx];
    tg_score[tid] = float(route_scores[r_idx]);
  } else if (tid == p.top_k) {
    tg_exp[tid] = 0u;
    tg_score[tid] = 1.0f;
  }
  if (lane == 0u) {
    tg_routed[sg] = float4(0.0f);
    tg_shared[sg] = float4(0.0f);
    tg_cur[sg] = float4(0.0f);
  }
  if ((p.flags & 1u) != 0u) {
    const uint h4 = p.h >> 2u;
    device const bfloat4 *gw4 =
        reinterpret_cast<device const bfloat4 *>(shared_gate_buf);
    device const bfloat4 *xn4 =
        reinterpret_cast<device const bfloat4 *>(norm_or_residual + ulong(b) * p.h);
    float g_dot = 0.0f;
    for (uint i = tid; i < h4; i += TPTG) {
      g_dot += dot(float4(gw4[i]), float4(xn4[i]));
    }
    g_dot = simd_sum(g_dot);
    if (lane == 0u) {
      sg_scratch[sg] = g_dot;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint rn_sg = sg * 4u;
  const uint row_sg = row_base + rn_sg;
  const uint groups = p.f >> 6u;
  const uint step_q = min(groups, 8u);
  const uint q_id = lane >> 2u; // 0..7 (8 quartets within this SG)
  const uint k_l = lane & 3u;   // 0..3 (4 lanes per group)
  const uint total_tasks = (p.top_k + 1u) * groups;
  const bool routed_fwht = (p.flags & 4u) != 0u;
  const bool shared_fwht = (p.flags & 8u) != 0u;
  const bool any_fwht = routed_fwht || shared_fwht;
  const bool uniform_fwht = routed_fwht && shared_fwht;

  uint slot = 0u;
  uint cur_g = q_id;
  uint slot_lo = 0u;
  uint slot_end_task = groups;

  for (uint task_base = 0u; task_base < total_tasks; task_base += step_q) {
    const uint task = task_base + q_id;
    const bool active = (q_id < step_q) && (task < total_tasks);
    const bool is_routed = active && (slot < p.top_k);
    const uint exp_id = is_routed ? tg_exp[slot] : 0u;
    const bool work =
        (active && !is_routed) ||
        (is_routed && exp_id < p.num_experts && tg_score[slot] != 0.0f);

    float4 x0 = float4(0.0f), x1 = float4(0.0f), x2 = float4(0.0f), x3 = float4(0.0f);
    if (work) {
      if constexpr (PreRotatedMid) {
        (void)mid_bf16;
        device const float4 *xf4 = reinterpret_cast<device const float4 *>(
            mid_f32 + ulong(b * (p.top_k + 1u) + slot) * p.f + ulong(cur_g) * 64ul);
        x0 = xf4[0u + k_l];
        x1 = xf4[4u + k_l];
        x2 = xf4[8u + k_l];
        x3 = xf4[12u + k_l];
      } else {
        (void)mid_f32;
        device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(
            mid_bf16 + ulong(b * (p.top_k + 1u) + slot) * p.f + ulong(cur_g) * 64ul);
        x0 = float4(xb4[0u + k_l]);
        x1 = float4(xb4[4u + k_l]);
        x2 = float4(xb4[8u + k_l]);
        x3 = float4(xb4[12u + k_l]);
      }
    }
    if constexpr (!PreRotatedMid) {
      if (any_fwht) {
        omlx_m5_fwht64_sub4_pi64_noscale(x0, x1, x2, x3, lane);
        x0 *= 0.125f;
        x1 *= 0.125f;
        x2 *= 0.125f;
        x3 *= 0.125f;
        if (!uniform_fwht) {
          const bool do_fwht = is_routed ? routed_fwht : shared_fwht;
          if (work && !do_fwht) {
            device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(
                mid_bf16 + ulong(b * (p.top_k + 1u) + slot) * p.f +
                ulong(cur_g) * 64ul);
            x0 = float4(xb4[0u + k_l]);
            x1 = float4(xb4[4u + k_l]);
            x2 = float4(xb4[8u + k_l]);
            x3 = float4(xb4[12u + k_l]);
          }
        }
      }
    } else {
      (void)routed_fwht;
      (void)shared_fwht;
      (void)any_fwht;
      (void)uniform_fwht;
    }

    float4 a = float4(0.0f);
    if (work) {
      a = moe9_v3_down4_eval_slot<Codebook>(
          is_routed, exp_id, cur_g, tile_n, rn_sg, row_sg, k_l, p,
          x0, x1, x2, x3, routed_dc, routed_dms, shared_dc, shared_dms, lut2);
    }

    // Reduce within each 4-lane quartet first (2 constant XOR stages),
    // then reduce across the 8 quartets in this SG (3 constant XOR stages).
    a += simd_shuffle_xor(a, 1u);
    a += simd_shuffle_xor(a, 2u);
    if (task_base + step_q < slot_end_task) {
      a += simd_shuffle_xor(a, 4u);
      a += simd_shuffle_xor(a, 8u);
      a += simd_shuffle_xor(a, 16u);
      if (lane == 0u) {
        tg_cur[sg] += a;
      }
    } else {
      const bool in_lo = active && (slot == slot_lo);
      float4 v = in_lo ? a : float4(0.0f);
      v += simd_shuffle_xor(v, 4u);
      v += simd_shuffle_xor(v, 8u);
      v += simd_shuffle_xor(v, 16u);
      if (lane == 0u) {
        moe9_v3_commit_slot_tg(slot_lo, sg, p.top_k, p.num_experts,
                               (p.flags & 16u) != 0u, tg_cur[sg] + v, tg_exp,
                               tg_score, tg_routed, tg_shared);
      }

      a = (!in_lo && active) ? a : float4(0.0f);
      a += simd_shuffle_xor(a, 4u);
      a += simd_shuffle_xor(a, 8u);
      a += simd_shuffle_xor(a, 16u);
      if (lane == 0u) {
        tg_cur[sg] = a;
      }
      ++slot_lo;
      slot_end_task += groups;
    }

    if (q_id < step_q) {
      cur_g += step_q;
      if (cur_g >= groups) {
        cur_g -= groups;
        ++slot;
      }
    }
  }

  if (lane == 0u) {
    float sg_sq = 0.0f;
    if (row_sg < p.h) {
      const float gate_logit = ((p.flags & 1u) != 0u)
          ? float(bfloat((sg_scratch[0] + sg_scratch[1]) +
                         (sg_scratch[2] + sg_scratch[3])))
          : float(shared_gate_buf[b]);
      const float raw_scale = 1.0f / (1.0f + exp(-gate_logit));
      const bool qwen4_round = (p.flags & 16u) != 0u;
      const float sh_sc = qwen4_round ? float(bfloat(raw_scale)) : raw_scale;
      const float4 routed_sum = tg_routed[sg];
      const float4 shared_val = tg_shared[sg];
      const ulong row_off = ulong(b) * p.h + row_sg;
      device bfloat *dst = out_buf + row_off;
      #pragma clang loop unroll(disable)
      for (uint r = 0u; r < 4u; ++r) {
        const float rv = (r == 0u) ? routed_sum.x : ((r == 1u) ? routed_sum.y : ((r == 2u) ? routed_sum.z : routed_sum.w));
        const float sv = (r == 0u) ? shared_val.x : ((r == 1u) ? shared_val.y : ((r == 2u) ? shared_val.z : shared_val.w));
        const float d_r = float(bfloat(rv)) +
            (qwen4_round ? float(bfloat(sh_sc * sv)) : (sh_sc * sv));
        if constexpr (ADD_SQ) {
          const bfloat h_new = bfloat(float(dst[r]) + float(bfloat(d_r)));
          dst[r] = h_new;
          const float hf = float(h_new);
          sg_sq = fma(hf, hf, sg_sq);
        } else {
          (void)rms_sq_buf;
          if ((p.flags & 2u) != 0u) {
            dst[r] = bfloat(float(norm_or_residual[row_off + r]) + d_r);
          } else {
            dst[r] = bfloat(d_r);
          }
        }
      }
    }
    if constexpr (ADD_SQ) {
      tg_cur[sg].x = sg_sq;
    }
  }
  if constexpr (ADD_SQ) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      const float tg_sq =
          (tg_cur[0].x + tg_cur[1].x) + (tg_cur[2].x + tg_cur[3].x);
      omlx_m5_rms_sq_atomic_add(rms_sq_buf, (p.flags >> 8u) * 8u + b, tg_sq);
    }
  }
}

#define OMLX_M5_MOE9_MIVFP4_V3_SWIGLU_INSTANTIATE(PREFIX, CB, COLOC, NSG)        \
  [[max_total_threads_per_threadgroup((NSG) * 32u)]]                             \
  kernel void omlx_m5_moe9_##PREFIX##_swiglu_fwht_v3_bt(                         \
      device const bfloat *norm [[buffer(0)]],                                   \
      device const uint *route_ids [[buffer(1)]],                                \
      device const uchar *routed_gc [[buffer(2)]],                               \
      device const uint *routed_gms [[buffer(3)]],                               \
      device const uchar *routed_uc [[buffer(4)]],                               \
      device const uint *routed_ums [[buffer(5)]],                               \
      device const uchar *shared_gc [[buffer(6)]],                               \
      device const uint *shared_gms [[buffer(7)]],                               \
      device const uchar *shared_uc [[buffer(8)]],                               \
      device const uint *shared_ums [[buffer(9)]],                               \
      device float *mid_f32 [[buffer(10)]],                                      \
      constant Moe9GemmBtParams &p [[buffer(11)]],                               \
      uint tid [[thread_index_in_threadgroup]],                                  \
      uint lane [[thread_index_in_simdgroup]],                                   \
      uint sg [[simdgroup_index_in_threadgroup]],                                \
      uint3 tg [[threadgroup_position_in_grid]]) {                               \
    threadgroup half2 lut2[256];                                                 \
    threadgroup float4 tg_mid4[16];                                              \
    moe9_mivfp4_swiglu_fwht_v3_bt_impl<CB, COLOC, NSG>(                          \
        norm, route_ids, routed_gc, routed_gms, routed_uc, routed_ums,           \
        shared_gc, shared_gms, shared_uc, shared_ums, mid_f32, lut2, tg_mid4, p, \
        tid, lane, sg, tg);                                                      \
  }

#define OMLX_M5_MOE9_MIVFP4_V3_DOWN_INSTANTIATE(PREFIX, CB)                      \
  [[max_total_threads_per_threadgroup(128)]]                                     \
  kernel void omlx_m5_moe9_##PREFIX##_pretiled_down_v3_bn16_bt(                  \
      device const float *mid_f32 [[buffer(0)]],                                 \
      device const uint *route_ids [[buffer(1)]],                                \
      device const bfloat *route_scores [[buffer(2)]],                           \
      device const bfloat *shared_gate_buf [[buffer(3)]],                        \
      device const bfloat *norm_or_residual [[buffer(4)]],                       \
      device const uchar *routed_dc [[buffer(5)]],                               \
      device const uint *routed_dms [[buffer(6)]],                               \
      device const uchar *shared_dc [[buffer(7)]],                               \
      device const uint *shared_dms [[buffer(8)]],                               \
      device bfloat *delta_out [[buffer(9)]],                                    \
      constant Moe9GemmBtParams &p [[buffer(10)]],                               \
      uint tid [[thread_index_in_threadgroup]],                                  \
      uint lane [[thread_index_in_simdgroup]],                                   \
      uint sg [[simdgroup_index_in_threadgroup]],                                \
      uint3 tg [[threadgroup_position_in_grid]]) {                               \
    threadgroup half2 lut2[256];                                                 \
    threadgroup uint tg_exp[12];                                                 \
    threadgroup float tg_score[12];                                              \
    threadgroup float sg_scratch[4];                                             \
    threadgroup float4 tg_routed[4];                                             \
    threadgroup float4 tg_shared[4];                                             \
    threadgroup float4 tg_cur[4];                                                \
    moe9_mivfp4_down_v3_bn16_bt_impl<CB, false, true>(                           \
        mid_f32, nullptr, route_ids, route_scores, shared_gate_buf,              \
        norm_or_residual, routed_dc, routed_dms, shared_dc, shared_dms,          \
        delta_out, nullptr, lut2, tg_exp, tg_score, sg_scratch, tg_routed,       \
        tg_shared, tg_cur, p, tid, lane, sg, tg);                                \
  }                                                                              \
  [[max_total_threads_per_threadgroup(128)]]                                     \
  kernel void omlx_m5_moe9_##PREFIX##_pretiled_down_v3_bn16_add_sq_bt(           \
      device const float *mid_f32 [[buffer(0)]],                                 \
      device const uint *route_ids [[buffer(1)]],                                \
      device const bfloat *route_scores [[buffer(2)]],                           \
      device const bfloat *shared_gate_buf [[buffer(3)]],                        \
      device const bfloat *norm_in [[buffer(4)]],                                \
      device const uchar *routed_dc [[buffer(5)]],                               \
      device const uint *routed_dms [[buffer(6)]],                               \
      device const uchar *shared_dc [[buffer(7)]],                               \
      device const uint *shared_dms [[buffer(8)]],                               \
      device bfloat *hidden_inout [[buffer(9)]],                                 \
      device atomic_uint *rms_sq_buf [[buffer(10)]],                             \
      constant Moe9GemmBtParams &p [[buffer(11)]],                               \
      uint tid [[thread_index_in_threadgroup]],                                  \
      uint lane [[thread_index_in_simdgroup]],                                   \
      uint sg [[simdgroup_index_in_threadgroup]],                                \
      uint3 tg [[threadgroup_position_in_grid]]) {                               \
    threadgroup half2 lut2[256];                                                 \
    threadgroup uint tg_exp[12];                                                 \
    threadgroup float tg_score[12];                                              \
    threadgroup float sg_scratch[4];                                             \
    threadgroup float4 tg_routed[4];                                             \
    threadgroup float4 tg_shared[4];                                             \
    threadgroup float4 tg_cur[4];                                                \
    moe9_mivfp4_down_v3_bn16_bt_impl<CB, true, true>(                            \
        mid_f32, nullptr, route_ids, route_scores, shared_gate_buf, norm_in,     \
        routed_dc, routed_dms, shared_dc, shared_dms, hidden_inout, rms_sq_buf,  \
        lut2, tg_exp, tg_score, sg_scratch, tg_routed, tg_shared, tg_cur, p,     \
        tid, lane, sg, tg);                                                      \
  }                                                                              \
  [[max_total_threads_per_threadgroup(128)]]                                     \
  kernel void omlx_m5_moe9_##PREFIX##_pretiled_down_v3_bn16_bf16mid_bt(          \
      device const bfloat *mid_bf16 [[buffer(0)]],                               \
      device const uint *route_ids [[buffer(1)]],                                \
      device const bfloat *route_scores [[buffer(2)]],                           \
      device const bfloat *shared_gate_buf [[buffer(3)]],                        \
      device const bfloat *norm_or_residual [[buffer(4)]],                       \
      device const uchar *routed_dc [[buffer(5)]],                               \
      device const uint *routed_dms [[buffer(6)]],                               \
      device const uchar *shared_dc [[buffer(7)]],                               \
      device const uint *shared_dms [[buffer(8)]],                               \
      device bfloat *delta_out [[buffer(9)]],                                    \
      constant Moe9GemmBtParams &p [[buffer(10)]],                               \
      uint tid [[thread_index_in_threadgroup]],                                  \
      uint lane [[thread_index_in_simdgroup]],                                   \
      uint sg [[simdgroup_index_in_threadgroup]],                                \
      uint3 tg [[threadgroup_position_in_grid]]) {                               \
    threadgroup half2 lut2[256];                                                 \
    threadgroup uint tg_exp[12];                                                 \
    threadgroup float tg_score[12];                                              \
    threadgroup float sg_scratch[4];                                             \
    threadgroup float4 tg_routed[4];                                             \
    threadgroup float4 tg_shared[4];                                             \
    threadgroup float4 tg_cur[4];                                                \
    moe9_mivfp4_down_v3_bn16_bt_impl<CB, false, false>(                          \
        nullptr, mid_bf16, route_ids, route_scores, shared_gate_buf,             \
        norm_or_residual, routed_dc, routed_dms, shared_dc, shared_dms,          \
        delta_out, nullptr, lut2, tg_exp, tg_score, sg_scratch, tg_routed,       \
        tg_shared, tg_cur, p, tid, lane, sg, tg);                                \
  }                                                                              \
  [[max_total_threads_per_threadgroup(128)]]                                     \
  kernel void omlx_m5_moe9_##PREFIX##_pretiled_down_v3_bn16_bf16mid_add_sq_bt(   \
      device const bfloat *mid_bf16 [[buffer(0)]],                               \
      device const uint *route_ids [[buffer(1)]],                                \
      device const bfloat *route_scores [[buffer(2)]],                           \
      device const bfloat *shared_gate_buf [[buffer(3)]],                        \
      device const bfloat *norm_in [[buffer(4)]],                                \
      device const uchar *routed_dc [[buffer(5)]],                               \
      device const uint *routed_dms [[buffer(6)]],                               \
      device const uchar *shared_dc [[buffer(7)]],                               \
      device const uint *shared_dms [[buffer(8)]],                               \
      device bfloat *hidden_inout [[buffer(9)]],                                 \
      device atomic_uint *rms_sq_buf [[buffer(10)]],                             \
      constant Moe9GemmBtParams &p [[buffer(11)]],                               \
      uint tid [[thread_index_in_threadgroup]],                                  \
      uint lane [[thread_index_in_simdgroup]],                                   \
      uint sg [[simdgroup_index_in_threadgroup]],                                \
      uint3 tg [[threadgroup_position_in_grid]]) {                               \
    threadgroup half2 lut2[256];                                                 \
    threadgroup uint tg_exp[12];                                                 \
    threadgroup float tg_score[12];                                              \
    threadgroup float sg_scratch[4];                                             \
    threadgroup float4 tg_routed[4];                                             \
    threadgroup float4 tg_shared[4];                                             \
    threadgroup float4 tg_cur[4];                                                \
    moe9_mivfp4_down_v3_bn16_bt_impl<CB, true, false>(                           \
        nullptr, mid_bf16, route_ids, route_scores, shared_gate_buf, norm_in,    \
        routed_dc, routed_dms, shared_dc, shared_dms, hidden_inout, rms_sq_buf,  \
        lut2, tg_exp, tg_score, sg_scratch, tg_routed, tg_shared, tg_cur, p,     \
        tid, lane, sg, tg);                                                      \
  }

OMLX_M5_MOE9_MIVFP4_V3_SWIGLU_INSTANTIATE(mivfp4_gauss_coloc, 1u, true, 4u)
OMLX_M5_MOE9_MIVFP4_V3_SWIGLU_INSTANTIATE(mivfp4_gauss_pretiled, 1u, false, 4u)
OMLX_M5_MOE9_MIVFP4_V3_SWIGLU_INSTANTIATE(mivfp4_e2m1_coloc, 0u, true, 4u)
OMLX_M5_MOE9_MIVFP4_V3_SWIGLU_INSTANTIATE(mivfp4_e2m1_pretiled, 0u, false, 4u)
OMLX_M5_MOE9_MIVFP4_V3_DOWN_INSTANTIATE(mivfp4_gauss, 1u)
OMLX_M5_MOE9_MIVFP4_V3_DOWN_INSTANTIATE(mivfp4_e2m1, 0u)
#undef OMLX_M5_MOE9_MIVFP4_V3_SWIGLU_INSTANTIATE
#undef OMLX_M5_MOE9_MIVFP4_V3_DOWN_INSTANTIATE

// ============================================================================
// Fused Qwen4 Router + Softmax Top-K + Concurrent Shared Gate (B=1..8, 1 disp!)
// Replaces 3 dispatches (linear(moe_router) + 1-TG qwen4_router + 1-TG shared_gate)
// with 1 high-occupancy 65-TG x 128-thread dispatch (bit-exact qwen4_route_row).
// ============================================================================

struct Moe9RouterQwen4BtParams {
  uint h;                  // word 0
  uint router_padded_k;    // word 1
  uint router_group_size;  // word 2 (bit 31: lane_v2 for pretiled Q8)
  uint router_mode;        // word 3: 0=direct_bf16, 1=pretiled_q8, 2=untiled_q8
  uint sgate_padded_k;     // word 4
  uint sgate_group_size;   // word 5 (bit 31: lane_v2 for pretiled Q8)
  uint sgate_padded_n;     // word 6
  uint sgate_mode;         // word 7: 0=none, 1=direct_bf16, 2=pretiled_q8, 3=untiled_q8
  uint num_experts;        // word 8 (even, <= 512)
  uint top_k;              // word 9 (1..16)
  uint norm_topk_prob;     // word 10 (0 or 1)
  uint router_padded_n;    // word 11 (for pretiled Q8 sb stride)
  uint moe_slot;           // word 12
  uint rows;               // word 13 (dynamic token patch word)
};

inline void moe9_qwen4_route_from_atomic_u32(
    device atomic_uint *logits_u32,
    device atomic_uint *ids,
    device bfloat *weights,
    uint num_experts,
    uint top_k,
    uint norm_topk_prob,
    uint lane) {
  // Zero-stack bit-exact qwen4_route_row: 16 loads, 16 exp()s, 0 B spill!
  float values[16];
  float hi = -INFINITY;
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 16u; ++j) {
    const uint id = j * 32u + lane;
    if (id < num_experts) {
      const uint u = atomic_load_explicit(&logits_u32[id >> 1u], memory_order_relaxed);
      const ushort raw = (id & 1u) == 0u ? ushort(u & 0xFFFFu) : ushort(u >> 16u);
      values[j] = float(as_type<bfloat>(raw));
    } else {
      values[j] = -INFINITY;
    }
    hi = max(hi, values[j]);
  }
  hi = simd_max(hi);
  float total = 0.0f;
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 16u; ++j) {
    values[j] = exp(values[j] - hi);
    total += values[j];
  }
  total = simd_sum(total);
  uint4 pk0 = uint4(0u), pk1 = uint4(0u), pk2 = uint4(0u), pk3 = uint4(0u);
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 16u; ++j) {
    const uint id = j * 32u + lane;
    const uint bf = uint(as_type<ushort>(bfloat(values[j] / total)));
    const uint pv = id < num_experts ? ((bf << 16u) | (id + 1u)) : 0u;
    if (j == 0u) pk0.x = pv;
    else if (j == 1u) pk0.y = pv;
    else if (j == 2u) pk0.z = pv;
    else if (j == 3u) pk0.w = pv;
    else if (j == 4u) pk1.x = pv;
    else if (j == 5u) pk1.y = pv;
    else if (j == 6u) pk1.z = pv;
    else if (j == 7u) pk1.w = pv;
    else if (j == 8u) pk2.x = pv;
    else if (j == 9u) pk2.y = pv;
    else if (j == 10u) pk2.z = pv;
    else if (j == 11u) pk2.w = pv;
    else if (j == 12u) pk3.x = pv;
    else if (j == 13u) pk3.y = pv;
    else if (j == 14u) pk3.z = pv;
    else pk3.w = pv;
  }
  float den = 0.0f;
  for (uint k = 0u; k < top_k; ++k) {
    const uint4 m = max(max(pk0, pk1), max(pk2, pk3));
    const uint win = simd_max(max(max(m.x, m.y), max(m.z, m.w)));
    const uint id = (win & 65535u) - 1u;
    if ((id & 31u) == lane) {
      const uint s = id >> 5u;
      if (s == 0u) pk0.x = 0u;
      else if (s == 1u) pk0.y = 0u;
      else if (s == 2u) pk0.z = 0u;
      else if (s == 3u) pk0.w = 0u;
      else if (s == 4u) pk1.x = 0u;
      else if (s == 5u) pk1.y = 0u;
      else if (s == 6u) pk1.z = 0u;
      else if (s == 7u) pk1.w = 0u;
      else if (s == 8u) pk2.x = 0u;
      else if (s == 9u) pk2.y = 0u;
      else if (s == 10u) pk2.z = 0u;
      else if (s == 11u) pk2.w = 0u;
      else if (s == 12u) pk3.x = 0u;
      else if (s == 13u) pk3.y = 0u;
      else if (s == 14u) pk3.z = 0u;
      else pk3.w = 0u;
    }
    const bfloat sel_bf = as_type<bfloat>(ushort(win >> 16u));
    den += float(sel_bf);
    if (lane == 0u) {
      const uint dest = top_k - 1u - k;
      atomic_store_explicit(&ids[dest], id, memory_order_relaxed);
      weights[dest] = sel_bf;
    }
  }
  if (norm_topk_prob != 0u && lane == 0u) {
    const float den_bf = float(bfloat(den));
    for (uint k = 0u; k < top_k; ++k) {
      weights[k] = bfloat(float(weights[k]) / den_bf);
    }
  }
}

// ============================================================================
// Stage-4 P5d: Zero-CPU-Sync GPU MoE Unique-Expert Schedule Builder (SG 0 only)
// Layout at dedup_u32 (byte offset 512 in ws.router_done, i.e., ws.dedup_table):
//   Header  (uint4 at word 0..3):  { unique_count, rows, top_k, 0 }
//   Entry u (uint4 at word 4+4*u): { exp_id, tok_mask, slots_packed, 0 }
//     - Entry 0: shared expert (exp_id = 0xFFFFFFFFu, tok_mask = (1<<rows)-1,
//                nibble b of slots_packed = top_k).
//     - Entries 1..unique_count-1: deduplicated routed experts (exp_id < E,
//                tok_mask = bitmask of tokens b in 0..rows-1,
//                nibble b of slots_packed = slot_for_tok[b] in 0..top_k-1).
// Single 2 KiB tg_scratch[512] partition (1 base pointer -> 0 extra GPRs!):
//   [0..127]   = tg_exp_map (512 uchar bytes)
//   [128..223] = tg_rids[96]
//   [224..319] = tg_u_exp[96]
//   [320..415] = tg_u_mask[96]
//   [416..511] = tg_u_slots[96]
// Uses ONLY simdgroup_barrier (safe when SGs 1..3 have already exited!).
// ============================================================================
__attribute__((always_inline)) inline void moe9_build_dedup_table_sg0(
    device atomic_uint *route_ids_u32,
    device atomic_uint *dedup_u32,
    threadgroup uint *tg_scratch,
    uint rows,
    uint top_k,
    uint num_experts,
    uint lane) {
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 4u; ++i) {
    tg_scratch[i * 32u + lane] = 0xFFFFFFFFu;
  }
  const uint total_slots = rows * top_k;
  for (uint i = lane; i < total_slots; i += 32u) {
    tg_scratch[128u + i] = atomic_load_explicit(&route_ids_u32[i], memory_order_relaxed);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  uint unique_count = 1u;
  if (lane == 0u) {
    threadgroup uchar *tg_exp_map = reinterpret_cast<threadgroup uchar *>(tg_scratch);
    tg_scratch[224u] = 0xFFFFFFFFu;
    tg_scratch[320u] = (rows >= 32u) ? 0xFFFFFFFFu : ((1u << rows) - 1u);
    uint sh_slots = 0u;
    for (uint b = 0u; b < rows; ++b) {
      sh_slots |= (top_k << (b * 4u));
    }
    tg_scratch[416u] = sh_slots;

    for (uint b = 0u; b < rows; ++b) {
      const uint bit_b = 1u << b;
      const uint shift_b = b * 4u;
      const uint rbase = 128u + b * top_k;
      for (uint s = 0u; s < top_k; ++s) {
        const uint eid = tg_scratch[rbase + s];
        if (eid >= num_experts) {
          continue;
        }
        const uint prev = uint(tg_exp_map[eid]);
        if (prev != 0xFFu && (tg_scratch[320u + prev] & bit_b) == 0u) {
          tg_scratch[320u + prev] |= bit_b;
          tg_scratch[416u + prev] |= (s << shift_b);
        } else {
          const uint u = unique_count++;
          tg_scratch[224u + u] = eid;
          tg_scratch[320u + u] = bit_b;
          tg_scratch[416u + u] = (s << shift_b);
          if (prev == 0xFFu) {
            tg_exp_map[eid] = uchar(u);
          }
        }
      }
    }
    // Bucket-order unique entries by popcount(tok_mask) descending (entry 0
    // remains shared expert; all popcount==1 routed experts packed contiguously
    // at tail so down_v3_bn16_dedup_bt hits ~95-100% active lanes!).
    // Reuses now-dead tg_scratch[128..223] for the permutation map (0 extra SRAM).
    tg_scratch[128u] = 0u;
    uint out_u = 1u;
    for (uint pc = rows; pc >= 2u; --pc) {
      for (uint u = 1u; u < unique_count; ++u) {
        if (popcount(tg_scratch[320u + u]) == pc) {
          tg_scratch[128u + out_u++] = u;
        }
      }
    }
    for (uint u = 1u; u < unique_count; ++u) {
      if (popcount(tg_scratch[320u + u]) == 1u) {
        tg_scratch[128u + out_u++] = u;
      }
    }
  }
  unique_count = simd_broadcast_first(unique_count);
  simdgroup_barrier(mem_flags::mem_threadgroup);

  if (lane == 0u) {
    atomic_store_explicit(&dedup_u32[0u], unique_count, memory_order_relaxed);
    atomic_store_explicit(&dedup_u32[1u], rows, memory_order_relaxed);
    atomic_store_explicit(&dedup_u32[2u], top_k, memory_order_relaxed);
    atomic_store_explicit(&dedup_u32[3u], 0u, memory_order_relaxed);
  }
  for (uint u = lane; u < unique_count; u += 32u) {
    const uint src_u = tg_scratch[128u + u];
    const uint off = 4u + u * 4u;
    atomic_store_explicit(&dedup_u32[off + 0u], tg_scratch[224u + src_u], memory_order_relaxed);
    atomic_store_explicit(&dedup_u32[off + 1u], tg_scratch[320u + src_u], memory_order_relaxed);
    atomic_store_explicit(&dedup_u32[off + 2u], tg_scratch[416u + src_u], memory_order_relaxed);
    atomic_store_explicit(&dedup_u32[off + 3u], 0u, memory_order_relaxed);
  }
}

struct Moe9BuildDedupParams {
  uint rows;         // word 0 (dynamic patch word)
  uint top_k;        // word 1
  uint num_experts;  // word 2
  uint reserved;     // word 3
};

[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_moe9_build_dedup_table_bt(
    device atomic_uint *route_ids_u32 [[buffer(0)]],
    device atomic_uint *dedup_u32 [[buffer(1)]],
    constant Moe9BuildDedupParams &p [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint tg_scratch[512];
  moe9_build_dedup_table_sg0(
      route_ids_u32, dedup_u32, tg_scratch, p.rows, p.top_k, p.num_experts, lane);
}

// SPEC_MODE: 0=general, 1=fast pretiled Q8 (r_mode==1, sg_mode==0||2), 2=fast rowsplit Q8 (r_mode==2, sg_mode==0||3)
template <uint SPEC_MODE, bool BuildDedup = false>
inline void moe9_router_qwen4_fused_bt_impl(
    device const bfloat *x,
    device const uchar *r_codes,
    device const uchar *r_aux0,
    device const uchar *r_aux1,
    device const uchar *sg_codes,
    device const uchar *sg_aux0,
    device const uchar *sg_aux1,
    device atomic_uint *router_logits_u32,
    device atomic_uint *route_ids_out,
    device bfloat *route_scores_out,
    device bfloat *shared_gate_out,
    device atomic_uint *moe_tg_done_buf,
    threadgroup float (&tg_sg)[4],
    threadgroup uint *tg_dedup,
    constant Moe9RouterQwen4BtParams &p,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  const uint b = tg.y;
  if (b >= p.rows) {
    return;
  }
  if constexpr (SPEC_MODE == 1u) {
    (void)r_aux1;
    (void)sg_aux1;
  }

  const uint num_r_tgs = (p.num_experts + 7u) >> 3u;
  const uint groups64 = p.h >> 6u;
  device const bfloat *x_row = x + ulong(b) * p.h;

  if (tg.x < num_r_tgs) {
    const uint row_sg = (tg.x * 4u + sg) * 2u;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (row_sg < p.num_experts) {
      if (SPEC_MODE == 1u || (SPEC_MODE == 0u && p.router_mode == 1u)) {
        device const uint *sb = reinterpret_cast<device const uint *>(r_aux0);
        const uint tile_n = row_sg >> 4u;
        const uint rn0 = row_sg & 15u;
        const ulong tile_base = ulong(tile_n) * groups64;
        const ulong sb_stride = ulong(max(p.router_padded_n, 16u));
        const bool r_lane_v2 = (p.router_group_size >> 31u) != 0u;
        if (r_lane_v2) {
          const uint g_sub = lane >> 2u;
          const uint k_l = lane & 3u;
          for (uint g = 0u; g < groups64; g += 8u) {
            const uint cur_g = g + g_sub;
            if (cur_g < groups64) {
              device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
              const float4 x0 = float4(xb4[0u + k_l]);
              const float4 x1 = float4(xb4[4u + k_l]);
              const float4 x2 = float4(xb4[8u + k_l]);
              const float4 x3 = float4(xb4[12u + k_l]);
              const float4 xs = (x0 + x1) + (x2 + x3);
              const float lsum16 = (xs.x + xs.y) + (xs.z + xs.w);
              device const uchar *c_tile = r_codes + (tile_base + ulong(cur_g)) * 1024ul;
              const ulong sb_off = ulong(cur_g) * sb_stride + ulong(row_sg);
              acc0 = moe9_q8_dot16_f32_pi64(c_tile + ulong(rn0 + 0u) * 64ul, k_l, sb[sb_off + 0ul], x0, x1, x2, x3, lsum16, acc0);
              acc1 = moe9_q8_dot16_f32_pi64(c_tile + ulong(rn0 + 1u) * 64ul, k_l, sb[sb_off + 1ul], x0, x1, x2, x3, lsum16, acc1);
            }
          }
        } else {
          const uint g_sub = lane >> 3u;
          const uint k_l = lane & 7u;
          for (uint g = 0u; g < groups64; g += 4u) {
            const uint cur_g = g + g_sub;
            if (cur_g < groups64) {
              const uint col = cur_g * 64u + k_l * 8u;
              device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x_row + col);
              const float4 xf0 = float4(xb4[0]);
              const float4 xf1 = float4(xb4[1]);
              const float lsum = ((xf0.x + xf0.y) + (xf0.z + xf0.w)) + ((xf1.x + xf1.y) + (xf1.z + xf1.w));
              device const uchar *c_tile = r_codes + (tile_base + ulong(cur_g)) * 1024ul;
              const uint2 cw0 = reinterpret_cast<device const uint2 *>(c_tile + ulong(rn0 + 0u) * 64ul)[k_l];
              const uint2 cw1 = reinterpret_cast<device const uint2 *>(c_tile + ulong(rn0 + 1u) * 64ul)[k_l];
              const ulong sb_off = ulong(cur_g) * sb_stride + ulong(row_sg);
              const uint sbp0 = sb[sb_off + 0ul];
              const uint sbp1 = sb[sb_off + 1ul];
              const float sc0 = as_type<float>((sbp0 & 0xFFFFu) << 16u);
              const float bi0 = as_type<float>(sbp0 & 0xFFFF0000u) - 1024.0f * sc0;
              const float sc1 = as_type<float>((sbp1 & 0xFFFFu) << 16u);
              const float bi1 = as_type<float>(sbp1 & 0xFFFF0000u) - 1024.0f * sc1;
              float d0 = fma(xf0.x, float(as_type<half>(ushort(0x6400u | (cw0.x & 0xFFu)))), 0.0f);
              d0 = fma(xf0.y, float(as_type<half>(ushort(0x6400u | ((cw0.x >> 8u) & 0xFFu)))), d0);
              d0 = fma(xf0.z, float(as_type<half>(ushort(0x6400u | ((cw0.x >> 16u) & 0xFFu)))), d0);
              d0 = fma(xf0.w, float(as_type<half>(ushort(0x6400u | (cw0.x >> 24u)))), d0);
              d0 = fma(xf1.x, float(as_type<half>(ushort(0x6400u | (cw0.y & 0xFFu)))), d0);
              d0 = fma(xf1.y, float(as_type<half>(ushort(0x6400u | ((cw0.y >> 8u) & 0xFFu)))), d0);
              d0 = fma(xf1.z, float(as_type<half>(ushort(0x6400u | ((cw0.y >> 16u) & 0xFFu)))), d0);
              d0 = fma(xf1.w, float(as_type<half>(ushort(0x6400u | (cw0.y >> 24u)))), d0);
              float d1 = fma(xf0.x, float(as_type<half>(ushort(0x6400u | (cw1.x & 0xFFu)))), 0.0f);
              d1 = fma(xf0.y, float(as_type<half>(ushort(0x6400u | ((cw1.x >> 8u) & 0xFFu)))), d1);
              d1 = fma(xf0.z, float(as_type<half>(ushort(0x6400u | ((cw1.x >> 16u) & 0xFFu)))), d1);
              d1 = fma(xf0.w, float(as_type<half>(ushort(0x6400u | (cw1.x >> 24u)))), d1);
              d1 = fma(xf1.x, float(as_type<half>(ushort(0x6400u | (cw1.y & 0xFFu)))), d1);
              d1 = fma(xf1.y, float(as_type<half>(ushort(0x6400u | ((cw1.y >> 8u) & 0xFFu)))), d1);
              d1 = fma(xf1.z, float(as_type<half>(ushort(0x6400u | ((cw1.y >> 16u) & 0xFFu)))), d1);
              d1 = fma(xf1.w, float(as_type<half>(ushort(0x6400u | (cw1.y >> 24u)))), d1);
              acc0 = fma(sc0, d0, fma(bi0, lsum, acc0));
              acc1 = fma(sc1, d1, fma(bi1, lsum, acc1));
            }
          }
        }
      } else if (SPEC_MODE == 2u || (SPEC_MODE == 0u && p.router_mode == 2u)) {
        const uint gs = ((p.router_group_size & 0x7FFFFFFFu) == 128u) ? 128u : 64u;
        const uint sb_stride = p.router_padded_k / gs;
        device const bfloat *scales = reinterpret_cast<device const bfloat *>(r_aux0);
        device const bfloat *biases = reinterpret_cast<device const bfloat *>(r_aux1);
        const uint g_sub = lane >> 3u; // 4 groups/iter, 8 bytes/lane = 64B coalesced!
        const uint k_l = lane & 7u;
        for (uint g = 0u; g < groups64; g += 4u) {
          const uint cur_g = g + g_sub;
          if (cur_g < groups64) {
            const uint col = cur_g * 64u + k_l * 8u;
            device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x_row + col);
            const float4 xf0 = float4(xb4[0]);
            const float4 xf1 = float4(xb4[1]);
            const float lsum = ((xf0.x + xf0.y) + (xf0.z + xf0.w)) + ((xf1.x + xf1.y) + (xf1.z + xf1.w));
            const uint g_src = (gs == 128u) ? (cur_g >> 1u) : cur_g;
            const uint2 cw0 = reinterpret_cast<device const uint2 *>(
                r_codes + ulong(row_sg + 0u) * p.router_padded_k + ulong(cur_g) * 64ul)[k_l];
            const uint2 cw1 = reinterpret_cast<device const uint2 *>(
                r_codes + ulong(row_sg + 1u) * p.router_padded_k + ulong(cur_g) * 64ul)[k_l];
            const float sc0 = float(scales[ulong(row_sg + 0u) * sb_stride + g_src]);
            const float bi0 = float(biases[ulong(row_sg + 0u) * sb_stride + g_src]) - 1024.0f * sc0;
            const float sc1 = float(scales[ulong(row_sg + 1u) * sb_stride + g_src]);
            const float bi1 = float(biases[ulong(row_sg + 1u) * sb_stride + g_src]) - 1024.0f * sc1;
            float d0 = fma(xf0.x, float(as_type<half>(ushort(0x6400u | (cw0.x & 0xFFu)))), 0.0f);
            d0 = fma(xf0.y, float(as_type<half>(ushort(0x6400u | ((cw0.x >> 8u) & 0xFFu)))), d0);
            d0 = fma(xf0.z, float(as_type<half>(ushort(0x6400u | ((cw0.x >> 16u) & 0xFFu)))), d0);
            d0 = fma(xf0.w, float(as_type<half>(ushort(0x6400u | (cw0.x >> 24u)))), d0);
            d0 = fma(xf1.x, float(as_type<half>(ushort(0x6400u | (cw0.y & 0xFFu)))), d0);
            d0 = fma(xf1.y, float(as_type<half>(ushort(0x6400u | ((cw0.y >> 8u) & 0xFFu)))), d0);
            d0 = fma(xf1.z, float(as_type<half>(ushort(0x6400u | ((cw0.y >> 16u) & 0xFFu)))), d0);
            d0 = fma(xf1.w, float(as_type<half>(ushort(0x6400u | (cw0.y >> 24u)))), d0);
            float d1 = fma(xf0.x, float(as_type<half>(ushort(0x6400u | (cw1.x & 0xFFu)))), 0.0f);
            d1 = fma(xf0.y, float(as_type<half>(ushort(0x6400u | ((cw1.x >> 8u) & 0xFFu)))), d1);
            d1 = fma(xf0.z, float(as_type<half>(ushort(0x6400u | ((cw1.x >> 16u) & 0xFFu)))), d1);
            d1 = fma(xf0.w, float(as_type<half>(ushort(0x6400u | (cw1.x >> 24u)))), d1);
            d1 = fma(xf1.x, float(as_type<half>(ushort(0x6400u | (cw1.y & 0xFFu)))), d1);
            d1 = fma(xf1.y, float(as_type<half>(ushort(0x6400u | ((cw1.y >> 8u) & 0xFFu)))), d1);
            d1 = fma(xf1.z, float(as_type<half>(ushort(0x6400u | ((cw1.y >> 16u) & 0xFFu)))), d1);
            d1 = fma(xf1.w, float(as_type<half>(ushort(0x6400u | (cw1.y >> 24u)))), d1);
            acc0 = fma(sc0, d0, fma(bi0, lsum, acc0));
            acc1 = fma(sc1, d1, fma(bi1, lsum, acc1));
          }
        }
      } else if constexpr (SPEC_MODE == 0u) {
        device const bfloat *rw = reinterpret_cast<device const bfloat *>(r_codes);
        const uint g_sub = lane >> 3u;
        const uint k_l = lane & 7u;
        for (uint g = 0u; g < groups64; g += 4u) {
          const uint cur_g = g + g_sub;
          if (cur_g < groups64) {
            const uint col = cur_g * 64u + k_l * 8u;
            device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x_row + col);
            const float4 xf0 = float4(xb4[0]);
            const float4 xf1 = float4(xb4[1]);
            device const bfloat4 *w0b = reinterpret_cast<device const bfloat4 *>(rw + ulong(row_sg + 0u) * p.h + col);
            device const bfloat4 *w1b = reinterpret_cast<device const bfloat4 *>(rw + ulong(row_sg + 1u) * p.h + col);
            const float4 w00 = float4(w0b[0]), w01 = float4(w0b[1]);
            const float4 w10 = float4(w1b[0]), w11 = float4(w1b[1]);
            acc0 = fma(xf0.x, w00.x, fma(xf0.y, w00.y, fma(xf0.z, w00.z, fma(xf0.w, w00.w, acc0))));
            acc0 = fma(xf1.x, w01.x, fma(xf1.y, w01.y, fma(xf1.z, w01.z, fma(xf1.w, w01.w, acc0))));
            acc1 = fma(xf0.x, w10.x, fma(xf0.y, w10.y, fma(xf0.z, w10.z, fma(xf0.w, w10.w, acc1))));
            acc1 = fma(xf1.x, w11.x, fma(xf1.y, w11.y, fma(xf1.z, w11.z, fma(xf1.w, w11.w, acc1))));
          }
        }
      }
    }

    device atomic_uint *row_logits_u32 = router_logits_u32 + ulong(b) * ulong(p.num_experts >> 1u);
    const float v0 = simd_sum(acc0);
    const float v1 = simd_sum(acc1);
    if (lane == 0u && row_sg < p.num_experts) {
      const uint lo16 = uint(as_type<ushort>(bfloat(v0)));
      const uint hi16 = uint(as_type<ushort>(bfloat(v1)));
      atomic_store_explicit(&row_logits_u32[tg.x * 4u + sg],
                            lo16 | (hi16 << 16u), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device);
    uint is_last = 0u;
    const uint done_idx = p.moe_slot * 8u + b;
    if (sg == 0u && lane == 0u) {
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                          thread_scope_device);
      if (atomic_fetch_add_explicit(&moe_tg_done_buf[done_idx], 1u,
                                    memory_order_acq_rel,
                                    mem_flags::mem_device) == (num_r_tgs - 1u)) {
        is_last = 1u;
      }
    }
    if (sg == 0u) {
      is_last = simd_broadcast_first(is_last);
      if (is_last != 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                            thread_scope_device);
        if (lane == 0u) {
          atomic_store_explicit(&moe_tg_done_buf[done_idx], 0u,
                                memory_order_relaxed);
        }
        moe9_qwen4_route_from_atomic_u32(
            row_logits_u32,
            route_ids_out + ulong(b) * p.top_k,
            route_scores_out + ulong(b) * p.top_k,
            p.num_experts, p.top_k, p.norm_topk_prob & 1u, lane);
        if constexpr (BuildDedup) {
          if ((p.norm_topk_prob & 2u) != 0u) {
            const uint dedup_ctr_idx = 64u + p.moe_slot;
            uint is_dedup_last = 0u;
            if (lane == 0u) {
              atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                                  thread_scope_device);
              if (atomic_fetch_add_explicit(&moe_tg_done_buf[dedup_ctr_idx], 1u,
                                            memory_order_acq_rel,
                                            mem_flags::mem_device) ==
                  (p.rows - 1u)) {
                is_dedup_last = 1u;
              }
            }
            is_dedup_last = simd_broadcast_first(is_dedup_last);
            if (is_dedup_last != 0u) {
              atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                                  thread_scope_device);
              if (lane == 0u) {
                atomic_store_explicit(&moe_tg_done_buf[dedup_ctr_idx], 0u,
                                      memory_order_relaxed);
              }
              moe9_build_dedup_table_sg0(
                  route_ids_out, &moe_tg_done_buf[128u],
                  tg_dedup, p.rows, p.top_k, p.num_experts, lane);
            }
          }
        } else {
          (void)tg_dedup;
        }
      }
    }
    return;
  }

  // Concurrent tg.x == num_r_tgs: 4 SGs (128 threads) compute shared_gate_out[b]
  if (p.sgate_mode != 0u) {
    float sg_acc = 0.0f;
    const uint g_sub = sg * 2u + (lane >> 4u); // 0..7 (8 groups/iter)
    const uint k_l = lane & 15u;               // 0..15 (4 elems/lane)
    if (SPEC_MODE == 1u || (SPEC_MODE == 0u && p.sgate_mode == 2u)) {
      device const uint *sg_sb = reinterpret_cast<device const uint *>(sg_aux0);
      const uint pad_n = max(p.sgate_padded_n, 16u);
      const uint sg_c4 = ((p.sgate_group_size >> 31u) != 0u) ? omlx_m5_pi16(k_l) : k_l;
      for (uint g = 0u; g < groups64; g += 8u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups64) {
          const uint col = cur_g * 64u + k_l * 4u;
          const float4 xf = float4(*reinterpret_cast<device const bfloat4 *>(x_row + col));
          const float lsum = (xf.x + xf.y) + (xf.z + xf.w);
          const uchar4 cb = reinterpret_cast<device const uchar4 *>(sg_codes + ulong(cur_g) * 1024ul)[sg_c4];
          const uint sbp = sg_sb[ulong(cur_g) * pad_n];
          const float sc = as_type<float>((sbp & 0xFFFFu) << 16u);
          const float bi = as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
          float d = fma(xf.x, float(as_type<half>(ushort(0x6400u | cb.x))), 0.0f);
          d = fma(xf.y, float(as_type<half>(ushort(0x6400u | cb.y))), d);
          d = fma(xf.z, float(as_type<half>(ushort(0x6400u | cb.z))), d);
          d = fma(xf.w, float(as_type<half>(ushort(0x6400u | cb.w))), d);
          sg_acc = fma(sc, d, fma(bi, lsum, sg_acc));
        }
      }
    } else if (SPEC_MODE == 2u || (SPEC_MODE == 0u && p.sgate_mode == 3u)) {
      const uint gs_s = ((p.sgate_group_size & 0x7FFFFFFFu) == 128u) ? 128u : 64u;
      device const bfloat *scales = reinterpret_cast<device const bfloat *>(sg_aux0);
      device const bfloat *biases = reinterpret_cast<device const bfloat *>(sg_aux1);
      for (uint g = 0u; g < groups64; g += 8u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups64) {
          const uint col = cur_g * 64u + k_l * 4u;
          const float4 xf = float4(*reinterpret_cast<device const bfloat4 *>(x_row + col));
          const float lsum = (xf.x + xf.y) + (xf.z + xf.w);
          const uchar4 cb = *reinterpret_cast<device const uchar4 *>(sg_codes + col);
          const uint g_src = (gs_s == 128u) ? (cur_g >> 1u) : cur_g;
          const float sc = float(scales[g_src]);
          const float bi = float(biases[g_src]) - 1024.0f * sc;
          float d = fma(xf.x, float(as_type<half>(ushort(0x6400u | cb.x))), 0.0f);
          d = fma(xf.y, float(as_type<half>(ushort(0x6400u | cb.y))), d);
          d = fma(xf.z, float(as_type<half>(ushort(0x6400u | cb.z))), d);
          d = fma(xf.w, float(as_type<half>(ushort(0x6400u | cb.w))), d);
          sg_acc = fma(sc, d, fma(bi, lsum, sg_acc));
        }
      }
    } else if constexpr (SPEC_MODE == 0u) {
      device const bfloat *sgw = reinterpret_cast<device const bfloat *>(sg_codes);
      for (uint g = 0u; g < groups64; g += 8u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups64) {
          const uint col = cur_g * 64u + k_l * 4u;
          const float4 xf = float4(*reinterpret_cast<device const bfloat4 *>(x_row + col));
          const float4 wf = float4(*reinterpret_cast<device const bfloat4 *>(sgw + col));
          sg_acc = fma(xf.x, wf.x, fma(xf.y, wf.y, fma(xf.z, wf.z, fma(xf.w, wf.w, sg_acc))));
        }
      }
    }
    sg_acc = simd_sum(sg_acc);
    if (lane == 0u) {
      tg_sg[sg] = sg_acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      shared_gate_out[b] = bfloat((tg_sg[0] + tg_sg[1]) + (tg_sg[2] + tg_sg[3]));
    }
  }
}

#define OMLX_M5_MOE9_ROUTER_QWEN4_INSTANTIATE(NAME, SPEC_MODE)                  \
  [[max_total_threads_per_threadgroup(128)]]                                    \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *r_codes [[buffer(1)]],                                \
      device const uchar *r_aux0 [[buffer(2)]],                                 \
      device const uchar *r_aux1 [[buffer(3)]],                                 \
      device const uchar *sg_codes [[buffer(4)]],                               \
      device const uchar *sg_aux0 [[buffer(5)]],                                \
      device const uchar *sg_aux1 [[buffer(6)]],                                \
      device atomic_uint *router_logits_u32 [[buffer(7)]],                      \
      device atomic_uint *route_ids_out [[buffer(8)]],                          \
      device bfloat *route_scores_out [[buffer(9)]],                            \
      device bfloat *shared_gate_out [[buffer(10)]],                            \
      device atomic_uint *moe_tg_done_buf [[buffer(11)]],                       \
      constant Moe9RouterQwen4BtParams &p [[buffer(12)]],                       \
      uint tid [[thread_index_in_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup float tg_sg[4];                                                 \
    moe9_router_qwen4_fused_bt_impl<SPEC_MODE, false>(                          \
        x, r_codes, r_aux0, r_aux1, sg_codes, sg_aux0, sg_aux1,                 \
        router_logits_u32, route_ids_out, route_scores_out, shared_gate_out,    \
        moe_tg_done_buf, tg_sg, nullptr, p, tid, lane, sg, tg);                 \
  }

#define OMLX_M5_MOE9_ROUTER_QWEN4_DEDUP_INSTANTIATE(NAME, SPEC_MODE)            \
  [[max_total_threads_per_threadgroup(128)]]                                    \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *r_codes [[buffer(1)]],                                \
      device const uchar *r_aux0 [[buffer(2)]],                                 \
      device const uchar *r_aux1 [[buffer(3)]],                                 \
      device const uchar *sg_codes [[buffer(4)]],                               \
      device const uchar *sg_aux0 [[buffer(5)]],                                \
      device const uchar *sg_aux1 [[buffer(6)]],                                \
      device atomic_uint *router_logits_u32 [[buffer(7)]],                      \
      device atomic_uint *route_ids_out [[buffer(8)]],                          \
      device bfloat *route_scores_out [[buffer(9)]],                            \
      device bfloat *shared_gate_out [[buffer(10)]],                            \
      device atomic_uint *moe_tg_done_buf [[buffer(11)]],                       \
      constant Moe9RouterQwen4BtParams &p [[buffer(12)]],                       \
      uint tid [[thread_index_in_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup float tg_sg[4];                                                 \
    threadgroup uint tg_dedup[512];                                             \
    moe9_router_qwen4_fused_bt_impl<SPEC_MODE, true>(                           \
        x, r_codes, r_aux0, r_aux1, sg_codes, sg_aux0, sg_aux1,                 \
        router_logits_u32, route_ids_out, route_scores_out, shared_gate_out,    \
        moe_tg_done_buf, tg_sg, tg_dedup, p, tid, lane, sg, tg);                \
  }

OMLX_M5_MOE9_ROUTER_QWEN4_INSTANTIATE(omlx_m5_moe9_router_qwen4_qmv_fused_bt, 0u)
OMLX_M5_MOE9_ROUTER_QWEN4_INSTANTIATE(omlx_m5_moe9_router_qwen4_q8_pretiled_fused_bt, 1u)
OMLX_M5_MOE9_ROUTER_QWEN4_INSTANTIATE(omlx_m5_moe9_router_qwen4_q8_rowsplit_fused_bt, 2u)
OMLX_M5_MOE9_ROUTER_QWEN4_DEDUP_INSTANTIATE(omlx_m5_moe9_router_qwen4_qmv_fused_dedup_bt, 0u)
OMLX_M5_MOE9_ROUTER_QWEN4_DEDUP_INSTANTIATE(omlx_m5_moe9_router_qwen4_q8_pretiled_fused_dedup_bt, 1u)
OMLX_M5_MOE9_ROUTER_QWEN4_DEDUP_INSTANTIATE(omlx_m5_moe9_router_qwen4_q8_rowsplit_fused_dedup_bt, 2u)
#undef OMLX_M5_MOE9_ROUTER_QWEN4_INSTANTIATE
#undef OMLX_M5_MOE9_ROUTER_QWEN4_DEDUP_INSTANTIATE

// 512 experts, 8 independent assignment stripes + parallel SIMD prefix sum.
// 9,288 B of static TG memory (<= 10 KiB); preserves exact ascending token order.
template <uint BM>
inline void
bucket_512(device const uint *ids, device uint *experts, device uint *valid,
           device uint *assign, device uint *totals,
           constant MoeNaxBucketParams &p, threadgroup ushort (&hist)[512][8],
           threadgroup ushort (&s8)[512], threadgroup uint (&sg8)[8],
           threadgroup uint (&sgw)[8], threadgroup uint (&half_totals)[2],
           uint tid, uint lane, uint sg) {
  const uint n = p.tokens * p.top_k;
  const uint chunk = (n + 7u) >> 3u;
  for (uint e = tid; e < 512u; e += 256u) {
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 8u; ++c) {
      hist[e][c] = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 8u && chunk > 0u) {
    const uint a0 = min(tid * chunk, n);
    const uint a1 = min(a0 + chunk, n);
    for (uint a = a0; a < a1; ++a) {
      const uint e = ids[a];
      if (e < 512u) {
        ++hist[e][tid];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint counts[2];
  uint my8[2];
  uint myw[2];
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 2u; ++j) {
    const uint e = tid + 256u * j;
    uint count = 0u;
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 8u; ++c) {
      const uint v = uint(hist[e][c]);
      hist[e][c] = ushort(count);
      count += v;
    }
    counts[j] = count;
    my8[j] = (count + 7u) >> 3u;
    myw[j] = (count + BM - 1u) / BM;
  }

  // Parallel SIMD exclusive prefix sum for experts 0..255
  const uint ex8_0 = simd_prefix_exclusive_sum(my8[0]);
  const uint exw_0 = simd_prefix_exclusive_sum(myw[0]);
  if (lane == 31u) {
    sg8[sg] = ex8_0 + my8[0];
    sgw[sg] = exw_0 + myw[0];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint half8 = 0u, halfw = 0u;
  if (sg == 0u) {
    const uint v8 = (lane < 8u) ? sg8[lane] : 0u;
    const uint vw = (lane < 8u) ? sgw[lane] : 0u;
    const uint p8 = simd_prefix_exclusive_sum(v8);
    const uint pw = simd_prefix_exclusive_sum(vw);
    if (lane < 8u) {
      sg8[lane] = p8;
      sgw[lane] = pw;
    }
    if (lane == 7u) {
      half_totals[0] = p8 + v8;
      half_totals[1] = pw + vw;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  half8 = half_totals[0];
  halfw = half_totals[1];
  s8[tid] = ushort(ex8_0 + sg8[sg]);
  const uint my_sw0 = exw_0 + sgw[sg];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Parallel SIMD exclusive prefix sum for experts 256..511
  const uint ex8_1 = simd_prefix_exclusive_sum(my8[1]);
  const uint exw_1 = simd_prefix_exclusive_sum(myw[1]);
  if (lane == 31u) {
    sg8[sg] = ex8_1 + my8[1];
    sgw[sg] = exw_1 + myw[1];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint v8 = (lane < 8u) ? sg8[lane] : 0u;
    const uint vw = (lane < 8u) ? sgw[lane] : 0u;
    const uint p8 = simd_prefix_exclusive_sum(v8);
    const uint pw = simd_prefix_exclusive_sum(vw);
    if (lane < 8u) {
      sg8[lane] = p8;
      sgw[lane] = pw;
    }
    if (lane == 7u) {
      const uint tot8 = min(half8 + p8 + v8, p.max_tiles);
      const uint totw = min(halfw + pw + vw, p.max_tiles);
      totals[0] = tot8;
      totals[1] = BM == 8u ? 1u : totw;
      totals[2] = max(tot8, 1u);
      totals[3] = BM == 8u ? 1u : max(totw, 1u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  s8[tid + 256u] = ushort(half8 + ex8_1 + sg8[sg]);
  const uint my_sw1 = halfw + exw_1 + sgw[sg];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 2u; ++j) {
    const uint e = tid + 256u * j;
    const uint count = counts[j];
    const uint base8 = uint(s8[e]);
    const uint basew = (j == 0u) ? my_sw0 : my_sw1;
    for (uint k = count; k < ((count + 7u) & ~7u); ++k) {
      const uint t8 = base8 + (k >> 3u);
      if (t8 < p.max_tiles) {
        assign[t8 * 8u + (k & 7u)] = 0xffffffffu;
      }
    }
    for (uint k = 0u; k < count; k += BM) {
      const uint tile = basew + k / BM;
      if (tile < p.max_tiles) {
        const uint first_8 = base8 + (k >> 3u);
        experts[tile] = BM == 8u ? e : ((first_8 << 16u) | e);
        const uint rem = count - k;
        valid[tile] = (first_8 < p.max_tiles)
            ? min(min(uint(BM), rem), (p.max_tiles - first_8) * 8u)
            : 0u;
      }
    }
  }
  if (tid < 8u && chunk > 0u) {
    const uint a0 = min(tid * chunk, n);
    const uint a1 = min(a0 + chunk, n);
    for (uint a = a0; a < a1; ++a) {
      const uint e = ids[a];
      if (e >= 512u) {
        continue;
      }
      const uint slot = uint(hist[e][tid]);
      hist[e][tid] = ushort(slot + 1u);
      const uint t8 = uint(s8[e]) + (slot >> 3u);
      if (t8 < p.max_tiles) {
        assign[t8 * 8u + (slot & 7u)] = a;
      }
    }
  }
}

#define BUCKET_512(BM)                                                         \
  [[max_total_threads_per_threadgroup(256)]]                                   \
  kernel void omlx_m5_moe_bucket_512_bm##BM(                                   \
      device const uint *ids [[buffer(0)]],                                    \
      device uint *experts [[buffer(1)]], device uint *valid [[buffer(2)]],    \
      device uint *assign [[buffer(3)]], device uint *total [[buffer(4)]],     \
      constant MoeNaxBucketParams &p [[buffer(5)]],                            \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]]) {                            \
    threadgroup ushort hist[512][8];                                           \
    threadgroup ushort s8[512];                                                \
    threadgroup uint sg8[8], sgw[8], half_totals[2];                           \
    bucket_512<BM>(ids, experts, valid, assign, total, p, hist, s8, sg8, sgw,  \
                   half_totals, tid, lane, sg);                                \
  }
BUCKET_512(8)
BUCKET_512(16)
BUCKET_512(32)
BUCKET_512(64)
#undef BUCKET_512

// [MODEL:Qwen3.8-Flash-Next] WI6.7: Parallel 512-expert BM=64 bucketing kernels.
// Replaces serial 8-thread loop in bucket_512<64> while keeping totals/experts/valid/padding bit-exact.
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_moe_bucket_512_1tg256_bm64(
    device const uint *ids [[buffer(0)]],
    device uint *experts [[buffer(1)]],
    device uint *valid [[buffer(2)]],
    device uint *assign [[buffer(3)]],
    device uint *totals [[buffer(4)]],
    constant MoeNaxBucketParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint BM = 64u;
  threadgroup atomic_uint hist[512];
  threadgroup uint s8[512];
  threadgroup uint sg8[8], sgw[8], half_totals[2];

  const uint n = p.tokens * p.top_k;
  atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&hist[tid + 256u], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint a = tid; a < n; a += 256u) {
    const uint e = ids[a];
    if (e < 512u) {
      atomic_fetch_add_explicit(&hist[e], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint counts[2];
  uint my8[2];
  uint myw[2];
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 2u; ++j) {
    const uint e = tid + 256u * j;
    const uint count = atomic_load_explicit(&hist[e], memory_order_relaxed);
    atomic_store_explicit(&hist[e], 0u, memory_order_relaxed);
    counts[j] = count;
    my8[j] = (count + 7u) >> 3u;
    myw[j] = (count + BM - 1u) / BM;
  }

  // Parallel SIMD exclusive prefix sum for experts 0..255
  const uint ex8_0 = simd_prefix_exclusive_sum(my8[0]);
  const uint exw_0 = simd_prefix_exclusive_sum(myw[0]);
  if (lane == 31u) {
    sg8[sg] = ex8_0 + my8[0];
    sgw[sg] = exw_0 + myw[0];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint v8 = (lane < 8u) ? sg8[lane] : 0u;
    const uint vw = (lane < 8u) ? sgw[lane] : 0u;
    const uint p8 = simd_prefix_exclusive_sum(v8);
    const uint pw = simd_prefix_exclusive_sum(vw);
    if (lane < 8u) {
      sg8[lane] = p8;
      sgw[lane] = pw;
    }
    if (lane == 7u) {
      half_totals[0] = p8 + v8;
      half_totals[1] = pw + vw;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint half8 = half_totals[0];
  const uint halfw = half_totals[1];
  s8[tid] = ex8_0 + sg8[sg];
  const uint my_sw0 = exw_0 + sgw[sg];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Parallel SIMD exclusive prefix sum for experts 256..511
  const uint ex8_1 = simd_prefix_exclusive_sum(my8[1]);
  const uint exw_1 = simd_prefix_exclusive_sum(myw[1]);
  if (lane == 31u) {
    sg8[sg] = ex8_1 + my8[1];
    sgw[sg] = exw_1 + myw[1];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint v8 = (lane < 8u) ? sg8[lane] : 0u;
    const uint vw = (lane < 8u) ? sgw[lane] : 0u;
    const uint p8 = simd_prefix_exclusive_sum(v8);
    const uint pw = simd_prefix_exclusive_sum(vw);
    if (lane < 8u) {
      sg8[lane] = p8;
      sgw[lane] = pw;
    }
    if (lane == 7u) {
      const uint tot8 = min(half8 + p8 + v8, p.max_tiles);
      const uint totw = min(halfw + pw + vw, p.max_tiles);
      totals[0] = tot8;
      totals[1] = totw;
      totals[2] = max(tot8, 1u);
      totals[3] = max(totw, 1u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  s8[tid + 256u] = half8 + ex8_1 + sg8[sg];
  const uint my_sw1 = halfw + exw_1 + sgw[sg];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 2u; ++j) {
    const uint e = tid + 256u * j;
    const uint count = counts[j];
    const uint base8 = s8[e];
    const uint basew = (j == 0u) ? my_sw0 : my_sw1;
    for (uint k = count; k < ((count + 7u) & ~7u); ++k) {
      const uint t8 = base8 + (k >> 3u);
      if (t8 < p.max_tiles) {
        assign[t8 * 8u + (k & 7u)] = 0xffffffffu;
      }
    }
    for (uint k = 0u; k < count; k += BM) {
      const uint tile = basew + k / BM;
      if (tile < p.max_tiles) {
        const uint first_8 = base8 + (k >> 3u);
        experts[tile] = (first_8 << 16u) | e;
        const uint rem = count - k;
        valid[tile] = (first_8 < p.max_tiles)
            ? min(min(BM, rem), (p.max_tiles - first_8) * 8u)
            : 0u;
      }
    }
  }

  for (uint a = tid; a < n; a += 256u) {
    const uint e = ids[a];
    if (e < 512u) {
      const uint slot = atomic_fetch_add_explicit(&hist[e], 1u, memory_order_relaxed);
      const uint t8 = s8[e] + (slot >> 3u);
      if (t8 < p.max_tiles) {
        assign[t8 * 8u + (slot & 7u)] = a;
      }
    }
  }
}

constant constexpr uint kBucket512ParChunks = 64u;

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_moe_bucket_512_par64_hist(
    device const uint *ids [[buffer(0)]],
    device uint *chunk_hist [[buffer(1)]],
    constant MoeNaxBucketParams &p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  threadgroup atomic_uint hist[512];
  atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&hist[tid + 256u], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n = p.tokens * p.top_k;
  const uint chunk = (n + kBucket512ParChunks - 1u) / kBucket512ParChunks;
  const uint a0 = min(tg * chunk, n);
  const uint a1 = min(a0 + chunk, n);
  for (uint a = a0 + tid; a < a1; a += 256u) {
    const uint e = ids[a];
    if (e < 512u) {
      atomic_fetch_add_explicit(&hist[e], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device uint *dst = chunk_hist + tg * 512u;
  dst[tid] = atomic_load_explicit(&hist[tid], memory_order_relaxed);
  dst[tid + 256u] = atomic_load_explicit(&hist[tid + 256u], memory_order_relaxed);
}

[[max_total_threads_per_threadgroup(512)]]
kernel void omlx_m5_moe_bucket_512_par64_scan_bm64(
    device uint *chunk_hist [[buffer(0)]],
    device uint *experts [[buffer(1)]],
    device uint *valid [[buffer(2)]],
    device uint *assign [[buffer(3)]],
    device uint *totals [[buffer(4)]],
    constant MoeNaxBucketParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint BM = 64u;
  threadgroup uint sg8[16], sgw[16];

  uint sum = 0u;
  for (uint s = 0u; s < kBucket512ParChunks; ++s) {
    const uint idx = s * 512u + tid;
    const uint v = chunk_hist[idx];
    chunk_hist[idx] = sum;
    sum += v;
  }

  const uint my8 = (sum + 7u) >> 3u;
  const uint myw = (sum + BM - 1u) / BM;
  const uint ex8 = simd_prefix_exclusive_sum(my8);
  const uint exw = simd_prefix_exclusive_sum(myw);
  if (lane == 31u) {
    sg8[sg] = ex8 + my8;
    sgw[sg] = exw + myw;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const uint v8 = (lane < 16u) ? sg8[lane] : 0u;
    const uint vw = (lane < 16u) ? sgw[lane] : 0u;
    const uint p8 = simd_prefix_exclusive_sum(v8);
    const uint pw = simd_prefix_exclusive_sum(vw);
    if (lane < 16u) {
      sg8[lane] = p8;
      sgw[lane] = pw;
    }
    if (lane == 15u) {
      const uint tot8 = min(p8 + v8, p.max_tiles);
      const uint totw = min(pw + vw, p.max_tiles);
      totals[0] = tot8;
      totals[1] = totw;
      totals[2] = max(tot8, 1u);
      totals[3] = max(totw, 1u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint base8 = ex8 + sg8[sg];
  const uint basew = exw + sgw[sg];
  chunk_hist[kBucket512ParChunks * 512u + tid] = base8;

  for (uint k = sum; k < ((sum + 7u) & ~7u); ++k) {
    const uint t8 = base8 + (k >> 3u);
    if (t8 < p.max_tiles) {
      assign[t8 * 8u + (k & 7u)] = 0xffffffffu;
    }
  }
  for (uint k = 0u; k < sum; k += BM) {
    const uint tile = basew + k / BM;
    if (tile < p.max_tiles) {
      const uint first_8 = base8 + (k >> 3u);
      experts[tile] = (first_8 << 16u) | tid;
      const uint rem = sum - k;
      valid[tile] = (first_8 < p.max_tiles)
          ? min(min(BM, rem), (p.max_tiles - first_8) * 8u)
          : 0u;
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_moe_bucket_512_par64_scatter(
    device const uint *ids [[buffer(0)]],
    device const uint *chunk_hist [[buffer(1)]],
    device uint *assign [[buffer(2)]],
    constant MoeNaxBucketParams &p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  threadgroup atomic_uint off[512];
  threadgroup uint b8[512];

  device const uint *src = chunk_hist + tg * 512u;
  device const uint *base_src = chunk_hist + kBucket512ParChunks * 512u;
  atomic_store_explicit(&off[tid], src[tid], memory_order_relaxed);
  atomic_store_explicit(&off[tid + 256u], src[tid + 256u], memory_order_relaxed);
  b8[tid] = base_src[tid];
  b8[tid + 256u] = base_src[tid + 256u];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n = p.tokens * p.top_k;
  const uint chunk = (n + kBucket512ParChunks - 1u) / kBucket512ParChunks;
  const uint a0 = min(tg * chunk, n);
  const uint a1 = min(a0 + chunk, n);
  for (uint a = a0 + tid; a < a1; a += 256u) {
    const uint e = ids[a];
    if (e < 512u) {
      const uint slot = atomic_fetch_add_explicit(&off[e], 1u, memory_order_relaxed);
      const uint t8 = b8[e] + (slot >> 3u);
      if (t8 < p.max_tiles) {
        assign[t8 * 8u + (slot & 7u)] = a;
      }
    }
  }
}

// ============================================================================
// Round-2 Barrier-Crushing Persistent / Atomic-Synced MoE9 MIVFP4 Mega-Kernels
//
// Zero-stack-alloca, 0-byte-spill design:
//   - Specialized `_t1` (ONLY_T1=true): 1,136 B TG SRAM, pure T=1 AR & MTP Draft
//   - General `_bt` (ONLY_T1=false): 2,160 B TG SRAM, T=1..8 MTP Verify with
//     single-weight-read cross-token sharing across co-routed & shared experts!
//   - Option 2 (`all_fused`): 1-dispatch Router + SharedGate + Top-K + SwiGLU +
//     Down (-96 UltraFusion ICB barriers across 48L -> 144 -> 48 dispatches!)
//   - Option 1 (`ffn_fused`): 1-dispatch SwiGLU + Down (+ residual / ADD_SQ)
//     (-48 barriers when router is separate, e.g. Qwen3.6 256x8+1 / trace / fwht).
// ============================================================================

struct Moe9FusedFfnParams {
  uint f;                  // word 0
  uint h;                  // word 1
  uint up_routed_pad_k;    // word 2
  uint up_shared_pad_k;    // word 3
  uint up_shared_mode;     // word 4: 0=untiled, 1=pretiled_same_cb, 2=pretiled_other_cb, 3=q8
  uint dn_routed_pad_k;    // word 5
  uint dn_shared_pad_k;    // word 6
  uint dn_shared_mode;     // word 7: 0=untiled, 1=pretiled_same_cb, 2=pretiled_other_cb, 3=q8
  uint num_experts;        // word 8 (<= 512)
  uint top_k;              // word 9 (1..11)
  uint flags;              // word 10: bit1=add_res, bit2=routed_fwht, bit3=shared_fwht, bit4=qwen4_round, bits8..=sq_slot
  uint layer_slot;         // word 11 (0..127 -> barrier slots layer_slot*2 + {0, 1})
  uint grid_tgs;           // word 12 (<= min(physical_gpu_cores, 80))
  uint rows;               // word 13 (dynamic token patch word, 1..8)
};

struct Moe9FusedAllParams {
  uint f;                  // word 0
  uint h;                  // word 1
  uint up_routed_pad_k;    // word 2
  uint up_shared_pad_k;    // word 3
  uint up_shared_mode;     // word 4
  uint dn_routed_pad_k;    // word 5
  uint dn_shared_pad_k;    // word 6
  uint dn_shared_mode;     // word 7
  uint num_experts;        // word 8 (even, <= 512)
  uint top_k;              // word 9 (1..11)
  uint flags;              // word 10: bit2=routed_fwht, bit3=shared_fwht, bit4=qwen4_round, bit5=norm_topk_prob
  uint layer_slot;         // word 11 (0..127 -> barrier slots layer_slot*2 + {0, 1})
  uint grid_tgs;           // word 12 (<= min(physical_gpu_cores, 80))
  uint router_pad_k;       // word 13
  uint router_gs;          // word 14 (bit 31: lane_v2 for pretiled Q8)
  uint router_mode;        // word 15: 0=direct_bf16, 1=pretiled_q8, 2=rowsplit_q8
  uint router_pad_n;       // word 16
  uint sgate_pad_k;        // word 17
  uint sgate_gs;           // word 18 (bit 31: lane_v2 for pretiled Q8)
  uint sgate_pad_n;        // word 19
  uint sgate_mode;         // word 20: 0=none, 1=direct_bf16, 2=pretiled_q8, 3=rowsplit_q8
  uint rows;               // word 21 (dynamic token patch word, 1..8)
};

// Monotonic generation device-wide barrier (cache-line-separated 64B slots).
inline bool moe9_grid_barrier_arrive_or_wait(
    device atomic_uint *sync_buf,
    uint barrier_slot,
    uint grid_tgs,
    uint tid,
    threadgroup uint (&tg_sync)[4]) {
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (grid_tgs <= 1u) {
    return true;
  }
  if (tid == 0u) {
    device atomic_uint *arr_ptr = &sync_buf[barrier_slot * 16u + 0u];
    device atomic_uint *gen_ptr = &sync_buf[barrier_slot * 16u + 1u];
    const uint my_gen = atomic_load_explicit(gen_ptr, memory_order_relaxed);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    const uint prev = atomic_fetch_add_explicit(
        arr_ptr, 1u, memory_order_acq_rel, mem_flags::mem_device);
    const uint is_last = (prev == grid_tgs - 1u) ? 1u : 0u;
    tg_sync[0] = is_last;
    tg_sync[1] = my_gen;
    if (is_last == 0u) {
      while (atomic_load_explicit(gen_ptr, memory_order_relaxed) == my_gen) {
      }
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    } else {
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  return tg_sync[0] != 0u;
}

inline void moe9_grid_barrier_release(
    device atomic_uint *sync_buf,
    uint barrier_slot,
    uint grid_tgs,
    uint tid,
    threadgroup uint (&tg_sync)[4]) {
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (grid_tgs <= 1u) {
    return;
  }
  if (tid == 0u) {
    device atomic_uint *arr_ptr = &sync_buf[barrier_slot * 16u + 0u];
    device atomic_uint *gen_ptr = &sync_buf[barrier_slot * 16u + 1u];
    const uint my_gen = tg_sync[1];
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    atomic_store_explicit(arr_ptr, 0u, memory_order_relaxed);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    atomic_store_explicit(gen_ptr, my_gen + 1u, memory_order_relaxed);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
}

__attribute__((always_inline)) inline void moe9_mivfp4_decode16_h2(
    uint2 cw,
    threadgroup const half2 *lut2,
    thread half2 &w0, thread half2 &w1, thread half2 &w2, thread half2 &w3,
    thread half2 &w4, thread half2 &w5, thread half2 &w6, thread half2 &w7) {
  w0 = lut2[cw.x & 0xFFu];
  w1 = lut2[(cw.x >> 8u) & 0xFFu];
  w2 = lut2[(cw.x >> 16u) & 0xFFu];
  w3 = lut2[cw.x >> 24u];
  w4 = lut2[cw.y & 0xFFu];
  w5 = lut2[(cw.y >> 8u) & 0xFFu];
  w6 = lut2[(cw.y >> 16u) & 0xFFu];
  w7 = lut2[cw.y >> 24u];
}

__attribute__((always_inline)) inline float moe9_mivfp4_dot16_f32_h2(
    half2 w0, half2 w1, half2 w2, half2 w3,
    half2 w4, half2 w5, half2 w6, half2 w7,
    half4 uh,
    float4 x0, float4 x1, float4 x2, float4 x3) {
  float d = float(uh.x) * fma(x0.w, float(w1.y), fma(x0.z, float(w1.x), fma(x0.y, float(w0.y), x0.x * float(w0.x))));
  d = fma(float(uh.y), fma(x1.w, float(w3.y), fma(x1.z, float(w3.x), fma(x1.y, float(w2.y), x1.x * float(w2.x)))), d);
  d = fma(float(uh.z), fma(x2.w, float(w5.y), fma(x2.z, float(w5.x), fma(x2.y, float(w4.y), x2.x * float(w4.x)))), d);
  return fma(float(uh.w), fma(x3.w, float(w7.y), fma(x3.z, float(w7.x), fma(x3.y, float(w6.y), x3.x * float(w6.x)))), d);
}

__attribute__((always_inline)) inline float moe9_mivfp4_dot16_bf4_h2(
    half2 w0, half2 w1, half2 w2, half2 w3,
    half2 w4, half2 w5, half2 w6, half2 w7,
    half4 uh,
    bfloat4 b0, bfloat4 b1, bfloat4 b2, bfloat4 b3) {
  float d = float(uh.x) * fma(float(b0.w), float(w1.y), fma(float(b0.z), float(w1.x), fma(float(b0.y), float(w0.y), float(b0.x) * float(w0.x))));
  d = fma(float(uh.y), fma(float(b1.w), float(w3.y), fma(float(b1.z), float(w3.x), fma(float(b1.y), float(w2.y), float(b1.x) * float(w2.x)))), d);
  d = fma(float(uh.z), fma(float(b2.w), float(w5.y), fma(float(b2.z), float(w5.x), fma(float(b2.y), float(w4.y), float(b2.x) * float(w4.x)))), d);
  return fma(float(uh.w), fma(float(b3.w), float(w7.y), fma(float(b3.z), float(w7.x), fma(float(b3.y), float(w6.y), float(b3.x) * float(w6.x)))), d);
}

__attribute__((always_inline)) inline float moe9_mivfp4_dot16_bf4_lut_pi64_cw(
    uint2 cw,
    uint ms_u,
    bfloat4 b0, bfloat4 b1, bfloat4 b2, bfloat4 b3,
    threadgroup const half2 *lut2) {
  const half4 uh = moe9_mivfp4_decode_u4_h4(ms_u);
  half2 p0 = lut2[cw.x & 0xFFu];
  half2 p1 = lut2[(cw.x >> 8u) & 0xFFu];
  float d = float(uh.x) * fma(float(b0.w), float(p1.y), fma(float(b0.z), float(p1.x), fma(float(b0.y), float(p0.y), float(b0.x) * float(p0.x))));
  p0 = lut2[(cw.x >> 16u) & 0xFFu];
  p1 = lut2[cw.x >> 24u];
  d = fma(float(uh.y), fma(float(b1.w), float(p1.y), fma(float(b1.z), float(p1.x), fma(float(b1.y), float(p0.y), float(b1.x) * float(p0.x)))), d);
  p0 = lut2[cw.y & 0xFFu];
  p1 = lut2[(cw.y >> 8u) & 0xFFu];
  d = fma(float(uh.z), fma(float(b2.w), float(p1.y), fma(float(b2.z), float(p1.x), fma(float(b2.y), float(p0.y), float(b2.x) * float(p0.x)))), d);
  p0 = lut2[(cw.y >> 16u) & 0xFFu];
  p1 = lut2[cw.y >> 24u];
  return fma(float(uh.w), fma(float(b3.w), float(p1.y), fma(float(b3.z), float(p1.x), fma(float(b3.y), float(p0.y), float(b3.x) * float(p0.x)))), d);
}

__attribute__((always_inline)) inline float moe9_mivfp4_dot16_bf4_preloaded(
    uint2 cw,
    half4 uh,
    bfloat4 b0, bfloat4 b1, bfloat4 b2, bfloat4 b3,
    threadgroup const half2 *lut2) {
  half2 p0 = lut2[cw.x & 0xFFu];
  half2 p1 = lut2[(cw.x >> 8u) & 0xFFu];
  float d = float(uh.x) * fma(float(b0.w), float(p1.y), fma(float(b0.z), float(p1.x), fma(float(b0.y), float(p0.y), float(b0.x) * float(p0.x))));
  p0 = lut2[(cw.x >> 16u) & 0xFFu];
  p1 = lut2[cw.x >> 24u];
  d = fma(float(uh.y), fma(float(b1.w), float(p1.y), fma(float(b1.z), float(p1.x), fma(float(b1.y), float(p0.y), float(b1.x) * float(p0.x)))), d);
  p0 = lut2[cw.y & 0xFFu];
  p1 = lut2[(cw.y >> 8u) & 0xFFu];
  d = fma(float(uh.z), fma(float(b2.w), float(p1.y), fma(float(b2.z), float(p1.x), fma(float(b2.y), float(p0.y), float(b2.x) * float(p0.x)))), d);
  p0 = lut2[(cw.y >> 16u) & 0xFFu];
  p1 = lut2[cw.y >> 24u];
  return fma(float(uh.w), fma(float(b3.w), float(p1.y), fma(float(b3.z), float(p1.x), fma(float(b3.y), float(p0.y), float(b3.x) * float(p0.x)))), d);
}

__attribute__((always_inline)) inline float moe9_mivfp4_dot16_f32_lut_pi64_cw(
    uint2 cw,
    uint ms_u,
    float4 x0, float4 x1, float4 x2, float4 x3,
    threadgroup const half2 *lut2) {
  const half4 uh = moe9_mivfp4_decode_u4_h4(ms_u);
  half2 p0 = lut2[cw.x & 0xFFu];
  half2 p1 = lut2[(cw.x >> 8u) & 0xFFu];
  float d = float(uh.x) * fma(x0.w, float(p1.y), fma(x0.z, float(p1.x), fma(x0.y, float(p0.y), x0.x * float(p0.x))));
  p0 = lut2[(cw.x >> 16u) & 0xFFu];
  p1 = lut2[cw.x >> 24u];
  d = fma(float(uh.y), fma(x1.w, float(p1.y), fma(x1.z, float(p1.x), fma(x1.y, float(p0.y), x1.x * float(p0.x)))), d);
  p0 = lut2[cw.y & 0xFFu];
  p1 = lut2[(cw.y >> 8u) & 0xFFu];
  d = fma(float(uh.z), fma(x2.w, float(p1.y), fma(x2.z, float(p1.x), fma(x2.y, float(p0.y), x2.x * float(p0.x)))), d);
  p0 = lut2[(cw.y >> 16u) & 0xFFu];
  p1 = lut2[cw.y >> 24u];
  return fma(float(uh.w), fma(x3.w, float(p1.y), fma(x3.z, float(p1.x), fma(x3.y, float(p0.y), x3.x * float(p0.x)))), d);
}

__attribute__((always_inline)) inline float moe9_q8_dot16_f32_cw(
    uint4 cw,
    float sc,
    float bi,
    float4 x0, float4 x1, float4 x2, float4 x3,
    float lsum16,
    float acc) {
  float d = fma(x0.x, float(as_type<half>(ushort(0x6400u | (cw.x & 0xFFu)))), 0.0f);
  d = fma(x0.y, float(as_type<half>(ushort(0x6400u | ((cw.x >> 8u) & 0xFFu)))), d);
  d = fma(x0.z, float(as_type<half>(ushort(0x6400u | ((cw.x >> 16u) & 0xFFu)))), d);
  d = fma(x0.w, float(as_type<half>(ushort(0x6400u | (cw.x >> 24u)))), d);
  d = fma(x1.x, float(as_type<half>(ushort(0x6400u | (cw.y & 0xFFu)))), d);
  d = fma(x1.y, float(as_type<half>(ushort(0x6400u | ((cw.y >> 8u) & 0xFFu)))), d);
  d = fma(x1.z, float(as_type<half>(ushort(0x6400u | ((cw.y >> 16u) & 0xFFu)))), d);
  d = fma(x1.w, float(as_type<half>(ushort(0x6400u | (cw.y >> 24u)))), d);
  d = fma(x2.x, float(as_type<half>(ushort(0x6400u | (cw.z & 0xFFu)))), d);
  d = fma(x2.y, float(as_type<half>(ushort(0x6400u | ((cw.z >> 8u) & 0xFFu)))), d);
  d = fma(x2.z, float(as_type<half>(ushort(0x6400u | ((cw.z >> 16u) & 0xFFu)))), d);
  d = fma(x2.w, float(as_type<half>(ushort(0x6400u | (cw.z >> 24u)))), d);
  d = fma(x3.x, float(as_type<half>(ushort(0x6400u | (cw.w & 0xFFu)))), d);
  d = fma(x3.y, float(as_type<half>(ushort(0x6400u | ((cw.w >> 8u) & 0xFFu)))), d);
  d = fma(x3.z, float(as_type<half>(ushort(0x6400u | ((cw.w >> 16u) & 0xFFu)))), d);
  d = fma(x3.w, float(as_type<half>(ushort(0x6400u | (cw.w >> 24u)))), d);
  return fma(sc, d, fma(bi, lsum16, acc));
}

// Zero-stack bit-exact qwen4_route_row: pure uint4 SSA registers -> 0 B stack!
inline void moe9_qwen4_route_from_coherent(
    device coherent(device) const bfloat *logits,
    device coherent(device) uint *ids,
    device coherent(device) bfloat *weights,
    uint num_experts,
    uint top_k,
    uint norm_topk_prob,
    uint lane) {
  float hi = -INFINITY;
  for (uint j = 0u; j < 16u; ++j) {
    const uint id = j * 32u + lane;
    if (id < num_experts) {
      hi = max(hi, float(logits[id]));
    }
  }
  hi = simd_max(hi);
  float total = 0.0f;
  for (uint j = 0u; j < 16u; ++j) {
    const uint id = j * 32u + lane;
    if (id < num_experts) {
      total += exp(float(logits[id]) - hi);
    }
  }
  total = simd_sum(total);
  uint4 pk0 = uint4(0u), pk1 = uint4(0u), pk2 = uint4(0u), pk3 = uint4(0u);
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 16u; ++j) {
    const uint id = j * 32u + lane;
    uint pv = 0u;
    if (id < num_experts) {
      const float prob = exp(float(logits[id]) - hi) / total;
      const uint bf = uint(as_type<ushort>(bfloat(prob)));
      pv = (bf << 16u) | (id + 1u);
    }
    if (j == 0u) pk0.x = pv;
    else if (j == 1u) pk0.y = pv;
    else if (j == 2u) pk0.z = pv;
    else if (j == 3u) pk0.w = pv;
    else if (j == 4u) pk1.x = pv;
    else if (j == 5u) pk1.y = pv;
    else if (j == 6u) pk1.z = pv;
    else if (j == 7u) pk1.w = pv;
    else if (j == 8u) pk2.x = pv;
    else if (j == 9u) pk2.y = pv;
    else if (j == 10u) pk2.z = pv;
    else if (j == 11u) pk2.w = pv;
    else if (j == 12u) pk3.x = pv;
    else if (j == 13u) pk3.y = pv;
    else if (j == 14u) pk3.z = pv;
    else pk3.w = pv;
  }
  float den = 0.0f;
  for (uint k = 0u; k < top_k; ++k) {
    const uint4 m = max(max(pk0, pk1), max(pk2, pk3));
    uint win = simd_max(max(max(m.x, m.y), max(m.z, m.w)));
    const uint id = (win & 65535u) - 1u;
    if ((id & 31u) == lane) {
      const uint s = id >> 5u;
      if (s == 0u) pk0.x = 0u;
      else if (s == 1u) pk0.y = 0u;
      else if (s == 2u) pk0.z = 0u;
      else if (s == 3u) pk0.w = 0u;
      else if (s == 4u) pk1.x = 0u;
      else if (s == 5u) pk1.y = 0u;
      else if (s == 6u) pk1.z = 0u;
      else if (s == 7u) pk1.w = 0u;
      else if (s == 8u) pk2.x = 0u;
      else if (s == 9u) pk2.y = 0u;
      else if (s == 10u) pk2.z = 0u;
      else if (s == 11u) pk2.w = 0u;
      else if (s == 12u) pk3.x = 0u;
      else if (s == 13u) pk3.y = 0u;
      else if (s == 14u) pk3.z = 0u;
      else pk3.w = 0u;
    }
    const bfloat sel_bf = as_type<bfloat>(ushort(win >> 16u));
    den += float(sel_bf);
    if (lane == 0u) {
      const uint dest = top_k - 1u - k;
      ids[dest] = id;
      weights[dest] = sel_bf;
    }
  }
  if (norm_topk_prob != 0u && lane == 0u) {
    const float den_bf = float(bfloat(den));
    for (uint k = 0u; k < top_k; ++k) {
      weights[k] = bfloat(float(weights[k]) / den_bf);
    }
  }
}

// Unique-expert plan layout inside 32 KiB sync_buf (0 B thread stack!):
//   [4096..4481] = partitioned plan (num_single, num_routed, exp[96], cnt[96], bs0[96], bs1[96])
//   [4608..4991] = temporary scratch during dedup build
constant constexpr uint kMoe9PlanOff = 4096u;
constant constexpr uint kMoe9PlanExp = kMoe9PlanOff + 2u;
constant constexpr uint kMoe9PlanCnt = kMoe9PlanOff + 98u;
constant constexpr uint kMoe9PlanBs0 = kMoe9PlanOff + 194u;
constant constexpr uint kMoe9PlanBs1 = kMoe9PlanOff + 290u;

constant constexpr uint kMoe9TmpExp = 4608u;
constant constexpr uint kMoe9TmpCnt = kMoe9TmpExp + 96u;
constant constexpr uint kMoe9TmpBs0 = kMoe9TmpExp + 192u;
constant constexpr uint kMoe9TmpBs1 = kMoe9TmpExp + 288u;

inline void moe9_build_unique_plan_to_sync(
    device coherent(device) const uint *route_ids,
    device coherent(device) const bfloat *route_scores,
    device atomic_uint *sync_buf,
    uint rows,
    uint top_k,
    uint num_experts) {
  uint num_u = 0u;
  for (uint b = 0u; b < rows; ++b) {
    for (uint s = 0u; s < top_k; ++s) {
      const ulong idx = ulong(b) * top_k + s;
      const uint e = route_ids[idx];
      const float sc = float(route_scores[idx]);
      if (e >= num_experts || sc == 0.0f) {
        continue;
      }
      uint found = num_u;
      for (uint u = 0u; u < num_u; ++u) {
        const uint ue = atomic_load_explicit(&sync_buf[kMoe9TmpExp + u], memory_order_relaxed);
        const uint uc = atomic_load_explicit(&sync_buf[kMoe9TmpCnt + u], memory_order_relaxed);
        if (ue == e && uc < 8u) {
          found = u;
          break;
        }
      }
      if (found == num_u) {
        atomic_store_explicit(&sync_buf[kMoe9TmpExp + num_u], e, memory_order_relaxed);
        atomic_store_explicit(&sync_buf[kMoe9TmpCnt + num_u], 0u, memory_order_relaxed);
        atomic_store_explicit(&sync_buf[kMoe9TmpBs0 + num_u], 0u, memory_order_relaxed);
        atomic_store_explicit(&sync_buf[kMoe9TmpBs1 + num_u], 0u, memory_order_relaxed);
        ++num_u;
      }
      const uint k = atomic_load_explicit(&sync_buf[kMoe9TmpCnt + found], memory_order_relaxed);
      atomic_store_explicit(&sync_buf[kMoe9TmpCnt + found], k + 1u, memory_order_relaxed);
      const uint tag = (b << 4u) | s;
      if (k < 4u) {
        const uint cur = atomic_load_explicit(&sync_buf[kMoe9TmpBs0 + found], memory_order_relaxed);
        atomic_store_explicit(&sync_buf[kMoe9TmpBs0 + found], cur | (tag << (k * 8u)), memory_order_relaxed);
      } else {
        const uint cur = atomic_load_explicit(&sync_buf[kMoe9TmpBs1 + found], memory_order_relaxed);
        atomic_store_explicit(&sync_buf[kMoe9TmpBs1 + found], cur | (tag << ((k - 4u) * 8u)), memory_order_relaxed);
      }
    }
  }
  uint out_idx = 0u;
  for (uint u = 0u; u < num_u; ++u) {
    const uint uc = atomic_load_explicit(&sync_buf[kMoe9TmpCnt + u], memory_order_relaxed);
    if (uc == 1u) {
      atomic_store_explicit(&sync_buf[kMoe9PlanExp + out_idx], atomic_load_explicit(&sync_buf[kMoe9TmpExp + u], memory_order_relaxed), memory_order_relaxed);
      atomic_store_explicit(&sync_buf[kMoe9PlanCnt + out_idx], 1u, memory_order_relaxed);
      atomic_store_explicit(&sync_buf[kMoe9PlanBs0 + out_idx], atomic_load_explicit(&sync_buf[kMoe9TmpBs0 + u], memory_order_relaxed), memory_order_relaxed);
      atomic_store_explicit(&sync_buf[kMoe9PlanBs1 + out_idx], 0u, memory_order_relaxed);
      ++out_idx;
    }
  }
  const uint num_single = out_idx;
  for (uint u = 0u; u < num_u; ++u) {
    const uint uc = atomic_load_explicit(&sync_buf[kMoe9TmpCnt + u], memory_order_relaxed);
    if (uc >= 2u) {
      atomic_store_explicit(&sync_buf[kMoe9PlanExp + out_idx], atomic_load_explicit(&sync_buf[kMoe9TmpExp + u], memory_order_relaxed), memory_order_relaxed);
      atomic_store_explicit(&sync_buf[kMoe9PlanCnt + out_idx], uc, memory_order_relaxed);
      atomic_store_explicit(&sync_buf[kMoe9PlanBs0 + out_idx], atomic_load_explicit(&sync_buf[kMoe9TmpBs0 + u], memory_order_relaxed), memory_order_relaxed);
      atomic_store_explicit(&sync_buf[kMoe9PlanBs1 + out_idx], atomic_load_explicit(&sync_buf[kMoe9TmpBs1 + u], memory_order_relaxed), memory_order_relaxed);
      ++out_idx;
    }
  }
  atomic_store_explicit(&sync_buf[kMoe9PlanOff + 0u], num_single, memory_order_relaxed);
  atomic_store_explicit(&sync_buf[kMoe9PlanOff + 1u], out_idx, memory_order_relaxed);
}

__attribute__((always_inline)) inline float moe9_p0_q8_dot_row(
    device const bfloat *norm,
    uint bb, uint h, uint cur_g, uint k_l, bool lane_v2,
    uint4 cw, float sc, float bi, float acc_in) {
  device const bfloat4 *xb4 =
      reinterpret_cast<device const bfloat4 *>(norm + ulong(bb) * h + ulong(cur_g) * 64ul);
  float4 x0, x1, x2, x3;
  if (lane_v2) {
    x0 = float4(xb4[0u + k_l]); x1 = float4(xb4[4u + k_l]);
    x2 = float4(xb4[8u + k_l]); x3 = float4(xb4[12u + k_l]);
  } else {
    x0 = float4(xb4[k_l * 4u + 0u]); x1 = float4(xb4[k_l * 4u + 1u]);
    x2 = float4(xb4[k_l * 4u + 2u]); x3 = float4(xb4[k_l * 4u + 3u]);
  }
  const float4 xs = (x0 + x1) + (x2 + x3);
  return moe9_q8_dot16_f32_cw(cw, sc, bi, x0, x1, x2, x3, (xs.x + xs.y) + (xs.z + xs.w), acc_in);
}

__attribute__((always_inline)) inline float moe9_p0_bf16_dot_row(
    device const bfloat *norm,
    uint bb, uint h, uint col,
    float4 w0, float4 w1, float4 w2, float4 w3, float acc_in) {
  device const bfloat4 *xb4 =
      reinterpret_cast<device const bfloat4 *>(norm + ulong(bb) * h + col);
  const float4 x0 = float4(xb4[0]), x1 = float4(xb4[1]), x2 = float4(xb4[2]), x3 = float4(xb4[3]);
  float t = fma(x0.x, w0.x, fma(x0.y, w0.y, fma(x0.z, w0.z, fma(x0.w, w0.w, acc_in))));
  t = fma(x1.x, w1.x, fma(x1.y, w1.y, fma(x1.z, w1.z, fma(x1.w, w1.w, t))));
  t = fma(x2.x, w2.x, fma(x2.y, w2.y, fma(x2.z, w2.z, fma(x2.w, w2.w, t))));
  return fma(x3.x, w3.x, fma(x3.y, w3.y, fma(x3.z, w3.z, fma(x3.w, w3.w, t))));
}

// Phase 0: Router [num_experts, h] + SharedGate [1, h] (0-stack SSA scalars!)
template <uint NUM_SG, bool ONLY_T1>
inline void moe9_fused_phase0_router_sgate(
    device const bfloat *norm,
    device const uchar *r_codes,
    device const uchar *r_aux0,
    device const uchar *r_aux1,
    device const uchar *sg_codes,
    device const uchar *sg_aux0,
    device const uchar *sg_aux1,
    device coherent(device) bfloat *router_logits,
    device coherent(device) bfloat *shared_gate_out,
    constant Moe9FusedAllParams &p,
    uint tg_id,
    uint sg,
    uint lane) {
  const uint num_tasks = p.num_experts + ((p.sgate_mode != 0u) ? 1u : 0u);
  const uint total_sgs = p.grid_tgs * NUM_SG;
  const uint groups64 = p.h >> 6u;
  const uint g_full8 = groups64 & ~7u;
  const uint striped_sg = sg * p.grid_tgs + tg_id;

  for (uint task = striped_sg; task < num_tasks; task += total_sgs) {
    if (task < p.num_experts) {
      const uint row = task;
      if (ONLY_T1 || p.rows == 1u) {
        float acc = 0.0f;
        if (p.router_mode == 1u) {
          device const uint *sb = reinterpret_cast<device const uint *>(r_aux0);
          const uint tile_n = row >> 4u;
          const uint rn = row & 15u;
          const ulong tile_base = ulong(tile_n) * groups64;
          const ulong sb_stride = ulong(max(p.router_pad_n, 16u));
          const uint g_sub = lane >> 2u;
          const uint k_l = lane & 3u;
          if ((p.router_gs >> 31u) != 0u) {
            for (uint g = 0u; g < g_full8; g += 8u) {
              const uint cur_g = g + g_sub;
              device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(norm + ulong(cur_g) * 64ul);
              const float4 x0 = float4(xb4[0u + k_l]), x1 = float4(xb4[4u + k_l]);
              const float4 x2 = float4(xb4[8u + k_l]), x3 = float4(xb4[12u + k_l]);
              const float4 xs = (x0 + x1) + (x2 + x3);
              device const uchar *c_row = r_codes + (tile_base + ulong(cur_g)) * 1024ul + ulong(rn) * 64ul;
              acc = moe9_q8_dot16_f32_pi64(c_row, k_l, sb[ulong(cur_g) * sb_stride + ulong(row)], x0, x1, x2, x3, (xs.x + xs.y) + (xs.z + xs.w), acc);
            }
            if (g_full8 < groups64 && (g_full8 + g_sub) < groups64) {
              const uint cur_g = g_full8 + g_sub;
              device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(norm + ulong(cur_g) * 64ul);
              const float4 x0 = float4(xb4[0u + k_l]), x1 = float4(xb4[4u + k_l]);
              const float4 x2 = float4(xb4[8u + k_l]), x3 = float4(xb4[12u + k_l]);
              const float4 xs = (x0 + x1) + (x2 + x3);
              device const uchar *c_row = r_codes + (tile_base + ulong(cur_g)) * 1024ul + ulong(rn) * 64ul;
              acc = moe9_q8_dot16_f32_pi64(c_row, k_l, sb[ulong(cur_g) * sb_stride + ulong(row)], x0, x1, x2, x3, (xs.x + xs.y) + (xs.z + xs.w), acc);
            }
          } else {
            for (uint g = 0u; g < groups64; g += 8u) {
              const uint cur_g = g + g_sub;
              if (cur_g < groups64) {
                const uint4 cw = reinterpret_cast<device const uint4 *>(r_codes + (tile_base + ulong(cur_g)) * 1024ul + ulong(rn) * 64ul)[k_l];
                const uint sbp = sb[ulong(cur_g) * sb_stride + ulong(row)];
                const float sc = as_type<float>((sbp & 0xFFFFu) << 16u);
                const float bi = as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
                acc = moe9_p0_q8_dot_row(norm, 0u, p.h, cur_g, k_l, false, cw, sc, bi, acc);
              }
            }
          }
        } else if (p.router_mode == 2u) {
          const uint gs = ((p.router_gs & 0x7FFFFFFFu) == 128u) ? 128u : 64u;
          const uint sb_stride = p.router_pad_k / gs;
          device const bfloat *scales = reinterpret_cast<device const bfloat *>(r_aux0);
          device const bfloat *biases = reinterpret_cast<device const bfloat *>(r_aux1);
          device const uchar *r_row = r_codes + ulong(row) * p.router_pad_k;
          const uint g_sub = lane >> 2u;
          const uint k_l = lane & 3u;
          for (uint g = 0u; g < groups64; g += 8u) {
            const uint cur_g = g + g_sub;
            if (cur_g < groups64) {
              const uint col = cur_g * 64u + k_l * 16u;
              const uint g_src = (gs == 128u) ? (cur_g >> 1u) : cur_g;
              const uint4 cw = *reinterpret_cast<device const uint4 *>(r_row + col);
              const float sc = float(scales[ulong(row) * sb_stride + g_src]);
              const float bi = float(biases[ulong(row) * sb_stride + g_src]) - 1024.0f * sc;
              acc = moe9_p0_q8_dot_row(norm, 0u, p.h, cur_g, k_l, false, cw, sc, bi, acc);
            }
          }
        } else {
          device const bfloat *rw = reinterpret_cast<device const bfloat *>(r_codes) + ulong(row) * p.h;
          const uint g_sub = lane >> 3u;
          const uint k_l = lane & 7u;
          for (uint g = 0u; g < groups64; g += 4u) {
            const uint cur_g = g + g_sub;
            if (cur_g < groups64) {
              const uint col = cur_g * 64u + k_l * 8u;
              device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(norm + col);
              device const bfloat4 *wb4 = reinterpret_cast<device const bfloat4 *>(rw + col);
              const float4 xf0 = float4(xb4[0]), xf1 = float4(xb4[1]);
              const float4 wf0 = float4(wb4[0]), wf1 = float4(wb4[1]);
              acc = fma(xf0.x, wf0.x, fma(xf0.y, wf0.y, fma(xf0.z, wf0.z, fma(xf0.w, wf0.w, acc))));
              acc = fma(xf1.x, wf1.x, fma(xf1.y, wf1.y, fma(xf1.z, wf1.z, fma(xf1.w, wf1.w, acc))));
            }
          }
        }
        const float v = simd_sum(acc);
        if (lane == 0u) {
          router_logits[row] = bfloat(v);
        }
      } else if constexpr (!ONLY_T1) {
        for (uint b0 = 0u; b0 < p.rows; b0 += 4u) {
          const uint nc = min(4u, p.rows - b0);
          float4 acc4 = float4(0.0f);
          const uint g_sub = lane >> 2u;
          const uint k_l = lane & 3u;
          const bool r_lane_v2 = (p.router_mode == 1u) && ((p.router_gs >> 31u) != 0u);
          if (p.router_mode == 1u || p.router_mode == 2u) {
            const uint gs = ((p.router_gs & 0x7FFFFFFFu) == 128u) ? 128u : 64u;
            const ulong sb_stride = (p.router_mode == 1u) ? ulong(max(p.router_pad_n, 16u)) : ulong(p.router_pad_k / gs);
            const ulong tile_base = ulong(row >> 4u) * groups64;
            const uint rn = row & 15u;
            for (uint g = 0u; g < groups64; g += 8u) {
              const uint cur_g = g + g_sub;
              if (cur_g < groups64) {
                uint4 cw;
                float sc, bi;
                if (p.router_mode == 1u) {
                  cw = reinterpret_cast<device const uint4 *>(r_codes + (tile_base + ulong(cur_g)) * 1024ul + ulong(rn) * 64ul)[k_l];
                  const uint sbp = reinterpret_cast<device const uint *>(r_aux0)[ulong(cur_g) * sb_stride + ulong(row)];
                  sc = as_type<float>((sbp & 0xFFFFu) << 16u);
                  bi = as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
                } else {
                  const uint col = cur_g * 64u + k_l * 16u;
                  const uint g_src = (gs == 128u) ? (cur_g >> 1u) : cur_g;
                  cw = *reinterpret_cast<device const uint4 *>(r_codes + ulong(row) * p.router_pad_k + col);
                  sc = float(reinterpret_cast<device const bfloat *>(r_aux0)[ulong(row) * sb_stride + g_src]);
                  bi = float(reinterpret_cast<device const bfloat *>(r_aux1)[ulong(row) * sb_stride + g_src]) - 1024.0f * sc;
                }
                acc4.x = moe9_p0_q8_dot_row(norm, b0 + 0u, p.h, cur_g, k_l, r_lane_v2, cw, sc, bi, acc4.x);
                if (nc > 1u) acc4.y = moe9_p0_q8_dot_row(norm, b0 + 1u, p.h, cur_g, k_l, r_lane_v2, cw, sc, bi, acc4.y);
                if (nc > 2u) acc4.z = moe9_p0_q8_dot_row(norm, b0 + 2u, p.h, cur_g, k_l, r_lane_v2, cw, sc, bi, acc4.z);
                if (nc > 3u) acc4.w = moe9_p0_q8_dot_row(norm, b0 + 3u, p.h, cur_g, k_l, r_lane_v2, cw, sc, bi, acc4.w);
              }
            }
          } else {
            device const bfloat *rw = reinterpret_cast<device const bfloat *>(r_codes) + ulong(row) * p.h;
            for (uint g = 0u; g < groups64; g += 8u) {
              const uint cur_g = g + g_sub;
              if (cur_g < groups64) {
                const uint col = cur_g * 64u + k_l * 16u;
                device const bfloat4 *wb4 = reinterpret_cast<device const bfloat4 *>(rw + col);
                const float4 w0 = float4(wb4[0]), w1 = float4(wb4[1]), w2 = float4(wb4[2]), w3 = float4(wb4[3]);
                acc4.x = moe9_p0_bf16_dot_row(norm, b0 + 0u, p.h, col, w0, w1, w2, w3, acc4.x);
                if (nc > 1u) acc4.y = moe9_p0_bf16_dot_row(norm, b0 + 1u, p.h, col, w0, w1, w2, w3, acc4.y);
                if (nc > 2u) acc4.z = moe9_p0_bf16_dot_row(norm, b0 + 2u, p.h, col, w0, w1, w2, w3, acc4.z);
                if (nc > 3u) acc4.w = moe9_p0_bf16_dot_row(norm, b0 + 3u, p.h, col, w0, w1, w2, w3, acc4.w);
              }
            }
          }
          const float v0 = simd_sum(acc4.x);
          const float v1 = (nc > 1u) ? simd_sum(acc4.y) : 0.0f;
          const float v2 = (nc > 2u) ? simd_sum(acc4.z) : 0.0f;
          const float v3 = (nc > 3u) ? simd_sum(acc4.w) : 0.0f;
          if (lane == 0u) {
            router_logits[ulong(b0 + 0u) * p.num_experts + row] = bfloat(v0);
            if (nc > 1u) router_logits[ulong(b0 + 1u) * p.num_experts + row] = bfloat(v1);
            if (nc > 2u) router_logits[ulong(b0 + 2u) * p.num_experts + row] = bfloat(v2);
            if (nc > 3u) router_logits[ulong(b0 + 3u) * p.num_experts + row] = bfloat(v3);
          }
        }
      }
    } else {
      const uint g_sub = lane >> 2u;
      const uint k_l = lane & 3u;
      const uint r_max = ONLY_T1 ? 1u : p.rows;
      for (uint b0 = 0u; b0 < r_max; b0 += 4u) {
        const uint nc = ONLY_T1 ? 1u : min(4u, r_max - b0);
        float4 acc4 = float4(0.0f);
        if (p.sgate_mode == 2u || p.sgate_mode == 3u) {
          const bool lane_v2 = (p.sgate_mode == 2u) && ((p.sgate_gs >> 31u) != 0u);
          const uint pad_n = max(p.sgate_pad_n, 16u);
          const uint gs_s = ((p.sgate_gs & 0x7FFFFFFFu) == 128u) ? 128u : 64u;
          for (uint g = 0u; g < groups64; g += 8u) {
            const uint cur_g = g + g_sub;
            if (cur_g < groups64) {
              uint4 cw;
              float sc, bi;
              if (p.sgate_mode == 2u) {
                cw = reinterpret_cast<device const uint4 *>(sg_codes + ulong(cur_g) * 1024ul)[k_l];
                const uint sbp = reinterpret_cast<device const uint *>(sg_aux0)[ulong(cur_g) * pad_n];
                sc = as_type<float>((sbp & 0xFFFFu) << 16u);
                bi = as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
              } else {
                const uint col = cur_g * 64u + k_l * 16u;
                const uint g_src = (gs_s == 128u) ? (cur_g >> 1u) : cur_g;
                cw = *reinterpret_cast<device const uint4 *>(sg_codes + col);
                sc = float(reinterpret_cast<device const bfloat *>(sg_aux0)[g_src]);
                bi = float(reinterpret_cast<device const bfloat *>(sg_aux1)[g_src]) - 1024.0f * sc;
              }
              acc4.x = moe9_p0_q8_dot_row(norm, b0 + 0u, p.h, cur_g, k_l, lane_v2, cw, sc, bi, acc4.x);
              if constexpr (!ONLY_T1) {
                if (nc > 1u) acc4.y = moe9_p0_q8_dot_row(norm, b0 + 1u, p.h, cur_g, k_l, lane_v2, cw, sc, bi, acc4.y);
                if (nc > 2u) acc4.z = moe9_p0_q8_dot_row(norm, b0 + 2u, p.h, cur_g, k_l, lane_v2, cw, sc, bi, acc4.z);
                if (nc > 3u) acc4.w = moe9_p0_q8_dot_row(norm, b0 + 3u, p.h, cur_g, k_l, lane_v2, cw, sc, bi, acc4.w);
              }
            }
          }
        } else if (p.sgate_mode == 1u) {
          device const bfloat *sgw = reinterpret_cast<device const bfloat *>(sg_codes);
          for (uint g = 0u; g < groups64; g += 8u) {
            const uint cur_g = g + g_sub;
            if (cur_g < groups64) {
              const uint col = cur_g * 64u + k_l * 16u;
              device const bfloat4 *wb4 = reinterpret_cast<device const bfloat4 *>(sgw + col);
              const float4 w0 = float4(wb4[0]), w1 = float4(wb4[1]), w2 = float4(wb4[2]), w3 = float4(wb4[3]);
              acc4.x = moe9_p0_bf16_dot_row(norm, b0 + 0u, p.h, col, w0, w1, w2, w3, acc4.x);
              if constexpr (!ONLY_T1) {
                if (nc > 1u) acc4.y = moe9_p0_bf16_dot_row(norm, b0 + 1u, p.h, col, w0, w1, w2, w3, acc4.y);
                if (nc > 2u) acc4.z = moe9_p0_bf16_dot_row(norm, b0 + 2u, p.h, col, w0, w1, w2, w3, acc4.z);
                if (nc > 3u) acc4.w = moe9_p0_bf16_dot_row(norm, b0 + 3u, p.h, col, w0, w1, w2, w3, acc4.w);
              }
            }
          }
        }
        const float v0 = simd_sum(acc4.x);
        if constexpr (ONLY_T1) {
          if (lane == 0u) shared_gate_out[0] = bfloat(v0);
        } else {
          const float v1 = (nc > 1u) ? simd_sum(acc4.y) : 0.0f;
          const float v2 = (nc > 2u) ? simd_sum(acc4.z) : 0.0f;
          const float v3 = (nc > 3u) ? simd_sum(acc4.w) : 0.0f;
          if (lane == 0u) {
            shared_gate_out[b0 + 0u] = bfloat(v0);
            if (nc > 1u) shared_gate_out[b0 + 1u] = bfloat(v1);
            if (nc > 2u) shared_gate_out[b0 + 2u] = bfloat(v2);
            if (nc > 3u) shared_gate_out[b0 + 3u] = bfloat(v3);
          }
        }
      }
    }
  }
}

// Phase 1 single-token SwiGLU work item (pure float4 SSA -> 0 B stack!)
template <uint Codebook, bool PreTiled, uint ROWS_SG, bool Colocated = false>
inline void moe9_fused_swiglu_1tok_sg(
    device const bfloat *x_row,
    device const uchar *routed_gc,
    device const uint *routed_gms,
    device const uchar *routed_uc,
    device const uint *routed_ums,
    device const uchar *shared_gc,
    device const uint *shared_gms,
    device const uchar *shared_uc,
    device const uint *shared_ums,
    device coherent(device) bfloat *mid_slot_out,
    threadgroup const half2 *lut2,
    uint is_shared,
    uint exp_id,
    uint tile_n,
    uint rn0,
    uint row_sg,
    uint f,
    uint h,
    uint padded_f,
    uint tiles_f,
    uint r_groups,
    uint s_groups,
    uint up_shared_mode,
    uint lane) {
  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  const uint groups = h >> 6u;
  const uint g_full = groups & ~7u;
  float4 ag = float4(0.0f);
  float4 au = float4(0.0f);

  if (is_shared == 0u) {
    if constexpr (PreTiled) {
      const ulong base_idx = (ulong(exp_id) * ulong(tiles_f) + ulong(tile_n)) * ulong(r_groups) + ulong(g_sub);
      const ulong n_r4 = ulong(padded_f >> 2u);
      device const uchar *gc_p = Colocated
          ? (routed_gc + base_idx * 1024ul + ulong(rn0) * 32ul)
          : (routed_gc + base_idx * 512ul + ulong(rn0) * 32ul);
      device const uchar *uc_p = Colocated
          ? (gc_p + 512ul)
          : (routed_uc + base_idx * 512ul + ulong(rn0) * 32ul);
      device const uint *gms_p = Colocated
          ? (routed_gms + ((ulong(exp_id) * ulong(r_groups) + ulong(g_sub)) * n_r4 + ulong(row_sg >> 2u)) * 8ul + ulong(row_sg & 3u))
          : (routed_gms + (ulong(exp_id) * ulong(r_groups) + ulong(g_sub)) * ulong(padded_f) + ulong(row_sg));
      device const uint *ums_p = Colocated
          ? (gms_p + 4ul)
          : (routed_ums + (ulong(exp_id) * ulong(r_groups) + ulong(g_sub)) * ulong(padded_f) + ulong(row_sg));
      if constexpr (Colocated) {
        (void)routed_uc;
        (void)routed_ums;
      }
      const ulong c_step = Colocated ? 8192ul : 4096ul;
      const ulong ms_step = Colocated ? (8ul * n_r4 * 8ul) : (8ul * ulong(padded_f));
      for (uint g = 0u; g < g_full; g += 8u) {
        device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x_row + ulong(g + g_sub) * 64ul);
        const float4 x0 = float4(xb4[0u + k_l]);
        const float4 x1 = float4(xb4[4u + k_l]);
        const float4 x2 = float4(xb4[8u + k_l]);
        const float4 x3 = float4(xb4[12u + k_l]);
        if constexpr (ROWS_SG == 2u) {
          const uint2 gp2 = *reinterpret_cast<device const uint2 *>(gms_p);
          const uint2 up2 = *reinterpret_cast<device const uint2 *>(ums_p);
          const uint2 gcw0 = reinterpret_cast<device const uint2 *>(gc_p + 0ul)[k_l];
          const uint2 ucw0 = reinterpret_cast<device const uint2 *>(uc_p + 0ul)[k_l];
          const uint2 gcw1 = reinterpret_cast<device const uint2 *>(gc_p + 32ul)[k_l];
          const uint2 ucw1 = reinterpret_cast<device const uint2 *>(uc_p + 32ul)[k_l];
          ag.x = fma(as_type<float>((gp2.x & 0xFFFFu) << 16u), moe9_mivfp4_dot16_f32_lut_pi64_cw(gcw0, gp2.x, x0, x1, x2, x3, lut2), ag.x);
          au.x = fma(as_type<float>((up2.x & 0xFFFFu) << 16u), moe9_mivfp4_dot16_f32_lut_pi64_cw(ucw0, up2.x, x0, x1, x2, x3, lut2), au.x);
          ag.y = fma(as_type<float>((gp2.y & 0xFFFFu) << 16u), moe9_mivfp4_dot16_f32_lut_pi64_cw(gcw1, gp2.y, x0, x1, x2, x3, lut2), ag.y);
          au.y = fma(as_type<float>((up2.y & 0xFFFFu) << 16u), moe9_mivfp4_dot16_f32_lut_pi64_cw(ucw1, up2.y, x0, x1, x2, x3, lut2), au.y);
        } else {
          const uint4 gp4 = *reinterpret_cast<device const uint4 *>(gms_p);
          const uint4 up4 = *reinterpret_cast<device const uint4 *>(ums_p);
          {
            const uint2 gcw0 = reinterpret_cast<device const uint2 *>(gc_p + 0ul)[k_l];
            const uint2 ucw0 = reinterpret_cast<device const uint2 *>(uc_p + 0ul)[k_l];
            const uint2 gcw1 = reinterpret_cast<device const uint2 *>(gc_p + 32ul)[k_l];
            const uint2 ucw1 = reinterpret_cast<device const uint2 *>(uc_p + 32ul)[k_l];
            ag.x = fma(as_type<float>((gp4.x & 0xFFFFu) << 16u), moe9_mivfp4_dot16_f32_lut_pi64_cw(gcw0, gp4.x, x0, x1, x2, x3, lut2), ag.x);
            au.x = fma(as_type<float>((up4.x & 0xFFFFu) << 16u), moe9_mivfp4_dot16_f32_lut_pi64_cw(ucw0, up4.x, x0, x1, x2, x3, lut2), au.x);
            ag.y = fma(as_type<float>((gp4.y & 0xFFFFu) << 16u), moe9_mivfp4_dot16_f32_lut_pi64_cw(gcw1, gp4.y, x0, x1, x2, x3, lut2), ag.y);
            au.y = fma(as_type<float>((up4.y & 0xFFFFu) << 16u), moe9_mivfp4_dot16_f32_lut_pi64_cw(ucw1, up4.y, x0, x1, x2, x3, lut2), au.y);
          }
          {
            const uint2 gcw2 = reinterpret_cast<device const uint2 *>(gc_p + 64ul)[k_l];
            const uint2 ucw2 = reinterpret_cast<device const uint2 *>(uc_p + 64ul)[k_l];
            const uint2 gcw3 = reinterpret_cast<device const uint2 *>(gc_p + 96ul)[k_l];
            const uint2 ucw3 = reinterpret_cast<device const uint2 *>(uc_p + 96ul)[k_l];
            ag.z = fma(as_type<float>((gp4.z & 0xFFFFu) << 16u), moe9_mivfp4_dot16_f32_lut_pi64_cw(gcw2, gp4.z, x0, x1, x2, x3, lut2), ag.z);
            au.z = fma(as_type<float>((up4.z & 0xFFFFu) << 16u), moe9_mivfp4_dot16_f32_lut_pi64_cw(ucw2, up4.z, x0, x1, x2, x3, lut2), au.z);
            ag.w = fma(as_type<float>((gp4.w & 0xFFFFu) << 16u), moe9_mivfp4_dot16_f32_lut_pi64_cw(gcw3, gp4.w, x0, x1, x2, x3, lut2), ag.w);
            au.w = fma(as_type<float>((up4.w & 0xFFFFu) << 16u), moe9_mivfp4_dot16_f32_lut_pi64_cw(ucw3, up4.w, x0, x1, x2, x3, lut2), au.w);
          }
        }
        gc_p += c_step;
        uc_p += c_step;
        gms_p += ms_step;
        ums_p += ms_step;
      }
      if (g_full < groups && (g_full + g_sub) < groups) {
        device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x_row + ulong(g_full + g_sub) * 64ul);
        const bfloat4 b0 = xb4[0u + k_l], b1 = xb4[4u + k_l], b2 = xb4[8u + k_l], b3 = xb4[12u + k_l];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < ROWS_SG; ++r) {
          const uint gp = gms_p[r];
          const uint up = ums_p[r];
          ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u), moe9_mivfp4_dot16_bf4_lut_pi64(gc_p + ulong(r) * 32ul, k_l, gp, b0, b1, b2, b3, lut2), ag[r]);
          au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u), moe9_mivfp4_dot16_bf4_lut_pi64(uc_p + ulong(r) * 32ul, k_l, up, b0, b1, b2, b3, lut2), au[r]);
        }
      }
    } else {
      const ulong r_row0 = ulong(exp_id) * f + row_sg;
      const ulong r_stride = ulong(r_groups) * 32ul;
      for (uint g = 0u; g < groups; g += 8u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups) {
          device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
          const bfloat4 b0 = xb4[k_l * 4u + 0u], b1 = xb4[k_l * 4u + 1u];
          const bfloat4 b2 = xb4[k_l * 4u + 2u], b3 = xb4[k_l * 4u + 3u];
          #pragma clang loop unroll(full)
          for (uint r = 0u; r < ROWS_SG; ++r) {
            const ulong rr = r_row0 + r;
            const uint gp = routed_gms[rr * r_groups + cur_g];
            const uint up = routed_ums[rr * r_groups + cur_g];
            ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u), moe9_mivfp4_dot16_bf4_lut_linear(routed_gc + rr * r_stride + cur_g * 32ul, k_l, gp, b0, b1, b2, b3, lut2), ag[r]);
            au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u), moe9_mivfp4_dot16_bf4_lut_linear(routed_uc + rr * r_stride + cur_g * 32ul, k_l, up, b0, b1, b2, b3, lut2), au[r]);
          }
        }
      }
    }
  } else if (up_shared_mode == 3u) {
    const ulong tile_base = ulong(tile_n) * ulong(s_groups);
    for (uint g = 0u; g < groups; g += 8u) {
      const uint cur_g = g + g_sub;
      if (cur_g < groups) {
        device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
        const float4 x0 = float4(xb4[0u + k_l]), x1 = float4(xb4[4u + k_l]);
        const float4 x2 = float4(xb4[8u + k_l]), x3 = float4(xb4[12u + k_l]);
        const float4 xs = (x0 + x1) + (x2 + x3);
        const float lsum16 = (xs.x + xs.y) + (xs.z + xs.w);
        const ulong idx = tile_base + ulong(cur_g);
        const ulong sb_off = ulong(cur_g) * ulong(padded_f) + ulong(row_sg);
        device const uchar *gc_t = shared_gc + idx * 1024ul;
        device const uchar *uc_t = shared_uc + idx * 1024ul;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < ROWS_SG; ++r) {
          ag[r] = moe9_q8_dot16_f32_pi64(gc_t + ulong(rn0 + r) * 64ul, k_l, shared_gms[sb_off + r], x0, x1, x2, x3, lsum16, ag[r]);
          au[r] = moe9_q8_dot16_f32_pi64(uc_t + ulong(rn0 + r) * 64ul, k_l, shared_ums[sb_off + r], x0, x1, x2, x3, lsum16, au[r]);
        }
      }
    }
  } else if (up_shared_mode == 1u) {
    const ulong base_idx = ulong(tile_n) * ulong(s_groups) + ulong(g_sub);
    device const uchar *gc_p = shared_gc + base_idx * 512ul + ulong(rn0) * 32ul;
    device const uchar *uc_p = shared_uc + base_idx * 512ul + ulong(rn0) * 32ul;
    device const uint *gms_p = shared_gms + ulong(g_sub) * ulong(padded_f) + ulong(row_sg);
    device const uint *ums_p = shared_ums + ulong(g_sub) * ulong(padded_f) + ulong(row_sg);
    const ulong ms_step = 8ul * ulong(padded_f);
    for (uint g = 0u; g < g_full; g += 8u) {
      device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x_row + ulong(g + g_sub) * 64ul);
      const bfloat4 b0 = xb4[0u + k_l], b1 = xb4[4u + k_l], b2 = xb4[8u + k_l], b3 = xb4[12u + k_l];
      if constexpr (ROWS_SG == 2u) {
        const uint2 gp2 = *reinterpret_cast<device const uint2 *>(gms_p);
        const uint2 up2 = *reinterpret_cast<device const uint2 *>(ums_p);
        const uint2 gcw0 = reinterpret_cast<device const uint2 *>(gc_p + 0ul)[k_l];
        const uint2 ucw0 = reinterpret_cast<device const uint2 *>(uc_p + 0ul)[k_l];
        const uint2 gcw1 = reinterpret_cast<device const uint2 *>(gc_p + 32ul)[k_l];
        const uint2 ucw1 = reinterpret_cast<device const uint2 *>(uc_p + 32ul)[k_l];
        ag.x = fma(as_type<float>((gp2.x & 0xFFFFu) << 16u), moe9_mivfp4_dot16_bf4_lut_pi64_cw(gcw0, gp2.x, b0, b1, b2, b3, lut2), ag.x);
        au.x = fma(as_type<float>((up2.x & 0xFFFFu) << 16u), moe9_mivfp4_dot16_bf4_lut_pi64_cw(ucw0, up2.x, b0, b1, b2, b3, lut2), au.x);
        ag.y = fma(as_type<float>((gp2.y & 0xFFFFu) << 16u), moe9_mivfp4_dot16_bf4_lut_pi64_cw(gcw1, gp2.y, b0, b1, b2, b3, lut2), ag.y);
        au.y = fma(as_type<float>((up2.y & 0xFFFFu) << 16u), moe9_mivfp4_dot16_bf4_lut_pi64_cw(ucw1, up2.y, b0, b1, b2, b3, lut2), au.y);
      } else {
        const uint4 gp4 = *reinterpret_cast<device const uint4 *>(gms_p);
        const uint4 up4 = *reinterpret_cast<device const uint4 *>(ums_p);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
          const uint gp = gp4[r];
          const uint up = up4[r];
          ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u), moe9_mivfp4_dot16_bf4_lut_pi64(gc_p + ulong(r) * 32ul, k_l, gp, b0, b1, b2, b3, lut2), ag[r]);
          au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u), moe9_mivfp4_dot16_bf4_lut_pi64(uc_p + ulong(r) * 32ul, k_l, up, b0, b1, b2, b3, lut2), au[r]);
        }
      }
      gc_p += 4096ul;
      uc_p += 4096ul;
      gms_p += ms_step;
      ums_p += ms_step;
    }
    if (g_full < groups && (g_full + g_sub) < groups) {
      device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x_row + ulong(g_full + g_sub) * 64ul);
      const bfloat4 b0 = xb4[0u + k_l], b1 = xb4[4u + k_l], b2 = xb4[8u + k_l], b3 = xb4[12u + k_l];
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < ROWS_SG; ++r) {
        const uint gp = gms_p[r];
        const uint up = ums_p[r];
        ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u), moe9_mivfp4_dot16_bf4_lut_pi64(gc_p + ulong(r) * 32ul, k_l, gp, b0, b1, b2, b3, lut2), ag[r]);
        au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u), moe9_mivfp4_dot16_bf4_lut_pi64(uc_p + ulong(r) * 32ul, k_l, up, b0, b1, b2, b3, lut2), au[r]);
      }
    }
  } else if (up_shared_mode == 2u) {
    constexpr uint kOtherCb = (Codebook == 0u) ? 1u : 0u;
    const ulong tile_base = ulong(tile_n) * ulong(s_groups);
    for (uint g = 0u; g < groups; g += 8u) {
      const uint cur_g = g + g_sub;
      if (cur_g < groups) {
        device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
        const float4 x0 = float4(xb4[0u + k_l]), x1 = float4(xb4[4u + k_l]);
        const float4 x2 = float4(xb4[8u + k_l]), x3 = float4(xb4[12u + k_l]);
        const ulong idx = tile_base + ulong(cur_g);
        const ulong ms_off = ulong(cur_g) * ulong(padded_f) + ulong(row_sg);
        device const uchar *gc_t = shared_gc + idx * 512ul;
        device const uchar *uc_t = shared_uc + idx * 512ul;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < ROWS_SG; ++r) {
          const uint gp = shared_gms[ms_off + r];
          const uint up = shared_ums[ms_off + r];
          ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u), moe9_mivfp4_dot16_f32_other_pi64<kOtherCb>(gc_t + ulong(rn0 + r) * 32ul, k_l, gp, x0, x1, x2, x3), ag[r]);
          au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u), moe9_mivfp4_dot16_f32_other_pi64<kOtherCb>(uc_t + ulong(rn0 + r) * 32ul, k_l, up, x0, x1, x2, x3), au[r]);
        }
      }
    }
  } else {
    const ulong s_stride = ulong(s_groups) * 32ul;
    for (uint g = 0u; g < groups; g += 8u) {
      const uint cur_g = g + g_sub;
      if (cur_g < groups) {
        device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
        const bfloat4 b0 = xb4[k_l * 4u + 0u], b1 = xb4[k_l * 4u + 1u];
        const bfloat4 b2 = xb4[k_l * 4u + 2u], b3 = xb4[k_l * 4u + 3u];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < ROWS_SG; ++r) {
          const ulong rr = ulong(row_sg + r);
          const uint gp = shared_gms[rr * s_groups + cur_g];
          const uint up = shared_ums[rr * s_groups + cur_g];
          ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u), moe9_mivfp4_dot16_bf4_lut_linear(shared_gc + rr * s_stride + cur_g * 32ul, k_l, gp, b0, b1, b2, b3, lut2), ag[r]);
          au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u), moe9_mivfp4_dot16_bf4_lut_linear(shared_uc + rr * s_stride + cur_g * 32ul, k_l, up, b0, b1, b2, b3, lut2), au[r]);
        }
      }
    }
  }

  if constexpr (ROWS_SG == 4u) {
    bfloat4 out4;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
      const float gsum = simd_sum(ag[r]);
      const float usum = simd_sum(au[r]);
      out4[r] = bfloat(nax_silu_f32(float(bfloat(gsum))) * float(bfloat(usum)));
    }
    if (lane == 0u) {
      *reinterpret_cast<device coherent(device) bfloat4 *>(mid_slot_out + row_sg) = out4;
    }
  } else {
    bfloat2 out2;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 2u; ++r) {
      const float gsum = simd_sum(ag[r]);
      const float usum = simd_sum(au[r]);
      out2[r] = bfloat(nax_silu_f32(float(bfloat(gsum))) * float(bfloat(usum)));
    }
    if (lane == 0u) {
      *reinterpret_cast<device coherent(device) bfloat2 *>(mid_slot_out + row_sg) = out2;
    }
  }
}

// Phase 1 multi-token (nc = 2..4) SwiGLU weight-sharing helper:
// Processes 2 rows at once (1 pass for t512 ROWS_SG=2), 1x weight read AND
// 1x norm read per token across both gate+up rows (0 B stack, 0 branchy inner loop!).
template <uint Codebook, bool PreTiled, uint ROWS_SG, bool Colocated = false>
inline void moe9_fused_swiglu_mtok_sg(
    device const bfloat *norm,
    device const uchar *routed_gc,
    device const uint *routed_gms,
    device const uchar *routed_uc,
    device const uint *routed_ums,
    device const uchar *shared_gc,
    device const uint *shared_gms,
    device const uchar *shared_uc,
    device const uint *shared_ums,
    device coherent(device) bfloat *mid_buf,
    threadgroup const half2 *lut2,
    uint is_shared,
    uint exp_id,
    uint bs_packed4,
    uint nc,
    uint slots,
    uint tile_n,
    uint rn0,
    uint row_sg,
    uint f,
    uint h,
    uint padded_f,
    uint tiles_f,
    uint r_groups,
    uint s_groups,
    uint up_shared_mode,
    uint lane) {
  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  const uint groups = h >> 6u;

  if ((is_shared == 0u && !PreTiled) || (is_shared != 0u && up_shared_mode != 1u && up_shared_mode != 3u)) {
    for (uint k = 0u; k < nc; ++k) {
      const uint tk = (bs_packed4 >> (k * 8u)) & 0xFFu;
      const uint bk = tk >> 4u;
      const uint sk = tk & 0xFu;
      moe9_fused_swiglu_1tok_sg<Codebook, PreTiled, ROWS_SG, Colocated>(
          norm + ulong(bk) * h, routed_gc, routed_gms, routed_uc, routed_ums,
          shared_gc, shared_gms, shared_uc, shared_ums,
          mid_buf + ulong(bk * slots + sk) * f, lut2, is_shared, exp_id,
          tile_n, rn0, row_sg, f, h, padded_f, tiles_f, r_groups, s_groups,
          up_shared_mode, lane);
    }
    return;
  }

  const uint tk0 = bs_packed4 & 0xFFu;
  const uint tk1 = (bs_packed4 >> 8u) & 0xFFu;
  const uint tk2 = (bs_packed4 >> 16u) & 0xFFu;
  const uint tk3 = (bs_packed4 >> 24u) & 0xFFu;
  const uint b0 = tk0 >> 4u, s0 = tk0 & 0xFu;
  const uint b1 = tk1 >> 4u, s1 = tk1 & 0xFu;
  const uint b2 = tk2 >> 4u, s2 = tk2 & 0xFu;
  const uint b3 = tk3 >> 4u, s3 = tk3 & 0xFu;

  for (uint r_off = 0u; r_off < ROWS_SG; r_off += 2u) {
    float4 gr0 = float4(0.0f), ur0 = float4(0.0f);
    float4 gr1 = float4(0.0f), ur1 = float4(0.0f);
    const uint cur_row = row_sg + r_off;
    const uint cur_rn = rn0 + r_off;

    if (is_shared != 0u && up_shared_mode == 3u) {
      const ulong tile_base = ulong(tile_n) * ulong(s_groups);
      for (uint g = 0u; g < groups; g += 8u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups) {
          const ulong idx = tile_base + ulong(cur_g);
          const ulong sb_off = ulong(cur_g) * ulong(padded_f) + ulong(cur_row);
          const uint2 gp2 = *reinterpret_cast<device const uint2 *>(shared_gms + sb_off);
          const uint2 up2 = *reinterpret_cast<device const uint2 *>(shared_ums + sb_off);
          const float gsc0 = as_type<float>((gp2.x & 0xFFFFu) << 16u);
          const float gbi0 = as_type<float>(gp2.x & 0xFFFF0000u) - 1024.0f * gsc0;
          const float usc0 = as_type<float>((up2.x & 0xFFFFu) << 16u);
          const float ubi0 = as_type<float>(up2.x & 0xFFFF0000u) - 1024.0f * usc0;
          const float gsc1 = as_type<float>((gp2.y & 0xFFFFu) << 16u);
          const float gbi1 = as_type<float>(gp2.y & 0xFFFF0000u) - 1024.0f * gsc1;
          const float usc1 = as_type<float>((up2.y & 0xFFFFu) << 16u);
          const float ubi1 = as_type<float>(up2.y & 0xFFFF0000u) - 1024.0f * usc1;
          device const uchar *gc_t = shared_gc + idx * 1024ul + ulong(cur_rn) * 64ul;
          device const uchar *uc_t = shared_uc + idx * 1024ul + ulong(cur_rn) * 64ul;
          const uint4 gcw0 = reinterpret_cast<device const uint4 *>(gc_t + 0ul)[k_l];
          const uint4 ucw0 = reinterpret_cast<device const uint4 *>(uc_t + 0ul)[k_l];
          const uint4 gcw1 = reinterpret_cast<device const uint4 *>(gc_t + 64ul)[k_l];
          const uint4 ucw1 = reinterpret_cast<device const uint4 *>(uc_t + 64ul)[k_l];
          {
            device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(norm + ulong(b0) * h + ulong(cur_g) * 64ul);
            const float4 x0 = float4(xb4[0u + k_l]), x1 = float4(xb4[4u + k_l]);
            const float4 x2 = float4(xb4[8u + k_l]), x3 = float4(xb4[12u + k_l]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float ls = (xs.x + xs.y) + (xs.z + xs.w);
            gr0.x = moe9_q8_dot16_f32_cw(gcw0, gsc0, gbi0, x0, x1, x2, x3, ls, gr0.x);
            ur0.x = moe9_q8_dot16_f32_cw(ucw0, usc0, ubi0, x0, x1, x2, x3, ls, ur0.x);
            gr1.x = moe9_q8_dot16_f32_cw(gcw1, gsc1, gbi1, x0, x1, x2, x3, ls, gr1.x);
            ur1.x = moe9_q8_dot16_f32_cw(ucw1, usc1, ubi1, x0, x1, x2, x3, ls, ur1.x);
          }
          if (nc > 1u) {
            device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(norm + ulong(b1) * h + ulong(cur_g) * 64ul);
            const float4 x0 = float4(xb4[0u + k_l]), x1 = float4(xb4[4u + k_l]);
            const float4 x2 = float4(xb4[8u + k_l]), x3 = float4(xb4[12u + k_l]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float ls = (xs.x + xs.y) + (xs.z + xs.w);
            gr0.y = moe9_q8_dot16_f32_cw(gcw0, gsc0, gbi0, x0, x1, x2, x3, ls, gr0.y);
            ur0.y = moe9_q8_dot16_f32_cw(ucw0, usc0, ubi0, x0, x1, x2, x3, ls, ur0.y);
            gr1.y = moe9_q8_dot16_f32_cw(gcw1, gsc1, gbi1, x0, x1, x2, x3, ls, gr1.y);
            ur1.y = moe9_q8_dot16_f32_cw(ucw1, usc1, ubi1, x0, x1, x2, x3, ls, ur1.y);
          }
          if (nc > 2u) {
            device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(norm + ulong(b2) * h + ulong(cur_g) * 64ul);
            const float4 x0 = float4(xb4[0u + k_l]), x1 = float4(xb4[4u + k_l]);
            const float4 x2 = float4(xb4[8u + k_l]), x3 = float4(xb4[12u + k_l]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float ls = (xs.x + xs.y) + (xs.z + xs.w);
            gr0.z = moe9_q8_dot16_f32_cw(gcw0, gsc0, gbi0, x0, x1, x2, x3, ls, gr0.z);
            ur0.z = moe9_q8_dot16_f32_cw(ucw0, usc0, ubi0, x0, x1, x2, x3, ls, ur0.z);
            gr1.z = moe9_q8_dot16_f32_cw(gcw1, gsc1, gbi1, x0, x1, x2, x3, ls, gr1.z);
            ur1.z = moe9_q8_dot16_f32_cw(ucw1, usc1, ubi1, x0, x1, x2, x3, ls, ur1.z);
          }
          if (nc > 3u) {
            device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(norm + ulong(b3) * h + ulong(cur_g) * 64ul);
            const float4 x0 = float4(xb4[0u + k_l]), x1 = float4(xb4[4u + k_l]);
            const float4 x2 = float4(xb4[8u + k_l]), x3 = float4(xb4[12u + k_l]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float ls = (xs.x + xs.y) + (xs.z + xs.w);
            gr0.w = moe9_q8_dot16_f32_cw(gcw0, gsc0, gbi0, x0, x1, x2, x3, ls, gr0.w);
            ur0.w = moe9_q8_dot16_f32_cw(ucw0, usc0, ubi0, x0, x1, x2, x3, ls, ur0.w);
            gr1.w = moe9_q8_dot16_f32_cw(gcw1, gsc1, gbi1, x0, x1, x2, x3, ls, gr1.w);
            ur1.w = moe9_q8_dot16_f32_cw(ucw1, usc1, ubi1, x0, x1, x2, x3, ls, ur1.w);
          }
        }
      }
    } else {
      const bool use_coloc = Colocated && (is_shared == 0u);
      const ulong base_idx = ((is_shared == 0u)
          ? (ulong(exp_id) * ulong(tiles_f) + ulong(tile_n)) * ulong(r_groups)
          : ulong(tile_n) * ulong(s_groups)) + ulong(g_sub);
      const ulong ms_base = (is_shared == 0u) ? (ulong(exp_id) * ulong(r_groups)) : 0ul;
      const ulong n_r4 = ulong(padded_f >> 2u);
      device const uchar *gc_p =
          (use_coloc ? (routed_gc + base_idx * 1024ul)
                     : (((is_shared == 0u) ? routed_gc : shared_gc) + base_idx * 512ul)) +
          ulong(cur_rn) * 32ul;
      device const uchar *uc_p =
          use_coloc ? (gc_p + 512ul)
                    : (((is_shared == 0u) ? routed_uc : shared_uc) + base_idx * 512ul + ulong(cur_rn) * 32ul);
      device const uint *gms_p =
          use_coloc ? (routed_gms + ((ms_base + ulong(g_sub)) * n_r4 + ulong(cur_row >> 2u)) * 8ul + ulong(cur_row & 3u))
                    : (((is_shared == 0u) ? routed_gms : shared_gms) + (ms_base + ulong(g_sub)) * ulong(padded_f) + ulong(cur_row));
      device const uint *ums_p =
          use_coloc ? (gms_p + 4ul)
                    : (((is_shared == 0u) ? routed_ums : shared_ums) + (ms_base + ulong(g_sub)) * ulong(padded_f) + ulong(cur_row));
      const ulong c_step = use_coloc ? 8192ul : 4096ul;
      const ulong ms_step = use_coloc ? (8ul * n_r4 * 8ul) : (8ul * ulong(padded_f));
      const uint g_full = groups & ~7u;
      for (uint g = 0u; g < groups; g += 8u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups) {
          const uint2 gp2 = *reinterpret_cast<device const uint2 *>(gms_p);
          const uint2 up2 = *reinterpret_cast<device const uint2 *>(ums_p);
          const float gsc0 = as_type<float>((gp2.x & 0xFFFFu) << 16u);
          const float usc0 = as_type<float>((up2.x & 0xFFFFu) << 16u);
          const float gsc1 = as_type<float>((gp2.y & 0xFFFFu) << 16u);
          const float usc1 = as_type<float>((up2.y & 0xFFFFu) << 16u);
          // Row 0: decode gate & up ONCE into half2 regs, reuse across all nc tokens!
          {
            const uint2 gcw0 = reinterpret_cast<device const uint2 *>(gc_p + 0ul)[k_l];
            const uint2 ucw0 = reinterpret_cast<device const uint2 *>(uc_p + 0ul)[k_l];
            const half4 guh = moe9_mivfp4_decode_u4_h4(gp2.x);
            const half4 uuh = moe9_mivfp4_decode_u4_h4(up2.x);
            half2 gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7;
            half2 uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7;
            moe9_mivfp4_decode16_h2(gcw0, lut2, gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7);
            moe9_mivfp4_decode16_h2(ucw0, lut2, uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7);
            {
              device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(norm + ulong(b0) * h + ulong(cur_g) * 64ul);
              const float4 x0 = float4(xb4[0u + k_l]), x1 = float4(xb4[4u + k_l]), x2 = float4(xb4[8u + k_l]), x3 = float4(xb4[12u + k_l]);
              gr0.x = fma(gsc0, moe9_mivfp4_dot16_f32_h2(gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7, guh, x0, x1, x2, x3), gr0.x);
              ur0.x = fma(usc0, moe9_mivfp4_dot16_f32_h2(uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7, uuh, x0, x1, x2, x3), ur0.x);
            }
            if (nc > 1u) {
              device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(norm + ulong(b1) * h + ulong(cur_g) * 64ul);
              const float4 x0 = float4(xb4[0u + k_l]), x1 = float4(xb4[4u + k_l]), x2 = float4(xb4[8u + k_l]), x3 = float4(xb4[12u + k_l]);
              gr0.y = fma(gsc0, moe9_mivfp4_dot16_f32_h2(gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7, guh, x0, x1, x2, x3), gr0.y);
              ur0.y = fma(usc0, moe9_mivfp4_dot16_f32_h2(uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7, uuh, x0, x1, x2, x3), ur0.y);
            }
            if (nc > 2u) {
              device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(norm + ulong(b2) * h + ulong(cur_g) * 64ul);
              const float4 x0 = float4(xb4[0u + k_l]), x1 = float4(xb4[4u + k_l]), x2 = float4(xb4[8u + k_l]), x3 = float4(xb4[12u + k_l]);
              gr0.z = fma(gsc0, moe9_mivfp4_dot16_f32_h2(gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7, guh, x0, x1, x2, x3), gr0.z);
              ur0.z = fma(usc0, moe9_mivfp4_dot16_f32_h2(uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7, uuh, x0, x1, x2, x3), ur0.z);
            }
            if (nc > 3u) {
              device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(norm + ulong(b3) * h + ulong(cur_g) * 64ul);
              const float4 x0 = float4(xb4[0u + k_l]), x1 = float4(xb4[4u + k_l]), x2 = float4(xb4[8u + k_l]), x3 = float4(xb4[12u + k_l]);
              gr0.w = fma(gsc0, moe9_mivfp4_dot16_f32_h2(gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7, guh, x0, x1, x2, x3), gr0.w);
              ur0.w = fma(usc0, moe9_mivfp4_dot16_f32_h2(uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7, uuh, x0, x1, x2, x3), ur0.w);
            }
          }
          // Row 1: decode gate & up ONCE into the same half2 regs, reuse across all nc tokens!
          {
            const uint2 gcw1 = reinterpret_cast<device const uint2 *>(gc_p + 32ul)[k_l];
            const uint2 ucw1 = reinterpret_cast<device const uint2 *>(uc_p + 32ul)[k_l];
            const half4 guh = moe9_mivfp4_decode_u4_h4(gp2.y);
            const half4 uuh = moe9_mivfp4_decode_u4_h4(up2.y);
            half2 gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7;
            half2 uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7;
            moe9_mivfp4_decode16_h2(gcw1, lut2, gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7);
            moe9_mivfp4_decode16_h2(ucw1, lut2, uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7);
            {
              device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(norm + ulong(b0) * h + ulong(cur_g) * 64ul);
              const float4 x0 = float4(xb4[0u + k_l]), x1 = float4(xb4[4u + k_l]), x2 = float4(xb4[8u + k_l]), x3 = float4(xb4[12u + k_l]);
              gr1.x = fma(gsc1, moe9_mivfp4_dot16_f32_h2(gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7, guh, x0, x1, x2, x3), gr1.x);
              ur1.x = fma(usc1, moe9_mivfp4_dot16_f32_h2(uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7, uuh, x0, x1, x2, x3), ur1.x);
            }
            if (nc > 1u) {
              device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(norm + ulong(b1) * h + ulong(cur_g) * 64ul);
              const float4 x0 = float4(xb4[0u + k_l]), x1 = float4(xb4[4u + k_l]), x2 = float4(xb4[8u + k_l]), x3 = float4(xb4[12u + k_l]);
              gr1.y = fma(gsc1, moe9_mivfp4_dot16_f32_h2(gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7, guh, x0, x1, x2, x3), gr1.y);
              ur1.y = fma(usc1, moe9_mivfp4_dot16_f32_h2(uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7, uuh, x0, x1, x2, x3), ur1.y);
            }
            if (nc > 2u) {
              device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(norm + ulong(b2) * h + ulong(cur_g) * 64ul);
              const float4 x0 = float4(xb4[0u + k_l]), x1 = float4(xb4[4u + k_l]), x2 = float4(xb4[8u + k_l]), x3 = float4(xb4[12u + k_l]);
              gr1.z = fma(gsc1, moe9_mivfp4_dot16_f32_h2(gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7, guh, x0, x1, x2, x3), gr1.z);
              ur1.z = fma(usc1, moe9_mivfp4_dot16_f32_h2(uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7, uuh, x0, x1, x2, x3), ur1.z);
            }
            if (nc > 3u) {
              device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(norm + ulong(b3) * h + ulong(cur_g) * 64ul);
              const float4 x0 = float4(xb4[0u + k_l]), x1 = float4(xb4[4u + k_l]), x2 = float4(xb4[8u + k_l]), x3 = float4(xb4[12u + k_l]);
              gr1.w = fma(gsc1, moe9_mivfp4_dot16_f32_h2(gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7, guh, x0, x1, x2, x3), gr1.w);
              ur1.w = fma(usc1, moe9_mivfp4_dot16_f32_h2(uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7, uuh, x0, x1, x2, x3), ur1.w);
            }
          }
        }
        if (g < g_full) {
          gc_p += c_step;
          uc_p += c_step;
          gms_p += ms_step;
          ums_p += ms_step;
        }
      }
    }

    {
      const float gs0 = simd_sum(gr0.x), us0 = simd_sum(ur0.x);
      const float gs1 = simd_sum(gr1.x), us1 = simd_sum(ur1.x);
      if (lane == 0u) {
        *reinterpret_cast<device coherent(device) bfloat2 *>(
            mid_buf + ulong(b0 * slots + s0) * f + cur_row) =
            bfloat2(bfloat(nax_silu_f32(float(bfloat(gs0))) * float(bfloat(us0))),
                    bfloat(nax_silu_f32(float(bfloat(gs1))) * float(bfloat(us1))));
      }
    }
    if (nc > 1u) {
      const float gs0 = simd_sum(gr0.y), us0 = simd_sum(ur0.y);
      const float gs1 = simd_sum(gr1.y), us1 = simd_sum(ur1.y);
      if (lane == 0u) {
        *reinterpret_cast<device coherent(device) bfloat2 *>(
            mid_buf + ulong(b1 * slots + s1) * f + cur_row) =
            bfloat2(bfloat(nax_silu_f32(float(bfloat(gs0))) * float(bfloat(us0))),
                    bfloat(nax_silu_f32(float(bfloat(gs1))) * float(bfloat(us1))));
      }
    }
    if (nc > 2u) {
      const float gs0 = simd_sum(gr0.z), us0 = simd_sum(ur0.z);
      const float gs1 = simd_sum(gr1.z), us1 = simd_sum(ur1.z);
      if (lane == 0u) {
        *reinterpret_cast<device coherent(device) bfloat2 *>(
            mid_buf + ulong(b2 * slots + s2) * f + cur_row) =
            bfloat2(bfloat(nax_silu_f32(float(bfloat(gs0))) * float(bfloat(us0))),
                    bfloat(nax_silu_f32(float(bfloat(gs1))) * float(bfloat(us1))));
      }
    }
    if (nc > 3u) {
      const float gs0 = simd_sum(gr0.w), us0 = simd_sum(ur0.w);
      const float gs1 = simd_sum(gr1.w), us1 = simd_sum(ur1.w);
      if (lane == 0u) {
        *reinterpret_cast<device coherent(device) bfloat2 *>(
            mid_buf + ulong(b3 * slots + s3) * f + cur_row) =
            bfloat2(bfloat(nax_silu_f32(float(bfloat(gs0))) * float(bfloat(us0))),
                    bfloat(nax_silu_f32(float(bfloat(gs1))) * float(bfloat(us1))));
      }
    }
  }
}

template <uint Codebook, bool PreTiled, uint NUM_SG, uint P1_ROWS_SG, bool ONLY_T1, bool Colocated = false>
inline void moe9_fused_phase1_swiglu(
    device const bfloat *norm,
    device const uchar *routed_gc,
    device const uint *routed_gms,
    device const uchar *routed_uc,
    device const uint *routed_ums,
    device const uchar *shared_gc,
    device const uint *shared_gms,
    device const uchar *shared_uc,
    device const uint *shared_ums,
    device coherent(device) bfloat *mid_buf,
    device atomic_uint *sync_buf,
    threadgroup const half2 *lut2,
    threadgroup const uint *tg_exp,
    threadgroup const float *tg_score,
    uint rows,
    uint f,
    uint h,
    uint up_routed_pad_k,
    uint up_shared_pad_k,
    uint up_shared_mode,
    uint num_experts,
    uint top_k,
    uint grid_tgs,
    uint tg_id,
    uint sg,
    uint lane) {
  constexpr uint SGS_PER_TILE = 16u / P1_ROWS_SG;
  constexpr uint TILES_PER_TG = NUM_SG / SGS_PER_TILE;
  static_assert(TILES_PER_TG * SGS_PER_TILE == NUM_SG, "NUM_SG must be a multiple of SGS_PER_TILE");
  const uint tile_sub = sg / SGS_PER_TILE;
  const uint sub_sg = sg - tile_sub * SGS_PER_TILE;
  const uint rn0 = sub_sg * P1_ROWS_SG;
  const uint slots = top_k + 1u;
  const uint padded_f = (f + 15u) & ~15u;
  const uint tiles_f = padded_f >> 4u;
  const uint r_groups = up_routed_pad_k >> 6u;
  const uint s_groups = up_shared_pad_k >> 6u;
  const uint tile_stride = grid_tgs * TILES_PER_TG;
  const uint tile_start = tile_sub * grid_tgs + tg_id;

  if constexpr (ONLY_T1) {
    (void)rows;
    (void)sync_buf;
    const uint total_tiles = slots * tiles_f;
    for (uint t_idx = tile_start; t_idx < total_tiles; t_idx += tile_stride) {
      const uint slot = t_idx / tiles_f;
      const uint tile_n = t_idx - slot * tiles_f;
      const uint row_sg = tile_n * 16u + rn0;
      if (row_sg >= f) {
        continue;
      }
      const uint is_shared = (slot == top_k) ? 1u : 0u;
      uint exp_id = 0u;
      if (is_shared == 0u) {
        exp_id = tg_exp[slot];
        if (exp_id >= num_experts || tg_score[slot] == 0.0f) {
          continue;
        }
      }
      moe9_fused_swiglu_1tok_sg<Codebook, PreTiled, P1_ROWS_SG, Colocated>(
          norm, routed_gc, routed_gms, routed_uc, routed_ums,
          shared_gc, shared_gms, shared_uc, shared_ums,
          mid_buf + ulong(slot) * f, lut2, is_shared, exp_id,
          tile_n, rn0, row_sg, f, h, padded_f, tiles_f, r_groups,
          s_groups, up_shared_mode, lane);
    }
  } else {
    (void)tg_exp;
    (void)tg_score;
    (void)num_experts;
    const uint num_routed = atomic_load_explicit(&sync_buf[kMoe9PlanOff + 1u], memory_order_relaxed);
    const uint num_u = num_routed + 1u;
    const uint total_tiles = num_u * tiles_f;
    for (uint t_idx = tile_start; t_idx < total_tiles; t_idx += tile_stride) {
      const uint u = t_idx / tiles_f;
      const uint tile_n = t_idx - u * tiles_f;
      const uint row_sg = tile_n * 16u + rn0;
      if (row_sg >= f) {
        continue;
      }
      const uint is_shared = (u < num_routed) ? 0u : 1u;
      uint exp_id = 0u;
      uint cnt = rows;
      uint bs0 = 0u, bs1 = 0u;
      if (is_shared == 0u) {
        exp_id = atomic_load_explicit(&sync_buf[kMoe9PlanExp + u], memory_order_relaxed);
        cnt = atomic_load_explicit(&sync_buf[kMoe9PlanCnt + u], memory_order_relaxed);
        bs0 = atomic_load_explicit(&sync_buf[kMoe9PlanBs0 + u], memory_order_relaxed);
        if (cnt > 4u) {
          bs1 = atomic_load_explicit(&sync_buf[kMoe9PlanBs1 + u], memory_order_relaxed);
        }
      } else {
        for (uint b = 0u; b < rows; ++b) {
          const uint tag = (b << 4u) | top_k;
          if (b < 4u) bs0 |= (tag << (b * 8u));
          else bs1 |= (tag << ((b - 4u) * 8u));
        }
      }
      if (cnt == 1u) {
        const uint b = (bs0 >> 4u) & 0xFu;
        const uint slot = bs0 & 0xFu;
        moe9_fused_swiglu_1tok_sg<Codebook, PreTiled, P1_ROWS_SG, Colocated>(
            norm + ulong(b) * h, routed_gc, routed_gms, routed_uc, routed_ums,
            shared_gc, shared_gms, shared_uc, shared_ums,
            mid_buf + ulong(b * slots + slot) * f, lut2, is_shared, exp_id,
            tile_n, rn0, row_sg, f, h, padded_f, tiles_f, r_groups,
            s_groups, up_shared_mode, lane);
      } else {
        #pragma clang loop unroll(disable)
        for (uint c0 = 0u; c0 < cnt; c0 += 4u) {
          const uint bs_cur = (c0 == 0u) ? bs0 : bs1;
          const uint nc = min(4u, cnt - c0);
          moe9_fused_swiglu_mtok_sg<Codebook, PreTiled, P1_ROWS_SG, Colocated>(
              norm, routed_gc, routed_gms, routed_uc, routed_ums,
              shared_gc, shared_gms, shared_uc, shared_ums, mid_buf, lut2,
              is_shared, exp_id, bs_cur, nc, slots, tile_n, rn0, row_sg, f, h,
              padded_f, tiles_f, r_groups, s_groups, up_shared_mode, lane);
        }
      }
    }
  }
}

// Low-register load + optional FWHT-64 (0 stack arrays! Because H_64 commutes
// with swapping bits (2,3) and (4,5), omlx_m5_fwht64_sub4_pi64_noscale is
// mathematically identical for BOTH pi64 and linear layouts!).
template <bool PreTiled>
__attribute__((always_inline)) inline void moe9_down_load_mid16(
    device coherent(device) const bfloat *mid_buf,
    uint b,
    uint slot,
    uint slots,
    uint f,
    uint cur_g,
    uint k_l,
    uint lane,
    bool work,
    bool is_routed,
    uint dn_shared_mode,
    bool any_fwht,
    bool uniform_fwht,
    bool do_fwht,
    thread float4 &x0,
    thread float4 &x1,
    thread float4 &x2,
    thread float4 &x3) {
  const bool use_pi64 = PreTiled ? (is_routed || dn_shared_mode != 0u)
                                 : (!is_routed && dn_shared_mode != 0u);
  x0 = float4(0.0f); x1 = float4(0.0f); x2 = float4(0.0f); x3 = float4(0.0f);
  if (work) {
    device coherent(device) const bfloat4 *xb4 =
        reinterpret_cast<device coherent(device) const bfloat4 *>(
            mid_buf + ulong(b * slots + slot) * f + ulong(cur_g) * 64ul);
    if (use_pi64) {
      x0 = float4(xb4[0u + k_l]);
      x1 = float4(xb4[4u + k_l]);
      x2 = float4(xb4[8u + k_l]);
      x3 = float4(xb4[12u + k_l]);
    } else {
      x0 = float4(xb4[k_l * 4u + 0u]);
      x1 = float4(xb4[k_l * 4u + 1u]);
      x2 = float4(xb4[k_l * 4u + 2u]);
      x3 = float4(xb4[k_l * 4u + 3u]);
    }
  }
  if (any_fwht) {
    if (uniform_fwht) {
      omlx_m5_fwht64_sub4_pi64_noscale(x0, x1, x2, x3, lane);
    } else {
      const float4 r0 = x0, r1 = x1, r2 = x2, r3 = x3;
      omlx_m5_fwht64_sub4_pi64_noscale(x0, x1, x2, x3, lane);
      if (!do_fwht) { x0 = r0; x1 = r1; x2 = r2; x3 = r3; }
    }
  }
}

template <uint Codebook, bool PreTiled, uint ROWS_SG>
__attribute__((always_inline)) inline float4 moe9_down_dot_1slot(
    device const uchar *routed_dc,
    device const uint *routed_dms,
    device const uchar *shared_dc,
    device const uint *shared_dms,
    threadgroup const half2 *lut2,
    bool is_routed,
    uint exp_id,
    uint cur_g,
    uint tile_n,
    uint rn0,
    uint row_sg,
    uint h,
    uint padded_h,
    uint tiles_h,
    uint r_groups,
    uint s_groups,
    uint dn_shared_mode,
    uint k_l,
    float4 x0, float4 x1, float4 x2, float4 x3) {
  float4 val = float4(0.0f);
  if (is_routed) {
    if constexpr (PreTiled) {
      const ulong idx = (ulong(exp_id) * ulong(tiles_h) + ulong(tile_n)) * ulong(r_groups) + ulong(cur_g);
      const ulong ms_off = (ulong(exp_id) * ulong(r_groups) + ulong(cur_g)) * ulong(padded_h) + ulong(row_sg);
      device const uchar *dc_p = routed_dc + idx * 512ul + ulong(rn0) * 32ul;
      if constexpr (ROWS_SG == 2u) {
        const uint2 ms2 = *reinterpret_cast<device const uint2 *>(routed_dms + ms_off);
        const uint2 cw0 = reinterpret_cast<device const uint2 *>(dc_p + 0ul)[k_l];
        const uint2 cw1 = reinterpret_cast<device const uint2 *>(dc_p + 32ul)[k_l];
        val.x = as_type<float>((ms2.x & 0xFFFFu) << 16u) * moe9_mivfp4_dot16_f32_lut_pi64_cw(cw0, ms2.x, x0, x1, x2, x3, lut2);
        val.y = as_type<float>((ms2.y & 0xFFFFu) << 16u) * moe9_mivfp4_dot16_f32_lut_pi64_cw(cw1, ms2.y, x0, x1, x2, x3, lut2);
      } else {
        const uint4 ms4 = *reinterpret_cast<device const uint4 *>(routed_dms + ms_off);
        {
          const uint2 cw0 = reinterpret_cast<device const uint2 *>(dc_p + 0ul)[k_l];
          const uint2 cw1 = reinterpret_cast<device const uint2 *>(dc_p + 32ul)[k_l];
          val.x = as_type<float>((ms4.x & 0xFFFFu) << 16u) * moe9_mivfp4_dot16_f32_lut_pi64_cw(cw0, ms4.x, x0, x1, x2, x3, lut2);
          val.y = as_type<float>((ms4.y & 0xFFFFu) << 16u) * moe9_mivfp4_dot16_f32_lut_pi64_cw(cw1, ms4.y, x0, x1, x2, x3, lut2);
        }
        {
          const uint2 cw2 = reinterpret_cast<device const uint2 *>(dc_p + 64ul)[k_l];
          const uint2 cw3 = reinterpret_cast<device const uint2 *>(dc_p + 96ul)[k_l];
          val.z = as_type<float>((ms4.z & 0xFFFFu) << 16u) * moe9_mivfp4_dot16_f32_lut_pi64_cw(cw2, ms4.z, x0, x1, x2, x3, lut2);
          val.w = as_type<float>((ms4.w & 0xFFFFu) << 16u) * moe9_mivfp4_dot16_f32_lut_pi64_cw(cw3, ms4.w, x0, x1, x2, x3, lut2);
        }
      }
    } else {
      const ulong exp_row0 = ulong(exp_id) * h + row_sg;
      const ulong r_stride = ulong(r_groups) * 32ul;
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < ROWS_SG; ++r) {
        const ulong er = exp_row0 + r;
        const uint ms = routed_dms[er * r_groups + cur_g];
        val[r] = as_type<float>((ms & 0xFFFFu) << 16u) *
                 moe9_mivfp4_dot16_f32_lut_linear(routed_dc + er * r_stride + cur_g * 32ul, k_l, ms, x0, x1, x2, x3, lut2);
      }
    }
  } else if (dn_shared_mode == 3u) {
    const float4 xs = (x0 + x1) + (x2 + x3);
    const float lsum16 = (xs.x + xs.y) + (xs.z + xs.w);
    const ulong idx = ulong(tile_n) * ulong(s_groups) + ulong(cur_g);
    const ulong sb_off = ulong(cur_g) * ulong(padded_h) + ulong(row_sg);
    device const uchar *dc_t = shared_dc + idx * 1024ul;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < ROWS_SG; ++r) {
      val[r] = moe9_q8_dot16_f32_pi64(dc_t + ulong(rn0 + r) * 64ul, k_l, shared_dms[sb_off + r], x0, x1, x2, x3, lsum16, 0.0f);
    }
  } else if (dn_shared_mode == 1u) {
    const ulong idx = ulong(tile_n) * ulong(s_groups) + ulong(cur_g);
    const ulong ms_off = ulong(cur_g) * ulong(padded_h) + ulong(row_sg);
    device const uchar *dc_t = shared_dc + idx * 512ul + ulong(rn0) * 32ul;
    if constexpr (ROWS_SG == 2u) {
      const uint2 ms2 = *reinterpret_cast<device const uint2 *>(shared_dms + ms_off);
      const uint2 cw0 = reinterpret_cast<device const uint2 *>(dc_t + 0ul)[k_l];
      const uint2 cw1 = reinterpret_cast<device const uint2 *>(dc_t + 32ul)[k_l];
      val.x = as_type<float>((ms2.x & 0xFFFFu) << 16u) * moe9_mivfp4_dot16_f32_lut_pi64_cw(cw0, ms2.x, x0, x1, x2, x3, lut2);
      val.y = as_type<float>((ms2.y & 0xFFFFu) << 16u) * moe9_mivfp4_dot16_f32_lut_pi64_cw(cw1, ms2.y, x0, x1, x2, x3, lut2);
    } else {
      const uint4 ms4 = *reinterpret_cast<device const uint4 *>(shared_dms + ms_off);
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < 4u; ++r) {
        const uint ms = ms4[r];
        val[r] = as_type<float>((ms & 0xFFFFu) << 16u) *
                 moe9_mivfp4_dot16_f32_lut_pi64(dc_t + ulong(r) * 32ul, k_l, ms, x0, x1, x2, x3, lut2);
      }
    }
  } else if (dn_shared_mode == 2u) {
    constexpr uint kOtherCb = (Codebook == 0u) ? 1u : 0u;
    const ulong idx = ulong(tile_n) * ulong(s_groups) + ulong(cur_g);
    const ulong ms_off = ulong(cur_g) * ulong(padded_h) + ulong(row_sg);
    device const uchar *dc_t = shared_dc + idx * 512ul;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < ROWS_SG; ++r) {
      const uint ms = shared_dms[ms_off + r];
      val[r] = as_type<float>((ms & 0xFFFFu) << 16u) *
               moe9_mivfp4_dot16_f32_other_pi64<kOtherCb>(dc_t + ulong(rn0 + r) * 32ul, k_l, ms, x0, x1, x2, x3);
    }
  } else {
    const ulong s_stride = ulong(s_groups) * 32ul;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < ROWS_SG; ++r) {
      const ulong sr = ulong(row_sg + r);
      const uint ms = shared_dms[sr * s_groups + cur_g];
      val[r] = as_type<float>((ms & 0xFFFFu) << 16u) *
               moe9_mivfp4_dot16_f32_lut_linear(shared_dc + sr * s_stride + cur_g * 32ul, k_l, ms, x0, x1, x2, x3, lut2);
    }
  }
  return val;
}

// Phase 2 Down Projection:
// - ZERO threadgroup_barriers inside Phase 2 (all 8/16 simdgroups run 100%
//   asynchronously to maximize DRAM latency hiding!).
// - Pure float4 SSA registers -> 0 B stack allocas / 0 register spills!
// - T=2..8 processes 2 rows at once with 1x DRAM weight read across nc tokens.
template <uint Codebook, bool PreTiled, uint NUM_SG, uint P2_ROWS_SG, bool ADD_SQ, bool ONLY_T1>
inline void moe9_fused_phase2_down(
    device coherent(device) const bfloat *mid_buf,
    device coherent(device) const bfloat *route_scores,
    device coherent(device) const bfloat *shared_gate_buf,
    device const bfloat *norm_or_res,
    device const uchar *routed_dc,
    device const uint *routed_dms,
    device const uchar *shared_dc,
    device const uint *shared_dms,
    device bfloat *out_buf,
    device atomic_uint *rms_sq_buf,
    device atomic_uint *sync_buf,
    threadgroup const half2 *lut2,
    threadgroup const uint *tg_exp,
    threadgroup const float *tg_score,
    threadgroup float *tg_down_routed_flat, // [NUM_SG * 8 * P2_ROWS_SG] when !ONLY_T1
    uint rows,
    uint f,
    uint h,
    uint dn_routed_pad_k,
    uint dn_shared_pad_k,
    uint dn_shared_mode,
    uint num_experts,
    uint top_k,
    uint flags,
    uint grid_tgs,
    uint tg_id,
    uint sg,
    uint lane) {
  static_assert(NUM_SG * P2_ROWS_SG == 32u, "NUM_SG * P2_ROWS_SG must equal 32");
  constexpr uint SGS_PER_TILE = 16u / P2_ROWS_SG;
  const uint half_tg = (sg >= SGS_PER_TILE) ? 1u : 0u;
  const uint sub_sg = sg - half_tg * SGS_PER_TILE;
  const uint rn0 = sub_sg * P2_ROWS_SG;
  const uint padded_h = (h + 15u) & ~15u;
  const uint tiles_h = padded_h >> 4u;
  const uint groups = f >> 6u;
  const uint r_groups = dn_routed_pad_k >> 6u;
  const uint s_groups = dn_shared_pad_k >> 6u;
  const uint slots = top_k + 1u;
  const uint q = lane >> 2u;
  const uint k_l = lane & 3u;
  const bool routed_fwht = (flags & 4u) != 0u;
  const bool shared_fwht = (flags & 8u) != 0u;
  const bool any_fwht = routed_fwht || shared_fwht;
  const bool uniform_fwht = (routed_fwht == shared_fwht);
  const bool q4_round = (flags & 16u) != 0u;
  const uint tile_stride = grid_tgs * 2u;
  const uint tile_start = half_tg * grid_tgs + tg_id;

  if constexpr (ONLY_T1) {
    (void)rows;
    (void)route_scores;
    (void)sync_buf;
    (void)tg_down_routed_flat;
    const float gate_logit = float(shared_gate_buf[0]);
    const float raw_scale = 1.0f / (1.0f + exp(-gate_logit));
    const float sh_scale_q4 = float(bfloat(raw_scale));
    const uint total_tasks = slots * groups;

    for (uint tile_n = tile_start; tile_n < tiles_h; tile_n += tile_stride) {
      const uint row_sg = tile_n * 16u + rn0;
      if (row_sg >= h) {
        continue;
      }

      float4 routed_sum = float4(0.0f);
      float4 acc = float4(0.0f);

      uint cur_slot = 0u;
      uint sl = q / groups;
      uint cur_g = q - sl * groups;

      for (uint iter_base = 0u; iter_base < total_tasks; iter_base += 8u) {
        const uint task = iter_base + q;
        const bool active = (task < total_tasks);
        const bool is_routed = active && (sl < top_k);
        const bool is_shared = active && (sl == top_k);
        const uint exp_id = is_routed ? tg_exp[sl] : 0u;
        const float w_score = is_routed ? tg_score[sl] : 1.0f;
        const bool work = is_shared || (is_routed && exp_id < num_experts && w_score != 0.0f);
        const bool do_fwht = is_routed ? routed_fwht : shared_fwht;

        float4 x0, x1, x2, x3;
        moe9_down_load_mid16<PreTiled>(
            mid_buf, 0u, sl, slots, f, cur_g, k_l, lane, work, is_routed,
            dn_shared_mode, any_fwht, uniform_fwht, do_fwht, x0, x1, x2, x3);

        float4 val = float4(0.0f);
        if (work) {
          val = moe9_down_dot_1slot<Codebook, PreTiled, P2_ROWS_SG>(
              routed_dc, routed_dms, shared_dc, shared_dms, lut2,
              is_routed, exp_id, cur_g, tile_n, rn0, row_sg, h, padded_h,
              tiles_h, r_groups, s_groups, dn_shared_mode, k_l, x0, x1, x2, x3);
        }

        const uint iter_end = iter_base + 8u;
        while (cur_slot < slots && iter_end >= (cur_slot + 1u) * groups) {
          const bool contrib = active && (sl == cur_slot);
          const bool cur_is_routed = (cur_slot < top_k);
          const bool cur_fwht = cur_is_routed ? routed_fwht : shared_fwht;
          if (cur_is_routed) {
            const uint cur_exp = tg_exp[cur_slot];
            const float cur_sc = tg_score[cur_slot];
            const bool cur_valid = (cur_exp < num_experts && cur_sc != 0.0f);
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < P2_ROWS_SG; ++r) {
              float vr = simd_sum(acc[r] + (contrib ? val[r] : 0.0f));
              if (cur_fwht) vr *= 0.125f;
              if (cur_valid) {
                const float ev = q4_round ? float(bfloat(vr)) : vr;
                routed_sum[r] += float(bfloat(ev * cur_sc));
              }
              acc[r] = 0.0f;
            }
          } else {
            if constexpr (ADD_SQ) {
              float sg_sq = 0.0f;
              #pragma clang loop unroll(full)
              for (uint r = 0u; r < P2_ROWS_SG; ++r) {
                float vr = simd_sum(acc[r] + (contrib ? val[r] : 0.0f));
                if (cur_fwht) vr *= 0.125f;
                if (lane == 0u) {
                  const bfloat routed_bf = bfloat(routed_sum[r]);
                  const float sh_v = float(bfloat(vr));
                  const float shared_term = q4_round ? float(bfloat(sh_scale_q4 * sh_v))
                                                     : (raw_scale * sh_v);
                  const bfloat delta_bf = bfloat(float(routed_bf) + shared_term);
                  const bfloat h_new = bfloat(float(out_buf[row_sg + r]) + float(delta_bf));
                  out_buf[row_sg + r] = h_new;
                  const float hf = float(h_new);
                  sg_sq = fma(hf, hf, sg_sq);
                }
                acc[r] = 0.0f;
              }
              if (lane == 0u) {
                omlx_m5_rms_sq_atomic_add(rms_sq_buf, (flags >> 8u) * 8u, sg_sq);
              }
            } else {
              (void)rms_sq_buf;
              if constexpr (P2_ROWS_SG == 2u) {
                bfloat2 out2;
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < 2u; ++r) {
                  float vr = simd_sum(acc[r] + (contrib ? val[r] : 0.0f));
                  if (cur_fwht) vr *= 0.125f;
                  if (lane == 0u) {
                    const bfloat routed_bf = bfloat(routed_sum[r]);
                    const float sh_v = float(bfloat(vr));
                    const float shared_term = q4_round ? float(bfloat(sh_scale_q4 * sh_v))
                                                       : (raw_scale * sh_v);
                    const float delta_f = float(routed_bf) + shared_term;
                    out2[r] = ((flags & 2u) != 0u) ? bfloat(float(norm_or_res[row_sg + r]) + delta_f)
                                                   : bfloat(delta_f);
                  }
                  acc[r] = 0.0f;
                }
                if (lane == 0u) {
                  *reinterpret_cast<device bfloat2 *>(out_buf + row_sg) = out2;
                }
              } else {
                bfloat4 out4;
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < 4u; ++r) {
                  float vr = simd_sum(acc[r] + (contrib ? val[r] : 0.0f));
                  if (cur_fwht) vr *= 0.125f;
                  if (lane == 0u) {
                    const bfloat routed_bf = bfloat(routed_sum[r]);
                    const float sh_v = float(bfloat(vr));
                    const float shared_term = q4_round ? float(bfloat(sh_scale_q4 * sh_v))
                                                       : (raw_scale * sh_v);
                    const float delta_f = float(routed_bf) + shared_term;
                    out4[r] = ((flags & 2u) != 0u) ? bfloat(float(norm_or_res[row_sg + r]) + delta_f)
                                                   : bfloat(delta_f);
                  }
                  acc[r] = 0.0f;
                }
                if (lane == 0u) {
                  *reinterpret_cast<device bfloat4 *>(out_buf + row_sg) = out4;
                }
              }
            }
          }
          ++cur_slot;
        }
        if (cur_slot < slots) {
          const bool keep = active && (sl == cur_slot);
          if (keep) {
            acc += val;
          }
        }
        if (groups >= 8u) {
          cur_g += 8u;
          if (cur_g >= groups) { cur_g -= groups; ++sl; }
        } else {
          const uint nt = task + 8u;
          sl = nt / groups;
          cur_g = nt - sl * groups;
        }
      }
    }
    return;
  } else {
    (void)tg_exp;
    (void)tg_score;
    (void)num_experts;
    (void)any_fwht;
    (void)uniform_fwht;
    threadgroup float *sg_routed = tg_down_routed_flat + sg * (8u * P2_ROWS_SG);
    const uint num_single = atomic_load_explicit(&sync_buf[kMoe9PlanOff + 0u], memory_order_relaxed);
    const uint num_routed = atomic_load_explicit(&sync_buf[kMoe9PlanOff + 1u], memory_order_relaxed);

    for (uint tile_n = tile_start; tile_n < tiles_h; tile_n += tile_stride) {
      const uint row_sg = tile_n * 16u + rn0;
      if (row_sg >= h) {
        continue;
      }

      if (lane == 0u) {
        for (uint b = 0u; b < rows; ++b) {
          #pragma clang loop unroll(full)
          for (uint r = 0u; r < P2_ROWS_SG; ++r) {
            sg_routed[b * P2_ROWS_SG + r] = 0.0f;
          }
        }
      }

      // Part A: Singleton routed experts (cnt == 1)
      if (num_single > 0u) {
        const uint total_s_tasks = num_single * groups;
        float4 acc = float4(0.0f);
        uint cur_u = 0u;
        uint u_idx = q / groups;
        uint cur_g = q - u_idx * groups;

        for (uint iter_base = 0u; iter_base < total_s_tasks; iter_base += 8u) {
          const uint task = iter_base + q;
          const bool active = (task < total_s_tasks);
          uint exp_id = 0u, b_u = 0u, sl_u = 0u;
          if (active) {
            exp_id = atomic_load_explicit(&sync_buf[kMoe9PlanExp + u_idx], memory_order_relaxed);
            const uint bs0 = atomic_load_explicit(&sync_buf[kMoe9PlanBs0 + u_idx], memory_order_relaxed);
            b_u = (bs0 >> 4u) & 0xFu;
            sl_u = bs0 & 0xFu;
          }
          float4 x0, x1, x2, x3;
          moe9_down_load_mid16<PreTiled>(
              mid_buf, b_u, sl_u, slots, f, cur_g, k_l, lane, active, true,
              dn_shared_mode, routed_fwht, true, routed_fwht, x0, x1, x2, x3);

          float4 val = float4(0.0f);
          if (active) {
            val = moe9_down_dot_1slot<Codebook, PreTiled, P2_ROWS_SG>(
                routed_dc, routed_dms, shared_dc, shared_dms, lut2,
                true, exp_id, cur_g, tile_n, rn0, row_sg, h, padded_h,
                tiles_h, r_groups, s_groups, dn_shared_mode, k_l, x0, x1, x2, x3);
          }

          const uint iter_end = iter_base + 8u;
          while (cur_u < num_single && iter_end >= (cur_u + 1u) * groups) {
            const bool contrib = active && (u_idx == cur_u);
            const uint bs_cur = atomic_load_explicit(&sync_buf[kMoe9PlanBs0 + cur_u], memory_order_relaxed);
            const uint b_c = (bs_cur >> 4u) & 0xFu;
            const uint sl_c = bs_cur & 0xFu;
            const float sc_c = float(route_scores[ulong(b_c) * top_k + sl_c]);
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < P2_ROWS_SG; ++r) {
              float vr = simd_sum(acc[r] + (contrib ? val[r] : 0.0f));
              if (routed_fwht) vr *= 0.125f;
              if (lane == 0u) {
                const float ev = q4_round ? float(bfloat(vr)) : vr;
                sg_routed[b_c * P2_ROWS_SG + r] += float(bfloat(ev * sc_c));
              }
              acc[r] = 0.0f;
            }
            ++cur_u;
          }
          if (cur_u < num_single) {
            const bool keep = active && (u_idx == cur_u);
            if (keep) {
              acc += val;
            }
          }
          if (groups >= 8u) {
            cur_g += 8u;
            if (cur_g >= groups) { cur_g -= groups; ++u_idx; }
          } else {
            const uint nt = task + 8u;
            u_idx = nt / groups;
            cur_g = nt - u_idx * groups;
          }
        }
      }

      // Part B: Multi-token routed experts (cnt >= 2)
      // 2-row batched float4 SSA (0 B stack, 0 barriers, 1x weight read across nc tokens!)
      for (uint u = num_single; u < num_routed; ++u) {
        const uint exp_id = atomic_load_explicit(&sync_buf[kMoe9PlanExp + u], memory_order_relaxed);
        const uint cnt = atomic_load_explicit(&sync_buf[kMoe9PlanCnt + u], memory_order_relaxed);
        for (uint c0 = 0u; c0 < cnt; c0 += 4u) {
          const uint nc = min(4u, cnt - c0);
          const uint bs_p = (c0 == 0u)
              ? atomic_load_explicit(&sync_buf[kMoe9PlanBs0 + u], memory_order_relaxed)
              : atomic_load_explicit(&sync_buf[kMoe9PlanBs1 + u], memory_order_relaxed);
          const uint tk0 = bs_p & 0xFFu;
          const uint tk1 = (bs_p >> 8u) & 0xFFu;
          const uint tk2 = (bs_p >> 16u) & 0xFFu;
          const uint tk3 = (bs_p >> 24u) & 0xFFu;
          const uint b0 = tk0 >> 4u, s0 = tk0 & 0xFu;
          const uint b1 = tk1 >> 4u, s1 = tk1 & 0xFu;
          const uint b2 = tk2 >> 4u, s2 = tk2 & 0xFu;
          const uint b3 = tk3 >> 4u, s3 = tk3 & 0xFu;

          for (uint r_off = 0u; r_off < P2_ROWS_SG; r_off += 2u) {
            const uint cur_rn = rn0 + r_off;
            const uint cur_row = row_sg + r_off;
            float4 ar0 = float4(0.0f), ar1 = float4(0.0f);

            for (uint g = 0u; g < groups; g += 8u) {
              const uint cur_g = g + q;
              const bool active = (cur_g < groups);
              half2 w0 = half2(0.0h), w1 = half2(0.0h), w2 = half2(0.0h), w3 = half2(0.0h);
              half2 w4 = half2(0.0h), w5 = half2(0.0h), w6 = half2(0.0h), w7 = half2(0.0h);
              half2 v0 = half2(0.0h), v1 = half2(0.0h), v2 = half2(0.0h), v3 = half2(0.0h);
              half2 v4 = half2(0.0h), v5 = half2(0.0h), v6 = half2(0.0h), v7 = half2(0.0h);
              half4 uh0 = half4(0.0h), uh1 = half4(0.0h);
              float sc0 = 0.0f, sc1 = 0.0f;
              if constexpr (PreTiled) {
                if (active) {
                  const ulong idx = (ulong(exp_id) * ulong(tiles_h) + ulong(tile_n)) * ulong(r_groups) + ulong(cur_g);
                  const ulong ms_off = (ulong(exp_id) * ulong(r_groups) + ulong(cur_g)) * ulong(padded_h) + ulong(cur_row);
                  device const uchar *dc_p = routed_dc + idx * 512ul + ulong(cur_rn) * 32ul;
                  const uint2 ms2 = *reinterpret_cast<device const uint2 *>(routed_dms + ms_off);
                  const uint2 cw0 = reinterpret_cast<device const uint2 *>(dc_p + 0ul)[k_l];
                  const uint2 cw1 = reinterpret_cast<device const uint2 *>(dc_p + 32ul)[k_l];
                  sc0 = as_type<float>((ms2.x & 0xFFFFu) << 16u);
                  sc1 = as_type<float>((ms2.y & 0xFFFFu) << 16u);
                  uh0 = moe9_mivfp4_decode_u4_h4(ms2.x);
                  uh1 = moe9_mivfp4_decode_u4_h4(ms2.y);
                  moe9_mivfp4_decode16_h2(cw0, lut2, w0, w1, w2, w3, w4, w5, w6, w7);
                  moe9_mivfp4_decode16_h2(cw1, lut2, v0, v1, v2, v3, v4, v5, v6, v7);
                }
              }
              {
                float4 x0, x1, x2, x3;
                moe9_down_load_mid16<PreTiled>(
                    mid_buf, b0, s0, slots, f, cur_g, k_l, lane, active, true,
                    dn_shared_mode, routed_fwht, true, routed_fwht, x0, x1, x2, x3);
                if (active) {
                  if constexpr (PreTiled) {
                    ar0.x = fma(sc0, moe9_mivfp4_dot16_f32_h2(w0, w1, w2, w3, w4, w5, w6, w7, uh0, x0, x1, x2, x3), ar0.x);
                    ar1.x = fma(sc1, moe9_mivfp4_dot16_f32_h2(v0, v1, v2, v3, v4, v5, v6, v7, uh1, x0, x1, x2, x3), ar1.x);
                  } else {
                    const float4 dv = moe9_down_dot_1slot<Codebook, PreTiled, 2u>(
                        routed_dc, routed_dms, shared_dc, shared_dms, lut2,
                        true, exp_id, cur_g, tile_n, cur_rn, cur_row, h, padded_h,
                        tiles_h, r_groups, s_groups, dn_shared_mode, k_l, x0, x1, x2, x3);
                    ar0.x += dv.x; ar1.x += dv.y;
                  }
                }
              }
              if (nc > 1u) {
                float4 x0, x1, x2, x3;
                moe9_down_load_mid16<PreTiled>(
                    mid_buf, b1, s1, slots, f, cur_g, k_l, lane, active, true,
                    dn_shared_mode, routed_fwht, true, routed_fwht, x0, x1, x2, x3);
                if (active) {
                  if constexpr (PreTiled) {
                    ar0.y = fma(sc0, moe9_mivfp4_dot16_f32_h2(w0, w1, w2, w3, w4, w5, w6, w7, uh0, x0, x1, x2, x3), ar0.y);
                    ar1.y = fma(sc1, moe9_mivfp4_dot16_f32_h2(v0, v1, v2, v3, v4, v5, v6, v7, uh1, x0, x1, x2, x3), ar1.y);
                  } else {
                    const float4 dv = moe9_down_dot_1slot<Codebook, PreTiled, 2u>(
                        routed_dc, routed_dms, shared_dc, shared_dms, lut2,
                        true, exp_id, cur_g, tile_n, cur_rn, cur_row, h, padded_h,
                        tiles_h, r_groups, s_groups, dn_shared_mode, k_l, x0, x1, x2, x3);
                    ar0.y += dv.x; ar1.y += dv.y;
                  }
                }
              }
              if (nc > 2u) {
                float4 x0, x1, x2, x3;
                moe9_down_load_mid16<PreTiled>(
                    mid_buf, b2, s2, slots, f, cur_g, k_l, lane, active, true,
                    dn_shared_mode, routed_fwht, true, routed_fwht, x0, x1, x2, x3);
                if (active) {
                  if constexpr (PreTiled) {
                    ar0.z = fma(sc0, moe9_mivfp4_dot16_f32_h2(w0, w1, w2, w3, w4, w5, w6, w7, uh0, x0, x1, x2, x3), ar0.z);
                    ar1.z = fma(sc1, moe9_mivfp4_dot16_f32_h2(v0, v1, v2, v3, v4, v5, v6, v7, uh1, x0, x1, x2, x3), ar1.z);
                  } else {
                    const float4 dv = moe9_down_dot_1slot<Codebook, PreTiled, 2u>(
                        routed_dc, routed_dms, shared_dc, shared_dms, lut2,
                        true, exp_id, cur_g, tile_n, cur_rn, cur_row, h, padded_h,
                        tiles_h, r_groups, s_groups, dn_shared_mode, k_l, x0, x1, x2, x3);
                    ar0.z += dv.x; ar1.z += dv.y;
                  }
                }
              }
              if (nc > 3u) {
                float4 x0, x1, x2, x3;
                moe9_down_load_mid16<PreTiled>(
                    mid_buf, b3, s3, slots, f, cur_g, k_l, lane, active, true,
                    dn_shared_mode, routed_fwht, true, routed_fwht, x0, x1, x2, x3);
                if (active) {
                  if constexpr (PreTiled) {
                    ar0.w = fma(sc0, moe9_mivfp4_dot16_f32_h2(w0, w1, w2, w3, w4, w5, w6, w7, uh0, x0, x1, x2, x3), ar0.w);
                    ar1.w = fma(sc1, moe9_mivfp4_dot16_f32_h2(v0, v1, v2, v3, v4, v5, v6, v7, uh1, x0, x1, x2, x3), ar1.w);
                  } else {
                    const float4 dv = moe9_down_dot_1slot<Codebook, PreTiled, 2u>(
                        routed_dc, routed_dms, shared_dc, shared_dms, lut2,
                        true, exp_id, cur_g, tile_n, cur_rn, cur_row, h, padded_h,
                        tiles_h, r_groups, s_groups, dn_shared_mode, k_l, x0, x1, x2, x3);
                    ar0.w += dv.x; ar1.w += dv.y;
                  }
                }
              }
            }

            {
              float v0 = simd_sum(ar0.x), v1 = simd_sum(ar1.x);
              if (routed_fwht) { v0 *= 0.125f; v1 *= 0.125f; }
              if (lane == 0u) {
                const float sc_c = float(route_scores[ulong(b0) * top_k + s0]);
                const float ev0 = q4_round ? float(bfloat(v0)) : v0;
                const float ev1 = q4_round ? float(bfloat(v1)) : v1;
                sg_routed[b0 * P2_ROWS_SG + r_off + 0u] += float(bfloat(ev0 * sc_c));
                sg_routed[b0 * P2_ROWS_SG + r_off + 1u] += float(bfloat(ev1 * sc_c));
              }
            }
            if (nc > 1u) {
              float v0 = simd_sum(ar0.y), v1 = simd_sum(ar1.y);
              if (routed_fwht) { v0 *= 0.125f; v1 *= 0.125f; }
              if (lane == 0u) {
                const float sc_c = float(route_scores[ulong(b1) * top_k + s1]);
                const float ev0 = q4_round ? float(bfloat(v0)) : v0;
                const float ev1 = q4_round ? float(bfloat(v1)) : v1;
                sg_routed[b1 * P2_ROWS_SG + r_off + 0u] += float(bfloat(ev0 * sc_c));
                sg_routed[b1 * P2_ROWS_SG + r_off + 1u] += float(bfloat(ev1 * sc_c));
              }
            }
            if (nc > 2u) {
              float v0 = simd_sum(ar0.z), v1 = simd_sum(ar1.z);
              if (routed_fwht) { v0 *= 0.125f; v1 *= 0.125f; }
              if (lane == 0u) {
                const float sc_c = float(route_scores[ulong(b2) * top_k + s2]);
                const float ev0 = q4_round ? float(bfloat(v0)) : v0;
                const float ev1 = q4_round ? float(bfloat(v1)) : v1;
                sg_routed[b2 * P2_ROWS_SG + r_off + 0u] += float(bfloat(ev0 * sc_c));
                sg_routed[b2 * P2_ROWS_SG + r_off + 1u] += float(bfloat(ev1 * sc_c));
              }
            }
            if (nc > 3u) {
              float v0 = simd_sum(ar0.w), v1 = simd_sum(ar1.w);
              if (routed_fwht) { v0 *= 0.125f; v1 *= 0.125f; }
              if (lane == 0u) {
                const float sc_c = float(route_scores[ulong(b3) * top_k + s3]);
                const float ev0 = q4_round ? float(bfloat(v0)) : v0;
                const float ev1 = q4_round ? float(bfloat(v1)) : v1;
                sg_routed[b3 * P2_ROWS_SG + r_off + 0u] += float(bfloat(ev0 * sc_c));
                sg_routed[b3 * P2_ROWS_SG + r_off + 1u] += float(bfloat(ev1 * sc_c));
              }
            }
          }
        }
      }

      // Part C: Shared expert (rows tokens) + combine & store / ADD_SQ
      for (uint b0 = 0u; b0 < rows; b0 += 4u) {
        const uint nc = min(4u, rows - b0);
        for (uint r_off = 0u; r_off < P2_ROWS_SG; r_off += 2u) {
          const uint cur_rn = rn0 + r_off;
          const uint cur_row = row_sg + r_off;
          float4 ar0 = float4(0.0f), ar1 = float4(0.0f);

          for (uint g = 0u; g < groups; g += 8u) {
            const uint cur_g = g + q;
            const bool active = (cur_g < groups);
            half2 w0 = half2(0.0h), w1 = half2(0.0h), w2 = half2(0.0h), w3 = half2(0.0h);
            half2 w4 = half2(0.0h), w5 = half2(0.0h), w6 = half2(0.0h), w7 = half2(0.0h);
            half2 v0 = half2(0.0h), v1 = half2(0.0h), v2 = half2(0.0h), v3 = half2(0.0h);
            half2 v4 = half2(0.0h), v5 = half2(0.0h), v6 = half2(0.0h), v7 = half2(0.0h);
            half4 uh0 = half4(0.0h), uh1 = half4(0.0h);
            float sc0 = 0.0f, sc1 = 0.0f;
            if (dn_shared_mode == 1u && active) {
              const ulong idx = ulong(tile_n) * ulong(s_groups) + ulong(cur_g);
              const ulong ms_off = ulong(cur_g) * ulong(padded_h) + ulong(cur_row);
              device const uchar *dc_p = shared_dc + idx * 512ul + ulong(cur_rn) * 32ul;
              const uint2 ms2 = *reinterpret_cast<device const uint2 *>(shared_dms + ms_off);
              const uint2 cw0 = reinterpret_cast<device const uint2 *>(dc_p + 0ul)[k_l];
              const uint2 cw1 = reinterpret_cast<device const uint2 *>(dc_p + 32ul)[k_l];
              sc0 = as_type<float>((ms2.x & 0xFFFFu) << 16u);
              sc1 = as_type<float>((ms2.y & 0xFFFFu) << 16u);
              uh0 = moe9_mivfp4_decode_u4_h4(ms2.x);
              uh1 = moe9_mivfp4_decode_u4_h4(ms2.y);
              moe9_mivfp4_decode16_h2(cw0, lut2, w0, w1, w2, w3, w4, w5, w6, w7);
              moe9_mivfp4_decode16_h2(cw1, lut2, v0, v1, v2, v3, v4, v5, v6, v7);
            }

            {
              float4 x0, x1, x2, x3;
              moe9_down_load_mid16<PreTiled>(
                  mid_buf, b0 + 0u, top_k, slots, f, cur_g, k_l, lane, active, false,
                  dn_shared_mode, shared_fwht, true, shared_fwht, x0, x1, x2, x3);
              if (active) {
                if (dn_shared_mode == 1u) {
                  ar0.x = fma(sc0, moe9_mivfp4_dot16_f32_h2(w0, w1, w2, w3, w4, w5, w6, w7, uh0, x0, x1, x2, x3), ar0.x);
                  ar1.x = fma(sc1, moe9_mivfp4_dot16_f32_h2(v0, v1, v2, v3, v4, v5, v6, v7, uh1, x0, x1, x2, x3), ar1.x);
                } else {
                  const float4 dv = moe9_down_dot_1slot<Codebook, PreTiled, 2u>(
                      routed_dc, routed_dms, shared_dc, shared_dms, lut2,
                      false, 0u, cur_g, tile_n, cur_rn, cur_row, h, padded_h,
                      tiles_h, r_groups, s_groups, dn_shared_mode, k_l, x0, x1, x2, x3);
                  ar0.x += dv.x; ar1.x += dv.y;
                }
              }
            }
            if (nc > 1u) {
              float4 x0, x1, x2, x3;
              moe9_down_load_mid16<PreTiled>(
                  mid_buf, b0 + 1u, top_k, slots, f, cur_g, k_l, lane, active, false,
                  dn_shared_mode, shared_fwht, true, shared_fwht, x0, x1, x2, x3);
              if (active) {
                if (dn_shared_mode == 1u) {
                  ar0.y = fma(sc0, moe9_mivfp4_dot16_f32_h2(w0, w1, w2, w3, w4, w5, w6, w7, uh0, x0, x1, x2, x3), ar0.y);
                  ar1.y = fma(sc1, moe9_mivfp4_dot16_f32_h2(v0, v1, v2, v3, v4, v5, v6, v7, uh1, x0, x1, x2, x3), ar1.y);
                } else {
                  const float4 dv = moe9_down_dot_1slot<Codebook, PreTiled, 2u>(
                      routed_dc, routed_dms, shared_dc, shared_dms, lut2,
                      false, 0u, cur_g, tile_n, cur_rn, cur_row, h, padded_h,
                      tiles_h, r_groups, s_groups, dn_shared_mode, k_l, x0, x1, x2, x3);
                  ar0.y += dv.x; ar1.y += dv.y;
                }
              }
            }
            if (nc > 2u) {
              float4 x0, x1, x2, x3;
              moe9_down_load_mid16<PreTiled>(
                  mid_buf, b0 + 2u, top_k, slots, f, cur_g, k_l, lane, active, false,
                  dn_shared_mode, shared_fwht, true, shared_fwht, x0, x1, x2, x3);
              if (active) {
                if (dn_shared_mode == 1u) {
                  ar0.z = fma(sc0, moe9_mivfp4_dot16_f32_h2(w0, w1, w2, w3, w4, w5, w6, w7, uh0, x0, x1, x2, x3), ar0.z);
                  ar1.z = fma(sc1, moe9_mivfp4_dot16_f32_h2(v0, v1, v2, v3, v4, v5, v6, v7, uh1, x0, x1, x2, x3), ar1.z);
                } else {
                  const float4 dv = moe9_down_dot_1slot<Codebook, PreTiled, 2u>(
                      routed_dc, routed_dms, shared_dc, shared_dms, lut2,
                      false, 0u, cur_g, tile_n, cur_rn, cur_row, h, padded_h,
                      tiles_h, r_groups, s_groups, dn_shared_mode, k_l, x0, x1, x2, x3);
                  ar0.z += dv.x; ar1.z += dv.y;
                }
              }
            }
            if (nc > 3u) {
              float4 x0, x1, x2, x3;
              moe9_down_load_mid16<PreTiled>(
                  mid_buf, b0 + 3u, top_k, slots, f, cur_g, k_l, lane, active, false,
                  dn_shared_mode, shared_fwht, true, shared_fwht, x0, x1, x2, x3);
              if (active) {
                if (dn_shared_mode == 1u) {
                  ar0.w = fma(sc0, moe9_mivfp4_dot16_f32_h2(w0, w1, w2, w3, w4, w5, w6, w7, uh0, x0, x1, x2, x3), ar0.w);
                  ar1.w = fma(sc1, moe9_mivfp4_dot16_f32_h2(v0, v1, v2, v3, v4, v5, v6, v7, uh1, x0, x1, x2, x3), ar1.w);
                } else {
                  const float4 dv = moe9_down_dot_1slot<Codebook, PreTiled, 2u>(
                      routed_dc, routed_dms, shared_dc, shared_dms, lut2,
                      false, 0u, cur_g, tile_n, cur_rn, cur_row, h, padded_h,
                      tiles_h, r_groups, s_groups, dn_shared_mode, k_l, x0, x1, x2, x3);
                  ar0.w += dv.x; ar1.w += dv.y;
                }
              }
            }
          }

          for (uint k = 0u; k < nc; ++k) {
            const uint bk = b0 + k;
            const float av0 = (k == 0u) ? ar0.x : ((k == 1u) ? ar0.y : ((k == 2u) ? ar0.z : ar0.w));
            const float av1 = (k == 0u) ? ar1.x : ((k == 1u) ? ar1.y : ((k == 2u) ? ar1.z : ar1.w));
            float sv0 = simd_sum(av0);
            float sv1 = simd_sum(av1);
            if (shared_fwht) { sv0 *= 0.125f; sv1 *= 0.125f; }
            if (lane == 0u) {
              const float gate_logit = float(shared_gate_buf[bk]);
              const float raw_scale = 1.0f / (1.0f + exp(-gate_logit));
              const float sh_scale_q4 = float(bfloat(raw_scale));
              const ulong row_off = ulong(bk) * h + cur_row;
              const float sh_v0 = float(bfloat(sv0));
              const float sh_v1 = float(bfloat(sv1));
              const float st0 = q4_round ? float(bfloat(sh_scale_q4 * sh_v0)) : (raw_scale * sh_v0);
              const float st1 = q4_round ? float(bfloat(sh_scale_q4 * sh_v1)) : (raw_scale * sh_v1);
              const float df0 = float(bfloat(sg_routed[bk * P2_ROWS_SG + r_off + 0u])) + st0;
              const float df1 = float(bfloat(sg_routed[bk * P2_ROWS_SG + r_off + 1u])) + st1;
              if constexpr (ADD_SQ) {
                const bfloat h0 = bfloat(float(out_buf[row_off + 0u]) + float(bfloat(df0)));
                const bfloat h1 = bfloat(float(out_buf[row_off + 1u]) + float(bfloat(df1)));
                *reinterpret_cast<device bfloat2 *>(out_buf + row_off) = bfloat2(h0, h1);
                const float hf0 = float(h0), hf1 = float(h1);
                omlx_m5_rms_sq_atomic_add(rms_sq_buf, (flags >> 8u) * 8u + bk, fma(hf0, hf0, hf1 * hf1));
              } else {
                (void)rms_sq_buf;
                bfloat2 out2;
                if ((flags & 2u) != 0u) {
                  const bfloat2 res2 = *reinterpret_cast<device const bfloat2 *>(norm_or_res + row_off);
                  out2 = bfloat2(bfloat(float(res2.x) + df0), bfloat(float(res2.y) + df1));
                } else {
                  out2 = bfloat2(bfloat(df0), bfloat(df1));
                }
                *reinterpret_cast<device bfloat2 *>(out_buf + row_off) = out2;
              }
            }
          }
        }
      }
    }
  }
}

// ============================================================================
// Option 2 Entry Points: 1-Dispatch Full MoE Mega-Kernel (T=1 & BT=1..8)
// ============================================================================
template <uint Codebook, bool PreTiled, uint NUM_SG, uint P1_ROWS_SG, uint P2_ROWS_SG, bool ONLY_T1, bool Colocated = false>
inline void moe9_mivfp4_all_fused_impl(
    device const bfloat *norm,
    device const uchar *r_codes,
    device const uchar *r_aux0,
    device const uchar *r_aux1,
    device const uchar *sg_codes,
    device const uchar *sg_aux0,
    device const uchar *sg_aux1,
    device const uchar *routed_gc,
    device const uint *routed_gms,
    device const uchar *routed_uc,
    device const uint *routed_ums,
    device const uchar *routed_dc,
    device const uint *routed_dms,
    device const uchar *shared_gc,
    device const uint *shared_gms,
    device const uchar *shared_uc,
    device const uint *shared_ums,
    device const uchar *shared_dc,
    device const uint *shared_dms,
    device coherent(device) bfloat *router_logits,
    device coherent(device) uint *route_ids,
    device coherent(device) bfloat *route_scores,
    device coherent(device) bfloat *shared_gate_out,
    device coherent(device) bfloat *mid_buf,
    device bfloat *out_buf,
    device atomic_uint *sync_buf,
    threadgroup half2 (&lut2)[256],
    threadgroup float *tg_down_routed_flat,
    threadgroup uint *tg_exp,
    threadgroup float *tg_score,
    threadgroup uint (&tg_sync)[4],
    constant Moe9FusedAllParams &p,
    uint tid,
    uint lane,
    uint sg,
    uint tg_id) {
  constexpr uint TPTG = NUM_SG * 32u;
  if (p.rows == 0u || tg_id >= p.grid_tgs) {
    return;
  }
  const uint barrier_base = (p.layer_slot & 127u) * 2u;

  moe9_init_miv_lut2<Codebook>(lut2, tid, TPTG);

  moe9_fused_phase0_router_sgate<NUM_SG, ONLY_T1>(
      norm, r_codes, r_aux0, r_aux1, sg_codes, sg_aux0, sg_aux1,
      router_logits, shared_gate_out, p, tg_id, sg, lane);

  if (moe9_grid_barrier_arrive_or_wait(sync_buf, barrier_base + 0u, p.grid_tgs, tid, tg_sync)) {
    const uint r_max = ONLY_T1 ? 1u : p.rows;
    if (sg < r_max) {
      const uint norm_topk = (p.flags >> 5u) & 1u;
      moe9_qwen4_route_from_coherent(
          router_logits + ulong(sg) * p.num_experts,
          route_ids + ulong(sg) * p.top_k,
          route_scores + ulong(sg) * p.top_k,
          p.num_experts, p.top_k, norm_topk, lane);
    }
    if constexpr (!ONLY_T1) {
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
      if (tid == 0u) {
        moe9_build_unique_plan_to_sync(route_ids, route_scores, sync_buf, p.rows, p.top_k, p.num_experts);
      }
    }
    moe9_grid_barrier_release(sync_buf, barrier_base + 0u, p.grid_tgs, tid, tg_sync);
  }

  if constexpr (ONLY_T1) {
    if (tid < p.top_k) {
      tg_exp[tid] = route_ids[tid];
      tg_score[tid] = float(route_scores[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  moe9_fused_phase1_swiglu<Codebook, PreTiled, NUM_SG, P1_ROWS_SG, ONLY_T1, Colocated>(
      norm, routed_gc, routed_gms, routed_uc, routed_ums,
      shared_gc, shared_gms, shared_uc, shared_ums,
      mid_buf, sync_buf, lut2, tg_exp, tg_score,
      ONLY_T1 ? 1u : p.rows, p.f, p.h, p.up_routed_pad_k, p.up_shared_pad_k,
      p.up_shared_mode, p.num_experts, p.top_k, p.grid_tgs, tg_id, sg, lane);

  if (moe9_grid_barrier_arrive_or_wait(sync_buf, barrier_base + 1u, p.grid_tgs, tid, tg_sync)) {
    moe9_grid_barrier_release(sync_buf, barrier_base + 1u, p.grid_tgs, tid, tg_sync);
  }

  moe9_fused_phase2_down<Codebook, PreTiled, NUM_SG, P2_ROWS_SG, false, ONLY_T1>(
      mid_buf, route_scores, shared_gate_out, norm,
      routed_dc, routed_dms, shared_dc, shared_dms,
      out_buf, nullptr, sync_buf, lut2, tg_exp, tg_score, tg_down_routed_flat,
      ONLY_T1 ? 1u : p.rows, p.f, p.h, p.dn_routed_pad_k, p.dn_shared_pad_k,
      p.dn_shared_mode, p.num_experts, p.top_k, p.flags, p.grid_tgs, tg_id, sg, lane);
}

// ============================================================================
// Option 1 Entry Points: 1-Dispatch Fused SwiGLU + Down (T=1 & BT=1..8)
// ============================================================================
template <uint Codebook, bool PreTiled, uint NUM_SG, uint P1_ROWS_SG, uint P2_ROWS_SG, bool ADD_SQ, bool ONLY_T1, bool Colocated = false>
inline void moe9_mivfp4_ffn_fused_impl(
    device const bfloat *norm,
    device coherent(device) const uint *route_ids,
    device coherent(device) const bfloat *route_scores,
    device coherent(device) const bfloat *shared_gate_buf,
    device const bfloat *norm_or_res,
    device const uchar *routed_gc,
    device const uint *routed_gms,
    device const uchar *routed_uc,
    device const uint *routed_ums,
    device const uchar *routed_dc,
    device const uint *routed_dms,
    device const uchar *shared_gc,
    device const uint *shared_gms,
    device const uchar *shared_uc,
    device const uint *shared_ums,
    device const uchar *shared_dc,
    device const uint *shared_dms,
    device coherent(device) bfloat *mid_buf,
    device bfloat *out_buf,
    device atomic_uint *sync_buf,
    device atomic_uint *rms_sq_buf,
    threadgroup half2 (&lut2)[256],
    threadgroup float *tg_down_routed_flat,
    threadgroup uint *tg_exp,
    threadgroup float *tg_score,
    threadgroup uint (&tg_sync)[4],
    constant Moe9FusedFfnParams &p,
    uint tid,
    uint lane,
    uint sg,
    uint tg_id) {
  constexpr uint TPTG = NUM_SG * 32u;
  if (p.rows == 0u || tg_id >= p.grid_tgs) {
    return;
  }
  const uint barrier_base = (p.layer_slot & 127u) * 2u;

  moe9_init_miv_lut2<Codebook>(lut2, tid, TPTG);
  if constexpr (ONLY_T1) {
    if (tid < p.top_k) {
      tg_exp[tid] = route_ids[tid];
      tg_score[tid] = float(route_scores[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    if (tg_id == 0u && tid == 0u) {
      moe9_build_unique_plan_to_sync(route_ids, route_scores, sync_buf, p.rows, p.top_k, p.num_experts);
    }
    if (moe9_grid_barrier_arrive_or_wait(sync_buf, barrier_base + 0u, p.grid_tgs, tid, tg_sync)) {
      moe9_grid_barrier_release(sync_buf, barrier_base + 0u, p.grid_tgs, tid, tg_sync);
    }
  }

  moe9_fused_phase1_swiglu<Codebook, PreTiled, NUM_SG, P1_ROWS_SG, ONLY_T1, Colocated>(
      norm, routed_gc, routed_gms, routed_uc, routed_ums,
      shared_gc, shared_gms, shared_uc, shared_ums,
      mid_buf, sync_buf, lut2, tg_exp, tg_score,
      ONLY_T1 ? 1u : p.rows, p.f, p.h, p.up_routed_pad_k, p.up_shared_pad_k,
      p.up_shared_mode, p.num_experts, p.top_k, p.grid_tgs, tg_id, sg, lane);

  if (moe9_grid_barrier_arrive_or_wait(sync_buf, barrier_base + 1u, p.grid_tgs, tid, tg_sync)) {
    moe9_grid_barrier_release(sync_buf, barrier_base + 1u, p.grid_tgs, tid, tg_sync);
  }

  moe9_fused_phase2_down<Codebook, PreTiled, NUM_SG, P2_ROWS_SG, ADD_SQ, ONLY_T1>(
      mid_buf, route_scores, shared_gate_buf, norm_or_res,
      routed_dc, routed_dms, shared_dc, shared_dms,
      out_buf, rms_sq_buf, sync_buf, lut2, tg_exp, tg_score, tg_down_routed_flat,
      ONLY_T1 ? 1u : p.rows, p.f, p.h, p.dn_routed_pad_k, p.dn_shared_pad_k,
      p.dn_shared_mode, p.num_experts, p.top_k, p.flags, p.grid_tgs, tg_id, sg, lane);
}

#define OMLX_M5_MOE9_ALL_FUSED_INSTANTIATE(PREFIX, CB, PRETILED, COLOC, TAG, NUM_SG, P1R, P2R, TPTG) \
  [[max_total_threads_per_threadgroup(TPTG)]]                                                 \
  kernel void omlx_m5_moe9_##PREFIX##_all_fused_##TAG##_t1(                                   \
      device const bfloat *norm [[buffer(0)]],                                                \
      device const uchar *r_codes [[buffer(1)]],                                              \
      device const uchar *r_aux0 [[buffer(2)]],                                               \
      device const uchar *r_aux1 [[buffer(3)]],                                               \
      device const uchar *sg_codes [[buffer(4)]],                                             \
      device const uchar *sg_aux0 [[buffer(5)]],                                              \
      device const uchar *sg_aux1 [[buffer(6)]],                                              \
      device const uchar *routed_gc [[buffer(7)]],                                            \
      device const uint *routed_gms [[buffer(8)]],                                            \
      device const uchar *routed_uc [[buffer(9)]],                                            \
      device const uint *routed_ums [[buffer(10)]],                                           \
      device const uchar *routed_dc [[buffer(11)]],                                           \
      device const uint *routed_dms [[buffer(12)]],                                           \
      device const uchar *shared_gc [[buffer(13)]],                                           \
      device const uint *shared_gms [[buffer(14)]],                                           \
      device const uchar *shared_uc [[buffer(15)]],                                           \
      device const uint *shared_ums [[buffer(16)]],                                           \
      device const uchar *shared_dc [[buffer(17)]],                                           \
      device const uint *shared_dms [[buffer(18)]],                                           \
      device coherent(device) bfloat *router_logits [[buffer(19)]],                           \
      device coherent(device) uint *route_ids [[buffer(20)]],                                 \
      device coherent(device) bfloat *route_scores [[buffer(21)]],                            \
      device coherent(device) bfloat *shared_gate_out [[buffer(22)]],                         \
      device coherent(device) bfloat *mid_buf [[buffer(23)]],                                 \
      device bfloat *out_buf [[buffer(24)]],                                                  \
      device atomic_uint *sync_buf [[buffer(25)]],                                            \
      constant Moe9FusedAllParams &p [[buffer(26)]],                                          \
      uint tid [[thread_index_in_threadgroup]],                                               \
      uint lane [[thread_index_in_simdgroup]],                                                \
      uint sg [[simdgroup_index_in_threadgroup]],                                             \
      uint3 tg [[threadgroup_position_in_grid]]) {                                            \
    threadgroup half2 lut2[256];                                                              \
    threadgroup uint tg_exp[12];                                                              \
    threadgroup float tg_score[12];                                                           \
    threadgroup uint tg_sync[4];                                                              \
    moe9_mivfp4_all_fused_impl<CB, PRETILED, NUM_SG, P1R, P2R, true, COLOC>(                  \
        norm, r_codes, r_aux0, r_aux1, sg_codes, sg_aux0, sg_aux1,                            \
        routed_gc, routed_gms, routed_uc, routed_ums, routed_dc, routed_dms,                  \
        shared_gc, shared_gms, shared_uc, shared_ums, shared_dc, shared_dms,                  \
        router_logits, route_ids, route_scores, shared_gate_out, mid_buf,                     \
        out_buf, sync_buf, lut2, nullptr, tg_exp, tg_score, tg_sync,                          \
        p, tid, lane, sg, tg.x);                                                              \
  }                                                                                           \
  [[max_total_threads_per_threadgroup(TPTG)]]                                                 \
  kernel void omlx_m5_moe9_##PREFIX##_all_fused_##TAG##_bt(                                   \
      device const bfloat *norm [[buffer(0)]],                                                \
      device const uchar *r_codes [[buffer(1)]],                                              \
      device const uchar *r_aux0 [[buffer(2)]],                                               \
      device const uchar *r_aux1 [[buffer(3)]],                                               \
      device const uchar *sg_codes [[buffer(4)]],                                             \
      device const uchar *sg_aux0 [[buffer(5)]],                                              \
      device const uchar *sg_aux1 [[buffer(6)]],                                              \
      device const uchar *routed_gc [[buffer(7)]],                                            \
      device const uint *routed_gms [[buffer(8)]],                                            \
      device const uchar *routed_uc [[buffer(9)]],                                            \
      device const uint *routed_ums [[buffer(10)]],                                           \
      device const uchar *routed_dc [[buffer(11)]],                                           \
      device const uint *routed_dms [[buffer(12)]],                                           \
      device const uchar *shared_gc [[buffer(13)]],                                           \
      device const uint *shared_gms [[buffer(14)]],                                           \
      device const uchar *shared_uc [[buffer(15)]],                                           \
      device const uint *shared_ums [[buffer(16)]],                                           \
      device const uchar *shared_dc [[buffer(17)]],                                           \
      device const uint *shared_dms [[buffer(18)]],                                           \
      device coherent(device) bfloat *router_logits [[buffer(19)]],                           \
      device coherent(device) uint *route_ids [[buffer(20)]],                                 \
      device coherent(device) bfloat *route_scores [[buffer(21)]],                            \
      device coherent(device) bfloat *shared_gate_out [[buffer(22)]],                         \
      device coherent(device) bfloat *mid_buf [[buffer(23)]],                                 \
      device bfloat *out_buf [[buffer(24)]],                                                  \
      device atomic_uint *sync_buf [[buffer(25)]],                                            \
      constant Moe9FusedAllParams &p [[buffer(26)]],                                          \
      uint tid [[thread_index_in_threadgroup]],                                               \
      uint lane [[thread_index_in_simdgroup]],                                                \
      uint sg [[simdgroup_index_in_threadgroup]],                                             \
      uint3 tg [[threadgroup_position_in_grid]]) {                                            \
    threadgroup half2 lut2[256];                                                              \
    threadgroup float tg_down_routed[NUM_SG * 8u * P2R];                                      \
    threadgroup uint tg_sync[4];                                                              \
    moe9_mivfp4_all_fused_impl<CB, PRETILED, NUM_SG, P1R, P2R, false, COLOC>(                 \
        norm, r_codes, r_aux0, r_aux1, sg_codes, sg_aux0, sg_aux1,                            \
        routed_gc, routed_gms, routed_uc, routed_ums, routed_dc, routed_dms,                  \
        shared_gc, shared_gms, shared_uc, shared_ums, shared_dc, shared_dms,                  \
        router_logits, route_ids, route_scores, shared_gate_out, mid_buf,                     \
        out_buf, sync_buf, lut2, tg_down_routed, nullptr, nullptr, tg_sync,                   \
        p, tid, lane, sg, tg.x);                                                              \
  }

#define OMLX_M5_MOE9_FFN_FUSED_INSTANTIATE(PREFIX, CB, PRETILED, COLOC, TAG, NUM_SG, P1R, P2R, TPTG) \
  [[max_total_threads_per_threadgroup(TPTG)]]                                                 \
  kernel void omlx_m5_moe9_##PREFIX##_ffn_fused_##TAG##_t1(                                   \
      device const bfloat *norm [[buffer(0)]],                                                \
      device coherent(device) const uint *route_ids [[buffer(1)]],                            \
      device coherent(device) const bfloat *route_scores [[buffer(2)]],                       \
      device coherent(device) const bfloat *shared_gate_buf [[buffer(3)]],                    \
      device const bfloat *norm_or_res [[buffer(4)]],                                         \
      device const uchar *routed_gc [[buffer(5)]],                                            \
      device const uint *routed_gms [[buffer(6)]],                                            \
      device const uchar *routed_uc [[buffer(7)]],                                            \
      device const uint *routed_ums [[buffer(8)]],                                            \
      device const uchar *routed_dc [[buffer(9)]],                                            \
      device const uint *routed_dms [[buffer(10)]],                                           \
      device const uchar *shared_gc [[buffer(11)]],                                           \
      device const uint *shared_gms [[buffer(12)]],                                           \
      device const uchar *shared_uc [[buffer(13)]],                                           \
      device const uint *shared_ums [[buffer(14)]],                                           \
      device const uchar *shared_dc [[buffer(15)]],                                           \
      device const uint *shared_dms [[buffer(16)]],                                           \
      device coherent(device) bfloat *mid_buf [[buffer(17)]],                                 \
      device bfloat *out_buf [[buffer(18)]],                                                  \
      device atomic_uint *sync_buf [[buffer(19)]],                                            \
      constant Moe9FusedFfnParams &p [[buffer(20)]],                                          \
      uint tid [[thread_index_in_threadgroup]],                                               \
      uint lane [[thread_index_in_simdgroup]],                                                \
      uint sg [[simdgroup_index_in_threadgroup]],                                             \
      uint3 tg [[threadgroup_position_in_grid]]) {                                            \
    threadgroup half2 lut2[256];                                                              \
    threadgroup uint tg_exp[12];                                                              \
    threadgroup float tg_score[12];                                                           \
    threadgroup uint tg_sync[4];                                                              \
    moe9_mivfp4_ffn_fused_impl<CB, PRETILED, NUM_SG, P1R, P2R, false, true, COLOC>(           \
        norm, route_ids, route_scores, shared_gate_buf, norm_or_res,                          \
        routed_gc, routed_gms, routed_uc, routed_ums, routed_dc, routed_dms,                  \
        shared_gc, shared_gms, shared_uc, shared_ums, shared_dc, shared_dms,                  \
        mid_buf, out_buf, sync_buf, nullptr, lut2, nullptr, tg_exp,                           \
        tg_score, tg_sync, p, tid, lane, sg, tg.x);                                           \
  }                                                                                           \
  [[max_total_threads_per_threadgroup(TPTG)]]                                                 \
  kernel void omlx_m5_moe9_##PREFIX##_ffn_fused_##TAG##_add_sq_t1(                            \
      device const bfloat *norm [[buffer(0)]],                                                \
      device coherent(device) const uint *route_ids [[buffer(1)]],                            \
      device coherent(device) const bfloat *route_scores [[buffer(2)]],                       \
      device coherent(device) const bfloat *shared_gate_buf [[buffer(3)]],                    \
      device const bfloat *norm_in [[buffer(4)]],                                             \
      device const uchar *routed_gc [[buffer(5)]],                                            \
      device const uint *routed_gms [[buffer(6)]],                                            \
      device const uchar *routed_uc [[buffer(7)]],                                            \
      device const uint *routed_ums [[buffer(8)]],                                            \
      device const uchar *routed_dc [[buffer(9)]],                                            \
      device const uint *routed_dms [[buffer(10)]],                                           \
      device const uchar *shared_gc [[buffer(11)]],                                           \
      device const uint *shared_gms [[buffer(12)]],                                           \
      device const uchar *shared_uc [[buffer(13)]],                                           \
      device const uint *shared_ums [[buffer(14)]],                                           \
      device const uchar *shared_dc [[buffer(15)]],                                           \
      device const uint *shared_dms [[buffer(16)]],                                           \
      device coherent(device) bfloat *mid_buf [[buffer(17)]],                                 \
      device bfloat *hidden_inout [[buffer(18)]],                                             \
      device atomic_uint *sync_buf [[buffer(19)]],                                            \
      device atomic_uint *rms_sq_buf [[buffer(20)]],                                          \
      constant Moe9FusedFfnParams &p [[buffer(21)]],                                          \
      uint tid [[thread_index_in_threadgroup]],                                               \
      uint lane [[thread_index_in_simdgroup]],                                                \
      uint sg [[simdgroup_index_in_threadgroup]],                                             \
      uint3 tg [[threadgroup_position_in_grid]]) {                                            \
    threadgroup half2 lut2[256];                                                              \
    threadgroup uint tg_exp[12];                                                              \
    threadgroup float tg_score[12];                                                           \
    threadgroup uint tg_sync[4];                                                              \
    moe9_mivfp4_ffn_fused_impl<CB, PRETILED, NUM_SG, P1R, P2R, true, true, COLOC>(            \
        norm, route_ids, route_scores, shared_gate_buf, norm_in,                              \
        routed_gc, routed_gms, routed_uc, routed_ums, routed_dc, routed_dms,                  \
        shared_gc, shared_gms, shared_uc, shared_ums, shared_dc, shared_dms,                  \
        mid_buf, hidden_inout, sync_buf, rms_sq_buf, lut2, nullptr,                           \
        tg_exp, tg_score, tg_sync, p, tid, lane, sg, tg.x);                                   \
  }                                                                                           \
  [[max_total_threads_per_threadgroup(TPTG)]]                                                 \
  kernel void omlx_m5_moe9_##PREFIX##_ffn_fused_##TAG##_bt(                                   \
      device const bfloat *norm [[buffer(0)]],                                                \
      device coherent(device) const uint *route_ids [[buffer(1)]],                            \
      device coherent(device) const bfloat *route_scores [[buffer(2)]],                       \
      device coherent(device) const bfloat *shared_gate_buf [[buffer(3)]],                    \
      device const bfloat *norm_or_res [[buffer(4)]],                                         \
      device const uchar *routed_gc [[buffer(5)]],                                            \
      device const uint *routed_gms [[buffer(6)]],                                            \
      device const uchar *routed_uc [[buffer(7)]],                                            \
      device const uint *routed_ums [[buffer(8)]],                                            \
      device const uchar *routed_dc [[buffer(9)]],                                            \
      device const uint *routed_dms [[buffer(10)]],                                           \
      device const uchar *shared_gc [[buffer(11)]],                                           \
      device const uint *shared_gms [[buffer(12)]],                                           \
      device const uchar *shared_uc [[buffer(13)]],                                           \
      device const uint *shared_ums [[buffer(14)]],                                           \
      device const uchar *shared_dc [[buffer(15)]],                                           \
      device const uint *shared_dms [[buffer(16)]],                                           \
      device coherent(device) bfloat *mid_buf [[buffer(17)]],                                 \
      device bfloat *out_buf [[buffer(18)]],                                                  \
      device atomic_uint *sync_buf [[buffer(19)]],                                            \
      constant Moe9FusedFfnParams &p [[buffer(20)]],                                          \
      uint tid [[thread_index_in_threadgroup]],                                               \
      uint lane [[thread_index_in_simdgroup]],                                                \
      uint sg [[simdgroup_index_in_threadgroup]],                                             \
      uint3 tg [[threadgroup_position_in_grid]]) {                                            \
    threadgroup half2 lut2[256];                                                              \
    threadgroup float tg_down_routed[NUM_SG * 8u * P2R];                                      \
    threadgroup uint tg_sync[4];                                                              \
    moe9_mivfp4_ffn_fused_impl<CB, PRETILED, NUM_SG, P1R, P2R, false, false, COLOC>(          \
        norm, route_ids, route_scores, shared_gate_buf, norm_or_res,                          \
        routed_gc, routed_gms, routed_uc, routed_ums, routed_dc, routed_dms,                  \
        shared_gc, shared_gms, shared_uc, shared_ums, shared_dc, shared_dms,                  \
        mid_buf, out_buf, sync_buf, nullptr, lut2, tg_down_routed, nullptr,                   \
        nullptr, tg_sync, p, tid, lane, sg, tg.x);                                            \
  }                                                                                           \
  [[max_total_threads_per_threadgroup(TPTG)]]                                                 \
  kernel void omlx_m5_moe9_##PREFIX##_ffn_fused_##TAG##_add_sq_bt(                            \
      device const bfloat *norm [[buffer(0)]],                                                \
      device coherent(device) const uint *route_ids [[buffer(1)]],                            \
      device coherent(device) const bfloat *route_scores [[buffer(2)]],                       \
      device coherent(device) const bfloat *shared_gate_buf [[buffer(3)]],                    \
      device const bfloat *norm_in [[buffer(4)]],                                             \
      device const uchar *routed_gc [[buffer(5)]],                                            \
      device const uint *routed_gms [[buffer(6)]],                                            \
      device const uchar *routed_uc [[buffer(7)]],                                            \
      device const uint *routed_ums [[buffer(8)]],                                            \
      device const uchar *routed_dc [[buffer(9)]],                                            \
      device const uint *routed_dms [[buffer(10)]],                                           \
      device const uchar *shared_gc [[buffer(11)]],                                           \
      device const uint *shared_gms [[buffer(12)]],                                           \
      device const uchar *shared_uc [[buffer(13)]],                                           \
      device const uint *shared_ums [[buffer(14)]],                                           \
      device const uchar *shared_dc [[buffer(15)]],                                           \
      device const uint *shared_dms [[buffer(16)]],                                           \
      device coherent(device) bfloat *mid_buf [[buffer(17)]],                                 \
      device bfloat *hidden_inout [[buffer(18)]],                                             \
      device atomic_uint *sync_buf [[buffer(19)]],                                            \
      device atomic_uint *rms_sq_buf [[buffer(20)]],                                          \
      constant Moe9FusedFfnParams &p [[buffer(21)]],                                          \
      uint tid [[thread_index_in_threadgroup]],                                               \
      uint lane [[thread_index_in_simdgroup]],                                                \
      uint sg [[simdgroup_index_in_threadgroup]],                                             \
      uint3 tg [[threadgroup_position_in_grid]]) {                                            \
    threadgroup half2 lut2[256];                                                              \
    threadgroup float tg_down_routed[NUM_SG * 8u * P2R];                                      \
    threadgroup uint tg_sync[4];                                                              \
    moe9_mivfp4_ffn_fused_impl<CB, PRETILED, NUM_SG, P1R, P2R, true, false, COLOC>(           \
        norm, route_ids, route_scores, shared_gate_buf, norm_in,                              \
        routed_gc, routed_gms, routed_uc, routed_ums, routed_dc, routed_dms,                  \
        shared_gc, shared_gms, shared_uc, shared_ums, shared_dc, shared_dms,                  \
        mid_buf, hidden_inout, sync_buf, rms_sq_buf, lut2, tg_down_routed,                    \
        nullptr, nullptr, tg_sync, p, tid, lane, sg, tg.x);                                   \
  }

OMLX_M5_MOE9_ALL_FUSED_INSTANTIATE(mivfp4_gauss, 1u, true, false, t256, 8u, 4u, 4u, 256)
OMLX_M5_MOE9_ALL_FUSED_INSTANTIATE(mivfp4_gauss, 1u, true, false, t512, 16u, 2u, 2u, 512)
OMLX_M5_MOE9_ALL_FUSED_INSTANTIATE(mivfp4_e2m1, 0u, true, false, t256, 8u, 4u, 4u, 256)
OMLX_M5_MOE9_ALL_FUSED_INSTANTIATE(mivfp4_e2m1, 0u, true, false, t512, 16u, 2u, 2u, 512)
OMLX_M5_MOE9_ALL_FUSED_INSTANTIATE(mivfp4_gauss_coloc, 1u, true, true, t256, 8u, 4u, 4u, 256)
OMLX_M5_MOE9_ALL_FUSED_INSTANTIATE(mivfp4_gauss_coloc, 1u, true, true, t512, 16u, 2u, 2u, 512)
OMLX_M5_MOE9_ALL_FUSED_INSTANTIATE(mivfp4_e2m1_coloc, 0u, true, true, t256, 8u, 4u, 4u, 256)
OMLX_M5_MOE9_ALL_FUSED_INSTANTIATE(mivfp4_e2m1_coloc, 0u, true, true, t512, 16u, 2u, 2u, 512)
OMLX_M5_MOE9_ALL_FUSED_INSTANTIATE(mivfp4_gauss_untiled, 1u, false, false, t256, 8u, 4u, 4u, 256)
OMLX_M5_MOE9_ALL_FUSED_INSTANTIATE(mivfp4_e2m1_untiled, 0u, false, false, t256, 8u, 4u, 4u, 256)

OMLX_M5_MOE9_FFN_FUSED_INSTANTIATE(mivfp4_gauss, 1u, true, false, t256, 8u, 4u, 4u, 256)
OMLX_M5_MOE9_FFN_FUSED_INSTANTIATE(mivfp4_gauss, 1u, true, false, t512, 16u, 2u, 2u, 512)
OMLX_M5_MOE9_FFN_FUSED_INSTANTIATE(mivfp4_e2m1, 0u, true, false, t256, 8u, 4u, 4u, 256)
OMLX_M5_MOE9_FFN_FUSED_INSTANTIATE(mivfp4_e2m1, 0u, true, false, t512, 16u, 2u, 2u, 512)
OMLX_M5_MOE9_FFN_FUSED_INSTANTIATE(mivfp4_gauss_coloc, 1u, true, true, t256, 8u, 4u, 4u, 256)
OMLX_M5_MOE9_FFN_FUSED_INSTANTIATE(mivfp4_gauss_coloc, 1u, true, true, t512, 16u, 2u, 2u, 512)
OMLX_M5_MOE9_FFN_FUSED_INSTANTIATE(mivfp4_e2m1_coloc, 0u, true, true, t256, 8u, 4u, 4u, 256)
OMLX_M5_MOE9_FFN_FUSED_INSTANTIATE(mivfp4_e2m1_coloc, 0u, true, true, t512, 16u, 2u, 2u, 512)
OMLX_M5_MOE9_FFN_FUSED_INSTANTIATE(mivfp4_gauss_untiled, 1u, false, false, t256, 8u, 4u, 4u, 256)
OMLX_M5_MOE9_FFN_FUSED_INSTANTIATE(mivfp4_e2m1_untiled, 0u, false, false, t256, 8u, 4u, 4u, 256)
#undef OMLX_M5_MOE9_ALL_FUSED_INSTANTIATE
#undef OMLX_M5_MOE9_FFN_FUSED_INSTANTIATE

// ============================================================================
// Stage-4 P5d: High-Occupancy Deduplicated MoE9 SwiGLU + BN=16 Down Kernels
// (T=2..8, top_k=1..11, E<=512, 0-ULP bit-exact to non-dedup moe9_bt!)
//
// Hardware invariants enforced (Apple10 80-core M5 Ultra):
// - Keep threadgroup half2 lut2[256] (2.84x faster than dynamic simd_shuffle).
// - ZERO dynamic simd_shuffles (constant simd_shuffle_xor only).
// - ZERO AIR stack allocas (zero runtime-indexed private arrays).
// - 0 B Apple10 register spill & high occupancy:
//   * swiglu_dedup_bt: 256 thr (8 SGs x 2 rows = 16 rows/TG = 1 full BN=16
//     NAX tile; 40 TGs/unique expert = 1,280 active TGs = 128 SGs/core on 80c!).
//     Reads (gate, up) ONCE per unique expert across active tokens in tok_mask.
//   * down_v3_bn16_dedup[_add_sq]_bt: 160 TGs x 256 thr (8 SGs/TG = 16 SGs/core
//     on 80c, 2.00 waves, independent of rows!). Splits 8 SGs into 4 row-quads
//     x 2 parallel unique-expert streams reading every 512 B NAX tile 1.0x,
//     storing unweighted per-slot partials into tg_slot_out[8][12][16] (6 KiB)
//     and reducing sl = 0..top_k-1 + shared in exact canonical order (0-ULP!).
// ============================================================================

__attribute__((always_inline)) inline float moe9_mivfp4_dot16_bf4_lut_linear_cw(
    uint2 cw,
    uint k_l,
    uint ms_u,
    bfloat4 b0, bfloat4 b1, bfloat4 b2, bfloat4 b3,
    threadgroup const half2 *lut2) {
  const float us = float(as_type<half>(ushort(0x6400u | ((ms_u >> (16u + k_l * 4u)) & 0xFu))) - 1024.0h);
  half2 p0 = lut2[cw.x & 0xFFu];
  half2 p1 = lut2[(cw.x >> 8u) & 0xFFu];
  float d = fma(float(b0.w), float(p1.y), fma(float(b0.z), float(p1.x), fma(float(b0.y), float(p0.y), float(b0.x) * float(p0.x))));
  p0 = lut2[(cw.x >> 16u) & 0xFFu];
  p1 = lut2[cw.x >> 24u];
  d = fma(float(b1.w), float(p1.y), fma(float(b1.z), float(p1.x), fma(float(b1.y), float(p0.y), fma(float(b1.x), float(p0.x), d))));
  p0 = lut2[cw.y & 0xFFu];
  p1 = lut2[(cw.y >> 8u) & 0xFFu];
  d = fma(float(b2.w), float(p1.y), fma(float(b2.z), float(p1.x), fma(float(b2.y), float(p0.y), fma(float(b2.x), float(p0.x), d))));
  p0 = lut2[(cw.y >> 16u) & 0xFFu];
  p1 = lut2[cw.y >> 24u];
  d = fma(float(b3.w), float(p1.y), fma(float(b3.z), float(p1.x), fma(float(b3.y), float(p0.y), fma(float(b3.x), float(p0.x), d))));
  return us * d;
}

__attribute__((always_inline)) inline float moe9_mivfp4_dot16_f32_lut_linear_cw(
    uint2 cw,
    uint k_l,
    uint ms_u,
    float4 x0, float4 x1, float4 x2, float4 x3,
    threadgroup const half2 *lut2) {
  const float us = float(as_type<half>(ushort(0x6400u | ((ms_u >> (16u + k_l * 4u)) & 0xFu))) - 1024.0h);
  half2 p0 = lut2[cw.x & 0xFFu];
  half2 p1 = lut2[(cw.x >> 8u) & 0xFFu];
  float d = fma(x0.w, float(p1.y), fma(x0.z, float(p1.x), fma(x0.y, float(p0.y), x0.x * float(p0.x))));
  p0 = lut2[(cw.x >> 16u) & 0xFFu];
  p1 = lut2[cw.x >> 24u];
  d = fma(x1.w, float(p1.y), fma(x1.z, float(p1.x), fma(x1.y, float(p0.y), fma(x1.x, float(p0.x), d))));
  p0 = lut2[cw.y & 0xFFu];
  p1 = lut2[(cw.y >> 8u) & 0xFFu];
  d = fma(x2.w, float(p1.y), fma(x2.z, float(p1.x), fma(x2.y, float(p0.y), fma(x2.x, float(p0.x), d))));
  p0 = lut2[(cw.y >> 16u) & 0xFFu];
  p1 = lut2[cw.y >> 24u];
  d = fma(x3.w, float(p1.y), fma(x3.z, float(p1.x), fma(x3.y, float(p0.y), fma(x3.x, float(p0.x), d))));
  return us * d;
}

template <uint OtherCb>
__attribute__((always_inline)) inline float moe9_mivfp4_dot16_f32_other_pi64_cw(
    uint2 cw,
    uint ms_u,
    float4 x0, float4 x1, float4 x2, float4 x3) {
  const half4 uh = moe9_mivfp4_decode_u4_h4(ms_u);
  float d0 = x0.x * omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.x);
  d0 = fma(x0.y, omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.x >>  4u), d0);
  d0 = fma(x0.z, omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.x >>  8u), d0);
  d0 = fma(x0.w, omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.x >> 12u), d0);
  float d1 = x1.x * omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.x >> 16u);
  d1 = fma(x1.y, omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.x >> 20u), d1);
  d1 = fma(x1.z, omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.x >> 24u), d1);
  d1 = fma(x1.w, omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.x >> 28u), d1);
  float d2 = x2.x * omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.y);
  d2 = fma(x2.y, omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.y >>  4u), d2);
  d2 = fma(x2.z, omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.y >>  8u), d2);
  d2 = fma(x2.w, omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.y >> 12u), d2);
  float d3 = x3.x * omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.y >> 16u);
  d3 = fma(x3.y, omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.y >> 20u), d3);
  d3 = fma(x3.z, omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.y >> 24u), d3);
  d3 = fma(x3.w, omlx_m5_mivfp4_decode_unit_f32<OtherCb>(cw.y >> 28u), d3);
  return fma(float(uh.x), d0, fma(float(uh.y), d1, fma(float(uh.z), d2, float(uh.w) * d3)));
}

__attribute__((always_inline)) inline void moe9_dedup_commit_swiglu1(
    float ag,
    float au,
    uint b,
    uint slots_packed,
    uint slots,
    uint f,
    uint row_sg,
    uint lane,
    device bfloat *mid_out) {
  const float gsum = simd_sum(ag);
  const float usum = simd_sum(au);
  if (lane == 0u) {
    const uint sl = (slots_packed >> (b * 4u)) & 0xFu;
    mid_out[ulong(b * slots + sl) * f + row_sg] =
        bfloat(nax_silu_f32(float(bfloat(gsum))) * float(bfloat(usum)));
  }
}

__attribute__((always_inline)) inline float2 moe9_dedup_mivfp4_pi64_tok1(
    device const bfloat *norm,
    uint b,
    uint h,
    uint cur_g,
    uint k_l,
    uint2 gcw, uint2 ucw,
    uint gp, uint up,
    float gsc, float usc,
    threadgroup const half2 *lut2,
    float ag_in,
    float au_in) {
  device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(
      norm + ulong(b) * h + ulong(cur_g) * 64ul);
  const bfloat4 b0 = xb4[0u + k_l];
  const bfloat4 b1 = xb4[4u + k_l];
  const bfloat4 b2 = xb4[8u + k_l];
  const bfloat4 b3 = xb4[12u + k_l];
  return float2(
      fma(gsc, moe9_mivfp4_dot16_bf4_lut_pi64_cw(gcw, gp, b0, b1, b2, b3, lut2), ag_in),
      fma(usc, moe9_mivfp4_dot16_bf4_lut_pi64_cw(ucw, up, b0, b1, b2, b3, lut2), au_in));
}

__attribute__((always_inline)) inline float2 moe9_dedup_mivfp4_linear_tok1(
    device const bfloat *norm,
    uint b,
    uint h,
    uint cur_g,
    uint k_l,
    uint2 gcw, uint2 ucw,
    uint gp, uint up,
    float gsc, float usc,
    threadgroup const half2 *lut2,
    float ag_in,
    float au_in) {
  device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(
      norm + ulong(b) * h + ulong(cur_g) * 64ul);
  const bfloat4 b0 = xb4[k_l * 4u + 0u];
  const bfloat4 b1 = xb4[k_l * 4u + 1u];
  const bfloat4 b2 = xb4[k_l * 4u + 2u];
  const bfloat4 b3 = xb4[k_l * 4u + 3u];
  return float2(
      fma(gsc, moe9_mivfp4_dot16_bf4_lut_linear_cw(gcw, k_l, gp, b0, b1, b2, b3, lut2), ag_in),
      fma(usc, moe9_mivfp4_dot16_bf4_lut_linear_cw(ucw, k_l, up, b0, b1, b2, b3, lut2), au_in));
}

__attribute__((always_inline)) inline void moe9_dedup_commit_swiglu4(
    float4 ag,
    float4 au,
    uint b,
    uint slots_packed,
    uint slots,
    uint f,
    uint row_sg,
    uint lane,
    device bfloat *mid_out) {
  bfloat4 out4;
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < 4u; ++r) {
    out4[r] = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag[r])))) *
                     float(bfloat(simd_sum(au[r]))));
  }
  if (lane == 0u) {
    const uint sl = (slots_packed >> (b * 4u)) & 0xFu;
    *reinterpret_cast<device bfloat4 *>(
        mid_out + ulong(b * slots + sl) * f + row_sg) = out4;
  }
}

__attribute__((always_inline)) inline float moe9_q8_dot16_bf4_pi64(
    device const uchar *c_row,
    uint k_l,
    uint sb_u,
    bfloat4 b0, bfloat4 b1, bfloat4 b2, bfloat4 b3,
    float lsum16,
    float acc) {
  const float sc = as_type<float>((sb_u & 0xFFFFu) << 16u);
  const float bi = as_type<float>(sb_u & 0xFFFF0000u) - 1024.0f * sc;
  const uint4 cw = reinterpret_cast<device const uint4 *>(c_row)[k_l];
  float d = fma(float(b0.x), float(as_type<half>(ushort(0x6400u | (cw.x & 0xFFu)))), 0.0f);
  d = fma(float(b0.y), float(as_type<half>(ushort(0x6400u | ((cw.x >> 8u) & 0xFFu)))), d);
  d = fma(float(b0.z), float(as_type<half>(ushort(0x6400u | ((cw.x >> 16u) & 0xFFu)))), d);
  d = fma(float(b0.w), float(as_type<half>(ushort(0x6400u | (cw.x >> 24u)))), d);
  d = fma(float(b1.x), float(as_type<half>(ushort(0x6400u | (cw.y & 0xFFu)))), d);
  d = fma(float(b1.y), float(as_type<half>(ushort(0x6400u | ((cw.y >> 8u) & 0xFFu)))), d);
  d = fma(float(b1.z), float(as_type<half>(ushort(0x6400u | ((cw.y >> 16u) & 0xFFu)))), d);
  d = fma(float(b1.w), float(as_type<half>(ushort(0x6400u | (cw.y >> 24u)))), d);
  d = fma(float(b2.x), float(as_type<half>(ushort(0x6400u | (cw.z & 0xFFu)))), d);
  d = fma(float(b2.y), float(as_type<half>(ushort(0x6400u | ((cw.z >> 8u) & 0xFFu)))), d);
  d = fma(float(b2.z), float(as_type<half>(ushort(0x6400u | ((cw.z >> 16u) & 0xFFu)))), d);
  d = fma(float(b2.w), float(as_type<half>(ushort(0x6400u | (cw.z >> 24u)))), d);
  d = fma(float(b3.x), float(as_type<half>(ushort(0x6400u | (cw.w & 0xFFu)))), d);
  d = fma(float(b3.y), float(as_type<half>(ushort(0x6400u | ((cw.w >> 8u) & 0xFFu)))), d);
  d = fma(float(b3.z), float(as_type<half>(ushort(0x6400u | ((cw.w >> 16u) & 0xFFu)))), d);
  d = fma(float(b3.w), float(as_type<half>(ushort(0x6400u | (cw.w >> 24u)))), d);
  return fma(sc, d, fma(bi, lsum16, acc));
}

template <uint Codebook, bool Colocated>
__attribute__((always_inline)) inline void moe9_mivfp4_swiglu_dedup_bt_impl(
    device const bfloat *norm,
    device const uint4 *dedup_table,
    device const uchar *routed_gc,
    device const uint *routed_gms,
    device const uchar *routed_uc,
    device const uint *routed_ums,
    device const uchar *shared_gc,
    device const uint *shared_gms,
    device const uchar *shared_uc,
    device const uint *shared_ums,
    device bfloat *mid_out,
    threadgroup half2 (&lut2)[256],
    constant Moe9GemmBtParams &p,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  // 64 thr = 2 SGs x 4 rows/SG = 8 rows/TG (80 TGs/unique expert = 2,560 active
  // TGs = 5,120 SGs = 64 SGs/core on 80c M5 Ultra, <= 64 GPRs, 0 B spill!):
  // Each SG touches only 10 KiB of MIVFP4 weights (20 KiB Q8) across all groups
  // — 100% L1-resident across subsequent tokens in tok_mask (1.0x DRAM reads),
  // while keeping 4x norm reuse, 128-bit uint4 ms4 loads, and <= 64 GPRs!
  constexpr uint TPTG = 64u;
  constexpr uint ROWS_SG = 4u;
  constexpr uint ROWS_TG = 8u;
  const uint u_idx = tg.y;
  const uint unique_count = dedup_table[0u].x;
  const uint tg_row0 = tg.x * ROWS_TG;
  if (u_idx >= unique_count || tg_row0 >= p.f) {
    return;
  }
  const uint4 entry = dedup_table[1u + u_idx];
  const uint exp_id = entry.x;
  const uint tok_mask = entry.y;
  const uint slots_packed = entry.z;
  if (tok_mask == 0u) {
    return;
  }
  const bool is_shared = (exp_id == 0xFFFFFFFFu);
  const bool is_shared_q8 = is_shared && (p.shared_tiled == 3u);
  if (!is_shared_q8) {
    if (is_shared && p.shared_tiled == 2u) {
      constexpr uint kOtherCb = (Codebook == 0u) ? 1u : 0u;
      moe9_init_miv_lut2<kOtherCb>(lut2, tid, TPTG);
    } else {
      moe9_init_miv_lut2<Codebook>(lut2, tid, TPTG);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint row_sg = tg_row0 + sg * ROWS_SG;
  if (row_sg >= p.f) {
    return;
  }
  const uint groups = p.h >> 6u;
  const uint g_sub = lane >> 2u; // 0..7
  const uint k_l = lane & 3u;    // 0..3
  const uint slots = p.top_k + 1u;
  const uint padded_f = (p.f + 15u) & ~15u;
  const uint tile_n = row_sg >> 4u;
  const uint rn0 = row_sg & 15u;

  if constexpr (Colocated) {
    (void)routed_uc;
    (void)routed_ums;
  }

  if (!is_shared) {
    const uint r_groups = p.routed_padded_k >> 6u;
    const ulong tile_base =
        (ulong(exp_id) * ulong(padded_f >> 4u) + ulong(tile_n)) * ulong(r_groups);
    const ulong exp_ms_base = ulong(exp_id) * ulong(r_groups);
    uint rem_mask = tok_mask;
    while (rem_mask != 0u) {
      const uint b0 = ctz(rem_mask);
      rem_mask &= rem_mask - 1u;
      device const bfloat *x_row = norm + ulong(b0) * p.h;
      float4 ag = float4(0.0f);
      float4 au = float4(0.0f);
      for (uint g = 0u; g < groups; g += 8u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups) {
          device const bfloat4 *xb4 =
              reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
          const bfloat4 b0v = xb4[0u + k_l];
          const bfloat4 b1v = xb4[4u + k_l];
          const bfloat4 b2v = xb4[8u + k_l];
          const bfloat4 b3v = xb4[12u + k_l];
          const ulong idx = tile_base + ulong(cur_g);
          device const uchar *gc_t =
              Colocated ? (routed_gc + idx * 1024ul) : (routed_gc + idx * 512ul);
          device const uchar *uc_t =
              Colocated ? (gc_t + 512ul) : (routed_uc + idx * 512ul);
          device const uint *gms_p;
          device const uint *ums_p;
          if constexpr (Colocated) {
            const ulong ms_base =
                ((exp_ms_base + ulong(cur_g)) * ulong(padded_f >> 2u) +
                 ulong(row_sg >> 2u)) * 8ul;
            gms_p = routed_gms + ms_base;
            ums_p = gms_p + 4ul;
          } else {
            const ulong ms_off =
                (exp_ms_base + ulong(cur_g)) * ulong(padded_f) + ulong(row_sg);
            gms_p = routed_gms + ms_off;
            ums_p = routed_ums + ms_off;
          }
          #pragma clang loop unroll(disable)
          for (uint r = 0u; r < 4u; ++r) {
            const uint gp = gms_p[r];
            const uint up = ums_p[r];
            ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                        moe9_mivfp4_dot16_bf4_lut_pi64(
                            gc_t + ulong(rn0 + r) * 32ul, k_l, gp, b0v, b1v, b2v, b3v, lut2),
                        ag[r]);
            au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                        moe9_mivfp4_dot16_bf4_lut_pi64(
                            uc_t + ulong(rn0 + r) * 32ul, k_l, up, b0v, b1v, b2v, b3v, lut2),
                        au[r]);
          }
        }
      }
      moe9_dedup_commit_swiglu4(ag, au, b0, slots_packed, slots, p.f, row_sg, lane, mid_out);
    }
    return;
  }

  if (is_shared_q8) {
    const uint s_groups = p.shared_padded_k >> 6u;
    uint rem_mask = tok_mask;
    while (rem_mask != 0u) {
      const uint b0 = ctz(rem_mask);
      rem_mask &= rem_mask - 1u;
      device const bfloat *x_row = norm + ulong(b0) * p.h;
      float4 ag = float4(0.0f);
      float4 au = float4(0.0f);
      for (uint g = 0u; g < groups; g += 8u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups) {
          device const bfloat4 *xb4 =
              reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
          const bfloat4 b0v = xb4[0u + k_l];
          const bfloat4 b1v = xb4[4u + k_l];
          const bfloat4 b2v = xb4[8u + k_l];
          const bfloat4 b3v = xb4[12u + k_l];
          const float4 xs = (float4(b0v) + float4(b1v)) + (float4(b2v) + float4(b3v));
          const float lsum16 = (xs.x + xs.y) + (xs.z + xs.w);
          const ulong idx = ulong(tile_n) * ulong(s_groups) + ulong(cur_g);
          const ulong sb_off = ulong(cur_g) * ulong(padded_f) + ulong(row_sg);
          device const uchar *gc_t = shared_gc + idx * 1024ul;
          device const uchar *uc_t = shared_uc + idx * 1024ul;
          device const uint *gsb_p = shared_gms + sb_off;
          device const uint *usb_p = shared_ums + sb_off;
          #pragma clang loop unroll(disable)
          for (uint r = 0u; r < 4u; ++r) {
            ag[r] = moe9_q8_dot16_bf4_pi64(gc_t + ulong(rn0 + r) * 64ul, k_l, gsb_p[r], b0v, b1v, b2v, b3v, lsum16, ag[r]);
            au[r] = moe9_q8_dot16_bf4_pi64(uc_t + ulong(rn0 + r) * 64ul, k_l, usb_p[r], b0v, b1v, b2v, b3v, lsum16, au[r]);
          }
        }
      }
      moe9_dedup_commit_swiglu4(ag, au, b0, slots_packed, slots, p.f, row_sg, lane, mid_out);
    }
    return;
  }

  if (p.shared_tiled == 1u || p.shared_tiled == 2u) {
    const uint s_groups = p.shared_padded_k >> 6u;
    uint rem_mask = tok_mask;
    while (rem_mask != 0u) {
      const uint b0 = ctz(rem_mask);
      rem_mask &= rem_mask - 1u;
      device const bfloat *x_row = norm + ulong(b0) * p.h;
      float4 ag = float4(0.0f);
      float4 au = float4(0.0f);
      for (uint g = 0u; g < groups; g += 8u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups) {
          device const bfloat4 *xb4 =
              reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
          const bfloat4 b0v = xb4[0u + k_l];
          const bfloat4 b1v = xb4[4u + k_l];
          const bfloat4 b2v = xb4[8u + k_l];
          const bfloat4 b3v = xb4[12u + k_l];
          const ulong idx = ulong(tile_n) * ulong(s_groups) + ulong(cur_g);
          const ulong ms_off = ulong(cur_g) * ulong(padded_f) + ulong(row_sg);
          device const uchar *gc_t = shared_gc + idx * 512ul;
          device const uchar *uc_t = shared_uc + idx * 512ul;
          device const uint *gms_p = shared_gms + ms_off;
          device const uint *ums_p = shared_ums + ms_off;
          #pragma clang loop unroll(disable)
          for (uint r = 0u; r < 4u; ++r) {
            const uint gp = gms_p[r];
            const uint up = ums_p[r];
            ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                        moe9_mivfp4_dot16_bf4_lut_pi64(
                            gc_t + ulong(rn0 + r) * 32ul, k_l, gp, b0v, b1v, b2v, b3v, lut2),
                        ag[r]);
            au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                        moe9_mivfp4_dot16_bf4_lut_pi64(
                            uc_t + ulong(rn0 + r) * 32ul, k_l, up, b0v, b1v, b2v, b3v, lut2),
                        au[r]);
          }
        }
      }
      moe9_dedup_commit_swiglu4(ag, au, b0, slots_packed, slots, p.f, row_sg, lane, mid_out);
    }
    return;
  }

  {
    const uint s_groups = p.shared_padded_k >> 6u;
    const ulong s_stride = ulong(p.shared_padded_k >> 1u);
    uint rem_mask = tok_mask;
    while (rem_mask != 0u) {
      const uint b0 = ctz(rem_mask);
      rem_mask &= rem_mask - 1u;
      device const bfloat *x_row = norm + ulong(b0) * p.h;
      float4 ag = float4(0.0f);
      float4 au = float4(0.0f);
      for (uint g = 0u; g < groups; g += 8u) {
        const uint cur_g = g + g_sub;
        if (cur_g < groups) {
          device const bfloat4 *xb4 =
              reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
          const bfloat4 b0v = xb4[k_l * 4u + 0u];
          const bfloat4 b1v = xb4[k_l * 4u + 1u];
          const bfloat4 b2v = xb4[k_l * 4u + 2u];
          const bfloat4 b3v = xb4[k_l * 4u + 3u];
          #pragma clang loop unroll(disable)
          for (uint r = 0u; r < 4u; ++r) {
            const ulong sr = ulong(row_sg + r);
            const uint gp = shared_gms[sr * s_groups + cur_g];
            const uint up = shared_ums[sr * s_groups + cur_g];
            ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                        moe9_mivfp4_dot16_bf4_lut_linear(
                            shared_gc + sr * s_stride + cur_g * 32ul, k_l, gp, b0v, b1v, b2v, b3v, lut2),
                        ag[r]);
            au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                        moe9_mivfp4_dot16_bf4_lut_linear(
                            shared_uc + sr * s_stride + cur_g * 32ul, k_l, up, b0v, b1v, b2v, b3v, lut2),
                        au[r]);
          }
        }
      }
      moe9_dedup_commit_swiglu4(ag, au, b0, slots_packed, slots, p.f, row_sg, lane, mid_out);
    }
  }
}

template <uint Codebook, bool ADD_SQ>
__attribute__((always_inline)) inline void moe9_mivfp4_down_v3_bn16_dedup_bt_impl(
    device const bfloat *mid_bf16,
    device const uint *route_ids,
    device const bfloat *route_scores,
    device const bfloat *shared_gate_buf,
    device const bfloat *norm_or_residual,
    device const uchar *routed_dc,
    device const uint *routed_dms,
    device const uchar *shared_dc,
    device const uint *shared_dms,
    device const uint4 *dedup_table,
    device bfloat *out_buf,
    device atomic_uint *rms_sq_buf,
    threadgroup half2 (&lut2)[256],
    threadgroup float (&tg_slot_out)[8][12][16],
    threadgroup float (&tg_gate)[8],
    constant Moe9GemmBtParams &p,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  // 160 TGs x 256 thr (8 SGs = 4 row-quads x 2 parallel unique-expert streams):
  // - Flattens (u_local, cur_g) across 8 quartets (step_q = min(groups, 8)) on
  //   popcount-sorted dedup_table -> ~95-100% active lanes (0% g_base=8 waste!)
  //   with vectorized uint4 ms4 loads + unrolled 4-row LUT dots!
  // - Only 7,200 B SRAM, <= 64 GPRs, 0 B spill, 0 AIR allocas, 0 non-XOR shuf.
  constexpr uint TPTG = 256u;
  const uint tile_n = tg.x;
  const uint row_base = tile_n * 16u;
  if (row_base >= p.h || p.rows == 0u) {
    return;
  }

  moe9_init_miv_lut2<Codebook>(lut2, tid, TPTG);
  threadgroup float *flat_slot = &tg_slot_out[0][0][0];
  #pragma clang loop unroll(full)
  for (uint i = tid; i < 8u * 12u * 16u; i += TPTG) {
    flat_slot[i] = 0.0f;
  }
  if ((p.flags & 1u) != 0u) {
    if (sg < p.rows) {
      const uint h4 = p.h >> 2u;
      device const bfloat4 *gw4 = reinterpret_cast<device const bfloat4 *>(shared_gate_buf);
      device const bfloat4 *xn4 = reinterpret_cast<device const bfloat4 *>(norm_or_residual + ulong(sg) * p.h);
      float g_dot = 0.0f;
      for (uint i = lane; i < h4; i += 32u) {
        g_dot += dot(float4(gw4[i]), float4(xn4[i]));
      }
      g_dot = simd_sum(g_dot);
      if (lane == 0u) {
        tg_gate[sg] = float(bfloat(g_dot));
      }
    }
  } else if (tid < p.rows) {
    tg_gate[tid] = float(shared_gate_buf[tid]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint unique_count = dedup_table[0u].x;
  const uint num_u0 = (unique_count == 0u) ? 0u : ((unique_count <= 3u) ? 1u : (unique_count >> 1u));
  const uint num_u = ((sg >> 2u) == 0u) ? num_u0 : (unique_count - num_u0);
  const uint total_tasks = num_u * (p.f >> 6u);

  uint task_base = 0u;
  uint u_loc = 0u;
  uint cur_g = lane >> 2u;
  uint u_end_task = p.f >> 6u;
  uint m_rem = 0u;
  if (total_tasks > 0u) {
    const uint q0 = lane >> 2u;
    if (q0 < min(p.f >> 6u, 8u) && q0 < total_tasks) {
      m_rem = dedup_table[1u + (sg >> 2u)].y;
    }
  }

  // Single flat loop over (task_base, m_rem) reading L1-hot dedup_table on demand:
  // <= 64 GPRs (full occupancy!), 0 B spill, 95-100% active lanes, 50/50 balance!
  while (task_base < total_tasks) {
    const uint k_l = lane & 3u;
    const uint u_cur = ((sg >> 2u) == 0u)
        ? ((u_loc == 0u) ? 0u : (2u * u_loc + 1u))
        : ((u_loc == 0u) ? 1u : (2u * u_loc));
    const uint exp_cur = (m_rem != 0u) ? dedup_table[1u + u_cur].x : 0u;

    float4 x0 = float4(0.0f), x1 = float4(0.0f), x2 = float4(0.0f), x3 = float4(0.0f);
    if (m_rem != 0u) {
      const uint b = ctz(m_rem);
      const uint sl = (dedup_table[1u + u_cur].z >> (b * 4u)) & 0xFu;
      device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(
          mid_bf16 + ulong(b * (p.top_k + 1u) + sl) * p.f + ulong(cur_g) * 64ul);
      x0 = float4(xb4[0u + k_l]);
      x1 = float4(xb4[4u + k_l]);
      x2 = float4(xb4[8u + k_l]);
      x3 = float4(xb4[12u + k_l]);
    }
    const bool routed_fwht = (p.flags & 4u) != 0u;
    const bool shared_fwht = (p.flags & 8u) != 0u;
    if (routed_fwht || shared_fwht) {
      omlx_m5_fwht64_sub4_pi64_noscale(x0, x1, x2, x3, lane);
      x0 *= 0.125f;
      x1 *= 0.125f;
      x2 *= 0.125f;
      x3 *= 0.125f;
      if (!(routed_fwht && shared_fwht)) {
        const bool do_fwht = (exp_cur != 0xFFFFFFFFu) ? routed_fwht : shared_fwht;
        if (m_rem != 0u && !do_fwht) {
          const uint b = ctz(m_rem);
          const uint sl = (dedup_table[1u + u_cur].z >> (b * 4u)) & 0xFu;
          device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(
              mid_bf16 + ulong(b * (p.top_k + 1u) + sl) * p.f + ulong(cur_g) * 64ul);
          x0 = float4(xb4[0u + k_l]);
          x1 = float4(xb4[4u + k_l]);
          x2 = float4(xb4[8u + k_l]);
          x3 = float4(xb4[12u + k_l]);
        }
      }
    }

    float4 a = float4(0.0f);
    const uint rn_sg = (sg & 3u) * 4u;
    if (m_rem != 0u) {
      const uint row_sg = tg.x * 16u + rn_sg;
      const bool is_routed = (exp_cur != 0xFFFFFFFFu);
      a = moe9_v3_down4_eval_slot<Codebook>(
          is_routed, exp_cur, cur_g, tg.x, rn_sg, row_sg, k_l, p,
          x0, x1, x2, x3, routed_dc, routed_dms, shared_dc, shared_dms, lut2);
    }

    a += simd_shuffle_xor(a, 1u);
    a += simd_shuffle_xor(a, 2u);
    const uint groups = p.f >> 6u;
    const uint step_q = min(groups, 8u);
    const uint q_id = lane >> 2u;
    if (task_base + step_q <= u_end_task) {
      a += simd_shuffle_xor(a, 4u);
      a += simd_shuffle_xor(a, 8u);
      a += simd_shuffle_xor(a, 16u);
      if (lane == 0u && m_rem != 0u) {
        const uint b = ctz(m_rem);
        const uint sl = (dedup_table[1u + u_cur].z >> (b * 4u)) & 0xFu;
        tg_slot_out[b][sl][rn_sg + 0u] += a.x;
        tg_slot_out[b][sl][rn_sg + 1u] += a.y;
        tg_slot_out[b][sl][rn_sg + 2u] += a.z;
        tg_slot_out[b][sl][rn_sg + 3u] += a.w;
      }
    } else {
      const uint task = task_base + q_id;
      const bool active = (q_id < step_q) && (task < total_tasks);
      const bool in_lo = active && (task < u_end_task);
      float4 vlo = in_lo ? a : float4(0.0f);
      vlo += simd_shuffle_xor(vlo, 4u);
      vlo += simd_shuffle_xor(vlo, 8u);
      vlo += simd_shuffle_xor(vlo, 16u);
      if (lane == 0u && m_rem != 0u) {
        const uint b = ctz(m_rem);
        const uint sl = (dedup_table[1u + u_cur].z >> (b * 4u)) & 0xFu;
        tg_slot_out[b][sl][rn_sg + 0u] += vlo.x;
        tg_slot_out[b][sl][rn_sg + 1u] += vlo.y;
        tg_slot_out[b][sl][rn_sg + 2u] += vlo.z;
        tg_slot_out[b][sl][rn_sg + 3u] += vlo.w;
      }
      float4 vhi = (!in_lo && active) ? a : float4(0.0f);
      vhi += simd_shuffle_xor(vhi, 4u);
      vhi += simd_shuffle_xor(vhi, 8u);
      vhi += simd_shuffle_xor(vhi, 16u);
      if (lane == 28u && m_rem != 0u) {
        const uint b = ctz(m_rem);
        const uint sl = (dedup_table[1u + u_cur].z >> (b * 4u)) & 0xFu;
        tg_slot_out[b][sl][rn_sg + 0u] += vhi.x;
        tg_slot_out[b][sl][rn_sg + 1u] += vhi.y;
        tg_slot_out[b][sl][rn_sg + 2u] += vhi.z;
        tg_slot_out[b][sl][rn_sg + 3u] += vhi.w;
      }
    }

    m_rem &= (m_rem - 1u);
    if (!simd_any(m_rem != 0u)) {
      task_base += step_q;
      if (task_base >= u_end_task) {
        u_end_task += groups;
      }
      if (q_id < step_q) {
        cur_g += step_q;
        if (cur_g >= groups) {
          cur_g -= groups;
          ++u_loc;
        }
      }
      if (task_base < total_tasks) {
        if (q_id < step_q && (task_base + q_id) < total_tasks) {
          const uint u_nxt = ((sg >> 2u) == 0u)
              ? ((u_loc == 0u) ? 0u : (2u * u_loc + 1u))
              : ((u_loc == 0u) ? 1u : (2u * u_loc));
          m_rem = dedup_table[1u + u_nxt].y;
        } else {
          m_rem = 0u;
        }
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Canonical slot-order reduction (sl = 0..top_k-1, then shared sl = top_k):
  if (sg < 4u) {
    const uint b_out = tid >> 4u;
    const uint rn_out = tid & 15u;
    float sq_v = 0.0f;
    if (b_out < p.rows && row_base + rn_out < p.h) {
      const bool qwen4_round = (p.flags & 16u) != 0u;
      const ulong rbase = ulong(b_out) * p.top_k;
      float routed_sum = 0.0f;
      for (uint sl = 0u; sl < p.top_k; ++sl) {
        const uint eid = route_ids[rbase + sl];
        const float sc = float(route_scores[rbase + sl]);
        if (eid < p.num_experts && sc != 0.0f) {
          const float vr = tg_slot_out[b_out][sl][rn_out];
          const float ev = qwen4_round ? float(bfloat(vr)) : vr;
          routed_sum += float(bfloat(ev * sc));
        }
      }
      const float sh_val = float(bfloat(tg_slot_out[b_out][p.top_k][rn_out]));
      const float raw_scale = 1.0f / (1.0f + exp(-tg_gate[b_out]));
      const float sh_sc = qwen4_round ? float(bfloat(raw_scale)) : raw_scale;
      const float d_r = float(bfloat(routed_sum)) +
          (qwen4_round ? float(bfloat(sh_sc * sh_val)) : (sh_sc * sh_val));
      const ulong row_off = ulong(b_out) * p.h + row_base + rn_out;
      if constexpr (ADD_SQ) {
        const bfloat h_new = bfloat(float(out_buf[row_off]) + float(bfloat(d_r)));
        out_buf[row_off] = h_new;
        const float hf = float(h_new);
        sq_v = hf * hf;
      } else {
        (void)rms_sq_buf;
        if ((p.flags & 2u) != 0u) {
          out_buf[row_off] = bfloat(float(norm_or_residual[row_off]) + d_r);
        } else {
          out_buf[row_off] = bfloat(d_r);
        }
      }
    }
    if constexpr (ADD_SQ) {
      sq_v += simd_shuffle_xor(sq_v, 1u);
      sq_v += simd_shuffle_xor(sq_v, 2u);
      sq_v += simd_shuffle_xor(sq_v, 4u);
      sq_v += simd_shuffle_xor(sq_v, 8u);
      if ((lane & 15u) == 0u && b_out < p.rows) {
        omlx_m5_rms_sq_atomic_add(rms_sq_buf, (p.flags >> 8u) * 8u + b_out, sq_v);
      }
    }
  }
}

#define OMLX_M5_MOE9_MIVFP4_DEDUP_SWIGLU_INSTANTIATE(PREFIX, CB, COLOC)          \
  [[max_total_threads_per_threadgroup(64)]]                                      \
  kernel void omlx_m5_moe9_##PREFIX##_swiglu_dedup_bt(                           \
      device const bfloat *norm [[buffer(0)]],                                   \
      device const uint4 *dedup_table [[buffer(1)]],                             \
      device const uchar *routed_gc [[buffer(2)]],                               \
      device const uint *routed_gms [[buffer(3)]],                               \
      device const uchar *routed_uc [[buffer(4)]],                               \
      device const uint *routed_ums [[buffer(5)]],                               \
      device const uchar *shared_gc [[buffer(6)]],                               \
      device const uint *shared_gms [[buffer(7)]],                               \
      device const uchar *shared_uc [[buffer(8)]],                               \
      device const uint *shared_ums [[buffer(9)]],                               \
      device bfloat *mid_out [[buffer(10)]],                                     \
      constant Moe9GemmBtParams &p [[buffer(11)]],                               \
      uint tid [[thread_index_in_threadgroup]],                                  \
      uint lane [[thread_index_in_simdgroup]],                                   \
      uint sg [[simdgroup_index_in_threadgroup]],                                \
      uint3 tg [[threadgroup_position_in_grid]]) {                               \
    threadgroup half2 lut2[256];                                                 \
    moe9_mivfp4_swiglu_dedup_bt_impl<CB, COLOC>(                                 \
        norm, dedup_table, routed_gc, routed_gms, routed_uc, routed_ums,         \
        shared_gc, shared_gms, shared_uc, shared_ums, mid_out, lut2, p,          \
        tid, lane, sg, tg);                                                      \
  }

#define OMLX_M5_MOE9_MIVFP4_DEDUP_DOWN_INSTANTIATE(PREFIX, CB)                   \
  [[max_total_threads_per_threadgroup(256)]]                                     \
  kernel void omlx_m5_moe9_##PREFIX##_pretiled_down_v3_bn16_dedup_bt(            \
      device const bfloat *mid_bf16 [[buffer(0)]],                               \
      device const uint *route_ids [[buffer(1)]],                                \
      device const bfloat *route_scores [[buffer(2)]],                           \
      device const bfloat *shared_gate_buf [[buffer(3)]],                        \
      device const bfloat *norm_or_residual [[buffer(4)]],                       \
      device const uchar *routed_dc [[buffer(5)]],                               \
      device const uint *routed_dms [[buffer(6)]],                               \
      device const uchar *shared_dc [[buffer(7)]],                               \
      device const uint *shared_dms [[buffer(8)]],                               \
      device const uint4 *dedup_table [[buffer(9)]],                             \
      device bfloat *delta_out [[buffer(10)]],                                   \
      constant Moe9GemmBtParams &p [[buffer(11)]],                               \
      uint tid [[thread_index_in_threadgroup]],                                  \
      uint lane [[thread_index_in_simdgroup]],                                   \
      uint sg [[simdgroup_index_in_threadgroup]],                                \
      uint3 tg [[threadgroup_position_in_grid]]) {                               \
    threadgroup half2 lut2[256];                                                 \
    threadgroup float tg_slot_out[8][12][16];                                    \
    threadgroup float tg_gate[8];                                                \
    moe9_mivfp4_down_v3_bn16_dedup_bt_impl<CB, false>(                           \
        mid_bf16, route_ids, route_scores, shared_gate_buf, norm_or_residual,    \
        routed_dc, routed_dms, shared_dc, shared_dms, dedup_table, delta_out,    \
        nullptr, lut2, tg_slot_out, tg_gate, p, tid, lane, sg, tg);              \
  }                                                                              \
  [[max_total_threads_per_threadgroup(256)]]                                     \
  kernel void omlx_m5_moe9_##PREFIX##_pretiled_down_v3_bn16_dedup_add_sq_bt(     \
      device const bfloat *mid_bf16 [[buffer(0)]],                               \
      device const uint *route_ids [[buffer(1)]],                                \
      device const bfloat *route_scores [[buffer(2)]],                           \
      device const bfloat *shared_gate_buf [[buffer(3)]],                        \
      device const bfloat *norm_in [[buffer(4)]],                                \
      device const uchar *routed_dc [[buffer(5)]],                               \
      device const uint *routed_dms [[buffer(6)]],                               \
      device const uchar *shared_dc [[buffer(7)]],                               \
      device const uint *shared_dms [[buffer(8)]],                               \
      device const uint4 *dedup_table [[buffer(9)]],                             \
      device bfloat *hidden_inout [[buffer(10)]],                                \
      device atomic_uint *rms_sq_buf [[buffer(11)]],                             \
      constant Moe9GemmBtParams &p [[buffer(12)]],                               \
      uint tid [[thread_index_in_threadgroup]],                                  \
      uint lane [[thread_index_in_simdgroup]],                                   \
      uint sg [[simdgroup_index_in_threadgroup]],                                \
      uint3 tg [[threadgroup_position_in_grid]]) {                               \
    threadgroup half2 lut2[256];                                                 \
    threadgroup float tg_slot_out[8][12][16];                                    \
    threadgroup float tg_gate[8];                                                \
    moe9_mivfp4_down_v3_bn16_dedup_bt_impl<CB, true>(                            \
        mid_bf16, route_ids, route_scores, shared_gate_buf, norm_in,             \
        routed_dc, routed_dms, shared_dc, shared_dms, dedup_table, hidden_inout, \
        rms_sq_buf, lut2, tg_slot_out, tg_gate, p, tid, lane, sg, tg);           \
  }

OMLX_M5_MOE9_MIVFP4_DEDUP_SWIGLU_INSTANTIATE(mivfp4_gauss_coloc, 1u, true)
OMLX_M5_MOE9_MIVFP4_DEDUP_SWIGLU_INSTANTIATE(mivfp4_gauss_pretiled, 1u, false)
OMLX_M5_MOE9_MIVFP4_DEDUP_SWIGLU_INSTANTIATE(mivfp4_e2m1_coloc, 0u, true)
OMLX_M5_MOE9_MIVFP4_DEDUP_SWIGLU_INSTANTIATE(mivfp4_e2m1_pretiled, 0u, false)
OMLX_M5_MOE9_MIVFP4_DEDUP_DOWN_INSTANTIATE(mivfp4_gauss, 1u)
OMLX_M5_MOE9_MIVFP4_DEDUP_DOWN_INSTANTIATE(mivfp4_e2m1, 0u)
#undef OMLX_M5_MOE9_MIVFP4_DEDUP_SWIGLU_INSTANTIATE
#undef OMLX_M5_MOE9_MIVFP4_DEDUP_DOWN_INSTANTIATE

// ============================================================================
// [MODEL:Qwen4-35B-A3B] Stage 4 MoE v4 Suite (h=2048, f=512, E=256, top_k=8):
// - T=1 (3-dispatch MoE):
//     1. omlx_m5_moe9_router_qwen4_q8_pretiled_gemv_s1_bt (31 GPR, 0 SRAM, lock-free)
//     2. omlx_m5_moe9_mivfp4_gauss_q4_u9_topk_swiglu_fwht_t512_bt (60 GPR, in-kernel top-8 + SwiGLU + FWHT-64 -> mid_f32)
//     3. omlx_m5_moe9_mivfp4_gauss_q4_down_v4_par9_{miv,q8}_r8 (39 GPR, 9 parallel SGs = all 9 experts, zero FWHT)
// - M=2..8 (Apple10 NAX Wave-1 + hidden 1x-read shared_down + 4-way MLP routed_down_add):
//     1. Wave 1: NAX hybrid_concat4_bm8(shared_gate, shared_up, router, sgate) (60 GPR)
//     2. Wave 1.5 (co-dispatched, 0 barrier): route_e256_only_bt + shared_swiglu_fwht_from_gu_bt
//     3. Wave 2 (co-dispatched, 0 barrier): shared_down_bm8_f32_{miv,q8} (38/37 GPR, 1x read) +
//        routed_notopk_swiglu_fwht_t128_a4_bt (55 GPR, zero redundant top-k)
//     4. Wave 3: routed_down_v4_add_r4_mlp4_s4_bt (60 GPR, 4-way preloaded DRAM MLP)
// All kernels <= 60 GPR, 0 B spill, <= 1,344 B TG SRAM, 0-ULP row-exact across T=1..8.
// ============================================================================

template <uint Codebook>
__attribute__((always_inline)) inline half2 moe9_lut2_entry(uint idx) {
  return half2(
      half(omlx_m5_mivfp4_decode_unit_f32<Codebook>(idx & 0xFu)),
      half(omlx_m5_mivfp4_decode_unit_f32<Codebook>(idx >> 4u)));
}

__attribute__((always_inline)) inline float4 moe9_q4_load_bf4_atomic(
    device atomic_uint *mid_bf16_u32,
    ulong blk_u,
    uint q_idx) {
  const uint p0 = atomic_load_explicit(
      &mid_bf16_u32[blk_u + ulong(q_idx) * 2ul + 0ul], memory_order_relaxed);
  const uint p1 = atomic_load_explicit(
      &mid_bf16_u32[blk_u + ulong(q_idx) * 2ul + 1ul], memory_order_relaxed);
  return float4(float(as_type<bfloat>(ushort(p0 & 0xFFFFu))),
                float(as_type<bfloat>(ushort(p0 >> 16u))),
                float(as_type<bfloat>(ushort(p1 & 0xFFFFu))),
                float(as_type<bfloat>(ushort(p1 >> 16u))));
}

__attribute__((always_inline)) inline float moe9_mivfp4_dot16_f32_preloaded(
    uint2 cw,
    half4 uh,
    float4 x0, float4 x1, float4 x2, float4 x3,
    threadgroup const half2 *lut2) {
  half2 p0 = lut2[cw.x & 0xFFu];
  half2 p1 = lut2[(cw.x >> 8u) & 0xFFu];
  float d = float(uh.x) * fma(x0.w, float(p1.y), fma(x0.z, float(p1.x), fma(x0.y, float(p0.y), x0.x * float(p0.x))));
  p0 = lut2[(cw.x >> 16u) & 0xFFu];
  p1 = lut2[cw.x >> 24u];
  d = fma(float(uh.y), fma(x1.w, float(p1.y), fma(x1.z, float(p1.x), fma(x1.y, float(p0.y), x1.x * float(p0.x)))), d);
  p0 = lut2[cw.y & 0xFFu];
  p1 = lut2[(cw.y >> 8u) & 0xFFu];
  d = fma(float(uh.z), fma(x2.w, float(p1.y), fma(x2.z, float(p1.x), fma(x2.y, float(p0.y), x2.x * float(p0.x)))), d);
  p0 = lut2[(cw.y >> 16u) & 0xFFu];
  p1 = lut2[cw.y >> 24u];
  return fma(float(uh.w), fma(x3.w, float(p1.y), fma(x3.z, float(p1.x), fma(x3.y, float(p0.y), x3.x * float(p0.x)))), d);
}

__attribute__((always_inline)) inline float4 moe9_q4_swiglu_bf4(bfloat4 g, bfloat4 u) {
  return float4(
      float(bfloat(nax_silu_f32(float(g.x)) * float(u.x))),
      float(bfloat(nax_silu_f32(float(g.y)) * float(u.y))),
      float(bfloat(nax_silu_f32(float(g.z)) * float(u.z))),
      float(bfloat(nax_silu_f32(float(g.w)) * float(u.w))));
}

inline void moe9_qwen4_route_e256_to_tg(
    device const bfloat *logits_row,
    threadgroup uint *tg_exp,
    threadgroup float *tg_score,
    device uint *route_ids_row,
    device bfloat *route_scores_row,
    uint norm_topk_prob,
    bool write_global,
    uint lane) {
  float values[8];
  float hi = -INFINITY;
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 8u; ++j) {
    values[j] = float(logits_row[j * 32u + lane]);
    hi = max(hi, values[j]);
  }
  hi = simd_max(hi);
  float total = 0.0f;
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 8u; ++j) {
    values[j] = exp(values[j] - hi);
    total += values[j];
  }
  total = simd_sum(total);
  uint4 pk0 = uint4(0u), pk1 = uint4(0u);
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 8u; ++j) {
    const uint id = j * 32u + lane;
    const uint bf = uint(as_type<ushort>(bfloat(values[j] / total)));
    const uint pv = (bf << 16u) | (id + 1u);
    if (j == 0u) pk0.x = pv;
    else if (j == 1u) pk0.y = pv;
    else if (j == 2u) pk0.z = pv;
    else if (j == 3u) pk0.w = pv;
    else if (j == 4u) pk1.x = pv;
    else if (j == 5u) pk1.y = pv;
    else if (j == 6u) pk1.z = pv;
    else pk1.w = pv;
  }
  float den = 0.0f;
  #pragma clang loop unroll(disable)
  for (uint k = 0u; k < 8u; ++k) {
    const uint4 m = max(pk0, pk1);
    const uint win = simd_max(max(max(m.x, m.y), max(m.z, m.w)));
    const uint id = (win & 65535u) - 1u;
    if ((id & 31u) == lane) {
      const uint s = id >> 5u;
      if (s == 0u) pk0.x = 0u;
      else if (s == 1u) pk0.y = 0u;
      else if (s == 2u) pk0.z = 0u;
      else if (s == 3u) pk0.w = 0u;
      else if (s == 4u) pk1.x = 0u;
      else if (s == 5u) pk1.y = 0u;
      else if (s == 6u) pk1.z = 0u;
      else pk1.w = 0u;
    }
    const bfloat sel_bf = as_type<bfloat>(ushort(win >> 16u));
    den += float(sel_bf);
    if (lane == 0u) {
      const uint dest = 7u - k;
      tg_exp[dest] = id;
      tg_score[dest] = float(sel_bf);
    }
  }
  if (lane == 0u) {
    if (norm_topk_prob != 0u) {
      const float den_bf = float(bfloat(den));
      #pragma clang loop unroll(disable)
      for (uint k = 0u; k < 8u; ++k) {
        tg_score[k] = float(bfloat(tg_score[k] / den_bf));
      }
    }
    if (write_global) {
      #pragma clang loop unroll(disable)
      for (uint k = 0u; k < 8u; ++k) {
        route_ids_row[k] = tg_exp[k];
        route_scores_row[k] = bfloat(tg_score[k]);
      }
    }
  }
}

// High-occupancy lock-free T=1 router GEMV + shared gate (129 TGs x 64 thr, 31 GPR, 0 SRAM).
[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_moe9_router_qwen4_q8_pretiled_gemv_s1_bt(
    device const bfloat *x [[buffer(0)]],
    device const uchar *r_codes [[buffer(1)]],
    device const uint *r_sb [[buffer(2)]],
    device const uchar *sg_codes [[buffer(3)]],
    device const uint *sg_sb [[buffer(4)]],
    device bfloat *router_logits_out [[buffer(5)]],
    device bfloat *shared_gate_out [[buffer(6)]],
    constant Moe9RouterQwen4BtParams &p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint b = tg.y;
  if (b >= p.rows) {
    return;
  }
  const uint num_r_tgs = (p.num_experts + 1u) >> 1u;
  const uint groups64 = p.h >> 6u;
  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  device const bfloat *x_row = x + ulong(b) * p.h;

  if (tg.x < num_r_tgs) {
    const uint row_sg = tg.x * 2u + sg;
    if (row_sg >= p.num_experts) {
      return;
    }
    const uint tile_n = row_sg >> 4u;
    const uint rn0 = row_sg & 15u;
    const ulong tile_base = ulong(tile_n) * groups64;
    const ulong sb_stride = ulong(max(p.router_padded_n, 16u));
    float acc = 0.0f;
    for (uint cur_g = g_sub; cur_g < groups64; cur_g += 8u) {
      device const bfloat4 *xb4 =
          reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
      const float4 x0 = float4(xb4[0u + k_l]);
      const float4 x1 = float4(xb4[4u + k_l]);
      const float4 x2 = float4(xb4[8u + k_l]);
      const float4 x3 = float4(xb4[12u + k_l]);
      const float4 xs = (x0 + x1) + (x2 + x3);
      const float lsum16 = (xs.x + xs.y) + (xs.z + xs.w);
      device const uchar *c_tile = r_codes + (tile_base + ulong(cur_g)) * 1024ul;
      const ulong sb_off = ulong(cur_g) * sb_stride + ulong(row_sg);
      acc = moe9_q8_dot16_f32_pi64(c_tile + ulong(rn0) * 64ul, k_l, r_sb[sb_off], x0, x1, x2, x3, lsum16, acc);
    }
    const float v = simd_sum(acc);
    if (lane == 0u) {
      router_logits_out[ulong(b) * p.num_experts + row_sg] = bfloat(v);
    }
    return;
  }

  if (sg == 0u && p.sgate_mode != 0u) {
    const ulong pad_n = ulong(max(p.sgate_padded_n, 16u));
    float sg_acc = 0.0f;
    for (uint cur_g = g_sub; cur_g < groups64; cur_g += 8u) {
      device const bfloat4 *xb4 =
          reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
      const float4 x0 = float4(xb4[0u + k_l]);
      const float4 x1 = float4(xb4[4u + k_l]);
      const float4 x2 = float4(xb4[8u + k_l]);
      const float4 x3 = float4(xb4[12u + k_l]);
      const float4 xs = (x0 + x1) + (x2 + x3);
      const float lsum16 = (xs.x + xs.y) + (xs.z + xs.w);
      sg_acc = moe9_q8_dot16_f32_pi64(sg_codes + ulong(cur_g) * 1024ul, k_l, sg_sb[ulong(cur_g) * pad_n], x0, x1, x2, x3, lsum16, sg_acc);
    }
    const float sg_v = simd_sum(sg_acc);
    if (lane == 0u) {
      shared_gate_out[b] = bfloat(sg_v);
    }
  }
}

// Lock-free fallback router GEMV + shared gate for M=2..8 when NAX concat4 is ineligible (65 TGs x 64 thr, 0 SRAM).
[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_moe9_router_qwen4_q8_pretiled_gemv_s2_bt(
    device const bfloat *x [[buffer(0)]],
    device const uchar *r_codes [[buffer(1)]],
    device const uint *r_sb [[buffer(2)]],
    device const uchar *sg_codes [[buffer(3)]],
    device const uint *sg_sb [[buffer(4)]],
    device bfloat *router_logits_out [[buffer(5)]],
    device bfloat *shared_gate_out [[buffer(6)]],
    constant Moe9RouterQwen4BtParams &p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint b = tg.y;
  if (b >= p.rows) {
    return;
  }
  const uint num_r_tgs = (p.num_experts + 3u) >> 2u;
  const uint groups64 = p.h >> 6u;
  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  device const bfloat *x_row = x + ulong(b) * p.h;

  if (tg.x < num_r_tgs) {
    const uint row_sg = (tg.x * 2u + sg) * 2u;
    if (row_sg >= p.num_experts) {
      return;
    }
    const uint tile_n = row_sg >> 4u;
    const uint rn0 = row_sg & 15u;
    const ulong tile_base = ulong(tile_n) * groups64;
    const ulong sb_stride = ulong(max(p.router_padded_n, 16u));
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint cur_g = g_sub; cur_g < groups64; cur_g += 8u) {
      device const bfloat4 *xb4 =
          reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
      const float4 x0 = float4(xb4[0u + k_l]);
      const float4 x1 = float4(xb4[4u + k_l]);
      const float4 x2 = float4(xb4[8u + k_l]);
      const float4 x3 = float4(xb4[12u + k_l]);
      const float4 xs = (x0 + x1) + (x2 + x3);
      const float lsum16 = (xs.x + xs.y) + (xs.z + xs.w);
      device const uchar *c_tile = r_codes + (tile_base + ulong(cur_g)) * 1024ul;
      const ulong sb_off = ulong(cur_g) * sb_stride + ulong(row_sg);
      acc0 = moe9_q8_dot16_f32_pi64(c_tile + ulong(rn0 + 0u) * 64ul, k_l, r_sb[sb_off + 0ul], x0, x1, x2, x3, lsum16, acc0);
      acc1 = moe9_q8_dot16_f32_pi64(c_tile + ulong(rn0 + 1u) * 64ul, k_l, r_sb[sb_off + 1ul], x0, x1, x2, x3, lsum16, acc1);
    }
    const float v0 = simd_sum(acc0);
    const float v1 = simd_sum(acc1);
    if (lane == 0u) {
      device bfloat *dst = router_logits_out + ulong(b) * p.num_experts + row_sg;
      dst[0] = bfloat(v0);
      dst[1] = bfloat(v1);
    }
    return;
  }

  if (sg == 0u && p.sgate_mode != 0u) {
    const ulong pad_n = ulong(max(p.sgate_padded_n, 16u));
    float sg_acc = 0.0f;
    for (uint cur_g = g_sub; cur_g < groups64; cur_g += 8u) {
      device const bfloat4 *xb4 =
          reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
      const float4 x0 = float4(xb4[0u + k_l]);
      const float4 x1 = float4(xb4[4u + k_l]);
      const float4 x2 = float4(xb4[8u + k_l]);
      const float4 x3 = float4(xb4[12u + k_l]);
      const float4 xs = (x0 + x1) + (x2 + x3);
      const float lsum16 = (xs.x + xs.y) + (xs.z + xs.w);
      sg_acc = moe9_q8_dot16_f32_pi64(sg_codes + ulong(cur_g) * 1024ul, k_l, sg_sb[ulong(cur_g) * pad_n], x0, x1, x2, x3, lsum16, sg_acc);
    }
    const float sg_v = simd_sum(sg_acc);
    if (lane == 0u) {
      shared_gate_out[b] = bfloat(sg_v);
    }
  }
}

// Unified 9-expert 512-thread (16 SGs x 4 rows = 64 rows = 1 full FWHT-64 block)
// in-kernel 256-expert top-8 + SwiGLU + FWHT-64 -> mid_f32 (0 device atomics, 60 GPR, 1,344 B SRAM).
[[max_total_threads_per_threadgroup(512)]]
kernel void omlx_m5_moe9_mivfp4_gauss_q4_u9_topk_swiglu_fwht_t512_bt(
    device const bfloat *norm [[buffer(0)]],
    device const bfloat *router_logits [[buffer(1)]],
    device uint *route_ids_out [[buffer(2)]],
    device bfloat *route_scores_out [[buffer(3)]],
    device const uchar *routed_gc [[buffer(4)]],
    device const uint *routed_gms [[buffer(5)]],
    device const uchar *shared_gc [[buffer(6)]],
    device const uint *shared_gms [[buffer(7)]],
    device const uchar *shared_uc [[buffer(8)]],
    device const uint *shared_ums [[buffer(9)]],
    device float *mid_f32 [[buffer(10)]],
    constant Moe9GemmBtParams &p [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup half2 lut2[256];
  threadgroup float4 tg_mid4[16];
  threadgroup uint tg_exp[8];
  threadgroup float tg_score[8];
  const uint b = tg.y / 9u;
  const uint slot = tg.y - b * 9u;
  const uint tg_row0 = tg.x * 64u;
  if (b >= p.rows || tg_row0 >= p.f) {
    return;
  }
  if (sg == 0u) {
    if (slot < 8u) {
      moe9_qwen4_route_e256_to_tg(
          router_logits + ulong(b) * 256ul, tg_exp, tg_score,
          route_ids_out + ulong(b) * 8ul, route_scores_out + ulong(b) * 8ul,
          p.flags & 1u, (tg.x == 0u && slot == 0u), lane);
    }
  } else if (tid - 32u < 256u) {
    const uint idx = tid - 32u;
    lut2[idx] = moe9_lut2_entry<1u>(idx);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint row_sg = tg_row0 + sg * 4u;
  const uint tile_n = row_sg >> 4u;
  const uint rn0 = row_sg & 15u;
  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  const uint groups = p.h >> 6u;
  const uint padded_f = (p.f + 15u) & ~15u;
  device const bfloat *x_row = norm + ulong(b) * p.h;

  float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  if (slot < 8u) {
    const uint exp_id = tg_exp[slot];
    const uint r_groups = p.routed_padded_k >> 6u;
    const uint tiles_f = padded_f >> 4u;
    const ulong tile_base =
        (ulong(exp_id) * ulong(tiles_f) + ulong(tile_n)) * ulong(r_groups);
    const ulong exp_ms_base = ulong(exp_id) * ulong(r_groups);
    const ulong n_r4 = ulong(padded_f >> 2u);
    const ulong r4_sg = ulong(row_sg >> 2u);
    device const uchar *gc_base = routed_gc + tile_base * 1024ul + ulong(rn0) * 32ul;
    device const uint *ms_base = routed_gms + (exp_ms_base * n_r4 + r4_sg) * 8ul;
    const uint ms_g_stride = padded_f << 1u;
    for (uint cur_g = g_sub; cur_g < groups; cur_g += 8u) {
      device const bfloat4 *xb4 =
          reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
      const bfloat4 b0 = xb4[0u + k_l];
      const bfloat4 b1 = xb4[4u + k_l];
      const bfloat4 b2 = xb4[8u + k_l];
      const bfloat4 b3 = xb4[12u + k_l];
      device const uchar *gc_t = gc_base + ulong(cur_g) * 1024ul;
      device const uint *ms_t = ms_base + ulong(cur_g) * ulong(ms_g_stride);
      #pragma clang loop unroll(disable)
      for (uint r = 0u; r < 4u; ++r) {
        const uint gp = ms_t[r];
        ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                    moe9_mivfp4_dot16_bf4_lut_pi64(gc_t + ulong(r) * 32ul, k_l, gp, b0, b1, b2, b3, lut2), ag[r]);
        const uint up = ms_t[4u + r];
        au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                    moe9_mivfp4_dot16_bf4_lut_pi64(gc_t + 512ul + ulong(r) * 32ul, k_l, up, b0, b1, b2, b3, lut2), au[r]);
      }
    }
  } else {
    const uint s_groups = p.shared_padded_k >> 6u;
    const ulong tile_base = ulong(tile_n) * ulong(s_groups);
    device const uchar *gc_base = shared_gc + tile_base * 512ul + ulong(rn0) * 32ul;
    device const uchar *uc_base = shared_uc + tile_base * 512ul + ulong(rn0) * 32ul;
    device const uint *gms_base = shared_gms + ulong(row_sg);
    device const uint *ums_base = shared_ums + ulong(row_sg);
    for (uint cur_g = g_sub; cur_g < groups; cur_g += 8u) {
      device const bfloat4 *xb4 =
          reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
      const bfloat4 b0 = xb4[0u + k_l];
      const bfloat4 b1 = xb4[4u + k_l];
      const bfloat4 b2 = xb4[8u + k_l];
      const bfloat4 b3 = xb4[12u + k_l];
      const ulong c_off = ulong(cur_g) * 512ul;
      const ulong ms_off = ulong(cur_g) * ulong(padded_f);
      #pragma clang loop unroll(disable)
      for (uint r = 0u; r < 4u; ++r) {
        const uint gp = gms_base[ms_off + r];
        ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                    moe9_mivfp4_dot16_bf4_lut_pi64(gc_base + c_off + ulong(r) * 32ul, k_l, gp, b0, b1, b2, b3, lut2), ag[r]);
        const uint up = ums_base[ms_off + r];
        au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                    moe9_mivfp4_dot16_bf4_lut_pi64(uc_base + c_off + ulong(r) * 32ul, k_l, up, b0, b1, b2, b3, lut2), au[r]);
      }
    }
  }

  float4 out4;
  out4.x = float(bfloat(nax_silu_f32(float(bfloat(simd_sum(ag[0])))) * float(bfloat(simd_sum(au[0])))));
  out4.y = float(bfloat(nax_silu_f32(float(bfloat(simd_sum(ag[1])))) * float(bfloat(simd_sum(au[1])))));
  out4.z = float(bfloat(nax_silu_f32(float(bfloat(simd_sum(ag[2])))) * float(bfloat(simd_sum(au[2])))));
  out4.w = float(bfloat(nax_silu_f32(float(bfloat(simd_sum(ag[3])))) * float(bfloat(simd_sum(au[3])))));
  if (lane == 0u) {
    tg_mid4[sg] = out4;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const bool do_fwht =
        (slot < 8u) ? ((p.flags & 4u) != 0u) : ((p.flags & 8u) != 0u);
    const uint k4 = lane & 3u;
    float4 x0 = tg_mid4[0u + k4];
    float4 x1 = tg_mid4[4u + k4];
    float4 x2 = tg_mid4[8u + k4];
    float4 x3 = tg_mid4[12u + k4];
    if (do_fwht) {
      omlx_m5_fwht64_sub4_pi64_noscale(x0, x1, x2, x3, lane);
      x0 *= 0.125f;
      x1 *= 0.125f;
      x2 *= 0.125f;
      x3 *= 0.125f;
    }
    if (lane < 4u) {
      device float4 *dst4 = reinterpret_cast<device float4 *>(
          mid_f32 + ulong(b * 9u + slot) * p.f + ulong(tg_row0));
      dst4[0u + lane] = x0;
      dst4[4u + lane] = x1;
      dst4[8u + lane] = x2;
      dst4[12u + lane] = x3;
    }
  }
}

// 9-SG parallel-expert zero-FWHT down_v4 (288 thr/TG: SG 0..7 = routed 0..7, SG 8 = shared 8).
// 39 GPR (<=48 MAX AGX occupancy tier), 0 B spill, 1,312 B TG SRAM, 0-ULP bit-exact.
template <uint SharedMode>
__attribute__((always_inline)) inline void moe9_q4_down_v4_par9_r8_impl(
    device const float *mid_f32,
    device const uint *route_ids,
    device const bfloat *route_scores,
    device const bfloat *shared_gate_buf,
    device const bfloat *norm_or_residual,
    device const uchar *routed_dc,
    device const uint *routed_dms,
    device const uchar *shared_dc,
    device const uint *shared_dms,
    device bfloat *out_buf,
    threadgroup half2 (&lut2)[256],
    threadgroup float (&tg_out)[9][8],
    constant Moe9GemmBtParams &p,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  const uint b = tg.y;
  const uint row_base = tg.x * 8u;
  if (b >= p.rows || row_base >= p.h) {
    return;
  }
  if (tid < 256u) {
    lut2[tid] = moe9_lut2_entry<1u>(tid);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint tile_n = row_base >> 4u;
  const uint rn0 = row_base & 15u;
  const uint cur_g = lane >> 2u;
  const uint k_l = lane & 3u;
  const ulong padded_h = ulong((p.h + 15u) & ~15u);

  device const float4 *xf4 = reinterpret_cast<device const float4 *>(
      mid_f32 + ulong(b * 9u + sg) * 512ul + ulong(cur_g) * 64ul);
  const float4 x0 = xf4[0u + k_l];
  const float4 x1 = xf4[4u + k_l];
  const float4 x2 = xf4[8u + k_l];
  const float4 x3 = xf4[12u + k_l];

  if (sg < 8u) {
    const ulong r_idx = ulong(b) * 8ul + sg;
    const uint exp_id = route_ids[r_idx];
    const float sc = float(route_scores[r_idx]);
    if (exp_id < p.num_experts && sc != 0.0f) {
      const ulong r_groups = ulong(p.routed_padded_k >> 6u);
      const ulong tiles_h = padded_h >> 4u;
      const ulong idx = (ulong(exp_id) * tiles_h + ulong(tile_n)) * r_groups + ulong(cur_g);
      const ulong ms_off = (ulong(exp_id) * r_groups + ulong(cur_g)) * padded_h + ulong(row_base);
      device const uchar *dc_t = routed_dc + idx * 512ul + ulong(rn0) * 32ul;
      device const uint *dms_p = routed_dms + ms_off;
      #pragma clang loop unroll(disable)
      for (uint r = 0u; r < 8u; ++r) {
        const uint ms = dms_p[r];
        const float a = as_type<float>((ms & 0xFFFFu) << 16u) *
            moe9_mivfp4_dot16_f32_lut_pi64(dc_t + ulong(r) * 32ul, k_l, ms, x0, x1, x2, x3, lut2);
        const float v = simd_sum(a);
        if (lane == 0u) {
          tg_out[sg][r] = float(bfloat(float(bfloat(v)) * sc));
        }
      }
    } else if (lane == 0u) {
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < 8u; ++r) {
        tg_out[sg][r] = 0.0f;
      }
    }
  } else {
    const ulong s_groups = ulong(p.shared_padded_k >> 6u);
    const ulong s_idx = ulong(tile_n) * s_groups + ulong(cur_g);
    const ulong s_ms_off = ulong(cur_g) * padded_h + ulong(row_base);
    if constexpr (SharedMode == 1u) {
      device const uchar *sdc_t = shared_dc + s_idx * 512ul + ulong(rn0) * 32ul;
      device const uint *sdms_p = shared_dms + s_ms_off;
      #pragma clang loop unroll(disable)
      for (uint r = 0u; r < 8u; ++r) {
        const uint ms = sdms_p[r];
        const float a = as_type<float>((ms & 0xFFFFu) << 16u) *
            moe9_mivfp4_dot16_f32_lut_pi64(sdc_t + ulong(r) * 32ul, k_l, ms, x0, x1, x2, x3, lut2);
        const float sh_v = float(bfloat(simd_sum(a)));
        if (lane == 0u) {
          tg_out[8][r] = sh_v;
        }
      }
    } else {
      const float4 xs = (x0 + x1) + (x2 + x3);
      const float lsum16 = (xs.x + xs.y) + (xs.z + xs.w);
      device const uchar *sdc_t = shared_dc + s_idx * 1024ul + ulong(rn0) * 64ul;
      device const uint *sb_p = shared_dms + s_ms_off;
      #pragma clang loop unroll(disable)
      for (uint r = 0u; r < 8u; ++r) {
        const float a = moe9_q8_dot16_f32_pi64(
            sdc_t + ulong(r) * 64ul, k_l, sb_p[r], x0, x1, x2, x3, lsum16, 0.0f);
        const float sh_v = float(bfloat(simd_sum(a)));
        if (lane == 0u) {
          tg_out[8][r] = sh_v;
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < 8u && row_base + tid < p.h) {
    float routed_sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 8u; ++s) {
      routed_sum += tg_out[s][tid];
    }
    const float sh_sc = float(bfloat(1.0f / (1.0f + exp(-float(shared_gate_buf[b])))));
    const float d_r = float(bfloat(routed_sum)) + float(bfloat(sh_sc * tg_out[8][tid]));
    const ulong row_off = ulong(b) * p.h + row_base + tid;
    out_buf[row_off] = ((p.flags & 2u) != 0u)
        ? bfloat(float(norm_or_residual[row_off]) + d_r)
        : bfloat(d_r);
  }
}

[[max_total_threads_per_threadgroup(288)]]
kernel void omlx_m5_moe9_mivfp4_gauss_q4_down_v4_par9_miv_r8(
    device const float *mid_f32 [[buffer(0)]],
    device const uint *route_ids [[buffer(1)]],
    device const bfloat *route_scores [[buffer(2)]],
    device const bfloat *shared_gate_buf [[buffer(3)]],
    device const bfloat *norm_or_residual [[buffer(4)]],
    device const uchar *routed_dc [[buffer(5)]],
    device const uint *routed_dms [[buffer(6)]],
    device const uchar *shared_dc [[buffer(7)]],
    device const uint *shared_dms [[buffer(8)]],
    device bfloat *delta_out [[buffer(9)]],
    constant Moe9GemmBtParams &p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup half2 lut2[256];
  threadgroup float tg_out[9][8];
  moe9_q4_down_v4_par9_r8_impl<1u>(
      mid_f32, route_ids, route_scores, shared_gate_buf, norm_or_residual,
      routed_dc, routed_dms, shared_dc, shared_dms, delta_out,
      lut2, tg_out, p, tid, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(288)]]
kernel void omlx_m5_moe9_mivfp4_gauss_q4_down_v4_par9_q8_r8(
    device const float *mid_f32 [[buffer(0)]],
    device const uint *route_ids [[buffer(1)]],
    device const bfloat *route_scores [[buffer(2)]],
    device const bfloat *shared_gate_buf [[buffer(3)]],
    device const bfloat *norm_or_residual [[buffer(4)]],
    device const uchar *routed_dc [[buffer(5)]],
    device const uint *routed_dms [[buffer(6)]],
    device const uchar *shared_dc [[buffer(7)]],
    device const uint *shared_dms [[buffer(8)]],
    device bfloat *delta_out [[buffer(9)]],
    constant Moe9GemmBtParams &p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup half2 lut2[256];
  threadgroup float tg_out[9][8];
  moe9_q4_down_v4_par9_r8_impl<3u>(
      mid_f32, route_ids, route_scores, shared_gate_buf, norm_or_residual,
      routed_dc, routed_dms, shared_dc, shared_dms, delta_out,
      lut2, tg_out, p, tid, lane, sg, tg);
}

// Standalone 1-SG/token 256-expert top-8 + softmax (Wave 1.5 for M=2..8).
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_moe9_q4_route_e256_only_bt(
    device const bfloat *router_logits [[buffer(0)]],
    device uint *route_ids_out [[buffer(1)]],
    device bfloat *route_scores_out [[buffer(2)]],
    constant Moe9GemmBtParams &p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint b = tg.y;
  if (b >= p.rows) {
    return;
  }
  threadgroup uint tg_exp[8];
  threadgroup float tg_score[8];
  moe9_qwen4_route_e256_to_tg(
      router_logits + ulong(b) * 256ul, tg_exp, tg_score,
      route_ids_out + ulong(b) * 8ul, route_scores_out + ulong(b) * 8ul,
      p.flags & 1u, true, lane);
}

// Shared SwiGLU + FWHT-64 from NAX concat4 sh_g, sh_u -> mid_f32[b*9 + 8] (co-dispatched in Wave 1.5).
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_moe9_mivfp4_gauss_q4_shared_swiglu_fwht_from_gu_bt(
    device const bfloat *sh_g [[buffer(0)]],
    device const bfloat *sh_u [[buffer(1)]],
    device float *mid_f32 [[buffer(2)]],
    constant Moe9GemmBtParams &p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint b = tg.y;
  const uint fg = tg.x;
  if (b >= p.rows || fg * 64u >= p.f) {
    return;
  }
  const uint k4 = lane & 3u;
  const ulong off = ulong(b) * p.f + ulong(fg) * 64ul;
  device const bfloat4 *g4 = reinterpret_cast<device const bfloat4 *>(sh_g + off);
  device const bfloat4 *u4 = reinterpret_cast<device const bfloat4 *>(sh_u + off);
  float4 x0 = moe9_q4_swiglu_bf4(g4[0u + k4], u4[0u + k4]);
  float4 x1 = moe9_q4_swiglu_bf4(g4[4u + k4], u4[4u + k4]);
  float4 x2 = moe9_q4_swiglu_bf4(g4[8u + k4], u4[8u + k4]);
  float4 x3 = moe9_q4_swiglu_bf4(g4[12u + k4], u4[12u + k4]);
  if ((p.flags & 8u) != 0u) {
    omlx_m5_fwht64_sub4_pi64_noscale(x0, x1, x2, x3, lane);
    x0 *= 0.125f;
    x1 *= 0.125f;
    x2 *= 0.125f;
    x3 *= 0.125f;
  }
  if (lane < 4u) {
    device float4 *dst4 = reinterpret_cast<device float4 *>(
        mid_f32 + ulong(b * 9u + 8u) * p.f + ulong(fg) * 64ul);
    dst4[0u + lane] = x0;
    dst4[4u + lane] = x1;
    dst4[8u + lane] = x2;
    dst4[12u + lane] = x3;
  }
}

// 1x-weight-read shared_down_bm{8,16}_f32 (38/37 GPR, co-dispatched in Wave 2 alongside routed SwiGLU).
template <uint SharedMode, uint MaxRows = 8u>
__attribute__((always_inline)) inline void moe9_q4_shared_down_bm8_f32_impl(
    device const float *mid_f32,
    device const bfloat *shared_gate_buf,
    device const uchar *shared_dc,
    device const uint *shared_dms,
    device bfloat *delta_out,
    threadgroup half2 (&lut2)[256],
    constant Moe9GemmBtParams &p,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  const uint rows = min(p.rows, MaxRows);
  const uint row_sg = tg.x * 4u + sg;
  if (rows == 0u || row_sg >= p.h) {
    return;
  }
  if constexpr (SharedMode == 1u) {
    for (uint i = tid; i < 256u; i += 128u) {
      lut2[i] = moe9_lut2_entry<1u>(i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    (void)lut2;
    (void)tid;
  }
  const uint tile_n = row_sg >> 4u;
  const uint rn_sg = row_sg & 15u;
  const uint cur_g = lane >> 2u;
  const uint k_l = lane & 3u;
  const ulong s_groups = ulong(p.shared_padded_k >> 6u);
  const ulong padded_h = ulong((p.h + 15u) & ~15u);
  const ulong s_idx = ulong(tile_n) * s_groups + ulong(cur_g);
  const ulong s_ms_off = ulong(cur_g) * padded_h + ulong(row_sg);
  if constexpr (SharedMode == 1u) {
    const uint2 cw = reinterpret_cast<device const uint2 *>(
        shared_dc + s_idx * 512ul + ulong(rn_sg) * 32ul)[k_l];
    const uint ms = shared_dms[s_ms_off];
    const float sc = as_type<float>((ms & 0xFFFFu) << 16u);
    const half4 uh = moe9_mivfp4_decode_u4_h4(ms);
    #pragma clang loop unroll(disable)
    for (uint b = 0u; b < rows; ++b) {
      device const float4 *sxf4 = reinterpret_cast<device const float4 *>(
          mid_f32 + ulong(b * 9u + 8u) * 512ul + ulong(cur_g) * 64ul);
      const float a = sc * moe9_mivfp4_dot16_f32_preloaded(
          cw, uh, sxf4[0u + k_l], sxf4[4u + k_l], sxf4[8u + k_l], sxf4[12u + k_l], lut2);
      const float sh_v = float(bfloat(simd_sum(a)));
      if (lane == 0u) {
        const float sh_sc = float(bfloat(1.0f / (1.0f + exp(-float(shared_gate_buf[b])))));
        delta_out[ulong(b) * p.h + row_sg] = bfloat(sh_sc * sh_v);
      }
    }
  } else {
    const uint4 cw = reinterpret_cast<device const uint4 *>(
        shared_dc + s_idx * 1024ul + ulong(rn_sg) * 64ul)[k_l];
    const uint sb_u = shared_dms[s_ms_off];
    const float sc = as_type<float>((sb_u & 0xFFFFu) << 16u);
    const float bi = as_type<float>(sb_u & 0xFFFF0000u) - 1024.0f * sc;
    #pragma clang loop unroll(disable)
    for (uint b = 0u; b < rows; ++b) {
      device const float4 *sxf4 = reinterpret_cast<device const float4 *>(
          mid_f32 + ulong(b * 9u + 8u) * 512ul + ulong(cur_g) * 64ul);
      const float4 sx0 = sxf4[0u + k_l];
      const float4 sx1 = sxf4[4u + k_l];
      const float4 sx2 = sxf4[8u + k_l];
      const float4 sx3 = sxf4[12u + k_l];
      const float4 xs = (sx0 + sx1) + (sx2 + sx3);
      const float lsum16 = (xs.x + xs.y) + (xs.z + xs.w);
      float d = fma(sx0.x, float(as_type<half>(ushort(0x6400u | (cw.x & 0xFFu)))), 0.0f);
      d = fma(sx0.y, float(as_type<half>(ushort(0x6400u | ((cw.x >> 8u) & 0xFFu)))), d);
      d = fma(sx0.z, float(as_type<half>(ushort(0x6400u | ((cw.x >> 16u) & 0xFFu)))), d);
      d = fma(sx0.w, float(as_type<half>(ushort(0x6400u | (cw.x >> 24u)))), d);
      d = fma(sx1.x, float(as_type<half>(ushort(0x6400u | (cw.y & 0xFFu)))), d);
      d = fma(sx1.y, float(as_type<half>(ushort(0x6400u | ((cw.y >> 8u) & 0xFFu)))), d);
      d = fma(sx1.z, float(as_type<half>(ushort(0x6400u | ((cw.y >> 16u) & 0xFFu)))), d);
      d = fma(sx1.w, float(as_type<half>(ushort(0x6400u | (cw.y >> 24u)))), d);
      d = fma(sx2.x, float(as_type<half>(ushort(0x6400u | (cw.z & 0xFFu)))), d);
      d = fma(sx2.y, float(as_type<half>(ushort(0x6400u | ((cw.z >> 8u) & 0xFFu)))), d);
      d = fma(sx2.z, float(as_type<half>(ushort(0x6400u | ((cw.z >> 16u) & 0xFFu)))), d);
      d = fma(sx2.w, float(as_type<half>(ushort(0x6400u | (cw.z >> 24u)))), d);
      d = fma(sx3.x, float(as_type<half>(ushort(0x6400u | (cw.w & 0xFFu)))), d);
      d = fma(sx3.y, float(as_type<half>(ushort(0x6400u | ((cw.w >> 8u) & 0xFFu)))), d);
      d = fma(sx3.z, float(as_type<half>(ushort(0x6400u | ((cw.w >> 16u) & 0xFFu)))), d);
      d = fma(sx3.w, float(as_type<half>(ushort(0x6400u | (cw.w >> 24u)))), d);
      const float a = fma(sc, d, bi * lsum16);
      const float sh_v = float(bfloat(simd_sum(a)));
      if (lane == 0u) {
        const float sh_sc = float(bfloat(1.0f / (1.0f + exp(-float(shared_gate_buf[b])))));
        delta_out[ulong(b) * p.h + row_sg] = bfloat(sh_sc * sh_v);
      }
    }
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_moe9_mivfp4_gauss_q4_shared_down_bm8_f32_miv(
    device const float *mid_f32 [[buffer(0)]],
    device const bfloat *shared_gate_buf [[buffer(1)]],
    device const uchar *shared_dc [[buffer(2)]],
    device const uint *shared_dms [[buffer(3)]],
    device bfloat *delta_out [[buffer(4)]],
    constant Moe9GemmBtParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup half2 lut2[256];
  moe9_q4_shared_down_bm8_f32_impl<1u>(
      mid_f32, shared_gate_buf, shared_dc, shared_dms, delta_out, lut2, p, tid, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_moe9_mivfp4_gauss_q4_shared_down_bm8_f32_q8(
    device const float *mid_f32 [[buffer(0)]],
    device const bfloat *shared_gate_buf [[buffer(1)]],
    device const uchar *shared_dc [[buffer(2)]],
    device const uint *shared_dms [[buffer(3)]],
    device bfloat *delta_out [[buffer(4)]],
    constant Moe9GemmBtParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup half2 dummy_lut[256];
  moe9_q4_shared_down_bm8_f32_impl<3u>(
      mid_f32, shared_gate_buf, shared_dc, shared_dms, delta_out, dummy_lut, p, tid, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_moe9_mivfp4_gauss_q4_shared_down_bm16_f32_miv(
    device const float *mid_f32 [[buffer(0)]],
    device const bfloat *shared_gate_buf [[buffer(1)]],
    device const uchar *shared_dc [[buffer(2)]],
    device const uint *shared_dms [[buffer(3)]],
    device bfloat *delta_out [[buffer(4)]],
    constant Moe9GemmBtParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup half2 lut2[256];
  moe9_q4_shared_down_bm8_f32_impl<1u, 16u>(
      mid_f32, shared_gate_buf, shared_dc, shared_dms, delta_out, lut2, p, tid, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_moe9_mivfp4_gauss_q4_shared_down_bm16_f32_q8(
    device const float *mid_f32 [[buffer(0)]],
    device const bfloat *shared_gate_buf [[buffer(1)]],
    device const uchar *shared_dc [[buffer(2)]],
    device const uint *shared_dms [[buffer(3)]],
    device bfloat *delta_out [[buffer(4)]],
    constant Moe9GemmBtParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup half2 dummy_lut[256];
  moe9_q4_shared_down_bm8_f32_impl<3u, 16u>(
      mid_f32, shared_gate_buf, shared_dc, shared_dms, delta_out, dummy_lut, p, tid, lane, sg, tg);
}

// High-occupancy (2,048 TGs x 128 thr at M=8, 55 GPR, 1,024 B SRAM) zero-redundant-topk
// routed SwiGLU + last-of-4 atomic FWHT-64 -> mid_f32[0..7] (Wave 2).
[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_moe9_mivfp4_gauss_q4_routed_notopk_swiglu_fwht_t128_a4_bt(
    device const bfloat *norm [[buffer(0)]],
    device const uint *route_ids [[buffer(1)]],
    device const uchar *routed_gc [[buffer(2)]],
    device const uint *routed_gms [[buffer(3)]],
    device atomic_uint *mid_bf16_u32 [[buffer(4)]],
    device atomic_uint *sync_ctr [[buffer(5)]],
    device float *mid_f32 [[buffer(6)]],
    constant Moe9GemmBtParams &p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint b = tg.x >> 3u;
  const uint slot = tg.x & 7u;
  const uint tile_n = tg.y;
  const uint tg_row0 = tile_n * 16u;
  if (b >= p.rows || tg_row0 >= p.f) {
    return;
  }
  const uint exp_id = route_ids[ulong(b) * 8ul + slot];
  threadgroup half2 lut2[256];
  for (uint i = tid; i < 256u; i += 128u) {
    lut2[i] = moe9_lut2_entry<1u>(i);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint row_sg = tg_row0 + sg * 4u;
  const uint rn0 = sg * 4u;
  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  const uint groups = p.h >> 6u;
  const uint r_groups = p.routed_padded_k >> 6u;
  const uint padded_f = (p.f + 15u) & ~15u;
  const uint tiles_f = padded_f >> 4u;
  const ulong tile_base =
      (ulong(exp_id) * ulong(tiles_f) + ulong(tile_n)) * ulong(r_groups);
  const ulong exp_ms_base = ulong(exp_id) * ulong(r_groups);
  const ulong n_r4 = ulong(padded_f >> 2u);
  const ulong r4_sg = ulong(row_sg >> 2u);
  device const bfloat *x_row = norm + ulong(b) * p.h;
  device const uchar *gc_base = routed_gc + tile_base * 1024ul + ulong(rn0) * 32ul;
  device const uint *ms_base = routed_gms + (exp_ms_base * n_r4 + r4_sg) * 8ul;
  const uint ms_g_stride = padded_f << 1u;

  float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint cur_g = g_sub; cur_g < groups; cur_g += 8u) {
    device const bfloat4 *xb4 =
        reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
    const bfloat4 b0 = xb4[0u + k_l];
    const bfloat4 b1 = xb4[4u + k_l];
    const bfloat4 b2 = xb4[8u + k_l];
    const bfloat4 b3 = xb4[12u + k_l];
    device const uchar *gc_t = gc_base + ulong(cur_g) * 1024ul;
    device const uint *ms_t = ms_base + ulong(cur_g) * ulong(ms_g_stride);
    #pragma clang loop unroll(disable)
    for (uint r = 0u; r < 4u; ++r) {
      const uint gp = ms_t[r];
      ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                  moe9_mivfp4_dot16_bf4_lut_pi64(gc_t + ulong(r) * 32ul, k_l, gp, b0, b1, b2, b3, lut2), ag[r]);
      const uint up = ms_t[4u + r];
      au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                  moe9_mivfp4_dot16_bf4_lut_pi64(gc_t + 512ul + ulong(r) * 32ul, k_l, up, b0, b1, b2, b3, lut2), au[r]);
    }
  }

  const bfloat y0 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag[0])))) * float(bfloat(simd_sum(au[0]))));
  const bfloat y1 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag[1])))) * float(bfloat(simd_sum(au[1]))));
  const bfloat y2 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag[2])))) * float(bfloat(simd_sum(au[2]))));
  const bfloat y3 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag[3])))) * float(bfloat(simd_sum(au[3]))));
  const ulong slot_off_u32 = ulong(b * 9u + slot) * ulong(p.f >> 1u);
  if (lane == 0u) {
    const uint u0 = uint(as_type<ushort>(y0)) | (uint(as_type<ushort>(y1)) << 16u);
    const uint u1 = uint(as_type<ushort>(y2)) | (uint(as_type<ushort>(y3)) << 16u);
    const ulong dst_u = slot_off_u32 + ulong(row_sg >> 1u);
    atomic_store_explicit(&mid_bf16_u32[dst_u + 0ul], u0, memory_order_relaxed);
    atomic_store_explicit(&mid_bf16_u32[dst_u + 1ul], u1, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_device);

  uint is_last = 0u;
  const uint fg = tile_n >> 2u;
  const uint ctr_idx = ((b * 8u + slot) * 8u + fg) * 16u;
  if (sg == 0u && lane == 0u) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (atomic_fetch_add_explicit(&sync_ctr[ctr_idx], 1u, memory_order_acq_rel, mem_flags::mem_device) == 3u) {
      is_last = 1u;
    }
  }
  if (sg == 0u) {
    is_last = simd_broadcast_first(is_last);
    if (is_last != 0u) {
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
      if (lane == 0u) {
        atomic_store_explicit(&sync_ctr[ctr_idx], 0u, memory_order_relaxed);
      }
      const uint k4 = lane & 3u;
      const ulong blk_u = slot_off_u32 + ulong(fg) * 32ul;
      float4 x0 = moe9_q4_load_bf4_atomic(mid_bf16_u32, blk_u, 0u + k4);
      float4 x1 = moe9_q4_load_bf4_atomic(mid_bf16_u32, blk_u, 4u + k4);
      float4 x2 = moe9_q4_load_bf4_atomic(mid_bf16_u32, blk_u, 8u + k4);
      float4 x3 = moe9_q4_load_bf4_atomic(mid_bf16_u32, blk_u, 12u + k4);
      if ((p.flags & 4u) != 0u) {
        omlx_m5_fwht64_sub4_pi64_noscale(x0, x1, x2, x3, lane);
        x0 *= 0.125f;
        x1 *= 0.125f;
        x2 *= 0.125f;
        x3 *= 0.125f;
      }
      if (lane < 4u) {
        device float4 *dst4 = reinterpret_cast<device float4 *>(
            mid_f32 + ulong(b * 9u + slot) * p.f + ulong(fg) * 64ul);
        dst4[0u + lane] = x0;
        dst4[4u + lane] = x1;
        dst4[8u + lane] = x2;
        dst4[12u + lane] = x3;
      }
    }
  }
}

// Pure routed-only 4-way preloaded MLP down_v4_add (60 GPR, 0 B spill, 1,088 B SRAM, Wave 3).
// Issues 1x uint4 ms4 + 4x uint2 cw0..cw3 simultaneously before simd_sum, adding into precomputed shared delta_out.
[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_moe9_mivfp4_gauss_q4_routed_down_v4_add_r4_mlp4_s4_bt(
    device const float *mid_f32 [[buffer(0)]],
    device const uint *route_ids [[buffer(1)]],
    device const bfloat *route_scores [[buffer(2)]],
    device const uchar *routed_dc [[buffer(3)]],
    device const uint *routed_dms [[buffer(4)]],
    device bfloat *delta_inout [[buffer(5)]],
    constant Moe9GemmBtParams &p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup half2 lut2[256];
  threadgroup uint tg_exp[8];
  threadgroup float tg_score[8];
  const uint b = tg.x;
  const uint row_base = tg.y * 16u;
  if (b >= p.rows || row_base >= p.h) {
    return;
  }
  for (uint i = tid; i < 256u; i += 128u) {
    lut2[i] = moe9_lut2_entry<1u>(i);
  }
  if (tid < 8u) {
    const ulong r_idx = ulong(b) * 8ul + tid;
    tg_exp[tid] = route_ids[r_idx];
    tg_score[tid] = float(route_scores[r_idx]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint row_sg = row_base + sg * 4u;
  const uint tile_n = tg.y;
  const uint rn_sg = sg * 4u;
  const uint cur_g = lane >> 2u;
  const uint k_l = lane & 3u;
  const ulong r_groups = ulong(p.routed_padded_k >> 6u);
  const ulong padded_h = ulong((p.h + 15u) & ~15u);
  const ulong tiles_h = padded_h >> 4u;

  float rs0 = 0.0f, rs1 = 0.0f, rs2 = 0.0f, rs3 = 0.0f;
  #pragma clang loop unroll(disable)
  for (uint sl = 0u; sl < 8u; ++sl) {
    const uint exp_id = tg_exp[sl];
    const float sc = tg_score[sl];
    if (exp_id < p.num_experts && sc != 0.0f) {
      device const float4 *xf4 = reinterpret_cast<device const float4 *>(
          mid_f32 + ulong(b * 9u + sl) * 512ul + ulong(cur_g) * 64ul);
      const float4 x0 = xf4[0u + k_l];
      const float4 x1 = xf4[4u + k_l];
      const float4 x2 = xf4[8u + k_l];
      const float4 x3 = xf4[12u + k_l];
      const ulong idx = (ulong(exp_id) * tiles_h + ulong(tile_n)) * r_groups + ulong(cur_g);
      const ulong ms_off = (ulong(exp_id) * r_groups + ulong(cur_g)) * padded_h + ulong(row_sg);
      device const uchar *dc_t = routed_dc + idx * 512ul + ulong(rn_sg) * 32ul;
      const uint4 ms4 = *reinterpret_cast<device const uint4 *>(routed_dms + ms_off);
      const uint2 cw0 = reinterpret_cast<device const uint2 *>(dc_t + 0ul)[k_l];
      const uint2 cw1 = reinterpret_cast<device const uint2 *>(dc_t + 32ul)[k_l];
      const uint2 cw2 = reinterpret_cast<device const uint2 *>(dc_t + 64ul)[k_l];
      const uint2 cw3 = reinterpret_cast<device const uint2 *>(dc_t + 96ul)[k_l];
      const float a0 = as_type<float>((ms4.x & 0xFFFFu) << 16u) *
          moe9_mivfp4_dot16_f32_preloaded(cw0, moe9_mivfp4_decode_u4_h4(ms4.x), x0, x1, x2, x3, lut2);
      const float a1 = as_type<float>((ms4.y & 0xFFFFu) << 16u) *
          moe9_mivfp4_dot16_f32_preloaded(cw1, moe9_mivfp4_decode_u4_h4(ms4.y), x0, x1, x2, x3, lut2);
      const float a2 = as_type<float>((ms4.z & 0xFFFFu) << 16u) *
          moe9_mivfp4_dot16_f32_preloaded(cw2, moe9_mivfp4_decode_u4_h4(ms4.z), x0, x1, x2, x3, lut2);
      const float a3 = as_type<float>((ms4.w & 0xFFFFu) << 16u) *
          moe9_mivfp4_dot16_f32_preloaded(cw3, moe9_mivfp4_decode_u4_h4(ms4.w), x0, x1, x2, x3, lut2);
      const float v0 = simd_sum(a0);
      const float v1 = simd_sum(a1);
      const float v2 = simd_sum(a2);
      const float v3 = simd_sum(a3);
      if (lane == 0u) {
        rs0 += float(bfloat(float(bfloat(v0)) * sc));
        rs1 += float(bfloat(float(bfloat(v1)) * sc));
        rs2 += float(bfloat(float(bfloat(v2)) * sc));
        rs3 += float(bfloat(float(bfloat(v3)) * sc));
      }
    }
  }
  if (lane == 0u) {
    const ulong row_off = ulong(b) * p.h + row_sg;
    delta_inout[row_off + 0ul] = bfloat(float(bfloat(rs0)) + float(delta_inout[row_off + 0ul]));
    delta_inout[row_off + 1ul] = bfloat(float(bfloat(rs1)) + float(delta_inout[row_off + 1ul]));
    delta_inout[row_off + 2ul] = bfloat(float(bfloat(rs2)) + float(delta_inout[row_off + 2ul]));
    delta_inout[row_off + 3ul] = bfloat(float(bfloat(rs3)) + float(delta_inout[row_off + 3ul]));
  }
}

// ============================================================================
// [MODEL:Qwen4-35B-A3B] Stage 9 (WI9.3a): Zero-Atomic Wave 2 Routed SwiGLU+FWHT64
// & Candidate 2-Row/SG Wave 3 Routed Down-Add (E=256, k=8, F=512, H=2048).
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_moe9_mivfp4_gauss_q4_routed_swiglu_fwht64_t256_mlp2_k8_bt(
    device const bfloat *norm [[buffer(0)]],
    device const uint *route_ids [[buffer(1)]],
    device const uchar *routed_gc [[buffer(2)]],
    device const uint *routed_gms [[buffer(3)]],
    device float *mid_f32 [[buffer(4)]],
    constant Moe9GemmBtParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint b = tg.x >> 3u;
  const uint slot = tg.x & 7u;
  const uint fg = tg.y;
  if (b >= p.rows || fg * 64u >= p.f) {
    return;
  }
  const uint exp_id = route_ids[ulong(b) * 8ul + slot];
  threadgroup half2 lut2[256];
  threadgroup bfloat tg_y[64];
  lut2[tid] = moe9_lut2_entry<1u>(tid);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  const uint groups = p.h >> 6u;
  const uint r_groups = p.routed_padded_k >> 6u;
  const uint padded_f = (p.f + 15u) & ~15u;
  const uint tiles_f = padded_f >> 4u;
  const ulong exp_ms_base = ulong(exp_id) * ulong(r_groups);
  const ulong n_r4 = ulong(padded_f >> 2u);
  const uint ms_g_stride = padded_f << 1u;
  device const bfloat *x_row = norm + ulong(b) * p.h;

  for (uint pass = 0u; pass < 2u; ++pass) {
    const uint eff_sg = pass * 8u + sg;
    const uint tile_n = fg * 4u + (eff_sg >> 2u);
    const uint rn0 = (eff_sg & 3u) * 4u;
    const uint row_sg = tile_n * 16u + rn0;
    const ulong tile_base =
        (ulong(exp_id) * ulong(tiles_f) + ulong(tile_n)) * ulong(r_groups);
    const ulong r4_sg = ulong(row_sg >> 2u);
    device const uchar *gc_base = routed_gc + tile_base * 1024ul + ulong(rn0) * 32ul;
    device const uint *ms_base = routed_gms + (exp_ms_base * n_r4 + r4_sg) * 8ul;

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
    for (uint cur_g = g_sub; cur_g < groups; cur_g += 8u) {
      device const bfloat4 *xb4 =
          reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
      const bfloat4 b0 = xb4[0u + k_l];
      const bfloat4 b1 = xb4[4u + k_l];
      const bfloat4 b2 = xb4[8u + k_l];
      const bfloat4 b3 = xb4[12u + k_l];
      device const uchar *gc_t = gc_base + ulong(cur_g) * 1024ul;
      device const uint *ms_t = ms_base + ulong(cur_g) * ulong(ms_g_stride);

      {
        const uint4 gp4 = *reinterpret_cast<device const uint4 *>(ms_t);
        const uint2 gcw0 = reinterpret_cast<device const uint2 *>(gc_t + 0ul)[k_l];
        const uint2 gcw1 = reinterpret_cast<device const uint2 *>(gc_t + 32ul)[k_l];
        ag0 = fma(as_type<float>((gp4.x & 0xFFFFu) << 16u),
                  moe9_mivfp4_dot16_bf4_preloaded(gcw0, moe9_mivfp4_decode_u4_h4(gp4.x), b0, b1, b2, b3, lut2), ag0);
        ag1 = fma(as_type<float>((gp4.y & 0xFFFFu) << 16u),
                  moe9_mivfp4_dot16_bf4_preloaded(gcw1, moe9_mivfp4_decode_u4_h4(gp4.y), b0, b1, b2, b3, lut2), ag1);
        const uint2 gcw2 = reinterpret_cast<device const uint2 *>(gc_t + 64ul)[k_l];
        const uint2 gcw3 = reinterpret_cast<device const uint2 *>(gc_t + 96ul)[k_l];
        ag2 = fma(as_type<float>((gp4.z & 0xFFFFu) << 16u),
                  moe9_mivfp4_dot16_bf4_preloaded(gcw2, moe9_mivfp4_decode_u4_h4(gp4.z), b0, b1, b2, b3, lut2), ag2);
        ag3 = fma(as_type<float>((gp4.w & 0xFFFFu) << 16u),
                  moe9_mivfp4_dot16_bf4_preloaded(gcw3, moe9_mivfp4_decode_u4_h4(gp4.w), b0, b1, b2, b3, lut2), ag3);
      }
      {
        const uint4 up4 = *reinterpret_cast<device const uint4 *>(ms_t + 4ul);
        const uint2 ucw0 = reinterpret_cast<device const uint2 *>(gc_t + 512ul + 0ul)[k_l];
        const uint2 ucw1 = reinterpret_cast<device const uint2 *>(gc_t + 512ul + 32ul)[k_l];
        au0 = fma(as_type<float>((up4.x & 0xFFFFu) << 16u),
                  moe9_mivfp4_dot16_bf4_preloaded(ucw0, moe9_mivfp4_decode_u4_h4(up4.x), b0, b1, b2, b3, lut2), au0);
        au1 = fma(as_type<float>((up4.y & 0xFFFFu) << 16u),
                  moe9_mivfp4_dot16_bf4_preloaded(ucw1, moe9_mivfp4_decode_u4_h4(up4.y), b0, b1, b2, b3, lut2), au1);
        const uint2 ucw2 = reinterpret_cast<device const uint2 *>(gc_t + 512ul + 64ul)[k_l];
        const uint2 ucw3 = reinterpret_cast<device const uint2 *>(gc_t + 512ul + 96ul)[k_l];
        au2 = fma(as_type<float>((up4.z & 0xFFFFu) << 16u),
                  moe9_mivfp4_dot16_bf4_preloaded(ucw2, moe9_mivfp4_decode_u4_h4(up4.z), b0, b1, b2, b3, lut2), au2);
        au3 = fma(as_type<float>((up4.w & 0xFFFFu) << 16u),
                  moe9_mivfp4_dot16_bf4_preloaded(ucw3, moe9_mivfp4_decode_u4_h4(up4.w), b0, b1, b2, b3, lut2), au3);
      }
    }
    const bfloat y0 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag0)))) * float(bfloat(simd_sum(au0))));
    const bfloat y1 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag1)))) * float(bfloat(simd_sum(au1))));
    const bfloat y2 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag2)))) * float(bfloat(simd_sum(au2))));
    const bfloat y3 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag3)))) * float(bfloat(simd_sum(au3))));
    if (lane == 0u) {
      const uint sg_base = eff_sg * 4u;
      tg_y[sg_base + 0u] = y0;
      tg_y[sg_base + 1u] = y1;
      tg_y[sg_base + 2u] = y2;
      tg_y[sg_base + 3u] = y3;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const uint k4 = lane & 3u;
    auto load_tg_bf4 = [&](uint q) -> float4 {
      const uint base = q * 4u;
      return float4(float(tg_y[base + 0u]), float(tg_y[base + 1u]),
                    float(tg_y[base + 2u]), float(tg_y[base + 3u]));
    };
    float4 x0 = load_tg_bf4(0u + k4);
    float4 x1 = load_tg_bf4(4u + k4);
    float4 x2 = load_tg_bf4(8u + k4);
    float4 x3 = load_tg_bf4(12u + k4);
    if ((p.flags & 4u) != 0u) {
      omlx_m5_fwht64_sub4_pi64_noscale(x0, x1, x2, x3, lane);
      x0 *= 0.125f;
      x1 *= 0.125f;
      x2 *= 0.125f;
      x3 *= 0.125f;
    }
    if (lane < 4u) {
      device float4 *dst4 = reinterpret_cast<device float4 *>(
          mid_f32 + ulong(b * 9u + slot) * p.f + ulong(fg) * 64ul);
      dst4[0u + lane] = x0;
      dst4[4u + lane] = x1;
      dst4[8u + lane] = x2;
      dst4[12u + lane] = x3;
    }
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_moe9_mivfp4_gauss_q4_routed_down_v4_add_r2_mlp2_s4_bt(
    device const float *mid_f32 [[buffer(0)]],
    device const uint *route_ids [[buffer(1)]],
    device const bfloat *route_scores [[buffer(2)]],
    device const uchar *routed_dc [[buffer(3)]],
    device const uint *routed_dms [[buffer(4)]],
    device bfloat *delta_inout [[buffer(5)]],
    constant Moe9GemmBtParams &p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup half2 lut2[256];
  threadgroup uint tg_exp[8];
  threadgroup float tg_score[8];
  const uint b = tg.x;
  const uint row_base = tg.y * 8u;
  if (b >= p.rows || row_base >= p.h) {
    return;
  }
  for (uint i = tid; i < 256u; i += 128u) {
    lut2[i] = moe9_lut2_entry<1u>(i);
  }
  if (tid < 8u) {
    const ulong r_idx = ulong(b) * 8ul + tid;
    tg_exp[tid] = route_ids[r_idx];
    tg_score[tid] = float(route_scores[r_idx]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint tile_n = tg.y >> 1u;
  const uint rn_sg = (tg.y & 1u) * 8u + sg * 2u;
  const uint row_sg = row_base + sg * 2u;
  const uint cur_g = lane >> 2u;
  const uint k_l = lane & 3u;
  const ulong r_groups = ulong(p.routed_padded_k >> 6u);
  const ulong padded_h = ulong((p.h + 15u) & ~15u);
  const ulong tiles_h = padded_h >> 4u;

  float rs0 = 0.0f, rs1 = 0.0f;
  #pragma clang loop unroll(disable)
  for (uint sl = 0u; sl < 8u; ++sl) {
    const uint exp_id = tg_exp[sl];
    const float sc = tg_score[sl];
    if (exp_id < p.num_experts && sc != 0.0f) {
      device const float4 *xf4 = reinterpret_cast<device const float4 *>(
          mid_f32 + ulong(b * 9u + sl) * 512ul + ulong(cur_g) * 64ul);
      const float4 x0 = xf4[0u + k_l];
      const float4 x1 = xf4[4u + k_l];
      const float4 x2 = xf4[8u + k_l];
      const float4 x3 = xf4[12u + k_l];
      const ulong idx = (ulong(exp_id) * tiles_h + ulong(tile_n)) * r_groups + ulong(cur_g);
      const ulong ms_off = (ulong(exp_id) * r_groups + ulong(cur_g)) * padded_h + ulong(row_sg);
      device const uchar *dc_t = routed_dc + idx * 512ul + ulong(rn_sg) * 32ul;
      const uint2 ms2 = *reinterpret_cast<device const uint2 *>(routed_dms + ms_off);
      const uint2 cw0 = reinterpret_cast<device const uint2 *>(dc_t + 0ul)[k_l];
      const uint2 cw1 = reinterpret_cast<device const uint2 *>(dc_t + 32ul)[k_l];
      const float a0 = as_type<float>((ms2.x & 0xFFFFu) << 16u) *
          moe9_mivfp4_dot16_f32_preloaded(cw0, moe9_mivfp4_decode_u4_h4(ms2.x), x0, x1, x2, x3, lut2);
      const float a1 = as_type<float>((ms2.y & 0xFFFFu) << 16u) *
          moe9_mivfp4_dot16_f32_preloaded(cw1, moe9_mivfp4_decode_u4_h4(ms2.y), x0, x1, x2, x3, lut2);
      const float v0 = simd_sum(a0);
      const float v1 = simd_sum(a1);
      if (lane == 0u) {
        rs0 += float(bfloat(float(bfloat(v0)) * sc));
        rs1 += float(bfloat(float(bfloat(v1)) * sc));
      }
    }
  }
  if (lane == 0u && row_sg + 1u < p.h) {
    const ulong row_off = ulong(b) * p.h + row_sg;
    delta_inout[row_off + 0ul] = bfloat(float(bfloat(rs0)) + float(delta_inout[row_off + 0ul]));
    delta_inout[row_off + 1ul] = bfloat(float(bfloat(rs1)) + float(delta_inout[row_off + 1ul]));
  }
}

// ============================================================================
// [MODEL:Qwen4-35B-A3B] Stage 5B: Single-Dispatch Chained Dual-Path Grouped NAX MoE (M=2..16).
//   1. omlx_m5_moe9_q4_route_group_e256_bt: lock-free top-8 + deterministic ascending grouping
//      packed into ws.fused_sync (0 new workspace allocations).
//   2. omlx_m5_moe9_mivfp4_gauss_q4_routed_chained_bt: 1x weight read per active expert
//      (col1 for cnt=1, col2 for cnt=2, Apple10 NAX zram BM=8/16 for cnt=3..16),
//      chaining gate_up+FWHT64 -> down in 1 dispatch via bounded poll + last-arriver takeover.
//   3. omlx_m5_moe9_q4_combine8_add_delta_bt: 128-thr/TG combine + add into shared delta_out.
// ============================================================================

__attribute__((always_inline))
inline bfloat4 moe9_zram_mivfp4_unpack4(
    uint h16, float s, threadgroup const half2 *lut2) {
  const half2 p0 = lut2[h16 & 0xFFu];
  const half2 p1 = lut2[(h16 >> 8u) & 0xFFu];
  return bfloat4(float4(float(p0.x), float(p0.y), float(p1.x), float(p1.y)) * s);
}

template <bool AccumC = true>
__attribute__((always_inline))
inline void moe9_nax_mma_bm8_bf16(
    thread float4 &c,
    bfloat4 a0_lo, bfloat4 a1_lo,
    bfloat4 b0_lo, bfloat4 b0_hi, bfloat4 b1_lo, bfloat4 b1_hi) {
  constexpr auto desc = matmul2d_descriptor(
      16, 16, 32, false, /*transpose_right=*/true, /*relaxed_precision=*/true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(ct_a)>,
      remove_addrspace_t<decltype(ct_b)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0u; i < 4u; ++i) {
    ct_a[i] = a0_lo[i];
    ct_a[4u + i] = 0.0bf;
    ct_a[8u + i] = a1_lo[i];
    ct_a[12u + i] = 0.0bf;
    ct_b[i] = b0_lo[i];
    ct_b[4u + i] = b0_hi[i];
    ct_b[8u + i] = b1_lo[i];
    ct_b[12u + i] = b1_hi[i];
    ct_c[i] = AccumC ? c[i] : 0.0f;
    ct_c[4u + i] = 0.0f;
  }
  op.run(ct_a, ct_b, ct_c);
  c = float4(ct_c[0], ct_c[1], ct_c[2], ct_c[3]);
}

template <bool AccumC = true>
__attribute__((always_inline))
inline void moe9_nax_mma_bm16_bf16(
    thread vec<float, 8> &c,
    bfloat4 a_r0_k0, bfloat4 a_r1_k0, bfloat4 a_r0_k1, bfloat4 a_r1_k1,
    bfloat4 b0_lo, bfloat4 b0_hi, bfloat4 b1_lo, bfloat4 b1_hi) {
  constexpr auto desc = matmul2d_descriptor(
      16, 16, 32, false, /*transpose_right=*/true, /*relaxed_precision=*/true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(ct_a)>,
      remove_addrspace_t<decltype(ct_b)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0u; i < 4u; ++i) {
    ct_a[i] = a_r0_k0[i];
    ct_a[4u + i] = a_r1_k0[i];
    ct_a[8u + i] = a_r0_k1[i];
    ct_a[12u + i] = a_r1_k1[i];
    ct_b[i] = b0_lo[i];
    ct_b[4u + i] = b0_hi[i];
    ct_b[8u + i] = b1_lo[i];
    ct_b[12u + i] = b1_hi[i];
  }
  #pragma clang loop unroll(full)
  for (ushort i = 0u; i < 8u; ++i) {
    ct_c[i] = AccumC ? c[i] : 0.0f;
  }
  op.run(ct_a, ct_b, ct_c);
  #pragma clang loop unroll(full)
  for (ushort i = 0u; i < 8u; ++i) {
    c[i] = ct_c[i];
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_moe9_q4_route_group_e256_bt(
    device const bfloat *router_logits [[buffer(0)]],
    device uint *route_ids_out [[buffer(1)]],
    device bfloat *route_scores_out [[buffer(2)]],
    device uint *sync_buf [[buffer(3)]],
    constant Moe9GemmBtParams &p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_uint tg_counts[256];
  threadgroup uint tg_rids[128];
  threadgroup uint tg_sg_exp[8][8];
  threadgroup float tg_sg_score[8][8];
  threadgroup uint tg_sg_act[8];
  threadgroup uint tg_sg_cnt[8];

  atomic_store_explicit(&tg_counts[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint rows = min(p.rows, 16u);
  for (uint b = sg; b < rows; b += 8u) {
    moe9_qwen4_route_e256_to_tg(
        router_logits + ulong(b) * 256ul, tg_sg_exp[sg], tg_sg_score[sg],
        route_ids_out + ulong(b) * 8ul, route_scores_out + ulong(b) * 8ul,
        p.flags & 1u, true, lane);
    if (lane < 8u) {
      const uint exp_id = tg_sg_exp[sg][lane];
      tg_rids[b * 8u + lane] = exp_id;
      atomic_fetch_add_explicit(&tg_counts[exp_id], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint cnt = atomic_load_explicit(&tg_counts[tid], memory_order_relaxed);
  const uint active = (cnt > 0u) ? 1u : 0u;
  const uint sg_act_ex = simd_prefix_exclusive_sum(active);
  const uint sg_cnt_ex = simd_prefix_exclusive_sum(cnt);
  if (lane == 31u) {
    tg_sg_act[sg] = sg_act_ex + active;
    tg_sg_cnt[sg] = sg_cnt_ex + cnt;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint act_base = 0u;
  uint cnt_base = 0u;
  for (uint s = 0u; s < sg; ++s) {
    act_base += tg_sg_act[s];
    cnt_base += tg_sg_cnt[s];
  }
  const uint tile_idx = act_base + sg_act_ex;
  const uint first_row = cnt_base + sg_cnt_ex;

  uint live_tiles = 0u;
  for (uint s = 0u; s < 8u; ++s) {
    live_tiles += tg_sg_act[s];
  }
  if (tid == 0u) {
    sync_buf[0] = live_tiles;
  }
  if (cnt > 0u) {
    sync_buf[4u + tile_idx] = (tid & 0xFFu) | ((first_row & 0xFFu) << 8u) | ((cnt & 0xFFu) << 16u);
    const uint total_routes = rows * 8u;
    uint out_idx = first_row;
    for (uint a = 0u; a < total_routes; ++a) {
      if (tg_rids[a] == tid) {
        const uint row = a >> 3u;
        const uint slot = a & 7u;
        sync_buf[132u + out_idx] = (row << 3u) | slot;
        ++out_idx;
      }
    }
  }

  const uint ctl_words = live_tiles * 33u;
  for (uint i = tid; i < ctl_words; i += 256u) {
    sync_buf[260u + i] = 0u;
  }
}

static inline void q4_chained_gu_col1(
    device const bfloat *norm,
    device coherent(device) float *mid_f32,
    device const uchar *routed_gc,
    device const uint *routed_gms,
    const threadgroup half2 *lut2,
    uint exp_id,
    uint row_idx,
    uint mid_slot,
    uint fg,
    uint h,
    uint f,
    uint routed_padded_k,
    uint flags,
    uint tid,
    uint lane,
    uint sg,
    threadgroup bfloat (&tg_y)[64]) {
  (void)tid;
  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  const uint groups = h >> 6u;
  const uint r_groups = routed_padded_k >> 6u;
  const uint padded_f = (f + 15u) & ~15u;
  const uint tiles_f = padded_f >> 4u;
  const ulong exp_ms_base = ulong(exp_id) * ulong(r_groups);
  const ulong n_r4 = ulong(padded_f >> 2u);
  const uint ms_g_stride = padded_f << 1u;
  device const bfloat *x_row = norm + ulong(row_idx) * h;

  #pragma clang loop unroll(disable)
  for (uint pass = 0u; pass < 2u; ++pass) {
    const uint eff_sg = pass * 8u + sg;
    const uint tile_n = fg * 4u + (eff_sg >> 2u);
    const uint rn0 = (eff_sg & 3u) * 4u;
    const uint row_sg = tile_n * 16u + rn0;
    const ulong tile_base =
        (ulong(exp_id) * ulong(tiles_f) + ulong(tile_n)) * ulong(r_groups);
    const ulong r4_sg = ulong(row_sg >> 2u);
    device const uchar *gc_base = routed_gc + tile_base * 1024ul + ulong(rn0) * 32ul;
    device const uint *ms_base = routed_gms + (exp_ms_base * n_r4 + r4_sg) * 8ul;

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
    for (uint cur_g = g_sub; cur_g < groups; cur_g += 8u) {
      device const bfloat4 *xb4 =
          reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
      const bfloat4 b0 = xb4[0u + k_l];
      const bfloat4 b1 = xb4[4u + k_l];
      const bfloat4 b2 = xb4[8u + k_l];
      const bfloat4 b3 = xb4[12u + k_l];
      device const uchar *gc_t = gc_base + ulong(cur_g) * 1024ul;
      device const uint *ms_t = ms_base + ulong(cur_g) * ulong(ms_g_stride);

      const uint4 gp4 = *reinterpret_cast<device const uint4 *>(ms_t);
      const uint2 gcw0 = reinterpret_cast<device const uint2 *>(gc_t + 0ul)[k_l];
      const uint2 gcw1 = reinterpret_cast<device const uint2 *>(gc_t + 32ul)[k_l];
      ag0 = fma(as_type<float>((gp4.x & 0xFFFFu) << 16u),
                moe9_mivfp4_dot16_bf4_preloaded(gcw0, moe9_mivfp4_decode_u4_h4(gp4.x), b0, b1, b2, b3, lut2), ag0);
      ag1 = fma(as_type<float>((gp4.y & 0xFFFFu) << 16u),
                moe9_mivfp4_dot16_bf4_preloaded(gcw1, moe9_mivfp4_decode_u4_h4(gp4.y), b0, b1, b2, b3, lut2), ag1);
      const uint2 gcw2 = reinterpret_cast<device const uint2 *>(gc_t + 64ul)[k_l];
      const uint2 gcw3 = reinterpret_cast<device const uint2 *>(gc_t + 96ul)[k_l];
      ag2 = fma(as_type<float>((gp4.z & 0xFFFFu) << 16u),
                moe9_mivfp4_dot16_bf4_preloaded(gcw2, moe9_mivfp4_decode_u4_h4(gp4.z), b0, b1, b2, b3, lut2), ag2);
      ag3 = fma(as_type<float>((gp4.w & 0xFFFFu) << 16u),
                moe9_mivfp4_dot16_bf4_preloaded(gcw3, moe9_mivfp4_decode_u4_h4(gp4.w), b0, b1, b2, b3, lut2), ag3);

      const uint4 up4 = *reinterpret_cast<device const uint4 *>(ms_t + 4ul);
      const uint2 ucw0 = reinterpret_cast<device const uint2 *>(gc_t + 512ul + 0ul)[k_l];
      const uint2 ucw1 = reinterpret_cast<device const uint2 *>(gc_t + 512ul + 32ul)[k_l];
      au0 = fma(as_type<float>((up4.x & 0xFFFFu) << 16u),
                moe9_mivfp4_dot16_bf4_preloaded(ucw0, moe9_mivfp4_decode_u4_h4(up4.x), b0, b1, b2, b3, lut2), au0);
      au1 = fma(as_type<float>((up4.y & 0xFFFFu) << 16u),
                moe9_mivfp4_dot16_bf4_preloaded(ucw1, moe9_mivfp4_decode_u4_h4(up4.y), b0, b1, b2, b3, lut2), au1);
      const uint2 ucw2 = reinterpret_cast<device const uint2 *>(gc_t + 512ul + 64ul)[k_l];
      const uint2 ucw3 = reinterpret_cast<device const uint2 *>(gc_t + 512ul + 96ul)[k_l];
      au2 = fma(as_type<float>((up4.z & 0xFFFFu) << 16u),
                moe9_mivfp4_dot16_bf4_preloaded(ucw2, moe9_mivfp4_decode_u4_h4(up4.z), b0, b1, b2, b3, lut2), au2);
      au3 = fma(as_type<float>((up4.w & 0xFFFFu) << 16u),
                moe9_mivfp4_dot16_bf4_preloaded(ucw3, moe9_mivfp4_decode_u4_h4(up4.w), b0, b1, b2, b3, lut2), au3);
    }
    const bfloat y0 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag0)))) * float(bfloat(simd_sum(au0))));
    const bfloat y1 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag1)))) * float(bfloat(simd_sum(au1))));
    const bfloat y2 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag2)))) * float(bfloat(simd_sum(au2))));
    const bfloat y3 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag3)))) * float(bfloat(simd_sum(au3))));
    if (lane == 0u) {
      const uint sg_base = eff_sg * 4u;
      tg_y[sg_base + 0u] = y0;
      tg_y[sg_base + 1u] = y1;
      tg_y[sg_base + 2u] = y2;
      tg_y[sg_base + 3u] = y3;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const uint k4 = lane & 3u;
    auto load_tg_bf4 = [&](uint q) -> float4 {
      const uint base = q * 4u;
      return float4(float(tg_y[base + 0u]), float(tg_y[base + 1u]),
                    float(tg_y[base + 2u]), float(tg_y[base + 3u]));
    };
    float4 x0 = load_tg_bf4(0u + k4);
    float4 x1 = load_tg_bf4(4u + k4);
    float4 x2 = load_tg_bf4(8u + k4);
    float4 x3 = load_tg_bf4(12u + k4);
    if ((flags & 4u) != 0u) {
      omlx_m5_fwht64_sub4_pi64_noscale(x0, x1, x2, x3, lane);
      x0 *= 0.125f;
      x1 *= 0.125f;
      x2 *= 0.125f;
      x3 *= 0.125f;
    }
    if (lane < 4u) {
      device coherent(device) float4 *dst4 = reinterpret_cast<device coherent(device) float4 *>(
          mid_f32 + ulong(mid_slot) * f + ulong(fg) * 64ul);
      dst4[0u + lane] = x0;
      dst4[4u + lane] = x1;
      dst4[8u + lane] = x2;
      dst4[12u + lane] = x3;
    }
  }
}

template <uint MaxM>
static inline void q4_chained_gu_nax_bm8(
    device const bfloat *norm,
    device coherent(device) float *mid_f32,
    device const uchar *routed_gc,
    device const uint *routed_gms,
    const threadgroup half2 *lut2,
    const threadgroup uint *tg_rows,
    const threadgroup uint *tg_mid_slot,
    uint exp_id,
    uint cnt,
    uint fg,
    uint h,
    uint f,
    uint routed_padded_k,
    uint flags,
    uint lane,
    uint sg,
    threadgroup bfloat (&tg_gate_y)[MaxM][64]) {
  const uint qid = lane >> 2u;
  const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
  const uint q = (qid & 2u) | (lane & 1u);
  const uint fn = q * 4u;
  const bool is_up = (sg >= 4u);
  const uint sub_tn = sg & 3u;
  const uint tile_n = fg * 4u + sub_tn;
  const uint groups = h >> 6u;
  const uint r_groups = routed_padded_k >> 6u;
  const uint padded_f = (f + 15u) & ~15u;
  const uint tiles_f = padded_f >> 4u;

  const bool has_r0 = (fm < cnt);
  device const bfloat *xr0 = has_r0 ? (norm + ulong(tg_rows[fm]) * h + fn) : nullptr;
  const ulong gc_exp_tile =
      (ulong(exp_id) * ulong(tiles_f) + ulong(tile_n)) * ulong(r_groups);
  device const uchar *wc0 =
      routed_gc + gc_exp_tile * 1024ul + (is_up ? 512ul : 0ul) + ulong(fm) * 32ul + ulong(q) * 8ul;
  device const uint *ms0_p =
      routed_gms + ulong(exp_id) * ulong(r_groups) * ulong(padded_f << 1u) +
      ulong(tile_n) * 32ul + (is_up ? 4ul : 0ul);
  const uint ms_stride = padded_f << 1u;
  const uint r4_lo_off = (fm >> 2u) * 8u + (fm & 3u);
  const uint r4_hi_off = r4_lo_off + 16u;

  float4 D0(0.0f);
  #pragma clang loop unroll(disable)
  for (uint g = 0u; g < groups; ++g, xr0 += 64u, wc0 += 1024ul, ms0_p += ms_stride) {
    const uint ms0 = ms0_p[r4_lo_off];
    const uint ms1 = ms0_p[r4_hi_off];
    const float ss0 = as_type<float>((ms0 & 0xFFFFu) << 16u);
    const float ss1 = as_type<float>((ms1 & 0xFFFFu) << 16u);
    const half4 uh0 = moe9_mivfp4_decode_u4_h4(ms0);
    const half4 uh1 = moe9_mivfp4_decode_u4_h4(ms1);
    const uint2 cw0 = *reinterpret_cast<device const uint2 *>(wc0 + 0ul);
    const uint2 cw1 = *reinterpret_cast<device const uint2 *>(wc0 + 256ul);
    {
      const bfloat4 b0_lo = moe9_zram_mivfp4_unpack4(cw0.x, ss0 * float(uh0.x), lut2);
      const bfloat4 b0_hi = moe9_zram_mivfp4_unpack4(cw1.x, ss1 * float(uh1.x), lut2);
      const bfloat4 b1_lo = moe9_zram_mivfp4_unpack4(cw0.x >> 16u, ss0 * float(uh0.y), lut2);
      const bfloat4 b1_hi = moe9_zram_mivfp4_unpack4(cw1.x >> 16u, ss1 * float(uh1.y), lut2);
      const bfloat4 a00 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(xr0 + 0u) : bfloat4(0.0bf);
      const bfloat4 a01 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(xr0 + 16u) : bfloat4(0.0bf);
      moe9_nax_mma_bm8_bf16<true>(D0, a00, a01, b0_lo, b0_hi, b1_lo, b1_hi);
    }
    simdgroup_barrier(mem_flags::mem_none);
    {
      const bfloat4 b2_lo = moe9_zram_mivfp4_unpack4(cw0.y, ss0 * float(uh0.z), lut2);
      const bfloat4 b2_hi = moe9_zram_mivfp4_unpack4(cw1.y, ss1 * float(uh1.z), lut2);
      const bfloat4 b3_lo = moe9_zram_mivfp4_unpack4(cw0.y >> 16u, ss0 * float(uh0.w), lut2);
      const bfloat4 b3_hi = moe9_zram_mivfp4_unpack4(cw1.y >> 16u, ss1 * float(uh1.w), lut2);
      const bfloat4 a02 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(xr0 + 32u) : bfloat4(0.0bf);
      const bfloat4 a03 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(xr0 + 48u) : bfloat4(0.0bf);
      moe9_nax_mma_bm8_bf16<true>(D0, a02, a03, b2_lo, b2_hi, b3_lo, b3_hi);
    }
  }

  const uint tg_col = sub_tn * 16u + fn;
  if (!is_up && has_r0) {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      tg_gate_y[fm][tg_col + j] = bfloat(D0[j]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (is_up && has_r0) {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      const float g_f = float(tg_gate_y[fm][tg_col + j]);
      const float u_f = float(bfloat(D0[j]));
      tg_gate_y[fm][tg_col + j] = bfloat(nax_silu_f32(g_f) * u_f);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg < cnt) {
    const uint k4 = lane & 3u;
    auto load_bf4 = [&](uint offset) -> float4 {
      const uint c = offset + k4 * 4u;
      return float4(float(tg_gate_y[sg][c + 0u]), float(tg_gate_y[sg][c + 1u]),
                    float(tg_gate_y[sg][c + 2u]), float(tg_gate_y[sg][c + 3u]));
    };
    float4 x0 = load_bf4(0u);
    float4 x1 = load_bf4(16u);
    float4 x2 = load_bf4(32u);
    float4 x3 = load_bf4(48u);
    if ((flags & 4u) != 0u) {
      omlx_m5_fwht64_sub4_pi64_noscale(x0, x1, x2, x3, lane);
      x0 *= 0.125f;
      x1 *= 0.125f;
      x2 *= 0.125f;
      x3 *= 0.125f;
    }
    if (lane < 4u) {
      device coherent(device) float4 *dst4 = reinterpret_cast<device coherent(device) float4 *>(
          mid_f32 + ulong(tg_mid_slot[sg]) * f + ulong(fg) * 64ul);
      dst4[0u + lane] = x0;
      dst4[4u + lane] = x1;
      dst4[8u + lane] = x2;
      dst4[12u + lane] = x3;
    }
  }
}

template <uint MaxM>
static inline void q4_chained_gu_nax_bm16(
    device const bfloat *norm,
    device coherent(device) float *mid_f32,
    device const uchar *routed_gc,
    device const uint *routed_gms,
    const threadgroup half2 *lut2,
    const threadgroup uint *tg_rows,
    const threadgroup uint *tg_mid_slot,
    uint exp_id,
    uint cnt,
    uint fg,
    uint h,
    uint f,
    uint routed_padded_k,
    uint flags,
    uint lane,
    uint sg,
    threadgroup bfloat (&tg_gate_y)[MaxM][64]) {
  const uint qid = lane >> 2u;
  const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
  const uint q = (qid & 2u) | (lane & 1u);
  const uint fn = q * 4u;
  const bool is_up = (sg >= 4u);
  const uint sub_tn = sg & 3u;
  const uint tile_n = fg * 4u + sub_tn;
  const uint groups = h >> 6u;
  const uint r_groups = routed_padded_k >> 6u;
  const uint padded_f = (f + 15u) & ~15u;
  const uint tiles_f = padded_f >> 4u;

  const bool has_r0 = (fm < cnt);
  const bool has_r1 = ((fm + 8u) < cnt);
  device const bfloat *xr0 = has_r0 ? (norm + ulong(tg_rows[fm]) * h + fn) : nullptr;
  device const bfloat *xr1 = has_r1 ? (norm + ulong(tg_rows[fm + 8u]) * h + fn) : nullptr;
  const ulong gc_exp_tile =
      (ulong(exp_id) * ulong(tiles_f) + ulong(tile_n)) * ulong(r_groups);
  device const uchar *wc0 =
      routed_gc + gc_exp_tile * 1024ul + (is_up ? 512ul : 0ul) + ulong(fm) * 32ul + ulong(q) * 8ul;
  device const uint *ms0_p =
      routed_gms + ulong(exp_id) * ulong(r_groups) * ulong(padded_f << 1u) +
      ulong(tile_n) * 32ul + (is_up ? 4ul : 0ul);
  const uint ms_stride = padded_f << 1u;
  const uint r4_lo_off = (fm >> 2u) * 8u + (fm & 3u);
  const uint r4_hi_off = r4_lo_off + 16u;

  vec<float, 8> D0(0.0f);
  #pragma clang loop unroll(disable)
  for (uint g = 0u; g < groups; ++g, xr0 += 64u, xr1 += 64u, wc0 += 1024ul, ms0_p += ms_stride) {
    const uint ms0 = ms0_p[r4_lo_off];
    const uint ms1 = ms0_p[r4_hi_off];
    const float ss0 = as_type<float>((ms0 & 0xFFFFu) << 16u);
    const float ss1 = as_type<float>((ms1 & 0xFFFFu) << 16u);
    const half4 uh0 = moe9_mivfp4_decode_u4_h4(ms0);
    const half4 uh1 = moe9_mivfp4_decode_u4_h4(ms1);
    const uint2 cw0 = *reinterpret_cast<device const uint2 *>(wc0 + 0ul);
    const uint2 cw1 = *reinterpret_cast<device const uint2 *>(wc0 + 256ul);
    {
      const bfloat4 b0_lo = moe9_zram_mivfp4_unpack4(cw0.x, ss0 * float(uh0.x), lut2);
      const bfloat4 b0_hi = moe9_zram_mivfp4_unpack4(cw1.x, ss1 * float(uh1.x), lut2);
      const bfloat4 b1_lo = moe9_zram_mivfp4_unpack4(cw0.x >> 16u, ss0 * float(uh0.y), lut2);
      const bfloat4 b1_hi = moe9_zram_mivfp4_unpack4(cw1.x >> 16u, ss1 * float(uh1.y), lut2);
      const bfloat4 a00 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(xr0 + 0u) : bfloat4(0.0bf);
      const bfloat4 a01 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(xr0 + 16u) : bfloat4(0.0bf);
      const bfloat4 a10 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(xr1 + 0u) : bfloat4(0.0bf);
      const bfloat4 a11 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(xr1 + 16u) : bfloat4(0.0bf);
      moe9_nax_mma_bm16_bf16<true>(D0, a00, a10, a01, a11, b0_lo, b0_hi, b1_lo, b1_hi);
    }
    simdgroup_barrier(mem_flags::mem_none);
    {
      const bfloat4 b2_lo = moe9_zram_mivfp4_unpack4(cw0.y, ss0 * float(uh0.z), lut2);
      const bfloat4 b2_hi = moe9_zram_mivfp4_unpack4(cw1.y, ss1 * float(uh1.z), lut2);
      const bfloat4 b3_lo = moe9_zram_mivfp4_unpack4(cw0.y >> 16u, ss0 * float(uh0.w), lut2);
      const bfloat4 b3_hi = moe9_zram_mivfp4_unpack4(cw1.y >> 16u, ss1 * float(uh1.w), lut2);
      const bfloat4 a02 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(xr0 + 32u) : bfloat4(0.0bf);
      const bfloat4 a03 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(xr0 + 48u) : bfloat4(0.0bf);
      const bfloat4 a12 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(xr1 + 32u) : bfloat4(0.0bf);
      const bfloat4 a13 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(xr1 + 48u) : bfloat4(0.0bf);
      moe9_nax_mma_bm16_bf16<true>(D0, a02, a12, a03, a13, b2_lo, b2_hi, b3_lo, b3_hi);
    }
  }

  const uint tg_col = sub_tn * 16u + fn;
  if (!is_up) {
    if (has_r0) {
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        tg_gate_y[fm][tg_col + j] = bfloat(D0[j]);
      }
    }
    if (has_r1) {
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        tg_gate_y[fm + 8u][tg_col + j] = bfloat(D0[4u + j]);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (is_up) {
    if (has_r0) {
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        const float g_f = float(tg_gate_y[fm][tg_col + j]);
        const float u_f = float(bfloat(D0[j]));
        tg_gate_y[fm][tg_col + j] = bfloat(nax_silu_f32(g_f) * u_f);
      }
    }
    if (has_r1) {
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        const float g_f = float(tg_gate_y[fm + 8u][tg_col + j]);
        const float u_f = float(bfloat(D0[4u + j]));
        tg_gate_y[fm + 8u][tg_col + j] = bfloat(nax_silu_f32(g_f) * u_f);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint r = sg; r < cnt; r += 8u) {
    const uint k4 = lane & 3u;
    auto load_bf4 = [&](uint offset) -> float4 {
      const uint c = offset + k4 * 4u;
      return float4(float(tg_gate_y[r][c + 0u]), float(tg_gate_y[r][c + 1u]),
                    float(tg_gate_y[r][c + 2u]), float(tg_gate_y[r][c + 3u]));
    };
    float4 x0 = load_bf4(0u);
    float4 x1 = load_bf4(16u);
    float4 x2 = load_bf4(32u);
    float4 x3 = load_bf4(48u);
    if ((flags & 4u) != 0u) {
      omlx_m5_fwht64_sub4_pi64_noscale(x0, x1, x2, x3, lane);
      x0 *= 0.125f;
      x1 *= 0.125f;
      x2 *= 0.125f;
      x3 *= 0.125f;
    }
    if (lane < 4u) {
      device coherent(device) float4 *dst4 = reinterpret_cast<device coherent(device) float4 *>(
          mid_f32 + ulong(tg_mid_slot[r]) * f + ulong(fg) * 64ul);
      dst4[0u + lane] = x0;
      dst4[4u + lane] = x1;
      dst4[8u + lane] = x2;
      dst4[12u + lane] = x3;
    }
  }
}

static inline void q4_chained_dn_col1(
    device coherent(device) const float *mid_f32,
    device const uchar *routed_dc,
    device const uint *routed_dms,
    device bfloat *expert_out,
    const threadgroup half2 *lut2,
    uint exp_id,
    uint assign,
    uint mid_slot,
    float sc,
    uint dx,
    uint h,
    uint f,
    uint dn_padded_k,
    uint lane,
    uint sg) {
  const uint cur_g = lane >> 2u;
  const uint k_l = lane & 3u;
  const ulong r_groups = ulong(dn_padded_k >> 6u);
  const ulong padded_h = ulong((h + 15u) & ~15u);
  const ulong tiles_h = padded_h >> 4u;

  device coherent(device) const float4 *xf4 = reinterpret_cast<device coherent(device) const float4 *>(
      mid_f32 + ulong(mid_slot) * f + ulong(cur_g) * 64ul);
  const float4 x0 = xf4[0u + k_l];
  const float4 x1 = xf4[4u + k_l];
  const float4 x2 = xf4[8u + k_l];
  const float4 x3 = xf4[12u + k_l];

  #pragma clang loop unroll(disable)
  for (uint pass = 0u; pass < 2u; ++pass) {
    const uint eff_sg = pass * 8u + sg;
    const uint tile_n = dx * 4u + (eff_sg >> 2u);
    const uint rn_sg = (eff_sg & 3u) * 4u;
    const uint row_sg = tile_n * 16u + rn_sg;
    if (row_sg >= h) {
      continue;
    }
    const ulong idx = (ulong(exp_id) * tiles_h + ulong(tile_n)) * r_groups + ulong(cur_g);
    const ulong ms_off = (ulong(exp_id) * r_groups + ulong(cur_g)) * padded_h + ulong(row_sg);
    device const uchar *dc_t = routed_dc + idx * 512ul + ulong(rn_sg) * 32ul;
    const uint4 ms4 = *reinterpret_cast<device const uint4 *>(routed_dms + ms_off);
    const uint2 cw0 = reinterpret_cast<device const uint2 *>(dc_t + 0ul)[k_l];
    const uint2 cw1 = reinterpret_cast<device const uint2 *>(dc_t + 32ul)[k_l];
    const uint2 cw2 = reinterpret_cast<device const uint2 *>(dc_t + 64ul)[k_l];
    const uint2 cw3 = reinterpret_cast<device const uint2 *>(dc_t + 96ul)[k_l];
    const float a0 = as_type<float>((ms4.x & 0xFFFFu) << 16u) *
        moe9_mivfp4_dot16_f32_preloaded(cw0, moe9_mivfp4_decode_u4_h4(ms4.x), x0, x1, x2, x3, lut2);
    const float a1 = as_type<float>((ms4.y & 0xFFFFu) << 16u) *
        moe9_mivfp4_dot16_f32_preloaded(cw1, moe9_mivfp4_decode_u4_h4(ms4.y), x0, x1, x2, x3, lut2);
    const float a2 = as_type<float>((ms4.z & 0xFFFFu) << 16u) *
        moe9_mivfp4_dot16_f32_preloaded(cw2, moe9_mivfp4_decode_u4_h4(ms4.z), x0, x1, x2, x3, lut2);
    const float a3 = as_type<float>((ms4.w & 0xFFFFu) << 16u) *
        moe9_mivfp4_dot16_f32_preloaded(cw3, moe9_mivfp4_decode_u4_h4(ms4.w), x0, x1, x2, x3, lut2);
    const float v0 = simd_sum(a0);
    const float v1 = simd_sum(a1);
    const float v2 = simd_sum(a2);
    const float v3 = simd_sum(a3);
    if (lane == 0u) {
      device bfloat4 *out4 = reinterpret_cast<device bfloat4 *>(
          expert_out + ulong(assign) * h + row_sg);
      *out4 = bfloat4(
          bfloat(float(bfloat(v0)) * sc),
          bfloat(float(bfloat(v1)) * sc),
          bfloat(float(bfloat(v2)) * sc),
          bfloat(float(bfloat(v3)) * sc));
    }
  }
}

template <uint MaxM>
static inline void q4_chained_dn_nax_bm8(
    device coherent(device) const float *mid_f32,
    device const uchar *routed_dc,
    device const uint *routed_dms,
    device bfloat *expert_out,
    const threadgroup half2 *lut2,
    const threadgroup uint *tg_assign,
    const threadgroup uint *tg_mid_slot,
    const threadgroup float *tg_scores,
    uint exp_id,
    uint cnt,
    uint dx,
    uint h,
    uint f,
    uint dn_padded_k,
    uint lane,
    uint sg,
    threadgroup float (&dn_parts)[4][MaxM][16]) {
  const uint qid = lane >> 2u;
  const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
  const uint q = (qid & 2u) | (lane & 1u);
  const uint fn = q * 4u;
  const uint sub_tn = sg & 3u;
  const uint k_half = sg >> 2u;
  const uint tile_n = dx * 4u + sub_tn;
  const ulong r_groups = ulong(dn_padded_k >> 6u);
  const ulong padded_h = ulong((h + 15u) & ~15u);
  const ulong tiles_h = padded_h >> 4u;
  const uint g0 = k_half * 4u;

  const bool has_r0 = (fm < cnt);
  device coherent(device) const float *xf0 = has_r0
      ? (mid_f32 + ulong(tg_mid_slot[fm]) * f + ulong(g0) * 64ul + fn)
      : nullptr;
  device const uchar *wc0 =
      routed_dc + ((ulong(exp_id) * tiles_h + ulong(tile_n)) * r_groups + ulong(g0)) * 512ul +
      ulong(fm) * 32ul + ulong(q) * 8ul;
  device const uint *ms0_p =
      routed_dms + (ulong(exp_id) * r_groups + ulong(g0)) * padded_h + ulong(tile_n) * 16ul + fm;

  float4 D0(0.0f);
  if (tile_n * 16u < h) {
    #pragma clang loop unroll(disable)
    for (uint gg = 0u; gg < 4u; ++gg, xf0 += 64u, wc0 += 512ul, ms0_p += padded_h) {
      const uint ms0 = ms0_p[0ul];
      const uint ms1 = ms0_p[8ul];
      const float ss0 = as_type<float>((ms0 & 0xFFFFu) << 16u);
      const float ss1 = as_type<float>((ms1 & 0xFFFFu) << 16u);
      const half4 uh0 = moe9_mivfp4_decode_u4_h4(ms0);
      const half4 uh1 = moe9_mivfp4_decode_u4_h4(ms1);
      const uint2 cw0 = *reinterpret_cast<device const uint2 *>(wc0 + 0ul);
      const uint2 cw1 = *reinterpret_cast<device const uint2 *>(wc0 + 256ul);
      {
        const bfloat4 b0_lo = moe9_zram_mivfp4_unpack4(cw0.x, ss0 * float(uh0.x), lut2);
        const bfloat4 b0_hi = moe9_zram_mivfp4_unpack4(cw1.x, ss1 * float(uh1.x), lut2);
        const bfloat4 b1_lo = moe9_zram_mivfp4_unpack4(cw0.x >> 16u, ss0 * float(uh0.y), lut2);
        const bfloat4 b1_hi = moe9_zram_mivfp4_unpack4(cw1.x >> 16u, ss1 * float(uh1.y), lut2);
        const bfloat4 a00 = has_r0 ? bfloat4(*reinterpret_cast<device coherent(device) const float4 *>(xf0 + 0u)) : bfloat4(0.0bf);
        const bfloat4 a01 = has_r0 ? bfloat4(*reinterpret_cast<device coherent(device) const float4 *>(xf0 + 16u)) : bfloat4(0.0bf);
        moe9_nax_mma_bm8_bf16<true>(D0, a00, a01, b0_lo, b0_hi, b1_lo, b1_hi);
      }
      simdgroup_barrier(mem_flags::mem_none);
      {
        const bfloat4 b2_lo = moe9_zram_mivfp4_unpack4(cw0.y, ss0 * float(uh0.z), lut2);
        const bfloat4 b2_hi = moe9_zram_mivfp4_unpack4(cw1.y, ss1 * float(uh1.z), lut2);
        const bfloat4 b3_lo = moe9_zram_mivfp4_unpack4(cw0.y >> 16u, ss0 * float(uh0.w), lut2);
        const bfloat4 b3_hi = moe9_zram_mivfp4_unpack4(cw1.y >> 16u, ss1 * float(uh1.w), lut2);
        const bfloat4 a02 = has_r0 ? bfloat4(*reinterpret_cast<device coherent(device) const float4 *>(xf0 + 32u)) : bfloat4(0.0bf);
        const bfloat4 a03 = has_r0 ? bfloat4(*reinterpret_cast<device coherent(device) const float4 *>(xf0 + 48u)) : bfloat4(0.0bf);
        moe9_nax_mma_bm8_bf16<true>(D0, a02, a03, b2_lo, b2_hi, b3_lo, b3_hi);
      }
    }
  }
  if (k_half == 1u && has_r0) {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      dn_parts[sub_tn][fm][fn + j] = D0[j];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (k_half == 0u && has_r0 && tile_n * 16u + fn < h) {
    const float sc = tg_scores[fm];
    const uint assign = tg_assign[fm];
    const float4 p1(
        dn_parts[sub_tn][fm][fn + 0u],
        dn_parts[sub_tn][fm][fn + 1u],
        dn_parts[sub_tn][fm][fn + 2u],
        dn_parts[sub_tn][fm][fn + 3u]);
    const float4 sum = D0 + p1;
    *reinterpret_cast<device bfloat4 *>(expert_out + ulong(assign) * h + tile_n * 16u + fn) =
        bfloat4(
            bfloat(float(bfloat(sum.x)) * sc),
            bfloat(float(bfloat(sum.y)) * sc),
            bfloat(float(bfloat(sum.z)) * sc),
            bfloat(float(bfloat(sum.w)) * sc));
  }
}

template <uint MaxM>
static inline void q4_chained_dn_nax_bm16(
    device coherent(device) const float *mid_f32,
    device const uchar *routed_dc,
    device const uint *routed_dms,
    device bfloat *expert_out,
    const threadgroup half2 *lut2,
    const threadgroup uint *tg_assign,
    const threadgroup uint *tg_mid_slot,
    const threadgroup float *tg_scores,
    uint exp_id,
    uint cnt,
    uint dx,
    uint h,
    uint f,
    uint dn_padded_k,
    uint lane,
    uint sg,
    threadgroup float (&dn_parts)[4][MaxM][16]) {
  const uint qid = lane >> 2u;
  const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
  const uint q = (qid & 2u) | (lane & 1u);
  const uint fn = q * 4u;
  const uint sub_tn = sg & 3u;
  const uint k_half = sg >> 2u;
  const uint tile_n = dx * 4u + sub_tn;
  const ulong r_groups = ulong(dn_padded_k >> 6u);
  const ulong padded_h = ulong((h + 15u) & ~15u);
  const ulong tiles_h = padded_h >> 4u;
  const uint g0 = k_half * 4u;

  const bool has_r0 = (fm < cnt);
  const bool has_r1 = ((fm + 8u) < cnt);
  device coherent(device) const float *xf0 = has_r0
      ? (mid_f32 + ulong(tg_mid_slot[fm]) * f + ulong(g0) * 64ul + fn)
      : nullptr;
  device coherent(device) const float *xf1 = has_r1
      ? (mid_f32 + ulong(tg_mid_slot[fm + 8u]) * f + ulong(g0) * 64ul + fn)
      : nullptr;
  device const uchar *wc0 =
      routed_dc + ((ulong(exp_id) * tiles_h + ulong(tile_n)) * r_groups + ulong(g0)) * 512ul +
      ulong(fm) * 32ul + ulong(q) * 8ul;
  device const uint *ms0_p =
      routed_dms + (ulong(exp_id) * r_groups + ulong(g0)) * padded_h + ulong(tile_n) * 16ul + fm;

  vec<float, 8> D0(0.0f);
  if (tile_n * 16u < h) {
    #pragma clang loop unroll(disable)
    for (uint gg = 0u; gg < 4u; ++gg, xf0 += 64u, xf1 += 64u, wc0 += 512ul, ms0_p += padded_h) {
      const uint ms0 = ms0_p[0ul];
      const uint ms1 = ms0_p[8ul];
      const float ss0 = as_type<float>((ms0 & 0xFFFFu) << 16u);
      const float ss1 = as_type<float>((ms1 & 0xFFFFu) << 16u);
      const half4 uh0 = moe9_mivfp4_decode_u4_h4(ms0);
      const half4 uh1 = moe9_mivfp4_decode_u4_h4(ms1);
      const uint2 cw0 = *reinterpret_cast<device const uint2 *>(wc0 + 0ul);
      const uint2 cw1 = *reinterpret_cast<device const uint2 *>(wc0 + 256ul);
      {
        const bfloat4 b0_lo = moe9_zram_mivfp4_unpack4(cw0.x, ss0 * float(uh0.x), lut2);
        const bfloat4 b0_hi = moe9_zram_mivfp4_unpack4(cw1.x, ss1 * float(uh1.x), lut2);
        const bfloat4 b1_lo = moe9_zram_mivfp4_unpack4(cw0.x >> 16u, ss0 * float(uh0.y), lut2);
        const bfloat4 b1_hi = moe9_zram_mivfp4_unpack4(cw1.x >> 16u, ss1 * float(uh1.y), lut2);
        const bfloat4 a00 = has_r0 ? bfloat4(*reinterpret_cast<device coherent(device) const float4 *>(xf0 + 0u)) : bfloat4(0.0bf);
        const bfloat4 a01 = has_r0 ? bfloat4(*reinterpret_cast<device coherent(device) const float4 *>(xf0 + 16u)) : bfloat4(0.0bf);
        const bfloat4 a10 = has_r1 ? bfloat4(*reinterpret_cast<device coherent(device) const float4 *>(xf1 + 0u)) : bfloat4(0.0bf);
        const bfloat4 a11 = has_r1 ? bfloat4(*reinterpret_cast<device coherent(device) const float4 *>(xf1 + 16u)) : bfloat4(0.0bf);
        moe9_nax_mma_bm16_bf16<true>(D0, a00, a10, a01, a11, b0_lo, b0_hi, b1_lo, b1_hi);
      }
      simdgroup_barrier(mem_flags::mem_none);
      {
        const bfloat4 b2_lo = moe9_zram_mivfp4_unpack4(cw0.y, ss0 * float(uh0.z), lut2);
        const bfloat4 b2_hi = moe9_zram_mivfp4_unpack4(cw1.y, ss1 * float(uh1.z), lut2);
        const bfloat4 b3_lo = moe9_zram_mivfp4_unpack4(cw0.y >> 16u, ss0 * float(uh0.w), lut2);
        const bfloat4 b3_hi = moe9_zram_mivfp4_unpack4(cw1.y >> 16u, ss1 * float(uh1.w), lut2);
        const bfloat4 a02 = has_r0 ? bfloat4(*reinterpret_cast<device coherent(device) const float4 *>(xf0 + 32u)) : bfloat4(0.0bf);
        const bfloat4 a03 = has_r0 ? bfloat4(*reinterpret_cast<device coherent(device) const float4 *>(xf0 + 48u)) : bfloat4(0.0bf);
        const bfloat4 a12 = has_r1 ? bfloat4(*reinterpret_cast<device coherent(device) const float4 *>(xf1 + 32u)) : bfloat4(0.0bf);
        const bfloat4 a13 = has_r1 ? bfloat4(*reinterpret_cast<device coherent(device) const float4 *>(xf1 + 48u)) : bfloat4(0.0bf);
        moe9_nax_mma_bm16_bf16<true>(D0, a02, a12, a03, a13, b2_lo, b2_hi, b3_lo, b3_hi);
      }
    }
  }
  if (k_half == 1u) {
    if (has_r0) {
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        dn_parts[sub_tn][fm][fn + j] = D0[j];
      }
    }
    if (has_r1) {
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        dn_parts[sub_tn][fm + 8u][fn + j] = D0[4u + j];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (k_half == 0u && tile_n * 16u + fn < h) {
    if (has_r0) {
      const float sc0 = tg_scores[fm];
      const uint assign0 = tg_assign[fm];
      *reinterpret_cast<device bfloat4 *>(expert_out + ulong(assign0) * h + tile_n * 16u + fn) =
          bfloat4(
              bfloat(float(bfloat(D0[0] + dn_parts[sub_tn][fm][fn + 0u])) * sc0),
              bfloat(float(bfloat(D0[1] + dn_parts[sub_tn][fm][fn + 1u])) * sc0),
              bfloat(float(bfloat(D0[2] + dn_parts[sub_tn][fm][fn + 2u])) * sc0),
              bfloat(float(bfloat(D0[3] + dn_parts[sub_tn][fm][fn + 3u])) * sc0));
    }
    if (has_r1) {
      const float sc1 = tg_scores[fm + 8u];
      const uint assign1 = tg_assign[fm + 8u];
      *reinterpret_cast<device bfloat4 *>(expert_out + ulong(assign1) * h + tile_n * 16u + fn) =
          bfloat4(
              bfloat(float(bfloat(D0[4] + dn_parts[sub_tn][fm + 8u][fn + 0u])) * sc1),
              bfloat(float(bfloat(D0[5] + dn_parts[sub_tn][fm + 8u][fn + 1u])) * sc1),
              bfloat(float(bfloat(D0[6] + dn_parts[sub_tn][fm + 8u][fn + 2u])) * sc1),
              bfloat(float(bfloat(D0[7] + dn_parts[sub_tn][fm + 8u][fn + 3u])) * sc1));
    }
  }
}

template <uint MaxM>
struct Moe9ChainedTgScratch {
  half2 lut2[256];
  uint tg_rows[MaxM];
  uint tg_assign[MaxM];
  uint tg_mid_slot[MaxM];
  float tg_scores[MaxM];
  uint tg_flag;
  uint tg_marks[32];
  union {
    bfloat gate_y[MaxM][64];
    float dn_parts[4][MaxM][16];
  } scratch;
};

template <bool AllowBm16>
static inline void moe9_mivfp4_gauss_q4_routed_chained_impl(
    device const bfloat *norm,
    device const bfloat *route_scores,
    device const uchar *routed_gc,
    device const uint *routed_gms,
    device const uchar *routed_dc,
    device const uint *routed_dms,
    device coherent(device) float *mid_f32,
    device bfloat *expert_out,
    device atomic_uint *sync_buf,
    constant Moe9GemmBtParams &p,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg,
    threadgroup Moe9ChainedTgScratch<AllowBm16 ? 16u : 8u> &tg_s) {
  constexpr uint kMaxM = AllowBm16 ? 16u : 8u;
  const uint rows = min(p.rows, kMaxM);
  const uint max_tiles = min(rows * 8u, 256u);
  const uint gu_tgs = max_tiles * 8u;
  const bool is_gu = (tg.x < gu_tgs);
  const uint y = is_gu ? (tg.x >> 3u) : ((tg.x - gu_tgs) >> 5u);
  const uint live = atomic_load_explicit(&sync_buf[0], memory_order_relaxed);
  if (y >= live) {
    return;
  }

  const uint desc = atomic_load_explicit(&sync_buf[4u + y], memory_order_relaxed);
  const uint exp_id = desc & 0xFFu;
  const uint first_row = (desc >> 8u) & 0xFFu;
  const uint cnt = min((desc >> 16u) & 0xFFu, kMaxM);
  if (cnt == 0u) {
    return;
  }

  tg_s.lut2[tid] = moe9_lut2_entry<1u>(tid);
  if (tid == 0u) {
    tg_s.tg_flag = 0u;
  }
  if (tid < cnt) {
    const uint a = atomic_load_explicit(&sync_buf[132u + first_row + tid], memory_order_relaxed);
    const uint r = a >> 3u;
    const uint sl = a & 7u;
    tg_s.tg_assign[tid] = a;
    tg_s.tg_rows[tid] = r;
    tg_s.tg_mid_slot[tid] = r * 9u + sl;
    tg_s.tg_scores[tid] = float(route_scores[a]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint dx_start = 0u;
  uint dx_end = 0u;
  bool check_marks = false;

  if (is_gu) {
    const uint fg = tg.x & 7u;
    if (cnt == 1u) {
      q4_chained_gu_col1(
          norm, mid_f32, routed_gc, routed_gms, tg_s.lut2,
          exp_id, tg_s.tg_rows[0], tg_s.tg_mid_slot[0], fg,
          p.h, p.f, p.routed_padded_k, p.flags, tid, lane, sg, tg_s.scratch.gate_y[0]);
    } else if (!AllowBm16 || cnt <= 8u) {
      q4_chained_gu_nax_bm8<kMaxM>(
          norm, mid_f32, routed_gc, routed_gms, tg_s.lut2,
          tg_s.tg_rows, tg_s.tg_mid_slot, exp_id, cnt, fg,
          p.h, p.f, p.routed_padded_k, p.flags, lane, sg, tg_s.scratch.gate_y);
    } else {
      q4_chained_gu_nax_bm16<kMaxM>(
          norm, mid_f32, routed_gc, routed_gms, tg_s.lut2,
          tg_s.tg_rows, tg_s.tg_mid_slot, exp_id, cnt, fg,
          p.h, p.f, p.routed_padded_k, p.flags, lane, sg, tg_s.scratch.gate_y);
    }

    threadgroup_barrier(mem_flags::mem_device);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (tid == 0u) {
      const uint prev = atomic_fetch_add_explicit(
          &sync_buf[260u + y * 33u], 1u, memory_order_relaxed);
      tg_s.tg_flag = (prev + 1u == 8u) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_s.tg_flag == 0u) {
      return;
    }
    if (tid < 32u) {
      tg_s.tg_marks[tid] = atomic_exchange_explicit(
          &sync_buf[260u + y * 33u + 1u + tid], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    dx_start = 0u;
    dx_end = 32u;
    check_marks = true;
  } else {
    const uint dx = (tg.x - gu_tgs) & 31u;
    const uint polls = p.shared_tiled;
    if (tid == 0u) {
      bool ready = false;
      device atomic_uint *mark = &sync_buf[260u + y * 33u + 1u + dx];
      for (uint poll = 0u; poll < polls && !ready; ++poll) {
        ready = (atomic_load_explicit(mark, memory_order_relaxed) == 1u);
      }
      const bool take = ready || (atomic_exchange_explicit(mark, 2u, memory_order_relaxed) == 1u);
      tg_s.tg_flag = take ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_s.tg_flag == 0u) {
      return;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    dx_start = dx;
    dx_end = dx + 1u;
    check_marks = false;
  }

  for (uint dx = dx_start; dx < dx_end; ++dx) {
    if (check_marks && tg_s.tg_marks[dx] != 2u) {
      continue;
    }
    if (cnt == 1u) {
      q4_chained_dn_col1(
          mid_f32, routed_dc, routed_dms, expert_out, tg_s.lut2,
          exp_id, tg_s.tg_assign[0], tg_s.tg_mid_slot[0], tg_s.tg_scores[0],
          dx, p.h, p.f, p.shared_padded_k, lane, sg);
    } else if (!AllowBm16 || cnt <= 8u) {
      q4_chained_dn_nax_bm8<kMaxM>(
          mid_f32, routed_dc, routed_dms, expert_out, tg_s.lut2,
          tg_s.tg_assign, tg_s.tg_mid_slot, tg_s.tg_scores,
          exp_id, cnt, dx, p.h, p.f, p.shared_padded_k, lane, sg, tg_s.scratch.dn_parts);
    } else {
      q4_chained_dn_nax_bm16<kMaxM>(
          mid_f32, routed_dc, routed_dms, expert_out, tg_s.lut2,
          tg_s.tg_assign, tg_s.tg_mid_slot, tg_s.tg_scores,
          exp_id, cnt, dx, p.h, p.f, p.shared_padded_k, lane, sg, tg_s.scratch.dn_parts);
    }
    if (check_marks) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_moe9_mivfp4_gauss_q4_routed_chained_m8_bt(
    device const bfloat *norm [[buffer(0)]],
    device const bfloat *route_scores [[buffer(1)]],
    device const uchar *routed_gc [[buffer(2)]],
    device const uint *routed_gms [[buffer(3)]],
    device const uchar *routed_dc [[buffer(4)]],
    device const uint *routed_dms [[buffer(5)]],
    device coherent(device) float *mid_f32 [[buffer(6)]],
    device bfloat *expert_out [[buffer(7)]],
    device atomic_uint *sync_buf [[buffer(8)]],
    constant Moe9GemmBtParams &p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup Moe9ChainedTgScratch<8u> tg_s;
  moe9_mivfp4_gauss_q4_routed_chained_impl<false>(
      norm, route_scores, routed_gc, routed_gms, routed_dc, routed_dms,
      mid_f32, expert_out, sync_buf, p, tid, lane, sg, tg, tg_s);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_moe9_mivfp4_gauss_q4_routed_chained_m16_bt(
    device const bfloat *norm [[buffer(0)]],
    device const bfloat *route_scores [[buffer(1)]],
    device const uchar *routed_gc [[buffer(2)]],
    device const uint *routed_gms [[buffer(3)]],
    device const uchar *routed_dc [[buffer(4)]],
    device const uint *routed_dms [[buffer(5)]],
    device coherent(device) float *mid_f32 [[buffer(6)]],
    device bfloat *expert_out [[buffer(7)]],
    device atomic_uint *sync_buf [[buffer(8)]],
    constant Moe9GemmBtParams &p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup Moe9ChainedTgScratch<16u> tg_s;
  moe9_mivfp4_gauss_q4_routed_chained_impl<true>(
      norm, route_scores, routed_gc, routed_gms, routed_dc, routed_dms,
      mid_f32, expert_out, sync_buf, p, tid, lane, sg, tg, tg_s);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_moe9_q4_combine8_add_delta_bt(
    device const bfloat *expert_out [[buffer(0)]],
    device bfloat *delta_inout [[buffer(1)]],
    constant Moe9GemmBtParams &p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint b = tg.y;
  const uint col = (tg.x * 128u + tid) * 2u;
  if (b >= p.rows || col + 1u >= p.h) {
    return;
  }
  float r0 = 0.0f;
  float r1 = 0.0f;
  const ulong base_row = ulong(b) * 8ul;
  #pragma clang loop unroll(full)
  for (uint sl = 0u; sl < 8u; ++sl) {
    const bfloat2 v = *reinterpret_cast<device const bfloat2 *>(
        expert_out + (base_row + sl) * p.h + col);
    r0 += float(v.x);
    r1 += float(v.y);
  }
  device bfloat2 *dst = reinterpret_cast<device bfloat2 *>(
      delta_inout + ulong(b) * p.h + col);
  const bfloat2 cur = *dst;
  *dst = bfloat2(
      bfloat(float(bfloat(r0)) + float(cur.x)),
      bfloat(float(bfloat(r1)) + float(cur.y)));
}

// ============================================================================
// [MODEL:Qwen3.8-Flash-Next] Stage 2 MoE v4 Suite (h=2560, f=640, E=512, top_k=10):
// - T=1 (3-dispatch MoE):
//     1. omlx_m5_moe9_router_qwen4_q8_pretiled_gemv_{s1,s2}_bt (parameterized E=512, lock-free)
//     2. omlx_m5_moe11_mivfp4_gauss_q4_u11_topk_swiglu_fwht_t512_bt (in-kernel E=512 top-10 + SwiGLU + FWHT-64 -> mid_f32)
//     3. omlx_m5_moe11_mivfp4_gauss_q4_down_v4_par11_{miv,q8}_r8 (<=48 GPR, 11 parallel SGs, 320 TGs = 4x80c, 10 K-groups)
// - M=2..8 (Apple10 NAX Wave-1 + hidden 1x-read shared_down + 4-way MLP routed_down_add):
//     1. Wave 1: NAX hybrid_concat4_bm8(shared_gate, shared_up, router, sgate)
//     2. Wave 1.5 (co-dispatched, 0 barrier): route_e512_only_bt + shared_swiglu_fwht_from_gu_bt
//     3. Wave 2 (co-dispatched, 0 barrier): shared_down_bm8_f32_{miv,q8}_f640 (1x read) +
//        routed_notopk_swiglu_fwht_t128_a4_k10_bt (zero redundant top-k, 10 FWHT blocks)
//     4. Wave 3: routed_down_v4_add_r4_mlp4_s4_k10_bt (4-way preloaded DRAM MLP, 10 K-groups)
// All kernels <= 60 GPR (par11 & shared_down <= 48 GPR), 0 B spill, 0-ULP row-exact across T=1..8.
// ============================================================================

inline void moe11_qwen4_route_e512_to_tg(
    device const bfloat *logits_row,
    threadgroup uint *tg_exp,
    threadgroup float *tg_score,
    device uint *route_ids_row,
    device bfloat *route_scores_row,
    uint norm_topk_prob,
    bool write_global,
    uint lane) {
  // 3-pass over L1 logits_row saves 16 GPRs vs float values[16] while staying
  // 0-ULP identical to qwen4_route_row (miv/kernels/qwen4_hc_ple.metal:956).
  float hi = -INFINITY;
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 16u; ++j) {
    hi = max(hi, float(logits_row[j * 32u + lane]));
  }
  hi = simd_max(hi);
  float total = 0.0f;
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 16u; ++j) {
    total += exp(float(logits_row[j * 32u + lane]) - hi);
  }
  total = simd_sum(total);
  uint4 pk0 = uint4(0u), pk1 = uint4(0u), pk2 = uint4(0u), pk3 = uint4(0u);
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 16u; ++j) {
    const uint id = j * 32u + lane;
    const float p_f = exp(float(logits_row[id]) - hi);
    const uint bf = uint(as_type<ushort>(bfloat(p_f / total)));
    const uint pv = (bf << 16u) | (id + 1u);
    if (j == 0u) pk0.x = pv;
    else if (j == 1u) pk0.y = pv;
    else if (j == 2u) pk0.z = pv;
    else if (j == 3u) pk0.w = pv;
    else if (j == 4u) pk1.x = pv;
    else if (j == 5u) pk1.y = pv;
    else if (j == 6u) pk1.z = pv;
    else if (j == 7u) pk1.w = pv;
    else if (j == 8u) pk2.x = pv;
    else if (j == 9u) pk2.y = pv;
    else if (j == 10u) pk2.z = pv;
    else if (j == 11u) pk2.w = pv;
    else if (j == 12u) pk3.x = pv;
    else if (j == 13u) pk3.y = pv;
    else if (j == 14u) pk3.z = pv;
    else pk3.w = pv;
  }
  float den = 0.0f;
  #pragma clang loop unroll(disable)
  for (uint k = 0u; k < 10u; ++k) {
    const uint4 m = max(max(pk0, pk1), max(pk2, pk3));
    const uint win = simd_max(max(max(m.x, m.y), max(m.z, m.w)));
    const uint id = (win & 65535u) - 1u;
    if ((id & 31u) == lane) {
      const uint s = id >> 5u;
      if (s == 0u) pk0.x = 0u;
      else if (s == 1u) pk0.y = 0u;
      else if (s == 2u) pk0.z = 0u;
      else if (s == 3u) pk0.w = 0u;
      else if (s == 4u) pk1.x = 0u;
      else if (s == 5u) pk1.y = 0u;
      else if (s == 6u) pk1.z = 0u;
      else if (s == 7u) pk1.w = 0u;
      else if (s == 8u) pk2.x = 0u;
      else if (s == 9u) pk2.y = 0u;
      else if (s == 10u) pk2.z = 0u;
      else if (s == 11u) pk2.w = 0u;
      else if (s == 12u) pk3.x = 0u;
      else if (s == 13u) pk3.y = 0u;
      else if (s == 14u) pk3.z = 0u;
      else pk3.w = 0u;
    }
    const bfloat sel_bf = as_type<bfloat>(ushort(win >> 16u));
    den += float(sel_bf);
    if (lane == 0u) {
      const uint dest = 9u - k;
      tg_exp[dest] = id;
      tg_score[dest] = float(sel_bf);
    }
  }
  if (lane == 0u) {
    if (norm_topk_prob != 0u) {
      const float den_bf = float(bfloat(den));
      #pragma clang loop unroll(disable)
      for (uint k = 0u; k < 10u; ++k) {
        tg_score[k] = float(bfloat(tg_score[k] / den_bf));
      }
    }
    if (write_global) {
      #pragma clang loop unroll(disable)
      for (uint k = 0u; k < 10u; ++k) {
        route_ids_row[k] = tg_exp[k];
        route_scores_row[k] = bfloat(tg_score[k]);
      }
    }
  }
}

// Unified 11-expert 512-thread (16 SGs x 4 rows = 64 rows = 1 full FWHT-64 block)
// in-kernel 512-expert top-10 + SwiGLU + FWHT-64 -> mid_f32 (0 device atomics, 1,360 B SRAM).
[[max_total_threads_per_threadgroup(512)]]
kernel void omlx_m5_moe11_mivfp4_gauss_q4_u11_topk_swiglu_fwht_t512_bt(
    device const bfloat *norm [[buffer(0)]],
    device const bfloat *router_logits [[buffer(1)]],
    device uint *route_ids_out [[buffer(2)]],
    device bfloat *route_scores_out [[buffer(3)]],
    device const uchar *routed_gc [[buffer(4)]],
    device const uint *routed_gms [[buffer(5)]],
    device const uchar *shared_gc [[buffer(6)]],
    device const uint *shared_gms [[buffer(7)]],
    device const uchar *shared_uc [[buffer(8)]],
    device const uint *shared_ums [[buffer(9)]],
    device float *mid_f32 [[buffer(10)]],
    constant Moe9GemmBtParams &p [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup half2 lut2[256];
  threadgroup float4 tg_mid4[16];
  threadgroup uint tg_exp[10];
  threadgroup float tg_score[10];
  const uint b = tg.y / 11u;
  const uint slot = tg.y - b * 11u;
  const uint tg_row0 = tg.x * 64u;
  if (b >= p.rows || tg_row0 >= p.f) {
    return;
  }
  if (sg == 0u) {
    if (slot < 10u) {
      moe11_qwen4_route_e512_to_tg(
          router_logits + ulong(b) * 512ul, tg_exp, tg_score,
          route_ids_out + ulong(b) * 10ul, route_scores_out + ulong(b) * 10ul,
          p.flags & 1u, (tg.x == 0u && slot == 0u), lane);
    }
  } else if (tid - 32u < 256u) {
    const uint idx = tid - 32u;
    lut2[idx] = moe9_lut2_entry<1u>(idx);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint row_sg = tg_row0 + sg * 4u;
  const uint tile_n = row_sg >> 4u;
  const uint rn0 = row_sg & 15u;
  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  const uint groups = p.h >> 6u;
  const uint padded_f = (p.f + 15u) & ~15u;
  device const bfloat *x_row = norm + ulong(b) * p.h;

  float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  if (slot < 10u) {
    const uint exp_id = tg_exp[slot];
    const uint r_groups = p.routed_padded_k >> 6u;
    const uint tiles_f = padded_f >> 4u;
    const ulong tile_base =
        (ulong(exp_id) * ulong(tiles_f) + ulong(tile_n)) * ulong(r_groups);
    const ulong exp_ms_base = ulong(exp_id) * ulong(r_groups);
    const ulong n_r4 = ulong(padded_f >> 2u);
    const ulong r4_sg = ulong(row_sg >> 2u);
    device const uchar *gc_base = routed_gc + tile_base * 1024ul + ulong(rn0) * 32ul;
    device const uint *ms_base = routed_gms + (exp_ms_base * n_r4 + r4_sg) * 8ul;
    const uint ms_g_stride = padded_f << 1u;
    for (uint cur_g = g_sub; cur_g < groups; cur_g += 8u) {
      device const bfloat4 *xb4 =
          reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
      const bfloat4 b0 = xb4[0u + k_l];
      const bfloat4 b1 = xb4[4u + k_l];
      const bfloat4 b2 = xb4[8u + k_l];
      const bfloat4 b3 = xb4[12u + k_l];
      device const uchar *gc_t = gc_base + ulong(cur_g) * 1024ul;
      device const uint *ms_t = ms_base + ulong(cur_g) * ulong(ms_g_stride);
      #pragma clang loop unroll(disable)
      for (uint r = 0u; r < 4u; ++r) {
        const uint gp = ms_t[r];
        ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                    moe9_mivfp4_dot16_bf4_lut_pi64(gc_t + ulong(r) * 32ul, k_l, gp, b0, b1, b2, b3, lut2), ag[r]);
        const uint up = ms_t[4u + r];
        au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                    moe9_mivfp4_dot16_bf4_lut_pi64(gc_t + 512ul + ulong(r) * 32ul, k_l, up, b0, b1, b2, b3, lut2), au[r]);
      }
    }
  } else {
    const uint s_groups = p.shared_padded_k >> 6u;
    const ulong tile_base = ulong(tile_n) * ulong(s_groups);
    device const uchar *gc_base = shared_gc + tile_base * 512ul + ulong(rn0) * 32ul;
    device const uchar *uc_base = shared_uc + tile_base * 512ul + ulong(rn0) * 32ul;
    device const uint *gms_base = shared_gms + ulong(row_sg);
    device const uint *ums_base = shared_ums + ulong(row_sg);
    for (uint cur_g = g_sub; cur_g < groups; cur_g += 8u) {
      device const bfloat4 *xb4 =
          reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
      const bfloat4 b0 = xb4[0u + k_l];
      const bfloat4 b1 = xb4[4u + k_l];
      const bfloat4 b2 = xb4[8u + k_l];
      const bfloat4 b3 = xb4[12u + k_l];
      const ulong c_off = ulong(cur_g) * 512ul;
      const ulong ms_off = ulong(cur_g) * ulong(padded_f);
      #pragma clang loop unroll(disable)
      for (uint r = 0u; r < 4u; ++r) {
        const uint gp = gms_base[ms_off + r];
        ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                    moe9_mivfp4_dot16_bf4_lut_pi64(gc_base + c_off + ulong(r) * 32ul, k_l, gp, b0, b1, b2, b3, lut2), ag[r]);
        const uint up = ums_base[ms_off + r];
        au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                    moe9_mivfp4_dot16_bf4_lut_pi64(uc_base + c_off + ulong(r) * 32ul, k_l, up, b0, b1, b2, b3, lut2), au[r]);
      }
    }
  }

  float4 out4;
  out4.x = float(bfloat(nax_silu_f32(float(bfloat(simd_sum(ag[0])))) * float(bfloat(simd_sum(au[0])))));
  out4.y = float(bfloat(nax_silu_f32(float(bfloat(simd_sum(ag[1])))) * float(bfloat(simd_sum(au[1])))));
  out4.z = float(bfloat(nax_silu_f32(float(bfloat(simd_sum(ag[2])))) * float(bfloat(simd_sum(au[2])))));
  out4.w = float(bfloat(nax_silu_f32(float(bfloat(simd_sum(ag[3])))) * float(bfloat(simd_sum(au[3])))));
  if (lane == 0u) {
    tg_mid4[sg] = out4;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const bool do_fwht =
        (slot < 10u) ? ((p.flags & 4u) != 0u) : ((p.flags & 8u) != 0u);
    const uint k4 = lane & 3u;
    float4 x0 = tg_mid4[0u + k4];
    float4 x1 = tg_mid4[4u + k4];
    float4 x2 = tg_mid4[8u + k4];
    float4 x3 = tg_mid4[12u + k4];
    if (do_fwht) {
      omlx_m5_fwht64_sub4_pi64_noscale(x0, x1, x2, x3, lane);
      x0 *= 0.125f;
      x1 *= 0.125f;
      x2 *= 0.125f;
      x3 *= 0.125f;
    }
    if (lane < 4u) {
      device float4 *dst4 = reinterpret_cast<device float4 *>(
          mid_f32 + ulong(b * 11u + slot) * p.f + ulong(tg_row0));
      dst4[0u + lane] = x0;
      dst4[4u + lane] = x1;
      dst4[8u + lane] = x2;
      dst4[12u + lane] = x3;
    }
  }
}

// 11-SG parallel-expert zero-FWHT down_v4 (352 thr/TG: SG 0..9 = routed 0..9, SG 10 = shared 10).
// r8: 320 TGs = 4.0 x 80c (47 GPR, 1,376 B SRAM); r4: 640 TGs = 8.0 x 80c (<=48 GPR, 1,200 B SRAM).
template <uint SharedMode, uint ROWS_TG>
__attribute__((always_inline)) inline void moe11_q4_down_v4_par11_impl(
    device const float *mid_f32,
    device const uint *route_ids,
    device const bfloat *route_scores,
    device const bfloat *shared_gate_buf,
    device const bfloat *norm_or_residual,
    device const uchar *routed_dc,
    device const uint *routed_dms,
    device const uchar *shared_dc,
    device const uint *shared_dms,
    device bfloat *out_buf,
    threadgroup half2 (&lut2)[256],
    threadgroup float (&tg_out)[11][ROWS_TG],
    constant Moe9GemmBtParams &p,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  static_assert(ROWS_TG == 4u || ROWS_TG == 8u, "ROWS_TG must be 4 or 8");
  const uint b = tg.y;
  const uint row_base = tg.x * ROWS_TG;
  if (b >= p.rows || row_base >= p.h) {
    return;
  }
  if (tid < 256u) {
    lut2[tid] = moe9_lut2_entry<1u>(tid);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint tile_n = row_base >> 4u;
  const uint rn0 = row_base & 15u;
  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  const uint padded_h_u = (p.h + 15u) & ~15u;

  if (sg < 10u) {
    const uint r_idx = b * 10u + sg;
    const uint exp_id = route_ids[r_idx];
    const float sc = float(route_scores[r_idx]);
    if (exp_id < p.num_experts && sc != 0.0f) {
      const uint r_groups = p.routed_padded_k >> 6u;
      const uint tiles_h = padded_h_u >> 4u;
      {
        device const float4 *xf4 = reinterpret_cast<device const float4 *>(
            mid_f32 + ulong(b * 11u + sg) * 640ul + ulong(g_sub) * 64ul);
        const float4 x0 = xf4[0u + k_l];
        const float4 x1 = xf4[4u + k_l];
        const float4 x2 = xf4[8u + k_l];
        const float4 x3 = xf4[12u + k_l];
        const uint idx = (exp_id * tiles_h + tile_n) * r_groups + g_sub;
        const uint ms_off = (exp_id * r_groups + g_sub) * padded_h_u + row_base;
        device const uchar *dc_t = routed_dc + ulong(idx) * 512ul + ulong(rn0) * 32ul;
        device const uint *dms_p = routed_dms + ms_off;
        #pragma clang loop unroll(disable)
        for (uint r = 0u; r < ROWS_TG; ++r) {
          const uint ms = dms_p[r];
          const float a0 = as_type<float>((ms & 0xFFFFu) << 16u) *
              moe9_mivfp4_dot16_f32_lut_pi64(dc_t + ulong(r) * 32ul, k_l, ms, x0, x1, x2, x3, lut2);
          const float v0 = simd_sum(a0);
          if (lane == 0u) {
            tg_out[sg][r] = v0;
          }
        }
      }
      {
        float4 x0 = float4(0.0f), x1 = float4(0.0f), x2 = float4(0.0f), x3 = float4(0.0f);
        device const uchar *dc_t = nullptr;
        device const uint *dms_p = nullptr;
        if (g_sub < 2u) {
          const uint cur_g1 = g_sub + 8u;
          device const float4 *xf4 = reinterpret_cast<device const float4 *>(
              mid_f32 + ulong(b * 11u + sg) * 640ul + ulong(cur_g1) * 64ul);
          x0 = xf4[0u + k_l];
          x1 = xf4[4u + k_l];
          x2 = xf4[8u + k_l];
          x3 = xf4[12u + k_l];
          const uint idx = (exp_id * tiles_h + tile_n) * r_groups + cur_g1;
          const uint ms_off = (exp_id * r_groups + cur_g1) * padded_h_u + row_base;
          dc_t = routed_dc + ulong(idx) * 512ul + ulong(rn0) * 32ul;
          dms_p = routed_dms + ms_off;
        }
        #pragma clang loop unroll(disable)
        for (uint r = 0u; r < ROWS_TG; ++r) {
          float a1 = 0.0f;
          if (g_sub < 2u) {
            const uint ms = dms_p[r];
            a1 = as_type<float>((ms & 0xFFFFu) << 16u) *
                moe9_mivfp4_dot16_f32_lut_pi64(dc_t + ulong(r) * 32ul, k_l, ms, x0, x1, x2, x3, lut2);
          }
          const float v1 = simd_sum(a1);
          if (lane == 0u) {
            const float v = tg_out[sg][r] + v1;
            tg_out[sg][r] = float(bfloat(float(bfloat(v)) * sc));
          }
        }
      }
    } else if (lane == 0u) {
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < ROWS_TG; ++r) {
        tg_out[sg][r] = 0.0f;
      }
    }
  } else {
    const uint s_groups = p.shared_padded_k >> 6u;
    if constexpr (SharedMode == 1u) {
      {
        device const float4 *xf4 = reinterpret_cast<device const float4 *>(
            mid_f32 + ulong(b * 11u + 10u) * 640ul + ulong(g_sub) * 64ul);
        const float4 x0 = xf4[0u + k_l];
        const float4 x1 = xf4[4u + k_l];
        const float4 x2 = xf4[8u + k_l];
        const float4 x3 = xf4[12u + k_l];
        const uint s_idx = tile_n * s_groups + g_sub;
        const uint s_ms_off = g_sub * padded_h_u + row_base;
        device const uchar *sdc_t = shared_dc + ulong(s_idx) * 512ul + ulong(rn0) * 32ul;
        device const uint *sdms_p = shared_dms + s_ms_off;
        #pragma clang loop unroll(disable)
        for (uint r = 0u; r < ROWS_TG; ++r) {
          const uint ms = sdms_p[r];
          const float a0 = as_type<float>((ms & 0xFFFFu) << 16u) *
              moe9_mivfp4_dot16_f32_lut_pi64(sdc_t + ulong(r) * 32ul, k_l, ms, x0, x1, x2, x3, lut2);
          const float v0 = simd_sum(a0);
          if (lane == 0u) {
            tg_out[10][r] = v0;
          }
        }
      }
      {
        float4 x0 = float4(0.0f), x1 = float4(0.0f), x2 = float4(0.0f), x3 = float4(0.0f);
        device const uchar *sdc_t = nullptr;
        device const uint *sdms_p = nullptr;
        if (g_sub < 2u) {
          const uint cur_g1 = g_sub + 8u;
          device const float4 *xf4 = reinterpret_cast<device const float4 *>(
              mid_f32 + ulong(b * 11u + 10u) * 640ul + ulong(cur_g1) * 64ul);
          x0 = xf4[0u + k_l];
          x1 = xf4[4u + k_l];
          x2 = xf4[8u + k_l];
          x3 = xf4[12u + k_l];
          const uint s_idx = tile_n * s_groups + cur_g1;
          const uint s_ms_off = cur_g1 * padded_h_u + row_base;
          sdc_t = shared_dc + ulong(s_idx) * 512ul + ulong(rn0) * 32ul;
          sdms_p = shared_dms + s_ms_off;
        }
        #pragma clang loop unroll(disable)
        for (uint r = 0u; r < ROWS_TG; ++r) {
          float a1 = 0.0f;
          if (g_sub < 2u) {
            const uint ms = sdms_p[r];
            a1 = as_type<float>((ms & 0xFFFFu) << 16u) *
                moe9_mivfp4_dot16_f32_lut_pi64(sdc_t + ulong(r) * 32ul, k_l, ms, x0, x1, x2, x3, lut2);
          }
          const float v1 = simd_sum(a1);
          if (lane == 0u) {
            tg_out[10][r] = float(bfloat(tg_out[10][r] + v1));
          }
        }
      }
    } else {
      {
        device const float4 *xf4 = reinterpret_cast<device const float4 *>(
            mid_f32 + ulong(b * 11u + 10u) * 640ul + ulong(g_sub) * 64ul);
        const float4 x0 = xf4[0u + k_l];
        const float4 x1 = xf4[4u + k_l];
        const float4 x2 = xf4[8u + k_l];
        const float4 x3 = xf4[12u + k_l];
        const float4 xs = (x0 + x1) + (x2 + x3);
        const float lsum16 = (xs.x + xs.y) + (xs.z + xs.w);
        const uint s_idx = tile_n * s_groups + g_sub;
        const uint s_ms_off = g_sub * padded_h_u + row_base;
        device const uchar *sdc_t = shared_dc + ulong(s_idx) * 1024ul + ulong(rn0) * 64ul;
        device const uint *sb_p = shared_dms + s_ms_off;
        #pragma clang loop unroll(disable)
        for (uint r = 0u; r < ROWS_TG; ++r) {
          const float a0 = moe9_q8_dot16_f32_pi64(
              sdc_t + ulong(r) * 64ul, k_l, sb_p[r], x0, x1, x2, x3, lsum16, 0.0f);
          const float v0 = simd_sum(a0);
          if (lane == 0u) {
            tg_out[10][r] = v0;
          }
        }
      }
      {
        float4 x0 = float4(0.0f), x1 = float4(0.0f), x2 = float4(0.0f), x3 = float4(0.0f);
        float lsum16 = 0.0f;
        device const uchar *sdc_t = nullptr;
        device const uint *sb_p = nullptr;
        if (g_sub < 2u) {
          const uint cur_g1 = g_sub + 8u;
          device const float4 *xf4 = reinterpret_cast<device const float4 *>(
              mid_f32 + ulong(b * 11u + 10u) * 640ul + ulong(cur_g1) * 64ul);
          x0 = xf4[0u + k_l];
          x1 = xf4[4u + k_l];
          x2 = xf4[8u + k_l];
          x3 = xf4[12u + k_l];
          const float4 xs = (x0 + x1) + (x2 + x3);
          lsum16 = (xs.x + xs.y) + (xs.z + xs.w);
          const uint s_idx = tile_n * s_groups + cur_g1;
          const uint s_ms_off = cur_g1 * padded_h_u + row_base;
          sdc_t = shared_dc + ulong(s_idx) * 1024ul + ulong(rn0) * 64ul;
          sb_p = shared_dms + s_ms_off;
        }
        #pragma clang loop unroll(disable)
        for (uint r = 0u; r < ROWS_TG; ++r) {
          float a1 = 0.0f;
          if (g_sub < 2u) {
            a1 = moe9_q8_dot16_f32_pi64(
                sdc_t + ulong(r) * 64ul, k_l, sb_p[r], x0, x1, x2, x3, lsum16, 0.0f);
          }
          const float v1 = simd_sum(a1);
          if (lane == 0u) {
            tg_out[10][r] = float(bfloat(tg_out[10][r] + v1));
          }
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < ROWS_TG && row_base + tid < p.h) {
    float routed_sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 10u; ++s) {
      routed_sum += tg_out[s][tid];
    }
    const float sh_sc = float(bfloat(1.0f / (1.0f + exp(-float(shared_gate_buf[b])))));
    const float d_r = float(bfloat(routed_sum)) + float(bfloat(sh_sc * tg_out[10][tid]));
    const ulong row_off = ulong(b) * p.h + row_base + tid;
    out_buf[row_off] = ((p.flags & 2u) != 0u)
        ? bfloat(float(norm_or_residual[row_off]) + d_r)
        : bfloat(d_r);
  }
}

[[max_total_threads_per_threadgroup(352)]]
kernel void omlx_m5_moe11_mivfp4_gauss_q4_down_v4_par11_miv_r8(
    device const float *mid_f32 [[buffer(0)]],
    device const uint *route_ids [[buffer(1)]],
    device const bfloat *route_scores [[buffer(2)]],
    device const bfloat *shared_gate_buf [[buffer(3)]],
    device const bfloat *norm_or_residual [[buffer(4)]],
    device const uchar *routed_dc [[buffer(5)]],
    device const uint *routed_dms [[buffer(6)]],
    device const uchar *shared_dc [[buffer(7)]],
    device const uint *shared_dms [[buffer(8)]],
    device bfloat *delta_out [[buffer(9)]],
    constant Moe9GemmBtParams &p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup half2 lut2[256];
  threadgroup float tg_out[11][8];
  moe11_q4_down_v4_par11_impl<1u, 8u>(
      mid_f32, route_ids, route_scores, shared_gate_buf, norm_or_residual,
      routed_dc, routed_dms, shared_dc, shared_dms, delta_out,
      lut2, tg_out, p, tid, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(352)]]
kernel void omlx_m5_moe11_mivfp4_gauss_q4_down_v4_par11_q8_r8(
    device const float *mid_f32 [[buffer(0)]],
    device const uint *route_ids [[buffer(1)]],
    device const bfloat *route_scores [[buffer(2)]],
    device const bfloat *shared_gate_buf [[buffer(3)]],
    device const bfloat *norm_or_residual [[buffer(4)]],
    device const uchar *routed_dc [[buffer(5)]],
    device const uint *routed_dms [[buffer(6)]],
    device const uchar *shared_dc [[buffer(7)]],
    device const uint *shared_dms [[buffer(8)]],
    device bfloat *delta_out [[buffer(9)]],
    constant Moe9GemmBtParams &p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup half2 lut2[256];
  threadgroup float tg_out[11][8];
  moe11_q4_down_v4_par11_impl<3u, 8u>(
      mid_f32, route_ids, route_scores, shared_gate_buf, norm_or_residual,
      routed_dc, routed_dms, shared_dc, shared_dms, delta_out,
      lut2, tg_out, p, tid, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(352)]]
kernel void omlx_m5_moe11_mivfp4_gauss_q4_down_v4_par11_miv_r4(
    device const float *mid_f32 [[buffer(0)]],
    device const uint *route_ids [[buffer(1)]],
    device const bfloat *route_scores [[buffer(2)]],
    device const bfloat *shared_gate_buf [[buffer(3)]],
    device const bfloat *norm_or_residual [[buffer(4)]],
    device const uchar *routed_dc [[buffer(5)]],
    device const uint *routed_dms [[buffer(6)]],
    device const uchar *shared_dc [[buffer(7)]],
    device const uint *shared_dms [[buffer(8)]],
    device bfloat *delta_out [[buffer(9)]],
    constant Moe9GemmBtParams &p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup half2 lut2[256];
  threadgroup float tg_out[11][4];
  moe11_q4_down_v4_par11_impl<1u, 4u>(
      mid_f32, route_ids, route_scores, shared_gate_buf, norm_or_residual,
      routed_dc, routed_dms, shared_dc, shared_dms, delta_out,
      lut2, tg_out, p, tid, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(352)]]
kernel void omlx_m5_moe11_mivfp4_gauss_q4_down_v4_par11_q8_r4(
    device const float *mid_f32 [[buffer(0)]],
    device const uint *route_ids [[buffer(1)]],
    device const bfloat *route_scores [[buffer(2)]],
    device const bfloat *shared_gate_buf [[buffer(3)]],
    device const bfloat *norm_or_residual [[buffer(4)]],
    device const uchar *routed_dc [[buffer(5)]],
    device const uint *routed_dms [[buffer(6)]],
    device const uchar *shared_dc [[buffer(7)]],
    device const uint *shared_dms [[buffer(8)]],
    device bfloat *delta_out [[buffer(9)]],
    constant Moe9GemmBtParams &p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup half2 lut2[256];
  threadgroup float tg_out[11][4];
  moe11_q4_down_v4_par11_impl<3u, 4u>(
      mid_f32, route_ids, route_scores, shared_gate_buf, norm_or_residual,
      routed_dc, routed_dms, shared_dc, shared_dms, delta_out,
      lut2, tg_out, p, tid, lane, sg, tg);
}

// [MODEL:Qwen3.8-Flash-Next] 11-SG parallel-expert zero-FWHT down_v4 r4 with 4-way preloaded DRAM MLP.
template <uint SharedMode>
__attribute__((always_inline)) inline void moe11_q4_down_v4_par11_r4_mlp4_impl(
    device const float *mid_f32,
    device const uint *route_ids,
    device const bfloat *route_scores,
    device const bfloat *shared_gate_buf,
    device const bfloat *norm_or_residual,
    device const uchar *routed_dc,
    device const uint *routed_dms,
    device const uchar *shared_dc,
    device const uint *shared_dms,
    device bfloat *out_buf,
    threadgroup half2 (&lut2)[256],
    threadgroup float (&tg_out)[11][4],
    constant Moe9GemmBtParams &p,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  const uint b = tg.y;
  const uint row_base = tg.x * 4u;
  if (b >= p.rows || row_base >= p.h) {
    return;
  }
  if (tid < 256u) {
    lut2[tid] = moe9_lut2_entry<1u>(tid);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint tile_n = row_base >> 4u;
  const uint rn0 = row_base & 15u;
  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  const uint padded_h_u = (p.h + 15u) & ~15u;

  if (sg < 10u) {
    const uint r_idx = b * 10u + sg;
    const uint exp_id = route_ids[r_idx];
    const float sc = float(route_scores[r_idx]);
    if (exp_id < p.num_experts && sc != 0.0f) {
      const uint r_groups = p.routed_padded_k >> 6u;
      const uint tiles_h = padded_h_u >> 4u;
      {
        device const float4 *xf4 = reinterpret_cast<device const float4 *>(
            mid_f32 + ulong(b * 11u + sg) * 640ul + ulong(g_sub) * 64ul);
        const float4 x0 = xf4[0u + k_l];
        const float4 x1 = xf4[4u + k_l];
        const float4 x2 = xf4[8u + k_l];
        const float4 x3 = xf4[12u + k_l];
        const uint idx = (exp_id * tiles_h + tile_n) * r_groups + g_sub;
        const uint ms_off = (exp_id * r_groups + g_sub) * padded_h_u + row_base;
        device const uchar *dc_t = routed_dc + ulong(idx) * 512ul + ulong(rn0) * 32ul;
        const uint4 ms4 = *reinterpret_cast<device const uint4 *>(routed_dms + ms_off);
        const uint2 cw0 = reinterpret_cast<device const uint2 *>(dc_t + 0ul)[k_l];
        const uint2 cw1 = reinterpret_cast<device const uint2 *>(dc_t + 32ul)[k_l];
        const uint2 cw2 = reinterpret_cast<device const uint2 *>(dc_t + 64ul)[k_l];
        const uint2 cw3 = reinterpret_cast<device const uint2 *>(dc_t + 96ul)[k_l];
        const float v0 = simd_sum(as_type<float>((ms4.x & 0xFFFFu) << 16u) *
            moe9_mivfp4_dot16_f32_preloaded(cw0, moe9_mivfp4_decode_u4_h4(ms4.x), x0, x1, x2, x3, lut2));
        const float v1 = simd_sum(as_type<float>((ms4.y & 0xFFFFu) << 16u) *
            moe9_mivfp4_dot16_f32_preloaded(cw1, moe9_mivfp4_decode_u4_h4(ms4.y), x0, x1, x2, x3, lut2));
        const float v2 = simd_sum(as_type<float>((ms4.z & 0xFFFFu) << 16u) *
            moe9_mivfp4_dot16_f32_preloaded(cw2, moe9_mivfp4_decode_u4_h4(ms4.z), x0, x1, x2, x3, lut2));
        const float v3 = simd_sum(as_type<float>((ms4.w & 0xFFFFu) << 16u) *
            moe9_mivfp4_dot16_f32_preloaded(cw3, moe9_mivfp4_decode_u4_h4(ms4.w), x0, x1, x2, x3, lut2));
        if (lane == 0u) {
          tg_out[sg][0] = v0;
          tg_out[sg][1] = v1;
          tg_out[sg][2] = v2;
          tg_out[sg][3] = v3;
        }
      }
      {
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        if (g_sub < 2u) {
          const uint cur_g1 = g_sub + 8u;
          device const float4 *xf4 = reinterpret_cast<device const float4 *>(
              mid_f32 + ulong(b * 11u + sg) * 640ul + ulong(cur_g1) * 64ul);
          const float4 x0 = xf4[0u + k_l];
          const float4 x1 = xf4[4u + k_l];
          const float4 x2 = xf4[8u + k_l];
          const float4 x3 = xf4[12u + k_l];
          const uint idx = (exp_id * tiles_h + tile_n) * r_groups + cur_g1;
          const uint ms_off = (exp_id * r_groups + cur_g1) * padded_h_u + row_base;
          device const uchar *dc_t = routed_dc + ulong(idx) * 512ul + ulong(rn0) * 32ul;
          const uint4 ms4 = *reinterpret_cast<device const uint4 *>(routed_dms + ms_off);
          const uint2 cw0 = reinterpret_cast<device const uint2 *>(dc_t + 0ul)[k_l];
          const uint2 cw1 = reinterpret_cast<device const uint2 *>(dc_t + 32ul)[k_l];
          const uint2 cw2 = reinterpret_cast<device const uint2 *>(dc_t + 64ul)[k_l];
          const uint2 cw3 = reinterpret_cast<device const uint2 *>(dc_t + 96ul)[k_l];
          b0 = as_type<float>((ms4.x & 0xFFFFu) << 16u) *
              moe9_mivfp4_dot16_f32_preloaded(cw0, moe9_mivfp4_decode_u4_h4(ms4.x), x0, x1, x2, x3, lut2);
          b1 = as_type<float>((ms4.y & 0xFFFFu) << 16u) *
              moe9_mivfp4_dot16_f32_preloaded(cw1, moe9_mivfp4_decode_u4_h4(ms4.y), x0, x1, x2, x3, lut2);
          b2 = as_type<float>((ms4.z & 0xFFFFu) << 16u) *
              moe9_mivfp4_dot16_f32_preloaded(cw2, moe9_mivfp4_decode_u4_h4(ms4.z), x0, x1, x2, x3, lut2);
          b3 = as_type<float>((ms4.w & 0xFFFFu) << 16u) *
              moe9_mivfp4_dot16_f32_preloaded(cw3, moe9_mivfp4_decode_u4_h4(ms4.w), x0, x1, x2, x3, lut2);
        }
        const float u0 = simd_sum(b0);
        const float u1 = simd_sum(b1);
        const float u2 = simd_sum(b2);
        const float u3 = simd_sum(b3);
        if (lane == 0u) {
          tg_out[sg][0] = float(bfloat(float(bfloat(tg_out[sg][0] + u0)) * sc));
          tg_out[sg][1] = float(bfloat(float(bfloat(tg_out[sg][1] + u1)) * sc));
          tg_out[sg][2] = float(bfloat(float(bfloat(tg_out[sg][2] + u2)) * sc));
          tg_out[sg][3] = float(bfloat(float(bfloat(tg_out[sg][3] + u3)) * sc));
        }
      }
    } else if (lane == 0u) {
      tg_out[sg][0] = 0.0f;
      tg_out[sg][1] = 0.0f;
      tg_out[sg][2] = 0.0f;
      tg_out[sg][3] = 0.0f;
    }
  } else {
    const uint s_groups = p.shared_padded_k >> 6u;
    if constexpr (SharedMode == 1u) {
      {
        device const float4 *xf4 = reinterpret_cast<device const float4 *>(
            mid_f32 + ulong(b * 11u + 10u) * 640ul + ulong(g_sub) * 64ul);
        const float4 x0 = xf4[0u + k_l];
        const float4 x1 = xf4[4u + k_l];
        const float4 x2 = xf4[8u + k_l];
        const float4 x3 = xf4[12u + k_l];
        const uint s_idx = tile_n * s_groups + g_sub;
        const uint s_ms_off = g_sub * padded_h_u + row_base;
        device const uchar *sdc_t = shared_dc + ulong(s_idx) * 512ul + ulong(rn0) * 32ul;
        const uint4 ms4 = *reinterpret_cast<device const uint4 *>(shared_dms + s_ms_off);
        const uint2 cw0 = reinterpret_cast<device const uint2 *>(sdc_t + 0ul)[k_l];
        const uint2 cw1 = reinterpret_cast<device const uint2 *>(sdc_t + 32ul)[k_l];
        const uint2 cw2 = reinterpret_cast<device const uint2 *>(sdc_t + 64ul)[k_l];
        const uint2 cw3 = reinterpret_cast<device const uint2 *>(sdc_t + 96ul)[k_l];
        const float v0 = simd_sum(as_type<float>((ms4.x & 0xFFFFu) << 16u) *
            moe9_mivfp4_dot16_f32_preloaded(cw0, moe9_mivfp4_decode_u4_h4(ms4.x), x0, x1, x2, x3, lut2));
        const float v1 = simd_sum(as_type<float>((ms4.y & 0xFFFFu) << 16u) *
            moe9_mivfp4_dot16_f32_preloaded(cw1, moe9_mivfp4_decode_u4_h4(ms4.y), x0, x1, x2, x3, lut2));
        const float v2 = simd_sum(as_type<float>((ms4.z & 0xFFFFu) << 16u) *
            moe9_mivfp4_dot16_f32_preloaded(cw2, moe9_mivfp4_decode_u4_h4(ms4.z), x0, x1, x2, x3, lut2));
        const float v3 = simd_sum(as_type<float>((ms4.w & 0xFFFFu) << 16u) *
            moe9_mivfp4_dot16_f32_preloaded(cw3, moe9_mivfp4_decode_u4_h4(ms4.w), x0, x1, x2, x3, lut2));
        if (lane == 0u) {
          tg_out[10][0] = v0;
          tg_out[10][1] = v1;
          tg_out[10][2] = v2;
          tg_out[10][3] = v3;
        }
      }
      {
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        if (g_sub < 2u) {
          const uint cur_g1 = g_sub + 8u;
          device const float4 *xf4 = reinterpret_cast<device const float4 *>(
              mid_f32 + ulong(b * 11u + 10u) * 640ul + ulong(cur_g1) * 64ul);
          const float4 x0 = xf4[0u + k_l];
          const float4 x1 = xf4[4u + k_l];
          const float4 x2 = xf4[8u + k_l];
          const float4 x3 = xf4[12u + k_l];
          const uint s_idx = tile_n * s_groups + cur_g1;
          const uint s_ms_off = cur_g1 * padded_h_u + row_base;
          device const uchar *sdc_t = shared_dc + ulong(s_idx) * 512ul + ulong(rn0) * 32ul;
          const uint4 ms4 = *reinterpret_cast<device const uint4 *>(shared_dms + s_ms_off);
          const uint2 cw0 = reinterpret_cast<device const uint2 *>(sdc_t + 0ul)[k_l];
          const uint2 cw1 = reinterpret_cast<device const uint2 *>(sdc_t + 32ul)[k_l];
          const uint2 cw2 = reinterpret_cast<device const uint2 *>(sdc_t + 64ul)[k_l];
          const uint2 cw3 = reinterpret_cast<device const uint2 *>(sdc_t + 96ul)[k_l];
          b0 = as_type<float>((ms4.x & 0xFFFFu) << 16u) *
              moe9_mivfp4_dot16_f32_preloaded(cw0, moe9_mivfp4_decode_u4_h4(ms4.x), x0, x1, x2, x3, lut2);
          b1 = as_type<float>((ms4.y & 0xFFFFu) << 16u) *
              moe9_mivfp4_dot16_f32_preloaded(cw1, moe9_mivfp4_decode_u4_h4(ms4.y), x0, x1, x2, x3, lut2);
          b2 = as_type<float>((ms4.z & 0xFFFFu) << 16u) *
              moe9_mivfp4_dot16_f32_preloaded(cw2, moe9_mivfp4_decode_u4_h4(ms4.z), x0, x1, x2, x3, lut2);
          b3 = as_type<float>((ms4.w & 0xFFFFu) << 16u) *
              moe9_mivfp4_dot16_f32_preloaded(cw3, moe9_mivfp4_decode_u4_h4(ms4.w), x0, x1, x2, x3, lut2);
        }
        const float u0 = simd_sum(b0);
        const float u1 = simd_sum(b1);
        const float u2 = simd_sum(b2);
        const float u3 = simd_sum(b3);
        if (lane == 0u) {
          tg_out[10][0] = float(bfloat(tg_out[10][0] + u0));
          tg_out[10][1] = float(bfloat(tg_out[10][1] + u1));
          tg_out[10][2] = float(bfloat(tg_out[10][2] + u2));
          tg_out[10][3] = float(bfloat(tg_out[10][3] + u3));
        }
      }
    } else {
      {
        device const float4 *xf4 = reinterpret_cast<device const float4 *>(
            mid_f32 + ulong(b * 11u + 10u) * 640ul + ulong(g_sub) * 64ul);
        const float4 x0 = xf4[0u + k_l];
        const float4 x1 = xf4[4u + k_l];
        const float4 x2 = xf4[8u + k_l];
        const float4 x3 = xf4[12u + k_l];
        const float4 xs = (x0 + x1) + (x2 + x3);
        const float lsum16 = (xs.x + xs.y) + (xs.z + xs.w);
        const uint s_idx = tile_n * s_groups + g_sub;
        const uint s_ms_off = g_sub * padded_h_u + row_base;
        device const uchar *sdc_t = shared_dc + ulong(s_idx) * 1024ul + ulong(rn0) * 64ul;
        const uint4 sb4 = *reinterpret_cast<device const uint4 *>(shared_dms + s_ms_off);
        const float v0 = simd_sum(moe9_q8_dot16_f32_pi64(sdc_t + 0ul, k_l, sb4.x, x0, x1, x2, x3, lsum16, 0.0f));
        const float v1 = simd_sum(moe9_q8_dot16_f32_pi64(sdc_t + 64ul, k_l, sb4.y, x0, x1, x2, x3, lsum16, 0.0f));
        const float v2 = simd_sum(moe9_q8_dot16_f32_pi64(sdc_t + 128ul, k_l, sb4.z, x0, x1, x2, x3, lsum16, 0.0f));
        const float v3 = simd_sum(moe9_q8_dot16_f32_pi64(sdc_t + 192ul, k_l, sb4.w, x0, x1, x2, x3, lsum16, 0.0f));
        if (lane == 0u) {
          tg_out[10][0] = v0;
          tg_out[10][1] = v1;
          tg_out[10][2] = v2;
          tg_out[10][3] = v3;
        }
      }
      {
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        if (g_sub < 2u) {
          const uint cur_g1 = g_sub + 8u;
          device const float4 *xf4 = reinterpret_cast<device const float4 *>(
              mid_f32 + ulong(b * 11u + 10u) * 640ul + ulong(cur_g1) * 64ul);
          const float4 x0 = xf4[0u + k_l];
          const float4 x1 = xf4[4u + k_l];
          const float4 x2 = xf4[8u + k_l];
          const float4 x3 = xf4[12u + k_l];
          const float4 xs = (x0 + x1) + (x2 + x3);
          const float lsum16 = (xs.x + xs.y) + (xs.z + xs.w);
          const uint s_idx = tile_n * s_groups + cur_g1;
          const uint s_ms_off = cur_g1 * padded_h_u + row_base;
          device const uchar *sdc_t = shared_dc + ulong(s_idx) * 1024ul + ulong(rn0) * 64ul;
          const uint4 sb4 = *reinterpret_cast<device const uint4 *>(shared_dms + s_ms_off);
          b0 = moe9_q8_dot16_f32_pi64(sdc_t + 0ul, k_l, sb4.x, x0, x1, x2, x3, lsum16, 0.0f);
          b1 = moe9_q8_dot16_f32_pi64(sdc_t + 64ul, k_l, sb4.y, x0, x1, x2, x3, lsum16, 0.0f);
          b2 = moe9_q8_dot16_f32_pi64(sdc_t + 128ul, k_l, sb4.z, x0, x1, x2, x3, lsum16, 0.0f);
          b3 = moe9_q8_dot16_f32_pi64(sdc_t + 192ul, k_l, sb4.w, x0, x1, x2, x3, lsum16, 0.0f);
        }
        const float u0 = simd_sum(b0);
        const float u1 = simd_sum(b1);
        const float u2 = simd_sum(b2);
        const float u3 = simd_sum(b3);
        if (lane == 0u) {
          tg_out[10][0] = float(bfloat(tg_out[10][0] + u0));
          tg_out[10][1] = float(bfloat(tg_out[10][1] + u1));
          tg_out[10][2] = float(bfloat(tg_out[10][2] + u2));
          tg_out[10][3] = float(bfloat(tg_out[10][3] + u3));
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < 4u && row_base + tid < p.h) {
    float routed_sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 10u; ++s) {
      routed_sum += tg_out[s][tid];
    }
    const float sh_sc = float(bfloat(1.0f / (1.0f + exp(-float(shared_gate_buf[b])))));
    const float d_r = float(bfloat(routed_sum)) + float(bfloat(sh_sc * tg_out[10][tid]));
    const ulong row_off = ulong(b) * p.h + row_base + tid;
    out_buf[row_off] = ((p.flags & 2u) != 0u)
        ? bfloat(float(norm_or_residual[row_off]) + d_r)
        : bfloat(d_r);
  }
}

[[max_total_threads_per_threadgroup(352)]]
kernel void omlx_m5_moe11_mivfp4_gauss_q4_down_v4_par11_miv_r4_mlp4(
    device const float *mid_f32 [[buffer(0)]],
    device const uint *route_ids [[buffer(1)]],
    device const bfloat *route_scores [[buffer(2)]],
    device const bfloat *shared_gate_buf [[buffer(3)]],
    device const bfloat *norm_or_residual [[buffer(4)]],
    device const uchar *routed_dc [[buffer(5)]],
    device const uint *routed_dms [[buffer(6)]],
    device const uchar *shared_dc [[buffer(7)]],
    device const uint *shared_dms [[buffer(8)]],
    device bfloat *delta_out [[buffer(9)]],
    constant Moe9GemmBtParams &p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup half2 lut2[256];
  threadgroup float tg_out[11][4];
  moe11_q4_down_v4_par11_r4_mlp4_impl<1u>(
      mid_f32, route_ids, route_scores, shared_gate_buf, norm_or_residual,
      routed_dc, routed_dms, shared_dc, shared_dms, delta_out,
      lut2, tg_out, p, tid, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(352)]]
kernel void omlx_m5_moe11_mivfp4_gauss_q4_down_v4_par11_q8_r4_mlp4(
    device const float *mid_f32 [[buffer(0)]],
    device const uint *route_ids [[buffer(1)]],
    device const bfloat *route_scores [[buffer(2)]],
    device const bfloat *shared_gate_buf [[buffer(3)]],
    device const bfloat *norm_or_residual [[buffer(4)]],
    device const uchar *routed_dc [[buffer(5)]],
    device const uint *routed_dms [[buffer(6)]],
    device const uchar *shared_dc [[buffer(7)]],
    device const uint *shared_dms [[buffer(8)]],
    device bfloat *delta_out [[buffer(9)]],
    constant Moe9GemmBtParams &p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup half2 lut2[256];
  threadgroup float tg_out[11][4];
  moe11_q4_down_v4_par11_r4_mlp4_impl<3u>(
      mid_f32, route_ids, route_scores, shared_gate_buf, norm_or_residual,
      routed_dc, routed_dms, shared_dc, shared_dms, delta_out,
      lut2, tg_out, p, tid, lane, sg, tg);
}

// Standalone 1-SG/token 512-expert top-10 + softmax (Wave 1.5 for M=2..8).
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_moe11_q4_route_e512_only_bt(
    device const bfloat *router_logits [[buffer(0)]],
    device uint *route_ids_out [[buffer(1)]],
    device bfloat *route_scores_out [[buffer(2)]],
    constant Moe9GemmBtParams &p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint b = tg.y;
  if (b >= p.rows) {
    return;
  }
  threadgroup uint tg_exp[10];
  threadgroup float tg_score[10];
  moe11_qwen4_route_e512_to_tg(
      router_logits + ulong(b) * 512ul, tg_exp, tg_score,
      route_ids_out + ulong(b) * 10ul, route_scores_out + ulong(b) * 10ul,
      p.flags & 1u, true, lane);
}

// Shared SwiGLU + FWHT-64 from NAX concat4 sh_g, sh_u -> mid_f32[b*11 + 10] (co-dispatched in Wave 1.5).
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_moe11_mivfp4_gauss_q4_shared_swiglu_fwht_from_gu_bt(
    device const bfloat *sh_g [[buffer(0)]],
    device const bfloat *sh_u [[buffer(1)]],
    device float *mid_f32 [[buffer(2)]],
    constant Moe9GemmBtParams &p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint b = tg.y;
  const uint fg = tg.x;
  if (b >= p.rows || fg * 64u >= p.f) {
    return;
  }
  const uint k4 = lane & 3u;
  const ulong off = ulong(b) * p.f + ulong(fg) * 64ul;
  device const bfloat4 *g4 = reinterpret_cast<device const bfloat4 *>(sh_g + off);
  device const bfloat4 *u4 = reinterpret_cast<device const bfloat4 *>(sh_u + off);
  float4 x0 = moe9_q4_swiglu_bf4(g4[0u + k4], u4[0u + k4]);
  float4 x1 = moe9_q4_swiglu_bf4(g4[4u + k4], u4[4u + k4]);
  float4 x2 = moe9_q4_swiglu_bf4(g4[8u + k4], u4[8u + k4]);
  float4 x3 = moe9_q4_swiglu_bf4(g4[12u + k4], u4[12u + k4]);
  if ((p.flags & 8u) != 0u) {
    omlx_m5_fwht64_sub4_pi64_noscale(x0, x1, x2, x3, lane);
    x0 *= 0.125f;
    x1 *= 0.125f;
    x2 *= 0.125f;
    x3 *= 0.125f;
  }
  if (lane < 4u) {
    device float4 *dst4 = reinterpret_cast<device float4 *>(
        mid_f32 + ulong(b * 11u + 10u) * p.f + ulong(fg) * 64ul);
    dst4[0u + lane] = x0;
    dst4[4u + lane] = x1;
    dst4[8u + lane] = x2;
    dst4[12u + lane] = x3;
  }
}

// 1x-weight-read shared_down_bm8_f32 for F=640 (10 groups, <= 48 GPR, co-dispatched in Wave 2).
template <uint SharedMode, uint MaxRows = 8u>
__attribute__((always_inline)) inline void moe11_q4_shared_down_bm8_f32_f640_impl(
    device const float *mid_f32,
    device const bfloat *shared_gate_buf,
    device const uchar *shared_dc,
    device const uint *shared_dms,
    device bfloat *delta_out,
    threadgroup half2 *lut2,
    constant Moe9GemmBtParams &p,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  const uint rows = min(p.rows, MaxRows);
  const uint row_sg = tg.x * 4u + sg;
  if (rows == 0u || row_sg >= p.h) {
    return;
  }
  if constexpr (SharedMode == 1u) {
    for (uint i = tid; i < 256u; i += 128u) {
      lut2[i] = moe9_lut2_entry<1u>(i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    (void)lut2;
    (void)tid;
  }
  const uint tile_n = row_sg >> 4u;
  const uint rn_sg = row_sg & 15u;
  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  const ulong s_groups = ulong(p.shared_padded_k >> 6u);
  const ulong padded_h = ulong((p.h + 15u) & ~15u);
  const ulong s_idx0 = ulong(tile_n) * s_groups + ulong(g_sub);
  const ulong s_ms_off0 = ulong(g_sub) * padded_h + ulong(row_sg);
  const ulong s_idx1 = ulong(tile_n) * s_groups + ulong(g_sub + 8u);
  const ulong s_ms_off1 = ulong(g_sub + 8u) * padded_h + ulong(row_sg);

  if constexpr (SharedMode == 1u) {
    const uint2 cw0 = reinterpret_cast<device const uint2 *>(
        shared_dc + s_idx0 * 512ul + ulong(rn_sg) * 32ul)[k_l];
    const uint ms0 = shared_dms[s_ms_off0];
    const float sc0 = as_type<float>((ms0 & 0xFFFFu) << 16u);
    const half4 uh0 = moe9_mivfp4_decode_u4_h4(ms0);

    uint2 cw1 = uint2(0u);
    float sc1 = 0.0f;
    half4 uh1 = half4(0.0h);
    if (g_sub < 2u) {
      cw1 = reinterpret_cast<device const uint2 *>(
          shared_dc + s_idx1 * 512ul + ulong(rn_sg) * 32ul)[k_l];
      const uint ms1 = shared_dms[s_ms_off1];
      sc1 = as_type<float>((ms1 & 0xFFFFu) << 16u);
      uh1 = moe9_mivfp4_decode_u4_h4(ms1);
    }

    #pragma clang loop unroll(disable)
    for (uint b = 0u; b < rows; ++b) {
      device const float *row_mid = mid_f32 + ulong(b * 11u + 10u) * 640ul;
      device const float4 *sxf0 = reinterpret_cast<device const float4 *>(
          row_mid + ulong(g_sub) * 64ul);
      const float v0 = simd_sum(sc0 * moe9_mivfp4_dot16_f32_preloaded(
          cw0, uh0, sxf0[0u + k_l], sxf0[4u + k_l], sxf0[8u + k_l], sxf0[12u + k_l], lut2));
      float a1 = 0.0f;
      if (g_sub < 2u) {
        device const float4 *sxf1 = reinterpret_cast<device const float4 *>(
            row_mid + ulong(g_sub + 8u) * 64ul);
        a1 = sc1 * moe9_mivfp4_dot16_f32_preloaded(
            cw1, uh1, sxf1[0u + k_l], sxf1[4u + k_l], sxf1[8u + k_l], sxf1[12u + k_l], lut2);
      }
      const float v1 = simd_sum(a1);
      const float sh_v = float(bfloat(v0 + v1));
      if (lane == 0u) {
        const float sh_sc = float(bfloat(1.0f / (1.0f + exp(-float(shared_gate_buf[b])))));
        delta_out[ulong(b) * p.h + row_sg] = bfloat(sh_sc * sh_v);
      }
    }
  } else {
    const uint4 cw0 = reinterpret_cast<device const uint4 *>(
        shared_dc + s_idx0 * 1024ul + ulong(rn_sg) * 64ul)[k_l];
    const uint sb_u0 = shared_dms[s_ms_off0];
    const float sc0 = as_type<float>((sb_u0 & 0xFFFFu) << 16u);
    const float bi0 = as_type<float>(sb_u0 & 0xFFFF0000u) - 1024.0f * sc0;

    uint4 cw1 = uint4(0u);
    float sc1 = 0.0f;
    float bi1 = 0.0f;
    if (g_sub < 2u) {
      cw1 = reinterpret_cast<device const uint4 *>(
          shared_dc + s_idx1 * 1024ul + ulong(rn_sg) * 64ul)[k_l];
      const uint sb_u1 = shared_dms[s_ms_off1];
      sc1 = as_type<float>((sb_u1 & 0xFFFFu) << 16u);
      bi1 = as_type<float>(sb_u1 & 0xFFFF0000u) - 1024.0f * sc1;
    }

    auto q8_dot16 = [](uint4 cw, float4 sx0, float4 sx1, float4 sx2, float4 sx3) -> float {
      float d = fma(sx0.x, float(as_type<half>(ushort(0x6400u | (cw.x & 0xFFu)))), 0.0f);
      d = fma(sx0.y, float(as_type<half>(ushort(0x6400u | ((cw.x >> 8u) & 0xFFu)))), d);
      d = fma(sx0.z, float(as_type<half>(ushort(0x6400u | ((cw.x >> 16u) & 0xFFu)))), d);
      d = fma(sx0.w, float(as_type<half>(ushort(0x6400u | (cw.x >> 24u)))), d);
      d = fma(sx1.x, float(as_type<half>(ushort(0x6400u | (cw.y & 0xFFu)))), d);
      d = fma(sx1.y, float(as_type<half>(ushort(0x6400u | ((cw.y >> 8u) & 0xFFu)))), d);
      d = fma(sx1.z, float(as_type<half>(ushort(0x6400u | ((cw.y >> 16u) & 0xFFu)))), d);
      d = fma(sx1.w, float(as_type<half>(ushort(0x6400u | (cw.y >> 24u)))), d);
      d = fma(sx2.x, float(as_type<half>(ushort(0x6400u | (cw.z & 0xFFu)))), d);
      d = fma(sx2.y, float(as_type<half>(ushort(0x6400u | ((cw.z >> 8u) & 0xFFu)))), d);
      d = fma(sx2.z, float(as_type<half>(ushort(0x6400u | ((cw.z >> 16u) & 0xFFu)))), d);
      d = fma(sx2.w, float(as_type<half>(ushort(0x6400u | (cw.z >> 24u)))), d);
      d = fma(sx3.x, float(as_type<half>(ushort(0x6400u | (cw.w & 0xFFu)))), d);
      d = fma(sx3.y, float(as_type<half>(ushort(0x6400u | ((cw.w >> 8u) & 0xFFu)))), d);
      d = fma(sx3.z, float(as_type<half>(ushort(0x6400u | ((cw.w >> 16u) & 0xFFu)))), d);
      return fma(sx3.w, float(as_type<half>(ushort(0x6400u | (cw.w >> 24u)))), d);
    };

    #pragma clang loop unroll(disable)
    for (uint b = 0u; b < rows; ++b) {
      device const float *row_mid = mid_f32 + ulong(b * 11u + 10u) * 640ul;
      device const float4 *sxf0 = reinterpret_cast<device const float4 *>(
          row_mid + ulong(g_sub) * 64ul);
      const float4 sx0 = sxf0[0u + k_l];
      const float4 sx1 = sxf0[4u + k_l];
      const float4 sx2 = sxf0[8u + k_l];
      const float4 sx3 = sxf0[12u + k_l];
      const float4 xs0 = (sx0 + sx1) + (sx2 + sx3);
      const float lsum0 = (xs0.x + xs0.y) + (xs0.z + xs0.w);
      const float v0 = simd_sum(fma(sc0, q8_dot16(cw0, sx0, sx1, sx2, sx3), fma(bi0, lsum0, 0.0f)));
      float a1 = 0.0f;
      if (g_sub < 2u) {
        device const float4 *sxf1 = reinterpret_cast<device const float4 *>(
            row_mid + ulong(g_sub + 8u) * 64ul);
        const float4 tx0 = sxf1[0u + k_l];
        const float4 tx1 = sxf1[4u + k_l];
        const float4 tx2 = sxf1[8u + k_l];
        const float4 tx3 = sxf1[12u + k_l];
        const float4 xs1 = (tx0 + tx1) + (tx2 + tx3);
        const float lsum1 = (xs1.x + xs1.y) + (xs1.z + xs1.w);
        a1 = fma(sc1, q8_dot16(cw1, tx0, tx1, tx2, tx3), fma(bi1, lsum1, 0.0f));
      }
      const float v1 = simd_sum(a1);
      const float sh_v = float(bfloat(v0 + v1));
      if (lane == 0u) {
        const float sh_sc = float(bfloat(1.0f / (1.0f + exp(-float(shared_gate_buf[b])))));
        delta_out[ulong(b) * p.h + row_sg] = bfloat(sh_sc * sh_v);
      }
    }
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_moe11_mivfp4_gauss_q4_shared_down_bm8_f32_miv_f640(
    device const float *mid_f32 [[buffer(0)]],
    device const bfloat *shared_gate_buf [[buffer(1)]],
    device const uchar *shared_dc [[buffer(2)]],
    device const uint *shared_dms [[buffer(3)]],
    device bfloat *delta_out [[buffer(4)]],
    constant Moe9GemmBtParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup half2 lut2[256];
  moe11_q4_shared_down_bm8_f32_f640_impl<1u>(
      mid_f32, shared_gate_buf, shared_dc, shared_dms, delta_out, lut2, p, tid, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_moe11_mivfp4_gauss_q4_shared_down_bm8_f32_q8_f640(
    device const float *mid_f32 [[buffer(0)]],
    device const bfloat *shared_gate_buf [[buffer(1)]],
    device const uchar *shared_dc [[buffer(2)]],
    device const uint *shared_dms [[buffer(3)]],
    device bfloat *delta_out [[buffer(4)]],
    constant Moe9GemmBtParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  moe11_q4_shared_down_bm8_f32_f640_impl<3u>(
      mid_f32, shared_gate_buf, shared_dc, shared_dms, delta_out, nullptr, p, tid, lane, sg, tg);
}

// [MODEL:Qwen3.8-Flash-Next] WI6.8a: T=9..16 variant (MaxRows=16u, <= 48 GPR, 0 B spill).
[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_moe11_mivfp4_gauss_q4_shared_down_bm16_f32_miv_f640(
    device const float *mid_f32 [[buffer(0)]],
    device const bfloat *shared_gate_buf [[buffer(1)]],
    device const uchar *shared_dc [[buffer(2)]],
    device const uint *shared_dms [[buffer(3)]],
    device bfloat *delta_out [[buffer(4)]],
    constant Moe9GemmBtParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup half2 lut2[256];
  moe11_q4_shared_down_bm8_f32_f640_impl<1u, 16u>(
      mid_f32, shared_gate_buf, shared_dc, shared_dms, delta_out, lut2, p, tid, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_moe11_mivfp4_gauss_q4_shared_down_bm16_f32_q8_f640(
    device const float *mid_f32 [[buffer(0)]],
    device const bfloat *shared_gate_buf [[buffer(1)]],
    device const uchar *shared_dc [[buffer(2)]],
    device const uint *shared_dms [[buffer(3)]],
    device bfloat *delta_out [[buffer(4)]],
    constant Moe9GemmBtParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  moe11_q4_shared_down_bm8_f32_f640_impl<3u, 16u>(
      mid_f32, shared_gate_buf, shared_dc, shared_dms, delta_out, nullptr, p, tid, lane, sg, tg);
}

// High-occupancy (3,200 TGs x 128 thr at M=8, <= 56 GPR, 1,024 B SRAM) zero-redundant-topk
// routed SwiGLU + last-of-4 atomic FWHT-64 -> mid_f32[0..9] (Wave 2 for top_k=10, F=640).
[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_moe11_mivfp4_gauss_q4_routed_notopk_swiglu_fwht_t128_a4_k10_bt(
    device const bfloat *norm [[buffer(0)]],
    device const uint *route_ids [[buffer(1)]],
    device const uchar *routed_gc [[buffer(2)]],
    device const uint *routed_gms [[buffer(3)]],
    device atomic_uint *mid_bf16_u32 [[buffer(4)]],
    device atomic_uint *sync_ctr [[buffer(5)]],
    device float *mid_f32 [[buffer(6)]],
    constant Moe9GemmBtParams &p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint b = tg.x / 10u;
  const uint slot = tg.x - b * 10u;
  const uint tile_n = tg.y;
  const uint tg_row0 = tile_n * 16u;
  if (b >= p.rows || tg_row0 >= p.f) {
    return;
  }
  const uint exp_id = route_ids[ulong(b) * 10ul + slot];
  threadgroup half2 lut2[256];
  for (uint i = tid; i < 256u; i += 128u) {
    lut2[i] = moe9_lut2_entry<1u>(i);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint row_sg = tg_row0 + sg * 4u;
  const uint rn0 = sg * 4u;
  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  const uint groups = p.h >> 6u;
  const uint r_groups = p.routed_padded_k >> 6u;
  const uint padded_f = (p.f + 15u) & ~15u;
  const uint tiles_f = padded_f >> 4u;
  const ulong tile_base =
      (ulong(exp_id) * ulong(tiles_f) + ulong(tile_n)) * ulong(r_groups);
  const ulong exp_ms_base = ulong(exp_id) * ulong(r_groups);
  const ulong n_r4 = ulong(padded_f >> 2u);
  const ulong r4_sg = ulong(row_sg >> 2u);
  device const bfloat *x_row = norm + ulong(b) * p.h;
  device const uchar *gc_base = routed_gc + tile_base * 1024ul + ulong(rn0) * 32ul;
  device const uint *ms_base = routed_gms + (exp_ms_base * n_r4 + r4_sg) * 8ul;
  const uint ms_g_stride = padded_f << 1u;

  float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint cur_g = g_sub; cur_g < groups; cur_g += 8u) {
    device const bfloat4 *xb4 =
        reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
    const bfloat4 b0 = xb4[0u + k_l];
    const bfloat4 b1 = xb4[4u + k_l];
    const bfloat4 b2 = xb4[8u + k_l];
    const bfloat4 b3 = xb4[12u + k_l];
    device const uchar *gc_t = gc_base + ulong(cur_g) * 1024ul;
    device const uint *ms_t = ms_base + ulong(cur_g) * ulong(ms_g_stride);
    #pragma clang loop unroll(disable)
    for (uint r = 0u; r < 4u; ++r) {
      const uint gp = ms_t[r];
      ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                  moe9_mivfp4_dot16_bf4_lut_pi64(gc_t + ulong(r) * 32ul, k_l, gp, b0, b1, b2, b3, lut2), ag[r]);
      const uint up = ms_t[4u + r];
      au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                  moe9_mivfp4_dot16_bf4_lut_pi64(gc_t + 512ul + ulong(r) * 32ul, k_l, up, b0, b1, b2, b3, lut2), au[r]);
    }
  }

  const bfloat y0 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag[0])))) * float(bfloat(simd_sum(au[0]))));
  const bfloat y1 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag[1])))) * float(bfloat(simd_sum(au[1]))));
  const bfloat y2 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag[2])))) * float(bfloat(simd_sum(au[2]))));
  const bfloat y3 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag[3])))) * float(bfloat(simd_sum(au[3]))));
  const ulong slot_off_u32 = ulong(b * 11u + slot) * ulong(p.f >> 1u);
  if (lane == 0u) {
    const uint u0 = uint(as_type<ushort>(y0)) | (uint(as_type<ushort>(y1)) << 16u);
    const uint u1 = uint(as_type<ushort>(y2)) | (uint(as_type<ushort>(y3)) << 16u);
    const ulong dst_u = slot_off_u32 + ulong(row_sg >> 1u);
    atomic_store_explicit(&mid_bf16_u32[dst_u + 0ul], u0, memory_order_relaxed);
    atomic_store_explicit(&mid_bf16_u32[dst_u + 1ul], u1, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_device);

  uint is_last = 0u;
  const uint fg = tile_n >> 2u;
  const uint ctr_idx = ((b * 10u + slot) * 10u + fg) * 16u;
  if (sg == 0u && lane == 0u) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (atomic_fetch_add_explicit(&sync_ctr[ctr_idx], 1u, memory_order_acq_rel, mem_flags::mem_device) == 3u) {
      is_last = 1u;
    }
  }
  if (sg == 0u) {
    is_last = simd_broadcast_first(is_last);
    if (is_last != 0u) {
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
      if (lane == 0u) {
        atomic_store_explicit(&sync_ctr[ctr_idx], 0u, memory_order_relaxed);
      }
      const uint k4 = lane & 3u;
      const ulong blk_u = slot_off_u32 + ulong(fg) * 32ul;
      float4 x0 = moe9_q4_load_bf4_atomic(mid_bf16_u32, blk_u, 0u + k4);
      float4 x1 = moe9_q4_load_bf4_atomic(mid_bf16_u32, blk_u, 4u + k4);
      float4 x2 = moe9_q4_load_bf4_atomic(mid_bf16_u32, blk_u, 8u + k4);
      float4 x3 = moe9_q4_load_bf4_atomic(mid_bf16_u32, blk_u, 12u + k4);
      if ((p.flags & 4u) != 0u) {
        omlx_m5_fwht64_sub4_pi64_noscale(x0, x1, x2, x3, lane);
        x0 *= 0.125f;
        x1 *= 0.125f;
        x2 *= 0.125f;
        x3 *= 0.125f;
      }
      if (lane < 4u) {
        device float4 *dst4 = reinterpret_cast<device float4 *>(
            mid_f32 + ulong(b * 11u + slot) * p.f + ulong(fg) * 64ul);
        dst4[0u + lane] = x0;
        dst4[4u + lane] = x1;
        dst4[8u + lane] = x2;
        dst4[12u + lane] = x3;
      }
    }
  }
}

// Pure routed-only 4-way preloaded MLP down_v4_add for F=640, top_k=10 (<= 60 GPR, 0 B spill, 1,104 B SRAM, Wave 3).
[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_moe11_mivfp4_gauss_q4_routed_down_v4_add_r4_mlp4_s4_k10_bt(
    device const float *mid_f32 [[buffer(0)]],
    device const uint *route_ids [[buffer(1)]],
    device const bfloat *route_scores [[buffer(2)]],
    device const uchar *routed_dc [[buffer(3)]],
    device const uint *routed_dms [[buffer(4)]],
    device bfloat *delta_inout [[buffer(5)]],
    constant Moe9GemmBtParams &p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup half2 lut2[256];
  threadgroup uint tg_exp[10];
  threadgroup float tg_score[10];
  threadgroup float tg_v[4][4];
  threadgroup float tg_rs[4][4];
  const uint b = tg.x;
  const uint row_base = tg.y * 16u;
  if (b >= p.rows || row_base >= p.h) {
    return;
  }
  for (uint i = tid; i < 256u; i += 128u) {
    lut2[i] = moe9_lut2_entry<1u>(i);
  }
  if (tid < 10u) {
    const ulong r_idx = ulong(b) * 10ul + tid;
    tg_exp[tid] = route_ids[r_idx];
    tg_score[tid] = float(route_scores[r_idx]);
  }
  if (lane == 0u) {
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
      tg_rs[sg][r] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint row_sg = row_base + sg * 4u;
  const uint tile_n = tg.y;
  const uint rn_sg = sg * 4u;
  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  const uint r_groups = p.routed_padded_k >> 6u;
  const uint padded_h_u = (p.h + 15u) & ~15u;
  const uint tiles_h = padded_h_u >> 4u;

  #pragma clang loop unroll(disable)
  for (uint sl = 0u; sl < 10u; ++sl) {
    const uint exp_id = tg_exp[sl];
    const float sc = tg_score[sl];
    if (exp_id < p.num_experts && sc != 0.0f) {
      const uint base_idx = (exp_id * tiles_h + tile_n) * r_groups;
      const uint base_ms_off = exp_id * r_groups;
      {
        device const float4 *xf4 = reinterpret_cast<device const float4 *>(
            mid_f32 + ulong(b * 11u + sl) * 640ul + ulong(g_sub) * 64ul);
        const float4 x0 = xf4[0u + k_l];
        const float4 x1 = xf4[4u + k_l];
        const float4 x2 = xf4[8u + k_l];
        const float4 x3 = xf4[12u + k_l];
        const uint idx = base_idx + g_sub;
        const uint ms_off = (base_ms_off + g_sub) * padded_h_u + row_sg;
        device const uchar *dc_t = routed_dc + ulong(idx) * 512ul + ulong(rn_sg) * 32ul;
        const uint4 ms4 = *reinterpret_cast<device const uint4 *>(routed_dms + ms_off);
        const uint2 cw0 = reinterpret_cast<device const uint2 *>(dc_t + 0ul)[k_l];
        const uint2 cw1 = reinterpret_cast<device const uint2 *>(dc_t + 32ul)[k_l];
        const uint2 cw2 = reinterpret_cast<device const uint2 *>(dc_t + 64ul)[k_l];
        const uint2 cw3 = reinterpret_cast<device const uint2 *>(dc_t + 96ul)[k_l];
        const float v0 = simd_sum(as_type<float>((ms4.x & 0xFFFFu) << 16u) *
            moe9_mivfp4_dot16_f32_preloaded(cw0, moe9_mivfp4_decode_u4_h4(ms4.x), x0, x1, x2, x3, lut2));
        const float v1 = simd_sum(as_type<float>((ms4.y & 0xFFFFu) << 16u) *
            moe9_mivfp4_dot16_f32_preloaded(cw1, moe9_mivfp4_decode_u4_h4(ms4.y), x0, x1, x2, x3, lut2));
        const float v2 = simd_sum(as_type<float>((ms4.z & 0xFFFFu) << 16u) *
            moe9_mivfp4_dot16_f32_preloaded(cw2, moe9_mivfp4_decode_u4_h4(ms4.z), x0, x1, x2, x3, lut2));
        const float v3 = simd_sum(as_type<float>((ms4.w & 0xFFFFu) << 16u) *
            moe9_mivfp4_dot16_f32_preloaded(cw3, moe9_mivfp4_decode_u4_h4(ms4.w), x0, x1, x2, x3, lut2));
        if (lane == 0u) {
          tg_v[sg][0] = v0;
          tg_v[sg][1] = v1;
          tg_v[sg][2] = v2;
          tg_v[sg][3] = v3;
        }
      }
      float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
      if (g_sub < 2u) {
        const uint cur_g1 = g_sub + 8u;
        device const float4 *xf4 = reinterpret_cast<device const float4 *>(
            mid_f32 + ulong(b * 11u + sl) * 640ul + ulong(cur_g1) * 64ul);
        const float4 x0 = xf4[0u + k_l];
        const float4 x1 = xf4[4u + k_l];
        const float4 x2 = xf4[8u + k_l];
        const float4 x3 = xf4[12u + k_l];
        const uint idx = base_idx + cur_g1;
        const uint ms_off = (base_ms_off + cur_g1) * padded_h_u + row_sg;
        device const uchar *dc_t = routed_dc + ulong(idx) * 512ul + ulong(rn_sg) * 32ul;
        const uint4 ms4 = *reinterpret_cast<device const uint4 *>(routed_dms + ms_off);
        const uint2 cw0 = reinterpret_cast<device const uint2 *>(dc_t + 0ul)[k_l];
        const uint2 cw1 = reinterpret_cast<device const uint2 *>(dc_t + 32ul)[k_l];
        const uint2 cw2 = reinterpret_cast<device const uint2 *>(dc_t + 64ul)[k_l];
        const uint2 cw3 = reinterpret_cast<device const uint2 *>(dc_t + 96ul)[k_l];
        b0 = as_type<float>((ms4.x & 0xFFFFu) << 16u) *
            moe9_mivfp4_dot16_f32_preloaded(cw0, moe9_mivfp4_decode_u4_h4(ms4.x), x0, x1, x2, x3, lut2);
        b1 = as_type<float>((ms4.y & 0xFFFFu) << 16u) *
            moe9_mivfp4_dot16_f32_preloaded(cw1, moe9_mivfp4_decode_u4_h4(ms4.y), x0, x1, x2, x3, lut2);
        b2 = as_type<float>((ms4.z & 0xFFFFu) << 16u) *
            moe9_mivfp4_dot16_f32_preloaded(cw2, moe9_mivfp4_decode_u4_h4(ms4.z), x0, x1, x2, x3, lut2);
        b3 = as_type<float>((ms4.w & 0xFFFFu) << 16u) *
            moe9_mivfp4_dot16_f32_preloaded(cw3, moe9_mivfp4_decode_u4_h4(ms4.w), x0, x1, x2, x3, lut2);
      }
      const float u0 = simd_sum(b0);
      const float u1 = simd_sum(b1);
      const float u2 = simd_sum(b2);
      const float u3 = simd_sum(b3);
      if (lane == 0u) {
        tg_rs[sg][0] += float(bfloat(float(bfloat(tg_v[sg][0] + u0)) * sc));
        tg_rs[sg][1] += float(bfloat(float(bfloat(tg_v[sg][1] + u1)) * sc));
        tg_rs[sg][2] += float(bfloat(float(bfloat(tg_v[sg][2] + u2)) * sc));
        tg_rs[sg][3] += float(bfloat(float(bfloat(tg_v[sg][3] + u3)) * sc));
      }
    }
  }
  if (lane == 0u) {
    const ulong row_off = ulong(b) * p.h + row_sg;
    delta_inout[row_off + 0ul] = bfloat(float(bfloat(tg_rs[sg][0])) + float(delta_inout[row_off + 0ul]));
    delta_inout[row_off + 1ul] = bfloat(float(bfloat(tg_rs[sg][1])) + float(delta_inout[row_off + 1ul]));
    delta_inout[row_off + 2ul] = bfloat(float(bfloat(tg_rs[sg][2])) + float(delta_inout[row_off + 2ul]));
    delta_inout[row_off + 3ul] = bfloat(float(bfloat(tg_rs[sg][3])) + float(delta_inout[row_off + 3ul]));
  }
}

// ============================================================================
// [MODEL:Qwen3.8-Flash-Next] Stage 5C Wave 2 Zero-Fence In-SRAM FWHT-64 Kernel
// (F=640, top_k=10: 64 rows / TG -> ZERO global atomics, ZERO seq_cst fences,
//  ZERO mid_bf16_u32 DRAM round-trips, 2x2 preloaded MIVFP4 weights)
// ============================================================================

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_moe11_mivfp4_gauss_q4_routed_swiglu_fwht64_t256_mlp2_k10_bt(
    device const bfloat *norm [[buffer(0)]],
    device const uint *route_ids [[buffer(1)]],
    device const uchar *routed_gc [[buffer(2)]],
    device const uint *routed_gms [[buffer(3)]],
    device float *mid_f32 [[buffer(4)]],
    constant Moe9GemmBtParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint b = tg.x / 10u;
  const uint slot = tg.x - b * 10u;
  const uint fg = tg.y;
  if (b >= p.rows || fg * 64u >= p.f) {
    return;
  }
  const uint exp_id = route_ids[ulong(b) * 10ul + slot];
  threadgroup half2 lut2[256];
  threadgroup bfloat tg_y[64];
  lut2[tid] = moe9_lut2_entry<1u>(tid);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  const uint groups = p.h >> 6u;
  const uint r_groups = p.routed_padded_k >> 6u;
  const uint padded_f = (p.f + 15u) & ~15u;
  const uint tiles_f = padded_f >> 4u;
  const ulong exp_ms_base = ulong(exp_id) * ulong(r_groups);
  const ulong n_r4 = ulong(padded_f >> 2u);
  const uint ms_g_stride = padded_f << 1u;
  device const bfloat *x_row = norm + ulong(b) * p.h;

  for (uint pass = 0u; pass < 2u; ++pass) {
    const uint eff_sg = pass * 8u + sg;
    const uint tile_n = fg * 4u + (eff_sg >> 2u);
    const uint rn0 = (eff_sg & 3u) * 4u;
    const uint row_sg = tile_n * 16u + rn0;
    const ulong tile_base =
        (ulong(exp_id) * ulong(tiles_f) + ulong(tile_n)) * ulong(r_groups);
    const ulong r4_sg = ulong(row_sg >> 2u);
    device const uchar *gc_base = routed_gc + tile_base * 1024ul + ulong(rn0) * 32ul;
    device const uint *ms_base = routed_gms + (exp_ms_base * n_r4 + r4_sg) * 8ul;

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
    for (uint cur_g = g_sub; cur_g < groups; cur_g += 8u) {
      device const bfloat4 *xb4 =
          reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
      const bfloat4 b0 = xb4[0u + k_l];
      const bfloat4 b1 = xb4[4u + k_l];
      const bfloat4 b2 = xb4[8u + k_l];
      const bfloat4 b3 = xb4[12u + k_l];
      device const uchar *gc_t = gc_base + ulong(cur_g) * 1024ul;
      device const uint *ms_t = ms_base + ulong(cur_g) * ulong(ms_g_stride);

      {
        const uint4 gp4 = *reinterpret_cast<device const uint4 *>(ms_t);
        const uint2 gcw0 = reinterpret_cast<device const uint2 *>(gc_t + 0ul)[k_l];
        const uint2 gcw1 = reinterpret_cast<device const uint2 *>(gc_t + 32ul)[k_l];
        ag0 = fma(as_type<float>((gp4.x & 0xFFFFu) << 16u),
                  moe9_mivfp4_dot16_bf4_preloaded(gcw0, moe9_mivfp4_decode_u4_h4(gp4.x), b0, b1, b2, b3, lut2), ag0);
        ag1 = fma(as_type<float>((gp4.y & 0xFFFFu) << 16u),
                  moe9_mivfp4_dot16_bf4_preloaded(gcw1, moe9_mivfp4_decode_u4_h4(gp4.y), b0, b1, b2, b3, lut2), ag1);
        const uint2 gcw2 = reinterpret_cast<device const uint2 *>(gc_t + 64ul)[k_l];
        const uint2 gcw3 = reinterpret_cast<device const uint2 *>(gc_t + 96ul)[k_l];
        ag2 = fma(as_type<float>((gp4.z & 0xFFFFu) << 16u),
                  moe9_mivfp4_dot16_bf4_preloaded(gcw2, moe9_mivfp4_decode_u4_h4(gp4.z), b0, b1, b2, b3, lut2), ag2);
        ag3 = fma(as_type<float>((gp4.w & 0xFFFFu) << 16u),
                  moe9_mivfp4_dot16_bf4_preloaded(gcw3, moe9_mivfp4_decode_u4_h4(gp4.w), b0, b1, b2, b3, lut2), ag3);
      }
      {
        const uint4 up4 = *reinterpret_cast<device const uint4 *>(ms_t + 4ul);
        const uint2 ucw0 = reinterpret_cast<device const uint2 *>(gc_t + 512ul + 0ul)[k_l];
        const uint2 ucw1 = reinterpret_cast<device const uint2 *>(gc_t + 512ul + 32ul)[k_l];
        au0 = fma(as_type<float>((up4.x & 0xFFFFu) << 16u),
                  moe9_mivfp4_dot16_bf4_preloaded(ucw0, moe9_mivfp4_decode_u4_h4(up4.x), b0, b1, b2, b3, lut2), au0);
        au1 = fma(as_type<float>((up4.y & 0xFFFFu) << 16u),
                  moe9_mivfp4_dot16_bf4_preloaded(ucw1, moe9_mivfp4_decode_u4_h4(up4.y), b0, b1, b2, b3, lut2), au1);
        const uint2 ucw2 = reinterpret_cast<device const uint2 *>(gc_t + 512ul + 64ul)[k_l];
        const uint2 ucw3 = reinterpret_cast<device const uint2 *>(gc_t + 512ul + 96ul)[k_l];
        au2 = fma(as_type<float>((up4.z & 0xFFFFu) << 16u),
                  moe9_mivfp4_dot16_bf4_preloaded(ucw2, moe9_mivfp4_decode_u4_h4(up4.z), b0, b1, b2, b3, lut2), au2);
        au3 = fma(as_type<float>((up4.w & 0xFFFFu) << 16u),
                  moe9_mivfp4_dot16_bf4_preloaded(ucw3, moe9_mivfp4_decode_u4_h4(up4.w), b0, b1, b2, b3, lut2), au3);
      }
    }
    const bfloat y0 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag0)))) * float(bfloat(simd_sum(au0))));
    const bfloat y1 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag1)))) * float(bfloat(simd_sum(au1))));
    const bfloat y2 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag2)))) * float(bfloat(simd_sum(au2))));
    const bfloat y3 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag3)))) * float(bfloat(simd_sum(au3))));
    if (lane == 0u) {
      const uint sg_base = eff_sg * 4u;
      tg_y[sg_base + 0u] = y0;
      tg_y[sg_base + 1u] = y1;
      tg_y[sg_base + 2u] = y2;
      tg_y[sg_base + 3u] = y3;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const uint k4 = lane & 3u;
    auto load_tg_bf4 = [&](uint q) -> float4 {
      const uint base = q * 4u;
      return float4(float(tg_y[base + 0u]), float(tg_y[base + 1u]),
                    float(tg_y[base + 2u]), float(tg_y[base + 3u]));
    };
    float4 x0 = load_tg_bf4(0u + k4);
    float4 x1 = load_tg_bf4(4u + k4);
    float4 x2 = load_tg_bf4(8u + k4);
    float4 x3 = load_tg_bf4(12u + k4);
    if ((p.flags & 4u) != 0u) {
      omlx_m5_fwht64_sub4_pi64_noscale(x0, x1, x2, x3, lane);
      x0 *= 0.125f;
      x1 *= 0.125f;
      x2 *= 0.125f;
      x3 *= 0.125f;
    }
    if (lane < 4u) {
      device float4 *dst4 = reinterpret_cast<device float4 *>(
          mid_f32 + ulong(b * 11u + slot) * p.f + ulong(fg) * 64ul);
      dst4[0u + lane] = x0;
      dst4[4u + lane] = x1;
      dst4[8u + lane] = x2;
      dst4[12u + lane] = x3;
    }
  }
}

// ============================================================================
// [MODEL:Qwen3.8-Flash-Next] Stage 5C Wave 3 1-Pass 128-bit uint4 10-Group Down
// (F=640, top_k=10: g_sub=0..9 in ONE pass, ZERO tg_v SRAM, 128-bit cw loads)
// ============================================================================

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_moe11_mivfp4_gauss_q4_routed_down_v4_add_r2_1pass_u4_k10_bt(
    device const float *mid_f32 [[buffer(0)]],
    device const uint *route_ids [[buffer(1)]],
    device const bfloat *route_scores [[buffer(2)]],
    device const uchar *routed_dc [[buffer(3)]],
    device const uint *routed_dms [[buffer(4)]],
    device bfloat *delta_inout [[buffer(5)]],
    constant Moe9GemmBtParams &p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup half2 lut2[256];
  threadgroup uint tg_exp[10];
  threadgroup float tg_score[10];
  threadgroup float tg_rs[4][2];
  const uint b = tg.x;
  const uint row_base = tg.y * 8u;
  if (b >= p.rows || row_base >= p.h) {
    return;
  }
  for (uint i = tid; i < 256u; i += 128u) {
    lut2[i] = moe9_lut2_entry<1u>(i);
  }
  if (tid < 10u) {
    const ulong r_idx = ulong(b) * 10ul + tid;
    tg_exp[tid] = route_ids[r_idx];
    tg_score[tid] = float(route_scores[r_idx]);
  }
  if (lane == 0u) {
    tg_rs[sg][0] = 0.0f;
    tg_rs[sg][1] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint tile_n = tg.y >> 1u;
  const uint rn_sg = (tg.y & 1u) * 8u + sg * 2u;
  const uint row_sg = row_base + sg * 2u;
  const uint g_sub = lane >> 1u;
  const uint k_half = lane & 1u;
  const uint k_l0 = k_half << 1u;
  const uint k_l1 = k_l0 | 1u;
  const uint r_groups = p.routed_padded_k >> 6u;
  const uint padded_h_u = (p.h + 15u) & ~15u;
  const uint tiles_h = padded_h_u >> 4u;

  #pragma clang loop unroll(disable)
  for (uint sl = 0u; sl < 10u; ++sl) {
    const uint exp_id = tg_exp[sl];
    const float sc = tg_score[sl];
    if (exp_id < p.num_experts && sc != 0.0f) {
      float v0 = 0.0f, v1 = 0.0f;
      if (g_sub < 10u) {
        const uint base_idx = (exp_id * tiles_h + tile_n) * r_groups;
        const uint base_ms_off = exp_id * r_groups;
        const uint idx = base_idx + g_sub;
        const uint ms_off = (base_ms_off + g_sub) * padded_h_u + row_sg;
        device const uchar *dc_t = routed_dc + ulong(idx) * 512ul + ulong(rn_sg) * 32ul;
        const uint2 ms2 = *reinterpret_cast<device const uint2 *>(routed_dms + ms_off);
        const uint4 cw0 = reinterpret_cast<device const uint4 *>(dc_t + 0ul)[k_half];
        const uint4 cw1 = reinterpret_cast<device const uint4 *>(dc_t + 32ul)[k_half];
        const half4 uh0 = moe9_mivfp4_decode_u4_h4(ms2.x);
        const half4 uh1 = moe9_mivfp4_decode_u4_h4(ms2.y);

        device const float4 *xf4 = reinterpret_cast<device const float4 *>(
            mid_f32 + ulong(b * 11u + sl) * 640ul + ulong(g_sub) * 64ul);
        const float4 xa0 = xf4[0u + k_l0];
        const float4 xa1 = xf4[4u + k_l0];
        const float4 xa2 = xf4[8u + k_l0];
        const float4 xa3 = xf4[12u + k_l0];
        const float4 xb0 = xf4[0u + k_l1];
        const float4 xb1 = xf4[4u + k_l1];
        const float4 xb2 = xf4[8u + k_l1];
        const float4 xb3 = xf4[12u + k_l1];

        const float d0 = moe9_mivfp4_dot16_f32_preloaded(cw0.xy, uh0, xa0, xa1, xa2, xa3, lut2) +
                         moe9_mivfp4_dot16_f32_preloaded(cw0.zw, uh0, xb0, xb1, xb2, xb3, lut2);
        const float d1 = moe9_mivfp4_dot16_f32_preloaded(cw1.xy, uh1, xa0, xa1, xa2, xa3, lut2) +
                         moe9_mivfp4_dot16_f32_preloaded(cw1.zw, uh1, xb0, xb1, xb2, xb3, lut2);
        v0 = as_type<float>((ms2.x & 0xFFFFu) << 16u) * d0;
        v1 = as_type<float>((ms2.y & 0xFFFFu) << 16u) * d1;
      }
      const float s0 = simd_sum(v0);
      const float s1 = simd_sum(v1);
      if (lane == 0u) {
        tg_rs[sg][0] += float(bfloat(float(bfloat(s0)) * sc));
        tg_rs[sg][1] += float(bfloat(float(bfloat(s1)) * sc));
      }
    }
  }
  if (lane == 0u && row_sg + 1u < p.h) {
    const ulong row_off = ulong(b) * p.h + row_sg;
    delta_inout[row_off + 0ul] = bfloat(float(bfloat(tg_rs[sg][0])) + float(delta_inout[row_off + 0ul]));
    delta_inout[row_off + 1ul] = bfloat(float(bfloat(tg_rs[sg][1])) + float(delta_inout[row_off + 1ul]));
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_moe11_mivfp4_gauss_q4_routed_down_v4_add_r4_1pass_u4_k10_bt(
    device const float *mid_f32 [[buffer(0)]],
    device const uint *route_ids [[buffer(1)]],
    device const bfloat *route_scores [[buffer(2)]],
    device const uchar *routed_dc [[buffer(3)]],
    device const uint *routed_dms [[buffer(4)]],
    device bfloat *delta_inout [[buffer(5)]],
    constant Moe9GemmBtParams &p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup half2 lut2[256];
  threadgroup uint tg_exp[10];
  threadgroup float tg_score[10];
  threadgroup float tg_rs[4][4];
  const uint b = tg.x;
  const uint row_base = tg.y * 16u;
  if (b >= p.rows || row_base >= p.h) {
    return;
  }
  for (uint i = tid; i < 256u; i += 128u) {
    lut2[i] = moe9_lut2_entry<1u>(i);
  }
  if (tid < 10u) {
    const ulong r_idx = ulong(b) * 10ul + tid;
    tg_exp[tid] = route_ids[r_idx];
    tg_score[tid] = float(route_scores[r_idx]);
  }
  if (lane == 0u) {
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
      tg_rs[sg][r] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint row_sg = row_base + sg * 4u;
  const uint tile_n = tg.y;
  const uint rn_sg = sg * 4u;
  const uint g_sub = lane >> 1u;
  const uint k_half = lane & 1u;
  const uint k_l0 = k_half << 1u;
  const uint k_l1 = k_l0 | 1u;
  const uint r_groups = p.routed_padded_k >> 6u;
  const uint padded_h_u = (p.h + 15u) & ~15u;
  const uint tiles_h = padded_h_u >> 4u;

  #pragma clang loop unroll(disable)
  for (uint sl = 0u; sl < 10u; ++sl) {
    const uint exp_id = tg_exp[sl];
    const float sc = tg_score[sl];
    if (exp_id < p.num_experts && sc != 0.0f) {
      float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
      if (g_sub < 10u) {
        const uint base_idx = (exp_id * tiles_h + tile_n) * r_groups;
        const uint base_ms_off = exp_id * r_groups;
        const uint idx = base_idx + g_sub;
        const uint ms_off = (base_ms_off + g_sub) * padded_h_u + row_sg;
        device const uchar *dc_t = routed_dc + ulong(idx) * 512ul + ulong(rn_sg) * 32ul;
        const uint4 ms4 = *reinterpret_cast<device const uint4 *>(routed_dms + ms_off);
        const uint4 cw0 = reinterpret_cast<device const uint4 *>(dc_t + 0ul)[k_half];
        const uint4 cw1 = reinterpret_cast<device const uint4 *>(dc_t + 32ul)[k_half];
        const uint4 cw2 = reinterpret_cast<device const uint4 *>(dc_t + 64ul)[k_half];
        const uint4 cw3 = reinterpret_cast<device const uint4 *>(dc_t + 96ul)[k_half];

        device const float4 *xf4 = reinterpret_cast<device const float4 *>(
            mid_f32 + ulong(b * 11u + sl) * 640ul + ulong(g_sub) * 64ul);
        {
          const float4 x0 = xf4[0u + k_l0];
          const float4 x1 = xf4[4u + k_l0];
          const float4 x2 = xf4[8u + k_l0];
          const float4 x3 = xf4[12u + k_l0];
          v0 = moe9_mivfp4_dot16_f32_preloaded(cw0.xy, moe9_mivfp4_decode_u4_h4(ms4.x), x0, x1, x2, x3, lut2);
          v1 = moe9_mivfp4_dot16_f32_preloaded(cw1.xy, moe9_mivfp4_decode_u4_h4(ms4.y), x0, x1, x2, x3, lut2);
          v2 = moe9_mivfp4_dot16_f32_preloaded(cw2.xy, moe9_mivfp4_decode_u4_h4(ms4.z), x0, x1, x2, x3, lut2);
          v3 = moe9_mivfp4_dot16_f32_preloaded(cw3.xy, moe9_mivfp4_decode_u4_h4(ms4.w), x0, x1, x2, x3, lut2);
        }
        {
          const float4 x0 = xf4[0u + k_l1];
          const float4 x1 = xf4[4u + k_l1];
          const float4 x2 = xf4[8u + k_l1];
          const float4 x3 = xf4[12u + k_l1];
          v0 += moe9_mivfp4_dot16_f32_preloaded(cw0.zw, moe9_mivfp4_decode_u4_h4(ms4.x), x0, x1, x2, x3, lut2);
          v1 += moe9_mivfp4_dot16_f32_preloaded(cw1.zw, moe9_mivfp4_decode_u4_h4(ms4.y), x0, x1, x2, x3, lut2);
          v2 += moe9_mivfp4_dot16_f32_preloaded(cw2.zw, moe9_mivfp4_decode_u4_h4(ms4.z), x0, x1, x2, x3, lut2);
          v3 += moe9_mivfp4_dot16_f32_preloaded(cw3.zw, moe9_mivfp4_decode_u4_h4(ms4.w), x0, x1, x2, x3, lut2);
        }
        v0 *= as_type<float>((ms4.x & 0xFFFFu) << 16u);
        v1 *= as_type<float>((ms4.y & 0xFFFFu) << 16u);
        v2 *= as_type<float>((ms4.z & 0xFFFFu) << 16u);
        v3 *= as_type<float>((ms4.w & 0xFFFFu) << 16u);
      }
      const float s0 = simd_sum(v0);
      const float s1 = simd_sum(v1);
      const float s2 = simd_sum(v2);
      const float s3 = simd_sum(v3);
      if (lane == 0u) {
        tg_rs[sg][0] += float(bfloat(float(bfloat(s0)) * sc));
        tg_rs[sg][1] += float(bfloat(float(bfloat(s1)) * sc));
        tg_rs[sg][2] += float(bfloat(float(bfloat(s2)) * sc));
        tg_rs[sg][3] += float(bfloat(float(bfloat(s3)) * sc));
      }
    }
  }
  if (lane == 0u) {
    const ulong row_off = ulong(b) * p.h + row_sg;
    delta_inout[row_off + 0ul] = bfloat(float(bfloat(tg_rs[sg][0])) + float(delta_inout[row_off + 0ul]));
    delta_inout[row_off + 1ul] = bfloat(float(bfloat(tg_rs[sg][1])) + float(delta_inout[row_off + 1ul]));
    delta_inout[row_off + 2ul] = bfloat(float(bfloat(tg_rs[sg][2])) + float(delta_inout[row_off + 2ul]));
    delta_inout[row_off + 3ul] = bfloat(float(bfloat(tg_rs[sg][3])) + float(delta_inout[row_off + 3ul]));
  }
}

// [MODEL:Qwen3.8-Flash-Next] Low-GPR (2-rows/SG -> 8-rows/TG, 2x TGs) 2-way preloaded
// routed down_v4_add candidate for F=640, top_k=10 (0-ULP bit-exact to r4_mlp4).
[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_moe11_mivfp4_gauss_q4_routed_down_v4_add_r2_mlp2_s4_k10_bt(
    device const float *mid_f32 [[buffer(0)]],
    device const uint *route_ids [[buffer(1)]],
    device const bfloat *route_scores [[buffer(2)]],
    device const uchar *routed_dc [[buffer(3)]],
    device const uint *routed_dms [[buffer(4)]],
    device bfloat *delta_inout [[buffer(5)]],
    constant Moe9GemmBtParams &p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup half2 lut2[256];
  threadgroup uint tg_exp[10];
  threadgroup float tg_score[10];
  threadgroup float tg_v[4][2];
  threadgroup float tg_rs[4][2];
  const uint b = tg.x;
  const uint row_base = tg.y * 8u;
  if (b >= p.rows || row_base >= p.h) {
    return;
  }
  for (uint i = tid; i < 256u; i += 128u) {
    lut2[i] = moe9_lut2_entry<1u>(i);
  }
  if (tid < 10u) {
    const ulong r_idx = ulong(b) * 10ul + tid;
    tg_exp[tid] = route_ids[r_idx];
    tg_score[tid] = float(route_scores[r_idx]);
  }
  if (lane == 0u) {
    tg_rs[sg][0] = 0.0f;
    tg_rs[sg][1] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint tile_n = tg.y >> 1u;
  const uint rn_sg = (tg.y & 1u) * 8u + sg * 2u;
  const uint row_sg = row_base + sg * 2u;
  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  const uint r_groups = p.routed_padded_k >> 6u;
  const uint padded_h_u = (p.h + 15u) & ~15u;
  const uint tiles_h = padded_h_u >> 4u;

  #pragma clang loop unroll(disable)
  for (uint sl = 0u; sl < 10u; ++sl) {
    const uint exp_id = tg_exp[sl];
    const float sc = tg_score[sl];
    if (exp_id < p.num_experts && sc != 0.0f) {
      const uint base_idx = (exp_id * tiles_h + tile_n) * r_groups;
      const uint base_ms_off = exp_id * r_groups;
      {
        device const float4 *xf4 = reinterpret_cast<device const float4 *>(
            mid_f32 + ulong(b * 11u + sl) * 640ul + ulong(g_sub) * 64ul);
        const float4 x0 = xf4[0u + k_l];
        const float4 x1 = xf4[4u + k_l];
        const float4 x2 = xf4[8u + k_l];
        const float4 x3 = xf4[12u + k_l];
        const uint idx = base_idx + g_sub;
        const uint ms_off = (base_ms_off + g_sub) * padded_h_u + row_sg;
        device const uchar *dc_t = routed_dc + ulong(idx) * 512ul + ulong(rn_sg) * 32ul;
        const uint2 ms2 = *reinterpret_cast<device const uint2 *>(routed_dms + ms_off);
        const uint2 cw0 = reinterpret_cast<device const uint2 *>(dc_t + 0ul)[k_l];
        const uint2 cw1 = reinterpret_cast<device const uint2 *>(dc_t + 32ul)[k_l];
        const float v0 = simd_sum(as_type<float>((ms2.x & 0xFFFFu) << 16u) *
            moe9_mivfp4_dot16_f32_preloaded(cw0, moe9_mivfp4_decode_u4_h4(ms2.x), x0, x1, x2, x3, lut2));
        const float v1 = simd_sum(as_type<float>((ms2.y & 0xFFFFu) << 16u) *
            moe9_mivfp4_dot16_f32_preloaded(cw1, moe9_mivfp4_decode_u4_h4(ms2.y), x0, x1, x2, x3, lut2));
        if (lane == 0u) {
          tg_v[sg][0] = v0;
          tg_v[sg][1] = v1;
        }
      }
      float b0 = 0.0f, b1 = 0.0f;
      if (g_sub < 2u) {
        const uint cur_g1 = g_sub + 8u;
        device const float4 *xf4 = reinterpret_cast<device const float4 *>(
            mid_f32 + ulong(b * 11u + sl) * 640ul + ulong(cur_g1) * 64ul);
        const float4 x0 = xf4[0u + k_l];
        const float4 x1 = xf4[4u + k_l];
        const float4 x2 = xf4[8u + k_l];
        const float4 x3 = xf4[12u + k_l];
        const uint idx = base_idx + cur_g1;
        const uint ms_off = (base_ms_off + cur_g1) * padded_h_u + row_sg;
        device const uchar *dc_t = routed_dc + ulong(idx) * 512ul + ulong(rn_sg) * 32ul;
        const uint2 ms2 = *reinterpret_cast<device const uint2 *>(routed_dms + ms_off);
        const uint2 cw0 = reinterpret_cast<device const uint2 *>(dc_t + 0ul)[k_l];
        const uint2 cw1 = reinterpret_cast<device const uint2 *>(dc_t + 32ul)[k_l];
        b0 = as_type<float>((ms2.x & 0xFFFFu) << 16u) *
            moe9_mivfp4_dot16_f32_preloaded(cw0, moe9_mivfp4_decode_u4_h4(ms2.x), x0, x1, x2, x3, lut2);
        b1 = as_type<float>((ms2.y & 0xFFFFu) << 16u) *
            moe9_mivfp4_dot16_f32_preloaded(cw1, moe9_mivfp4_decode_u4_h4(ms2.y), x0, x1, x2, x3, lut2);
      }
      const float u0 = simd_sum(b0);
      const float u1 = simd_sum(b1);
      if (lane == 0u) {
        tg_rs[sg][0] += float(bfloat(float(bfloat(tg_v[sg][0] + u0)) * sc));
        tg_rs[sg][1] += float(bfloat(float(bfloat(tg_v[sg][1] + u1)) * sc));
      }
    }
  }
  if (lane == 0u && row_sg + 1u < p.h) {
    const ulong row_off = ulong(b) * p.h + row_sg;
    delta_inout[row_off + 0ul] = bfloat(float(bfloat(tg_rs[sg][0])) + float(delta_inout[row_off + 0ul]));
    delta_inout[row_off + 1ul] = bfloat(float(bfloat(tg_rs[sg][1])) + float(delta_inout[row_off + 1ul]));
  }
}

// ============================================================================
// [MODEL:Qwen3.8-Flash-Next] Stage 2 v3 Zero-Tail-Wave T=1 Shared Kernel (128t x 40 tiles)
// ============================================================================

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_moe11_mivfp4_gauss_q4_shared_swiglu_fwht_t128_a4_bt(
    device const bfloat *norm [[buffer(0)]],
    device const uchar *shared_gc [[buffer(1)]],
    device const uint *shared_gms [[buffer(2)]],
    device const uchar *shared_uc [[buffer(3)]],
    device const uint *shared_ums [[buffer(4)]],
    device atomic_uint *mid_bf16_u32 [[buffer(5)]],
    device atomic_uint *sync_ctr [[buffer(6)]],
    device float *mid_f32 [[buffer(7)]],
    constant Moe9GemmBtParams &p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint b = tg.x;
  const uint tile_n = tg.y;
  const uint tg_row0 = tile_n * 16u;
  if (b >= p.rows || tg_row0 >= p.f) {
    return;
  }
  threadgroup half2 lut2[256];
  for (uint i = tid; i < 256u; i += 128u) {
    lut2[i] = moe9_lut2_entry<1u>(i);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint row_sg = tg_row0 + sg * 4u;
  const uint rn0 = sg * 4u;
  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  const uint groups = p.h >> 6u;
  const uint s_groups = p.shared_padded_k >> 6u;
  const uint padded_f = (p.f + 15u) & ~15u;
  device const bfloat *x_row = norm + ulong(b) * p.h;
  const ulong tile_base = ulong(tile_n) * ulong(s_groups);
  device const uchar *gc_base = shared_gc + tile_base * 512ul + ulong(rn0) * 32ul;
  device const uchar *uc_base = shared_uc + tile_base * 512ul + ulong(rn0) * 32ul;
  device const uint *gms_base = shared_gms + ulong(row_sg);
  device const uint *ums_base = shared_ums + ulong(row_sg);

  float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint cur_g = g_sub; cur_g < groups; cur_g += 8u) {
    device const bfloat4 *xb4 =
        reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
    const bfloat4 b0 = xb4[0u + k_l];
    const bfloat4 b1 = xb4[4u + k_l];
    const bfloat4 b2 = xb4[8u + k_l];
    const bfloat4 b3 = xb4[12u + k_l];
    const ulong c_off = ulong(cur_g) * 512ul;
    const ulong ms_off = ulong(cur_g) * ulong(padded_f);
    #pragma clang loop unroll(disable)
    for (uint r = 0u; r < 4u; ++r) {
      const uint gp = gms_base[ms_off + r];
      ag[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                  moe9_mivfp4_dot16_bf4_lut_pi64(gc_base + c_off + ulong(r) * 32ul, k_l, gp, b0, b1, b2, b3, lut2), ag[r]);
      const uint up = ums_base[ms_off + r];
      au[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                  moe9_mivfp4_dot16_bf4_lut_pi64(uc_base + c_off + ulong(r) * 32ul, k_l, up, b0, b1, b2, b3, lut2), au[r]);
    }
  }

  const bfloat y0 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag[0])))) * float(bfloat(simd_sum(au[0]))));
  const bfloat y1 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag[1])))) * float(bfloat(simd_sum(au[1]))));
  const bfloat y2 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag[2])))) * float(bfloat(simd_sum(au[2]))));
  const bfloat y3 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag[3])))) * float(bfloat(simd_sum(au[3]))));
  const ulong slot_off_u32 = ulong(b * 11u + 10u) * ulong(p.f >> 1u);
  if (lane == 0u) {
    const uint u0 = uint(as_type<ushort>(y0)) | (uint(as_type<ushort>(y1)) << 16u);
    const uint u1 = uint(as_type<ushort>(y2)) | (uint(as_type<ushort>(y3)) << 16u);
    const ulong dst_u = slot_off_u32 + ulong(row_sg >> 1u);
    atomic_store_explicit(&mid_bf16_u32[dst_u + 0ul], u0, memory_order_relaxed);
    atomic_store_explicit(&mid_bf16_u32[dst_u + 1ul], u1, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_device);

  uint is_last = 0u;
  const uint fg = tile_n >> 2u;
  const uint ctr_idx = (800u + b * 10u + fg) * 16u;
  if (sg == 0u && lane == 0u) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (atomic_fetch_add_explicit(&sync_ctr[ctr_idx], 1u, memory_order_acq_rel, mem_flags::mem_device) == 3u) {
      is_last = 1u;
    }
  }
  if (sg == 0u) {
    is_last = simd_broadcast_first(is_last);
    if (is_last != 0u) {
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
      if (lane == 0u) {
        atomic_store_explicit(&sync_ctr[ctr_idx], 0u, memory_order_relaxed);
      }
      const uint k4 = lane & 3u;
      const ulong blk_u = slot_off_u32 + ulong(fg) * 32ul;
      float4 x0 = moe9_q4_load_bf4_atomic(mid_bf16_u32, blk_u, 0u + k4);
      float4 x1 = moe9_q4_load_bf4_atomic(mid_bf16_u32, blk_u, 4u + k4);
      float4 x2 = moe9_q4_load_bf4_atomic(mid_bf16_u32, blk_u, 8u + k4);
      float4 x3 = moe9_q4_load_bf4_atomic(mid_bf16_u32, blk_u, 12u + k4);
      if ((p.flags & 8u) != 0u) {
        omlx_m5_fwht64_sub4_pi64_noscale(x0, x1, x2, x3, lane);
        x0 *= 0.125f;
        x1 *= 0.125f;
        x2 *= 0.125f;
        x3 *= 0.125f;
      }
      if (lane < 4u) {
        device float4 *dst4 = reinterpret_cast<device float4 *>(
            mid_f32 + ulong(b * 11u + 10u) * p.f + ulong(fg) * 64ul);
        dst4[0u + lane] = x0;
        dst4[4u + lane] = x1;
        dst4[8u + lane] = x2;
        dst4[12u + lane] = x3;
      }
    }
  }
}
