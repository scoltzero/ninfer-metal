// [MODEL:DeepSeek-V4.1-Flash] Stage 5 Pure-Decode MIVT2.5e Metal 4 Kernels (WI5.1).
// TG SRAM strictly <= 8,192 B (actual <= 1,024 B).
// Uses winning `v3` direct-register FP32 decode variant selected by M5 Ultra cold-DRAM arbitrage (`4lane` & `1lane` pruned).

#include "mivt_common.h"

struct MivtRmsRht64Params {
  uint rows;
  uint k_dim;
  uint padded_k;
  uint has_norm;
  uint has_isign;
  uint isign_stride_bytes; // 0 => shared row-0 isign across all rows
  float eps;
};

struct MivtDecodeGateUpParams {
  uint num_active;
  uint nt;                 // inter / 16 (2304 -> 144)
  uint kt;                 // hidden / 16 (5120 -> 320)
  uint kt_groups;          // kt / 4 (80)
  uint n_dim;              // inter (2304)
  uint padded_k;           // hidden (5120)
  ulong expert_stride_u32; // per-expert uint32 stride of w1/w3
  uint osign_stride_bytes; // padded_n / 8
  uint w2_isign_stride_bytes; // padded_inter / 8 (0 => shared per layer)
  uint inter_blocks;       // inter / 64 (36)
  float swiglu_limit;      // 10.0f
};

struct MivtDecodeDownParams {
  uint top_k;
  uint nt;                 // hidden / 16 (5120 -> 320)
  uint kt;                 // inter / 16 (2304 -> 144)
  uint kt_groups;          // kt / 4 (36)
  uint n_dim;              // hidden (5120)
  uint padded_k;           // inter (2304)
  ulong expert_stride_u32; // per-expert uint32 stride of w2
  uint osign_stride_bytes; // padded_n / 8
  uint mid_xsum_blocks;    // inter / 64 (36) if >0, else 1 scalar xsum per slot
  uint has_shared;
  uint has_residual;
};

// 256t (8-SG) RMSNorm (optional) + isign + FWHT-64 + exact row sum -> (x_rot, xsum).
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_mivt_rmsnorm_rht64_f32(
    const device float *x [[buffer(0)]],
    const device float *norm_w [[buffer(1)]],
    const device uchar *tq_isign [[buffer(2)]],
    device float *x_rot [[buffer(3)]],
    device float *xsum [[buffer(4)]],
    constant MivtRmsRht64Params &p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (tg_id >= p.rows) {
    return;
  }
  threadgroup float tg_scratch[8];
  const uint row = tg_id;
  const ulong x_base = ulong(row) * ulong(p.k_dim);
  const ulong xr_base = ulong(row) * ulong(p.padded_k);
  const ulong isign_base =
      (p.has_isign != 0u && p.isign_stride_bytes != 0u)
          ? ulong(row) * ulong(p.isign_stride_bytes)
          : 0ul;

  float rstd = 1.0f;
  if (p.has_norm != 0u) {
    float ss = 0.0f;
    for (uint col = tid; col < p.k_dim; col += 256u) {
      const float v = x[x_base + col];
      ss += v * v;
    }
    const float sg_ss = simd_sum(ss);
    if (lane == 0u) {
      tg_scratch[sg] = sg_ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      float tot = (lane < 8u) ? tg_scratch[lane] : 0.0f;
      tot = simd_sum(tot);
      if (lane == 0u) {
        tg_scratch[0] = rsqrt(tot / float(p.k_dim) + p.eps);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    rstd = tg_scratch[0];
  }

  const uint n_blocks = p.padded_k / 64u;
  float local_sum = 0.0f;
  for (uint g = sg; g < n_blocks; g += 8u) {
    const uint k0 = g * 64u + lane * 2u;
    const uint k1 = k0 + 1u;
    float v0 = (k0 < p.k_dim) ? x[x_base + k0] : 0.0f;
    float v1 = (k1 < p.k_dim) ? x[x_base + k1] : 0.0f;
    if (p.has_norm != 0u) {
      v0 *= rstd * ((k0 < p.k_dim) ? norm_w[k0] : 0.0f);
      v1 *= rstd * ((k1 < p.k_dim) ? norm_w[k1] : 0.0f);
    }
    if (p.has_isign != 0u) {
      v0 *= mivt_read_bitmask_sign(tq_isign, isign_base, k0);
      v1 *= mivt_read_bitmask_sign(tq_isign, isign_base, k1);
    }
    omlx_m5_fwht64_sg32(v0, v1, lane);
    x_rot[xr_base + k0] = v0;
    x_rot[xr_base + k1] = v1;
    local_sum += v0 + v1;
  }

  const float sg_sum = simd_sum(local_sum);
  if (lane == 0u) {
    tg_scratch[sg] = sg_sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float tot = (lane < 8u) ? tg_scratch[lane] : 0.0f;
    tot = simd_sum(tot);
    if (lane == 0u) {
      xsum[row] = tot;
    }
  }
}

// ============================================================================
// S3-A Winner: V3 Direct-Register FP32 Decode Kernels
// Zero TG weight staging, zero K-loop barriers, zero simd_shuffle in K-loop,
// 100% compile-time folded bit offsets, 0 B Apple10 register spill.
// Cold-DRAM M5U 763B: GU t3 759.5/956.9/1005.6 GB/s (E=6/23/35),
//                     GU t2p5 707.4/881.2/926.6 GB/s,
//                     DN AR 618.8 GB/s, DN List 935.3/986.2 GB/s.
// ============================================================================
template <uint WGroups, uint KS, uint WWords>
inline void mivt_direct_accum_sub_f32(
    const device uint *tq_words,
    ulong tile_g_u32,
    uint sub,
    const device float *x_sub,
    thread float (&acc)[16]) {
  uint4 wbuf[WGroups];
  #pragma clang loop unroll(full)
  for (uint q4 = 0u; q4 < WGroups; ++q4) {
    wbuf[q4] = *reinterpret_cast<const device uint4 *>(
        tq_words + tile_g_u32 + ((ulong(q4) * 4ul + ulong(sub)) * 4ul));
  }
  #pragma clang loop unroll(full)
  for (uint ql = 0u; ql < 4u; ++ql) {
    const float4 xf = *reinterpret_cast<const device float4 *>(x_sub + ql * 4u);
    #pragma clang loop unroll(full)
    for (uint rl = 0u; rl < 16u; ++rl) {
      const uint bp = (rl * 4u + ql) * KS;
      const uint wi = bp >> 5u;
      const uint bo = bp & 31u;
      const uint w0 = wbuf[wi >> 2u][wi & 3u];
      uint st;
      if (bo == 0u) {
        st = w0 & 0xFFFFu;
      } else {
        const uint wi1 = (wi + 1u == WWords) ? 0u : (wi + 1u);
        const uint w1 = wbuf[wi1 >> 2u][wi1 & 3u];
        st = ((w0 >> bo) | (w1 << (32u - bo))) & 0xFFFFu;
      }
      acc[rl] += dot(mivt_syav_decode_quad_s8_f4(st, ql), xf);
    }
  }
}

#define DEFINE_MIVT_DECODE_GATE_UP_V3(NAME, FMT_ID)                            \
  [[max_total_threads_per_threadgroup(256)]]                                   \
  kernel void NAME(                                                            \
      const device uint *tq_words_w1 [[buffer(0)]],                            \
      const device half *tq_rscale_w1 [[buffer(1)]],                           \
      const device uchar *tq_osign_w1 [[buffer(2)]],                           \
      const device uint *tq_words_w3 [[buffer(3)]],                            \
      const device half *tq_rscale_w3 [[buffer(4)]],                           \
      const device uchar *tq_osign_w3 [[buffer(5)]],                           \
      const device uchar *tq_isign_w2 [[buffer(6)]],                           \
      const device float *x_rot [[buffer(7)]],                                 \
      const device float *xsum_buf [[buffer(8)]],                              \
      const device uint *expert_ids [[buffer(9)]],                             \
      device float *mid_rot [[buffer(10)]],                                    \
      device float *mid_block_xsum [[buffer(11)]],                             \
      constant MivtDecodeGateUpParams &p [[buffer(12)]],                       \
      uint tg_id [[threadgroup_position_in_grid]],                             \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]]) {                            \
    constexpr uint kKs = MivtFormatTraits<FMT_ID>::kKs;                        \
    constexpr uint kWW = MivtFormatTraits<FMT_ID>::kWordsPerTile;              \
    constexpr uint kWG = MivtFormatTraits<FMT_ID>::kWordGroups;                \
    constexpr float kUnit = MivtFormatTraits<FMT_ID>::kUnit;                   \
    const uint blocks_per_slot = p.nt / 4u;                                    \
    const uint slot = tg_id / blocks_per_slot;                                 \
    const uint tn4 = tg_id % blocks_per_slot;                                  \
    if (slot >= p.num_active) {                                                \
      return;                                                                  \
    }                                                                          \
    const uint tn_local = sg >> 1u;                                            \
    const uint k_split = sg & 1u;                                              \
    const uint e_id = expert_ids[slot];                                        \
    const uint tn = tn4 * 4u + tn_local;                                       \
    const uint is_w3 = lane >> 4u;                                             \
    const uint sub = lane & 3u;                                                \
    const uint g_lane = (lane >> 2u) & 3u;                                     \
    const device uint *src_w = (is_w3 == 0u) ? tq_words_w1 : tq_words_w3;      \
    float acc[16];                                                             \
    _Pragma("unroll")                                                          \
    for (uint r = 0u; r < 16u; ++r) {                                          \
      acc[r] = 0.0f;                                                           \
    }                                                                          \
    if (tn < p.nt) {                                                           \
      const ulong tile_g_base =                                                \
          ulong(e_id) * p.expert_stride_u32 +                                  \
          ulong(tn) * ulong(p.kt_groups) * ulong(kWG) * 16ul;                  \
      for (uint g = k_split * 4u + g_lane; g < p.kt_groups; g += 8u) {         \
        const ulong base_g = tile_g_base + ulong(g) * ulong(kWG) * 16ul;       \
        mivt_direct_accum_sub_f32<kWG, kKs, kWW>(                              \
            src_w, base_g, sub, x_rot + g * 64u + sub * 16u, acc);             \
      }                                                                        \
    }                                                                          \
    _Pragma("unroll")                                                          \
    for (uint d = 0u; d < 4u; ++d) {                                           \
      const ushort m = ushort(1u << d);                                        \
      _Pragma("unroll")                                                        \
      for (uint r = 0u; r < 16u; ++r) {                                        \
        acc[r] += simd_shuffle_xor(acc[r], m);                                 \
      }                                                                        \
    }                                                                          \
    threadgroup float tg_g[4][2][16];                                          \
    threadgroup float tg_u[4][2][16];                                          \
    threadgroup float tg_mid[64];                                              \
    if ((lane & 15u) == 0u) {                                                  \
      if (is_w3 == 0u) {                                                       \
        _Pragma("unroll")                                                      \
        for (uint r = 0u; r < 16u; ++r) tg_g[tn_local][k_split][r] = acc[r];   \
      } else {                                                                 \
        _Pragma("unroll")                                                      \
        for (uint r = 0u; r < 16u; ++r) tg_u[tn_local][k_split][r] = acc[r];   \
      }                                                                        \
    }                                                                          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    if (k_split == 0u && lane < 16u && tn < p.nt) {                            \
      const float gs = tg_g[tn_local][0][lane] + tg_g[tn_local][1][lane];      \
      const float us = tg_u[tn_local][0][lane] + tg_u[tn_local][1][lane];      \
      const uint out_r = tn * 16u + lane;                                      \
      const ulong rs_idx = ulong(e_id) * ulong(p.n_dim) + ulong(out_r);        \
      const float xsum = xsum_buf[0];                                          \
      float gv = float(tq_rscale_w1[rs_idx]) * kUnit *                         \
                 fma(kMivtSyAvDeltaC, xsum, gs);                               \
      float uv = float(tq_rscale_w3[rs_idx]) * kUnit *                         \
                 fma(kMivtSyAvDeltaC, xsum, us);                               \
      gv = mivt_fwht16_lane16(gv, lane);                                       \
      uv = mivt_fwht16_lane16(uv, lane);                                       \
      const ulong os_off = ulong(e_id) * ulong(p.osign_stride_bytes);          \
      gv *= mivt_read_bitmask_sign(tq_osign_w1, os_off, out_r);                \
      uv *= mivt_read_bitmask_sign(tq_osign_w3, os_off, out_r);                \
      const float swi = mivt_dsv41_clamped_swiglu(gv, uv, p.swiglu_limit);     \
      const ulong w2_is_off = (p.w2_isign_stride_bytes == 0u)                  \
                                  ? 0ul                                        \
                                  : ulong(e_id) * ulong(p.w2_isign_stride_bytes); \
      tg_mid[tn_local * 16u + lane] =                                          \
          swi * mivt_read_bitmask_sign(tq_isign_w2, w2_is_off, out_r);         \
    }                                                                          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    if (sg == 0u) {                                                            \
      float v0 = tg_mid[lane * 2u + 0u];                                       \
      float v1 = tg_mid[lane * 2u + 1u];                                       \
      omlx_m5_fwht64_sg32(v0, v1, lane);                                       \
      const ulong mid_base =                                                   \
          ulong(slot) * ulong(p.n_dim) + ulong(tn4 * 64u) + ulong(lane * 2u);  \
      mid_rot[mid_base + 0ul] = v0;                                            \
      mid_rot[mid_base + 1ul] = v1;                                            \
      const float blk_sum = simd_sum(v0 + v1);                                 \
      if (lane == 0u) {                                                        \
        mid_block_xsum[ulong(slot) * ulong(p.inter_blocks) + ulong(tn4)] =     \
            blk_sum;                                                           \
      }                                                                        \
    }                                                                          \
  }

// Down AR V3 (192t = 6 SGs, generalized top_k via `s = sg; s < top_k; s += 6u`).
#define DEFINE_MIVT_DECODE_DOWN_REDUCE_V3(NAME, FMT_ID)                        \
  [[max_total_threads_per_threadgroup(192)]]                                   \
  kernel void NAME(                                                            \
      const device uint *tq_words_w2 [[buffer(0)]],                            \
      const device half *tq_rscale_w2 [[buffer(1)]],                           \
      const device uchar *tq_osign_w2 [[buffer(2)]],                           \
      const device float *mid_rot [[buffer(3)]],                               \
      const device float *mid_xsum [[buffer(4)]],                              \
      const device uint *expert_ids [[buffer(5)]],                             \
      const device float *route_weights [[buffer(6)]],                         \
      const device float *shared_out [[buffer(7)]],                            \
      const device float *residual [[buffer(8)]],                              \
      device float *y_out [[buffer(9)]],                                       \
      constant MivtDecodeDownParams &p [[buffer(10)]],                         \
      uint tn [[threadgroup_position_in_grid]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]]) {                            \
    constexpr uint kKs = MivtFormatTraits<FMT_ID>::kKs;                        \
    constexpr uint kWW = MivtFormatTraits<FMT_ID>::kWordsPerTile;              \
    constexpr uint kWG = MivtFormatTraits<FMT_ID>::kWordGroups;                \
    constexpr float kUnit = MivtFormatTraits<FMT_ID>::kUnit;                   \
    if (tn >= p.nt) {                                                          \
      return;                                                                  \
    }                                                                          \
    const uint sub = lane & 3u;                                                \
    const uint g_lane = lane >> 2u;                                            \
    threadgroup float tg_acc[6][16];                                           \
    threadgroup float tg_z[6][16];                                             \
    float sg_total = 0.0f;                                                     \
    for (uint s = sg; s < p.top_k; s += 6u) {                                  \
      const uint e_id = expert_ids[s];                                         \
      const float rw = route_weights[s];                                       \
      const device float *xr = mid_rot + ulong(s) * ulong(p.padded_k);         \
      const ulong tile_g_base =                                                \
          ulong(e_id) * p.expert_stride_u32 +                                  \
          ulong(tn) * ulong(p.kt_groups) * ulong(kWG) * 16ul;                  \
      float acc[16];                                                           \
      _Pragma("unroll")                                                        \
      for (uint r = 0u; r < 16u; ++r) {                                        \
        acc[r] = 0.0f;                                                         \
      }                                                                        \
      for (uint g = g_lane; g < p.kt_groups; g += 8u) {                        \
        const ulong base_g = tile_g_base + ulong(g) * ulong(kWG) * 16ul;       \
        mivt_direct_accum_sub_f32<kWG, kKs, kWW>(                              \
            tq_words_w2, base_g, sub, xr + g * 64u + sub * 16u, acc);          \
      }                                                                        \
      _Pragma("unroll")                                                        \
      for (uint d = 0u; d < 5u; ++d) {                                         \
        const ushort m = ushort(1u << d);                                      \
        _Pragma("unroll")                                                      \
        for (uint r = 0u; r < 16u; ++r) {                                      \
          acc[r] += simd_shuffle_xor(acc[r], m);                               \
        }                                                                      \
      }                                                                        \
      float slot_xsum = 0.0f;                                                  \
      if (p.mid_xsum_blocks > 0u) {                                            \
        const ulong xb = ulong(s) * ulong(p.mid_xsum_blocks);                  \
        float xs = 0.0f;                                                       \
        for (uint b = lane; b < p.mid_xsum_blocks; b += 32u) {                 \
          xs += mid_xsum[xb + b];                                              \
        }                                                                      \
        slot_xsum = simd_sum(xs);                                              \
      } else if (lane < 16u) {                                                 \
        slot_xsum = mid_xsum[s];                                               \
      }                                                                        \
      if (lane == 0u) {                                                        \
        _Pragma("unroll")                                                      \
        for (uint r = 0u; r < 16u; ++r) tg_acc[sg][r] = acc[r];                \
      }                                                                        \
      simdgroup_barrier(mem_flags::mem_threadgroup);                           \
      if (lane < 16u) {                                                        \
        const uint out_r = tn * 16u + lane;                                    \
        const ulong rs_idx = ulong(e_id) * ulong(p.n_dim) + ulong(out_r);      \
        float z = float(tq_rscale_w2[rs_idx]) * kUnit *                        \
                  fma(kMivtSyAvDeltaC, slot_xsum, tg_acc[sg][lane]);           \
        z = mivt_fwht16_lane16(z, lane);                                       \
        const ulong os_off = ulong(e_id) * ulong(p.osign_stride_bytes);        \
        z *= mivt_read_bitmask_sign(tq_osign_w2, os_off, out_r);               \
        sg_total += rw * z;                                                    \
      }                                                                        \
    }                                                                          \
    if (lane < 16u) {                                                          \
      tg_z[sg][lane] = sg_total;                                               \
    }                                                                          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    if (sg == 0u && lane < 16u) {                                              \
      float out_total = tg_z[0][lane] + tg_z[1][lane] + tg_z[2][lane] +        \
                        tg_z[3][lane] + tg_z[4][lane] + tg_z[5][lane];         \
      const uint out_r = tn * 16u + lane;                                      \
      if (p.has_shared != 0u) {                                                \
        out_total += shared_out[out_r];                                        \
      }                                                                        \
      if (p.has_residual != 0u) {                                              \
        out_total += residual[out_r];                                          \
      }                                                                        \
      y_out[out_r] = out_total;                                                \
    }                                                                          \
  }

DEFINE_MIVT_DECODE_GATE_UP_V3(omlx_m5_mivt_moe_gate_up_swiglu_decode_v3_t2, 0u)
DEFINE_MIVT_DECODE_GATE_UP_V3(omlx_m5_mivt_moe_gate_up_swiglu_decode_v3_t2p5, 1u)
DEFINE_MIVT_DECODE_GATE_UP_V3(omlx_m5_mivt_moe_gate_up_swiglu_decode_v3_t3, 2u)

DEFINE_MIVT_DECODE_DOWN_REDUCE_V3(omlx_m5_mivt_moe_down_reduce_decode_v3_t2, 0u)
DEFINE_MIVT_DECODE_DOWN_REDUCE_V3(omlx_m5_mivt_moe_down_reduce_decode_v3_t2p5, 1u)
DEFINE_MIVT_DECODE_DOWN_REDUCE_V3(omlx_m5_mivt_moe_down_reduce_decode_v3_t3, 2u)

// ============================================================================
// S6-C-2e: V5 Half-Buffered Register-Pressure-Reduced `t3` Decode Kernels
// Exact 0-ULP equivalent of `mivt_direct_accum_sub_f32<6, 12, 24>` using
// wb[3] per half (12 GPRs instead of 24 GPRs) + `word0`/`word12` wrap handling.
// ============================================================================
inline void mivt_direct_accum_halfbuf_t3_f32(
    const device uint *tq_words,
    ulong tile_g_u32,
    uint sub,
    const device float *x_sub,
    thread float (&acc)[16]) {
  float4 xv[4];
  #pragma clang loop unroll(full)
  for (uint ql = 0u; ql < 4u; ++ql) {
    xv[ql] = *reinterpret_cast<const device float4 *>(x_sub + ql * 4u);
  }
  uint word0;
  // Half 0: rl = 0..7 (wi = 0..11; only rl=7,ql=3 crosses wi=11 -> word12)
  {
    uint4 wb[3];
    #pragma clang loop unroll(full)
    for (uint q4 = 0u; q4 < 3u; ++q4) {
      wb[q4] = *reinterpret_cast<const device uint4 *>(
          tq_words + tile_g_u32 + ((ulong(q4) * 4ul + ulong(sub)) * 4ul));
    }
    word0 = wb[0].x;
    #pragma clang loop unroll(full)
    for (uint ql = 0u; ql < 4u; ++ql) {
      #pragma clang loop unroll(full)
      for (uint rl = 0u; rl < 8u; ++rl) {
        const uint bp = (rl * 4u + ql) * 12u;
        const uint wi = bp >> 5u;
        const uint bo = bp & 31u;
        const uint w0 = wb[wi >> 2u][wi & 3u];
        uint st;
        if (bo == 0u) {
          st = w0 & 0xFFFFu;
        } else if (bo <= 16u) {
          st = (w0 >> bo) & 0xFFFFu;
        } else {
          const uint wi1 = wi + 1u;
          const uint w1 =
              (wi1 < 12u)
                  ? wb[wi1 >> 2u][wi1 & 3u]
                  : tq_words[tile_g_u32 + ((3ul * 4ul + ulong(sub)) * 4ul)];
          st = ((w0 >> bo) | (w1 << (32u - bo))) & 0xFFFFu;
        }
        acc[rl] += dot(mivt_syav_decode_quad_s8_f4(st, ql), xv[ql]);
      }
    }
  }
  // Half 1: rl = 8..15 (wi = 12..23 -> local 0..11; only rl=15,ql=3 wraps to word0)
  {
    uint4 wb[3];
    #pragma clang loop unroll(full)
    for (uint q4 = 0u; q4 < 3u; ++q4) {
      wb[q4] = *reinterpret_cast<const device uint4 *>(
          tq_words + tile_g_u32 + ((ulong(3u + q4) * 4ul + ulong(sub)) * 4ul));
    }
    #pragma clang loop unroll(full)
    for (uint ql = 0u; ql < 4u; ++ql) {
      #pragma clang loop unroll(full)
      for (uint rl = 8u; rl < 16u; ++rl) {
        const uint bp = (rl * 4u + ql) * 12u;
        const uint wi = (bp >> 5u) - 12u;
        const uint bo = bp & 31u;
        const uint w0 = wb[wi >> 2u][wi & 3u];
        uint st;
        if (bo == 0u) {
          st = w0 & 0xFFFFu;
        } else if (bo <= 16u) {
          st = (w0 >> bo) & 0xFFFFu;
        } else {
          const uint wi1 = wi + 1u;
          const uint w1 = (wi1 < 12u) ? wb[wi1 >> 2u][wi1 & 3u] : word0;
          st = ((w0 >> bo) | (w1 << (32u - bo))) & 0xFFFFu;
        }
        acc[rl] += dot(mivt_syav_decode_quad_s8_f4(st, ql), xv[ql]);
      }
    }
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_mivt_moe_gate_up_swiglu_decode_v5_128t_t3(
    const device uint *tq_words_w1 [[buffer(0)]],
    const device half *tq_rscale_w1 [[buffer(1)]],
    const device uchar *tq_osign_w1 [[buffer(2)]],
    const device uint *tq_words_w3 [[buffer(3)]],
    const device half *tq_rscale_w3 [[buffer(4)]],
    const device uchar *tq_osign_w3 [[buffer(5)]],
    const device uchar *tq_isign_w2 [[buffer(6)]],
    const device float *x_rot [[buffer(7)]],
    const device float *xsum_buf [[buffer(8)]],
    const device uint *expert_ids [[buffer(9)]],
    device float *mid_rot [[buffer(10)]],
    device float *mid_block_xsum [[buffer(11)]],
    constant MivtDecodeGateUpParams &p [[buffer(12)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kWG = 6u;
  constexpr float kUnit = MivtFormatTraits<2u>::kUnit;
  const uint blocks_per_slot = p.nt / 4u;
  const uint slot = tg_id / blocks_per_slot;
  const uint tn4 = tg_id % blocks_per_slot;
  if (slot >= p.num_active) {
    return;
  }
  const uint tn_local = sg;
  const uint e_id = expert_ids[slot];
  const uint tn = tn4 * 4u + tn_local;
  const uint is_w3 = lane >> 4u;
  const uint sub = lane & 3u;
  const uint g_lane = (lane >> 2u) & 3u;
  const device uint *src_w = (is_w3 == 0u) ? tq_words_w1 : tq_words_w3;
  float acc[16];
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < 16u; ++r) {
    acc[r] = 0.0f;
  }
  if (tn < p.nt) {
    const ulong tile_g_base =
        ulong(e_id) * p.expert_stride_u32 +
        ulong(tn) * ulong(p.kt_groups) * ulong(kWG) * 16ul;
    for (uint g = g_lane; g < p.kt_groups; g += 4u) {
      const ulong base_g = tile_g_base + ulong(g) * ulong(kWG) * 16ul;
      mivt_direct_accum_halfbuf_t3_f32(
          src_w, base_g, sub, x_rot + g * 64u + sub * 16u, acc);
    }
  }
  #pragma clang loop unroll(full)
  for (uint d = 0u; d < 4u; ++d) {
    const ushort m = ushort(1u << d);
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 16u; ++r) {
      acc[r] += simd_shuffle_xor(acc[r], m);
    }
  }
  threadgroup float tg_g[4][16];
  threadgroup float tg_u[4][16];
  threadgroup float tg_mid[64];
  if ((lane & 15u) == 0u) {
    if (is_w3 == 0u) {
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < 16u; ++r) tg_g[tn_local][r] = acc[r];
    } else {
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < 16u; ++r) tg_u[tn_local][r] = acc[r];
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (lane < 16u && tn < p.nt) {
    const uint out_r = tn * 16u + lane;
    const ulong rs_idx = ulong(e_id) * ulong(p.n_dim) + ulong(out_r);
    const float xsum = xsum_buf[0];
    float gv = float(tq_rscale_w1[rs_idx]) * kUnit *
               fma(kMivtSyAvDeltaC, xsum, tg_g[tn_local][lane]);
    float uv = float(tq_rscale_w3[rs_idx]) * kUnit *
               fma(kMivtSyAvDeltaC, xsum, tg_u[tn_local][lane]);
    gv = mivt_fwht16_lane16(gv, lane);
    uv = mivt_fwht16_lane16(uv, lane);
    const ulong os_off = ulong(e_id) * ulong(p.osign_stride_bytes);
    gv *= mivt_read_bitmask_sign(tq_osign_w1, os_off, out_r);
    uv *= mivt_read_bitmask_sign(tq_osign_w3, os_off, out_r);
    const float swi = mivt_dsv41_clamped_swiglu(gv, uv, p.swiglu_limit);
    const ulong w2_is_off = (p.w2_isign_stride_bytes == 0u)
                                ? 0ul
                                : ulong(e_id) * ulong(p.w2_isign_stride_bytes);
    tg_mid[tn_local * 16u + lane] =
        swi * mivt_read_bitmask_sign(tq_isign_w2, w2_is_off, out_r);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float v0 = tg_mid[lane * 2u + 0u];
    float v1 = tg_mid[lane * 2u + 1u];
    omlx_m5_fwht64_sg32(v0, v1, lane);
    const ulong mid_base =
        ulong(slot) * ulong(p.n_dim) + ulong(tn4 * 64u) + ulong(lane * 2u);
    mid_rot[mid_base + 0ul] = v0;
    mid_rot[mid_base + 1ul] = v1;
    const float blk_sum = simd_sum(v0 + v1);
    if (lane == 0u) {
      mid_block_xsum[ulong(slot) * ulong(p.inter_blocks) + ulong(tn4)] =
          blk_sum;
    }
  }
}

[[max_total_threads_per_threadgroup(96)]]
kernel void omlx_m5_mivt_moe_down_reduce_decode_v5_flat24_96t_t3(
    const device uint *tq_words_w2 [[buffer(0)]],
    const device half *tq_rscale_w2 [[buffer(1)]],
    const device uchar *tq_osign_w2 [[buffer(2)]],
    const device float *mid_rot [[buffer(3)]],
    const device float *mid_xsum [[buffer(4)]],
    const device uint *expert_ids [[buffer(5)]],
    const device float *route_weights [[buffer(6)]],
    const device float *shared_out [[buffer(7)]],
    const device float *residual [[buffer(8)]],
    device float *y_out [[buffer(9)]],
    constant MivtDecodeDownParams &p [[buffer(10)]],
    uint tn [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kWG = 6u;
  constexpr float kUnit = MivtFormatTraits<2u>::kUnit;
  if (tn >= p.nt) {
    return;
  }
  const uint sub = lane & 3u;
  const uint q_in_sg = lane >> 2u;  // 0..7 -> 2 experts per SG (q 0..3 => e0, q 4..7 => e1)
  const uint e_in_sg = lane >> 4u;  // 0 or 1
  const uint s = sg * 2u + e_in_sg; // 0..5
  const uint g_chunk = p.kt_groups >> 2u;
  const uint g_beg = (q_in_sg & 3u) * g_chunk;
  const uint g_end = g_beg + g_chunk;

  threadgroup float tg_slot[6][16];
  threadgroup float tg_xsum[6];
  threadgroup float tg_out[3][16];

  if (sg == 0u && lane < p.top_k) {
    if (p.mid_xsum_blocks > 0u) {
      const ulong xb = ulong(lane) * ulong(p.mid_xsum_blocks);
      float xs = 0.0f;
      for (uint b = 0u; b < p.mid_xsum_blocks; ++b) {
        xs += mid_xsum[xb + b];
      }
      tg_xsum[lane] = xs;
    } else {
      tg_xsum[lane] = mid_xsum[lane];
    }
  }

  float acc[16];
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < 16u; ++r) {
    acc[r] = 0.0f;
  }
  if (s < p.top_k) {
    const uint e_id = expert_ids[s];
    const ulong base =
        ulong(e_id) * p.expert_stride_u32 +
        ulong(tn) * ulong(p.kt_groups) * ulong(kWG) * 16ul;
    const device float *xr = mid_rot + ulong(s) * ulong(p.padded_k);
    for (uint g = g_beg; g < g_end; ++g) {
      mivt_direct_accum_halfbuf_t3_f32(
          tq_words_w2, base + ulong(g) * ulong(kWG) * 16ul, sub,
          xr + g * 64u + sub * 16u, acc);
    }
  }
  #pragma clang loop unroll(full)
  for (uint d = 0u; d < 4u; ++d) {
    const ushort m = ushort(1u << d);
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 16u; ++r) {
      acc[r] += simd_shuffle_xor(acc[r], m);
    }
  }
  if ((lane & 15u) == 0u && s < p.top_k) {
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 16u; ++r) {
      tg_slot[s][r] = acc[r];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (lane < 16u) {
    const uint out_r = tn * 16u + lane;
    float sg_tot = 0.0f;
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 2u; ++h) {
      const uint sh = sg * 2u + h;
      if (sh < p.top_k) {
        const uint e_id = expert_ids[sh];
        const ulong rs_idx = ulong(e_id) * ulong(p.n_dim) + ulong(out_r);
        float z = float(tq_rscale_w2[rs_idx]) * kUnit *
                  fma(kMivtSyAvDeltaC, tg_xsum[sh], tg_slot[sh][lane]);
        z = mivt_fwht16_lane16(z, lane);
        z *= mivt_read_bitmask_sign(
            tq_osign_w2, ulong(e_id) * ulong(p.osign_stride_bytes), out_r);
        sg_tot += route_weights[sh] * z;
      }
    }
    tg_out[sg][lane] = sg_tot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u && lane < 16u) {
    const uint out_r = tn * 16u + lane;
    float o = tg_out[0][lane] + tg_out[1][lane] + tg_out[2][lane];
    if (p.has_shared != 0u) {
      o += shared_out[out_r];
    }
    if (p.has_residual != 0u) {
      o += residual[out_r];
    }
    y_out[out_r] = o;
  }
}
