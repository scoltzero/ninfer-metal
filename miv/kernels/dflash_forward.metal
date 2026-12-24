#include <metal_simdgroup>
#include <metal_stdlib>
using namespace metal;
#include "position_sampling_shared.h"
#include "rope_yarn_common.h"
#include "spec_tree_shared.h"

inline void draft_rope_sincos(uint pos, uint pair, uint half_dim, float theta,
                              thread float &c, thread float &s) {
  const float inv_freq = pow(theta, -float(pair) / float(half_dim));
  if (pos <= 262144u) {
    const float angle = float(pos) * inv_freq;
    c = cos(angle);
    s = sin(angle);
  } else {
    rope_reduced_sincos_from_inv_freq(pos, inv_freq, c, s);
  }
}

inline void draft_rope_sincos_exact(device const uchar *rope_table, uint pos,
                                    uint pair, uint half_dim, float theta,
                                    thread float &c, thread float &s) {
  if (rope_table != nullptr) {
    const RopeYarnGpuHeader hdr =
        *reinterpret_cast<device const RopeYarnGpuHeader *>(rope_table);
    if (((hdr.flags & (kRopeYarnFlagActive | kRopeYarnFlagExact2Pi)) != 0u) &&
        pair < hdr.half_rotary_dim) {
      device const RopeYarnFreqPair *entries =
          reinterpret_cast<device const RopeYarnFreqPair *>(rope_table + 16ul);
      const RopeYarnFreqPair fp = entries[pair];
      rope_exact_sincos_from_turns_hilo(pos, fp.freq_over_2pi_hi,
                                        fp.freq_over_2pi_lo, c, s);
      return;
    }
  }
  draft_rope_sincos(pos, pair, half_dim, theta, c, s);
}

struct Conv {
  uint tokens, hidden, group_size, output_half;
};
kernel void omlx_m5_draft_conv(device const bfloat *x [[buffer(0)]],
                               device const bfloat *dynamic [[buffer(1)]],
                               device const bfloat *base [[buffer(2)]],
                               device bfloat *out [[buffer(3)]],
                               constant Conv &p [[buffer(4)]],
                               uint i [[thread_position_in_grid]]) {
  if (i >= p.tokens * p.hidden)
    return;
  uint t = i / p.hidden, f = i % p.hidden, groups = p.hidden / p.group_size;
  uint d = t * 4 * groups + p.output_half * 2 * groups + f / p.group_size;
  uint b = p.output_half * 2 * p.hidden + f;
  // Match the two public BF16 additions/multiplications of dynamic grouped
  // conv.
  bfloat w0 = bfloat(float(base[b]) + float(dynamic[d]));
  bfloat value = bfloat(float(w0) * float(x[i]));
  if (t) {
    bfloat w1 = bfloat(float(base[b + p.hidden]) + float(dynamic[d + groups]));
    value = bfloat(float(value) +
                   float(bfloat(float(w1) * float(x[i - p.hidden]))));
  }
  out[i] = value;
}

// Vectorized 2D bfloat4 grouped conv (e.g. 80 TGs across (10 chunks, 8 rows) on
// hidden=5120 so all 64 M5 Ultra GPU cores participate with zero integer div).
[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_draft_conv_vec4(device const bfloat *x [[buffer(0)]],
                                    device const bfloat *dynamic [[buffer(1)]],
                                    device const bfloat *base [[buffer(2)]],
                                    device bfloat *out [[buffer(3)]],
                                    constant Conv &p [[buffer(4)]],
                                    uint2 gid [[thread_position_in_grid]]) {
  const uint vec_cols = p.hidden >> 2u;
  const uint v = gid.x;
  const uint t = gid.y;
  if (t >= p.tokens || v >= vec_cols)
    return;
  const uint groups = p.hidden / p.group_size;
  const uint g =
      (p.group_size == 16u) ? (v >> 2u) : ((v << 2u) / p.group_size);
  const uint d = t * 4u * groups + p.output_half * 2u * groups + g;
  device const bfloat4 *x4 = reinterpret_cast<device const bfloat4 *>(x);
  device const bfloat4 *base4 = reinterpret_cast<device const bfloat4 *>(base);
  device bfloat4 *out4 = reinterpret_cast<device bfloat4 *>(out);
  const uint b_vec = (p.output_half * 2u * p.hidden) >> 2u;
  const float4 w0 = float4(bfloat4(float4(base4[b_vec + v]) + float(dynamic[d])));
  bfloat4 value = bfloat4(w0 * float4(x4[ulong(t) * vec_cols + v]));
  if (t > 0u) {
    const float4 w1 = float4(bfloat4(float4(base4[b_vec + vec_cols + v]) +
                                     float(dynamic[d + groups])));
    const float4 prev =
        float4(bfloat4(w1 * float4(x4[ulong(t - 1u) * vec_cols + v])));
    value = bfloat4(float4(value) + prev);
  }
  out4[ulong(t) * vec_cols + v] = value;
}

struct DraftRmsNormParams {
  uint hidden;
  uint tokens;
  float epsilon;
  float weight_offset;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_draft_rmsnorm(
    device const bfloat *input [[buffer(0)]],
    device const bfloat *weight [[buffer(1)]],
    device bfloat *output [[buffer(2)]],
    constant DraftRmsNormParams &p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr uint kThreads = 256u;
  const uint token = tg.y;
  if (token >= p.tokens)
    return;
  threadgroup float simd_sums[8];
  const ulong row_base = ulong(token) * p.hidden;
  device const bfloat *x_row = input + row_base;
  device bfloat *o_row = output + row_base;

  // Register-cached bfloat4 fast paths for DFlash2 companion hidden dimensions:
  // - Qwen3.8-27B:        h=5120 (5 bfloat4/thread)
  // - Qwen3.8-Flash-Next: h=2560, f=640, shared_f=640, hc_count=4, hc_lowrank=320, 512x10 MoE, 36L GDN + 12L QSA (2.5 bfloat4/thread)
  // - Qwen4-35B-A3B:      h=2048, f=512, shared_f=512, hc_count=4, hc_lowrank=256, 256x8 MoE, 30L GDN + 10L QSA (2 bfloat4/thread)
  // - Muse-Glimmer-1.5-30B: h=6656 (6.5 bfloat4/thread)
  if (p.hidden == 6656u || p.hidden == 5120u || p.hidden == 2560u ||
      p.hidden == 2048u) {
    device const bfloat4 *xv = reinterpret_cast<device const bfloat4 *>(x_row);
    device const bfloat4 *wv = reinterpret_cast<device const bfloat4 *>(weight);
    device bfloat4 *ov = reinterpret_cast<device bfloat4 *>(o_row);
    float square_sum = 0.0f;
    const auto acc_sq = [&](bfloat4 x4) {
      const float4 xf = float4(x4);
      square_sum = fma(xf.x, xf.x, square_sum);
      square_sum = fma(xf.y, xf.y, square_sum);
      square_sum = fma(xf.z, xf.z, square_sum);
      square_sum = fma(xf.w, xf.w, square_sum);
    };
    const bfloat4 rx0 = xv[tid + 0u * kThreads];
    const bfloat4 rx1 = xv[tid + 1u * kThreads];
    acc_sq(rx0);
    acc_sq(rx1);
    bfloat4 rx2 = bfloat4(0.0bf), rx3 = bfloat4(0.0bf), rx4 = bfloat4(0.0bf);
    bfloat4 rx5 = bfloat4(0.0bf), rx6 = bfloat4(0.0bf);
    if (p.hidden == 6656u) {
      rx2 = xv[tid + 2u * kThreads];
      rx3 = xv[tid + 3u * kThreads];
      rx4 = xv[tid + 4u * kThreads];
      rx5 = xv[tid + 5u * kThreads];
      acc_sq(rx2);
      acc_sq(rx3);
      acc_sq(rx4);
      acc_sq(rx5);
      if (tid < 128u) {
        rx6 = xv[tid + 6u * kThreads];
        acc_sq(rx6);
      }
    } else if (p.hidden == 5120u) {
      rx2 = xv[tid + 2u * kThreads];
      rx3 = xv[tid + 3u * kThreads];
      rx4 = xv[tid + 4u * kThreads];
      acc_sq(rx2);
      acc_sq(rx3);
      acc_sq(rx4);
    } else if (p.hidden == 2560u && tid < 128u) {
      rx2 = xv[tid + 2u * kThreads];
      acc_sq(rx2);
    }
    square_sum = simd_sum(square_sum);
    if (lane == 0u)
      simd_sums[sg] = square_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total =
        (((simd_sums[0] + simd_sums[1]) + (simd_sums[2] + simd_sums[3])) +
         ((simd_sums[4] + simd_sums[5]) + (simd_sums[6] + simd_sums[7])));
    const float inv_n =
        (p.hidden == 6656u)
            ? (1.0f / 6656.0f)
            : ((p.hidden == 5120u)
                   ? (1.0f / 5120.0f)
                   : ((p.hidden == 2560u) ? (1.0f / 2560.0f)
                                          : (1.0f / 2048.0f)));
    const float inv = rsqrt(total * inv_n + p.epsilon);
    const float4 off4 = float4(p.weight_offset);
    ov[tid + 0u * kThreads] =
        bfloat4(float4(rx0) * inv * (float4(wv[tid + 0u * kThreads]) + off4));
    ov[tid + 1u * kThreads] =
        bfloat4(float4(rx1) * inv * (float4(wv[tid + 1u * kThreads]) + off4));
    if (p.hidden == 6656u) {
      ov[tid + 2u * kThreads] =
          bfloat4(float4(rx2) * inv * (float4(wv[tid + 2u * kThreads]) + off4));
      ov[tid + 3u * kThreads] =
          bfloat4(float4(rx3) * inv * (float4(wv[tid + 3u * kThreads]) + off4));
      ov[tid + 4u * kThreads] =
          bfloat4(float4(rx4) * inv * (float4(wv[tid + 4u * kThreads]) + off4));
      ov[tid + 5u * kThreads] =
          bfloat4(float4(rx5) * inv * (float4(wv[tid + 5u * kThreads]) + off4));
      if (tid < 128u) {
        ov[tid + 6u * kThreads] = bfloat4(
            float4(rx6) * inv * (float4(wv[tid + 6u * kThreads]) + off4));
      }
    } else if (p.hidden == 5120u) {
      ov[tid + 2u * kThreads] =
          bfloat4(float4(rx2) * inv * (float4(wv[tid + 2u * kThreads]) + off4));
      ov[tid + 3u * kThreads] =
          bfloat4(float4(rx3) * inv * (float4(wv[tid + 3u * kThreads]) + off4));
      ov[tid + 4u * kThreads] =
          bfloat4(float4(rx4) * inv * (float4(wv[tid + 4u * kThreads]) + off4));
    } else if (p.hidden == 2560u && tid < 128u) {
      ov[tid + 2u * kThreads] =
          bfloat4(float4(rx2) * inv * (float4(wv[tid + 2u * kThreads]) + off4));
    }
    return;
  }

  float square_sum = 0.0f;
  for (uint f = tid; f < p.hidden; f += kThreads) {
    const float val = float(x_row[f]);
    square_sum = fma(val, val, square_sum);
  }
  square_sum = simd_sum(square_sum);
  if (lane == 0u)
    simd_sums[sg] = square_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total =
      (((simd_sums[0] + simd_sums[1]) + (simd_sums[2] + simd_sums[3])) +
       ((simd_sums[4] + simd_sums[5]) + (simd_sums[6] + simd_sums[7])));
  const float inv = rsqrt(total / float(p.hidden) + p.epsilon);
  for (uint f = tid; f < p.hidden; f += kThreads) {
    o_row[f] =
        bfloat(float(x_row[f]) * inv * (float(weight[f]) + p.weight_offset));
  }
}

struct DraftConvAddNormParams {
  uint tokens;
  uint hidden;
  uint group_size;
  float epsilon;
};

__attribute__((always_inline)) inline bfloat4 draft_conv_add_norm_step(
    uint v, uint t, uint dyn_base0, uint dyn_base1,
    device const bfloat *dynamic, device const bfloat4 *b0v,
    device const bfloat4 *b1v, device const bfloat4 *pv_cur,
    device const bfloat4 *pv_prev, device bfloat4 *hv,
    thread float &square_sum) {
  const uint g = v >> 2u;
  const float4 w0 =
      float4(bfloat4(float4(b0v[v]) + float(dynamic[dyn_base0 + g])));
  bfloat4 delta4 = bfloat4(w0 * float4(pv_cur[v]));
  if (t > 0u) {
    const float4 w1 =
        float4(bfloat4(float4(b1v[v]) + float(dynamic[dyn_base1 + g])));
    const float4 prev4 = float4(bfloat4(w1 * float4(pv_prev[v])));
    delta4 = bfloat4(float4(delta4) + prev4);
  }
  const bfloat4 s4 = bfloat4(float4(hv[v]) + float4(delta4));
  hv[v] = s4;
  const float4 sf = float4(s4);
  square_sum = fma(sf.x, sf.x, square_sum);
  square_sum = fma(sf.y, sf.y, square_sum);
  square_sum = fma(sf.z, sf.z, square_sum);
  square_sum = fma(sf.w, sf.w, square_sum);
  return s4;
}

// Fused draft_conv (output_half=1) + residual add + RMSNorm across 8 unrolled
// warps/TG (256 threads/TG, zero stack spill, eliminates delta global traffic
// and 10 dispatches + 10 barriers across 5 layers).
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_draft_conv_add_rmsnorm(
    device const bfloat *projected [[buffer(0)]],
    device const bfloat *dynamic [[buffer(1)]],
    device const bfloat *base [[buffer(2)]],
    device bfloat *hidden_inout [[buffer(3)]],
    device const bfloat *norm_weight [[buffer(4)]],
    device bfloat *norm_out [[buffer(5)]],
    constant DraftConvAddNormParams &p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr uint kThreads = 256u;
  const uint t = tg.y;
  if (t >= p.tokens)
    return;
  threadgroup float simd_sums[8];
  const ulong row_base = ulong(t) * p.hidden;

  // Register-cached bfloat4 fast paths for group_size == 16 across:
  // - Muse-Glimmer-1.5-30B: h=6656 (kGroups=416)
  // - Qwen3.8-27B:        h=5120 (kGroups=320)
  // - Qwen3.8-Flash-Next: h=2560, f=640, shared_f=640, hc_count=4, hc_lowrank=320, 512x10 MoE, 36L GDN + 12L QSA (kGroups=160)
  // - Qwen4-35B-A3B:      h=2048, f=512, shared_f=512, hc_count=4, hc_lowrank=256, 256x8 MoE, 30L GDN + 10L QSA (kGroups=128)
  if ((p.hidden == 6656u || p.hidden == 5120u || p.hidden == 2560u ||
       p.hidden == 2048u) &&
      p.group_size == 16u) {
    const uint kGroups = p.hidden >> 4u;
    device const bfloat4 *pv_cur =
        reinterpret_cast<device const bfloat4 *>(projected + row_base);
    device const bfloat4 *pv_prev =
        t > 0u ? reinterpret_cast<device const bfloat4 *>(
                     projected + row_base - ulong(p.hidden))
               : nullptr;
    device const bfloat4 *b0v =
        reinterpret_cast<device const bfloat4 *>(base + 2ul * ulong(p.hidden));
    device const bfloat4 *b1v =
        reinterpret_cast<device const bfloat4 *>(base + 3ul * ulong(p.hidden));
    device bfloat4 *hv =
        reinterpret_cast<device bfloat4 *>(hidden_inout + row_base);
    device const bfloat4 *wv =
        reinterpret_cast<device const bfloat4 *>(norm_weight);
    device bfloat4 *ov =
        reinterpret_cast<device bfloat4 *>(norm_out + row_base);
    const uint dyn_base0 = t * (4u * kGroups) + 2u * kGroups;
    const uint dyn_base1 = dyn_base0 + kGroups;

    float square_sum = 0.0f;
    const bfloat4 rs0 = draft_conv_add_norm_step(
        tid + 0u * kThreads, t, dyn_base0, dyn_base1, dynamic, b0v, b1v,
        pv_cur, pv_prev, hv, square_sum);
    const bfloat4 rs1 = draft_conv_add_norm_step(
        tid + 1u * kThreads, t, dyn_base0, dyn_base1, dynamic, b0v, b1v,
        pv_cur, pv_prev, hv, square_sum);
    bfloat4 rs2 = bfloat4(0.0bf), rs3 = bfloat4(0.0bf), rs4 = bfloat4(0.0bf);
    bfloat4 rs5 = bfloat4(0.0bf), rs6 = bfloat4(0.0bf);
    if (p.hidden == 6656u) {
      rs2 = draft_conv_add_norm_step(tid + 2u * kThreads, t, dyn_base0,
                                     dyn_base1, dynamic, b0v, b1v, pv_cur,
                                     pv_prev, hv, square_sum);
      rs3 = draft_conv_add_norm_step(tid + 3u * kThreads, t, dyn_base0,
                                     dyn_base1, dynamic, b0v, b1v, pv_cur,
                                     pv_prev, hv, square_sum);
      rs4 = draft_conv_add_norm_step(tid + 4u * kThreads, t, dyn_base0,
                                     dyn_base1, dynamic, b0v, b1v, pv_cur,
                                     pv_prev, hv, square_sum);
      rs5 = draft_conv_add_norm_step(tid + 5u * kThreads, t, dyn_base0,
                                     dyn_base1, dynamic, b0v, b1v, pv_cur,
                                     pv_prev, hv, square_sum);
      if (tid < 128u) {
        rs6 = draft_conv_add_norm_step(tid + 6u * kThreads, t, dyn_base0,
                                       dyn_base1, dynamic, b0v, b1v, pv_cur,
                                       pv_prev, hv, square_sum);
      }
    } else if (p.hidden == 5120u) {
      rs2 = draft_conv_add_norm_step(tid + 2u * kThreads, t, dyn_base0,
                                     dyn_base1, dynamic, b0v, b1v, pv_cur,
                                     pv_prev, hv, square_sum);
      rs3 = draft_conv_add_norm_step(tid + 3u * kThreads, t, dyn_base0,
                                     dyn_base1, dynamic, b0v, b1v, pv_cur,
                                     pv_prev, hv, square_sum);
      rs4 = draft_conv_add_norm_step(tid + 4u * kThreads, t, dyn_base0,
                                     dyn_base1, dynamic, b0v, b1v, pv_cur,
                                     pv_prev, hv, square_sum);
    } else if (p.hidden == 2560u && tid < 128u) {
      rs2 = draft_conv_add_norm_step(tid + 2u * kThreads, t, dyn_base0,
                                     dyn_base1, dynamic, b0v, b1v, pv_cur,
                                     pv_prev, hv, square_sum);
    }
    square_sum = simd_sum(square_sum);
    if (lane == 0u)
      simd_sums[sg] = square_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total =
        (((simd_sums[0] + simd_sums[1]) + (simd_sums[2] + simd_sums[3])) +
         ((simd_sums[4] + simd_sums[5]) + (simd_sums[6] + simd_sums[7])));
    const float inv_n =
        (p.hidden == 6656u)
            ? (1.0f / 6656.0f)
            : ((p.hidden == 5120u)
                   ? (1.0f / 5120.0f)
                   : ((p.hidden == 2560u) ? (1.0f / 2560.0f)
                                          : (1.0f / 2048.0f)));
    const float inv = rsqrt(total * inv_n + p.epsilon);
    ov[tid + 0u * kThreads] =
        bfloat4(float4(rs0) * inv * float4(wv[tid + 0u * kThreads]));
    ov[tid + 1u * kThreads] =
        bfloat4(float4(rs1) * inv * float4(wv[tid + 1u * kThreads]));
    if (p.hidden == 6656u) {
      ov[tid + 2u * kThreads] =
          bfloat4(float4(rs2) * inv * float4(wv[tid + 2u * kThreads]));
      ov[tid + 3u * kThreads] =
          bfloat4(float4(rs3) * inv * float4(wv[tid + 3u * kThreads]));
      ov[tid + 4u * kThreads] =
          bfloat4(float4(rs4) * inv * float4(wv[tid + 4u * kThreads]));
      ov[tid + 5u * kThreads] =
          bfloat4(float4(rs5) * inv * float4(wv[tid + 5u * kThreads]));
      if (tid < 128u) {
        ov[tid + 6u * kThreads] =
            bfloat4(float4(rs6) * inv * float4(wv[tid + 6u * kThreads]));
      }
    } else if (p.hidden == 5120u) {
      ov[tid + 2u * kThreads] =
          bfloat4(float4(rs2) * inv * float4(wv[tid + 2u * kThreads]));
      ov[tid + 3u * kThreads] =
          bfloat4(float4(rs3) * inv * float4(wv[tid + 3u * kThreads]));
      ov[tid + 4u * kThreads] =
          bfloat4(float4(rs4) * inv * float4(wv[tid + 4u * kThreads]));
    } else if (p.hidden == 2560u && tid < 128u) {
      ov[tid + 2u * kThreads] =
          bfloat4(float4(rs2) * inv * float4(wv[tid + 2u * kThreads]));
    }
    return;
  }

  const uint groups = p.hidden / p.group_size;
  const uint dyn_base = t * 4u * groups + 2u * groups;
  const uint b_off = 2u * p.hidden;
  device bfloat *h_row = hidden_inout + row_base;
  device bfloat *o_row = norm_out + row_base;
  float square_sum = 0.0f;
  for (uint f = tid; f < p.hidden; f += kThreads) {
    const uint g = f / p.group_size;
    const bfloat w0 = bfloat(float(base[b_off + f]) + float(dynamic[dyn_base + g]));
    bfloat delta = bfloat(float(w0) * float(projected[row_base + f]));
    if (t > 0u) {
      const bfloat w1 = bfloat(float(base[b_off + p.hidden + f]) +
                               float(dynamic[dyn_base + groups + g]));
      delta = bfloat(
          float(delta) +
          float(bfloat(float(w1) * float(projected[row_base - p.hidden + f]))));
    }
    const bfloat s = bfloat(float(h_row[f]) + float(delta));
    h_row[f] = s;
    const float sf = float(s);
    square_sum = fma(sf, sf, square_sum);
  }
  square_sum = simd_sum(square_sum);
  if (lane == 0u)
    simd_sums[sg] = square_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total =
      (((simd_sums[0] + simd_sums[1]) + (simd_sums[2] + simd_sums[3])) +
       ((simd_sums[4] + simd_sums[5]) + (simd_sums[6] + simd_sums[7])));
  const float inv = rsqrt(total / float(p.hidden) + p.epsilon);
  for (uint f = tid; f < p.hidden; f += kThreads) {
    o_row[f] = bfloat(float(h_row[f]) * inv * float(norm_weight[f]));
  }
}

struct PackQkvParams {
  uint q_rows, kv_rows, cols;
};

kernel void omlx_m5_draft_pack_qkv_bf16(
    device const bfloat *wq [[buffer(0)]],
    device const bfloat *wk [[buffer(1)]],
    device const bfloat *wv [[buffer(2)]],
    device bfloat *dst [[buffer(3)]],
    constant PackQkvParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint total_rows = p.q_rows + 2u * p.kv_rows;
  const uint row = gid.y;
  if (row >= total_rows)
    return;
  if ((p.cols & 7u) == 0u) {
    const uint vec_cols = p.cols >> 3u;
    const uint v = gid.x;
    if (v >= vec_cols)
      return;
    device const uint4 *src4 = nullptr;
    if (row < p.q_rows) {
      src4 = reinterpret_cast<device const uint4 *>(wq + ulong(row) * p.cols);
    } else if (row < p.q_rows + p.kv_rows) {
      src4 = reinterpret_cast<device const uint4 *>(
          wk + ulong(row - p.q_rows) * p.cols);
    } else {
      src4 = reinterpret_cast<device const uint4 *>(
          wv + ulong(row - p.q_rows - p.kv_rows) * p.cols);
    }
    device uint4 *dst4 =
        reinterpret_cast<device uint4 *>(dst + ulong(row) * p.cols);
    dst4[v] = src4[v];
    return;
  }
  const uint col = gid.x;
  if (col >= p.cols)
    return;
  if (row < p.q_rows) {
    dst[ulong(row) * p.cols + col] = wq[ulong(row) * p.cols + col];
  } else if (row < p.q_rows + p.kv_rows) {
    dst[ulong(row) * p.cols + col] = wk[ulong(row - p.q_rows) * p.cols + col];
  } else {
    dst[ulong(row) * p.cols + col] =
        wv[ulong(row - p.q_rows - p.kv_rows) * p.cols + col];
  }
}

struct Shape {
  uint tokens, width;
};
kernel void omlx_m5_draft_residual(device bfloat *hidden [[buffer(0)]],
                                   device const bfloat *value [[buffer(1)]],
                                   constant Shape &p [[buffer(2)]],
                                   uint i [[thread_position_in_grid]]) {
  if (i < p.tokens * p.width)
    hidden[i] = bfloat(float(hidden[i]) + float(value[i]));
}

struct Rope {
  uint tokens, heads, dim, position;
  float epsilon, theta;
};
kernel void omlx_m5_draft_rope(device bfloat *x [[buffer(0)]],
                               device const bfloat *weight [[buffer(1)]],
                               device const uchar *rope_table [[buffer(2)]],
                               constant Rope &p [[buffer(3)]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint3 group [[threadgroup_position_in_grid]]) {
  uint t = group.y / p.heads;
  if (t >= p.tokens)
    return;
  ulong base = ulong(group.y) * p.dim;
  uint half_dim = p.dim / 2;
  float square = 0;
  for (uint f = lane; f < p.dim; f += 32)
    square = fma(float(x[base + f]), float(x[base + f]), square);
  float inverse = rsqrt(simd_sum(square) / float(p.dim) + p.epsilon);
  // All source reads complete before overwriting either half_dim of a pair.
  const uint rope_pos = p.position + t;
  for (uint pair = lane; pair < half_dim; pair += 32) {
    float left =
        float(bfloat(float(x[base + pair]) * inverse * float(weight[pair])));
    float right = float(bfloat(float(x[base + half_dim + pair]) * inverse *
                               float(weight[half_dim + pair])));
    float c = 1.0f;
    float s = 0.0f;
    draft_rope_sincos_exact(rope_table, rope_pos, pair, half_dim, p.theta, c,
                            s);
    x[base + pair] = bfloat(left * c - right * s);
    x[base + half_dim + pair] = bfloat(left * s + right * c);
  }
}

struct QkRopeStridedParams {
  uint tokens;
  uint q_heads;
  uint kv_heads;
  uint dim;
  uint qkv_stride;
  uint position;
  float epsilon;
  float theta;
};

// Fused Q + K RMSNorm + RoPE in-place over interleaved [tokens, q + 2*kv] QKV
// output (80 TGs of 4 warps = 320 warps across all 64 M5 Ultra GPU cores).
[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_draft_qk_rope_strided(
    device bfloat *qkv [[buffer(0)]],
    device const bfloat *q_weight [[buffer(1)]],
    device const bfloat *k_weight [[buffer(2)]],
    device const uchar *rope_table [[buffer(3)]],
    constant QkRopeStridedParams &p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint total_heads = p.q_heads + p.kv_heads;
  const uint item = tg.y * 4u + sg;
  const uint t = item / total_heads;
  if (t >= p.tokens)
    return;
  const uint h_idx = item % total_heads;
  const bool is_q = h_idx < p.q_heads;
  const ulong base =
      ulong(t) * p.qkv_stride +
      (is_q ? ulong(h_idx) * p.dim
            : ulong(p.q_heads) * p.dim + ulong(h_idx - p.q_heads) * p.dim);
  device const bfloat *weight = is_q ? q_weight : k_weight;
  const uint half_dim = p.dim >> 1u;

  float square = 0.0f;
  for (uint f = lane; f < p.dim; f += 32u)
    square = fma(float(qkv[base + f]), float(qkv[base + f]), square);
  const float inverse = rsqrt(simd_sum(square) / float(p.dim) + p.epsilon);
  const uint rope_pos = p.position + t;
  for (uint pair = lane; pair < half_dim; pair += 32u) {
    const float left =
        float(bfloat(float(qkv[base + pair]) * inverse * float(weight[pair])));
    const float right = float(bfloat(float(qkv[base + half_dim + pair]) *
                                     inverse * float(weight[half_dim + pair])));
    float c = 1.0f;
    float s = 0.0f;
    draft_rope_sincos_exact(rope_table, rope_pos, pair, half_dim, p.theta, c,
                            s);
    qkv[base + pair] = bfloat(left * c - right * s);
    qkv[base + half_dim + pair] = bfloat(left * s + right * c);
  }
}

struct ContextRopeAppendParams {
  uint tokens;
  uint kv_heads;
  uint dim;
  uint position;
  uint capacity;
  float epsilon;
  float theta;
  uint rope_anchor; // 0 for legacy; subtracts anchor from RoPE pos while keeping ring slot `(position+t)%capacity`
};

// Fused context K RMSNorm + RoPE + KV ring-cache append directly from
// [tokens, 2*kv] fused KV projection output.
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_draft_context_rope_cache_append(
    device const bfloat *context_kv [[buffer(0)]],
    device const bfloat *k_weight [[buffer(1)]],
    device bfloat *cache_keys [[buffer(2)]],
    device bfloat *cache_values [[buffer(3)]],
    device const uchar *rope_table [[buffer(4)]],
    constant ContextRopeAppendParams &p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 group [[threadgroup_position_in_grid]]) {
  if (p.capacity == 0u)
    return;
  const uint t = group.y / p.kv_heads;
  if (t >= p.tokens)
    return;
  const uint head = group.y % p.kv_heads;
  const ulong kv_width = ulong(p.kv_heads) * p.dim;
  const ulong src_k = ulong(t) * (2ul * kv_width) + ulong(head) * p.dim;
  const ulong src_v = src_k + kv_width;
  const uint global_pos = p.position + t;
  const uint dst_row = global_pos % p.capacity;
  const ulong dst_off = ulong(dst_row) * kv_width + ulong(head) * p.dim;
  const uint half_dim = p.dim >> 1u;

  float square = 0.0f;
  for (uint f = lane; f < p.dim; f += 32u) {
    const float kv_f = float(context_kv[src_k + f]);
    square = fma(kv_f, kv_f, square);
  }
  const float inverse = rsqrt(simd_sum(square) / float(p.dim) + p.epsilon);
  const uint rope_pos =
      (global_pos >= p.rope_anchor) ? (global_pos - p.rope_anchor) : 0u;
  for (uint pair = lane; pair < half_dim; pair += 32u) {
    const float left = float(bfloat(float(context_kv[src_k + pair]) * inverse *
                                    float(k_weight[pair])));
    const float right =
        float(bfloat(float(context_kv[src_k + half_dim + pair]) * inverse *
                     float(k_weight[half_dim + pair])));
    float c = 1.0f;
    float s = 0.0f;
    draft_rope_sincos_exact(rope_table, rope_pos, pair, half_dim, p.theta, c,
                            s);
    cache_keys[dst_off + pair] = bfloat(left * c - right * s);
    cache_keys[dst_off + half_dim + pair] = bfloat(left * s + right * c);
  }
  for (uint f = lane; f < p.dim; f += 32u) {
    cache_values[dst_off + f] = context_kv[src_v + f];
  }
}

// Fused 5-layer context K RMSNorm + RoPE + KV ring-cache append from a single
// [tokens, 5 * 2 * kv] all-layer KV projection output (eliminates 8 barriers +
// 8 micro-dispatches per incremental context update).
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_draft_context_rope_cache_append_5layer(
    device const bfloat *context_kv [[buffer(0)]],
    device const bfloat *k_weight0 [[buffer(1)]],
    device const bfloat *k_weight1 [[buffer(2)]],
    device const bfloat *k_weight2 [[buffer(3)]],
    device const bfloat *k_weight3 [[buffer(4)]],
    device const bfloat *k_weight4 [[buffer(5)]],
    device bfloat *ck0 [[buffer(6)]],
    device bfloat *cv0 [[buffer(7)]],
    device bfloat *ck1 [[buffer(8)]],
    device bfloat *cv1 [[buffer(9)]],
    device bfloat *ck2 [[buffer(10)]],
    device bfloat *cv2 [[buffer(11)]],
    device bfloat *ck3 [[buffer(12)]],
    device bfloat *cv3 [[buffer(13)]],
    device bfloat *ck4 [[buffer(14)]],
    device bfloat *cv4 [[buffer(15)]],
    device const uchar *rope_table [[buffer(16)]],
    constant ContextRopeAppendParams &p [[buffer(17)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 group [[threadgroup_position_in_grid]]) {
  if (p.capacity == 0u || p.kv_heads == 0u)
    return;
  const uint heads5 = 5u * p.kv_heads;
  const uint t = group.y / heads5;
  if (t >= p.tokens)
    return;
  const uint lh = group.y % heads5;
  const uint layer = lh / p.kv_heads;
  const uint head = lh % p.kv_heads;

  device const bfloat *k_weight = k_weight0;
  device bfloat *cache_keys = ck0;
  device bfloat *cache_values = cv0;
  if (layer == 1u) {
    k_weight = k_weight1;
    cache_keys = ck1;
    cache_values = cv1;
  } else if (layer == 2u) {
    k_weight = k_weight2;
    cache_keys = ck2;
    cache_values = cv2;
  } else if (layer == 3u) {
    k_weight = k_weight3;
    cache_keys = ck3;
    cache_values = cv3;
  } else if (layer == 4u) {
    k_weight = k_weight4;
    cache_keys = ck4;
    cache_values = cv4;
  }

  const ulong kv_width = ulong(p.kv_heads) * p.dim;
  const ulong src_k = ulong(t) * (10ul * kv_width) +
                      ulong(layer) * (2ul * kv_width) + ulong(head) * p.dim;
  const ulong src_v = src_k + kv_width;
  const uint global_pos = p.position + t;
  const uint dst_row = global_pos % p.capacity;
  const ulong dst_off = ulong(dst_row) * kv_width + ulong(head) * p.dim;
  const uint half_dim = p.dim >> 1u;

  float square = 0.0f;
  for (uint f = lane; f < p.dim; f += 32u) {
    const float kv_f = float(context_kv[src_k + f]);
    square = fma(kv_f, kv_f, square);
  }
  const float inverse = rsqrt(simd_sum(square) / float(p.dim) + p.epsilon);
  const uint rope_pos =
      (global_pos >= p.rope_anchor) ? (global_pos - p.rope_anchor) : 0u;
  for (uint pair = lane; pair < half_dim; pair += 32u) {
    const float left = float(bfloat(float(context_kv[src_k + pair]) * inverse *
                                    float(k_weight[pair])));
    const float right =
        float(bfloat(float(context_kv[src_k + half_dim + pair]) * inverse *
                     float(k_weight[half_dim + pair])));
    float c = 1.0f;
    float s = 0.0f;
    draft_rope_sincos_exact(rope_table, rope_pos, pair, half_dim, p.theta, c,
                            s);
    cache_keys[dst_off + pair] = bfloat(left * c - right * s);
    cache_keys[dst_off + half_dim + pair] = bfloat(left * s + right * c);
  }
  for (uint f = lane; f < p.dim; f += 32u) {
    cache_values[dst_off + f] = context_kv[src_v + f];
  }
}

// Packed B>=2 variant of 5-layer context K RMSNorm + RoPE + KV ring-cache
// append from a shared [total_rows, 5 * 2 * kv] projection output.
struct ContextRopeAppendOffsetParams {
  uint tokens;
  uint kv_heads;
  uint dim;
  uint position;
  uint capacity;
  float epsilon;
  float theta;
  uint src_row_offset;
};

[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_draft_context_rope_cache_append_5layer_offset(
    device const bfloat *context_kv [[buffer(0)]],
    device const bfloat *k_weight0 [[buffer(1)]],
    device const bfloat *k_weight1 [[buffer(2)]],
    device const bfloat *k_weight2 [[buffer(3)]],
    device const bfloat *k_weight3 [[buffer(4)]],
    device const bfloat *k_weight4 [[buffer(5)]],
    device bfloat *ck0 [[buffer(6)]],
    device bfloat *cv0 [[buffer(7)]],
    device bfloat *ck1 [[buffer(8)]],
    device bfloat *cv1 [[buffer(9)]],
    device bfloat *ck2 [[buffer(10)]],
    device bfloat *cv2 [[buffer(11)]],
    device bfloat *ck3 [[buffer(12)]],
    device bfloat *cv3 [[buffer(13)]],
    device bfloat *ck4 [[buffer(14)]],
    device bfloat *cv4 [[buffer(15)]],
    device const uchar *rope_table [[buffer(16)]],
    constant ContextRopeAppendOffsetParams &p [[buffer(17)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 group [[threadgroup_position_in_grid]]) {
  if (p.capacity == 0u || p.kv_heads == 0u)
    return;
  const uint heads5 = 5u * p.kv_heads;
  const uint t = group.y / heads5;
  if (t >= p.tokens)
    return;
  const uint lh = group.y % heads5;
  const uint layer = lh / p.kv_heads;
  const uint head = lh % p.kv_heads;

  device const bfloat *k_weight = k_weight0;
  device bfloat *cache_keys = ck0;
  device bfloat *cache_values = cv0;
  if (layer == 1u) {
    k_weight = k_weight1;
    cache_keys = ck1;
    cache_values = cv1;
  } else if (layer == 2u) {
    k_weight = k_weight2;
    cache_keys = ck2;
    cache_values = cv2;
  } else if (layer == 3u) {
    k_weight = k_weight3;
    cache_keys = ck3;
    cache_values = cv3;
  } else if (layer == 4u) {
    k_weight = k_weight4;
    cache_keys = ck4;
    cache_values = cv4;
  }

  const ulong kv_width = ulong(p.kv_heads) * p.dim;
  const ulong src_k = ulong(p.src_row_offset + t) * (10ul * kv_width) +
                      ulong(layer) * (2ul * kv_width) + ulong(head) * p.dim;
  const ulong src_v = src_k + kv_width;
  const uint dst_row = (p.position + t) % p.capacity;
  const ulong dst_off = ulong(dst_row) * kv_width + ulong(head) * p.dim;
  const uint half_dim = p.dim >> 1u;

  float square = 0.0f;
  for (uint f = lane; f < p.dim; f += 32u) {
    const float kv_f = float(context_kv[src_k + f]);
    square = fma(kv_f, kv_f, square);
  }
  const float inverse = rsqrt(simd_sum(square) / float(p.dim) + p.epsilon);
  const uint rope_pos = p.position + t;
  for (uint pair = lane; pair < half_dim; pair += 32u) {
    const float left = float(bfloat(float(context_kv[src_k + pair]) * inverse *
                                    float(k_weight[pair])));
    const float right =
        float(bfloat(float(context_kv[src_k + half_dim + pair]) * inverse *
                     float(k_weight[half_dim + pair])));
    float c = 1.0f;
    float s = 0.0f;
    draft_rope_sincos_exact(rope_table, rope_pos, pair, half_dim, p.theta, c,
                            s);
    cache_keys[dst_off + pair] = bfloat(left * c - right * s);
    cache_keys[dst_off + half_dim + pair] = bfloat(left * s + right * c);
  }
  for (uint f = lane; f < p.dim; f += 32u) {
    cache_values[dst_off + f] = context_kv[src_v + f];
  }
}

struct Attention {
  uint tokens, context, query_heads, kv_heads, dim, window, capacity;
  uint q_stride, nk_stride, is_causal;
};

struct DraftAttentionSplitParams {
  uint tokens, context, query_heads, kv_heads, dim, window, capacity;
  uint q_stride, nk_stride, is_causal, num_splits, g_tiles;
};

struct DraftAttentionMergeParams {
  uint tokens, query_heads, num_splits, pad;
};

inline void draft_online_softmax_weights(float score, thread float &maximum,
                                         thread float &old_scale,
                                         thread float &weight) {
  if (score > maximum) {
    old_scale = (maximum == -INFINITY || score == INFINITY)
                    ? 0.0f
                    : exp(maximum - score);
    weight = 1.0f;
    maximum = score;
  } else {
    old_scale = (maximum == -INFINITY) ? 0.0f : 1.0f;
    weight = (maximum == -INFINITY)
                 ? 0.0f
                 : (maximum == INFINITY ? (score == INFINITY ? 1.0f : 0.0f)
                                        : exp(score - maximum));
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_draft_attention(device const bfloat *q [[buffer(0)]],
                                    device const bfloat *nk [[buffer(1)]],
                                    device const bfloat *nv [[buffer(2)]],
                                    device const bfloat *ck [[buffer(3)]],
                                    device const bfloat *cv [[buffer(4)]],
                                    device bfloat *output [[buffer(5)]],
                                    constant Attention &p [[buffer(6)]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg_id [[simdgroup_index_in_threadgroup]],
                                    uint num_sgs [[simdgroups_per_threadgroup]],
                                    uint3 group
                                    [[threadgroup_position_in_grid]]) {
  threadgroup float tg_max[8];
  threadgroup float tg_den[8];
  threadgroup float4 tg_acc0[8 * 32];
  threadgroup float4 tg_acc1[8 * 32];

  uint t = group.y / p.query_heads, head = group.y % p.query_heads;
  if (t >= p.tokens)
    return;
  uint kv = head / (p.query_heads / p.kv_heads);
  ulong qw = ulong(p.query_heads) * p.dim, kw = ulong(p.kv_heads) * p.dim;
  const ulong q_row_stride = p.q_stride ? ulong(p.q_stride) : qw;
  const ulong nk_row_stride = p.nk_stride ? ulong(p.nk_stride) : kw;
  const float scale = rsqrt(float(p.dim));
  const uint raw_first =
      (p.context + t >= p.window) ? (p.context + t - p.window + 1u) : 0u;
  const uint first =
      (p.is_causal != 0u) ? raw_first : min(p.context, raw_first);
  const uint end_idx =
      (p.is_causal != 0u) ? min(p.context + p.tokens, p.context + t + 1u)
                          : (p.context + p.tokens);
  const uint total_keys = (end_idx > first) ? (end_idx - first) : 0u;
  const uint active_sgs =
      (num_sgs > 1u && total_keys > 64u && (p.dim == 128u || p.dim == 256u))
          ? min(num_sgs, 8u)
          : 1u;
  const ulong q_src_offset = ulong(t) * q_row_stride + ulong(head) * p.dim;
  const ulong out_offset = ulong(t) * qw + ulong(head) * p.dim;

  if (p.dim == 256u) {
    if (active_sgs == 1u && sg_id > 0u)
      return;
    const uint chunk = (total_keys + active_sgs - 1u) / active_sgs;
    const uint c_beg =
        (sg_id < active_sgs) ? min(end_idx, first + sg_id * chunk) : end_idx;
    const uint c_end =
        (sg_id < active_sgs) ? min(end_idx, c_beg + chunk) : end_idx;
    device const bfloat4 *qv =
        reinterpret_cast<device const bfloat4 *>(q + q_src_offset + lane * 8u);
    const float4 q0 = float4(qv[0]);
    const float4 q1 = float4(qv[1]);
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    float maximum = -INFINITY;
    float denominator = 0.0f;
    for (uint index = c_beg; index < c_end; ++index) {
      const bool noise = index >= p.context;
      const uint row =
          noise ? index - p.context : (p.capacity ? index % p.capacity : 0u);
      const ulong k_stride = noise ? nk_row_stride : kw;
      device const bfloat4 *key4 = reinterpret_cast<device const bfloat4 *>(
          (noise ? nk : ck) + ulong(row) * k_stride + ulong(kv) * 256u +
          lane * 8u);
      const bfloat4 k0 = key4[0];
      const bfloat4 k1 = key4[1];
      float score = fma(q0.x, float(k0.x), 0.0f);
      score = fma(q0.y, float(k0.y), score);
      score = fma(q0.z, float(k0.z), score);
      score = fma(q0.w, float(k0.w), score);
      score = fma(q1.x, float(k1.x), score);
      score = fma(q1.y, float(k1.y), score);
      score = fma(q1.z, float(k1.z), score);
      score = fma(q1.w, float(k1.w), score);
      score = simd_sum(score) * scale;
      if (!isnan(score)) {
        float old_scale = 0.0f, weight = 0.0f;
        draft_online_softmax_weights(score, maximum, old_scale, weight);
        denominator = denominator * old_scale + weight;
        device const bfloat4 *val4 = reinterpret_cast<device const bfloat4 *>(
            (noise ? nv : cv) + ulong(row) * k_stride + ulong(kv) * 256u +
            lane * 8u);
        acc0 = acc0 * old_scale + weight * float4(val4[0]);
        acc1 = acc1 * old_scale + weight * float4(val4[1]);
      }
    }
    if (active_sgs > 1u) {
      if (sg_id < active_sgs) {
        if (lane == 0u) {
          tg_max[sg_id] = maximum;
          tg_den[sg_id] = denominator;
        }
        tg_acc0[sg_id * 32u + lane] = acc0;
        tg_acc1[sg_id * 32u + lane] = acc1;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg_id > 0u)
        return;
      for (uint s = 1u; s < active_sgs; ++s) {
        const float d_s = tg_den[s];
        if (d_s <= 0.0f)
          continue;
        const float m_s = tg_max[s];
        const float4 a0_s = tg_acc0[s * 32u + lane];
        const float4 a1_s = tg_acc1[s * 32u + lane];
        if (denominator <= 0.0f) {
          maximum = m_s;
          denominator = d_s;
          acc0 = a0_s;
          acc1 = a1_s;
        } else {
          const float m_new = max(maximum, m_s);
          const float sc_cur =
              (maximum == m_new) ? 1.0f : exp(maximum - m_new);
          const float sc_s = (m_s == m_new) ? 1.0f : exp(m_s - m_new);
          denominator = denominator * sc_cur + d_s * sc_s;
          acc0 = acc0 * sc_cur + a0_s * sc_s;
          acc1 = acc1 * sc_cur + a1_s * sc_s;
          maximum = m_new;
        }
      }
    }
    device bfloat4 *ov =
        reinterpret_cast<device bfloat4 *>(output + out_offset + lane * 8u);
    if (denominator > 0.0f) {
      const float inv_d = 1.0f / denominator;
      ov[0] = bfloat4(acc0 * inv_d);
      ov[1] = bfloat4(acc1 * inv_d);
    } else {
      ov[0] = bfloat4(bfloat(0.0f));
      ov[1] = bfloat4(bfloat(0.0f));
    }
    return;
  }

  if (p.dim == 128u) {
    if (active_sgs == 1u && sg_id > 0u)
      return;
    const uint chunk = (total_keys + active_sgs - 1u) / active_sgs;
    const uint c_beg =
        (sg_id < active_sgs) ? min(end_idx, first + sg_id * chunk) : end_idx;
    const uint c_end =
        (sg_id < active_sgs) ? min(end_idx, c_beg + chunk) : end_idx;
    device const bfloat4 *qv =
        reinterpret_cast<device const bfloat4 *>(q + q_src_offset + lane * 4u);
    const float4 q0 = float4(qv[0]);
    float4 acc0 = float4(0.0f);
    float maximum = -INFINITY;
    float denominator = 0.0f;
    for (uint index = c_beg; index < c_end; ++index) {
      const bool noise = index >= p.context;
      const uint row =
          noise ? index - p.context : (p.capacity ? index % p.capacity : 0u);
      const ulong k_stride = noise ? nk_row_stride : kw;
      device const bfloat4 *key4 = reinterpret_cast<device const bfloat4 *>(
          (noise ? nk : ck) + ulong(row) * k_stride + ulong(kv) * 128u +
          lane * 4u);
      const bfloat4 k0 = key4[0];
      float score = fma(q0.x, float(k0.x), 0.0f);
      score = fma(q0.y, float(k0.y), score);
      score = fma(q0.z, float(k0.z), score);
      score = fma(q0.w, float(k0.w), score);
      score = simd_sum(score) * scale;
      if (!isnan(score)) {
        float old_scale = 0.0f, weight = 0.0f;
        draft_online_softmax_weights(score, maximum, old_scale, weight);
        denominator = denominator * old_scale + weight;
        device const bfloat4 *val4 = reinterpret_cast<device const bfloat4 *>(
            (noise ? nv : cv) + ulong(row) * k_stride + ulong(kv) * 128u +
            lane * 4u);
        acc0 = acc0 * old_scale + weight * float4(val4[0]);
      }
    }
    if (active_sgs > 1u) {
      if (sg_id < active_sgs) {
        if (lane == 0u) {
          tg_max[sg_id] = maximum;
          tg_den[sg_id] = denominator;
        }
        tg_acc0[sg_id * 32u + lane] = acc0;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg_id > 0u)
        return;
      for (uint s = 1u; s < active_sgs; ++s) {
        const float d_s = tg_den[s];
        if (d_s <= 0.0f)
          continue;
        const float m_s = tg_max[s];
        const float4 a0_s = tg_acc0[s * 32u + lane];
        if (denominator <= 0.0f) {
          maximum = m_s;
          denominator = d_s;
          acc0 = a0_s;
        } else {
          const float m_new = max(maximum, m_s);
          const float sc_cur =
              (maximum == m_new) ? 1.0f : exp(maximum - m_new);
          const float sc_s = (m_s == m_new) ? 1.0f : exp(m_s - m_new);
          denominator = denominator * sc_cur + d_s * sc_s;
          acc0 = acc0 * sc_cur + a0_s * sc_s;
          maximum = m_new;
        }
      }
    }
    device bfloat4 *ov =
        reinterpret_cast<device bfloat4 *>(output + out_offset + lane * 4u);
    if (denominator > 0.0f) {
      ov[0] = bfloat4(acc0 / denominator);
    } else {
      ov[0] = bfloat4(bfloat(0.0f));
    }
    return;
  }

  if (sg_id > 0u)
    return;

  const auto load_q = [&](uint idx) -> float {
    const uint f = lane + idx * 32u;
    return f < p.dim ? float(q[q_src_offset + f]) : 0.0f;
  };
  const float4 qr0 = float4(load_q(0u), load_q(1u), load_q(2u), load_q(3u));
  const float4 qr1 = float4(load_q(4u), load_q(5u), load_q(6u), load_q(7u));
  float4 ac0 = float4(0.0f);
  float4 ac1 = float4(0.0f);
  float maximum = -INFINITY, denominator = 0.0f;
  for (uint index = first; index < end_idx; ++index) {
    bool noise = index >= p.context;
    uint row =
        noise ? index - p.context : (p.capacity ? index % p.capacity : 0u);
    const ulong k_stride = noise ? nk_row_stride : kw;
    device const bfloat *key =
        (noise ? nk : ck) + ulong(row) * k_stride + ulong(kv) * p.dim;
    device const bfloat *value =
        (noise ? nv : cv) + ulong(row) * k_stride + ulong(kv) * p.dim;
    float score = 0.0f;
    if (lane + 0u * 32u < p.dim) score = fma(qr0.x, float(key[lane + 0u * 32u]), score);
    if (lane + 1u * 32u < p.dim) score = fma(qr0.y, float(key[lane + 1u * 32u]), score);
    if (lane + 2u * 32u < p.dim) score = fma(qr0.z, float(key[lane + 2u * 32u]), score);
    if (lane + 3u * 32u < p.dim) score = fma(qr0.w, float(key[lane + 3u * 32u]), score);
    if (lane + 4u * 32u < p.dim) score = fma(qr1.x, float(key[lane + 4u * 32u]), score);
    if (lane + 5u * 32u < p.dim) score = fma(qr1.y, float(key[lane + 5u * 32u]), score);
    if (lane + 6u * 32u < p.dim) score = fma(qr1.z, float(key[lane + 6u * 32u]), score);
    if (lane + 7u * 32u < p.dim) score = fma(qr1.w, float(key[lane + 7u * 32u]), score);
    score = simd_sum(score) * scale;
    if (!isnan(score)) {
      float old = 0.0f, weight = 0.0f;
      draft_online_softmax_weights(score, maximum, old, weight);
      denominator = denominator * old + weight;
      const auto lv = [&](uint idx) -> float {
        const uint f = lane + idx * 32u;
        return f < p.dim ? float(value[f]) : 0.0f;
      };
      ac0 = ac0 * old + weight * float4(lv(0u), lv(1u), lv(2u), lv(3u));
      ac1 = ac1 * old + weight * float4(lv(4u), lv(5u), lv(6u), lv(7u));
    }
  }
  const auto store_o = [&](uint idx, float val) {
    const uint f = lane + idx * 32u;
    if (f < p.dim)
      output[out_offset + f] =
          denominator > 0.0f ? bfloat(val / denominator) : bfloat(0.0f);
  };
  store_o(0u, ac0.x);
  store_o(1u, ac0.y);
  store_o(2u, ac0.z);
  store_o(3u, ac0.w);
  store_o(4u, ac1.x);
  store_o(5u, ac1.y);
  store_o(6u, ac1.z);
  store_o(7u, ac1.w);
}

// GQA-grouped split-KV causal/bidirectional draft attention for head_dim == 128.
// Shares each KV head's 2048-token K/V slice across up to 8 GQA query heads x 2
// block tokens (16 queries per TG, 4 KiB TG SRAM, <= 56 GPR, 0 B spill), cutting
// redundant KV reads by up to 16x while enabling 2-TG/core residency across
// exact 80-core waves on M5 Ultra.
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_draft_attention_gqa_split(
    device const bfloat *q [[buffer(0)]],
    device const bfloat *nk [[buffer(1)]],
    device const bfloat *nv [[buffer(2)]],
    device const bfloat *ck [[buffer(3)]],
    device const bfloat *cv [[buffer(4)]],
    device float4 *partial_out [[buffer(5)]],
    device float2 *partial_lse [[buffer(6)]],
    constant DraftAttentionSplitParams &p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 group [[threadgroup_position_in_grid]]) {
  threadgroup bfloat4 tg_k[8][32];
  threadgroup bfloat4 tg_v[8][32];

  const uint split_id = group.x;
  const uint n_pairs = (p.g_tiles >> 16u) ? (p.g_tiles >> 16u) : 4u;
  const uint g_tiles = p.g_tiles & 0xffffu;
  const uint t_pair = group.y % n_pairs;
  const uint t_base = t_pair * 2u;
  const uint qg = group.y / n_pairs;
  const uint kv = qg / g_tiles;
  const uint g_tile = qg % g_tiles;
  const uint gqa = p.query_heads / p.kv_heads;
  const uint g_idx = g_tile * 8u + sg_id;
  const bool head_active = (kv < p.kv_heads) && (g_idx < gqa);
  const uint head = kv * gqa + g_idx;

  if (split_id >= p.num_splits || t_base >= p.tokens || kv >= p.kv_heads) {
    return;
  }

  const bool has_t1 = (t_base + 1u < p.tokens);
  const uint rf0 =
      (p.context + t_base >= p.window) ? (p.context + t_base - p.window + 1u) : 0u;
  const uint first0 = (p.is_causal != 0u) ? rf0 : min(p.context, rf0);
  const uint end0 = (p.is_causal != 0u)
                        ? min(p.context + p.tokens, p.context + t_base + 1u)
                        : (p.context + p.tokens);

  uint first1 = 0xffffffffu;
  uint end1 = 0u;
  if (has_t1) {
    const uint rf1 = (p.context + t_base + 1u >= p.window)
                         ? (p.context + t_base + 1u - p.window + 1u)
                         : 0u;
    first1 = (p.is_causal != 0u) ? rf1 : min(p.context, rf1);
    end1 = (p.is_causal != 0u)
               ? min(p.context + p.tokens, p.context + t_base + 2u)
               : (p.context + p.tokens);
  }

  uint u_first = (end0 > first0) ? first0 : 0xffffffffu;
  uint u_end = (end0 > first0) ? end0 : 0u;
  if (has_t1 && end1 > first1) {
    u_first = min(u_first, first1);
    u_end = max(u_end, end1);
  }
  const uint max_first = has_t1 ? max(first0, first1) : first0;
  const uint min_end = has_t1 ? min(end0, end1) : end0;

  const uint u_total = (u_end > u_first) ? (u_end - u_first) : 0u;
  const uint chunk = (u_total + p.num_splits - 1u) / p.num_splits;
  const uint s_beg =
      (u_total > 0u) ? min(u_end, u_first + split_id * chunk) : 0u;
  const uint s_end = (u_total > 0u) ? min(u_end, s_beg + chunk) : 0u;

  if (s_beg >= s_end) {
    if (head_active && lane == 0u) {
      const ulong l0 =
          (ulong(t_base) * p.query_heads + ulong(head)) * p.num_splits +
          split_id;
      partial_lse[l0] = float2(-INFINITY, 0.0f);
      if (has_t1) {
        partial_lse[l0 + ulong(p.query_heads) * p.num_splits] =
            float2(-INFINITY, 0.0f);
      }
    }
    return;
  }

  const ulong qw = ulong(p.query_heads) * 128ul;
  const ulong kw = ulong(p.kv_heads) * 128ul;
  const ulong q_row_stride = p.q_stride ? ulong(p.q_stride) : qw;
  const ulong nk_row_stride = p.nk_stride ? ulong(p.nk_stride) : kw;
  const float scale = rsqrt(128.0f);

  float4 q0 = float4(0.0f);
  float4 q1 = float4(0.0f);
  if (head_active) {
    const ulong q_col = ulong(head) * 128ul + ulong(lane) * 4ul;
    q0 = float4(*reinterpret_cast<device const bfloat4 *>(
        q + ulong(t_base) * q_row_stride + q_col));
    if (has_t1) {
      q1 = float4(*reinterpret_cast<device const bfloat4 *>(
          q + ulong(t_base + 1u) * q_row_stride + q_col));
    }
  }

  float4 acc0 = float4(0.0f);
  float4 acc1 = float4(0.0f);
  float m0 = -INFINITY, m1 = -INFINITY;
  float d0 = 0.0f, d1 = 0.0f;

  const bool full_two = has_t1 && (min_end > max_first);
  const ulong kv_col = ulong(kv) * 128ul + ulong(lane) * 4ul;

  for (uint batch = s_beg; batch < s_end; batch += 8u) {
    const uint cnt = min(8u, s_end - batch);
    if (sg_id < cnt) {
      const uint index = batch + sg_id;
      const bool noise = index >= p.context;
      const uint row =
          noise ? (index - p.context) : (p.capacity ? (index % p.capacity) : 0u);
      const ulong k_stride = noise ? nk_row_stride : kw;
      const ulong off = ulong(row) * k_stride + kv_col;
      tg_k[sg_id][lane] =
          *reinterpret_cast<device const bfloat4 *>((noise ? nk : ck) + off);
      tg_v[sg_id][lane] =
          *reinterpret_cast<device const bfloat4 *>((noise ? nv : cv) + off);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (head_active) {
      const bool both_valid =
          full_two && (batch >= max_first) && (batch + cnt <= min_end);
      if (both_valid) {
        for (uint w = 0u; w < cnt; ++w) {
          const float4 fk = float4(tg_k[w][lane]);
          const float4 fv = float4(tg_v[w][lane]);
          float2 s = simd_sum(float2(dot(q0, fk), dot(q1, fk))) * scale;
          if (!isnan(s.x)) {
            float os = 0.0f, wt = 0.0f;
            draft_online_softmax_weights(s.x, m0, os, wt);
            d0 = fma(d0, os, wt);
            acc0 = fma(float4(wt), fv, acc0 * os);
          }
          if (!isnan(s.y)) {
            float os = 0.0f, wt = 0.0f;
            draft_online_softmax_weights(s.y, m1, os, wt);
            d1 = fma(d1, os, wt);
            acc1 = fma(float4(wt), fv, acc1 * os);
          }
        }
      } else {
        for (uint w = 0u; w < cnt; ++w) {
          const uint index = batch + w;
          const float4 fk = float4(tg_k[w][lane]);
          const float4 fv = float4(tg_v[w][lane]);
          float2 s = simd_sum(float2(dot(q0, fk), dot(q1, fk))) * scale;
          if (index >= first0 && index < end0 && !isnan(s.x)) {
            float os = 0.0f, wt = 0.0f;
            draft_online_softmax_weights(s.x, m0, os, wt);
            d0 = fma(d0, os, wt);
            acc0 = fma(float4(wt), fv, acc0 * os);
          }
          if (has_t1 && index >= first1 && index < end1 && !isnan(s.y)) {
            float os = 0.0f, wt = 0.0f;
            draft_online_softmax_weights(s.y, m1, os, wt);
            d1 = fma(d1, os, wt);
            acc1 = fma(float4(wt), fv, acc1 * os);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (head_active) {
    const ulong s0 =
        (ulong(t_base) * p.query_heads + ulong(head)) * p.num_splits + split_id;
    partial_out[s0 * 32ul + lane] = acc0;
    if (lane == 0u) {
      partial_lse[s0] = float2(m0, d0);
    }
    if (has_t1) {
      const ulong s1 = s0 + ulong(p.query_heads) * p.num_splits;
      partial_out[s1 * 32ul + lane] = acc1;
      if (lane == 0u) {
        partial_lse[s1] = float2(m1, d1);
      }
    }
  }
}

// [MODEL:Qwen3.8-Flash-Next] GQA=4 4-token/TG split-KV draft attention for
// head_dim == 128 (32Q / 8KV): sg 0..3 compute {t0, t1} and sg 4..7 compute
// {t2, t3} for the same KV head, eliminating the 50% inactive-SG waste of the
// generic 8-SG GQA split kernel while halving 2048-window draft KV bandwidth
// and hitting exact 240 TGs (3.0 x 80 cores @ splits=15, 4 KiB SRAM, <=56 GPR).
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_draft_attention_gqa4_t4_split(
    device const bfloat *q [[buffer(0)]],
    device const bfloat *nk [[buffer(1)]],
    device const bfloat *nv [[buffer(2)]],
    device const bfloat *ck [[buffer(3)]],
    device const bfloat *cv [[buffer(4)]],
    device float4 *partial_out [[buffer(5)]],
    device float2 *partial_lse [[buffer(6)]],
    constant DraftAttentionSplitParams &p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 group [[threadgroup_position_in_grid]]) {
  threadgroup bfloat4 tg_k[8][32];
  threadgroup bfloat4 tg_v[8][32];

  const uint split_id = group.x;
  const uint n_quads = (p.g_tiles >= 2u) ? p.g_tiles : 2u;
  const uint t_quad = group.y % n_quads;
  const uint kv = group.y / n_quads;
  const uint quad_t0 = t_quad * 4u;

  if (split_id >= p.num_splits || quad_t0 >= p.tokens || kv >= p.kv_heads) {
    return;
  }

  uint u_first = 0xffffffffu;
  uint u_end = 0u;
  const uint quad_end = min(p.tokens, quad_t0 + 4u);
  for (uint qt = quad_t0; qt < quad_end; ++qt) {
    const uint rf_q =
        (p.context + qt >= p.window) ? (p.context + qt - p.window + 1u) : 0u;
    const uint fq = (p.is_causal != 0u) ? rf_q : min(p.context, rf_q);
    const uint eq = (p.is_causal != 0u)
                        ? min(p.context + p.tokens, p.context + qt + 1u)
                        : (p.context + p.tokens);
    if (eq > fq) {
      u_first = min(u_first, fq);
      u_end = max(u_end, eq);
    }
  }

  const uint u_total = (u_end > u_first) ? (u_end - u_first) : 0u;
  const uint chunk = (u_total + p.num_splits - 1u) / p.num_splits;
  const uint s_beg =
      (u_total > 0u) ? min(u_end, u_first + split_id * chunk) : 0u;
  const uint s_end = (u_total > 0u) ? min(u_end, s_beg + chunk) : 0u;

  const uint half_idx = sg_id >> 2u;
  const uint g_idx = sg_id & 3u;
  const uint head = kv * 4u + g_idx;
  const uint t_base = quad_t0 + half_idx * 2u;
  const bool has_t0 = (t_base < p.tokens);
  const bool has_t1 = (t_base + 1u < p.tokens);

  if (s_beg >= s_end) {
    if (has_t0 && lane == 0u) {
      const ulong l0 =
          (ulong(t_base) * p.query_heads + ulong(head)) * p.num_splits +
          split_id;
      partial_lse[l0] = float2(-INFINITY, 0.0f);
      if (has_t1) {
        partial_lse[l0 + ulong(p.query_heads) * p.num_splits] =
            float2(-INFINITY, 0.0f);
      }
    }
    return;
  }

  uint first0 = 0xffffffffu;
  uint end0 = 0u;
  uint first1 = 0xffffffffu;
  uint end1 = 0u;
  if (has_t0) {
    const uint rf0 = (p.context + t_base >= p.window)
                         ? (p.context + t_base - p.window + 1u)
                         : 0u;
    first0 = (p.is_causal != 0u) ? rf0 : min(p.context, rf0);
    end0 = (p.is_causal != 0u)
               ? min(p.context + p.tokens, p.context + t_base + 1u)
               : (p.context + p.tokens);
  }
  if (has_t1) {
    const uint rf1 = (p.context + t_base + 1u >= p.window)
                         ? (p.context + t_base + 1u - p.window + 1u)
                         : 0u;
    first1 = (p.is_causal != 0u) ? rf1 : min(p.context, rf1);
    end1 = (p.is_causal != 0u)
               ? min(p.context + p.tokens, p.context + t_base + 2u)
               : (p.context + p.tokens);
  }
  const uint max_first = has_t1 ? max(first0, first1) : first0;
  const uint min_end = has_t1 ? min(end0, end1) : end0;
  const bool full_two = has_t1 && (min_end > max_first);

  const ulong qw = ulong(p.query_heads) * 128ul;
  const ulong kw = ulong(p.kv_heads) * 128ul;
  const ulong q_row_stride = p.q_stride ? ulong(p.q_stride) : qw;
  const ulong nk_row_stride = p.nk_stride ? ulong(p.nk_stride) : kw;
  const float scale = rsqrt(128.0f);

  float4 q0 = float4(0.0f);
  float4 q1 = float4(0.0f);
  if (has_t0) {
    const ulong q_col = ulong(head) * 128ul + ulong(lane) * 4ul;
    q0 = float4(*reinterpret_cast<device const bfloat4 *>(
        q + ulong(t_base) * q_row_stride + q_col));
    if (has_t1) {
      q1 = float4(*reinterpret_cast<device const bfloat4 *>(
          q + ulong(t_base + 1u) * q_row_stride + q_col));
    }
  }

  float4 acc0 = float4(0.0f);
  float4 acc1 = float4(0.0f);
  float m0 = -INFINITY, m1 = -INFINITY;
  float d0 = 0.0f, d1 = 0.0f;

  const ulong kv_col = ulong(kv) * 128ul + ulong(lane) * 4ul;

  for (uint batch = s_beg; batch < s_end; batch += 8u) {
    const uint cnt = min(8u, s_end - batch);
    if (sg_id < cnt) {
      const uint index = batch + sg_id;
      const bool noise = index >= p.context;
      const uint row =
          noise ? (index - p.context) : (p.capacity ? (index % p.capacity) : 0u);
      const ulong k_stride = noise ? nk_row_stride : kw;
      const ulong off = ulong(row) * k_stride + kv_col;
      tg_k[sg_id][lane] =
          *reinterpret_cast<device const bfloat4 *>((noise ? nk : ck) + off);
      tg_v[sg_id][lane] =
          *reinterpret_cast<device const bfloat4 *>((noise ? nv : cv) + off);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (has_t0) {
      const bool both_valid =
          full_two && (batch >= max_first) && (batch + cnt <= min_end);
      if (both_valid) {
        for (uint w = 0u; w < cnt; ++w) {
          const float4 fk = float4(tg_k[w][lane]);
          const float4 fv = float4(tg_v[w][lane]);
          float2 s = simd_sum(float2(dot(q0, fk), dot(q1, fk))) * scale;
          if (!isnan(s.x)) {
            float os = 0.0f, wt = 0.0f;
            draft_online_softmax_weights(s.x, m0, os, wt);
            d0 = fma(d0, os, wt);
            acc0 = fma(float4(wt), fv, acc0 * os);
          }
          if (!isnan(s.y)) {
            float os = 0.0f, wt = 0.0f;
            draft_online_softmax_weights(s.y, m1, os, wt);
            d1 = fma(d1, os, wt);
            acc1 = fma(float4(wt), fv, acc1 * os);
          }
        }
      } else {
        for (uint w = 0u; w < cnt; ++w) {
          const uint index = batch + w;
          const float4 fk = float4(tg_k[w][lane]);
          const float4 fv = float4(tg_v[w][lane]);
          float2 s = simd_sum(float2(dot(q0, fk), dot(q1, fk))) * scale;
          if (index >= first0 && index < end0 && !isnan(s.x)) {
            float os = 0.0f, wt = 0.0f;
            draft_online_softmax_weights(s.x, m0, os, wt);
            d0 = fma(d0, os, wt);
            acc0 = fma(float4(wt), fv, acc0 * os);
          }
          if (has_t1 && index >= first1 && index < end1 && !isnan(s.y)) {
            float os = 0.0f, wt = 0.0f;
            draft_online_softmax_weights(s.y, m1, os, wt);
            d1 = fma(d1, os, wt);
            acc1 = fma(float4(wt), fv, acc1 * os);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (has_t0) {
    const ulong s0 =
        (ulong(t_base) * p.query_heads + ulong(head)) * p.num_splits + split_id;
    partial_out[s0 * 32ul + lane] = acc0;
    if (lane == 0u) {
      partial_lse[s0] = float2(m0, d0);
    }
    if (has_t1) {
      const ulong s1 = s0 + ulong(p.query_heads) * p.num_splits;
      partial_out[s1 * 32ul + lane] = acc1;
      if (lane == 0u) {
        partial_lse[s1] = float2(m1, d1);
      }
    }
  }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_draft_attention_gqa_merge(
    device const float4 *partial_out [[buffer(0)]],
    device const float2 *partial_lse [[buffer(1)]],
    device bfloat *output [[buffer(2)]],
    constant DraftAttentionMergeParams &p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 group [[threadgroup_position_in_grid]]) {
  const uint qh_idx = group.y * 2u + sg_id;
  const uint t = qh_idx / p.query_heads;
  const uint head = qh_idx % p.query_heads;
  if (t >= p.tokens) {
    return;
  }
  const ulong base_split =
      (ulong(t) * p.query_heads + ulong(head)) * p.num_splits;
  const float2 lse0 = (lane < p.num_splits) ? partial_lse[base_split + lane]
                                            : float2(-INFINITY, 0.0f);
  const float2 lse1 = (lane + 32u < p.num_splits)
                          ? partial_lse[base_split + lane + 32u]
                          : float2(-INFINITY, 0.0f);
  const float m0 = (lse0.y > 0.0f) ? lse0.x : -INFINITY;
  const float m1 = (lse1.y > 0.0f) ? lse1.x : -INFINITY;
  const float m_all = simd_max(max(m0, m1));
  const ulong out_offset = (ulong(t) * p.query_heads + ulong(head)) * 128ul;
  device bfloat4 *ov =
      reinterpret_cast<device bfloat4 *>(output + out_offset + lane * 4u);
  if (!isfinite(m_all)) {
    ov[0] = bfloat4(bfloat(0.0f));
    return;
  }
  const float a0 = (lse0.y > 0.0f) ? exp(lse0.x - m_all) : 0.0f;
  const float a1 = (lse1.y > 0.0f) ? exp(lse1.x - m_all) : 0.0f;
  const float d_all = simd_sum(fma(lse0.y, a0, lse1.y * a1));
  if (!(d_all > 0.0f)) {
    ov[0] = bfloat4(bfloat(0.0f));
    return;
  }
  const float inv_d = 1.0f / d_all;
  const float sc0 = a0 * inv_d;
  const float sc1 = a1 * inv_d;
  float4 acc = float4(0.0f);
  const uint n0 = min(p.num_splits, 32u);
  for (uint s = 0u; s < n0; ++s) {
    const float ws = simd_broadcast(sc0, ushort(s));
    if (ws > 0.0f) {
      acc = fma(float4(ws), partial_out[(base_split + s) * 32ul + lane], acc);
    }
  }
  for (uint s = 32u; s < p.num_splits; ++s) {
    const float ws = simd_broadcast(sc1, ushort(s - 32u));
    if (ws > 0.0f) {
      acc = fma(float4(ws), partial_out[(base_split + s) * 32ul + lane], acc);
    }
  }
  ov[0] = bfloat4(acc);
}

// Target layer features remain on the GPU. Only newly committed rows are
// copied into the temporary FC input, then projected into persistent caches.
// When ring_rows > 0, target feature_history is a cyclic ring buffer indexed
// modulo ring_rows while p.position remains the true logical token position.
struct ContextGather {
  uint tokens, width, position, ring_rows;
};
kernel void omlx_m5_draft_context_gather(device const bfloat *source
                                         [[buffer(0)]],
                                         device bfloat *out [[buffer(1)]],
                                         constant ContextGather &p
                                         [[buffer(2)]],
                                         uint i [[thread_position_in_grid]]) {
  if (ulong(i) >= ulong(p.tokens) * p.width)
    return;
  const uint t = i / p.width;
  const uint col = i % p.width;
  const uint src_row =
      p.ring_rows ? ((p.position + t) % p.ring_rows) : (p.position + t);
  out[i] = source[ulong(src_row) * p.width + col];
}

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_draft_context_gather_vec8(
    device const bfloat *source [[buffer(0)]],
    device bfloat *out [[buffer(1)]],
    constant ContextGather &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint vec_width = p.width >> 3u;
  const uint col8 = gid.x;
  const uint t = gid.y;
  if (t >= p.tokens || col8 >= vec_width)
    return;
  const uint src_row =
      p.ring_rows ? ((p.position + t) % p.ring_rows) : (p.position + t);
  device const uint4 *src4 =
      reinterpret_cast<device const uint4 *>(source + ulong(src_row) * p.width);
  device uint4 *dst4 =
      reinterpret_cast<device uint4 *>(out + ulong(t) * p.width);
  dst4[col8] = src4[col8];
}

struct ContextRows {
  uint tokens, width, position, capacity;
};
kernel void omlx_m5_draft_cache_append(device const bfloat *keys [[buffer(0)]],
                                       device const bfloat *values
                                       [[buffer(1)]],
                                       device bfloat *cache_keys [[buffer(2)]],
                                       device bfloat *cache_values
                                       [[buffer(3)]],
                                       constant ContextRows &p [[buffer(4)]],
                                       uint i [[thread_position_in_grid]]) {
  if (p.capacity == 0 || ulong(i) >= ulong(p.tokens) * p.width)
    return;
  uint row = (p.position + i / p.width) % p.capacity;
  ulong destination = ulong(row) * p.width + i % p.width;
  cache_keys[destination] = keys[i];
  cache_values[destination] = values[i];
}

// P03: the target shared head writes BF16 logits. Keep the full vocabulary on
// the GPU; only the selected K candidates leave the device.
struct SelectorParams {
  uint vocab, hidden, rank, top_k, blocks, groups, width, anchor, position;
  float temperature;
  float uniforms[15];
};
struct SelectorTwoSpanParams {
  uint active_vocab;
  uint prefix_n;
  uint tail_start;
  uint pad;
};
__attribute__((always_inline)) inline bool selector_better(float score, uint id,
                                                           float other,
                                                           uint other_id) {
  return score > other || (score == other && id < other_id);
}

__attribute__((always_inline)) inline void
selector_insert_top4(float v, uint id, thread float &v0, thread uint &i0,
                     thread float &v1, thread uint &i1, thread float &v2,
                     thread uint &i2, thread float &v3, thread uint &i3) {
  if (selector_better(v, id, v3, i3)) {
    if (selector_better(v, id, v2, i2)) {
      v3 = v2;
      i3 = i2;
      if (selector_better(v, id, v1, i1)) {
        v2 = v1;
        i2 = i1;
        if (selector_better(v, id, v0, i0)) {
          v1 = v0;
          i1 = i0;
          v0 = v;
          i0 = id;
        } else {
          v1 = v;
          i1 = id;
        }
      } else {
        v2 = v;
        i2 = id;
      }
    } else {
      v3 = v;
      i3 = id;
    }
  }
}

__attribute__((always_inline)) inline void selector_stage1_scan_thread(
    device const bfloat *row_logits, uint vocab, uint chunk, uint tid,
    bool has_upper_bound, float bound_v, uint bound_i, thread float &v0,
    thread uint &i0, thread float &v1, thread uint &i1, thread float &v2,
    thread uint &i2, thread float &v3, thread uint &i3) {
  v0 = -INFINITY;
  v1 = -INFINITY;
  v2 = -INFINITY;
  v3 = -INFINITY;
  i0 = 0xffffffffu;
  i1 = 0xffffffffu;
  i2 = 0xffffffffu;
  i3 = 0xffffffffu;
  const uint vocab4 = vocab >> 2u;
  const bool aligned4 = (reinterpret_cast<ulong>(row_logits) & 7ul) == 0ul;
  const uint start_vec = chunk * 256u + tid;
  if (aligned4) {
    device const bfloat4 *row_logits4 =
        reinterpret_cast<device const bfloat4 *>(row_logits);
    for (uint vec = start_vec; vec < vocab4; vec += 64u * 256u) {
      const float4 fv = float4(row_logits4[vec]);
      const uint base = vec << 2u;
      if (!has_upper_bound || selector_better(bound_v, bound_i, fv.x, base + 0u))
        selector_insert_top4(fv.x, base + 0u, v0, i0, v1, i1, v2, i2, v3, i3);
      if (!has_upper_bound || selector_better(bound_v, bound_i, fv.y, base + 1u))
        selector_insert_top4(fv.y, base + 1u, v0, i0, v1, i1, v2, i2, v3, i3);
      if (!has_upper_bound || selector_better(bound_v, bound_i, fv.z, base + 2u))
        selector_insert_top4(fv.z, base + 2u, v0, i0, v1, i1, v2, i2, v3, i3);
      if (!has_upper_bound || selector_better(bound_v, bound_i, fv.w, base + 3u))
        selector_insert_top4(fv.w, base + 3u, v0, i0, v1, i1, v2, i2, v3, i3);
    }
  } else {
    for (uint vec = start_vec; vec < vocab4; vec += 64u * 256u) {
      const uint base = vec << 2u;
      const float vx = float(row_logits[base + 0u]);
      const float vy = float(row_logits[base + 1u]);
      const float vz = float(row_logits[base + 2u]);
      const float vw = float(row_logits[base + 3u]);
      if (!has_upper_bound || selector_better(bound_v, bound_i, vx, base + 0u))
        selector_insert_top4(vx, base + 0u, v0, i0, v1, i1, v2, i2, v3, i3);
      if (!has_upper_bound || selector_better(bound_v, bound_i, vy, base + 1u))
        selector_insert_top4(vy, base + 1u, v0, i0, v1, i1, v2, i2, v3, i3);
      if (!has_upper_bound || selector_better(bound_v, bound_i, vz, base + 2u))
        selector_insert_top4(vz, base + 2u, v0, i0, v1, i1, v2, i2, v3, i3);
      if (!has_upper_bound || selector_better(bound_v, bound_i, vw, base + 3u))
        selector_insert_top4(vw, base + 3u, v0, i0, v1, i1, v2, i2, v3, i3);
    }
  }
  if ((vocab & 3u) != 0u && (vocab4 & (64u * 256u - 1u)) == start_vec) {
    for (uint t = vocab4 << 2u; t < vocab; ++t) {
      const float v = float(row_logits[t]);
      if (!has_upper_bound || selector_better(bound_v, bound_i, v, t))
        selector_insert_top4(v, t, v0, i0, v1, i1, v2, i2, v3, i3);
    }
  }
}

// Coalesced Zero-Spill Stage 1 Top-K (K <= 32, tuned for K=16 on M5 Ultra):
// Grid: {.width = 64 * 256, .height = 7}, Threads: {.width = 256}.
// 448 TGs across all 64 M5 Ultra GPU cores; 100% SIMD-coalesced bfloat4 SLC
// reads, pure scalar top-4 register cache + double-buffered 1-barrier warp
// reduction in 128B TG SRAM (0 bytes stack spill, 0-ULP selector_better).
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_selector_topk16_stage1(
    device const bfloat *logits [[buffer(0)]],
    device uint *partial_ids [[buffer(1)]],
    device float *partial_scores [[buffer(2)]],
    constant SelectorParams &p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint chunk = tg.x;
  const uint row = tg.y + 1u;
  if (chunk >= 64u || row >= p.width || p.top_k == 0u)
    return;
  const uint top_k = min(p.top_k, 32u);
  device const bfloat *row_logits = logits + ulong(row) * p.vocab;

  float v0, v1, v2, v3;
  uint i0, i1, i2, i3;
  selector_stage1_scan_thread(row_logits, p.vocab, chunk, tid, false, 0.0f, 0u,
                              v0, i0, v1, i1, v2, i2, v3, i3);

  threadgroup float sg_v[2][8];
  threadgroup uint sg_i[2][8];
  const ulong row_base = ulong(row) * p.top_k;
  uint popped = 0u;

  for (uint step = 0u; step < top_k; ++step) {
    const uint buf = step & 1u;
    float rv = v0;
    uint ri = i0;
#pragma clang loop unroll(full)
    for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
      const float ov = simd_shuffle_down(rv, offset);
      const uint oi = simd_shuffle_down(ri, offset);
      if (selector_better(ov, oi, rv, ri)) {
        rv = ov;
        ri = oi;
      }
    }
    if (lane == 0u) {
      sg_v[buf][sg] = rv;
      sg_i[buf][sg] = ri;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float red_v = (lane < 8u) ? sg_v[buf][lane] : -INFINITY;
    uint red_i = (lane < 8u) ? sg_i[buf][lane] : 0xffffffffu;
#pragma clang loop unroll(full)
    for (ushort offset = 4u; offset > 0u; offset >>= 1u) {
      const float ov = simd_shuffle_down(red_v, offset);
      const uint oi = simd_shuffle_down(red_i, offset);
      if (selector_better(ov, oi, red_v, red_i)) {
        red_v = ov;
        red_i = oi;
      }
    }
    const float win_v = simd_broadcast(red_v, 0u);
    const uint win_i = simd_broadcast(red_i, 0u);

    if (tid == 0u) {
      const ulong out_idx = (row_base + step) * 64ul + chunk;
      partial_ids[out_idx] = win_i;
      partial_scores[out_idx] = win_v;
    }
    if (win_i == 0xffffffffu) {
      if (tid == 0u) {
        for (uint s = step + 1u; s < top_k; ++s) {
          const ulong out_idx = (row_base + s) * 64ul + chunk;
          partial_ids[out_idx] = 0xffffffffu;
          partial_scores[out_idx] = -INFINITY;
        }
      }
      break;
    }
    if (((win_i >> 2u) & 255u) == tid) {
      ++popped;
      if (popped < 4u) {
        v0 = v1;
        i0 = i1;
        v1 = v2;
        i1 = i2;
        v2 = v3;
        i2 = i3;
        v3 = -INFINITY;
        i3 = 0xffffffffu;
      } else if (step + 1u < top_k) {
        selector_stage1_scan_thread(row_logits, p.vocab, chunk, tid, true,
                                    win_v, win_i, v0, i0, v1, i1, v2, i2, v3,
                                    i3);
        popped = 0u;
      }
    }
  }
}

// Coalesced Zero-Spill Stage 2 Top-K Merge:
// Grid: {.width = 64, .height = 7}, Threads: {.width = 64}.
// 64 threads (2 warps) merge 64 pre-sorted chunk streams in 16 register/SRAM
// steps with 0 bytes stack spill and exact 0-ULP selector_better tie-breaking.
[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_selector_topk16_stage2(
    device const uint *partial_ids [[buffer(0)]],
    device const float *partial_scores [[buffer(1)]],
    device uint *ids_out [[buffer(2)]],
    device float *scores_out [[buffer(3)]],
    constant SelectorParams &p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y + 1u;
  if (row >= p.width || p.top_k == 0u)
    return;
  const uint top_k = min(p.top_k, 32u);
  threadgroup float sg_v[2][2];
  threadgroup uint sg_i[2][2];

  uint cursor = 0u;
  const ulong row_base = ulong(row) * p.top_k;
  uint cur_i = partial_ids[row_base * 64ul + tid];
  float cur_v = partial_scores[row_base * 64ul + tid];

  for (uint step = 0u; step < top_k; ++step) {
    const uint buf = step & 1u;
    float rv = cur_v;
    uint ri = cur_i;
#pragma clang loop unroll(full)
    for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
      const float ov = simd_shuffle_down(rv, offset);
      const uint oi = simd_shuffle_down(ri, offset);
      if (selector_better(ov, oi, rv, ri)) {
        rv = ov;
        ri = oi;
      }
    }
    if (lane == 0u) {
      sg_v[buf][sg] = rv;
      sg_i[buf][sg] = ri;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float win_v = sg_v[buf][0];
    uint win_i = sg_i[buf][0];
    if (selector_better(sg_v[buf][1], sg_i[buf][1], win_v, win_i)) {
      win_v = sg_v[buf][1];
      win_i = sg_i[buf][1];
    }

    if (tid == 0u) {
      ids_out[row_base + step] = win_i;
      scores_out[row_base + step] = win_v;
    }
    if (win_i == 0xffffffffu) {
      if (tid == 0u) {
        for (uint s = step + 1u; s < top_k; ++s) {
          ids_out[row_base + s] = 0xffffffffu;
          scores_out[row_base + s] = -INFINITY;
        }
      }
      break;
    }
    if (cur_i == win_i) {
      ++cursor;
      if (cursor < top_k) {
        const ulong idx = (row_base + cursor) * 64ul + tid;
        cur_i = partial_ids[idx];
        cur_v = partial_scores[idx];
      } else {
        cur_i = 0xffffffffu;
        cur_v = -INFINITY;
      }
    }
  }
}

__attribute__((always_inline)) inline void selector_topk16_stage1_twospan_impl(
    device const bfloat *row_logits, uint active_vocab, uint top_k_cfg,
    ulong row_base, device uint *partial_ids, device float *partial_scores,
    uint chunk, uint tid, uint lane, uint sg,
    threadgroup float (&sg_v)[2][8], threadgroup uint (&sg_i)[2][8]) {
  const uint top_k = min(top_k_cfg, 32u);
  float v0, v1, v2, v3;
  uint i0, i1, i2, i3;
  selector_stage1_scan_thread(row_logits, active_vocab, chunk, tid, false, 0.0f,
                              0u, v0, i0, v1, i1, v2, i2, v3, i3);
  uint popped = 0u;
  for (uint step = 0u; step < top_k; ++step) {
    const uint buf = step & 1u;
    float rv = v0;
    uint ri = i0;
#pragma clang loop unroll(full)
    for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
      const float ov = simd_shuffle_down(rv, offset);
      const uint oi = simd_shuffle_down(ri, offset);
      if (selector_better(ov, oi, rv, ri)) {
        rv = ov;
        ri = oi;
      }
    }
    if (lane == 0u) {
      sg_v[buf][sg] = rv;
      sg_i[buf][sg] = ri;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float red_v = (lane < 8u) ? sg_v[buf][lane] : -INFINITY;
    uint red_i = (lane < 8u) ? sg_i[buf][lane] : 0xffffffffu;
#pragma clang loop unroll(full)
    for (ushort offset = 4u; offset > 0u; offset >>= 1u) {
      const float ov = simd_shuffle_down(red_v, offset);
      const uint oi = simd_shuffle_down(red_i, offset);
      if (selector_better(ov, oi, red_v, red_i)) {
        red_v = ov;
        red_i = oi;
      }
    }
    const float win_v = simd_broadcast(red_v, 0u);
    const uint win_i = simd_broadcast(red_i, 0u);

    if (tid == 0u) {
      const ulong out_idx = (row_base + step) * 64ul + chunk;
      partial_ids[out_idx] = win_i;
      partial_scores[out_idx] = win_v;
    }
    if (win_i == 0xffffffffu) {
      if (tid == 0u) {
        for (uint s = step + 1u; s < top_k; ++s) {
          const ulong out_idx = (row_base + s) * 64ul + chunk;
          partial_ids[out_idx] = 0xffffffffu;
          partial_scores[out_idx] = -INFINITY;
        }
      }
      break;
    }
    if (((win_i >> 2u) & 255u) == tid) {
      ++popped;
      if (popped < 4u) {
        v0 = v1;
        i0 = i1;
        v1 = v2;
        i1 = i2;
        v2 = v3;
        i2 = i3;
        v3 = -INFINITY;
        i3 = 0xffffffffu;
      } else if (step + 1u < top_k) {
        selector_stage1_scan_thread(row_logits, active_vocab, chunk, tid, true,
                                    win_v, win_i, v0, i0, v1, i1, v2, i2, v3,
                                    i3);
        popped = 0u;
      }
    }
  }
}

__attribute__((always_inline)) inline void selector_topk16_stage2_twospan_impl(
    device const uint *partial_ids, device const float *partial_scores,
    device uint *ids_out, device float *scores_out,
    constant SelectorTwoSpanParams &sp, uint top_k_cfg, ulong row_base, uint tid,
    uint lane, uint sg, threadgroup float (&sg_v)[2][2],
    threadgroup uint (&sg_i)[2][2]) {
  const uint top_k = min(top_k_cfg, 32u);
  uint cursor = 0u;
  uint cur_i = partial_ids[row_base * 64ul + tid];
  float cur_v = partial_scores[row_base * 64ul + tid];

  for (uint step = 0u; step < top_k; ++step) {
    const uint buf = step & 1u;
    float rv = cur_v;
    uint ri = cur_i;
#pragma clang loop unroll(full)
    for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
      const float ov = simd_shuffle_down(rv, offset);
      const uint oi = simd_shuffle_down(ri, offset);
      if (selector_better(ov, oi, rv, ri)) {
        rv = ov;
        ri = oi;
      }
    }
    if (lane == 0u) {
      sg_v[buf][sg] = rv;
      sg_i[buf][sg] = ri;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float win_v = sg_v[buf][0];
    uint win_i = sg_i[buf][0];
    if (selector_better(sg_v[buf][1], sg_i[buf][1], win_v, win_i)) {
      win_v = sg_v[buf][1];
      win_i = sg_i[buf][1];
    }

    if (tid == 0u) {
      const uint real_i =
          (win_i != 0xffffffffu && win_i >= sp.prefix_n)
              ? (sp.tail_start + (win_i - sp.prefix_n))
              : win_i;
      ids_out[row_base + step] = real_i;
      scores_out[row_base + step] = win_v;
    }
    if (win_i == 0xffffffffu) {
      if (tid == 0u) {
        for (uint s = step + 1u; s < top_k; ++s) {
          ids_out[row_base + s] = 0xffffffffu;
          scores_out[row_base + s] = -INFINITY;
        }
      }
      break;
    }
    if (cur_i == win_i) {
      ++cursor;
      if (cursor < top_k) {
        const ulong idx = (row_base + cursor) * 64ul + tid;
        cur_i = partial_ids[idx];
        cur_v = partial_scores[idx];
      } else {
        cur_i = 0xffffffffu;
        cur_v = -INFINITY;
      }
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_selector_topk16_stage1_twospan(
    device const bfloat *logits [[buffer(0)]],
    device uint *partial_ids [[buffer(1)]],
    device float *partial_scores [[buffer(2)]],
    constant SelectorParams &p [[buffer(3)]],
    constant SelectorTwoSpanParams &sp [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint chunk = tg.x;
  const uint row = tg.y + 1u;
  if (chunk >= 64u || row >= p.width || p.top_k == 0u)
    return;
  threadgroup float sg_v[2][8];
  threadgroup uint sg_i[2][8];
  selector_topk16_stage1_twospan_impl(
      logits + ulong(row) * sp.active_vocab, sp.active_vocab, p.top_k,
      ulong(row) * p.top_k, partial_ids, partial_scores, chunk, tid, lane, sg,
      sg_v, sg_i);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_selector_topk16_stage2_twospan(
    device const uint *partial_ids [[buffer(0)]],
    device const float *partial_scores [[buffer(1)]],
    device uint *ids_out [[buffer(2)]],
    device float *scores_out [[buffer(3)]],
    constant SelectorParams &p [[buffer(4)]],
    constant SelectorTwoSpanParams &sp [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y + 1u;
  if (row >= p.width || p.top_k == 0u)
    return;
  threadgroup float sg_v[2][2];
  threadgroup uint sg_i[2][2];
  selector_topk16_stage2_twospan_impl(
      partial_ids, partial_scores, ids_out, scores_out, sp, p.top_k,
      ulong(row) * p.top_k, tid, lane, sg, sg_v, sg_i);
}

kernel void
omlx_m5_selector_topk_chunks(device const bfloat *logits [[buffer(0)]],
                             device uint *partial_ids [[buffer(1)]],
                             device float *partial_scores [[buffer(2)]],
                             constant SelectorParams &p [[buffer(3)]],
                             uint2 index [[thread_position_in_grid]]) {
  uint block = index.x, row = index.y;
  if (block >= p.blocks || row == 0 || row >= p.width || p.top_k == 0u)
    return;
  ulong base = (ulong(row) * p.blocks + block) * p.top_k;
  device uint *out_ids = partial_ids + base;
  device float *out_scores = partial_scores + base;
  for (uint i = 0; i < p.top_k; ++i) {
    out_scores[i] = -INFINITY;
    out_ids[i] = 0xffffffffu;
  }
  float worst_s = -INFINITY;
  uint worst_id = 0xffffffffu;
  for (uint token = block * 256; token < min((block + 1) * 256, p.vocab);
       ++token) {
    float value = float(logits[ulong(row) * p.vocab + token]);
    if (!selector_better(value, token, worst_s, worst_id))
      continue;
    uint position = p.top_k - 1;
    while (position && selector_better(value, token, out_scores[position - 1],
                                       out_ids[position - 1])) {
      out_scores[position] = out_scores[position - 1];
      out_ids[position] = out_ids[position - 1];
      --position;
    }
    out_scores[position] = value;
    out_ids[position] = token;
    worst_s = out_scores[p.top_k - 1];
    worst_id = out_ids[p.top_k - 1];
  }
}
kernel void
omlx_m5_selector_topk_reduce32(device const uint *partial_ids [[buffer(0)]],
                               device const float *partial_scores [[buffer(1)]],
                               device uint *group_ids [[buffer(2)]],
                               device float *group_scores [[buffer(3)]],
                               constant SelectorParams &p [[buffer(4)]],
                               uint2 index [[thread_position_in_grid]]) {
  uint group = index.x, row = index.y;
  if (group >= p.groups || row == 0 || row >= p.width || p.top_k == 0u)
    return;
  ulong out_base = (ulong(row) * p.groups + group) * p.top_k;
  device uint *out_ids = group_ids + out_base;
  device float *out_scores = group_scores + out_base;
  for (uint i = 0; i < p.top_k; ++i) {
    out_scores[i] = -INFINITY;
    out_ids[i] = 0xffffffffu;
  }
  float worst_s = -INFINITY;
  uint worst_id = 0xffffffffu;
  for (uint block = group * 32; block < min((group + 1) * 32, p.blocks);
       ++block) {
    ulong base = (ulong(row) * p.blocks + block) * p.top_k;
    for (uint candidate = 0; candidate < p.top_k; ++candidate) {
      uint token = partial_ids[base + candidate];
      float value = partial_scores[base + candidate];
      if (token == 0xffffffffu ||
          !selector_better(value, token, worst_s, worst_id))
        continue;
      uint position = p.top_k - 1;
      while (position && selector_better(value, token, out_scores[position - 1],
                                         out_ids[position - 1])) {
        out_scores[position] = out_scores[position - 1];
        out_ids[position] = out_ids[position - 1];
        --position;
      }
      out_scores[position] = value;
      out_ids[position] = token;
      worst_s = out_scores[p.top_k - 1];
      worst_id = out_ids[p.top_k - 1];
    }
  }
}
kernel void
omlx_m5_selector_topk_merge(device const uint *partial_ids [[buffer(0)]],
                            device const float *partial_scores [[buffer(1)]],
                            device uint *ids_out [[buffer(2)]],
                            device float *scores_out [[buffer(3)]],
                            constant SelectorParams &p [[buffer(4)]],
                            uint row [[thread_position_in_grid]]) {
  if (row == 0 || row >= p.width || p.top_k == 0u)
    return;
  ulong out_base = ulong(row) * p.top_k;
  device uint *out_ids = ids_out + out_base;
  device float *out_scores = scores_out + out_base;
  for (uint i = 0; i < p.top_k; ++i) {
    out_scores[i] = -INFINITY;
    out_ids[i] = 0xffffffffu;
  }
  float worst_s = -INFINITY;
  uint worst_id = 0xffffffffu;
  for (uint block = 0; block < p.groups; ++block) {
    ulong base = (ulong(row) * p.groups + block) * p.top_k;
    for (uint candidate = 0; candidate < p.top_k; ++candidate) {
      uint token = partial_ids[base + candidate];
      float value = partial_scores[base + candidate];
      if (token == 0xffffffffu ||
          !selector_better(value, token, worst_s, worst_id))
        continue;
      uint position = p.top_k - 1;
      while (position && selector_better(value, token, out_scores[position - 1],
                                         out_ids[position - 1])) {
        out_scores[position] = out_scores[position - 1];
        out_ids[position] = out_ids[position - 1];
        --position;
      }
      out_scores[position] = value;
      out_ids[position] = token;
      worst_s = out_scores[p.top_k - 1];
      worst_id = out_ids[p.top_k - 1];
    }
  }
}

// Supports both legacy 1D scalar launch ({.width = 8 * rank}, height == 1) and
// 2D SIMDgroup-coalesced launch ({.width = 32, .height = rank}, tptg = {32, 1}).
kernel void
omlx_m5_selector_project_hidden(device const bfloat *hidden [[buffer(0)]],
                                device const bfloat *weights [[buffer(1)]],
                                device float *projected [[buffer(2)]],
                                constant SelectorParams &p [[buffer(3)]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint3 gid [[thread_position_in_grid]],
                                uint3 grid_size [[threads_per_grid]]) {
  if (grid_size.y > 1u) {
    const uint rank = gid.y;
    if (rank >= p.rank || p.width <= 1u)
      return;
    device const bfloat *w_row = weights + ulong(rank) * p.hidden;
    if (p.hidden >= 256u && (p.hidden & 3u) == 0u) {
      const uint vecs = p.hidden >> 2u;
      device const bfloat4 *w4 = reinterpret_cast<device const bfloat4 *>(w_row);
      const uint active_rows = min(p.width - 1u, 7u);
      float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f, p4 = 0.0f, p5 = 0.0f,
            p6 = 0.0f;
      const auto dot_row = [&](uint r, float4 wv, uint v, float acc) -> float {
        if (r >= active_rows)
          return acc;
        device const bfloat4 *h4 = reinterpret_cast<device const bfloat4 *>(
            hidden + ulong(r + 1u) * p.hidden);
        const float4 hv = float4(h4[v]);
        float dot = fma(wv.x, hv.x, acc);
        dot = fma(wv.y, hv.y, dot);
        dot = fma(wv.z, hv.z, dot);
        return fma(wv.w, hv.w, dot);
      };
      for (uint v = lane; v < vecs; v += 32u) {
        const float4 wv = float4(w4[v]);
        p0 = dot_row(0u, wv, v, p0);
        p1 = dot_row(1u, wv, v, p1);
        p2 = dot_row(2u, wv, v, p2);
        p3 = dot_row(3u, wv, v, p3);
        p4 = dot_row(4u, wv, v, p4);
        p5 = dot_row(5u, wv, v, p5);
        p6 = dot_row(6u, wv, v, p6);
      }
      const auto write_row = [&](uint r, float part) {
        if (r < active_rows) {
          const float total = simd_sum(part);
          if (lane == 0u)
            projected[ulong(r + 1u) * p.rank + rank] = total;
        }
      };
      write_row(0u, p0);
      write_row(1u, p1);
      write_row(2u, p2);
      write_row(3u, p3);
      write_row(4u, p4);
      write_row(5u, p5);
      write_row(6u, p6);
      return;
    }
    // Exact sequential accumulation with coalesced 32-lane loads for small fixtures.
    const uint active_rows = min(p.width - 1u, 7u);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f,
          a6 = 0.0f;
    const auto seq_row = [&](uint r, float wv, uint f, uint valid_lanes,
                             float acc) -> float {
      if (r >= active_rows)
        return acc;
      const float hv =
          f < p.hidden ? float(hidden[ulong(r + 1u) * p.hidden + f]) : 0.0f;
      for (uint k = 0; k < valid_lanes; ++k) {
        acc = fma(simd_broadcast(wv, ushort(k)),
                  simd_broadcast(hv, ushort(k)), acc);
      }
      return acc;
    };
    for (uint base_f = 0; base_f < p.hidden; base_f += 32u) {
      const uint f = base_f + lane;
      const float wv = f < p.hidden ? float(w_row[f]) : 0.0f;
      const uint valid_lanes = min(32u, p.hidden - base_f);
      a0 = seq_row(0u, wv, f, valid_lanes, a0);
      a1 = seq_row(1u, wv, f, valid_lanes, a1);
      a2 = seq_row(2u, wv, f, valid_lanes, a2);
      a3 = seq_row(3u, wv, f, valid_lanes, a3);
      a4 = seq_row(4u, wv, f, valid_lanes, a4);
      a5 = seq_row(5u, wv, f, valid_lanes, a5);
      a6 = seq_row(6u, wv, f, valid_lanes, a6);
    }
    if (lane == 0u) {
      if (0u < active_rows) projected[1ul * p.rank + rank] = a0;
      if (1u < active_rows) projected[2ul * p.rank + rank] = a1;
      if (2u < active_rows) projected[3ul * p.rank + rank] = a2;
      if (3u < active_rows) projected[4ul * p.rank + rank] = a3;
      if (4u < active_rows) projected[5ul * p.rank + rank] = a4;
      if (5u < active_rows) projected[6ul * p.rank + rank] = a5;
      if (6u < active_rows) projected[7ul * p.rank + rank] = a6;
    }
    return;
  }

  uint row = gid.x / p.rank, rank = gid.x % p.rank;
  if (row == 0 || row >= p.width)
    return;
  float sum = 0.0f;
  for (uint f = 0; f < p.hidden; ++f)
    sum = fma(float(weights[ulong(rank) * p.hidden + f]),
              float(hidden[ulong(row) * p.hidden + f]), sum);
  projected[gid.x] = sum;
}

__attribute__((always_inline)) inline void selector_compute_candidate_energies(
    device const uint *ids, device const float *unary,
    device const float *projected, device const bfloat *predecessor,
    device const bfloat *successor, constant SelectorParams &p, uint row,
    uint previous, bool cache_pp, threadgroup float *tg_pred_proj,
    threadgroup float *tg_energies, uint lane, uint sg, uint tid,
    uint threads_in_tg) {
  const bool valid_prev = (previous < p.vocab);
  if (cache_pp) {
    for (uint r = tid; r < p.rank; r += threads_in_tg) {
      tg_pred_proj[r] = valid_prev
                            ? (float(predecessor[ulong(previous) * p.rank + r]) *
                               projected[ulong(row) * p.rank + r])
                            : 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (threads_in_tg >= p.top_k * 32u) {
    // 1 SIMDgroup per candidate: SIMDgroup `sg` owns candidate `sg` with coalesced loads.
    if (sg < p.top_k) {
      const uint token = ids[ulong(row) * p.top_k + sg];
      if (!valid_prev || token >= p.vocab) {
        if (lane == 0u) {
          tg_energies[sg] = -INFINITY;
        }
      } else {
        device const bfloat *succ = successor + ulong(token) * p.rank;
        if (p.rank >= 128u && (p.rank & 3u) == 0u) {
          float part = 0.0f;
          const uint vecs = p.rank >> 2u;
          device const bfloat4 *succ4 =
              reinterpret_cast<device const bfloat4 *>(succ);
          if (cache_pp) {
            for (uint v = lane; v < vecs; v += 32u) {
              const bfloat4 sv = succ4[v];
              const uint b = v << 2u;
              part = fma(tg_pred_proj[b + 0u], float(sv.x), part);
              part = fma(tg_pred_proj[b + 1u], float(sv.y), part);
              part = fma(tg_pred_proj[b + 2u], float(sv.z), part);
              part = fma(tg_pred_proj[b + 3u], float(sv.w), part);
            }
          } else {
            const ulong pred_base = ulong(previous) * p.rank;
            const ulong proj_base = ulong(row) * p.rank;
            for (uint v = lane; v < vecs; v += 32u) {
              const bfloat4 sv = succ4[v];
              const uint b = v << 2u;
              part = fma(float(predecessor[pred_base + b + 0u]) *
                             projected[proj_base + b + 0u],
                         float(sv.x), part);
              part = fma(float(predecessor[pred_base + b + 1u]) *
                             projected[proj_base + b + 1u],
                         float(sv.y), part);
              part = fma(float(predecessor[pred_base + b + 2u]) *
                             projected[proj_base + b + 2u],
                         float(sv.z), part);
              part = fma(float(predecessor[pred_base + b + 3u]) *
                             projected[proj_base + b + 3u],
                         float(sv.w), part);
            }
          }
          const float interaction = simd_sum(part);
          if (lane == 0u) {
            tg_energies[sg] = unary[ulong(row) * p.top_k + sg] + interaction;
          }
        } else {
          float interaction = 0.0f;
          for (uint base_r = 0; base_r < p.rank; base_r += 32u) {
            const uint r = base_r + lane;
            const float sv = r < p.rank ? float(succ[r]) : 0.0f;
            const float pp =
                r < p.rank
                    ? (cache_pp
                           ? tg_pred_proj[r]
                           : float(predecessor[ulong(previous) * p.rank + r]) *
                                 projected[ulong(row) * p.rank + r])
                    : 0.0f;
            const uint valid_lanes = min(32u, p.rank - base_r);
            for (uint k = 0; k < valid_lanes; ++k) {
              interaction = fma(simd_broadcast(pp, ushort(k)),
                                simd_broadcast(sv, ushort(k)), interaction);
            }
          }
          if (lane == 0u) {
            tg_energies[sg] = unary[ulong(row) * p.top_k + sg] + interaction;
          }
        }
      }
    }
  } else {
    if (tid < p.top_k) {
      const uint token = ids[ulong(row) * p.top_k + tid];
      if (!valid_prev || token >= p.vocab) {
        tg_energies[tid] = -INFINITY;
      } else {
        float interaction = 0.0f;
        device const bfloat *succ = successor + ulong(token) * p.rank;
        if (cache_pp) {
          for (uint r = 0; r < p.rank; ++r) {
            interaction = fma(tg_pred_proj[r], float(succ[r]), interaction);
          }
        } else {
          for (uint r = 0; r < p.rank; ++r) {
            interaction = fma(float(predecessor[ulong(previous) * p.rank + r]) *
                                  projected[ulong(row) * p.rank + r],
                              float(succ[r]), interaction);
          }
        }
        tg_energies[tid] = unary[ulong(row) * p.top_k + tid] + interaction;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void omlx_m5_selector_finish(device const uint *ids [[buffer(0)]],
                                    device const float *unary [[buffer(1)]],
                                    device const float *projected [[buffer(2)]],
                                    device const bfloat *predecessor
                                    [[buffer(3)]],
                                    device const bfloat *successor
                                    [[buffer(4)]],
                                    device uint *selected [[buffer(5)]],
                                    device float *probabilities [[buffer(6)]],
                                    device uint *fallback [[buffer(7)]],
                                    constant SelectorParams &p [[buffer(8)]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint3 tptg [[threads_per_threadgroup]]) {
  if (p.vocab == 0u || p.top_k == 0u) {
    if (tid == 0u) {
      fallback[0] = 1u;
    }
    return;
  }
  threadgroup float tg_energies[32];
  threadgroup float tg_values[32];
  threadgroup float tg_pred_proj[512];
  threadgroup uint tg_previous;
  if (tid == 0u) {
    fallback[0] = (p.anchor >= p.vocab) ? 1u : 0u;
    tg_previous = p.anchor;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint threads_in_tg = tptg.x * tptg.y * tptg.z;
  const bool cache_pp = (p.rank <= 512u);
  for (uint row = 1; row < p.width; ++row) {
    const uint previous = tg_previous;
    selector_compute_candidate_energies(
        ids, unary, projected, predecessor, successor, p, row, previous,
        cache_pp, tg_pred_proj, tg_energies, lane, sg, tid, threads_in_tg);
    if (tid == 0u) {
      const ulong row_off = ulong(row) * p.top_k;
      if (previous >= p.vocab) {
        fallback[0] = 1u;
      }
      float maximum = -INFINITY;
      for (uint candidate = 0; candidate < p.top_k; ++candidate) {
        if (ids[row_off + candidate] < p.vocab) {
          maximum = max(maximum, tg_energies[candidate]);
        }
      }
      uint chosen = 0;
      if (p.temperature <= 0.0f) {
        for (uint candidate = 1; candidate < p.top_k; ++candidate) {
          const uint id_c = ids[row_off + candidate];
          const uint id_b = ids[row_off + chosen];
          if (id_c < p.vocab &&
              (id_b >= p.vocab || tg_energies[candidate] > tg_energies[chosen]))
            chosen = candidate;
        }
        for (uint candidate = 0; candidate < p.top_k; ++candidate)
          probabilities[row_off + candidate] =
              candidate == chosen ? 1.0f : 0.0f;
      } else {
        float total = 0.0f;
        for (uint candidate = 0; candidate < p.top_k; ++candidate) {
          const bool valid_c =
              ids[row_off + candidate] < p.vocab && isfinite(maximum);
          tg_values[candidate] =
              valid_c ? exp((tg_energies[candidate] - maximum) / p.temperature)
                      : 0.0f;
          total += tg_values[candidate];
        }
        float cumulative = 0.0f, draw = p.uniforms[row - 1];
        uint picked = p.top_k;
        uint last_valid = 0;
        bool has_valid = false;
        for (uint candidate = 0; candidate < p.top_k; ++candidate) {
          const bool valid_c = ids[row_off + candidate] < p.vocab;
          float probability = (valid_c && total > 0.0f && isfinite(total))
                                  ? (tg_values[candidate] / total)
                                  : 0.0f;
          probabilities[row_off + candidate] = probability;
          cumulative += probability;
          if (valid_c &&
              (fabs(draw - cumulative) < 1e-4f || !isfinite(probability)))
            fallback[0] = 1;
          if (valid_c) {
            last_valid = candidate;
            has_valid = true;
            if (picked == p.top_k && draw < cumulative)
              picked = candidate;
          }
        }
        if (!has_valid || !(total > 0.0f) || !isfinite(total))
          fallback[0] = 1;
        chosen = (picked < p.top_k) ? picked : last_valid;
      }
      uint next_token = ids[row_off + chosen];
      if (next_token >= p.vocab || !isfinite(tg_energies[chosen])) {
        fallback[0] = 1u;
        if (next_token >= p.vocab) {
          next_token = 0u;
        }
      }
      tg_previous = next_token;
      selected[row] = next_token;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

inline uint selector_choose_position_coupled(
    device const uint *row_ids, device const float *row_unary,
    threadgroup const float *tg_energies, threadgroup float *tg_values,
    threadgroup uint *order, device float *row_probs,
    constant SelectorParams &p, constant SelectorPositionKey &key, uint row,
    float maximum, thread uint &out_fallback) {
  (void)row_unary;
  const bool rejection_draft_mode = (key.sample_top_k & 0x80000000u) != 0u;
  const uint sample_top_k = key.sample_top_k & 0x7fffffffu;
  const bool tokens_only_mode = (key.pad != 0u) && !rejection_draft_mode;
  uint chosen = 0u;
  if (p.temperature <= 0.0f || sample_top_k == 1u || p.top_k <= 1u) {
    for (uint i = 1u; i < p.top_k; ++i) {
      const uint id_i = row_ids[i];
      const uint id_b = row_ids[chosen];
      if (id_i < p.vocab &&
          (id_b >= p.vocab || tg_energies[i] > tg_energies[chosen] ||
           (tg_energies[i] == tg_energies[chosen] && id_i < id_b)))
        chosen = i;
    }
    if (!tokens_only_mode) {
      for (uint i = 0u; i < p.top_k; ++i)
        row_probs[i] = i == chosen ? 1.0f : 0.0f;
    }
    return chosen;
  }

  const bool has_filter =
      (sample_top_k > 0u && sample_top_k < p.top_k) ||
      (key.top_p < 1.0f) || (key.min_p > 0.0f);

  if (tokens_only_mode || rejection_draft_mode) {
    if (!isfinite(maximum)) {
      if (!tokens_only_mode) {
        for (uint i = 0u; i < p.top_k; ++i)
          row_probs[i] = 0.0f;
      }
      out_fallback = 1u;
      return 0u;
    }
    // Compensate MASK-marginalization logit shrinkage on rows >= 2 while
    // keeping concrete-anchor row 1 at exact Target temperature scale.
    const float temp_scale =
        (row <= 1u) ? 1.0f : ((row <= 3u) ? 0.90f : 0.94f);
    const float inv_eff_temp = 1.0f / (p.temperature * temp_scale);
    if (tokens_only_mode && !has_filter) {
      float best = -INFINITY;
      bool has_valid = false;
      for (uint i = 0u; i < p.top_k; ++i) {
        const uint id_i = row_ids[i];
        const float e_i = tg_energies[i];
        if (id_i >= p.vocab || !isfinite(e_i))
          continue;
        const float score =
            (e_i - maximum) * inv_eff_temp +
            position_gumbel(key.seed, key.position + row - 1u, id_i,
                            key.purpose);
        if (!has_valid || score > best ||
            (score == best && id_i < row_ids[chosen])) {
          best = score;
          chosen = i;
          has_valid = true;
        }
      }
      if (!has_valid)
        out_fallback = 1u;
      return chosen;
    }

    // Rank candidates directly by conditional energy (unary + predecessor
    // interaction) so top_k / top_p / min_p truncation aligns with the Target
    // conditional distribution along the drafted prefix.
    uint valid_n = 0u;
    const uint cap = min(p.top_k, 32u);
    for (uint i = 0u; i < cap; ++i) {
      const uint id_i = row_ids[i];
      const float e_i = tg_energies[i];
      if (id_i >= p.vocab || !isfinite(e_i))
        continue;
      uint pos = valid_n++;
      while (pos > 0u) {
        const uint prev = order[pos - 1u];
        const float e_prev = tg_energies[prev];
        if (e_i > e_prev || (e_i == e_prev && id_i < row_ids[prev])) {
          order[pos] = prev;
          --pos;
        } else {
          break;
        }
      }
      order[pos] = i;
    }
    if (valid_n == 0u) {
      if (!tokens_only_mode) {
        for (uint i = 0u; i < p.top_k; ++i)
          row_probs[i] = 0.0f;
      }
      out_fallback = 1u;
      return 0u;
    }
    const uint top_cond_idx = order[0];
    const float max_e = tg_energies[top_cond_idx];
    const uint eff_k =
        (sample_top_k == 0u) ? valid_n : min(sample_top_k, valid_n);
    if (eff_k <= 1u) {
      if (!tokens_only_mode) {
        for (uint i = 0u; i < p.top_k; ++i)
          row_probs[i] = (i == top_cond_idx) ? 1.0f : 0.0f;
      }
      return top_cond_idx;
    }

    threadgroup float *sub_prob = tg_values;
    float sub_total = 0.0f;
    for (uint j = 0u; j < eff_k; ++j) {
      sub_prob[j] = exp((tg_energies[order[j]] - max_e) * inv_eff_temp);
      sub_total += sub_prob[j];
    }
    if (!(sub_total > 0.0f) || !isfinite(sub_total)) {
      if (!tokens_only_mode) {
        for (uint i = 0u; i < p.top_k; ++i)
          row_probs[i] = (i == top_cond_idx) ? 1.0f : 0.0f;
      }
      out_fallback = 1u;
      return top_cond_idx;
    }
    uint retained = eff_k;
    if (key.top_p < 1.0f) {
      const uint target_k =
          (sample_top_k == 0u) ? min(p.vocab, valid_n + 16u)
                               : min(sample_top_k, p.vocab);
      float denom = sub_total;
      if (target_k > eff_k) {
        // Bounded Zipfian tail mass beyond selector_top_k (e.g. default
        // sample_top_k=64 or top_k=20 vs selector_top_k=16) so denom does not
        // over-inflate and force top_p=0.95 to retain noisy tail candidates.
        const float tail_slots = min(4.0f, float(target_k - eff_k) * 0.25f);
        denom += tail_slots * sub_prob[eff_k - 1u];
      }
      float cum = 0.0f;
      for (uint j = 0u; j < eff_k; ++j) {
        cum += sub_prob[j] / denom;
        if (cum >= key.top_p) {
          retained = j + 1u;
          break;
        }
      }
    }
    if (key.min_p > 0.0f) {
      uint min_p_keep = 1u;
      for (uint j = 1u; j < retained; ++j) {
        if (sub_prob[j] >= key.min_p)
          min_p_keep = j + 1u;
        else
          break;
      }
      retained = min(retained, min_p_keep);
    }

    if (rejection_draft_mode) {
      // Option A: export exact top_k/top_p/min_p-truncated and normalized
      // q_draft(x) in row_probs and draw x ~ q_draft via inverse-CDF using an
      // independent purpose key (zero CPU tie fallback).
      for (uint i = 0u; i < p.top_k; ++i)
        row_probs[i] = 0.0f;
      float kept_total = 0.0f;
      for (uint j = 0u; j < retained; ++j)
        kept_total += sub_prob[j];
      if (!(kept_total > 0.0f) || !isfinite(kept_total)) {
        row_probs[top_cond_idx] = 1.0f;
        out_fallback = 1u;
        return top_cond_idx;
      }
      const float inv_kept = 1.0f / kept_total;
      for (uint j = 0u; j < retained; ++j)
        row_probs[order[j]] = sub_prob[j] * inv_kept;
      if (retained <= 1u)
        return top_cond_idx;
      const float u_draft = position_uniform(
          key.seed, key.position + row - 1u, row, 0x4446325f44524654ul);
      float cdf = 0.0f;
      chosen = order[retained - 1u];
      for (uint j = 0u; j < retained; ++j) {
        const uint idx = order[j];
        cdf += row_probs[idx];
        if (u_draft < cdf) {
          chosen = idx;
          break;
        }
      }
      return chosen;
    }

    if (retained <= 1u)
      return top_cond_idx;

    chosen = top_cond_idx;
    float best = -INFINITY;
    for (uint j = 0u; j < retained; ++j) {
      const uint idx = order[j];
      const uint id_j = row_ids[idx];
      const float score =
          (tg_energies[idx] - max_e) * inv_eff_temp +
          position_gumbel(key.seed, key.position + row - 1u, id_j, key.purpose);
      if (j == 0u || score > best ||
          (score == best && id_j < row_ids[chosen])) {
        best = score;
        chosen = idx;
      }
    }
    return chosen;
  }

  float total = 0.0f;
  for (uint i = 0u; i < p.top_k; ++i) {
    const bool valid_i = row_ids[i] < p.vocab && isfinite(maximum);
    tg_values[i] =
        valid_i ? exp((tg_energies[i] - maximum) / p.temperature) : 0.0f;
    total += tg_values[i];
  }
  for (uint i = 0u; i < p.top_k; ++i) {
    const uint id_i = row_ids[i];
    row_probs[i] = (id_i < p.vocab && total > 0.0f && isfinite(total))
                       ? (tg_values[i] / total)
                       : 0.0f;
  }

  if (!has_filter) {
    float best = -INFINITY, runner = -INFINITY;
    bool has_valid = false;
    for (uint i = 0u; i < p.top_k; ++i) {
      const uint id_i = row_ids[i];
      if (id_i >= p.vocab || !isfinite(maximum))
        continue;
      const float score =
          (tg_energies[i] - maximum) / p.temperature +
          position_gumbel(key.seed, key.position + row - 1u, id_i, key.purpose);
      if (!has_valid || score > best ||
          (score == best && id_i < row_ids[chosen])) {
        runner = best;
        best = score;
        chosen = i;
        has_valid = true;
      } else {
        runner = max(runner, score);
      }
    }
    if (!has_valid || !(total > 0.0f) || !isfinite(total) ||
        best - runner < 2e-4f)
      out_fallback = 1u;
    return chosen;
  }

  uint valid_n = 0u;
  const uint cap = min(p.top_k, 32u);
  for (uint i = 0u; i < cap; ++i) {
    const uint id_i = row_ids[i];
    const float e_i = tg_energies[i];
    if (id_i >= p.vocab || !isfinite(e_i))
      continue;
    uint pos = valid_n++;
    while (pos > 0u) {
      const uint prev = order[pos - 1u];
      const float e_prev = tg_energies[prev];
      if (e_i > e_prev || (e_i == e_prev && id_i < row_ids[prev])) {
        order[pos] = prev;
        --pos;
      } else {
        break;
      }
    }
    order[pos] = i;
  }
  if (valid_n == 0u || !(total > 0.0f) || !isfinite(total)) {
    for (uint i = 0u; i < p.top_k; ++i)
      row_probs[i] = 0.0f;
    out_fallback = 1u;
    return 0u;
  }
  const uint eff_k =
      (sample_top_k == 0u) ? valid_n : min(sample_top_k, valid_n);
  const float max_e = tg_energies[order[0]];
  threadgroup float *sub_prob = tg_values;
  float sub_total = 0.0f;
  for (uint j = 0u; j < eff_k; ++j) {
    sub_prob[j] = exp((tg_energies[order[j]] - max_e) / p.temperature);
    sub_total += sub_prob[j];
  }
  if (!(sub_total > 0.0f) || !isfinite(sub_total)) {
    for (uint i = 0u; i < p.top_k; ++i)
      row_probs[i] = (i == order[0]) ? 1.0f : 0.0f;
    out_fallback = 1u;
    return order[0];
  }
  uint retained = eff_k;
  if (key.top_p < 1.0f) {
    float cum = 0.0f;
    for (uint j = 0u; j < eff_k; ++j) {
      cum += sub_prob[j] / sub_total;
      if (fabs(cum - key.top_p) < 2e-4f)
        out_fallback = 1u;
      if (cum >= key.top_p) {
        retained = j + 1u;
        break;
      }
    }
  }
  if (key.min_p > 0.0f) {
    uint min_p_keep = 1u;
    for (uint j = 1u; j < retained; ++j) {
      if (fabs(sub_prob[j] - key.min_p) < 2e-4f)
        out_fallback = 1u;
      if (sub_prob[j] >= key.min_p)
        min_p_keep = j + 1u;
      else
        break;
    }
    retained = min(retained, min_p_keep);
  }
  float kept_total = 0.0f;
  for (uint j = 0u; j < retained; ++j)
    kept_total += sub_prob[j];
  for (uint i = 0u; i < p.top_k; ++i)
    row_probs[i] = 0.0f;
  if (!(kept_total > 0.0f) || !isfinite(kept_total)) {
    row_probs[order[0]] = 1.0f;
    out_fallback = 1u;
    return order[0];
  }
  for (uint j = 0u; j < retained; ++j)
    row_probs[order[j]] = sub_prob[j] / kept_total;
  if (retained <= 1u)
    return order[0];
  chosen = order[0];
  float best = -INFINITY, runner = -INFINITY;
  for (uint j = 0u; j < retained; ++j) {
    const uint idx = order[j];
    const uint id_j = row_ids[idx];
    const float score =
        (tg_energies[idx] - max_e) / p.temperature +
        position_gumbel(key.seed, key.position + row - 1u, id_j, key.purpose);
    if (j == 0u || score > best ||
        (score == best && id_j < row_ids[chosen])) {
      runner = best;
      best = score;
      chosen = idx;
    } else {
      runner = max(runner, score);
    }
  }
  if (retained > 1u && best - runner < 2e-4f)
    out_fallback = 1u;
  return chosen;
}

kernel void omlx_m5_selector_finish_position(
    device const uint *ids [[buffer(0)]],
    device const float *unary [[buffer(1)]],
    device const float *projected [[buffer(2)]],
    device const bfloat *predecessor [[buffer(3)]],
    device const bfloat *successor [[buffer(4)]],
    device uint *selected [[buffer(5)]],
    device float *probabilities [[buffer(6)]],
    device uint *fallback [[buffer(7)]],
    constant SelectorParams &p [[buffer(8)]],
    constant SelectorPositionKey &key [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tptg [[threads_per_threadgroup]]) {
  if (p.vocab == 0u || p.top_k == 0u) {
    if (tid == 0u) {
      fallback[0] = 1u;
    }
    return;
  }
  threadgroup float tg_energies[32];
  threadgroup float tg_values[32];
  threadgroup uint tg_order[32];
  threadgroup float tg_pred_proj[512];
  threadgroup uint tg_previous;
  if (tid == 0u) {
    fallback[0] = (p.anchor >= p.vocab) ? 1u : 0u;
    tg_previous = p.anchor;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint threads_in_tg = tptg.x * tptg.y * tptg.z;
  const bool cache_pp = (p.rank <= 512u);
  for (uint row = 1; row < p.width; ++row) {
    const uint previous = tg_previous;
    selector_compute_candidate_energies(
        ids, unary, projected, predecessor, successor, p, row, previous,
        cache_pp, tg_pred_proj, tg_energies, lane, sg, tid, threads_in_tg);
    if (tid == 0u) {
      const ulong row_off = ulong(row) * p.top_k;
      uint fb = 0u;
      if (previous >= p.vocab) {
        fb = 1u;
      }
      float maximum = -INFINITY;
      for (uint i = 0; i < p.top_k; ++i) {
        const uint id_i = ids[row_off + i];
        if (id_i >= p.vocab || !isfinite(tg_energies[i]))
          fb = 1u;
        if (id_i < p.vocab)
          maximum = max(maximum, tg_energies[i]);
      }
      const uint chosen = selector_choose_position_coupled(
          ids + row_off, unary + row_off, tg_energies, tg_values, tg_order,
          probabilities + row_off, p, key, row, maximum, fb);
      if (fb)
        fallback[0] = 1u;
      uint next_token = ids[row_off + chosen];
      if (next_token >= p.vocab || !isfinite(tg_energies[chosen])) {
        fallback[0] = 1u;
        if (next_token >= p.vocab) {
          next_token = 0u;
        }
      }
      tg_previous = next_token;
      selected[row] = next_token;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ============================================================================
// Batched multi-slot [8*B, H] DFlash2 packed drafter kernels (B = 2..8).
// Each slot b occupies fixed rows [8*b .. 8*b + 7] for backbone/head/selector
// while context rows are packed contiguously at [dst_row_offset .. +tokens].
// Zero cross-slot conv/RoPE/KV/selector leakage; 0-ULP identical to B=1.
// ============================================================================

struct ContextGatherOffset {
  uint tokens, width, position, ring_rows;
  uint dst_row_offset, pad0, pad1, pad2;
};

kernel void omlx_m5_draft_context_gather_offset(
    device const bfloat *source [[buffer(0)]],
    device bfloat *out [[buffer(1)]],
    constant ContextGatherOffset &p [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
  if (ulong(i) >= ulong(p.tokens) * p.width)
    return;
  const uint t = i / p.width;
  const uint col = i % p.width;
  const uint src_row =
      p.ring_rows ? ((p.position + t) % p.ring_rows) : (p.position + t);
  out[ulong(p.dst_row_offset + t) * p.width + col] =
      source[ulong(src_row) * p.width + col];
}

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_draft_context_gather_vec8_offset(
    device const bfloat *source [[buffer(0)]],
    device bfloat *out [[buffer(1)]],
    constant ContextGatherOffset &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint vec_width = p.width >> 3u;
  const uint col8 = gid.x;
  const uint t = gid.y;
  if (t >= p.tokens || col8 >= vec_width)
    return;
  const uint src_row =
      p.ring_rows ? ((p.position + t) % p.ring_rows) : (p.position + t);
  device const uint4 *src4 =
      reinterpret_cast<device const uint4 *>(source + ulong(src_row) * p.width);
  device uint4 *dst4 = reinterpret_cast<device uint4 *>(
      out + ulong(p.dst_row_offset + t) * p.width);
  dst4[col8] = src4[col8];
}

// ContextRopeAppendOffsetParams defined at 5layer_offset.

[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_draft_context_rope_cache_append_offset(
    device const bfloat *context_kv [[buffer(0)]],
    device const bfloat *k_weight [[buffer(1)]],
    device bfloat *cache_keys [[buffer(2)]],
    device bfloat *cache_values [[buffer(3)]],
    device const uchar *rope_table [[buffer(4)]],
    constant ContextRopeAppendOffsetParams &p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 group [[threadgroup_position_in_grid]]) {
  if (p.capacity == 0u)
    return;
  const uint t = group.y / p.kv_heads;
  if (t >= p.tokens)
    return;
  const uint head = group.y % p.kv_heads;
  const ulong kv_width = ulong(p.kv_heads) * p.dim;
  const ulong src_k =
      ulong(p.src_row_offset + t) * (2ul * kv_width) + ulong(head) * p.dim;
  const ulong src_v = src_k + kv_width;
  const uint dst_row = (p.position + t) % p.capacity;
  const ulong dst_off = ulong(dst_row) * kv_width + ulong(head) * p.dim;
  const uint half_dim = p.dim >> 1u;

  float square = 0.0f;
  for (uint f = lane; f < p.dim; f += 32u) {
    const float kv_f = float(context_kv[src_k + f]);
    square = fma(kv_f, kv_f, square);
  }
  const float inverse = rsqrt(simd_sum(square) / float(p.dim) + p.epsilon);
  const uint rope_pos = p.position + t;
  for (uint pair = lane; pair < half_dim; pair += 32u) {
    const float left = float(bfloat(float(context_kv[src_k + pair]) * inverse *
                                    float(k_weight[pair])));
    const float right =
        float(bfloat(float(context_kv[src_k + half_dim + pair]) * inverse *
                     float(k_weight[half_dim + pair])));
    float c = 1.0f;
    float s = 0.0f;
    draft_rope_sincos_exact(rope_table, rope_pos, pair, half_dim, p.theta, c,
                            s);
    cache_keys[dst_off + pair] = bfloat(left * c - right * s);
    cache_keys[dst_off + half_dim + pair] = bfloat(left * s + right * c);
  }
  for (uint f = lane; f < p.dim; f += 32u) {
    cache_values[dst_off + f] = context_kv[src_v + f];
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_draft_context_rope_cache_append_split_offset(
    device const bfloat *context_k [[buffer(0)]],
    device const bfloat *context_v [[buffer(1)]],
    device const bfloat *k_weight [[buffer(2)]],
    device bfloat *cache_keys [[buffer(3)]],
    device bfloat *cache_values [[buffer(4)]],
    device const uchar *rope_table [[buffer(5)]],
    constant ContextRopeAppendOffsetParams &p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 group [[threadgroup_position_in_grid]]) {
  if (p.capacity == 0u)
    return;
  const uint t = group.y / p.kv_heads;
  if (t >= p.tokens)
    return;
  const uint head = group.y % p.kv_heads;
  const ulong kv_width = ulong(p.kv_heads) * p.dim;
  const ulong src_off =
      ulong(p.src_row_offset + t) * kv_width + ulong(head) * p.dim;
  const uint dst_row = (p.position + t) % p.capacity;
  const ulong dst_off = ulong(dst_row) * kv_width + ulong(head) * p.dim;
  const uint half_dim = p.dim >> 1u;

  float square = 0.0f;
  for (uint f = lane; f < p.dim; f += 32u) {
    const float kv_f = float(context_k[src_off + f]);
    square = fma(kv_f, kv_f, square);
  }
  const float inverse = rsqrt(simd_sum(square) / float(p.dim) + p.epsilon);
  const uint rope_pos = p.position + t;
  for (uint pair = lane; pair < half_dim; pair += 32u) {
    const float left = float(bfloat(float(context_k[src_off + pair]) * inverse *
                                    float(k_weight[pair])));
    const float right =
        float(bfloat(float(context_k[src_off + half_dim + pair]) * inverse *
                     float(k_weight[half_dim + pair])));
    float c = 1.0f;
    float s = 0.0f;
    draft_rope_sincos_exact(rope_table, rope_pos, pair, half_dim, p.theta, c,
                            s);
    cache_keys[dst_off + pair] = bfloat(left * c - right * s);
    cache_keys[dst_off + half_dim + pair] = bfloat(left * s + right * c);
  }
  for (uint f = lane; f < p.dim; f += 32u) {
    cache_values[dst_off + f] = context_v[src_off + f];
  }
}

struct BatchedConvParams {
  uint batch_size, hidden, group_size, output_half;
  uint slot_widths[8];
};

kernel void omlx_m5_draft_conv_batched(device const bfloat *x [[buffer(0)]],
                                       device const bfloat *dynamic
                                       [[buffer(1)]],
                                       device const bfloat *base [[buffer(2)]],
                                       device bfloat *out [[buffer(3)]],
                                       constant BatchedConvParams &p
                                       [[buffer(4)]],
                                       uint2 gid [[thread_position_in_grid]]) {
  const uint row = gid.y;
  const uint f = gid.x;
  const uint slot_shift = (p.output_half & 0x100u) ? 2u : 3u;
  const uint out_half = p.output_half & 1u;
  const uint slot = row >> slot_shift;
  const uint local_t = row & ((1u << slot_shift) - 1u);
  if (slot >= p.batch_size || local_t >= p.slot_widths[slot] || f >= p.hidden)
    return;
  const uint groups = p.hidden / p.group_size;
  const uint d = row * 4u * groups + out_half * 2u * groups +
                 f / p.group_size;
  const uint b_idx = out_half * 2u * p.hidden + f;
  const ulong pos = ulong(row) * p.hidden + f;
  const bfloat w0 = bfloat(float(base[b_idx]) + float(dynamic[d]));
  bfloat value = bfloat(float(w0) * float(x[pos]));
  if (local_t > 0u) {
    const bfloat w1 =
        bfloat(float(base[b_idx + p.hidden]) + float(dynamic[d + groups]));
    value = bfloat(float(value) +
                   float(bfloat(float(w1) * float(x[pos - p.hidden]))));
  }
  out[pos] = value;
}

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_draft_conv_vec4_batched(
    device const bfloat *x [[buffer(0)]],
    device const bfloat *dynamic [[buffer(1)]],
    device const bfloat *base [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant BatchedConvParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint vec_cols = p.hidden >> 2u;
  const uint v = gid.x;
  const uint row = gid.y;
  const uint slot_shift = (p.output_half & 0x100u) ? 2u : 3u;
  const uint out_half = p.output_half & 1u;
  const uint slot = row >> slot_shift;
  const uint local_t = row & ((1u << slot_shift) - 1u);
  if (slot >= p.batch_size || local_t >= p.slot_widths[slot] || v >= vec_cols)
    return;
  const uint groups = p.hidden / p.group_size;
  const uint g =
      (p.group_size == 16u) ? (v >> 2u) : ((v << 2u) / p.group_size);
  const uint d = row * 4u * groups + out_half * 2u * groups + g;
  device const bfloat4 *x4 = reinterpret_cast<device const bfloat4 *>(x);
  device const bfloat4 *base4 = reinterpret_cast<device const bfloat4 *>(base);
  device bfloat4 *out4 = reinterpret_cast<device bfloat4 *>(out);
  const uint b_vec = (out_half * 2u * p.hidden) >> 2u;
  const float4 w0 =
      float4(bfloat4(float4(base4[b_vec + v]) + float(dynamic[d])));
  bfloat4 value = bfloat4(w0 * float4(x4[ulong(row) * vec_cols + v]));
  if (local_t > 0u) {
    const float4 w1 = float4(bfloat4(float4(base4[b_vec + vec_cols + v]) +
                                     float(dynamic[d + groups])));
    const float4 prev =
        float4(bfloat4(w1 * float4(x4[ulong(row - 1u) * vec_cols + v])));
    value = bfloat4(float4(value) + prev);
  }
  out4[ulong(row) * vec_cols + v] = value;
}

struct BatchedConvAddNormParams {
  uint batch_size;
  uint hidden;
  uint group_size;
  float epsilon;
  uint slot_widths[8];
};

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_draft_conv_add_rmsnorm_batched(
    device const bfloat *projected [[buffer(0)]],
    device const bfloat *dynamic [[buffer(1)]],
    device const bfloat *base [[buffer(2)]],
    device bfloat *hidden_inout [[buffer(3)]],
    device const bfloat *norm_weight [[buffer(4)]],
    device bfloat *norm_out [[buffer(5)]],
    constant BatchedConvAddNormParams &p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr uint kThreads = 256u;
  const uint row = tg.y;
  const uint slot_shift = (p.group_size & 0x10000u) ? 2u : 3u;
  const uint gs = p.group_size & 0xFFFFu;
  const uint slot = row >> slot_shift;
  const uint local_t = row & ((1u << slot_shift) - 1u);
  if (slot >= p.batch_size || local_t >= p.slot_widths[slot])
    return;
  threadgroup float simd_sums[8];
  const ulong row_base = ulong(row) * p.hidden;

  // Batched register-cached bfloat4 fast paths across Muse-Glimmer-1.5-30B (h=6656),
  // Qwen3.8-27B (h=5120), Qwen3.8-Flash-Next (h=2560), and Qwen4-35B-A3B (h=2048).
  if ((p.hidden == 6656u || p.hidden == 5120u || p.hidden == 2560u ||
       p.hidden == 2048u) &&
      gs == 16u) {
    const uint kGroups = p.hidden >> 4u;
    device const bfloat4 *pv_cur =
        reinterpret_cast<device const bfloat4 *>(projected + row_base);
    device const bfloat4 *pv_prev =
        local_t > 0u ? reinterpret_cast<device const bfloat4 *>(
                           projected + row_base - ulong(p.hidden))
                     : nullptr;
    device const bfloat4 *b0v =
        reinterpret_cast<device const bfloat4 *>(base + 2ul * ulong(p.hidden));
    device const bfloat4 *b1v =
        reinterpret_cast<device const bfloat4 *>(base + 3ul * ulong(p.hidden));
    device bfloat4 *hv =
        reinterpret_cast<device bfloat4 *>(hidden_inout + row_base);
    device const bfloat4 *wv =
        reinterpret_cast<device const bfloat4 *>(norm_weight);
    device bfloat4 *ov =
        reinterpret_cast<device bfloat4 *>(norm_out + row_base);
    const uint dyn_base0 = row * (4u * kGroups) + 2u * kGroups;
    const uint dyn_base1 = dyn_base0 + kGroups;

    float square_sum = 0.0f;
    const bfloat4 rs0 = draft_conv_add_norm_step(
        tid + 0u * kThreads, local_t, dyn_base0, dyn_base1, dynamic, b0v, b1v,
        pv_cur, pv_prev, hv, square_sum);
    const bfloat4 rs1 = draft_conv_add_norm_step(
        tid + 1u * kThreads, local_t, dyn_base0, dyn_base1, dynamic, b0v, b1v,
        pv_cur, pv_prev, hv, square_sum);
    bfloat4 rs2 = bfloat4(0.0bf), rs3 = bfloat4(0.0bf), rs4 = bfloat4(0.0bf);
    bfloat4 rs5 = bfloat4(0.0bf), rs6 = bfloat4(0.0bf);
    if (p.hidden == 6656u) {
      rs2 = draft_conv_add_norm_step(tid + 2u * kThreads, local_t, dyn_base0,
                                     dyn_base1, dynamic, b0v, b1v, pv_cur,
                                     pv_prev, hv, square_sum);
      rs3 = draft_conv_add_norm_step(tid + 3u * kThreads, local_t, dyn_base0,
                                     dyn_base1, dynamic, b0v, b1v, pv_cur,
                                     pv_prev, hv, square_sum);
      rs4 = draft_conv_add_norm_step(tid + 4u * kThreads, local_t, dyn_base0,
                                     dyn_base1, dynamic, b0v, b1v, pv_cur,
                                     pv_prev, hv, square_sum);
      rs5 = draft_conv_add_norm_step(tid + 5u * kThreads, local_t, dyn_base0,
                                     dyn_base1, dynamic, b0v, b1v, pv_cur,
                                     pv_prev, hv, square_sum);
      if (tid < 128u) {
        rs6 = draft_conv_add_norm_step(tid + 6u * kThreads, local_t, dyn_base0,
                                       dyn_base1, dynamic, b0v, b1v, pv_cur,
                                       pv_prev, hv, square_sum);
      }
    } else if (p.hidden == 5120u) {
      rs2 = draft_conv_add_norm_step(tid + 2u * kThreads, local_t, dyn_base0,
                                     dyn_base1, dynamic, b0v, b1v, pv_cur,
                                     pv_prev, hv, square_sum);
      rs3 = draft_conv_add_norm_step(tid + 3u * kThreads, local_t, dyn_base0,
                                     dyn_base1, dynamic, b0v, b1v, pv_cur,
                                     pv_prev, hv, square_sum);
      rs4 = draft_conv_add_norm_step(tid + 4u * kThreads, local_t, dyn_base0,
                                     dyn_base1, dynamic, b0v, b1v, pv_cur,
                                     pv_prev, hv, square_sum);
    } else if (p.hidden == 2560u && tid < 128u) {
      rs2 = draft_conv_add_norm_step(tid + 2u * kThreads, local_t, dyn_base0,
                                     dyn_base1, dynamic, b0v, b1v, pv_cur,
                                     pv_prev, hv, square_sum);
    }
    square_sum = simd_sum(square_sum);
    if (lane == 0u)
      simd_sums[sg] = square_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total =
        (((simd_sums[0] + simd_sums[1]) + (simd_sums[2] + simd_sums[3])) +
         ((simd_sums[4] + simd_sums[5]) + (simd_sums[6] + simd_sums[7])));
    const float inv_n =
        (p.hidden == 6656u)
            ? (1.0f / 6656.0f)
            : ((p.hidden == 5120u)
                   ? (1.0f / 5120.0f)
                   : ((p.hidden == 2560u) ? (1.0f / 2560.0f)
                                          : (1.0f / 2048.0f)));
    const float inv = rsqrt(total * inv_n + p.epsilon);
    ov[tid + 0u * kThreads] =
        bfloat4(float4(rs0) * inv * float4(wv[tid + 0u * kThreads]));
    ov[tid + 1u * kThreads] =
        bfloat4(float4(rs1) * inv * float4(wv[tid + 1u * kThreads]));
    if (p.hidden == 6656u) {
      ov[tid + 2u * kThreads] =
          bfloat4(float4(rs2) * inv * float4(wv[tid + 2u * kThreads]));
      ov[tid + 3u * kThreads] =
          bfloat4(float4(rs3) * inv * float4(wv[tid + 3u * kThreads]));
      ov[tid + 4u * kThreads] =
          bfloat4(float4(rs4) * inv * float4(wv[tid + 4u * kThreads]));
      ov[tid + 5u * kThreads] =
          bfloat4(float4(rs5) * inv * float4(wv[tid + 5u * kThreads]));
      if (tid < 128u) {
        ov[tid + 6u * kThreads] =
            bfloat4(float4(rs6) * inv * float4(wv[tid + 6u * kThreads]));
      }
    } else if (p.hidden == 5120u) {
      ov[tid + 2u * kThreads] =
          bfloat4(float4(rs2) * inv * float4(wv[tid + 2u * kThreads]));
      ov[tid + 3u * kThreads] =
          bfloat4(float4(rs3) * inv * float4(wv[tid + 3u * kThreads]));
      ov[tid + 4u * kThreads] =
          bfloat4(float4(rs4) * inv * float4(wv[tid + 4u * kThreads]));
    } else if (p.hidden == 2560u && tid < 128u) {
      ov[tid + 2u * kThreads] =
          bfloat4(float4(rs2) * inv * float4(wv[tid + 2u * kThreads]));
    }
    return;
  }

  const uint groups = p.hidden / gs;
  const uint dyn_base = row * 4u * groups + 2u * groups;
  const uint b_off = 2u * p.hidden;
  device bfloat *h_row = hidden_inout + row_base;
  device bfloat *o_row = norm_out + row_base;
  float square_sum = 0.0f;
  for (uint f = tid; f < p.hidden; f += kThreads) {
    const uint g = f / gs;
    const bfloat w0 =
        bfloat(float(base[b_off + f]) + float(dynamic[dyn_base + g]));
    bfloat delta = bfloat(float(w0) * float(projected[row_base + f]));
    if (local_t > 0u) {
      const bfloat w1 = bfloat(float(base[b_off + p.hidden + f]) +
                               float(dynamic[dyn_base + groups + g]));
      delta = bfloat(
          float(delta) +
          float(bfloat(float(w1) * float(projected[row_base - p.hidden + f]))));
    }
    const bfloat s = bfloat(float(h_row[f]) + float(delta));
    h_row[f] = s;
    const float sf = float(s);
    square_sum = fma(sf, sf, square_sum);
  }
  square_sum = simd_sum(square_sum);
  if (lane == 0u)
    simd_sums[sg] = square_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total =
      (((simd_sums[0] + simd_sums[1]) + (simd_sums[2] + simd_sums[3])) +
       ((simd_sums[4] + simd_sums[5]) + (simd_sums[6] + simd_sums[7])));
  const float inv = rsqrt(total / float(p.hidden) + p.epsilon);
  for (uint f = tid; f < p.hidden; f += kThreads) {
    o_row[f] = bfloat(float(h_row[f]) * inv * float(norm_weight[f]));
  }
}

struct BatchedQkRopeStridedParams {
  uint batch_size;
  uint q_heads;
  uint kv_heads;
  uint dim;
  uint qkv_stride;
  float epsilon;
  float theta;
  uint pad;
  uint slot_widths[8];
  uint slot_positions[8];
};

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_draft_qk_rope_strided_batched(
    device bfloat *qkv [[buffer(0)]],
    device const bfloat *q_weight [[buffer(1)]],
    device const bfloat *k_weight [[buffer(2)]],
    device const uchar *rope_table [[buffer(3)]],
    constant BatchedQkRopeStridedParams &p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint total_heads = p.q_heads + p.kv_heads;
  const uint item = tg.y * 4u + sg;
  const uint row = item / total_heads;
  const uint slot_shift = (p.pad & 0x100u) ? 2u : 3u;
  const uint slot = row >> slot_shift;
  const uint local_t = row & ((1u << slot_shift) - 1u);
  if (slot >= p.batch_size || local_t >= p.slot_widths[slot])
    return;
  const uint h_idx = item - row * total_heads;
  const bool is_q = h_idx < p.q_heads;
  const ulong base =
      ulong(row) * p.qkv_stride +
      (is_q ? ulong(h_idx) * p.dim
            : ulong(p.q_heads) * p.dim + ulong(h_idx - p.q_heads) * p.dim);
  device const bfloat *weight = is_q ? q_weight : k_weight;
  const uint half_dim = p.dim >> 1u;

  float square = 0.0f;
  for (uint f = lane; f < p.dim; f += 32u)
    square = fma(float(qkv[base + f]), float(qkv[base + f]), square);
  const float inverse = rsqrt(simd_sum(square) / float(p.dim) + p.epsilon);
  const uint rope_pos = p.slot_positions[slot] + local_t;
  for (uint pair = lane; pair < half_dim; pair += 32u) {
    const float left =
        float(bfloat(float(qkv[base + pair]) * inverse * float(weight[pair])));
    const float right = float(bfloat(float(qkv[base + half_dim + pair]) *
                                     inverse * float(weight[half_dim + pair])));
    float c = 1.0f;
    float s = 0.0f;
    draft_rope_sincos_exact(rope_table, rope_pos, pair, half_dim, p.theta, c,
                            s);
    qkv[base + pair] = bfloat(left * c - right * s);
    qkv[base + half_dim + pair] = bfloat(left * s + right * c);
  }
}

struct BatchedRopeParams {
  uint batch_size, heads, dim, pad;
  float epsilon, theta;
  uint slot_widths[8];
  uint slot_positions[8];
};

[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_draft_rope_batched(
    device bfloat *x [[buffer(0)]],
    device const bfloat *weight [[buffer(1)]],
    device const uchar *rope_table [[buffer(2)]],
    constant BatchedRopeParams &p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 group [[threadgroup_position_in_grid]]) {
  const uint row = group.y / p.heads;
  const uint slot_shift = (p.pad & 0x100u) ? 2u : 3u;
  const uint slot = row >> slot_shift;
  const uint local_t = row & ((1u << slot_shift) - 1u);
  if (slot >= p.batch_size || local_t >= p.slot_widths[slot])
    return;
  const ulong base = ulong(group.y) * p.dim;
  const uint half_dim = p.dim >> 1u;
  float square = 0.0f;
  for (uint f = lane; f < p.dim; f += 32u)
    square = fma(float(x[base + f]), float(x[base + f]), square);
  const float inverse = rsqrt(simd_sum(square) / float(p.dim) + p.epsilon);
  const uint rope_pos = p.slot_positions[slot] + local_t;
  for (uint pair = lane; pair < half_dim; pair += 32u) {
    const float left =
        float(bfloat(float(x[base + pair]) * inverse * float(weight[pair])));
    const float right = float(bfloat(float(x[base + half_dim + pair]) *
                                     inverse * float(weight[half_dim + pair])));
    float c = 1.0f;
    float s = 0.0f;
    draft_rope_sincos_exact(rope_table, rope_pos, pair, half_dim, p.theta, c,
                            s);
    x[base + pair] = bfloat(left * c - right * s);
    x[base + half_dim + pair] = bfloat(left * s + right * c);
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_selector_project_hidden_batched(
    device const bfloat *hidden [[buffer(0)]],
    device const bfloat *weights [[buffer(1)]],
    device float *projected [[buffer(2)]],
    constant SelectorParams *ps [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]) {
  const uint slot = gid.z;
  const uint rank = gid.y;
  const SelectorParams p = ps[slot];
  if (rank >= p.rank || p.width <= 1u)
    return;
  const uint s_stride = (p.groups & 0x80000000u) ? 4u : 8u;
  device const bfloat *slot_hidden = hidden + ulong(slot * s_stride) * p.hidden;
  device float *slot_projected = projected + ulong(slot * s_stride) * p.rank;
  device const bfloat *w_row = weights + ulong(rank) * p.hidden;
  const uint active_rows = min(p.width - 1u, s_stride - 1u);
  if (p.hidden >= 256u && (p.hidden & 3u) == 0u) {
    const uint vecs = p.hidden >> 2u;
    device const bfloat4 *w4 = reinterpret_cast<device const bfloat4 *>(w_row);
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f, p4 = 0.0f, p5 = 0.0f,
          p6 = 0.0f;
    const auto dot_row = [&](uint r, float4 wv, uint v, float acc) -> float {
      if (r >= active_rows)
        return acc;
      device const bfloat4 *h4 = reinterpret_cast<device const bfloat4 *>(
          slot_hidden + ulong(r + 1u) * p.hidden);
      const float4 hv = float4(h4[v]);
      float dot = fma(wv.x, hv.x, acc);
      dot = fma(wv.y, hv.y, dot);
      dot = fma(wv.z, hv.z, dot);
      return fma(wv.w, hv.w, dot);
    };
    for (uint v = lane; v < vecs; v += 32u) {
      const float4 wv = float4(w4[v]);
      p0 = dot_row(0u, wv, v, p0);
      p1 = dot_row(1u, wv, v, p1);
      p2 = dot_row(2u, wv, v, p2);
      p3 = dot_row(3u, wv, v, p3);
      p4 = dot_row(4u, wv, v, p4);
      p5 = dot_row(5u, wv, v, p5);
      p6 = dot_row(6u, wv, v, p6);
    }
    const auto write_row = [&](uint r, float part) {
      if (r < active_rows) {
        const float total = simd_sum(part);
        if (lane == 0u)
          slot_projected[ulong(r + 1u) * p.rank + rank] = total;
      }
    };
    write_row(0u, p0);
    write_row(1u, p1);
    write_row(2u, p2);
    write_row(3u, p3);
    write_row(4u, p4);
    write_row(5u, p5);
    write_row(6u, p6);
    return;
  }
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f,
        a6 = 0.0f;
  const auto seq_row = [&](uint r, float wv, uint f, uint valid_lanes,
                           float acc) -> float {
    if (r >= active_rows)
      return acc;
    const float hv =
        f < p.hidden ? float(slot_hidden[ulong(r + 1u) * p.hidden + f]) : 0.0f;
    for (uint k = 0; k < valid_lanes; ++k) {
      acc = fma(simd_broadcast(wv, ushort(k)),
                simd_broadcast(hv, ushort(k)), acc);
    }
    return acc;
  };
  for (uint base_f = 0; base_f < p.hidden; base_f += 32u) {
    const uint f = base_f + lane;
    const float wv = f < p.hidden ? float(w_row[f]) : 0.0f;
    const uint valid_lanes = min(32u, p.hidden - base_f);
    a0 = seq_row(0u, wv, f, valid_lanes, a0);
    a1 = seq_row(1u, wv, f, valid_lanes, a1);
    a2 = seq_row(2u, wv, f, valid_lanes, a2);
    a3 = seq_row(3u, wv, f, valid_lanes, a3);
    a4 = seq_row(4u, wv, f, valid_lanes, a4);
    a5 = seq_row(5u, wv, f, valid_lanes, a5);
    a6 = seq_row(6u, wv, f, valid_lanes, a6);
  }
  if (lane == 0u) {
    if (0u < active_rows) slot_projected[1ul * p.rank + rank] = a0;
    if (1u < active_rows) slot_projected[2ul * p.rank + rank] = a1;
    if (2u < active_rows) slot_projected[3ul * p.rank + rank] = a2;
    if (3u < active_rows) slot_projected[4ul * p.rank + rank] = a3;
    if (4u < active_rows) slot_projected[5ul * p.rank + rank] = a4;
    if (5u < active_rows) slot_projected[6ul * p.rank + rank] = a5;
    if (6u < active_rows) slot_projected[7ul * p.rank + rank] = a6;
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_selector_topk16_stage1_batched(
    device const bfloat *logits [[buffer(0)]],
    device uint *partial_ids [[buffer(1)]],
    device float *partial_scores [[buffer(2)]],
    constant SelectorParams *ps [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint chunk = tg.x;
  const uint s_stride = (ps[0].groups & 0x80000000u) ? 4u : 8u;
  const uint s_m1 = s_stride - 1u;
  const uint slot = tg.y / s_m1;
  const uint local_row = (tg.y - slot * s_m1) + 1u;
  const SelectorParams p = ps[slot];
  if (chunk >= 64u || local_row >= p.width || p.top_k == 0u)
    return;
  const uint top_k = min(p.top_k, 32u);
  const uint global_row = slot * s_stride + local_row;
  device const bfloat *row_logits = logits + ulong(global_row) * p.vocab;

  float v0, v1, v2, v3;
  uint i0, i1, i2, i3;
  selector_stage1_scan_thread(row_logits, p.vocab, chunk, tid, false, 0.0f, 0u,
                              v0, i0, v1, i1, v2, i2, v3, i3);

  threadgroup float sg_v[2][8];
  threadgroup uint sg_i[2][8];
  const ulong row_base = ulong(global_row) * p.top_k;
  uint popped = 0u;

  for (uint step = 0u; step < top_k; ++step) {
    const uint buf = step & 1u;
    float rv = v0;
    uint ri = i0;
#pragma clang loop unroll(full)
    for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
      const float ov = simd_shuffle_down(rv, offset);
      const uint oi = simd_shuffle_down(ri, offset);
      if (selector_better(ov, oi, rv, ri)) {
        rv = ov;
        ri = oi;
      }
    }
    if (lane == 0u) {
      sg_v[buf][sg] = rv;
      sg_i[buf][sg] = ri;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float red_v = (lane < 8u) ? sg_v[buf][lane] : -INFINITY;
    uint red_i = (lane < 8u) ? sg_i[buf][lane] : 0xffffffffu;
#pragma clang loop unroll(full)
    for (ushort offset = 4u; offset > 0u; offset >>= 1u) {
      const float ov = simd_shuffle_down(red_v, offset);
      const uint oi = simd_shuffle_down(red_i, offset);
      if (selector_better(ov, oi, red_v, red_i)) {
        red_v = ov;
        red_i = oi;
      }
    }
    const float win_v = simd_broadcast(red_v, 0u);
    const uint win_i = simd_broadcast(red_i, 0u);

    if (tid == 0u) {
      const ulong out_idx = (row_base + step) * 64ul + chunk;
      partial_ids[out_idx] = win_i;
      partial_scores[out_idx] = win_v;
    }
    if (win_i == 0xffffffffu) {
      if (tid == 0u) {
        for (uint s = step + 1u; s < top_k; ++s) {
          const ulong out_idx = (row_base + s) * 64ul + chunk;
          partial_ids[out_idx] = 0xffffffffu;
          partial_scores[out_idx] = -INFINITY;
        }
      }
      break;
    }
    if (((win_i >> 2u) & 255u) == tid) {
      ++popped;
      if (popped < 4u) {
        v0 = v1;
        i0 = i1;
        v1 = v2;
        i1 = i2;
        v2 = v3;
        i2 = i3;
        v3 = -INFINITY;
        i3 = 0xffffffffu;
      } else if (step + 1u < top_k) {
        selector_stage1_scan_thread(row_logits, p.vocab, chunk, tid, true,
                                    win_v, win_i, v0, i0, v1, i1, v2, i2, v3,
                                    i3);
        popped = 0u;
      }
    }
  }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_selector_topk16_stage2_batched(
    device const uint *partial_ids [[buffer(0)]],
    device const float *partial_scores [[buffer(1)]],
    device uint *ids_out [[buffer(2)]],
    device float *scores_out [[buffer(3)]],
    constant SelectorParams *ps [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint s_stride = (ps[0].groups & 0x80000000u) ? 4u : 8u;
  const uint s_m1 = s_stride - 1u;
  const uint slot = tg.y / s_m1;
  const uint local_row = (tg.y - slot * s_m1) + 1u;
  const SelectorParams p = ps[slot];
  if (local_row >= p.width || p.top_k == 0u)
    return;
  const uint top_k = min(p.top_k, 32u);
  threadgroup float sg_v[2][2];
  threadgroup uint sg_i[2][2];

  uint cursor = 0u;
  const uint global_row = slot * s_stride + local_row;
  const ulong row_base = ulong(global_row) * p.top_k;
  uint cur_i = partial_ids[row_base * 64ul + tid];
  float cur_v = partial_scores[row_base * 64ul + tid];

  for (uint step = 0u; step < top_k; ++step) {
    const uint buf = step & 1u;
    float rv = cur_v;
    uint ri = cur_i;
#pragma clang loop unroll(full)
    for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
      const float ov = simd_shuffle_down(rv, offset);
      const uint oi = simd_shuffle_down(ri, offset);
      if (selector_better(ov, oi, rv, ri)) {
        rv = ov;
        ri = oi;
      }
    }
    if (lane == 0u) {
      sg_v[buf][sg] = rv;
      sg_i[buf][sg] = ri;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float win_v = sg_v[buf][0];
    uint win_i = sg_i[buf][0];
    if (selector_better(sg_v[buf][1], sg_i[buf][1], win_v, win_i)) {
      win_v = sg_v[buf][1];
      win_i = sg_i[buf][1];
    }

    if (tid == 0u) {
      ids_out[row_base + step] = win_i;
      scores_out[row_base + step] = win_v;
    }
    if (win_i == 0xffffffffu) {
      if (tid == 0u) {
        for (uint s = step + 1u; s < top_k; ++s) {
          ids_out[row_base + s] = 0xffffffffu;
          scores_out[row_base + s] = -INFINITY;
        }
      }
      break;
    }
    if (cur_i == win_i) {
      ++cursor;
      if (cursor < top_k) {
        const ulong idx = (row_base + cursor) * 64ul + tid;
        cur_i = partial_ids[idx];
        cur_v = partial_scores[idx];
      } else {
        cur_i = 0xffffffffu;
        cur_v = -INFINITY;
      }
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_selector_topk16_stage1_batched_twospan(
    device const bfloat *logits [[buffer(0)]],
    device uint *partial_ids [[buffer(1)]],
    device float *partial_scores [[buffer(2)]],
    constant SelectorParams *ps [[buffer(3)]],
    constant SelectorTwoSpanParams &sp [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint chunk = tg.x;
  const uint s_stride = (ps[0].groups & 0x80000000u) ? 4u : 8u;
  const uint s_m1 = s_stride - 1u;
  const uint slot = tg.y / s_m1;
  const uint local_row = (tg.y - slot * s_m1) + 1u;
  const SelectorParams p = ps[slot];
  if (chunk >= 64u || local_row >= p.width || p.top_k == 0u)
    return;
  const uint global_row = slot * s_stride + local_row;
  threadgroup float sg_v[2][8];
  threadgroup uint sg_i[2][8];
  selector_topk16_stage1_twospan_impl(
      logits + ulong(global_row) * sp.active_vocab, sp.active_vocab, p.top_k,
      ulong(global_row) * p.top_k, partial_ids, partial_scores, chunk, tid,
      lane, sg, sg_v, sg_i);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_selector_topk16_stage2_batched_twospan(
    device const uint *partial_ids [[buffer(0)]],
    device const float *partial_scores [[buffer(1)]],
    device uint *ids_out [[buffer(2)]],
    device float *scores_out [[buffer(3)]],
    constant SelectorParams *ps [[buffer(4)]],
    constant SelectorTwoSpanParams &sp [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint s_stride = (ps[0].groups & 0x80000000u) ? 4u : 8u;
  const uint s_m1 = s_stride - 1u;
  const uint slot = tg.y / s_m1;
  const uint local_row = (tg.y - slot * s_m1) + 1u;
  const SelectorParams p = ps[slot];
  if (local_row >= p.width || p.top_k == 0u)
    return;
  const uint global_row = slot * s_stride + local_row;
  threadgroup float sg_v[2][2];
  threadgroup uint sg_i[2][2];
  selector_topk16_stage2_twospan_impl(
      partial_ids, partial_scores, ids_out, scores_out, sp, p.top_k,
      ulong(global_row) * p.top_k, tid, lane, sg, sg_v, sg_i);
}

// WI-D1: Packed incremental disjoint vocab slicing for mixed-tier DFlash2 batches.
struct DFlashCompactHeadRowsParams {
  uint count;
  uint h;
  uint pad0;
  uint pad1;
  uint src_slots[8];
};

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_dflash_gather_head_rows(
    device const bfloat *src [[buffer(0)]],
    device bfloat *dst [[buffer(1)]],
    constant DFlashCompactHeadRowsParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint compact_row = gid.y;
  const uint s_stride = (p.pad0 != 0u) ? p.pad0 : 8u;
  const uint s_m1 = s_stride - 1u;
  if (compact_row >= p.count * s_m1)
    return;
  const uint c = compact_row / s_m1;
  const uint local_row = (compact_row - c * s_m1) + 1u;
  const uint src_row = p.src_slots[c] * s_stride + local_row;
  if ((p.h & 3u) == 0u) {
    const uint h4 = p.h >> 2u;
    if (gid.x >= h4)
      return;
    const device bfloat4 *s4 =
        reinterpret_cast<const device bfloat4 *>(src + ulong(src_row) * p.h);
    device bfloat4 *d4 =
        reinterpret_cast<device bfloat4 *>(dst + ulong(compact_row) * p.h);
    d4[gid.x] = s4[gid.x];
  } else {
    if (gid.x >= p.h)
      return;
    dst[ulong(compact_row) * p.h + gid.x] =
        src[ulong(src_row) * p.h + gid.x];
  }
}

struct SelectorMultiSpanParams {
  uint span0_active;
  uint span0_prefix_n;
  uint span0_tail_start;
  uint span1_elem_off;
  uint span1_vocab_start;
  uint span1_n;
  uint span2_elem_off;
  uint span2_vocab_start;
  uint span2_n;
  uint pad0;
  uint slot_span_count[8];
  uint slot_compact_idx[8];
};

__attribute__((always_inline)) inline void selector_stage1_scan_segment_real_ids(
    device const bfloat *row_logits, uint seg_len, uint prefix_n,
    uint tail_start, uint chunk, uint tid, bool has_upper_bound,
    float bound_v, uint bound_i, thread float &v0, thread uint &i0,
    thread float &v1, thread uint &i1, thread float &v2, thread uint &i2,
    thread float &v3, thread uint &i3) {
  const uint vocab4 = seg_len >> 2u;
  const bool aligned4 =
      (reinterpret_cast<ulong>(row_logits) & 7ul) == 0ul &&
      ((prefix_n & 3u) == 0u);
  const uint start_vec = chunk * 256u + tid;
  if (aligned4) {
    device const bfloat4 *row_logits4 =
        reinterpret_cast<device const bfloat4 *>(row_logits);
    for (uint vec = start_vec; vec < vocab4; vec += 64u * 256u) {
      const float4 fv = float4(row_logits4[vec]);
      const uint base = vec << 2u;
      const uint rbase =
          (base < prefix_n) ? base : (tail_start + (base - prefix_n));
      if (!has_upper_bound || selector_better(bound_v, bound_i, fv.x, rbase + 0u))
        selector_insert_top4(fv.x, rbase + 0u, v0, i0, v1, i1, v2, i2, v3, i3);
      if (!has_upper_bound || selector_better(bound_v, bound_i, fv.y, rbase + 1u))
        selector_insert_top4(fv.y, rbase + 1u, v0, i0, v1, i1, v2, i2, v3, i3);
      if (!has_upper_bound || selector_better(bound_v, bound_i, fv.z, rbase + 2u))
        selector_insert_top4(fv.z, rbase + 2u, v0, i0, v1, i1, v2, i2, v3, i3);
      if (!has_upper_bound || selector_better(bound_v, bound_i, fv.w, rbase + 3u))
        selector_insert_top4(fv.w, rbase + 3u, v0, i0, v1, i1, v2, i2, v3, i3);
    }
  } else {
    for (uint vec = start_vec; vec < vocab4; vec += 64u * 256u) {
      const uint base = vec << 2u;
#pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        const uint col = base + j;
        const uint rid =
            (col < prefix_n) ? col : (tail_start + (col - prefix_n));
        const float val = float(row_logits[col]);
        if (!has_upper_bound || selector_better(bound_v, bound_i, val, rid))
          selector_insert_top4(val, rid, v0, i0, v1, i1, v2, i2, v3, i3);
      }
    }
  }
  if ((seg_len & 3u) != 0u && (vocab4 & (64u * 256u - 1u)) == start_vec) {
    for (uint col = vocab4 << 2u; col < seg_len; ++col) {
      const uint rid =
          (col < prefix_n) ? col : (tail_start + (col - prefix_n));
      const float val = float(row_logits[col]);
      if (!has_upper_bound || selector_better(bound_v, bound_i, val, rid))
        selector_insert_top4(val, rid, v0, i0, v1, i1, v2, i2, v3, i3);
    }
  }
}

__attribute__((always_inline)) inline void selector_stage1_scan_multispan_thread(
    device const bfloat *row0, device const bfloat *row1,
    device const bfloat *row2, constant SelectorMultiSpanParams &mp,
    uint chunk, uint tid, bool has_ub, float ub_v, uint ub_i,
    thread float &v0, thread uint &i0, thread float &v1, thread uint &i1,
    thread float &v2, thread uint &i2, thread float &v3, thread uint &i3) {
  v0 = -INFINITY;
  v1 = -INFINITY;
  v2 = -INFINITY;
  v3 = -INFINITY;
  i0 = 0xffffffffu;
  i1 = 0xffffffffu;
  i2 = 0xffffffffu;
  i3 = 0xffffffffu;
  selector_stage1_scan_segment_real_ids(
      row0, mp.span0_active, mp.span0_prefix_n, mp.span0_tail_start, chunk, tid,
      has_ub, ub_v, ub_i, v0, i0, v1, i1, v2, i2, v3, i3);
  if (row1 != nullptr) {
    selector_stage1_scan_segment_real_ids(
        row1, mp.span1_n, 0u, mp.span1_vocab_start, chunk, tid, has_ub, ub_v,
        ub_i, v0, i0, v1, i1, v2, i2, v3, i3);
  }
  if (row2 != nullptr) {
    selector_stage1_scan_segment_real_ids(
        row2, mp.span2_n, 0u, mp.span2_vocab_start, chunk, tid, has_ub, ub_v,
        ub_i, v0, i0, v1, i1, v2, i2, v3, i3);
  }
}

// Writes real token IDs directly into partial_ids so Stage 2 reuses
// omlx_m5_selector_topk16_stage2_batched verbatim (128 B TG SRAM, 0 B spill).
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_selector_topk16_stage1_batched_multispan(
    device const bfloat *logits [[buffer(0)]],
    device uint *partial_ids [[buffer(1)]],
    device float *partial_scores [[buffer(2)]],
    constant SelectorParams *ps [[buffer(3)]],
    constant SelectorMultiSpanParams &mp [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint chunk = tg.x;
  const uint s_stride = (mp.pad0 != 0u) ? mp.pad0 : 8u;
  const uint s_m1 = s_stride - 1u;
  const uint slot = tg.y / s_m1;
  const uint local_row = (tg.y - slot * s_m1) + 1u;
  const SelectorParams p = ps[slot];
  if (chunk >= 64u || slot >= 8u || local_row >= p.width || p.top_k == 0u)
    return;
  const uint top_k = min(p.top_k, 32u);
  const uint global_row = slot * s_stride + local_row;
  const ulong row_base = ulong(global_row) * p.top_k;
  const uint span_count = mp.slot_span_count[slot];
  const uint compact_row = mp.slot_compact_idx[slot] * s_m1 + (local_row - 1u);

  device const bfloat *row0 = logits + ulong(global_row) * mp.span0_active;
  device const bfloat *row1 =
      (span_count >= 2u && mp.span1_n > 0u)
          ? (logits + ulong(mp.span1_elem_off) + ulong(compact_row) * mp.span1_n)
          : nullptr;
  device const bfloat *row2 =
      (span_count >= 3u && mp.span2_n > 0u)
          ? (logits + ulong(mp.span2_elem_off) + ulong(compact_row) * mp.span2_n)
          : nullptr;

  float v0, v1, v2, v3;
  uint i0, i1, i2, i3;
  selector_stage1_scan_multispan_thread(row0, row1, row2, mp, chunk, tid, false,
                                        0.0f, 0u, v0, i0, v1, i1, v2, i2, v3,
                                        i3);

  threadgroup float sg_v[2][8];
  threadgroup uint sg_i[2][8];
  uint popped = 0u;
  for (uint step = 0u; step < top_k; ++step) {
    const uint buf = step & 1u;
    float rv = v0;
    uint ri = i0;
#pragma clang loop unroll(full)
    for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
      const float ov = simd_shuffle_down(rv, offset);
      const uint oi = simd_shuffle_down(ri, offset);
      if (selector_better(ov, oi, rv, ri)) {
        rv = ov;
        ri = oi;
      }
    }
    if (lane == 0u) {
      sg_v[buf][sg] = rv;
      sg_i[buf][sg] = ri;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float red_v = (lane < 8u) ? sg_v[buf][lane] : -INFINITY;
    uint red_i = (lane < 8u) ? sg_i[buf][lane] : 0xffffffffu;
#pragma clang loop unroll(full)
    for (ushort offset = 4u; offset > 0u; offset >>= 1u) {
      const float ov = simd_shuffle_down(red_v, offset);
      const uint oi = simd_shuffle_down(red_i, offset);
      if (selector_better(ov, oi, red_v, red_i)) {
        red_v = ov;
        red_i = oi;
      }
    }
    const float win_v = simd_broadcast(red_v, 0u);
    const uint win_i = simd_broadcast(red_i, 0u);

    if (tid == 0u) {
      const ulong out_idx = (row_base + step) * 64ul + chunk;
      partial_ids[out_idx] = win_i;
      partial_scores[out_idx] = win_v;
    }
    if (win_i == 0xffffffffu) {
      if (tid == 0u) {
        for (uint s = step + 1u; s < top_k; ++s) {
          const ulong out_idx = (row_base + s) * 64ul + chunk;
          partial_ids[out_idx] = 0xffffffffu;
          partial_scores[out_idx] = -INFINITY;
        }
      }
      break;
    }
    if (i0 == win_i) {
      ++popped;
      if (popped < 4u) {
        v0 = v1;
        i0 = i1;
        v1 = v2;
        i1 = i2;
        v2 = v3;
        i2 = i3;
        v3 = -INFINITY;
        i3 = 0xffffffffu;
      } else if (step + 1u < top_k) {
        selector_stage1_scan_multispan_thread(row0, row1, row2, mp, chunk, tid,
                                              true, win_v, win_i, v0, i0, v1,
                                              i1, v2, i2, v3, i3);
        popped = 0u;
      }
    }
  }
}

kernel void omlx_m5_selector_finish_batched(
    device const uint *ids [[buffer(0)]],
    device const float *unary [[buffer(1)]],
    device const float *projected [[buffer(2)]],
    device const bfloat *predecessor [[buffer(3)]],
    device const bfloat *successor [[buffer(4)]],
    device uint *selected [[buffer(5)]],
    device float *probabilities [[buffer(6)]],
    device uint *fallback [[buffer(7)]],
    constant SelectorParams *ps [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tptg [[threads_per_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint slot = tg.y;
  constant SelectorParams &p = ps[slot];
  if (p.vocab == 0u || p.top_k == 0u) {
    if (tid == 0u) {
      fallback[slot] = 1u;
    }
    return;
  }
  const uint s_stride = (p.groups & 0x80000000u) ? 4u : 8u;
  device const uint *s_ids = ids + ulong(slot * s_stride) * p.top_k;
  device const float *s_unary = unary + ulong(slot * s_stride) * p.top_k;
  device const float *s_projected = projected + ulong(slot * s_stride) * p.rank;
  device uint *s_selected = selected + ulong(slot * s_stride);
  device float *s_probs = probabilities + ulong(slot * s_stride) * p.top_k;
  threadgroup float tg_energies[32];
  threadgroup float tg_values[32];
  threadgroup float tg_pred_proj[512];
  threadgroup uint tg_previous;
  if (tid == 0u) {
    fallback[slot] = (p.anchor >= p.vocab) ? 1u : 0u;
    tg_previous = p.anchor;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint threads_in_tg = tptg.x * tptg.y * tptg.z;
  const bool cache_pp = (p.rank <= 512u);
  for (uint row = 1u; row < p.width; ++row) {
    const uint previous = tg_previous;
    selector_compute_candidate_energies(
        s_ids, s_unary, s_projected, predecessor, successor, p, row, previous,
        cache_pp, tg_pred_proj, tg_energies, lane, sg, tid, threads_in_tg);
    if (tid == 0u) {
      const ulong row_off = ulong(row) * p.top_k;
      if (previous >= p.vocab) {
        fallback[slot] = 1u;
      }
      float maximum = -INFINITY;
      for (uint candidate = 0u; candidate < p.top_k; ++candidate) {
        if (s_ids[row_off + candidate] < p.vocab) {
          maximum = max(maximum, tg_energies[candidate]);
        }
      }
      uint chosen = 0u;
      if (p.temperature <= 0.0f) {
        for (uint candidate = 1u; candidate < p.top_k; ++candidate) {
          const uint id_c = s_ids[row_off + candidate];
          const uint id_b = s_ids[row_off + chosen];
          if (id_c < p.vocab &&
              (id_b >= p.vocab || tg_energies[candidate] > tg_energies[chosen]))
            chosen = candidate;
        }
        for (uint candidate = 0u; candidate < p.top_k; ++candidate)
          s_probs[row_off + candidate] =
              candidate == chosen ? 1.0f : 0.0f;
      } else {
        float total = 0.0f;
        for (uint candidate = 0u; candidate < p.top_k; ++candidate) {
          const bool valid_c =
              s_ids[row_off + candidate] < p.vocab && isfinite(maximum);
          tg_values[candidate] =
              valid_c ? exp((tg_energies[candidate] - maximum) / p.temperature)
                      : 0.0f;
          total += tg_values[candidate];
        }
        float cumulative = 0.0f, draw = p.uniforms[row - 1u];
        uint picked = p.top_k;
        uint last_valid = 0u;
        bool has_valid = false;
        for (uint candidate = 0u; candidate < p.top_k; ++candidate) {
          const bool valid_c = s_ids[row_off + candidate] < p.vocab;
          const float probability =
              (valid_c && total > 0.0f && isfinite(total))
                  ? (tg_values[candidate] / total)
                  : 0.0f;
          s_probs[row_off + candidate] = probability;
          cumulative += probability;
          if (valid_c &&
              (fabs(draw - cumulative) < 1e-4f || !isfinite(probability)))
            fallback[slot] = 1u;
          if (valid_c) {
            last_valid = candidate;
            has_valid = true;
            if (picked == p.top_k && draw < cumulative)
              picked = candidate;
          }
        }
        if (!has_valid || !(total > 0.0f) || !isfinite(total))
          fallback[slot] = 1u;
        chosen = (picked < p.top_k) ? picked : last_valid;
      }
      uint next_token = s_ids[row_off + chosen];
      if (next_token >= p.vocab || !isfinite(tg_energies[chosen])) {
        fallback[slot] = 1u;
        if (next_token >= p.vocab) {
          next_token = 0u;
        }
      }
      tg_previous = next_token;
      s_selected[row] = next_token;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void omlx_m5_selector_finish_position_batched(
    device const uint *ids [[buffer(0)]],
    device const float *unary [[buffer(1)]],
    device const float *projected [[buffer(2)]],
    device const bfloat *predecessor [[buffer(3)]],
    device const bfloat *successor [[buffer(4)]],
    device uint *selected [[buffer(5)]],
    device float *probabilities [[buffer(6)]],
    device uint *fallback [[buffer(7)]],
    constant SelectorParams *ps [[buffer(8)]],
    constant SelectorPositionKey *keys [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tptg [[threads_per_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint slot = tg.y;
  constant SelectorParams &p = ps[slot];
  if (p.vocab == 0u || p.top_k == 0u) {
    if (tid == 0u) {
      fallback[slot] = 1u;
    }
    return;
  }
  constant SelectorPositionKey &key = keys[slot];
  const uint s_stride = (p.groups & 0x80000000u) ? 4u : 8u;
  device const uint *s_ids = ids + ulong(slot * s_stride) * p.top_k;
  device const float *s_unary = unary + ulong(slot * s_stride) * p.top_k;
  device const float *s_projected = projected + ulong(slot * s_stride) * p.rank;
  device uint *s_selected = selected + ulong(slot * s_stride);
  device float *s_probs = probabilities + ulong(slot * s_stride) * p.top_k;
  threadgroup float tg_energies[32];
  threadgroup float tg_values[32];
  threadgroup uint tg_order[32];
  threadgroup float tg_pred_proj[512];
  threadgroup uint tg_previous;
  if (tid == 0u) {
    fallback[slot] = (p.anchor >= p.vocab) ? 1u : 0u;
    tg_previous = p.anchor;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint threads_in_tg = tptg.x * tptg.y * tptg.z;
  const bool cache_pp = (p.rank <= 512u);
  for (uint row = 1u; row < p.width; ++row) {
    const uint previous = tg_previous;
    selector_compute_candidate_energies(
        s_ids, s_unary, s_projected, predecessor, successor, p, row, previous,
        cache_pp, tg_pred_proj, tg_energies, lane, sg, tid, threads_in_tg);
    if (tid == 0u) {
      const ulong row_off = ulong(row) * p.top_k;
      uint fb = 0u;
      if (previous >= p.vocab) {
        fb = 1u;
      }
      float maximum = -INFINITY;
      for (uint i = 0u; i < p.top_k; ++i) {
        const uint id_i = s_ids[row_off + i];
        if (id_i >= p.vocab || !isfinite(tg_energies[i]))
          fb = 1u;
        if (id_i < p.vocab)
          maximum = max(maximum, tg_energies[i]);
      }
      const uint chosen = selector_choose_position_coupled(
          s_ids + row_off, s_unary + row_off, tg_energies, tg_values, tg_order,
          s_probs + row_off, p, key, row, maximum, fb);
      if (fb)
        fallback[slot] = 1u;
      uint next_token = s_ids[row_off + chosen];
      if (next_token >= p.vocab || !isfinite(tg_energies[chosen])) {
        fallback[slot] = 1u;
        if (next_token >= p.vocab) {
          next_token = 0u;
        }
      }
      tg_previous = next_token;
      s_selected[row] = next_token;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ============================================================================
// Periodic In-Place Local RoPE Re-Anchoring for DFlash2 Sliding-Window Keys.
// Shifts `valid_rows <= capacity` live Post-RoPE keys in `cache_keys` by
// R(-delta) using host-FP64 precomputed `delta_cos_sin[pair] = (cos(-delta*w),
// sin(-delta*w))` so internal DFlash2 RoPE positions stay small even at 1M+.
// Launch: grid = {32, valid_rows * kv_heads}, tptg = {32}
// Static TG SRAM: 0 B. Register spill: 0 B.
// ============================================================================
struct DraftCacheReanchorParams {
  uint kv_heads;
  uint dim;
  uint capacity;
  uint valid_rows;
  uint start_ring_row;
  uint reserved0;
  uint reserved1;
  uint reserved2;
};

[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_draft_cache_reanchor_rope(
    device bfloat *cache_keys [[buffer(0)]],
    device const float2 *delta_cos_sin [[buffer(1)]],
    constant DraftCacheReanchorParams &p [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 group [[threadgroup_position_in_grid]]) {
  if (p.kv_heads == 0u || p.dim == 0u || p.capacity == 0u) {
    return;
  }
  const uint row_rel = group.y / p.kv_heads;
  if (row_rel >= p.valid_rows) {
    return;
  }
  const uint head = group.y - row_rel * p.kv_heads;
  const uint ring_row = (p.start_ring_row + row_rel) % p.capacity;
  const ulong off = (ulong(ring_row) * p.kv_heads + ulong(head)) * p.dim;
  const uint half_dim = p.dim >> 1u;
  for (uint pair = lane; pair < half_dim; pair += 32u) {
    const float left = float(cache_keys[off + pair]);
    const float right = float(cache_keys[off + half_dim + pair]);
    const float2 cs = delta_cos_sin[pair];
    cache_keys[off + pair] = bfloat(fma(-right, cs.y, left * cs.x));
    cache_keys[off + half_dim + pair] = bfloat(fma(left, cs.y, right * cs.x));
  }
}

// ============================================================================
// 64-TG-per-row Parallel Top-K (K <= 32) + 0-ULP PositionCoupledV1 Verifier
// Kernels for TargetGpuVerifier: saturates all M5 Ultra GPU cores via bfloat4
// coalesced SLC reads for both greedy (T <= 0 / top_k == 1) and stochastic
// top_k <= 32 (e.g. standard top_k = 20), with exact fallback for top_k > 32
// or unlimited_k (top_k == 0).
// ============================================================================
struct CoupledVerifyRow {
  ulong seed, position, purpose;
  uint top_k;
  float temperature, top_p;
  uint valid;
  float min_p;
  uint reserved;
};

struct CoupledVerifyGeometry {
  uint vocab, rows, max_rows, reserved;
};

struct CoupledVerifyPart {
  float value;
  uint index;
  uint invalid;
  uint reserved;
};

__attribute__((always_inline)) inline void coupled_verify_scan_thread(
    device const bfloat *row_logits, uint vocab, uint chunk, uint tid,
    bool has_upper_bound, float bound_v, uint bound_i, thread uint &out_invalid,
    thread float &v0, thread uint &i0, thread float &v1, thread uint &i1,
    thread float &v2, thread uint &i2, thread float &v3, thread uint &i3) {
  v0 = -INFINITY;
  v1 = -INFINITY;
  v2 = -INFINITY;
  v3 = -INFINITY;
  i0 = 0xffffffffu;
  i1 = 0xffffffffu;
  i2 = 0xffffffffu;
  i3 = 0xffffffffu;
  uint invalid = 0u;
  const uint vocab4 = vocab >> 2u;
  const bool aligned4 = (reinterpret_cast<ulong>(row_logits) & 7ul) == 0ul;
  const uint start_vec = chunk * 256u + tid;
  if (aligned4) {
    device const bfloat4 *row_logits4 =
        reinterpret_cast<device const bfloat4 *>(row_logits);
    for (uint vec = start_vec; vec < vocab4; vec += 64u * 256u) {
      const float4 fv = float4(row_logits4[vec]);
      const uint base = vec << 2u;
      if (!has_upper_bound) {
        invalid |= position_is_bad_logit(fv.x) | position_is_bad_logit(fv.y) |
                   position_is_bad_logit(fv.z) | position_is_bad_logit(fv.w);
      }
      if (isfinite(fv.x) &&
          (!has_upper_bound || selector_better(bound_v, bound_i, fv.x, base + 0u)))
        selector_insert_top4(fv.x, base + 0u, v0, i0, v1, i1, v2, i2, v3, i3);
      if (isfinite(fv.y) &&
          (!has_upper_bound || selector_better(bound_v, bound_i, fv.y, base + 1u)))
        selector_insert_top4(fv.y, base + 1u, v0, i0, v1, i1, v2, i2, v3, i3);
      if (isfinite(fv.z) &&
          (!has_upper_bound || selector_better(bound_v, bound_i, fv.z, base + 2u)))
        selector_insert_top4(fv.z, base + 2u, v0, i0, v1, i1, v2, i2, v3, i3);
      if (isfinite(fv.w) &&
          (!has_upper_bound || selector_better(bound_v, bound_i, fv.w, base + 3u)))
        selector_insert_top4(fv.w, base + 3u, v0, i0, v1, i1, v2, i2, v3, i3);
    }
  } else {
    for (uint vec = start_vec; vec < vocab4; vec += 64u * 256u) {
      const uint base = vec << 2u;
      const float vx = float(row_logits[base + 0u]);
      const float vy = float(row_logits[base + 1u]);
      const float vz = float(row_logits[base + 2u]);
      const float vw = float(row_logits[base + 3u]);
      if (!has_upper_bound) {
        invalid |= position_is_bad_logit(vx) | position_is_bad_logit(vy) |
                   position_is_bad_logit(vz) | position_is_bad_logit(vw);
      }
      if (isfinite(vx) &&
          (!has_upper_bound || selector_better(bound_v, bound_i, vx, base + 0u)))
        selector_insert_top4(vx, base + 0u, v0, i0, v1, i1, v2, i2, v3, i3);
      if (isfinite(vy) &&
          (!has_upper_bound || selector_better(bound_v, bound_i, vy, base + 1u)))
        selector_insert_top4(vy, base + 1u, v0, i0, v1, i1, v2, i2, v3, i3);
      if (isfinite(vz) &&
          (!has_upper_bound || selector_better(bound_v, bound_i, vz, base + 2u)))
        selector_insert_top4(vz, base + 2u, v0, i0, v1, i1, v2, i2, v3, i3);
      if (isfinite(vw) &&
          (!has_upper_bound || selector_better(bound_v, bound_i, vw, base + 3u)))
        selector_insert_top4(vw, base + 3u, v0, i0, v1, i1, v2, i2, v3, i3);
    }
  }
  if ((vocab & 3u) != 0u && (vocab4 & (64u * 256u - 1u)) == start_vec) {
    for (uint t = vocab4 << 2u; t < vocab; ++t) {
      const float v = float(row_logits[t]);
      if (!has_upper_bound)
        invalid |= position_is_bad_logit(v);
      if (isfinite(v) &&
          (!has_upper_bound || selector_better(bound_v, bound_i, v, t)))
        selector_insert_top4(v, t, v0, i0, v1, i1, v2, i2, v3, i3);
    }
  }
  out_invalid = invalid;
}

struct CoupledVerifyStage1Tg {
  float sg_v[2][8];
  uint sg_i[2][8];
  uint sg_bad[8];
};

inline void coupled_verify_stage1_impl(
    device const bfloat *logits,
    device CoupledVerifyPart *parts,
    device uint *partial_ids,
    device float *partial_scores,
    CoupledVerifyRow p,
    constant CoupledVerifyGeometry &g,
    threadgroup CoupledVerifyStage1Tg &tg_s1,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  const uint chunk = tg.x;
  const uint row = tg.y;
  if (chunk >= 64u || row >= g.rows || row >= g.max_rows)
    return;
  if (!p.valid)
    return;
  if (g.vocab == 0u) {
    if (tid == 0u)
      parts[ulong(row) * 64ul + chunk] =
          CoupledVerifyPart{-INFINITY, 0u, 0u, 0u};
    return;
  }
  const bool unlimited_k = (p.top_k == 0u);
  const uint eff_k = unlimited_k ? g.vocab : min(p.top_k, g.vocab);
  const bool greedy = (p.temperature <= 0.0f || eff_k <= 1u);
  if (!greedy && (unlimited_k || eff_k > 64u))
    return;

  device const bfloat *row_logits = logits + ulong(row) * g.vocab;
  if (greedy) {
    const bool aligned4 = ((ulong(row) * g.vocab) & 3ul) == 0ul &&
                          (reinterpret_cast<ulong>(logits) & 7ul) == 0ul;
    const uint vocab4 = g.vocab >> 2u;
    float v0 = -INFINITY;
    uint i0 = g.vocab;
    uint invalid = 0u;
    if (aligned4) {
      device const bfloat4 *row_logits4 =
          reinterpret_cast<device const bfloat4 *>(row_logits);
      for (uint vec_idx = chunk * 256u + tid; vec_idx < vocab4;
           vec_idx += 64u * 256u) {
        const float4 fv = float4(row_logits4[vec_idx]);
        const uint base = vec_idx << 2u;
        invalid |= position_is_bad_logit(fv.x) | position_is_bad_logit(fv.y) |
                   position_is_bad_logit(fv.z) | position_is_bad_logit(fv.w);
        if (selector_better(fv.x, base + 0u, v0, i0)) {
          v0 = fv.x;
          i0 = base + 0u;
        }
        if (selector_better(fv.y, base + 1u, v0, i0)) {
          v0 = fv.y;
          i0 = base + 1u;
        }
        if (selector_better(fv.z, base + 2u, v0, i0)) {
          v0 = fv.z;
          i0 = base + 2u;
        }
        if (selector_better(fv.w, base + 3u, v0, i0)) {
          v0 = fv.w;
          i0 = base + 3u;
        }
      }
      if (chunk == 0u) {
        const uint t = (vocab4 << 2u) + tid;
        if (t < g.vocab) {
          const float v = float(row_logits[t]);
          invalid |= position_is_bad_logit(v);
          if (selector_better(v, t, v0, i0)) {
            v0 = v;
            i0 = t;
          }
        }
      }
    } else {
      for (uint t = chunk * 256u + tid; t < g.vocab; t += 64u * 256u) {
        const float v = float(row_logits[t]);
        invalid |= position_is_bad_logit(v);
        if (selector_better(v, t, v0, i0)) {
          v0 = v;
          i0 = t;
        }
      }
    }
    for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
      const float ov = simd_shuffle_down(v0, offset);
      const uint oi = simd_shuffle_down(i0, offset);
      invalid |= simd_shuffle_down(invalid, offset);
      if (selector_better(ov, oi, v0, i0)) {
        v0 = ov;
        i0 = oi;
      }
    }
    if (lane == 0u) {
      tg_s1.sg_v[0][sg] = v0;
      tg_s1.sg_i[0][sg] = i0;
      tg_s1.sg_bad[sg] = invalid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      float red_v = lane < 8u ? tg_s1.sg_v[0][lane] : -INFINITY;
      uint red_i = lane < 8u ? tg_s1.sg_i[0][lane] : g.vocab;
      uint red_bad = lane < 8u ? tg_s1.sg_bad[lane] : 0u;
      for (ushort offset = 4u; offset > 0u; offset >>= 1u) {
        const float ov = simd_shuffle_down(red_v, offset);
        const uint oi = simd_shuffle_down(red_i, offset);
        red_bad |= simd_shuffle_down(red_bad, offset);
        if (selector_better(ov, oi, red_v, red_i)) {
          red_v = ov;
          red_i = oi;
        }
      }
      if (lane == 0u) {
        parts[ulong(row) * 64ul + chunk] =
            CoupledVerifyPart{red_v, red_i, red_bad, 0u};
      }
    }
    return;
  }

  float v0, v1, v2, v3;
  uint i0, i1, i2, i3;
  uint invalid = 0u;
  coupled_verify_scan_thread(row_logits, g.vocab, chunk, tid, false, 0.0f, 0u,
                             invalid, v0, i0, v1, i1, v2, i2, v3, i3);
  const ulong row_base = ulong(row) * 64ul;
  uint popped = 0u;
  uint unused_inv = 0u;

  for (uint step = 0u; step < eff_k; ++step) {
    const uint buf = step & 1u;
    float rv = v0;
    uint ri = i0;
    uint rbad = (step == 0u) ? invalid : 0u;
#pragma clang loop unroll(full)
    for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
      const float ov = simd_shuffle_down(rv, offset);
      const uint oi = simd_shuffle_down(ri, offset);
      if (step == 0u)
        rbad |= simd_shuffle_down(rbad, offset);
      if (selector_better(ov, oi, rv, ri)) {
        rv = ov;
        ri = oi;
      }
    }
    if (lane == 0u) {
      tg_s1.sg_v[buf][sg] = rv;
      tg_s1.sg_i[buf][sg] = ri;
      if (step == 0u)
        tg_s1.sg_bad[sg] = rbad;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float red_v = (lane < 8u) ? tg_s1.sg_v[buf][lane] : -INFINITY;
    uint red_i = (lane < 8u) ? tg_s1.sg_i[buf][lane] : 0xffffffffu;
    uint red_bad = (step == 0u && lane < 8u) ? tg_s1.sg_bad[lane] : 0u;
#pragma clang loop unroll(full)
    for (ushort offset = 4u; offset > 0u; offset >>= 1u) {
      const float ov = simd_shuffle_down(red_v, offset);
      const uint oi = simd_shuffle_down(red_i, offset);
      if (step == 0u)
        red_bad |= simd_shuffle_down(red_bad, offset);
      if (selector_better(ov, oi, red_v, red_i)) {
        red_v = ov;
        red_i = oi;
      }
    }
    const float win_v = simd_broadcast(red_v, 0u);
    const uint win_i = simd_broadcast(red_i, 0u);
    const uint chunk_bad = (step == 0u) ? simd_broadcast(red_bad, 0u) : 0u;

    if (tid == 0u) {
      if (step == 0u) {
        parts[ulong(row) * 64ul + chunk] =
            CoupledVerifyPart{win_v, win_i, chunk_bad, 0u};
      }
      const ulong out_idx = (row_base + step) * 64ul + chunk;
      partial_ids[out_idx] = win_i;
      partial_scores[out_idx] = win_v;
    }
    if (chunk_bad != 0u || win_i == 0xffffffffu) {
      if (tid == 0u) {
        for (uint s = step + 1u; s < eff_k; ++s) {
          const ulong out_idx = (row_base + s) * 64ul + chunk;
          partial_ids[out_idx] = 0xffffffffu;
          partial_scores[out_idx] = -INFINITY;
        }
      }
      break;
    }
    if (((win_i >> 2u) & 255u) == tid) {
      ++popped;
      if (popped < 4u) {
        v0 = v1;
        i0 = i1;
        v1 = v2;
        i1 = i2;
        v2 = v3;
        i2 = i3;
        v3 = -INFINITY;
        i3 = 0xffffffffu;
      } else if (step + 1u < eff_k) {
        coupled_verify_scan_thread(row_logits, g.vocab, chunk, tid, true, win_v,
                                   win_i, unused_inv, v0, i0, v1, i1, v2, i2,
                                   v3, i3);
        popped = 0u;
      }
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_coupled_verify_stage1(
    device const bfloat *logits [[buffer(0)]],
    device CoupledVerifyPart *parts [[buffer(1)]],
    device uint *partial_ids [[buffer(2)]],
    device float *partial_scores [[buffer(3)]],
    constant CoupledVerifyRow *options [[buffer(4)]],
    constant CoupledVerifyGeometry &g [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  if (tg.x >= 64u || row >= g.rows || row >= g.max_rows)
    return;
  threadgroup CoupledVerifyStage1Tg tg_s1;
  coupled_verify_stage1_impl(logits, parts, partial_ids, partial_scores,
                             options[row], g, tg_s1, tid, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_coupled_verify_stage1_dev(
    device const bfloat *logits [[buffer(0)]],
    device CoupledVerifyPart *parts [[buffer(1)]],
    device uint *partial_ids [[buffer(2)]],
    device float *partial_scores [[buffer(3)]],
    device const CoupledVerifyRow *options [[buffer(4)]],
    constant CoupledVerifyGeometry &g [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  if (tg.x >= 64u || row >= g.rows || row >= g.max_rows)
    return;
  threadgroup CoupledVerifyStage1Tg tg_s1;
  coupled_verify_stage1_impl(logits, parts, partial_ids, partial_scores,
                             options[row], g, tg_s1, tid, lane, sg, tg);
}

inline void coupled_verify_reduce_argmax_256(
    float cur_v, uint cur_i, uint vocab, uint lane, uint sg,
    threadgroup float *sg_max, threadgroup uint *sg_idx,
    threadgroup float *out_val, threadgroup uint *out_idx) {
  for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
    const float ov = simd_shuffle_down(cur_v, offset);
    const uint oi = simd_shuffle_down(cur_i, offset);
    if (selector_better(ov, oi, cur_v, cur_i)) {
      cur_v = ov;
      cur_i = oi;
    }
  }
  if (lane == 0u) {
    sg_max[sg] = cur_v;
    sg_idx[sg] = cur_i;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float red_v = lane < 8u ? sg_max[lane] : -INFINITY;
    uint red_i = lane < 8u ? sg_idx[lane] : vocab;
    for (ushort offset = 4u; offset > 0u; offset >>= 1u) {
      const float ov = simd_shuffle_down(red_v, offset);
      const uint oi = simd_shuffle_down(red_i, offset);
      if (selector_better(ov, oi, red_v, red_i)) {
        red_v = ov;
        red_i = oi;
      }
    }
    if (lane == 0u) {
      *out_val = red_v;
      *out_idx = red_i;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void coupled_verify_finalize_sample(
    uint row, uint extracted_k, bool exhausted_finite, bool unlimited_k,
    float full_vocab_z, threadgroup const float *values,
    threadgroup const uint *ids, threadgroup float *prob, CoupledVerifyRow p,
    uint vocab, device uint2 *result, device uint *compact_ids,
    device float *compact_scores) {
  float sub_total = 0.0f;
  const float max_val = values[0];
  for (uint i = 0u; i < extracted_k; ++i) {
    const uint id_i = ids[i];
    const float val_i = values[i];
    compact_ids[ulong(row) * 256ul + i] = id_i;
    compact_scores[ulong(row) * 256ul + i] = val_i;
    prob[i] = exp((val_i - max_val) / p.temperature);
    sub_total += prob[i];
  }
  const float denom = unlimited_k ? full_vocab_z : sub_total;
  if (!(denom > 0.0f) || !isfinite(denom)) {
    result[row] = uint2(0u, 2u);
    return;
  }
  uint retained = extracted_k, flag = 0u;
  bool top_p_closed = !(p.top_p < 1.0f);
  if (p.top_p < 1.0f) {
    float cumulative = 0.0f;
    for (uint i = 0u; i < extracted_k; ++i) {
      cumulative += prob[i] / denom;
      if (fabs(cumulative - p.top_p) < 2e-4f)
        flag |= 1u;
      if (cumulative >= p.top_p) {
        retained = i + 1u;
        top_p_closed = true;
        break;
      }
    }
  }
  bool min_p_closed = false;
  if (p.min_p > 0.0f) {
    uint min_p_keep = 1u;
    for (uint i = 1u; i < retained; ++i) {
      if (fabs(prob[i] - p.min_p) < 2e-4f)
        flag |= 1u;
      if (prob[i] >= p.min_p) {
        min_p_keep = i + 1u;
      } else {
        min_p_closed = true;
        break;
      }
    }
    if (retained == 1u && extracted_k > 1u &&
        fabs(prob[1] - p.min_p) < 2e-4f) {
      flag |= 1u;
    }
    retained = min(retained, min_p_keep);
  }
  if ((p.reserved & 1u) != 0u) {
    const bool closed_in_256 =
        !unlimited_k || exhausted_finite || vocab <= 256u ||
        (p.top_p < 1.0f && top_p_closed) || min_p_closed;
    if (!closed_in_256) {
      result[row] = uint2(0u, 4u);
      return;
    }
    float kept_z = 0.0f;
    for (uint i = 0u; i < retained; ++i)
      kept_z += prob[i];
    if (!(kept_z > 0.0f) || !isfinite(kept_z)) {
      result[row] = uint2(0u, 2u);
      return;
    }
    const float inv_kept_z = 1.0f / kept_z;
    for (uint i = 0u; i < retained; ++i)
      compact_scores[ulong(row) * 256ul + i] = prob[i] * inv_kept_z;
    result[row] = uint2(retained, 0u);
    return;
  }
  if (unlimited_k && extracted_k == 256u && vocab > 256u &&
      !exhausted_finite && !top_p_closed && !min_p_closed) {
    flag |= 4u;
  }
  float score = -INFINITY, runner = -INFINITY;
  uint selected = ids[0];
  for (uint i = 0u; i < retained; ++i) {
    const uint id_i = ids[i];
    const float v = (values[i] - max_val) / p.temperature +
                    position_gumbel(p.seed, p.position, id_i, p.purpose);
    if (v > score || (v == score && id_i < selected)) {
      runner = score;
      score = v;
      selected = id_i;
    } else {
      runner = max(runner, v);
    }
  }
  if (retained > 1u && score - runner < 2e-4f)
    flag |= 1u;
  if (unlimited_k && (flag & 1u) != 0u)
    flag = 4u;
  const uint status = (flag == 1u) ? (1u | (extracted_k << 8u)) : flag;
  result[row] = uint2(selected, status);
}

struct CoupledVerifyStage2Tg {
  float sg_max[8];
  uint sg_idx[8];
  uint sg_bad[8];
  float values[256];
  uint ids[256];
  float prob[256];
  float sg_v2[2][2];
  uint sg_i2[2][2];
  uint shared_bad[1];
};

inline void coupled_verify_stage2_impl(
    device const bfloat *logits,
    device const CoupledVerifyPart *parts,
    device const uint *partial_ids,
    device const float *partial_scores,
    device uint2 *result,
    device uint *compact_ids,
    device float *compact_scores,
    CoupledVerifyRow p,
    constant CoupledVerifyGeometry &g,
    threadgroup CoupledVerifyStage2Tg &tg_s2,
    uint row,
    uint tid,
    uint lane,
    uint sg_id) {
  if (!p.valid) {
    if (tid == 0u)
      result[row] = uint2(0u, 0u);
    return;
  }
  if (g.vocab == 0u) {
    if (tid == 0u)
      result[row] = uint2(0u, 2u);
    return;
  }

  const bool unlimited_k = (p.top_k == 0u);
  const uint eff_k = unlimited_k ? g.vocab : min(p.top_k, g.vocab);
  const uint top_k = min(eff_k, 256u);
  const bool greedy = (p.temperature <= 0.0f || eff_k <= 1u);

  if (greedy) {
    float cur_v = -INFINITY;
    uint cur_i = g.vocab;
    uint cur_bad = 0u;
    if (tid < 64u) {
      const CoupledVerifyPart pt = parts[ulong(row) * 64ul + tid];
      cur_v = pt.value;
      cur_i = pt.index;
      cur_bad = pt.invalid;
    }
    if (sg_id < 2u) {
      for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
        const float ov = simd_shuffle_down(cur_v, offset);
        const uint oi = simd_shuffle_down(cur_i, offset);
        cur_bad |= simd_shuffle_down(cur_bad, offset);
        if (selector_better(ov, oi, cur_v, cur_i)) {
          cur_v = ov;
          cur_i = oi;
        }
      }
      if (lane == 0u) {
        tg_s2.sg_max[sg_id] = cur_v;
        tg_s2.sg_idx[sg_id] = cur_i;
        tg_s2.sg_bad[sg_id] = cur_bad;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float win_v = tg_s2.sg_max[0];
      uint win_i = tg_s2.sg_idx[0];
      if (selector_better(tg_s2.sg_max[1], tg_s2.sg_idx[1], win_v, win_i)) {
        win_v = tg_s2.sg_max[1];
        win_i = tg_s2.sg_idx[1];
      }
      const uint win_bad = tg_s2.sg_bad[0] | tg_s2.sg_bad[1];
      const bool bad =
          (win_bad != 0u) || (win_i >= g.vocab) || !isfinite(win_v);
      const bool rej_mode = (p.reserved & 1u) != 0u;
      if (!bad && (p.temperature > 0.0f || rej_mode)) {
        compact_ids[ulong(row) * 256ul] = win_i;
        compact_scores[ulong(row) * 256ul] = rej_mode ? 1.0f : win_v;
      }
      result[row] =
          bad ? uint2(0u, 2u) : uint2(rej_mode ? 1u : win_i, 0u);
    }
    return;
  }

  if (!unlimited_k && eff_k <= 64u) {
    uint my_bad = (tid < 64u) ? parts[ulong(row) * 64ul + tid].invalid : 0u;
    if (sg_id < 2u) {
      for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
        my_bad |= simd_shuffle_down(my_bad, offset);
      }
      if (lane == 0u)
        tg_s2.sg_bad[sg_id] = my_bad;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tg_s2.sg_bad[0] | tg_s2.sg_bad[1]) != 0u) {
      if (tid == 0u)
        result[row] = uint2(0u, 2u);
      return;
    }

    const ulong row_base = ulong(row) * 64ul;
    uint cursor = 0u;
    uint cur_i =
        (tid < 64u) ? partial_ids[row_base * 64ul + tid] : 0xffffffffu;
    float cur_v =
        (tid < 64u) ? partial_scores[row_base * 64ul + tid] : -INFINITY;
    uint extracted_k = eff_k;
    float max_v0 = -INFINITY;
    bool exhausted_finite = false;

    for (uint step = 0u; step < eff_k; ++step) {
      const uint buf = step & 1u;
      if (sg_id < 2u) {
        float rv = cur_v;
        uint ri = cur_i;
#pragma clang loop unroll(full)
        for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
          const float ov = simd_shuffle_down(rv, offset);
          const uint oi = simd_shuffle_down(ri, offset);
          if (selector_better(ov, oi, rv, ri)) {
            rv = ov;
            ri = oi;
          }
        }
        if (lane == 0u) {
          tg_s2.sg_v2[buf][sg_id] = rv;
          tg_s2.sg_i2[buf][sg_id] = ri;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      float win_v = tg_s2.sg_v2[buf][0];
      uint win_i = tg_s2.sg_i2[buf][0];
      if (selector_better(tg_s2.sg_v2[buf][1], tg_s2.sg_i2[buf][1], win_v,
                          win_i)) {
        win_v = tg_s2.sg_v2[buf][1];
        win_i = tg_s2.sg_i2[buf][1];
      }
      if (win_i >= g.vocab || !isfinite(win_v)) {
        extracted_k = step;
        exhausted_finite = true;
        break;
      }
      if (step == 0u) {
        max_v0 = win_v;
      } else if (p.top_p >= 1.0f && p.min_p > 0.0f &&
                 exp((win_v - max_v0) / p.temperature) < p.min_p - 2e-4f) {
        extracted_k = step;
        break;
      }
      if (tid == 0u) {
        tg_s2.values[step] = win_v;
        tg_s2.ids[step] = win_i;
      }
      if (tid < 64u && cur_i == win_i) {
        ++cursor;
        if (cursor < eff_k) {
          const ulong idx = (row_base + cursor) * 64ul + tid;
          cur_i = partial_ids[idx];
          cur_v = partial_scores[idx];
        } else {
          cur_i = 0xffffffffu;
          cur_v = -INFINITY;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0u)
      return;
    if (extracted_k == 0u || tg_s2.ids[0] >= g.vocab ||
        !isfinite(tg_s2.values[0])) {
      result[row] = uint2(0u, 2u);
      return;
    }
    coupled_verify_finalize_sample(row, extracted_k, exhausted_finite, false,
                                   0.0f, tg_s2.values, tg_s2.ids, tg_s2.prob, p,
                                   g.vocab, result, compact_ids, compact_scores);
    return;
  }

  // Fallback for unlimited_k (top_k == 0) or top_k > 64: exact 256-thread scan.
  device const bfloat *row_logits = logits + ulong(row) * g.vocab;
  float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY;
  uint i0 = g.vocab, i1 = g.vocab, i2 = g.vocab, i3 = g.vocab;
  uint invalid = 0u;
  for (uint t = tid; t < g.vocab; t += 256u) {
    const float v = float(row_logits[t]);
    invalid |= position_is_bad_logit(v);
    if (selector_better(v, t, v3, i3)) {
      selector_insert_top4(v, t, v0, i0, v1, i1, v2, i2, v3, i3);
    }
  }

  float cur_v = v0;
  uint cur_i = i0;
  uint cur_bad = invalid;
  for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
    const float ov = simd_shuffle_down(cur_v, offset);
    const uint oi = simd_shuffle_down(cur_i, offset);
    cur_bad |= simd_shuffle_down(cur_bad, offset);
    if (selector_better(ov, oi, cur_v, cur_i)) {
      cur_v = ov;
      cur_i = oi;
    }
  }
  if (lane == 0u) {
    tg_s2.sg_max[sg_id] = cur_v;
    tg_s2.sg_idx[sg_id] = cur_i;
    tg_s2.sg_bad[sg_id] = cur_bad;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg_id == 0u) {
    float red_v = lane < 8u ? tg_s2.sg_max[lane] : -INFINITY;
    uint red_i = lane < 8u ? tg_s2.sg_idx[lane] : g.vocab;
    uint red_bad = lane < 8u ? tg_s2.sg_bad[lane] : 0u;
    for (ushort offset = 4u; offset > 0u; offset >>= 1u) {
      const float ov = simd_shuffle_down(red_v, offset);
      const uint oi = simd_shuffle_down(red_i, offset);
      red_bad |= simd_shuffle_down(red_bad, offset);
      if (selector_better(ov, oi, red_v, red_i)) {
        red_v = ov;
        red_i = oi;
      }
    }
    if (lane == 0u) {
      tg_s2.values[0] = red_v;
      tg_s2.ids[0] = red_i;
      tg_s2.shared_bad[0] = red_bad;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_s2.shared_bad[0] || tg_s2.ids[0] >= g.vocab ||
      !isfinite(tg_s2.values[0])) {
    if (tid == 0u)
      result[row] = uint2(0u, 2u);
    return;
  }

  float full_vocab_z = 0.0f;
  if (unlimited_k) {
    const float max_v0 = tg_s2.values[0];
    float local_z = 0.0f;
    for (uint t = tid; t < g.vocab; t += 256u) {
      const float v = float(row_logits[t]);
      if (isfinite(v))
        local_z += exp((v - max_v0) / p.temperature);
    }
    local_z = simd_sum(local_z);
    if (lane == 0u)
      tg_s2.sg_max[sg_id] = local_z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    full_vocab_z = tg_s2.sg_max[0] + tg_s2.sg_max[1] + tg_s2.sg_max[2] +
                   tg_s2.sg_max[3] + tg_s2.sg_max[4] + tg_s2.sg_max[5] +
                   tg_s2.sg_max[6] + tg_s2.sg_max[7];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  uint popped = 0u;
  {
    const uint win_i = tg_s2.ids[0];
    if (win_i < g.vocab && (win_i & 255u) == tid) {
      popped = 1u;
      v0 = v1;
      i0 = i1;
      v1 = v2;
      i1 = i2;
      v2 = v3;
      i2 = i3;
      v3 = -INFINITY;
      i3 = g.vocab;
    }
  }
  uint extracted_k = top_k;
  float running_z = 1.0f;
  bool exhausted_finite = false;
  for (uint step = 1u; step < top_k; ++step) {
    coupled_verify_reduce_argmax_256(v0, i0, g.vocab, lane, sg_id, tg_s2.sg_max,
                                     tg_s2.sg_idx, &tg_s2.values[step],
                                     &tg_s2.ids[step]);
    const float win_v = tg_s2.values[step];
    const uint win_i = tg_s2.ids[step];
    if (win_i >= g.vocab || !isfinite(win_v)) {
      extracted_k = step;
      exhausted_finite = true;
      break;
    }
    const float rel_p = exp((win_v - tg_s2.values[0]) / p.temperature);
    if ((unlimited_k || p.top_p >= 1.0f) && p.min_p > 0.0f &&
        rel_p < p.min_p - 2e-4f) {
      extracted_k = step;
      break;
    }
    if (unlimited_k && p.top_p > 0.0f && p.top_p < 1.0f &&
        full_vocab_z > 0.0f && (running_z / full_vocab_z) >= p.top_p + 2e-4f) {
      extracted_k = step;
      break;
    }
    running_z += rel_p;
    if (win_i < g.vocab && (win_i & 255u) == tid) {
      ++popped;
      if (popped < 4u) {
        v0 = v1;
        i0 = i1;
        v1 = v2;
        i1 = i2;
        v2 = v3;
        i2 = i3;
        v3 = -INFINITY;
        i3 = g.vocab;
      } else if (step + 1u < top_k) {
        v0 = -INFINITY;
        v1 = -INFINITY;
        v2 = -INFINITY;
        v3 = -INFINITY;
        i0 = g.vocab;
        i1 = g.vocab;
        i2 = g.vocab;
        i3 = g.vocab;
        for (uint t = tid; t < g.vocab; t += 256u) {
          const float v = float(row_logits[t]);
          if (!selector_better(win_v, win_i, v, t))
            continue;
          selector_insert_top4(v, t, v0, i0, v1, i1, v2, i2, v3, i3);
        }
        popped = 0u;
      }
    }
  }
  if (tid != 0u)
    return;
  coupled_verify_finalize_sample(row, extracted_k, exhausted_finite,
                                 unlimited_k, full_vocab_z, tg_s2.values,
                                 tg_s2.ids, tg_s2.prob, p, g.vocab, result,
                                 compact_ids, compact_scores);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_coupled_verify_stage2(
    device const bfloat *logits [[buffer(0)]],
    device const CoupledVerifyPart *parts [[buffer(1)]],
    device const uint *partial_ids [[buffer(2)]],
    device const float *partial_scores [[buffer(3)]],
    device uint2 *result [[buffer(4)]],
    device uint *compact_ids [[buffer(5)]],
    device float *compact_scores [[buffer(6)]],
    constant CoupledVerifyRow *options [[buffer(7)]],
    constant CoupledVerifyGeometry &g [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  if (row >= g.rows || row >= g.max_rows)
    return;
  threadgroup CoupledVerifyStage2Tg tg_s2;
  coupled_verify_stage2_impl(logits, parts, partial_ids, partial_scores, result,
                             compact_ids, compact_scores, options[row], g,
                             tg_s2, row, tid, lane, sg_id);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_coupled_verify_stage2_dev(
    device const bfloat *logits [[buffer(0)]],
    device const CoupledVerifyPart *parts [[buffer(1)]],
    device const uint *partial_ids [[buffer(2)]],
    device const float *partial_scores [[buffer(3)]],
    device uint2 *result [[buffer(4)]],
    device uint *compact_ids [[buffer(5)]],
    device float *compact_scores [[buffer(6)]],
    device const CoupledVerifyRow *options [[buffer(7)]],
    constant CoupledVerifyGeometry &g [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  if (row >= g.rows || row >= g.max_rows)
    return;
  threadgroup CoupledVerifyStage2Tg tg_s2;
  coupled_verify_stage2_impl(logits, parts, partial_ids, partial_scores, result,
                             compact_ids, compact_scores, options[row], g,
                             tg_s2, row, tid, lane, sg_id);
}

struct CoupledVerifySelectParams {
  uint width;
  uint vocab;
  uint proposal_k;
  uint pad;
};

[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_coupled_verify_select(
    device const uint2 *sampled [[buffer(0)]],
    device const uint *proposed [[buffer(1)]],
    device const uint *compact_ids [[buffer(2)]],
    device const float *compact_scores [[buffer(3)]],
    device const uint *proposal_ids [[buffer(4)]],
    device const float *proposal_q [[buffer(5)]],
    device uint *licensed [[buffer(6)]],
    device uint4 *meta [[buffer(7)]],
    constant CoupledVerifyRow *options [[buffer(8)]],
    constant CoupledVerifySelectParams &sp [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float res_buf[256];

  if (sp.width == 0u) {
    if (lane == 0u)
      meta[0] = uint4(0u, 0u, 0u, 0u);
    return;
  }
  uint flags = 0u;
  for (uint r = 0u; r < sp.width; ++r)
    flags |= sampled[r].y;
  if (flags != 0u) {
    if (lane == 0u)
      meta[0] = uint4(0u, 0u, 0u, flags);
    return;
  }

  if ((options[0].reserved & 1u) == 0u) {
    if (lane != 0u)
      return;
    uint accepted = 0u;
    for (uint r = 0u; r + 1u < sp.width; ++r) {
      licensed[r] = sampled[r].x;
      if (proposed[r] != sampled[r].x) {
        meta[0] = uint4(r + 1u, accepted, 1u, 0u);
        return;
      }
      ++accepted;
    }
    licensed[sp.width - 1u] = sampled[sp.width - 1u].x;
    meta[0] = uint4(sp.width, accepted, 0u, 0u);
    return;
  }

  // Option A: Provably distribution-lossless stochastic rejection sampling:
  // accept x ~ q_draft with probability min(1, p_target(x) / q_draft(x)),
  // otherwise sample correction token from normalized (p_target - q_draft)_+.
  constexpr ulong kRejectPurpose = 0x52454a31554e4946ul; // "REJ1UNIF"
  const uint q_cap = min(sp.proposal_k, 32u);
  uint accepted = 0u;

  for (uint r = 0u; r + 1u < sp.width; ++r) {
    const uint x = proposed[r];
    const uint retained = min(sampled[r].x, 256u);
    if (retained == 0u) {
      if (lane == 0u)
        meta[0] = uint4(0u, 0u, 0u, 2u);
      return;
    }
    device const uint *p_ids = compact_ids + ulong(r) * 256ul;
    device const float *p_probs = compact_scores + ulong(r) * 256ul;
    device const uint *q_ids = proposal_ids + ulong(r) * 32ul;
    device const float *q_probs = proposal_q + ulong(r) * 32ul;

    const uint lane_qid = (lane < q_cap) ? q_ids[lane] : 0xffffffffu;
    const float lane_qp = (lane < q_cap) ? q_probs[lane] : 0.0f;

    const float q_x = simd_sum((lane_qid == x) ? lane_qp : 0.0f);
    float my_px = 0.0f;
    for (uint i = lane; i < retained; i += 32u) {
      if (p_ids[i] == x)
        my_px += p_probs[i];
    }
    const float p_x = simd_sum(my_px);

    const CoupledVerifyRow row_opt = options[r];
    const float u_acc = position_uniform(
        row_opt.seed, row_opt.position, 0xACCE9701u, kRejectPurpose);
    const bool accept =
        (q_x > 0.0f) ? (p_x >= q_x || (u_acc * q_x < p_x)) : (p_x >= 1.0f);
    if (accept) {
      if (lane == 0u)
        licensed[r] = x;
      ++accepted;
      continue;
    }

    float local_res_sum = 0.0f;
    for (uint base = 0u; base < retained; base += 32u) {
      const uint idx = base + lane;
      const uint vid = (idx < retained) ? p_ids[idx] : 0xffffffffu;
      const float p_i = (idx < retained) ? p_probs[idx] : 0.0f;
      float q_i = 0.0f;
      for (uint c = 0u; c < q_cap; ++c) {
        const uint cid = simd_broadcast(lane_qid, ushort(c));
        const float cp = simd_broadcast(lane_qp, ushort(c));
        if (vid == cid)
          q_i += cp;
      }
      const float res_i = (idx < retained) ? max(0.0f, p_i - q_i) : 0.0f;
      if (idx < retained)
        res_buf[idx] = res_i;
      local_res_sum += res_i;
    }
    const float res_total = simd_sum(local_res_sum);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0u) {
      uint corr_tok = p_ids[0];
      if (res_total > 1e-12f && isfinite(res_total)) {
        const float u_res = position_uniform(
            row_opt.seed, row_opt.position, 0xC022EC71u, kRejectPurpose);
        const float thresh = u_res * res_total;
        float cum = 0.0f;
        uint last_pos = 0u;
        bool picked = false;
        for (uint i = 0u; i < retained; ++i) {
          const float w = res_buf[i];
          if (w > 0.0f) {
            last_pos = i;
            cum += w;
            if (thresh < cum) {
              corr_tok = p_ids[i];
              picked = true;
              break;
            }
          }
        }
        if (!picked)
          corr_tok = p_ids[last_pos];
      }
      licensed[r] = corr_tok;
      meta[0] = uint4(r + 1u, accepted, 1u, 0u);
    }
    return;
  }

  if (lane == 0u) {
    const uint brow = sp.width - 1u;
    const uint retained = min(sampled[brow].x, 256u);
    if (retained == 0u) {
      meta[0] = uint4(0u, 0u, 0u, 2u);
      return;
    }
    device const uint *p_ids = compact_ids + ulong(brow) * 256ul;
    device const float *p_probs = compact_scores + ulong(brow) * 256ul;
    const CoupledVerifyRow bopt = options[brow];
    const float u_bon = position_uniform(
        bopt.seed, bopt.position, 0xB0A05EEDu, kRejectPurpose);
    float cum = 0.0f;
    uint bonus_tok = p_ids[retained - 1u];
    for (uint i = 0u; i < retained; ++i) {
      cum += p_probs[i];
      if (u_bon < cum) {
        bonus_tok = p_ids[i];
        break;
      }
    }
    licensed[brow] = bonus_tok;
    meta[0] = uint4(sp.width, accepted, 0u, 0u);
  }
}

// ============================================================================
// [MODEL:Muse-Glimmer-1.5-30B] Stage 5.6 (Step 3): Lossless B=4 x 4-node
// concurrent micro-tree (dynamic 1-2-1 vs 1-1-1-1 per slot inside M=16 tile).
// ============================================================================
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_coupled_verify_select_microtree4(
    device const uint2 *sampled [[buffer(0)]],
    device const uint *proposed [[buffer(1)]],
    device const uint *compact_ids [[buffer(2)]],
    device const float *compact_scores [[buffer(3)]],
    device const uint *proposal_ids [[buffer(4)]],
    device const float *proposal_q [[buffer(5)]],
    device uint *licensed [[buffer(6)]],
    device uint4 *meta [[buffer(7)]],
    device const uint4 *slot_tree_meta [[buffer(8)]],
    device uint *accepted_path [[buffer(9)]],
    constant CoupledVerifyRow *options [[buffer(10)]],
    constant CoupledVerifySelectParams &sp [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint tg_ids[256];
  threadgroup float tg_p[256];
  threadgroup uint tg_ctrl[4];

  if (sp.width == 0u) {
    if (lane == 0u)
      meta[0] = uint4(0u, 0u, 0u, 0u);
    return;
  }
  uint flags = 0u;
  for (uint r = 0u; r < sp.width; ++r)
    flags |= sampled[r].y;
  if (flags != 0u) {
    if (lane == 0u)
      meta[0] = uint4(0u, 0u, 0u, flags);
    return;
  }

  const uint slot_idx = sp.pad & 7u;
  const bool is_121 =
      (sp.width == 4u) && (slot_tree_meta[slot_idx].x == 1u) &&
      ((options[0].reserved & 1u) != 0u);
  constexpr ulong kRejectPurpose = 0x52454a31554e4946ul; // "REJ1UNIF"
  const uint q_cap = min(sp.proposal_k, 32u);

  if (!is_121) {
    if ((options[0].reserved & 1u) == 0u) {
      if (lane != 0u)
        return;
      uint accepted = 0u;
      for (uint r = 0u; r + 1u < sp.width; ++r) {
        accepted_path[r] = r;
        licensed[r] = sampled[r].x;
        if (proposed[r] != sampled[r].x) {
          meta[0] = uint4(r + 1u, accepted, 1u, 0u);
          return;
        }
        ++accepted;
      }
      accepted_path[sp.width - 1u] = sp.width - 1u;
      licensed[sp.width - 1u] = sampled[sp.width - 1u].x;
      meta[0] = uint4(sp.width, accepted, 0u, 0u);
      return;
    }

    uint accepted = 0u;
    for (uint r = 0u; r + 1u < sp.width; ++r) {
      if (lane == 0u)
        accepted_path[r] = r;
      const uint x = proposed[r];
      const uint retained = min(sampled[r].x, 256u);
      if (retained == 0u) {
        if (lane == 0u)
          meta[0] = uint4(0u, 0u, 0u, 2u);
        return;
      }
      device const uint *p_ids = compact_ids + ulong(r) * 256ul;
      device const float *p_probs = compact_scores + ulong(r) * 256ul;
      device const uint *q_ids = proposal_ids + ulong(r) * 32ul;
      device const float *q_probs = proposal_q + ulong(r) * 32ul;

      const uint lane_qid = (lane < q_cap) ? q_ids[lane] : 0xffffffffu;
      const float lane_qp = (lane < q_cap) ? q_probs[lane] : 0.0f;
      const float q_x = simd_sum((lane_qid == x) ? lane_qp : 0.0f);
      float my_px = 0.0f;
      for (uint i = lane; i < retained; i += 32u) {
        if (p_ids[i] == x)
          my_px += p_probs[i];
      }
      const float p_x = simd_sum(my_px);

      const CoupledVerifyRow row_opt = options[r];
      const float u_acc = position_uniform(
          row_opt.seed, row_opt.position, 0xACCE9701u, kRejectPurpose);
      const bool accept =
          (q_x > 0.0f) ? (p_x >= q_x || (u_acc * q_x < p_x)) : (p_x >= 1.0f);
      if (accept) {
        if (lane == 0u)
          licensed[r] = x;
        ++accepted;
        continue;
      }

      float local_res_sum = 0.0f;
      for (uint base = 0u; base < retained; base += 32u) {
        const uint idx = base + lane;
        const uint vid = (idx < retained) ? p_ids[idx] : 0xffffffffu;
        const float p_i = (idx < retained) ? p_probs[idx] : 0.0f;
        float q_i = 0.0f;
        for (uint c = 0u; c < q_cap; ++c) {
          const uint cid = simd_broadcast(lane_qid, ushort(c));
          const float cp = simd_broadcast(lane_qp, ushort(c));
          if (vid == cid)
            q_i += cp;
        }
        const float res_i = (idx < retained) ? max(0.0f, p_i - q_i) : 0.0f;
        if (idx < retained)
          tg_p[idx] = res_i;
        local_res_sum += res_i;
      }
      const float res_total = simd_sum(local_res_sum);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (lane == 0u) {
        uint corr_tok = p_ids[0];
        if (res_total > 1e-12f && isfinite(res_total)) {
          const float u_res = position_uniform(
              row_opt.seed, row_opt.position, 0xC022EC71u, kRejectPurpose);
          const float thresh = u_res * res_total;
          float cum = 0.0f;
          uint last_pos = 0u;
          bool picked = false;
          for (uint i = 0u; i < retained; ++i) {
            const float w = tg_p[i];
            if (w > 0.0f) {
              last_pos = i;
              cum += w;
              if (thresh < cum) {
                corr_tok = p_ids[i];
                picked = true;
                break;
              }
            }
          }
          if (!picked)
            corr_tok = p_ids[last_pos];
        }
        licensed[r] = corr_tok;
        meta[0] = uint4(r + 1u, accepted, 1u, 0u);
      }
      return;
    }

    if (lane == 0u) {
      const uint brow = sp.width - 1u;
      accepted_path[brow] = brow;
      const uint retained = min(sampled[brow].x, 256u);
      if (retained == 0u) {
        meta[0] = uint4(0u, 0u, 0u, 2u);
        return;
      }
      device const uint *p_ids = compact_ids + ulong(brow) * 256ul;
      device const float *p_probs = compact_scores + ulong(brow) * 256ul;
      const CoupledVerifyRow bopt = options[brow];
      const float u_bon = position_uniform(
          bopt.seed, bopt.position, 0xB0A05EEDu, kRejectPurpose);
      float cum = 0.0f;
      uint bonus_tok = p_ids[retained - 1u];
      for (uint i = 0u; i < retained; ++i) {
        cum += p_probs[i];
        if (u_bon < cum) {
          bonus_tok = p_ids[i];
          break;
        }
      }
      licensed[brow] = bonus_tok;
      meta[0] = uint4(sp.width, accepted, 0u, 0u);
    }
    return;
  }

  // ---- Lossless SpecInfer 1-2-1 micro-tree: rows [0=anchor, 1=c0, 2=c1, 3=c00] ----
  const uint ret0 = min(sampled[0].x, 256u);
  if (ret0 == 0u) {
    if (lane == 0u)
      meta[0] = uint4(0u, 0u, 0u, 2u);
    return;
  }
  for (uint i = lane; i < ret0; i += 32u) {
    tg_ids[i] = compact_ids[i];
    tg_p[i] = compact_scores[i];
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  const uint c0 = proposed[0];
  const uint c1 = proposed[1];
  const uint c00 = proposed[2];
  const uint qid0 = (lane < q_cap) ? proposal_ids[lane] : 0xffffffffu;
  const float qp0 = (lane < q_cap) ? proposal_q[lane] : 0.0f;
  const float q0_total = simd_sum((qid0 < sp.vocab) ? qp0 : 0.0f);
  const float inv_q0_tot = (q0_total > 1e-12f) ? (1.0f / q0_total) : 0.0f;
  const float q0_c0 = simd_sum((qid0 == c0) ? qp0 : 0.0f) * inv_q0_tot;
  float p0_c0_part = 0.0f;
  for (uint i = lane; i < ret0; i += 32u) {
    if (tg_ids[i] == c0)
      p0_c0_part += tg_p[i];
  }
  const float p0_c0 = simd_sum(p0_c0_part);

  const CoupledVerifyRow opt0 = options[0];
  if (lane == 0u) {
    accepted_path[0] = 0u;
    const float u0 = position_uniform(
        opt0.seed, opt0.position, 0xACCE9701u, kRejectPurpose);
    const bool acc0 =
        (q0_c0 > 0.0f) ? (p0_c0 >= q0_c0 || (u0 * q0_c0 < p0_c0)) : (p0_c0 >= 1.0f);
    if (acc0) {
      licensed[0] = c0;
      accepted_path[1] = 1u;
      tg_ctrl[0] = 1u;
    } else {
      tg_ctrl[0] = 0u;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  if (tg_ctrl[0] == 0u) {
    // Residual #1: p1(x) = normalize(max(0, p0(x) - q0_norm(x)))
    float sum_p1 = 0.0f;
    for (uint i = lane; i < ret0; i += 32u) {
      const uint vid = tg_ids[i];
      float q_i = 0.0f;
      for (uint j = 0u; j < q_cap; ++j) {
        const uint cid = simd_broadcast(qid0, ushort(j));
        const float cp = simd_broadcast(qp0, ushort(j));
        if (vid == cid)
          q_i += cp * inv_q0_tot;
      }
      const float pn = max(0.0f, tg_p[i] - q_i);
      tg_p[i] = pn;
      sum_p1 += pn;
    }
    sum_p1 = simd_sum(sum_p1);
    if (sum_p1 > 1e-12f && isfinite(sum_p1)) {
      const float inv_z1 = 1.0f / sum_p1;
      for (uint i = lane; i < ret0; i += 32u)
        tg_p[i] *= inv_z1;
    } else {
      for (uint i = lane; i < ret0; i += 32u)
        tg_p[i] = (i == 0u) ? 1.0f : 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Without-replacement draft distribution q1(x) = q0(x | x != c0)
    const float left_1 = simd_sum((qid0 < sp.vocab && qid0 != c0) ? qp0 : 0.0f);
    const float inv_l1 = (left_1 > 1e-12f) ? (1.0f / left_1) : 0.0f;
    const float q1_c1 =
        (c1 != c0) ? (simd_sum((qid0 == c1) ? qp0 : 0.0f) * inv_l1) : 0.0f;
    float p1_c1_part = 0.0f;
    for (uint i = lane; i < ret0; i += 32u) {
      if (tg_ids[i] == c1)
        p1_c1_part += tg_p[i];
    }
    const float p1_c1 = simd_sum(p1_c1_part);

    if (lane == 0u) {
      const float u1 = position_uniform(
          opt0.seed, opt0.position, 0xACCE9702u, kRejectPurpose);
      const bool acc1 =
          (left_1 > 1e-12f && q1_c1 > 0.0f) &&
          (p1_c1 >= q1_c1 || (u1 * q1_c1 < p1_c1));
      if (acc1) {
        const uint ret2 = min(sampled[2].x, 256u);
        if (ret2 == 0u) {
          meta[0] = uint4(0u, 0u, 0u, 2u);
        } else {
          device const uint *p2_ids = compact_ids + 2ul * 256ul;
          device const float *p2_probs = compact_scores + 2ul * 256ul;
          const CoupledVerifyRow bopt = options[1];
          const float u_bon = position_uniform(
              options[2].seed, bopt.position, 0xB0A05EEDu, kRejectPurpose);
          float cum = 0.0f;
          uint bonus_tok = p2_ids[ret2 - 1u];
          for (uint i = 0u; i < ret2; ++i) {
            cum += p2_probs[i];
            if (u_bon < cum) {
              bonus_tok = p2_ids[i];
              break;
            }
          }
          licensed[0] = c1;
          licensed[1] = bonus_tok;
          accepted_path[1] = 2u;
          meta[0] = uint4(2u, 1u, 1u, 0u);
        }
        tg_ctrl[0] = 2u;
      } else {
        tg_ctrl[0] = 0u;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_ctrl[0] == 2u)
      return;

    // Residual #2: p2(x) = normalize(max(0, p1(x) - q1(x)))
    float sum_p2 = 0.0f;
    for (uint i = lane; i < ret0; i += 32u) {
      const uint vid = tg_ids[i];
      float q_i = 0.0f;
      if (left_1 > 1e-12f && vid != c0) {
        for (uint j = 0u; j < q_cap; ++j) {
          const uint cid = simd_broadcast(qid0, ushort(j));
          const float cp = simd_broadcast(qp0, ushort(j));
          if (vid == cid)
            q_i += cp * inv_l1;
        }
      }
      const float pn = max(0.0f, tg_p[i] - q_i);
      tg_p[i] = pn;
      sum_p2 += pn;
    }
    sum_p2 = simd_sum(sum_p2);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
      uint corr0 = tg_ids[0];
      if (sum_p2 > 1e-12f && isfinite(sum_p2)) {
        const float u_res = position_uniform(
            opt0.seed, opt0.position, 0xC022EC71u, kRejectPurpose);
        const float thresh = u_res * sum_p2;
        float cum = 0.0f;
        uint last_pos = 0u;
        bool picked = false;
        for (uint i = 0u; i < ret0; ++i) {
          const float w = tg_p[i];
          if (w > 0.0f) {
            last_pos = i;
            cum += w;
            if (thresh < cum) {
              corr0 = tg_ids[i];
              picked = true;
              break;
            }
          }
        }
        if (!picked)
          corr0 = tg_ids[last_pos];
      }
      licensed[0] = corr0;
      meta[0] = uint4(1u, 0u, 1u, 0u);
    }
    return;
  }

  // ---- c0 accepted (row 1): test c00 (proposed[2]) vs draft row 2 ----
  const uint ret1 = min(sampled[1].x, 256u);
  if (ret1 == 0u) {
    if (lane == 0u)
      meta[0] = uint4(0u, 0u, 0u, 2u);
    return;
  }
  device const uint *p1_ids = compact_ids + 256ul;
  device const float *p1_probs = compact_scores + 256ul;
  device const uint *q1_ids = proposal_ids + 32ul;
  device const float *q1_probs = proposal_q + 32ul;
  const uint lane_qid1 = (lane < q_cap) ? q1_ids[lane] : 0xffffffffu;
  const float lane_qp1 = (lane < q_cap) ? q1_probs[lane] : 0.0f;
  const float q_c00 = simd_sum((lane_qid1 == c00) ? lane_qp1 : 0.0f);
  float p_c00_part = 0.0f;
  for (uint i = lane; i < ret1; i += 32u) {
    if (p1_ids[i] == c00)
      p_c00_part += p1_probs[i];
  }
  const float p_c00 = simd_sum(p_c00_part);

  const CoupledVerifyRow opt1 = options[1];
  if (lane == 0u) {
    const float u_c00 = position_uniform(
        opt1.seed, opt1.position, 0xACCE9701u, kRejectPurpose);
    const bool acc_c00 =
        (q_c00 > 0.0f) ? (p_c00 >= q_c00 || (u_c00 * q_c00 < p_c00))
                       : (p_c00 >= 1.0f);
    if (acc_c00) {
      const uint ret3 = min(sampled[3].x, 256u);
      if (ret3 == 0u) {
        meta[0] = uint4(0u, 0u, 0u, 2u);
      } else {
        device const uint *p3_ids = compact_ids + 3ul * 256ul;
        device const float *p3_probs = compact_scores + 3ul * 256ul;
        const CoupledVerifyRow bopt = options[3];
        const float u_bon = position_uniform(
            bopt.seed, bopt.position, 0xB0A05EEDu, kRejectPurpose);
        float cum = 0.0f;
        uint bonus_tok = p3_ids[ret3 - 1u];
        for (uint i = 0u; i < ret3; ++i) {
          cum += p3_probs[i];
          if (u_bon < cum) {
            bonus_tok = p3_ids[i];
            break;
          }
        }
        licensed[1] = c00;
        licensed[2] = bonus_tok;
        accepted_path[2] = 3u;
        meta[0] = uint4(3u, 2u, 0u, 0u);
      }
      tg_ctrl[0] = 2u;
    } else {
      tg_ctrl[0] = 0u;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_ctrl[0] == 2u)
    return;

  float res1_sum = 0.0f;
  for (uint base = 0u; base < ret1; base += 32u) {
    const uint idx = base + lane;
    const uint vid = (idx < ret1) ? p1_ids[idx] : 0xffffffffu;
    const float p_i = (idx < ret1) ? p1_probs[idx] : 0.0f;
    float q_i = 0.0f;
    for (uint j = 0u; j < q_cap; ++j) {
      const uint cid = simd_broadcast(lane_qid1, ushort(j));
      const float cp = simd_broadcast(lane_qp1, ushort(j));
      if (vid == cid)
        q_i += cp;
    }
    const float res_i = (idx < ret1) ? max(0.0f, p_i - q_i) : 0.0f;
    if (idx < ret1)
      tg_p[idx] = res_i;
    res1_sum += res_i;
  }
  res1_sum = simd_sum(res1_sum);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0u) {
    uint corr1 = p1_ids[0];
    if (res1_sum > 1e-12f && isfinite(res1_sum)) {
      const float u_res = position_uniform(
          opt1.seed, opt1.position, 0xC022EC71u, kRejectPurpose);
      const float thresh = u_res * res1_sum;
      float cum = 0.0f;
      uint last_pos = 0u;
      bool picked = false;
      for (uint i = 0u; i < ret1; ++i) {
        const float w = tg_p[i];
        if (w > 0.0f) {
          last_pos = i;
          cum += w;
          if (thresh < cum) {
            corr1 = p1_ids[i];
            picked = true;
            break;
          }
        }
      }
      if (!picked)
        corr1 = p1_ids[last_pos];
    }
    licensed[1] = corr1;
    meta[0] = uint4(2u, 1u, 1u, 0u);
  }
}

struct DraftToVerifyHandoffParams {
  uint anchor;
  uint width;
  uint qwen_capacity;
  uint vocab;
  uint selector_top_k;
  uint max_proposal_k;
  uint rejection;
  uint pad;
};

[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_draft_to_verify_handoff(
    device const uint *sel_tokens [[buffer(0)]],
    device const uint *sel_ids [[buffer(1)]],
    device const float *sel_probs [[buffer(2)]],
    device const uint *sel_fallback [[buffer(3)]],
    device uint *qwen_tokens [[buffer(4)]],
    device uint *proposal_tokens [[buffer(5)]],
    device uint *proposal_ids [[buffer(6)]],
    device float *proposal_q [[buffer(7)]],
    constant DraftToVerifyHandoffParams &p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint fb = sel_fallback[0];
  const uint safe_anchor = (p.anchor < p.vocab) ? p.anchor : 0u;
  for (uint r = lane; r < p.qwen_capacity; r += 32u) {
    if (r == 0u) {
      qwen_tokens[0] = safe_anchor;
    } else if (r < p.width) {
      const uint raw = sel_tokens[r];
      const uint tok = (fb == 0u && raw < p.vocab) ? raw : safe_anchor;
      qwen_tokens[r] = tok;
      proposal_tokens[r - 1u] = tok;
    } else {
      qwen_tokens[r] = 0u;
    }
  }
  if (p.rejection != 0u && p.width > 1u) {
    const uint rows = p.width - 1u;
    for (uint r = 0u; r < rows; ++r) {
      const ulong src_base = ulong(r + 1u) * ulong(p.selector_top_k);
      const ulong dst_base = ulong(r) * ulong(p.max_proposal_k);
      for (uint j = lane; j < p.max_proposal_k; j += 32u) {
        uint out_id = 0xffffffffu;
        float out_prob = 0.0f;
        if (fb == 0u && j < p.selector_top_k) {
          const uint cid = sel_ids[src_base + j];
          const float cp = sel_probs[src_base + j];
          if (cid < p.vocab && isfinite(cp) && cp >= 0.0f) {
            out_id = cid;
            out_prob = cp;
          }
        }
        proposal_ids[dst_base + j] = out_id;
        proposal_q[dst_base + j] = out_prob;
      }
    }
  }
}

struct PackedDraftToVerifyHandoffParams {
  uint slot_idx;        // b in [0, B): indexes sel_fallback[b] and row base 8*b
  uint row_offset;      // compact row offset in primary qwen_tokens
  uint anchor;          // anchor token for slot b
  uint width;           // draft_tokens + 1 (1..8)
  uint pad_begin;       // total_m on last slot; qwen_capacity on other slots
  uint qwen_capacity;   // packed verify profile capacity
  uint vocab;
  uint selector_top_k;
  uint max_proposal_k;
  uint rejection;       // 1 if rejection verify, 0 if tokens_only
  uint pad0;
  uint pad1;
};

[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_packed_draft_to_verify_handoff_slot(
    device const uint *sel_tokens [[buffer(0)]],
    device const uint *sel_ids [[buffer(1)]],
    device const float *sel_probs [[buffer(2)]],
    device const uint *sel_fallback [[buffer(3)]],
    device uint *qwen_tokens [[buffer(4)]],
    device uint *proposal_tokens [[buffer(5)]],
    device uint *proposal_ids [[buffer(6)]],
    device float *proposal_q [[buffer(7)]],
    constant PackedDraftToVerifyHandoffParams &p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint fb = sel_fallback[p.slot_idx];
  const uint safe_anchor = (p.anchor < p.vocab) ? p.anchor : 0u;
  const uint draft_row_base = p.slot_idx * ((p.pad0 != 0u) ? p.pad0 : 8u);
  for (uint r = lane; r < p.width; r += 32u) {
    if (r == 0u) {
      qwen_tokens[p.row_offset] = safe_anchor;
    } else {
      const uint raw = sel_tokens[draft_row_base + r];
      const uint tok = (fb == 0u && raw < p.vocab) ? raw : safe_anchor;
      qwen_tokens[p.row_offset + r] = tok;
      proposal_tokens[r - 1u] = tok;
    }
  }
  for (uint r = p.pad_begin + lane; r < p.qwen_capacity; r += 32u) {
    qwen_tokens[r] = 0u;
  }
  if (p.rejection != 0u && p.width > 1u) {
    const uint rows = p.width - 1u;
    for (uint r = 0u; r < rows; ++r) {
      const ulong src_base =
          ulong(draft_row_base + r + 1u) * ulong(p.selector_top_k);
      const ulong dst_base = ulong(r) * ulong(p.max_proposal_k);
      for (uint j = lane; j < p.max_proposal_k; j += 32u) {
        uint out_id = 0xffffffffu;
        float out_prob = 0.0f;
        if (fb == 0u && j < p.selector_top_k) {
          const uint cid = sel_ids[src_base + j];
          const float cp = sel_probs[src_base + j];
          if (cid < p.vocab && isfinite(cp) && cp >= 0.0f) {
            out_id = cid;
            out_prob = cp;
          }
        }
        proposal_ids[dst_base + j] = out_id;
        proposal_q[dst_base + j] = out_prob;
      }
    }
  }
}

struct PackedMicroTree4SlotParams {
  uint base_pos;
  uint allow_121;
  uint seed_lo;
  uint seed_hi;
};

// [MODEL:Muse-Glimmer-1.5-30B] Stage 5.6 (Step 3): Dynamic 1-2-1 vs 1-1-1-1
// micro-tree handoff for B=4, K=3 (total_m=16) packed speculative verify.
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_packed_draft_to_verify_handoff_microtree4_slot(
    device const uint *sel_tokens [[buffer(0)]],
    device const uint *sel_ids [[buffer(1)]],
    device const float *sel_probs [[buffer(2)]],
    device const uint *sel_fallback [[buffer(3)]],
    device uint *qwen_tokens [[buffer(4)]],
    device uint *proposal_tokens [[buffer(5)]],
    device uint *proposal_ids [[buffer(6)]],
    device float *proposal_q [[buffer(7)]],
    device uint *qwen_rope_positions [[buffer(8)]],
    device uint *slot_tree_masks [[buffer(9)]],
    device uint4 *slot_tree_meta [[buffer(10)]],
    constant PackedDraftToVerifyHandoffParams &p [[buffer(11)]],
    constant PackedMicroTree4SlotParams &mt [[buffer(12)]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint fb = sel_fallback[p.slot_idx];
  const uint safe_anchor = (p.anchor < p.vocab) ? p.anchor : 0u;
  const uint draft_row_base = p.slot_idx * ((p.pad0 != 0u) ? p.pad0 : 8u);
  const uint top_k = min(p.selector_top_k, 32u);

  for (uint r = p.pad_begin + lane; r < p.qwen_capacity; r += 32u) {
    qwen_tokens[r] = 0u;
  }

  uint use_121 = 0u;
  uint c0_tok = safe_anchor;
  uint c1_tok = safe_anchor;
  uint c00_tok = safe_anchor;

  if (mt.allow_121 != 0u && fb == 0u && p.rejection != 0u && p.width == 4u &&
      top_k >= 2u) {
    const uint raw_c0 = sel_tokens[draft_row_base + 1u];
    const uint raw_c00 = sel_tokens[draft_row_base + 2u];
    const ulong d1_base = ulong(draft_row_base + 1u) * ulong(p.selector_top_k);
    const uint cid = (lane < top_k) ? sel_ids[d1_base + lane] : 0xffffffffu;
    const float cp_raw = (lane < top_k) ? sel_probs[d1_base + lane] : 0.0f;
    const bool valid_c = (cid < p.vocab && isfinite(cp_raw) && cp_raw >= 0.0f);
    const float cp = valid_c ? cp_raw : 0.0f;

    const float q_total = simd_sum(cp);
    const float q_c0_raw = simd_sum((valid_c && cid == raw_c0) ? cp : 0.0f);
    const float rem_raw = simd_sum((valid_c && cid != raw_c0) ? cp : 0.0f);
    const uint c0_hit =
        simd_sum((valid_c && cid == raw_c0 && cp > 0.0f) ? 1u : 0u);

    if (lane == 0u && raw_c0 < p.vocab && raw_c00 < p.vocab && c0_hit > 0u &&
        q_total > 1e-6f) {
      const float q0 = q_c0_raw / q_total;
      const float rem = rem_raw / q_total;
      if (q0 > 0.0f && q0 < 0.72f && rem >= 0.05f) {
        const ulong seed = ulong(mt.seed_lo) | (ulong(mt.seed_hi) << 32u);
        const float u = position_uniform(
            seed, ulong(mt.base_pos), 0xC1D1A2B3u, 0x5335364d54433101ul);
        const float target = u * rem_raw;
        float cum = 0.0f;
        uint picked = 0xffffffffu;
        uint last_valid = 0xffffffffu;
        for (uint j = 0u; j < top_k; ++j) {
          const uint id_j = sel_ids[d1_base + j];
          const float p_j = sel_probs[d1_base + j];
          if (id_j < p.vocab && id_j != raw_c0 && isfinite(p_j) && p_j > 0.0f) {
            last_valid = id_j;
            cum += p_j;
            if (target < cum) {
              picked = id_j;
              break;
            }
          }
        }
        if (picked == 0xffffffffu)
          picked = last_valid;
        if (picked < p.vocab && picked != raw_c0) {
          use_121 = 1u;
          c0_tok = raw_c0;
          c1_tok = picked;
          c00_tok = raw_c00;
        }
      }
    }
    use_121 = simd_broadcast(use_121, ushort(0));
    c0_tok = simd_broadcast(c0_tok, ushort(0));
    c1_tok = simd_broadcast(c1_tok, ushort(0));
    c00_tok = simd_broadcast(c00_tok, ushort(0));
  }

  if (use_121 != 0u) {
    if (lane == 0u) {
      qwen_tokens[p.row_offset + 0u] = safe_anchor;
      qwen_tokens[p.row_offset + 1u] = c0_tok;
      qwen_tokens[p.row_offset + 2u] = c1_tok;
      qwen_tokens[p.row_offset + 3u] = c00_tok;
      qwen_rope_positions[p.row_offset + 0u] = mt.base_pos;
      qwen_rope_positions[p.row_offset + 1u] = mt.base_pos + 1u;
      qwen_rope_positions[p.row_offset + 2u] = mt.base_pos + 1u;
      qwen_rope_positions[p.row_offset + 3u] = mt.base_pos + 2u;
      proposal_tokens[0] = c0_tok;
      proposal_tokens[1] = c1_tok;
      proposal_tokens[2] = c00_tok;
      slot_tree_masks[p.slot_idx] = 0xB531u;
      slot_tree_meta[p.slot_idx] = uint4(1u, 0xB531u, c1_tok, c0_tok);
    }
  } else {
    for (uint r = lane; r < p.width; r += 32u) {
      qwen_rope_positions[p.row_offset + r] = mt.base_pos + r;
      if (r == 0u) {
        qwen_tokens[p.row_offset] = safe_anchor;
      } else {
        const uint raw = sel_tokens[draft_row_base + r];
        const uint tok = (fb == 0u && raw < p.vocab) ? raw : safe_anchor;
        qwen_tokens[p.row_offset + r] = tok;
        proposal_tokens[r - 1u] = tok;
      }
    }
    if (lane == 0u) {
      slot_tree_masks[p.slot_idx] = 0xF731u;
      slot_tree_meta[p.slot_idx] = uint4(0u, 0xF731u, 0u, 0u);
    }
  }

  if (p.rejection != 0u && p.width > 1u) {
    const uint rows = p.width - 1u;
    for (uint r = 0u; r < rows; ++r) {
      const ulong src_base =
          ulong(draft_row_base + r + 1u) * ulong(p.selector_top_k);
      const ulong dst_base = ulong(r) * ulong(p.max_proposal_k);
      for (uint j = lane; j < p.max_proposal_k; j += 32u) {
        uint out_id = 0xffffffffu;
        float out_prob = 0.0f;
        if (fb == 0u && j < p.selector_top_k) {
          const uint cid = sel_ids[src_base + j];
          const float cp = sel_probs[src_base + j];
          if (cid < p.vocab && isfinite(cp) && cp >= 0.0f) {
            out_id = cid;
            out_prob = cp;
          }
        }
        proposal_ids[dst_base + j] = out_id;
        proposal_q[dst_base + j] = out_prob;
      }
    }
  }
}

// ============================================================================
// [MODEL:Qwen3.8-27B] Phase 6B-2 (WI6.6): 16-Row Hybrid Speculative Tree Kernels
// - omlx_m5_selector_tree_edges: all-pairs edge energies across 7 DFlash2 levels
// - omlx_m5_selector_build_hybrid_tree16: best-first DFlash2 + PLD hybrid tree
// - omlx_m5_coupled_verify_select_tree: lossless root-to-child tree acceptance
// ============================================================================

struct SelectorTreeEdgesParams {
  uint anchor;
  uint vocab;
  uint rank;
  uint top_k;
  uint width;
  uint pad0;
  uint pad1;
  uint pad2;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_selector_tree_edges(
    device const uint *selector_ids [[buffer(0)]],
    device const float *selector_scores [[buffer(1)]],
    device const float *selector_projected [[buffer(2)]],
    device const bfloat *predecessor [[buffer(3)]],
    device const bfloat *successor [[buffer(4)]],
    device float *edge_energies [[buffer(5)]],
    constant SelectorTreeEdgesParams &p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint d = tg.y >> 4u;
  const uint prev_idx = tg.y & 15u;
  if (d + 1u >= p.width || d >= 15u || p.top_k == 0u || p.vocab == 0u)
    return;
  if (d == 0u && prev_idx > 0u)
    return;
  if (d > 0u && prev_idx >= p.top_k)
    return;

  const uint prev_tok =
      (d == 0u) ? p.anchor : selector_ids[ulong(d) * p.top_k + prev_idx];
  const bool valid_prev = (prev_tok < p.vocab);
  threadgroup float tg_pred_proj[512];
  const bool cache_pp = (p.rank <= 512u);
  if (cache_pp) {
    const ulong pred_base = ulong(prev_tok) * p.rank;
    const ulong proj_base = ulong(d + 1u) * p.rank;
    for (uint r = tid; r < p.rank; r += 256u) {
      tg_pred_proj[r] =
          valid_prev
              ? (float(predecessor[pred_base + r]) * selector_projected[proj_base + r])
              : 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint top_k = min(p.top_k, 16u);
  for (uint pass = 0u; pass < 2u; ++pass) {
    const uint cand_idx = sg + pass * 8u;
    if (cand_idx >= top_k)
      continue;
    const uint cand_id = selector_ids[ulong(d + 1u) * p.top_k + cand_idx];
    float out_e = -INFINITY;
    if (valid_prev && cand_id < p.vocab) {
      device const bfloat *succ = successor + ulong(cand_id) * p.rank;
      float part = 0.0f;
      if (p.rank >= 128u && (p.rank & 3u) == 0u) {
        const uint vecs = p.rank >> 2u;
        device const bfloat4 *succ4 =
            reinterpret_cast<device const bfloat4 *>(succ);
        if (cache_pp) {
          for (uint v = lane; v < vecs; v += 32u) {
            const float4 sv = float4(succ4[v]);
            const uint b = v << 2u;
            part = fma(tg_pred_proj[b + 0u], sv.x, part);
            part = fma(tg_pred_proj[b + 1u], sv.y, part);
            part = fma(tg_pred_proj[b + 2u], sv.z, part);
            part = fma(tg_pred_proj[b + 3u], sv.w, part);
          }
        } else {
          const ulong pred_base = ulong(prev_tok) * p.rank;
          const ulong proj_base = ulong(d + 1u) * p.rank;
          for (uint v = lane; v < vecs; v += 32u) {
            const float4 sv = float4(succ4[v]);
            const uint b = v << 2u;
            part = fma(float(predecessor[pred_base + b + 0u]) *
                           selector_projected[proj_base + b + 0u],
                       sv.x, part);
            part = fma(float(predecessor[pred_base + b + 1u]) *
                           selector_projected[proj_base + b + 1u],
                       sv.y, part);
            part = fma(float(predecessor[pred_base + b + 2u]) *
                           selector_projected[proj_base + b + 2u],
                       sv.z, part);
            part = fma(float(predecessor[pred_base + b + 3u]) *
                           selector_projected[proj_base + b + 3u],
                       sv.w, part);
          }
        }
      } else {
        for (uint r = lane; r < p.rank; r += 32u) {
          const float pp =
              cache_pp
                  ? tg_pred_proj[r]
                  : (float(predecessor[ulong(prev_tok) * p.rank + r]) *
                     selector_projected[ulong(d + 1u) * p.rank + r]);
          part = fma(pp, float(succ[r]), part);
        }
      }
      const float inter = simd_sum(part);
      out_e = selector_scores[ulong(d + 1u) * p.top_k + cand_idx] + inter;
    }
    if (lane == 0u) {
      edge_energies[(ulong(d) * 16ul + prev_idx) * 16ul + cand_idx] = out_e;
    }
  }
}

// [MODEL:Qwen3.8-27B] Stage 8B: Calibrated 4-way LookupAgreement x 6 length buckets
// ({3, 4..7, 8..15, 16..31, 32..63, 64+}) x 6 depth buckets ({0, 1, 2..3, 4..7, 8..15, 16+})
// conditional acceptance priors: [agr=0:top1, 1:top16, 2:df_miss, 3:no_df].
constant float kSplashLookupPrior[6][6][4] = {
    // lb=0: match_len == 3
    {{0.966f, 0.214f, 0.125f, 0.648f},
     {0.973f, 0.307f, 0.232f, 0.709f},
     {0.980f, 0.516f, 0.559f, 0.787f},
     {0.979f, 0.652f, 0.732f, 0.830f},
     {0.973f, 0.569f, 0.551f, 0.856f},
     {0.979f, 0.634f, 0.617f, 0.911f}},
    // lb=1: match_len in [4, 7]
    {{0.975f, 0.249f, 0.153f, 0.749f},
     {0.980f, 0.349f, 0.276f, 0.798f},
     {0.985f, 0.564f, 0.614f, 0.857f},
     {0.984f, 0.694f, 0.775f, 0.888f},
     {0.980f, 0.616f, 0.607f, 0.906f},
     {0.984f, 0.678f, 0.670f, 0.943f}},
    // lb=2: match_len in [8, 15]
    {{0.981f, 0.307f, 0.163f, 0.812f},
     {0.985f, 0.419f, 0.292f, 0.851f},
     {0.989f, 0.634f, 0.633f, 0.897f},
     {0.988f, 0.753f, 0.789f, 0.920f},
     {0.985f, 0.682f, 0.626f, 0.933f},
     {0.989f, 0.738f, 0.688f, 0.960f}},
    // lb=3: match_len in [16, 31]
    {{0.987f, 0.327f, 0.220f, 0.867f},
     {0.990f, 0.441f, 0.374f, 0.896f},
     {0.992f, 0.655f, 0.714f, 0.929f},
     {0.992f, 0.770f, 0.844f, 0.946f},
     {0.990f, 0.702f, 0.708f, 0.955f},
     {0.992f, 0.756f, 0.761f, 0.973f}},
    // lb=4: match_len in [32, 63]
    {{0.995f, 0.648f, 0.439f, 0.935f},
     {0.996f, 0.750f, 0.624f, 0.950f},
     {0.997f, 0.878f, 0.874f, 0.967f},
     {0.997f, 0.927f, 0.937f, 0.975f},
     {0.996f, 0.899f, 0.871f, 0.979f},
     {0.997f, 0.921f, 0.898f, 0.988f}},
    // lb=5: match_len >= 64
    {{0.999f, 0.955f, 0.859f, 0.993f},
     {1.000f, 0.972f, 0.928f, 0.995f},
     {1.000f, 0.988f, 0.982f, 0.997f},
     {1.000f, 0.993f, 0.992f, 0.997f},
     {1.000f, 0.990f, 0.981f, 0.998f},
     {1.000f, 0.993f, 0.986f, 0.999f}},
};

[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_selector_build_hybrid_tree16(
    device const uint *selector_ids [[buffer(0)]],
    device const float *edge_energies [[buffer(1)]],
    device uint *qwen_tokens [[buffer(2)]],
    device SpecTreeRow *tree_rows [[buffer(3)]],
    device uint *qwen_rope_pos [[buffer(4)]],
    device uint *qwen_kv_pos [[buffer(5)]],
    device CoupledVerifyRow *verify_sample_rows [[buffer(6)]],
    device uint *tree_meta [[buffer(7)]],
    constant HybridTreeBuildParams &p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint tg_tok[16];
  threadgroup uint tg_parent[16];
  threadgroup uint tg_depth[16];
  threadgroup uint tg_anc[16];
  threadgroup float tg_reach[16];
  threadgroup int tg_lat_idx[16];
  threadgroup uint tg_pld_step[16];
  threadgroup uint tg_is_pld[16];

  threadgroup float tg_ent_prio[64];
  threadgroup uint tg_ent_tok[64];
  threadgroup uint tg_ent_meta[64];
  threadgroup float tg_ent_reach[64];

  threadgroup uint tg_cand_id[16];
  threadgroup float tg_cand_e[16];
  threadgroup float tg_cand_p[16];
  threadgroup float tg_cand_gumb[16];
  threadgroup uint tg_order[16];
  threadgroup uint tg_best[16];
  threadgroup float tg_best_g[16];
  threadgroup float tg_push_w[5];
  threadgroup uint tg_push_id[5];
  threadgroup int tg_push_lat[5];

  threadgroup uint tg_tree_size;
  threadgroup uint tg_cur_u;
  threadgroup uint tg_continue;
  threadgroup uint tg_push_cnt;

  tg_ent_prio[lane] = -INFINITY;
  tg_ent_prio[lane + 32u] = -INFINITY;
  tg_ent_tok[lane] = 0u;
  tg_ent_tok[lane + 32u] = 0u;
  tg_ent_meta[lane] = 0u;
  tg_ent_meta[lane + 32u] = 0u;
  tg_ent_reach[lane] = 0.0f;
  tg_ent_reach[lane + 32u] = 0.0f;
  if (lane == 0u) {
    tg_tok[0] = (p.anchor < p.vocab) ? p.anchor : 0u;
    tg_parent[0] = 0xFFFFu;
    tg_depth[0] = 0u;
    tg_anc[0] = 1u;
    tg_reach[0] = 1.0f;
    tg_lat_idx[0] = 0;
    tg_pld_step[0] = 0u;
    tg_is_pld[0] = 0u;
    tg_tree_size = 1u;
    tg_cur_u = 0u;
    tg_continue = 1u;
    tg_push_cnt = 0u;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  const uint top_k = min(p.top_k, 16u);
  const uint max_w = clamp(p.max_width, 1u, 16u);
  const uint max_d = clamp(p.max_depth, 0u, 15u);
  const uint raw_dfd = p.dflash_max_depth & 0xFFu;
  const uint df_max_d = (raw_dfd > 0u) ? min(raw_dfd, max_d) : max_d;
  const bool disable_short_4gram = ((p.dflash_max_depth & 0x100u) != 0u);
  const bool disable_stage8_tree = ((p.dflash_max_depth & 0x200u) != 0u);
  const bool disable_wi83_pld = ((p.dflash_max_depth & 0x400u) != 0u);
  const bool in_thinking_phase = ((p.dflash_max_depth & 0x800u) != 0u);
  const bool disable_sam_pld = ((p.dflash_max_depth & 0x1000u) != 0u);
  const uint max_c = clamp(p.max_children, 1u, 4u);
  const uint pld_n = min(p.pld_count, 15u);
  const uint pld_alt_n = min(p.pld_alt_count, 15u);
  const bool greedy = (p.temperature <= 0.0f || p.sample_top_k == 1u);
  const float t_eff = greedy ? 0.0f : clamp(p.temperature, 0.0f, 1.5f);
  const float base_cal = clamp(0.92f - 0.34f * t_eff, 0.65f, 0.92f);
  const float deep_cal = clamp(0.84f - 0.40f * t_eff, 0.54f, 0.84f);
  const float gumb_std = 1.28255f * t_eff;
  const float eff_sig =
      greedy ? max(p.gumbel_sigma, 0.25f)
             : max(0.25f, sqrt(p.gumbel_sigma * p.gumbel_sigma +
                               gumb_std * gumb_std));
  const float inv_sig = 1.0f / eff_sig;

  auto parallel_push = [&](uint tok, uint parent_idx, int lat_idx, uint pld_st,
                           uint is_p, float reach_val, float prio,
                           float parent_reach) {
    if (tok >= p.vocab || !isfinite(prio)) {
      return;
    }
    const uint lat_u = (lat_idx >= 0 && lat_idx < 16) ? uint(lat_idx) : 31u;
    const uint meta = (parent_idx & 0xFu) | ((lat_u & 0x1Fu) << 4u) |
                      ((pld_st & 0x1Fu) << 9u) | ((is_p & 1u) << 14u) | 0x8000u;
    const uint s0 = lane;
    const uint s1 = lane + 32u;
    const uint m0 = tg_ent_meta[s0];
    const uint m1 = tg_ent_meta[s1];
    const bool hit0 = ((m0 & 0x8000u) != 0u) && ((m0 & 0xFu) == parent_idx) &&
                      (tg_ent_tok[s0] == tok);
    const bool hit1 = ((m1 & 0x8000u) != 0u) && ((m1 & 0xFu) == parent_idx) &&
                      (tg_ent_tok[s1] == tok);
    const uint hb0 = uint(static_cast<simd_vote::vote_t>(simd_ballot(hit0)));
    const uint hb1 = uint(static_cast<simd_vote::vote_t>(simd_ballot(hit1)));
    if ((hb0 | hb1) != 0u) {
      if (lane == 0u) {
        const uint q = (hb0 != 0u) ? ctz(hb0) : (32u + ctz(hb1));
        const uint om = tg_ent_meta[q];
        const uint old_lat = (om >> 4u) & 0x1Fu;
        const uint old_pld = (om >> 9u) & 0x1Fu;
        const uint old_isp = (om >> 14u) & 1u;
        const float old_reach = tg_ent_reach[q];
        float comb_reach = max(old_reach, reach_val);
        float comb_prio = max(tg_ent_prio[q], prio);
        if (old_isp != (is_p & 1u)) {
          // [MODEL:Qwen3.8-27B] Stage 8/8B: True conditional noisy-OR under parent_reach.
          if ((!disable_stage8_tree || !disable_sam_pld) &&
              parent_reach > 1e-6f) {
            const float c1 = clamp(old_reach / parent_reach, 0.0f, 0.99f);
            const float c2 = clamp(reach_val / parent_reach, 0.0f, 0.99f);
            comb_reach =
                parent_reach * min(0.995f, 1.0f - (1.0f - c1) * (1.0f - c2));
            comb_prio =
                max(comb_prio,
                    comb_reach * (disable_stage8_tree ? 0.96f : 1.0f));
          } else {
            comb_reach = min(0.995f,
                             1.0f - (1.0f - min(old_reach, 0.99f)) *
                                        (1.0f - min(reach_val, 0.99f)));
            comb_prio = max(comb_prio, comb_reach * 0.96f);
          }
        }
        tg_ent_prio[q] = comb_prio;
        tg_ent_reach[q] = comb_reach;
        const uint new_lat = (old_lat < 16u) ? old_lat : lat_u;
        const uint new_pld = (old_pld != 31u) ? old_pld : pld_st;
        const uint new_isp = old_isp | (is_p & 1u);
        tg_ent_meta[q] = (parent_idx & 0xFu) | ((new_lat & 0x1Fu) << 4u) |
                         ((new_pld & 0x1Fu) << 9u) | ((new_isp & 1u) << 14u) |
                         0x8000u;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      return;
    }

    const uint eb0 = uint(static_cast<simd_vote::vote_t>(simd_ballot((m0 & 0x8000u) == 0u)));
    const uint eb1 = uint(static_cast<simd_vote::vote_t>(simd_ballot((m1 & 0x8000u) == 0u)));
    uint dst = 64u;
    bool do_write = false;
    if ((eb0 | eb1) != 0u) {
      dst = (eb0 != 0u) ? ctz(eb0) : (32u + ctz(eb1));
      do_write = true;
    } else {
      const float p0 = tg_ent_prio[s0];
      const float p1 = tg_ent_prio[s1];
      float min_p = (p1 < p0) ? p1 : p0;
      uint min_i = (p1 < p0) ? s1 : s0;
      for (ushort mask = 16u; mask >= 1u; mask >>= 1u) {
        const float op = simd_shuffle_xor(min_p, mask);
        const uint oi = simd_shuffle_xor(min_i, mask);
        if (op < min_p || (op == min_p && oi < min_i)) {
          min_p = op;
          min_i = oi;
        }
      }
      dst = min_i;
      do_write = (prio > min_p);
    }
    if (lane == 0u && do_write && dst < 64u) {
      tg_ent_prio[dst] = prio;
      tg_ent_tok[dst] = tok;
      tg_ent_meta[dst] = meta;
      tg_ent_reach[dst] = reach_val;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  };

  for (uint iter = 0u; iter < 16u; ++iter) {
    const uint cur_u = tg_cur_u;
    const uint cur_d = tg_depth[cur_u];
    const int cur_lat = tg_lat_idx[cur_u];
    const uint cur_pld = tg_pld_step[cur_u];
    const float cur_reach = tg_reach[cur_u];
    const bool expand_dflash = (max_w > 1u) && (cur_d < df_max_d) &&
                               (cur_d < 15u) && (cur_lat >= 0) &&
                               (top_k > 0u) && (p.anchor < p.vocab);
    bool df_ready = false;
    uint df_eff_mc = 0u;

    if (lane == 0u) {
      tg_push_cnt = 0u;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (expand_dflash) {
      const uint row_next = cur_d + 1u;
      const uint cid =
          (lane < top_k) ? selector_ids[ulong(row_next) * p.top_k + lane]
                         : 0xffffffffu;
      const float ce =
          (lane < top_k && cid < p.vocab)
              ? edge_energies[(ulong(cur_d) * 16ul + uint(cur_lat)) * 16ul + lane]
              : -INFINITY;
      const bool valid = (lane < top_k && cid < p.vocab && isfinite(ce));
      const float max_e = simd_max(ce);
      const float inv_t = greedy ? 1.0f : (1.0f / p.temperature);
      const float ee =
          (valid && isfinite(max_e)) ? exp((ce - max_e) * inv_t) : 0.0f;
      const float gumb =
          (!greedy && valid)
              ? position_gumbel(p.seed,
                                ulong(p.base_rope_pos) + ulong(cur_d) + 1ul,
                                cid, p.purpose)
              : 0.0f;
      if (lane < 16u) {
        tg_cand_id[lane] = cid;
        tg_cand_e[lane] = ce;
        tg_cand_p[lane] = ee;
        tg_cand_gumb[lane] = gumb;
      }

      uint rank = 0u;
      for (uint j = 0u; j < top_k; ++j) {
        const float oce = simd_shuffle(ce, ushort(j));
        const uint ocid = simd_shuffle(cid, ushort(j));
        const uint oval = simd_shuffle(uint(valid), ushort(j));
        if (oval != 0u && j != lane && valid) {
          if (oce > ce || (oce == ce && ocid < cid)) {
            ++rank;
          }
        }
      }
      if (valid) {
        tg_order[rank] = lane;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      const uint valid_n = uint(popcount(uint(static_cast<simd_vote::vote_t>(simd_ballot(valid)))));
      if (valid_n > 0u) {
        const uint eff_k =
            (!greedy && p.sample_top_k > 0u) ? min(p.sample_top_k, valid_n)
                                             : valid_n;
        const bool in_eff = (lane < eff_k);
        const uint sorted_idx = in_eff ? tg_order[lane] : 0u;
        const float p_s = in_eff ? tg_cand_p[sorted_idx] : 0.0f;
        const float sub_tot = simd_sum(p_s);

        if (sub_tot > 0.0f && isfinite(sub_tot)) {
          uint retained = eff_k;
          if (!greedy && p.top_p < 1.0f) {
            const uint target_k =
                (p.sample_top_k == 0u) ? min(p.vocab, valid_n + 16u)
                                       : min(p.sample_top_k, p.vocab);
            float denom = sub_tot;
            if (target_k > eff_k) {
              const float tail_slots =
                  min(4.0f, float(target_k - eff_k) * 0.25f);
              const float last_p = simd_shuffle(p_s, ushort(eff_k - 1u));
              denom += tail_slots * last_p;
            }
            const float cum = simd_prefix_inclusive_sum(p_s) / denom;
            const uint hit_p = uint(static_cast<simd_vote::vote_t>(simd_ballot(in_eff && (cum >= p.top_p))));
            if (hit_p != 0u) {
              retained = min(retained, ctz(hit_p) + 1u);
            }
          }
          if (!greedy && p.min_p > 0.0f) {
            const float p0 = simd_shuffle(p_s, ushort(0u));
            const uint fail_m =
                uint(static_cast<simd_vote::vote_t>(simd_ballot(in_eff && (lane > 0u) && (p_s < p.min_p * p0))));
            if (fail_m != 0u) {
              retained = min(retained, ctz(fail_m));
            }
          }
          retained = max(1u, retained);
          const bool in_ret = (lane < retained);
          const uint ret_idx = in_ret ? tg_order[lane] : 0u;
          // [MODEL:Qwen3.8-27B] Stage 7 (WI7.5): Concentrate W2 w=8 branching in cur_d <= 2.
          uint eff_mc = min(max_c, retained);
          if (!greedy && p.temperature >= 0.4f) {
            if (df_max_d <= 7u) {
              eff_mc = (cur_d == 0u) ? min(5u, retained)
                                     : ((cur_d <= 2u) ? min(4u, retained)
                                                      : min(2u, retained));
            } else if (cur_d == 0u) {
              eff_mc = min(5u, retained);
            }
          }

          if (disable_stage8_tree) {
            if (greedy) {
              const float e0 = simd_shuffle(tg_cand_e[ret_idx], ushort(0u));
              const float w_raw =
                  (lane < eff_mc) ? exp((tg_cand_e[ret_idx] - e0) * inv_sig)
                                  : 0.0f;
              const float wsum = simd_sum(w_raw);
              const float wm = (wsum > 0.0f) ? (w_raw / wsum) : 0.0f;
              if (lane < eff_mc && (lane == 0u || wm >= 0.005f)) {
                tg_push_w[lane] = wm;
                tg_push_id[lane] = tg_cand_id[ret_idx];
                tg_push_lat[lane] = int(ret_idx);
              } else if (lane < 5u) {
                tg_push_w[lane] = 0.0f;
              }
              if (lane == 0u) {
                tg_push_cnt = eff_mc;
              }
            } else {
              const float sj =
                  in_ret ? (tg_cand_e[ret_idx] +
                            p.temperature * tg_cand_gumb[ret_idx])
                         : -INFINITY;
              const uint my_id = in_ret ? tg_cand_id[ret_idx] : 0xffffffffu;
              uint grank = 0u;
              for (uint j = 0u; j < retained; ++j) {
                const float osj = simd_shuffle(sj, ushort(j));
                const uint ocid = simd_shuffle(my_id, ushort(j));
                if (in_ret && j != lane) {
                  if (osj > sj || (osj == sj && ocid < my_id)) {
                    ++grank;
                  }
                }
              }
              if (in_ret) {
                tg_best[grank] = ret_idx;
                tg_best_g[grank] = sj;
              }
              simdgroup_barrier(mem_flags::mem_threadgroup);
              const float s0 = tg_best_g[0];
              const float w_raw =
                  (lane < eff_mc) ? exp((tg_best_g[lane] - s0) * inv_sig)
                                  : 0.0f;
              const float wsum = simd_sum(w_raw);
              const float wm = (wsum > 0.0f) ? (w_raw / wsum) : 0.0f;
              if (lane < eff_mc && (lane == 0u || wm >= 0.005f)) {
                const uint idx = tg_best[lane];
                tg_push_w[lane] = wm;
                tg_push_id[lane] = tg_cand_id[idx];
                tg_push_lat[lane] = int(idx);
              } else if (lane < 5u) {
                tg_push_w[lane] = 0.0f;
              }
              if (lane == 0u) {
                tg_push_cnt = eff_mc;
              }
            }
          } else {
            // [MODEL:Qwen3.8-27B] Stage 8 (WI8.2): Clean normalized q_T over retained
            // candidates + preserved PositionCoupledV1 Gumbel order in tg_best.
            const float t_prob = greedy ? 0.15f : max(p.temperature, 0.05f);
            const float e_ret = in_ret ? tg_cand_e[ret_idx] : -INFINITY;
            const float max_e_ret = simd_max(e_ret);
            const float qp_raw =
                (in_ret && isfinite(max_e_ret)) ? exp((e_ret - max_e_ret) / t_prob)
                                                : 0.0f;
            const float qp_sum = simd_sum(qp_raw);
            const float q_t_val =
                (in_ret && qp_sum > 0.0f && isfinite(qp_sum))
                    ? (qp_raw / qp_sum)
                    : ((lane == 0u) ? 1.0f : 0.0f);
            if (lane < 16u) {
              tg_cand_p[lane] = 0.0f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (in_ret) {
              tg_cand_p[ret_idx] = q_t_val;
            }
            if (!greedy) {
              const float sj =
                  in_ret ? (tg_cand_e[ret_idx] +
                            p.temperature * tg_cand_gumb[ret_idx])
                         : -INFINITY;
              const uint my_id = in_ret ? tg_cand_id[ret_idx] : 0xffffffffu;
              uint grank = 0u;
              for (uint j = 0u; j < retained; ++j) {
                const float osj = simd_shuffle(sj, ushort(j));
                const uint ocid = simd_shuffle(my_id, ushort(j));
                if (in_ret && j != lane) {
                  if (osj > sj || (osj == sj && ocid < my_id)) {
                    ++grank;
                  }
                }
              }
              if (in_ret) {
                tg_best[grank] = ret_idx;
                tg_best_g[grank] = sj;
              }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            df_ready = true;
            df_eff_mc = eff_mc;
          }
        }
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (disable_stage8_tree) {
      const float depth_cal =
          (cur_d == 0u) ? min(0.95f, base_cal + 0.06f)
                        : ((cur_d < 7u) ? base_cal : deep_cal);
      const uint push_n = tg_push_cnt;
      for (uint m = 0u; m < push_n; ++m) {
        const float wm = tg_push_w[m];
        if (wm > 0.0f) {
          const float nr = cur_reach * wm;
          parallel_push(tg_push_id[m], cur_u, tg_push_lat[m], 31u, 0u, nr,
                        nr * depth_cal, cur_reach);
        }
      }

      // [MODEL:Qwen3.8-27B] Stage 8B (WI8B.1 + WI8B.2): Targeted WI8.3 corroboration
      // (preserves Stage 7 <=8K greedy prompt 4-gram and W2 <think> rules; focuses WI8.3
      // on W2 answer & >8K W4 16K) + secondary PLD fork branch support (pld_st 16..30).
      auto push_pld_candidate = [&](uint ptok, uint step_idx, uint next_pld_st,
                                    uint ord, bool from_gen, bool is_alt) {
        if (ptok >= p.vocab || ord < 3u) {
          return;
        }
        const bool in_df_window = (cur_d < df_max_d && cur_d < 15u);
        int found_lat = -1;
        if (in_df_window && top_k > 0u) {
          const uint hit_l = uint(static_cast<simd_vote::vote_t>(
              simd_ballot(lane < top_k &&
                          selector_ids[ulong(cur_d + 1u) * p.top_k + lane] ==
                              ptok)));
          if (hit_l != 0u) {
            found_lat = int(ctz(hit_l));
          }
        }
        if (!disable_sam_pld) {
          // [MODEL:Qwen3.8-27B] Stage 8B: 4-way LookupAgreement x 3..64+ lengthBucket
          // calibrated Bayesian posterior (prevents uncorroborated short-order PLD
          // from starving DFlash2 while unlocking full 15-token corroborated/long chains).
          const bool has_df_dist = in_df_window && (tg_push_cnt > 0u);
          const bool pld_in_df_top1 =
              has_df_dist && (found_lat >= 0) && (tg_push_id[0] == ptok);
          const uint agr =
              !has_df_dist ? 3u
                           : (pld_in_df_top1 ? 0u
                                             : ((found_lat >= 0) ? 1u : 2u));
          if (is_alt && ord < 5u && agr == 2u) {
            return;
          }
          if (step_idx == 0u) {
            // Require DFlash2 top-16 corroboration for 3-gram root starts.
            if (ord == 3u && agr == 2u) {
              return;
            }
            if (!greedy) {
              if (in_thinking_phase) {
                if (!(ord >= 8u || (from_gen && ord >= 6u) ||
                      (agr == 0u && ord >= 5u))) {
                  return;
                }
              } else if (p.temperature > 0.25f) {
                if (agr == 2u && !(ord >= 8u || (from_gen && ord >= 6u))) {
                  return;
                }
                if (ord == 3u && agr != 0u) {
                  return;
                }
              }
            }
          }
          const uint lb = (ord <= 3u) ? 0u : min(5u, 30u - clz(ord));
          const uint db = (step_idx == 0u) ? 0u : min(5u, 32u - clz(step_idx));
          float p_pld = kSplashLookupPrior[lb][db][agr];
          if (disable_stage8_tree &&
              (p.base_kv_pos <= 8192u || ord >= 24u)) {
            // At <=8K (low false-collision density) or >=24-gram / from_gen spans,
            // match sigma=1.20 tree priority scale & DFlash2 W=2048 horizon;
            // at >8K prompt matches <24-gram, keep kSplashLookupPrior (tpc=5.02 @ 16K).
            if (agr == 1u) {
              p_pld = (step_idx == 0u)
                          ? ((ord >= 10u)
                                 ? 0.94f
                                 : ((ord >= 6u)
                                        ? 0.84f
                                        : ((ord == 5u)
                                               ? 0.68f
                                               : ((ord == 4u) ? 0.52f : 0.30f))))
                          : ((ord >= 10u) ? 0.96f
                                          : ((ord >= 6u) ? 0.92f : 0.84f));
            } else if (agr == 2u) {
              if (ord >= 14u) {
                p_pld = (step_idx == 0u) ? ((ord >= 24u) ? 0.97f : 0.95f)
                                         : ((ord >= 24u) ? 0.98f : 0.965f);
              } else if (ord >= 10u) {
                p_pld = (step_idx == 0u) ? 0.84f : 0.94f;
              } else if (ord >= 6u) {
                p_pld = (step_idx == 0u) ? (from_gen ? 0.84f : 0.76f) : 0.92f;
              } else if (ord == 5u) {
                p_pld = (step_idx == 0u) ? (from_gen ? 0.45f : 0.26f) : 0.72f;
              } else {
                p_pld = (step_idx == 0u) ? (from_gen ? 0.25f : 0.22f) : 0.68f;
              }
            } else if (agr == 3u) {
              p_pld = (ord >= 14u)
                          ? ((ord >= 24u) ? 0.98f : 0.965f)
                          : ((ord >= 10u)
                                 ? 0.95f
                                 : ((ord >= 6u) ? 0.91f
                                                : ((ord == 5u) ? 0.78f : 0.72f)));
            }
          }
          if (!is_alt && p.pld_raw_count != 0u && ord < 14u) {
            if (step_idx == 0u && agr == 2u) {
              const float s0_acc = float(p.pld_raw_count & 0xFFu);
              const float s0_prop = float((p.pld_raw_count >> 8u) & 0xFFu);
              if (s0_prop > 0.0f) {
                p_pld = (p_pld * 4.0f + s0_acc) / (s0_prop + 4.0f);
              }
            } else if (step_idx > 0u && agr >= 2u) {
              const float c_acc = float((p.pld_raw_count >> 16u) & 0xFFu);
              const float c_prop = float((p.pld_raw_count >> 24u) & 0xFFu);
              if (c_prop > 0.0f) {
                p_pld = (p_pld * 4.0f + c_acc) / (c_prop + 4.0f);
              }
            }
          }
          if (!greedy && p.temperature > 0.25f && agr != 0u) {
            p_pld *= in_thinking_phase ? 0.82f : 0.88f;
          }
          if (is_alt) {
            p_pld *= (step_idx == 0u) ? 0.72f : 0.92f;
          }
          const float nr = cur_reach * p_pld;
          if (nr >= 0.005f) {
            parallel_push(ptok, cur_u, found_lat, next_pld_st, 1u, nr, nr,
                          cur_reach);
          }
          return;
        }
        if (ord < 4u) {
          return;
        }
        if (is_alt && ord < 5u && found_lat < 0) {
          return;
        }
        const bool allow_short_prompt_4gram =
            !disable_short_4gram && (p.base_kv_pos <= 8192u) && (ord == 4u) &&
            !from_gen;
        const bool pld_in_df_top1 =
            (tg_push_cnt > 0u) && (found_lat >= 0) && (tg_push_id[0] == ptok);
        const bool use_wi83_corrob =
            !disable_wi83_pld &&
            (greedy ? !(allow_short_prompt_4gram)
                    : (!in_thinking_phase &&
                       ((p.temperature > 0.25f) ||
                        (ord >= 6u || from_gen ||
                         (pld_in_df_top1 && ord >= 5u)))));
        bool allow_pld = false;
        float p_pld = 0.0f;

        if (use_wi83_corrob && in_df_window && found_lat >= 0 &&
            pld_in_df_top1 && ord >= 4u) {
          allow_pld = true;
          if (greedy) {
            p_pld = (step_idx == 0u) ? ((ord >= 10u) ? 0.95f : 0.92f) : 0.96f;
          } else {
            p_pld = (step_idx == 0u) ? ((ord >= 6u) ? 0.85f : 0.78f)
                                     : ((ord >= 6u) ? 0.92f : 0.86f);
          }
        } else if (use_wi83_corrob && in_df_window && found_lat >= 0 &&
                   !pld_in_df_top1 && ord >= 4u) {
          if (!greedy && p.temperature > 0.25f && !from_gen && ord == 4u) {
            allow_pld = false;
          } else {
            allow_pld = true;
            if (step_idx == 0u) {
              if (greedy) {
                p_pld = (ord >= 10u)
                            ? 0.94f
                            : ((ord >= 6u)
                                   ? (from_gen ? 0.88f : 0.82f)
                                   : ((ord == 5u) ? (from_gen ? 0.72f : 0.65f)
                                                  : (from_gen ? 0.58f : 0.52f)));
              } else {
                p_pld = (ord >= 10u)
                            ? 0.78f
                            : ((ord >= 6u)
                                   ? (from_gen ? 0.68f : 0.55f)
                                   : (from_gen
                                          ? 0.55f
                                          : ((p.temperature <= 0.25f) ? 0.42f
                                                                      : 0.30f)));
              }
            } else {
              if (greedy) {
                p_pld = (ord >= 10u)
                            ? 0.96f
                            : ((ord >= 6u)
                                   ? 0.93f
                                   : ((ord == 5u) ? (from_gen ? 0.86f : 0.82f)
                                                  : (from_gen ? 0.82f : 0.80f)));
              } else {
                p_pld = (ord >= 10u)
                            ? 0.88f
                            : ((ord >= 6u)
                                   ? (from_gen ? 0.82f : 0.72f)
                                   : (from_gen
                                          ? 0.78f
                                          : ((p.temperature <= 0.25f) ? 0.72f
                                                                      : 0.55f)));
              }
            }
          }
        } else if (in_df_window || disable_wi83_pld) {
          if (step_idx == 0u) {
            if (greedy) {
              if (ord >= 10u) {
                allow_pld = true;
                p_pld = 0.94f;
              } else if (ord >= 6u) {
                allow_pld = true;
                p_pld = from_gen ? 0.86f : 0.78f;
              } else if (ord == 5u) {
                allow_pld = true;
                p_pld = from_gen ? 0.55f : 0.40f;
              } else if (from_gen) {
                allow_pld = true;
                p_pld = 0.25f;
              } else if (allow_short_prompt_4gram) {
                allow_pld = true;
                p_pld = 0.45f;
              }
            } else {
              if (ord >= 10u) {
                allow_pld = true;
                p_pld = 0.65f;
              } else if (from_gen && ord >= 6u) {
                allow_pld = true;
                p_pld = 0.50f;
              } else if (allow_short_prompt_4gram && p.temperature <= 0.25f) {
                allow_pld = true;
                p_pld = 0.35f;
              }
            }
          } else {
            if (greedy) {
              if (ord >= 10u) {
                allow_pld = true;
                p_pld = 0.96f;
              } else if (ord >= 6u) {
                allow_pld = true;
                p_pld = 0.92f;
              } else if (ord == 5u) {
                allow_pld = true;
                p_pld = from_gen ? 0.80f : 0.65f;
              } else if (from_gen) {
                allow_pld = true;
                p_pld = 0.60f;
              } else if (allow_short_prompt_4gram) {
                allow_pld = true;
                p_pld = 0.88f;
              }
            } else {
              if (ord >= 10u) {
                allow_pld = true;
                p_pld = 0.82f;
              } else if (from_gen && ord >= 6u) {
                allow_pld = true;
                p_pld = 0.76f;
              } else if (allow_short_prompt_4gram && p.temperature <= 0.25f) {
                allow_pld = true;
                p_pld = 0.78f;
              }
            }
          }
        } else if (step_idx > 0u) {
          allow_pld = true;
          if (greedy) {
            if (ord >= 10u) {
              p_pld = 0.96f;
            } else if (ord >= 6u) {
              p_pld = 0.92f;
            } else if (ord == 5u) {
              p_pld = from_gen ? 0.80f : 0.65f;
            } else if (from_gen) {
              p_pld = 0.60f;
            } else {
              p_pld = !disable_short_4gram ? 0.88f : 0.75f;
            }
          } else {
            if (ord >= 10u) {
              p_pld = 0.82f;
            } else if (ord >= 6u) {
              p_pld = 0.76f;
            } else if (ord == 5u || from_gen) {
              p_pld = 0.68f;
            } else {
              p_pld = (p.temperature <= 0.25f) ? 0.74f : 0.55f;
            }
          }
        }

        if (allow_pld) {
          if (is_alt) {
            p_pld *= (step_idx == 0u) ? 0.72f : 0.92f;
          }
          const float nr = cur_reach * p_pld;
          parallel_push(ptok, cur_u, found_lat, next_pld_st, 1u, nr, nr,
                        cur_reach);
        }
      };

      if ((max_w > 1u) && (cur_d < max_d)) {
        if (cur_pld < pld_n) {
          const uint next_pld = (cur_pld + 1u < pld_n) ? (cur_pld + 1u) : 31u;
          push_pld_candidate(p.pld_tokens[cur_pld], cur_pld, next_pld,
                             p.pld_match_order, p.pld_from_generated != 0u,
                             false);
        }
        if (pld_alt_n > 0u && cur_pld == p.pld_alt_fork_depth) {
          const uint next_alt = (1u < pld_alt_n) ? 17u : 31u;
          push_pld_candidate(p.pld_alt_tokens[0], 0u, next_alt,
                             p.pld_alt_match_order,
                             p.pld_alt_from_generated != 0u, true);
        } else if (pld_alt_n > 0u && cur_pld >= 16u &&
                   cur_pld < 16u + pld_alt_n) {
          const uint alt_step = cur_pld - 16u;
          const uint next_alt =
              (alt_step + 1u < pld_alt_n) ? (16u + alt_step + 1u) : 31u;
          push_pld_candidate(p.pld_alt_tokens[alt_step], alt_step, next_alt,
                             p.pld_alt_match_order,
                             p.pld_alt_from_generated != 0u, true);
        }
      }
    } else {
      // [MODEL:Qwen3.8-27B] Stage 8 (WI8.3): Early 4-tier PLD x DFlash2 cross-corroboration.
      bool allow_pld = false;
      float p_pld = 0.0f;
      uint active_pld_tok = 0xffffffffu;
      int pld_found_lat = -1;
      uint pld_next_step = 31u;

      if ((max_w > 1u) && (cur_d < max_d) && (cur_pld < pld_n)) {
        const uint ptok = p.pld_tokens[cur_pld];
        if (ptok < p.vocab) {
          active_pld_tok = ptok;
          pld_next_step = (cur_pld + 1u < pld_n) ? (cur_pld + 1u) : 31u;
          const bool in_df_window = (cur_d < df_max_d && cur_d < 15u);
          if (in_df_window && top_k > 0u) {
            const uint hit_l = uint(static_cast<simd_vote::vote_t>(simd_ballot(
                lane < top_k &&
                selector_ids[ulong(cur_d + 1u) * p.top_k + lane] == ptok)));
            if (hit_l != 0u) {
              pld_found_lat = int(ctz(hit_l));
            }
          }
          const uint ord = p.pld_match_order;
          const bool from_gen = (p.pld_from_generated != 0u);
          const uint top1_id =
              df_ready ? tg_cand_id[greedy ? tg_order[0] : tg_best[0]]
                       : 0xffffffffu;
          const bool pld_in_df_top1 =
              df_ready && (pld_found_lat >= 0) && (top1_id == ptok);

          if (in_df_window && pld_found_lat >= 0 && pld_in_df_top1 &&
              ord >= 4u) {
            allow_pld = true;
            if (greedy) {
              p_pld = (cur_pld == 0u) ? ((ord >= 10u) ? 0.95f : 0.92f) : 0.96f;
            } else {
              p_pld = (cur_pld == 0u) ? ((ord >= 6u) ? 0.85f : 0.78f)
                                      : ((ord >= 6u) ? 0.92f : 0.86f);
            }
          } else if (in_df_window && pld_found_lat >= 0 && !pld_in_df_top1 &&
                     ord >= 4u) {
            if (!greedy && p.temperature > 0.25f && !from_gen && ord == 4u) {
              const float q_hit = tg_cand_p[uint(pld_found_lat)];
              if (df_ready && q_hit >= 0.03f) {
                allow_pld = true;
                p_pld = max(0.25f, q_hit);
              }
            } else {
              allow_pld = true;
              if (cur_pld == 0u) {
                if (greedy) {
                  p_pld = (ord >= 10u)
                              ? 0.94f
                              : ((ord >= 6u)
                                     ? (from_gen ? 0.88f : 0.82f)
                                     : ((ord == 5u) ? (from_gen ? 0.72f : 0.65f)
                                                    : (from_gen ? 0.58f : 0.52f)));
                } else {
                  p_pld = (ord >= 10u)
                              ? 0.78f
                              : ((ord >= 6u) ? (from_gen ? 0.68f : 0.55f)
                                             : (from_gen ? 0.45f : 0.42f));
                }
              } else {
                if (greedy) {
                  p_pld = (ord >= 10u)
                              ? 0.96f
                              : ((ord >= 6u)
                                     ? 0.93f
                                     : ((ord == 5u) ? (from_gen ? 0.86f : 0.82f)
                                                    : (from_gen ? 0.82f : 0.80f)));
                } else {
                  p_pld = (ord >= 10u)
                              ? 0.88f
                              : ((ord >= 6u) ? (from_gen ? 0.82f : 0.72f)
                                             : 0.72f);
                }
              }
            }
          } else if (in_df_window) {
            const bool allow_short_prompt_4gram =
                !disable_short_4gram && (p.base_kv_pos <= 8192u) &&
                (ord == 4u) && !from_gen;
            if (cur_pld == 0u) {
              if (greedy) {
                if (ord >= 10u) {
                  allow_pld = true;
                  p_pld = 0.94f;
                } else if (ord >= 6u) {
                  allow_pld = true;
                  p_pld = from_gen ? 0.86f : 0.78f;
                } else if (ord == 5u) {
                  allow_pld = true;
                  p_pld = from_gen ? 0.55f : 0.40f;
                } else if (from_gen) {
                  allow_pld = true;
                  p_pld = 0.25f;
                } else if (allow_short_prompt_4gram) {
                  allow_pld = true;
                  p_pld = 0.45f;
                }
              } else {
                if (ord >= 10u) {
                  allow_pld = true;
                  p_pld = 0.65f;
                } else if (from_gen && ord >= 6u) {
                  allow_pld = true;
                  p_pld = 0.50f;
                } else if (allow_short_prompt_4gram && p.temperature <= 0.25f) {
                  allow_pld = true;
                  p_pld = 0.35f;
                }
              }
            } else {
              if (greedy) {
                if (ord >= 10u) {
                  allow_pld = true;
                  p_pld = 0.96f;
                } else if (ord >= 6u) {
                  allow_pld = true;
                  p_pld = 0.92f;
                } else if (ord == 5u) {
                  allow_pld = true;
                  p_pld = from_gen ? 0.80f : 0.65f;
                } else if (from_gen) {
                  allow_pld = true;
                  p_pld = 0.60f;
                } else if (allow_short_prompt_4gram) {
                  allow_pld = true;
                  p_pld = 0.88f;
                }
              } else {
                if (ord >= 10u) {
                  allow_pld = true;
                  p_pld = 0.82f;
                } else if (from_gen && ord >= 6u) {
                  allow_pld = true;
                  p_pld = 0.76f;
                } else if (allow_short_prompt_4gram && p.temperature <= 0.25f) {
                  allow_pld = true;
                  p_pld = 0.78f;
                }
              }
            }
          } else if (cur_pld > 0u) {
            allow_pld = true;
            if (greedy) {
              if (ord >= 10u) {
                p_pld = 0.96f;
              } else if (ord >= 6u) {
                p_pld = 0.92f;
              } else if (ord == 5u) {
                p_pld = from_gen ? 0.80f : 0.65f;
              } else if (from_gen) {
                p_pld = 0.60f;
              } else {
                p_pld = !disable_short_4gram ? 0.88f : 0.75f;
              }
            } else {
              if (ord >= 10u) {
                p_pld = 0.82f;
              } else if (ord >= 6u) {
                p_pld = 0.76f;
              } else if (ord == 5u || from_gen) {
                p_pld = 0.68f;
              } else {
                p_pld = (p.temperature <= 0.25f) ? 0.74f : 0.55f;
              }
            }
          }
        }
      }

      // [MODEL:Qwen3.8-27B] Stage 8 (WI8.2): Logistic calibration + residual budget
      // deduction + cumulative calibrated child_score pushed for both reach and prio.
      const float pld_reserved = allow_pld ? clamp(p_pld, 0.0f, 0.95f) : 0.0f;
      if (df_ready) {
        const float alpha = 0.90f;
        const float d_eff =
            (cur_d <= 7u) ? float(cur_d) : (7.0f + 0.25f * float(cur_d - 7u));
        const float beta_d =
            -(0.10f + 0.45f * t_eff) - (0.04f + 0.10f * t_eff) * d_eff;
        if (lane < df_eff_mc) {
          const uint idx = greedy ? tg_order[lane] : tg_best[lane];
          const float q_c = clamp(tg_cand_p[idx], 1e-6f, 1.0f - 1e-6f);
          const float hat_a =
              1.0f / (1.0f + exp(-(alpha * log(q_c / (1.0f - q_c)) + beta_d)));
          tg_push_w[lane] = hat_a;
          tg_push_id[lane] = tg_cand_id[idx];
          tg_push_lat[lane] = int(idx);
        } else if (lane < 5u) {
          tg_push_w[lane] = 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
          float rem = max(0.0f, 1.0f - pld_reserved);
          float prev_sib_score = cur_reach;
          for (uint m = 0u; m < df_eff_mc; ++m) {
            const bool is_pld_tok =
                (allow_pld && tg_push_id[m] == active_pld_tok);
            const float avail = rem + (is_pld_tok ? pld_reserved : 0.0f);
            const float m_c = min(tg_push_w[m], avail);
            rem = max(0.0f,
                      rem - (is_pld_tok ? max(0.0f, m_c - pld_reserved) : m_c));
            const float child_score = min(prev_sib_score, cur_reach * m_c);
            prev_sib_score = child_score;
            tg_push_w[m] =
                (child_score >= 0.005f || (cur_u == 0u && m == 0u))
                    ? child_score
                    : 0.0f;
          }
          tg_push_cnt = df_eff_mc;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint push_n = tg_push_cnt;
        for (uint m = 0u; m < push_n; ++m) {
          const float cs = tg_push_w[m];
          if (cs > 0.0f) {
            parallel_push(tg_push_id[m], cur_u, tg_push_lat[m], 31u, 0u, cs,
                          cs, cur_reach);
          }
        }
      }

      if (allow_pld) {
        const float nr = cur_reach * p_pld;
        if (nr >= 0.005f || (cur_u == 0u && !df_ready)) {
          parallel_push(active_pld_tok, cur_u, pld_found_lat, pld_next_step, 1u,
                        nr, nr, cur_reach);
        }
      }
    }

    if (tg_tree_size < max_w) {
      const uint s0 = lane;
      const uint s1 = lane + 32u;
      const float p0 =
          ((tg_ent_meta[s0] & 0x8000u) != 0u) ? tg_ent_prio[s0] : -INFINITY;
      const float p1 =
          ((tg_ent_meta[s1] & 0x8000u) != 0u) ? tg_ent_prio[s1] : -INFINITY;
      float best_p = (p1 > p0) ? p1 : p0;
      uint best_q = (p1 > p0) ? s1 : s0;
      for (ushort mask = 16u; mask >= 1u; mask >>= 1u) {
        const float op = simd_shuffle_xor(best_p, mask);
        const uint oq = simd_shuffle_xor(best_q, mask);
        if (op > best_p || (op == best_p && oq < best_q)) {
          best_p = op;
          best_q = oq;
        }
      }
      if (lane == 0u) {
        if (isfinite(best_p) && best_q < 64u &&
            (tg_ent_meta[best_q] & 0x8000u) != 0u) {
          const uint meta = tg_ent_meta[best_q];
          tg_ent_meta[best_q] = 0u;
          tg_ent_prio[best_q] = -INFINITY;
          const uint parent_idx = meta & 0xFu;
          const uint lat_u = (meta >> 4u) & 0x1Fu;
          const uint pld_st = (meta >> 9u) & 0x1Fu;
          const uint is_p = (meta >> 14u) & 1u;
          const uint nidx = tg_tree_size++;
          tg_tok[nidx] = tg_ent_tok[best_q];
          tg_parent[nidx] = parent_idx;
          tg_depth[nidx] = tg_depth[parent_idx] + 1u;
          tg_anc[nidx] = tg_anc[parent_idx] | (1u << nidx);
          tg_reach[nidx] = tg_ent_reach[best_q];
          tg_lat_idx[nidx] = (lat_u < 16u) ? int(lat_u) : -1;
          tg_pld_step[nidx] = pld_st;
          tg_is_pld[nidx] = is_p;
          tg_cur_u = nidx;
          tg_continue = (tg_tree_size < max_w) ? 1u : 0u;
        } else {
          tg_continue = 0u;
        }
      }
    } else if (lane == 0u) {
      tg_continue = 0u;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_continue == 0u)
      break;
  }

  const uint final_sz = tg_tree_size;
  if (lane < 16u) {
    const bool live = (lane < final_sz);
    const uint depth = live ? tg_depth[lane] : 1u;
    const uint tok = live ? tg_tok[lane] : tg_tok[0];
    const ushort par = live ? ushort(tg_parent[lane]) : ushort(0u);
    const uint anc = live ? tg_anc[lane] : (1u | (1u << lane));
    qwen_tokens[lane] = tok;
    tree_rows[lane] = SpecTreeRow{anc, par, ushort(depth)};
    qwen_rope_pos[lane] = p.base_rope_pos + depth;
    qwen_kv_pos[lane] = p.base_kv_pos + lane;
    CoupledVerifyRow sr;
    sr.seed = p.seed;
    sr.position = ulong(p.base_rope_pos) + ulong(depth) + 1ul;
    sr.purpose = p.purpose;
    sr.top_k = p.sample_top_k;
    sr.temperature = p.temperature;
    sr.top_p = p.top_p;
    sr.valid = live ? 1u : 0u;
    sr.min_p = p.min_p;
    sr.reserved = 0u;
    verify_sample_rows[lane] = sr;
  }
  if (lane == 0u) {
    uint pld_cnt = 0u;
    uint df_cnt = 0u;
    for (uint r = 1u; r < final_sz; ++r) {
      if (tg_is_pld[r] != 0u)
        ++pld_cnt;
      else
        ++df_cnt;
    }
    tree_meta[0] = final_sz;
    tree_meta[1] = df_cnt;
    tree_meta[2] = pld_cnt;
    tree_meta[3] = (p.anchor >= p.vocab) ? 1u : 0u;
  }
}

struct CoupledVerifyTreeSelectParams {
  uint max_emit;
  uint vocab;
  uint pad0;
  uint pad1;
};

// [MODEL:Qwen4-35B-A3B] Stage 5.5 (P0-Tree): Single-pass DFlash2 (width=8) +
// TreeSuffixAutomaton 16-row hybrid tree builder with Splash tree_expand
// capped frontier growth & Plackett-Luce Gumbel without-replacement draws
// (zero qr/left_u sibling inflation and zero q_T distortion for Option A).
inline float q4_tree_calib_est(float q_prob, uint pos, float slope,
                               constant float *intercepts) {
  const float q = clamp(q_prob, 1e-5f, 1.0f - 1e-5f);
  const float lq = log(q / (1.0f - q));
  const uint p_idx = min(pos, 7u);
  const float z = clamp(fma(slope, lq, intercepts[p_idx]), -16.0f, 16.0f);
  return 1.0f / (1.0f + exp(-z));
}

template <uint MaxPos>
inline void q4_tree_expand_node_ex(
    uint u, uint top_k, uint dflash_positions, uint active_w, uint vocab,
    bool is_greedy, bool use_r6_opt, float inv_temp, ulong seed, uint step_index,
    uint suffix_len, float suffix_rate, float slope, constant float *intercepts,
    uint lane, device const float *selector_scores,
    device const float *edge_energies, device uint *tree_cand_ids,
    device float *tree_cand_q, threadgroup const ushort *tg_depth,
    threadgroup const uint *tg_sel_idx, threadgroup const uchar *tg_on_suffix,
    threadgroup const float *tg_reach, threadgroup const uint *tg_sel_ids,
    threadgroup const uint *tg_suf_tok, threadgroup uint *tg_cand_toks,
    threadgroup uchar *tg_cand_live, threadgroup float *f_score,
    threadgroup float *f_reach, threadgroup float *f_q,
    threadgroup float *f_est, threadgroup float *f_cap, threadgroup uint *f_tok,
    threadgroup uint *f_meta, threadgroup uint &f_count) {
  const uint d = uint(tg_depth[u]);
  if (d >= dflash_positions || (d + 1u) >= MaxPos) {
    return;
  }

  const uint sel_idx_u = tg_sel_idx[u];
  const bool use_edge = (sel_idx_u < 16u);
  float raw_logit = -INFINITY;
  uint c_tok = 0xFFFFFFFFu;
  if (lane < top_k) {
    c_tok = tg_sel_ids[(d + 1u) * 16u + (lane & 15u)];
    if (c_tok < vocab) {
      raw_logit = use_edge
                      ? edge_energies[(ulong(d) * 16ul + sel_idx_u) * 16ul + lane]
                      : selector_scores[ulong(d + 1u) * top_k + lane];
    }
    if (!metal::isfinite(raw_logit)) {
      raw_logit = -INFINITY;
    }
  }
  const bool pre_live =
      (lane < top_k) && (c_tok < vocab) && metal::isfinite(raw_logit);
  if (lane < 16u) {
    tg_cand_toks[lane] = c_tok;
    tg_cand_live[lane] = pre_live ? 1 : 0;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  if (pre_live) {
    for (uint j = 0u; j < lane; ++j) {
      if (tg_cand_live[j] != 0 && tg_cand_toks[j] == c_tok) {
        raw_logit = -INFINITY;
        c_tok = 0xFFFFFFFFu;
        break;
      }
    }
  }

  float l_val =
      (lane < top_k && metal::isfinite(raw_logit)) ? (raw_logit * inv_temp)
                                                   : -INFINITY;
  if (!metal::isfinite(l_val) && l_val > 0.0f) {
    l_val = -INFINITY;
  }
  const float max_l = simd_max(l_val);
  const float w_val =
      (lane < top_k && metal::isfinite(l_val) && metal::isfinite(max_l))
          ? exp(clamp(l_val - max_l, -40.0f, 0.0f))
          : 0.0f;
  const float sum_w = max(simd_sum(w_val), 1e-20f);
  const float q_draft =
      (lane < top_k && metal::isfinite(l_val)) ? (w_val / sum_w) : 0.0f;
  const bool cand_live =
      (lane < top_k) && (c_tok < vocab) && (q_draft > 1e-9f);

  if (u < active_w && lane < 20u) {
    tree_cand_ids[ulong(u) * 20ul + lane] = cand_live ? c_tok : 0xFFFFFFFFu;
    tree_cand_q[ulong(u) * 20ul + lane] = cand_live ? q_draft : 0.0f;
  }

  float est_lane = 0.0f;
  float k_val = -INFINITY;
  if (cand_live) {
    est_lane = q4_tree_calib_est(q_draft, d + 1u, slope, intercepts);
    if (!is_greedy) {
      const float u_rng = position_uniform(
          seed, ulong(step_index) * 16ul + ulong(u), c_tok, 0x5134474d424cul);
      k_val = log(q_draft) - log(-log(u_rng));
    } else {
      k_val = q_draft;
    }
  }

  uint chain_tok = 0xFFFFFFFFu;
  float chain_rate = 0.0f;
  const bool look_chain =
      (suffix_rate > 1e-6f) && (tg_on_suffix[u] != 0) && (d < suffix_len) && (d < 16u);
  const uint s_tok = look_chain ? tg_suf_tok[d] : 0xFFFFFFFFu;
  if (s_tok < vocab) {
    chain_tok = s_tok;
    chain_rate = suffix_rate;
  }

  const uint c_tok_lane = cand_live ? c_tok : 0xFFFFFFFFu;
  const float q_lane = cand_live ? q_draft : 0.0f;
  uint taken = 0u;
  float bound = tg_reach[u];
  float left = max(0.0f, 1.0f - chain_rate);
  float reserved = chain_rate;
  bool joined_suffix = false;
  const uint edge_base = f_count;
  uint edge_added = 0u;
  for (uint ch = 0u; ch < 4u; ++ch) {
    const float open_k = (cand_live && (taken & (1u << lane)) == 0u) ? k_val : -INFINITY;
    const float best_k = simd_max(open_k);
    if (!(best_k > -INFINITY)) {
      break;
    }
    const uint drawn =
        simd_min((cand_live && open_k == best_k) ? lane : 32u);
    if (drawn >= top_k) {
      break;
    }
    taken |= (1u << drawn);
    const uint d_tok = simd_shuffle(c_tok_lane, ushort(drawn));
    const float q_drawn = simd_shuffle(q_lane, ushort(drawn));
    const float est_drawn = simd_shuffle(est_lane, ushort(drawn));
    const bool joins_chain = (chain_rate > 0.0f && d_tok == chain_tok);
    if (joins_chain) {
      joined_suffix = true;
    }
    const float cap = clamp(joins_chain ? (left + reserved) : left, 0.0f, 1.0f);
    const float own = joins_chain ? min(max(est_drawn, reserved), cap)
                                  : min(est_drawn, cap);
    left = max(0.0f, cap - own);
    if (joins_chain) {
      reserved = 0.0f;
    }
    const float raw_reach = tg_reach[u] * own;
    bound = min(bound, raw_reach);
    const float score_val = use_r6_opt ? raw_reach : bound;
    if (lane == 0u && score_val > 1e-6f && own > 1e-6f && f_count < 64u) {
      const uint e = f_count++;
      f_score[e] = score_val;
      f_reach[e] = raw_reach;
      f_q[e] = q_drawn;
      f_est[e] = own;
      f_cap[e] = cap;
      f_tok[e] = d_tok;
      f_meta[e] = (u & 0x1Fu) | ((drawn & 0x1Fu) << 8u) |
                  ((ch & 0x7u) << 21u) | (joins_chain ? 0x40000000u : 0u);
      ++edge_added;
    }
  }
  // [MODEL:Qwen4-35B-A3B] Stage 5.5 R6: Isotonic upper-concave-envelope prefix
  // priorities preserve strict ch=0..3 Option-A ordering without crushing a
  // high-probability ch=1 subtree behind a noisy low-prob ch=0 Gumbel draw.
  if (use_r6_opt && lane == 0u && edge_added > 1u) {
    float prev_prio = INFINITY;
    for (uint c = 0u; c < edge_added; ++c) {
      float sum_g = 0.0f;
      float best_avg = 0.0f;
      for (uint j = c; j < edge_added; ++j) {
        sum_g += f_reach[edge_base + j];
        best_avg = max(best_avg, sum_g / float(j - c + 1u));
      }
      const float prio = min(prev_prio, best_avg);
      f_score[edge_base + c] = prio;
      prev_prio = prio;
    }
  }
  if (lane == 0u && chain_tok < vocab && !joined_suffix && reserved > 1e-6f &&
      f_count < 64u) {
    const float extra_bound = tg_reach[u] * reserved;
    if (extra_bound > 1e-6f) {
      const uint e = f_count++;
      f_score[e] = extra_bound;
      f_reach[e] = extra_bound;
      f_q[e] = -1.0f;
      f_est[e] = reserved;
      f_cap[e] = reserved;
      f_tok[e] = chain_tok;
      f_meta[e] = (u & 0x1Fu) | (31u << 8u) | (7u << 21u) | 0x40000000u | 0x20000000u;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_q4_build_hybrid_tree16(
    device const uint *selector_ids [[buffer(0)]],
    device const float *selector_scores [[buffer(1)]],
    device const float *edge_energies [[buffer(2)]],
    device const uint *suffix_tokens [[buffer(3)]],
    device const float *suffix_scores [[buffer(4)]],
    device uint *tree_tokens [[buffer(5)]],
    device SpecTreeRow *tree_rows [[buffer(6)]],
    device uint *tree_meta [[buffer(7)]],
    device Qwen4TreeNodeObs *tree_obs [[buffer(8)]],
    device CoupledVerifyRow *verify_rows [[buffer(9)]],
    device uint *tree_cand_ids [[buffer(10)]],
    device float *tree_cand_q [[buffer(11)]],
    constant Qwen4HybridTreeBuildParams &p [[buffer(12)]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint tg_tok[16];
  threadgroup uint tg_sel_idx[16];
  threadgroup ushort tg_parent[16];
  threadgroup ushort tg_depth[16];
  threadgroup uint tg_anc[16];
  threadgroup float tg_reach[16];
  threadgroup uchar tg_on_suffix[16];
  threadgroup uint tg_sel_ids[8u * 16u];
  threadgroup uint tg_suf_tok[16];
  threadgroup uint tg_cand_toks[16];
  threadgroup uchar tg_cand_live[16];
  threadgroup float f_score[64];
  threadgroup float f_reach[64];
  threadgroup float f_q[64];
  threadgroup float f_est[64];
  threadgroup float f_cap[64];
  threadgroup uint f_tok[64];
  threadgroup uint f_meta[64];
  threadgroup uint f_count;

  (void)suffix_scores;
  const uint anchor = p.anchor;
  const uint base_pos = p.base_pos;
  const uint top_k = min(max(p.selector_top_k, 1u), 16u);
  const uint deepest = clamp(
      p.max_tree_depth != 0u ? p.max_tree_depth : 15u, 1u, 15u);
  const uint dflash_positions =
      min(min(deepest, 7u), clamp(p.max_depth, 2u, 8u) - 1u);
  const uint raw_max_rows = p.max_rows & 0xFFFFu;
  const bool use_r6_opt = ((p.max_rows & 0x80000000u) == 0u);
  const uint max_rows = clamp(raw_max_rows, 1u, 16u);
  const uint active_w = clamp(p.tree_width, 1u, max_rows);
  const bool is_greedy = (p.greedy != 0u) || (p.temp <= 0.0f);
  const float inv_temp = is_greedy ? 1.0f : (1.0f / max(p.temp, 1e-4f));
  const ulong seed = (ulong(p.seed_hi) << 32) | ulong(p.seed_lo);
  const uint vocab = max(p.draft_vocab_size, 1u);
  const bool has_suf = (p.suffix_len > 0u) && (p.suffix_prior_weight > 1e-6f);
  const float suffix_rate =
      has_suf ? clamp(p.suffix_prior_weight, 0.0f, p.suffix_prior_cap) : 0.0f;

  if (lane < 16u) {
    tg_tok[lane] = 0u;
    tg_sel_idx[lane] = 16u;
    tg_parent[lane] = 0u;
    tg_depth[lane] = 0u;
    tg_anc[lane] = 0u;
    tg_reach[lane] = 0.0f;
    tg_on_suffix[lane] = 0;
    tg_suf_tok[lane] = (has_suf && lane < p.suffix_len) ? suffix_tokens[lane] : 0xFFFFFFFFu;
  }
  f_score[lane] = -INFINITY;
  f_score[lane + 32u] = -INFINITY;
  f_reach[lane] = 0.0f;
  f_reach[lane + 32u] = 0.0f;
  for (uint d_row = 0u; d_row <= dflash_positions && d_row < 8u; ++d_row) {
    if (lane < 16u) {
      tg_sel_ids[d_row * 16u + lane] =
          (lane < top_k) ? selector_ids[ulong(d_row) * top_k + lane]
                         : 0xFFFFFFFFu;
    }
  }
  for (uint r = 0u; r < active_w; ++r) {
    if (lane < 20u) {
      tree_cand_ids[ulong(r) * 20ul + lane] = 0xFFFFFFFFu;
      tree_cand_q[ulong(r) * 20ul + lane] = 0.0f;
    }
  }
  if (lane == 0u) {
    f_count = 0u;
    tg_tok[0] = anchor;
    tg_sel_idx[0] = 0u;
    tg_parent[0] = 0u;
    tg_depth[0] = 0u;
    tg_anc[0] = 1u;
    tg_reach[0] = 1.0f;
    tg_on_suffix[0] = has_suf ? 1 : 0;

    tree_tokens[0] = anchor;
    tree_rows[0] = SpecTreeRow{1u, 0, 0};
    tree_obs[0] = Qwen4TreeNodeObs{1.0f, 1.0f, 1.0f, 0x80000000u};
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  if (dflash_positions > 0u) {
    q4_tree_expand_node_ex<8u>(
        0u, top_k, dflash_positions, active_w, vocab, is_greedy, use_r6_opt,
        inv_temp, seed, p.step_index, p.suffix_len, suffix_rate, p.calib_slope,
        p.calib_intercepts, lane, selector_scores, edge_energies, tree_cand_ids,
        tree_cand_q, tg_depth, tg_sel_idx, tg_on_suffix, tg_reach, tg_sel_ids,
        tg_suf_tok, tg_cand_toks, tg_cand_live, f_score, f_reach, f_q, f_est,
        f_cap, f_tok, f_meta, f_count);
  }

  uint made = 1u;
  for (uint iter = 0u; iter < 48u; ++iter) {
    if (made >= max_rows) {
      break;
    }
    const float s0 = f_score[lane];
    const float s1 = f_score[lane + 32u];
    float best_sc = (s1 > s0) ? s1 : s0;
    uint best_e = (s1 > s0) ? (lane + 32u) : lane;
    for (ushort mask = 16u; mask >= 1u; mask >>= 1u) {
      const float o_sc = simd_shuffle_xor(best_sc, mask);
      const uint o_e = simd_shuffle_xor(best_e, mask);
      if (o_sc > best_sc || (o_sc == best_sc && o_e < best_e)) {
        best_sc = o_sc;
        best_e = o_e;
      }
    }
    if (!(best_sc > 0.0f) || best_e >= 64u) {
      break;
    }

    const uint meta = f_meta[best_e];
    const float fq = f_q[best_e];
    const float fest = f_est[best_e];
    const float fcap = f_cap[best_e];
    const uint tok = f_tok[best_e];
    const uint chosen_u = meta & 0x1Fu;
    const uint chosen_c = (meta >> 8u) & 0x1Fu;
    const uint draw_ord = (meta >> 21u) & 0x7u;
    const bool suf_only = (meta & 0x20000000u) != 0u;

    const uint same_mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(
        lane >= 1u && lane < made &&
        uint(tg_parent[lane & 15u]) == chosen_u &&
        tg_tok[lane & 15u] == tok)));
    if (same_mask != 0u) {
      if (lane == 0u) {
        f_score[best_e] = -INFINITY;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      continue;
    }

    const uint r = made++;
    const uint d1 = uint(tg_depth[chosen_u]) + 1u;
    const uint anc = tg_anc[chosen_u] | (1u << r);
    const uint sel_mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(
        (d1 <= dflash_positions) && (d1 < 8u) && (lane < top_k) &&
        (tg_sel_ids[d1 * 16u + (lane & 15u)] == tok))));
    const uint sel_idx = (sel_mask != 0u) ? ctz(sel_mask) : 16u;
    const bool on_suf = (tg_on_suffix[chosen_u] != 0) &&
                        ((d1 - 1u) < p.suffix_len) &&
                        ((d1 - 1u) < 16u) &&
                        (tok == tg_suf_tok[d1 - 1u]);
    if (lane == 0u) {
      f_score[best_e] = -INFINITY;
      tg_tok[r] = tok;
      tg_sel_idx[r] = sel_idx;
      tg_parent[r] = ushort(chosen_u);
      tg_depth[r] = ushort(d1);
      tg_anc[r] = anc;
      tg_reach[r] = use_r6_opt ? f_reach[best_e] : best_sc;
      tg_on_suffix[r] = on_suf ? 1 : 0;

      tree_tokens[r] = tok;
      tree_rows[r] = SpecTreeRow{anc, ushort(chosen_u), ushort(d1)};
      tree_obs[r] = Qwen4TreeNodeObs{
          fq, fest, fcap,
          (d1 & 0x1Fu) | ((chosen_u & 0x1Fu) << 8u) |
              ((chosen_c & 0x1Fu) << 16u) | ((draw_ord & 0x7u) << 21u) |
              (suf_only ? 0x20000000u : 0u) |
              (on_suf ? 0x40000000u : 0u) | 0x80000000u};
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (d1 < dflash_positions) {
      q4_tree_expand_node_ex<8u>(
          r, top_k, dflash_positions, active_w, vocab, is_greedy, use_r6_opt,
          inv_temp, seed, p.step_index, p.suffix_len, suffix_rate, p.calib_slope,
          p.calib_intercepts, lane, selector_scores, edge_energies,
          tree_cand_ids, tree_cand_q, tg_depth, tg_sel_idx, tg_on_suffix,
          tg_reach, tg_sel_ids, tg_suf_tok, tg_cand_toks, tg_cand_live,
          f_score, f_reach, f_q, f_est, f_cap, f_tok, f_meta, f_count);
    } else if (on_suf && has_suf && d1 < deepest && d1 < p.suffix_len &&
               d1 < 16u) {
      if (lane == 0u && f_count < 64u) {
        const uint s_tok = tg_suf_tok[d1];
        if (s_tok < vocab) {
          const float extra_bound = tg_reach[r] * suffix_rate;
          if (extra_bound > 1e-6f) {
            const uint e = f_count++;
            f_score[e] = extra_bound;
            f_reach[e] = extra_bound;
            f_q[e] = -1.0f;
            f_est[e] = suffix_rate;
            f_cap[e] = suffix_rate;
            f_tok[e] = s_tok;
            f_meta[e] = (r & 0x1Fu) | (31u << 8u) | (7u << 21u) |
                        0x40000000u | 0x20000000u;
          }
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (lane >= made && lane < max_rows) {
    const uint pad_anc = 1u | (1u << lane);
    tg_tok[lane] = anchor;
    tg_sel_idx[lane] = 16u;
    tg_parent[lane] = 0u;
    tg_depth[lane] = 1u;
    tg_anc[lane] = pad_anc;
    tg_reach[lane] = 0.0f;
    tg_on_suffix[lane] = 0;

    tree_tokens[lane] = anchor;
    tree_rows[lane] = SpecTreeRow{pad_anc, 0, 1};
    tree_obs[lane] = Qwen4TreeNodeObs{0.0f, 0.0f, 0.0f, 1u};
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  if (lane < 16u) {
    CoupledVerifyRow vr{};
    vr.seed = seed;
    vr.position = ulong(base_pos) + ulong(tg_depth[lane]);
    vr.purpose = 0x5134545245453136ul;
    vr.top_k = p.sample_top_k;
    vr.temperature = is_greedy ? 0.0f : p.temp;
    vr.top_p = p.top_p;
    vr.valid = (lane < active_w) ? 1u : 0u;
    vr.min_p = p.min_p;
    vr.reserved = is_greedy ? 0u : 1u;
    verify_rows[lane] = vr;
  }
  if (lane == 0u) {
    tree_meta[0] = active_w;
    tree_meta[1] = max(dflash_positions + 1u, min(deepest + 1u, 16u));
    tree_meta[2] = anchor;
    tree_meta[3] = is_greedy ? 1u : 0u;
  }
}

// [MODEL:Muse-Glimmer-1.5-30B] Stage 4: Native block_size=16 (dflash_positions<=15)
// [MODEL:Muse-Glimmer-1.5-30B] Stage 5.5 (Step 3.2): 16-depth Muse logistic
// calibration + secondary pld_alt fork for lossless SpecInfer Tree Option A
// (LookupAgreement removed after negative S5.5 A/B).
inline float muse_tree_calib_est16(float q_prob, uint pos, float slope,
                                   threadgroup const float *intercepts16) {
  const float q = clamp(q_prob, 1e-5f, 1.0f - 1e-5f);
  const float lq = log(q / (1.0f - q));
  const uint p_idx = min(pos, 15u);
  const float z = clamp(fma(slope, lq, intercepts16[p_idx]), -16.0f, 16.0f);
  return 1.0f / (1.0f + exp(-z));
}

inline void muse_tree_expand_node_16(
    uint u, uint top_k, uint dflash_positions, uint active_w, uint vocab,
    bool is_greedy, bool use_r6_opt, float inv_temp, float raw_temp, ulong seed,
    uint step_index, uint suffix_len, uint suffix_order, uint suffix_emp_packed,
    float suffix_rate, float suffix_cap, float slope,
    constant float *intercepts8, threadgroup const float *intercepts16,
    uint s55_flags, bool pld_from_gen, bool in_thinking, uint pld_alt_count,
    uint pld_alt_fork_depth, uint pld_alt_order, bool pld_alt_from_gen,
    uint lane, device const float *selector_scores,
    device const float *edge_energies, device uint *tree_cand_ids,
    device float *tree_cand_q, threadgroup const ushort *tg_depth,
    threadgroup const uint *tg_sel_idx, threadgroup const uchar *tg_on_suffix,
    threadgroup const uchar *tg_alt_step, threadgroup const float *tg_reach,
    threadgroup const uint *tg_sel_ids, threadgroup const uint *tg_suf_tok,
    threadgroup const uint *tg_alt_tok, threadgroup uint *tg_cand_toks,
    threadgroup uchar *tg_cand_live, threadgroup float *f_score,
    threadgroup float *f_reach, threadgroup float *f_q,
    threadgroup float *f_est, threadgroup float *f_cap, threadgroup uint *f_tok,
    threadgroup uint *f_meta, threadgroup uint &f_count) {
  const uint d = uint(tg_depth[u]);
  if (d >= dflash_positions || (d + 1u) >= 16u) {
    return;
  }

  const bool use_calib16 = (s55_flags & 1u) != 0u;
  const bool use_pld_alt = (s55_flags & 4u) != 0u;

  const uint sel_idx_u = tg_sel_idx[u];
  const bool use_edge = (sel_idx_u < 16u);
  float raw_logit = -INFINITY;
  uint c_tok = 0xFFFFFFFFu;
  if (lane < top_k) {
    c_tok = tg_sel_ids[(d + 1u) * 16u + (lane & 15u)];
    if (c_tok < vocab) {
      raw_logit = use_edge
                      ? edge_energies[(ulong(d) * 16ul + sel_idx_u) * 16ul + lane]
                      : selector_scores[ulong(d + 1u) * top_k + lane];
    }
    if (!metal::isfinite(raw_logit)) {
      raw_logit = -INFINITY;
    }
  }
  const bool pre_live =
      (lane < top_k) && (c_tok < vocab) && metal::isfinite(raw_logit);
  if (lane < 16u) {
    tg_cand_toks[lane] = c_tok;
    tg_cand_live[lane] = pre_live ? 1 : 0;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  if (pre_live) {
    for (uint j = 0u; j < lane; ++j) {
      if (tg_cand_live[j] != 0 && tg_cand_toks[j] == c_tok) {
        raw_logit = -INFINITY;
        c_tok = 0xFFFFFFFFu;
        break;
      }
    }
  }

  float l_val =
      (lane < top_k && metal::isfinite(raw_logit)) ? (raw_logit * inv_temp)
                                                   : -INFINITY;
  if (!metal::isfinite(l_val) && l_val > 0.0f) {
    l_val = -INFINITY;
  }
  const float max_l = simd_max(l_val);
  const float w_val =
      (lane < top_k && metal::isfinite(l_val) && metal::isfinite(max_l))
          ? exp(clamp(l_val - max_l, -40.0f, 0.0f))
          : 0.0f;
  const float sum_w = max(simd_sum(w_val), 1e-20f);
  const float q_draft =
      (lane < top_k && metal::isfinite(l_val)) ? (w_val / sum_w) : 0.0f;
  const bool cand_live =
      (lane < top_k) && (c_tok < vocab) && (q_draft > 1e-9f);

  if (u < active_w && lane < 20u) {
    tree_cand_ids[ulong(u) * 20ul + lane] = cand_live ? c_tok : 0xFFFFFFFFu;
    tree_cand_q[ulong(u) * 20ul + lane] = cand_live ? q_draft : 0.0f;
  }

  const uint live_mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(cand_live)));
  const bool has_df_dist = (live_mask != 0u);
  const float best_q_df = simd_max(cand_live ? q_draft : -INFINITY);
  const uint top1_lane =
      has_df_dist ? simd_min((cand_live && q_draft == best_q_df) ? lane : 32u)
                  : 32u;
  const uint top1_tok =
      (top1_lane < 32u) ? simd_shuffle(c_tok, ushort(top1_lane)) : 0xFFFFFFFFu;

  float est_lane = 0.0f;
  float k_val = -INFINITY;
  if (cand_live) {
    est_lane = use_calib16
                   ? muse_tree_calib_est16(q_draft, d + 1u, slope, intercepts16)
                   : q4_tree_calib_est(q_draft, d + 1u, slope, intercepts8);
    if (!is_greedy) {
      const float u_rng = position_uniform(
          seed, ulong(step_index) * 16ul + ulong(u), c_tok, 0x5134474d424cul);
      k_val = log(q_draft) - log(-log(u_rng));
    } else {
      k_val = q_draft;
    }
  }

  const uchar on_flags = tg_on_suffix[u];
  const bool on_prim = (on_flags & 1u) != 0u;
  const bool on_alt = (on_flags & 2u) != 0u;

  uint chain_tok = 0xFFFFFFFFu;
  float chain_rate = 0.0f;
  if (on_prim && (d < suffix_len) && (d < 16u)) {
    const uint s_tok = tg_suf_tok[d];
    if (s_tok < vocab && suffix_rate > 1e-6f) {
      chain_tok = s_tok;
      chain_rate = suffix_rate;
    }
  }

  const uint c_tok_lane = cand_live ? c_tok : 0xFFFFFFFFu;
  const float q_lane = cand_live ? q_draft : 0.0f;
  uint taken = 0u;
  float bound = tg_reach[u];
  float left = max(0.0f, 1.0f - chain_rate);
  float reserved = chain_rate;
  bool joined_suffix = false;
  const uint edge_base = f_count;
  uint edge_added = 0u;
  for (uint ch = 0u; ch < 4u; ++ch) {
    const float open_k =
        (cand_live && (taken & (1u << lane)) == 0u) ? k_val : -INFINITY;
    const float best_k = simd_max(open_k);
    if (!(best_k > -INFINITY)) {
      break;
    }
    const uint drawn =
        simd_min((cand_live && open_k == best_k) ? lane : 32u);
    if (drawn >= top_k) {
      break;
    }
    taken |= (1u << drawn);
    const uint d_tok = simd_shuffle(c_tok_lane, ushort(drawn));
    const float q_drawn = simd_shuffle(q_lane, ushort(drawn));
    const float est_drawn = simd_shuffle(est_lane, ushort(drawn));
    const bool joins_chain = (chain_rate > 0.0f && d_tok == chain_tok);
    if (joins_chain) {
      joined_suffix = true;
    }
    const float cap = clamp(joins_chain ? (left + reserved) : left, 0.0f, 1.0f);
    const float own = joins_chain ? min(max(est_drawn, reserved), cap)
                                  : min(est_drawn, cap);
    left = max(0.0f, cap - own);
    if (joins_chain) {
      reserved = 0.0f;
    }
    const float raw_reach = tg_reach[u] * own;
    bound = min(bound, raw_reach);
    const float score_val = use_r6_opt ? raw_reach : bound;
    if (lane == 0u && score_val > 1e-6f && own > 1e-6f && f_count < 64u) {
      const uint e = f_count++;
      f_score[e] = score_val;
      f_reach[e] = raw_reach;
      f_q[e] = q_drawn;
      f_est[e] = own;
      f_cap[e] = cap;
      f_tok[e] = d_tok;
      f_meta[e] = (u & 0x1Fu) | ((drawn & 0x1Fu) << 8u) |
                  ((ch & 0x7u) << 21u) | (joins_chain ? 0x40000000u : 0u);
      ++edge_added;
    }
  }
  if (use_r6_opt && lane == 0u && edge_added > 1u) {
    float prev_prio = INFINITY;
    for (uint c = 0u; c < edge_added; ++c) {
      float sum_g = 0.0f;
      float best_avg = 0.0f;
      for (uint j = c; j < edge_added; ++j) {
        sum_g += f_reach[edge_base + j];
        best_avg = max(best_avg, sum_g / float(j - c + 1u));
      }
      const float prio = min(prev_prio, best_avg);
      f_score[edge_base + c] = prio;
      prev_prio = prio;
    }
  }
  if (lane == 0u && chain_tok < vocab && !joined_suffix && reserved > 1e-6f &&
      f_count < 64u) {
    const float extra_bound = tg_reach[u] * reserved;
    if (extra_bound > 1e-6f) {
      const uint e = f_count++;
      f_score[e] = extra_bound;
      f_reach[e] = extra_bound;
      f_q[e] = -1.0f;
      f_est[e] = reserved;
      f_cap[e] = reserved;
      f_tok[e] = chain_tok;
      f_meta[e] = (u & 0x1Fu) | (31u << 8u) | (7u << 21u) | 0x40000000u |
                  0x20000000u;
    }
  }

  // Secondary PLD fork (suffix-only, never mutates tree_cand_ids / tree_cand_q).
  if (use_pld_alt && pld_alt_count > 0u) {
    uint alt_tok = 0xFFFFFFFFu;
    uint alt_step_next = 0u;
    if (on_prim && d == pld_alt_fork_depth) {
      alt_tok = tg_alt_tok[0];
      alt_step_next = 1u;
    } else if (on_alt) {
      const uint cur_a = uint(tg_alt_step[u]);
      if (cur_a < pld_alt_count && cur_a < 16u) {
        alt_tok = tg_alt_tok[cur_a];
        alt_step_next = cur_a + 1u;
      }
    }
    if (alt_tok < vocab && alt_tok != chain_tok) {
      const float pr = (d == 0u ? 0.72f : 0.92f) * suffix_rate;
      if (lane == 0u && pr > 1e-6f && f_count < 64u) {
        const float extra_bound = tg_reach[u] * pr;
        if (extra_bound > 1e-6f) {
          const uint e = f_count++;
          f_score[e] = extra_bound;
          f_reach[e] = extra_bound;
          f_q[e] = -1.0f;
          f_est[e] = pr;
          f_cap[e] = pr;
          f_tok[e] = alt_tok;
          f_meta[e] = (u & 0x1Fu) | (31u << 8u) | (7u << 21u) |
                      ((alt_step_next & 0xFu) << 24u) | 0x20000000u |
                      0x10000000u; // bit28: internal is_alt marker
        }
      }
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
}

// 16-row hybrid DFlash2 + TreeSuffixAutomaton builder for lossless Tree Option A.
// Writes qwen_rope_pos[lane] = base_pos + depth[lane] at buffer(12) for split
// RoPE vs KV-slot append in omlx_m5_muse_qk_norm_scale_rope_kv_append_bf16.
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_muse_build_hybrid_tree16_option_a(
    device const uint *selector_ids [[buffer(0)]],
    device const float *selector_scores [[buffer(1)]],
    device const float *edge_energies [[buffer(2)]],
    device const uint *suffix_tokens [[buffer(3)]],
    device const float *suffix_scores [[buffer(4)]],
    device uint *tree_tokens [[buffer(5)]],
    device SpecTreeRow *tree_rows [[buffer(6)]],
    device uint *tree_meta [[buffer(7)]],
    device Qwen4TreeNodeObs *tree_obs [[buffer(8)]],
    device CoupledVerifyRow *verify_rows [[buffer(9)]],
    device uint *tree_cand_ids [[buffer(10)]],
    device float *tree_cand_q [[buffer(11)]],
    device uint *qwen_rope_pos [[buffer(12)]],
    constant Qwen4HybridTreeBuildParams &p [[buffer(13)]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint tg_tok[16];
  threadgroup uint tg_sel_idx[16];
  threadgroup ushort tg_parent[16];
  threadgroup ushort tg_depth[16];
  threadgroup uint tg_anc[16];
  threadgroup float tg_reach[16];
  threadgroup uchar tg_on_suffix[16];
  threadgroup uchar tg_alt_step[16];
  threadgroup uint tg_sel_ids[16u * 16u];
  threadgroup uint tg_suf_tok[16];
  threadgroup uint tg_alt_tok[16];
  threadgroup float tg_intercepts16[16];
  threadgroup uint tg_cand_toks[16];
  threadgroup uchar tg_cand_live[16];
  threadgroup float f_score[64];
  threadgroup float f_reach[64];
  threadgroup float f_q[64];
  threadgroup float f_est[64];
  threadgroup float f_cap[64];
  threadgroup uint f_tok[64];
  threadgroup uint f_meta[64];
  threadgroup uint f_count;

  const uint s55_flags = as_type<uint>(suffix_scores[39]);
  const uint pld_alt_count = min(as_type<uint>(suffix_scores[32]), 15u);
  const uint pld_alt_fork_depth = as_type<uint>(suffix_scores[33]);
  const uint pld_alt_order = as_type<uint>(suffix_scores[34]);
  const bool pld_alt_from_gen = (as_type<uint>(suffix_scores[35]) != 0u);
  const bool pld_from_gen = (as_type<uint>(suffix_scores[36]) != 0u);
  const bool in_thinking = (as_type<uint>(suffix_scores[38]) != 0u);

  const uint anchor = p.anchor;
  const uint base_pos = p.base_pos;
  const uint top_k = min(max(p.selector_top_k, 1u), 16u);
  const uint deepest = clamp(
      p.max_tree_depth != 0u ? p.max_tree_depth : 15u, 1u, 15u);
  const uint dflash_positions =
      min(deepest, clamp(p.max_depth, 2u, 16u) - 1u);
  const uint raw_max_rows = p.max_rows & 0xFFFFu;
  const bool use_r6_opt = ((p.max_rows & 0x80000000u) == 0u);
  const uint max_rows = clamp(raw_max_rows, 1u, 16u);
  const uint active_w = clamp(p.tree_width, 1u, max_rows);
  const bool is_greedy = (p.greedy != 0u) || (p.temp <= 0.0f);
  const float inv_temp = is_greedy ? 1.0f : (1.0f / max(p.temp, 1e-4f));
  const ulong seed = (ulong(p.seed_hi) << 32) | ulong(p.seed_lo);
  const uint vocab = max(p.draft_vocab_size, 1u);
  const bool has_suf =
      (p.suffix_len > 0u) && (p.suffix_prior_weight > 1e-6f);
  const float suffix_rate =
      has_suf ? clamp(p.suffix_prior_weight, 0.0f, p.suffix_prior_cap) : 0.0f;

  if (lane < 16u) {
    tg_tok[lane] = 0u;
    tg_sel_idx[lane] = 16u;
    tg_parent[lane] = 0u;
    tg_depth[lane] = 0u;
    tg_anc[lane] = 0u;
    tg_reach[lane] = 0.0f;
    tg_on_suffix[lane] = 0;
    tg_alt_step[lane] = 0;
    tg_suf_tok[lane] =
        (has_suf && lane < p.suffix_len) ? suffix_tokens[lane] : 0xFFFFFFFFu;
    tg_alt_tok[lane] =
        ((s55_flags & 4u) != 0u && lane < pld_alt_count)
            ? as_type<uint>(suffix_scores[16u + lane])
            : 0xFFFFFFFFu;
    tg_intercepts16[lane] =
        ((s55_flags & 1u) != 0u)
            ? suffix_scores[lane]
            : p.calib_intercepts[min(lane, 7u)];
  }
  f_score[lane] = -INFINITY;
  f_score[lane + 32u] = -INFINITY;
  f_reach[lane] = 0.0f;
  f_reach[lane + 32u] = 0.0f;
  for (uint d_row = 0u; d_row <= dflash_positions && d_row < 16u; ++d_row) {
    if (lane < 16u) {
      tg_sel_ids[d_row * 16u + lane] =
          (lane < top_k) ? selector_ids[ulong(d_row) * top_k + lane]
                         : 0xFFFFFFFFu;
    }
  }
  for (uint r = 0u; r < active_w; ++r) {
    if (lane < 20u) {
      tree_cand_ids[ulong(r) * 20ul + lane] = 0xFFFFFFFFu;
      tree_cand_q[ulong(r) * 20ul + lane] = 0.0f;
    }
  }
  if (lane == 0u) {
    f_count = 0u;
    tg_tok[0] = anchor;
    tg_sel_idx[0] = 0u;
    tg_parent[0] = 0u;
    tg_depth[0] = 0u;
    tg_anc[0] = 1u;
    tg_reach[0] = 1.0f;
    tg_on_suffix[0] = has_suf ? 1 : 0;

    tree_tokens[0] = anchor;
    tree_rows[0] = SpecTreeRow{1u, 0, 0};
    tree_obs[0] = Qwen4TreeNodeObs{1.0f, 1.0f, 1.0f, 0x80000000u};
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  if (dflash_positions > 0u) {
    muse_tree_expand_node_16(
        0u, top_k, dflash_positions, active_w, vocab, is_greedy, use_r6_opt,
        inv_temp, p.temp, seed, p.step_index, p.suffix_len,
        p.suffix_match_order, p.suffix_emp_packed, suffix_rate,
        p.suffix_prior_cap, p.calib_slope, p.calib_intercepts, tg_intercepts16,
        s55_flags, pld_from_gen, in_thinking, pld_alt_count, pld_alt_fork_depth,
        pld_alt_order, pld_alt_from_gen, lane, selector_scores, edge_energies,
        tree_cand_ids, tree_cand_q, tg_depth, tg_sel_idx, tg_on_suffix,
        tg_alt_step, tg_reach, tg_sel_ids, tg_suf_tok, tg_alt_tok, tg_cand_toks,
        tg_cand_live, f_score, f_reach, f_q, f_est, f_cap, f_tok, f_meta,
        f_count);
  }

  uint made = 1u;
  for (uint iter = 0u; iter < 48u; ++iter) {
    if (made >= max_rows) {
      break;
    }
    const float s0 = f_score[lane];
    const float s1 = f_score[lane + 32u];
    float best_sc = (s1 > s0) ? s1 : s0;
    uint best_e = (s1 > s0) ? (lane + 32u) : lane;
    for (ushort mask = 16u; mask >= 1u; mask >>= 1u) {
      const float o_sc = simd_shuffle_xor(best_sc, mask);
      const uint o_e = simd_shuffle_xor(best_e, mask);
      if (o_sc > best_sc || (o_sc == best_sc && o_e < best_e)) {
        best_sc = o_sc;
        best_e = o_e;
      }
    }
    if (!(best_sc > 0.0f) || best_e >= 64u) {
      break;
    }

    const uint meta = f_meta[best_e];
    const float fq = f_q[best_e];
    const float fest = f_est[best_e];
    const float fcap = f_cap[best_e];
    const uint tok = f_tok[best_e];
    const uint chosen_u = meta & 0x1Fu;
    const uint chosen_c = (meta >> 8u) & 0x1Fu;
    const uint draw_ord = (meta >> 21u) & 0x7u;
    const bool suf_only = (meta & 0x20000000u) != 0u;
    const bool is_alt_edge = (meta & 0x10000000u) != 0u;
    const uint alt_step_next = (meta >> 24u) & 0xFu;

    const uint same_mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(
        lane >= 1u && lane < made &&
        uint(tg_parent[lane & 15u]) == chosen_u &&
        tg_tok[lane & 15u] == tok)));
    if (same_mask != 0u) {
      if (lane == 0u) {
        f_score[best_e] = -INFINITY;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      continue;
    }

    const uint r = made++;
    const uint d1 = uint(tg_depth[chosen_u]) + 1u;
    const uint anc = tg_anc[chosen_u] | (1u << r);
    const uint sel_mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(
        (d1 <= dflash_positions) && (d1 < 16u) && (lane < top_k) &&
        (tg_sel_ids[d1 * 16u + (lane & 15u)] == tok))));
    const uint sel_idx = (sel_mask != 0u) ? ctz(sel_mask) : 16u;
    const bool on_prim = ((tg_on_suffix[chosen_u] & 1u) != 0u) &&
                         !is_alt_edge &&
                         ((d1 - 1u) < p.suffix_len) &&
                         ((d1 - 1u) < 16u) &&
                         (tok == tg_suf_tok[d1 - 1u]);
    const uchar next_on_flags =
        (on_prim ? 1 : 0) | (is_alt_edge ? 2 : 0);
    if (lane == 0u) {
      f_score[best_e] = -INFINITY;
      tg_tok[r] = tok;
      tg_sel_idx[r] = sel_idx;
      tg_parent[r] = ushort(chosen_u);
      tg_depth[r] = ushort(d1);
      tg_anc[r] = anc;
      tg_reach[r] = use_r6_opt ? f_reach[best_e] : best_sc;
      tg_on_suffix[r] = next_on_flags;
      tg_alt_step[r] = uchar(is_alt_edge ? alt_step_next : 0u);

      tree_tokens[r] = tok;
      tree_rows[r] = SpecTreeRow{anc, ushort(chosen_u), ushort(d1)};
      tree_obs[r] = Qwen4TreeNodeObs{
          fq, fest, fcap,
          (d1 & 0x1Fu) | ((chosen_u & 0x1Fu) << 8u) |
              ((chosen_c & 0x1Fu) << 16u) | ((draw_ord & 0x7u) << 21u) |
              (suf_only ? 0x20000000u : 0u) |
              (on_prim ? 0x40000000u : 0u) | 0x80000000u};
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (d1 < dflash_positions) {
      muse_tree_expand_node_16(
          r, top_k, dflash_positions, active_w, vocab, is_greedy, use_r6_opt,
          inv_temp, p.temp, seed, p.step_index, p.suffix_len,
          p.suffix_match_order, p.suffix_emp_packed, suffix_rate,
          p.suffix_prior_cap, p.calib_slope, p.calib_intercepts,
          tg_intercepts16, s55_flags, pld_from_gen, in_thinking, pld_alt_count,
          pld_alt_fork_depth, pld_alt_order, pld_alt_from_gen, lane,
          selector_scores, edge_energies, tree_cand_ids, tree_cand_q, tg_depth,
          tg_sel_idx, tg_on_suffix, tg_alt_step, tg_reach, tg_sel_ids,
          tg_suf_tok, tg_alt_tok, tg_cand_toks, tg_cand_live, f_score, f_reach,
          f_q, f_est, f_cap, f_tok, f_meta, f_count);
    } else if (on_prim && has_suf && d1 < deepest && d1 < p.suffix_len &&
               d1 < 16u) {
      if (lane == 0u && f_count < 64u) {
        const uint s_tok = tg_suf_tok[d1];
        if (s_tok < vocab) {
          const float pr = suffix_rate;
          const float extra_bound = tg_reach[r] * pr;
          if (extra_bound > 1e-6f) {
            const uint e = f_count++;
            f_score[e] = extra_bound;
            f_reach[e] = extra_bound;
            f_q[e] = -1.0f;
            f_est[e] = pr;
            f_cap[e] = pr;
            f_tok[e] = s_tok;
            f_meta[e] = (r & 0x1Fu) | (31u << 8u) | (7u << 21u) |
                        0x40000000u | 0x20000000u;
          }
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (lane >= made && lane < max_rows) {
    const uint pad_anc = 1u | (1u << lane);
    tg_tok[lane] = anchor;
    tg_sel_idx[lane] = 16u;
    tg_parent[lane] = 0u;
    tg_depth[lane] = 1u;
    tg_anc[lane] = pad_anc;
    tg_reach[lane] = 0.0f;
    tg_on_suffix[lane] = 0;

    tree_tokens[lane] = anchor;
    tree_rows[lane] = SpecTreeRow{pad_anc, 0, 1};
    tree_obs[lane] = Qwen4TreeNodeObs{0.0f, 0.0f, 0.0f, 1u};
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  if (lane < 16u) {
    qwen_rope_pos[lane] = base_pos + uint(tg_depth[lane]);
    CoupledVerifyRow vr{};
    vr.seed = seed;
    vr.position = ulong(base_pos) + ulong(tg_depth[lane]);
    vr.purpose = 0x5134545245453136ul;
    vr.top_k = p.sample_top_k;
    vr.temperature = is_greedy ? 0.0f : p.temp;
    vr.top_p = p.top_p;
    vr.valid = (lane < active_w) ? 1u : 0u;
    vr.min_p = p.min_p;
    vr.reserved = is_greedy ? 0u : 1u;
    verify_rows[lane] = vr;
  }
  if (lane == 0u) {
    tree_meta[0] = active_w;
    tree_meta[1] = max(dflash_positions + 1u, min(deepest + 1u, 16u));
    tree_meta[2] = anchor;
    tree_meta[3] = is_greedy ? 1u : 0u;
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_coupled_verify_select_tree(
    device const uint2 *sampled [[buffer(0)]],
    device const uint *tree_tokens [[buffer(1)]],
    device const SpecTreeRow *tree_rows [[buffer(2)]],
    device const uint *tree_meta [[buffer(3)]],
    device uint *licensed [[buffer(4)]],
    device uint *accepted_path [[buffer(5)]],
    device uint4 *meta [[buffer(6)]],
    constant CoupledVerifyTreeSelectParams &tp [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (lane != 0u)
    return;
  const uint tree_size = min(tree_meta[0], 16u);
  const uint max_emit = min(tp.max_emit, 16u);
  if (tree_size == 0u || max_emit == 0u) {
    meta[0] = uint4(0u, 0u, 0u, 2u);
    return;
  }
  if (sampled[0].y != 0u) {
    meta[0] = uint4(0u, 0u, 0u, sampled[0].y);
    return;
  }
  uint cur = 0u;
  uint path_len = 1u;
  uint accepted_edges = 0u;
  accepted_path[0] = 0u;
  licensed[0] = sampled[0].x;
  bool stopped_early = false;

  for (uint step = 1u; step < max_emit; ++step) {
    const uint want_tok = sampled[cur].x;
    uint match_row = 0u;
    bool found = false;
    bool has_child = false;
    for (uint c = cur + 1u; c < tree_size; ++c) {
      if (uint(tree_rows[c].parent) == cur) {
        has_child = true;
        if (tree_tokens[c] == want_tok) {
          match_row = c;
          found = true;
          break;
        }
      }
    }
    if (!found) {
      stopped_early = has_child;
      break;
    }
    const uint child_flag = sampled[match_row].y;
    if (child_flag != 0u) {
      meta[0] = uint4(0u, 0u, 0u, child_flag);
      return;
    }
    accepted_path[path_len] = match_row;
    licensed[path_len] = sampled[match_row].x;
    ++path_len;
    ++accepted_edges;
    cur = match_row;
  }
  meta[0] = uint4(path_len, accepted_edges, stopped_early ? 1u : 0u, 0u);
}

// ============================================================================
// [MODEL:Qwen4-35B-A3B] Stage 5.5 (P0-Tree): Lossless SpecInfer Tree Option A
// Sequential Residual Rejection & Bonus Sampling on 16-row Hybrid Tree
// ============================================================================
struct Q4TreeSelectParams {
  uint max_emit;
  uint slot_offset;
  uint pad0;
  uint pad1;
};

[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_q4_verify_select_tree_option_a(
    device const uint2 *sampled [[buffer(0)]],
    device const uint *compact_ids [[buffer(1)]],
    device const float *compact_scores [[buffer(2)]],
    device const uint *tree_tokens [[buffer(3)]],
    device const SpecTreeRow *tree_rows [[buffer(4)]],
    device const Qwen4TreeNodeObs *tree_obs [[buffer(5)]],
    device const uint *tree_cand_ids [[buffer(6)]],
    device const float *tree_cand_q [[buffer(7)]],
    device const uint *tree_meta [[buffer(8)]],
    device const CoupledVerifyRow *verify_rows [[buffer(9)]],
    device uint *licensed [[buffer(10)]],
    device uint *accepted_path_slots [[buffer(11)]],
    device uint4 *meta [[buffer(12)]],
    constant Q4TreeSelectParams &tp [[buffer(13)]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint tg_ids[256];
  threadgroup float tg_p[256];
  threadgroup float tg_q_cand[20];
  threadgroup uint tg_id_cand[20];
  threadgroup uint tg_ctrl[4]; // [0]=next_cur, [1]=accepted_child, [2]=retained, [3]=cand_idx

  const uint tree_size = min(tree_meta[0], 16u);
  const uint eff_emit = min(tp.max_emit, 16u);
  if (tree_size == 0u || eff_emit == 0u) {
    if (lane == 0u)
      meta[0] = uint4(0u, 0u, 0u, 2u);
    return;
  }

  const bool is_greedy = (tree_meta[3] != 0u);
  if (is_greedy) {
    if (lane != 0u)
      return;
    if (sampled[0].y != 0u) {
      meta[0] = uint4(0u, 0u, 0u, sampled[0].y);
      return;
    }
    uint cur = 0u;
    uint path_len = 1u;
    uint accepted_edges = 0u;
    accepted_path_slots[tp.slot_offset + 0u] = 0u;
    licensed[0] = sampled[0].x;
    bool stopped_early = false;
    for (uint step = 1u; step < eff_emit; ++step) {
      const uint want_tok = sampled[cur].x;
      uint match_row = 0u;
      bool found = false;
      bool has_child = false;
      for (uint c = cur + 1u; c < tree_size; ++c) {
        if (uint(tree_rows[c].parent) == cur &&
            (tree_obs[c].pos_and_flags & 0x80000000u) != 0u) {
          has_child = true;
          if (tree_tokens[c] == want_tok) {
            match_row = c;
            found = true;
            break;
          }
        }
      }
      if (!found) {
        stopped_early = has_child;
        break;
      }
      const uint child_flag = sampled[match_row].y;
      if (child_flag != 0u) {
        meta[0] = uint4(0u, 0u, 0u, child_flag);
        return;
      }
      accepted_path_slots[tp.slot_offset + path_len] = match_row;
      licensed[path_len] = sampled[match_row].x;
      ++path_len;
      ++accepted_edges;
      cur = match_row;
    }
    meta[0] = uint4(path_len, accepted_edges, stopped_early ? 1u : 0u, 0u);
    return;
  }

  // Sampled SpecInfer Tree Option A across 32 lanes.
  if (lane == 0u) {
    accepted_path_slots[tp.slot_offset + 0u] = 0u;
  }
  uint cur = 0u;
  uint path_len = 1u;
  uint accepted_edges = 0u;
  while (path_len <= eff_emit) {
    const uint2 s_cur = sampled[cur];
    if (s_cur.y != 0u) {
      if (lane == 0u)
        meta[0] = uint4(0u, 0u, 0u, s_cur.y);
      return;
    }
    const uint retained = clamp(s_cur.x, 1u, 256u);
    for (uint i = lane; i < retained; i += 32u) {
      tg_ids[i] = compact_ids[ulong(cur) * 256ul + i];
      tg_p[i] = compact_scores[ulong(cur) * 256ul + i];
    }
    if (lane < 20u) {
      tg_id_cand[lane] = tree_cand_ids[ulong(cur) * 20ul + lane];
      tg_q_cand[lane] = tree_cand_q[ulong(cur) * 20ul + lane];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const CoupledVerifyRow vr = verify_rows[cur];
    uint used_mask = 0u;
    bool had_child = false;
    bool accepted_child = false;

    if (path_len < eff_emit) {
      for (uint child = cur + 1u; child < tree_size; ++child) {
        if (uint(tree_rows[child].parent) == cur &&
            (tree_obs[child].pos_and_flags & 0x80000000u) != 0u) {
          had_child = true;
          break;
        }
      }
      for (uint want_ord = 0u; want_ord < 4u && !accepted_child; ++want_ord) {
        for (uint child = cur + 1u; child < tree_size; ++child) {
          const uint pflags = tree_obs[child].pos_and_flags;
          if (uint(tree_rows[child].parent) != cur ||
              (pflags & 0x80000000u) == 0u)
            continue;
          const uint cand_idx = (pflags >> 16u) & 0x1Fu;
          const uint draw_ord = (pflags >> 21u) & 0x7u;
          if (cand_idx >= 20u || draw_ord != want_ord)
            continue;
          const uint tok = tree_tokens[child];

          float left_k = 0.0f;
          if (lane < 20u && (used_mask & (1u << lane)) == 0u) {
            left_k = tg_q_cand[lane];
          }
          left_k = simd_sum(left_k);

          float p_match = 0.0f;
          for (uint i = lane; i < retained; i += 32u) {
            if (tg_ids[i] == tok)
              p_match += tg_p[i];
          }
          p_match = simd_sum(p_match);

          if (lane == 0u) {
            const float q_tok =
                (left_k > 1e-12f) ? (tg_q_cand[cand_idx] / left_k) : 0.0f;
            const float alpha =
                (q_tok > 1e-12f) ? min(1.0f, p_match / q_tok) : 0.0f;
            const float u_k =
                position_uniform(vr.seed, vr.position, (cur << 8u) | child,
                                 0x52454a31554e4946ul);
            if (u_k < alpha) {
              licensed[path_len - 1u] = tok;
              accepted_path_slots[tp.slot_offset + path_len] = child;
              tg_ctrl[0] = child;
              tg_ctrl[1] = 1u;
            } else {
              tg_ctrl[0] = cur;
              tg_ctrl[1] = 0u;
            }
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);

          if (tg_ctrl[1] != 0u) {
            cur = tg_ctrl[0];
            ++path_len;
            ++accepted_edges;
            accepted_child = true;
            break;
          }

          // Rejected `child`: residual update p_res(x) = max(0, p_res(x) - q^(k)(x)) / Z_rem.
          if (left_k > 1e-12f) {
            const float inv_left = 1.0f / left_k;
            float sum_p = 0.0f;
            for (uint i = lane; i < retained; i += 32u) {
              const uint tid_i = tg_ids[i];
              float q_x = 0.0f;
              for (uint j = 0u; j < 20u; ++j) {
                if ((used_mask & (1u << j)) == 0u && tg_id_cand[j] == tid_i) {
                  q_x += tg_q_cand[j] * inv_left;
                }
              }
              const float pn = max(0.0f, tg_p[i] - q_x);
              tg_p[i] = pn;
              sum_p += pn;
            }
            sum_p = simd_sum(sum_p);
            if (sum_p > 1e-12f) {
              const float inv_z = 1.0f / sum_p;
              for (uint i = lane; i < retained; i += 32u) {
                tg_p[i] *= inv_z;
              }
            } else {
              // Degenerate residual safety: reset uniform mass over retained[0].
              for (uint i = lane; i < retained; i += 32u) {
                tg_p[i] = (i == 0u) ? 1.0f : 0.0f;
              }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
          }
          used_mask |= (1u << cand_idx);
        }
      }
    }

    if (!accepted_child) {
      if (lane == 0u) {
        const float u_bon =
            position_uniform(vr.seed, vr.position, 0xB0A05EEDu,
                             0x52454a31554e4946ul);
        float cum = 0.0f;
        uint bonus = tg_ids[retained - 1u];
        for (uint i = 0u; i < retained; ++i) {
          cum += tg_p[i];
          if (u_bon < cum) {
            bonus = tg_ids[i];
            break;
          }
        }
        licensed[path_len - 1u] = bonus;
        uint match_chain = 0xFFFFFFFFu;
        if (path_len < eff_emit) {
          for (uint c = cur + 1u; c < tree_size; ++c) {
            const uint cflags = tree_obs[c].pos_and_flags;
            if (uint(tree_rows[c].parent) == cur &&
                (cflags & 0x80000000u) != 0u &&
                ((cflags >> 16u) & 0x1Fu) >= 20u &&
                tree_tokens[c] == bonus) {
              match_chain = c;
              break;
            }
          }
        }
        if (match_chain != 0xFFFFFFFFu) {
          accepted_path_slots[tp.slot_offset + path_len] = match_chain;
          tg_ctrl[0] = match_chain;
          tg_ctrl[1] = 1u;
        } else {
          tg_ctrl[0] = cur;
          tg_ctrl[1] = 0u;
          meta[0] = uint4(path_len, accepted_edges, had_child ? 1u : 0u, 0u);
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (tg_ctrl[1] != 0u) {
        cur = tg_ctrl[0];
        ++path_len;
        ++accepted_edges;
        continue;
      }
      return;
    }
  }
}

// =============================================================================
// [MODEL:Qwen4-35B-A3B] Stage 5.5 R7 (Step 3A): DraftAhead GPU Tail Pipeline
// =============================================================================

struct DraftAheadPatchEntry {
  uint word_offset;
  uint kind; // 0 = context_tokens (eff_kept * mult), 1 = context_local_pos, 2 = backbone_local_pos
  uint mult;
  uint pad;
};

struct DraftAheadParams {
  uint max_ctx_cap;
  uint local_base_pos;
  uint slot_offset;
  uint mask_token_id;
  uint draft_width;
  uint num_patches;
  uint vocab_size;
  uint pad;
};

struct DraftAheadCopyParams {
  uint feature_width;
  uint max_ctx_cap;
  uint slot_offset;
  uint max_src_rows;
};

[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_draft_ahead_prepare_and_patch(
    device const uint4 *meta [[buffer(0)]],
    device const uint *licensed [[buffer(1)]],
    device const DraftAheadPatchEntry *patch_entries [[buffer(2)]],
    device uint *trunk_params [[buffer(3)]],
    device uint *tokens_buf [[buffer(4)]],
    device uint *ahead_status [[buffer(5)]],
    constant DraftAheadParams &p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint4 m = meta[0];
  const uint raw_kept = m.x;
  const uint flags = m.w;
  const bool valid = (flags == 0u) && (raw_kept >= 1u) && (raw_kept <= p.max_ctx_cap);
  const uint new_anchor = valid ? licensed[raw_kept - 1u] : 0u;
  const bool tok_ok = valid && (new_anchor < p.vocab_size);
  const uint eff_kept = tok_ok ? raw_kept : 0u;

  if (lane == 0u) {
    ahead_status[0] = eff_kept;
  }
  if (lane < p.draft_width) {
    tokens_buf[lane] =
        (lane == 0u) ? (tok_ok ? new_anchor : 0u) : p.mask_token_id;
  }
  for (uint i = lane; i < p.num_patches; i += 32u) {
    const DraftAheadPatchEntry e = patch_entries[i];
    uint val = 0u;
    if (e.kind == 0u) {
      val = eff_kept * e.mult;
    } else if (e.kind == 1u) {
      val = p.local_base_pos;
    } else {
      val = p.local_base_pos + eff_kept;
    }
    trunk_params[e.word_offset] = val;
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_draft_ahead_copy_features_vec8(
    device const bfloat *verify_features [[buffer(0)]],
    device const uint *accepted_path_slots [[buffer(1)]],
    device const uint *ahead_status [[buffer(2)]],
    device bfloat *context_input [[buffer(3)]],
    constant DraftAheadCopyParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint vec_w = p.feature_width >> 3u;
  const uint col8 = gid.x;
  const uint row = gid.y;
  const uint kept = ahead_status[0];
  if (row >= kept || row >= p.max_ctx_cap || col8 >= vec_w)
    return;
  const uint src_row = accepted_path_slots[p.slot_offset + row];
  if (src_row >= p.max_src_rows)
    return;
  device const uint4 *src4 = reinterpret_cast<device const uint4 *>(
      verify_features + ulong(src_row) * p.feature_width);
  device uint4 *dst4 = reinterpret_cast<device uint4 *>(
      context_input + ulong(row) * p.feature_width);
  dst4[col8] = src4[col8];
}

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_draft_ahead_copy_features(
    device const bfloat *verify_features [[buffer(0)]],
    device const uint *accepted_path_slots [[buffer(1)]],
    device const uint *ahead_status [[buffer(2)]],
    device bfloat *context_input [[buffer(3)]],
    constant DraftAheadCopyParams &p [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
  const uint kept = ahead_status[0];
  const uint eff_rows = min(kept, p.max_ctx_cap);
  const ulong total = ulong(eff_rows) * p.feature_width;
  if (ulong(i) >= total)
    return;
  const uint row = i / p.feature_width;
  const uint col = i % p.feature_width;
  const uint src_row = accepted_path_slots[p.slot_offset + row];
  if (src_row >= p.max_src_rows)
    return;
  context_input[ulong(row) * p.feature_width + col] =
      verify_features[ulong(src_row) * p.feature_width + col];
}

// [MODEL:Muse-Glimmer-1.5-30B] Match target logit multiplier + tanh softcap
// on shared lm_head output before selector top-k (prevents 5.1x logit skew).
struct DFlashLogitSoftcapParams {
  uint vocab_size;
  uint rows;
  float output_multiplier;
  float softcap;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_dflash_logit_scale_softcap_inplace(
    device bfloat *logits [[buffer(0)]],
    constant DFlashLogitSoftcapParams &params [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= params.vocab_size || gid.y >= params.rows) {
    return;
  }
  const ulong idx = ulong(gid.y) * params.vocab_size + gid.x;
  float x = float(logits[idx]) * params.output_multiplier;
  if (params.softcap > 0.0f) {
    x = params.softcap * precise::tanh(x / params.softcap);
  }
  logits[idx] = bfloat(x);
}
