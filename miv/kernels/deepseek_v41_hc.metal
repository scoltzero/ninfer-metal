// [MODEL:DeepSeek-V4.1-Flash] Physically isolated 4-stream Sinkhorn
// Hyper-Connections Metal 4 shaders.
#include <metal_stdlib>
using namespace metal;

struct Dsv41HcSplitParams {
  uint n;
  uint hc_mult;
  uint sinkhorn_iters;
  float eps;
};

struct Dsv41HcMixParams {
  uint n;
  uint d;
  uint hc_mult;
};

inline float dsv41_sigmoid(float x) {
  return 1.0f / (1.0f + exp(-x));
}

// 1 threadgroup (32 lanes) per token row n; uses 256 B threadgroup scratch for
// comb matrix (hc_mult <= 8) to avoid private-array stack spilling.
[[max_total_threads_per_threadgroup(32)]]
kernel void dsv41_hc_split_sinkhorn_f32(
    device const float *mixes [[buffer(0)]],
    device const float *hc_scale [[buffer(1)]],
    device const float *hc_base [[buffer(2)]],
    device float *pre [[buffer(3)]],
    device float *post [[buffer(4)]],
    device float *comb [[buffer(5)]],
    constant Dsv41HcSplitParams &p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint tok = tg_pos.x;
  if (tok >= p.n || p.hc_mult == 0u || p.hc_mult > 8u) {
    return;
  }
  const uint hc = p.hc_mult;
  const uint mix_stride = (2u + hc) * hc;
  const uint base_off = tok * mix_stride;

  threadgroup float tg_comb[64];

  if (lane < hc) {
    pre[tok * hc + lane] =
        dsv41_sigmoid(mixes[base_off + lane] * hc_scale[0] + hc_base[lane]) +
        p.eps;
    const uint post_off = hc + lane;
    post[tok * hc + lane] =
        2.0f * dsv41_sigmoid(mixes[base_off + post_off] * hc_scale[1] +
                             hc_base[post_off]);
  }
  const uint mat_count = hc * hc;
  const float s2 = hc_scale[2];
  for (uint idx = lane; idx < mat_count; idx += 32u) {
    const uint m_idx = 2u * hc + idx;
    tg_comb[idx] = mixes[base_off + m_idx] * s2 + hc_base[m_idx];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (lane == 0u) {
    // Initial softmax(-1) + eps across rows
    for (uint r = 0u; r < hc; ++r) {
      float rmax = tg_comb[r * hc];
      for (uint c = 1u; c < hc; ++c) {
        rmax = max(rmax, tg_comb[r * hc + c]);
      }
      float rsum = 0.0f;
      for (uint c = 0u; c < hc; ++c) {
        const float v = exp(tg_comb[r * hc + c] - rmax);
        tg_comb[r * hc + c] = v;
        rsum += v;
      }
      const float inv = 1.0f / rsum;
      for (uint c = 0u; c < hc; ++c) {
        tg_comb[r * hc + c] = tg_comb[r * hc + c] * inv + p.eps;
      }
    }
    // First column normalization: comb / (comb.sum(-2) + eps)
    for (uint c = 0u; c < hc; ++c) {
      float csum = 0.0f;
      for (uint r = 0u; r < hc; ++r) {
        csum += tg_comb[r * hc + c];
      }
      const float inv = 1.0f / (csum + p.eps);
      for (uint r = 0u; r < hc; ++r) {
        tg_comb[r * hc + c] *= inv;
      }
    }
    // Remaining (sinkhorn_iters - 1) row/col Sinkhorn steps
    for (uint it = 1u; it < p.sinkhorn_iters; ++it) {
      for (uint r = 0u; r < hc; ++r) {
        float rsum = 0.0f;
        for (uint c = 0u; c < hc; ++c) {
          rsum += tg_comb[r * hc + c];
        }
        const float inv = 1.0f / (rsum + p.eps);
        for (uint c = 0u; c < hc; ++c) {
          tg_comb[r * hc + c] *= inv;
        }
      }
      for (uint c = 0u; c < hc; ++c) {
        float csum = 0.0f;
        for (uint r = 0u; r < hc; ++r) {
          csum += tg_comb[r * hc + c];
        }
        const float inv = 1.0f / (csum + p.eps);
        for (uint r = 0u; r < hc; ++r) {
          tg_comb[r * hc + c] *= inv;
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint comb_base = tok * mat_count;
  for (uint idx = lane; idx < mat_count; idx += 32u) {
    comb[comb_base + idx] = tg_comb[idx];
  }
}

kernel void dsv41_hc_pre_f32(device const float *x [[buffer(0)]],
                             device const float *pre_mix [[buffer(1)]],
                             device float *out [[buffer(2)]],
                             constant Dsv41HcMixParams &p [[buffer(3)]],
                             uint gid [[thread_position_in_grid]]) {
  const uint total = p.n * p.d;
  if (gid >= total) {
    return;
  }
  const uint tok = gid / p.d;
  const uint col = gid % p.d;
  const uint x_base = tok * p.hc_mult * p.d + col;
  const uint m_base = tok * p.hc_mult;
  float acc = 0.0f;
  for (uint c = 0u; c < p.hc_mult; ++c) {
    acc += pre_mix[m_base + c] * x[x_base + c * p.d];
  }
  out[gid] = acc;
}

kernel void dsv41_hc_post_f32(device const float *x_sub [[buffer(0)]],
                              device const float *residual [[buffer(1)]],
                              device const float *post [[buffer(2)]],
                              device const float *comb [[buffer(3)]],
                              device float *out [[buffer(4)]],
                              constant Dsv41HcMixParams &p [[buffer(5)]],
                              uint gid [[thread_position_in_grid]]) {
  const uint total = p.n * p.hc_mult * p.d;
  if (gid >= total) {
    return;
  }
  const uint col = gid % p.d;
  const uint rem = gid / p.d;
  const uint c_out = rem % p.hc_mult;
  const uint tok = rem / p.hc_mult;
  const uint hc = p.hc_mult;

  float acc = post[tok * hc + c_out] * x_sub[tok * p.d + col];
  const uint r_base = tok * hc * p.d + col;
  const uint comb_base = tok * hc * hc + c_out;
  // Exact DeepSeek-V4.1 transpose: comb[c_in, c_out] * residual[c_in, d]
  for (uint c_in = 0u; c_in < hc; ++c_in) {
    acc += comb[comb_base + c_in * hc] * residual[r_base + c_in * p.d];
  }
  out[gid] = acc;
}
