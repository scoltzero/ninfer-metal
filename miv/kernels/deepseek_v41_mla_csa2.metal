// [MODEL:DeepSeek-V4.1-Flash] Physically isolated MLA, interleaved RoPE,
// grouped wo_a, sparse_attn, and FP4 E2M1+E4M3 per-16 KV shaders.
#include <metal_stdlib>
using namespace metal;

struct Dsv41RopeParams {
  uint bsz;
  uint seq_len;
  uint heads;
  uint stride;
  uint rope_dim;
  uint inverse;
};

struct Dsv41SparseAttnParams {
  uint bsz;
  uint seq_len;
  uint heads;
  uint d;
  uint kv_len;
  uint topk;
  float softmax_scale;
  uint disable_attn_sink;
};

struct Dsv41GroupedWoAParams {
  uint n;
  uint o_groups;
  uint group_in;
  uint o_lora_rank;
};

struct Dsv41Fp4KvParams {
  uint total_groups;
};

kernel void dsv41_rope_interleaved_f32(
    device float *x [[buffer(0)]],
    device const float2 *freqs_cos_sin [[buffer(1)]],
    constant Dsv41RopeParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const uint half_r = p.rope_dim / 2u;
  const uint total = p.bsz * p.seq_len * p.heads * half_r;
  if (gid >= total || half_r == 0u) {
    return;
  }
  const uint pair = gid % half_r;
  const uint row = gid / half_r;
  const uint s = (row / p.heads) % p.seq_len;
  const uint row_off = row * p.stride + (p.stride - p.rope_dim) + pair * 2u;
  const float2 cs = freqs_cos_sin[s * half_r + pair];
  const float sin_v = p.inverse ? -cs.y : cs.y;
  const float x0 = x[row_off];
  const float x1 = x[row_off + 1u];
  x[row_off] = x0 * cs.x - x1 * sin_v;
  x[row_off + 1u] = x1 * cs.x + x0 * sin_v;
}

// 1 SIMD group (32 threads) per (b, s, h) query vector; <= 4 KiB TG SRAM.
[[max_total_threads_per_threadgroup(32)]]
kernel void dsv41_sparse_attn_f32(
    device const float *q [[buffer(0)]],
    device const float *kv [[buffer(1)]],
    device const float *attn_sink [[buffer(2)]],
    device const int *topk_idxs [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant Dsv41SparseAttnParams &p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint total_q = p.bsz * p.seq_len * p.heads;
  const uint q_row = tg_pos.x;
  if (q_row >= total_q || p.d == 0u || p.d > 512u) {
    return;
  }
  const uint h = q_row % p.heads;
  const uint row_bs = q_row / p.heads;
  const uint b = row_bs / p.seq_len;

  threadgroup float tg_q[512];
  threadgroup float tg_acc[512];

  const uint q_base = q_row * p.d;
  for (uint col = lane; col < p.d; col += 32u) {
    tg_q[col] = q[q_base + col];
    tg_acc[col] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint idx_base = row_bs * p.topk;
  const uint kv_batch_base = b * p.kv_len * p.d;

  float max_logit = -1e30f;
  float sum_exp = 0.0f;

  for (uint ti = 0u; ti < p.topk; ++ti) {
    const int k_pos = topk_idxs[idx_base + ti];
    if (k_pos < 0 || uint(k_pos) >= p.kv_len) {
      continue;
    }
    const uint kv_row = kv_batch_base + uint(k_pos) * p.d;
    float partial = 0.0f;
    for (uint col = lane; col < p.d; col += 32u) {
      partial += tg_q[col] * kv[kv_row + col];
    }
    const float dot = simd_sum(partial) * p.softmax_scale;
    const float new_max = max(max_logit, dot);
    const float rescale = exp(max_logit - new_max);
    const float w = exp(dot - new_max);
    sum_exp = sum_exp * rescale + w;
    max_logit = new_max;
    for (uint col = lane; col < p.d; col += 32u) {
      tg_acc[col] = tg_acc[col] * rescale + w * kv[kv_row + col];
    }
  }

  if (p.disable_attn_sink == 0u) {
    sum_exp += exp(attn_sink[h] - max_logit);
  }
  const float inv_sum =
      (sum_exp > 0.0f && isfinite(sum_exp)) ? (1.0f / sum_exp) : 0.0f;
  for (uint col = lane; col < p.d; col += 32u) {
    out[q_base + col] = tg_acc[col] * inv_sum;
  }
}

kernel void dsv41_grouped_wo_a_f32(
    device const float *o [[buffer(0)]],
    device const float *wo_a [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant Dsv41GroupedWoAParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  const uint total = p.n * p.o_groups * p.o_lora_rank;
  if (gid >= total) {
    return;
  }
  const uint r = gid % p.o_lora_rank;
  const uint rem = gid / p.o_lora_rank;
  const uint g = rem % p.o_groups;
  const uint n = rem / p.o_groups;
  const uint o_base = (n * p.o_groups + g) * p.group_in;
  const uint w_base = (g * p.o_lora_rank + r) * p.group_in;
  float acc = 0.0f;
  for (uint k = 0u; k < p.group_in; ++k) {
    acc += o[o_base + k] * wo_a[w_base + k];
  }
  out[gid] = acc;
}

inline uint dsv41_f32_to_e4m3fn(float x) {
  const float clamped = clamp(x, -448.0f, 448.0f);
  const float ax = fabs(clamped);
  const uint sign = (clamped < 0.0f) ? 0x80u : 0u;
  if (ax == 0.0f) {
    return sign;
  }
  uint best_code = 0u;
  float best_err = 1e30f;
  for (uint e = 0u; e < 16u; ++e) {
    const uint m_max = (e == 15u) ? 7u : 8u;
    for (uint m = 0u; m < m_max; ++m) {
      const float val = (e == 0u) ? ldexp(float(m) / 8.0f, -6)
                                  : ldexp(1.0f + float(m) / 8.0f, int(e) - 7);
      const float err = fabs(ax - val);
      if (err < best_err || (err == best_err && (m & 1u) == 0u)) {
        best_err = err;
        best_code = (e << 3u) | m;
      }
    }
  }
  return sign | best_code;
}

inline float dsv41_e4m3fn_to_f32(uint code) {
  const float sgn = (code & 0x80u) != 0u ? -1.0f : 1.0f;
  const uint e = (code >> 3u) & 0x0Fu;
  const uint m = code & 0x07u;
  if (e == 15u && m == 7u) {
    return NAN;
  }
  const float mag = (e == 0u) ? ldexp(float(m) / 8.0f, -6)
                              : ldexp(1.0f + float(m) / 8.0f, int(e) - 7);
  return copysign(mag, sgn);
}

inline float dsv41_quant_e2m1(float v) {
  const float ax = fabs(v);
  const float sgn = (v < 0.0f) ? -1.0f : 1.0f;
  float qmag = 0.0f;
  if (ax > 5.0f) {
    qmag = 6.0f;
  } else if (ax >= 3.5f) {
    qmag = 4.0f;
  } else if (ax > 2.5f) {
    qmag = 3.0f;
  } else if (ax >= 1.75f) {
    qmag = 2.0f;
  } else if (ax > 1.25f) {
    qmag = 1.5f;
  } else if (ax >= 0.75f) {
    qmag = 1.0f;
  } else if (ax > 0.25f) {
    qmag = 0.5f;
  }
  return sgn * qmag;
}

// Per-16 E2M1 + E4M3FN scale matching kernel.py:fp4_act_quant(..., 16, True, float8_e4m3fn)
kernel void dsv41_fp4_kv_quant_dequant_f32(
    device float *kv [[buffer(0)]],
    constant Dsv41Fp4KvParams &p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= p.total_groups) {
    return;
  }
  const uint base = gid * 16u;
  float amax = 6.0f * exp2(-9.0f);
  for (uint i = 0u; i < 16u; ++i) {
    amax = max(amax, fabs(kv[base + i]));
  }
  const float scale = dsv41_e4m3fn_to_f32(dsv41_f32_to_e4m3fn(amax / 6.0f));
  const float inv_s = 1.0f / scale;
  for (uint i = 0u; i < 16u; ++i) {
    const float u = clamp(kv[base + i] * inv_s, -6.0f, 6.0f);
    kv[base + i] = dsv41_quant_e2m1(u) * scale;
  }
}
