// [MODEL:DeepSeek-V4.1-Flash] Physically isolated MoE gating (sqrtsoftplus,
// noaux_tc, image_mask bias switch) and asymmetrically clamped SwiGLU shaders.
#include <metal_stdlib>
using namespace metal;

struct Dsv41MoeGateParams {
  uint n;
  uint num_experts;
  uint top_k;
  uint score_func_id; // 0 = softmax, 1 = sigmoid, 2 = sqrtsoftplus
  uint norm_topk_prob;
  uint has_image_mask;
  float gate_temp;
  float route_scale;
};

struct Dsv41SwigluParams {
  uint rows;
  uint inter_dim;
  uint has_row_weight;
  float swiglu_limit;
};

inline float dsv41_softplus(float x) {
  if (x > 20.0f) {
    return x;
  }
  return log(1.0f + exp(x));
}

// 1 SIMD group (32 lanes) per token row; uses <= 4 KiB TG scratch for <= 512 experts.
[[max_total_threads_per_threadgroup(32)]]
kernel void dsv41_moe_gate_route_f32(
    device const float *logits [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    device const float *bias_vl [[buffer(2)]],
    device const uchar *image_mask [[buffer(3)]],
    device int *topk_indices [[buffer(4)]],
    device float *topk_weights [[buffer(5)]],
    constant Dsv41MoeGateParams &p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint tok = tg_pos.x;
  if (tok >= p.n || p.num_experts == 0u || p.num_experts > 512u ||
      p.top_k == 0u || p.top_k > 16u) {
    return;
  }
  threadgroup float tg_raw[512];
  threadgroup float tg_sel[512];

  const uint row_off = tok * p.num_experts;
  const float inv_t = 1.0f / p.gate_temp;
  const bool use_vl = (p.has_image_mask != 0u) && (image_mask[tok] != 0u);

  if (p.score_func_id == 0u) {
    float local_max = -1e30f;
    for (uint e = lane; e < p.num_experts; e += 32u) {
      const float z = logits[row_off + e] * inv_t;
      tg_raw[e] = z;
      local_max = max(local_max, z);
    }
    const float row_max = simd_max(local_max);
    float local_sum = 0.0f;
    for (uint e = lane; e < p.num_experts; e += 32u) {
      const float v = exp(tg_raw[e] - row_max);
      tg_raw[e] = v;
      local_sum += v;
    }
    const float inv_sum = 1.0f / simd_sum(local_sum);
    for (uint e = lane; e < p.num_experts; e += 32u) {
      const float sc = tg_raw[e] * inv_sum;
      tg_raw[e] = sc;
      tg_sel[e] = sc + (use_vl ? bias_vl[e] : bias[e]);
    }
  } else {
    for (uint e = lane; e < p.num_experts; e += 32u) {
      const float z = logits[row_off + e] * inv_t;
      const float sc = (p.score_func_id == 1u)
                           ? (1.0f / (1.0f + exp(-z)))
                           : sqrt(dsv41_softplus(z));
      tg_raw[e] = sc;
      tg_sel[e] = sc + (use_vl ? bias_vl[e] : bias[e]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint out_off = tok * p.top_k;
  float wsum = 0.0f;
  for (uint k = 0u; k < p.top_k; ++k) {
    float best_v = -INFINITY;
    uint best_i = p.num_experts;
    for (uint e = lane; e < p.num_experts; e += 32u) {
      const float v = tg_sel[e];
      if (v > best_v || (v == best_v && e < best_i)) {
        best_v = v;
        best_i = e;
      }
    }
    const float g_max = simd_max(best_v);
    const uint cand_i = (best_v == g_max) ? best_i : p.num_experts;
    const uint win_i = simd_min(cand_i);
    if (lane == 0u) {
      const float rw = tg_raw[win_i];
      topk_indices[out_off + k] = int(win_i);
      topk_weights[out_off + k] = rw;
      tg_sel[win_i] = -INFINITY;
      wsum += rw;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (lane == 0u) {
    const float scale =
        ((p.norm_topk_prob != 0u && p.top_k > 1u) ? (1.0f / (wsum + 1e-20f))
                                                  : 1.0f) *
        p.route_scale;
    for (uint k = 0u; k < p.top_k; ++k) {
      topk_weights[out_off + k] *= scale;
    }
  }
}

kernel void dsv41_clamped_swiglu_f32(
    device const float *gate_in [[buffer(0)]],
    device const float *up_in [[buffer(1)]],
    device const float *row_weight [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Dsv41SwigluParams &p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  const uint total = p.rows * p.inter_dim;
  if (gid >= total) {
    return;
  }
  const uint row = gid / p.inter_dim;
  float g = gate_in[gid];
  float u = up_in[gid];
  if (p.swiglu_limit > 0.0f) {
    // Exact DeepSeek-V4.1 asymmetry: up clamped on both sides, gate upper only.
    u = clamp(u, -p.swiglu_limit, p.swiglu_limit);
    g = min(g, p.swiglu_limit);
  }
  float res = (g / (1.0f + exp(-g))) * u;
  if (p.has_row_weight != 0u) {
    res *= row_weight[row];
  }
  out[gid] = res;
}

// Stage S6-C-2a: Register-resident 256t (8-SG) MoE router (E<=512, k<=16, sigmoid/sqrtsoftplus).
// M5U micro-probe: 13.45 -> 5.21 us (2.58x faster, -0.330 ms/step), id_diff=0, max=5.96e-8, 36 GPR, 0 B spill.
[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_moe_gate_route_v5_f32(
    device const float *logits [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    device const float *bias_vl [[buffer(2)]],
    device const uchar *image_mask [[buffer(3)]],
    device int *topk_indices [[buffer(4)]],
    device float *topk_weights [[buffer(5)]],
    constant Dsv41MoeGateParams &p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint tok = tg_pos.x;
  if (tok >= p.n || p.num_experts == 0u || p.num_experts > 512u ||
      p.top_k == 0u || p.top_k > 16u || p.score_func_id == 0u) {
    return;
  }
  const uint row_off = tok * p.num_experts;
  const float inv_t = 1.0f / p.gate_temp;
  const bool use_vl = (p.has_image_mask != 0u) && (image_mask[tok] != 0u);
  float raw_r[2];
  float sel_r[2];
  uint idx_r[2];
  threadgroup float tg_val[8];
  threadgroup uint tg_idx[8];
  threadgroup float tg_raw[8];
  threadgroup uint tg_win_idx;
  _Pragma("unroll")
  for (uint s = 0u; s < 2u; ++s) {
    const uint e = tid + s * 256u;
    idx_r[s] = e;
    if (e < p.num_experts) {
      const float z = logits[row_off + e] * inv_t;
      const float sc = (p.score_func_id == 1u)
                           ? (1.0f / (1.0f + exp(-z)))
                           : sqrt(dsv41_softplus(z));
      raw_r[s] = sc;
      sel_r[s] = sc + (use_vl ? bias_vl[e] : bias[e]);
    } else {
      raw_r[s] = 0.0f;
      sel_r[s] = -INFINITY;
    }
  }
  const uint out_off = tok * p.top_k;
  float wsum = 0.0f;
  for (uint k = 0u; k < p.top_k; ++k) {
    float bv = -INFINITY;
    uint bi = p.num_experts;
    float br = 0.0f;
    _Pragma("unroll")
    for (uint s = 0u; s < 2u; ++s) {
      const float v = sel_r[s];
      const uint e = idx_r[s];
      if (v > bv || (v == bv && e < bi)) {
        bv = v;
        bi = e;
        br = raw_r[s];
      }
    }
    const float sg_max = simd_max(bv);
    const uint cand_i = (bv == sg_max) ? bi : p.num_experts;
    const uint sg_win_i = simd_min(cand_i);
    const float sg_win_r = simd_max((bi == sg_win_i) ? br : -INFINITY);
    if (lane == 0u) {
      tg_val[sg] = sg_max;
      tg_idx[sg] = sg_win_i;
      tg_raw[sg] = sg_win_r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float gv = -INFINITY;
      uint gi = p.num_experts;
      float gr = 0.0f;
      for (uint j = 0u; j < 8u; ++j) {
        const float v = tg_val[j];
        const uint e = tg_idx[j];
        if (v > gv || (v == gv && e < gi)) {
          gv = v;
          gi = e;
          gr = tg_raw[j];
        }
      }
      topk_indices[out_off + k] = int(gi);
      topk_weights[out_off + k] = gr;
      tg_win_idx = gi;
      wsum += gr;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint wi = tg_win_idx;
    _Pragma("unroll")
    for (uint s = 0u; s < 2u; ++s) {
      if (idx_r[s] == wi) {
        sel_r[s] = -INFINITY;
      }
    }
  }
  if (tid == 0u) {
    const float sc = ((p.norm_topk_prob != 0u && p.top_k > 1u)
                          ? (1.0f / (wsum + 1e-20f))
                          : 1.0f) *
                     p.route_scale;
    for (uint k = 0u; k < p.top_k; ++k) {
      topk_weights[out_off + k] *= sc;
    }
  }
}
