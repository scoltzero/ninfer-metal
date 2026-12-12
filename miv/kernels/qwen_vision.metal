#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

struct VisionGemmParams {
  uint m;
  uint n;
  uint k;
  uint epilogue;  // 0: none, 1: +res, 2: gelu_pytorch_tanh, 3: exact_gelu
};

struct VisionLayerNormParams {
  uint rows;
  uint dim;
  float eps;
};

struct VisionQkvRopeParams {
  uint patches;
  uint num_heads;
  uint head_dim;
  float rope_theta;
};

struct VisionFlashAttnParams {
  uint patches;
  uint num_heads;
  uint head_dim;
  uint num_images;
  float scale;
};

struct VisionScatterParams {
  uint tokens;
  uint dim;
};

namespace {

inline float vision_gelu_pytorch_tanh(float x) {
  // 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
  const float x3 = x * x * x;
  const float inner = 0.7978845608028654f * (x + 0.044715f * x3);
  return 0.5f * x * (1.0f + precise::tanh(inner));
}

inline float vision_erf_approx(float x) {
  // Abramowitz & Stegun 7.1.26 rational approximation (max error <= 1.5e-7).
  const float sign = (x < 0.0f) ? -1.0f : 1.0f;
  const float ax = fabs(x);
  if (ax >= 6.0f) {
    return sign;
  }
  const float t = 1.0f / (1.0f + 0.3275911f * ax);
  const float y =
      1.0f -
      (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t -
        0.284496736f) *
           t +
       0.254829592f) *
          t * exp(-ax * ax);
  return sign * y;
}

inline float vision_gelu_exact(float x) {
  return 0.5f * x * (1.0f + vision_erf_approx(x * 0.7071067811865475f));
}

union VisionGemmTg {
  struct {
    bfloat a[32][32];
    bfloat b[32][32];
  } ab;
  float c[32][32];
};

static_assert(sizeof(VisionGemmTg) == 4096u,
              "VisionGemmTg must fit cleanly within 16 KiB TG SRAM");

}  // namespace

// [VISION:Qwen-VL] Row-major BF16 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T + bias[N]
// Supports arbitrary M, N, K and epilogues (none / residual / gelu_tanh / gelu).
kernel void omlx_m5_vision_bf16_gemm_bias(
    device const bfloat *x [[buffer(0)]],
    device const bfloat *w [[buffer(1)]],
    device const bfloat *bias [[buffer(2)]],
    device const bfloat *residual [[buffer(3)]],
    device bfloat *y [[buffer(4)]],
    constant VisionGemmParams &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup VisionGemmTg tg;

  const uint n0 = tgid.x * 32u;
  const uint m0 = tgid.y * 32u;
  if (m0 >= p.m || n0 >= p.n) {
    return;
  }

  simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint sg_m = (sg >> 1u) * 16u;
  const uint sg_n = (sg & 1u) * 16u;

  for (uint k0 = 0u; k0 < p.k; k0 += 32u) {
    // Cooperatively load [32, 32] tiles (8 elements per thread across 128 threads).
    for (uint step = 0u; step < 8u; ++step) {
      const uint idx = tid + step * 128u;
      const uint row = idx >> 5u;
      const uint col = idx & 31u;
      const uint gm = m0 + row;
      const uint gn = n0 + row;
      const uint gk = k0 + col;
      tg.ab.a[row][col] =
          (gm < p.m && gk < p.k) ? x[ulong(gm) * p.k + gk] : bfloat(0.0f);
      tg.ab.b[row][col] =
          (gn < p.n && gk < p.k) ? w[ulong(gn) * p.k + gk] : bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_bfloat8x8 a0, a1, b0, b1;
      simdgroup_load(a0, &tg.ab.a[sg_m + 0u][kk], 32ul, ulong2(0ul, 0ul), false);
      simdgroup_load(a1, &tg.ab.a[sg_m + 8u][kk], 32ul, ulong2(0ul, 0ul), false);
      simdgroup_load(b0, &tg.ab.b[sg_n + 0u][kk], 32ul, ulong2(0ul, 0ul), true);
      simdgroup_load(b1, &tg.ab.b[sg_n + 8u][kk], 32ul, ulong2(0ul, 0ul), true);
      simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
      simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
      simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
      simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc00, &tg.c[sg_m + 0u][sg_n + 0u], 32ul);
  simdgroup_store(acc01, &tg.c[sg_m + 0u][sg_n + 8u], 32ul);
  simdgroup_store(acc10, &tg.c[sg_m + 8u][sg_n + 0u], 32ul);
  simdgroup_store(acc11, &tg.c[sg_m + 8u][sg_n + 8u], 32ul);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint step = 0u; step < 8u; ++step) {
    const uint idx = tid + step * 128u;
    const uint row = idx >> 5u;
    const uint col = idx & 31u;
    const uint gm = m0 + row;
    const uint gn = n0 + col;
    if (gm < p.m && gn < p.n) {
      float val = tg.c[row][col] + float(bias[gn]);
      if (p.epilogue == 1u) {
        val += float(residual[ulong(gm) * p.n + gn]);
      } else if (p.epilogue == 2u) {
        val = vision_gelu_pytorch_tanh(val);
      } else if (p.epilogue == 3u) {
        val = vision_gelu_exact(val);
      }
      y[ulong(gm) * p.n + gn] = bfloat(val);
    }
  }
}

// [VISION:Qwen-VL] Add bilinearly interpolated pos_embed weights into patch hidden states.
kernel void omlx_m5_vision_pos_embed_add_bf16(
    device bfloat *hidden [[buffer(0)]],
    device const bfloat *pos_embed [[buffer(1)]],
    device const uint *pos_idx4 [[buffer(2)]],
    device const float *pos_wgt4 [[buffer(3)]],
    constant uint2 &dims [[buffer(4)]],  // (patches, dim)
    uint2 gid [[thread_position_in_grid]]) {
  const uint d = gid.x;
  const uint n = gid.y;
  if (d >= dims.y || n >= dims.x) {
    return;
  }
  const ulong base_i = ulong(n) * 4ul;
  const float pe =
      pos_wgt4[base_i + 0ul] * float(pos_embed[ulong(pos_idx4[base_i + 0ul]) * dims.y + d]) +
      pos_wgt4[base_i + 1ul] * float(pos_embed[ulong(pos_idx4[base_i + 1ul]) * dims.y + d]) +
      pos_wgt4[base_i + 2ul] * float(pos_embed[ulong(pos_idx4[base_i + 2ul]) * dims.y + d]) +
      pos_wgt4[base_i + 3ul] * float(pos_embed[ulong(pos_idx4[base_i + 3ul]) * dims.y + d]);
  const ulong out_idx = ulong(n) * dims.y + d;
  hidden[out_idx] = bfloat(float(hidden[out_idx]) + pe);
}

// [VISION:Qwen-VL] LayerNorm (mean + variance in FP32, eps=1e-6) with weight and bias.
kernel void omlx_m5_vision_layernorm_bf16(
    device const bfloat *src [[buffer(0)]],
    device const bfloat *weight [[buffer(1)]],
    device const bfloat *bias [[buffer(2)]],
    device bfloat *dst [[buffer(3)]],
    constant VisionLayerNormParams &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tgid >= p.rows) {
    return;
  }
  threadgroup float partial_sum[8];
  threadgroup float partial_sq[8];

  const ulong row_base = ulong(tgid) * p.dim;
  float sum = 0.0f;
  float sq = 0.0f;
  for (uint d = tid; d < p.dim; d += 256u) {
    const float v = float(src[row_base + d]);
    sum += v;
    sq += v * v;
  }
  sum = simd_sum(sum);
  sq = simd_sum(sq);
  if (lane == 0u) {
    partial_sum[sg] = sum;
    partial_sq[sg] = sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const float s = (lane < 8u) ? partial_sum[lane] : 0.0f;
    const float q = (lane < 8u) ? partial_sq[lane] : 0.0f;
    const float total_s = simd_sum(s);
    const float total_q = simd_sum(q);
    if (lane == 0u) {
      const float mean = total_s / float(p.dim);
      const float var = max(0.0f, (total_q / float(p.dim)) - mean * mean);
      partial_sum[0] = mean;
      partial_sq[0] = rsqrt(var + p.eps);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float mean = partial_sum[0];
  const float inv_std = partial_sq[0];
  for (uint d = tid; d < p.dim; d += 256u) {
    const float x = float(src[row_base + d]);
    const float norm = (x - mean) * inv_std;
    dst[row_base + d] = bfloat(norm * float(weight[d]) + float(bias[d]));
  }
}

// [VISION:Qwen-VL] Unpack [N, 3, H, D] QKV and apply full-head_dim 2D Vision RoPE.
kernel void omlx_m5_vision_qkv_rope_bf16(
    device const bfloat *qkv [[buffer(0)]],
    device const int *rope_hw [[buffer(1)]],  // [N, 2] -> (pos_h, pos_w)
    device bfloat *q_out [[buffer(2)]],
    device bfloat *k_out [[buffer(3)]],
    device bfloat *v_out [[buffer(4)]],
    constant VisionQkvRopeParams &p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint half_dim = p.head_dim >> 1u;
  const uint quarter_dim = half_dim >> 1u;
  const uint total_pairs = p.num_heads * half_dim;
  const uint x = gid.x;
  const uint n = gid.y;
  if (x >= total_pairs || n >= p.patches) {
    return;
  }

  const uint h = x / half_dim;
  const uint pair = x - h * half_dim;
  const uint coord_idx = (pair < quarter_dim) ? 0u : 1u;
  const uint freq_idx = (pair < quarter_dim) ? pair : (pair - quarter_dim);
  const float pos = float(rope_hw[ulong(n) * 2ul + coord_idx]);
  const float inv_freq =
      1.0f / pow(p.rope_theta, float(2u * freq_idx) / float(half_dim));
  const float angle = pos * inv_freq;
  const float cs = cos(angle);
  const float sn = sin(angle);

  const ulong head_stride = ulong(p.num_heads) * p.head_dim;
  const ulong out_base = ulong(n) * head_stride + ulong(h) * p.head_dim;
  const ulong q_in_base = ulong(n) * 3ul * head_stride + ulong(h) * p.head_dim;
  const ulong k_in_base = q_in_base + head_stride;
  const ulong v_in_base = k_in_base + head_stride;

  const uint i0 = pair;
  const uint i1 = pair + half_dim;

  const float q0 = float(qkv[q_in_base + i0]);
  const float q1 = float(qkv[q_in_base + i1]);
  q_out[out_base + i0] = bfloat(q0 * cs - q1 * sn);
  q_out[out_base + i1] = bfloat(q1 * cs + q0 * sn);

  const float k0 = float(qkv[k_in_base + i0]);
  const float k1 = float(qkv[k_in_base + i1]);
  k_out[out_base + i0] = bfloat(k0 * cs - k1 * sn);
  k_out[out_base + i1] = bfloat(k1 * cs + k0 * sn);

  v_out[out_base + i0] = qkv[v_in_base + i0];
  v_out[out_base + i1] = qkv[v_in_base + i1];
}

// [VISION:Qwen-VL] Bidirectional multi-image Flash Attention with cu_seqlens isolation.
// 4 simdgroups per TG, 1 Q row per simdgroup, head_dim <= 96 (Qwen3-VL uses 72).
kernel void omlx_m5_vision_flash_attn_bf16(
    device const bfloat *q [[buffer(0)]],
    device const bfloat *k [[buffer(1)]],
    device const bfloat *v [[buffer(2)]],
    device const uint *cu_seqlens [[buffer(3)]],
    device bfloat *out [[buffer(4)]],
    constant VisionFlashAttnParams &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat k_tile[16][96];  // 3,072 B
  threadgroup bfloat v_tile[16][96];  // 3,072 B

  const uint q_idx = tgid.x * 4u + sg;
  const uint head = tgid.y;
  if (head >= p.num_heads || tgid.x * 4u >= p.patches) {
    return;
  }

  // All 4 consecutive Q rows map within their own image span in cu_seqlens.
  // Compute both the union KV span [min_start, max_end) for cooperative loading
  // and this row's exact [my_start, my_end) mask.
  uint my_start = 0u;
  uint my_end = 0u;
  if (q_idx < p.patches) {
    for (uint im = 0u; im < p.num_images; ++im) {
      const uint s = cu_seqlens[im];
      const uint e = cu_seqlens[im + 1u];
      if (q_idx >= s && q_idx < e) {
        my_start = s;
        my_end = e;
        break;
      }
    }
  }
  const uint block_q_end = min(tgid.x * 4u + 4u, p.patches) - 1u;
  const uint q_first = tgid.x * 4u;
  uint union_start = p.patches;
  uint union_end = 0u;
  for (uint im = 0u; im < p.num_images; ++im) {
    const uint s = cu_seqlens[im];
    const uint e = cu_seqlens[im + 1u];
    if (e > q_first && s <= block_q_end) {
      union_start = min(union_start, s);
      union_end = max(union_end, e);
    }
  }
  if (union_start >= union_end) {
    return;
  }

  const uint hd = p.head_dim;
  const ulong row_stride = ulong(p.num_heads) * hd;
  const bool q_valid = (q_idx < p.patches) && (my_end > my_start);
  const ulong q_off = q_valid ? (ulong(q_idx) * row_stride + ulong(head) * hd) : 0ul;

  const float q0 = (q_valid && lane < hd) ? float(q[q_off + lane]) : 0.0f;
  const float q1 = (q_valid && (lane + 32u) < hd) ? float(q[q_off + lane + 32u]) : 0.0f;
  const float q2 = (q_valid && (lane + 64u) < hd) ? float(q[q_off + lane + 64u]) : 0.0f;

  float m_run = -INFINITY;
  float l_run = 0.0f;
  float o0 = 0.0f;
  float o1 = 0.0f;
  float o2 = 0.0f;

  for (uint k0 = union_start; k0 < union_end; k0 += 16u) {
    const uint tile_len = min(16u, union_end - k0);
    // 128 threads load tile_len * hd BF16 elements for K and V.
    const uint total_elems = tile_len * hd;
    for (uint idx = tid; idx < total_elems; idx += 128u) {
      const uint r = idx / hd;
      const uint d = idx - r * hd;
      const ulong kv_off = ulong(k0 + r) * row_stride + ulong(head) * hd + d;
      k_tile[r][d] = k[kv_off];
      v_tile[r][d] = v[kv_off];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (q_valid) {
      for (uint r = 0u; r < tile_len; ++r) {
        const uint gk = k0 + r;
        if (gk < my_start || gk >= my_end) {
          continue;
        }
        float part = 0.0f;
        if (lane < hd) {
          part += q0 * float(k_tile[r][lane]);
        }
        if ((lane + 32u) < hd) {
          part += q1 * float(k_tile[r][lane + 32u]);
        }
        if ((lane + 64u) < hd) {
          part += q2 * float(k_tile[r][lane + 64u]);
        }
        const float score = simd_sum(part) * p.scale;
        const float m_new = max(m_run, score);
        const float alpha = (m_run == -INFINITY) ? 0.0f : exp(m_run - m_new);
        const float prob = exp(score - m_new);
        l_run = l_run * alpha + prob;
        m_run = m_new;
        if (lane < hd) {
          o0 = o0 * alpha + prob * float(v_tile[r][lane]);
        }
        if ((lane + 32u) < hd) {
          o1 = o1 * alpha + prob * float(v_tile[r][lane + 32u]);
        }
        if ((lane + 64u) < hd) {
          o2 = o2 * alpha + prob * float(v_tile[r][lane + 64u]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (q_valid && l_run > 0.0f) {
    const float inv_l = 1.0f / l_run;
    if (lane < hd) {
      out[q_off + lane] = bfloat(o0 * inv_l);
    }
    if ((lane + 32u) < hd) {
      out[q_off + lane + 32u] = bfloat(o1 * inv_l);
    }
    if ((lane + 64u) < hd) {
      out[q_off + lane + 64u] = bfloat(o2 * inv_l);
    }
  }
}

// [VISION:Qwen-VL] Overwrite hidden[t, :] with vision_embeds[idx, :] when map[t] >= 0.
// Must execute after embedding_lookup and BEFORE qwen4_hc_expand.
kernel void omlx_m5_embed_vision_scatter_bf16(
    device bfloat *hidden [[buffer(0)]],
    device const bfloat *vision_embeds [[buffer(1)]],
    device const int *chunk_vis_idx [[buffer(2)]],
    constant VisionScatterParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint d = gid.x;
  const uint t = gid.y;
  if (d >= p.dim || t >= p.tokens) {
    return;
  }
  const int vis_idx = chunk_vis_idx[t];
  if (vis_idx >= 0) {
    hidden[ulong(t) * p.dim + d] =
        vision_embeds[ulong(vis_idx) * p.dim + d];
  }
}
