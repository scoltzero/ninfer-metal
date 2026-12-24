#include "spec_tree_shared.h"
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_stdlib>

using namespace metal;

struct GdnLayerParams {
  uint key_heads;
  uint value_heads;
  uint key_dim;
  uint value_dim;
  uint conv_width;
  uint conv_kernel;
  uint tokens;
  float epsilon;
};

template <bool RoundConv>
inline void gdn_conv_silu(device const bfloat *qkv,
                          device const bfloat *conv_weight,
                          device bfloat *history, device bfloat *convolved,
                          constant GdnLayerParams &params, uint channel) {
  if (channel >= params.conv_width) {
    return;
  }
  const uint history_tokens = params.conv_kernel - 1;
  for (uint token = 0; token < params.tokens; ++token) {
    float sum = 0.0f;
    for (uint tap = 0; tap < params.conv_kernel; ++tap) {
      const int source_token = int(token) + int(tap) - int(history_tokens);
      const float input =
          source_token < 0
              ? float(history[ulong(uint(source_token + int(history_tokens))) *
                                  params.conv_width +
                              channel])
              : float(qkv[ulong(uint(source_token)) * params.conv_width +
                          channel]);
      sum = fma(
          input,
          float(conv_weight[ulong(channel) * params.conv_kernel + tap]), sum);
    }
    if (RoundConv)
      sum = float(bfloat(sum));
    convolved[ulong(token) * params.conv_width + channel] =
        bfloat(sum / (1.0f + exp(-sum)));
  }
  if (params.tokens == 0) {
    return;
  }
  for (uint history_token = 0; history_token < history_tokens;
       ++history_token) {
    const int source_token =
        int(params.tokens) - int(history_tokens) + int(history_token);
    history[ulong(history_token) * params.conv_width + channel] =
        source_token < 0
            ? history[ulong(uint(source_token + int(history_tokens))) *
                          params.conv_width +
                      channel]
            : qkv[ulong(uint(source_token)) * params.conv_width + channel];
  }
}

kernel void omlx_m5_gdn_conv_silu(device const bfloat *qkv [[buffer(0)]],
                                  device const bfloat *conv_weight
                                  [[buffer(1)]],
                                  device bfloat *history [[buffer(2)]],
                                  device bfloat *convolved [[buffer(3)]],
                                  constant GdnLayerParams &params [[buffer(4)]],
                                  uint channel [[thread_position_in_grid]]) {
  gdn_conv_silu<false>(qkv, conv_weight, history, convolved, params, channel);
}

kernel void
omlx_m5_qwen4_gdn_conv_silu(device const bfloat *qkv [[buffer(0)]],
                            device const bfloat *conv_weight [[buffer(1)]],
                            device bfloat *history [[buffer(2)]],
                            device bfloat *convolved [[buffer(3)]],
                            constant GdnLayerParams &params [[buffer(4)]],
                            uint channel [[thread_position_in_grid]]) {
  gdn_conv_silu<true>(qkv, conv_weight, history, convolved, params, channel);
}

// 2D parallel depthwise causal conv + SiLU over (channel, token) for T >= 4.
// `history` is strictly read-only here so zero inter-threadgroup WAR aliasing
// can occur; `omlx_m5_gdn_commit_history` updates `history` after the barrier.
kernel void omlx_m5_gdn_conv_silu_2d(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device const bfloat *history [[buffer(2)]],
    device bfloat *convolved [[buffer(3)]],
    constant GdnLayerParams &params [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint channel = gid.x;
  const uint token = gid.y;
  if (channel >= params.conv_width || token >= params.tokens) {
    return;
  }
  const uint history_tokens = params.conv_kernel - 1;
  float sum = 0.0f;
  for (uint tap = 0; tap < params.conv_kernel; ++tap) {
    const int source_token = int(token) + int(tap) - int(history_tokens);
    const float input =
        source_token < 0
            ? float(history[ulong(uint(source_token + int(history_tokens))) *
                                params.conv_width +
                            channel])
            : float(
                  qkv[ulong(uint(source_token)) * params.conv_width + channel]);
    sum = fma(input,
              float(conv_weight[ulong(channel) * params.conv_kernel + tap]),
              sum);
  }
  convolved[ulong(token) * params.conv_width + channel] =
      bfloat(sum / (1.0f + exp(-sum)));
}

// Coalesced bfloat4 x 8-token register-sliding-window causal conv + SiLU (0 B TG SRAM,
// 0-ULP bit-identical to `omlx_m5_gdn_conv_silu_2d` & `omlx_m5_gdn_conv_silu`).
template <bool RoundConv>
inline void gdn_conv_silu_vec4_t8_impl(
    device const bfloat *qkv,
    device const bfloat *conv_weight,
    device const bfloat *history,
    device bfloat *convolved,
    constant GdnLayerParams &params,
    uint2 gid) {
  const uint ch0 = gid.x * 4u;
  const uint t_base = gid.y * 8u;
  if (ch0 >= params.conv_width || t_base >= params.tokens) {
    return;
  }
  const uint count = min(8u, params.tokens - t_base);
  if (params.conv_kernel == 4u && (params.conv_width & 3u) == 0u) {
    device const bfloat4 *wp = reinterpret_cast<device const bfloat4 *>(
        conv_weight + ulong(ch0) * 4ul);
    const float4 c0 = float4(wp[0]);
    const float4 c1 = float4(wp[1]);
    const float4 c2 = float4(wp[2]);
    const float4 c3 = float4(wp[3]);
    const float4 w0(c0.x, c1.x, c2.x, c3.x);
    const float4 w1(c0.y, c1.y, c2.y, c3.y);
    const float4 w2(c0.z, c1.z, c2.z, c3.z);
    const float4 w3(c0.w, c1.w, c2.w, c3.w);

    auto load_row = [&](int src_tok) -> float4 {
      device const bfloat *p =
          src_tok < 0
              ? (history + ulong(uint(src_tok + 3)) * ulong(params.conv_width) +
                 ulong(ch0))
              : (qkv + ulong(uint(src_tok)) * ulong(params.conv_width) +
                 ulong(ch0));
      return float4(*reinterpret_cast<device const bfloat4 *>(p));
    };

    float4 xm3 = load_row(int(t_base) - 3);
    float4 xm2 = load_row(int(t_base) - 2);
    float4 xm1 = load_row(int(t_base) - 1);

    for (uint s = 0u; s < count; ++s) {
      const uint tok = t_base + s;
      const float4 xcur = float4(*reinterpret_cast<device const bfloat4 *>(
          qkv + ulong(tok) * ulong(params.conv_width) + ulong(ch0)));
      float4 sum = fma(xm3, w0, float4(0.0f));
      sum = fma(xm2, w1, sum);
      sum = fma(xm1, w2, sum);
      sum = fma(xcur, w3, sum);
      if constexpr (RoundConv)
        sum = float4(bfloat4(sum));
      *reinterpret_cast<device bfloat4 *>(
          convolved + ulong(tok) * ulong(params.conv_width) + ulong(ch0)) =
          bfloat4(sum / (1.0f + exp(-sum)));
      xm3 = xm2;
      xm2 = xm1;
      xm1 = xcur;
    }
    return;
  }

  const uint history_tokens = params.conv_kernel - 1u;
  for (uint s = 0u; s < count; ++s) {
    const uint tok = t_base + s;
    for (uint j = 0u; j < 4u && (ch0 + j) < params.conv_width; ++j) {
      const uint ch = ch0 + j;
      float sum = 0.0f;
      for (uint tap = 0u; tap < params.conv_kernel; ++tap) {
        const int src_tok = int(tok) + int(tap) - int(history_tokens);
        const float inp =
            src_tok < 0
                ? float(history[ulong(uint(src_tok + int(history_tokens))) *
                                    params.conv_width +
                                ch])
                : float(qkv[ulong(uint(src_tok)) * params.conv_width + ch]);
        sum = fma(inp,
                  float(conv_weight[ulong(ch) * params.conv_kernel + tap]),
                  sum);
      }
      if constexpr (RoundConv)
        sum = float(bfloat(sum));
      convolved[ulong(tok) * params.conv_width + ch] =
          bfloat(sum / (1.0f + exp(-sum)));
    }
  }
}

kernel void omlx_m5_gdn_conv_silu_vec4_t8(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device const bfloat *history [[buffer(2)]],
    device bfloat *convolved [[buffer(3)]],
    constant GdnLayerParams &params [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  gdn_conv_silu_vec4_t8_impl<false>(qkv, conv_weight, history, convolved,
                                    params, gid);
}

kernel void omlx_m5_qwen4_gdn_conv_silu_vec4_t8(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device const bfloat *history [[buffer(2)]],
    device bfloat *convolved [[buffer(3)]],
    constant GdnLayerParams &params [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  gdn_conv_silu_vec4_t8_impl<true>(qkv, conv_weight, history, convolved, params,
                                   gid);
}

// Explicit RNE keeps intermediate BF16 rounding visible to the Metal compiler.
// A chain of narrowing casts around the two L2 scales can be miscompiled.
inline float gdn_round_bf16(float x) {
  uint u = as_type<uint>(x);
  return as_type<float>((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
}

// IEEE FP16 (`half`) vs FP32 (`float`) GDN state storage helpers (BF16 BANNED:
// 7-bit mantissa stagnates decay in [0.9961, 0.9999]; IEEE FP16 10-bit mantissa
// gives 8x finer decay resolution with FP32 register accumulation).
template <typename StateT>
struct GdnIsHalf {
  enum : bool { value = false };
};
template <>
struct GdnIsHalf<half> {
  enum : bool { value = true };
};

inline float gdn_load_state1(device const float *ptr) { return *ptr; }
inline float gdn_load_state1(device const half *ptr) { return float(*ptr); }
inline void gdn_store_state1(device float *ptr, float v) { *ptr = v; }
inline void gdn_store_state1(device half *ptr, float v) {
  *ptr = half(clamp(v, -65504.0f, 65504.0f));
}
inline float4 gdn_load_state4(device const float *ptr) {
  return *reinterpret_cast<device const float4 *>(ptr);
}
inline float4 gdn_load_state4(device const half *ptr) {
  return float4(*reinterpret_cast<device const half4 *>(ptr));
}
inline void gdn_store_state4(device float *ptr, float4 v) {
  *reinterpret_cast<device float4 *>(ptr) = v;
}
inline void gdn_store_state4(device half *ptr, float4 v) {
  *reinterpret_cast<device half4 *>(ptr) =
      half4(clamp(v, -65504.0f, 65504.0f));
}
inline float gdn_quant_f16_state1(float v) {
  return float(half(clamp(v, -65504.0f, 65504.0f)));
}
inline float4 gdn_quant_f16_state4(float4 v) {
  return float4(half4(clamp(v, -65504.0f, 65504.0f)));
}

template <bool L2, typename StateT = float>
inline void
gdn_recurrent(device const bfloat *convolved, device const bfloat *a,
              device const bfloat *b, device const bfloat *a_log,
              device const bfloat *dt_bias, device StateT *state,
              device bfloat *recurrent, constant GdnLayerParams &params,
              uint lane, uint3 tg_position) {
  const uint row_index = tg_position.y;
  const uint value_width = params.value_heads * params.value_dim;
  if (row_index >= value_width || params.tokens == 0)
    return;
  const uint value_head = row_index / params.value_dim;
  const uint value_index = row_index - value_head * params.value_dim;
  const uint repeat = params.value_heads / params.key_heads;
  const uint key_head = value_head / repeat;
  const uint key_width = params.key_heads * params.key_dim;
  device StateT *state_row = state + ulong(row_index) * params.key_dim;
  const float inverse_scale = rsqrt(float(params.key_dim));
  const auto square_add = [](float x, float acc) {
    return L2 ? acc + float(bfloat(x * x)) : fma(x, x, acc);
  };
  const auto inv_norm = [&](float sum) {
    return L2 ? gdn_round_bf16(
                    rsqrt(gdn_round_bf16(gdn_round_bf16(sum) + 1.e-6f)))
              : rsqrt(sum / float(params.key_dim) + 1.e-6f);
  };
  const auto key_value = [&](float x, float inv) {
    return L2 ? float(bfloat(x * inv)) : x * inv * inverse_scale;
  };
  const auto query_value = [&](float x, float inv) {
    return L2 ? gdn_round_bf16(gdn_round_bf16(x * inv) *
                               gdn_round_bf16(inverse_scale))
              : x * inv * inverse_scale * inverse_scale;
  };
  const float dt_bias_val = lane == 0 ? float(dt_bias[value_head]) : 0.0f;
  const float neg_exp_a = lane == 0 ? -exp(float(a_log[value_head])) : 0.0f;
  const ulong q_head_offset = ulong(key_head) * params.key_dim;
  const ulong k_head_offset = ulong(key_width) + q_head_offset;
  const ulong v_elem_offset =
      ulong(2 * key_width) + ulong(value_head * params.value_dim + value_index);

  if (params.key_dim == 128) {
    float s0 = gdn_load_state1(state_row + lane);
    float s1 = gdn_load_state1(state_row + lane + 32);
    float s2 = gdn_load_state1(state_row + lane + 64);
    float s3 = gdn_load_state1(state_row + lane + 96);

    for (uint token = 0; token < params.tokens; ++token) {
      device const bfloat *token_row =
          convolved + ulong(token) * params.conv_width;
      device const bfloat *query = token_row + q_head_offset;
      device const bfloat *key = token_row + k_head_offset;

      const float q0 = float(query[lane]);
      const float q1 = float(query[lane + 32]);
      const float q2 = float(query[lane + 64]);
      const float q3 = float(query[lane + 96]);
      const float k0 = float(key[lane]);
      const float k1 = float(key[lane + 32]);
      const float k2 = float(key[lane + 64]);
      const float k3 = float(key[lane + 96]);

      float query_square = square_add(q0, 0.0f);
      query_square = square_add(q1, query_square);
      query_square = square_add(q2, query_square);
      query_square = square_add(q3, query_square);

      float key_square = square_add(k0, 0.0f);
      key_square = square_add(k1, key_square);
      key_square = square_add(k2, key_square);
      key_square = square_add(k3, key_square);

      const float query_inverse = inv_norm(simd_sum(query_square));
      const float key_inverse = inv_norm(simd_sum(key_square));

      float decay = 0.0f;
      float beta = 0.0f;
      float v_val = 0.0f;
      if (lane == 0) {
        const ulong h_idx = ulong(token) * params.value_heads + value_head;
        float activation = float(a[h_idx]) + dt_bias_val;
        if (L2)
          activation = float(bfloat(activation));
        const float softplus =
            activation > 20.0f ? activation : log(1.0f + exp(activation));
        decay = exp(neg_exp_a * (L2 ? float(bfloat(softplus)) : softplus));
        beta = 1.0f / (1.0f + exp(-float(b[h_idx])));
        if (L2)
          beta = float(bfloat(beta));
        v_val = float(token_row[v_elem_offset]);
      }
      decay = simd_broadcast_first(decay);
      beta = simd_broadcast_first(beta);
      v_val = simd_broadcast_first(v_val);

      const float nk0 = key_value(k0, key_inverse);
      const float nk1 = key_value(k1, key_inverse);
      const float nk2 = key_value(k2, key_inverse);
      const float nk3 = key_value(k3, key_inverse);

      s0 *= decay;
      float memory = fma(s0, nk0, 0.0f);
      s1 *= decay;
      memory = fma(s1, nk1, memory);
      s2 *= decay;
      memory = fma(s2, nk2, memory);
      s3 *= decay;
      memory = fma(s3, nk3, memory);
      memory = simd_sum(memory);

      const float delta = (v_val - memory) * beta;

      s0 = fma(nk0, delta, s0);
      float projected = fma(s0, query_value(q0, query_inverse), 0.0f);
      s1 = fma(nk1, delta, s1);
      projected = fma(s1, query_value(q1, query_inverse), projected);
      s2 = fma(nk2, delta, s2);
      projected = fma(s2, query_value(q2, query_inverse), projected);
      s3 = fma(nk3, delta, s3);
      projected = fma(s3, query_value(q3, query_inverse), projected);
      projected = simd_sum(projected);
      if (lane == 0) {
        recurrent[ulong(token) * value_width + row_index] = bfloat(projected);
      }
      if constexpr (GdnIsHalf<StateT>::value) {
        s0 = gdn_quant_f16_state1(s0);
        s1 = gdn_quant_f16_state1(s1);
        s2 = gdn_quant_f16_state1(s2);
        s3 = gdn_quant_f16_state1(s3);
      }
    }

    gdn_store_state1(state_row + lane, s0);
    gdn_store_state1(state_row + lane + 32, s1);
    gdn_store_state1(state_row + lane + 64, s2);
    gdn_store_state1(state_row + lane + 96, s3);
    return;
  }

  float s_reg[8];
#pragma clang loop unroll(full)
  for (uint idx = 0; idx < 8; ++idx) {
    const uint feature = lane + idx * 32;
    s_reg[idx] =
        feature < params.key_dim ? gdn_load_state1(state_row + feature) : 0.0f;
  }

  for (uint token = 0; token < params.tokens; ++token) {
    device const bfloat *token_row =
        convolved + ulong(token) * params.conv_width;
    device const bfloat *query = token_row + q_head_offset;
    device const bfloat *key = token_row + k_head_offset;

    float q_reg[8];
    float k_reg[8];
    float query_square = 0.0f;
    float key_square = 0.0f;
#pragma clang loop unroll(full)
    for (uint idx = 0; idx < 8; ++idx) {
      const uint feature = lane + idx * 32;
      if (feature < params.key_dim) {
        const float q = float(query[feature]);
        const float k = float(key[feature]);
        q_reg[idx] = q;
        k_reg[idx] = k;
        query_square = square_add(q, query_square);
        key_square = square_add(k, key_square);
      } else {
        q_reg[idx] = 0.0f;
        k_reg[idx] = 0.0f;
      }
    }
    const float query_inverse = inv_norm(simd_sum(query_square));
    const float key_inverse = inv_norm(simd_sum(key_square));

    float decay = 0.0f;
    float beta = 0.0f;
    float v_val = 0.0f;
    if (lane == 0) {
      const ulong h_idx = ulong(token) * params.value_heads + value_head;
      float activation = float(a[h_idx]) + dt_bias_val;
      if (L2)
        activation = float(bfloat(activation));
      const float softplus =
          activation > 20.0f ? activation : log(1.0f + exp(activation));
      decay = exp(neg_exp_a * (L2 ? float(bfloat(softplus)) : softplus));
      beta = 1.0f / (1.0f + exp(-float(b[h_idx])));
      if (L2)
        beta = float(bfloat(beta));
      v_val = float(token_row[v_elem_offset]);
    }
    decay = simd_broadcast_first(decay);
    beta = simd_broadcast_first(beta);
    v_val = simd_broadcast_first(v_val);

    float memory = 0.0f;
#pragma clang loop unroll(full)
    for (uint idx = 0; idx < 8; ++idx) {
      const uint feature = lane + idx * 32;
      if (feature < params.key_dim) {
        s_reg[idx] *= decay;
        const float normalized_key = key_value(k_reg[idx], key_inverse);
        memory = fma(s_reg[idx], normalized_key, memory);
      }
    }
    memory = simd_sum(memory);
    const float delta = (v_val - memory) * beta;
    float projected = 0.0f;
#pragma clang loop unroll(full)
    for (uint idx = 0; idx < 8; ++idx) {
      const uint feature = lane + idx * 32;
      if (feature < params.key_dim) {
        const float normalized_key = key_value(k_reg[idx], key_inverse);
        s_reg[idx] = fma(normalized_key, delta, s_reg[idx]);
        const float normalized_query = query_value(q_reg[idx], query_inverse);
        projected = fma(s_reg[idx], normalized_query, projected);
      }
    }
    projected = simd_sum(projected);
    if (lane == 0) {
      recurrent[ulong(token) * value_width + row_index] = bfloat(projected);
    }
    if constexpr (GdnIsHalf<StateT>::value) {
#pragma clang loop unroll(full)
      for (uint idx = 0; idx < 8; ++idx) {
        const uint feature = lane + idx * 32;
        if (feature < params.key_dim) {
          s_reg[idx] = gdn_quant_f16_state1(s_reg[idx]);
        }
      }
    }
  }

#pragma clang loop unroll(full)
  for (uint idx = 0; idx < 8; ++idx) {
    const uint feature = lane + idx * 32;
    if (feature < params.key_dim) {
      gdn_store_state1(state_row + feature, s_reg[idx]);
    }
  }
}

kernel void omlx_m5_gdn_recurrent(device const bfloat *convolved [[buffer(0)]],
                                  device const bfloat *a [[buffer(1)]],
                                  device const bfloat *b [[buffer(2)]],
                                  device const bfloat *a_log [[buffer(3)]],
                                  device const bfloat *dt_bias [[buffer(4)]],
                                  device float *state [[buffer(5)]],
                                  device bfloat *recurrent [[buffer(6)]],
                                  constant GdnLayerParams &params [[buffer(7)]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint3 tg_position
                                  [[threadgroup_position_in_grid]]) {
  gdn_recurrent<false, float>(convolved, a, b, a_log, dt_bias, state, recurrent,
                              params, lane, tg_position);
}

kernel void omlx_m5_qwen4_gdn_recurrent(
    device const bfloat *convolved [[buffer(0)]],
    device const bfloat *a [[buffer(1)]], device const bfloat *b [[buffer(2)]],
    device const bfloat *a_log [[buffer(3)]],
    device const bfloat *dt_bias [[buffer(4)]],
    device float *state [[buffer(5)]], device bfloat *recurrent [[buffer(6)]],
    constant GdnLayerParams &params [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  gdn_recurrent<true, float>(convolved, a, b, a_log, dt_bias, state, recurrent,
                             params, lane, tg_position);
}

kernel void omlx_m5_gdn_recurrent_f16state(
    device const bfloat *convolved [[buffer(0)]],
    device const bfloat *a [[buffer(1)]], device const bfloat *b [[buffer(2)]],
    device const bfloat *a_log [[buffer(3)]],
    device const bfloat *dt_bias [[buffer(4)]],
    device half *state [[buffer(5)]], device bfloat *recurrent [[buffer(6)]],
    constant GdnLayerParams &params [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  gdn_recurrent<false, half>(convolved, a, b, a_log, dt_bias, state, recurrent,
                             params, lane, tg_position);
}

kernel void omlx_m5_qwen4_gdn_recurrent_f16state(
    device const bfloat *convolved [[buffer(0)]],
    device const bfloat *a [[buffer(1)]], device const bfloat *b [[buffer(2)]],
    device const bfloat *a_log [[buffer(3)]],
    device const bfloat *dt_bias [[buffer(4)]],
    device half *state [[buffer(5)]], device bfloat *recurrent [[buffer(6)]],
    constant GdnLayerParams &params [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  gdn_recurrent<true, half>(convolved, a, b, a_log, dt_bias, state, recurrent,
                            params, lane, tg_position);
}

// Exact-recurrence TB=8 threadgroup-staged GDN prefill (`key_dim == 128`,
// `value_dim % 16 == 0`). 4 SIMDgroups (128 threads/TG) own 16 consecutive
// `value_index` rows (`4` rows/SG), staging 8 normalized Q/K vectors, V slices,
// and gates in threadgroup SRAM while executing the exact 32-lane `simd_sum`
// FP32 recurrence (`0 ULP` bit-identical to `omlx_m5_gdn_recurrent`).
template <bool L2, typename StateT = float>
inline void gdn_recurrent_tb8_impl(
    device const bfloat *convolved,
    device const bfloat *a,
    device const bfloat *b,
    device const bfloat *a_log,
    device const bfloat *dt_bias,
    device StateT *state,
    device bfloat *recurrent,
    threadgroup float (&tg_nk)[8][128],
    threadgroup float (&tg_nq)[8][128],
    threadgroup float (&tg_v)[8][16],
    threadgroup float (&tg_decay)[8],
    threadgroup float (&tg_beta)[8],
    constant GdnLayerParams &params,
    uint lane,
    uint sg,
    uint3 tg_position) {
  const uint row_block_base = tg_position.y * 16u;
  const uint value_width = params.value_heads * params.value_dim;
  if (row_block_base >= value_width || params.tokens == 0) {
    return;
  }
  const uint tid = sg * 32u + lane;
  const uint value_head = row_block_base / params.value_dim;
  const uint dv0 = row_block_base - value_head * params.value_dim;
  const uint repeat = params.value_heads / params.key_heads;
  const uint key_head = value_head / repeat;
  const uint key_width = params.key_heads * 128u;
  const float inverse_scale = rsqrt(128.0f);
  const auto square_add = [](float x, float acc) {
    return L2 ? acc + float(bfloat(x * x)) : fma(x, x, acc);
  };
  const auto inv_norm = [&](float sum) {
    return L2 ? gdn_round_bf16(
                    rsqrt(gdn_round_bf16(gdn_round_bf16(sum) + 1.e-6f)))
              : rsqrt(sum / 128.0f + 1.0e-6f);
  };
  const auto key_value = [&](float x, float inv) {
    return L2 ? float(bfloat(x * inv)) : x * inv * inverse_scale;
  };
  const auto query_value = [&](float x, float inv) {
    return L2 ? gdn_round_bf16(gdn_round_bf16(x * inv) *
                               gdn_round_bf16(inverse_scale))
              : x * inv * inverse_scale * inverse_scale;
  };
  const float dt_bias_val = float(dt_bias[value_head]);
  const float neg_exp_a = -exp(float(a_log[value_head]));
  const ulong q_head_offset = ulong(key_head) * 128u;
  const ulong k_head_offset = ulong(key_width) + q_head_offset;
  const ulong v_block_offset =
      ulong(2u * key_width) + ulong(value_head * params.value_dim + dv0);

  const uint row_sg = row_block_base + sg * 4u;
  device StateT *st0_ptr = state + ulong(row_sg + 0u) * 128u;
  device StateT *st1_ptr = state + ulong(row_sg + 1u) * 128u;
  device StateT *st2_ptr = state + ulong(row_sg + 2u) * 128u;
  device StateT *st3_ptr = state + ulong(row_sg + 3u) * 128u;

  float r0_s0 = gdn_load_state1(st0_ptr + lane),
        r0_s1 = gdn_load_state1(st0_ptr + lane + 32u),
        r0_s2 = gdn_load_state1(st0_ptr + lane + 64u),
        r0_s3 = gdn_load_state1(st0_ptr + lane + 96u);
  float r1_s0 = gdn_load_state1(st1_ptr + lane),
        r1_s1 = gdn_load_state1(st1_ptr + lane + 32u),
        r1_s2 = gdn_load_state1(st1_ptr + lane + 64u),
        r1_s3 = gdn_load_state1(st1_ptr + lane + 96u);
  float r2_s0 = gdn_load_state1(st2_ptr + lane),
        r2_s1 = gdn_load_state1(st2_ptr + lane + 32u),
        r2_s2 = gdn_load_state1(st2_ptr + lane + 64u),
        r2_s3 = gdn_load_state1(st2_ptr + lane + 96u);
  float r3_s0 = gdn_load_state1(st3_ptr + lane),
        r3_s1 = gdn_load_state1(st3_ptr + lane + 32u),
        r3_s2 = gdn_load_state1(st3_ptr + lane + 64u),
        r3_s3 = gdn_load_state1(st3_ptr + lane + 96u);

  for (uint t0 = 0; t0 < params.tokens; t0 += 8u) {
    const uint tt = min(8u, params.tokens - t0);

    // Cooperatively normalize Q and K for up to 8 tokens (1 SIMDgroup per token).
    for (uint sub = sg; sub < tt; sub += 4u) {
      device const bfloat *token_row =
          convolved + ulong(t0 + sub) * params.conv_width;
      device const bfloat *query = token_row + q_head_offset;
      device const bfloat *key = token_row + k_head_offset;

      const float q0 = float(query[lane]);
      const float q1 = float(query[lane + 32u]);
      const float q2 = float(query[lane + 64u]);
      const float q3 = float(query[lane + 96u]);
      const float k0 = float(key[lane]);
      const float k1 = float(key[lane + 32u]);
      const float k2 = float(key[lane + 64u]);
      const float k3 = float(key[lane + 96u]);

      float query_square = square_add(q0, 0.0f);
      query_square = square_add(q1, query_square);
      query_square = square_add(q2, query_square);
      query_square = square_add(q3, query_square);

      float key_square = square_add(k0, 0.0f);
      key_square = square_add(k1, key_square);
      key_square = square_add(k2, key_square);
      key_square = square_add(k3, key_square);

      const float query_inverse = inv_norm(simd_sum(query_square));
      const float key_inverse = inv_norm(simd_sum(key_square));

      tg_nk[sub][lane] = key_value(k0, key_inverse);
      tg_nk[sub][lane + 32u] = key_value(k1, key_inverse);
      tg_nk[sub][lane + 64u] = key_value(k2, key_inverse);
      tg_nk[sub][lane + 96u] = key_value(k3, key_inverse);

      tg_nq[sub][lane] = query_value(q0, query_inverse);
      tg_nq[sub][lane + 32u] = query_value(q1, query_inverse);
      tg_nq[sub][lane + 64u] = query_value(q2, query_inverse);
      tg_nq[sub][lane + 96u] = query_value(q3, query_inverse);
    }

    if (tid < tt) {
      const ulong h_idx = ulong(t0 + tid) * params.value_heads + value_head;
      float activation = float(a[h_idx]) + dt_bias_val;
      if (L2)
        activation = float(bfloat(activation));
      const float softplus =
          activation > 20.0f ? activation : log(1.0f + exp(activation));
      tg_decay[tid] = exp(neg_exp_a * (L2 ? float(bfloat(softplus)) : softplus));
      float beta = 1.0f / (1.0f + exp(-float(b[h_idx])));
      if (L2)
        beta = float(bfloat(beta));
      tg_beta[tid] = beta;
    }

    for (uint idx = tid; idx < tt * 16u; idx += 128u) {
      const uint r = idx >> 4u;
      const uint c = idx & 15u;
      tg_v[r][c] = float(
          convolved[ulong(t0 + r) * params.conv_width + v_block_offset + c]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0; r < tt; ++r) {
      const float decay = tg_decay[r];
      const float beta = tg_beta[r];
      const float nk0 = tg_nk[r][lane];
      const float nk1 = tg_nk[r][lane + 32u];
      const float nk2 = tg_nk[r][lane + 64u];
      const float nk3 = tg_nk[r][lane + 96u];
      const float nq0 = tg_nq[r][lane];
      const float nq1 = tg_nq[r][lane + 32u];
      const float nq2 = tg_nq[r][lane + 64u];
      const float nq3 = tg_nq[r][lane + 96u];
      const ulong out_base = ulong(t0 + r) * value_width + row_sg;

      // Row 0
      {
        const float v_val = tg_v[r][sg * 4u + 0u];
        r0_s0 *= decay;
        float mem = fma(r0_s0, nk0, 0.0f);
        r0_s1 *= decay;
        mem = fma(r0_s1, nk1, mem);
        r0_s2 *= decay;
        mem = fma(r0_s2, nk2, mem);
        r0_s3 *= decay;
        mem = fma(r0_s3, nk3, mem);
        const float delta = (v_val - simd_sum(mem)) * beta;
        r0_s0 = fma(nk0, delta, r0_s0);
        float proj = fma(r0_s0, nq0, 0.0f);
        r0_s1 = fma(nk1, delta, r0_s1);
        proj = fma(r0_s1, nq1, proj);
        r0_s2 = fma(nk2, delta, r0_s2);
        proj = fma(r0_s2, nq2, proj);
        r0_s3 = fma(nk3, delta, r0_s3);
        proj = fma(r0_s3, nq3, proj);
        proj = simd_sum(proj);
        if (lane == 0)
          recurrent[out_base + 0u] = bfloat(proj);
      }
      // Row 1
      {
        const float v_val = tg_v[r][sg * 4u + 1u];
        r1_s0 *= decay;
        float mem = fma(r1_s0, nk0, 0.0f);
        r1_s1 *= decay;
        mem = fma(r1_s1, nk1, mem);
        r1_s2 *= decay;
        mem = fma(r1_s2, nk2, mem);
        r1_s3 *= decay;
        mem = fma(r1_s3, nk3, mem);
        const float delta = (v_val - simd_sum(mem)) * beta;
        r1_s0 = fma(nk0, delta, r1_s0);
        float proj = fma(r1_s0, nq0, 0.0f);
        r1_s1 = fma(nk1, delta, r1_s1);
        proj = fma(r1_s1, nq1, proj);
        r1_s2 = fma(nk2, delta, r1_s2);
        proj = fma(r1_s2, nq2, proj);
        r1_s3 = fma(nk3, delta, r1_s3);
        proj = fma(r1_s3, nq3, proj);
        proj = simd_sum(proj);
        if (lane == 0)
          recurrent[out_base + 1u] = bfloat(proj);
      }
      // Row 2
      {
        const float v_val = tg_v[r][sg * 4u + 2u];
        r2_s0 *= decay;
        float mem = fma(r2_s0, nk0, 0.0f);
        r2_s1 *= decay;
        mem = fma(r2_s1, nk1, mem);
        r2_s2 *= decay;
        mem = fma(r2_s2, nk2, mem);
        r2_s3 *= decay;
        mem = fma(r2_s3, nk3, mem);
        const float delta = (v_val - simd_sum(mem)) * beta;
        r2_s0 = fma(nk0, delta, r2_s0);
        float proj = fma(r2_s0, nq0, 0.0f);
        r2_s1 = fma(nk1, delta, r2_s1);
        proj = fma(r2_s1, nq1, proj);
        r2_s2 = fma(nk2, delta, r2_s2);
        proj = fma(r2_s2, nq2, proj);
        r2_s3 = fma(nk3, delta, r2_s3);
        proj = fma(r2_s3, nq3, proj);
        proj = simd_sum(proj);
        if (lane == 0)
          recurrent[out_base + 2u] = bfloat(proj);
      }
      // Row 3
      {
        const float v_val = tg_v[r][sg * 4u + 3u];
        r3_s0 *= decay;
        float mem = fma(r3_s0, nk0, 0.0f);
        r3_s1 *= decay;
        mem = fma(r3_s1, nk1, mem);
        r3_s2 *= decay;
        mem = fma(r3_s2, nk2, mem);
        r3_s3 *= decay;
        mem = fma(r3_s3, nk3, mem);
        const float delta = (v_val - simd_sum(mem)) * beta;
        r3_s0 = fma(nk0, delta, r3_s0);
        float proj = fma(r3_s0, nq0, 0.0f);
        r3_s1 = fma(nk1, delta, r3_s1);
        proj = fma(r3_s1, nq1, proj);
        r3_s2 = fma(nk2, delta, r3_s2);
        proj = fma(r3_s2, nq2, proj);
        r3_s3 = fma(nk3, delta, r3_s3);
        proj = fma(r3_s3, nq3, proj);
        proj = simd_sum(proj);
        if (lane == 0)
          recurrent[out_base + 3u] = bfloat(proj);
      }
      if constexpr (GdnIsHalf<StateT>::value) {
        r0_s0 = gdn_quant_f16_state1(r0_s0);
        r0_s1 = gdn_quant_f16_state1(r0_s1);
        r0_s2 = gdn_quant_f16_state1(r0_s2);
        r0_s3 = gdn_quant_f16_state1(r0_s3);
        r1_s0 = gdn_quant_f16_state1(r1_s0);
        r1_s1 = gdn_quant_f16_state1(r1_s1);
        r1_s2 = gdn_quant_f16_state1(r1_s2);
        r1_s3 = gdn_quant_f16_state1(r1_s3);
        r2_s0 = gdn_quant_f16_state1(r2_s0);
        r2_s1 = gdn_quant_f16_state1(r2_s1);
        r2_s2 = gdn_quant_f16_state1(r2_s2);
        r2_s3 = gdn_quant_f16_state1(r2_s3);
        r3_s0 = gdn_quant_f16_state1(r3_s0);
        r3_s1 = gdn_quant_f16_state1(r3_s1);
        r3_s2 = gdn_quant_f16_state1(r3_s2);
        r3_s3 = gdn_quant_f16_state1(r3_s3);
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  gdn_store_state1(st0_ptr + lane, r0_s0);
  gdn_store_state1(st0_ptr + lane + 32u, r0_s1);
  gdn_store_state1(st0_ptr + lane + 64u, r0_s2);
  gdn_store_state1(st0_ptr + lane + 96u, r0_s3);

  gdn_store_state1(st1_ptr + lane, r1_s0);
  gdn_store_state1(st1_ptr + lane + 32u, r1_s1);
  gdn_store_state1(st1_ptr + lane + 64u, r1_s2);
  gdn_store_state1(st1_ptr + lane + 96u, r1_s3);

  gdn_store_state1(st2_ptr + lane, r2_s0);
  gdn_store_state1(st2_ptr + lane + 32u, r2_s1);
  gdn_store_state1(st2_ptr + lane + 64u, r2_s2);
  gdn_store_state1(st2_ptr + lane + 96u, r2_s3);

  gdn_store_state1(st3_ptr + lane, r3_s0);
  gdn_store_state1(st3_ptr + lane + 32u, r3_s1);
  gdn_store_state1(st3_ptr + lane + 64u, r3_s2);
  gdn_store_state1(st3_ptr + lane + 96u, r3_s3);
}

kernel void omlx_m5_gdn_recurrent_tb8(
    device const bfloat *convolved [[buffer(0)]],
    device const bfloat *a [[buffer(1)]],
    device const bfloat *b [[buffer(2)]],
    device const bfloat *a_log [[buffer(3)]],
    device const bfloat *dt_bias [[buffer(4)]],
    device float *state [[buffer(5)]],
    device bfloat *recurrent [[buffer(6)]],
    constant GdnLayerParams &params [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup float tg_nk[8][128];
  threadgroup float tg_nq[8][128];
  threadgroup float tg_v[8][16];
  threadgroup float tg_decay[8];
  threadgroup float tg_beta[8];
  gdn_recurrent_tb8_impl<false, float>(convolved, a, b, a_log, dt_bias, state,
                                       recurrent, tg_nk, tg_nq, tg_v, tg_decay,
                                       tg_beta, params, lane, sg, tg_position);
}

kernel void omlx_m5_qwen4_gdn_recurrent_tb8(
    device const bfloat *convolved [[buffer(0)]],
    device const bfloat *a [[buffer(1)]],
    device const bfloat *b [[buffer(2)]],
    device const bfloat *a_log [[buffer(3)]],
    device const bfloat *dt_bias [[buffer(4)]],
    device float *state [[buffer(5)]],
    device bfloat *recurrent [[buffer(6)]],
    constant GdnLayerParams &params [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup float tg_nk[8][128];
  threadgroup float tg_nq[8][128];
  threadgroup float tg_v[8][16];
  threadgroup float tg_decay[8];
  threadgroup float tg_beta[8];
  gdn_recurrent_tb8_impl<true, float>(convolved, a, b, a_log, dt_bias, state,
                                      recurrent, tg_nk, tg_nq, tg_v, tg_decay,
                                      tg_beta, params, lane, sg, tg_position);
}

kernel void omlx_m5_gdn_recurrent_tb8_f16state(
    device const bfloat *convolved [[buffer(0)]],
    device const bfloat *a [[buffer(1)]],
    device const bfloat *b [[buffer(2)]],
    device const bfloat *a_log [[buffer(3)]],
    device const bfloat *dt_bias [[buffer(4)]],
    device half *state [[buffer(5)]],
    device bfloat *recurrent [[buffer(6)]],
    constant GdnLayerParams &params [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup float tg_nk[8][128];
  threadgroup float tg_nq[8][128];
  threadgroup float tg_v[8][16];
  threadgroup float tg_decay[8];
  threadgroup float tg_beta[8];
  gdn_recurrent_tb8_impl<false, half>(convolved, a, b, a_log, dt_bias, state,
                                      recurrent, tg_nk, tg_nq, tg_v, tg_decay,
                                      tg_beta, params, lane, sg, tg_position);
}

kernel void omlx_m5_qwen4_gdn_recurrent_tb8_f16state(
    device const bfloat *convolved [[buffer(0)]],
    device const bfloat *a [[buffer(1)]],
    device const bfloat *b [[buffer(2)]],
    device const bfloat *a_log [[buffer(3)]],
    device const bfloat *dt_bias [[buffer(4)]],
    device half *state [[buffer(5)]],
    device bfloat *recurrent [[buffer(6)]],
    constant GdnLayerParams &params [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup float tg_nk[8][128];
  threadgroup float tg_nq[8][128];
  threadgroup float tg_v[8][16];
  threadgroup float tg_decay[8];
  threadgroup float tg_beta[8];
  gdn_recurrent_tb8_impl<true, half>(convolved, a, b, a_log, dt_bias, state,
                                     recurrent, tg_nk, tg_nq, tg_v, tg_decay,
                                     tg_beta, params, lane, sg, tg_position);
}

// P07 diagnostic candidates: keep the row-wise FP32 recurrence and token order.
// Only hoist operands whose ownership is shared by many value rows. These
// kernels are not selected by QwenForward without a full-slice qualification.
kernel void omlx_m5_gdn_prepare_qk_inverse(
    device const bfloat *convolved [[buffer(0)]],
    device float *inverse [[buffer(1)]],
    constant GdnLayerParams &p [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 group [[threadgroup_position_in_grid]]) {
  const uint token = group.y / p.key_heads;
  if (token >= p.tokens) return;
  const uint head = group.y % p.key_heads;
  const uint key_width = p.key_heads * p.key_dim;
  device const bfloat *q =
      convolved + ulong(token) * p.conv_width + ulong(head) * p.key_dim;
  device const bfloat *k = q + key_width;
  float q2 = 0.0f, k2 = 0.0f;
  for (uint d = lane; d < p.key_dim; d += 32) {
    float qv = float(q[d]), kv = float(k[d]);
    q2 = fma(qv, qv, q2);
    k2 = fma(kv, kv, k2);
  }
  const float qi = rsqrt(simd_sum(q2) / float(p.key_dim) + 1.0e-6f);
  const float ki = rsqrt(simd_sum(k2) / float(p.key_dim) + 1.0e-6f);
  if (lane == 0) {
    const ulong offset = (ulong(token) * p.key_heads + head) * 2;
    inverse[offset] = qi;
    inverse[offset + 1] = ki;
  }
}

kernel void omlx_m5_gdn_prepare_gate(
    device const bfloat *a [[buffer(0)]],
    device const bfloat *b [[buffer(1)]],
    device const bfloat *a_log [[buffer(2)]],
    device const bfloat *dt_bias [[buffer(3)]],
    device float *coeff [[buffer(4)]],
    constant GdnLayerParams &p [[buffer(5)]],
    uint i [[thread_position_in_grid]]) {
  if (ulong(i) >= ulong(p.tokens) * p.value_heads) return;
  const uint head = i % p.value_heads;
  const float activation = float(a[i]) + float(dt_bias[head]);
  const float softplus = activation > 20.0f
      ? activation : log(1.0f + exp(activation));
  coeff[ulong(i) * 2] = exp(-exp(float(a_log[head])) * softplus);
  coeff[ulong(i) * 2 + 1] = 1.0f / (1.0f + exp(-float(b[i])));
}

template <bool ShareQK, bool ShareGate>
inline void gdn_recurrent_reuse(
    device const bfloat *convolved, device const bfloat *a,
    device const bfloat *b, device const bfloat *a_log,
    device const bfloat *dt_bias, device float *state,
    device bfloat *recurrent, device const float *qk_inverse,
    device const float *gate_coeff, constant GdnLayerParams &p,
    uint lane, uint row_index) {
  const uint value_width = p.value_heads * p.value_dim;
  if (row_index >= value_width || p.tokens == 0)
    return;
  const uint value_head = row_index / p.value_dim;
  const uint value_index = row_index - value_head * p.value_dim;
  const uint key_head = value_head / (p.value_heads / p.key_heads);
  const uint key_width = p.key_heads * p.key_dim;
  device float *state_row = state + ulong(row_index) * p.key_dim;
  const float inverse_scale = rsqrt(float(p.key_dim));
  const float dt_bias_val =
      (!ShareGate && lane == 0) ? float(dt_bias[value_head]) : 0.0f;
  const float neg_exp_a =
      (!ShareGate && lane == 0) ? -exp(float(a_log[value_head])) : 0.0f;
  const ulong q_head_offset = ulong(key_head) * p.key_dim;
  const ulong k_head_offset = ulong(key_width) + q_head_offset;
  const ulong v_elem_offset =
      ulong(2 * key_width) + ulong(value_head * p.value_dim + value_index);

  float s_reg[8];
#pragma clang loop unroll(full)
  for (uint idx = 0; idx < 8; ++idx) {
    const uint d = lane + idx * 32;
    s_reg[idx] = d < p.key_dim ? state_row[d] : 0.0f;
  }

  for (uint token = 0; token < p.tokens; ++token) {
    device const bfloat *token_row = convolved + ulong(token) * p.conv_width;
    device const bfloat *query = token_row + q_head_offset;
    device const bfloat *key = token_row + k_head_offset;
    float q_reg[8];
    float k_reg[8];
    float query_square = 0.0f, key_square = 0.0f;
#pragma clang loop unroll(full)
    for (uint idx = 0; idx < 8; ++idx) {
      const uint d = lane + idx * 32;
      if (d < p.key_dim) {
        const float q = float(query[d]), k = float(key[d]);
        q_reg[idx] = q;
        k_reg[idx] = k;
        if constexpr (!ShareQK) {
          query_square = fma(q, q, query_square);
          key_square = fma(k, k, key_square);
        }
      } else {
        q_reg[idx] = 0.0f;
        k_reg[idx] = 0.0f;
      }
    }
    float query_inverse, key_inverse;
    if constexpr (ShareQK) {
      const ulong i = (ulong(token) * p.key_heads + key_head) * 2;
      query_inverse = qk_inverse[i];
      key_inverse = qk_inverse[i + 1];
    } else {
      query_inverse = rsqrt(simd_sum(query_square) / float(p.key_dim) + 1.0e-6f);
      key_inverse = rsqrt(simd_sum(key_square) / float(p.key_dim) + 1.0e-6f);
    }
    float decay = 0.0f, beta = 0.0f, v_val = 0.0f;
    if (lane == 0) {
      if constexpr (ShareGate) {
        const ulong i = (ulong(token) * p.value_heads + value_head) * 2;
        decay = gate_coeff[i];
        beta = gate_coeff[i + 1];
      } else {
        const ulong h_idx = ulong(token) * p.value_heads + value_head;
        const float activation = float(a[h_idx]) + dt_bias_val;
        const float softplus = activation > 20.0f
            ? activation : log(1.0f + exp(activation));
        decay = exp(neg_exp_a * softplus);
        beta = 1.0f / (1.0f + exp(-float(b[h_idx])));
      }
      v_val = float(token_row[v_elem_offset]);
    }
    decay = simd_broadcast_first(decay);
    beta = simd_broadcast_first(beta);
    v_val = simd_broadcast_first(v_val);

    float memory = 0.0f;
#pragma clang loop unroll(full)
    for (uint idx = 0; idx < 8; ++idx) {
      const uint d = lane + idx * 32;
      if (d < p.key_dim) {
        s_reg[idx] *= decay;
        const float normalized_key = k_reg[idx] * key_inverse * inverse_scale;
        memory = fma(s_reg[idx], normalized_key, memory);
      }
    }
    memory = simd_sum(memory);
    const float delta = (v_val - memory) * beta;
    float projected = 0.0f;
#pragma clang loop unroll(full)
    for (uint idx = 0; idx < 8; ++idx) {
      const uint d = lane + idx * 32;
      if (d < p.key_dim) {
        const float normalized_key = k_reg[idx] * key_inverse * inverse_scale;
        s_reg[idx] = fma(normalized_key, delta, s_reg[idx]);
        const float normalized_query =
            q_reg[idx] * query_inverse * inverse_scale * inverse_scale;
        projected = fma(s_reg[idx], normalized_query, projected);
      }
    }
    projected = simd_sum(projected);
    if (lane == 0)
      recurrent[ulong(token) * value_width + row_index] = bfloat(projected);
  }

#pragma clang loop unroll(full)
  for (uint idx = 0; idx < 8; ++idx) {
    const uint d = lane + idx * 32;
    if (d < p.key_dim) {
      state_row[d] = s_reg[idx];
    }
  }
}

#define GDN_REUSE_KERNEL(NAME, QK, GATE)                                      \
kernel void NAME(                                                               \
    device const bfloat *convolved [[buffer(0)]],                                \
    device const bfloat *a [[buffer(1)]], device const bfloat *b [[buffer(2)]],  \
    device const bfloat *a_log [[buffer(3)]],                                     \
    device const bfloat *dt_bias [[buffer(4)]],                                   \
    device float *state [[buffer(5)]], device bfloat *recurrent [[buffer(6)]],   \
    device const float *qk_inverse [[buffer(7)]],                                 \
    device const float *gate_coeff [[buffer(8)]],                                 \
    constant GdnLayerParams &p [[buffer(9)]],                                     \
    uint lane [[thread_index_in_simdgroup]],                                     \
    uint3 group [[threadgroup_position_in_grid]]) {                              \
  gdn_recurrent_reuse<QK, GATE>(convolved, a, b, a_log, dt_bias, state,          \
                                recurrent, qk_inverse, gate_coeff, p, lane,     \
                                group.y);                                        \
}
GDN_REUSE_KERNEL(omlx_m5_gdn_recurrent_share_qk, true, false)
GDN_REUSE_KERNEL(omlx_m5_gdn_recurrent_share_gate, false, true)
GDN_REUSE_KERNEL(omlx_m5_gdn_recurrent_share_both, true, true)
#undef GDN_REUSE_KERNEL

template <bool Sigmoid>
inline void
gdn_norm_gate(device const bfloat *recurrent, device const bfloat *z,
              device const bfloat *norm_weight, device bfloat *output,
              constant GdnLayerParams &params, uint lane, uint3 tg_position) {
  const uint logical_head = tg_position.y;
  const uint token = logical_head / params.value_heads;
  if (token >= params.tokens)
    return;
  const uint value_head = logical_head - token * params.value_heads;
  const ulong value_width = ulong(params.value_heads) * params.value_dim;
  device const bfloat *row =
      recurrent + ulong(token) * value_width + ulong(value_head) * params.value_dim;
  device const bfloat *gate =
      z + ulong(token) * value_width + ulong(value_head) * params.value_dim;
  device bfloat *destination =
      output + ulong(token) * value_width + ulong(value_head) * params.value_dim;
  float square_sum = 0.0f;
  for (uint feature = lane; feature < params.value_dim; feature += 32) {
    const float value = float(row[feature]);
    square_sum = fma(value, value, square_sum);
  }
  const float inverse =
      rsqrt(simd_sum(square_sum) / float(params.value_dim) + params.epsilon);
  for (uint feature = lane; feature < params.value_dim; feature += 32) {
    const float gate_value = float(gate[feature]);
    const float normalized =
        float(row[feature]) * inverse * float(norm_weight[feature]);
    destination[feature] =
        bfloat((Sigmoid ? float(bfloat(normalized)) : normalized) *
               (Sigmoid ? 1.0f : gate_value) / (1.0f + exp(-gate_value)));
  }
}

kernel void omlx_m5_gdn_norm_gate(device const bfloat *recurrent [[buffer(0)]],
                                  device const bfloat *z [[buffer(1)]],
                                  device const bfloat *norm_weight
                                  [[buffer(2)]],
                                  device bfloat *output [[buffer(3)]],
                                  constant GdnLayerParams &params [[buffer(4)]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint3 tg_position
                                  [[threadgroup_position_in_grid]]) {
  gdn_norm_gate<false>(recurrent, z, norm_weight, output, params, lane,
                       tg_position);
}

kernel void
omlx_m5_qwen4_gdn_norm_gate(device const bfloat *recurrent [[buffer(0)]],
                            device const bfloat *z [[buffer(1)]],
                            device const bfloat *norm_weight [[buffer(2)]],
                            device bfloat *output [[buffer(3)]],
                            constant GdnLayerParams &params [[buffer(4)]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint3 tg_position
                            [[threadgroup_position_in_grid]]) {
  gdn_norm_gate<true>(recurrent, z, norm_weight, output, params, lane,
                      tg_position);
}

// Fused GDN RMSNorm + SiLU/Sigmoid gate -> FP16 output (for M5 MXFP4 NAX) with tail-row zero padding.
// Grid height = mp * value_heads (mp multiple of 8 >= params.tokens).
template <bool Sigmoid>
inline void gdn_norm_gate_f16_impl(device const bfloat *recurrent,
                                   device const bfloat *z,
                                   device const bfloat *norm_weight,
                                   device half *output_f16,
                                   constant GdnLayerParams &params, uint lane,
                                   uint3 tg_position) {
  const uint logical_head = tg_position.y;
  const uint token = logical_head / params.value_heads;
  const uint value_head = logical_head - token * params.value_heads;
  const ulong value_width = ulong(params.value_heads) * params.value_dim;
  device half *destination =
      output_f16 + ulong(token) * value_width + ulong(value_head) * params.value_dim;
  if (token >= params.tokens) {
    for (uint feature = lane; feature < params.value_dim; feature += 32) {
      destination[feature] = half(0.0h);
    }
    return;
  }
  device const bfloat *row =
      recurrent + ulong(token) * value_width + ulong(value_head) * params.value_dim;
  device const bfloat *gate =
      z + ulong(token) * value_width + ulong(value_head) * params.value_dim;
  float square_sum = 0.0f;
  for (uint feature = lane; feature < params.value_dim; feature += 32) {
    const float value = float(row[feature]);
    square_sum = fma(value, value, square_sum);
  }
  const float inverse =
      rsqrt(simd_sum(square_sum) / float(params.value_dim) + params.epsilon);
  for (uint feature = lane; feature < params.value_dim; feature += 32) {
    const float gate_value = float(gate[feature]);
    const float normalized =
        float(row[feature]) * inverse * float(norm_weight[feature]);
    const float gated =
        float(bfloat((Sigmoid ? float(bfloat(normalized)) : normalized) *
                     (Sigmoid ? 1.0f : gate_value) /
                     (1.0f + exp(-gate_value))));
    destination[feature] = half(clamp(gated, -65504.0f, 65504.0f));
  }
}

kernel void omlx_m5_gdn_norm_gate_f16(device const bfloat *recurrent [[buffer(0)]],
                                      device const bfloat *z [[buffer(1)]],
                                      device const bfloat *norm_weight [[buffer(2)]],
                                      device half *output_f16 [[buffer(3)]],
                                      constant GdnLayerParams &params [[buffer(4)]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint3 tg_position [[threadgroup_position_in_grid]]) {
  gdn_norm_gate_f16_impl<false>(recurrent, z, norm_weight, output_f16, params,
                                lane, tg_position);
}

kernel void omlx_m5_qwen4_gdn_norm_gate_f16(device const bfloat *recurrent [[buffer(0)]],
                                            device const bfloat *z [[buffer(1)]],
                                            device const bfloat *norm_weight [[buffer(2)]],
                                            device half *output_f16 [[buffer(3)]],
                                            constant GdnLayerParams &params [[buffer(4)]],
                                            uint lane [[thread_index_in_simdgroup]],
                                            uint3 tg_position [[threadgroup_position_in_grid]]) {
  gdn_norm_gate_f16_impl<true>(recurrent, z, norm_weight, output_f16, params,
                               lane, tg_position);
}

// Speculative verify GDN recurrence (`state` is strictly read-only `const`!
// Dead `.scratch` writeback eliminated, saving 151 MiB/slot RAM & 453 MiB/round DRAM).
template <bool L2, typename StateT = float>
inline void gdn_record(device const bfloat *convolved, device const bfloat *a,
                       device const bfloat *b, device const bfloat *a_log,
                       device const bfloat *dt_bias, device const StateT *state,
                       device bfloat *recurrent, device float *record_keys,
                       device float *record_decays, device float *record_deltas,
                       constant GdnLayerParams &params, uint lane,
                       uint3 tg_position) {
  const uint row_index = tg_position.y;
  const uint value_width = params.value_heads * params.value_dim;
  if (row_index >= value_width || params.tokens == 0)
    return;
  const uint value_head = row_index / params.value_dim;
  const uint value_index = row_index - value_head * params.value_dim;
  const uint repeat = params.value_heads / params.key_heads;
  const uint key_head = value_head / repeat;
  const uint key_width = params.key_heads * params.key_dim;
  device const StateT *state_row = state + ulong(row_index) * params.key_dim;
  const float inverse_scale = rsqrt(float(params.key_dim));
  const auto square_add = [](float x, float acc) {
    return L2 ? acc + float(bfloat(x * x)) : fma(x, x, acc);
  };
  const auto inv_norm = [&](float sum) {
    return L2 ? gdn_round_bf16(
                    rsqrt(gdn_round_bf16(gdn_round_bf16(sum) + 1.e-6f)))
              : rsqrt(sum / float(params.key_dim) + 1.e-6f);
  };
  const auto key_value = [&](float x, float inv) {
    return L2 ? float(bfloat(x * inv)) : x * inv * inverse_scale;
  };
  const auto query_value = [&](float x, float inv) {
    return L2 ? gdn_round_bf16(gdn_round_bf16(x * inv) *
                               gdn_round_bf16(inverse_scale))
              : x * inv * inverse_scale * inverse_scale;
  };
  const float dt_bias_val = lane == 0 ? float(dt_bias[value_head]) : 0.0f;
  const float neg_exp_a = lane == 0 ? -exp(float(a_log[value_head])) : 0.0f;
  const ulong q_head_offset = ulong(key_head) * params.key_dim;
  const ulong k_head_offset = ulong(key_width) + q_head_offset;
  const ulong v_elem_offset =
      ulong(2 * key_width) + ulong(value_head * params.value_dim + value_index);

  if (params.key_dim == 128) {
    float s0 = gdn_load_state1(state_row + lane);
    float s1 = gdn_load_state1(state_row + lane + 32);
    float s2 = gdn_load_state1(state_row + lane + 64);
    float s3 = gdn_load_state1(state_row + lane + 96);

    for (uint token = 0; token < params.tokens; ++token) {
      device const bfloat *token_row =
          convolved + ulong(token) * params.conv_width;
      device const bfloat *query = token_row + q_head_offset;
      device const bfloat *key = token_row + k_head_offset;

      const float q0 = float(query[lane]);
      const float q1 = float(query[lane + 32]);
      const float q2 = float(query[lane + 64]);
      const float q3 = float(query[lane + 96]);
      const float k0 = float(key[lane]);
      const float k1 = float(key[lane + 32]);
      const float k2 = float(key[lane + 64]);
      const float k3 = float(key[lane + 96]);

      float query_square = square_add(q0, 0.0f);
      query_square = square_add(q1, query_square);
      query_square = square_add(q2, query_square);
      query_square = square_add(q3, query_square);

      float key_square = square_add(k0, 0.0f);
      key_square = square_add(k1, key_square);
      key_square = square_add(k2, key_square);
      key_square = square_add(k3, key_square);

      const float query_inverse = inv_norm(simd_sum(query_square));
      const float key_inverse = inv_norm(simd_sum(key_square));

      float decay = 0.0f;
      float beta = 0.0f;
      float v_val = 0.0f;
      if (lane == 0) {
        const ulong h_idx = ulong(token) * params.value_heads + value_head;
        float activation = float(a[h_idx]) + dt_bias_val;
        if (L2)
          activation = float(bfloat(activation));
        const float softplus =
            activation > 20.0f ? activation : log(1.0f + exp(activation));
        decay = exp(neg_exp_a * (L2 ? float(bfloat(softplus)) : softplus));
        beta = 1.0f / (1.0f + exp(-float(b[h_idx])));
        if (L2)
          beta = float(bfloat(beta));
        v_val = float(token_row[v_elem_offset]);
      }
      decay = simd_broadcast_first(decay);
      beta = simd_broadcast_first(beta);
      v_val = simd_broadcast_first(v_val);

      const float nk0 = key_value(k0, key_inverse);
      const float nk1 = key_value(k1, key_inverse);
      const float nk2 = key_value(k2, key_inverse);
      const float nk3 = key_value(k3, key_inverse);

      s0 *= decay;
      float memory = fma(s0, nk0, 0.0f);
      s1 *= decay;
      memory = fma(s1, nk1, memory);
      s2 *= decay;
      memory = fma(s2, nk2, memory);
      s3 *= decay;
      memory = fma(s3, nk3, memory);
      memory = simd_sum(memory);

      const float delta = (v_val - memory) * beta;
      if (lane == 0) {
        record_deltas[ulong(token) * value_width + row_index] = delta;
        if (value_index == 0)
          record_decays[ulong(token) * params.value_heads + value_head] = decay;
      }
      if (value_index == 0 && value_head % repeat == 0) {
        const ulong k_rec_base = ulong(token) * key_width + q_head_offset;
        record_keys[k_rec_base + lane] = nk0;
        record_keys[k_rec_base + lane + 32] = nk1;
        record_keys[k_rec_base + lane + 64] = nk2;
        record_keys[k_rec_base + lane + 96] = nk3;
      }

      s0 = fma(nk0, delta, s0);
      float projected = fma(s0, query_value(q0, query_inverse), 0.0f);
      s1 = fma(nk1, delta, s1);
      projected = fma(s1, query_value(q1, query_inverse), projected);
      s2 = fma(nk2, delta, s2);
      projected = fma(s2, query_value(q2, query_inverse), projected);
      s3 = fma(nk3, delta, s3);
      projected = fma(s3, query_value(q3, query_inverse), projected);
      projected = simd_sum(projected);
      if (lane == 0) {
        recurrent[ulong(token) * value_width + row_index] = bfloat(projected);
      }
      if constexpr (GdnIsHalf<StateT>::value) {
        s0 = gdn_quant_f16_state1(s0);
        s1 = gdn_quant_f16_state1(s1);
        s2 = gdn_quant_f16_state1(s2);
        s3 = gdn_quant_f16_state1(s3);
      }
    }
    return;
  }

  float s_reg[8];
#pragma clang loop unroll(full)
  for (uint idx = 0; idx < 8; ++idx) {
    const uint feature = lane + idx * 32;
    s_reg[idx] =
        feature < params.key_dim ? gdn_load_state1(state_row + feature) : 0.0f;
  }

  for (uint token = 0; token < params.tokens; ++token) {
    device const bfloat *token_row =
        convolved + ulong(token) * params.conv_width;
    device const bfloat *query = token_row + q_head_offset;
    device const bfloat *key = token_row + k_head_offset;

    float q_reg[8];
    float k_reg[8];
    float query_square = 0.0f;
    float key_square = 0.0f;
#pragma clang loop unroll(full)
    for (uint idx = 0; idx < 8; ++idx) {
      const uint feature = lane + idx * 32;
      if (feature < params.key_dim) {
        const float q = float(query[feature]);
        const float k = float(key[feature]);
        q_reg[idx] = q;
        k_reg[idx] = k;
        query_square = square_add(q, query_square);
        key_square = square_add(k, key_square);
      } else {
        q_reg[idx] = 0.0f;
        k_reg[idx] = 0.0f;
      }
    }
    const float query_inverse = inv_norm(simd_sum(query_square));
    const float key_inverse = inv_norm(simd_sum(key_square));

    float decay = 0.0f;
    float beta = 0.0f;
    float v_val = 0.0f;
    if (lane == 0) {
      const ulong h_idx = ulong(token) * params.value_heads + value_head;
      float activation = float(a[h_idx]) + dt_bias_val;
      if (L2)
        activation = float(bfloat(activation));
      const float softplus =
          activation > 20.0f ? activation : log(1.0f + exp(activation));
      decay = exp(neg_exp_a * (L2 ? float(bfloat(softplus)) : softplus));
      beta = 1.0f / (1.0f + exp(-float(b[h_idx])));
      if (L2)
        beta = float(bfloat(beta));
      v_val = float(token_row[v_elem_offset]);
    }
    decay = simd_broadcast_first(decay);
    beta = simd_broadcast_first(beta);
    v_val = simd_broadcast_first(v_val);

    float memory = 0.0f;
#pragma clang loop unroll(full)
    for (uint idx = 0; idx < 8; ++idx) {
      const uint feature = lane + idx * 32;
      if (feature < params.key_dim) {
        s_reg[idx] *= decay;
        const float normalized_key = key_value(k_reg[idx], key_inverse);
        memory = fma(s_reg[idx], normalized_key, memory);
      }
    }
    memory = simd_sum(memory);
    const float delta = (v_val - memory) * beta;
    if (lane == 0) {
      record_deltas[ulong(token) * value_width + row_index] = delta;
      if (value_index == 0)
        record_decays[ulong(token) * params.value_heads + value_head] = decay;
    }
    if (value_index == 0 && value_head % repeat == 0) {
#pragma clang loop unroll(full)
      for (uint idx = 0; idx < 8; ++idx) {
        const uint feature = lane + idx * 32;
        if (feature < params.key_dim)
          record_keys[ulong(token) * key_width + q_head_offset + feature] =
              key_value(k_reg[idx], key_inverse);
      }
    }
    float projected = 0.0f;
#pragma clang loop unroll(full)
    for (uint idx = 0; idx < 8; ++idx) {
      const uint feature = lane + idx * 32;
      if (feature < params.key_dim) {
        const float normalized_key = key_value(k_reg[idx], key_inverse);
        s_reg[idx] = fma(normalized_key, delta, s_reg[idx]);
        const float normalized_query = query_value(q_reg[idx], query_inverse);
        projected = fma(s_reg[idx], normalized_query, projected);
      }
    }
    projected = simd_sum(projected);
    if (lane == 0) {
      recurrent[ulong(token) * value_width + row_index] = bfloat(projected);
    }
    if constexpr (GdnIsHalf<StateT>::value) {
#pragma clang loop unroll(full)
      for (uint idx = 0; idx < 8; ++idx) {
        const uint feature = lane + idx * 32;
        if (feature < params.key_dim) {
          s_reg[idx] = gdn_quant_f16_state1(s_reg[idx]);
        }
      }
    }
  }
}

kernel void omlx_m5_gdn_recurrent_record(
    device const bfloat *convolved [[buffer(0)]],
    device const bfloat *a [[buffer(1)]], device const bfloat *b [[buffer(2)]],
    device const bfloat *a_log [[buffer(3)]],
    device const bfloat *dt_bias [[buffer(4)]],
    device const float *state [[buffer(5)]],
    device bfloat *recurrent [[buffer(6)]],
    device float *record_keys [[buffer(7)]],
    device float *record_decays [[buffer(8)]],
    device float *record_deltas [[buffer(9)]],
    constant GdnLayerParams &params [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  gdn_record<false, float>(convolved, a, b, a_log, dt_bias, state, recurrent,
                           record_keys, record_decays, record_deltas, params,
                           lane, tg_position);
}

kernel void omlx_m5_qwen4_gdn_recurrent_record(
    device const bfloat *convolved [[buffer(0)]],
    device const bfloat *a [[buffer(1)]], device const bfloat *b [[buffer(2)]],
    device const bfloat *a_log [[buffer(3)]],
    device const bfloat *dt_bias [[buffer(4)]],
    device const float *state [[buffer(5)]],
    device bfloat *recurrent [[buffer(6)]],
    device float *record_keys [[buffer(7)]],
    device float *record_decays [[buffer(8)]],
    device float *record_deltas [[buffer(9)]],
    constant GdnLayerParams &params [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  gdn_record<true, float>(convolved, a, b, a_log, dt_bias, state, recurrent,
                          record_keys, record_decays, record_deltas, params,
                          lane, tg_position);
}

kernel void omlx_m5_gdn_recurrent_record_f16state(
    device const bfloat *convolved [[buffer(0)]],
    device const bfloat *a [[buffer(1)]], device const bfloat *b [[buffer(2)]],
    device const bfloat *a_log [[buffer(3)]],
    device const bfloat *dt_bias [[buffer(4)]],
    device const half *state [[buffer(5)]],
    device bfloat *recurrent [[buffer(6)]],
    device float *record_keys [[buffer(7)]],
    device float *record_decays [[buffer(8)]],
    device float *record_deltas [[buffer(9)]],
    constant GdnLayerParams &params [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  gdn_record<false, half>(convolved, a, b, a_log, dt_bias, state, recurrent,
                          record_keys, record_decays, record_deltas, params,
                          lane, tg_position);
}

kernel void omlx_m5_qwen4_gdn_recurrent_record_f16state(
    device const bfloat *convolved [[buffer(0)]],
    device const bfloat *a [[buffer(1)]], device const bfloat *b [[buffer(2)]],
    device const bfloat *a_log [[buffer(3)]],
    device const bfloat *dt_bias [[buffer(4)]],
    device const half *state [[buffer(5)]],
    device bfloat *recurrent [[buffer(6)]],
    device float *record_keys [[buffer(7)]],
    device float *record_decays [[buffer(8)]],
    device float *record_deltas [[buffer(9)]],
    constant GdnLayerParams &params [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  gdn_record<true, half>(convolved, a, b, a_log, dt_bias, state, recurrent,
                         record_keys, record_decays, record_deltas, params,
                         lane, tg_position);
}

// 4-value-row-per-SIMDgroup fast path for `omlx_m5_gdn_recurrent_record`
// (`key_dim == 128`, `value_dim % 4 == 0`, grid.height = gv / 4). Amortizes
// Q/K loads, `simd_sum` L2-norm reductions, and `exp/log` gates 4x across 4
// consecutive `value_index` rows with 0 ULP difference and zero state writeback.
template <bool L2, typename StateT = float>
inline void gdn_recurrent_record_4row_impl(
    device const bfloat *convolved,
    device const bfloat *a, device const bfloat *b,
    device const bfloat *a_log,
    device const bfloat *dt_bias,
    device const StateT *state,
    device bfloat *recurrent,
    device float *record_keys,
    device float *record_decays,
    device float *record_deltas,
    constant GdnLayerParams &params,
    uint lane,
    uint3 tg_position) {
  const uint row_base = tg_position.y * 4u;
  const uint value_width = params.value_heads * params.value_dim;
  if (row_base >= value_width || params.tokens == 0)
    return;
  const uint value_head = row_base / params.value_dim;
  const uint value_index0 = row_base - value_head * params.value_dim;
  const uint repeat = params.value_heads / params.key_heads;
  const uint key_head = value_head / repeat;
  const uint key_width = params.key_heads * 128u;
  const float inverse_scale = rsqrt(128.0f);
  const auto square_add = [](float x, float acc) {
    return L2 ? acc + float(bfloat(x * x)) : fma(x, x, acc);
  };
  const auto inv_norm = [&](float sum) {
    return L2 ? gdn_round_bf16(
                    rsqrt(gdn_round_bf16(gdn_round_bf16(sum) + 1.e-6f)))
              : rsqrt(sum / 128.0f + 1.0e-6f);
  };
  const auto key_value = [&](float x, float inv) {
    return L2 ? float(bfloat(x * inv)) : x * inv * inverse_scale;
  };
  const auto query_value = [&](float x, float inv) {
    return L2 ? gdn_round_bf16(gdn_round_bf16(x * inv) *
                               gdn_round_bf16(inverse_scale))
              : x * inv * inverse_scale * inverse_scale;
  };
  const float dt_bias_val = lane == 0 ? float(dt_bias[value_head]) : 0.0f;
  const float neg_exp_a = lane == 0 ? -exp(float(a_log[value_head])) : 0.0f;
  const ulong q_head_offset = ulong(key_head) * 128u;
  const ulong k_head_offset = ulong(key_width) + q_head_offset;
  const ulong v_base_offset =
      ulong(2u * key_width) + ulong(value_head * params.value_dim + value_index0);

  device const StateT *st0 = state + ulong(row_base + 0u) * 128u;
  device const StateT *st1 = state + ulong(row_base + 1u) * 128u;
  device const StateT *st2 = state + ulong(row_base + 2u) * 128u;
  device const StateT *st3 = state + ulong(row_base + 3u) * 128u;

  float r0_s0 = gdn_load_state1(st0 + lane),
        r0_s1 = gdn_load_state1(st0 + lane + 32u),
        r0_s2 = gdn_load_state1(st0 + lane + 64u),
        r0_s3 = gdn_load_state1(st0 + lane + 96u);
  float r1_s0 = gdn_load_state1(st1 + lane),
        r1_s1 = gdn_load_state1(st1 + lane + 32u),
        r1_s2 = gdn_load_state1(st1 + lane + 64u),
        r1_s3 = gdn_load_state1(st1 + lane + 96u);
  float r2_s0 = gdn_load_state1(st2 + lane),
        r2_s1 = gdn_load_state1(st2 + lane + 32u),
        r2_s2 = gdn_load_state1(st2 + lane + 64u),
        r2_s3 = gdn_load_state1(st2 + lane + 96u);
  float r3_s0 = gdn_load_state1(st3 + lane),
        r3_s1 = gdn_load_state1(st3 + lane + 32u),
        r3_s2 = gdn_load_state1(st3 + lane + 64u),
        r3_s3 = gdn_load_state1(st3 + lane + 96u);

  for (uint token = 0; token < params.tokens; ++token) {
    device const bfloat *token_row =
        convolved + ulong(token) * params.conv_width;
    device const bfloat *query = token_row + q_head_offset;
    device const bfloat *key = token_row + k_head_offset;

    const float q0 = float(query[lane]);
    const float q1 = float(query[lane + 32u]);
    const float q2 = float(query[lane + 64u]);
    const float q3 = float(query[lane + 96u]);
    const float k0 = float(key[lane]);
    const float k1 = float(key[lane + 32u]);
    const float k2 = float(key[lane + 64u]);
    const float k3 = float(key[lane + 96u]);

    float query_square = square_add(q0, 0.0f);
    query_square = square_add(q1, query_square);
    query_square = square_add(q2, query_square);
    query_square = square_add(q3, query_square);

    float key_square = square_add(k0, 0.0f);
    key_square = square_add(k1, key_square);
    key_square = square_add(k2, key_square);
    key_square = square_add(k3, key_square);

    const float query_inverse = inv_norm(simd_sum(query_square));
    const float key_inverse = inv_norm(simd_sum(key_square));

    float decay = 0.0f;
    float beta = 0.0f;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (lane == 0) {
      const ulong h_idx = ulong(token) * params.value_heads + value_head;
      float activation = float(a[h_idx]) + dt_bias_val;
      if (L2)
        activation = float(bfloat(activation));
      const float softplus =
          activation > 20.0f ? activation : log(1.0f + exp(activation));
      decay = exp(neg_exp_a * (L2 ? float(bfloat(softplus)) : softplus));
      beta = 1.0f / (1.0f + exp(-float(b[h_idx])));
      if (L2)
        beta = float(bfloat(beta));
      const bfloat4 v4 =
          *reinterpret_cast<device const bfloat4 *>(token_row + v_base_offset);
      v0 = float(v4.x);
      v1 = float(v4.y);
      v2 = float(v4.z);
      v3 = float(v4.w);
    }
    decay = simd_broadcast_first(decay);
    beta = simd_broadcast_first(beta);
    v0 = simd_broadcast_first(v0);
    v1 = simd_broadcast_first(v1);
    v2 = simd_broadcast_first(v2);
    v3 = simd_broadcast_first(v3);

    const float nk0 = key_value(k0, key_inverse);
    const float nk1 = key_value(k1, key_inverse);
    const float nk2 = key_value(k2, key_inverse);
    const float nk3 = key_value(k3, key_inverse);
    const float nq0 = query_value(q0, query_inverse);
    const float nq1 = query_value(q1, query_inverse);
    const float nq2 = query_value(q2, query_inverse);
    const float nq3 = query_value(q3, query_inverse);

    if (value_index0 == 0u) {
      if (lane == 0) {
        record_decays[ulong(token) * params.value_heads + value_head] = decay;
      }
      if ((value_head % repeat) == 0u) {
        const ulong k_rec_base = ulong(token) * key_width + q_head_offset;
        record_keys[k_rec_base + lane] = nk0;
        record_keys[k_rec_base + lane + 32u] = nk1;
        record_keys[k_rec_base + lane + 64u] = nk2;
        record_keys[k_rec_base + lane + 96u] = nk3;
      }
    }

    const ulong out_base = ulong(token) * value_width + row_base;

    // Row 0
    {
      r0_s0 *= decay;
      float mem = fma(r0_s0, nk0, 0.0f);
      r0_s1 *= decay;
      mem = fma(r0_s1, nk1, mem);
      r0_s2 *= decay;
      mem = fma(r0_s2, nk2, mem);
      r0_s3 *= decay;
      mem = fma(r0_s3, nk3, mem);
      const float delta = (v0 - simd_sum(mem)) * beta;
      r0_s0 = fma(nk0, delta, r0_s0);
      float proj = fma(r0_s0, nq0, 0.0f);
      r0_s1 = fma(nk1, delta, r0_s1);
      proj = fma(r0_s1, nq1, proj);
      r0_s2 = fma(nk2, delta, r0_s2);
      proj = fma(r0_s2, nq2, proj);
      r0_s3 = fma(nk3, delta, r0_s3);
      proj = fma(r0_s3, nq3, proj);
      proj = simd_sum(proj);
      if (lane == 0) {
        record_deltas[out_base + 0u] = delta;
        recurrent[out_base + 0u] = bfloat(proj);
      }
    }
    // Row 1
    {
      r1_s0 *= decay;
      float mem = fma(r1_s0, nk0, 0.0f);
      r1_s1 *= decay;
      mem = fma(r1_s1, nk1, mem);
      r1_s2 *= decay;
      mem = fma(r1_s2, nk2, mem);
      r1_s3 *= decay;
      mem = fma(r1_s3, nk3, mem);
      const float delta = (v1 - simd_sum(mem)) * beta;
      r1_s0 = fma(nk0, delta, r1_s0);
      float proj = fma(r1_s0, nq0, 0.0f);
      r1_s1 = fma(nk1, delta, r1_s1);
      proj = fma(r1_s1, nq1, proj);
      r1_s2 = fma(nk2, delta, r1_s2);
      proj = fma(r1_s2, nq2, proj);
      r1_s3 = fma(nk3, delta, r1_s3);
      proj = fma(r1_s3, nq3, proj);
      proj = simd_sum(proj);
      if (lane == 0) {
        record_deltas[out_base + 1u] = delta;
        recurrent[out_base + 1u] = bfloat(proj);
      }
    }
    // Row 2
    {
      r2_s0 *= decay;
      float mem = fma(r2_s0, nk0, 0.0f);
      r2_s1 *= decay;
      mem = fma(r2_s1, nk1, mem);
      r2_s2 *= decay;
      mem = fma(r2_s2, nk2, mem);
      r2_s3 *= decay;
      mem = fma(r2_s3, nk3, mem);
      const float delta = (v2 - simd_sum(mem)) * beta;
      r2_s0 = fma(nk0, delta, r2_s0);
      float proj = fma(r2_s0, nq0, 0.0f);
      r2_s1 = fma(nk1, delta, r2_s1);
      proj = fma(r2_s1, nq1, proj);
      r2_s2 = fma(nk2, delta, r2_s2);
      proj = fma(r2_s2, nq2, proj);
      r2_s3 = fma(nk3, delta, r2_s3);
      proj = fma(r2_s3, nq3, proj);
      proj = simd_sum(proj);
      if (lane == 0) {
        record_deltas[out_base + 2u] = delta;
        recurrent[out_base + 2u] = bfloat(proj);
      }
    }
    // Row 3
    {
      r3_s0 *= decay;
      float mem = fma(r3_s0, nk0, 0.0f);
      r3_s1 *= decay;
      mem = fma(r3_s1, nk1, mem);
      r3_s2 *= decay;
      mem = fma(r3_s2, nk2, mem);
      r3_s3 *= decay;
      mem = fma(r3_s3, nk3, mem);
      const float delta = (v3 - simd_sum(mem)) * beta;
      r3_s0 = fma(nk0, delta, r3_s0);
      float proj = fma(r3_s0, nq0, 0.0f);
      r3_s1 = fma(nk1, delta, r3_s1);
      proj = fma(r3_s1, nq1, proj);
      r3_s2 = fma(nk2, delta, r3_s2);
      proj = fma(r3_s2, nq2, proj);
      r3_s3 = fma(nk3, delta, r3_s3);
      proj = fma(r3_s3, nq3, proj);
      proj = simd_sum(proj);
      if (lane == 0) {
        record_deltas[out_base + 3u] = delta;
        recurrent[out_base + 3u] = bfloat(proj);
      }
    }
    if constexpr (GdnIsHalf<StateT>::value) {
      r0_s0 = gdn_quant_f16_state1(r0_s0);
      r0_s1 = gdn_quant_f16_state1(r0_s1);
      r0_s2 = gdn_quant_f16_state1(r0_s2);
      r0_s3 = gdn_quant_f16_state1(r0_s3);
      r1_s0 = gdn_quant_f16_state1(r1_s0);
      r1_s1 = gdn_quant_f16_state1(r1_s1);
      r1_s2 = gdn_quant_f16_state1(r1_s2);
      r1_s3 = gdn_quant_f16_state1(r1_s3);
      r2_s0 = gdn_quant_f16_state1(r2_s0);
      r2_s1 = gdn_quant_f16_state1(r2_s1);
      r2_s2 = gdn_quant_f16_state1(r2_s2);
      r2_s3 = gdn_quant_f16_state1(r2_s3);
      r3_s0 = gdn_quant_f16_state1(r3_s0);
      r3_s1 = gdn_quant_f16_state1(r3_s1);
      r3_s2 = gdn_quant_f16_state1(r3_s2);
      r3_s3 = gdn_quant_f16_state1(r3_s3);
    }
  }
}

kernel void omlx_m5_gdn_recurrent_record_4row(
    device const bfloat *convolved [[buffer(0)]],
    device const bfloat *a [[buffer(1)]], device const bfloat *b [[buffer(2)]],
    device const bfloat *a_log [[buffer(3)]],
    device const bfloat *dt_bias [[buffer(4)]],
    device const float *state [[buffer(5)]],
    device bfloat *recurrent [[buffer(6)]],
    device float *record_keys [[buffer(7)]],
    device float *record_decays [[buffer(8)]],
    device float *record_deltas [[buffer(9)]],
    constant GdnLayerParams &params [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  gdn_recurrent_record_4row_impl<false, float>(
      convolved, a, b, a_log, dt_bias, state, recurrent, record_keys,
      record_decays, record_deltas, params, lane, tg_position);
}

kernel void omlx_m5_qwen4_gdn_recurrent_record_4row(
    device const bfloat *convolved [[buffer(0)]],
    device const bfloat *a [[buffer(1)]], device const bfloat *b [[buffer(2)]],
    device const bfloat *a_log [[buffer(3)]],
    device const bfloat *dt_bias [[buffer(4)]],
    device const float *state [[buffer(5)]],
    device bfloat *recurrent [[buffer(6)]],
    device float *record_keys [[buffer(7)]],
    device float *record_decays [[buffer(8)]],
    device float *record_deltas [[buffer(9)]],
    constant GdnLayerParams &params [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  gdn_recurrent_record_4row_impl<true, float>(
      convolved, a, b, a_log, dt_bias, state, recurrent, record_keys,
      record_decays, record_deltas, params, lane, tg_position);
}

kernel void omlx_m5_gdn_recurrent_record_4row_f16state(
    device const bfloat *convolved [[buffer(0)]],
    device const bfloat *a [[buffer(1)]], device const bfloat *b [[buffer(2)]],
    device const bfloat *a_log [[buffer(3)]],
    device const bfloat *dt_bias [[buffer(4)]],
    device const half *state [[buffer(5)]],
    device bfloat *recurrent [[buffer(6)]],
    device float *record_keys [[buffer(7)]],
    device float *record_decays [[buffer(8)]],
    device float *record_deltas [[buffer(9)]],
    constant GdnLayerParams &params [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  gdn_recurrent_record_4row_impl<false, half>(
      convolved, a, b, a_log, dt_bias, state, recurrent, record_keys,
      record_decays, record_deltas, params, lane, tg_position);
}

kernel void omlx_m5_qwen4_gdn_recurrent_record_4row_f16state(
    device const bfloat *convolved [[buffer(0)]],
    device const bfloat *a [[buffer(1)]], device const bfloat *b [[buffer(2)]],
    device const bfloat *a_log [[buffer(3)]],
    device const bfloat *dt_bias [[buffer(4)]],
    device const half *state [[buffer(5)]],
    device bfloat *recurrent [[buffer(6)]],
    device float *record_keys [[buffer(7)]],
    device float *record_decays [[buffer(8)]],
    device float *record_deltas [[buffer(9)]],
    constant GdnLayerParams &params [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  gdn_recurrent_record_4row_impl<true, half>(
      convolved, a, b, a_log, dt_bias, state, recurrent, record_keys,
      record_decays, record_deltas, params, lane, tg_position);
}

// Apply the accepted updates to the untouched committed state. No projections,
// normalization, attention or model weights are evaluated during this replay.
kernel void omlx_m5_gdn_replay_prefix(device float *state [[buffer(0)]],
                                      device const float *keys [[buffer(1)]],
                                      device const float *decays [[buffer(2)]],
                                      device const float *deltas [[buffer(3)]],
                                      constant GdnLayerParams &p [[buffer(4)]],
                                      uint i [[thread_position_in_grid]]) {
  uint width = p.value_heads * p.value_dim;
  if (ulong(i) >= ulong(width) * p.key_dim)
    return;
  uint row = i / p.key_dim, feature = i % p.key_dim;
  uint head = row / p.value_dim,
       key_head = head / (p.value_heads / p.key_heads);
  float value = state[i];
  for (uint t = 0; t < p.tokens; ++t) {
    value *= decays[ulong(t) * p.value_heads + head];
    value = fma(keys[ulong(t) * p.key_heads * p.key_dim +
                     ulong(key_head) * p.key_dim + feature],
                deltas[ulong(t) * width + row], value);
  }
  state[i] = value;
}

kernel void omlx_m5_gdn_replay_prefix_f16state(
    device half *state [[buffer(0)]],
    device const float *keys [[buffer(1)]],
    device const float *decays [[buffer(2)]],
    device const float *deltas [[buffer(3)]],
    constant GdnLayerParams &p [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
  uint width = p.value_heads * p.value_dim;
  if (ulong(i) >= ulong(width) * p.key_dim)
    return;
  uint row = i / p.key_dim, feature = i % p.key_dim;
  uint head = row / p.value_dim,
       key_head = head / (p.value_heads / p.key_heads);
  float value = float(state[i]);
  for (uint t = 0; t < p.tokens; ++t) {
    value *= decays[ulong(t) * p.value_heads + head];
    value = fma(keys[ulong(t) * p.key_heads * p.key_dim +
                     ulong(key_head) * p.key_dim + feature],
                deltas[ulong(t) * width + row], value);
    value = gdn_quant_f16_state1(value);
  }
  state[i] = half(clamp(value, -65504.0f, 65504.0f));
}

kernel void omlx_m5_gdn_commit_history(device bfloat *history [[buffer(0)]],
                                       device const bfloat *qkv [[buffer(1)]],
                                       constant GdnLayerParams &p [[buffer(2)]],
                                       uint channel
                                       [[thread_position_in_grid]]) {
  if (channel >= p.conv_width || p.tokens == 0)
    return;
  uint rows = p.conv_kernel - 1;
  for (uint row = 0; row < rows; ++row) {
    int source = int(p.tokens) - int(rows) + int(row);
    history[ulong(row) * p.conv_width + channel] =
        source < 0
            ? history[ulong(uint(source + int(rows))) * p.conv_width + channel]
            : qkv[ulong(uint(source)) * p.conv_width + channel];
  }
}


// Coalesced bfloat4 T=1 causal conv + SiLU + in-place history shift (0-ULP identical to omlx_m5_[qwen4_]gdn_conv_silu).
template <bool RoundConv>
inline void gdn_conv_silu_vec4_t1_impl(
    device const bfloat *qkv,
    device const bfloat *conv_weight,
    device bfloat *history,
    device bfloat *convolved,
    constant GdnLayerParams &params,
    uint gid) {
  const uint ch0 = gid * 4u;
  if (ch0 >= params.conv_width || params.tokens == 0u) {
    return;
  }
  if (params.tokens == 1u && params.conv_kernel == 4u && (params.conv_width & 3u) == 0u) {
    device const bfloat4 *wp =
        reinterpret_cast<device const bfloat4 *>(conv_weight + ulong(ch0) * 4ul);
    const float4 c0 = float4(wp[0]);
    const float4 c1 = float4(wp[1]);
    const float4 c2 = float4(wp[2]);
    const float4 c3 = float4(wp[3]);
    const float4 w0(c0.x, c1.x, c2.x, c3.x);
    const float4 w1(c0.y, c1.y, c2.y, c3.y);
    const float4 w2(c0.z, c1.z, c2.z, c3.z);
    const float4 w3(c0.w, c1.w, c2.w, c3.w);

    device bfloat4 *h0_ptr =
        reinterpret_cast<device bfloat4 *>(history + 0ul * params.conv_width + ch0);
    device bfloat4 *h1_ptr =
        reinterpret_cast<device bfloat4 *>(history + 1ul * params.conv_width + ch0);
    device bfloat4 *h2_ptr =
        reinterpret_cast<device bfloat4 *>(history + 2ul * params.conv_width + ch0);
    const bfloat4 h0_bf = *h0_ptr;
    const bfloat4 h1_bf = *h1_ptr;
    const bfloat4 h2_bf = *h2_ptr;
    const bfloat4 x0_bf =
        *reinterpret_cast<device const bfloat4 *>(qkv + ch0);

    float4 sum = fma(float4(h0_bf), w0, float4(0.0f));
    sum = fma(float4(h1_bf), w1, sum);
    sum = fma(float4(h2_bf), w2, sum);
    sum = fma(float4(x0_bf), w3, sum);
    if constexpr (RoundConv) {
      sum = float4(bfloat4(sum));
    }
    *reinterpret_cast<device bfloat4 *>(convolved + ch0) =
        bfloat4(sum / (1.0f + exp(-sum)));

    *h0_ptr = h1_bf;
    *h1_ptr = h2_bf;
    *h2_ptr = x0_bf;
    return;
  }

  const uint history_tokens = params.conv_kernel - 1u;
  for (uint j = 0u; j < 4u && (ch0 + j) < params.conv_width; ++j) {
    const uint channel = ch0 + j;
    for (uint token = 0u; token < params.tokens; ++token) {
      float sum = 0.0f;
      for (uint tap = 0u; tap < params.conv_kernel; ++tap) {
        const int source_token = int(token) + int(tap) - int(history_tokens);
        const float input =
            source_token < 0
                ? float(history[ulong(uint(source_token + int(history_tokens))) *
                                    params.conv_width +
                                channel])
                : float(qkv[ulong(uint(source_token)) * params.conv_width +
                            channel]);
        sum = fma(input,
                  float(conv_weight[ulong(channel) * params.conv_kernel + tap]),
                  sum);
      }
      if constexpr (RoundConv) {
        sum = float(bfloat(sum));
      }
      convolved[ulong(token) * params.conv_width + channel] =
          bfloat(sum / (1.0f + exp(-sum)));
    }
    for (uint history_token = 0u; history_token < history_tokens;
         ++history_token) {
      const int source_token =
          int(params.tokens) - int(history_tokens) + int(history_token);
      history[ulong(history_token) * params.conv_width + channel] =
          source_token < 0
              ? history[ulong(uint(source_token + int(history_tokens))) *
                            params.conv_width +
                        channel]
              : qkv[ulong(uint(source_token)) * params.conv_width + channel];
    }
  }
}

kernel void omlx_m5_gdn_conv_silu_vec4_t1(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device bfloat *history [[buffer(2)]],
    device bfloat *convolved [[buffer(3)]],
    constant GdnLayerParams &params [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  gdn_conv_silu_vec4_t1_impl<false>(qkv, conv_weight, history, convolved,
                                    params, gid);
}

kernel void omlx_m5_qwen4_gdn_conv_silu_vec4_t1(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device bfloat *history [[buffer(2)]],
    device bfloat *convolved [[buffer(3)]],
    constant GdnLayerParams &params [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  gdn_conv_silu_vec4_t1_impl<true>(qkv, conv_weight, history, convolved,
                                   params, gid);
}

// 0-ULP bit-identical T=1 fused 1-step GDN recurrence + RMSNorm_128 * SiLU/Sigmoid(z) gate.
// Grid: (256, value_heads, 1), Threads: (256, 1, 1) -> 8 SGs/TG (16 value rows/SG).
template <bool OutF16, bool Qwen4L2 = false, bool SigmoidGate = false,
          typename StateT = float>
inline void gdn_t1_recurrent_norm_gate_impl(
    device const bfloat *convolved,
    device const bfloat *a,
    device const bfloat *b,
    device const bfloat *a_log,
    device const bfloat *dt_bias,
    device StateT *state,
    device const bfloat *z,
    device const bfloat *norm_weight,
    device bfloat *out_bf16,
    device half *out_f16,
    constant GdnLayerParams &params,
    threadgroup float *tg_q,
    threadgroup float *tg_k,
    threadgroup float *tg_rec,
    threadgroup float *tg_meta,
    uint lane,
    uint sg,
    uint3 tg_position) {
  const uint value_head = tg_position.y;
  if (value_head >= params.value_heads) {
    return;
  }
  const ulong value_width = ulong(params.value_heads) * 128ul;
  if (params.tokens == 0u) {
    if constexpr (OutF16) {
      device half *dst_row =
          out_f16 + ulong(sg) * value_width + ulong(value_head) * 128ul;
      for (uint feature = lane; feature < 128u; feature += 32u) {
        dst_row[feature] = half(0.0h);
      }
    }
    return;
  }

  const uint repeat = params.value_heads / params.key_heads;
  const uint key_head = value_head / repeat;
  const uint key_width = params.key_heads * 128u;
  const float inverse_scale = rsqrt(128.0f);
  const ulong q_head_offset = ulong(key_head) * 128ul;
  const ulong k_head_offset = ulong(key_width) + q_head_offset;
  const ulong v_head_offset =
      ulong(2u * key_width) + ulong(value_head) * 128ul;

  if (sg == 0u) {
    device const bfloat *query = convolved + q_head_offset;
    const float q0 = float(query[lane]);
    const float q1 = float(query[lane + 32u]);
    const float q2 = float(query[lane + 64u]);
    const float q3 = float(query[lane + 96u]);
    if constexpr (Qwen4L2) {
      float query_square = float(bfloat(q0 * q0));
      query_square += float(bfloat(q1 * q1));
      query_square += float(bfloat(q2 * q2));
      query_square += float(bfloat(q3 * q3));
      const float query_inverse = gdn_round_bf16(
          rsqrt(gdn_round_bf16(gdn_round_bf16(simd_sum(query_square)) + 1.e-6f)));
      const float inv_s = gdn_round_bf16(inverse_scale);
      tg_q[lane] = gdn_round_bf16(gdn_round_bf16(q0 * query_inverse) * inv_s);
      tg_q[lane + 32u] =
          gdn_round_bf16(gdn_round_bf16(q1 * query_inverse) * inv_s);
      tg_q[lane + 64u] =
          gdn_round_bf16(gdn_round_bf16(q2 * query_inverse) * inv_s);
      tg_q[lane + 96u] =
          gdn_round_bf16(gdn_round_bf16(q3 * query_inverse) * inv_s);
    } else {
      float query_square = fma(q0, q0, 0.0f);
      query_square = fma(q1, q1, query_square);
      query_square = fma(q2, q2, query_square);
      query_square = fma(q3, q3, query_square);
      const float query_inverse =
          rsqrt(simd_sum(query_square) / 128.0f + 1.0e-6f);
      tg_q[lane] = q0 * query_inverse * inverse_scale * inverse_scale;
      tg_q[lane + 32u] = q1 * query_inverse * inverse_scale * inverse_scale;
      tg_q[lane + 64u] = q2 * query_inverse * inverse_scale * inverse_scale;
      tg_q[lane + 96u] = q3 * query_inverse * inverse_scale * inverse_scale;
    }
  } else if (sg == 1u) {
    device const bfloat *key = convolved + k_head_offset;
    const float k0 = float(key[lane]);
    const float k1 = float(key[lane + 32u]);
    const float k2 = float(key[lane + 64u]);
    const float k3 = float(key[lane + 96u]);
    if constexpr (Qwen4L2) {
      float key_square = float(bfloat(k0 * k0));
      key_square += float(bfloat(k1 * k1));
      key_square += float(bfloat(k2 * k2));
      key_square += float(bfloat(k3 * k3));
      const float key_inverse = gdn_round_bf16(
          rsqrt(gdn_round_bf16(gdn_round_bf16(simd_sum(key_square)) + 1.e-6f)));
      tg_k[lane] = float(bfloat(k0 * key_inverse));
      tg_k[lane + 32u] = float(bfloat(k1 * key_inverse));
      tg_k[lane + 64u] = float(bfloat(k2 * key_inverse));
      tg_k[lane + 96u] = float(bfloat(k3 * key_inverse));
    } else {
      float key_square = fma(k0, k0, 0.0f);
      key_square = fma(k1, k1, key_square);
      key_square = fma(k2, k2, key_square);
      key_square = fma(k3, k3, key_square);
      const float key_inverse = rsqrt(simd_sum(key_square) / 128.0f + 1.0e-6f);
      tg_k[lane] = k0 * key_inverse * inverse_scale;
      tg_k[lane + 32u] = k1 * key_inverse * inverse_scale;
      tg_k[lane + 64u] = k2 * key_inverse * inverse_scale;
      tg_k[lane + 96u] = k3 * key_inverse * inverse_scale;
    }
  } else if (sg == 2u && lane == 0u) {
    float activation = float(a[value_head]) + float(dt_bias[value_head]);
    if constexpr (Qwen4L2) {
      activation = float(bfloat(activation));
    }
    const float softplus =
        activation > 20.0f ? activation : log(1.0f + exp(activation));
    const float neg_exp_a = -exp(float(a_log[value_head]));
    tg_meta[0] =
        exp(neg_exp_a * (Qwen4L2 ? float(bfloat(softplus)) : softplus));
    float beta_v = 1.0f / (1.0f + exp(-float(b[value_head])));
    if constexpr (Qwen4L2) {
      beta_v = float(bfloat(beta_v));
    }
    tg_meta[1] = beta_v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float decay = tg_meta[0];
  const float beta = tg_meta[1];
  const float nk0 = tg_k[lane];
  const float nk1 = tg_k[lane + 32u];
  const float nk2 = tg_k[lane + 64u];
  const float nk3 = tg_k[lane + 96u];
  const float nq0 = tg_q[lane];
  const float nq1 = tg_q[lane + 32u];
  const float nq2 = tg_q[lane + 64u];
  const float nq3 = tg_q[lane + 96u];

  for (uint base4 = 0u; base4 < 16u; base4 += 4u) {
    const uint r_local = sg * 16u + base4;
    const uint row_base = value_head * 128u + r_local;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (lane == 0u) {
      const bfloat4 v4 = *reinterpret_cast<device const bfloat4 *>(
          convolved + v_head_offset + r_local);
      v0 = float(v4.x);
      v1 = float(v4.y);
      v2 = float(v4.z);
      v3 = float(v4.w);
    }
    v0 = simd_broadcast_first(v0);
    v1 = simd_broadcast_first(v1);
    v2 = simd_broadcast_first(v2);
    v3 = simd_broadcast_first(v3);

    device StateT *st0 = state + ulong(row_base + 0u) * 128ul;
    device StateT *st1 = state + ulong(row_base + 1u) * 128ul;
    device StateT *st2 = state + ulong(row_base + 2u) * 128ul;
    device StateT *st3 = state + ulong(row_base + 3u) * 128ul;

    float r0_s0 = gdn_load_state1(st0 + lane),
          r0_s1 = gdn_load_state1(st0 + lane + 32u),
          r0_s2 = gdn_load_state1(st0 + lane + 64u),
          r0_s3 = gdn_load_state1(st0 + lane + 96u);
    float r1_s0 = gdn_load_state1(st1 + lane),
          r1_s1 = gdn_load_state1(st1 + lane + 32u),
          r1_s2 = gdn_load_state1(st1 + lane + 64u),
          r1_s3 = gdn_load_state1(st1 + lane + 96u);
    float r2_s0 = gdn_load_state1(st2 + lane),
          r2_s1 = gdn_load_state1(st2 + lane + 32u),
          r2_s2 = gdn_load_state1(st2 + lane + 64u),
          r2_s3 = gdn_load_state1(st2 + lane + 96u);
    float r3_s0 = gdn_load_state1(st3 + lane),
          r3_s1 = gdn_load_state1(st3 + lane + 32u),
          r3_s2 = gdn_load_state1(st3 + lane + 64u),
          r3_s3 = gdn_load_state1(st3 + lane + 96u);

    {
      r0_s0 *= decay;
      float mem = fma(r0_s0, nk0, 0.0f);
      r0_s1 *= decay;
      mem = fma(r0_s1, nk1, mem);
      r0_s2 *= decay;
      mem = fma(r0_s2, nk2, mem);
      r0_s3 *= decay;
      mem = fma(r0_s3, nk3, mem);
      const float delta = (v0 - simd_sum(mem)) * beta;
      r0_s0 = fma(nk0, delta, r0_s0);
      float proj = fma(r0_s0, nq0, 0.0f);
      r0_s1 = fma(nk1, delta, r0_s1);
      proj = fma(r0_s1, nq1, proj);
      r0_s2 = fma(nk2, delta, r0_s2);
      proj = fma(r0_s2, nq2, proj);
      r0_s3 = fma(nk3, delta, r0_s3);
      proj = fma(r0_s3, nq3, proj);
      proj = simd_sum(proj);
      if (lane == 0u) {
        tg_rec[r_local + 0u] = float(bfloat(proj));
      }
    }
    {
      r1_s0 *= decay;
      float mem = fma(r1_s0, nk0, 0.0f);
      r1_s1 *= decay;
      mem = fma(r1_s1, nk1, mem);
      r1_s2 *= decay;
      mem = fma(r1_s2, nk2, mem);
      r1_s3 *= decay;
      mem = fma(r1_s3, nk3, mem);
      const float delta = (v1 - simd_sum(mem)) * beta;
      r1_s0 = fma(nk0, delta, r1_s0);
      float proj = fma(r1_s0, nq0, 0.0f);
      r1_s1 = fma(nk1, delta, r1_s1);
      proj = fma(r1_s1, nq1, proj);
      r1_s2 = fma(nk2, delta, r1_s2);
      proj = fma(r1_s2, nq2, proj);
      r1_s3 = fma(nk3, delta, r1_s3);
      proj = fma(r1_s3, nq3, proj);
      proj = simd_sum(proj);
      if (lane == 0u) {
        tg_rec[r_local + 1u] = float(bfloat(proj));
      }
    }
    {
      r2_s0 *= decay;
      float mem = fma(r2_s0, nk0, 0.0f);
      r2_s1 *= decay;
      mem = fma(r2_s1, nk1, mem);
      r2_s2 *= decay;
      mem = fma(r2_s2, nk2, mem);
      r2_s3 *= decay;
      mem = fma(r2_s3, nk3, mem);
      const float delta = (v2 - simd_sum(mem)) * beta;
      r2_s0 = fma(nk0, delta, r2_s0);
      float proj = fma(r2_s0, nq0, 0.0f);
      r2_s1 = fma(nk1, delta, r2_s1);
      proj = fma(r2_s1, nq1, proj);
      r2_s2 = fma(nk2, delta, r2_s2);
      proj = fma(r2_s2, nq2, proj);
      r2_s3 = fma(nk3, delta, r2_s3);
      proj = fma(r2_s3, nq3, proj);
      proj = simd_sum(proj);
      if (lane == 0u) {
        tg_rec[r_local + 2u] = float(bfloat(proj));
      }
    }
    {
      r3_s0 *= decay;
      float mem = fma(r3_s0, nk0, 0.0f);
      r3_s1 *= decay;
      mem = fma(r3_s1, nk1, mem);
      r3_s2 *= decay;
      mem = fma(r3_s2, nk2, mem);
      r3_s3 *= decay;
      mem = fma(r3_s3, nk3, mem);
      const float delta = (v3 - simd_sum(mem)) * beta;
      r3_s0 = fma(nk0, delta, r3_s0);
      float proj = fma(r3_s0, nq0, 0.0f);
      r3_s1 = fma(nk1, delta, r3_s1);
      proj = fma(r3_s1, nq1, proj);
      r3_s2 = fma(nk2, delta, r3_s2);
      proj = fma(r3_s2, nq2, proj);
      r3_s3 = fma(nk3, delta, r3_s3);
      proj = fma(r3_s3, nq3, proj);
      proj = simd_sum(proj);
      if (lane == 0u) {
        tg_rec[r_local + 3u] = float(bfloat(proj));
      }
    }

    gdn_store_state1(st0 + lane, r0_s0);
    gdn_store_state1(st0 + lane + 32u, r0_s1);
    gdn_store_state1(st0 + lane + 64u, r0_s2);
    gdn_store_state1(st0 + lane + 96u, r0_s3);

    gdn_store_state1(st1 + lane, r1_s0);
    gdn_store_state1(st1 + lane + 32u, r1_s1);
    gdn_store_state1(st1 + lane + 64u, r1_s2);
    gdn_store_state1(st1 + lane + 96u, r1_s3);

    gdn_store_state1(st2 + lane, r2_s0);
    gdn_store_state1(st2 + lane + 32u, r2_s1);
    gdn_store_state1(st2 + lane + 64u, r2_s2);
    gdn_store_state1(st2 + lane + 96u, r2_s3);

    gdn_store_state1(st3 + lane, r3_s0);
    gdn_store_state1(st3 + lane + 32u, r3_s1);
    gdn_store_state1(st3 + lane + 64u, r3_s2);
    gdn_store_state1(st3 + lane + 96u, r3_s3);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float square_sum = 0.0f;
    for (uint feature = lane; feature < 128u; feature += 32u) {
      const float value = tg_rec[feature];
      square_sum = fma(value, value, square_sum);
    }
    const float inverse =
        rsqrt(simd_sum(square_sum) / 128.0f + params.epsilon);
    device const bfloat *gate = z + ulong(value_head) * 128ul;
    for (uint feature = lane; feature < 128u; feature += 32u) {
      const float gate_value = float(gate[feature]);
      const float normalized =
          tg_rec[feature] * inverse * float(norm_weight[feature]);
      const float gated_val =
          SigmoidGate
              ? (float(bfloat(normalized)) / (1.0f + exp(-gate_value)))
              : (normalized * gate_value / (1.0f + exp(-gate_value)));
      if constexpr (OutF16) {
        const float gated = float(bfloat(gated_val));
        out_f16[ulong(value_head) * 128ul + feature] =
            half(clamp(gated, -65504.0f, 65504.0f));
      } else {
        out_bf16[ulong(value_head) * 128ul + feature] = bfloat(gated_val);
      }
    }
  } else if constexpr (OutF16) {
    device half *dst_pad =
        out_f16 + ulong(sg) * value_width + ulong(value_head) * 128ul;
    for (uint feature = lane; feature < 128u; feature += 32u) {
      dst_pad[feature] = half(0.0h);
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_gdn_t1_recurrent_norm_gate(
    device const bfloat *convolved [[buffer(0)]],
    device const bfloat *a [[buffer(1)]],
    device const bfloat *b [[buffer(2)]],
    device const bfloat *a_log [[buffer(3)]],
    device const bfloat *dt_bias [[buffer(4)]],
    device float *state [[buffer(5)]],
    device const bfloat *z [[buffer(6)]],
    device const bfloat *norm_weight [[buffer(7)]],
    device bfloat *output [[buffer(8)]],
    constant GdnLayerParams &params [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup float tg_q[128];
  threadgroup float tg_k[128];
  threadgroup float tg_rec[128];
  threadgroup float tg_meta[2];
  gdn_t1_recurrent_norm_gate_impl<false, false, false>(
      convolved, a, b, a_log, dt_bias, state, z, norm_weight, output, nullptr,
      params, tg_q, tg_k, tg_rec, tg_meta, lane, sg, tg_position);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_gdn_t1_recurrent_norm_gate_f16(
    device const bfloat *convolved [[buffer(0)]],
    device const bfloat *a [[buffer(1)]],
    device const bfloat *b [[buffer(2)]],
    device const bfloat *a_log [[buffer(3)]],
    device const bfloat *dt_bias [[buffer(4)]],
    device float *state [[buffer(5)]],
    device const bfloat *z [[buffer(6)]],
    device const bfloat *norm_weight [[buffer(7)]],
    device half *output_f16 [[buffer(8)]],
    constant GdnLayerParams &params [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup float tg_q[128];
  threadgroup float tg_k[128];
  threadgroup float tg_rec[128];
  threadgroup float tg_meta[2];
  gdn_t1_recurrent_norm_gate_impl<true, false, false>(
      convolved, a, b, a_log, dt_bias, state, z, norm_weight, nullptr,
      output_f16, params, tg_q, tg_k, tg_rec, tg_meta, lane, sg, tg_position);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_qwen4_gdn_t1_recurrent_norm_gate(
    device const bfloat *convolved [[buffer(0)]],
    device const bfloat *a [[buffer(1)]],
    device const bfloat *b [[buffer(2)]],
    device const bfloat *a_log [[buffer(3)]],
    device const bfloat *dt_bias [[buffer(4)]],
    device float *state [[buffer(5)]],
    device const bfloat *z [[buffer(6)]],
    device const bfloat *norm_weight [[buffer(7)]],
    device bfloat *output [[buffer(8)]],
    constant GdnLayerParams &params [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup float tg_q[128];
  threadgroup float tg_k[128];
  threadgroup float tg_rec[128];
  threadgroup float tg_meta[2];
  gdn_t1_recurrent_norm_gate_impl<false, true, true>(
      convolved, a, b, a_log, dt_bias, state, z, norm_weight, output, nullptr,
      params, tg_q, tg_k, tg_rec, tg_meta, lane, sg, tg_position);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_qwen4_gdn_t1_recurrent_norm_gate_silu(
    device const bfloat *convolved [[buffer(0)]],
    device const bfloat *a [[buffer(1)]],
    device const bfloat *b [[buffer(2)]],
    device const bfloat *a_log [[buffer(3)]],
    device const bfloat *dt_bias [[buffer(4)]],
    device float *state [[buffer(5)]],
    device const bfloat *z [[buffer(6)]],
    device const bfloat *norm_weight [[buffer(7)]],
    device bfloat *output [[buffer(8)]],
    constant GdnLayerParams &params [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup float tg_q[128];
  threadgroup float tg_k[128];
  threadgroup float tg_rec[128];
  threadgroup float tg_meta[2];
  gdn_t1_recurrent_norm_gate_impl<false, true, false, float>(
      convolved, a, b, a_log, dt_bias, state, z, norm_weight, output, nullptr,
      params, tg_q, tg_k, tg_rec, tg_meta, lane, sg, tg_position);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_gdn_t1_recurrent_norm_gate_f16state(
    device const bfloat *convolved [[buffer(0)]],
    device const bfloat *a [[buffer(1)]],
    device const bfloat *b [[buffer(2)]],
    device const bfloat *a_log [[buffer(3)]],
    device const bfloat *dt_bias [[buffer(4)]],
    device half *state [[buffer(5)]],
    device const bfloat *z [[buffer(6)]],
    device const bfloat *norm_weight [[buffer(7)]],
    device bfloat *output [[buffer(8)]],
    constant GdnLayerParams &params [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup float tg_q[128];
  threadgroup float tg_k[128];
  threadgroup float tg_rec[128];
  threadgroup float tg_meta[2];
  gdn_t1_recurrent_norm_gate_impl<false, false, false, half>(
      convolved, a, b, a_log, dt_bias, state, z, norm_weight, output, nullptr,
      params, tg_q, tg_k, tg_rec, tg_meta, lane, sg, tg_position);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_gdn_t1_recurrent_norm_gate_f16_f16state(
    device const bfloat *convolved [[buffer(0)]],
    device const bfloat *a [[buffer(1)]],
    device const bfloat *b [[buffer(2)]],
    device const bfloat *a_log [[buffer(3)]],
    device const bfloat *dt_bias [[buffer(4)]],
    device half *state [[buffer(5)]],
    device const bfloat *z [[buffer(6)]],
    device const bfloat *norm_weight [[buffer(7)]],
    device half *output_f16 [[buffer(8)]],
    constant GdnLayerParams &params [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup float tg_q[128];
  threadgroup float tg_k[128];
  threadgroup float tg_rec[128];
  threadgroup float tg_meta[2];
  gdn_t1_recurrent_norm_gate_impl<true, false, false, half>(
      convolved, a, b, a_log, dt_bias, state, z, norm_weight, nullptr,
      output_f16, params, tg_q, tg_k, tg_rec, tg_meta, lane, sg, tg_position);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_qwen4_gdn_t1_recurrent_norm_gate_f16state(
    device const bfloat *convolved [[buffer(0)]],
    device const bfloat *a [[buffer(1)]],
    device const bfloat *b [[buffer(2)]],
    device const bfloat *a_log [[buffer(3)]],
    device const bfloat *dt_bias [[buffer(4)]],
    device half *state [[buffer(5)]],
    device const bfloat *z [[buffer(6)]],
    device const bfloat *norm_weight [[buffer(7)]],
    device bfloat *output [[buffer(8)]],
    constant GdnLayerParams &params [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup float tg_q[128];
  threadgroup float tg_k[128];
  threadgroup float tg_rec[128];
  threadgroup float tg_meta[2];
  gdn_t1_recurrent_norm_gate_impl<false, true, true, half>(
      convolved, a, b, a_log, dt_bias, state, z, norm_weight, output, nullptr,
      params, tg_q, tg_k, tg_rec, tg_meta, lane, sg, tg_position);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_qwen4_gdn_t1_recurrent_norm_gate_silu_f16state(
    device const bfloat *convolved [[buffer(0)]],
    device const bfloat *a [[buffer(1)]],
    device const bfloat *b [[buffer(2)]],
    device const bfloat *a_log [[buffer(3)]],
    device const bfloat *dt_bias [[buffer(4)]],
    device half *state [[buffer(5)]],
    device const bfloat *z [[buffer(6)]],
    device const bfloat *norm_weight [[buffer(7)]],
    device bfloat *output [[buffer(8)]],
    constant GdnLayerParams &params [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup float tg_q[128];
  threadgroup float tg_k[128];
  threadgroup float tg_rec[128];
  threadgroup float tg_meta[2];
  gdn_t1_recurrent_norm_gate_impl<false, true, false, half>(
      convolved, a, b, a_log, dt_bias, state, z, norm_weight, output, nullptr,
      params, tg_q, tg_k, tg_rec, tg_meta, lane, sg, tg_position);
}

template <bool RoundConv = false>
inline float4 gdn_conv_silu_vec4_128ch_reg(
    device const bfloat *qkv,
    device const bfloat *conv_weight,
    device const bfloat *history,
    uint conv_width,
    ulong ch_base,
    uint lane) {
  const ulong ch0 = ch_base + ulong(lane) * 4ul;
  device const bfloat4 *wp =
      reinterpret_cast<device const bfloat4 *>(conv_weight + ch0 * 4ul);
  const bfloat4 c0 = wp[0];
  const bfloat4 c1 = wp[1];
  const bfloat4 c2 = wp[2];
  const bfloat4 c3 = wp[3];

  const bfloat4 h0_bf = *reinterpret_cast<device const bfloat4 *>(
      history + 0ul * conv_width + ch0);
  float4 sum = fma(float4(h0_bf),
                   float4(float(c0.x), float(c1.x), float(c2.x), float(c3.x)),
                   float4(0.0f));
  const bfloat4 h1_bf = *reinterpret_cast<device const bfloat4 *>(
      history + 1ul * conv_width + ch0);
  sum = fma(float4(h1_bf),
            float4(float(c0.y), float(c1.y), float(c2.y), float(c3.y)), sum);
  const bfloat4 h2_bf = *reinterpret_cast<device const bfloat4 *>(
      history + 2ul * conv_width + ch0);
  sum = fma(float4(h2_bf),
            float4(float(c0.z), float(c1.z), float(c2.z), float(c3.z)), sum);
  const bfloat4 x0_bf =
      *reinterpret_cast<device const bfloat4 *>(qkv + ch0);
  sum = fma(float4(x0_bf),
            float4(float(c0.w), float(c1.w), float(c2.w), float(c3.w)), sum);
  if constexpr (RoundConv) {
    sum = float4(bfloat4(sum));
  }
  return float4(bfloat4(sum / (1.0f + exp(-sum))));
}

template <bool RoundConv = false>
inline void gdn_conv_silu_vec4_128ch_to_tg(
    device const bfloat *qkv,
    device const bfloat *conv_weight,
    device const bfloat *history,
    uint conv_width,
    ulong ch_base,
    uint lane,
    threadgroup float *tg_dst) {
  const float4 out_f = gdn_conv_silu_vec4_128ch_reg<RoundConv>(
      qkv, conv_weight, history, conv_width, ch_base, lane);
  const uint base = lane * 4u;
  tg_dst[base + 0u] = out_f.x;
  tg_dst[base + 1u] = out_f.y;
  tg_dst[base + 2u] = out_f.z;
  tg_dst[base + 3u] = out_f.w;
}

template <bool OutF16, bool Qwen4L2 = false, bool SigmoidGate = false,
          uint NumSg = 8u, typename StateT = float>
inline void gdn_t1_conv_recurrent_norm_gate_impl(
    device const bfloat *qkv,
    device const bfloat *conv_weight,
    device const bfloat *history,
    device const bfloat *a,
    device const bfloat *b,
    device const bfloat *a_log,
    device const bfloat *dt_bias,
    device StateT *state,
    device const bfloat *z,
    device const bfloat *norm_weight,
    device bfloat *out_bf16,
    device half *out_f16,
    constant GdnLayerParams &params,
    threadgroup float *tg_q,
    threadgroup float *tg_k,
    threadgroup float *tg_v,
    threadgroup float *tg_rec,
    threadgroup float *tg_meta,
    uint lane,
    uint sg,
    uint3 tg_position) {
  const uint value_head = tg_position.y;
  if (value_head >= params.value_heads) {
    return;
  }
  const ulong value_width = ulong(params.value_heads) * 128ul;
  if (params.tokens == 0u) {
    if constexpr (OutF16) {
      if (sg < 8u) {
        device half *dst_row =
            out_f16 + ulong(sg) * value_width + ulong(value_head) * 128ul;
        for (uint feature = lane; feature < 128u; feature += 32u) {
          dst_row[feature] = half(0.0h);
        }
      }
    }
    return;
  }

  const uint repeat = params.value_heads / params.key_heads;
  const uint key_head = value_head / repeat;
  const uint key_width = params.key_heads * 128u;
  const ulong q_head_offset = ulong(key_head) * 128ul;
  const ulong k_head_offset = ulong(key_width) + q_head_offset;
  const ulong v_head_offset =
      ulong(2u * key_width) + ulong(value_head) * 128ul;
  const float inverse_scale = rsqrt(128.0f);

  // Parallel cooperative stage across SGs 0..3:
  //   sg 0: causal conv+SiLU for Q + exact L2/RMS norm -> tg_q
  //   sg 1: causal conv+SiLU for K + exact L2/RMS norm -> tg_k
  //   sg 2: causal conv+SiLU for V -> tg_v
  //   sg 3 (lane 0): exact decay & beta -> tg_meta
  // Eliminates redundant Q/K norm & exp/log across all value rows & SGs.
  if (sg == 0u) {
    gdn_conv_silu_vec4_128ch_to_tg<Qwen4L2>(
        qkv, conv_weight, history, params.conv_width, q_head_offset, lane, tg_q);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float q0 = tg_q[lane];
    const float q1 = tg_q[lane + 32u];
    const float q2 = tg_q[lane + 64u];
    const float q3 = tg_q[lane + 96u];
    if constexpr (Qwen4L2) {
      float query_square = float(bfloat(q0 * q0));
      query_square += float(bfloat(q1 * q1));
      query_square += float(bfloat(q2 * q2));
      query_square += float(bfloat(q3 * q3));
      const float query_inverse = gdn_round_bf16(
          rsqrt(gdn_round_bf16(gdn_round_bf16(simd_sum(query_square)) + 1.e-6f)));
      const float inv_s = gdn_round_bf16(inverse_scale);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      tg_q[lane] = gdn_round_bf16(gdn_round_bf16(q0 * query_inverse) * inv_s);
      tg_q[lane + 32u] =
          gdn_round_bf16(gdn_round_bf16(q1 * query_inverse) * inv_s);
      tg_q[lane + 64u] =
          gdn_round_bf16(gdn_round_bf16(q2 * query_inverse) * inv_s);
      tg_q[lane + 96u] =
          gdn_round_bf16(gdn_round_bf16(q3 * query_inverse) * inv_s);
    } else {
      float query_square = fma(q0, q0, 0.0f);
      query_square = fma(q1, q1, query_square);
      query_square = fma(q2, q2, query_square);
      query_square = fma(q3, q3, query_square);
      const float query_inverse =
          rsqrt(simd_sum(query_square) / 128.0f + 1.0e-6f);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      tg_q[lane] = q0 * query_inverse * inverse_scale * inverse_scale;
      tg_q[lane + 32u] = q1 * query_inverse * inverse_scale * inverse_scale;
      tg_q[lane + 64u] = q2 * query_inverse * inverse_scale * inverse_scale;
      tg_q[lane + 96u] = q3 * query_inverse * inverse_scale * inverse_scale;
    }
  } else if (sg == 1u) {
    gdn_conv_silu_vec4_128ch_to_tg<Qwen4L2>(
        qkv, conv_weight, history, params.conv_width, k_head_offset, lane, tg_k);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float k0 = tg_k[lane];
    const float k1 = tg_k[lane + 32u];
    const float k2 = tg_k[lane + 64u];
    const float k3 = tg_k[lane + 96u];
    if constexpr (Qwen4L2) {
      float key_square = float(bfloat(k0 * k0));
      key_square += float(bfloat(k1 * k1));
      key_square += float(bfloat(k2 * k2));
      key_square += float(bfloat(k3 * k3));
      const float key_inverse = gdn_round_bf16(
          rsqrt(gdn_round_bf16(gdn_round_bf16(simd_sum(key_square)) + 1.e-6f)));
      simdgroup_barrier(mem_flags::mem_threadgroup);
      tg_k[lane] = float(bfloat(k0 * key_inverse));
      tg_k[lane + 32u] = float(bfloat(k1 * key_inverse));
      tg_k[lane + 64u] = float(bfloat(k2 * key_inverse));
      tg_k[lane + 96u] = float(bfloat(k3 * key_inverse));
    } else {
      float key_square = fma(k0, k0, 0.0f);
      key_square = fma(k1, k1, key_square);
      key_square = fma(k2, k2, key_square);
      key_square = fma(k3, k3, key_square);
      const float key_inverse = rsqrt(simd_sum(key_square) / 128.0f + 1.0e-6f);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      tg_k[lane] = k0 * key_inverse * inverse_scale;
      tg_k[lane + 32u] = k1 * key_inverse * inverse_scale;
      tg_k[lane + 64u] = k2 * key_inverse * inverse_scale;
      tg_k[lane + 96u] = k3 * key_inverse * inverse_scale;
    }
  } else if (sg == 2u) {
    gdn_conv_silu_vec4_128ch_to_tg<Qwen4L2>(
        qkv, conv_weight, history, params.conv_width, v_head_offset, lane, tg_v);
  } else if (sg == 3u && lane == 0u) {
    float activation = float(a[value_head]) + float(dt_bias[value_head]);
    if constexpr (Qwen4L2) {
      activation = float(bfloat(activation));
    }
    const float softplus =
        activation > 20.0f ? activation : log(1.0f + exp(activation));
    const float neg_exp_a = -exp(float(a_log[value_head]));
    tg_meta[0] =
        exp(neg_exp_a * (Qwen4L2 ? float(bfloat(softplus)) : softplus));
    float beta_v = 1.0f / (1.0f + exp(-float(b[value_head])));
    if constexpr (Qwen4L2) {
      beta_v = float(bfloat(beta_v));
    }
    tg_meta[1] = beta_v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float decay = tg_meta[0];
  const float beta = tg_meta[1];
  const float nk0 = tg_k[lane];
  const float nk1 = tg_k[lane + 32u];
  const float nk2 = tg_k[lane + 64u];
  const float nk3 = tg_k[lane + 96u];
  const float nq0 = tg_q[lane];
  const float nq1 = tg_q[lane + 32u];
  const float nq2 = tg_q[lane + 64u];
  const float nq3 = tg_q[lane + 96u];

  constexpr uint kRowsPerSg = 128u / NumSg;
  for (uint base4 = 0u; base4 < kRowsPerSg; base4 += 4u) {
    const uint r_local = sg * kRowsPerSg + base4;
    const uint row_base = value_head * 128u + r_local;

    const float v0 = tg_v[r_local + 0u];
    const float v1 = tg_v[r_local + 1u];
    const float v2 = tg_v[r_local + 2u];
    const float v3 = tg_v[r_local + 3u];

    device StateT *st0 = state + ulong(row_base + 0u) * 128ul;
    device StateT *st1 = state + ulong(row_base + 1u) * 128ul;
    device StateT *st2 = state + ulong(row_base + 2u) * 128ul;
    device StateT *st3 = state + ulong(row_base + 3u) * 128ul;

    float r0_s0 = gdn_load_state1(st0 + lane),
          r0_s1 = gdn_load_state1(st0 + lane + 32u),
          r0_s2 = gdn_load_state1(st0 + lane + 64u),
          r0_s3 = gdn_load_state1(st0 + lane + 96u);
    float r1_s0 = gdn_load_state1(st1 + lane),
          r1_s1 = gdn_load_state1(st1 + lane + 32u),
          r1_s2 = gdn_load_state1(st1 + lane + 64u),
          r1_s3 = gdn_load_state1(st1 + lane + 96u);
    float r2_s0 = gdn_load_state1(st2 + lane),
          r2_s1 = gdn_load_state1(st2 + lane + 32u),
          r2_s2 = gdn_load_state1(st2 + lane + 64u),
          r2_s3 = gdn_load_state1(st2 + lane + 96u);
    float r3_s0 = gdn_load_state1(st3 + lane),
          r3_s1 = gdn_load_state1(st3 + lane + 32u),
          r3_s2 = gdn_load_state1(st3 + lane + 64u),
          r3_s3 = gdn_load_state1(st3 + lane + 96u);

    {
      r0_s0 *= decay;
      float mem = fma(r0_s0, nk0, 0.0f);
      r0_s1 *= decay;
      mem = fma(r0_s1, nk1, mem);
      r0_s2 *= decay;
      mem = fma(r0_s2, nk2, mem);
      r0_s3 *= decay;
      mem = fma(r0_s3, nk3, mem);
      const float delta = (v0 - simd_sum(mem)) * beta;
      r0_s0 = fma(nk0, delta, r0_s0);
      float proj = fma(r0_s0, nq0, 0.0f);
      r0_s1 = fma(nk1, delta, r0_s1);
      proj = fma(r0_s1, nq1, proj);
      r0_s2 = fma(nk2, delta, r0_s2);
      proj = fma(r0_s2, nq2, proj);
      r0_s3 = fma(nk3, delta, r0_s3);
      proj = fma(r0_s3, nq3, proj);
      proj = simd_sum(proj);
      if (lane == 0u) {
        tg_rec[r_local + 0u] = float(bfloat(proj));
      }
    }
    {
      r1_s0 *= decay;
      float mem = fma(r1_s0, nk0, 0.0f);
      r1_s1 *= decay;
      mem = fma(r1_s1, nk1, mem);
      r1_s2 *= decay;
      mem = fma(r1_s2, nk2, mem);
      r1_s3 *= decay;
      mem = fma(r1_s3, nk3, mem);
      const float delta = (v1 - simd_sum(mem)) * beta;
      r1_s0 = fma(nk0, delta, r1_s0);
      float proj = fma(r1_s0, nq0, 0.0f);
      r1_s1 = fma(nk1, delta, r1_s1);
      proj = fma(r1_s1, nq1, proj);
      r1_s2 = fma(nk2, delta, r1_s2);
      proj = fma(r1_s2, nq2, proj);
      r1_s3 = fma(nk3, delta, r1_s3);
      proj = fma(r1_s3, nq3, proj);
      proj = simd_sum(proj);
      if (lane == 0u) {
        tg_rec[r_local + 1u] = float(bfloat(proj));
      }
    }
    {
      r2_s0 *= decay;
      float mem = fma(r2_s0, nk0, 0.0f);
      r2_s1 *= decay;
      mem = fma(r2_s1, nk1, mem);
      r2_s2 *= decay;
      mem = fma(r2_s2, nk2, mem);
      r2_s3 *= decay;
      mem = fma(r2_s3, nk3, mem);
      const float delta = (v2 - simd_sum(mem)) * beta;
      r2_s0 = fma(nk0, delta, r2_s0);
      float proj = fma(r2_s0, nq0, 0.0f);
      r2_s1 = fma(nk1, delta, r2_s1);
      proj = fma(r2_s1, nq1, proj);
      r2_s2 = fma(nk2, delta, r2_s2);
      proj = fma(r2_s2, nq2, proj);
      r2_s3 = fma(nk3, delta, r2_s3);
      proj = fma(r2_s3, nq3, proj);
      proj = simd_sum(proj);
      if (lane == 0u) {
        tg_rec[r_local + 2u] = float(bfloat(proj));
      }
    }
    {
      r3_s0 *= decay;
      float mem = fma(r3_s0, nk0, 0.0f);
      r3_s1 *= decay;
      mem = fma(r3_s1, nk1, mem);
      r3_s2 *= decay;
      mem = fma(r3_s2, nk2, mem);
      r3_s3 *= decay;
      mem = fma(r3_s3, nk3, mem);
      const float delta = (v3 - simd_sum(mem)) * beta;
      r3_s0 = fma(nk0, delta, r3_s0);
      float proj = fma(r3_s0, nq0, 0.0f);
      r3_s1 = fma(nk1, delta, r3_s1);
      proj = fma(r3_s1, nq1, proj);
      r3_s2 = fma(nk2, delta, r3_s2);
      proj = fma(r3_s2, nq2, proj);
      r3_s3 = fma(nk3, delta, r3_s3);
      proj = fma(r3_s3, nq3, proj);
      proj = simd_sum(proj);
      if (lane == 0u) {
        tg_rec[r_local + 3u] = float(bfloat(proj));
      }
    }

    gdn_store_state1(st0 + lane, r0_s0);
    gdn_store_state1(st0 + lane + 32u, r0_s1);
    gdn_store_state1(st0 + lane + 64u, r0_s2);
    gdn_store_state1(st0 + lane + 96u, r0_s3);

    gdn_store_state1(st1 + lane, r1_s0);
    gdn_store_state1(st1 + lane + 32u, r1_s1);
    gdn_store_state1(st1 + lane + 64u, r1_s2);
    gdn_store_state1(st1 + lane + 96u, r1_s3);

    gdn_store_state1(st2 + lane, r2_s0);
    gdn_store_state1(st2 + lane + 32u, r2_s1);
    gdn_store_state1(st2 + lane + 64u, r2_s2);
    gdn_store_state1(st2 + lane + 96u, r2_s3);

    gdn_store_state1(st3 + lane, r3_s0);
    gdn_store_state1(st3 + lane + 32u, r3_s1);
    gdn_store_state1(st3 + lane + 64u, r3_s2);
    gdn_store_state1(st3 + lane + 96u, r3_s3);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float square_sum = 0.0f;
    for (uint feature = lane; feature < 128u; feature += 32u) {
      const float value = tg_rec[feature];
      square_sum = fma(value, value, square_sum);
    }
    const float inverse =
        rsqrt(simd_sum(square_sum) / 128.0f + params.epsilon);
    device const bfloat *gate = z + ulong(value_head) * 128ul;
    for (uint feature = lane; feature < 128u; feature += 32u) {
      const float gate_value = float(gate[feature]);
      const float normalized =
          tg_rec[feature] * inverse * float(norm_weight[feature]);
      const float gated_val =
          SigmoidGate
              ? (float(bfloat(normalized)) / (1.0f + exp(-gate_value)))
              : (normalized * gate_value / (1.0f + exp(-gate_value)));
      if constexpr (OutF16) {
        const float gated = float(bfloat(gated_val));
        out_f16[ulong(value_head) * 128ul + feature] =
            half(clamp(gated, -65504.0f, 65504.0f));
      } else {
        out_bf16[ulong(value_head) * 128ul + feature] = bfloat(gated_val);
      }
    }
  } else if constexpr (OutF16) {
    if (sg < 8u) {
      device half *dst_pad =
          out_f16 + ulong(sg) * value_width + ulong(value_head) * 128ul;
      for (uint feature = lane; feature < 128u; feature += 32u) {
        dst_pad[feature] = half(0.0h);
      }
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_gdn_t1_conv_recurrent_norm_gate(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device const bfloat *history [[buffer(2)]],
    device const bfloat *a [[buffer(3)]],
    device const bfloat *b [[buffer(4)]],
    device const bfloat *a_log [[buffer(5)]],
    device const bfloat *dt_bias [[buffer(6)]],
    device float *state [[buffer(7)]],
    device const bfloat *z [[buffer(8)]],
    device const bfloat *norm_weight [[buffer(9)]],
    device bfloat *output [[buffer(10)]],
    constant GdnLayerParams &params [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup float tg_q[128];
  threadgroup float tg_k[128];
  threadgroup float tg_v[128];
  threadgroup float tg_rec[128];
  threadgroup float tg_meta[2];
  gdn_t1_conv_recurrent_norm_gate_impl<false, false, false, 8u>(
      qkv, conv_weight, history, a, b, a_log, dt_bias, state, z, norm_weight,
      output, nullptr, params, tg_q, tg_k, tg_v, tg_rec, tg_meta, lane, sg,
      tg_position);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_gdn_t1_conv_recurrent_norm_gate_f16(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device const bfloat *history [[buffer(2)]],
    device const bfloat *a [[buffer(3)]],
    device const bfloat *b [[buffer(4)]],
    device const bfloat *a_log [[buffer(5)]],
    device const bfloat *dt_bias [[buffer(6)]],
    device float *state [[buffer(7)]],
    device const bfloat *z [[buffer(8)]],
    device const bfloat *norm_weight [[buffer(9)]],
    device half *output_f16 [[buffer(10)]],
    constant GdnLayerParams &params [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup float tg_q[128];
  threadgroup float tg_k[128];
  threadgroup float tg_v[128];
  threadgroup float tg_rec[128];
  threadgroup float tg_meta[2];
  gdn_t1_conv_recurrent_norm_gate_impl<true, false, false, 8u>(
      qkv, conv_weight, history, a, b, a_log, dt_bias, state, z, norm_weight,
      nullptr, output_f16, params, tg_q, tg_k, tg_v, tg_rec, tg_meta, lane, sg,
      tg_position);
}

[[max_total_threads_per_threadgroup(512)]]
kernel void omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device const bfloat *history [[buffer(2)]],
    device const bfloat *a [[buffer(3)]],
    device const bfloat *b [[buffer(4)]],
    device const bfloat *a_log [[buffer(5)]],
    device const bfloat *dt_bias [[buffer(6)]],
    device float *state [[buffer(7)]],
    device const bfloat *z [[buffer(8)]],
    device const bfloat *norm_weight [[buffer(9)]],
    device bfloat *output [[buffer(10)]],
    constant GdnLayerParams &params [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup float tg_q[128];
  threadgroup float tg_k[128];
  threadgroup float tg_v[128];
  threadgroup float tg_rec[128];
  threadgroup float tg_meta[2];
  gdn_t1_conv_recurrent_norm_gate_impl<false, true, true, 16u>(
      qkv, conv_weight, history, a, b, a_log, dt_bias, state, z, norm_weight,
      output, nullptr, params, tg_q, tg_k, tg_v, tg_rec, tg_meta, lane, sg,
      tg_position);
}

[[max_total_threads_per_threadgroup(512)]]
kernel void omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_silu(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device const bfloat *history [[buffer(2)]],
    device const bfloat *a [[buffer(3)]],
    device const bfloat *b [[buffer(4)]],
    device const bfloat *a_log [[buffer(5)]],
    device const bfloat *dt_bias [[buffer(6)]],
    device float *state [[buffer(7)]],
    device const bfloat *z [[buffer(8)]],
    device const bfloat *norm_weight [[buffer(9)]],
    device bfloat *output [[buffer(10)]],
    constant GdnLayerParams &params [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup float tg_q[128];
  threadgroup float tg_k[128];
  threadgroup float tg_v[128];
  threadgroup float tg_rec[128];
  threadgroup float tg_meta[2];
  gdn_t1_conv_recurrent_norm_gate_impl<false, true, false, 16u>(
      qkv, conv_weight, history, a, b, a_log, dt_bias, state, z, norm_weight,
      output, nullptr, params, tg_q, tg_k, tg_v, tg_rec, tg_meta, lane, sg,
      tg_position);
}

[[max_total_threads_per_threadgroup(512)]]
kernel void omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_f16(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device const bfloat *history [[buffer(2)]],
    device const bfloat *a [[buffer(3)]],
    device const bfloat *b [[buffer(4)]],
    device const bfloat *a_log [[buffer(5)]],
    device const bfloat *dt_bias [[buffer(6)]],
    device float *state [[buffer(7)]],
    device const bfloat *z [[buffer(8)]],
    device const bfloat *norm_weight [[buffer(9)]],
    device half *output_f16 [[buffer(10)]],
    constant GdnLayerParams &params [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup float tg_q[128];
  threadgroup float tg_k[128];
  threadgroup float tg_v[128];
  threadgroup float tg_rec[128];
  threadgroup float tg_meta[2];
  gdn_t1_conv_recurrent_norm_gate_impl<true, true, true, 16u>(
      qkv, conv_weight, history, a, b, a_log, dt_bias, state, z, norm_weight,
      nullptr, output_f16, params, tg_q, tg_k, tg_v, tg_rec, tg_meta, lane, sg,
      tg_position);
}

[[max_total_threads_per_threadgroup(512)]]
kernel void omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_silu_f16(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device const bfloat *history [[buffer(2)]],
    device const bfloat *a [[buffer(3)]],
    device const bfloat *b [[buffer(4)]],
    device const bfloat *a_log [[buffer(5)]],
    device const bfloat *dt_bias [[buffer(6)]],
    device float *state [[buffer(7)]],
    device const bfloat *z [[buffer(8)]],
    device const bfloat *norm_weight [[buffer(9)]],
    device half *output_f16 [[buffer(10)]],
    constant GdnLayerParams &params [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup float tg_q[128];
  threadgroup float tg_k[128];
  threadgroup float tg_v[128];
  threadgroup float tg_rec[128];
  threadgroup float tg_meta[2];
  gdn_t1_conv_recurrent_norm_gate_impl<true, true, false, 16u, float>(
      qkv, conv_weight, history, a, b, a_log, dt_bias, state, z, norm_weight,
      nullptr, output_f16, params, tg_q, tg_k, tg_v, tg_rec, tg_meta, lane, sg,
      tg_position);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_gdn_t1_conv_recurrent_norm_gate_f16state(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device const bfloat *history [[buffer(2)]],
    device const bfloat *a [[buffer(3)]],
    device const bfloat *b [[buffer(4)]],
    device const bfloat *a_log [[buffer(5)]],
    device const bfloat *dt_bias [[buffer(6)]],
    device half *state [[buffer(7)]],
    device const bfloat *z [[buffer(8)]],
    device const bfloat *norm_weight [[buffer(9)]],
    device bfloat *output [[buffer(10)]],
    constant GdnLayerParams &params [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup float tg_q[128];
  threadgroup float tg_k[128];
  threadgroup float tg_v[128];
  threadgroup float tg_rec[128];
  threadgroup float tg_meta[2];
  gdn_t1_conv_recurrent_norm_gate_impl<false, false, false, 8u, half>(
      qkv, conv_weight, history, a, b, a_log, dt_bias, state, z, norm_weight,
      output, nullptr, params, tg_q, tg_k, tg_v, tg_rec, tg_meta, lane, sg,
      tg_position);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_gdn_t1_conv_recurrent_norm_gate_f16_f16state(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device const bfloat *history [[buffer(2)]],
    device const bfloat *a [[buffer(3)]],
    device const bfloat *b [[buffer(4)]],
    device const bfloat *a_log [[buffer(5)]],
    device const bfloat *dt_bias [[buffer(6)]],
    device half *state [[buffer(7)]],
    device const bfloat *z [[buffer(8)]],
    device const bfloat *norm_weight [[buffer(9)]],
    device half *output_f16 [[buffer(10)]],
    constant GdnLayerParams &params [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup float tg_q[128];
  threadgroup float tg_k[128];
  threadgroup float tg_v[128];
  threadgroup float tg_rec[128];
  threadgroup float tg_meta[2];
  gdn_t1_conv_recurrent_norm_gate_impl<true, false, false, 8u, half>(
      qkv, conv_weight, history, a, b, a_log, dt_bias, state, z, norm_weight,
      nullptr, output_f16, params, tg_q, tg_k, tg_v, tg_rec, tg_meta, lane, sg,
      tg_position);
}

[[max_total_threads_per_threadgroup(512)]]
kernel void omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_f16state(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device const bfloat *history [[buffer(2)]],
    device const bfloat *a [[buffer(3)]],
    device const bfloat *b [[buffer(4)]],
    device const bfloat *a_log [[buffer(5)]],
    device const bfloat *dt_bias [[buffer(6)]],
    device half *state [[buffer(7)]],
    device const bfloat *z [[buffer(8)]],
    device const bfloat *norm_weight [[buffer(9)]],
    device bfloat *output [[buffer(10)]],
    constant GdnLayerParams &params [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup float tg_q[128];
  threadgroup float tg_k[128];
  threadgroup float tg_v[128];
  threadgroup float tg_rec[128];
  threadgroup float tg_meta[2];
  gdn_t1_conv_recurrent_norm_gate_impl<false, true, true, 16u, half>(
      qkv, conv_weight, history, a, b, a_log, dt_bias, state, z, norm_weight,
      output, nullptr, params, tg_q, tg_k, tg_v, tg_rec, tg_meta, lane, sg,
      tg_position);
}

[[max_total_threads_per_threadgroup(512)]]
kernel void omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_silu_f16state(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device const bfloat *history [[buffer(2)]],
    device const bfloat *a [[buffer(3)]],
    device const bfloat *b [[buffer(4)]],
    device const bfloat *a_log [[buffer(5)]],
    device const bfloat *dt_bias [[buffer(6)]],
    device half *state [[buffer(7)]],
    device const bfloat *z [[buffer(8)]],
    device const bfloat *norm_weight [[buffer(9)]],
    device bfloat *output [[buffer(10)]],
    constant GdnLayerParams &params [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup float tg_q[128];
  threadgroup float tg_k[128];
  threadgroup float tg_v[128];
  threadgroup float tg_rec[128];
  threadgroup float tg_meta[2];
  gdn_t1_conv_recurrent_norm_gate_impl<false, true, false, 16u, half>(
      qkv, conv_weight, history, a, b, a_log, dt_bias, state, z, norm_weight,
      output, nullptr, params, tg_q, tg_k, tg_v, tg_rec, tg_meta, lane, sg,
      tg_position);
}

[[max_total_threads_per_threadgroup(512)]]
kernel void omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_f16_f16state(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device const bfloat *history [[buffer(2)]],
    device const bfloat *a [[buffer(3)]],
    device const bfloat *b [[buffer(4)]],
    device const bfloat *a_log [[buffer(5)]],
    device const bfloat *dt_bias [[buffer(6)]],
    device half *state [[buffer(7)]],
    device const bfloat *z [[buffer(8)]],
    device const bfloat *norm_weight [[buffer(9)]],
    device half *output_f16 [[buffer(10)]],
    constant GdnLayerParams &params [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup float tg_q[128];
  threadgroup float tg_k[128];
  threadgroup float tg_v[128];
  threadgroup float tg_rec[128];
  threadgroup float tg_meta[2];
  gdn_t1_conv_recurrent_norm_gate_impl<true, true, true, 16u, half>(
      qkv, conv_weight, history, a, b, a_log, dt_bias, state, z, norm_weight,
      nullptr, output_f16, params, tg_q, tg_k, tg_v, tg_rec, tg_meta, lane, sg,
      tg_position);
}

[[max_total_threads_per_threadgroup(512)]]
kernel void omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_silu_f16_f16state(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device const bfloat *history [[buffer(2)]],
    device const bfloat *a [[buffer(3)]],
    device const bfloat *b [[buffer(4)]],
    device const bfloat *a_log [[buffer(5)]],
    device const bfloat *dt_bias [[buffer(6)]],
    device half *state [[buffer(7)]],
    device const bfloat *z [[buffer(8)]],
    device const bfloat *norm_weight [[buffer(9)]],
    device half *output_f16 [[buffer(10)]],
    constant GdnLayerParams &params [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  threadgroup float tg_q[128];
  threadgroup float tg_k[128];
  threadgroup float tg_v[128];
  threadgroup float tg_rec[128];
  threadgroup float tg_meta[2];
  gdn_t1_conv_recurrent_norm_gate_impl<true, true, false, 16u, half>(
      qkv, conv_weight, history, a, b, a_log, dt_bias, state, z, norm_weight,
      nullptr, output_f16, params, tg_q, tg_k, tg_v, tg_rec, tg_meta, lane, sg,
      tg_position);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_gdn_commit_history_vec4_t1(
    device bfloat *history [[buffer(0)]],
    device const bfloat *qkv [[buffer(1)]],
    constant GdnLayerParams &params [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const uint ch0 = gid * 4u;
  if (ch0 >= params.conv_width || params.tokens == 0u) {
    return;
  }
  device bfloat4 *h0_ptr =
      reinterpret_cast<device bfloat4 *>(history + 0ul * params.conv_width + ch0);
  device bfloat4 *h1_ptr =
      reinterpret_cast<device bfloat4 *>(history + 1ul * params.conv_width + ch0);
  device bfloat4 *h2_ptr =
      reinterpret_cast<device bfloat4 *>(history + 2ul * params.conv_width + ch0);
  const bfloat4 h1_bf = *h1_ptr;
  const bfloat4 h2_bf = *h2_ptr;
  const bfloat4 x0_bf = *reinterpret_cast<device const bfloat4 *>(qkv + ch0);
  *h0_ptr = h1_bf;
  *h1_ptr = h2_bf;
  *h2_ptr = x0_bf;
}

// ============================================================================
// Round-2 Barrier-Crushing 1-Dispatch GDN T=1 Mega-Kernel:
// - Fuses causal conv1d + SiLU + L2 Q/K norm + FP32 recurrence + RMSNorm +
//   Sigmoid/SiLU gate + RACE-FREE IN-PLACE history shift into ONE dispatch
//   (eliminates ALL 36 `omlx_m5_gdn_commit_history_vec4_t1` dispatches!).
// - Split-head occupancy (`Slices = 4` -> 192 TGs x 128 thr, `Slices = 8` ->
//   384 TGs x 128 thr) saturates 100% of 80-core M5 Ultra (vs 48/80 = 60%)!
// - Two-level producer-only atomic fan-in (`done_buf[0..Hv-1]` head_done +
//   `done_buf[Hv..Hv+Hk-1]` qk_done, self-resetting to 0) -> ZERO spin-wait,
//   100% deadlock-free, 0-ULP bit-exact to unfused conv+recurrent+norm_gate!
// ============================================================================
template <bool RoundConv, uint NumVec4>
inline void gdn_conv_silu_vec4_nch_to_tg(
    device const bfloat *qkv,
    device const bfloat *conv_weight,
    device const bfloat *history,
    uint conv_width,
    ulong ch_base,
    uint lane,
    threadgroup float *tg_dst) {
  if (lane >= NumVec4) {
    return;
  }
  const ulong ch0 = ch_base + ulong(lane) * 4ul;
  device const bfloat4 *wp =
      reinterpret_cast<device const bfloat4 *>(conv_weight + ch0 * 4ul);
  const float4 c0 = float4(wp[0]);
  const float4 c1 = float4(wp[1]);
  const float4 c2 = float4(wp[2]);
  const float4 c3 = float4(wp[3]);
  const float4 w0(c0.x, c1.x, c2.x, c3.x);
  const float4 w1(c0.y, c1.y, c2.y, c3.y);
  const float4 w2(c0.z, c1.z, c2.z, c3.z);
  const float4 w3(c0.w, c1.w, c2.w, c3.w);

  const bfloat4 h0_bf = *reinterpret_cast<device const bfloat4 *>(
      history + 0ul * conv_width + ch0);
  const bfloat4 h1_bf = *reinterpret_cast<device const bfloat4 *>(
      history + 1ul * conv_width + ch0);
  const bfloat4 h2_bf = *reinterpret_cast<device const bfloat4 *>(
      history + 2ul * conv_width + ch0);
  const bfloat4 x0_bf =
      *reinterpret_cast<device const bfloat4 *>(qkv + ch0);

  float4 sum = fma(float4(h0_bf), w0, float4(0.0f));
  sum = fma(float4(h1_bf), w1, sum);
  sum = fma(float4(h2_bf), w2, sum);
  sum = fma(float4(x0_bf), w3, sum);
  if constexpr (RoundConv) {
    sum = float4(bfloat4(sum));
  }
  const float4 out_f = float4(bfloat4(sum / (1.0f + exp(-sum))));
  const uint base = lane * 4u;
  tg_dst[base + 0u] = out_f.x;
  tg_dst[base + 1u] = out_f.y;
  tg_dst[base + 2u] = out_f.z;
  tg_dst[base + 3u] = out_f.w;
}

inline void gdn_shift_history_128ch_sg(
    device bfloat *history,
    device const bfloat *qkv,
    uint conv_width,
    ulong ch_base,
    uint lane) {
  const ulong ch0 = ch_base + ulong(lane) * 4ul;
  device bfloat4 *h0_ptr =
      reinterpret_cast<device bfloat4 *>(history + 0ul * conv_width + ch0);
  device bfloat4 *h1_ptr =
      reinterpret_cast<device bfloat4 *>(history + 1ul * conv_width + ch0);
  device bfloat4 *h2_ptr =
      reinterpret_cast<device bfloat4 *>(history + 2ul * conv_width + ch0);
  const bfloat4 h1_bf = *h1_ptr;
  const bfloat4 h2_bf = *h2_ptr;
  const bfloat4 x0_bf = *reinterpret_cast<device const bfloat4 *>(qkv + ch0);
  *h0_ptr = h1_bf;
  *h1_ptr = h2_bf;
  *h2_ptr = x0_bf;
}

template <bool OutF16, bool Qwen4L2, bool SigmoidGate, uint Slices,
          typename StateT = float>
inline void gdn_t1_conv_recurrent_norm_gate_inplace_impl(
    device const bfloat *qkv,
    device const bfloat *conv_weight,
    device bfloat *history,
    device const bfloat *a,
    device const bfloat *b,
    device const bfloat *a_log,
    device const bfloat *dt_bias,
    device StateT *state,
    device const bfloat *z,
    device const bfloat *norm_weight,
    device bfloat *out_bf16,
    device half *out_f16,
    device atomic_uint *rec_scratch_u32,
    device atomic_uint *done_buf,
    constant GdnLayerParams &params,
    threadgroup float *tg_q,
    threadgroup float *tg_k,
    threadgroup float *tg_v,
    threadgroup float *tg_rec,
    threadgroup float *tg_meta,
    threadgroup uint &tg_is_last_head,
    uint lane,
    uint sg,
    uint3 tg_position) {
  static_assert(Slices == 1u || Slices == 4u || Slices == 8u || Slices == 16u,
                "Slices must be 1, 4, 8, or 16");
  constexpr uint kNumSg = (Slices == 1u) ? 16u : 4u;
  constexpr uint kRowsPerTg = 128u / Slices;
  constexpr uint kRowsPerSg = kRowsPerTg / kNumSg;
  const uint slice = (Slices == 1u) ? 0u : tg_position.x;
  const uint value_head = tg_position.y;
  if (value_head >= params.value_heads || slice >= Slices) {
    return;
  }
  const ulong value_width = ulong(params.value_heads) * 128ul;
  if (params.tokens == 0u) {
    if constexpr (OutF16) {
      if (slice == 0u) {
        if constexpr (Slices == 1u) {
          if (sg < 8u) {
            device half *dst_row =
                out_f16 + ulong(sg) * value_width + ulong(value_head) * 128ul;
            for (uint feature = lane; feature < 128u; feature += 32u) {
              dst_row[feature] = half(0.0h);
            }
          }
        } else {
          for (uint r = sg; r < 8u; r += 4u) {
            device half *dst_row =
                out_f16 + ulong(r) * value_width + ulong(value_head) * 128ul;
            for (uint feature = lane; feature < 128u; feature += 32u) {
              dst_row[feature] = half(0.0h);
            }
          }
        }
      }
    }
    return;
  }

  const uint repeat = params.value_heads / params.key_heads;
  const uint key_head = value_head / repeat;
  const uint key_width = params.key_heads * 128u;
  const ulong q_head_offset = ulong(key_head) * 128ul;
  const ulong k_head_offset = ulong(key_width) + q_head_offset;
  const ulong v_head_offset =
      ulong(2u * key_width) + ulong(value_head) * 128ul;
  const uint slice_row0 = slice * kRowsPerTg;
  const float inverse_scale = rsqrt(128.0f);

  if (sg == 0u) {
    gdn_conv_silu_vec4_128ch_to_tg<Qwen4L2>(
        qkv, conv_weight, history, params.conv_width, q_head_offset, lane, tg_q);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float q0 = tg_q[lane];
    const float q1 = tg_q[lane + 32u];
    const float q2 = tg_q[lane + 64u];
    const float q3 = tg_q[lane + 96u];
    if constexpr (Qwen4L2) {
      float query_square = float(bfloat(q0 * q0));
      query_square += float(bfloat(q1 * q1));
      query_square += float(bfloat(q2 * q2));
      query_square += float(bfloat(q3 * q3));
      const float query_inverse = gdn_round_bf16(
          rsqrt(gdn_round_bf16(gdn_round_bf16(simd_sum(query_square)) + 1.e-6f)));
      const float inv_s = gdn_round_bf16(inverse_scale);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      tg_q[lane] = gdn_round_bf16(gdn_round_bf16(q0 * query_inverse) * inv_s);
      tg_q[lane + 32u] =
          gdn_round_bf16(gdn_round_bf16(q1 * query_inverse) * inv_s);
      tg_q[lane + 64u] =
          gdn_round_bf16(gdn_round_bf16(q2 * query_inverse) * inv_s);
      tg_q[lane + 96u] =
          gdn_round_bf16(gdn_round_bf16(q3 * query_inverse) * inv_s);
    } else {
      float query_square = fma(q0, q0, 0.0f);
      query_square = fma(q1, q1, query_square);
      query_square = fma(q2, q2, query_square);
      query_square = fma(q3, q3, query_square);
      const float query_inverse =
          rsqrt(simd_sum(query_square) / 128.0f + 1.0e-6f);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      tg_q[lane] = q0 * query_inverse * inverse_scale * inverse_scale;
      tg_q[lane + 32u] = q1 * query_inverse * inverse_scale * inverse_scale;
      tg_q[lane + 64u] = q2 * query_inverse * inverse_scale * inverse_scale;
      tg_q[lane + 96u] = q3 * query_inverse * inverse_scale * inverse_scale;
    }
  } else if (sg == 1u) {
    gdn_conv_silu_vec4_128ch_to_tg<Qwen4L2>(
        qkv, conv_weight, history, params.conv_width, k_head_offset, lane, tg_k);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float k0 = tg_k[lane];
    const float k1 = tg_k[lane + 32u];
    const float k2 = tg_k[lane + 64u];
    const float k3 = tg_k[lane + 96u];
    if constexpr (Qwen4L2) {
      float key_square = float(bfloat(k0 * k0));
      key_square += float(bfloat(k1 * k1));
      key_square += float(bfloat(k2 * k2));
      key_square += float(bfloat(k3 * k3));
      const float key_inverse = gdn_round_bf16(
          rsqrt(gdn_round_bf16(gdn_round_bf16(simd_sum(key_square)) + 1.e-6f)));
      simdgroup_barrier(mem_flags::mem_threadgroup);
      tg_k[lane] = float(bfloat(k0 * key_inverse));
      tg_k[lane + 32u] = float(bfloat(k1 * key_inverse));
      tg_k[lane + 64u] = float(bfloat(k2 * key_inverse));
      tg_k[lane + 96u] = float(bfloat(k3 * key_inverse));
    } else {
      float key_square = fma(k0, k0, 0.0f);
      key_square = fma(k1, k1, key_square);
      key_square = fma(k2, k2, key_square);
      key_square = fma(k3, k3, key_square);
      const float key_inverse = rsqrt(simd_sum(key_square) / 128.0f + 1.0e-6f);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      tg_k[lane] = k0 * key_inverse * inverse_scale;
      tg_k[lane + 32u] = k1 * key_inverse * inverse_scale;
      tg_k[lane + 64u] = k2 * key_inverse * inverse_scale;
      tg_k[lane + 96u] = k3 * key_inverse * inverse_scale;
    }
  } else if (sg == 2u) {
    gdn_conv_silu_vec4_nch_to_tg<Qwen4L2, kRowsPerTg / 4u>(
        qkv, conv_weight, history, params.conv_width,
        v_head_offset + ulong(slice_row0), lane, tg_v);
  } else if (sg == 3u && lane == 0u) {
    float activation = float(a[value_head]) + float(dt_bias[value_head]);
    if constexpr (Qwen4L2) {
      activation = float(bfloat(activation));
    }
    const float softplus =
        activation > 20.0f ? activation : log(1.0f + exp(activation));
    const float neg_exp_a = -exp(float(a_log[value_head]));
    tg_meta[0] =
        exp(neg_exp_a * (Qwen4L2 ? float(bfloat(softplus)) : softplus));
    float beta_v = 1.0f / (1.0f + exp(-float(b[value_head])));
    if constexpr (Qwen4L2) {
      beta_v = float(bfloat(beta_v));
    }
    tg_meta[1] = beta_v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float decay = tg_meta[0];
  const float beta = tg_meta[1];
  const float nk0 = tg_k[lane];
  const float nk1 = tg_k[lane + 32u];
  const float nk2 = tg_k[lane + 64u];
  const float nk3 = tg_k[lane + 96u];
  const float nq0 = tg_q[lane];
  const float nq1 = tg_q[lane + 32u];
  const float nq2 = tg_q[lane + 64u];
  const float nq3 = tg_q[lane + 96u];
  const ulong head_rec_u32_base = ulong(value_head) * 64ul;

  for (uint base4 = 0u; base4 < kRowsPerSg; base4 += 4u) {
    const uint r_tg = sg * kRowsPerSg + base4;
    const uint r_head = slice_row0 + r_tg;
    const uint row_base = value_head * 128u + r_head;

    const float v0 = tg_v[r_tg + 0u];
    const float v1 = tg_v[r_tg + 1u];
    const float v2 = tg_v[r_tg + 2u];
    const float v3 = tg_v[r_tg + 3u];

    device StateT *st0 = state + ulong(row_base + 0u) * 128ul;
    device StateT *st1 = state + ulong(row_base + 1u) * 128ul;
    device StateT *st2 = state + ulong(row_base + 2u) * 128ul;
    device StateT *st3 = state + ulong(row_base + 3u) * 128ul;

    float r0_s0 = gdn_load_state1(st0 + lane),
          r0_s1 = gdn_load_state1(st0 + lane + 32u),
          r0_s2 = gdn_load_state1(st0 + lane + 64u),
          r0_s3 = gdn_load_state1(st0 + lane + 96u);
    float r1_s0 = gdn_load_state1(st1 + lane),
          r1_s1 = gdn_load_state1(st1 + lane + 32u),
          r1_s2 = gdn_load_state1(st1 + lane + 64u),
          r1_s3 = gdn_load_state1(st1 + lane + 96u);
    float r2_s0 = gdn_load_state1(st2 + lane),
          r2_s1 = gdn_load_state1(st2 + lane + 32u),
          r2_s2 = gdn_load_state1(st2 + lane + 64u),
          r2_s3 = gdn_load_state1(st2 + lane + 96u);
    float r3_s0 = gdn_load_state1(st3 + lane),
          r3_s1 = gdn_load_state1(st3 + lane + 32u),
          r3_s2 = gdn_load_state1(st3 + lane + 64u),
          r3_s3 = gdn_load_state1(st3 + lane + 96u);

    bfloat p0_bf, p1_bf, p2_bf, p3_bf;
    {
      r0_s0 *= decay;
      float mem = fma(r0_s0, nk0, 0.0f);
      r0_s1 *= decay;
      mem = fma(r0_s1, nk1, mem);
      r0_s2 *= decay;
      mem = fma(r0_s2, nk2, mem);
      r0_s3 *= decay;
      mem = fma(r0_s3, nk3, mem);
      const float delta = (v0 - simd_sum(mem)) * beta;
      r0_s0 = fma(nk0, delta, r0_s0);
      float proj = fma(r0_s0, nq0, 0.0f);
      r0_s1 = fma(nk1, delta, r0_s1);
      proj = fma(r0_s1, nq1, proj);
      r0_s2 = fma(nk2, delta, r0_s2);
      proj = fma(r0_s2, nq2, proj);
      r0_s3 = fma(nk3, delta, r0_s3);
      proj = fma(r0_s3, nq3, proj);
      p0_bf = bfloat(simd_sum(proj));
    }
    {
      r1_s0 *= decay;
      float mem = fma(r1_s0, nk0, 0.0f);
      r1_s1 *= decay;
      mem = fma(r1_s1, nk1, mem);
      r1_s2 *= decay;
      mem = fma(r1_s2, nk2, mem);
      r1_s3 *= decay;
      mem = fma(r1_s3, nk3, mem);
      const float delta = (v1 - simd_sum(mem)) * beta;
      r1_s0 = fma(nk0, delta, r1_s0);
      float proj = fma(r1_s0, nq0, 0.0f);
      r1_s1 = fma(nk1, delta, r1_s1);
      proj = fma(r1_s1, nq1, proj);
      r1_s2 = fma(nk2, delta, r1_s2);
      proj = fma(r1_s2, nq2, proj);
      r1_s3 = fma(nk3, delta, r1_s3);
      proj = fma(r1_s3, nq3, proj);
      p1_bf = bfloat(simd_sum(proj));
    }
    {
      r2_s0 *= decay;
      float mem = fma(r2_s0, nk0, 0.0f);
      r2_s1 *= decay;
      mem = fma(r2_s1, nk1, mem);
      r2_s2 *= decay;
      mem = fma(r2_s2, nk2, mem);
      r2_s3 *= decay;
      mem = fma(r2_s3, nk3, mem);
      const float delta = (v2 - simd_sum(mem)) * beta;
      r2_s0 = fma(nk0, delta, r2_s0);
      float proj = fma(r2_s0, nq0, 0.0f);
      r2_s1 = fma(nk1, delta, r2_s1);
      proj = fma(r2_s1, nq1, proj);
      r2_s2 = fma(nk2, delta, r2_s2);
      proj = fma(r2_s2, nq2, proj);
      r2_s3 = fma(nk3, delta, r2_s3);
      proj = fma(r2_s3, nq3, proj);
      p2_bf = bfloat(simd_sum(proj));
    }
    {
      r3_s0 *= decay;
      float mem = fma(r3_s0, nk0, 0.0f);
      r3_s1 *= decay;
      mem = fma(r3_s1, nk1, mem);
      r3_s2 *= decay;
      mem = fma(r3_s2, nk2, mem);
      r3_s3 *= decay;
      mem = fma(r3_s3, nk3, mem);
      const float delta = (v3 - simd_sum(mem)) * beta;
      r3_s0 = fma(nk0, delta, r3_s0);
      float proj = fma(r3_s0, nq0, 0.0f);
      r3_s1 = fma(nk1, delta, r3_s1);
      proj = fma(r3_s1, nq1, proj);
      r3_s2 = fma(nk2, delta, r3_s2);
      proj = fma(r3_s2, nq2, proj);
      r3_s3 = fma(nk3, delta, r3_s3);
      proj = fma(r3_s3, nq3, proj);
      p3_bf = bfloat(simd_sum(proj));
    }

    if (lane == 0u) {
      if constexpr (Slices == 1u) {
        tg_rec[r_head + 0u] = float(p0_bf);
        tg_rec[r_head + 1u] = float(p1_bf);
        tg_rec[r_head + 2u] = float(p2_bf);
        tg_rec[r_head + 3u] = float(p3_bf);
      } else {
        const uint u0 = uint(as_type<ushort>(p0_bf)) |
                        (uint(as_type<ushort>(p1_bf)) << 16u);
        const uint u1 = uint(as_type<ushort>(p2_bf)) |
                        (uint(as_type<ushort>(p3_bf)) << 16u);
        atomic_store_explicit(
            &rec_scratch_u32[head_rec_u32_base + (r_head >> 1u) + 0u], u0,
            memory_order_relaxed);
        atomic_store_explicit(
            &rec_scratch_u32[head_rec_u32_base + (r_head >> 1u) + 1u], u1,
            memory_order_relaxed);
      }
    }

    gdn_store_state1(st0 + lane, r0_s0);
    gdn_store_state1(st0 + lane + 32u, r0_s1);
    gdn_store_state1(st0 + lane + 64u, r0_s2);
    gdn_store_state1(st0 + lane + 96u, r0_s3);

    gdn_store_state1(st1 + lane, r1_s0);
    gdn_store_state1(st1 + lane + 32u, r1_s1);
    gdn_store_state1(st1 + lane + 64u, r1_s2);
    gdn_store_state1(st1 + lane + 96u, r1_s3);

    gdn_store_state1(st2 + lane, r2_s0);
    gdn_store_state1(st2 + lane + 32u, r2_s1);
    gdn_store_state1(st2 + lane + 64u, r2_s2);
    gdn_store_state1(st2 + lane + 96u, r2_s3);

    gdn_store_state1(st3 + lane, r3_s0);
    gdn_store_state1(st3 + lane + 32u, r3_s1);
    gdn_store_state1(st3 + lane + 64u, r3_s2);
    gdn_store_state1(st3 + lane + 96u, r3_s3);
  }

  if constexpr (Slices > 1u) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                        thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (sg == 0u && lane == 0u) {
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                          thread_scope_device);
      const uint prev_h = atomic_fetch_add_explicit(&done_buf[value_head], 1u,
                                                    memory_order_relaxed);
      if (prev_h == Slices - 1u) {
        atomic_store_explicit(&done_buf[value_head], 0u, memory_order_relaxed);
        tg_is_last_head = 1u;
      } else {
        tg_is_last_head = 0u;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last_head == 0u) {
      return;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                        thread_scope_device);
  } else {
    (void)tg_is_last_head;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                        thread_scope_device);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  }

  // Elected last TG of `value_head`: all 4 SGs run in parallel:
  //   sg 0: 0-ULP exact RMSNorm_128 + Sigmoid/SiLU gate -> output
  //   sg 1: exclusive V-head history shift (0 atomics!)
  //   sg 2: Level-2 Q/K-head fan-in & in-place history shift
  //   sg 3 (or sg 3..9 for S=1): F16 pad-row zeroing when OutF16
  if (sg == 0u) {
    float r_vals[4];
    float square_sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
      const uint feature = lane + k * 32u;
      float value;
      if constexpr (Slices == 1u) {
        value = tg_rec[feature];
      } else {
        const uint u = atomic_load_explicit(
            &rec_scratch_u32[head_rec_u32_base + (feature >> 1u)],
            memory_order_relaxed);
        value = float(
            as_type<bfloat>(ushort((feature & 1u) ? (u >> 16u) : (u & 0xFFFFu))));
      }
      r_vals[k] = value;
      square_sum = fma(value, value, square_sum);
    }
    const float inverse =
        rsqrt(simd_sum(square_sum) / 128.0f + params.epsilon);
    device const bfloat *gate = z + ulong(value_head) * 128ul;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
      const uint feature = lane + k * 32u;
      const float gate_value = float(gate[feature]);
      const float normalized =
          r_vals[k] * inverse * float(norm_weight[feature]);
      const float gated_val =
          SigmoidGate
              ? (float(bfloat(normalized)) / (1.0f + exp(-gate_value)))
              : (normalized * gate_value / (1.0f + exp(-gate_value)));
      if constexpr (OutF16) {
        const float gated = float(bfloat(gated_val));
        out_f16[ulong(value_head) * 128ul + feature] =
            half(clamp(gated, -65504.0f, 65504.0f));
      } else {
        out_bf16[ulong(value_head) * 128ul + feature] = bfloat(gated_val);
      }
    }
  } else if (sg == 1u) {
    gdn_shift_history_128ch_sg(history, qkv, params.conv_width, v_head_offset,
                               lane);
  } else if (sg == 2u) {
    uint is_last_qk = (repeat == 1u) ? 1u : 0u;
    if (repeat > 1u) {
      if (lane == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                            thread_scope_device);
        const uint prev_qk = atomic_fetch_add_explicit(
            &done_buf[params.value_heads + key_head], 1u, memory_order_relaxed);
        if (prev_qk == repeat - 1u) {
          atomic_store_explicit(&done_buf[params.value_heads + key_head], 0u,
                                memory_order_relaxed);
          is_last_qk = 1u;
        }
      }
      is_last_qk = simd_broadcast_first(is_last_qk);
      if (is_last_qk != 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                            thread_scope_device);
      }
    }
    if (is_last_qk != 0u) {
      gdn_shift_history_128ch_sg(history, qkv, params.conv_width, q_head_offset,
                                 lane);
      gdn_shift_history_128ch_sg(history, qkv, params.conv_width, k_head_offset,
                                 lane);
    }
  } else if constexpr (OutF16) {
    if constexpr (Slices == 1u) {
      if (sg >= 3u && sg < 10u) {
        device half *dst_pad = out_f16 + ulong(sg - 2u) * value_width +
                               ulong(value_head) * 128ul;
        for (uint feature = lane; feature < 128u; feature += 32u) {
          dst_pad[feature] = half(0.0h);
        }
      }
    } else if (sg == 3u) {
      for (uint r = 1u; r < 8u; ++r) {
        device half *dst_pad =
            out_f16 + ulong(r) * value_width + ulong(value_head) * 128ul;
        for (uint feature = lane; feature < 128u; feature += 32u) {
          dst_pad[feature] = half(0.0h);
        }
      }
    }
  }
}

#define DEFINE_QWEN4_GDN_T1_INPLACE_BF16(NAME, SIGMOID, SLICES, MAX_T, V_SZ,   \
                                         REC_SZ)                               \
  [[max_total_threads_per_threadgroup(MAX_T)]]                                 \
  kernel void NAME(                                                            \
      device const bfloat *qkv [[buffer(0)]],                                  \
      device const bfloat *conv_weight [[buffer(1)]],                          \
      device bfloat *history [[buffer(2)]],                                    \
      device const bfloat *a [[buffer(3)]],                                    \
      device const bfloat *b [[buffer(4)]],                                    \
      device const bfloat *a_log [[buffer(5)]],                                \
      device const bfloat *dt_bias [[buffer(6)]],                              \
      device float *state [[buffer(7)]],                                       \
      device const bfloat *z [[buffer(8)]],                                    \
      device const bfloat *norm_weight [[buffer(9)]],                          \
      device bfloat *output [[buffer(10)]],                                    \
      device atomic_uint *rec_scratch_u32 [[buffer(11)]],                      \
      device atomic_uint *done_buf [[buffer(12)]],                             \
      constant GdnLayerParams &params [[buffer(13)]],                          \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg_position [[threadgroup_position_in_grid]]) {                    \
    threadgroup float tg_q[128];                                               \
    threadgroup float tg_k[128];                                               \
    threadgroup float tg_v[V_SZ];                                              \
    threadgroup float tg_rec[REC_SZ];                                          \
    threadgroup float tg_meta[2];                                              \
    threadgroup uint tg_is_last_head;                                          \
    gdn_t1_conv_recurrent_norm_gate_inplace_impl<false, true, SIGMOID,         \
                                                 SLICES>(                      \
        qkv, conv_weight, history, a, b, a_log, dt_bias, state, z,             \
        norm_weight, output, nullptr, rec_scratch_u32, done_buf, params, tg_q, \
        tg_k, tg_v, tg_rec, tg_meta, tg_is_last_head, lane, sg, tg_position);  \
  }

#define DEFINE_QWEN4_GDN_T1_INPLACE_F16(NAME, SIGMOID, SLICES, MAX_T, V_SZ,    \
                                        REC_SZ)                                \
  [[max_total_threads_per_threadgroup(MAX_T)]]                                 \
  kernel void NAME(                                                            \
      device const bfloat *qkv [[buffer(0)]],                                  \
      device const bfloat *conv_weight [[buffer(1)]],                          \
      device bfloat *history [[buffer(2)]],                                    \
      device const bfloat *a [[buffer(3)]],                                    \
      device const bfloat *b [[buffer(4)]],                                    \
      device const bfloat *a_log [[buffer(5)]],                                \
      device const bfloat *dt_bias [[buffer(6)]],                              \
      device float *state [[buffer(7)]],                                       \
      device const bfloat *z [[buffer(8)]],                                    \
      device const bfloat *norm_weight [[buffer(9)]],                          \
      device half *output_f16 [[buffer(10)]],                                  \
      device atomic_uint *rec_scratch_u32 [[buffer(11)]],                      \
      device atomic_uint *done_buf [[buffer(12)]],                             \
      constant GdnLayerParams &params [[buffer(13)]],                          \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg_position [[threadgroup_position_in_grid]]) {                    \
    threadgroup float tg_q[128];                                               \
    threadgroup float tg_k[128];                                               \
    threadgroup float tg_v[V_SZ];                                              \
    threadgroup float tg_rec[REC_SZ];                                          \
    threadgroup float tg_meta[2];                                              \
    threadgroup uint tg_is_last_head;                                          \
    gdn_t1_conv_recurrent_norm_gate_inplace_impl<true, true, SIGMOID, SLICES>( \
        qkv, conv_weight, history, a, b, a_log, dt_bias, state, z,             \
        norm_weight, nullptr, output_f16, rec_scratch_u32, done_buf, params,   \
        tg_q, tg_k, tg_v, tg_rec, tg_meta, tg_is_last_head, lane, sg,          \
        tg_position);                                                          \
  }

DEFINE_QWEN4_GDN_T1_INPLACE_BF16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s1, true, 1u, 512,
    128, 128)
DEFINE_QWEN4_GDN_T1_INPLACE_BF16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s4, true, 4u, 128, 32,
    1)
DEFINE_QWEN4_GDN_T1_INPLACE_BF16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s8, true, 8u, 128, 16,
    1)
DEFINE_QWEN4_GDN_T1_INPLACE_BF16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_silu_s1, false, 1u,
    512, 128, 128)
DEFINE_QWEN4_GDN_T1_INPLACE_BF16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_silu_s4, false, 4u,
    128, 32, 1)
DEFINE_QWEN4_GDN_T1_INPLACE_BF16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_silu_s8, false, 8u,
    128, 16, 1)

DEFINE_QWEN4_GDN_T1_INPLACE_F16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s1_f16, true, 1u, 512,
    128, 128)
DEFINE_QWEN4_GDN_T1_INPLACE_F16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s4_f16, true, 4u, 128,
    32, 1)
DEFINE_QWEN4_GDN_T1_INPLACE_F16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s8_f16, true, 8u, 128,
    16, 1)
DEFINE_QWEN4_GDN_T1_INPLACE_F16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_silu_s1_f16, false,
    1u, 512, 128, 128)
DEFINE_QWEN4_GDN_T1_INPLACE_F16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_silu_s4_f16, false,
    4u, 128, 32, 1)
DEFINE_QWEN4_GDN_T1_INPLACE_F16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_silu_s8_f16, false,
    8u, 128, 16, 1)

#undef DEFINE_QWEN4_GDN_T1_INPLACE_BF16
#undef DEFINE_QWEN4_GDN_T1_INPLACE_F16

// ============================================================================
// Stage-3 Node P4a-1 (FP32) & P4a-2 (IEEE FP16) 1-Dispatch GDN T=1 Mega-Kernel:
// - 128 B (32 uint32) per-head stride on `done_buf` -> 0 cross-head 2-die
//   UltraFusion SLC false-sharing across 80 GPU cores!
// - 128 B (32 uint32) per-(head, slice) stride on `rec_scratch_u32` -> 0
//   cross-slice cache-line / SLC-sector contention for both s4 and s8!
// - Single producer `threadgroup_barrier(mem_device)` + release/acq_rel atomic
//   fan-in (eliminates back-to-back all-thread `seq_cst` device fences!).
// - Vectorized 128-bit `float4` (FP32) / 64-bit `half4` (FP16) state I/O with
//   first 4-row state loads hoisted BEFORE `conv_silu` + `threadgroup_barrier`,
//   and register-resident Q/K L2-norm (0 `simdgroup_barrier`s, 0 dynamic
//   `simd_shuffle`s, 0 AIR allocas / 0 B spill!).
// ============================================================================
template <bool OutF16, bool Qwen4L2, bool SigmoidGate, uint Slices,
          typename StateT>
inline void gdn_t1_conv_recurrent_norm_gate_inplace_p4_impl(
    device const bfloat *qkv,
    device const bfloat *conv_weight,
    device bfloat *history,
    device const bfloat *a,
    device const bfloat *b,
    device const bfloat *a_log,
    device const bfloat *dt_bias,
    device StateT *state,
    device const bfloat *z,
    device const bfloat *norm_weight,
    device bfloat *out_bf16,
    device half *out_f16,
    device atomic_uint *rec_scratch_u32,
    device atomic_uint *done_buf,
    constant GdnLayerParams &params,
    threadgroup float4 *tg_q4,
    threadgroup float4 *tg_k4,
    threadgroup float *tg_v,
    threadgroup float *tg_rec,
    threadgroup float *tg_meta,
    threadgroup uint &tg_is_last_head,
    uint lane,
    uint sg,
    uint3 tg_position) {
  static_assert(Slices == 1u || Slices == 4u || Slices == 8u || Slices == 16u,
                "Slices must be 1, 4, 8, or 16");
  constexpr uint kNumSg = (Slices == 1u) ? 16u : 4u;
  constexpr uint kRowsPerTg = 128u / Slices;
  constexpr uint kRowsPerSg = kRowsPerTg / kNumSg;
  const uint slice = (Slices == 1u) ? 0u : tg_position.x;
  const uint value_head = tg_position.y;
  if (value_head >= params.value_heads || slice >= Slices) {
    return;
  }
  const ulong value_width = ulong(params.value_heads) * 128ul;
  if (params.tokens == 0u) {
    if constexpr (OutF16) {
      if (slice == 0u) {
        if constexpr (Slices == 1u) {
          if (sg < 8u) {
            device half *dst_row =
                out_f16 + ulong(sg) * value_width + ulong(value_head) * 128ul;
            for (uint feature = lane; feature < 128u; feature += 32u) {
              dst_row[feature] = half(0.0h);
            }
          }
        } else {
          for (uint r = sg; r < 8u; r += 4u) {
            device half *dst_row =
                out_f16 + ulong(r) * value_width + ulong(value_head) * 128ul;
            for (uint feature = lane; feature < 128u; feature += 32u) {
              dst_row[feature] = half(0.0h);
            }
          }
        }
      }
    }
    return;
  }

  const uint repeat = params.value_heads / params.key_heads;
  const uint key_head = value_head / repeat;
  const uint key_width = params.key_heads * 128u;
  const ulong q_head_offset = ulong(key_head) * 128ul;
  const ulong k_head_offset = ulong(key_width) + q_head_offset;
  const ulong v_head_offset =
      ulong(2u * key_width) + ulong(value_head) * 128ul;
  const uint slice_row0 = slice * kRowsPerTg;
  const uint r_tg0 = sg * kRowsPerSg;
  const uint row_base0 = value_head * 128u + slice_row0 + r_tg0;
  const ulong st_col = ulong(lane) * 4ul;

  // Software-pipelined 2-row prefetch: issue first 2 coalesced 128-bit float4 /
  // 64-bit half4 state loads BEFORE conv_silu + threadgroup_barrier (keeps peak
  // GPRs <= 64 for maximum Apple Silicon AGX occupancy while hiding DRAM latency!).
  float4 r0_s = gdn_load_state4(state + ulong(row_base0 + 0u) * 128ul + st_col);
  float4 r1_s = gdn_load_state4(state + ulong(row_base0 + 1u) * 128ul + st_col);

  const float inverse_scale = rsqrt(128.0f);

  if (sg == 0u) {
    const float4 q4 = gdn_conv_silu_vec4_128ch_reg<Qwen4L2>(
        qkv, conv_weight, history, params.conv_width, q_head_offset, lane);
    if constexpr (Qwen4L2) {
      float query_square = float(bfloat(q4.x * q4.x));
      query_square += float(bfloat(q4.y * q4.y));
      query_square += float(bfloat(q4.z * q4.z));
      query_square += float(bfloat(q4.w * q4.w));
      const float query_inverse = gdn_round_bf16(
          rsqrt(gdn_round_bf16(gdn_round_bf16(simd_sum(query_square)) + 1.e-6f)));
      const float inv_s = gdn_round_bf16(inverse_scale);
      tg_q4[lane] = float4(
          gdn_round_bf16(gdn_round_bf16(q4.x * query_inverse) * inv_s),
          gdn_round_bf16(gdn_round_bf16(q4.y * query_inverse) * inv_s),
          gdn_round_bf16(gdn_round_bf16(q4.z * query_inverse) * inv_s),
          gdn_round_bf16(gdn_round_bf16(q4.w * query_inverse) * inv_s));
    } else {
      float query_square = fma(q4.x, q4.x, 0.0f);
      query_square = fma(q4.y, q4.y, query_square);
      query_square = fma(q4.z, q4.z, query_square);
      query_square = fma(q4.w, q4.w, query_square);
      const float query_inverse =
          rsqrt(simd_sum(query_square) / 128.0f + 1.0e-6f);
      tg_q4[lane] = q4 * (query_inverse * inverse_scale * inverse_scale);
    }
  } else if (sg == 1u) {
    const float4 k4 = gdn_conv_silu_vec4_128ch_reg<Qwen4L2>(
        qkv, conv_weight, history, params.conv_width, k_head_offset, lane);
    if constexpr (Qwen4L2) {
      float key_square = float(bfloat(k4.x * k4.x));
      key_square += float(bfloat(k4.y * k4.y));
      key_square += float(bfloat(k4.z * k4.z));
      key_square += float(bfloat(k4.w * k4.w));
      const float key_inverse = gdn_round_bf16(
          rsqrt(gdn_round_bf16(gdn_round_bf16(simd_sum(key_square)) + 1.e-6f)));
      tg_k4[lane] = float4(
          float(bfloat(k4.x * key_inverse)),
          float(bfloat(k4.y * key_inverse)),
          float(bfloat(k4.z * key_inverse)),
          float(bfloat(k4.w * key_inverse)));
    } else {
      float key_square = fma(k4.x, k4.x, 0.0f);
      key_square = fma(k4.y, k4.y, key_square);
      key_square = fma(k4.z, k4.z, key_square);
      key_square = fma(k4.w, k4.w, key_square);
      const float key_inverse = rsqrt(simd_sum(key_square) / 128.0f + 1.0e-6f);
      tg_k4[lane] = k4 * (key_inverse * inverse_scale);
    }
  } else if (sg == 2u) {
    if (lane < (kRowsPerTg / 4u)) {
      const float4 out_f = gdn_conv_silu_vec4_128ch_reg<Qwen4L2>(
          qkv, conv_weight, history, params.conv_width,
          v_head_offset + ulong(slice_row0), lane);
      const uint base = lane * 4u;
      tg_v[base + 0u] = out_f.x;
      tg_v[base + 1u] = out_f.y;
      tg_v[base + 2u] = out_f.z;
      tg_v[base + 3u] = out_f.w;
    }
  } else if (sg == 3u && lane == 0u) {
    float activation = float(a[value_head]) + float(dt_bias[value_head]);
    if constexpr (Qwen4L2) {
      activation = float(bfloat(activation));
    }
    const float softplus =
        activation > 20.0f ? activation : log(1.0f + exp(activation));
    const float neg_exp_a = -exp(float(a_log[value_head]));
    tg_meta[0] =
        exp(neg_exp_a * (Qwen4L2 ? float(bfloat(softplus)) : softplus));
    float beta_v = 1.0f / (1.0f + exp(-float(b[value_head])));
    if constexpr (Qwen4L2) {
      beta_v = float(bfloat(beta_v));
    }
    tg_meta[1] = beta_v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float decay = tg_meta[0];
  const float beta = tg_meta[1];
  const float4 nk = tg_k4[lane];
  const float4 nq = tg_q4[lane];
  const ulong slice_rec_u32_base =
      (ulong(value_head) * ulong(Slices) + ulong(slice)) * 32ul;

  auto step_row = [&](thread float4 &s, float v_val) -> bfloat {
    s *= decay;
    float mem = fma(s.x, nk.x, 0.0f);
    mem = fma(s.y, nk.y, mem);
    mem = fma(s.z, nk.z, mem);
    mem = fma(s.w, nk.w, mem);
    const float delta = (v_val - simd_sum(mem)) * beta;
    s = fma(nk, float4(delta), s);
    float proj = fma(s.x, nq.x, 0.0f);
    proj = fma(s.y, nq.y, proj);
    proj = fma(s.z, nq.z, proj);
    proj = fma(s.w, nq.w, proj);
    return bfloat(simd_sum(proj));
  };

  // Compact 2-row software-pipelined recurrence loop (`r0_s, r1_s` = 8 floats peak!):
  // Each iteration computes+stores rows (b, b+1) while prefetching (b+2, b+3) into
  // the freed registers, keeping total GPRs <= 64 across s1, s4, and s8!
  for (uint base2 = 0u; base2 < kRowsPerSg; base2 += 2u) {
    const uint r_tg = r_tg0 + base2;
    const uint row_b = row_base0 + base2;
    const bfloat p0_bf = step_row(r0_s, tg_v[r_tg + 0u]);
    gdn_store_state4(state + ulong(row_b + 0u) * 128ul + st_col, r0_s);
    if (base2 + 2u < kRowsPerSg) {
      r0_s = gdn_load_state4(state + ulong(row_b + 2u) * 128ul + st_col);
    }
    const bfloat p1_bf = step_row(r1_s, tg_v[r_tg + 1u]);
    gdn_store_state4(state + ulong(row_b + 1u) * 128ul + st_col, r1_s);
    if (base2 + 2u < kRowsPerSg) {
      r1_s = gdn_load_state4(state + ulong(row_b + 3u) * 128ul + st_col);
    }
    if (lane == 0u) {
      if constexpr (Slices == 1u) {
        tg_rec[r_tg + 0u] = float(p0_bf);
        tg_rec[r_tg + 1u] = float(p1_bf);
      } else {
        const uint u0 = uint(as_type<ushort>(p0_bf)) |
                        (uint(as_type<ushort>(p1_bf)) << 16u);
        atomic_store_explicit(
            &rec_scratch_u32[slice_rec_u32_base + (r_tg >> 1u)], u0,
            memory_order_relaxed);
      }
    }
  }

  // 128 B-padded cache-line-isolated Level-1 head completion barrier:
  if constexpr (Slices > 1u) {
    threadgroup_barrier(mem_flags::mem_device);
    if (sg == 0u && lane == 0u) {
      device atomic_uint *head_done = &done_buf[ulong(value_head) * 32ul];
#if defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
      const uint prev_h = atomic_fetch_add_explicit(
          head_done, 1u, memory_order_acq_rel, mem_flags::mem_device);
#else
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                          thread_scope_device);
      const uint prev_h =
          atomic_fetch_add_explicit(head_done, 1u, memory_order_relaxed);
#endif
      if (prev_h == Slices - 1u) {
        atomic_store_explicit(head_done, 0u, memory_order_relaxed);
        tg_is_last_head = 1u;
      } else {
        tg_is_last_head = 0u;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last_head == 0u) {
      return;
    }
#if !defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
    if (sg == 0u) {
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                          thread_scope_device);
    }
#endif
  } else {
    (void)tg_is_last_head;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  }

  // Elected last TG of `value_head`: all 4 SGs run in parallel:
  //   sg 0: RMSNorm_128 + Sigmoid/SiLU gate -> output (0 local arrays / allocas)
  //   sg 1: exclusive V-head history shift (0 atomics!)
  //   sg 2: Level-2 128 B-padded Q/K-head fan-in & in-place history shift
  //   sg 3 (or sg 3..9 for S=1): F16 pad-row zeroing when OutF16
  if (sg == 0u) {
    constexpr uint kSliceShift =
        (Slices == 4u) ? 5u : ((Slices == 8u) ? 4u : 3u);
    constexpr uint kSliceMask = kRowsPerTg - 1u;
    const ulong head_slice0 = ulong(value_head) * ulong(Slices);
    auto load_rec = [&](uint feature) -> float {
      if constexpr (Slices == 1u) {
        return tg_rec[feature];
      } else {
        const uint sl = feature >> kSliceShift;
        const uint off = (feature & kSliceMask) >> 1u;
        const uint u = atomic_load_explicit(
            &rec_scratch_u32[(head_slice0 + ulong(sl)) * 32ul + ulong(off)],
            memory_order_relaxed);
        return float(
            as_type<bfloat>(ushort((feature & 1u) ? (u >> 16u) : (u & 0xFFFFu))));
      }
    };
    const float rv0 = load_rec(lane + 0u);
    const float rv1 = load_rec(lane + 32u);
    const float rv2 = load_rec(lane + 64u);
    const float rv3 = load_rec(lane + 96u);
    float square_sum = fma(rv0, rv0, 0.0f);
    square_sum = fma(rv1, rv1, square_sum);
    square_sum = fma(rv2, rv2, square_sum);
    square_sum = fma(rv3, rv3, square_sum);
    const float inverse =
        rsqrt(simd_sum(square_sum) / 128.0f + params.epsilon);
    device const bfloat *gate = z + ulong(value_head) * 128ul;
    auto write_feat = [&](uint feature, float rv) {
      const float gate_value = float(gate[feature]);
      const float normalized = rv * inverse * float(norm_weight[feature]);
      const float gated_val =
          SigmoidGate
              ? (float(bfloat(normalized)) / (1.0f + exp(-gate_value)))
              : (normalized * gate_value / (1.0f + exp(-gate_value)));
      if constexpr (OutF16) {
        const float gated = float(bfloat(gated_val));
        out_f16[ulong(value_head) * 128ul + feature] =
            half(clamp(gated, -65504.0f, 65504.0f));
      } else {
        out_bf16[ulong(value_head) * 128ul + feature] = bfloat(gated_val);
      }
    };
    write_feat(lane + 0u, rv0);
    write_feat(lane + 32u, rv1);
    write_feat(lane + 64u, rv2);
    write_feat(lane + 96u, rv3);
  } else if (sg == 1u) {
    gdn_shift_history_128ch_sg(history, qkv, params.conv_width, v_head_offset,
                               lane);
  } else if (sg == 2u) {
    uint is_last_qk = (repeat == 1u) ? 1u : 0u;
    if (repeat > 1u) {
      if (lane == 0u) {
        device atomic_uint *qk_done =
            &done_buf[ulong(params.value_heads + key_head) * 32ul];
#if defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
        const uint prev_qk = atomic_fetch_add_explicit(
            qk_done, 1u, memory_order_acq_rel, mem_flags::mem_device);
#else
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                            thread_scope_device);
        const uint prev_qk =
            atomic_fetch_add_explicit(qk_done, 1u, memory_order_relaxed);
#endif
        if (prev_qk == repeat - 1u) {
          atomic_store_explicit(qk_done, 0u, memory_order_relaxed);
          is_last_qk = 1u;
        }
      }
      is_last_qk = simd_broadcast_first(is_last_qk);
#if !defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
      if (is_last_qk != 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                            thread_scope_device);
      }
#endif
    }
    if (is_last_qk != 0u) {
      gdn_shift_history_128ch_sg(history, qkv, params.conv_width, q_head_offset,
                                 lane);
      gdn_shift_history_128ch_sg(history, qkv, params.conv_width, k_head_offset,
                                 lane);
    }
  } else if constexpr (OutF16) {
    if constexpr (Slices == 1u) {
      if (sg >= 3u && sg < 10u) {
        device half *dst_pad = out_f16 + ulong(sg - 2u) * value_width +
                               ulong(value_head) * 128ul;
        for (uint feature = lane; feature < 128u; feature += 32u) {
          dst_pad[feature] = half(0.0h);
        }
      }
    } else if (sg == 3u) {
      for (uint r = 1u; r < 8u; ++r) {
        device half *dst_pad =
            out_f16 + ulong(r) * value_width + ulong(value_head) * 128ul;
        for (uint feature = lane; feature < 128u; feature += 32u) {
          dst_pad[feature] = half(0.0h);
        }
      }
    }
  }
}

#define DEFINE_QWEN4_GDN_T1_INPLACE_P4_BF16(NAME, SIGMOID, SLICES, MAX_T,      \
                                            V_SZ, REC_SZ, STATE_T)             \
  [[max_total_threads_per_threadgroup(MAX_T)]]                                 \
  kernel void NAME(                                                            \
      device const bfloat *qkv [[buffer(0)]],                                  \
      device const bfloat *conv_weight [[buffer(1)]],                          \
      device bfloat *history [[buffer(2)]],                                    \
      device const bfloat *a [[buffer(3)]],                                    \
      device const bfloat *b [[buffer(4)]],                                    \
      device const bfloat *a_log [[buffer(5)]],                                \
      device const bfloat *dt_bias [[buffer(6)]],                              \
      device STATE_T *state [[buffer(7)]],                                     \
      device const bfloat *z [[buffer(8)]],                                    \
      device const bfloat *norm_weight [[buffer(9)]],                          \
      device bfloat *output [[buffer(10)]],                                    \
      device atomic_uint *rec_scratch_u32 [[buffer(11)]],                      \
      device atomic_uint *done_buf [[buffer(12)]],                             \
      constant GdnLayerParams &params [[buffer(13)]],                          \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg_position [[threadgroup_position_in_grid]]) {                    \
    threadgroup float4 tg_q4[32];                                              \
    threadgroup float4 tg_k4[32];                                              \
    threadgroup float tg_v[V_SZ];                                              \
    threadgroup float tg_rec[REC_SZ];                                          \
    threadgroup float tg_meta[2];                                              \
    threadgroup uint tg_is_last_head;                                          \
    gdn_t1_conv_recurrent_norm_gate_inplace_p4_impl<false, true, SIGMOID,      \
                                                    SLICES, STATE_T>(          \
        qkv, conv_weight, history, a, b, a_log, dt_bias, state, z,             \
        norm_weight, output, nullptr, rec_scratch_u32, done_buf, params,       \
        tg_q4, tg_k4, tg_v, tg_rec, tg_meta, tg_is_last_head, lane, sg,        \
        tg_position);                                                          \
  }

#define DEFINE_QWEN4_GDN_T1_INPLACE_P4_F16(NAME, SIGMOID, SLICES, MAX_T, V_SZ, \
                                           REC_SZ, STATE_T)                    \
  [[max_total_threads_per_threadgroup(MAX_T)]]                                 \
  kernel void NAME(                                                            \
      device const bfloat *qkv [[buffer(0)]],                                  \
      device const bfloat *conv_weight [[buffer(1)]],                          \
      device bfloat *history [[buffer(2)]],                                    \
      device const bfloat *a [[buffer(3)]],                                    \
      device const bfloat *b [[buffer(4)]],                                    \
      device const bfloat *a_log [[buffer(5)]],                                \
      device const bfloat *dt_bias [[buffer(6)]],                              \
      device STATE_T *state [[buffer(7)]],                                     \
      device const bfloat *z [[buffer(8)]],                                    \
      device const bfloat *norm_weight [[buffer(9)]],                          \
      device half *output_f16 [[buffer(10)]],                                  \
      device atomic_uint *rec_scratch_u32 [[buffer(11)]],                      \
      device atomic_uint *done_buf [[buffer(12)]],                             \
      constant GdnLayerParams &params [[buffer(13)]],                          \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg_position [[threadgroup_position_in_grid]]) {                    \
    threadgroup float4 tg_q4[32];                                              \
    threadgroup float4 tg_k4[32];                                              \
    threadgroup float tg_v[V_SZ];                                              \
    threadgroup float tg_rec[REC_SZ];                                          \
    threadgroup float tg_meta[2];                                              \
    threadgroup uint tg_is_last_head;                                          \
    gdn_t1_conv_recurrent_norm_gate_inplace_p4_impl<true, true, SIGMOID,       \
                                                    SLICES, STATE_T>(          \
        qkv, conv_weight, history, a, b, a_log, dt_bias, state, z,             \
        norm_weight, nullptr, output_f16, rec_scratch_u32, done_buf, params,   \
        tg_q4, tg_k4, tg_v, tg_rec, tg_meta, tg_is_last_head, lane, sg,        \
        tg_position);                                                          \
  }

// P4a-1 FP32 State (128 B-padded done_buf & rec_scratch + float4 prefetch):
DEFINE_QWEN4_GDN_T1_INPLACE_P4_BF16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s1_p4, true, 1u, 512,
    128, 128, float)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_BF16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s4_p4, true, 4u, 128,
    32, 1, float)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_BF16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s8_p4, true, 8u, 128,
    16, 1, float)
// [MODEL:Qwen4-35B-A3B] s16_p4 (16 state slices x 32 heads = 512 TGs) saturates 80-core M5 Ultra on T=1 GDN
DEFINE_QWEN4_GDN_T1_INPLACE_P4_BF16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s16_p4, true, 16u,
    128, 8, 1, float)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_BF16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_silu_s1_p4, false, 1u,
    512, 128, 128, float)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_BF16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_silu_s4_p4, false, 4u,
    128, 32, 1, float)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_BF16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_silu_s8_p4, false, 8u,
    128, 16, 1, float)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_BF16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_silu_s16_p4, false,
    16u, 128, 8, 1, float)

DEFINE_QWEN4_GDN_T1_INPLACE_P4_F16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s1_f16_p4, true, 1u,
    512, 128, 128, float)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_F16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s4_f16_p4, true, 4u,
    128, 32, 1, float)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_F16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s8_f16_p4, true, 8u,
    128, 16, 1, float)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_F16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s16_f16_p4, true, 16u,
    128, 8, 1, float)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_F16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_silu_s1_f16_p4, false,
    1u, 512, 128, 128, float)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_F16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_silu_s4_f16_p4, false,
    4u, 128, 32, 1, float)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_F16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_silu_s8_f16_p4, false,
    8u, 128, 16, 1, float)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_F16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_silu_s16_f16_p4,
    false, 16u, 128, 8, 1, float)

// P4a-2 IEEE FP16 State (half4 storage + FP32 register accumulation):
DEFINE_QWEN4_GDN_T1_INPLACE_P4_BF16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s1_f16state, true, 1u,
    512, 128, 128, half)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_BF16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s4_f16state, true, 4u,
    128, 32, 1, half)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_BF16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s8_f16state, true, 8u,
    128, 16, 1, half)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_BF16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s16_f16state, true,
    16u, 128, 8, 1, half)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_BF16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_silu_s1_f16state,
    false, 1u, 512, 128, 128, half)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_BF16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_silu_s4_f16state,
    false, 4u, 128, 32, 1, half)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_BF16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_silu_s8_f16state,
    false, 8u, 128, 16, 1, half)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_BF16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_silu_s16_f16state,
    false, 16u, 128, 8, 1, half)

DEFINE_QWEN4_GDN_T1_INPLACE_P4_F16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s1_f16_f16state, true,
    1u, 512, 128, 128, half)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_F16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s4_f16_f16state, true,
    4u, 128, 32, 1, half)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_F16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s8_f16_f16state, true,
    8u, 128, 16, 1, half)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_F16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s16_f16_f16state,
    true, 16u, 128, 8, 1, half)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_F16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_silu_s1_f16_f16state,
    false, 1u, 512, 128, 128, half)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_F16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_silu_s4_f16_f16state,
    false, 4u, 128, 32, 1, half)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_F16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_silu_s8_f16_f16state,
    false, 8u, 128, 16, 1, half)
DEFINE_QWEN4_GDN_T1_INPLACE_P4_F16(
    omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_silu_s16_f16_f16state,
    false, 16u, 128, 8, 1, half)

#undef DEFINE_QWEN4_GDN_T1_INPLACE_P4_BF16
#undef DEFINE_QWEN4_GDN_T1_INPLACE_P4_F16

// [MODEL:Qwen3.8-27B] Standard (Qwen4L2=false, SigmoidGate=false) 80-core sliced
// T=1 P4a-1 (FP32) & P4a-2 (IEEE FP16) GDN mega-kernels (`hv=48, kh=16, repeat=3`).
#define DEFINE_STD_GDN_T1_INPLACE_P4_BF16(NAME, SLICES, MAX_T, V_SZ, REC_SZ,  \
                                          STATE_T)                            \
  [[max_total_threads_per_threadgroup(MAX_T)]]                                \
  kernel void NAME(                                                           \
      device const bfloat *qkv [[buffer(0)]],                                 \
      device const bfloat *conv_weight [[buffer(1)]],                         \
      device bfloat *history [[buffer(2)]],                                   \
      device const bfloat *a [[buffer(3)]],                                   \
      device const bfloat *b [[buffer(4)]],                                   \
      device const bfloat *a_log [[buffer(5)]],                               \
      device const bfloat *dt_bias [[buffer(6)]],                             \
      device STATE_T *state [[buffer(7)]],                                    \
      device const bfloat *z [[buffer(8)]],                                   \
      device const bfloat *norm_weight [[buffer(9)]],                         \
      device bfloat *output [[buffer(10)]],                                   \
      device atomic_uint *rec_scratch_u32 [[buffer(11)]],                     \
      device atomic_uint *done_buf [[buffer(12)]],                            \
      constant GdnLayerParams &params [[buffer(13)]],                         \
      uint lane [[thread_index_in_simdgroup]],                                \
      uint sg [[simdgroup_index_in_threadgroup]],                             \
      uint3 tg_position [[threadgroup_position_in_grid]]) {                   \
    threadgroup float4 tg_q4[32];                                             \
    threadgroup float4 tg_k4[32];                                             \
    threadgroup float tg_v[V_SZ];                                             \
    threadgroup float tg_rec[REC_SZ];                                         \
    threadgroup float tg_meta[2];                                             \
    threadgroup uint tg_is_last_head;                                         \
    gdn_t1_conv_recurrent_norm_gate_inplace_p4_impl<false, false, false,    \
                                                    SLICES, STATE_T>(         \
        qkv, conv_weight, history, a, b, a_log, dt_bias, state, z,            \
        norm_weight, output, nullptr, rec_scratch_u32, done_buf, params,      \
        tg_q4, tg_k4, tg_v, tg_rec, tg_meta, tg_is_last_head, lane, sg,       \
        tg_position);                                                         \
  }

#define DEFINE_STD_GDN_T1_INPLACE_P4_F16(NAME, SLICES, MAX_T, V_SZ, REC_SZ,   \
                                         STATE_T)                             \
  [[max_total_threads_per_threadgroup(MAX_T)]]                                \
  kernel void NAME(                                                           \
      device const bfloat *qkv [[buffer(0)]],                                 \
      device const bfloat *conv_weight [[buffer(1)]],                         \
      device bfloat *history [[buffer(2)]],                                   \
      device const bfloat *a [[buffer(3)]],                                   \
      device const bfloat *b [[buffer(4)]],                                   \
      device const bfloat *a_log [[buffer(5)]],                               \
      device const bfloat *dt_bias [[buffer(6)]],                             \
      device STATE_T *state [[buffer(7)]],                                    \
      device const bfloat *z [[buffer(8)]],                                   \
      device const bfloat *norm_weight [[buffer(9)]],                         \
      device half *output_f16 [[buffer(10)]],                                 \
      device atomic_uint *rec_scratch_u32 [[buffer(11)]],                     \
      device atomic_uint *done_buf [[buffer(12)]],                            \
      constant GdnLayerParams &params [[buffer(13)]],                         \
      uint lane [[thread_index_in_simdgroup]],                                \
      uint sg [[simdgroup_index_in_threadgroup]],                             \
      uint3 tg_position [[threadgroup_position_in_grid]]) {                   \
    threadgroup float4 tg_q4[32];                                             \
    threadgroup float4 tg_k4[32];                                             \
    threadgroup float tg_v[V_SZ];                                             \
    threadgroup float tg_rec[REC_SZ];                                         \
    threadgroup float tg_meta[2];                                             \
    threadgroup uint tg_is_last_head;                                         \
    gdn_t1_conv_recurrent_norm_gate_inplace_p4_impl<true, false, false,     \
                                                    SLICES, STATE_T>(         \
        qkv, conv_weight, history, a, b, a_log, dt_bias, state, z,            \
        norm_weight, nullptr, output_f16, rec_scratch_u32, done_buf, params,  \
        tg_q4, tg_k4, tg_v, tg_rec, tg_meta, tg_is_last_head, lane, sg,       \
        tg_position);                                                         \
  }

DEFINE_STD_GDN_T1_INPLACE_P4_BF16(
    omlx_m5_gdn_t1_conv_recurrent_norm_gate_inplace_s1_p4, 1u, 512, 128, 128,
    float)
DEFINE_STD_GDN_T1_INPLACE_P4_BF16(
    omlx_m5_gdn_t1_conv_recurrent_norm_gate_inplace_s4_p4, 4u, 128, 32, 1,
    float)
DEFINE_STD_GDN_T1_INPLACE_P4_BF16(
    omlx_m5_gdn_t1_conv_recurrent_norm_gate_inplace_s8_p4, 8u, 128, 16, 1,
    float)
DEFINE_STD_GDN_T1_INPLACE_P4_BF16(
    omlx_m5_gdn_t1_conv_recurrent_norm_gate_inplace_s16_p4, 16u, 128, 8, 1,
    float)

DEFINE_STD_GDN_T1_INPLACE_P4_F16(
    omlx_m5_gdn_t1_conv_recurrent_norm_gate_inplace_s1_f16_p4, 1u, 512, 128,
    128, float)
DEFINE_STD_GDN_T1_INPLACE_P4_F16(
    omlx_m5_gdn_t1_conv_recurrent_norm_gate_inplace_s4_f16_p4, 4u, 128, 32, 1,
    float)
DEFINE_STD_GDN_T1_INPLACE_P4_F16(
    omlx_m5_gdn_t1_conv_recurrent_norm_gate_inplace_s8_f16_p4, 8u, 128, 16, 1,
    float)
DEFINE_STD_GDN_T1_INPLACE_P4_F16(
    omlx_m5_gdn_t1_conv_recurrent_norm_gate_inplace_s16_f16_p4, 16u, 128, 8, 1,
    float)

DEFINE_STD_GDN_T1_INPLACE_P4_BF16(
    omlx_m5_gdn_t1_conv_recurrent_norm_gate_inplace_s1_f16state, 1u, 512, 128,
    128, half)
DEFINE_STD_GDN_T1_INPLACE_P4_BF16(
    omlx_m5_gdn_t1_conv_recurrent_norm_gate_inplace_s4_f16state, 4u, 128, 32, 1,
    half)
DEFINE_STD_GDN_T1_INPLACE_P4_BF16(
    omlx_m5_gdn_t1_conv_recurrent_norm_gate_inplace_s8_f16state, 8u, 128, 16, 1,
    half)
DEFINE_STD_GDN_T1_INPLACE_P4_BF16(
    omlx_m5_gdn_t1_conv_recurrent_norm_gate_inplace_s16_f16state, 16u, 128, 8,
    1, half)

DEFINE_STD_GDN_T1_INPLACE_P4_F16(
    omlx_m5_gdn_t1_conv_recurrent_norm_gate_inplace_s1_f16_f16state, 1u, 512,
    128, 128, half)
DEFINE_STD_GDN_T1_INPLACE_P4_F16(
    omlx_m5_gdn_t1_conv_recurrent_norm_gate_inplace_s4_f16_f16state, 4u, 128,
    32, 1, half)
DEFINE_STD_GDN_T1_INPLACE_P4_F16(
    omlx_m5_gdn_t1_conv_recurrent_norm_gate_inplace_s8_f16_f16state, 8u, 128,
    16, 1, half)
DEFINE_STD_GDN_T1_INPLACE_P4_F16(
    omlx_m5_gdn_t1_conv_recurrent_norm_gate_inplace_s16_f16_f16state, 16u, 128,
    8, 1, half)

#undef DEFINE_STD_GDN_T1_INPLACE_P4_BF16
#undef DEFINE_STD_GDN_T1_INPLACE_P4_F16

// ============================================================================
// Stage-4 Node P5a: 1-Dispatch Qwen4 GDN Speculative Verify Mega-Kernel (`T=1..8`)
// Replaces 3 dispatches (`conv_silu_vec4_t8_verify_save` + `recurrent_record_4row`
// + `norm_gate`) with 1 dispatch/layer (-72 dispatches, -72 barriers across 36L):
// - Strictly READ-ONLY on committed `state1` (`history`) and `state0` (`state`).
// - Exact `(lane, lane+32, lane+64, lane+96)` L2-norm and recurrence reduction
//   order -> 0-ULP bit-exact on `replay_qkv`, `replay_keys`, `replay_decays`,
//   `replay_deltas`, rollback commit replay (`acc=0..T`), AND `mixer`/`f16_scratch`!
// - Zero duplicate/racing writes to replay buffers: Q/K written exclusively by
//   `(slice == 0 && (value_head % repeat) == 0)`; V written exclusively by
//   `(value_head, slice)`; decays by `slice == 0`; deltas by `(vh, slice, sg)`.
// - Compact `ushort` BF16 TG SRAM (`~4.6 KiB` for `s4`, `~4.4 KiB` for `s8`),
//   2-row register recurrence (`GPR <= 64`, `0 B` spill, `0` allocas, `0` dynamic
//   `simd_shuffle`s), 128 B-padded `done_buf` & `rec_scratch_u32` (self-resetting).
// - Supports both FP32 (`float`) and IEEE FP16 (`half`, per-token quantization)
//   recurrent state, `Sigmoid` and `SiLU` gates, and `BF16` and `F16` (`mp=8`) out.
// ============================================================================
template <bool RoundConv = true>
__attribute__((always_inline))
inline void gdn_verify_conv_silu_vec4_t8_to_tg(
    device const bfloat *qkv,
    device const bfloat *conv_weight,
    device const bfloat *history,
    device bfloat *replay_qkv,
    bool write_replay_qkv,
    uint conv_width,
    uint tokens,
    ulong ch_base,
    uint lane,
    threadgroup float *tg_dst,
    uint tg_row_stride,
    uint tok0 = 0u) {
  const ulong ch0 = ch_base + ulong(lane) * 4ul;
  device const bfloat4 *wp =
      reinterpret_cast<device const bfloat4 *>(conv_weight + ch0 * 4ul);
  const bfloat4 c0 = wp[0];
  const bfloat4 c1 = wp[1];
  const bfloat4 c2 = wp[2];
  const bfloat4 c3 = wp[3];
  const ulong cw = ulong(conv_width);
  bfloat4 xm3 = (tok0 == 0u)
                    ? *reinterpret_cast<device const bfloat4 *>(history + 0ul * cw + ch0)
                    : *reinterpret_cast<device const bfloat4 *>(qkv + ulong(tok0 - 3u) * cw + ch0);
  bfloat4 xm2 = (tok0 == 0u)
                    ? *reinterpret_cast<device const bfloat4 *>(history + 1ul * cw + ch0)
                    : *reinterpret_cast<device const bfloat4 *>(qkv + ulong(tok0 - 2u) * cw + ch0);
  bfloat4 xm1 = (tok0 == 0u)
                    ? *reinterpret_cast<device const bfloat4 *>(history + 2ul * cw + ch0)
                    : *reinterpret_cast<device const bfloat4 *>(qkv + ulong(tok0 - 1u) * cw + ch0);

  for (uint tok = 0u; tok < tokens; ++tok) {
    const ulong off = ulong(tok0 + tok) * cw + ch0;
    const bfloat4 xcur_bf = *reinterpret_cast<device const bfloat4 *>(qkv + off);
    if (write_replay_qkv) {
      *reinterpret_cast<device bfloat4 *>(replay_qkv + off) = xcur_bf;
    }
    float4 sum = fma(float4(xm3),
                     float4(float(c0.x), float(c1.x), float(c2.x), float(c3.x)),
                     float4(0.0f));
    sum = fma(float4(xm2),
              float4(float(c0.y), float(c1.y), float(c2.y), float(c3.y)), sum);
    sum = fma(float4(xm1),
              float4(float(c0.z), float(c1.z), float(c2.z), float(c3.z)), sum);
    sum = fma(float4(xcur_bf),
              float4(float(c0.w), float(c1.w), float(c2.w), float(c3.w)), sum);
    if constexpr (RoundConv) {
      sum = float4(bfloat4(sum));
    }
    const float4 out_f = float4(bfloat4(sum / (1.0f + exp(-sum))));
    *reinterpret_cast<threadgroup float4 *>(
        tg_dst + tok * tg_row_stride + lane * 4u) = out_f;
    xm3 = xm2;
    xm2 = xm1;
    xm1 = xcur_bf;
  }
}

template <bool OutF16, bool Qwen4L2, bool SigmoidGate, uint Slices,
          typename StateT>
__attribute__((always_inline))
inline void gdn_verify_t8_mega_impl(
    device const bfloat *qkv,
    device const bfloat *conv_weight,
    device const bfloat *history,
    device const bfloat *a,
    device const bfloat *b,
    device const bfloat *a_log,
    device const bfloat *dt_bias,
    device const StateT *state,
    device const bfloat *z,
    device const bfloat *norm_weight,
    device bfloat *out_bf16,
    device half *out_f16,
    device bfloat *replay_qkv,
    device float *replay_keys,
    device float *replay_decays,
    device float *replay_deltas,
    device atomic_uint *rec_scratch_u32,
    device atomic_uint *done_buf,
    constant GdnLayerParams &params,
    threadgroup float *tg_q,
    threadgroup float *tg_k,
    threadgroup float *tg_v,
    threadgroup float *tg_decay,
    threadgroup float *tg_beta,
    threadgroup uint &tg_is_last_head,
    uint lane,
    uint sg,
    uint3 tg_position) {
  constexpr uint kNumSg = 4u;
  constexpr uint kRowsPerTg = 128u / Slices;
  constexpr uint kRowsPerSg = kRowsPerTg / kNumSg;
  constexpr uint kTokRecU32Stride = kRowsPerTg >> 1u;     // 16u (s4), 8u (s8)
  constexpr uint kSliceRecU32Stride = 8u * kTokRecU32Stride; // 128u (512B s4), 64u (256B s8)

  const uint slice = tg_position.x;
  const uint value_head = tg_position.y;
  if (value_head >= params.value_heads || slice >= Slices) {
    return;
  }
  const ulong value_width = ulong(params.value_heads) * 128ul;
  const uint T = min(params.tokens, 8u);
  if (T == 0u) {
    if constexpr (OutF16) {
      if (slice == 0u) {
        for (uint r = sg; r < 8u; r += 4u) {
          device half *dst_row =
              out_f16 + ulong(r) * value_width + ulong(value_head) * 128ul;
          dst_row[lane + 0u] = half(0.0h);
          dst_row[lane + 32u] = half(0.0h);
          dst_row[lane + 64u] = half(0.0h);
          dst_row[lane + 96u] = half(0.0h);
        }
      }
    }
    return;
  }

  const uint repeat = params.value_heads / params.key_heads;
  const uint key_head = value_head / repeat;
  const uint key_width = params.key_heads * 128u;
  const ulong q_head_offset = ulong(key_head) * 128ul;
  const ulong k_head_offset = ulong(key_width) + q_head_offset;
  const ulong v_head_offset =
      ulong(2u * key_width) + ulong(value_head) * 128ul;
  const uint slice_row0 = slice * kRowsPerTg;
  const uint r_tg0 = sg * kRowsPerSg;
  const uint row_base0 = value_head * 128u + slice_row0 + r_tg0;
  const bool save_qk = (slice == 0u) && ((value_head % repeat) == 0u);

  // Software-pipelined prefetch: issue Row 0 state0 loads BEFORE Phase 1 conv + barrier.
  device const StateT *st0 = state + ulong(row_base0 + 0u) * 128ul;
  float r0_s0 = gdn_load_state1(st0 + lane);
  float r0_s1 = gdn_load_state1(st0 + lane + 32u);
  float r0_s2 = gdn_load_state1(st0 + lane + 64u);
  float r0_s3 = gdn_load_state1(st0 + lane + 96u);

  // Phase 1: In-flight Conv1d+SiLU + Q/K L2-norm + exact non-duplicated replay save.
  if (sg == 0u) {
    gdn_verify_conv_silu_vec4_t8_to_tg<Qwen4L2>(
        qkv, conv_weight, history, replay_qkv, save_qk, params.conv_width, T,
        q_head_offset, lane, tg_q, 128u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float inverse_scale = rsqrt(128.0f);
    if constexpr (Qwen4L2) {
      const float inv_s = gdn_round_bf16(inverse_scale);
      for (uint tok = 0u; tok < T; ++tok) {
        const uint row_off = tok * 128u;
        const float q0 = tg_q[row_off + lane];
        const float q1 = tg_q[row_off + lane + 32u];
        const float q2 = tg_q[row_off + lane + 64u];
        const float q3 = tg_q[row_off + lane + 96u];
        float query_square = float(bfloat(q0 * q0));
        query_square += float(bfloat(q1 * q1));
        query_square += float(bfloat(q2 * q2));
        query_square += float(bfloat(q3 * q3));
        const float query_inverse = gdn_round_bf16(
            rsqrt(gdn_round_bf16(gdn_round_bf16(simd_sum(query_square)) + 1.e-6f)));
        tg_q[row_off + lane] =
            gdn_round_bf16(gdn_round_bf16(q0 * query_inverse) * inv_s);
        tg_q[row_off + lane + 32u] =
            gdn_round_bf16(gdn_round_bf16(q1 * query_inverse) * inv_s);
        tg_q[row_off + lane + 64u] =
            gdn_round_bf16(gdn_round_bf16(q2 * query_inverse) * inv_s);
        tg_q[row_off + lane + 96u] =
            gdn_round_bf16(gdn_round_bf16(q3 * query_inverse) * inv_s);
      }
    } else {
      for (uint tok = 0u; tok < T; ++tok) {
        const uint row_off = tok * 128u;
        const float q0 = tg_q[row_off + lane];
        const float q1 = tg_q[row_off + lane + 32u];
        const float q2 = tg_q[row_off + lane + 64u];
        const float q3 = tg_q[row_off + lane + 96u];
        float query_square = fma(q0, q0, 0.0f);
        query_square = fma(q1, q1, query_square);
        query_square = fma(q2, q2, query_square);
        query_square = fma(q3, q3, query_square);
        const float query_inverse =
            rsqrt(simd_sum(query_square) / 128.0f + 1.0e-6f);
        tg_q[row_off + lane] =
            q0 * query_inverse * inverse_scale * inverse_scale;
        tg_q[row_off + lane + 32u] =
            q1 * query_inverse * inverse_scale * inverse_scale;
        tg_q[row_off + lane + 64u] =
            q2 * query_inverse * inverse_scale * inverse_scale;
        tg_q[row_off + lane + 96u] =
            q3 * query_inverse * inverse_scale * inverse_scale;
      }
    }
  } else if (sg == 1u) {
    gdn_verify_conv_silu_vec4_t8_to_tg<Qwen4L2>(
        qkv, conv_weight, history, replay_qkv, save_qk, params.conv_width, T,
        k_head_offset, lane, tg_k, 128u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float inverse_scale = rsqrt(128.0f);
    if constexpr (Qwen4L2) {
      for (uint tok = 0u; tok < T; ++tok) {
        const uint row_off = tok * 128u;
        const float k0 = tg_k[row_off + lane];
        const float k1 = tg_k[row_off + lane + 32u];
        const float k2 = tg_k[row_off + lane + 64u];
        const float k3 = tg_k[row_off + lane + 96u];
        float key_square = float(bfloat(k0 * k0));
        key_square += float(bfloat(k1 * k1));
        key_square += float(bfloat(k2 * k2));
        key_square += float(bfloat(k3 * k3));
        const float key_inverse = gdn_round_bf16(
            rsqrt(gdn_round_bf16(gdn_round_bf16(simd_sum(key_square)) + 1.e-6f)));
        const float nk0 = float(bfloat(k0 * key_inverse));
        const float nk1 = float(bfloat(k1 * key_inverse));
        const float nk2 = float(bfloat(k2 * key_inverse));
        const float nk3 = float(bfloat(k3 * key_inverse));
        tg_k[row_off + lane] = nk0;
        tg_k[row_off + lane + 32u] = nk1;
        tg_k[row_off + lane + 64u] = nk2;
        tg_k[row_off + lane + 96u] = nk3;
        if (save_qk) {
          const ulong k_rec_base = ulong(tok) * ulong(key_width) + q_head_offset;
          replay_keys[k_rec_base + lane] = nk0;
          replay_keys[k_rec_base + lane + 32u] = nk1;
          replay_keys[k_rec_base + lane + 64u] = nk2;
          replay_keys[k_rec_base + lane + 96u] = nk3;
        }
      }
    } else {
      for (uint tok = 0u; tok < T; ++tok) {
        const uint row_off = tok * 128u;
        const float k0 = tg_k[row_off + lane];
        const float k1 = tg_k[row_off + lane + 32u];
        const float k2 = tg_k[row_off + lane + 64u];
        const float k3 = tg_k[row_off + lane + 96u];
        float key_square = fma(k0, k0, 0.0f);
        key_square = fma(k1, k1, key_square);
        key_square = fma(k2, k2, key_square);
        key_square = fma(k3, k3, key_square);
        const float key_inverse =
            rsqrt(simd_sum(key_square) / 128.0f + 1.0e-6f);
        const float nk0 = k0 * key_inverse * inverse_scale;
        const float nk1 = k1 * key_inverse * inverse_scale;
        const float nk2 = k2 * key_inverse * inverse_scale;
        const float nk3 = k3 * key_inverse * inverse_scale;
        tg_k[row_off + lane] = nk0;
        tg_k[row_off + lane + 32u] = nk1;
        tg_k[row_off + lane + 64u] = nk2;
        tg_k[row_off + lane + 96u] = nk3;
        if (save_qk) {
          const ulong k_rec_base = ulong(tok) * ulong(key_width) + q_head_offset;
          replay_keys[k_rec_base + lane] = nk0;
          replay_keys[k_rec_base + lane + 32u] = nk1;
          replay_keys[k_rec_base + lane + 64u] = nk2;
          replay_keys[k_rec_base + lane + 96u] = nk3;
        }
      }
    }
  } else if (sg == 2u) {
    if (lane < (kRowsPerTg / 4u)) {
      gdn_verify_conv_silu_vec4_t8_to_tg<Qwen4L2>(
          qkv, conv_weight, history, replay_qkv, true, params.conv_width, T,
          v_head_offset + ulong(slice_row0), lane, tg_v, kRowsPerTg);
    }
  } else if (sg == 3u && lane < T) {
    const float dt_bias_val = float(dt_bias[value_head]);
    const float neg_exp_a = -exp(float(a_log[value_head]));
    const ulong h_idx =
        ulong(lane) * ulong(params.value_heads) + ulong(value_head);
    float activation = float(a[h_idx]) + dt_bias_val;
    if constexpr (Qwen4L2) {
      activation = float(bfloat(activation));
    }
    const float softplus =
        activation > 20.0f ? activation : log(1.0f + exp(activation));
    const float dec =
        exp(neg_exp_a * (Qwen4L2 ? float(bfloat(softplus)) : softplus));
    float bet = 1.0f / (1.0f + exp(-float(b[h_idx])));
    if constexpr (Qwen4L2) {
      bet = float(bfloat(bet));
    }
    tg_decay[lane] = dec;
    tg_beta[lane] = bet;
    if (slice == 0u) {
      replay_decays[h_idx] = dec;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2: Single-read 4-row register multi-token recurrence (state0 read-only!).
  // 4 rows/iter halves TG SRAM loads and enables 128-bit float4 replay_deltas writes
  // (1 iter total for s8, 2 iters for s4) while staying <= 64 GPRs!
  device const StateT *st1 = state + ulong(row_base0 + 1u) * 128ul;
  device const StateT *st2 = state + ulong(row_base0 + 2u) * 128ul;
  device const StateT *st3 = state + ulong(row_base0 + 3u) * 128ul;
  float r1_s0 = gdn_load_state1(st1 + lane),
        r1_s1 = gdn_load_state1(st1 + lane + 32u),
        r1_s2 = gdn_load_state1(st1 + lane + 64u),
        r1_s3 = gdn_load_state1(st1 + lane + 96u);
  float r2_s0 = gdn_load_state1(st2 + lane),
        r2_s1 = gdn_load_state1(st2 + lane + 32u),
        r2_s2 = gdn_load_state1(st2 + lane + 64u),
        r2_s3 = gdn_load_state1(st2 + lane + 96u);
  float r3_s0 = gdn_load_state1(st3 + lane),
        r3_s1 = gdn_load_state1(st3 + lane + 32u),
        r3_s2 = gdn_load_state1(st3 + lane + 64u),
        r3_s3 = gdn_load_state1(st3 + lane + 96u);

  const ulong slice_rec_u32_base =
      (ulong(value_head) * ulong(Slices) + ulong(slice)) *
      ulong(kSliceRecU32Stride);

  for (uint base4 = 0u; base4 < kRowsPerSg; base4 += 4u) {
    const uint r_tg = r_tg0 + base4;
    const uint row_b = row_base0 + base4;
    for (uint tok = 0u; tok < T; ++tok) {
      const float decay = tg_decay[tok];
      const float beta = tg_beta[tok];
      const uint row_off = tok * 128u;
      const float nk0 = tg_k[row_off + lane];
      const float nk1 = tg_k[row_off + lane + 32u];
      const float nk2 = tg_k[row_off + lane + 64u];
      const float nk3 = tg_k[row_off + lane + 96u];
      const uint v_off = tok * kRowsPerTg + r_tg;
      const float4 v4 = *reinterpret_cast<threadgroup const float4 *>(tg_v + v_off);

      // Update 4 rows with nk0..3 (frees nk0..3 before loading nq0..3!)
      r0_s0 *= decay;
      float mem0 = fma(r0_s0, nk0, 0.0f);
      r0_s1 *= decay;
      mem0 = fma(r0_s1, nk1, mem0);
      r0_s2 *= decay;
      mem0 = fma(r0_s2, nk2, mem0);
      r0_s3 *= decay;
      mem0 = fma(r0_s3, nk3, mem0);
      const float delta0 = (v4.x - simd_sum(mem0)) * beta;
      r0_s0 = fma(nk0, delta0, r0_s0);
      r0_s1 = fma(nk1, delta0, r0_s1);
      r0_s2 = fma(nk2, delta0, r0_s2);
      r0_s3 = fma(nk3, delta0, r0_s3);

      r1_s0 *= decay;
      float mem1 = fma(r1_s0, nk0, 0.0f);
      r1_s1 *= decay;
      mem1 = fma(r1_s1, nk1, mem1);
      r1_s2 *= decay;
      mem1 = fma(r1_s2, nk2, mem1);
      r1_s3 *= decay;
      mem1 = fma(r1_s3, nk3, mem1);
      const float delta1 = (v4.y - simd_sum(mem1)) * beta;
      r1_s0 = fma(nk0, delta1, r1_s0);
      r1_s1 = fma(nk1, delta1, r1_s1);
      r1_s2 = fma(nk2, delta1, r1_s2);
      r1_s3 = fma(nk3, delta1, r1_s3);

      r2_s0 *= decay;
      float mem2 = fma(r2_s0, nk0, 0.0f);
      r2_s1 *= decay;
      mem2 = fma(r2_s1, nk1, mem2);
      r2_s2 *= decay;
      mem2 = fma(r2_s2, nk2, mem2);
      r2_s3 *= decay;
      mem2 = fma(r2_s3, nk3, mem2);
      const float delta2 = (v4.z - simd_sum(mem2)) * beta;
      r2_s0 = fma(nk0, delta2, r2_s0);
      r2_s1 = fma(nk1, delta2, r2_s1);
      r2_s2 = fma(nk2, delta2, r2_s2);
      r2_s3 = fma(nk3, delta2, r2_s3);

      r3_s0 *= decay;
      float mem3 = fma(r3_s0, nk0, 0.0f);
      r3_s1 *= decay;
      mem3 = fma(r3_s1, nk1, mem3);
      r3_s2 *= decay;
      mem3 = fma(r3_s2, nk2, mem3);
      r3_s3 *= decay;
      mem3 = fma(r3_s3, nk3, mem3);
      const float delta3 = (v4.w - simd_sum(mem3)) * beta;
      r3_s0 = fma(nk0, delta3, r3_s0);
      r3_s1 = fma(nk1, delta3, r3_s1);
      r3_s2 = fma(nk2, delta3, r3_s2);
      r3_s3 = fma(nk3, delta3, r3_s3);

      if (lane == 0u) {
        *reinterpret_cast<device float4 *>(
            replay_deltas + ulong(tok) * value_width + ulong(row_b)) =
            float4(delta0, delta1, delta2, delta3);
      }

      // Project 4 rows with nq0..3 (reuses freed nk0..3 & delta0..3 GPRs!)
      const float nq0 = tg_q[row_off + lane];
      const float nq1 = tg_q[row_off + lane + 32u];
      const float nq2 = tg_q[row_off + lane + 64u];
      const float nq3 = tg_q[row_off + lane + 96u];

      float proj0 = fma(r0_s0, nq0, 0.0f);
      proj0 = fma(r0_s1, nq1, proj0);
      proj0 = fma(r0_s2, nq2, proj0);
      proj0 = fma(r0_s3, nq3, proj0);
      const bfloat p0_bf = bfloat(simd_sum(proj0));

      float proj1 = fma(r1_s0, nq0, 0.0f);
      proj1 = fma(r1_s1, nq1, proj1);
      proj1 = fma(r1_s2, nq2, proj1);
      proj1 = fma(r1_s3, nq3, proj1);
      const bfloat p1_bf = bfloat(simd_sum(proj1));

      float proj2 = fma(r2_s0, nq0, 0.0f);
      proj2 = fma(r2_s1, nq1, proj2);
      proj2 = fma(r2_s2, nq2, proj2);
      proj2 = fma(r2_s3, nq3, proj2);
      const bfloat p2_bf = bfloat(simd_sum(proj2));

      float proj3 = fma(r3_s0, nq0, 0.0f);
      proj3 = fma(r3_s1, nq1, proj3);
      proj3 = fma(r3_s2, nq2, proj3);
      proj3 = fma(r3_s3, nq3, proj3);
      const bfloat p3_bf = bfloat(simd_sum(proj3));

      if constexpr (GdnIsHalf<StateT>::value) {
        r0_s0 = gdn_quant_f16_state1(r0_s0);
        r0_s1 = gdn_quant_f16_state1(r0_s1);
        r0_s2 = gdn_quant_f16_state1(r0_s2);
        r0_s3 = gdn_quant_f16_state1(r0_s3);
        r1_s0 = gdn_quant_f16_state1(r1_s0);
        r1_s1 = gdn_quant_f16_state1(r1_s1);
        r1_s2 = gdn_quant_f16_state1(r1_s2);
        r1_s3 = gdn_quant_f16_state1(r1_s3);
        r2_s0 = gdn_quant_f16_state1(r2_s0);
        r2_s1 = gdn_quant_f16_state1(r2_s1);
        r2_s2 = gdn_quant_f16_state1(r2_s2);
        r2_s3 = gdn_quant_f16_state1(r2_s3);
        r3_s0 = gdn_quant_f16_state1(r3_s0);
        r3_s1 = gdn_quant_f16_state1(r3_s1);
        r3_s2 = gdn_quant_f16_state1(r3_s2);
        r3_s3 = gdn_quant_f16_state1(r3_s3);
      }

      if (lane == 0u) {
        const ulong rec_base = slice_rec_u32_base +
                               ulong(tok) * ulong(kTokRecU32Stride) +
                               ulong(r_tg >> 1u);
        const uint u0 = uint(as_type<ushort>(p0_bf)) |
                        (uint(as_type<ushort>(p1_bf)) << 16u);
        const uint u1 = uint(as_type<ushort>(p2_bf)) |
                        (uint(as_type<ushort>(p3_bf)) << 16u);
        atomic_store_explicit(&rec_scratch_u32[rec_base + 0ul], u0,
                              memory_order_relaxed);
        atomic_store_explicit(&rec_scratch_u32[rec_base + 1ul], u1,
                              memory_order_relaxed);
      }
    }

    if constexpr (kRowsPerSg > 4u) {
      if (base4 + 4u < kRowsPerSg) {
        device const StateT *nst0 = state + ulong(row_b + 4u) * 128ul;
        device const StateT *nst1 = state + ulong(row_b + 5u) * 128ul;
        device const StateT *nst2 = state + ulong(row_b + 6u) * 128ul;
        device const StateT *nst3 = state + ulong(row_b + 7u) * 128ul;
        r0_s0 = gdn_load_state1(nst0 + lane);
        r0_s1 = gdn_load_state1(nst0 + lane + 32u);
        r0_s2 = gdn_load_state1(nst0 + lane + 64u);
        r0_s3 = gdn_load_state1(nst0 + lane + 96u);
        r1_s0 = gdn_load_state1(nst1 + lane);
        r1_s1 = gdn_load_state1(nst1 + lane + 32u);
        r1_s2 = gdn_load_state1(nst1 + lane + 64u);
        r1_s3 = gdn_load_state1(nst1 + lane + 96u);
        r2_s0 = gdn_load_state1(nst2 + lane);
        r2_s1 = gdn_load_state1(nst2 + lane + 32u);
        r2_s2 = gdn_load_state1(nst2 + lane + 64u);
        r2_s3 = gdn_load_state1(nst2 + lane + 96u);
        r3_s0 = gdn_load_state1(nst3 + lane);
        r3_s1 = gdn_load_state1(nst3 + lane + 32u);
        r3_s2 = gdn_load_state1(nst3 + lane + 64u);
        r3_s3 = gdn_load_state1(nst3 + lane + 96u);
      }
    }
  }

  // Phase 3: 128 B-padded coherent head arrival fan-in + parallel 4-SG RMSNorm+Gate.
  threadgroup_barrier(mem_flags::mem_device);
  if (sg == 0u && lane == 0u) {
    device atomic_uint *head_done = &done_buf[ulong(value_head) * 32ul];
#if defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
    const uint prev_h = atomic_fetch_add_explicit(
        head_done, 1u, memory_order_acq_rel, mem_flags::mem_device);
#else
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                        thread_scope_device);
    const uint prev_h =
        atomic_fetch_add_explicit(head_done, 1u, memory_order_relaxed);
#endif
    if (prev_h == Slices - 1u) {
      atomic_store_explicit(head_done, 0u, memory_order_relaxed);
      tg_is_last_head = 1u;
    } else {
      tg_is_last_head = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_is_last_head == 0u) {
    return;
  }
#if !defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
#endif

  constexpr uint kSliceShift = (Slices == 4u) ? 5u : 4u;
  constexpr uint kSliceMask = kRowsPerTg - 1u;
  const ulong head_slice0 = ulong(value_head) * ulong(Slices);
  const uint norm_iters = OutF16 ? 8u : T;
  const float nw0 = float(norm_weight[lane + 0u]);
  const float nw1 = float(norm_weight[lane + 32u]);
  const float nw2 = float(norm_weight[lane + 64u]);
  const float nw3 = float(norm_weight[lane + 96u]);

  for (uint tok = sg; tok < norm_iters; tok += 4u) {
    const ulong tok_head_off =
        ulong(tok) * value_width + ulong(value_head) * 128ul;
    if constexpr (OutF16) {
      if (tok >= T) {
        device half *dst_pad = out_f16 + tok_head_off;
        dst_pad[lane + 0u] = half(0.0h);
        dst_pad[lane + 32u] = half(0.0h);
        dst_pad[lane + 64u] = half(0.0h);
        dst_pad[lane + 96u] = half(0.0h);
        continue;
      }
    }
    auto load_rec = [&](uint feature) -> float {
      const uint sl = feature >> kSliceShift;
      const uint off = (feature & kSliceMask) >> 1u;
      const ulong idx = (head_slice0 + ulong(sl)) * ulong(kSliceRecU32Stride) +
                        ulong(tok) * ulong(kTokRecU32Stride) + ulong(off);
      const uint u =
          atomic_load_explicit(&rec_scratch_u32[idx], memory_order_relaxed);
      return float(as_type<bfloat>(
          ushort((feature & 1u) ? (u >> 16u) : (u & 0xFFFFu))));
    };
    const float rv0 = load_rec(lane + 0u);
    const float rv1 = load_rec(lane + 32u);
    const float rv2 = load_rec(lane + 64u);
    const float rv3 = load_rec(lane + 96u);
    float square_sum = fma(rv0, rv0, 0.0f);
    square_sum = fma(rv1, rv1, square_sum);
    square_sum = fma(rv2, rv2, square_sum);
    square_sum = fma(rv3, rv3, square_sum);
    const float inverse =
        rsqrt(simd_sum(square_sum) / 128.0f + params.epsilon);
    device const bfloat *gate = z + tok_head_off;
    auto write_feat = [&](uint feature, float rv, float nw) {
      const float gate_value = float(gate[feature]);
      const float normalized = rv * inverse * nw;
      const float gated_val =
          SigmoidGate
              ? (float(bfloat(normalized)) / (1.0f + exp(-gate_value)))
              : (normalized * gate_value / (1.0f + exp(-gate_value)));
      if constexpr (OutF16) {
        const float gated = float(bfloat(gated_val));
        out_f16[tok_head_off + feature] =
            half(clamp(gated, -65504.0f, 65504.0f));
      } else {
        out_bf16[tok_head_off + feature] = bfloat(gated_val);
      }
    };
    write_feat(lane + 0u, rv0, nw0);
    write_feat(lane + 32u, rv1, nw1);
    write_feat(lane + 64u, rv2, nw2);
    write_feat(lane + 96u, rv3, nw3);
  }
}

#define DEFINE_QWEN4_GDN_VERIFY_T8_MEGA_BF16(NAME, SIGMOID, SLICES, V_SZ,      \
                                             STATE_T)                          \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void NAME(                                                            \
      device const bfloat *qkv [[buffer(0)]],                                  \
      device const bfloat *conv_weight [[buffer(1)]],                          \
      device const bfloat *history [[buffer(2)]],                              \
      device const bfloat *a [[buffer(3)]],                                    \
      device const bfloat *b [[buffer(4)]],                                    \
      device const bfloat *a_log [[buffer(5)]],                                \
      device const bfloat *dt_bias [[buffer(6)]],                              \
      device const STATE_T *state [[buffer(7)]],                               \
      device const bfloat *z [[buffer(8)]],                                    \
      device const bfloat *norm_weight [[buffer(9)]],                          \
      device bfloat *output [[buffer(10)]],                                    \
      device bfloat *replay_qkv [[buffer(11)]],                                \
      device float *replay_keys [[buffer(12)]],                                \
      device float *replay_decays [[buffer(13)]],                              \
      device float *replay_deltas [[buffer(14)]],                              \
      device atomic_uint *rec_scratch_u32 [[buffer(15)]],                      \
      device atomic_uint *done_buf [[buffer(16)]],                             \
      constant GdnLayerParams &params [[buffer(17)]],                          \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg_position [[threadgroup_position_in_grid]]) {                    \
    threadgroup float tg_q[8u * 128u];                                         \
    threadgroup float tg_k[8u * 128u];                                         \
    threadgroup float tg_v[8u * (V_SZ)];                                       \
    threadgroup float tg_decay[8];                                             \
    threadgroup float tg_beta[8];                                              \
    threadgroup uint tg_is_last_head;                                          \
    gdn_verify_t8_mega_impl<false, true, SIGMOID, SLICES, STATE_T>(                  \
        qkv, conv_weight, history, a, b, a_log, dt_bias, state, z,             \
        norm_weight, output, nullptr, replay_qkv, replay_keys, replay_decays,  \
        replay_deltas, rec_scratch_u32, done_buf, params, tg_q, tg_k, tg_v,    \
        tg_decay, tg_beta, tg_is_last_head, lane, sg, tg_position);            \
  }

#define DEFINE_QWEN4_GDN_VERIFY_T8_MEGA_F16(NAME, SIGMOID, SLICES, V_SZ,       \
                                            STATE_T)                           \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void NAME(                                                            \
      device const bfloat *qkv [[buffer(0)]],                                  \
      device const bfloat *conv_weight [[buffer(1)]],                          \
      device const bfloat *history [[buffer(2)]],                              \
      device const bfloat *a [[buffer(3)]],                                    \
      device const bfloat *b [[buffer(4)]],                                    \
      device const bfloat *a_log [[buffer(5)]],                                \
      device const bfloat *dt_bias [[buffer(6)]],                              \
      device const STATE_T *state [[buffer(7)]],                               \
      device const bfloat *z [[buffer(8)]],                                    \
      device const bfloat *norm_weight [[buffer(9)]],                          \
      device half *output_f16 [[buffer(10)]],                                  \
      device bfloat *replay_qkv [[buffer(11)]],                                \
      device float *replay_keys [[buffer(12)]],                                \
      device float *replay_decays [[buffer(13)]],                              \
      device float *replay_deltas [[buffer(14)]],                              \
      device atomic_uint *rec_scratch_u32 [[buffer(15)]],                      \
      device atomic_uint *done_buf [[buffer(16)]],                             \
      constant GdnLayerParams &params [[buffer(17)]],                          \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg_position [[threadgroup_position_in_grid]]) {                    \
    threadgroup float tg_q[8u * 128u];                                         \
    threadgroup float tg_k[8u * 128u];                                         \
    threadgroup float tg_v[8u * (V_SZ)];                                       \
    threadgroup float tg_decay[8];                                             \
    threadgroup float tg_beta[8];                                              \
    threadgroup uint tg_is_last_head;                                          \
    gdn_verify_t8_mega_impl<true, true, SIGMOID, SLICES, STATE_T>(                   \
        qkv, conv_weight, history, a, b, a_log, dt_bias, state, z,             \
        norm_weight, nullptr, output_f16, replay_qkv, replay_keys,             \
        replay_decays, replay_deltas, rec_scratch_u32, done_buf, params, tg_q, \
        tg_k, tg_v, tg_decay, tg_beta, tg_is_last_head, lane, sg,              \
        tg_position);                                                          \
  }

// P5a Slices=4 (192 TGs x 128 thr, 32 rows/TG, 8 rows/SG) — FP32 & FP16 state:
DEFINE_QWEN4_GDN_VERIFY_T8_MEGA_BF16(
    omlx_m5_qwen4_gdn_verify_t8_s4_mega, true, 4u, 32u, float)
DEFINE_QWEN4_GDN_VERIFY_T8_MEGA_BF16(
    omlx_m5_qwen4_gdn_verify_t8_s4_mega_silu, false, 4u, 32u, float)
DEFINE_QWEN4_GDN_VERIFY_T8_MEGA_F16(
    omlx_m5_qwen4_gdn_verify_t8_s4_mega_f16, true, 4u, 32u, float)
DEFINE_QWEN4_GDN_VERIFY_T8_MEGA_F16(
    omlx_m5_qwen4_gdn_verify_t8_s4_mega_silu_f16, false, 4u, 32u, float)

DEFINE_QWEN4_GDN_VERIFY_T8_MEGA_BF16(
    omlx_m5_qwen4_gdn_verify_t8_s4_mega_f16state, true, 4u, 32u, half)
DEFINE_QWEN4_GDN_VERIFY_T8_MEGA_BF16(
    omlx_m5_qwen4_gdn_verify_t8_s4_mega_silu_f16state, false, 4u, 32u, half)
DEFINE_QWEN4_GDN_VERIFY_T8_MEGA_F16(
    omlx_m5_qwen4_gdn_verify_t8_s4_mega_f16_f16state, true, 4u, 32u, half)
DEFINE_QWEN4_GDN_VERIFY_T8_MEGA_F16(
    omlx_m5_qwen4_gdn_verify_t8_s4_mega_silu_f16_f16state, false, 4u, 32u, half)

// P5a Slices=8 (384 TGs x 128 thr, 16 rows/TG, 4 rows/SG) — FP32 & FP16 state:
DEFINE_QWEN4_GDN_VERIFY_T8_MEGA_BF16(
    omlx_m5_qwen4_gdn_verify_t8_s8_mega, true, 8u, 16u, float)
DEFINE_QWEN4_GDN_VERIFY_T8_MEGA_BF16(
    omlx_m5_qwen4_gdn_verify_t8_s8_mega_silu, false, 8u, 16u, float)
DEFINE_QWEN4_GDN_VERIFY_T8_MEGA_F16(
    omlx_m5_qwen4_gdn_verify_t8_s8_mega_f16, true, 8u, 16u, float)
DEFINE_QWEN4_GDN_VERIFY_T8_MEGA_F16(
    omlx_m5_qwen4_gdn_verify_t8_s8_mega_silu_f16, false, 8u, 16u, float)

DEFINE_QWEN4_GDN_VERIFY_T8_MEGA_BF16(
    omlx_m5_qwen4_gdn_verify_t8_s8_mega_f16state, true, 8u, 16u, half)
DEFINE_QWEN4_GDN_VERIFY_T8_MEGA_BF16(
    omlx_m5_qwen4_gdn_verify_t8_s8_mega_silu_f16state, false, 8u, 16u, half)
DEFINE_QWEN4_GDN_VERIFY_T8_MEGA_F16(
    omlx_m5_qwen4_gdn_verify_t8_s8_mega_f16_f16state, true, 8u, 16u, half)
DEFINE_QWEN4_GDN_VERIFY_T8_MEGA_F16(
    omlx_m5_qwen4_gdn_verify_t8_s8_mega_silu_f16_f16state, false, 8u, 16u, half)

#undef DEFINE_QWEN4_GDN_VERIFY_T8_MEGA_BF16
#undef DEFINE_QWEN4_GDN_VERIFY_T8_MEGA_F16

// [MODEL:Qwen3.8-27B] Standard (Qwen4L2=false, SigmoidGate=false) 1-dispatch Verify Mega-Kernel (T=1..8):
#define DEFINE_STD_GDN_VERIFY_T8_MEGA_BF16(NAME, SLICES, V_SZ, STATE_T)        \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void NAME(                                                            \
      device const bfloat *qkv [[buffer(0)]],                                  \
      device const bfloat *conv_weight [[buffer(1)]],                          \
      device const bfloat *history [[buffer(2)]],                              \
      device const bfloat *a [[buffer(3)]],                                    \
      device const bfloat *b [[buffer(4)]],                                    \
      device const bfloat *a_log [[buffer(5)]],                                \
      device const bfloat *dt_bias [[buffer(6)]],                              \
      device const STATE_T *state [[buffer(7)]],                               \
      device const bfloat *z [[buffer(8)]],                                    \
      device const bfloat *norm_weight [[buffer(9)]],                          \
      device bfloat *output [[buffer(10)]],                                    \
      device bfloat *replay_qkv [[buffer(11)]],                                \
      device float *replay_keys [[buffer(12)]],                                \
      device float *replay_decays [[buffer(13)]],                              \
      device float *replay_deltas [[buffer(14)]],                              \
      device atomic_uint *rec_scratch_u32 [[buffer(15)]],                      \
      device atomic_uint *done_buf [[buffer(16)]],                             \
      constant GdnLayerParams &params [[buffer(17)]],                          \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg_position [[threadgroup_position_in_grid]]) {                    \
    threadgroup float tg_q[8u * 128u];                                         \
    threadgroup float tg_k[8u * 128u];                                         \
    threadgroup float tg_v[8u * (V_SZ)];                                       \
    threadgroup float tg_decay[8];                                             \
    threadgroup float tg_beta[8];                                              \
    threadgroup uint tg_is_last_head;                                          \
    gdn_verify_t8_mega_impl<false, false, false, SLICES, STATE_T>(             \
        qkv, conv_weight, history, a, b, a_log, dt_bias, state, z,             \
        norm_weight, output, nullptr, replay_qkv, replay_keys, replay_decays,  \
        replay_deltas, rec_scratch_u32, done_buf, params, tg_q, tg_k, tg_v,    \
        tg_decay, tg_beta, tg_is_last_head, lane, sg, tg_position);            \
  }

#define DEFINE_STD_GDN_VERIFY_T8_MEGA_F16(NAME, SLICES, V_SZ, STATE_T)         \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void NAME(                                                            \
      device const bfloat *qkv [[buffer(0)]],                                  \
      device const bfloat *conv_weight [[buffer(1)]],                          \
      device const bfloat *history [[buffer(2)]],                              \
      device const bfloat *a [[buffer(3)]],                                    \
      device const bfloat *b [[buffer(4)]],                                    \
      device const bfloat *a_log [[buffer(5)]],                                \
      device const bfloat *dt_bias [[buffer(6)]],                              \
      device const STATE_T *state [[buffer(7)]],                               \
      device const bfloat *z [[buffer(8)]],                                    \
      device const bfloat *norm_weight [[buffer(9)]],                          \
      device half *output_f16 [[buffer(10)]],                                  \
      device bfloat *replay_qkv [[buffer(11)]],                                \
      device float *replay_keys [[buffer(12)]],                                \
      device float *replay_decays [[buffer(13)]],                              \
      device float *replay_deltas [[buffer(14)]],                              \
      device atomic_uint *rec_scratch_u32 [[buffer(15)]],                      \
      device atomic_uint *done_buf [[buffer(16)]],                             \
      constant GdnLayerParams &params [[buffer(17)]],                          \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg_position [[threadgroup_position_in_grid]]) {                    \
    threadgroup float tg_q[8u * 128u];                                         \
    threadgroup float tg_k[8u * 128u];                                         \
    threadgroup float tg_v[8u * (V_SZ)];                                       \
    threadgroup float tg_decay[8];                                             \
    threadgroup float tg_beta[8];                                              \
    threadgroup uint tg_is_last_head;                                          \
    gdn_verify_t8_mega_impl<true, false, false, SLICES, STATE_T>(              \
        qkv, conv_weight, history, a, b, a_log, dt_bias, state, z,             \
        norm_weight, nullptr, output_f16, replay_qkv, replay_keys,             \
        replay_decays, replay_deltas, rec_scratch_u32, done_buf, params, tg_q, \
        tg_k, tg_v, tg_decay, tg_beta, tg_is_last_head, lane, sg,              \
        tg_position);                                                          \
  }

DEFINE_STD_GDN_VERIFY_T8_MEGA_BF16(omlx_m5_gdn_verify_t8_s4_mega, 4u, 32u,
                                   float)
DEFINE_STD_GDN_VERIFY_T8_MEGA_F16(omlx_m5_gdn_verify_t8_s4_mega_f16, 4u, 32u,
                                  float)
DEFINE_STD_GDN_VERIFY_T8_MEGA_BF16(omlx_m5_gdn_verify_t8_s4_mega_f16state, 4u,
                                   32u, half)
DEFINE_STD_GDN_VERIFY_T8_MEGA_F16(omlx_m5_gdn_verify_t8_s4_mega_f16_f16state,
                                  4u, 32u, half)

DEFINE_STD_GDN_VERIFY_T8_MEGA_BF16(omlx_m5_gdn_verify_t8_s8_mega, 8u, 16u,
                                   float)
DEFINE_STD_GDN_VERIFY_T8_MEGA_F16(omlx_m5_gdn_verify_t8_s8_mega_f16, 8u, 16u,
                                  float)
DEFINE_STD_GDN_VERIFY_T8_MEGA_BF16(omlx_m5_gdn_verify_t8_s8_mega_f16state, 8u,
                                   16u, half)
DEFINE_STD_GDN_VERIFY_T8_MEGA_F16(omlx_m5_gdn_verify_t8_s8_mega_f16_f16state,
                                  8u, 16u, half)

#undef DEFINE_STD_GDN_VERIFY_T8_MEGA_BF16
#undef DEFINE_STD_GDN_VERIFY_T8_MEGA_F16

// [MODEL:Qwen3.8-27B] 1-Dispatch T=9..16 GDN Verify Mega-Kernel (`Slices=8,
// kRowsPerTg=16, kRowsPerSg=4`): processes two 8-token chunks in the exact same
// 8,768 B threadgroup SRAM while holding all 4 state rows 100% resident in GPRs.
template <bool OutF16, bool Qwen4L2, bool SigmoidGate, typename StateT>
__attribute__((always_inline))
inline void gdn_verify_t16_mega_impl(
    device const bfloat *qkv,
    device const bfloat *conv_weight,
    device const bfloat *history,
    device const bfloat *a,
    device const bfloat *b,
    device const bfloat *a_log,
    device const bfloat *dt_bias,
    device const StateT *state,
    device const bfloat *z,
    device const bfloat *norm_weight,
    device bfloat *out_bf16,
    device half *out_f16,
    device bfloat *replay_qkv,
    device float *replay_keys,
    device float *replay_decays,
    device float *replay_deltas,
    device atomic_uint *rec_scratch_u32,
    device atomic_uint *done_buf,
    constant GdnLayerParams &params,
    threadgroup float *tg_q,
    threadgroup float *tg_k,
    threadgroup float *tg_v,
    threadgroup float *tg_decay,
    threadgroup float *tg_beta,
    threadgroup uint &tg_is_last_head,
    uint lane,
    uint sg,
    uint3 tg_position) {
  constexpr uint kSlices = 8u;
  constexpr uint kRowsPerTg = 16u;
  constexpr uint kRowsPerSg = 4u;
  constexpr uint kTokRecU32Stride = 8u;
  constexpr uint kSliceRecU32Stride = 16u * kTokRecU32Stride; // 128u (512B s8)

  const uint slice = tg_position.x;
  const uint value_head = tg_position.y;
  if (value_head >= params.value_heads || slice >= kSlices) {
    return;
  }
  const ulong value_width = ulong(params.value_heads) * 128ul;
  const uint T = min(params.tokens, 16u);
  if (T == 0u) {
    if constexpr (OutF16) {
      if (slice == 0u) {
        for (uint r = sg; r < 16u; r += 4u) {
          device half *dst_row =
              out_f16 + ulong(r) * value_width + ulong(value_head) * 128ul;
          dst_row[lane + 0u] = half(0.0h);
          dst_row[lane + 32u] = half(0.0h);
          dst_row[lane + 64u] = half(0.0h);
          dst_row[lane + 96u] = half(0.0h);
        }
      }
    }
    return;
  }

  const uint repeat = params.value_heads / params.key_heads;
  const uint key_head = value_head / repeat;
  const uint key_width = params.key_heads * 128u;
  const ulong q_head_offset = ulong(key_head) * 128ul;
  const ulong k_head_offset = ulong(key_width) + q_head_offset;
  const ulong v_head_offset =
      ulong(2u * key_width) + ulong(value_head) * 128ul;
  const uint slice_row0 = slice * kRowsPerTg;
  const uint r_tg0 = sg * kRowsPerSg;
  const uint row_base0 = value_head * 128u + slice_row0 + r_tg0;
  const bool save_qk = (slice == 0u) && ((value_head % repeat) == 0u);

  // Preload all 4 state rows ONCE across both 8-token chunks.
  device const StateT *st0 = state + ulong(row_base0 + 0u) * 128ul;
  device const StateT *st1 = state + ulong(row_base0 + 1u) * 128ul;
  device const StateT *st2 = state + ulong(row_base0 + 2u) * 128ul;
  device const StateT *st3 = state + ulong(row_base0 + 3u) * 128ul;
  float r0_s0 = gdn_load_state1(st0 + lane),
        r0_s1 = gdn_load_state1(st0 + lane + 32u),
        r0_s2 = gdn_load_state1(st0 + lane + 64u),
        r0_s3 = gdn_load_state1(st0 + lane + 96u);
  float r1_s0 = gdn_load_state1(st1 + lane),
        r1_s1 = gdn_load_state1(st1 + lane + 32u),
        r1_s2 = gdn_load_state1(st1 + lane + 64u),
        r1_s3 = gdn_load_state1(st1 + lane + 96u);
  float r2_s0 = gdn_load_state1(st2 + lane),
        r2_s1 = gdn_load_state1(st2 + lane + 32u),
        r2_s2 = gdn_load_state1(st2 + lane + 64u),
        r2_s3 = gdn_load_state1(st2 + lane + 96u);
  float r3_s0 = gdn_load_state1(st3 + lane),
        r3_s1 = gdn_load_state1(st3 + lane + 32u),
        r3_s2 = gdn_load_state1(st3 + lane + 64u),
        r3_s3 = gdn_load_state1(st3 + lane + 96u);

  const float dt_bias_val = float(dt_bias[value_head]);
  const float neg_exp_a = -exp(float(a_log[value_head]));
  const ulong slice_rec_u32_base =
      (ulong(value_head) * ulong(kSlices) + ulong(slice)) *
      ulong(kSliceRecU32Stride);

  for (uint chunk_idx = 0u; chunk_idx < 2u; ++chunk_idx) {
    const uint tok0 = chunk_idx * 8u;
    if (tok0 >= T) {
      break;
    }
    const uint chunk_t = min(T - tok0, 8u);
    if (chunk_idx > 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg == 0u) {
      gdn_verify_conv_silu_vec4_t8_to_tg<Qwen4L2>(
          qkv, conv_weight, history, replay_qkv, save_qk, params.conv_width,
          chunk_t, q_head_offset, lane, tg_q, 128u, tok0);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const float inverse_scale = rsqrt(128.0f);
      if constexpr (Qwen4L2) {
        const float inv_s = gdn_round_bf16(inverse_scale);
        for (uint tok = 0u; tok < chunk_t; ++tok) {
          const uint row_off = tok * 128u;
          const float q0 = tg_q[row_off + lane];
          const float q1 = tg_q[row_off + lane + 32u];
          const float q2 = tg_q[row_off + lane + 64u];
          const float q3 = tg_q[row_off + lane + 96u];
          float query_square = float(bfloat(q0 * q0));
          query_square += float(bfloat(q1 * q1));
          query_square += float(bfloat(q2 * q2));
          query_square += float(bfloat(q3 * q3));
          const float query_inverse = gdn_round_bf16(
              rsqrt(gdn_round_bf16(gdn_round_bf16(simd_sum(query_square)) + 1.e-6f)));
          tg_q[row_off + lane] =
              gdn_round_bf16(gdn_round_bf16(q0 * query_inverse) * inv_s);
          tg_q[row_off + lane + 32u] =
              gdn_round_bf16(gdn_round_bf16(q1 * query_inverse) * inv_s);
          tg_q[row_off + lane + 64u] =
              gdn_round_bf16(gdn_round_bf16(q2 * query_inverse) * inv_s);
          tg_q[row_off + lane + 96u] =
              gdn_round_bf16(gdn_round_bf16(q3 * query_inverse) * inv_s);
        }
      } else {
        for (uint tok = 0u; tok < chunk_t; ++tok) {
          const uint row_off = tok * 128u;
          const float q0 = tg_q[row_off + lane];
          const float q1 = tg_q[row_off + lane + 32u];
          const float q2 = tg_q[row_off + lane + 64u];
          const float q3 = tg_q[row_off + lane + 96u];
          float query_square = fma(q0, q0, 0.0f);
          query_square = fma(q1, q1, query_square);
          query_square = fma(q2, q2, query_square);
          query_square = fma(q3, q3, query_square);
          const float query_inverse =
              rsqrt(simd_sum(query_square) / 128.0f + 1.0e-6f);
          tg_q[row_off + lane] =
              q0 * query_inverse * inverse_scale * inverse_scale;
          tg_q[row_off + lane + 32u] =
              q1 * query_inverse * inverse_scale * inverse_scale;
          tg_q[row_off + lane + 64u] =
              q2 * query_inverse * inverse_scale * inverse_scale;
          tg_q[row_off + lane + 96u] =
              q3 * query_inverse * inverse_scale * inverse_scale;
        }
      }
    } else if (sg == 1u) {
      gdn_verify_conv_silu_vec4_t8_to_tg<Qwen4L2>(
          qkv, conv_weight, history, replay_qkv, save_qk, params.conv_width,
          chunk_t, k_head_offset, lane, tg_k, 128u, tok0);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const float inverse_scale = rsqrt(128.0f);
      if constexpr (Qwen4L2) {
        for (uint tok = 0u; tok < chunk_t; ++tok) {
          const uint row_off = tok * 128u;
          const float k0 = tg_k[row_off + lane];
          const float k1 = tg_k[row_off + lane + 32u];
          const float k2 = tg_k[row_off + lane + 64u];
          const float k3 = tg_k[row_off + lane + 96u];
          float key_square = float(bfloat(k0 * k0));
          key_square += float(bfloat(k1 * k1));
          key_square += float(bfloat(k2 * k2));
          key_square += float(bfloat(k3 * k3));
          const float key_inverse = gdn_round_bf16(
              rsqrt(gdn_round_bf16(gdn_round_bf16(simd_sum(key_square)) + 1.e-6f)));
          const float nk0 = float(bfloat(k0 * key_inverse));
          const float nk1 = float(bfloat(k1 * key_inverse));
          const float nk2 = float(bfloat(k2 * key_inverse));
          const float nk3 = float(bfloat(k3 * key_inverse));
          tg_k[row_off + lane] = nk0;
          tg_k[row_off + lane + 32u] = nk1;
          tg_k[row_off + lane + 64u] = nk2;
          tg_k[row_off + lane + 96u] = nk3;
          if (save_qk) {
            const ulong k_rec_base =
                ulong(tok0 + tok) * ulong(key_width) + q_head_offset;
            replay_keys[k_rec_base + lane] = nk0;
            replay_keys[k_rec_base + lane + 32u] = nk1;
            replay_keys[k_rec_base + lane + 64u] = nk2;
            replay_keys[k_rec_base + lane + 96u] = nk3;
          }
        }
      } else {
        for (uint tok = 0u; tok < chunk_t; ++tok) {
          const uint row_off = tok * 128u;
          const float k0 = tg_k[row_off + lane];
          const float k1 = tg_k[row_off + lane + 32u];
          const float k2 = tg_k[row_off + lane + 64u];
          const float k3 = tg_k[row_off + lane + 96u];
          float key_square = fma(k0, k0, 0.0f);
          key_square = fma(k1, k1, key_square);
          key_square = fma(k2, k2, key_square);
          key_square = fma(k3, k3, key_square);
          const float key_inverse =
              rsqrt(simd_sum(key_square) / 128.0f + 1.0e-6f);
          const float nk0 = k0 * key_inverse * inverse_scale;
          const float nk1 = k1 * key_inverse * inverse_scale;
          const float nk2 = k2 * key_inverse * inverse_scale;
          const float nk3 = k3 * key_inverse * inverse_scale;
          tg_k[row_off + lane] = nk0;
          tg_k[row_off + lane + 32u] = nk1;
          tg_k[row_off + lane + 64u] = nk2;
          tg_k[row_off + lane + 96u] = nk3;
          if (save_qk) {
            const ulong k_rec_base =
                ulong(tok0 + tok) * ulong(key_width) + q_head_offset;
            replay_keys[k_rec_base + lane] = nk0;
            replay_keys[k_rec_base + lane + 32u] = nk1;
            replay_keys[k_rec_base + lane + 64u] = nk2;
            replay_keys[k_rec_base + lane + 96u] = nk3;
          }
        }
      }
    } else if (sg == 2u) {
      if (lane < 4u) {
        gdn_verify_conv_silu_vec4_t8_to_tg<Qwen4L2>(
            qkv, conv_weight, history, replay_qkv, true, params.conv_width,
            chunk_t, v_head_offset + ulong(slice_row0), lane, tg_v, kRowsPerTg,
            tok0);
      }
    } else if (sg == 3u && lane < chunk_t) {
      const ulong h_idx =
          ulong(tok0 + lane) * ulong(params.value_heads) + ulong(value_head);
      float activation = float(a[h_idx]) + dt_bias_val;
      if constexpr (Qwen4L2) {
        activation = float(bfloat(activation));
      }
      const float softplus =
          activation > 20.0f ? activation : log(1.0f + exp(activation));
      const float dec =
          exp(neg_exp_a * (Qwen4L2 ? float(bfloat(softplus)) : softplus));
      float bet = 1.0f / (1.0f + exp(-float(b[h_idx])));
      if constexpr (Qwen4L2) {
        bet = float(bfloat(bet));
      }
      tg_decay[lane] = dec;
      tg_beta[lane] = bet;
      if (slice == 0u) {
        replay_decays[h_idx] = dec;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint local_t = 0u; local_t < chunk_t; ++local_t) {
      const uint abs_tok = tok0 + local_t;
      const float decay = tg_decay[local_t];
      const float beta = tg_beta[local_t];
      const uint row_off = local_t * 128u;
      const float nk0 = tg_k[row_off + lane];
      const float nk1 = tg_k[row_off + lane + 32u];
      const float nk2 = tg_k[row_off + lane + 64u];
      const float nk3 = tg_k[row_off + lane + 96u];
      const uint v_off = local_t * kRowsPerTg + r_tg0;
      const float4 v4 =
          *reinterpret_cast<threadgroup const float4 *>(tg_v + v_off);

      r0_s0 *= decay;
      float mem0 = fma(r0_s0, nk0, 0.0f);
      r0_s1 *= decay;
      mem0 = fma(r0_s1, nk1, mem0);
      r0_s2 *= decay;
      mem0 = fma(r0_s2, nk2, mem0);
      r0_s3 *= decay;
      mem0 = fma(r0_s3, nk3, mem0);
      const float delta0 = (v4.x - simd_sum(mem0)) * beta;
      r0_s0 = fma(nk0, delta0, r0_s0);
      r0_s1 = fma(nk1, delta0, r0_s1);
      r0_s2 = fma(nk2, delta0, r0_s2);
      r0_s3 = fma(nk3, delta0, r0_s3);

      r1_s0 *= decay;
      float mem1 = fma(r1_s0, nk0, 0.0f);
      r1_s1 *= decay;
      mem1 = fma(r1_s1, nk1, mem1);
      r1_s2 *= decay;
      mem1 = fma(r1_s2, nk2, mem1);
      r1_s3 *= decay;
      mem1 = fma(r1_s3, nk3, mem1);
      const float delta1 = (v4.y - simd_sum(mem1)) * beta;
      r1_s0 = fma(nk0, delta1, r1_s0);
      r1_s1 = fma(nk1, delta1, r1_s1);
      r1_s2 = fma(nk2, delta1, r1_s2);
      r1_s3 = fma(nk3, delta1, r1_s3);

      r2_s0 *= decay;
      float mem2 = fma(r2_s0, nk0, 0.0f);
      r2_s1 *= decay;
      mem2 = fma(r2_s1, nk1, mem2);
      r2_s2 *= decay;
      mem2 = fma(r2_s2, nk2, mem2);
      r2_s3 *= decay;
      mem2 = fma(r2_s3, nk3, mem2);
      const float delta2 = (v4.z - simd_sum(mem2)) * beta;
      r2_s0 = fma(nk0, delta2, r2_s0);
      r2_s1 = fma(nk1, delta2, r2_s1);
      r2_s2 = fma(nk2, delta2, r2_s2);
      r2_s3 = fma(nk3, delta2, r2_s3);

      r3_s0 *= decay;
      float mem3 = fma(r3_s0, nk0, 0.0f);
      r3_s1 *= decay;
      mem3 = fma(r3_s1, nk1, mem3);
      r3_s2 *= decay;
      mem3 = fma(r3_s2, nk2, mem3);
      r3_s3 *= decay;
      mem3 = fma(r3_s3, nk3, mem3);
      const float delta3 = (v4.w - simd_sum(mem3)) * beta;
      r3_s0 = fma(nk0, delta3, r3_s0);
      r3_s1 = fma(nk1, delta3, r3_s1);
      r3_s2 = fma(nk2, delta3, r3_s2);
      r3_s3 = fma(nk3, delta3, r3_s3);

      if (lane == 0u) {
        *reinterpret_cast<device float4 *>(
            replay_deltas + ulong(abs_tok) * value_width + ulong(row_base0)) =
            float4(delta0, delta1, delta2, delta3);
      }

      const float nq0 = tg_q[row_off + lane];
      const float nq1 = tg_q[row_off + lane + 32u];
      const float nq2 = tg_q[row_off + lane + 64u];
      const float nq3 = tg_q[row_off + lane + 96u];

      float proj0 = fma(r0_s0, nq0, 0.0f);
      proj0 = fma(r0_s1, nq1, proj0);
      proj0 = fma(r0_s2, nq2, proj0);
      proj0 = fma(r0_s3, nq3, proj0);
      const bfloat p0_bf = bfloat(simd_sum(proj0));

      float proj1 = fma(r1_s0, nq0, 0.0f);
      proj1 = fma(r1_s1, nq1, proj1);
      proj1 = fma(r1_s2, nq2, proj1);
      proj1 = fma(r1_s3, nq3, proj1);
      const bfloat p1_bf = bfloat(simd_sum(proj1));

      float proj2 = fma(r2_s0, nq0, 0.0f);
      proj2 = fma(r2_s1, nq1, proj2);
      proj2 = fma(r2_s2, nq2, proj2);
      proj2 = fma(r2_s3, nq3, proj2);
      const bfloat p2_bf = bfloat(simd_sum(proj2));

      float proj3 = fma(r3_s0, nq0, 0.0f);
      proj3 = fma(r3_s1, nq1, proj3);
      proj3 = fma(r3_s2, nq2, proj3);
      proj3 = fma(r3_s3, nq3, proj3);
      const bfloat p3_bf = bfloat(simd_sum(proj3));

      if constexpr (GdnIsHalf<StateT>::value) {
        r0_s0 = gdn_quant_f16_state1(r0_s0);
        r0_s1 = gdn_quant_f16_state1(r0_s1);
        r0_s2 = gdn_quant_f16_state1(r0_s2);
        r0_s3 = gdn_quant_f16_state1(r0_s3);
        r1_s0 = gdn_quant_f16_state1(r1_s0);
        r1_s1 = gdn_quant_f16_state1(r1_s1);
        r1_s2 = gdn_quant_f16_state1(r1_s2);
        r1_s3 = gdn_quant_f16_state1(r1_s3);
        r2_s0 = gdn_quant_f16_state1(r2_s0);
        r2_s1 = gdn_quant_f16_state1(r2_s1);
        r2_s2 = gdn_quant_f16_state1(r2_s2);
        r2_s3 = gdn_quant_f16_state1(r2_s3);
        r3_s0 = gdn_quant_f16_state1(r3_s0);
        r3_s1 = gdn_quant_f16_state1(r3_s1);
        r3_s2 = gdn_quant_f16_state1(r3_s2);
        r3_s3 = gdn_quant_f16_state1(r3_s3);
      }

      if (lane == 0u) {
        const ulong rec_base = slice_rec_u32_base +
                               ulong(abs_tok) * ulong(kTokRecU32Stride) +
                               ulong(r_tg0 >> 1u);
        const uint u0 = uint(as_type<ushort>(p0_bf)) |
                        (uint(as_type<ushort>(p1_bf)) << 16u);
        const uint u1 = uint(as_type<ushort>(p2_bf)) |
                        (uint(as_type<ushort>(p3_bf)) << 16u);
        atomic_store_explicit(&rec_scratch_u32[rec_base + 0ul], u0,
                              memory_order_relaxed);
        atomic_store_explicit(&rec_scratch_u32[rec_base + 1ul], u1,
                              memory_order_relaxed);
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_device);
  if (sg == 0u && lane == 0u) {
    device atomic_uint *head_done = &done_buf[ulong(value_head) * 32ul];
#if defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
    const uint prev_h = atomic_fetch_add_explicit(
        head_done, 1u, memory_order_acq_rel, mem_flags::mem_device);
#else
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                        thread_scope_device);
    const uint prev_h =
        atomic_fetch_add_explicit(head_done, 1u, memory_order_relaxed);
#endif
    if (prev_h == kSlices - 1u) {
      atomic_store_explicit(head_done, 0u, memory_order_relaxed);
      tg_is_last_head = 1u;
    } else {
      tg_is_last_head = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_is_last_head == 0u) {
    return;
  }
#if !defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
#endif

  constexpr uint kSliceShift = 4u;
  constexpr uint kSliceMask = kRowsPerTg - 1u;
  const ulong head_slice0 = ulong(value_head) * ulong(kSlices);
  const uint norm_iters = OutF16 ? 16u : T;
  const float nw0 = float(norm_weight[lane + 0u]);
  const float nw1 = float(norm_weight[lane + 32u]);
  const float nw2 = float(norm_weight[lane + 64u]);
  const float nw3 = float(norm_weight[lane + 96u]);

  for (uint tok = sg; tok < norm_iters; tok += 4u) {
    const ulong tok_head_off =
        ulong(tok) * value_width + ulong(value_head) * 128ul;
    if constexpr (OutF16) {
      if (tok >= T) {
        device half *dst_pad = out_f16 + tok_head_off;
        dst_pad[lane + 0u] = half(0.0h);
        dst_pad[lane + 32u] = half(0.0h);
        dst_pad[lane + 64u] = half(0.0h);
        dst_pad[lane + 96u] = half(0.0h);
        continue;
      }
    }
    auto load_rec = [&](uint feature) -> float {
      const uint sl = feature >> kSliceShift;
      const uint off = (feature & kSliceMask) >> 1u;
      const ulong idx = (head_slice0 + ulong(sl)) * ulong(kSliceRecU32Stride) +
                        ulong(tok) * ulong(kTokRecU32Stride) + ulong(off);
      const uint u =
          atomic_load_explicit(&rec_scratch_u32[idx], memory_order_relaxed);
      return float(as_type<bfloat>(
          ushort((feature & 1u) ? (u >> 16u) : (u & 0xFFFFu))));
    };
    const float rv0 = load_rec(lane + 0u);
    const float rv1 = load_rec(lane + 32u);
    const float rv2 = load_rec(lane + 64u);
    const float rv3 = load_rec(lane + 96u);
    float square_sum = fma(rv0, rv0, 0.0f);
    square_sum = fma(rv1, rv1, square_sum);
    square_sum = fma(rv2, rv2, square_sum);
    square_sum = fma(rv3, rv3, square_sum);
    const float inverse =
        rsqrt(simd_sum(square_sum) / 128.0f + params.epsilon);
    device const bfloat *gate = z + tok_head_off;
    auto write_feat = [&](uint feature, float rv, float nw) {
      const float gate_value = float(gate[feature]);
      const float normalized = rv * inverse * nw;
      const float gated_val =
          SigmoidGate
              ? (float(bfloat(normalized)) / (1.0f + exp(-gate_value)))
              : (normalized * gate_value / (1.0f + exp(-gate_value)));
      if constexpr (OutF16) {
        const float gated = float(bfloat(gated_val));
        out_f16[tok_head_off + feature] =
            half(clamp(gated, -65504.0f, 65504.0f));
      } else {
        out_bf16[tok_head_off + feature] = bfloat(gated_val);
      }
    };
    write_feat(lane + 0u, rv0, nw0);
    write_feat(lane + 32u, rv1, nw1);
    write_feat(lane + 64u, rv2, nw2);
    write_feat(lane + 96u, rv3, nw3);
  }
}

#define DEFINE_STD_GDN_VERIFY_T16_MEGA_BF16(NAME, STATE_T)                     \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void NAME(                                                            \
      device const bfloat *qkv [[buffer(0)]],                                  \
      device const bfloat *conv_weight [[buffer(1)]],                          \
      device const bfloat *history [[buffer(2)]],                              \
      device const bfloat *a [[buffer(3)]],                                    \
      device const bfloat *b [[buffer(4)]],                                    \
      device const bfloat *a_log [[buffer(5)]],                                \
      device const bfloat *dt_bias [[buffer(6)]],                              \
      device const STATE_T *state [[buffer(7)]],                               \
      device const bfloat *z [[buffer(8)]],                                    \
      device const bfloat *norm_weight [[buffer(9)]],                          \
      device bfloat *output [[buffer(10)]],                                    \
      device bfloat *replay_qkv [[buffer(11)]],                                \
      device float *replay_keys [[buffer(12)]],                                \
      device float *replay_decays [[buffer(13)]],                              \
      device float *replay_deltas [[buffer(14)]],                              \
      device atomic_uint *rec_scratch_u32 [[buffer(15)]],                      \
      device atomic_uint *done_buf [[buffer(16)]],                             \
      constant GdnLayerParams &params [[buffer(17)]],                          \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg_position [[threadgroup_position_in_grid]]) {                    \
    threadgroup float tg_q[8u * 128u];                                         \
    threadgroup float tg_k[8u * 128u];                                         \
    threadgroup float tg_v[8u * 16u];                                          \
    threadgroup float tg_decay[8];                                             \
    threadgroup float tg_beta[8];                                              \
    threadgroup uint tg_is_last_head;                                          \
    gdn_verify_t16_mega_impl<false, false, false, STATE_T>(                    \
        qkv, conv_weight, history, a, b, a_log, dt_bias, state, z,             \
        norm_weight, output, nullptr, replay_qkv, replay_keys, replay_decays,  \
        replay_deltas, rec_scratch_u32, done_buf, params, tg_q, tg_k, tg_v,    \
        tg_decay, tg_beta, tg_is_last_head, lane, sg, tg_position);            \
  }

#define DEFINE_STD_GDN_VERIFY_T16_MEGA_F16(NAME, STATE_T)                      \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void NAME(                                                            \
      device const bfloat *qkv [[buffer(0)]],                                  \
      device const bfloat *conv_weight [[buffer(1)]],                          \
      device const bfloat *history [[buffer(2)]],                              \
      device const bfloat *a [[buffer(3)]],                                    \
      device const bfloat *b [[buffer(4)]],                                    \
      device const bfloat *a_log [[buffer(5)]],                                \
      device const bfloat *dt_bias [[buffer(6)]],                              \
      device const STATE_T *state [[buffer(7)]],                               \
      device const bfloat *z [[buffer(8)]],                                    \
      device const bfloat *norm_weight [[buffer(9)]],                          \
      device half *output_f16 [[buffer(10)]],                                  \
      device bfloat *replay_qkv [[buffer(11)]],                                \
      device float *replay_keys [[buffer(12)]],                                \
      device float *replay_decays [[buffer(13)]],                              \
      device float *replay_deltas [[buffer(14)]],                              \
      device atomic_uint *rec_scratch_u32 [[buffer(15)]],                      \
      device atomic_uint *done_buf [[buffer(16)]],                             \
      constant GdnLayerParams &params [[buffer(17)]],                          \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg_position [[threadgroup_position_in_grid]]) {                    \
    threadgroup float tg_q[8u * 128u];                                         \
    threadgroup float tg_k[8u * 128u];                                         \
    threadgroup float tg_v[8u * 16u];                                          \
    threadgroup float tg_decay[8];                                             \
    threadgroup float tg_beta[8];                                              \
    threadgroup uint tg_is_last_head;                                          \
    gdn_verify_t16_mega_impl<true, false, false, STATE_T>(                     \
        qkv, conv_weight, history, a, b, a_log, dt_bias, state, z,             \
        norm_weight, nullptr, output_f16, replay_qkv, replay_keys,             \
        replay_decays, replay_deltas, rec_scratch_u32, done_buf, params, tg_q, \
        tg_k, tg_v, tg_decay, tg_beta, tg_is_last_head, lane, sg,              \
        tg_position);                                                          \
  }

// [MODEL:Qwen3.8-Flash-Next] WI6.8a: Qwen4L2 T=9..16 GDN Verify Mega-Kernel (0-ULP).
#define DEFINE_QWEN4_GDN_VERIFY_T16_MEGA_BF16(NAME, SIGMOID, STATE_T)          \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void NAME(                                                            \
      device const bfloat *qkv [[buffer(0)]],                                  \
      device const bfloat *conv_weight [[buffer(1)]],                          \
      device const bfloat *history [[buffer(2)]],                              \
      device const bfloat *a [[buffer(3)]],                                    \
      device const bfloat *b [[buffer(4)]],                                    \
      device const bfloat *a_log [[buffer(5)]],                                \
      device const bfloat *dt_bias [[buffer(6)]],                              \
      device const STATE_T *state [[buffer(7)]],                               \
      device const bfloat *z [[buffer(8)]],                                    \
      device const bfloat *norm_weight [[buffer(9)]],                          \
      device bfloat *output [[buffer(10)]],                                    \
      device bfloat *replay_qkv [[buffer(11)]],                                \
      device float *replay_keys [[buffer(12)]],                                \
      device float *replay_decays [[buffer(13)]],                              \
      device float *replay_deltas [[buffer(14)]],                              \
      device atomic_uint *rec_scratch_u32 [[buffer(15)]],                      \
      device atomic_uint *done_buf [[buffer(16)]],                             \
      constant GdnLayerParams &params [[buffer(17)]],                          \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg_position [[threadgroup_position_in_grid]]) {                    \
    threadgroup float tg_q[8u * 128u];                                         \
    threadgroup float tg_k[8u * 128u];                                         \
    threadgroup float tg_v[8u * 16u];                                          \
    threadgroup float tg_decay[8];                                             \
    threadgroup float tg_beta[8];                                              \
    threadgroup uint tg_is_last_head;                                          \
    gdn_verify_t16_mega_impl<false, true, SIGMOID, STATE_T>(                   \
        qkv, conv_weight, history, a, b, a_log, dt_bias, state, z,             \
        norm_weight, output, nullptr, replay_qkv, replay_keys, replay_decays,  \
        replay_deltas, rec_scratch_u32, done_buf, params, tg_q, tg_k, tg_v,    \
        tg_decay, tg_beta, tg_is_last_head, lane, sg, tg_position);            \
  }

DEFINE_STD_GDN_VERIFY_T16_MEGA_BF16(omlx_m5_gdn_verify_t16_s8_mega, float)
DEFINE_STD_GDN_VERIFY_T16_MEGA_F16(omlx_m5_gdn_verify_t16_s8_mega_f16, float)
DEFINE_STD_GDN_VERIFY_T16_MEGA_BF16(omlx_m5_gdn_verify_t16_s8_mega_f16state,
                                    half)
DEFINE_STD_GDN_VERIFY_T16_MEGA_F16(omlx_m5_gdn_verify_t16_s8_mega_f16_f16state,
                                   half)
DEFINE_QWEN4_GDN_VERIFY_T16_MEGA_BF16(omlx_m5_qwen4_gdn_verify_t16_s8_mega,
                                      true, float)
DEFINE_QWEN4_GDN_VERIFY_T16_MEGA_BF16(
    omlx_m5_qwen4_gdn_verify_t16_s8_mega_f16state, true, half)
DEFINE_QWEN4_GDN_VERIFY_T16_MEGA_BF16(
    omlx_m5_qwen4_gdn_verify_t16_s8_mega_silu, false, float)
DEFINE_QWEN4_GDN_VERIFY_T16_MEGA_BF16(
    omlx_m5_qwen4_gdn_verify_t16_s8_mega_silu_f16state, false, half)

#undef DEFINE_STD_GDN_VERIFY_T16_MEGA_BF16
#undef DEFINE_STD_GDN_VERIFY_T16_MEGA_F16
#undef DEFINE_QWEN4_GDN_VERIFY_T16_MEGA_BF16

// ============================================================================
// [MODEL:Qwen3.8-27B] Phase 6B-2 (WI6.6): Read-only 16-row Tree GDN Verify +
// Accepted-Path-Only Fold. Persistent state0/state1 are NEVER mutated during
// verify; rank-1 delta expansion computes exact parent->child states in-flight.
// ============================================================================

inline void gdn_tree_conv_silu_vec4(
    device const bfloat *qkv,
    device const bfloat *conv_weight,
    device const bfloat *history,
    device bfloat *replay_qkv,
    bool write_replay_qkv,
    uint conv_width,
    uint tok_u,
    threadgroup const ushort *tg_par,
    ulong ch_base,
    uint lane,
    threadgroup float *tg_dst) {
  const ulong ch0 = ch_base + ulong(lane) * 4ul;
  device const bfloat4 *wp =
      reinterpret_cast<device const bfloat4 *>(conv_weight + ch0 * 4ul);
  const bfloat4 c0 = wp[0];
  const bfloat4 c1 = wp[1];
  const bfloat4 c2 = wp[2];
  const bfloat4 c3 = wp[3];
  const ulong cw = ulong(conv_width);

  const uint p1 = tg_par[tok_u];
  const uint p2 = (p1 < 16u) ? tg_par[p1] : 0xFFFFu;
  const uint p3 = (p2 < 16u) ? tg_par[p2] : 0xFFFFu;

  bfloat4 xm3, xm2, xm1;
  if (p1 >= 16u) {
    xm3 = *reinterpret_cast<device const bfloat4 *>(history + 0ul * cw + ch0);
    xm2 = *reinterpret_cast<device const bfloat4 *>(history + 1ul * cw + ch0);
    xm1 = *reinterpret_cast<device const bfloat4 *>(history + 2ul * cw + ch0);
  } else if (p2 >= 16u) {
    xm3 = *reinterpret_cast<device const bfloat4 *>(history + 1ul * cw + ch0);
    xm2 = *reinterpret_cast<device const bfloat4 *>(history + 2ul * cw + ch0);
    xm1 = *reinterpret_cast<device const bfloat4 *>(qkv + ulong(p1) * cw + ch0);
  } else if (p3 >= 16u) {
    xm3 = *reinterpret_cast<device const bfloat4 *>(history + 2ul * cw + ch0);
    xm2 = *reinterpret_cast<device const bfloat4 *>(qkv + ulong(p2) * cw + ch0);
    xm1 = *reinterpret_cast<device const bfloat4 *>(qkv + ulong(p1) * cw + ch0);
  } else {
    xm3 = *reinterpret_cast<device const bfloat4 *>(qkv + ulong(p3) * cw + ch0);
    xm2 = *reinterpret_cast<device const bfloat4 *>(qkv + ulong(p2) * cw + ch0);
    xm1 = *reinterpret_cast<device const bfloat4 *>(qkv + ulong(p1) * cw + ch0);
  }

  const ulong off = ulong(tok_u) * cw + ch0;
  const bfloat4 x0 = *reinterpret_cast<device const bfloat4 *>(qkv + off);
  if (write_replay_qkv) {
    *reinterpret_cast<device bfloat4 *>(replay_qkv + off) = x0;
  }
  float4 sum = fma(float4(xm3),
                   float4(float(c0.x), float(c1.x), float(c2.x), float(c3.x)),
                   float4(0.0f));
  sum = fma(float4(xm2),
            float4(float(c0.y), float(c1.y), float(c2.y), float(c3.y)), sum);
  sum = fma(float4(xm1),
            float4(float(c0.z), float(c1.z), float(c2.z), float(c3.z)), sum);
  sum = fma(float4(x0),
            float4(float(c0.w), float(c1.w), float(c2.w), float(c3.w)), sum);
  const float4 out_f = float4(bfloat4(sum / (1.0f + exp(-sum))));
  *reinterpret_cast<threadgroup float4 *>(tg_dst + lane * 4u) = out_f;
}

template <bool OutF16, typename StateT>
__attribute__((always_inline))
inline void gdn_verify_tree16_mega_impl(
    device const bfloat *qkv,
    device const bfloat *conv_weight,
    device const bfloat *history,
    device const bfloat *a,
    device const bfloat *b,
    device const bfloat *a_log,
    device const bfloat *dt_bias,
    device const StateT *state,
    device const bfloat *z,
    device const bfloat *norm_weight,
    device bfloat *out_bf16,
    device half *out_f16,
    device bfloat *replay_qkv,
    device float *replay_keys,
    device float *replay_decays,
    device float *replay_deltas,
    device atomic_uint *rec_scratch_u32,
    device atomic_uint *done_buf,
    device const SpecTreeRow *tree_rows,
    constant GdnLayerParams &params,
    threadgroup float *tg_k,
    threadgroup float *tg_q_buf,
    threadgroup float *tg_v,
    threadgroup float *tg_delta,
    threadgroup float *tg_decay_mat,
    threadgroup float *tg_decay,
    threadgroup float *tg_beta,
    threadgroup float *tg_decay_base,
    threadgroup uint *tg_anc,
    threadgroup ushort *tg_par,
    threadgroup float *tg_kq,
    threadgroup uint &tg_is_last_head,
    uint lane,
    uint sg,
    uint3 tg_position) {
  constexpr uint kSlices = 8u;
  constexpr uint kRowsPerTg = 16u;
  constexpr uint kRowsPerSg = 4u;
  constexpr uint kTokRecU32Stride = 8u;
  constexpr uint kSliceRecU32Stride = 16u * kTokRecU32Stride;

  const uint slice = tg_position.x;
  const uint value_head = tg_position.y;
  if (value_head >= params.value_heads || slice >= kSlices) {
    return;
  }
  const ulong value_width = ulong(params.value_heads) * 128ul;
  const uint T = min(params.tokens, 16u);
  if (T == 0u) {
    if constexpr (OutF16) {
      if (slice == 0u) {
        for (uint r = sg; r < 16u; r += 4u) {
          device half *dst_row =
              out_f16 + ulong(r) * value_width + ulong(value_head) * 128ul;
          dst_row[lane + 0u] = half(0.0h);
          dst_row[lane + 32u] = half(0.0h);
          dst_row[lane + 64u] = half(0.0h);
          dst_row[lane + 96u] = half(0.0h);
        }
      }
    }
    return;
  }

  const uint repeat = params.value_heads / params.key_heads;
  const uint key_head = value_head / repeat;
  const uint key_width = params.key_heads * 128u;
  const ulong q_head_offset = ulong(key_head) * 128ul;
  const ulong k_head_offset = ulong(key_width) + q_head_offset;
  const ulong v_head_offset =
      ulong(2u * key_width) + ulong(value_head) * 128ul;
  const uint slice_row0 = slice * kRowsPerTg;
  const uint r_tg0 = sg * kRowsPerSg;
  const uint row_base0 = value_head * 128u + slice_row0 + r_tg0;
  const bool save_qk = (slice == 0u) && ((value_head % repeat) == 0u);
  const float dt_bias_val = float(dt_bias[value_head]);
  const float neg_exp_a = -exp(float(a_log[value_head]));
  const ulong slice_rec_u32_base =
      (ulong(value_head) * ulong(kSlices) + ulong(slice)) *
      ulong(kSliceRecU32Stride);

  // Zero tg_decay_mat across all 128 threads in parallel.
  {
    const uint tid = sg * 32u + lane;
    tg_decay_mat[tid] = 0.0f;
    tg_decay_mat[128u + tid] = 0.0f;
  }
  if (sg == 0u && lane < 16u) {
    tg_par[lane] = (lane < T) ? tree_rows[lane].parent : ushort(0xFFFFu);
    tg_anc[lane] = (lane < T) ? tree_rows[lane].anc_mask : 0u;
  } else if (sg == 1u && lane < 16u) {
    if (lane < T) {
      const ulong h_idx =
          ulong(lane) * ulong(params.value_heads) + ulong(value_head);
      const float activation = float(a[h_idx]) + dt_bias_val;
      const float softplus =
          activation > 20.0f ? activation : log(1.0f + exp(activation));
      const float dec = exp(neg_exp_a * softplus);
      const float bet = 1.0f / (1.0f + exp(-float(b[h_idx])));
      tg_decay[lane] = dec;
      tg_beta[lane] = bet;
      if (slice == 0u) {
        replay_decays[h_idx] = dec;
      }
    } else {
      tg_decay[lane] = 1.0f;
      tg_beta[lane] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase A: decay matrix, K (normalized) and V into shared TG buffers.
  if (sg == 0u) {
    if (lane == 0u) {
      tg_decay_base[0] = tg_decay[0];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint u = 0u; u < T; ++u) {
      if (lane < 16u) {
        const uint par = tg_par[u];
        if (par < u) {
          if (lane == 0u) {
            tg_decay_base[u] = tg_decay_base[par] * tg_decay[u];
          }
          if (lane < u) {
            tg_decay_mat[u * 16u + lane] =
                tg_decay_mat[par * 16u + lane] * tg_decay[u];
          }
        } else {
          if (lane == 0u) {
            tg_decay_base[u] = tg_decay[u];
          }
        }
        if (lane == u) {
          tg_decay_mat[u * 16u + u] = 1.0f;
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const float inverse_scale = rsqrt(128.0f);
  for (uint u = sg; u < T; u += 4u) {
    threadgroup float *k_row = tg_k + u * 128u;
    gdn_tree_conv_silu_vec4(qkv, conv_weight, history, replay_qkv, save_qk,
                            params.conv_width, u, tg_par, k_head_offset, lane,
                            k_row);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float k0 = k_row[lane + 0u];
    const float k1 = k_row[lane + 32u];
    const float k2 = k_row[lane + 64u];
    const float k3 = k_row[lane + 96u];
    float key_square = fma(k0, k0, 0.0f);
    key_square = fma(k1, k1, key_square);
    key_square = fma(k2, k2, key_square);
    key_square = fma(k3, k3, key_square);
    const float key_inverse =
        rsqrt(simd_sum(key_square) / 128.0f + 1.0e-6f);
    const float nk0 = k0 * key_inverse * inverse_scale;
    const float nk1 = k1 * key_inverse * inverse_scale;
    const float nk2 = k2 * key_inverse * inverse_scale;
    const float nk3 = k3 * key_inverse * inverse_scale;
    k_row[lane + 0u] = nk0;
    k_row[lane + 32u] = nk1;
    k_row[lane + 64u] = nk2;
    k_row[lane + 96u] = nk3;
    if (save_qk) {
      const ulong k_rec_base = ulong(u) * ulong(key_width) + q_head_offset;
      replay_keys[k_rec_base + lane + 0u] = nk0;
      replay_keys[k_rec_base + lane + 32u] = nk1;
      replay_keys[k_rec_base + lane + 64u] = nk2;
      replay_keys[k_rec_base + lane + 96u] = nk3;
    }
    if (lane < 4u) {
      gdn_tree_conv_silu_vec4(qkv, conv_weight, history, replay_qkv, true,
                              params.conv_width, u, tg_par,
                              v_head_offset + ulong(slice_row0), lane,
                              tg_v + u * kRowsPerTg);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // [MODEL:Qwen3.8-27B] Parallel weighted Gram matrix k_a · k_u across 4 SGs ->
  // strictly upper triangle tg_decay_mat[a_idx * 16u + u] (0 B extra SRAM).
  for (uint u = sg; u < T; u += 4u) {
    const uint k_off = u * 128u;
    const float nk0 = tg_k[k_off + lane + 0u];
    const float nk1 = tg_k[k_off + lane + 32u];
    const float nk2 = tg_k[k_off + lane + 64u];
    const float nk3 = tg_k[k_off + lane + 96u];
    uint mask = tg_anc[u] & ~(1u << u);
    while (mask != 0u) {
      const uint a_idx = ctz(mask);
      mask &= (mask - 1u);
      const uint ak_off = a_idx * 128u;
      float kk = fma(tg_k[ak_off + lane + 0u], nk0, 0.0f);
      kk = fma(tg_k[ak_off + lane + 32u], nk1, kk);
      kk = fma(tg_k[ak_off + lane + 64u], nk2, kk);
      kk = fma(tg_k[ak_off + lane + 96u], nk3, kk);
      const float coeff = tg_decay_mat[u * 16u + a_idx] * simd_sum(kk);
      if (lane == 0u) {
        tg_decay_mat[a_idx * 16u + u] = coeff;
      }
    }
  }

  // Preload persistent read-only base state S_0 (NEVER modified).
  device const StateT *st0 = state + ulong(row_base0 + 0u) * 128ul;
  device const StateT *st1 = state + ulong(row_base0 + 1u) * 128ul;
  device const StateT *st2 = state + ulong(row_base0 + 2u) * 128ul;
  device const StateT *st3 = state + ulong(row_base0 + 3u) * 128ul;
  const float r0_s0 = gdn_load_state1(st0 + lane),
              r0_s1 = gdn_load_state1(st0 + lane + 32u),
              r0_s2 = gdn_load_state1(st0 + lane + 64u),
              r0_s3 = gdn_load_state1(st0 + lane + 96u);
  const float r1_s0 = gdn_load_state1(st1 + lane),
              r1_s1 = gdn_load_state1(st1 + lane + 32u),
              r1_s2 = gdn_load_state1(st1 + lane + 64u),
              r1_s3 = gdn_load_state1(st1 + lane + 96u);
  const float r2_s0 = gdn_load_state1(st2 + lane),
              r2_s1 = gdn_load_state1(st2 + lane + 32u),
              r2_s2 = gdn_load_state1(st2 + lane + 64u),
              r2_s3 = gdn_load_state1(st2 + lane + 96u);
  const float r3_s0 = gdn_load_state1(st3 + lane),
              r3_s1 = gdn_load_state1(st3 + lane + 32u),
              r3_s2 = gdn_load_state1(st3 + lane + 64u),
              r3_s3 = gdn_load_state1(st3 + lane + 96u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Exact rank-1 delta recurrence along ancestors only (lane-0 scalar reduction).
  for (uint u = 0u; u < T; ++u) {
    const uint k_off = u * 128u;
    const float nk0 = tg_k[k_off + lane + 0u];
    const float nk1 = tg_k[k_off + lane + 32u];
    const float nk2 = tg_k[k_off + lane + 64u];
    const float nk3 = tg_k[k_off + lane + 96u];
    const float dec_b = tg_decay_base[u];

    float m0 = fma(r0_s0, nk0, fma(r0_s1, nk1, fma(r0_s2, nk2, r0_s3 * nk3)));
    float m1 = fma(r1_s0, nk0, fma(r1_s1, nk1, fma(r1_s2, nk2, r1_s3 * nk3)));
    float m2 = fma(r2_s0, nk0, fma(r2_s1, nk1, fma(r2_s2, nk2, r2_s3 * nk3)));
    float m3 = fma(r3_s0, nk0, fma(r3_s1, nk1, fma(r3_s2, nk2, r3_s3 * nk3)));
    float mem0 = simd_sum(m0) * dec_b;
    float mem1 = simd_sum(m1) * dec_b;
    float mem2 = simd_sum(m2) * dec_b;
    float mem3 = simd_sum(m3) * dec_b;

    if (lane == 0u) {
      uint mask = tg_anc[u] & ~(1u << u);
      while (mask != 0u) {
        const uint a_idx = ctz(mask);
        mask &= (mask - 1u);
        const float coeff = tg_decay_mat[a_idx * 16u + u];
        mem0 = fma(coeff, tg_delta[(r_tg0 + 0u) * 16u + a_idx], mem0);
        mem1 = fma(coeff, tg_delta[(r_tg0 + 1u) * 16u + a_idx], mem1);
        mem2 = fma(coeff, tg_delta[(r_tg0 + 2u) * 16u + a_idx], mem2);
        mem3 = fma(coeff, tg_delta[(r_tg0 + 3u) * 16u + a_idx], mem3);
      }
      const float4 v4 = *reinterpret_cast<threadgroup const float4 *>(
          tg_v + u * kRowsPerTg + r_tg0);
      const float beta = tg_beta[u];
      const float d0 = (v4.x - mem0) * beta;
      const float d1 = (v4.y - mem1) * beta;
      const float d2 = (v4.z - mem2) * beta;
      const float d3 = (v4.w - mem3) * beta;
      tg_delta[(r_tg0 + 0u) * 16u + u] = d0;
      tg_delta[(r_tg0 + 1u) * 16u + u] = d1;
      tg_delta[(r_tg0 + 2u) * 16u + u] = d2;
      tg_delta[(r_tg0 + 3u) * 16u + u] = d3;
      *reinterpret_cast<device float4 *>(
          replay_deltas + ulong(u) * value_width + ulong(row_base0)) =
          float4(d0, d1, d2, d3);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase B: compute Q conv+SiLU+norm + parallel k_a·q_u in 4-token blocks.
  for (uint u_blk = 0u; u_blk < T; u_blk += 4u) {
    const uint u_my = u_blk + sg;
    if (u_my < T) {
      threadgroup float *q_row = tg_q_buf + sg * 128u;
      gdn_tree_conv_silu_vec4(qkv, conv_weight, history, replay_qkv, save_qk,
                              params.conv_width, u_my, tg_par, q_head_offset,
                              lane, q_row);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const float q0 = q_row[lane + 0u];
      const float q1 = q_row[lane + 32u];
      const float q2 = q_row[lane + 64u];
      const float q3 = q_row[lane + 96u];
      float query_square = fma(q0, q0, 0.0f);
      query_square = fma(q1, q1, query_square);
      query_square = fma(q2, q2, query_square);
      query_square = fma(q3, q3, query_square);
      const float query_inverse =
          rsqrt(simd_sum(query_square) / 128.0f + 1.0e-6f);
      const float q_scale = query_inverse * inverse_scale * inverse_scale;
      const float nq0 = q0 * q_scale;
      const float nq1 = q1 * q_scale;
      const float nq2 = q2 * q_scale;
      const float nq3 = q3 * q_scale;
      q_row[lane + 0u] = nq0;
      q_row[lane + 32u] = nq1;
      q_row[lane + 64u] = nq2;
      q_row[lane + 96u] = nq3;
      uint mask = tg_anc[u_my];
      while (mask != 0u) {
        const uint a_idx = ctz(mask);
        mask &= (mask - 1u);
        const uint ak_off = a_idx * 128u;
        float kq = fma(tg_k[ak_off + lane + 0u], nq0, 0.0f);
        kq = fma(tg_k[ak_off + lane + 32u], nq1, kq);
        kq = fma(tg_k[ak_off + lane + 64u], nq2, kq);
        kq = fma(tg_k[ak_off + lane + 96u], nq3, kq);
        const float coeff = tg_decay_mat[u_my * 16u + a_idx] * simd_sum(kq);
        if (lane == 0u) {
          tg_kq[sg * 16u + a_idx] = coeff;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint blk_n = min(4u, T - u_blk);
    for (uint s = 0u; s < blk_n; ++s) {
      const uint u = u_blk + s;
      const uint q_off = s * 128u;
      const float nq0 = tg_q_buf[q_off + lane + 0u];
      const float nq1 = tg_q_buf[q_off + lane + 32u];
      const float nq2 = tg_q_buf[q_off + lane + 64u];
      const float nq3 = tg_q_buf[q_off + lane + 96u];
      const float dec_b = tg_decay_base[u];

      float p0 = fma(r0_s0, nq0, fma(r0_s1, nq1, fma(r0_s2, nq2, r0_s3 * nq3)));
      float p1 = fma(r1_s0, nq0, fma(r1_s1, nq1, fma(r1_s2, nq2, r1_s3 * nq3)));
      float p2 = fma(r2_s0, nq0, fma(r2_s1, nq1, fma(r2_s2, nq2, r2_s3 * nq3)));
      float p3 = fma(r3_s0, nq0, fma(r3_s1, nq1, fma(r3_s2, nq2, r3_s3 * nq3)));
      float proj0 = simd_sum(p0) * dec_b;
      float proj1 = simd_sum(p1) * dec_b;
      float proj2 = simd_sum(p2) * dec_b;
      float proj3 = simd_sum(p3) * dec_b;

      if (lane == 0u) {
        uint mask = tg_anc[u];
        while (mask != 0u) {
          const uint a_idx = ctz(mask);
          mask &= (mask - 1u);
          const float coeff = tg_kq[s * 16u + a_idx];
          proj0 = fma(coeff, tg_delta[(r_tg0 + 0u) * 16u + a_idx], proj0);
          proj1 = fma(coeff, tg_delta[(r_tg0 + 1u) * 16u + a_idx], proj1);
          proj2 = fma(coeff, tg_delta[(r_tg0 + 2u) * 16u + a_idx], proj2);
          proj3 = fma(coeff, tg_delta[(r_tg0 + 3u) * 16u + a_idx], proj3);
        }
        const bfloat p0_bf = bfloat(proj0);
        const bfloat p1_bf = bfloat(proj1);
        const bfloat p2_bf = bfloat(proj2);
        const bfloat p3_bf = bfloat(proj3);
        const ulong rec_base = slice_rec_u32_base +
                               ulong(u) * ulong(kTokRecU32Stride) +
                               ulong(r_tg0 >> 1u);
        const uint u0 = uint(as_type<ushort>(p0_bf)) |
                        (uint(as_type<ushort>(p1_bf)) << 16u);
        const uint u1 = uint(as_type<ushort>(p2_bf)) |
                        (uint(as_type<ushort>(p3_bf)) << 16u);
        atomic_store_explicit(&rec_scratch_u32[rec_base + 0ul], u0,
                              memory_order_relaxed);
        atomic_store_explicit(&rec_scratch_u32[rec_base + 1ul], u1,
                              memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup_barrier(mem_flags::mem_device);
  if (sg == 0u && lane == 0u) {
    device atomic_uint *head_done = &done_buf[ulong(value_head) * 32ul];
#if defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
    const uint prev_h = atomic_fetch_add_explicit(
        head_done, 1u, memory_order_acq_rel, mem_flags::mem_device);
#else
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                        thread_scope_device);
    const uint prev_h =
        atomic_fetch_add_explicit(head_done, 1u, memory_order_relaxed);
#endif
    if (prev_h == kSlices - 1u) {
      atomic_store_explicit(head_done, 0u, memory_order_relaxed);
      tg_is_last_head = 1u;
    } else {
      tg_is_last_head = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_is_last_head == 0u) {
    return;
  }
#if !defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
#endif

  constexpr uint kSliceShift = 4u;
  constexpr uint kSliceMask = kRowsPerTg - 1u;
  const ulong head_slice0 = ulong(value_head) * ulong(kSlices);
  const uint norm_iters = OutF16 ? 16u : T;
  const float nw0 = float(norm_weight[lane + 0u]);
  const float nw1 = float(norm_weight[lane + 32u]);
  const float nw2 = float(norm_weight[lane + 64u]);
  const float nw3 = float(norm_weight[lane + 96u]);

  for (uint tok = sg; tok < norm_iters; tok += 4u) {
    const ulong tok_head_off =
        ulong(tok) * value_width + ulong(value_head) * 128ul;
    if constexpr (OutF16) {
      if (tok >= T) {
        device half *dst_pad = out_f16 + tok_head_off;
        dst_pad[lane + 0u] = half(0.0h);
        dst_pad[lane + 32u] = half(0.0h);
        dst_pad[lane + 64u] = half(0.0h);
        dst_pad[lane + 96u] = half(0.0h);
        continue;
      }
    }
    auto load_rec = [&](uint feature) -> float {
      const uint sl = feature >> kSliceShift;
      const uint off = (feature & kSliceMask) >> 1u;
      const ulong idx = (head_slice0 + ulong(sl)) * ulong(kSliceRecU32Stride) +
                        ulong(tok) * ulong(kTokRecU32Stride) + ulong(off);
      const uint u =
          atomic_load_explicit(&rec_scratch_u32[idx], memory_order_relaxed);
      return float(as_type<bfloat>(
          ushort((feature & 1u) ? (u >> 16u) : (u & 0xFFFFu))));
    };
    const float rv0 = load_rec(lane + 0u);
    const float rv1 = load_rec(lane + 32u);
    const float rv2 = load_rec(lane + 64u);
    const float rv3 = load_rec(lane + 96u);
    float square_sum = fma(rv0, rv0, 0.0f);
    square_sum = fma(rv1, rv1, square_sum);
    square_sum = fma(rv2, rv2, square_sum);
    square_sum = fma(rv3, rv3, square_sum);
    const float inverse =
        rsqrt(simd_sum(square_sum) / 128.0f + params.epsilon);
    device const bfloat *gate = z + tok_head_off;
    auto write_feat = [&](uint feature, float rv, float nw) {
      const float gate_value = float(gate[feature]);
      const float normalized = rv * inverse * nw;
      const float gated_val =
          normalized * gate_value / (1.0f + exp(-gate_value));
      if constexpr (OutF16) {
        const float gated = float(bfloat(gated_val));
        out_f16[tok_head_off + feature] =
            half(clamp(gated, -65504.0f, 65504.0f));
      } else {
        out_bf16[tok_head_off + feature] = bfloat(gated_val);
      }
    };
    write_feat(lane + 0u, rv0, nw0);
    write_feat(lane + 32u, rv1, nw1);
    write_feat(lane + 64u, rv2, nw2);
    write_feat(lane + 96u, rv3, nw3);
  }
}

#define DEFINE_STD_GDN_VERIFY_TREE16_MEGA_BF16(NAME, STATE_T)                  \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void NAME(                                                            \
      device const bfloat *qkv [[buffer(0)]],                                  \
      device const bfloat *conv_weight [[buffer(1)]],                          \
      device const bfloat *history [[buffer(2)]],                              \
      device const bfloat *a [[buffer(3)]],                                    \
      device const bfloat *b [[buffer(4)]],                                    \
      device const bfloat *a_log [[buffer(5)]],                                \
      device const bfloat *dt_bias [[buffer(6)]],                              \
      device const STATE_T *state [[buffer(7)]],                               \
      device const bfloat *z [[buffer(8)]],                                    \
      device const bfloat *norm_weight [[buffer(9)]],                          \
      device bfloat *output [[buffer(10)]],                                    \
      device bfloat *replay_qkv [[buffer(11)]],                                \
      device float *replay_keys [[buffer(12)]],                                \
      device float *replay_decays [[buffer(13)]],                              \
      device float *replay_deltas [[buffer(14)]],                              \
      device atomic_uint *rec_scratch_u32 [[buffer(15)]],                      \
      device atomic_uint *done_buf [[buffer(16)]],                             \
      device const SpecTreeRow *tree_rows [[buffer(17)]],                      \
      constant GdnLayerParams &params [[buffer(18)]],                          \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg_position [[threadgroup_position_in_grid]]) {                    \
    threadgroup float tg_k[16u * 128u];                                        \
    threadgroup float tg_q_buf[4u * 128u];                                     \
    threadgroup float tg_v[16u * 16u];                                         \
    threadgroup float tg_delta[16u * 16u];                                     \
    threadgroup float tg_decay_mat[16u * 16u];                                 \
    threadgroup float tg_decay[16];                                            \
    threadgroup float tg_beta[16];                                             \
    threadgroup float tg_decay_base[16];                                       \
    threadgroup uint tg_anc[16];                                               \
    threadgroup ushort tg_par[16];                                             \
    threadgroup float tg_kq[4u * 16u];                                         \
    threadgroup uint tg_is_last_head;                                          \
    gdn_verify_tree16_mega_impl<false, STATE_T>(                               \
        qkv, conv_weight, history, a, b, a_log, dt_bias, state, z,             \
        norm_weight, output, nullptr, replay_qkv, replay_keys, replay_decays,  \
        replay_deltas, rec_scratch_u32, done_buf, tree_rows, params, tg_k,     \
        tg_q_buf, tg_v, tg_delta, tg_decay_mat, tg_decay, tg_beta,             \
        tg_decay_base, tg_anc, tg_par, tg_kq, tg_is_last_head, lane, sg,       \
        tg_position);                                                          \
  }

#define DEFINE_STD_GDN_VERIFY_TREE16_MEGA_F16(NAME, STATE_T)                   \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void NAME(                                                            \
      device const bfloat *qkv [[buffer(0)]],                                  \
      device const bfloat *conv_weight [[buffer(1)]],                          \
      device const bfloat *history [[buffer(2)]],                              \
      device const bfloat *a [[buffer(3)]],                                    \
      device const bfloat *b [[buffer(4)]],                                    \
      device const bfloat *a_log [[buffer(5)]],                                \
      device const bfloat *dt_bias [[buffer(6)]],                              \
      device const STATE_T *state [[buffer(7)]],                               \
      device const bfloat *z [[buffer(8)]],                                    \
      device const bfloat *norm_weight [[buffer(9)]],                          \
      device half *output_f16 [[buffer(10)]],                                  \
      device bfloat *replay_qkv [[buffer(11)]],                                \
      device float *replay_keys [[buffer(12)]],                                \
      device float *replay_decays [[buffer(13)]],                              \
      device float *replay_deltas [[buffer(14)]],                              \
      device atomic_uint *rec_scratch_u32 [[buffer(15)]],                      \
      device atomic_uint *done_buf [[buffer(16)]],                             \
      device const SpecTreeRow *tree_rows [[buffer(17)]],                      \
      constant GdnLayerParams &params [[buffer(18)]],                          \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg_position [[threadgroup_position_in_grid]]) {                    \
    threadgroup float tg_k[16u * 128u];                                        \
    threadgroup float tg_q_buf[4u * 128u];                                     \
    threadgroup float tg_v[16u * 16u];                                         \
    threadgroup float tg_delta[16u * 16u];                                     \
    threadgroup float tg_decay_mat[16u * 16u];                                 \
    threadgroup float tg_decay[16];                                            \
    threadgroup float tg_beta[16];                                             \
    threadgroup float tg_decay_base[16];                                       \
    threadgroup uint tg_anc[16];                                               \
    threadgroup ushort tg_par[16];                                             \
    threadgroup float tg_kq[4u * 16u];                                         \
    threadgroup uint tg_is_last_head;                                          \
    gdn_verify_tree16_mega_impl<true, STATE_T>(                                \
        qkv, conv_weight, history, a, b, a_log, dt_bias, state, z,             \
        norm_weight, nullptr, output_f16, replay_qkv, replay_keys,             \
        replay_decays, replay_deltas, rec_scratch_u32, done_buf, tree_rows,    \
        params, tg_k, tg_q_buf, tg_v, tg_delta, tg_decay_mat, tg_decay,        \
        tg_beta, tg_decay_base, tg_anc, tg_par, tg_kq, tg_is_last_head, lane,  \
        sg, tg_position);                                                      \
  }

DEFINE_STD_GDN_VERIFY_TREE16_MEGA_BF16(omlx_m5_gdn_verify_tree16_s8_mega, float)
DEFINE_STD_GDN_VERIFY_TREE16_MEGA_F16(omlx_m5_gdn_verify_tree16_s8_mega_f16,
                                      float)
DEFINE_STD_GDN_VERIFY_TREE16_MEGA_BF16(
    omlx_m5_gdn_verify_tree16_s8_mega_f16state, half)
DEFINE_STD_GDN_VERIFY_TREE16_MEGA_F16(
    omlx_m5_gdn_verify_tree16_s8_mega_f16_f16state, half)

#undef DEFINE_STD_GDN_VERIFY_TREE16_MEGA_BF16
#undef DEFINE_STD_GDN_VERIFY_TREE16_MEGA_F16

// ============================================================================
// [MODEL:Qwen3.8-27B] Decoupled 2-Stage Tree16 GDN Verify:
//   Stage 1 (omlx_m5_gdn_tree16_prep_qk_gram): 16 TGs (1 per key_head) compute
//     Q/K conv+SiLU+norm + prep_kk / prep_kq Gram matrices ONCE instead of 24x
//     redundantly across 384 slice TGs.
//   Stage 2 (omlx_m5_gdn_verify_tree16_s8_fast*): 384 slice TGs stream S_0
//     once via simdgroup_float8x8 MMA for M_0=S_0@K^T & P_0=S_0@Q^T and expand
//     all 16 rows in parallel across lanes 0..15 in sg=0 (~6.4 KiB SRAM).
// ============================================================================

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_gdn_tree16_prep_qk_gram(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device const bfloat *history [[buffer(2)]],
    device bfloat *replay_qkv [[buffer(3)]],
    device float *replay_keys [[buffer(4)]],
    device const SpecTreeRow *tree_rows [[buffer(5)]],
    device float *prep_buf [[buffer(6)]],
    constant GdnLayerParams &params [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  const uint key_head = tg_position.y;
  if (key_head >= params.key_heads || key_head >= 16u ||
      params.key_dim != 128u || params.tokens == 0u) {
    return;
  }
  const uint T = min(params.tokens, 16u);
  const ulong key_width = ulong(params.key_heads) * 128ul;
  const ulong q_head_offset = ulong(key_head) * 128ul;
  const ulong k_head_offset = key_width + q_head_offset;

  device float *prep_k = prep_buf + (ulong(key_head) * 16ul) * 128ul;
  device float *prep_q = prep_buf + 32768ul + (ulong(key_head) * 16ul) * 128ul;
  device float *prep_kk = prep_buf + 65536ul + ulong(key_head) * 256ul;
  device float *prep_kq = prep_buf + 69632ul + ulong(key_head) * 256ul;

  threadgroup float tg_k[16u * 128u];
  threadgroup float tg_q[8u * 128u];
  threadgroup uint tg_anc[16];
  threadgroup ushort tg_par[16];

  {
    const uint tid = sg * 32u + lane;
    prep_kk[tid] = 0.0f;
    prep_kq[tid] = 0.0f;
  }
  if (sg == 0u && lane < 16u) {
    tg_par[lane] = (lane < T) ? tree_rows[lane].parent : ushort(0xFFFFu);
    tg_anc[lane] = (lane < T) ? tree_rows[lane].anc_mask : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inverse_scale = rsqrt(128.0f);
  for (uint u = sg; u < 16u; u += 8u) {
    if (u < T) {
      threadgroup float *k_row = tg_k + u * 128u;
      gdn_tree_conv_silu_vec4(qkv, conv_weight, history, replay_qkv, true,
                              params.conv_width, u, tg_par, k_head_offset, lane,
                              k_row);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const float k0 = k_row[lane + 0u];
      const float k1 = k_row[lane + 32u];
      const float k2 = k_row[lane + 64u];
      const float k3 = k_row[lane + 96u];
      float key_square = fma(k0, k0, 0.0f);
      key_square = fma(k1, k1, key_square);
      key_square = fma(k2, k2, key_square);
      key_square = fma(k3, k3, key_square);
      const float key_inverse =
          rsqrt(simd_sum(key_square) / 128.0f + 1.0e-6f);
      const float nk0 = k0 * key_inverse * inverse_scale;
      const float nk1 = k1 * key_inverse * inverse_scale;
      const float nk2 = k2 * key_inverse * inverse_scale;
      const float nk3 = k3 * key_inverse * inverse_scale;
      k_row[lane + 0u] = nk0;
      k_row[lane + 32u] = nk1;
      k_row[lane + 64u] = nk2;
      k_row[lane + 96u] = nk3;
      const ulong k_rec_base = ulong(u) * key_width + q_head_offset;
      replay_keys[k_rec_base + lane + 0u] = nk0;
      replay_keys[k_rec_base + lane + 32u] = nk1;
      replay_keys[k_rec_base + lane + 64u] = nk2;
      replay_keys[k_rec_base + lane + 96u] = nk3;
      const ulong pk_base = ulong(u) * 128ul;
      prep_k[pk_base + lane + 0u] = nk0;
      prep_k[pk_base + lane + 32u] = nk1;
      prep_k[pk_base + lane + 64u] = nk2;
      prep_k[pk_base + lane + 96u] = nk3;
    } else {
      const ulong tail_base = ulong(u) * 128ul;
      prep_k[tail_base + lane + 0u] = 0.0f;
      prep_k[tail_base + lane + 32u] = 0.0f;
      prep_k[tail_base + lane + 64u] = 0.0f;
      prep_k[tail_base + lane + 96u] = 0.0f;
      prep_q[tail_base + lane + 0u] = 0.0f;
      prep_q[tail_base + lane + 32u] = 0.0f;
      prep_q[tail_base + lane + 64u] = 0.0f;
      prep_q[tail_base + lane + 96u] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint u = sg; u < T; u += 8u) {
    const uint k_off = u * 128u;
    const float nk0 = tg_k[k_off + lane + 0u];
    const float nk1 = tg_k[k_off + lane + 32u];
    const float nk2 = tg_k[k_off + lane + 64u];
    const float nk3 = tg_k[k_off + lane + 96u];
    uint mask = tg_anc[u] & ~(1u << u);
    while (mask != 0u) {
      const uint a_idx = ctz(mask);
      mask &= (mask - 1u);
      const uint ak_off = a_idx * 128u;
      float kk = fma(tg_k[ak_off + lane + 0u], nk0, 0.0f);
      kk = fma(tg_k[ak_off + lane + 32u], nk1, kk);
      kk = fma(tg_k[ak_off + lane + 64u], nk2, kk);
      kk = fma(tg_k[ak_off + lane + 96u], nk3, kk);
      const float s = simd_sum(kk);
      if (lane == 0u) {
        prep_kk[a_idx * 16u + u] = s;
      }
    }
  }

  for (uint u_blk = 0u; u_blk < T; u_blk += 8u) {
    const uint u_my = u_blk + sg;
    if (u_my < T) {
      threadgroup float *q_row = tg_q + sg * 128u;
      gdn_tree_conv_silu_vec4(qkv, conv_weight, history, replay_qkv, true,
                              params.conv_width, u_my, tg_par, q_head_offset,
                              lane, q_row);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const float q0 = q_row[lane + 0u];
      const float q1 = q_row[lane + 32u];
      const float q2 = q_row[lane + 64u];
      const float q3 = q_row[lane + 96u];
      float query_square = fma(q0, q0, 0.0f);
      query_square = fma(q1, q1, query_square);
      query_square = fma(q2, q2, query_square);
      query_square = fma(q3, q3, query_square);
      const float query_inverse =
          rsqrt(simd_sum(query_square) / 128.0f + 1.0e-6f);
      const float q_scale = query_inverse * inverse_scale * inverse_scale;
      const float nq0 = q0 * q_scale;
      const float nq1 = q1 * q_scale;
      const float nq2 = q2 * q_scale;
      const float nq3 = q3 * q_scale;
      const ulong pq_base = ulong(u_my) * 128ul;
      prep_q[pq_base + lane + 0u] = nq0;
      prep_q[pq_base + lane + 32u] = nq1;
      prep_q[pq_base + lane + 64u] = nq2;
      prep_q[pq_base + lane + 96u] = nq3;
      uint mask = tg_anc[u_my];
      while (mask != 0u) {
        const uint a_idx = ctz(mask);
        mask &= (mask - 1u);
        const uint ak_off = a_idx * 128u;
        float kq = fma(tg_k[ak_off + lane + 0u], nq0, 0.0f);
        kq = fma(tg_k[ak_off + lane + 32u], nq1, kq);
        kq = fma(tg_k[ak_off + lane + 64u], nq2, kq);
        kq = fma(tg_k[ak_off + lane + 96u], nq3, kq);
        const float s = simd_sum(kq);
        if (lane == 0u) {
          prep_kq[u_my * 16u + a_idx] = s;
        }
      }
    }
  }
}

template <bool OutF16, typename StateT>
__attribute__((always_inline))
inline void gdn_verify_tree16_s8_fast_impl(
    device const bfloat *qkv,
    device const bfloat *conv_weight,
    device const bfloat *history,
    device const bfloat *a,
    device const bfloat *b,
    device const bfloat *a_log,
    device const bfloat *dt_bias,
    device const StateT *state,
    device const bfloat *z,
    device const bfloat *norm_weight,
    device bfloat *out_bf16,
    device half *out_f16,
    device bfloat *replay_qkv,
    device float *replay_keys,
    device float *replay_decays,
    device float *replay_deltas,
    device atomic_uint *rec_scratch_u32,
    device atomic_uint *done_buf,
    device const SpecTreeRow *tree_rows,
    device const float *prep_buf,
    constant GdnLayerParams &params,
    threadgroup float *tg_m0,
    threadgroup float *tg_p0,
    threadgroup float *tg_v,
    threadgroup float *tg_del,
    threadgroup float *tg_decay_mat,
    threadgroup float *tg_wkk,
    threadgroup float *tg_wkq,
    threadgroup float *tg_decay,
    threadgroup float *tg_beta,
    threadgroup float *tg_decay_base,
    threadgroup uint *tg_anc,
    threadgroup ushort *tg_par,
    threadgroup uint &tg_is_last_head,
    uint lane,
    uint sg,
    uint3 tg_position) {
  (void)replay_keys;
  constexpr uint kSlices = 8u;
  constexpr uint kRowsPerTg = 16u;
  constexpr uint kTokRecU32Stride = 8u;
  constexpr uint kSliceRecU32Stride = 16u * kTokRecU32Stride;

  const uint slice = tg_position.x;
  const uint value_head = tg_position.y;
  if (value_head >= params.value_heads || slice >= kSlices) {
    return;
  }
  const ulong value_width = ulong(params.value_heads) * 128ul;
  const uint T = min(params.tokens, 16u);
  if (T == 0u) {
    if constexpr (OutF16) {
      if (slice == 0u) {
        for (uint r = sg; r < 16u; r += 4u) {
          device half *dst_row =
              out_f16 + ulong(r) * value_width + ulong(value_head) * 128ul;
          dst_row[lane + 0u] = half(0.0h);
          dst_row[lane + 32u] = half(0.0h);
          dst_row[lane + 64u] = half(0.0h);
          dst_row[lane + 96u] = half(0.0h);
        }
      }
    }
    return;
  }

  const uint repeat = params.value_heads / params.key_heads;
  const uint key_head = value_head / repeat;
  const uint key_width = params.key_heads * 128u;
  const ulong v_head_offset =
      ulong(2u * key_width) + ulong(value_head) * 128ul;
  const uint slice_row0 = slice * kRowsPerTg;
  const float dt_bias_val = float(dt_bias[value_head]);
  const float neg_exp_a = -exp(float(a_log[value_head]));
  const ulong slice_rec_u32_base =
      (ulong(value_head) * ulong(kSlices) + ulong(slice)) *
      ulong(kSliceRecU32Stride);
  const uint tid = sg * 32u + lane;

  tg_decay_mat[tid] = 0.0f;
  tg_decay_mat[128u + tid] = 0.0f;
  if (sg == 0u && lane < 16u) {
    tg_par[lane] = (lane < T) ? tree_rows[lane].parent : ushort(0xFFFFu);
    tg_anc[lane] = (lane < T) ? tree_rows[lane].anc_mask : 0u;
  } else if (sg == 1u && lane < 16u) {
    if (lane < T) {
      const ulong h_idx =
          ulong(lane) * ulong(params.value_heads) + ulong(value_head);
      const float activation = float(a[h_idx]) + dt_bias_val;
      const float softplus =
          activation > 20.0f ? activation : log(1.0f + exp(activation));
      const float dec = exp(neg_exp_a * softplus);
      const float bet = 1.0f / (1.0f + exp(-float(b[h_idx])));
      tg_decay[lane] = dec;
      tg_beta[lane] = bet;
      if (slice == 0u) {
        replay_decays[h_idx] = dec;
      }
    } else {
      tg_decay[lane] = 1.0f;
      tg_beta[lane] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    if (lane == 0u) {
      tg_decay_base[0] = tg_decay[0];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint u = 0u; u < T; ++u) {
      if (lane < 16u) {
        const uint par = tg_par[u];
        if (par < u) {
          if (lane == 0u) {
            tg_decay_base[u] = tg_decay_base[par] * tg_decay[u];
          }
          if (lane < u) {
            tg_decay_mat[u * 16u + lane] =
                tg_decay_mat[par * 16u + lane] * tg_decay[u];
          }
        } else {
          if (lane == 0u) {
            tg_decay_base[u] = tg_decay[u];
          }
        }
        if (lane == u) {
          tg_decay_mat[u * 16u + u] = 1.0f;
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  for (uint u = sg; u < T; u += 4u) {
    if (lane < 4u) {
      gdn_tree_conv_silu_vec4(qkv, conv_weight, history, replay_qkv, true,
                              params.conv_width, u, tg_par,
                              v_head_offset + ulong(slice_row0), lane,
                              tg_v + u * kRowsPerTg);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const float *prep_kk = prep_buf + 65536ul + ulong(key_head) * 256ul;
  device const float *prep_kq = prep_buf + 69632ul + ulong(key_head) * 256ul;
  for (uint pass = 0u; pass < 2u; ++pass) {
    const uint idx = pass * 128u + tid;
    const uint u = idx >> 4u;
    const uint a_idx = idx & 15u;
    const float dm = tg_decay_mat[idx];
    tg_wkq[idx] = dm * prep_kq[idx];
    tg_wkk[a_idx * 16u + u] = dm * prep_kk[a_idx * 16u + u];
  }

  device const float *prep_k = prep_buf + (ulong(key_head) * 16ul) * 128ul;
  device const float *prep_q =
      prep_buf + 32768ul + (ulong(key_head) * 16ul) * 128ul;
  if constexpr (!GdnIsHalf<StateT>::value) {
    const uint sg_r = (sg >> 1u) * 8u;
    const uint sg_c = (sg & 1u) * 8u;
    simdgroup_float8x8 acc_m = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_p = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    device const float *s_ptr =
        state + ulong(value_head * 128u + slice_row0 + sg_r) * 128ul;
    device const float *k_ptr = prep_k + ulong(sg_c) * 128ul;
    device const float *q_ptr = prep_q + ulong(sg_c) * 128ul;
    #pragma clang loop unroll(enable)
    for (uint k = 0u; k < 128u; k += 8u) {
      simdgroup_float8x8 mS, mK, mQ;
      simdgroup_load(mS, s_ptr + k, 128ul, ulong2(0ul, 0ul), false);
      simdgroup_load(mK, k_ptr + k, 128ul, ulong2(0ul, 0ul), true);
      simdgroup_multiply_accumulate(acc_m, mS, mK, acc_m);
      simdgroup_load(mQ, q_ptr + k, 128ul, ulong2(0ul, 0ul), true);
      simdgroup_multiply_accumulate(acc_p, mS, mQ, acc_p);
    }
    simdgroup_store(acc_m, tg_m0 + sg_r * 16u + sg_c, 16ul, ulong2(0ul, 0ul),
                    false);
    simdgroup_store(acc_p, tg_p0 + sg_r * 16u + sg_c, 16ul, ulong2(0ul, 0ul),
                    false);
  } else {
    for (uint r_off = 0u; r_off < 4u; ++r_off) {
      const uint row_local = sg * 4u + r_off;
      device const StateT *st =
          state + ulong(value_head * 128u + slice_row0 + row_local) * 128ul;
      const float s0 = gdn_load_state1(st + lane + 0u);
      const float s1 = gdn_load_state1(st + lane + 32u);
      const float s2 = gdn_load_state1(st + lane + 64u);
      const float s3 = gdn_load_state1(st + lane + 96u);
      for (uint u = 0u; u < T; ++u) {
        const ulong uk = ulong(u) * 128ul;
        const float dm =
            fma(s0, prep_k[uk + lane + 0u],
                fma(s1, prep_k[uk + lane + 32u],
                    fma(s2, prep_k[uk + lane + 64u],
                        s3 * prep_k[uk + lane + 96u])));
        const float dp =
            fma(s0, prep_q[uk + lane + 0u],
                fma(s1, prep_q[uk + lane + 32u],
                    fma(s2, prep_q[uk + lane + 64u],
                        s3 * prep_q[uk + lane + 96u])));
        const float sm = simd_sum(dm);
        const float sp = simd_sum(dp);
        if (lane == 0u) {
          tg_m0[row_local * 16u + u] = sm;
          tg_p0[row_local * 16u + u] = sp;
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float del[16];
    if (lane < 16u) {
      const ulong row_global = ulong(value_head) * 128ul + ulong(slice_row0) + lane;
      for (uint u = 0u; u < T; ++u) {
        float mem = tg_m0[lane * 16u + u] * tg_decay_base[u];
        uint mask = tg_anc[u] & ~(1u << u);
        while (mask != 0u) {
          const uint a_idx = ctz(mask);
          mask &= (mask - 1u);
          mem = fma(tg_wkk[a_idx * 16u + u], del[a_idx], mem);
        }
        const float d = (tg_v[u * 16u + lane] - mem) * tg_beta[u];
        del[u] = d;
        tg_del[u * 16u + lane] = d;
        replay_deltas[ulong(u) * value_width + row_global] = d;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint u = sg; u < T; u += 4u) {
    ushort bf_me = 0u;
    if (lane < 16u) {
      float proj = tg_p0[lane * 16u + u] * tg_decay_base[u];
      uint mask = tg_anc[u];
      while (mask != 0u) {
        const uint a_idx = ctz(mask);
        mask &= (mask - 1u);
        proj = fma(tg_wkq[u * 16u + a_idx], tg_del[a_idx * 16u + lane], proj);
      }
      bf_me = as_type<ushort>(bfloat(proj));
    }
    const ushort bf_odd = simd_shuffle_xor(bf_me, ushort(1u));
    if (lane < 16u && (lane & 1u) == 0u) {
      const ulong rec_base = slice_rec_u32_base +
                             ulong(u) * ulong(kTokRecU32Stride) +
                             ulong(lane >> 1u);
      const uint packed = uint(bf_me) | (uint(bf_odd) << 16u);
      atomic_store_explicit(&rec_scratch_u32[rec_base], packed,
                            memory_order_relaxed);
    }
  }

  threadgroup_barrier(mem_flags::mem_device);
  if (sg == 0u && lane == 0u) {
    device atomic_uint *head_done = &done_buf[ulong(value_head) * 32ul];
#if defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
    const uint prev_h = atomic_fetch_add_explicit(
        head_done, 1u, memory_order_acq_rel, mem_flags::mem_device);
#else
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                        thread_scope_device);
    const uint prev_h =
        atomic_fetch_add_explicit(head_done, 1u, memory_order_relaxed);
#endif
    if (prev_h == kSlices - 1u) {
      atomic_store_explicit(head_done, 0u, memory_order_relaxed);
      tg_is_last_head = 1u;
    } else {
      tg_is_last_head = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_is_last_head == 0u) {
    return;
  }
#if !defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
#endif

  constexpr uint kSliceShift = 4u;
  constexpr uint kSliceMask = kRowsPerTg - 1u;
  const ulong head_slice0 = ulong(value_head) * ulong(kSlices);
  const uint norm_iters = OutF16 ? 16u : T;
  const float nw0 = float(norm_weight[lane + 0u]);
  const float nw1 = float(norm_weight[lane + 32u]);
  const float nw2 = float(norm_weight[lane + 64u]);
  const float nw3 = float(norm_weight[lane + 96u]);

  for (uint tok = sg; tok < norm_iters; tok += 4u) {
    const ulong tok_head_off =
        ulong(tok) * value_width + ulong(value_head) * 128ul;
    if constexpr (OutF16) {
      if (tok >= T) {
        device half *dst_pad = out_f16 + tok_head_off;
        dst_pad[lane + 0u] = half(0.0h);
        dst_pad[lane + 32u] = half(0.0h);
        dst_pad[lane + 64u] = half(0.0h);
        dst_pad[lane + 96u] = half(0.0h);
        continue;
      }
    }
    auto load_rec = [&](uint feature) -> float {
      const uint sl = feature >> kSliceShift;
      const uint off = (feature & kSliceMask) >> 1u;
      const ulong idx = (head_slice0 + ulong(sl)) * ulong(kSliceRecU32Stride) +
                        ulong(tok) * ulong(kTokRecU32Stride) + ulong(off);
      const uint u =
          atomic_load_explicit(&rec_scratch_u32[idx], memory_order_relaxed);
      return float(as_type<bfloat>(
          ushort((feature & 1u) ? (u >> 16u) : (u & 0xFFFFu))));
    };
    const float rv0 = load_rec(lane + 0u);
    const float rv1 = load_rec(lane + 32u);
    const float rv2 = load_rec(lane + 64u);
    const float rv3 = load_rec(lane + 96u);
    float square_sum = fma(rv0, rv0, 0.0f);
    square_sum = fma(rv1, rv1, square_sum);
    square_sum = fma(rv2, rv2, square_sum);
    square_sum = fma(rv3, rv3, square_sum);
    const float inverse =
        rsqrt(simd_sum(square_sum) / 128.0f + params.epsilon);
    device const bfloat *gate = z + tok_head_off;
    auto write_feat = [&](uint feature, float rv, float nw) {
      const float gate_value = float(gate[feature]);
      const float normalized = rv * inverse * nw;
      const float gated_val =
          normalized * gate_value / (1.0f + exp(-gate_value));
      if constexpr (OutF16) {
        const float gated = float(bfloat(gated_val));
        out_f16[tok_head_off + feature] =
            half(clamp(gated, -65504.0f, 65504.0f));
      } else {
        out_bf16[tok_head_off + feature] = bfloat(gated_val);
      }
    };
    write_feat(lane + 0u, rv0, nw0);
    write_feat(lane + 32u, rv1, nw1);
    write_feat(lane + 64u, rv2, nw2);
    write_feat(lane + 96u, rv3, nw3);
  }
}

#define DEFINE_STD_GDN_VERIFY_TREE16_FAST_BF16(NAME, STATE_T)                  \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void NAME(                                                            \
      device const bfloat *qkv [[buffer(0)]],                                  \
      device const bfloat *conv_weight [[buffer(1)]],                          \
      device const bfloat *history [[buffer(2)]],                              \
      device const bfloat *a [[buffer(3)]],                                    \
      device const bfloat *b [[buffer(4)]],                                    \
      device const bfloat *a_log [[buffer(5)]],                                \
      device const bfloat *dt_bias [[buffer(6)]],                              \
      device const STATE_T *state [[buffer(7)]],                               \
      device const bfloat *z [[buffer(8)]],                                    \
      device const bfloat *norm_weight [[buffer(9)]],                          \
      device bfloat *output [[buffer(10)]],                                    \
      device bfloat *replay_qkv [[buffer(11)]],                                \
      device float *replay_keys [[buffer(12)]],                                \
      device float *replay_decays [[buffer(13)]],                              \
      device float *replay_deltas [[buffer(14)]],                              \
      device atomic_uint *rec_scratch_u32 [[buffer(15)]],                      \
      device atomic_uint *done_buf [[buffer(16)]],                             \
      device const SpecTreeRow *tree_rows [[buffer(17)]],                      \
      device const float *prep_buf [[buffer(18)]],                             \
      constant GdnLayerParams &params [[buffer(19)]],                          \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg_position [[threadgroup_position_in_grid]]) {                    \
    threadgroup float tg_m0[16u * 16u];                                        \
    threadgroup float tg_p0[16u * 16u];                                        \
    threadgroup float tg_v[16u * 16u];                                         \
    threadgroup float tg_del[16u * 16u];                                       \
    threadgroup float tg_decay_mat[16u * 16u];                                 \
    threadgroup float tg_wkk[16u * 16u];                                       \
    threadgroup float tg_wkq[16u * 16u];                                       \
    threadgroup float tg_decay[16];                                            \
    threadgroup float tg_beta[16];                                             \
    threadgroup float tg_decay_base[16];                                       \
    threadgroup uint tg_anc[16];                                               \
    threadgroup ushort tg_par[16];                                             \
    threadgroup uint tg_is_last_head;                                          \
    gdn_verify_tree16_s8_fast_impl<false, STATE_T>(                            \
        qkv, conv_weight, history, a, b, a_log, dt_bias, state, z,             \
        norm_weight, output, nullptr, replay_qkv, replay_keys, replay_decays,  \
        replay_deltas, rec_scratch_u32, done_buf, tree_rows, prep_buf, params, \
        tg_m0, tg_p0, tg_v, tg_del, tg_decay_mat, tg_wkk, tg_wkq, tg_decay,    \
        tg_beta, tg_decay_base, tg_anc, tg_par, tg_is_last_head, lane, sg,     \
        tg_position);                                                          \
  }

#define DEFINE_STD_GDN_VERIFY_TREE16_FAST_F16(NAME, STATE_T)                   \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void NAME(                                                            \
      device const bfloat *qkv [[buffer(0)]],                                  \
      device const bfloat *conv_weight [[buffer(1)]],                          \
      device const bfloat *history [[buffer(2)]],                              \
      device const bfloat *a [[buffer(3)]],                                    \
      device const bfloat *b [[buffer(4)]],                                    \
      device const bfloat *a_log [[buffer(5)]],                                \
      device const bfloat *dt_bias [[buffer(6)]],                              \
      device const STATE_T *state [[buffer(7)]],                               \
      device const bfloat *z [[buffer(8)]],                                    \
      device const bfloat *norm_weight [[buffer(9)]],                          \
      device half *output_f16 [[buffer(10)]],                                  \
      device bfloat *replay_qkv [[buffer(11)]],                                \
      device float *replay_keys [[buffer(12)]],                                \
      device float *replay_decays [[buffer(13)]],                              \
      device float *replay_deltas [[buffer(14)]],                              \
      device atomic_uint *rec_scratch_u32 [[buffer(15)]],                      \
      device atomic_uint *done_buf [[buffer(16)]],                             \
      device const SpecTreeRow *tree_rows [[buffer(17)]],                      \
      device const float *prep_buf [[buffer(18)]],                             \
      constant GdnLayerParams &params [[buffer(19)]],                          \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg_position [[threadgroup_position_in_grid]]) {                    \
    threadgroup float tg_m0[16u * 16u];                                        \
    threadgroup float tg_p0[16u * 16u];                                        \
    threadgroup float tg_v[16u * 16u];                                         \
    threadgroup float tg_del[16u * 16u];                                       \
    threadgroup float tg_decay_mat[16u * 16u];                                 \
    threadgroup float tg_wkk[16u * 16u];                                       \
    threadgroup float tg_wkq[16u * 16u];                                       \
    threadgroup float tg_decay[16];                                            \
    threadgroup float tg_beta[16];                                             \
    threadgroup float tg_decay_base[16];                                       \
    threadgroup uint tg_anc[16];                                               \
    threadgroup ushort tg_par[16];                                             \
    threadgroup uint tg_is_last_head;                                          \
    gdn_verify_tree16_s8_fast_impl<true, STATE_T>(                             \
        qkv, conv_weight, history, a, b, a_log, dt_bias, state, z,             \
        norm_weight, nullptr, output_f16, replay_qkv, replay_keys,             \
        replay_decays, replay_deltas, rec_scratch_u32, done_buf, tree_rows,    \
        prep_buf, params, tg_m0, tg_p0, tg_v, tg_del, tg_decay_mat, tg_wkk,    \
        tg_wkq, tg_decay, tg_beta, tg_decay_base, tg_anc, tg_par,              \
        tg_is_last_head, lane, sg, tg_position);                               \
  }

DEFINE_STD_GDN_VERIFY_TREE16_FAST_BF16(omlx_m5_gdn_verify_tree16_s8_fast, float)
DEFINE_STD_GDN_VERIFY_TREE16_FAST_F16(omlx_m5_gdn_verify_tree16_s8_fast_f16,
                                      float)
DEFINE_STD_GDN_VERIFY_TREE16_FAST_BF16(
    omlx_m5_gdn_verify_tree16_s8_fast_f16state, half)
DEFINE_STD_GDN_VERIFY_TREE16_FAST_F16(
    omlx_m5_gdn_verify_tree16_s8_fast_f16_f16state, half)

#undef DEFINE_STD_GDN_VERIFY_TREE16_FAST_BF16
#undef DEFINE_STD_GDN_VERIFY_TREE16_FAST_F16

// ============================================================================
// [MODEL:Qwen3.8-27B] Stage 7 (WI7.3): 80-Core prep_v2 + 4-SG fast_v2 (FP32 exact)
// prep_v2 spreads k+kk, q[0..7]+kq[0..7], q[8..15]+kq[8..15], and value-head
// decay/beta/decay_base/decay_mat across 5*key_heads = 80 TGs (1 full M5 Ultra wave).
// fast_v2 eliminates 8x redundant softplus/exp/sigmoid/decay_mat work across 384 TGs
// and parallelizes the 16-column tree recurrence across all 4 SIMDgroups (4 lanes/SG).
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_gdn_tree16_prep_qk_gram_v2(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device const bfloat *history [[buffer(2)]],
    device const bfloat *a [[buffer(3)]],
    device const bfloat *b [[buffer(4)]],
    device const bfloat *a_log [[buffer(5)]],
    device const bfloat *dt_bias [[buffer(6)]],
    device bfloat *replay_qkv [[buffer(7)]],
    device float *replay_keys [[buffer(8)]],
    device float *replay_decays [[buffer(9)]],
    device const SpecTreeRow *tree_rows [[buffer(10)]],
    device float *prep_buf [[buffer(11)]],
    constant GdnLayerParams &params [[buffer(12)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  const uint sub = tg_position.x;
  const uint key_head = tg_position.y;
  if (sub >= 5u || key_head >= params.key_heads || key_head >= 16u ||
      params.key_dim != 128u || params.tokens == 0u) {
    return;
  }
  const uint T = min(params.tokens, 16u);
  const uint tid = sg * 32u + lane;
  const ulong key_width = ulong(params.key_heads) * 128ul;
  const ulong q_head_offset = ulong(key_head) * 128ul;
  const ulong k_head_offset = key_width + q_head_offset;

  threadgroup float tg_k[16u * 128u];
  threadgroup float tg_q[8u * 128u];
  threadgroup uint tg_anc[16];
  threadgroup ushort tg_par[16];

  if (sg == 0u && lane < 16u) {
    tg_par[lane] = (lane < T) ? tree_rows[lane].parent : ushort(0xFFFFu);
    tg_anc[lane] = (lane < T) ? tree_rows[lane].anc_mask : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inverse_scale = rsqrt(128.0f);

  if (sub <= 2u) {
    device float *prep_k = prep_buf + (ulong(key_head) * 16ul) * 128ul;
    device float *prep_q = prep_buf + 32768ul + (ulong(key_head) * 16ul) * 128ul;
    device float *prep_kk = prep_buf + 65536ul + ulong(key_head) * 256ul;
    device float *prep_kq = prep_buf + 69632ul + ulong(key_head) * 256ul;

    if (sub == 0u) {
      prep_kk[tid] = 0.0f;
    } else if (sub == 1u) {
      if (tid < 128u) {
        prep_kq[tid] = 0.0f;
      }
    } else {
      if (tid < 128u) {
        prep_kq[128u + tid] = 0.0f;
      }
    }

    const bool write_k = (sub == 0u);
    for (uint u = sg; u < 16u; u += 8u) {
      if (u < T) {
        threadgroup float *k_row = tg_k + u * 128u;
        gdn_tree_conv_silu_vec4(qkv, conv_weight, history, replay_qkv, write_k,
                                params.conv_width, u, tg_par, k_head_offset, lane,
                                k_row);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const float k0 = k_row[lane + 0u];
        const float k1 = k_row[lane + 32u];
        const float k2 = k_row[lane + 64u];
        const float k3 = k_row[lane + 96u];
        float key_square = fma(k0, k0, 0.0f);
        key_square = fma(k1, k1, key_square);
        key_square = fma(k2, k2, key_square);
        key_square = fma(k3, k3, key_square);
        const float key_inverse =
            rsqrt(simd_sum(key_square) / 128.0f + 1.0e-6f);
        const float nk0 = k0 * key_inverse * inverse_scale;
        const float nk1 = k1 * key_inverse * inverse_scale;
        const float nk2 = k2 * key_inverse * inverse_scale;
        const float nk3 = k3 * key_inverse * inverse_scale;
        k_row[lane + 0u] = nk0;
        k_row[lane + 32u] = nk1;
        k_row[lane + 64u] = nk2;
        k_row[lane + 96u] = nk3;
        if (write_k) {
          const ulong k_rec_base = ulong(u) * key_width + q_head_offset;
          replay_keys[k_rec_base + lane + 0u] = nk0;
          replay_keys[k_rec_base + lane + 32u] = nk1;
          replay_keys[k_rec_base + lane + 64u] = nk2;
          replay_keys[k_rec_base + lane + 96u] = nk3;
          const ulong pk_base = ulong(u) * 128ul;
          prep_k[pk_base + lane + 0u] = nk0;
          prep_k[pk_base + lane + 32u] = nk1;
          prep_k[pk_base + lane + 64u] = nk2;
          prep_k[pk_base + lane + 96u] = nk3;
        }
      } else if (write_k) {
        const ulong tail_base = ulong(u) * 128ul;
        prep_k[tail_base + lane + 0u] = 0.0f;
        prep_k[tail_base + lane + 32u] = 0.0f;
        prep_k[tail_base + lane + 64u] = 0.0f;
        prep_k[tail_base + lane + 96u] = 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sub == 0u) {
      for (uint u = sg; u < T; u += 8u) {
        const uint k_off = u * 128u;
        const float nk0 = tg_k[k_off + lane + 0u];
        const float nk1 = tg_k[k_off + lane + 32u];
        const float nk2 = tg_k[k_off + lane + 64u];
        const float nk3 = tg_k[k_off + lane + 96u];
        uint mask = tg_anc[u] & ~(1u << u);
        while (mask != 0u) {
          const uint a_idx = ctz(mask);
          mask &= (mask - 1u);
          const uint ak_off = a_idx * 128u;
          float kk = fma(tg_k[ak_off + lane + 0u], nk0, 0.0f);
          kk = fma(tg_k[ak_off + lane + 32u], nk1, kk);
          kk = fma(tg_k[ak_off + lane + 64u], nk2, kk);
          kk = fma(tg_k[ak_off + lane + 96u], nk3, kk);
          const float s = simd_sum(kk);
          if (lane == 0u) {
            prep_kk[a_idx * 16u + u] = s;
          }
        }
      }
    } else {
      const uint u_my = ((sub == 1u) ? 0u : 8u) + sg;
      const ulong pq_base = ulong(u_my) * 128ul;
      if (u_my < T) {
        threadgroup float *q_row = tg_q + sg * 128u;
        gdn_tree_conv_silu_vec4(qkv, conv_weight, history, replay_qkv, true,
                                params.conv_width, u_my, tg_par, q_head_offset,
                                lane, q_row);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const float q0 = q_row[lane + 0u];
        const float q1 = q_row[lane + 32u];
        const float q2 = q_row[lane + 64u];
        const float q3 = q_row[lane + 96u];
        float query_square = fma(q0, q0, 0.0f);
        query_square = fma(q1, q1, query_square);
        query_square = fma(q2, q2, query_square);
        query_square = fma(q3, q3, query_square);
        const float query_inverse =
            rsqrt(simd_sum(query_square) / 128.0f + 1.0e-6f);
        const float q_scale = query_inverse * inverse_scale * inverse_scale;
        const float nq0 = q0 * q_scale;
        const float nq1 = q1 * q_scale;
        const float nq2 = q2 * q_scale;
        const float nq3 = q3 * q_scale;
        prep_q[pq_base + lane + 0u] = nq0;
        prep_q[pq_base + lane + 32u] = nq1;
        prep_q[pq_base + lane + 64u] = nq2;
        prep_q[pq_base + lane + 96u] = nq3;
        uint mask = tg_anc[u_my];
        while (mask != 0u) {
          const uint a_idx = ctz(mask);
          mask &= (mask - 1u);
          const uint ak_off = a_idx * 128u;
          float kq = fma(tg_k[ak_off + lane + 0u], nq0, 0.0f);
          kq = fma(tg_k[ak_off + lane + 32u], nq1, kq);
          kq = fma(tg_k[ak_off + lane + 64u], nq2, kq);
          kq = fma(tg_k[ak_off + lane + 96u], nq3, kq);
          const float s = simd_sum(kq);
          if (lane == 0u) {
            prep_kq[u_my * 16u + a_idx] = s;
          }
        }
      } else {
        prep_q[pq_base + lane + 0u] = 0.0f;
        prep_q[pq_base + lane + 32u] = 0.0f;
        prep_q[pq_base + lane + 64u] = 0.0f;
        prep_q[pq_base + lane + 96u] = 0.0f;
      }
    }
    return;
  }

  // sub == 3 or 4: precompute per-value-head decay, beta, decay_base, decay_mat[16x16].
  const uint repeat = params.value_heads / params.key_heads;
  const uint vi_begin = (sub == 3u) ? 0u : 2u;
  const uint vi_end = (sub == 3u) ? min(2u, repeat) : repeat;
  threadgroup float *tg_decay_mat = tg_q;             // 256 floats inside tg_q (1024 floats)
  threadgroup float *tg_decay = tg_q + 256u;          // 16 floats
  threadgroup float *tg_beta = tg_q + 272u;           // 16 floats
  threadgroup float *tg_decay_base = tg_q + 288u;     // 16 floats

  for (uint vi = vi_begin; vi < vi_end; ++vi) {
    const uint value_head = key_head * repeat + vi;
    if (value_head >= params.value_heads || value_head >= 48u) {
      continue;
    }
    tg_decay_mat[tid] = 0.0f;
    if (sg == 0u && lane < 16u) {
      if (lane < T) {
        const float dt_bias_val = float(dt_bias[value_head]);
        const float neg_exp_a = -exp(float(a_log[value_head]));
        const ulong h_idx =
            ulong(lane) * ulong(params.value_heads) + ulong(value_head);
        const float activation = float(a[h_idx]) + dt_bias_val;
        const float softplus =
            activation > 20.0f ? activation : log(1.0f + exp(activation));
        const float dec = exp(neg_exp_a * softplus);
        const float bet = 1.0f / (1.0f + exp(-float(b[h_idx])));
        tg_decay[lane] = dec;
        tg_beta[lane] = bet;
        replay_decays[h_idx] = dec;
      } else {
        tg_decay[lane] = 1.0f;
        tg_beta[lane] = 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      if (lane == 0u) {
        tg_decay_base[0] = tg_decay[0];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (uint u = 0u; u < T; ++u) {
        if (lane < 16u) {
          const uint par = tg_par[u];
          if (par < u) {
            if (lane == 0u) {
              tg_decay_base[u] = tg_decay_base[par] * tg_decay[u];
            }
            if (lane < u) {
              tg_decay_mat[u * 16u + lane] =
                  tg_decay_mat[par * 16u + lane] * tg_decay[u];
            }
          } else {
            if (lane == 0u) {
              tg_decay_base[u] = tg_decay[u];
            }
          }
          if (lane == u) {
            tg_decay_mat[u * 16u + u] = 1.0f;
          }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *prep_vh = prep_buf + 73728ul + ulong(value_head) * 320ul;
    if (sg == 0u && lane < 16u) {
      prep_vh[0u + lane] = tg_decay[lane];
      prep_vh[16u + lane] = tg_beta[lane];
      prep_vh[32u + lane] = tg_decay_base[lane];
    }
    prep_vh[48u + tid] = tg_decay_mat[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template <bool OutF16, typename StateT>
__attribute__((always_inline))
inline void gdn_verify_tree16_s8_fast_v2_impl(
    device const bfloat *qkv,
    device const bfloat *conv_weight,
    device const bfloat *history,
    device const bfloat *a,
    device const bfloat *b,
    device const bfloat *a_log,
    device const bfloat *dt_bias,
    device const StateT *state,
    device const bfloat *z,
    device const bfloat *norm_weight,
    device bfloat *out_bf16,
    device half *out_f16,
    device bfloat *replay_qkv,
    device float *replay_keys,
    device float *replay_decays,
    device float *replay_deltas,
    device atomic_uint *rec_scratch_u32,
    device atomic_uint *done_buf,
    device const SpecTreeRow *tree_rows,
    device const float *prep_buf,
    constant GdnLayerParams &params,
    threadgroup float *tg_m0,
    threadgroup float *tg_p0,
    threadgroup float *tg_v,
    threadgroup float *tg_del,
    threadgroup float *tg_wkk,
    threadgroup float *tg_wkq,
    threadgroup float *tg_beta,
    threadgroup float *tg_decay_base,
    threadgroup uint *tg_anc,
    threadgroup ushort *tg_par,
    threadgroup uint &tg_is_last_head,
    uint lane,
    uint sg,
    uint3 tg_position) {
  (void)a;
  (void)b;
  (void)a_log;
  (void)dt_bias;
  (void)replay_keys;
  (void)replay_decays;
  constexpr uint kSlices = 8u;
  constexpr uint kRowsPerTg = 16u;
  constexpr uint kTokRecU32Stride = 8u;
  constexpr uint kSliceRecU32Stride = 16u * kTokRecU32Stride;

  const uint slice = tg_position.x;
  const uint value_head = tg_position.y;
  if (value_head >= params.value_heads || slice >= kSlices) {
    return;
  }
  const ulong value_width = ulong(params.value_heads) * 128ul;
  const uint T = min(params.tokens, 16u);
  if (T == 0u) {
    if constexpr (OutF16) {
      if (slice == 0u) {
        for (uint r = sg; r < 16u; r += 4u) {
          device half *dst_row =
              out_f16 + ulong(r) * value_width + ulong(value_head) * 128ul;
          dst_row[lane + 0u] = half(0.0h);
          dst_row[lane + 32u] = half(0.0h);
          dst_row[lane + 64u] = half(0.0h);
          dst_row[lane + 96u] = half(0.0h);
        }
      }
    }
    return;
  }

  const uint repeat = params.value_heads / params.key_heads;
  const uint key_head = value_head / repeat;
  const uint key_width = params.key_heads * 128u;
  const ulong v_head_offset =
      ulong(2u * key_width) + ulong(value_head) * 128ul;
  const uint slice_row0 = slice * kRowsPerTg;
  const ulong slice_rec_u32_base =
      (ulong(value_head) * ulong(kSlices) + ulong(slice)) *
      ulong(kSliceRecU32Stride);
  const uint tid = sg * 32u + lane;

  device const float *prep_vh = prep_buf + 73728ul + ulong(value_head) * 320ul;
  if (sg == 0u && lane < 16u) {
    tg_par[lane] = (lane < T) ? tree_rows[lane].parent : ushort(0xFFFFu);
    tg_anc[lane] = (lane < T) ? tree_rows[lane].anc_mask : 0u;
  } else if (sg == 1u && lane < 16u) {
    tg_beta[lane] = prep_vh[16u + lane];
    tg_decay_base[lane] = prep_vh[32u + lane];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint u = sg; u < T; u += 4u) {
    if (lane < 4u) {
      gdn_tree_conv_silu_vec4(qkv, conv_weight, history, replay_qkv, true,
                              params.conv_width, u, tg_par,
                              v_head_offset + ulong(slice_row0), lane,
                              tg_v + u * kRowsPerTg);
    }
  }

  device const float *prep_kk = prep_buf + 65536ul + ulong(key_head) * 256ul;
  device const float *prep_kq = prep_buf + 69632ul + ulong(key_head) * 256ul;
  device const float *prep_dm = prep_vh + 48ul;
  for (uint pass = 0u; pass < 2u; ++pass) {
    const uint idx = pass * 128u + tid;
    const uint u = idx >> 4u;
    const uint a_idx = idx & 15u;
    const float dm = prep_dm[idx];
    tg_wkq[idx] = dm * prep_kq[idx];
    tg_wkk[a_idx * 16u + u] = dm * prep_kk[a_idx * 16u + u];
  }

  device const float *prep_k = prep_buf + (ulong(key_head) * 16ul) * 128ul;
  device const float *prep_q =
      prep_buf + 32768ul + (ulong(key_head) * 16ul) * 128ul;
  if constexpr (!GdnIsHalf<StateT>::value) {
    const uint sg_r = (sg >> 1u) * 8u;
    const uint sg_c = (sg & 1u) * 8u;
    simdgroup_float8x8 acc_m = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_p = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    device const float *s_ptr =
        state + ulong(value_head * 128u + slice_row0 + sg_r) * 128ul;
    device const float *k_ptr = prep_k + ulong(sg_c) * 128ul;
    device const float *q_ptr = prep_q + ulong(sg_c) * 128ul;
    // [MODEL:Qwen3.8-27B] Stage 8B (WI8B.4): Keep unroll(enable) for peak 8x8 MMA throughput
    // (prof_wi7: 1.417 ms vs 1.482 ms unroll(disable), -0.163 ms vs v1 1.580 ms).
    #pragma clang loop unroll(enable)
    for (uint k = 0u; k < 128u; k += 8u) {
      simdgroup_float8x8 mS, mK, mQ;
      simdgroup_load(mS, s_ptr + k, 128ul, ulong2(0ul, 0ul), false);
      simdgroup_load(mK, k_ptr + k, 128ul, ulong2(0ul, 0ul), true);
      simdgroup_multiply_accumulate(acc_m, mS, mK, acc_m);
      simdgroup_load(mQ, q_ptr + k, 128ul, ulong2(0ul, 0ul), true);
      simdgroup_multiply_accumulate(acc_p, mS, mQ, acc_p);
    }
    simdgroup_store(acc_m, tg_m0 + sg_r * 16u + sg_c, 16ul, ulong2(0ul, 0ul),
                    false);
    simdgroup_store(acc_p, tg_p0 + sg_r * 16u + sg_c, 16ul, ulong2(0ul, 0ul),
                    false);
  } else {
    for (uint r_off = 0u; r_off < 4u; ++r_off) {
      const uint row_local = sg * 4u + r_off;
      device const StateT *st =
          state + ulong(value_head * 128u + slice_row0 + row_local) * 128ul;
      const float s0 = gdn_load_state1(st + lane + 0u);
      const float s1 = gdn_load_state1(st + lane + 32u);
      const float s2 = gdn_load_state1(st + lane + 64u);
      const float s3 = gdn_load_state1(st + lane + 96u);
      for (uint u = 0u; u < T; ++u) {
        const ulong uk = ulong(u) * 128ul;
        const float dm =
            fma(s0, prep_k[uk + lane + 0u],
                fma(s1, prep_k[uk + lane + 32u],
                    fma(s2, prep_k[uk + lane + 64u],
                        s3 * prep_k[uk + lane + 96u])));
        const float dp =
            fma(s0, prep_q[uk + lane + 0u],
                fma(s1, prep_q[uk + lane + 32u],
                    fma(s2, prep_q[uk + lane + 64u],
                        s3 * prep_q[uk + lane + 96u])));
        const float sm = simd_sum(dm);
        const float sp = simd_sum(dp);
        if (lane == 0u) {
          tg_m0[row_local * 16u + u] = sm;
          tg_p0[row_local * 16u + u] = sp;
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // [MODEL:Qwen3.8-27B] Stage 8B (WI8B.4): 4-SG parallel tree recurrence reading
  // tg_del directly from TG-SRAM (eliminates float del[16] -> <=62 GPR, 2x occupancy).
  if (lane < 4u) {
    const uint c = sg * 4u + lane;
    const ulong row_global =
        ulong(value_head) * 128ul + ulong(slice_row0) + c;
    for (uint u = 0u; u < T; ++u) {
      float mem = tg_m0[c * 16u + u] * tg_decay_base[u];
      uint mask = tg_anc[u] & ~(1u << u);
      while (mask != 0u) {
        const uint a_idx = ctz(mask);
        mask &= (mask - 1u);
        mem = fma(tg_wkk[a_idx * 16u + u], tg_del[a_idx * 16u + c], mem);
      }
      const float d = (tg_v[u * 16u + c] - mem) * tg_beta[u];
      tg_del[u * 16u + c] = d;
      replay_deltas[ulong(u) * value_width + row_global] = d;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint u = sg; u < T; u += 4u) {
    ushort bf_me = 0u;
    if (lane < 16u) {
      float proj = tg_p0[lane * 16u + u] * tg_decay_base[u];
      uint mask = tg_anc[u];
      while (mask != 0u) {
        const uint a_idx = ctz(mask);
        mask &= (mask - 1u);
        proj = fma(tg_wkq[u * 16u + a_idx], tg_del[a_idx * 16u + lane], proj);
      }
      bf_me = as_type<ushort>(bfloat(proj));
    }
    const ushort bf_odd = simd_shuffle_xor(bf_me, ushort(1u));
    if (lane < 16u && (lane & 1u) == 0u) {
      const ulong rec_base = slice_rec_u32_base +
                             ulong(u) * ulong(kTokRecU32Stride) +
                             ulong(lane >> 1u);
      const uint packed = uint(bf_me) | (uint(bf_odd) << 16u);
      atomic_store_explicit(&rec_scratch_u32[rec_base], packed,
                            memory_order_relaxed);
    }
  }

  threadgroup_barrier(mem_flags::mem_device);
  if (sg == 0u && lane == 0u) {
    device atomic_uint *head_done = &done_buf[ulong(value_head) * 32ul];
#if defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
    const uint prev_h = atomic_fetch_add_explicit(
        head_done, 1u, memory_order_acq_rel, mem_flags::mem_device);
#else
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                        thread_scope_device);
    const uint prev_h =
        atomic_fetch_add_explicit(head_done, 1u, memory_order_relaxed);
#endif
    if (prev_h == kSlices - 1u) {
      atomic_store_explicit(head_done, 0u, memory_order_relaxed);
      tg_is_last_head = 1u;
    } else {
      tg_is_last_head = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_is_last_head == 0u) {
    return;
  }
#if !defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
#endif

  constexpr uint kSliceShift = 4u;
  constexpr uint kSliceMask = kRowsPerTg - 1u;
  const ulong head_slice0 = ulong(value_head) * ulong(kSlices);
  const uint norm_iters = OutF16 ? 16u : T;

  for (uint tok = sg; tok < norm_iters; tok += 4u) {
    const ulong tok_head_off =
        ulong(tok) * value_width + ulong(value_head) * 128ul;
    if constexpr (OutF16) {
      if (tok >= T) {
        device half *dst_pad = out_f16 + tok_head_off;
        dst_pad[lane + 0u] = half(0.0h);
        dst_pad[lane + 32u] = half(0.0h);
        dst_pad[lane + 64u] = half(0.0h);
        dst_pad[lane + 96u] = half(0.0h);
        continue;
      }
    }
    auto load_rec = [&](uint feature) -> float {
      const uint sl = feature >> kSliceShift;
      const uint off = (feature & kSliceMask) >> 1u;
      const ulong idx = (head_slice0 + ulong(sl)) * ulong(kSliceRecU32Stride) +
                        ulong(tok) * ulong(kTokRecU32Stride) + ulong(off);
      const uint u =
          atomic_load_explicit(&rec_scratch_u32[idx], memory_order_relaxed);
      return float(as_type<bfloat>(
          ushort((feature & 1u) ? (u >> 16u) : (u & 0xFFFFu))));
    };
    const float rv0 = load_rec(lane + 0u);
    const float rv1 = load_rec(lane + 32u);
    const float rv2 = load_rec(lane + 64u);
    const float rv3 = load_rec(lane + 96u);
    float square_sum = fma(rv0, rv0, 0.0f);
    square_sum = fma(rv1, rv1, square_sum);
    square_sum = fma(rv2, rv2, square_sum);
    square_sum = fma(rv3, rv3, square_sum);
    const float inverse =
        rsqrt(simd_sum(square_sum) / 128.0f + params.epsilon);
    device const bfloat *gate = z + tok_head_off;
    auto write_feat = [&](uint feature, float rv) {
      const float gate_value = float(gate[feature]);
      const float normalized = rv * inverse * float(norm_weight[feature]);
      const float gated_val =
          normalized * gate_value / (1.0f + exp(-gate_value));
      if constexpr (OutF16) {
        const float gated = float(bfloat(gated_val));
        out_f16[tok_head_off + feature] =
            half(clamp(gated, -65504.0f, 65504.0f));
      } else {
        out_bf16[tok_head_off + feature] = bfloat(gated_val);
      }
    };
    write_feat(lane + 0u, rv0);
    write_feat(lane + 32u, rv1);
    write_feat(lane + 64u, rv2);
    write_feat(lane + 96u, rv3);
  }
}

#define DEFINE_STD_GDN_VERIFY_TREE16_FAST_V2_BF16(NAME, STATE_T)               \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void NAME(                                                            \
      device const bfloat *qkv [[buffer(0)]],                                  \
      device const bfloat *conv_weight [[buffer(1)]],                          \
      device const bfloat *history [[buffer(2)]],                              \
      device const bfloat *a [[buffer(3)]],                                    \
      device const bfloat *b [[buffer(4)]],                                    \
      device const bfloat *a_log [[buffer(5)]],                                \
      device const bfloat *dt_bias [[buffer(6)]],                              \
      device const STATE_T *state [[buffer(7)]],                               \
      device const bfloat *z [[buffer(8)]],                                    \
      device const bfloat *norm_weight [[buffer(9)]],                          \
      device bfloat *output [[buffer(10)]],                                    \
      device bfloat *replay_qkv [[buffer(11)]],                                \
      device float *replay_keys [[buffer(12)]],                                \
      device float *replay_decays [[buffer(13)]],                              \
      device float *replay_deltas [[buffer(14)]],                              \
      device atomic_uint *rec_scratch_u32 [[buffer(15)]],                      \
      device atomic_uint *done_buf [[buffer(16)]],                             \
      device const SpecTreeRow *tree_rows [[buffer(17)]],                      \
      device const float *prep_buf [[buffer(18)]],                             \
      constant GdnLayerParams &params [[buffer(19)]],                          \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg_position [[threadgroup_position_in_grid]]) {                    \
    threadgroup float tg_m0[16u * 16u];                                        \
    threadgroup float tg_p0[16u * 16u];                                        \
    threadgroup float tg_v[16u * 16u];                                         \
    threadgroup float tg_del[16u * 16u];                                       \
    threadgroup float tg_wkk[16u * 16u];                                       \
    threadgroup float tg_wkq[16u * 16u];                                       \
    threadgroup float tg_beta[16];                                             \
    threadgroup float tg_decay_base[16];                                       \
    threadgroup uint tg_anc[16];                                               \
    threadgroup ushort tg_par[16];                                             \
    threadgroup uint tg_is_last_head;                                          \
    gdn_verify_tree16_s8_fast_v2_impl<false, STATE_T>(                         \
        qkv, conv_weight, history, a, b, a_log, dt_bias, state, z,             \
        norm_weight, output, nullptr, replay_qkv, replay_keys, replay_decays,  \
        replay_deltas, rec_scratch_u32, done_buf, tree_rows, prep_buf, params, \
        tg_m0, tg_p0, tg_v, tg_del, tg_wkk, tg_wkq, tg_beta, tg_decay_base,    \
        tg_anc, tg_par, tg_is_last_head, lane, sg, tg_position);               \
  }

#define DEFINE_STD_GDN_VERIFY_TREE16_FAST_V2_F16(NAME, STATE_T)                \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void NAME(                                                            \
      device const bfloat *qkv [[buffer(0)]],                                  \
      device const bfloat *conv_weight [[buffer(1)]],                          \
      device const bfloat *history [[buffer(2)]],                              \
      device const bfloat *a [[buffer(3)]],                                    \
      device const bfloat *b [[buffer(4)]],                                    \
      device const bfloat *a_log [[buffer(5)]],                                \
      device const bfloat *dt_bias [[buffer(6)]],                              \
      device const STATE_T *state [[buffer(7)]],                               \
      device const bfloat *z [[buffer(8)]],                                    \
      device const bfloat *norm_weight [[buffer(9)]],                          \
      device half *output_f16 [[buffer(10)]],                                  \
      device bfloat *replay_qkv [[buffer(11)]],                                \
      device float *replay_keys [[buffer(12)]],                                \
      device float *replay_decays [[buffer(13)]],                              \
      device float *replay_deltas [[buffer(14)]],                              \
      device atomic_uint *rec_scratch_u32 [[buffer(15)]],                      \
      device atomic_uint *done_buf [[buffer(16)]],                             \
      device const SpecTreeRow *tree_rows [[buffer(17)]],                      \
      device const float *prep_buf [[buffer(18)]],                             \
      constant GdnLayerParams &params [[buffer(19)]],                          \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg_position [[threadgroup_position_in_grid]]) {                    \
    threadgroup float tg_m0[16u * 16u];                                        \
    threadgroup float tg_p0[16u * 16u];                                        \
    threadgroup float tg_v[16u * 16u];                                         \
    threadgroup float tg_del[16u * 16u];                                       \
    threadgroup float tg_wkk[16u * 16u];                                       \
    threadgroup float tg_wkq[16u * 16u];                                       \
    threadgroup float tg_beta[16];                                             \
    threadgroup float tg_decay_base[16];                                       \
    threadgroup uint tg_anc[16];                                               \
    threadgroup ushort tg_par[16];                                             \
    threadgroup uint tg_is_last_head;                                          \
    gdn_verify_tree16_s8_fast_v2_impl<true, STATE_T>(                          \
        qkv, conv_weight, history, a, b, a_log, dt_bias, state, z,             \
        norm_weight, nullptr, output_f16, replay_qkv, replay_keys,             \
        replay_decays, replay_deltas, rec_scratch_u32, done_buf, tree_rows,    \
        prep_buf, params, tg_m0, tg_p0, tg_v, tg_del, tg_wkk, tg_wkq, tg_beta, \
        tg_decay_base, tg_anc, tg_par, tg_is_last_head, lane, sg, tg_position);\
  }

DEFINE_STD_GDN_VERIFY_TREE16_FAST_V2_BF16(
    omlx_m5_gdn_verify_tree16_s8_fast_v2, float)
DEFINE_STD_GDN_VERIFY_TREE16_FAST_V2_F16(
    omlx_m5_gdn_verify_tree16_s8_fast_v2_f16, float)
DEFINE_STD_GDN_VERIFY_TREE16_FAST_V2_BF16(
    omlx_m5_gdn_verify_tree16_s8_fast_v2_f16state, half)
DEFINE_STD_GDN_VERIFY_TREE16_FAST_V2_F16(
    omlx_m5_gdn_verify_tree16_s8_fast_v2_f16_f16state, half)

#undef DEFINE_STD_GDN_VERIFY_TREE16_FAST_V2_BF16
#undef DEFINE_STD_GDN_VERIFY_TREE16_FAST_V2_F16

// ============================================================================
// [MODEL:Qwen4-35B-A3B] Stage 5.5 (P0-Tree): 256-TG NAX MMA Tree Kernels with
// Deferred Tape Fold + Qwen4L2/RoundConv/SigmoidGate Numerics
// ============================================================================
inline void gdn_tree_load_eff_hist_vec4(
    device const bfloat *history,
    device const bfloat *prev_replay_qkv,
    threadgroup const uint *prev_path,
    uint pending_count,
    ulong conv_width,
    ulong ch0,
    thread bfloat4 &h0,
    thread bfloat4 &h1,
    thread bfloat4 &h2) {
  const uint n = min(pending_count, 16u);
  if (n == 0u) {
    h0 = *reinterpret_cast<device const bfloat4 *>(history + 0ul * conv_width + ch0);
    h1 = *reinterpret_cast<device const bfloat4 *>(history + 1ul * conv_width + ch0);
    h2 = *reinterpret_cast<device const bfloat4 *>(history + 2ul * conv_width + ch0);
  } else if (n == 1u) {
    h0 = *reinterpret_cast<device const bfloat4 *>(history + 1ul * conv_width + ch0);
    h1 = *reinterpret_cast<device const bfloat4 *>(history + 2ul * conv_width + ch0);
    h2 = *reinterpret_cast<device const bfloat4 *>(
        prev_replay_qkv + ulong(prev_path[0]) * conv_width + ch0);
  } else if (n == 2u) {
    h0 = *reinterpret_cast<device const bfloat4 *>(history + 2ul * conv_width + ch0);
    h1 = *reinterpret_cast<device const bfloat4 *>(
        prev_replay_qkv + ulong(prev_path[0]) * conv_width + ch0);
    h2 = *reinterpret_cast<device const bfloat4 *>(
        prev_replay_qkv + ulong(prev_path[1]) * conv_width + ch0);
  } else {
    h0 = *reinterpret_cast<device const bfloat4 *>(
        prev_replay_qkv + ulong(prev_path[n - 3u]) * conv_width + ch0);
    h1 = *reinterpret_cast<device const bfloat4 *>(
        prev_replay_qkv + ulong(prev_path[n - 2u]) * conv_width + ch0);
    h2 = *reinterpret_cast<device const bfloat4 *>(
        prev_replay_qkv + ulong(prev_path[n - 1u]) * conv_width + ch0);
  }
}

inline void gdn_tree_conv_silu_vec4_q4_deferred_preloaded(
    device const bfloat *qkv,
    bfloat4 c0,
    bfloat4 c1,
    bfloat4 c2,
    bfloat4 c3,
    device bfloat *write_replay_qkv,
    bool do_write_replay,
    bfloat4 h0,
    bfloat4 h1,
    bfloat4 h2,
    uint conv_width,
    uint tok_u,
    threadgroup const ushort *tg_par,
    ulong ch_base,
    uint lane,
    threadgroup float *tg_dst) {
  const ulong ch0 = ch_base + ulong(lane) * 4ul;
  const ulong cw = ulong(conv_width);

  const uint p1 = tg_par[tok_u];
  const uint p2 = (p1 < 16u) ? tg_par[p1] : 0xFFFFu;
  const uint p3 = (p2 < 16u) ? tg_par[p2] : 0xFFFFu;

  bfloat4 xm3, xm2, xm1;
  if (p1 >= 16u) {
    xm3 = h0;
    xm2 = h1;
    xm1 = h2;
  } else if (p2 >= 16u) {
    xm3 = h1;
    xm2 = h2;
    xm1 = *reinterpret_cast<device const bfloat4 *>(qkv + ulong(p1) * cw + ch0);
  } else if (p3 >= 16u) {
    xm3 = h2;
    xm2 = *reinterpret_cast<device const bfloat4 *>(qkv + ulong(p2) * cw + ch0);
    xm1 = *reinterpret_cast<device const bfloat4 *>(qkv + ulong(p1) * cw + ch0);
  } else {
    xm3 = *reinterpret_cast<device const bfloat4 *>(qkv + ulong(p3) * cw + ch0);
    xm2 = *reinterpret_cast<device const bfloat4 *>(qkv + ulong(p2) * cw + ch0);
    xm1 = *reinterpret_cast<device const bfloat4 *>(qkv + ulong(p1) * cw + ch0);
  }

  const ulong off = ulong(tok_u) * cw + ch0;
  const bfloat4 x0 = *reinterpret_cast<device const bfloat4 *>(qkv + off);
  if (do_write_replay) {
    *reinterpret_cast<device bfloat4 *>(write_replay_qkv + off) = x0;
  }
  float4 sum = fma(float4(xm3),
                   float4(float(c0.x), float(c1.x), float(c2.x), float(c3.x)),
                   float4(0.0f));
  sum = fma(float4(xm2),
            float4(float(c0.y), float(c1.y), float(c2.y), float(c3.y)), sum);
  sum = fma(float4(xm1),
            float4(float(c0.z), float(c1.z), float(c2.z), float(c3.z)), sum);
  sum = fma(float4(x0),
            float4(float(c0.w), float(c1.w), float(c2.w), float(c3.w)), sum);
  // Qwen4 RoundConv=true: round sum to BF16 before SiLU.
  sum = float4(bfloat4(sum));
  const float4 out_f = float4(bfloat4(sum / (1.0f + exp(-sum))));
  *reinterpret_cast<threadgroup float4 *>(tg_dst + lane * 4u) = out_f;
}

inline void gdn_tree_conv_silu_vec4_q4_deferred(
    device const bfloat *qkv,
    device const bfloat *conv_weight,
    device bfloat *write_replay_qkv,
    bool do_write_replay,
    bfloat4 h0,
    bfloat4 h1,
    bfloat4 h2,
    uint conv_width,
    uint tok_u,
    threadgroup const ushort *tg_par,
    ulong ch_base,
    uint lane,
    threadgroup float *tg_dst) {
  const ulong ch0 = ch_base + ulong(lane) * 4ul;
  device const bfloat4 *wp =
      reinterpret_cast<device const bfloat4 *>(conv_weight + ch0 * 4ul);
  gdn_tree_conv_silu_vec4_q4_deferred_preloaded(
      qkv, wp[0], wp[1], wp[2], wp[3], write_replay_qkv, do_write_replay, h0,
      h1, h2, conv_width, tok_u, tg_par, ch_base, lane, tg_dst);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_q4_gdn_tree16_prep_qk_gram_v2_deferred(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device const bfloat *history [[buffer(2)]],
    device const bfloat *a [[buffer(3)]],
    device const bfloat *b [[buffer(4)]],
    device const bfloat *a_log [[buffer(5)]],
    device const bfloat *dt_bias [[buffer(6)]],
    device bfloat *replay_qkv [[buffer(7)]],
    device float *replay_keys [[buffer(8)]],
    device float *replay_decays [[buffer(9)]],
    device const SpecTreeRow *tree_rows [[buffer(10)]],
    device float *prep_buf [[buffer(11)]],
    device const uint *accepted_path_slots [[buffer(12)]],
    constant GdnLayerParams &params [[buffer(13)]],
    constant GdnTreeDeferredParams &dp [[buffer(14)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  const uint sub = tg_position.x;
  const uint key_head = tg_position.y;
  if (sub >= 5u || key_head >= params.key_heads || key_head >= 16u ||
      params.key_dim != 128u || params.tokens == 0u) {
    return;
  }
  const uint T = min(params.tokens, 16u);
  const uint tid = sg * 32u + lane;
  const ulong key_width = ulong(params.key_heads) * 128ul;
  const ulong q_head_offset = ulong(key_head) * 128ul;
  const ulong k_head_offset = key_width + q_head_offset;

  (void)accepted_path_slots;
  (void)dp;
  device bfloat *write_replay_qkv =
      replay_qkv + ulong(dp.write_slot) * 16ul * ulong(params.conv_width);
  device float *write_replay_keys =
      replay_keys + ulong(dp.write_slot) * 16ul * key_width;
  device float *write_replay_decays =
      replay_decays + ulong(dp.write_slot) * 16ul * ulong(params.value_heads);

  threadgroup float tg_k[16u * 128u];
  threadgroup float tg_q[8u * 128u];
  threadgroup uint tg_anc[16];
  threadgroup ushort tg_par[16];

  if (sg == 0u && lane < 16u) {
    tg_par[lane] = (lane > 0u && lane < T) ? tree_rows[lane].parent : ushort(0xFFFFu);
    tg_anc[lane] = (lane < T) ? tree_rows[lane].anc_mask : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv_s = gdn_round_bf16(rsqrt(128.0f));

  if (sub <= 2u) {
    device float *prep_k = prep_buf + (ulong(key_head) * 16ul) * 128ul;
    device float *prep_q = prep_buf + 32768ul + (ulong(key_head) * 16ul) * 128ul;
    device float *prep_kk = prep_buf + 65536ul + ulong(key_head) * 256ul;
    device float *prep_kq = prep_buf + 69632ul + ulong(key_head) * 256ul;

    if (sub == 0u) {
      prep_kk[tid] = 0.0f;
    } else if (sub == 1u) {
      if (tid < 128u) {
        prep_kq[tid] = 0.0f;
      }
    } else {
      if (tid < 128u) {
        prep_kq[128u + tid] = 0.0f;
      }
    }

    const ulong k_ch0 = k_head_offset + ulong(lane) * 4ul;
    const ulong cw = ulong(params.conv_width);
    const bfloat4 k_h0 = *reinterpret_cast<device const bfloat4 *>(history + 0ul * cw + k_ch0);
    const bfloat4 k_h1 = *reinterpret_cast<device const bfloat4 *>(history + 1ul * cw + k_ch0);
    const bfloat4 k_h2 = *reinterpret_cast<device const bfloat4 *>(history + 2ul * cw + k_ch0);

    const bool write_k = (sub == 0u);
    for (uint u = sg; u < 16u; u += 8u) {
      if (u < T) {
        threadgroup float *k_row = tg_k + u * 128u;
        gdn_tree_conv_silu_vec4_q4_deferred(
            qkv, conv_weight, write_replay_qkv, write_k, k_h0, k_h1, k_h2,
            params.conv_width, u, tg_par, k_head_offset, lane, k_row);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const float k0 = k_row[lane + 0u];
        const float k1 = k_row[lane + 32u];
        const float k2 = k_row[lane + 64u];
        const float k3 = k_row[lane + 96u];
        // Exact Qwen4L2 key normalization.
        float key_square = float(bfloat(k0 * k0));
        key_square += float(bfloat(k1 * k1));
        key_square += float(bfloat(k2 * k2));
        key_square += float(bfloat(k3 * k3));
        const float key_inverse = gdn_round_bf16(
            rsqrt(gdn_round_bf16(gdn_round_bf16(simd_sum(key_square)) + 1.e-6f)));
        const float nk0 = float(bfloat(k0 * key_inverse));
        const float nk1 = float(bfloat(k1 * key_inverse));
        const float nk2 = float(bfloat(k2 * key_inverse));
        const float nk3 = float(bfloat(k3 * key_inverse));
        k_row[lane + 0u] = nk0;
        k_row[lane + 32u] = nk1;
        k_row[lane + 64u] = nk2;
        k_row[lane + 96u] = nk3;
        if (write_k) {
          const ulong k_rec_base = ulong(u) * key_width + q_head_offset;
          write_replay_keys[k_rec_base + lane + 0u] = nk0;
          write_replay_keys[k_rec_base + lane + 32u] = nk1;
          write_replay_keys[k_rec_base + lane + 64u] = nk2;
          write_replay_keys[k_rec_base + lane + 96u] = nk3;
          const ulong pk_base = ulong(u) * 128ul;
          prep_k[pk_base + lane + 0u] = nk0;
          prep_k[pk_base + lane + 32u] = nk1;
          prep_k[pk_base + lane + 64u] = nk2;
          prep_k[pk_base + lane + 96u] = nk3;
        }
      } else if (write_k) {
        const ulong tail_base = ulong(u) * 128ul;
        prep_k[tail_base + lane + 0u] = 0.0f;
        prep_k[tail_base + lane + 32u] = 0.0f;
        prep_k[tail_base + lane + 64u] = 0.0f;
        prep_k[tail_base + lane + 96u] = 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sub == 0u) {
      for (uint u = sg; u < T; u += 8u) {
        const uint k_off = u * 128u;
        const float nk0 = tg_k[k_off + lane + 0u];
        const float nk1 = tg_k[k_off + lane + 32u];
        const float nk2 = tg_k[k_off + lane + 64u];
        const float nk3 = tg_k[k_off + lane + 96u];
        uint mask = tg_anc[u] & ~(1u << u);
        while (mask != 0u) {
          const uint a_idx = ctz(mask);
          mask &= (mask - 1u);
          const uint ak_off = a_idx * 128u;
          float kk = fma(tg_k[ak_off + lane + 0u], nk0, 0.0f);
          kk = fma(tg_k[ak_off + lane + 32u], nk1, kk);
          kk = fma(tg_k[ak_off + lane + 64u], nk2, kk);
          kk = fma(tg_k[ak_off + lane + 96u], nk3, kk);
          const float s = simd_sum(kk);
          if (lane == 0u) {
            prep_kk[a_idx * 16u + u] = s;
          }
        }
      }
    } else {
      const uint u_my = ((sub == 1u) ? 0u : 8u) + sg;
      const ulong pq_base = ulong(u_my) * 128ul;
      if (u_my < T) {
        const ulong q_ch0 = q_head_offset + ulong(lane) * 4ul;
        const ulong cw = ulong(params.conv_width);
        const bfloat4 q_h0 = *reinterpret_cast<device const bfloat4 *>(history + 0ul * cw + q_ch0);
        const bfloat4 q_h1 = *reinterpret_cast<device const bfloat4 *>(history + 1ul * cw + q_ch0);
        const bfloat4 q_h2 = *reinterpret_cast<device const bfloat4 *>(history + 2ul * cw + q_ch0);
        threadgroup float *q_row = tg_q + sg * 128u;
        gdn_tree_conv_silu_vec4_q4_deferred(
            qkv, conv_weight, write_replay_qkv, true, q_h0, q_h1, q_h2,
            params.conv_width, u_my, tg_par, q_head_offset, lane, q_row);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const float q0 = q_row[lane + 0u];
        const float q1 = q_row[lane + 32u];
        const float q2 = q_row[lane + 64u];
        const float q3 = q_row[lane + 96u];
        // Exact Qwen4L2 query normalization.
        float query_square = float(bfloat(q0 * q0));
        query_square += float(bfloat(q1 * q1));
        query_square += float(bfloat(q2 * q2));
        query_square += float(bfloat(q3 * q3));
        const float query_inverse = gdn_round_bf16(rsqrt(
            gdn_round_bf16(gdn_round_bf16(simd_sum(query_square)) + 1.e-6f)));
        const float nq0 =
            gdn_round_bf16(gdn_round_bf16(q0 * query_inverse) * inv_s);
        const float nq1 =
            gdn_round_bf16(gdn_round_bf16(q1 * query_inverse) * inv_s);
        const float nq2 =
            gdn_round_bf16(gdn_round_bf16(q2 * query_inverse) * inv_s);
        const float nq3 =
            gdn_round_bf16(gdn_round_bf16(q3 * query_inverse) * inv_s);
        prep_q[pq_base + lane + 0u] = nq0;
        prep_q[pq_base + lane + 32u] = nq1;
        prep_q[pq_base + lane + 64u] = nq2;
        prep_q[pq_base + lane + 96u] = nq3;
        uint mask = tg_anc[u_my];
        while (mask != 0u) {
          const uint a_idx = ctz(mask);
          mask &= (mask - 1u);
          const uint ak_off = a_idx * 128u;
          float kq = fma(tg_k[ak_off + lane + 0u], nq0, 0.0f);
          kq = fma(tg_k[ak_off + lane + 32u], nq1, kq);
          kq = fma(tg_k[ak_off + lane + 64u], nq2, kq);
          kq = fma(tg_k[ak_off + lane + 96u], nq3, kq);
          const float s = simd_sum(kq);
          if (lane == 0u) {
            prep_kq[u_my * 16u + a_idx] = s;
          }
        }
      } else {
        prep_q[pq_base + lane + 0u] = 0.0f;
        prep_q[pq_base + lane + 32u] = 0.0f;
        prep_q[pq_base + lane + 64u] = 0.0f;
        prep_q[pq_base + lane + 96u] = 0.0f;
      }
    }
    return;
  }

  // sub == 3 or 4: precompute per-value-head decay, beta, decay_base, decay_mat.
  const uint repeat = max(1u, params.value_heads / params.key_heads);
  const uint half_r = (repeat + 1u) >> 1u;
  const uint vi_begin = (sub == 3u) ? 0u : half_r;
  const uint vi_end = (sub == 3u) ? half_r : repeat;
  threadgroup float *tg_decay_mat = tg_q;
  threadgroup float *tg_decay = tg_q + 256u;
  threadgroup float *tg_beta = tg_q + 272u;
  threadgroup float *tg_decay_base = tg_q + 288u;

  for (uint vi = vi_begin; vi < vi_end; ++vi) {
    const uint value_head = key_head * repeat + vi;
    if (value_head >= params.value_heads || value_head >= 48u) {
      continue;
    }
    tg_decay_mat[tid] = 0.0f;
    if (sg == 0u && lane < 16u) {
      if (lane < T) {
        const float dt_bias_val = float(dt_bias[value_head]);
        const float neg_exp_a = -exp(float(a_log[value_head]));
        const ulong h_idx =
            ulong(lane) * ulong(params.value_heads) + ulong(value_head);
        const float activation = float(bfloat(float(a[h_idx]) + dt_bias_val));
        const float softplus =
            activation > 20.0f ? activation : log(1.0f + exp(activation));
        const float dec = exp(neg_exp_a * float(bfloat(softplus)));
        const float bet = float(bfloat(1.0f / (1.0f + exp(-float(b[h_idx])))));
        tg_decay[lane] = dec;
        tg_beta[lane] = bet;
        write_replay_decays[h_idx] = dec;
      } else {
        tg_decay[lane] = 1.0f;
        tg_beta[lane] = 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      if (lane == 0u) {
        tg_decay_base[0] = tg_decay[0];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (uint u = 0u; u < T; ++u) {
        if (lane < 16u) {
          const uint par = tg_par[u];
          if (par < u) {
            if (lane == 0u) {
              tg_decay_base[u] = tg_decay_base[par] * tg_decay[u];
            }
            if (lane < u) {
              tg_decay_mat[u * 16u + lane] =
                  tg_decay_mat[par * 16u + lane] * tg_decay[u];
            }
          } else {
            if (lane == 0u) {
              tg_decay_base[u] = tg_decay[u];
            }
          }
          if (lane == u) {
            tg_decay_mat[u * 16u + u] = 1.0f;
          }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *prep_vh = prep_buf + 73728ul + ulong(value_head) * 320ul;
    if (sg == 0u && lane < 16u) {
      prep_vh[0u + lane] = tg_decay[lane];
      prep_vh[16u + lane] = tg_beta[lane];
      prep_vh[32u + lane] = tg_decay_base[lane];
    }
    prep_vh[48u + tid] = tg_decay_mat[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

union GdnQ4TreeTgUnion {
  float s[16u * 128u];
  struct {
    float v[16u * 16u];
    float del[16u * 16u];
    float wkk[16u * 16u];
    float wkq[16u * 16u];
  } rec;
};

template <bool OutF16, typename StateT>
__attribute__((always_inline))
inline void gdn_q4_verify_tree16_s8_fast_v2_deferred_impl(
    device const bfloat *qkv,
    device const bfloat *conv_weight,
    device bfloat *history,
    device const bfloat *a,
    device const bfloat *b,
    device const bfloat *a_log,
    device const bfloat *dt_bias,
    device StateT *state,
    device const bfloat *z,
    device const bfloat *norm_weight,
    device bfloat *out_bf16,
    device half *out_f16,
    device bfloat *replay_qkv,
    device const float *replay_keys,
    device const float *replay_decays,
    device float *replay_deltas,
    device atomic_uint *rec_scratch_u32,
    device atomic_uint *done_buf,
    device const SpecTreeRow *tree_rows,
    device const float *prep_buf,
    device const uint *accepted_path_slots,
    constant GdnLayerParams &params,
    constant GdnTreeDeferredParams &dp,
    threadgroup GdnQ4TreeTgUnion &tg_u,
    threadgroup float *tg_m0,
    threadgroup float *tg_p0,
    threadgroup float *tg_beta,
    threadgroup float *tg_decay_base,
    threadgroup uint *tg_anc,
    threadgroup ushort *tg_par,
    threadgroup uint *tg_prev_path,
    threadgroup uint &tg_is_last_head,
    uint lane,
    uint sg,
    uint3 tg_position) {
  (void)a;
  (void)b;
  (void)a_log;
  (void)dt_bias;
  constexpr uint kSlices = 8u;
  constexpr uint kRowsPerTg = 16u;
  constexpr uint kTokRecU32Stride = 8u;
  constexpr uint kSliceRecU32Stride = 16u * kTokRecU32Stride;

  const uint slice = tg_position.x;
  const uint value_head = tg_position.y;
  if (value_head >= params.value_heads || slice >= kSlices) {
    return;
  }
  const ulong value_width = ulong(params.value_heads) * 128ul;
  const uint T = min(params.tokens, 16u);
  if (T == 0u) {
    if constexpr (OutF16) {
      if (slice == 0u) {
        for (uint r = sg; r < 16u; r += 4u) {
          device half *dst_row =
              out_f16 + ulong(r) * value_width + ulong(value_head) * 128ul;
          dst_row[lane + 0u] = half(0.0h);
          dst_row[lane + 32u] = half(0.0h);
          dst_row[lane + 64u] = half(0.0h);
          dst_row[lane + 96u] = half(0.0h);
        }
      }
    }
    return;
  }

  const uint repeat = max(1u, params.value_heads / params.key_heads);
  const uint key_head = value_head / repeat;
  const uint key_width = params.key_heads * 128u;
  const ulong cw = ulong(params.conv_width);
  const ulong v_head_offset =
      ulong(2u * key_width) + ulong(value_head) * 128ul;
  const uint slice_row0 = slice * kRowsPerTg;
  const ulong slice_rec_u32_base =
      (ulong(value_head) * ulong(kSlices) + ulong(slice)) *
      ulong(kSliceRecU32Stride);
  const uint tid = sg * 32u + lane;
  const uint pending_n = min(dp.pending_count, 16u);

  device bfloat *write_replay_qkv =
      replay_qkv + ulong(dp.write_slot) * 16ul * cw;
  device const float *prev_keys =
      replay_keys + ulong(dp.read_slot) * 16ul * ulong(key_width);
  device const float *prev_decays =
      replay_decays + ulong(dp.read_slot) * 16ul * ulong(params.value_heads);
  device const float *prev_deltas =
      replay_deltas + ulong(dp.read_slot) * 16ul * value_width;
  device float *write_deltas =
      replay_deltas + ulong(dp.write_slot) * 16ul * value_width;
  device const uint *prev_path =
      accepted_path_slots + ulong(dp.read_slot) * 16ul;

  device const float *prep_vh = prep_buf + 73728ul + ulong(value_head) * 320ul;
  if (sg == 0u && lane < 16u) {
    tg_par[lane] = (lane > 0u && lane < T) ? tree_rows[lane].parent : ushort(0xFFFFu);
    tg_anc[lane] = (lane < T) ? tree_rows[lane].anc_mask : 0u;
    tg_prev_path[lane] = (lane < pending_n) ? prev_path[lane] : 0u;
  } else if (sg == 1u && lane < 16u) {
    tg_beta[lane] = prep_vh[16u + lane];
    tg_decay_base[lane] = prep_vh[32u + lane];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // =========================================================================
  // Phase 1: Single state0 read + deferred accepted-path fold + single write
  //          + NAX float8x8 MMA from folded tg_u.s[16 x 128].
  // =========================================================================
  if (pending_n > 0u) {
    // Stage prev_deltas[s, row_loc] into tg_m0 and prev_decays[s] into tg_p0.
    for (uint idx = tid; idx < pending_n * 16u; idx += 128u) {
      const uint s = idx >> 4u;
      const uint r_loc = idx & 15u;
      const uint node = tg_prev_path[s];
      tg_m0[idx] = prev_deltas[ulong(node) * value_width +
                               ulong(value_head * 128u + slice_row0 + r_loc)];
    }
    if (tid < pending_n) {
      const uint node = tg_prev_path[tid];
      tg_p0[tid] = prev_decays[ulong(node) * ulong(params.value_heads) + value_head];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint state_row0 = value_head * 128u + slice_row0;
  for (uint r_blk = 0u; r_blk < 16u; r_blk += 8u) {
    float sv[8];
    #pragma clang loop unroll(enable)
    for (uint i = 0u; i < 8u; ++i) {
      sv[i] = gdn_load_state1(
          state + ulong(state_row0 + r_blk + i) * 128ul + ulong(tid));
    }
    for (uint s = 0u; s < pending_n; ++s) {
      const uint node = tg_prev_path[s];
      const float dec = tg_p0[s];
      const float k_val = prev_keys[ulong(node) * ulong(key_width) +
                                    ulong(key_head * 128u) + ulong(tid)];
      const uint d_base = s * 16u + r_blk;
      #pragma clang loop unroll(enable)
      for (uint i = 0u; i < 8u; ++i) {
        sv[i] = fma(k_val, tg_m0[d_base + i], sv[i] * dec);
        if constexpr (GdnIsHalf<StateT>::value) {
          sv[i] = gdn_quant_f16_state1(sv[i]);
        }
      }
    }
    #pragma clang loop unroll(enable)
    for (uint i = 0u; i < 8u; ++i) {
      if (pending_n > 0u) {
        if constexpr (GdnIsHalf<StateT>::value) {
          state[ulong(state_row0 + r_blk + i) * 128ul + ulong(tid)] =
              half(clamp(sv[i], -65504.0f, 65504.0f));
        } else {
          state[ulong(state_row0 + r_blk + i) * 128ul + ulong(tid)] = sv[i];
        }
      }
      tg_u.s[(r_blk + i) * 128u + tid] = sv[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const float *prep_k = prep_buf + (ulong(key_head) * 16ul) * 128ul;
  device const float *prep_q =
      prep_buf + 32768ul + (ulong(key_head) * 16ul) * 128ul;
  {
    const uint sg_r = (sg >> 1u) * 8u;
    const uint sg_c = (sg & 1u) * 8u;
    simdgroup_float8x8 acc_m = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_p = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    device const float *k_ptr = prep_k + ulong(sg_c) * 128ul;
    device const float *q_ptr = prep_q + ulong(sg_c) * 128ul;
    #pragma clang loop unroll(enable)
    for (uint k = 0u; k < 128u; k += 8u) {
      simdgroup_float8x8 mS, mK, mQ;
      simdgroup_load(mS, &tg_u.s[sg_r * 128u + k], 128ul, ulong2(0ul, 0ul), false);
      simdgroup_load(mK, k_ptr + k, 128ul, ulong2(0ul, 0ul), true);
      simdgroup_multiply_accumulate(acc_m, mS, mK, acc_m);
      simdgroup_load(mQ, q_ptr + k, 128ul, ulong2(0ul, 0ul), true);
      simdgroup_multiply_accumulate(acc_p, mS, mQ, acc_p);
    }
    simdgroup_store(acc_m, tg_m0 + sg_r * 16u + sg_c, 16ul, ulong2(0ul, 0ul),
                    false);
    simdgroup_store(acc_p, tg_p0 + sg_r * 16u + sg_c, 16ul, ulong2(0ul, 0ul),
                    false);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // =========================================================================
  // Phase 2: Reuse tg_u.rec (after MMA finishes reading tg_u.s) for V conv +
  //          tree recurrence + disjoint history shift.
  // =========================================================================
  (void)replay_qkv;
  bfloat4 v_h0 = bfloat4(0.0bf);
  bfloat4 v_h1 = bfloat4(0.0bf);
  bfloat4 v_h2 = bfloat4(0.0bf);
  const ulong v_ch0 = v_head_offset + ulong(slice_row0) + ulong(lane) * 4ul;
  if (lane < 4u) {
    v_h0 = *reinterpret_cast<device const bfloat4 *>(history + 0ul * cw + v_ch0);
    v_h1 = *reinterpret_cast<device const bfloat4 *>(history + 1ul * cw + v_ch0);
    v_h2 = *reinterpret_cast<device const bfloat4 *>(history + 2ul * cw + v_ch0);
  }
  for (uint u = sg; u < T; u += 4u) {
    if (lane < 4u) {
      gdn_tree_conv_silu_vec4_q4_deferred(
          qkv, conv_weight, write_replay_qkv, true, v_h0, v_h1, v_h2,
          params.conv_width, u, tg_par, v_head_offset + ulong(slice_row0), lane,
          tg_u.rec.v + u * kRowsPerTg);
    }
  }
  device const float *prep_kk = prep_buf + 65536ul + ulong(key_head) * 256ul;
  device const float *prep_kq = prep_buf + 69632ul + ulong(key_head) * 256ul;
  device const float *prep_dm = prep_vh + 48ul;
  for (uint pass = 0u; pass < 2u; ++pass) {
    const uint idx = pass * 128u + tid;
    const uint u = idx >> 4u;
    const uint a_idx = idx & 15u;
    const float dm = prep_dm[idx];
    tg_u.rec.wkq[idx] = dm * prep_kq[idx];
    tg_u.rec.wkk[a_idx * 16u + u] = dm * prep_kk[a_idx * 16u + u];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 4-SG parallel tree recurrence reading tg_u.rec directly from TG SRAM.
  if (lane < 4u) {
    const uint c = sg * 4u + lane;
    const ulong row_global =
        ulong(value_head) * 128ul + ulong(slice_row0) + c;
    for (uint u = 0u; u < T; ++u) {
      float mem = tg_m0[c * 16u + u] * tg_decay_base[u];
      uint mask = tg_anc[u] & ~(1u << u);
      while (mask != 0u) {
        const uint a_idx = ctz(mask);
        mask &= (mask - 1u);
        mem = fma(tg_u.rec.wkk[a_idx * 16u + u],
                  tg_u.rec.del[a_idx * 16u + c], mem);
      }
      const float d = (tg_u.rec.v[u * 16u + c] - mem) * tg_beta[u];
      tg_u.rec.del[u * 16u + c] = d;
      write_deltas[ulong(u) * value_width + row_global] = d;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint u = sg; u < T; u += 4u) {
    ushort bf_me = 0u;
    if (lane < 16u) {
      float proj = tg_p0[lane * 16u + u] * tg_decay_base[u];
      uint mask = tg_anc[u];
      while (mask != 0u) {
        const uint a_idx = ctz(mask);
        mask &= (mask - 1u);
        proj = fma(tg_u.rec.wkq[u * 16u + a_idx],
                   tg_u.rec.del[a_idx * 16u + lane], proj);
      }
      bf_me = as_type<ushort>(bfloat(proj));
    }
    const ushort bf_odd = simd_shuffle_xor(bf_me, ushort(1u));
    if (lane < 16u && (lane & 1u) == 0u) {
      const ulong rec_base = slice_rec_u32_base +
                             ulong(u) * ulong(kTokRecU32Stride) +
                             ulong(lane >> 1u);
      const uint packed = uint(bf_me) | (uint(bf_odd) << 16u);
      atomic_store_explicit(&rec_scratch_u32[rec_base], packed,
                            memory_order_relaxed);
    }
  }

  threadgroup_barrier(mem_flags::mem_device);
  if (sg == 0u && lane == 0u) {
    device atomic_uint *head_done = &done_buf[ulong(value_head) * 32ul];
#if defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
    const uint prev_h = atomic_fetch_add_explicit(
        head_done, 1u, memory_order_acq_rel, mem_flags::mem_device);
#else
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                        thread_scope_device);
    const uint prev_h =
        atomic_fetch_add_explicit(head_done, 1u, memory_order_relaxed);
#endif
    if (prev_h == kSlices - 1u) {
      atomic_store_explicit(head_done, 0u, memory_order_relaxed);
      tg_is_last_head = 1u;
    } else {
      tg_is_last_head = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_is_last_head == 0u) {
    return;
  }
#if !defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
#endif

  constexpr uint kSliceShift = 4u;
  constexpr uint kSliceMask = kRowsPerTg - 1u;
  const ulong head_slice0 = ulong(value_head) * ulong(kSlices);
  const uint norm_iters = OutF16 ? 16u : T;

  for (uint tok = sg; tok < norm_iters; tok += 4u) {
    const ulong tok_head_off =
        ulong(tok) * value_width + ulong(value_head) * 128ul;
    if constexpr (OutF16) {
      if (tok >= T) {
        device half *dst_pad = out_f16 + tok_head_off;
        dst_pad[lane + 0u] = half(0.0h);
        dst_pad[lane + 32u] = half(0.0h);
        dst_pad[lane + 64u] = half(0.0h);
        dst_pad[lane + 96u] = half(0.0h);
        continue;
      }
    }
    auto load_rec = [&](uint feature) -> float {
      const uint sl = feature >> kSliceShift;
      const uint off = (feature & kSliceMask) >> 1u;
      const ulong idx = (head_slice0 + ulong(sl)) * ulong(kSliceRecU32Stride) +
                        ulong(tok) * ulong(kTokRecU32Stride) + ulong(off);
      const uint u =
          atomic_load_explicit(&rec_scratch_u32[idx], memory_order_relaxed);
      return float(as_type<bfloat>(
          ushort((feature & 1u) ? (u >> 16u) : (u & 0xFFFFu))));
    };
    const float rv0 = load_rec(lane + 0u);
    const float rv1 = load_rec(lane + 32u);
    const float rv2 = load_rec(lane + 64u);
    const float rv3 = load_rec(lane + 96u);
    float square_sum = fma(rv0, rv0, 0.0f);
    square_sum = fma(rv1, rv1, square_sum);
    square_sum = fma(rv2, rv2, square_sum);
    square_sum = fma(rv3, rv3, square_sum);
    const float inverse =
        rsqrt(simd_sum(square_sum) / 128.0f + params.epsilon);
    device const bfloat *gate = z + tok_head_off;
    auto write_feat = [&](uint feature, float rv) {
      const float gate_value = float(gate[feature]);
      // Exact Qwen4 SigmoidGate=true: round normalized BF16 before sigmoid division.
      const float normalized = float(bfloat(rv * inverse * float(norm_weight[feature])));
      const float gated_val = normalized / (1.0f + exp(-gate_value));
      if constexpr (OutF16) {
        const float gated = float(bfloat(gated_val));
        out_f16[tok_head_off + feature] =
            half(clamp(gated, -65504.0f, 65504.0f));
      } else {
        out_bf16[tok_head_off + feature] = bfloat(gated_val);
      }
    };
    write_feat(lane + 0u, rv0);
    write_feat(lane + 32u, rv1);
    write_feat(lane + 64u, rv2);
    write_feat(lane + 96u, rv3);
  }
}

#define DEFINE_Q4_GDN_VERIFY_TREE16_DEFERRED_BF16(NAME, STATE_T)               \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void NAME(                                                            \
      device const bfloat *qkv [[buffer(0)]],                                  \
      device const bfloat *conv_weight [[buffer(1)]],                          \
      device bfloat *history [[buffer(2)]],                                    \
      device const bfloat *a [[buffer(3)]],                                    \
      device const bfloat *b [[buffer(4)]],                                    \
      device const bfloat *a_log [[buffer(5)]],                                \
      device const bfloat *dt_bias [[buffer(6)]],                              \
      device STATE_T *state [[buffer(7)]],                                     \
      device const bfloat *z [[buffer(8)]],                                    \
      device const bfloat *norm_weight [[buffer(9)]],                          \
      device bfloat *output [[buffer(10)]],                                    \
      device bfloat *replay_qkv [[buffer(11)]],                                \
      device const float *replay_keys [[buffer(12)]],                          \
      device const float *replay_decays [[buffer(13)]],                        \
      device float *replay_deltas [[buffer(14)]],                              \
      device atomic_uint *rec_scratch_u32 [[buffer(15)]],                      \
      device atomic_uint *done_buf [[buffer(16)]],                             \
      device const SpecTreeRow *tree_rows [[buffer(17)]],                      \
      device const float *prep_buf [[buffer(18)]],                             \
      device const uint *accepted_path_slots [[buffer(19)]],                   \
      constant GdnLayerParams &params [[buffer(20)]],                          \
      constant GdnTreeDeferredParams &dp [[buffer(21)]],                       \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg_position [[threadgroup_position_in_grid]]) {                    \
    threadgroup GdnQ4TreeTgUnion tg_u;                                         \
    threadgroup float tg_m0[16u * 16u];                                        \
    threadgroup float tg_p0[16u * 16u];                                        \
    threadgroup float tg_beta[16];                                             \
    threadgroup float tg_decay_base[16];                                       \
    threadgroup uint tg_anc[16];                                               \
    threadgroup ushort tg_par[16];                                             \
    threadgroup uint tg_prev_path[16];                                         \
    threadgroup uint tg_is_last_head;                                          \
    gdn_q4_verify_tree16_s8_fast_v2_deferred_impl<false, STATE_T>(             \
        qkv, conv_weight, history, a, b, a_log, dt_bias, state, z,             \
        norm_weight, output, nullptr, replay_qkv, replay_keys, replay_decays,  \
        replay_deltas, rec_scratch_u32, done_buf, tree_rows, prep_buf,         \
        accepted_path_slots, params, dp, tg_u, tg_m0, tg_p0, tg_beta,          \
        tg_decay_base, tg_anc, tg_par, tg_prev_path, tg_is_last_head, lane,    \
        sg, tg_position);                                                      \
  }

#define DEFINE_Q4_GDN_VERIFY_TREE16_DEFERRED_F16(NAME, STATE_T)                \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void NAME(                                                            \
      device const bfloat *qkv [[buffer(0)]],                                  \
      device const bfloat *conv_weight [[buffer(1)]],                          \
      device bfloat *history [[buffer(2)]],                                    \
      device const bfloat *a [[buffer(3)]],                                    \
      device const bfloat *b [[buffer(4)]],                                    \
      device const bfloat *a_log [[buffer(5)]],                                \
      device const bfloat *dt_bias [[buffer(6)]],                              \
      device STATE_T *state [[buffer(7)]],                                     \
      device const bfloat *z [[buffer(8)]],                                    \
      device const bfloat *norm_weight [[buffer(9)]],                          \
      device half *output_f16 [[buffer(10)]],                                  \
      device bfloat *replay_qkv [[buffer(11)]],                                \
      device const float *replay_keys [[buffer(12)]],                          \
      device const float *replay_decays [[buffer(13)]],                        \
      device float *replay_deltas [[buffer(14)]],                              \
      device atomic_uint *rec_scratch_u32 [[buffer(15)]],                      \
      device atomic_uint *done_buf [[buffer(16)]],                             \
      device const SpecTreeRow *tree_rows [[buffer(17)]],                      \
      device const float *prep_buf [[buffer(18)]],                             \
      device const uint *accepted_path_slots [[buffer(19)]],                   \
      constant GdnLayerParams &params [[buffer(20)]],                          \
      constant GdnTreeDeferredParams &dp [[buffer(21)]],                       \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg_position [[threadgroup_position_in_grid]]) {                    \
    threadgroup GdnQ4TreeTgUnion tg_u;                                         \
    threadgroup float tg_m0[16u * 16u];                                        \
    threadgroup float tg_p0[16u * 16u];                                        \
    threadgroup float tg_beta[16];                                             \
    threadgroup float tg_decay_base[16];                                       \
    threadgroup uint tg_anc[16];                                               \
    threadgroup ushort tg_par[16];                                             \
    threadgroup uint tg_prev_path[16];                                         \
    threadgroup uint tg_is_last_head;                                          \
    gdn_q4_verify_tree16_s8_fast_v2_deferred_impl<true, STATE_T>(              \
        qkv, conv_weight, history, a, b, a_log, dt_bias, state, z,             \
        norm_weight, nullptr, output_f16, replay_qkv, replay_keys,             \
        replay_decays, replay_deltas, rec_scratch_u32, done_buf, tree_rows,    \
        prep_buf, accepted_path_slots, params, dp, tg_u, tg_m0, tg_p0,         \
        tg_beta, tg_decay_base, tg_anc, tg_par, tg_prev_path, tg_is_last_head, \
        lane, sg, tg_position);                                                \
  }

DEFINE_Q4_GDN_VERIFY_TREE16_DEFERRED_BF16(
    omlx_m5_q4_gdn_verify_tree16_s8_fast_v2_deferred, float)
DEFINE_Q4_GDN_VERIFY_TREE16_DEFERRED_F16(
    omlx_m5_q4_gdn_verify_tree16_s8_fast_v2_deferred_f16, float)
DEFINE_Q4_GDN_VERIFY_TREE16_DEFERRED_BF16(
    omlx_m5_q4_gdn_verify_tree16_s8_fast_v2_deferred_f16state, half)
DEFINE_Q4_GDN_VERIFY_TREE16_DEFERRED_F16(
    omlx_m5_q4_gdn_verify_tree16_s8_fast_v2_deferred_f16_f16state, half)

#undef DEFINE_Q4_GDN_VERIFY_TREE16_DEFERRED_BF16
#undef DEFINE_Q4_GDN_VERIFY_TREE16_DEFERRED_F16

// 1-Dispatch M<=8 Tree GDN Deferred Kernel (zero prep dispatch, zero prep_buf,
// 10,784 B TG SRAM, register state0 fold + in-register simd_sum recurrence).
template <bool OutF16, typename StateT>
__attribute__((always_inline))
inline void gdn_q4_verify_tree8_s8_deferred_impl(
    device const bfloat *qkv,
    device const bfloat *conv_weight,
    device const bfloat *history,
    device const bfloat *a,
    device const bfloat *b,
    device const bfloat *a_log,
    device const bfloat *dt_bias,
    device StateT *state,
    device const bfloat *z,
    device const bfloat *norm_weight,
    device bfloat *out_bf16,
    device half *out_f16,
    device bfloat *replay_qkv,
    device float *replay_keys,
    device float *replay_decays,
    device float *replay_deltas,
    device atomic_uint *rec_scratch_u32,
    device atomic_uint *done_buf,
    device const SpecTreeRow *tree_rows,
    device const uint *accepted_path_slots,
    constant GdnLayerParams &params,
    constant GdnTreeDeferredParams &dp,
    threadgroup float *tg_q,
    threadgroup float *tg_k,
    threadgroup float *tg_v,
    threadgroup float *tg_prev_deltas,
    threadgroup float *tg_wkk,
    threadgroup float *tg_wkq,
    threadgroup float *tg_dm,
    threadgroup float *tg_decay,
    threadgroup float *tg_beta,
    threadgroup float *tg_decay_base,
    threadgroup float *tg_prev_decays,
    threadgroup uint *tg_anc,
    threadgroup uint *tg_prev_path,
    threadgroup ushort *tg_par,
    threadgroup uint &tg_is_last_head,
    uint lane,
    uint sg,
    uint3 tg_position) {
  constexpr uint kSlices = 8u;
  constexpr uint kRowsPerTg = 16u;
  constexpr uint kRowsPerSg = 4u;
  constexpr uint kTokRecU32Stride = 8u;
  constexpr uint kSliceRecU32Stride = 8u * kTokRecU32Stride;

  const uint slice = tg_position.x;
  const uint value_head = tg_position.y;
  if (value_head >= params.value_heads || slice >= kSlices) {
    return;
  }
  const ulong value_width = ulong(params.value_heads) * 128ul;
  const uint T = min(params.tokens, 8u);
  if (T == 0u) {
    if constexpr (OutF16) {
      if (slice == 0u) {
        for (uint r = sg; r < 8u; r += 4u) {
          device half *dst_row =
              out_f16 + ulong(r) * value_width + ulong(value_head) * 128ul;
          dst_row[lane + 0u] = half(0.0h);
          dst_row[lane + 32u] = half(0.0h);
          dst_row[lane + 64u] = half(0.0h);
          dst_row[lane + 96u] = half(0.0h);
        }
      }
    }
    return;
  }

  const uint repeat = max(1u, params.value_heads / params.key_heads);
  const uint key_head = value_head / repeat;
  const uint key_width = params.key_heads * 128u;
  const ulong cw = ulong(params.conv_width);
  const ulong q_head_offset = ulong(key_head) * 128ul;
  const ulong k_head_offset = ulong(key_width) + q_head_offset;
  const ulong v_head_offset =
      ulong(2u * key_width) + ulong(value_head) * 128ul;
  const uint slice_row0 = slice * kRowsPerTg;
  const ulong slice_rec_u32_base =
      (ulong(value_head) * ulong(kSlices) + ulong(slice)) *
      ulong(kSliceRecU32Stride);
  const uint tid = sg * 32u + lane;
  const uint pending_n = min(dp.pending_count, 16u);
  const bool save_qk = (slice == 0u) && ((value_head % repeat) == 0u);

  device bfloat *write_replay_qkv =
      replay_qkv + ulong(dp.write_slot) * 16ul * cw;
  device float *write_replay_keys =
      replay_keys + ulong(dp.write_slot) * 16ul * ulong(key_width);
  device float *write_replay_decays =
      replay_decays + ulong(dp.write_slot) * 16ul * ulong(params.value_heads);
  device const float *prev_keys =
      replay_keys + ulong(dp.read_slot) * 16ul * ulong(key_width);
  device const float *prev_decays =
      replay_decays + ulong(dp.read_slot) * 16ul * ulong(params.value_heads);
  device const float *prev_deltas =
      replay_deltas + ulong(dp.read_slot) * 16ul * value_width;
  device float *write_deltas =
      replay_deltas + ulong(dp.write_slot) * 16ul * value_width;
  device const uint *prev_path =
      accepted_path_slots + ulong(dp.read_slot) * 16ul;

  if (sg == 0u && lane < 16u) {
    tg_prev_path[lane] = (lane < pending_n) ? prev_path[lane] : 0u;
    if (lane < 8u) {
      tg_par[lane] = (lane > 0u && lane < T) ? tree_rows[lane].parent : ushort(0xFFFFu);
      tg_anc[lane] = (lane < T) ? tree_rows[lane].anc_mask : 0u;
    }
  }
  if (tid < 64u) {
    tg_wkk[tid] = 0.0f;
    tg_wkq[tid] = 0.0f;
    tg_dm[tid] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 0: 4 SGs in parallel compute Q conv+L2, K conv+L2, V conv, decay/beta/dm.
  const float inv_s = gdn_round_bf16(rsqrt(128.0f));
  if (sg == 0u) {
    const ulong q_ch0 = q_head_offset + ulong(lane) * 4ul;
    device const bfloat4 *q_wp =
        reinterpret_cast<device const bfloat4 *>(conv_weight + q_ch0 * 4ul);
    const bfloat4 q_c0 = q_wp[0];
    const bfloat4 q_c1 = q_wp[1];
    const bfloat4 q_c2 = q_wp[2];
    const bfloat4 q_c3 = q_wp[3];
    const bfloat4 q_h0 = *reinterpret_cast<device const bfloat4 *>(history + 0ul * cw + q_ch0);
    const bfloat4 q_h1 = *reinterpret_cast<device const bfloat4 *>(history + 1ul * cw + q_ch0);
    const bfloat4 q_h2 = *reinterpret_cast<device const bfloat4 *>(history + 2ul * cw + q_ch0);
    for (uint u = 0u; u < T; ++u) {
      threadgroup float *q_row = tg_q + u * 128u;
      gdn_tree_conv_silu_vec4_q4_deferred_preloaded(
          qkv, q_c0, q_c1, q_c2, q_c3, write_replay_qkv, save_qk, q_h0, q_h1,
          q_h2, params.conv_width, u, tg_par, q_head_offset, lane, q_row);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const float q0 = q_row[lane + 0u];
      const float q1 = q_row[lane + 32u];
      const float q2 = q_row[lane + 64u];
      const float q3 = q_row[lane + 96u];
      float query_square = float(bfloat(q0 * q0));
      query_square += float(bfloat(q1 * q1));
      query_square += float(bfloat(q2 * q2));
      query_square += float(bfloat(q3 * q3));
      const float query_inverse = gdn_round_bf16(rsqrt(
          gdn_round_bf16(gdn_round_bf16(simd_sum(query_square)) + 1.e-6f)));
      q_row[lane + 0u] =
          gdn_round_bf16(gdn_round_bf16(q0 * query_inverse) * inv_s);
      q_row[lane + 32u] =
          gdn_round_bf16(gdn_round_bf16(q1 * query_inverse) * inv_s);
      q_row[lane + 64u] =
          gdn_round_bf16(gdn_round_bf16(q2 * query_inverse) * inv_s);
      q_row[lane + 96u] =
          gdn_round_bf16(gdn_round_bf16(q3 * query_inverse) * inv_s);
    }
  } else if (sg == 1u) {
    const ulong k_ch0 = k_head_offset + ulong(lane) * 4ul;
    device const bfloat4 *k_wp =
        reinterpret_cast<device const bfloat4 *>(conv_weight + k_ch0 * 4ul);
    const bfloat4 k_c0 = k_wp[0];
    const bfloat4 k_c1 = k_wp[1];
    const bfloat4 k_c2 = k_wp[2];
    const bfloat4 k_c3 = k_wp[3];
    const bfloat4 k_h0 = *reinterpret_cast<device const bfloat4 *>(history + 0ul * cw + k_ch0);
    const bfloat4 k_h1 = *reinterpret_cast<device const bfloat4 *>(history + 1ul * cw + k_ch0);
    const bfloat4 k_h2 = *reinterpret_cast<device const bfloat4 *>(history + 2ul * cw + k_ch0);
    for (uint u = 0u; u < T; ++u) {
      threadgroup float *k_row = tg_k + u * 128u;
      gdn_tree_conv_silu_vec4_q4_deferred_preloaded(
          qkv, k_c0, k_c1, k_c2, k_c3, write_replay_qkv, save_qk, k_h0, k_h1,
          k_h2, params.conv_width, u, tg_par, k_head_offset, lane, k_row);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const float k0 = k_row[lane + 0u];
      const float k1 = k_row[lane + 32u];
      const float k2 = k_row[lane + 64u];
      const float k3 = k_row[lane + 96u];
      float key_square = float(bfloat(k0 * k0));
      key_square += float(bfloat(k1 * k1));
      key_square += float(bfloat(k2 * k2));
      key_square += float(bfloat(k3 * k3));
      const float key_inverse = gdn_round_bf16(
          rsqrt(gdn_round_bf16(gdn_round_bf16(simd_sum(key_square)) + 1.e-6f)));
      const float nk0 = float(bfloat(k0 * key_inverse));
      const float nk1 = float(bfloat(k1 * key_inverse));
      const float nk2 = float(bfloat(k2 * key_inverse));
      const float nk3 = float(bfloat(k3 * key_inverse));
      k_row[lane + 0u] = nk0;
      k_row[lane + 32u] = nk1;
      k_row[lane + 64u] = nk2;
      k_row[lane + 96u] = nk3;
      if (save_qk) {
        const ulong k_rec_base = ulong(u) * ulong(key_width) + q_head_offset;
        write_replay_keys[k_rec_base + lane + 0u] = nk0;
        write_replay_keys[k_rec_base + lane + 32u] = nk1;
        write_replay_keys[k_rec_base + lane + 64u] = nk2;
        write_replay_keys[k_rec_base + lane + 96u] = nk3;
      }
    }
  } else if (sg == 2u) {
    if (lane < 4u) {
      const ulong v_ch0 = v_head_offset + ulong(slice_row0) + ulong(lane) * 4ul;
      device const bfloat4 *v_wp =
          reinterpret_cast<device const bfloat4 *>(conv_weight + v_ch0 * 4ul);
      const bfloat4 v_c0 = v_wp[0];
      const bfloat4 v_c1 = v_wp[1];
      const bfloat4 v_c2 = v_wp[2];
      const bfloat4 v_c3 = v_wp[3];
      const bfloat4 v_h0 = *reinterpret_cast<device const bfloat4 *>(history + 0ul * cw + v_ch0);
      const bfloat4 v_h1 = *reinterpret_cast<device const bfloat4 *>(history + 1ul * cw + v_ch0);
      const bfloat4 v_h2 = *reinterpret_cast<device const bfloat4 *>(history + 2ul * cw + v_ch0);
      for (uint u = 0u; u < T; ++u) {
        gdn_tree_conv_silu_vec4_q4_deferred_preloaded(
            qkv, v_c0, v_c1, v_c2, v_c3, write_replay_qkv, true, v_h0, v_h1,
            v_h2, params.conv_width, u, tg_par,
            v_head_offset + ulong(slice_row0), lane, tg_v + u * kRowsPerTg);
      }
    }
  } else {
    if (lane < 8u) {
      if (lane < T) {
        const float dt_bias_val = float(dt_bias[value_head]);
        const float neg_exp_a = -exp(float(a_log[value_head]));
        const ulong h_idx =
            ulong(lane) * ulong(params.value_heads) + ulong(value_head);
        const float activation = float(bfloat(float(a[h_idx]) + dt_bias_val));
        const float softplus =
            activation > 20.0f ? activation : log(1.0f + exp(activation));
        const float dec = exp(neg_exp_a * float(bfloat(softplus)));
        const float bet = float(bfloat(1.0f / (1.0f + exp(-float(b[h_idx])))));
        tg_decay[lane] = dec;
        tg_beta[lane] = bet;
        if (slice == 0u) {
          write_replay_decays[h_idx] = dec;
        }
      } else {
        tg_decay[lane] = 1.0f;
        tg_beta[lane] = 0.0f;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint u = 0u; u < T; ++u) {
      if (lane < 8u) {
        const uint par = tg_par[u];
        if (par < u) {
          if (lane == 0u) {
            tg_decay_base[u] = tg_decay_base[par] * tg_decay[u];
          }
          if (lane < u) {
            tg_dm[u * 8u + lane] = tg_dm[par * 8u + lane] * tg_decay[u];
          }
        } else {
          if (lane == 0u) {
            tg_decay_base[u] = tg_decay[u];
          }
        }
        if (lane == u) {
          tg_dm[u * 8u + u] = 1.0f;
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 0b: Gram matrices tg_wkk & tg_wkq in TG SRAM + stage prev_deltas/prev_decays.
  for (uint u = sg; u < T; u += 4u) {
    const uint u_off = u * 128u;
    const float ku0 = tg_k[u_off + lane + 0u];
    const float ku1 = tg_k[u_off + lane + 32u];
    const float ku2 = tg_k[u_off + lane + 64u];
    const float ku3 = tg_k[u_off + lane + 96u];
    const float qu0 = tg_q[u_off + lane + 0u];
    const float qu1 = tg_q[u_off + lane + 32u];
    const float qu2 = tg_q[u_off + lane + 64u];
    const float qu3 = tg_q[u_off + lane + 96u];
    uint mask = tg_anc[u];
    while (mask != 0u) {
      const uint a_idx = ctz(mask);
      mask &= (mask - 1u);
      const uint ak_off = a_idx * 128u;
      const float ak0 = tg_k[ak_off + lane + 0u];
      const float ak1 = tg_k[ak_off + lane + 32u];
      const float ak2 = tg_k[ak_off + lane + 64u];
      const float ak3 = tg_k[ak_off + lane + 96u];
      float kq = fma(ak0, qu0, 0.0f);
      kq = fma(ak1, qu1, kq);
      kq = fma(ak2, qu2, kq);
      kq = fma(ak3, qu3, kq);
      const float skq = simd_sum(kq);
      if (lane == 0u) {
        tg_wkq[u * 8u + a_idx] = tg_dm[u * 8u + a_idx] * skq;
      }
      if (a_idx != u) {
        float kk = fma(ak0, ku0, 0.0f);
        kk = fma(ak1, ku1, kk);
        kk = fma(ak2, ku2, kk);
        kk = fma(ak3, ku3, kk);
        const float skk = simd_sum(kk);
        if (lane == 0u) {
          tg_wkk[a_idx * 8u + u] = tg_dm[u * 8u + a_idx] * skk;
        }
      }
    }
  }
  if (pending_n > 0u) {
    for (uint idx = tid; idx < pending_n * 16u; idx += 128u) {
      const uint s = idx >> 4u;
      const uint r_loc = idx & 15u;
      const uint node = tg_prev_path[s];
      tg_prev_deltas[idx] = prev_deltas[ulong(node) * value_width +
                                        ulong(value_head * 128u + slice_row0 + r_loc)];
    }
    if (tid < pending_n) {
      const uint node = tg_prev_path[tid];
      tg_prev_decays[tid] =
          prev_decays[ulong(node) * ulong(params.value_heads) + value_head];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 1: Single-read / single-write register state0 fold + in-register simd_sum tree recurrence.
  const uint r_tg = sg * kRowsPerSg;
  const uint row_b = value_head * 128u + slice_row0 + r_tg;
  device StateT *st0 = state + ulong(row_b + 0u) * 128ul;
  device StateT *st1 = state + ulong(row_b + 1u) * 128ul;
  device StateT *st2 = state + ulong(row_b + 2u) * 128ul;
  device StateT *st3 = state + ulong(row_b + 3u) * 128ul;
  float r0_s0 = gdn_load_state1(st0 + lane),
        r0_s1 = gdn_load_state1(st0 + lane + 32u),
        r0_s2 = gdn_load_state1(st0 + lane + 64u),
        r0_s3 = gdn_load_state1(st0 + lane + 96u);
  float r1_s0 = gdn_load_state1(st1 + lane),
        r1_s1 = gdn_load_state1(st1 + lane + 32u),
        r1_s2 = gdn_load_state1(st1 + lane + 64u),
        r1_s3 = gdn_load_state1(st1 + lane + 96u);
  float r2_s0 = gdn_load_state1(st2 + lane),
        r2_s1 = gdn_load_state1(st2 + lane + 32u),
        r2_s2 = gdn_load_state1(st2 + lane + 64u),
        r2_s3 = gdn_load_state1(st2 + lane + 96u);
  float r3_s0 = gdn_load_state1(st3 + lane),
        r3_s1 = gdn_load_state1(st3 + lane + 32u),
        r3_s2 = gdn_load_state1(st3 + lane + 64u),
        r3_s3 = gdn_load_state1(st3 + lane + 96u);

  if (pending_n > 0u) {
    for (uint s = 0u; s < pending_n; ++s) {
      const uint node = tg_prev_path[s];
      const float dec = tg_prev_decays[s];
      const ulong pk_off =
          ulong(node) * ulong(key_width) + q_head_offset + ulong(lane);
      const float pk0 = prev_keys[pk_off + 0u];
      const float pk1 = prev_keys[pk_off + 32u];
      const float pk2 = prev_keys[pk_off + 64u];
      const float pk3 = prev_keys[pk_off + 96u];
      const float4 pd =
          *reinterpret_cast<threadgroup const float4 *>(tg_prev_deltas + s * 16u + r_tg);
      r0_s0 = fma(pk0, pd.x, r0_s0 * dec);
      r0_s1 = fma(pk1, pd.x, r0_s1 * dec);
      r0_s2 = fma(pk2, pd.x, r0_s2 * dec);
      r0_s3 = fma(pk3, pd.x, r0_s3 * dec);
      r1_s0 = fma(pk0, pd.y, r1_s0 * dec);
      r1_s1 = fma(pk1, pd.y, r1_s1 * dec);
      r1_s2 = fma(pk2, pd.y, r1_s2 * dec);
      r1_s3 = fma(pk3, pd.y, r1_s3 * dec);
      r2_s0 = fma(pk0, pd.z, r2_s0 * dec);
      r2_s1 = fma(pk1, pd.z, r2_s1 * dec);
      r2_s2 = fma(pk2, pd.z, r2_s2 * dec);
      r2_s3 = fma(pk3, pd.z, r2_s3 * dec);
      r3_s0 = fma(pk0, pd.w, r3_s0 * dec);
      r3_s1 = fma(pk1, pd.w, r3_s1 * dec);
      r3_s2 = fma(pk2, pd.w, r3_s2 * dec);
      r3_s3 = fma(pk3, pd.w, r3_s3 * dec);
      if constexpr (GdnIsHalf<StateT>::value) {
        r0_s0 = gdn_quant_f16_state1(r0_s0);
        r0_s1 = gdn_quant_f16_state1(r0_s1);
        r0_s2 = gdn_quant_f16_state1(r0_s2);
        r0_s3 = gdn_quant_f16_state1(r0_s3);
        r1_s0 = gdn_quant_f16_state1(r1_s0);
        r1_s1 = gdn_quant_f16_state1(r1_s1);
        r1_s2 = gdn_quant_f16_state1(r1_s2);
        r1_s3 = gdn_quant_f16_state1(r1_s3);
        r2_s0 = gdn_quant_f16_state1(r2_s0);
        r2_s1 = gdn_quant_f16_state1(r2_s1);
        r2_s2 = gdn_quant_f16_state1(r2_s2);
        r2_s3 = gdn_quant_f16_state1(r2_s3);
        r3_s0 = gdn_quant_f16_state1(r3_s0);
        r3_s1 = gdn_quant_f16_state1(r3_s1);
        r3_s2 = gdn_quant_f16_state1(r3_s2);
        r3_s3 = gdn_quant_f16_state1(r3_s3);
      }
    }
    auto store_state4 = [&](device StateT *dst, float s0, float s1, float s2,
                            float s3) {
      if constexpr (GdnIsHalf<StateT>::value) {
        dst[lane + 0u] = half(clamp(s0, -65504.0f, 65504.0f));
        dst[lane + 32u] = half(clamp(s1, -65504.0f, 65504.0f));
        dst[lane + 64u] = half(clamp(s2, -65504.0f, 65504.0f));
        dst[lane + 96u] = half(clamp(s3, -65504.0f, 65504.0f));
      } else {
        dst[lane + 0u] = s0;
        dst[lane + 32u] = s1;
        dst[lane + 64u] = s2;
        dst[lane + 96u] = s3;
      }
    };
    store_state4(st0, r0_s0, r0_s1, r0_s2, r0_s3);
    store_state4(st1, r1_s0, r1_s1, r1_s2, r1_s3);
    store_state4(st2, r2_s0, r2_s1, r2_s2, r2_s3);
    store_state4(st3, r3_s0, r3_s1, r3_s2, r3_s3);
  }

  for (uint u = 0u; u < T; ++u) {
    const uint row_off = u * 128u;
    const float nk0 = tg_k[row_off + lane + 0u];
    const float nk1 = tg_k[row_off + lane + 32u];
    const float nk2 = tg_k[row_off + lane + 64u];
    const float nk3 = tg_k[row_off + lane + 96u];

    float m0 = fma(r0_s0, nk0, 0.0f);
    m0 = fma(r0_s1, nk1, m0);
    m0 = fma(r0_s2, nk2, m0);
    m0 = fma(r0_s3, nk3, m0);
    const float ms0 = simd_sum(m0);

    float m1 = fma(r1_s0, nk0, 0.0f);
    m1 = fma(r1_s1, nk1, m1);
    m1 = fma(r1_s2, nk2, m1);
    m1 = fma(r1_s3, nk3, m1);
    const float ms1 = simd_sum(m1);

    float m2 = fma(r2_s0, nk0, 0.0f);
    m2 = fma(r2_s1, nk1, m2);
    m2 = fma(r2_s2, nk2, m2);
    m2 = fma(r2_s3, nk3, m2);
    const float ms2 = simd_sum(m2);

    float m3 = fma(r3_s0, nk0, 0.0f);
    m3 = fma(r3_s1, nk1, m3);
    m3 = fma(r3_s2, nk2, m3);
    m3 = fma(r3_s3, nk3, m3);
    const float ms3 = simd_sum(m3);

    if (lane == 0u) {
      const float db = tg_decay_base[u];
      float4 mem4 = float4(ms0, ms1, ms2, ms3) * db;
      uint mask = tg_anc[u] & ~(1u << u);
      while (mask != 0u) {
        const uint a_idx = ctz(mask);
        mask &= (mask - 1u);
        const float wkk = tg_wkk[a_idx * 8u + u];
        const float4 da = *reinterpret_cast<threadgroup const float4 *>(
            tg_prev_deltas + a_idx * 16u + r_tg);
        mem4 = fma(da, float4(wkk), mem4);
      }
      const float4 v4 =
          *reinterpret_cast<threadgroup const float4 *>(tg_v + u * kRowsPerTg + r_tg);
      const float4 d4 = (v4 - mem4) * tg_beta[u];
      *reinterpret_cast<threadgroup float4 *>(tg_prev_deltas + u * 16u + r_tg) = d4;
      *reinterpret_cast<device float4 *>(
          write_deltas + ulong(u) * value_width + ulong(row_b)) = d4;
    }

    const float nq0 = tg_q[row_off + lane + 0u];
    const float nq1 = tg_q[row_off + lane + 32u];
    const float nq2 = tg_q[row_off + lane + 64u];
    const float nq3 = tg_q[row_off + lane + 96u];

    float p0 = fma(r0_s0, nq0, 0.0f);
    p0 = fma(r0_s1, nq1, p0);
    p0 = fma(r0_s2, nq2, p0);
    p0 = fma(r0_s3, nq3, p0);
    const float ps0 = simd_sum(p0);

    float p1 = fma(r1_s0, nq0, 0.0f);
    p1 = fma(r1_s1, nq1, p1);
    p1 = fma(r1_s2, nq2, p1);
    p1 = fma(r1_s3, nq3, p1);
    const float ps1 = simd_sum(p1);

    float p2 = fma(r2_s0, nq0, 0.0f);
    p2 = fma(r2_s1, nq1, p2);
    p2 = fma(r2_s2, nq2, p2);
    p2 = fma(r2_s3, nq3, p2);
    const float ps2 = simd_sum(p2);

    float p3 = fma(r3_s0, nq0, 0.0f);
    p3 = fma(r3_s1, nq1, p3);
    p3 = fma(r3_s2, nq2, p3);
    p3 = fma(r3_s3, nq3, p3);
    const float ps3 = simd_sum(p3);

    if (lane == 0u) {
      const float db = tg_decay_base[u];
      float4 pr4 = float4(ps0, ps1, ps2, ps3) * db;
      uint mask = tg_anc[u];
      while (mask != 0u) {
        const uint a_idx = ctz(mask);
        mask &= (mask - 1u);
        const float wkq = tg_wkq[u * 8u + a_idx];
        const float4 da = *reinterpret_cast<threadgroup const float4 *>(
            tg_prev_deltas + a_idx * 16u + r_tg);
        pr4 = fma(da, float4(wkq), pr4);
      }
      const bfloat p0_bf = bfloat(pr4.x);
      const bfloat p1_bf = bfloat(pr4.y);
      const bfloat p2_bf = bfloat(pr4.z);
      const bfloat p3_bf = bfloat(pr4.w);
      const ulong rec_base = slice_rec_u32_base +
                             ulong(u) * ulong(kTokRecU32Stride) +
                             ulong(r_tg >> 1u);
      const uint u0 = uint(as_type<ushort>(p0_bf)) |
                      (uint(as_type<ushort>(p1_bf)) << 16u);
      const uint u1 = uint(as_type<ushort>(p2_bf)) |
                      (uint(as_type<ushort>(p3_bf)) << 16u);
      atomic_store_explicit(&rec_scratch_u32[rec_base + 0ul], u0,
                            memory_order_relaxed);
      atomic_store_explicit(&rec_scratch_u32[rec_base + 1ul], u1,
                            memory_order_relaxed);
    }
  }

  // Phase 2: Last-slice fan-in + parallel 4-SG RMSNorm + SigmoidGate.
  threadgroup_barrier(mem_flags::mem_device);
  if (sg == 0u && lane == 0u) {
    device atomic_uint *head_done = &done_buf[ulong(value_head) * 32ul];
#if defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
    const uint prev_h = atomic_fetch_add_explicit(
        head_done, 1u, memory_order_acq_rel, mem_flags::mem_device);
#else
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                        thread_scope_device);
    const uint prev_h =
        atomic_fetch_add_explicit(head_done, 1u, memory_order_relaxed);
#endif
    if (prev_h == kSlices - 1u) {
      atomic_store_explicit(head_done, 0u, memory_order_relaxed);
      tg_is_last_head = 1u;
    } else {
      tg_is_last_head = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_is_last_head == 0u) {
    return;
  }
#if !defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
#endif

  constexpr uint kSliceShift = 4u;
  constexpr uint kSliceMask = kRowsPerTg - 1u;
  const ulong head_slice0 = ulong(value_head) * ulong(kSlices);
  const uint norm_iters = OutF16 ? 8u : T;
  const float nw0 = float(norm_weight[lane + 0u]);
  const float nw1 = float(norm_weight[lane + 32u]);
  const float nw2 = float(norm_weight[lane + 64u]);
  const float nw3 = float(norm_weight[lane + 96u]);

  for (uint tok = sg; tok < norm_iters; tok += 4u) {
    const ulong tok_head_off =
        ulong(tok) * value_width + ulong(value_head) * 128ul;
    if constexpr (OutF16) {
      if (tok >= T) {
        device half *dst_pad = out_f16 + tok_head_off;
        dst_pad[lane + 0u] = half(0.0h);
        dst_pad[lane + 32u] = half(0.0h);
        dst_pad[lane + 64u] = half(0.0h);
        dst_pad[lane + 96u] = half(0.0h);
        continue;
      }
    }
    auto load_rec = [&](uint feature) -> float {
      const uint sl = feature >> kSliceShift;
      const uint off = (feature & kSliceMask) >> 1u;
      const ulong idx = (head_slice0 + ulong(sl)) * ulong(kSliceRecU32Stride) +
                        ulong(tok) * ulong(kTokRecU32Stride) + ulong(off);
      const uint u =
          atomic_load_explicit(&rec_scratch_u32[idx], memory_order_relaxed);
      return float(as_type<bfloat>(
          ushort((feature & 1u) ? (u >> 16u) : (u & 0xFFFFu))));
    };
    const float rv0 = load_rec(lane + 0u);
    const float rv1 = load_rec(lane + 32u);
    const float rv2 = load_rec(lane + 64u);
    const float rv3 = load_rec(lane + 96u);
    float square_sum = fma(rv0, rv0, 0.0f);
    square_sum = fma(rv1, rv1, square_sum);
    square_sum = fma(rv2, rv2, square_sum);
    square_sum = fma(rv3, rv3, square_sum);
    const float inverse =
        rsqrt(simd_sum(square_sum) / 128.0f + params.epsilon);
    device const bfloat *gate = z + tok_head_off;
    auto write_feat = [&](uint feature, float rv, float nw) {
      const float gate_value = float(gate[feature]);
      const float normalized = float(bfloat(rv * inverse * nw));
      const float gated_val = normalized / (1.0f + exp(-gate_value));
      if constexpr (OutF16) {
        const float gated = float(bfloat(gated_val));
        out_f16[tok_head_off + feature] =
            half(clamp(gated, -65504.0f, 65504.0f));
      } else {
        out_bf16[tok_head_off + feature] = bfloat(gated_val);
      }
    };
    write_feat(lane + 0u, rv0, nw0);
    write_feat(lane + 32u, rv1, nw1);
    write_feat(lane + 64u, rv2, nw2);
    write_feat(lane + 96u, rv3, nw3);
  }
}

#define DEFINE_Q4_GDN_VERIFY_TREE8_DEFERRED_BF16(NAME, STATE_T)                \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void NAME(                                                            \
      device const bfloat *qkv [[buffer(0)]],                                  \
      device const bfloat *conv_weight [[buffer(1)]],                          \
      device const bfloat *history [[buffer(2)]],                              \
      device const bfloat *a [[buffer(3)]],                                    \
      device const bfloat *b [[buffer(4)]],                                    \
      device const bfloat *a_log [[buffer(5)]],                                \
      device const bfloat *dt_bias [[buffer(6)]],                              \
      device STATE_T *state [[buffer(7)]],                                     \
      device const bfloat *z [[buffer(8)]],                                    \
      device const bfloat *norm_weight [[buffer(9)]],                          \
      device bfloat *output [[buffer(10)]],                                    \
      device bfloat *replay_qkv [[buffer(11)]],                                \
      device float *replay_keys [[buffer(12)]],                                \
      device float *replay_decays [[buffer(13)]],                              \
      device float *replay_deltas [[buffer(14)]],                              \
      device atomic_uint *rec_scratch_u32 [[buffer(15)]],                      \
      device atomic_uint *done_buf [[buffer(16)]],                             \
      device const SpecTreeRow *tree_rows [[buffer(17)]],                      \
      device const uint *accepted_path_slots [[buffer(18)]],                   \
      constant GdnLayerParams &params [[buffer(19)]],                          \
      constant GdnTreeDeferredParams &dp [[buffer(20)]],                       \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg_position [[threadgroup_position_in_grid]]) {                    \
    threadgroup float tg_q[8u * 128u];                                         \
    threadgroup float tg_k[8u * 128u];                                         \
    threadgroup float tg_v[8u * 16u];                                          \
    threadgroup float tg_prev_deltas[16u * 16u];                               \
    threadgroup float tg_wkk[8u * 8u];                                         \
    threadgroup float tg_wkq[8u * 8u];                                         \
    threadgroup float tg_dm[8u * 8u];                                          \
    threadgroup float tg_decay[8];                                             \
    threadgroup float tg_beta[8];                                              \
    threadgroup float tg_decay_base[8];                                        \
    threadgroup float tg_prev_decays[16];                                      \
    threadgroup uint tg_anc[8];                                                \
    threadgroup uint tg_prev_path[16];                                         \
    threadgroup ushort tg_par[8];                                              \
    threadgroup uint tg_is_last_head;                                          \
    gdn_q4_verify_tree8_s8_deferred_impl<false, STATE_T>(                      \
        qkv, conv_weight, history, a, b, a_log, dt_bias, state, z,             \
        norm_weight, output, nullptr, replay_qkv, replay_keys, replay_decays,  \
        replay_deltas, rec_scratch_u32, done_buf, tree_rows,                   \
        accepted_path_slots, params, dp, tg_q, tg_k, tg_v, tg_prev_deltas,     \
        tg_wkk, tg_wkq, tg_dm, tg_decay, tg_beta, tg_decay_base,               \
        tg_prev_decays, tg_anc, tg_prev_path, tg_par, tg_is_last_head, lane,   \
        sg, tg_position);                                                      \
  }

#define DEFINE_Q4_GDN_VERIFY_TREE8_DEFERRED_F16(NAME, STATE_T)                 \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void NAME(                                                            \
      device const bfloat *qkv [[buffer(0)]],                                  \
      device const bfloat *conv_weight [[buffer(1)]],                          \
      device const bfloat *history [[buffer(2)]],                              \
      device const bfloat *a [[buffer(3)]],                                    \
      device const bfloat *b [[buffer(4)]],                                    \
      device const bfloat *a_log [[buffer(5)]],                                \
      device const bfloat *dt_bias [[buffer(6)]],                              \
      device STATE_T *state [[buffer(7)]],                                     \
      device const bfloat *z [[buffer(8)]],                                    \
      device const bfloat *norm_weight [[buffer(9)]],                          \
      device half *output_f16 [[buffer(10)]],                                  \
      device bfloat *replay_qkv [[buffer(11)]],                                \
      device float *replay_keys [[buffer(12)]],                                \
      device float *replay_decays [[buffer(13)]],                              \
      device float *replay_deltas [[buffer(14)]],                              \
      device atomic_uint *rec_scratch_u32 [[buffer(15)]],                      \
      device atomic_uint *done_buf [[buffer(16)]],                             \
      device const SpecTreeRow *tree_rows [[buffer(17)]],                      \
      device const uint *accepted_path_slots [[buffer(18)]],                   \
      constant GdnLayerParams &params [[buffer(19)]],                          \
      constant GdnTreeDeferredParams &dp [[buffer(20)]],                       \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg_position [[threadgroup_position_in_grid]]) {                    \
    threadgroup float tg_q[8u * 128u];                                         \
    threadgroup float tg_k[8u * 128u];                                         \
    threadgroup float tg_v[8u * 16u];                                          \
    threadgroup float tg_prev_deltas[16u * 16u];                               \
    threadgroup float tg_wkk[8u * 8u];                                         \
    threadgroup float tg_wkq[8u * 8u];                                         \
    threadgroup float tg_dm[8u * 8u];                                          \
    threadgroup float tg_decay[8];                                             \
    threadgroup float tg_beta[8];                                              \
    threadgroup float tg_decay_base[8];                                        \
    threadgroup float tg_prev_decays[16];                                      \
    threadgroup uint tg_anc[8];                                                \
    threadgroup uint tg_prev_path[16];                                         \
    threadgroup ushort tg_par[8];                                              \
    threadgroup uint tg_is_last_head;                                          \
    gdn_q4_verify_tree8_s8_deferred_impl<true, STATE_T>(                       \
        qkv, conv_weight, history, a, b, a_log, dt_bias, state, z,             \
        norm_weight, nullptr, output_f16, replay_qkv, replay_keys,             \
        replay_decays, replay_deltas, rec_scratch_u32, done_buf, tree_rows,    \
        accepted_path_slots, params, dp, tg_q, tg_k, tg_v, tg_prev_deltas,     \
        tg_wkk, tg_wkq, tg_dm, tg_decay, tg_beta, tg_decay_base,               \
        tg_prev_decays, tg_anc, tg_prev_path, tg_par, tg_is_last_head, lane,   \
        sg, tg_position);                                                      \
  }

DEFINE_Q4_GDN_VERIFY_TREE8_DEFERRED_BF16(
    omlx_m5_q4_gdn_verify_tree8_s8_deferred, float)
DEFINE_Q4_GDN_VERIFY_TREE8_DEFERRED_F16(
    omlx_m5_q4_gdn_verify_tree8_s8_deferred_f16, float)
DEFINE_Q4_GDN_VERIFY_TREE8_DEFERRED_BF16(
    omlx_m5_q4_gdn_verify_tree8_s8_deferred_f16state, half)
DEFINE_Q4_GDN_VERIFY_TREE8_DEFERRED_F16(
    omlx_m5_q4_gdn_verify_tree8_s8_deferred_f16_f16state, half)

#undef DEFINE_Q4_GDN_VERIFY_TREE8_DEFERRED_BF16
#undef DEFINE_Q4_GDN_VERIFY_TREE8_DEFERRED_F16

// Speculative verify fused causal conv + SiLU + replay_qkv save:
// Reads `state1` directly as `device const bfloat *history` (eliminating 36/48
// `state1 -> history` copy dispatches AND dead `commit_history` dispatches)
// and writes `replay_qkv` in-flight (eliminating 36/48 `copy_rows` dispatches).
// 100% 0-ULP bit-identical to `omlx_m5_[qwen4_]gdn_conv_silu_vec4_t8` & `omlx_m5_[qwen4_]gdn_conv_silu`.
template <bool RoundConv>
inline void gdn_conv_silu_vec4_t8_verify_save_impl(
    device const bfloat *qkv,
    device const bfloat *conv_weight,
    device const bfloat *history,
    device bfloat *convolved,
    device bfloat *replay_qkv,
    constant GdnLayerParams &params,
    uint2 gid) {
  const uint ch0 = gid.x * 4u;
  const uint t_base = gid.y * 8u;
  if (ch0 >= params.conv_width || t_base >= params.tokens) {
    return;
  }
  const uint count = min(8u, params.tokens - t_base);
  if (params.conv_kernel == 4u && (params.conv_width & 3u) == 0u) {
    device const bfloat4 *wp = reinterpret_cast<device const bfloat4 *>(
        conv_weight + ulong(ch0) * 4ul);
    const float4 c0 = float4(wp[0]);
    const float4 c1 = float4(wp[1]);
    const float4 c2 = float4(wp[2]);
    const float4 c3 = float4(wp[3]);
    const float4 w0(c0.x, c1.x, c2.x, c3.x);
    const float4 w1(c0.y, c1.y, c2.y, c3.y);
    const float4 w2(c0.z, c1.z, c2.z, c3.z);
    const float4 w3(c0.w, c1.w, c2.w, c3.w);

    auto load_row = [&](int src_tok) -> float4 {
      device const bfloat *p =
          src_tok < 0
              ? (history + ulong(uint(src_tok + 3)) * ulong(params.conv_width) +
                 ulong(ch0))
              : (qkv + ulong(uint(src_tok)) * ulong(params.conv_width) +
                 ulong(ch0));
      return float4(*reinterpret_cast<device const bfloat4 *>(p));
    };

    float4 xm3 = load_row(int(t_base) - 3);
    float4 xm2 = load_row(int(t_base) - 2);
    float4 xm1 = load_row(int(t_base) - 1);

    for (uint s = 0u; s < count; ++s) {
      const uint tok = t_base + s;
      const ulong off = ulong(tok) * ulong(params.conv_width) + ulong(ch0);
      const bfloat4 xcur_bf =
          *reinterpret_cast<device const bfloat4 *>(qkv + off);
      *reinterpret_cast<device bfloat4 *>(replay_qkv + off) = xcur_bf;
      const float4 xcur = float4(xcur_bf);
      float4 sum = fma(xm3, w0, float4(0.0f));
      sum = fma(xm2, w1, sum);
      sum = fma(xm1, w2, sum);
      sum = fma(xcur, w3, sum);
      if constexpr (RoundConv) {
        sum = float4(bfloat4(sum));
      }
      *reinterpret_cast<device bfloat4 *>(convolved + off) =
          bfloat4(sum / (1.0f + exp(-sum)));
      xm3 = xm2;
      xm2 = xm1;
      xm1 = xcur;
    }
    return;
  }

  const uint history_tokens = params.conv_kernel - 1u;
  for (uint s = 0u; s < count; ++s) {
    const uint tok = t_base + s;
    for (uint j = 0u; j < 4u && (ch0 + j) < params.conv_width; ++j) {
      const uint ch = ch0 + j;
      const ulong off = ulong(tok) * params.conv_width + ch;
      replay_qkv[off] = qkv[off];
      float sum = 0.0f;
      for (uint tap = 0u; tap < params.conv_kernel; ++tap) {
        const int src_tok = int(tok) + int(tap) - int(history_tokens);
        const float inp =
            src_tok < 0
                ? float(history[ulong(uint(src_tok + int(history_tokens))) *
                                    params.conv_width +
                                ch])
                : float(qkv[ulong(uint(src_tok)) * params.conv_width + ch]);
        sum = fma(inp,
                  float(conv_weight[ulong(ch) * params.conv_kernel + tap]),
                  sum);
      }
      if constexpr (RoundConv) {
        sum = float(bfloat(sum));
      }
      convolved[off] = bfloat(sum / (1.0f + exp(-sum)));
    }
  }
}

kernel void omlx_m5_gdn_conv_silu_vec4_t8_verify_save(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device const bfloat *history [[buffer(2)]],
    device bfloat *convolved [[buffer(3)]],
    device bfloat *replay_qkv [[buffer(4)]],
    constant GdnLayerParams &params [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  gdn_conv_silu_vec4_t8_verify_save_impl<false>(
      qkv, conv_weight, history, convolved, replay_qkv, params, gid);
}

kernel void omlx_m5_qwen4_gdn_conv_silu_vec4_t8_verify_save(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device const bfloat *history [[buffer(2)]],
    device bfloat *convolved [[buffer(3)]],
    device bfloat *replay_qkv [[buffer(4)]],
    constant GdnLayerParams &params [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  gdn_conv_silu_vec4_t8_verify_save_impl<true>(
      qkv, conv_weight, history, convolved, replay_qkv, params, gid);
}

// Speculative commit_prefix fused kernel (96 -> 48 dispatches across 48 GDN layers,
// 0 inter-layer barriers): applies accepted prefix updates to `state0` (coalesced
// float4 per lane) and shifts `state1` conv history from `replay_qkv` in 1 launch!
[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_gdn_replay_prefix_commit_history(
    device float *state [[buffer(0)]],
    device const float *keys [[buffer(1)]],
    device const float *decays [[buffer(2)]],
    device const float *deltas [[buffer(3)]],
    device bfloat *history [[buffer(4)]],
    device const bfloat *qkv [[buffer(5)]],
    constant GdnLayerParams &p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (p.tokens == 0u) {
    return;
  }
  const uint width = p.value_heads * p.value_dim;
  const uint repeat = p.value_heads / p.key_heads;
  if ((p.key_dim & 3u) == 0u) {
    const uint kd4 = p.key_dim >> 2u;
    const uint state_vec4s = width * kd4;
    const uint state_tgs = (state_vec4s + 127u) >> 7u;
    if (tg.x < state_tgs) {
      const uint idx4 = tg.x * 128u + tid;
      if (idx4 >= state_vec4s) {
        return;
      }
      const uint row = idx4 / kd4;
      const uint feat4 = idx4 - row * kd4;
      const uint head = row / p.value_dim;
      const uint key_head = head / repeat;
      device float4 *state4 = reinterpret_cast<device float4 *>(state);
      device const float4 *keys4 =
          reinterpret_cast<device const float4 *>(keys);
      float4 val = state4[idx4];
      for (uint t = 0u; t < p.tokens; ++t) {
        const float dec = decays[ulong(t) * p.value_heads + head];
        const float del = deltas[ulong(t) * width + row];
        const float4 k4 =
            keys4[(ulong(t) * p.key_heads + key_head) * kd4 + feat4];
        val *= dec;
        val.x = fma(k4.x, del, val.x);
        val.y = fma(k4.y, del, val.y);
        val.z = fma(k4.z, del, val.z);
        val.w = fma(k4.w, del, val.w);
      }
      state4[idx4] = val;
      return;
    }
    const uint h_tid = (tg.x - state_tgs) * 128u + tid;
    const uint rows = p.conv_kernel - 1u;
    if ((p.conv_width & 3u) == 0u) {
      const uint ch0 = h_tid * 4u;
      if (ch0 >= p.conv_width) {
        return;
      }
      for (uint r = 0u; r < rows; ++r) {
        const int src = int(p.tokens) - int(rows) + int(r);
        const bfloat4 v =
            src < 0
                ? *reinterpret_cast<device const bfloat4 *>(
                      history + ulong(uint(src + int(rows))) * p.conv_width +
                      ch0)
                : *reinterpret_cast<device const bfloat4 *>(
                      qkv + ulong(uint(src)) * p.conv_width + ch0);
        *reinterpret_cast<device bfloat4 *>(history + ulong(r) * p.conv_width +
                                            ch0) = v;
      }
    } else {
      if (h_tid >= p.conv_width) {
        return;
      }
      for (uint r = 0u; r < rows; ++r) {
        const int src = int(p.tokens) - int(rows) + int(r);
        history[ulong(r) * p.conv_width + h_tid] =
            src < 0 ? history[ulong(uint(src + int(rows))) * p.conv_width + h_tid]
                    : qkv[ulong(uint(src)) * p.conv_width + h_tid];
      }
    }
    return;
  }

  const ulong state_elems = ulong(width) * p.key_dim;
  const uint state_tgs = uint((state_elems + 127ul) >> 7ul);
  if (tg.x < state_tgs) {
    const ulong i = ulong(tg.x) * 128ul + tid;
    if (i >= state_elems) {
      return;
    }
    const uint row = uint(i / p.key_dim);
    const uint feature = uint(i % p.key_dim);
    const uint head = row / p.value_dim;
    const uint key_head = head / repeat;
    float value = state[i];
    for (uint t = 0u; t < p.tokens; ++t) {
      value *= decays[ulong(t) * p.value_heads + head];
      value = fma(keys[ulong(t) * p.key_heads * p.key_dim +
                       ulong(key_head) * p.key_dim + feature],
                  deltas[ulong(t) * width + row], value);
    }
    state[i] = value;
    return;
  }
  const uint channel = (tg.x - state_tgs) * 128u + tid;
  if (channel >= p.conv_width) {
    return;
  }
  const uint rows = p.conv_kernel - 1u;
  for (uint r = 0u; r < rows; ++r) {
    const int src = int(p.tokens) - int(rows) + int(r);
    history[ulong(r) * p.conv_width + channel] =
        src < 0 ? history[ulong(uint(src + int(rows))) * p.conv_width + channel]
                : qkv[ulong(uint(src)) * p.conv_width + channel];
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_gdn_replay_prefix_commit_history_f16state(
    device half *state [[buffer(0)]],
    device const float *keys [[buffer(1)]],
    device const float *decays [[buffer(2)]],
    device const float *deltas [[buffer(3)]],
    device bfloat *history [[buffer(4)]],
    device const bfloat *qkv [[buffer(5)]],
    constant GdnLayerParams &p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (p.tokens == 0u) {
    return;
  }
  const uint width = p.value_heads * p.value_dim;
  const uint repeat = p.value_heads / p.key_heads;
  if ((p.key_dim & 3u) == 0u) {
    const uint kd4 = p.key_dim >> 2u;
    const uint state_vec4s = width * kd4;
    const uint state_tgs = (state_vec4s + 127u) >> 7u;
    if (tg.x < state_tgs) {
      const uint idx4 = tg.x * 128u + tid;
      if (idx4 >= state_vec4s) {
        return;
      }
      const uint row = idx4 / kd4;
      const uint feat4 = idx4 - row * kd4;
      const uint head = row / p.value_dim;
      const uint key_head = head / repeat;
      device half4 *state4 = reinterpret_cast<device half4 *>(state);
      device const float4 *keys4 =
          reinterpret_cast<device const float4 *>(keys);
      float4 val = float4(state4[idx4]);
      for (uint t = 0u; t < p.tokens; ++t) {
        const float dec = decays[ulong(t) * p.value_heads + head];
        const float del = deltas[ulong(t) * width + row];
        const float4 k4 =
            keys4[(ulong(t) * p.key_heads + key_head) * kd4 + feat4];
        val *= dec;
        val.x = fma(k4.x, del, val.x);
        val.y = fma(k4.y, del, val.y);
        val.z = fma(k4.z, del, val.z);
        val.w = fma(k4.w, del, val.w);
        val = gdn_quant_f16_state4(val);
      }
      state4[idx4] = half4(clamp(val, -65504.0f, 65504.0f));
      return;
    }
    const uint h_tid = (tg.x - state_tgs) * 128u + tid;
    const uint rows = p.conv_kernel - 1u;
    if ((p.conv_width & 3u) == 0u) {
      const uint ch0 = h_tid * 4u;
      if (ch0 >= p.conv_width) {
        return;
      }
      for (uint r = 0u; r < rows; ++r) {
        const int src = int(p.tokens) - int(rows) + int(r);
        const bfloat4 v =
            src < 0
                ? *reinterpret_cast<device const bfloat4 *>(
                      history + ulong(uint(src + int(rows))) * p.conv_width +
                      ch0)
                : *reinterpret_cast<device const bfloat4 *>(
                      qkv + ulong(uint(src)) * p.conv_width + ch0);
        *reinterpret_cast<device bfloat4 *>(history + ulong(r) * p.conv_width +
                                            ch0) = v;
      }
    } else {
      if (h_tid >= p.conv_width) {
        return;
      }
      for (uint r = 0u; r < rows; ++r) {
        const int src = int(p.tokens) - int(rows) + int(r);
        history[ulong(r) * p.conv_width + h_tid] =
            src < 0 ? history[ulong(uint(src + int(rows))) * p.conv_width + h_tid]
                    : qkv[ulong(uint(src)) * p.conv_width + h_tid];
      }
    }
    return;
  }

  const ulong state_elems = ulong(width) * p.key_dim;
  const uint state_tgs = uint((state_elems + 127ul) >> 7ul);
  if (tg.x < state_tgs) {
    const ulong i = ulong(tg.x) * 128ul + tid;
    if (i >= state_elems) {
      return;
    }
    const uint row = uint(i / p.key_dim);
    const uint feature = uint(i % p.key_dim);
    const uint head = row / p.value_dim;
    const uint key_head = head / repeat;
    float value = float(state[i]);
    for (uint t = 0u; t < p.tokens; ++t) {
      value *= decays[ulong(t) * p.value_heads + head];
      value = fma(keys[ulong(t) * p.key_heads * p.key_dim +
                       ulong(key_head) * p.key_dim + feature],
                  deltas[ulong(t) * width + row], value);
      value = gdn_quant_f16_state1(value);
    }
    state[i] = half(clamp(value, -65504.0f, 65504.0f));
    return;
  }
  const uint channel = (tg.x - state_tgs) * 128u + tid;
  if (channel >= p.conv_width) {
    return;
  }
  const uint rows = p.conv_kernel - 1u;
  for (uint r = 0u; r < rows; ++r) {
    const int src = int(p.tokens) - int(rows) + int(r);
    history[ulong(r) * p.conv_width + channel] =
        src < 0 ? history[ulong(uint(src + int(rows))) * p.conv_width + channel]
                : qkv[ulong(uint(src)) * p.conv_width + channel];
  }
}

// [MODEL:Qwen3.8-27B] Phase 6B-2 (WI6.6): Accepted-path-only GDN fold kernels.
template <typename StateT>
inline void gdn_fold_tree_path_impl(
    device StateT *state,
    device const float *keys,
    device const float *decays,
    device const float *deltas,
    device bfloat *history,
    device const bfloat *qkv,
    device const uint *accepted_path,
    constant GdnLayerParams &p,
    uint tid,
    uint3 tg) {
  if (p.tokens == 0u) {
    return;
  }
  const uint width = p.value_heads * p.value_dim;
  const uint repeat = p.value_heads / p.key_heads;
  const uint max_t = min(p.tokens, 16u);
  if ((p.key_dim & 3u) == 0u) {
    const uint kd4 = p.key_dim >> 2u;
    const uint state_vec4s = width * kd4;
    const uint state_tgs = (state_vec4s + 127u) >> 7u;
    if (tg.x < state_tgs) {
      const uint idx4 = tg.x * 128u + tid;
      if (idx4 >= state_vec4s) {
        return;
      }
      const uint row = idx4 / kd4;
      const uint feat4 = idx4 - row * kd4;
      const uint head = row / p.value_dim;
      const uint key_head = head / repeat;
      device const float4 *keys4 =
          reinterpret_cast<device const float4 *>(keys);
      if constexpr (GdnIsHalf<StateT>::value) {
        device half4 *state4 = reinterpret_cast<device half4 *>(state);
        float4 val = float4(state4[idx4]);
        for (uint t = 0u; t < max_t; ++t) {
          const uint node = accepted_path[t];
          const float dec = decays[ulong(node) * p.value_heads + head];
          const float del = deltas[ulong(node) * width + row];
          const float4 k4 =
              keys4[(ulong(node) * p.key_heads + key_head) * kd4 + feat4];
          val *= dec;
          val.x = fma(k4.x, del, val.x);
          val.y = fma(k4.y, del, val.y);
          val.z = fma(k4.z, del, val.z);
          val.w = fma(k4.w, del, val.w);
          val = gdn_quant_f16_state4(val);
        }
        state4[idx4] = half4(clamp(val, -65504.0f, 65504.0f));
      } else {
        device float4 *state4 = reinterpret_cast<device float4 *>(state);
        float4 val = state4[idx4];
        for (uint t = 0u; t < max_t; ++t) {
          const uint node = accepted_path[t];
          const float dec = decays[ulong(node) * p.value_heads + head];
          const float del = deltas[ulong(node) * width + row];
          const float4 k4 =
              keys4[(ulong(node) * p.key_heads + key_head) * kd4 + feat4];
          val *= dec;
          val.x = fma(k4.x, del, val.x);
          val.y = fma(k4.y, del, val.y);
          val.z = fma(k4.z, del, val.z);
          val.w = fma(k4.w, del, val.w);
        }
        state4[idx4] = val;
      }
      return;
    }
    const uint h_tid = (tg.x - state_tgs) * 128u + tid;
    const uint rows = p.conv_kernel - 1u;
    if ((p.conv_width & 3u) == 0u) {
      const uint ch0 = h_tid * 4u;
      if (ch0 >= p.conv_width) {
        return;
      }
      for (uint r = 0u; r < rows; ++r) {
        const int src = int(max_t) - int(rows) + int(r);
        const bfloat4 v =
            src < 0
                ? *reinterpret_cast<device const bfloat4 *>(
                      history + ulong(uint(src + int(rows))) * p.conv_width +
                      ch0)
                : *reinterpret_cast<device const bfloat4 *>(
                      qkv +
                      ulong(accepted_path[uint(src)]) * p.conv_width + ch0);
        *reinterpret_cast<device bfloat4 *>(history + ulong(r) * p.conv_width +
                                            ch0) = v;
      }
    } else {
      if (h_tid >= p.conv_width) {
        return;
      }
      for (uint r = 0u; r < rows; ++r) {
        const int src = int(max_t) - int(rows) + int(r);
        history[ulong(r) * p.conv_width + h_tid] =
            src < 0
                ? history[ulong(uint(src + int(rows))) * p.conv_width + h_tid]
                : qkv[ulong(accepted_path[uint(src)]) * p.conv_width + h_tid];
      }
    }
    return;
  }

  const ulong state_elems = ulong(width) * p.key_dim;
  const uint state_tgs = uint((state_elems + 127ul) >> 7ul);
  if (tg.x < state_tgs) {
    const ulong i = ulong(tg.x) * 128ul + tid;
    if (i >= state_elems) {
      return;
    }
    const uint row = uint(i / p.key_dim);
    const uint feature = uint(i % p.key_dim);
    const uint head = row / p.value_dim;
    const uint key_head = head / repeat;
    float value = float(state[i]);
    for (uint t = 0u; t < max_t; ++t) {
      const uint node = accepted_path[t];
      value *= decays[ulong(node) * p.value_heads + head];
      value = fma(keys[ulong(node) * p.key_heads * p.key_dim +
                       ulong(key_head) * p.key_dim + feature],
                  deltas[ulong(node) * width + row], value);
      if constexpr (GdnIsHalf<StateT>::value) {
        value = gdn_quant_f16_state1(value);
      }
    }
    if constexpr (GdnIsHalf<StateT>::value) {
      state[i] = half(clamp(value, -65504.0f, 65504.0f));
    } else {
      state[i] = value;
    }
    return;
  }
  const uint channel = (tg.x - state_tgs) * 128u + tid;
  if (channel >= p.conv_width) {
    return;
  }
  const uint rows = p.conv_kernel - 1u;
  for (uint r = 0u; r < rows; ++r) {
    const int src = int(max_t) - int(rows) + int(r);
    history[ulong(r) * p.conv_width + channel] =
        src < 0 ? history[ulong(uint(src + int(rows))) * p.conv_width + channel]
                : qkv[ulong(accepted_path[uint(src)]) * p.conv_width + channel];
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_gdn_fold_tree_path(
    device float *state [[buffer(0)]],
    device const float *keys [[buffer(1)]],
    device const float *decays [[buffer(2)]],
    device const float *deltas [[buffer(3)]],
    device bfloat *history [[buffer(4)]],
    device const bfloat *qkv [[buffer(5)]],
    device const uint *accepted_path [[buffer(6)]],
    constant GdnLayerParams &p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  gdn_fold_tree_path_impl<float>(state, keys, decays, deltas, history, qkv,
                                 accepted_path, p, tid, tg);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_gdn_fold_tree_path_f16state(
    device half *state [[buffer(0)]],
    device const float *keys [[buffer(1)]],
    device const float *decays [[buffer(2)]],
    device const float *deltas [[buffer(3)]],
    device bfloat *history [[buffer(4)]],
    device const bfloat *qkv [[buffer(5)]],
    device const uint *accepted_path [[buffer(6)]],
    constant GdnLayerParams &p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  gdn_fold_tree_path_impl<half>(state, keys, decays, deltas, history, qkv,
                                accepted_path, p, tid, tg);
}

template <typename StateT>
inline void gdn_fold_tree_path_slot_impl(
    device StateT *state,
    device const float *keys,
    device const float *decays,
    device const float *deltas,
    device bfloat *history,
    device const bfloat *qkv,
    device const uint *accepted_path_slots,
    constant GdnLayerParams &p,
    constant GdnTreeDeferredParams &dp,
    uint tid,
    uint3 tg) {
  const uint max_t = min(dp.pending_count, 16u);
  if (max_t == 0u) {
    return;
  }
  const ulong width = ulong(p.value_heads) * ulong(p.value_dim);
  const ulong key_width = ulong(p.key_heads) * ulong(p.key_dim);
  const ulong slot = ulong(dp.read_slot);
  device const float *s_keys = keys + slot * 16ul * key_width;
  device const float *s_decays = decays + slot * 16ul * ulong(p.value_heads);
  device const float *s_deltas = deltas + slot * 16ul * width;
  device const uint *s_path = accepted_path_slots + slot * 16ul;

  (void)history;
  (void)qkv;
  const uint repeat = p.value_heads / p.key_heads;
  if ((p.key_dim & 3u) == 0u) {
    const uint kd4 = p.key_dim >> 2u;
    const uint state_vec4s = uint(width) * kd4;
    const uint state_tgs = (state_vec4s + 127u) >> 7u;
    if (tg.x >= state_tgs) {
      return;
    }
    const uint idx4 = tg.x * 128u + tid;
    if (idx4 >= state_vec4s) {
      return;
    }
    const uint row = idx4 / kd4;
    const uint feat4 = idx4 - row * kd4;
    const uint head = row / p.value_dim;
    const uint key_head = head / repeat;
    device const float4 *keys4 =
        reinterpret_cast<device const float4 *>(s_keys);
    if constexpr (GdnIsHalf<StateT>::value) {
      device half4 *state4 = reinterpret_cast<device half4 *>(state);
      float4 val = float4(state4[idx4]);
      for (uint t = 0u; t < max_t; ++t) {
        const uint node = s_path[t];
        const float dec = s_decays[ulong(node) * p.value_heads + head];
        const float del = s_deltas[ulong(node) * width + row];
        const float4 k4 =
            keys4[(ulong(node) * p.key_heads + key_head) * kd4 + feat4];
        val *= dec;
        val.x = fma(k4.x, del, val.x);
        val.y = fma(k4.y, del, val.y);
        val.z = fma(k4.z, del, val.z);
        val.w = fma(k4.w, del, val.w);
        val = gdn_quant_f16_state4(val);
      }
      state4[idx4] = half4(clamp(val, -65504.0f, 65504.0f));
    } else {
      device float4 *state4 = reinterpret_cast<device float4 *>(state);
      float4 val = state4[idx4];
      for (uint t = 0u; t < max_t; ++t) {
        const uint node = s_path[t];
        const float dec = s_decays[ulong(node) * p.value_heads + head];
        const float del = s_deltas[ulong(node) * width + row];
        const float4 k4 =
            keys4[(ulong(node) * p.key_heads + key_head) * kd4 + feat4];
        val *= dec;
        val.x = fma(k4.x, del, val.x);
        val.y = fma(k4.y, del, val.y);
        val.z = fma(k4.z, del, val.z);
        val.w = fma(k4.w, del, val.w);
      }
      state4[idx4] = val;
    }
    return;
  }
  const uint state_elems = uint(width) * p.key_dim;
  const uint state_tgs = (state_elems + 127u) >> 7u;
  if (tg.x >= state_tgs) {
    return;
  }
  const uint idx = tg.x * 128u + tid;
  if (idx >= state_elems) {
    return;
  }
  const uint row = idx / p.key_dim;
  const uint feat = idx - row * p.key_dim;
  const uint head = row / p.value_dim;
  const uint key_head = head / repeat;
  float value = gdn_load_state1(state + idx);
  for (uint t = 0u; t < max_t; ++t) {
    const uint node = s_path[t];
    const float dec = s_decays[ulong(node) * p.value_heads + head];
    const float del = s_deltas[ulong(node) * width + row];
    const float k = s_keys[(ulong(node) * p.key_heads + key_head) * p.key_dim + feat];
    value = fma(k, del, value * dec);
    if constexpr (GdnIsHalf<StateT>::value) {
      value = gdn_quant_f16_state1(value);
    }
  }
  if constexpr (GdnIsHalf<StateT>::value) {
    state[idx] = half(clamp(value, -65504.0f, 65504.0f));
  } else {
    state[idx] = value;
  }
}

struct GdnHistoryTreeCommitParams {
  uint count;
  uint conv_width;
  uint conv_kernel;
  uint slot_offset;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_gdn_commit_history_tree_slot(
    device bfloat *history [[buffer(0)]],
    device const bfloat *replay_qkv [[buffer(1)]],
    device const uint *accepted_path_slots [[buffer(2)]],
    constant GdnHistoryTreeCommitParams &p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint max_t = min(p.count, 16u);
  if (max_t == 0u || p.conv_kernel <= 1u) {
    return;
  }
  const uint rows = p.conv_kernel - 1u;
  device const uint *s_path = accepted_path_slots + ulong(p.slot_offset);
  device const bfloat *s_qkv =
      replay_qkv + ulong(p.slot_offset) * ulong(p.conv_width);
  if ((p.conv_width & 3u) == 0u) {
    const uint channel4 = (tg.x * 128u + tid) * 4u;
    if (channel4 >= p.conv_width) {
      return;
    }
    for (uint r = 0u; r < rows; ++r) {
      const int src = int(max_t) - int(rows) + int(r);
      *reinterpret_cast<device bfloat4 *>(history + ulong(r) * p.conv_width +
                                          channel4) =
          src < 0 ? *reinterpret_cast<device const bfloat4 *>(
                        history + ulong(uint(src + int(rows))) * p.conv_width +
                        channel4)
                  : *reinterpret_cast<device const bfloat4 *>(
                        s_qkv + ulong(s_path[uint(src)]) * p.conv_width +
                        channel4);
    }
    return;
  }
  const uint channel = tg.x * 128u + tid;
  if (channel >= p.conv_width) {
    return;
  }
  for (uint r = 0u; r < rows; ++r) {
    const int src = int(max_t) - int(rows) + int(r);
    history[ulong(r) * p.conv_width + channel] =
        src < 0 ? history[ulong(uint(src + int(rows))) * p.conv_width + channel]
                : s_qkv[ulong(s_path[uint(src)]) * p.conv_width + channel];
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_gdn_fold_tree_path_slot(
    device float *state [[buffer(0)]],
    device const float *keys [[buffer(1)]],
    device const float *decays [[buffer(2)]],
    device const float *deltas [[buffer(3)]],
    device bfloat *history [[buffer(4)]],
    device const bfloat *qkv [[buffer(5)]],
    device const uint *accepted_path_slots [[buffer(6)]],
    constant GdnLayerParams &p [[buffer(7)]],
    constant GdnTreeDeferredParams &dp [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  gdn_fold_tree_path_slot_impl<float>(state, keys, decays, deltas, history, qkv,
                                      accepted_path_slots, p, dp, tid, tg);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_gdn_fold_tree_path_slot_f16state(
    device half *state [[buffer(0)]],
    device const float *keys [[buffer(1)]],
    device const float *decays [[buffer(2)]],
    device const float *deltas [[buffer(3)]],
    device bfloat *history [[buffer(4)]],
    device const bfloat *qkv [[buffer(5)]],
    device const uint *accepted_path_slots [[buffer(6)]],
    constant GdnLayerParams &p [[buffer(7)]],
    constant GdnTreeDeferredParams &dp [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  gdn_fold_tree_path_slot_impl<half>(state, keys, decays, deltas, history, qkv,
                                     accepted_path_slots, p, dp, tid, tg);
}

// ============================================================================
// Dim D (v0.8.0-m5rt.14): Multi-Slot (grid.z = B, B <= 8) Strided GDN Kernels
// Eliminates per-slot for(b=0..B-1) loops AND emit_split2 copies on all GDN
// layers for both Batched T=1 AR and Batched Speculative Verify (0-ULP exact).
// ============================================================================

struct GdnBatchedT1Params {
  uint key_heads;
  uint value_heads;
  uint key_dim;
  uint value_dim;
  uint conv_width;
  uint conv_kernel;
  uint batch_size;
  float epsilon;
  uint qkv_row_stride;
  uint z_row_stride;
  uint a_row_stride;
  uint b_row_stride;
  uint mp;
};

struct GdnBatchedVerifyParams {
  uint key_heads;
  uint value_heads;
  uint key_dim;
  uint value_dim;
  uint conv_width;
  uint conv_kernel;
  uint batch_size;
  uint total_tokens;
  float epsilon;
  uint qkv_row_stride;
  uint z_row_stride;
  uint a_row_stride;
  uint b_row_stride;
  uint slot_base;
  uint mp;
  uint reserved0;
  uint row_offsets[8];
  uint widths[8];
};

inline device const bfloat *gdn_select_const_bf16_8(
    uint slot,
    device const bfloat *p0, device const bfloat *p1,
    device const bfloat *p2, device const bfloat *p3,
    device const bfloat *p4, device const bfloat *p5,
    device const bfloat *p6, device const bfloat *p7) {
  switch (slot) {
  case 0u: return p0;
  case 1u: return p1;
  case 2u: return p2;
  case 3u: return p3;
  case 4u: return p4;
  case 5u: return p5;
  case 6u: return p6;
  default: return p7;
  }
}

inline device bfloat *gdn_select_bf16_8(
    uint slot,
    device bfloat *p0, device bfloat *p1,
    device bfloat *p2, device bfloat *p3,
    device bfloat *p4, device bfloat *p5,
    device bfloat *p6, device bfloat *p7) {
  switch (slot) {
  case 0u: return p0;
  case 1u: return p1;
  case 2u: return p2;
  case 3u: return p3;
  case 4u: return p4;
  case 5u: return p5;
  case 6u: return p6;
  default: return p7;
  }
}

inline device float *gdn_select_f32_8(
    uint slot,
    device float *p0, device float *p1,
    device float *p2, device float *p3,
    device float *p4, device float *p5,
    device float *p6, device float *p7) {
  switch (slot) {
  case 0u: return p0;
  case 1u: return p1;
  case 2u: return p2;
  case 3u: return p3;
  case 4u: return p4;
  case 5u: return p5;
  case 6u: return p6;
  default: return p7;
  }
}

inline device half *gdn_select_f16_8(
    uint slot,
    device half *p0, device half *p1,
    device half *p2, device half *p3,
    device half *p4, device half *p5,
    device half *p6, device half *p7) {
  switch (slot) {
  case 0u: return p0;
  case 1u: return p1;
  case 2u: return p2;
  case 3u: return p3;
  case 4u: return p4;
  case 5u: return p5;
  case 6u: return p6;
  default: return p7;
  }
}

inline device const float *gdn_select_const_f32_4(
    uint slot,
    device const float *p0, device const float *p1,
    device const float *p2, device const float *p3) {
  switch (slot) {
  case 0u: return p0;
  case 1u: return p1;
  case 2u: return p2;
  default: return p3;
  }
}

inline device const half *gdn_select_const_f16_4(
    uint slot,
    device const half *p0, device const half *p1,
    device const half *p2, device const half *p3) {
  switch (slot) {
  case 0u: return p0;
  case 1u: return p1;
  case 2u: return p2;
  default: return p3;
  }
}

inline device float *gdn_select_f32_4(
    uint slot,
    device float *p0, device float *p1,
    device float *p2, device float *p3) {
  switch (slot) {
  case 0u: return p0;
  case 1u: return p1;
  case 2u: return p2;
  default: return p3;
  }
}

inline float4 gdn_load_strided_conv_row4(
    int src_tok,
    device const bfloat *history,
    device const bfloat *qkv_slot,
    uint conv_width,
    uint qkv_row_stride,
    uint ch0) {
  device const bfloat *p =
      src_tok < 0
          ? (history + ulong(uint(src_tok + 3)) * ulong(conv_width) + ulong(ch0))
          : (qkv_slot + ulong(uint(src_tok)) * ulong(qkv_row_stride) + ulong(ch0));
  return float4(*reinterpret_cast<device const bfloat4 *>(p));
}

template <bool OutF16, typename StateT = float>
inline void gdn_t1_batched_conv_recurrent_norm_gate_impl(
    device const bfloat *qkv,
    device const bfloat *conv_weight,
    device const bfloat *a,
    device const bfloat *b,
    device const bfloat *a_log,
    device const bfloat *dt_bias,
    device const bfloat *z,
    device const bfloat *norm_weight,
    device bfloat *out_bf16,
    device half *out_f16,
    device const bfloat *history,
    device StateT *state,
    constant GdnBatchedT1Params &params,
    threadgroup float *tg_q,
    threadgroup float *tg_k,
    threadgroup float *tg_v,
    threadgroup float *tg_rec,
    uint lane,
    uint sg,
    uint value_head,
    uint slot) {
  const ulong value_width = ulong(params.value_heads) * 128ul;
  const uint repeat = params.value_heads / params.key_heads;
  const uint key_head = value_head / repeat;
  const uint key_width = params.key_heads * 128u;
  const ulong q_head_offset = ulong(key_head) * 128ul;
  const ulong k_head_offset = ulong(key_width) + q_head_offset;
  const ulong v_head_offset = ulong(2u * key_width) + ulong(value_head) * 128ul;

  device const bfloat *qkv_slot = qkv + ulong(slot) * params.qkv_row_stride;
  if (sg == 0u) {
    gdn_conv_silu_vec4_128ch_to_tg(qkv_slot, conv_weight, history,
                                   params.conv_width, q_head_offset, lane, tg_q);
  } else if (sg == 1u) {
    gdn_conv_silu_vec4_128ch_to_tg(qkv_slot, conv_weight, history,
                                   params.conv_width, k_head_offset, lane, tg_k);
  } else if (sg == 2u) {
    gdn_conv_silu_vec4_128ch_to_tg(qkv_slot, conv_weight, history,
                                   params.conv_width, v_head_offset, lane, tg_v);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inverse_scale = rsqrt(128.0f);
  const float dt_bias_val = (lane == 0u) ? float(dt_bias[value_head]) : 0.0f;
  const float neg_exp_a = (lane == 0u) ? -exp(float(a_log[value_head])) : 0.0f;

  const float q0 = tg_q[lane];
  const float q1 = tg_q[lane + 32u];
  const float q2 = tg_q[lane + 64u];
  const float q3 = tg_q[lane + 96u];
  const float k0 = tg_k[lane];
  const float k1 = tg_k[lane + 32u];
  const float k2 = tg_k[lane + 64u];
  const float k3 = tg_k[lane + 96u];

  float query_square = fma(q0, q0, 0.0f);
  query_square = fma(q1, q1, query_square);
  query_square = fma(q2, q2, query_square);
  query_square = fma(q3, q3, query_square);

  float key_square = fma(k0, k0, 0.0f);
  key_square = fma(k1, k1, key_square);
  key_square = fma(k2, k2, key_square);
  key_square = fma(k3, k3, key_square);

  const float query_inverse = rsqrt(simd_sum(query_square) / 128.0f + 1.0e-6f);
  const float key_inverse = rsqrt(simd_sum(key_square) / 128.0f + 1.0e-6f);

  float decay = 0.0f;
  float beta = 0.0f;
  if (lane == 0u) {
    const float activation =
        float(a[ulong(slot) * params.a_row_stride + value_head]) + dt_bias_val;
    const float softplus =
        activation > 20.0f ? activation : log(1.0f + exp(activation));
    decay = exp(neg_exp_a * softplus);
    beta = 1.0f / (1.0f + exp(-float(b[ulong(slot) * params.b_row_stride + value_head])));
  }
  decay = simd_broadcast_first(decay);
  beta = simd_broadcast_first(beta);

  const float nk0 = k0 * key_inverse * inverse_scale;
  const float nk1 = k1 * key_inverse * inverse_scale;
  const float nk2 = k2 * key_inverse * inverse_scale;
  const float nk3 = k3 * key_inverse * inverse_scale;
  const float nq0 = q0 * query_inverse * inverse_scale * inverse_scale;
  const float nq1 = q1 * query_inverse * inverse_scale * inverse_scale;
  const float nq2 = q2 * query_inverse * inverse_scale * inverse_scale;
  const float nq3 = q3 * query_inverse * inverse_scale * inverse_scale;

  for (uint base4 = 0u; base4 < 16u; base4 += 4u) {
    const uint r_local = sg * 16u + base4;
    const uint row_base = value_head * 128u + r_local;

    const float v0 = tg_v[r_local + 0u];
    const float v1 = tg_v[r_local + 1u];
    const float v2 = tg_v[r_local + 2u];
    const float v3 = tg_v[r_local + 3u];

    device StateT *st0 = state + ulong(row_base + 0u) * 128ul;
    device StateT *st1 = state + ulong(row_base + 1u) * 128ul;
    device StateT *st2 = state + ulong(row_base + 2u) * 128ul;
    device StateT *st3 = state + ulong(row_base + 3u) * 128ul;

    float r0_s0 = gdn_load_state1(st0 + lane),
          r0_s1 = gdn_load_state1(st0 + lane + 32u),
          r0_s2 = gdn_load_state1(st0 + lane + 64u),
          r0_s3 = gdn_load_state1(st0 + lane + 96u);
    float r1_s0 = gdn_load_state1(st1 + lane),
          r1_s1 = gdn_load_state1(st1 + lane + 32u),
          r1_s2 = gdn_load_state1(st1 + lane + 64u),
          r1_s3 = gdn_load_state1(st1 + lane + 96u);
    float r2_s0 = gdn_load_state1(st2 + lane),
          r2_s1 = gdn_load_state1(st2 + lane + 32u),
          r2_s2 = gdn_load_state1(st2 + lane + 64u),
          r2_s3 = gdn_load_state1(st2 + lane + 96u);
    float r3_s0 = gdn_load_state1(st3 + lane),
          r3_s1 = gdn_load_state1(st3 + lane + 32u),
          r3_s2 = gdn_load_state1(st3 + lane + 64u),
          r3_s3 = gdn_load_state1(st3 + lane + 96u);

    {
      r0_s0 *= decay;
      float mem = fma(r0_s0, nk0, 0.0f);
      r0_s1 *= decay;
      mem = fma(r0_s1, nk1, mem);
      r0_s2 *= decay;
      mem = fma(r0_s2, nk2, mem);
      r0_s3 *= decay;
      mem = fma(r0_s3, nk3, mem);
      const float delta = (v0 - simd_sum(mem)) * beta;
      r0_s0 = fma(nk0, delta, r0_s0);
      float proj = fma(r0_s0, nq0, 0.0f);
      r0_s1 = fma(nk1, delta, r0_s1);
      proj = fma(r0_s1, nq1, proj);
      r0_s2 = fma(nk2, delta, r0_s2);
      proj = fma(r0_s2, nq2, proj);
      r0_s3 = fma(nk3, delta, r0_s3);
      proj = fma(r0_s3, nq3, proj);
      proj = simd_sum(proj);
      if (lane == 0u) tg_rec[r_local + 0u] = float(bfloat(proj));
    }
    {
      r1_s0 *= decay;
      float mem = fma(r1_s0, nk0, 0.0f);
      r1_s1 *= decay;
      mem = fma(r1_s1, nk1, mem);
      r1_s2 *= decay;
      mem = fma(r1_s2, nk2, mem);
      r1_s3 *= decay;
      mem = fma(r1_s3, nk3, mem);
      const float delta = (v1 - simd_sum(mem)) * beta;
      r1_s0 = fma(nk0, delta, r1_s0);
      float proj = fma(r1_s0, nq0, 0.0f);
      r1_s1 = fma(nk1, delta, r1_s1);
      proj = fma(r1_s1, nq1, proj);
      r1_s2 = fma(nk2, delta, r1_s2);
      proj = fma(r1_s2, nq2, proj);
      r1_s3 = fma(nk3, delta, r1_s3);
      proj = fma(r1_s3, nq3, proj);
      proj = simd_sum(proj);
      if (lane == 0u) tg_rec[r_local + 1u] = float(bfloat(proj));
    }
    {
      r2_s0 *= decay;
      float mem = fma(r2_s0, nk0, 0.0f);
      r2_s1 *= decay;
      mem = fma(r2_s1, nk1, mem);
      r2_s2 *= decay;
      mem = fma(r2_s2, nk2, mem);
      r2_s3 *= decay;
      mem = fma(r2_s3, nk3, mem);
      const float delta = (v2 - simd_sum(mem)) * beta;
      r2_s0 = fma(nk0, delta, r2_s0);
      float proj = fma(r2_s0, nq0, 0.0f);
      r2_s1 = fma(nk1, delta, r2_s1);
      proj = fma(r2_s1, nq1, proj);
      r2_s2 = fma(nk2, delta, r2_s2);
      proj = fma(r2_s2, nq2, proj);
      r2_s3 = fma(nk3, delta, r2_s3);
      proj = fma(r2_s3, nq3, proj);
      proj = simd_sum(proj);
      if (lane == 0u) tg_rec[r_local + 2u] = float(bfloat(proj));
    }
    {
      r3_s0 *= decay;
      float mem = fma(r3_s0, nk0, 0.0f);
      r3_s1 *= decay;
      mem = fma(r3_s1, nk1, mem);
      r3_s2 *= decay;
      mem = fma(r3_s2, nk2, mem);
      r3_s3 *= decay;
      mem = fma(r3_s3, nk3, mem);
      const float delta = (v3 - simd_sum(mem)) * beta;
      r3_s0 = fma(nk0, delta, r3_s0);
      float proj = fma(r3_s0, nq0, 0.0f);
      r3_s1 = fma(nk1, delta, r3_s1);
      proj = fma(r3_s1, nq1, proj);
      r3_s2 = fma(nk2, delta, r3_s2);
      proj = fma(r3_s2, nq2, proj);
      r3_s3 = fma(nk3, delta, r3_s3);
      proj = fma(r3_s3, nq3, proj);
      proj = simd_sum(proj);
      if (lane == 0u) tg_rec[r_local + 3u] = float(bfloat(proj));
    }

    gdn_store_state1(st0 + lane, r0_s0);
    gdn_store_state1(st0 + lane + 32u, r0_s1);
    gdn_store_state1(st0 + lane + 64u, r0_s2);
    gdn_store_state1(st0 + lane + 96u, r0_s3);
    gdn_store_state1(st1 + lane, r1_s0);
    gdn_store_state1(st1 + lane + 32u, r1_s1);
    gdn_store_state1(st1 + lane + 64u, r1_s2);
    gdn_store_state1(st1 + lane + 96u, r1_s3);
    gdn_store_state1(st2 + lane, r2_s0);
    gdn_store_state1(st2 + lane + 32u, r2_s1);
    gdn_store_state1(st2 + lane + 64u, r2_s2);
    gdn_store_state1(st2 + lane + 96u, r2_s3);
    gdn_store_state1(st3 + lane, r3_s0);
    gdn_store_state1(st3 + lane + 32u, r3_s1);
    gdn_store_state1(st3 + lane + 64u, r3_s2);
    gdn_store_state1(st3 + lane + 96u, r3_s3);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float square_sum = 0.0f;
    for (uint feature = lane; feature < 128u; feature += 32u) {
      const float value = tg_rec[feature];
      square_sum = fma(value, value, square_sum);
    }
    const float inverse = rsqrt(simd_sum(square_sum) / 128.0f + params.epsilon);
    device const bfloat *gate =
        z + ulong(slot) * params.z_row_stride + ulong(value_head) * 128ul;
    const ulong dst_base = ulong(slot) * value_width + ulong(value_head) * 128ul;
    for (uint feature = lane; feature < 128u; feature += 32u) {
      const float gate_value = float(gate[feature]);
      const float normalized =
          tg_rec[feature] * inverse * float(norm_weight[feature]);
      if constexpr (OutF16) {
        const float gated =
            float(bfloat(normalized * gate_value / (1.0f + exp(-gate_value))));
        out_f16[dst_base + feature] = half(clamp(gated, -65504.0f, 65504.0f));
      } else {
        out_bf16[dst_base + feature] =
            bfloat(normalized * gate_value / (1.0f + exp(-gate_value)));
      }
    }
  }
  if constexpr (OutF16) {
    if (slot == 0u) {
      for (uint pad_row = params.batch_size + sg; pad_row < params.mp; pad_row += 8u) {
        device half *dst_pad =
            out_f16 + ulong(pad_row) * value_width + ulong(value_head) * 128ul;
        for (uint feature = lane; feature < 128u; feature += 32u) {
          dst_pad[feature] = half(0.0h);
        }
      }
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_gdn_t1_batched_conv_recurrent_norm_gate(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device const bfloat *a [[buffer(2)]],
    device const bfloat *b [[buffer(3)]],
    device const bfloat *a_log [[buffer(4)]],
    device const bfloat *dt_bias [[buffer(5)]],
    device const bfloat *z [[buffer(6)]],
    device const bfloat *norm_weight [[buffer(7)]],
    device bfloat *output [[buffer(8)]],
    device const bfloat *h0 [[buffer(9)]],
    device const bfloat *h1 [[buffer(10)]],
    device const bfloat *h2 [[buffer(11)]],
    device const bfloat *h3 [[buffer(12)]],
    device const bfloat *h4 [[buffer(13)]],
    device const bfloat *h5 [[buffer(14)]],
    device const bfloat *h6 [[buffer(15)]],
    device const bfloat *h7 [[buffer(16)]],
    device float *st0 [[buffer(17)]],
    device float *st1 [[buffer(18)]],
    device float *st2 [[buffer(19)]],
    device float *st3 [[buffer(20)]],
    device float *st4 [[buffer(21)]],
    device float *st5 [[buffer(22)]],
    device float *st6 [[buffer(23)]],
    device float *st7 [[buffer(24)]],
    constant GdnBatchedT1Params &params [[buffer(25)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  const uint value_head = tg_position.y;
  const uint slot = tg_position.z;
  if (value_head >= params.value_heads || slot >= params.batch_size) {
    return;
  }
  threadgroup float tg_q[128];
  threadgroup float tg_k[128];
  threadgroup float tg_v[128];
  threadgroup float tg_rec[128];
  device const bfloat *hist =
      gdn_select_const_bf16_8(slot, h0, h1, h2, h3, h4, h5, h6, h7);
  device float *st =
      gdn_select_f32_8(slot, st0, st1, st2, st3, st4, st5, st6, st7);
  gdn_t1_batched_conv_recurrent_norm_gate_impl<false>(
      qkv, conv_weight, a, b, a_log, dt_bias, z, norm_weight, output, nullptr,
      hist, st, params, tg_q, tg_k, tg_v, tg_rec, lane, sg, value_head, slot);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_gdn_t1_batched_conv_recurrent_norm_gate_f16(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device const bfloat *a [[buffer(2)]],
    device const bfloat *b [[buffer(3)]],
    device const bfloat *a_log [[buffer(4)]],
    device const bfloat *dt_bias [[buffer(5)]],
    device const bfloat *z [[buffer(6)]],
    device const bfloat *norm_weight [[buffer(7)]],
    device half *output_f16 [[buffer(8)]],
    device const bfloat *h0 [[buffer(9)]],
    device const bfloat *h1 [[buffer(10)]],
    device const bfloat *h2 [[buffer(11)]],
    device const bfloat *h3 [[buffer(12)]],
    device const bfloat *h4 [[buffer(13)]],
    device const bfloat *h5 [[buffer(14)]],
    device const bfloat *h6 [[buffer(15)]],
    device const bfloat *h7 [[buffer(16)]],
    device float *st0 [[buffer(17)]],
    device float *st1 [[buffer(18)]],
    device float *st2 [[buffer(19)]],
    device float *st3 [[buffer(20)]],
    device float *st4 [[buffer(21)]],
    device float *st5 [[buffer(22)]],
    device float *st6 [[buffer(23)]],
    device float *st7 [[buffer(24)]],
    constant GdnBatchedT1Params &params [[buffer(25)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  const uint value_head = tg_position.y;
  const uint slot = tg_position.z;
  if (value_head >= params.value_heads || slot >= params.batch_size) {
    return;
  }
  threadgroup float tg_q[128];
  threadgroup float tg_k[128];
  threadgroup float tg_v[128];
  threadgroup float tg_rec[128];
  device const bfloat *hist =
      gdn_select_const_bf16_8(slot, h0, h1, h2, h3, h4, h5, h6, h7);
  device float *st =
      gdn_select_f32_8(slot, st0, st1, st2, st3, st4, st5, st6, st7);
  gdn_t1_batched_conv_recurrent_norm_gate_impl<true>(
      qkv, conv_weight, a, b, a_log, dt_bias, z, norm_weight, nullptr,
      output_f16, hist, st, params, tg_q, tg_k, tg_v, tg_rec, lane, sg,
      value_head, slot);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_gdn_t1_batched_conv_recurrent_norm_gate_f16state(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device const bfloat *a [[buffer(2)]],
    device const bfloat *b [[buffer(3)]],
    device const bfloat *a_log [[buffer(4)]],
    device const bfloat *dt_bias [[buffer(5)]],
    device const bfloat *z [[buffer(6)]],
    device const bfloat *norm_weight [[buffer(7)]],
    device bfloat *output [[buffer(8)]],
    device const bfloat *h0 [[buffer(9)]],
    device const bfloat *h1 [[buffer(10)]],
    device const bfloat *h2 [[buffer(11)]],
    device const bfloat *h3 [[buffer(12)]],
    device const bfloat *h4 [[buffer(13)]],
    device const bfloat *h5 [[buffer(14)]],
    device const bfloat *h6 [[buffer(15)]],
    device const bfloat *h7 [[buffer(16)]],
    device half *st0 [[buffer(17)]],
    device half *st1 [[buffer(18)]],
    device half *st2 [[buffer(19)]],
    device half *st3 [[buffer(20)]],
    device half *st4 [[buffer(21)]],
    device half *st5 [[buffer(22)]],
    device half *st6 [[buffer(23)]],
    device half *st7 [[buffer(24)]],
    constant GdnBatchedT1Params &params [[buffer(25)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  const uint value_head = tg_position.y;
  const uint slot = tg_position.z;
  if (value_head >= params.value_heads || slot >= params.batch_size) {
    return;
  }
  threadgroup float tg_q[128];
  threadgroup float tg_k[128];
  threadgroup float tg_v[128];
  threadgroup float tg_rec[128];
  device const bfloat *hist =
      gdn_select_const_bf16_8(slot, h0, h1, h2, h3, h4, h5, h6, h7);
  device half *st =
      gdn_select_f16_8(slot, st0, st1, st2, st3, st4, st5, st6, st7);
  gdn_t1_batched_conv_recurrent_norm_gate_impl<false, half>(
      qkv, conv_weight, a, b, a_log, dt_bias, z, norm_weight, output, nullptr,
      hist, st, params, tg_q, tg_k, tg_v, tg_rec, lane, sg, value_head, slot);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_gdn_t1_batched_conv_recurrent_norm_gate_f16_f16state(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device const bfloat *a [[buffer(2)]],
    device const bfloat *b [[buffer(3)]],
    device const bfloat *a_log [[buffer(4)]],
    device const bfloat *dt_bias [[buffer(5)]],
    device const bfloat *z [[buffer(6)]],
    device const bfloat *norm_weight [[buffer(7)]],
    device half *output_f16 [[buffer(8)]],
    device const bfloat *h0 [[buffer(9)]],
    device const bfloat *h1 [[buffer(10)]],
    device const bfloat *h2 [[buffer(11)]],
    device const bfloat *h3 [[buffer(12)]],
    device const bfloat *h4 [[buffer(13)]],
    device const bfloat *h5 [[buffer(14)]],
    device const bfloat *h6 [[buffer(15)]],
    device const bfloat *h7 [[buffer(16)]],
    device half *st0 [[buffer(17)]],
    device half *st1 [[buffer(18)]],
    device half *st2 [[buffer(19)]],
    device half *st3 [[buffer(20)]],
    device half *st4 [[buffer(21)]],
    device half *st5 [[buffer(22)]],
    device half *st6 [[buffer(23)]],
    device half *st7 [[buffer(24)]],
    constant GdnBatchedT1Params &params [[buffer(25)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  const uint value_head = tg_position.y;
  const uint slot = tg_position.z;
  if (value_head >= params.value_heads || slot >= params.batch_size) {
    return;
  }
  threadgroup float tg_q[128];
  threadgroup float tg_k[128];
  threadgroup float tg_v[128];
  threadgroup float tg_rec[128];
  device const bfloat *hist =
      gdn_select_const_bf16_8(slot, h0, h1, h2, h3, h4, h5, h6, h7);
  device half *st =
      gdn_select_f16_8(slot, st0, st1, st2, st3, st4, st5, st6, st7);
  gdn_t1_batched_conv_recurrent_norm_gate_impl<true, half>(
      qkv, conv_weight, a, b, a_log, dt_bias, z, norm_weight, nullptr,
      output_f16, hist, st, params, tg_q, tg_k, tg_v, tg_rec, lane, sg,
      value_head, slot);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_gdn_commit_history_batched_vec4_t1(
    device const bfloat *qkv [[buffer(0)]],
    device bfloat *h0 [[buffer(1)]],
    device bfloat *h1 [[buffer(2)]],
    device bfloat *h2 [[buffer(3)]],
    device bfloat *h3 [[buffer(4)]],
    device bfloat *h4 [[buffer(5)]],
    device bfloat *h5 [[buffer(6)]],
    device bfloat *h6 [[buffer(7)]],
    device bfloat *h7 [[buffer(8)]],
    constant GdnBatchedT1Params &params [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint ch0 = gid.x * 4u;
  const uint slot = gid.y;
  if (ch0 >= params.conv_width || slot >= params.batch_size) {
    return;
  }
  device bfloat *history =
      gdn_select_bf16_8(slot, h0, h1, h2, h3, h4, h5, h6, h7);
  device bfloat4 *r0 =
      reinterpret_cast<device bfloat4 *>(history + 0ul * params.conv_width + ch0);
  device bfloat4 *r1 =
      reinterpret_cast<device bfloat4 *>(history + 1ul * params.conv_width + ch0);
  device bfloat4 *r2 =
      reinterpret_cast<device bfloat4 *>(history + 2ul * params.conv_width + ch0);
  const bfloat4 h1_bf = *r1;
  const bfloat4 h2_bf = *r2;
  const bfloat4 x0_bf = *reinterpret_cast<device const bfloat4 *>(
      qkv + ulong(slot) * params.qkv_row_stride + ch0);
  *r0 = h1_bf;
  *r1 = h2_bf;
  *r2 = x0_bf;
}

kernel void omlx_m5_gdn_conv_silu_vec4_t8_verify_save_batched(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv_weight [[buffer(1)]],
    device bfloat *convolved [[buffer(2)]],
    device const bfloat *h0 [[buffer(3)]],
    device const bfloat *h1 [[buffer(4)]],
    device const bfloat *h2 [[buffer(5)]],
    device const bfloat *h3 [[buffer(6)]],
    device const bfloat *h4 [[buffer(7)]],
    device const bfloat *h5 [[buffer(8)]],
    device const bfloat *h6 [[buffer(9)]],
    device const bfloat *h7 [[buffer(10)]],
    device bfloat *rqk0 [[buffer(11)]],
    device bfloat *rqk1 [[buffer(12)]],
    device bfloat *rqk2 [[buffer(13)]],
    device bfloat *rqk3 [[buffer(14)]],
    device bfloat *rqk4 [[buffer(15)]],
    device bfloat *rqk5 [[buffer(16)]],
    device bfloat *rqk6 [[buffer(17)]],
    device bfloat *rqk7 [[buffer(18)]],
    constant GdnBatchedVerifyParams &params [[buffer(19)]],
    uint3 gid [[thread_position_in_grid]]) {
  const uint ch0 = gid.x * 4u;
  const uint t_base = gid.y * 8u;
  const uint slot = gid.z;
  if (slot >= params.batch_size) {
    return;
  }
  const uint tokens = params.widths[slot];
  if (ch0 >= params.conv_width || t_base >= tokens) {
    return;
  }
  const uint row_off = params.row_offsets[slot];
  device const bfloat *qkv_slot = qkv + ulong(row_off) * params.qkv_row_stride;
  device bfloat *conv_slot = convolved + ulong(row_off) * params.conv_width;
  device const bfloat *history =
      gdn_select_const_bf16_8(slot, h0, h1, h2, h3, h4, h5, h6, h7);
  device bfloat *replay_qkv =
      gdn_select_bf16_8(slot, rqk0, rqk1, rqk2, rqk3, rqk4, rqk5, rqk6, rqk7);
  const uint count = min(8u, tokens - t_base);

  if (params.conv_kernel == 4u && (params.conv_width & 3u) == 0u) {
    device const bfloat4 *wp = reinterpret_cast<device const bfloat4 *>(
        conv_weight + ulong(ch0) * 4ul);
    const float4 c0 = float4(wp[0]);
    const float4 c1 = float4(wp[1]);
    const float4 c2 = float4(wp[2]);
    const float4 c3 = float4(wp[3]);
    const float4 w0(c0.x, c1.x, c2.x, c3.x);
    const float4 w1(c0.y, c1.y, c2.y, c3.y);
    const float4 w2(c0.z, c1.z, c2.z, c3.z);
    const float4 w3(c0.w, c1.w, c2.w, c3.w);

    float4 xm3 = gdn_load_strided_conv_row4(int(t_base) - 3, history, qkv_slot,
                                            params.conv_width,
                                            params.qkv_row_stride, ch0);
    float4 xm2 = gdn_load_strided_conv_row4(int(t_base) - 2, history, qkv_slot,
                                            params.conv_width,
                                            params.qkv_row_stride, ch0);
    float4 xm1 = gdn_load_strided_conv_row4(int(t_base) - 1, history, qkv_slot,
                                            params.conv_width,
                                            params.qkv_row_stride, ch0);

    for (uint s = 0u; s < count; ++s) {
      const uint tok = t_base + s;
      const ulong qkv_off = ulong(tok) * ulong(params.qkv_row_stride) + ulong(ch0);
      const ulong dst_off = ulong(tok) * ulong(params.conv_width) + ulong(ch0);
      const bfloat4 xcur_bf =
          *reinterpret_cast<device const bfloat4 *>(qkv_slot + qkv_off);
      *reinterpret_cast<device bfloat4 *>(replay_qkv + dst_off) = xcur_bf;
      const float4 xcur = float4(xcur_bf);
      float4 sum = fma(xm3, w0, float4(0.0f));
      sum = fma(xm2, w1, sum);
      sum = fma(xm1, w2, sum);
      sum = fma(xcur, w3, sum);
      *reinterpret_cast<device bfloat4 *>(conv_slot + dst_off) =
          bfloat4(sum / (1.0f + exp(-sum)));
      xm3 = xm2;
      xm2 = xm1;
      xm1 = xcur;
    }
    return;
  }

  const uint history_tokens = params.conv_kernel - 1u;
  for (uint s = 0u; s < count; ++s) {
    const uint tok = t_base + s;
    for (uint j = 0u; j < 4u && (ch0 + j) < params.conv_width; ++j) {
      const uint ch = ch0 + j;
      const ulong dst_off = ulong(tok) * params.conv_width + ch;
      replay_qkv[dst_off] = qkv_slot[ulong(tok) * params.qkv_row_stride + ch];
      float sum = 0.0f;
      for (uint tap = 0u; tap < params.conv_kernel; ++tap) {
        const int src_tok = int(tok) + int(tap) - int(history_tokens);
        const float inp =
            src_tok < 0
                ? float(history[ulong(uint(src_tok + int(history_tokens))) *
                                    params.conv_width +
                                ch])
                : float(qkv_slot[ulong(uint(src_tok)) * params.qkv_row_stride + ch]);
        sum = fma(inp,
                  float(conv_weight[ulong(ch) * params.conv_kernel + tap]),
                  sum);
      }
      conv_slot[dst_off] = bfloat(sum / (1.0f + exp(-sum)));
    }
  }
}

template <typename StateT>
inline void gdn_recurrent_record_4row_batched4_impl(
    device const bfloat *convolved,
    device const bfloat *a,
    device const bfloat *b,
    device const bfloat *a_log,
    device const bfloat *dt_bias,
    device bfloat *recurrent,
    device const StateT *st0_buf,
    device float *rk0_buf,
    device float *rd0_buf,
    device float *rdel0_buf,
    device const StateT *st1_buf,
    device float *rk1_buf,
    device float *rd1_buf,
    device float *rdel1_buf,
    device const StateT *st2_buf,
    device float *rk2_buf,
    device float *rd2_buf,
    device float *rdel2_buf,
    device const StateT *st3_buf,
    device float *rk3_buf,
    device float *rd3_buf,
    device float *rdel3_buf,
    constant GdnBatchedVerifyParams &params,
    uint lane,
    uint3 tg_position) {
  const uint row_base = tg_position.y * 4u;
  const uint local_slot = tg_position.z;
  const uint slot = params.slot_base + local_slot;
  const uint value_width = params.value_heads * params.value_dim;
  if (row_base >= value_width || local_slot >= 4u || slot >= params.batch_size) {
    return;
  }
  const uint tokens = params.widths[slot];
  if (tokens == 0u) {
    return;
  }
  const uint row_off = params.row_offsets[slot];
  device const StateT *state = nullptr;
  if constexpr (GdnIsHalf<StateT>::value) {
    state = gdn_select_const_f16_4(local_slot, st0_buf, st1_buf, st2_buf, st3_buf);
  } else {
    state = gdn_select_const_f32_4(local_slot, st0_buf, st1_buf, st2_buf, st3_buf);
  }
  device float *record_keys =
      gdn_select_f32_4(local_slot, rk0_buf, rk1_buf, rk2_buf, rk3_buf);
  device float *record_decays =
      gdn_select_f32_4(local_slot, rd0_buf, rd1_buf, rd2_buf, rd3_buf);
  device float *record_deltas =
      gdn_select_f32_4(local_slot, rdel0_buf, rdel1_buf, rdel2_buf, rdel3_buf);

  const uint value_head = row_base / params.value_dim;
  const uint value_index0 = row_base - value_head * params.value_dim;
  const uint repeat = params.value_heads / params.key_heads;
  const uint key_head = value_head / repeat;
  const uint key_width = params.key_heads * 128u;
  const float inverse_scale = rsqrt(128.0f);
  const float dt_bias_val = lane == 0u ? float(dt_bias[value_head]) : 0.0f;
  const float neg_exp_a = lane == 0u ? -exp(float(a_log[value_head])) : 0.0f;
  const ulong q_head_offset = ulong(key_head) * 128ul;
  const ulong k_head_offset = ulong(key_width) + q_head_offset;
  const ulong v_base_offset =
      ulong(2u * key_width) + ulong(value_head * params.value_dim + value_index0);

  device const StateT *st0 = state + ulong(row_base + 0u) * 128ul;
  device const StateT *st1 = state + ulong(row_base + 1u) * 128ul;
  device const StateT *st2 = state + ulong(row_base + 2u) * 128ul;
  device const StateT *st3 = state + ulong(row_base + 3u) * 128ul;

  float r0_s0 = gdn_load_state1(st0 + lane),
        r0_s1 = gdn_load_state1(st0 + lane + 32u),
        r0_s2 = gdn_load_state1(st0 + lane + 64u),
        r0_s3 = gdn_load_state1(st0 + lane + 96u);
  float r1_s0 = gdn_load_state1(st1 + lane),
        r1_s1 = gdn_load_state1(st1 + lane + 32u),
        r1_s2 = gdn_load_state1(st1 + lane + 64u),
        r1_s3 = gdn_load_state1(st1 + lane + 96u);
  float r2_s0 = gdn_load_state1(st2 + lane),
        r2_s1 = gdn_load_state1(st2 + lane + 32u),
        r2_s2 = gdn_load_state1(st2 + lane + 64u),
        r2_s3 = gdn_load_state1(st2 + lane + 96u);
  float r3_s0 = gdn_load_state1(st3 + lane),
        r3_s1 = gdn_load_state1(st3 + lane + 32u),
        r3_s2 = gdn_load_state1(st3 + lane + 64u),
        r3_s3 = gdn_load_state1(st3 + lane + 96u);

  for (uint token = 0u; token < tokens; ++token) {
    const uint global_tok = row_off + token;
    device const bfloat *token_row =
        convolved + ulong(global_tok) * params.conv_width;
    device const bfloat *query = token_row + q_head_offset;
    device const bfloat *key = token_row + k_head_offset;

    const float q0 = float(query[lane]);
    const float q1 = float(query[lane + 32u]);
    const float q2 = float(query[lane + 64u]);
    const float q3 = float(query[lane + 96u]);
    const float k0 = float(key[lane]);
    const float k1 = float(key[lane + 32u]);
    const float k2 = float(key[lane + 64u]);
    const float k3 = float(key[lane + 96u]);

    float query_square = fma(q0, q0, 0.0f);
    query_square = fma(q1, q1, query_square);
    query_square = fma(q2, q2, query_square);
    query_square = fma(q3, q3, query_square);

    float key_square = fma(k0, k0, 0.0f);
    key_square = fma(k1, k1, key_square);
    key_square = fma(k2, k2, key_square);
    key_square = fma(k3, k3, key_square);

    const float query_inverse = rsqrt(simd_sum(query_square) / 128.0f + 1.0e-6f);
    const float key_inverse = rsqrt(simd_sum(key_square) / 128.0f + 1.0e-6f);

    float decay = 0.0f;
    float beta = 0.0f;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (lane == 0u) {
      const float activation =
          float(a[ulong(global_tok) * params.a_row_stride + value_head]) +
          dt_bias_val;
      const float softplus =
          activation > 20.0f ? activation : log(1.0f + exp(activation));
      decay = exp(neg_exp_a * softplus);
      beta = 1.0f /
             (1.0f + exp(-float(b[ulong(global_tok) * params.b_row_stride + value_head])));
      const bfloat4 v4 =
          *reinterpret_cast<device const bfloat4 *>(token_row + v_base_offset);
      v0 = float(v4.x); v1 = float(v4.y); v2 = float(v4.z); v3 = float(v4.w);
    }
    decay = simd_broadcast_first(decay);
    beta = simd_broadcast_first(beta);
    v0 = simd_broadcast_first(v0);
    v1 = simd_broadcast_first(v1);
    v2 = simd_broadcast_first(v2);
    v3 = simd_broadcast_first(v3);

    const float nk0 = k0 * key_inverse * inverse_scale;
    const float nk1 = k1 * key_inverse * inverse_scale;
    const float nk2 = k2 * key_inverse * inverse_scale;
    const float nk3 = k3 * key_inverse * inverse_scale;
    const float nq0 = q0 * query_inverse * inverse_scale * inverse_scale;
    const float nq1 = q1 * query_inverse * inverse_scale * inverse_scale;
    const float nq2 = q2 * query_inverse * inverse_scale * inverse_scale;
    const float nq3 = q3 * query_inverse * inverse_scale * inverse_scale;

    if (value_index0 == 0u) {
      if (lane == 0u) {
        record_decays[ulong(token) * params.value_heads + value_head] = decay;
      }
      if ((value_head % repeat) == 0u) {
        const ulong k_rec_base = ulong(token) * key_width + q_head_offset;
        record_keys[k_rec_base + lane] = nk0;
        record_keys[k_rec_base + lane + 32u] = nk1;
        record_keys[k_rec_base + lane + 64u] = nk2;
        record_keys[k_rec_base + lane + 96u] = nk3;
      }
    }

    const ulong rec_out_base = ulong(global_tok) * value_width + row_base;
    const ulong del_out_base = ulong(token) * value_width + row_base;

    {
      r0_s0 *= decay;
      float mem = fma(r0_s0, nk0, 0.0f);
      r0_s1 *= decay;
      mem = fma(r0_s1, nk1, mem);
      r0_s2 *= decay;
      mem = fma(r0_s2, nk2, mem);
      r0_s3 *= decay;
      mem = fma(r0_s3, nk3, mem);
      const float delta = (v0 - simd_sum(mem)) * beta;
      r0_s0 = fma(nk0, delta, r0_s0);
      float proj = fma(r0_s0, nq0, 0.0f);
      r0_s1 = fma(nk1, delta, r0_s1);
      proj = fma(r0_s1, nq1, proj);
      r0_s2 = fma(nk2, delta, r0_s2);
      proj = fma(r0_s2, nq2, proj);
      r0_s3 = fma(nk3, delta, r0_s3);
      proj = fma(r0_s3, nq3, proj);
      proj = simd_sum(proj);
      if (lane == 0u) {
        record_deltas[del_out_base + 0u] = delta;
        recurrent[rec_out_base + 0u] = bfloat(proj);
      }
    }
    {
      r1_s0 *= decay;
      float mem = fma(r1_s0, nk0, 0.0f);
      r1_s1 *= decay;
      mem = fma(r1_s1, nk1, mem);
      r1_s2 *= decay;
      mem = fma(r1_s2, nk2, mem);
      r1_s3 *= decay;
      mem = fma(r1_s3, nk3, mem);
      const float delta = (v1 - simd_sum(mem)) * beta;
      r1_s0 = fma(nk0, delta, r1_s0);
      float proj = fma(r1_s0, nq0, 0.0f);
      r1_s1 = fma(nk1, delta, r1_s1);
      proj = fma(r1_s1, nq1, proj);
      r1_s2 = fma(nk2, delta, r1_s2);
      proj = fma(r1_s2, nq2, proj);
      r1_s3 = fma(nk3, delta, r1_s3);
      proj = fma(r1_s3, nq3, proj);
      proj = simd_sum(proj);
      if (lane == 0u) {
        record_deltas[del_out_base + 1u] = delta;
        recurrent[rec_out_base + 1u] = bfloat(proj);
      }
    }
    {
      r2_s0 *= decay;
      float mem = fma(r2_s0, nk0, 0.0f);
      r2_s1 *= decay;
      mem = fma(r2_s1, nk1, mem);
      r2_s2 *= decay;
      mem = fma(r2_s2, nk2, mem);
      r2_s3 *= decay;
      mem = fma(r2_s3, nk3, mem);
      const float delta = (v2 - simd_sum(mem)) * beta;
      r2_s0 = fma(nk0, delta, r2_s0);
      float proj = fma(r2_s0, nq0, 0.0f);
      r2_s1 = fma(nk1, delta, r2_s1);
      proj = fma(r2_s1, nq1, proj);
      r2_s2 = fma(nk2, delta, r2_s2);
      proj = fma(r2_s2, nq2, proj);
      r2_s3 = fma(nk3, delta, r2_s3);
      proj = fma(r2_s3, nq3, proj);
      proj = simd_sum(proj);
      if (lane == 0u) {
        record_deltas[del_out_base + 2u] = delta;
        recurrent[rec_out_base + 2u] = bfloat(proj);
      }
    }
    {
      r3_s0 *= decay;
      float mem = fma(r3_s0, nk0, 0.0f);
      r3_s1 *= decay;
      mem = fma(r3_s1, nk1, mem);
      r3_s2 *= decay;
      mem = fma(r3_s2, nk2, mem);
      r3_s3 *= decay;
      mem = fma(r3_s3, nk3, mem);
      const float delta = (v3 - simd_sum(mem)) * beta;
      r3_s0 = fma(nk0, delta, r3_s0);
      float proj = fma(r3_s0, nq0, 0.0f);
      r3_s1 = fma(nk1, delta, r3_s1);
      proj = fma(r3_s1, nq1, proj);
      r3_s2 = fma(nk2, delta, r3_s2);
      proj = fma(r3_s2, nq2, proj);
      r3_s3 = fma(nk3, delta, r3_s3);
      proj = fma(r3_s3, nq3, proj);
      proj = simd_sum(proj);
      if (lane == 0u) {
        record_deltas[del_out_base + 3u] = delta;
        recurrent[rec_out_base + 3u] = bfloat(proj);
      }
    }
    if constexpr (GdnIsHalf<StateT>::value) {
      r0_s0 = gdn_quant_f16_state1(r0_s0);
      r0_s1 = gdn_quant_f16_state1(r0_s1);
      r0_s2 = gdn_quant_f16_state1(r0_s2);
      r0_s3 = gdn_quant_f16_state1(r0_s3);
      r1_s0 = gdn_quant_f16_state1(r1_s0);
      r1_s1 = gdn_quant_f16_state1(r1_s1);
      r1_s2 = gdn_quant_f16_state1(r1_s2);
      r1_s3 = gdn_quant_f16_state1(r1_s3);
      r2_s0 = gdn_quant_f16_state1(r2_s0);
      r2_s1 = gdn_quant_f16_state1(r2_s1);
      r2_s2 = gdn_quant_f16_state1(r2_s2);
      r2_s3 = gdn_quant_f16_state1(r2_s3);
      r3_s0 = gdn_quant_f16_state1(r3_s0);
      r3_s1 = gdn_quant_f16_state1(r3_s1);
      r3_s2 = gdn_quant_f16_state1(r3_s2);
      r3_s3 = gdn_quant_f16_state1(r3_s3);
    }
  }
}

kernel void omlx_m5_gdn_recurrent_record_4row_batched4(
    device const bfloat *convolved [[buffer(0)]],
    device const bfloat *a [[buffer(1)]],
    device const bfloat *b [[buffer(2)]],
    device const bfloat *a_log [[buffer(3)]],
    device const bfloat *dt_bias [[buffer(4)]],
    device bfloat *recurrent [[buffer(5)]],
    device const float *st0_buf [[buffer(6)]],
    device float *rk0_buf [[buffer(7)]],
    device float *rd0_buf [[buffer(8)]],
    device float *rdel0_buf [[buffer(9)]],
    device const float *st1_buf [[buffer(10)]],
    device float *rk1_buf [[buffer(11)]],
    device float *rd1_buf [[buffer(12)]],
    device float *rdel1_buf [[buffer(13)]],
    device const float *st2_buf [[buffer(14)]],
    device float *rk2_buf [[buffer(15)]],
    device float *rd2_buf [[buffer(16)]],
    device float *rdel2_buf [[buffer(17)]],
    device const float *st3_buf [[buffer(18)]],
    device float *rk3_buf [[buffer(19)]],
    device float *rd3_buf [[buffer(20)]],
    device float *rdel3_buf [[buffer(21)]],
    constant GdnBatchedVerifyParams &params [[buffer(22)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  gdn_recurrent_record_4row_batched4_impl<float>(
      convolved, a, b, a_log, dt_bias, recurrent, st0_buf, rk0_buf, rd0_buf,
      rdel0_buf, st1_buf, rk1_buf, rd1_buf, rdel1_buf, st2_buf, rk2_buf,
      rd2_buf, rdel2_buf, st3_buf, rk3_buf, rd3_buf, rdel3_buf, params, lane,
      tg_position);
}

kernel void omlx_m5_gdn_recurrent_record_4row_batched4_f16state(
    device const bfloat *convolved [[buffer(0)]],
    device const bfloat *a [[buffer(1)]],
    device const bfloat *b [[buffer(2)]],
    device const bfloat *a_log [[buffer(3)]],
    device const bfloat *dt_bias [[buffer(4)]],
    device bfloat *recurrent [[buffer(5)]],
    device const half *st0_buf [[buffer(6)]],
    device float *rk0_buf [[buffer(7)]],
    device float *rd0_buf [[buffer(8)]],
    device float *rdel0_buf [[buffer(9)]],
    device const half *st1_buf [[buffer(10)]],
    device float *rk1_buf [[buffer(11)]],
    device float *rd1_buf [[buffer(12)]],
    device float *rdel1_buf [[buffer(13)]],
    device const half *st2_buf [[buffer(14)]],
    device float *rk2_buf [[buffer(15)]],
    device float *rd2_buf [[buffer(16)]],
    device float *rdel2_buf [[buffer(17)]],
    device const half *st3_buf [[buffer(18)]],
    device float *rk3_buf [[buffer(19)]],
    device float *rd3_buf [[buffer(20)]],
    device float *rdel3_buf [[buffer(21)]],
    constant GdnBatchedVerifyParams &params [[buffer(22)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  gdn_recurrent_record_4row_batched4_impl<half>(
      convolved, a, b, a_log, dt_bias, recurrent, st0_buf, rk0_buf, rd0_buf,
      rdel0_buf, st1_buf, rk1_buf, rd1_buf, rdel1_buf, st2_buf, rk2_buf,
      rd2_buf, rdel2_buf, st3_buf, rk3_buf, rd3_buf, rdel3_buf, params, lane,
      tg_position);
}

kernel void omlx_m5_gdn_norm_gate_strided(
    device const bfloat *recurrent [[buffer(0)]],
    device const bfloat *z [[buffer(1)]],
    device const bfloat *norm_weight [[buffer(2)]],
    device bfloat *output [[buffer(3)]],
    constant GdnBatchedVerifyParams &params [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  const uint logical_head = tg_position.y;
  const uint token = logical_head / params.value_heads;
  if (token >= params.total_tokens) {
    return;
  }
  const uint value_head = logical_head - token * params.value_heads;
  const ulong value_width = ulong(params.value_heads) * params.value_dim;
  device const bfloat *row =
      recurrent + ulong(token) * value_width + ulong(value_head) * params.value_dim;
  device const bfloat *gate =
      z + ulong(token) * params.z_row_stride + ulong(value_head) * params.value_dim;
  device bfloat *destination =
      output + ulong(token) * value_width + ulong(value_head) * params.value_dim;
  float square_sum = 0.0f;
  for (uint feature = lane; feature < params.value_dim; feature += 32u) {
    const float value = float(row[feature]);
    square_sum = fma(value, value, square_sum);
  }
  const float inverse =
      rsqrt(simd_sum(square_sum) / float(params.value_dim) + params.epsilon);
  for (uint feature = lane; feature < params.value_dim; feature += 32u) {
    const float gate_value = float(gate[feature]);
    const float normalized =
        float(row[feature]) * inverse * float(norm_weight[feature]);
    destination[feature] =
        bfloat(normalized * gate_value / (1.0f + exp(-gate_value)));
  }
}

kernel void omlx_m5_gdn_norm_gate_f16_strided(
    device const bfloat *recurrent [[buffer(0)]],
    device const bfloat *z [[buffer(1)]],
    device const bfloat *norm_weight [[buffer(2)]],
    device half *output_f16 [[buffer(3)]],
    constant GdnBatchedVerifyParams &params [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  const uint logical_head = tg_position.y;
  const uint token = logical_head / params.value_heads;
  if (token >= params.mp) {
    return;
  }
  const uint value_head = logical_head - token * params.value_heads;
  const ulong value_width = ulong(params.value_heads) * params.value_dim;
  device half *destination =
      output_f16 + ulong(token) * value_width + ulong(value_head) * params.value_dim;
  if (token >= params.total_tokens) {
    for (uint feature = lane; feature < params.value_dim; feature += 32u) {
      destination[feature] = half(0.0h);
    }
    return;
  }
  device const bfloat *row =
      recurrent + ulong(token) * value_width + ulong(value_head) * params.value_dim;
  device const bfloat *gate =
      z + ulong(token) * params.z_row_stride + ulong(value_head) * params.value_dim;
  float square_sum = 0.0f;
  for (uint feature = lane; feature < params.value_dim; feature += 32u) {
    const float value = float(row[feature]);
    square_sum = fma(value, value, square_sum);
  }
  const float inverse =
      rsqrt(simd_sum(square_sum) / float(params.value_dim) + params.epsilon);
  for (uint feature = lane; feature < params.value_dim; feature += 32u) {
    const float gate_value = float(gate[feature]);
    const float normalized =
        float(row[feature]) * inverse * float(norm_weight[feature]);
    const float gated =
        float(bfloat(normalized * gate_value / (1.0f + exp(-gate_value))));
    destination[feature] = half(clamp(gated, -65504.0f, 65504.0f));
  }
}
