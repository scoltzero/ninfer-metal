#include <metal_simdgroup>
#include <metal_stdlib>
#include "fwht64.h"

using namespace metal;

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

kernel void omlx_m5_paged_attention_split_partial(
    device const bfloat *query [[buffer(0)]],
    device const bfloat *cache_key [[buffer(1)]],
    device const bfloat *cache_value [[buffer(2)]],
    device float *partial_max [[buffer(3)]],
    device float *partial_sum [[buffer(4)]],
    device float *partial_output [[buffer(5)]],
    device const uint *page_table [[buffer(6)]],
    constant PagedSplitAttentionParams &params [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  const uint split = tg_position.x;
  const uint logical_head = tg_position.y;
  const uint token = logical_head / params.query_heads;
  if (split >= params.split_count || token >= params.tokens)
    return;
  const uint query_head = logical_head - token * params.query_heads;
  const uint kv_head =
      query_head / (params.query_heads / params.key_value_heads);
  const ulong kv_width = ulong(params.key_value_heads) * params.head_dim;
  const uint first = split * params.split_tokens;
  const uint last =
      min(first + params.split_tokens, params.cache_start + token + 1);
  const ulong record = ulong(logical_head) * params.split_count + split;
  if (first >= last) {
    if (lane == 0) {
      partial_max[record] = -INFINITY;
      partial_sum[record] = 0.0f;
    }
    for (uint feature = lane; feature < params.head_dim; feature += 32)
      partial_output[record * params.head_dim + feature] = 0.0f;
    return;
  }
  device const bfloat *q = query + ulong(token) * params.query_token_stride +
                           ulong(query_head) * params.query_head_stride;
  const float scale = rsqrt(float(params.head_dim));
  float q_reg[8];
#pragma clang loop unroll(full)
  for (uint index = 0; index < 8; ++index) {
    const uint feature = lane + index * 32;
    q_reg[index] = feature < params.head_dim ? float(q[feature]) : 0.0f;
  }

  float running_max = -INFINITY;
  float denominator = 0.0f;
  float accumulators[8];
#pragma clang loop unroll(full)
  for (uint index = 0; index < 8; ++index)
    accumulators[index] = 0.0f;

  const uint final_page = (last + params.page_tokens - 1) / params.page_tokens;
  const ulong head_offset = ulong(kv_head) * params.head_dim;

  if (params.head_dim == 256) {
    for (uint page = first / params.page_tokens; page < final_page; ++page) {
      const ulong base = ulong(page_table[page]) * params.page_tokens;
      const uint begin =
          max(first, page * params.page_tokens) - page * params.page_tokens;
      const uint end =
          min(last, (page + 1) * params.page_tokens) - page * params.page_tokens;
      for (uint within = begin; within < end; ++within) {
        const ulong kv_offset = (base + within) * kv_width + head_offset;
        device const bfloat *k = cache_key + kv_offset;
        device const bfloat *v = cache_value + kv_offset;
        float partial = 0.0f;
#pragma clang loop unroll(full)
        for (uint index = 0; index < 8; ++index) {
          partial = fma(q_reg[index], float(k[lane + index * 32]), partial);
        }
        const float score = simd_sum(partial) * scale;
        if (score > running_max) {
          const float rescale =
              (running_max == -INFINITY || score == INFINITY)
                  ? 0.0f
                  : exp(running_max - score);
          denominator = fma(denominator, rescale, 1.0f);
          running_max = score;
#pragma clang loop unroll(full)
          for (uint index = 0; index < 8; ++index) {
            accumulators[index] =
                fma(accumulators[index], rescale, float(v[lane + index * 32]));
          }
        } else if (score > -INFINITY) {
          const float probability =
              (score == running_max) ? 1.0f : exp(score - running_max);
          denominator += probability;
#pragma clang loop unroll(full)
          for (uint index = 0; index < 8; ++index) {
            accumulators[index] = fma(probability, float(v[lane + index * 32]),
                                      accumulators[index]);
          }
        }
      }
    }
  } else {
    for (uint page = first / params.page_tokens; page < final_page; ++page) {
      const ulong base = ulong(page_table[page]) * params.page_tokens;
      const uint begin =
          max(first, page * params.page_tokens) - page * params.page_tokens;
      const uint end =
          min(last, (page + 1) * params.page_tokens) - page * params.page_tokens;
      for (uint within = begin; within < end; ++within) {
        const ulong kv_offset = (base + within) * kv_width + head_offset;
        device const bfloat *k = cache_key + kv_offset;
        device const bfloat *v = cache_value + kv_offset;
        float partial = 0.0f;
#pragma clang loop unroll(full)
        for (uint index = 0; index < 8; ++index) {
          const uint feature = lane + index * 32;
          if (feature < params.head_dim)
            partial = fma(q_reg[index], float(k[feature]), partial);
        }
        const float score = simd_sum(partial) * scale;
        if (score > running_max) {
          const float rescale =
              (running_max == -INFINITY || score == INFINITY)
                  ? 0.0f
                  : exp(running_max - score);
          denominator = fma(denominator, rescale, 1.0f);
          running_max = score;
#pragma clang loop unroll(full)
          for (uint index = 0; index < 8; ++index) {
            const uint feature = lane + index * 32;
            if (feature < params.head_dim)
              accumulators[index] =
                  fma(accumulators[index], rescale, float(v[feature]));
          }
        } else if (score > -INFINITY) {
          const float probability =
              (score == running_max) ? 1.0f : exp(score - running_max);
          denominator += probability;
#pragma clang loop unroll(full)
          for (uint index = 0; index < 8; ++index) {
            const uint feature = lane + index * 32;
            if (feature < params.head_dim)
              accumulators[index] =
                  fma(probability, float(v[feature]), accumulators[index]);
          }
        }
      }
    }
  }
  if (lane == 0) {
    partial_max[record] = running_max;
    partial_sum[record] = denominator;
  }
#pragma clang loop unroll(full)
  for (uint index = 0; index < 8; ++index) {
    const uint feature = lane + index * 32;
    if (feature < params.head_dim)
      partial_output[record * params.head_dim + feature] = accumulators[index];
  }
}

kernel void omlx_m5_paged_attention_split_merge(
    device const bfloat *gate [[buffer(0)]],
    device const float *partial_max [[buffer(1)]],
    device const float *partial_sum [[buffer(2)]],
    device const float *partial_output [[buffer(3)]],
    device bfloat *output [[buffer(4)]],
    constant PagedSplitAttentionParams &params [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  const uint logical_head = tg_position.y;
  const uint token = logical_head / params.query_heads;
  if (token >= params.tokens)
    return;
  const uint query_head = logical_head - token * params.query_heads;
  const ulong begin = ulong(logical_head) * params.split_count;
  float maximum = -INFINITY;
  for (uint split = 0; split < params.split_count; ++split)
    maximum = max(maximum, partial_max[begin + split]);
  float denominator = 0.0f;
  for (uint split = 0; split < params.split_count; ++split) {
    const float chunk_sum = partial_sum[begin + split];
    if (chunk_sum > 0.0f)
      denominator += chunk_sum * exp(partial_max[begin + split] - maximum);
  }
  device const bfloat *g = gate + ulong(token) * params.gate_token_stride +
                           ulong(query_head) * params.gate_head_stride;
  for (uint feature = lane; feature < params.head_dim; feature += 32) {
    float total = 0.0f;
    for (uint split = 0; split < params.split_count; ++split) {
      const float chunk_sum = partial_sum[begin + split];
      if (chunk_sum > 0.0f)
        total = fma(exp(partial_max[begin + split] - maximum),
                    partial_output[(begin + split) * params.head_dim + feature],
                    total);
    }
    const float norm_o = (denominator > 0.0f) ? (total / denominator) : 0.0f;
    const float out_val = (params.gate_head_stride != 0u)
                              ? (norm_o / (1.0f + exp(-float(g[feature]))))
                              : norm_o;
    output[ulong(logical_head) * params.head_dim + feature] = bfloat(out_val);
  }
}

// Diagnostic unfused gate control: keep the FP32 softmax/value result until
// the second dispatch so the rounding boundary matches the fused path.
kernel void omlx_m5_paged_attention_split_merge_ungated(
    device const float *partial_max [[buffer(0)]],
    device const float *partial_sum [[buffer(1)]],
    device const float *partial_output [[buffer(2)]],
    device float *ungated [[buffer(3)]],
    constant PagedSplitAttentionParams &params [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  const uint logical_head = tg_position.y;
  const uint token = logical_head / params.query_heads;
  if (token >= params.tokens)
    return;
  const ulong begin = ulong(logical_head) * params.split_count;
  float maximum = -INFINITY;
  for (uint split = 0; split < params.split_count; ++split)
    maximum = max(maximum, partial_max[begin + split]);
  float denominator = 0.0f;
  for (uint split = 0; split < params.split_count; ++split) {
    const float sum = partial_sum[begin + split];
    if (sum > 0.0f)
      denominator += sum * exp(partial_max[begin + split] - maximum);
  }
  for (uint feature = lane; feature < params.head_dim; feature += 32) {
    float total = 0.0f;
    for (uint split = 0; split < params.split_count; ++split)
      if (partial_sum[begin + split] > 0.0f)
        total += partial_output[(begin + split) * params.head_dim + feature] *
                 exp(partial_max[begin + split] - maximum);
    ungated[ulong(logical_head) * params.head_dim + feature] =
        total / denominator;
  }
}
kernel void
omlx_m5_attention_apply_gate_fp32(device const float *ungated [[buffer(0)]],
                                  device const bfloat *gate [[buffer(1)]],
                                  device bfloat *output [[buffer(2)]],
                                  constant PagedSplitAttentionParams &params
                                  [[buffer(3)]],
                                  uint i [[thread_position_in_grid]]) {
  if (ulong(i) >= ulong(params.tokens) * params.query_heads * params.head_dim)
    return;
  const uint logical_head = i / params.head_dim;
  const uint token = logical_head / params.query_heads;
  const uint query_head = logical_head - token * params.query_heads;
  const uint feature = i % params.head_dim;
  if (params.gate_head_stride == 0u) {
    output[i] = bfloat(ungated[i]);
    return;
  }
  const ulong gate_index = ulong(token) * params.gate_token_stride +
                           ulong(query_head) * params.gate_head_stride +
                           feature;
  output[i] = bfloat(ungated[i] / (1.0f + exp(-float(gate[gate_index]))));
}

// Decoupled Split-KV parameter block (72 B = 18 x uint32):
// Words 0..15 are layout-identical to `PagedSplitAttentionParams` (compatible
// with `omlx_m5_paged_attention_split_merge`); words 16..17 explicitly separate
// `logical_rope_start` (monotonic RoPE metadata, never used for KV scan/mask)
// from `active_kv_start` and hard cap `active_kv_tokens` (= active_kv_start + tokens).
struct PagedSplitDecoupledAttentionParams {
  uint query_heads;
  uint key_value_heads;
  uint head_dim;
  uint tokens;
  uint active_kv_start;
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
  uint logical_rope_start;
  uint active_kv_tokens;
};

// Decoupled Split-KV partial scan: scans ONLY active page-table slots up to
// `min(active_kv_start + token + 1, active_kv_tokens)`. Multi-token Verify
// tail-page causal masking depends exclusively on active KV tail offset so
// evicted historical pages never corrupt causal masking. 0 B TG SRAM, 0 B spill.
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_paged_attention_split_partial_decoupled(
    device const bfloat *query [[buffer(0)]],
    device const bfloat *cache_key [[buffer(1)]],
    device const bfloat *cache_value [[buffer(2)]],
    device float *partial_max [[buffer(3)]],
    device float *partial_sum [[buffer(4)]],
    device float *partial_output [[buffer(5)]],
    device const uint *page_table [[buffer(6)]],
    constant PagedSplitDecoupledAttentionParams &params [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  const uint split = tg_position.x;
  const uint logical_head = tg_position.y;
  const uint token = logical_head / params.query_heads;
  if (split >= params.split_count || token >= params.tokens)
    return;
  const uint query_head = logical_head - token * params.query_heads;
  const uint kv_head =
      query_head / (params.query_heads / params.key_value_heads);
  const ulong kv_width = ulong(params.key_value_heads) * params.head_dim;
  const uint active_cap =
      (params.active_kv_tokens > 0u)
          ? params.active_kv_tokens
          : (params.active_kv_start + params.tokens);
  const uint row_ctx = min(params.active_kv_start + token + 1u, active_cap);
  const uint first = split * params.split_tokens;
  const uint last = min(first + params.split_tokens, row_ctx);
  const ulong record = ulong(logical_head) * params.split_count + split;
  if (first >= last) {
    if (lane == 0u) {
      partial_max[record] = -INFINITY;
      partial_sum[record] = 0.0f;
    }
    for (uint feature = lane; feature < params.head_dim; feature += 32u)
      partial_output[record * params.head_dim + feature] = 0.0f;
    return;
  }
  device const bfloat *q = query + ulong(token) * params.query_token_stride +
                           ulong(query_head) * params.query_head_stride;
  const float scale = rsqrt(float(params.head_dim));
  const uint final_page = (last + params.page_tokens - 1u) / params.page_tokens;
  const ulong head_offset = ulong(kv_head) * params.head_dim;

  float running_max = -INFINITY;
  float denominator = 0.0f;

  if (params.head_dim == 256u) {
    const float4 q0 = float4(float(q[lane + 0u]), float(q[lane + 32u]),
                             float(q[lane + 64u]), float(q[lane + 96u]));
    const float4 q1 = float4(float(q[lane + 128u]), float(q[lane + 160u]),
                             float(q[lane + 192u]), float(q[lane + 224u]));
    float4 a0(0.0f);
    float4 a1(0.0f);
    for (uint page = first / params.page_tokens; page < final_page; ++page) {
      const ulong base = ulong(page_table[page]) * params.page_tokens;
      const uint p_start = page * params.page_tokens;
      const uint begin = max(first, p_start) - p_start;
      const uint end = min(last, p_start + params.page_tokens) - p_start;
      for (uint within = begin; within < end; ++within) {
        const ulong kv_offset = (base + within) * kv_width + head_offset;
        device const bfloat *k = cache_key + kv_offset;
        device const bfloat *v = cache_value + kv_offset;
        float partial = fma(q0.x, float(k[lane + 0u]), 0.0f);
        partial = fma(q0.y, float(k[lane + 32u]), partial);
        partial = fma(q0.z, float(k[lane + 64u]), partial);
        partial = fma(q0.w, float(k[lane + 96u]), partial);
        partial = fma(q1.x, float(k[lane + 128u]), partial);
        partial = fma(q1.y, float(k[lane + 160u]), partial);
        partial = fma(q1.z, float(k[lane + 192u]), partial);
        partial = fma(q1.w, float(k[lane + 224u]), partial);
        const float score = simd_sum(partial) * scale;
        const float4 v0 = float4(float(v[lane + 0u]), float(v[lane + 32u]),
                                 float(v[lane + 64u]), float(v[lane + 96u]));
        const float4 v1 = float4(float(v[lane + 128u]), float(v[lane + 160u]),
                                 float(v[lane + 192u]), float(v[lane + 224u]));
        if (score > running_max) {
          const float rescale =
              (running_max == -INFINITY || score == INFINITY)
                  ? 0.0f
                  : exp(running_max - score);
          denominator = fma(denominator, rescale, 1.0f);
          running_max = score;
          a0 = fma(a0, float4(rescale), v0);
          a1 = fma(a1, float4(rescale), v1);
        } else if (score > -INFINITY) {
          const float probability =
              (score == running_max) ? 1.0f : exp(score - running_max);
          denominator += probability;
          a0 = fma(float4(probability), v0, a0);
          a1 = fma(float4(probability), v1, a1);
        }
      }
    }
    if (lane == 0u) {
      partial_max[record] = running_max;
      partial_sum[record] = denominator;
    }
    device float *po = partial_output + record * 256ul;
    po[lane + 0u] = a0.x;
    po[lane + 32u] = a0.y;
    po[lane + 64u] = a0.z;
    po[lane + 96u] = a0.w;
    po[lane + 128u] = a1.x;
    po[lane + 160u] = a1.y;
    po[lane + 192u] = a1.z;
    po[lane + 224u] = a1.w;
    return;
  }

  const float4 q0 = float4(
      (lane + 0u < params.head_dim) ? float(q[lane + 0u]) : 0.0f,
      (lane + 32u < params.head_dim) ? float(q[lane + 32u]) : 0.0f,
      (lane + 64u < params.head_dim) ? float(q[lane + 64u]) : 0.0f,
      (lane + 96u < params.head_dim) ? float(q[lane + 96u]) : 0.0f);
  const float4 q1 = float4(
      (lane + 128u < params.head_dim) ? float(q[lane + 128u]) : 0.0f,
      (lane + 160u < params.head_dim) ? float(q[lane + 160u]) : 0.0f,
      (lane + 192u < params.head_dim) ? float(q[lane + 192u]) : 0.0f,
      (lane + 224u < params.head_dim) ? float(q[lane + 224u]) : 0.0f);
  float4 a0(0.0f);
  float4 a1(0.0f);
  for (uint page = first / params.page_tokens; page < final_page; ++page) {
    const ulong base = ulong(page_table[page]) * params.page_tokens;
    const uint p_start = page * params.page_tokens;
    const uint begin = max(first, p_start) - p_start;
    const uint end = min(last, p_start + params.page_tokens) - p_start;
    for (uint within = begin; within < end; ++within) {
      const ulong kv_offset = (base + within) * kv_width + head_offset;
      device const bfloat *k = cache_key + kv_offset;
      device const bfloat *v = cache_value + kv_offset;
      float partial = 0.0f;
      if (lane + 0u < params.head_dim) partial = fma(q0.x, float(k[lane + 0u]), partial);
      if (lane + 32u < params.head_dim) partial = fma(q0.y, float(k[lane + 32u]), partial);
      if (lane + 64u < params.head_dim) partial = fma(q0.z, float(k[lane + 64u]), partial);
      if (lane + 96u < params.head_dim) partial = fma(q0.w, float(k[lane + 96u]), partial);
      if (lane + 128u < params.head_dim) partial = fma(q1.x, float(k[lane + 128u]), partial);
      if (lane + 160u < params.head_dim) partial = fma(q1.y, float(k[lane + 160u]), partial);
      if (lane + 192u < params.head_dim) partial = fma(q1.z, float(k[lane + 192u]), partial);
      if (lane + 224u < params.head_dim) partial = fma(q1.w, float(k[lane + 224u]), partial);
      const float score = simd_sum(partial) * scale;
      const float4 v0 = float4(
          (lane + 0u < params.head_dim) ? float(v[lane + 0u]) : 0.0f,
          (lane + 32u < params.head_dim) ? float(v[lane + 32u]) : 0.0f,
          (lane + 64u < params.head_dim) ? float(v[lane + 64u]) : 0.0f,
          (lane + 96u < params.head_dim) ? float(v[lane + 96u]) : 0.0f);
      const float4 v1 = float4(
          (lane + 128u < params.head_dim) ? float(v[lane + 128u]) : 0.0f,
          (lane + 160u < params.head_dim) ? float(v[lane + 160u]) : 0.0f,
          (lane + 192u < params.head_dim) ? float(v[lane + 192u]) : 0.0f,
          (lane + 224u < params.head_dim) ? float(v[lane + 224u]) : 0.0f);
      if (score > running_max) {
        const float rescale =
            (running_max == -INFINITY || score == INFINITY)
                ? 0.0f
                : exp(running_max - score);
        denominator = fma(denominator, rescale, 1.0f);
        running_max = score;
        a0 = fma(a0, float4(rescale), v0);
        a1 = fma(a1, float4(rescale), v1);
      } else if (score > -INFINITY) {
        const float probability =
            (score == running_max) ? 1.0f : exp(score - running_max);
        denominator += probability;
        a0 = fma(float4(probability), v0, a0);
        a1 = fma(float4(probability), v1, a1);
      }
    }
  }
  if (lane == 0u) {
    partial_max[record] = running_max;
    partial_sum[record] = denominator;
  }
  device float *po = partial_output + record * params.head_dim;
  if (lane + 0u < params.head_dim) po[lane + 0u] = a0.x;
  if (lane + 32u < params.head_dim) po[lane + 32u] = a0.y;
  if (lane + 64u < params.head_dim) po[lane + 64u] = a0.z;
  if (lane + 96u < params.head_dim) po[lane + 96u] = a0.w;
  if (lane + 128u < params.head_dim) po[lane + 128u] = a1.x;
  if (lane + 160u < params.head_dim) po[lane + 160u] = a1.y;
  if (lane + 192u < params.head_dim) po[lane + 192u] = a1.z;
  if (lane + 224u < params.head_dim) po[lane + 224u] = a1.w;
}

// [MODEL:Muse-Glimmer-1.5-30B] Split-KV partial supporting sliding window and
// optional positions buffer; pairs directly with omlx_m5_paged_attention_split_merge.
struct MuseSplitAttentionParams {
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
  uint use_positions_buf;
};

[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_muse_paged_attention_split_partial(
    device const bfloat *query [[buffer(0)]],
    device const bfloat *cache_key [[buffer(1)]],
    device const bfloat *cache_value [[buffer(2)]],
    device float *partial_max [[buffer(3)]],
    device float *partial_sum [[buffer(4)]],
    device float *partial_output [[buffer(5)]],
    device const uint *page_table [[buffer(6)]],
    device const uint *positions [[buffer(7)]],
    constant MuseSplitAttentionParams &params [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  const uint split = tg_position.x;
  const uint logical_head = tg_position.y;
  const uint token = logical_head / params.query_heads;
  if (split >= params.split_count || token >= params.tokens)
    return;
  const uint query_head = logical_head - token * params.query_heads;
  const uint kv_head =
      query_head / (params.query_heads / params.key_value_heads);
  const ulong kv_width = ulong(params.key_value_heads) * params.head_dim;
  const uint tok_last = (params.use_positions_buf != 0u
                             ? positions[token]
                             : (params.cache_start + token)) +
                        1u;
  const uint win_first =
      (params.sliding_window > 0u && tok_last > params.sliding_window)
          ? (tok_last - params.sliding_window)
          : 0u;
  const uint first = max(split * params.split_tokens, win_first);
  const uint last = min((split + 1u) * params.split_tokens, tok_last);
  const ulong record = ulong(logical_head) * params.split_count + split;
  if (first >= last) {
    if (lane == 0u) {
      partial_max[record] = -INFINITY;
      partial_sum[record] = 0.0f;
    }
    for (uint feature = lane; feature < params.head_dim; feature += 32u)
      partial_output[record * params.head_dim + feature] = 0.0f;
    return;
  }
  device const bfloat *q = query + ulong(token) * params.query_token_stride +
                           ulong(query_head) * params.query_head_stride;
  const float scale = rsqrt(float(params.head_dim));
  float q_reg[8];
#pragma clang loop unroll(full)
  for (uint index = 0; index < 8; ++index) {
    const uint feature = lane + index * 32u;
    q_reg[index] = feature < params.head_dim ? float(q[feature]) : 0.0f;
  }
  float running_max = -INFINITY;
  float denominator = 0.0f;
  float accumulators[8];
#pragma clang loop unroll(full)
  for (uint index = 0; index < 8; ++index)
    accumulators[index] = 0.0f;

  const uint final_page = (last + params.page_tokens - 1u) / params.page_tokens;
  const ulong head_offset = ulong(kv_head) * params.head_dim;
  for (uint page = first / params.page_tokens; page < final_page; ++page) {
    const ulong base = ulong(page_table[page]) * params.page_tokens;
    const uint p_start = page * params.page_tokens;
    const uint begin = max(first, p_start) - p_start;
    const uint end = min(last, p_start + params.page_tokens) - p_start;
    for (uint within = begin; within < end; ++within) {
      const ulong kv_offset = (base + within) * kv_width + head_offset;
      device const bfloat *k = cache_key + kv_offset;
      device const bfloat *v = cache_value + kv_offset;
      float partial = 0.0f;
#pragma clang loop unroll(full)
      for (uint index = 0; index < 8; ++index) {
        const uint feature = lane + index * 32u;
        if (feature < params.head_dim)
          partial = fma(q_reg[index], float(k[feature]), partial);
      }
      const float score = simd_sum(partial) * scale;
      if (score > running_max) {
        const float rescale =
            (running_max == -INFINITY || score == INFINITY)
                ? 0.0f
                : exp(running_max - score);
        denominator = fma(denominator, rescale, 1.0f);
        running_max = score;
#pragma clang loop unroll(full)
        for (uint index = 0; index < 8; ++index) {
          const uint feature = lane + index * 32u;
          if (feature < params.head_dim)
            accumulators[index] =
                fma(accumulators[index], rescale, float(v[feature]));
        }
      } else if (score > -INFINITY) {
        const float probability =
            (score == running_max) ? 1.0f : exp(score - running_max);
        denominator += probability;
#pragma clang loop unroll(full)
        for (uint index = 0; index < 8; ++index) {
          const uint feature = lane + index * 32u;
          if (feature < params.head_dim)
            accumulators[index] =
                fma(probability, float(v[feature]), accumulators[index]);
        }
      }
    }
  }
  if (lane == 0u) {
    partial_max[record] = running_max;
    partial_sum[record] = denominator;
  }
#pragma clang loop unroll(full)
  for (uint index = 0; index < 8; ++index) {
    const uint feature = lane + index * 32u;
    if (feature < params.head_dim)
      partial_output[record * params.head_dim + feature] = accumulators[index];
  }
}

// [MODEL:Muse-Glimmer-1.5-30B] Split-KV merge with zero-dispatch fused
// sigmoid(gate) + 2x FWHT-64 epilogue for head_dim == 128 (256 B SRAM).
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_muse_paged_attention_split_merge_fwht64(
    device const bfloat *gate [[buffer(0)]],
    device const float *partial_max [[buffer(1)]],
    device const float *partial_sum [[buffer(2)]],
    device const float *partial_output [[buffer(3)]],
    device bfloat *output [[buffer(4)]],
    constant PagedSplitAttentionParams &params [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  const uint logical_head = tg_position.y;
  const uint token = logical_head / params.query_heads;
  if (token >= params.tokens)
    return;
  const uint query_head = logical_head - token * params.query_heads;
  const ulong begin = ulong(logical_head) * params.split_count;
  float maximum = -INFINITY;
  for (uint split = 0; split < params.split_count; ++split)
    maximum = max(maximum, partial_max[begin + split]);
  float denominator = 0.0f;
  for (uint split = 0; split < params.split_count; ++split) {
    const float chunk_sum = partial_sum[begin + split];
    if (chunk_sum > 0.0f)
      denominator += chunk_sum * exp(partial_max[begin + split] - maximum);
  }
  device const bfloat *g = gate + ulong(token) * params.gate_token_stride +
                           ulong(query_head) * params.gate_head_stride;
  threadgroup bfloat tg_out[128];
  if (params.head_dim == 128u) {
#pragma clang loop unroll(full)
    for (uint index = 0; index < 4; ++index) {
      const uint feature = lane + index * 32u;
      float total = 0.0f;
      for (uint split = 0; split < params.split_count; ++split) {
        const float chunk_sum = partial_sum[begin + split];
        if (chunk_sum > 0.0f)
          total =
              fma(exp(partial_max[begin + split] - maximum),
                  partial_output[(begin + split) * 128ul + feature], total);
      }
      const float norm_o = (denominator > 0.0f) ? (total / denominator) : 0.0f;
      const float out_val =
          (params.gate_head_stride != 0u)
              ? (norm_o / (1.0f + exp(-float(g[feature]))))
              : norm_o;
      tg_out[feature] = bfloat(out_val);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device bfloat *out_row = output + ulong(logical_head) * 128ul;
    float v0 = float(tg_out[lane * 2u]);
    float v1 = float(tg_out[lane * 2u + 1u]);
    omlx_m5_fwht64_sg32(v0, v1, lane);
    *reinterpret_cast<device bfloat2 *>(out_row + lane * 2u) =
        bfloat2(bfloat(v0), bfloat(v1));
    float v2 = float(tg_out[64u + lane * 2u]);
    float v3 = float(tg_out[64u + lane * 2u + 1u]);
    omlx_m5_fwht64_sg32(v2, v3, lane);
    *reinterpret_cast<device bfloat2 *>(out_row + 64u + lane * 2u) =
        bfloat2(bfloat(v2), bfloat(v3));
  } else {
    for (uint feature = lane; feature < params.head_dim; feature += 32) {
      float total = 0.0f;
      for (uint split = 0; split < params.split_count; ++split) {
        const float chunk_sum = partial_sum[begin + split];
        if (chunk_sum > 0.0f)
          total = fma(exp(partial_max[begin + split] - maximum),
                      partial_output[(begin + split) * params.head_dim + feature],
                      total);
      }
      const float norm_o = (denominator > 0.0f) ? (total / denominator) : 0.0f;
      const float out_val = (params.gate_head_stride != 0u)
                                ? (norm_o / (1.0f + exp(-float(g[feature]))))
                                : norm_o;
      output[ulong(logical_head) * params.head_dim + feature] = bfloat(out_val);
    }
  }
}
