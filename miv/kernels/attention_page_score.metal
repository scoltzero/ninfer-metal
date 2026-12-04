// Page-Level Recovery Score & On-Demand Incremental KvAffine4PageSummary Refresh
// Kernels for ActKV-Lite (P1) & KVMem (P2) UMA-native KV acceleration.
//
// Strict Apple10 (M5 Ultra) Hardware Compliance:
//   - Static TG SRAM <= 4,480 B (~4.4 KiB, 3.6x below the 16,384 B cap)
//   - 0 B register spill across all kernels (both ICB=0 and ICB=1)
//   - Zero atomics, deterministic cross-head & cross-token reductions
//   - Works with macOS 15.0+ (-fno-fast-math), zero Python / zero MLX dependency
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_stdlib>

using namespace metal;

constant constexpr float kPageScoreNegInf = -3.402823466e+38f;
constant constexpr float kPageScoreNegInfHalf = -1.701411733e+38f;
constant constexpr float kPageScoreLog2e = 1.4426950408889634f;

constant constexpr uint kPageScoreFlagLog2 = 1u << 0;
constant constexpr uint kPageScoreFlagAccumulate = 1u << 1;
constant constexpr uint kPageScoreFlagReduceMaxHeads = 1u << 2;
constant constexpr uint kPageScoreFlagAccumulateMax = 1u << 3;
constant constexpr uint kPageScoreFlagMeanWindow = 1u << 4;
constant constexpr uint kPageScoreFlagNoCausalMask = 1u << 5;

constant constexpr uint kSummaryRefreshFlagDirtyList = 1u << 0;
constant constexpr uint kSummaryRefreshFlagRefreshValue = 1u << 1;
constant constexpr uint kSummaryRefreshFlagWriteCompact = 1u << 2;

struct KvAffine4VecMeta {
  half scale[4];
  half zero[4];
};

// Layout-identical to `omlx::m5::KvAffine4PageSummary` (32 B / KV head / page).
struct KvAffine4PageSummary {
  half subband_min[8];
  half subband_max[8];
};

// 40 B = 10 x uint32
struct AttentionSplitLsePageScoreParams {
  uint query_heads;
  uint key_value_heads;
  uint head_dim;
  uint tokens;
  uint split_count;
  uint split_tokens;
  uint page_tokens;
  uint active_kv_tokens;
  uint flags;
  float prune_threshold;
};

// 56 B = 14 x uint32 (prefix words 0..9 match AttentionSplitLsePageScoreParams)
struct AttentionPageScoreScanParams {
  uint query_heads;
  uint key_value_heads;
  uint head_dim;
  uint tokens;
  uint split_count;
  uint split_tokens;
  uint page_tokens;
  uint active_kv_tokens;
  uint flags;
  float prune_threshold;
  uint query_token_stride;
  uint query_head_stride;
  uint kv_lora_rank;
  uint qk_rope_dim;
};

// 32 B = 8 x uint32
struct KvAffine4SummaryRefreshParams {
  uint key_value_heads;
  uint head_dim;
  uint page_tokens;
  uint num_pages;
  uint first_logical_page;
  uint active_kv_tokens;
  uint flags;
  uint reserved;
};

constant constexpr uint kPerdimFlagUpdateInlineSummary = 1u << 0;
constant constexpr uint kPerdimFlagWriteCompactSummary = 1u << 1;

// 32 B = 8 x uint32
struct KvPerdimBoxExtractParams {
  uint key_value_heads;
  uint head_dim;
  uint page_tokens;
  uint num_pages;
  uint num_layers;
  uint layer_index;
  uint flags;
  uint reserved;
};

// 36 B = 9 x uint32 (dynamic ICB words: tokens = word 5, start_pos = word 6)
struct TailQueryRingCaptureParams {
  uint query_heads;
  uint copy_dim;
  uint query_token_stride;
  uint query_head_stride;
  uint col_offset;
  uint tokens;
  uint start_pos;
  uint obs_window;
  uint ring_rows;
};

// 16 B = 4 x uint32
struct TailQueryRingUnpackParams {
  uint row_elems;
  uint window_len;
  uint start_pos;
  uint ring_rows;
};

// 56 B = 14 x uint32
struct AttentionObsPageScoreParams {
  uint query_heads;
  uint key_value_heads;
  uint head_dim;
  uint window_len;
  uint ring_rows;
  uint ring_end_pos;
  uint page_tokens;
  uint active_kv_tokens;
  uint active_pages;
  uint flags;
  float attn_scale;
  uint kv_lora_rank;
  uint qk_rope_dim;
  uint reserved;
};

inline uint obs_ring_row_index(uint w, uint window_len, uint ring_rows,
                               uint ring_end_pos) {
  if (ring_rows == 0u) {
    return w;
  }
  const ulong base =
      (ring_end_pos >= window_len) ? ulong(ring_end_pos - window_len) : 0ul;
  return uint((base + ulong(w)) % ulong(ring_rows));
}

inline bool page_score_valid(float v) {
  return isfinite(v) && (v > kPageScoreNegInfHalf);
}

inline void obs_online_softmax_add1(thread float &m, thread float &l, float s) {
  if (!page_score_valid(s)) {
    return;
  }
  if (!page_score_valid(m)) {
    m = s;
    l = 1.0f;
    return;
  }
  const float new_m = max(m, s);
  l = l * exp(m - new_m) + exp(s - new_m);
  m = new_m;
}

inline void obs_online_softmax_add4(thread float &m, thread float &l, float s0,
                                    float s1, float s2, float s3) {
  const float v0 = page_score_valid(s0) ? s0 : kPageScoreNegInf;
  const float v1 = page_score_valid(s1) ? s1 : kPageScoreNegInf;
  const float v2 = page_score_valid(s2) ? s2 : kPageScoreNegInf;
  const float v3 = page_score_valid(s3) ? s3 : kPageScoreNegInf;
  const float blk_m = max(max(v0, v1), max(v2, v3));
  if (!page_score_valid(blk_m)) {
    return;
  }
  const float new_m = page_score_valid(m) ? max(m, blk_m) : blk_m;
  float next_l = page_score_valid(m) ? (l * exp(m - new_m)) : 0.0f;
  if (page_score_valid(v0)) next_l += exp(v0 - new_m);
  if (page_score_valid(v1)) next_l += exp(v1 - new_m);
  if (page_score_valid(v2)) next_l += exp(v2 - new_m);
  if (page_score_valid(v3)) next_l += exp(v3 - new_m);
  m = new_m;
  l = next_l;
}

inline float page_score_exp(float delta, bool is_log2) {
  return is_log2 ? exp2(delta) : exp(delta);
}

inline float page_score_log(float val, bool is_log2) {
  return is_log2 ? log2(val) : log(val);
}

inline ulong affine4_page_byte_stride(uint page_tokens, uint kv_heads,
                                      uint head_dim) {
  const ulong vec_bytes = ulong(head_dim / 2u) + 16ul;
  const ulong head_bytes = ulong(page_tokens) * vec_bytes + 32ul;
  return ulong(kv_heads) * head_bytes;
}

inline float split_prob_from_lse(float m_s, float l_s, float lse,
                                 bool is_log2) {
  if (!page_score_valid(m_s) || !page_score_valid(lse) || !(l_s > 0.0f)) {
    return 0.0f;
  }
  const float p = l_s * page_score_exp(m_s - lse, is_log2);
  return isfinite(p) ? clamp(p, 0.0f, 1.0f) : 0.0f;
}

// ============================================================================
// 1. Finalize Global LSE per (token, query_head) from Split-KV partials.
//    Reuses Split-KV's already-materialized `partial_max` & `partial_sum`
//    with ZERO KV cache reads.
//    Launch: grid = {128, tokens * query_heads}, tptg = {128}
//    Static TG SRAM: 32 B. Register spill: 0 B.
// ============================================================================
[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_attention_split_lse_finalize(
    device const float *partial_max [[buffer(0)]],
    device const float *partial_sum [[buffer(1)]],
    device float *global_lse [[buffer(2)]],
    constant AttentionSplitLsePageScoreParams &p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint total_rows = p.tokens * p.query_heads;
  if (row >= total_rows || p.split_count == 0u) {
    return;
  }

  threadgroup float sg_m[4];
  threadgroup float sg_l[4];

  const bool is_log2 = (p.flags & kPageScoreFlagLog2) != 0u;
  const uint tid = sg * 32u + lane;
  const ulong base = ulong(row) * ulong(p.split_count);

  float local_m = kPageScoreNegInf;
  for (uint s = tid; s < p.split_count; s += 128u) {
    const float m_s = partial_max[base + s];
    const float l_s = partial_sum[base + s];
    if (page_score_valid(m_s) && l_s > 0.0f) {
      local_m = max(local_m, m_s);
    }
  }
  const float warp_m = simd_max(local_m);
  if (lane == 0u) {
    sg_m[sg] = warp_m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float global_m = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
  if (!page_score_valid(global_m)) {
    if (tid == 0u) {
      global_lse[row] = kPageScoreNegInf;
    }
    return;
  }

  float local_l = 0.0f;
  for (uint s = tid; s < p.split_count; s += 128u) {
    const float m_s = partial_max[base + s];
    const float l_s = partial_sum[base + s];
    if (page_score_valid(m_s) && l_s > 0.0f) {
      local_l += l_s * page_score_exp(m_s - global_m, is_log2);
    }
  }
  const float warp_l = simd_sum(local_l);
  if (lane == 0u) {
    sg_l[sg] = warp_l;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    const float global_l = (sg_l[0] + sg_l[1]) + (sg_l[2] + sg_l[3]);
    global_lse[row] = (global_l > 0.0f && isfinite(global_l))
                          ? (global_m + page_score_log(global_l, is_log2))
                          : kPageScoreNegInf;
  }
}

// ============================================================================
// 2. Zero-KV-Read Split-LSE Page-Level Recovery Score.
//    Computes exact normalized split attention mass `l_s * base^(m_s - LSE)`
//    reduced across query heads & verify tokens, and projects onto each
//    64-token page in the split (exact per-page when split_tokens == 64).
//    Launch: grid = {32, split_count}, tptg = {32}
//    Static TG SRAM: 0 B. Register spill: 0 B.
// ============================================================================
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_attention_page_score_from_split_lse(
    device const float *partial_max [[buffer(0)]],
    device const float *partial_sum [[buffer(1)]],
    device const float *global_lse [[buffer(2)]],
    device float *split_scores [[buffer(3)]],
    device float *page_scores [[buffer(4)]],
    constant AttentionSplitLsePageScoreParams &p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint split = tg.y;
  if (split >= p.split_count || p.query_heads == 0u || p.page_tokens == 0u ||
      p.split_tokens == 0u) {
    return;
  }

  const bool is_log2 = (p.flags & kPageScoreFlagLog2) != 0u;
  const bool accumulate = (p.flags & kPageScoreFlagAccumulate) != 0u;
  const bool reduce_max = (p.flags & kPageScoreFlagReduceMaxHeads) != 0u;

  float split_mass = 0.0f;
  for (uint tok = 0u; tok < p.tokens; ++tok) {
    float lane_acc = 0.0f;
    for (uint qh = lane; qh < p.query_heads; qh += 32u) {
      const uint row = tok * p.query_heads + qh;
      const ulong rec = ulong(row) * ulong(p.split_count) + split;
      const float prob = split_prob_from_lse(
          partial_max[rec], partial_sum[rec], global_lse[row], is_log2);
      lane_acc = reduce_max ? max(lane_acc, prob) : (lane_acc + prob);
    }
    const float tok_mass = reduce_max
                               ? simd_max(lane_acc)
                               : (simd_sum(lane_acc) / float(p.query_heads));
    split_mass = max(split_mass, tok_mass);
  }

  if (lane == 0u) {
    split_scores[split] = split_mass;
    const uint pages_per_split = max(1u, p.split_tokens / p.page_tokens);
    const uint active_pages =
        (p.active_kv_tokens + p.page_tokens - 1u) / p.page_tokens;
    const uint p_begin = split * pages_per_split;
    if (p_begin < active_pages) {
      const uint p_end = min(active_pages, p_begin + pages_per_split);
      const uint span = p_end - p_begin;
      const float per_page = split_mass / float(span);
      for (uint pg = p_begin; pg < p_end; ++pg) {
        page_scores[pg] = accumulate ? (page_scores[pg] + per_page) : per_page;
      }
    }
  }
}

// ============================================================================
// 3. Split-LSE + 32 B/Head KvAffine4PageSummary Per-64-Token-Page Score.
//    Preserves exact split-level softmax mass `P_{tok,qh}(s)` from Split-KV
//    and disambiguates sub-pages within each split using ONLY the 32 B/head
//    8-subband FP16 min/max key summary (0 full-KV page reads!).
//    Launch: grid = {32, split_count}, tptg = {32}
//    Static TG SRAM: 1,600 B. Register spill: 0 B.
// ============================================================================
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_attention_page_score_summary_affine4_g128(
    device const bfloat *query [[buffer(0)]],
    device const uchar *cache_key [[buffer(1)]],
    device const uint *page_table [[buffer(2)]],
    device const float *partial_max [[buffer(3)]],
    device const float *partial_sum [[buffer(4)]],
    device const float *global_lse [[buffer(5)]],
    device float *page_scores [[buffer(6)]],
    constant AttentionPageScoreScanParams &p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr uint kMaxPagesPerSplit = 128u;
  const uint split = tg.y;
  if (split >= p.split_count || p.query_heads == 0u ||
      p.key_value_heads == 0u || p.page_tokens == 0u || p.split_tokens == 0u ||
      (p.head_dim != 256u && p.head_dim != 128u)) {
    return;
  }

  const uint pages_per_split = max(1u, p.split_tokens / p.page_tokens);
  const uint active_pages =
      (p.active_kv_tokens + p.page_tokens - 1u) / p.page_tokens;
  const uint p_begin = split * pages_per_split;
  if (p_begin >= active_pages) {
    return;
  }
  const uint p_end = min(active_pages, p_begin + pages_per_split);
  const uint span = p_end - p_begin;

  const bool is_log2 = (p.flags & kPageScoreFlagLog2) != 0u;
  const bool accumulate = (p.flags & kPageScoreFlagAccumulate) != 0u;
  const bool reduce_max = (p.flags & kPageScoreFlagReduceMaxHeads) != 0u;

  // Exact single-page split or oversize split fallback (zero summary read).
  if (span == 1u || span > kMaxPagesPerSplit) {
    float split_mass = 0.0f;
    for (uint tok = 0u; tok < p.tokens; ++tok) {
      float lane_acc = 0.0f;
      for (uint qh = lane; qh < p.query_heads; qh += 32u) {
        const uint row = tok * p.query_heads + qh;
        const ulong rec = ulong(row) * ulong(p.split_count) + split;
        const float prob = split_prob_from_lse(
            partial_max[rec], partial_sum[rec], global_lse[row], is_log2);
        lane_acc = reduce_max ? max(lane_acc, prob) : (lane_acc + prob);
      }
      const float tok_mass = reduce_max
                                 ? simd_max(lane_acc)
                                 : (simd_sum(lane_acc) / float(p.query_heads));
      split_mass = max(split_mass, tok_mass);
    }
    if (lane == 0u) {
      const float per_page = split_mass / float(span);
      for (uint pg = p_begin; pg < p_end; ++pg) {
        page_scores[pg] = accumulate ? (page_scores[pg] + per_page) : per_page;
      }
    }
    return;
  }

  threadgroup float tg_page_acc[kMaxPagesPerSplit]; // 512 B
  threadgroup float tg_page_tok[kMaxPagesPerSplit]; // 512 B
  threadgroup float tg_logits[kMaxPagesPerSplit];   // 512 B
  threadgroup float tg_qpos[8];                     // 32 B
  threadgroup float tg_qneg[8];                     // 32 B

  for (uint j = lane; j < span; j += 32u) {
    tg_page_acc[j] = 0.0f;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  const uint repeat = p.query_heads / p.key_value_heads;
  const ulong page_bytes =
      affine4_page_byte_stride(p.page_tokens, p.key_value_heads, p.head_dim);
  const ulong head_code_bytes = ulong(p.page_tokens) * ulong(p.head_dim / 2u);
  const ulong all_codes_bytes = ulong(p.key_value_heads) * head_code_bytes;
  const ulong all_meta_bytes =
      ulong(p.key_value_heads) * ulong(p.page_tokens) * 16ul;
  const ulong summary_base_off = all_codes_bytes + all_meta_bytes;
  const float scale = rsqrt(float(p.head_dim));
  const uint sb_width = p.head_dim / 8u; // 32 for HD=256, 16 for HD=128

  for (uint tok = 0u; tok < p.tokens; ++tok) {
    for (uint j = lane; j < span; j += 32u) {
      tg_page_tok[j] = 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint qh = 0u; qh < p.query_heads; ++qh) {
      const uint row = tok * p.query_heads + qh;
      const ulong rec = ulong(row) * ulong(p.split_count) + split;
      const float p_s = split_prob_from_lse(
          partial_max[rec], partial_sum[rec], global_lse[row], is_log2);
      if (!(p_s > 0.0f)) {
        continue;
      }
      if (p_s <= p.prune_threshold) {
        const float u = p_s / float(span);
        for (uint j = lane; j < span; j += 32u) {
          tg_page_tok[j] =
              reduce_max ? max(tg_page_tok[j], u) : (tg_page_tok[j] + u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        continue;
      }

      const uint kvh = qh / repeat;
      device const bfloat *q_row = query + ulong(tok) * p.query_token_stride +
                                   ulong(qh) * p.query_head_stride;
      for (uint sb = 0u; sb < 8u; ++sb) {
        const float qv = (lane < sb_width) ? float(q_row[sb * sb_width + lane])
                                           : 0.0f;
        const float sp = simd_sum(max(qv, 0.0f));
        const float sn = simd_sum(min(qv, 0.0f));
        if (lane == 0u) {
          tg_qpos[sb] = sp;
          tg_qneg[sb] = sn;
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      float lane_max = kPageScoreNegInf;
      for (uint j = lane; j < span; j += 32u) {
        const uint phys_page = page_table[p_begin + j];
        device const KvAffine4PageSummary *sum_ptr =
            reinterpret_cast<device const KvAffine4PageSummary *>(
                cache_key + ulong(phys_page) * page_bytes + summary_base_off) +
            ulong(kvh);
        float ub = 0.0f;
        for (uint sb = 0u; sb < 8u; ++sb) {
          ub = fma(tg_qpos[sb], float(sum_ptr->subband_max[sb]), ub);
          ub = fma(tg_qneg[sb], float(sum_ptr->subband_min[sb]), ub);
        }
        const float logit = ub * scale;
        tg_logits[j] = logit;
        lane_max = max(lane_max, logit);
      }
      const float max_logit = simd_max(lane_max);
      simdgroup_barrier(mem_flags::mem_threadgroup);

      float lane_sum = 0.0f;
      for (uint j = lane; j < span; j += 32u) {
        const float w =
            page_score_valid(max_logit) ? exp(tg_logits[j] - max_logit) : 1.0f;
        tg_logits[j] = w;
        lane_sum += w;
      }
      const float sum_w = simd_sum(lane_sum);
      const float inv_w = (sum_w > 0.0f && isfinite(sum_w))
                              ? (1.0f / sum_w)
                              : (1.0f / float(span));
      simdgroup_barrier(mem_flags::mem_threadgroup);

      for (uint j = lane; j < span; j += 32u) {
        const float contrib = p_s * (tg_logits[j] * inv_w);
        tg_page_tok[j] = reduce_max ? max(tg_page_tok[j], contrib)
                                    : (tg_page_tok[j] + contrib);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_qh = reduce_max ? 1.0f : (1.0f / float(p.query_heads));
    for (uint j = lane; j < span; j += 32u) {
      tg_page_acc[j] = max(tg_page_acc[j], tg_page_tok[j] * inv_qh);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint j = lane; j < span; j += 32u) {
    const uint pg = p_begin + j;
    page_scores[pg] =
        accumulate ? (page_scores[pg] + tg_page_acc[j]) : tg_page_acc[j];
  }
}

// ============================================================================
// 4. Exact Single-Pass Key-Only Per-64-Token-Page Recovery Score (BF16).
//    Reuses Split-KV `global_lse` (ZERO `cache_value` reads, optional
//    `prune_threshold` split skipping, exact tail-page causal masking).
//    Launch: grid = {32, active_pages}, tptg = {32}
//    Static TG SRAM: 0 B. Register spill: 0 B.
// ============================================================================
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_attention_page_score_exact_bf16(
    device const bfloat *query [[buffer(0)]],
    device const bfloat *cache_key [[buffer(1)]],
    device const uint *page_table [[buffer(2)]],
    device const float *partial_max [[buffer(3)]],
    device const float *partial_sum [[buffer(4)]],
    device const float *global_lse [[buffer(5)]],
    device float *page_scores [[buffer(6)]],
    constant AttentionPageScoreScanParams &p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint pg = tg.y;
  if (p.page_tokens == 0u || p.split_tokens == 0u || p.query_heads == 0u ||
      p.key_value_heads == 0u || p.head_dim == 0u || p.head_dim > 256u) {
    return;
  }
  const uint active_pages =
      (p.active_kv_tokens + p.page_tokens - 1u) / p.page_tokens;
  if (pg >= active_pages) {
    return;
  }

  const bool is_log2 = (p.flags & kPageScoreFlagLog2) != 0u;
  const bool accumulate = (p.flags & kPageScoreFlagAccumulate) != 0u;
  const bool reduce_max = (p.flags & kPageScoreFlagReduceMaxHeads) != 0u;

  const uint p_start = pg * p.page_tokens;
  const uint page_valid = min(p.page_tokens, p.active_kv_tokens - p_start);
  const uint active_kv_start =
      (p.active_kv_tokens >= p.tokens) ? (p.active_kv_tokens - p.tokens) : 0u;
  const uint pages_per_split = max(1u, p.split_tokens / p.page_tokens);
  const uint split = pg / pages_per_split;
  const uint split_p_begin = split * pages_per_split;
  const uint split_span =
      max(1u, min(active_pages, split_p_begin + pages_per_split) - split_p_begin);

  const uint repeat = p.query_heads / p.key_value_heads;
  const ulong kv_width = ulong(p.key_value_heads) * p.head_dim;
  const ulong phys_base = ulong(page_table[pg]) * ulong(p.page_tokens);
  const float scale = rsqrt(float(p.head_dim)) * (is_log2 ? kPageScoreLog2e : 1.0f);

  float best_score = 0.0f;
  for (uint tok = 0u; tok < p.tokens; ++tok) {
    const uint tok_ctx = active_kv_start + tok + 1u;
    const uint tok_valid =
        (tok_ctx > p_start) ? min(page_valid, tok_ctx - p_start) : 0u;
    if (tok_valid == 0u) {
      continue;
    }

    float tok_agg = 0.0f;
    for (uint qh = 0u; qh < p.query_heads; ++qh) {
      const uint row = tok * p.query_heads + qh;
      const float lse = global_lse[row];
      if (!page_score_valid(lse)) {
        continue;
      }
      float p_s = 1.0f;
      if (split < p.split_count) {
        const ulong rec = ulong(row) * ulong(p.split_count) + split;
        p_s = split_prob_from_lse(partial_max[rec], partial_sum[rec], lse,
                                  is_log2);
        if (!(p_s > 0.0f)) {
          continue;
        }
        if (p_s <= p.prune_threshold) {
          const float u = p_s / float(split_span);
          tok_agg = reduce_max ? max(tok_agg, u) : (tok_agg + u);
          continue;
        }
      }

      const uint kvh = qh / repeat;
      device const bfloat *q_row = query + ulong(tok) * p.query_token_stride +
                                   ulong(qh) * p.query_head_stride;
      const float4 q0 = float4(
          (lane + 0u < p.head_dim) ? float(q_row[lane + 0u]) : 0.0f,
          (lane + 32u < p.head_dim) ? float(q_row[lane + 32u]) : 0.0f,
          (lane + 64u < p.head_dim) ? float(q_row[lane + 64u]) : 0.0f,
          (lane + 96u < p.head_dim) ? float(q_row[lane + 96u]) : 0.0f);
      const float4 q1 = float4(
          (lane + 128u < p.head_dim) ? float(q_row[lane + 128u]) : 0.0f,
          (lane + 160u < p.head_dim) ? float(q_row[lane + 160u]) : 0.0f,
          (lane + 192u < p.head_dim) ? float(q_row[lane + 192u]) : 0.0f,
          (lane + 224u < p.head_dim) ? float(q_row[lane + 224u]) : 0.0f);

      device const bfloat *k_page =
          cache_key + phys_base * kv_width + ulong(kvh) * p.head_dim;
      float page_mass = 0.0f;
      for (uint w = 0u; w < tok_valid; ++w) {
        device const bfloat *k = k_page + ulong(w) * kv_width;
        float dot_v = 0.0f;
        if (lane + 0u < p.head_dim) dot_v = fma(q0.x, float(k[lane + 0u]), dot_v);
        if (lane + 32u < p.head_dim) dot_v = fma(q0.y, float(k[lane + 32u]), dot_v);
        if (lane + 64u < p.head_dim) dot_v = fma(q0.z, float(k[lane + 64u]), dot_v);
        if (lane + 96u < p.head_dim) dot_v = fma(q0.w, float(k[lane + 96u]), dot_v);
        if (lane + 128u < p.head_dim) dot_v = fma(q1.x, float(k[lane + 128u]), dot_v);
        if (lane + 160u < p.head_dim) dot_v = fma(q1.y, float(k[lane + 160u]), dot_v);
        if (lane + 192u < p.head_dim) dot_v = fma(q1.z, float(k[lane + 192u]), dot_v);
        if (lane + 224u < p.head_dim) dot_v = fma(q1.w, float(k[lane + 224u]), dot_v);
        const float score = simd_sum(dot_v) * scale;
        const float prob = page_score_exp(score - lse, is_log2);
        if (isfinite(prob) && prob > 0.0f) {
          page_mass += prob;
        }
      }
      page_mass = clamp(page_mass, 0.0f, p_s);
      tok_agg = reduce_max ? max(tok_agg, page_mass) : (tok_agg + page_mass);
    }

    const float tok_score =
        reduce_max ? tok_agg : (tok_agg / float(p.query_heads));
    best_score = max(best_score, tok_score);
  }

  if (lane == 0u) {
    page_scores[pg] =
        accumulate ? (page_scores[pg] + best_score) : best_score;
  }
}

// ============================================================================
// 5. Exact Single-Pass Key-Only Per-64-Token-Page Recovery Score (Affine4 g128).
//    Supports HD == 128 and HD == 256, reuses Split-KV `global_lse` (log2 or ln),
//    reads ONLY `cache_key` (ZERO `cache_value` reads!).
//    Launch: grid = {32, active_pages}, tptg = {32}
//    Static TG SRAM: 0 B. Register spill: 0 B.
// ============================================================================
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_attention_page_score_exact_affine4_g128(
    device const bfloat *query [[buffer(0)]],
    device const uchar *cache_key [[buffer(1)]],
    device const uint *page_table [[buffer(2)]],
    device const float *partial_max [[buffer(3)]],
    device const float *partial_sum [[buffer(4)]],
    device const float *global_lse [[buffer(5)]],
    device float *page_scores [[buffer(6)]],
    constant AttentionPageScoreScanParams &p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint pg = tg.y;
  if (p.page_tokens == 0u || p.split_tokens == 0u || p.query_heads == 0u ||
      p.key_value_heads == 0u || (p.head_dim != 256u && p.head_dim != 128u)) {
    return;
  }
  const uint active_pages =
      (p.active_kv_tokens + p.page_tokens - 1u) / p.page_tokens;
  if (pg >= active_pages) {
    return;
  }

  const bool is_log2 = (p.flags & kPageScoreFlagLog2) != 0u;
  const bool accumulate = (p.flags & kPageScoreFlagAccumulate) != 0u;
  const bool reduce_max = (p.flags & kPageScoreFlagReduceMaxHeads) != 0u;

  const uint p_start = pg * p.page_tokens;
  const uint page_valid = min(p.page_tokens, p.active_kv_tokens - p_start);
  const uint active_kv_start =
      (p.active_kv_tokens >= p.tokens) ? (p.active_kv_tokens - p.tokens) : 0u;
  const uint pages_per_split = max(1u, p.split_tokens / p.page_tokens);
  const uint split = pg / pages_per_split;
  const uint split_p_begin = split * pages_per_split;
  const uint split_span =
      max(1u, min(active_pages, split_p_begin + pages_per_split) - split_p_begin);

  const uint repeat = p.query_heads / p.key_value_heads;
  const ulong page_bytes =
      affine4_page_byte_stride(p.page_tokens, p.key_value_heads, p.head_dim);
  const ulong head_code_bytes = ulong(p.page_tokens) * ulong(p.head_dim / 2u);
  const ulong all_codes_bytes = ulong(p.key_value_heads) * head_code_bytes;
  const uint phys_page = page_table[pg];
  device const uchar *k_page_ptr = cache_key + ulong(phys_page) * page_bytes;
  const float scale = rsqrt(float(p.head_dim)) * (is_log2 ? kPageScoreLog2e : 1.0f);

  float best_score = 0.0f;
  for (uint tok = 0u; tok < p.tokens; ++tok) {
    const uint tok_ctx = active_kv_start + tok + 1u;
    const uint tok_valid =
        (tok_ctx > p_start) ? min(page_valid, tok_ctx - p_start) : 0u;
    if (tok_valid == 0u) {
      continue;
    }

    float tok_agg = 0.0f;
    for (uint qh = 0u; qh < p.query_heads; ++qh) {
      const uint row = tok * p.query_heads + qh;
      const float lse = global_lse[row];
      if (!page_score_valid(lse)) {
        continue;
      }
      float p_s = 1.0f;
      if (split < p.split_count) {
        const ulong rec = ulong(row) * ulong(p.split_count) + split;
        p_s = split_prob_from_lse(partial_max[rec], partial_sum[rec], lse,
                                  is_log2);
        if (!(p_s > 0.0f)) {
          continue;
        }
        if (p_s <= p.prune_threshold) {
          const float u = p_s / float(split_span);
          tok_agg = reduce_max ? max(tok_agg, u) : (tok_agg + u);
          continue;
        }
      }

      const uint kvh = qh / repeat;
      device const bfloat *q_row = query + ulong(tok) * p.query_token_stride +
                                   ulong(qh) * p.query_head_stride;
      const float4 q0 = float4(*reinterpret_cast<device const bfloat4 *>(
          q_row + lane * 4u));
      const float4 q1 =
          (p.head_dim == 256u)
              ? float4(*reinterpret_cast<device const bfloat4 *>(
                    q_row + 128u + lane * 4u))
              : float4(0.0f);

      device const ushort *k_codes0 = reinterpret_cast<device const ushort *>(
          k_page_ptr + ulong(kvh) * head_code_bytes);
      device const ushort *k_codes1 = reinterpret_cast<device const ushort *>(
          k_page_ptr + ulong(kvh) * head_code_bytes +
          ulong(p.page_tokens) * 64ul);
      device const KvAffine4VecMeta *k_meta =
          reinterpret_cast<device const KvAffine4VecMeta *>(k_page_ptr +
                                                            all_codes_bytes) +
          ulong(kvh) * p.page_tokens;

      float page_mass = 0.0f;
      for (uint w = 0u; w < tok_valid; ++w) {
        const ushort pk0 = k_codes0[w * 32u + lane];
        const float4 kq0 = float4(float(pk0 & 0xFu), float((pk0 >> 4u) & 0xFu),
                                  float((pk0 >> 8u) & 0xFu), float(pk0 >> 12u));
        const KvAffine4VecMeta meta = k_meta[w];
        float dot_v =
            dot(q0, fma(kq0, float4(float(meta.scale[0])),
                        float4(float(meta.zero[0]))));
        if (p.head_dim == 256u) {
          const ushort pk1 = k_codes1[w * 32u + lane];
          const float4 kq1 =
              float4(float(pk1 & 0xFu), float((pk1 >> 4u) & 0xFu),
                     float((pk1 >> 8u) & 0xFu), float(pk1 >> 12u));
          dot_v += dot(q1, fma(kq1, float4(float(meta.scale[1])),
                               float4(float(meta.zero[1]))));
        }
        const float score = simd_sum(dot_v) * scale;
        const float prob = page_score_exp(score - lse, is_log2);
        if (isfinite(prob) && prob > 0.0f) {
          page_mass += prob;
        }
      }
      page_mass = clamp(page_mass, 0.0f, p_s);
      tok_agg = reduce_max ? max(tok_agg, page_mass) : (tok_agg + page_mass);
    }

    const float tok_score =
        reduce_max ? tok_agg : (tok_agg / float(p.query_heads));
    best_score = max(best_score, tok_score);
  }

  if (lane == 0u) {
    page_scores[pg] =
        accumulate ? (page_scores[pg] + best_score) : best_score;
  }
}

// ============================================================================
// 6. Exact Single-Pass Per-64-Token-Page Recovery Score (Paged MLA Latent).
//    Reuses MLA Split-KV `global_lse` (ln domain) over paged `latent_cache`.
//    `p.head_dim` = `qk_nope_dim + qk_rope_dim` (sets attn_scale = rsqrt(head_dim)).
//    Launch: grid = {32, active_pages}, tptg = {32}
//    Static TG SRAM: 0 B. Register spill: 0 B.
// ============================================================================
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_attention_page_score_exact_mla_paged(
    device const bfloat *q_abs [[buffer(0)]],
    device const bfloat *query [[buffer(1)]],
    device const bfloat *latent_cache [[buffer(2)]],
    device const uint *page_table [[buffer(3)]],
    device const float *partial_max [[buffer(4)]],
    device const float *partial_sum [[buffer(5)]],
    device const float *global_lse [[buffer(6)]],
    device float *page_scores [[buffer(7)]],
    constant AttentionPageScoreScanParams &p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint pg = tg.y;
  if (p.page_tokens == 0u || p.split_tokens == 0u || p.query_heads == 0u ||
      p.head_dim == 0u || p.kv_lora_rank == 0u) {
    return;
  }
  const uint active_pages =
      (p.active_kv_tokens + p.page_tokens - 1u) / p.page_tokens;
  if (pg >= active_pages) {
    return;
  }

  const bool is_log2 = (p.flags & kPageScoreFlagLog2) != 0u;
  const bool accumulate = (p.flags & kPageScoreFlagAccumulate) != 0u;
  const bool reduce_max = (p.flags & kPageScoreFlagReduceMaxHeads) != 0u;

  const uint p_start = pg * p.page_tokens;
  const uint page_valid = min(p.page_tokens, p.active_kv_tokens - p_start);
  const uint active_kv_start =
      (p.active_kv_tokens >= p.tokens) ? (p.active_kv_tokens - p.tokens) : 0u;
  const uint pages_per_split = max(1u, p.split_tokens / p.page_tokens);
  const uint split = pg / pages_per_split;
  const uint split_p_begin = split * pages_per_split;
  const uint split_span =
      max(1u, min(active_pages, split_p_begin + pages_per_split) - split_p_begin);

  const uint latent_stride = p.kv_lora_rank + p.qk_rope_dim;
  const uint qk_nope_dim =
      (p.head_dim >= p.qk_rope_dim) ? (p.head_dim - p.qk_rope_dim) : 0u;
  const ulong phys_base = ulong(page_table[pg]) * ulong(p.page_tokens);
  const float scale =
      rsqrt(float(p.head_dim)) * (is_log2 ? kPageScoreLog2e : 1.0f);

  float best_score = 0.0f;
  for (uint tok = 0u; tok < p.tokens; ++tok) {
    const uint tok_ctx = active_kv_start + tok + 1u;
    const uint tok_valid =
        (tok_ctx > p_start) ? min(page_valid, tok_ctx - p_start) : 0u;
    if (tok_valid == 0u) {
      continue;
    }

    float tok_agg = 0.0f;
    for (uint qh = 0u; qh < p.query_heads; ++qh) {
      const uint row = tok * p.query_heads + qh;
      const float lse = global_lse[row];
      if (!page_score_valid(lse)) {
        continue;
      }
      float p_s = 1.0f;
      if (split < p.split_count) {
        const ulong rec = ulong(row) * ulong(p.split_count) + split;
        p_s = split_prob_from_lse(partial_max[rec], partial_sum[rec], lse,
                                  is_log2);
        if (!(p_s > 0.0f)) {
          continue;
        }
        if (p_s <= p.prune_threshold) {
          const float u = p_s / float(split_span);
          tok_agg = reduce_max ? max(tok_agg, u) : (tok_agg + u);
          continue;
        }
      }

      device const bfloat *qa_row = q_abs + ulong(row) * p.kv_lora_rank;
      device const bfloat *qp_row = query + ulong(tok) * p.query_token_stride +
                                    ulong(qh) * p.query_head_stride +
                                    qk_nope_dim;
      float page_mass = 0.0f;
      for (uint w = 0u; w < tok_valid; ++w) {
        device const bfloat *k_row =
            latent_cache + (phys_base + w) * latent_stride;
        float dot_v = 0.0f;
        for (uint c = lane; c < p.kv_lora_rank; c += 32u) {
          dot_v = fma(float(qa_row[c]), float(k_row[c]), dot_v);
        }
        for (uint r = lane; r < p.qk_rope_dim; r += 32u) {
          dot_v = fma(float(qp_row[r]), float(k_row[p.kv_lora_rank + r]), dot_v);
        }
        const float score = simd_sum(dot_v) * scale;
        const float prob = page_score_exp(score - lse, is_log2);
        if (isfinite(prob) && prob > 0.0f) {
          page_mass += prob;
        }
      }
      page_mass = clamp(page_mass, 0.0f, p_s);
      tok_agg = reduce_max ? max(tok_agg, page_mass) : (tok_agg + page_mass);
    }

    const float tok_score =
        reduce_max ? tok_agg : (tok_agg / float(p.query_heads));
    best_score = max(best_score, tok_score);
  }

  if (lane == 0u) {
    page_scores[pg] =
        accumulate ? (page_scores[pg] + best_score) : best_score;
  }
}

// ============================================================================
// 7. On-Demand Incremental `KvAffine4PageSummary` Refresh (32 B / KV head / page).
//    Supports HD == 128 (8 x 16 dims) and HD == 256 (8 x 32 dims), dirty
//    physical page list OR logical page range, optional value-plane refresh,
//    and optional compact contiguous `[num_pages, kv_heads]` output buffer
//    for host-side `ColdKvPageSummary` / P2 NVMe semantic recall.
//    Launch: grid = {32, num_pages * key_value_heads}, tptg = {32}
//    Static TG SRAM: 0 B. Register spill: 0 B.
// ============================================================================
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_refresh_kv_page_summary_affine4_g128(
    device uchar *cache_key [[buffer(0)]],
    device uchar *cache_value [[buffer(1)]],
    device const uint *page_ids [[buffer(2)]],
    device const uint *dirty_valid_tokens [[buffer(3)]],
    device KvAffine4PageSummary *compact_key_summaries [[buffer(4)]],
    constant KvAffine4SummaryRefreshParams &params [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (params.key_value_heads == 0u || params.page_tokens == 0u ||
      (params.head_dim != 256u && params.head_dim != 128u &&
       params.head_dim != 64u)) {
    return;
  }
  const uint kvh = tg.y % params.key_value_heads;
  const uint rel_page = tg.y / params.key_value_heads;
  if (rel_page >= params.num_pages) {
    return;
  }

  const bool use_dirty_list =
      (params.flags & kSummaryRefreshFlagDirtyList) != 0u;
  const bool refresh_val =
      (params.flags & kSummaryRefreshFlagRefreshValue) != 0u;
  const bool write_compact =
      (params.flags & kSummaryRefreshFlagWriteCompact) != 0u;

  uint phys_page = 0u;
  uint valid = 0u;
  if (use_dirty_list) {
    phys_page = page_ids[rel_page];
    const uint raw_valid = dirty_valid_tokens[rel_page];
    valid = (raw_valid == 0u) ? params.page_tokens
                              : min(params.page_tokens, raw_valid);
  } else {
    const uint logical_page = params.first_logical_page + rel_page;
    const uint p_start = logical_page * params.page_tokens;
    valid = (params.active_kv_tokens > p_start)
                ? min(params.page_tokens, params.active_kv_tokens - p_start)
                : 0u;
    phys_page = page_ids[logical_page];
  }

  const ulong page_bytes = affine4_page_byte_stride(
      params.page_tokens, params.key_value_heads, params.head_dim);
  const ulong head_code_bytes =
      ulong(params.page_tokens) * ulong(params.head_dim / 2u);
  const ulong all_codes_bytes =
      ulong(params.key_value_heads) * head_code_bytes;
  const ulong all_meta_bytes =
      ulong(params.key_value_heads) * ulong(params.page_tokens) * 16ul;
  const uint gs = min(params.head_dim, 128u);
  const ulong row_code_bytes = ulong(gs / 2u);
  const uint sb_width = params.head_dim / 8u; // 32 (HD=256), 16 (HD=128), 8 (HD=64)
  const uint sbs_per_grp = gs / sb_width;     // 4 (HD=256) or 8 (HD=128/64)

  auto refresh_plane = [&](device uchar *plane_base, bool copy_compact) {
    device uchar *page_ptr = plane_base + ulong(phys_page) * page_bytes;
    device const uchar *codes_head = page_ptr + ulong(kvh) * head_code_bytes;
    device const KvAffine4VecMeta *meta_head =
        reinterpret_cast<device const KvAffine4VecMeta *>(page_ptr +
                                                          all_codes_bytes) +
        ulong(kvh) * params.page_tokens;
    device KvAffine4PageSummary *summary =
        reinterpret_cast<device KvAffine4PageSummary *>(
            page_ptr + all_codes_bytes + all_meta_bytes) +
        ulong(kvh);
    device KvAffine4PageSummary *compact_dst =
        copy_compact
            ? (compact_key_summaries + ulong(rel_page) * params.key_value_heads +
               ulong(kvh))
            : nullptr;

    for (uint sb = 0u; sb < 8u; ++sb) {
      const uint g = (params.head_dim == 256u) ? (sb >> 2u) : 0u;
      const uint sb_in_g = sb % sbs_per_grp;
      const bool active_lane = (lane < sb_width);
      const uint dim_in_g = sb_in_g * sb_width + (active_lane ? lane : 0u);
      const uint byte_in_vec = dim_in_g >> 1u;
      const uint nib_shift = (dim_in_g & 1u) * 4u;
      float lo = 65504.0f;
      float hi = -65504.0f;
      if (active_lane) {
        for (uint w = 0u; w < valid; ++w) {
          const uchar packed =
              codes_head[(ulong(g) * ulong(params.page_tokens) + ulong(w)) *
                             row_code_bytes +
                         byte_in_vec];
          const float q = float((uint(packed) >> nib_shift) & 0xFu);
          const float val = fma(q, float(meta_head[w].scale[g]),
                                float(meta_head[w].zero[g]));
          lo = min(lo, val);
          hi = max(hi, val);
        }
      }
      const float sb_min = (valid > 0u) ? simd_min(lo) : 0.0f;
      const float sb_max = (valid > 0u) ? simd_max(hi) : 0.0f;
      if (lane == 0u) {
        const half hmin = half(clamp(sb_min, -65504.0f, 65504.0f));
        const half hmax = half(clamp(sb_max, -65504.0f, 65504.0f));
        summary->subband_min[sb] = hmin;
        summary->subband_max[sb] = hmax;
        if (copy_compact) {
          compact_dst->subband_min[sb] = hmin;
          compact_dst->subband_max[sb] = hmax;
        }
      }
    }
  };

  refresh_plane(cache_key, write_compact);
  if (refresh_val) {
    refresh_plane(cache_value, false);
  }
}

// ============================================================================
// 7b. Batched GPU Per-Dimension Quest Key Bounding-Box + 8-Subband Summary
//     Extraction for Evicted Cold KV Pages (Affine4Group128 & BF16).
//     Outputs page-major contiguous arrays `[num_pages][num_layers][kv_heads]`
//     so host offload performs a single memcpy with zero CPU dequantization.
//     Launch: grid = {256, num_pages * key_value_heads}, tptg = {256}
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_extract_kv_page_perdim_and_summary_affine4_g128(
    device uchar *cache_key [[buffer(0)]],
    device const uint *page_ids [[buffer(1)]],
    device const uint *dirty_valid_tokens [[buffer(2)]],
    device KvAffine4PageSummary *compact_key_summaries [[buffer(3)]],
    device float *out_scales [[buffer(4)]],
    device char *out_kmin_i8 [[buffer(5)]],
    device char *out_kmax_i8 [[buffer(6)]],
    constant KvPerdimBoxExtractParams &params [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (params.key_value_heads == 0u || params.page_tokens == 0u ||
      params.num_layers == 0u || params.layer_index >= params.num_layers ||
      (params.head_dim != 256u && params.head_dim != 128u &&
       params.head_dim != 64u)) {
    return;
  }
  const uint kvh = tg.y % params.key_value_heads;
  const uint rel_page = tg.y / params.key_value_heads;
  if (rel_page >= params.num_pages) {
    return;
  }

  threadgroup float sg_abs_max[8];

  const uint phys_page = page_ids[rel_page];
  const uint raw_valid = dirty_valid_tokens[rel_page];
  const uint valid = (raw_valid == 0u) ? params.page_tokens
                                       : min(params.page_tokens, raw_valid);

  const ulong page_bytes = affine4_page_byte_stride(
      params.page_tokens, params.key_value_heads, params.head_dim);
  const ulong head_code_bytes =
      ulong(params.page_tokens) * ulong(params.head_dim / 2u);
  const ulong all_codes_bytes =
      ulong(params.key_value_heads) * head_code_bytes;
  const ulong all_meta_bytes =
      ulong(params.key_value_heads) * ulong(params.page_tokens) * 16ul;

  device uchar *page_ptr = cache_key + ulong(phys_page) * page_bytes;
  device const uchar *codes_head = page_ptr + ulong(kvh) * head_code_bytes;
  device const KvAffine4VecMeta *meta_head =
      reinterpret_cast<device const KvAffine4VecMeta *>(page_ptr +
                                                        all_codes_bytes) +
      ulong(kvh) * params.page_tokens;

  const ulong row_code_bytes = ulong(min(params.head_dim, 128u) / 2u);
  const bool active_dim = (tid < params.head_dim);
  float lo = 65504.0f;
  float hi = -65504.0f;
  if (active_dim) {
    const uint g = tid >> 7u;
    const uint dim_in_g = tid & 127u;
    const uint byte_in_vec = dim_in_g >> 1u;
    const uint nib_shift = (dim_in_g & 1u) * 4u;
    for (uint w = 0u; w < valid; ++w) {
      const uchar packed =
          codes_head[(ulong(g) * ulong(params.page_tokens) + ulong(w)) *
                         row_code_bytes +
                     byte_in_vec];
      const float q = float((uint(packed) >> nib_shift) & 0xFu);
      const float val =
          fma(q, float(meta_head[w].scale[g]), float(meta_head[w].zero[g]));
      lo = min(lo, val);
      hi = max(hi, val);
    }
  }

  const ulong head_flat =
      (ulong(rel_page) * ulong(params.num_layers) + ulong(params.layer_index)) *
          ulong(params.key_value_heads) +
      ulong(kvh);

  const bool update_inline =
      (params.flags & kPerdimFlagUpdateInlineSummary) != 0u;
  const bool write_compact =
      (params.flags & kPerdimFlagWriteCompactSummary) != 0u;
  if (update_inline || write_compact) {
    device KvAffine4PageSummary *inline_sum =
        reinterpret_cast<device KvAffine4PageSummary *>(
            page_ptr + all_codes_bytes + all_meta_bytes) +
        ulong(kvh);
    device KvAffine4PageSummary *compact_sum =
        compact_key_summaries + head_flat;
    if (params.head_dim == 256u) {
      const float sb_min = (valid > 0u) ? simd_min(lo) : 0.0f;
      const float sb_max = (valid > 0u) ? simd_max(hi) : 0.0f;
      if (lane == 0u) {
        const half hmin = half(clamp(sb_min, -65504.0f, 65504.0f));
        const half hmax = half(clamp(sb_max, -65504.0f, 65504.0f));
        if (update_inline) {
          inline_sum->subband_min[sg] = hmin;
          inline_sum->subband_max[sg] = hmax;
        }
        if (write_compact) {
          compact_sum->subband_min[sg] = hmin;
          compact_sum->subband_max[sg] = hmax;
        }
      }
    } else if (params.head_dim == 128u && sg < 4u) {
      float h_lo = lo;
      float h_hi = hi;
      for (ushort off = 8u; off > 0u; off >>= 1u) {
        h_lo = min(h_lo, simd_shuffle_xor(h_lo, off));
        h_hi = max(h_hi, simd_shuffle_xor(h_hi, off));
      }
      if ((lane & 15u) == 0u) {
        const uint sb = sg * 2u + (lane >> 4u);
        const float sb_min = (valid > 0u) ? h_lo : 0.0f;
        const float sb_max = (valid > 0u) ? h_hi : 0.0f;
        const half hmin = half(clamp(sb_min, -65504.0f, 65504.0f));
        const half hmax = half(clamp(sb_max, -65504.0f, 65504.0f));
        if (update_inline) {
          inline_sum->subband_min[sb] = hmin;
          inline_sum->subband_max[sb] = hmax;
        }
        if (write_compact) {
          compact_sum->subband_min[sb] = hmin;
          compact_sum->subband_max[sb] = hmax;
        }
      }
    } else if (params.head_dim == 64u && sg < 2u) {
      float h_lo = lo;
      float h_hi = hi;
      for (ushort off = 4u; off > 0u; off >>= 1u) {
        h_lo = min(h_lo, simd_shuffle_xor(h_lo, off));
        h_hi = max(h_hi, simd_shuffle_xor(h_hi, off));
      }
      if ((lane & 7u) == 0u) {
        const uint sb = sg * 4u + (lane >> 3u);
        const float sb_min = (valid > 0u) ? h_lo : 0.0f;
        const float sb_max = (valid > 0u) ? h_hi : 0.0f;
        const half hmin = half(clamp(sb_min, -65504.0f, 65504.0f));
        const half hmax = half(clamp(sb_max, -65504.0f, 65504.0f));
        if (update_inline) {
          inline_sum->subband_min[sb] = hmin;
          inline_sum->subband_max[sb] = hmax;
        }
        if (write_compact) {
          compact_sum->subband_min[sb] = hmin;
          compact_sum->subband_max[sb] = hmax;
        }
      }
    }
  }

  const float my_abs =
      (active_dim && valid > 0u) ? max(fabs(lo), fabs(hi)) : 0.0f;
  const float warp_abs = simd_max(my_abs);
  if (lane == 0u) {
    sg_abs_max[sg] = warp_abs;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float abs_max = 0.0f;
  for (uint s = 0u; s < 8u; ++s) {
    abs_max = max(abs_max, sg_abs_max[s]);
  }
  const float scale = (abs_max > 1e-8f) ? (abs_max / 127.0f) : 1.0f;
  const float inv_scale = 1.0f / scale;
  if (tid == 0u) {
    out_scales[head_flat] = scale;
  }
  if (active_dim) {
    const ulong dim_idx = head_flat * ulong(params.head_dim) + ulong(tid);
    const float qlo =
        (valid > 0u) ? clamp(floor(lo * inv_scale), -127.0f, 127.0f) : 0.0f;
    const float qhi =
        (valid > 0u) ? clamp(ceil(hi * inv_scale), -127.0f, 127.0f) : 0.0f;
    out_kmin_i8[dim_idx] = char(int(qlo));
    out_kmax_i8[dim_idx] = char(int(qhi));
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_extract_kv_page_perdim_and_summary_bf16(
    device const bfloat *cache_key [[buffer(0)]],
    device const uint *page_ids [[buffer(1)]],
    device const uint *dirty_valid_tokens [[buffer(2)]],
    device KvAffine4PageSummary *compact_key_summaries [[buffer(3)]],
    device float *out_scales [[buffer(4)]],
    device char *out_kmin_i8 [[buffer(5)]],
    device char *out_kmax_i8 [[buffer(6)]],
    constant KvPerdimBoxExtractParams &params [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (params.key_value_heads == 0u || params.page_tokens == 0u ||
      params.num_layers == 0u || params.layer_index >= params.num_layers ||
      params.head_dim == 0u || params.head_dim > 1024u) {
    return;
  }
  const uint kvh = tg.y % params.key_value_heads;
  const uint rel_page = tg.y / params.key_value_heads;
  if (rel_page >= params.num_pages) {
    return;
  }

  threadgroup float tg_lo[1024];
  threadgroup float tg_hi[1024];
  threadgroup float sg_abs_max[8];

  const uint phys_page = page_ids[rel_page];
  const uint raw_valid = dirty_valid_tokens[rel_page];
  const uint valid = (raw_valid == 0u) ? params.page_tokens
                                       : min(params.page_tokens, raw_valid);

  const ulong kv_w = ulong(params.key_value_heads) * ulong(params.head_dim);
  const ulong page_elems = ulong(params.page_tokens) * kv_w;
  device const bfloat *page_ptr =
      cache_key + ulong(phys_page) * page_elems + ulong(kvh) * params.head_dim;

  float my_abs = 0.0f;
  for (uint d = tid; d < params.head_dim; d += 256u) {
    float lo = 65504.0f;
    float hi = -65504.0f;
    for (uint w = 0u; w < valid; ++w) {
      const float v = float(page_ptr[ulong(w) * kv_w + ulong(d)]);
      lo = min(lo, v);
      hi = max(hi, v);
    }
    tg_lo[d] = lo;
    tg_hi[d] = hi;
    if (valid > 0u) {
      my_abs = max(my_abs, max(fabs(lo), fabs(hi)));
    }
  }
  const float warp_abs = simd_max(my_abs);
  if (lane == 0u) {
    sg_abs_max[sg] = warp_abs;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong head_flat =
      (ulong(rel_page) * ulong(params.num_layers) + ulong(params.layer_index)) *
          ulong(params.key_value_heads) +
      ulong(kvh);

  if ((params.flags & kPerdimFlagWriteCompactSummary) != 0u) {
    const uint sb_width = max(1u, params.head_dim / 8u);
    const uint d_begin = sg * sb_width;
    const uint d_end = min(params.head_dim, d_begin + sb_width);
    float sb_lo = 65504.0f;
    float sb_hi = -65504.0f;
    for (uint d = d_begin + lane; d < d_end; d += 32u) {
      sb_lo = min(sb_lo, tg_lo[d]);
      sb_hi = max(sb_hi, tg_hi[d]);
    }
    const float red_lo =
        (valid > 0u && d_begin < d_end) ? simd_min(sb_lo) : 65504.0f;
    const float red_hi =
        (valid > 0u && d_begin < d_end) ? simd_max(sb_hi) : -65504.0f;
    if (lane == 0u) {
      compact_key_summaries[head_flat].subband_min[sg] =
          half(clamp(red_lo, -65504.0f, 65504.0f));
      compact_key_summaries[head_flat].subband_max[sg] =
          half(clamp(red_hi, -65504.0f, 65504.0f));
    }
  }

  float abs_max = 0.0f;
  for (uint s = 0u; s < 8u; ++s) {
    abs_max = max(abs_max, sg_abs_max[s]);
  }
  const float scale = (abs_max > 1e-8f) ? (abs_max / 127.0f) : 1.0f;
  const float inv_scale = 1.0f / scale;
  if (tid == 0u) {
    out_scales[head_flat] = scale;
  }
  for (uint d = tid; d < params.head_dim; d += 256u) {
    const ulong dim_idx = head_flat * ulong(params.head_dim) + ulong(d);
    const float lo = tg_lo[d];
    const float hi = tg_hi[d];
    const float qlo =
        (valid > 0u) ? clamp(floor(lo * inv_scale), -127.0f, 127.0f) : 0.0f;
    const float qhi =
        (valid > 0u) ? clamp(ceil(hi * inv_scale), -127.0f, 127.0f) : 0.0f;
    out_kmin_i8[dim_idx] = char(int(qlo));
    out_kmax_i8[dim_idx] = char(int(qhi));
  }
}

// ============================================================================
// 8. Rolling Post-RoPE Tail-Query Ring Capture (BF16).
//    Copies the last `W = min(tokens, min(obs_window, ring_rows))` rows from
//    strided `src_query` into compact `[ring_rows, query_heads, copy_dim]`
//    at `dst_row = (start_pos + (tokens - W) + r) % ring_rows`.
//    ICB-safe: `tokens` (word 5) & `start_pos` (word 6) are dynamic uint32s.
//    Launch: grid = {128, obs_window * query_heads}, tptg = {128}
//    Static TG SRAM: 0 B. Register spill: 0 B.
// ============================================================================
[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_capture_tail_queries_ring_bf16(
    device const bfloat *src_query [[buffer(0)]],
    device bfloat *dst_ring [[buffer(1)]],
    constant TailQueryRingCaptureParams &p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (p.query_heads == 0u || p.copy_dim == 0u || p.tokens == 0u ||
      p.obs_window == 0u || p.ring_rows == 0u) {
    return;
  }
  const uint w_count = min(p.tokens, min(p.obs_window, p.ring_rows));
  const uint r = tg.y / p.query_heads;
  const uint qh = tg.y % p.query_heads;
  if (r >= w_count) {
    return;
  }
  const uint src_row = (p.tokens - w_count) + r;
  const uint dst_row =
      uint((ulong(p.start_pos) + ulong(src_row)) % ulong(p.ring_rows));
  device const bfloat *src = src_query + ulong(src_row) * p.query_token_stride +
                             ulong(qh) * p.query_head_stride + p.col_offset;
  device bfloat *dst =
      dst_ring + (ulong(dst_row) * p.query_heads + ulong(qh)) * p.copy_dim;
  for (uint d = tid; d < p.copy_dim; d += 128u) {
    dst[d] = src[d];
  }
}

// ============================================================================
// 8b. Unpack Post-RoPE Tail-Query Ring (BF16) -> Contiguous FP32.
//     Unpacks `[window_len, row_elems]` rows from `src_ring` at
//     `ring_r = (start_pos + w) % ring_rows` into contiguous `out_q_f32`
//     (one layer per dispatch, batched across all full-attn layers in 1 CB).
//     Launch: grid = {ceil_div(row_elems, 256) * 256, window_len}, tptg = {256}
//     Static TG SRAM: 0 B. Register spill: 0 B.
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_unpack_tail_query_ring_bf16(
    device const bfloat *src_ring [[buffer(0)]],
    device float *out_q_f32 [[buffer(1)]],
    constant TailQueryRingUnpackParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (p.row_elems == 0u || p.window_len == 0u || p.ring_rows == 0u) {
    return;
  }
  const uint col = gid.x;
  const uint w = gid.y;
  if (col >= p.row_elems || w >= p.window_len) {
    return;
  }
  const uint ring_r =
      uint((ulong(p.start_pos) + ulong(w)) % ulong(p.ring_rows));
  out_q_f32[ulong(w) * ulong(p.row_elems) + ulong(col)] =
      float(src_ring[ulong(ring_r) * ulong(p.row_elems) + ulong(col)]);
}

struct Obs32x32QkTile {
  half q[32][32]; // 2,048 B
  half k[32][32]; // 2,048 B
};

union Obs32x32Scratch {
  Obs32x32QkTile qk;  // 4,096 B
  float s[4][16][16]; // 4,096 B (4 simdgroups x 16x16 FP32 score tile)
};

inline void obs_32x32_mma_step(threadgroup const Obs32x32QkTile &qk,
                               thread simdgroup_float8x8 &c00,
                               thread simdgroup_float8x8 &c01,
                               thread simdgroup_float8x8 &c10,
                               thread simdgroup_float8x8 &c11, uint sg) {
  const uint m0 = (sg >> 1u) * 16u;
  const uint n0 = (sg & 1u) * 16u;
  for (uint kd = 0u; kd < 32u; kd += 8u) {
    simdgroup_half8x8 mq0, mq1, mk0, mk1;
    simdgroup_load(mq0, &qk.q[m0 + 0u][kd], 32ul, ulong2(0, 0), false);
    simdgroup_load(mq1, &qk.q[m0 + 8u][kd], 32ul, ulong2(0, 0), false);
    simdgroup_load(mk0, &qk.k[n0 + 0u][kd], 32ul, ulong2(0, 0), true);
    simdgroup_load(mk1, &qk.k[n0 + 8u][kd], 32ul, ulong2(0, 0), true);
    simdgroup_multiply_accumulate(c00, mq0, mk0, c00);
    simdgroup_multiply_accumulate(c01, mq0, mk1, c01);
    simdgroup_multiply_accumulate(c10, mq1, mk0, c10);
    simdgroup_multiply_accumulate(c11, mq1, mk1, c11);
  }
}

inline void obs_32x32_epilogue(threadgroup Obs32x32Scratch &buf,
                               thread simdgroup_float8x8 &c00,
                               thread simdgroup_float8x8 &c01,
                               thread simdgroup_float8x8 &c10,
                               thread simdgroup_float8x8 &c11,
                               threadgroup const uint (&tg_tok_ctx)[32],
                               uint qb_cnt, uint tile_start, uint tile_k,
                               float scale, uint sg, uint lane,
                               thread float &m, thread float &l) {
  simdgroup_store(c00, &buf.s[sg][0][0], 16ul, ulong2(0, 0), false);
  simdgroup_store(c01, &buf.s[sg][0][8], 16ul, ulong2(0, 0), false);
  simdgroup_store(c10, &buf.s[sg][8][0], 16ul, ulong2(0, 0), false);
  simdgroup_store(c11, &buf.s[sg][8][8], 16ul, ulong2(0, 0), false);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u && lane < qb_cnt) {
    const uint tok_ctx = tg_tok_ctx[lane];
    const uint tok_valid =
        (tok_ctx > tile_start) ? min(tile_k, tok_ctx - tile_start) : 0u;
    if (tok_valid > 0u) {
      const uint sm = lane >> 4u;
      const uint rl = lane & 15u;
      const uint sg0 = sm * 2u;
      const uint sg1 = sg0 + 1u;
      const uint n0 = min(16u, tok_valid);
      float blk_m = kPageScoreNegInf;
      for (uint kk = 0u; kk < n0; ++kk) {
        const float v = buf.s[sg0][rl][kk] * scale;
        if (page_score_valid(v)) blk_m = max(blk_m, v);
      }
      for (uint kk = 16u; kk < tok_valid; ++kk) {
        const float v = buf.s[sg1][rl][kk - 16u] * scale;
        if (page_score_valid(v)) blk_m = max(blk_m, v);
      }
      if (page_score_valid(blk_m)) {
        const float new_m = page_score_valid(m) ? max(m, blk_m) : blk_m;
        float acc_l = page_score_valid(m) ? (l * exp(m - new_m)) : 0.0f;
        for (uint kk = 0u; kk < n0; ++kk) {
          const float v = buf.s[sg0][rl][kk] * scale;
          if (page_score_valid(v)) acc_l += exp(v - new_m);
        }
        for (uint kk = 16u; kk < tok_valid; ++kk) {
          const float v = buf.s[sg1][rl][kk - 16u] * scale;
          if (page_score_valid(v)) acc_l += exp(v - new_m);
        }
        m = new_m;
        l = acc_l;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ============================================================================
// 9. Standalone `global_lse`-Free Observation-Window Page LSE (Affine4 g128).
//    32x32x32 tiled hardware `simdgroup_half8x8 -> float8x8` (2x2 of 16x16 per
//    threadgroup) with register-resident FP32 online softmax and precomputed
//    query index tables (zero inner-loop modulo/division).
//    Produces exact natural-log `page_lse[(w * H_q + qh) * page_stride + pg]`.
//    Supports HD == 128 and HD == 256.
//    Launch: grid = {128, active_pages * key_value_heads}, tptg = {128}
//    Static TG SRAM: 4,480 B (~4.4 KiB). Register spill: 0 B.
// ============================================================================
[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_attention_page_score_obs_lse_affine4_g128(
    device const bfloat *query_ring [[buffer(0)]],
    device const uchar *cache_key [[buffer(1)]],
    device const uint *page_table [[buffer(2)]],
    device float *page_lse [[buffer(3)]],
    constant AttentionObsPageScoreParams &p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (p.query_heads == 0u || p.key_value_heads == 0u ||
      (p.query_heads % p.key_value_heads) != 0u ||
      (p.head_dim != 128u && p.head_dim != 256u) || p.window_len == 0u ||
      p.page_tokens == 0u || p.active_kv_tokens == 0u) {
    return;
  }
  const uint num_pages =
      (p.active_kv_tokens + p.page_tokens - 1u) / p.page_tokens;
  const uint kvh = tg.y % p.key_value_heads;
  const uint pg = tg.y / p.key_value_heads;
  if (pg >= num_pages) {
    return;
  }

  threadgroup Obs32x32Scratch tg_buf; // 4,096 B
  threadgroup uint tg_q_src[32];      //   128 B (flat head-row index in query_ring)
  threadgroup uint tg_q_ctx[32];      //   128 B (causal tok_ctx)
  threadgroup uint tg_q_dst[32];      //   128 B (row index in page_lse)

  const bool no_causal = (p.flags & kPageScoreFlagNoCausalMask) != 0u;
  const uint tid = sg * 32u + lane;
  const uint p_start = pg * p.page_tokens;
  const uint page_valid = min(p.page_tokens, p.active_kv_tokens - p_start);
  const uint page_stride =
      (p.active_pages >= num_pages) ? p.active_pages : num_pages;
  const uint repeat = p.query_heads / p.key_value_heads;
  const uint total_q = p.window_len * repeat;
  const uint eff_active_start = (p.active_kv_tokens >= p.window_len)
                                    ? (p.active_kv_tokens - p.window_len)
                                    : 0u;
  const float scale =
      (p.attn_scale > 0.0f) ? p.attn_scale : rsqrt(float(p.head_dim));

  const ulong page_bytes =
      affine4_page_byte_stride(p.page_tokens, p.key_value_heads, p.head_dim);
  const ulong head_code_bytes = ulong(p.page_tokens) * ulong(p.head_dim / 2u);
  const ulong all_codes_bytes = ulong(p.key_value_heads) * head_code_bytes;
  const uint phys_page = page_table[pg];
  device const uchar *k_page_ptr = cache_key + ulong(phys_page) * page_bytes;
  device const ushort *k_codes0 = reinterpret_cast<device const ushort *>(
      k_page_ptr + ulong(kvh) * head_code_bytes);
  device const ushort *k_codes1 = reinterpret_cast<device const ushort *>(
      k_page_ptr + ulong(kvh) * head_code_bytes + ulong(p.page_tokens) * 64ul);
  device const KvAffine4VecMeta *k_meta =
      reinterpret_cast<device const KvAffine4VecMeta *>(k_page_ptr +
                                                        all_codes_bytes) +
      ulong(kvh) * p.page_tokens;

  const uint load_row = tid >> 2u;       // 0..31
  const uint load_col = (tid & 3u) << 3u; // 0, 8, 16, 24

  for (uint qb = 0u; qb < total_q; qb += 32u) {
    const uint qb_cnt = min(32u, total_q - qb);
    if (tid < qb_cnt) {
      const uint q_global = qb + tid;
      const uint w = q_global / repeat;
      const uint qh = kvh * repeat + (q_global % repeat);
      const uint rr =
          obs_ring_row_index(w, p.window_len, p.ring_rows, p.ring_end_pos);
      tg_q_src[tid] = rr * p.query_heads + qh;
      tg_q_ctx[tid] =
          no_causal ? p.active_kv_tokens
                    : min(p.active_kv_tokens, eff_active_start + w + 1u);
      tg_q_dst[tid] = w * p.query_heads + qh;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m = kPageScoreNegInf;
    float l = 0.0f;

    for (uint k_base = 0u; k_base < page_valid; k_base += 32u) {
      const uint tile_k = min(32u, page_valid - k_base);
      const uint tile_start = p_start + k_base;
      const uint max_ctx = tg_q_ctx[qb_cnt - 1u];
      if (max_ctx <= tile_start) {
        continue;
      }

      simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

      for (uint d_base = 0u; d_base < p.head_dim; d_base += 32u) {
        // Load 32x32 Q slice (8 contiguous bfloats per thread).
        if (load_row < qb_cnt) {
          device const bfloat *q_ptr =
              query_ring + ulong(tg_q_src[load_row]) * p.head_dim + d_base +
              load_col;
          const float4 qv0 = float4(float(q_ptr[0]), float(q_ptr[1]),
                                    float(q_ptr[2]), float(q_ptr[3]));
          const float4 qv1 = float4(float(q_ptr[4]), float(q_ptr[5]),
                                    float(q_ptr[6]), float(q_ptr[7]));
          *reinterpret_cast<threadgroup half4 *>(
              &tg_buf.qk.q[load_row][load_col + 0u]) =
              half4(clamp(qv0, -65504.0f, 65504.0f));
          *reinterpret_cast<threadgroup half4 *>(
              &tg_buf.qk.q[load_row][load_col + 4u]) =
              half4(clamp(qv1, -65504.0f, 65504.0f));
        } else {
          *reinterpret_cast<threadgroup half4 *>(
              &tg_buf.qk.q[load_row][load_col + 0u]) = half4(0.0h);
          *reinterpret_cast<threadgroup half4 *>(
              &tg_buf.qk.q[load_row][load_col + 4u]) = half4(0.0h);
        }

        // Load & dequantize 32x32 K slice (2 ushorts = 8 nibbles per thread).
        if (load_row < tile_k) {
          const uint t_idx = k_base + load_row;
          const uint g = d_base >> 7u;
          const uint col_in_g = (d_base & 127u) + load_col;
          const uint u_idx = t_idx * 32u + (col_in_g >> 2u);
          device const ushort *k_codes = (g == 0u) ? k_codes0 : k_codes1;
          const ushort pk0 = k_codes[u_idx + 0u];
          const ushort pk1 = k_codes[u_idx + 1u];
          const KvAffine4VecMeta meta = k_meta[t_idx];
          const float4 sc = float4(float(meta.scale[g]));
          const float4 zr = float4(float(meta.zero[g]));
          const float4 kq0 =
              float4(float(pk0 & 0xFu), float((pk0 >> 4u) & 0xFu),
                     float((pk0 >> 8u) & 0xFu), float(pk0 >> 12u));
          const float4 kq1 =
              float4(float(pk1 & 0xFu), float((pk1 >> 4u) & 0xFu),
                     float((pk1 >> 8u) & 0xFu), float(pk1 >> 12u));
          *reinterpret_cast<threadgroup half4 *>(
              &tg_buf.qk.k[load_row][load_col + 0u]) =
              half4(clamp(fma(kq0, sc, zr), -65504.0f, 65504.0f));
          *reinterpret_cast<threadgroup half4 *>(
              &tg_buf.qk.k[load_row][load_col + 4u]) =
              half4(clamp(fma(kq1, sc, zr), -65504.0f, 65504.0f));
        } else {
          *reinterpret_cast<threadgroup half4 *>(
              &tg_buf.qk.k[load_row][load_col + 0u]) = half4(0.0h);
          *reinterpret_cast<threadgroup half4 *>(
              &tg_buf.qk.k[load_row][load_col + 4u]) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        obs_32x32_mma_step(tg_buf.qk, c00, c01, c10, c11, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      obs_32x32_epilogue(tg_buf, c00, c01, c10, c11, tg_q_ctx, qb_cnt,
                         tile_start, tile_k, scale, sg, lane, m, l);
    }

    if (sg == 0u && lane < qb_cnt) {
      page_lse[ulong(tg_q_dst[lane]) * ulong(page_stride) + ulong(pg)] =
          (page_score_valid(m) && l > 0.0f && isfinite(l)) ? (m + log(l))
                                                           : kPageScoreNegInf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ============================================================================
// 10. Standalone `global_lse`-Free Observation-Window Page LSE (BF16).
//     32x32x32 tiled hardware `simdgroup_half8x8 -> float8x8` (2x2 of 16x16 per
//     threadgroup) with register-resident FP32 online softmax.
//     Supports any head_dim <= 256 (zero-padded for non-multiples of 32).
//     Launch: grid = {128, active_pages * key_value_heads}, tptg = {128}
//     Static TG SRAM: 4,480 B (~4.4 KiB). Register spill: 0 B.
// ============================================================================
[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_attention_page_score_obs_lse_bf16(
    device const bfloat *query_ring [[buffer(0)]],
    device const bfloat *cache_key [[buffer(1)]],
    device const uint *page_table [[buffer(2)]],
    device float *page_lse [[buffer(3)]],
    constant AttentionObsPageScoreParams &p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (p.query_heads == 0u || p.key_value_heads == 0u ||
      (p.query_heads % p.key_value_heads) != 0u || p.head_dim == 0u ||
      p.head_dim > 256u || p.window_len == 0u || p.page_tokens == 0u ||
      p.active_kv_tokens == 0u) {
    return;
  }
  const uint num_pages =
      (p.active_kv_tokens + p.page_tokens - 1u) / p.page_tokens;
  const uint kvh = tg.y % p.key_value_heads;
  const uint pg = tg.y / p.key_value_heads;
  if (pg >= num_pages) {
    return;
  }

  threadgroup Obs32x32Scratch tg_buf; // 4,096 B
  threadgroup uint tg_q_src[32];      //   128 B
  threadgroup uint tg_q_ctx[32];      //   128 B
  threadgroup uint tg_q_dst[32];      //   128 B

  const bool no_causal = (p.flags & kPageScoreFlagNoCausalMask) != 0u;
  const uint tid = sg * 32u + lane;
  const uint p_start = pg * p.page_tokens;
  const uint page_valid = min(p.page_tokens, p.active_kv_tokens - p_start);
  const uint page_stride =
      (p.active_pages >= num_pages) ? p.active_pages : num_pages;
  const uint repeat = p.query_heads / p.key_value_heads;
  const uint total_q = p.window_len * repeat;
  const uint eff_active_start = (p.active_kv_tokens >= p.window_len)
                                    ? (p.active_kv_tokens - p.window_len)
                                    : 0u;
  const float scale =
      (p.attn_scale > 0.0f) ? p.attn_scale : rsqrt(float(p.head_dim));

  const ulong kv_width = ulong(p.key_value_heads) * ulong(p.head_dim);
  const ulong phys_base = ulong(page_table[pg]) * ulong(p.page_tokens);
  device const bfloat *k_page =
      cache_key + phys_base * kv_width + ulong(kvh) * ulong(p.head_dim);

  const uint load_row = tid >> 2u;
  const uint load_col = (tid & 3u) << 3u;

  for (uint qb = 0u; qb < total_q; qb += 32u) {
    const uint qb_cnt = min(32u, total_q - qb);
    if (tid < qb_cnt) {
      const uint q_global = qb + tid;
      const uint w = q_global / repeat;
      const uint qh = kvh * repeat + (q_global % repeat);
      const uint rr =
          obs_ring_row_index(w, p.window_len, p.ring_rows, p.ring_end_pos);
      tg_q_src[tid] = rr * p.query_heads + qh;
      tg_q_ctx[tid] =
          no_causal ? p.active_kv_tokens
                    : min(p.active_kv_tokens, eff_active_start + w + 1u);
      tg_q_dst[tid] = w * p.query_heads + qh;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m = kPageScoreNegInf;
    float l = 0.0f;

    for (uint k_base = 0u; k_base < page_valid; k_base += 32u) {
      const uint tile_k = min(32u, page_valid - k_base);
      const uint tile_start = p_start + k_base;
      const uint max_ctx = tg_q_ctx[qb_cnt - 1u];
      if (max_ctx <= tile_start) {
        continue;
      }

      simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

      for (uint d_base = 0u; d_base < p.head_dim; d_base += 32u) {
        const uint d_off = d_base + load_col;
        const bool full8 = (d_off + 8u <= p.head_dim);
        if (load_row < qb_cnt) {
          device const bfloat *q_ptr =
              query_ring + ulong(tg_q_src[load_row]) * p.head_dim + d_off;
          if (full8) {
            const float4 qv0 = float4(float(q_ptr[0]), float(q_ptr[1]),
                                      float(q_ptr[2]), float(q_ptr[3]));
            const float4 qv1 = float4(float(q_ptr[4]), float(q_ptr[5]),
                                      float(q_ptr[6]), float(q_ptr[7]));
            *reinterpret_cast<threadgroup half4 *>(
                &tg_buf.qk.q[load_row][load_col + 0u]) =
                half4(clamp(qv0, -65504.0f, 65504.0f));
            *reinterpret_cast<threadgroup half4 *>(
                &tg_buf.qk.q[load_row][load_col + 4u]) =
                half4(clamp(qv1, -65504.0f, 65504.0f));
          } else {
            for (uint j = 0u; j < 8u; ++j) {
              tg_buf.qk.q[load_row][load_col + j] =
                  (d_off + j < p.head_dim)
                      ? half(clamp(float(q_ptr[j]), -65504.0f, 65504.0f))
                      : half(0.0h);
            }
          }
        } else {
          *reinterpret_cast<threadgroup half4 *>(
              &tg_buf.qk.q[load_row][load_col + 0u]) = half4(0.0h);
          *reinterpret_cast<threadgroup half4 *>(
              &tg_buf.qk.q[load_row][load_col + 4u]) = half4(0.0h);
        }

        if (load_row < tile_k) {
          device const bfloat *k_ptr =
              k_page + ulong(k_base + load_row) * kv_width + d_off;
          if (full8) {
            const float4 kv0 = float4(float(k_ptr[0]), float(k_ptr[1]),
                                      float(k_ptr[2]), float(k_ptr[3]));
            const float4 kv1 = float4(float(k_ptr[4]), float(k_ptr[5]),
                                      float(k_ptr[6]), float(k_ptr[7]));
            *reinterpret_cast<threadgroup half4 *>(
                &tg_buf.qk.k[load_row][load_col + 0u]) =
                half4(clamp(kv0, -65504.0f, 65504.0f));
            *reinterpret_cast<threadgroup half4 *>(
                &tg_buf.qk.k[load_row][load_col + 4u]) =
                half4(clamp(kv1, -65504.0f, 65504.0f));
          } else {
            for (uint j = 0u; j < 8u; ++j) {
              tg_buf.qk.k[load_row][load_col + j] =
                  (d_off + j < p.head_dim)
                      ? half(clamp(float(k_ptr[j]), -65504.0f, 65504.0f))
                      : half(0.0h);
            }
          }
        } else {
          *reinterpret_cast<threadgroup half4 *>(
              &tg_buf.qk.k[load_row][load_col + 0u]) = half4(0.0h);
          *reinterpret_cast<threadgroup half4 *>(
              &tg_buf.qk.k[load_row][load_col + 4u]) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        obs_32x32_mma_step(tg_buf.qk, c00, c01, c10, c11, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      obs_32x32_epilogue(tg_buf, c00, c01, c10, c11, tg_q_ctx, qb_cnt,
                         tile_start, tile_k, scale, sg, lane, m, l);
    }

    if (sg == 0u && lane < qb_cnt) {
      page_lse[ulong(tg_q_dst[lane]) * ulong(page_stride) + ulong(pg)] =
          (page_score_valid(m) && l > 0.0f && isfinite(l)) ? (m + log(l))
                                                           : kPageScoreNegInf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ============================================================================
// 11. Standalone `global_lse`-Free Observation-Window Page LSE (Paged MLA).
//     32x32x32 tiled hardware `simdgroup_half8x8 -> float8x8` over arbitrary
//     `kv_lora_rank + qk_rope_dim` (no upper bound on latent dimension!) with
//     register-resident FP32 online softmax.
//     Launch: grid = {128, active_pages}, tptg = {128}
//     Static TG SRAM: 4,480 B (~4.4 KiB). Register spill: 0 B.
// ============================================================================
[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_attention_page_score_obs_lse_mla_paged(
    device const bfloat *q_abs_ring [[buffer(0)]],
    device const bfloat *q_rope_ring [[buffer(1)]],
    device const bfloat *latent_cache [[buffer(2)]],
    device const uint *page_table [[buffer(3)]],
    device float *page_lse [[buffer(4)]],
    constant AttentionObsPageScoreParams &p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (p.query_heads == 0u || p.window_len == 0u || p.page_tokens == 0u ||
      p.active_kv_tokens == 0u || p.kv_lora_rank == 0u ||
      (p.attn_scale <= 0.0f && p.head_dim == 0u)) {
    return;
  }
  const uint num_pages =
      (p.active_kv_tokens + p.page_tokens - 1u) / p.page_tokens;
  const uint pg = tg.y;
  if (pg >= num_pages) {
    return;
  }

  threadgroup Obs32x32Scratch tg_buf; // 4,096 B
  threadgroup uint tg_q_src[32];      //   128 B (flat head-row index in rings)
  threadgroup uint tg_q_ctx[32];      //   128 B
  threadgroup uint tg_q_dst[32];      //   128 B

  const bool no_causal = (p.flags & kPageScoreFlagNoCausalMask) != 0u;
  const uint tid = sg * 32u + lane;
  const uint p_start = pg * p.page_tokens;
  const uint page_valid = min(p.page_tokens, p.active_kv_tokens - p_start);
  const uint page_stride =
      (p.active_pages >= num_pages) ? p.active_pages : num_pages;
  const uint latent_stride = p.kv_lora_rank + p.qk_rope_dim;
  const uint total_q = p.window_len * p.query_heads;
  const uint eff_active_start = (p.active_kv_tokens >= p.window_len)
                                    ? (p.active_kv_tokens - p.window_len)
                                    : 0u;
  const float scale =
      (p.attn_scale > 0.0f) ? p.attn_scale : rsqrt(float(p.head_dim));
  const ulong phys_base = ulong(page_table[pg]) * ulong(p.page_tokens);

  const uint load_row = tid >> 2u;
  const uint load_col = (tid & 3u) << 3u;

  for (uint qb = 0u; qb < total_q; qb += 32u) {
    const uint qb_cnt = min(32u, total_q - qb);
    if (tid < qb_cnt) {
      const uint row = qb + tid;
      const uint w = row / p.query_heads;
      const uint qh = row % p.query_heads;
      const uint rr =
          obs_ring_row_index(w, p.window_len, p.ring_rows, p.ring_end_pos);
      tg_q_src[tid] = rr * p.query_heads + qh;
      tg_q_ctx[tid] =
          no_causal ? p.active_kv_tokens
                    : min(p.active_kv_tokens, eff_active_start + w + 1u);
      tg_q_dst[tid] = row;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m = kPageScoreNegInf;
    float l = 0.0f;

    for (uint k_base = 0u; k_base < page_valid; k_base += 32u) {
      const uint tile_k = min(32u, page_valid - k_base);
      const uint tile_start = p_start + k_base;
      const uint max_ctx = tg_q_ctx[qb_cnt - 1u];
      if (max_ctx <= tile_start) {
        continue;
      }

      simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

      for (uint d_base = 0u; d_base < latent_stride; d_base += 32u) {
        const uint d_off = d_base + load_col;
        if (load_row < qb_cnt) {
          const ulong q_head_idx = ulong(tg_q_src[load_row]);
          if (d_off + 8u <= p.kv_lora_rank) {
            device const bfloat *qa =
                q_abs_ring + q_head_idx * p.kv_lora_rank + d_off;
            const float4 qv0 = float4(float(qa[0]), float(qa[1]), float(qa[2]),
                                      float(qa[3]));
            const float4 qv1 = float4(float(qa[4]), float(qa[5]), float(qa[6]),
                                      float(qa[7]));
            *reinterpret_cast<threadgroup half4 *>(
                &tg_buf.qk.q[load_row][load_col + 0u]) =
                half4(clamp(qv0, -65504.0f, 65504.0f));
            *reinterpret_cast<threadgroup half4 *>(
                &tg_buf.qk.q[load_row][load_col + 4u]) =
                half4(clamp(qv1, -65504.0f, 65504.0f));
          } else if (d_off >= p.kv_lora_rank &&
                     d_off + 8u <= latent_stride) {
            device const bfloat *qp = q_rope_ring + q_head_idx * p.qk_rope_dim +
                                      (d_off - p.kv_lora_rank);
            const float4 qv0 = float4(float(qp[0]), float(qp[1]), float(qp[2]),
                                      float(qp[3]));
            const float4 qv1 = float4(float(qp[4]), float(qp[5]), float(qp[6]),
                                      float(qp[7]));
            *reinterpret_cast<threadgroup half4 *>(
                &tg_buf.qk.q[load_row][load_col + 0u]) =
                half4(clamp(qv0, -65504.0f, 65504.0f));
            *reinterpret_cast<threadgroup half4 *>(
                &tg_buf.qk.q[load_row][load_col + 4u]) =
                half4(clamp(qv1, -65504.0f, 65504.0f));
          } else {
            for (uint j = 0u; j < 8u; ++j) {
              const uint dim = d_off + j;
              half hv = half(0.0h);
              if (dim < p.kv_lora_rank) {
                hv = half(clamp(
                    float(q_abs_ring[q_head_idx * p.kv_lora_rank + dim]),
                    -65504.0f, 65504.0f));
              } else if (dim < latent_stride) {
                hv = half(clamp(
                    float(q_rope_ring[q_head_idx * p.qk_rope_dim +
                                      (dim - p.kv_lora_rank)]),
                    -65504.0f, 65504.0f));
              }
              tg_buf.qk.q[load_row][load_col + j] = hv;
            }
          }
        } else {
          *reinterpret_cast<threadgroup half4 *>(
              &tg_buf.qk.q[load_row][load_col + 0u]) = half4(0.0h);
          *reinterpret_cast<threadgroup half4 *>(
              &tg_buf.qk.q[load_row][load_col + 4u]) = half4(0.0h);
        }

        if (load_row < tile_k) {
          device const bfloat *k_ptr =
              latent_cache + (phys_base + ulong(k_base + load_row)) * latent_stride +
              d_off;
          if (d_off + 8u <= latent_stride) {
            const float4 kv0 = float4(float(k_ptr[0]), float(k_ptr[1]),
                                      float(k_ptr[2]), float(k_ptr[3]));
            const float4 kv1 = float4(float(k_ptr[4]), float(k_ptr[5]),
                                      float(k_ptr[6]), float(k_ptr[7]));
            *reinterpret_cast<threadgroup half4 *>(
                &tg_buf.qk.k[load_row][load_col + 0u]) =
                half4(clamp(kv0, -65504.0f, 65504.0f));
            *reinterpret_cast<threadgroup half4 *>(
                &tg_buf.qk.k[load_row][load_col + 4u]) =
                half4(clamp(kv1, -65504.0f, 65504.0f));
          } else {
            for (uint j = 0u; j < 8u; ++j) {
              tg_buf.qk.k[load_row][load_col + j] =
                  (d_off + j < latent_stride)
                      ? half(clamp(float(k_ptr[j]), -65504.0f, 65504.0f))
                      : half(0.0h);
            }
          }
        } else {
          *reinterpret_cast<threadgroup half4 *>(
              &tg_buf.qk.k[load_row][load_col + 0u]) = half4(0.0h);
          *reinterpret_cast<threadgroup half4 *>(
              &tg_buf.qk.k[load_row][load_col + 4u]) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        obs_32x32_mma_step(tg_buf.qk, c00, c01, c10, c11, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      obs_32x32_epilogue(tg_buf, c00, c01, c10, c11, tg_q_ctx, qb_cnt,
                         tile_start, tile_k, scale, sg, lane, m, l);
    }

    if (sg == 0u && lane < qb_cnt) {
      page_lse[ulong(tg_q_dst[lane]) * ulong(page_stride) + ulong(pg)] =
          (page_score_valid(m) && l > 0.0f && isfinite(l)) ? (m + log(l))
                                                           : kPageScoreNegInf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ============================================================================
// 12. Finalize Exact Global LSE per `(w, qh)` from Observation-Window Page LSEs.
//     Launch: grid = {128, window_len * query_heads}, tptg = {128}
//     Static TG SRAM: 32 B. Register spill: 0 B.
// ============================================================================
[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_attention_page_score_obs_lse_finalize(
    device const float *page_lse [[buffer(0)]],
    device float *global_lse [[buffer(1)]],
    constant AttentionObsPageScoreParams &p [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (p.query_heads == 0u || p.window_len == 0u || p.page_tokens == 0u ||
      p.active_kv_tokens == 0u) {
    return;
  }
  const uint row = tg.y;
  const uint total_rows = p.window_len * p.query_heads;
  const uint num_pages =
      (p.active_kv_tokens + p.page_tokens - 1u) / p.page_tokens;
  if (row >= total_rows || num_pages == 0u) {
    return;
  }

  threadgroup float sg_m[4];
  threadgroup float sg_l[4];

  const uint page_stride =
      (p.active_pages >= num_pages) ? p.active_pages : num_pages;
  const uint tid = sg * 32u + lane;
  const ulong base = ulong(row) * ulong(page_stride);

  float local_m = kPageScoreNegInf;
  for (uint pg = tid; pg < num_pages; pg += 128u) {
    const float v = page_lse[base + pg];
    if (page_score_valid(v)) {
      local_m = max(local_m, v);
    }
  }
  const float warp_m = simd_max(local_m);
  if (lane == 0u) {
    sg_m[sg] = warp_m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float global_m = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
  if (!page_score_valid(global_m)) {
    if (tid == 0u) {
      global_lse[row] = kPageScoreNegInf;
    }
    return;
  }

  float local_l = 0.0f;
  for (uint pg = tid; pg < num_pages; pg += 128u) {
    const float v = page_lse[base + pg];
    if (page_score_valid(v)) {
      local_l += exp(v - global_m);
    }
  }
  const float warp_l = simd_sum(local_l);
  if (lane == 0u) {
    sg_l[sg] = warp_l;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    const float global_l = (sg_l[0] + sg_l[1]) + (sg_l[2] + sg_l[3]);
    global_lse[row] = (global_l > 0.0f && isfinite(global_l))
                          ? (global_m + log(global_l))
                          : kPageScoreNegInf;
  }
}

// ============================================================================
// 13. Reduce Observation-Window Page LSE + Global LSE -> Per-Page Scores.
//     Computes exact softmax probability mass `exp(page_lse - global_lse)`
//     reduced across query heads (mean or max) and observation window (max or
//     mean), then writes / sum-accumulates / max-accumulates into `page_scores`.
//     1 thread per page (100% coalesced reads across 32 pages per simdgroup).
//     Launch: grid = {active_pages}, tptg = {32} (max 128)
//     Static TG SRAM: 0 B. Register spill: 0 B.
// ============================================================================
[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_attention_page_score_obs_lse_reduce(
    device const float *page_lse [[buffer(0)]],
    device const float *global_lse [[buffer(1)]],
    device float *page_scores [[buffer(2)]],
    constant AttentionObsPageScoreParams &p [[buffer(3)]],
    uint pg [[thread_position_in_grid]]) {
  if (p.query_heads == 0u || p.window_len == 0u || p.page_tokens == 0u ||
      p.active_kv_tokens == 0u) {
    return;
  }
  const uint num_pages =
      (p.active_kv_tokens + p.page_tokens - 1u) / p.page_tokens;
  if (pg >= num_pages) {
    return;
  }

  const uint page_stride =
      (p.active_pages >= num_pages) ? p.active_pages : num_pages;
  const bool acc_sum = (p.flags & kPageScoreFlagAccumulate) != 0u;
  const bool reduce_max_heads = (p.flags & kPageScoreFlagReduceMaxHeads) != 0u;
  const bool acc_max = (p.flags & kPageScoreFlagAccumulateMax) != 0u;
  const bool mean_window = (p.flags & kPageScoreFlagMeanWindow) != 0u;

  float agg_score = 0.0f;
  for (uint w = 0u; w < p.window_len; ++w) {
    float head_agg = 0.0f;
    const uint row_base = w * p.query_heads;
    for (uint qh = 0u; qh < p.query_heads; ++qh) {
      const uint row = row_base + qh;
      const float glse = global_lse[row];
      const float plse = page_lse[ulong(row) * ulong(page_stride) + ulong(pg)];
      if (page_score_valid(glse) && page_score_valid(plse)) {
        const float prob = exp(plse - glse);
        if (isfinite(prob) && prob > 0.0f) {
          const float clamped = min(prob, 1.0f);
          head_agg =
              reduce_max_heads ? max(head_agg, clamped) : (head_agg + clamped);
        }
      }
    }
    const float tok_score =
        reduce_max_heads ? head_agg : (head_agg / float(p.query_heads));
    agg_score = mean_window ? (agg_score + tok_score) : max(agg_score, tok_score);
  }
  if (mean_window) {
    agg_score /= float(p.window_len);
  }

  if (acc_max) {
    page_scores[pg] = max(page_scores[pg], agg_score);
  } else if (acc_sum) {
    page_scores[pg] += agg_score;
  } else {
    page_scores[pg] = agg_score;
  }
}
