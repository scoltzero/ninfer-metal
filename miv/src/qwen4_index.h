#pragma once
#include "forward_plan.h"
#include "omlx_m5/model_config.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace omlx::m5::detail::forward {
inline U64 emit_qwen4_index(Encoder &e, const QwenModelConfig &config,
                            U32 max_context, U32 t, Ref index_qk, Ref raw,
                            Ref pooled, Ref q_norm, Ref k_norm, Ref index_query,
                            Ref index_scores, Ref index_selected,
                            std::optional<U32> tw, std::optional<U32> pw,
                            Ref yarn_table = {}) {
  const U32 nh = config.indexer_n_heads, d = config.indexer_head_dim,
            ratio = config.indexer_compress_ratio;
  const U32 budget = U32(config.indexer_budget);
  const U32 topk = budget / ratio;
  const U32 max_blocks = max_context / ratio;
  const auto params =
      words({t, 0, nh, d, ratio, topk, max_blocks,
             U32(std::llround(config.head_dim * config.partial_rotary_factor)),
             word(float(config.rms_norm_eps)), word(float(config.rope_theta))});

  const U32 env = e.profile.context_envelope;
  const bool skip_select =
      (budget > 0U) && ((env > 0U && env <= budget) || (max_context <= budget));
  if (skip_select) {
    // Context is guaranteed <= indexer_budget (100% dense causal): keep index_raw
    // and index_pooled up-to-date in 1 fused dispatch while skipping query,
    // scores, and top-k selection entirely (-48 dispatches across 12 QSA layers).
    if (yarn_table.buffer != nullptr) {
      auto &app_pool = e.emit(
          "qwen_forward", "qwen4_index_append_pool_yarn",
          {.width = 32, .height = t}, {.width = 32},
          {index_qk, k_norm, raw, pooled, yarn_table});
      return e.dynamic(app_pool, 5, params, tw, pw);
    }
    auto &app_pool =
        e.emit("qwen_forward", "qwen4_index_append_pool",
               {.width = 32, .height = t}, {.width = 32},
               {index_qk, k_norm, raw, pooled});
    return e.dynamic(app_pool, 4, params, tw, pw);
  }

  // Long/dynamic context: fuse append + query + pool into 1 dispatch, then run
  // multi-TG vectorized scoring + parallel 256-thread prefix-sum selection.
  if (yarn_table.buffer != nullptr) {
    auto &prep = e.emit(
        "qwen_forward", "qwen4_index_prep_yarn",
        {.width = 32, .height = U64(t) * (nh + 1U)}, {.width = 32},
        {index_qk, q_norm, k_norm, raw, pooled, index_query, yarn_table});
    e.dynamic(prep, 7, params, tw, pw);
  } else {
    auto &prep = e.emit(
        "qwen_forward", "qwen4_index_prep",
        {.width = 32, .height = U64(t) * (nh + 1U)}, {.width = 32},
        {index_qk, q_norm, k_norm, raw, pooled, index_query});
    e.dynamic(prep, 6, params, tw, pw);
  }

  const U32 active_blocks =
      (env > 0U && env < max_context) ? (env / ratio) : max_blocks;
  const U32 max_useful_tgs = std::max<U32>(1U, (active_blocks + 7U) / 8U);
  const U32 target_tgs_per_tok = (t <= 1U)    ? 80U
                                 : (t <= 4U)  ? 32U
                                 : (t <= 8U)  ? 16U
                                 : (t <= 32U) ? 4U
                                              : 1U;
  const U32 score_tgs = std::clamp<U32>(target_tgs_per_tok, 1U,
                                        std::min<U32>(128U, max_useful_tgs));
  auto &scores = e.emit("qwen_forward", "qwen4_index_scores",
                        {.width = U64(score_tgs) * 256U, .height = t},
                        {.width = 256}, {index_query, pooled, index_scores});
  e.dynamic(scores, 3, params, tw, pw);

  auto &select =
      e.emit("qwen_forward", "qwen4_index_select", {.width = 256, .height = t},
             {.width = 256}, {index_scores, index_selected});
  return e.dynamic(select, 2, params, tw, pw);
}

// Emits high-occupancy zero-barrier vectorized QSA attention (head_dim == 256):
// - Split-KV decode/verify when base TGs < 64 and split workspace fits (64..128
//   TGs across 80-core M5 Ultra, all 12 Q-heads/TG, zero inner barriers).
// - Single-pass 12-Q-head/TG block-sparse vectorized prefill otherwise.
// kv_mode: 0 = BF16, 1 = Affine4 head-major (legacy), 2 = Affine4 planar (NAX).
inline std::vector<U64> emit_qwen4_sparse_attention_hd256(
    Encoder &e, const QwenModelConfig &c, U32 t, U32 kv_mode, Ref q_ref,
    Ref gate_ref, Ref state_k, Ref state_v, Ref mix_ref, Ref table_ref,
    Ref selected_ref, Ref split_max, Ref split_sum, Ref split_output,
    std::vector<std::byte> params, std::optional<U32> tok_word,
    std::optional<U32> pos_word, U32 gpu_cores = 80U,
    bool allow_split = true) {
  const U32 qh = U32(c.num_attention_heads);
  const U32 kvh = U32(c.num_key_value_heads);
  const U32 gqa = qh / kvh;
  const U32 tgs_per_kv = (gqa + 11U) / 12U;
  const U32 tgs_per_tok = kvh * tgs_per_kv;
  const U32 num_sg = std::min<U32>(4U, (std::min<U32>(12U, gqa) + 2U) / 3U);
  const U32 tg_threads = std::max<U32>(1U, num_sg) * 32U;
  const U32 ratio = U32(c.indexer_compress_ratio);
  const U32 topk = U32(c.indexer_budget / c.indexer_compress_ratio);
  const U64 base_tgs = U64(t) * U64(tgs_per_tok);

  U32 qsa_splits = 1U;
  if (allow_split && base_tgs < 64ULL && split_max.buffer != nullptr &&
      split_sum.buffer != nullptr && split_output.buffer != nullptr) {
    const U64 meta_unit = U64(t) * U64(qh) * 4ULL;
    const U64 out_unit = U64(t) * U64(qh) * 256ULL * 2ULL; // normalized half4 partials
    const U64 max_meta = std::min(split_max.bytes, split_sum.bytes) / meta_unit;
    const U64 max_out = split_output.bytes / out_unit;
    const U32 max_fit = U32(std::min<U64>({max_meta, max_out, 64ULL}));
    const U32 target_tgs = std::max<U32>(64U, gpu_cores);
    const U32 target_splits =
        U32((U64(target_tgs) + base_tgs - 1ULL) / base_tgs);
    qsa_splits = std::min({target_splits, max_fit, std::max<U32>(1U, topk)});
  }

  std::vector<U64> param_offsets;
  if (qsa_splits >= 2U) {
    const char *partial_fn =
        (kv_mode == 2U)
            ? "qwen4_sparse_attention_split_partial_affine4_planar_hd256"
            : (kv_mode == 1U)
                  ? "qwen4_sparse_attention_split_partial_affine4_legacy_hd256"
                  : "qwen4_sparse_attention_split_partial_bf16_hd256";
    auto &partial = e.emit(
        "qwen_forward", partial_fn,
        {.width = U64(qsa_splits) * U64(tg_threads), .height = base_tgs},
        {.width = tg_threads},
        {q_ref, state_k, state_v, split_max, split_sum, split_output, table_ref,
         selected_ref});
    param_offsets.push_back(e.dynamic(partial, 8, params, tok_word, pos_word));
    e.constant(partial, 9, words({ratio, topk, kv_mode, qsa_splits}));

    auto &merge = e.emit(
        "qwen_forward", "qwen4_sparse_attention_split_merge_hd256",
        {.width = 128U, .height = U64(t) * U64(qh)}, {.width = 128U},
        {gate_ref, split_max, split_sum, split_output, mix_ref});
    param_offsets.push_back(
        e.dynamic(merge, 5, std::move(params), tok_word, pos_word));
    e.constant(merge, 6, words({ratio, topk, kv_mode, qsa_splits}));

    if (e.profile.context_envelope > 0U) {
      e.profile.split_attention = true;
    }
    e.profile.split_count = qsa_splits;
    e.profile.split_workspace_bytes =
        U64(t) * U64(qh) * U64(qsa_splits) * (8ULL + 256ULL * 2ULL);
    e.profile.attention_kernel = partial_fn;
    e.profile.attention_grid = partial.grid;
    e.profile.attention_merge_kernel =
        "qwen4_sparse_attention_split_merge_hd256";
    e.profile.attention_merge_grid = merge.grid;
    return param_offsets;
  }

  const char *prefill_fn =
      (kv_mode == 2U)
          ? "qwen4_sparse_attention_prefill_affine4_planar_hd256"
          : (kv_mode == 1U)
                ? "qwen4_sparse_attention_prefill_affine4_legacy_hd256"
                : "qwen4_sparse_attention_prefill_bf16_hd256";
  auto &att = e.emit(
      "qwen_forward", prefill_fn,
      {.width = tg_threads, .height = base_tgs}, {.width = tg_threads},
      {q_ref, gate_ref, state_k, state_v, mix_ref, table_ref, selected_ref});
  param_offsets.push_back(
      e.dynamic(att, 7, std::move(params), tok_word, pos_word));
  e.constant(att, 8, words({ratio, topk, kv_mode, 1U}));
  e.profile.attention_kernel = prefill_fn;
  e.profile.attention_grid = att.grid;
  return param_offsets;
}
} // namespace omlx::m5::detail::forward
