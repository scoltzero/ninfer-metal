#include "omlx_m5/qwen_memory.h"
#include "omlx_m5/kv_page_pool.h"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace omlx::m5 {
namespace {
using U32 = std::uint32_t;
using U64 = std::uint64_t;

U64 add(U64 a, U64 b) {
  if (b > std::numeric_limits<U64>::max() - a)
    throw std::overflow_error("Qwen memory size overflow");
  return a + b;
}
U64 multiply(U64 a, U64 b) {
  if (a && b > std::numeric_limits<U64>::max() / a)
    throw std::overflow_error("Qwen memory geometry overflow");
  return a * b;
}
U64 positive(std::int32_t value) {
  if (value <= 0)
    throw std::invalid_argument("Qwen memory dimension must be positive");
  return U64(value);
}

U32 resolve_feature_ring_rows(U32 max_context, U32 requested_ring_rows) {
  if (requested_ring_rows != 0) {
    if (requested_ring_rows > (1U << 30))
      throw std::invalid_argument("Qwen feature_ring_rows overflow");
    return std::max<U32>(std::bit_ceil(requested_ring_rows), 64U);
  }
  const U32 clamped = std::min<U32>(max_context, 4096U);
  return std::max<U32>(std::bit_ceil(clamped), 64U);
}

// Opt-in IEEE FP16 (`half`) GDN recurrent state storage (`OMLX_M5_GDN_STATE_DTYPE=fp16`).
// Default is FP32 until the 32K long-context promotion gate passes. BF16 is strictly banned.
bool gdn_state_fp16_enabled() noexcept {
  if (const char *env = std::getenv("OMLX_M5_GDN_STATE_DTYPE")) {
    const std::string_view sv(env);
    return sv == "fp16" || sv == "FP16" || sv == "f16" || sv == "F16" ||
           sv == "half" || sv == "HALF";
  }
  return false;
}
} // namespace

U64 QwenForwardMemoryPlan::buffer_bytes() const {
  return add(workspace_bytes, state_bytes);
}

QwenForwardMemoryPlan
plan_qwen_forward_memory(const QwenModelConfig &c, U32 max_context,
                         U32 feature_count, bool inspect_routes,
                         bool speculative, bool split_attention,
                         bool position_sampling, bool exact_attention,
                         bool inspect_tensors, U32 feature_ring_rows,
                         U32 workspace_rows, bool affine4_kv,
                         U32 kv_pool_pages, bool flash_nax_prefill,
                         bool enable_w4a8_workspace,
                         bool enable_minference_workspace,
                         bool enable_sage2_kv_workspace,
                         bool enable_w4a4_workspace,
                         bool allow_decoupled_kv_pool) {
  const bool has_gdn = c.linear_attention_layers() > 0;
  const bool has_mla = c.mla_attention_layers() > 0;
  // [MODEL:Qwen3.8-Flash-Next] Allow 8192-row primary prefill workspace for E=512, H=2560.
  const bool is_flash_next =
      c.is_qwen4_exp && c.hidden_size == 2560 && c.num_experts == 512;
  // [MODEL:Qwen3.8-27B] Allow 8192-row primary prefill workspace for Dense 27B (H=5120, 64L, F=17408).
  const bool is_q27b_dense =
      !c.is_qwen4_exp && c.num_experts == 0 && c.hidden_size == 5120 &&
      c.num_hidden_layers == 64 && c.intermediate_size == 17408;
  // [MODEL:Muse-Glimmer-1.5-30B] Allow 8192-row primary prefill workspace (H=6656, 52L, F=19968).
  const bool is_muse15_30b = c.is_muse_glimmer_15_30b();
  const U32 max_ws_rows =
      (is_flash_next || is_q27b_dense || is_muse15_30b)
          ? 8192U
          : (c.num_experts > 1 ? 4096U : 2048U);
  if (max_context == 0 || workspace_rows == 0 || workspace_rows > max_ws_rows ||
      c.num_hidden_layers <= 0 ||
      c.layer_types.size() != std::size_t(c.num_hidden_layers) ||
      feature_count > U32(c.num_hidden_layers) ||
      (has_gdn && c.linear_conv_kernel_dim <= 1) ||
      (has_mla &&
       (c.kv_lora_rank <= 0 || c.qk_nope_head_dim <= 0 ||
        c.qk_rope_head_dim <= 0 || c.v_head_dim <= 0)))
    throw std::invalid_argument(
        "Qwen memory context/layer geometry is invalid");
  const U64 h = positive(c.hidden_size), f = positive(c.intermediate_size);
  const U64 dense_f =
      c.dense_intermediate_size > 0 ? positive(c.dense_intermediate_size) : f;
  const U64 v = positive(c.vocab_size);
  const U64 mla_q =
      has_mla ? multiply(positive(c.num_attention_heads),
                         add(positive(c.qk_nope_head_dim),
                             positive(c.qk_rope_head_dim)))
              : 0ULL;
  const U64 mla_v =
      has_mla ? multiply(positive(c.num_attention_heads), positive(c.v_head_dim))
              : 0ULL;
  const U64 mla_q_lat =
      (has_mla && c.q_lora_rank > 0) ? positive(c.q_lora_rank) : 0ULL;
  const U64 mla_kv_rank = has_mla ? positive(c.kv_lora_rank) : 0ULL;
  const U64 mla_latent =
      has_mla ? add(mla_kv_rank, positive(c.qk_rope_head_dim)) : 0ULL;
  const U64 mla_kv_b_out =
      has_mla ? multiply(positive(c.num_attention_heads),
                         add(positive(c.qk_nope_head_dim),
                             positive(c.v_head_dim)))
              : 0ULL;
  const U64 mla_h_latent =
      has_mla ? multiply(positive(c.num_attention_heads), mla_kv_rank) : 0ULL;
  const U64 q = std::max(
      multiply(positive(c.num_attention_heads), positive(c.head_dim)),
      std::max(mla_q, mla_v));
  const U64 q_out = c.has_attn_output_gate ? multiply(q, 2) : q;
  const U64 kv =
      multiply(positive(c.num_key_value_heads), positive(c.head_dim));
  const U64 gk = has_gdn ? multiply(positive(c.linear_num_key_heads),
                                    positive(c.linear_key_head_dim))
                         : 0ULL;
  const U64 gv = has_gdn ? multiply(positive(c.linear_num_value_heads),
                                    positive(c.linear_value_head_dim))
                         : 0ULL;
  const U64 conv = has_gdn ? add(multiply(gk, 2), gv) : 0ULL;
  const U64 shared_f =
      (c.num_experts > 0 && c.shared_expert_intermediate_size > 0)
          ? positive(c.shared_expert_intermediate_size)
          : 0ULL;
  const U64 assignments = c.num_experts ? positive(c.num_experts_per_token) : 1;
  const U64 feature_width = feature_count ? multiply(h, feature_count) : 0;
  const U64 width = std::max({h, f, dense_f, q_out, kv, conv, gv, shared_f,
                              feature_width, mla_q_lat, mla_latent,
                              mla_kv_b_out, mla_h_latent});
  const U32 ring_rows = (speculative && feature_count)
                            ? resolve_feature_ring_rows(max_context,
                                                        feature_ring_rows)
                            : 0U;
  // Enforce element-count bounds across per-chunk workspaces and cyclic feature_history.
  if (width > U64(std::numeric_limits<std::int32_t>::max()) ||
      multiply(std::max(multiply(width, assignments), v), workspace_rows) >
          UINT32_MAX ||
      (ring_rows && multiply(feature_width, ring_rows) > UINT32_MAX))
    throw std::overflow_error("Qwen execution exceeds Metal element indexing");

  QwenForwardMemoryPlan plan;
  plan.feature_ring_rows = ring_rows;
  plan.workspace_rows = workspace_rows;
  const auto append = [&](std::string name, U64 bytes, bool state = false,
                          bool clear_on_reset = false) {
    if (!bytes)
      throw std::invalid_argument("empty Qwen allocation");
    auto &total = state ? plan.state_bytes : plan.workspace_bytes;
    total = add(total, bytes);
    plan.largest_buffer_bytes = std::max(plan.largest_buffer_bytes, bytes);
    plan.buffers.push_back({std::move(name), bytes, state, clear_on_reset});
  };
  const auto tensor = [&](std::string name, U64 columns, U64 rows = 0,
                          U64 element_bytes = 2) {
    const U64 actual_rows = rows ? rows : U64(workspace_rows);
    append(std::move(name),
           multiply(multiply(actual_rows, columns), element_bytes));
  };
  tensor("token_ids", 1, workspace_rows, 4);
  tensor("hidden", h);
  tensor("norm", h);
  if (c.is_qwen4_exp) {
    const U64 width = multiply(h, positive(c.hc_count));
    for (auto name : {"hc_hidden", "hc_normed", "hc_up"})
      tensor(name, width);
    const bool need_qsa_index =
        c.indexer_compress_ratio > 0 && c.indexer_head_dim > 0 &&
        c.indexer_n_heads > 0 &&
        ((max_context / c.indexer_compress_ratio >
          U32(c.indexer_budget / c.indexer_compress_ratio)) ||
         allow_decoupled_kv_pool);
    if (need_qsa_index) {
      static constexpr U64 kQsaIndexRawRingTokens = 64ULL;
      const U64 d = positive(c.indexer_head_dim),
                nh = positive(c.indexer_n_heads);
      const U64 blocks =
          std::max<U64>(1ULL, U64(max_context / c.indexer_compress_ratio));
      const U64 topk = std::max<U64>(
          1ULL, U64(c.indexer_budget / c.indexer_compress_ratio));
      tensor("index_qk", multiply(nh + 1, d));
      tensor("index_query", multiply(nh, d));
      if (feature_count)
        tensor("index_taps", topk, feature_count, 4);
      tensor("index_scores", blocks, 0, 4);
      tensor("index_selected", topk, 0, 4);
      for (int layer = 0; layer < c.num_hidden_layers; ++layer) {
        if (c.layer_types[layer] != LayerType::full_attention)
          continue;
        const auto pre = "index." + std::to_string(layer) + ".";
        append(pre + "raw", multiply(kQsaIndexRawRingTokens * 2ULL, d), true,
               true);
        append(pre + "pooled", multiply(blocks * 2, d), true, true);
      }
    }
    tensor("hc_down", positive(c.hc_lowrank));
    tensor("hc_inject", multiply(positive(c.hc_count), 2ULL));
    if (!c.ple_layer_ids.empty()) {
      tensor("ple_embed", positive(c.ple_embed_dim));
      tensor("ple_key", width);
      tensor("ple_value", h);
      const U64 heads =
          multiply(positive(c.ngram_size - 1), positive(c.heads_per_ngram));
      const U64 ring = (c.ple_conv_kernel_size - 1ULL) * c.ngram_size + 32;
      for (const auto layer : c.ple_layer_ids) {
        const auto pre = "ple." + std::to_string(layer) + ".";
        tensor(pre + "indices", heads, 0, 8);
        tensor(pre + "codes",
               positive(c.ple_embed_dim) + positive(c.ple_embed_dim) / 8ULL, 0,
               1);
        tensor(pre + "scales", positive(c.ple_embed_dim) / 32);
        tensor(pre + "biases", positive(c.ple_embed_dim) / 32);
        append(pre + "conv_state", multiply(multiply(width, ring), 2), true,
               true);
      }
      append("ple_tokens", multiply(max_context, 4), true, true);
    }
  }
  tensor("query", q_out);
  tensor("key", kv);
  tensor("value", kv);
  if (has_gdn) {
    tensor("qkv", conv);
    tensor("z", gv);
    tensor("a", positive(c.linear_num_value_heads));
    tensor("b", positive(c.linear_num_value_heads));
    tensor("convolved", conv);
    tensor("recurrent", gv);
  }
  if (has_mla) {
    if (mla_q_lat > 0) {
      tensor("mla_q_lat", mla_q_lat);
    }
    tensor("mla_kv_a", mla_latent);
    tensor("mla_c_kv", mla_kv_rank);
    tensor("mla_kv_b_out", mla_kv_b_out);
    tensor("mla_q_abs", mla_h_latent);
    tensor("mla_latent_ctx", mla_h_latent);
  }
  tensor("mixer", std::max({q, gv, mla_v}));
  const U64 logical_pages = (U64(max_context) + 63ULL) / 64ULL;
  const U32 physical_pages = [&]() -> U32 {
    if (allow_decoupled_kv_pool && kv_pool_pages > 0U) {
      return kv_pool_pages;
    }
    if (logical_pages + 1 > UINT32_MAX)
      throw std::overflow_error("Qwen KV physical page count overflow");
    const U32 min_pages = U32(logical_pages + 1);
    return kv_pool_pages ? std::max<U32>(min_pages, kv_pool_pages) : min_pages;
  }();
  const bool decoupled_pool =
      allow_decoupled_kv_pool && kv_pool_pages > 0U &&
      U64(physical_pages) < logical_pages;
  const U64 effective_kv_tokens =
      decoupled_pool
          ? std::min<U64>(U64(max_context), multiply(U64(physical_pages), 64ULL))
          : U64(max_context);
  if (split_attention) {
    const bool strict_two_pass_attn = []() {
      const char *val = std::getenv("OMLX_M5_STRICT_TWO_PASS_ATTN");
      if (!val)
        return false;
      const std::string_view sv(val);
      return sv == "1" || sv == "true" || sv == "TRUE" || sv == "on" ||
             sv == "ON";
    }();
    const bool bf16_two_pass =
        !c.is_qwen4_exp && exact_attention && !affine4_kv &&
        strict_two_pass_attn;
    const U64 raw_splits = (effective_kv_tokens + 511ULL) / 512ULL;
    U64 max_splits =
        (!affine4_kv && !bf16_two_pass) ? std::min<U64>(256ULL, raw_splits)
                                        : raw_splits;
    if (c.is_qwen4_exp && !affine4_kv && effective_kv_tokens > 4ULL) {
      max_splits = std::max<U64>(max_splits, 8ULL);
    }
    // [MODEL:Muse-Glimmer-1.5-30B] Stage 3: Ensure >= 64 splits so 2-KV-head
    // NAX Split-KV saturates all 80 M5 Ultra GPU cores even at short context.
    if (c.is_muse_glimmer) {
      max_splits = std::max<U64>(max_splits, 64ULL);
    }
    // [MODEL:Qwen4-35B-A3B] Stage 6 zero-throughput-cost UMA trim: every Qwen4
    // QSA/split kernel hard-caps max_fit <= 64 splits, and secondary slots have
    // workspace_rows=16, making 512-split x 32-row sizing (~2.02 GiB across 8
    // slots) unreachable over-allocation.
    const bool q4_s10_uma_trim = [&]() noexcept {
      if (!(c.is_qwen4_exp && c.hidden_size == 2048 && c.num_experts == 256)) {
        return false;
      }
      const char *val = std::getenv("OMLX_M5_DISABLE_Q4_S10_UMA_TRIM");
      return !(val != nullptr && std::string_view(val) == "1");
    }();
    if (q4_s10_uma_trim) {
      max_splits = std::min<U64>(max_splits, 64ULL);
    }
    const U64 split_rows = q4_s10_uma_trim
                               ? std::min<U64>(U64(workspace_rows),
                                               speculative ? 32ULL : 8ULL)
                               : (speculative ? 32ULL : 8ULL);
    const U64 records =
        multiply(multiply(split_rows, positive(c.num_attention_heads)),
                 max_splits);
    append("attention_split_max", multiply(records, 4));
    if (!bf16_two_pass) {
      append("attention_split_sum", multiply(records, 4));
      U64 split_out_bytes =
          multiply(multiply(records, positive(c.head_dim)), 4);
      if ((affine4_kv || is_muse15_30b) && (c.head_dim == 256 || c.head_dim == 128) &&
          c.num_key_value_heads > 0) {
        const auto align256 = [](U64 x) { return (x + 255ULL) & ~255ULL; };
        const U64 qh = positive(c.num_attention_heads);
        const U64 kvh = positive(c.num_key_value_heads);
        const U64 hd = positive(c.head_dim);
        const U64 groups = hd / 128ULL;
        const U64 repeat = std::max<U64>(1ULL, qh / kvh);
        const U64 n_rblks = (split_rows * repeat + 15ULL) / 16ULL;
        const U64 r_stride = n_rblks * 16ULL;
        const U64 partial_half = multiply(multiply(records, hd), 2ULL);
        const U64 q_half =
            multiply(kvh, multiply(groups * r_stride, 128ULL * 2ULL));
        const U64 q_sum = multiply(kvh, multiply(groups * r_stride, 4ULL));
        const U64 a4_need =
            add(align256(add(align256(partial_half), q_half)), q_sum);
        split_out_bytes = std::max(split_out_bytes, a4_need);
      }
      append("attention_split_output", split_out_bytes);
    }
  }
  if ((exact_attention || affine4_kv || flash_nax_prefill) &&
      c.full_attention_layers() > 0)
    tensor("attention_positions", 1, workspace_rows, 4);
  tensor("delta", h);
  const U64 mlp_buf_cols = std::max({multiply(f, assignments), shared_f, dense_f});
  tensor("gate", mlp_buf_cols);
  tensor("up", mlp_buf_cols);
  tensor("product", mlp_buf_cols);
  tensor("sums", (width + 31) / 32, U64(workspace_rows) * assignments, 4);
  if (c.num_experts) {
    tensor("router", positive(c.num_experts));
    tensor("route_ids", assignments, workspace_rows, 4);
    tensor("route_scores", assignments);
    if (c.is_qwen4_exp)
      tensor("qwen4_unit_scores", assignments);
    tensor("expert_output", h, U64(workspace_rows) * assignments);
    tensor("routed", h);
    if (shared_f > 0) {
      tensor("shared", h);
      if (c.has_shared_expert_gate)
        tensor("shared_gate", 1);
    }
  }
  const U64 max_logits_rows =
      inspect_tensors
          ? U64(workspace_rows)
          : std::min<U64>(workspace_rows, speculative ? 32ULL : 8ULL);
  tensor("logits", v, max_logits_rows);
  tensor("last_logits", v, 1);
  tensor("sampled", 1, 1, position_sampling ? 8 : 4);
  if (position_sampling) {
    tensor("position_sample_ids", kMaxGpuTopK, 1, 4);
    tensor("position_sample_scores", kMaxGpuTopK, 1, 4);
  }
  if (feature_count)
    tensor("features", multiply(h, feature_count));
  if (inspect_routes && c.num_experts) {
    tensor("route_trace", multiply(c.num_hidden_layers, assignments),
           workspace_rows, 4);
    tensor("router_logits_trace", multiply(c.num_hidden_layers, c.num_experts));
    tensor("router_scores_trace", multiply(c.num_hidden_layers, assignments));
  }
  if (ring_rows)
    tensor("feature_history", multiply(h, feature_count), ring_rows);
  if (workspace_rows >= 64U && c.linear_attention_layers() > 0 &&
      c.linear_key_head_dim == 128 && c.linear_value_head_dim == 128) {
    const U64 max_chunks = (U64(workspace_rows) + 63ULL) / 64ULL;
    const U64 qk_bytes =
        multiply(multiply(max_chunks, positive(c.linear_num_key_heads)),
                 2ULL * 64ULL * 128ULL * 2ULL);
    const U64 ctrl_bytes =
        multiply(multiply(max_chunks, positive(c.linear_num_value_heads)),
                 33536ULL);
    append("qwen.workspace.gdn_chunk", add(qk_bytes, ctrl_bytes));
  }
  if (enable_w4a8_workspace) {
    const U64 a8_mp = ((U64(workspace_rows) + 63ULL) / 64ULL) * 64ULL;
    const U64 hc_w =
        c.is_qwen4_exp ? multiply(h, positive(c.hc_count)) : 0ULL;
    const U64 ple_d =
        (c.is_qwen4_exp && !c.ple_layer_ids.empty())
            ? positive(c.ple_embed_dim)
            : 0ULL;
    const U64 raw_max_k = std::max({h, q, gv, f, dense_f, shared_f, mla_q_lat,
                                    mla_kv_rank, mla_v, hc_w, ple_d});
    const U64 a8_k = ((raw_max_k + 63ULL) / 64ULL) * 64ULL;
    const U64 a8_groups = a8_k / 64ULL;
    append("a8_qa", multiply(a8_mp, a8_k));
    append("a8_sa", multiply(multiply(a8_groups, a8_mp), 4ULL));
    append("a8_ra", multiply(multiply(a8_groups, a8_mp), 4ULL));
  }
  if (enable_w4a4_workspace) {
    const U64 a4_mp = ((U64(workspace_rows) + 63ULL) / 64ULL) * 64ULL;
    const U64 hc_w =
        c.is_qwen4_exp ? multiply(h, positive(c.hc_count)) : 0ULL;
    const U64 ple_d =
        (c.is_qwen4_exp && !c.ple_layer_ids.empty())
            ? positive(c.ple_embed_dim)
            : 0ULL;
    const U64 raw_max_k = std::max({h, q, gv, f, dense_f, shared_f, mla_q_lat,
                                    mla_kv_rank, mla_v, hc_w, ple_d});
    const U64 a4_k = ((raw_max_k + 127ULL) / 128ULL) * 128ULL;
    const U64 a4_tiles_m = a4_mp / 16ULL;
    const U64 a4_tiles_k = a4_k / 128ULL;
    append("w4a4_codes", multiply(multiply(a4_tiles_m, a4_tiles_k), 1024ULL));
    append("w4a4_scales", multiply(multiply(a4_tiles_m, a4_tiles_k), 64ULL));
  }
  if (enable_minference_workspace && c.full_attention_layers() > 0 &&
      c.head_dim == 256) {
    const U64 qh = positive(c.num_attention_heads);
    const U64 kvh = positive(c.num_key_value_heads);
    const U64 repeat = std::max<U64>(1ULL, qh / kvh);
    const auto q_blocks_for = [&](U64 t_tier, U64 wm_tier) -> U64 {
      const U64 eff_t = std::min<U64>(U64(workspace_rows), t_tier);
      const U64 bm_tok = std::max<U64>(1ULL, (wm_tier * 16ULL) / repeat);
      return std::max<U64>(1ULL, (eff_t + bm_tok - 1ULL) / bm_tok);
    };
    const U64 max_kv_blocks =
        std::min<U64>(8192ULL,
                      std::max<U64>(128ULL, (effective_kv_tokens + 31ULL) / 32ULL));
    const U64 max_q_blocks = q_blocks_for(U64(workspace_rows), 2ULL);
    const U64 split_count =
        std::clamp<U64>((max_kv_blocks + 127ULL) / 128ULL, 1ULL, 64ULL);
    const auto align256 = [](U64 x) { return (x + 255ULL) & ~255ULL; };
    U64 cursor = 0;
    const auto add_sub = [&](U64 nbytes) {
      cursor = align256(add(cursor, std::max<U64>(256ULL, nbytes)));
    };
    const U64 probe_rows = multiply(64ULL, qh);
    add_sub(multiply(multiply(probe_rows, split_count), 4ULL));
    add_sub(multiply(multiply(probe_rows, split_count), 4ULL));
    add_sub(multiply(probe_rows, 4ULL));
    add_sub(multiply(probe_rows, 4ULL));
    add_sub(multiply(multiply(kvh, max_kv_blocks), 4ULL));
    add_sub(multiply(multiply(kvh, max_kv_blocks), 4ULL));
    add_sub(multiply(multiply(kvh, 256ULL), 2ULL));
    add_sub(multiply(multiply(kvh, 256ULL), 2ULL));
    add_sub(multiply(multiply(kvh, 2ULL), 4ULL));
    add_sub(multiply(multiply(multiply(kvh, max_q_blocks), 512ULL), 2ULL));
    add_sub(multiply(multiply(kvh, max_q_blocks), 4ULL));
    append("minference_scratch", cursor);
  }
  if (enable_sage2_kv_workspace && c.full_attention_layers() > 0 &&
      c.head_dim == 256) {
    const auto align256 = [](U64 x) noexcept { return (x + 255ULL) & ~255ULL; };
    const U64 kvh = positive(c.num_key_value_heads);
    const U64 sage2_kv_tokens =
        (c.is_qwen4_exp && c.indexer_budget > 0)
            ? std::min<U64>(effective_kv_tokens, U64(c.indexer_budget))
            : effective_kv_tokens;
    const U64 max_kv_blocks =
        std::max<U64>(1ULL, (sage2_kv_tokens + 31ULL) / 32ULL);
    const U64 pad_kv_blocks = (max_kv_blocks + 15ULL) & ~15ULL;
    const U64 k_int8_bytes =
        align256(multiply(multiply(kvh, max_kv_blocks), 4ULL * 32ULL * 64ULL));
    const U64 mu_k_bytes =
        align256(multiply(multiply(kvh, pad_kv_blocks), 4ULL * 64ULL * 4ULL));
    const U64 s_k_bytes =
        align256(multiply(multiply(kvh, max_kv_blocks), 4ULL * 32ULL * 4ULL));
    const U64 total_sage2_kv_bytes =
        add(add(add(k_int8_bytes, mu_k_bytes), s_k_bytes), 256ULL);
    plan.sage2_kv_workspace_bytes = total_sage2_kv_bytes;
    append("sage2_kv_ws", total_sage2_kv_bytes);
  }
  append("zero", 256);
  append("argmax_partials", 1024ULL);
  append("rms_sq_buf",
         std::max<U64>(
             16384ULL,
             multiply(add(multiply(U64(c.num_hidden_layers), 2ULL), 16ULL),
                      128ULL)));
  append("moe_tg_done_buf",
         std::max<U64>(512ULL,
                       multiply(add(U64(c.num_hidden_layers), 16ULL), 32ULL)));
  if (c.full_attention_layers() > 0 || (has_mla && decoupled_pool))
    append("kv_page_table", multiply(logical_pages, 4), true);
  const KvStorageFormat kv_fmt =
      affine4_kv ? KvStorageFormat::Affine4Group128 : KvStorageFormat::BFloat16;
  for (U32 layer = 0; layer < c.layer_types.size(); ++layer) {
    const auto prefix = "state." + std::to_string(layer);
    if (c.layer_types[layer] == LayerType::full_attention) {
      const U64 kv_bytes =
          kv_slab_bytes(kv_fmt, physical_pages, 64U,
                        U32(positive(c.num_key_value_heads)),
                        U32(positive(c.head_dim)));
      append(prefix + ".0", kv_bytes, true);
      append(prefix + ".1", kv_bytes, true);
    } else if (c.layer_types[layer] == LayerType::mla_attention) {
      const U64 mla_cache_bytes =
          decoupled_pool
              ? multiply(multiply(U64(physical_pages), 64ULL),
                         multiply(mla_latent, 2ULL))
              : multiply(multiply(U64(max_context), mla_latent), 2ULL);
      append(prefix + ".0", mla_cache_bytes, true, true);
      append(prefix + ".1", 256ULL, true, true);
    } else {
      const U64 gdn_state_elem_bytes = gdn_state_fp16_enabled() ? 2ULL : 4ULL;
      append(prefix + ".0",
             multiply(multiply(gv, positive(c.linear_key_head_dim)),
                      gdn_state_elem_bytes),
             true, true);
      append(prefix + ".1",
             multiply(multiply(c.linear_conv_kernel_dim - 1, conv), 2), true,
             true);
      if (speculative) {
        // Dead write-only `.scratch` (151 MiB/slot) eliminated: verify reads
        // `state.0` as `device const float*` without mutating it.
        append(prefix + ".history",
               multiply(multiply(c.linear_conv_kernel_dim - 1, conv), 2));
        tensor(prefix + ".qkv", conv, 32);
        tensor(prefix + ".keys", gk, 32, 4);
        tensor(prefix + ".decays", c.linear_num_value_heads, 32, 4);
        tensor(prefix + ".deltas", gv, 32, 4);
      }
    }
  }
  return plan;
}

QwenLoadBudget qwen_load_budget(U64 weight_bytes,
                                const QwenForwardMemoryPlan &plan,
                                U64 recommended_bytes, U64 allocated_bytes) {
  QwenLoadBudget result;
  result.required_bytes =
      add(add(weight_bytes, plan.buffer_bytes()), result.runtime_reserve_bytes);
  result.available_bytes = recommended_bytes > allocated_bytes
                               ? recommended_bytes - allocated_bytes
                               : 0;
  result.fits = result.required_bytes <= result.available_bytes;
  return result;
}
} // namespace omlx::m5
