#pragma once
#include "forward_plan.h"
#include "omlx_m5/model_config.h"
#include <cmath>

namespace omlx::m5::detail::forward {
inline U64 emit_qwen4_index(Encoder &e, const QwenModelConfig &config,
                            U32 max_context, U32 t, Ref index_qk, Ref raw,
                            Ref pooled, Ref q_norm, Ref k_norm, Ref index_query,
                            Ref index_scores, Ref index_selected,
                            std::optional<U32> tw, std::optional<U32> pw,
                            Ref yarn_table = {}) {
  const U32 nh = config.indexer_n_heads, d = config.indexer_head_dim,
            ratio = config.indexer_compress_ratio;
  const auto params =
      words({t, 0, nh, d, ratio, U32(config.indexer_budget) / ratio,
             max_context / ratio,
             U32(std::llround(config.head_dim * config.partial_rotary_factor)),
             word(float(config.rms_norm_eps)), word(float(config.rope_theta))});
  auto &app = e.emit("qwen_forward", "qwen4_index_append",
                     {.width = U64(t) * d}, {.width = 128}, {index_qk, raw});
  e.dynamic(app, 2, params, tw, pw);
  if (yarn_table.buffer != nullptr) {
    auto &query = e.emit("qwen_forward", "qwen4_index_query_yarn",
                         {.width = 32, .height = U64(t) * nh}, {.width = 32},
                         {index_qk, q_norm, index_query, yarn_table});
    e.dynamic(query, 4, params, tw, pw);
    auto &pool =
        e.emit("qwen_forward", "qwen4_index_pool_yarn", {.width = 32, .height = t},
               {.width = 32}, {raw, k_norm, pooled, yarn_table});
    e.dynamic(pool, 4, params, tw, pw);
  } else {
    auto &query = e.emit("qwen_forward", "qwen4_index_query",
                         {.width = 32, .height = U64(t) * nh}, {.width = 32},
                         {index_qk, q_norm, index_query});
    e.dynamic(query, 3, params, tw, pw);
    auto &pool =
        e.emit("qwen_forward", "qwen4_index_pool", {.width = 32, .height = t},
               {.width = 32}, {raw, k_norm, pooled});
    e.dynamic(pool, 3, params, tw, pw);
  }
  auto &scores =
      e.emit("qwen_forward", "qwen4_index_scores", {.width = 256, .height = t},
             {.width = 256}, {index_query, pooled, index_scores});
  e.dynamic(scores, 3, params, tw, pw);
  auto &select =
      e.emit("qwen_forward", "qwen4_index_select", {.width = 256, .height = t},
             {.width = 256}, {index_scores, index_selected});
  return e.dynamic(select, 2, params, tw, pw);
}
} // namespace omlx::m5::detail::forward
