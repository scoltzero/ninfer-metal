#pragma once
#include "attention_sage2.h"
#include "forward_plan.h"
#include "omlx_m5/model_config.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace omlx::m5::detail::forward {
inline bool qwen4_index_env_enabled(const char *name) {
  const char *v = std::getenv(name);
  return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

inline bool qwen4_index_env_bool(const char *name, bool default_value) {
  const char *v = std::getenv(name);
  if (v == nullptr || v[0] == '\0') {
    return default_value;
  }
  return std::strcmp(v, "0") != 0;
}

inline bool qwen4_qsa_gqa12_bt_enabled(U32 gpu_cores,
                                       bool nax_layout_available = false) noexcept {
  return qwen4_index_env_bool("OMLX_M5_QSA_GQA12_ENABLE_BT",
                              nax_layout_available || gpu_cores >= 64U);
}

inline U32 hc_all_select_grid_tgs_for_cores(U32 phys_cores,
                                            U32 configured_cores,
                                            U32 max_blks = 80u) noexcept {
  if (phys_cores == 0u || max_blks == 0u) {
    return 0u;
  }
  U32 cap = std::min<U32>(phys_cores, std::min<U32>(80u, max_blks));
  if (configured_cores > 0u) {
    cap = std::min<U32>(cap, configured_cores);
  }
  return cap;
}

inline bool hc_nax_r6_grid_eligible(U32 grid_tgs) noexcept {
  // _r6 Phase 1b runs 80 blocks (64 down + 16 inject) and Phase 2 assumes
  // u_blk = tg with tg < 64 (no loop). Launching <64 TGs silently leaves
  // mixed[:, num_tgs*32..2047] unwritten; launching 64 TGs stalls 48/64
  // cores (75% idle) during wave 2 (b=64..79). Only 80-TG grids match 1:1.
  return grid_tgs >= 80u;
}

inline U32 qwen4_qsa_mma_target_tgs(U32 gpu_cores, U32 t, bool high_occ,
                                    bool flash_t1_16sg = false) noexcept {
  if (gpu_cores >= 72U) {
    if (high_occ && !(flash_t1_16sg && t == 1U)) {
      return (t <= 4U) ? 240U : 320U;
    }
    return 80U;
  }
  const U32 cores = std::max<U32>(8U, gpu_cores);
  if (high_occ && !(flash_t1_16sg && t == 1U)) {
    const U32 waves = (t <= 4U) ? 3U : 4U;
    return std::clamp<U32>(cores * waves, 24U, 256U);
  }
  return std::max<U32>(16U, cores);
}

inline U32 qwen4_qsa_split_fused_target_tgs(U32 gpu_cores,
                                            bool short_ctx) noexcept {
  if (gpu_cores >= 72U) {
    return short_ctx ? 128U : 160U;
  }
  const U32 cores = std::max<U32>(8U, gpu_cores);
  if (short_ctx) {
    return (cores >= 56U) ? (cores * 2U) : std::max<U32>(24U, cores);
  }
  return std::max<U32>(32U, cores * 2U);
}

inline U32 qwen4_qsa_split_2pass_target_tgs(U32 gpu_cores) noexcept {
  return (gpu_cores >= 72U) ? std::max<U32>(64U, gpu_cores)
                            : std::max<U32>(20U, gpu_cores);
}

inline U32 qwen4_index_shared_target_tgs(U32 active_blocks,
                                         U32 gpu_cores) noexcept {
  if (gpu_cores >= 72U) {
    return (active_blocks <= 2048U)
               ? std::clamp<U32>(1U + (active_blocks + 7U) / 8U, 16U, 80U)
               : 160U;
  }
  const U32 one_wave = std::max<U32>(16U, gpu_cores);
  return (active_blocks <= 2048U)
             ? std::clamp<U32>(1U + (active_blocks + 7U) / 8U, 16U, one_wave)
             : (one_wave * 2U);
}

inline U32 qwen4_index_t1_multi_target_tgs(U32 max_useful_tgs,
                                           U32 gpu_cores) noexcept {
  const U32 cap = (gpu_cores >= 64U) ? 64U : std::max<U32>(16U, gpu_cores);
  return std::clamp<U32>(max_useful_tgs, std::min<U32>(16U, cap), cap);
}

inline bool q4_index_bf16_scores_enabled(const QwenModelConfig &config,
                                         U32 t) noexcept {
  return config.is_qwen4_exp && config.hidden_size == 2048 &&
         config.num_experts == 256 && t >= 64U &&
         !qwen4_index_env_enabled("OMLX_M5_DISABLE_Q4_PREFILL_RTB") &&
         !qwen4_index_env_enabled("OMLX_M5_DISABLE_Q4_S9_EXACT_G4") &&
         !qwen4_index_env_enabled("OMLX_M5_DISABLE_Q4_S10_INDEXER_BM64") &&
         !qwen4_index_env_enabled("OMLX_M5_DISABLE_Q4_S10_SELECT_BALLOT") &&
         !qwen4_index_env_enabled("OMLX_M5_DISABLE_Q4_INDEX_BF16_SCORES");
}

struct QsaShardSelectScratch {
  Ref hist{};
  Ref meta{};
  Ref cand_scores{};
  Ref cand_ids{};
  Ref cand_cnt{};
  U32 max_rows = 0U;
  U32 max_shards = 0U;
  U32 cand_cap = 0U;
};

inline U64 emit_qwen4_index(Encoder &e, const QwenModelConfig &config,
                            U32 max_context, U32 t, Ref index_qk, Ref raw,
                            Ref pooled, Ref q_norm, Ref k_norm, Ref index_query,
                            Ref index_scores, Ref index_selected,
                            std::optional<U32> tw, std::optional<U32> pw,
                            Ref yarn_table = {}, Ref index_done = {},
                            Ref qsa_pages = {}, Ref kv_page_scores = {},
                            U32 page_tokens = 64U,
                            bool use_route_b_nax = false,
                            bool allow_q4_shared_bt8 = false,
                            Ref mrope_pos_ref = {}, Ref mrope_cfg_ref = {},
                            bool enable_rope_delta = false,
                            std::vector<U64> *rope_delta_offs_out = nullptr,
                            bool mark_used_sage2 = true,
                            bool dense_k_tight = false,
                            const QsaShardSelectScratch *shard_scratch = nullptr,
                            Ref tree_rows_ref = {},
                            Ref tree_k_ref = {},
                            bool force_skip_select = false,
                            U32 gpu_cores = 80U) {
  const U32 nh = config.indexer_n_heads, d = config.indexer_head_dim,
            ratio = config.indexer_compress_ratio;
  const U32 budget = U32(config.indexer_budget);
  const U32 topk = budget / ratio;
  const U32 max_blocks = std::max<U32>(1U, max_context / ratio);
  const bool disable_fast_select =
      qwen4_index_env_enabled("OMLX_M5_DISABLE_Q4_INDEX_FAST_SELECT");
  const U32 max_blocks_word =
      disable_fast_select ? (max_blocks | 0x80000000U) : max_blocks;
  const U32 rot_dim =
      U32(std::llround(config.head_dim * config.partial_rotary_factor));
  const auto params =
      words({t, 0, nh, d, ratio, topk, max_blocks_word, rot_dim,
             word(float(config.rms_norm_eps)), word(float(config.rope_theta))});
  const U32 append_nh = dense_k_tight ? 0U : nh;
  const auto append_params =
      words({t, 0, append_nh, d, ratio, topk, max_blocks_word, rot_dim,
             word(float(config.rms_norm_eps)), word(float(config.rope_theta))});
  const bool use_mrope =
      (mrope_pos_ref.buffer != nullptr && mrope_cfg_ref.buffer != nullptr);
  const bool use_delta = !use_mrope && enable_rope_delta;
  const auto delta_params =
      words({t, 0, nh, d, ratio, topk, max_blocks_word, rot_dim,
             word(float(config.rms_norm_eps)), word(float(config.rope_theta)),
             0U});
  const auto append_delta_params =
      words({t, 0, append_nh, d, ratio, topk, max_blocks_word, rot_dim,
             word(float(config.rms_norm_eps)), word(float(config.rope_theta)),
             0U});
  const auto &rope_params = use_delta ? delta_params : params;
  const auto &append_rope_params =
      use_delta ? append_delta_params : append_params;
  const std::optional<U32> dw =
      (use_delta && pw.has_value()) ? std::optional<U32>{10U} : std::nullopt;
  const auto rope_dyn_with = [&](MetalDispatchDescriptor &cmd, U32 arg,
                                 const std::vector<std::byte> &rp) -> U64 {
    const U64 off =
        e.dynamic(cmd, arg, rp, tw, pw, 1U, {}, {}, {}, dw);
    if (use_delta && rope_delta_offs_out != nullptr) {
      rope_delta_offs_out->push_back(off);
    }
    return off;
  };
  const auto rope_dyn = [&](MetalDispatchDescriptor &cmd, U32 arg) -> U64 {
    return rope_dyn_with(cmd, arg, rope_params);
  };
  const char *delta_sfx = use_delta ? "_delta" : "";

  const U32 env = e.profile.context_envelope;
  const bool skip_select =
      force_skip_select ||
      ((budget > 0U) && ((env > 0U && env <= budget) || (max_context <= budget)));
  const bool route_b_allowed =
      use_route_b_nax &&
      !qwen4_index_env_enabled("OMLX_M5_DISABLE_Q4_PREFILL_RTB") &&
      pw.has_value();
  const bool has_kv_accel = (qsa_pages.buffer != nullptr);
  // [MODEL:Qwen4-35B-A3B] Use 2-pass multi_scores -> select_u32 by default for Qwen4-35B-A3B (H=2048, E=256).
  // [MODEL:Qwen3.8-Flash-Next] Enable 2-pass multi_scores -> select_u32 by default for Flash-Next (H=2560, E=512),
  // cutting 12L QSA indexer from 3 dispatches -> 2 dispatches (override via OMLX_M5_QSA_INDEX_2PASS=0).
  const bool index_use_2pass =
      qwen4_index_env_bool("OMLX_M5_QSA_INDEX_2PASS", true);
  const bool disable_idx_fused =
      (std::getenv("OMLX_M5_DISABLE_Q4_INDEX_FUSED") != nullptr);
  const bool disable_idx_bt_fused =
      qwen4_index_env_enabled("OMLX_M5_DISABLE_INDEX_BT_FUSED") ||
      disable_idx_fused;
  const auto emit_select_u32 = [&](U32 active_blocks_hint) -> U64 {
    const bool use_shard_select =
        !qwen4_index_env_enabled("OMLX_M5_DISABLE_Q4_S10_QSA_SHARD_SELECT") &&
        !disable_fast_select && active_blocks_hint > 32768U && topk <= 512U &&
        t <= 32U && shard_scratch != nullptr &&
        shard_scratch->hist.buffer != nullptr &&
        shard_scratch->meta.buffer != nullptr &&
        shard_scratch->cand_scores.buffer != nullptr &&
        shard_scratch->cand_ids.buffer != nullptr &&
        shard_scratch->cand_cnt.buffer != nullptr &&
        shard_scratch->max_rows >= t && shard_scratch->cand_cap >= 8192U;
    if (use_shard_select) {
      const U32 num_shards = std::clamp<U32>(
          (active_blocks_hint + 8191U) / 8192U, 2U,
          std::min<U32>(8U, shard_scratch->max_shards));
      const auto scfg =
          words({num_shards, shard_scratch->cand_cap, 0U, 0U});
      auto &sh_hist = e.emit(
          "qwen_forward", "qwen4_index_select_shard_hist",
          {.width = U64(num_shards) * 256U, .height = t}, {.width = 256U},
          {index_scores, shard_scratch->hist});
      e.dynamic(sh_hist, 2, params, tw, pw);
      e.constant(sh_hist, 3, scfg);

      auto &sh_thr = e.emit(
          "qwen_forward", "qwen4_index_select_shard_thresh",
          {.width = 256U, .height = t}, {.width = 256U},
          {shard_scratch->hist, shard_scratch->meta, shard_scratch->cand_cnt});
      e.dynamic(sh_thr, 3, params, tw, pw);
      e.constant(sh_thr, 4, scfg);

      auto &sh_col = e.emit(
          "qwen_forward", "qwen4_index_select_shard_collect",
          {.width = U64(num_shards) * 256U, .height = t}, {.width = 256U},
          {index_scores, shard_scratch->meta, shard_scratch->cand_cnt,
           shard_scratch->cand_scores, shard_scratch->cand_ids});
      e.dynamic(sh_col, 5, params, tw, pw);
      e.constant(sh_col, 6, scfg);

      auto &sh_fin = e.emit(
          "qwen_forward", "qwen4_index_select_shard_finalize",
          {.width = 256U, .height = t}, {.width = 256U},
          {index_scores, index_selected, shard_scratch->meta,
           shard_scratch->cand_cnt, shard_scratch->cand_scores,
           shard_scratch->cand_ids});
      const U64 off = e.dynamic(sh_fin, 6, params, tw, pw);
      e.constant(sh_fin, 7, scfg);
      return off;
    }
    auto &sel = e.emit("qwen_forward", "qwen4_index_select_u32",
                       {.width = 256U, .height = t}, {.width = 256U},
                       {index_scores, index_selected});
    return e.dynamic(sel, 2, params, tw, pw);
  };

  const U32 max_blocks_clean = max_blocks;
  if (tree_rows_ref.buffer != nullptr && tree_k_ref.buffer != nullptr &&
      !use_mrope && !use_delta) {
    if (skip_select && !(has_kv_accel && kv_page_scores.buffer != nullptr)) {
      auto &prep = e.emit("qwen_forward", "qwen4_index_tree_prep",
                          {.width = 32U, .height = U64(t)}, {.width = 32U},
                          {index_qk, tree_k_ref});
      return e.dynamic(prep, 2U, append_params, tw, pw);
    }
    const U32 active_blocks =
        (env > 0U && env < max_context)
            ? std::max<U32>(1U, env / ratio)
            : max_blocks_clean;
    const U32 shared_tgs = qwen4_index_shared_target_tgs(active_blocks, gpu_cores);
    const char *tree_prefix =
        (t <= 8U) ? "qwen4_index_bt8_shared_scores_tree"
                  : "qwen4_index_bt16_shared_scores_tree";
    if (has_kv_accel) {
      const Ref page_scores_ref =
          (kv_page_scores.buffer != nullptr) ? kv_page_scores : qsa_pages;
      const U32 track_flag = (kv_page_scores.buffer != nullptr) ? 1U : 0U;
      const auto kv_cfg = words({std::max<U32>(1U, page_tokens), track_flag});
      if (yarn_table.buffer != nullptr) {
        auto &sc = e.emit(
            "qwen_forward", std::string(tree_prefix) + "_kv_accel_yarn",
            {.width = U64(shared_tgs) * 256U, .height = 1U}, {.width = 256U},
            {index_qk, q_norm, k_norm, raw, tree_k_ref, pooled, index_scores,
             qsa_pages, page_scores_ref, tree_rows_ref, yarn_table});
        e.dynamic(sc, 11U, params, tw, pw);
        e.constant(sc, 12U, kv_cfg);
      } else {
        auto &sc = e.emit(
            "qwen_forward", std::string(tree_prefix) + "_kv_accel",
            {.width = U64(shared_tgs) * 256U, .height = 1U}, {.width = 256U},
            {index_qk, q_norm, k_norm, raw, tree_k_ref, pooled, index_scores,
             qsa_pages, page_scores_ref, tree_rows_ref});
        e.dynamic(sc, 10U, params, tw, pw);
        e.constant(sc, 11U, kv_cfg);
      }
    } else {
      if (yarn_table.buffer != nullptr) {
        auto &sc = e.emit(
            "qwen_forward", std::string(tree_prefix) + "_yarn",
            {.width = U64(shared_tgs) * 256U, .height = 1U}, {.width = 256U},
            {index_qk, q_norm, k_norm, raw, tree_k_ref, pooled, index_scores,
             tree_rows_ref, yarn_table});
        e.dynamic(sc, 9U, params, tw, pw);
      } else {
        auto &sc = e.emit(
            "qwen_forward", tree_prefix,
            {.width = U64(shared_tgs) * 256U, .height = 1U}, {.width = 256U},
            {index_qk, q_norm, k_norm, raw, tree_k_ref, pooled, index_scores,
             tree_rows_ref});
        e.dynamic(sc, 8U, params, tw, pw);
      }
    }
    const bool use_tree_shard_select =
        !qwen4_index_env_enabled("OMLX_M5_DISABLE_Q4_S10_TREE_SHARD_SELECT") &&
        !qwen4_index_env_enabled("OMLX_M5_DISABLE_Q4_S10_QSA_SHARD_SELECT") &&
        !disable_fast_select && active_blocks > 16384U && topk <= 512U &&
        t <= 32U && shard_scratch != nullptr &&
        shard_scratch->hist.buffer != nullptr &&
        shard_scratch->meta.buffer != nullptr &&
        shard_scratch->cand_scores.buffer != nullptr &&
        shard_scratch->cand_ids.buffer != nullptr &&
        shard_scratch->cand_cnt.buffer != nullptr &&
        shard_scratch->max_rows >= t && shard_scratch->cand_cap >= 8192U;
    if (use_tree_shard_select) {
      const U32 num_shards = std::clamp<U32>(
          (active_blocks + 4095U) / 4096U, 2U,
          std::min<U32>(8U, shard_scratch->max_shards));
      const auto scfg = words({num_shards, shard_scratch->cand_cap, 0U, 0U});
      auto &sh_hist = e.emit(
          "qwen_forward", "qwen4_index_select_shard_hist_tree",
          {.width = U64(num_shards) * 256U, .height = t}, {.width = 256U},
          {index_scores, shard_scratch->hist, tree_rows_ref});
      e.dynamic(sh_hist, 3U, params, tw, pw);
      e.constant(sh_hist, 4U, scfg);

      auto &sh_thr = e.emit(
          "qwen_forward", "qwen4_index_select_shard_thresh_tree",
          {.width = 256U, .height = t}, {.width = 256U},
          {shard_scratch->hist, shard_scratch->meta, shard_scratch->cand_cnt,
           tree_rows_ref});
      e.dynamic(sh_thr, 4U, params, tw, pw);
      e.constant(sh_thr, 5U, scfg);

      auto &sh_col = e.emit(
          "qwen_forward", "qwen4_index_select_shard_collect_tree",
          {.width = U64(num_shards) * 256U, .height = t}, {.width = 256U},
          {index_scores, shard_scratch->meta, shard_scratch->cand_cnt,
           shard_scratch->cand_scores, shard_scratch->cand_ids,
           tree_rows_ref});
      e.dynamic(sh_col, 6U, params, tw, pw);
      e.constant(sh_col, 7U, scfg);

      auto &sh_fin = e.emit(
          "qwen_forward", "qwen4_index_select_shard_finalize_tree",
          {.width = 256U, .height = t}, {.width = 256U},
          {index_scores, index_selected, shard_scratch->meta,
           shard_scratch->cand_cnt, shard_scratch->cand_scores,
           shard_scratch->cand_ids, tree_rows_ref});
      const U64 off = e.dynamic(sh_fin, 7U, params, tw, pw);
      e.constant(sh_fin, 8U, scfg);
      return off;
    }
    auto &sel = e.emit("qwen_forward", "qwen4_index_select_u32_tree",
                       {.width = 256U, .height = t}, {.width = 256U},
                       {index_scores, index_selected, tree_rows_ref});
    return e.dynamic(sel, 3U, params, tw, pw);
  }

  if (has_kv_accel) {
    const Ref page_scores_ref =
        (kv_page_scores.buffer != nullptr) ? kv_page_scores : qsa_pages;
    const U32 track_flag = (kv_page_scores.buffer != nullptr) ? 1U : 0U;
    const U32 eff_page_tokens = std::max<U32>(1U, page_tokens);
    const U32 active_blocks =
        (env > 0U && env < max_context)
            ? std::max<U32>(1U, env / ratio)
            : max_blocks;
    const U32 max_useful_tgs = std::max<U32>(1U, (active_blocks + 31U) / 32U);

    if (skip_select && track_flag == 0U) {
      if (use_mrope) {
        if (yarn_table.buffer != nullptr) {
          auto &app_pool = e.emit(
              "qwen_forward", "qwen4_index_append_pool_mrope_yarn",
              {.width = 32, .height = t}, {.width = 32},
              {index_qk, k_norm, raw, pooled, mrope_pos_ref, yarn_table,
               mrope_cfg_ref});
          return e.dynamic(app_pool, 7, append_params, tw, pw);
        }
        auto &app_pool = e.emit(
            "qwen_forward", "qwen4_index_append_pool_mrope",
            {.width = 32, .height = t}, {.width = 32},
            {index_qk, k_norm, raw, pooled, mrope_pos_ref, mrope_cfg_ref});
        return e.dynamic(app_pool, 6, append_params, tw, pw);
      }
      if (yarn_table.buffer != nullptr) {
        auto &app_pool = e.emit(
            "qwen_forward",
            use_delta ? "qwen4_index_append_pool_delta_yarn"
                      : "qwen4_index_append_pool_yarn",
            {.width = 32, .height = t}, {.width = 32},
            {index_qk, k_norm, raw, pooled, yarn_table});
        return rope_dyn_with(app_pool, 5, append_rope_params);
      }
      auto &app_pool =
          e.emit("qwen_forward",
                 use_delta ? "qwen4_index_append_pool_delta"
                           : "qwen4_index_append_pool",
                 {.width = 32, .height = t}, {.width = 32},
                 {index_qk, k_norm, raw, pooled});
      return rope_dyn_with(app_pool, 4, append_rope_params);
    }
    if (dense_k_tight) {
      throw std::logic_error(
          "emit_qwen4_index: dense_k_tight requires append_pool path");
    }

    (void)index_done;
    if (!use_mrope && index_use_2pass && !disable_idx_fused) {
      if (t == 1U && nh == 4U && d == 128U) {
        const U32 multi_tgs = qwen4_index_t1_multi_target_tgs(max_useful_tgs, gpu_cores);
        const auto kv_cfg = words({eff_page_tokens, track_flag});
        U64 off = 0ULL;
        if (yarn_table.buffer != nullptr) {
          auto &sc = e.emit(
              "qwen_forward",
              std::string("qwen4_index_t1_multi_scores_kv_accel") + delta_sfx +
                  "_yarn",
              {.width = U64(multi_tgs) * 256U, .height = 1}, {.width = 256},
              {index_qk, q_norm, k_norm, raw, pooled, index_scores, qsa_pages,
               page_scores_ref, yarn_table});
          off = rope_dyn(sc, 9);
          e.constant(sc, 10, kv_cfg);
        } else {
          auto &sc = e.emit(
              "qwen_forward",
              std::string("qwen4_index_t1_multi_scores_kv_accel") + delta_sfx,
              {.width = U64(multi_tgs) * 256U, .height = 1}, {.width = 256},
              {index_qk, q_norm, k_norm, raw, pooled, index_scores, qsa_pages,
               page_scores_ref});
          off = rope_dyn(sc, 8);
          e.constant(sc, 9, kv_cfg);
        }
        if (!skip_select) {
          return emit_select_u32(active_blocks);
        }
        return off;
      }

      const bool is_fn_idx_model =
          config.is_qwen4_exp && config.hidden_size == 2560 &&
          config.num_experts == 512;
      const bool allow_fn_bt16_idx =
          is_fn_idx_model && allow_q4_shared_bt8 && !route_b_allowed &&
          !fn_s6_m16_qsa_disabled() &&
          !qwen4_index_env_enabled("OMLX_M5_DISABLE_QSA_BT8_SHARED");
      if (!disable_idx_bt_fused &&
          ((t >= 2U && t <= 8U) || (allow_fn_bt16_idx && t >= 9U && t <= 16U)) &&
          nh == 4U && d == 128U) {
        // [MODEL:Qwen4-35B-A3B] Stage 5 1A: 8-query shared pooled-key QSA indexer
        // reads pooled[] once across t=2..8 (-70% @ 16K) with 0-ULP score parity.
        // [MODEL:Qwen3.8-Flash-Next] Unlock 0-ULP 8-query (M=2..8) & 16-query (M=9..16, WI6.8a)
        // shared pooled-key QSA indexer alongside Qwen4-35B-A3B.
        const bool is_shared_bt8_model =
            config.is_qwen4_exp &&
            ((config.hidden_size == 2048 && config.num_experts == 256) ||
             (config.hidden_size == 2560 && config.num_experts == 512));
        const bool use_shared_bt8 =
            allow_q4_shared_bt8 && is_shared_bt8_model &&
            !qwen4_index_env_enabled("OMLX_M5_DISABLE_QSA_BT8_SHARED");
        const auto kv_cfg = words({eff_page_tokens, track_flag});
        U64 off = 0ULL;
        if (use_shared_bt8) {
          const char *bt_pfx = (t > 8U)
                                   ? "qwen4_index_bt16_shared_scores_kv_accel"
                                   : "qwen4_index_bt8_shared_scores_kv_accel";
          const U32 shared_tgs = qwen4_index_shared_target_tgs(active_blocks, gpu_cores);
          if (yarn_table.buffer != nullptr) {
            auto &sc = e.emit(
                "qwen_forward",
                std::string(bt_pfx) + delta_sfx + "_yarn",
                {.width = U64(shared_tgs) * 256U, .height = 1U}, {.width = 256},
                {index_qk, q_norm, k_norm, raw, pooled, index_scores, qsa_pages,
                 page_scores_ref, yarn_table});
            off = rope_dyn(sc, 9);
            e.constant(sc, 10, kv_cfg);
          } else {
            auto &sc = e.emit(
                "qwen_forward",
                std::string(bt_pfx) + delta_sfx,
                {.width = U64(shared_tgs) * 256U, .height = 1U}, {.width = 256},
                {index_qk, q_norm, k_norm, raw, pooled, index_scores, qsa_pages,
                 page_scores_ref});
            off = rope_dyn(sc, 8);
            e.constant(sc, 9, kv_cfg);
          }
        } else {
          const U32 max_tgs_per_tok = (t <= 2U) ? 32U : ((t <= 4U) ? 20U : 12U);
          const U32 multi_tgs =
              std::clamp<U32>(max_useful_tgs, 1U, max_tgs_per_tok);
          if (yarn_table.buffer != nullptr) {
            auto &sc = e.emit(
                "qwen_forward",
                std::string("qwen4_index_bt_multi_scores_kv_accel") +
                    delta_sfx + "_yarn",
                {.width = U64(multi_tgs) * 256U, .height = t}, {.width = 256},
                {index_qk, q_norm, k_norm, raw, pooled, index_scores, qsa_pages,
                 page_scores_ref, yarn_table});
            off = rope_dyn(sc, 9);
            e.constant(sc, 10, kv_cfg);
          } else {
            auto &sc = e.emit(
                "qwen_forward",
                std::string("qwen4_index_bt_multi_scores_kv_accel") + delta_sfx,
                {.width = U64(multi_tgs) * 256U, .height = t}, {.width = 256},
                {index_qk, q_norm, k_norm, raw, pooled, index_scores, qsa_pages,
                 page_scores_ref});
            off = rope_dyn(sc, 8);
            e.constant(sc, 9, kv_cfg);
          }
        }
        if (!skip_select) {
          return emit_select_u32(active_blocks);
        }
        return off;
      }
    }
    if (!skip_select && t >= 16U && nh == 4U && d == 128U && route_b_allowed) {
      if (use_mrope) {
        if (yarn_table.buffer != nullptr) {
          auto &prep = e.emit(
              "qwen_forward", "qwen4_index_prep_mrope_yarn",
              {.width = 32, .height = U64(t) * (nh + 1U)}, {.width = 32},
              {index_qk, q_norm, k_norm, raw, pooled, index_query, mrope_pos_ref,
               yarn_table, mrope_cfg_ref});
          e.dynamic(prep, 9, params, tw, pw);
        } else {
          auto &prep = e.emit(
              "qwen_forward", "qwen4_index_prep_mrope",
              {.width = 32, .height = U64(t) * (nh + 1U)}, {.width = 32},
              {index_qk, q_norm, k_norm, raw, pooled, index_query, mrope_pos_ref,
               mrope_cfg_ref});
          e.dynamic(prep, 8, params, tw, pw);
        }
      } else if (yarn_table.buffer != nullptr) {
        auto &prep = e.emit(
            "qwen_forward",
            use_delta ? "qwen4_index_prep_delta_yarn" : "qwen4_index_prep_yarn",
            {.width = 32, .height = U64(t) * (nh + 1U)}, {.width = 32},
            {index_qk, q_norm, k_norm, raw, pooled, index_query, yarn_table});
        rope_dyn(prep, 7);
      } else {
        auto &prep = e.emit(
            "qwen_forward",
            use_delta ? "qwen4_index_prep_delta" : "qwen4_index_prep",
            {.width = 32, .height = U64(t) * (nh + 1U)}, {.width = 32},
            {index_qk, q_norm, k_norm, raw, pooled, index_query});
        rope_dyn(prep, 6);
      }
      // [MODEL:Qwen4-35B-A3B] Stage 2A (WI-P2a): BM=64 zero-Q-SRAM NAX indexer.
      // BF16 (2 B/score) halves index_scores DRAM traffic & UMA at 128K-1M.
      const bool use_q4_bm64_idx =
          config.is_qwen4_exp && config.hidden_size == 2048 &&
          config.num_experts == 256 && t >= 64U &&
          !qwen4_index_env_enabled("OMLX_M5_DISABLE_Q4_S10_INDEXER_BM64");
      const bool use_q4_select_ballot =
          config.is_qwen4_exp && config.hidden_size == 2048 &&
          config.num_experts == 256 && t >= 16U &&
          !qwen4_index_env_enabled("OMLX_M5_DISABLE_Q4_S10_SELECT_BALLOT");
      const bool use_q4_bf16_scores =
          use_q4_bm64_idx && use_q4_select_ballot &&
          q4_index_bf16_scores_enabled(config, t);
      if (use_q4_bm64_idx) {
        const U32 m_tiles = std::max<U32>(1U, (t + 63U) / 64U);
        const U32 block_tiles = std::max<U32>(1U, (active_blocks + 31U) / 32U);
        const U32 x_groups = qwen4_index_bm64_grid_x(m_tiles, block_tiles);
        auto &scores_nax = e.emit(
            "attention_sage2",
            use_q4_bf16_scores ? "qwen4_index_scores_bm64_nax_bf16"
                               : "qwen4_index_scores_bm64_nax",
            {.width = U64(x_groups) * 128ULL, .height = m_tiles},
            {.width = 128U}, {index_query, pooled, index_scores, qsa_pages});
        e.dynamic(scores_nax, 4,
                  words({t, 0U, nh, d, ratio, topk, max_blocks_word,
                         eff_page_tokens, (track_flag == 0U) ? 1U : 0U, 0U}),
                  tw, pw);
      } else {
        const U32 m_tiles = std::max<U32>(1U, (t + 15U) / 16U);
        const U32 n_tiles = std::max<U32>(1U, (active_blocks + 63U) / 64U);
        auto &scores_nax = e.emit(
            "attention_sage2", "qwen4_index_scores_nax",
            {.width = U64(n_tiles) * 128ULL, .height = m_tiles},
            {.width = 128U}, {index_query, pooled, index_scores, qsa_pages});
        e.dynamic(scores_nax, 4,
                  words({t, 0U, nh, d, ratio, topk, max_blocks_word,
                         eff_page_tokens, (track_flag == 0U) ? 1U : 0U, 0U}),
                  tw, pw);
      }
      if (mark_used_sage2) {
        e.profile.used_sage2 = true;
      }

      // [MODEL:Qwen4-35B-A3B] Stage 2B (WI-P2b): single-pass Ballot Top-512
      // candidate-compaction select for prefill (t >= 16).
      auto &select = e.emit(
          "qwen_forward",
          use_q4_bf16_scores
              ? "qwen4_index_select_ballot_bf16_kv_accel"
              : (use_q4_select_ballot ? "qwen4_index_select_ballot_kv_accel"
                                      : "qwen4_index_select_kv_accel"),
          {.width = 256, .height = t}, {.width = 256},
          {index_scores, index_selected, qsa_pages, page_scores_ref});
      const U64 off = e.dynamic(select, 4, params, tw, pw);
      e.constant(select, 5, words({eff_page_tokens, track_flag}));
      return off;
    }

    const U32 score_useful_tgs = std::max<U32>(1U, (active_blocks + 7U) / 8U);
    // [MODEL:Qwen3.8-Flash-Next] 2-pass only eliminates a dispatch for t<=8;
    // keep t>8 exact_nax prefill (e.g. 16K 4096-tok chunks) on 3-buffer
    // scores_kv_accel + select_kv_accel while preserving Qwen4-35B-A3B unchanged.
    const bool is_qwen38_flash_next_idx =
        config.is_qwen4_exp && config.hidden_size == 2560 &&
        config.num_experts == 512;
    if (index_use_2pass && (t <= 8U || !is_qwen38_flash_next_idx)) {
      const U32 kv_score_tgs =
          (!skip_select && (t <= 8U))
              ? std::clamp<U32>((t <= 1U) ? 64U : 16U, 1U,
                                std::min<U32>(128U, score_useful_tgs))
              : 1U;
      const auto kv_cfg = words({eff_page_tokens, track_flag});
      if (use_mrope) {
        if (yarn_table.buffer != nullptr) {
          auto &prep = e.emit(
              "qwen_forward", "qwen4_index_prep_kv_accel_mrope_yarn",
              {.width = 32, .height = U64(t) * (nh + 1U)}, {.width = 32},
              {index_qk, q_norm, k_norm, raw, pooled, index_query, qsa_pages,
               mrope_pos_ref, yarn_table, mrope_cfg_ref});
          e.dynamic(prep, 10, params, tw, pw);
          e.constant(prep, 11, kv_cfg);
        } else {
          auto &prep = e.emit(
              "qwen_forward", "qwen4_index_prep_kv_accel_mrope",
              {.width = 32, .height = U64(t) * (nh + 1U)}, {.width = 32},
              {index_qk, q_norm, k_norm, raw, pooled, index_query, qsa_pages,
               mrope_pos_ref, mrope_cfg_ref});
          e.dynamic(prep, 9, params, tw, pw);
          e.constant(prep, 10, kv_cfg);
        }
      } else if (yarn_table.buffer != nullptr) {
        auto &prep = e.emit(
            "qwen_forward",
            std::string("qwen4_index_prep_kv_accel") + delta_sfx + "_yarn",
            {.width = 32, .height = U64(t) * (nh + 1U)}, {.width = 32},
            {index_qk, q_norm, k_norm, raw, pooled, index_query, qsa_pages,
             yarn_table});
        rope_dyn(prep, 8);
        e.constant(prep, 9, kv_cfg);
      } else {
        auto &prep = e.emit(
            "qwen_forward",
            std::string("qwen4_index_prep_kv_accel") + delta_sfx,
            {.width = 32, .height = U64(t) * (nh + 1U)}, {.width = 32},
            {index_qk, q_norm, k_norm, raw, pooled, index_query, qsa_pages});
        rope_dyn(prep, 7);
        e.constant(prep, 8, kv_cfg);
      }
      auto &sc = e.emit(
          "qwen_forward", "qwen4_index_scores_only_kv_accel",
          {.width = U64(kv_score_tgs) * 256U, .height = t}, {.width = 256},
          {index_query, pooled, index_scores, qsa_pages, page_scores_ref});
      const U64 off = e.dynamic(sc, 5, params, tw, pw);
      e.constant(sc, 6, kv_cfg);
      if (!skip_select) {
        return emit_select_u32(active_blocks);
      }
      return off;
    }

    const U32 target_tgs_per_tok = (t <= 1U)    ? 64U
                                   : (t <= 4U)  ? 16U
                                   : (t <= 8U)  ? 16U
                                   : (t <= 32U) ? 4U
                                                : 1U;
    const U32 kv_score_tgs = std::clamp<U32>(
        target_tgs_per_tok, 1U, std::min<U32>(128U, score_useful_tgs));
    const auto kv_cfg = words({eff_page_tokens, track_flag});
    if (use_mrope) {
      if (yarn_table.buffer != nullptr) {
        auto &prep = e.emit(
            "qwen_forward", "qwen4_index_prep_kv_accel_mrope_yarn",
            {.width = 32, .height = U64(t) * (nh + 1U)}, {.width = 32},
            {index_qk, q_norm, k_norm, raw, pooled, index_query, qsa_pages,
             mrope_pos_ref, yarn_table, mrope_cfg_ref});
        e.dynamic(prep, 10, params, tw, pw);
        e.constant(prep, 11, kv_cfg);
      } else {
        auto &prep = e.emit(
            "qwen_forward", "qwen4_index_prep_kv_accel_mrope",
            {.width = 32, .height = U64(t) * (nh + 1U)}, {.width = 32},
            {index_qk, q_norm, k_norm, raw, pooled, index_query, qsa_pages,
             mrope_pos_ref, mrope_cfg_ref});
        e.dynamic(prep, 9, params, tw, pw);
        e.constant(prep, 10, kv_cfg);
      }
    } else if (yarn_table.buffer != nullptr) {
      auto &prep = e.emit(
          "qwen_forward",
          std::string("qwen4_index_prep_kv_accel") + delta_sfx + "_yarn",
          {.width = 32, .height = U64(t) * (nh + 1U)}, {.width = 32},
          {index_qk, q_norm, k_norm, raw, pooled, index_query, qsa_pages,
           yarn_table});
      rope_dyn(prep, 8);
      e.constant(prep, 9, kv_cfg);
    } else {
      auto &prep = e.emit(
          "qwen_forward",
          std::string("qwen4_index_prep_kv_accel") + delta_sfx,
          {.width = 32, .height = U64(t) * (nh + 1U)}, {.width = 32},
          {index_qk, q_norm, k_norm, raw, pooled, index_query, qsa_pages});
      rope_dyn(prep, 7);
      e.constant(prep, 8, kv_cfg);
    }
    auto &scores = e.emit(
        "qwen_forward", "qwen4_index_scores_kv_accel",
        {.width = U64(kv_score_tgs) * 256U, .height = t}, {.width = 256},
        {index_query, pooled, index_scores});
    e.dynamic(scores, 3, params, tw, pw);
    e.constant(scores, 4, kv_cfg);

    // [MODEL:Qwen4-35B-A3B] Stage 2B (WI-P2b): single-pass Ballot Top-512.
    const bool use_q4_select_ballot =
        config.is_qwen4_exp && config.hidden_size == 2048 &&
        config.num_experts == 256 && t >= 16U &&
        !qwen4_index_env_enabled("OMLX_M5_DISABLE_Q4_S10_SELECT_BALLOT");
    auto &select = e.emit(
        "qwen_forward",
        use_q4_select_ballot ? "qwen4_index_select_ballot_kv_accel"
                             : "qwen4_index_select_kv_accel",
        {.width = 256, .height = t}, {.width = 256},
        {index_scores, index_selected, qsa_pages, page_scores_ref});
    const U64 off = e.dynamic(select, 4, params, tw, pw);
    e.constant(select, 5, kv_cfg);
    return off;
  }

  if (skip_select) {
    // Context is guaranteed <= indexer_budget (100% dense causal): keep index_raw
    // and index_pooled up-to-date in 1 fused dispatch while skipping query,
    // scores, and top-k selection entirely (-48 dispatches across 12 QSA layers).
    if (use_mrope) {
      if (yarn_table.buffer != nullptr) {
        auto &app_pool = e.emit(
            "qwen_forward", "qwen4_index_append_pool_mrope_yarn",
            {.width = 32, .height = t}, {.width = 32},
            {index_qk, k_norm, raw, pooled, mrope_pos_ref, yarn_table,
             mrope_cfg_ref});
        return e.dynamic(app_pool, 7, append_params, tw, pw);
      }
      auto &app_pool = e.emit(
          "qwen_forward", "qwen4_index_append_pool_mrope",
          {.width = 32, .height = t}, {.width = 32},
          {index_qk, k_norm, raw, pooled, mrope_pos_ref, mrope_cfg_ref});
      return e.dynamic(app_pool, 6, append_params, tw, pw);
    }
    if (yarn_table.buffer != nullptr) {
      auto &app_pool = e.emit(
          "qwen_forward",
          use_delta ? "qwen4_index_append_pool_delta_yarn"
                    : "qwen4_index_append_pool_yarn",
          {.width = 32, .height = t}, {.width = 32},
          {index_qk, k_norm, raw, pooled, yarn_table});
      return rope_dyn_with(app_pool, 5, append_rope_params);
    }
    auto &app_pool =
        e.emit("qwen_forward",
               use_delta ? "qwen4_index_append_pool_delta"
                         : "qwen4_index_append_pool",
               {.width = 32, .height = t}, {.width = 32},
               {index_qk, k_norm, raw, pooled});
    return rope_dyn_with(app_pool, 4, append_rope_params);
  }
  if (dense_k_tight) {
    throw std::logic_error(
        "emit_qwen4_index: dense_k_tight requires skip_select path");
  }

  const U32 active_blocks =
      (env > 0U && env < max_context)
          ? std::max<U32>(1U, env / ratio)
          : max_blocks;
  const U32 max_useful_tgs = std::max<U32>(1U, (active_blocks + 31U) / 32U);
  if (!use_mrope && index_use_2pass && !disable_idx_fused) {
    if (t == 1U && nh == 4U && d == 128U) {
      const U32 multi_tgs = qwen4_index_t1_multi_target_tgs(max_useful_tgs, gpu_cores);
      if (yarn_table.buffer != nullptr) {
        auto &sc = e.emit(
            "qwen_forward",
            std::string("qwen4_index_t1_multi_scores") + delta_sfx + "_yarn",
            {.width = U64(multi_tgs) * 256U, .height = 1}, {.width = 256},
            {index_qk, q_norm, k_norm, raw, pooled, index_scores, yarn_table});
        rope_dyn(sc, 7);
      } else {
        auto &sc = e.emit(
            "qwen_forward",
            std::string("qwen4_index_t1_multi_scores") + delta_sfx,
            {.width = U64(multi_tgs) * 256U, .height = 1}, {.width = 256},
            {index_qk, q_norm, k_norm, raw, pooled, index_scores});
        rope_dyn(sc, 6);
      }
      return emit_select_u32(active_blocks);
    }

    const bool is_fn_idx_model =
        config.is_qwen4_exp && config.hidden_size == 2560 &&
        config.num_experts == 512;
    const bool allow_fn_bt16_idx =
        is_fn_idx_model && allow_q4_shared_bt8 && !route_b_allowed &&
        !fn_s6_m16_qsa_disabled() &&
        !qwen4_index_env_enabled("OMLX_M5_DISABLE_QSA_BT8_SHARED");
    if (!disable_idx_bt_fused &&
        ((t >= 2U && t <= 8U) || (allow_fn_bt16_idx && t >= 9U && t <= 16U)) &&
        nh == 4U && d == 128U) {
      // [MODEL:Qwen4-35B-A3B] Stage 5 1A: 8-query shared pooled-key QSA indexer
      // (non-kv_accel path) reads pooled[] once across t=2..8 with 0-ULP parity.
      // [MODEL:Qwen3.8-Flash-Next] Unlock 0-ULP 8-query (M=2..8) & 16-query (M=9..16, WI6.8a).
      const bool is_shared_bt8_model =
          config.is_qwen4_exp &&
          ((config.hidden_size == 2048 && config.num_experts == 256) ||
           (config.hidden_size == 2560 && config.num_experts == 512));
      const bool use_shared_bt8 =
          allow_q4_shared_bt8 && is_shared_bt8_model &&
          !qwen4_index_env_enabled("OMLX_M5_DISABLE_QSA_BT8_SHARED");
      if (use_shared_bt8) {
        const char *bt_pfx = (t > 8U) ? "qwen4_index_bt16_shared_scores"
                                      : "qwen4_index_bt8_shared_scores";
        const U32 shared_tgs = qwen4_index_shared_target_tgs(active_blocks, gpu_cores);
        if (yarn_table.buffer != nullptr) {
          auto &sc = e.emit(
              "qwen_forward",
              std::string(bt_pfx) + delta_sfx + "_yarn",
              {.width = U64(shared_tgs) * 256U, .height = 1U}, {.width = 256},
              {index_qk, q_norm, k_norm, raw, pooled, index_scores, yarn_table});
          rope_dyn(sc, 7);
        } else {
          auto &sc = e.emit(
              "qwen_forward",
              std::string(bt_pfx) + delta_sfx,
              {.width = U64(shared_tgs) * 256U, .height = 1U}, {.width = 256},
              {index_qk, q_norm, k_norm, raw, pooled, index_scores});
          rope_dyn(sc, 6);
        }
      } else {
        const U32 max_tgs_per_tok = (t <= 2U) ? 32U : ((t <= 4U) ? 20U : 12U);
        const U32 multi_tgs =
            std::clamp<U32>(max_useful_tgs, 1U, max_tgs_per_tok);
        if (yarn_table.buffer != nullptr) {
          auto &sc = e.emit(
              "qwen_forward",
              std::string("qwen4_index_bt_multi_scores") + delta_sfx + "_yarn",
              {.width = U64(multi_tgs) * 256U, .height = t}, {.width = 256},
              {index_qk, q_norm, k_norm, raw, pooled, index_scores, yarn_table});
          rope_dyn(sc, 7);
        } else {
          auto &sc = e.emit(
              "qwen_forward",
              std::string("qwen4_index_bt_multi_scores") + delta_sfx,
              {.width = U64(multi_tgs) * 256U, .height = t}, {.width = 256},
              {index_qk, q_norm, k_norm, raw, pooled, index_scores});
          rope_dyn(sc, 6);
        }
      }
      return emit_select_u32(active_blocks);
    }
  }
  const U32 score_useful_tgs = std::max<U32>(1U, (active_blocks + 7U) / 8U);
  const U32 target_tgs_per_tok = (t <= 1U)    ? 64U
                                 : (t <= 4U)  ? 16U
                                 : (t <= 8U)  ? 16U
                                 : (t <= 32U) ? 4U
                                              : 1U;
  const U32 score_tgs = std::clamp<U32>(
      target_tgs_per_tok, 1U, std::min<U32>(128U, score_useful_tgs));

  // Sequential compute dispatches (`prep` -> `scores` -> `select`) ensure
  // hardware Metal compute barriers flush dual-Die UltraFusion SLC & L1 caches
  // before top-K selection (zero cross-Die `done_buf` races).
  if (use_mrope) {
    if (yarn_table.buffer != nullptr) {
      auto &prep = e.emit(
          "qwen_forward", "qwen4_index_prep_mrope_yarn",
          {.width = 32, .height = U64(t) * (nh + 1U)}, {.width = 32},
          {index_qk, q_norm, k_norm, raw, pooled, index_query, mrope_pos_ref,
           yarn_table, mrope_cfg_ref});
      e.dynamic(prep, 9, params, tw, pw);
    } else {
      auto &prep = e.emit(
          "qwen_forward", "qwen4_index_prep_mrope",
          {.width = 32, .height = U64(t) * (nh + 1U)}, {.width = 32},
          {index_qk, q_norm, k_norm, raw, pooled, index_query, mrope_pos_ref,
           mrope_cfg_ref});
      e.dynamic(prep, 8, params, tw, pw);
    }
  } else if (yarn_table.buffer != nullptr) {
    auto &prep = e.emit(
        "qwen_forward",
        use_delta ? "qwen4_index_prep_delta_yarn" : "qwen4_index_prep_yarn",
        {.width = 32, .height = U64(t) * (nh + 1U)}, {.width = 32},
        {index_qk, q_norm, k_norm, raw, pooled, index_query, yarn_table});
    rope_dyn(prep, 7);
  } else {
    auto &prep = e.emit(
        "qwen_forward",
        use_delta ? "qwen4_index_prep_delta" : "qwen4_index_prep",
        {.width = 32, .height = U64(t) * (nh + 1U)}, {.width = 32},
        {index_qk, q_norm, k_norm, raw, pooled, index_query});
    rope_dyn(prep, 6);
  }

  const bool use_q4_select_ballot =
      config.is_qwen4_exp && config.hidden_size == 2048 &&
      config.num_experts == 256 && t >= 16U &&
      !qwen4_index_env_enabled("OMLX_M5_DISABLE_Q4_S10_SELECT_BALLOT");
  bool use_q4_bf16_scores = false;
  if (t >= 16U && nh == 4U && d == 128U && route_b_allowed) {
    const U32 eff_page_tokens = std::max<U32>(1U, page_tokens);
    // [MODEL:Qwen4-35B-A3B] Stage 2A (WI-P2a): BM=64 zero-Q-SRAM NAX indexer.
    const bool use_q4_bm64_idx =
        config.is_qwen4_exp && config.hidden_size == 2048 &&
        config.num_experts == 256 && t >= 64U &&
        !qwen4_index_env_enabled("OMLX_M5_DISABLE_Q4_S10_INDEXER_BM64");
    use_q4_bf16_scores = use_q4_bm64_idx && use_q4_select_ballot &&
                         q4_index_bf16_scores_enabled(config, t);
    if (use_q4_bm64_idx) {
      const U32 m_tiles = std::max<U32>(1U, (t + 63U) / 64U);
      const U32 block_tiles = std::max<U32>(1U, (active_blocks + 31U) / 32U);
      const U32 x_groups = qwen4_index_bm64_grid_x(m_tiles, block_tiles);
      auto &scores_nax = e.emit(
          "attention_sage2",
          use_q4_bf16_scores ? "qwen4_index_scores_bm64_nax_bf16"
                             : "qwen4_index_scores_bm64_nax",
          {.width = U64(x_groups) * 128ULL, .height = m_tiles},
          {.width = 128U}, {index_query, pooled, index_scores, pooled});
      e.dynamic(scores_nax, 4,
                words({t, 0U, nh, d, ratio, topk, max_blocks_word,
                       eff_page_tokens, 0U, 0U}),
                tw, pw);
    } else {
      const U32 m_tiles = std::max<U32>(1U, (t + 15U) / 16U);
      const U32 n_tiles = std::max<U32>(1U, (active_blocks + 63U) / 64U);
      auto &scores_nax = e.emit(
          "attention_sage2", "qwen4_index_scores_nax",
          {.width = U64(n_tiles) * 128ULL, .height = m_tiles}, {.width = 128U},
          {index_query, pooled, index_scores, pooled});
      e.dynamic(scores_nax, 4,
                words({t, 0U, nh, d, ratio, topk, max_blocks_word,
                       eff_page_tokens, 0U, 0U}),
                tw, pw);
    }
    if (mark_used_sage2) {
      e.profile.used_sage2 = true;
    }
  } else {
    auto &scores = e.emit("qwen_forward", "qwen4_index_scores",
                          {.width = U64(score_tgs) * 256U, .height = t},
                          {.width = 256}, {index_query, pooled, index_scores});
    e.dynamic(scores, 3, params, tw, pw);
  }

  // [MODEL:Qwen4-35B-A3B] Stage 2B (WI-P2b): single-pass Ballot Top-512.
  auto &select = e.emit(
      "qwen_forward",
      use_q4_bf16_scores
          ? "qwen4_index_select_ballot_bf16"
          : (use_q4_select_ballot ? "qwen4_index_select_ballot"
                                  : "qwen4_index_select"),
      {.width = 256, .height = t}, {.width = 256},
      {index_scores, index_selected});
  return e.dynamic(select, 2, params, tw, pw);
}

// Emits high-occupancy zero-barrier vectorized QSA attention (head_dim == 256):
// - 1-dispatch single-pass 8-SG-per-Q-head (`24*t` TGs, 0 atomics, 0 scratch)
//   for short contexts (`0 < env <= 512`, `t <= 8`).
// - 1-dispatch atomic self-merging Split-KV (`32..80` TGs, 12 Q-heads/TG,
//   4 B TG SRAM, dynamic active_splits, producer-only fan-in -> ZERO
//   `split_merge` dispatch & -12 UltraFusion ICB barriers across 12L!).
// - Single-pass 12-Q-head/TG block-sparse vectorized prefill otherwise.
// kv_mode: 0 = BF16, 1 = Affine4 head-major (legacy), 2 = Affine4 planar (NAX).
inline std::vector<U64> emit_qwen4_sparse_attention_hd256(
    Encoder &e, const QwenModelConfig &c, U32 t, U32 kv_mode, Ref q_ref,
    Ref gate_ref, Ref state_k, Ref state_v, Ref mix_ref, Ref table_ref,
    Ref selected_ref, Ref split_max, Ref split_sum, Ref split_output,
    std::vector<std::byte> params, std::optional<U32> tok_word,
    std::optional<U32> pos_word, U32 gpu_cores = 80U,
    bool allow_split = true, Ref split_done = {},
    bool use_nax_prefill = false, bool allow_dynamic_gqa12_bt = false,
    bool allow_q4_35b_gqa8_mma = false,
    bool allow_q4_35b_prefill_g4 = false, Ref qsa_union_packed = {},
    Ref qsa_union_count = {}, bool allow_q4_flash_gqa12_mma16sg = false,
    bool allow_q4_flash_prefill_g4 = false, bool mark_used_sage2 = true,
    Ref tree_rows_ref = {}) {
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
  const U32 env = e.profile.context_envelope;

  std::vector<U64> param_offsets;

  U32 page_tokens = 0U;
  if (params.size() >= 7U * sizeof(U32)) {
    std::memcpy(&page_tokens, params.data() + 6U * sizeof(U32), sizeof(U32));
  }
  const bool disable_gqa12_mma =
      qwen4_index_env_enabled("OMLX_M5_DISABLE_QSA_GQA12_MMA");
  const bool gqa12_use_2pass =
      qwen4_index_env_bool("OMLX_M5_QSA_GQA12_2PASS", true);
  // [MODEL:Qwen4-35B-A3B] Default Qwen4-35B-A3B (is_qwen4_exp, H=2048, E=256) to race-free 2-pass
  // Split-KV and enable dynamic-token T<=8 single-stream verify on GQA-12 MMA matching T=1 MMA.
  const bool is_qwen4_35b_att =
      (c.is_qwen4_exp || c.indexer_budget > 0) && c.hidden_size == 2048 &&
      c.num_experts == 256;
  // [MODEL:Qwen3.8-Flash-Next] Stage 3 WI3.1 + Stage 5C WI5C.1 + Stage 6 WI6.6a:
  // M<=4 & T=1 keep 16-SG (512-thr); M=5..8 switch to 4-SG (128-thr, 320 TGs) with
  // GridOrder=2 (token-first) for Affine4 planar (`kv_mode==2`) and GridOrder=0 for BF16 (`kv_mode==0`).
  const bool allow_t1_mma16sg =
      !qwen4_index_env_enabled("OMLX_M5_DISABLE_QSA_GQA12_MMA16SG_T1");
  const U32 flash_qsa_max_t = fn_s6_m16_qsa_disabled() ? 8U : 16U;
  const bool fn_s6_qsa_4sg_m58 =
      allow_q4_flash_gqa12_mma16sg && c.is_qwen4_exp &&
      c.hidden_size == 2560 && c.num_experts == 512 && gqa == 12U &&
      c.head_dim == 256 && (kv_mode == 2U || kv_mode == 0U) &&
      t >= 5U && t <= flash_qsa_max_t && gqa12_use_2pass &&
      !qwen4_index_env_enabled("OMLX_M5_DISABLE_QSA_GQA12_MMA16SG") &&
      !qwen4_index_env_enabled("OMLX_M5_DISABLE_FN_S6_QSA_V8");
  const bool use_q4_flash_gqa12_mma16sg =
      allow_q4_flash_gqa12_mma16sg && !fn_s6_qsa_4sg_m58 &&
      c.is_qwen4_exp && c.hidden_size == 2560 && c.num_experts == 512 &&
      gqa == 12U && c.head_dim == 256 && (kv_mode == 2U || kv_mode == 0U) &&
      ((t >= 2U && t <= 8U) || (t == 1U && allow_t1_mma16sg)) &&
      gqa12_use_2pass &&
      !qwen4_index_env_enabled("OMLX_M5_DISABLE_QSA_GQA12_MMA16SG");
  const bool use_q4_flash_gqa12_mma4sg_hi =
      fn_s6_qsa_4sg_m58 ||
      (allow_q4_flash_gqa12_mma16sg && !use_q4_flash_gqa12_mma16sg &&
       c.is_qwen4_exp && c.hidden_size == 2560 && c.num_experts == 512 &&
       gqa == 12U && c.head_dim == 256 && (kv_mode == 2U || kv_mode == 0U) &&
       t >= 2U && t <= 8U && gqa12_use_2pass &&
       qwen4_index_env_enabled("OMLX_M5_QSA_GQA12_MMA4SG_HIGH_TGS"));
  const bool use_q4_flash_gqa12_go2 = fn_s6_qsa_4sg_m58 && (kv_mode == 2U);
  const bool allow_self_merge =
      (is_qwen4_35b_att || use_q4_flash_gqa12_mma16sg ||
       use_q4_flash_gqa12_mma4sg_hi)
          ? qwen4_index_env_enabled("OMLX_M5_QSA_ALLOW_SELF_MERGE")
          : true;
  const bool bf16_allow_gqa12_mma =
      qwen4_index_env_enabled("OMLX_M5_QSA_BF16_GQA12_MMA");
  const bool gqa12_kv_eligible = (kv_mode != 0U) || bf16_allow_gqa12_mma;
  const bool gqa12_enable_bt = qwen4_qsa_gqa12_bt_enabled(
      gpu_cores,
      e.metal_context().capabilities().device.nax_i8_fp8_layout_available);
  const bool gqa12_token_eligible =
      (t == 1U) ||
      (gqa12_enable_bt &&
       (!tok_word.has_value() || is_qwen4_35b_att ||
        use_q4_flash_gqa12_mma16sg || use_q4_flash_gqa12_mma4sg_hi ||
        allow_dynamic_gqa12_bt) &&
       t <= ((fn_s6_qsa_4sg_m58 || tree_rows_ref.buffer != nullptr) ? 16U : 8U));

  // 0a. Short-Context T=1 Fast Path (`0 < env <= 512`, i.e. pos <= 511):
  //     Route directly to 0-atomic, 0-scratch `t1_single_pass_*_hd256`
  //     (24 TGs x 256 thr = 192 SGs, with 0-barrier `fast_1sg` bypass for
  //     total_blocks <= 2 / pos <= 10; proven 0.337 ms at pos=511 on M5 Ultra).
  if (!disable_gqa12_mma && allow_split && t == 1U && env > 0U && env <= 512U) {
    const char *single_fn =
        (kv_mode == 2U)
            ? "qwen4_sparse_attention_t1_single_pass_affine4_planar_hd256"
            : (kv_mode == 1U)
                  ? "qwen4_sparse_attention_t1_single_pass_affine4_legacy_hd256"
                  : "qwen4_sparse_attention_t1_single_pass_bf16_hd256";
    auto &att = e.emit(
        "qwen_forward", single_fn, {.width = 256U, .height = U64(t) * U64(qh)},
        {.width = 256U},
        {q_ref, gate_ref, state_k, state_v, mix_ref, table_ref, selected_ref});
    param_offsets.push_back(
        e.dynamic(att, 7, std::move(params), tok_word, pos_word));
    e.constant(att, 8, words({ratio, topk, kv_mode, 1U}));
    e.profile.split_attention = true;
    e.profile.split_count = 1U;
    e.profile.split_workspace_bytes = 0ULL;
    e.profile.attention_kernel = single_fn;
    e.profile.attention_grid = att.grid;
    e.profile.attention_merge_kernel.clear();
    return param_offsets;
  }

  // 0b. P2 Stage-1b 4-Barrier Q-in-Registers GQA-12 BK=16 `simdgroup_matrix`
  //     Flash-Decoding (`env == 0 || env > 512`):
  //     - Default (`OMLX_M5_QSA_GQA12_2PASS=1`): 2-pass `40-split`
  //       `gqa12_mma_split_partial_*_hd256` (80 TGs = 100% 80-core saturation,
  //       0 cross-TG atomics!) + existing fast 24-TG `split_merge_hd256`.
  //     - Self-merge (`OMLX_M5_QSA_GQA12_2PASS=0`): 1-pass
  //       `gqa12_mma_split_fused_*_hd256`.
  const U32 mma_base_tgs = t * kvh * tgs_per_kv;
  // [MODEL:Qwen4-35B-A3B] Stage 5 Work Item 1B (+ Stage 4A T=1 unlock):
  // 256-thr (8-SG, <=54 GPR, 0 B spill) exact [8, 256] GQA-8 MMA Split-KV
  // eliminating gqa12_mma's 50% dead rows & 108-GPR cliff (Affine4 planar) and
  // SIMT 32x redundant KV reads (BF16 FP32 HDR-safe).
  const bool allow_t1_q4_35b_gqa8 =
      !qwen4_index_env_enabled("OMLX_M5_DISABLE_Q4_S10_QSA_T1_GQA8");
  const bool use_q4_35b_gqa8_mma =
      allow_q4_35b_gqa8_mma && c.is_qwen4_exp && c.hidden_size == 2048 &&
      c.num_experts == 256 && gqa == 8U && c.head_dim == 256 &&
      (kv_mode == 2U || kv_mode == 0U) &&
      ((t >= 2U && t <= (tree_rows_ref.buffer != nullptr ? 16U : 8U)) ||
       (t == 1U && allow_t1_q4_35b_gqa8)) &&
      gqa12_use_2pass && !qwen4_index_env_enabled("OMLX_M5_DISABLE_QSA_GQA8_MMA");
  if ((gqa12_kv_eligible || use_q4_35b_gqa8_mma ||
       use_q4_flash_gqa12_mma16sg || use_q4_flash_gqa12_mma4sg_hi) &&
      !disable_gqa12_mma && allow_split && gqa12_token_eligible &&
      gqa >= 6U && gqa <= 12U && ratio == 4U && page_tokens >= 4U &&
      (page_tokens & 3U) == 0U && mma_base_tgs <= 128U) {
    const bool has_split_bufs =
        split_max.buffer != nullptr && split_sum.buffer != nullptr &&
        split_output.buffer != nullptr;
    const U64 mma_elem_bytes = (kv_mode == 0U) ? 4ULL : 2ULL;
    const U64 meta_unit = U64(t) * U64(qh) * 4ULL;
    const U64 out_unit = U64(t) * U64(qh) * 256ULL * mma_elem_bytes;
    const U32 max_fit =
        has_split_bufs
            ? U32(std::min<U64>(
                  {std::min(split_max.bytes, split_sum.bytes) / meta_unit,
                   split_output.bytes / out_unit, 64ULL}))
            : 1U;
    const bool high_occ_mma = use_q4_35b_gqa8_mma ||
                              use_q4_flash_gqa12_mma16sg ||
                              use_q4_flash_gqa12_mma4sg_hi;
    const U32 target_tgs = qwen4_qsa_mma_target_tgs(
        gpu_cores, t, high_occ_mma, use_q4_flash_gqa12_mma16sg);
    const U32 target_splits = std::max<U32>(
        1U, (target_tgs + mma_base_tgs - 1U) / mma_base_tgs);
    const U32 max_ctx_blocks =
        (env > 0U)
            ? std::min<U32>(topk, std::max<U32>(1U, (env + ratio - 1U) / ratio))
            : (topk + 1U);
    const U32 max_tiles = std::max<U32>(1U, (max_ctx_blocks + 3U) / 4U);
    const U32 mma_splits = std::min({target_splits, max_fit, max_tiles});

    const bool disable_attn_1split =
        qwen4_index_env_enabled("OMLX_M5_DISABLE_Q4_S10_ATTN_1SPLIT");
    // [MODEL:Qwen4-35B-A3B] M5 Ultra falsification (S1C-c): short-context
    // 1-split direct-write regressed verify_t8 sage2_minf_attn by +41..+65 us
    // (0.3664 -> 0.4078/0.4310 ms) due to 80-core occupancy drop. Default OFF
    // (0U); opt in via OMLX_M5_Q4_S10_ATTN_1SPLIT_MAX_ENV=<N>. Mandatory
    // mma_splits == 1U fallback and single-active split_merge stay active.
    U32 max_1split_env = 0U;
    if (const char *env_a1s = std::getenv("OMLX_M5_Q4_S10_ATTN_1SPLIT_MAX_ENV");
        env_a1s != nullptr && env_a1s[0] != '\0') {
      char *endp = nullptr;
      const unsigned long parsed = std::strtoul(env_a1s, &endp, 10);
      if (endp != env_a1s) {
        max_1split_env = U32(parsed);
      }
    }
    const bool use_q4_35b_gqa8_direct =
        use_q4_35b_gqa8_mma && !disable_attn_1split &&
        (mma_splits == 1U ||
         (env > 0U && env <= max_1split_env && t >= 2U));
    if (use_q4_35b_gqa8_direct) {
      const char *direct_fn =
          (tree_rows_ref.buffer != nullptr)
              ? ((kv_mode == 0U)
                     ? "qwen4_sparse_attention_gqa8_mma_direct_tree_bf16_f32_hd256"
                     : "qwen4_sparse_attention_gqa8_mma_direct_tree_affine4_planar_hd256")
              : ((kv_mode == 0U)
                     ? "qwen4_sparse_attention_gqa8_mma_direct_bf16_f32_hd256"
                     : "qwen4_sparse_attention_gqa8_mma_direct_affine4_planar_hd256");
      MetalDispatchDescriptor &direct_att =
          (tree_rows_ref.buffer != nullptr)
              ? e.emit("qwen_forward", direct_fn,
                       {.width = 256U, .height = mma_base_tgs}, {.width = 256U},
                       {q_ref, gate_ref, state_k, state_v, mix_ref, table_ref,
                        selected_ref, tree_rows_ref})
              : e.emit("qwen_forward", direct_fn,
                       {.width = 256U, .height = mma_base_tgs}, {.width = 256U},
                       {q_ref, gate_ref, state_k, state_v, mix_ref, table_ref,
                        selected_ref});
      const auto direct_grid = direct_att.grid;
      if (tree_rows_ref.buffer != nullptr) {
        param_offsets.push_back(
            e.dynamic(direct_att, 8, std::move(params), tok_word, pos_word));
        e.constant(direct_att, 9, words({ratio, topk, kv_mode, 1U}));
      } else {
        param_offsets.push_back(
            e.dynamic(direct_att, 7, std::move(params), tok_word, pos_word));
        e.constant(direct_att, 8, words({ratio, topk, kv_mode, 1U}));
      }
      e.profile.split_attention = (env > 0U);
      e.profile.split_count = 1U;
      e.profile.split_workspace_bytes = 0ULL;
      e.profile.attention_kernel = direct_fn;
      e.profile.attention_grid = direct_grid;
      e.profile.attention_merge_kernel.clear();
      return param_offsets;
    }

    if (has_split_bufs && gqa12_use_2pass && mma_splits >= 2U &&
        (tree_rows_ref.buffer == nullptr || use_q4_35b_gqa8_mma)) {
      const char *partial_fn =
          (tree_rows_ref.buffer != nullptr)
              ? ((kv_mode == 0U)
                     ? "qwen4_sparse_attention_gqa8_mma_split_partial_tree_bf16_f32_hd256"
                     : "qwen4_sparse_attention_gqa8_mma_split_partial_tree_affine4_planar_hd256")
              : (use_q4_flash_gqa12_mma16sg
                     ? ((kv_mode == 0U)
                            ? "qwen4_sparse_attention_gqa12_mma16sg_split_partial_bf16_f32_hd256"
                            : "qwen4_sparse_attention_gqa12_mma16sg_split_partial_affine4_planar_hd256")
                     : use_q4_35b_gqa8_mma
                           ? ((kv_mode == 0U)
                                  ? "qwen4_sparse_attention_gqa8_mma_split_partial_bf16_f32_hd256"
                                  : "qwen4_sparse_attention_gqa8_mma_split_partial_affine4_planar_hd256")
                           : (kv_mode == 2U)
                                 ? (use_q4_flash_gqa12_go2
                                        ? "qwen4_sparse_attention_gqa12_mma_split_partial_affine4_planar_go2_hd256"
                                        : "qwen4_sparse_attention_gqa12_mma_split_partial_affine4_planar_hd256")
                                 : (kv_mode == 1U)
                                       ? "qwen4_sparse_attention_gqa12_mma_split_partial_affine4_legacy_hd256"
                                       : "qwen4_sparse_attention_gqa12_mma_split_partial_bf16_f32_hd256");
      const U32 partial_thr =
          use_q4_flash_gqa12_mma16sg ? 512U : (use_q4_35b_gqa8_mma ? 256U : 128U);
      const char *merge_fn =
          (kv_mode == 0U) ? "qwen4_sparse_attention_split_merge_f32_hd256"
                          : "qwen4_sparse_attention_split_merge_hd256";
      const U64 partial_w =
          (tree_rows_ref.buffer == nullptr && use_q4_flash_gqa12_go2)
              ? (U64(t) * U64(partial_thr))
              : (U64(mma_splits) * U64(partial_thr));
      const U64 partial_h =
          (tree_rows_ref.buffer == nullptr && use_q4_flash_gqa12_go2)
              ? (U64(mma_splits) * U64(tgs_per_tok))
              : mma_base_tgs;
      MetalDispatchDescriptor &partial =
          (tree_rows_ref.buffer != nullptr)
              ? e.emit("qwen_forward", partial_fn,
                       {.width = partial_w, .height = partial_h},
                       {.width = partial_thr},
                       {q_ref, state_k, state_v, split_max, split_sum,
                        split_output, table_ref, selected_ref, tree_rows_ref})
              : e.emit("qwen_forward", partial_fn,
                       {.width = partial_w, .height = partial_h},
                       {.width = partial_thr},
                       {q_ref, state_k, state_v, split_max, split_sum,
                        split_output, table_ref, selected_ref});
      const auto partial_grid = partial.grid;
      if (tree_rows_ref.buffer != nullptr) {
        param_offsets.push_back(
            e.dynamic(partial, 9, params, tok_word, pos_word));
        e.constant(partial, 10, words({ratio, topk, kv_mode, mma_splits}));
      } else {
        param_offsets.push_back(
            e.dynamic(partial, 8, params, tok_word, pos_word));
        e.constant(partial, 9, words({ratio, topk, kv_mode, mma_splits}));
      }

      auto &merge = e.emit(
          "qwen_forward", merge_fn,
          {.width = 128U, .height = U64(t) * U64(qh)}, {.width = 128U},
          {gate_ref, split_max, split_sum, split_output, mix_ref});
      const auto merge_grid = merge.grid;
      param_offsets.push_back(
          e.dynamic(merge, 5, std::move(params), tok_word, pos_word));
      e.constant(merge, 6, words({ratio, topk, kv_mode, mma_splits}));

      if (env > 0U) {
        e.profile.split_attention = true;
      }
      e.profile.split_count = mma_splits;
      e.profile.split_workspace_bytes =
          U64(t) * U64(qh) * U64(mma_splits) * (8ULL + 256ULL * mma_elem_bytes);
      e.profile.attention_kernel = partial_fn;
      e.profile.attention_grid = partial_grid;
      e.profile.attention_merge_kernel = merge_fn;
      e.profile.attention_merge_grid = merge_grid;
      return param_offsets;
    }

    if (allow_self_merge && !gqa12_use_2pass && mma_splits >= 1U &&
        split_done.buffer != nullptr &&
        split_done.bytes >= U64(mma_base_tgs) * 4ULL) {
      const char *mma_fn =
          (kv_mode == 2U)
              ? "qwen4_sparse_attention_gqa12_mma_split_fused_affine4_planar_hd256"
              : (kv_mode == 1U)
                    ? "qwen4_sparse_attention_gqa12_mma_split_fused_affine4_legacy_hd256"
                    : "qwen4_sparse_attention_gqa12_mma_split_fused_bf16_hd256";
      auto &mma = e.emit(
          "qwen_forward", mma_fn,
          {.width = U64(mma_splits) * 128U, .height = mma_base_tgs},
          {.width = 128U},
          {q_ref, gate_ref, state_k, state_v, mix_ref, split_max, split_sum,
           split_output, split_done, table_ref, selected_ref});
      param_offsets.push_back(
          e.dynamic(mma, 11, std::move(params), tok_word, pos_word));
      e.constant(mma, 12, words({ratio, topk, kv_mode, mma_splits}));

      if (env > 0U) {
        e.profile.split_attention = true;
      }
      e.profile.split_count = mma_splits;
      e.profile.split_workspace_bytes =
          (mma_splits > 1U)
              ? (U64(t) * U64(qh) * U64(mma_splits) * (8ULL + 256ULL * 2ULL))
              : 0ULL;
      e.profile.attention_kernel = mma_fn;
      e.profile.attention_grid = mma.grid;
      e.profile.attention_merge_kernel.clear();
      return param_offsets;
    }
  }

  if (tree_rows_ref.buffer != nullptr) {
    const U32 fb_hptg = std::min<U32>(8U, std::max<U32>(1U, gqa));
    const U32 fb_tgs_per_kv = (gqa + fb_hptg - 1U) / fb_hptg;
    const U32 fb_tgs_per_tok = kvh * fb_tgs_per_kv;
    const Ref gate_safe = (gate_ref.buffer != nullptr) ? gate_ref : q_ref;
    const Ref sel_safe =
        (selected_ref.buffer != nullptr) ? selected_ref : table_ref;
    auto &att = e.emit(
        "qwen_forward", "qwen4_sparse_attention_tree",
        {.width = U64(fb_hptg) * 32U, .height = U64(t) * U64(fb_tgs_per_tok)},
        {.width = U64(fb_hptg) * 32U},
        {q_ref, gate_safe, state_k, state_v, mix_ref, table_ref, sel_safe,
         tree_rows_ref});
    param_offsets.push_back(
        e.dynamic(att, 8, std::move(params), tok_word, pos_word));
    e.constant(att, 9, words({ratio, topk, kv_mode, 0U}));
    e.profile.split_count = 1U;
    e.profile.attention_kernel = "qwen4_sparse_attention_tree";
    e.profile.attention_grid = att.grid;
    e.profile.attention_merge_kernel.clear();
    return param_offsets;
  }

  // 1. 1-Dispatch Self-Merging Split-KV (3 Q-heads/TG, 1 SG = 32 thr/TG,
  //    0 B TG SRAM, 0 TG barriers, 8 base TGs for T=1 -> 8-10 splits = 64-80
  //    TGs, 8 parallel merge TGs):
  //    Keeps 100% 3-head register amortization of Affine4 K/V dequant while
  //    cutting atomic scratch 3.2x-4x and eliminating ALL 12 `split_merge`
  //    dispatches & -12 UltraFusion ICB barriers across ALL context lengths!
  const U32 fused_tgs_per_kv = (gqa + 2U) / 3U;
  const U32 fused_base_tgs = t * kvh * fused_tgs_per_kv;
  if (allow_self_merge && kv_mode != 0U && allow_split &&
      split_done.buffer != nullptr &&
      split_done.bytes >= U64(fused_base_tgs) * 4ULL &&
      fused_base_tgs <= 128U && split_max.buffer != nullptr &&
      split_sum.buffer != nullptr && split_output.buffer != nullptr) {
    const U64 meta_unit = U64(t) * U64(qh) * 4ULL;
    const U64 out_unit = U64(t) * U64(qh) * 256ULL * 2ULL; // half4 partials
    const U64 max_meta =
        std::min(split_max.bytes, split_sum.bytes) / meta_unit;
    const U64 max_out = split_output.bytes / out_unit;
    const U32 max_fit = U32(std::min<U64>({max_meta, max_out, 64ULL}));
    const U32 target_tgs =
        qwen4_qsa_split_fused_target_tgs(gpu_cores, env > 0U && env <= 512U);
    const U32 target_splits = std::max<U32>(
        1U, (target_tgs + fused_base_tgs - 1U) / fused_base_tgs);
    const U32 max_ctx_blocks =
        (env > 0U) ? std::min<U32>(topk, std::max<U32>(1U, env / ratio)) : topk;
    const U32 fused_splits =
        std::min({target_splits, max_fit, std::max<U32>(1U, max_ctx_blocks)});
    if (fused_splits >= 1U) {
      const char *fused_fn =
          (kv_mode == 2U)
              ? "qwen4_sparse_attention_split_fused_affine4_planar_hd256"
              : (kv_mode == 1U)
                    ? "qwen4_sparse_attention_split_fused_affine4_legacy_hd256"
                    : "qwen4_sparse_attention_split_fused_bf16_hd256";
      auto &fused = e.emit(
          "qwen_forward", fused_fn,
          {.width = U64(fused_splits) * 32U, .height = fused_base_tgs},
          {.width = 32U},
          {q_ref, gate_ref, state_k, state_v, mix_ref, split_max, split_sum,
           split_output, split_done, table_ref, selected_ref});
      param_offsets.push_back(
          e.dynamic(fused, 11, std::move(params), tok_word, pos_word));
      e.constant(fused, 12, words({ratio, topk, kv_mode, fused_splits}));

      if (env > 0U) {
        e.profile.split_attention = true;
      }
      e.profile.split_count = fused_splits;
      e.profile.split_workspace_bytes =
          U64(t) * U64(qh) * U64(fused_splits) * (8ULL + 256ULL * 2ULL);
      e.profile.attention_kernel = fused_fn;
      e.profile.attention_grid = fused.grid;
      e.profile.attention_merge_kernel.clear();
      return param_offsets;
    }
  }

  // 2. Short-context single-pass fallback (when no `split_done`, e.g. MTP):
  //    24*t TGs x 8 SGs -> 0 atomics, 0 scratch DRAM, 0 split_merge dispatch!
  if (allow_split && env > 0U && env <= 512U && t <= 8U) {
    const char *single_fn =
        (kv_mode == 2U)
            ? "qwen4_sparse_attention_t1_single_pass_affine4_planar_hd256"
            : (kv_mode == 1U)
                  ? "qwen4_sparse_attention_t1_single_pass_affine4_legacy_hd256"
                  : "qwen4_sparse_attention_t1_single_pass_bf16_hd256";
    auto &att = e.emit(
        "qwen_forward", single_fn, {.width = 256U, .height = U64(t) * U64(qh)},
        {.width = 256U},
        {q_ref, gate_ref, state_k, state_v, mix_ref, table_ref, selected_ref});
    param_offsets.push_back(
        e.dynamic(att, 7, std::move(params), tok_word, pos_word));
    e.constant(att, 8, words({ratio, topk, kv_mode, 1U}));
    if (env > 0U) {
      e.profile.split_attention = true;
    }
    e.profile.split_count = 1U;
    e.profile.attention_kernel = single_fn;
    e.profile.attention_grid = att.grid;
    e.profile.attention_merge_kernel.clear();
    return param_offsets;
  }

  // 3. 2-dispatch Split-KV (FP32 partials for BF16 KV; half4 for Affine4).
  U32 qsa_splits = 1U;
  if (allow_split && base_tgs < 64ULL && split_max.buffer != nullptr &&
      split_sum.buffer != nullptr && split_output.buffer != nullptr) {
    const U64 meta_unit = U64(t) * U64(qh) * 4ULL;
    const U64 out_unit =
        U64(t) * U64(qh) * 256ULL * (kv_mode == 0U ? 4ULL : 2ULL);
    const U64 max_meta =
        std::min(split_max.bytes, split_sum.bytes) / meta_unit;
    const U64 max_out = split_output.bytes / out_unit;
    const U32 max_fit = U32(std::min<U64>({max_meta, max_out, 64ULL}));
    const U32 target_tgs = qwen4_qsa_split_2pass_target_tgs(gpu_cores);
    const U32 target_splits =
        U32((U64(target_tgs) + base_tgs - 1ULL) / base_tgs);
    const U32 max_ctx_blocks =
        (env > 0U) ? std::min<U32>(topk, std::max<U32>(1U, env / ratio)) : topk;
    qsa_splits =
        std::min({target_splits, max_fit, std::max<U32>(1U, max_ctx_blocks)});
  }

  if (qsa_splits >= 2U) {
    const char *partial_fn =
        (kv_mode == 2U)
            ? "qwen4_sparse_attention_split_partial_affine4_planar_hd256"
            : (kv_mode == 1U)
                  ? "qwen4_sparse_attention_split_partial_affine4_legacy_hd256"
                  : "qwen4_sparse_attention_split_partial_bf16_f32_hd256";
    auto &partial = e.emit(
        "qwen_forward", partial_fn,
        {.width = U64(qsa_splits) * U64(tg_threads), .height = base_tgs},
        {.width = tg_threads},
        {q_ref, state_k, state_v, split_max, split_sum, split_output, table_ref,
         selected_ref});
    param_offsets.push_back(e.dynamic(partial, 8, params, tok_word, pos_word));
    e.constant(partial, 9, words({ratio, topk, kv_mode, qsa_splits}));

    const char *merge_fn =
        (kv_mode == 0U) ? "qwen4_sparse_attention_split_merge_f32_hd256"
                        : "qwen4_sparse_attention_split_merge_hd256";
    auto &merge = e.emit(
        "qwen_forward", merge_fn,
        {.width = 128U, .height = U64(t) * U64(qh)}, {.width = 128U},
        {gate_ref, split_max, split_sum, split_output, mix_ref});
    param_offsets.push_back(
        e.dynamic(merge, 5, std::move(params), tok_word, pos_word));
    e.constant(merge, 6, words({ratio, topk, kv_mode, qsa_splits}));

    if (env > 0U) {
      e.profile.split_attention = true;
    }
    e.profile.split_count = qsa_splits;
    e.profile.split_workspace_bytes =
        U64(t) * U64(qh) * U64(qsa_splits) *
        (8ULL + 256ULL * (kv_mode == 0U ? 4ULL : 2ULL));
    e.profile.attention_kernel = partial_fn;
    e.profile.attention_grid = partial.grid;
    e.profile.attention_merge_kernel = merge_fn;
    e.profile.attention_merge_grid = merge.grid;
    return param_offsets;
  }

  // [MODEL:Qwen4-35B-A3B] Stage 8 WI2: 10L QSA Prefill G=4 Exact-Union
  // Shared-KV 8-SG Dual-Half [16, 256] NAX kernel (exact mask4 union across
  // 4 consecutive queries, zero dead MMA rows, <= 14.5 KiB SRAM, 0 B spill).
  constexpr U64 kQsaUnionG4Stride = 2052ULL;
  const U32 num_g4_groups = (t + 3U) / 4U;
  const U64 need_union_packed_bytes =
      U64(num_g4_groups) * kQsaUnionG4Stride * 4ULL;
  const U64 need_union_count_bytes = U64(num_g4_groups) * 4ULL;
  const bool use_q4_prefill_g4 =
      use_nax_prefill && allow_q4_35b_prefill_g4 && c.is_qwen4_exp &&
      c.hidden_size == 2048 && c.num_experts == 256 && gqa == 8U &&
      c.head_dim == 256 && ratio == 4U && t >= 4U && topk > 0U &&
      topk <= 512U && (kv_mode == 2U || kv_mode == 0U) &&
      qsa_union_packed.buffer != nullptr &&
      qsa_union_packed.bytes >= need_union_packed_bytes &&
      qsa_union_count.buffer != nullptr &&
      qsa_union_count.bytes >= need_union_count_bytes &&
      !qwen4_index_env_enabled("OMLX_M5_DISABLE_Q4_PREFILL_RTB") &&
      !qwen4_index_env_enabled("OMLX_M5_DISABLE_Q4_PREFILL_G4");
  // [MODEL:Qwen3.8-Flash-Next] Stage 3 WI3.2: 12L QSA Prefill G=4 Exact-Union
  // 3-Tile [48, 256] GQA=12 NAX kernel (384 thr, 0 dead MMA rows, <= 10.8 KiB SRAM, 0 B spill).
  const bool use_q4_flash_prefill_g4 =
      use_nax_prefill && allow_q4_flash_prefill_g4 && c.is_qwen4_exp &&
      c.hidden_size == 2560 && c.num_experts == 512 && gqa == 12U &&
      c.head_dim == 256 && ratio == 4U && t >= 4U && topk > 0U &&
      topk <= 512U && (kv_mode == 2U || kv_mode == 0U) &&
      qsa_union_packed.buffer != nullptr &&
      qsa_union_packed.bytes >= need_union_packed_bytes &&
      qsa_union_count.buffer != nullptr &&
      qsa_union_count.bytes >= need_union_count_bytes &&
      !qwen4_index_env_enabled("OMLX_M5_DISABLE_Q4_PREFILL_RTB") &&
      !qwen4_index_env_enabled("OMLX_M5_DISABLE_Q4_PREFILL_G4");
  if (use_q4_prefill_g4 || use_q4_flash_prefill_g4) {
    const Ref gate_safe = (gate_ref.buffer != nullptr) ? gate_ref : q_ref;
    const Ref sel_safe =
        (selected_ref.buffer != nullptr) ? selected_ref : table_ref;
    // [MODEL:Qwen4-35B-A3B] Stage 3B (WI-P3b): Split-KV for shallow / tail G=4 chunks.
    if (use_q4_prefill_g4 && !use_q4_flash_prefill_g4 &&
        !qwen4_index_env_enabled("OMLX_M5_DISABLE_Q4_S10_QSA_CHUNK_SPLIT") &&
        split_max.buffer != nullptr && split_sum.buffer != nullptr &&
        split_output.buffer != nullptr) {
      auto read_u32_env = [](const char *name, U32 defv) -> U32 {
        const char *val = std::getenv(name);
        if (!val || val[0] == '\0')
          return defv;
        char *endp = nullptr;
        const unsigned long parsed = std::strtoul(val, &endp, 10);
        return (endp != val) ? U32(parsed) : defv;
      };
      const U32 max_t =
          read_u32_env("OMLX_M5_Q4_S10_QSA_CHUNK_SPLIT_MAX_T", 1024U);
      const U32 min_entries = std::min<U32>(
          65535U,
          read_u32_env("OMLX_M5_Q4_S10_QSA_CHUNK_SPLIT_MIN_ENTRIES", 128U));
      const U64 g4_base_tgs = U64(num_g4_groups) * U64(kvh);
      const U64 target_tgs = std::max<U64>(32ULL, 2ULL * U64(gpu_cores));
      if (t <= max_t && g4_base_tgs < target_tgs) {
        const U64 elem_bytes = (kv_mode == 0U) ? 4ULL : 2ULL;
        const U64 meta_unit = U64(t) * U64(qh) * 4ULL;
        const U64 out_unit = U64(t) * U64(qh) * 256ULL * elem_bytes;
        const U32 max_fit = U32(std::min<U64>(
            {std::min(split_max.bytes, split_sum.bytes) / meta_unit,
             split_output.bytes / out_unit, 16ULL}));
        const U32 target_splits =
            U32((target_tgs + g4_base_tgs - 1ULL) / g4_base_tgs);
        const U32 chunk_splits = std::min<U32>(target_splits, max_fit);
        if (chunk_splits >= 2U) {
          const char *split_fn =
              (kv_mode == 2U)
                  ? "qwen4_sparse_attention_prefill_g4_nax_split_partial_affine4_planar_hd256"
                  : "qwen4_sparse_attention_prefill_g4_nax_split_partial_bf16_hd256";
          const char *merge_fn =
              (kv_mode == 0U) ? "qwen4_sparse_attention_split_merge_f32_hd256"
                              : "qwen4_sparse_attention_split_merge_hd256";
          auto &un = e.emit(
              "attention_sage2", "qwen4_qsa_prefill_union_g4",
              {.width = 128U, .height = U64(num_g4_groups)}, {.width = 128U},
              {sel_safe, qsa_union_packed, qsa_union_count});
          param_offsets.push_back(e.dynamic(un, 3, params, tok_word, pos_word));
          e.constant(un, 4, words({ratio, topk, kv_mode, 0U}));

          auto &partial = e.emit(
              "attention_sage2", split_fn,
              {.width = U64(chunk_splits) * 256ULL, .height = g4_base_tgs},
              {.width = 256U},
              {q_ref, state_k, state_v, split_max, split_sum, split_output,
               table_ref, qsa_union_packed, qsa_union_count});
          const auto partial_grid = partial.grid;
          param_offsets.push_back(
              e.dynamic(partial, 9, params, tok_word, pos_word));
          e.constant(partial, 10,
                     words({ratio, topk, kv_mode,
                            (min_entries << 16U) | chunk_splits}));

          auto &merge = e.emit(
              "qwen_forward", merge_fn,
              {.width = 128U, .height = U64(t) * U64(qh)}, {.width = 128U},
              {gate_safe, split_max, split_sum, split_output, mix_ref});
          const auto merge_grid = merge.grid;
          param_offsets.push_back(
              e.dynamic(merge, 5, std::move(params), tok_word, pos_word));
          e.constant(merge, 6, words({ratio, topk, kv_mode, chunk_splits}));

          if (mark_used_sage2) {
            e.profile.used_sage2 = true;
          }
          if (env > 0U) {
            e.profile.split_attention = true;
          }
          e.profile.split_count = chunk_splits;
          e.profile.split_workspace_bytes =
              U64(t) * U64(qh) * U64(chunk_splits) *
              (8ULL + 256ULL * elem_bytes);
          e.profile.attention_kernel = split_fn;
          e.profile.attention_grid = partial_grid;
          e.profile.attention_merge_kernel = merge_fn;
          e.profile.attention_merge_grid = merge_grid;
          return param_offsets;
        }
      }
    }

    const char *g4_fn =
        use_q4_flash_prefill_g4
            ? ((kv_mode == 2U)
                   ? "qwen4_sparse_attention_prefill_g4_gqa12_nax_affine4_planar_hd256"
                   : "qwen4_sparse_attention_prefill_g4_gqa12_nax_bf16_hd256")
            : ((kv_mode == 2U)
                   ? "qwen4_sparse_attention_prefill_g4_nax_affine4_planar_hd256"
                   : "qwen4_sparse_attention_prefill_g4_nax_bf16_hd256");
    const U32 g4_thr = use_q4_flash_prefill_g4 ? 384U : 256U;
    auto &un = e.emit(
        "attention_sage2", "qwen4_qsa_prefill_union_g4",
        {.width = 128U, .height = U64(num_g4_groups)}, {.width = 128U},
        {sel_safe, qsa_union_packed, qsa_union_count});
    param_offsets.push_back(e.dynamic(un, 3, params, tok_word, pos_word));
    e.constant(un, 4, words({ratio, topk, kv_mode, 0U}));

    auto &att = e.emit(
        "attention_sage2", g4_fn,
        {.width = g4_thr, .height = U64(num_g4_groups) * U64(kvh)},
        {.width = g4_thr},
        {q_ref, gate_safe, state_k, state_v, mix_ref, table_ref,
         qsa_union_packed, qsa_union_count});
    param_offsets.push_back(
        e.dynamic(att, 8, std::move(params), tok_word, pos_word));
    e.constant(att, 9, words({ratio, topk, kv_mode, 0U}));
    if (mark_used_sage2) {
      e.profile.used_sage2 = true;
    }
    e.profile.attention_kernel = g4_fn;
    e.profile.attention_grid = att.grid;
    return param_offsets;
  }

  if (use_nax_prefill &&
      !qwen4_index_env_enabled("OMLX_M5_DISABLE_Q4_PREFILL_RTB") &&
      t >= 16U && (kv_mode == 2U || kv_mode == 0U)) {
    const char *nax_fn =
        (kv_mode == 2U)
            ? "qwen4_sparse_attention_prefill_nax_affine4_planar_hd256"
            : "qwen4_sparse_attention_prefill_nax_bf16_hd256";
    const Ref gate_safe = (gate_ref.buffer != nullptr) ? gate_ref : q_ref;
    const Ref sel_safe =
        (selected_ref.buffer != nullptr) ? selected_ref : table_ref;
    auto &att = e.emit(
        "attention_sage2", nax_fn,
        {.width = 128U, .height = std::max<U64>(1ULL, base_tgs)},
        {.width = 128U},
        {q_ref, gate_safe, state_k, state_v, mix_ref, table_ref, sel_safe});
    param_offsets.push_back(
        e.dynamic(att, 7, std::move(params), tok_word, pos_word));
    e.constant(att, 8, words({ratio, topk, kv_mode, 0U}));
    if (mark_used_sage2) {
      e.profile.used_sage2 = true;
    }
    e.profile.attention_kernel = nax_fn;
    e.profile.attention_grid = att.grid;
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
