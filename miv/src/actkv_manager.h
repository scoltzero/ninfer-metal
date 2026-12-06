#pragma once

#include <cstdint>
#include <deque>
#include <span>
#include <vector>

#include "omlx_m5/kv_accel.h"
#include "omlx_m5/kv_page_pool.h"

namespace omlx::m5 {

struct ActKvManagerOptions {
  // Multiplier applied to LRFU accumulation and ranking for tool-call / action
  // span pages (longer half-life lambda_action = sqrt(lambda_normal)).
  float action_retention_weight = 1.5F;
  // Sliding-window length for confidence min-pooling.
  std::uint32_t confidence_window = 16;
  // Confidence thresholds for adaptive budget scaling in [min_budget, B]:
  //   min_conf <= low_confidence_threshold  -> full Budget B
  //   min_conf >= high_confidence_threshold -> min_budget (still >= Sink + R)
  float low_confidence_threshold = 0.50F;
  float high_confidence_threshold = 0.95F;
  // Minimum adaptive fraction of Budget B (always clamped >= Sink + Pinned + R).
  float min_budget_fraction = 0.50F;
};

struct ActKvEvictionPlan {
  bool should_evict = false;
  std::uint32_t effective_budget_pages = 0;
  std::uint32_t protected_pages = 0;
  std::vector<std::uint32_t> keep_logical_pages;
  std::vector<std::uint32_t> evict_logical_pages;
};

// Subband positive/negative query projection per (layer, kv_head) matching the
// 8-subband bounding box layout of KvAffine4PageSummary.
struct QuerySubbandHeadProfile {
  float q_pos[8] = {};
  float q_neg[8] = {};
};

// Post-RoPE tail query vectors across evictable attention layers for exact
// per-dimension sparse retrieval-head Quest cold-page screening.
struct TailQueryVectors {
  std::uint32_t layer_count = 0;   // evictable full-attn layers
  std::uint32_t query_heads = 0;   // num_attention_heads
  std::uint32_t kv_heads = 0;      // num_key_value_heads
  std::uint32_t head_dim = 0;      // head_dim D
  std::uint32_t window_tokens = 0; // <= 32 tail post-RoPE query tokens
  std::vector<float> q_f32;        // [layer_count][window_tokens][query_heads][head_dim]
};

struct ColdRecallCandidate {
  std::size_t cold_index = 0;
  std::uint32_t original_rope_pos = 0;
  std::uint32_t token_count = 0;
  float screen_score = 0.0F;
  bool action_span = false;
  bool is_l1_parked = false;
  std::uint32_t l1_physical_slot = UINT32_MAX;
  NvmePageHandle nvme_handle{};
};

// P1 ActKV-Lite page importance, adaptive budget, and P2 cold-page summary
// screening controller. Pure C++20 (NO Python, NO MLX).
class ActKvLiteManager final {
public:
  ActKvLiteManager(KvAccelConfig config, std::uint32_t resolved_budget_tokens,
                   std::uint32_t resolved_reserve_tokens,
                   std::uint32_t page_tokens = kDefaultKvPageTokens,
                   ActKvManagerOptions options = {});

  void reset();

  [[nodiscard]] const KvAccelConfig &config() const noexcept { return config_; }
  [[nodiscard]] std::uint32_t page_tokens() const noexcept {
    return page_tokens_;
  }
  [[nodiscard]] std::uint32_t max_budget_pages() const noexcept {
    return max_budget_pages_;
  }
  [[nodiscard]] std::uint32_t reserve_tokens() const noexcept {
    return reserve_tokens_;
  }
  [[nodiscard]] std::uint32_t reserve_pages() const noexcept {
    return reserve_pages_;
  }
  [[nodiscard]] float lambda_normal() const noexcept { return lambda_normal_; }
  [[nodiscard]] float lambda_action() const noexcept { return lambda_action_; }
  [[nodiscard]] std::uint64_t step_count() const noexcept { return step_; }
  [[nodiscard]] std::uint64_t total_evicted_pages() const noexcept {
    return total_evicted_pages_;
  }
  [[nodiscard]] std::uint64_t total_recalled_pages() const noexcept {
    return total_recalled_pages_;
  }

  // Confidence-driven adaptive budget observation (sliding-window min-pooling).
  void observe_step_confidence(float top1_confidence);
  void observe_step_entropy(float entropy_nats);
  [[nodiscard]] float min_pooled_confidence() const noexcept;
  [[nodiscard]] std::uint32_t
  effective_budget_pages(std::uint32_t protected_floor_pages = 0) const noexcept;

  // Counts active pages protected strictly due to SharedPinned prefix flags
  // (excluding Sink and Reserve R tail pages) so shared System+Tools prefixes
  // do not starve conversation middle-context budget or L1/L2 recall headroom.
  [[nodiscard]] std::uint32_t
  extra_pinned_pages(const KvPagePool &pool) const noexcept;

  // Action-Oriented LRFU scoring over active logical pages. Updates page_meta
  // inside `pool` so compaction and recall keep scores strictly synchronized.
  void observe_page_scores(std::span<const float> page_recovery_scores,
                           KvPagePool &pool);

  // Tags all active pages overlapping [start_rope_pos, end_rope_pos) as
  // tool-call / action-span pages with boosted retention weight and longer
  // half-life lambda.
  void mark_action_span_range(std::uint32_t start_rope_pos,
                              std::uint32_t end_rope_pos, KvPagePool &pool,
                              float initial_boost = 0.0F);

  // Computes eviction plan at `boundary`. Strictly refuses eviction when
  // `boundary == KvEvictionBoundary::DraftVerifyInProgress`.
  // Supports `KvEvictionBoundary::PrefillChunk` for streaming 512K/1M prefill
  // eviction inside decoupled small-UMA pools. When `target_max_active_pages > 0`,
  // caps the eviction target to free physical pages for upcoming chunks while
  // strictly protecting Sink + pinned + Reserve R + partial tail.
  [[nodiscard]] ActKvEvictionPlan
  plan_eviction(const KvPagePool &pool, KvEvictionBoundary boundary,
                std::uint32_t target_max_active_pages = 0) const;

  // Plans and executes CPU-side KvPagePool compaction when above budget at a
  // safe boundary.
  [[nodiscard]] KvCompactionResult
  maybe_evict(KvPagePool &pool, KvEvictionBoundary boundary,
              std::uint32_t target_max_active_pages = 0);

  // Computes the maximum active pages allowed before appending
  // `next_chunk_tokens` so physical pool headroom stays >= needed + margin.
  [[nodiscard]] std::uint32_t streaming_eviction_target_pages(
      const KvPagePool &pool, std::uint32_t next_chunk_tokens,
      std::uint32_t safety_margin_pages = 2) const noexcept;

  // Tracks active YaRN tier so cold-page screening NEVER mixes Post-RoPE KV
  // across different (rope_scaling_mode, effective_yarn_factor) tiers.
  void set_active_rope_scaling(RopeScalingMode mode,
                               double effective_yarn_factor);
  [[nodiscard]] RopeScalingMode active_rope_scaling_mode() const noexcept {
    return active_rope_mode_;
  }
  [[nodiscard]] double active_rope_yarn_factor() const noexcept {
    return active_rope_yarn_factor_;
  }
  [[nodiscard]] std::uint64_t active_rope_tier_hash() const noexcept {
    return active_rope_tier_hash_;
  }

  // P1/P2 evicted-page index (tracks both L1 UMA Parked pages and L2 NVMe Cold
  // pages) & semantic+positional Quest recall screening.
  void register_cold_page(ColdKvPageSummary summary);
  bool transition_l1_to_l2(std::uint32_t original_rope_pos,
                           NvmePageHandle handle);
  bool remove_cold_page(std::uint32_t original_rope_pos);
  bool remove_cold_page_by_slot(std::uint64_t nvme_slot_id);
  void clear_cold_pages();

  // Persistent full-64-token page summary cache across L0 <-> L1 transitions so
  // re-evicting a previously summarized full page skips the GPU kernel.
  void cache_full_page_summary(const ColdKvPageSummary &summary);
  [[nodiscard]] const ColdKvPageSummary *
  find_cached_full_page_summary(std::uint32_t original_rope_pos,
                                RopeScalingMode rope_mode,
                                double rope_yarn_factor) const noexcept;
  void restore_evicted_summaries(std::span<const ColdKvPageSummary> summaries);
  void record_recalled_pages(std::uint64_t count) noexcept {
    total_recalled_pages_ += count;
  }
  [[nodiscard]] std::span<const ColdKvPageSummary> cold_pages() const noexcept {
    return cold_pages_;
  }
  [[nodiscard]] std::size_t cold_page_count() const noexcept {
    return cold_pages_.size();
  }

  // Screens archived cold pages using KvAffine4PageSummary bounding-box upper
  // bounds + original_rope_pos recency + action_span retention.
  // Capped at min(config.kvmem_recall_top_pages, max_pages).
  // `query_profiles` may be empty (falls back to LRFU + action + recency) or
  // contain flattened [layer_count * kv_heads] or [kv_heads] entries.
  [[nodiscard]] std::vector<ColdRecallCandidate> screen_cold_pages(
      std::span<const QuerySubbandHeadProfile> query_profiles,
      std::uint32_t current_logical_rope_tokens,
      const KvPagePool *active_pool = nullptr,
      std::uint32_t max_pages = 0) const;

  // Screens archived cold pages using exact per-dimension int8 key bounding
  // boxes + per-(layer, q_head, token) z-scored sparse retrieval-head excess +
  // peak-ratio-weighted multi-token aggregation (falls back cleanly to the
  // 8-subband path when cold summaries have empty per-dim arrays).
  [[nodiscard]] std::vector<ColdRecallCandidate> screen_cold_pages(
      const TailQueryVectors &tail_queries,
      std::uint32_t current_logical_rope_tokens,
      const KvPagePool *active_pool = nullptr,
      std::uint32_t max_pages = 0) const;

  // Screens archived cold pages directly from native per-logical-page scores
  // (e.g. Qwen4 QSA Indexer max block score per 64-token page across resident
  // and cold `index_pooled` entries), enforcing strict YaRN tier isolation.
  [[nodiscard]] std::vector<ColdRecallCandidate>
  screen_cold_pages_by_logical_scores(
      std::span<const float> logical_page_scores,
      std::uint32_t current_logical_rope_tokens,
      const KvPagePool *active_pool = nullptr,
      std::uint32_t max_pages = 0) const;

  // Populates `dst.perdim_head_dim`, `dst.perdim_scales`, `dst.perdim_kmin_i8`,
  // and `dst.perdim_kmax_i8` with outward-rounded int8 per-dimension key bounds
  // from float key vectors shaped [layer_count][valid_tokens][kv_heads][head_dim].
  static void populate_perdim_key_summary_f32(
      ColdKvPageSummary &dst, std::span<const float> keys_f32,
      std::uint32_t layer_count, std::uint32_t kv_heads,
      std::uint32_t head_dim, std::uint32_t valid_tokens);

  // Helper to convert float query vectors [kv_heads * head_dim] into 8-subband
  // positive/negative profiles matching KvAffine4PageSummary.
  [[nodiscard]] static std::vector<QuerySubbandHeadProfile>
  build_query_subband_profiles(std::span<const float> query_vectors,
                               std::uint32_t head_count,
                               std::uint32_t head_dim);

  // Helper to convert raw FP16 bits to float (IEEE 754 binary16).
  [[nodiscard]] static float f16_bits_to_float(std::uint16_t bits) noexcept;
  [[nodiscard]] static std::uint16_t float_to_f16_bits(float value) noexcept;

private:
  KvAccelConfig config_;
  ActKvManagerOptions options_;
  std::uint32_t page_tokens_ = kDefaultKvPageTokens;
  std::uint32_t budget_tokens_ = 0;
  std::uint32_t reserve_tokens_ = 2048;
  std::uint32_t max_budget_pages_ = 0;
  std::uint32_t reserve_pages_ = 0;
  float lambda_normal_ = 0.95F;
  float lambda_action_ = 0.9746794F;

  std::uint64_t step_ = 0;
  std::uint64_t total_evicted_pages_ = 0;
  std::uint64_t total_recalled_pages_ = 0;
  RopeScalingMode active_rope_mode_ = RopeScalingMode::off;
  double active_rope_yarn_factor_ = 1.0;
  std::uint64_t active_rope_tier_hash_ =
      rope_scaling_tier_hash(RopeScalingMode::off, 1.0);
  std::deque<float> confidence_window_;
  std::vector<ColdKvPageSummary> cold_pages_;
  std::vector<ColdKvPageSummary> cached_full_page_summaries_;
};

} // namespace omlx::m5
