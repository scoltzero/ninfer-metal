#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "omlx_m5/kv_accel.h"
#include "omlx_m5/metal.h"
#include "omlx_m5/model_config.h"
#include "omlx_m5/projection.h"

namespace omlx::m5 {
enum class AttentionNumericPolicy { Legacy, RowExactV1 };

struct AttentionPostprocessInfo {
  std::string executor_key;
  std::uint32_t tokens = 0;
  std::uint32_t query_heads = 0;
  std::uint32_t key_value_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t rotary_dim = 0;
  float epsilon = 0.0F;
  double theta = 0.0;
  std::uint64_t query_span_bytes = 0;
  std::uint64_t key_span_bytes = 0;
  std::uint64_t norm_weight_bytes = 0;
  std::uint64_t dispatch_count = 1;
  std::uint64_t workspace_bytes = 0;
};

class AttentionPostprocessPlan final {
public:
  AttentionPostprocessPlan();
  AttentionPostprocessPlan(AttentionPostprocessPlan &&) noexcept;
  AttentionPostprocessPlan &operator=(AttentionPostprocessPlan &&) noexcept;
  AttentionPostprocessPlan(const AttentionPostprocessPlan &) = delete;
  AttentionPostprocessPlan &
  operator=(const AttentionPostprocessPlan &) = delete;
  ~AttentionPostprocessPlan();

  [[nodiscard]] bool valid() const;
  [[nodiscard]] const AttentionPostprocessInfo &info() const;

private:
  class Impl;
  friend AttentionPostprocessPlan
  prepare_attention_postprocess(const MetalContext &,
                                const std::filesystem::path &,
                                const QwenModelConfig &, std::uint32_t);
  friend MetalSubmission execute_attention_postprocess(
      const MetalContext &, const AttentionPostprocessPlan &,
      const ProjectionSplitOutputView &, const ProjectionSplitOutputView &,
      const MetalBuffer &, std::uint64_t, const MetalBuffer &, std::uint64_t,
      std::uint64_t);

  explicit AttentionPostprocessPlan(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

[[nodiscard]] AttentionPostprocessPlan prepare_attention_postprocess(
    const MetalContext &context, const std::filesystem::path &metallib,
    const QwenModelConfig &config, std::uint32_t tokens);

// Applies per-head RMSNorm followed by the Qwen/MLX half-split RoPE layout.
// Query and key are updated in place; the interleaved query gate blocks are not
// touched.
[[nodiscard]] MetalSubmission execute_attention_postprocess(
    const MetalContext &context, const AttentionPostprocessPlan &plan,
    const ProjectionSplitOutputView &query,
    const ProjectionSplitOutputView &key, const MetalBuffer &query_norm,
    std::uint64_t query_norm_offset, const MetalBuffer &key_norm,
    std::uint64_t key_norm_offset, std::uint64_t start_position);

struct PagedKvCacheInfo {
  std::uint32_t key_value_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t capacity_tokens = 0;
  std::uint32_t page_tokens = 0;
  std::uint32_t page_count = 0;
  std::uint32_t physical_page_count = 0;
  std::uint64_t bytes_per_token = 0;
  std::uint64_t bytes_per_page = 0;
  std::uint64_t key_bytes = 0;
  std::uint64_t value_bytes = 0;
};

class PagedKvCache final {
public:
  PagedKvCache(const MetalContext &context, std::uint32_t key_value_heads,
               std::uint32_t head_dim, std::uint32_t capacity_tokens,
               std::uint32_t page_tokens = 64);
  PagedKvCache(PagedKvCache &&) noexcept;
  PagedKvCache &operator=(PagedKvCache &&) noexcept;
  PagedKvCache(const PagedKvCache &) = delete;
  PagedKvCache &operator=(const PagedKvCache &) = delete;
  ~PagedKvCache();

  [[nodiscard]] const PagedKvCacheInfo &info() const;
  [[nodiscard]] std::uint32_t tokens() const;
  [[nodiscard]] std::uint32_t logical_rope_tokens() const;
  [[nodiscard]] std::uint32_t active_kv_tokens() const;
  void truncate(std::uint32_t tokens);
  void reset();
  [[nodiscard]] const MetalBuffer &keys() const;
  [[nodiscard]] const MetalBuffer &values() const;
  [[nodiscard]] const MetalBuffer &page_table() const;

private:
  class Impl;
  friend MetalSubmission execute_paged_attention(
      const MetalContext &, const class PagedAttentionPlan &,
      const ProjectionSplitOutputView &, const ProjectionSplitOutputView &,
      const ProjectionSplitOutputView &, const ProjectionSplitOutputView &,
      PagedKvCache &, MetalBuffer &, std::uint64_t);

  std::unique_ptr<Impl> impl_;
};

struct PagedAttentionInfo {
  std::string executor_key;
  std::uint32_t tokens = 0;
  std::uint32_t query_heads = 0;
  std::uint32_t key_value_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint64_t query_span_bytes = 0;
  std::uint64_t key_span_bytes = 0;
  std::uint64_t value_span_bytes = 0;
  std::uint64_t gate_span_bytes = 0;
  std::uint64_t output_bytes = 0;
  std::uint64_t dispatch_count = 2;
  std::uint64_t workspace_bytes = 0;
};

class PagedAttentionPlan final {
public:
  PagedAttentionPlan();
  PagedAttentionPlan(PagedAttentionPlan &&) noexcept;
  PagedAttentionPlan &operator=(PagedAttentionPlan &&) noexcept;
  PagedAttentionPlan(const PagedAttentionPlan &) = delete;
  PagedAttentionPlan &operator=(const PagedAttentionPlan &) = delete;
  ~PagedAttentionPlan();

  [[nodiscard]] bool valid() const;
  [[nodiscard]] const PagedAttentionInfo &info() const;

private:
  class Impl;
  friend PagedAttentionPlan
  prepare_paged_attention(const MetalContext &, const std::filesystem::path &,
                          const QwenModelConfig &, std::uint32_t,
                          const PagedKvCacheInfo &);
  friend MetalSubmission execute_paged_attention(
      const MetalContext &, const PagedAttentionPlan &,
      const ProjectionSplitOutputView &, const ProjectionSplitOutputView &,
      const ProjectionSplitOutputView &, const ProjectionSplitOutputView &,
      PagedKvCache &, MetalBuffer &, std::uint64_t);

  explicit PagedAttentionPlan(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

[[nodiscard]] PagedAttentionPlan
prepare_paged_attention(const MetalContext &context,
                        const std::filesystem::path &metallib,
                        const QwenModelConfig &config, std::uint32_t tokens,
                        const PagedKvCacheInfo &cache);

// Appends key/value to the paged cache and computes causal attention. The
// sigmoid query gate is fused into the output write.
[[nodiscard]] MetalSubmission execute_paged_attention(
    const MetalContext &context, const PagedAttentionPlan &plan,
    const ProjectionSplitOutputView &query,
    const ProjectionSplitOutputView &key,
    const ProjectionSplitOutputView &value,
    const ProjectionSplitOutputView &gate, PagedKvCache &cache,
    MetalBuffer &output, std::uint64_t output_offset);

// ============================================================================
// Decoupled RoPE / Active-KV Attention, Paged MLA, Page-Level Recovery Score,
// and Incremental KvAffine4PageSummary Refresh Host ABI & Dispatch Wrappers.
// ============================================================================

inline constexpr std::uint32_t kAttentionPageScoreFlagLog2 = 1U << 0;
inline constexpr std::uint32_t kAttentionPageScoreFlagAccumulate = 1U << 1;
inline constexpr std::uint32_t kAttentionPageScoreFlagReduceMaxHeads = 1U << 2;
inline constexpr std::uint32_t kAttentionPageScoreFlagAccumulateMax = 1U << 3;
inline constexpr std::uint32_t kAttentionPageScoreFlagMeanWindow = 1U << 4;
inline constexpr std::uint32_t kAttentionPageScoreFlagNoCausalMask = 1U << 5;

inline constexpr std::uint32_t kKvAffine4SummaryFlagDirtyList = 1U << 0;
inline constexpr std::uint32_t kKvAffine4SummaryFlagRefreshValue = 1U << 1;
inline constexpr std::uint32_t kKvAffine4SummaryFlagWriteCompact = 1U << 2;

// Matches `PagedSplitDecoupledAttentionParams` in `attention_split_kv.metal`.
struct PagedSplitDecoupledAttentionParams {
  std::uint32_t query_heads = 0;
  std::uint32_t key_value_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t tokens = 0;
  std::uint32_t active_kv_start = 0;
  std::uint32_t cache_capacity = 0;
  std::uint32_t page_tokens = 64;
  std::uint32_t page_count = 0;
  std::uint32_t query_token_stride = 0;
  std::uint32_t query_head_stride = 0;
  std::uint32_t key_token_stride = 0;
  std::uint32_t value_token_stride = 0;
  std::uint32_t gate_token_stride = 0;
  std::uint32_t gate_head_stride = 0;
  std::uint32_t split_count = 0;
  std::uint32_t split_tokens = 512;
  std::uint32_t logical_rope_start = 0;
  std::uint32_t active_kv_tokens = 0;
};
static_assert(sizeof(PagedSplitDecoupledAttentionParams) == 72);

// Matches `MlaPagedSplitNormRopeParams` in `mla_attention.metal`.
struct MlaPagedSplitNormRopeParams {
  std::uint32_t num_heads = 0;
  std::uint32_t qk_nope_dim = 0;
  std::uint32_t qk_rope_dim = 0;
  std::uint32_t kv_lora_rank = 0;
  std::uint32_t tokens = 0;
  std::uint32_t logical_rope_pos = 0;
  std::uint32_t active_kv_start = 0;
  std::uint32_t page_tokens = 64;
  std::uint32_t rope_interleaved = 1;
  float epsilon = 1.0e-6F;
  float theta = 10000.0F;
  float weight_offset = 0.0F;
};
static_assert(sizeof(MlaPagedSplitNormRopeParams) == 48);

// Matches `MlaPagedAttentionParams` in `mla_attention.metal`.
struct MlaPagedAttentionParams {
  std::uint32_t num_heads = 0;
  std::uint32_t qk_nope_dim = 0;
  std::uint32_t qk_rope_dim = 0;
  std::uint32_t v_head_dim = 0;
  std::uint32_t kv_lora_rank = 0;
  std::uint32_t tokens = 0;
  std::uint32_t logical_rope_pos = 0;
  std::uint32_t active_kv_start = 0;
  std::uint32_t page_tokens = 64;
  std::uint32_t only_if_pos_nz = 0;
  float attn_scale = 0.0F;
  std::uint32_t split_count = 1;
  std::uint32_t split_tokens = 512;
};
static_assert(sizeof(MlaPagedAttentionParams) == 52);

// Matches `AttentionSplitLsePageScoreParams` in `attention_page_score.metal`.
struct AttentionSplitLsePageScoreParams {
  std::uint32_t query_heads = 0;
  std::uint32_t key_value_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t tokens = 0;
  std::uint32_t split_count = 0;
  std::uint32_t split_tokens = 512;
  std::uint32_t page_tokens = 64;
  std::uint32_t active_kv_tokens = 0;
  std::uint32_t flags = 0;
  float prune_threshold = 0.0F;
};
static_assert(sizeof(AttentionSplitLsePageScoreParams) == 40);

// Matches `AttentionPageScoreScanParams` in `attention_page_score.metal`.
struct AttentionPageScoreScanParams {
  std::uint32_t query_heads = 0;
  std::uint32_t key_value_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t tokens = 0;
  std::uint32_t split_count = 0;
  std::uint32_t split_tokens = 512;
  std::uint32_t page_tokens = 64;
  std::uint32_t active_kv_tokens = 0;
  std::uint32_t flags = 0;
  float prune_threshold = 0.0F;
  std::uint32_t query_token_stride = 0;
  std::uint32_t query_head_stride = 0;
  std::uint32_t kv_lora_rank = 0;
  std::uint32_t qk_rope_dim = 0;
};
static_assert(sizeof(AttentionPageScoreScanParams) == 56);

// Matches `KvAffine4SummaryRefreshParams` in `attention_page_score.metal`.
struct KvAffine4SummaryRefreshParams {
  std::uint32_t key_value_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t page_tokens = 64;
  std::uint32_t num_pages = 0;
  std::uint32_t first_logical_page = 0;
  std::uint32_t active_kv_tokens = 0;
  std::uint32_t flags = 0;
  std::uint32_t reserved = 0;
};
static_assert(sizeof(KvAffine4SummaryRefreshParams) == 32);

constexpr std::uint32_t kKvPerdimFlagUpdateInlineSummary = 1U << 0;
constexpr std::uint32_t kKvPerdimFlagWriteCompactSummary = 1U << 1;

// Matches `KvPerdimBoxExtractParams` in `attention_page_score.metal`.
struct KvPerdimBoxExtractParams {
  std::uint32_t key_value_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t page_tokens = 64;
  std::uint32_t num_pages = 0;
  std::uint32_t num_layers = 0;
  std::uint32_t layer_index = 0;
  std::uint32_t flags = 0;
  std::uint32_t reserved = 0;
};
static_assert(sizeof(KvPerdimBoxExtractParams) == 32);

// Matches `TailQueryRingCaptureParams` in `attention_page_score.metal`.
struct TailQueryRingCaptureParams {
  std::uint32_t query_heads = 0;
  std::uint32_t copy_dim = 0;
  std::uint32_t query_token_stride = 0;
  std::uint32_t query_head_stride = 0;
  std::uint32_t col_offset = 0;
  std::uint32_t tokens = 0;
  std::uint32_t start_pos = 0;
  std::uint32_t obs_window = 32;
  std::uint32_t ring_rows = 40;
};
static_assert(sizeof(TailQueryRingCaptureParams) == 36);

// Matches `AttentionObsPageScoreParams` in `attention_page_score.metal`.
struct AttentionObsPageScoreParams {
  std::uint32_t query_heads = 0;
  std::uint32_t key_value_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t window_len = 0;
  std::uint32_t ring_rows = 0;
  std::uint32_t ring_end_pos = 0;
  std::uint32_t page_tokens = 64;
  std::uint32_t active_kv_tokens = 0;
  std::uint32_t active_pages = 0;
  std::uint32_t flags = 0;
  float attn_scale = 0.0F;
  std::uint32_t kv_lora_rank = 0;
  std::uint32_t qk_rope_dim = 0;
  std::uint32_t reserved = 0;
};
static_assert(sizeof(AttentionObsPageScoreParams) == 56);

struct AttentionPageScoreInfo {
  std::string executor_key;
  std::uint32_t query_heads = 0;
  std::uint32_t key_value_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t max_tokens = 0;
  std::uint32_t max_splits = 0;
  std::uint32_t max_active_pages = 0;
  std::uint32_t page_tokens = 64;
  std::uint64_t workspace_bytes = 0;
};

class AttentionPageScorePlan final {
public:
  AttentionPageScorePlan();
  AttentionPageScorePlan(AttentionPageScorePlan &&) noexcept;
  AttentionPageScorePlan &operator=(AttentionPageScorePlan &&) noexcept;
  AttentionPageScorePlan(const AttentionPageScorePlan &) = delete;
  AttentionPageScorePlan &operator=(const AttentionPageScorePlan &) = delete;
  ~AttentionPageScorePlan();

  [[nodiscard]] bool valid() const;
  [[nodiscard]] const AttentionPageScoreInfo &info() const;
  [[nodiscard]] const MetalBuffer &global_lse_buffer() const;
  [[nodiscard]] const MetalBuffer &split_scores_buffer() const;

private:
  class Impl;
  friend AttentionPageScorePlan prepare_attention_page_score(
      const MetalContext &, const std::filesystem::path &, std::uint32_t,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
      std::uint32_t);
  friend MetalSubmission execute_attention_page_score_from_split_lse(
      const MetalContext &, const AttentionPageScorePlan &, const MetalBuffer &,
      std::uint64_t, const MetalBuffer &, std::uint64_t, MetalBuffer &,
      std::uint64_t, const AttentionSplitLsePageScoreParams &);
  friend MetalSubmission execute_attention_page_score_summary_affine4(
      const MetalContext &, const AttentionPageScorePlan &, const MetalBuffer &,
      std::uint64_t, const MetalBuffer &, std::uint64_t, const MetalBuffer &,
      std::uint64_t, const MetalBuffer &, std::uint64_t, const MetalBuffer &,
      std::uint64_t, MetalBuffer &, std::uint64_t,
      const AttentionPageScoreScanParams &);
  friend MetalSubmission execute_attention_page_score_exact_bf16(
      const MetalContext &, const AttentionPageScorePlan &, const MetalBuffer &,
      std::uint64_t, const MetalBuffer &, std::uint64_t, const MetalBuffer &,
      std::uint64_t, const MetalBuffer &, std::uint64_t, const MetalBuffer &,
      std::uint64_t, MetalBuffer &, std::uint64_t,
      const AttentionPageScoreScanParams &);
  friend MetalSubmission execute_attention_page_score_exact_affine4(
      const MetalContext &, const AttentionPageScorePlan &, const MetalBuffer &,
      std::uint64_t, const MetalBuffer &, std::uint64_t, const MetalBuffer &,
      std::uint64_t, const MetalBuffer &, std::uint64_t, const MetalBuffer &,
      std::uint64_t, MetalBuffer &, std::uint64_t,
      const AttentionPageScoreScanParams &);
  friend MetalSubmission execute_attention_page_score_exact_mla(
      const MetalContext &, const AttentionPageScorePlan &, const MetalBuffer &,
      std::uint64_t, const MetalBuffer &, std::uint64_t, const MetalBuffer &,
      std::uint64_t, const MetalBuffer &, std::uint64_t, const MetalBuffer &,
      std::uint64_t, const MetalBuffer &, std::uint64_t, MetalBuffer &,
      std::uint64_t, const AttentionPageScoreScanParams &);

  explicit AttentionPageScorePlan(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

[[nodiscard]] AttentionPageScorePlan prepare_attention_page_score(
    const MetalContext &context, const std::filesystem::path &metallib,
    std::uint32_t query_heads, std::uint32_t key_value_heads,
    std::uint32_t head_dim, std::uint32_t max_tokens, std::uint32_t max_splits,
    std::uint32_t max_active_pages, std::uint32_t page_tokens = 64);

// Reuses Split-KV's `partial_max` & `partial_sum` (0 KV DRAM reads).
[[nodiscard]] MetalSubmission execute_attention_page_score_from_split_lse(
    const MetalContext &context, const AttentionPageScorePlan &plan,
    const MetalBuffer &partial_max, std::uint64_t partial_max_offset,
    const MetalBuffer &partial_sum, std::uint64_t partial_sum_offset,
    MetalBuffer &page_scores, std::uint64_t page_scores_offset,
    const AttentionSplitLsePageScoreParams &params);

// Reuses Split-KV's `partial_max` & `partial_sum` + 32 B/head
// `KvAffine4PageSummary` for within-split 64-token page disambiguation.
[[nodiscard]] MetalSubmission execute_attention_page_score_summary_affine4(
    const MetalContext &context, const AttentionPageScorePlan &plan,
    const MetalBuffer &query, std::uint64_t query_offset,
    const MetalBuffer &cache_key, std::uint64_t cache_key_offset,
    const MetalBuffer &page_table, std::uint64_t page_table_offset,
    const MetalBuffer &partial_max, std::uint64_t partial_max_offset,
    const MetalBuffer &partial_sum, std::uint64_t partial_sum_offset,
    MetalBuffer &page_scores, std::uint64_t page_scores_offset,
    const AttentionPageScoreScanParams &params);

// Exact single-pass key-only per-64-token-page score reusing Split-KV LSE
// (BF16 KV cache, zero cache_value reads).
[[nodiscard]] MetalSubmission execute_attention_page_score_exact_bf16(
    const MetalContext &context, const AttentionPageScorePlan &plan,
    const MetalBuffer &query, std::uint64_t query_offset,
    const MetalBuffer &cache_key, std::uint64_t cache_key_offset,
    const MetalBuffer &page_table, std::uint64_t page_table_offset,
    const MetalBuffer &partial_max, std::uint64_t partial_max_offset,
    const MetalBuffer &partial_sum, std::uint64_t partial_sum_offset,
    MetalBuffer &page_scores, std::uint64_t page_scores_offset,
    const AttentionPageScoreScanParams &params);

// Exact single-pass key-only per-64-token-page score reusing Split-KV LSE
// (Affine4Group128 KV cache, HD=128/256, zero cache_value reads).
[[nodiscard]] MetalSubmission execute_attention_page_score_exact_affine4(
    const MetalContext &context, const AttentionPageScorePlan &plan,
    const MetalBuffer &query, std::uint64_t query_offset,
    const MetalBuffer &cache_key, std::uint64_t cache_key_offset,
    const MetalBuffer &page_table, std::uint64_t page_table_offset,
    const MetalBuffer &partial_max, std::uint64_t partial_max_offset,
    const MetalBuffer &partial_sum, std::uint64_t partial_sum_offset,
    MetalBuffer &page_scores, std::uint64_t page_scores_offset,
    const AttentionPageScoreScanParams &params);

// Exact single-pass per-64-token-page score reusing MLA Split-KV LSE.
[[nodiscard]] MetalSubmission execute_attention_page_score_exact_mla(
    const MetalContext &context, const AttentionPageScorePlan &plan,
    const MetalBuffer &q_abs, std::uint64_t q_abs_offset,
    const MetalBuffer &query, std::uint64_t query_offset,
    const MetalBuffer &latent_cache, std::uint64_t latent_cache_offset,
    const MetalBuffer &page_table, std::uint64_t page_table_offset,
    const MetalBuffer &partial_max, std::uint64_t partial_max_offset,
    const MetalBuffer &partial_sum, std::uint64_t partial_sum_offset,
    MetalBuffer &page_scores, std::uint64_t page_scores_offset,
    const AttentionPageScoreScanParams &params);

struct KvAffine4SummaryRefreshInfo {
  std::string executor_key;
  std::uint32_t key_value_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t max_pages = 0;
  std::uint32_t page_tokens = 64;
};

class KvAffine4SummaryRefreshPlan final {
public:
  KvAffine4SummaryRefreshPlan();
  KvAffine4SummaryRefreshPlan(KvAffine4SummaryRefreshPlan &&) noexcept;
  KvAffine4SummaryRefreshPlan &
  operator=(KvAffine4SummaryRefreshPlan &&) noexcept;
  KvAffine4SummaryRefreshPlan(const KvAffine4SummaryRefreshPlan &) = delete;
  KvAffine4SummaryRefreshPlan &
  operator=(const KvAffine4SummaryRefreshPlan &) = delete;
  ~KvAffine4SummaryRefreshPlan();

  [[nodiscard]] bool valid() const;
  [[nodiscard]] const KvAffine4SummaryRefreshInfo &info() const;

private:
  class Impl;
  friend KvAffine4SummaryRefreshPlan prepare_kv_affine4_summary_refresh(
      const MetalContext &, const std::filesystem::path &, std::uint32_t,
      std::uint32_t, std::uint32_t, std::uint32_t);
  friend MetalSubmission execute_kv_affine4_summary_refresh(
      const MetalContext &, const KvAffine4SummaryRefreshPlan &, MetalBuffer &,
      std::uint64_t, MetalBuffer &, std::uint64_t, const MetalBuffer &,
      std::uint64_t, const MetalBuffer &, std::uint64_t, MetalBuffer &,
      std::uint64_t, const KvAffine4SummaryRefreshParams &);

  explicit KvAffine4SummaryRefreshPlan(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

[[nodiscard]] KvAffine4SummaryRefreshPlan prepare_kv_affine4_summary_refresh(
    const MetalContext &context, const std::filesystem::path &metallib,
    std::uint32_t key_value_heads, std::uint32_t head_dim,
    std::uint32_t max_pages, std::uint32_t page_tokens = 64);

[[nodiscard]] MetalSubmission execute_kv_affine4_summary_refresh(
    const MetalContext &context, const KvAffine4SummaryRefreshPlan &plan,
    MetalBuffer &cache_key, std::uint64_t cache_key_offset,
    MetalBuffer &cache_value, std::uint64_t cache_value_offset,
    const MetalBuffer &page_ids, std::uint64_t page_ids_offset,
    const MetalBuffer &dirty_valid_tokens,
    std::uint64_t dirty_valid_tokens_offset,
    MetalBuffer &compact_key_summaries,
    std::uint64_t compact_key_summaries_offset,
    const KvAffine4SummaryRefreshParams &params);

struct AttentionObsPageScoreInfo {
  std::string executor_key;
  std::uint32_t query_heads = 0;
  std::uint32_t key_value_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t max_window_len = 0;
  std::uint32_t max_active_pages = 0;
  std::uint32_t page_tokens = 64;
  std::uint64_t workspace_bytes = 0;
};

class AttentionObsPageScorePlan final {
public:
  AttentionObsPageScorePlan();
  AttentionObsPageScorePlan(AttentionObsPageScorePlan &&) noexcept;
  AttentionObsPageScorePlan &operator=(AttentionObsPageScorePlan &&) noexcept;
  AttentionObsPageScorePlan(const AttentionObsPageScorePlan &) = delete;
  AttentionObsPageScorePlan &
  operator=(const AttentionObsPageScorePlan &) = delete;
  ~AttentionObsPageScorePlan();

  [[nodiscard]] bool valid() const;
  [[nodiscard]] const AttentionObsPageScoreInfo &info() const;
  [[nodiscard]] const MetalBuffer &page_lse_buffer() const;
  [[nodiscard]] const MetalBuffer &global_lse_buffer() const;

private:
  class Impl;
  friend AttentionObsPageScorePlan prepare_attention_obs_page_score(
      const MetalContext &, const std::filesystem::path &, std::uint32_t,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
      std::uint32_t);
  friend MetalSubmission execute_capture_tail_queries_ring_bf16(
      const MetalContext &, const AttentionObsPageScorePlan &,
      const MetalBuffer &, std::uint64_t, MetalBuffer &, std::uint64_t,
      const TailQueryRingCaptureParams &);
  friend MetalSubmission execute_attention_page_score_obs_affine4(
      const MetalContext &, const AttentionObsPageScorePlan &,
      const MetalBuffer &, std::uint64_t, const MetalBuffer &, std::uint64_t,
      const MetalBuffer &, std::uint64_t, MetalBuffer &, std::uint64_t,
      const AttentionObsPageScoreParams &);
  friend MetalSubmission execute_attention_page_score_obs_bf16(
      const MetalContext &, const AttentionObsPageScorePlan &,
      const MetalBuffer &, std::uint64_t, const MetalBuffer &, std::uint64_t,
      const MetalBuffer &, std::uint64_t, MetalBuffer &, std::uint64_t,
      const AttentionObsPageScoreParams &);
  friend MetalSubmission execute_attention_page_score_obs_mla(
      const MetalContext &, const AttentionObsPageScorePlan &,
      const MetalBuffer &, std::uint64_t, const MetalBuffer &, std::uint64_t,
      const MetalBuffer &, std::uint64_t, const MetalBuffer &, std::uint64_t,
      MetalBuffer &, std::uint64_t, const AttentionObsPageScoreParams &);

  explicit AttentionObsPageScorePlan(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

[[nodiscard]] AttentionObsPageScorePlan prepare_attention_obs_page_score(
    const MetalContext &context, const std::filesystem::path &metallib,
    std::uint32_t query_heads, std::uint32_t key_value_heads,
    std::uint32_t head_dim, std::uint32_t max_window_len,
    std::uint32_t max_active_pages, std::uint32_t page_tokens = 64);

[[nodiscard]] MetalSubmission execute_capture_tail_queries_ring_bf16(
    const MetalContext &context, const AttentionObsPageScorePlan &plan,
    const MetalBuffer &src_query, std::uint64_t src_query_offset,
    MetalBuffer &dst_ring, std::uint64_t dst_ring_offset,
    const TailQueryRingCaptureParams &params);

// Standalone global_lse-free exact observation-window page scorer (Affine4 g128).
[[nodiscard]] MetalSubmission execute_attention_page_score_obs_affine4(
    const MetalContext &context, const AttentionObsPageScorePlan &plan,
    const MetalBuffer &query_ring, std::uint64_t query_ring_offset,
    const MetalBuffer &cache_key, std::uint64_t cache_key_offset,
    const MetalBuffer &page_table, std::uint64_t page_table_offset,
    MetalBuffer &page_scores, std::uint64_t page_scores_offset,
    const AttentionObsPageScoreParams &params);

// Standalone global_lse-free exact observation-window page scorer (BF16).
[[nodiscard]] MetalSubmission execute_attention_page_score_obs_bf16(
    const MetalContext &context, const AttentionObsPageScorePlan &plan,
    const MetalBuffer &query_ring, std::uint64_t query_ring_offset,
    const MetalBuffer &cache_key, std::uint64_t cache_key_offset,
    const MetalBuffer &page_table, std::uint64_t page_table_offset,
    MetalBuffer &page_scores, std::uint64_t page_scores_offset,
    const AttentionObsPageScoreParams &params);

// Standalone global_lse-free exact observation-window page scorer (Paged MLA).
[[nodiscard]] MetalSubmission execute_attention_page_score_obs_mla(
    const MetalContext &context, const AttentionObsPageScorePlan &plan,
    const MetalBuffer &q_abs_ring, std::uint64_t q_abs_ring_offset,
    const MetalBuffer &q_rope_ring, std::uint64_t q_rope_ring_offset,
    const MetalBuffer &latent_cache, std::uint64_t latent_cache_offset,
    const MetalBuffer &page_table, std::uint64_t page_table_offset,
    MetalBuffer &page_scores, std::uint64_t page_scores_offset,
    const AttentionObsPageScoreParams &params);

// ============================================================================
// 512K / 1M Dynamic & Static YaRN RoPE GPU Table ABI and DFlash2 Sliding-Window
// Local RoPE Re-Anchoring Host Helpers (matches `rope_yarn_common.h` and
// `dflash_forward.metal`).
// ============================================================================

inline constexpr std::uint32_t kRopeYarnFlagActive = 1U << 0;
inline constexpr std::uint32_t kRopeYarnFlagExact2Pi = 1U << 1;
inline constexpr std::uint32_t kRopeYarnFlagPerSlotTables = 1U << 2;
inline constexpr std::uint32_t kRopeYarnMaxHalfRotaryDim = 128U;
inline constexpr std::uint32_t kRopeYarnTableStrideBytes =
    16U + kRopeYarnMaxHalfRotaryDim * 8U; // 1,040 B per batched slot

// Matches `RopeYarnGpuHeader` in `miv/kernels/rope_yarn_common.h`.
struct RopeYarnGpuHeader {
  float mscale = 1.0F;
  float attn_scale_multiplier = 1.0F;
  std::uint32_t flags = 0;
  std::uint32_t half_rotary_dim = 0;
};
static_assert(sizeof(RopeYarnGpuHeader) == 16);

// Matches `RopeYarnFreqPair` in `miv/kernels/rope_yarn_common.h`.
struct RopeYarnFreqPair {
  float freq_over_2pi_hi = 0.0F;
  float freq_over_2pi_lo = 0.0F;
};
static_assert(sizeof(RopeYarnFreqPair) == 8);

// Matches `DraftCacheReanchorParams` in `miv/kernels/dflash_forward.metal`.
struct DraftCacheReanchorParams {
  std::uint32_t kv_heads = 0;
  std::uint32_t dim = 0;
  std::uint32_t capacity = 0;
  std::uint32_t valid_rows = 0;
  std::uint32_t start_ring_row = 0;
  std::uint32_t reserved0 = 0;
  std::uint32_t reserved1 = 0;
  std::uint32_t reserved2 = 0;
};
static_assert(sizeof(DraftCacheReanchorParams) == 32);

[[nodiscard]] constexpr std::size_t
rope_yarn_gpu_table_bytes(std::uint32_t half_rotary_dim) noexcept {
  return sizeof(RopeYarnGpuHeader) +
         static_cast<std::size_t>(half_rotary_dim) * sizeof(RopeYarnFreqPair);
}

// Packs `YarnRopeTable` into the GPU ABI layout (`RopeYarnGpuHeader` +
// `RopeYarnFreqPair[half_rotary_dim]`). Sets `kRopeYarnFlagActive` iff
// `table.scaling.active` is true; ORs `extra_flags` (e.g.
// `kRopeYarnFlagExact2Pi` or `kRopeYarnFlagPerSlotTables`).
inline void pack_rope_yarn_gpu_table(const YarnRopeTable &table,
                                     std::span<std::byte> dst,
                                     std::uint32_t extra_flags = 0U) {
  const std::uint32_t half_dim = table.half_rotary_dim;
  const std::size_t required = rope_yarn_gpu_table_bytes(half_dim);
  if (dst.size() < required) {
    throw std::invalid_argument(
        "pack_rope_yarn_gpu_table destination buffer too small");
  }
  if (half_dim > 0U && (table.freq_over_2pi_hi.size() < half_dim ||
                        table.freq_over_2pi_lo.size() < half_dim)) {
    throw std::invalid_argument(
        "pack_rope_yarn_gpu_table YarnRopeTable frequency arrays too small");
  }
  RopeYarnGpuHeader hdr{};
  if (table.scaling.active) {
    hdr.mscale = static_cast<float>(table.scaling.effective_mscale);
    hdr.attn_scale_multiplier =
        static_cast<float>(table.scaling.attn_scale_multiplier);
    hdr.flags = kRopeYarnFlagActive | extra_flags;
  } else {
    hdr.mscale = 1.0F;
    hdr.attn_scale_multiplier = 1.0F;
    hdr.flags = extra_flags;
  }
  hdr.half_rotary_dim = half_dim;
  std::memcpy(dst.data(), &hdr, sizeof(hdr));
  for (std::uint32_t i = 0; i < half_dim; ++i) {
    RopeYarnFreqPair pair{
        .freq_over_2pi_hi = table.freq_over_2pi_hi[i],
        .freq_over_2pi_lo = table.freq_over_2pi_lo[i],
    };
    std::memcpy(dst.data() + sizeof(RopeYarnGpuHeader) +
                    static_cast<std::size_t>(i) * sizeof(RopeYarnFreqPair),
                &pair, sizeof(pair));
  }
}

[[nodiscard]] inline std::vector<std::byte>
pack_rope_yarn_gpu_table(const YarnRopeTable &table,
                         std::uint32_t extra_flags = 0U) {
  std::vector<std::byte> out(rope_yarn_gpu_table_bytes(table.half_rotary_dim));
  pack_rope_yarn_gpu_table(table, out, extra_flags);
  return out;
}

// Writes a minimal inactive 16-byte header (`flags = extra_flags`,
// `mscale = attn_scale_multiplier = 1.0f`, `half_rotary_dim = 0`).
inline void pack_rope_yarn_gpu_table_inactive(std::span<std::byte> dst,
                                              std::uint32_t extra_flags = 0U) {
  if (dst.size() < sizeof(RopeYarnGpuHeader)) {
    throw std::invalid_argument(
        "pack_rope_yarn_gpu_table_inactive destination buffer too small");
  }
  RopeYarnGpuHeader hdr{};
  hdr.mscale = 1.0F;
  hdr.attn_scale_multiplier = 1.0F;
  hdr.flags = extra_flags;
  hdr.half_rotary_dim = 0U;
  std::memcpy(dst.data(), &hdr, sizeof(hdr));
}

// Computes FP64-accurate interleaved `(cos(-delta_pos * inv_freq[pair]),
// sin(-delta_pos * inv_freq[pair]))` pairs (length `dim` floats = `dim/2`
// `float2` entries) for `omlx_m5_draft_cache_reanchor_rope`.
[[nodiscard]] inline std::vector<float>
build_draft_reanchor_cos_sin(std::uint32_t dim, std::uint32_t delta_pos,
                             double rope_theta) {
  if (dim == 0U || (dim % 2U) != 0U || !std::isfinite(rope_theta) ||
      !(rope_theta > 0.0)) {
    throw std::invalid_argument(
        "build_draft_reanchor_cos_sin requires even dim > 0 and theta > 0");
  }
  const std::uint32_t half_dim = dim / 2U;
  std::vector<float> out(dim);
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  for (std::uint32_t pair = 0; pair < half_dim; ++pair) {
    const double exponent =
        static_cast<double>(2U * pair) / static_cast<double>(dim);
    const double inv_freq = 1.0 / std::pow(rope_theta, exponent);
    const double turns =
        (static_cast<double>(delta_pos) * inv_freq) / kTwoPi;
    const double reduced_turns = turns - std::rint(turns);
    const double angle = -kTwoPi * reduced_turns;
    out[2U * pair] = static_cast<float>(std::cos(angle));
    out[2U * pair + 1U] = static_cast<float>(std::sin(angle));
  }
  return out;
}

} // namespace omlx::m5
