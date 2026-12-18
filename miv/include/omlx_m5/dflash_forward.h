#pragma once

#include <array>

#include "omlx_m5/dflash2.h"
#include "omlx_m5/qwen_forward.h"

namespace omlx::m5 {

[[nodiscard]] QwenForwardMemoryPlan
plan_dflash_forward_memory(const DFlash2ModelConfig &,
                           std::uint32_t max_context);

struct DFlashPreparedProposal {
  DFlash2DraftResult partial;
  MetalIcbProfile *icb = nullptr;
  const void *execution_profile = nullptr;
  std::uint32_t anchor = 0;
  std::uint32_t context_tokens = 0;
  std::uint32_t context_projection_begin = 0;
  std::uint32_t draft_tokens = 0;
  std::uint32_t width = 0;
  SamplingCouplingKey sampling;
  bool inspect_tensors = false;
  bool cpu_selector = false;
  bool tokens_only = false;
  bool tree_mode = false;
};

class DFlashForward;

enum class DFlashVocabTier : std::uint8_t {
  Tier1 = 1, // [0, 95744) U [248000, 248320) -> 96,064 cols
  Tier2 = 2, // [0, 148288) U [248000, 248320) -> 148,608 cols
  Full = 3,  // [0, 248320) -> full vocabulary
};

struct DFlashPackedSlotSlice {
  DFlashForward *slot_draft = nullptr;
  std::uint32_t anchor = 0;
  std::uint32_t context_tokens = 0;
  std::uint32_t draft_tokens = 0;
  SamplingCouplingKey sampling;
  bool tokens_only = false;
  DFlashVocabTier vocab_tier = DFlashVocabTier::Full;
};

struct DFlashPackedBatchResult {
  MetalSubmission submission;
  std::vector<DFlash2DraftResult> slot_results;
};

struct DFlashPackedHandoffBuffers {
  const MetalBuffer *sel_tokens = nullptr;
  const MetalBuffer *sel_ids = nullptr;
  const MetalBuffer *sel_probs = nullptr;
  const MetalBuffer *sel_fallback = nullptr;
  std::uint32_t selector_top_k = 0;
  std::uint32_t max_batch = 0;
  std::uint64_t workspace_generation = 0;
};

struct DFlashPackedPreparedBatch {
  DFlashPackedBatchResult partial;
  std::vector<DFlashPackedSlotSlice> slices;
  std::array<std::uint32_t, 8> widths{};
  std::array<std::uint32_t, 8> begins{};
  std::array<std::uint32_t, 8> rems{};
  std::uint32_t short_matrix_calls = 0;
  std::uint32_t short_lane_calls = 0;
  MetalIcbProfile *icb = nullptr;
  const void *execution_profile = nullptr;
  bool use_icb = true;
  bool cpu_selector = false;
};

struct DFlashHandoffBuffers {
  const MetalBuffer *sel_tokens = nullptr;
  const MetalBuffer *sel_ids = nullptr;
  const MetalBuffer *sel_probs = nullptr;
  const MetalBuffer *sel_fallback = nullptr;
  std::uint32_t selector_top_k = 0;
  // [MODEL:Qwen3.8-27B] Additional buffers for 16-row hybrid speculative tree construction.
  const MetalBuffer *sel_scores = nullptr;
  const MetalBuffer *sel_projected = nullptr;
  const MetalBuffer *predecessor_codebook = nullptr;
  std::uint64_t predecessor_offset = 0;
  std::uint64_t predecessor_bytes = 0;
  const MetalBuffer *successor_codebook = nullptr;
  std::uint64_t successor_offset = 0;
  std::uint64_t successor_bytes = 0;
  std::uint32_t selector_rank = 0;
};

struct DFlashTreeAheadInputs {
  const MetalBuffer *verifier_meta = nullptr;
  const MetalBuffer *verifier_licensed = nullptr;
  const MetalBuffer *accepted_path_slots = nullptr;
  const MetalBuffer *verify_features = nullptr;
  std::uint64_t verify_features_offset = 0;
  std::uint64_t verify_features_bytes = 0;
  std::uint32_t verify_max_rows = 16U;
};

struct DFlashPreparedTreeAhead {
  MetalIcbProfile *patch_icb = nullptr;
  MetalIcbProfile *trunk_icb = nullptr;
  std::uint32_t ctx_cap = 0;
};

// Real companion execution. The target owns shared embedding/head and the
// committed GPU feature history; all of those objects outlive this executor.
class DFlashForward final {
public:
  DFlashForward(const MetalContext &, const MaterializedModel &,
                DFlash2ModelConfig, std::uint32_t max_context,
                const MaterializedWeightView &embedding,
                const MaterializedWeightView &head,
                const MetalBuffer &target_features,
                const std::filesystem::path &libraries,
                bool enable_m4_short_routes = false,
                LinearNumericPolicy linear_policy = LinearNumericPolicy::Legacy,
                SamplingContract sampling_contract =
                    SamplingContract::LegacyRejectionV1,
                std::optional<std::filesystem::path> target_rotation_basis_path =
                    std::nullopt);
  ~DFlashForward();
  [[nodiscard]] DFlashHandoffBuffers handoff_buffers() const noexcept;
  [[nodiscard]] DFlashPackedHandoffBuffers
  packed_handoff_buffers() const noexcept;
  [[nodiscard]] bool supports_narrow_vocab() const noexcept;
  [[nodiscard]] DFlash2DraftResult
  propose(std::uint32_t anchor, std::uint32_t context_tokens,
          std::uint32_t draft_tokens, const SamplingCouplingKey &sampling,
          bool use_icb = true, bool inspect_tensors = false,
          bool cpu_selector = false, bool tokens_only = false,
          DFlashVocabTier vocab_tier = DFlashVocabTier::Full);
  [[nodiscard]] DFlashPreparedProposal
  prepare_propose(std::uint32_t anchor, std::uint32_t context_tokens,
                  std::uint32_t draft_tokens,
                  const SamplingCouplingKey &sampling, bool use_icb = true,
                  bool inspect_tensors = false, bool cpu_selector = false,
                  bool tokens_only = false,
                  DFlashVocabTier vocab_tier = DFlashVocabTier::Full);
  // [MODEL:Qwen3.8-27B] Run 5-layer DFlash2 backbone + projection + top-16 chunks/merge
  // (width = 8) while skipping selector_finish so hybrid tree builder runs downstream.
  [[nodiscard]] bool supports_tree_draft() const noexcept;
  void bind_q4_tree_draft_ahead(const DFlashTreeAheadInputs &inputs);
  [[nodiscard]] bool supports_tree_draft_ahead() const noexcept;
  [[nodiscard]] bool
  will_keep_rope_anchor_for(std::uint32_t max_next_pos) const noexcept;
  [[nodiscard]] DFlashPreparedTreeAhead
  prepare_tree_draft_ahead(std::uint32_t max_new_rows,
                           std::uint32_t base_pos,
                           std::uint32_t slot_offset);
  [[nodiscard]] MetalIcbProfile *
  tree_draft_head_icb(DFlashVocabTier tier) noexcept;
  void record_ahead_projection(std::uint32_t begin, std::uint32_t end) noexcept;
  [[nodiscard]] DFlashPreparedProposal
  prepare_propose_tree_draft(std::uint32_t anchor,
                             std::uint32_t context_tokens,
                             const SamplingCouplingKey &sampling,
                             bool use_icb = true,
                             bool in_thinking_phase = true,
                             DFlashVocabTier vocab_tier = DFlashVocabTier::Full);
  [[nodiscard]] DFlash2DraftResult
  finish_propose(DFlashPreparedProposal &&prepared, bool already_executed,
                 MetalSubmission batched_submission = {});
  [[nodiscard]] DFlashPackedPreparedBatch
  prepare_propose_packed_batch(std::span<const DFlashPackedSlotSlice> slices,
                               bool use_icb = true, bool cpu_selector = false);
  [[nodiscard]] DFlashPackedBatchResult
  finish_propose_packed_batch(DFlashPackedPreparedBatch &&prepared,
                              bool already_executed,
                              MetalSubmission batched_submission = {});
  [[nodiscard]] DFlashPackedBatchResult
  propose_packed_batch(std::span<const DFlashPackedSlotSlice> slices,
                       bool use_icb = true, bool cpu_selector = false);
  void set_target_feature_epoch(std::uint64_t epoch) noexcept;
  [[nodiscard]] std::uint64_t target_feature_epoch() const noexcept;
  void set_target_feature_ring(std::uint32_t ring_rows);
  [[nodiscard]] std::uint32_t target_feature_ring() const noexcept;
  [[nodiscard]] bool try_retain_frontier(std::uint32_t common_end,
                                        std::uint32_t next_context,
                                        std::uint64_t restored_epoch) noexcept;
  // Synchronizes DFlash2 after target KV compaction / NVMe recall while
  // strictly isolating DFlash2's sliding_window ring buffer from main-model
  // KV eviction (resets only if feature_epoch changed or logical position
  // moved backwards).
  void align_after_target_kv_update(std::uint32_t logical_rope_tokens,
                                    std::uint64_t feature_epoch) noexcept;
  [[nodiscard]] bool can_fuse_context_update(std::uint32_t context_tokens,
                                             bool cpu_selector = false) const noexcept;
  void reset();
  [[nodiscard]] std::uint32_t cached_context() const;
  // Current local RoPE re-anchoring base (0 for <= native max_position_embeddings;
  // an exact multiple of sliding_window ring capacity above it so DFlash2 RoPE
  // stays in low numeric range even at 512K/1M with exact ring slot parity).
  [[nodiscard]] std::uint32_t rope_anchor_base() const noexcept;
  [[nodiscard]] const DFlash2ModelConfig &config() const;
  // Diagnostic range replay adds submissions; never use its sum as production
  // proposal latency.
  [[nodiscard]] std::vector<QwenStageTiming> profile_stages();
  [[nodiscard]] QwenProfileDescription inspect_profile() const;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace omlx::m5
