#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

#include "omlx_m5/dflash2.h"
#include "omlx_m5/metal.h"
#include "omlx_m5/position_sampling.h"
#include "omlx_m5/vocab.h"

namespace omlx::m5 {

inline constexpr std::uint32_t kMaxVerifyRows = 32U;

struct TargetGpuVerifyDecision {
  VerificationResult verification;
  MetalSubmission submission;
  std::uint64_t host_read_bytes = 0;
  bool compact_cpu_fallback = false;
  std::vector<std::uint32_t> accepted_path;
};

struct TargetGpuPendingSelect {
  std::array<PositionSamplingRow, kMaxVerifyRows> rows{};
  std::uint32_t width = 0;
  std::uint32_t proposal_count = 0;
  bool use_icb = true;
  bool async_icb = false;
  MetalPendingSubmission pending;
  TargetGpuVerifyDecision sync_result;
};

struct TargetGpuPreparedSelect {
  std::array<PositionSamplingRow, kMaxVerifyRows> rows{};
  std::vector<SelectorStep> legacy_proposals;
  GpuSamplingOptions legacy_sampling{};
  std::uint64_t absolute_position = 0;
  std::uint32_t width = 0;
  std::uint32_t proposal_count = 0;
  std::uint32_t legacy_topk = 1;
  bool use_icb = true;
  bool coupled = false;
  MetalIcbProfile *icb = nullptr;
  std::uint32_t q4_write_slot = 0;
  bool conc_mt4 = false;
};

struct TargetGpuVerifyHandoffBuffers {
  MetalBuffer *proposal_tokens = nullptr;
  MetalBuffer *proposal_ids = nullptr;
  MetalBuffer *proposal_q = nullptr;
  std::uint32_t max_proposal_k = 0;
};

// [MODEL:Qwen3.8-27B] Phase 6B-2 (WI6.6): GPU tree sampling + lossless path select.
struct TargetGpuTreeHandoffBuffers {
  MetalBuffer *sample_rows = nullptr;
  MetalBuffer *tree_meta = nullptr;
  MetalBuffer *accepted_path = nullptr;
  const MetalBuffer *licensed = nullptr;
  const MetalBuffer *meta = nullptr;
};

[[nodiscard]] std::uint64_t
target_gpu_verify_workspace_bytes(std::uint32_t vocabulary,
                                  SamplingContract contract=SamplingContract::LegacyRejectionV1);

// Consumes the pending target's BF16 logits without changing target state.
// Preview/commit/publication stay with the request owner.
class TargetGpuVerifier final {
public:
  TargetGpuVerifier(const MetalContext &, const MetalBuffer &logits,
                    std::uint32_t vocabulary,
                    const std::filesystem::path &libraries,
                    SamplingContract contract=SamplingContract::LegacyRejectionV1);
  ~TargetGpuVerifier();
  TargetGpuVerifier(const TargetGpuVerifier &) = delete;
  TargetGpuVerifier &operator=(const TargetGpuVerifier &) = delete;

  [[nodiscard]] bool can_enqueue_select(bool use_icb = true) const noexcept;
  [[nodiscard]] TargetGpuVerifyHandoffBuffers handoff_buffers() const noexcept;
  void bind_tree_inputs(const MetalBuffer *tree_tokens,
                        const MetalBuffer *tree_rows,
                        MetalBuffer *accepted_path = nullptr);
  [[nodiscard]] bool can_enqueue_tree_select(bool use_icb = true) const noexcept;
  [[nodiscard]] TargetGpuTreeHandoffBuffers tree_handoff_buffers() const noexcept;
  [[nodiscard]] TargetGpuPreparedSelect
  prepare_select_tree16(std::uint32_t max_emit, bool use_icb = true);
  [[nodiscard]] TargetGpuVerifyDecision
  finish_prepared_select_tree16(TargetGpuPreparedSelect &&prepared,
                                  bool already_executed,
                                  MetalSubmission batched_submission = {});
  void bind_q4_tree_inputs(const MetalBuffer *tree_tokens,
                           const MetalBuffer *tree_rows,
                           const MetalBuffer *tree_obs,
                           const MetalBuffer *tree_cand_ids,
                           const MetalBuffer *tree_cand_q,
                           MetalBuffer *accepted_path_slots);
  [[nodiscard]] bool can_enqueue_q4_tree_select(bool use_icb = true) const noexcept;
  [[nodiscard]] TargetGpuPreparedSelect
  prepare_select_tree_q4(std::uint32_t width, std::uint32_t max_emit,
                         std::uint32_t write_slot, bool use_icb = true);
  [[nodiscard]] TargetGpuVerifyDecision
  finish_prepared_select_tree_q4(TargetGpuPreparedSelect &&prepared,
                                  bool already_executed,
                                  MetalSubmission batched_submission = {});
  // [MODEL:Muse-Glimmer-1.5-30B] Stage 5.6 (Step 3): B=4 x 4-node concurrent
  // micro-tree (dynamic 1-2-1 vs 1-1-1-1, lossless Option A).
  void bind_conc_microtree4_inputs(const MetalBuffer *slot_tree_meta,
                                   std::uint32_t slot_idx,
                                   MetalBuffer *accepted_path_slots);
  [[nodiscard]] bool can_enqueue_conc_microtree4(bool use_icb = true) const noexcept;
  [[nodiscard]] TargetGpuPreparedSelect
  prepare_select_conc_microtree4(std::uint32_t width,
                                 const GpuSamplingOptions &sampling,
                                 std::uint64_t absolute_position,
                                 bool rejection, bool use_icb = true);
  [[nodiscard]] TargetGpuVerifyDecision
  finish_prepared_select_conc_microtree4(TargetGpuPreparedSelect &&prepared,
                                         bool already_executed,
                                         MetalSubmission batched_submission = {});

  [[nodiscard]] TargetGpuPendingSelect
  enqueue_select(std::span<const SelectorStep> proposals,
                 const GpuSamplingOptions &sampling,
                 std::uint64_t absolute_position, bool use_icb = true);

  [[nodiscard]] TargetGpuVerifyDecision
  finish_select(TargetGpuPendingSelect &&pending);

  [[nodiscard]] TargetGpuPreparedSelect
  prepare_select(std::span<const SelectorStep> proposals,
                 const GpuSamplingOptions &sampling,
                 std::uint64_t absolute_position, bool use_icb = true);

  [[nodiscard]] TargetGpuPreparedSelect
  prepare_select_gpu_proposals(std::uint32_t width,
                               const GpuSamplingOptions &sampling,
                               std::uint64_t absolute_position,
                               bool rejection, bool use_icb = true);

  [[nodiscard]] TargetGpuVerifyDecision
  finish_prepared_select(TargetGpuPreparedSelect &&prepared,
                         bool already_executed,
                         MetalSubmission batched_submission = {},
                         std::span<const SelectorStep> fallback_proposals = {},
                         const GpuSamplingOptions *fallback_sampling = nullptr);

  [[nodiscard]] TargetGpuVerifyDecision
  select(std::span<const SelectorStep> proposals,
         const GpuSamplingOptions &sampling, std::uint64_t absolute_position,
         bool use_icb = true);

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace omlx::m5
