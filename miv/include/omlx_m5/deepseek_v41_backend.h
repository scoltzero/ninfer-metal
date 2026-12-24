#pragma once

// [MODEL:DeepSeek-V4.1-Flash] Physically isolated GPU-resident 40L MIVT2.5e +
// DSpark 3L MTP + NVMe Engram Offload Backend (Stage 7).

#if __has_include("backend.h")
#include "backend.h"
#else
#include "../../src/backend.h"
#endif

#include "omlx_m5/deepseek_v41_forward.h"
#include "omlx_m5/types.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace omlx::m5::dsv41 {

struct DeepSeekV41StepMetrics {
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double verify_ms = 0.0;
  double draft_ms = 0.0;
  std::uint64_t spec_rounds = 0;
  std::uint64_t draft_proposed = 0;
  std::uint64_t draft_accepted = 0;
  std::uint64_t context_copy_rounds = 0;
  std::uint64_t context_copy_proposed = 0;
  std::uint64_t context_copy_accepted = 0;
  std::array<std::uint32_t, 8> k_hist{};
  std::array<std::uint32_t, 9> m_hist{};
  double verify_unique_experts_sum = 0.0;
  std::uint64_t verify_read_bytes_total = 0;
  std::uint64_t verify_routed_bytes_total = 0;
  std::uint64_t tokens_emitted = 0;
  std::vector<std::int32_t> output_tokens;
  std::uint64_t kv_cache_bytes = 0;
  std::uint64_t workspace_bytes = 0;
  std::uint64_t engram_metal_bytes = 0;
  std::uint64_t cached_tokens = 0;
  std::string profile_json;
};

struct DeepSeekV41PrefillChunkBuckets {
  bool valid = false;
  std::uint32_t chunk_idx = 0;
  std::uint32_t chunk_off = 0;
  std::uint32_t chunk_rows = 0;
  std::uint32_t layers_executed = 0;
  bool encoder_only = false;
  double wall_ms = 0.0;
  double gpu_ms = 0.0;
  double engram_io_ms = 0.0;
  // 0:mla_proj 1:indexer 2:csa2_attn 3:hc_rmsnorm 4:shared_expert 5:routed_moe 6:engram 7:lm_head 8:other
  std::array<double, 9> buckets_ms{};
  std::array<double, 9> buckets_tflops{};
  std::array<double, 9> buckets_gb_s{};
  std::array<double, 9> buckets_bytes_gb{};
};

struct DeepSeekV41PrefillBucketsReport {
  std::uint32_t prompt_len = 0;
  std::uint32_t chunk_size = 0;
  bool ced_active = false;
  std::uint32_t ced_tail = 0;
  double unprofiled_prefill_ms = 0.0;
  double unprofiled_pp_tok_s = 0.0;
  DeepSeekV41PrefillChunkBuckets mid_chunk{};
  DeepSeekV41PrefillChunkBuckets last_chunk{};
};

struct DeepSeekV41CedParityDump {
  std::vector<float> last_row_logits;
  std::vector<float> decoder_win_kv;
  std::vector<std::uint8_t> compress_kv_bytes;
  std::vector<std::uint8_t> index_k_bytes;
  double prefill_ms = 0.0;
  std::uint32_t ced_tail = 0U;
  bool ced_active = false;
};

class DeepSeekV41Backend final : public detail::Backend {
public:
  using LogitsCallback =
      std::function<void(std::int32_t row_start, std::int32_t row_count,
                         std::span<const float> logits_row_major)>;

  explicit DeepSeekV41Backend(const LoadOptions &options);
  ~DeepSeekV41Backend() override;

  DeepSeekV41Backend(const DeepSeekV41Backend &) = delete;
  DeepSeekV41Backend &operator=(const DeepSeekV41Backend &) = delete;

  // detail::Backend overrides
  void bind_owner(std::thread::id owner) override;

  [[nodiscard]] detail::ExecutionResult
  execute(std::uint64_t request_id, const SubmitRequest &request,
          const std::atomic<bool> &cancelled,
          const detail::EmitTokens &emit_tokens) override;

  [[nodiscard]] std::unique_ptr<detail::BackendTask>
  start(SubmitRequest request, std::shared_ptr<std::atomic<bool>> cancelled,
        detail::EmitTokens emit_tokens) override;

  [[nodiscard]] std::unique_ptr<detail::BackendTask>
  start(SubmitRequest request, std::shared_ptr<std::atomic<bool>> cancelled,
        std::shared_ptr<std::atomic<std::uint8_t>> cancel_flags,
        detail::EmitTokens emit_tokens) override;

  [[nodiscard]] bool cancel(std::uint64_t request_id) override;
  [[nodiscard]] bool stop_generation(std::uint64_t request_id) override;
  [[nodiscard]] detail::WaitingPrefixMatch
  acquire_waiting_prefix_lease(std::span<const std::int32_t> prompt_tokens) override;

  [[nodiscard]] bool batch_enabled() const override;

  [[nodiscard]] std::vector<std::optional<detail::ExecutionResult>>
  advance_batch(
      std::span<detail::BackendTask *const> tasks,
      const std::function<bool()> &warm_admission_pending = {}) override;

  void populate_stats(StatsReport &stats) const override;
  [[nodiscard]] std::uint64_t resident_memory_bytes() const override;
  [[nodiscard]] std::string gpu_fault_error() const override;
  [[nodiscard]] TrimCacheReport
  trim_cache(std::uint64_t target_free_bytes) override;
  [[nodiscard]] TrimCacheReport clear_hot_cache(bool include_pinned) override;
  void set_scheduler_hint(const SchedulerHint &hint) override;

  // Stage 7 direct inspection & certification hooks
  [[nodiscard]] const DeepSeekV41Config &config() const noexcept;
  [[nodiscard]] std::uint64_t weight_resident_bytes() const noexcept;
  [[nodiscard]] std::uint64_t engram_metal_bytes() const noexcept;
  [[nodiscard]] std::uint64_t kv_cache_bytes() const noexcept;
  [[nodiscard]] std::string kv_cache_mode_name() const noexcept;
  [[nodiscard]] bool mtp_loaded() const noexcept;
  [[nodiscard]] bool engram_loaded() const noexcept;

  // Stage S6-A CED Prefill control & parity hooks
  void set_ced_prefill_enabled(bool enabled) noexcept;
  [[nodiscard]] bool ced_prefill_enabled() const noexcept;
  [[nodiscard]] std::uint32_t ced_tail_len() const noexcept;
  [[nodiscard]] DeepSeekV41CedParityDump
  bench_prefill_and_dump_state(std::span<const std::int32_t> prompt_tokens,
                               std::uint32_t chunk_size = 0U,
                               bool capture_mtp = true);

  void compute_full_logits(std::span<const std::int32_t> tokens,
                           std::int32_t chunk_size, const LogitsCallback &cb);

  void probe_layer_states(std::span<const std::vector<std::int32_t>> docs,
                          std::int32_t chunk_size,
                          const std::filesystem::path &dump_dir);

  [[nodiscard]] DeepSeekV41StepMetrics
  bench_prefill_and_decode(
      std::span<const std::int32_t> prompt_tokens, std::uint32_t decode_steps,
      bool use_mtp, std::uint32_t chunk_size = 0U,
      const SamplingSpec &sampling = SamplingSpec{.temperature = 0.0F,
                                                  .top_p = 1.0F},
      bool reuse_prefix = false, bool save_prefix_snapshot = false);

  [[nodiscard]] DeepSeekV41StepMetrics
  bench_batched_decode(std::uint32_t batch_size,
                       std::span<const std::int32_t> shared_prompt_tokens,
                       std::uint32_t decode_steps, bool use_mtp = false,
                       std::uint32_t chunk_size = 0U);

  [[nodiscard]] DeepSeekV41StepMetrics
  bench_batched_decode_distinct(
      std::span<const std::vector<std::int32_t>> prompt_tokens_list,
      std::uint32_t decode_steps, bool use_mtp = false,
      std::uint32_t chunk_size = 0U);

  [[nodiscard]] DeepSeekV41PrefillBucketsReport
  bench_prefill_buckets(std::span<const std::int32_t> prompt_tokens,
                        std::uint32_t chunk_size = 0U);

private:
  class Impl;
  class TaskImpl;
  std::unique_ptr<Impl> impl_;
};

} // namespace omlx::m5::dsv41
