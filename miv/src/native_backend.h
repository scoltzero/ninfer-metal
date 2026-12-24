#pragma once

#include <mutex>
#include <optional>
#include <thread>

#include "backend.h"

namespace omlx::m5::detail {

class NativeQwenState;
class NativeTask;

class NativeBackend final : public Backend {
public:
  explicit NativeBackend(const LoadOptions &options);
  ~NativeBackend() override;

  void bind_owner(std::thread::id owner) override;
  [[nodiscard]] ExecutionResult execute(std::uint64_t request_id,
                                        const SubmitRequest &request,
                                        const std::atomic<bool> &cancelled,
                                        const EmitTokens &emit_tokens) override;
  [[nodiscard]] std::unique_ptr<BackendTask>
  start(SubmitRequest, std::shared_ptr<std::atomic<bool>>, EmitTokens) override;
  [[nodiscard]] std::unique_ptr<BackendTask>
  start(SubmitRequest, std::shared_ptr<std::atomic<bool>>,
        std::shared_ptr<std::atomic<std::uint8_t>>, EmitTokens) override;
  [[nodiscard]] WaitingPrefixMatch acquire_waiting_prefix_lease(
      std::span<const std::int32_t> prompt_tokens) override;
  void release_waiting_prefix_lease(std::uint64_t entry_id) noexcept override;
  [[nodiscard]] bool should_defer_for_inflight_prefix(
      std::span<BackendTask *const> active_tasks,
      const SubmitRequest &pending_request,
      std::size_t already_matched_tokens) override;
  [[nodiscard]] bool batch_enabled() const override;
  [[nodiscard]] std::vector<std::optional<ExecutionResult>>
  advance_batch(std::span<BackendTask *const>,
                const std::function<bool()> &warm_admission_pending = {}) override;
  void populate_stats(StatsReport &stats) const override;
  [[nodiscard]] std::uint64_t resident_memory_bytes() const override;
  [[nodiscard]] std::string gpu_fault_error() const override;
  [[nodiscard]] TrimCacheReport
  trim_cache(std::uint64_t target_free_bytes) override;
  [[nodiscard]] TrimCacheReport clear_hot_cache(bool include_pinned) override;
  [[nodiscard]] TrimCacheReport clear_vision_cache() override;
  [[nodiscard]] KvCacheReapReport
  reap_kv_cache(const KvCacheReapRequest &request) override;
  [[nodiscard]] KvCacheReapReport
  clear_cold_cache(bool include_pinned) override;
  void set_scheduler_hint(const SchedulerHint &hint) override;
  void set_slot_ready_callback(std::function<void()> cb) override;
  [[nodiscard]] std::size_t ready_slot_capacity() const override;
  std::size_t commit_staged_slots_on_owner() override;
  void request_slot_expansion(std::size_t desired_total_slots) override;
  [[nodiscard]] SlotControlReport shrink_idle_secondary_slots(
      std::uint64_t target_free_bytes = 0) override;
  [[nodiscard]] SlotControlReport expand_slots_to_budget(
      std::size_t target_slots = 0) override;
  [[nodiscard]] std::optional<std::chrono::milliseconds>
  idle_maintenance_timeout() const override;
  void on_idle_timeout() override;
  [[nodiscard]] bool reload_lora(const std::string &lora_adapter,
                                 const std::string &lora_mode,
                                 std::string *error = nullptr) override;

private:
  friend class NativeTask;
  void assert_owner() const;

  LoadOptions options_;
  std::unique_ptr<NativeQwenState> ar_program_;
  std::optional<std::thread::id> owner_;
  mutable std::mutex stats_mutex_;
  StatsReport backend_stats_;
};

} // namespace omlx::m5::detail
