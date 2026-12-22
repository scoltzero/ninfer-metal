#pragma once

#include <atomic>
#include <chrono>
#include <concepts>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "omlx_m5/types.h"

namespace omlx::m5::detail {

struct ExecutionResult {
  EventKind kind = EventKind::finished;
  std::string finish_reason = "length";
  std::string error;
  std::optional<RequestStats> request_stats;
};

struct WaitingPrefixMatch {
  std::uint64_t entry_id = 0;
  std::uint32_t matched_tokens = 0;
};

struct EmitTokens {
  std::function<void(std::vector<std::int32_t>, std::vector<TokenLogprobStep>)>
      fn;

  EmitTokens() = default;
  EmitTokens(std::nullptr_t) noexcept {}

  template <typename Fn>
    requires std::invocable<Fn &, std::vector<std::int32_t>,
                            std::vector<TokenLogprobStep>>
  EmitTokens(Fn &&f) : fn(std::forward<Fn>(f)) {}

  template <typename Fn>
    requires(!std::invocable<Fn &, std::vector<std::int32_t>,
                             std::vector<TokenLogprobStep>> &&
             std::invocable<Fn &, std::vector<std::int32_t>>)
  EmitTokens(Fn &&f)
      : fn([cb = std::forward<Fn>(f)](std::vector<std::int32_t> tokens,
                                      std::vector<TokenLogprobStep>) mutable {
          cb(std::move(tokens));
        }) {}

  explicit operator bool() const noexcept { return static_cast<bool>(fn); }
  void operator()(std::vector<std::int32_t> tokens,
                  std::vector<TokenLogprobStep> logprobs = {}) const {
    fn(std::move(tokens), std::move(logprobs));
  }
};

// One non-preemptible operation per advance; nullopt yields to another ready
// request. The task owns all per-request progress and must clean up on cancel.
class BackendTask {
public:
  virtual ~BackendTask() = default;
  [[nodiscard]] virtual std::optional<ExecutionResult> advance() = 0;
  virtual void mark_failed() noexcept {}
  [[nodiscard]] virtual std::optional<RequestStats> request_stats() const {
    return std::nullopt;
  }
  [[nodiscard]] virtual std::optional<RequestStats> consume_started_event() {
    return std::nullopt;
  }
};

class Backend {
public:
  virtual ~Backend() = default;
  virtual void bind_owner(std::thread::id owner) = 0;
  [[nodiscard]] virtual ExecutionResult
  execute(std::uint64_t request_id, const SubmitRequest &request,
          const std::atomic<bool> &cancelled,
          const EmitTokens &emit_tokens) = 0;
  [[nodiscard]] virtual std::unique_ptr<BackendTask>
  start(SubmitRequest, std::shared_ptr<std::atomic<bool>>, EmitTokens) {
    throw std::logic_error("backend does not support stepped requests");
  }
  [[nodiscard]] virtual std::unique_ptr<BackendTask>
  start(SubmitRequest request, std::shared_ptr<std::atomic<bool>> cancelled,
        std::shared_ptr<std::atomic<std::uint8_t>> /*cancel_flags*/,
        EmitTokens emit_tokens) {
    return start(std::move(request), std::move(cancelled),
                 std::move(emit_tokens));
  }
  [[nodiscard]] virtual bool cancel(std::uint64_t /*request_id*/) {
    return false;
  }
  [[nodiscard]] virtual bool stop_generation(std::uint64_t request_id) {
    return cancel(request_id);
  }
  [[nodiscard]] virtual WaitingPrefixMatch
  acquire_waiting_prefix_lease(std::span<const std::int32_t> /*prompt_tokens*/) {
    return {};
  }
  virtual void release_waiting_prefix_lease(std::uint64_t /*entry_id*/) noexcept {}
  [[nodiscard]] virtual bool should_defer_for_inflight_prefix(
      std::span<BackendTask *const> /*active_tasks*/,
      const SubmitRequest & /*pending_request*/,
      std::size_t /*already_matched_tokens*/) {
    return false;
  }
  [[nodiscard]] virtual bool batch_enabled() const { return false; }
  [[nodiscard]] virtual std::vector<std::optional<ExecutionResult>>
  advance_batch(std::span<BackendTask *const> tasks,
                const std::function<bool()> & /*warm_admission_pending*/ = {}) {
    std::vector<std::optional<ExecutionResult>> results;
    results.reserve(tasks.size());
    for (auto *task : tasks) results.push_back(task->advance());
    return results;
  }
  virtual void populate_stats(StatsReport &stats) const = 0;
  [[nodiscard]] virtual std::uint64_t resident_memory_bytes() const {
    return 0;
  }
  [[nodiscard]] virtual std::string gpu_fault_error() const { return {}; }
  [[nodiscard]] virtual TrimCacheReport
  trim_cache(std::uint64_t /*target_free_bytes*/) {
    return {};
  }
  [[nodiscard]] virtual TrimCacheReport clear_hot_cache(bool include_pinned) {
    (void)include_pinned;
    return trim_cache(0);
  }
  [[nodiscard]] virtual TrimCacheReport clear_vision_cache() { return {}; }
  [[nodiscard]] virtual KvCacheReapReport
  reap_kv_cache(const KvCacheReapRequest & /*request*/) {
    return {};
  }
  [[nodiscard]] virtual KvCacheReapReport
  clear_cold_cache(bool /*include_pinned*/) {
    return {};
  }
  virtual void set_scheduler_hint(const SchedulerHint & /*hint*/) {}
  virtual void set_slot_ready_callback(std::function<void()> cb) { (void)cb; }
  [[nodiscard]] virtual std::size_t ready_slot_capacity() const {
    return std::numeric_limits<std::size_t>::max();
  }
  virtual std::size_t commit_staged_slots_on_owner() { return 0; }
  virtual void request_slot_expansion(std::size_t desired_total_slots) {
    (void)desired_total_slots;
  }
  [[nodiscard]] virtual SlotControlReport shrink_idle_secondary_slots(
      std::uint64_t target_free_bytes = 0) {
    (void)target_free_bytes;
    return {};
  }
  [[nodiscard]] virtual SlotControlReport expand_slots_to_budget(
      std::size_t target_slots = 0) {
    (void)target_slots;
    return {};
  }
  [[nodiscard]] virtual std::optional<std::chrono::milliseconds>
  idle_maintenance_timeout() const {
    return std::nullopt;
  }
  virtual void on_idle_timeout() {}
  [[nodiscard]] virtual bool reload_lora(const std::string & /*lora_adapter*/,
                                         const std::string & /*lora_mode*/,
                                         std::string *error = nullptr) {
    if (error != nullptr) {
      *error = "backend does not support runtime LoRA reload";
    }
    return false;
  }
};

} // namespace omlx::m5::detail
