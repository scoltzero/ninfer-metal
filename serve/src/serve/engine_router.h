#pragma once

#include "omlx_m5/engine.h"
#include "omlx_m5/types.h"
#include "serve/serve_backend.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace omlx::m5::serve {

struct RouterMetricsSnapshot {
  std::uint64_t requests_total = 0;
  std::uint64_t requests_succeeded = 0;
  std::uint64_t requests_failed = 0;
  std::uint64_t requests_cancelled = 0;
  std::uint64_t active_requests = 0;
  std::uint64_t generated_tokens_total = 0;
  std::uint64_t prompt_tokens_total = 0;
  std::uint64_t uncached_prompt_tokens_total = 0;
  double active_prompt_seconds_total = 0.0;
  double active_generation_seconds_total = 0.0;
  double last_prompt_tps = 0.0;
  double last_generation_tps = 0.0;
  std::uint64_t last_prompt_update_seq = 0;
  std::uint64_t last_generation_update_seq = 0;
  CapacityReport capacity;
  StatsReport engine_stats;
  bool backend_healthy = true;
};

class EngineRouter;

class RequestStream final {
public:
  struct State;

  RequestStream(EngineRouter *router, std::uint64_t request_id,
                std::shared_ptr<State> state);
  ~RequestStream();

  RequestStream(const RequestStream &) = delete;
  RequestStream &operator=(const RequestStream &) = delete;
  RequestStream(RequestStream &&other) noexcept;
  RequestStream &operator=(RequestStream &&other) noexcept;

  [[nodiscard]] std::uint64_t request_id() const noexcept {
    return request_id_;
  }

  enum class PollStatus {
    Event,
    Timeout,
    Closed,
  };

  // Blocks until the next TokenEvent arrives or the stream terminates.
  // Returns std::nullopt after a terminal event has already been consumed.
  [[nodiscard]] std::optional<TokenEvent> next_event();

  // Waits up to `timeout` for the next TokenEvent so SSE handlers can emit
  // keep-alive frames and poll client disconnects while queued or prefilling.
  [[nodiscard]] PollStatus next_event_for(std::chrono::milliseconds timeout,
                                          TokenEvent &out);

  // Requests cancellation on the underlying backend (idempotent).
  void cancel();

  // Requests a graceful soft-stop on the underlying backend so post-decode
  // prefix and MTP frontier checkpoints are preserved (idempotent).
  bool stop_generation();

private:
  void release();

  EngineRouter *router_ = nullptr;
  std::uint64_t request_id_ = 0;
  std::shared_ptr<State> state_;
  bool terminal_delivered_ = false;
  bool soft_stopped_ = false;
};

class EngineRouter final {
public:
  using ActivityCallback = std::function<void()>;

  EngineRouter(std::shared_ptr<ServeBackend> backend,
               std::vector<std::int32_t> default_eos_token_ids);
  EngineRouter(std::shared_ptr<Engine> engine,
               std::vector<std::int32_t> default_eos_token_ids);
  ~EngineRouter();

  EngineRouter(const EngineRouter &) = delete;
  EngineRouter &operator=(const EngineRouter &) = delete;

  [[nodiscard]] RequestStream submit(SubmitRequest request,
                                     std::string supersede_key = {});
  bool cancel(std::uint64_t request_id);
  bool stop_generation(std::uint64_t request_id);
  std::size_t abort_active_requests(std::string_view reason);
  void stop();

  void set_activity_callback(ActivityCallback cb);

  [[nodiscard]] bool is_running() const noexcept {
    return !stopping_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint64_t active_requests() const noexcept {
    return active_streams_.load(std::memory_order_acquire);
  }
  [[nodiscard]] RouterMetricsSnapshot metrics_snapshot() const;
  [[nodiscard]] CapacityReport capacity() const;
  [[nodiscard]] StatsReport stats() const;
  [[nodiscard]] TrimCacheReport
  trim_cache(std::uint64_t target_free_bytes = 0);
  [[nodiscard]] TrimCacheReport clear_hot_cache(bool include_pinned = true);
  [[nodiscard]] TrimCacheReport clear_vision_cache();
  [[nodiscard]] SlotControlReport
  shrink_idle_secondary_slots(std::uint64_t target_free_bytes = 0);
  [[nodiscard]] SlotControlReport
  expand_slots_to_budget(std::size_t target_slots = 0);
  [[nodiscard]] KvCacheReapReport
  reap_kv_cache(const KvCacheReapRequest &request);
  [[nodiscard]] KvCacheReapReport
  clear_cold_cache(bool include_pinned = true);
  void set_scheduler_hint(const SchedulerHint &hint);
  [[nodiscard]] bool reload_lora(const std::string &lora_adapter,
                                 const std::string &lora_mode = "bypass",
                                 std::string *error = nullptr);
  [[nodiscard]] std::uint64_t resident_memory_bytes() const;
  [[nodiscard]] std::string provider_id() const;
  [[nodiscard]] std::string backend_mode() const;
  [[nodiscard]] std::int32_t backend_child_pid() const noexcept;
  [[nodiscard]] std::shared_ptr<ServeBackend> backend() const noexcept {
    return backend_;
  }

private:
  friend class RequestStream;

  void unregister_stream(std::uint64_t request_id);
  void demux_loop();
  void dispatch_event(TokenEvent event);
  void fail_all_streams(std::string_view error_msg);
  std::size_t fail_active_streams_impl(std::string_view error_msg,
                                       bool cancel_backend);
  void notify_activity_changed();
  void finalize_request_speed_metrics_locked(
      RequestStream::State &state, EventKind terminal_kind,
      std::optional<std::uint64_t> prefix_restored_override,
      std::chrono::steady_clock::time_point now);

  std::shared_ptr<ServeBackend> backend_;
  std::vector<std::int32_t> default_eos_token_ids_;

  mutable std::mutex streams_mutex_;
  std::unordered_map<std::uint64_t, std::shared_ptr<RequestStream::State>>
      streams_;

  std::mutex callback_mutex_;
  ActivityCallback activity_callback_;

  std::mutex stop_mutex_;
  std::condition_variable stop_cv_;
  std::atomic<bool> stopping_{false};
  std::thread demux_thread_;

  std::atomic<std::uint64_t> requests_total_{0};
  std::atomic<std::uint64_t> requests_succeeded_{0};
  std::atomic<std::uint64_t> requests_failed_{0};
  std::atomic<std::uint64_t> requests_cancelled_{0};
  std::atomic<std::uint64_t> active_streams_{0};
  std::atomic<std::uint64_t> generated_tokens_total_{0};
  std::atomic<std::uint64_t> prompt_tokens_total_{0};

  mutable std::mutex speed_metrics_mutex_;
  std::uint64_t uncached_prompt_tokens_total_ = 0;
  double active_prompt_seconds_total_ = 0.0;
  double active_generation_seconds_total_ = 0.0;
  double last_prompt_tps_ = 0.0;
  double last_generation_tps_ = 0.0;
  std::uint64_t last_prompt_update_seq_ = 0;
  std::uint64_t last_generation_update_seq_ = 0;
};

} // namespace omlx::m5::serve
