#include "serve/engine_router.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace omlx::m5::serve {
namespace {

std::atomic<std::uint64_t> g_speed_metric_update_seq{0};

[[nodiscard]] bool is_terminal_event_kind(EventKind kind) noexcept {
  switch (kind) {
  case EventKind::tokens:
  case EventKind::started:
    return false;
  case EventKind::finished:
  case EventKind::aborted:
  case EventKind::failed:
    return true;
  }
  return true;
}

} // namespace

struct RequestStream::State {
  std::mutex mutex;
  std::condition_variable cv;
  std::deque<TokenEvent> events;
  bool closed = false;
  bool local_stopped = false;
  bool soft_stopped = false;
  bool metric_finalized = false;
  std::uint64_t prompt_tokens = 0;
  std::uint64_t generated_tokens = 0;
  std::optional<std::uint64_t> prefix_restored_tokens;
  std::chrono::steady_clock::time_point submit_time{};
  bool has_first_token = false;
  std::chrono::steady_clock::time_point first_token_time{};
  std::chrono::steady_clock::time_point last_token_time{};
  std::vector<std::vector<std::int32_t>> stop_token_seqs;
  std::vector<std::int32_t> eos_token_ids;
  std::vector<std::int32_t> think_start_tokens;
  std::vector<std::int32_t> think_end_tokens;
  std::vector<std::int32_t> recent_tokens;
  std::size_t max_think_len = 0;
  bool in_thinking = false;
  std::size_t max_stop_len = 0;
  std::vector<std::int32_t> pending_tokens;
  std::vector<TokenLogprobStep> pending_logprobs;
  std::string supersede_key;
};

RequestStream::RequestStream(EngineRouter *router, std::uint64_t request_id,
                             std::shared_ptr<State> state)
    : router_(router), request_id_(request_id), state_(std::move(state)) {}

RequestStream::RequestStream(RequestStream &&other) noexcept
    : router_(std::exchange(other.router_, nullptr)),
      request_id_(std::exchange(other.request_id_, 0)),
      state_(std::move(other.state_)),
      terminal_delivered_(std::exchange(other.terminal_delivered_, true)),
      soft_stopped_(std::exchange(other.soft_stopped_, false)) {}

RequestStream &RequestStream::operator=(RequestStream &&other) noexcept {
  if (this != &other) {
    release();
    router_ = std::exchange(other.router_, nullptr);
    request_id_ = std::exchange(other.request_id_, 0);
    state_ = std::move(other.state_);
    terminal_delivered_ = std::exchange(other.terminal_delivered_, true);
    soft_stopped_ = std::exchange(other.soft_stopped_, false);
  }
  return *this;
}

RequestStream::~RequestStream() { release(); }

void RequestStream::release() {
  if (router_ == nullptr) {
    return;
  }
  if (!terminal_delivered_ && !soft_stopped_) {
    cancel();
  }
  router_->unregister_stream(request_id_);
  router_ = nullptr;
  request_id_ = 0;
  state_.reset();
}

void RequestStream::cancel() {
  if (router_ != nullptr && request_id_ != 0) {
    (void)router_->cancel(request_id_);
  }
}

bool RequestStream::stop_generation() {
  soft_stopped_ = true;
  if (state_ != nullptr) {
    std::lock_guard lock(state_->mutex);
    state_->soft_stopped = true;
  }
  if (router_ != nullptr && request_id_ != 0) {
    return router_->stop_generation(request_id_);
  }
  return false;
}

std::optional<TokenEvent> RequestStream::next_event() {
  if (terminal_delivered_ || state_ == nullptr) {
    return std::nullopt;
  }
  std::unique_lock lock(state_->mutex);
  state_->cv.wait(
      lock, [&] { return !state_->events.empty() || state_->closed; });
  if (state_->events.empty()) {
    terminal_delivered_ = true;
    return std::nullopt;
  }
  TokenEvent ev = std::move(state_->events.front());
  state_->events.pop_front();
  if (is_terminal_event_kind(ev.kind)) {
    terminal_delivered_ = true;
  }
  return ev;
}

RequestStream::PollStatus
RequestStream::next_event_for(std::chrono::milliseconds timeout,
                              TokenEvent &out) {
  if (terminal_delivered_ || state_ == nullptr) {
    return PollStatus::Closed;
  }
  std::unique_lock lock(state_->mutex);
  const bool ready = state_->cv.wait_for(
      lock, timeout, [&] { return !state_->events.empty() || state_->closed; });
  if (!ready) {
    return PollStatus::Timeout;
  }
  if (state_->events.empty()) {
    terminal_delivered_ = true;
    return PollStatus::Closed;
  }
  out = std::move(state_->events.front());
  state_->events.pop_front();
  if (is_terminal_event_kind(out.kind)) {
    terminal_delivered_ = true;
  }
  return PollStatus::Event;
}

EngineRouter::EngineRouter(std::shared_ptr<ServeBackend> backend,
                           std::vector<std::int32_t> default_eos_token_ids)
    : backend_(std::move(backend)),
      default_eos_token_ids_(std::move(default_eos_token_ids)) {
  if (backend_ == nullptr) {
    throw std::invalid_argument(
        "EngineRouter requires a non-null ServeBackend");
  }
  demux_thread_ = std::thread([this] { demux_loop(); });
}

EngineRouter::EngineRouter(std::shared_ptr<Engine> engine,
                           std::vector<std::int32_t> default_eos_token_ids)
    : EngineRouter(std::make_shared<LocalEngineBackend>(std::move(engine)),
                   std::move(default_eos_token_ids)) {}

EngineRouter::~EngineRouter() { stop(); }

void EngineRouter::set_activity_callback(ActivityCallback cb) {
  std::lock_guard lock(callback_mutex_);
  activity_callback_ = std::move(cb);
}

void EngineRouter::notify_activity_changed() {
  ActivityCallback cb;
  {
    std::lock_guard lock(callback_mutex_);
    cb = activity_callback_;
  }
  if (cb) {
    cb();
  }
}

RequestStream EngineRouter::submit(SubmitRequest request,
                                   std::string supersede_key) {
  if (stopping_.load(std::memory_order_acquire)) {
    throw std::runtime_error("server is shutting down");
  }

  // Preempt any still-running or queued turn belonging to the exact same
  // explicit client thread/subagent before admitting its replacement turn,
  // waiting briefly for the backend to release its concurrency & warm KV slot.
  if (!supersede_key.empty()) {
    std::vector<std::pair<std::uint64_t, std::shared_ptr<RequestStream::State>>>
        predecessors;
    {
      std::lock_guard lock(streams_mutex_);
      for (const auto &[existing_id, existing_state] : streams_) {
        if (existing_state != nullptr &&
            existing_state->supersede_key == supersede_key) {
          predecessors.emplace_back(existing_id, existing_state);
        }
      }
    }
    for (const auto &[old_id, old_state] : predecessors) {
      bool should_cancel = false;
      {
        std::lock_guard slock(old_state->mutex);
        should_cancel = !old_state->closed;
      }
      if (should_cancel) {
        (void)backend_->cancel(old_id);
      }
    }
    for (const auto &[old_id, old_state] : predecessors) {
      (void)old_id;
      std::unique_lock slock(old_state->mutex);
      old_state->cv.wait_for(
          slock, std::chrono::milliseconds(500), [&] {
            return old_state->closed ||
                   stopping_.load(std::memory_order_acquire);
          });
    }
  }

  // Keep model EOS token IDs separate from user `stop_token_seqs` so EOS
  // always terminates even inside `<think>...</think>`, while user stop
  // sequences are gated on being outside a thinking block.
  for (const std::int32_t eos : default_eos_token_ids_) {
    if (std::find(request.eos_token_ids.begin(),
                  request.eos_token_ids.end(),
                  eos) == request.eos_token_ids.end()) {
      request.eos_token_ids.push_back(eos);
    }
  }

  auto state = std::make_shared<RequestStream::State>();
  state->stop_token_seqs = request.stop_token_seqs;
  state->eos_token_ids = request.eos_token_ids;
  state->think_start_tokens = request.think_start_tokens;
  state->think_end_tokens = request.think_end_tokens;
  state->max_think_len =
      std::max(state->think_start_tokens.size(), state->think_end_tokens.size());
  state->in_thinking = request.think_in_prefill;
  for (const auto &seq : state->stop_token_seqs) {
    state->max_stop_len = std::max(state->max_stop_len, seq.size());
  }

  const std::uint64_t prompt_count = request.prompt_tokens.size();
  state->prompt_tokens = prompt_count;
  state->submit_time = std::chrono::steady_clock::now();
  state->supersede_key = std::move(supersede_key);

  std::uint64_t request_id = 0;
  {
    // Synchronize submit + stream registration + active count increment
    // against demux_loop so the first TokenEvent can never arrive before
    // the stream map entry exists or decrement active_streams_ before add.
    std::lock_guard lock(streams_mutex_);
    if (stopping_.load(std::memory_order_acquire)) {
      throw std::runtime_error("server is shutting down");
    }
    request_id = backend_->submit(std::move(request));
    active_streams_.fetch_add(1, std::memory_order_acq_rel);
    streams_.emplace(request_id, state);
  }

  requests_total_.fetch_add(1, std::memory_order_relaxed);
  prompt_tokens_total_.fetch_add(prompt_count, std::memory_order_relaxed);
  notify_activity_changed();

  return RequestStream(this, request_id, std::move(state));
}

bool EngineRouter::cancel(std::uint64_t request_id) {
  return backend_->cancel(request_id);
}

bool EngineRouter::stop_generation(std::uint64_t request_id) {
  return backend_->stop_generation(request_id);
}

void EngineRouter::unregister_stream(std::uint64_t request_id) {
  std::shared_ptr<RequestStream::State> state;
  {
    std::lock_guard lock(streams_mutex_);
    const auto it = streams_.find(request_id);
    if (it != streams_.end()) {
      state = std::move(it->second);
      streams_.erase(it);
    }
  }
  bool decremented = false;
  if (state != nullptr) {
    std::lock_guard lock(state->mutex);
    if (!state->metric_finalized) {
      state->metric_finalized = true;
      const EventKind final_kind =
          state->soft_stopped ? EventKind::finished : EventKind::aborted;
      finalize_request_speed_metrics_locked(
          *state, final_kind, state->prefix_restored_tokens,
          std::chrono::steady_clock::now());
      active_streams_.fetch_sub(1, std::memory_order_acq_rel);
      if (state->soft_stopped) {
        requests_succeeded_.fetch_add(1, std::memory_order_relaxed);
      } else {
        requests_cancelled_.fetch_add(1, std::memory_order_relaxed);
      }
      decremented = true;
    }
    state->closed = true;
    state->cv.notify_all();
  }
  if (decremented) {
    notify_activity_changed();
  }
}

void EngineRouter::stop() {
  if (stopping_.exchange(true, std::memory_order_acq_rel)) {
    return;
  }

  // Wake and abort all currently active streams.
  std::vector<std::pair<std::uint64_t, std::shared_ptr<RequestStream::State>>>
      active;
  {
    std::lock_guard lock(streams_mutex_);
    active.reserve(streams_.size());
    for (auto &[id, state] : streams_) {
      active.emplace_back(id, state);
    }
  }
  bool any_decremented = false;
  for (auto &[id, state] : active) {
    (void)backend_->cancel(id);
    std::lock_guard lock(state->mutex);
    if (!state->closed) {
      state->events.push_back(TokenEvent{
          .request_id = id,
          .kind = EventKind::aborted,
          .finish_reason = "cancelled",
          .error = "server shutting down",
      });
      state->closed = true;
      if (!state->metric_finalized) {
        state->metric_finalized = true;
        active_streams_.fetch_sub(1, std::memory_order_acq_rel);
        requests_cancelled_.fetch_add(1, std::memory_order_relaxed);
        any_decremented = true;
      }
      state->cv.notify_all();
    }
  }

  if (any_decremented) {
    notify_activity_changed();
  }

  {
    std::lock_guard lock(stop_mutex_);
  }
  stop_cv_.notify_all();

  backend_->shutdown();
  if (demux_thread_.joinable()) {
    demux_thread_.join();
  }
}

void EngineRouter::fail_all_streams(std::string_view error_msg) {
  (void)fail_active_streams_impl(error_msg, /*cancel_backend=*/false);
}

std::size_t EngineRouter::abort_active_requests(std::string_view reason) {
  return fail_active_streams_impl(reason, /*cancel_backend=*/true);
}

std::size_t EngineRouter::fail_active_streams_impl(std::string_view error_msg,
                                                   bool cancel_backend) {
  std::vector<std::pair<std::uint64_t, std::shared_ptr<RequestStream::State>>>
      active;
  {
    std::lock_guard lock(streams_mutex_);
    if (streams_.empty()) {
      return 0;
    }
    active.reserve(streams_.size());
    for (auto &[id, state] : streams_) {
      active.emplace_back(id, state);
    }
  }
  bool any_decremented = false;
  std::size_t failed_count = 0;
  const std::string err = error_msg.empty()
                              ? "backend event stream disconnected"
                              : std::string(error_msg);
  for (auto &[id, state] : active) {
    if (cancel_backend) {
      (void)backend_->cancel(id);
    }
    std::lock_guard lock(state->mutex);
    if (!state->closed) {
      state->events.push_back(TokenEvent{
          .request_id = id,
          .kind = EventKind::failed,
          .finish_reason = "error",
          .error = err,
      });
      state->closed = true;
      ++failed_count;
      if (!state->metric_finalized) {
        state->metric_finalized = true;
        active_streams_.fetch_sub(1, std::memory_order_acq_rel);
        requests_failed_.fetch_add(1, std::memory_order_relaxed);
        any_decremented = true;
      }
      state->cv.notify_all();
    }
  }
  if (any_decremented) {
    notify_activity_changed();
  }
  return failed_count;
}

void EngineRouter::demux_loop() {
  while (!stopping_.load(std::memory_order_acquire)) {
    std::vector<TokenEvent> events;
    try {
      events = backend_->poll_events(std::chrono::milliseconds(5));
    } catch (const std::exception &ex) {
      if (stopping_.load(std::memory_order_acquire)) {
        break;
      }
      fail_all_streams(ex.what());
      std::unique_lock lock(stop_mutex_);
      stop_cv_.wait_for(lock, std::chrono::milliseconds(50), [this] {
        return stopping_.load(std::memory_order_acquire);
      });
      continue;
    } catch (...) {
      if (stopping_.load(std::memory_order_acquire)) {
        break;
      }
      fail_all_streams("backend event stream failed");
      std::unique_lock lock(stop_mutex_);
      stop_cv_.wait_for(lock, std::chrono::milliseconds(50), [this] {
        return stopping_.load(std::memory_order_acquire);
      });
      continue;
    }
    for (auto &event : events) {
      dispatch_event(std::move(event));
    }
  }
}

void EngineRouter::dispatch_event(TokenEvent event) {
  std::shared_ptr<RequestStream::State> state;
  {
    std::lock_guard lock(streams_mutex_);
    const auto it = streams_.find(event.request_id);
    if (it == streams_.end()) {
      return;
    }
    state = it->second;
  }

  bool trigger_soft_stop = false;
  bool decremented = false;
  {
    std::lock_guard lock(state->mutex);
    if (state->closed || state->local_stopped) {
      return;
    }

    if (event.request_stats.has_value()) {
      state->prefix_restored_tokens =
          event.request_stats->prefix_restored_tokens;
    }

    if (event.kind == EventKind::started) {
      state->events.push_back(std::move(event));
    } else if (event.kind == EventKind::tokens) {
      const auto now = std::chrono::steady_clock::now();
      if (!event.tokens.empty()) {
        if (!state->has_first_token) {
          state->has_first_token = true;
          state->first_token_time = now;
        }
        state->last_token_time = now;
      }
      std::vector<std::int32_t> ready;
      std::vector<TokenLogprobStep> ready_logprobs;
      ready.reserve(event.tokens.size());
      const bool has_logprobs = event.logprobs.size() == event.tokens.size();
      if (has_logprobs) {
        ready_logprobs.reserve(event.logprobs.size());
      }
      auto suffix_matches = [](const std::vector<std::int32_t> &buf,
                               const std::vector<std::int32_t> &seq) {
        return !seq.empty() && seq.size() <= buf.size() &&
               std::equal(seq.rbegin(), seq.rend(), buf.rbegin());
      };
      for (std::size_t tok_idx = 0; tok_idx < event.tokens.size(); ++tok_idx) {
        const std::int32_t tok = event.tokens[tok_idx];
        state->pending_tokens.push_back(tok);
        if (has_logprobs) {
          state->pending_logprobs.push_back(
              std::move(event.logprobs[tok_idx]));
        }
        if (state->max_think_len > 0U) {
          state->recent_tokens.push_back(tok);
          if (state->recent_tokens.size() > state->max_think_len) {
            state->recent_tokens.erase(state->recent_tokens.begin());
          }
        }

        bool matched_stop = false;
        std::size_t matched_len = 0;
        if (std::find(state->eos_token_ids.begin(),
                      state->eos_token_ids.end(),
                      tok) != state->eos_token_ids.end()) {
          matched_stop = true;
          matched_len = 1;
        }
        bool just_exited_thinking = false;
        if (!matched_stop) {
          if (!state->in_thinking &&
              suffix_matches(state->recent_tokens,
                             state->think_start_tokens)) {
            state->in_thinking = true;
          } else if (state->in_thinking &&
                     suffix_matches(state->recent_tokens,
                                    state->think_end_tokens)) {
            state->in_thinking = false;
            just_exited_thinking = true;
          }
        }
        if (!matched_stop && !state->in_thinking && !just_exited_thinking) {
          for (const auto &seq : state->stop_token_seqs) {
            if (seq.size() <= state->pending_tokens.size() &&
                std::equal(seq.rbegin(), seq.rend(),
                           state->pending_tokens.rbegin())) {
              matched_stop = true;
              matched_len = seq.size();
              break;
            }
          }
        }
        if (matched_stop) {
          state->pending_tokens.resize(state->pending_tokens.size() -
                                       matched_len);
          if (state->pending_logprobs.size() > state->pending_tokens.size()) {
            state->pending_logprobs.resize(state->pending_tokens.size());
          }
          ready.insert(ready.end(), state->pending_tokens.begin(),
                       state->pending_tokens.end());
          state->pending_tokens.clear();
          if (state->pending_logprobs.size() == ready.size()) {
            ready_logprobs = std::move(state->pending_logprobs);
          } else if (!state->pending_logprobs.empty()) {
            ready_logprobs.insert(
                ready_logprobs.end(),
                std::make_move_iterator(state->pending_logprobs.begin()),
                std::make_move_iterator(state->pending_logprobs.end()));
          }
          state->pending_logprobs.clear();
          if (!ready.empty()) {
            state->generated_tokens += ready.size();
            generated_tokens_total_.fetch_add(ready.size(),
                                              std::memory_order_relaxed);
            state->events.push_back(TokenEvent{
                .request_id = event.request_id,
                .tokens = std::move(ready),
                .logprobs = std::move(ready_logprobs),
                .kind = EventKind::tokens,
            });
          }
          TokenEvent fin_ev{
              .request_id = event.request_id,
              .kind = EventKind::finished,
              .finish_reason = "stop",
          };
          if (state->prefix_restored_tokens.has_value()) {
            fin_ev.request_stats = RequestStats{
                .prefix_restored_tokens = *state->prefix_restored_tokens,
            };
          }
          state->events.push_back(std::move(fin_ev));
          state->local_stopped = true;
          state->closed = true;
          if (!state->metric_finalized) {
            state->metric_finalized = true;
            finalize_request_speed_metrics_locked(
                *state, EventKind::finished, state->prefix_restored_tokens,
                now);
            active_streams_.fetch_sub(1, std::memory_order_acq_rel);
            requests_succeeded_.fetch_add(1, std::memory_order_relaxed);
            decremented = true;
          }
          trigger_soft_stop = true;
          break;
        }

        const std::size_t hold =
            (!state->in_thinking && !just_exited_thinking &&
             state->max_stop_len > 0)
                ? (state->max_stop_len - 1)
                : 0;
        if (state->pending_tokens.size() > hold) {
          const std::size_t flush_n = state->pending_tokens.size() - hold;
          ready.insert(ready.end(), state->pending_tokens.begin(),
                       state->pending_tokens.begin() +
                           static_cast<std::ptrdiff_t>(flush_n));
          state->pending_tokens.erase(
              state->pending_tokens.begin(),
              state->pending_tokens.begin() +
                  static_cast<std::ptrdiff_t>(flush_n));
          if (state->pending_logprobs.size() >= flush_n) {
            ready_logprobs.insert(
                ready_logprobs.end(),
                std::make_move_iterator(state->pending_logprobs.begin()),
                std::make_move_iterator(state->pending_logprobs.begin() +
                                        static_cast<std::ptrdiff_t>(flush_n)));
            state->pending_logprobs.erase(
                state->pending_logprobs.begin(),
                state->pending_logprobs.begin() +
                    static_cast<std::ptrdiff_t>(flush_n));
          }
        }
      }

      if (!trigger_soft_stop && !ready.empty()) {
        state->generated_tokens += ready.size();
        generated_tokens_total_.fetch_add(ready.size(),
                                          std::memory_order_relaxed);
        state->events.push_back(TokenEvent{
            .request_id = event.request_id,
            .tokens = std::move(ready),
            .logprobs = std::move(ready_logprobs),
            .kind = EventKind::tokens,
        });
      }
    } else {
      const auto now = std::chrono::steady_clock::now();
      if (state->soft_stopped && event.kind == EventKind::aborted) {
        event.kind = EventKind::finished;
        event.finish_reason = "stop";
      }
      // Terminal event from backend: flush any held-back non-matching tokens.
      if (!state->pending_tokens.empty()) {
        if (!state->has_first_token) {
          state->has_first_token = true;
          state->first_token_time = now;
        }
        state->last_token_time = now;
        state->generated_tokens += state->pending_tokens.size();
        generated_tokens_total_.fetch_add(state->pending_tokens.size(),
                                          std::memory_order_relaxed);
        state->events.push_back(TokenEvent{
            .request_id = event.request_id,
            .tokens = std::move(state->pending_tokens),
            .logprobs = std::move(state->pending_logprobs),
            .kind = EventKind::tokens,
        });
        state->pending_tokens.clear();
        state->pending_logprobs.clear();
      }
      if (!state->metric_finalized) {
        state->metric_finalized = true;
        finalize_request_speed_metrics_locked(
            *state, event.kind, state->prefix_restored_tokens, now);
        active_streams_.fetch_sub(1, std::memory_order_acq_rel);
        decremented = true;
        switch (event.kind) {
        case EventKind::finished:
          requests_succeeded_.fetch_add(1, std::memory_order_relaxed);
          break;
        case EventKind::aborted:
          requests_cancelled_.fetch_add(1, std::memory_order_relaxed);
          break;
        case EventKind::failed:
          requests_failed_.fetch_add(1, std::memory_order_relaxed);
          break;
        case EventKind::tokens:
        case EventKind::started:
          break;
        }
      }
      state->events.push_back(std::move(event));
      state->closed = true;
    }
    state->cv.notify_all();
  }

  if (trigger_soft_stop) {
    (void)backend_->stop_generation(event.request_id);
  }
  if (decremented) {
    notify_activity_changed();
  }
}

CapacityReport EngineRouter::capacity() const { return backend_->capacity(); }

StatsReport EngineRouter::stats() const { return backend_->stats(); }

TrimCacheReport EngineRouter::trim_cache(std::uint64_t target_free_bytes) {
  return backend_->trim_cache(target_free_bytes);
}

TrimCacheReport EngineRouter::clear_hot_cache(bool include_pinned) {
  return backend_->clear_hot_cache(include_pinned);
}

TrimCacheReport EngineRouter::clear_vision_cache() {
  return backend_->clear_vision_cache();
}

SlotControlReport
EngineRouter::shrink_idle_secondary_slots(std::uint64_t target_free_bytes) {
  return backend_->shrink_idle_secondary_slots(target_free_bytes);
}

SlotControlReport
EngineRouter::expand_slots_to_budget(std::size_t target_slots) {
  return backend_->expand_slots_to_budget(target_slots);
}

KvCacheReapReport
EngineRouter::reap_kv_cache(const KvCacheReapRequest &request) {
  return backend_->reap_kv_cache(request);
}

KvCacheReapReport EngineRouter::clear_cold_cache(bool include_pinned) {
  return backend_->clear_cold_cache(include_pinned);
}

void EngineRouter::set_scheduler_hint(const SchedulerHint &hint) {
  backend_->set_scheduler_hint(hint);
}

bool EngineRouter::reload_lora(const std::string &lora_adapter,
                               const std::string &lora_mode,
                               std::string *error) {
  return backend_->reload_lora(lora_adapter, lora_mode, error);
}

std::uint64_t EngineRouter::resident_memory_bytes() const {
  return backend_->resident_memory_bytes();
}

std::string EngineRouter::provider_id() const {
  return backend_->provider_id();
}

std::string EngineRouter::backend_mode() const {
  return backend_->backend_mode();
}

std::int32_t EngineRouter::backend_child_pid() const noexcept {
  return backend_ != nullptr ? backend_->backend_child_pid() : -1;
}

void EngineRouter::finalize_request_speed_metrics_locked(
    RequestStream::State &state, EventKind terminal_kind,
    std::optional<std::uint64_t> prefix_restored_override,
    std::chrono::steady_clock::time_point now) {
  if (terminal_kind == EventKind::failed) {
    return;
  }
  if (terminal_kind != EventKind::finished && state.generated_tokens == 0) {
    return;
  }

  constexpr double kMinSeconds = 1e-6;
  const std::uint64_t cached_tokens = prefix_restored_override.value_or(0ULL);
  const std::uint64_t uncached_prompt =
      state.prompt_tokens > cached_tokens
          ? (state.prompt_tokens - cached_tokens)
          : 0ULL;

  const auto prefill_end = state.has_first_token ? state.first_token_time : now;
  double prefill_seconds =
      std::chrono::duration<double>(prefill_end - state.submit_time).count();
  if (!std::isfinite(prefill_seconds) || prefill_seconds < kMinSeconds) {
    prefill_seconds = kMinSeconds;
  }

  double decode_seconds = 0.0;
  bool record_gen = false;
  if (state.generated_tokens > 0 && state.has_first_token) {
    const auto decode_end =
        now >= state.last_token_time ? now : state.last_token_time;
    double raw_decode =
        std::chrono::duration<double>(decode_end - state.first_token_time)
            .count();
    if (!std::isfinite(raw_decode) || raw_decode <= 0.0) {
      raw_decode = 0.0;
    }
    if (state.generated_tokens == 1 && raw_decode < 1e-4) {
      double total_elapsed =
          std::chrono::duration<double>(decode_end - state.submit_time).count();
      if (!std::isfinite(total_elapsed) || total_elapsed < kMinSeconds) {
        total_elapsed = kMinSeconds;
      }
      decode_seconds = total_elapsed;
    } else {
      decode_seconds = std::max(raw_decode, kMinSeconds);
    }
    record_gen = true;
  }

  std::lock_guard lock(speed_metrics_mutex_);
  if (uncached_prompt > 0) {
    const double prompt_tps =
        static_cast<double>(uncached_prompt) / prefill_seconds;
    if (std::isfinite(prompt_tps) && prompt_tps >= 0.0) {
      uncached_prompt_tokens_total_ += uncached_prompt;
      active_prompt_seconds_total_ += prefill_seconds;
      last_prompt_tps_ = prompt_tps;
      last_prompt_update_seq_ =
          g_speed_metric_update_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    }
  }
  if (record_gen) {
    const double gen_tps =
        static_cast<double>(state.generated_tokens) / decode_seconds;
    if (std::isfinite(gen_tps) && gen_tps >= 0.0) {
      active_generation_seconds_total_ += decode_seconds;
      last_generation_tps_ = gen_tps;
      last_generation_update_seq_ =
          g_speed_metric_update_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    }
  }
}

RouterMetricsSnapshot EngineRouter::metrics_snapshot() const {
  RouterMetricsSnapshot snap{
      .requests_total = requests_total_.load(std::memory_order_relaxed),
      .requests_succeeded = requests_succeeded_.load(std::memory_order_relaxed),
      .requests_failed = requests_failed_.load(std::memory_order_relaxed),
      .requests_cancelled = requests_cancelled_.load(std::memory_order_relaxed),
      .active_requests = active_streams_.load(std::memory_order_acquire),
      .generated_tokens_total =
          generated_tokens_total_.load(std::memory_order_relaxed),
      .prompt_tokens_total =
          prompt_tokens_total_.load(std::memory_order_relaxed),
  };
  {
    std::lock_guard lock(speed_metrics_mutex_);
    snap.uncached_prompt_tokens_total = uncached_prompt_tokens_total_;
    snap.active_prompt_seconds_total = active_prompt_seconds_total_;
    snap.active_generation_seconds_total = active_generation_seconds_total_;
    snap.last_prompt_tps = last_prompt_tps_;
    snap.last_generation_tps = last_generation_tps_;
    snap.last_prompt_update_seq = last_prompt_update_seq_;
    snap.last_generation_update_seq = last_generation_update_seq_;
  }
  try {
    snap.capacity = backend_->capacity();
    snap.engine_stats = backend_->stats();
    snap.backend_healthy = true;
  } catch (...) {
    snap.capacity.accepting = false;
    snap.backend_healthy = false;
  }
  return snap;
}

} // namespace omlx::m5::serve
