#include "omlx_m5/deepseek_v41_backend.h"
#include "omlx_m5/engine.h"
#include "omlx_m5/model_config.h"
#include "omlx_m5/position_sampling.h"

#include <filesystem>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "backend.h"
#include "fake_backend.h"
#include "native_backend.h"
#include "spec_controller.h"

namespace omlx::m5 {

namespace {

struct CancellationHandle {
  std::shared_ptr<std::atomic<bool>> cancelled;
  std::shared_ptr<std::atomic<std::uint8_t>> cancel_flags;
};

struct ColdClassifierPrefix {
  std::uint32_t token_count;
  std::size_t fingerprint;
  bool operator==(const ColdClassifierPrefix &) const = default;
};

std::optional<ColdClassifierPrefix>
cold_classifier_prefix(const SubmitRequest &request, std::size_t matched) {
  static const bool enabled = [] {
    const char *value = std::getenv("OMLX_M5_EXPERIMENT_SHARE_COLD_CLASSIFIER_PREFIX");
    return value && std::string_view(value) == "1";
  }();
  if (!enabled || request.stream_role != SessionStreamRole::StructuredClassifier)
    return std::nullopt;
  std::optional<std::uint32_t> boundary;
  for (const auto &target : request.checkpoint_targets) {
    if (target.kind == PrefixCheckpointKind::SharedPinned && target.pin &&
        target.token_offset <= request.prompt_tokens.size() &&
        target.token_offset >= matched + 16384U &&
        (!boundary || target.token_offset < *boundary))
      boundary = target.token_offset;
  }
  if (!boundary)
    return std::nullopt;
  const std::string_view bytes(
      reinterpret_cast<const char *>(request.prompt_tokens.data()),
      std::size_t(*boundary) * sizeof(std::int32_t));
  // The fingerprint controls admission only. Restore still compares the tokens.
  return ColdClassifierPrefix{*boundary, std::hash<std::string_view>{}(bytes)};
}

struct RequestItem {
  std::uint64_t id = 0;
  std::uint64_t arrival_seq = 0;
  SubmitRequest request;
  std::shared_ptr<std::atomic<bool>> cancelled;
  std::shared_ptr<std::atomic<std::uint8_t>> cancel_flags;
  std::uint64_t waiting_entry_id = 0;
  std::optional<ColdClassifierPrefix> cold_classifier;
  std::uint32_t uncached_tokens = 0;
  std::uint32_t bypass_count = 0;
  bool emit_started_event = false;
  bool started_emitted = false;
};

} // namespace

class Engine::Impl {
public:
  Impl(LoadOptions load_options, std::unique_ptr<detail::Backend> backend)
      : load_options_(std::move(load_options)), backend_(std::move(backend)) {
    if (load_options_.max_concurrency < 1 || load_options_.max_concurrency > 8)
      throw std::invalid_argument("max_concurrency must be in [1, 8]");
    if (load_options_.max_context <= 0) {
      throw std::invalid_argument("max_context must be positive");
    }
    switch (load_options_.speculative.backend) {
    case SpeculativeBackend::none:
      if (load_options_.speculative.draft_tokens != 0) {
        throw std::invalid_argument(
            "disabled speculative decoding requires draft_tokens=0");
      }
      break;
    case SpeculativeBackend::dflash2:
      if (load_options_.speculative.draft_tokens > kMaxDFlash2DraftTokens) {
        throw std::invalid_argument(
            "DFlash2 requires draft_tokens in [0, 15] (0 = auto)");
      }
      break;
    case SpeculativeBackend::mtp:
      if (load_options_.speculative.draft_tokens > kMaxMtpDraftTokens) {
        throw std::invalid_argument(
            "MTP requires draft_tokens in [0, 5] (0 = auto)");
      }
      break;
    case SpeculativeBackend::dflash:
      throw std::invalid_argument(
          "selected speculative backend is declared but not implemented in R1");
    }
    if (load_options_.kv_dtype != "bf16" &&
        load_options_.kv_dtype != "affine4_g128" &&
        load_options_.kv_dtype != "fp4") {
      throw std::invalid_argument(
          "kv_dtype must be bf16, affine4_g128, or fp4");
    }
    if (load_options_.prefill_engine != "auto" &&
        load_options_.prefill_engine != "nax" &&
        load_options_.prefill_engine != "nax_ane" &&
        load_options_.prefill_engine != "flash_nax") {
      throw std::invalid_argument(
          "prefill_engine must be auto, nax, nax_ane, or flash_nax");
    }
    if (load_options_.lora_mode.empty()) {
      load_options_.lora_mode = "merge";
    }
    if (load_options_.lora_mode != "merge" &&
        load_options_.lora_mode != "bypass") {
      throw std::invalid_argument("lora_mode must be merge or bypass");
    }
    check_kv_accel_config(load_options_kv_accel_config(load_options_));
    check_rope_scaling_config(load_options_rope_scaling_config(load_options_));
    static_cast<void>(detail::resolve_spec_search_mode(load_options_));
    backend_->set_slot_ready_callback([this] {
      {
        std::lock_guard lock(request_mutex_);
        ++slot_ready_seq_;
      }
      request_cv_.notify_all();
    });
    worker_ = std::thread([this] { worker_loop(); });
  }

  ~Impl() { shutdown(); }

  std::uint64_t submit(SubmitRequest request) {
    if (request.max_new_tokens <= 0) {
      throw std::invalid_argument("max_new_tokens must be positive");
    }
    if (request.prompt_tokens.size() +
            static_cast<std::size_t>(request.max_new_tokens) >
        static_cast<std::size_t>(load_options_.max_context)) {
      throw std::invalid_argument(
          "prompt plus generation budget exceeds max_context");
    }
    if (!std::isfinite(request.sampling.temperature) ||
        request.sampling.temperature < 0.0F) {
      throw std::invalid_argument(
          "temperature must be finite and non-negative");
    }
    if (!std::isfinite(request.sampling.top_p) ||
        request.sampling.top_p <= 0.0F || request.sampling.top_p > 1.0F) {
      throw std::invalid_argument("top_p must be finite and in (0, 1]");
    }
    if (!std::isfinite(request.sampling.min_p) ||
        request.sampling.min_p < 0.0F || request.sampling.min_p > 1.0F) {
      throw std::invalid_argument("min_p must be finite and in [0, 1]");
    }
    if (request.sampling.top_k < 0) {
      throw std::invalid_argument("top_k must be non-negative");
    }
    const auto &sampling = request.sampling;
    if (!std::isfinite(sampling.repetition_penalty) ||
        sampling.repetition_penalty <= 0 ||
        !std::isfinite(sampling.presence_penalty) ||
        !std::isfinite(sampling.frequency_penalty) ||
        sampling.repetition_context_size <= 0 ||
        sampling.repetition_context_size > kMaxRepetitionContextSize) {
      throw std::invalid_argument("invalid sampling penalties or repetition_context_size");
    }
    if ((sampling.has_penalties() || request.thinking_budget) &&
        load_options_.sampling_contract != kDefaultServingSamplingContract) {
      throw std::invalid_argument(
          "sampling penalties and thinking_budget require position_coupled_v1");
    }
    if (const auto &thinking = request.thinking_budget) {
      const auto has_negative = [](const auto &ids) {
        return std::any_of(ids.begin(), ids.end(),
                           [](std::int32_t id) { return id < 0; });
      };
      if (thinking->budget < 0 || thinking->end_token_ids.empty() ||
          has_negative(thinking->start_token_ids) ||
          has_negative(thinking->end_token_ids) ||
          has_negative(thinking->force_token_ids) ||
          (!thinking->force_token_ids.empty() &&
           std::search(thinking->force_token_ids.begin(), thinking->force_token_ids.end(),
                       thinking->end_token_ids.begin(), thinking->end_token_ids.end()) ==
               thinking->force_token_ids.end())) {
        throw std::invalid_argument("invalid thinking_budget or closing token sequence");
      }
    }
    if (const auto fault = backend_->gpu_fault_error(); !fault.empty()) {
      throw std::runtime_error("Metal GPU fault: " + fault);
    }
    for (const auto &stop_sequence : request.stop_token_seqs) {
      if (stop_sequence.empty()) {
        throw std::invalid_argument("stop token sequences must not be empty");
      }
    }

    auto cancelled = std::make_shared<std::atomic<bool>>(false);
    auto cancel_flags =
        std::make_shared<std::atomic<std::uint8_t>>(CancelFlags::kNone);
    detail::WaitingPrefixMatch waiting_match{};
    try {
      waiting_match =
          backend_->acquire_waiting_prefix_lease(request.prompt_tokens);
    } catch (...) {
      waiting_match = {};
    }

    const std::size_t prompt_len = request.prompt_tokens.size();
    const std::size_t matched =
        std::min<std::size_t>(prompt_len, waiting_match.matched_tokens);
    const auto uncached_tokens = static_cast<std::uint32_t>(prompt_len - matched);
    const bool emit_started_event = request.emit_started_event;
    const auto cold_classifier = cold_classifier_prefix(request, matched);

    std::uint64_t id = 0;
    const char *reject_reason = nullptr;
    {
      std::lock_guard lock(request_mutex_);
      if (!accepting_) {
        reject_reason = "engine is shut down";
      } else if (request_queue_.size() >= max_queue_depth()) {
        reject_reason = "server_overloaded: request queue is full";
      } else {
        id = next_request_id_++;
        const std::uint64_t arrival_seq = next_arrival_seq_++;
        cancellations_.emplace(id, CancellationHandle{cancelled, cancel_flags});
        request_queue_.push_back(RequestItem{
            .id = id,
            .arrival_seq = arrival_seq,
            .request = std::move(request),
            .cancelled = std::move(cancelled),
            .cancel_flags = std::move(cancel_flags),
            .waiting_entry_id = waiting_match.entry_id,
            .cold_classifier = cold_classifier,
            .uncached_tokens = uncached_tokens,
            .bypass_count = 0,
            .emit_started_event = emit_started_event,
            .started_emitted = false,
        });
        submitted_.fetch_add(1, std::memory_order_relaxed);
      }
    }
    if (reject_reason != nullptr) {
      if (waiting_match.entry_id != 0U) {
        backend_->release_waiting_prefix_lease(waiting_match.entry_id);
      }
      throw std::runtime_error(reject_reason);
    }
    request_cv_.notify_one();
    return id;
  }

  bool cancel(std::uint64_t request_id) {
    bool removed_from_queue = false;
    std::uint64_t released_waiting_entry_id = 0;
    {
      std::lock_guard lock(request_mutex_);
      const auto it = cancellations_.find(request_id);
      if (it == cancellations_.end()) {
        return false;
      }
      it->second.cancel_flags->fetch_or(CancelFlags::kHardAbort,
                                        std::memory_order_release);
      it->second.cancelled->store(true, std::memory_order_release);
      const auto q_it = std::find_if(
          request_queue_.begin(), request_queue_.end(),
          [request_id](const RequestItem &item) { return item.id == request_id; });
      if (q_it != request_queue_.end()) {
        released_waiting_entry_id = q_it->waiting_entry_id;
        request_queue_.erase(q_it);
        cancellations_.erase(it);
        removed_from_queue = true;
      } else {
        request_cv_.notify_one();
      }
    }
    if (released_waiting_entry_id != 0U) {
      backend_->release_waiting_prefix_lease(released_waiting_entry_id);
    }
    if (removed_from_queue) {
      aborted_.fetch_add(1, std::memory_order_relaxed);
      push_event({
          .request_id = request_id,
          .kind = EventKind::aborted,
          .finish_reason = "cancelled",
      });
    } else {
      (void)backend_->cancel(request_id);
    }
    return true;
  }

  bool stop_generation(std::uint64_t request_id) {
    bool removed_from_queue = false;
    std::uint64_t released_waiting_entry_id = 0;
    {
      std::lock_guard lock(request_mutex_);
      const auto it = cancellations_.find(request_id);
      if (it == cancellations_.end()) {
        return false;
      }
      it->second.cancel_flags->fetch_or(CancelFlags::kSoftStop,
                                        std::memory_order_release);
      const auto q_it = std::find_if(
          request_queue_.begin(), request_queue_.end(),
          [request_id](const RequestItem &item) { return item.id == request_id; });
      if (q_it != request_queue_.end()) {
        released_waiting_entry_id = q_it->waiting_entry_id;
        request_queue_.erase(q_it);
        cancellations_.erase(it);
        removed_from_queue = true;
      } else {
        request_cv_.notify_one();
      }
    }
    if (released_waiting_entry_id != 0U) {
      backend_->release_waiting_prefix_lease(released_waiting_entry_id);
    }
    if (removed_from_queue) {
      completed_.fetch_add(1, std::memory_order_relaxed);
      push_event({
          .request_id = request_id,
          .kind = EventKind::finished,
          .finish_reason = "stop",
      });
    } else {
      (void)backend_->stop_generation(request_id);
    }
    return true;
  }

  std::vector<TokenEvent> poll_events(std::chrono::microseconds max_wait) {
    if (max_wait.count() < 0) {
      throw std::invalid_argument("max_wait must not be negative");
    }
    std::unique_lock lock(event_mutex_);
    event_cv_.wait_for(lock, max_wait, [this] {
      return !events_.empty() || worker_done_.load(std::memory_order_acquire);
    });
    std::vector<TokenEvent> result;
    result.reserve(events_.size());
    while (!events_.empty()) {
      result.push_back(std::move(events_.front()));
      events_.pop_front();
    }
    return result;
  }

  CapacityReport capacity() const {
    std::lock_guard lock(request_mutex_);
    return {
        .max_concurrency = load_options_.max_concurrency,
        .active_requests = active_count_,
        .queued_requests = static_cast<std::int32_t>(request_queue_.size()),
        .accepting = accepting_ && backend_->gpu_fault_error().empty() &&
                     (request_queue_.size() < max_queue_depth()),
    };
  }

  StatsReport stats() const {
    StatsReport result{
        .submitted = submitted_.load(std::memory_order_relaxed),
        .completed = completed_.load(std::memory_order_relaxed),
        .aborted = aborted_.load(std::memory_order_relaxed),
        .failed = failed_.load(std::memory_order_relaxed),
        .emitted_tokens = emitted_tokens_.load(std::memory_order_relaxed),
    };
    result.max_context = load_options_.max_context;
    result.max_concurrency = load_options_.max_concurrency;
    result.configured_max_concurrency = load_options_.max_concurrency;
    result.ready_slots = static_cast<std::int32_t>(std::min<std::size_t>(
        std::size_t(load_options_.max_concurrency),
        std::max<std::size_t>(1U, backend_->ready_slot_capacity())));
    result.kv_dtype = load_options_.kv_dtype;
    result.sampling_contract_id = load_options_.sampling_contract;
    populate_prefill_config_stats(load_options_, result);
    populate_kv_accel_config_stats(load_options_, result);
    populate_rope_scaling_config_stats(load_options_, result);
    backend_->populate_stats(result);
    return result;
  }

  std::uint64_t resident_memory_bytes() const {
    return backend_->resident_memory_bytes();
  }

  std::string gpu_fault_error() const { return backend_->gpu_fault_error(); }

  TrimCacheReport trim_cache(std::uint64_t target_free_bytes) {
    if (worker_done_.load(std::memory_order_acquire)) {
      return {};
    }
    std::future<TrimCacheReport> future;
    {
      std::lock_guard lock(request_mutex_);
      if (!accepting_ || stop_requested_ ||
          worker_done_.load(std::memory_order_acquire)) {
        return {};
      }
      PendingTrim pending{.target_free_bytes = target_free_bytes};
      future = pending.promise.get_future();
      trim_queue_.push_back(std::move(pending));
    }
    request_cv_.notify_one();
    return future.get();
  }

  void set_scheduler_hint(const SchedulerHint &hint) {
    backend_->set_scheduler_hint(hint);
  }

  bool reload_lora(const std::string &lora_adapter,
                   const std::string &lora_mode, std::string *error) {
    if (worker_done_.load(std::memory_order_acquire)) {
      if (error != nullptr) {
        *error = "engine is shut down";
      }
      return false;
    }
    std::future<std::pair<bool, std::string>> future;
    {
      std::lock_guard lock(request_mutex_);
      if (!accepting_ || stop_requested_ ||
          worker_done_.load(std::memory_order_acquire)) {
        if (error != nullptr) {
          *error = "engine is shut down";
        }
        return false;
      }
      PendingLoraReload pending{
          .lora_adapter = lora_adapter,
          .lora_mode = lora_mode,
      };
      future = pending.promise.get_future();
      lora_reload_queue_.push_back(std::move(pending));
    }
      request_cv_.notify_one();
    auto [ok, err_msg] = future.get();
    if (!ok && error != nullptr) {
      *error = std::move(err_msg);
    }
    return ok;
  }

  KvCacheReapReport reap_kv_cache(const KvCacheReapRequest &request) {
    if (worker_done_.load(std::memory_order_acquire)) {
      return {};
    }
    std::future<KvCacheReapReport> future;
    {
      std::lock_guard lock(request_mutex_);
      if (!accepting_ || stop_requested_ ||
          worker_done_.load(std::memory_order_acquire)) {
        return {};
      }
      PendingReap pending{.request = request};
      future = pending.promise.get_future();
      reap_queue_.push_back(std::move(pending));
    }
    request_cv_.notify_one();
    return future.get();
  }

  KvCacheReapReport clear_cold_cache(bool include_pinned) {
    if (worker_done_.load(std::memory_order_acquire)) {
      return {};
    }
    std::future<KvCacheReapReport> future;
    {
      std::lock_guard lock(request_mutex_);
      if (!accepting_ || stop_requested_ ||
          worker_done_.load(std::memory_order_acquire)) {
        return {};
      }
      PendingColdClear pending{.include_pinned = include_pinned};
      future = pending.promise.get_future();
      cold_clear_queue_.push_back(std::move(pending));
    }
    request_cv_.notify_one();
    return future.get();
  }

  TrimCacheReport clear_hot_cache(bool include_pinned) {
    if (worker_done_.load(std::memory_order_acquire)) {
      return {};
    }
    std::future<TrimCacheReport> future;
    {
      std::lock_guard lock(request_mutex_);
      if (!accepting_ || stop_requested_ ||
          worker_done_.load(std::memory_order_acquire)) {
        return {};
      }
      PendingHotClear pending{.include_pinned = include_pinned};
      future = pending.promise.get_future();
      hot_clear_queue_.push_back(std::move(pending));
    }
    request_cv_.notify_one();
    return future.get();
  }

  SlotControlReport shrink_idle_secondary_slots(std::uint64_t target_free_bytes) {
    if (worker_done_.load(std::memory_order_acquire)) {
      return {};
    }
    std::future<SlotControlReport> future;
    {
      std::lock_guard lock(request_mutex_);
      if (!accepting_ || stop_requested_ ||
          worker_done_.load(std::memory_order_acquire)) {
        return {};
      }
      PendingSlotShrink pending{.target_free_bytes = target_free_bytes};
      future = pending.promise.get_future();
      slot_shrink_queue_.push_back(std::move(pending));
    }
    request_cv_.notify_all();
    return future.get();
  }

  SlotControlReport expand_slots_to_budget(std::size_t target_slots) {
    if (worker_done_.load(std::memory_order_acquire)) {
      return {};
    }
    std::future<SlotControlReport> future;
    {
      std::lock_guard lock(request_mutex_);
      if (!accepting_ || stop_requested_ ||
          worker_done_.load(std::memory_order_acquire)) {
        return {};
      }
      PendingSlotExpand pending{.target_slots = target_slots};
      future = pending.promise.get_future();
      slot_expand_queue_.push_back(std::move(pending));
    }
    request_cv_.notify_all();
    return future.get();
  }

  TrimCacheReport clear_vision_cache() {
    if (worker_done_.load(std::memory_order_acquire)) {
      return {};
    }
    std::future<TrimCacheReport> future;
    {
      std::lock_guard lock(request_mutex_);
      if (!accepting_ || stop_requested_ ||
          worker_done_.load(std::memory_order_acquire)) {
        return {};
      }
      PendingVisionClear pending;
      future = pending.promise.get_future();
      vision_clear_queue_.push_back(std::move(pending));
    }
    request_cv_.notify_one();
    return future.get();
  }

  void shutdown() {
    std::lock_guard shutdown_lock(shutdown_mutex_);
    {
      std::lock_guard lock(request_mutex_);
      accepting_ = false;
      stop_requested_ = true;
      for (auto &[_, handle] : cancellations_) {
        handle.cancel_flags->fetch_or(CancelFlags::kHardAbort,
                                      std::memory_order_release);
        handle.cancelled->store(true, std::memory_order_release);
      }
    }
    request_cv_.notify_all();
    if (worker_.joinable()) {
      worker_.join();
    }
    if (backend_ != nullptr) {
      backend_->set_slot_ready_callback({});
    }
  }

private:
  struct PendingTrim {
    std::uint64_t target_free_bytes = 0;
    std::promise<TrimCacheReport> promise;
  };

  struct PendingReap {
    KvCacheReapRequest request;
    std::promise<KvCacheReapReport> promise;
  };

  struct PendingColdClear {
    bool include_pinned = true;
    std::promise<KvCacheReapReport> promise;
  };

  struct PendingHotClear {
    bool include_pinned = true;
    std::promise<TrimCacheReport> promise;
  };

  struct PendingVisionClear {
    std::promise<TrimCacheReport> promise;
  };

  struct PendingLoraReload {
    std::string lora_adapter;
    std::string lora_mode;
    std::promise<std::pair<bool, std::string>> promise;
  };

  struct PendingSlotShrink {
    std::uint64_t target_free_bytes = 0;
    std::promise<SlotControlReport> promise;
  };

  struct PendingSlotExpand {
    std::size_t target_slots = 0;
    std::promise<SlotControlReport> promise;
  };

  void process_pending_reaps() {
    std::deque<PendingReap> local_reaps;
    std::deque<PendingColdClear> local_clears;
    {
      std::lock_guard lock(request_mutex_);
      if (reap_queue_.empty() && cold_clear_queue_.empty()) {
        return;
      }
      local_reaps.swap(reap_queue_);
      local_clears.swap(cold_clear_queue_);
    }
    for (auto &item : local_reaps) {
      try {
        item.promise.set_value(backend_->reap_kv_cache(item.request));
      } catch (...) {
        item.promise.set_value(KvCacheReapReport{});
      }
    }
    for (auto &item : local_clears) {
      try {
        item.promise.set_value(backend_->clear_cold_cache(item.include_pinned));
      } catch (...) {
        item.promise.set_value(KvCacheReapReport{});
      }
    }
  }

  void process_pending_trims() {
    process_pending_reaps();
    std::deque<PendingTrim> local;
    std::deque<PendingHotClear> local_hot_clears;
    std::deque<PendingVisionClear> local_vision_clears;
    std::deque<PendingLoraReload> local_reloads;
    std::deque<PendingSlotShrink> local_slot_shrinks;
    std::deque<PendingSlotExpand> local_slot_expands;
    {
      std::lock_guard lock(request_mutex_);
      if (trim_queue_.empty() && hot_clear_queue_.empty() &&
          vision_clear_queue_.empty() && lora_reload_queue_.empty() &&
          slot_shrink_queue_.empty() && slot_expand_queue_.empty()) {
        return;
      }
      local.swap(trim_queue_);
      local_hot_clears.swap(hot_clear_queue_);
      local_vision_clears.swap(vision_clear_queue_);
      local_reloads.swap(lora_reload_queue_);
      local_slot_shrinks.swap(slot_shrink_queue_);
      local_slot_expands.swap(slot_expand_queue_);
    }
    for (auto &item : local) {
      try {
        item.promise.set_value(backend_->trim_cache(item.target_free_bytes));
      } catch (...) {
        item.promise.set_value(TrimCacheReport{});
      }
    }
    for (auto &item : local_hot_clears) {
      try {
        item.promise.set_value(backend_->clear_hot_cache(item.include_pinned));
      } catch (...) {
        item.promise.set_value(TrimCacheReport{});
      }
    }
    for (auto &item : local_vision_clears) {
      try {
        item.promise.set_value(backend_->clear_vision_cache());
      } catch (...) {
        item.promise.set_value(TrimCacheReport{});
      }
    }
    for (auto &item : local_reloads) {
      try {
        std::string err_msg;
        const bool ok =
            backend_->reload_lora(item.lora_adapter, item.lora_mode, &err_msg);
        item.promise.set_value({ok, std::move(err_msg)});
      } catch (const std::exception &ex) {
        item.promise.set_value({false, ex.what()});
      } catch (...) {
        item.promise.set_value({false, "unknown LoRA reload failure"});
      }
    }
    for (auto &item : local_slot_shrinks) {
      try {
        item.promise.set_value(
            backend_->shrink_idle_secondary_slots(item.target_free_bytes));
      } catch (...) {
        item.promise.set_value(SlotControlReport{});
      }
    }
    for (auto &item : local_slot_expands) {
      try {
        item.promise.set_value(
            backend_->expand_slots_to_budget(item.target_slots));
      } catch (...) {
        item.promise.set_value(SlotControlReport{});
      }
    }
  }

  void fail_pending_trims() {
    std::deque<PendingTrim> local;
    std::deque<PendingHotClear> local_hot_clears;
    std::deque<PendingVisionClear> local_vision_clears;
    std::deque<PendingReap> local_reaps;
    std::deque<PendingColdClear> local_clears;
    std::deque<PendingLoraReload> local_reloads;
    std::deque<PendingSlotShrink> local_slot_shrinks;
    std::deque<PendingSlotExpand> local_slot_expands;
    {
      std::lock_guard lock(request_mutex_);
      local.swap(trim_queue_);
      local_hot_clears.swap(hot_clear_queue_);
      local_vision_clears.swap(vision_clear_queue_);
      local_reaps.swap(reap_queue_);
      local_clears.swap(cold_clear_queue_);
      local_reloads.swap(lora_reload_queue_);
      local_slot_shrinks.swap(slot_shrink_queue_);
      local_slot_expands.swap(slot_expand_queue_);
    }
    for (auto &item : local) {
      item.promise.set_value(TrimCacheReport{});
    }
    for (auto &item : local_hot_clears) {
      item.promise.set_value(TrimCacheReport{});
    }
    for (auto &item : local_vision_clears) {
      item.promise.set_value(TrimCacheReport{});
    }
    for (auto &item : local_reaps) {
      item.promise.set_value(KvCacheReapReport{});
    }
    for (auto &item : local_clears) {
      item.promise.set_value(KvCacheReapReport{});
    }
    for (auto &item : local_reloads) {
      item.promise.set_value({false, "engine is shut down"});
    }
    for (auto &item : local_slot_shrinks) {
      item.promise.set_value(SlotControlReport{});
    }
    for (auto &item : local_slot_expands) {
      item.promise.set_value(SlotControlReport{});
    }
  }

  void push_event(TokenEvent event) {
    {
      std::lock_guard lock(event_mutex_);
      events_.push_back(std::move(event));
    }
    event_cv_.notify_all();
  }

  [[nodiscard]] std::size_t max_queue_depth() const noexcept {
    return std::max<std::size_t>(
        64U, static_cast<std::size_t>(load_options_.max_concurrency) * 16U);
  }

  void release_waiting_lease(std::uint64_t &entry_id) noexcept {
    if (entry_id != 0U) {
      backend_->release_waiting_prefix_lease(entry_id);
      entry_id = 0U;
    }
  }

  void maybe_emit_started_event(RequestItem &item, detail::BackendTask &task) {
    if (!item.emit_started_event || item.started_emitted) {
      return;
    }
    if (auto started_stats = task.consume_started_event()) {
      item.started_emitted = true;
      push_event({
          .request_id = item.id,
          .kind = EventKind::started,
          .request_stats = std::move(*started_stats),
      });
    }
  }

  template <class CanStart>
  std::optional<RequestItem> dequeue_next_request_locked(CanStart &&can_start) {
    constexpr std::size_t kScanWindow = 16U;
    const std::uint32_t max_bypass =
        static_cast<std::uint32_t>(load_options_.max_concurrency) * 2U;
    const auto first = std::find_if(request_queue_.begin(), request_queue_.end(),
                                   can_start);
    if (first == request_queue_.end())
      return std::nullopt;
    const auto first_idx = std::size_t(first - request_queue_.begin());
    std::size_t best_idx = first_idx;

    if (first->bypass_count < max_bypass) {
      const std::size_t limit =
          std::min(request_queue_.size(), first_idx + kScanWindow);
      auto rank_of = [](const RequestItem &item) {
        return std::tuple<std::uint8_t, std::uint32_t, std::uint64_t>(
            static_cast<std::uint8_t>(item.request.priority),
            item.uncached_tokens / 512U, item.arrival_seq);
      };
      auto best_rank = rank_of(*first);
      for (std::size_t i = first_idx + 1U; i < limit; ++i) {
        if (!can_start(request_queue_[i]))
          continue;
        const auto candidate_rank = rank_of(request_queue_[i]);
        if (candidate_rank < best_rank) {
          best_rank = candidate_rank;
          best_idx = i;
        }
      }
    }

    for (std::size_t j = first_idx; j < best_idx; ++j) {
      if (can_start(request_queue_[j]))
        ++request_queue_[j].bypass_count;
    }

    RequestItem chosen = std::move(request_queue_[best_idx]);
    request_queue_.erase(request_queue_.begin() +
                         static_cast<std::ptrdiff_t>(best_idx));
    return chosen;
  }

  void finish_request(const RequestItem &item,
                      const detail::ExecutionResult &result) {
    switch (result.kind) {
    case EventKind::finished:
      completed_.fetch_add(1, std::memory_order_relaxed);
      break;
    case EventKind::aborted:
      aborted_.fetch_add(1, std::memory_order_relaxed);
      break;
    case EventKind::failed:
      failed_.fetch_add(1, std::memory_order_relaxed);
      break;
    case EventKind::tokens:
    case EventKind::started:
      throw std::logic_error("backend returned a non-terminal result");
    }
    {
      std::lock_guard lock(request_mutex_);
      cancellations_.erase(item.id);
      if (active_count_ == 0)
        throw std::logic_error("active request count underflow");
      --active_count_;
      active_request_id_ = 0;
    }
    push_event({
        .request_id = item.id,
        .kind = result.kind,
        .finish_reason = result.finish_reason,
        .error = result.error,
        .request_stats = result.request_stats,
    });
  }

  void worker_loop() {
    backend_->bind_owner(std::this_thread::get_id());
    worker_loop_interleaved();
  }

  void worker_loop_interleaved() {
    struct Active {
      RequestItem item;
      std::unique_ptr<detail::BackendTask> task;
    };
    std::deque<Active> ready;
    const std::function<bool()> warm_admission_pending = [this] {
      std::scoped_lock lock(request_mutex_);
      return std::ranges::any_of(request_queue_, [](const auto &item) {
        return item.request.stream_role == SessionStreamRole::MainInteractive &&
               item.uncached_tokens < 1024U &&
               item.uncached_tokens < item.request.prompt_tokens.size();
      });
    };
    std::uint64_t seen_slot_ready_seq = 0;
    for (;;) {
      process_pending_reaps();
      process_pending_trims();
      {
        std::lock_guard lock(request_mutex_);
        seen_slot_ready_seq = slot_ready_seq_;
      }
      (void)backend_->commit_staged_slots_on_owner();
      // Step 0: Reap hard-aborted tasks in `ready` before admitting queued
      // requests so superseded/cancelled turns immediately free their physical
      // KV/GDN slot and concurrency budget instead of overlapping with their
      // replacement turn.
      for (std::size_t idx = 0, n = ready.size(); idx < n; ++idx) {
        auto current = std::move(ready.front());
        ready.pop_front();
        if (current.item.cancelled->load(std::memory_order_acquire)) {
          maybe_emit_started_event(current.item, *current.task);
          detail::ExecutionResult aborted_res{
              .kind = EventKind::aborted,
              .finish_reason = "cancelled",
              .request_stats = current.task->request_stats(),
          };
          current.task.reset();
          finish_request(current.item, aborted_res);
        } else {
          ready.push_back(std::move(current));
        }
      }
      const std::size_t max_conc = std::size_t(load_options_.max_concurrency);
      const std::size_t admit_cap =
          std::min<std::size_t>(max_conc,
                                std::max<std::size_t>(
                                    1U, backend_->ready_slot_capacity()));
      while (ready.size() < admit_cap) {
        RequestItem item;
        const auto idle_wait =
            ready.empty() ? backend_->idle_maintenance_timeout() : std::nullopt;
        {
          std::unique_lock lock(request_mutex_);
          if (ready.empty()) {
            const auto pred = [this, &seen_slot_ready_seq] {
              return stop_requested_ || !request_queue_.empty() ||
                     !trim_queue_.empty() || !hot_clear_queue_.empty() ||
                     !vision_clear_queue_.empty() || !reap_queue_.empty() ||
                     !cold_clear_queue_.empty() || !lora_reload_queue_.empty() ||
                     !slot_shrink_queue_.empty() || !slot_expand_queue_.empty() ||
                     slot_ready_seq_ != seen_slot_ready_seq;
            };
            if (idle_wait.has_value()) {
              if (!request_cv_.wait_for(lock, *idle_wait, pred)) {
                lock.unlock();
                backend_->on_idle_timeout();
                break;
              }
            } else {
              request_cv_.wait(lock, pred);
            }
          }
          if (request_queue_.empty()) break;
          std::vector<detail::BackendTask *> active_tasks;
          if (!ready.empty()) {
            active_tasks.reserve(ready.size());
            for (const auto &active : ready) {
              active_tasks.push_back(active.task.get());
            }
          }
          auto next = dequeue_next_request_locked(
              [&](const RequestItem &pending) {
                if (pending.cold_classifier &&
                    std::any_of(ready.begin(), ready.end(),
                                [&](const Active &active) {
                                  return active.item.cold_classifier ==
                                         pending.cold_classifier;
                                })) {
                  return false;
                }
                if (pending.cancelled &&
                    pending.cancelled->load(std::memory_order_acquire)) {
                  return true;
                }
                if (!active_tasks.empty()) {
                  const std::size_t prompt_len =
                      pending.request.prompt_tokens.size();
                  const std::size_t already_matched =
                      (prompt_len >= pending.uncached_tokens)
                          ? (prompt_len - pending.uncached_tokens)
                          : 0U;
                  if (backend_->should_defer_for_inflight_prefix(
                          active_tasks, pending.request, already_matched)) {
                    return false;
                  }
                }
                return true;
              });
          if (!next)
            break;
          item = std::move(*next);
          active_request_id_ = item.id;
          ++active_count_;
        }
        if (item.cancelled->load(std::memory_order_acquire)) {
          release_waiting_lease(item.waiting_entry_id);
          finish_request(item, {.kind = EventKind::aborted,
                                .finish_reason = "cancelled"});
          continue;
        }
        try {
          auto task = backend_->start(
              std::move(item.request), item.cancelled, item.cancel_flags,
              [this, request_id = item.id](
                  std::vector<std::int32_t> tokens,
                  std::vector<TokenLogprobStep> logprobs) {
                emitted_tokens_.fetch_add(tokens.size(),
                                          std::memory_order_relaxed);
                push_event({.request_id = request_id,
                            .tokens = std::move(tokens),
                            .logprobs = std::move(logprobs),
                            .kind = EventKind::tokens});
              });
          release_waiting_lease(item.waiting_entry_id);
          maybe_emit_started_event(item, *task);
          ready.push_back({std::move(item), std::move(task)});
        } catch (const std::exception &error) {
          release_waiting_lease(item.waiting_entry_id);
          finish_request(item, {.kind = EventKind::failed,
                                .finish_reason = "error",
                                .error = error.what()});
        } catch (...) {
          release_waiting_lease(item.waiting_entry_id);
          finish_request(item, {.kind = EventKind::failed,
                                .finish_reason = "error",
                                .error = "unknown backend failure"});
        }
      }
      // Trigger non-blocking background expansion when queued + active demand
      // exceeds currently ready slots, while immediately running ready slots.
      if (admit_cap < max_conc) {
        std::size_t qsize = 0;
        {
          std::lock_guard lock(request_mutex_);
          qsize = request_queue_.size();
        }
        const std::size_t demand = ready.size() + qsize;
        if (demand > admit_cap) {
          backend_->request_slot_expansion(std::min<std::size_t>(max_conc, demand));
        }
      }
      if (ready.empty()) {
        process_pending_trims();
        std::lock_guard lock(request_mutex_);
        if (stop_requested_ && request_queue_.empty()) break;
        continue;
      }
      if (backend_->batch_enabled() && ready.size() > 1) {
        std::vector<detail::BackendTask *> tasks;
        tasks.reserve(ready.size());
        for (auto &entry : ready) tasks.push_back(entry.task.get());
        std::vector<std::optional<detail::ExecutionResult>> outcomes;
        try {
          outcomes = backend_->advance_batch(tasks, warm_admission_pending);
          if (outcomes.size() != ready.size())
            throw std::logic_error("backend batch result count mismatch");
        } catch (const std::exception &error) {
          outcomes.assign(ready.size(), detail::ExecutionResult{
                                            .kind = EventKind::failed,
                                            .finish_reason = "error",
                                            .error = error.what()});
        } catch (...) {
          outcomes.assign(ready.size(), detail::ExecutionResult{
                                            .kind = EventKind::failed,
                                            .finish_reason = "error",
                                            .error = "unknown batch failure"});
        }
        const auto count = outcomes.size();
        for (std::size_t index = 0; index < count; ++index) {
          auto current = std::move(ready.front());
          ready.pop_front();
          maybe_emit_started_event(current.item, *current.task);
          if (outcomes[index]) {
            if (outcomes[index]->kind == EventKind::failed) {
              current.task->mark_failed();
            }
            outcomes[index]->request_stats = current.task->request_stats();
            current.task.reset();
            finish_request(current.item, *outcomes[index]);
          } else {
            ready.push_back(std::move(current));
          }
        }
        continue;
      }
      auto current = std::move(ready.front());
      ready.pop_front();
      std::optional<detail::ExecutionResult> result;
      try {
        result = current.item.cancelled->load(std::memory_order_acquire)
                     ? std::optional(detail::ExecutionResult{
                           .kind = EventKind::aborted,
                           .finish_reason = "cancelled"})
                     : current.task->advance();
      } catch (const std::exception &error) {
        result = detail::ExecutionResult{.kind = EventKind::failed,
                                         .finish_reason = "error",
                                         .error = error.what()};
      } catch (...) {
        result = detail::ExecutionResult{.kind = EventKind::failed,
                                         .finish_reason = "error",
                                         .error = "unknown backend failure"};
      }
      maybe_emit_started_event(current.item, *current.task);
      if (result) {
        if (result->kind == EventKind::failed) {
          current.task->mark_failed();
        }
        result->request_stats = current.task->request_stats();
        current.task.reset(); // release slot before a new request starts
        finish_request(current.item, *result);
      } else {
        ready.push_back(std::move(current));
      }
    }
    std::vector<std::uint64_t> leftover_leases;
    {
      std::lock_guard lock(request_mutex_);
      leftover_leases.reserve(request_queue_.size());
      for (auto &item : request_queue_) {
        if (item.waiting_entry_id != 0U) {
          leftover_leases.push_back(item.waiting_entry_id);
          item.waiting_entry_id = 0U;
        }
      }
      request_queue_.clear();
    }
    for (const std::uint64_t entry_id : leftover_leases) {
      backend_->release_waiting_prefix_lease(entry_id);
    }
    fail_pending_trims();
    worker_done_.store(true, std::memory_order_release);
    event_cv_.notify_all();
  }

  LoadOptions load_options_;
  std::unique_ptr<detail::Backend> backend_;

  mutable std::mutex request_mutex_;
  std::condition_variable request_cv_;
  std::deque<RequestItem> request_queue_;
  std::deque<PendingTrim> trim_queue_;
  std::deque<PendingHotClear> hot_clear_queue_;
  std::deque<PendingVisionClear> vision_clear_queue_;
  std::deque<PendingReap> reap_queue_;
  std::deque<PendingColdClear> cold_clear_queue_;
  std::deque<PendingLoraReload> lora_reload_queue_;
  std::deque<PendingSlotShrink> slot_shrink_queue_;
  std::deque<PendingSlotExpand> slot_expand_queue_;
  std::uint64_t slot_ready_seq_ = 0;
  std::unordered_map<std::uint64_t, CancellationHandle> cancellations_;
  std::uint64_t next_request_id_ = 1;
  std::uint64_t next_arrival_seq_ = 1;
  std::uint64_t active_request_id_ = 0;
  std::int32_t active_count_ = 0;
  bool accepting_ = true;
  bool stop_requested_ = false;

  std::mutex event_mutex_;
  std::condition_variable event_cv_;
  std::deque<TokenEvent> events_;
  std::atomic<bool> worker_done_ = false;

  std::atomic<std::uint64_t> submitted_ = 0;
  std::atomic<std::uint64_t> completed_ = 0;
  std::atomic<std::uint64_t> aborted_ = 0;
  std::atomic<std::uint64_t> failed_ = 0;
  std::atomic<std::uint64_t> emitted_tokens_ = 0;

  std::mutex shutdown_mutex_;
  std::thread worker_;
};

std::unique_ptr<Engine> Engine::create(const LoadOptions &load_options) {
  LoadOptions normalized = load_options;
  if (normalized.lora_mode.empty()) {
    normalized.lora_mode = "merge";
  }
  if (normalized.lora_mode != "merge" && normalized.lora_mode != "bypass") {
    throw std::invalid_argument("lora_mode must be merge or bypass");
  }
  std::unique_ptr<detail::Backend> backend;
  {
    std::filesystem::path cfg_path =
        std::filesystem::path(normalized.model_dir) / "config.json";
    if (const auto it = normalized.path_overrides.find("config");
        it != normalized.path_overrides.end() && !it->second.empty()) {
      cfg_path = std::filesystem::path(it->second);
    }
    std::error_code cfg_ec;
    if (std::filesystem::is_regular_file(cfg_path, cfg_ec)) {
      const auto model_cfg = load_qwen_model_config(cfg_path);
      if (model_cfg.is_deepseek_v41) {
        backend = std::make_unique<dsv41::DeepSeekV41Backend>(normalized);
      }
    }
  }
  if (!backend) {
    backend = std::make_unique<detail::NativeBackend>(normalized);
  }
  return std::unique_ptr<Engine>(
      new Engine(std::make_unique<Impl>(normalized, std::move(backend))));
}

std::unique_ptr<Engine>
Engine::create_fake(const LoadOptions &load_options,
                    const FakeBackendOptions &fake_options) {
  if(parse_sampling_contract(load_options.sampling_contract)!=SamplingContract::LegacyRejectionV1)
    throw std::invalid_argument("position-coupled sampling requires native backend");
  LoadOptions normalized = load_options;
  if (normalized.lora_mode.empty()) {
    normalized.lora_mode = "merge";
  }
  if (normalized.lora_mode != "merge" && normalized.lora_mode != "bypass") {
    throw std::invalid_argument("lora_mode must be merge or bypass");
  }
  auto backend = std::make_unique<detail::FakeBackend>(fake_options, normalized);
  return std::unique_ptr<Engine>(
      new Engine(std::make_unique<Impl>(normalized, std::move(backend))));
}

Engine::Engine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

Engine::~Engine() = default;

std::uint64_t Engine::submit(SubmitRequest request) {
  return impl_->submit(std::move(request));
}

bool Engine::cancel(std::uint64_t request_id) {
  return impl_->cancel(request_id);
}

bool Engine::stop_generation(std::uint64_t request_id) {
  return impl_->stop_generation(request_id);
}

std::vector<TokenEvent>
Engine::poll_events(std::chrono::microseconds max_wait) {
  return impl_->poll_events(max_wait);
}

CapacityReport Engine::capacity() const { return impl_->capacity(); }

StatsReport Engine::stats() const { return impl_->stats(); }

std::uint64_t Engine::resident_memory_bytes() const {
  return impl_->resident_memory_bytes();
}

std::string Engine::gpu_fault_error() const {
  return impl_->gpu_fault_error();
}

TrimCacheReport Engine::trim_cache(std::uint64_t target_free_bytes) {
  return impl_->trim_cache(target_free_bytes);
}

TrimCacheReport Engine::clear_hot_cache(bool include_pinned) {
  return impl_->clear_hot_cache(include_pinned);
}

TrimCacheReport Engine::clear_vision_cache() {
  return impl_->clear_vision_cache();
}

KvCacheReapReport Engine::reap_kv_cache(const KvCacheReapRequest &request) {
  return impl_->reap_kv_cache(request);
}

KvCacheReapReport Engine::clear_cold_cache(bool include_pinned) {
  return impl_->clear_cold_cache(include_pinned);
}

void Engine::set_scheduler_hint(const SchedulerHint &hint) {
  impl_->set_scheduler_hint(hint);
}

SlotControlReport
Engine::shrink_idle_secondary_slots(std::uint64_t target_free_bytes) {
  return impl_->shrink_idle_secondary_slots(target_free_bytes);
}

SlotControlReport Engine::expand_slots_to_budget(std::size_t target_slots) {
  return impl_->expand_slots_to_budget(target_slots);
}

bool Engine::reload_lora(const std::string &lora_adapter,
                         const std::string &lora_mode, std::string *error) {
  return impl_->reload_lora(lora_adapter, lora_mode, error);
}

void Engine::shutdown() { impl_->shutdown(); }

} // namespace omlx::m5
