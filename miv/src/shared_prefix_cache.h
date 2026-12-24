#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <functional>
#include <future>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "nvme_kv_tier.h"
#include "omlx_m5/execution_contract.h"
#include "omlx_m5/kv_page_pool.h"
#include "omlx_m5/mtp_forward.h"
#include "omlx_m5/qwen_forward.h"
#include "omlx_m5/types.h"

namespace omlx::m5::detail {

namespace prefix_detail {

inline std::uint64_t prefix_unix_now_ms() noexcept {
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  const auto ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
  return ms > 0 ? static_cast<std::uint64_t>(ms) : 0ULL;
}

inline bool prefix_trace_enabled() noexcept {
  static const bool enabled = [] {
    const char *value = std::getenv("OMLX_M5_TRACE_REQUESTS");
    return value != nullptr && std::string_view(value) == "1";
  }();
  return enabled;
}

inline bool prefix_lease_trace_enabled() noexcept {
  static const bool enabled = [] {
    const char *value = std::getenv("OMLX_M5_TRACE_PREFIX_LEASE_LIFETIME");
    return value && std::string_view(value) == "1";
  }();
  return enabled;
}

inline bool q4_s10_junction_pin_enabled() noexcept {
  const char *value = std::getenv("OMLX_M5_DISABLE_Q4_S10_JUNCTION_PIN");
  return !(value && std::string_view(value) == "1");
}

// Opt-in timings include every metadata acquisition, including short lookup
// and pressure paths that do not take the payload gate.
class PrefixMetadataMutex {
public:
  void lock() {
    if (!prefix_trace_enabled()) {
      mutex_.lock();
      return;
    }
    const auto start = Clock::now();
    mutex_.lock();
    acquired_ = Clock::now();
    max_wait_ms_ = std::max(max_wait_ms_, elapsed_ms(start, acquired_));
  }

  void unlock() {
    if (!prefix_trace_enabled()) {
      mutex_.unlock();
      return;
    }
    const double hold_ms = elapsed_ms(acquired_, Clock::now());
    ++acquisitions_;
    max_hold_ms_ = std::max(max_hold_ms_, hold_ms);
    mutex_.unlock();
    if (hold_ms >= 2.0)
      std::fprintf(stderr, "miv prefix_metadata_slow hold_ms=%.3f\n", hold_ms);
  }

  void report_before_teardown() {
    if (!prefix_trace_enabled())
      return;
    std::scoped_lock lock(mutex_);
    std::fprintf(stderr, "miv prefix_metadata_summary locks=%llu "
                         "max_wait_ms=%.3f max_hold_ms=%.3f\n",
                 static_cast<unsigned long long>(acquisitions_),
                 max_wait_ms_, max_hold_ms_);
  }

private:
  using Clock = std::chrono::steady_clock;
  static double elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
  }

  std::mutex mutex_;
  Clock::time_point acquired_{};
  std::uint64_t acquisitions_ = 0;
  double max_wait_ms_ = 0.0, max_hold_ms_ = 0.0;
};

// Only the engine owner may temporarily release metadata while operating on a
// payload. The second gate excludes UMA eviction of its entries and leases.
class PayloadLock {
public:
  PayloadLock(std::mutex &payload, PrefixMetadataMutex &metadata,
              const char *operation, std::size_t slot,
              double *request_payload_cpu_ms = nullptr)
      : operation_(operation), slot_(slot), payload_(payload),
        metadata_(metadata, std::defer_lock),
        request_payload_cpu_ms_(request_payload_cpu_ms) {
    lock_metadata();
  }

  ~PayloadLock() { unlock_metadata(); }

  void mark_metadata_stage(const char *stage) noexcept {
    if (acquired_ == Clock::time_point{} || stage_count_ == stages_.size())
      return;
    const auto now = Clock::now();
    stages_[stage_count_++] = {stage, elapsed_ms(stage_start_, now)};
    stage_start_ = now;
  }

  class Unlocked {
  public:
    Unlocked(PayloadLock *owner, const char *stage, std::uint64_t bytes = 0)
        : owner_(owner), stage_(stage), bytes_(bytes) {
      if (!owner_)
        return;
      owner_->unlock_metadata();
      if (owner_->acquired_ != Clock::time_point{}) {
        start_ = Clock::now();
        cpu_start_ms_ = cpu_ms();
        phase_start_ = start_;
        phase_cpu_start_ms_ = cpu_start_ms_;
      }
    }
    ~Unlocked() {
      if (!owner_)
        return;
      if (start_ != Clock::time_point{}) {
        const double cpu_end_ms = cpu_ms();
        const double cpu_elapsed_ms =
            cpu_start_ms_ >= 0 && cpu_end_ms >= 0 ? cpu_end_ms - cpu_start_ms_
                                                   : -1.0;
        if (cpu_elapsed_ms >= 0.0 && owner_->request_payload_cpu_ms_)
          *owner_->request_payload_cpu_ms_ += cpu_elapsed_ms;
        const double wall_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - start_).count();
        std::fprintf(stderr, "miv prefix_payload operation=%s stage=%s slot=%zu "
                             "bytes=%llu cpu_ms=%.3f wall_ms=%.3f\n",
                     owner_->operation_, stage_, owner_->slot_,
                     static_cast<unsigned long long>(bytes_), cpu_elapsed_ms,
                     wall_ms);
        if (cpu_elapsed_ms >= 15.0) {
          for (std::size_t i = 0; i < phase_count_; ++i) {
            const auto &phase = phases_[i];
            std::fprintf(stderr, "miv prefix_payload_phase operation=%s slot=%zu "
                                 "phase=%s cpu_ms=%.3f wall_ms=%.3f\n",
                         owner_->operation_, owner_->slot_, phase.name,
                         phase.cpu_ms, phase.wall_ms);
          }
        }
      }
      owner_->lock_metadata();
    }
    Unlocked(const Unlocked &) = delete;
    Unlocked &operator=(const Unlocked &) = delete;
    void set_bytes(std::uint64_t bytes) { bytes_ = bytes; }
    void finish_phase(const char *name) noexcept {
      if (start_ == Clock::time_point{} || phase_count_ == phases_.size())
        return;
      const auto now = Clock::now();
      const double cpu = cpu_ms();
      phases_[phase_count_++] = {
          name,
          cpu >= 0.0 && phase_cpu_start_ms_ >= 0.0
              ? cpu - phase_cpu_start_ms_
              : -1.0,
          std::chrono::duration<double, std::milli>(now - phase_start_).count(),
      };
      phase_start_ = now;
      phase_cpu_start_ms_ = cpu;
    }

  private:
    using Clock = std::chrono::steady_clock;
    static double cpu_ms() {
      timespec value{};
      if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &value) != 0)
        return -1.0;
      return static_cast<double>(value.tv_sec) * 1e3 +
             static_cast<double>(value.tv_nsec) * 1e-6;
    }

    PayloadLock *owner_;
    const char *stage_;
    std::uint64_t bytes_;
    Clock::time_point start_{};
    double cpu_start_ms_ = -1.0;
    struct Phase {
      const char *name = nullptr;
      double cpu_ms = 0.0;
      double wall_ms = 0.0;
    };
    std::array<Phase, 3> phases_{};
    std::size_t phase_count_ = 0;
    Clock::time_point phase_start_{};
    double phase_cpu_start_ms_ = -1.0;
  };

private:
  using Clock = std::chrono::steady_clock;

  static double elapsed_ms(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
  }

  void lock_metadata() {
    const bool trace = prefix_trace_enabled();
    wait_start_ = trace ? Clock::now() : Clock::time_point{};
    metadata_.lock();
    acquired_ = trace ? Clock::now() : Clock::time_point{};
    stage_start_ = acquired_;
    stage_count_ = 0;
  }

  void unlock_metadata() {
    const auto end = acquired_ == Clock::time_point{} ? acquired_ : Clock::now();
    metadata_.unlock();
    if (acquired_ == Clock::time_point{})
      return;
    const double held = elapsed_ms(acquired_, end);
    std::fprintf(stderr, "miv prefix_mutex operation=%s slot=%zu wait_ms=%.3f "
                         "hold_ms=%.3f\n",
                 operation_, slot_, elapsed_ms(wait_start_, acquired_), held);
    if (held >= 2.0) {
      for (std::size_t i = 0; i < stage_count_; ++i) {
        std::fprintf(stderr, "miv prefix_metadata_stage operation=%s slot=%zu "
                             "stage=%s wall_ms=%.3f\n",
                     operation_, slot_, stages_[i].name, stages_[i].wall_ms);
      }
      if (stage_count_ > 0U) {
        std::fprintf(stderr, "miv prefix_metadata_stage operation=%s slot=%zu "
                             "stage=after_last_marker wall_ms=%.3f\n",
                     operation_, slot_, elapsed_ms(stage_start_, end));
      }
    }
  }

  const char *operation_;
  std::size_t slot_;
  std::unique_lock<std::mutex> payload_;
  std::unique_lock<PrefixMetadataMutex> metadata_;
  double *request_payload_cpu_ms_;
  Clock::time_point wait_start_{}, acquired_{};
  struct StageTime {
    const char *name;
    double wall_ms;
  };
  std::array<StageTime, 6> stages_{};
  Clock::time_point stage_start_{};
  std::size_t stage_count_ = 0;
};

[[nodiscard]] inline std::uint64_t
fnv1a_tokens(std::span<const std::uint32_t> tokens,
             std::uint64_t seed = 14695981039346656037ULL) noexcept {
  std::uint64_t h = seed;
  for (std::uint32_t tok : tokens) {
    h ^= std::uint64_t(tok);
    h *= 1099511628211ULL;
  }
  return h;
}

[[nodiscard]] inline std::vector<std::uint64_t>
compute_page_hashes(std::span<const std::uint32_t> tokens,
                    std::size_t page_tokens = 64) {
  std::vector<std::uint64_t> hashes;
  if (page_tokens == 0)
    return hashes;
  const std::size_t full_pages = tokens.size() / page_tokens;
  hashes.reserve(full_pages);
  std::uint64_t running = 14695981039346656037ULL;
  for (std::size_t p = 0; p < full_pages; ++p) {
    running = fnv1a_tokens(tokens.subspan(p * page_tokens, page_tokens), running);
    hashes.push_back(running);
  }
  return hashes;
}

[[nodiscard]] inline std::uint64_t
finish_prompt_hash(std::span<const std::uint32_t> tokens,
                   std::span<const std::uint64_t> page_hashes) noexcept {
  if (page_hashes.empty())
    return fnv1a_tokens(tokens);
  return fnv1a_tokens(tokens.subspan(page_hashes.size() * 64U), page_hashes.back());
}

[[nodiscard]] inline std::size_t
longest_common_prefix(std::span<const std::uint32_t> a,
                      std::span<const std::uint32_t> b) noexcept {
  const std::size_t limit = std::min(a.size(), b.size());
  std::size_t i = 0;
  while (i < limit && a[i] == b[i]) {
    ++i;
  }
  return i;
}

[[nodiscard]] inline bool
is_strict_prefix(std::span<const std::uint32_t> shorter,
                 std::span<const std::uint64_t> shorter_pages,
                 std::span<const std::uint32_t> longer,
                 std::span<const std::uint64_t> longer_pages) noexcept {
  if (shorter.empty() || shorter.size() >= longer.size()) {
    return false;
  }
  if (!shorter_pages.empty()) {
    if (shorter_pages.size() > longer_pages.size() ||
        shorter_pages.back() != longer_pages[shorter_pages.size() - 1U]) {
      return false;
    }
  }
  return std::equal(shorter.begin(), shorter.end(), longer.begin());
}

} // namespace prefix_detail

// 64-session LRU table tracking each conversation's previous prompt tokens so
// mid-history mutations (compaction, injected reminders) dynamically place a
// SessionAnchor at LCP(last_prompt, prompt).
class SessionStateTable final {
public:
  static constexpr std::size_t kMaxSessions = 64U;

  [[nodiscard]] std::size_t
  observe_and_lcp(std::uint64_t session_id_hash,
                  std::span<const std::uint32_t> prompt) {
    if (session_id_hash == 0ULL || prompt.empty()) {
      return 0U;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (const auto it = by_session_.find(session_id_hash);
        it != by_session_.end()) {
      const std::size_t lcp =
          prefix_detail::longest_common_prefix(it->second->tokens, prompt);
      it->second->tokens.assign(prompt.begin(), prompt.end());
      lru_.splice(lru_.begin(), lru_, it->second);
      return lcp;
    }
    lru_.push_front(Record{
        .session_id_hash = session_id_hash,
        .tokens = std::vector<std::uint32_t>(prompt.begin(), prompt.end()),
    });
    by_session_.emplace(session_id_hash, lru_.begin());
    while (lru_.size() > kMaxSessions) {
      by_session_.erase(lru_.back().session_id_hash);
      lru_.pop_back();
    }
    return 0U;
  }

  [[nodiscard]] std::size_t
  peek_lcp(std::uint64_t session_id_hash,
           std::span<const std::uint32_t> prompt) const noexcept {
    if (session_id_hash == 0ULL || prompt.empty()) {
      return 0U;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = by_session_.find(session_id_hash);
    if (it == by_session_.end()) {
      return 0U;
    }
    return prefix_detail::longest_common_prefix(it->second->tokens, prompt);
  }

  void update_last_prompt(std::uint64_t session_id_hash,
                          std::span<const std::uint32_t> prompt) {
    static_cast<void>(observe_and_lcp(session_id_hash, prompt));
  }

  void clear() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    by_session_.clear();
    lru_.clear();
  }

  [[nodiscard]] std::size_t size() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return lru_.size();
  }

private:
  struct Record {
    std::uint64_t session_id_hash = 0;
    std::vector<std::uint32_t> tokens;
  };
  mutable std::mutex mutex_;
  std::list<Record> lru_;
  std::unordered_map<std::uint64_t, typename std::list<Record>::iterator>
      by_session_;
};

// Engine-wide Cross-Slot COW Zero-Move UMA Radix Prefix Cache combining:
// 1. 64-token cumulative page-hash Radix tree (O(L/64) hot + cold lookup).
// 2. 4-tier non-destructive multi-frontier retention (SharedPinned, SessionAnchor,
//    PreGenHistory, PostDecode) + waiting_leases queue protection.
// 3. Zero-move GPU-resident UMA continuation slabs + marginal unique KV page GDSF.
// 4. Two-Pass Ancestor-First Eviction + WAKMan 3-expert tournament + KVSET MRC.
// 5. Non-blocking background NVMe cold spill + cross-restart lazy index persistence.
template <class SamplingKeyType>
class SharedPrefixCache final {
public:
  static constexpr std::size_t kMaxSessionAnchorsPerSession = 2U;
  static constexpr std::size_t kMaxPreGenPerSession = 2U;
  static constexpr std::size_t kMaxPostDecodePerSession = 1U;

  struct Entry {
    std::uint64_t id = 0;
    std::string identity;
    std::vector<std::uint32_t> tokens;
    std::shared_ptr<const std::vector<std::uint32_t>> token_owner;
    std::size_t shared_token_count = 0;
    [[nodiscard]] std::span<const std::uint32_t> token_span() const noexcept {
      return token_owner
                 ? std::span<const std::uint32_t>(*token_owner).first(shared_token_count)
                 : std::span<const std::uint32_t>(tokens);
    }
    std::vector<std::uint64_t> page_hashes;
    std::uint64_t prompt_hash = 0;
    std::size_t source_slot = 0;
    QwenUmaContinuation continuation;
    std::optional<MtpPrefixCheckpoint> mtp;
    std::vector<std::byte> last_logits;
    SamplingKeyType sampled_key{};
    std::uint32_t sampled_token = 0;
    bool has_anchor_logits = true;
    bool pinned = false;
    std::uint64_t non_kv_bytes = 0;
    std::uint64_t kv_page_bytes_all_layers = 0;
    const void *kv_allocator_id = nullptr;
    std::uint64_t accounted_bytes = 0;
    std::uint64_t frequency = 1;
    std::uint64_t last_access_tick = 0;
    std::uint64_t last_access_unix_ms = 0;
    std::uint64_t cold_backed_session_key = 0;
    double recovery_cost = 0.0;
    RopeScalingMode rope_scaling_mode = RopeScalingMode::off;
    double rope_yarn_factor = 1.0;
    std::uint64_t session_id_hash = 0;
    PrefixCheckpointKind kind = PrefixCheckpointKind::SessionAnchor;
    std::uint32_t waiting_leases = 0;
    std::uint32_t active_junction_leases = 0;
  };

  struct MatchResult {
    std::size_t entry_index = 0;
    std::size_t matched_tokens = 0;
    std::size_t preferred_slot = 0;
    bool exact_prompt = false;
    bool cross_slot_shared = false;
    std::uint64_t entry_id = 0;
    PrefixCheckpointKind kind = PrefixCheckpointKind::SessionAnchor;
  };

  struct ColdSessionEntry {
    std::uint64_t session_key = 0;
    std::string identity;
    std::vector<std::uint32_t> tokens;
    std::shared_ptr<const std::vector<std::uint32_t>> token_owner;
    std::size_t shared_token_count = 0;
    [[nodiscard]] std::span<const std::uint32_t> token_span() const noexcept {
      return token_owner
                 ? std::span<const std::uint32_t>(*token_owner).first(shared_token_count)
                 : std::span<const std::uint32_t>(tokens);
    }
    std::vector<std::uint64_t> page_hashes;
    std::uint64_t prompt_hash = 0;
    SamplingKeyType sampled_key{};
    std::uint32_t sampled_token = 0;
    bool has_anchor_logits = false;
    bool has_mtp = false;
    std::uint64_t last_access_tick = 0;
    std::uint64_t last_access_unix_ms = 0;
    RopeScalingMode rope_scaling_mode = RopeScalingMode::off;
    double rope_yarn_factor = 1.0;
    std::string compat_identity;
    std::uint64_t session_id_hash = 0;
    PrefixCheckpointKind kind = PrefixCheckpointKind::SessionAnchor;
    bool pinned = false;
  };

  struct ColdMatchResult {
    std::uint64_t session_key = 0;
    std::size_t matched_tokens = 0;
    bool exact_prompt = false;
    PrefixCheckpointKind kind = PrefixCheckpointKind::SessionAnchor;
    bool pinned = false;
  };

  struct ColdRestoreResult {
    bool restored = false;
    std::vector<std::uint32_t> tokens;
    std::vector<std::byte> last_logits;
    SamplingKeyType sampled_key{};
    std::uint32_t sampled_token = 0;
    bool has_anchor_logits = false;
    bool has_mtp = false;
    std::uint32_t mtp_tokens = 0;
    std::vector<std::byte> mtp_serialized;
    std::uint64_t session_id_hash = 0;
    PrefixCheckpointKind kind = PrefixCheckpointKind::SessionAnchor;
    bool pinned = false;
    bool sparse_backed = false;
    std::uint64_t promoted_entry_id = 0;
  };

  struct PreMatchedPrefix {
    std::vector<std::uint32_t> prompt_u32;
    std::vector<std::uint64_t> page_hashes;
    std::optional<MatchResult> hot_match;
    std::optional<ColdMatchResult> cold_match;
    std::uint64_t waiting_lease_entry_id = 0;
  };

  struct HitTelemetry {
    std::uint64_t shared_pinned_hits = 0;
    std::uint64_t session_anchor_hits = 0;
    std::uint64_t pre_gen_history_hits = 0;
    std::uint64_t post_decode_hits = 0;
    std::uint64_t nvme_cold_hits = 0;
    std::uint64_t nvme_cold_promotions = 0;
    std::uint64_t ancestor_evictions = 0;
    std::uint64_t pinned_demotions = 0;
  };

  struct IdleDemoteReport {
    std::uint64_t demoted_entries = 0;
    std::uint64_t dedup_dropped_entries = 0;
    std::uint64_t freed_uma_bytes = 0;
  };

  using SerializeMtpFn =
      std::function<std::vector<std::byte>(const MtpPrefixCheckpoint &)>;

  [[nodiscard]] static constexpr std::size_t
  compute_adaptive_max_unpinned_entries(std::uint64_t budget_bytes) noexcept {
    if (budget_bytes == 0ULL) {
      return 0U;
    }
    return std::clamp<std::size_t>(
        static_cast<std::size_t>(budget_bytes / (64ULL << 20)), 32U, 512U);
  }

  explicit SharedPrefixCache(std::uint64_t budget_bytes = 0)
      : budget_bytes_(budget_bytes), guaranteed_floor_bytes_(budget_bytes),
        max_unpinned_entries_(
            compute_adaptive_max_unpinned_entries(budget_bytes)) {}

  ~SharedPrefixCache() { stop_archive_worker(); }

  SharedPrefixCache(const SharedPrefixCache &) = delete;
  SharedPrefixCache &operator=(const SharedPrefixCache &) = delete;
  SharedPrefixCache(SharedPrefixCache &&) = delete;
  SharedPrefixCache &operator=(SharedPrefixCache &&) = delete;

  void set_elastic_headroom_provider(std::function<std::uint64_t()> fn,
                                     bool strict_cap = false) {
    elastic_headroom_fn_ = std::move(fn);
    strict_budget_cap_ = strict_cap;
    if (!explicit_max_unpinned_) {
      max_unpinned_entries_ =
          (!strict_budget_cap_ && elastic_headroom_fn_ && budget_bytes_ > 0ULL)
              ? std::max<std::size_t>(
                    compute_adaptive_max_unpinned_entries(budget_bytes_), 512U)
              : compute_adaptive_max_unpinned_entries(budget_bytes_);
    }
  }

  void set_budget_bytes(std::uint64_t budget_bytes) noexcept {
    budget_bytes_ = budget_bytes;
    guaranteed_floor_bytes_ = budget_bytes;
    if (!explicit_max_unpinned_) {
      max_unpinned_entries_ =
          (!strict_budget_cap_ && elastic_headroom_fn_ && budget_bytes_ > 0ULL)
              ? std::max<std::size_t>(
                    compute_adaptive_max_unpinned_entries(budget_bytes_), 512U)
              : compute_adaptive_max_unpinned_entries(budget_bytes_);
    }
  }

  // [MODEL:DeepSeek-V4.1-Flash] Dedicated <= 4-6 GiB SharedPinned sub-cap and
  // Soft-pressure spill of inactive SharedPinned anchors to L2 NvmeKvTier.
  void set_shared_pinned_max_bytes(std::uint64_t max_bytes) noexcept {
    shared_pinned_max_bytes_ = max_bytes;
  }

  [[nodiscard]] std::uint64_t shared_pinned_max_bytes() const noexcept {
    return shared_pinned_max_bytes_;
  }

  void set_spill_inactive_shared_pinned_on_soft_pressure(
      bool enable) noexcept {
    spill_inactive_shared_pinned_on_soft_pressure_ = enable;
  }

  [[nodiscard]] bool
  spill_inactive_shared_pinned_on_soft_pressure() const noexcept {
    return spill_inactive_shared_pinned_on_soft_pressure_;
  }

  [[nodiscard]] std::uint64_t guaranteed_floor_bytes() const noexcept {
    return guaranteed_floor_bytes_;
  }

  [[nodiscard]] bool strict_budget_cap() const noexcept {
    return strict_budget_cap_;
  }

  struct InFlightPrefillAnchor {
    std::uint64_t producer_id = 0;
    std::size_t slot = 0;
    std::string identity;
    std::shared_ptr<const std::vector<std::uint32_t>> token_owner;
    std::size_t current_offset = 0;
    std::size_t committed_offset = 0;
    bool has_in_flight_async = false;
  };

  struct InFlightPrefixMatch {
    std::uint64_t producer_id = 0;
    std::size_t producer_slot = 0;
    std::size_t shared_boundary = 0;
    bool requires_flush_at_current = false;
  };

  void register_inflight_producer(InFlightPrefillAnchor anchor) {
    if (!anchor.token_owner ||
        anchor.committed_offset >= anchor.token_owner->size()) {
      unregister_inflight_producer(anchor.producer_id);
      return;
    }
    auto it = std::find_if(
        inflight_producers_.begin(), inflight_producers_.end(),
        [&](const InFlightPrefillAnchor &p) {
          return p.producer_id == anchor.producer_id;
        });
    if (it != inflight_producers_.end()) {
      *it = std::move(anchor);
    } else {
      inflight_producers_.push_back(std::move(anchor));
    }
    has_inflight_producers_.store(!inflight_producers_.empty(),
                                  std::memory_order_release);
  }

  void update_inflight_producer(std::uint64_t producer_id,
                                std::size_t current_offset,
                                std::size_t committed_offset,
                                bool has_in_flight_async) noexcept {
    auto it = std::find_if(
        inflight_producers_.begin(), inflight_producers_.end(),
        [producer_id](const InFlightPrefillAnchor &p) {
          return p.producer_id == producer_id;
        });
    if (it == inflight_producers_.end()) {
      return;
    }
    if (!it->token_owner || committed_offset >= it->token_owner->size()) {
      inflight_producers_.erase(it);
      has_inflight_producers_.store(!inflight_producers_.empty(),
                                    std::memory_order_release);
      return;
    }
    it->current_offset = current_offset;
    it->committed_offset = committed_offset;
    it->has_in_flight_async = has_in_flight_async;
  }

  void unregister_inflight_producer(std::uint64_t producer_id) noexcept {
    if (producer_id == 0ULL || inflight_producers_.empty()) {
      return;
    }
    auto it = std::find_if(
        inflight_producers_.begin(), inflight_producers_.end(),
        [producer_id](const InFlightPrefillAnchor &p) {
          return p.producer_id == producer_id;
        });
    if (it != inflight_producers_.end()) {
      inflight_producers_.erase(it);
      has_inflight_producers_.store(!inflight_producers_.empty(),
                                    std::memory_order_release);
    }
  }

  [[nodiscard]] bool has_inflight_producers() const noexcept {
    return has_inflight_producers_.load(std::memory_order_acquire);
  }

  [[nodiscard]] std::size_t inflight_producer_count() const noexcept {
    return inflight_producers_.size();
  }

  // Matches a queued waiter against actively prefilling in-flight producers.
  // Enforces strict-prefix (boundary < waiter_tokens.size()) and contract
  // alignment (1024-tok for PositionCoupledV1, 64-tok otherwise) so the
  // waiter can always mount the producer's saved checkpoint without needing
  // anchor logits.
  [[nodiscard]] std::optional<InFlightPrefixMatch>
  find_inflight_prefix_match(std::string_view execution_identity,
                             std::span<const std::uint32_t> waiter_tokens,
                             std::size_t already_matched,
                             SamplingContract contract,
                             std::size_t min_gain_tokens = 1024U) const {
    if (budget_bytes_ == 0ULL || inflight_producers_.empty() ||
        waiter_tokens.size() < 2U) {
      return std::nullopt;
    }
    const std::size_t align =
        (contract == SamplingContract::PositionCoupledV1) ? 1024U : 64U;
    const std::size_t min_target =
        already_matched + std::max<std::size_t>(min_gain_tokens, align);
    if (waiter_tokens.size() <= min_target) {
      return std::nullopt;
    }
    std::optional<InFlightPrefixMatch> best;
    std::size_t best_producer_offset = 0U;
    for (const auto &p : inflight_producers_) {
      if (!p.token_owner || p.identity != execution_identity) {
        continue;
      }
      const auto p_tokens = std::span<const std::uint32_t>(*p.token_owner);
      if (p_tokens.size() < min_target || p_tokens[0] != waiter_tokens[0] ||
          p_tokens[min_target - 1U] != waiter_tokens[min_target - 1U]) {
        continue;
      }
      const std::size_t lcp =
          prefix_detail::longest_common_prefix(p_tokens, waiter_tokens);
      const std::size_t max_strict =
          std::min<std::size_t>(lcp, waiter_tokens.size() - 1U);
      const std::size_t boundary = (max_strict / align) * align;
      if (boundary < min_target || boundary > p_tokens.size() ||
          !prefill_checkpoint_compatible(boundary, waiter_tokens.size(),
                                         contract)) {
        continue;
      }
      bool requires_flush = false;
      if (boundary > p.current_offset) {
        requires_flush = false;
      } else if (boundary == p.current_offset && p.has_in_flight_async &&
                 boundary > p.committed_offset) {
        requires_flush = true;
      } else {
        continue;
      }
      if (!best.has_value() || boundary > best->shared_boundary ||
          (boundary == best->shared_boundary &&
           p.current_offset > best_producer_offset)) {
        best = InFlightPrefixMatch{
            .producer_id = p.producer_id,
            .producer_slot = p.slot,
            .shared_boundary = boundary,
            .requires_flush_at_current = requires_flush,
        };
        best_producer_offset = p.current_offset;
      }
    }
    if (!best.has_value()) {
      return std::nullopt;
    }
    if (const auto existing_hot =
            find_best(execution_identity, waiter_tokens, contract);
        existing_hot.has_value() &&
        existing_hot->matched_tokens >= best->shared_boundary) {
      return std::nullopt;
    }
    return best;
  }

  void set_dense_budget_pages(std::size_t pages) noexcept {
    dense_budget_pages_ = pages;
  }

  [[nodiscard]] std::uint64_t elastic_ceiling_bytes() const noexcept {
    if (budget_bytes_ == 0ULL || strict_budget_cap_ || !elastic_headroom_fn_) {
      return budget_bytes_;
    }
    std::uint64_t extra = 0ULL;
    try {
      extra = elastic_headroom_fn_();
    } catch (...) {
      extra = 0ULL;
    }
    return (extra > std::numeric_limits<std::uint64_t>::max() - budget_bytes_)
               ? std::numeric_limits<std::uint64_t>::max()
               : (budget_bytes_ + extra);
  }

  void attach_nvme_tier(NvmeKvTier *tier,
                        SerializeMtpFn serialize_mtp = {},
                        std::string nvme_compat_identity = {},
                        bool online_mirror_shared_pinned = true) noexcept {
    nvme_tier_ = tier;
    serialize_mtp_fn_ = std::move(serialize_mtp);
    nvme_compat_identity_ = std::move(nvme_compat_identity);
    online_mirror_shared_pinned_ = online_mirror_shared_pinned;
  }

  void set_nvme_compat_identity(std::string compat_identity) {
    nvme_compat_identity_ = std::move(compat_identity);
  }

  [[nodiscard]] std::string_view nvme_compat_identity() const noexcept {
    return nvme_compat_identity_;
  }

  // Startup metadata-only load of persisted NVMe prefix checkpoints into the
  // Radix tree (0 B UMA, 0 B payload read until first matching request).
  std::size_t
  import_persisted_cold_index(std::string_view expected_compat_identity,
                              std::string_view runtime_execution_identity = {}) {
    if (!nvme_tier_active()) {
      return 0U;
    }
    if (!expected_compat_identity.empty() && nvme_compat_identity_.empty()) {
      nvme_compat_identity_ = std::string(expected_compat_identity);
    }
    auto metas = nvme_tier_->load_persisted_index(expected_compat_identity);
    std::size_t imported = 0U;
    for (auto &meta : metas) {
      if (meta.prompt_tokens.empty()) {
        continue;
      }
      if (cold_index_by_key_.contains(meta.content_key)) {
        continue;
      }
      ColdSessionEntry entry;
      entry.session_key = meta.content_key;
      entry.identity = runtime_execution_identity.empty()
                           ? meta.compat_identity
                           : std::string(runtime_execution_identity);
      entry.compat_identity = std::move(meta.compat_identity);
      entry.tokens = std::move(meta.prompt_tokens);
      entry.page_hashes = prefix_detail::compute_page_hashes(entry.tokens);
      entry.prompt_hash = prefix_detail::fnv1a_tokens(entry.tokens);
      deserialize_sampling_key(meta.user_metadata, entry.sampled_key);
      entry.sampled_token = meta.sampled_token;
      entry.has_anchor_logits = meta.has_anchor_logits;
      entry.has_mtp = meta.has_mtp;
      entry.last_access_tick = ++clock_tick_;
      entry.last_access_unix_ms =
          meta.last_access_unix_ms > 0ULL
              ? meta.last_access_unix_ms
              : prefix_detail::prefix_unix_now_ms();
      entry.rope_scaling_mode = meta.rope_scaling_mode;
      entry.rope_yarn_factor = meta.rope_yarn_factor;
      entry.session_id_hash = meta.session_id_hash;
      entry.kind = decode_checkpoint_kind(meta.checkpoint_kind);
      entry.pinned = meta.pinned;

      const std::size_t idx = cold_sessions_.size();
      cold_index_by_key_[entry.session_key] = idx;
      radix_insert_cold(entry.session_key, entry.page_hashes);
      cold_sessions_.push_back(std::move(entry));
      ++imported;
    }
    return imported;
  }

  void detach_nvme_tier() noexcept {
    flush_cold_writes();
    stop_archive_worker();
    nvme_tier_ = nullptr;
    serialize_mtp_fn_ = {};
    nvme_compat_identity_.clear();
    for (const auto &c : cold_sessions_) {
      radix_erase_cold(c.session_key, c.page_hashes);
    }
    cold_sessions_.clear();
    cold_index_by_key_.clear();
  }

  [[nodiscard]] bool nvme_tier_active() const noexcept {
    return nvme_tier_ != nullptr && nvme_tier_->ready();
  }

  [[nodiscard]] bool enabled() const noexcept {
    return budget_bytes_ > 0 || nvme_tier_active();
  }
  [[nodiscard]] std::uint64_t budget_bytes() const noexcept {
    return budget_bytes_;
  }
  [[nodiscard]] std::size_t size() const noexcept { return entries_.size(); }
  [[nodiscard]] std::size_t cold_size() const noexcept {
    return cold_sessions_.size();
  }
  [[nodiscard]] std::uint64_t cold_session_restores_total() const noexcept {
    return cold_session_restores_total_;
  }
  [[nodiscard]] bool empty() const noexcept {
    return entries_.empty() && cold_sessions_.empty();
  }

  [[nodiscard]] const HitTelemetry &hit_telemetry() const noexcept {
    return hit_telemetry_;
  }

  [[nodiscard]] SessionStateTable &session_states() noexcept {
    return session_states_;
  }
  [[nodiscard]] const SessionStateTable &session_states() const noexcept {
    return session_states_;
  }

  // Computes dynamic LCP(last_prompt, prompt) for `session_id_hash` and returns
  // a SessionAnchor offset when `matched_tokens + 512 < lcp < history_len`.
  [[nodiscard]] std::optional<std::uint32_t>
  compute_dynamic_lcp_anchor(std::uint64_t session_id_hash,
                             std::span<const std::uint32_t> prompt,
                             std::size_t matched_tokens,
                             std::size_t history_len) {
    const std::size_t lcp =
        session_states_.observe_and_lcp(session_id_hash, prompt);
    if (lcp > matched_tokens + 512U && lcp < history_len) {
      return static_cast<std::uint32_t>(lcp);
    }
    return std::nullopt;
  }

  static constexpr std::size_t kGlobalRecentPromptRingCap = 16U;
  static constexpr std::size_t kGlobalRecentPromptMaxPages = 512U; // 32K tokens

  // Session-independent global page-hash LCP detector across recent prompts.
  // Finds the longest common page-aligned prefix (>= min_tokens, with 64 tokens
  // per KV page) shared with ANY recent prompt in the ring buffer, then records
  // `page_hashes` (up to the first 512 pages = 32K tokens) in the ring buffer.
  [[nodiscard]] std::size_t
  compute_global_prefix_anchor(std::span<const std::uint64_t> page_hashes,
                               std::size_t min_tokens = 1024U) {
    const std::size_t min_pages = (min_tokens + 63U) / 64U;
    const std::size_t capped_len =
        std::min<std::size_t>(page_hashes.size(), kGlobalRecentPromptMaxPages);
    if (capped_len < min_pages || min_pages == 0U) {
      return 0U;
    }
    const auto prefix_pages = page_hashes.first(capped_len);
    std::size_t best_lcp_pages = 0U;
    bool exact_present = false;
    for (std::size_t i = 0U; i < global_recent_prompt_count_; ++i) {
      const auto &cand = global_recent_prompts_[i].page_hashes;
      const std::size_t lim = std::min<std::size_t>(cand.size(), capped_len);
      std::size_t lcp = 0U;
      while (lcp < lim && cand[lcp] == prefix_pages[lcp]) {
        ++lcp;
      }
      if (lcp > best_lcp_pages) {
        best_lcp_pages = lcp;
      }
      if (lcp == capped_len && cand.size() == capped_len) {
        exact_present = true;
      }
    }
    if (!exact_present) {
      auto &dst = global_recent_prompts_[global_recent_prompt_cursor_];
      dst.page_hashes.assign(prefix_pages.begin(), prefix_pages.end());
      global_recent_prompt_cursor_ =
          (global_recent_prompt_cursor_ + 1U) % kGlobalRecentPromptRingCap;
      if (global_recent_prompt_count_ < kGlobalRecentPromptRingCap) {
        ++global_recent_prompt_count_;
      }
    }
    return (best_lcp_pages >= min_pages) ? (best_lcp_pages * 64U) : 0U;
  }

  [[nodiscard]] bool
  has_shared_pinned_covering(std::string_view execution_identity,
                             std::span<const std::uint32_t> prompt,
                             std::span<const std::uint64_t> page_hashes,
                             std::size_t anchor_tok) const noexcept {
    if (anchor_tok == 0U || anchor_tok > prompt.size()) {
      return false;
    }
    const std::size_t min_pages = anchor_tok / 64U;
    for (const auto &e : entries_) {
      if (!e.pinned || e.identity != execution_identity ||
          e.token_span().size() < anchor_tok || e.token_span().size() > prompt.size()) {
        continue;
      }
      if (e.page_hashes.size() >= min_pages &&
          page_hashes.size() >= min_pages &&
          !std::equal(e.page_hashes.begin(),
                      e.page_hashes.begin() + std::ptrdiff_t(min_pages),
                      page_hashes.begin())) {
        continue;
      }
      if (std::ranges::equal(e.token_span(), prompt.first(e.token_span().size()))) {
        return true;
      }
    }
    for (const auto &c : cold_sessions_) {
      const auto tokens = c.token_span();
      if (!c.pinned || !cold_identity_matches(c, execution_identity) ||
          tokens.size() < anchor_tok || tokens.size() > prompt.size()) {
        continue;
      }
      if (c.page_hashes.size() >= min_pages &&
          page_hashes.size() >= min_pages &&
          !std::equal(c.page_hashes.begin(),
                      c.page_hashes.begin() + std::ptrdiff_t(min_pages),
                      page_hashes.begin())) {
        continue;
      }
      if (std::equal(tokens.begin(), tokens.end(), prompt.begin())) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] std::uint64_t cached_bytes() const noexcept {
    return total_non_kv_bytes_ + total_unique_kv_bytes_;
  }

  [[nodiscard]] std::uint64_t cached_non_kv_bytes() const noexcept {
    return total_non_kv_bytes_;
  }

  [[nodiscard]] std::uint64_t cached_kv_bytes() const noexcept {
    return total_unique_kv_bytes_;
  }

  [[nodiscard]] std::pair<std::uint64_t, std::uint64_t>
  split_pinned_and_warm_bytes() const {
    const std::uint64_t total = cached_bytes();
    if (total == 0ULL || pinned_count() == 0ULL) {
      return {0ULL, total};
    }
    const std::uint64_t pinned_b = std::min(total, pinned_resident_bytes());
    return {pinned_b, total - pinned_b};
  }

  [[nodiscard]] std::size_t unique_retained_kv_pages() const noexcept {
    return retained_kv_pages_.size();
  }

  [[nodiscard]] std::uint64_t pinned_count() const noexcept {
    std::uint64_t count = 0;
    for (const auto &e : entries_)
      if (e.pinned)
        ++count;
    return count;
  }

  [[nodiscard]] std::size_t unpinned_count() const noexcept {
    std::size_t count = 0;
    for (const auto &e : entries_)
      if (!e.pinned)
        ++count;
    return count;
  }

  void set_max_unpinned_entries(std::size_t cap) noexcept {
    max_unpinned_entries_ = cap;
    explicit_max_unpinned_ = true;
  }

  [[nodiscard]] std::size_t max_unpinned_entries() const noexcept {
    return max_unpinned_entries_;
  }

  [[nodiscard]] std::uint64_t last_inserted_id() const noexcept {
    return last_inserted_id_;
  }

  [[nodiscard]] std::optional<std::size_t>
  find_entry_index_by_id(std::uint64_t entry_id) const noexcept {
    const auto it = entry_index_by_id_.find(entry_id);
    if (it == entry_index_by_id_.end() || it->second >= entries_.size()) {
      return std::nullopt;
    }
    return it->second;
  }

  // Queue-phase eviction protection (Module E.3): increments waiting_leases so
  // the matched prefix entry cannot be evicted while the request is queued.
  bool acquire_waiting_lease(std::uint64_t entry_id) noexcept {
    if (entry_id == 0ULL) {
      return false;
    }
    const auto it = entry_index_by_id_.find(entry_id);
    if (it == entry_index_by_id_.end() || it->second >= entries_.size()) {
      return false;
    }
    ++entries_[it->second].waiting_leases;
    return true;
  }

  bool release_waiting_lease(std::uint64_t entry_id) noexcept {
    if (entry_id == 0ULL) {
      return false;
    }
    const auto it = entry_index_by_id_.find(entry_id);
    if (it == entry_index_by_id_.end() || it->second >= entries_.size()) {
      return false;
    }
    auto &leases = entries_[it->second].waiting_leases;
    if (leases > 0U) {
      --leases;
    }
    return true;
  }

  [[nodiscard]] static bool entry_is_leased(const Entry &e) noexcept {
    return e.waiting_leases > 0U || e.active_junction_leases > 0U;
  }

  bool acquire_active_junction_lease(std::uint64_t entry_id) noexcept {
    if (entry_id == 0ULL || !prefix_detail::q4_s10_junction_pin_enabled()) {
      return false;
    }
    const auto it = entry_index_by_id_.find(entry_id);
    if (it == entry_index_by_id_.end() || it->second >= entries_.size()) {
      return false;
    }
    ++entries_[it->second].active_junction_leases;
    return true;
  }

  bool release_active_junction_lease(std::uint64_t entry_id) noexcept {
    if (entry_id == 0ULL) {
      return false;
    }
    const auto it = entry_index_by_id_.find(entry_id);
    if (it == entry_index_by_id_.end() || it->second >= entries_.size()) {
      return false;
    }
    auto &leases = entries_[it->second].active_junction_leases;
    if (leases > 0U) {
      --leases;
    }
    return true;
  }

  [[nodiscard]] std::uint32_t
  active_junction_lease_count(std::uint64_t entry_id) const noexcept {
    if (entry_id == 0ULL) {
      return 0U;
    }
    const auto it = entry_index_by_id_.find(entry_id);
    if (it == entry_index_by_id_.end() || it->second >= entries_.size()) {
      return 0U;
    }
    return entries_[it->second].active_junction_leases;
  }

  // ninfer 3b76b98c recovery cost: linear MLP/GDN O(L) + quadratic attention O(L^2).
  [[nodiscard]] static double
  compute_recovery_cost(std::size_t token_len) noexcept {
    const double l = double(token_len);
    return l + (l * l) / 4096.0;
  }

  // KVSET online Mattson reuse locality in [0, 1].
  [[nodiscard]] double mrc_reuse_locality() const noexcept {
    if (mrc_total_lookups_ == 0)
      return 0.5;
    const std::uint64_t near_hits =
        mrc_hist_[0] + mrc_hist_[1] + mrc_hist_[2]; // stack depth <= 64
    return std::clamp(double(near_hits) / double(mrc_total_lookups_), 0.0, 1.0);
  }

  [[nodiscard]] std::uint64_t
  effective_budget_bytes(std::uint32_t free_pages = 0,
                         std::uint32_t physical_pages = 0) const noexcept {
    const std::uint64_t ceiling = elastic_ceiling_bytes();
    if (ceiling == 0ULL || physical_pages == 0U)
      return ceiling;
    const std::uint32_t low_watermark = std::min<std::uint32_t>(
        16U, std::max<std::uint32_t>(1U, physical_pages / 16U));
    if (free_pages >= low_watermark)
      return ceiling;
    const double locality = mrc_reuse_locality();
    const double pressure_scale = 0.70 + 0.25 * locality;
    const std::uint64_t base_under_pressure =
        std::min(ceiling, std::max(budget_bytes_, cached_bytes()));
    return std::uint64_t(double(base_under_pressure) * pressure_scale);
  }

  // O(L/64) Radix lookup using precomputed 64-token cumulative page hashes.
  [[nodiscard]] std::optional<MatchResult>
  find_best_prehashed(std::string_view execution_identity,
                      std::span<const std::uint32_t> prompt,
                      std::span<const std::uint64_t> prompt_page_hashes,
                      SamplingContract contract,
                      bool prefer_mtp = false) const {
    if (budget_bytes_ == 0 || entries_.empty() || prompt.empty())
      return std::nullopt;

    std::vector<const RadixNode *> path;
    path.reserve(prompt_page_hashes.size() + 1U);
    const RadixNode *node = &radix_root_;
    path.push_back(node);
    for (std::uint64_t h : prompt_page_hashes) {
      const auto it = node->children.find(h);
      if (it == node->children.end()) {
        break;
      }
      node = it->second.get();
      path.push_back(node);
    }

    std::size_t best_any_idx = entries_.size();
    std::size_t best_any_len = 0;
    std::size_t best_mtp_idx = entries_.size();
    std::size_t best_mtp_len = 0;

    for (std::size_t depth = path.size(); depth-- > 0;) {
      const std::size_t max_len_at_depth = (depth + 1U) * 64U - 1U;
      const bool any_satisfied =
          (best_any_idx != entries_.size() && max_len_at_depth < best_any_len);
      const bool mtp_satisfied =
          !prefer_mtp ||
          (best_mtp_idx != entries_.size() && max_len_at_depth < best_mtp_len);
      if (any_satisfied && mtp_satisfied) {
        break;
      }
      for (std::uint64_t entry_id : path[depth]->hot_ids) {
        const auto idx_it = entry_index_by_id_.find(entry_id);
        if (idx_it == entry_index_by_id_.end()) {
          continue;
        }
        const std::size_t i = idx_it->second;
        const auto &e = entries_[i];
        const std::size_t len = e.token_span().size();
        if (len > prompt.size() || e.identity != execution_identity)
          continue;
        if (entry_has_unrecoverable_kv_hole(e))
          continue;
        if (dense_budget_pages_ > 0U && !e.continuation.dense_history &&
            ((std::size_t(e.continuation.position) + 63U) / 64U) <=
                dense_budget_pages_)
          continue;
        if (len == prompt.size() && !e.has_anchor_logits)
          continue;
        if (!prefill_checkpoint_compatible(len, prompt.size(), contract))
          continue;
        const bool has_mtp = e.mtp.has_value();
        if (prefer_mtp && !has_mtp && best_mtp_idx != entries_.size())
          continue;
        const std::size_t cur_best_idx =
            (prefer_mtp && has_mtp) ? best_mtp_idx : best_any_idx;
        const std::size_t cur_best_len =
            (prefer_mtp && has_mtp) ? best_mtp_len : best_any_len;
        if (cur_best_idx != entries_.size() && len < cur_best_len)
          continue;
        if (!std::ranges::equal(e.token_span(), prompt.first(len)))
          continue;
        if (best_any_idx == entries_.size() || len > best_any_len ||
            (len == best_any_len &&
             e.last_access_tick >= entries_[best_any_idx].last_access_tick)) {
          best_any_idx = i;
          best_any_len = len;
        }
        if (has_mtp &&
            (best_mtp_idx == entries_.size() || len > best_mtp_len ||
             (len == best_mtp_len &&
              e.last_access_tick >= entries_[best_mtp_idx].last_access_tick))) {
          best_mtp_idx = i;
          best_mtp_len = len;
        }
      }
    }

    const std::size_t chosen_idx =
        (prefer_mtp && best_mtp_idx != entries_.size()) ? best_mtp_idx
                                                        : best_any_idx;
    if (chosen_idx == entries_.size())
      return std::nullopt;
    const std::size_t chosen_len =
        (prefer_mtp && best_mtp_idx != entries_.size()) ? best_mtp_len
                                                        : best_any_len;
    return MatchResult{
        .entry_index = chosen_idx,
        .matched_tokens = chosen_len,
        .preferred_slot = entries_[chosen_idx].source_slot,
        .exact_prompt = (chosen_len == prompt.size()),
        .cross_slot_shared = false,
        .entry_id = entries_[chosen_idx].id,
        .kind = entries_[chosen_idx].kind,
    };
  }

  [[nodiscard]] std::optional<MatchResult>
  find_best(std::string_view execution_identity,
            std::span<const std::uint32_t> prompt, SamplingContract contract,
            bool prefer_mtp = false) const {
    if (budget_bytes_ == 0 || entries_.empty() || prompt.empty())
      return std::nullopt;
    const auto prompt_page_hashes = prefix_detail::compute_page_hashes(prompt);
    return find_best_prehashed(execution_identity, prompt, prompt_page_hashes,
                               contract, prefer_mtp);
  }

  // O(L/64) Radix cold lookup using precomputed 64-token page hashes.
  [[nodiscard]] std::optional<ColdMatchResult>
  find_best_cold_prehashed(std::string_view execution_identity,
                           std::span<const std::uint32_t> prompt,
                           std::span<const std::uint64_t> prompt_page_hashes,
                           SamplingContract contract,
                           bool prefer_mtp = false) const {
    if (!nvme_tier_active() || cold_sessions_.empty() || prompt.empty()) {
      return std::nullopt;
    }

    std::vector<const RadixNode *> path;
    path.reserve(prompt_page_hashes.size() + 1U);
    const RadixNode *node = &radix_root_;
    path.push_back(node);
    for (std::uint64_t h : prompt_page_hashes) {
      const auto it = node->children.find(h);
      if (it == node->children.end()) {
        break;
      }
      node = it->second.get();
      path.push_back(node);
    }

    std::size_t best_any_idx = cold_sessions_.size();
    std::size_t best_any_len = 0;
    std::size_t best_mtp_idx = cold_sessions_.size();
    std::size_t best_mtp_len = 0;

    for (std::size_t depth = path.size(); depth-- > 0;) {
      const std::size_t max_len_at_depth = (depth + 1U) * 64U - 1U;
      const bool any_satisfied =
          (best_any_idx != cold_sessions_.size() &&
           max_len_at_depth < best_any_len);
      const bool mtp_satisfied =
          !prefer_mtp || (best_mtp_idx != cold_sessions_.size() &&
                          max_len_at_depth < best_mtp_len);
      if (any_satisfied && mtp_satisfied) {
        break;
      }
      for (std::uint64_t skey : path[depth]->cold_keys) {
        const auto idx_it = cold_index_by_key_.find(skey);
        if (idx_it == cold_index_by_key_.end()) {
          continue;
        }
        const std::size_t i = idx_it->second;
        const auto &c = cold_sessions_[i];
        const auto tokens = c.token_span();
        const std::size_t len = tokens.size();
        if (len > prompt.size() || !cold_identity_matches(c, execution_identity)) {
          continue;
        }
        if (len == prompt.size() && !c.has_anchor_logits) {
          continue;
        }
        if (!prefill_checkpoint_compatible(len, prompt.size(), contract)) {
          continue;
        }
        if (is_cold_write_in_flight(c.session_key) ||
            !nvme_tier_->has_session(c.session_key, c.rope_scaling_mode,
                                     c.rope_yarn_factor)) {
          continue;
        }
        if (prefer_mtp && !c.has_mtp && best_mtp_idx != cold_sessions_.size()) {
          continue;
        }
        const std::size_t cur_best_idx =
            (prefer_mtp && c.has_mtp) ? best_mtp_idx : best_any_idx;
        const std::size_t cur_best_len =
            (prefer_mtp && c.has_mtp) ? best_mtp_len : best_any_len;
        if (cur_best_idx != cold_sessions_.size() && len < cur_best_len) {
          continue;
        }
        if (!std::equal(tokens.begin(), tokens.end(), prompt.begin())) {
          continue;
        }
        if (best_any_idx == cold_sessions_.size() || len > best_any_len ||
            (len == best_any_len &&
             c.last_access_tick >=
                 cold_sessions_[best_any_idx].last_access_tick)) {
          best_any_idx = i;
          best_any_len = len;
        }
        if (c.has_mtp &&
            (best_mtp_idx == cold_sessions_.size() || len > best_mtp_len ||
             (len == best_mtp_len &&
              c.last_access_tick >=
                  cold_sessions_[best_mtp_idx].last_access_tick))) {
          best_mtp_idx = i;
          best_mtp_len = len;
        }
      }
    }

    const std::size_t chosen_idx =
        (prefer_mtp && best_mtp_idx != cold_sessions_.size()) ? best_mtp_idx
                                                              : best_any_idx;
    if (chosen_idx == cold_sessions_.size()) {
      return std::nullopt;
    }
    const std::size_t chosen_len =
        (prefer_mtp && best_mtp_idx != cold_sessions_.size()) ? best_mtp_len
                                                              : best_any_len;
    const auto &chosen = cold_sessions_[chosen_idx];
    return ColdMatchResult{
        .session_key = chosen.session_key,
        .matched_tokens = chosen_len,
        .exact_prompt = (chosen_len == prompt.size()),
        .kind = chosen.kind,
        .pinned = chosen.pinned,
    };
  }

  [[nodiscard]] std::optional<ColdMatchResult>
  find_best_cold(std::string_view execution_identity,
                 std::span<const std::uint32_t> prompt,
                 SamplingContract contract, bool prefer_mtp = false) {
    if (!nvme_tier_active() || cold_sessions_.empty() || prompt.empty()) {
      return std::nullopt;
    }
    const auto prompt_page_hashes = prefix_detail::compute_page_hashes(prompt);
    return find_best_cold_prehashed(execution_identity, prompt,
                                    prompt_page_hashes, contract, prefer_mtp);
  }

  [[nodiscard]] static PreMatchedPrefix
  prepare_match(std::span<const std::int32_t> prompt_i32) {
    PreMatchedPrefix out;
    out.prompt_u32.assign(prompt_i32.begin(), prompt_i32.end());
    out.page_hashes = prefix_detail::compute_page_hashes(out.prompt_u32);
    return out;
  }

  [[nodiscard]] static PreMatchedPrefix
  prepare_match_u32(std::span<const std::uint32_t> prompt_u32) {
    PreMatchedPrefix out;
    out.prompt_u32.assign(prompt_u32.begin(), prompt_u32.end());
    out.page_hashes = prefix_detail::compute_page_hashes(out.prompt_u32);
    return out;
  }

  [[nodiscard]] PreMatchedPrefix
  pre_match(std::string_view execution_identity, PreMatchedPrefix out,
            SamplingContract contract, bool prefer_mtp = false,
            bool include_cold = true, bool take_waiting_lease = false) {
    out.hot_match = find_best_prehashed(execution_identity, out.prompt_u32,
                                        out.page_hashes, contract, prefer_mtp);
    if (include_cold && nvme_tier_active()) {
      out.cold_match = find_best_cold_prehashed(
          execution_identity, out.prompt_u32, out.page_hashes, contract,
          prefer_mtp);
    }
    if (take_waiting_lease && out.hot_match.has_value() &&
        (!out.cold_match.has_value() ||
         out.hot_match->matched_tokens >= out.cold_match->matched_tokens)) {
      if (acquire_waiting_lease(out.hot_match->entry_id)) {
        out.waiting_lease_entry_id = out.hot_match->entry_id;
      }
    }
    return out;
  }

  // Drains any completed background cold archives back on the engine owner
  // thread, releasing their held QwenUmaContinuation / MtpPrefixCheckpoint leases.
  void drain_completed_archives(prefix_detail::PayloadLock *cache_lock = nullptr) noexcept {
    std::vector<CompletedArchive> done;
    {
      std::scoped_lock lock(archive_mutex_);
      if (completed_archives_.empty()) {
        return;
      }
      done.swap(completed_archives_);
    }
    prefix_detail::PayloadLock::Unlocked unlocked(cache_lock, "archive_release");
    // Destroy the archive payloads before Unlocked reacquires metadata.
    auto released = std::move(done);
    for (auto &item : released) {
      if (item.src_prog != nullptr) {
        if (!item.mirror_retained_kv_pages.empty()) {
          if (auto *pool = item.src_prog->kv_page_pool(); pool != nullptr) {
            for (std::uint32_t phys : item.mirror_retained_kv_pages) {
              try {
                pool->release_page(phys);
              } catch (...) {
              }
            }
          }
          item.mirror_retained_kv_pages.clear();
        }
        if (item.continuation.owner_id != 0ULL) {
          try {
            item.src_prog->release_uma(item.continuation);
          } catch (...) {
          }
        }
      }
      item.mtp.reset();
    }
  }

  void flush_cold_writes() noexcept {
    {
      std::unique_lock lock(archive_mutex_);
      archive_idle_cv_.wait(lock, [this]() {
        return archive_queue_.empty() && archive_in_flight_ == 0U;
      });
    }
    drain_completed_archives();
    for (auto &[key, fut] : pending_cold_writes_) {
      (void)key;
      if (fut.valid()) {
        try {
          (void)fut.get();
        } catch (...) {
        }
      }
    }
    pending_cold_writes_.clear();
  }

  template <class SlotProgramFn>
  ColdRestoreResult restore_cold_into_slot(std::uint64_t session_key,
                                           std::size_t dst_slot,
                                           SlotProgramFn &&program_at,
                                           bool promote_pinned_to_uma = true,
                                           prefix_detail::PayloadLock *cache_lock = nullptr) {
    drain_completed_archives(cache_lock);
    ColdRestoreResult out{};
    if (!nvme_tier_active()) {
      return out;
    }
    if (is_cold_write_in_flight(session_key)) {
      flush_cold_writes();
    }
    const auto idx_it = cold_index_by_key_.find(session_key);
    if (idx_it == cold_index_by_key_.end() ||
        idx_it->second >= cold_sessions_.size()) {
      return out;
    }
    const std::size_t cold_idx = idx_it->second;
    const auto &meta_ref = cold_sessions_[cold_idx];
    if (auto pit = pending_cold_writes_.find(session_key);
        pit != pending_cold_writes_.end()) {
      bool write_ok = false;
      if (pit->second.valid()) {
        try {
          write_ok = pit->second.get();
        } catch (...) {
          write_ok = false;
        }
      }
      pending_cold_writes_.erase(pit);
      if (!write_ok) {
        erase_cold_session_at(cold_idx);
        return out;
      }
    }

    const auto expected_rope_mode = meta_ref.rope_scaling_mode;
    const double expected_yarn_factor = meta_ref.rope_yarn_factor;
    QwenForward &dst_prog = program_at(dst_slot);
    const auto &dst_rope = dst_prog.effective_rope_scaling();
    if (dst_rope.mode != expected_rope_mode ||
        std::abs(dst_rope.effective_factor - expected_yarn_factor) > 1e-6) {
      return out;
    }

    // [MODEL:Qwen4-35B-A3B] Stage 7A (WI-S3): Fast sparse demand-paged restore
    // for layer-major v3 `.kvsc` files >= QwenForward::sparse_nvme_min_pages().
    const std::uint64_t approx_cold_pages =
        (meta_ref.token_span().size() + 63ULL) / 64ULL;
    if (dst_prog.supports_sparse_nvme_restore() &&
        approx_cold_pages >= QwenForward::sparse_nvme_min_pages()) {
      auto sparse_opt = [&] {
        prefix_detail::PayloadLock::Unlocked unlocked(cache_lock,
                                                      "cold_sparse_meta");
        return nvme_tier_->read_session_sparse_metadata(
            session_key, expected_rope_mode, expected_yarn_factor);
      }();
      const auto re_idx_it = cold_index_by_key_.find(session_key);
      if (sparse_opt.has_value() && sparse_opt->kv_reader &&
          sparse_opt->kv_page_count >= QwenForward::sparse_nvme_min_pages() &&
          re_idx_it != cold_index_by_key_.end() &&
          re_idx_it->second < cold_sessions_.size()) {
        auto &sdata = *sparse_opt;
        const std::size_t s_cold_idx = re_idx_it->second;
        const auto &sit = cold_sessions_[s_cold_idx];
        const bool s_id_ok =
            (sdata.execution_identity == sit.identity) ||
            (!sit.compat_identity.empty() &&
             sdata.execution_identity == sit.compat_identity) ||
            (!nvme_compat_identity_.empty() &&
             sdata.execution_identity == nvme_compat_identity_);
        const std::uint32_t s_logical_pos =
            sdata.logical_rope_tokens ? sdata.logical_rope_tokens
                                      : sdata.position;
        const std::uint32_t s_active_tok =
            sdata.active_kv_tokens ? sdata.active_kv_tokens : s_logical_pos;
        const bool s_resolved_dense =
            dense_archive_history(sdata.user_metadata)
                .value_or(!dst_prog.kv_accel_resolution().p1_actkv_enabled);
        if (s_id_ok &&
            std::ranges::equal(sdata.prompt_tokens, sit.token_span()) &&
            sdata.rope_scaling_mode == sit.rope_scaling_mode &&
            std::abs(sdata.rope_yarn_factor - sit.rope_yarn_factor) <= 1e-6 &&
            s_resolved_dense && s_active_tok == s_logical_pos) {
          if (auto *pool = dst_prog.kv_page_pool(); pool != nullptr) {
            while (pool->free_pages() < sdata.kv_page_count) {
              if (!evict_for_page_pressure(dst_slot, program_at)) {
                break;
              }
            }
          }
          bool sparse_ok = false;
          try {
            prefix_detail::PayloadLock::Unlocked unlocked(
                cache_lock, "cold_sparse_restore",
                sdata.gdn_uma_slab_span().size_bytes());
            dst_prog.restore_from_sparse_cold_session(
                s_logical_pos, sdata.kv_page_count, sdata.kv_layer_count,
                sdata.kv_page_layer_bytes, std::move(sdata.kv_reader),
                sdata.gdn_uma_slab_span(), sdata.kv_page_rope_positions);
            sparse_ok = true;
          } catch (...) {
            sparse_ok = false;
          }
          if (sparse_ok) {
            auto &entry_mut = cold_sessions_[s_cold_idx];
            entry_mut.last_access_tick = ++clock_tick_;
            entry_mut.last_access_unix_ms = prefix_detail::prefix_unix_now_ms();
            ++cold_session_restores_total_;
            ++hit_telemetry_.nvme_cold_hits;
            out.restored = true;
            out.tokens = std::move(sdata.prompt_tokens);
            out.last_logits = std::move(sdata.anchor_logits);
            out.sampled_key = entry_mut.sampled_key;
            out.sampled_token = sdata.sampled_token;
            out.has_anchor_logits =
                sdata.has_anchor_logits && entry_mut.has_anchor_logits;
            out.has_mtp = entry_mut.has_mtp && !sdata.mtp_kv_blob.empty();
            out.mtp_tokens = sdata.mtp_tokens;
            out.mtp_serialized = std::move(sdata.mtp_kv_blob);
            out.session_id_hash = entry_mut.session_id_hash;
            out.kind = entry_mut.kind;
            out.pinned = false;
            out.sparse_backed = true;
            if (out.kind == PrefixCheckpointKind::SharedPinned) {
              out.kind = PrefixCheckpointKind::SessionAnchor;
            }
            return out;
          }
        }
      }
    }

    auto data_opt = [&] {
      prefix_detail::PayloadLock::Unlocked unlocked(cache_lock, "cold_read");
      return nvme_tier_->read_session(session_key, expected_rope_mode,
                                     expected_yarn_factor);
    }();
    if (!data_opt.has_value()) {
      erase_cold_session_at(cold_idx);
      return out;
    }
    auto &data = *data_opt;
    const auto &it = cold_sessions_[cold_idx];
    const bool id_ok =
        (data.execution_identity == it.identity) ||
        (!it.compat_identity.empty() &&
         data.execution_identity == it.compat_identity) ||
        (!nvme_compat_identity_.empty() &&
         data.execution_identity == nvme_compat_identity_);
    if (!id_ok || !std::ranges::equal(data.prompt_tokens, it.token_span()) ||
        data.rope_scaling_mode != it.rope_scaling_mode ||
        std::abs(data.rope_yarn_factor - it.rope_yarn_factor) > 1e-6) {
      erase_cold_session_at(cold_idx);
      return out;
    }
    if (auto *pool = dst_prog.kv_page_pool(); pool != nullptr) {
      while (pool->free_pages() < data.kv_page_count) {
        if (!evict_for_page_pressure(dst_slot, program_at)) {
          break;
        }
      }
    }

    try {
      const std::uint32_t logical_pos =
          data.logical_rope_tokens ? data.logical_rope_tokens : data.position;
      const std::uint32_t active_tok =
          data.active_kv_tokens ? data.active_kv_tokens : logical_pos;
      const bool resolved_dense =
          dense_archive_history(data.user_metadata)
              .value_or(!dst_prog.kv_accel_resolution().p1_actkv_enabled);
      if ((!resolved_dense || active_tok < logical_pos) &&
          (!dst_prog.kv_accel_resolution().p2_page_recall_enabled ||
           (dense_budget_pages_ > 0U &&
            ((std::size_t(logical_pos) + 63U) / 64U) <= dense_budget_pages_))) {
        return out;
      }
      prefix_detail::PayloadLock::Unlocked unlocked(
          cache_lock, "cold_restore", data.gdn_uma_slab_span().size_bytes());
      if (data.kv_pages_layer_major) {
        dst_prog.restore_from_cold_session_blobs_layer_major(
            logical_pos, active_tok, data.kv_page_count, data.kv_layer_count,
            data.kv_page_layer_bytes, data.kv_layer_stride_bytes,
            data.kv_pages_span(), data.gdn_uma_slab_span(),
            data.kv_page_rope_positions, resolved_dense);
      } else {
        dst_prog.restore_from_cold_session_blobs(
            logical_pos, active_tok, data.kv_page_count, data.kv_page_bytes,
            data.kv_pages_span(), data.gdn_uma_slab_span(),
            data.kv_page_rope_positions, resolved_dense);
      }
    } catch (...) {
      return out;
    }

    auto &entry_mut = cold_sessions_[cold_idx];
    entry_mut.last_access_tick = ++clock_tick_;
    entry_mut.last_access_unix_ms = prefix_detail::prefix_unix_now_ms();
    ++cold_session_restores_total_;
    ++hit_telemetry_.nvme_cold_hits;
    out.restored = true;
    out.tokens = std::move(data.prompt_tokens);
    out.last_logits = std::move(data.anchor_logits);
    out.sampled_key = entry_mut.sampled_key;
    out.sampled_token = data.sampled_token;
    out.has_anchor_logits = data.has_anchor_logits && entry_mut.has_anchor_logits;
    out.has_mtp = entry_mut.has_mtp && !data.mtp_kv_blob.empty();
    out.mtp_tokens = data.mtp_tokens;
    out.mtp_serialized = std::move(data.mtp_kv_blob);
    out.session_id_hash = entry_mut.session_id_hash;
    out.kind = entry_mut.kind;
    const auto *restored_pool = dst_prog.kv_page_pool();
    out.pinned = entry_mut.pinned &&
                 (!restored_pool || restored_pool->dense_history());
    if (!out.pinned && out.kind == PrefixCheckpointKind::SharedPinned)
      out.kind = PrefixCheckpointKind::SessionAnchor;

    // Warm promotion for SharedPinned cold hits (e.g. System + Tools restored
    // after server restart) so subsequent turns & parallel subagents hit UMA.
    if (promote_pinned_to_uma && out.pinned && budget_bytes_ > 0ULL) {
      bool promoted = false;
      const std::string promo_identity = entry_mut.identity;
      const auto promo_skey = out.sampled_key;
      const auto promo_tok = out.sampled_token;
      const auto promo_kind = out.kind;
      const auto promo_sid = out.session_id_hash;
      const bool promo_has_logits =
          out.has_anchor_logits && !out.last_logits.empty();
      try {
        static_cast<void>(insert_checkpoint(
            dst_slot, promo_identity, out.tokens, promo_skey, promo_tok,
            /*include_anchor_logits=*/false, /*pin_entry=*/true, program_at,
            &promoted, /*supersede_entry_id=*/0ULL, /*mtp=*/std::nullopt,
            promo_kind, promo_sid, {}, cache_lock));
        if (promoted && last_inserted_id_ != 0ULL) {
          out.promoted_entry_id = last_inserted_id_;
          ++hit_telemetry_.nvme_cold_promotions;
          if (const auto idx = find_entry_index_by_id(out.promoted_entry_id);
              idx.has_value()) {
            auto &pe = entries_[*idx];
            pe.cold_backed_session_key = entry_mut.session_key;
            if (promo_has_logits) {
              const std::uint64_t logits_bytes =
                  std::uint64_t(out.last_logits.size()) *
                  sizeof(std::uint16_t);
              pe.last_logits = out.last_logits;
              pe.sampled_key = promo_skey;
              pe.sampled_token = promo_tok;
              pe.has_anchor_logits = true;
              pe.non_kv_bytes += logits_bytes;
              pe.accounted_bytes += logits_bytes;
              pe.continuation.accounted_bytes = pe.accounted_bytes;
              total_non_kv_bytes_ += logits_bytes;
              if (pe.pinned)
                total_pinned_bytes_ += logits_bytes;
            }
          }
        }
      } catch (...) {
        // Promotion is opportunistic; slot restore already succeeded.
      }
    }
    return out;
  }

  // Attaches a freshly restored MtpPrefixCheckpoint to a promoted hot UMA entry.
  bool attach_mtp_to_entry(std::uint64_t entry_id, MtpPrefixCheckpoint mtp) {
    const auto idx_opt = find_entry_index_by_id(entry_id);
    if (!idx_opt.has_value()) {
      return false;
    }
    auto &existing = entries_[*idx_opt];
    if (existing.mtp.has_value() ||
        std::size_t(mtp.tokens) + 1U != existing.token_span().size() ||
        mtp.kv_allocator_id() == nullptr) {
      return false;
    }
    const std::uint64_t mtp_non_kv = mtp.non_kv_bytes();
    const std::uint64_t mtp_kv_bytes =
        std::uint64_t(mtp.kv_pages.size()) * mtp.kv_page_bytes;
    const std::uint64_t marg_kv = marginal_kv_bytes(
        mtp.kv_allocator_id(), mtp.kv_pages, mtp.kv_page_bytes);
    const std::uint64_t cap_bytes = elastic_ceiling_bytes();
    if (cached_bytes() > cap_bytes ||
        mtp_non_kv + marg_kv > cap_bytes - cached_bytes()) {
      return false;
    }
    existing.mtp = std::move(mtp);
    existing.non_kv_bytes += mtp_non_kv;
    existing.accounted_bytes += mtp_non_kv + mtp_kv_bytes;
    existing.continuation.accounted_bytes = existing.accounted_bytes;
    total_non_kv_bytes_ += mtp_non_kv;
    if (existing.pinned)
      total_pinned_bytes_ += mtp_non_kv;
    retain_page_accounting(existing.mtp->kv_allocator_id(),
                           existing.mtp->kv_pages, existing.mtp->kv_page_bytes,
                           existing.pinned);
    return true;
  }

  void record_miss(std::span<const std::uint32_t> prompt) {
    if (!prompt.empty())
      record_miss(prefix_detail::fnv1a_tokens(prompt));
  }

  void record_miss(std::uint64_t prompt_hash) {
    if (budget_bytes_ != 0) {
      observe_mattson_stack(prompt_hash);
      observe_wakman_ghost_miss(prompt_hash);
    }
  }

  template <class SlotProgramFn>
  Entry &restore_into_slot(std::size_t entry_index, std::size_t dst_slot,
                           SlotProgramFn &&program_at, bool &out_cross_slot,
                           prefix_detail::PayloadLock *cache_lock = nullptr) {
    drain_completed_archives(cache_lock);
    auto &entry = entries_.at(entry_index);
    ++entry.frequency;
    entry.last_access_tick = ++clock_tick_;
    entry.last_access_unix_ms = prefix_detail::prefix_unix_now_ms();
    observe_mattson_stack(entry.prompt_hash);
    record_kind_hit(entry.kind);

    QwenForward &dst_prog = program_at(dst_slot);
    QwenForward &src_prog = program_at(entry.source_slot);
    bool mark_pinned = entry.pinned;
    if (mark_pinned) {
      if (const auto *pool = dst_prog.kv_page_pool();
          pool != nullptr && pool->is_physical_decoupled()) {
        const auto &res = dst_prog.kv_accel_resolution();
        const std::uint32_t reserve_pages =
            (res.resolved_reserve_tokens + 63U) / 64U;
        std::uint32_t chunk_pages =
            (dst_prog.memory_plan().workspace_rows + 63U) / 64U;
        const std::uint32_t protected_p =
            res.resolved_sink_pages + reserve_pages + 1U;
        const std::uint32_t max_dec_p =
            (pool->physical_pages() > protected_p)
                ? (pool->physical_pages() - protected_p)
                : 1U;
        chunk_pages = std::min<std::uint32_t>(chunk_pages, max_dec_p);
        const std::uint32_t min_headroom =
            res.resolved_sink_pages + reserve_pages + chunk_pages + 2U;
        const std::uint32_t entry_pages =
            static_cast<std::uint32_t>(entry.continuation.kv_pages.size());
        if (pool->physical_pages() < entry_pages + min_headroom) {
          mark_pinned = false;
        }
      }
    }
    {
      prefix_detail::PayloadLock::Unlocked unlocked(
          cache_lock, dst_slot == entry.source_slot ? "hot_restore" : "cross_restore",
          entry.continuation.slab_bytes);
      if (dst_slot == entry.source_slot) {
        dst_prog.restore_uma(entry.continuation, mark_pinned);
        out_cross_slot = false;
      } else {
        dst_prog.restore_shared_uma(entry.continuation, &src_prog, mark_pinned);
        out_cross_slot = true;
      }
    }
    return entry;
  }

  void update_anchor_sample(std::string_view execution_identity,
                            std::span<const std::uint32_t> prompt,
                            const SamplingKeyType &skey,
                            std::uint32_t sampled_token) {
    const std::uint64_t ph = prefix_detail::fnv1a_tokens(prompt);
    for (auto &e : entries_) {
      if (e.has_anchor_logits && e.prompt_hash == ph &&
          e.token_span().size() == prompt.size() && e.identity == execution_identity &&
          std::ranges::equal(e.token_span(), prompt)) {
        e.sampled_key = skey;
        e.sampled_token = sampled_token;
      }
    }
  }

  template <class SlotProgramFn>
  std::uint64_t insert_checkpoint(
      std::size_t source_slot, std::string_view execution_identity,
      std::span<const std::uint32_t> tokens, const SamplingKeyType &skey,
      std::uint32_t sampled_token, bool include_anchor_logits, bool pin_entry,
      SlotProgramFn &&program_at, bool *out_inserted = nullptr,
      std::uint64_t supersede_entry_id = 0,
      std::optional<MtpPrefixCheckpoint> mtp = std::nullopt,
      PrefixCheckpointKind kind = PrefixCheckpointKind::SessionAnchor,
      std::uint64_t session_id_hash = 0,
      std::span<const ColdKvPageSummary> evicted_summaries = {},
      prefix_detail::PayloadLock *cache_lock = nullptr,
      std::shared_ptr<const std::vector<std::uint32_t>> token_owner = {}) {
    drain_completed_archives(cache_lock);
    last_inserted_id_ = 0;
    if (out_inserted)
      *out_inserted = false;
    if ((!budget_bytes_ && !nvme_tier_active()) || tokens.empty())
      return 0;
    // Only retain near-full immutable prompts, and charge the full backing
    // capacity to each checkpoint so the budget remains conservative.
    if (token_owner &&
        (tokens.data() != token_owner->data() || tokens.size() > token_owner->size() ||
         tokens.size() < token_owner->capacity() - token_owner->capacity() / 4U))
      token_owner.reset();
    if (mtp && (std::size_t(mtp->tokens) + 1U != tokens.size() ||
                mtp->kv_allocator_id() == nullptr)) {
      throw std::invalid_argument("MTP checkpoint does not match target prefix");
    }

    if (pin_entry && kind == PrefixCheckpointKind::SessionAnchor) {
      kind = PrefixCheckpointKind::SharedPinned;
    } else if (kind == PrefixCheckpointKind::SharedPinned) {
      pin_entry = true;
    }

    QwenForward &prog = program_at(source_slot);
    const auto *pool = prog.kv_page_pool();
    if (pin_entry && pool && !pool->dense_history()) {
      pin_entry = false;
      kind = PrefixCheckpointKind::SessionAnchor;
    }
    const auto post_decode_reserve =
        !token_owner && kind == PrefixCheckpointKind::PostDecode &&
                tokens.size() >= 32U * 1024U &&
                tokens.size() <= kMaxSpareCheckpointTokens
            ? kMaxSpareCheckpointTokens : 0U;
    const std::uint64_t logits_bytes =
        include_anchor_logits ? std::uint64_t(prog.vocabulary_size()) * 2ULL
                              : 0ULL;
    const auto mtp_non_kv = mtp ? mtp->non_kv_bytes() : 0ULL;
    const auto mtp_kv_bytes =
        mtp ? std::uint64_t(mtp->kv_pages.size()) * mtp->kv_page_bytes : 0ULL;
    std::uint64_t summary_bytes = 0, payload_bytes = 0, ph = 0;
    std::vector<std::uint32_t> current_slots;
    std::vector<std::uint64_t> page_hashes;
    {
      prefix_detail::PayloadLock::Unlocked unlocked(cache_lock, "checkpoint_prepare");
      if (!pin_entry) {
        for (const auto &summary : evicted_summaries) {
          if (summary.has_backing() && summary.original_rope_pos < tokens.size()) {
            summary_bytes += sizeof(summary) +
                summary.subband_minmax_f16.size() * sizeof(std::uint16_t) +
                summary.perdim_scales.size() * sizeof(float) +
                summary.perdim_kmin_i8.size() + summary.perdim_kmax_i8.size();
          }
        }
      }
      payload_bytes = prog.non_kv_checkpoint_bytes();
      if (pool)
        current_slots = collect_pool_kv_pages(*pool);
      page_hashes = prefix_detail::compute_page_hashes(tokens);
      ph = prefix_detail::finish_prompt_hash(tokens, page_hashes);
    }
    const std::uint64_t non_kv_req =
        payload_bytes + summary_bytes +
        std::uint64_t(token_owner ? token_owner->capacity()
                                 : std::max(tokens.size(), post_decode_reserve)) *
            sizeof(std::uint32_t) + logits_bytes +
        execution_identity.size() + sizeof(Entry) + mtp_non_kv;
    const std::uint64_t kv_page_bytes_all = prog.kv_page_all_layers_bytes();
    const void *alloc_id =
        pool ? static_cast<const void *>(pool->shared_allocator().get())
             : nullptr;
    const std::uint64_t full_entry_bytes =
        non_kv_req + std::uint64_t(current_slots.size()) * kv_page_bytes_all +
        mtp_kv_bytes;
    const std::uint64_t cap_bytes = elastic_ceiling_bytes();

    if (budget_bytes_ == 0 || full_entry_bytes > cap_bytes) {
      if (nvme_tier_active()) {
        Entry direct_cold;
        direct_cold.id = ++next_id_;
        direct_cold.identity = std::string(execution_identity);
        direct_cold.page_hashes = std::move(page_hashes);
        direct_cold.prompt_hash = ph;
        direct_cold.source_slot = source_slot;
        capture_checkpoint(direct_cold, prog, tokens, {}, include_anchor_logits,
                           cache_lock, token_owner);
        direct_cold.mtp = std::move(mtp);
        if (include_anchor_logits) {
          direct_cold.sampled_key = skey;
          direct_cold.sampled_token = sampled_token;
          direct_cold.has_anchor_logits = true;
        } else {
          direct_cold.has_anchor_logits = false;
        }
        direct_cold.pinned = pin_entry;
        direct_cold.kind = kind;
        direct_cold.session_id_hash = session_id_hash;
        direct_cold.kv_page_bytes_all_layers = kv_page_bytes_all;
        direct_cold.last_access_tick = ++clock_tick_;
        direct_cold.last_access_unix_ms = prefix_detail::prefix_unix_now_ms();
        direct_cold.rope_scaling_mode = prog.effective_rope_scaling().mode;
        direct_cold.rope_yarn_factor =
            prog.effective_rope_scaling().effective_factor;
        const bool tight_decoupled =
            pool != nullptr && pool->is_physical_decoupled() &&
            pool->free_pages() < 4U;
        archive_entry_to_nvme_async(std::move(direct_cold), prog,
                                    /*force_skip_ancestor_check=*/pin_entry,
                                    /*sync_release=*/tight_decoupled);
        if (out_inserted) {
          *out_inserted = true;
        }
      }
      return 0;
    }

    // Replace or upgrade existing identical checkpoint without budget eviction.
    for (std::size_t i = entries_.size(); i-- > 0;) {
      if (entries_[i].prompt_hash == ph &&
          entries_[i].token_span().size() == tokens.size() &&
          entries_[i].identity == execution_identity &&
          std::ranges::equal(entries_[i].token_span(), tokens)) {
        if (entries_[i].pinned && pool && !pool->dense_history()) {
          entries_[i].last_access_tick = ++clock_tick_;
          entries_[i].last_access_unix_ms = prefix_detail::prefix_unix_now_ms();
          last_inserted_id_ = entries_[i].id;
          if (out_inserted)
            *out_inserted = true;
          return 0;
        }
        if (!include_anchor_logits && entries_[i].has_anchor_logits &&
            (!pin_entry || entries_[i].continuation.dense_history)) {
          auto &existing = entries_[i];
          if (mtp && !existing.mtp && cached_bytes() <= cap_bytes &&
              mtp_non_kv + marginal_kv_bytes(mtp->kv_allocator_id(),
                                            mtp->kv_pages, mtp->kv_page_bytes) <=
                  cap_bytes - cached_bytes()) {
            existing.mtp = std::move(mtp);
            existing.non_kv_bytes += mtp_non_kv;
            existing.accounted_bytes += mtp_non_kv + mtp_kv_bytes;
            existing.continuation.accounted_bytes = existing.accounted_bytes;
            existing.cold_backed_session_key = 0ULL;
            total_non_kv_bytes_ += mtp_non_kv;
            if (existing.pinned)
              total_pinned_bytes_ += mtp_non_kv;
            retain_page_accounting(existing.mtp->kv_allocator_id(),
                                   existing.mtp->kv_pages,
                                   existing.mtp->kv_page_bytes, existing.pinned);
          }
          if (pin_entry) {
            set_entry_pinned(existing, true);
            existing.kind = PrefixCheckpointKind::SharedPinned;
          } else if (kind != PrefixCheckpointKind::SessionAnchor) {
            existing.kind = kind;
          }
          if (session_id_hash != 0ULL && existing.session_id_hash == 0ULL) {
            existing.session_id_hash = session_id_hash;
          }
          existing.last_access_tick = ++clock_tick_;
          existing.last_access_unix_ms = prefix_detail::prefix_unix_now_ms();
          last_inserted_id_ = existing.id;
          if (existing.pinned) {
            enforce_pinned_budget_cap(last_inserted_id_);
          }
          if (online_mirror_shared_pinned_ && nvme_tier_active() &&
              nvme_tier_->persists_on_shutdown()) {
            if (const auto idx = find_entry_index_by_id(last_inserted_id_);
                idx.has_value()) {
              const auto &ins = entries_[*idx];
              if ((ins.pinned ||
                   ins.kind == PrefixCheckpointKind::SharedPinned) &&
                  !already_in_cold_sessions(ins)) {
                mirror_entry_to_nvme_async(ins, program_at(ins.source_slot),
                                           cache_lock);
              }
            }
          }
          if (out_inserted)
            *out_inserted = true;
          return 0;
        }
        if (entry_is_leased(entries_[i])) {
          // Do not destroy an entry actively pinned by queued or resumed requests.
          auto &existing = entries_[i];
          set_entry_pinned(existing, existing.pinned ||
                           (pin_entry && existing.continuation.dense_history));
          if (existing.pinned) {
            existing.kind = PrefixCheckpointKind::SharedPinned;
          }
          existing.last_access_tick = ++clock_tick_;
          existing.last_access_unix_ms = prefix_detail::prefix_unix_now_ms();
          last_inserted_id_ = existing.id;
          if (out_inserted)
            *out_inserted = true;
          return 0;
        }
        pin_entry = pin_entry || entries_[i].pinned;
        if (pin_entry) {
          kind = PrefixCheckpointKind::SharedPinned;
        }
        release_entry(i, program_at, false, false, true, false, cache_lock);
      }
    }

    // Legacy explicit in-place rolling supersede (used by p08_prefix_tests and
    // callers passing supersede_entry_id != 0): release the immediately extended
    // unpinned ancestor BEFORE checkpoint_uma() so UmaCheckpointPool recycles
    // its slab with zero orphan allocations.
    if (supersede_entry_id != 0ULL) {
      if (const auto prev_idx = find_entry_index_by_id(supersede_entry_id);
          prev_idx.has_value()) {
        const auto &prev = entries_[*prev_idx];
        if (!prev.pinned && !entry_is_leased(prev) &&
            prev.identity == execution_identity &&
            prev.token_span().size() < tokens.size() &&
            std::ranges::equal(prev.token_span(),
                               tokens.first(prev.token_span().size()))) {
          release_entry(*prev_idx, program_at, false, false, true, false, cache_lock);
        }
      }
    } else if (session_id_hash != 0ULL && !pin_entry) {
      // 4-tier non-destructive per-session frontier retention:
      // - PostDecode: max 1/session (replaces ONLY prior same-session PostDecode;
      //   NEVER touches PreGenHistory, SessionAnchor, or SharedPinned!).
      // - PreGenHistory: max 2/session (turn_{t-1} + turn_t).
      // - SessionAnchor: max 2/session.
      enforce_per_session_tier_cap(session_id_hash, execution_identity, kind,
                                   tokens, page_hashes, program_at, cache_lock);
    }

    std::uint64_t evicted = 0;
    const std::size_t eff_unpinned_cap =
        (!explicit_max_unpinned_ && !strict_budget_cap_ &&
         elastic_headroom_fn_ && cap_bytes > budget_bytes_)
            ? std::clamp<std::size_t>(
                  static_cast<std::size_t>(cap_bytes / (64ULL << 20)), 32U,
                  2048U)
            : max_unpinned_entries_;
    if (!pin_entry && eff_unpinned_cap > 0U) {
      while (unpinned_count() >= eff_unpinned_cap) {
        if (!evict_best_victim(program_at, false, false, true, cache_lock))
          break;
        ++evicted;
      }
    }

    auto marginal_required = [&]() -> std::uint64_t {
      return non_kv_req +
             marginal_kv_bytes(alloc_id, current_slots, kv_page_bytes_all) +
             (mtp ? marginal_kv_bytes(mtp->kv_allocator_id(), mtp->kv_pages,
                                      mtp->kv_page_bytes)
                  : 0ULL);
    };

    const std::uint32_t free_p = pool ? pool->free_pages() : 0U;
    const std::uint32_t phys_p = pool ? pool->physical_pages() : 0U;
    std::uint64_t required_bytes = marginal_required();
    const std::uint64_t eff_budget = std::max<std::uint64_t>(
        pin_entry ? cap_bytes : effective_budget_bytes(free_p, phys_p),
        std::min(cap_bytes, required_bytes));
    const auto fits_budget = [&](std::uint64_t budget) {
      const std::uint64_t used = cached_bytes();
      return used <= budget && required_bytes <= budget - used;
    };
    for (const std::uint64_t budget : {eff_budget, cap_bytes}) {
      while (!entries_.empty() && !fits_budget(budget)) {
        if (!evict_best_victim(program_at, false, false, true, cache_lock))
          break;
        ++evicted;
        required_bytes = marginal_required();
      }
    }
    if (!fits_budget(cap_bytes)) {
      return evicted;
    }
    if (cache_lock)
      cache_lock->mark_metadata_stage("checkpoint_budget");

    Entry entry;
    entry.id = ++next_id_;
    entry.identity = std::string(execution_identity);
    entry.page_hashes = std::move(page_hashes);
    entry.prompt_hash = ph;
    entry.source_slot = source_slot;
    const auto summaries = pin_entry ? std::span<const ColdKvPageSummary>{}
                                     : evicted_summaries;
    capture_checkpoint(entry, prog, tokens, summaries,
                       include_anchor_logits, cache_lock, token_owner,
                       post_decode_reserve);
    entry.continuation.accounted_bytes = full_entry_bytes;
    entry.mtp = std::move(mtp);
    if (include_anchor_logits) {
      entry.sampled_key = skey;
      entry.sampled_token = sampled_token;
      entry.has_anchor_logits = true;
    } else {
      entry.has_anchor_logits = false;
    }
    entry.pinned = pin_entry;
    entry.non_kv_bytes = non_kv_req;
    entry.kv_page_bytes_all_layers = kv_page_bytes_all;
    entry.kv_allocator_id = alloc_id;
    entry.accounted_bytes = full_entry_bytes;
    entry.frequency = 1;
    entry.last_access_tick = ++clock_tick_;
    entry.last_access_unix_ms = prefix_detail::prefix_unix_now_ms();
    entry.recovery_cost = compute_recovery_cost(tokens.size());
    entry.rope_scaling_mode = prog.effective_rope_scaling().mode;
    entry.rope_yarn_factor = prog.effective_rope_scaling().effective_factor;
    entry.session_id_hash = session_id_hash;
    entry.kind = kind;
    entry.waiting_leases = 0U;
    entry.active_junction_leases = 0U;

    const auto published_id = entry.id;
    const auto published_lease = entry.continuation.kv_lease;
    const bool trace_lease =
        pool && published_lease && prefix_detail::prefix_lease_trace_enabled();
    std::size_t hot_leases = 0, pinned_leases = 0;
    if (trace_lease) {
      for (const auto &e : entries_) {
        if (e.source_slot == source_slot && e.continuation.kv_lease) {
          ++hot_leases;
          pinned_leases += e.pinned;
        }
      }
    }
    const auto live_leases = trace_lease ? pool->prefix_lease_count() : 0U;
    const auto spare_leases = trace_lease ? pool->spare_prefix_lease_count() : 0U;

    total_non_kv_bytes_ += entry.non_kv_bytes;
    if (entry.pinned)
      total_pinned_bytes_ += entry.non_kv_bytes;
    visit_continuation_kv_pages(entry.continuation, [&](auto pages) {
      retain_page_accounting(entry.kv_allocator_id, pages,
                             entry.kv_page_bytes_all_layers, entry.pinned);
    });
    if (entry.mtp) {
      retain_page_accounting(entry.mtp->kv_allocator_id(), entry.mtp->kv_pages,
                             entry.mtp->kv_page_bytes, entry.pinned);
    }
    if (cache_lock)
      cache_lock->mark_metadata_stage("account_checkpoint");

    observe_mattson_stack(ph);
    last_inserted_id_ = entry.id;
    const std::size_t new_idx = entries_.size();
    entry_index_by_id_[entry.id] = new_idx;
    radix_insert_hot(entry.id, entry.page_hashes);
    entries_.push_back(std::move(entry));
    if (cache_lock)
      cache_lock->mark_metadata_stage("publish_checkpoint");

    if (pin_entry) {
      enforce_pinned_budget_cap(last_inserted_id_);
      if (cache_lock)
        cache_lock->mark_metadata_stage("enforce_pinned_cap");
    }
    if (online_mirror_shared_pinned_ && nvme_tier_active() &&
        nvme_tier_->persists_on_shutdown()) {
      if (const auto idx = find_entry_index_by_id(last_inserted_id_);
          idx.has_value()) {
        const auto &ins = entries_[*idx];
        if ((ins.pinned || ins.kind == PrefixCheckpointKind::SharedPinned) &&
            !already_in_cold_sessions(ins)) {
          mirror_entry_to_nvme_async(ins, prog, cache_lock);
          if (cache_lock)
            cache_lock->mark_metadata_stage("stage_online_mirror");
        }
      }
    }
    if (out_inserted)
      *out_inserted = true;
    if (trace_lease) {
      prefix_detail::PayloadLock::Unlocked unlocked(cache_lock, "lease_trace");
      std::fprintf(stderr, "miv prefix_lease_publish slot=%zu entry=%llu lease=%llu "
                           "kind=%u pinned=%d position=%zu live=%zu spare=%zu "
                           "prior_hot=%zu prior_pinned=%zu\n",
                   source_slot, static_cast<unsigned long long>(published_id),
                   static_cast<unsigned long long>(published_lease),
                   static_cast<unsigned>(kind), int(pin_entry), tokens.size(),
                   live_leases, spare_leases, hot_leases, pinned_leases);
    }
    return evicted;
  }

  template <class SlotProgramFn>
  bool release_unpinned_slot_entry_by_id(std::uint64_t entry_id,
                                         std::size_t source_slot,
                                         std::string_view execution_identity,
                                         SlotProgramFn &&program_at) {
    if (entry_id == 0ULL)
      return false;
    const auto idx_opt = find_entry_index_by_id(entry_id);
    if (!idx_opt.has_value())
      return false;
    const auto &prev = entries_[*idx_opt];
    if (!prev.pinned && !entry_is_leased(prev) &&
        prev.source_slot == source_slot &&
        prev.identity == execution_identity) {
      release_entry(*idx_opt, program_at, false, false, true);
      return true;
    }
    return false;
  }

  template <class SlotProgramFn>
  bool evict_for_page_pressure(std::optional<std::size_t> prefer_slot,
                               SlotProgramFn &&program_at) {
    // First reclaim any physical pages held by already-completed background
    // cold archives before evicting live entries!
    const bool drained_any = has_completed_archives();
    drain_completed_archives();
    if (drained_any) {
      return true;
    }
    if (entries_.empty()) {
      if (has_in_flight_archives()) {
        flush_cold_writes();
        return true;
      }
      return false;
    }
    if (prefer_slot.has_value()) {
      bool is_ancestor = false;
      const auto idx =
          select_victim_index(false, prefer_slot, false, &is_ancestor);
      if (idx < entries_.size()) {
        if (!is_ancestor) {
          record_wakman_eviction(idx);
        } else {
          ++hit_telemetry_.ancestor_evictions;
        }
        release_entry(idx, program_at, !is_ancestor, !is_ancestor,
                      /*sync_release=*/true);
        return true;
      }
    }
    if (evict_best_victim(program_at, false, /*sync_release=*/true))
      return true;
    // Last resort under hard physical page exhaustion: allow evicting a pinned
    // entry (still respecting waiting_leases == 0 first).
    return evict_best_victim(program_at, true, /*sync_release=*/true);
  }

  template <class SlotProgramFn>
  bool evict_for_mtp_page_pressure(SlotProgramFn &&program_at) {
    const bool drained_any = has_completed_archives();
    drain_completed_archives();
    if (drained_any) {
      return true;
    }
    bool is_ancestor = false;
    auto index =
        select_victim_index(false, std::nullopt, true, &is_ancestor);
    if (index == entries_.size()) {
      is_ancestor = false;
      index = select_victim_index(true, std::nullopt, true, &is_ancestor);
    }
    if (index == entries_.size()) {
      if (has_in_flight_archives()) {
        flush_cold_writes();
        return true;
      }
      return false;
    }
    if (!is_ancestor) {
      record_wakman_eviction(index);
    } else {
      ++hit_telemetry_.ancestor_evictions;
    }
    release_entry(index, program_at, !is_ancestor, !is_ancestor,
                  /*sync_release=*/true);
    return true;
  }

  template <class SlotProgramFn>
  std::pair<std::uint64_t, std::uint64_t>
  trim_unpinned(std::uint64_t target_free_bytes,
                SlotProgramFn &&program_at) noexcept {
    drain_completed_archives();
    const std::uint64_t before_bytes = cached_bytes();
    std::uint64_t evicted = 0;
    while (unpinned_count() > 0) {
      const std::uint64_t freed_so_far =
          (before_bytes > cached_bytes()) ? (before_bytes - cached_bytes())
                                          : 0ULL;
      if (target_free_bytes > 0 && freed_so_far >= target_free_bytes) {
        break;
      }
      try {
        if (!evict_best_victim(program_at, false, /*sync_release=*/false,
                               /*allow_nvme_archive=*/target_free_bytes > 0ULL)) {
          break;
        }
        ++evicted;
      } catch (...) {
        break;
      }
    }
    if (target_free_bytes == 0ULL) {
      session_states_.clear();
    }
    if (evicted > 0 || has_in_flight_archives()) {
      flush_cold_writes();
    }
    try {
      program_at(0).trim_uma_checkpoint_pool(target_free_bytes == 0ULL ? 2U
                                                                       : 0U);
    } catch (...) {
    }
    const std::uint64_t freed_bytes =
        (before_bytes > cached_bytes()) ? (before_bytes - cached_bytes())
                                        : 0ULL;
    return {evicted, freed_bytes};
  }

  // Clears L1 resident hot prefix entries synchronously without spilling them
  // into L2 NVMe cold storage. Skips any entries currently pinned by queued
  // waiting leases; when `include_pinned` is true, evicts SharedPinned entries
  // as well so the user can fully reset RAM hot cache across harness switches.
  template <class SlotProgramFn>
  std::pair<std::uint64_t, std::uint64_t>
  clear_hot_entries(bool include_pinned,
                    SlotProgramFn &&program_at) noexcept {
    drain_completed_archives();
    const std::uint64_t before_bytes = cached_bytes();
    std::uint64_t evicted = 0;
    for (std::size_t i = entries_.size(); i-- > 0;) {
      const auto &e = entries_[i];
      if (entry_is_leased(e)) {
        continue;
      }
      if (!include_pinned && e.pinned) {
        continue;
      }
      try {
        release_entry(i, program_at, /*update_aging=*/false,
                      /*allow_nvme_archive=*/false, /*sync_release=*/true);
        ++evicted;
      } catch (...) {
      }
    }
    if (entries_.empty() || include_pinned) {
      session_states_.clear();
    }
    try {
      program_at(0).trim_uma_checkpoint_pool(0U);
    } catch (...) {
    }
    const std::uint64_t freed_bytes =
        (before_bytes > cached_bytes()) ? (before_bytes - cached_bytes())
                                        : 0ULL;
    return {evicted, freed_bytes};
  }

  // Reclaims dynamic checkpoints (preferring unpinned entries above floor, then
  // remaining unpinned down to 0, and finally unleased SharedPinned if
  // `!respect_guaranteed_floor` under hard/peer-load UMA pressure).
  template <class SlotProgramFn>
  std::pair<std::uint64_t, std::uint64_t>
  reclaim_for_uma_pressure(std::uint64_t target_free_bytes,
                           bool respect_guaranteed_floor, bool sync_release,
                           SlotProgramFn &&program_at) noexcept {
    drain_completed_archives();
    if (target_free_bytes == 0ULL) {
      return {0ULL, 0ULL};
    }
    const std::uint64_t before_bytes = cached_bytes();
    std::uint64_t evicted = 0;

    auto trim_pass = [&](std::uint64_t floor_bytes, bool allow_pinned) {
      while (!entries_.empty() && cached_bytes() > floor_bytes) {
        if (!allow_pinned && unpinned_count() == 0U) {
          break;
        }
        const std::uint64_t freed_so_far =
            (before_bytes > cached_bytes()) ? (before_bytes - cached_bytes())
                                            : 0ULL;
        if (freed_so_far >= target_free_bytes) {
          break;
        }
        try {
          if (!evict_best_victim(program_at, /*allow_pinned=*/allow_pinned,
                                 /*sync_release=*/sync_release,
                                 /*allow_nvme_archive=*/true)) {
            break;
          }
          ++evicted;
        } catch (...) {
          break;
        }
      }
    };

    trim_pass(guaranteed_floor_bytes_, /*allow_pinned=*/false);
    const std::uint64_t mid_freed =
        (before_bytes > cached_bytes()) ? (before_bytes - cached_bytes())
                                        : 0ULL;
    // [MODEL:DeepSeek-V4.1-Flash] On Soft UMA pressure, spill inactive
    // (unleased) SharedPinned system/tool anchors to L2 NvmeKvTier before
    // crossing into Hard reclaim.
    if (respect_guaranteed_floor &&
        spill_inactive_shared_pinned_on_soft_pressure_ && nvme_tier_active() &&
        mid_freed < target_free_bytes) {
      while (!entries_.empty()) {
        const std::uint64_t freed_so_far =
            (before_bytes > cached_bytes()) ? (before_bytes - cached_bytes())
                                            : 0ULL;
        if (freed_so_far >= target_free_bytes) {
          break;
        }
        std::size_t victim_idx = entries_.size();
        std::uint64_t oldest_tick = UINT64_MAX;
        for (std::size_t i = 0; i < entries_.size(); ++i) {
          const auto &e = entries_[i];
          if (!e.pinned || e.waiting_leases > 0U) {
            continue;
          }
          if (e.last_access_tick < oldest_tick) {
            oldest_tick = e.last_access_tick;
            victim_idx = i;
          }
        }
        if (victim_idx >= entries_.size()) {
          break;
        }
        try {
          release_entry(victim_idx, program_at, true,
                        /*allow_nvme_archive=*/true, sync_release,
                        /*force_skip_ancestor_check=*/false, nullptr);
          ++evicted;
        } catch (...) {
          break;
        }
      }
    }
    if (!respect_guaranteed_floor && mid_freed < target_free_bytes) {
      trim_pass(0ULL, /*allow_pinned=*/false);
    }
    const std::uint64_t after_unpinned_freed =
        (before_bytes > cached_bytes()) ? (before_bytes - cached_bytes())
                                        : 0ULL;
    if (!respect_guaranteed_floor &&
        after_unpinned_freed < target_free_bytes) {
      trim_pass(0ULL, /*allow_pinned=*/true);
    }

    if (sync_release && (evicted > 0 || has_in_flight_archives())) {
      flush_cold_writes();
    } else {
      drain_completed_archives();
    }
    if (evicted > 0) {
      try {
        program_at(0).trim_uma_checkpoint_pool(sync_release ? 0U : 2U);
      } catch (...) {
      }
    }
    const std::uint64_t freed_bytes =
        (before_bytes > cached_bytes()) ? (before_bytes - cached_bytes())
                                        : 0ULL;
    return {evicted, freed_bytes};
  }

  template <class SlotProgramFn>
  std::pair<std::uint64_t, std::uint64_t>
  trim_all_resident(SlotProgramFn &&program_at) noexcept {
    drain_completed_archives();
    const std::uint64_t before_bytes = cached_bytes();
    std::uint64_t evicted = 0;
    while (!entries_.empty()) {
      const std::size_t before_n = entries_.size();
      try {
        if (!evict_for_page_pressure(std::nullopt, program_at)) {
          break;
        }
        if (entries_.size() < before_n) {
          ++evicted;
        }
      } catch (...) {
        break;
      }
    }
    session_states_.clear();
    flush_cold_writes();
    try {
      program_at(0).trim_uma_checkpoint_pool(0);
    } catch (...) {
    }
    const std::uint64_t freed_bytes =
        (before_bytes > cached_bytes()) ? (before_bytes - cached_bytes())
                                        : 0ULL;
    return {evicted, freed_bytes};
  }

  template <class Visit>
  static void visit_continuation_kv_pages(const QwenUmaContinuation &c,
                                          Visit &&visit) {
    visit(std::span<const std::uint32_t>(c.kv_pages));
    for (const auto &p : c.kv_l1_parked_pages) {
      if (p.physical_slot != KvPagePool::unmapped)
        visit(std::span<const std::uint32_t>(&p.physical_slot, 1U));
    }
  }

  [[nodiscard]] static std::vector<std::uint32_t>
  collect_pool_kv_pages(const KvPagePool &pool) {
    auto pages = pool.mapped_slots();
    const auto parked = pool.parked_page_entries();
    pages.reserve(pages.size() + parked.size());
    for (const auto &p : parked) {
      if (p.physical_slot != KvPagePool::unmapped) {
        pages.push_back(p.physical_slot);
      }
    }
    return pages;
  }

  // Silently enqueues a background NVMe persistence copy of a hot UMA entry
  // (`SharedPinned` or `PostDecode`) when `nvme_tier_->persists_on_shutdown()`
  // is active, keeping `entry` 100% resident and hot in UMA.
  void mirror_entry_to_nvme_async(const Entry &entry, QwenForward &src_prog,
                                  prefix_detail::PayloadLock *cache_lock) {
    if (!nvme_tier_active() || !nvme_tier_->persists_on_shutdown() ||
        entry.token_span().empty() || entry.continuation.position == 0U) {
      return;
    }

    const std::string nvme_id = nvme_compat_identity_.empty()
                                    ? entry.identity
                                    : nvme_compat_identity_;
    const std::uint64_t session_key =
        NvmeKvTier::compute_content_session_key(nvme_id, entry.token_span());
    if (is_cold_write_in_flight(session_key) || already_in_cold_sessions(entry)) {
      return;
    }

    for (std::size_t i = cold_sessions_.size(); i-- > 0;) {
      const auto &c = cold_sessions_[i];
      const bool same_entry =
          (c.session_key == session_key) ||
          (c.prompt_hash == entry.prompt_hash &&
           c.token_span().size() == entry.token_span().size() &&
           cold_identity_matches(c, entry.identity) &&
           std::ranges::equal(c.token_span(), entry.token_span()));
      if (!same_entry) {
        continue;
      }
      const std::uint64_t old_key = c.session_key;
      if (is_cold_write_in_flight(old_key)) {
        flush_cold_writes();
      }
      if (auto pit = pending_cold_writes_.find(old_key);
          pit != pending_cold_writes_.end()) {
        if (pit->second.valid()) {
          try {
            (void)pit->second.get();
          } catch (...) {
          }
        }
        pending_cold_writes_.erase(pit);
      }
      if (old_key != session_key) {
        (void)nvme_tier_->remove_session(old_key, c.rope_scaling_mode,
                                         c.rope_yarn_factor);
      }
      erase_cold_session_at(i);
    }

    ColdSessionEntry meta;
    ArchiveJob job;
    {
      // The payload gate keeps the hot checkpoint alive while readers can
      // continue using the metadata indexes.
      prefix_detail::PayloadLock::Unlocked unlocked(cache_lock, "mirror_prepare");
      std::vector<std::byte> mtp_blob;
      std::uint32_t mtp_tokens = 0;
      std::uint32_t mtp_kv_page_count = 0;
      std::uint64_t mtp_kv_page_bytes = 0;
      if (entry.mtp && serialize_mtp_fn_) {
        try {
          mtp_blob = serialize_mtp_fn_(*entry.mtp);
          mtp_tokens = entry.mtp->tokens;
          mtp_kv_page_count = static_cast<std::uint32_t>(entry.mtp->kv_pages.size());
          mtp_kv_page_bytes = entry.mtp->kv_page_bytes;
        } catch (...) {
          mtp_blob.clear();
        }
      }
      unlocked.finish_phase("mirror_mtp");

      meta.session_key = session_key;
      meta.identity = entry.identity;
      meta.compat_identity = nvme_id;
      meta.token_owner = entry.token_owner ? entry.token_owner
          : std::make_shared<const std::vector<std::uint32_t>>(entry.tokens);
      meta.shared_token_count = entry.token_span().size();
      meta.page_hashes = entry.page_hashes;
      meta.prompt_hash = entry.prompt_hash;
      meta.sampled_key = entry.sampled_key;
      meta.sampled_token = entry.sampled_token;
      meta.has_anchor_logits = entry.has_anchor_logits;
      meta.has_mtp = !mtp_blob.empty();
      meta.rope_scaling_mode = entry.rope_scaling_mode;
      meta.rope_yarn_factor = entry.rope_yarn_factor;
      meta.session_id_hash = entry.session_id_hash;
      meta.kind = entry.kind;
      meta.pinned = entry.pinned;

      Entry mirror_copy;
      mirror_copy.id = entry.id;
      mirror_copy.identity = entry.identity;
      mirror_copy.token_owner = meta.token_owner;
      mirror_copy.shared_token_count = meta.shared_token_count;
      mirror_copy.page_hashes = entry.page_hashes;
      mirror_copy.prompt_hash = entry.prompt_hash;
      mirror_copy.source_slot = entry.source_slot;
      mirror_copy.continuation.position = entry.continuation.position;
      mirror_copy.continuation.active_kv_tokens =
          entry.continuation.active_kv_tokens;
      mirror_copy.continuation.dense_history = entry.continuation.dense_history;
      mirror_copy.continuation.uma_slab = entry.continuation.uma_slab;
      mirror_copy.continuation.slab_bytes = entry.continuation.slab_bytes;
      mirror_copy.continuation.kv_pages = entry.continuation.kv_pages;
      mirror_copy.continuation.kv_page_rope_positions =
          entry.continuation.kv_page_rope_positions;
      mirror_copy.last_logits = entry.last_logits;
      mirror_copy.sampled_key = entry.sampled_key;
      mirror_copy.sampled_token = entry.sampled_token;
      mirror_copy.has_anchor_logits = entry.has_anchor_logits;
      mirror_copy.pinned = entry.pinned;
      mirror_copy.kv_page_bytes_all_layers = entry.kv_page_bytes_all_layers;
      mirror_copy.rope_scaling_mode = entry.rope_scaling_mode;
      mirror_copy.rope_yarn_factor = entry.rope_yarn_factor;
      mirror_copy.session_id_hash = entry.session_id_hash;
      mirror_copy.kind = entry.kind;

      auto user_metadata = serialize_archive_metadata(mirror_copy);
      job = ArchiveJob{
          .entry = std::move(mirror_copy),
          .src_prog = &src_prog,
          .session_key = session_key,
          .nvme_identity = nvme_id,
          .user_metadata = std::move(user_metadata),
          .pre_serialized_mtp_blob = std::move(mtp_blob),
          .pre_serialized_mtp_tokens = mtp_tokens,
          .pre_serialized_mtp_kv_page_count = mtp_kv_page_count,
          .pre_serialized_mtp_kv_page_bytes = mtp_kv_page_bytes,
      };
      unlocked.finish_phase("mirror_metadata");

      std::vector<std::uint32_t> retained_kv;
      if (auto *pool = src_prog.kv_page_pool(); pool != nullptr) {
        retained_kv.reserve(entry.continuation.kv_pages.size());
        try {
          for (std::uint32_t phys : entry.continuation.kv_pages) {
            pool->retain_page(phys);
            retained_kv.push_back(phys);
          }
        } catch (...) {
          for (std::uint32_t phys : retained_kv) {
            try {
              pool->release_page(phys);
            } catch (...) {
            }
          }
          return;
        }
      }

      job.mirror_retained_kv_pages = std::move(retained_kv);
      unlocked.finish_phase("mirror_page_refs");
    }

    meta.last_access_tick = ++clock_tick_;
    meta.last_access_unix_ms = prefix_detail::prefix_unix_now_ms();
    const std::size_t new_cold_idx = cold_sessions_.size();
    cold_index_by_key_[session_key] = new_cold_idx;
    radix_insert_cold(session_key, meta.page_hashes);
    cold_sessions_.push_back(std::move(meta));

    src_prog.drain_uma_checkpoint_sync();
    ensure_archive_worker_started();
    {
      std::scoped_lock lock(archive_mutex_);
      in_flight_archive_keys_.insert(session_key);
      archive_queue_.push_back(std::move(job));
    }
    archive_cv_.notify_one();
  }

  // Graceful teardown hook (Module A.5 Trap P1 fix): when persist_on_shutdown
  // is true and NvmeKvTier persists across restarts, flushes all dirty
  // SharedPinned & leaf checkpoints to NVMe (skipping obsolete ancestors),
  // drains background writes, and releases UMA leases WITHOUT calling
  // nvme_tier_->remove_session().
  template <class SlotProgramFn>
  std::uint64_t shutdown_for_teardown(SlotProgramFn &&program_at,
                                      bool persist_on_shutdown) noexcept {
    if (!persist_on_shutdown || !nvme_tier_active() ||
        !nvme_tier_->persists_on_shutdown()) {
      return clear_all(program_at);
    }

    drain_completed_archives();
    const std::uint64_t count = entries_.size();

    // Identify resident entries to persist: all SharedPinned entries + all
    // unextended leaf checkpoints not already present on NVMe.
    std::vector<std::uint64_t> persist_ids;
    persist_ids.reserve(entries_.size());
    for (std::size_t i = 0; i < entries_.size(); ++i) {
      const auto &e = entries_[i];
      const bool should_persist =
          e.pinned || !has_strict_resident_child(i);
      if (should_persist && !already_in_cold_sessions(e)) {
        persist_ids.push_back(e.id);
      }
    }
    // Persist SharedPinned first, then newest leaf sessions.
    std::sort(persist_ids.begin(), persist_ids.end(),
              [&](std::uint64_t a_id, std::uint64_t b_id) {
                const auto ia = find_entry_index_by_id(a_id);
                const auto ib = find_entry_index_by_id(b_id);
                if (!ia || !ib) {
                  return ia.has_value();
                }
                const auto &a = entries_[*ia];
                const auto &b = entries_[*ib];
                if (a.pinned != b.pinned) {
                  return a.pinned > b.pinned;
                }
                return a.last_access_tick > b.last_access_tick;
              });

    for (std::uint64_t id : persist_ids) {
      const auto idx = find_entry_index_by_id(id);
      if (!idx.has_value()) {
        continue;
      }
      try {
        release_entry(*idx, program_at, false, /*allow_nvme_archive=*/true,
                      /*sync_release=*/false,
                      /*force_skip_ancestor_check=*/entries_[*idx].pinned);
      } catch (...) {
      }
    }

    // Release remaining (ancestor / already-persisted) UMA entries without
    // touching NVMe files.
    while (!entries_.empty()) {
      try {
        release_entry(entries_.size() - 1U, program_at, false, false, true);
      } catch (...) {
        entries_.pop_back();
      }
    }

    flush_cold_writes();
    stop_archive_worker();
    if (nvme_tier_ != nullptr) {
      try {
        static_cast<void>(nvme_tier_->save_manifest());
      } catch (...) {
      }
    }

    // Clear in-memory indices WITHOUT removing persistent `.kvsc` files!
    cold_sessions_.clear();
    cold_index_by_key_.clear();
    entry_index_by_id_.clear();
    std::vector<std::uint32_t>().swap(spare_checkpoint_tokens_);
    std::vector<std::uint32_t>().swap(spare_post_decode_tokens_);
    radix_root_ = RadixNode{};
    retained_kv_pages_.clear();
    session_states_.clear();
    for (auto &rp : global_recent_prompts_) {
      rp.page_hashes.clear();
    }
    global_recent_prompt_count_ = 0U;
    global_recent_prompt_cursor_ = 0U;
    total_non_kv_bytes_ = 0;
    total_unique_kv_bytes_ = 0;
    total_pinned_bytes_ = 0;
    if (count > 0) {
      try {
        program_at(0).trim_uma_checkpoint_pool(0);
      } catch (...) {
      }
    }
    return count;
  }

  template <class SlotProgramFn>
  std::uint64_t clear_all(SlotProgramFn &&program_at) noexcept {
    flush_cold_writes();
    stop_archive_worker();
    const std::uint64_t count = entries_.size();
    while (!entries_.empty()) {
      try {
        release_entry(entries_.size() - 1, program_at, false, false, true);
      } catch (...) {
        entries_.pop_back();
      }
    }
    flush_cold_writes();
    if (nvme_tier_ != nullptr) {
      for (const auto &c : cold_sessions_) {
        try {
          (void)nvme_tier_->remove_session(c.session_key, c.rope_scaling_mode,
                                           c.rope_yarn_factor);
        } catch (...) {
        }
      }
    }
    cold_sessions_.clear();
    cold_index_by_key_.clear();
    entry_index_by_id_.clear();
    std::vector<std::uint32_t>().swap(spare_checkpoint_tokens_);
    std::vector<std::uint32_t>().swap(spare_post_decode_tokens_);
    radix_root_ = RadixNode{};
    retained_kv_pages_.clear();
    session_states_.clear();
    for (auto &rp : global_recent_prompts_) {
      rp.page_hashes.clear();
    }
    global_recent_prompt_count_ = 0U;
    global_recent_prompt_cursor_ = 0U;
    total_non_kv_bytes_ = 0;
    total_unique_kv_bytes_ = 0;
    total_pinned_bytes_ = 0;
    if (count > 0) {
      try {
        program_at(0).trim_uma_checkpoint_pool(0);
      } catch (...) {
      }
    }
    return count;
  }

  template <class SlotProgramFn>
  IdleDemoteReport demote_idle_hot_entries(
      std::uint64_t idle_seconds, bool include_pinned, std::uint64_t now_ms,
      std::uint32_t max_demote_entries, std::uint64_t max_demote_bytes,
      SlotProgramFn &&program_at,
      prefix_detail::PayloadLock *cache_lock = nullptr) {
    IdleDemoteReport report{};
    drain_completed_archives(cache_lock);
    if (idle_seconds == 0ULL || !nvme_tier_active()) {
      return report;
    }
    const std::uint64_t max_u64 = std::numeric_limits<std::uint64_t>::max();
    const std::uint64_t idle_ms =
        (idle_seconds <= max_u64 / 1000ULL) ? (idle_seconds * 1000ULL) : max_u64;
    const std::uint64_t cutoff_ms =
        (now_ms > idle_ms) ? (now_ms - idle_ms) : 0ULL;

    struct Candidate {
      std::uint64_t last_access_unix_ms = 0;
      std::uint64_t id = 0;
    };
    std::vector<Candidate> candidates;
    candidates.reserve(entries_.size());
    for (const auto &e : entries_) {
      if (entry_is_leased(e) || e.token_span().empty()) {
        continue;
      }
      if (!include_pinned && e.pinned) {
        continue;
      }
      if (e.last_access_unix_ms > 0ULL && e.last_access_unix_ms <= cutoff_ms) {
        candidates.push_back(Candidate{
            .last_access_unix_ms = e.last_access_unix_ms,
            .id = e.id,
        });
      }
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate &a, const Candidate &b) {
                if (a.last_access_unix_ms != b.last_access_unix_ms) {
                  return a.last_access_unix_ms < b.last_access_unix_ms;
                }
                return a.id < b.id;
              });

    std::uint64_t archived_bytes = 0ULL;
    for (const Candidate &cand : candidates) {
      const auto idx_opt = find_entry_index_by_id(cand.id);
      if (!idx_opt.has_value()) {
        continue;
      }
      const std::size_t idx = *idx_opt;
      const Entry &e = entries_[idx];
      if (entry_is_leased(e)) {
        continue;
      }
      const bool already_cold = touch_and_check_already_cold(e, now_ms);
      if (!already_cold) {
        if (max_demote_entries > 0U &&
            report.demoted_entries >= max_demote_entries) {
          break;
        }
        if (max_demote_bytes > 0ULL && report.demoted_entries > 0ULL &&
            archived_bytes >= max_demote_bytes) {
          break;
        }
      }
      const std::uint64_t uma_bytes = e.accounted_bytes;
      release_entry(idx, program_at, /*update_aging=*/false,
                    /*allow_nvme_archive=*/!already_cold,
                    /*sync_release=*/false,
                    /*force_skip_ancestor_check=*/false, cache_lock);
      report.freed_uma_bytes += uma_bytes;
      if (already_cold) {
        ++report.dedup_dropped_entries;
      } else {
        ++report.demoted_entries;
        archived_bytes += uma_bytes;
      }
    }
    return report;
  }

  std::size_t sync_removed_cold_scoped_keys(
      const std::vector<std::uint64_t> &removed_scoped_keys) noexcept {
    if (removed_scoped_keys.empty()) {
      return 0U;
    }
    std::unordered_set<std::uint64_t> removed_set(removed_scoped_keys.begin(),
                                                  removed_scoped_keys.end());
    std::size_t erased = 0U;
    for (std::size_t i = cold_sessions_.size(); i > 0U; --i) {
      const auto &c = cold_sessions_[i - 1U];
      const std::uint64_t scoped_key = NvmeKvTier::scoped_session_key(
          c.session_key, c.rope_scaling_mode, c.rope_yarn_factor);
      if (removed_set.contains(scoped_key)) {
        erase_cold_session_at(i - 1U);
        ++erased;
      }
    }
    for (auto &e : entries_) {
      if (e.cold_backed_session_key == 0ULL) {
        continue;
      }
      const std::uint64_t scoped_key = NvmeKvTier::scoped_session_key(
          e.cold_backed_session_key, e.rope_scaling_mode, e.rope_yarn_factor);
      if (removed_set.contains(scoped_key)) {
        e.cold_backed_session_key = 0ULL;
      }
    }
    return erased;
  }

  std::size_t clear_cold_sessions_only(
      prefix_detail::PayloadLock *cache_lock = nullptr) noexcept {
    flush_cold_writes();
    drain_completed_archives(cache_lock);
    const std::size_t cleared = cold_sessions_.size();
    while (!cold_sessions_.empty()) {
      erase_cold_session_at(cold_sessions_.size() - 1U);
    }
    for (auto &e : entries_) {
      e.cold_backed_session_key = 0ULL;
    }
    return cleared;
  }

  [[nodiscard]] std::array<double, 3> expert_weights() const noexcept {
    return expert_weights_;
  }

private:
  void capture_checkpoint(Entry &entry, QwenForward &program,
                          std::span<const std::uint32_t> tokens,
                          std::span<const ColdKvPageSummary> summaries,
                          bool include_anchor_logits,
                          prefix_detail::PayloadLock *cache_lock,
                          const std::shared_ptr<const std::vector<std::uint32_t>>
                              &token_owner,
                          std::size_t post_decode_reserve = 0U) {
    auto &spare = post_decode_reserve ? spare_post_decode_tokens_
                                     : spare_checkpoint_tokens_;
    const bool reused = spare.capacity() >= std::max(tokens.size(), post_decode_reserve);
    if (token_owner) {
      entry.token_owner = token_owner;
      entry.shared_token_count = tokens.size();
    } else if (reused) {
      entry.tokens.swap(spare);
    }
    prefix_detail::PayloadLock::Unlocked unlocked(cache_lock, "checkpoint");
    if (!token_owner) {
      if (post_decode_reserve && !reused)
        entry.tokens.reserve(post_decode_reserve);
      entry.tokens.assign(tokens.begin(), tokens.end());
      unlocked.finish_phase(reused ? "copy_tokens_reused" : "copy_tokens_allocating");
      if (post_decode_reserve && prefix_detail::prefix_lease_trace_enabled()) {
        std::fprintf(stderr, "miv post_decode_token_buffer slot=%zu tokens=%zu "
                             "capacity=%zu reused=%d\n",
                     entry.source_slot, tokens.size(), entry.tokens.capacity(),
                     int(reused));
      }
    }
    entry.continuation = program.checkpoint_uma();
    unlocked.finish_phase("capture_uma");
    unlocked.set_bytes(entry.continuation.slab_bytes);
    try {
      if (include_anchor_logits)
        entry.last_logits = program.read_last_logits_bf16();
      for (const auto &summary : summaries) {
        if (summary.has_backing() && summary.original_rope_pos < tokens.size())
          entry.continuation.kv_evicted_summaries.push_back(summary);
      }
      unlocked.finish_phase("logits_and_summaries");
    } catch (...) {
      program.release_uma(entry.continuation);
      throw;
    }
  }

  struct RadixNode {
    std::unordered_map<std::uint64_t, std::unique_ptr<RadixNode>> children;
    std::vector<std::uint64_t> hot_ids;
    std::vector<std::uint64_t> cold_keys;
  };

  struct GhostRecord {
    std::uint64_t prompt_hash = 0;
    std::uint8_t wanted_keep_mask = 0; // bit i = expert i did NOT pick this victim
  };

  struct ArchiveJob {
    Entry entry;
    QwenForward *src_prog = nullptr;
    std::uint64_t session_key = 0;
    std::string nvme_identity;
    std::vector<std::byte> user_metadata;
    std::vector<std::uint32_t> mirror_retained_kv_pages;
    std::vector<std::byte> pre_serialized_mtp_blob;
    std::uint32_t pre_serialized_mtp_tokens = 0;
    std::uint32_t pre_serialized_mtp_kv_page_count = 0;
    std::uint64_t pre_serialized_mtp_kv_page_bytes = 0;
  };

  struct CompletedArchive {
    QwenForward *src_prog = nullptr;
    QwenUmaContinuation continuation;
    std::optional<MtpPrefixCheckpoint> mtp;
    std::vector<std::uint32_t> mirror_retained_kv_pages;
  };

  [[nodiscard]] static PrefixCheckpointKind
  decode_checkpoint_kind(std::uint8_t raw) noexcept {
    switch (raw) {
    case 0U:
      return PrefixCheckpointKind::SharedPinned;
    case 2U:
      return PrefixCheckpointKind::PreGenHistory;
    case 3U:
      return PrefixCheckpointKind::PostDecode;
    default:
      return PrefixCheckpointKind::SessionAnchor;
    }
  }

  [[nodiscard]] static std::vector<std::byte>
  serialize_sampling_key(const SamplingKeyType &skey) {
    if constexpr (std::is_trivially_copyable_v<SamplingKeyType>) {
      std::vector<std::byte> out(sizeof(SamplingKeyType));
      std::memcpy(out.data(), &skey, sizeof(SamplingKeyType));
      return out;
    } else {
      (void)skey;
      return {};
    }
  }

  static constexpr std::size_t archive_sampling_key_bytes =
      std::is_trivially_copyable_v<SamplingKeyType> ? sizeof(SamplingKeyType) : 0U;

  [[nodiscard]] static std::vector<std::byte>
  serialize_archive_metadata(const Entry &entry) {
    auto bytes = serialize_sampling_key(entry.sampled_key);
    bytes.push_back(entry.continuation.dense_history ? std::byte{1} : std::byte{0});
    return bytes;
  }

  [[nodiscard]] static std::optional<bool>
  dense_archive_history(std::span<const std::byte> bytes) noexcept {
    if (bytes.size() != archive_sampling_key_bytes + 1U ||
        std::to_integer<unsigned>(bytes.back()) > 1U)
      return std::nullopt;
    return bytes.back() == std::byte{1};
  }

  static void deserialize_sampling_key(std::span<const std::byte> bytes,
                                       SamplingKeyType &out) noexcept {
    if constexpr (std::is_trivially_copyable_v<SamplingKeyType>) {
      if (bytes.size() == sizeof(SamplingKeyType) ||
          dense_archive_history(bytes).has_value()) {
        std::memcpy(&out, bytes.data(), sizeof(SamplingKeyType));
      }
    } else {
      (void)bytes;
      (void)out;
    }
  }

  void record_kind_hit(PrefixCheckpointKind kind) noexcept {
    switch (kind) {
    case PrefixCheckpointKind::SharedPinned:
      ++hit_telemetry_.shared_pinned_hits;
      break;
    case PrefixCheckpointKind::SessionAnchor:
      ++hit_telemetry_.session_anchor_hits;
      break;
    case PrefixCheckpointKind::PreGenHistory:
      ++hit_telemetry_.pre_gen_history_hits;
      break;
    case PrefixCheckpointKind::PostDecode:
      ++hit_telemetry_.post_decode_hits;
      break;
    }
  }

  [[nodiscard]] bool cold_identity_matches(
      const ColdSessionEntry &c, std::string_view execution_identity) const noexcept {
    if (c.identity == execution_identity) {
      return true;
    }
    return !nvme_compat_identity_.empty() &&
           c.compat_identity == nvme_compat_identity_;
  }

  void radix_insert_hot(std::uint64_t id,
                        std::span<const std::uint64_t> page_hashes) {
    RadixNode *node = &radix_root_;
    for (std::uint64_t h : page_hashes) {
      auto &child = node->children[h];
      if (!child) {
        child = std::make_unique<RadixNode>();
      }
      node = child.get();
    }
    node->hot_ids.push_back(id);
  }

  void radix_erase_hot(std::uint64_t id,
                       std::span<const std::uint64_t> page_hashes) noexcept {
    std::vector<std::pair<RadixNode *, std::uint64_t>> trail;
    trail.reserve(page_hashes.size());
    RadixNode *node = &radix_root_;
    for (std::uint64_t h : page_hashes) {
      const auto it = node->children.find(h);
      if (it == node->children.end()) {
        return;
      }
      trail.emplace_back(node, h);
      node = it->second.get();
    }
    auto &vec = node->hot_ids;
    vec.erase(std::remove(vec.begin(), vec.end(), id), vec.end());
    prune_radix_trail(node, trail);
  }

  void radix_insert_cold(std::uint64_t session_key,
                         std::span<const std::uint64_t> page_hashes) {
    RadixNode *node = &radix_root_;
    for (std::uint64_t h : page_hashes) {
      auto &child = node->children[h];
      if (!child) {
        child = std::make_unique<RadixNode>();
      }
      node = child.get();
    }
    node->cold_keys.push_back(session_key);
  }

  void radix_erase_cold(std::uint64_t session_key,
                        std::span<const std::uint64_t> page_hashes) noexcept {
    std::vector<std::pair<RadixNode *, std::uint64_t>> trail;
    trail.reserve(page_hashes.size());
    RadixNode *node = &radix_root_;
    for (std::uint64_t h : page_hashes) {
      const auto it = node->children.find(h);
      if (it == node->children.end()) {
        return;
      }
      trail.emplace_back(node, h);
      node = it->second.get();
    }
    auto &vec = node->cold_keys;
    vec.erase(std::remove(vec.begin(), vec.end(), session_key), vec.end());
    prune_radix_trail(node, trail);
  }

  static void prune_radix_trail(
      RadixNode *leaf,
      const std::vector<std::pair<RadixNode *, std::uint64_t>> &trail) noexcept {
    RadixNode *cur = leaf;
    for (std::size_t i = trail.size(); i-- > 0;) {
      if (!cur->hot_ids.empty() || !cur->cold_keys.empty() ||
          !cur->children.empty()) {
        break;
      }
      RadixNode *parent = trail[i].first;
      parent->children.erase(trail[i].second);
      cur = parent;
    }
  }

  void erase_cold_session_at(std::size_t idx) noexcept {
    if (idx >= cold_sessions_.size()) {
      return;
    }
    radix_erase_cold(cold_sessions_[idx].session_key,
                     cold_sessions_[idx].page_hashes);
    cold_index_by_key_.erase(cold_sessions_[idx].session_key);
    cold_sessions_.erase(cold_sessions_.begin() + std::ptrdiff_t(idx));
    for (std::size_t k = idx; k < cold_sessions_.size(); ++k) {
      cold_index_by_key_[cold_sessions_[k].session_key] = k;
    }
  }

  [[nodiscard]] bool already_in_cold_sessions(const Entry &e) const noexcept {
    for (const auto &c : cold_sessions_) {
      if (c.prompt_hash == e.prompt_hash &&
          c.token_span().size() == e.token_span().size() &&
          c.rope_scaling_mode == e.rope_scaling_mode &&
          std::abs(c.rope_yarn_factor - e.rope_yarn_factor) <= 1e-6 &&
          cold_identity_matches(c, e.identity) &&
          std::ranges::equal(c.token_span(), e.token_span())) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] bool touch_and_check_already_cold(const Entry &e,
                                                  std::uint64_t now_ms) noexcept {
    if (!nvme_tier_active()) {
      return false;
    }
    if (e.cold_backed_session_key != 0ULL &&
        nvme_tier_->has_session(e.cold_backed_session_key, e.rope_scaling_mode,
                                e.rope_yarn_factor)) {
      (void)nvme_tier_->touch_session(e.cold_backed_session_key,
                                      e.rope_scaling_mode, e.rope_yarn_factor);
      for (auto &c : cold_sessions_) {
        if (c.session_key == e.cold_backed_session_key &&
            c.rope_scaling_mode == e.rope_scaling_mode &&
            std::abs(c.rope_yarn_factor - e.rope_yarn_factor) <= 1e-6) {
          c.last_access_unix_ms = now_ms;
          break;
        }
      }
      return true;
    }
    for (std::size_t i = cold_sessions_.size(); i > 0U; --i) {
      auto &c = cold_sessions_[i - 1U];
      if (c.prompt_hash == e.prompt_hash &&
          c.token_span().size() == e.token_span().size() &&
          c.rope_scaling_mode == e.rope_scaling_mode &&
          std::abs(c.rope_yarn_factor - e.rope_yarn_factor) <= 1e-6 &&
          cold_identity_matches(c, e.identity) &&
          std::ranges::equal(c.token_span(), e.token_span())) {
        if (nvme_tier_->has_session(c.session_key, c.rope_scaling_mode,
                                    c.rope_yarn_factor)) {
          (void)nvme_tier_->touch_session(c.session_key, c.rope_scaling_mode,
                                          c.rope_yarn_factor);
          c.last_access_unix_ms = now_ms;
          return true;
        }
        erase_cold_session_at(i - 1U);
      }
    }
    return false;
  }

  [[nodiscard]] bool has_strict_resident_child(std::size_t idx) const noexcept {
    const auto &e = entries_[idx];
    for (std::size_t j = 0; j < entries_.size(); ++j) {
      if (j == idx) {
        continue;
      }
      const auto &other = entries_[j];
      if (other.identity != e.identity) {
        continue;
      }
      if (prefix_detail::is_strict_prefix(e.token_span(), e.page_hashes, other.token_span(),
                                          other.page_hashes)) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] bool
  is_latest_session_pre_gen(const Entry &e) const noexcept {
    if (e.kind != PrefixCheckpointKind::PreGenHistory ||
        e.session_id_hash == 0ULL) {
      return false;
    }
    for (const auto &other : entries_) {
      if (other.id != e.id &&
          other.session_id_hash == e.session_id_hash &&
          other.kind == PrefixCheckpointKind::PreGenHistory &&
          other.last_access_tick > e.last_access_tick) {
        return false;
      }
    }
    return true;
  }

  // Pass 1 ancestor check: unpinned, unleased entry strictly extended by a
  // newer resident entry, excluding each session's latest PreGenHistory guard.
  [[nodiscard]] bool is_superseded_ancestor(std::size_t idx) const noexcept {
    const auto &e = entries_[idx];
    if (e.pinned || entry_is_leased(e) || is_latest_session_pre_gen(e)) {
      return false;
    }
    return has_strict_resident_child(idx);
  }

  void set_entry_pinned(Entry &entry, bool pinned) noexcept {
    if (entry.pinned == pinned)
      return;
    entry.pinned = pinned;
    if (pinned)
      total_pinned_bytes_ += entry.non_kv_bytes;
    else
      total_pinned_bytes_ -= entry.non_kv_bytes;
    const auto update = [&](const void *allocator, std::uint32_t phys,
                            std::uint64_t bytes) {
      const auto it = retained_kv_pages_.find({allocator, phys});
      if (it != retained_kv_pages_.end())
        update_pinned_page(it->second, bytes, pinned);
    };
    if (entry.kv_page_bytes_all_layers) {
      for (auto phys : entry.continuation.kv_pages)
        update(entry.kv_allocator_id, phys, entry.kv_page_bytes_all_layers);
      for (const auto &page : entry.continuation.kv_l1_parked_pages) {
        if (page.physical_slot != KvPagePool::unmapped)
          update(entry.kv_allocator_id, page.physical_slot,
                 entry.kv_page_bytes_all_layers);
      }
    }
    if (entry.mtp && entry.mtp->kv_page_bytes) {
      const auto *allocator = entry.mtp->kv_allocator_id();
      for (auto phys : entry.mtp->kv_pages)
        update(allocator, phys, entry.mtp->kv_page_bytes);
    }
  }

  [[nodiscard]] std::uint64_t pinned_resident_bytes() const noexcept {
    return total_pinned_bytes_;
  }

  // Tier 1 cap: anchor SharedPinned resident bytes <= guaranteed budget_bytes_ / 2
  // so elastic expansion never inflates non-reclaimable pinned memory.
  void enforce_pinned_budget_cap(std::uint64_t protect_entry_id) {
    if (budget_bytes_ == 0ULL && shared_pinned_max_bytes_ == 0ULL) {
      return;
    }
    const std::uint64_t max_pinned =
        (shared_pinned_max_bytes_ > 0ULL)
            ? shared_pinned_max_bytes_
            : (budget_bytes_ / 2ULL);
    while (pinned_resident_bytes() > max_pinned) {
      std::size_t victim = entries_.size();
      std::uint64_t oldest_tick = UINT64_MAX;
      for (std::size_t i = 0; i < entries_.size(); ++i) {
        const auto &e = entries_[i];
        if (!e.pinned || e.id == protect_entry_id || entry_is_leased(e)) {
          continue;
        }
        if (e.last_access_tick < oldest_tick) {
          oldest_tick = e.last_access_tick;
          victim = i;
        }
      }
      if (victim >= entries_.size()) {
        break;
      }
      set_entry_pinned(entries_[victim], false);
      entries_[victim].kind = PrefixCheckpointKind::SessionAnchor;
      ++hit_telemetry_.pinned_demotions;
    }
  }

  // Enforces per-session frontier limits (PostDecode: 1, PreGenHistory: 2,
  // SessionAnchor: 2) before inserting a new entry of `kind` for `session_id_hash`.
  template <class SlotProgramFn>
  void enforce_per_session_tier_cap(std::uint64_t session_id_hash,
                                    std::string_view execution_identity,
                                    PrefixCheckpointKind kind,
                                    std::span<const std::uint32_t> new_tokens,
                                    std::span<const std::uint64_t> new_pages,
                                    SlotProgramFn &&program_at,
                                    prefix_detail::PayloadLock *cache_lock) {
    std::size_t cap = 0U;
    switch (kind) {
    case PrefixCheckpointKind::PostDecode:
      cap = kMaxPostDecodePerSession;
      break;
    case PrefixCheckpointKind::PreGenHistory:
      cap = kMaxPreGenPerSession;
      break;
    case PrefixCheckpointKind::SessionAnchor:
      cap = kMaxSessionAnchorsPerSession;
      break;
    case PrefixCheckpointKind::SharedPinned:
      return;
    }
    while (true) {
      std::size_t count = 0U;
      std::size_t oldest_idx = entries_.size();
      std::uint64_t oldest_tick = UINT64_MAX;
      for (std::size_t i = 0; i < entries_.size(); ++i) {
        const auto &e = entries_[i];
        if (e.pinned || e.session_id_hash != session_id_hash ||
            e.kind != kind || e.identity != execution_identity) {
          continue;
        }
        ++count;
        if (!entry_is_leased(e) && e.last_access_tick < oldest_tick) {
          oldest_tick = e.last_access_tick;
          oldest_idx = i;
        }
      }
      if (count < cap || oldest_idx >= entries_.size()) {
        break;
      }
      // If the new entry extends the evicted older frontier of the same session,
      // skip NVMe spill and recycle its UMA slab immediately.
      const bool extended_by_new = prefix_detail::is_strict_prefix(
          entries_[oldest_idx].token_span(), entries_[oldest_idx].page_hashes,
          new_tokens, new_pages);
      const bool allow_spill =
          !extended_by_new && !has_strict_resident_child(oldest_idx);
      release_entry(oldest_idx, program_at, false, allow_spill,
                    /*sync_release=*/!allow_spill,
                    /*force_skip_ancestor_check=*/false, cache_lock);
    }
  }

  void observe_mattson_stack(std::uint64_t hash) {
    ++mrc_total_lookups_;
    auto it = std::find(mattson_stack_.begin(), mattson_stack_.end(), hash);
    if (it != mattson_stack_.end()) {
      const std::size_t dist = std::size_t(it - mattson_stack_.begin()) + 1;
      if (dist <= 4)
        ++mrc_hist_[0];
      else if (dist <= 16)
        ++mrc_hist_[1];
      else if (dist <= 64)
        ++mrc_hist_[2];
      else
        ++mrc_hist_[3];
      mattson_stack_.erase(it);
    }
    mattson_stack_.push_front(hash);
    if (mattson_stack_.size() > 256)
      mattson_stack_.pop_back();
  }

  void observe_wakman_ghost_miss(std::uint64_t hash) noexcept {
    for (auto it = ghosts_.begin(); it != ghosts_.end(); ++it) {
      if (it->prompt_hash != hash)
        continue;
      const std::uint8_t mask = it->wanted_keep_mask;
      ghosts_.erase(it);
      if (mask == 0 || mask == 0x7)
        return;
      double sum = 0.0;
      for (std::size_t k = 0; k < 3; ++k) {
        if (mask & (1u << k))
          expert_weights_[k] *= 1.25;
        expert_weights_[k] = std::max(0.05, expert_weights_[k]);
        sum += expert_weights_[k];
      }
      for (double &w : expert_weights_)
        w /= sum;
      return;
    }
  }

  // Marginal reclaimable bytes: non-KV slab + ONLY uniquely-owned physical KV pages.
  [[nodiscard]] std::uint64_t
  marginal_reclaim_bytes(const Entry &e) const noexcept {
    std::uint64_t unique_kv = 0ULL;
    if (e.kv_page_bytes_all_layers > 0ULL) {
      for (auto phys : e.continuation.kv_pages) {
        const auto it = retained_kv_pages_.find({e.kv_allocator_id, phys});
        if (it != retained_kv_pages_.end() && it->second.total == 1U) {
          unique_kv += e.kv_page_bytes_all_layers;
        }
      }
      for (const auto &p : e.continuation.kv_l1_parked_pages) {
        if (p.physical_slot == KvPagePool::unmapped) {
          continue;
        }
        const auto it =
            retained_kv_pages_.find({e.kv_allocator_id, p.physical_slot});
        if (it != retained_kv_pages_.end() && it->second.total == 1U) {
          unique_kv += e.kv_page_bytes_all_layers;
        }
      }
    }
    if (e.mtp && e.mtp->kv_page_bytes > 0ULL) {
      const void *mtp_alloc = e.mtp->kv_allocator_id();
      for (auto phys : e.mtp->kv_pages) {
        const auto it = retained_kv_pages_.find({mtp_alloc, phys});
        if (it != retained_kv_pages_.end() && it->second.total == 1U) {
          unique_kv += e.mtp->kv_page_bytes;
        }
      }
    }
    return e.non_kv_bytes + unique_kv;
  }

  [[nodiscard]] double raw_gdsf_priority(const Entry &e) const noexcept {
    const double bytes =
        std::max<double>(1.0, double(marginal_reclaim_bytes(e)));
    return clock_aging_ + (double(e.frequency) * e.recovery_cost) / bytes;
  }

  // Two-Pass Ancestor-First Victim Selection:
  //   Pass 1: Oldest unpinned, unleased entry strictly extended by a newer
  //           resident entry (excluding each session's latest PreGenHistory).
  //   Pass 2: Marginal-byte WAKMan (LRU + LFU + Marginal-GDSF) over leaf entries.
  [[nodiscard]] std::size_t
  select_victim_index(bool allow_pinned,
                      std::optional<std::size_t> restrict_slot = std::nullopt,
                      bool require_mtp = false,
                      bool *out_is_ancestor = nullptr) const {
    if (out_is_ancestor != nullptr) {
      *out_is_ancestor = false;
    }
    std::vector<std::size_t> cands;
    cands.reserve(entries_.size());
    std::size_t oldest_ancestor = entries_.size();
    std::uint64_t oldest_ancestor_tick = UINT64_MAX;

    for (std::size_t i = 0; i < entries_.size(); ++i) {
      const auto &e = entries_[i];
      if (entry_is_leased(e))
        continue;
      if (!allow_pinned && e.pinned)
        continue;
      if (restrict_slot.has_value() && e.source_slot != *restrict_slot)
        continue;
      if (require_mtp && !e.mtp)
        continue;
      if (is_superseded_ancestor(i) &&
          e.last_access_tick < oldest_ancestor_tick) {
        oldest_ancestor_tick = e.last_access_tick;
        oldest_ancestor = i;
      }
      cands.push_back(i);
    }

    if (oldest_ancestor < entries_.size()) {
      if (out_is_ancestor != nullptr) {
        *out_is_ancestor = true;
      }
      return oldest_ancestor;
    }

    if (cands.empty())
      return entries_.size();
    if (cands.size() == 1)
      return cands.front();

    // Window-MRU nursery protection: protect single most-recently-accessed entry
    // while >= 1 older unleased candidate exists.
    const auto mru_it = std::max_element(
        cands.begin(), cands.end(), [&](std::size_t a, std::size_t b) {
          return entries_[a].last_access_tick < entries_[b].last_access_tick;
        });
    cands.erase(mru_it);
    if (cands.size() == 1)
      return cands.front();

    const std::size_t m = cands.size();
    const double denom = double(m - 1);

    auto compute_ranks = [&](auto &&less_fn) {
      std::vector<std::size_t> order(m);
      for (std::size_t r = 0; r < m; ++r)
        order[r] = r;
      std::sort(order.begin(), order.end(),
                [&](std::size_t a, std::size_t b) {
                  return less_fn(entries_[cands[a]], entries_[cands[b]]);
                });
      std::vector<double> ranks(m, 0.0);
      for (std::size_t pos = 0; pos < m; ++pos)
        ranks[order[pos]] = double(pos) / denom;
      return std::pair{std::move(ranks), cands[order.front()]};
    };

    auto [r_lru, v_lru] = compute_ranks([](const Entry &a, const Entry &b) {
      return a.last_access_tick < b.last_access_tick;
    });
    auto [r_lfu, v_lfu] = compute_ranks([](const Entry &a, const Entry &b) {
      if (a.frequency != b.frequency)
        return a.frequency < b.frequency;
      return a.last_access_tick < b.last_access_tick;
    });
    auto [r_gdsf, v_gdsf] =
        compute_ranks([this](const Entry &a, const Entry &b) {
          const double pa = raw_gdsf_priority(a);
          const double pb = raw_gdsf_priority(b);
          if (std::abs(pa - pb) > 1e-12)
            return pa < pb;
          return a.last_access_tick < b.last_access_tick;
        });
    (void)v_lru;
    (void)v_lfu;
    (void)v_gdsf;

    std::size_t best_local = 0;
    double lowest_blended = 1e30;
    for (std::size_t r = 0; r < m; ++r) {
      const double blended = expert_weights_[0] * r_lru[r] +
                             expert_weights_[1] * r_lfu[r] +
                             expert_weights_[2] * r_gdsf[r];
      if (blended < lowest_blended - 1e-12 ||
          (std::abs(blended - lowest_blended) <= 1e-12 &&
           entries_[cands[r]].last_access_tick <
               entries_[cands[best_local]].last_access_tick)) {
        lowest_blended = blended;
        best_local = r;
      }
    }
    return cands[best_local];
  }

  void record_wakman_eviction(std::size_t victim_idx) {
    if (entries_.size() <= 1 || victim_idx >= entries_.size())
      return;
    std::size_t min_lru = victim_idx, min_lfu = victim_idx,
                min_gdsf = victim_idx;
    for (std::size_t i = 0; i < entries_.size(); ++i) {
      if (entries_[i].pinned || entry_is_leased(entries_[i]))
        continue;
      if (entries_[i].last_access_tick < entries_[min_lru].last_access_tick)
        min_lru = i;
      if (entries_[i].frequency < entries_[min_lfu].frequency ||
          (entries_[i].frequency == entries_[min_lfu].frequency &&
           entries_[i].last_access_tick < entries_[min_lfu].last_access_tick))
        min_lfu = i;
      if (raw_gdsf_priority(entries_[i]) <
          raw_gdsf_priority(entries_[min_gdsf]))
        min_gdsf = i;
    }
    std::uint8_t keep_mask = 0;
    if (min_lru != victim_idx)
      keep_mask |= 0x1;
    if (min_lfu != victim_idx)
      keep_mask |= 0x2;
    if (min_gdsf != victim_idx)
      keep_mask |= 0x4;
    ghosts_.push_back({entries_[victim_idx].prompt_hash, keep_mask});
    if (ghosts_.size() > 128)
      ghosts_.pop_front();
  }

  [[nodiscard]] std::uint64_t marginal_kv_bytes(
      const void *allocator, std::span<const std::uint32_t> pages,
      std::uint64_t page_bytes) const {
    if (page_bytes == 0ULL)
      return 0ULL;
    std::uint64_t bytes = 0;
    for (auto phys : pages) {
      if (!retained_kv_pages_.contains({allocator, phys}))
        bytes += page_bytes;
    }
    return bytes;
  }

  struct RetainedPage {
    std::uint32_t total = 0;
    std::uint32_t pinned = 0;
  };

  void update_pinned_page(RetainedPage &page, std::uint64_t bytes,
                          bool pin) noexcept {
    if (pin) {
      if (page.pinned++ == 0U)
        total_pinned_bytes_ += bytes;
    } else if (--page.pinned == 0U) {
      total_pinned_bytes_ -= bytes;
    }
  }

  void retain_page_accounting(const void *allocator,
                              std::span<const std::uint32_t> pages,
                              std::uint64_t page_bytes, bool pinned) {
    if (page_bytes == 0ULL)
      return;
    for (auto phys : pages) {
      auto &page = retained_kv_pages_[{allocator, phys}];
      if (page.total++ == 0U)
        total_unique_kv_bytes_ += page_bytes;
      if (pinned)
        update_pinned_page(page, page_bytes, true);
    }
  }

  void release_page_accounting(const void *allocator,
                               std::span<const std::uint32_t> pages,
                               std::uint64_t page_bytes, bool pinned) {
    if (page_bytes == 0ULL)
      return;
    for (auto phys : pages) {
      const auto it = retained_kv_pages_.find({allocator, phys});
      if (it == retained_kv_pages_.end())
        continue;
      if (pinned)
        update_pinned_page(it->second, page_bytes, false);
      if (--it->second.total == 0U) {
        retained_kv_pages_.erase(it);
        total_unique_kv_bytes_ -= std::min(total_unique_kv_bytes_, page_bytes);
      }
    }
  }

  [[nodiscard]] bool is_cold_write_in_flight(std::uint64_t session_key) const {
    if (pending_cold_writes_.contains(session_key)) {
      return true;
    }
    std::scoped_lock lock(archive_mutex_);
    return in_flight_archive_keys_.contains(session_key);
  }

  [[nodiscard]] bool has_completed_archives() const noexcept {
    std::scoped_lock lock(archive_mutex_);
    return !completed_archives_.empty();
  }

  [[nodiscard]] bool has_in_flight_archives() const noexcept {
    std::scoped_lock lock(archive_mutex_);
    return !archive_queue_.empty() || archive_in_flight_ > 0U;
  }

  void ensure_archive_worker_started() {
    if (archive_worker_.joinable()) {
      return;
    }
    archive_stopping_ = false;
    archive_worker_ = std::thread([this]() { archive_worker_loop(); });
  }

  void stop_archive_worker() noexcept {
    {
      std::scoped_lock lock(archive_mutex_);
      archive_stopping_ = true;
    }
    archive_cv_.notify_all();
    if (archive_worker_.joinable()) {
      archive_worker_.join();
    }
    drain_completed_archives();
  }

  struct SessionArchiveBacking {
    std::shared_ptr<void> kv_owner;
    std::shared_ptr<void> slab_owner;
  };

  void execute_archive_job(ArchiveJob &job) noexcept {
    try {
      if (nvme_tier_ != nullptr && nvme_tier_->ready() &&
          job.src_prog != nullptr && job.entry.continuation.position > 0U) {
        NvmeSessionCheckpointData data;
        data.execution_identity = job.nvme_identity;
        data.prompt_hash = job.entry.prompt_hash;
        data.position = job.entry.continuation.position;
        data.logical_rope_tokens = job.entry.continuation.position;
        data.active_kv_tokens = job.entry.continuation.active_kv_tokens
                                    ? job.entry.continuation.active_kv_tokens
                                    : job.entry.continuation.position;
        const std::uint64_t page_b =
            job.entry.kv_page_bytes_all_layers
                ? job.entry.kv_page_bytes_all_layers
                : job.src_prog->kv_page_all_layers_bytes();
        data.kv_page_count =
            static_cast<std::uint32_t>(job.entry.continuation.kv_pages.size());
        data.kv_page_bytes = page_b;
        data.sampled_token = job.entry.sampled_token;
        data.has_anchor_logits = job.entry.has_anchor_logits;
        data.rope_scaling_mode = job.entry.rope_scaling_mode;
        data.rope_yarn_factor = job.entry.rope_yarn_factor;
        const auto tokens = job.entry.token_span();
        data.prompt_tokens.assign(tokens.begin(), tokens.end());
        data.kv_page_rope_positions =
            job.entry.continuation.kv_page_rope_positions;

        auto backing = std::make_shared<SessionArchiveBacking>();
        const bool use_layer_major =
            job.src_prog->supports_sparse_nvme_restore() &&
            job.entry.continuation.dense_history && data.kv_page_count > 0U &&
            data.active_kv_tokens == data.logical_rope_tokens;
        if (use_layer_major) {
          const std::uint32_t n_layers =
              job.src_prog->kv_full_attention_layer_count();
          const std::uint64_t pl_bytes = job.src_prog->kv_page_layer_bytes();
          const std::uint64_t raw_layer =
              std::uint64_t(data.kv_page_count) * pl_bytes;
          const std::uint64_t layer_stride = (raw_layer + 4095ULL) & ~4095ULL;
          const std::size_t kv_bytes =
              static_cast<std::size_t>(n_layers) *
              static_cast<std::size_t>(layer_stride);
          if (kv_bytes > 0U) {
            auto [kv_own, kv_ptr] =
                NvmeKvTier::allocate_uninitialized_buffer(kv_bytes);
            job.src_prog->gather_kv_pages_layer_major_into(
                job.entry.continuation.kv_pages, kv_ptr, kv_bytes,
                layer_stride);
            backing->kv_owner = std::move(kv_own);
            data.kv_pages_ptr = kv_ptr;
            data.kv_pages_size = kv_bytes;
            data.kv_pages_layer_major = true;
            data.kv_layer_count = n_layers;
            data.kv_page_layer_bytes = pl_bytes;
            data.kv_layer_stride_bytes = layer_stride;
          }
        } else {
          const std::size_t kv_bytes =
              static_cast<std::size_t>(job.entry.continuation.kv_pages.size()) *
              static_cast<std::size_t>(page_b);
          if (kv_bytes > 0U) {
            auto [kv_own, kv_ptr] =
                NvmeKvTier::allocate_uninitialized_buffer(kv_bytes);
            job.src_prog->gather_kv_pages_into(job.entry.continuation.kv_pages,
                                               kv_ptr, kv_bytes);
            backing->kv_owner = std::move(kv_own);
            data.kv_pages_ptr = kv_ptr;
            data.kv_pages_size = kv_bytes;
          }
        }
        if (const auto &slab = job.entry.continuation.uma_slab;
            slab && job.entry.continuation.slab_bytes > 0ULL) {
          const auto bytes = slab->view(0, job.entry.continuation.slab_bytes);
          backing->slab_owner = slab;
          data.gdn_uma_slab_ptr = bytes.data();
          data.gdn_uma_slab_size = bytes.size();
        }
        data.backing_owner = std::move(backing);

        data.anchor_logits = job.entry.last_logits;
        data.user_metadata = job.user_metadata;
        data.session_id_hash = job.entry.session_id_hash;
        data.checkpoint_kind = static_cast<std::uint8_t>(job.entry.kind);
        data.pinned = job.entry.pinned;
        if (!job.pre_serialized_mtp_blob.empty()) {
          data.mtp_tokens = job.pre_serialized_mtp_tokens;
          data.mtp_kv_page_count = job.pre_serialized_mtp_kv_page_count;
          data.mtp_kv_page_bytes = job.pre_serialized_mtp_kv_page_bytes;
          data.mtp_kv_blob = std::move(job.pre_serialized_mtp_blob);
        } else if (job.entry.mtp && serialize_mtp_fn_) {
          data.mtp_tokens = job.entry.mtp->tokens;
          data.mtp_kv_page_count =
              static_cast<std::uint32_t>(job.entry.mtp->kv_pages.size());
          data.mtp_kv_page_bytes = job.entry.mtp->kv_page_bytes;
          data.mtp_kv_blob = serialize_mtp_fn_(*job.entry.mtp);
        }
        static_cast<void>(nvme_tier_->write_session(job.session_key, data));
      }
    } catch (...) {
      // Best-effort archival must never abort hot inference.
    }
  }

  void archive_worker_loop() {
    while (true) {
      ArchiveJob job;
      {
        std::unique_lock lock(archive_mutex_);
        archive_cv_.wait(lock, [this]() {
          return archive_stopping_ || !archive_queue_.empty();
        });
        if (archive_stopping_ && archive_queue_.empty()) {
          return;
        }
        job = std::move(archive_queue_.front());
        archive_queue_.pop_front();
        ++archive_in_flight_;
      }

      execute_archive_job(job);
      if (job.entry.continuation.owner_id == 0ULL)
        job.entry.continuation.uma_slab.reset(); // an online mirror owns no lease

      {
        std::scoped_lock lock(archive_mutex_);
        in_flight_archive_keys_.erase(job.session_key);
        completed_archives_.push_back(CompletedArchive{
            .src_prog = job.src_prog,
            .continuation = std::move(job.entry.continuation),
            .mtp = std::move(job.entry.mtp),
            .mirror_retained_kv_pages = std::move(job.mirror_retained_kv_pages),
        });
        --archive_in_flight_;
        if (archive_queue_.empty() && archive_in_flight_ == 0U) {
          archive_idle_cv_.notify_all();
        }
      }
    }
  }

  // Archives an evicted entry to NVMe without blocking the engine worker thread
  // (when sync_release == false). Holds kv_lease + uma_slab + mtp lease until
  // background I/O finishes, then returns them via completed_archives_ for safe
  // owner-thread release.
  void archive_entry_to_nvme_async(Entry entry, QwenForward &src_prog,
                                   bool force_skip_ancestor_check,
                                   bool sync_release) {
    if (!nvme_tier_active() || entry.token_span().empty() ||
        entry.continuation.position == 0U) {
      src_prog.release_uma(entry.continuation);
      return;
    }

    // Never spill an obsolete unpinned ancestor whose path is already covered
    // by a strictly longer resident child in entries_.
    if (!force_skip_ancestor_check && !entry.pinned) {
      for (const auto &other : entries_) {
        if (other.identity == entry.identity &&
            prefix_detail::is_strict_prefix(entry.token_span(), entry.page_hashes,
                                            other.token_span(), other.page_hashes)) {
          src_prog.release_uma(entry.continuation);
          return;
        }
      }
    }

    const std::string nvme_id = nvme_compat_identity_.empty()
                                    ? entry.identity
                                    : nvme_compat_identity_;
    const std::uint64_t session_key =
        NvmeKvTier::compute_content_session_key(nvme_id, entry.token_span());

    // Deduplicate any older cold archive for the exact same (identity, tokens)
    // or content session_key.
    for (std::size_t i = cold_sessions_.size(); i-- > 0;) {
      const auto &c = cold_sessions_[i];
      const bool same_entry =
          (c.session_key == session_key) ||
          (c.prompt_hash == entry.prompt_hash &&
           c.token_span().size() == entry.token_span().size() &&
           cold_identity_matches(c, entry.identity) &&
           std::ranges::equal(c.token_span(), entry.token_span()));
      if (!same_entry) {
        continue;
      }
      const std::uint64_t old_key = c.session_key;
      if (is_cold_write_in_flight(old_key)) {
        flush_cold_writes();
      }
      if (auto pit = pending_cold_writes_.find(old_key);
          pit != pending_cold_writes_.end()) {
        if (pit->second.valid()) {
          try {
            (void)pit->second.get();
          } catch (...) {
          }
        }
        pending_cold_writes_.erase(pit);
      }
      if (old_key != session_key) {
        (void)nvme_tier_->remove_session(old_key, c.rope_scaling_mode,
                                         c.rope_yarn_factor);
      }
      erase_cold_session_at(i);
    }

    ColdSessionEntry meta;
    meta.session_key = session_key;
    meta.identity = entry.identity;
    meta.compat_identity = nvme_id;
    meta.tokens.assign(entry.token_span().begin(), entry.token_span().end());
    meta.page_hashes = entry.page_hashes;
    meta.prompt_hash = entry.prompt_hash;
    meta.sampled_key = entry.sampled_key;
    meta.sampled_token = entry.sampled_token;
    meta.has_anchor_logits = entry.has_anchor_logits;
    meta.has_mtp = entry.mtp.has_value() && static_cast<bool>(serialize_mtp_fn_);
    meta.last_access_tick = ++clock_tick_;
    meta.last_access_unix_ms = prefix_detail::prefix_unix_now_ms();
    meta.rope_scaling_mode = entry.rope_scaling_mode;
    meta.rope_yarn_factor = entry.rope_yarn_factor;
    meta.session_id_hash = entry.session_id_hash;
    meta.kind = entry.kind;
    meta.pinned = entry.pinned;

    const std::size_t new_cold_idx = cold_sessions_.size();
    cold_index_by_key_[session_key] = new_cold_idx;
    radix_insert_cold(session_key, meta.page_hashes);
    cold_sessions_.push_back(std::move(meta));

    auto user_metadata = serialize_archive_metadata(entry);
    ArchiveJob job{
        .entry = std::move(entry),
        .src_prog = &src_prog,
        .session_key = session_key,
        .nvme_identity = nvme_id,
        .user_metadata = std::move(user_metadata),
    };

    src_prog.drain_uma_checkpoint_sync();
    if (sync_release) {
      execute_archive_job(job);
      src_prog.release_uma(job.entry.continuation);
      return;
    }

    src_prog.drain_uma_checkpoint_sync();
    ensure_archive_worker_started();
    {
      std::scoped_lock lock(archive_mutex_);
      in_flight_archive_keys_.insert(session_key);
      archive_queue_.push_back(std::move(job));
    }
    archive_cv_.notify_one();
  }

  template <class SlotProgramFn>
  void release_entry(std::size_t index, SlotProgramFn &&program_at,
                     bool update_aging, bool allow_nvme_archive = false,
                     bool sync_release = false,
                     bool force_skip_ancestor_check = false,
                     prefix_detail::PayloadLock *cache_lock = nullptr) {
    Entry removed = std::move(entries_.at(index));
    if (removed.pinned)
      total_pinned_bytes_ -= removed.non_kv_bytes;
    if (update_aging) {
      clock_aging_ = std::max(clock_aging_, raw_gdsf_priority(removed));
    }
    radix_erase_hot(removed.id, removed.page_hashes);
    entry_index_by_id_.erase(removed.id);
    entries_.erase(entries_.begin() + std::ptrdiff_t(index));
    for (std::size_t k = index; k < entries_.size(); ++k) {
      entry_index_by_id_[entries_[k].id] = k;
    }

    if (total_non_kv_bytes_ >= removed.non_kv_bytes)
      total_non_kv_bytes_ -= removed.non_kv_bytes;
    else
      total_non_kv_bytes_ = 0;
    visit_continuation_kv_pages(removed.continuation, [&](auto pages) {
      release_page_accounting(removed.kv_allocator_id, pages,
                              removed.kv_page_bytes_all_layers, removed.pinned);
    });
    if (removed.mtp) {
      release_page_accounting(removed.mtp->kv_allocator_id(),
                              removed.mtp->kv_pages,
                              removed.mtp->kv_page_bytes, removed.pinned);
    }

    QwenForward &src_prog = program_at(removed.source_slot);
    if (allow_nvme_archive && nvme_tier_active() &&
        !touch_and_check_already_cold(removed, prefix_detail::prefix_unix_now_ms())) {
      archive_entry_to_nvme_async(std::move(removed), src_prog,
                                  force_skip_ancestor_check, sync_release);
      return;
    }
    // The entry is already invisible to metadata readers. The payload gate
    // still serializes releasing its pages and slab with restore and reclaim.
    auto &spare = removed.kind == PrefixCheckpointKind::PostDecode &&
                          removed.tokens.capacity() == kMaxSpareCheckpointTokens
                      ? spare_post_decode_tokens_ : spare_checkpoint_tokens_;
    if (removed.tokens.capacity() <= kMaxSpareCheckpointTokens &&
        removed.tokens.capacity() > spare.capacity()) {
      spare.swap(removed.tokens);
      spare.clear();
    }
    prefix_detail::PayloadLock::Unlocked unlocked(
        cache_lock, "checkpoint_retire", removed.continuation.slab_bytes);
    {
      auto retired = std::move(removed);
      src_prog.release_uma(retired.continuation);
      unlocked.finish_phase("release_continuation");
      if (prefix_detail::prefix_lease_trace_enabled()) {
        std::vector<std::uint32_t>().swap(retired.tokens);
        retired.token_owner.reset();
        unlocked.finish_phase("destroy_checkpoint_tokens");
      }
    }
    unlocked.finish_phase("destroy_checkpoint_metadata");
  }

  template <class SlotProgramFn>
  bool evict_best_victim(SlotProgramFn &&program_at, bool allow_pinned,
                         bool sync_release = false,
                         bool allow_nvme_archive = true,
                         prefix_detail::PayloadLock *cache_lock = nullptr) {
    bool is_ancestor = false;
    const std::size_t idx =
        select_victim_index(allow_pinned, std::nullopt, false, &is_ancestor);
    if (idx >= entries_.size())
      return false;
    if (is_ancestor) {
      ++hit_telemetry_.ancestor_evictions;
      // Pass 1: skip NVMe spill for obsolete superseded ancestors!
      release_entry(idx, program_at, false, /*allow_nvme_archive=*/false,
                    /*sync_release=*/true,
                    /*force_skip_ancestor_check=*/false, cache_lock);
      return true;
    }
    record_wakman_eviction(idx);
    release_entry(idx, program_at, true, allow_nvme_archive, sync_release,
                  /*force_skip_ancestor_check=*/false, cache_lock);
    return true;
  }

  std::uint64_t budget_bytes_ = 0;
  std::uint64_t guaranteed_floor_bytes_ = 0;
  std::uint64_t shared_pinned_max_bytes_ = 0;
  bool spill_inactive_shared_pinned_on_soft_pressure_ = false;
  std::function<std::uint64_t()> elastic_headroom_fn_{};
  bool strict_budget_cap_ = false;
  std::size_t max_unpinned_entries_ = 0;
  bool explicit_max_unpinned_ = false;
  std::uint64_t next_id_ = 0;
  std::uint64_t last_inserted_id_ = 0;
  std::uint64_t clock_tick_ = 0;
  double clock_aging_ = 0.0;
  std::uint64_t total_non_kv_bytes_ = 0;
  std::uint64_t total_unique_kv_bytes_ = 0;
  std::uint64_t total_pinned_bytes_ = 0;
  std::map<std::pair<const void *, std::uint32_t>, RetainedPage>
      retained_kv_pages_;
  // WAKMan initial policy weights: balanced CostGDSF + LRU + LFU.
  std::array<double, 3> expert_weights_{0.35, 0.25, 0.40};
  std::deque<GhostRecord> ghosts_;
  // KVSET Mattson stack-distance histogram.
  std::deque<std::uint64_t> mattson_stack_;
  std::array<std::uint64_t, 4> mrc_hist_{};
  std::uint64_t mrc_total_lookups_ = 0;

  std::vector<Entry> entries_;
  static constexpr std::size_t kMaxSpareCheckpointTokens = 128U * 1024U;
  std::vector<std::uint32_t> spare_checkpoint_tokens_;
  // The decode frontier grows across turns. Give it a stable capacity so its
  // retired buffer fits its successor without reallocating on the owner thread.
  std::vector<std::uint32_t> spare_post_decode_tokens_;
  std::unordered_map<std::uint64_t, std::size_t> entry_index_by_id_;
  RadixNode radix_root_;
  SessionStateTable session_states_;
  struct RecentPromptPages {
    std::vector<std::uint64_t> page_hashes;
  };
  std::array<RecentPromptPages, kGlobalRecentPromptRingCap>
      global_recent_prompts_{};
  std::size_t global_recent_prompt_count_ = 0U;
  std::size_t global_recent_prompt_cursor_ = 0U;
  HitTelemetry hit_telemetry_{};

  [[nodiscard]] bool entry_has_unrecoverable_kv_hole(
      const Entry &e) const noexcept {
    if (e.continuation.dense_history || e.continuation.position == 0U) {
      return false;
    }
    const std::size_t expected_pages =
        (std::size_t(e.continuation.position) + 63U) / 64U;
    const std::size_t active_pages = e.continuation.kv_pages.size();
    if (active_pages >= expected_pages) {
      return false;
    }
    std::size_t backed_cold_pages = 0U;
    for (const auto &s : e.continuation.kv_evicted_summaries) {
      if (s.original_rope_pos >= e.continuation.position) {
        continue;
      }
      if (s.is_l1_parked) {
        const bool in_l1 = std::any_of(
            e.continuation.kv_l1_parked_pages.begin(),
            e.continuation.kv_l1_parked_pages.end(),
            [&](const KvParkedPage &pk) {
              return pk.meta.original_rope_pos == s.original_rope_pos &&
                     pk.physical_slot != UINT32_MAX;
            });
        if (in_l1) {
          ++backed_cold_pages;
        }
      } else if (s.nvme_handle.valid() && nvme_tier_active() &&
                 nvme_tier_->is_page_handle_valid(s.nvme_handle)) {
        ++backed_cold_pages;
      }
    }
    return (active_pages + backed_cold_pages) < expected_pages;
  }

  std::atomic<bool> has_inflight_producers_{false};
  std::vector<InFlightPrefillAnchor> inflight_producers_;
  std::size_t dense_budget_pages_ = 0;
  NvmeKvTier *nvme_tier_ = nullptr;
  SerializeMtpFn serialize_mtp_fn_{};
  std::string nvme_compat_identity_;
  bool online_mirror_shared_pinned_ = true;
  std::uint64_t cold_session_restores_total_ = 0;
  std::vector<ColdSessionEntry> cold_sessions_;
  std::unordered_map<std::uint64_t, std::size_t> cold_index_by_key_;
  std::unordered_map<std::uint64_t, std::future<bool>> pending_cold_writes_;

  // Dedicated background cold-spill worker holding UMA leases until disk I/O
  // completes (zero main-thread serialization stall).
  mutable std::mutex archive_mutex_;
  std::condition_variable archive_cv_;
  std::condition_variable archive_idle_cv_;
  std::deque<ArchiveJob> archive_queue_;
  std::unordered_set<std::uint64_t> in_flight_archive_keys_;
  std::vector<CompletedArchive> completed_archives_;
  std::size_t archive_in_flight_ = 0;
  bool archive_stopping_ = false;
  std::thread archive_worker_;
};

} // namespace omlx::m5::detail
