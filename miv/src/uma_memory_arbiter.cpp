#include "omlx_m5/uma_memory_arbiter.h"

#ifdef __APPLE__
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace omlx::m5 {

std::uint64_t detect_physical_memory_bytes() noexcept {
#ifdef __APPLE__
  std::uint64_t memsize = 0;
  std::size_t len = sizeof(memsize);
  if (::sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0 &&
      memsize > 0ULL) {
    return memsize;
  }
#endif
  return 0ULL;
}

std::uint64_t compute_default_uma_memory_budget_bytes(
    std::uint64_t phys_bytes, std::uint64_t recommended_ws_bytes) noexcept {
  if (phys_bytes == 0ULL) {
    return 0ULL;
  }
  const std::uint64_t phys_gib = phys_bytes / (1ULL << 30);
  double ratio = 0.81;
  if (phys_gib <= 24ULL) {
    ratio = 0.65;
  } else if (phys_gib <= 36ULL) {
    ratio = 0.72;
  } else if (phys_gib <= 48ULL) {
    ratio = 0.75;
  } else if (phys_gib <= 64ULL) {
    ratio = 0.78;
  }
  const auto tiered =
      static_cast<std::uint64_t>(static_cast<double>(phys_bytes) * ratio);
  if (recommended_ws_bytes > 0ULL) {
    return std::min(tiered, recommended_ws_bytes);
  }
  return tiered;
}

std::uint64_t default_uma_memory_budget_bytes() noexcept {
  return compute_default_uma_memory_budget_bytes(detect_physical_memory_bytes());
}

std::uint64_t process_physical_footprint_bytes() noexcept {
#ifdef __APPLE__
  task_vm_info_data_t vm_info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (::task_info(::mach_task_self(), TASK_VM_INFO,
                  reinterpret_cast<task_info_t>(&vm_info),
                  &count) == KERN_SUCCESS) {
    return static_cast<std::uint64_t>(vm_info.phys_footprint);
  }
#endif
  return 0ULL;
}

UmaMemoryArbiter::PinnedReservation::PinnedReservation(
    UmaMemoryArbiter *arbiter, std::uint64_t bytes, bool granted) noexcept
    : arbiter_(arbiter), bytes_(bytes), granted_(granted) {}

UmaMemoryArbiter::PinnedReservation::PinnedReservation(
    PinnedReservation &&other) noexcept
    : arbiter_(std::exchange(other.arbiter_, nullptr)),
      bytes_(std::exchange(other.bytes_, 0ULL)),
      granted_(std::exchange(other.granted_, false)) {}

UmaMemoryArbiter::PinnedReservation &
UmaMemoryArbiter::PinnedReservation::operator=(
    PinnedReservation &&other) noexcept {
  if (this != &other) {
    release();
    arbiter_ = std::exchange(other.arbiter_, nullptr);
    bytes_ = std::exchange(other.bytes_, 0ULL);
    granted_ = std::exchange(other.granted_, false);
  }
  return *this;
}

UmaMemoryArbiter::PinnedReservation::~PinnedReservation() { release(); }

void UmaMemoryArbiter::PinnedReservation::release() noexcept {
  UmaMemoryArbiter *arb = std::exchange(arbiter_, nullptr);
  const std::uint64_t b = std::exchange(bytes_, 0ULL);
  const bool was_granted = std::exchange(granted_, false);
  if (arb != nullptr && was_granted && b > 0ULL) {
    arb->release_transient_pinned(b);
  }
}

UmaMemoryArbiter::UmaMemoryArbiter(std::uint64_t total_budget_bytes,
                                   double high_watermark_ratio,
                                   double low_watermark_ratio)
    : physical_ram_bytes_(detect_physical_memory_bytes()) {
  total_budget_bytes_ = (total_budget_bytes > 0ULL)
                            ? total_budget_bytes
                            : default_uma_memory_budget_bytes();
  if (total_budget_bytes_ == 0ULL) {
    total_budget_bytes_ = 16ULL << 30;
  }
  const double hi =
      std::isfinite(high_watermark_ratio)
          ? std::clamp(high_watermark_ratio, 0.50, 0.98)
          : 0.85;
  const double lo =
      std::isfinite(low_watermark_ratio)
          ? std::clamp(low_watermark_ratio, 0.35, std::max(0.35, hi - 0.02))
          : 0.75;
  high_watermark_bytes_ = static_cast<std::uint64_t>(
      static_cast<double>(total_budget_bytes_) * hi);
  low_watermark_bytes_ = static_cast<std::uint64_t>(
      static_cast<double>(total_budget_bytes_) * lo);
  if (low_watermark_bytes_ > high_watermark_bytes_) {
    low_watermark_bytes_ = high_watermark_bytes_;
  }
  drain_thread_ = std::thread([this] { drain_worker_loop(); });
}

UmaMemoryArbiter::~UmaMemoryArbiter() {
  {
    std::scoped_lock lock(drain_mu_);
    stopping_ = true;
  }
  drain_cv_.notify_all();
  if (drain_thread_.joinable()) {
    drain_thread_.join();
  }
}

std::uint32_t UmaMemoryArbiter::register_client(
    std::string client_name, UmaMemoryClientCallbacks callbacks) {
  auto entry = std::make_shared<ClientEntry>();
  entry->name = std::move(client_name);
  entry->callbacks = std::move(callbacks);
  std::uint32_t id = 0;
  {
    std::scoped_lock lock(mu_);
    id = next_client_id_++;
    entry->id = id;
    clients_.emplace(id, std::move(entry));
    registered_clients_.fetch_add(1U, std::memory_order_release);
  }
  return id;
}

void UmaMemoryArbiter::unregister_client(std::uint32_t client_id) {
  std::scoped_lock lock(mu_);
  const auto it = clients_.find(client_id);
  if (it != clients_.end()) {
    clients_.erase(it);
    const auto prev = registered_clients_.load(std::memory_order_relaxed);
    if (prev > 0U) {
      registered_clients_.store(prev - 1U, std::memory_order_release);
    }
  }
}

void UmaMemoryArbiter::release_transient_pinned(std::uint64_t bytes) noexcept {
  std::uint64_t cur = transient_pinned_bytes_.load(std::memory_order_relaxed);
  for (;;) {
    const std::uint64_t next = (cur > bytes) ? (cur - bytes) : 0ULL;
    if (transient_pinned_bytes_.compare_exchange_weak(
            cur, next, std::memory_order_release, std::memory_order_relaxed)) {
      break;
    }
  }
}

UmaMemorySnapshot UmaMemoryArbiter::snapshot() const noexcept {
  return snapshot_with_transient(
      transient_pinned_bytes_.load(std::memory_order_acquire));
}

UmaMemorySnapshot UmaMemoryArbiter::snapshot_with_transient(
    std::uint64_t transient) const noexcept {
  std::vector<std::shared_ptr<const ClientEntry>> local_clients;
  {
    std::scoped_lock lock(mu_);
    local_clients.reserve(clients_.size());
    for (const auto &[_, ptr] : clients_) {
      local_clients.push_back(ptr);
    }
  }

  std::uint64_t pinned = transient;
  std::uint64_t warm = 0ULL;
  for (const auto &c : local_clients) {
    if (c->callbacks.pinned_bytes) {
      try {
        pinned += c->callbacks.pinned_bytes();
      } catch (...) {
      }
    }
    if (c->callbacks.warm_bytes) {
      try {
        warm += c->callbacks.warm_bytes();
      } catch (...) {
      }
    }
  }

  const std::uint64_t proc_fp = process_physical_footprint_bytes();
  std::uint64_t eff_budget = total_budget_bytes_;
  // Safety guard: if host physical RAM is known and non-tracked allocations push
  // process phys_footprint near 92% of physical RAM, tighten effective headroom
  // when total_budget_bytes_ >= default host scale (never interfere with small
  // synthetic unit-test budgets).
  if (physical_ram_bytes_ > 0ULL && proc_fp > 0ULL &&
      total_budget_bytes_ >= (physical_ram_bytes_ / 2ULL)) {
    const std::uint64_t os_safe_cap = static_cast<std::uint64_t>(
        static_cast<double>(physical_ram_bytes_) * 0.92);
    const std::uint64_t tracked = pinned + warm;
    if (proc_fp > tracked) {
      const std::uint64_t untracked_overhead = proc_fp - tracked;
      const std::uint64_t phys_remaining =
          (os_safe_cap > untracked_overhead)
              ? (os_safe_cap - untracked_overhead)
              : 0ULL;
      eff_budget = std::min(eff_budget, phys_remaining);
    }
  }

  const std::uint64_t used = pinned + warm;
  const std::uint64_t eff_high = std::min(high_watermark_bytes_, eff_budget);
  const std::uint64_t headroom =
      (eff_budget > used) ? (eff_budget - used) : 0ULL;

  UmaMemorySnapshot snap{};
  snap.total_budget_bytes = total_budget_bytes_;
  snap.effective_budget_bytes = eff_budget;
  snap.high_watermark_bytes = eff_high;
  snap.low_watermark_bytes = std::min(low_watermark_bytes_, eff_high);
  snap.pinned_bytes = pinned;
  snap.warm_reclaimable_bytes = warm;
  snap.free_headroom_bytes = headroom;
  snap.process_footprint_bytes = proc_fp;
  snap.above_high_watermark = (warm > 0ULL && used > eff_high);
  return snap;
}

std::uint64_t UmaMemoryArbiter::reclaim_warm(std::uint64_t target_bytes,
                                             bool async_allowed,
                                             std::uint32_t exclude_client_id) {
  if (target_bytes == 0ULL) {
    return 0ULL;
  }

  struct Candidate {
    std::shared_ptr<const ClientEntry> client;
    std::uint64_t warm = 0ULL;
  };
  std::vector<Candidate> candidates;
  {
    std::scoped_lock lock(mu_);
    candidates.reserve(clients_.size());
    for (const auto &[id, ptr] : clients_) {
      if (id == exclude_client_id || !ptr->callbacks.reclaim_warm_bytes) {
        continue;
      }
      candidates.push_back(Candidate{.client = ptr, .warm = 0ULL});
    }
  }
  if (candidates.empty()) {
    return 0ULL;
  }

  for (auto &cand : candidates) {
    if (cand.client->callbacks.warm_bytes) {
      try {
        cand.warm = cand.client->callbacks.warm_bytes();
      } catch (...) {
        cand.warm = 0ULL;
      }
    }
  }
  std::sort(candidates.begin(), candidates.end(),
            [](const Candidate &a, const Candidate &b) {
              return a.warm > b.warm;
            });

  std::uint64_t total_freed = 0ULL;
  for (const auto &cand : candidates) {
    if (total_freed >= target_bytes) {
      break;
    }
    const std::uint64_t rem = target_bytes - total_freed;
    try {
      const std::uint64_t freed =
          cand.client->callbacks.reclaim_warm_bytes(rem, async_allowed);
      total_freed += freed;
    } catch (...) {
    }
  }

  if (total_freed > 0ULL) {
    total_reclaimed_bytes_.fetch_add(total_freed, std::memory_order_relaxed);
  }
  return total_freed;
}

UmaMemoryArbiter::PinnedReservation
UmaMemoryArbiter::reserve_pinned(std::uint64_t bytes,
                                 std::uint32_t exclude_client_id) {
  if (bytes == 0ULL) {
    return PinnedReservation(this, 0ULL, true);
  }

  UmaMemorySnapshot snap = snapshot();
  if (snap.pinned_bytes > snap.effective_budget_bytes ||
      bytes > snap.effective_budget_bytes - snap.pinned_bytes) {
    return PinnedReservation{};
  }

  const std::uint64_t projected =
      snap.pinned_bytes + snap.warm_reclaimable_bytes + bytes;
  if (projected > snap.high_watermark_bytes && snap.warm_reclaimable_bytes > 0ULL) {
    const std::uint64_t target_cap =
        std::max(snap.pinned_bytes + bytes, snap.low_watermark_bytes);
    const std::uint64_t to_reclaim =
        (projected > target_cap) ? (projected - target_cap) : 0ULL;
    if (to_reclaim > 0ULL) {
      reserve_reclaim_events_.fetch_add(1ULL, std::memory_order_relaxed);
      static_cast<void>(
          reclaim_warm(to_reclaim, /*async_allowed=*/false, exclude_client_id));
      snap = snapshot();
    }
  }

  const std::uint64_t after_used =
      snap.pinned_bytes + snap.warm_reclaimable_bytes;
  if (after_used > snap.effective_budget_bytes ||
      bytes > snap.effective_budget_bytes - after_used) {
    // Hard retry reclaiming remaining warm bytes up to exact budget fit.
    const std::uint64_t hard_need =
        (after_used + bytes > snap.effective_budget_bytes)
            ? (after_used + bytes - snap.effective_budget_bytes)
            : 0ULL;
    if (hard_need > 0ULL) {
      static_cast<void>(
          reclaim_warm(hard_need, /*async_allowed=*/false, exclude_client_id));
      snap = snapshot();
    }
  }

  // Reclaim callbacks have completed. Only the reservation CAS must be
  // serialized against other grants and releases.
  auto transient = transient_pinned_bytes_.load(std::memory_order_acquire);
  for (;;) {
    snap = snapshot_with_transient(transient);
    if (snap.pinned_bytes > snap.effective_budget_bytes ||
        bytes > snap.effective_budget_bytes - snap.pinned_bytes) {
      return PinnedReservation{};
    }
    if (transient_pinned_bytes_.compare_exchange_weak(
            transient, transient + bytes, std::memory_order_acq_rel,
            std::memory_order_acquire)) {
      return PinnedReservation(this, bytes, true);
    }
  }
}

std::uint64_t
UmaMemoryArbiter::drain_if_above_high_watermark_sync(bool async_allowed) {
  const UmaMemorySnapshot snap = snapshot();
  if (!snap.above_high_watermark || snap.warm_reclaimable_bytes == 0ULL) {
    return 0ULL;
  }
  const std::uint64_t used = snap.pinned_bytes + snap.warm_reclaimable_bytes;
  const std::uint64_t target_total =
      std::max(snap.pinned_bytes, snap.low_watermark_bytes);
  if (used <= target_total) {
    return 0ULL;
  }
  high_watermark_drains_.fetch_add(1ULL, std::memory_order_relaxed);
  return reclaim_warm(used - target_total, async_allowed);
}

void UmaMemoryArbiter::notify_usage_changed() noexcept {
  {
    std::scoped_lock lock(drain_mu_);
    if (stopping_) {
      return;
    }
    drain_requested_ = true;
  }
  drain_cv_.notify_one();
}

void UmaMemoryArbiter::drain_worker_loop() {
  std::unique_lock lock(drain_mu_);
  for (;;) {
    drain_cv_.wait(lock, [this] { return stopping_ || drain_requested_; });
    if (stopping_) {
      break;
    }
    drain_requested_ = false;
    lock.unlock();
    try {
      static_cast<void>(
          drain_if_above_high_watermark_sync(/*async_allowed=*/true));
    } catch (...) {
    }
    lock.lock();
  }
}

} // namespace omlx::m5
