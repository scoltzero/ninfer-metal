#include "omlx_m5/gpu_arbiter.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace omlx::m5 {

namespace {

bool is_hard_aborted(const std::atomic<std::uint8_t> *cancel_flags,
                     std::uint8_t mask) noexcept {
  return cancel_flags != nullptr &&
         (cancel_flags->load(std::memory_order_acquire) & mask) != 0U;
}

ModelScaleProfile sanitize_profile(ModelScaleProfile profile) noexcept {
  if (!std::isfinite(profile.target_slice_ms) || profile.target_slice_ms <= 0.0) {
    profile.target_slice_ms = 35.0;
  } else {
    profile.target_slice_ms = std::clamp(profile.target_slice_ms, 5.0, 250.0);
  }
  if (!std::isfinite(profile.fair_share_weight) ||
      profile.fair_share_weight < 0.1) {
    profile.fair_share_weight = 0.1;
  }
  return profile;
}

} // namespace

GpuExecutionArbiter::Lease::Lease(
    GpuExecutionArbiter *arbiter, std::uint32_t client_id, GpuWorkTier tier,
    double estimated_ms,
    std::chrono::steady_clock::time_point acquired_at) noexcept
    : arbiter_(arbiter),
      client_id_(client_id),
      tier_(tier),
      estimated_ms_(estimated_ms),
      acquired_at_(acquired_at) {}

GpuExecutionArbiter::Lease
GpuExecutionArbiter::Lease::make_cancelled() noexcept {
  Lease lease;
  lease.cancelled_ = true;
  return lease;
}

GpuExecutionArbiter::Lease::Lease(Lease &&other) noexcept
    : arbiter_(std::exchange(other.arbiter_, nullptr)),
      client_id_(other.client_id_),
      tier_(other.tier_),
      estimated_ms_(other.estimated_ms_),
      recorded_gpu_ms_(other.recorded_gpu_ms_),
      acquired_at_(other.acquired_at_),
      cancelled_(other.cancelled_) {
  other.cancelled_ = false;
}

GpuExecutionArbiter::Lease &
GpuExecutionArbiter::Lease::operator=(Lease &&other) noexcept {
  if (this != &other) {
    release_if_held();
    arbiter_ = std::exchange(other.arbiter_, nullptr);
    client_id_ = other.client_id_;
    tier_ = other.tier_;
    estimated_ms_ = other.estimated_ms_;
    recorded_gpu_ms_ = other.recorded_gpu_ms_;
    acquired_at_ = other.acquired_at_;
    cancelled_ = other.cancelled_;
    other.cancelled_ = false;
  }
  return *this;
}

GpuExecutionArbiter::Lease::~Lease() { release_if_held(); }

void GpuExecutionArbiter::Lease::record_gpu_ms(double gpu_ms) noexcept {
  if (std::isfinite(gpu_ms) && gpu_ms >= 0.0) {
    recorded_gpu_ms_ = gpu_ms;
  }
}

void GpuExecutionArbiter::Lease::release_if_held() noexcept {
  GpuExecutionArbiter *arb = std::exchange(arbiter_, nullptr);
  if (arb == nullptr) {
    return;
  }
  double actual_ms = recorded_gpu_ms_;
  if (actual_ms < 0.0) {
    const auto elapsed = std::chrono::steady_clock::now() - acquired_at_;
    const double wall_ms =
        std::chrono::duration<double, std::milli>(elapsed).count();
    actual_ms = (wall_ms > 0.0) ? wall_ms : std::max(0.0, estimated_ms_);
  }
  arb->release(client_id_, tier_, actual_ms);
}

std::uint32_t GpuExecutionArbiter::register_model(std::string model_id,
                                                  ModelScaleProfile profile) {
  std::scoped_lock lock(mu_);
  const std::uint32_t id = next_client_id_++;
  ClientState state{};
  state.id = id;
  state.model_id = std::move(model_id);
  state.profile = sanitize_profile(profile);
  state.active = false;
  state.virtual_time_ms = min_active_virtual_time_locked();
  clients_.emplace(id, std::move(state));
  registered_models_.fetch_add(1U, std::memory_order_release);
  return id;
}

void GpuExecutionArbiter::unregister_model(std::uint32_t client_id) {
  std::scoped_lock lock(mu_);
  const auto it = clients_.find(client_id);
  if (it != clients_.end()) {
    if (it->second.active) {
      const auto prev = active_models_.load(std::memory_order_relaxed);
      if (prev > 0U) {
        active_models_.store(prev - 1U, std::memory_order_release);
      }
    }
    clients_.erase(it);
    const auto prev_reg = registered_models_.load(std::memory_order_relaxed);
    if (prev_reg > 0U) {
      registered_models_.store(prev_reg - 1U, std::memory_order_release);
    }
  }
  if (burst_owner_client_id_ == client_id) {
    burst_owner_client_id_ = 0;
    burst_accum_ms_ = 0.0;
    burst_budget_ms_ = 0.0;
  }
  if (gpu_busy_ && holder_client_id_ == client_id) {
    gpu_busy_ = false;
    holder_client_id_ = 0;
    grant_next_waiter_locked();
  }
  cv_.notify_all();
}

void GpuExecutionArbiter::set_model_active(std::uint32_t client_id,
                                           bool has_active_requests) {
  std::scoped_lock lock(mu_);
  const auto it = clients_.find(client_id);
  if (it == clients_.end() || it->second.active == has_active_requests) {
    return;
  }
  if (has_active_requests) {
    const double floor_vt = min_active_virtual_time_locked();
    if (it->second.virtual_time_ms < floor_vt) {
      it->second.virtual_time_ms = floor_vt;
    }
    it->second.active = true;
    active_models_.fetch_add(1U, std::memory_order_release);
  } else {
    it->second.active = false;
    const auto prev = active_models_.load(std::memory_order_relaxed);
    if (prev > 0U) {
      active_models_.store(prev - 1U, std::memory_order_release);
    }
    if (burst_owner_client_id_ == client_id) {
      burst_owner_client_id_ = 0;
      burst_accum_ms_ = 0.0;
      burst_budget_ms_ = 0.0;
    }
    if (!gpu_busy_ && !waiters_.empty()) {
      grant_next_waiter_locked();
    }
    cv_.notify_all();
  }
}

double
GpuExecutionArbiter::recommended_slice_ms(std::uint32_t client_id) const noexcept {
  std::scoped_lock lock(mu_);
  return client_slice_ms_locked(client_id);
}

GpuExecutionArbiter::Lease GpuExecutionArbiter::acquire(
    std::uint32_t client_id, GpuWorkTier tier, double estimated_ms,
    const std::atomic<std::uint8_t> *cancel_flags) {
  // Zero-lock, zero-wait, zero-overhead fast path when <= 1 model is active.
  if (active_models_.load(std::memory_order_relaxed) <= 1U) {
    return Lease{};
  }
  if (is_hard_aborted(cancel_flags, kHardAbortMask)) {
    return Lease::make_cancelled();
  }

  const auto wait_start = std::chrono::steady_clock::now();
  std::unique_lock lock(mu_);

  if (active_models_.load(std::memory_order_relaxed) <= 1U && !gpu_busy_ &&
      waiters_.empty()) {
    return Lease{};
  }

  const bool can_bypass_burst =
      !gpu_busy_ && (tier == GpuWorkTier::Decode) && (client_id != 0U) &&
      (client_id == burst_owner_client_id_) &&
      (burst_accum_ms_ < burst_budget_ms_) &&
      std::none_of(waiters_.begin(), waiters_.end(), [](const Waiter *w) {
        return w->tier == GpuWorkTier::Prefill &&
               w->prefill_skips >= kMaxPrefillSkips;
      });

  if (!gpu_busy_ && (waiters_.empty() || can_bypass_burst)) {
    if (can_bypass_burst) {
      for (Waiter *w : waiters_) {
        if (w->tier == GpuWorkTier::Prefill) {
          ++w->prefill_skips;
        }
      }
    } else if (tier == GpuWorkTier::Decode) {
      if (burst_owner_client_id_ != client_id ||
          burst_accum_ms_ >= burst_budget_ms_) {
        burst_owner_client_id_ = client_id;
        burst_accum_ms_ = 0.0;
        burst_budget_ms_ = client_slice_ms_locked(client_id);
      }
    } else {
      burst_owner_client_id_ = 0;
      burst_accum_ms_ = 0.0;
      burst_budget_ms_ = 0.0;
    }
    gpu_busy_ = true;
    holder_client_id_ = client_id;
    total_grants_.fetch_add(1U, std::memory_order_relaxed);
    return Lease(this, client_id, tier, estimated_ms,
                 std::chrono::steady_clock::now());
  }

  Waiter self{};
  self.ticket = next_ticket_++;
  self.client_id = client_id;
  self.tier = tier;
  waiters_.push_back(&self);

  const auto ready_or_cancelled = [&]() {
    return self.granted || is_hard_aborted(cancel_flags, kHardAbortMask);
  };

  if (cancel_flags == nullptr) {
    cv_.wait(lock, ready_or_cancelled);
  } else {
    while (!ready_or_cancelled()) {
      cv_.wait_for(lock, std::chrono::milliseconds(5), ready_or_cancelled);
    }
  }

  const auto now = std::chrono::steady_clock::now();
  const auto waited_ns =
      std::chrono::duration_cast<std::chrono::nanoseconds>(now - wait_start)
          .count();
  if (waited_ns > 0) {
    total_wait_ns_.fetch_add(static_cast<std::uint64_t>(waited_ns),
                             std::memory_order_relaxed);
  }

  if (!self.granted || is_hard_aborted(cancel_flags, kHardAbortMask)) {
    if (!self.granted) {
      const auto it = std::find(waiters_.begin(), waiters_.end(), &self);
      if (it != waiters_.end()) {
        waiters_.erase(it);
      }
    } else if (gpu_busy_ && holder_client_id_ == client_id) {
      gpu_busy_ = false;
      holder_client_id_ = 0;
    }
    if (!gpu_busy_ && !waiters_.empty()) {
      grant_next_waiter_locked();
      cv_.notify_all();
    }
    return Lease::make_cancelled();
  }

  total_grants_.fetch_add(1U, std::memory_order_relaxed);
  return Lease(this, client_id, tier, estimated_ms, now);
}

void GpuExecutionArbiter::release(std::uint32_t client_id, GpuWorkTier tier,
                                  double actual_gpu_ms) {
  std::scoped_lock lock(mu_);
  const double safe_ms =
      (std::isfinite(actual_gpu_ms) && actual_gpu_ms > 0.0) ? actual_gpu_ms
                                                            : 0.0;
  if (const auto it = clients_.find(client_id); it != clients_.end()) {
    const double weight = std::max(0.1, it->second.profile.fair_share_weight);
    it->second.virtual_time_ms += safe_ms / weight;
  }

  if (tier == GpuWorkTier::Decode && burst_owner_client_id_ == client_id) {
    burst_accum_ms_ += safe_ms;
  } else if (tier == GpuWorkTier::Prefill) {
    burst_owner_client_id_ = 0;
    burst_accum_ms_ = 0.0;
    burst_budget_ms_ = 0.0;
  }

  if (gpu_busy_ && holder_client_id_ == client_id) {
    gpu_busy_ = false;
    holder_client_id_ = 0;
  }
  if (!gpu_busy_ && !waiters_.empty()) {
    grant_next_waiter_locked();
  }
  cv_.notify_all();
}

double GpuExecutionArbiter::min_active_virtual_time_locked() const noexcept {
  double best = std::numeric_limits<double>::infinity();
  for (const auto &[id, state] : clients_) {
    (void)id;
    if (state.active && state.virtual_time_ms < best) {
      best = state.virtual_time_ms;
    }
  }
  return std::isfinite(best) ? best : 0.0;
}

double GpuExecutionArbiter::client_virtual_time_locked(
    std::uint32_t client_id) const noexcept {
  const auto it = clients_.find(client_id);
  return (it != clients_.end()) ? it->second.virtual_time_ms : 0.0;
}

double GpuExecutionArbiter::client_slice_ms_locked(
    std::uint32_t client_id) const noexcept {
  const auto it = clients_.find(client_id);
  return (it != clients_.end()) ? it->second.profile.target_slice_ms : 35.0;
}

void GpuExecutionArbiter::grant_next_waiter_locked() noexcept {
  if (waiters_.empty()) {
    return;
  }

  auto pick_best = [&](auto predicate) -> std::deque<Waiter *>::iterator {
    auto best = waiters_.end();
    double best_vt = std::numeric_limits<double>::infinity();
    std::uint64_t best_ticket = std::numeric_limits<std::uint64_t>::max();
    for (auto it = waiters_.begin(); it != waiters_.end(); ++it) {
      Waiter *w = *it;
      if (!predicate(*w)) {
        continue;
      }
      const double vt = client_virtual_time_locked(w->client_id);
      if (vt < best_vt || (vt == best_vt && w->ticket < best_ticket)) {
        best = it;
        best_vt = vt;
        best_ticket = w->ticket;
      }
    }
    return best;
  };

  // 1. Anti-starvation: any Prefill skipped >= kMaxPrefillSkips times wins immediately.
  auto chosen = pick_best([](const Waiter &w) {
    return w.tier == GpuWorkTier::Prefill && w.prefill_skips >= kMaxPrefillSkips;
  });

  // 2. Micro-Burst SLC locality: keep current Decode owner running within target_slice_ms.
  if (chosen == waiters_.end() && burst_owner_client_id_ != 0U &&
      burst_accum_ms_ < burst_budget_ms_) {
    chosen = pick_best([&](const Waiter &w) {
      return w.tier == GpuWorkTier::Decode &&
             w.client_id == burst_owner_client_id_;
    });
  }

  // 3. Priority: Decode > Prefill, broken by lowest DRR virtual time.
  if (chosen == waiters_.end()) {
    chosen = pick_best([](const Waiter &w) {
      return w.tier == GpuWorkTier::Decode;
    });
  }

  // 4. Otherwise pick lowest-DRR Prefill.
  if (chosen == waiters_.end()) {
    chosen = pick_best([](const Waiter &) { return true; });
  }

  Waiter *winner = *chosen;
  waiters_.erase(chosen);

  if (winner->tier == GpuWorkTier::Decode) {
    for (Waiter *w : waiters_) {
      if (w->tier == GpuWorkTier::Prefill) {
        ++w->prefill_skips;
      }
    }
    if (burst_owner_client_id_ != winner->client_id ||
        burst_accum_ms_ >= burst_budget_ms_) {
      burst_owner_client_id_ = winner->client_id;
      burst_accum_ms_ = 0.0;
      burst_budget_ms_ = client_slice_ms_locked(winner->client_id);
    }
  } else {
    burst_owner_client_id_ = 0;
    burst_accum_ms_ = 0.0;
    burst_budget_ms_ = 0.0;
  }

  winner->granted = true;
  gpu_busy_ = true;
  holder_client_id_ = winner->client_id;
}

} // namespace omlx::m5
