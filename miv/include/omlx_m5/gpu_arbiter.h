#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>

namespace omlx::m5 {

enum class GpuWorkTier : std::uint8_t {
  Decode = 0,
  Prefill = 1,
};

struct ModelScaleProfile {
  std::uint64_t resident_weight_bytes = 0;
  std::uint64_t active_weight_bytes_per_step = 0;
  double target_slice_ms = 35.0;
  double fair_share_weight = 1.0;
};

class GpuExecutionArbiter final {
public:
  class Lease final {
  public:
    Lease() noexcept = default;
    Lease(const Lease &) = delete;
    Lease &operator=(const Lease &) = delete;
    Lease(Lease &&other) noexcept;
    Lease &operator=(Lease &&other) noexcept;
    ~Lease();

    void record_gpu_ms(double gpu_ms) noexcept;
    [[nodiscard]] bool cancelled() const noexcept { return cancelled_; }
    explicit operator bool() const noexcept { return !cancelled_; }

  private:
    friend class GpuExecutionArbiter;

    Lease(GpuExecutionArbiter *arbiter, std::uint32_t client_id,
          GpuWorkTier tier, double estimated_ms,
          std::chrono::steady_clock::time_point acquired_at) noexcept;
    static Lease make_cancelled() noexcept;
    void release_if_held() noexcept;

    GpuExecutionArbiter *arbiter_ = nullptr;
    std::uint32_t client_id_ = 0;
    GpuWorkTier tier_ = GpuWorkTier::Decode;
    double estimated_ms_ = 0.0;
    double recorded_gpu_ms_ = -1.0;
    std::chrono::steady_clock::time_point acquired_at_{};
    bool cancelled_ = false;
  };

  GpuExecutionArbiter() = default;
  ~GpuExecutionArbiter() = default;
  GpuExecutionArbiter(const GpuExecutionArbiter &) = delete;
  GpuExecutionArbiter &operator=(const GpuExecutionArbiter &) = delete;

  std::uint32_t register_model(std::string model_id, ModelScaleProfile profile);
  void unregister_model(std::uint32_t client_id);
  void set_model_active(std::uint32_t client_id, bool has_active_requests);

  [[nodiscard]] std::uint32_t active_model_count() const noexcept {
    return active_models_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint32_t registered_model_count() const noexcept {
    return registered_models_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] double recommended_slice_ms(std::uint32_t client_id) const noexcept;

  // Zero-lock fast path when active_models_ <= 1: returns no-op Lease immediately.
  [[nodiscard]] Lease acquire(
      std::uint32_t client_id,
      GpuWorkTier tier,
      double estimated_ms,
      const std::atomic<std::uint8_t> *cancel_flags = nullptr);

  [[nodiscard]] double total_wait_seconds() const noexcept {
    return static_cast<double>(total_wait_ns_.load(std::memory_order_relaxed)) *
           1e-9;
  }
  [[nodiscard]] std::uint64_t total_grants() const noexcept {
    return total_grants_.load(std::memory_order_relaxed);
  }

private:
  struct ClientState {
    std::uint32_t id = 0;
    std::string model_id;
    ModelScaleProfile profile{};
    bool active = false;
    double virtual_time_ms = 0.0;
  };

  struct Waiter {
    std::uint64_t ticket = 0;
    std::uint32_t client_id = 0;
    GpuWorkTier tier = GpuWorkTier::Decode;
    std::uint32_t prefill_skips = 0;
    bool granted = false;
  };

  static constexpr std::uint32_t kMaxPrefillSkips = 6;
  static constexpr std::uint8_t kHardAbortMask = 0x02U;

  void release(std::uint32_t client_id, GpuWorkTier tier, double actual_gpu_ms);
  double min_active_virtual_time_locked() const noexcept;
  double client_virtual_time_locked(std::uint32_t client_id) const noexcept;
  double client_slice_ms_locked(std::uint32_t client_id) const noexcept;
  void grant_next_waiter_locked() noexcept;

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::atomic<std::uint32_t> active_models_{0};
  std::atomic<std::uint32_t> registered_models_{0};
  std::atomic<std::uint64_t> total_wait_ns_{0};
  std::atomic<std::uint64_t> total_grants_{0};

  std::uint32_t next_client_id_ = 1;
  std::uint64_t next_ticket_ = 1;
  std::unordered_map<std::uint32_t, ClientState> clients_;

  bool gpu_busy_ = false;
  std::uint32_t holder_client_id_ = 0;
  std::uint32_t burst_owner_client_id_ = 0;
  double burst_accum_ms_ = 0.0;
  double burst_budget_ms_ = 0.0;
  std::deque<Waiter *> waiters_;
};

} // namespace omlx::m5
