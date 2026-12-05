#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

namespace omlx::m5 {

// Queries total physical RAM via sysctl hw.memsize on Apple Silicon.
[[nodiscard]] std::uint64_t detect_physical_memory_bytes() noexcept;

// Computes tiered default safe UMA memory cap from physical RAM
// (<=24 GiB: 65%, <=36 GiB: 72%, <=48 GiB: 75%, <=64 GiB: 78%, >64 GiB: 81%),
// optionally capped by Metal recommendedMaxWorkingSetSize when provided.
[[nodiscard]] std::uint64_t compute_default_uma_memory_budget_bytes(
    std::uint64_t phys_bytes,
    std::uint64_t recommended_ws_bytes = 0) noexcept;

// Computes default safe UMA memory cap for this host's physical RAM.
[[nodiscard]] std::uint64_t default_uma_memory_budget_bytes() noexcept;

// Queries current process physical memory footprint (`task_vm_info.phys_footprint`)
// on macOS as a real-world OS safety guard alongside ledger accounting.
[[nodiscard]] std::uint64_t process_physical_footprint_bytes() noexcept;

struct UmaMemorySnapshot {
  std::uint64_t total_budget_bytes = 0;
  std::uint64_t effective_budget_bytes = 0;
  std::uint64_t high_watermark_bytes = 0;
  std::uint64_t low_watermark_bytes = 0;
  std::uint64_t pinned_bytes = 0;
  std::uint64_t warm_reclaimable_bytes = 0;
  std::uint64_t free_headroom_bytes = 0;
  std::uint64_t process_footprint_bytes = 0;
  bool above_high_watermark = false;
};

struct UmaMemoryClientCallbacks {
  // Rigid non-reclaimable bytes (model/draft weights, fixed workspaces,
  // active L0 KV pages, SharedPinned base prefixes, rigid plugin buffers).
  std::function<std::uint64_t()> pinned_bytes;
  // Elastic warm UMA bytes (L1 parked KV pages, unpinned dynamic prefix cache
  // checkpoints, plugin warm caches).
  std::function<std::uint64_t()> warm_bytes;
  // Reclaims up to `target_bytes` of warm UMA (coldest L1 -> L2 NVMe offload
  // and/or unpinned prefix eviction). Invoked WITHOUT holding UmaMemoryArbiter's
  // internal mutex so clients can acquire their own locks safely.
  std::function<std::uint64_t(std::uint64_t target_bytes, bool async_allowed)>
      reclaim_warm_bytes;
};

// System-level Apple Silicon Unified Memory (UMA) ledger & cross-model/plugin
// warm-cache reclamation coordinator (symmetric to GpuExecutionArbiter).
class UmaMemoryArbiter final {
public:
  class PinnedReservation final {
  public:
    PinnedReservation() noexcept = default;
    PinnedReservation(const PinnedReservation &) = delete;
    PinnedReservation &operator=(const PinnedReservation &) = delete;
    PinnedReservation(PinnedReservation &&other) noexcept;
    PinnedReservation &operator=(PinnedReservation &&other) noexcept;
    ~PinnedReservation();

    void release() noexcept;
    [[nodiscard]] bool granted() const noexcept { return granted_; }
    [[nodiscard]] std::uint64_t bytes() const noexcept { return bytes_; }
    explicit operator bool() const noexcept { return granted_; }

  private:
    friend class UmaMemoryArbiter;
    PinnedReservation(UmaMemoryArbiter *arbiter, std::uint64_t bytes,
                      bool granted) noexcept;

    UmaMemoryArbiter *arbiter_ = nullptr;
    std::uint64_t bytes_ = 0;
    bool granted_ = false;
  };

  explicit UmaMemoryArbiter(std::uint64_t total_budget_bytes = 0,
                            double high_watermark_ratio = 0.85,
                            double low_watermark_ratio = 0.75);
  ~UmaMemoryArbiter();

  UmaMemoryArbiter(const UmaMemoryArbiter &) = delete;
  UmaMemoryArbiter &operator=(const UmaMemoryArbiter &) = delete;

  std::uint32_t register_client(std::string client_name,
                                UmaMemoryClientCallbacks callbacks);
  void unregister_client(std::uint32_t client_id);

  [[nodiscard]] std::uint32_t registered_client_count() const noexcept {
    return registered_clients_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t total_budget_bytes() const noexcept {
    return total_budget_bytes_;
  }
  [[nodiscard]] std::uint64_t high_watermark_bytes() const noexcept {
    return high_watermark_bytes_;
  }
  [[nodiscard]] std::uint64_t low_watermark_bytes() const noexcept {
    return low_watermark_bytes_;
  }

  [[nodiscard]] UmaMemorySnapshot snapshot() const noexcept;
  [[nodiscard]] bool above_high_watermark() const noexcept {
    return snapshot().above_high_watermark;
  }

  // Reserves rigid `bytes` for a loading model/plugin. Automatically reclaims
  // warm bytes across registered clients if `Pinned + Warm + bytes` exceeds
  // budget/high-watermark. Fails (returns `granted() == false`) only when
  // `Pinned + bytes` exceeds total budget even after warm reclamation.
  [[nodiscard]] PinnedReservation
  reserve_pinned(std::uint64_t bytes, std::uint32_t exclude_client_id = 0);

  // Reclaims up to `target_bytes` across registered clients (largest warm
  // footprint first so big warm pools absorb pressure proportionally).
  std::uint64_t reclaim_warm(std::uint64_t target_bytes,
                             bool async_allowed = false,
                             std::uint32_t exclude_client_id = 0);

  // Non-blocking notification called when a client grows L1/warm residency:
  // wakes the background drain worker if usage exceeds high_watermark (85%),
  // asynchronously draining warm residency down to low_watermark (75%).
  void notify_usage_changed() noexcept;

  // Deterministic synchronous high-watermark -> low-watermark check/drain.
  std::uint64_t drain_if_above_high_watermark_sync(bool async_allowed = false);

  [[nodiscard]] std::uint64_t total_reclaimed_bytes() const noexcept {
    return total_reclaimed_bytes_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t high_watermark_drains() const noexcept {
    return high_watermark_drains_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t reserve_reclaim_events() const noexcept {
    return reserve_reclaim_events_.load(std::memory_order_relaxed);
  }

private:
  struct ClientEntry {
    std::uint32_t id = 0;
    std::string name;
    UmaMemoryClientCallbacks callbacks;
  };

  [[nodiscard]] UmaMemorySnapshot
  snapshot_with_transient(std::uint64_t transient) const noexcept;
  void release_transient_pinned(std::uint64_t bytes) noexcept;
  void drain_worker_loop();

  std::uint64_t total_budget_bytes_ = 0;
  std::uint64_t physical_ram_bytes_ = 0;
  std::uint64_t high_watermark_bytes_ = 0;
  std::uint64_t low_watermark_bytes_ = 0;

  mutable std::mutex mu_;
  std::unordered_map<std::uint32_t, std::shared_ptr<const ClientEntry>> clients_;
  std::uint32_t next_client_id_ = 1;

  std::atomic<std::uint32_t> registered_clients_{0};
  std::atomic<std::uint64_t> transient_pinned_bytes_{0};
  std::atomic<std::uint64_t> total_reclaimed_bytes_{0};
  std::atomic<std::uint64_t> high_watermark_drains_{0};
  std::atomic<std::uint64_t> reserve_reclaim_events_{0};

  std::mutex drain_mu_;
  std::condition_variable drain_cv_;
  bool drain_requested_ = false;
  bool stopping_ = false;
  std::thread drain_thread_;
};

} // namespace omlx::m5
