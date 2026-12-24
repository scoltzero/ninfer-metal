#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace omlx::m5 {

struct ExternalMemoryProcess {
  std::int32_t pid = 0;
  std::string name;
  std::uint64_t phys_footprint_bytes = 0;
};

// Read-only snapshot of top external high-memory processes via macOS libproc.
// Never signals or modifies any process.
[[nodiscard]] std::vector<ExternalMemoryProcess>
sample_top_external_memory_processes(
    std::size_t limit = 3,
    const std::vector<std::int32_t> &exclude_pids = {},
    std::uint64_t min_bytes = (256ULL << 20));

// Queries total physical RAM via sysctl hw.memsize on Apple Silicon.
[[nodiscard]] std::uint64_t detect_physical_memory_bytes() noexcept;

// Queries live iogpu.wired_limit_mb sysctl in bytes on Apple Silicon (0 if unset/unavailable).
[[nodiscard]] std::uint64_t query_live_metal_wired_limit_bytes() noexcept;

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

// Queries another process's physical memory footprint (`ri_phys_footprint` via
// libproc `proc_pid_rusage`) on macOS; returns 0 on failure or non-macOS.
[[nodiscard]] std::uint64_t
query_process_phys_footprint_bytes(std::int32_t pid) noexcept;

enum class UmaGuardTier : std::uint8_t {
  Safe = 0,
  Balanced = 1,
  Aggressive = 2,
  Custom = 3,
};

enum class UmaPressureLevel : std::uint8_t {
  Ok = 0,
  Soft = 1,
  Hard = 2,
  Emergency = 3,
};

[[nodiscard]] const char *uma_guard_tier_name(UmaGuardTier tier) noexcept;
[[nodiscard]] std::optional<UmaGuardTier>
parse_uma_guard_tier(std::string_view name) noexcept;
[[nodiscard]] const char *uma_pressure_level_name(UmaPressureLevel level) noexcept;

// Per-tier Soft / Hard pressure thresholds aligned with auto PLE residency headroom.
[[nodiscard]] constexpr double uma_guard_tier_soft_ratio(UmaGuardTier tier) noexcept {
  switch (tier) {
  case UmaGuardTier::Safe:
    return 0.85;
  case UmaGuardTier::Balanced:
    return 0.90;
  case UmaGuardTier::Aggressive:
    return 0.93;
  case UmaGuardTier::Custom:
    return 0.92;
  }
  return 0.90;
}

[[nodiscard]] constexpr double uma_guard_tier_hard_ratio(UmaGuardTier tier) noexcept {
  switch (tier) {
  case UmaGuardTier::Safe:
    return 0.95;
  case UmaGuardTier::Balanced:
    return 0.96;
  case UmaGuardTier::Aggressive:
    return 0.97;
  case UmaGuardTier::Custom:
    return 0.97;
  }
  return 0.96;
}

struct HostMemoryStats {
  std::uint64_t total_ram_bytes = 0;
  std::uint64_t free_bytes = 0;
  std::uint64_t inactive_bytes = 0;
  std::uint64_t external_bytes = 0;
  std::uint64_t active_bytes = 0;
  std::uint64_t wired_bytes = 0;
  std::uint64_t compressed_bytes = 0;
  std::uint64_t own_phys_footprint_bytes = 0;
  std::uint64_t own_graphics_footprint_bytes = 0;
  std::uint64_t metal_cap_bytes = 0;
  int os_memory_pressure_level = 0; // 0=normal, 1=warn, 2=critical
  bool valid = false;
};

using HostMemorySampler = std::function<HostMemoryStats()>;

[[nodiscard]] HostMemoryStats sample_host_memory_stats() noexcept;

struct ExternalProcessMemoryInfo {
  std::int32_t pid = 0;
  std::string name;
  std::uint64_t phys_footprint_bytes = 0;
};

struct HostLoadPreflightRequest {
  std::uint64_t required_metal_bytes = 0;
  std::uint64_t engram_page_cache_reserve_bytes = 0;
  std::uint64_t recommended_wired_limit_bytes = 0;
  bool is_deepseek_v41 = false;
  UmaGuardTier guard_tier = UmaGuardTier::Balanced;
  std::uint64_t own_already_allocated_bytes = 0;
  std::uint64_t max_safe_compressed_bytes = 16ULL << 30;
};

struct HostLoadPreflightResult {
  bool ok = true;
  bool wired_limit_insufficient = false;
  bool host_headroom_insufficient = false;
  bool os_pressure_high = false;
  bool swap_or_compressor_stressed = false;
  std::uint64_t total_ram_bytes = 0;
  std::uint64_t live_wired_limit_bytes = 0;
  std::uint64_t required_wired_limit_bytes = 0;
  std::uint64_t recommended_wired_limit_mb = 0;
  std::uint64_t estimated_available_headroom_bytes = 0;
  std::uint64_t headroom_deficit_bytes = 0;
  std::uint64_t compressed_bytes = 0;
  std::uint64_t external_processes_bytes = 0;
  std::vector<ExternalProcessMemoryInfo> top_external_processes;
  std::string summary;
};

[[nodiscard]] std::vector<ExternalProcessMemoryInfo>
sample_top_external_memory_processes(
    std::size_t max_count = 8U,
    std::uint64_t min_bytes = 256ULL << 20,
    const std::vector<std::int32_t> &exclude_pids = {}) noexcept;

[[nodiscard]] HostLoadPreflightResult evaluate_host_load_preflight(
    const HostLoadPreflightRequest &req, const HostMemoryStats &stats,
    const std::vector<ExternalProcessMemoryInfo> &external_procs = {}) noexcept;

[[nodiscard]] HostLoadPreflightResult run_host_load_preflight(
    const HostLoadPreflightRequest &req,
    const std::vector<std::int32_t> &exclude_pids = {}) noexcept;

struct UmaHostGuardConfig {
  bool enabled = false;
  UmaGuardTier tier = UmaGuardTier::Balanced;
  std::optional<std::uint64_t> custom_ceiling_bytes;
  // [MODEL:DeepSeek-V4.1-Flash] Protects mmap Engram OS file page cache from
  // being counted in reclaimable_file (`external_bytes + inactive_bytes`).
  std::uint64_t engram_page_cache_reserve_bytes = 0;
  HostMemorySampler sampler; // empty => real sample_host_memory_stats()
};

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

  // Dynamic 3-ceiling host guard telemetry (populated when host_guard_enabled).
  std::uint64_t static_ceiling_bytes = 0;
  std::uint64_t dynamic_ceiling_bytes = 0;
  std::uint64_t metal_cap_effective_bytes = 0;
  std::uint64_t abort_limit_bytes = 0;
  std::uint64_t own_phys_footprint_bytes = 0;
  std::uint64_t own_graphics_footprint_bytes = 0;
  std::uint64_t release_credit_bytes = 0;
  std::uint64_t host_free_headroom_bytes = 0;
  std::uint64_t engram_page_cache_reserve_bytes = 0;
  UmaPressureLevel pressure_level = UmaPressureLevel::Ok;
  int os_pressure_level = 0;
  bool host_guard_enabled = false;
  UmaGuardTier tier = UmaGuardTier::Balanced;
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

  // Configures the host-level 3-ceiling dynamic guard & hysteresis.
  void configure_host_guard(UmaHostGuardConfig config);
  void set_engram_page_cache_reserve_bytes(std::uint64_t bytes) noexcept;
  [[nodiscard]] std::uint64_t
  engram_page_cache_reserve_bytes() const noexcept;
  void register_child_pid(std::int32_t pid) noexcept;
  void unregister_child_pid(std::int32_t pid) noexcept;
  [[nodiscard]] std::vector<std::int32_t> tracked_pids() const;
  [[nodiscard]] std::uint64_t child_processes_footprint_bytes() const noexcept;
  void record_memory_release(std::uint64_t freed_bytes) noexcept;
  void set_pressure_callback(std::function<void(UmaPressureLevel, int)> cb);
  void start_os_pressure_monitor();
  void stop_os_pressure_monitor();

  // Evaluates current host pressure (updates hysteresis state such as
  // consecutive over-abort counts and release credit decay).
  [[nodiscard]] UmaPressureLevel
  evaluate_pressure(UmaMemorySnapshot *out_snapshot = nullptr);
  [[nodiscard]] UmaPressureLevel last_pressure_level() const noexcept {
    return last_pressure_level_.load(std::memory_order_acquire);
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

  struct PressureMonitorState;
  void on_os_pressure_event(int os_level) noexcept;

private:
  struct ClientEntry {
    std::uint32_t id = 0;
    std::string name;
    UmaMemoryClientCallbacks callbacks;
  };

  struct HostGuardMetrics {
    std::uint64_t static_ceiling_bytes = 0;
    std::uint64_t dynamic_ceiling_bytes = 0;
    std::uint64_t metal_cap_effective_bytes = 0;
    std::uint64_t effective_budget_bytes = 0;
    std::uint64_t abort_limit_bytes = 0;
    std::uint64_t own_phys_footprint_bytes = 0;
    std::uint64_t own_graphics_footprint_bytes = 0;
    std::uint64_t release_credit_bytes = 0;
    std::uint64_t host_free_headroom_bytes = 0;
    std::uint64_t engram_page_cache_reserve_bytes = 0;
    UmaPressureLevel pressure_level = UmaPressureLevel::Ok;
    int os_pressure_level = 0;
    UmaGuardTier tier = UmaGuardTier::Balanced;
    bool valid = false;
  };

  [[nodiscard]] HostGuardMetrics
  compute_host_guard_metrics(std::uint64_t tracked_used,
                             bool update_hysteresis) const noexcept;

  [[nodiscard]] UmaMemorySnapshot
  snapshot_with_transient(std::uint64_t transient,
                          bool update_hysteresis = false) const noexcept;
  void release_transient_pinned(std::uint64_t bytes) noexcept;
  void drain_worker_loop();

  std::uint64_t total_budget_bytes_ = 0;
  bool explicit_budget_ = false;
  std::uint64_t physical_ram_bytes_ = 0;
  std::uint64_t high_watermark_bytes_ = 0;
  std::uint64_t low_watermark_bytes_ = 0;

  mutable std::mutex mu_;
  std::unordered_map<std::uint32_t, std::shared_ptr<const ClientEntry>> clients_;
  std::uint32_t next_client_id_ = 1;

  mutable std::mutex guard_mu_;
  UmaHostGuardConfig host_guard_;
  mutable std::mutex child_pids_mu_;
  std::unordered_set<std::int32_t> child_pids_;
  mutable std::uint64_t release_credit_bytes_ = 0;
  std::chrono::steady_clock::time_point release_credit_ts_{};
  mutable std::uint64_t release_credit_baseline_phys_ = 0;
  mutable std::uint64_t last_own_phys_bytes_ = 0;
  mutable std::uint32_t consecutive_over_abort_ = 0;
  std::function<void(UmaPressureLevel, int)> pressure_callback_;

  std::atomic<int> os_pressure_level_{0};
  std::atomic<std::uint64_t> engram_page_cache_reserve_bytes_{0};
  mutable std::atomic<UmaPressureLevel> last_pressure_level_{UmaPressureLevel::Ok};

  std::mutex monitor_mu_;
  std::shared_ptr<PressureMonitorState> monitor_state_;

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
