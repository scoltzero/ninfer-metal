#include "omlx_m5/uma_memory_arbiter.h"
#include "omlx_m5/metal.h"

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#include <libproc.h>
#include <mach/mach.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <limits>
#include <utility>
#include <vector>

namespace omlx::m5 {

namespace {

[[nodiscard]] constexpr std::uint64_t sat_sub(std::uint64_t a,
                                              std::uint64_t b) noexcept {
  return (a > b) ? (a - b) : 0ULL;
}

[[nodiscard]] constexpr std::uint64_t sat_add(std::uint64_t a,
                                              std::uint64_t b) noexcept {
  constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
  return (b > kMax - a) ? kMax : (a + b);
}

[[nodiscard]] bool ascii_iequals(std::string_view a,
                                 std::string_view b) noexcept {
  if (a.size() != b.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(a[i])) !=
        std::tolower(static_cast<unsigned char>(b[i]))) {
      return false;
    }
  }
  return true;
}

#ifdef __APPLE__
[[nodiscard]] std::optional<std::uint64_t>
query_sysctl_u64(const char *name) noexcept {
  std::uint64_t val64 = 0ULL;
  std::size_t len = sizeof(val64);
  if (::sysctlbyname(name, &val64, &len, nullptr, 0) == 0) {
    if (len == sizeof(std::uint64_t)) {
      return val64;
    }
    if (len == sizeof(std::uint32_t)) {
      std::uint32_t val32 = 0U;
      std::size_t len32 = sizeof(val32);
      if (::sysctlbyname(name, &val32, &len32, nullptr, 0) == 0) {
        return static_cast<std::uint64_t>(val32);
      }
    }
  }
  return std::nullopt;
}
#endif

struct TierReserveSpec {
  std::uint64_t reserve_bytes = 0;
  double active_reclaim_ratio = 0.25;
};

[[nodiscard]] TierReserveSpec compute_tier_reserve(std::uint64_t total_ram,
                                                   UmaGuardTier tier) noexcept {
  constexpr std::uint64_t kGiB = 1ULL << 30;
  const std::uint64_t aggressive_reserve = std::clamp(
      static_cast<std::uint64_t>(static_cast<double>(total_ram) *
                                 (3.0 / 128.0)),
      (3ULL * kGiB) / 2ULL, 12ULL * kGiB);

  double share = 0.08;
  std::uint64_t min_reserve = 3ULL * kGiB;
  std::uint64_t max_reserve = 13ULL * kGiB;
  double active_reclaim_ratio = 0.25;

  switch (tier) {
  case UmaGuardTier::Safe:
    share = 0.20;
    min_reserve = 6ULL * kGiB;
    max_reserve = 32ULL * kGiB;
    active_reclaim_ratio = 0.00;
    break;
  case UmaGuardTier::Balanced:
    share = 0.08;
    min_reserve = 3ULL * kGiB;
    max_reserve = 13ULL * kGiB;
    active_reclaim_ratio = 0.25;
    break;
  case UmaGuardTier::Aggressive:
    active_reclaim_ratio = 0.50;
    break;
  case UmaGuardTier::Custom:
    active_reclaim_ratio = 0.25;
    break;
  }

  std::uint64_t tier_reserve = 0ULL;
  if (tier == UmaGuardTier::Aggressive) {
    tier_reserve = aggressive_reserve;
  } else if (tier == UmaGuardTier::Custom) {
    tier_reserve = std::max<std::uint64_t>(2ULL * kGiB, aggressive_reserve);
  } else {
    const std::uint64_t raw_share_reserve =
        static_cast<std::uint64_t>(static_cast<double>(total_ram) * share);
    tier_reserve = std::clamp(raw_share_reserve, min_reserve, max_reserve);
    if (tier == UmaGuardTier::Balanced) {
      const std::uint64_t balanced_floor_reserve =
          static_cast<std::uint64_t>(static_cast<double>(total_ram) * 0.05);
      tier_reserve = std::max(tier_reserve, balanced_floor_reserve);
    }
  }
  if (tier_reserve > total_ram / 2ULL) {
    tier_reserve = total_ram / 2ULL;
  }
  return {.reserve_bytes = tier_reserve,
          .active_reclaim_ratio = active_reclaim_ratio};
}

[[nodiscard]] std::string format_gib_1dp(std::uint64_t bytes) {
  char buf[32]{};
  const double gib = static_cast<double>(bytes) / static_cast<double>(1ULL << 30);
  std::snprintf(buf, sizeof(buf), "%.1f", gib);
  return std::string(buf);
}

} // namespace

struct UmaMemoryArbiter::PressureMonitorState {
  std::mutex mu;
  UmaMemoryArbiter *arbiter = nullptr;
#ifdef __APPLE__
  dispatch_source_t source = nullptr;
#endif
};

namespace {

#ifdef __APPLE__
struct PressureMonitorContext {
  std::shared_ptr<UmaMemoryArbiter::PressureMonitorState> state;
};

void pressure_monitor_event_handler(void *raw_ctx) {
  auto *ctx = static_cast<PressureMonitorContext *>(raw_ctx);
  if (ctx == nullptr || ctx->state == nullptr) {
    return;
  }
  unsigned long flags = 0UL;
  {
    std::scoped_lock lock(ctx->state->mu);
    if (ctx->state->arbiter == nullptr || ctx->state->source == nullptr) {
      return;
    }
    flags = dispatch_source_get_data(ctx->state->source);
    int lvl = 0;
    if ((flags & DISPATCH_MEMORYPRESSURE_CRITICAL) != 0UL) {
      lvl = 2;
    } else if ((flags & DISPATCH_MEMORYPRESSURE_WARN) != 0UL) {
      lvl = 1;
    } else if ((flags & DISPATCH_MEMORYPRESSURE_NORMAL) != 0UL) {
      lvl = 0;
    }
    ctx->state->arbiter->on_os_pressure_event(lvl);
  }
}

void pressure_monitor_finalizer(void *raw_ctx) {
  delete static_cast<PressureMonitorContext *>(raw_ctx);
}
#endif

} // namespace

std::uint64_t detect_physical_memory_bytes() noexcept {
#ifdef __APPLE__
  if (const auto v = query_sysctl_u64("hw.memsize"); v.has_value() && *v > 0ULL) {
    return *v;
  }
#endif
  return 0ULL;
}

std::uint64_t query_live_metal_wired_limit_bytes() noexcept {
#ifdef __APPLE__
  if (const auto wired_limit_mb = query_sysctl_u64("iogpu.wired_limit_mb");
      wired_limit_mb.has_value() && *wired_limit_mb > 0ULL) {
    return *wired_limit_mb * (1ULL << 20);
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

std::uint64_t
query_process_phys_footprint_bytes(std::int32_t pid) noexcept {
#ifdef __APPLE__
  if (pid <= 0 || pid == static_cast<std::int32_t>(::getpid())) {
    return 0ULL;
  }
  rusage_info_v4 ri{};
  if (::proc_pid_rusage(static_cast<int>(pid), RUSAGE_INFO_V4,
                        reinterpret_cast<rusage_info_t *>(&ri)) == 0) {
    return static_cast<std::uint64_t>(ri.ri_phys_footprint);
  }
#else
  (void)pid;
#endif
  return 0ULL;
}

const char *uma_guard_tier_name(UmaGuardTier tier) noexcept {
  switch (tier) {
  case UmaGuardTier::Safe:
    return "safe";
  case UmaGuardTier::Balanced:
    return "balanced";
  case UmaGuardTier::Aggressive:
    return "aggressive";
  case UmaGuardTier::Custom:
    return "custom";
  }
  return "balanced";
}

std::optional<UmaGuardTier>
parse_uma_guard_tier(std::string_view name) noexcept {
  if (ascii_iequals(name, "safe")) {
    return UmaGuardTier::Safe;
  }
  if (ascii_iequals(name, "balanced")) {
    return UmaGuardTier::Balanced;
  }
  if (ascii_iequals(name, "aggressive")) {
    return UmaGuardTier::Aggressive;
  }
  if (ascii_iequals(name, "custom")) {
    return UmaGuardTier::Custom;
  }
  return std::nullopt;
}

const char *uma_pressure_level_name(UmaPressureLevel level) noexcept {
  switch (level) {
  case UmaPressureLevel::Ok:
    return "ok";
  case UmaPressureLevel::Soft:
    return "soft";
  case UmaPressureLevel::Hard:
    return "hard";
  case UmaPressureLevel::Emergency:
    return "emergency";
  }
  return "ok";
}

HostMemoryStats sample_host_memory_stats() noexcept {
  HostMemoryStats stats{};
#ifdef __APPLE__
  stats.total_ram_bytes = detect_physical_memory_bytes();
  if (stats.total_ram_bytes == 0ULL) {
    return stats;
  }

  vm_statistics64_data_t vm{};
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  if (::host_statistics64(::mach_host_self(), HOST_VM_INFO64,
                          reinterpret_cast<host_info64_t>(&vm),
                          &count) == KERN_SUCCESS) {
    const std::uint64_t page_size =
        static_cast<std::uint64_t>(vm_kernel_page_size);
    stats.free_bytes = static_cast<std::uint64_t>(vm.free_count) * page_size;
    stats.inactive_bytes =
        static_cast<std::uint64_t>(vm.inactive_count) * page_size;
    stats.external_bytes =
        static_cast<std::uint64_t>(vm.external_page_count) * page_size;
    stats.active_bytes =
        static_cast<std::uint64_t>(vm.active_count) * page_size;
    stats.wired_bytes = static_cast<std::uint64_t>(vm.wire_count) * page_size;
    stats.compressed_bytes =
        static_cast<std::uint64_t>(vm.compressor_page_count) * page_size;
    stats.valid = true;
  }

  task_vm_info_data_t vm_info{};
  mach_msg_type_number_t task_count = TASK_VM_INFO_COUNT;
  if (::task_info(::mach_task_self(), TASK_VM_INFO,
                  reinterpret_cast<task_info_t>(&vm_info),
                  &task_count) == KERN_SUCCESS) {
    stats.own_phys_footprint_bytes =
        static_cast<std::uint64_t>(vm_info.phys_footprint);
    stats.own_graphics_footprint_bytes =
        static_cast<std::uint64_t>(vm_info.ledger_tag_graphics_footprint);
  }

  if (const std::uint64_t wired_limit_bytes = query_live_metal_wired_limit_bytes();
      wired_limit_bytes > 0ULL) {
    stats.metal_cap_bytes = wired_limit_bytes;
  } else {
    stats.metal_cap_bytes = query_metal_recommended_max_working_set_bytes();
  }

  if (const auto vm_lvl =
          query_sysctl_u64("kern.memorystatus_vm_pressure_level");
      vm_lvl.has_value()) {
    if (*vm_lvl >= 4ULL) {
      stats.os_memory_pressure_level = 2;
    } else if (*vm_lvl >= 2ULL) {
      stats.os_memory_pressure_level = 1;
    } else {
      stats.os_memory_pressure_level = 0;
    }
  }
#endif
  return stats;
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
    : explicit_budget_(total_budget_bytes > 0ULL),
      physical_ram_bytes_(detect_physical_memory_bytes()) {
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
  stop_os_pressure_monitor();
  {
    std::scoped_lock lock(drain_mu_);
    stopping_ = true;
  }
  drain_cv_.notify_all();
  if (drain_thread_.joinable()) {
    drain_thread_.join();
  }
}

void UmaMemoryArbiter::configure_host_guard(UmaHostGuardConfig config) {
  std::scoped_lock lock(guard_mu_);
  const std::uint64_t existing_reserve =
      engram_page_cache_reserve_bytes_.load(std::memory_order_acquire);
  if (config.engram_page_cache_reserve_bytes > 0ULL) {
    engram_page_cache_reserve_bytes_.store(
        config.engram_page_cache_reserve_bytes, std::memory_order_release);
  } else if (existing_reserve > 0ULL) {
    config.engram_page_cache_reserve_bytes = existing_reserve;
  }
  host_guard_ = std::move(config);
  release_credit_bytes_ = 0ULL;
  release_credit_ts_ = {};
  release_credit_baseline_phys_ = 0ULL;
  last_own_phys_bytes_ = 0ULL;
  consecutive_over_abort_ = 0U;
  last_pressure_level_.store(UmaPressureLevel::Ok, std::memory_order_release);
}

void UmaMemoryArbiter::set_engram_page_cache_reserve_bytes(
    std::uint64_t bytes) noexcept {
  engram_page_cache_reserve_bytes_.store(bytes, std::memory_order_release);
}

std::uint64_t UmaMemoryArbiter::engram_page_cache_reserve_bytes() const noexcept {
  const std::uint64_t atomic_res =
      engram_page_cache_reserve_bytes_.load(std::memory_order_acquire);
  if (atomic_res > 0ULL) {
    return atomic_res;
  }
  std::scoped_lock lock(guard_mu_);
  return host_guard_.engram_page_cache_reserve_bytes;
}

void UmaMemoryArbiter::register_child_pid(std::int32_t pid) noexcept {
  if (pid <= 0) {
    return;
  }
#ifdef __APPLE__
  if (pid == static_cast<std::int32_t>(::getpid())) {
    return;
  }
#endif
  try {
    std::scoped_lock lock(child_pids_mu_);
    child_pids_.insert(pid);
  } catch (...) {
  }
}

void UmaMemoryArbiter::unregister_child_pid(std::int32_t pid) noexcept {
  if (pid <= 0) {
    return;
  }
  try {
    std::scoped_lock lock(child_pids_mu_);
    child_pids_.erase(pid);
  } catch (...) {
  }
}

std::uint64_t UmaMemoryArbiter::child_processes_footprint_bytes() const noexcept {
  std::vector<std::int32_t> pids;
  try {
    std::scoped_lock lock(child_pids_mu_);
    if (child_pids_.empty()) {
      return 0ULL;
    }
    pids.assign(child_pids_.begin(), child_pids_.end());
  } catch (...) {
    return 0ULL;
  }
  std::uint64_t total = 0ULL;
  for (const std::int32_t pid : pids) {
    total = sat_add(total, query_process_phys_footprint_bytes(pid));
  }
  return total;
}

void UmaMemoryArbiter::record_memory_release(std::uint64_t freed_bytes) noexcept {
  if (freed_bytes == 0ULL) {
    return;
  }
  std::scoped_lock lock(guard_mu_);
  if (!host_guard_.enabled) {
    return;
  }
  release_credit_bytes_ = sat_add(release_credit_bytes_, freed_bytes);
  release_credit_ts_ = std::chrono::steady_clock::now();
  release_credit_baseline_phys_ = last_own_phys_bytes_;
}

void UmaMemoryArbiter::set_pressure_callback(
    std::function<void(UmaPressureLevel, int)> cb) {
  std::scoped_lock lock(guard_mu_);
  pressure_callback_ = std::move(cb);
}

void UmaMemoryArbiter::on_os_pressure_event(int os_level) noexcept {
  os_pressure_level_.store(os_level, std::memory_order_release);
  UmaMemorySnapshot snap{};
  const auto level = evaluate_pressure(&snap);
  std::function<void(UmaPressureLevel, int)> cb;
  {
    std::scoped_lock lock(guard_mu_);
    cb = pressure_callback_;
  }
  if (cb) {
    try {
      cb(level, os_level);
    } catch (...) {
    }
  }
}

void UmaMemoryArbiter::start_os_pressure_monitor() {
#ifdef __APPLE__
  std::scoped_lock lock(monitor_mu_);
  if (monitor_state_ != nullptr) {
    return;
  }
  auto state = std::make_shared<PressureMonitorState>();
  state->arbiter = this;
  const unsigned long mask = DISPATCH_MEMORYPRESSURE_NORMAL |
                             DISPATCH_MEMORYPRESSURE_WARN |
                             DISPATCH_MEMORYPRESSURE_CRITICAL;
  dispatch_source_t src = dispatch_source_create(
      DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0, mask,
      dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
  if (src == nullptr) {
    return;
  }
  state->source = src;
  auto *ctx = new PressureMonitorContext{state};
  dispatch_set_context(src, ctx);
  dispatch_source_set_event_handler_f(src, &pressure_monitor_event_handler);
  dispatch_set_finalizer_f(src, &pressure_monitor_finalizer);
  dispatch_resume(src);
  monitor_state_ = std::move(state);
#endif
}

void UmaMemoryArbiter::stop_os_pressure_monitor() {
#ifdef __APPLE__
  std::shared_ptr<PressureMonitorState> state;
  {
    std::scoped_lock lock(monitor_mu_);
    state = std::move(monitor_state_);
  }
  if (state != nullptr) {
    dispatch_source_t src = nullptr;
    {
      std::scoped_lock state_lock(state->mu);
      state->arbiter = nullptr;
      src = state->source;
      state->source = nullptr;
    }
    if (src != nullptr) {
      dispatch_source_cancel(src);
      dispatch_release(src);
    }
  }
#endif
}

UmaPressureLevel
UmaMemoryArbiter::evaluate_pressure(UmaMemorySnapshot *out_snapshot) {
  const auto snap = snapshot_with_transient(
      transient_pinned_bytes_.load(std::memory_order_acquire),
      /*update_hysteresis=*/true);
  if (out_snapshot != nullptr) {
    *out_snapshot = snap;
  }
  return snap.pressure_level;
}

UmaMemoryArbiter::HostGuardMetrics
UmaMemoryArbiter::compute_host_guard_metrics(
    std::uint64_t tracked_used, bool update_hysteresis) const noexcept {
  HostGuardMetrics out{};
  UmaHostGuardConfig cfg;
  {
    std::scoped_lock lock(guard_mu_);
    cfg = host_guard_;
  }
  if (!cfg.enabled) {
    return out;
  }

  HostMemoryStats stats{};
  try {
    stats = cfg.sampler ? cfg.sampler() : sample_host_memory_stats();
  } catch (...) {
    return out;
  }
  if (!stats.valid || stats.total_ram_bytes == 0ULL) {
    return out;
  }

  const std::uint64_t total_ram = stats.total_ram_bytes;
  const TierReserveSpec tier_spec = compute_tier_reserve(total_ram, cfg.tier);
  const std::uint64_t tier_reserve = tier_spec.reserve_bytes;
  const double active_reclaim_ratio = tier_spec.active_reclaim_ratio;

  std::uint64_t static_ceiling = sat_sub(total_ram, tier_reserve);
  if (cfg.tier == UmaGuardTier::Custom && cfg.custom_ceiling_bytes.has_value() &&
      *cfg.custom_ceiling_bytes > 0ULL) {
    const std::uint64_t custom_cap_guard = sat_sub(total_ram, tier_reserve);
    static_ceiling = std::min(*cfg.custom_ceiling_bytes,
                              custom_cap_guard > 0ULL ? custom_cap_guard
                                                      : total_ram);
  }

  const std::uint64_t child_fp =
      cfg.sampler ? 0ULL : child_processes_footprint_bytes();
  const std::uint64_t own_phys =
      sat_add(stats.own_phys_footprint_bytes, child_fp);
  const std::uint64_t own_gfx = stats.own_graphics_footprint_bytes;
  const std::uint64_t own_cpu = sat_sub(own_phys, own_gfx);
  const std::uint64_t extra_external =
      sat_sub(stats.external_bytes, stats.inactive_bytes);
  const std::uint64_t reclaimable_file =
      sat_add(stats.inactive_bytes, extra_external);
  // [MODEL:DeepSeek-V4.1-Flash] Protect mmap Engram OS file page cache from
  // being counted in reclaimable_file (`external_bytes + inactive_bytes`).
  const std::uint64_t engram_reserve = std::max(
      cfg.engram_page_cache_reserve_bytes,
      engram_page_cache_reserve_bytes_.load(std::memory_order_acquire));
  const std::uint64_t effective_reclaimable_file =
      sat_sub(reclaimable_file, engram_reserve);
  const std::uint64_t file_active =
      std::min(stats.active_bytes, extra_external);
  const std::uint64_t other_active_anon =
      sat_sub(sat_sub(stats.active_bytes, file_active), own_cpu);
  const std::uint64_t reclaimable_other_active = static_cast<std::uint64_t>(
      static_cast<double>(other_active_anon) * active_reclaim_ratio);

  std::uint64_t credit = 0ULL;
  {
    std::scoped_lock lock(guard_mu_);
    last_own_phys_bytes_ = own_phys;
    if (release_credit_bytes_ > 0ULL) {
      const auto now = std::chrono::steady_clock::now();
      if (now - release_credit_ts_ >= std::chrono::seconds(5)) {
        if (update_hysteresis) {
          release_credit_bytes_ = 0ULL;
        }
        credit = 0ULL;
      } else {
        std::uint64_t adjusted = release_credit_bytes_;
        if (own_phys < release_credit_baseline_phys_) {
          const std::uint64_t kernel_caught_up =
              release_credit_baseline_phys_ - own_phys;
          adjusted = sat_sub(adjusted, kernel_caught_up);
          if (update_hysteresis) {
            release_credit_bytes_ = adjusted;
            release_credit_baseline_phys_ = own_phys;
          }
        }
        credit = adjusted;
      }
    }
  }

  const std::uint64_t raw_dynamic = sat_add(
      sat_add(sat_add(own_phys, stats.free_bytes),
              sat_add(effective_reclaimable_file, reclaimable_other_active)),
      credit);
  const std::uint64_t dynamic_ceiling = sat_sub(raw_dynamic, tier_reserve);

  const std::uint64_t metal_cap_effective =
      (stats.metal_cap_bytes > 0ULL)
          ? sat_add(stats.metal_cap_bytes, own_cpu)
          : total_ram;

  std::uint64_t eff_budget =
      std::min({static_ceiling, dynamic_ceiling, metal_cap_effective});
  if (explicit_budget_ && !cfg.sampler && total_budget_bytes_ > 0ULL) {
    eff_budget = std::min(eff_budget, total_budget_bytes_);
  }

  const std::uint64_t abort_limit =
      std::min(static_ceiling, metal_cap_effective);
  const std::uint64_t current_usage = std::max(own_phys, tracked_used);
  const std::uint64_t host_headroom = sat_sub(eff_budget, current_usage);

  const int eff_os_level = std::max(
      stats.os_memory_pressure_level,
      cfg.sampler ? 0 : os_pressure_level_.load(std::memory_order_acquire));

  const double soft_ratio = uma_guard_tier_soft_ratio(cfg.tier);
  const double hard_ratio = uma_guard_tier_hard_ratio(cfg.tier);
  const std::uint64_t soft_threshold =
      static_cast<std::uint64_t>(static_cast<double>(eff_budget) * soft_ratio);
  const std::uint64_t hard_threshold =
      static_cast<std::uint64_t>(static_cast<double>(eff_budget) * hard_ratio);
  const std::uint64_t emergency_margin =
      std::min<std::uint64_t>(512ULL << 20,
                              std::max<std::uint64_t>(1ULL << 20,
                                                      abort_limit / 50ULL));

  std::uint32_t over_abort_streak = 0U;
  {
    std::scoped_lock lock(guard_mu_);
    if (update_hysteresis) {
      if (current_usage >= abort_limit && abort_limit > 0ULL) {
        consecutive_over_abort_ =
            std::min<std::uint32_t>(consecutive_over_abort_ + 1U, 100U);
      } else {
        consecutive_over_abort_ = 0U;
      }
      over_abort_streak = consecutive_over_abort_;
    } else {
      over_abort_streak = (current_usage >= abort_limit && abort_limit > 0ULL)
                              ? std::max<std::uint32_t>(consecutive_over_abort_,
                                                          1U)
                              : 0U;
    }
  }

  UmaPressureLevel level = UmaPressureLevel::Ok;
  if (eff_os_level >= 2 ||
      (abort_limit > 0ULL &&
       current_usage >= sat_add(abort_limit, emergency_margin)) ||
      (abort_limit > 0ULL && current_usage >= abort_limit &&
       over_abort_streak >= 3U)) {
    level = UmaPressureLevel::Emergency;
  } else if (current_usage >= hard_threshold || current_usage >= eff_budget) {
    level = UmaPressureLevel::Hard;
  } else if (eff_os_level == 1 || current_usage >= soft_threshold) {
    level = UmaPressureLevel::Soft;
  }

  if (update_hysteresis) {
    last_pressure_level_.store(level, std::memory_order_release);
  }

  out.static_ceiling_bytes = static_ceiling;
  out.dynamic_ceiling_bytes = dynamic_ceiling;
  out.metal_cap_effective_bytes = metal_cap_effective;
  out.effective_budget_bytes = eff_budget;
  out.abort_limit_bytes = abort_limit;
  out.own_phys_footprint_bytes = own_phys;
  out.own_graphics_footprint_bytes = own_gfx;
  out.release_credit_bytes = credit;
  out.host_free_headroom_bytes = host_headroom;
  out.engram_page_cache_reserve_bytes = engram_reserve;
  out.pressure_level = level;
  out.os_pressure_level = eff_os_level;
  out.tier = cfg.tier;
  out.valid = true;
  return out;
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
      transient_pinned_bytes_.load(std::memory_order_acquire),
      /*update_hysteresis=*/false);
}

UmaMemorySnapshot UmaMemoryArbiter::snapshot_with_transient(
    std::uint64_t transient, bool update_hysteresis) const noexcept {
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

  const std::uint64_t proc_fp = sat_add(
      process_physical_footprint_bytes(), child_processes_footprint_bytes());
  const std::uint64_t used = pinned + warm;
  const HostGuardMetrics hg =
      compute_host_guard_metrics(used, update_hysteresis);

  std::uint64_t eff_budget = total_budget_bytes_;
  std::uint64_t eff_high = std::min(high_watermark_bytes_, eff_budget);
  std::uint64_t eff_low = std::min(low_watermark_bytes_, eff_high);
  std::uint64_t headroom = (eff_budget > used) ? (eff_budget - used) : 0ULL;

  if (hg.valid) {
    const double soft_ratio = uma_guard_tier_soft_ratio(hg.tier);
    const double low_ratio = std::max(0.35, soft_ratio - 0.10);
    eff_budget = hg.effective_budget_bytes;
    eff_high =
        static_cast<std::uint64_t>(static_cast<double>(eff_budget) * soft_ratio);
    eff_low =
        static_cast<std::uint64_t>(static_cast<double>(eff_budget) * low_ratio);
    headroom = hg.host_free_headroom_bytes;
  } else if (physical_ram_bytes_ > 0ULL && proc_fp > 0ULL &&
             total_budget_bytes_ >= (physical_ram_bytes_ / 2ULL)) {
    // Safety guard: if host physical RAM is known and non-tracked allocations push
    // process phys_footprint near 92% of physical RAM, tighten effective headroom
    // when total_budget_bytes_ >= default host scale (never interfere with small
    // synthetic unit-test budgets).
    const std::uint64_t os_safe_cap = static_cast<std::uint64_t>(
        static_cast<double>(physical_ram_bytes_) * 0.92);
    if (proc_fp > used) {
      const std::uint64_t untracked_overhead = proc_fp - used;
      const std::uint64_t phys_remaining =
          (os_safe_cap > untracked_overhead)
              ? (os_safe_cap - untracked_overhead)
              : 0ULL;
      eff_budget = std::min(eff_budget, phys_remaining);
      eff_high = std::min(high_watermark_bytes_, eff_budget);
      eff_low = std::min(low_watermark_bytes_, eff_high);
      headroom = (eff_budget > used) ? (eff_budget - used) : 0ULL;
    }
  }

  UmaMemorySnapshot snap{};
  snap.total_budget_bytes = hg.valid ? eff_budget : total_budget_bytes_;
  snap.effective_budget_bytes = eff_budget;
  snap.high_watermark_bytes = eff_high;
  snap.low_watermark_bytes = eff_low;
  snap.pinned_bytes = pinned;
  snap.warm_reclaimable_bytes = warm;
  snap.free_headroom_bytes = headroom;
  snap.process_footprint_bytes =
      hg.valid && hg.own_phys_footprint_bytes > 0ULL ? hg.own_phys_footprint_bytes
                                                    : proc_fp;
  snap.engram_page_cache_reserve_bytes =
      hg.valid ? hg.engram_page_cache_reserve_bytes
               : engram_page_cache_reserve_bytes_.load(
                     std::memory_order_acquire);
  snap.above_high_watermark = (warm > 0ULL && used > eff_high);

  if (hg.valid) {
    snap.host_guard_enabled = true;
    snap.tier = hg.tier;
    snap.static_ceiling_bytes = hg.static_ceiling_bytes;
    snap.dynamic_ceiling_bytes = hg.dynamic_ceiling_bytes;
    snap.metal_cap_effective_bytes = hg.metal_cap_effective_bytes;
    snap.abort_limit_bytes = hg.abort_limit_bytes;
    snap.own_phys_footprint_bytes = hg.own_phys_footprint_bytes;
    snap.own_graphics_footprint_bytes = hg.own_graphics_footprint_bytes;
    snap.release_credit_bytes = hg.release_credit_bytes;
    snap.host_free_headroom_bytes = hg.host_free_headroom_bytes;
    snap.engram_page_cache_reserve_bytes = hg.engram_page_cache_reserve_bytes;
    snap.pressure_level = hg.pressure_level;
    snap.os_pressure_level = hg.os_pressure_level;
  }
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
    record_memory_release(total_freed);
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
  if (snap.host_guard_enabled && bytes > snap.free_headroom_bytes + snap.warm_reclaimable_bytes) {
    return PinnedReservation{};
  }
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
    if (snap.host_guard_enabled && bytes > snap.free_headroom_bytes) {
      return PinnedReservation{};
    }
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

std::vector<std::int32_t> UmaMemoryArbiter::tracked_pids() const {
  std::vector<std::int32_t> pids;
#ifdef __APPLE__
  pids.push_back(static_cast<std::int32_t>(::getpid()));
#endif
  std::scoped_lock lock(child_pids_mu_);
  pids.reserve(pids.size() + child_pids_.size());
  for (std::int32_t pid : child_pids_) {
    if (pid > 0) {
      pids.push_back(pid);
    }
  }
  return pids;
}

std::vector<ExternalMemoryProcess> sample_top_external_memory_processes(
    std::size_t limit, const std::vector<std::int32_t> &exclude_pids,
    std::uint64_t min_bytes) {
  std::vector<ExternalMemoryProcess> out;
  if (limit == 0U) {
    return out;
  }
#ifdef __APPLE__
  std::unordered_set<std::int32_t> excluded;
  excluded.insert(static_cast<std::int32_t>(::getpid()));
  for (std::int32_t pid : exclude_pids) {
    if (pid > 0) {
      excluded.insert(pid);
    }
  }
  const int est_bytes = ::proc_listpids(PROC_ALL_PIDS, 0, nullptr, 0);
  if (est_bytes <= 0) {
    return out;
  }
  std::vector<pid_t> pids(
      static_cast<std::size_t>(est_bytes) / sizeof(pid_t) + 64U, 0);
  const int actual_bytes = ::proc_listpids(
      PROC_ALL_PIDS, 0, pids.data(),
      static_cast<int>(pids.size() * sizeof(pid_t)));
  if (actual_bytes <= 0) {
    return out;
  }
  const std::size_t count =
      static_cast<std::size_t>(actual_bytes) / sizeof(pid_t);
  for (std::size_t i = 0; i < count; ++i) {
    const std::int32_t pid = static_cast<std::int32_t>(pids[i]);
    if (pid <= 0 || excluded.contains(pid)) {
      continue;
    }
    rusage_info_v4 ri{};
    if (::proc_pid_rusage(pid, RUSAGE_INFO_V4,
                          reinterpret_cast<rusage_info_t *>(&ri)) != 0) {
      continue;
    }
    const std::uint64_t footprint =
        static_cast<std::uint64_t>(ri.ri_phys_footprint);
    if (footprint < min_bytes) {
      continue;
    }
    char name_buf[256] = {};
    if (::proc_name(pid, name_buf, sizeof(name_buf)) <= 0 ||
        name_buf[0] == '\0') {
      char path_buf[PROC_PIDPATHINFO_MAXSIZE] = {};
      if (::proc_pidpath(pid, path_buf, sizeof(path_buf)) > 0 &&
          path_buf[0] != '\0') {
        std::string_view psv(path_buf);
        const std::size_t slash = psv.find_last_of('/');
        const std::string_view base =
            (slash != std::string_view::npos) ? psv.substr(slash + 1U) : psv;
        out.push_back(ExternalMemoryProcess{
            .pid = pid,
            .name = std::string(base),
            .phys_footprint_bytes = footprint,
        });
        continue;
      }
      out.push_back(ExternalMemoryProcess{
          .pid = pid,
          .name = "pid-" + std::to_string(pid),
          .phys_footprint_bytes = footprint,
      });
      continue;
    }
    out.push_back(ExternalMemoryProcess{
        .pid = pid,
        .name = std::string(name_buf),
        .phys_footprint_bytes = footprint,
    });
  }
  std::sort(out.begin(), out.end(),
            [](const ExternalMemoryProcess &a, const ExternalMemoryProcess &b) {
              return a.phys_footprint_bytes > b.phys_footprint_bytes;
            });
  if (out.size() > limit) {
    out.resize(limit);
  }
#else
  (void)exclude_pids;
  (void)min_bytes;
#endif
  return out;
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

std::vector<ExternalProcessMemoryInfo> sample_top_external_memory_processes(
    std::size_t max_count, std::uint64_t min_bytes,
    const std::vector<std::int32_t> &exclude_pids) noexcept {
  std::vector<ExternalProcessMemoryInfo> out;
#ifdef __APPLE__
  try {
    const int est_count = ::proc_listallpids(nullptr, 0);
    if (est_count <= 0) {
      return out;
    }
    std::vector<pid_t> pids(static_cast<std::size_t>(est_count) + 64U, 0);
    const int actual_count = ::proc_listallpids(
        pids.data(), static_cast<int>(pids.size() * sizeof(pid_t)));
    if (actual_count <= 0) {
      return out;
    }
    const std::int32_t self_pid = static_cast<std::int32_t>(::getpid());
    const std::size_t count =
        std::min<std::size_t>(static_cast<std::size_t>(actual_count), pids.size());
    for (std::size_t i = 0; i < count; ++i) {
      const std::int32_t pid = static_cast<std::int32_t>(pids[i]);
      if (pid <= 0 || pid == self_pid ||
          std::ranges::find(exclude_pids, pid) != exclude_pids.end()) {
        continue;
      }
      const std::uint64_t fp = query_process_phys_footprint_bytes(pid);
      if (fp < min_bytes || fp == 0ULL) {
        continue;
      }
      char name_buf[256]{};
      const int name_len =
          ::proc_name(static_cast<int>(pid), name_buf, sizeof(name_buf));
      name_buf[sizeof(name_buf) - 1U] = '\0';
      std::string pname = (name_len > 0 && name_buf[0] != '\0')
                              ? std::string(name_buf)
                              : ("pid:" + std::to_string(pid));
      out.push_back(ExternalProcessMemoryInfo{
          .pid = pid, .name = std::move(pname), .phys_footprint_bytes = fp});
    }
    std::sort(out.begin(), out.end(),
              [](const ExternalProcessMemoryInfo &a,
                 const ExternalProcessMemoryInfo &b) {
                if (a.phys_footprint_bytes != b.phys_footprint_bytes) {
                  return a.phys_footprint_bytes > b.phys_footprint_bytes;
                }
                return a.pid < b.pid;
              });
    if (max_count > 0U && out.size() > max_count) {
      out.resize(max_count);
    }
  } catch (...) {
  }
#else
  (void)max_count;
  (void)min_bytes;
  (void)exclude_pids;
#endif
  return out;
}

HostLoadPreflightResult evaluate_host_load_preflight(
    const HostLoadPreflightRequest &req, const HostMemoryStats &stats,
    const std::vector<ExternalProcessMemoryInfo> &external_procs) noexcept {
  HostLoadPreflightResult res{};
  try {
    if (!stats.valid || stats.total_ram_bytes == 0ULL) {
      return res;
    }
    constexpr std::uint64_t kGiB = 1ULL << 30;
    constexpr std::uint64_t kMiB = 1ULL << 20;
    const TierReserveSpec tier_spec =
        compute_tier_reserve(stats.total_ram_bytes, req.guard_tier);
    const std::uint64_t tier_reserve = tier_spec.reserve_bytes;

    res.total_ram_bytes = stats.total_ram_bytes;
    res.live_wired_limit_bytes = stats.metal_cap_bytes;

    const std::uint64_t live_wired = stats.metal_cap_bytes;
    const std::uint64_t needed_total_metal =
        sat_add(req.required_metal_bytes, req.own_already_allocated_bytes);
    const bool is_256g_dsv41 =
        req.is_deepseek_v41 && req.required_metal_bytes >= (64ULL * kGiB) &&
        stats.total_ram_bytes >= (240ULL * kGiB) &&
        stats.total_ram_bytes <= (264ULL * kGiB);
    if (is_256g_dsv41) {
      res.required_wired_limit_bytes =
          std::max(needed_total_metal, 243ULL * kGiB);
      res.recommended_wired_limit_mb = 256000ULL;
    } else {
      res.required_wired_limit_bytes =
          std::max(needed_total_metal, req.recommended_wired_limit_bytes);
      if (live_wired > 0ULL && live_wired < res.required_wired_limit_bytes) {
        const std::uint64_t safe_ceiling =
            sat_sub(stats.total_ram_bytes, 6ULL * kGiB);
        const std::uint64_t target_cap = std::min(
            safe_ceiling,
            std::max(res.required_wired_limit_bytes,
                     sat_sub(stats.total_ram_bytes, tier_reserve)));
        res.recommended_wired_limit_mb =
            std::max<std::uint64_t>(1ULL, (target_cap + kMiB - 1ULL) / kMiB);
      }
    }
    if (live_wired > 0ULL && live_wired < res.required_wired_limit_bytes) {
      res.wired_limit_insufficient = true;
      res.ok = false;
    }

    if (stats.os_memory_pressure_level >= 1) {
      res.os_pressure_high = true;
      res.ok = false;
    }

    const std::uint64_t extra_external =
        sat_sub(stats.external_bytes, stats.inactive_bytes);
    const std::uint64_t reclaimable_file =
        sat_add(stats.inactive_bytes, extra_external);
    const std::uint64_t usable_file =
        sat_sub(reclaimable_file, req.engram_page_cache_reserve_bytes);
    res.estimated_available_headroom_bytes =
        sat_sub(sat_add(stats.free_bytes, usable_file), tier_reserve);
    if (req.required_metal_bytes > res.estimated_available_headroom_bytes) {
      res.host_headroom_insufficient = true;
      res.headroom_deficit_bytes =
          req.required_metal_bytes - res.estimated_available_headroom_bytes;
      res.ok = false;
    }

    res.compressed_bytes = stats.compressed_bytes;
    if (req.max_safe_compressed_bytes > 0ULL &&
        stats.compressed_bytes > req.max_safe_compressed_bytes &&
        res.estimated_available_headroom_bytes <
            sat_add(req.required_metal_bytes, 16ULL * kGiB)) {
      res.swap_or_compressor_stressed = true;
      res.ok = false;
    }

    res.top_external_processes = external_procs;
    std::sort(res.top_external_processes.begin(),
              res.top_external_processes.end(),
              [](const ExternalProcessMemoryInfo &a,
                 const ExternalProcessMemoryInfo &b) {
                if (a.phys_footprint_bytes != b.phys_footprint_bytes) {
                  return a.phys_footprint_bytes > b.phys_footprint_bytes;
                }
                return a.pid < b.pid;
              });
    for (const auto &p : res.top_external_processes) {
      res.external_processes_bytes =
          sat_add(res.external_processes_bytes, p.phys_footprint_bytes);
    }

    if (!res.ok) {
      std::string msg = "Host pre-load memory safety preflight failed:";
      if (res.wired_limit_insufficient) {
        msg += " iogpu.wired_limit_mb too low (" + format_gib_1dp(live_wired) +
               " GiB < required " +
               format_gib_1dp(res.required_wired_limit_bytes) +
               " GiB; run `sudo sysctl -w iogpu.wired_limit_mb=" +
               std::to_string(res.recommended_wired_limit_mb) + "`).";
      }
      if (res.host_headroom_insufficient) {
        msg += " insufficient conservative UMA headroom (required=" +
               format_gib_1dp(req.required_metal_bytes) +
               " GiB, available=" +
               format_gib_1dp(res.estimated_available_headroom_bytes) +
               " GiB, deficit=" + format_gib_1dp(res.headroom_deficit_bytes) +
               " GiB).";
      }
      if (res.os_pressure_high) {
        msg += " macOS memory pressure is elevated (level=" +
               std::to_string(stats.os_memory_pressure_level) + ").";
      }
      if (res.swap_or_compressor_stressed) {
        msg += " compressed memory is stressed (" +
               format_gib_1dp(res.compressed_bytes) + " GiB > safe limit " +
               format_gib_1dp(req.max_safe_compressed_bytes) + " GiB).";
      }
      if (!res.top_external_processes.empty()) {
        msg += " Top external memory consumers to quit/free:";
        const std::size_t n =
            std::min<std::size_t>(res.top_external_processes.size(), 5U);
        for (std::size_t i = 0; i < n; ++i) {
          const auto &p = res.top_external_processes[i];
          msg += (i == 0U ? " " : ", ") + p.name + " (" +
                 format_gib_1dp(p.phys_footprint_bytes) +
                 " GiB, pid=" + std::to_string(p.pid) + ")";
        }
        msg += ".";
      }
      res.summary = std::move(msg);
    } else if (is_256g_dsv41 && res.recommended_wired_limit_mb > 0ULL &&
               live_wired > 0ULL &&
               live_wired < (res.recommended_wired_limit_mb * kMiB)) {
      res.summary = "Advisory: iogpu.wired_limit_mb (" +
                    format_gib_1dp(live_wired) +
                    " GiB) is below recommended 250 GiB; run `sudo sysctl -w "
                    "iogpu.wired_limit_mb=" +
                    std::to_string(res.recommended_wired_limit_mb) + "`.";
    }
  } catch (...) {
  }
  return res;
}

HostLoadPreflightResult run_host_load_preflight(
    const HostLoadPreflightRequest &req,
    const std::vector<std::int32_t> &exclude_pids) noexcept {
  const HostMemoryStats stats = sample_host_memory_stats();
  HostLoadPreflightResult initial = evaluate_host_load_preflight(req, stats);
  if (!initial.ok || initial.host_headroom_insufficient ||
      initial.swap_or_compressor_stressed) {
    const auto procs = sample_top_external_memory_processes(
        8U, 256ULL << 20, exclude_pids);
    return evaluate_host_load_preflight(req, stats, procs);
  }
  return initial;
}

} // namespace omlx::m5
