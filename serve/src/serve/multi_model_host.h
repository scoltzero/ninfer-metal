#pragma once

#include "omlx_m5/gpu_arbiter.h"
#include "omlx_m5/uma_memory_arbiter.h"
#include "omlx_m5/vision.h"
#include "serve/chat_template.h"
#include "serve/config.h"
#include "serve/engine_router.h"
#include "serve/provider_registry.h"
#include "serve/tokenizer.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace omlx::m5::serve {

struct ModelTransitionState {
  std::uint64_t instance_id = 0;
  std::string id;
  std::string api_alias;
  std::string model_dir;
  std::string state;            // "loading" | "unloading" | "failed" | "yielded"
  std::string phase;            // "preparing" | "verifying" | "uploading" | "initializing" | "draft_verifying" | "draft_uploading" | "unloading" | "yielded"
  std::uint64_t bytes_done = 0;
  std::uint64_t bytes_total = 0;
  double progress = 0.0;        // 0.0 ... 1.0
  double bytes_per_second = 0.0;
  std::string error;
  std::int64_t updated_at_ms = 0;
};

struct ModelInstance {
  std::uint64_t instance_id = 0;
  std::string id;
  std::string api_alias;
  nlohmann::json generation_defaults = nlohmann::json::object();
  std::string provider_id = "io.ninfer.metal";
  std::string backend_mode = "inproc"; // "inproc" | "sidecar"
  std::shared_ptr<EngineRouter> router;
  std::shared_ptr<Tokenizer> tokenizer;
  std::shared_ptr<ChatTemplate> chat_template;
  std::int32_t max_context = 32768;
  std::int32_t max_concurrency = 1;
  std::uint64_t allocated_budget_bytes = 0;
  std::uint64_t estimated_resident_bytes_override = 0;
  std::uint64_t sidecar_engram_reserve_bytes = 0;
  bool pinned = false;
  bool kvmem_persisted_capable = false;
  std::uint64_t kvmem_cap_bytes = 0; // 0 = auto (uses shared SSD pool)
  std::string lora_adapter;
  std::string lora_mode = "merge";
  std::optional<PrefillAneMode> configured_ane_mode;
  std::optional<KvAccelMode> configured_kv_accel_mode;
  std::optional<RopeScalingMode> configured_rope_scaling_mode;
  std::int32_t max_output_tokens = 0;
  std::map<std::string, std::int32_t> thinking_effort_budgets;
  ModelScaleProfile scale_profile{};
  ModelServeConfig source_config{};
  // [VISION:Qwen-VL] Resolved multimodal capability and pixel budget.
  bool vision_enabled = false;
  std::int64_t vision_max_pixels = 2073600;
  omlx::m5::QwenVisionConfig vision_config{};
  // Load-time concurrency slot capacity preflight advisory.
  std::string preflight_slot_warning;
  std::uint64_t preflight_slot_shortfall_bytes = 0;
  bool preflight_recommend_mmap_ple = false;
  std::vector<omlx::m5::ExternalMemoryProcess> preflight_top_external_processes;
};

struct YieldedModelEntry {
  std::uint64_t instance_id = 0;
  std::string id;
  std::string api_alias;
  ModelServeConfig config;
  bool pinned = false;
  bool kvmem_persisted = false;
  bool auto_restore_eligible = false;
  std::uint64_t estimated_resident_bytes = 0;
  std::string reason; // "hard_memory_pressure" | "emergency_memory_pressure"
  std::int64_t yielded_at_ms = 0;
};

struct MemoryGuardOptions {
  bool enabled = true;
  omlx::m5::UmaGuardTier tier = omlx::m5::UmaGuardTier::Balanced;
  std::optional<std::uint64_t> custom_ceiling_bytes;
  std::uint64_t auto_restore_cooldown_seconds = 90;
  std::uint32_t auto_restore_cooldown_ms_override = 0; // 0 => seconds * 1000
  std::uint32_t active_poll_interval_ms = 1000;
  std::uint32_t idle_poll_interval_ms = 3000;
  bool enable_os_pressure_monitor = true;
  omlx::m5::HostMemorySampler sampler;
  ProviderRegistry provider_registry;
};

using omlx::m5::compute_default_uma_memory_budget_bytes;
using omlx::m5::default_uma_memory_budget_bytes;
using omlx::m5::detect_physical_memory_bytes;

struct SsdCachePoolConfig {
  std::string mode = "auto";
  std::vector<SsdCacheVolumeConfig> volumes;
  std::string fallback_disk_path;
  double fallback_disk_gb = -1.0;
  std::uint64_t hot_idle_demote_seconds = 900;
  std::uint64_t cold_ttl_seconds = 3600;
  bool cold_ttl_include_pinned = false;
  std::uint32_t sweep_interval_seconds = 30;
};

struct SsdPoolVolumeSnapshot {
  std::string cache_root;
  std::string mount_point;
  std::uint32_t priority = 0;
  bool enabled = true;
  bool is_internal = true;
  bool mounted = true;
  std::string failure_reason;
  bool is_manual_cap = false;
  std::uint64_t quota_bytes = 0;
  std::uint64_t total_bytes = 0;
  std::uint64_t available_bytes = 0;
  std::uint64_t used_bytes = 0;
  std::uint64_t page_used_bytes = 0;
  std::uint64_t session_used_bytes = 0;
  std::uint64_t active_sessions = 0;
  std::uint64_t dormant_used_bytes = 0;
  std::uint64_t dormant_sessions = 0;
  std::uint64_t oldest_session_unix_ms = 0;
};

struct SsdCachePoolSnapshot {
  std::string mode = "auto";
  std::uint64_t hot_idle_demote_seconds = 900;
  std::uint64_t cold_ttl_seconds = 3600;
  bool cold_ttl_include_pinned = false;
  std::uint64_t total_quota_bytes = 0;
  std::uint64_t total_used_bytes = 0;
  std::uint64_t total_dormant_used_bytes = 0;
  std::uint64_t total_sessions = 0;
  std::uint64_t last_sweep_unix_ms = 0;
  std::uint64_t cumulative_hot_demoted_entries = 0;
  std::uint64_t cumulative_hot_dedup_dropped_entries = 0;
  std::uint64_t cumulative_cold_ttl_deleted_sessions = 0;
  std::uint64_t cumulative_cold_quota_evicted_sessions = 0;
  std::vector<SsdPoolVolumeSnapshot> volumes;
};

class MultiModelHost final {
public:
  using ModelInstanceFactory = std::function<ModelInstance(const ModelServeConfig &)>;

  // If total_memory_budget_bytes == 0, defaults to
  // default_uma_memory_budget_bytes() (tiered 65%-81% of physical RAM).
  explicit MultiModelHost(std::uint64_t total_memory_budget_bytes = 0);
  ~MultiModelHost();

  MultiModelHost(const MultiModelHost &) = delete;
  MultiModelHost &operator=(const MultiModelHost &) = delete;

  // Loads a model using O(1) SPI v2 provider resolution (either in-process
  // miv Engine or spawned Path B UdsSidecarBackend) while applying UMA budget
  // coordination and idle cache trimming if needed.
  std::shared_ptr<ModelInstance>
  load_model(const ModelServeConfig &model_cfg,
             const ProviderRegistry &registry,
             std::size_t planned_model_count = 1);

  // Registers a pre-built ModelInstance (used by single-model compatibility
  // wrappers and tests) and wires contention coordination onto its router.
  std::shared_ptr<ModelInstance> add_model(ModelInstance instance);

  // Injects a synthetic ModelInstance factory for deterministic tests.
  void set_model_instance_factory_for_testing(ModelInstanceFactory factory);

  [[nodiscard]] std::shared_ptr<ModelInstance>
  find_model(std::string_view model_id) const;

  [[nodiscard]] std::vector<std::shared_ptr<ModelInstance>> models() const;
  [[nodiscard]] std::size_t model_count() const;
  [[nodiscard]] std::uint64_t models_generation() const noexcept {
    return models_generation_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::string primary_model_id() const;
  [[nodiscard]] bool all_running() const;
  [[nodiscard]] bool is_stopping() const noexcept {
    return stopping_.load(std::memory_order_acquire);
  }

  // Trims caches on currently idle backends until target_free_bytes are
  // reclaimed (or all idle backends have been trimmed). Returns total bytes
  // reported freed.
  std::uint64_t trim_idle_caches(std::uint64_t target_free_bytes);

  // Clears L1 RAM hot prefix caches across all running models (skipping only
  // entries held by waiting leases, and keeping SharedPinned unless
  // include_pinned is true) without writing to L2 SSD cold storage.
  TrimCacheReport clear_all_hot_caches(bool include_pinned = true);
  TrimCacheReport clear_all_vision_caches();

  // Triggers Soft-tier KV hibernation / warm cache trim on idle loaded models
  // (using Module F.3 NVMe offload when kvmem/spill is configured on the model).
  std::uint64_t hibernate_idle_models_for_pressure();

  // Trims cache on a specific loaded model.
  TrimCacheReport trim_model_cache(std::string_view model_id,
                                   std::uint64_t target_free_bytes = 0);

  // Dynamic concurrency slot management (shrink idle secondary slots / reprobe & expand).
  [[nodiscard]] SlotControlReport
  shrink_model_idle_slots(std::string_view model_id,
                          std::uint64_t target_free_bytes = 0);
  [[nodiscard]] SlotControlReport
  expand_model_slots(std::string_view model_id, std::size_t target_slots = 0);
  [[nodiscard]] SlotControlReport shrink_all_idle_slots();

  [[nodiscard]] std::uint64_t total_memory_budget_bytes() const noexcept {
    return total_memory_budget_bytes_;
  }
  [[nodiscard]] std::uint64_t effective_memory_budget_bytes() const noexcept;
  [[nodiscard]] std::uint64_t total_resident_memory_bytes() const;
  [[nodiscard]] std::uint64_t remaining_memory_budget_bytes() const;

  [[nodiscard]] bool is_gpu_contended() const noexcept {
    return gpu_contended_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint64_t contention_transitions() const noexcept {
    return contention_transitions_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::shared_ptr<const omlx::m5::GpuExecutionArbiter>
  gpu_arbiter() const noexcept {
    return gpu_arbiter_;
  }
  [[nodiscard]] std::shared_ptr<omlx::m5::UmaMemoryArbiter>
  uma_arbiter() const noexcept {
    return uma_arbiter_;
  }

  // Configures the server-wide shared prefix cache budget (GiB) distributed
  // proportionally across loaded models without an explicit per-model setting.
  void set_shared_prefix_cache_budget_gb(double global_gb) noexcept;
  [[nodiscard]] double shared_prefix_cache_budget_gb() const noexcept {
    return shared_prefix_cache_budget_gb_.load(std::memory_order_relaxed);
  }
  void set_shared_prefix_cache_elastic_max_gb(
      double global_elastic_max_gb) noexcept;
  [[nodiscard]] double shared_prefix_cache_elastic_max_gb() const noexcept {
    return shared_prefix_cache_elastic_max_gb_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] double resolve_effective_prefix_cache_gb(
      const ModelServeConfig &model_cfg,
      std::span<const ModelServeConfig> planned_models = {}) const;
  [[nodiscard]] double resolve_effective_prefix_cache_elastic_max_gb(
      const ModelServeConfig &model_cfg,
      std::span<const ModelServeConfig> planned_models = {}) const;

  // Recomputes active model count and dispatches SchedulerHint updates to
  // backends as cross-model contention begins/changes/ends.
  void update_contention_hints();

  // Unloads a resident model cleanly, releasing its EngineRouter and GPU memory.
  bool unload_model(std::string_view model_id, bool force = false);

  // Live in-flight model load/unload/failure transitions (for /health & UI progress).
  [[nodiscard]] std::vector<ModelTransitionState> transitions() const;
  [[nodiscard]] std::optional<ModelTransitionState>
  find_transition(std::string_view model_id) const;

  // Schedules asynchronous hot-load or hot-unload on the host's serial
  // lifecycle worker thread without stopping the HTTP server or other models.
  ModelTransitionState start_async_load(ModelServeConfig model_cfg,
                                        ProviderRegistry registry,
                                        bool replace_existing = false);
  ModelTransitionState start_async_unload(std::string_view model_id,
                                          bool force = false);

  // Records recent activity for a model so idle_timeout does not evict it early.
  void touch_model_activity(std::string_view model_id);

  // Starts a background idle reaper that unloads models after `idle_timeout_seconds`
  // of zero active requests (0 disables automatic unloading).
  void start_idle_reaper(std::uint64_t idle_timeout_seconds);

  // Background host memory pressure guard: Soft KV hibernation, Hard non-Pinned
  // yield, Emergency Pinned yield + cooldown auto-restore, and lazy on-demand wake.
  void start_memory_guard(MemoryGuardOptions options);
  void stop_memory_guard();
  void notify_memory_pressure();

  // Shared SSD KV cache pool coordinator (hot->cold idle demotion, cold TTL GC,
  // dormant subdir TTL, and cross-model per-volume quota enforcement).
  void configure_ssd_cache_pool(SsdCachePoolConfig config);
  void start_ssd_cache_coordinator();
  void stop_ssd_cache_coordinator();
  [[nodiscard]] SsdCachePoolPlan current_ssd_cache_pool_plan() const;
  [[nodiscard]] SsdCachePoolSnapshot ssd_cache_pool_snapshot() const;
  KvCacheReapReport run_ssd_cache_sweep_once(std::uint64_t now_unix_ms_override = 0);
  KvCacheReapReport clear_all_cold_caches(bool include_pinned = true,
                                          bool include_dormant = true);
  [[nodiscard]] bool admission_paused() const noexcept {
    return admission_paused_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::vector<YieldedModelEntry> yielded_models() const;
  [[nodiscard]] std::optional<YieldedModelEntry>
  find_yielded_model(std::string_view key) const;
  bool wake_yielded_model(const std::string &model_id,
                          std::string *error_out = nullptr,
                          int *http_status_out = nullptr);
  [[nodiscard]] bool wait_for_loading_model(
      std::string_view model_id, std::chrono::milliseconds timeout,
      std::string *error_out = nullptr) const;
  bool set_model_pinned(std::string_view model_id, bool pinned);

  // Cleanly stops all routers and shuts down all inproc and sidecar backends.
  void stop_all();

private:
  struct LifecycleJob {
    enum class Kind { Load, Unload };
    Kind kind = Kind::Load;
    ModelServeConfig model_cfg;
    ProviderRegistry registry;
    std::string model_id;
    bool replace_existing = false;
    bool force = false;
  };

  struct WakeCoalesceState {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    bool ok = false;
    int http_status = 500;
    std::string error;
  };

  std::uint64_t compute_model_load_budget(const ModelServeConfig &model_cfg);
  void set_transition_state(ModelTransitionState state);
  void clear_transition_state(std::string_view model_id);
  void ensure_lifecycle_worker_locked();
  void lifecycle_worker_loop();
  void idle_reaper_loop();
  void memory_guard_loop();
  void ssd_cache_coordinator_loop();
  bool yield_model_for_pressure(const std::string &model_id,
                                std::string_view reason,
                                bool auto_restore_eligible);
  [[nodiscard]] std::optional<std::string>
  select_pressure_victim_id(bool include_pinned) const;
  std::uint64_t evict_idle_unpinned_for_target(std::uint64_t required_bytes,
                                               std::string_view incoming_id,
                                               std::string_view yield_reason);
  void cache_provider_registry(const ProviderRegistry &registry);
  [[nodiscard]] ProviderRegistry cached_or_guard_registry() const;
  bool erase_yielded_model_locked(std::string_view key,
                                  std::string *erased_id_out = nullptr);

  struct PrefixCacheShareMeta {
    bool explicit_gb = false;
    double weight = 1.0;
  };

  bool explicit_total_memory_budget_ = false;
  std::uint64_t total_memory_budget_bytes_ = 0;
  std::shared_ptr<omlx::m5::GpuExecutionArbiter> gpu_arbiter_;
  std::shared_ptr<omlx::m5::UmaMemoryArbiter> uma_arbiter_;
  std::atomic<double> shared_prefix_cache_budget_gb_{0.0};
  std::atomic<double> shared_prefix_cache_elastic_max_gb_{-1.0};

  mutable std::mutex models_mutex_;
  std::atomic<std::uint64_t> models_generation_{1ULL};
  std::atomic<std::uint64_t> next_instance_id_{1ULL};
  std::unordered_map<std::string, std::shared_ptr<ModelInstance>> models_by_id_;
  std::unordered_map<std::string, std::int64_t> last_activity_epoch_s_;
  std::unordered_map<std::string, std::int64_t> last_activity_epoch_ms_;
  std::unordered_map<std::string, std::int64_t> last_hibernated_activity_s_;
  std::unordered_map<std::string, PrefixCacheShareMeta> prefix_cache_meta_;
  std::vector<std::shared_ptr<ModelInstance>> model_order_;
  std::unordered_map<std::string, YieldedModelEntry> yielded_models_;
  std::vector<std::string> yielded_order_;
  ModelInstanceFactory test_model_factory_;

  mutable std::mutex transitions_mutex_;
  mutable std::condition_variable transitions_cv_;
  std::unordered_map<std::string, ModelTransitionState> transitions_;
  std::vector<std::string> transition_order_;

  std::mutex lifecycle_mutex_;
  std::condition_variable lifecycle_cv_;
  std::deque<LifecycleJob> lifecycle_queue_;
  std::thread lifecycle_thread_;

  std::mutex wake_mutex_;
  std::unordered_map<std::string, std::shared_ptr<WakeCoalesceState>>
      in_flight_wakes_;

  std::mutex coord_mutex_;
  std::unordered_map<std::string, SchedulerHint> last_scheduler_hint_;
  std::atomic<bool> gpu_contended_{false};
  std::atomic<std::uint64_t> contention_transitions_{0};
  std::atomic<bool> stopping_{false};
  std::atomic<bool> admission_paused_{false};

  std::mutex reaper_mutex_;
  std::condition_variable reaper_cv_;
  std::uint64_t idle_timeout_seconds_ = 0;
  std::thread reaper_thread_;

  mutable std::mutex guard_mutex_;
  std::condition_variable guard_cv_;
  MemoryGuardOptions guard_options_{};
  ProviderRegistry cached_provider_registry_;
  bool guard_stopping_ = false;
  bool guard_wakeup_requested_ = false;
  std::optional<std::chrono::steady_clock::time_point> headroom_ok_since_;
  std::thread guard_thread_;

  mutable std::mutex ssd_pool_mutex_;
  std::condition_variable ssd_pool_cv_;
  SsdCachePoolConfig ssd_pool_config_{};
  SsdCachePoolSnapshot ssd_pool_snapshot_{};
  bool ssd_pool_stopping_ = false;
  std::thread ssd_pool_thread_;
};

} // namespace omlx::m5::serve
