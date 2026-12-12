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
#include <condition_variable>
#include <cstdint>
#include <deque>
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
  std::string id;
  std::string api_alias;
  std::string model_dir;
  std::string state;            // "loading" | "unloading" | "failed"
  std::string phase;            // "preparing" | "verifying" | "uploading" | "initializing" | "draft_verifying" | "draft_uploading" | "unloading"
  std::uint64_t bytes_done = 0;
  std::uint64_t bytes_total = 0;
  double progress = 0.0;        // 0.0 ... 1.0
  double bytes_per_second = 0.0;
  std::string error;
  std::int64_t updated_at_ms = 0;
};

struct ModelInstance {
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
};

using omlx::m5::compute_default_uma_memory_budget_bytes;
using omlx::m5::default_uma_memory_budget_bytes;
using omlx::m5::detect_physical_memory_bytes;

class MultiModelHost final {
public:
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

  [[nodiscard]] std::shared_ptr<ModelInstance>
  find_model(std::string_view model_id) const;

  [[nodiscard]] std::vector<std::shared_ptr<ModelInstance>> models() const;
  [[nodiscard]] std::size_t model_count() const;
  [[nodiscard]] std::string primary_model_id() const;
  [[nodiscard]] bool all_running() const;
  [[nodiscard]] bool is_stopping() const noexcept {
    return stopping_.load(std::memory_order_acquire);
  }

  // Trims caches on currently idle backends until target_free_bytes are
  // reclaimed (or all idle backends have been trimmed). Returns total bytes
  // reported freed.
  std::uint64_t trim_idle_caches(std::uint64_t target_free_bytes);

  // Trims cache on a specific loaded model.
  TrimCacheReport trim_model_cache(std::string_view model_id,
                                   std::uint64_t target_free_bytes = 0);

  [[nodiscard]] std::uint64_t total_memory_budget_bytes() const noexcept {
    return total_memory_budget_bytes_;
  }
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
  [[nodiscard]] double resolve_effective_prefix_cache_gb(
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

  std::uint64_t compute_model_load_budget(const ModelServeConfig &model_cfg);
  void set_transition_state(ModelTransitionState state);
  void clear_transition_state(std::string_view model_id);
  void ensure_lifecycle_worker_locked();
  void lifecycle_worker_loop();
  void idle_reaper_loop();

  struct PrefixCacheShareMeta {
    bool explicit_gb = false;
    double weight = 1.0;
  };

  std::uint64_t total_memory_budget_bytes_ = 0;
  std::shared_ptr<omlx::m5::GpuExecutionArbiter> gpu_arbiter_;
  std::shared_ptr<omlx::m5::UmaMemoryArbiter> uma_arbiter_;
  std::atomic<double> shared_prefix_cache_budget_gb_{0.0};

  mutable std::mutex models_mutex_;
  std::unordered_map<std::string, std::shared_ptr<ModelInstance>> models_by_id_;
  std::unordered_map<std::string, std::int64_t> last_activity_epoch_s_;
  std::unordered_map<std::string, PrefixCacheShareMeta> prefix_cache_meta_;
  std::vector<std::shared_ptr<ModelInstance>> model_order_;

  mutable std::mutex transitions_mutex_;
  std::unordered_map<std::string, ModelTransitionState> transitions_;
  std::vector<std::string> transition_order_;

  std::mutex lifecycle_mutex_;
  std::condition_variable lifecycle_cv_;
  std::deque<LifecycleJob> lifecycle_queue_;
  std::thread lifecycle_thread_;

  std::mutex coord_mutex_;
  std::unordered_map<std::string, SchedulerHint> last_scheduler_hint_;
  std::atomic<bool> gpu_contended_{false};
  std::atomic<std::uint64_t> contention_transitions_{0};
  std::atomic<bool> stopping_{false};

  std::mutex reaper_mutex_;
  std::condition_variable reaper_cv_;
  std::uint64_t idle_timeout_seconds_ = 0;
  std::thread reaper_thread_;
};

} // namespace omlx::m5::serve
