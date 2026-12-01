#include "serve/multi_model_host.h"

#include "omlx_m5/engine.h"
#include "serve/serve_backend.h"
#include "serve/uds_sidecar_backend.h"

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace omlx::m5::serve {
namespace {

std::int64_t steady_now_ms() noexcept {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

std::uint64_t estimate_model_artifact_bytes(
    const std::filesystem::path &model_dir,
    const std::string &explicit_artifact = {}) noexcept {
  std::error_code ec;
  if (!explicit_artifact.empty()) {
    const auto sz = std::filesystem::file_size(explicit_artifact, ec);
    if (!ec && sz > 0) {
      return sz;
    }
  }
  for (const char *candidate : {"model.miv", "model.omlxm5"}) {
    const auto path = model_dir / candidate;
    const auto sz = std::filesystem::file_size(path, ec);
    if (!ec && sz > 0) {
      return sz;
    }
  }
  std::uint64_t total = 0;
  for (const auto &entry : std::filesystem::directory_iterator(model_dir, ec)) {
    if (ec) {
      break;
    }
    if (!entry.is_regular_file(ec)) {
      continue;
    }
    const auto ext = entry.path().extension().string();
    if (ext == ".miv" || ext == ".omlxm5" || ext == ".safetensors") {
      const auto sz = entry.file_size(ec);
      if (!ec) {
        total += sz;
      }
    }
  }
  return total;
}

void emit_load_progress_stderr(const ModelTransitionState &st) {
  nlohmann::json payload = {
      {"id", st.id},
      {"alias", st.api_alias},
      {"state", st.state},
      {"phase", st.phase},
      {"bytes_done", st.bytes_done},
      {"bytes_total", st.bytes_total},
      {"progress", st.progress},
      {"bytes_per_second", st.bytes_per_second},
  };
  if (!st.error.empty()) {
    payload["error"] = st.error;
  }
  std::cerr << "[ninfer-metal-serve] LOAD_PROGRESS " << payload.dump() << '\n'
            << std::flush;
}

std::string read_file_contents(const std::filesystem::path &path,
                               bool required) {
  std::ifstream input(path, std::ios::in | std::ios::binary);
  if (!input.is_open()) {
    if (required) {
      throw std::runtime_error("failed to open required file: " +
                               path.string());
    }
    return {};
  }
  std::ostringstream out;
  out << input.rdbuf();
  return out.str();
}

} // namespace

std::uint64_t detect_physical_memory_bytes() noexcept {
#ifdef __APPLE__
  std::uint64_t memsize = 0;
  std::size_t len = sizeof(memsize);
  if (::sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0 &&
      memsize > 0) {
    return memsize;
  }
#endif
  return 0;
}

std::uint64_t compute_default_uma_memory_budget_bytes(
    std::uint64_t phys_bytes, std::uint64_t recommended_ws_bytes) noexcept {
  if (phys_bytes == 0) {
    return 0;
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
  } else {
    ratio = 0.81;
  }
  const auto tiered =
      static_cast<std::uint64_t>(static_cast<double>(phys_bytes) * ratio);
  if (recommended_ws_bytes > 0) {
    return std::min(tiered, recommended_ws_bytes);
  }
  return tiered;
}

std::uint64_t default_uma_memory_budget_bytes() noexcept {
  return compute_default_uma_memory_budget_bytes(detect_physical_memory_bytes());
}

MultiModelHost::MultiModelHost(std::uint64_t total_memory_budget_bytes)
    : total_memory_budget_bytes_(total_memory_budget_bytes > 0
                                     ? total_memory_budget_bytes
                                     : default_uma_memory_budget_bytes()) {}

MultiModelHost::~MultiModelHost() { stop_all(); }

std::uint64_t MultiModelHost::total_resident_memory_bytes() const {
  std::vector<std::shared_ptr<ModelInstance>> snapshot = models();
  std::uint64_t sum = 0;
  for (const auto &m : snapshot) {
    if (m != nullptr && m->router != nullptr) {
      sum += m->router->resident_memory_bytes();
    }
  }
  return sum;
}

std::uint64_t MultiModelHost::remaining_memory_budget_bytes() const {
  if (total_memory_budget_bytes_ == 0) {
    return 0;
  }
  const std::uint64_t used = total_resident_memory_bytes();
  return total_memory_budget_bytes_ > used ? (total_memory_budget_bytes_ - used)
                                           : 0ULL;
}

std::uint64_t MultiModelHost::trim_idle_caches(std::uint64_t target_free_bytes) {
  const auto snapshot = models();
  std::uint64_t total_freed = 0;
  for (const auto &m : snapshot) {
    if (m == nullptr || m->router == nullptr || !m->router->is_running()) {
      continue;
    }
    if (m->router->active_requests() > 0) {
      continue;
    }
    const std::uint64_t need =
        (target_free_bytes > total_freed) ? (target_free_bytes - total_freed) : 0;
    try {
      const auto report = m->router->trim_cache(need);
      total_freed += report.freed_bytes;
    } catch (...) {
      // Best-effort trim across heterogeneous providers.
    }
    if (target_free_bytes > 0 && total_freed >= target_free_bytes) {
      break;
    }
  }
  return total_freed;
}

TrimCacheReport
MultiModelHost::trim_model_cache(std::string_view model_id,
                                 std::uint64_t target_free_bytes) {
  auto model = find_model(model_id);
  if (model == nullptr || model->router == nullptr) {
    throw std::invalid_argument("unknown model id for trim_cache: " +
                                std::string(model_id));
  }
  return model->router->trim_cache(target_free_bytes);
}

std::uint64_t
MultiModelHost::compute_model_load_budget(const ModelServeConfig &model_cfg) {
  const std::uint64_t explicit_budget = model_cfg.memory_budget_bytes;
  if (total_memory_budget_bytes_ == 0) {
    return explicit_budget;
  }

  std::uint64_t used = total_resident_memory_bytes();
  std::uint64_t available =
      total_memory_budget_bytes_ > used ? (total_memory_budget_bytes_ - used) : 0;

  // Under memory pressure (available < explicit_budget, or >85% budget already
  // resident), trim idle caches from previously loaded models first.
  const std::uint64_t pressure_threshold =
      total_memory_budget_bytes_ / 100ULL * 15ULL;
  if (explicit_budget > 0 && available < explicit_budget) {
    (void)trim_idle_caches(explicit_budget - available);
    used = total_resident_memory_bytes();
    available = total_memory_budget_bytes_ > used
                    ? (total_memory_budget_bytes_ - used)
                    : 0;
  } else if (explicit_budget == 0 && available < pressure_threshold) {
    (void)trim_idle_caches(pressure_threshold - available);
    used = total_resident_memory_bytes();
    available = total_memory_budget_bytes_ > used
                    ? (total_memory_budget_bytes_ - used)
                    : 0;
  }

  if (explicit_budget > 0) {
    return available > 0 ? std::min(explicit_budget, available)
                         : explicit_budget;
  }
  return available;
}

std::shared_ptr<ModelInstance>
MultiModelHost::load_model(const ModelServeConfig &model_cfg,
                           const ProviderRegistry &registry) {
  const std::filesystem::path model_dir(expand_user_path(model_cfg.model_dir));
  if (model_dir.empty() || !std::filesystem::is_directory(model_dir)) {
    throw std::runtime_error("model directory does not exist: " +
                             model_dir.string());
  }

  const std::string model_id = resolve_model_id(model_cfg);
  if (find_model(model_id) != nullptr) {
    throw std::invalid_argument("duplicate model id: " + model_id);
  }

  const ProviderResolution resolution = resolve_provider(model_cfg, registry);
  const std::uint64_t initial_est_bytes = estimate_model_artifact_bytes(
      model_dir, resolution.resolved_artifact_path);

  ModelTransitionState initial_state{
      .id = model_id,
      .api_alias = model_cfg.api_alias,
      .model_dir = model_dir.string(),
      .state = "loading",
      .phase = "preparing",
      .bytes_done = 0,
      .bytes_total = initial_est_bytes,
      .progress = 0.01,
      .bytes_per_second = 0.0,
      .updated_at_ms = steady_now_ms(),
  };
  set_transition_state(initial_state);
  emit_load_progress_stderr(initial_state);

  try {
    const std::string tokenizer_json =
        read_file_contents(model_dir / "tokenizer.json", true);
    const std::string tokenizer_config_json =
        read_file_contents(model_dir / "tokenizer_config.json", false);

    auto tokenizer = std::make_shared<Tokenizer>(TokenizerResources{
        .tokenizer_json = tokenizer_json,
        .tokenizer_config_json = tokenizer_config_json,
    });

    auto chat_template = std::make_shared<ChatTemplate>(ChatTemplate::load(
        model_dir, *tokenizer, expand_user_path(model_cfg.chat_template)));

    LoadOptions load_options = to_load_options(model_cfg);
    if (!resolution.resolved_artifact_path.empty() &&
        !load_options.path_overrides.contains("artifact")) {
      load_options.path_overrides["artifact"] =
          resolution.resolved_artifact_path;
    }

    const std::uint64_t budget_bytes = compute_model_load_budget(model_cfg);
    load_options.memory_budget_bytes = budget_bytes;

    struct EmitThrottle {
      std::mutex mutex;
      std::int64_t last_emit_ms = 0;
      std::string last_phase;
    };
    auto throttle = std::make_shared<EmitThrottle>();
    load_options.progress_callback =
        [this, model_id, api_alias = model_cfg.api_alias,
         dir_str = model_dir.string(), initial_est_bytes,
         throttle](const LoadProgress &p) {
          const std::int64_t now_ms = steady_now_ms();
          ModelTransitionState st{
              .id = model_id,
              .api_alias = api_alias,
              .model_dir = dir_str,
              .state = "loading",
              .phase = p.phase.empty() ? std::string("loading") : p.phase,
              .bytes_done = p.bytes_done,
              .bytes_total =
                  p.bytes_total > 0 ? p.bytes_total : initial_est_bytes,
              .progress = std::clamp(p.progress, 0.0, 0.99),
              .bytes_per_second =
                  (std::isfinite(p.bytes_per_second) && p.bytes_per_second > 0.0)
                      ? p.bytes_per_second
                      : 0.0,
              .updated_at_ms = now_ms,
          };
          set_transition_state(st);
          bool should_emit = false;
          {
            std::lock_guard lock(throttle->mutex);
            if (st.phase != throttle->last_phase ||
                now_ms - throttle->last_emit_ms >= 100) {
              throttle->last_phase = st.phase;
              throttle->last_emit_ms = now_ms;
              should_emit = true;
            }
          }
          if (should_emit) {
            emit_load_progress_stderr(st);
          }
        };

    std::shared_ptr<ServeBackend> backend;
    if (resolution.use_sidecar) {
      if (!resolution.sidecar_provider.has_value()) {
        throw std::runtime_error(
            "internal error: sidecar resolution missing manifest");
      }
      UdsSidecarOptions sidecar_opts;
      sidecar_opts.provider_id = resolution.provider_id;
      sidecar_opts.binary_path = resolution.sidecar_provider->binary_path;
      sidecar_opts.load_options = load_options;
      sidecar_opts.rolling_prefix_cache = model_cfg.rolling_prefix_cache;
      sidecar_opts.prefix_cache_gb = model_cfg.prefix_cache_gb;
      backend = std::make_shared<UdsSidecarBackend>(std::move(sidecar_opts));
    } else {
      const std::uint64_t before_fp = current_process_phys_footprint_bytes();
      std::shared_ptr<Engine> engine(Engine::create(load_options));
      const std::uint64_t after_fp = current_process_phys_footprint_bytes();
      const std::uint64_t delta_fp =
          after_fp > before_fp ? (after_fp - before_fp) : 0ULL;
      backend = std::make_shared<LocalEngineBackend>(
          std::move(engine), delta_fp, resolution.provider_id);
    }

    auto router = std::make_shared<EngineRouter>(
        backend, chat_template->metadata().eos_token_ids);

    ModelInstance inst;
    inst.id = model_id;
    inst.api_alias = model_cfg.api_alias;
    inst.generation_defaults = model_cfg.generation_defaults;
    inst.provider_id = backend->provider_id();
    inst.backend_mode = backend->backend_mode();
    inst.router = std::move(router);
    inst.tokenizer = std::move(tokenizer);
    inst.chat_template = std::move(chat_template);
    inst.max_context = load_options.max_context;
    inst.max_concurrency = load_options.max_concurrency;
    inst.allocated_budget_bytes = budget_bytes;
    inst.lora_adapter = load_options.lora_adapter;
    inst.lora_mode = load_options.lora_mode;
    inst.configured_ane_mode = effective_load_prefill_ane_mode(load_options);
    inst.configured_kv_accel_mode = load_options.kv_accel_mode;
    inst.configured_rope_scaling_mode = load_options.rope_scaling_mode;
    auto added = add_model(std::move(inst));
    clear_transition_state(model_id);
    emit_load_progress_stderr(ModelTransitionState{
        .id = model_id,
        .api_alias = model_cfg.api_alias,
        .model_dir = model_dir.string(),
        .state = "ready",
        .phase = "ready",
        .bytes_done = initial_est_bytes,
        .bytes_total = initial_est_bytes,
        .progress = 1.0,
        .bytes_per_second = 0.0,
        .updated_at_ms = steady_now_ms(),
    });
    return added;
  } catch (const std::exception &ex) {
    ModelTransitionState failed{
        .id = model_id,
        .api_alias = model_cfg.api_alias,
        .model_dir = model_dir.string(),
        .state = "failed",
        .phase = "failed",
        .bytes_done = 0,
        .bytes_total = initial_est_bytes,
        .progress = 0.0,
        .bytes_per_second = 0.0,
        .error = ex.what(),
        .updated_at_ms = steady_now_ms(),
    };
    set_transition_state(failed);
    emit_load_progress_stderr(failed);
    throw;
  } catch (...) {
    ModelTransitionState failed{
        .id = model_id,
        .api_alias = model_cfg.api_alias,
        .model_dir = model_dir.string(),
        .state = "failed",
        .phase = "failed",
        .bytes_done = 0,
        .bytes_total = initial_est_bytes,
        .progress = 0.0,
        .bytes_per_second = 0.0,
        .error = "unknown error while loading model",
        .updated_at_ms = steady_now_ms(),
    };
    set_transition_state(failed);
    emit_load_progress_stderr(failed);
    throw;
  }
}

std::shared_ptr<ModelInstance>
MultiModelHost::add_model(ModelInstance instance) {
  if (instance.id.empty()) {
    throw std::invalid_argument("ModelInstance requires a non-empty id");
  }
  if (instance.router == nullptr || instance.tokenizer == nullptr ||
      instance.chat_template == nullptr) {
    throw std::invalid_argument(
        "ModelInstance requires non-null router, tokenizer, and chat_template");
  }
  if (instance.provider_id.empty()) {
    instance.provider_id = instance.router->provider_id();
  }
  if (instance.backend_mode.empty()) {
    instance.backend_mode = instance.router->backend_mode();
  }

  auto shared = std::make_shared<ModelInstance>(std::move(instance));
  {
    std::lock_guard lock(models_mutex_);
    if (models_by_id_.contains(shared->id)) {
      throw std::invalid_argument("duplicate model id: " + shared->id);
    }
    if (!shared->api_alias.empty() && shared->api_alias != shared->id) {
      if (models_by_id_.contains(shared->api_alias))
        throw std::invalid_argument("duplicate model alias: " + shared->api_alias);
      models_by_id_.emplace(shared->api_alias, shared);
    }
    models_by_id_.emplace(shared->id, shared);
    const auto now_s = std::chrono::duration_cast<std::chrono::seconds>(
                           std::chrono::steady_clock::now().time_since_epoch())
                           .count();
    last_activity_epoch_s_[shared->id] = now_s;
    model_order_.push_back(shared);
  }

  shared->router->set_activity_callback([this] { update_contention_hints(); });
  return shared;
}

std::shared_ptr<ModelInstance>
MultiModelHost::find_model(std::string_view model_id) const {
  std::lock_guard lock(models_mutex_);
  const auto it = models_by_id_.find(std::string(model_id));
  if (it == models_by_id_.end()) {
    return nullptr;
  }
  return it->second;
}

std::vector<std::shared_ptr<ModelInstance>> MultiModelHost::models() const {
  std::lock_guard lock(models_mutex_);
  return model_order_;
}

std::size_t MultiModelHost::model_count() const {
  std::lock_guard lock(models_mutex_);
  return model_order_.size();
}

std::string MultiModelHost::primary_model_id() const {
  std::lock_guard lock(models_mutex_);
  if (model_order_.empty()) {
    return {};
  }
  return model_order_.front()->id;
}

bool MultiModelHost::all_running() const {
  const auto snapshot = models();
  if (snapshot.empty()) {
    return false;
  }
  for (const auto &m : snapshot) {
    if (m == nullptr || m->router == nullptr || !m->router->is_running()) {
      return false;
    }
  }
  return true;
}

void MultiModelHost::update_contention_hints() {
  if (stopping_.load(std::memory_order_acquire)) {
    return;
  }

  std::lock_guard coord_lock(coord_mutex_);
  if (stopping_.load(std::memory_order_acquire)) {
    return;
  }

  const auto snapshot = models();
  std::size_t active_models = 0;
  for (const auto &m : snapshot) {
    if (m != nullptr && m->router != nullptr && m->router->is_running() &&
        m->router->active_requests() > 0) {
      ++active_models;
    }
  }

  const bool contended = (active_models >= 2);
  const bool prev_contended =
      gpu_contended_.exchange(contended, std::memory_order_acq_rel);
  if (prev_contended != contended) {
    contention_transitions_.fetch_add(1, std::memory_order_relaxed);
  }

  const auto now_s = std::chrono::duration_cast<std::chrono::seconds>(
                         std::chrono::steady_clock::now().time_since_epoch())
                         .count();
  for (const auto &m : snapshot) {
    if (m == nullptr || m->router == nullptr || !m->router->is_running()) {
      continue;
    }
    const bool model_active = m->router->active_requests() > 0;
    if (model_active) {
      std::lock_guard mlock(models_mutex_);
      last_activity_epoch_s_[m->id] = now_s;
    }
    const bool desired = contended && model_active;
    const bool prev = last_contended_hint_[m->id];
    if (desired != prev) {
      last_contended_hint_[m->id] = desired;
      try {
        m->router->set_scheduler_hint(SchedulerHint{.gpu_contended = desired});
      } catch (...) {
        // Ignore transient hint errors if backend is closing.
      }
    }
  }
}

void MultiModelHost::touch_model_activity(std::string_view model_id) {
  const auto now_s = std::chrono::duration_cast<std::chrono::seconds>(
                         std::chrono::steady_clock::now().time_since_epoch())
                         .count();
  std::lock_guard lock(models_mutex_);
  auto it = models_by_id_.find(std::string(model_id));
  if (it != models_by_id_.end() && it->second != nullptr) {
    last_activity_epoch_s_[it->second->id] = now_s;
  }
}

bool MultiModelHost::unload_model(std::string_view model_id, bool force) {
  std::shared_ptr<ModelInstance> victim;
  {
    std::lock_guard lock(models_mutex_);
    auto it = models_by_id_.find(std::string(model_id));
    if (it == models_by_id_.end() || it->second == nullptr) {
      return false;
    }
    victim = it->second;
    if (!force && victim->router != nullptr &&
        victim->router->active_requests() > 0) {
      return false;
    }
    models_by_id_.erase(victim->id);
    if (!victim->api_alias.empty() && victim->api_alias != victim->id) {
      auto ait = models_by_id_.find(victim->api_alias);
      if (ait != models_by_id_.end() && ait->second == victim) {
        models_by_id_.erase(ait);
      }
    }
    last_activity_epoch_s_.erase(victim->id);
    std::erase(model_order_, victim);
  }
  if (victim->router != nullptr) {
    victim->router->set_activity_callback({});
    victim->router->stop();
  }
  {
    std::lock_guard coord_lock(coord_mutex_);
    last_contended_hint_.erase(victim->id);
  }
  const std::string unloaded_id = victim->id;
  victim.reset();
  std::cerr << "[ninfer-metal-serve] Unloaded model '" << unloaded_id << "'\n";
  return true;
}

void MultiModelHost::set_transition_state(ModelTransitionState state) {
  std::lock_guard lock(transitions_mutex_);
  const std::string key = state.id;
  if (!transitions_.contains(key)) {
    transition_order_.push_back(key);
  }
  transitions_[key] = std::move(state);
}

void MultiModelHost::clear_transition_state(std::string_view model_id) {
  std::lock_guard lock(transitions_mutex_);
  const std::string key(model_id);
  transitions_.erase(key);
  std::erase(transition_order_, key);
}

std::vector<ModelTransitionState> MultiModelHost::transitions() const {
  const std::int64_t now_ms = steady_now_ms();
  constexpr std::int64_t kFailedRetentionMs = 15'000;
  std::lock_guard lock(transitions_mutex_);
  std::vector<ModelTransitionState> out;
  out.reserve(transition_order_.size());
  for (const auto &key : transition_order_) {
    const auto it = transitions_.find(key);
    if (it == transitions_.end()) {
      continue;
    }
    if (it->second.state == "failed" &&
        now_ms - it->second.updated_at_ms > kFailedRetentionMs) {
      continue;
    }
    out.push_back(it->second);
  }
  return out;
}

std::optional<ModelTransitionState>
MultiModelHost::find_transition(std::string_view model_id) const {
  std::lock_guard lock(transitions_mutex_);
  const auto it = transitions_.find(std::string(model_id));
  if (it == transitions_.end()) {
    return std::nullopt;
  }
  return it->second;
}

void MultiModelHost::ensure_lifecycle_worker_locked() {
  if (!lifecycle_thread_.joinable() &&
      !stopping_.load(std::memory_order_acquire)) {
    lifecycle_thread_ = std::thread([this] { lifecycle_worker_loop(); });
  }
}

ModelTransitionState
MultiModelHost::start_async_load(ModelServeConfig model_cfg,
                                 ProviderRegistry registry,
                                 bool replace_existing) {
  if (stopping_.load(std::memory_order_acquire)) {
    throw std::runtime_error("server is shutting down");
  }
  const std::filesystem::path model_dir(expand_user_path(model_cfg.model_dir));
  if (model_dir.empty() || !std::filesystem::is_directory(model_dir)) {
    throw std::invalid_argument("model directory does not exist: " +
                                model_dir.string());
  }
  const std::string model_id = resolve_model_id(model_cfg);
  const ProviderResolution resolution = resolve_provider(model_cfg, registry);
  const std::uint64_t est_bytes = estimate_model_artifact_bytes(
      model_dir, resolution.resolved_artifact_path);

  ModelTransitionState initial{
      .id = model_id,
      .api_alias = model_cfg.api_alias,
      .model_dir = model_dir.string(),
      .state = "loading",
      .phase = "preparing",
      .bytes_done = 0,
      .bytes_total = est_bytes,
      .progress = 0.01,
      .bytes_per_second = 0.0,
      .updated_at_ms = steady_now_ms(),
  };

  {
    std::lock_guard mlock(models_mutex_);
    std::lock_guard tlock(transitions_mutex_);
    if (const auto tit = transitions_.find(model_id);
        tit != transitions_.end() &&
        (tit->second.state == "loading" || tit->second.state == "unloading")) {
      throw std::runtime_error("model '" + model_id +
                               "' is already loading or unloading");
    }
    if (!replace_existing && models_by_id_.contains(model_id)) {
      throw std::runtime_error("model '" + model_id + "' is already loaded");
    }
    if (!transitions_.contains(model_id)) {
      transition_order_.push_back(model_id);
    }
    transitions_[model_id] = initial;
  }

  emit_load_progress_stderr(initial);
  {
    std::lock_guard lock(lifecycle_mutex_);
    lifecycle_queue_.push_back(LifecycleJob{
        .kind = LifecycleJob::Kind::Load,
        .model_cfg = std::move(model_cfg),
        .registry = std::move(registry),
        .model_id = model_id,
        .replace_existing = replace_existing,
        .force = replace_existing,
    });
    ensure_lifecycle_worker_locked();
  }
  lifecycle_cv_.notify_one();
  return initial;
}

ModelTransitionState
MultiModelHost::start_async_unload(std::string_view model_id, bool force) {
  if (stopping_.load(std::memory_order_acquire)) {
    throw std::runtime_error("server is shutting down");
  }
  ModelTransitionState initial;
  {
    std::lock_guard mlock(models_mutex_);
    const auto it = models_by_id_.find(std::string(model_id));
    if (it == models_by_id_.end() || it->second == nullptr) {
      throw std::out_of_range("Model '" + std::string(model_id) +
                              "' not found");
    }
    const auto &inst = it->second;
    if (!force && inst->router != nullptr &&
        inst->router->active_requests() > 0) {
      throw std::runtime_error("Model '" + inst->id +
                               "' has active requests in flight");
    }
    std::lock_guard tlock(transitions_mutex_);
    if (const auto tit = transitions_.find(inst->id);
        tit != transitions_.end() &&
        (tit->second.state == "loading" || tit->second.state == "unloading")) {
      throw std::runtime_error("Model '" + inst->id +
                               "' is already loading or unloading");
    }
    const std::uint64_t resident =
        inst->router != nullptr ? inst->router->resident_memory_bytes() : 0ULL;
    initial = ModelTransitionState{
        .id = inst->id,
        .api_alias = inst->api_alias,
        .state = "unloading",
        .phase = "unloading",
        .bytes_done = 0,
        .bytes_total = resident,
        .progress = 0.0,
        .bytes_per_second = 0.0,
        .updated_at_ms = steady_now_ms(),
    };
    if (!transitions_.contains(inst->id)) {
      transition_order_.push_back(inst->id);
    }
    transitions_[inst->id] = initial;
  }

  emit_load_progress_stderr(initial);
  {
    std::lock_guard lock(lifecycle_mutex_);
    lifecycle_queue_.push_back(LifecycleJob{
        .kind = LifecycleJob::Kind::Unload,
        .model_id = initial.id,
        .force = force,
    });
    ensure_lifecycle_worker_locked();
  }
  lifecycle_cv_.notify_one();
  return initial;
}

void MultiModelHost::lifecycle_worker_loop() {
  while (true) {
    LifecycleJob job;
    {
      std::unique_lock lock(lifecycle_mutex_);
      lifecycle_cv_.wait(lock, [this] {
        return stopping_.load(std::memory_order_acquire) ||
               !lifecycle_queue_.empty();
      });
      if (stopping_.load(std::memory_order_acquire)) {
        break;
      }
      job = std::move(lifecycle_queue_.front());
      lifecycle_queue_.pop_front();
    }

    if (job.kind == LifecycleJob::Kind::Unload) {
      try {
        (void)unload_model(job.model_id, job.force);
      } catch (const std::exception &ex) {
        std::cerr << "[ninfer-metal-serve] Failed to unload model '"
                  << job.model_id << "': " << ex.what() << '\n';
      } catch (...) {
      }
      clear_transition_state(job.model_id);
      emit_load_progress_stderr(ModelTransitionState{
          .id = job.model_id,
          .state = "unloaded",
          .phase = "unloaded",
          .progress = 1.0,
          .updated_at_ms = steady_now_ms(),
      });
      continue;
    }

    // LifecycleJob::Kind::Load
    if (job.replace_existing && find_model(job.model_id) != nullptr) {
      set_transition_state(ModelTransitionState{
          .id = job.model_id,
          .api_alias = job.model_cfg.api_alias,
          .model_dir = job.model_cfg.model_dir,
          .state = "unloading",
          .phase = "unloading",
          .progress = 0.0,
          .updated_at_ms = steady_now_ms(),
      });
      (void)unload_model(job.model_id, /*force=*/true);
    }

    if (stopping_.load(std::memory_order_acquire)) {
      clear_transition_state(job.model_id);
      break;
    }

    try {
      std::cerr << "[ninfer-metal-serve] Loading model '" << job.model_id
                << "' from " << job.model_cfg.model_dir << "...\n";
      auto inst = load_model(job.model_cfg, job.registry);
      std::cerr << "[ninfer-metal-serve] Ready: '" << inst->id
                << "' (provider=" << inst->provider_id
                << ", mode=" << inst->backend_mode
                << ", template=" << inst->chat_template->metadata().source_name
                << ", eos_ids="
                << inst->chat_template->metadata().eos_token_ids.size()
                << ")\n";
    } catch (const std::exception &ex) {
      std::cerr << "[ninfer-metal-serve] Failed to load model '" << job.model_id
                << "': " << ex.what() << '\n';
    } catch (...) {
      std::cerr << "[ninfer-metal-serve] Failed to load model '" << job.model_id
                << "': unknown error\n";
    }
  }
}

void MultiModelHost::start_idle_reaper(std::uint64_t idle_timeout_seconds) {
  std::lock_guard lock(reaper_mutex_);
  idle_timeout_seconds_ = idle_timeout_seconds;
  if (idle_timeout_seconds_ == 0 || reaper_thread_.joinable() ||
      stopping_.load(std::memory_order_acquire)) {
    return;
  }
  reaper_thread_ = std::thread([this] { idle_reaper_loop(); });
}

void MultiModelHost::idle_reaper_loop() {
  while (!stopping_.load(std::memory_order_acquire)) {
    std::unique_lock rlock(reaper_mutex_);
    reaper_cv_.wait_for(rlock, std::chrono::seconds(5), [this] {
      return stopping_.load(std::memory_order_acquire);
    });
    if (stopping_.load(std::memory_order_acquire)) {
      break;
    }
    const std::uint64_t timeout_s = idle_timeout_seconds_;
    rlock.unlock();
    if (timeout_s == 0) {
      continue;
    }
    const auto now_s = std::chrono::duration_cast<std::chrono::seconds>(
                           std::chrono::steady_clock::now().time_since_epoch())
                           .count();
    std::vector<std::string> to_unload;
    {
      std::lock_guard lock(models_mutex_);
      for (const auto &m : model_order_) {
        if (m == nullptr || m->router == nullptr) {
          continue;
        }
        if (m->router->active_requests() > 0) {
          last_activity_epoch_s_[m->id] = now_s;
          continue;
        }
        auto it = last_activity_epoch_s_.find(m->id);
        const std::int64_t last = (it != last_activity_epoch_s_.end()) ? it->second : now_s;
        if (now_s >= last && static_cast<std::uint64_t>(now_s - last) >= timeout_s) {
          to_unload.push_back(m->id);
        }
      }
    }
    for (const auto &id : to_unload) {
      (void)unload_model(id);
    }
  }
}

void MultiModelHost::stop_all() {
  if (stopping_.exchange(true, std::memory_order_acq_rel)) {
    return;
  }
  {
    std::lock_guard rlock(reaper_mutex_);
    reaper_cv_.notify_all();
  }
  if (reaper_thread_.joinable()) {
    reaper_thread_.join();
  }
  {
    std::lock_guard llock(lifecycle_mutex_);
    lifecycle_queue_.clear();
    lifecycle_cv_.notify_all();
  }
  if (lifecycle_thread_.joinable()) {
    lifecycle_thread_.join();
  }

  const auto snapshot = models();
  for (const auto &m : snapshot) {
    if (m != nullptr && m->router != nullptr) {
      m->router->set_activity_callback({});
    }
  }
  for (const auto &m : snapshot) {
    if (m != nullptr && m->router != nullptr) {
      m->router->stop();
    }
  }
}

} // namespace omlx::m5::serve
