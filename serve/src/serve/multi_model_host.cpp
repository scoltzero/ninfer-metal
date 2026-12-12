#include "serve/multi_model_host.h"

#include "omlx_m5/artifact.h"
#include "omlx_m5/engine.h"
#include "omlx_m5/materialization.h"
#include "omlx_m5/model_config.h"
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
#include <iomanip>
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

constexpr char ascii_lower_ch(char c) noexcept {
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

bool ascii_iequals_sv(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (ascii_lower_ch(a[i]) != ascii_lower_ch(b[i])) {
      return false;
    }
  }
  return true;
}

std::string_view trim_ascii_sv(std::string_view sv) noexcept {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
                         sv.front() == '\r' || sv.front() == '\n')) {
    sv.remove_prefix(1U);
  }
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' ||
                         sv.back() == '\r' || sv.back() == '\n')) {
    sv.remove_suffix(1U);
  }
  return sv;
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

std::optional<nlohmann::json>
try_read_model_config_json(const std::filesystem::path &model_dir) noexcept {
  try {
    const std::string raw = read_file_contents(model_dir / "config.json", false);
    if (raw.empty()) {
      return std::nullopt;
    }
    auto parsed = nlohmann::json::parse(raw, nullptr, false);
    if (!parsed.is_object()) {
      return std::nullopt;
    }
    if (parsed.contains("text_config") && parsed.at("text_config").is_object()) {
      return parsed.at("text_config");
    }
    return parsed;
  } catch (...) {
    return std::nullopt;
  }
}

std::uint32_t read_positive_u32(const nlohmann::json &obj,
                                const char *key) noexcept {
  const auto it = obj.find(key);
  if (it == obj.end() || !it->is_number_integer()) {
    return 0U;
  }
  const auto v = it->get<std::int64_t>();
  return v > 0 ? static_cast<std::uint32_t>(v) : 0U;
}

ModelScaleProfile
estimate_model_scale_profile(const std::filesystem::path &model_dir,
                             std::uint64_t artifact_bytes) noexcept {
  constexpr std::uint64_t kGiB = 1ULL << 30;
  ModelScaleProfile profile{};
  profile.resident_weight_bytes = artifact_bytes;
  profile.active_weight_bytes_per_step = artifact_bytes;
  profile.fair_share_weight = 1.0;

  if (const auto cfg = try_read_model_config_json(model_dir)) {
    std::uint32_t num_experts = read_positive_u32(*cfg, "num_experts");
    if (num_experts == 0U) {
      num_experts = read_positive_u32(*cfg, "n_routed_experts");
    }
    const std::uint32_t top_k = read_positive_u32(*cfg, "num_experts_per_tok");
    if (num_experts > 1U && top_k > 0U && artifact_bytes > 0ULL) {
      const double active_frac = std::clamp(
          (static_cast<double>(top_k) / static_cast<double>(num_experts)) * 1.5 +
              0.12,
          0.15, 1.0);
      profile.active_weight_bytes_per_step = static_cast<std::uint64_t>(
          static_cast<double>(artifact_bytes) * active_frac);
    }
  }

  if (artifact_bytes > 0ULL && artifact_bytes < 8ULL * kGiB) {
    profile.target_slice_ms = 22.0;
  } else if (artifact_bytes <= 25ULL * kGiB) {
    profile.target_slice_ms = 35.0;
  } else {
    profile.target_slice_ms = 45.0;
  }
  return profile;
}

double estimate_prefix_cache_weight(const std::filesystem::path &model_dir,
                                    std::string_view kv_dtype,
                                    std::int32_t max_concurrency,
                                    std::uint64_t artifact_bytes) noexcept {
  const double slots = static_cast<double>(std::max<std::int32_t>(1, max_concurrency));
  const double elem_bytes =
      (kv_dtype == "affine4_g128") ? 0.5625 : 2.0; // bf16=2B, affine4~0.5625B

  if (const auto cfg = try_read_model_config_json(model_dir)) {
    const std::uint32_t layers = read_positive_u32(*cfg, "num_hidden_layers");
    std::uint32_t kv_heads = read_positive_u32(*cfg, "num_key_value_heads");
    const std::uint32_t attn_heads =
        read_positive_u32(*cfg, "num_attention_heads");
    if (kv_heads == 0U) {
      kv_heads = attn_heads;
    }
    std::uint32_t head_dim = read_positive_u32(*cfg, "head_dim");
    if (head_dim == 0U && attn_heads > 0U) {
      const std::uint32_t hidden = read_positive_u32(*cfg, "hidden_size");
      if (hidden > 0U) {
        head_dim = hidden / attn_heads;
      }
    }
    if (layers > 0U && kv_heads > 0U && head_dim > 0U) {
      std::uint32_t full_layers = layers;
      if (const auto lt = cfg->find("layer_types");
          lt != cfg->end() && lt->is_array() && !lt->empty()) {
        std::uint32_t count = 0U;
        for (const auto &entry : *lt) {
          if (entry.is_string() &&
              entry.get<std::string>() == "full_attention") {
            ++count;
          }
        }
        if (count > 0U) {
          full_layers = count;
        }
      } else if (const std::uint32_t interval =
                     read_positive_u32(*cfg, "full_attention_interval");
                 interval > 1U) {
        full_layers = std::max<std::uint32_t>(1U, layers / interval);
      }
      // 64 tokens * 2 (K+V) * full_layers * kv_heads * head_dim * elem_bytes * slots
      const double kv_page_bytes =
          64.0 * 2.0 * static_cast<double>(full_layers) *
          static_cast<double>(kv_heads) * static_cast<double>(head_dim) *
          elem_bytes;
      const double weight = (kv_page_bytes / (1024.0 * 1024.0)) * slots;
      if (std::isfinite(weight) && weight > 0.0) {
        return weight;
      }
    }
  }

  const double gib =
      std::max(1.0, static_cast<double>(artifact_bytes) /
                        static_cast<double>(1ULL << 30));
  return gib * slots;
}

bool scheduler_hint_equals(const SchedulerHint &a,
                           const SchedulerHint &b) noexcept {
  return a.gpu_contended == b.gpu_contended &&
         a.active_models == b.active_models &&
         a.max_prefill_chunk_tokens == b.max_prefill_chunk_tokens &&
         std::abs(a.target_gpu_slice_ms - b.target_gpu_slice_ms) < 1e-6 &&
         std::abs(a.fair_share_weight - b.fair_share_weight) < 1e-6;
}

std::uint32_t contended_prefill_chunk_cap(const ModelScaleProfile &profile) noexcept {
  constexpr std::uint64_t kGiB = 1ULL << 30;
  if (profile.resident_weight_bytes > 0ULL &&
      profile.resident_weight_bytes < 8ULL * kGiB) {
    return 1024U;
  }
  // Sparse MoE models with large total weight but small active weight per step
  // benefit from >=1024 chunks to amortize expert routing.
  if (profile.resident_weight_bytes > 25ULL * kGiB &&
      profile.active_weight_bytes_per_step > 0ULL &&
      profile.active_weight_bytes_per_step * 2ULL <
          profile.resident_weight_bytes) {
    return 1024U;
  }
  return 512U;
}

std::pair<std::uint64_t, std::uint64_t> inspect_artifact_ple_split(
    const std::filesystem::path &model_dir,
    const std::string &explicit_artifact = {}) noexcept {
  std::filesystem::path cand;
  std::error_code ec;
  if (!explicit_artifact.empty() &&
      std::filesystem::is_regular_file(explicit_artifact, ec)) {
    cand = explicit_artifact;
  } else {
    for (const char *name : {"model.miv", "model.omlxm5"}) {
      const auto p = model_dir / name;
      if (std::filesystem::is_regular_file(p, ec)) {
        cand = p;
        break;
      }
    }
  }
  if (cand.empty()) {
    return {0ULL, 0ULL};
  }
  try {
    const auto artifact = omlx::m5::ArtifactModel::open(cand, false);
    std::uint64_t base_bytes = 0ULL;
    std::uint64_t ple_bytes = 0ULL;
    for (const auto &obj : artifact.objects()) {
      const auto comp = omlx::m5::classify_model_component(obj.name);
      for (const auto &pl : obj.planes) {
        if (comp == omlx::m5::ModelComponent::ple_ngram) {
          ple_bytes += pl.bytes;
        } else {
          base_bytes += pl.bytes;
        }
      }
    }
    return {base_bytes, ple_bytes};
  } catch (...) {
    return {0ULL, 0ULL};
  }
}

double default_auto_prefix_cache_gb(
    std::uint64_t physical_memory_bytes = detect_physical_memory_bytes()) noexcept {
  constexpr std::uint64_t kGiB = 1ULL << 30;
  if (physical_memory_bytes >= 128ULL * kGiB) {
    return 8.0;
  }
  return 4.0;
}

} // namespace

MultiModelHost::MultiModelHost(std::uint64_t total_memory_budget_bytes)
    : total_memory_budget_bytes_(total_memory_budget_bytes > 0
                                     ? total_memory_budget_bytes
                                     : default_uma_memory_budget_bytes()),
      gpu_arbiter_(std::make_shared<GpuExecutionArbiter>()),
      uma_arbiter_(total_memory_budget_bytes_ > 0
                       ? std::make_shared<UmaMemoryArbiter>(
                             total_memory_budget_bytes_)
                       : nullptr) {}

MultiModelHost::~MultiModelHost() { stop_all(); }

void MultiModelHost::set_shared_prefix_cache_budget_gb(double global_gb) noexcept {
  const double sanitized =
      (std::isfinite(global_gb) && global_gb > 0.0) ? global_gb : 0.0;
  shared_prefix_cache_budget_gb_.store(sanitized, std::memory_order_relaxed);
}

double MultiModelHost::resolve_effective_prefix_cache_gb(
    const ModelServeConfig &model_cfg,
    std::span<const ModelServeConfig> planned_models) const {
  if (model_cfg.prefix_cache_gb_explicit &&
      model_cfg.prefix_cache_gb.has_value()) {
    return *model_cfg.prefix_cache_gb;
  }
  if (model_cfg.prefix_cache_gb.has_value() &&
      *model_cfg.prefix_cache_gb <= 0.0) {
    return 0.0;
  }
  double global_gb =
      shared_prefix_cache_budget_gb_.load(std::memory_order_relaxed);
  if (global_gb <= 0.0 && model_cfg.prefix_cache_gb.has_value()) {
    global_gb = *model_cfg.prefix_cache_gb;
  }
  if (global_gb <= 0.0 && !model_cfg.prefix_cache_gb.has_value() &&
      model_cfg.rolling_prefix_cache.value_or(false)) {
    global_gb = default_auto_prefix_cache_gb();
  }
  if (!std::isfinite(global_gb) || global_gb <= 0.0) {
    return 0.0;
  }

  const std::string self_id = resolve_model_id(model_cfg);
  const std::filesystem::path self_dir(expand_user_path(model_cfg.model_dir));
  const std::uint64_t self_artifact_bytes =
      estimate_model_artifact_bytes(self_dir, model_cfg.artifact);
  const double self_weight = estimate_prefix_cache_weight(
      self_dir, model_cfg.kv_dtype, model_cfg.max_concurrency,
      self_artifact_bytes);

  double total_weight = self_weight;
  std::unordered_map<std::string, bool> counted_ids;
  counted_ids.emplace(self_id, true);

  {
    std::lock_guard lock(models_mutex_);
    for (const auto &m : model_order_) {
      if (m == nullptr || m->id == self_id) {
        continue;
      }
      counted_ids.emplace(m->id, true);
      const auto mit = prefix_cache_meta_.find(m->id);
      if (mit != prefix_cache_meta_.end()) {
        if (!mit->second.explicit_gb) {
          total_weight += std::max(0.01, mit->second.weight);
        }
      } else {
        total_weight += static_cast<double>(std::max<std::int32_t>(1, m->max_concurrency));
      }
    }
  }

  for (const auto &planned : planned_models) {
    if (planned.prefix_cache_gb_explicit) {
      continue;
    }
    const std::string pid = resolve_model_id(planned);
    if (counted_ids.contains(pid)) {
      continue;
    }
    counted_ids.emplace(pid, true);
    const std::filesystem::path pdir(expand_user_path(planned.model_dir));
    const std::uint64_t partifact =
        estimate_model_artifact_bytes(pdir, planned.artifact);
    total_weight += estimate_prefix_cache_weight(
        pdir, planned.kv_dtype, planned.max_concurrency, partifact);
  }

  if (total_weight <= 0.0) {
    return global_gb;
  }
  return global_gb * (self_weight / total_weight);
}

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
      if (report.resident_bytes > 0) {
        std::lock_guard lock(models_mutex_);
        m->allocated_budget_bytes = report.resident_bytes;
      }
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
  auto report = model->router->trim_cache(target_free_bytes);
  if (report.resident_bytes > 0) {
    std::lock_guard lock(models_mutex_);
    model->allocated_budget_bytes = report.resident_bytes;
  }
  return report;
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
                           const ProviderRegistry &registry,
                           std::size_t planned_model_count) {
  const std::filesystem::path model_dir(expand_user_path(model_cfg.model_dir));
  if (model_dir.empty() || !std::filesystem::is_directory(model_dir)) {
    throw std::runtime_error("model directory does not exist: " +
                             model_dir.string());
  }

  const std::string model_id = resolve_model_id(model_cfg);
  {
    std::lock_guard lock(models_mutex_);
    if (models_by_id_.contains(model_id)) {
      throw std::invalid_argument("duplicate model id: " + model_id);
    }
  }

  const ProviderResolution resolution = resolve_provider(model_cfg, registry);
  const std::uint64_t raw_est_bytes = estimate_model_artifact_bytes(
      model_dir, resolution.resolved_artifact_path);
  const auto [base_art_bytes, ple_art_bytes] = inspect_artifact_ple_split(
      model_dir, resolution.resolved_artifact_path);
  const std::size_t loaded_peers = model_count();
  const std::size_t total_peers =
      std::max<std::size_t>(loaded_peers,
                            planned_model_count > 1U ? (planned_model_count - 1U)
                                                     : 0U);
  const std::uint64_t pre_budget_bytes = compute_model_load_budget(model_cfg);
  std::string resolved_ple_residency = model_cfg.ple_residency;
  if (resolved_ple_residency == "auto" && ple_art_bytes > 0ULL) {
    const bool keep_resident = omlx::m5::resolve_auto_ple_residency({
        .physical_memory_bytes = detect_physical_memory_bytes(),
        .available_uma_budget_bytes = pre_budget_bytes,
        .base_model_and_runtime_bytes = base_art_bytes,
        .ple_table_bytes = ple_art_bytes,
        .max_concurrency = static_cast<std::uint32_t>(
            std::max<std::int32_t>(1, model_cfg.max_concurrency)),
        .max_context = static_cast<std::uint32_t>(
            std::max<std::int32_t>(1, model_cfg.max_context)),
        .peer_model_count = total_peers,
    });
    if (!keep_resident) {
      resolved_ple_residency = "mmap";
    }
  }
  const std::uint64_t initial_est_bytes =
      (resolved_ple_residency == "mmap" && base_art_bytes > 0ULL &&
       ple_art_bytes > 0ULL)
          ? base_art_bytes
          : raw_est_bytes;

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
    const auto resolve_tokenizer_file = [&](const char *filename) {
      const auto primary = model_dir / filename;
      std::error_code ec;
      if (std::filesystem::is_regular_file(primary, ec)) {
        return primary;
      }
      const auto compat = model_dir / "tokenizer-compat" / filename;
      if (std::filesystem::is_regular_file(compat, ec)) {
        return compat;
      }
      return primary;
    };
    const std::string tokenizer_json =
        read_file_contents(resolve_tokenizer_file("tokenizer.json"), true);
    const std::string tokenizer_config_json =
        read_file_contents(resolve_tokenizer_file("tokenizer_config.json"), false);

    auto tokenizer = std::make_shared<Tokenizer>(TokenizerResources{
        .tokenizer_json = tokenizer_json,
        .tokenizer_config_json = tokenizer_config_json,
    });

    auto chat_template = std::make_shared<ChatTemplate>(ChatTemplate::load(
        model_dir, *tokenizer, expand_user_path(model_cfg.chat_template)));

    LoadOptions load_options = to_load_options(model_cfg);
    load_options.ple_residency = resolved_ple_residency;
    if (!resolution.resolved_artifact_path.empty() &&
        !load_options.path_overrides.contains("artifact")) {
      load_options.path_overrides["artifact"] =
          resolution.resolved_artifact_path;
    }

    const ModelScaleProfile scale_profile =
        estimate_model_scale_profile(model_dir, initial_est_bytes);
    const double prefix_cache_weight = estimate_prefix_cache_weight(
        model_dir, load_options.kv_dtype, load_options.max_concurrency,
        initial_est_bytes);
    const double effective_prefix_cache_gb =
        resolve_effective_prefix_cache_gb(model_cfg);
    const bool auto_prefix_budget =
        !model_cfg.prefix_cache_gb_explicit &&
        !model_cfg.prefix_cache_gb.has_value() &&
        shared_prefix_cache_budget_gb_.load(std::memory_order_relaxed) <= 0.0 &&
        model_cfg.rolling_prefix_cache.value_or(false) &&
        effective_prefix_cache_gb > 0.0;
    if (!model_cfg.prefix_cache_gb_explicit &&
        effective_prefix_cache_gb > 0.0) {
      const auto bytes = static_cast<std::uint64_t>(
          effective_prefix_cache_gb * static_cast<double>(1ULL << 30));
      load_options.path_overrides["prefix_cache_bytes"] = std::to_string(bytes);
    }
    {
      const bool effective_rolling =
          model_cfg.rolling_prefix_cache.value_or(effective_prefix_cache_gb > 0.0);
      std::ostringstream pfx_log;
      pfx_log << std::fixed << std::setprecision(2);
      if (model_cfg.rolling_prefix_cache.value_or(false) &&
          effective_prefix_cache_gb <= 0.0) {
        pfx_log << "[ninfer-metal-serve] [WARN] Model '" << model_id
                << "' has rolling_prefix_cache=on with explicit "
                   "prefix_cache_gb=0.00 GiB; prefix cache disabled\n";
      } else {
        const char *budget_src =
            effective_prefix_cache_gb <= 0.0
                ? "disabled"
                : (auto_prefix_budget
                       ? "auto"
                       : (model_cfg.prefix_cache_gb_explicit ? "explicit"
                                                             : "configured"));
        pfx_log << "[ninfer-metal-serve] Prefix cache for '" << model_id
                << "': rolling=" << (effective_rolling ? "on" : "off")
                << ", prefix_cache_gb=" << effective_prefix_cache_gb << " GiB ("
                << budget_src << ")\n";
      }
      std::cerr << pfx_log.str();
    }
    load_options.prefix_cache_nvme_spill = model_cfg.prefix_cache_nvme_spill;
    load_options.prefix_cache_persist_on_shutdown =
        model_cfg.prefix_cache_persist_on_shutdown;
    if (!resolution.use_sidecar) {
      load_options.gpu_arbiter = gpu_arbiter_;
      load_options.uma_arbiter = uma_arbiter_;
    }

    if (uma_arbiter_ != nullptr && initial_est_bytes > 0ULL) {
      // Proactively trigger cross-model warm reclamation via UmaMemoryArbiter
      // if Pinned + Warm + new model artifact exceeds high-watermark, then
      // release the transient reservation immediately so Engine::create sees
      // the full reclaimed UMA headroom without double-counting.
      auto transient_res = uma_arbiter_->reserve_pinned(initial_est_bytes);
      transient_res.release();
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
      sidecar_opts.prefix_cache_gb =
          model_cfg.prefix_cache_gb.has_value()
              ? model_cfg.prefix_cache_gb
              : (effective_prefix_cache_gb > 0.0
                     ? std::optional<double>(effective_prefix_cache_gb)
                     : std::nullopt);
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

    omlx::m5::QwenVisionConfig resolved_vision_cfg;
    try {
      auto qcfg = omlx::m5::load_qwen_model_config(model_dir / "config.json");
      omlx::m5::apply_qwen_preprocessor_config(qcfg, model_dir);
      resolved_vision_cfg = qcfg.vision_config;
    } catch (...) {
    }
    StatsReport loaded_stats{};
    try {
      loaded_stats = backend->stats();
    } catch (...) {
    }
    const bool vision_enabled = loaded_stats.has_vision;
    std::int64_t resolved_vision_max_pixels = 2073600;
    if (model_cfg.vision_max_pixels.has_value()) {
      resolved_vision_max_pixels = std::clamp<std::int64_t>(
          *model_cfg.vision_max_pixels, 65536LL, 16777216LL);
    } else if (loaded_stats.vision_max_pixels > 0) {
      resolved_vision_max_pixels = std::clamp<std::int64_t>(
          loaded_stats.vision_max_pixels, 65536LL, 16777216LL);
    } else if (resolved_vision_cfg.max_pixels > 0) {
      resolved_vision_max_pixels = std::clamp<std::int64_t>(
          resolved_vision_cfg.max_pixels, 65536LL, 16777216LL);
    }
    resolved_vision_cfg.max_pixels = resolved_vision_max_pixels;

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
    inst.max_output_tokens = model_cfg.max_output_tokens;
    inst.thinking_effort_budgets = model_cfg.thinking_effort_budgets;
    inst.scale_profile = scale_profile;
    inst.source_config = model_cfg;
    inst.vision_enabled = vision_enabled;
    inst.vision_max_pixels = resolved_vision_max_pixels;
    inst.vision_config = resolved_vision_cfg;
    auto added = add_model(std::move(inst));
    {
      std::lock_guard lock(models_mutex_);
      prefix_cache_meta_[model_id] = PrefixCacheShareMeta{
          .explicit_gb = model_cfg.prefix_cache_gb_explicit,
          .weight = prefix_cache_weight,
      };
    }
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
  const std::string_view trimmed = trim_ascii_sv(model_id);
  if (trimmed.empty()) {
    return nullptr;
  }
  std::lock_guard lock(models_mutex_);
  auto lookup_locked =
      [&](std::string_view key) -> std::shared_ptr<ModelInstance> {
    if (const auto it = models_by_id_.find(std::string(key));
        it != models_by_id_.end()) {
      return it->second;
    }
    for (const auto &m : model_order_) {
      if (m == nullptr) {
        continue;
      }
      if (ascii_iequals_sv(m->id, key) ||
          (!m->api_alias.empty() && ascii_iequals_sv(m->api_alias, key))) {
        return m;
      }
    }
    return nullptr;
  };

  if (auto found = lookup_locked(trimmed); found != nullptr) {
    return found;
  }
  if (const std::size_t slash = trimmed.find('/');
      slash != std::string_view::npos && slash + 1U < trimmed.size()) {
    const std::string_view stripped = trim_ascii_sv(trimmed.substr(slash + 1U));
    if (!stripped.empty()) {
      return lookup_locked(stripped);
    }
  }
  return nullptr;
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
  std::uint32_t router_active_models = 0;
  for (const auto &m : snapshot) {
    if (m != nullptr && m->router != nullptr && m->router->is_running() &&
        m->router->active_requests() > 0) {
      ++router_active_models;
    }
  }

  const std::uint32_t arbiter_active =
      gpu_arbiter_ != nullptr ? gpu_arbiter_->active_model_count() : 0U;
  const std::uint32_t effective_active =
      std::max(router_active_models, arbiter_active);
  const bool contended = (effective_active >= 2U);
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
    const bool desired_contended = contended && model_active;
    SchedulerHint hint{};
    hint.gpu_contended = desired_contended;
    hint.active_models = std::max<std::uint32_t>(1U, effective_active);
    hint.target_gpu_slice_ms = m->scale_profile.target_slice_ms;
    hint.max_prefill_chunk_tokens =
        desired_contended ? contended_prefill_chunk_cap(m->scale_profile) : 0U;
    hint.fair_share_weight = m->scale_profile.fair_share_weight;

    const auto prev_it = last_scheduler_hint_.find(m->id);
    if (prev_it == last_scheduler_hint_.end() ||
        !scheduler_hint_equals(prev_it->second, hint)) {
      last_scheduler_hint_[m->id] = hint;
      try {
        m->router->set_scheduler_hint(hint);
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
    prefix_cache_meta_.erase(victim->id);
    std::erase(model_order_, victim);
  }
  if (victim->router != nullptr) {
    victim->router->set_activity_callback({});
    victim->router->stop();
  }
  {
    std::lock_guard coord_lock(coord_mutex_);
    last_scheduler_hint_.erase(victim->id);
  }
  const std::string unloaded_id = victim->id;
  victim.reset();
  update_contention_hints();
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
  (void)to_load_options(model_cfg);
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
    try {
      (void)to_load_options(job.model_cfg);
    } catch (const std::exception &ex) {
      ModelTransitionState failed{
          .id = job.model_id,
          .api_alias = job.model_cfg.api_alias,
          .model_dir = job.model_cfg.model_dir,
          .state = "failed",
          .phase = "failed",
          .error = ex.what(),
          .updated_at_ms = steady_now_ms(),
      };
      set_transition_state(failed);
      emit_load_progress_stderr(failed);
      std::cerr << "[ninfer-metal-serve] Invalid load options for '"
                << job.model_id << "': " << ex.what() << '\n';
      continue;
    }

    std::optional<ModelServeConfig> rollback_cfg;
    if (job.replace_existing) {
      if (const auto existing = find_model(job.model_id); existing != nullptr) {
        if (!existing->source_config.model_dir.empty()) {
          rollback_cfg = existing->source_config;
        }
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
    }

    if (stopping_.load(std::memory_order_acquire)) {
      clear_transition_state(job.model_id);
      break;
    }

    const auto restore_on_failure = [&](std::string_view err_msg) {
      if (!rollback_cfg.has_value() ||
          stopping_.load(std::memory_order_acquire) ||
          find_model(job.model_id) != nullptr) {
        return;
      }
      ModelTransitionState failed_snapshot{
          .id = job.model_id,
          .api_alias = job.model_cfg.api_alias,
          .model_dir = job.model_cfg.model_dir,
          .state = "failed",
          .phase = "failed",
          .error = std::string(err_msg),
          .updated_at_ms = steady_now_ms(),
      };
      std::cerr << "[ninfer-metal-serve] Warning: replacement load of '"
                << job.model_id << "' failed (" << err_msg
                << "); restoring previous model configuration...\n";
      try {
        (void)load_model(*rollback_cfg, job.registry);
      } catch (const std::exception &rex) {
        std::cerr << "[ninfer-metal-serve] Rollback reload of '"
                  << job.model_id << "' also failed: " << rex.what() << '\n';
      } catch (...) {
        std::cerr << "[ninfer-metal-serve] Rollback reload of '"
                  << job.model_id << "' also failed: unknown error\n";
      }
      set_transition_state(failed_snapshot);
    };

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
      restore_on_failure(ex.what());
    } catch (...) {
      std::cerr << "[ninfer-metal-serve] Failed to load model '" << job.model_id
                << "': unknown error\n";
      restore_on_failure("unknown error while loading model");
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
