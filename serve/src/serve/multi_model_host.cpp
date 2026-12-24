#include "serve/multi_model_host.h"

#include "nvme_kv_tier.h"
#include "omlx_m5/artifact.h"
#include "omlx_m5/deepseek_v41_runtime_policy.h"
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
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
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

void emit_yield_progress_stderr(const YieldedModelEntry &y) {
  nlohmann::json payload = {
      {"id", y.id},
      {"alias", y.api_alias},
      {"state", "yielded"},
      {"phase", "yielded"},
      {"reason", y.reason},
      {"kvmem_persisted", y.kvmem_persisted},
      {"pinned", y.pinned},
      {"auto_restore_eligible", y.auto_restore_eligible},
      {"estimated_resident_bytes", y.estimated_resident_bytes},
      {"progress", 1.0},
  };
  std::cerr << "[ninfer-metal-serve] LOAD_PROGRESS " << payload.dump() << '\n'
            << std::flush;
}

[[nodiscard]] bool model_supports_kvmem_persist(
    const ModelServeConfig &cfg,
    const std::optional<KvAccelMode> &resolved_kv_mode) noexcept {
  const KvAccelMode eff_mode = resolved_kv_mode.value_or(cfg.kv_accel_mode);
  if (kv_accel_uses_kvmem(eff_mode)) {
    return true;
  }
  const bool has_prefix_cache =
      cfg.prefix_cache_gb.value_or(0.0) > 0.0 ||
      cfg.rolling_prefix_cache.value_or(false);
  return cfg.prefix_cache_nvme_spill && has_prefix_cache;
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
      (kv_dtype == "affine4_g128" || kv_dtype == "fp4")
          ? 0.5625
          : 2.0; // bf16=2B, affine4/fp4~0.5625B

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
      if (const auto kv_src = cfg->find("kv_source_layer_ids");
          kv_src != cfg->end() && kv_src->is_array() && !kv_src->empty()) {
        std::unordered_set<std::int64_t> owners;
        for (const auto &entry : *kv_src) {
          if (entry.is_number_integer()) {
            owners.insert(entry.get<std::int64_t>());
          }
        }
        if (!owners.empty()) {
          full_layers = static_cast<std::uint32_t>(owners.size());
        }
      } else if (const auto lt = cfg->find("layer_types");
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
    const std::string &explicit_artifact = {},
    const std::string &explicit_engram_artifact = {}) noexcept {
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
    if (ple_bytes == 0ULL) {
      std::filesystem::path engram_cand;
      if (!explicit_engram_artifact.empty() &&
          std::filesystem::is_regular_file(explicit_engram_artifact, ec)) {
        engram_cand = explicit_engram_artifact;
      } else {
        static constexpr std::array<const char *, 14> kPreferredNames = {
            "engram.miv",     "engram.omlxm5",
            "engram_q6.miv",  "engram-q6.miv",  "engram_q6.omlxm5",  "engram-q6.omlxm5",
            "engram_fp8.miv", "engram-fp8.miv", "engram_fp8.omlxm5", "engram-fp8.omlxm5",
            "engram_q4.miv",  "engram-q4.miv",  "engram_q4.omlxm5",  "engram-q4.omlxm5",
        };
        for (const char *ename : kPreferredNames) {
          const auto ep = model_dir / ename;
          if (std::filesystem::is_regular_file(ep, ec)) {
            engram_cand = ep;
            break;
          }
        }
        if (engram_cand.empty()) {
          std::vector<std::filesystem::path> extra;
          for (const auto &entry :
               std::filesystem::directory_iterator(model_dir, ec)) {
            if (!entry.is_regular_file(ec)) {
              continue;
            }
            const auto ext = entry.path().extension().string();
            if (ext != ".miv" && ext != ".omlxm5") {
              continue;
            }
            const auto fname = entry.path().filename().string();
            if (fname.starts_with("engram_") || fname.starts_with("engram-")) {
              extra.push_back(entry.path());
            }
          }
          if (!extra.empty()) {
            std::sort(extra.begin(), extra.end());
            engram_cand = extra.front();
          }
        }
      }
      if (!engram_cand.empty()) {
        try {
          const auto engram_art = omlx::m5::ArtifactModel::open(engram_cand, false);
          for (const auto &obj : engram_art.objects()) {
            const auto comp = omlx::m5::classify_model_component(obj.name);
            if (comp == omlx::m5::ModelComponent::ple_ngram) {
              for (const auto &pl : obj.planes) {
                ple_bytes += pl.bytes;
              }
            }
          }
        } catch (...) {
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

std::uint64_t wall_unix_now_ms() noexcept {
  const auto dur = std::chrono::system_clock::now().time_since_epoch();
  return dur.count() > 0
             ? static_cast<std::uint64_t>(
                   std::chrono::duration_cast<std::chrono::milliseconds>(dur)
                       .count())
             : 0ULL;
}

ServeConfig make_serve_config_for_ssd_pool(const SsdCachePoolConfig &cfg) {
  ServeConfig sc;
  sc.ssd_cache_mode = cfg.mode.empty() ? std::string("auto") : cfg.mode;
  sc.ssd_cache_volumes = cfg.volumes;
  sc.kvmem_disk_path = cfg.fallback_disk_path;
  sc.kvmem_disk_gb = cfg.fallback_disk_gb;
  sc.kv_hot_idle_demote_seconds = cfg.hot_idle_demote_seconds;
  sc.kv_cold_ttl_seconds = cfg.cold_ttl_seconds;
  sc.kv_cold_ttl_include_pinned = cfg.cold_ttl_include_pinned;
  return sc;
}

std::string canonical_dir_key(const std::filesystem::path &p) noexcept {
  std::error_code ec;
  const auto norm = std::filesystem::weakly_canonical(p, ec);
  if (!ec) {
    return norm.lexically_normal().string();
  }
  return p.lexically_normal().string();
}

std::uint64_t compute_model_kvmem_cap_bytes(const ModelServeConfig &model_cfg) {
  if (!(model_cfg.kvmem_disk_gb > 0.0) || !std::isfinite(model_cfg.kvmem_disk_gb)) {
    return 0ULL;
  }
  return static_cast<std::uint64_t>(model_cfg.kvmem_disk_gb *
                                    static_cast<double>(1ULL << 30));
}

} // namespace

MultiModelHost::MultiModelHost(std::uint64_t total_memory_budget_bytes)
    : explicit_total_memory_budget_(total_memory_budget_bytes > 0ULL),
      total_memory_budget_bytes_(total_memory_budget_bytes > 0
                                     ? total_memory_budget_bytes
                                     : default_uma_memory_budget_bytes()),
      gpu_arbiter_(std::make_shared<GpuExecutionArbiter>()),
      uma_arbiter_(std::make_shared<UmaMemoryArbiter>(total_memory_budget_bytes)) {}

MultiModelHost::~MultiModelHost() { stop_all(); }

void MultiModelHost::set_shared_prefix_cache_budget_gb(double global_gb) noexcept {
  const double sanitized =
      (std::isfinite(global_gb) && global_gb > 0.0) ? global_gb : 0.0;
  shared_prefix_cache_budget_gb_.store(sanitized, std::memory_order_relaxed);
}

void MultiModelHost::set_shared_prefix_cache_elastic_max_gb(
    double global_elastic_max_gb) noexcept {
  double sanitized = -1.0;
  if (std::isfinite(global_elastic_max_gb)) {
    if (std::fabs(global_elastic_max_gb + 1.0) <= 1e-9 ||
        global_elastic_max_gb < 0.0) {
      sanitized = -1.0;
    } else {
      sanitized = std::clamp(global_elastic_max_gb, 0.0, 256.0);
    }
  }
  shared_prefix_cache_elastic_max_gb_.store(sanitized,
                                            std::memory_order_relaxed);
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

double MultiModelHost::resolve_effective_prefix_cache_elastic_max_gb(
    const ModelServeConfig &model_cfg,
    std::span<const ModelServeConfig> planned_models) const {
  if (model_cfg.prefix_cache_elastic_max_gb_explicit &&
      model_cfg.prefix_cache_elastic_max_gb.has_value()) {
    return *model_cfg.prefix_cache_elastic_max_gb;
  }
  double global_elastic = model_cfg.prefix_cache_elastic_max_gb.has_value()
                              ? *model_cfg.prefix_cache_elastic_max_gb
                              : shared_prefix_cache_elastic_max_gb_.load(
                                    std::memory_order_relaxed);
  if (!std::isfinite(global_elastic) || global_elastic < 0.0) {
    return -1.0; // auto
  }
  if (global_elastic <= 0.0) {
    return 0.0; // off / strict floor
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
      if (m->source_config.prefix_cache_elastic_max_gb_explicit) {
        continue;
      }
      const auto mit = prefix_cache_meta_.find(m->id);
      if (mit != prefix_cache_meta_.end()) {
        total_weight += std::max(0.01, mit->second.weight);
      } else {
        total_weight +=
            static_cast<double>(std::max<std::int32_t>(1, m->max_concurrency));
      }
    }
  }

  for (const auto &planned : planned_models) {
    if (planned.prefix_cache_elastic_max_gb_explicit) {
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
    return global_elastic;
  }
  return global_elastic * (self_weight / total_weight);
}

std::uint64_t MultiModelHost::total_resident_memory_bytes() const {
  std::vector<std::shared_ptr<ModelInstance>> snapshot = models();
  std::uint64_t sum = 0;
  for (const auto &m : snapshot) {
    if (m != nullptr && m->router != nullptr) {
      sum += std::max(m->router->resident_memory_bytes(),
                      m->estimated_resident_bytes_override);
    }
  }
  return sum;
}

std::uint64_t MultiModelHost::effective_memory_budget_bytes() const noexcept {
  if (!explicit_total_memory_budget_ && uma_arbiter_ != nullptr) {
    const auto snap = uma_arbiter_->snapshot();
    if (snap.host_guard_enabled && snap.effective_budget_bytes > 0ULL) {
      return snap.effective_budget_bytes;
    }
  }
  return total_memory_budget_bytes_;
}

std::uint64_t MultiModelHost::remaining_memory_budget_bytes() const {
  const std::uint64_t total = effective_memory_budget_bytes();
  if (total == 0) {
    return 0;
  }
  const std::uint64_t used = total_resident_memory_bytes();
  return total > used ? (total - used) : 0ULL;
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

TrimCacheReport MultiModelHost::clear_all_hot_caches(bool include_pinned) {
  const auto snapshot = models();
  TrimCacheReport agg{};
  for (const auto &m : snapshot) {
    if (m == nullptr || m->router == nullptr || !m->router->is_running()) {
      continue;
    }
    try {
      const auto report = m->router->clear_hot_cache(include_pinned);
      if (report.resident_bytes > 0) {
        std::lock_guard lock(models_mutex_);
        m->allocated_budget_bytes = report.resident_bytes;
      }
      agg.freed_bytes += report.freed_bytes;
      agg.evicted_entries += report.evicted_entries;
      agg.resident_bytes += report.resident_bytes;
    } catch (...) {
    }
  }
  if (agg.freed_bytes > 0ULL && uma_arbiter_ != nullptr) {
    uma_arbiter_->record_memory_release(agg.freed_bytes);
  }
  return agg;
}

TrimCacheReport MultiModelHost::clear_all_vision_caches() {
  const auto snapshot = models();
  TrimCacheReport agg{};
  for (const auto &m : snapshot) {
    if (m == nullptr || m->router == nullptr || !m->router->is_running()) {
      continue;
    }
    try {
      const auto report = m->router->clear_vision_cache();
      if (report.resident_bytes > 0) {
        std::lock_guard lock(models_mutex_);
        m->allocated_budget_bytes = report.resident_bytes;
      }
      agg.freed_bytes += report.freed_bytes;
      agg.evicted_entries += report.evicted_entries;
      agg.resident_bytes += report.resident_bytes;
    } catch (...) {
    }
  }
  if (agg.freed_bytes > 0ULL && uma_arbiter_ != nullptr) {
    uma_arbiter_->record_memory_release(agg.freed_bytes);
  }
  return agg;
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

SlotControlReport
MultiModelHost::shrink_model_idle_slots(std::string_view model_id,
                                        std::uint64_t target_free_bytes) {
  auto model = find_model(model_id);
  if (model == nullptr || model->router == nullptr) {
    throw std::invalid_argument("unknown model id for shrink_idle_slots: " +
                                std::string(model_id));
  }
  auto report = model->router->shrink_idle_secondary_slots(target_free_bytes);
  if (report.resident_bytes > 0) {
    std::lock_guard lock(models_mutex_);
    model->allocated_budget_bytes = report.resident_bytes;
  }
  if (report.freed_bytes > 0ULL && uma_arbiter_ != nullptr) {
    uma_arbiter_->record_memory_release(report.freed_bytes);
  }
  return report;
}

SlotControlReport
MultiModelHost::expand_model_slots(std::string_view model_id,
                                   std::size_t target_slots) {
  auto model = find_model(model_id);
  if (model == nullptr || model->router == nullptr) {
    throw std::invalid_argument("unknown model id for expand_slots: " +
                                std::string(model_id));
  }
  return model->router->expand_slots_to_budget(target_slots);
}

SlotControlReport MultiModelHost::shrink_all_idle_slots() {
  const auto snapshot = models();
  SlotControlReport agg{};
  agg.action = "shrink_idle";
  for (const auto &m : snapshot) {
    if (m == nullptr || m->router == nullptr || !m->router->is_running()) {
      continue;
    }
    try {
      const auto report = m->router->shrink_idle_secondary_slots(0ULL);
      if (report.resident_bytes > 0) {
        std::lock_guard lock(models_mutex_);
        m->allocated_budget_bytes = report.resident_bytes;
      }
      agg.slots_changed += report.slots_changed;
      agg.freed_bytes += report.freed_bytes;
      agg.resident_bytes += report.resident_bytes;
    } catch (...) {
    }
  }
  if (agg.freed_bytes > 0ULL && uma_arbiter_ != nullptr) {
    uma_arbiter_->record_memory_release(agg.freed_bytes);
  }
  return agg;
}

std::uint64_t
MultiModelHost::compute_model_load_budget(const ModelServeConfig &model_cfg) {
  const std::uint64_t explicit_budget = model_cfg.memory_budget_bytes;
  std::uint64_t effective_total = total_memory_budget_bytes_;
  if (!explicit_total_memory_budget_ && uma_arbiter_ != nullptr) {
    const auto snap = uma_arbiter_->snapshot();
    if (snap.host_guard_enabled && snap.effective_budget_bytes > 0ULL) {
      effective_total = snap.effective_budget_bytes;
    }
  }
  if (effective_total == 0) {
    return explicit_budget;
  }

  std::uint64_t used = total_resident_memory_bytes();
  std::uint64_t available =
      effective_total > used ? (effective_total - used) : 0;

  // Under memory pressure (available < explicit_budget, or >85% budget already
  // resident), trim idle caches from previously loaded models first.
  const std::uint64_t pressure_threshold =
      effective_total / 100ULL * 15ULL;
  if (explicit_budget > 0 && available < explicit_budget) {
    (void)trim_idle_caches(explicit_budget - available);
    used = total_resident_memory_bytes();
    available =
        effective_total > used ? (effective_total - used) : 0;
  } else if (explicit_budget == 0 && available < pressure_threshold) {
    (void)trim_idle_caches(pressure_threshold - available);
    used = total_resident_memory_bytes();
    available =
        effective_total > used ? (effective_total - used) : 0;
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
  cache_provider_registry(registry);
  const std::string model_id = resolve_model_id(model_cfg);
  ModelInstanceFactory test_factory;
  {
    std::lock_guard lock(models_mutex_);
    if (models_by_id_.contains(model_id)) {
      throw std::invalid_argument("duplicate model id: " + model_id);
    }
    test_factory = test_model_factory_;
  }

  const SsdCachePoolPlan pool_plan = current_ssd_cache_pool_plan();
  validate_model_kvmem_against_pool(model_cfg, pool_plan);

  if (test_factory) {
    set_transition_state(ModelTransitionState{
        .id = model_id,
        .api_alias = model_cfg.api_alias,
        .model_dir = model_cfg.model_dir,
        .state = "loading",
        .phase = "initializing",
        .progress = 0.01,
        .updated_at_ms = steady_now_ms(),
    });
    ModelInstance inst = test_factory(model_cfg);
    if (inst.id.empty()) {
      inst.id = model_id;
    }
    if (inst.api_alias.empty()) {
      inst.api_alias = model_cfg.api_alias;
    }
    inst.pinned = inst.pinned || model_cfg.pinned;
    if (inst.source_config.id.empty()) {
      inst.source_config = model_cfg;
      inst.source_config.id = inst.id;
    }
    if (!inst.configured_kv_accel_mode.has_value()) {
      inst.configured_kv_accel_mode = model_cfg.kv_accel_mode;
    }
    inst.kvmem_persisted_capable =
        inst.kvmem_persisted_capable ||
        model_supports_kvmem_persist(model_cfg, inst.configured_kv_accel_mode);
    if (inst.kvmem_cap_bytes == 0ULL) {
      inst.kvmem_cap_bytes = compute_model_kvmem_cap_bytes(model_cfg);
    }
    auto added = add_model(std::move(inst));
    clear_transition_state(added->id);
    return added;
  }

  const std::filesystem::path model_dir(expand_user_path(model_cfg.model_dir));
  if (model_dir.empty() || !std::filesystem::is_directory(model_dir)) {
    throw std::runtime_error("model directory does not exist: " +
                             model_dir.string());
  }

  const ProviderResolution resolution = resolve_provider(model_cfg, registry);
  const std::uint64_t raw_est_bytes = estimate_model_artifact_bytes(
      model_dir, resolution.resolved_artifact_path);
  const auto [base_art_bytes, ple_art_bytes] = inspect_artifact_ple_split(
      model_dir, resolution.resolved_artifact_path, model_cfg.engram_artifact);
  const std::size_t loaded_peers = model_count();
  const std::size_t total_peers =
      std::max<std::size_t>(loaded_peers,
                            planned_model_count > 1U ? (planned_model_count - 1U)
                                                     : 0U);
  const std::uint64_t pre_budget_bytes = compute_model_load_budget(model_cfg);
  std::string resolved_ple_residency = model_cfg.ple_residency;
  if (resolved_ple_residency == "auto" && ple_art_bytes > 0ULL) {
    double hwm_ratio = 0.90;
    std::uint64_t live_budget = pre_budget_bytes;
    if (uma_arbiter_ != nullptr) {
      const auto snap = uma_arbiter_->snapshot();
      if (snap.host_guard_enabled) {
        hwm_ratio = omlx::m5::uma_guard_tier_soft_ratio(snap.tier);
        // Compute steady-state ceiling (min(static, metal_cap, explicit_total) - peer_resident)
        // so transient vm_stat reclaim lag right after unload_model() does not force slow SSD mmap.
        std::uint64_t steady_cap = snap.static_ceiling_bytes;
        if (steady_cap == 0ULL) {
          steady_cap = snap.effective_budget_bytes;
        }
        if (snap.metal_cap_effective_bytes > 0ULL) {
          steady_cap = (steady_cap > 0ULL)
                           ? std::min(steady_cap, snap.metal_cap_effective_bytes)
                           : snap.metal_cap_effective_bytes;
        }
        if (explicit_total_memory_budget_ && total_memory_budget_bytes_ > 0ULL) {
          steady_cap = (steady_cap > 0ULL)
                           ? std::min(steady_cap, total_memory_budget_bytes_)
                           : total_memory_budget_bytes_;
        }
        const std::uint64_t peer_resident = total_resident_memory_bytes();
        const std::uint64_t steady_budget =
            (steady_cap > peer_resident) ? (steady_cap - peer_resident) : 0ULL;
        if (steady_cap > 0ULL) {
          live_budget = (live_budget > 0ULL)
                            ? std::min(live_budget, steady_budget)
                            : steady_budget;
        }
        if (snap.pressure_level != UmaPressureLevel::Ok &&
            snap.host_free_headroom_bytes > 0ULL) {
          live_budget = (live_budget > 0ULL)
                            ? std::min(live_budget, snap.host_free_headroom_bytes)
                            : snap.host_free_headroom_bytes;
        }
      }
    }
    const bool keep_resident = omlx::m5::resolve_auto_ple_residency({
        .physical_memory_bytes = detect_physical_memory_bytes(),
        .available_uma_budget_bytes = live_budget,
        .base_model_and_runtime_bytes = base_art_bytes,
        .ple_table_bytes = ple_art_bytes,
        .max_concurrency = static_cast<std::uint32_t>(
            std::max<std::int32_t>(1, model_cfg.max_concurrency)),
        .max_context = static_cast<std::uint32_t>(
            std::max<std::int32_t>(1, model_cfg.max_context)),
        .peer_model_count = total_peers,
        .high_watermark_ratio = hwm_ratio,
    });
    if (!keep_resident) {
      resolved_ple_residency = "mmap";
    }
  }
  const std::uint64_t resident_est_bytes =
      (base_art_bytes > 0ULL && ple_art_bytes > 0ULL)
          ? std::max(raw_est_bytes, base_art_bytes + ple_art_bytes)
          : raw_est_bytes;
  const std::uint64_t initial_est_bytes =
      (resolved_ple_residency == "mmap" && base_art_bytes > 0ULL &&
       ple_art_bytes > 0ULL)
          ? base_art_bytes
          : resident_est_bytes;

  std::optional<QwenModelConfig> pre_parsed_cfg;
  dsv41::DeepSeekV41RuntimePolicy pre_dsv41_policy{};
  {
    std::error_code cfg_ec;
    const auto cfg_json_path = model_dir / "config.json";
    if (std::filesystem::is_regular_file(cfg_json_path, cfg_ec)) {
      try {
        pre_parsed_cfg = load_qwen_model_config(cfg_json_path);
        if (pre_parsed_cfg->is_deepseek_v41) {
          const std::uint64_t arbiter_budget =
              (uma_arbiter_ != nullptr &&
               uma_arbiter_->total_budget_bytes() > 0ULL)
                  ? uma_arbiter_->total_budget_bytes()
                  : detect_physical_memory_bytes();
          pre_dsv41_policy = dsv41::DeepSeekV41RuntimePolicy::resolve(
              *pre_parsed_cfg, arbiter_budget, model_cfg.kv_dtype,
              resolved_ple_residency,
              static_cast<std::uint32_t>(
                  std::max<std::int32_t>(1, model_cfg.max_concurrency)),
              static_cast<std::uint32_t>(
                  std::max<std::int32_t>(1, model_cfg.max_context)),
              model_cfg.kv_accel_mode);
        }
      } catch (...) {
      }
    }
  }

  std::uint64_t evict_target_bytes = initial_est_bytes;
  if (pre_dsv41_policy.applicable || initial_est_bytes >= (128ULL << 30)) {
    static_cast<void>(
        trim_idle_caches(std::numeric_limits<std::uint64_t>::max()));
    static_cast<void>(clear_all_hot_caches(/*include_pinned=*/false));
    static_cast<void>(clear_all_vision_caches());
    evict_target_bytes = initial_est_bytes +
                         pre_dsv41_policy.engram_page_cache_reserve_bytes +
                         (4ULL << 30);
  }
  (void)evict_idle_unpinned_for_target(evict_target_bytes, model_id,
                                       "lru_capacity_eviction");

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

  std::uint64_t sidecar_engram_reserve = 0ULL;
  try {
    if (initial_est_bytes >= (64ULL << 30)) {
      omlx::m5::UmaGuardTier preflight_tier = omlx::m5::UmaGuardTier::Balanced;
      if (uma_arbiter_ != nullptr) {
        const auto pf_snap = uma_arbiter_->snapshot();
        if (pf_snap.host_guard_enabled) {
          preflight_tier = pf_snap.tier;
        }
      }
      const omlx::m5::HostLoadPreflightRequest pf_req{
          .required_metal_bytes = initial_est_bytes + (4ULL << 30),
          .engram_page_cache_reserve_bytes =
              pre_dsv41_policy.applicable
                  ? pre_dsv41_policy.engram_page_cache_reserve_bytes
                  : 0ULL,
          .is_deepseek_v41 = pre_dsv41_policy.applicable,
          .guard_tier = preflight_tier,
          .own_already_allocated_bytes = total_resident_memory_bytes(),
      };
      const auto preflight = omlx::m5::run_host_load_preflight(pf_req);
      if (!preflight.ok) {
        throw std::runtime_error(preflight.summary);
      }
      if (!preflight.summary.empty()) {
        std::cerr << "[ninfer-serve] " << preflight.summary << '\n';
      }
    }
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
    apply_ssd_cache_pool_to_load_options(model_cfg, pool_plan, load_options);
    load_options.ple_residency = resolved_ple_residency;
    if (!resolution.resolved_artifact_path.empty() &&
        !load_options.path_overrides.contains("artifact")) {
      load_options.path_overrides["artifact"] =
          resolution.resolved_artifact_path;
    }

    // [MODEL:DeepSeek-V4.1-Flash] Apply WI6.1 UMA/KV/SharedPinned/NvmeKvTier
    // defaults (default FP4 KV, 4 GiB prefix floor, 10 GiB elastic max,
    // 12-16 GiB Engram mmap reserve on UmaMemoryArbiter when sidecar).
    dsv41::DeepSeekV41RuntimePolicy dsv41_policy{};
    {
      std::error_code cfg_ec;
      const auto cfg_json_path = model_dir / "config.json";
      if (std::filesystem::is_regular_file(cfg_json_path, cfg_ec)) {
        try {
          const auto parsed_cfg = load_qwen_model_config(cfg_json_path);
          if (parsed_cfg.is_deepseek_v41) {
            const std::uint64_t arbiter_budget =
                (uma_arbiter_ != nullptr) ? uma_arbiter_->total_budget_bytes()
                                          : 0ULL;
            dsv41_policy = dsv41::DeepSeekV41RuntimePolicy::resolve(
                parsed_cfg, arbiter_budget, load_options.kv_dtype,
                resolved_ple_residency,
                static_cast<std::uint32_t>(
                    std::max(1, load_options.max_concurrency)),
                static_cast<std::uint32_t>(
                    std::max(1, load_options.max_context)),
                load_options.kv_accel_mode);
            if (dsv41_policy.applicable) {
              if (load_options.kv_dtype != "bf16" &&
                  dsv41_policy.effective_kv_dtype == "fp4") {
                load_options.kv_dtype = "fp4";
              }
              if (load_options.kvmem_disk_gb <= 0.0) {
                load_options.kvmem_disk_gb = dsv41_policy.default_kvmem_disk_gb;
              }
              if (dsv41_policy.enable_nvme_kv_tier &&
                  load_options.kv_accel_mode == KvAccelMode::off &&
                  (!load_options.kvmem_disk_path.empty() ||
                   !load_options.kvmem_volumes.empty())) {
                load_options.kv_accel_mode = KvAccelMode::kvmem;
              }
              if (resolution.use_sidecar && uma_arbiter_ != nullptr &&
                  dsv41_policy.engram_page_cache_reserve_bytes > 0ULL) {
                sidecar_engram_reserve =
                    dsv41_policy.engram_page_cache_reserve_bytes;
                uma_arbiter_->set_engram_page_cache_reserve_bytes(
                    uma_arbiter_->engram_page_cache_reserve_bytes() +
                    sidecar_engram_reserve);
              }
            }
          }
        } catch (...) {
        }
      }
    }

    const ModelScaleProfile scale_profile =
        estimate_model_scale_profile(model_dir, initial_est_bytes);
    const double prefix_cache_weight = estimate_prefix_cache_weight(
        model_dir, load_options.kv_dtype, load_options.max_concurrency,
        initial_est_bytes);
    double effective_prefix_cache_gb =
        resolve_effective_prefix_cache_gb(model_cfg);
    if (dsv41_policy.applicable && !model_cfg.prefix_cache_gb_explicit &&
        !model_cfg.prefix_cache_gb.has_value()) {
      effective_prefix_cache_gb = dsv41_policy.prefix_cache_gb;
    }
    const bool auto_prefix_budget =
        !model_cfg.prefix_cache_gb_explicit &&
        !model_cfg.prefix_cache_gb.has_value() &&
        shared_prefix_cache_budget_gb_.load(std::memory_order_relaxed) <= 0.0 &&
        model_cfg.rolling_prefix_cache.value_or(false) &&
        effective_prefix_cache_gb > 0.0;
    if ((!model_cfg.prefix_cache_gb_explicit || dsv41_policy.applicable) &&
        effective_prefix_cache_gb > 0.0 &&
        !load_options.path_overrides.contains("prefix_cache_bytes")) {
      const auto bytes = static_cast<std::uint64_t>(
          effective_prefix_cache_gb * static_cast<double>(1ULL << 30));
      load_options.path_overrides["prefix_cache_bytes"] = std::to_string(bytes);
    }
    double effective_elastic_gb =
        resolve_effective_prefix_cache_elastic_max_gb(model_cfg);
    if (dsv41_policy.applicable && !model_cfg.prefix_cache_elastic_max_gb.has_value()) {
      effective_elastic_gb = dsv41_policy.prefix_cache_elastic_max_gb;
    }
    if (uma_arbiter_ != nullptr && effective_prefix_cache_gb > 0.0) {
      if (effective_elastic_gb < 0.0) {
        load_options.path_overrides["prefix_cache_strict_cap"] = "0";
      } else if (effective_elastic_gb <= effective_prefix_cache_gb + 1e-9) {
        load_options.path_overrides["prefix_cache_strict_cap"] = "1";
      } else {
        load_options.path_overrides["prefix_cache_strict_cap"] = "0";
        const auto elastic_bytes = static_cast<std::uint64_t>(
            effective_elastic_gb * static_cast<double>(1ULL << 30));
        load_options.path_overrides["prefix_cache_elastic_max_bytes"] =
            std::to_string(elastic_bytes);
      }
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
                << budget_src << ")";
        if (effective_prefix_cache_gb > 0.0 && uma_arbiter_ != nullptr) {
          if (effective_elastic_gb < 0.0) {
            pfx_log << ", elastic=auto";
          } else if (effective_elastic_gb <= effective_prefix_cache_gb + 1e-9) {
            pfx_log << ", elastic=off (strict)";
          } else {
            pfx_log << ", elastic_max_gb=" << effective_elastic_gb << " GiB";
          }
        }
        pfx_log << "\n";
      }
      std::cerr << pfx_log.str();
    }
    load_options.prefix_cache_nvme_spill =
        model_cfg.prefix_cache_nvme_spill || dsv41_policy.enable_nvme_kv_tier;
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
    inst.sidecar_engram_reserve_bytes = sidecar_engram_reserve;
    inst.lora_adapter = load_options.lora_adapter;
    inst.lora_mode = load_options.lora_mode;
    inst.configured_ane_mode = effective_load_prefill_ane_mode(load_options);
    inst.configured_kv_accel_mode = load_options.kv_accel_mode;
    inst.configured_rope_scaling_mode = load_options.rope_scaling_mode;
    inst.max_output_tokens = model_cfg.max_output_tokens;
    inst.thinking_effort_budgets = model_cfg.thinking_effort_budgets;
    inst.scale_profile = scale_profile;
    inst.source_config = model_cfg;
    inst.pinned = model_cfg.pinned;
    inst.kvmem_persisted_capable =
        model_supports_kvmem_persist(model_cfg, inst.configured_kv_accel_mode);
    inst.kvmem_cap_bytes = compute_model_kvmem_cap_bytes(model_cfg);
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
    if (sidecar_engram_reserve > 0ULL && uma_arbiter_ != nullptr) {
      const std::uint64_t cur =
          uma_arbiter_->engram_page_cache_reserve_bytes();
      uma_arbiter_->set_engram_page_cache_reserve_bytes(
          cur > sidecar_engram_reserve ? (cur - sidecar_engram_reserve) : 0ULL);
    }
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
    if (sidecar_engram_reserve > 0ULL && uma_arbiter_ != nullptr) {
      const std::uint64_t cur =
          uma_arbiter_->engram_page_cache_reserve_bytes();
      uma_arbiter_->set_engram_page_cache_reserve_bytes(
          cur > sidecar_engram_reserve ? (cur - sidecar_engram_reserve) : 0ULL);
    }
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
  if (instance.source_config.id.empty()) {
    instance.source_config.id = instance.id;
    instance.source_config.api_alias = instance.api_alias;
  }
  instance.source_config.pinned = instance.pinned;
  if (!instance.kvmem_persisted_capable) {
    instance.kvmem_persisted_capable = model_supports_kvmem_persist(
        instance.source_config, instance.configured_kv_accel_mode);
  }
  if (instance.router != nullptr) {
    try {
      instance.estimated_resident_bytes_override =
          std::max(instance.estimated_resident_bytes_override,
                   instance.router->resident_memory_bytes());
    } catch (...) {
    }
    if (instance.max_concurrency > 1 && uma_arbiter_ != nullptr) {
      try {
        const auto snap = uma_arbiter_->snapshot();
        const auto st = instance.router->stats();
        const std::uint64_t resident = instance.estimated_resident_bytes_override;
        if (resident >= (2ULL << 30) || st.per_extra_slot_bytes > 0ULL) {
          const std::uint64_t est_per_slot =
              st.per_extra_slot_bytes > 0ULL ? st.per_extra_slot_bytes
                                             : (2400ULL << 20);
          const std::uint64_t extra_needed =
              est_per_slot *
              static_cast<std::uint64_t>(instance.max_concurrency - 1);
          const std::uint64_t need_bytes = extra_needed + (1ULL << 30);
          const std::uint64_t avail =
              snap.host_guard_enabled
                  ? std::min(snap.free_headroom_bytes,
                             snap.host_free_headroom_bytes)
                  : snap.free_headroom_bytes;
          if (avail < need_bytes) {
            instance.preflight_slot_shortfall_bytes = need_bytes - avail;
            instance.preflight_recommend_mmap_ple =
                (st.ple_residency_effective == "resident" &&
                 st.ple_resident_bytes > 0ULL);
            instance.preflight_top_external_processes =
                omlx::m5::sample_top_external_memory_processes(
                    3U, uma_arbiter_->tracked_pids());
            const double short_gib =
                double(instance.preflight_slot_shortfall_bytes) /
                double(1ULL << 30);
            char buf[256];
            std::snprintf(
                buf, sizeof(buf),
                "Preflight: max_concurrency=%d may exceed UMA headroom "
                "(shortfall ~%.2f GiB)%s",
                instance.max_concurrency, short_gib,
                instance.preflight_recommend_mmap_ple
                    ? "; consider PLE mmap offload"
                    : "");
            instance.preflight_slot_warning = buf;
            std::fprintf(stderr, "[serve][preflight] %s: %s\n",
                         instance.id.c_str(), buf);
          }
        }
      } catch (...) {
      }
    }
  }

  auto shared = std::make_shared<ModelInstance>(std::move(instance));
  shared->instance_id =
      next_instance_id_.fetch_add(1ULL, std::memory_order_relaxed);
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
    static_cast<void>(erase_yielded_model_locked(shared->id));
    if (!shared->api_alias.empty()) {
      static_cast<void>(erase_yielded_model_locked(shared->api_alias));
    }
    const auto now_s = std::chrono::duration_cast<std::chrono::seconds>(
                           std::chrono::steady_clock::now().time_since_epoch())
                           .count();
    last_activity_epoch_s_[shared->id] = now_s;
    last_activity_epoch_ms_[shared->id] = steady_now_ms();
    last_hibernated_activity_s_.erase(shared->id);
    model_order_.push_back(shared);
    models_generation_.fetch_add(1ULL, std::memory_order_acq_rel);
  }

  shared->router->set_activity_callback([this] { update_contention_hints(); });
  if (uma_arbiter_ != nullptr) {
    const std::int32_t cpid = shared->router->backend_child_pid();
    if (cpid > 0) {
      uma_arbiter_->register_child_pid(cpid);
    }
  }
  return shared;
}

void MultiModelHost::set_model_instance_factory_for_testing(
    ModelInstanceFactory factory) {
  std::lock_guard lock(models_mutex_);
  test_model_factory_ = std::move(factory);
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
      last_activity_epoch_ms_[m->id] = steady_now_ms();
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
  const auto now_ms = steady_now_ms();
  std::lock_guard lock(models_mutex_);
  auto it = models_by_id_.find(std::string(model_id));
  if (it != models_by_id_.end() && it->second != nullptr) {
    last_activity_epoch_s_[it->second->id] = now_s;
    last_activity_epoch_ms_[it->second->id] = now_ms;
    last_hibernated_activity_s_.erase(it->second->id);
  }
}

bool MultiModelHost::unload_model(std::string_view model_id, bool force) {
  std::shared_ptr<ModelInstance> victim;
  {
    std::lock_guard lock(models_mutex_);
    auto it = models_by_id_.find(std::string(model_id));
    if (it == models_by_id_.end() || it->second == nullptr) {
      std::string erased_id;
      if (erase_yielded_model_locked(model_id, &erased_id)) {
        std::cerr << "[ninfer-metal-serve] Dismissed yielded model '"
                  << erased_id << "' on unload\n";
        return true;
      }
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
    last_activity_epoch_ms_.erase(victim->id);
    last_hibernated_activity_s_.erase(victim->id);
    prefix_cache_meta_.erase(victim->id);
    std::erase(model_order_, victim);
    models_generation_.fetch_add(1ULL, std::memory_order_acq_rel);
  }
  std::uint64_t freed_bytes = victim->estimated_resident_bytes_override;
  std::int32_t child_pid = -1;
  if (victim->router != nullptr) {
    child_pid = victim->router->backend_child_pid();
    try {
      freed_bytes =
          std::max(freed_bytes, victim->router->resident_memory_bytes());
    } catch (...) {
    }
    victim->router->set_activity_callback({});
    victim->router->stop();
  }
  {
    std::lock_guard coord_lock(coord_mutex_);
    last_scheduler_hint_.erase(victim->id);
  }
  const std::string unloaded_id = victim->id;
  const std::uint64_t release_engram_reserve =
      victim->sidecar_engram_reserve_bytes;
  victim.reset();
  if (uma_arbiter_ != nullptr) {
    if (release_engram_reserve > 0ULL) {
      const std::uint64_t cur =
          uma_arbiter_->engram_page_cache_reserve_bytes();
      uma_arbiter_->set_engram_page_cache_reserve_bytes(
          cur > release_engram_reserve ? (cur - release_engram_reserve) : 0ULL);
    }
    if (child_pid > 0) {
      uma_arbiter_->unregister_child_pid(child_pid);
    }
    if (freed_bytes > 0ULL) {
      uma_arbiter_->record_memory_release(freed_bytes);
    }
  }
  update_contention_hints();
  std::cerr << "[ninfer-metal-serve] Unloaded model '" << unloaded_id << "'\n";
  return true;
}

void MultiModelHost::set_transition_state(ModelTransitionState state) {
  {
    std::lock_guard lock(transitions_mutex_);
    const std::string key = state.id;
    if (!transitions_.contains(key)) {
      transition_order_.push_back(key);
    }
    transitions_[key] = std::move(state);
  }
  transitions_cv_.notify_all();
}

void MultiModelHost::clear_transition_state(std::string_view model_id) {
  {
    std::lock_guard lock(transitions_mutex_);
    const std::string key(model_id);
    transitions_.erase(key);
    std::erase(transition_order_, key);
  }
  transitions_cv_.notify_all();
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
  transitions_cv_.notify_all();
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
      std::string dismissed_id;
      if (erase_yielded_model_locked(model_id, &dismissed_id)) {
        ModelTransitionState dismissed{
            .id = dismissed_id,
            .state = "unloaded",
            .phase = "unloaded",
            .progress = 1.0,
            .updated_at_ms = steady_now_ms(),
        };
        std::cerr << "[ninfer-metal-serve] Dismissed yielded model '"
                  << dismissed_id << "' on async unload\n";
        emit_load_progress_stderr(dismissed);
        return dismissed;
      }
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
  transitions_cv_.notify_all();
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
            .state = "loading",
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
    const std::uint64_t wait_s =
        std::clamp<std::uint64_t>(idle_timeout_seconds_, 1ULL, 5ULL);
    reaper_cv_.wait_for(rlock, std::chrono::seconds(wait_s), [this] {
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
        if (m->pinned) {
          continue;
        }
        if (m->router->active_requests() > 0) {
          last_activity_epoch_s_[m->id] = now_s;
          last_activity_epoch_ms_[m->id] = steady_now_ms();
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
      if (!yield_model_for_pressure(id, "idle_timeout",
                                    /*auto_restore_eligible=*/false)) {
        (void)unload_model(id);
      }
    }
  }
}

void MultiModelHost::stop_all() {
  if (stopping_.exchange(true, std::memory_order_acq_rel)) {
    return;
  }
  transitions_cv_.notify_all();
  stop_ssd_cache_coordinator();
  stop_memory_guard();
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
      if (uma_arbiter_ != nullptr) {
        const std::int32_t cpid = m->router->backend_child_pid();
        if (cpid > 0) {
          uma_arbiter_->unregister_child_pid(cpid);
        }
      }
      m->router->stop();
    }
  }
}

bool MultiModelHost::erase_yielded_model_locked(std::string_view key,
                                                std::string *erased_id_out) {
  const std::string_view trimmed = trim_ascii_sv(key);
  if (trimmed.empty()) {
    return false;
  }
  auto find_match = [&](std::string_view probe) -> std::string {
    if (const auto it = yielded_models_.find(std::string(probe));
        it != yielded_models_.end()) {
      return it->first;
    }
    for (const auto &id : yielded_order_) {
      const auto it = yielded_models_.find(id);
      if (it == yielded_models_.end()) {
        continue;
      }
      if (ascii_iequals_sv(it->second.id, probe) ||
          (!it->second.api_alias.empty() &&
           ascii_iequals_sv(it->second.api_alias, probe))) {
        return it->first;
      }
    }
    return {};
  };

  std::string matched = find_match(trimmed);
  if (matched.empty()) {
    if (const std::size_t slash = trimmed.find('/');
        slash != std::string_view::npos && slash + 1U < trimmed.size()) {
      matched = find_match(trim_ascii_sv(trimmed.substr(slash + 1U)));
    }
  }
  if (matched.empty()) {
    return false;
  }
  yielded_models_.erase(matched);
  std::erase(yielded_order_, matched);
  models_generation_.fetch_add(1ULL, std::memory_order_acq_rel);
  if (erased_id_out != nullptr) {
    *erased_id_out = matched;
  }
  return true;
}

std::vector<YieldedModelEntry> MultiModelHost::yielded_models() const {
  std::lock_guard lock(models_mutex_);
  std::vector<YieldedModelEntry> out;
  out.reserve(yielded_order_.size());
  for (const auto &id : yielded_order_) {
    if (const auto it = yielded_models_.find(id); it != yielded_models_.end()) {
      out.push_back(it->second);
    }
  }
  return out;
}

std::optional<YieldedModelEntry>
MultiModelHost::find_yielded_model(std::string_view key) const {
  const std::string_view trimmed = trim_ascii_sv(key);
  if (trimmed.empty()) {
    return std::nullopt;
  }
  std::lock_guard lock(models_mutex_);
  auto lookup_locked =
      [&](std::string_view probe) -> std::optional<YieldedModelEntry> {
    if (const auto it = yielded_models_.find(std::string(probe));
        it != yielded_models_.end()) {
      return it->second;
    }
    for (const auto &id : yielded_order_) {
      const auto it = yielded_models_.find(id);
      if (it == yielded_models_.end()) {
        continue;
      }
      if (ascii_iequals_sv(it->second.id, probe) ||
          (!it->second.api_alias.empty() &&
           ascii_iequals_sv(it->second.api_alias, probe))) {
        return it->second;
      }
    }
    return std::nullopt;
  };
  if (auto found = lookup_locked(trimmed); found.has_value()) {
    return found;
  }
  if (const std::size_t slash = trimmed.find('/');
      slash != std::string_view::npos && slash + 1U < trimmed.size()) {
    const std::string_view stripped = trim_ascii_sv(trimmed.substr(slash + 1U));
    if (!stripped.empty()) {
      return lookup_locked(stripped);
    }
  }
  return std::nullopt;
}

bool MultiModelHost::set_model_pinned(std::string_view model_id, bool pinned) {
  const std::string_view trimmed = trim_ascii_sv(model_id);
  if (trimmed.empty()) {
    return false;
  }
  auto probe_candidates = [&](std::string_view probe) -> bool {
    if (const auto it = models_by_id_.find(std::string(probe));
        it != models_by_id_.end() && it->second != nullptr) {
      it->second->pinned = pinned;
      it->second->source_config.pinned = pinned;
      return true;
    }
    for (const auto &inst : model_order_) {
      if (inst == nullptr) {
        continue;
      }
      if (ascii_iequals_sv(inst->id, probe) ||
          (!inst->api_alias.empty() && ascii_iequals_sv(inst->api_alias, probe))) {
        inst->pinned = pinned;
        inst->source_config.pinned = pinned;
        return true;
      }
    }
    if (const auto yit = yielded_models_.find(std::string(probe));
        yit != yielded_models_.end()) {
      yit->second.pinned = pinned;
      yit->second.config.pinned = pinned;
      if (!pinned) {
        yit->second.auto_restore_eligible = false;
      }
      return true;
    }
    for (const auto &yid : yielded_order_) {
      const auto yit = yielded_models_.find(yid);
      if (yit == yielded_models_.end()) {
        continue;
      }
      if (ascii_iequals_sv(yit->second.id, probe) ||
          (!yit->second.api_alias.empty() &&
           ascii_iequals_sv(yit->second.api_alias, probe))) {
        yit->second.pinned = pinned;
        yit->second.config.pinned = pinned;
        if (!pinned) {
          yit->second.auto_restore_eligible = false;
        }
        return true;
      }
    }
    return false;
  };

  std::scoped_lock lock(models_mutex_);
  if (probe_candidates(trimmed)) {
    models_generation_.fetch_add(1ULL, std::memory_order_acq_rel);
    return true;
  }
  if (const std::size_t slash = trimmed.find('/');
      slash != std::string_view::npos && slash + 1U < trimmed.size()) {
    const std::string_view stripped = trim_ascii_sv(trimmed.substr(slash + 1U));
    if (!stripped.empty() && probe_candidates(stripped)) {
      models_generation_.fetch_add(1ULL, std::memory_order_acq_rel);
      return true;
    }
  }
  return false;
}

std::uint64_t MultiModelHost::hibernate_idle_models_for_pressure() {
  struct Candidate {
    std::shared_ptr<ModelInstance> model;
    std::int64_t activity_s = 0;
  };
  std::vector<Candidate> candidates;
  {
    std::lock_guard lock(models_mutex_);
    for (const auto &m : model_order_) {
      if (m == nullptr || m->router == nullptr || !m->router->is_running()) {
        continue;
      }
      if (m->router->active_requests() > 0) {
        last_hibernated_activity_s_.erase(m->id);
        continue;
      }
      const auto act_it = last_activity_epoch_s_.find(m->id);
      const std::int64_t act_s =
          (act_it != last_activity_epoch_s_.end()) ? act_it->second : 0;
      const auto hib_it = last_hibernated_activity_s_.find(m->id);
      if (hib_it != last_hibernated_activity_s_.end() &&
          hib_it->second == act_s) {
        continue;
      }
      candidates.push_back(Candidate{.model = m, .activity_s = act_s});
    }
  }

  std::uint64_t total_freed = 0ULL;
  for (const auto &cand : candidates) {
    if (cand.model->router->active_requests() > 0) {
      continue;
    }
    try {
      const auto report =
          cand.model->router->trim_cache(std::numeric_limits<std::uint64_t>::max());
      total_freed += report.freed_bytes;
      {
        std::lock_guard lock(models_mutex_);
        if (report.resident_bytes > 0ULL) {
          cand.model->allocated_budget_bytes = report.resident_bytes;
        }
        last_hibernated_activity_s_[cand.model->id] = cand.activity_s;
      }
    } catch (...) {
    }
  }
  if (total_freed > 0ULL && uma_arbiter_ != nullptr) {
    uma_arbiter_->record_memory_release(total_freed);
  }
  return total_freed;
}

std::optional<std::string>
MultiModelHost::select_pressure_victim_id(bool include_pinned) const {
  std::lock_guard lock(models_mutex_);
  std::optional<std::string> best_id;
  std::pair<std::int64_t, std::int64_t> best_activity{
      std::numeric_limits<std::int64_t>::max(),
      std::numeric_limits<std::int64_t>::max()};
  for (const auto &m : model_order_) {
    if (m == nullptr || m->router == nullptr || !m->router->is_running()) {
      continue;
    }
    if (!include_pinned && m->pinned) {
      continue;
    }
    if (m->router->active_requests() > 0) {
      continue;
    }
    const auto act_it = last_activity_epoch_s_.find(m->id);
    const std::int64_t act_s =
        (act_it != last_activity_epoch_s_.end()) ? act_it->second : 0;
    const auto act_ms_it = last_activity_epoch_ms_.find(m->id);
    const std::int64_t act_ms =
        (act_ms_it != last_activity_epoch_ms_.end()) ? act_ms_it->second : 0;
    const std::pair<std::int64_t, std::int64_t> act{act_s, act_ms};
    if (!best_id.has_value() || act < best_activity) {
      best_id = m->id;
      best_activity = act;
    }
  }
  return best_id;
}

std::uint64_t MultiModelHost::evict_idle_unpinned_for_target(
    std::uint64_t required_bytes, std::string_view incoming_id,
    std::string_view yield_reason) {
  auto compute_deficit = [&](std::uint64_t &out_budget_deficit,
                             std::uint64_t &out_uma_deficit) -> bool {
    out_budget_deficit = 0ULL;
    out_uma_deficit = 0ULL;
    const std::uint64_t eff_budget = effective_memory_budget_bytes();
    const std::uint64_t used_res = total_resident_memory_bytes();
    if (eff_budget > 0ULL && required_bytes > 0ULL &&
        used_res > eff_budget - std::min(eff_budget, required_bytes)) {
      const std::uint64_t needed_total =
          (used_res <= std::numeric_limits<std::uint64_t>::max() - required_bytes)
              ? (used_res + required_bytes)
              : std::numeric_limits<std::uint64_t>::max();
      if (needed_total > eff_budget) {
        out_budget_deficit = needed_total - eff_budget;
      }
    }
    if (uma_arbiter_ != nullptr) {
      const auto snap = uma_arbiter_->snapshot();
      if (snap.host_guard_enabled) {
        if (required_bytes > 0ULL &&
            snap.free_headroom_bytes < required_bytes) {
          out_uma_deficit = required_bytes - snap.free_headroom_bytes;
        }
      }
    }
    return out_budget_deficit == 0ULL && out_uma_deficit == 0ULL;
  };

  std::uint64_t budget_deficit = 0ULL;
  std::uint64_t uma_deficit = 0ULL;
  if (compute_deficit(budget_deficit, uma_deficit)) {
    return 0ULL;
  }

  // Reclaim elastic / warm prefix cache across ALL running models (including
  // active ones) before hibernating or evicting any peer model.
  if (uma_arbiter_ != nullptr) {
    const std::uint64_t need = std::max(budget_deficit, uma_deficit);
    if (need > 0ULL) {
      static_cast<void>(uma_arbiter_->reclaim_warm(need, /*async_allowed=*/false));
      if (compute_deficit(budget_deficit, uma_deficit)) {
        return 0ULL;
      }
    }
  }

  (void)hibernate_idle_models_for_pressure();
  if (compute_deficit(budget_deficit, uma_deficit)) {
    return 0ULL;
  }

  struct Candidate {
    std::string id;
    std::int64_t act_s = 0;
    std::int64_t act_ms = 0;
    std::uint64_t est_bytes = 0;
  };
  std::vector<Candidate> candidates;
  std::uint64_t total_evictable_bytes = 0ULL;
  {
    std::lock_guard lock(models_mutex_);
    for (const auto &m : model_order_) {
      if (m == nullptr || m->router == nullptr || !m->router->is_running()) {
        continue;
      }
      if (m->pinned || m->id == incoming_id || m->router->active_requests() > 0) {
        continue;
      }
      std::uint64_t est = 0ULL;
      try {
        est = m->router->resident_memory_bytes();
      } catch (...) {
      }
      est = std::max(est, m->estimated_resident_bytes_override);
      if (est == 0ULL) {
        est = m->allocated_budget_bytes;
      }
      const auto act_s_it = last_activity_epoch_s_.find(m->id);
      const auto act_ms_it = last_activity_epoch_ms_.find(m->id);
      candidates.push_back(Candidate{
          .id = m->id,
          .act_s = act_s_it != last_activity_epoch_s_.end() ? act_s_it->second : 0,
          .act_ms =
              act_ms_it != last_activity_epoch_ms_.end() ? act_ms_it->second : 0,
          .est_bytes = est,
      });
      total_evictable_bytes += est;
    }
  }

  // Refuse to evict idle non-pinned peers if even yielding ALL of them cannot
  // satisfy the required budget/headroom (e.g., pinned model holds remaining RAM).
  if (candidates.empty() ||
      total_evictable_bytes < std::max(budget_deficit, uma_deficit)) {
    return 0ULL;
  }

  std::sort(candidates.begin(), candidates.end(),
            [](const Candidate &a, const Candidate &b) {
              return std::tie(a.act_s, a.act_ms, a.id) <
                     std::tie(b.act_s, b.act_ms, b.id);
            });

  std::uint64_t freed_total = 0ULL;
  for (const auto &cand : candidates) {
    if (yield_model_for_pressure(cand.id, yield_reason,
                                 /*auto_restore_eligible=*/false)) {
      freed_total += cand.est_bytes;
      if (uma_arbiter_ != nullptr) {
        (void)uma_arbiter_->evaluate_pressure();
      }
      if (compute_deficit(budget_deficit, uma_deficit)) {
        break;
      }
    }
  }
  return freed_total;
}

bool MultiModelHost::yield_model_for_pressure(const std::string &model_id,
                                              std::string_view reason,
                                              bool auto_restore_eligible) {
  std::shared_ptr<ModelInstance> victim;
  YieldedModelEntry entry;
  {
    std::lock_guard lock(models_mutex_);
    const auto it = models_by_id_.find(model_id);
    if (it == models_by_id_.end() || it->second == nullptr) {
      return false;
    }
    victim = it->second;
    if (victim->router != nullptr && victim->router->active_requests() > 0) {
      return false;
    }
    std::uint64_t est_resident = 0ULL;
    if (victim->router != nullptr) {
      try {
        est_resident = victim->router->resident_memory_bytes();
      } catch (...) {
      }
    }
    est_resident =
        std::max(est_resident, victim->estimated_resident_bytes_override);

    entry.id = victim->id;
    entry.api_alias = victim->api_alias;
    entry.config = victim->source_config;
    if (entry.config.id.empty()) {
      entry.config.id = victim->id;
    }
    entry.config.api_alias = victim->api_alias;
    entry.config.pinned = victim->pinned;
    entry.pinned = victim->pinned;
    entry.kvmem_persisted = victim->kvmem_persisted_capable;
    entry.auto_restore_eligible = auto_restore_eligible;
    entry.estimated_resident_bytes = est_resident;
    entry.reason = std::string(reason);
    entry.yielded_at_ms = steady_now_ms();

    models_by_id_.erase(victim->id);
    if (!victim->api_alias.empty() && victim->api_alias != victim->id) {
      const auto ait = models_by_id_.find(victim->api_alias);
      if (ait != models_by_id_.end() && ait->second == victim) {
        models_by_id_.erase(ait);
      }
    }
    last_activity_epoch_s_.erase(victim->id);
    last_activity_epoch_ms_.erase(victim->id);
    last_hibernated_activity_s_.erase(victim->id);
    prefix_cache_meta_.erase(victim->id);
    std::erase(model_order_, victim);

    if (!yielded_models_.contains(entry.id)) {
      yielded_order_.push_back(entry.id);
    }
    yielded_models_[entry.id] = entry;
    models_generation_.fetch_add(1ULL, std::memory_order_acq_rel);
  }

  std::int32_t victim_child_pid = -1;
  if (victim->router != nullptr) {
    victim_child_pid = victim->router->backend_child_pid();
    victim->router->set_activity_callback({});
    if (entry.kvmem_persisted) {
      try {
        static_cast<void>(
            victim->router->trim_cache(std::numeric_limits<std::uint64_t>::max()));
      } catch (...) {
      }
    }
    victim->router->stop();
  }
  {
    std::lock_guard coord_lock(coord_mutex_);
    last_scheduler_hint_.erase(entry.id);
  }
  victim.reset();
  update_contention_hints();

  if (uma_arbiter_ != nullptr) {
    if (victim_child_pid > 0) {
      uma_arbiter_->unregister_child_pid(victim_child_pid);
    }
    if (entry.estimated_resident_bytes > 0ULL) {
      uma_arbiter_->record_memory_release(entry.estimated_resident_bytes);
    }
  }
  emit_yield_progress_stderr(entry);
  std::cerr << "[ninfer-metal-serve] Yielded model '" << entry.id
            << "' (reason=" << entry.reason << ", pinned="
            << (entry.pinned ? "true" : "false") << ", kvmem_persisted="
            << (entry.kvmem_persisted ? "true" : "false") << ")\n";
  return true;
}

bool MultiModelHost::wake_yielded_model(const std::string &model_id,
                                          std::string *error_out,
                                          int *http_status_out) {
  std::shared_ptr<WakeCoalesceState> wake_state;
  bool is_leader = false;
  {
    std::lock_guard wlock(wake_mutex_);
    if (const auto it = in_flight_wakes_.find(model_id);
        it != in_flight_wakes_.end()) {
      wake_state = it->second;
    } else {
      wake_state = std::make_shared<WakeCoalesceState>();
      in_flight_wakes_.emplace(model_id, wake_state);
      is_leader = true;
    }
  }

  if (!is_leader) {
    std::unique_lock slock(wake_state->mu);
    wake_state->cv.wait(slock, [&] { return wake_state->done; });
    if (error_out != nullptr) {
      *error_out = wake_state->error;
    }
    if (http_status_out != nullptr) {
      *http_status_out = wake_state->http_status;
    }
    return wake_state->ok;
  }

  auto finish = [&](bool ok, int status, std::string err) -> bool {
    {
      std::lock_guard wlock(wake_mutex_);
      in_flight_wakes_.erase(model_id);
    }
    {
      std::lock_guard slock(wake_state->mu);
      wake_state->ok = ok;
      wake_state->http_status = status;
      wake_state->error = err;
      wake_state->done = true;
    }
    wake_state->cv.notify_all();
    if (error_out != nullptr) {
      *error_out = std::move(err);
    }
    if (http_status_out != nullptr) {
      *http_status_out = status;
    }
    return ok;
  };

  try {
    if (find_model(model_id) != nullptr) {
      return finish(true, 200, {});
    }
    const auto y_opt = find_yielded_model(model_id);
    if (!y_opt.has_value()) {
      return finish(false, 404, "Model '" + model_id + "' not found");
    }
    const YieldedModelEntry &y = *y_opt;

    (void)evict_idle_unpinned_for_target(y.estimated_resident_bytes, y.id,
                                         "lru_wake_eviction");

    if (uma_arbiter_ != nullptr) {
      UmaMemorySnapshot snap = uma_arbiter_->snapshot();
      const auto level = snap.pressure_level;
      if (snap.host_guard_enabled &&
          (level != UmaPressureLevel::Ok ||
           (y.estimated_resident_bytes > 0ULL &&
            snap.free_headroom_bytes < y.estimated_resident_bytes))) {
        const double req_gib =
            static_cast<double>(y.estimated_resident_bytes) /
            static_cast<double>(1ULL << 30);
        const double avail_gib =
            static_cast<double>(snap.free_headroom_bytes) /
            static_cast<double>(1ULL << 30);
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2) << "Model '" << y.id
            << "' is currently yielded under host memory pressure (level="
            << uma_pressure_level_name(level) << ", required=" << req_gib
            << " GiB, available_headroom=" << avail_gib << " GiB)";
        return finish(false, 503, oss.str());
      }
    }

    const ProviderRegistry reg_copy = cached_or_guard_registry();
    (void)load_model(y.config, reg_copy);
    return finish(true, 200, {});
  } catch (const std::exception &ex) {
    const std::string msg = ex.what();
    const bool is_mem_err =
        msg.find("memory") != std::string::npos ||
        msg.find("budget") != std::string::npos ||
        msg.find("headroom") != std::string::npos;
    return finish(false, is_mem_err ? 503 : 500, msg);
  } catch (...) {
    return finish(false, 500, "unknown error waking yielded model");
  }
}

void MultiModelHost::cache_provider_registry(const ProviderRegistry &registry) {
  if (registry.providers().empty()) {
    return;
  }
  std::lock_guard glock(guard_mutex_);
  cached_provider_registry_ = registry;
}

ProviderRegistry MultiModelHost::cached_or_guard_registry() const {
  std::lock_guard glock(guard_mutex_);
  if (!guard_options_.provider_registry.providers().empty()) {
    return guard_options_.provider_registry;
  }
  return cached_provider_registry_;
}

bool MultiModelHost::wait_for_loading_model(std::string_view model_id,
                                            std::chrono::milliseconds timeout,
                                            std::string *error_out) const {
  if (find_model(model_id) != nullptr) {
    return true;
  }
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  const std::string target_id(model_id);
  std::unique_lock lock(transitions_mutex_);
  for (;;) {
    lock.unlock();
    if (find_model(target_id) != nullptr) {
      return true;
    }
    lock.lock();
    if (stopping_.load(std::memory_order_acquire)) {
      if (error_out != nullptr) {
        *error_out = "server is shutting down";
      }
      return false;
    }
    const auto it = transitions_.find(target_id);
    if (it == transitions_.end()) {
      lock.unlock();
      return find_model(target_id) != nullptr;
    }
    if (it->second.state == "failed") {
      if (error_out != nullptr) {
        *error_out = it->second.error.empty()
                         ? ("Model '" + target_id + "' failed to load")
                         : it->second.error;
      }
      return false;
    }
    if (it->second.state != "loading") {
      lock.unlock();
      return find_model(target_id) != nullptr;
    }
    if (transitions_cv_.wait_until(lock, deadline) ==
        std::cv_status::timeout) {
      if (error_out != nullptr) {
        *error_out = "Timed out waiting for model '" + target_id + "' to finish loading";
      }
      return false;
    }
  }
}

void MultiModelHost::start_memory_guard(MemoryGuardOptions options) {
  cache_provider_registry(options.provider_registry);
  stop_memory_guard();
  if (!options.enabled || uma_arbiter_ == nullptr ||
      stopping_.load(std::memory_order_acquire)) {
    return;
  }
  UmaHostGuardConfig hg{};
  hg.enabled = true;
  hg.tier = options.tier;
  hg.custom_ceiling_bytes = options.custom_ceiling_bytes;
  hg.sampler = options.sampler;
  uma_arbiter_->configure_host_guard(std::move(hg));
  uma_arbiter_->set_pressure_callback(
      [this](UmaPressureLevel /*level*/, int /*os_level*/) {
        notify_memory_pressure();
      });
  if (options.enable_os_pressure_monitor && !options.sampler) {
    uma_arbiter_->start_os_pressure_monitor();
  }

  std::lock_guard lock(guard_mutex_);
  guard_options_ = std::move(options);
  guard_stopping_ = false;
  guard_wakeup_requested_ = true;
  headroom_ok_since_.reset();
  guard_thread_ = std::thread([this] { memory_guard_loop(); });
}

void MultiModelHost::stop_memory_guard() {
  if (uma_arbiter_ != nullptr) {
    uma_arbiter_->stop_os_pressure_monitor();
    uma_arbiter_->set_pressure_callback({});
  }
  {
    std::lock_guard lock(guard_mutex_);
    guard_stopping_ = true;
    guard_wakeup_requested_ = true;
    headroom_ok_since_.reset();
  }
  guard_cv_.notify_all();
  if (guard_thread_.joinable()) {
    guard_thread_.join();
  }
  admission_paused_.store(false, std::memory_order_release);
}

void MultiModelHost::notify_memory_pressure() {
  {
    std::lock_guard lock(guard_mutex_);
    guard_wakeup_requested_ = true;
  }
  guard_cv_.notify_one();
}

void MultiModelHost::memory_guard_loop() {
  for (;;) {
    MemoryGuardOptions opts;
    bool has_work_or_active = false;
    {
      std::lock_guard lock(guard_mutex_);
      if (guard_stopping_ || stopping_.load(std::memory_order_acquire)) {
        break;
      }
      opts = guard_options_;
      guard_wakeup_requested_ = false;
    }

    if (uma_arbiter_ != nullptr) {
      UmaMemorySnapshot snap{};
      UmaPressureLevel level = uma_arbiter_->evaluate_pressure(&snap);
      admission_paused_.store(level != UmaPressureLevel::Ok,
                              std::memory_order_release);

      if (level != UmaPressureLevel::Ok) {
        std::lock_guard glock(guard_mutex_);
        headroom_ok_since_.reset();
      }

      if (level >= UmaPressureLevel::Soft) {
        if (snap.warm_reclaimable_bytes > 0ULL) {
          const std::uint64_t cur_used =
              snap.pinned_bytes + snap.warm_reclaimable_bytes;
          const std::uint64_t excess =
              (snap.low_watermark_bytes > 0ULL &&
               cur_used > snap.low_watermark_bytes)
                  ? (cur_used - snap.low_watermark_bytes)
                  : snap.warm_reclaimable_bytes;
          const std::uint64_t reclaimed = uma_arbiter_->reclaim_warm(
              excess, /*async_allowed=*/(level == UmaPressureLevel::Soft));
          if (reclaimed > 0ULL) {
            snap = uma_arbiter_->snapshot();
            level = snap.pressure_level;
            admission_paused_.store(level != UmaPressureLevel::Ok,
                                    std::memory_order_release);
          }
        }
        if (level >= UmaPressureLevel::Soft) {
          const std::uint64_t freed = hibernate_idle_models_for_pressure();
          if (freed > 0ULL) {
            snap = uma_arbiter_->snapshot();
            level = snap.pressure_level;
            admission_paused_.store(level != UmaPressureLevel::Ok,
                                    std::memory_order_release);
          }
        }
      }

      if (level >= UmaPressureLevel::Hard) {
        if (snap.warm_reclaimable_bytes > 0ULL) {
          const std::uint64_t hard_reclaimed = uma_arbiter_->reclaim_warm(
              snap.warm_reclaimable_bytes, /*async_allowed=*/false);
          if (hard_reclaimed > 0ULL) {
            snap = uma_arbiter_->snapshot();
            level = snap.pressure_level;
            admission_paused_.store(level != UmaPressureLevel::Ok,
                                    std::memory_order_release);
          }
        }
        for (;;) {
          if (level < UmaPressureLevel::Hard ||
              stopping_.load(std::memory_order_acquire)) {
            break;
          }
          const auto victim =
              select_pressure_victim_id(/*include_pinned=*/false);
          if (!victim.has_value()) {
            break;
          }
          const std::string_view reason =
              (level == UmaPressureLevel::Emergency)
                  ? "emergency_memory_pressure"
                  : "hard_memory_pressure";
          if (!yield_model_for_pressure(*victim, reason,
                                        /*auto_restore_eligible=*/false)) {
            break;
          }
          snap = uma_arbiter_->snapshot();
          level = snap.pressure_level;
          admission_paused_.store(level != UmaPressureLevel::Ok,
                                  std::memory_order_release);
          if (level < UmaPressureLevel::Hard) {
            break;
          }
        }
      }

      if (level == UmaPressureLevel::Emergency &&
          !stopping_.load(std::memory_order_acquire)) {
        for (;;) {
          const auto victim =
              select_pressure_victim_id(/*include_pinned=*/true);
          if (!victim.has_value()) {
            break;
          }
          if (!yield_model_for_pressure(*victim, "emergency_memory_pressure",
                                        /*auto_restore_eligible=*/true)) {
            break;
          }
          snap = uma_arbiter_->snapshot();
          level = snap.pressure_level;
          admission_paused_.store(level != UmaPressureLevel::Ok,
                                  std::memory_order_release);
          if (level != UmaPressureLevel::Emergency) {
            break;
          }
        }
        if (level == UmaPressureLevel::Emergency &&
            !stopping_.load(std::memory_order_acquire) &&
            snap.host_guard_enabled && snap.abort_limit_bytes > 0ULL &&
            snap.own_phys_footprint_bytes > snap.abort_limit_bytes) {
          auto abort_phase = [&](bool pinned_flag) -> bool {
            std::vector<std::shared_ptr<ModelInstance>> targets;
            {
              std::lock_guard mlock(models_mutex_);
              for (const auto &m : model_order_) {
                if (m != nullptr && m->router != nullptr &&
                    m->pinned == pinned_flag &&
                    m->router->active_requests() > 0) {
                  targets.push_back(m);
                }
              }
            }
            bool any_aborted = false;
            for (const auto &m : targets) {
              if (m->router->abort_active_requests(
                      "prefill_memory_aborted: emergency UMA pressure exceeded abort limit") >
                  0U) {
                any_aborted = true;
              }
            }
            return any_aborted;
          };
          if (abort_phase(/*pinned_flag=*/false)) {
            level = uma_arbiter_->evaluate_pressure(&snap);
            admission_paused_.store(level != UmaPressureLevel::Ok,
                                    std::memory_order_release);
          }
          if (level == UmaPressureLevel::Emergency &&
              snap.host_guard_enabled && snap.abort_limit_bytes > 0ULL &&
              snap.own_phys_footprint_bytes > snap.abort_limit_bytes) {
            (void)abort_phase(/*pinned_flag=*/true);
          }
        }
      }

      // Cooldown auto-restore for Emergency-yielded Pinned models.
      const std::uint64_t cooldown_ms =
          opts.auto_restore_cooldown_ms_override > 0U
              ? static_cast<std::uint64_t>(
                    opts.auto_restore_cooldown_ms_override)
              : opts.auto_restore_cooldown_seconds * 1000ULL;
      if (level == UmaPressureLevel::Ok && cooldown_ms > 0ULL &&
          !stopping_.load(std::memory_order_acquire)) {
        std::optional<YieldedModelEntry> restore_cand;
        {
          std::lock_guard mlock(models_mutex_);
          for (const auto &id : yielded_order_) {
            const auto it = yielded_models_.find(id);
            if (it != yielded_models_.end() && it->second.pinned &&
                it->second.auto_restore_eligible) {
              restore_cand = it->second;
              break;
            }
          }
        }
        if (restore_cand.has_value()) {
          const std::uint64_t req = restore_cand->estimated_resident_bytes;
          const double restore_soft_ratio =
              snap.host_guard_enabled
                  ? omlx::m5::uma_guard_tier_soft_ratio(snap.tier)
                  : 0.90;
          const std::uint64_t soft_limit =
              snap.effective_budget_bytes > 0ULL
                  ? static_cast<std::uint64_t>(
                        static_cast<double>(snap.effective_budget_bytes) *
                        restore_soft_ratio)
                  : std::numeric_limits<std::uint64_t>::max();
          const bool fits_headroom =
              (req == 0ULL || snap.free_headroom_bytes >= req) &&
              (snap.own_phys_footprint_bytes + req < soft_limit);

          bool should_restore = false;
          {
            std::lock_guard glock(guard_mutex_);
            if (fits_headroom) {
              const auto now = std::chrono::steady_clock::now();
              if (!headroom_ok_since_.has_value()) {
                headroom_ok_since_ = now;
              } else {
                const auto elapsed_ms =
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        now - *headroom_ok_since_)
                        .count();
                if (elapsed_ms >= static_cast<std::int64_t>(cooldown_ms)) {
                  headroom_ok_since_.reset();
                  should_restore = true;
                }
              }
            } else {
              headroom_ok_since_.reset();
            }
          }
          if (should_restore) {
            std::string wake_err;
            int wake_status = 0;
            if (!wake_yielded_model(restore_cand->id, &wake_err, &wake_status)) {
              std::cerr << "[ninfer-metal-serve] Cooldown auto-restore deferred for '"
                        << restore_cand->id << "': " << wake_err << '\n';
            }
          }
        } else {
          std::lock_guard glock(guard_mutex_);
          headroom_ok_since_.reset();
        }
      }

      has_work_or_active = (level != UmaPressureLevel::Ok);
      if (!has_work_or_active) {
        for (const auto &m : models()) {
          if (m != nullptr && m->router != nullptr &&
              m->router->active_requests() > 0) {
            has_work_or_active = true;
            break;
          }
        }
        if (!has_work_or_active) {
          const auto yielded = yielded_models();
          has_work_or_active = std::any_of(
              yielded.begin(), yielded.end(), [](const YieldedModelEntry &y) {
                return y.pinned && y.auto_restore_eligible;
              });
        }
      }
    }

    const std::uint32_t wait_ms = has_work_or_active
                                      ? std::max(10U, opts.active_poll_interval_ms)
                                      : std::max(10U, opts.idle_poll_interval_ms);
    std::unique_lock lock(guard_mutex_);
    guard_cv_.wait_for(lock, std::chrono::milliseconds(wait_ms), [this] {
      return guard_stopping_ || stopping_.load(std::memory_order_acquire) ||
             guard_wakeup_requested_;
    });
    if (guard_stopping_ || stopping_.load(std::memory_order_acquire)) {
      break;
    }
  }
}

void MultiModelHost::configure_ssd_cache_pool(SsdCachePoolConfig config) {
  const SsdCachePoolPlan plan =
      resolve_ssd_cache_pool_plan(make_serve_config_for_ssd_pool(config));
  std::lock_guard lock(ssd_pool_mutex_);
  ssd_pool_config_ = std::move(config);
  ssd_pool_snapshot_.mode = plan.mode;
  ssd_pool_snapshot_.hot_idle_demote_seconds = plan.hot_idle_demote_seconds;
  ssd_pool_snapshot_.cold_ttl_seconds = plan.cold_ttl_seconds;
  ssd_pool_snapshot_.cold_ttl_include_pinned = plan.cold_ttl_include_pinned;
  ssd_pool_snapshot_.total_quota_bytes = plan.total_quota_bytes;
  ssd_pool_snapshot_.volumes.clear();
  ssd_pool_snapshot_.volumes.reserve(plan.volumes.size());
  for (const auto &v : plan.volumes) {
    ssd_pool_snapshot_.volumes.push_back(SsdPoolVolumeSnapshot{
        .cache_root = v.cache_root,
        .mount_point = v.mount_point,
        .priority = v.priority,
        .enabled = v.enabled,
        .is_internal = v.is_internal,
        .mounted = v.mounted,
        .failure_reason = v.failure_reason,
        .is_manual_cap = v.is_manual_cap,
        .quota_bytes = v.effective_quota_bytes,
        .total_bytes = v.total_bytes,
        .available_bytes = v.available_bytes,
    });
  }
}

SsdCachePoolPlan MultiModelHost::current_ssd_cache_pool_plan() const {
  SsdCachePoolConfig cfg;
  {
    std::lock_guard lock(ssd_pool_mutex_);
    cfg = ssd_pool_config_;
  }
  return resolve_ssd_cache_pool_plan(make_serve_config_for_ssd_pool(cfg));
}

SsdCachePoolSnapshot MultiModelHost::ssd_cache_pool_snapshot() const {
  std::lock_guard lock(ssd_pool_mutex_);
  if (!ssd_pool_snapshot_.volumes.empty() || ssd_pool_snapshot_.last_sweep_unix_ms > 0ULL ||
      ssd_pool_snapshot_.mode == "off") {
    return ssd_pool_snapshot_;
  }
  const SsdCachePoolPlan plan =
      resolve_ssd_cache_pool_plan(make_serve_config_for_ssd_pool(ssd_pool_config_));
  SsdCachePoolSnapshot snap = ssd_pool_snapshot_;
  snap.mode = plan.mode;
  snap.hot_idle_demote_seconds = plan.hot_idle_demote_seconds;
  snap.cold_ttl_seconds = plan.cold_ttl_seconds;
  snap.cold_ttl_include_pinned = plan.cold_ttl_include_pinned;
  snap.total_quota_bytes = plan.total_quota_bytes;
  for (const auto &v : plan.volumes) {
    snap.volumes.push_back(SsdPoolVolumeSnapshot{
        .cache_root = v.cache_root,
        .mount_point = v.mount_point,
        .priority = v.priority,
        .enabled = v.enabled,
        .is_internal = v.is_internal,
        .mounted = v.mounted,
        .failure_reason = v.failure_reason,
        .is_manual_cap = v.is_manual_cap,
        .quota_bytes = v.effective_quota_bytes,
        .total_bytes = v.total_bytes,
        .available_bytes = v.available_bytes,
    });
  }
  return snap;
}

void MultiModelHost::start_ssd_cache_coordinator() {
  std::lock_guard lock(ssd_pool_mutex_);
  if (ssd_pool_thread_.joinable()) {
    return;
  }
  ssd_pool_stopping_ = false;
  ssd_pool_thread_ =
      std::thread([this]() { ssd_cache_coordinator_loop(); });
}

void MultiModelHost::stop_ssd_cache_coordinator() {
  {
    std::lock_guard lock(ssd_pool_mutex_);
    ssd_pool_stopping_ = true;
    ssd_pool_cv_.notify_all();
  }
  if (ssd_pool_thread_.joinable()) {
    ssd_pool_thread_.join();
  }
}

void MultiModelHost::ssd_cache_coordinator_loop() {
  for (;;) {
    std::uint32_t interval_s = 30U;
    {
      std::unique_lock lock(ssd_pool_mutex_);
      interval_s = std::max(1U, ssd_pool_config_.sweep_interval_seconds);
      ssd_pool_cv_.wait_for(
          lock, std::chrono::seconds(interval_s), [this]() {
            return ssd_pool_stopping_ ||
                   stopping_.load(std::memory_order_acquire);
          });
      if (ssd_pool_stopping_ || stopping_.load(std::memory_order_acquire)) {
        break;
      }
    }
    try {
      (void)run_ssd_cache_sweep_once(0ULL);
    } catch (...) {
    }
  }
}

KvCacheReapReport
MultiModelHost::run_ssd_cache_sweep_once(std::uint64_t now_unix_ms_override) {
  const SsdCachePoolPlan plan = current_ssd_cache_pool_plan();
  const std::uint64_t now_ms =
      now_unix_ms_override > 0ULL ? now_unix_ms_override : wall_unix_now_ms();
  KvCacheReapReport agg_report{};

  if (plan.mode == "off") {
    std::lock_guard lock(ssd_pool_mutex_);
    ssd_pool_snapshot_.mode = plan.mode;
    ssd_pool_snapshot_.hot_idle_demote_seconds = plan.hot_idle_demote_seconds;
    ssd_pool_snapshot_.cold_ttl_seconds = plan.cold_ttl_seconds;
    ssd_pool_snapshot_.cold_ttl_include_pinned = plan.cold_ttl_include_pinned;
    ssd_pool_snapshot_.total_quota_bytes = 0ULL;
    ssd_pool_snapshot_.total_used_bytes = 0ULL;
    ssd_pool_snapshot_.total_dormant_used_bytes = 0ULL;
    ssd_pool_snapshot_.total_sessions = 0ULL;
    ssd_pool_snapshot_.last_sweep_unix_ms = now_ms;
    ssd_pool_snapshot_.volumes.clear();
    return agg_report;
  }

  const std::size_t n_vols = plan.volumes.size();
  const auto active_models = models();
  struct ActiveModelState {
    std::shared_ptr<ModelInstance> model;
    KvCacheReapReport report;
  };
  std::vector<ActiveModelState> active_states;
  active_states.reserve(active_models.size());
  std::unordered_set<std::string> active_model_subdirs;

  // 1) Sweep loaded models (hot->cold idle demotion, cold TTL expiry, per-model cap).
  for (const auto &m : active_models) {
    if (m == nullptr || m->router == nullptr) {
      continue;
    }
    KvCacheReapRequest req;
    req.hot_idle_demote_seconds = plan.hot_idle_demote_seconds;
    req.cold_ttl_seconds = plan.cold_ttl_seconds;
    req.include_pinned = plan.cold_ttl_include_pinned;
    req.now_unix_ms_override = now_unix_ms_override;
    req.updated_volume_quotas_bytes.reserve(n_vols);
    for (const auto &v : plan.volumes) {
      if (!v.enabled || !v.mounted) {
        req.updated_volume_quotas_bytes.push_back(0ULL);
      } else if (m->kvmem_cap_bytes > 0ULL) {
        req.updated_volume_quotas_bytes.push_back(
            std::min(m->kvmem_cap_bytes, v.effective_quota_bytes));
      } else {
        req.updated_volume_quotas_bytes.push_back(v.effective_quota_bytes);
      }
    }
    try {
      KvCacheReapReport rep = m->router->reap_kv_cache(req);
      agg_report.hot_demoted_entries += rep.hot_demoted_entries;
      agg_report.hot_demoted_uma_bytes += rep.hot_demoted_uma_bytes;
      agg_report.hot_dedup_dropped_entries += rep.hot_dedup_dropped_entries;
      agg_report.cold_ttl_deleted_sessions += rep.cold_ttl_deleted_sessions;
      agg_report.cold_ttl_freed_bytes += rep.cold_ttl_freed_bytes;

      if (m->kvmem_cap_bytes > 0ULL &&
          rep.cold_used_bytes_after > m->kvmem_cap_bytes) {
        KvCacheReapRequest cap_req;
        cap_req.target_cold_free_bytes =
            rep.cold_used_bytes_after - m->kvmem_cap_bytes;
        cap_req.include_pinned = plan.cold_ttl_include_pinned;
        KvCacheReapReport cap_rep = m->router->reap_kv_cache(cap_req);
        agg_report.cold_quota_evicted_sessions +=
            cap_rep.cold_quota_evicted_sessions;
        agg_report.cold_quota_freed_bytes += cap_rep.cold_quota_freed_bytes;
        rep.cold_used_bytes_after = cap_rep.cold_used_bytes_after;
        rep.oldest_cold_session_unix_ms = cap_rep.oldest_cold_session_unix_ms;
        if (!cap_rep.volumes.empty()) {
          rep.volumes = std::move(cap_rep.volumes);
        }
      }

      for (const auto &rv : rep.volumes) {
        if (!rv.root_dir.empty()) {
          active_model_subdirs.insert(canonical_dir_key(rv.root_dir));
        }
      }
      active_states.push_back(
          ActiveModelState{.model = m, .report = std::move(rep)});
    } catch (...) {
    }
  }

  // 2) Scan dormant model subdirs on each enabled mounted volume & apply cold TTL.
  struct DormantEntry {
    std::filesystem::path dir_path;
    std::uint64_t used_bytes = 0;
    std::uint64_t session_count = 0;
    std::uint64_t oldest_access_unix_ms = 0;
  };
  std::vector<std::vector<DormantEntry>> dormant_by_vol(n_vols);
  for (std::size_t vi = 0; vi < n_vols; ++vi) {
    const auto &v = plan.volumes[vi];
    if (!v.enabled || !v.mounted || v.cache_root.empty()) {
      continue;
    }
    std::error_code ec;
    const std::filesystem::path root_p(v.cache_root);
    if (!std::filesystem::is_directory(root_p, ec)) {
      continue;
    }
    for (const auto &de : std::filesystem::directory_iterator(root_p, ec)) {
      if (ec) {
        break;
      }
      if (!de.is_directory(ec)) {
        continue;
      }
      const std::string ckey = canonical_dir_key(de.path());
      if (active_model_subdirs.contains(ckey)) {
        continue;
      }
      if (plan.cold_ttl_seconds > 0ULL) {
        const auto ttl_rep = NvmeKvTier::reap_dormant_model_dir(
            de.path(), plan.cold_ttl_seconds, 0ULL,
            plan.cold_ttl_include_pinned, now_unix_ms_override);
        agg_report.cold_ttl_deleted_sessions += ttl_rep.evicted_sessions;
        agg_report.cold_ttl_freed_bytes += ttl_rep.freed_bytes;
      }
      const auto summary = NvmeKvTier::inspect_dormant_model_dir(de.path());
      if (summary.used_bytes > 0ULL || summary.session_count > 0ULL) {
        dormant_by_vol[vi].push_back(DormantEntry{
            .dir_path = de.path(),
            .used_bytes = summary.used_bytes,
            .session_count = summary.session_count,
            .oldest_access_unix_ms = summary.oldest_access_unix_ms,
        });
      }
    }
  }

  // Helper matching a loaded model's KvCacheReapReport volume to plan volume index vi.
  auto find_model_vol_idx = [&](const KvCacheReapReport &rep,
                                std::size_t vi) -> std::optional<std::size_t> {
    if (rep.volumes.size() == n_vols && vi < rep.volumes.size()) {
      return vi;
    }
    const std::string root_canon = canonical_dir_key(plan.volumes[vi].cache_root);
    for (std::size_t rvi = 0; rvi < rep.volumes.size(); ++rvi) {
      if (rep.volumes[rvi].root_dir.empty()) {
        continue;
      }
      const std::string cand = canonical_dir_key(rep.volumes[rvi].root_dir);
      if (cand == root_canon || cand.starts_with(root_canon + "/")) {
        return rvi;
      }
    }
    return std::nullopt;
  };

  // 3) Cross-model per-volume global quota enforcement (LRU across active + dormant).
  for (std::size_t vi = 0; vi < n_vols; ++vi) {
    const auto &v = plan.volumes[vi];
    if (!v.enabled || !v.mounted || v.effective_quota_bytes == 0ULL) {
      continue;
    }
    std::uint64_t total_vol_used = 0ULL;
    for (const auto &d : dormant_by_vol[vi]) {
      total_vol_used += d.used_bytes;
    }
    for (const auto &as : active_states) {
      if (const auto mvi = find_model_vol_idx(as.report, vi); mvi.has_value()) {
        total_vol_used += as.report.volumes[*mvi].used_bytes;
      }
    }
    if (total_vol_used <= v.effective_quota_bytes) {
      continue;
    }
    std::uint64_t excess = total_vol_used - v.effective_quota_bytes;

    struct EvictCand {
      std::uint64_t oldest_ms = 0;
      bool is_dormant = false;
      std::size_t idx = 0;
      std::uint64_t used_bytes = 0;
    };
    std::vector<EvictCand> cands;
    for (std::size_t di = 0; di < dormant_by_vol[vi].size(); ++di) {
      if (dormant_by_vol[vi][di].used_bytes > 0ULL) {
        cands.push_back(EvictCand{
            .oldest_ms = dormant_by_vol[vi][di].oldest_access_unix_ms,
            .is_dormant = true,
            .idx = di,
            .used_bytes = dormant_by_vol[vi][di].used_bytes,
        });
      }
    }
    for (std::size_t ai = 0; ai < active_states.size(); ++ai) {
      if (const auto mvi = find_model_vol_idx(active_states[ai].report, vi);
          mvi.has_value()) {
        const auto &vu = active_states[ai].report.volumes[*mvi];
        if (vu.used_bytes > 0ULL) {
          cands.push_back(EvictCand{
              .oldest_ms = vu.oldest_session_unix_ms,
              .is_dormant = false,
              .idx = ai,
              .used_bytes = vu.used_bytes,
          });
        }
      }
    }
    std::sort(cands.begin(), cands.end(),
              [](const EvictCand &a, const EvictCand &b) {
                const std::uint64_t oa =
                    a.oldest_ms > 0ULL
                        ? a.oldest_ms
                        : std::numeric_limits<std::uint64_t>::max();
                const std::uint64_t ob =
                    b.oldest_ms > 0ULL
                        ? b.oldest_ms
                        : std::numeric_limits<std::uint64_t>::max();
                if (oa != ob) {
                  return oa < ob;
                }
                return a.is_dormant > b.is_dormant;
              });

    for (const auto &c : cands) {
      if (excess == 0ULL) {
        break;
      }
      const std::uint64_t target = std::min(excess, c.used_bytes);
      if (c.is_dormant) {
        auto &d = dormant_by_vol[vi][c.idx];
        const auto rep = NvmeKvTier::reap_dormant_model_dir(
            d.dir_path, 0ULL, target, plan.cold_ttl_include_pinned,
            now_unix_ms_override);
        agg_report.cold_quota_evicted_sessions += rep.evicted_sessions;
        agg_report.cold_quota_freed_bytes += rep.freed_bytes;
        const auto after_sum =
            NvmeKvTier::inspect_dormant_model_dir(d.dir_path);
        d.used_bytes = after_sum.used_bytes;
        d.session_count = after_sum.session_count;
        d.oldest_access_unix_ms = after_sum.oldest_access_unix_ms;
        excess = (rep.freed_bytes >= excess) ? 0ULL : (excess - rep.freed_bytes);
      } else {
        auto &as = active_states[c.idx];
        try {
          KvCacheReapRequest ev_req;
          ev_req.target_cold_free_bytes = target;
          if (as.report.volumes.size() == n_vols) {
            ev_req.target_volume_index = vi;
          }
          ev_req.include_pinned = plan.cold_ttl_include_pinned;
          const auto rep = as.model->router->reap_kv_cache(ev_req);
          agg_report.cold_quota_evicted_sessions +=
              rep.cold_quota_evicted_sessions;
          agg_report.cold_quota_freed_bytes += rep.cold_quota_freed_bytes;
          as.report.cold_used_bytes_after = rep.cold_used_bytes_after;
          as.report.oldest_cold_session_unix_ms =
              rep.oldest_cold_session_unix_ms;
          if (!rep.volumes.empty()) {
            as.report.volumes = rep.volumes;
          }
          excess = (rep.cold_quota_freed_bytes >= excess)
                       ? 0ULL
                       : (excess - rep.cold_quota_freed_bytes);
        } catch (...) {
        }
      }
    }
  }

  // 4) Assemble final pool snapshot and publish under ssd_pool_mutex_.
  SsdCachePoolSnapshot next_snap;
  next_snap.mode = plan.mode;
  next_snap.hot_idle_demote_seconds = plan.hot_idle_demote_seconds;
  next_snap.cold_ttl_seconds = plan.cold_ttl_seconds;
  next_snap.cold_ttl_include_pinned = plan.cold_ttl_include_pinned;
  next_snap.total_quota_bytes = plan.total_quota_bytes;
  next_snap.last_sweep_unix_ms = now_ms;
  next_snap.volumes.reserve(n_vols);

  std::uint64_t total_used = 0ULL;
  std::uint64_t total_dormant = 0ULL;
  std::uint64_t total_sessions = 0ULL;
  std::uint64_t min_oldest_global = 0ULL;

  for (std::size_t vi = 0; vi < n_vols; ++vi) {
    const auto &v = plan.volumes[vi];
    SsdPoolVolumeSnapshot vs;
    vs.cache_root = v.cache_root;
    vs.mount_point = v.mount_point;
    vs.priority = v.priority;
    vs.enabled = v.enabled;
    vs.is_internal = v.is_internal;
    vs.mounted = v.mounted;
    vs.failure_reason = v.failure_reason;
    vs.is_manual_cap = v.is_manual_cap;
    vs.quota_bytes = v.effective_quota_bytes;
    vs.total_bytes = v.total_bytes;
    vs.available_bytes = v.available_bytes;

    for (const auto &d : dormant_by_vol[vi]) {
      vs.dormant_used_bytes += d.used_bytes;
      vs.dormant_sessions += d.session_count;
      vs.used_bytes += d.used_bytes;
      if (d.oldest_access_unix_ms > 0ULL &&
          (vs.oldest_session_unix_ms == 0ULL ||
           d.oldest_access_unix_ms < vs.oldest_session_unix_ms)) {
        vs.oldest_session_unix_ms = d.oldest_access_unix_ms;
      }
    }
    for (const auto &as : active_states) {
      if (const auto mvi = find_model_vol_idx(as.report, vi); mvi.has_value()) {
        const auto &rv = as.report.volumes[*mvi];
        vs.used_bytes += rv.used_bytes;
        vs.page_used_bytes += rv.page_used_bytes;
        vs.session_used_bytes += rv.session_used_bytes;
        vs.active_sessions += rv.active_sessions;
        if (rv.oldest_session_unix_ms > 0ULL &&
            (vs.oldest_session_unix_ms == 0ULL ||
             rv.oldest_session_unix_ms < vs.oldest_session_unix_ms)) {
          vs.oldest_session_unix_ms = rv.oldest_session_unix_ms;
        }
      }
    }

    total_used += vs.used_bytes;
    total_dormant += vs.dormant_used_bytes;
    total_sessions += vs.active_sessions + vs.dormant_sessions;
    if (vs.oldest_session_unix_ms > 0ULL &&
        (min_oldest_global == 0ULL ||
         vs.oldest_session_unix_ms < min_oldest_global)) {
      min_oldest_global = vs.oldest_session_unix_ms;
    }
    next_snap.volumes.push_back(std::move(vs));
  }

  next_snap.total_used_bytes = total_used;
  next_snap.total_dormant_used_bytes = total_dormant;
  next_snap.total_sessions = total_sessions;

  agg_report.cold_used_bytes_after = total_used;
  agg_report.oldest_cold_session_unix_ms = min_oldest_global;

  {
    std::lock_guard lock(ssd_pool_mutex_);
    next_snap.cumulative_hot_demoted_entries =
        ssd_pool_snapshot_.cumulative_hot_demoted_entries +
        agg_report.hot_demoted_entries;
    next_snap.cumulative_hot_dedup_dropped_entries =
        ssd_pool_snapshot_.cumulative_hot_dedup_dropped_entries +
        agg_report.hot_dedup_dropped_entries;
    next_snap.cumulative_cold_ttl_deleted_sessions =
        ssd_pool_snapshot_.cumulative_cold_ttl_deleted_sessions +
        agg_report.cold_ttl_deleted_sessions;
    next_snap.cumulative_cold_quota_evicted_sessions =
        ssd_pool_snapshot_.cumulative_cold_quota_evicted_sessions +
        agg_report.cold_quota_evicted_sessions;
    ssd_pool_snapshot_ = std::move(next_snap);
  }
  return agg_report;
}

KvCacheReapReport
MultiModelHost::clear_all_cold_caches(bool include_pinned,
                                      bool include_dormant) {
  KvCacheReapReport total{};
  const auto active_models = models();
  const SsdCachePoolPlan plan = current_ssd_cache_pool_plan();
  const std::size_t n_vols = plan.volumes.size();
  std::vector<KvCacheReapReport> active_reports;
  std::unordered_set<std::string> active_model_subdirs;
  for (const auto &m : active_models) {
    if (m == nullptr || m->router == nullptr) {
      continue;
    }
    try {
      KvCacheReapReport rep = m->router->clear_cold_cache(include_pinned);
      total.cold_quota_evicted_sessions += rep.cold_quota_evicted_sessions;
      total.cold_quota_freed_bytes += rep.cold_quota_freed_bytes;
      for (const auto &rv : rep.volumes) {
        if (!rv.root_dir.empty()) {
          active_model_subdirs.insert(canonical_dir_key(rv.root_dir));
        }
      }
      active_reports.push_back(std::move(rep));
    } catch (...) {
    }
  }

  struct DormantSummary {
    std::uint64_t used_bytes = 0;
    std::uint64_t session_count = 0;
    std::uint64_t oldest_access_unix_ms = 0;
  };
  std::vector<DormantSummary> dormant_totals(n_vols);

  for (std::size_t vi = 0; vi < n_vols; ++vi) {
    const auto &v = plan.volumes[vi];
    if (!v.enabled || !v.mounted || v.cache_root.empty()) {
      continue;
    }
    std::error_code ec;
    const std::filesystem::path root_p(v.cache_root);
    if (!std::filesystem::is_directory(root_p, ec)) {
      continue;
    }
    for (const auto &de : std::filesystem::directory_iterator(root_p, ec)) {
      if (ec) {
        break;
      }
      if (!de.is_directory(ec)) {
        continue;
      }
      if (active_model_subdirs.contains(canonical_dir_key(de.path()))) {
        continue;
      }
      if (include_dormant) {
        const auto drep = NvmeKvTier::reap_dormant_model_dir(
            de.path(), 0ULL, std::numeric_limits<std::uint64_t>::max(),
            include_pinned, 0ULL);
        total.cold_quota_evicted_sessions += drep.evicted_sessions;
        total.cold_quota_freed_bytes += drep.freed_bytes;
      }
      const auto summary = NvmeKvTier::inspect_dormant_model_dir(de.path());
      if (summary.used_bytes > 0ULL || summary.session_count > 0ULL) {
        dormant_totals[vi].used_bytes += summary.used_bytes;
        dormant_totals[vi].session_count += summary.session_count;
        if (summary.oldest_access_unix_ms > 0ULL &&
            (dormant_totals[vi].oldest_access_unix_ms == 0ULL ||
             summary.oldest_access_unix_ms <
                 dormant_totals[vi].oldest_access_unix_ms)) {
          dormant_totals[vi].oldest_access_unix_ms =
              summary.oldest_access_unix_ms;
        }
      }
    }
  }

  auto find_model_vol_idx = [&](const KvCacheReapReport &rep,
                                std::size_t vi) -> std::optional<std::size_t> {
    if (rep.volumes.size() == n_vols && vi < rep.volumes.size()) {
      return vi;
    }
    const std::string root_canon = canonical_dir_key(plan.volumes[vi].cache_root);
    for (std::size_t rvi = 0; rvi < rep.volumes.size(); ++rvi) {
      if (rep.volumes[rvi].root_dir.empty()) {
        continue;
      }
      const std::string cand = canonical_dir_key(rep.volumes[rvi].root_dir);
      if (cand == root_canon || cand.starts_with(root_canon + "/")) {
        return rvi;
      }
    }
    return std::nullopt;
  };

  SsdCachePoolSnapshot next_snap;
  next_snap.mode = plan.mode;
  next_snap.hot_idle_demote_seconds = plan.hot_idle_demote_seconds;
  next_snap.cold_ttl_seconds = plan.cold_ttl_seconds;
  next_snap.cold_ttl_include_pinned = plan.cold_ttl_include_pinned;
  next_snap.total_quota_bytes = plan.total_quota_bytes;
  next_snap.last_sweep_unix_ms = wall_unix_now_ms();
  next_snap.volumes.reserve(n_vols);

  std::uint64_t total_used = 0ULL;
  std::uint64_t total_dormant = 0ULL;
  std::uint64_t total_sessions = 0ULL;
  std::uint64_t min_oldest_global = 0ULL;

  for (std::size_t vi = 0; vi < n_vols; ++vi) {
    const auto &v = plan.volumes[vi];
    SsdPoolVolumeSnapshot vs;
    vs.cache_root = v.cache_root;
    vs.mount_point = v.mount_point;
    vs.priority = v.priority;
    vs.enabled = v.enabled;
    vs.is_internal = v.is_internal;
    vs.mounted = v.mounted;
    vs.failure_reason = v.failure_reason;
    vs.is_manual_cap = v.is_manual_cap;
    vs.quota_bytes = v.effective_quota_bytes;
    vs.total_bytes = v.total_bytes;
    vs.available_bytes = v.available_bytes;

    vs.dormant_used_bytes = dormant_totals[vi].used_bytes;
    vs.dormant_sessions = dormant_totals[vi].session_count;
    vs.used_bytes += vs.dormant_used_bytes;
    vs.oldest_session_unix_ms = dormant_totals[vi].oldest_access_unix_ms;

    for (const auto &rep : active_reports) {
      if (const auto mvi = find_model_vol_idx(rep, vi); mvi.has_value()) {
        const auto &rv = rep.volumes[*mvi];
        vs.used_bytes += rv.used_bytes;
        vs.page_used_bytes += rv.page_used_bytes;
        vs.session_used_bytes += rv.session_used_bytes;
        vs.active_sessions += rv.active_sessions;
        if (rv.oldest_session_unix_ms > 0ULL &&
            (vs.oldest_session_unix_ms == 0ULL ||
             rv.oldest_session_unix_ms < vs.oldest_session_unix_ms)) {
          vs.oldest_session_unix_ms = rv.oldest_session_unix_ms;
        }
      }
    }

    total_used += vs.used_bytes;
    total_dormant += vs.dormant_used_bytes;
    total_sessions += vs.active_sessions + vs.dormant_sessions;
    if (vs.oldest_session_unix_ms > 0ULL &&
        (min_oldest_global == 0ULL ||
         vs.oldest_session_unix_ms < min_oldest_global)) {
      min_oldest_global = vs.oldest_session_unix_ms;
    }
    total.volumes.push_back(KvCacheVolumeUsage{
        .root_dir = vs.cache_root,
        .mounted = vs.mounted,
        .failure_reason = vs.failure_reason,
        .quota_bytes = vs.quota_bytes,
        .used_bytes = vs.used_bytes,
        .page_used_bytes = vs.page_used_bytes,
        .session_used_bytes = vs.session_used_bytes,
        .active_sessions = vs.active_sessions,
        .oldest_session_unix_ms = vs.oldest_session_unix_ms,
    });
    next_snap.volumes.push_back(std::move(vs));
  }

  next_snap.total_used_bytes = total_used;
  next_snap.total_dormant_used_bytes = total_dormant;
  next_snap.total_sessions = total_sessions;

  total.cold_used_bytes_after = total_used;
  total.oldest_cold_session_unix_ms = min_oldest_global;

  {
    std::lock_guard lock(ssd_pool_mutex_);
    next_snap.cumulative_hot_demoted_entries =
        ssd_pool_snapshot_.cumulative_hot_demoted_entries;
    next_snap.cumulative_hot_dedup_dropped_entries =
        ssd_pool_snapshot_.cumulative_hot_dedup_dropped_entries;
    next_snap.cumulative_cold_ttl_deleted_sessions =
        ssd_pool_snapshot_.cumulative_cold_ttl_deleted_sessions;
    next_snap.cumulative_cold_quota_evicted_sessions =
        ssd_pool_snapshot_.cumulative_cold_quota_evicted_sessions +
        total.cold_quota_evicted_sessions;
    ssd_pool_snapshot_ = std::move(next_snap);
  }
  return total;
}

} // namespace omlx::m5::serve
