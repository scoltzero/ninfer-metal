#pragma once

#include "omlx_m5/types.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace omlx::m5::serve {

enum class UnsupportedMediaPolicy : std::uint8_t {
  StripHistorical = 0,
  PlaceholderAll = 1,
  Error = 2,
};

[[nodiscard]] UnsupportedMediaPolicy
parse_unsupported_media_policy(std::string_view value);
[[nodiscard]] const char *
unsupported_media_policy_to_string(UnsupportedMediaPolicy policy) noexcept;

struct SsdCacheVolumeConfig {
  std::string path;
  std::uint32_t priority = 0;
  bool enabled = true;
  std::optional<double> max_gb;
};

struct DetectedStorageVolume {
  std::string id;
  std::string name;
  std::string mount_point;
  std::string default_cache_path;
  bool is_internal = true;
  bool mounted = true;
  bool writable = true;
  std::uint64_t total_bytes = 0;
  std::uint64_t available_bytes = 0;
  double recommended_auto_gb = 0.0;
};

struct ResolvedSsdPoolVolume {
  std::string cache_root;
  std::string mount_point;
  std::uint32_t priority = 0;
  bool enabled = true;
  bool is_internal = true;
  bool mounted = true;
  std::string failure_reason;
  bool is_manual_cap = false;
  std::uint64_t total_bytes = 0;
  std::uint64_t available_bytes = 0;
  std::uint64_t effective_quota_bytes = 0;
};

struct SsdCachePoolPlan {
  std::string mode = "auto"; // "auto" | "manual" | "off"
  std::uint64_t hot_idle_demote_seconds = 900;
  std::uint64_t cold_ttl_seconds = 3600;
  bool cold_ttl_include_pinned = false;
  std::uint64_t total_quota_bytes = 0;
  double total_quota_gb = 0.0;
  std::vector<ResolvedSsdPoolVolume> volumes;
};

enum class StrictJsonSchemaPolicy : std::uint8_t {
  Reject = 0,
  BestEffort = 1,
};

[[nodiscard]] StrictJsonSchemaPolicy
parse_strict_json_schema_policy(std::string_view value);
[[nodiscard]] const char *
strict_json_schema_policy_to_string(StrictJsonSchemaPolicy policy) noexcept;

struct ModelServeConfig {
  std::string id;
  std::string api_alias;
  nlohmann::json generation_defaults = nlohmann::json::object();
  std::string model_dir;
  std::string provider = "auto";
  std::string artifact;
  std::string draft_dir;
  std::string draft_policy = "auto";
  std::string draft_dir_v1;
  std::string draft_dir_v2;
  std::string draft_artifact;
  std::string mtp_artifact;
  std::string engram_artifact;
  std::string kernel_dir;
  std::string chat_template;
  std::string lora_adapter;
  std::string lora_mode = "merge";

  std::int32_t max_concurrency = 1;
  std::int32_t max_context = 32768;
  std::string kv_dtype = "bf16";
  std::string ple_residency = "auto";
  std::string cached_states = "exact";
  std::string prefill_engine = "auto";
  PrefillLinearMode prefill_linear_mode = PrefillLinearMode::Auto;
  PrefillAttentionMode prefill_attention_mode = PrefillAttentionMode::ExactNax;
  bool prefill_sparse_minference = false;
  bool prefill_cache_blend = false;
  PrefillAneMode prefill_ane_mode = PrefillAneMode::Off;
  bool prefill_ane_mode_explicit = false;
  bool prefill_ane_offload = false;
  bool prefill_ane_offload_explicit = false;
  std::string spec_search = "auto";
  std::string sampling_contract = kDefaultServingSamplingContract;
  std::optional<bool> rolling_prefix_cache;
  std::optional<double> prefix_cache_gb;
  std::optional<double> prefix_cache_elastic_max_gb; // nil/-1 = auto, 0 = off, >0 = manual GiB
  std::optional<std::int64_t> vision_max_pixels;
  bool vision_max_pixels_explicit = false;
  std::optional<std::string> batch_mode;
  std::optional<double> memory_budget_gb;
  std::uint64_t memory_budget_bytes = 0;
  std::optional<bool> chunked_prefill;
  std::optional<std::int32_t> prefill_chunk_size;
  std::string concurrent_priority = "balanced"; // "prefill" | "balanced" | "decode"
  std::string long_prompt_handling = "context"; // "context" | "speed"
  std::string prefill_workspace_mode = "performance"; // "performance" | "balanced" | "memory"
  std::uint32_t initial_cache_blocks = 0;

  SpeculativeBackend spec_backend = SpeculativeBackend::none;
  bool spec_backend_auto = false;
  std::uint32_t draft_tokens = 0;

  // Per-model KV acceleration (ActKV-Lite + KVMem NVMe 2-tier)
  KvAccelMode kv_accel_mode = KvAccelMode::off;
  std::uint32_t actkv_budget_tokens = 0; // 0 = auto
  std::uint32_t actkv_reserve_tokens = 2048;
  std::uint32_t actkv_sink_pages = 2;
  bool actkv_adaptive_budget = true;
  double actkv_lrfu_decay = 0.95;
  std::string kvmem_disk_path;
  double kvmem_disk_gb = -1.0; // -1.0 = auto (uses shared SSD cache pool)
  std::uint32_t kvmem_recall_top_pages = 16;

  // Tracks explicit per-model KV accel settings so global env defaults do not
  // override explicit per-model TOML entries ([models.<id>] / [[models]] / [sidecar.models.<id>]).
  bool kv_accel_mode_explicit = false;
  bool actkv_budget_tokens_explicit = false;
  bool actkv_reserve_tokens_explicit = false;
  bool actkv_sink_pages_explicit = false;
  bool actkv_adaptive_budget_explicit = false;
  bool actkv_lrfu_decay_explicit = false;
  bool kvmem_disk_path_explicit = false;
  bool kvmem_disk_gb_explicit = false;
  bool kvmem_recall_top_pages_explicit = false;

  // Per-model Dynamic / Static YaRN RoPE context extension (512K / 1M)
  RopeScalingMode rope_scaling_mode = RopeScalingMode::off;
  double rope_yarn_factor = 0.0; // 0 = auto
  std::uint32_t rope_yarn_original_max_position_embeddings = 0; // 0 = auto
  double rope_yarn_beta_fast = 32.0;
  double rope_yarn_beta_slow = 1.0;
  double rope_yarn_mscale = 0.0; // 0 = auto

  bool rope_scaling_mode_explicit = false;
  bool rope_yarn_factor_explicit = false;
  bool rope_yarn_original_max_position_embeddings_explicit = false;
  bool rope_yarn_beta_fast_explicit = false;
  bool rope_yarn_beta_slow_explicit = false;
  bool rope_yarn_mscale_explicit = false;

  bool prefix_cache_gb_explicit = false;
  bool prefix_cache_elastic_max_gb_explicit = false;
  bool prefix_cache_nvme_spill = true;
  bool prefix_cache_nvme_spill_explicit = false;
  bool prefix_cache_persist_on_shutdown = true;
  bool prefix_cache_persist_on_shutdown_explicit = false;
  std::string prompt_lookup = "auto";
  std::int32_t max_output_tokens = 0; // 0 = default min(32768, max_context / 2)
  bool pinned = false;
  std::map<std::string, std::int32_t> thinking_effort_budgets = {
      {"minimal", 512}, {"low", 1024}, {"medium", 4096},
      {"high", 16384},  {"xhigh", 0},  {"max", 0},
  };
};

struct SidecarModelOverride {
  std::optional<std::string> artifact;
  std::optional<std::string> draft_dir;
  std::optional<std::string> draft_policy;
  std::optional<std::string> draft_dir_v1;
  std::optional<std::string> draft_dir_v2;
  std::optional<std::string> draft_artifact;
  std::optional<std::string> mtp_artifact;
  std::optional<std::string> engram_artifact;
  std::optional<std::string> kernel_dir;
  std::optional<std::string> lora_adapter;
  std::optional<std::string> lora_mode;

  std::optional<std::int32_t> max_concurrency;
  std::optional<std::int32_t> max_context;
  std::optional<std::string> kv_dtype;
  std::optional<std::string> ple_residency;
  std::optional<std::string> cached_states;
  std::optional<std::string> prefill_engine;
  std::optional<PrefillLinearMode> prefill_linear_mode;
  std::optional<PrefillAttentionMode> prefill_attention_mode;
  std::optional<bool> prefill_sparse_minference;
  std::optional<bool> prefill_cache_blend;
  std::optional<PrefillAneMode> prefill_ane_mode;
  std::optional<bool> prefill_ane_offload;
  std::optional<std::string> prefill_workspace_mode;
  std::optional<std::string> spec_search;
  std::optional<std::string> sampling_contract;
  std::optional<bool> rolling_prefix_cache;
  std::optional<double> prefix_cache_gb;
  std::optional<double> prefix_cache_elastic_max_gb;
  std::optional<std::int64_t> vision_max_pixels;
  std::optional<std::string> batch_mode;
  std::optional<double> memory_budget_gb;
  std::optional<std::uint64_t> memory_budget_bytes;

  std::optional<SpeculativeBackend> spec_backend;
  std::optional<bool> spec_backend_auto;
  std::optional<std::uint32_t> draft_tokens;

  std::optional<KvAccelMode> kv_accel_mode;
  std::optional<std::uint32_t> actkv_budget_tokens;
  std::optional<std::uint32_t> actkv_reserve_tokens;
  std::optional<std::uint32_t> actkv_sink_pages;
  std::optional<bool> actkv_adaptive_budget;
  std::optional<double> actkv_lrfu_decay;
  std::optional<std::string> kvmem_disk_path;
  std::optional<double> kvmem_disk_gb;
  std::optional<std::uint32_t> kvmem_recall_top_pages;

  std::optional<RopeScalingMode> rope_scaling_mode;
  std::optional<double> rope_yarn_factor;
  std::optional<std::uint32_t> rope_yarn_original_max_position_embeddings;
  std::optional<double> rope_yarn_beta_fast;
  std::optional<double> rope_yarn_beta_slow;
  std::optional<double> rope_yarn_mscale;

  std::optional<bool> prefix_cache_nvme_spill;
  std::optional<bool> prefix_cache_persist_on_shutdown;
  std::optional<std::string> prompt_lookup;
  std::optional<std::int32_t> max_output_tokens;
  std::optional<bool> pinned;
};

struct ServeConfig {
  // Meta flags
  bool show_version = false;
  bool show_help = false;
  bool describe_models = false;
  bool explicit_providers_only = true;
  std::string model_fallback_file;
  bool no_default_config = false;
  bool config_auto_discovered = false;
  std::string config_path;

  // [server]
  std::string host = "127.0.0.1";
  int port = 8080;
  std::string api_key;
  bool cors = true;
  bool allow_empty = false;
  bool allow_unauthenticated_lan = false;
  std::string sse_keepalive_mode = "chunk"; // "chunk" | "comment" | "off"
  std::uint64_t max_audio_upload_mb = 100;
  std::vector<std::string> server_aliases;
  std::string aux_service_url;
  std::string aux_service_token;
  std::vector<std::string> providers_dirs;
  std::optional<double> memory_budget_gb;
  std::uint64_t server_memory_budget_bytes = 0;
  bool clamp_max_tokens = true;
  bool clamp_sampling_params = true;
  UnsupportedMediaPolicy unsupported_media_policy =
      UnsupportedMediaPolicy::StripHistorical;
  StrictJsonSchemaPolicy strict_json_schema_policy =
      StrictJsonSchemaPolicy::BestEffort;
  std::string fast_model;
  bool prefix_cache_gb_explicit = false;
  bool prefix_cache_elastic_max_gb_explicit = false;
  std::int32_t parent_pid = 0;

  // [model] (single-model / default template)
  std::string model_dir;
  std::string provider = "auto";
  std::string artifact;
  std::string draft_dir;
  std::string draft_policy = "auto";
  std::string draft_dir_v1;
  std::string draft_dir_v2;
  std::string draft_artifact;
  std::string mtp_artifact;
  std::string engram_artifact;
  std::string kernel_dir;
  std::string chat_template;
  std::string model_id;
  std::string lora_adapter;
  std::string lora_mode = "merge";

  // Tracks explicit CLI overrides so CLI > per-model ([sidecar.models] / [[models]]) > top-level TOML
  bool cli_lora_adapter_override = false;
  bool cli_lora_mode_override = false;
  bool cli_max_concurrency_override = false;
  bool cli_max_context_override = false;
  bool cli_kv_dtype_override = false;
  bool cli_ple_residency_override = false;
  bool cli_cached_states_override = false;
  bool cli_spec_backend_override = false;
  bool cli_draft_tokens_override = false;
  bool cli_rolling_prefix_cache_override = false;
  bool cli_prefix_cache_gb_override = false;
  bool cli_prefix_cache_elastic_max_gb_override = false;
  bool cli_vision_max_pixels_override = false;
  bool cli_sampling_contract_override = false;
  bool cli_artifact_override = false;
  bool cli_draft_dir_override = false;
  bool cli_draft_policy_override = false;
  bool cli_draft_dir_v1_override = false;
  bool cli_draft_dir_v2_override = false;
  bool cli_draft_artifact_override = false;
  bool cli_mtp_artifact_override = false;
  bool cli_engram_artifact_override = false;
  bool cli_kernel_dir_override = false;
  bool cli_prefill_linear_mode_override = false;
  bool cli_prefill_attention_mode_override = false;
  bool cli_prefill_sparse_minference_override = false;
  bool cli_prefill_cache_blend_override = false;
  bool cli_prefill_ane_mode_override = false;
  bool cli_prefill_ane_offload_override = false;
  bool cli_prefill_workspace_mode_override = false;
  bool cli_kv_accel_mode_override = false;
  bool cli_actkv_budget_tokens_override = false;
  bool cli_actkv_reserve_tokens_override = false;
  bool cli_actkv_sink_pages_override = false;
  bool cli_actkv_adaptive_budget_override = false;
  bool cli_actkv_lrfu_decay_override = false;
  bool cli_kvmem_disk_path_override = false;
  bool cli_kvmem_disk_gb_override = false;
  bool cli_kvmem_recall_top_pages_override = false;
  bool cli_rope_scaling_mode_override = false;
  bool cli_rope_yarn_factor_override = false;
  bool cli_rope_yarn_original_max_position_embeddings_override = false;
  bool cli_rope_yarn_beta_fast_override = false;
  bool cli_rope_yarn_beta_slow_override = false;
  bool cli_rope_yarn_mscale_override = false;

  // [engine]
  std::int32_t max_concurrency = 1;
  std::int32_t max_context = 32768;
  std::string kv_dtype = "bf16";
  std::string ple_residency = "auto";
  std::string cached_states = "exact";
  std::string prefill_engine = "auto";
  PrefillLinearMode prefill_linear_mode = PrefillLinearMode::Auto;
  PrefillAttentionMode prefill_attention_mode = PrefillAttentionMode::ExactNax;
  bool prefill_sparse_minference = false;
  bool prefill_cache_blend = false;
  PrefillAneMode prefill_ane_mode = PrefillAneMode::Off;
  bool prefill_ane_mode_explicit = false;
  bool prefill_ane_offload = false;
  bool prefill_ane_offload_explicit = false;
  std::string spec_search = "auto";
  std::string sampling_contract = kDefaultServingSamplingContract;
  std::optional<bool> rolling_prefix_cache;
  std::optional<double> prefix_cache_gb;
  std::optional<double> prefix_cache_elastic_max_gb; // nil/-1 = auto, 0 = off, >0 = manual GiB
  std::optional<std::int64_t> vision_max_pixels;
  bool vision_max_pixels_explicit = false;
  std::optional<std::string> batch_mode;
  std::optional<double> engine_memory_budget_gb;
  std::uint64_t memory_budget_bytes = 0;
  std::optional<bool> chunked_prefill;
  std::optional<std::int32_t> prefill_chunk_size;
  std::string concurrent_priority = "balanced"; // "prefill" | "balanced" | "decode"
  std::string long_prompt_handling = "context"; // "context" | "speed"
  std::string prefill_workspace_mode = "performance"; // "performance" | "balanced" | "memory"
  std::uint64_t idle_timeout_seconds = 0;       // 0 = disabled
  bool memory_guard_enabled = true;
  std::string memory_guard_tier = "balanced";   // "safe" | "balanced" | "aggressive" | "custom"
  std::optional<double> memory_guard_custom_ceiling_gb;
  std::uint64_t auto_restore_cooldown_seconds = 90; // 0 = lazy wake only
  std::uint32_t initial_cache_blocks = 0;       // 0 = auto
  std::uint32_t embedding_batch_size = 32;

  // Global KV acceleration defaults ([engine] / [sidecar] / env / CLI)
  KvAccelMode kv_accel_mode = KvAccelMode::off;
  std::uint32_t actkv_budget_tokens = 0;
  std::uint32_t actkv_reserve_tokens = 2048;
  std::uint32_t actkv_sink_pages = 2;
  bool actkv_adaptive_budget = true;
  double actkv_lrfu_decay = 0.95;
  std::string kvmem_disk_path;
  double kvmem_disk_gb = -1.0; // -1.0 = auto (uses shared SSD cache pool)
  std::uint32_t kvmem_recall_top_pages = 16;

  // Global Shared SSD KV Cache Pool + Hot->Cold->Delete TTL lifecycle ([engine])
  std::string ssd_cache_mode = "auto"; // "auto" | "manual" | "off"
  std::vector<SsdCacheVolumeConfig> ssd_cache_volumes;
  std::uint64_t kv_hot_idle_demote_seconds = 900;
  std::uint64_t kv_cold_ttl_seconds = 3600;
  bool kv_cold_ttl_include_pinned = false;

  // Global RoPE scaling defaults (Dynamic / Static YaRN)
  RopeScalingMode rope_scaling_mode = RopeScalingMode::off;
  double rope_yarn_factor = 0.0;
  std::uint32_t rope_yarn_original_max_position_embeddings = 0;
  double rope_yarn_beta_fast = 32.0;
  double rope_yarn_beta_slow = 1.0;
  double rope_yarn_mscale = 0.0;

  // [speculative]
  SpeculativeBackend spec_backend = SpeculativeBackend::none;
  bool spec_backend_auto = false;
  std::uint32_t draft_tokens = 0;
  std::string prompt_lookup = "auto";

  // Prefix cache NVMe persistence & thinking effort budget defaults ([engine])
  bool prefix_cache_nvme_spill = true;
  bool prefix_cache_persist_on_shutdown = true;
  std::int32_t max_output_tokens = 0;
  std::map<std::string, std::int32_t> thinking_effort_budgets = {
      {"minimal", 512}, {"low", 1024}, {"medium", 4096},
      {"high", 16384},  {"xhigh", 0},  {"max", 0},
  };

  // [sidecar.models."<id>"] per-model overrides
  std::map<std::string, SidecarModelOverride> sidecar_models;

  // [models."<id>"] per-model override tables (when model_dir is omitted)
  std::map<std::string, SidecarModelOverride> model_overrides;

  // [[models]] multi-model array (or [models."<id>"] with model_dir, or repeatable --model-dir)
  std::vector<ModelServeConfig> models;

  // Snapshot of base TOML/CLI model definitions captured before --model-overrides
  // filters disabled entries, so dynamic /v1/models/load preserves TOML inheritance.
  std::vector<ModelServeConfig> configured_models_template;
  nlohmann::json global_generation_defaults = nlohmann::json::object();
};

// Parses TOML config file (explicit --config or auto-discovered default unless
// --no-default-config is passed) and overlays CLI arguments.
ServeConfig parse_serve_config(int argc, char **argv);

// Discovers the first existing default ninfer-metal.toml in precedence order:
// 1) $NINFER_METAL_CONFIG
// 2) ./ninfer-metal.toml
// 3) ~/.config/ninfer-metal/ninfer-metal.toml
// 4) ~/Library/Application Support/oMLX/Providers/io.ninfer.metal/current/config/ninfer-metal.toml
// 5) <exe_dir>/../config/ninfer-metal.toml
// 6) <repo_root>/omlx-extend/config/ninfer-metal.toml
std::optional<std::string> discover_default_serve_config_path();

// Loads a ninfer-metal.toml file directly into an existing config.
void load_serve_toml_file(const std::string &path, ServeConfig &config);

// Parses a TOML configuration string without side effects (for /v1/config/validate-toml).
[[nodiscard]] ServeConfig
parse_serve_toml_string(std::string_view toml_text,
                        const std::filesystem::path &base_dir = {});

// Serializes an active ServeConfig to standard commented ninfer-metal.toml text.
[[nodiscard]] std::string
serialize_serve_config_to_toml(const ServeConfig &config);

// Expands a leading "~/" using $HOME when present.
std::string expand_user_path(const std::string &path);

// Resolves `spec_backend_auto` (`speculative.backend = "auto"`) against
// companion artifacts (`dflash2/` -> dflash2, `mtp.miv` / embedded MTP ->
// mtp, else none).
void resolve_auto_speculative(ModelServeConfig &model_cfg);

// Human-readable name for a SpeculativeBackend (or "auto" when unresolved).
const char *spec_backend_name(SpeculativeBackend backend,
                              bool is_auto = false) noexcept;

// Discovers the metallib directory using:
// 1) explicit kernel_dir, 2) OMLX_M5_METALLIB_DIR env,
// 3) <exe_dir>/../metallib via _NSGetExecutablePath,
// 4) <exe_dir>/metallib, 5) build-dir compile-time fallback, 6) model_dir.
std::string resolve_kernel_dir(const std::string &explicit_kernel_dir,
                               const std::string &model_dir = "");

// Resolves default model_id from model_dir basename when unset.
std::string resolve_model_id(const ModelServeConfig &model_cfg);
std::string resolve_model_id(const ServeConfig &config);

// Expands ServeConfig into the concrete list of models to host.
// Returns `config.models` if populated, otherwise synthesizes a 1-element list
// from the top-level [model] / CLI fields when `model_dir` is non-empty.
std::vector<ModelServeConfig> resolve_model_configs(const ServeConfig &config);

// Resolves a single dynamically requested model entry (matching the JSON schema
// used by --model-overrides) against `base_config` and its TOML templates.
ModelServeConfig resolve_dynamic_model_config(
    const ServeConfig &base_config, const nlohmann::json &model_entry,
    const nlohmann::json &defaults_json = nlohmann::json::object());

// Resolves total server-wide UMA memory budget cap in bytes (0 = auto).
std::uint64_t resolve_total_memory_budget_bytes(const ServeConfig &config);

// Returns true when `host` refers to a loopback address only.
[[nodiscard]] bool is_loopback_bind_host(std::string_view host) noexcept;

// Refuses non-loopback binds without API/admin authentication unless
// `config.allow_unauthenticated_lan` (or OMLX_M5_ALLOW_UNAUTHENTICATED_LAN=1) is set.
[[nodiscard]] bool validate_bind_auth_safety(const ServeConfig &config,
                                             std::string *error_out = nullptr);

// Canonical ANE request for both the load plan and the App's model description.
PrefillAneMode configured_prefill_ane_mode(const ModelServeConfig &model) noexcept;

// Enumerates local writable storage volumes (macOS internal + /Volumes/*).
[[nodiscard]] std::vector<DetectedStorageVolume> detect_local_storage_volumes();

// Computes default auto SSD quota (GiB) from available capacity.
[[nodiscard]] double compute_recommended_auto_ssd_gb(
    std::uint64_t available_bytes, std::uint64_t total_bytes,
    bool is_internal) noexcept;

// Resolves global shared SSD KV cache pool plan (priority order & quotas).
[[nodiscard]] SsdCachePoolPlan
resolve_ssd_cache_pool_plan(const ServeConfig &config);

// Rejects per-model kvmem_disk_gb values exceeding the configured shared pool.
void validate_model_kvmem_against_pool(const ModelServeConfig &model_cfg,
                                       const SsdCachePoolPlan &plan);

// Applies resolved multi-volume SSD pool quotas and cold TTL settings to LoadOptions.
void apply_ssd_cache_pool_to_load_options(const ModelServeConfig &model_cfg,
                                          const SsdCachePoolPlan &plan,
                                          LoadOptions &opts);

// Converts ModelServeConfig or ServeConfig into omlx::m5::LoadOptions.
LoadOptions to_load_options(const ModelServeConfig &model_cfg);
LoadOptions to_load_options(const ServeConfig &config);

// Formats --version output string.
std::string format_version_string();

// Formats --help usage string.
std::string format_help_string();

} // namespace omlx::m5::serve
