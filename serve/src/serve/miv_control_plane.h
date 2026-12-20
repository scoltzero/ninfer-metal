#pragma once

#include "serve/config.h"
#include "serve/multi_model_host.h"
#include "serve/prompt_prep_cache.h"
#include "serve/provider_registry.h"
#include "serve/request_intent.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <deque>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <sys/types.h>
#include <utility>
#include <vector>

namespace omlx::m5::serve {

struct MivHttpHeader {
  std::string name;
  std::string value;
};

struct MivControlRequest {
  std::string method;
  std::string path;
  std::string query;
  std::vector<MivHttpHeader> headers;
  std::string body;
  std::string remote_addr;

  [[nodiscard]] std::string header_value(std::string_view key) const;
  [[nodiscard]] std::optional<std::string> query_param(std::string_view key) const;
};

struct MivControlResponse {
  int status = 200;
  std::string content_type = "application/json; charset=utf-8";
  std::string body;
  std::vector<MivHttpHeader> headers;
};

struct MivAuthDecision {
  bool allowed = true;
  int status = 200;
  std::string content_type;
  std::string body;
};

struct MivDashboardAsset {
  bool found = false;
  const char *data = nullptr;
  std::size_t size = 0;
  const char *content_type = "";
  bool is_dashboard_index = false;
  const char *csp_header = nullptr;
};

struct MivAuxUpstreamInfo {
  bool available = false;
  std::string base_url;
  std::string host;
  int port = 0;
  std::string token;
  std::uint64_t max_audio_upload_mb = 100;
  std::uint32_t embedding_batch_size = 32;
  bool mcp_expose_tools = false;
  bool markitdown_enabled = false;
  bool markitdown_expose_model = false;
};

struct MivResolvedModel {
  std::shared_ptr<ModelInstance> model;
  std::string yielded_model_id;
  RequestPriority priority = RequestPriority::Normal;
  int error_status = 0;
  std::string error_type;
  std::string error_code;
  std::string error_message;
  bool retry_after_1s = false;
};

// In-flight request counts & prefill progress per (model id, API-key name).
// Reported by /health as `models[].clients` so the app can show who is using
// which model, track long prefill progress inline, and cancel single requests.
// Reserved client names: "$master", "$anonymous", "$unknown".
struct MivActiveRequestSnapshot {
  std::string id;
  std::string client;
  std::string harness;
  std::string phase; // "prefill" | "generating"
  std::uint64_t processed_tokens = 0;
  std::uint64_t total_tokens = 0;
  std::uint64_t cached_tokens = 0;
  double speed_tps = 0.0;
  std::optional<double> eta_seconds;
  double elapsed_seconds = 0.0;
  std::uint64_t output_tokens = 0;
};

struct MivActiveClientDetail {
  std::string name;
  int active_requests = 0;
  int prefill_active = 0;
  int generating_active = 0;
  std::vector<MivActiveRequestSnapshot> requests;
};

class MivActiveClientRegistry final {
public:
  void add(const std::string &model, const std::string &client, int delta);
  void register_request(
      std::string id, std::string model, std::string client,
      std::string harness, std::uint64_t prompt_tokens,
      std::shared_ptr<PrefillProgressState> progress,
      std::function<void()> cancel_fn);
  void mark_request_generating(std::string_view id,
                               std::size_t added_tokens) noexcept;
  void remove_request(std::string_view id);
  [[nodiscard]] bool cancel_request(std::string_view id);

  [[nodiscard]] std::vector<std::pair<std::string, int>>
  clients_for(std::string_view model) const;
  [[nodiscard]] std::vector<MivActiveClientDetail>
  detailed_clients_for(std::string_view model) const;

private:
  struct InFlightEntry {
    std::string id;
    std::string model;
    std::string client;
    std::string harness;
    std::uint64_t prompt_tokens = 0;
    std::uint64_t output_tokens = 0;
    bool generating_seen = false;
    std::chrono::steady_clock::time_point started_at;
    std::chrono::steady_clock::time_point prefill_sample_at;
    std::uint64_t prefill_sample_processed = 0;
    double last_prefill_speed_tps = 0.0;
    std::shared_ptr<PrefillProgressState> progress;
    std::function<void()> cancel_fn;
  };

  mutable std::mutex mu_;
  std::map<std::pair<std::string, std::string>, int> counts_;
  std::unordered_map<std::string, std::shared_ptr<InFlightEntry>> requests_;
  std::vector<std::string> request_order_;
};

// One completed (or cancelled) inference request, kept in a bounded ring
// buffer and served by GET /v1/usage/requests for the app's usage ledger.
struct MivUsageRecord {
  std::uint64_t id = 0;
  std::int64_t ts_ms = 0; // wall clock at submit
  std::string model;
  std::string client;  // API-key name (see MivActiveClientRegistry)
  std::string harness; // client tool detected from request headers
  std::string finish;  // finished | aborted | failed | cancelled
  std::uint64_t prompt_tokens = 0;
  std::uint64_t cached_tokens = 0;
  std::uint64_t output_tokens = 0;
  double ttft_ms = 0.0;
  double decode_tps = 0.0;
  double duration_ms = 0.0;
};

class MivUsageLog final {
public:
  MivUsageLog();
  void push(MivUsageRecord record);
  [[nodiscard]] nlohmann::json since(std::uint64_t after,
                                     std::size_t limit) const;

private:
  static constexpr std::size_t kCapacity = 20000;
  mutable std::mutex mu_;
  std::deque<MivUsageRecord> records_;
  std::uint64_t next_id_ = 1;
  std::string epoch_;
};

// RAII handle for one in-flight request: counts it in the active-client
// registry and, when finished (or destroyed), appends a MivUsageRecord.
class MivClientLease final {
public:
  MivClientLease(std::shared_ptr<MivActiveClientRegistry> registry,
                 std::shared_ptr<MivUsageLog> usage, std::string request_id,
                 std::string model, std::string client, std::string harness,
                 std::uint64_t prompt_tokens,
                 std::shared_ptr<PrefillProgressState> progress = {},
                 std::function<void()> cancel_fn = {});
  ~MivClientLease() { finish("cancelled", false, 0); }
  MivClientLease(const MivClientLease &) = delete;
  MivClientLease &operator=(const MivClientLease &) = delete;

  void on_tokens(std::size_t count) noexcept;
  void finish(std::string_view reason, bool has_cached,
              std::uint64_t cached_tokens) noexcept;

private:
  std::shared_ptr<MivActiveClientRegistry> registry_;
  std::shared_ptr<MivUsageLog> usage_;
  std::string request_id_;
  std::string model_;
  std::string client_;
  std::string harness_;
  std::uint64_t prompt_tokens_ = 0;
  std::int64_t wall_ms_ = 0;
  std::mutex mu_;
  bool finished_ = false;
  bool has_first_ = false;
  std::uint64_t output_tokens_ = 0;
  std::uint64_t first_event_tokens_ = 0;
  std::chrono::steady_clock::time_point start_;
  std::chrono::steady_clock::time_point first_;
  std::chrono::steady_clock::time_point last_;
};

struct VisionPreprocessCacheStats {
  std::uint64_t used_bytes = 0;
  std::uint64_t budget_bytes = 0;
  std::uint64_t entries = 0;
};

struct VisionCacheClearResult {
  std::uint64_t freed_bytes = 0;
  std::uint64_t evicted_entries = 0;
};

class MivControlPlane final {
public:
  MivControlPlane(ServeConfig config, std::shared_ptr<MultiModelHost> host,
                  ProviderRegistry registry = {},
                  PromptPreparationCache *prompt_prep_cache = nullptr);
  ~MivControlPlane();

  MivControlPlane(const MivControlPlane &) = delete;
  MivControlPlane &operator=(const MivControlPlane &) = delete;

  void stop_managed_aux() const noexcept;
  void reap_dead_managed_aux() const noexcept;

  void set_bound_port(int port) noexcept {
    bound_port_.store(port, std::memory_order_release);
  }
  void set_vision_preprocess_cache_hooks(
      std::function<VisionPreprocessCacheStats()> stats_fn,
      std::function<VisionCacheClearResult()> clear_fn) {
    vision_preprocess_stats_fn_ = std::move(stats_fn);
    vision_preprocess_clear_fn_ = std::move(clear_fn);
  }
  [[nodiscard]] int bound_port() const noexcept {
    return bound_port_.load(std::memory_order_acquire);
  }

  void set_responses_store_count(std::uint64_t count) noexcept {
    responses_store_records_.store(count, std::memory_order_relaxed);
  }

  void record_client_disconnect(std::string_view route, bool is_stream,
                                std::string_view phase = "disconnect") noexcept;

  void log_http_access(std::string_view path, int status) const noexcept;

  [[nodiscard]] const ServeConfig &config() const noexcept { return config_; }
  [[nodiscard]] const std::string &primary_model_id() const noexcept {
    return primary_model_id_;
  }
  [[nodiscard]] const std::vector<std::string> &resolved_aliases() const noexcept {
    return resolved_aliases_;
  }

  // Checks MIV authentication & access policy:
  // - Public routes (OPTIONS, /, /miv/*, /health, /metrics) -> allowed
  // - Admin routes (/v1/models/load, /v1/models/unload, /v1/config/toml,
  //   /v1/config/validate-toml) -> constant-time X-MIV-Admin-Token (when
  //   MIV_ADMIN_TOKEN is set) else MIV_ACCESS_FILE / config.api_key
  // - Internal routes (/internal/*) -> constant-time X-MIV-Aux-Token (when
  //   configured) or admin auth
  // - API routes (/v1/*, /messages*, /responses*) -> MIV_ACCESS_FILE hot-read
  //   or static config.api_key (Bearer / x-api-key)
  [[nodiscard]] MivAuthDecision check_auth(
      std::string_view method, std::string_view raw_path,
      const HeaderValueLookupFn &get_header,
      std::string_view remote_addr = {}) const;

  // Handles MIV control-plane routes in a transport-agnostic manner.
  // Returns std::nullopt when `(method, path)` is not a control-plane route.
  [[nodiscard]] std::optional<MivControlResponse>
  handle_route(const MivControlRequest &req);

  // Static embedded dashboard asset lookup (/, /miv/index.html,
  // /miv/dashboard.css, /miv/dashboard.js, /miv/logo.svg).
  [[nodiscard]] static MivDashboardAsset
  get_dashboard_asset(std::string_view raw_path) noexcept;

  // Queries (and optionally spawns on demand via MIV_AUX_PYTHON/MIV_AUX_SCRIPT)
  // the auxiliary Python service upstream URL and X-MIV-Aux-Token.
  [[nodiscard]] MivAuxUpstreamInfo
  get_aux_upstream(bool spawn_on_demand = true) const;

  // Merges cached OpenAI-format MCP tools in memory with zero RPC overhead.
  void merge_cached_mcp_tools_openai(OrderedJson &tools) const;
  [[nodiscard]] std::string
  get_merged_mcp_tools_json(std::string_view existing_tools_json) const;

  // Resolves a requested model ID / alias / fast_model / fallback policy /
  // Anthropic claude-* alias to a loaded ModelInstance and QoS priority.
  // When `check_admission` is true, also returns `yielded_model_id` for yielded
  // models or 503 if `host_->admission_paused()` is active.
  [[nodiscard]] MivResolvedModel resolve_target_model(
      std::string_view requested_model, std::string_view request_path = {},
      const HeaderValueLookupFn &get_header = {},
      bool check_admission = false) const;

  [[nodiscard]] RequestPriority classify_request_priority(
      const ModelInstance &target, std::string_view requested_model = {},
      const HeaderValueLookupFn &get_header = {}) const;

  [[nodiscard]] nlohmann::json build_model_object(const ModelInstance &m) const;
  [[nodiscard]] nlohmann::json
  build_yielded_model_object(const YieldedModelEntry &y) const;

  [[nodiscard]] static bool
  constant_time_equals(std::string_view a, std::string_view b) noexcept;

  // Name of the API key presented by the request (sub-key name from
  // MIV_ACCESS_FILE, or one of the reserved "$..." names).
  [[nodiscard]] std::string
  identify_client(const HeaderValueLookupFn &get_header) const;

  // Client tool ("Codex", "Claude Code", ...) inferred from request headers.
  [[nodiscard]] static std::string
  detect_harness(const HeaderValueLookupFn &get_header);

  [[nodiscard]] std::unique_ptr<MivClientLease>
  acquire_client_lease(std::string model_id,
                       const HeaderValueLookupFn &get_header,
                       std::uint64_t prompt_tokens = 0,
                       std::string request_id = {},
                       std::shared_ptr<PrefillProgressState> progress = {},
                       std::function<void()> cancel_fn = {}) const;

private:
  struct AuxRuntimeSnapshot;
  struct FallbackPolicyData {
    bool enabled = false;
    std::string preferred;
    std::string fast_model;
    std::string opus_model;
    std::string sonnet_model;
    std::string haiku_model;
  };
  struct FileStatSignature {
    std::int64_t mtime_sec = 0;
    std::int64_t mtime_nsec = 0;
    std::uint64_t size = 0;
    std::uint64_t inode = 0;
    bool operator==(const FileStatSignature &) const = default;
  };
  struct AccessRulesData {
    std::string mode;
    std::string master;
    std::vector<std::pair<std::string, std::string>> keys; // (key, name)
  };
  struct CachedAccessFile {
    std::string path;
    FileStatSignature sig{};
    bool loaded = false;
    bool valid = false;
    AccessRulesData rules;
  };
  struct CachedFallbackFile {
    std::string path;
    FileStatSignature sig{};
    bool loaded = false;
    FallbackPolicyData policy;
  };

  [[nodiscard]] std::shared_ptr<const AuxRuntimeSnapshot>
  get_aux_snapshot() const;
  [[nodiscard]] bool aux_enabled() const;
  [[nodiscard]] std::shared_ptr<const AuxRuntimeSnapshot>
  ensure_aux_started_on_demand() const;

  [[nodiscard]] MivAuthDecision authorize_admin(
      const HeaderValueLookupFn &get_header) const;
  [[nodiscard]] MivAuthDecision authorize_internal(
      const HeaderValueLookupFn &get_header) const;
  [[nodiscard]] MivAuthDecision authorize_user(
      std::string_view method, std::string_view path,
      const HeaderValueLookupFn &get_header, bool allow_inference_bypass,
      std::string_view remote_addr = {},
      bool allow_sub_keys = true) const;

  struct ResolvedModelSlot {
    std::shared_ptr<ModelInstance> loaded;
    std::optional<ModelTransitionState> loading;
    std::optional<YieldedModelEntry> yielded;
  };
  [[nodiscard]] ResolvedModelSlot
  resolve_model_slot(std::string_view candidate,
                     const FallbackPolicyData &policy) const;

  [[nodiscard]] std::optional<AccessRulesData>
  read_access_rules_cached(std::string_view path, bool *io_error_out = nullptr) const;
  [[nodiscard]] FallbackPolicyData read_fallback_policy() const;
  [[nodiscard]] std::string
  effective_fast_model_id(const FallbackPolicyData &policy) const;
  [[nodiscard]] std::shared_ptr<ModelInstance>
  resolve_model_candidate(std::string_view candidate,
                          const FallbackPolicyData &policy) const;
  [[nodiscard]] std::shared_ptr<ModelInstance>
  fallback_model(const FallbackPolicyData &policy) const;

  [[nodiscard]] MivControlResponse handle_health() const;
  [[nodiscard]] MivControlResponse handle_metrics() const;
  [[nodiscard]] MivControlResponse
  handle_usage_requests(const MivControlRequest &req) const;
  [[nodiscard]] MivControlResponse
  handle_list_models(const MivControlRequest &req) const;
  [[nodiscard]] MivControlResponse handle_models_status() const;
  [[nodiscard]] MivControlResponse
  handle_get_model(std::string_view requested_id) const;
  [[nodiscard]] MivControlResponse handle_server_info() const;
  [[nodiscard]] MivControlResponse
  handle_load_model(const MivControlRequest &req) const;
  [[nodiscard]] MivControlResponse
  handle_unload_model(const MivControlRequest &req) const;
  [[nodiscard]] MivControlResponse
  handle_pin_model(const MivControlRequest &req) const;
  [[nodiscard]] MivControlResponse
  handle_cache_clear(const MivControlRequest &req);
  [[nodiscard]] MivControlResponse
  handle_model_slots(std::string_view model_id_raw,
                     const MivControlRequest &req) const;
  [[nodiscard]] MivControlResponse
  handle_cancel_request(std::string_view request_id) const;
  [[nodiscard]] MivControlResponse
  handle_cache_reap(const MivControlRequest &req) const;
  [[nodiscard]] MivControlResponse
  handle_storage_volumes() const;
  [[nodiscard]] MivControlResponse
  handle_get_config_toml(const MivControlRequest &req) const;
  [[nodiscard]] MivControlResponse
  handle_validate_config_toml(const MivControlRequest &req) const;
  [[nodiscard]] MivControlResponse
  handle_integrations_snippet(const MivControlRequest &req) const;
  [[nodiscard]] MivControlResponse
  handle_internal_aux_register(const MivControlRequest &req);
  [[nodiscard]] MivControlResponse
  handle_internal_mcp_reload(const MivControlRequest &req);

  ServeConfig config_;
  std::shared_ptr<MultiModelHost> host_;
  ProviderRegistry registry_;
  PromptPreparationCache *prompt_prep_cache_ = nullptr;
  std::string admin_token_;
  std::string primary_model_id_;
  std::int64_t created_ts_ = 0;
  std::atomic<int> bound_port_{-1};
  std::atomic<std::uint64_t> client_disconnects_stream_{0};
  std::atomic<std::uint64_t> client_disconnects_non_stream_{0};
  std::atomic<std::uint64_t> responses_store_records_{0};
  std::vector<std::string> resolved_aliases_;
  std::shared_ptr<MivActiveClientRegistry> active_clients_ =
      std::make_shared<MivActiveClientRegistry>();
  std::shared_ptr<MivUsageLog> usage_log_ = std::make_shared<MivUsageLog>();

  mutable std::shared_mutex file_cache_mutex_;
  mutable CachedAccessFile access_file_cache_;
  mutable CachedFallbackFile fallback_file_cache_;

  mutable std::shared_mutex aux_mutex_;
  mutable std::shared_ptr<const AuxRuntimeSnapshot> aux_snapshot_;
  mutable std::mutex aux_launch_mutex_;
  mutable pid_t managed_aux_pid_ = -1;
  std::function<VisionPreprocessCacheStats()> vision_preprocess_stats_fn_;
  std::function<VisionCacheClearResult()> vision_preprocess_clear_fn_;
};

} // namespace omlx::m5::serve
