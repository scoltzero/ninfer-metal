#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define MIV_FFI_NOEXCEPT noexcept
#include <memory>
namespace omlx::m5::serve {
struct ServeConfig;
class MultiModelHost;
class ProviderRegistry;
} // namespace omlx::m5::serve
extern "C" {
#else
#define MIV_FFI_NOEXCEPT
#endif

// Opaque handle wrapping ServeConfig, MultiModelHost, ProviderRegistry,
// PromptPreparationCache, and MivControlPlane.
typedef struct MivGatewayContext MivGatewayContext;

// Opaque handle wrapping an active EngineRouter RequestStream and keeping its
// owning ModelInstance alive for the full lifetime of the stream.
typedef struct MivStreamHandle MivStreamHandle;

// Status codes returned by C bridge functions (0 = success).
enum MivBridgeStatus {
  MIV_BRIDGE_OK = 0,
  MIV_BRIDGE_ERR_INVALID_ARG = 1,
  MIV_BRIDGE_ERR_HTTP_STATUS = 2,
  MIV_BRIDGE_ERR_CANCELLED = 3,
  MIV_BRIDGE_ERR_INTERNAL = 4,
  MIV_BRIDGE_ERR_MODEL_YIELDED = 5,
};

// Borrowed HTTP header view passed from Rust into C++.
typedef struct MivHeaderPair {
  const char *name;
  size_t name_len;
  const char *value;
  size_t value_len;
} MivHeaderPair;

// Owned HTTP header returned from C++ to Rust.
typedef struct MivOwnedHeaderPair {
  char *name;
  size_t name_len;
  char *value;
  size_t value_len;
} MivOwnedHeaderPair;

// Auth check decision returned by miv_bridge_check_auth.
typedef struct MivAuthResult {
  bool allowed;
  int32_t status;
  char *content_type;
  size_t content_type_len;
  char *body;
  size_t body_len;
} MivAuthResult;

// Control-plane HTTP response returned by miv_bridge_handle_control_route.
typedef struct MivControlHttpResponse {
  bool handled;
  int32_t status;
  char *content_type;
  size_t content_type_len;
  char *body;
  size_t body_len;
  MivOwnedHeaderPair *headers;
  size_t headers_count;
} MivControlHttpResponse;

// Static embedded dashboard asset view (zero-copy, static storage duration).
typedef struct MivDashboardAssetView {
  bool found;
  const uint8_t *data;
  size_t data_len;
  const char *content_type;
  bool is_dashboard_index;
  const char *csp_header;
} MivDashboardAssetView;

// Auxiliary Python sidecar upstream endpoint & policy metadata.
typedef struct MivAuxUpstreamResult {
  bool available;
  char *base_url;
  size_t base_url_len;
  char *host;
  size_t host_len;
  int32_t port;
  char *token;
  size_t token_len;
  uint64_t max_audio_upload_mb;
  uint32_t embedding_batch_size;
  bool mcp_expose_tools;
  bool markitdown_enabled;
  bool markitdown_expose_model;
} MivAuxUpstreamResult;

// Structured HTTP error returned when model resolution, prompt preparation, or
// engine submission rejects a request (e.g. 400, 404, 429, 503).
typedef struct MivStructuredErrorOut {
  int32_t http_status;
  char *error_type;
  size_t error_type_len;
  char *error_code;
  size_t error_code_len;
  char *error_param;
  size_t error_param_len;
  char *message;
  size_t message_len;
  bool retry_after_1s;
} MivStructuredErrorOut;

// Prefix checkpoint kind matching omlx::m5::PrefixCheckpointKind.
enum MivCheckpointKind {
  MIV_CKPT_SHARED_PINNED = 0,
  MIV_CKPT_SESSION_ANCHOR = 1,
  MIV_CKPT_PRE_GEN_HISTORY = 2,
  MIV_CKPT_POST_DECODE = 3,
};

typedef struct MivCheckpointTarget {
  uint32_t token_offset;
  uint8_t kind;
  bool pin;
} MivCheckpointTarget;

// FFI vtable for Rust llguidance constrained decoding.
// Ownership note: when passed with non-NULL `ctx` or `destroy` to
// `miv_bridge_submit_chat` or `miv_bridge_submit_tokens`, ownership of `ctx`
// transfers unconditionally to C++ (even if submission fails and returns an
// error), and `destroy(ctx)` will be invoked exactly once when the C++
// `GrammarConstraint` is destroyed.
typedef struct MivGrammarCallbacks {
  void *ctx;
  size_t (*mask_words)(const void *ctx);
  bool (*is_active)(const void *ctx);
  bool (*is_terminated)(const void *ctx);
  void (*fill_lookahead_bitmasks)(
      void *ctx,
      const int32_t *draft_tokens,
      size_t draft_tokens_len,
      uint32_t *out_words,
      size_t out_words_len,
      uint32_t *out_active_rows_bitmask);
  void (*accept_committed)(
      void *ctx,
      const int32_t *committed_tokens,
      size_t committed_tokens_len);
  void (*destroy)(void *ctx);
  // [MODEL:Qwen4-35B-A3B] Stage 5B (WI-D4): Optional non-mutating forced-token
  // fast-forward query (returns number of tokens written to `out_tokens`).
  size_t (*compute_forced_tokens)(
      void *ctx,
      uint32_t *out_tokens,
      size_t max_tokens);
} MivGrammarCallbacks;

// Input parameters for preparing/submitting a chat request through C++
// PromptPreparationCache (L1/L2/L3 + Qwen3.8 GDN checkpoints) and MIV routing.
typedef struct MivChatRequestParams {
  // Requested model ID or alias (may be empty when 1 model is loaded).
  const char *model_id;
  size_t model_id_len;
  // Endpoint path (e.g. "/v1/chat/completions", "/v1/messages", "/v1/responses").
  const char *request_path;
  size_t request_path_len;
  // Optional raw HTTP JSON body (used for sampling defaults, explicit thinking /
  // max_tokens detection, session metadata, and Anthropic message conversion if
  // `messages_json` is NULL).
  const char *raw_body_json;
  size_t raw_body_json_len;
  // Optional normalized OpenAI-format messages JSON array (overrides raw_body_json["messages"]).
  const char *messages_json;
  size_t messages_json_len;
  // Optional OpenAI-format tools JSON array (overrides raw_body_json["tools"]).
  const char *tools_json;
  size_t tools_json_len;
  // Optional chat_template_kwargs JSON object.
  const char *template_kwargs_json;
  size_t template_kwargs_json_len;
  // Optional extra system instructions (e.g. OpenAI Responses `instructions`).
  const char *extra_instructions;
  size_t extra_instructions_len;
  // HTTP request headers (session affinity, thread preemption, X-MIV-Priority).
  const MivHeaderPair *headers;
  size_t headers_count;
  // Optional explicit Anthropic cache_control message indices (max 4).
  const uint32_t *cache_control_msg_indices;
  size_t cache_control_msg_indices_len;
  bool tools_pinned;
  bool system_pinned;
  bool is_anthropic;
  bool merge_mcp_tools;
  // True when a structured JSON Schema / regex constraint or json_object mode is active.
  bool has_structured_constraint;
  // True for unconstrained json_object / non-grammar best-effort JSON hint injection.
  bool best_effort_json;
  const char *schema_hint;
  size_t schema_hint_len;
  // Endpoint default max_new_tokens when omitted (e.g. 2048 chat, 4096 messages, 16384 responses).
  int32_t default_max_tokens;
  // Optional cancellation probe callback invoked during long BPE tokenization.
  bool (*is_cancelled)(const void *cancel_ctx);
  const void *cancel_ctx;
  bool return_logprobs;
  int32_t top_logprobs;
} MivChatRequestParams;

// Output metadata from miv_bridge_prepare_chat_only / miv_bridge_submit_chat /
// miv_bridge_submit_tokens.
typedef struct MivPreparedSubmitOut {
  uint64_t request_id;
  char *resolved_model_id;
  size_t resolved_model_id_len;
  int32_t *prompt_tokens;
  size_t prompt_tokens_len;
  MivCheckpointTarget *checkpoints;
  size_t checkpoints_len;
  uint32_t pregen_history_token_offset;
  int32_t max_new_tokens;
  int32_t clamped_max_tokens; // -1 if not clamped, else clamped value for X-MIV-Clamped-Max-Tokens
  int32_t clamped_top_k;      // -1 if not clamped, else clamped value for X-MIV-Clamped-Top-K
  uint32_t media_stripped_count;
  float effective_temperature;
  float effective_top_p;
  float effective_min_p;
  int32_t effective_top_k;
  uint64_t effective_seed;
  bool explicit_seed;
  bool prompt_opens_think;
  int32_t effective_thinking_budget; // -1 if unlimited / inactive
  uint8_t intent_kind;               // 0=MainInteractive, 1=StructuredClassifier, 2=BoundedAuxiliary
  uint8_t priority;                  // 0=Interactive, 1=Normal, 2=Background
  char *session_id;
  size_t session_id_len;
  uint64_t session_id_hash;
  char *supersede_key;
  size_t supersede_key_len;
} MivPreparedSubmitOut;

// Input parameters for submitting pre-tokenized `prompt_tokens` (e.g. from
// sgl-model-gateway's Rust tokenizer/scheduler or from miv_bridge_prepare_chat_only)
// while still applying M5-Ultra GDN checkpoints, 4-way temperature routing,
// RequestIntent thinking budget synthesis, and same-thread turn preemption.
typedef struct MivTokenSubmitParams {
  const char *model_id;
  size_t model_id_len;
  const char *request_path;
  size_t request_path_len;
  const int32_t *prompt_tokens;
  size_t prompt_tokens_len;

  // Sampling & generation controls.
  int32_t max_new_tokens;     // <= 0 resolves using default_max_tokens / remaining context
  int32_t default_max_tokens; // fallback when max_new_tokens <= 0 (default 2048)
  bool caller_explicit_max_tokens;
  bool temperature_omitted;   // true -> run MIV 4-way temperature routing
  float temperature;
  float top_p;                // <= 0 defaults to 1.0
  float min_p;
  int32_t top_k;              // -1 = unset (auto 64 when T>0 & min_p==0), 0 = unlimited
  bool caller_explicit_top_k;
  uint64_t seed;
  bool explicit_seed;
  float repetition_penalty;   // <= 0 defaults to 1.0
  float presence_penalty;
  float frequency_penalty;
  int32_t repetition_context_size; // <= 0 defaults to 20

  // Optional stop token sequences (flattened CSR: stop_tokens_flat[offsets[i]..offsets[i+1]]).
  const int32_t *stop_tokens_flat;
  const size_t *stop_seq_offsets;
  size_t stop_seqs_count;

  // Optional explicit prompt_lookup ("off"=0, "auto"=1, "on"=2, -1=unset).
  int8_t prompt_lookup_mode;

  // Intent, thinking & session controls.
  bool caller_explicit_thinking;
  bool suppress_thinking;
  int32_t explicit_thinking_budget; // < 0 = unset
  const char *reasoning_effort;
  size_t reasoning_effort_len;
  bool has_tools_or_structured;
  bool best_effort_json;
  bool stream;

  // Optional pre-computed checkpoints (if NULL and `auto_infer_checkpoints` is
  // true, C++ extracts ChatML/Qwen3.8 SharedPinned & PreGenHistory checkpoints
  // directly from `prompt_tokens`).
  const MivCheckpointTarget *checkpoints;
  size_t checkpoints_len;
  bool auto_infer_checkpoints;
  bool pin_prefix;
  bool tools_pinned;
  bool system_pinned;

  // Optional session & preemption overrides (if empty, derived from headers +
  // raw_body_json + prompt_tokens).
  const char *explicit_session_id;
  size_t explicit_session_id_len;
  uint64_t explicit_session_id_hash;
  const char *explicit_supersede_key;
  size_t explicit_supersede_key_len;
  const MivHeaderPair *headers;
  size_t headers_count;
  const char *raw_body_json;
  size_t raw_body_json_len;
  bool return_logprobs;
  int32_t top_logprobs;
} MivTokenSubmitParams;

enum MivStreamEventKind {
  MIV_EVENT_STARTED = 0,
  MIV_EVENT_TOKENS = 1,
  MIV_EVENT_FINISHED = 2,
  MIV_EVENT_ABORTED = 3,
  MIV_EVENT_FAILED = 4,
};

enum MivStreamPollStatus {
  MIV_STREAM_POLL_EVENT = 0,
  MIV_STREAM_POLL_TIMEOUT = 1,
  MIV_STREAM_POLL_CLOSED = 2,
  MIV_STREAM_POLL_ERROR = 3,
};

typedef struct MivRequestStatsOut {
  uint64_t prefix_restored_tokens;
  uint64_t prefix_created_tokens;
  int32_t slot_id;
  uint8_t matched_checkpoint_kind;
  double prefill_tps;
  uint64_t prefill_computed_tokens;
  uint64_t spec_rounds;
  uint64_t ar_steps;
  uint64_t draft_proposed;
  uint64_t draft_accepted;
  uint64_t draft_committed;
  uint64_t async_commits;
  uint64_t packed_verify_rounds;
} MivRequestStatsOut;

typedef struct MivStreamEvent {
  uint64_t request_id;
  uint8_t kind; // MivStreamEventKind
  int32_t *tokens;
  size_t tokens_len;
  // Concatenated UTF-8/raw token bytes from C++ Tokenizer::decode_token_bytes(..., skip_special=true).
  char *decoded_bytes;
  size_t decoded_bytes_len;
  char *finish_reason;
  size_t finish_reason_len;
  char *error;
  size_t error_len;
  bool has_stats;
  MivRequestStatsOut stats;
} MivStreamEvent;

typedef struct MivTokenLogprobEntryView {
  int32_t token_id;
  float logprob;
} MivTokenLogprobEntryView;

typedef struct MivTokenLogprobStepView {
  int32_t token_id;
  float logprob;
  uint32_t top_offset;
  uint32_t top_len;
} MivTokenLogprobStepView;

// Borrowed view passed to zero-latency push callback (`miv_stream_start_push`).
typedef struct MivStreamEventView {
  uint64_t request_id;
  uint8_t kind; // MivStreamEventKind
  const int32_t *tokens;
  size_t tokens_len;
  const char *decoded_bytes;
  size_t decoded_bytes_len;
  const char *finish_reason;
  size_t finish_reason_len;
  const char *error;
  size_t error_len;
  bool has_stats;
  MivRequestStatsOut stats;
  const MivTokenLogprobStepView *logprob_steps;
  size_t logprob_steps_len;
  const MivTokenLogprobEntryView *top_logprobs_flat;
  size_t top_logprobs_flat_len;
} MivStreamEventView;

// ---------------------------------------------------------------------------
// Context Lifecycle & Server Configuration
// ---------------------------------------------------------------------------

void miv_gateway_context_destroy(MivGatewayContext *ctx) MIV_FFI_NOEXCEPT;

void miv_bridge_set_bound_port(MivGatewayContext *ctx, int32_t port) MIV_FFI_NOEXCEPT;
int32_t miv_bridge_get_bound_port(const MivGatewayContext *ctx) MIV_FFI_NOEXCEPT;

int32_t miv_bridge_get_server_config_json(
    const MivGatewayContext *ctx,
    char **out_json,
    size_t *out_len) MIV_FFI_NOEXCEPT;

void miv_bridge_record_client_disconnect(
    MivGatewayContext *ctx,
    const char *route,
    size_t route_len,
    bool is_stream,
    const char *phase,
    size_t phase_len) MIV_FFI_NOEXCEPT;

void miv_bridge_log_http_access(
    const MivGatewayContext *ctx,
    const char *path,
    size_t path_len,
    int32_t status) MIV_FFI_NOEXCEPT;

void miv_bridge_set_responses_store_count(
    MivGatewayContext *ctx,
    uint64_t count) MIV_FFI_NOEXCEPT;

void miv_bridge_stop_managed_aux(
    const MivGatewayContext *ctx) MIV_FFI_NOEXCEPT;

// ---------------------------------------------------------------------------
// Control Plane, Auth, Dashboard & Aux Sidecar FFI
// ---------------------------------------------------------------------------

int32_t miv_bridge_check_auth(
    const MivGatewayContext *ctx,
    const char *method,
    size_t method_len,
    const char *path,
    size_t path_len,
    const MivHeaderPair *headers,
    size_t headers_count,
    const char *remote_addr,
    size_t remote_addr_len,
    MivAuthResult *out_result) MIV_FFI_NOEXCEPT;

void miv_auth_result_free(MivAuthResult *res) MIV_FFI_NOEXCEPT;

int32_t miv_bridge_handle_control_route(
    MivGatewayContext *ctx,
    const char *method,
    size_t method_len,
    const char *path,
    size_t path_len,
    const char *query,
    size_t query_len,
    const MivHeaderPair *headers,
    size_t headers_count,
    const uint8_t *body,
    size_t body_len,
    const char *remote_addr,
    size_t remote_addr_len,
    MivControlHttpResponse *out_response) MIV_FFI_NOEXCEPT;

void miv_control_http_response_free(MivControlHttpResponse *resp) MIV_FFI_NOEXCEPT;

bool miv_bridge_get_dashboard_asset(
    const char *path,
    size_t path_len,
    MivDashboardAssetView *out_asset) MIV_FFI_NOEXCEPT;

int32_t miv_bridge_get_aux_upstream(
    MivGatewayContext *ctx,
    bool spawn_on_demand,
    MivAuxUpstreamResult *out_upstream) MIV_FFI_NOEXCEPT;

void miv_aux_upstream_result_free(MivAuxUpstreamResult *res) MIV_FFI_NOEXCEPT;

int32_t miv_bridge_get_merged_mcp_tools_json(
    const MivGatewayContext *ctx,
    const char *existing_tools_json,
    size_t existing_tools_json_len,
    char **out_json,
    size_t *out_len) MIV_FFI_NOEXCEPT;

bool miv_bridge_is_anthropic_web_search_request(
    const char *raw_body_json,
    size_t raw_body_json_len) MIV_FFI_NOEXCEPT;

// ---------------------------------------------------------------------------
// Model Metadata, Dynamic Sync & In-Memory Tokenizer Helpers
// ---------------------------------------------------------------------------

// Fast 64-bit fingerprint over currently loaded model IDs/aliases so Rust can
// detect `/v1/models/load` & `/v1/models/unload` transitions without JSON allocs.
uint64_t miv_bridge_models_generation(const MivGatewayContext *ctx) MIV_FFI_NOEXCEPT;

// Returns JSON array describing all currently loaded models:
// id, alias, model_dir, tokenizer_path, chat_template_source, max_context,
// max_output_tokens, max_concurrency, template format and thinking controls,
// vocab_size, bos_token, eos_token, eos_token_ids, generation_defaults,
// generation_sampling_defaults, thinking_effort_budgets, thinking capabilities,
// reasoning_parser, tool_parser, capabilities.
int32_t miv_bridge_list_loaded_models_metadata_json(
    MivGatewayContext *ctx,
    char **out_json,
    size_t *out_len) MIV_FFI_NOEXCEPT;

// Resolves a requested model name/alias (including fast_model, fallback file,
// single-model default, and `/v1/messages` claude-* fallback) to a canonical
// loaded model ID and QoS priority.
int32_t miv_bridge_resolve_model(
    const MivGatewayContext *ctx,
    const char *requested_model,
    size_t requested_model_len,
    const char *request_path,
    size_t request_path_len,
    const MivHeaderPair *headers,
    size_t headers_count,
    char **out_resolved_id,
    size_t *out_resolved_id_len,
    uint8_t *out_priority,
    MivStructuredErrorOut *out_error) MIV_FFI_NOEXCEPT;

// Wakes a yielded model (checks host memory headroom and reloads it). Safe to
// call from a blocking worker pool; concurrent calls for the same model coalesce.
int32_t miv_bridge_wake_yielded_model(
    MivGatewayContext *ctx,
    const char *model_id,
    size_t model_id_len,
    MivStructuredErrorOut *out_error) MIV_FFI_NOEXCEPT;

// Renders the loaded model's C++ chat template. Free out_prompt with
// miv_bridge_free_string and out_error with miv_structured_error_out_free.
int32_t miv_bridge_render_chat_template(
    const MivGatewayContext *ctx, const char *model_id, size_t model_id_len,
    const char *messages_json, size_t messages_len,
    const char *tools_json, size_t tools_len,
    const char *extra_kwargs_json, size_t extra_kwargs_len,
    bool add_generation_prompt, char **out_prompt, size_t *out_len,
    MivStructuredErrorOut *out_error) MIV_FFI_NOEXCEPT;

// Encodes UTF-8 text using the loaded C++ Tokenizer (works for both disk models
// and in-memory synthetic test models without a `model_dir`).
int32_t miv_bridge_encode_text(
    const MivGatewayContext *ctx,
    const char *model_id,
    size_t model_id_len,
    const char *text,
    size_t text_len,
    bool parse_added_tokens,
    int32_t **out_tokens,
    size_t *out_tokens_len) MIV_FFI_NOEXCEPT;

// Decodes token IDs to UTF-8 bytes using the loaded C++ Tokenizer.
int32_t miv_bridge_decode_tokens(
    const MivGatewayContext *ctx,
    const char *model_id,
    size_t model_id_len,
    const int32_t *tokens,
    size_t tokens_len,
    bool skip_special_tokens,
    char **out_bytes,
    size_t *out_bytes_len) MIV_FFI_NOEXCEPT;

// Exports the full token vocabulary `{vocab_size, eos_token_ids, tokens: [...]}`
// from the loaded C++ Tokenizer (enabling Rust `llguidance` / `tokenizers` to
// build a ByteTokenizer even for synthetic in-memory models with no disk files).
int32_t miv_bridge_export_model_vocab_json(
    const MivGatewayContext *ctx,
    const char *model_id,
    size_t model_id_len,
    char **out_json,
    size_t *out_len) MIV_FFI_NOEXCEPT;

// ---------------------------------------------------------------------------
// Inference Pre-Submit Hooks, Submission & Streaming FFI
// ---------------------------------------------------------------------------

// Runs MIV chat prompt preparation (PromptPreparationCache L1/L2/L3, GDN
// checkpoints, RequestIntent, 4-way temperature routing, thinking budget, and
// turn supersede_key) WITHOUT submitting to EngineRouter. Ideal for
// `/v1/messages/count_tokens`, `/v1/responses/input_tokens`, or two-phase submit.
int32_t miv_bridge_prepare_chat_only(
    MivGatewayContext *ctx,
    const MivChatRequestParams *params,
    MivPreparedSubmitOut *out_prepared,
    MivStructuredErrorOut *out_error) MIV_FFI_NOEXCEPT;

// Runs full MIV chat prompt preparation + submits directly to EngineRouter with
// optional `MivGrammarCallbacks` and same-thread turn preemption.
int32_t miv_bridge_submit_chat(
    MivGatewayContext *ctx,
    const MivChatRequestParams *params,
    const MivGrammarCallbacks *grammar,
    MivPreparedSubmitOut *out_prepared,
    MivStreamHandle **out_stream,
    MivStructuredErrorOut *out_error) MIV_FFI_NOEXCEPT;

// Submits raw `prompt_tokens` to EngineRouter while applying M5-Ultra GDN
// checkpoint extraction, 4-way temperature routing, RequestIntent thinking
// budget synthesis, `MivGrammarCallbacks`, and same-thread turn preemption.
int32_t miv_bridge_submit_tokens(
    MivGatewayContext *ctx,
    const MivTokenSubmitParams *params,
    const MivGrammarCallbacks *grammar,
    MivPreparedSubmitOut *out_prepared,
    MivStreamHandle **out_stream,
    MivStructuredErrorOut *out_error) MIV_FFI_NOEXCEPT;

// Records an assistant turn's exact generated tokens into PromptPreparationCache
// L3 so subsequent multi-turn requests splice exact tokens without re-BPE drift.
int32_t miv_bridge_record_assistant_turn(
    MivGatewayContext *ctx,
    const char *model_id,
    size_t model_id_len,
    const int32_t *prompt_tokens,
    size_t prompt_tokens_len,
    uint32_t pregen_checkpoint_offset,
    const int32_t *emitted_tokens,
    size_t emitted_tokens_len,
    const char *reasoning_text,
    size_t reasoning_text_len,
    const char *content_text,
    size_t content_text_len,
    const char *tool_calls_json,
    size_t tool_calls_json_len) MIV_FFI_NOEXCEPT;

uint64_t miv_stream_request_id(const MivStreamHandle *stream) MIV_FFI_NOEXCEPT;

// Waits up to `timeout_ms` for the next TokenEvent (`UINT32_MAX` waits
// indefinitely until an event arrives or the stream closes; `0` is non-blocking).
// Returns a `MivStreamPollStatus` code.
int32_t miv_stream_next_event_ms(
    MivStreamHandle *stream,
    uint32_t timeout_ms,
    MivStreamEvent *out_event) MIV_FFI_NOEXCEPT;

// Starts an event-driven C++ push pump that blocks directly on `RequestStream`'s
// condition variable (zero polling delay) and invokes `on_event` for each
// `TokenEvent` until terminal event or `on_event` returns `false`.
// `on_done` (if non-NULL) is called once on exit so Rust can drop channel state.
int32_t miv_stream_start_push(
    MivStreamHandle *stream,
    void *user_ctx,
    bool (*on_event)(void *user_ctx, const MivStreamEventView *event),
    void (*on_done)(void *user_ctx)) MIV_FFI_NOEXCEPT;

// Thread-safe immediate hard abort (safe to call from any thread / tokio Drop
// while another thread is polling or pushing).
void miv_stream_cancel(MivStreamHandle *stream) MIV_FFI_NOEXCEPT;

// Thread-safe graceful soft-stop (used when a stop sequence matches so
// PostDecode KV/GDN prefix and speculative frontier checkpoints are preserved).
bool miv_stream_soft_stop(MivStreamHandle *stream) MIV_FFI_NOEXCEPT;

// Cancels (if still active and not soft-stopped), joins any push pump, and
// releases the stream and its ModelInstance reference.
void miv_stream_destroy(MivStreamHandle *stream) MIV_FFI_NOEXCEPT;

// ---------------------------------------------------------------------------
// Buffer Deallocation Helpers
// ---------------------------------------------------------------------------

void miv_bridge_free_string(char *ptr) MIV_FFI_NOEXCEPT;
void miv_bridge_free_i32_array(int32_t *ptr) MIV_FFI_NOEXCEPT;
void miv_prepared_submit_out_free(MivPreparedSubmitOut *out) MIV_FFI_NOEXCEPT;
void miv_structured_error_out_free(MivStructuredErrorOut *err) MIV_FFI_NOEXCEPT;
void miv_stream_event_free(MivStreamEvent *ev) MIV_FFI_NOEXCEPT;

#ifdef __cplusplus
} // extern "C"

namespace omlx::m5::serve {

// C++ constructor helpers used by ServeHttpServer::Impl to create an FFI context
// directly from in-process C++ objects without re-serializing ServeConfig.
[[nodiscard]] MivGatewayContext *miv_gateway_context_create_cpp(
    ServeConfig config,
    std::shared_ptr<MultiModelHost> host);

[[nodiscard]] MivGatewayContext *miv_gateway_context_create_cpp(
    ServeConfig config,
    std::shared_ptr<MultiModelHost> host,
    ProviderRegistry registry);

} // namespace omlx::m5::serve
#endif
