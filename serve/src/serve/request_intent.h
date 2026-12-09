#pragma once

#include "omlx_m5/types.h"
#include "serve/chat_template.h"
#include "serve/tokenizer.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

namespace omlx::m5::serve {

enum class RequestIntentKind : std::uint8_t {
  MainInteractive = 0,
  StructuredClassifier = 1,
  BoundedAuxiliary = 2,
};

[[nodiscard]] constexpr omlx::m5::SessionStreamRole
to_session_stream_role(RequestIntentKind kind) noexcept {
  switch (kind) {
  case RequestIntentKind::MainInteractive:
    return omlx::m5::SessionStreamRole::MainInteractive;
  case RequestIntentKind::StructuredClassifier:
    return omlx::m5::SessionStreamRole::StructuredClassifier;
  case RequestIntentKind::BoundedAuxiliary:
    return omlx::m5::SessionStreamRole::BoundedAuxiliary;
  }
  return omlx::m5::SessionStreamRole::MainInteractive;
}

[[nodiscard]] constexpr const char *
request_intent_kind_to_string(RequestIntentKind kind) noexcept {
  switch (kind) {
  case RequestIntentKind::MainInteractive:
    return "main_interactive";
  case RequestIntentKind::StructuredClassifier:
    return "structured_classifier";
  case RequestIntentKind::BoundedAuxiliary:
    return "bounded_auxiliary";
  }
  return "main_interactive";
}

struct RequestIntentProfile {
  RequestIntentKind kind = RequestIntentKind::MainInteractive;
  bool suppress_thinking = false;
  std::optional<std::int32_t> synthesized_thinking_budget;
  bool auto_mode_classifier = false;
};

// Returns true only when the caller explicitly requested thinking/reasoning
// controls, ignoring empty wrapper objects like {"thinking": {}},
// {"reasoning": {}}, or {"reasoning": {"summary": "auto"}}.
[[nodiscard]] bool has_explicit_thinking_config(const OrderedJson &body);

// Returns true when max_tokens / max_completion_tokens / max_output_tokens is
// explicitly present and non-null on the raw request body.
[[nodiscard]] bool has_explicit_max_tokens_config(const OrderedJson &body);

// Applies per-model generation_defaults and chat_template sampling defaults
// consistently across /v1/chat/completions, /v1/messages, and /v1/responses.
void apply_generation_defaults_ordered(
    OrderedJson &body, const nlohmann::json &defaults,
    const ChatTemplate *chat_template = nullptr);

inline constexpr float kDefaultTempPhaseThinking = 0.65F;
inline constexpr float kDefaultTempPhaseAnswer = 0.4F;
inline constexpr float kDefaultTempPhaseToolCall = 0.2F;

inline constexpr float kDefaultTempThinkingTools = 0.4F;
inline constexpr float kDefaultTempThinkingChat = 0.6F;
inline constexpr float kDefaultTempDirectTools = 0.2F;
inline constexpr float kDefaultTempDirectChat = 0.7F;
inline constexpr float kDefaultThinkingTemperature = kDefaultTempPhaseThinking;

inline constexpr std::string_view kTempPhaseThinkingKey = "temp_phase_thinking";
inline constexpr std::string_view kTempPhaseAnswerKey = "temp_phase_answer";
inline constexpr std::string_view kTempPhaseToolCallKey =
    "temp_phase_tool_call";

inline constexpr std::string_view kTempRouteThinkingToolsKey =
    "temp_route_thinking_tools";
inline constexpr std::string_view kTempRouteThinkingChatKey =
    "temp_route_thinking_chat";
inline constexpr std::string_view kTempRouteDirectToolsKey =
    "temp_route_direct_tools";
inline constexpr std::string_view kTempRouteDirectChatKey =
    "temp_route_direct_chat";

[[nodiscard]] bool is_temperature_route_key(std::string_view key) noexcept;

// Returns true before apply_generation_defaults_ordered() mutates `raw_body`
// when the client omitted `temperature`, server `generation_defaults` did not
// pin a legacy scalar `temperature`, and either `temp_phase_*` / `temp_route_*`
// is configured or the model's `generation_config.json` enables
// positive-temperature sampling.
[[nodiscard]] bool is_omitted_thinking_temperature_candidate(
    const OrderedJson &raw_body, const nlohmann::json &generation_defaults,
    const ChatTemplate *chat_template) noexcept;

// Applies 3-state Dynamic Phase Temperature Routing post-render when the caller
// omitted `temperature`:
// - <think>...</think>   -> temp_phase_thinking  (default 0.65)
// - Answer (outside)     -> temp_phase_answer    (default 0.4)
// - <tool_call>...</...> -> temp_phase_tool_call (default 0.2)
void apply_routed_temperature_if_omitted(
    SamplingSpec &sampling, bool omitted_temp_candidate,
    const nlohmann::json &generation_defaults,
    const RequestIntentProfile &intent, bool has_tools_or_structured,
    bool prompt_opens_think,
    const std::optional<ThinkingBudget> &thinking_budget,
    bool caller_explicit_top_k = false) noexcept;

void apply_default_thinking_temperature_if_active(
    SamplingSpec &sampling, bool omitted_temp_candidate,
    const RequestIntentProfile &intent, bool prompt_opens_think,
    const std::optional<ThinkingBudget> &thinking_budget) noexcept;

// Resolves full ThinkingCapabilities including tokenizer <think>/</think>
// support and BudgetSynthesized fallback mode.
[[nodiscard]] ThinkingCapabilities
resolve_model_thinking_capabilities(const ChatTemplate *chat_template,
                                    const Tokenizer *tokenizer);

// Volatile client noise helpers for Claude Code / Anthropic / OpenAI system text.
[[nodiscard]] bool is_ascii_whitespace_only(std::string_view text) noexcept;
[[nodiscard]] bool is_billing_header_system_block(std::string_view text) noexcept;
[[nodiscard]] std::string strip_leading_billing_header_line(std::string_view text);
[[nodiscard]] std::string strip_client_budget_markers(std::string_view text);

// Case-insensitive check for Claude Code auto-mode safety classifier system prompt.
[[nodiscard]] bool
contains_auto_mode_classifier_marker(std::string_view system_text);

// Pre-render classification: detects StructuredClassifier (best-effort JSON or
// Claude Code auto-mode safety classifier) when !caller_explicit_thinking.
[[nodiscard]] RequestIntentProfile classify_request_intent_prerender(
    bool caller_explicit_thinking, bool best_effort_json, bool stream,
    bool tools_empty, const OrderedJson &normalized_messages,
    std::string_view extra_instructions = {});

// Applies StructuredClassifier thinking suppression to template kwargs.
void apply_intent_thinking_suppression(const RequestIntentProfile &intent,
                                       const ThinkingCapabilities &caps,
                                       OrderedJson &extra_kwargs);

// Computes the BoundedAuxiliary thinking budget according to exact reserve rules.
[[nodiscard]] std::int32_t compute_bounded_auxiliary_thinking_budget(
    std::int32_t max_new_tokens, bool clamped,
    std::optional<std::int32_t> existing_budget = std::nullopt) noexcept;

// Post-render classification: upgrades MainInteractive -> BoundedAuxiliary when
// !caller_explicit_thinking && prompt_opens_think && (clamped ||
// (caller_explicit_max_tokens && 256 <= max_new_tokens <= 4096 && !explicit_seed)).
void finalize_request_intent_postrender(
    RequestIntentProfile &intent, bool caller_explicit_thinking,
    bool caller_explicit_max_tokens, bool prompt_opens_think,
    std::int32_t max_new_tokens, bool clamped, bool explicit_seed,
    std::optional<std::int32_t> existing_budget = std::nullopt) noexcept;

// Appends best-effort JSON hint (with 2048-byte capped schema hint) to the
// trailing user message, supporting null, string, and array content formats.
void append_best_effort_json_hint(OrderedJson &messages, bool best_effort_json,
                                  std::string_view schema_hint);

struct ClientSessionIdentity {
  // Explicit session affinity string passed to PromptPreparationCache (e.g.
  // threadId, prompt_cache_key, session_id, X-Session-Id, anthropic-session-id,
  // or metadata.user_id[:fp]).
  std::string explicit_session_id;
  // Raw explicit per-thread ID (only set for dedicated per-thread identifiers
  // such as x-codex-turn-metadata.threadId, prompt_cache_key, session_id,
  // X-Session-Id, conversation_id, X-Conversation-Id).
  std::string explicit_thread_id;
  // True when request headers mark a background auxiliary/compaction/guardian
  // request that runs concurrently alongside the thread's interactive turn.
  bool background_auxiliary = false;
};

using HeaderValueLookupFn = std::function<std::string(std::string_view)>;

// Unified harness-agnostic session & thread identity extractor shared across
// /v1/responses, /v1/chat/completions, and /v1/messages.
[[nodiscard]] ClientSessionIdentity resolve_client_session_identity(
    const HeaderValueLookupFn &get_header, const OrderedJson &body,
    std::uint64_t first_non_system_msg_fp, RequestIntentKind intent_kind);

// Computes the EngineRouter turn-supersede key when a sequential interactive
// thread starts a new turn; returns empty string for background classifiers,
// compactions, bounded small-token helpers, or requests without an explicit
// per-thread identifier.
[[nodiscard]] std::string build_turn_supersede_key(
    std::string_view explicit_thread_id, const RequestIntentProfile &intent,
    bool background_auxiliary, bool caller_explicit_max_tokens,
    std::int32_t max_new_tokens);

} // namespace omlx::m5::serve
