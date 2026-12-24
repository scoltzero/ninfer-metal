#include "serve/request_intent.h"

#include <algorithm>
#include <cmath>

namespace omlx::m5::serve {
namespace {

constexpr std::string_view kBillingHeaderPrefix = "x-anthropic-billing-header:";
constexpr std::string_view kTotalTokensOpen = "<total_tokens>";
constexpr std::string_view kTotalTokensClose = " tokens left</total_tokens>";
constexpr std::string_view kAutoClassifierMarker =
    "you are a security monitor for autonomous ai coding agents";
constexpr std::size_t kMaxSchemaHintBytes = 2048U;

constexpr bool is_ascii_ws(char c) noexcept {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

constexpr char to_lower_char(char c) noexcept {
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

std::string_view trim_ascii_sv(std::string_view sv) noexcept {
  while (!sv.empty() && is_ascii_ws(sv.front())) {
    sv.remove_prefix(1U);
  }
  while (!sv.empty() && is_ascii_ws(sv.back())) {
    sv.remove_suffix(1U);
  }
  return sv;
}

std::string_view ltrim_ascii_sv(std::string_view sv) noexcept {
  while (!sv.empty() && is_ascii_ws(sv.front())) {
    sv.remove_prefix(1U);
  }
  return sv;
}

bool starts_with_ignore_case_ascii(std::string_view text,
                                   std::string_view prefix) noexcept {
  if (text.size() < prefix.size()) {
    return false;
  }
  for (std::size_t i = 0; i < prefix.size(); ++i) {
    if (to_lower_char(text[i]) != to_lower_char(prefix[i])) {
      return false;
    }
  }
  return true;
}

bool json_value_is_meaningful_scalar(const OrderedJson &val) noexcept {
  if (val.is_null()) {
    return false;
  }
  if (val.is_string()) {
    return !trim_ascii_sv(val.get_ref<const std::string &>()).empty();
  }
  return true;
}

OrderedJson nlohmann_to_ordered(const nlohmann::json &value) {
  if (value.is_object()) {
    OrderedJson out = OrderedJson::object();
    for (const auto &[k, v] : value.items()) {
      out[k] = nlohmann_to_ordered(v);
    }
    return out;
  }
  if (value.is_array()) {
    OrderedJson out = OrderedJson::array();
    for (const auto &el : value) {
      out.push_back(nlohmann_to_ordered(el));
    }
    return out;
  }
  if (value.is_string()) {
    return OrderedJson(value.get<std::string>());
  }
  if (value.is_boolean()) {
    return OrderedJson(value.get<bool>());
  }
  if (value.is_number_integer()) {
    return OrderedJson(value.get<std::int64_t>());
  }
  if (value.is_number_unsigned()) {
    return OrderedJson(value.get<std::uint64_t>());
  }
  if (value.is_number_float()) {
    return OrderedJson(value.get<double>());
  }
  return OrderedJson(nullptr);
}

void append_extracted_message_text(const OrderedJson &msg, std::string &acc) {
  if (!msg.is_object()) {
    return;
  }
  const auto it = msg.find("content");
  if (it == msg.end() || it->is_null()) {
    return;
  }
  if (it->is_string()) {
    const auto &s = it->get_ref<const std::string &>();
    if (!s.empty()) {
      if (!acc.empty()) {
        acc.push_back('\n');
      }
      acc.append(s);
    }
    return;
  }
  if (it->is_array()) {
    for (const auto &blk : *it) {
      if (!blk.is_object()) {
        continue;
      }
      if (blk.contains("text") && blk.at("text").is_string()) {
        const auto &s = blk.at("text").get_ref<const std::string &>();
        if (!s.empty()) {
          if (!acc.empty()) {
            acc.push_back('\n');
          }
          acc.append(s);
        }
      }
    }
  }
}

} // namespace

bool has_explicit_thinking_config(const OrderedJson &body) {
  if (!body.is_object()) {
    return false;
  }

  for (const char *key : {"thinking_budget", "enable_thinking"}) {
    if (const auto it = body.find(key); it != body.end() && !it->is_null()) {
      return true;
    }
  }

  if (const auto re_it = body.find("reasoning_effort");
      re_it != body.end() && json_value_is_meaningful_scalar(*re_it)) {
    return true;
  }

  if (const auto th_it = body.find("thinking");
      th_it != body.end() && !th_it->is_null()) {
    if (!th_it->is_object()) {
      return true;
    }
    for (const char *sub : {"type", "budget_tokens", "max_tokens", "effort"}) {
      if (const auto sit = th_it->find(sub);
          sit != th_it->end() && json_value_is_meaningful_scalar(*sit)) {
        return true;
      }
    }
  }

  if (const auto r_it = body.find("reasoning");
      r_it != body.end() && !r_it->is_null()) {
    if (!r_it->is_object()) {
      return true;
    }
    for (const char *sub : {"effort", "budget_tokens", "type", "max_tokens"}) {
      if (const auto sit = r_it->find(sub);
          sit != r_it->end() && json_value_is_meaningful_scalar(*sit)) {
        return true;
      }
    }
  }

  if (const auto oc_it = body.find("output_config");
      oc_it != body.end() && oc_it->is_object()) {
    if (const auto eff_it = oc_it->find("effort");
        eff_it != oc_it->end() && json_value_is_meaningful_scalar(*eff_it)) {
      return true;
    }
  }

  if (const auto kw_it = body.find("chat_template_kwargs");
      kw_it != body.end() && kw_it->is_object()) {
    for (const char *sub :
         {"enable_thinking", "thinking_budget", "reasoning_effort"}) {
      if (const auto sit = kw_it->find(sub);
          sit != kw_it->end() && json_value_is_meaningful_scalar(*sit)) {
        return true;
      }
    }
  }

  return false;
}

bool has_explicit_max_tokens_config(const OrderedJson &body) {
  if (!body.is_object()) {
    return false;
  }
  for (const char *key :
       {"max_tokens", "max_completion_tokens", "max_output_tokens"}) {
    if (const auto it = body.find(key); it != body.end() && !it->is_null()) {
      return true;
    }
  }
  return false;
}

void apply_generation_defaults_ordered(OrderedJson &body,
                                       const nlohmann::json &defaults,
                                       const ChatTemplate *chat_template) {
  if (defaults.is_object()) {
    for (const auto &[name, value] : defaults.items()) {
      if (is_temperature_route_key(name)) {
        continue;
      }
      if (name == "max_tokens" &&
          ((body.contains("max_completion_tokens") &&
            !body.at("max_completion_tokens").is_null()) ||
           (body.contains("max_output_tokens") &&
            !body.at("max_output_tokens").is_null()))) {
        continue;
      }
      if (!body.contains(name) || body.at(name).is_null()) {
        body[name] = nlohmann_to_ordered(value);
      } else if (name == "chat_template_kwargs" && body.at(name).is_object() &&
                 value.is_object()) {
        for (const auto &[key, fallback] : value.items()) {
          if (!body.at(name).contains(key)) {
            body[name][key] = nlohmann_to_ordered(fallback);
          }
        }
      }
    }
  }
  if (chat_template != nullptr &&
      (!body.contains("temperature") || body.at("temperature").is_null())) {
    const auto &model_defaults =
        chat_template->metadata().generation_sampling_defaults;
    if (model_defaults.is_object() && !model_defaults.empty()) {
      const bool caller_has_positive_min_p =
          body.contains("min_p") && body.at("min_p").is_number() &&
          body.at("min_p").get<double>() > 0.0;
      for (const auto &[name, value] : model_defaults.items()) {
        if (name == "top_k" && caller_has_positive_min_p) {
          continue;
        }
        if (!body.contains(name) || body.at(name).is_null()) {
          body[name] = nlohmann_to_ordered(value);
        }
      }
    }
  }
}

bool is_temperature_route_key(std::string_view key) noexcept {
  return key == kTempPhaseThinkingKey || key == kTempPhaseAnswerKey ||
         key == kTempPhaseToolCallKey || key == kTempRouteThinkingToolsKey ||
         key == kTempRouteThinkingChatKey ||
         key == kTempRouteDirectToolsKey || key == kTempRouteDirectChatKey;
}

namespace {

[[nodiscard]] std::optional<float>
try_read_route_temperature_value(const nlohmann::json &generation_defaults,
                                 std::string_view key) noexcept {
  if (!generation_defaults.is_object()) {
    return std::nullopt;
  }
  const auto it = generation_defaults.find(std::string(key));
  if (it == generation_defaults.end() || !it->is_number()) {
    return std::nullopt;
  }
  const double v = it->get<double>();
  if (!std::isfinite(v) || v < 0.0) {
    return std::nullopt;
  }
  return static_cast<float>(v);
}

[[nodiscard]] bool has_any_temperature_route_override(
    const nlohmann::json &generation_defaults) noexcept {
  if (!generation_defaults.is_object()) {
    return false;
  }
  for (const std::string_view key :
       {kTempPhaseThinkingKey, kTempPhaseAnswerKey, kTempPhaseToolCallKey,
        kTempRouteThinkingToolsKey, kTempRouteThinkingChatKey,
        kTempRouteDirectToolsKey, kTempRouteDirectChatKey}) {
    if (try_read_route_temperature_value(generation_defaults, key)
            .has_value()) {
      return true;
    }
  }
  return false;
}

} // namespace

bool is_omitted_thinking_temperature_candidate(
    const OrderedJson &raw_body, const nlohmann::json &generation_defaults,
    const ChatTemplate *chat_template) noexcept {
  if (!raw_body.is_object()) {
    return false;
  }
  if (const auto it = raw_body.find("temperature");
      it != raw_body.end() && !it->is_null()) {
    return false;
  }
  if (generation_defaults.is_object()) {
    if (const auto it = generation_defaults.find("temperature");
        it != generation_defaults.end() && !it->is_null()) {
      return false;
    }
    if (has_any_temperature_route_override(generation_defaults)) {
      return true;
    }
  }
  if (chat_template == nullptr) {
    return false;
  }
  const auto &meta = chat_template->metadata();
  const auto &model_defaults = meta.generation_sampling_defaults;
  if (model_defaults.is_object()) {
    if (const auto temp_it = model_defaults.find("temperature");
        temp_it != model_defaults.end() && temp_it->is_number()) {
      const double model_temp = temp_it->get<double>();
      return std::isfinite(model_temp) && model_temp > 0.0;
    }
  }
  return meta.thinking.supported;
}

void apply_routed_temperature_if_omitted(
    SamplingSpec &sampling, bool omitted_temp_candidate,
    const nlohmann::json &generation_defaults,
    const RequestIntentProfile &intent, bool has_tools_or_structured,
    bool prompt_opens_think,
    const std::optional<ThinkingBudget> &thinking_budget,
    bool caller_explicit_top_k) noexcept {
  (void)has_tools_or_structured;
  if (!omitted_temp_candidate) {
    return;
  }
  const bool thinking_active =
      !intent.suppress_thinking &&
      !(thinking_budget.has_value() && thinking_budget->budget <= 0) &&
      (prompt_opens_think ||
       (thinking_budget.has_value() && thinking_budget->budget > 0));

  const float t_think =
      try_read_route_temperature_value(generation_defaults,
                                       kTempPhaseThinkingKey)
          .value_or(
              try_read_route_temperature_value(generation_defaults,
                                               kTempRouteThinkingChatKey)
                  .value_or(try_read_route_temperature_value(
                                generation_defaults, kTempRouteThinkingToolsKey)
                                .value_or(kDefaultTempPhaseThinking)));
  const float t_answer =
      try_read_route_temperature_value(generation_defaults, kTempPhaseAnswerKey)
          .value_or(
              try_read_route_temperature_value(generation_defaults,
                                               kTempRouteDirectChatKey)
                  .value_or(try_read_route_temperature_value(
                                generation_defaults, kTempRouteThinkingToolsKey)
                                .value_or(kDefaultTempPhaseAnswer)));
  const float t_tool =
      try_read_route_temperature_value(generation_defaults,
                                       kTempPhaseToolCallKey)
          .value_or(try_read_route_temperature_value(generation_defaults,
                                                     kTempRouteDirectToolsKey)
                        .value_or(kDefaultTempPhaseToolCall));

  sampling.phase_temp_enabled = true;
  sampling.temp_phase_thinking = t_think;
  sampling.temp_phase_answer = t_answer;
  sampling.temp_phase_tool_call = t_tool;
  sampling.start_in_thinking = thinking_active;

  if (!thinking_active &&
      (intent.suppress_thinking ||
       intent.kind == RequestIntentKind::StructuredClassifier ||
       intent.kind == RequestIntentKind::BoundedAuxiliary)) {
    sampling.temperature = t_tool;
  } else if (thinking_active) {
    sampling.temperature = t_think;
  } else {
    sampling.temperature = t_answer;
  }

  const bool any_positive_temp =
      sampling.temperature > 0.0F ||
      (sampling.phase_temp_enabled &&
       (t_think > 0.0F || t_answer > 0.0F || t_tool > 0.0F));
  if (!any_positive_temp) {
    if (!sampling.explicit_seed) {
      sampling.seed = 0ULL;
      sampling.auto_generated_seed = false;
    }
    if (!caller_explicit_top_k) {
      sampling.top_k = 0;
    }
  } else if (!caller_explicit_top_k && sampling.top_k == 0 &&
             sampling.min_p <= 0.0F) {
    sampling.top_k = 64;
  }
}

void apply_default_thinking_temperature_if_active(
    SamplingSpec &sampling, bool omitted_temp_candidate,
    const RequestIntentProfile &intent, bool prompt_opens_think,
    const std::optional<ThinkingBudget> &thinking_budget) noexcept {
  apply_routed_temperature_if_omitted(
      sampling, omitted_temp_candidate, nlohmann::json::object(), intent,
      /*has_tools_or_structured=*/false, prompt_opens_think, thinking_budget,
      /*caller_explicit_top_k=*/true);
}

ThinkingCapabilities
resolve_model_thinking_capabilities(const ChatTemplate *chat_template,
                                    const Tokenizer *tokenizer) {
  ThinkingCapabilities caps;
  std::string_view open_tag = "<think>";
  std::string_view close_tag = "</think>";
  if (chat_template != nullptr) {
    caps = chat_template->metadata().thinking;
    if (!chat_template->metadata().think_open_tag.empty()) {
      open_tag = chat_template->metadata().think_open_tag;
    }
    if (!chat_template->metadata().think_close_tag.empty()) {
      close_tag = chat_template->metadata().think_close_tag;
    }
  }
  if (!caps.supports_thinking_budget && tokenizer != nullptr) {
    auto has_tag = [&](std::string_view tag) {
      if (tokenizer->lookup_token_id(tag).has_value()) {
        return true;
      }
      EncodeOptions enc;
      enc.parse_added_tokens = true;
      return !tokenizer->encode(tag, enc).empty();
    };
    caps.supports_thinking_budget =
        (has_tag(open_tag) && has_tag(close_tag)) ||
        (tokenizer->lookup_token_id("<think>").has_value() &&
         tokenizer->lookup_token_id("</think>").has_value());
  }
  if (caps.mode == ThinkingControlMode::None) {
    if (caps.reasoning_effort.supported) {
      caps.mode = ThinkingControlMode::TemplateNative;
    } else if (caps.supports_thinking_budget && caps.supported) {
      caps.mode = ThinkingControlMode::BudgetSynthesized;
      caps.reasoning_effort.supported = true;
      caps.reasoning_effort.levels = {"low", "medium", "high", "xhigh"};
      caps.reasoning_effort.default_level = "xhigh";
    }
  }
  return caps;
}

bool is_ascii_whitespace_only(std::string_view text) noexcept {
  return trim_ascii_sv(text).empty();
}

bool is_billing_header_system_block(std::string_view text) noexcept {
  return starts_with_ignore_case_ascii(ltrim_ascii_sv(text),
                                       kBillingHeaderPrefix);
}

std::string strip_leading_billing_header_line(std::string_view text) {
  const std::string_view trimmed = ltrim_ascii_sv(text);
  if (!starts_with_ignore_case_ascii(trimmed, kBillingHeaderPrefix)) {
    return std::string(text);
  }
  const std::size_t nl = trimmed.find('\n');
  if (nl == std::string_view::npos) {
    return {};
  }
  return std::string(trimmed.substr(nl + 1U));
}

std::string strip_client_budget_markers(std::string_view text) {
  if (text.find(kTotalTokensOpen) == std::string_view::npos) {
    return std::string(text);
  }
  std::string out;
  out.reserve(text.size());
  std::size_t cursor = 0U;
  while (cursor < text.size()) {
    const std::size_t tag_pos = text.find(kTotalTokensOpen, cursor);
    if (tag_pos == std::string_view::npos) {
      out.append(text.substr(cursor));
      break;
    }
    const std::size_t digits_start = tag_pos + kTotalTokensOpen.size();
    std::size_t p = digits_start;
    while (p < text.size() && text[p] >= '0' && text[p] <= '9') {
      ++p;
    }
    if (p > digits_start &&
        text.substr(p).starts_with(kTotalTokensClose)) {
      std::size_t match_start = tag_pos;
      if (match_start > cursor && text[match_start - 1U] == '\n') {
        --match_start;
      }
      if (match_start > cursor && text[match_start - 1U] == '\n') {
        --match_start;
      }
      out.append(text.substr(cursor, match_start - cursor));
      cursor = p + kTotalTokensClose.size();
    } else {
      out.append(text.substr(cursor, digits_start - cursor));
      cursor = digits_start;
    }
  }
  return out;
}

bool contains_auto_mode_classifier_marker(std::string_view system_text) {
  if (system_text.size() < kAutoClassifierMarker.size()) {
    return false;
  }
  std::string normalized;
  normalized.reserve(system_text.size());
  bool prev_space = false;
  for (const char c : system_text) {
    if (is_ascii_ws(c)) {
      if (!prev_space && !normalized.empty()) {
        normalized.push_back(' ');
        prev_space = true;
      }
    } else {
      normalized.push_back(to_lower_char(c));
      prev_space = false;
    }
  }
  return normalized.find(kAutoClassifierMarker) != std::string::npos;
}

RequestIntentProfile classify_request_intent_prerender(
    bool caller_explicit_thinking, bool best_effort_json, bool stream,
    bool tools_empty, const OrderedJson &normalized_messages,
    std::string_view extra_instructions) {
  RequestIntentProfile profile;
  if (caller_explicit_thinking) {
    if (best_effort_json) {
      profile.synthesized_thinking_budget = -2;
    }
    return profile;
  }

  bool auto_classifier = false;
  if (!stream && tools_empty) {
    std::string sys_acc;
    if (!extra_instructions.empty()) {
      sys_acc.assign(extra_instructions);
    }
    if (normalized_messages.is_array()) {
      for (const auto &msg : normalized_messages) {
        if (!msg.is_object()) {
          continue;
        }
        const std::string role = msg.value("role", "");
        if (role == "system" || role == "developer") {
          append_extracted_message_text(msg, sys_acc);
        } else {
          break;
        }
      }
    }
    if (!sys_acc.empty() && contains_auto_mode_classifier_marker(sys_acc)) {
      auto_classifier = true;
    }
  }

  if (best_effort_json || auto_classifier) {
    profile.kind = RequestIntentKind::StructuredClassifier;
    profile.suppress_thinking = true;
    profile.auto_mode_classifier = auto_classifier;
  }
  return profile;
}

void apply_intent_thinking_suppression(const RequestIntentProfile &intent,
                                       const ThinkingCapabilities &caps,
                                       OrderedJson &extra_kwargs) {
  if (!intent.suppress_thinking || !extra_kwargs.is_object()) {
    return;
  }
  extra_kwargs["enable_thinking"] = false;
  if (caps.mode == ThinkingControlMode::TemplateNative &&
      caps.reasoning_effort.supported) {
    const auto &levels = caps.reasoning_effort.levels;
    if (std::find(levels.begin(), levels.end(), "none") != levels.end()) {
      extra_kwargs["reasoning_effort"] = "none";
      return;
    }
    if (std::find(levels.begin(), levels.end(), "off") != levels.end()) {
      extra_kwargs["reasoning_effort"] = "off";
      return;
    }
  }
  extra_kwargs.erase("reasoning_effort");
}

std::int32_t compute_bounded_auxiliary_thinking_budget(
    std::int32_t max_new_tokens, bool clamped,
    std::optional<std::int32_t> existing_budget) noexcept {
  std::int32_t budget = 0;
  if (max_new_tokens >= 256) {
    budget = std::max<std::int32_t>(
        0, std::min<std::int32_t>(max_new_tokens / 3, max_new_tokens - 256));
  } else if (clamped) {
    budget = std::max<std::int32_t>(
        0, std::min<std::int32_t>(max_new_tokens / 3, max_new_tokens / 2));
  }
  if (existing_budget.has_value()) {
    budget = std::max<std::int32_t>(0, std::min(*existing_budget, budget));
  }
  return budget;
}

void finalize_request_intent_postrender(
    RequestIntentProfile &intent, bool caller_explicit_thinking,
    bool caller_explicit_max_tokens, bool prompt_opens_think,
    std::int32_t max_new_tokens, bool clamped, bool explicit_seed,
    std::optional<std::int32_t> existing_budget) noexcept {
  if (intent.synthesized_thinking_budget.has_value() &&
      *intent.synthesized_thinking_budget == -2) {
    intent.synthesized_thinking_budget.reset();
    if (!intent.suppress_thinking) {
      std::int32_t struct_cap =
          max_new_tokens > 256
              ? std::max<std::int32_t>(
                    256, std::min<std::int32_t>(max_new_tokens / 2, 4096))
              : std::max<std::int32_t>(0, max_new_tokens / 2);
      if (existing_budget.has_value() && *existing_budget >= 0) {
        struct_cap = std::min(*existing_budget, struct_cap);
      }
      intent.synthesized_thinking_budget = struct_cap;
    }
    return;
  }
  if (intent.kind == RequestIntentKind::StructuredClassifier ||
      caller_explicit_thinking || !prompt_opens_think) {
    return;
  }
  const bool bounded_explicit = caller_explicit_max_tokens &&
                                max_new_tokens >= 256 &&
                                max_new_tokens <= 4096 && !explicit_seed;
  if (clamped || bounded_explicit) {
    intent.kind = RequestIntentKind::BoundedAuxiliary;
    intent.synthesized_thinking_budget =
        compute_bounded_auxiliary_thinking_budget(max_new_tokens, clamped,
                                                  existing_budget);
  }
}

void append_best_effort_json_hint(OrderedJson &messages, bool best_effort_json,
                                  std::string_view schema_hint) {
  if (!best_effort_json || !messages.is_array() || messages.empty()) {
    return;
  }
  const std::string_view capped =
      schema_hint.substr(0, std::min(schema_hint.size(), kMaxSchemaHintBytes));
  std::string hint = "\n\nRespond with a valid JSON object only.";
  if (!capped.empty()) {
    hint += " Match this JSON schema: ";
    hint.append(capped);
  }
  for (std::size_t i = messages.size(); i-- > 0U;) {
    auto &msg = messages[i];
    if (!msg.is_object() || msg.value("role", "") != "user") {
      continue;
    }
    if (!msg.contains("content") || msg.at("content").is_null()) {
      msg["content"] = hint;
    } else if (msg.at("content").is_string()) {
      msg["content"] = msg.at("content").get<std::string>() + hint;
    } else if (msg.at("content").is_array()) {
      msg["content"].push_back(OrderedJson{{"type", "text"}, {"text", hint}});
    }
    return;
  }
}

ClientSessionIdentity resolve_client_session_identity(
    const HeaderValueLookupFn &get_header, const OrderedJson &body,
    std::uint64_t first_non_system_msg_fp, RequestIntentKind intent_kind) {
  ClientSessionIdentity out;

  auto lookup = [&](std::string_view key) -> std::string {
    if (!get_header) {
      return {};
    }
    const std::string raw = get_header(key);
    const std::string_view trimmed = trim_ascii_sv(raw);
    return std::string(trimmed);
  };

  if (!lookup("x-codex-guardian").empty()) {
    out.background_auxiliary = true;
  } else {
    const std::string subagent = lookup("x-openai-subagent");
    if (!subagent.empty()) {
      std::string lowered;
      lowered.reserve(subagent.size());
      for (const char c : subagent) {
        lowered.push_back(to_lower_char(c));
      }
      if (lowered == "compact" || lowered == "memory_consolidation" ||
          lowered == "guardian") {
        out.background_auxiliary = true;
      }
    }
  }

  std::string codex_thread_id;
  if (const std::string meta_hdr = lookup("x-codex-turn-metadata");
      !meta_hdr.empty()) {
    const nlohmann::json parsed =
        nlohmann::json::parse(meta_hdr, nullptr, /*allow_exceptions=*/false);
    if (parsed.is_object()) {
      if (const auto it = parsed.find("threadId");
          it != parsed.end() && it->is_string()) {
        codex_thread_id =
            std::string(trim_ascii_sv(it->get_ref<const std::string &>()));
      } else if (const auto it2 = parsed.find("thread_id");
                 it2 != parsed.end() && it2->is_string()) {
        codex_thread_id =
            std::string(trim_ascii_sv(it2->get_ref<const std::string &>()));
      }
    }
  }

  std::string prompt_cache_key;
  if (body.is_object() && body.contains("prompt_cache_key") &&
      body.at("prompt_cache_key").is_string()) {
    prompt_cache_key = std::string(
        trim_ascii_sv(body.at("prompt_cache_key").get_ref<const std::string &>()));
  }

  std::string header_thread_id;
  for (std::string_view hname :
       {"session_id", "X-Session-Id", "conversation_id", "X-Conversation-Id"}) {
    header_thread_id = lookup(hname);
    if (!header_thread_id.empty()) {
      break;
    }
  }

  // Session affinity keeps prompt_cache_key priority when explicitly supplied,
  // while falling back cleanly to Codex/OpenAI thread & session headers.
  if (!prompt_cache_key.empty()) {
    out.explicit_session_id = prompt_cache_key;
  } else if (!codex_thread_id.empty()) {
    out.explicit_session_id = codex_thread_id;
  } else if (!header_thread_id.empty()) {
    out.explicit_session_id = header_thread_id;
  }

  // Most specific per-thread UUID wins for turn preemption.
  if (!codex_thread_id.empty()) {
    out.explicit_thread_id = std::move(codex_thread_id);
  } else if (!prompt_cache_key.empty()) {
    out.explicit_thread_id = std::move(prompt_cache_key);
  } else if (!header_thread_id.empty()) {
    out.explicit_thread_id = std::move(header_thread_id);
  }

  if (!out.explicit_session_id.empty()) {
    return out;
  }

  std::string anth_sid = lookup("anthropic-session-id");
  if (anth_sid.empty()) {
    anth_sid = lookup("x-claude-code-session-id");
  }
  if (!anth_sid.empty()) {
    out.explicit_session_id = anth_sid;
    if (intent_kind == RequestIntentKind::MainInteractive &&
        first_non_system_msg_fp != 0ULL) {
      out.explicit_thread_id =
          "anth:" + anth_sid + ":" + std::to_string(first_non_system_msg_fp);
    }
    return out;
  }

  if (body.is_object() && body.contains("metadata") &&
      body.at("metadata").is_object()) {
    const auto &md = body.at("metadata");
    if (md.contains("user_id") && md.at("user_id").is_string()) {
      const std::string uid(
          trim_ascii_sv(md.at("user_id").get_ref<const std::string &>()));
      if (!uid.empty()) {
        if (intent_kind != RequestIntentKind::MainInteractive) {
          out.explicit_session_id = uid;
        } else {
          const std::string scoped =
              uid + ":" + std::to_string(first_non_system_msg_fp);
          out.explicit_session_id = scoped;
          if (first_non_system_msg_fp != 0ULL) {
            out.explicit_thread_id = "uid:" + scoped;
          }
        }
        return out;
      }
    }
  }

  return out;
}

std::string build_turn_supersede_key(
    std::string_view explicit_thread_id, const RequestIntentProfile &intent,
    bool background_auxiliary, bool caller_explicit_max_tokens,
    std::int32_t max_new_tokens) {
  if (explicit_thread_id.empty() || background_auxiliary ||
      intent.kind == RequestIntentKind::StructuredClassifier ||
      intent.auto_mode_classifier) {
    return {};
  }
  // Small explicit max_tokens helper requests (e.g. title/summary generators)
  // may run concurrently alongside an active interactive turn.
  if (caller_explicit_max_tokens && max_new_tokens > 0 &&
      max_new_tokens <= 4096 &&
      intent.kind == RequestIntentKind::BoundedAuxiliary) {
    return {};
  }
  std::string key;
  key.reserve(7U + explicit_thread_id.size());
  key.append("thread:");
  key.append(explicit_thread_id);
  return key;
}

} // namespace omlx::m5::serve
