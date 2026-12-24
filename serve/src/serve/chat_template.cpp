#include "serve/chat_template.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <optional>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace omlx::m5::serve {
namespace {

using Json = nlohmann::json;

std::optional<std::string> read_optional_file(const std::filesystem::path &p) {
  std::ifstream input(p, std::ios::in | std::ios::binary);
  if (!input.is_open()) {
    return std::nullopt;
  }
  std::ostringstream out;
  out << input.rdbuf();
  return out.str();
}

std::string read_required_file(const std::filesystem::path &p,
                               std::string_view label) {
  auto content = read_optional_file(p);
  if (!content.has_value()) {
    throw std::runtime_error("failed to read " + std::string(label) + ": " +
                             p.string());
  }
  return std::move(*content);
}

std::optional<Json> read_optional_json(const std::filesystem::path &p) {
  auto text = read_optional_file(p);
  if (!text.has_value() || text->empty()) {
    return std::nullopt;
  }
  try {
    return Json::parse(*text);
  } catch (const Json::exception &err) {
    throw std::runtime_error("failed to parse " + p.string() + ": " +
                             err.what());
  }
}

std::string extract_token_string(const Json &obj, const char *key) {
  if (!obj.is_object() || !obj.contains(key) || obj.at(key).is_null()) {
    return {};
  }
  const auto &val = obj.at(key);
  if (val.is_string()) {
    return val.get<std::string>();
  }
  if (val.is_object() && val.contains("content") &&
      val.at("content").is_string()) {
    return val.at("content").get<std::string>();
  }
  return {};
}

void add_unique_eos_id(std::vector<std::int32_t> &ids, std::int32_t id,
                       const Tokenizer &tokenizer) {
  if (id < 0 || !tokenizer.is_valid_token(id)) {
    return;
  }
  if (std::find(ids.begin(), ids.end(), id) == ids.end()) {
    ids.push_back(id);
  }
}

void extract_eos_ids_from_value(const Json &val, std::vector<std::int32_t> &ids,
                                const Tokenizer &tokenizer) {
  if (val.is_number_integer()) {
    const auto v = val.get<std::int64_t>();
    if (v >= 0 && v <= std::numeric_limits<std::int32_t>::max()) {
      add_unique_eos_id(ids, static_cast<std::int32_t>(v), tokenizer);
    }
  } else if (val.is_array()) {
    for (const auto &entry : val) {
      if (entry.is_number_integer()) {
        const auto v = entry.get<std::int64_t>();
        if (v >= 0 && v <= std::numeric_limits<std::int32_t>::max()) {
          add_unique_eos_id(ids, static_cast<std::int32_t>(v), tokenizer);
        }
      }
    }
  }
}

std::optional<std::string>
extract_chat_template_string(const Json &tokenizer_config) {
  if (!tokenizer_config.is_object() ||
      !tokenizer_config.contains("chat_template") ||
      tokenizer_config.at("chat_template").is_null()) {
    return std::nullopt;
  }
  const auto &ct = tokenizer_config.at("chat_template");
  if (ct.is_string()) {
    const auto text = ct.get<std::string>();
    if (!text.empty()) {
      return text;
    }
    return std::nullopt;
  }
  if (ct.is_array()) {
    std::optional<std::string> fallback;
    for (const auto &entry : ct) {
      if (!entry.is_object() || !entry.contains("template") ||
          !entry.at("template").is_string()) {
        continue;
      }
      const auto name = entry.value("name", std::string{});
      const auto tmpl = entry.at("template").get<std::string>();
      if (tmpl.empty()) {
        continue;
      }
      if (name == "default") {
        return tmpl;
      }
      if (!fallback.has_value()) {
        fallback = tmpl;
      }
    }
    return fallback;
  }
  return std::nullopt;
}

OrderedJson to_ordered_json(const Json &input) {
  if (input.is_null()) {
    return nullptr;
  }
  if (input.is_boolean()) {
    return input.get<bool>();
  }
  if (input.is_number_unsigned()) {
    return input.get<std::uint64_t>();
  }
  if (input.is_number_integer()) {
    return input.get<std::int64_t>();
  }
  if (input.is_number_float()) {
    return input.get<double>();
  }
  if (input.is_string()) {
    return input.get<std::string>();
  }
  if (input.is_array()) {
    OrderedJson arr = OrderedJson::array();
    for (const auto &item : input) {
      arr.push_back(to_ordered_json(item));
    }
    return arr;
  }
  if (input.is_object()) {
    OrderedJson obj = OrderedJson::object();
    for (const auto &item : input.items()) {
      obj[item.key()] = to_ordered_json(item.value());
    }
    return obj;
  }
  return nullptr;
}

void normalize_single_message_ordered_impl(
    OrderedJson &norm, const ChatTemplateMetadata &metadata) {
  if (!norm.contains("content") || norm["content"].is_null()) {
    norm["content"] = metadata.structured_content_only ? OrderedJson::array()
                                                       : OrderedJson("");
  } else if (metadata.structured_content_only && norm["content"].is_string()) {
    norm["content"] = OrderedJson::array(
        {{{"type", "text"}, {"text", norm["content"]}}});
  } else if (!metadata.openai_content && norm["content"].is_array()) {
    bool all_text = true;
    std::string joined;
    for (const auto &el : norm["content"]) {
      if (el.is_string()) {
        const auto &s = el.get_ref<const std::string &>();
        if (!joined.empty() && !s.empty()) {
          joined.push_back('\n');
        }
        joined.append(s);
      } else if (el.is_object() &&
                 (!el.contains("type") ||
                  (el["type"].is_string() &&
                   el["type"].get_ref<const std::string &>() == "text")) &&
                 el.contains("text") && el["text"].is_string()) {
        const auto &s = el["text"].get_ref<const std::string &>();
        if (!joined.empty() && !s.empty()) {
          joined.push_back('\n');
        }
        joined.append(s);
      } else {
        all_text = false;
        break;
      }
    }
    if (all_text) {
      norm["content"] = std::move(joined);
    }
  }
  // OpenAI API passes tool_calls[].function.arguments as a JSON-encoded
  // string, while HuggingFace/Qwen Jinja templates iterate `arguments|items`.
  if (norm.contains("tool_calls") && norm["tool_calls"].is_array()) {
    for (auto &tc : norm["tool_calls"]) {
      if (!tc.is_object()) {
        continue;
      }
      if (tc.contains("function") && tc["function"].is_object()) {
        auto &fn = tc["function"];
        if (fn.contains("arguments") && fn["arguments"].is_string()) {
          const std::string raw = fn["arguments"].get<std::string>();
          if (!raw.empty()) {
            try {
              auto parsed = OrderedJson::parse(raw);
              if (parsed.is_object()) {
                fn["arguments"] = std::move(parsed);
              }
            } catch (...) {
              // Leave as string if not valid JSON object.
            }
          } else {
            fn["arguments"] = OrderedJson::object();
          }
        }
      }
    }
  }
}

OrderedJson normalize_messages_for_template_ordered_impl(
    const OrderedJson &messages, const ChatTemplateMetadata &metadata) {
  if (!messages.is_array()) {
    throw std::invalid_argument("messages must be a JSON array");
  }
  OrderedJson out = OrderedJson::array();
  for (const auto &msg : messages) {
    if (!msg.is_object()) {
      throw std::invalid_argument("each message must be a JSON object");
    }
    OrderedJson norm = msg;
    normalize_single_message_ordered_impl(norm, metadata);
    out.push_back(std::move(norm));
  }
  return out;
}
std::string normalize_legacy_preserve_thinking(std::string source) {
  if (source.find("preserve_thinking") != std::string::npos ||
      source.find("last_query_index") == std::string::npos) {
    return source;
  }
  static const std::regex kLegacyLastQueryRe(
      R"(\bloop\.index0\s*>\s*ns\.last_query_index\b)");
  return std::regex_replace(
      source, kLegacyLastQueryRe,
      "(preserve_thinking or loop.index0 > ns.last_query_index)");
}

bool prompt_ends_with_open_think(std::string_view prompt,
                                 bool continuation = false) noexcept {
  // Trim trailing horizontal/vertical newlines after checking the tag.
  std::string_view trimmed = prompt;
  while (!trimmed.empty() &&
         (trimmed.back() == '\n' || trimmed.back() == '\r')) {
    trimmed.remove_suffix(1);
  }
  struct TagPair {
    std::string_view open;
    std::string_view close;
  };
  static constexpr TagPair kTagPairs[] = {
      {"<think>", "</think>"},
      {"<|channel>thought", "<channel|>"},
      {"<mm:think>", "</mm:think>"},
      {"<think:opensource>", "</think:opensource>"},
      {"<seed:think>", "</seed:think>"},
      {"<|thought|>", "<|end_thought|>"},
      {"<thought>", "</thought>"},
  };
  for (const auto &pair : kTagPairs) {
    if (trimmed.ends_with(pair.open)) {
      return true;
    }
  }
  if (continuation) {
    std::size_t last_asst = trimmed.rfind("<|im_start|>assistant");
    if (const std::size_t gemma_turn = trimmed.rfind("<|turn>model");
        gemma_turn != std::string_view::npos &&
        (last_asst == std::string_view::npos || gemma_turn > last_asst)) {
      last_asst = gemma_turn;
    }
    const std::string_view scope =
        last_asst == std::string_view::npos ? trimmed
                                            : trimmed.substr(last_asst);
    for (const auto &pair : kTagPairs) {
      const std::size_t open_pos = scope.rfind(pair.open);
      if (open_pos != std::string_view::npos) {
        std::size_t close_pos = scope.rfind(pair.close);
        if (pair.open == "<think:opensource>") {
          const std::size_t alt_close = scope.rfind("</think>");
          if (alt_close != std::string_view::npos &&
              (close_pos == std::string_view::npos || alt_close > close_pos)) {
            close_pos = alt_close;
          }
        }
        return close_pos == std::string_view::npos || close_pos < open_pos;
      }
    }
  }
  return false;
}

void detect_think_tag_pair(std::string_view source, std::string &open_tag,
                           std::string &close_tag) {
  if (source.find("<|channel>thought") != std::string_view::npos) {
    open_tag = "<|channel>thought\n";
    close_tag = "<channel|>";
  } else if (source.find("<mm:think>") != std::string_view::npos) {
    open_tag = "<mm:think>";
    close_tag = "</mm:think>";
  } else if (source.find("<think:opensource>") != std::string_view::npos) {
    open_tag = "<think:opensource>";
    close_tag = source.find("</think:opensource>") != std::string_view::npos
                    ? "</think:opensource>"
                    : "</think>";
  } else if (source.find("<seed:think>") != std::string_view::npos) {
    open_tag = "<seed:think>";
    close_tag = "</seed:think>";
  } else if (source.find("<|thought|>") != std::string_view::npos) {
    open_tag = "<|thought|>";
    close_tag = "<|end_thought|>";
  } else if (source.find("<thought>") != std::string_view::npos) {
    open_tag = "<thought>";
    close_tag = "</thought>";
  } else {
    open_tag = "<think>";
    close_tag = "</think>";
  }
}

void strip_trailing_turn_close_for_continuation(
    std::string &text, std::vector<ByteSpan> &literal_spans,
    std::string_view eos_token) {
  std::size_t end_no_nl = text.size();
  while (end_no_nl > 0U &&
         (text[end_no_nl - 1U] == '\n' || text[end_no_nl - 1U] == '\r')) {
    --end_no_nl;
  }
  if (end_no_nl == 0U) {
    return;
  }
  auto try_strip = [&](std::string_view suffix) -> bool {
    if (suffix.empty() || end_no_nl < suffix.size()) {
      return false;
    }
    const std::size_t start = end_no_nl - suffix.size();
    if (std::string_view(text).substr(start, suffix.size()) != suffix) {
      return false;
    }
    if (overlaps(literal_spans, start, end_no_nl)) {
      return false;
    }
    text.resize(start);
    while (!literal_spans.empty() && literal_spans.back().begin >= start) {
      literal_spans.pop_back();
    }
    if (!literal_spans.empty() && literal_spans.back().end > start) {
      literal_spans.back().end = start;
    }
    return true;
  };
  if (try_strip("<|im_end|>")) {
    return;
  }
  if (!eos_token.empty() && try_strip(eos_token)) {
    return;
  }
  for (const std::string_view cand :
       {"<|eot_id|>", "<|eot|>", "<end_of_turn>", "<|end|>",
        "<｜end▁of▁sentence｜>", "<|return|>", "</s>", "<|endoftext|>"}) {
    if (try_strip(cand)) {
      return;
    }
  }
}

std::string to_lower_trimmed_ascii(std::string_view sv) {
  std::size_t start = 0;
  while (start < sv.size() &&
         (sv[start] == ' ' || sv[start] == '\t' || sv[start] == '\r' ||
          sv[start] == '\n')) {
    ++start;
  }
  std::size_t end = sv.size();
  while (end > start &&
         (sv[end - 1] == ' ' || sv[end - 1] == '\t' || sv[end - 1] == '\r' ||
          sv[end - 1] == '\n')) {
    --end;
  }
  std::string out(sv.substr(start, end - start));
  for (char &ch : out) {
    if (ch >= 'A' && ch <= 'Z') {
      ch = static_cast<char>(ch - 'A' + 'a');
    }
  }
  return out;
}

int canonical_effort_rank(std::string_view level) noexcept {
  if (level == "none") return 0;
  if (level == "off") return 1;
  if (level == "minimal") return 2;
  if (level == "low") return 3;
  if (level == "medium") return 4;
  if (level == "high") return 5;
  if (level == "xhigh") return 6;
  if (level == "max") return 7;
  return 100;
}

ReasoningEffortCapabilities
parse_reasoning_effort_capabilities(const std::string &source) {
  ReasoningEffortCapabilities caps;
  static const std::regex kIdentRe(R"(\breasoning_effort\b)");
  if (!std::regex_search(source, kIdentRe)) {
    return caps;
  }
  caps.supported = true;

  static const std::regex kDefaultFilterRe(
      R"(\breasoning_effort\s*\|\s*(?:default|d)\s*\(\s*['"]([A-Za-z0-9_-]+)['"])");
  static const std::regex kDefaultOrRe(
      R"(\breasoning_effort\s+or\s+['"]([A-Za-z0-9_-]+)['"])");
  static const std::regex kDefaultIfUndefinedRe(
      R"(\breasoning_effort\s+is\s+(?:not\s+defined|undefined)[^%]*%\}[^{]*\{%-?\s*set\s+(?:[A-Za-z0-9_]*_)?reasoning_effort\s*=\s*['"]([A-Za-z0-9_-]+)['"])");

  std::smatch match;
  if (std::regex_search(source, match, kDefaultFilterRe) ||
      std::regex_search(source, match, kDefaultOrRe) ||
      std::regex_search(source, match, kDefaultIfUndefinedRe)) {
    caps.default_level = to_lower_trimmed_ascii(match[1].str());
  }

  std::vector<std::string> levels;
  auto add_level = [&](std::string_view raw) {
    std::string norm = to_lower_trimmed_ascii(raw);
    if (norm.empty()) {
      return;
    }
    if (std::find(levels.begin(), levels.end(), norm) == levels.end()) {
      levels.push_back(std::move(norm));
    }
  };

  static const std::regex kInTupleRe(
      R"(\b(?:[A-Za-z0-9_]*_)?reasoning_effort\s+(?:not\s+)?in\s*[\(\[]([^\)\]]+)[\)\]])");
  static const std::regex kQuotedItemRe(R"(['"]([A-Za-z0-9_-]+)['"])");
  for (std::sregex_iterator it(source.begin(), source.end(), kInTupleRe), end;
       it != end; ++it) {
    const std::string inner = it->str(1);
    for (std::sregex_iterator item_it(inner.begin(), inner.end(),
                                      kQuotedItemRe);
         item_it != end; ++item_it) {
      add_level(item_it->str(1));
    }
  }

  static const std::regex kEqRe(
      R"(\b(?:[A-Za-z0-9_]*_)?reasoning_effort\s*==\s*['"]([A-Za-z0-9_-]+)['"])");
  for (std::sregex_iterator it(source.begin(), source.end(), kEqRe), end;
       it != end; ++it) {
    add_level(it->str(1));
  }

  static const std::regex kNumericRangeRe(
      R"((\d+)\s*<=\s*reasoning_effort\s*<=\s*(\d+))");
  std::smatch range_match;
  if (std::regex_search(source, range_match, kNumericRangeRe)) {
    try {
      caps.supports_numeric_range = true;
      caps.numeric_min = std::stoi(range_match[1].str());
      caps.numeric_max = std::stoi(range_match[2].str());
    } catch (...) {
      caps.supports_numeric_range = false;
    }
  }

  static const std::regex kEffortMapRe(
      R"(\bset\s+(?:[A-Za-z0-9_]*_)?effort_map\s*=\s*\{([^\}]+)\})");
  static const std::regex kMapKeyRe(R"(['"]([A-Za-z0-9_-]+)['"]\s*:)");
  std::smatch map_match;
  if (std::regex_search(source, map_match, kEffortMapRe)) {
    const std::string map_body = map_match[1].str();
    for (std::sregex_iterator key_it(map_body.begin(), map_body.end(),
                                     kMapKeyRe),
         end;
         key_it != end; ++key_it) {
      add_level(key_it->str(1));
    }
  }

  if (!caps.default_level.empty()) {
    add_level(caps.default_level);
  }

  std::stable_sort(levels.begin(), levels.end(),
                   [](const std::string &a, const std::string &b) {
                     return canonical_effort_rank(a) < canonical_effort_rank(b);
                   });
  caps.levels = std::move(levels);
  return caps;
}

void detect_template_capabilities(ChatTemplateMetadata &metadata,
                                  const ChatTemplate &chat_template,
                                  const std::string &source) {
  metadata.template_source = source;
  auto &caps = metadata.thinking;
  caps.reasoning_effort = parse_reasoning_effort_capabilities(source);
  caps.supported = false;
  caps.default_enabled = false;
  metadata.uses_qwen_xml_tools = source.find("<function=") != std::string::npos;
  metadata.uses_deepseek_v41_dsml =
      source.find("<｜DSML｜ calls>") != std::string::npos ||
      source.find("｜DSML｜ calls>") != std::string::npos ||
      source.find("<|DSML| calls>") != std::string::npos;
  metadata.preserves_mid_conversation_system =
      source.find("<｜System｜>") != std::string::npos &&
      (metadata.uses_deepseek_v41_dsml ||
       source.find("m.role == \"system\"") != std::string::npos);
  metadata.uses_native_reasoning_content =
      source.find("reasoning_content") != std::string::npos;
  static const std::regex kToolRoleRe(
      R"((?:role\s*(?:==|!=|in)\s*[^\n%]*['"]tool['"]|['"]tool['"]\s*==\s*[A-Za-z0-9_.]+role))");
  metadata.supports_tools =
      source.find("tool_calls") != std::string::npos ||
      source.find("tool_responses") != std::string::npos ||
      std::regex_search(source, kToolRoleRe);

  const auto probe = [&](const OrderedJson &content,
                         const OrderedJson &kwargs = OrderedJson::object())
      -> std::optional<ChatRenderResult> {
    try {
      return chat_template.render_ordered(
          OrderedJson::array({{{"role", "user"}, {"content", content}}}),
          {}, kwargs, true);
    } catch (...) {
      return std::nullopt;
    }
  };
  // Exercise the actual renderer so macro/namespace aliases work too. A raw
  // list repr also contains the marker, but would print the unused field.
  constexpr auto marker = "miv_template_content_probe";
  constexpr auto unused = "miv_template_unused_field";
  metadata.openai_content = true;
  metadata.structured_content_only = false;
  const auto structured = probe(OrderedJson::array(
      {{{"type", "text"}, {"text", marker}, {unused, true}}}));
  const auto plain = probe(marker);
  metadata.openai_content = structured &&
      structured->prompt_text.find(marker) != std::string::npos &&
      structured->prompt_text.find(unused) == std::string::npos;
  metadata.structured_content_only = metadata.openai_content &&
      (!plain || plain->prompt_text.find(marker) == std::string::npos);

  static const std::regex kEnableThinking(R"(\benable_thinking\b)");
  static const std::regex kThinking(R"(\bthinking\b)");
  static const std::regex kThinkingMode(R"(\bthinking_mode\b)");
  auto &key = metadata.thinking_key_name;
  key.clear();
  OrderedJson enabled = true;
  OrderedJson disabled = false;
  if (std::regex_search(source, kEnableThinking)) {
    key = "enable_thinking";
  } else if (std::regex_search(source, kThinkingMode)) {
    key = "thinking_mode";
    enabled = "enabled";
    disabled = "disabled";
  } else if (std::regex_search(source, kThinking)) {
    key = "thinking";
  }
  auto &on = metadata.native_reasoning_effort_values;
  auto &off = metadata.native_reasoning_effort_off_values;
  on.clear();
  off.clear();
  for (const auto &level : caps.reasoning_effort.levels) {
    auto &values = level == "none" || level == "off" || level == "no_think" ||
                           level == "disabled" ? off : on;
    values.push_back(level);
  }
  if (key.empty() && !on.empty()) {
    key = "reasoning_effort";
    enabled = on.front();
    disabled = off.empty() ? OrderedJson("none") : OrderedJson(off.front());
  }

  detect_think_tag_pair(source, metadata.think_open_tag,
                        metadata.think_close_tag);

  const auto default_probe = probe("hi");
  const bool is_muse_channel_tmpl =
      source.find("to=self<|message|>") != std::string_view::npos ||
      source.find("<atem:function_calls>") != std::string_view::npos;
  metadata.uses_muse_channel_atem = is_muse_channel_tmpl;
  metadata.think_in_prefill =
      default_probe && default_probe->prompt_opens_think;
  caps.default_enabled = metadata.think_in_prefill || is_muse_channel_tmpl;
  caps.supported = caps.default_enabled || caps.reasoning_effort.supported;
  if (!caps.default_enabled && !key.empty()) {
    const auto enabled_probe = probe("hi", {{key, enabled}});
    if (!default_probe || !enabled_probe || enabled_probe->prompt_opens_think ||
        enabled_probe->prompt_text != default_probe->prompt_text) {
      caps.supported = true;
    } else if (const auto disabled_probe = probe("hi", {{key, disabled}});
               disabled_probe && disabled_probe->prompt_text != default_probe->prompt_text) {
      caps.supported = true;
      caps.default_enabled = true;
    }
  } else if (!default_probe &&
             (source.find("<think>") != std::string::npos ||
              source.find("<|channel>thought") != std::string::npos ||
              source.find("<mm:think>") != std::string::npos ||
              source.find("<think:opensource>") != std::string::npos ||
              source.find("<seed:think>") != std::string::npos ||
              source.find("<|thought|>") != std::string::npos ||
              source.find("<thought>") != std::string::npos)) {
    caps.supported = true;
  }
  if (caps.reasoning_effort.supported) {
    caps.mode = ThinkingControlMode::TemplateNative;
  } else if (caps.supports_thinking_budget && caps.supported) {
    caps.mode = ThinkingControlMode::BudgetSynthesized;
    caps.reasoning_effort.supported = true;
    caps.reasoning_effort.levels = {"low", "medium", "high", "xhigh"};
    caps.reasoning_effort.default_level = "xhigh";
  } else {
    caps.mode = ThinkingControlMode::None;
  }
}

} // namespace

void normalize_single_message_ordered(OrderedJson &norm) {
  static const ChatTemplateMetadata kDefaultMetadata{};
  normalize_single_message_ordered_impl(norm, kDefaultMetadata);
}

OrderedJson normalize_messages_for_template_ordered(const OrderedJson &messages) {
  static const ChatTemplateMetadata kDefaultMetadata{};
  return normalize_messages_for_template_ordered_impl(messages,
                                                      kDefaultMetadata);
}

std::string ChatTemplate::default_chatml_template() {
  return "{%- for message in messages -%}\n"
         "<|im_start|>{{ message.role }}\n"
         "{{ message.content }}<|im_end|>\n"
         "{%- endfor -%}\n"
         "{%- if add_generation_prompt -%}\n"
         "<|im_start|>assistant\n"
         "{%- endif -%}";
}

ChatTemplate::ChatTemplate(std::shared_ptr<JinjaTemplate> compiled,
                           ChatTemplateMetadata metadata)
    : compiled_(std::move(compiled)), metadata_(std::move(metadata)) {}

ChatTemplate ChatTemplate::from_source(std::string source,
                                       std::string source_name,
                                       ChatTemplateMetadata metadata) {
  if (metadata.source_name.empty()) {
    metadata.source_name = source_name;
  }
  source = normalize_legacy_preserve_thinking(std::move(source));
  auto compiled = std::make_shared<JinjaTemplate>(source, std::move(source_name));
  ChatTemplate result(std::move(compiled), std::move(metadata));
  detect_template_capabilities(result.metadata_, result, source);
  return result;
}

ChatTemplate ChatTemplate::load(const std::filesystem::path &model_dir,
                                const Tokenizer &tokenizer,
                                const std::string &override_template_path) {
  ChatTemplateMetadata metadata;

  std::filesystem::path tokenizer_config_path =
      model_dir / "tokenizer_config.json";
  auto tokenizer_config = read_optional_json(tokenizer_config_path);
  if (!tokenizer_config.has_value()) {
    const auto compat_tok_cfg =
        model_dir / "tokenizer-compat" / "tokenizer_config.json";
    if (auto compat = read_optional_json(compat_tok_cfg); compat.has_value()) {
      tokenizer_config = std::move(compat);
      tokenizer_config_path = compat_tok_cfg;
    }
  }
  const auto config_json = read_optional_json(model_dir / "config.json");
  const auto generation_config =
      read_optional_json(model_dir / "generation_config.json");

  if (tokenizer_config.has_value()) {
    metadata.bos_token = extract_token_string(*tokenizer_config, "bos_token");
    metadata.eos_token = extract_token_string(*tokenizer_config, "eos_token");
    if (!metadata.eos_token.empty()) {
      if (const auto id = tokenizer.lookup_token_id(metadata.eos_token);
          id.has_value()) {
        add_unique_eos_id(metadata.eos_token_ids, *id, tokenizer);
      }
    }
    if (tokenizer_config->contains("eos_token_id")) {
      extract_eos_ids_from_value(tokenizer_config->at("eos_token_id"),
                                 metadata.eos_token_ids, tokenizer);
    }
  }

  if (config_json.has_value()) {
    if (config_json->contains("model_type") &&
        config_json->at("model_type").is_string()) {
      metadata.config_model_type =
          config_json->at("model_type").get<std::string>();
    }
    if (config_json->contains("vision_config") &&
        config_json->at("vision_config").is_object()) {
      metadata.has_vision_config = true;
    }
    if (config_json->contains("eos_token_id")) {
      extract_eos_ids_from_value(config_json->at("eos_token_id"),
                                 metadata.eos_token_ids, tokenizer);
    }
    if (config_json->contains("max_position_embeddings") &&
        config_json->at("max_position_embeddings").is_number_integer()) {
      metadata.max_position_embeddings =
          config_json->at("max_position_embeddings").get<std::int32_t>();
    }
    if (config_json->contains("text_config") &&
        config_json->at("text_config").is_object()) {
      const auto &tc = config_json->at("text_config");
      if (metadata.config_model_type.empty() && tc.contains("model_type") &&
          tc.at("model_type").is_string()) {
        metadata.config_model_type = tc.at("model_type").get<std::string>();
      }
      if (tc.contains("eos_token_id")) {
        extract_eos_ids_from_value(tc.at("eos_token_id"),
                                   metadata.eos_token_ids, tokenizer);
      }
      if (tc.contains("max_position_embeddings") &&
          tc.at("max_position_embeddings").is_number_integer()) {
        metadata.max_position_embeddings =
            tc.at("max_position_embeddings").get<std::int32_t>();
      }
    }
  }

  if (generation_config.has_value() && generation_config->is_object()) {
    if (generation_config->contains("eos_token_id")) {
      extract_eos_ids_from_value(generation_config->at("eos_token_id"),
                                 metadata.eos_token_ids, tokenizer);
    }
    if (generation_config->contains("do_sample") &&
        generation_config->at("do_sample").is_boolean() &&
        !generation_config->at("do_sample").get<bool>()) {
      metadata.generation_sampling_defaults["temperature"] = 0.0;
    } else {
      if (generation_config->contains("temperature") &&
          generation_config->at("temperature").is_number()) {
        const double v = generation_config->at("temperature").get<double>();
        if (std::isfinite(v) && v >= 0.0) {
          metadata.generation_sampling_defaults["temperature"] = v;
        }
      }
      if (generation_config->contains("top_p") &&
          generation_config->at("top_p").is_number()) {
        const double v = generation_config->at("top_p").get<double>();
        if (std::isfinite(v) && v > 0.0 && v <= 1.0) {
          metadata.generation_sampling_defaults["top_p"] = v;
        }
      }
      if (generation_config->contains("min_p") &&
          generation_config->at("min_p").is_number()) {
        const double v = generation_config->at("min_p").get<double>();
        if (std::isfinite(v) && v >= 0.0 && v <= 1.0) {
          metadata.generation_sampling_defaults["min_p"] = v;
        }
      }
      if (generation_config->contains("top_k") &&
          generation_config->at("top_k").is_number_integer()) {
        const auto v = generation_config->at("top_k").get<std::int64_t>();
        if (v >= -1) {
          metadata.generation_sampling_defaults["top_k"] = v;
        }
      }
      if (generation_config->contains("repetition_penalty") &&
          generation_config->at("repetition_penalty").is_number()) {
        const double v =
            generation_config->at("repetition_penalty").get<double>();
        if (std::isfinite(v) && v > 0.0 && v != 1.0) {
          metadata.generation_sampling_defaults["repetition_penalty"] = v;
        }
      }
      if (generation_config->contains("presence_penalty") &&
          generation_config->at("presence_penalty").is_number()) {
        const double v =
            generation_config->at("presence_penalty").get<double>();
        if (std::isfinite(v) && v != 0.0) {
          metadata.generation_sampling_defaults["presence_penalty"] = v;
        }
      }
      if (generation_config->contains("frequency_penalty") &&
          generation_config->at("frequency_penalty").is_number()) {
        const double v =
            generation_config->at("frequency_penalty").get<double>();
        if (std::isfinite(v) && v != 0.0) {
          metadata.generation_sampling_defaults["frequency_penalty"] = v;
        }
      }
    }
  }

  // Fallback EOS detection from common special tokens if configs omitted them.
  if (metadata.eos_token_ids.empty()) {
    for (const std::string_view candidate :
         {"<|im_end|>", "<|endoftext|>", "<|eot_id|>", "</s>"}) {
      if (const auto id = tokenizer.lookup_token_id(candidate);
          id.has_value()) {
        add_unique_eos_id(metadata.eos_token_ids, *id, tokenizer);
        if (metadata.eos_token.empty()) {
          metadata.eos_token = std::string(candidate);
        }
      }
    }
  }

  // Chat template priority:
  // 1) --chat-template PATH
  // 2) model_dir/chat_template.jinja
  // 3) model_dir/tokenizer-compat/chat_template.jinja
  // 4) tokenizer_config.json["chat_template"]
  // 5) ChatML fallback
  std::string template_source;
  std::string source_name;
  if (!override_template_path.empty()) {
    const std::filesystem::path p(override_template_path);
    template_source = read_required_file(p, "chat template");
    source_name = p.string();
  } else if (auto sibling = read_optional_file(model_dir / "chat_template.jinja");
             sibling.has_value() && !sibling->empty()) {
    template_source = std::move(*sibling);
    source_name = (model_dir / "chat_template.jinja").string();
  } else if (auto compat_tpl = read_optional_file(
                 model_dir / "tokenizer-compat" / "chat_template.jinja");
             compat_tpl.has_value() && !compat_tpl->empty()) {
    template_source = std::move(*compat_tpl);
    source_name =
        (model_dir / "tokenizer-compat" / "chat_template.jinja").string();
  } else if (tokenizer_config.has_value()) {
    if (auto embedded = extract_chat_template_string(*tokenizer_config);
        embedded.has_value()) {
      template_source = std::move(*embedded);
      source_name = tokenizer_config_path.string();
    }
  }

  if (template_source.empty()) {
    template_source = default_chatml_template();
    source_name = "chatml_fallback";
  }

  detect_think_tag_pair(template_source, metadata.think_open_tag,
                        metadata.think_close_tag);
  auto has_tag_tokens = [&](std::string_view tag) {
    if (tag.empty()) {
      return false;
    }
    if (tokenizer.lookup_token_id(tag).has_value()) {
      return true;
    }
    EncodeOptions enc;
    enc.parse_added_tokens = true;
    return !tokenizer.encode(tag, enc).empty();
  };
  metadata.thinking.supports_thinking_budget =
      (has_tag_tokens(metadata.think_open_tag) &&
       has_tag_tokens(metadata.think_close_tag)) ||
      (tokenizer.lookup_token_id("<think>").has_value() &&
       tokenizer.lookup_token_id("</think>").has_value());
  metadata.source_name = source_name;
  return from_source(std::move(template_source), std::move(source_name),
                     std::move(metadata));
}

ChatRenderResult ChatTemplate::render(const Json &messages, const Json &tools,
                                      const Json &extra_kwargs,
                                      bool add_generation_prompt) const {
  return render_ordered(to_ordered_json(messages),
                        (tools.is_array() && !tools.empty())
                            ? to_ordered_json(tools)
                            : OrderedJson(),
                        extra_kwargs.is_object() ? to_ordered_json(extra_kwargs)
                                                 : OrderedJson::object(),
                        add_generation_prompt);
}

ChatRenderResult
ChatTemplate::render_ordered(const OrderedJson &messages,
                             const OrderedJson &tools,
                             const OrderedJson &extra_kwargs,
                             bool add_generation_prompt) const {
  OrderedJson context = OrderedJson::object();
  context["messages"] =
      normalize_messages_for_template_ordered_impl(messages, metadata_);
  bool requested_continue_final = false;
  if (extra_kwargs.is_object()) {
    if (const auto cf_it = extra_kwargs.find("continue_final_message");
        cf_it != extra_kwargs.end() && cf_it->is_boolean() &&
        cf_it->get<bool>()) {
      requested_continue_final = true;
    }
  }
  const auto &norm_msgs = context["messages"];
  const bool active_continue_final =
      requested_continue_final && norm_msgs.is_array() && !norm_msgs.empty() &&
      norm_msgs.back().is_object() &&
      norm_msgs.back().value("role", "") == "assistant";
  const bool effective_add_gen_prompt =
      active_continue_final ? false : add_generation_prompt;
  context["add_generation_prompt"] = effective_add_gen_prompt;
  context["preserve_thinking"] = true;
  context["clear_thinking"] = false;
  if (!metadata_.bos_token.empty()) {
    context["bos_token"] = metadata_.bos_token;
  }
  if (!metadata_.eos_token.empty()) {
    context["eos_token"] = metadata_.eos_token;
  }
  if (tools.is_array() && !tools.empty()) {
    context["tools"] = tools;
  }
  if (extra_kwargs.is_object()) {
    for (const auto &item : extra_kwargs.items()) {
      if (item.key() == "messages" || item.key() == "add_generation_prompt" ||
          item.key() == "continue_final_message") {
        continue;
      }
      context[item.key()] = item.value();
    }
  }
  if (active_continue_final) {
    context["continue_final_message"] = true;
  }

  const std::vector<std::string> control_vars{"bos_token", "eos_token"};
  TemplateRenderOptions opts;
  opts.control_variables = control_vars;

  TemplateOutput rendered = compiled_->render(context, opts);
  if (active_continue_final) {
    strip_trailing_turn_close_for_continuation(
        rendered.text, rendered.literal_spans, metadata_.eos_token);
  }
  ChatRenderResult result;
  result.prompt_opens_think =
      prompt_ends_with_open_think(rendered.text, active_continue_final);
  result.prompt_text = std::move(rendered.text);
  result.literal_spans = std::move(rendered.literal_spans);
  return result;
}

} // namespace omlx::m5::serve
