#include "serve/http_server.h"

#include "serve/output_parser.h"
#include "miv_dashboard.h"

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#ifdef __APPLE__
#include <mach/mach.h>
#include <mach/task_info.h>
#endif

#include <arpa/inet.h>
#include <ifaddrs.h>
#include <netinet/in.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <exception>
#include <fstream>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifndef NINFER_METAL_DISPLAY_VERSION
#define NINFER_METAL_DISPLAY_VERSION "miv-v0.03"
#endif

namespace omlx::m5::serve {
namespace {

using Json = nlohmann::json;

std::int64_t unix_timestamp_now() {
  return static_cast<std::int64_t>(std::time(nullptr));
}

std::string format_prometheus_double(double value) {
  if (!std::isfinite(value) || value <= 0.0) {
    value = 0.0;
  }
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::fixed << std::setprecision(6) << value;
  return out.str();
}

std::uint64_t current_phys_footprint_bytes() noexcept {
#ifdef __APPLE__
  task_vm_info_data_t vm_info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  const kern_return_t kr =
      task_info(mach_task_self(), TASK_VM_INFO,
                reinterpret_cast<task_info_t>(&vm_info), &count);
  if (kr == KERN_SUCCESS) {
    return static_cast<std::uint64_t>(vm_info.phys_footprint);
  }
#endif
  return 0;
}

void write_json_response(httplib::Response &res, int status,
                         const Json &payload) {
  res.status = status;
  res.set_content(payload.dump(), "application/json; charset=utf-8");
}

Json make_openai_error_json(std::string_view message, std::string_view type,
                            std::string_view code = "") {
  return {
      {"error",
       {
           {"message", std::string(message)},
           {"type", std::string(type)},
           {"param", nullptr},
           {"code", code.empty() ? Json(nullptr) : Json(std::string(code))},
       }},
  };
}

void write_openai_error(httplib::Response &res, int status,
                        std::string_view message, std::string_view type,
                        std::string_view code = "") {
  write_json_response(res, status, make_openai_error_json(message, type, code));
}

std::vector<std::string> parse_stop_strings(const Json &body) {
  std::vector<std::string> stops;
  if (!body.contains("stop") || body.at("stop").is_null()) {
    return stops;
  }
  const auto &val = body.at("stop");
  if (val.is_string()) {
    const auto s = val.get<std::string>();
    if (!s.empty()) {
      stops.push_back(s);
    }
    return stops;
  }
  if (val.is_array()) {
    for (const auto &item : val) {
      if (!item.is_string()) {
        throw std::invalid_argument("stop array elements must be strings");
      }
      const auto s = item.get<std::string>();
      if (!s.empty()) {
        stops.push_back(s);
      }
    }
    return stops;
  }
  throw std::invalid_argument("stop must be a string or an array of strings");
}

std::int32_t parse_control_integer(
    const Json &value, std::string_view field, std::int32_t minimum,
    std::int32_t maximum = std::numeric_limits<std::int32_t>::max()) {
  const auto invalid = [&] {
    return std::invalid_argument(std::string(field) + " must be an integer in [" +
                                 std::to_string(minimum) + ", " +
                                 std::to_string(maximum) + "]");
  };
  if (!value.is_number_integer()) {
    throw invalid();
  }
  const double number = value.get<double>();
  if (number < minimum || number > maximum) {
    throw invalid();
  }
  return static_cast<std::int32_t>(number);
}

void apply_generation_defaults(Json &body, const Json &defaults) {
  for (const auto &[name, value] : defaults.items()) {
    // The request can use either OpenAI spelling for the output-token limit.
    if (name == "max_tokens" && body.contains("max_completion_tokens") &&
        !body.at("max_completion_tokens").is_null()) continue;
    if (!body.contains(name) || body.at(name).is_null()) {
      body[name] = value;
    } else if (name == "chat_template_kwargs" && body.at(name).is_object() && value.is_object()) {
      for (const auto &[key, fallback] : value.items())
        if (!body.at(name).contains(key)) body[name][key] = fallback;
    }
  }
}

SamplingSpec parse_sampling_spec(const Json &body) {
  SamplingSpec spec;
  if (body.contains("temperature") && !body.at("temperature").is_null()) {
    if (!body.at("temperature").is_number()) {
      throw std::invalid_argument("temperature must be a number");
    }
    spec.temperature = body.at("temperature").get<float>();
    if (!std::isfinite(spec.temperature) || spec.temperature < 0.0F) {
      throw std::invalid_argument("temperature must be finite and >= 0");
    }
  }
  if (body.contains("top_p") && !body.at("top_p").is_null()) {
    if (!body.at("top_p").is_number()) {
      throw std::invalid_argument("top_p must be a number");
    }
    spec.top_p = body.at("top_p").get<float>();
    if (!std::isfinite(spec.top_p) || spec.top_p <= 0.0F ||
        spec.top_p > 1.0F) {
      throw std::invalid_argument("top_p must be finite and in (0, 1]");
    }
  }
  if (body.contains("min_p") && !body.at("min_p").is_null()) {
    if (!body.at("min_p").is_number()) {
      throw std::invalid_argument("min_p must be a number");
    }
    spec.min_p = body.at("min_p").get<float>();
    if (!std::isfinite(spec.min_p) || spec.min_p < 0.0F ||
        spec.min_p > 1.0F) {
      throw std::invalid_argument("min_p must be finite and in [0, 1]");
    }
    if (spec.min_p != 0.0F) {
      throw std::invalid_argument(
          "min_p > 0 is not supported (only min_p=0 is supported)");
    }
  }
  if (body.contains("top_k") && !body.at("top_k").is_null()) {
    if (!body.at("top_k").is_number_integer()) {
      throw std::invalid_argument("top_k must be an integer");
    }
    const auto raw_top_k = body.at("top_k").get<std::int64_t>();
    if (raw_top_k < 0 || raw_top_k > 64) {
      throw std::invalid_argument("top_k must be in [0, 64]");
    }
    spec.top_k = static_cast<std::int32_t>(raw_top_k);
  }
  if (spec.temperature > 0.0F && spec.top_k == 0) {
    spec.top_k = 64;
  }
  if (body.contains("seed") && !body.at("seed").is_null()) {
    if (!body.at("seed").is_number_integer()) {
      throw std::invalid_argument("seed must be an integer");
    }
    if (body.at("seed").is_number_unsigned()) {
      spec.seed = body.at("seed").get<std::uint64_t>();
    } else {
      const auto s = body.at("seed").get<std::int64_t>();
      spec.seed = static_cast<std::uint64_t>(s);
    }
  }
  const auto set_penalty = [&](const char *key, float &out) {
    const auto value = body.find(key);
    if (value == body.end() || value->is_null()) {
      return;
    }
    if (!value->is_number()) {
      throw std::invalid_argument(std::string(key) + " must be a finite number");
    }
    out = value->get<float>();
    if (!std::isfinite(out)) {
      throw std::invalid_argument(std::string(key) + " must be a finite number");
    }
  };
  set_penalty("repetition_penalty", spec.repetition_penalty);
  set_penalty("presence_penalty", spec.presence_penalty);
  set_penalty("frequency_penalty", spec.frequency_penalty);
  if (spec.repetition_penalty <= 0.0F) {
    throw std::invalid_argument("repetition_penalty must be positive");
  }
  if (const auto value = body.find("repetition_context_size");
      value != body.end() && !value->is_null()) {
    spec.repetition_context_size = parse_control_integer(
        *value, "repetition_context_size", 1, kMaxRepetitionContextSize);
  }
  return spec;
}

std::optional<ThinkingBudget> parse_thinking_budget(
    const Json &body, const Tokenizer &tokenizer,
    std::span<const std::int32_t> prompt_tokens) {
  const auto value = body.find("thinking_budget");
  if (value == body.end() || value->is_null()) {
    return std::nullopt;
  }
  const auto budget = parse_control_integer(*value, "thinking_budget", 0);
  const auto start = tokenizer.lookup_token_id("<think>");
  const auto end = tokenizer.lookup_token_id("</think>");
  if (!start || !end) {
    throw std::invalid_argument(
        "thinking_budget requires a tokenizer with <think> and </think> tokens");
  }

  bool start_in_thinking = false;
  for (auto it = prompt_tokens.rbegin(); it != prompt_tokens.rend(); ++it) {
    if (*it == *start || *it == *end) {
      start_in_thinking = *it == *start;
      break;
    }
  }
  const auto closing = tokenizer.encode("\n</think>\n\n");
  ThinkingBudget control{
      .budget = budget,
      .start_in_thinking = start_in_thinking,
      .start_token_ids = {*start},
      .end_token_ids = {*end},
  };
  if (std::ranges::find(closing, *end) != closing.end()) {
    control.force_token_ids.assign(closing.begin(), closing.end());
  }
  return control;
}

bool parse_stream_flag(const Json &body) {
  if (!body.contains("stream") || body.at("stream").is_null()) {
    return false;
  }
  if (!body.at("stream").is_boolean()) {
    throw std::invalid_argument("stream must be a boolean");
  }
  return body.at("stream").get<bool>();
}

Json completion_usage(std::size_t prompt_tokens, std::size_t completion_tokens,
                      const std::optional<RequestStats> &stats) {
  Json usage = {
      {"prompt_tokens", prompt_tokens},
      {"completion_tokens", completion_tokens},
      {"total_tokens", prompt_tokens + completion_tokens},
  };
  if (stats)
    usage["prompt_tokens_details"] = {{"cached_tokens", stats->prefix_restored_tokens}};
  return usage;
}

bool parse_include_usage(const Json &body) {
  if (!body.contains("stream_options") || body.at("stream_options").is_null()) {
    return false;
  }
  const auto &opts = body.at("stream_options");
  if (!opts.is_object()) {
    throw std::invalid_argument("stream_options must be an object");
  }
  if (opts.contains("include_usage") && !opts.at("include_usage").is_null()) {
    if (!opts.at("include_usage").is_boolean()) {
      throw std::invalid_argument("stream_options.include_usage must be bool");
    }
    return opts.at("include_usage").get<bool>();
  }
  return false;
}

std::int32_t parse_max_new_tokens(const Json &body, std::size_t prompt_len,
                                  std::int32_t max_context,
                                  std::int32_t default_tokens) {
  if (prompt_len >= static_cast<std::size_t>(max_context)) {
    throw std::invalid_argument("prompt length meets or exceeds max_context");
  }
  const std::int32_t remaining =
      max_context - static_cast<std::int32_t>(prompt_len);

  std::optional<std::int64_t> requested;
  if (body.contains("max_completion_tokens") &&
      !body.at("max_completion_tokens").is_null()) {
    if (!body.at("max_completion_tokens").is_number_integer()) {
      throw std::invalid_argument("max_completion_tokens must be an integer");
    }
    requested = body.at("max_completion_tokens").get<std::int64_t>();
  } else if (body.contains("max_tokens") && !body.at("max_tokens").is_null()) {
    if (!body.at("max_tokens").is_number_integer()) {
      throw std::invalid_argument("max_tokens must be an integer");
    }
    requested = body.at("max_tokens").get<std::int64_t>();
  }

  if (!requested.has_value()) {
    return std::min(default_tokens, remaining);
  }
  if (*requested <= 0) {
    throw std::invalid_argument("max_tokens must be positive");
  }
  if (*requested > static_cast<std::int64_t>(remaining)) {
    throw std::invalid_argument(
        "prompt plus max_tokens exceeds max_context (" +
        std::to_string(max_context) + ")");
  }
  return static_cast<std::int32_t>(*requested);
}

std::unordered_map<std::string, std::unordered_map<std::string, std::string>>
extract_tool_param_types(const Json &tools) {
  std::unordered_map<std::string, std::unordered_map<std::string, std::string>>
      result;
  if (!tools.is_array()) {
    return result;
  }
  for (const auto &tool : tools) {
    if (!tool.is_object()) {
      continue;
    }
    const Json *fn = &tool;
    if (tool.contains("function") && tool.at("function").is_object()) {
      fn = &tool.at("function");
    }
    if (!fn->contains("name") || !fn->at("name").is_string()) {
      continue;
    }
    const std::string name = fn->at("name").get<std::string>();
    if (!fn->contains("parameters") || !fn->at("parameters").is_object()) {
      continue;
    }
    const auto &params = fn->at("parameters");
    if (!params.contains("properties") || !params.at("properties").is_object()) {
      continue;
    }
    auto &param_map = result[name];
    for (const auto &prop : params.at("properties").items()) {
      if (prop.value().is_object() && prop.value().contains("type") &&
          prop.value().at("type").is_string()) {
        param_map.emplace(prop.key(),
                          prop.value().at("type").get<std::string>());
      }
    }
  }
  return result;
}

Json format_tool_call_object(const ParsedToolCall &tc) {
  return {
      {"id", tc.id},
      {"type", "function"},
      {"function",
       {
           {"name", tc.name},
           {"arguments", tc.arguments},
       }},
  };
}

Json format_tool_call_delta(const ParsedToolCall &tc) {
  return {
      {"index", tc.index},
      {"id", tc.id},
      {"type", "function"},
      {"function",
       {
           {"name", tc.name},
           {"arguments", tc.arguments},
       }},
  };
}

bool send_sse_json(httplib::DataSink &sink, const Json &payload) {
  if (!sink.is_writable()) {
    return false;
  }
  const std::string chunk = "data: " + payload.dump() + "\n\n";
  return sink.write(chunk.data(), chunk.size());
}

bool send_anthropic_sse(httplib::DataSink &sink, std::string_view event,
                        const Json &payload) {
  if (!sink.is_writable()) {
    return false;
  }
  const std::string chunk =
      "event: " + std::string(event) + "\ndata: " + payload.dump() + "\n\n";
  return sink.write(chunk.data(), chunk.size());
}

void write_anthropic_error(httplib::Response &res, int status,
                           std::string_view type, std::string_view message) {
  write_json_response(
      res, status,
      {{"type", "error"},
       {"error", {{"type", std::string(type)}, {"message", std::string(message)}}}});
}

std::string map_anthropic_stop_reason(const std::string &openai_reason,
                                      bool has_tool_calls) {
  if (has_tool_calls || openai_reason == "tool_calls") return "tool_use";
  if (openai_reason == "length") return "max_tokens";
  return "end_turn";
}

std::string extract_message_text_content(const Json &msg) {
  const auto it = msg.find("content");
  if (it == msg.end() || it->is_null()) {
    return {};
  }
  if (it->is_string()) {
    return it->get<std::string>();
  }
  if (it->is_array()) {
    std::string acc;
    for (const auto &blk : *it) {
      if (blk.is_object() && blk.contains("text") && blk.at("text").is_string() &&
          (!blk.contains("type") || blk.value("type", "") == "text")) {
        if (!acc.empty()) acc += "\n";
        acc += blk.at("text").get<std::string>();
      }
    }
    return acc;
  }
  return it->dump();
}

// Strict chat templates (e.g. Qwen3/3.5/3.6/3.8) require any system message to
// appear only at index 0. Coalesce leading system/developer messages into
// out[0], and convert any mid-conversation system/developer message into a
// chronological user <system-reminder> turn so out[0] KV prefix caching stays
// intact while preserving exact turn ordering.
Json normalize_system_messages_for_template(const Json &messages) {
  if (!messages.is_array()) {
    return messages;
  }
  bool needs_normalize = false;
  for (std::size_t i = 0; i < messages.size(); ++i) {
    const auto &msg = messages[i];
    if (!msg.is_object() || !msg.contains("role") || !msg.at("role").is_string()) {
      continue;
    }
    const std::string &role = msg.at("role").get_ref<const std::string &>();
    if (role == "developer" || (role == "system" && i > 0)) {
      needs_normalize = true;
      break;
    }
  }
  if (!needs_normalize) {
    return messages;
  }

  std::string leading_system;
  bool has_leading_system = false;
  bool seen_non_system = false;
  Json tail = Json::array();

  for (const auto &msg : messages) {
    if (msg.is_object() && msg.contains("role") && msg.at("role").is_string()) {
      const std::string &role = msg.at("role").get_ref<const std::string &>();
      if (role == "system" || role == "developer") {
        const std::string text = extract_message_text_content(msg);
        if (!seen_non_system) {
          if (!leading_system.empty() && !text.empty()) {
            leading_system += "\n";
          }
          leading_system += text;
          has_leading_system = true;
        } else if (!text.empty()) {
          tail.push_back({
              {"role", "user"},
              {"content", "<system-reminder>\n" + text + "\n</system-reminder>"},
          });
        }
        continue;
      }
    }
    seen_non_system = true;
    tail.push_back(msg);
  }

  Json out = Json::array();
  if (has_leading_system) {
    out.push_back({{"role", "system"}, {"content", leading_system}});
  }
  for (auto &item : tail) {
    out.push_back(std::move(item));
  }
  return out;
}

Json convert_anthropic_messages_to_openai(const Json &body) {
  Json out = Json::array();
  if (body.contains("system") && !body.at("system").is_null()) {
    const auto &sys = body.at("system");
    std::string sys_text;
    if (sys.is_string()) {
      sys_text = sys.get<std::string>();
    } else if (sys.is_array()) {
      for (const auto &blk : sys) {
        if (blk.is_object() && blk.value("type", "") == "text" &&
            blk.contains("text") && blk.at("text").is_string()) {
          if (!sys_text.empty()) sys_text += "\n";
          sys_text += blk.at("text").get<std::string>();
        }
      }
    }
    if (!sys_text.empty()) {
      out.push_back({{"role", "system"}, {"content", sys_text}});
    }
  }
  if (!body.contains("messages") || !body.at("messages").is_array()) {
    throw std::invalid_argument("messages must be a non-empty JSON array");
  }
  for (const auto &msg : body.at("messages")) {
    if (!msg.is_object() || !msg.contains("role") || !msg.at("role").is_string()) {
      throw std::invalid_argument("each message must have a string role");
    }
    const std::string role = msg.at("role").get<std::string>();
    const auto content_it = msg.find("content");
    if (content_it == msg.end() || content_it->is_null()) {
      out.push_back({{"role", role}, {"content", ""}});
      continue;
    }
    if (content_it->is_string()) {
      out.push_back({{"role", role}, {"content", *content_it}});
      continue;
    }
    if (!content_it->is_array()) {
      throw std::invalid_argument("message content must be a string or block array");
    }
    std::string text_acc;
    std::string thinking_acc;
    Json tool_calls = Json::array();
    Json tool_results = Json::array();
    for (const auto &blk : *content_it) {
      if (!blk.is_object()) continue;
      const std::string type = blk.value("type", "");
      if (type == "text") {
        if (!text_acc.empty()) text_acc += "\n";
        text_acc += blk.value("text", "");
      } else if (type == "thinking") {
        if (!thinking_acc.empty()) thinking_acc += "\n";
        thinking_acc += blk.value("thinking", "");
      } else if (type == "tool_use") {
        const std::string id = blk.value("id", "");
        const std::string name = blk.value("name", "");
        const std::string args = blk.contains("input") ? blk.at("input").dump() : "{}";
        tool_calls.push_back({
            {"id", id},
            {"type", "function"},
            {"function", {{"name", name}, {"arguments", args}}},
        });
      } else if (type == "tool_result") {
        std::string result_text;
        if (blk.contains("content")) {
          const auto &rc = blk.at("content");
          if (rc.is_string()) {
            result_text = rc.get<std::string>();
          } else if (rc.is_array()) {
            for (const auto &sub : rc) {
              if (sub.is_object() && sub.value("type", "") == "text") {
                if (!result_text.empty()) result_text += "\n";
                result_text += sub.value("text", "");
              }
            }
          } else {
            result_text = rc.dump();
          }
        }
        tool_results.push_back({
            {"role", "tool"},
            {"tool_call_id", blk.value("tool_use_id", "")},
            {"content", result_text},
        });
      } else if (type == "image" || type == "image_url" ||
                 type == "input_image" || type == "video" ||
                 type == "video_url" || type == "audio_url" ||
                 type == "input_audio") {
        throw std::invalid_argument(
            "multimodal media content part '" + type +
            "' is not supported by text-only MIV runtime");
      }
    }
    if (!tool_results.empty()) {
      for (auto &tr : tool_results) out.push_back(std::move(tr));
      if (!text_acc.empty()) out.push_back({{"role", role}, {"content", text_acc}});
    } else {
      Json converted = {{"role", role}, {"content", text_acc}};
      if (!thinking_acc.empty()) converted["reasoning_content"] = thinking_acc;
      if (!tool_calls.empty()) converted["tool_calls"] = std::move(tool_calls);
      out.push_back(std::move(converted));
    }
  }
  return normalize_system_messages_for_template(out);
}

Json convert_anthropic_tools_to_openai(const Json &body) {
  if (!body.contains("tools") || !body.at("tools").is_array()) return Json();
  Json out = Json::array();
  for (const auto &t : body.at("tools")) {
    if (!t.is_object() || !t.contains("name") || !t.at("name").is_string()) continue;
    Json fn = {{"name", t.at("name").get<std::string>()}};
    if (t.contains("description") && t.at("description").is_string()) {
      fn["description"] = t.at("description");
    }
    if (t.contains("input_schema") && t.at("input_schema").is_object()) {
      fn["parameters"] = t.at("input_schema");
    } else {
      fn["parameters"] = {{"type", "object"}, {"properties", Json::object()}};
    }
    out.push_back({{"type", "function"}, {"function", std::move(fn)}});
  }
  return out.empty() ? Json() : out;
}

bool send_sse_done(httplib::DataSink &sink) {
  if (!sink.is_writable()) {
    return false;
  }
  static constexpr std::string_view kDone = "data: [DONE]\n\n";
  return sink.write(kDone.data(), kDone.size());
}

std::string_view safe_decode_token_bytes(const Tokenizer &tokenizer,
                                         std::int32_t tok) noexcept {
  const int id = static_cast<int>(tok);
  if (!tokenizer.is_valid_token(id)) {
    return {};
  }
  try {
    return tokenizer.decode_token_bytes(id, true);
  } catch (...) {
    return {};
  }
}

std::string resolve_finish_reason(const std::string &backend_reason,
                                  bool stopped_by_string,
                                  std::size_t tool_call_count) {
  std::string reason = backend_reason;
  if (stopped_by_string) {
    reason = "stop";
  } else if (reason.empty()) {
    reason = "stop";
  }
  if (tool_call_count > 0 && reason == "stop") {
    return "tool_calls";
  }
  return reason;
}

std::string escape_prometheus_label(std::string_view input) {
  std::string out;
  out.reserve(input.size());
  for (const char ch : input) {
    if (ch == '\\') {
      out += "\\\\";
    } else if (ch == '"') {
      out += "\\\"";
    } else if (ch == '\n') {
      out += "\\n";
    } else {
      out.push_back(ch);
    }
  }
  return out;
}

std::vector<std::string> detect_server_aliases(const std::string &bind_host) {
  std::vector<std::string> out;
  std::unordered_set<std::string> seen;
  auto add = [&](const std::string &item) {
    if (item.empty() || item == "0.0.0.0" || item == "::") return;
    if (seen.insert(item).second) out.push_back(item);
  };
  if (bind_host == "127.0.0.1" || bind_host == "localhost" ||
      bind_host == "0.0.0.0" || bind_host == "::" || bind_host.empty()) {
    add("localhost");
    add("127.0.0.1");
  } else {
    add(bind_host);
  }
  char hostbuf[256] = {};
  if (::gethostname(hostbuf, sizeof(hostbuf) - 1) == 0 && hostbuf[0] != '\0') {
    std::string h(hostbuf);
    add(h);
    if (h.find('.') == std::string::npos) {
      add(h + ".local");
    }
  }
  if (bind_host == "0.0.0.0" || bind_host == "::") {
    struct ifaddrs *ifaddr = nullptr;
    if (::getifaddrs(&ifaddr) == 0 && ifaddr != nullptr) {
      for (struct ifaddrs *ifa = ifaddr; ifa != nullptr; ifa = ifa->ifa_next) {
        if (ifa->ifa_addr == nullptr || ifa->ifa_addr->sa_family != AF_INET) continue;
        char addr_buf[INET_ADDRSTRLEN] = {};
        auto *sin = reinterpret_cast<struct sockaddr_in *>(ifa->ifa_addr);
        if (::inet_ntop(AF_INET, &sin->sin_addr, addr_buf, sizeof(addr_buf)) != nullptr) {
          std::string ip(addr_buf);
          if (!ip.starts_with("127.") && !ip.starts_with("169.254.")) {
            add(ip);
          }
        }
      }
      ::freeifaddrs(ifaddr);
    }
  }
  return out;
}

bool parse_aux_url(const std::string &url, std::string &host, int &port) {
  std::string s = url;
  if (s.starts_with("http://")) s.erase(0, 7);
  else if (s.starts_with("https://")) s.erase(0, 8);
  const auto slash = s.find('/');
  if (slash != std::string::npos) s.resize(slash);
  const auto colon = s.rfind(':');
  if (colon == std::string::npos) return false;
  host = s.substr(0, colon);
  try {
    port = std::stoi(s.substr(colon + 1));
  } catch (...) {
    return false;
  }
  return !host.empty() && port > 0 && port <= 65535;
}

bool send_sse_comment(httplib::DataSink &sink) {
  static constexpr std::string_view kKeepAlive = ": keep-alive\n\n";
  return sink.write(kKeepAlive.data(), kKeepAlive.size());
}

bool messages_contain_file_parts(const Json &messages) {
  if (!messages.is_array()) return false;
  for (const auto &msg : messages) {
    if (!msg.is_object() || !msg.contains("content") || !msg.at("content").is_array()) continue;
    for (const auto &part : msg.at("content")) {
      if (part.is_object() && part.value("type", "") == "file") return true;
    }
  }
  return false;
}

std::string find_unsupported_media_part_type(const Json &messages) {
  if (!messages.is_array()) return {};
  for (const auto &msg : messages) {
    if (!msg.is_object() || !msg.contains("content") || !msg.at("content").is_array()) continue;
    for (const auto &part : msg.at("content")) {
      if (!part.is_object()) continue;
      const std::string type = part.value("type", "");
      if (type == "image" || type == "image_url" || type == "input_image" ||
          type == "video" || type == "video_url" || type == "audio_url" ||
          type == "input_audio") {
        return type;
      }
    }
  }
  return {};
}

bool is_anthropic_web_search_request(const Json &body) {
  if (!body.contains("tools") || !body.at("tools").is_array()) return false;
  bool has_web_tool = false;
  for (const auto &t : body.at("tools")) {
    if (!t.is_object()) continue;
    const std::string ttype = t.value("type", "");
    const std::string tname = t.value("name", "");
    if (ttype.starts_with("web_search") || tname == "web_search") {
      has_web_tool = true;
      break;
    }
  }
  if (!has_web_tool || !body.contains("messages") || !body.at("messages").is_array()) return false;
  for (const auto &msg : body.at("messages")) {
    if (!msg.is_object() || msg.value("role", "") != "user") continue;
    if (msg.contains("content") && msg.at("content").is_string()) {
      if (msg.at("content").get<std::string>().find("Perform a web search for the query:") != std::string::npos) {
        return true;
      }
    } else if (msg.contains("content") && msg.at("content").is_array()) {
      for (const auto &blk : msg.at("content")) {
        if (blk.is_object() && blk.value("type", "") == "text" &&
            blk.value("text", "").find("Perform a web search for the query:") != std::string::npos) {
          return true;
        }
      }
    }
  }
  return false;
}

std::string to_lower_ascii(std::string s) {
  for (char &c : s) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return s;
}

std::string trim_and_lower_ascii(std::string_view sv) {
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
  return to_lower_ascii(std::string(sv.substr(start, end - start)));
}

ThinkingCapabilities resolve_thinking_capabilities(const ModelInstance &m) {
  ThinkingCapabilities caps;
  if (m.chat_template != nullptr) {
    caps = m.chat_template->metadata().thinking;
  }
  if (!caps.supports_thinking_budget && m.tokenizer != nullptr) {
    caps.supports_thinking_budget =
        m.tokenizer->lookup_token_id("<think>").has_value() &&
        m.tokenizer->lookup_token_id("</think>").has_value();
  }
  return caps;
}

void normalize_thinking_and_effort_kwargs(const ThinkingCapabilities &caps,
                                          Json &extra_kwargs) {
  if (!extra_kwargs.is_object()) {
    return;
  }
  const auto eff_it = extra_kwargs.find("reasoning_effort");
  if (eff_it == extra_kwargs.end()) {
    return;
  }
  if (eff_it->is_null() || !eff_it->is_string()) {
    extra_kwargs.erase("reasoning_effort");
    return;
  }
  const std::string raw =
      trim_and_lower_ascii(eff_it->get_ref<const std::string &>());
  if (raw.empty()) {
    extra_kwargs.erase("reasoning_effort");
    return;
  }
  if (raw == "none" || raw == "off" || raw == "disabled") {
    extra_kwargs["enable_thinking"] = false;
    extra_kwargs.erase("reasoning_effort");
    return;
  }
  if (extra_kwargs.contains("enable_thinking") &&
      extra_kwargs.at("enable_thinking").is_boolean() &&
      !extra_kwargs.at("enable_thinking").get<bool>()) {
    extra_kwargs.erase("reasoning_effort");
    return;
  }
  if (!caps.reasoning_effort.supported) {
    extra_kwargs.erase("reasoning_effort");
    return;
  }
  const auto &levels = caps.reasoning_effort.levels;
  if (levels.empty()) {
    extra_kwargs["reasoning_effort"] = raw;
    return;
  }
  const auto has_level = [&](std::string_view candidate) {
    return std::find(levels.begin(), levels.end(), candidate) != levels.end();
  };
  if (has_level(raw)) {
    extra_kwargs["reasoning_effort"] = raw;
    return;
  }
  const auto lowest_active_level = [&]() -> const std::string & {
    for (const auto &lvl : levels) {
      if (lvl != "none" && lvl != "off") {
        return lvl;
      }
    }
    return levels.front();
  };
  if (raw == "minimal" || raw == "low") {
    extra_kwargs["reasoning_effort"] = lowest_active_level();
    return;
  }
  if (raw == "high") {
    if (has_level("xhigh")) {
      extra_kwargs["reasoning_effort"] = "xhigh";
    } else if (has_level("max")) {
      extra_kwargs["reasoning_effort"] = "max";
    } else if (has_level("medium")) {
      extra_kwargs["reasoning_effort"] = "medium";
    } else {
      extra_kwargs["reasoning_effort"] = levels.back();
    }
    return;
  }
  if (raw == "max" || raw == "ultra" || raw == "xhigh") {
    extra_kwargs["reasoning_effort"] = levels.back();
    return;
  }
  if (raw == "med" || raw == "auto") {
    if (has_level("medium")) {
      extra_kwargs["reasoning_effort"] = "medium";
      return;
    }
  }
  if (!caps.reasoning_effort.default_level.empty()) {
    extra_kwargs["reasoning_effort"] = caps.reasoning_effort.default_level;
  } else {
    extra_kwargs.erase("reasoning_effort");
  }
}

Json extract_anthropic_thinking_kwargs(Json &body,
                                       const ThinkingCapabilities &caps,
                                       bool apply_budget) {
  Json extra_kwargs = Json::object();
  if (body.contains("chat_template_kwargs") &&
      !body.at("chat_template_kwargs").is_null()) {
    if (!body.at("chat_template_kwargs").is_object()) {
      throw std::invalid_argument("chat_template_kwargs must be an object");
    }
    extra_kwargs = body.at("chat_template_kwargs");
  }
  if (body.contains("thinking") && !body.at("thinking").is_null()) {
    if (!body.at("thinking").is_object()) {
      throw std::invalid_argument("thinking must be an object");
    }
    const auto &th = body.at("thinking");
    if (th.contains("type") && !th.at("type").is_null()) {
      if (!th.at("type").is_string()) {
        throw std::invalid_argument("thinking.type must be a string");
      }
      const std::string ttype =
          trim_and_lower_ascii(th.at("type").get_ref<const std::string &>());
      if (ttype == "enabled" || ttype == "adaptive") {
        extra_kwargs["enable_thinking"] = true;
        if (apply_budget && th.contains("budget_tokens") &&
            !th.at("budget_tokens").is_null()) {
          body["thinking_budget"] = th.at("budget_tokens");
        }
      } else if (ttype == "disabled") {
        extra_kwargs["enable_thinking"] = false;
      }
    }
  }
  if (body.contains("output_config") && !body.at("output_config").is_null()) {
    if (!body.at("output_config").is_object()) {
      throw std::invalid_argument("output_config must be an object");
    }
    const auto &oc = body.at("output_config");
    if (oc.contains("effort") && !oc.at("effort").is_null()) {
      extra_kwargs["reasoning_effort"] = oc.at("effort");
    }
  }
  normalize_thinking_and_effort_kwargs(caps, extra_kwargs);
  return extra_kwargs;
}

} // namespace

struct ServeHttpServer::Impl {
  ServeConfig config;
  std::shared_ptr<MultiModelHost> host_;
  ProviderRegistry registry_;
  std::string admin_token_;
  std::string primary_model_id;
  std::int64_t created_ts = unix_timestamp_now();
  httplib::Server server;
  std::atomic<int> bound_port{-1};
  std::atomic<std::uint64_t> next_completion_seq{1};
  std::vector<std::string> resolved_aliases;
  std::string aux_host;
  int aux_port = 0;

  Impl(ServeConfig cfg, std::shared_ptr<MultiModelHost> host,
       ProviderRegistry registry = {})
      : config(std::move(cfg)), host_(std::move(host)),
        registry_(std::move(registry)) {
    if (const char *tok = std::getenv("MIV_ADMIN_TOKEN"); tok && *tok) {
      admin_token_ = tok;
    }
    if (host_ == nullptr || (!config.allow_empty && host_->model_count() == 0)) {
      throw std::invalid_argument(
          "ServeHttpServer requires a MultiModelHost with at least one model");
    }
    primary_model_id = host_->primary_model_id();
    resolved_aliases = config.server_aliases.empty()
                           ? detect_server_aliases(config.host)
                           : config.server_aliases;
    if (!config.aux_service_url.empty()) {
      (void)parse_aux_url(config.aux_service_url, aux_host, aux_port);
    }

    // Ensure multipart audio and MarkItDown base64 uploads fit under httplib payload cap.
    const std::size_t audio_bytes =
        static_cast<std::size_t>(std::max<std::uint64_t>(1, config.max_audio_upload_mb)) *
        1024ULL * 1024ULL;
    const std::size_t payload_cap =
        std::max<std::size_t>(512ULL * 1024ULL * 1024ULL,
                              (audio_bytes * 4ULL) / 3ULL + 16ULL * 1024ULL * 1024ULL);
    server.set_payload_max_length(payload_cap);

    std::size_t total_concurrency = 0;
    for (const auto &m : host_->models()) {
      total_concurrency += static_cast<std::size_t>(
          std::max<std::int32_t>(1, m->max_concurrency));
    }
    const std::size_t pool_threads =
        std::max<std::size_t>(16U, total_concurrency * 4U + 4U);
    server.new_task_queue = [pool_threads] {
      return new httplib::ThreadPool(pool_threads);
    };
    register_routes();
  }

  bool aux_enabled() const noexcept {
    return !aux_host.empty() && aux_port > 0;
  }

  httplib::Headers aux_headers(const std::string &content_type = {}) const {
    httplib::Headers h;
    if (!config.aux_service_token.empty()) {
      h.emplace("X-MIV-Aux-Token", config.aux_service_token);
    }
    if (!content_type.empty()) {
      h.emplace("Content-Type", content_type);
    }
    return h;
  }

  std::optional<Json> aux_get_json(const std::string &path, int timeout_s = 10) const {
    if (!aux_enabled()) return std::nullopt;
    httplib::Client cli(aux_host, aux_port);
    cli.set_connection_timeout(2, 0);
    cli.set_read_timeout(timeout_s, 0);
    auto r = cli.Get(path, aux_headers());
    if (!r || r->status < 200 || r->status >= 300) return std::nullopt;
    auto parsed = Json::parse(r->body, nullptr, false);
    if (parsed.is_discarded()) return std::nullopt;
    return parsed;
  }

  bool aux_post_json(const std::string &path, const Json &payload,
                     int &status_out, std::string &body_out,
                     std::string &ct_out, int timeout_s = 120) const {
    if (!aux_enabled()) return false;
    httplib::Client cli(aux_host, aux_port);
    cli.set_connection_timeout(2, 0);
    cli.set_read_timeout(timeout_s, 0);
    auto r = cli.Post(path, aux_headers(), payload.dump(), "application/json");
    if (!r) return false;
    status_out = r->status;
    body_out = std::move(r->body);
    ct_out = r->get_header_value("Content-Type");
    if (ct_out.empty()) ct_out = "application/json";
    return true;
  }

  void proxy_to_aux(const httplib::Request &req, httplib::Response &res,
                    const std::string &target_path, bool enforce_audio_limit = false) const {
    if (enforce_audio_limit) {
      const std::uint64_t limit_bytes =
          config.max_audio_upload_mb * 1024ULL * 1024ULL;
      std::uint64_t uploaded_bytes = req.body.size();
      if (req.is_multipart_form_data()) {
        uploaded_bytes = 0;
        for (const auto &[name, file] : req.form.files) {
          (void)name;
          uploaded_bytes += file.content.size();
        }
      }
      if (uploaded_bytes > limit_bytes) {
        write_openai_error(
            res, 413,
            "Audio upload exceeds maximum allowed size of " +
                std::to_string(config.max_audio_upload_mb) + " MB",
            "invalid_request_error", "payload_too_large");
        return;
      }
    }
    if (!aux_enabled()) {
      write_openai_error(
          res, 503,
          "Auxiliary Python service is not connected (configure --aux-service-url or run via MIV.app)",
          "server_error", "aux_service_unavailable");
      return;
    }
    httplib::Client cli(aux_host, aux_port);
    cli.set_connection_timeout(3, 0);
    cli.set_read_timeout(600, 0);
    cli.set_write_timeout(120, 0);
    httplib::Headers h = aux_headers();
    if (enforce_audio_limit) {
      h.emplace("X-MIV-Max-Audio-MB", std::to_string(config.max_audio_upload_mb));
    }
    if (config.embedding_batch_size > 0) {
      h.emplace("X-MIV-Embedding-Batch-Size", std::to_string(config.embedding_batch_size));
    }
    const std::string ct = req.get_header_value("Content-Type");
    httplib::Result r;
    if (req.method == "GET") {
      r = cli.Get(target_path, h);
    } else if (req.is_multipart_form_data()) {
      httplib::UploadFormDataItems items;
      for (const auto &[name, field] : req.form.fields) {
        items.push_back(httplib::UploadFormData{
            .name = name,
            .content = field.content,
            .filename = {},
            .content_type = {},
        });
      }
      for (const auto &[name, file] : req.form.files) {
        items.push_back(httplib::UploadFormData{
            .name = name,
            .content = file.content,
            .filename = file.filename,
            .content_type = file.content_type.empty() ? "application/octet-stream" : file.content_type,
        });
      }
      r = cli.Post(target_path, h, items);
    } else {
      r = cli.Post(target_path, h, req.body, ct.empty() ? "application/json" : ct);
    }
    if (!r) {
      write_openai_error(res, 502,
                         "Failed to reach auxiliary service at " + config.aux_service_url,
                         "server_error", "aux_service_error");
      return;
    }
    res.status = r->status;
    std::string resp_ct = r->get_header_value("Content-Type");
    if (resp_ct.empty()) resp_ct = "application/json";
    res.set_content(r->body, resp_ct);
  }

  void merge_aux_mcp_tools_openai(Json &tools) const {
    auto fetched = aux_get_json("/internal/mcp/tools?format=openai", 3);
    if (!fetched || !fetched->is_object()) return;
    if (!fetched->value("expose_tools", false)) return;
    if (!fetched->contains("tools") || !fetched->at("tools").is_array() ||
        fetched->at("tools").empty()) return;
    if (!tools.is_array()) tools = Json::array();
    std::unordered_set<std::string> existing;
    for (const auto &t : tools) {
      if (t.is_object() && t.contains("function") && t.at("function").is_object()) {
        existing.insert(t.at("function").value("name", ""));
      }
    }
    for (const auto &mt : fetched->at("tools")) {
      if (!mt.is_object() || !mt.contains("function") || !mt.at("function").is_object()) continue;
      const std::string name = mt.at("function").value("name", "");
      if (!name.empty() && existing.insert(name).second) {
        tools.push_back(mt);
      }
    }
  }

  void merge_aux_mcp_tools_anthropic(Json &tools_openai) const {
    merge_aux_mcp_tools_openai(tools_openai);
  }

  static void add_ane_request(Json &object, const ModelInstance &model) {
    if (model.configured_ane_mode)
      object["prefill_ane_mode"] = prefill_ane_mode_to_string(*model.configured_ane_mode);
  }

  static void add_kv_accel_request(Json &object, const ModelInstance &model) {
    if (model.configured_kv_accel_mode)
      object["kv_accel_mode"] = kv_accel_mode_to_string(*model.configured_kv_accel_mode);
  }

  static void add_rope_scaling_request(Json &object,
                                       const ModelInstance &model) {
    if (model.configured_rope_scaling_mode) {
      object["rope_scaling_mode"] =
          rope_scaling_mode_to_string(*model.configured_rope_scaling_mode);
    }
  }

  // These optional fields describe the active engine, including the result
  // of automatic speculative backend selection. Older SPI providers may omit them.
  static void add_runtime_settings(Json &model, const StatsReport &stats) {
    if (stats.prefill_ane_effective_reported)
      model["prefill_ane_mode_effective"] = stats.prefill_ane_mode_effective;
    if (stats.prefill_ane_active_reported)
      model["prefill_ane_active"] = stats.prefill_ane_active;
    if (stats.prefill_ane_reason_reported)
      model["prefill_ane_inactive_reason"] = stats.prefill_ane_inactive_reason;
    if (stats.kv_arch_adapter_reported)
      model["kv_arch_adapter"] = stats.kv_arch_adapter;
    if (!stats.ple_residency_effective.empty()) {
      model["ple_residency_effective"] = stats.ple_residency_effective;
      model["ple_table_bytes"] = stats.ple_table_bytes;
      model["ple_resident_bytes"] = stats.ple_resident_bytes;
      model["ple_rows_read"] = stats.ple_rows_read;
      model["ple_read_bytes"] = stats.ple_read_bytes;
    }
    if (!model.contains("kv_accel_mode") && !stats.kv_accel_mode.empty() &&
        (stats.kv_arch_adapter_reported || stats.kv_accel_effective_reported ||
         stats.kv_accel_active_reported || stats.kv_accel_reason_reported ||
         stats.kv_accel_counters_reported)) {
      model["kv_accel_mode"] = stats.kv_accel_mode;
    }
    if (stats.kv_accel_effective_reported)
      model["kv_accel_mode_effective"] = stats.kv_accel_mode_effective;
    if (stats.kv_accel_active_reported)
      model["kv_accel_active"] = stats.kv_accel_active;
    if (stats.kv_accel_reason_reported)
      model["kv_accel_inactive_reason"] = stats.kv_accel_inactive_reason;
    if (stats.kv_accel_counters_reported) {
      model["kv_active_pages"] = stats.kv_active_pages;
      model["kv_evicted_pages_total"] = stats.kv_evicted_pages_total;
      model["kvmem_offloaded_bytes"] = stats.kvmem_offloaded_bytes;
      model["kvmem_recalled_pages_total"] = stats.kvmem_recalled_pages_total;
      model["kvmem_session_restores_total"] = stats.kvmem_session_restores_total;
    }
    if (!model.contains("rope_scaling_mode") &&
        stats.rope_scaling_mode_reported && !stats.rope_scaling_mode.empty()) {
      model["rope_scaling_mode"] = stats.rope_scaling_mode;
    }
    if (stats.rope_yarn_effective_reported) {
      model["rope_yarn_factor_effective"] = stats.rope_yarn_factor_effective;
    }
    if (stats.rope_yarn_active_reported) {
      model["rope_yarn_active"] = stats.rope_yarn_active;
    }
    if (stats.kv_pool_geometry_reported) {
      model["kv_physical_pool_pages"] = stats.kv_physical_pool_pages;
      model["kv_logical_max_pages"] = stats.kv_logical_max_pages;
    }
    if (!stats.kv_dtype.empty()) {
      model["kv_dtype"] = stats.kv_dtype;
    }
    if (!stats.speculative_backend.empty()) {
      model["spec_backend"] = stats.speculative_backend;
    }
    if (stats.max_context > 0) {
      model["max_context"] = std::min(model.at("max_context").get<int>(), stats.max_context);
    }
  }

  Json model_object(const ModelInstance &m) const {
    std::string lora_adapter = m.lora_adapter;
    std::string lora_mode =
        m.lora_adapter.empty() ? std::string{} : m.lora_mode;
    std::uint64_t lora_buffer_bytes = 0;
    std::uint32_t lora_adapted_layers = 0;
    Json result = {
        {"id", m.id},
        {"object", "model"},
        {"alias", m.api_alias},
        {"created", created_ts},
        {"owned_by", "ninfer-metal"},
        {"max_model_len", m.max_context},
        {"max_context", m.max_context},
        {"max_concurrency", m.max_concurrency},
        {"provider_id", m.provider_id},
        {"backend_mode", m.backend_mode},
    };
    add_ane_request(result, m);
    add_kv_accel_request(result, m);
    add_rope_scaling_request(result, m);
    if (m.router != nullptr && m.router->is_running()) {
      try {
        const auto st = m.router->stats();
        add_runtime_settings(result, st);
        if (st.max_concurrency > 0) {
          result["max_concurrency"] = st.max_concurrency;
        }
        lora_adapter = st.lora_adapter;
        lora_mode = st.lora_mode;
        lora_buffer_bytes = st.lora_buffer_bytes;
        lora_adapted_layers = st.lora_adapted_layers;
      } catch (...) {
      }
    }
    result["lora_adapter"] = std::move(lora_adapter);
    result["lora_mode"] = std::move(lora_mode);
    result["lora_buffer_bytes"] = lora_buffer_bytes;
    result["lora_adapted_layers"] = lora_adapted_layers;
    const ThinkingCapabilities thinking_caps = resolve_thinking_capabilities(m);
    result["reasoning_efforts"] = thinking_caps.reasoning_effort.levels;
    result["capabilities"] = {
        {"thinking",
         {
             {"supported", thinking_caps.supported},
             {"default_enabled", thinking_caps.default_enabled},
             {"supports_thinking_budget",
              thinking_caps.supports_thinking_budget},
             {"reasoning_effort",
              {
                  {"supported", thinking_caps.reasoning_effort.supported},
                  {"levels", thinking_caps.reasoning_effort.levels},
                  {"default",
                   thinking_caps.reasoning_effort.default_level.empty()
                       ? Json(nullptr)
                       : Json(thinking_caps.reasoning_effort.default_level)},
              }},
         }},
    };
    return result;
  }

  std::shared_ptr<ModelInstance> fallback_model() const {
    if (config.model_fallback_file.empty()) return nullptr;
    // Consult the App's atomically replaced policy only for missed inference
    // routes. Explicit model lookups and valid requests retain their normal path.
    std::ifstream stream(config.model_fallback_file);
    if (!stream) return nullptr;
    const Json policy = Json::parse(stream, nullptr, false);
    if (!policy.is_object() || !policy.contains("enabled") || policy.at("enabled") != true)
      return nullptr;
    auto available = [](const std::shared_ptr<ModelInstance> &model) {
      if (!model || !model->router || !model->router->is_running()) return false;
      try { return model->router->capacity().accepting; }
      catch (const std::exception &) { return false; }
    };
    if (const auto id = policy.find("preferred"); id != policy.end() && id->is_string()) {
      const auto preferred = host_->find_model(id->get<std::string>());
      if (available(preferred)) return preferred;
    }
    for (const auto &model : host_->models())
      if (available(model)) return model;
    return nullptr;
  }

  std::shared_ptr<ModelInstance>
  resolve_target_model(const Json &body, httplib::Response &res) const {
    std::string requested;
    if (body.contains("model") && !body.at("model").is_null()) {
      if (!body.at("model").is_string()) {
        write_openai_error(res, 400, "model must be a string",
                           "invalid_request_error", "invalid_model");
        return nullptr;
      }
      requested = body.at("model").get<std::string>();
    }
    if (requested.empty()) {
      const auto all = host_->models();
      if (all.size() == 1) {
        return all.front();
      }
      write_openai_error(
          res, 400, "model field is required when multiple models are loaded",
          "invalid_request_error", "missing_model");
      return nullptr;
    }
    auto found = host_->find_model(requested);
    if (found == nullptr) {
      if (auto fallback = fallback_model()) return fallback;
      write_openai_error(res, 404, "Model '" + requested + "' not found",
                         "invalid_request_error", "model_not_found");
      return nullptr;
    }
    return found;
  }

  void apply_cors_headers(httplib::Response &res) const {
    if (!config.cors) {
      return;
    }
    res.set_header("Access-Control-Allow-Origin", "*");
    res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    res.set_header("Access-Control-Allow-Headers",
                   "Authorization, Content-Type, x-api-key, anthropic-version");
  }

  static bool constant_time_equals(std::string_view a,
                                   std::string_view b) noexcept {
    if (a.size() != b.size()) {
      return false;
    }
    unsigned char diff = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
      diff |= static_cast<unsigned char>(a[i] ^ b[i]);
    }
    return diff == 0;
  }

  bool authorize_admin_request(const httplib::Request &req,
                               httplib::Response &res) const {
    if (!admin_token_.empty()) {
      const auto presented = req.get_header_value("X-MIV-Admin-Token");
      if (constant_time_equals(presented, admin_token_)) {
        return true;
      }
      write_openai_error(res, 401, "Invalid or missing admin token",
                         "authentication_error", "invalid_admin_token");
      return false;
    }
    return authorize_request(req, res, /*allow_inference_bypass=*/false);
  }

  bool authorize_request(const httplib::Request &req,
                         httplib::Response &res,
                         bool allow_inference_bypass = true) const {
    const auto auth = req.get_header_value("Authorization");
    const auto x_api_key = req.get_header_value("x-api-key");
    auto matches = [&auth, &x_api_key](const std::string &key) {
      return !key.empty() && (auth == "Bearer " + key || x_api_key == key);
    };
    if (const char *file = std::getenv("MIV_ACCESS_FILE"); file && *file) {
      // The app replaces its private policy file atomically. Revocation applies
      // to the next request, including on an already-open HTTP connection.
      try {
        std::ifstream input(file);
        const auto rules = Json::parse(input);
        const auto mode = rules.at("mode").get<std::string>();
        const auto master = rules.at("master").get<std::string>();
        const auto &keys = rules.at("keys");
        if (!keys.is_array()) throw std::invalid_argument("invalid key list");
        if (mode == "open") return true;
        if (allow_inference_bypass && mode == "inference" &&
            (req.method == "POST" || req.path == "/v1/models")) return true;
        if (mode != "required" && mode != "inherit" && mode != "inference")
          throw std::invalid_argument("unknown access policy");
        const auto &effective = master.empty() ? config.api_key : master;
        if ((mode == "inherit" && effective.empty() && keys.empty()) || matches(effective)) return true;
        for (const auto &item : keys) {
          if (matches(item.at("key").get<std::string>())) return true;
        }
      } catch (const std::exception &) {
        write_openai_error(res, 503, "Cannot read service authentication settings",
                           "server_error", "authentication_unavailable");
        return false;
      }
    } else if (config.api_key.empty() || matches(config.api_key)) {
      return true;
    }
    write_openai_error(res, 401, "Invalid or missing API key",
                       "authentication_error", "invalid_api_key");
    return false;
  }

  void register_routes() {
    if (const char *path = std::getenv("MIV_LOG_LEVEL_FILE"); path && *path) {
      server.set_logger([file = std::string(path)](const httplib::Request &req, const httplib::Response &res) {
        static constexpr std::array<const char *, 5> levels = {"ERROR", "WARNING", "INFO", "DEBUG", "TRACE"};
        const bool generation = req.path == "/v1/chat/completions" ||
                                req.path == "/v1/completions" ||
                                req.path == "/v1/messages";
        const int severity = res.status >= 500 ? 0 : res.status >= 400 ? 1 : generation ? 2 :
                             req.path.starts_with("/v1/") ? 3 : 4;
        std::ifstream setting(file);
        std::string level;
        setting >> level;
        const auto found = std::find(levels.begin(), levels.end(), level);
        const int threshold = found == levels.end() ? 2 : static_cast<int>(found - levels.begin());
        if (severity > threshold) return;
        // Never include authorization, bodies, query strings or caller-supplied paths.
        const char *route = generation ? "generation" : req.path.starts_with("/v1/models") ? "models" :
                            req.path == "/health" ? "health" : req.path == "/metrics" ? "metrics" : "web";
        const auto line = std::string("[ninfer-metal-serve] ") + levels[severity] + " HTTP " +
                          route + " " + std::to_string(res.status) + "\n";
        std::clog << line;
      });
    }
    server.set_pre_routing_handler(
        [this](const httplib::Request &req, httplib::Response &res) {
          apply_cors_headers(res);
          if (req.method == "OPTIONS") {
            res.status = 204;
            return httplib::Server::HandlerResponse::Handled;
          }
          if (req.path == "/v1/models/load" || req.path == "/v1/models/unload") {
            if (!authorize_admin_request(req, res)) {
              return httplib::Server::HandlerResponse::Handled;
            }
          } else if (req.path.starts_with("/v1/") && !authorize_request(req, res)) {
            return httplib::Server::HandlerResponse::Handled;
          }
          return httplib::Server::HandlerResponse::Unhandled;
        });

    server.set_exception_handler(
        [this](const httplib::Request & /*req*/, httplib::Response &res,
               std::exception_ptr ep) {
          apply_cors_headers(res);
          std::string msg = "internal server error";
          if (ep != nullptr) {
            try {
              std::rethrow_exception(ep);
            } catch (const std::exception &err) {
              if (err.what() != nullptr && *err.what() != '\0') {
                msg = err.what();
              }
            } catch (...) {
            }
          }
          write_openai_error(res, 500, msg, "server_error");
        });

    server.set_error_handler(
        [this](const httplib::Request & /*req*/, httplib::Response &res) {
          apply_cors_headers(res);
          if (res.body.empty()) {
            if (res.status == 404) {
              write_openai_error(res, 404, "Endpoint not found",
                                 "invalid_request_error", "not_found");
            } else if (res.status == 405) {
              write_openai_error(res, 405, "Method not allowed",
                                 "invalid_request_error", "method_not_allowed");
            }
          }
        });

    server.Get("/", [](const httplib::Request &, httplib::Response &res) {
      res.set_header("X-MIV-Dashboard", "1");
      res.set_header("Content-Security-Policy",
                     "default-src 'self'; object-src 'none'; base-uri 'none'; "
                     "form-action 'none'; frame-ancestors 'none'");
      res.set_content(web::index, "text/html; charset=utf-8");
    });
    server.Get("/miv/dashboard.css", [](const httplib::Request &, httplib::Response &res) {
      res.set_content(web::css, "text/css; charset=utf-8");
    });
    server.Get("/miv/dashboard.js", [](const httplib::Request &, httplib::Response &res) {
      res.set_content(web::js, "text/javascript; charset=utf-8");
    });
    server.Get("/miv/logo.svg", [](const httplib::Request &, httplib::Response &res) {
      res.set_content(web::logo, "image/svg+xml");
    });

    server.Get("/health",
               [this](const httplib::Request &, httplib::Response &res) {
                 handle_health(res);
               });

    server.Get("/metrics",
               [this](const httplib::Request &, httplib::Response &res) {
                 handle_metrics(res);
               });

    server.Get("/v1/models",
               [this](const httplib::Request &, httplib::Response &res) {
                 Json data = Json::array();
                 for (const auto &m : host_->models()) {
                   data.push_back(model_object(*m));
                 }
                 if (auto aux_models = aux_get_json("/internal/models", 3);
                     aux_models && aux_models->is_object() &&
                     aux_models->contains("data") &&
                     aux_models->at("data").is_array()) {
                   for (const auto &am : aux_models->at("data")) {
                     data.push_back(am);
                   }
                 }
                 write_json_response(
                     res, 200,
                     {{"object", "list"}, {"data", std::move(data)}});
               });

    server.Get("/v1/server-info",
               [this](const httplib::Request &, httplib::Response &res) {
                 const int port = bound_port.load(std::memory_order_acquire);
                 write_json_response(
                     res, 200,
                     {{"host", config.host},
                      {"port", port > 0 ? port : config.port},
                      {"aliases", resolved_aliases},
                      {"sse_keepalive_mode", config.sse_keepalive_mode},
                      {"max_audio_upload_mb", config.max_audio_upload_mb},
                      {"aux_available", aux_enabled()}});
               });

    server.Post("/v1/audio/transcriptions",
                [this](const httplib::Request &req, httplib::Response &res) {
                  proxy_to_aux(req, res, "/v1/audio/transcriptions", true);
                });
    server.Post("/v1/audio/translations",
                [this](const httplib::Request &req, httplib::Response &res) {
                  proxy_to_aux(req, res, "/v1/audio/translations", true);
                });
    server.Post("/v1/audio/speech",
                [this](const httplib::Request &req, httplib::Response &res) {
                  proxy_to_aux(req, res, "/v1/audio/speech", false);
                });
    server.Post("/v1/audio/process",
                [this](const httplib::Request &req, httplib::Response &res) {
                  proxy_to_aux(req, res, "/v1/audio/process", true);
                });
    server.Get("/v1/audio/voices",
               [this](const httplib::Request &req, httplib::Response &res) {
                 proxy_to_aux(req, res, "/v1/audio/voices", false);
               });
    server.Post("/v1/embeddings",
                [this](const httplib::Request &req, httplib::Response &res) {
                  proxy_to_aux(req, res, "/v1/embeddings", false);
                });
    server.Post("/v1/web/search",
                [this](const httplib::Request &req, httplib::Response &res) {
                  proxy_to_aux(req, res, "/v1/web/search", false);
                });
    server.Post("/v1/web/fetch",
                [this](const httplib::Request &req, httplib::Response &res) {
                  proxy_to_aux(req, res, "/v1/web/fetch", false);
                });
    server.Get("/v1/mcp/servers",
               [this](const httplib::Request &req, httplib::Response &res) {
                 proxy_to_aux(req, res, "/v1/mcp/servers", false);
               });
    server.Get("/v1/mcp/tools",
               [this](const httplib::Request &req, httplib::Response &res) {
                 proxy_to_aux(req, res, "/v1/mcp/tools", false);
               });
    server.Post("/v1/mcp/execute",
                [this](const httplib::Request &req, httplib::Response &res) {
                  proxy_to_aux(req, res, "/v1/mcp/execute", false);
                });

    server.Get(R"(/v1/models/(.+))",
               [this](const httplib::Request &req, httplib::Response &res) {
                 const std::string requested_id = req.matches[1].str();
                 const auto found = host_->find_model(requested_id);
                 if (found == nullptr) {
                   write_openai_error(res, 404,
                                      "Model '" + requested_id + "' not found",
                                      "invalid_request_error",
                                      "model_not_found");
                   return;
                 }
                 write_json_response(res, 200, model_object(*found));
               });

    server.Post("/v1/chat/completions",
                [this](const httplib::Request &req, httplib::Response &res) {
                  handle_chat_completions(req, res);
                });

    server.Post("/v1/completions",
                [this](const httplib::Request &req, httplib::Response &res) {
                  handle_completions(req, res);
                });

    server.Post("/v1/messages",
                [this](const httplib::Request &req, httplib::Response &res) {
                  handle_anthropic_messages(req, res);
                });

    server.Post("/v1/messages/count_tokens",
                [this](const httplib::Request &req, httplib::Response &res) {
                  handle_anthropic_count_tokens(req, res);
                });

    server.Post("/v1/models/load",
                [this](const httplib::Request &req, httplib::Response &res) {
                  handle_load_model(req, res);
                });

    server.Post("/v1/models/unload",
                [this](const httplib::Request &req, httplib::Response &res) {
                  handle_unload_model(req, res);
                });

    server.Post("/v1/cache/clear",
                [this](const httplib::Request &, httplib::Response &res) {
                  const auto freed = host_->trim_idle_caches(0);
                  write_json_response(res, 200, {{"freed_bytes", freed}});
                });
  }

  static Json transition_object(const ModelTransitionState &t) {
    Json obj = {
        {"id", t.id},
        {"alias", t.api_alias},
        {"state", t.state},
        {"phase", t.phase},
        {"bytes_done", t.bytes_done},
        {"bytes_total", t.bytes_total},
        {"progress", t.progress},
        {"bytes_per_second", t.bytes_per_second},
    };
    if (!t.error.empty()) {
      obj["error"] = t.error;
    }
    return obj;
  }

  void handle_load_model(const httplib::Request &req,
                         httplib::Response &res) const {
    Json body;
    try {
      body = Json::parse(req.body);
    } catch (const std::exception &err) {
      write_openai_error(res, 400, std::string("Invalid JSON body: ") + err.what(),
                         "invalid_request_error", "invalid_json");
      return;
    }
    if (!body.is_object()) {
      write_openai_error(res, 400, "Request body must be a JSON object",
                         "invalid_request_error", "invalid_request");
      return;
    }
    const Json &model_entry =
        (body.contains("model") && body.at("model").is_object())
            ? body.at("model")
            : body;
    const Json defaults =
        (body.contains("defaults") && body.at("defaults").is_object())
            ? body.at("defaults")
            : Json::object();
    const bool replace = body.value("replace", false);
    try {
      auto mcfg = resolve_dynamic_model_config(config, model_entry, defaults);
      const auto state =
          host_->start_async_load(std::move(mcfg), registry_, replace);
      write_json_response(res, 202, transition_object(state));
    } catch (const std::invalid_argument &err) {
      write_openai_error(res, 400, err.what(), "invalid_request_error",
                         "invalid_model_config");
    } catch (const std::runtime_error &err) {
      write_openai_error(res, 409, err.what(), "invalid_request_error",
                         "model_load_conflict");
    }
  }

  void handle_unload_model(const httplib::Request &req,
                           httplib::Response &res) const {
    Json body;
    try {
      body = Json::parse(req.body);
    } catch (const std::exception &err) {
      write_openai_error(res, 400, std::string("Invalid JSON body: ") + err.what(),
                         "invalid_request_error", "invalid_json");
      return;
    }
    if (!body.is_object() || !body.contains("model") ||
        !body.at("model").is_string() ||
        body.at("model").get<std::string>().empty()) {
      write_openai_error(res, 400, "model id string is required",
                         "invalid_request_error", "missing_model");
      return;
    }
    const std::string model_id = body.at("model").get<std::string>();
    const bool force = body.value("force", false);
    try {
      const auto state = host_->start_async_unload(model_id, force);
      write_json_response(res, 202, transition_object(state));
    } catch (const std::out_of_range &err) {
      write_openai_error(res, 404, err.what(), "invalid_request_error",
                         "model_not_found");
    } catch (const std::runtime_error &err) {
      write_openai_error(res, 409, err.what(), "invalid_request_error",
                         "model_unload_conflict");
    }
  }

  void handle_health(httplib::Response &res) const {
    const auto all_models = host_->models();
    const auto all_transitions = host_->transitions();
    Json loading_models_json = Json::array();
    for (const auto &t : all_transitions) {
      loading_models_json.push_back(transition_object(t));
    }
    const std::string live_primary = host_->primary_model_id();
    const std::string &reported_primary =
        !live_primary.empty() ? live_primary : primary_model_id;
    Json models_json = Json::array();
    if (host_->is_stopping() || (!all_models.empty() && !host_->all_running())) {
      for (const auto &m : all_models) {
        models_json.push_back({
            {"id", m->id},
            {"provider_id", m->provider_id},
            {"backend_mode", m->backend_mode},
        });
        add_ane_request(models_json.back(), *m);
        add_kv_accel_request(models_json.back(), *m);
        add_rope_scaling_request(models_json.back(), *m);
      }
      write_json_response(
          res, 503,
          {{"status", "shutting_down"},
           {"model", reported_primary},
           {"version", NINFER_METAL_DISPLAY_VERSION},
           {"models", std::move(models_json)},
           {"loading_models", std::move(loading_models_json)}});
      return;
    }

    std::int32_t total_max_concurrency = 0;
    std::int32_t total_active = 0;
    std::string primary_backend;
    std::string primary_lora_adapter;
    std::string primary_lora_mode;
    std::uint64_t total_lora_buffer_bytes = 0;
    std::uint32_t total_lora_adapted_layers = 0;
    bool captured_primary_lora = false;
    std::size_t healthy_count = 0;
    std::size_t unhealthy_count = 0;
    for (const auto &m : all_models) {
      try {
        const auto cap = m->router->capacity();
        const auto st = m->router->stats();
        const auto resident = m->router->resident_memory_bytes();
        if (primary_backend.empty()) {
          primary_backend = st.backend_kind;
        }
        if (!captured_primary_lora) {
          primary_lora_adapter = st.lora_adapter;
          primary_lora_mode = st.lora_mode;
          captured_primary_lora = true;
        }
        total_lora_buffer_bytes += st.lora_buffer_bytes;
        total_lora_adapted_layers += st.lora_adapted_layers;
        total_max_concurrency += cap.max_concurrency;
        total_active += cap.active_requests;
        ++healthy_count;
        models_json.push_back({
            {"id", m->id},
            {"provider_id", m->provider_id},
            {"backend_mode", m->backend_mode},
            {"status", "ok"},
            {"max_context", m->max_context},
            {"backend", st.backend_kind},
            {"max_concurrency", cap.max_concurrency},
            {"active_requests", cap.active_requests},
            {"resident_memory_bytes", resident},
            {"lora_adapter", st.lora_adapter},
            {"lora_mode", st.lora_mode},
            {"lora_buffer_bytes", st.lora_buffer_bytes},
            {"lora_adapted_layers", st.lora_adapted_layers},
        });
        add_runtime_settings(models_json.back(), st);
      } catch (const std::exception &err) {
        ++unhealthy_count;
        std::uint64_t resident = 0;
        try {
          resident = m->router->resident_memory_bytes();
        } catch (...) {
        }
        models_json.push_back({
            {"id", m->id},
            {"provider_id", m->provider_id},
            {"backend_mode", m->backend_mode},
            {"status", "error"},
            {"error", err.what()},
            {"max_concurrency", m->max_concurrency},
            {"active_requests",
             static_cast<std::int32_t>(m->router->active_requests())},
            {"resident_memory_bytes", resident},
            {"lora_adapter", m->lora_adapter},
            {"lora_mode",
             m->lora_adapter.empty() ? std::string{} : m->lora_mode},
            {"lora_buffer_bytes", 0ULL},
            {"lora_adapted_layers", 0U},
        });
      } catch (...) {
        ++unhealthy_count;
        models_json.push_back({
            {"id", m->id},
            {"provider_id", m->provider_id},
            {"backend_mode", m->backend_mode},
            {"status", "error"},
            {"error", "backend health check failed"},
            {"max_concurrency", m->max_concurrency},
            {"active_requests",
             static_cast<std::int32_t>(m->router->active_requests())},
            {"resident_memory_bytes", 0},
            {"lora_adapter", m->lora_adapter},
            {"lora_mode",
             m->lora_adapter.empty() ? std::string{} : m->lora_mode},
            {"lora_buffer_bytes", 0ULL},
            {"lora_adapted_layers", 0U},
        });
      }
      add_ane_request(models_json.back(), *m);
      add_kv_accel_request(models_json.back(), *m);
      add_rope_scaling_request(models_json.back(), *m);
    }
    const int http_status = unhealthy_count == 0 ? 200 : 503;
    const char *health_status =
        unhealthy_count == 0 ? "ok"
                             : (healthy_count > 0 ? "degraded" : "unhealthy");
    write_json_response(
        res, http_status,
        {{"status", health_status},
         {"model", reported_primary},
         {"version", NINFER_METAL_DISPLAY_VERSION},
         {"aliases", resolved_aliases},
         {"sse_keepalive_mode", config.sse_keepalive_mode},
         {"max_audio_upload_mb", config.max_audio_upload_mb},
         {"aux_available", aux_enabled()},
         {"backend", primary_backend},
         {"max_concurrency", total_max_concurrency},
         {"active_requests", total_active},
         {"gpu_contended", host_->is_gpu_contended()},
         {"memory_budget_bytes", host_->total_memory_budget_bytes()},
         {"lora_adapter", primary_lora_adapter},
         {"lora_mode", primary_lora_mode},
         {"lora_buffer_bytes", total_lora_buffer_bytes},
         {"lora_adapted_layers", total_lora_adapted_layers},
         {"models", std::move(models_json)},
         {"loading_models", std::move(loading_models_json)}});
  }

  void handle_metrics(httplib::Response &res) const {
    const auto all_models = host_->models();
    const auto phys_bytes = current_phys_footprint_bytes();

    struct PerModelSnapshot {
      std::shared_ptr<ModelInstance> model;
      RouterMetricsSnapshot snap;
      std::uint64_t resident_bytes = 0;
    };
    std::vector<PerModelSnapshot> per_model;
    per_model.reserve(all_models.size());

    RouterMetricsSnapshot agg{};
    agg.capacity.max_concurrency = 0;
    for (const auto &m : all_models) {
      RouterMetricsSnapshot snap;
      std::uint64_t res_bytes = 0;
      try {
        snap = m->router->metrics_snapshot();
      } catch (...) {
        snap.backend_healthy = false;
        snap.capacity.accepting = false;
      }
      try {
        res_bytes = m->router->resident_memory_bytes();
      } catch (...) {
      }
      agg.requests_total += snap.requests_total;
      agg.requests_succeeded += snap.requests_succeeded;
      agg.requests_failed += snap.requests_failed;
      agg.requests_cancelled += snap.requests_cancelled;
      agg.active_requests += snap.active_requests;
      agg.generated_tokens_total += snap.generated_tokens_total;
      agg.prompt_tokens_total += snap.prompt_tokens_total;
      agg.uncached_prompt_tokens_total += snap.uncached_prompt_tokens_total;
      agg.active_prompt_seconds_total += snap.active_prompt_seconds_total;
      agg.active_generation_seconds_total +=
          snap.active_generation_seconds_total;
      if (snap.last_prompt_update_seq > agg.last_prompt_update_seq) {
        agg.last_prompt_update_seq = snap.last_prompt_update_seq;
        agg.last_prompt_tps = snap.last_prompt_tps;
      }
      if (snap.last_generation_update_seq > agg.last_generation_update_seq) {
        agg.last_generation_update_seq = snap.last_generation_update_seq;
        agg.last_generation_tps = snap.last_generation_tps;
      }
      agg.capacity.queued_requests += snap.capacity.queued_requests;
      agg.capacity.max_concurrency += snap.backend_healthy
                                          ? snap.capacity.max_concurrency
                                          : m->max_concurrency;
      agg.engine_stats.emitted_tokens += snap.engine_stats.emitted_tokens;
      agg.engine_stats.prefix_hits += snap.engine_stats.prefix_hits;
      agg.engine_stats.prefix_partial_hits +=
          snap.engine_stats.prefix_partial_hits;
      agg.engine_stats.prefix_misses += snap.engine_stats.prefix_misses;
      agg.engine_stats.prefix_evictions += snap.engine_stats.prefix_evictions;
      agg.engine_stats.prefix_restored_tokens +=
          snap.engine_stats.prefix_restored_tokens;
      agg.engine_stats.spec_rounds += snap.engine_stats.spec_rounds;
      agg.engine_stats.spec_proposal_tokens +=
          snap.engine_stats.spec_proposal_tokens;
      agg.engine_stats.spec_accepted_tokens +=
          snap.engine_stats.spec_accepted_tokens;
      agg.engine_stats.prefill_w4a8_tokens +=
          snap.engine_stats.prefill_w4a8_tokens;
      agg.engine_stats.prefill_w4a4_tokens +=
          snap.engine_stats.prefill_w4a4_tokens;
      agg.engine_stats.prefill_sage2_tokens +=
          snap.engine_stats.prefill_sage2_tokens;
      agg.engine_stats.prefill_minference_blocks_skipped +=
          snap.engine_stats.prefill_minference_blocks_skipped;
      agg.engine_stats.prefill_minference_blocks_total +=
          snap.engine_stats.prefill_minference_blocks_total;
      agg.engine_stats.prefill_cache_blend_hit_tokens +=
          snap.engine_stats.prefill_cache_blend_hit_tokens;
      agg.engine_stats.prefill_cache_blend_recomputed_tokens +=
          snap.engine_stats.prefill_cache_blend_recomputed_tokens;
      agg.engine_stats.prefill_ane_offload_tokens +=
          snap.engine_stats.prefill_ane_offload_tokens;
      agg.engine_stats.prefill_ane_fallback_tokens +=
          snap.engine_stats.prefill_ane_fallback_tokens;
      agg.engine_stats.kv_active_pages += snap.engine_stats.kv_active_pages;
      agg.engine_stats.kv_evicted_pages_total +=
          snap.engine_stats.kv_evicted_pages_total;
      agg.engine_stats.kvmem_offloaded_bytes +=
          snap.engine_stats.kvmem_offloaded_bytes;
      agg.engine_stats.kvmem_recalled_pages_total +=
          snap.engine_stats.kvmem_recalled_pages_total;
      agg.engine_stats.kvmem_session_restores_total +=
          snap.engine_stats.kvmem_session_restores_total;
      agg.engine_stats.kv_physical_pool_pages +=
          snap.engine_stats.kv_physical_pool_pages;
      agg.engine_stats.kv_logical_max_pages +=
          snap.engine_stats.kv_logical_max_pages;
      per_model.push_back(PerModelSnapshot{
          .model = m,
          .snap = std::move(snap),
          .resident_bytes = res_bytes,
      });
    }

    std::ostringstream oss;
    oss << "# HELP ninfer_metal_requests_total Total inference requests "
           "submitted.\n"
        << "# TYPE ninfer_metal_requests_total counter\n"
        << "ninfer_metal_requests_total " << agg.requests_total << "\n"
        << "# HELP ninfer_metal_requests_succeeded_total Total completed "
           "requests.\n"
        << "# TYPE ninfer_metal_requests_succeeded_total counter\n"
        << "ninfer_metal_requests_succeeded_total " << agg.requests_succeeded
        << "\n"
        << "# HELP ninfer_metal_requests_failed_total Total failed requests.\n"
        << "# TYPE ninfer_metal_requests_failed_total counter\n"
        << "ninfer_metal_requests_failed_total " << agg.requests_failed << "\n"
        << "# HELP ninfer_metal_requests_cancelled_total Total cancelled "
           "requests.\n"
        << "# TYPE ninfer_metal_requests_cancelled_total counter\n"
        << "ninfer_metal_requests_cancelled_total " << agg.requests_cancelled
        << "\n"
        << "# HELP ninfer_metal_active_requests Current in-flight requests.\n"
        << "# TYPE ninfer_metal_active_requests gauge\n"
        << "ninfer_metal_active_requests " << agg.active_requests << "\n"
        << "# HELP ninfer_metal_queued_requests Current queued requests in "
           "engine.\n"
        << "# TYPE ninfer_metal_queued_requests gauge\n"
        << "ninfer_metal_queued_requests " << agg.capacity.queued_requests
        << "\n"
        << "# HELP ninfer_metal_max_concurrency Configured max concurrent "
           "slots.\n"
        << "# TYPE ninfer_metal_max_concurrency gauge\n"
        << "ninfer_metal_max_concurrency " << agg.capacity.max_concurrency
        << "\n"
        << "# HELP ninfer_metal_generated_tokens_total Total generated tokens "
           "delivered.\n"
        << "# TYPE ninfer_metal_generated_tokens_total counter\n"
        << "ninfer_metal_generated_tokens_total " << agg.generated_tokens_total
        << "\n"
        << "# HELP ninfer_metal_prompt_tokens_total Total prompt tokens "
           "processed.\n"
        << "# TYPE ninfer_metal_prompt_tokens_total counter\n"
        << "ninfer_metal_prompt_tokens_total " << agg.prompt_tokens_total
        << "\n"
        << "# HELP ninfer_metal_uncached_prompt_tokens_total Total uncached "
           "prompt tokens processed.\n"
        << "# TYPE ninfer_metal_uncached_prompt_tokens_total counter\n"
        << "ninfer_metal_uncached_prompt_tokens_total "
        << agg.uncached_prompt_tokens_total << "\n"
        << "# HELP ninfer_metal_active_prompt_seconds_total Cumulative active "
           "prefill seconds across requests.\n"
        << "# TYPE ninfer_metal_active_prompt_seconds_total counter\n"
        << "ninfer_metal_active_prompt_seconds_total "
        << format_prometheus_double(agg.active_prompt_seconds_total) << "\n"
        << "# HELP ninfer_metal_active_generation_seconds_total Cumulative "
           "active generation seconds across requests.\n"
        << "# TYPE ninfer_metal_active_generation_seconds_total counter\n"
        << "ninfer_metal_active_generation_seconds_total "
        << format_prometheus_double(agg.active_generation_seconds_total) << "\n"
        << "# HELP ninfer_metal_last_prompt_tps Uncached prompt tokens/sec of "
           "the most recent completed request.\n"
        << "# TYPE ninfer_metal_last_prompt_tps gauge\n"
        << "ninfer_metal_last_prompt_tps "
        << format_prometheus_double(agg.last_prompt_tps) << "\n"
        << "# HELP ninfer_metal_last_generation_tps Token generation "
           "tokens/sec of the most recent completed request.\n"
        << "# TYPE ninfer_metal_last_generation_tps gauge\n"
        << "ninfer_metal_last_generation_tps "
        << format_prometheus_double(agg.last_generation_tps) << "\n"
        << "# HELP ninfer_metal_engine_emitted_tokens_total Total tokens "
           "emitted by engine.\n"
        << "# TYPE ninfer_metal_engine_emitted_tokens_total counter\n"
        << "ninfer_metal_engine_emitted_tokens_total "
        << agg.engine_stats.emitted_tokens << "\n"
        << "# HELP ninfer_metal_prefix_cache_hits_total Prefix cache full "
           "hits.\n"
        << "# TYPE ninfer_metal_prefix_cache_hits_total counter\n"
        << "ninfer_metal_prefix_cache_hits_total "
        << agg.engine_stats.prefix_hits << "\n"
        << "# HELP ninfer_metal_prefix_cache_partial_hits_total Prefix cache "
           "partial hits.\n"
        << "# TYPE ninfer_metal_prefix_cache_partial_hits_total counter\n"
        << "ninfer_metal_prefix_cache_partial_hits_total "
        << agg.engine_stats.prefix_partial_hits << "\n"
        << "# HELP ninfer_metal_prefix_cache_misses_total Prefix cache "
           "misses.\n"
        << "# TYPE ninfer_metal_prefix_cache_misses_total counter\n"
        << "ninfer_metal_prefix_cache_misses_total "
        << agg.engine_stats.prefix_misses << "\n"
        << "# HELP ninfer_metal_prefix_cache_evictions_total Prefix cache "
           "evictions.\n"
        << "# TYPE ninfer_metal_prefix_cache_evictions_total counter\n"
        << "ninfer_metal_prefix_cache_evictions_total "
        << agg.engine_stats.prefix_evictions << "\n"
        << "# HELP ninfer_metal_prefix_cache_restored_tokens_total Total "
           "tokens restored from prefix cache.\n"
        << "# TYPE ninfer_metal_prefix_cache_restored_tokens_total counter\n"
        << "ninfer_metal_prefix_cache_restored_tokens_total "
        << agg.engine_stats.prefix_restored_tokens << "\n"
        << "# HELP ninfer_metal_spec_rounds_total Speculative decoding "
           "rounds.\n"
        << "# TYPE ninfer_metal_spec_rounds_total counter\n"
        << "ninfer_metal_spec_rounds_total " << agg.engine_stats.spec_rounds
        << "\n"
        << "# HELP ninfer_metal_spec_proposal_tokens_total Speculative "
           "proposed tokens.\n"
        << "# TYPE ninfer_metal_spec_proposal_tokens_total counter\n"
        << "ninfer_metal_spec_proposal_tokens_total "
        << agg.engine_stats.spec_proposal_tokens << "\n"
        << "# HELP ninfer_metal_spec_accepted_tokens_total Speculative "
           "accepted tokens.\n"
        << "# TYPE ninfer_metal_spec_accepted_tokens_total counter\n"
        << "ninfer_metal_spec_accepted_tokens_total "
        << agg.engine_stats.spec_accepted_tokens << "\n"
        << "# HELP ninfer_metal_prefill_w4a8_tokens_total Prefill tokens executed with W4A8.\n"
        << "# TYPE ninfer_metal_prefill_w4a8_tokens_total counter\n"
        << "ninfer_metal_prefill_w4a8_tokens_total "
        << agg.engine_stats.prefill_w4a8_tokens << "\n"
        << "# HELP ninfer_metal_prefill_w4a4_tokens_total Prefill tokens executed with native W4A4.\n"
        << "# TYPE ninfer_metal_prefill_w4a4_tokens_total counter\n"
        << "ninfer_metal_prefill_w4a4_tokens_total "
        << agg.engine_stats.prefill_w4a4_tokens << "\n"
        << "# HELP ninfer_metal_prefill_sage2_tokens_total Prefill tokens executed with Sage2.\n"
        << "# TYPE ninfer_metal_prefill_sage2_tokens_total counter\n"
        << "ninfer_metal_prefill_sage2_tokens_total "
        << agg.engine_stats.prefill_sage2_tokens << "\n"
        << "# HELP ninfer_metal_prefill_minference_blocks_skipped_total KV blocks skipped by MInference.\n"
        << "# TYPE ninfer_metal_prefill_minference_blocks_skipped_total counter\n"
        << "ninfer_metal_prefill_minference_blocks_skipped_total "
        << agg.engine_stats.prefill_minference_blocks_skipped << "\n"
        << "# HELP ninfer_metal_prefill_minference_blocks_total Total MInference candidate KV blocks.\n"
        << "# TYPE ninfer_metal_prefill_minference_blocks_total counter\n"
        << "ninfer_metal_prefill_minference_blocks_total "
        << agg.engine_stats.prefill_minference_blocks_total << "\n"
        << "# HELP ninfer_metal_prefill_cache_blend_hit_tokens_total Tokens matched by CacheBlend.\n"
        << "# TYPE ninfer_metal_prefill_cache_blend_hit_tokens_total counter\n"
        << "ninfer_metal_prefill_cache_blend_hit_tokens_total "
        << agg.engine_stats.prefill_cache_blend_hit_tokens << "\n"
        << "# HELP ninfer_metal_prefill_cache_blend_recomputed_tokens_total Tokens recomputed by CacheBlend.\n"
        << "# TYPE ninfer_metal_prefill_cache_blend_recomputed_tokens_total counter\n"
        << "ninfer_metal_prefill_cache_blend_recomputed_tokens_total "
        << agg.engine_stats.prefill_cache_blend_recomputed_tokens << "\n"
        << "# HELP ninfer_metal_prefill_ane_offload_tokens_total Tokens co-executed with Dual-ANE.\n"
        << "# TYPE ninfer_metal_prefill_ane_offload_tokens_total counter\n"
        << "ninfer_metal_prefill_ane_offload_tokens_total "
        << agg.engine_stats.prefill_ane_offload_tokens << "\n"
        << "# HELP ninfer_metal_prefill_ane_fallback_tokens_total Tokens executed on GPU fallback while ANE offload enabled.\n"
        << "# TYPE ninfer_metal_prefill_ane_fallback_tokens_total counter\n"
        << "ninfer_metal_prefill_ane_fallback_tokens_total "
        << agg.engine_stats.prefill_ane_fallback_tokens << "\n"
        << "# HELP ninfer_metal_kv_active_pages Current active KV pages across loaded models.\n"
        << "# TYPE ninfer_metal_kv_active_pages gauge\n"
        << "ninfer_metal_kv_active_pages "
        << agg.engine_stats.kv_active_pages << "\n"
        << "# HELP ninfer_metal_kv_evicted_pages_total Total KV pages evicted by ActKV-Lite.\n"
        << "# TYPE ninfer_metal_kv_evicted_pages_total counter\n"
        << "ninfer_metal_kv_evicted_pages_total "
        << agg.engine_stats.kv_evicted_pages_total << "\n"
        << "# HELP ninfer_metal_kvmem_offloaded_bytes Current NVMe bytes offloaded by KVMem.\n"
        << "# TYPE ninfer_metal_kvmem_offloaded_bytes gauge\n"
        << "ninfer_metal_kvmem_offloaded_bytes "
        << agg.engine_stats.kvmem_offloaded_bytes << "\n"
        << "# HELP ninfer_metal_kvmem_recalled_pages_total Total cold KV pages recalled from NVMe into UMA.\n"
        << "# TYPE ninfer_metal_kvmem_recalled_pages_total counter\n"
        << "ninfer_metal_kvmem_recalled_pages_total "
        << agg.engine_stats.kvmem_recalled_pages_total << "\n"
        << "# HELP ninfer_metal_kvmem_session_restores_total Total KVMem session checkpoints restored from NVMe.\n"
        << "# TYPE ninfer_metal_kvmem_session_restores_total counter\n"
        << "ninfer_metal_kvmem_session_restores_total "
        << agg.engine_stats.kvmem_session_restores_total << "\n"
        << "# HELP ninfer_metal_kv_physical_pool_pages Total physical UMA KV pool pages allocated across loaded models.\n"
        << "# TYPE ninfer_metal_kv_physical_pool_pages gauge\n"
        << "ninfer_metal_kv_physical_pool_pages "
        << agg.engine_stats.kv_physical_pool_pages << "\n"
        << "# HELP ninfer_metal_kv_logical_max_pages Total logical max-context KV pages configured across loaded models.\n"
        << "# TYPE ninfer_metal_kv_logical_max_pages gauge\n"
        << "ninfer_metal_kv_logical_max_pages "
        << agg.engine_stats.kv_logical_max_pages << "\n"
        << "# HELP ninfer_metal_phys_footprint_bytes Process physical memory "
           "footprint in bytes.\n"
        << "# TYPE ninfer_metal_phys_footprint_bytes gauge\n"
        << "ninfer_metal_phys_footprint_bytes " << phys_bytes << "\n"
        << "# HELP ninfer_metal_loaded_models Number of loaded models hosted "
           "on this server.\n"
        << "# TYPE ninfer_metal_loaded_models gauge\n"
        << "ninfer_metal_loaded_models " << per_model.size() << "\n"
        << "# HELP ninfer_metal_gpu_contended Whether 2+ models are actively "
           "contending for GPU.\n"
        << "# TYPE ninfer_metal_gpu_contended gauge\n"
        << "ninfer_metal_gpu_contended " << (host_->is_gpu_contended() ? 1 : 0)
        << "\n"
        << "# HELP ninfer_metal_memory_budget_bytes Configured server UMA "
           "memory budget in bytes.\n"
        << "# TYPE ninfer_metal_memory_budget_bytes gauge\n"
        << "ninfer_metal_memory_budget_bytes "
        << host_->total_memory_budget_bytes() << "\n";

    // Per-model labeled Prometheus metrics
    oss << "# HELP ninfer_metal_model_requests_total Total inference requests "
           "per model.\n"
        << "# TYPE ninfer_metal_model_requests_total counter\n";
    for (const auto &entry : per_model) {
      const std::string labels =
          "model=\"" + escape_prometheus_label(entry.model->id) +
          "\",provider=\"" +
          escape_prometheus_label(entry.model->provider_id) +
          "\",backend_mode=\"" +
          escape_prometheus_label(entry.model->backend_mode) + "\"";
      oss << "ninfer_metal_model_requests_total{" << labels << "} "
          << entry.snap.requests_total << "\n";
    }
    oss << "# HELP ninfer_metal_model_active_requests Current in-flight "
           "requests per model.\n"
        << "# TYPE ninfer_metal_model_active_requests gauge\n";
    for (const auto &entry : per_model) {
      const std::string labels =
          "model=\"" + escape_prometheus_label(entry.model->id) +
          "\",provider=\"" +
          escape_prometheus_label(entry.model->provider_id) +
          "\",backend_mode=\"" +
          escape_prometheus_label(entry.model->backend_mode) + "\"";
      oss << "ninfer_metal_model_active_requests{" << labels << "} "
          << entry.snap.active_requests << "\n";
    }
    oss << "# HELP ninfer_metal_model_generated_tokens_total Total generated "
           "tokens per model.\n"
        << "# TYPE ninfer_metal_model_generated_tokens_total counter\n";
    for (const auto &entry : per_model) {
      const std::string labels =
          "model=\"" + escape_prometheus_label(entry.model->id) +
          "\",provider=\"" +
          escape_prometheus_label(entry.model->provider_id) +
          "\",backend_mode=\"" +
          escape_prometheus_label(entry.model->backend_mode) + "\"";
      oss << "ninfer_metal_model_generated_tokens_total{" << labels << "} "
          << entry.snap.generated_tokens_total << "\n";
    }
    oss << "# HELP ninfer_metal_model_resident_memory_bytes Resident UMA "
           "footprint per model.\n"
        << "# TYPE ninfer_metal_model_resident_memory_bytes gauge\n";
    for (const auto &entry : per_model) {
      const std::string labels =
          "model=\"" + escape_prometheus_label(entry.model->id) +
          "\",provider=\"" +
          escape_prometheus_label(entry.model->provider_id) +
          "\",backend_mode=\"" +
          escape_prometheus_label(entry.model->backend_mode) + "\"";
      oss << "ninfer_metal_model_resident_memory_bytes{" << labels << "} "
          << entry.resident_bytes << "\n";
    }
    oss << "# HELP ninfer_metal_model_healthy Whether the model backend is "
           "healthy (1) or faulted (0).\n"
        << "# TYPE ninfer_metal_model_healthy gauge\n";
    for (const auto &entry : per_model) {
      const std::string labels =
          "model=\"" + escape_prometheus_label(entry.model->id) +
          "\",provider=\"" +
          escape_prometheus_label(entry.model->provider_id) +
          "\",backend_mode=\"" +
          escape_prometheus_label(entry.model->backend_mode) + "\"";
      oss << "ninfer_metal_model_healthy{" << labels << "} "
          << (entry.snap.backend_healthy ? 1 : 0) << "\n";
    }
    oss << "# HELP ninfer_metal_model_kv_accel_active Whether KV acceleration "
           "is active (1) or inactive (0) per model.\n"
        << "# TYPE ninfer_metal_model_kv_accel_active gauge\n";
    for (const auto &entry : per_model) {
      const std::string configured_mode =
          entry.model->configured_kv_accel_mode.has_value()
              ? std::string(
                    kv_accel_mode_to_string(*entry.model->configured_kv_accel_mode))
              : (entry.snap.engine_stats.kv_accel_mode.empty()
                     ? std::string("off")
                     : entry.snap.engine_stats.kv_accel_mode);
      const std::string effective_mode =
          entry.snap.engine_stats.kv_accel_mode_effective.empty()
              ? std::string("off")
              : entry.snap.engine_stats.kv_accel_mode_effective;
      const std::string labels =
          "model=\"" + escape_prometheus_label(entry.model->id) +
          "\",provider=\"" +
          escape_prometheus_label(entry.model->provider_id) +
          "\",backend_mode=\"" +
          escape_prometheus_label(entry.model->backend_mode) +
          "\",kv_arch_adapter=\"" +
          escape_prometheus_label(entry.snap.engine_stats.kv_arch_adapter) +
          "\",kv_accel_mode=\"" + escape_prometheus_label(configured_mode) +
          "\",kv_accel_mode_effective=\"" +
          escape_prometheus_label(effective_mode) + "\"";
      oss << "ninfer_metal_model_kv_accel_active{" << labels << "} "
          << (entry.snap.engine_stats.kv_accel_active ? 1 : 0) << "\n";
    }
    oss << "# HELP ninfer_metal_model_kv_active_pages Current active KV pages "
           "per model.\n"
        << "# TYPE ninfer_metal_model_kv_active_pages gauge\n";
    for (const auto &entry : per_model) {
      const std::string labels =
          "model=\"" + escape_prometheus_label(entry.model->id) +
          "\",provider=\"" +
          escape_prometheus_label(entry.model->provider_id) +
          "\",backend_mode=\"" +
          escape_prometheus_label(entry.model->backend_mode) + "\"";
      oss << "ninfer_metal_model_kv_active_pages{" << labels << "} "
          << entry.snap.engine_stats.kv_active_pages << "\n";
    }
    oss << "# HELP ninfer_metal_model_kv_evicted_pages_total Total KV pages "
           "evicted by ActKV-Lite per model.\n"
        << "# TYPE ninfer_metal_model_kv_evicted_pages_total counter\n";
    for (const auto &entry : per_model) {
      const std::string labels =
          "model=\"" + escape_prometheus_label(entry.model->id) +
          "\",provider=\"" +
          escape_prometheus_label(entry.model->provider_id) +
          "\",backend_mode=\"" +
          escape_prometheus_label(entry.model->backend_mode) + "\"";
      oss << "ninfer_metal_model_kv_evicted_pages_total{" << labels << "} "
          << entry.snap.engine_stats.kv_evicted_pages_total << "\n";
    }
    oss << "# HELP ninfer_metal_model_kvmem_offloaded_bytes Current NVMe "
           "bytes offloaded by KVMem per model.\n"
        << "# TYPE ninfer_metal_model_kvmem_offloaded_bytes gauge\n";
    for (const auto &entry : per_model) {
      const std::string labels =
          "model=\"" + escape_prometheus_label(entry.model->id) +
          "\",provider=\"" +
          escape_prometheus_label(entry.model->provider_id) +
          "\",backend_mode=\"" +
          escape_prometheus_label(entry.model->backend_mode) + "\"";
      oss << "ninfer_metal_model_kvmem_offloaded_bytes{" << labels << "} "
          << entry.snap.engine_stats.kvmem_offloaded_bytes << "\n";
    }
    oss << "# HELP ninfer_metal_model_kvmem_recalled_pages_total Total cold "
           "KV pages recalled from NVMe per model.\n"
        << "# TYPE ninfer_metal_model_kvmem_recalled_pages_total counter\n";
    for (const auto &entry : per_model) {
      const std::string labels =
          "model=\"" + escape_prometheus_label(entry.model->id) +
          "\",provider=\"" +
          escape_prometheus_label(entry.model->provider_id) +
          "\",backend_mode=\"" +
          escape_prometheus_label(entry.model->backend_mode) + "\"";
      oss << "ninfer_metal_model_kvmem_recalled_pages_total{" << labels << "} "
          << entry.snap.engine_stats.kvmem_recalled_pages_total << "\n";
    }
    oss << "# HELP ninfer_metal_model_kvmem_session_restores_total Total "
           "KVMem session checkpoints restored from NVMe per model.\n"
        << "# TYPE ninfer_metal_model_kvmem_session_restores_total counter\n";
    for (const auto &entry : per_model) {
      const std::string labels =
          "model=\"" + escape_prometheus_label(entry.model->id) +
          "\",provider=\"" +
          escape_prometheus_label(entry.model->provider_id) +
          "\",backend_mode=\"" +
          escape_prometheus_label(entry.model->backend_mode) + "\"";
      oss << "ninfer_metal_model_kvmem_session_restores_total{" << labels << "} "
          << entry.snap.engine_stats.kvmem_session_restores_total << "\n";
    }
    oss << "# HELP ninfer_metal_model_rope_yarn_active Whether YaRN RoPE "
           "scaling is currently active (1) or native lossless (0) per model.\n"
        << "# TYPE ninfer_metal_model_rope_yarn_active gauge\n";
    for (const auto &entry : per_model) {
      const std::string rope_mode =
          entry.model->configured_rope_scaling_mode.has_value()
              ? std::string(rope_scaling_mode_to_string(
                    *entry.model->configured_rope_scaling_mode))
              : (entry.snap.engine_stats.rope_scaling_mode.empty()
                     ? std::string("off")
                     : entry.snap.engine_stats.rope_scaling_mode);
      const std::string labels =
          "model=\"" + escape_prometheus_label(entry.model->id) +
          "\",provider=\"" +
          escape_prometheus_label(entry.model->provider_id) +
          "\",backend_mode=\"" +
          escape_prometheus_label(entry.model->backend_mode) +
          "\",rope_scaling_mode=\"" + escape_prometheus_label(rope_mode) + "\"";
      oss << "ninfer_metal_model_rope_yarn_active{" << labels << "} "
          << (entry.snap.engine_stats.rope_yarn_active ? 1 : 0) << "\n";
    }
    oss << "# HELP ninfer_metal_model_rope_yarn_factor_effective Effective "
           "YaRN RoPE scaling factor per model.\n"
        << "# TYPE ninfer_metal_model_rope_yarn_factor_effective gauge\n";
    for (const auto &entry : per_model) {
      const std::string rope_mode =
          entry.model->configured_rope_scaling_mode.has_value()
              ? std::string(rope_scaling_mode_to_string(
                    *entry.model->configured_rope_scaling_mode))
              : (entry.snap.engine_stats.rope_scaling_mode.empty()
                     ? std::string("off")
                     : entry.snap.engine_stats.rope_scaling_mode);
      const std::string labels =
          "model=\"" + escape_prometheus_label(entry.model->id) +
          "\",provider=\"" +
          escape_prometheus_label(entry.model->provider_id) +
          "\",backend_mode=\"" +
          escape_prometheus_label(entry.model->backend_mode) +
          "\",rope_scaling_mode=\"" + escape_prometheus_label(rope_mode) + "\"";
      oss << "ninfer_metal_model_rope_yarn_factor_effective{" << labels << "} "
          << entry.snap.engine_stats.rope_yarn_factor_effective << "\n";
    }
    oss << "# HELP ninfer_metal_model_kv_physical_pool_pages Physical UMA KV "
           "pool pages allocated per model.\n"
        << "# TYPE ninfer_metal_model_kv_physical_pool_pages gauge\n";
    for (const auto &entry : per_model) {
      const std::string labels =
          "model=\"" + escape_prometheus_label(entry.model->id) +
          "\",provider=\"" +
          escape_prometheus_label(entry.model->provider_id) +
          "\",backend_mode=\"" +
          escape_prometheus_label(entry.model->backend_mode) + "\"";
      oss << "ninfer_metal_model_kv_physical_pool_pages{" << labels << "} "
          << entry.snap.engine_stats.kv_physical_pool_pages << "\n";
    }
    oss << "# HELP ninfer_metal_model_kv_logical_max_pages Logical max-context "
           "KV pages configured per model.\n"
        << "# TYPE ninfer_metal_model_kv_logical_max_pages gauge\n";
    for (const auto &entry : per_model) {
      const std::string labels =
          "model=\"" + escape_prometheus_label(entry.model->id) +
          "\",provider=\"" +
          escape_prometheus_label(entry.model->provider_id) +
          "\",backend_mode=\"" +
          escape_prometheus_label(entry.model->backend_mode) + "\"";
      oss << "ninfer_metal_model_kv_logical_max_pages{" << labels << "} "
          << entry.snap.engine_stats.kv_logical_max_pages << "\n";
    }

    res.status = 200;
    res.set_content(oss.str(), "text/plain; version=0.0.4; charset=utf-8");
  }

  void handle_chat_completions(const httplib::Request &req,
                               httplib::Response &res) {
    Json body;
    try {
      body = Json::parse(req.body);
    } catch (const Json::exception &err) {
      write_openai_error(res, 400,
                         std::string("Invalid JSON body: ") + err.what(),
                         "invalid_request_error", "invalid_json");
      return;
    }
    if (!body.is_object()) {
      write_openai_error(res, 400, "Request body must be a JSON object",
                         "invalid_request_error");
      return;
    }
    if (body.contains("model") && body.at("model").is_string() &&
        to_lower_ascii(body.at("model").get<std::string>()) == "markitdown") {
      proxy_to_aux(req, res, "/v1/chat/completions", false);
      return;
    }
    const auto target = resolve_target_model(body, res);
    if (target == nullptr) {
      return;
    }
    host_->touch_model_activity(target->id);
    apply_generation_defaults(body, target->generation_defaults);
    if (!body.contains("messages") || !body.at("messages").is_array() ||
        body.at("messages").empty()) {
      write_openai_error(res, 400, "messages must be a non-empty JSON array",
                         "invalid_request_error", "missing_messages");
      return;
    }
    if (const std::string bad_media =
            find_unsupported_media_part_type(body.at("messages"));
        !bad_media.empty()) {
      write_openai_error(
          res, 400,
          "multimodal media content part '" + bad_media +
              "' is not supported by text-only MIV runtime",
          "invalid_request_error", "unsupported_content_part");
      return;
    }
    if (messages_contain_file_parts(body.at("messages"))) {
      int aux_status = 0;
      std::string aux_body, aux_ct;
      if (!aux_post_json("/internal/markitdown/preprocess",
                         {{"messages", body.at("messages")}}, aux_status,
                         aux_body, aux_ct, 120)) {
        write_openai_error(
            res, 503,
            "MarkItDown file preprocessing requires auxiliary service",
            "server_error", "markitdown_unavailable");
        return;
      }
      if (aux_status < 200 || aux_status >= 300) {
        res.status = aux_status;
        res.set_content(aux_body, aux_ct);
        return;
      }
      auto converted = Json::parse(aux_body, nullptr, false);
      if (converted.is_object() && converted.contains("messages") &&
          converted.at("messages").is_array()) {
        body["messages"] = std::move(converted["messages"]);
      }
    }
    if (body.contains("n") && !body.at("n").is_null()) {
      if (!body.at("n").is_number_integer() ||
          body.at("n").get<std::int64_t>() != 1) {
        write_openai_error(res, 400, "Only n=1 is supported",
                           "invalid_request_error", "unsupported_n");
        return;
      }
    }

    bool stream = false;
    bool include_usage = false;
    SamplingSpec sampling;
    std::vector<std::string> stop_strings;
    ChatRenderResult rendered;
    std::vector<std::int32_t> prompt_tokens;
    std::int32_t max_new_tokens = 1;
    std::optional<ThinkingBudget> thinking_budget;
    OutputParserOptions parser_opts;

    try {
      stream = parse_stream_flag(body);
      include_usage = parse_include_usage(body);
      sampling = parse_sampling_spec(body);
      stop_strings = parse_stop_strings(body);

      const auto tool_choice = body.find("tool_choice");
      const bool tools_enabled =
          tool_choice == body.end() || *tool_choice != "none";
      Json tools = Json();
      if (body.contains("tools") && !body.at("tools").is_null()) {
        if (!body.at("tools").is_array()) {
          throw std::invalid_argument("tools must be an array");
        }
        tools = body.at("tools");
      }
      if (tools_enabled && aux_enabled()) {
        merge_aux_mcp_tools_openai(tools);
      }

      Json extra_kwargs = Json::object();
      if (body.contains("chat_template_kwargs") &&
          !body.at("chat_template_kwargs").is_null()) {
        if (!body.at("chat_template_kwargs").is_object()) {
          throw std::invalid_argument("chat_template_kwargs must be an object");
        }
        extra_kwargs = body.at("chat_template_kwargs");
      }
      if (body.contains("thinking") && !body.at("thinking").is_null()) {
        if (!body.at("thinking").is_object()) {
          throw std::invalid_argument("thinking must be an object");
        }
        const auto &th = body.at("thinking");
        if (th.contains("type") && !th.at("type").is_null()) {
          if (!th.at("type").is_string()) {
            throw std::invalid_argument("thinking.type must be a string");
          }
          const std::string ttype = trim_and_lower_ascii(
              th.at("type").get_ref<const std::string &>());
          if (ttype == "enabled" || ttype == "adaptive") {
            extra_kwargs["enable_thinking"] = true;
            if (th.contains("budget_tokens") &&
                !th.at("budget_tokens").is_null()) {
              body["thinking_budget"] = th.at("budget_tokens");
            }
          } else if (ttype == "disabled") {
            extra_kwargs["enable_thinking"] = false;
          }
        } else if (th.contains("budget_tokens") &&
                   !th.at("budget_tokens").is_null()) {
          body["thinking_budget"] = th.at("budget_tokens");
        }
      }
      if (body.contains("enable_thinking") &&
          !body.at("enable_thinking").is_null()) {
        if (!body.at("enable_thinking").is_boolean()) {
          throw std::invalid_argument("enable_thinking must be a boolean");
        }
        extra_kwargs["enable_thinking"] = body.at("enable_thinking");
      }
      if (body.contains("reasoning") && !body.at("reasoning").is_null()) {
        if (!body.at("reasoning").is_object()) {
          throw std::invalid_argument("reasoning must be an object");
        }
        const auto &reasoning = body.at("reasoning");
        if (reasoning.contains("effort") && !reasoning.at("effort").is_null()) {
          extra_kwargs["reasoning_effort"] = reasoning.at("effort");
        }
      }
      if (body.contains("reasoning_effort") &&
          !body.at("reasoning_effort").is_null()) {
        extra_kwargs["reasoning_effort"] = body.at("reasoning_effort");
      }
      normalize_thinking_and_effort_kwargs(
          resolve_thinking_capabilities(*target), extra_kwargs);
      if (!tools_enabled) {
        tools = nullptr;
        extra_kwargs.erase("tools");
      }

      const Json normalized_msgs =
          normalize_system_messages_for_template(body.at("messages"));
      rendered = target->chat_template->render(normalized_msgs, tools,
                                               extra_kwargs, true);

      auto encoded = target->tokenizer->encode_with_boundaries(
          rendered.prompt_text, {}, {}, rendered.literal_spans);
      if (encoded.input_ids.empty()) {
        throw std::invalid_argument("rendered prompt produced zero tokens");
      }
      prompt_tokens.reserve(encoded.input_ids.size());
      for (const int id : encoded.input_ids) {
        prompt_tokens.push_back(static_cast<std::int32_t>(id));
      }

      max_new_tokens = parse_max_new_tokens(body, prompt_tokens.size(),
                                            target->max_context, 2048);
      thinking_budget = parse_thinking_budget(body, *target->tokenizer,
                                              prompt_tokens);

      parser_opts.enable_thinking_split = true;
      parser_opts.initial_in_thinking = rendered.prompt_opens_think;
      parser_opts.enable_tool_parsing = tools_enabled;
      parser_opts.stop_strings = std::move(stop_strings);
      parser_opts.tool_param_types = extract_tool_param_types(tools);
    } catch (const std::invalid_argument &err) {
      write_openai_error(res, 400, err.what(), "invalid_request_error");
      return;
    } catch (const std::exception &err) {
      write_openai_error(res, 400, err.what(), "invalid_request_error");
      return;
    }

    const std::uint64_t seq =
        next_completion_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string completion_id = "chatcmpl-" + std::to_string(seq);
    const std::int64_t created = unix_timestamp_now();
    const std::size_t prompt_token_count = prompt_tokens.size();
    parser_opts.tool_call_id_prefix = "call_" + std::to_string(seq) + "_";

    SubmitRequest submit_req;
    submit_req.prompt_tokens = std::move(prompt_tokens);
    submit_req.max_new_tokens = max_new_tokens;
    submit_req.sampling = sampling;
    submit_req.thinking_budget = std::move(thinking_budget);

    std::shared_ptr<RequestStream> req_stream;
    try {
      req_stream = std::make_shared<RequestStream>(
          target->router->submit(std::move(submit_req)));
    } catch (const std::invalid_argument &err) {
      write_openai_error(res, 400, err.what(), "invalid_request_error");
      return;
    } catch (const std::exception &err) {
      write_openai_error(res, 503, err.what(), "server_error", "overloaded");
      return;
    }

    const auto start_tp = std::chrono::steady_clock::now();

    if (!stream) {
      OutputParser parser(std::move(parser_opts));
      std::string reasoning_acc;
      std::string content_acc;
      std::vector<ParsedToolCall> tool_calls_acc;
      std::size_t completion_tokens = 0;
      std::string backend_finish_reason;
      std::optional<RequestStats> request_stats;
      std::string error_msg;
      bool failed = false;
      bool saw_first_token = false;
      auto first_token_tp = start_tp;

      while (auto ev = req_stream->next_event()) {
        if (ev->kind == EventKind::tokens) {
          if (!saw_first_token && !ev->tokens.empty()) {
            saw_first_token = true;
            first_token_tp = std::chrono::steady_clock::now();
          }
          for (const std::int32_t tok : ev->tokens) {
            ++completion_tokens;
            const auto bytes =
                safe_decode_token_bytes(*target->tokenizer, tok);
            if (bytes.empty()) {
              continue;
            }
            auto delta = parser.feed_bytes(bytes);
            reasoning_acc.append(delta.reasoning);
            content_acc.append(delta.content);
            for (auto &tc : delta.tool_calls) {
              tool_calls_acc.push_back(std::move(tc));
            }
            if (delta.stopped_by_string) {
              req_stream->cancel();
              break;
            }
          }
          if (parser.stopped_by_string()) {
            break;
          }
        } else {
          backend_finish_reason = ev->finish_reason;
          request_stats = std::move(ev->request_stats);
          if (ev->kind == EventKind::failed) {
            failed = true;
            error_msg = ev->error.empty() ? "engine generation failed"
                                          : ev->error;
          }
          break;
        }
      }

      if (failed) {
        write_openai_error(res, 500, error_msg, "server_error");
        return;
      }

      {
        auto tail = parser.finish();
        reasoning_acc.append(tail.reasoning);
        content_acc.append(tail.content);
        for (auto &tc : tail.tool_calls) {
          tool_calls_acc.push_back(std::move(tc));
        }
      }

      const auto end_tp = std::chrono::steady_clock::now();
      const double prompt_ms =
          saw_first_token
              ? std::chrono::duration<double, std::milli>(first_token_tp -
                                                          start_tp)
                    .count()
              : std::chrono::duration<double, std::milli>(end_tp - start_tp)
                    .count();
      const double predicted_ms =
          saw_first_token
              ? std::chrono::duration<double, std::milli>(end_tp -
                                                          first_token_tp)
                    .count()
              : 0.0;
      const double predicted_tps =
          predicted_ms > 0.0
              ? (static_cast<double>(completion_tokens) * 1000.0 / predicted_ms)
              : 0.0;

      const std::string finish_reason = resolve_finish_reason(
          backend_finish_reason, parser.stopped_by_string(),
          tool_calls_acc.size());

      Json message = {
          {"role", "assistant"},
          {"content", (!content_acc.empty() || tool_calls_acc.empty())
                          ? Json(content_acc)
                          : Json(nullptr)},
      };
      if (!reasoning_acc.empty()) {
        message["reasoning_content"] = reasoning_acc;
      }
      if (!tool_calls_acc.empty()) {
        Json tc_arr = Json::array();
        for (const auto &tc : tool_calls_acc) {
          tc_arr.push_back(format_tool_call_object(tc));
        }
        message["tool_calls"] = std::move(tc_arr);
      }

      Json response = {
          {"id", completion_id},
          {"object", "chat.completion"},
          {"created", created},
          {"model", target->id},
          {"choices",
           Json::array({{
               {"index", 0},
               {"message", std::move(message)},
               {"finish_reason", finish_reason},
           }})},
          {"usage", completion_usage(prompt_token_count, completion_tokens, request_stats)},
          {"timings",
           {
               {"prompt_ms", prompt_ms},
               {"predicted_ms", predicted_ms},
               {"predicted_per_second", predicted_tps},
           }},
      };
      write_json_response(res, 200, response);
      return;
    }

    // Streaming SSE response.
    res.set_header("Cache-Control", "no-cache");
    res.set_header("Connection", "keep-alive");
    res.set_header("X-Accel-Buffering", "no");

    auto tokenizer = target->tokenizer;
    const std::string model_name = target->id;

    res.set_chunked_content_provider(
        "text/event-stream; charset=utf-8",
        [req_stream = std::move(req_stream),
         tokenizer = std::move(tokenizer),
         parser_opts = std::move(parser_opts), completion_id, created,
         model_name, prompt_token_count,
         include_usage, keepalive_mode = config.sse_keepalive_mode](std::size_t /*offset*/, httplib::DataSink &sink) mutable {
          OutputParser parser(parser_opts);
          std::size_t completion_tokens = 0;
          std::string backend_finish_reason;
          std::optional<RequestStats> request_stats;
          std::string error_msg;
          bool failed = false;
          bool client_disconnected = false;

          const auto emit_delta = [&](const OutputDelta &delta) -> bool {
            if (!delta.reasoning.empty()) {
              Json chunk = {
                  {"id", completion_id},
                  {"object", "chat.completion.chunk"},
                  {"created", created},
                  {"model", model_name},
                  {"choices",
                   Json::array({{
                       {"index", 0},
                       {"delta", {{"reasoning_content", delta.reasoning}}},
                       {"finish_reason", nullptr},
                   }})},
              };
              if (!send_sse_json(sink, chunk)) {
                return false;
              }
            }
            if (!delta.content.empty()) {
              Json chunk = {
                  {"id", completion_id},
                  {"object", "chat.completion.chunk"},
                  {"created", created},
                  {"model", model_name},
                  {"choices",
                   Json::array({{
                       {"index", 0},
                       {"delta", {{"content", delta.content}}},
                       {"finish_reason", nullptr},
                   }})},
              };
              if (!send_sse_json(sink, chunk)) {
                return false;
              }
            }
            if (!delta.tool_calls.empty()) {
              Json tc_deltas = Json::array();
              for (const auto &tc : delta.tool_calls) {
                tc_deltas.push_back(format_tool_call_delta(tc));
              }
              Json chunk = {
                  {"id", completion_id},
                  {"object", "chat.completion.chunk"},
                  {"created", created},
                  {"model", model_name},
                  {"choices",
                   Json::array({{
                       {"index", 0},
                       {"delta", {{"tool_calls", std::move(tc_deltas)}}},
                       {"finish_reason", nullptr},
                   }})},
              };
              if (!send_sse_json(sink, chunk)) {
                return false;
              }
            }
            return true;
          };

          // Initial role delta per OpenAI SSE protocol.
          {
            Json init_chunk = {
                {"id", completion_id},
                {"object", "chat.completion.chunk"},
                {"created", created},
                {"model", model_name},
                {"choices",
                 Json::array({{
                     {"index", 0},
                     {"delta", {{"role", "assistant"}, {"content", ""}}},
                     {"finish_reason", nullptr},
                 }})},
            };
            if (!send_sse_json(sink, init_chunk)) {
              req_stream->cancel();
              return false;
            }
          }

          auto last_emit = std::chrono::steady_clock::now();
          TokenEvent ev;
          while (true) {
            const auto poll =
                req_stream->next_event_for(std::chrono::milliseconds(2000), ev);
            if (!sink.is_writable()) {
              client_disconnected = true;
              req_stream->cancel();
              break;
            }
            if (poll == RequestStream::PollStatus::Closed) {
              break;
            }
            if (poll == RequestStream::PollStatus::Timeout) {
              const auto now = std::chrono::steady_clock::now();
              if (keepalive_mode != "off" &&
                  now - last_emit >= std::chrono::seconds(10)) {
                bool ok = true;
                if (keepalive_mode == "comment") {
                  ok = send_sse_comment(sink);
                } else {
                  Json ping_chunk = {
                      {"id", completion_id},
                      {"object", "chat.completion.chunk"},
                      {"created", unix_timestamp_now()},
                      {"model", model_name},
                      {"choices",
                       Json::array({{
                           {"index", 0},
                           {"delta", {{"role", "assistant"}, {"content", ""}}},
                           {"finish_reason", nullptr},
                       }})},
                  };
                  ok = send_sse_json(sink, ping_chunk);
                }
                if (!ok) {
                  client_disconnected = true;
                  req_stream->cancel();
                  break;
                }
                last_emit = now;
              }
              continue;
            }
            last_emit = std::chrono::steady_clock::now();
            if (ev.kind == EventKind::tokens) {
              for (const std::int32_t tok : ev.tokens) {
                ++completion_tokens;
                const auto bytes = safe_decode_token_bytes(*tokenizer, tok);
                if (bytes.empty()) {
                  continue;
                }
                auto delta = parser.feed_bytes(bytes);
                if (!delta.empty() && !emit_delta(delta)) {
                  client_disconnected = true;
                  req_stream->cancel();
                  break;
                }
                if (delta.stopped_by_string) {
                  req_stream->cancel();
                  break;
                }
              }
              if (client_disconnected || parser.stopped_by_string()) {
                break;
              }
            } else {
              backend_finish_reason = ev.finish_reason;
              request_stats = std::move(ev.request_stats);
              if (ev.kind == EventKind::failed) {
                failed = true;
                error_msg = ev.error.empty() ? "engine generation failed"
                                             : ev.error;
              }
              break;
            }
          }

          if (!client_disconnected && failed) {
            (void)send_sse_json(
                sink, make_openai_error_json(error_msg, "server_error"));
          } else if (!client_disconnected) {
            auto tail = parser.finish();
            if (!tail.empty()) {
              (void)emit_delta(tail);
            }
            const std::string finish_reason = resolve_finish_reason(
                backend_finish_reason, parser.stopped_by_string(),
                parser.tool_call_count());

            Json final_chunk = {
                {"id", completion_id},
                {"object", "chat.completion.chunk"},
                {"created", created},
                {"model", model_name},
                {"choices",
                 Json::array({{
                     {"index", 0},
                     {"delta", Json::object()},
                     {"finish_reason", finish_reason},
                 }})},
            };
            (void)send_sse_json(sink, final_chunk);

            if (include_usage) {
              Json usage_chunk = {
                  {"id", completion_id},
                  {"object", "chat.completion.chunk"},
                  {"created", created},
                  {"model", model_name},
                  {"choices", Json::array()},
                  {"usage", completion_usage(prompt_token_count, completion_tokens, request_stats)},
              };
              (void)send_sse_json(sink, usage_chunk);
            }
            (void)send_sse_done(sink);
          }

          if (client_disconnected) {
            return false;
          }
          sink.done();
          return true;
        });
  }

  void handle_completions(const httplib::Request &req, httplib::Response &res) {
    Json body;
    try {
      body = Json::parse(req.body);
    } catch (const Json::exception &err) {
      write_openai_error(res, 400,
                         std::string("Invalid JSON body: ") + err.what(),
                         "invalid_request_error", "invalid_json");
      return;
    }
    if (!body.is_object()) {
      write_openai_error(res, 400, "Request body must be a JSON object",
                         "invalid_request_error");
      return;
    }
    const auto target = resolve_target_model(body, res);
    if (target == nullptr) {
      return;
    }
    apply_generation_defaults(body, target->generation_defaults);
    if (!body.contains("prompt") || body.at("prompt").is_null()) {
      write_openai_error(res, 400, "prompt is required",
                         "invalid_request_error", "missing_prompt");
      return;
    }

    bool stream = false;
    bool include_usage = false;
    bool echo = false;
    SamplingSpec sampling;
    std::vector<std::string> stop_strings;
    std::string prompt_text;
    std::vector<std::int32_t> prompt_tokens;
    std::int32_t max_new_tokens = 1;
    std::optional<ThinkingBudget> thinking_budget;

    try {
      stream = parse_stream_flag(body);
      include_usage = parse_include_usage(body);
      if (body.contains("echo") && !body.at("echo").is_null()) {
        if (!body.at("echo").is_boolean()) {
          throw std::invalid_argument("echo must be a boolean");
        }
        echo = body.at("echo").get<bool>();
      }
      sampling = parse_sampling_spec(body);
      stop_strings = parse_stop_strings(body);

      const auto &prompt_val = body.at("prompt");
      if (prompt_val.is_string()) {
        prompt_text = prompt_val.get<std::string>();
        const auto encoded = target->tokenizer->encode(prompt_text);
        prompt_tokens.assign(encoded.begin(), encoded.end());
      } else if (prompt_val.is_array() && !prompt_val.empty()) {
        if (prompt_val[0].is_string()) {
          if (prompt_val.size() != 1) {
            throw std::invalid_argument(
                "only a single string prompt is supported");
          }
          prompt_text = prompt_val[0].get<std::string>();
          const auto encoded = target->tokenizer->encode(prompt_text);
          prompt_tokens.assign(encoded.begin(), encoded.end());
        } else if (prompt_val[0].is_number_integer()) {
          prompt_tokens.reserve(prompt_val.size());
          for (const auto &el : prompt_val) {
            if (!el.is_number_integer()) {
              throw std::invalid_argument(
                  "prompt token array must contain integers");
            }
            const auto id = el.get<std::int32_t>();
            if (!target->tokenizer->is_valid_token(static_cast<int>(id))) {
              throw std::invalid_argument("prompt token id out of range");
            }
            prompt_tokens.push_back(id);
          }
        } else {
          throw std::invalid_argument(
              "prompt must be a string, [string], or [int]");
        }
      } else {
        throw std::invalid_argument("prompt must be non-empty");
      }

      if (prompt_tokens.empty()) {
        throw std::invalid_argument("prompt produced zero tokens");
      }

      max_new_tokens = parse_max_new_tokens(body, prompt_tokens.size(),
                                            target->max_context, 256);
      thinking_budget = parse_thinking_budget(body, *target->tokenizer,
                                              prompt_tokens);
    } catch (const std::invalid_argument &err) {
      write_openai_error(res, 400, err.what(), "invalid_request_error");
      return;
    } catch (const std::exception &err) {
      write_openai_error(res, 400, err.what(), "invalid_request_error");
      return;
    }

    const std::uint64_t seq =
        next_completion_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string completion_id = "cmpl-" + std::to_string(seq);
    const std::int64_t created = unix_timestamp_now();
    const std::size_t prompt_token_count = prompt_tokens.size();

    SubmitRequest submit_req;
    submit_req.prompt_tokens = std::move(prompt_tokens);
    submit_req.max_new_tokens = max_new_tokens;
    submit_req.sampling = sampling;
    submit_req.thinking_budget = std::move(thinking_budget);

    std::shared_ptr<RequestStream> req_stream;
    try {
      req_stream = std::make_shared<RequestStream>(
          target->router->submit(std::move(submit_req)));
    } catch (const std::invalid_argument &err) {
      write_openai_error(res, 400, err.what(), "invalid_request_error");
      return;
    } catch (const std::exception &err) {
      write_openai_error(res, 503, err.what(), "server_error", "overloaded");
      return;
    }

    OutputParserOptions parser_opts;
    parser_opts.enable_thinking_split = false;
    parser_opts.enable_tool_parsing = false;
    parser_opts.stop_strings = std::move(stop_strings);

    if (!stream) {
      OutputParser parser(std::move(parser_opts));
      std::string text_acc = echo ? prompt_text : std::string{};
      std::size_t completion_tokens = 0;
      std::string backend_finish_reason;
      std::optional<RequestStats> request_stats;
      bool failed = false;
      std::string error_msg;

      while (auto ev = req_stream->next_event()) {
        if (ev->kind == EventKind::tokens) {
          for (const std::int32_t tok : ev->tokens) {
            ++completion_tokens;
            const auto bytes =
                safe_decode_token_bytes(*target->tokenizer, tok);
            if (bytes.empty()) {
              continue;
            }
            auto delta = parser.feed_bytes(bytes);
            text_acc.append(delta.content);
            if (delta.stopped_by_string) {
              req_stream->cancel();
              break;
            }
          }
          if (parser.stopped_by_string()) {
            break;
          }
        } else {
          backend_finish_reason = ev->finish_reason;
          request_stats = std::move(ev->request_stats);
          if (ev->kind == EventKind::failed) {
            failed = true;
            error_msg = ev->error.empty() ? "engine generation failed"
                                          : ev->error;
          }
          break;
        }
      }

      if (failed) {
        write_openai_error(res, 500, error_msg, "server_error");
        return;
      }

      text_acc.append(parser.finish().content);
      const std::string finish_reason = resolve_finish_reason(
          backend_finish_reason, parser.stopped_by_string(), 0);

      Json response = {
          {"id", completion_id},
          {"object", "text_completion"},
          {"created", created},
          {"model", target->id},
          {"choices",
           Json::array({{
               {"index", 0},
               {"text", std::move(text_acc)},
               {"logprobs", nullptr},
               {"finish_reason", finish_reason},
           }})},
          {"usage", completion_usage(prompt_token_count, completion_tokens, request_stats)},
      };
      write_json_response(res, 200, response);
      return;
    }

    res.set_header("Cache-Control", "no-cache");
    res.set_header("Connection", "keep-alive");
    res.set_header("X-Accel-Buffering", "no");

    auto tokenizer = target->tokenizer;
    const std::string model_name = target->id;

    res.set_chunked_content_provider(
        "text/event-stream; charset=utf-8",
        [req_stream = std::move(req_stream),
         tokenizer = std::move(tokenizer),
         parser_opts = std::move(parser_opts), completion_id, created,
         model_name, prompt_token_count, include_usage, echo,
         prompt_text, keepalive_mode = config.sse_keepalive_mode](std::size_t /*offset*/, httplib::DataSink &sink) mutable {
          OutputParser parser(parser_opts);
          std::size_t completion_tokens = 0;
          std::string backend_finish_reason;
          std::optional<RequestStats> request_stats;
          std::string error_msg;
          bool failed = false;
          bool client_disconnected = false;

          const auto emit_text = [&](std::string_view text) -> bool {
            if (text.empty()) {
              return true;
            }
            Json chunk = {
                {"id", completion_id},
                {"object", "text_completion"},
                {"created", created},
                {"model", model_name},
                {"choices",
                 Json::array({{
                     {"index", 0},
                     {"text", std::string(text)},
                     {"logprobs", nullptr},
                     {"finish_reason", nullptr},
                 }})},
            };
            return send_sse_json(sink, chunk);
          };

          if (echo && !prompt_text.empty() && !emit_text(prompt_text)) {
            req_stream->cancel();
            return false;
          }

          auto send_comp_keepalive = [&]() -> bool {
            if (keepalive_mode == "comment") {
              return send_sse_comment(sink);
            }
            Json ping_chunk = {
                {"id", completion_id},
                {"object", "text_completion"},
                {"created", unix_timestamp_now()},
                {"model", model_name},
                {"choices",
                 Json::array({{
                     {"index", 0},
                     {"text", ""},
                     {"logprobs", nullptr},
                     {"finish_reason", nullptr},
                 }})},
            };
            return send_sse_json(sink, ping_chunk);
          };
          if (keepalive_mode != "off" && !send_comp_keepalive()) {
            req_stream->cancel();
            return false;
          }

          auto last_emit = std::chrono::steady_clock::now();
          TokenEvent ev;
          while (true) {
            const auto poll =
                req_stream->next_event_for(std::chrono::milliseconds(2000), ev);
            if (!sink.is_writable()) {
              client_disconnected = true;
              req_stream->cancel();
              break;
            }
            if (poll == RequestStream::PollStatus::Closed) {
              break;
            }
            if (poll == RequestStream::PollStatus::Timeout) {
              const auto now = std::chrono::steady_clock::now();
              if (keepalive_mode != "off" &&
                  now - last_emit >= std::chrono::seconds(10)) {
                if (!send_comp_keepalive()) {
                  client_disconnected = true;
                  req_stream->cancel();
                  break;
                }
                last_emit = now;
              }
              continue;
            }
            last_emit = std::chrono::steady_clock::now();
            if (ev.kind == EventKind::tokens) {
              for (const std::int32_t tok : ev.tokens) {
                ++completion_tokens;
                const auto bytes = safe_decode_token_bytes(*tokenizer, tok);
                if (bytes.empty()) {
                  continue;
                }
                auto delta = parser.feed_bytes(bytes);
                if (!emit_text(delta.content)) {
                  client_disconnected = true;
                  req_stream->cancel();
                  break;
                }
                if (delta.stopped_by_string) {
                  req_stream->cancel();
                  break;
                }
              }
              if (client_disconnected || parser.stopped_by_string()) {
                break;
              }
            } else {
              backend_finish_reason = ev.finish_reason;
              request_stats = std::move(ev.request_stats);
              if (ev.kind == EventKind::failed) {
                failed = true;
                error_msg = ev.error.empty() ? "engine generation failed"
                                             : ev.error;
              }
              break;
            }
          }

          if (!client_disconnected && failed) {
            (void)send_sse_json(
                sink, make_openai_error_json(error_msg, "server_error"));
          } else if (!client_disconnected) {
            auto tail = parser.finish();
            (void)emit_text(tail.content);
            const std::string finish_reason = resolve_finish_reason(
                backend_finish_reason, parser.stopped_by_string(), 0);

            Json final_chunk = {
                {"id", completion_id},
                {"object", "text_completion"},
                {"created", created},
                {"model", model_name},
                {"choices",
                 Json::array({{
                     {"index", 0},
                     {"text", ""},
                     {"logprobs", nullptr},
                     {"finish_reason", finish_reason},
                 }})},
            };
            (void)send_sse_json(sink, final_chunk);

            if (include_usage) {
              Json usage_chunk = {
                  {"id", completion_id},
                  {"object", "text_completion"},
                  {"created", created},
                  {"model", model_name},
                  {"choices", Json::array()},
                  {"usage", completion_usage(prompt_token_count, completion_tokens, request_stats)},
              };
              (void)send_sse_json(sink, usage_chunk);
            }
            (void)send_sse_done(sink);
          }

          if (client_disconnected) {
            return false;
          }
          sink.done();
          return true;
        });
  }

  void handle_anthropic_count_tokens(const httplib::Request &req,
                                     httplib::Response &res) {
    Json body;
    try {
      body = Json::parse(req.body);
    } catch (const Json::exception &err) {
      write_anthropic_error(res, 400, "invalid_request_error",
                            std::string("Invalid JSON body: ") + err.what());
      return;
    }
    if (!body.is_object()) {
      write_anthropic_error(res, 400, "invalid_request_error",
                            "Request body must be a JSON object");
      return;
    }
    const auto target = resolve_target_model(body, res);
    if (target == nullptr) return;
    apply_generation_defaults(body, target->generation_defaults);
    try {
      const Json openai_msgs = convert_anthropic_messages_to_openai(body);
      const Json tools = convert_anthropic_tools_to_openai(body);
      const Json extra_kwargs = extract_anthropic_thinking_kwargs(
          body, resolve_thinking_capabilities(*target), /*apply_budget=*/false);
      const auto rendered = target->chat_template->render(
          openai_msgs, tools, extra_kwargs, true);
      const auto encoded = target->tokenizer->encode_with_boundaries(
          rendered.prompt_text, {}, {}, rendered.literal_spans);
      write_json_response(res, 200,
                          {{"input_tokens", encoded.input_ids.size()}});
    } catch (const std::exception &err) {
      write_anthropic_error(res, 400, "invalid_request_error", err.what());
    }
  }

  void handle_anthropic_messages(const httplib::Request &req,
                                 httplib::Response &res) {
    Json body;
    try {
      body = Json::parse(req.body);
    } catch (const Json::exception &err) {
      write_anthropic_error(res, 400, "invalid_request_error",
                            std::string("Invalid JSON body: ") + err.what());
      return;
    }
    if (!body.is_object()) {
      write_anthropic_error(res, 400, "invalid_request_error",
                            "Request body must be a JSON object");
      return;
    }
    if (aux_enabled() && is_anthropic_web_search_request(body)) {
      int aux_status = 0;
      std::string aux_body, aux_ct;
      if (aux_post_json("/internal/anthropic/web_search", body, aux_status,
                        aux_body, aux_ct, 60) &&
          aux_status == 200) {
        res.status = 200;
        res.set_content(aux_body, aux_ct);
        return;
      }
    }
    const auto target = resolve_target_model(body, res);
    if (target == nullptr) return;
    host_->touch_model_activity(target->id);
    apply_generation_defaults(body, target->generation_defaults);
    if (body.contains("messages")) {
      if (const std::string bad_media =
              find_unsupported_media_part_type(body.at("messages"));
          !bad_media.empty()) {
        write_anthropic_error(
            res, 400, "invalid_request_error",
            "unsupported_content_part: multimodal media content part '" +
                bad_media + "' is not supported by text-only MIV runtime");
        return;
      }
    }

    bool stream = false;
    SamplingSpec sampling;
    std::vector<std::string> stop_strings;
    ChatRenderResult rendered;
    std::vector<std::int32_t> prompt_tokens;
    std::int32_t max_new_tokens = 1;
    std::optional<ThinkingBudget> thinking_budget;
    OutputParserOptions parser_opts;

    try {
      stream = parse_stream_flag(body);
      sampling = parse_sampling_spec(body);
      if (body.contains("stop_sequences") && body.at("stop_sequences").is_array()) {
        for (const auto &s : body.at("stop_sequences")) {
          if (s.is_string() && !s.get<std::string>().empty()) {
            stop_strings.push_back(s.get<std::string>());
          }
        }
      }
      const Json openai_msgs = convert_anthropic_messages_to_openai(body);
      bool tools_enabled = true;
      if (body.contains("tool_choice") && body.at("tool_choice").is_object() &&
          body.at("tool_choice").value("type", "") == "none") {
        tools_enabled = false;
      }
      Json tools = tools_enabled ? convert_anthropic_tools_to_openai(body) : Json();
      if (tools_enabled && aux_enabled()) {
        merge_aux_mcp_tools_anthropic(tools);
      }
      const Json extra_kwargs = extract_anthropic_thinking_kwargs(
          body, resolve_thinking_capabilities(*target), /*apply_budget=*/true);

      rendered = target->chat_template->render(openai_msgs, tools, extra_kwargs, true);
      auto encoded = target->tokenizer->encode_with_boundaries(
          rendered.prompt_text, {}, {}, rendered.literal_spans);
      if (encoded.input_ids.empty()) {
        throw std::invalid_argument("rendered prompt produced zero tokens");
      }
      prompt_tokens.reserve(encoded.input_ids.size());
      for (const int id : encoded.input_ids) {
        prompt_tokens.push_back(static_cast<std::int32_t>(id));
      }
      max_new_tokens = parse_max_new_tokens(body, prompt_tokens.size(),
                                            target->max_context, 4096);
      thinking_budget = parse_thinking_budget(body, *target->tokenizer, prompt_tokens);

      parser_opts.enable_thinking_split = true;
      parser_opts.initial_in_thinking = rendered.prompt_opens_think;
      parser_opts.enable_tool_parsing = tools_enabled;
      parser_opts.stop_strings = std::move(stop_strings);
      parser_opts.tool_param_types = extract_tool_param_types(tools);
    } catch (const std::exception &err) {
      write_anthropic_error(res, 400, "invalid_request_error", err.what());
      return;
    }

    const std::uint64_t seq =
        next_completion_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string message_id = "msg_" + std::to_string(seq);
    const std::size_t prompt_token_count = prompt_tokens.size();
    parser_opts.tool_call_id_prefix = "toolu_" + std::to_string(seq) + "_";

    SubmitRequest submit_req;
    submit_req.prompt_tokens = std::move(prompt_tokens);
    submit_req.max_new_tokens = max_new_tokens;
    submit_req.sampling = sampling;
    submit_req.thinking_budget = std::move(thinking_budget);

    std::shared_ptr<RequestStream> req_stream;
    try {
      req_stream = std::make_shared<RequestStream>(
          target->router->submit(std::move(submit_req)));
    } catch (const std::invalid_argument &err) {
      write_anthropic_error(res, 400, "invalid_request_error", err.what());
      return;
    } catch (const std::exception &err) {
      write_anthropic_error(res, 529, "overloaded_error", err.what());
      return;
    }

    if (!stream) {
      OutputParser parser(std::move(parser_opts));
      std::string reasoning_acc;
      std::string content_acc;
      std::vector<ParsedToolCall> tool_calls_acc;
      std::size_t completion_tokens = 0;
      std::string backend_finish_reason;
      std::string error_msg;
      bool failed = false;

      while (auto ev = req_stream->next_event()) {
        if (ev->kind == EventKind::tokens) {
          for (const std::int32_t tok : ev->tokens) {
            ++completion_tokens;
            const auto bytes = safe_decode_token_bytes(*target->tokenizer, tok);
            if (bytes.empty()) continue;
            auto delta = parser.feed_bytes(bytes);
            reasoning_acc.append(delta.reasoning);
            content_acc.append(delta.content);
            for (auto &tc : delta.tool_calls) tool_calls_acc.push_back(std::move(tc));
            if (delta.stopped_by_string) {
              req_stream->cancel();
              break;
            }
          }
          if (parser.stopped_by_string()) break;
        } else {
          backend_finish_reason = ev->finish_reason;
          if (ev->kind == EventKind::failed) {
            failed = true;
            error_msg = ev->error.empty() ? "engine generation failed" : ev->error;
          }
          break;
        }
      }
      if (failed) {
        write_anthropic_error(res, 500, "api_error", error_msg);
        return;
      }
      {
        auto tail = parser.finish();
        reasoning_acc.append(tail.reasoning);
        content_acc.append(tail.content);
        for (auto &tc : tail.tool_calls) tool_calls_acc.push_back(std::move(tc));
      }
      Json content_blocks = Json::array();
      if (!reasoning_acc.empty()) {
        content_blocks.push_back({{"type", "thinking"}, {"thinking", reasoning_acc}});
      }
      if (!content_acc.empty() || (reasoning_acc.empty() && tool_calls_acc.empty())) {
        content_blocks.push_back({{"type", "text"}, {"text", content_acc}});
      }
      for (const auto &tc : tool_calls_acc) {
        Json parsed_input = Json::parse(tc.arguments, nullptr, false);
        if (parsed_input.is_discarded() || !parsed_input.is_object()) {
          parsed_input = Json::object();
        }
        content_blocks.push_back({
            {"type", "tool_use"},
            {"id", tc.id},
            {"name", tc.name},
            {"input", std::move(parsed_input)},
        });
      }
      const std::string openai_finish = resolve_finish_reason(
          backend_finish_reason, parser.stopped_by_string(), tool_calls_acc.size());
      const std::string stop_reason =
          map_anthropic_stop_reason(openai_finish, !tool_calls_acc.empty());
      write_json_response(
          res, 200,
          {{"id", message_id},
           {"type", "message"},
           {"role", "assistant"},
           {"model", target->id},
           {"content", std::move(content_blocks)},
           {"stop_reason", stop_reason},
           {"stop_sequence", nullptr},
           {"usage",
            {{"input_tokens", prompt_token_count},
             {"output_tokens", completion_tokens}}}});
      return;
    }

    // Anthropic Messages streaming SSE.
    res.set_header("Cache-Control", "no-cache");
    res.set_header("Connection", "keep-alive");
    res.set_header("X-Accel-Buffering", "no");

    auto tokenizer = target->tokenizer;
    const std::string model_name = target->id;

    res.set_chunked_content_provider(
        "text/event-stream; charset=utf-8",
        [req_stream = std::move(req_stream), tokenizer = std::move(tokenizer),
         parser_opts = std::move(parser_opts), message_id, model_name,
         prompt_token_count, keepalive_mode = config.sse_keepalive_mode](std::size_t /*offset*/,
                             httplib::DataSink &sink) mutable {
          OutputParser parser(parser_opts);
          std::size_t completion_tokens = 0;
          std::size_t tool_call_count = 0;
          std::string backend_finish_reason;
          std::string error_msg;
          bool failed = false;
          bool client_disconnected = false;
          int block_index = -1;
          std::string active_block_type;

          auto close_active_block = [&]() -> bool {
            if (block_index >= 0 && !active_block_type.empty()) {
              if (!send_anthropic_sse(sink, "content_block_stop",
                                      {{"type", "content_block_stop"},
                                       {"index", block_index}})) {
                return false;
              }
              active_block_type.clear();
            }
            return true;
          };

          auto ensure_block = [&](const std::string &kind) -> bool {
            if (active_block_type == kind) return true;
            if (!close_active_block()) return false;
            ++block_index;
            active_block_type = kind;
            Json blk = kind == "thinking"
                           ? Json{{"type", "thinking"}, {"thinking", ""}}
                           : Json{{"type", "text"}, {"text", ""}};
            return send_anthropic_sse(
                sink, "content_block_start",
                {{"type", "content_block_start"},
                 {"index", block_index},
                 {"content_block", std::move(blk)}});
          };

          auto emit_delta = [&](const OutputDelta &delta) -> bool {
            if (!delta.reasoning.empty()) {
              if (!ensure_block("thinking")) return false;
              if (!send_anthropic_sse(
                      sink, "content_block_delta",
                      {{"type", "content_block_delta"},
                       {"index", block_index},
                       {"delta",
                        {{"type", "thinking_delta"},
                         {"thinking", delta.reasoning}}}})) {
                return false;
              }
            }
            if (!delta.content.empty()) {
              if (!ensure_block("text")) return false;
              if (!send_anthropic_sse(
                      sink, "content_block_delta",
                      {{"type", "content_block_delta"},
                       {"index", block_index},
                       {"delta",
                        {{"type", "text_delta"}, {"text", delta.content}}}})) {
                return false;
              }
            }
            for (const auto &tc : delta.tool_calls) {
              ++tool_call_count;
              if (!close_active_block()) return false;
              ++block_index;
              active_block_type = "tool_use";
              if (!send_anthropic_sse(
                      sink, "content_block_start",
                      {{"type", "content_block_start"},
                       {"index", block_index},
                       {"content_block",
                        {{"type", "tool_use"},
                         {"id", tc.id},
                         {"name", tc.name},
                         {"input", Json::object()}}}})) {
                return false;
              }
              if (!tc.arguments.empty()) {
                if (!send_anthropic_sse(
                        sink, "content_block_delta",
                        {{"type", "content_block_delta"},
                         {"index", block_index},
                         {"delta",
                          {{"type", "input_json_delta"},
                           {"partial_json", tc.arguments}}}})) {
                  return false;
                }
              }
              if (!close_active_block()) return false;
            }
            return true;
          };

          if (!send_anthropic_sse(
                  sink, "message_start",
                  {{"type", "message_start"},
                   {"message",
                    {{"id", message_id},
                     {"type", "message"},
                     {"role", "assistant"},
                     {"model", model_name},
                     {"content", Json::array()},
                     {"stop_reason", nullptr},
                     {"stop_sequence", nullptr},
                     {"usage",
                      {{"input_tokens", prompt_token_count},
                       {"output_tokens", 0}}}}}})) {
            req_stream->cancel();
            return false;
          }

          auto last_emit = std::chrono::steady_clock::now();
          TokenEvent ev;
          while (true) {
            const auto poll =
                req_stream->next_event_for(std::chrono::milliseconds(2000), ev);
            if (!sink.is_writable()) {
              client_disconnected = true;
              req_stream->cancel();
              break;
            }
            if (poll == RequestStream::PollStatus::Closed) {
              break;
            }
            if (poll == RequestStream::PollStatus::Timeout) {
              const auto now = std::chrono::steady_clock::now();
              if (keepalive_mode != "off" &&
                  now - last_emit >= std::chrono::seconds(10)) {
                bool ok = true;
                if (keepalive_mode == "comment") {
                  ok = send_sse_comment(sink);
                } else {
                  ok = send_anthropic_sse(sink, "ping", {{"type", "ping"}});
                }
                if (!ok) {
                  client_disconnected = true;
                  req_stream->cancel();
                  break;
                }
                last_emit = now;
              }
              continue;
            }
            last_emit = std::chrono::steady_clock::now();
            if (ev.kind == EventKind::tokens) {
              for (const std::int32_t tok : ev.tokens) {
                ++completion_tokens;
                const auto bytes = safe_decode_token_bytes(*tokenizer, tok);
                if (bytes.empty()) continue;
                auto delta = parser.feed_bytes(bytes);
                if (!delta.empty() && !emit_delta(delta)) {
                  client_disconnected = true;
                  req_stream->cancel();
                  break;
                }
                if (delta.stopped_by_string) {
                  req_stream->cancel();
                  break;
                }
              }
              if (client_disconnected || parser.stopped_by_string()) break;
            } else {
              backend_finish_reason = ev.finish_reason;
              if (ev.kind == EventKind::failed) {
                failed = true;
                error_msg = ev.error.empty() ? "engine generation failed" : ev.error;
              }
              break;
            }
          }

          if (!client_disconnected) {
            if (failed) {
              (void)send_anthropic_sse(
                  sink, "error",
                  {{"type", "error"},
                   {"error", {{"type", "api_error"}, {"message", error_msg}}}});
            } else {
              auto tail = parser.finish();
              if (!tail.empty()) (void)emit_delta(tail);
              (void)close_active_block();
              const std::string openai_finish = resolve_finish_reason(
                  backend_finish_reason, parser.stopped_by_string(), tool_call_count);
              const std::string stop_reason =
                  map_anthropic_stop_reason(openai_finish, tool_call_count > 0);
              (void)send_anthropic_sse(
                  sink, "message_delta",
                  {{"type", "message_delta"},
                   {"delta",
                    {{"stop_reason", stop_reason}, {"stop_sequence", nullptr}}},
                   {"usage", {{"output_tokens", completion_tokens}}}});
              (void)send_anthropic_sse(sink, "message_stop",
                                       {{"type", "message_stop"}});
            }
          }

          if (client_disconnected) return false;
          sink.done();
          return true;
        });
  }
};

ServeHttpServer::ServeHttpServer(ServeConfig config,
                                 std::shared_ptr<EngineRouter> router,
                                 std::shared_ptr<Tokenizer> tokenizer,
                                 std::shared_ptr<ChatTemplate> chat_template) {
  auto host = std::make_shared<MultiModelHost>(
      resolve_total_memory_budget_bytes(config));
  ModelInstance inst;
  inst.id = resolve_model_id(config);
  inst.provider_id = router != nullptr ? router->provider_id() : "io.ninfer.metal";
  inst.backend_mode = router != nullptr ? router->backend_mode() : "inproc";
  inst.router = std::move(router);
  inst.tokenizer = std::move(tokenizer);
  inst.chat_template = std::move(chat_template);
  inst.max_context = config.max_context;
  inst.max_concurrency = config.max_concurrency;
  inst.lora_adapter = config.lora_adapter;
  inst.lora_mode = config.lora_mode;
  const auto loaded = to_load_options(config);
  inst.configured_ane_mode = effective_load_prefill_ane_mode(loaded);
  inst.configured_kv_accel_mode = loaded.kv_accel_mode;
  inst.configured_rope_scaling_mode = loaded.rope_scaling_mode;
  host->add_model(std::move(inst));
  impl_ = std::make_unique<Impl>(std::move(config), std::move(host));
}

ServeHttpServer::ServeHttpServer(ServeConfig config,
                                 std::shared_ptr<MultiModelHost> host,
                                 ProviderRegistry registry)
    : impl_(std::make_unique<Impl>(std::move(config), std::move(host),
                                   std::move(registry))) {}

ServeHttpServer::~ServeHttpServer() { stop(); }

int ServeHttpServer::bind() {
  if (impl_->config.port == 0) {
    const int port = impl_->server.bind_to_any_port(impl_->config.host);
    if (port <= 0) {
      throw std::runtime_error("failed to bind to ephemeral port on " +
                               impl_->config.host);
    }
    impl_->bound_port.store(port, std::memory_order_release);
    return port;
  }
  if (!impl_->server.bind_to_port(impl_->config.host, impl_->config.port)) {
    throw std::runtime_error("failed to bind HTTP server to " +
                             impl_->config.host + ":" +
                             std::to_string(impl_->config.port));
  }
  impl_->bound_port.store(impl_->config.port, std::memory_order_release);
  return impl_->config.port;
}

void ServeHttpServer::listen_after_bind() { impl_->server.listen_after_bind(); }

void ServeHttpServer::stop() {
  if (impl_ != nullptr) {
    impl_->server.stop();
  }
}

int ServeHttpServer::bound_port() const noexcept {
  return impl_->bound_port.load(std::memory_order_acquire);
}

const std::string &ServeHttpServer::model_id() const noexcept {
  return impl_->primary_model_id;
}

} // namespace omlx::m5::serve
