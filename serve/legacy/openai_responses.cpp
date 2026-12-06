#include "serve/openai_responses.h"

#include "omlx_m5/vocab.h"
#include "serve/output_parser.h"
#include "serve/request_intent.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace omlx::m5::serve {
namespace {

constexpr auto kDisconnectPollInterval = std::chrono::milliseconds(50);
constexpr auto kKeepAliveInterval = std::chrono::seconds(15);

std::int64_t unix_timestamp_now() noexcept {
  return std::chrono::duration_cast<std::chrono::seconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

std::string generate_prefixed_id(std::string_view prefix) {
  static std::atomic<std::uint64_t> counter{1};
  const std::uint64_t seq = counter.fetch_add(1U, std::memory_order_relaxed);
  const std::uint64_t ts = static_cast<std::uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  std::uint64_t r0 = ts ^ (seq * 0x9e3779b97f4a7c15ULL);
  std::uint64_t r1 = (ts * 0xbf58476d1ce4e5b9ULL) ^ (seq + 0x517cc1b727220a95ULL);
  auto mix = [](std::uint64_t x) noexcept {
    x ^= x >> 30U;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27U;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31U);
  };
  char hex[33];
  std::snprintf(hex, sizeof(hex), "%016llx%016llx",
                static_cast<unsigned long long>(mix(r0)),
                static_cast<unsigned long long>(mix(r1)));
  std::string out;
  out.reserve(prefix.size() + 1U + 24U);
  out.append(prefix);
  out.push_back('_');
  out.append(hex, 24U);
  return out;
}

std::string to_lower_ascii(std::string_view input) {
  std::string out(input);
  for (char &ch : out) {
    if (ch >= 'A' && ch <= 'Z') {
      ch = static_cast<char>(ch - 'A' + 'a');
    }
  }
  return out;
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
  return to_lower_ascii(sv.substr(start, end - start));
}

void write_json_response(httplib::Response &res, int status,
                         const OrderedJson &body) {
  res.status = status;
  res.set_content(body.dump(), "application/json");
}

void write_openai_error(httplib::Response &res, int status,
                        const std::string &message,
                        const std::string &type = "invalid_request_error",
                        const std::optional<std::string> &code = std::nullopt,
                        const std::optional<std::string> &param = std::nullopt) {
  OrderedJson err = OrderedJson::object();
  err["message"] = message;
  err["type"] = type;
  err["param"] = param.has_value() ? OrderedJson(*param) : OrderedJson(nullptr);
  err["code"] = code.has_value() ? OrderedJson(*code) : OrderedJson(nullptr);
  write_json_response(res, status, OrderedJson{{"error", std::move(err)}});
}

struct ResponsesHttpError : public std::runtime_error {
  int status = 400;
  std::string type = "invalid_request_error";
  std::optional<std::string> code;
  std::optional<std::string> param;

  ResponsesHttpError(int status_, std::string message_,
                     std::string type_ = "invalid_request_error",
                     std::optional<std::string> code_ = std::nullopt,
                     std::optional<std::string> param_ = std::nullopt)
      : std::runtime_error(std::move(message_)), status(status_),
        type(std::move(type_)), code(std::move(code_)),
        param(std::move(param_)) {}
};

bool is_unsupported_media_type(std::string_view type) noexcept {
  return type == "image" || type == "image_url" || type == "input_image" ||
         type == "video" || type == "video_url" || type == "audio_url" ||
         type == "input_audio";
}

std::string media_placeholder_for_type(std::string_view type) {
  if (type == "video" || type == "video_url") {
    return "[video omitted: text-only model]";
  }
  if (type == "audio_url" || type == "input_audio") {
    return "[audio omitted: text-only model]";
  }
  return "[image omitted: text-only model]";
}

std::string message_role_of(const OrderedJson &msg) {
  if (!msg.is_object()) {
    return {};
  }
  const auto it = msg.find("role");
  if (it == msg.end() || !it->is_string()) {
    return {};
  }
  return it->get<std::string>();
}

struct ResolvedSampling {
  SamplingSpec spec;
  std::optional<std::int32_t> clamped_top_k;
};

std::uint64_t generate_nonzero_random_seed() noexcept {
  static const std::uint64_t kProcessSalt = []() noexcept {
    std::random_device rd;
    const std::uint64_t hi = static_cast<std::uint64_t>(rd());
    const std::uint64_t lo = static_cast<std::uint64_t>(rd());
    return (hi << 32U) ^ lo ^ 0x9e3779b97f4a7c15ULL;
  }();
  static std::atomic<std::uint64_t> counter{1};
  const std::uint64_t seq = counter.fetch_add(1U, std::memory_order_relaxed);
  const std::uint64_t ts = static_cast<std::uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  std::uint64_t z = kProcessSalt + (seq * 0x9e3779b97f4a7c15ULL) + ts;
  z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
  z ^= (z >> 31U);
  return z != 0ULL ? z : 1ULL;
}

std::optional<PromptLookupMode>
parse_responses_prompt_lookup(const OrderedJson &body) {
  const auto it = body.find("prompt_lookup");
  if (it == body.end() || it->is_null()) {
    return std::nullopt;
  }
  if (it->is_boolean()) {
    return it->get<bool>() ? PromptLookupMode::On : PromptLookupMode::Off;
  }
  if (it->is_string()) {
    if (const auto parsed =
            try_parse_prompt_lookup_mode(it->get_ref<const std::string &>())) {
      return *parsed;
    }
  }
  throw ResponsesHttpError(
      400, "prompt_lookup must be 'off', 'auto', or 'on'",
      "invalid_request_error", "invalid_parameter", "prompt_lookup");
}

ResolvedSampling parse_responses_sampling(const OrderedJson &body,
                                          bool clamp_sampling_params) {
  ResolvedSampling out;
  auto &spec = out.spec;

  if (body.contains("temperature") && !body.at("temperature").is_null()) {
    if (!body.at("temperature").is_number()) {
      throw ResponsesHttpError(400, "temperature must be a number",
                               "invalid_request_error",
                               "invalid_sampling_parameter", "temperature");
    }
    spec.temperature = body.at("temperature").get<float>();
    if (!std::isfinite(spec.temperature) || spec.temperature < 0.0F) {
      throw ResponsesHttpError(400, "temperature must be finite and >= 0",
                               "invalid_request_error",
                               "invalid_sampling_parameter", "temperature");
    }
  }

  if (body.contains("top_p") && !body.at("top_p").is_null()) {
    if (!body.at("top_p").is_number()) {
      throw ResponsesHttpError(400, "top_p must be a number",
                               "invalid_request_error",
                               "invalid_sampling_parameter", "top_p");
    }
    spec.top_p = body.at("top_p").get<float>();
    if (!std::isfinite(spec.top_p) || spec.top_p <= 0.0F ||
        spec.top_p > 1.0F) {
      throw ResponsesHttpError(400, "top_p must be finite and in (0, 1]",
                               "invalid_request_error",
                               "invalid_sampling_parameter", "top_p");
    }
  }

  if (body.contains("min_p") && !body.at("min_p").is_null()) {
    if (!body.at("min_p").is_number()) {
      throw ResponsesHttpError(400, "min_p must be a number",
                               "invalid_request_error",
                               "invalid_sampling_parameter", "min_p");
    }
    spec.min_p = body.at("min_p").get<float>();
    if (!std::isfinite(spec.min_p) || spec.min_p < 0.0F ||
        spec.min_p > 1.0F) {
      throw ResponsesHttpError(400, "min_p must be finite and in [0, 1]",
                               "invalid_request_error",
                               "invalid_sampling_parameter", "min_p");
    }
  }

  bool explicit_top_k = false;
  if (body.contains("top_k") && !body.at("top_k").is_null()) {
    if (!body.at("top_k").is_number_integer()) {
      throw ResponsesHttpError(400, "top_k must be an integer",
                               "invalid_request_error",
                               "invalid_sampling_parameter", "top_k");
    }
    explicit_top_k = true;
    const std::int64_t raw_top_k = body.at("top_k").get<std::int64_t>();
    if (raw_top_k < -1) {
      throw ResponsesHttpError(400, "top_k must be >= -1",
                               "invalid_request_error",
                               "invalid_sampling_parameter", "top_k");
    }
    if (raw_top_k == -1 || raw_top_k == 0) {
      spec.top_k = 0; // Unlimited top_k
    } else if (raw_top_k > static_cast<std::int64_t>(kMaxGpuTopK)) {
      if (clamp_sampling_params) {
        spec.top_k = static_cast<std::int32_t>(kMaxGpuTopK);
        out.clamped_top_k = spec.top_k;
      } else {
        throw ResponsesHttpError(
            400,
            "top_k exceeds maximum supported value of " +
                std::to_string(kMaxGpuTopK),
            "invalid_request_error", "invalid_sampling_parameter", "top_k");
      }
    } else {
      spec.top_k = static_cast<std::int32_t>(raw_top_k);
    }
  }

  if (!explicit_top_k && spec.temperature > 0.0F) {
    spec.top_k = (spec.min_p > 0.0F) ? 0 : 64;
  }

  if (body.contains("seed") && !body.at("seed").is_null()) {
    if (!body.at("seed").is_number_integer()) {
      throw ResponsesHttpError(400, "seed must be an integer",
                               "invalid_request_error",
                               "invalid_sampling_parameter", "seed");
    }
    if (body.at("seed").is_number_unsigned()) {
      spec.seed = body.at("seed").get<std::uint64_t>();
    } else {
      spec.seed = static_cast<std::uint64_t>(body.at("seed").get<std::int64_t>());
    }
    spec.explicit_seed = true;
  } else if (spec.temperature > 0.0F) {
    spec.seed = generate_nonzero_random_seed();
    spec.auto_generated_seed = true;
  }

  const auto read_penalty = [&](const char *key, float &dst) {
    const auto it = body.find(key);
    if (it == body.end() || it->is_null()) {
      return;
    }
    if (!it->is_number()) {
      throw ResponsesHttpError(400, std::string(key) + " must be a finite number",
                               "invalid_request_error",
                               "invalid_sampling_parameter", key);
    }
    const float v = it->get<float>();
    if (!std::isfinite(v)) {
      throw ResponsesHttpError(400, std::string(key) + " must be a finite number",
                               "invalid_request_error",
                               "invalid_sampling_parameter", key);
    }
    dst = v;
  };
  read_penalty("repetition_penalty", spec.repetition_penalty);
  read_penalty("presence_penalty", spec.presence_penalty);
  read_penalty("frequency_penalty", spec.frequency_penalty);

  return out;
}

std::vector<std::string> parse_stop_strings(const OrderedJson &body) {
  std::vector<std::string> stops;
  const auto it = body.find("stop");
  if (it == body.end() || it->is_null()) {
    return stops;
  }
  if (it->is_string()) {
    const auto s = it->get<std::string>();
    if (!s.empty()) {
      stops.push_back(s);
    }
  } else if (it->is_array()) {
    for (const auto &entry : *it) {
      if (!entry.is_string()) {
        throw ResponsesHttpError(400, "stop entries must be strings",
                                 "invalid_request_error", std::nullopt, "stop");
      }
      const auto s = entry.get<std::string>();
      if (!s.empty()) {
        stops.push_back(s);
      }
    }
  } else {
    throw ResponsesHttpError(400, "stop must be a string or array of strings",
                             "invalid_request_error", std::nullopt, "stop");
  }
  return stops;
}

struct ParsedTextFormat {
  OrderedJson wire_format = OrderedJson{{"type", "text"}};
  bool best_effort_json = false;
  std::string json_schema_hint;
};

ParsedTextFormat parse_responses_text_format(const OrderedJson &body,
                                             StrictJsonSchemaPolicy policy) {
  ParsedTextFormat out;
  const auto text_it = body.find("text");
  if (text_it == body.end() || text_it->is_null()) {
    return out;
  }
  if (!text_it->is_object()) {
    throw ResponsesHttpError(400, "text must be an object",
                             "invalid_request_error", "invalid_response_format",
                             "text");
  }
  const auto fmt_it = text_it->find("format");
  if (fmt_it == text_it->end() || fmt_it->is_null()) {
    return out;
  }
  if (!fmt_it->is_object()) {
    throw ResponsesHttpError(400, "text.format must be an object",
                             "invalid_request_error", "invalid_response_format",
                             "text.format");
  }
  const auto type_it = fmt_it->find("type");
  if (type_it == fmt_it->end() || !type_it->is_string()) {
    throw ResponsesHttpError(400, "text.format.type must be a string",
                             "invalid_request_error", "invalid_response_format",
                             "text.format");
  }
  const std::string kind = type_it->get<std::string>();
  out.wire_format = *fmt_it;

  if (kind == "text") {
    return out;
  }
  if (kind == "json_object") {
    out.best_effort_json = true;
    return out;
  }
  if (kind == "json_schema") {
    const auto schema_it = fmt_it->find("schema");
    if (schema_it == fmt_it->end() || !schema_it->is_object()) {
      throw ResponsesHttpError(
          400, "text.format json_schema requires a schema JSON object",
          "invalid_request_error", "invalid_response_format",
          "text.format.schema");
    }
    bool strict = false;
    if (const auto strict_it = fmt_it->find("strict");
        strict_it != fmt_it->end() && !strict_it->is_null()) {
      if (!strict_it->is_boolean()) {
        throw ResponsesHttpError(
            400, "text.format.strict must be a boolean",
            "invalid_request_error", "invalid_response_format",
            "text.format.strict");
      }
      strict = strict_it->get<bool>();
    }
    if (strict && policy == StrictJsonSchemaPolicy::Reject) {
      throw ResponsesHttpError(
          400,
          "Strict json_schema constrained decoding is not supported on this "
          "MIV runtime yet (use function tools or set strict=false / "
          "server.strict_json_schema_policy='best_effort')",
          "invalid_request_error", "structured_output_not_supported",
          "text.format");
    }
    out.best_effort_json = true;
    out.json_schema_hint = schema_it->dump();
    if (out.json_schema_hint.size() > 2048U) {
      out.json_schema_hint.resize(2048U);
    }
    return out;
  }

  throw ResponsesHttpError(
      400,
      "text.format.type must be 'text', 'json_object', or 'json_schema'",
      "invalid_request_error", "invalid_response_format", "text.format");
}

std::string strip_markdown_json_fence(const std::string &content) {
  std::string_view sv(content);
  while (!sv.empty() &&
         (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' ||
          sv.front() == '\n')) {
    sv.remove_prefix(1U);
  }
  while (!sv.empty() &&
         (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' ||
          sv.back() == '\n')) {
    sv.remove_suffix(1U);
  }
  if (!sv.starts_with("```")) {
    return content;
  }
  const std::size_t first_nl = sv.find('\n');
  if (first_nl == std::string_view::npos) {
    return content;
  }
  std::string_view inner = sv.substr(first_nl + 1U);
  if (!inner.ends_with("```")) {
    return content;
  }
  inner.remove_suffix(3U);
  while (!inner.empty() &&
         (inner.back() == ' ' || inner.back() == '\t' ||
          inner.back() == '\r' || inner.back() == '\n')) {
    inner.remove_suffix(1U);
  }
  auto parsed = OrderedJson::parse(inner.begin(), inner.end(), nullptr, false);
  if (parsed.is_discarded()) {
    return content;
  }
  return std::string(inner);
}

struct NormalizedToolsResult {
  bool tools_enabled = true;
  OrderedJson openai_tools; // empty OrderedJson if none, else array
  OrderedJson wire_tools = OrderedJson::array();
  OrderedJson wire_tool_choice = OrderedJson("auto");
};

NormalizedToolsResult normalize_responses_tools(
    const OrderedJson &body,
    const std::function<void(OrderedJson &)> &merge_mcp_tools) {
  NormalizedToolsResult res;

  std::string forced_tool_name;
  if (const auto tc_it = body.find("tool_choice");
      tc_it != body.end() && !tc_it->is_null()) {
    res.wire_tool_choice = *tc_it;
    if (tc_it->is_string()) {
      const std::string mode = tc_it->get<std::string>();
      if (mode == "none") {
        res.tools_enabled = false;
      }
    } else if (tc_it->is_object()) {
      const std::string t = tc_it->value("type", "");
      if (t == "none") {
        res.tools_enabled = false;
      } else if (t == "function") {
        if (tc_it->contains("name") && tc_it->at("name").is_string()) {
          forced_tool_name = tc_it->at("name").get<std::string>();
        } else if (tc_it->contains("function") &&
                   tc_it->at("function").is_object() &&
                   tc_it->at("function").contains("name") &&
                   tc_it->at("function").at("name").is_string()) {
          forced_tool_name = tc_it->at("function").at("name").get<std::string>();
        }
      }
    }
  }

  OrderedJson converted = OrderedJson::array();
  if (const auto tools_it = body.find("tools");
      tools_it != body.end() && !tools_it->is_null()) {
    if (!tools_it->is_array()) {
      throw ResponsesHttpError(400, "tools must be an array",
                               "invalid_request_error", std::nullopt, "tools");
    }
    res.wire_tools = *tools_it;
    if (res.tools_enabled) {
      for (const auto &entry : *tools_it) {
        if (!entry.is_object()) {
          continue;
        }
        const std::string t = entry.value("type", "");
        if (t != "function" && t != "custom") {
          continue;
        }
        OrderedJson fn = OrderedJson::object();
        if (entry.contains("function") && entry.at("function").is_object()) {
          fn = entry.at("function");
        } else if (entry.contains("name") && entry.at("name").is_string()) {
          fn["name"] = entry.at("name");
          if (entry.contains("description") &&
              entry.at("description").is_string()) {
            fn["description"] = entry.at("description");
          }
          if (entry.contains("parameters") &&
              entry.at("parameters").is_object()) {
            fn["parameters"] = entry.at("parameters");
          } else {
            fn["parameters"] = OrderedJson{
                {"type", "object"}, {"properties", OrderedJson::object()}};
          }
        } else {
          continue;
        }
        if (!fn.contains("name") || !fn.at("name").is_string()) {
          continue;
        }
        if (!forced_tool_name.empty() &&
            fn.at("name").get<std::string>() != forced_tool_name) {
          continue;
        }
        OrderedJson wrapped = OrderedJson::object();
        wrapped["type"] = "function";
        wrapped["function"] = std::move(fn);
        converted.push_back(std::move(wrapped));
      }
    }
  }

  if (res.tools_enabled && merge_mcp_tools && forced_tool_name.empty()) {
    merge_mcp_tools(converted);
  }
  if (!converted.empty()) {
    res.openai_tools = std::move(converted);
  }
  return res;
}

std::unordered_map<std::string, std::unordered_map<std::string, std::string>>
extract_tool_param_types(const OrderedJson &openai_tools) {
  std::unordered_map<std::string, std::unordered_map<std::string, std::string>>
      result;
  if (!openai_tools.is_array()) {
    return result;
  }
  for (const auto &tool : openai_tools) {
    if (!tool.is_object() || !tool.contains("function") ||
        !tool.at("function").is_object()) {
      continue;
    }
    const auto &fn = tool.at("function");
    if (!fn.contains("name") || !fn.at("name").is_string()) {
      continue;
    }
    const std::string fn_name = fn.at("name").get<std::string>();
    if (!fn.contains("parameters") || !fn.at("parameters").is_object()) {
      continue;
    }
    const auto &params = fn.at("parameters");
    if (!params.contains("properties") || !params.at("properties").is_object()) {
      continue;
    }
    auto &param_map = result[fn_name];
    for (const auto &prop : params.at("properties").items()) {
      if (!prop.value().is_object()) {
        continue;
      }
      const auto type_it = prop.value().find("type");
      if (type_it != prop.value().end() && type_it->is_string()) {
        param_map[prop.key()] = type_it->get<std::string>();
      }
    }
  }
  return result;
}

struct NormalizedResponsesInput {
  std::vector<OrderedJson> chat_messages;
  std::vector<OrderedJson> stored_input_items;
  std::size_t stripped_media_count = 0;
};

// Extract text from Responses message content / function_call_output while
// applying UnsupportedMediaPolicy.
std::string extract_parts_text(const OrderedJson &content, bool is_historical,
                               UnsupportedMediaPolicy policy,
                               std::size_t &stripped_media_count,
                               const char *param_name) {
  if (content.is_null()) {
    return {};
  }
  if (content.is_string()) {
    return content.get<std::string>();
  }
  if (!content.is_array()) {
    return content.dump();
  }
  std::string out;
  auto append_line = [&](std::string_view piece) {
    if (piece.empty()) {
      return;
    }
    if (!out.empty()) {
      out.push_back('\n');
    }
    out.append(piece);
  };
  for (const auto &part : content) {
    if (part.is_string()) {
      append_line(part.get_ref<const std::string &>());
      continue;
    }
    if (!part.is_object()) {
      continue;
    }
    const std::string ptype = part.value("type", "");
    if (ptype == "input_text" || ptype == "output_text" || ptype == "text") {
      if (part.contains("text") && part.at("text").is_string()) {
        append_line(part.at("text").get_ref<const std::string &>());
      }
    } else if (ptype == "refusal") {
      if (part.contains("refusal") && part.at("refusal").is_string()) {
        append_line(part.at("refusal").get_ref<const std::string &>());
      }
    } else if (is_unsupported_media_type(ptype)) {
      if (policy == UnsupportedMediaPolicy::PlaceholderAll ||
          (policy == UnsupportedMediaPolicy::StripHistorical && is_historical)) {
        append_line(media_placeholder_for_type(ptype));
        ++stripped_media_count;
      } else {
        const bool in_active = !is_historical;
        throw ResponsesHttpError(
            400,
            "unsupported_content_part: multimodal media content part '" + ptype +
                (in_active ? "' in the active turn" : "'") +
                " is not supported by this text-only model",
            "invalid_request_error",
            in_active ? std::optional<std::string>("unsupported_media_in_active_turn")
                      : std::optional<std::string>("unsupported_content_part"),
            param_name);
      }
    }
  }
  return out;
}

std::string extract_reasoning_item_text(const OrderedJson &item) {
  std::string out;
  auto append_arr = [&](const char *field) {
    const auto it = item.find(field);
    if (it == item.end() || !it->is_array()) {
      return;
    }
    for (const auto &part : *it) {
      if (!part.is_object()) {
        continue;
      }
      if (part.contains("text") && part.at("text").is_string()) {
        const auto &t = part.at("text").get_ref<const std::string &>();
        if (!t.empty()) {
          if (!out.empty()) {
            out.push_back('\n');
          }
          out.append(t);
        }
      }
    }
  };
  append_arr("content");
  if (out.empty()) {
    append_arr("summary");
  }
  return out;
}

NormalizedResponsesInput normalize_responses_input(
    const OrderedJson &body, bool has_previous_response,
    UnsupportedMediaPolicy media_policy) {
  NormalizedResponsesInput result;
  const auto input_it = body.find("input");
  if (input_it == body.end() || input_it->is_null()) {
    if (!has_previous_response) {
      throw ResponsesHttpError(400, "input is required",
                               "invalid_request_error", "missing_input",
                               "input");
    }
    return result;
  }

  if (input_it->is_string()) {
    const std::string text = input_it->get<std::string>();
    OrderedJson msg = OrderedJson::object();
    msg["role"] = "user";
    msg["content"] = text;
    result.chat_messages.push_back(std::move(msg));

    OrderedJson stored_item = OrderedJson::object();
    stored_item["id"] = generate_prefixed_id("item");
    stored_item["type"] = "message";
    stored_item["role"] = "user";
    stored_item["content"] = OrderedJson::array(
        {OrderedJson{{"type", "input_text"}, {"text", text}}});
    result.stored_input_items.push_back(std::move(stored_item));
    return result;
  }

  if (!input_it->is_array()) {
    throw ResponsesHttpError(400, "input must be a string or an array of items",
                             "invalid_request_error", "invalid_input", "input");
  }

  // Determine the last assistant-like index inside `input` so prior turns are
  // treated as historical under UnsupportedMediaPolicy::StripHistorical.
  std::ptrdiff_t last_assistant_item_idx = -1;
  const auto &items = *input_it;
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (!items[i].is_object()) {
      continue;
    }
    const std::string itype = items[i].value("type", "");
    const std::string role = message_role_of(items[i]);
    if (itype == "function_call" || itype == "reasoning" ||
        role == "assistant") {
      last_assistant_item_idx = static_cast<std::ptrdiff_t>(i);
    }
  }

  // Track a pending assistant turn so consecutive reasoning + message + function_call
  // items coalesce cleanly into a single ChatML assistant turn.
  std::optional<OrderedJson> pending_assistant;
  auto flush_pending_assistant = [&]() {
    if (pending_assistant.has_value()) {
      result.chat_messages.push_back(std::move(*pending_assistant));
      pending_assistant.reset();
    }
  };
  auto ensure_pending_assistant = [&]() -> OrderedJson & {
    if (!pending_assistant.has_value()) {
      OrderedJson msg = OrderedJson::object();
      msg["role"] = "assistant";
      msg["content"] = "";
      pending_assistant = std::move(msg);
    }
    return *pending_assistant;
  };

  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto &item = items[i];
    if (!item.is_object()) {
      throw ResponsesHttpError(400, "input items must be JSON objects",
                               "invalid_request_error", "invalid_input",
                               "input");
    }
    const bool is_historical =
        static_cast<std::ptrdiff_t>(i) <= last_assistant_item_idx;

    OrderedJson stored_copy = item;
    if (!stored_copy.contains("id") || !stored_copy.at("id").is_string() ||
        stored_copy.at("id").get_ref<const std::string &>().empty()) {
      stored_copy["id"] = generate_prefixed_id("item");
    }
    result.stored_input_items.push_back(std::move(stored_copy));

    const std::string itype = item.value("type", "");
    if (itype == "item_reference") {
      continue;
    }

    if (itype == "reasoning") {
      const std::string rtext = extract_reasoning_item_text(item);
      if (!rtext.empty()) {
        auto &asst = ensure_pending_assistant();
        if (asst.contains("reasoning_content") &&
            asst.at("reasoning_content").is_string() &&
            !asst.at("reasoning_content").get_ref<const std::string &>().empty()) {
          asst["reasoning_content"] =
              asst.at("reasoning_content").get<std::string>() + "\n" + rtext;
        } else {
          asst["reasoning_content"] = rtext;
        }
      }
      continue;
    }

    if (itype == "function_call") {
      const std::string call_id =
          item.value("call_id", item.value("id", generate_prefixed_id("call")));
      const std::string name = item.value("name", "");
      if (name.empty()) {
        throw ResponsesHttpError(400, "function_call item requires name",
                                 "invalid_request_error", "invalid_input",
                                 "input");
      }
      std::string args = "{}";
      if (const auto ait = item.find("arguments");
          ait != item.end() && !ait->is_null()) {
        args = ait->is_string() ? ait->get<std::string>() : ait->dump();
      }
      auto &asst = ensure_pending_assistant();
      if (!asst.contains("tool_calls") || !asst.at("tool_calls").is_array()) {
        asst["tool_calls"] = OrderedJson::array();
      }
      OrderedJson tc = OrderedJson::object();
      tc["id"] = call_id;
      tc["type"] = "function";
      tc["function"] = OrderedJson{{"name", name}, {"arguments", args}};
      asst["tool_calls"].push_back(std::move(tc));
      continue;
    }

    if (itype == "function_call_output") {
      flush_pending_assistant();
      const std::string call_id = item.value("call_id", "");
      std::string output_text;
      if (const auto oit = item.find("output"); oit != item.end()) {
        output_text = extract_parts_text(*oit, is_historical, media_policy,
                                         result.stripped_media_count, "input");
      }
      OrderedJson msg = OrderedJson::object();
      msg["role"] = "tool";
      msg["tool_call_id"] = call_id;
      msg["content"] = std::move(output_text);
      result.chat_messages.push_back(std::move(msg));
      continue;
    }

    if (itype == "message" || (itype.empty() && item.contains("role"))) {
      std::string role = message_role_of(item);
      if (role.empty()) {
        throw ResponsesHttpError(400, "message item requires string role",
                                 "invalid_request_error", "invalid_input",
                                 "input");
      }
      if (role == "developer") {
        role = "system";
      }
      std::string text;
      if (const auto cit = item.find("content"); cit != item.end()) {
        text = extract_parts_text(*cit, is_historical, media_policy,
                                  result.stripped_media_count, "input");
      }
      if (role == "assistant") {
        auto &asst = ensure_pending_assistant();
        if (!text.empty()) {
          const std::string existing = asst.value("content", "");
          asst["content"] = existing.empty() ? text : (existing + "\n" + text);
        }
        if (item.contains("reasoning_content") &&
            item.at("reasoning_content").is_string()) {
          asst["reasoning_content"] = item.at("reasoning_content");
        }
      } else {
        if (role == "system") {
          text = strip_client_budget_markers(
              strip_leading_billing_header_line(text));
          if (is_ascii_whitespace_only(text)) {
            continue;
          }
        }
        flush_pending_assistant();
        OrderedJson msg = OrderedJson::object();
        msg["role"] = std::move(role);
        msg["content"] = std::move(text);
        result.chat_messages.push_back(std::move(msg));
      }
      continue;
    }

    throw ResponsesHttpError(
        400, "Unsupported Responses input item type '" + itype + "'",
        "invalid_request_error", "invalid_input", "input");
  }

  flush_pending_assistant();
  return result;
}

OrderedJson prepend_instructions_to_messages(
    const std::optional<std::string> &instructions,
    std::vector<OrderedJson> messages) {
  OrderedJson out = OrderedJson::array();
  std::string combined_sys;
  if (instructions.has_value() && !instructions->empty()) {
    combined_sys = *instructions;
  }
  for (auto &msg : messages) {
    if (message_role_of(msg) == "system") {
      const std::string c = msg.value("content", "");
      if (!c.empty()) {
        if (!combined_sys.empty()) {
          combined_sys += "\n\n";
        }
        combined_sys += c;
      }
    }
  }
  if (!combined_sys.empty()) {
    OrderedJson sys = OrderedJson::object();
    sys["role"] = "system";
    sys["content"] = std::move(combined_sys);
    out.push_back(std::move(sys));
  }
  for (auto &msg : messages) {
    if (message_role_of(msg) != "system") {
      out.push_back(std::move(msg));
    }
  }
  return out;
}

struct ReasoningResolution {
  OrderedJson template_kwargs = OrderedJson::object();
  std::optional<std::string> requested_effort;
  std::optional<std::int32_t> explicit_budget_tokens;
  std::optional<ThinkingBudget> thinking_budget;
};

std::optional<ThinkingBudget> build_thinking_budget(
    std::int32_t budget_tokens, const Tokenizer &tok,
    bool start_in_thinking) {
  const auto start_id = tok.lookup_token_id("<think>");
  const auto end_id = tok.lookup_token_id("</think>");
  if (!end_id.has_value()) {
    return std::nullopt;
  }
  ThinkingBudget tb;
  tb.budget = std::max<std::int32_t>(0, budget_tokens);
  tb.start_in_thinking = start_in_thinking;
  if (start_id.has_value()) {
    tb.start_token_ids = {static_cast<std::int32_t>(*start_id)};
  }
  tb.end_token_ids = {static_cast<std::int32_t>(*end_id)};
  const auto force_ids = tok.encode("\n</think>\n\n");
  if (std::find(force_ids.begin(), force_ids.end(), *end_id) !=
      force_ids.end()) {
    tb.force_token_ids.reserve(force_ids.size());
    for (const int id : force_ids) {
      tb.force_token_ids.push_back(static_cast<std::int32_t>(id));
    }
  }
  return tb;
}

std::optional<std::int32_t> compute_scaled_responses_effort_budget(
    std::string_view effort,
    const std::map<std::string, std::int32_t> &budgets,
    std::int32_t max_new_tokens,
    ThinkingControlMode mode) {
  std::string key(effort);
  if (key == "med" || key == "auto") key = "medium";
  if (key == "ultra") key = "max";
  if (key == "xhigh" || key == "max") {
    if (const auto it = budgets.find(key); it != budgets.end() && it->second > 0) {
      return it->second;
    }
    return std::nullopt;
  }
  std::int32_t cfg_val = 0;
  if (const auto it = budgets.find(key); it != budgets.end()) {
    cfg_val = it->second;
  } else if (key == "minimal") {
    cfg_val = 512;
  } else if (key == "low") {
    cfg_val = 1024;
  } else if (key == "medium") {
    cfg_val = 4096;
  } else if (key == "high") {
    cfg_val = 16384;
  } else {
    return std::nullopt;
  }
  if (cfg_val <= 0) {
    return std::nullopt;
  }
  if (max_new_tokens < 64) {
    return mode == ThinkingControlMode::BudgetSynthesized
               ? std::optional<std::int32_t>(cfg_val)
               : std::nullopt;
  }
  std::int32_t scaled = cfg_val;
  if (key == "minimal") {
    scaled = std::min(cfg_val, std::max<std::int32_t>(16, max_new_tokens / 5));
  } else if (key == "low") {
    scaled =
        std::min(cfg_val, std::max<std::int32_t>(32, (max_new_tokens * 3) / 10));
  } else if (key == "medium") {
    scaled =
        std::min(cfg_val, std::max<std::int32_t>(64, (max_new_tokens * 3) / 5));
  } else if (key == "high") {
    scaled =
        std::min(cfg_val, std::max<std::int32_t>(128, (max_new_tokens * 4) / 5));
  }
  return scaled > 0 ? std::optional<std::int32_t>(scaled) : std::nullopt;
}

ReasoningResolution resolve_responses_reasoning(
    const OrderedJson &body, const ThinkingCapabilities &caps,
    bool caller_had_thinking_budget) {
  ReasoningResolution out;
  out.template_kwargs["preserve_thinking"] = true;
  out.template_kwargs["clear_thinking"] = false;

  auto parse_nonneg_budget = [&](const OrderedJson &val,
                                 const char *param_name) {
    if (!val.is_number_integer()) {
      throw ResponsesHttpError(400,
                               std::string(param_name) + " must be an integer",
                               "invalid_request_error", std::nullopt,
                               param_name);
    }
    const auto v = val.get<std::int64_t>();
    if (v < 0) {
      throw ResponsesHttpError(400, std::string(param_name) + " must be >= 0",
                               "invalid_request_error", std::nullopt,
                               param_name);
    }
    out.explicit_budget_tokens = static_cast<std::int32_t>(
        std::min<std::int64_t>(v, std::numeric_limits<std::int32_t>::max()));
  };

  if (const auto tb_it = body.find("thinking_budget");
      tb_it != body.end() && !tb_it->is_null()) {
    parse_nonneg_budget(*tb_it, "thinking_budget");
  }

  if (const auto kw_it = body.find("chat_template_kwargs");
      kw_it != body.end() && !kw_it->is_null()) {
    if (!kw_it->is_object()) {
      throw ResponsesHttpError(400, "chat_template_kwargs must be an object",
                               "invalid_request_error", std::nullopt,
                               "chat_template_kwargs");
    }
    for (const auto &item : kw_it->items()) {
      out.template_kwargs[item.key()] = item.value();
    }
  }

  if (const auto th_it = body.find("thinking");
      th_it != body.end() && !th_it->is_null()) {
    if (!th_it->is_object()) {
      throw ResponsesHttpError(400, "thinking must be an object",
                               "invalid_request_error", std::nullopt,
                               "thinking");
    }
    if (const auto type_it = th_it->find("type");
        type_it != th_it->end() && !type_it->is_null()) {
      if (!type_it->is_string()) {
        throw ResponsesHttpError(400, "thinking.type must be a string",
                                 "invalid_request_error", std::nullopt,
                                 "thinking.type");
      }
      const std::string ttype =
          trim_and_lower_ascii(type_it->get_ref<const std::string &>());
      if (ttype == "enabled" || ttype == "adaptive") {
        out.template_kwargs["enable_thinking"] = true;
        if (const auto bt_it = th_it->find("budget_tokens");
            bt_it != th_it->end() && !bt_it->is_null()) {
          parse_nonneg_budget(*bt_it, "thinking.budget_tokens");
          caller_had_thinking_budget = true;
        }
      } else if (ttype == "disabled") {
        out.template_kwargs["enable_thinking"] = false;
      }
    } else if (const auto bt_it = th_it->find("budget_tokens");
               bt_it != th_it->end() && !bt_it->is_null()) {
      parse_nonneg_budget(*bt_it, "thinking.budget_tokens");
      caller_had_thinking_budget = true;
    }
  }

  if (const auto et_it = body.find("enable_thinking");
      et_it != body.end() && !et_it->is_null()) {
    if (!et_it->is_boolean()) {
      throw ResponsesHttpError(400, "enable_thinking must be a boolean",
                               "invalid_request_error", std::nullopt,
                               "enable_thinking");
    }
    out.template_kwargs["enable_thinking"] = et_it->get<bool>();
  }

  bool has_top_reasoning_effort = false;
  if (const auto r_it = body.find("reasoning");
      r_it != body.end() && !r_it->is_null()) {
    if (!r_it->is_object()) {
      throw ResponsesHttpError(400, "reasoning must be an object",
                               "invalid_request_error", std::nullopt,
                               "reasoning");
    }
    if (const auto e_it = r_it->find("effort");
        e_it != r_it->end() && !e_it->is_null()) {
      if (!e_it->is_string()) {
        throw ResponsesHttpError(400, "reasoning.effort must be a string",
                                 "invalid_request_error", std::nullopt,
                                 "reasoning.effort");
      }
      out.template_kwargs["reasoning_effort"] = e_it->get<std::string>();
      has_top_reasoning_effort = true;
    }
    if (const auto bt_it = r_it->find("budget_tokens");
        bt_it != r_it->end() && !bt_it->is_null()) {
      parse_nonneg_budget(*bt_it, "reasoning.budget_tokens");
      caller_had_thinking_budget = true;
    } else if (const auto mt_it = r_it->find("max_tokens");
               mt_it != r_it->end() && !mt_it->is_null()) {
      parse_nonneg_budget(*mt_it, "reasoning.max_tokens");
      caller_had_thinking_budget = true;
    }
  }
  if (!has_top_reasoning_effort) {
    if (const auto re_it = body.find("reasoning_effort");
        re_it != body.end() && !re_it->is_null()) {
      if (!re_it->is_string()) {
        throw ResponsesHttpError(400, "reasoning_effort must be a string",
                                 "invalid_request_error", std::nullopt,
                                 "reasoning_effort");
      }
      out.template_kwargs["reasoning_effort"] = re_it->get<std::string>();
    }
  }

  const bool thinking_explicitly_disabled =
      out.template_kwargs.contains("enable_thinking") &&
      out.template_kwargs.at("enable_thinking").is_boolean() &&
      !out.template_kwargs.at("enable_thinking").get<bool>();
  if (thinking_explicitly_disabled && !caller_had_thinking_budget) {
    out.explicit_budget_tokens.reset();
  }

  const auto eff_it = out.template_kwargs.find("reasoning_effort");
  if (eff_it == out.template_kwargs.end()) {
    return out;
  }
  if (eff_it->is_null() || !eff_it->is_string()) {
    out.template_kwargs.erase("reasoning_effort");
    return out;
  }
  const std::string raw =
      trim_and_lower_ascii(eff_it->get_ref<const std::string &>());
  if (raw.empty()) {
    out.template_kwargs.erase("reasoning_effort");
    return out;
  }
  if (raw == "none" || raw == "off" || raw == "disabled") {
    out.template_kwargs["enable_thinking"] = false;
    out.template_kwargs.erase("reasoning_effort");
    out.requested_effort.reset();
    if (!caller_had_thinking_budget) {
      out.explicit_budget_tokens.reset();
    }
    return out;
  }
  if (thinking_explicitly_disabled) {
    out.template_kwargs.erase("reasoning_effort");
    out.requested_effort.reset();
    return out;
  }

  out.requested_effort = raw;
  if (!caps.supported) {
    out.template_kwargs.erase("reasoning_effort");
    return out;
  }
  if (caps.mode == ThinkingControlMode::BudgetSynthesized) {
    if (!out.template_kwargs.contains("enable_thinking") &&
        !caps.default_enabled) {
      out.template_kwargs["enable_thinking"] = true;
    }
    out.template_kwargs.erase("reasoning_effort");
    return out;
  }

  out.template_kwargs["enable_thinking"] = true;
  if (!caps.reasoning_effort.supported) {
    out.template_kwargs.erase("reasoning_effort");
    return out;
  }

  const auto &levels = caps.reasoning_effort.levels;
  if (levels.empty()) {
    out.template_kwargs["reasoning_effort"] = raw;
    return out;
  }
  const auto has_level = [&](std::string_view lvl) {
    return std::find(levels.begin(), levels.end(), lvl) != levels.end();
  };
  if (has_level(raw)) {
    out.template_kwargs["reasoning_effort"] = raw;
    return out;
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
    out.template_kwargs["reasoning_effort"] = lowest_active_level();
    return out;
  }
  if (raw == "high") {
    if (has_level("xhigh")) {
      out.template_kwargs["reasoning_effort"] = "xhigh";
    } else if (has_level("max")) {
      out.template_kwargs["reasoning_effort"] = "max";
    } else if (has_level("medium")) {
      out.template_kwargs["reasoning_effort"] = "medium";
    } else {
      out.template_kwargs["reasoning_effort"] = levels.back();
    }
    return out;
  }
  if (raw == "max" || raw == "ultra" || raw == "xhigh") {
    out.template_kwargs["reasoning_effort"] = levels.back();
    return out;
  }
  if ((raw == "med" || raw == "auto") && has_level("medium")) {
    out.template_kwargs["reasoning_effort"] = "medium";
    return out;
  }
  if (!caps.reasoning_effort.default_level.empty()) {
    out.template_kwargs["reasoning_effort"] = caps.reasoning_effort.default_level;
  } else {
    out.template_kwargs.erase("reasoning_effort");
  }
  return out;
}

std::string_view safe_decode_token_bytes(const Tokenizer &tok,
                                         std::int32_t token_id) noexcept {
  const int id = static_cast<int>(token_id);
  if (!tok.is_valid_token(id)) {
    return {};
  }
  try {
    return tok.decode_token_bytes(id, true);
  } catch (...) {
    return {};
  }
}

OrderedJson make_reasoning_part(std::string_view text) {
  OrderedJson p = OrderedJson::object();
  p["type"] = "reasoning_text";
  p["text"] = text;
  return p;
}

OrderedJson make_output_text_part(std::string_view text) {
  OrderedJson p = OrderedJson::object();
  p["type"] = "output_text";
  p["annotations"] = OrderedJson::array();
  p["text"] = text;
  return p;
}

OrderedJson make_reasoning_item(std::string_view id, std::string_view status,
                                OrderedJson content) {
  OrderedJson item = OrderedJson::object();
  item["id"] = id;
  item["type"] = "reasoning";
  item["status"] = status;
  item["summary"] = OrderedJson::array();
  item["content"] = std::move(content);
  return item;
}

OrderedJson make_message_item(std::string_view id, std::string_view status,
                              OrderedJson content) {
  OrderedJson item = OrderedJson::object();
  item["id"] = id;
  item["type"] = "message";
  item["status"] = status;
  item["role"] = "assistant";
  item["content"] = std::move(content);
  return item;
}

OrderedJson make_function_call_item(std::string_view id,
                                    std::string_view call_id,
                                    std::string_view name,
                                    std::string_view arguments,
                                    std::string_view status) {
  OrderedJson item = OrderedJson::object();
  item["id"] = id;
  item["type"] = "function_call";
  item["status"] = status;
  item["call_id"] = call_id;
  item["name"] = name;
  item["arguments"] = arguments;
  return item;
}

struct PreparedResponsesRequest {
  std::shared_ptr<ModelInstance> target;
  std::string requested_model;
  std::optional<std::string> instructions;
  std::optional<std::string> wire_instructions;
  std::optional<std::string> previous_response_id;
  std::shared_ptr<const StoredResponseRecord> parent_record;
  bool store = true;
  bool stream = false;
  bool parallel_tool_calls = true;
  OrderedJson metadata = OrderedJson::object();

  NormalizedToolsResult tools;
  ParsedTextFormat text_format;
  ResolvedSampling sampling;
  ThinkingCapabilities thinking_caps;
  ReasoningResolution reasoning;
  RequestIntentProfile intent;
  std::vector<std::string> stop_strings;
  std::optional<std::int32_t> requested_max_output_tokens;
  std::int32_t max_new_tokens = 1;
  std::optional<std::int32_t> clamped_max_tokens;
  std::size_t stripped_media_count = 0;

  std::uint64_t prefix_env_hash = 0;
  std::uint64_t system_tools_sig_hash = 0;
  std::string root_session_id;
  std::string explicit_thread_id;
  std::string supersede_key;
  bool background_auxiliary = false;
  std::uint64_t session_id_hash = 0;
  bool preserve_thinking = true;

  std::vector<OrderedJson> delta_input_chat_messages;
  std::vector<OrderedJson> stored_input_items;
  OrderedJson session_identity_messages = OrderedJson::array();

  std::shared_ptr<const std::vector<std::int32_t>> prompt_tokens;
  std::vector<PrefixCheckpointTarget> checkpoint_targets;
  bool prompt_opens_think = false;
  bool used_token_chain_fast_path = false;
  std::optional<PromptLookupMode> prompt_lookup;
};

ClientSessionIdentity extract_responses_session_identity(
    const httplib::Request &http_req, const OrderedJson &body,
    const std::vector<OrderedJson> &chat_msgs, RequestIntentKind kind) {
  std::uint64_t fp = 0;
  for (const auto &m : chat_msgs) {
    if (m.is_object() && message_role_of(m) != "system") {
      fp = hash_ordered_json_64(m);
      break;
    }
  }
  return resolve_client_session_identity(
      [&http_req](std::string_view key) {
        return http_req.get_header_value(std::string(key));
      },
      body, fp, kind);
}

OrderedJson build_response_envelope(
    const std::string &response_id, std::int64_t created_at,
    const PreparedResponsesRequest &req, std::string_view status,
    OrderedJson output_items, const OrderedJson &usage,
    const OrderedJson &incomplete_details, const OrderedJson &error_obj) {
  OrderedJson r = OrderedJson::object();
  r["id"] = response_id;
  r["object"] = "response";
  r["created_at"] = created_at;
  r["status"] = status;
  r["completed_at"] =
      (status == "completed") ? OrderedJson(unix_timestamp_now())
                              : OrderedJson(nullptr);
  r["error"] = error_obj;
  r["incomplete_details"] = incomplete_details;
  r["instructions"] = req.wire_instructions.has_value()
                          ? OrderedJson(*req.wire_instructions)
                          : OrderedJson(nullptr);
  r["max_output_tokens"] = req.requested_max_output_tokens.has_value()
                               ? OrderedJson(*req.requested_max_output_tokens)
                               : OrderedJson(nullptr);
  r["metadata"] = req.metadata;
  r["model"] = req.requested_model;
  r["output"] = std::move(output_items);
  r["parallel_tool_calls"] = req.parallel_tool_calls;
  r["previous_response_id"] =
      req.previous_response_id.has_value()
          ? OrderedJson(*req.previous_response_id)
          : OrderedJson(nullptr);
  OrderedJson reasoning_obj = OrderedJson::object();
  reasoning_obj["effort"] = req.reasoning.requested_effort.has_value()
                                ? OrderedJson(*req.reasoning.requested_effort)
                                : OrderedJson(nullptr);
  reasoning_obj["summary"] = nullptr;
  r["reasoning"] = std::move(reasoning_obj);
  r["store"] = req.store;
  r["temperature"] = req.sampling.spec.temperature;
  r["text"] = OrderedJson{{"format", req.text_format.wire_format}};
  r["tool_choice"] = req.tools.wire_tool_choice;
  r["tools"] = req.tools.wire_tools;
  r["top_p"] = req.sampling.spec.top_p;
  r["truncation"] = "disabled";
  r["usage"] = usage;
  return r;
}

OrderedJson build_usage_json(std::size_t input_tokens,
                             std::uint64_t cached_tokens,
                             std::size_t output_tokens,
                             std::size_t reasoning_tokens) {
  const std::uint64_t clamped_cached =
      std::min<std::uint64_t>(cached_tokens, input_tokens);
  OrderedJson usage = OrderedJson::object();
  usage["input_tokens"] = input_tokens;
  usage["input_tokens_details"] =
      OrderedJson{{"cached_tokens", clamped_cached}};
  usage["output_tokens"] = output_tokens;
  usage["output_tokens_details"] =
      OrderedJson{{"reasoning_tokens", reasoning_tokens}};
  usage["total_tokens"] = input_tokens + output_tokens;
  return usage;
}

OrderedJson build_assistant_history_message(
    const std::string &reasoning_text, const std::string &content_text,
    const std::vector<ParsedToolCall> &tool_calls,
    const std::vector<std::string> &call_ids) {
  OrderedJson msg = OrderedJson::object();
  msg["role"] = "assistant";
  msg["content"] = content_text;
  if (!reasoning_text.empty()) {
    msg["reasoning_content"] = reasoning_text;
  }
  if (!tool_calls.empty()) {
    OrderedJson tcs = OrderedJson::array();
    for (std::size_t i = 0; i < tool_calls.size(); ++i) {
      const std::string &cid =
          (i < call_ids.size() && !call_ids[i].empty()) ? call_ids[i]
                                                        : tool_calls[i].id;
      OrderedJson tc = OrderedJson::object();
      tc["id"] = cid;
      tc["type"] = "function";
      tc["function"] = OrderedJson{{"name", tool_calls[i].name},
                                   {"arguments", tool_calls[i].arguments}};
      tcs.push_back(std::move(tc));
    }
    msg["tool_calls"] = std::move(tcs);
  }
  return msg;
}

// Build committed token sequence including the closing assistant turn (<|im_end|>\n)
// for O(delta) continuation on the subsequent previous_response_id turn.
std::shared_ptr<const std::vector<std::int32_t>> build_committed_turn_tokens(
    const std::vector<std::int32_t> &prompt_tokens,
    const std::vector<std::int32_t> &emitted_tokens,
    const Tokenizer &tok) {
  if (!tok.lookup_token_id("<|im_end|>").has_value()) {
    return nullptr;
  }
  const std::vector<int> close_ids = tok.encode("<|im_end|>\n");
  if (close_ids.empty()) {
    return nullptr;
  }
  auto combined = std::make_shared<std::vector<std::int32_t>>();
  combined->reserve(prompt_tokens.size() + emitted_tokens.size() +
                    close_ids.size());
  combined->insert(combined->end(), prompt_tokens.begin(), prompt_tokens.end());
  combined->insert(combined->end(), emitted_tokens.begin(),
                   emitted_tokens.end());
  for (const int id : close_ids) {
    combined->push_back(static_cast<std::int32_t>(id));
  }
  return combined;
}

void store_completed_response(
    ResponsesStore &store, PromptPreparationCache &prep_cache,
    const PreparedResponsesRequest &req, const std::string &response_id,
    const OrderedJson &final_response_body, const std::string &status,
    bool stopped_by_string, const std::string &reasoning_text,
    const std::string &content_text,
    const std::vector<ParsedToolCall> &tool_calls,
    const std::vector<std::string> &call_ids,
    const std::vector<std::int32_t> &emitted_tokens) {
  if (!req.store) {
    return;
  }

  std::vector<OrderedJson> turn_msgs = req.delta_input_chat_messages;
  OrderedJson assistant_msg = build_assistant_history_message(
      reasoning_text, content_text, tool_calls, call_ids);
  turn_msgs.push_back(assistant_msg);

  auto dag_node = make_response_context_node(
      req.parent_record != nullptr ? req.parent_record->context_dag : nullptr,
      std::move(turn_msgs));

  std::shared_ptr<const std::vector<std::int32_t>> committed_tokens;
  if (status == "completed" && !stopped_by_string &&
      req.prompt_tokens != nullptr && !req.prompt_tokens->empty()) {
    committed_tokens = build_committed_turn_tokens(
        *req.prompt_tokens, emitted_tokens, *req.target->tokenizer);

    // Also record closed assistant turn tokens in L3 cache if we can slice them cleanly.
    std::size_t history_end = 0;
    for (const auto &c : req.checkpoint_targets) {
      if (c.kind == PrefixCheckpointKind::PreGenHistory) {
        history_end = std::max<std::size_t>(history_end, c.token_offset);
      }
    }
    if (committed_tokens != nullptr && history_end > 0U &&
        history_end < committed_tokens->size()) {
      std::vector<std::int32_t> asst_turn_tokens(
          committed_tokens->begin() + static_cast<std::ptrdiff_t>(history_end),
          committed_tokens->end());
      prep_cache.record_assistant_turn_tokens(
          assistant_msg, std::move(asst_turn_tokens), req.target->id);
    }
  }

  std::vector<PrefixCheckpointTarget> base_ckpts;
  base_ckpts.reserve(req.checkpoint_targets.size());
  for (const auto &c : req.checkpoint_targets) {
    if (c.kind == PrefixCheckpointKind::SharedPinned) {
      base_ckpts.push_back(c);
    }
  }

  StoredResponseRecord rec;
  rec.id = response_id;
  rec.root_session_id = req.root_session_id;
  rec.explicit_thread_id = req.explicit_thread_id;
  rec.session_id_hash = req.session_id_hash;
  rec.stream_role = to_session_stream_role(req.intent.kind);
  rec.model_id = req.target->id;
  rec.prefix_env_hash = req.prefix_env_hash;
  rec.preserve_thinking = req.preserve_thinking;
  rec.response_body = final_response_body;
  rec.input_items = req.stored_input_items;
  rec.context_dag = std::move(dag_node);
  rec.committed_turn_tokens = std::move(committed_tokens);
  rec.base_checkpoints = std::move(base_ckpts);
  rec.created_at = std::chrono::steady_clock::now();

  store.put(std::move(rec));
}

bool prepare_responses_request(
    const ServeConfig &config, MultiModelHost &host, ResponsesStore &store,
    PromptPreparationCache &prep_cache, const OpenAIResponsesCallbacks &cbs,
    const httplib::Request &http_req, httplib::Response &http_res,
    bool count_tokens_only, PreparedResponsesRequest &out) {
  auto is_cancelled = [&]() -> bool {
    return cbs.is_disconnected && cbs.is_disconnected(http_req);
  };
  if (is_cancelled()) {
    http_res.status = 499;
    return false;
  }

  OrderedJson body;
  try {
    body = OrderedJson::parse(http_req.body);
  } catch (const std::exception &err) {
    write_openai_error(http_res, 400,
                       std::string("Invalid JSON body: ") + err.what(),
                       "invalid_request_error", "invalid_json");
    return false;
  }
  if (!body.is_object()) {
    write_openai_error(http_res, 400, "Request body must be a JSON object",
                       "invalid_request_error", "invalid_request");
    return false;
  }

  std::shared_ptr<ModelInstance> target;
  if (cbs.resolve_model) {
    target = cbs.resolve_model(body, http_res);
  } else {
    const std::string req_model =
        body.contains("model") && body.at("model").is_string()
            ? body.at("model").get<std::string>()
            : host.primary_model_id();
    target = host.find_model(req_model);
    if (target == nullptr) {
      write_openai_error(http_res, 404, "Model '" + req_model + "' not found",
                         "invalid_request_error", "model_not_found", "model");
    }
  }
  if (target == nullptr) {
    return false;
  }

  host.touch_model_activity(target->id);
  const bool caller_explicit_thinking = has_explicit_thinking_config(body);
  const bool caller_had_thinking_budget =
      body.contains("thinking_budget") && !body.at("thinking_budget").is_null();
  const bool caller_explicit_max_tokens = has_explicit_max_tokens_config(body);
  const bool omitted_temp_candidate = is_omitted_thinking_temperature_candidate(
      body, target->generation_defaults, target->chat_template.get());
  apply_generation_defaults_ordered(body, target->generation_defaults,
                                    target->chat_template.get());

  out.target = target;
  out.requested_model =
      (body.contains("model") && body.at("model").is_string() &&
       !body.at("model").get_ref<const std::string &>().empty())
          ? body.at("model").get<std::string>()
          : target->id;

  try {
    if (const auto s_it = body.find("stream");
        s_it != body.end() && !s_it->is_null()) {
      if (!s_it->is_boolean()) {
        throw ResponsesHttpError(400, "stream must be a boolean",
                                 "invalid_request_error", std::nullopt,
                                 "stream");
      }
      out.stream = s_it->get<bool>();
    }
    if (const auto st_it = body.find("store");
        st_it != body.end() && !st_it->is_null()) {
      if (!st_it->is_boolean()) {
        throw ResponsesHttpError(400, "store must be a boolean",
                                 "invalid_request_error", std::nullopt,
                                 "store");
      }
      out.store = st_it->get<bool>();
    }
    if (const auto pt_it = body.find("parallel_tool_calls");
        pt_it != body.end() && !pt_it->is_null()) {
      if (!pt_it->is_boolean()) {
        throw ResponsesHttpError(400, "parallel_tool_calls must be a boolean",
                                 "invalid_request_error", std::nullopt,
                                 "parallel_tool_calls");
      }
      out.parallel_tool_calls = pt_it->get<bool>();
    }
    if (const auto m_it = body.find("metadata");
        m_it != body.end() && !m_it->is_null()) {
      if (!m_it->is_object()) {
        throw ResponsesHttpError(400, "metadata must be an object",
                                 "invalid_request_error", std::nullopt,
                                 "metadata");
      }
      out.metadata = *m_it;
    }
    if (const auto inst_it = body.find("instructions");
        inst_it != body.end() && !inst_it->is_null()) {
      if (!inst_it->is_string()) {
        throw ResponsesHttpError(400, "instructions must be a string",
                                 "invalid_request_error", std::nullopt,
                                 "instructions");
      }
      const std::string raw_inst = inst_it->get<std::string>();
      out.wire_instructions = raw_inst;
      std::string cleaned_inst =
          strip_client_budget_markers(strip_leading_billing_header_line(raw_inst));
      if (!is_ascii_whitespace_only(cleaned_inst)) {
        out.instructions = std::move(cleaned_inst);
      }
    }

    if (const auto prev_it = body.find("previous_response_id");
        prev_it != body.end() && !prev_it->is_null()) {
      if (!prev_it->is_string()) {
        throw ResponsesHttpError(400, "previous_response_id must be a string",
                                 "invalid_request_error", std::nullopt,
                                 "previous_response_id");
      }
      const std::string prev_id = prev_it->get<std::string>();
      if (!prev_id.empty()) {
        out.previous_response_id = prev_id;
        out.parent_record = store.get(prev_id);
        if (out.parent_record == nullptr) {
          throw ResponsesHttpError(
              404, "Previous response '" + prev_id + "' not found",
              "invalid_request_error", "response_not_found",
              "previous_response_id");
        }
      }
    }

    // Validate structured output text.format BEFORE streaming or tokenizing.
    out.text_format =
        parse_responses_text_format(body, config.strict_json_schema_policy);
    out.sampling = parse_responses_sampling(body, config.clamp_sampling_params);
    out.prompt_lookup = parse_responses_prompt_lookup(body);
    out.stop_strings = parse_stop_strings(body);
    out.tools = normalize_responses_tools(body, cbs.merge_mcp_tools);
    out.thinking_caps = resolve_model_thinking_capabilities(
        target->chat_template.get(), target->tokenizer.get());
    out.reasoning = resolve_responses_reasoning(body, out.thinking_caps,
                                                caller_had_thinking_budget);

    NormalizedResponsesInput norm_input = normalize_responses_input(
        body, out.parent_record != nullptr, config.unsupported_media_policy);
    out.stripped_media_count = norm_input.stripped_media_count;
    out.delta_input_chat_messages = std::move(norm_input.chat_messages);
    out.stored_input_items = std::move(norm_input.stored_input_items);

    OrderedJson delta_msgs_json = OrderedJson::array();
    for (const auto &m : out.delta_input_chat_messages) {
      delta_msgs_json.push_back(m);
    }
    const bool tools_empty = !out.tools.openai_tools.is_array() ||
                             out.tools.openai_tools.empty();
    out.intent = classify_request_intent_prerender(
        caller_explicit_thinking, out.text_format.best_effort_json, out.stream,
        tools_empty, delta_msgs_json, out.instructions.value_or(""));
    if (out.intent.suppress_thinking) {
      apply_intent_thinking_suppression(out.intent, out.thinking_caps,
                                        out.reasoning.template_kwargs);
      out.reasoning.requested_effort.reset();
      out.reasoning.explicit_budget_tokens.reset();
    }

    if (const auto pt = out.reasoning.template_kwargs.find("preserve_thinking");
        pt != out.reasoning.template_kwargs.end() && pt->is_boolean()) {
      out.preserve_thinking = pt->get<bool>();
    }

    // Compute prefix_env_hash = Hash(model_id, instructions, ordered_tools, effective_header_kwargs).
    OrderedJson env_obj = OrderedJson::object();
    env_obj["model_id"] = target->id;
    env_obj["instructions"] = out.instructions.has_value()
                                  ? OrderedJson(*out.instructions)
                                  : OrderedJson(nullptr);
    env_obj["tools"] = out.tools.openai_tools;
    env_obj["template_kwargs"] = out.reasoning.template_kwargs;
    out.prefix_env_hash = hash_ordered_json_64(env_obj);

    const bool inherit_parent_session =
        out.parent_record != nullptr &&
        out.parent_record->session_id_hash != 0ULL &&
        !(out.intent.kind == RequestIntentKind::StructuredClassifier &&
          out.parent_record->stream_role !=
              SessionStreamRole::StructuredClassifier);

    // Derive stable session_id & explicit thread identity across parent chain + headers.
    ClientSessionIdentity sid_info = extract_responses_session_identity(
        http_req, body, out.delta_input_chat_messages, out.intent.kind);
    out.background_auxiliary = sid_info.background_auxiliary;
    out.explicit_thread_id = std::move(sid_info.explicit_thread_id);
    std::string explicit_sid;
    if (inherit_parent_session && !out.parent_record->root_session_id.empty()) {
      explicit_sid = out.parent_record->root_session_id;
      if (out.explicit_thread_id.empty() &&
          !out.parent_record->explicit_thread_id.empty()) {
        out.explicit_thread_id = out.parent_record->explicit_thread_id;
      }
    } else {
      explicit_sid = std::move(sid_info.explicit_session_id);
    }

    // --- O(delta) Token-Chain Continuation Fast Path ---
    bool fast_path_done = false;
    if (out.parent_record != nullptr &&
        out.parent_record->model_id == target->id &&
        out.parent_record->prefix_env_hash == out.prefix_env_hash &&
        out.parent_record->committed_turn_tokens != nullptr &&
        !out.parent_record->committed_turn_tokens->empty() &&
        !out.delta_input_chat_messages.empty() &&
        !out.text_format.best_effort_json) {
      std::string parent_last_role = "assistant";
      if (out.parent_record->context_dag != nullptr &&
          !out.parent_record->context_dag->turn_messages.empty()) {
        parent_last_role = message_role_of(
            out.parent_record->context_dag->turn_messages.back());
      }
      OrderedJson delta_arr = OrderedJson::array();
      for (const auto &m : out.delta_input_chat_messages) {
        delta_arr.push_back(m);
      }
      if (auto delta_res = PromptPreparationCache::try_render_and_encode_delta_turns(
              *target->chat_template, *target->tokenizer, parent_last_role,
              delta_arr, out.reasoning.template_kwargs,
              /*add_generation_prompt=*/true, {}, is_cancelled);
          delta_res.has_value()) {
        const auto &parent_toks = *out.parent_record->committed_turn_tokens;
        auto combined = std::make_shared<std::vector<std::int32_t>>();
        combined->reserve(parent_toks.size() + delta_res->delta_tokens.size());
        combined->insert(combined->end(), parent_toks.begin(), parent_toks.end());
        combined->insert(combined->end(), delta_res->delta_tokens.begin(),
                         delta_res->delta_tokens.end());

        std::vector<PrefixCheckpointTarget> ckpts =
            out.parent_record->base_checkpoints;
        const std::size_t history_tok_end =
            parent_toks.size() + delta_res->delta_history_token_count;
        if (history_tok_end > 0U && history_tok_end < combined->size()) {
          ckpts.push_back(PrefixCheckpointTarget{
              .token_offset = static_cast<std::uint32_t>(history_tok_end),
              .kind = PrefixCheckpointKind::PreGenHistory,
              .pin = false,
          });
        }
        std::sort(ckpts.begin(), ckpts.end(),
                  [](const PrefixCheckpointTarget &a,
                     const PrefixCheckpointTarget &b) {
                    return a.token_offset < b.token_offset;
                  });
        ckpts.erase(
            std::unique(ckpts.begin(), ckpts.end(),
                        [](const PrefixCheckpointTarget &a,
                           const PrefixCheckpointTarget &b) {
                          return a.token_offset == b.token_offset;
                        }),
            ckpts.end());
        ckpts.erase(
            std::remove_if(ckpts.begin(), ckpts.end(),
                           [&](const PrefixCheckpointTarget &c) {
                             return c.token_offset == 0U ||
                                    c.token_offset >= combined->size();
                           }),
            ckpts.end());

        out.prompt_tokens = std::move(combined);
        out.checkpoint_targets = std::move(ckpts);
        out.prompt_opens_think = delta_res->prompt_opens_think;
        if (inherit_parent_session) {
          out.root_session_id = out.parent_record->root_session_id;
          out.session_id_hash = out.parent_record->session_id_hash;
        } else {
          OrderedJson sys_only = OrderedJson::array();
          if (out.instructions.has_value() && !out.instructions->empty()) {
            sys_only.push_back(
                OrderedJson{{"role", "system"}, {"content", *out.instructions}});
          }
          out.system_tools_sig_hash =
              PromptPreparationCache::compute_system_tools_sig_hash(
                  sys_only, out.tools.openai_tools, out.intent.suppress_thinking);
          std::tie(out.root_session_id, out.session_id_hash) =
              PromptPreparationCache::resolve_session_identity(
                  target->id, out.tools.openai_tools, delta_arr, explicit_sid,
                  out.system_tools_sig_hash, out.intent.kind);
        }
        out.used_token_chain_fast_path = true;
        fast_path_done = true;
      }
    }

    // --- Standard / Fallback Path (DAG Expansion + PromptPreparationCache L1/L2/L3) ---
    if (!fast_path_done) {
      std::vector<OrderedJson> full_msgs;
      if (out.parent_record != nullptr &&
          out.parent_record->context_dag != nullptr) {
        full_msgs = materialize_messages(out.parent_record->context_dag.get());
      }
      full_msgs.insert(full_msgs.end(), out.delta_input_chat_messages.begin(),
                       out.delta_input_chat_messages.end());
      if (full_msgs.empty() && !out.instructions.has_value()) {
        throw ResponsesHttpError(400, "input produced zero messages",
                                 "invalid_request_error", "empty_input",
                                 "input");
      }
      OrderedJson ordered_msgs =
          prepend_instructions_to_messages(out.instructions, std::move(full_msgs));
      append_best_effort_json_hint(ordered_msgs,
                                   out.text_format.best_effort_json,
                                   out.text_format.json_schema_hint);

      PreparedPromptPlan plan = prep_cache.prepare_chat_prompt(
          target->id, *target->chat_template, *target->tokenizer, ordered_msgs,
          out.tools.openai_tools, out.reasoning.template_kwargs, {},
          /*tools_pinned=*/false, /*system_pinned=*/false, explicit_sid,
          is_cancelled, out.intent.kind);

      out.prompt_tokens = std::move(plan.prompt_tokens);
      out.checkpoint_targets = std::move(plan.checkpoint_targets);
      out.prompt_opens_think = plan.prompt_opens_think;
      out.system_tools_sig_hash = plan.system_tools_sig_hash;
      out.session_identity_messages = std::move(ordered_msgs);
      if (inherit_parent_session) {
        out.root_session_id = out.parent_record->root_session_id;
        out.session_id_hash = out.parent_record->session_id_hash;
      } else {
        out.root_session_id = std::move(plan.session_id);
        out.session_id_hash = plan.session_id_hash;
      }
    }

    if (out.prompt_tokens == nullptr || out.prompt_tokens->empty()) {
      throw ResponsesHttpError(400, "rendered prompt produced zero tokens",
                               "invalid_request_error", "empty_prompt",
                               "input");
    }

    if (count_tokens_only) {
      return true;
    }

    // Resolve & clamp max_output_tokens with standard context_length_exceeded 400.
    const std::size_t prompt_len = out.prompt_tokens->size();
    const std::size_t max_ctx =
        static_cast<std::size_t>(std::max<std::int32_t>(1, target->max_context));
    const std::int32_t default_max_out =
        target->max_output_tokens > 0
            ? target->max_output_tokens
            : std::min<std::int32_t>(
                  32768, std::max<std::int32_t>(1, target->max_context / 2));

    std::int32_t requested_max = default_max_out;
    const auto parse_max_field = [&](const char *key) -> bool {
      const auto it = body.find(key);
      if (it == body.end() || it->is_null()) {
        return false;
      }
      if (!it->is_number_integer()) {
        throw ResponsesHttpError(400, std::string(key) + " must be an integer",
                                 "invalid_request_error", std::nullopt, key);
      }
      const std::int64_t val = it->get<std::int64_t>();
      if (val <= 0) {
        throw ResponsesHttpError(400, std::string(key) + " must be > 0",
                                 "invalid_request_error", std::nullopt, key);
      }
      requested_max = static_cast<std::int32_t>(
          std::min<std::int64_t>(val, static_cast<std::int64_t>(max_ctx)));
      out.requested_max_output_tokens = requested_max;
      return true;
    };
    if (!parse_max_field("max_output_tokens") &&
        !parse_max_field("max_completion_tokens")) {
      (void)parse_max_field("max_tokens");
    }

    if (prompt_len >= max_ctx) {
      throw ResponsesHttpError(
          400,
          "This model's maximum context length is " + std::to_string(max_ctx) +
              " tokens. However, your input resulted in " +
              std::to_string(prompt_len) +
              " tokens. Please reduce the length of the input.",
          "invalid_request_error", "context_length_exceeded", "input");
    }

    const std::size_t remaining = max_ctx - prompt_len;
    if (static_cast<std::size_t>(requested_max) > remaining) {
      if (config.clamp_max_tokens) {
        out.max_new_tokens = static_cast<std::int32_t>(remaining);
        out.clamped_max_tokens = out.max_new_tokens;
      } else {
        throw ResponsesHttpError(
            400,
            "This model's maximum context length is " +
                std::to_string(max_ctx) + " tokens. However, you requested " +
                std::to_string(prompt_len +
                               static_cast<std::size_t>(requested_max)) +
                " tokens (" + std::to_string(prompt_len) + " in the input, " +
                std::to_string(requested_max) + " in the completion).",
            "invalid_request_error", "context_length_exceeded",
            "max_output_tokens");
      }
    } else {
      out.max_new_tokens = requested_max;
    }

    if (!out.intent.suppress_thinking) {
      if (out.reasoning.explicit_budget_tokens.has_value()) {
        out.reasoning.thinking_budget = build_thinking_budget(
            *out.reasoning.explicit_budget_tokens, *target->tokenizer,
            out.prompt_opens_think);
      } else if (out.thinking_caps.supported &&
                 out.thinking_caps.supports_thinking_budget &&
                 out.reasoning.requested_effort.has_value()) {
        if (const auto scaled_budget = compute_scaled_responses_effort_budget(
                *out.reasoning.requested_effort,
                target->thinking_effort_budgets, out.max_new_tokens,
                out.thinking_caps.mode);
            scaled_budget.has_value()) {
          out.reasoning.thinking_budget = build_thinking_budget(
              *scaled_budget, *target->tokenizer, out.prompt_opens_think);
        }
      }
    }

    const std::optional<std::int32_t> existing_budget =
        out.reasoning.thinking_budget.has_value()
            ? std::optional<std::int32_t>(out.reasoning.thinking_budget->budget)
            : std::nullopt;
    finalize_request_intent_postrender(
        out.intent, caller_explicit_thinking, caller_explicit_max_tokens,
        out.prompt_opens_think, out.max_new_tokens,
        out.clamped_max_tokens.has_value(), out.sampling.spec.explicit_seed,
        existing_budget);
    if (out.intent.kind == RequestIntentKind::BoundedAuxiliary) {
      if (out.intent.synthesized_thinking_budget.has_value()) {
        out.reasoning.thinking_budget = build_thinking_budget(
            *out.intent.synthesized_thinking_budget, *target->tokenizer,
            out.prompt_opens_think);
      }
      if (!inherit_parent_session) {
        const std::string aux_sid =
            extract_responses_session_identity(
                http_req, body, out.delta_input_chat_messages,
                RequestIntentKind::BoundedAuxiliary)
                .explicit_session_id;
        std::tie(out.root_session_id, out.session_id_hash) =
            PromptPreparationCache::resolve_session_identity(
                target->id, out.tools.openai_tools,
                out.session_identity_messages, aux_sid,
                out.system_tools_sig_hash, RequestIntentKind::BoundedAuxiliary);
      }
    } else if (out.clamped_max_tokens.has_value() && out.prompt_opens_think &&
               out.reasoning.thinking_budget.has_value()) {
      const std::int32_t cap =
          out.max_new_tokens >= 256
              ? (out.max_new_tokens - 256)
              : std::max<std::int32_t>(0, out.max_new_tokens / 2);
      out.reasoning.thinking_budget->budget =
          std::min(out.reasoning.thinking_budget->budget, cap);
    }
    out.supersede_key = build_turn_supersede_key(
        out.explicit_thread_id, out.intent, out.background_auxiliary,
        caller_explicit_max_tokens, out.max_new_tokens);
    const bool caller_explicit_top_k =
        body.contains("top_k") && !body.at("top_k").is_null();
    const bool has_tools_or_structured =
        (out.tools.tools_enabled && !tools_empty) ||
        out.text_format.best_effort_json;
    apply_routed_temperature_if_omitted(
        out.sampling.spec, omitted_temp_candidate, target->generation_defaults,
        out.intent, has_tools_or_structured, out.prompt_opens_think,
        out.reasoning.thinking_budget, caller_explicit_top_k);
    if (out.sampling.spec.temperature > 0.0F &&
        !out.sampling.spec.explicit_seed && out.sampling.spec.seed == 0ULL) {
      out.sampling.spec.seed = generate_nonzero_random_seed();
      out.sampling.spec.auto_generated_seed = true;
    }
  } catch (const RequestCancelledException &) {
    if (cbs.on_client_disconnect) {
      cbs.on_client_disconnect(out.stream);
    }
    http_res.status = 499;
    return false;
  } catch (const ResponsesHttpError &err) {
    write_openai_error(http_res, err.status, err.what(), err.type, err.code,
                       err.param);
    return false;
  } catch (const std::exception &err) {
    write_openai_error(http_res, 400, err.what(), "invalid_request_error");
    return false;
  }

  return true;
}

void attach_advisory_headers(httplib::Response &res,
                             const PreparedResponsesRequest &req) {
  if (req.clamped_max_tokens.has_value()) {
    res.set_header("X-MIV-Clamped-Max-Tokens",
                   std::to_string(*req.clamped_max_tokens));
  }
  if (req.sampling.clamped_top_k.has_value()) {
    res.set_header("X-MIV-Clamped-Top-K",
                   std::to_string(*req.sampling.clamped_top_k));
  }
  if (req.stripped_media_count > 0U) {
    res.set_header("X-MIV-Media-Stripped",
                   std::to_string(req.stripped_media_count));
  }
  if (req.text_format.best_effort_json) {
    res.set_header("X-MIV-Structured-Output-Mode", "best_effort_unconstrained");
  }
}

SubmitRequest build_submit_request(const PreparedResponsesRequest &req,
                                   const OpenAIResponsesCallbacks &cbs,
                                   const OrderedJson &raw_body) {
  SubmitRequest submit_req;
  submit_req.prompt_tokens = *req.prompt_tokens;
  submit_req.max_new_tokens = req.max_new_tokens;
  submit_req.sampling = req.sampling.spec;
  submit_req.thinking_budget = req.reasoning.thinking_budget;
  submit_req.emit_started_event = true;
  submit_req.stream_role = to_session_stream_role(req.intent.kind);
  submit_req.session_id = req.root_session_id;
  submit_req.session_id_hash = req.session_id_hash;
  submit_req.checkpoint_targets = req.checkpoint_targets;
  submit_req.prompt_lookup = req.prompt_lookup;
  if (cbs.resolve_priority) {
    submit_req.priority = cbs.resolve_priority(*req.target, raw_body);
  }
  return submit_req;
}

std::string format_sse_event(std::string_view event_type,
                             const OrderedJson &payload) {
  std::string out;
  out.reserve(event_type.size() + 32U);
  out.append("event: ");
  out.append(event_type);
  out.append("\ndata: ");
  out.append(payload.dump());
  out.append("\n\n");
  return out;
}

class ResponsesSseState final {
public:
  ResponsesSseState(std::string response_id, std::int64_t created_at,
                    const PreparedResponsesRequest &req)
      : response_id_(std::move(response_id)), created_at_(created_at),
        req_(req) {}

  bool emit_start(httplib::DataSink &sink) {
    const OrderedJson base = build_response_envelope(
        response_id_, created_at_, req_, "in_progress", OrderedJson::array(),
        OrderedJson(nullptr), OrderedJson(nullptr), OrderedJson(nullptr));
    return write_event(sink, "response.created",
                       OrderedJson{{"response", base}}) &&
           write_event(sink, "response.in_progress",
                       OrderedJson{{"response", base}});
  }

  bool on_delta(httplib::DataSink &sink, const OutputDelta &delta) {
    if (!delta.reasoning.empty()) {
      if (!ensure_reasoning(sink)) {
        return false;
      }
      reasoning_text_ += delta.reasoning;
      OrderedJson ev = OrderedJson::object();
      ev["item_id"] = reasoning_id_;
      ev["output_index"] = reasoning_output_idx_;
      ev["content_index"] = 0;
      ev["delta"] = delta.reasoning;
      if (!write_event(sink, "response.reasoning_text.delta", std::move(ev))) {
        return false;
      }
    }

    if (!delta.content.empty()) {
      if (!close_reasoning(sink, "completed") || !ensure_message(sink)) {
        return false;
      }
      content_text_ += delta.content;
      OrderedJson ev = OrderedJson::object();
      ev["item_id"] = message_id_;
      ev["output_index"] = message_output_idx_;
      ev["content_index"] = 0;
      ev["delta"] = delta.content;
      ev["logprobs"] = OrderedJson::array();
      if (!write_event(sink, "response.output_text.delta", std::move(ev))) {
        return false;
      }
    }

    for (const auto &start : delta.tool_starts) {
      if (!close_reasoning(sink, "completed") ||
          !close_message(sink, "completed")) {
        return false;
      }
      ensure_tool_slot(start.index);
      auto &t = tools_[start.index];
      if (!t.started) {
        t.started = true;
        t.item_id = generate_prefixed_id("fc");
        t.call_id = start.id.empty() ? generate_prefixed_id("call") : start.id;
        t.name = start.name;
        t.output_index = next_output_index_++;
        OrderedJson item = make_function_call_item(
            t.item_id, t.call_id, t.name, "", "in_progress");
        OrderedJson ev = OrderedJson::object();
        ev["output_index"] = t.output_index;
        ev["item"] = std::move(item);
        if (!write_event(sink, "response.output_item.added", std::move(ev))) {
          return false;
        }
      }
    }

    for (const auto &arg : delta.tool_arg_deltas) {
      if (arg.index >= tools_.size() || !tools_[arg.index].started ||
          tools_[arg.index].ended || arg.partial_json.empty()) {
        continue;
      }
      auto &t = tools_[arg.index];
      t.arguments += arg.partial_json;
      OrderedJson ev = OrderedJson::object();
      ev["item_id"] = t.item_id;
      ev["output_index"] = t.output_index;
      ev["delta"] = arg.partial_json;
      if (!write_event(sink, "response.function_call_arguments.delta",
                       std::move(ev))) {
        return false;
      }
    }

    for (const auto &end : delta.tool_ends) {
      if (end.index >= tools_.size() || !tools_[end.index].started ||
          tools_[end.index].ended) {
        continue;
      }
      if (!close_tool(sink, end.index,
                      end.complete ? "completed" : "incomplete")) {
        return false;
      }
    }

    for (const auto &tc : delta.tool_calls) {
      completed_tool_calls_.push_back(tc);
    }

    return true;
  }

  // Closes all open output items, builds final response object, invokes
  // `on_before_terminal` (which MUST persist into ResponsesStore!), and only
  // then flushes the terminal SSE event (`response.completed` / `response.incomplete`).
  bool emit_terminal(
      httplib::DataSink &sink, const std::string &status,
      const OrderedJson &usage,
      const std::function<void(const OrderedJson &final_body)> &on_before_terminal) {
    const char *item_status =
        (status == "completed") ? "completed" : "incomplete";
    if (!close_reasoning(sink, item_status)) {
      return false;
    }
    // If model emitted nothing at all on a clean completion, emit an empty message item.
    if (!reasoning_started_ && !message_started_ && tools_.empty() &&
        status == "completed") {
      if (!ensure_message(sink)) {
        return false;
      }
    }
    if (!close_message(sink, item_status)) {
      return false;
    }
    for (std::size_t i = 0; i < tools_.size(); ++i) {
      if (tools_[i].started && !tools_[i].ended) {
        if (!close_tool(sink, i, item_status)) {
          return false;
        }
      }
    }

    OrderedJson output = OrderedJson::array();
    for (int i = 0; i < next_output_index_; ++i) {
      output.push_back(nullptr);
    }
    if (reasoning_started_) {
      output[static_cast<std::size_t>(reasoning_output_idx_)] =
          make_reasoning_item(reasoning_id_, reasoning_status_,
                              OrderedJson::array(
                                  {make_reasoning_part(reasoning_text_)}));
    }
    if (message_started_) {
      output[static_cast<std::size_t>(message_output_idx_)] =
          make_message_item(message_id_, message_status_,
                            OrderedJson::array(
                                {make_output_text_part(content_text_)}));
    }
    for (const auto &t : tools_) {
      if (!t.started) {
        continue;
      }
      output[static_cast<std::size_t>(t.output_index)] = make_function_call_item(
          t.item_id, t.call_id, t.name, t.arguments, t.status);
    }

    const OrderedJson incomplete_details =
        (status == "incomplete")
            ? OrderedJson{{"reason", "max_output_tokens"}}
            : OrderedJson(nullptr);

    OrderedJson final_body = build_response_envelope(
        response_id_, created_at_, req_, status, std::move(output), usage,
        incomplete_details, OrderedJson(nullptr));

    // Zero-race contract: persist into ResponsesStore BEFORE flushing response.completed!
    if (on_before_terminal) {
      on_before_terminal(final_body);
    }

    const std::string term_event =
        (status == "incomplete") ? "response.incomplete" : "response.completed";
    return write_event(sink, term_event,
                       OrderedJson{{"response", std::move(final_body)}});
  }

  bool emit_failed(httplib::DataSink &sink, const std::string &err_msg) {
    OrderedJson err = OrderedJson::object();
    err["code"] = "server_error";
    err["message"] = err_msg;
    OrderedJson body = build_response_envelope(
        response_id_, created_at_, req_, "failed", OrderedJson::array(),
        OrderedJson(nullptr), OrderedJson(nullptr), std::move(err));
    return write_event(sink, "response.failed",
                       OrderedJson{{"response", std::move(body)}});
  }

  bool emit_cancelled(httplib::DataSink &sink) {
    OrderedJson body = build_response_envelope(
        response_id_, created_at_, req_, "cancelled", OrderedJson::array(),
        OrderedJson(nullptr), OrderedJson(nullptr), OrderedJson(nullptr));
    return write_event(sink, "response.cancelled",
                       OrderedJson{{"response", std::move(body)}});
  }

  [[nodiscard]] const std::string &reasoning_text() const noexcept {
    return reasoning_text_;
  }
  [[nodiscard]] const std::string &content_text() const noexcept {
    return content_text_;
  }
  [[nodiscard]] std::vector<ParsedToolCall> resolved_tool_calls() const {
    if (!completed_tool_calls_.empty()) {
      return completed_tool_calls_;
    }
    std::vector<ParsedToolCall> out;
    out.reserve(tools_.size());
    for (std::size_t i = 0; i < tools_.size(); ++i) {
      if (!tools_[i].started) {
        continue;
      }
      out.push_back(ParsedToolCall{
          .index = i,
          .id = tools_[i].call_id,
          .name = tools_[i].name,
          .arguments = tools_[i].arguments,
      });
    }
    return out;
  }
  [[nodiscard]] std::vector<std::string> resolved_call_ids() const {
    std::vector<std::string> out;
    out.reserve(tools_.size());
    for (const auto &t : tools_) {
      if (t.started) {
        out.push_back(t.call_id);
      }
    }
    return out;
  }

private:
  struct ToolSlot {
    bool started = false;
    bool ended = false;
    int output_index = -1;
    std::string item_id;
    std::string call_id;
    std::string name;
    std::string arguments;
    std::string status = "in_progress";
  };

  void ensure_tool_slot(std::size_t index) {
    if (tools_.size() <= index) {
      tools_.resize(index + 1U);
    }
  }

  bool write_event(httplib::DataSink &sink, std::string_view type,
                   OrderedJson payload) {
    if (!sink.is_writable()) {
      return false;
    }
    OrderedJson full = OrderedJson::object();
    full["type"] = type;
    full["sequence_number"] = sequence_++;
    for (auto &item : payload.items()) {
      full[item.key()] = std::move(item.value());
    }
    const std::string wire = format_sse_event(type, full);
    return sink.write(wire.data(), wire.size());
  }

  bool ensure_reasoning(httplib::DataSink &sink) {
    if (reasoning_started_) {
      return true;
    }
    reasoning_started_ = true;
    reasoning_id_ = generate_prefixed_id("rs");
    reasoning_output_idx_ = next_output_index_++;
    OrderedJson item =
        make_reasoning_item(reasoning_id_, "in_progress", OrderedJson::array());
    OrderedJson part = make_reasoning_part("");
    return write_event(
               sink, "response.output_item.added",
               OrderedJson{{"output_index", reasoning_output_idx_},
                           {"item", std::move(item)}}) &&
           write_event(sink, "response.content_part.added",
                       OrderedJson{{"item_id", reasoning_id_},
                                   {"output_index", reasoning_output_idx_},
                                   {"content_index", 0},
                                   {"part", std::move(part)}});
  }

  bool close_reasoning(httplib::DataSink &sink, const char *status) {
    if (!reasoning_started_ || reasoning_done_) {
      return true;
    }
    reasoning_done_ = true;
    reasoning_status_ = status;
    OrderedJson part = make_reasoning_part(reasoning_text_);
    OrderedJson item = make_reasoning_item(reasoning_id_, status,
                                           OrderedJson::array({part}));
    return write_event(sink, "response.reasoning_text.done",
                       OrderedJson{{"item_id", reasoning_id_},
                                   {"output_index", reasoning_output_idx_},
                                   {"content_index", 0},
                                   {"text", reasoning_text_}}) &&
           write_event(sink, "response.content_part.done",
                       OrderedJson{{"item_id", reasoning_id_},
                                   {"output_index", reasoning_output_idx_},
                                   {"content_index", 0},
                                   {"part", std::move(part)}}) &&
           write_event(sink, "response.output_item.done",
                       OrderedJson{{"output_index", reasoning_output_idx_},
                                   {"item", std::move(item)}});
  }

  bool ensure_message(httplib::DataSink &sink) {
    if (message_started_) {
      return true;
    }
    message_started_ = true;
    message_id_ = generate_prefixed_id("msg");
    message_output_idx_ = next_output_index_++;
    OrderedJson item =
        make_message_item(message_id_, "in_progress", OrderedJson::array());
    OrderedJson part = make_output_text_part("");
    return write_event(
               sink, "response.output_item.added",
               OrderedJson{{"output_index", message_output_idx_},
                           {"item", std::move(item)}}) &&
           write_event(sink, "response.content_part.added",
                       OrderedJson{{"item_id", message_id_},
                                   {"output_index", message_output_idx_},
                                   {"content_index", 0},
                                   {"part", std::move(part)}});
  }

  bool close_message(httplib::DataSink &sink, const char *status) {
    if (!message_started_ || message_done_) {
      return true;
    }
    message_done_ = true;
    message_status_ = status;
    OrderedJson part = make_output_text_part(content_text_);
    OrderedJson item =
        make_message_item(message_id_, status, OrderedJson::array({part}));
    return write_event(sink, "response.output_text.done",
                       OrderedJson{{"item_id", message_id_},
                                   {"output_index", message_output_idx_},
                                   {"content_index", 0},
                                   {"text", content_text_},
                                   {"logprobs", OrderedJson::array()}}) &&
           write_event(sink, "response.content_part.done",
                       OrderedJson{{"item_id", message_id_},
                                   {"output_index", message_output_idx_},
                                   {"content_index", 0},
                                   {"part", std::move(part)}}) &&
           write_event(sink, "response.output_item.done",
                       OrderedJson{{"output_index", message_output_idx_},
                                   {"item", std::move(item)}});
  }

  bool close_tool(httplib::DataSink &sink, std::size_t index,
                  const char *status) {
    auto &t = tools_[index];
    if (!t.started || t.ended) {
      return true;
    }
    t.ended = true;
    t.status = status;
    OrderedJson done_args = OrderedJson::object();
    done_args["item_id"] = t.item_id;
    done_args["output_index"] = t.output_index;
    done_args["name"] = t.name;
    done_args["arguments"] = t.arguments;
    OrderedJson item = make_function_call_item(t.item_id, t.call_id, t.name,
                                               t.arguments, status);
    return write_event(sink, "response.function_call_arguments.done",
                       std::move(done_args)) &&
           write_event(sink, "response.output_item.done",
                       OrderedJson{{"output_index", t.output_index},
                                   {"item", std::move(item)}});
  }

  std::string response_id_;
  std::int64_t created_at_ = 0;
  const PreparedResponsesRequest &req_;
  std::uint64_t sequence_ = 0;
  int next_output_index_ = 0;

  bool reasoning_started_ = false;
  bool reasoning_done_ = false;
  int reasoning_output_idx_ = -1;
  std::string reasoning_id_;
  std::string reasoning_status_ = "completed";
  std::string reasoning_text_;

  bool message_started_ = false;
  bool message_done_ = false;
  int message_output_idx_ = -1;
  std::string message_id_;
  std::string message_status_ = "completed";
  std::string content_text_;

  std::vector<ToolSlot> tools_;
  std::vector<ParsedToolCall> completed_tool_calls_;
};

std::string resolve_responses_status(const std::string &backend_finish_reason,
                                     bool stopped_by_string) {
  if (stopped_by_string) {
    return "completed";
  }
  if (backend_finish_reason == "length") {
    return "incomplete";
  }
  return "completed";
}

} // namespace

OpenAIResponsesHandler::OpenAIResponsesHandler(
    const ServeConfig &config, MultiModelHost &host, ResponsesStore &store,
    PromptPreparationCache &prep_cache, OpenAIResponsesCallbacks callbacks)
    : config_(config), host_(host), store_(store), prep_cache_(prep_cache),
      callbacks_(std::move(callbacks)) {}

void OpenAIResponsesHandler::handle_create(const httplib::Request &req,
                                           httplib::Response &res) {
  auto prepared = std::make_shared<PreparedResponsesRequest>();
  if (!prepare_responses_request(config_, host_, store_, prep_cache_,
                                 callbacks_, req, res,
                                 /*count_tokens_only=*/false, *prepared)) {
    return;
  }

  if (callbacks_.is_disconnected && callbacks_.is_disconnected(req)) {
    if (callbacks_.on_client_disconnect) {
      callbacks_.on_client_disconnect(prepared->stream);
    }
    res.status = 499;
    return;
  }

  OrderedJson raw_body =
      OrderedJson::parse(req.body, nullptr, /*allow_exceptions=*/false);
  if (raw_body.is_discarded()) {
    raw_body = OrderedJson::object();
  }

  SubmitRequest submit_req = build_submit_request(*prepared, callbacks_, raw_body);

  OutputParserOptions parser_opts;
  parser_opts.enable_thinking_split = true;
  parser_opts.initial_in_thinking = prepared->prompt_opens_think;
  parser_opts.enable_tool_parsing = prepared->tools.tools_enabled;
  parser_opts.stop_strings = prepared->stop_strings;
  parser_opts.tool_param_types =
      extract_tool_param_types(prepared->tools.openai_tools);
  parser_opts.eager_tool_streaming = true;

  const std::string response_id = generate_prefixed_id("resp");
  const std::int64_t created_at = unix_timestamp_now();

  std::shared_ptr<RequestStream> stream_ptr;
  try {
    stream_ptr = std::make_shared<RequestStream>(
        prepared->target->router->submit(std::move(submit_req),
                                         prepared->supersede_key));
  } catch (const std::exception &err) {
    const std::string msg = err.what();
    if (msg.find("queue is full") != std::string::npos ||
        msg.find("overloaded") != std::string::npos) {
      res.set_header("Retry-After", "1");
      write_openai_error(res, 429, msg, "rate_limit_error",
                         "server_overloaded");
    } else {
      write_openai_error(res, 503, msg, "server_error", "engine_unavailable");
    }
    return;
  }

  auto api_cancelled = std::make_shared<std::atomic<bool>>(false);
  {
    InFlightEntry entry;
    entry.stream = stream_ptr;
    entry.created_at = created_at;
    entry.initial_envelope = build_response_envelope(
        response_id, created_at, *prepared, "in_progress",
        OrderedJson::array(), OrderedJson(nullptr), OrderedJson(nullptr),
        OrderedJson(nullptr));
    entry.input_items = prepared->stored_input_items;
    entry.store_enabled = prepared->store;
    entry.root_session_id = prepared->root_session_id;
    entry.explicit_thread_id = prepared->explicit_thread_id;
    entry.session_id_hash = prepared->session_id_hash;
    entry.stream_role = to_session_stream_role(prepared->intent.kind);
    entry.model_id = prepared->target->id;
    entry.prefix_env_hash = prepared->prefix_env_hash;
    entry.preserve_thinking = prepared->preserve_thinking;
    entry.api_cancelled = api_cancelled;
    std::lock_guard lock(in_flight_mutex_);
    in_flight_[response_id] = std::move(entry);
  }

  attach_advisory_headers(res, *prepared);

  if (!prepared->stream) {
    struct InFlightUnregisterGuard {
      OpenAIResponsesHandler *self = nullptr;
      std::string id;
      ~InFlightUnregisterGuard() {
        if (self != nullptr && !id.empty()) {
          std::lock_guard lock(self->in_flight_mutex_);
          self->in_flight_.erase(id);
        }
      }
    } unregister_guard{this, response_id};
    OutputParser parser(std::move(parser_opts));
    std::string reasoning_acc;
    std::string content_acc;
    std::vector<ParsedToolCall> tool_calls;
    std::vector<std::int32_t> emitted_tokens;
    std::size_t output_tokens = 0;
    std::size_t reasoning_tokens = 0;
    std::uint64_t cached_tokens = 0;
    std::int32_t slot_id = -1;
    std::string finish_reason = "stop";
    std::string backend_error;
    bool aborted = false;

    while (true) {
      if (callbacks_.is_disconnected && callbacks_.is_disconnected(req)) {
        stream_ptr->cancel();
        if (callbacks_.on_client_disconnect) {
          callbacks_.on_client_disconnect(false);
        }
        res.status = 499;
        return;
      }

      TokenEvent ev;
      const auto poll_st =
          stream_ptr->next_event_for(kDisconnectPollInterval, ev);
      if (poll_st == RequestStream::PollStatus::Timeout) {
        continue;
      }
      if (poll_st == RequestStream::PollStatus::Closed) {
        break;
      }

      if (ev.request_stats.has_value()) {
        cached_tokens =
            std::max(cached_tokens, ev.request_stats->prefix_restored_tokens);
        if (ev.request_stats->slot_id >= 0) {
          slot_id = ev.request_stats->slot_id;
        }
      }

      if (ev.kind == EventKind::started) {
        continue;
      }

      if (ev.kind == EventKind::tokens) {
        if (parser.stopped_by_string()) {
          continue;
        }
        for (const std::int32_t tok_id : ev.tokens) {
          ++output_tokens;
          emitted_tokens.push_back(tok_id);
          const std::string_view piece =
              safe_decode_token_bytes(*prepared->target->tokenizer, tok_id);
          const OutputDelta delta = parser.feed_bytes(piece);
          if (!delta.reasoning.empty()) {
            reasoning_acc += delta.reasoning;
            if (delta.content.empty() && delta.tool_starts.empty() &&
                delta.tool_arg_deltas.empty()) {
              ++reasoning_tokens;
            }
          }
          if (!delta.content.empty()) {
            content_acc += delta.content;
          }
          for (const auto &tc : delta.tool_calls) {
            tool_calls.push_back(tc);
          }
          if (delta.stopped_by_string) {
            (void)stream_ptr->stop_generation();
            break;
          }
        }
      } else if (ev.kind == EventKind::finished) {
        finish_reason = ev.finish_reason.empty() ? "stop" : ev.finish_reason;
        break;
      } else if (ev.kind == EventKind::aborted) {
        aborted = true;
        break;
      } else if (ev.kind == EventKind::failed) {
        backend_error = ev.error.empty() ? "generation failed" : ev.error;
        break;
      }
    }

    if (!backend_error.empty()) {
      write_openai_error(res, 500, backend_error, "server_error",
                         "generation_failed");
      return;
    }
    if (aborted) {
      if (api_cancelled->load(std::memory_order_acquire)) {
        OrderedJson cancelled_body = build_response_envelope(
            response_id, created_at, *prepared, "cancelled",
            OrderedJson::array(), OrderedJson(nullptr), OrderedJson(nullptr),
            OrderedJson(nullptr));
        write_json_response(res, 200, cancelled_body);
        return;
      }
      res.status = 499;
      return;
    }

    const OutputDelta tail = parser.finish();
    if (!tail.reasoning.empty()) {
      reasoning_acc += tail.reasoning;
    }
    if (!tail.content.empty()) {
      content_acc += tail.content;
    }
    for (const auto &tc : tail.tool_calls) {
      tool_calls.push_back(tc);
    }

    if (prepared->text_format.best_effort_json && !content_acc.empty()) {
      content_acc = strip_markdown_json_fence(content_acc);
    }

    const std::string status =
        resolve_responses_status(finish_reason, parser.stopped_by_string());
    const char *item_status =
        (status == "completed") ? "completed" : "incomplete";

    OrderedJson output_items = OrderedJson::array();
    if (!reasoning_acc.empty()) {
      const char *r_st =
          (!content_acc.empty() || !tool_calls.empty()) ? "completed" : item_status;
      output_items.push_back(make_reasoning_item(
          generate_prefixed_id("rs"), r_st,
          OrderedJson::array({make_reasoning_part(reasoning_acc)})));
    }
    if (!content_acc.empty() ||
        (reasoning_acc.empty() && tool_calls.empty() && status == "completed")) {
      const char *m_st = tool_calls.empty() ? item_status : "completed";
      output_items.push_back(make_message_item(
          generate_prefixed_id("msg"), m_st,
          OrderedJson::array({make_output_text_part(content_acc)})));
    }
    std::vector<std::string> call_ids;
    call_ids.reserve(tool_calls.size());
    for (const auto &tc : tool_calls) {
      const std::string cid =
          tc.id.empty() ? generate_prefixed_id("call") : tc.id;
      call_ids.push_back(cid);
      output_items.push_back(make_function_call_item(
          generate_prefixed_id("fc"), cid, tc.name, tc.arguments, item_status));
    }

    const OrderedJson usage =
        build_usage_json(prepared->prompt_tokens->size(), cached_tokens,
                         output_tokens, reasoning_tokens);
    const OrderedJson incomplete_details =
        (status == "incomplete")
            ? OrderedJson{{"reason", "max_output_tokens"}}
            : OrderedJson(nullptr);

    OrderedJson final_body = build_response_envelope(
        response_id, created_at, *prepared, status, std::move(output_items),
        usage, incomplete_details, OrderedJson(nullptr));

    store_completed_response(
        store_, prep_cache_, *prepared, response_id, final_body, status,
        parser.stopped_by_string(), reasoning_acc, content_acc, tool_calls,
        call_ids, emitted_tokens);

    if (slot_id >= 0) {
      res.set_header("X-MIV-Slot-Id", std::to_string(slot_id));
    }
    write_json_response(res, 200, final_body);
    return;
  }

  // --- Streaming SSE Path (Codex-rs aligned event state machine) ---
  res.set_header("Cache-Control", "no-cache");
  res.set_header("Connection", "keep-alive");
  res.set_header("X-Accel-Buffering", "no");

  const bool send_keepalive = (config_.sse_keepalive_mode != "off");
  const auto is_disc = callbacks_.is_disconnected;
  const auto on_disc = callbacks_.on_client_disconnect;
  auto graceful_stop = std::make_shared<std::atomic<bool>>(false);

  res.set_chunked_content_provider(
      "text/event-stream; charset=utf-8",
      [this, prepared, stream_ptr, graceful_stop, api_cancelled,
       parser_opts = std::move(parser_opts), response_id, created_at,
       send_keepalive, is_disc, on_disc,
       &req](std::size_t /*offset*/, httplib::DataSink &sink) mutable -> bool {
        OutputParser parser(parser_opts);
        ResponsesSseState sse(response_id, created_at, *prepared);

        if (!sse.emit_start(sink)) {
          stream_ptr->cancel();
          if (on_disc) {
            on_disc(true);
          }
          return false;
        }

        std::vector<std::int32_t> emitted_tokens;
        std::size_t output_tokens = 0;
        std::size_t reasoning_tokens = 0;
        std::uint64_t cached_tokens = 0;
        std::string finish_reason = "stop";
        std::string backend_error;
        bool aborted = false;
        auto last_write = std::chrono::steady_clock::now();

        while (true) {
          if (!sink.is_writable() || (is_disc && is_disc(req))) {
            stream_ptr->cancel();
            if (on_disc) {
              on_disc(true);
            }
            return false;
          }

          TokenEvent ev;
          const auto poll_st =
              stream_ptr->next_event_for(kDisconnectPollInterval, ev);
          if (poll_st == RequestStream::PollStatus::Timeout) {
            if (send_keepalive &&
                std::chrono::steady_clock::now() - last_write >=
                    kKeepAliveInterval) {
              static constexpr std::string_view kPing = ": keep-alive\n\n";
              if (!sink.write(kPing.data(), kPing.size())) {
                stream_ptr->cancel();
                if (on_disc) {
                  on_disc(true);
                }
                return false;
              }
              last_write = std::chrono::steady_clock::now();
            }
            continue;
          }
          if (poll_st == RequestStream::PollStatus::Closed) {
            break;
          }

          if (ev.request_stats.has_value()) {
            cached_tokens = std::max(cached_tokens,
                                     ev.request_stats->prefix_restored_tokens);
          }

          if (ev.kind == EventKind::started) {
            continue;
          }

          if (ev.kind == EventKind::tokens) {
            if (parser.stopped_by_string()) {
              continue;
            }
            for (const std::int32_t tok_id : ev.tokens) {
              ++output_tokens;
              emitted_tokens.push_back(tok_id);
              const std::string_view piece =
                  safe_decode_token_bytes(*prepared->target->tokenizer, tok_id);
              const OutputDelta delta = parser.feed_bytes(piece);
              if (!delta.reasoning.empty() && delta.content.empty() &&
                  delta.tool_starts.empty() && delta.tool_arg_deltas.empty()) {
                ++reasoning_tokens;
              }
              if (!delta.empty()) {
                if (!sse.on_delta(sink, delta)) {
                  stream_ptr->cancel();
                  if (on_disc) {
                    on_disc(true);
                  }
                  return false;
                }
                last_write = std::chrono::steady_clock::now();
              }
              if (delta.stopped_by_string) {
                graceful_stop->store(true, std::memory_order_release);
                (void)stream_ptr->stop_generation();
                break;
              }
              if ((output_tokens & 7U) == 0U &&
                  (!sink.is_writable() || (is_disc && is_disc(req)))) {
                stream_ptr->cancel();
                if (on_disc) {
                  on_disc(true);
                }
                return false;
              }
            }
          } else if (ev.kind == EventKind::finished) {
            graceful_stop->store(true, std::memory_order_release);
            finish_reason =
                ev.finish_reason.empty() ? "stop" : ev.finish_reason;
            break;
          } else if (ev.kind == EventKind::aborted) {
            aborted = true;
            break;
          } else if (ev.kind == EventKind::failed) {
            backend_error = ev.error.empty() ? "generation failed" : ev.error;
            break;
          }
        }

        if (aborted) {
          graceful_stop->store(true, std::memory_order_release);
          if (api_cancelled->load(std::memory_order_acquire)) {
            (void)sse.emit_cancelled(sink);
          }
          sink.done();
          return true;
        }
        if (!backend_error.empty()) {
          graceful_stop->store(true, std::memory_order_release);
          (void)sse.emit_failed(sink, backend_error);
          sink.done();
          return true;
        }

        const OutputDelta tail = parser.finish();
        if (!tail.empty()) {
          if (!sse.on_delta(sink, tail)) {
            return false;
          }
        }

        const std::string status = resolve_responses_status(
            finish_reason, parser.stopped_by_string());
        const OrderedJson usage =
            build_usage_json(prepared->prompt_tokens->size(), cached_tokens,
                             output_tokens, reasoning_tokens);

        const auto tool_calls = sse.resolved_tool_calls();
        const auto call_ids = sse.resolved_call_ids();

        (void)sse.emit_terminal(
            sink, status, usage, [&](const OrderedJson &final_body) {
              store_completed_response(
                  store_, prep_cache_, *prepared, response_id, final_body,
                  status, parser.stopped_by_string(), sse.reasoning_text(),
                  sse.content_text(), tool_calls, call_ids, emitted_tokens);
            });
        sink.done();
        return true;
      },
      [this, response_id, stream_ptr, graceful_stop](bool /*success*/) {
        {
          std::lock_guard lock(in_flight_mutex_);
          in_flight_.erase(response_id);
        }
        if (!graceful_stop->load(std::memory_order_acquire)) {
          stream_ptr->cancel();
        }
      });
}

void OpenAIResponsesHandler::handle_input_tokens(const httplib::Request &req,
                                                 httplib::Response &res) {
  PreparedResponsesRequest prepared;
  if (!prepare_responses_request(config_, host_, store_, prep_cache_,
                                 callbacks_, req, res,
                                 /*count_tokens_only=*/true, prepared)) {
    return;
  }
  if (prepared.stripped_media_count > 0U) {
    res.set_header("X-MIV-Media-Stripped",
                   std::to_string(prepared.stripped_media_count));
  }
  if (prepared.text_format.best_effort_json) {
    res.set_header("X-MIV-Structured-Output-Mode", "best_effort_unconstrained");
  }
  OrderedJson resp = OrderedJson::object();
  resp["object"] = "response.input_tokens";
  resp["input_tokens"] = prepared.prompt_tokens->size();
  write_json_response(res, 200, resp);
}

void OpenAIResponsesHandler::handle_get(const httplib::Request & /*req*/,
                                        httplib::Response &res,
                                        const std::string &response_id) {
  if (const auto rec = store_.get(response_id); rec != nullptr) {
    write_json_response(res, 200, rec->response_body);
    return;
  }
  {
    std::lock_guard lock(in_flight_mutex_);
    if (const auto it = in_flight_.find(response_id); it != in_flight_.end()) {
      write_json_response(res, 200, it->second.initial_envelope);
      return;
    }
  }
  write_openai_error(res, 404, "Response '" + response_id + "' not found",
                     "invalid_request_error", "response_not_found",
                     "response_id");
}

void OpenAIResponsesHandler::handle_cancel(const httplib::Request & /*req*/,
                                           httplib::Response &res,
                                           const std::string &response_id) {
  std::optional<InFlightEntry> active_entry;
  {
    std::lock_guard lock(in_flight_mutex_);
    const auto it = in_flight_.find(response_id);
    if (it != in_flight_.end()) {
      active_entry = it->second;
      if (it->second.api_cancelled) {
        it->second.api_cancelled->store(true, std::memory_order_release);
      }
      in_flight_.erase(it);
    }
  }
  if (active_entry.has_value()) {
    if (auto sp = active_entry->stream.lock()) {
      sp->cancel();
    }
    OrderedJson cancelled_body = active_entry->initial_envelope;
    cancelled_body["status"] = "cancelled";
    if (active_entry->store_enabled) {
      StoredResponseRecord rec;
      rec.id = response_id;
      rec.root_session_id = active_entry->root_session_id;
      rec.explicit_thread_id = active_entry->explicit_thread_id;
      rec.session_id_hash = active_entry->session_id_hash;
      rec.stream_role = active_entry->stream_role;
      rec.model_id = active_entry->model_id;
      rec.prefix_env_hash = active_entry->prefix_env_hash;
      rec.preserve_thinking = active_entry->preserve_thinking;
      rec.response_body = cancelled_body;
      rec.input_items = active_entry->input_items;
      rec.created_at = std::chrono::steady_clock::now();
      store_.put(std::move(rec));
    }
    write_json_response(res, 200, cancelled_body);
    return;
  }

  if (const auto rec = store_.get(response_id); rec != nullptr) {
    if (rec->response_body.value("status", "") == "cancelled") {
      write_json_response(res, 200, rec->response_body);
      return;
    }
    write_openai_error(res, 400,
                       "Cannot cancel a response with terminal status '" +
                           rec->response_body.value("status", "completed") + "'",
                       "invalid_request_error", "cannot_cancel_response",
                       "response_id");
    return;
  }

  write_openai_error(res, 404, "Response '" + response_id + "' not found",
                     "invalid_request_error", "response_not_found",
                     "response_id");
}

void OpenAIResponsesHandler::handle_delete(const httplib::Request & /*req*/,
                                           httplib::Response &res,
                                           const std::string &response_id) {
  std::shared_ptr<RequestStream> active_stream;
  bool found_in_flight = false;
  {
    std::lock_guard lock(in_flight_mutex_);
    const auto it = in_flight_.find(response_id);
    if (it != in_flight_.end()) {
      found_in_flight = true;
      if (it->second.api_cancelled) {
        it->second.api_cancelled->store(true, std::memory_order_release);
      }
      active_stream = it->second.stream.lock();
      in_flight_.erase(it);
    }
  }
  if (active_stream != nullptr) {
    active_stream->cancel();
  }
  const bool erased_stored = store_.erase(response_id);
  if (!found_in_flight && !erased_stored) {
    write_openai_error(res, 404, "Response '" + response_id + "' not found",
                       "invalid_request_error", "response_not_found",
                       "response_id");
    return;
  }
  OrderedJson resp = OrderedJson::object();
  resp["id"] = response_id;
  resp["object"] = "response";
  resp["deleted"] = true;
  write_json_response(res, 200, resp);
}

void OpenAIResponsesHandler::handle_input_items(
    const httplib::Request &req, httplib::Response &res,
    const std::string &response_id) {
  std::vector<OrderedJson> items;
  if (const auto rec = store_.get(response_id); rec != nullptr) {
    items = rec->input_items;
  } else {
    bool found = false;
    {
      std::lock_guard lock(in_flight_mutex_);
      if (const auto it = in_flight_.find(response_id);
          it != in_flight_.end()) {
        items = it->second.input_items;
        found = true;
      }
    }
    if (!found) {
      write_openai_error(res, 404, "Response '" + response_id + "' not found",
                         "invalid_request_error", "response_not_found",
                         "response_id");
      return;
    }
  }

  std::size_t limit = 20U;
  if (req.has_param("limit")) {
    try {
      const long long parsed = std::stoll(req.get_param_value("limit"));
      if (parsed < 1 || parsed > 100) {
        write_openai_error(res, 400, "limit must be between 1 and 100",
                           "invalid_request_error", std::nullopt, "limit");
        return;
      }
      limit = static_cast<std::size_t>(parsed);
    } catch (...) {
      write_openai_error(res, 400, "limit must be an integer",
                         "invalid_request_error", std::nullopt, "limit");
      return;
    }
  }

  std::string order = "desc";
  if (req.has_param("order")) {
    order = req.get_param_value("order");
    if (order != "asc" && order != "desc") {
      write_openai_error(res, 400, "order must be 'asc' or 'desc'",
                         "invalid_request_error", std::nullopt, "order");
      return;
    }
  }

  if (order == "desc") {
    std::reverse(items.begin(), items.end());
  }

  std::size_t start_idx = 0U;
  std::size_t end_idx = items.size();
  auto find_item_id = [&](const std::string &target_id) -> std::optional<std::size_t> {
    for (std::size_t i = 0; i < items.size(); ++i) {
      if (items[i].is_object() && items[i].value("id", "") == target_id) {
        return i;
      }
    }
    return std::nullopt;
  };

  if (req.has_param("after")) {
    if (const auto pos = find_item_id(req.get_param_value("after"));
        pos.has_value()) {
      start_idx = *pos + 1U;
    }
  }
  if (req.has_param("before")) {
    if (const auto pos = find_item_id(req.get_param_value("before"));
        pos.has_value()) {
      end_idx = std::min(end_idx, *pos);
    }
  }

  OrderedJson data = OrderedJson::array();
  bool has_more = false;
  if (start_idx < end_idx) {
    const std::size_t available = end_idx - start_idx;
    const std::size_t take = std::min(available, limit);
    has_more = (available > take);
    for (std::size_t i = 0; i < take; ++i) {
      data.push_back(items[start_idx + i]);
    }
  }

  OrderedJson resp = OrderedJson::object();
  resp["object"] = "list";
  resp["data"] = data;
  if (!data.empty() && data.front().is_object() &&
      data.front().contains("id")) {
    resp["first_id"] = data.front().at("id");
  } else {
    resp["first_id"] = nullptr;
  }
  if (!data.empty() && data.back().is_object() && data.back().contains("id")) {
    resp["last_id"] = data.back().at("id");
  } else {
    resp["last_id"] = nullptr;
  }
  resp["has_more"] = has_more;
  write_json_response(res, 200, resp);
}

} // namespace omlx::m5::serve
