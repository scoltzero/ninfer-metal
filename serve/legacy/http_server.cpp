#include "serve/http_server.h"

#include "omlx_m5/vocab.h"
#include "serve/openai_responses.h"
#include "serve/output_parser.h"
#include "serve/prompt_prep_cache.h"
#include "serve/request_intent.h"
#include "serve/responses_store.h"
#include "miv_dashboard.h"

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#ifdef __APPLE__
#include <crt_externs.h>
#include <mach/mach.h>
#include <mach/task_info.h>
#else
extern char **environ;
#endif

#include <arpa/inet.h>
#include <fcntl.h>
#include <ifaddrs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <mutex>
#include <random>
#include <regex>
#include <shared_mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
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
                            std::string_view code = "",
                            std::string_view param = "") {
  return {
      {"error",
       {
           {"message", std::string(message)},
           {"type", std::string(type)},
           {"param", param.empty() ? Json(nullptr) : Json(std::string(param))},
           {"code", code.empty() ? Json(nullptr) : Json(std::string(code))},
       }},
  };
}

void write_openai_error(httplib::Response &res, int status,
                        std::string_view message, std::string_view type,
                        std::string_view code = "",
                        std::string_view param = "") {
  write_json_response(res, status,
                      make_openai_error_json(message, type, code, param));
}

struct ContextLengthExceededError final : public std::runtime_error {
  std::size_t prompt_tokens = 0;
  std::int64_t requested_max_tokens = 0;
  std::int32_t max_context = 0;
  std::string param;

  ContextLengthExceededError(std::size_t prompt_len, std::int64_t req_max,
                             std::int32_t max_ctx, std::string param_name,
                             std::string msg)
      : std::runtime_error(std::move(msg)), prompt_tokens(prompt_len),
        requested_max_tokens(req_max), max_context(max_ctx),
        param(std::move(param_name)) {}
};

struct HttpStructuredError final : public std::runtime_error {
  int status = 400;
  std::string type = "invalid_request_error";
  std::string code;
  std::string param;

  HttpStructuredError(int st, std::string tp, std::string cd, std::string pm,
                      std::string msg)
      : std::runtime_error(std::move(msg)), status(st), type(std::move(tp)),
        code(std::move(cd)), param(std::move(pm)) {}
};

std::vector<std::string> parse_stop_strings(const OrderedJson &body) {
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
    const OrderedJson &value, std::string_view field, std::int32_t minimum,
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

void apply_generation_defaults(OrderedJson &body, const Json &defaults,
                               const ChatTemplate *chat_template = nullptr) {
  apply_generation_defaults_ordered(body, defaults, chat_template);
}

struct SamplingResolution {
  SamplingSpec spec;
  std::optional<std::int32_t> clamped_top_k;
};

std::uint64_t generate_nonzero_sampling_seed() noexcept {
  // Isolated A/B replay of the auto-seed execution path.
  static const std::uint64_t replay_seed = []() noexcept {
    const char *value = std::getenv("OMLX_M5_TRACE_AUTO_SEED");
    if (!value || *value < '1' || *value > '9')
      return 0ULL;
    char *end = nullptr;
    const auto parsed = std::strtoull(value, &end, 10);
    return *end == '\0' ? parsed : 0ULL;
  }();
  if (replay_seed != 0ULL)
    return replay_seed;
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
parse_optional_prompt_lookup(const OrderedJson &body) {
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
  throw std::invalid_argument(
      "prompt_lookup must be 'off', 'auto', or 'on'");
}

SamplingResolution resolve_sampling_spec(const OrderedJson &body,
                                         bool clamp_sampling_params) {
  SamplingResolution out;
  SamplingSpec &spec = out.spec;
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
  }
  bool has_explicit_top_k = false;
  if (body.contains("top_k") && !body.at("top_k").is_null()) {
    if (!body.at("top_k").is_number_integer()) {
      throw std::invalid_argument("top_k must be an integer");
    }
    has_explicit_top_k = true;
    const auto raw_top_k = body.at("top_k").get<std::int64_t>();
    if (raw_top_k < -1) {
      throw std::invalid_argument("top_k must be >= -1");
    }
    if (raw_top_k == -1 || raw_top_k == 0) {
      spec.top_k = 0;
    } else if (raw_top_k > static_cast<std::int64_t>(kMaxGpuTopK)) {
      if (clamp_sampling_params) {
        spec.top_k = static_cast<std::int32_t>(kMaxGpuTopK);
        out.clamped_top_k = spec.top_k;
      } else {
        throw std::invalid_argument("top_k must be in [-1, " +
                                    std::to_string(kMaxGpuTopK) + "]");
      }
    } else {
      spec.top_k = static_cast<std::int32_t>(raw_top_k);
    }
  }
  if (!has_explicit_top_k && spec.temperature > 0.0F) {
    spec.top_k = spec.min_p > 0.0F ? 0 : 64;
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
    spec.explicit_seed = true;
  } else if (spec.temperature > 0.0F) {
    spec.seed = generate_nonzero_sampling_seed();
    spec.auto_generated_seed = true;
  }
  const auto set_penalty = [&](const char *key, float &dest) {
    const auto value = body.find(key);
    if (value == body.end() || value->is_null()) {
      return;
    }
    if (!value->is_number()) {
      throw std::invalid_argument(std::string(key) + " must be a finite number");
    }
    dest = value->get<float>();
    if (!std::isfinite(dest)) {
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
  return out;
}

ThinkingBudget build_thinking_budget(
    std::int32_t budget, const Tokenizer &tokenizer,
    std::span<const std::int32_t> prompt_tokens) {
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

std::optional<ThinkingBudget> parse_thinking_budget(
    const OrderedJson &body, const Tokenizer &tokenizer,
    std::span<const std::int32_t> prompt_tokens,
    std::optional<std::int32_t> synthesized_budget = std::nullopt) {
  const auto value = body.find("thinking_budget");
  if (value != body.end() && !value->is_null()) {
    const auto budget = parse_control_integer(*value, "thinking_budget", 0);
    return build_thinking_budget(budget, tokenizer, prompt_tokens);
  }
  if (synthesized_budget.has_value() && *synthesized_budget >= 0 &&
      tokenizer.lookup_token_id("<think>").has_value() &&
      tokenizer.lookup_token_id("</think>").has_value()) {
    return build_thinking_budget(*synthesized_budget, tokenizer, prompt_tokens);
  }
  return std::nullopt;
}

bool parse_stream_flag(const OrderedJson &body) {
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
  if (stats) {
    usage["prompt_tokens_details"] = {
        {"cached_tokens", stats->prefix_restored_tokens}};
  }
  return usage;
}

Json make_anthropic_usage(std::size_t prompt_tokens, std::size_t output_tokens,
                          const std::optional<RequestStats> &stats) {
  std::uint64_t cache_read = 0;
  std::uint64_t cache_creation = 0;
  if (stats.has_value()) {
    cache_read = std::min<std::uint64_t>(stats->prefix_restored_tokens,
                                         prompt_tokens);
    const std::uint64_t rem =
        prompt_tokens > cache_read ? (prompt_tokens - cache_read) : 0;
    cache_creation = std::min<std::uint64_t>(stats->prefix_created_tokens, rem);
  }
  const std::uint64_t uncached_input =
      prompt_tokens - cache_read - cache_creation;
  return {
      {"input_tokens", uncached_input},
      {"cache_creation_input_tokens", cache_creation},
      {"cache_read_input_tokens", cache_read},
      {"output_tokens", output_tokens},
  };
}

bool parse_include_usage(const OrderedJson &body) {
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

struct MaxNewTokensResolution {
  std::int32_t max_new_tokens = 1;
  bool clamped = false;
  std::int32_t remaining_context = 0;
};

MaxNewTokensResolution resolve_max_new_tokens(const OrderedJson &body,
                                              std::size_t prompt_len,
                                              std::int32_t max_context,
                                              std::int32_t default_tokens,
                                              bool clamp_max_tokens) {
  if (prompt_len >= static_cast<std::size_t>(max_context)) {
    throw ContextLengthExceededError(
        prompt_len, 0, max_context, "messages",
        "This model's maximum context length is " +
            std::to_string(max_context) +
            " tokens. However, your messages resulted in " +
            std::to_string(prompt_len) +
            " tokens. Please reduce the length of the messages.");
  }
  const std::int32_t remaining =
      max_context - static_cast<std::int32_t>(prompt_len);

  std::optional<std::int64_t> requested;
  std::string param_name = "max_tokens";
  if (body.contains("max_output_tokens") &&
      !body.at("max_output_tokens").is_null()) {
    if (!body.at("max_output_tokens").is_number_integer()) {
      throw std::invalid_argument("max_output_tokens must be an integer");
    }
    requested = body.at("max_output_tokens").get<std::int64_t>();
    param_name = "max_output_tokens";
  } else if (body.contains("max_completion_tokens") &&
             !body.at("max_completion_tokens").is_null()) {
    if (!body.at("max_completion_tokens").is_number_integer()) {
      throw std::invalid_argument("max_completion_tokens must be an integer");
    }
    requested = body.at("max_completion_tokens").get<std::int64_t>();
    param_name = "max_completion_tokens";
  } else if (body.contains("max_tokens") && !body.at("max_tokens").is_null()) {
    if (!body.at("max_tokens").is_number_integer()) {
      throw std::invalid_argument("max_tokens must be an integer");
    }
    requested = body.at("max_tokens").get<std::int64_t>();
    param_name = "max_tokens";
  }

  if (!requested.has_value()) {
    return MaxNewTokensResolution{
        .max_new_tokens = std::min(default_tokens, remaining),
        .clamped = false,
        .remaining_context = remaining,
    };
  }
  if (*requested <= 0) {
    throw std::invalid_argument(param_name + " must be positive");
  }
  if (*requested > static_cast<std::int64_t>(remaining)) {
    if (clamp_max_tokens) {
      return MaxNewTokensResolution{
          .max_new_tokens = remaining,
          .clamped = true,
          .remaining_context = remaining,
      };
    }
    throw ContextLengthExceededError(
        prompt_len, *requested, max_context, param_name,
        "This model's maximum context length is " +
            std::to_string(max_context) +
            " tokens. However, you requested " +
            std::to_string(prompt_len + static_cast<std::size_t>(*requested)) +
            " tokens (" + std::to_string(prompt_len) + " in the messages, " +
            std::to_string(*requested) +
            " in the completion). Please reduce the length of the messages or "
            "completion.");
  }
  return MaxNewTokensResolution{
      .max_new_tokens = static_cast<std::int32_t>(*requested),
      .clamped = false,
      .remaining_context = remaining,
  };
}

std::unordered_map<std::string, std::unordered_map<std::string, std::string>>
extract_tool_param_types(const OrderedJson &tools) {
  std::unordered_map<std::string, std::unordered_map<std::string, std::string>>
      result;
  if (!tools.is_array()) {
    return result;
  }
  for (const auto &tool : tools) {
    if (!tool.is_object()) {
      continue;
    }
    const OrderedJson *fn = &tool;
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
                           std::string_view type, std::string_view message,
                           std::string_view code = {},
                           std::string_view param = {}) {
  Json err_obj = {{"type", std::string(type)},
                  {"message", std::string(message)}};
  if (!code.empty()) {
    err_obj["code"] = std::string(code);
  }
  if (!param.empty()) {
    err_obj["param"] = std::string(param);
  }
  write_json_response(res, status,
                      {{"type", "error"}, {"error", std::move(err_obj)}});
}

std::string map_anthropic_stop_reason(const std::string &openai_reason,
                                      bool has_tool_calls,
                                      bool stopped_by_string) {
  if (has_tool_calls || openai_reason == "tool_calls") return "tool_use";
  if (stopped_by_string) return "stop_sequence";
  if (openai_reason == "length") return "max_tokens";
  return "end_turn";
}

struct StructuredOutputRequest {
  bool best_effort_json = false;
  std::string schema_hint;
};

StructuredOutputRequest parse_structured_output_request(
    const OrderedJson &body, StrictJsonSchemaPolicy strict_policy,
    bool is_anthropic) {
  StructuredOutputRequest out;
  for (const char *key : {"guided_json", "guided_regex", "guided_choice",
                          "guided_grammar", "structured_outputs"}) {
    if (body.contains(key) && !body.at(key).is_null()) {
      throw HttpStructuredError(
          400, "invalid_request_error", "structured_output_not_supported", key,
          std::string("Constrained decoding parameter '") + key +
              "' is not supported by this runtime");
    }
  }
  if (!is_anthropic) {
    if (body.contains("response_format") &&
        !body.at("response_format").is_null()) {
      const auto &rf = body.at("response_format");
      if (!rf.is_object()) {
        throw HttpStructuredError(400, "invalid_request_error",
                                  "invalid_response_format", "response_format",
                                  "response_format must be a JSON object");
      }
      const std::string type = rf.value("type", "");
      if (type.empty() || type == "text") {
        return out;
      }
      if (type == "json_object") {
        out.best_effort_json = true;
        return out;
      }
      if (type == "json_schema") {
        if (!rf.contains("json_schema") || !rf.at("json_schema").is_object()) {
          throw HttpStructuredError(
              400, "invalid_request_error", "invalid_response_format",
              "response_format.json_schema",
              "response_format.json_schema must be a JSON object");
        }
        const auto &js = rf.at("json_schema");
        bool strict = false;
        if (const auto strict_it = js.find("strict");
            strict_it != js.end() && !strict_it->is_null()) {
          if (!strict_it->is_boolean()) {
            throw HttpStructuredError(
                400, "invalid_request_error", "invalid_response_format",
                "response_format.json_schema.strict",
                "response_format.json_schema.strict must be a boolean");
          }
          strict = strict_it->get<bool>();
        }
        if (const auto schema_it = js.find("schema");
            schema_it != js.end() && !schema_it->is_null() &&
            !schema_it->is_object()) {
          throw HttpStructuredError(
              400, "invalid_request_error", "invalid_response_format",
              "response_format.json_schema.schema",
              "response_format.json_schema.schema must be a JSON object");
        }
        if (strict && strict_policy == StrictJsonSchemaPolicy::Reject) {
          throw HttpStructuredError(
              400, "invalid_request_error", "structured_output_not_supported",
              "response_format",
              "strict json_schema constrained decoding is not supported; use "
              "tool calling or set strict=false");
        }
        out.best_effort_json = true;
        if (js.contains("schema") && js.at("schema").is_object()) {
          out.schema_hint = js.at("schema").dump();
          if (out.schema_hint.size() > 2048U) {
            out.schema_hint.resize(2048U);
          }
        }
        return out;
      }
      throw HttpStructuredError(400, "invalid_request_error",
                                "invalid_response_format", "response_format",
                                "Unsupported response_format.type '" + type +
                                    "'");
    }
    return out;
  }

  // Anthropic output_config.format
  if (body.contains("output_config") && body.at("output_config").is_object()) {
    const auto &oc = body.at("output_config");
    if (oc.contains("format") && !oc.at("format").is_null()) {
      const auto &fmt = oc.at("format");
      if (!fmt.is_object()) {
        throw HttpStructuredError(400, "invalid_request_error",
                                  "invalid_response_format",
                                  "output_config.format",
                                  "output_config.format must be a JSON object");
      }
      const std::string type = fmt.value("type", "");
      if (type.empty() || type == "text") {
        return out;
      }
      if (type == "json_object") {
        out.best_effort_json = true;
        return out;
      }
      if (type == "json_schema") {
        const OrderedJson *nested_js = nullptr;
        if (const auto js_it = fmt.find("json_schema");
            js_it != fmt.end() && !js_it->is_null()) {
          if (!js_it->is_object()) {
            throw HttpStructuredError(
                400, "invalid_request_error", "invalid_response_format",
                "output_config.format.json_schema",
                "output_config.format.json_schema must be a JSON object");
          }
          nested_js = &(*js_it);
        }

        bool strict = false;
        if (const auto strict_it = fmt.find("strict");
            strict_it != fmt.end() && !strict_it->is_null()) {
          if (!strict_it->is_boolean()) {
            throw HttpStructuredError(
                400, "invalid_request_error", "invalid_response_format",
                "output_config.format.strict",
                "output_config.format.strict must be a boolean");
          }
          strict = strict_it->get<bool>();
        } else if (nested_js != nullptr) {
          if (const auto nstrict_it = nested_js->find("strict");
              nstrict_it != nested_js->end() && !nstrict_it->is_null()) {
            if (!nstrict_it->is_boolean()) {
              throw HttpStructuredError(
                  400, "invalid_request_error", "invalid_response_format",
                  "output_config.format.json_schema.strict",
                  "output_config.format.json_schema.strict must be a boolean");
            }
            strict = nstrict_it->get<bool>();
          }
        }

        const OrderedJson *schema_ptr = nullptr;
        if (const auto schema_it = fmt.find("schema");
            schema_it != fmt.end() && !schema_it->is_null()) {
          if (!schema_it->is_object()) {
            throw HttpStructuredError(
                400, "invalid_request_error", "invalid_response_format",
                "output_config.format.schema",
                "output_config.format.schema must be a JSON object");
          }
          schema_ptr = &(*schema_it);
        } else if (nested_js != nullptr) {
          if (const auto nschema_it = nested_js->find("schema");
              nschema_it != nested_js->end() && !nschema_it->is_null()) {
            if (!nschema_it->is_object()) {
              throw HttpStructuredError(
                  400, "invalid_request_error", "invalid_response_format",
                  "output_config.format.json_schema.schema",
                  "output_config.format.json_schema.schema must be a JSON object");
            }
            schema_ptr = &(*nschema_it);
          }
        }
        if (schema_ptr == nullptr) {
          throw HttpStructuredError(
              400, "invalid_request_error", "invalid_response_format",
              "output_config.format.schema",
              "output_config.format json_schema requires a schema JSON object");
        }

        if (strict && strict_policy == StrictJsonSchemaPolicy::Reject) {
          throw HttpStructuredError(
              400, "invalid_request_error", "structured_output_not_supported",
              "output_config.format",
              "strict json_schema constrained decoding is not supported; use "
              "tool calling");
        }
        out.best_effort_json = true;
        out.schema_hint = schema_ptr->dump();
        if (out.schema_hint.size() > 2048U) {
          out.schema_hint.resize(2048U);
        }
        return out;
      }
      throw HttpStructuredError(400, "invalid_request_error",
                                "invalid_response_format",
                                "output_config.format",
                                "Unsupported output_config.format.type '" +
                                    type + "'");
    }
  }
  return out;
}

void strip_outer_json_markdown_fence(std::string &text) {
  auto trim = [](std::string_view sv) -> std::string_view {
    while (!sv.empty() &&
           (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' ||
            sv.front() == '\n')) {
      sv.remove_prefix(1);
    }
    while (!sv.empty() &&
           (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' ||
            sv.back() == '\n')) {
      sv.remove_suffix(1);
    }
    return sv;
  };
  const std::string_view sv = trim(text);
  if (!sv.starts_with("```") || !sv.ends_with("```") || sv.size() < 7U) {
    return;
  }
  const std::size_t nl = sv.find('\n');
  if (nl == std::string_view::npos || nl >= sv.size() - 3U) {
    return;
  }
  const std::string_view inner =
      trim(sv.substr(nl + 1U, sv.size() - 3U - (nl + 1U)));
  if (!inner.empty() && Json::accept(inner)) {
    text.assign(inner.data(), inner.size());
  }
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

std::string extract_cleaned_system_message_text(const OrderedJson &msg) {
  const auto it = msg.find("content");
  if (it == msg.end() || it->is_null()) {
    return {};
  }
  if (it->is_string()) {
    return strip_client_budget_markers(
        strip_leading_billing_header_line(it->get_ref<const std::string &>()));
  }
  if (it->is_array()) {
    std::string acc;
    for (const auto &blk : *it) {
      if (blk.is_object() && blk.contains("text") &&
          blk.at("text").is_string() &&
          (!blk.contains("type") || blk.value("type", "") == "text")) {
        const auto &btext = blk.at("text").get_ref<const std::string &>();
        const std::string piece =
            strip_client_budget_markers(strip_leading_billing_header_line(btext));
        if (!piece.empty()) {
          if (!acc.empty()) {
            acc += "\n";
          }
          acc += piece;
        }
      }
    }
    return strip_client_budget_markers(acc);
  }
  return strip_client_budget_markers(it->dump());
}

bool system_message_has_volatile_noise(const OrderedJson &msg) {
  const auto it = msg.find("content");
  if (it == msg.end() || it->is_null()) {
    return false;
  }
  if (it->is_string()) {
    const auto &s = it->get_ref<const std::string &>();
    return is_billing_header_system_block(s) ||
           s.find("<total_tokens>") != std::string::npos;
  }
  if (it->is_array()) {
    return true;
  }
  return false;
}

// Strict chat templates (e.g. Qwen3/3.5/3.6/3.8) require any system message to
// appear only at index 0. Coalesce leading system/developer messages into
// out[0], strip volatile client headers/budget markers, and convert any
// non-empty mid-conversation system/developer message into a chronological user
// <system-reminder> turn while preserving cache_control breakpoints cleanly.
OrderedJson normalize_system_messages_for_template(
    const OrderedJson &messages,
    std::vector<std::size_t> *cache_control_indices = nullptr) {
  if (!messages.is_array()) {
    return messages;
  }
  bool needs_normalize = false;
  for (std::size_t i = 0; i < messages.size(); ++i) {
    const auto &msg = messages[i];
    if (!msg.is_object() || !msg.contains("role") ||
        !msg.at("role").is_string()) {
      continue;
    }
    const std::string &role = msg.at("role").get_ref<const std::string &>();
    if (role == "developer" || (role == "system" && i > 0) ||
        (role == "system" && system_message_has_volatile_noise(msg))) {
      needs_normalize = true;
      break;
    }
  }
  if (!needs_normalize) {
    return messages;
  }

  std::unordered_set<std::size_t> marked;
  if (cache_control_indices != nullptr) {
    for (const std::size_t idx : *cache_control_indices) {
      marked.insert(idx);
    }
  }

  std::string leading_system;
  bool has_leading_system = false;
  bool leading_system_marked = false;
  bool seen_non_system = false;
  OrderedJson tail = OrderedJson::array();
  std::vector<std::size_t> tail_marked;

  for (std::size_t i = 0; i < messages.size(); ++i) {
    const auto &msg = messages[i];
    const bool is_marked = marked.contains(i);
    if (msg.is_object() && msg.contains("role") && msg.at("role").is_string()) {
      const std::string &role = msg.at("role").get_ref<const std::string &>();
      if (role == "system" || role == "developer") {
        const std::string text = extract_cleaned_system_message_text(msg);
        const bool keep = !is_ascii_whitespace_only(text);
        if (!seen_non_system) {
          leading_system_marked = leading_system_marked || is_marked;
          if (keep) {
            if (!leading_system.empty()) {
              leading_system += "\n";
            }
            leading_system += text;
            has_leading_system = true;
          }
        } else if (keep) {
          if (is_marked) {
            tail_marked.push_back(tail.size());
          }
          tail.push_back(OrderedJson{
              {"role", "user"},
              {"content",
               "<system-reminder>\n" + text + "\n</system-reminder>"},
          });
        } else if (is_marked) {
          // Marker-only inline system message dropped: preserve breakpoint on
          // the immediately preceding kept message (or leading system).
          if (!tail.empty()) {
            tail_marked.push_back(tail.size() - 1U);
          } else {
            leading_system_marked = true;
          }
        }
        continue;
      }
    }
    seen_non_system = true;
    if (is_marked) {
      tail_marked.push_back(tail.size());
    }
    tail.push_back(msg);
  }

  OrderedJson out = OrderedJson::array();
  std::vector<std::size_t> remapped;
  const std::size_t tail_offset = has_leading_system ? 1U : 0U;
  if (has_leading_system) {
    out.push_back(OrderedJson{{"role", "system"}, {"content", leading_system}});
    if (leading_system_marked) {
      remapped.push_back(0U);
    }
  }
  for (auto &item : tail) {
    out.push_back(std::move(item));
  }
  if (cache_control_indices != nullptr) {
    for (const std::size_t idx : tail_marked) {
      const std::size_t mapped = tail_offset + idx;
      if (std::find(remapped.begin(), remapped.end(), mapped) ==
          remapped.end()) {
        remapped.push_back(mapped);
      }
    }
    *cache_control_indices = std::move(remapped);
  }
  return out;
}

bool is_unsupported_media_part_type(std::string_view type) noexcept {
  return type == "image" || type == "image_url" || type == "input_image" ||
         type == "video" || type == "video_url" || type == "audio" ||
         type == "audio_url" || type == "input_audio";
}

std::string media_modality_label(std::string_view type) {
  if (type == "image" || type == "image_url" || type == "input_image") {
    return "image";
  }
  if (type == "video" || type == "video_url") {
    return "video";
  }
  if (type == "audio" || type == "audio_url" || type == "input_audio") {
    return "audio";
  }
  return std::string(type);
}

struct MediaSanitizeResult {
  std::size_t stripped_count = 0;
  bool has_file_parts = false;
};

MediaSanitizeResult sanitize_messages_for_text_only_model(
    OrderedJson &messages, UnsupportedMediaPolicy policy) {
  MediaSanitizeResult res;
  if (!messages.is_array()) {
    return res;
  }
  std::optional<std::size_t> last_assistant_idx;
  for (std::size_t i = 0; i < messages.size(); ++i) {
    const auto &msg = messages[i];
    if (msg.is_object() && msg.value("role", "") == "assistant") {
      last_assistant_idx = i;
    }
  }
  auto handle_part = [&](OrderedJson &part, bool is_historical) {
    if (!part.is_object()) {
      return;
    }
    const std::string type = part.value("type", "");
    if (type == "file") {
      res.has_file_parts = true;
      return;
    }
    if (!is_unsupported_media_part_type(type)) {
      return;
    }
    const bool should_strip =
        policy == UnsupportedMediaPolicy::PlaceholderAll ||
        (policy == UnsupportedMediaPolicy::StripHistorical && is_historical);
    if (should_strip) {
      part = OrderedJson{
          {"type", "text"},
          {"text",
           "[" + media_modality_label(type) + " omitted: text-only model]"},
      };
      ++res.stripped_count;
      return;
    }
    throw HttpStructuredError(
        400, "invalid_request_error", "unsupported_media_in_active_turn",
        "messages",
        "unsupported_content_part: multimodal media content part '" + type +
            "' is not supported by text-only MIV runtime");
  };

  for (std::size_t idx = 0; idx < messages.size(); ++idx) {
    auto &msg = messages[idx];
    if (!msg.is_object() || !msg.contains("content") ||
        !msg.at("content").is_array()) {
      continue;
    }
    const bool is_historical =
        last_assistant_idx.has_value() && idx <= *last_assistant_idx;
    for (auto &part : msg.at("content")) {
      if (!part.is_object()) {
        continue;
      }
      const std::string type = part.value("type", "");
      if (type == "tool_result" && part.contains("content") &&
          part.at("content").is_array()) {
        for (auto &sub : part.at("content")) {
          handle_part(sub, is_historical);
        }
      } else {
        handle_part(part, is_historical);
      }
    }
  }
  return res;
}

bool has_cache_control_marker(const OrderedJson &obj) noexcept {
  return obj.is_object() && obj.contains("cache_control") &&
         obj.at("cache_control").is_object();
}

struct AnthropicConvertedMessages {
  OrderedJson messages = OrderedJson::array();
  std::vector<std::size_t> cache_control_msg_indices;
  bool system_pinned = false;
};

AnthropicConvertedMessages convert_anthropic_messages_to_openai(
    const OrderedJson &body) {
  AnthropicConvertedMessages result;
  OrderedJson &out = result.messages;
  if (body.contains("system") && !body.at("system").is_null()) {
    const auto &sys = body.at("system");
    std::string sys_text;
    if (sys.is_string()) {
      sys_text = strip_client_budget_markers(
          strip_leading_billing_header_line(sys.get_ref<const std::string &>()));
    } else if (sys.is_array()) {
      for (const auto &blk : sys) {
        if (!blk.is_object()) continue;
        if (has_cache_control_marker(blk)) {
          result.system_pinned = true;
        }
        if (blk.value("type", "") == "text" && blk.contains("text") &&
            blk.at("text").is_string()) {
          const auto &raw_text = blk.at("text").get_ref<const std::string &>();
          const std::string cleaned = strip_client_budget_markers(
              strip_leading_billing_header_line(raw_text));
          if (!cleaned.empty()) {
            if (!sys_text.empty()) sys_text += "\n";
            sys_text += cleaned;
          }
        }
      }
      sys_text = strip_client_budget_markers(sys_text);
    }
    if (!is_ascii_whitespace_only(sys_text)) {
      out.push_back(OrderedJson{{"role", "system"}, {"content", sys_text}});
    }
  }
  if (!body.contains("messages") || !body.at("messages").is_array()) {
    throw std::invalid_argument("messages must be a non-empty JSON array");
  }
  auto add_cache_idx = [&](std::size_t idx) {
    if (result.cache_control_msg_indices.size() >= 4U) return;
    if (std::find(result.cache_control_msg_indices.begin(),
                  result.cache_control_msg_indices.end(),
                  idx) == result.cache_control_msg_indices.end()) {
      result.cache_control_msg_indices.push_back(idx);
    }
  };

  for (const auto &msg : body.at("messages")) {
    if (!msg.is_object() || !msg.contains("role") ||
        !msg.at("role").is_string()) {
      throw std::invalid_argument("each message must have a string role");
    }
    const std::string role = msg.at("role").get<std::string>();
    bool msg_cached = has_cache_control_marker(msg);
    const auto content_it = msg.find("content");
    if (content_it == msg.end() || content_it->is_null()) {
      if (msg_cached) add_cache_idx(out.size());
      out.push_back(OrderedJson{{"role", role}, {"content", ""}});
      continue;
    }
    if (content_it->is_string()) {
      if (msg_cached) add_cache_idx(out.size());
      out.push_back(OrderedJson{{"role", role}, {"content", *content_it}});
      continue;
    }
    if (!content_it->is_array()) {
      throw std::invalid_argument(
          "message content must be a string or block array");
    }
    std::string text_acc;
    std::string thinking_acc;
    OrderedJson tool_calls = OrderedJson::array();
    OrderedJson tool_result_turns = OrderedJson::array();
    for (const auto &blk : *content_it) {
      if (!blk.is_object()) continue;
      if (has_cache_control_marker(blk)) {
        msg_cached = true;
      }
      const std::string type = blk.value("type", "");
      if (type == "text") {
        if (!text_acc.empty()) text_acc += "\n";
        text_acc += blk.value("text", "");
      } else if (type == "thinking") {
        // Safely ignore incoming thinking.signature.
        if (!thinking_acc.empty()) thinking_acc += "\n";
        thinking_acc += blk.value("thinking", "");
      } else if (type == "redacted_thinking") {
        continue;
      } else if (type == "tool_use") {
        const std::string id = blk.value("id", "");
        const std::string name = blk.value("name", "");
        const std::string args =
            blk.contains("input") ? blk.at("input").dump() : "{}";
        tool_calls.push_back(OrderedJson{
            {"id", id},
            {"type", "function"},
            {"function", OrderedJson{{"name", name}, {"arguments", args}}},
        });
      } else if (type == "tool_result") {
        if (!text_acc.empty()) {
          tool_result_turns.push_back(
              OrderedJson{{"role", role}, {"content", std::exchange(text_acc, {})}});
        }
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
        const bool is_error = blk.contains("is_error") &&
                              blk.at("is_error").is_boolean() &&
                              blk.at("is_error").get<bool>();
        if (is_error && !result_text.starts_with("[tool_error]")) {
          result_text = "[tool_error] " + result_text;
        }
        tool_result_turns.push_back(OrderedJson{
            {"role", "tool"},
            {"tool_call_id", blk.value("tool_use_id", "")},
            {"content", result_text},
        });
      } else if (is_unsupported_media_part_type(type)) {
        throw HttpStructuredError(
            400, "invalid_request_error", "unsupported_media_in_active_turn",
            "messages",
            "unsupported_content_part: multimodal media content part '" + type +
                "' is not supported by text-only MIV runtime");
      }
    }
    if (!tool_result_turns.empty()) {
      for (auto &tr : tool_result_turns) {
        out.push_back(std::move(tr));
      }
      if (!text_acc.empty()) {
        out.push_back(OrderedJson{{"role", role}, {"content", text_acc}});
      }
      if (msg_cached && !out.empty()) {
        add_cache_idx(out.size() - 1U);
      }
    } else {
      OrderedJson converted =
          OrderedJson{{"role", role}, {"content", text_acc}};
      if (!thinking_acc.empty()) converted["reasoning_content"] = thinking_acc;
      if (!tool_calls.empty()) converted["tool_calls"] = std::move(tool_calls);
      if (msg_cached) add_cache_idx(out.size());
      out.push_back(std::move(converted));
    }
  }
  result.messages = normalize_system_messages_for_template(
      result.messages, &result.cache_control_msg_indices);
  return result;
}

OrderedJson convert_anthropic_tools_to_openai(
    const OrderedJson &body, bool &tools_pinned,
    std::string_view forced_tool_name = {}) {
  tools_pinned = false;
  if (!body.contains("tools") || !body.at("tools").is_array()) {
    return OrderedJson();
  }
  OrderedJson out = OrderedJson::array();
  for (const auto &t : body.at("tools")) {
    if (!t.is_object() || !t.contains("name") || !t.at("name").is_string()) {
      continue;
    }
    if (has_cache_control_marker(t)) {
      tools_pinned = true;
    }
    const std::string name = t.at("name").get<std::string>();
    if (!forced_tool_name.empty() && name != forced_tool_name) {
      continue;
    }
    OrderedJson fn = OrderedJson{{"name", name}};
    if (t.contains("description") && t.at("description").is_string()) {
      fn["description"] = t.at("description");
    }
    if (t.contains("input_schema") && t.at("input_schema").is_object()) {
      fn["parameters"] = t.at("input_schema");
    } else {
      fn["parameters"] =
          OrderedJson{{"type", "object"}, {"properties", OrderedJson::object()}};
    }
    out.push_back(
        OrderedJson{{"type", "function"}, {"function", std::move(fn)}});
  }
  return out.empty() ? OrderedJson() : out;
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

bool has_anthropic_web_search_tool(const OrderedJson &body) {
  if (!body.contains("tools") || !body.at("tools").is_array()) {
    return false;
  }
  for (const auto &t : body.at("tools")) {
    if (!t.is_object()) continue;
    const std::string ttype = t.value("type", "");
    const std::string tname = t.value("name", "");
    if (ttype.starts_with("web_search") || tname == "web_search") {
      return true;
    }
  }
  return false;
}

bool is_anthropic_web_search_request(const OrderedJson &body) {
  if (!has_anthropic_web_search_tool(body)) {
    return false;
  }
  if (!body.contains("messages") || !body.at("messages").is_array()) {
    return false;
  }
  for (const auto &msg : body.at("messages")) {
    if (!msg.is_object() || msg.value("role", "") != "user") continue;
    if (msg.contains("content") && msg.at("content").is_string()) {
      if (msg.at("content")
              .get<std::string>()
              .find("Perform a web search for the query:") !=
          std::string::npos) {
        return true;
      }
    } else if (msg.contains("content") && msg.at("content").is_array()) {
      for (const auto &blk : msg.at("content")) {
        if (blk.is_object() && blk.value("type", "") == "text" &&
            blk.value("text", "").find("Perform a web search for the query:") !=
                std::string::npos) {
          return true;
        }
      }
    }
  }
  return false;
}

ClientSessionIdentity extract_session_identity(
    const httplib::Request &req, const OrderedJson &body,
    const OrderedJson &normalized_msgs,
    RequestIntentKind kind = RequestIntentKind::MainInteractive) {
  std::uint64_t fp = 0;
  if (normalized_msgs.is_array()) {
    for (const auto &m : normalized_msgs) {
      if (m.is_object() && m.value("role", "") != "system") {
        fp = hash_ordered_json_64(m);
        break;
      }
    }
  }
  return resolve_client_session_identity(
      [&req](std::string_view key) {
        return req.get_header_value(std::string(key));
      },
      body, fp, kind);
}

std::string extract_explicit_session_id(
    const httplib::Request &req, const OrderedJson &body,
    const OrderedJson &normalized_msgs,
    RequestIntentKind kind = RequestIntentKind::MainInteractive) {
  return extract_session_identity(req, body, normalized_msgs, kind)
      .explicit_session_id;
}

bool is_fast_model_alias(std::string_view requested) {
  const std::string lower = trim_and_lower_ascii(requested);
  return lower.find("haiku") != std::string::npos ||
         lower.find("mini") != std::string::npos ||
         lower.find("fast") != std::string::npos ||
         lower.find("small") != std::string::npos;
}

const char *thinking_control_mode_to_string(ThinkingControlMode mode) noexcept {
  switch (mode) {
  case ThinkingControlMode::None:
    return "none";
  case ThinkingControlMode::TemplateNative:
    return "template_native";
  case ThinkingControlMode::BudgetSynthesized:
    return "budget_synthesized";
  }
  return "none";
}

ThinkingCapabilities resolve_thinking_capabilities(const ModelInstance &m) {
  return resolve_model_thinking_capabilities(m.chat_template.get(),
                                             m.tokenizer.get());
}

std::optional<std::int32_t> lookup_effort_budget(
    std::string_view effort,
    const std::map<std::string, std::int32_t> &budgets) {
  std::string key(effort);
  if (key == "med" || key == "auto") key = "medium";
  if (key == "ultra") key = "max";
  if (const auto it = budgets.find(key); it != budgets.end()) {
    return it->second;
  }
  if (key == "minimal") return 512;
  if (key == "low") return 1024;
  if (key == "medium") return 4096;
  if (key == "high") return 16384;
  if (key == "xhigh" || key == "max") return 0;
  return std::nullopt;
}

std::optional<std::int32_t> scale_effort_budget_for_max_tokens(
    const ThinkingCapabilities &caps, std::string_view effort,
    const std::map<std::string, std::int32_t> &budgets,
    std::int32_t max_new_tokens) {
  if (!caps.supported || !caps.supports_thinking_budget || effort.empty()) {
    return std::nullopt;
  }
  std::string key(effort);
  if (key == "med" || key == "auto") key = "medium";
  if (key == "ultra") key = "max";
  if (key == "xhigh" || key == "max") {
    if (const auto it = budgets.find(key); it != budgets.end() && it->second > 0) {
      return it->second;
    }
    return std::nullopt;
  }
  const auto base = lookup_effort_budget(key, budgets);
  if (!base.has_value() || *base <= 0) {
    return std::nullopt;
  }
  const std::int32_t cfg_val = *base;
  if (max_new_tokens < 64) {
    return caps.mode == ThinkingControlMode::BudgetSynthesized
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

void normalize_thinking_and_effort_kwargs(
    const ThinkingCapabilities &caps, OrderedJson &extra_kwargs,
    const std::map<std::string, std::int32_t> &effort_budgets = {},
    std::optional<std::int32_t> *out_synthesized_budget = nullptr,
    std::string *out_effective_effort = nullptr) {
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
  if (out_effective_effort != nullptr) {
    *out_effective_effort = raw;
  }
  if (caps.mode == ThinkingControlMode::BudgetSynthesized) {
    if (out_synthesized_budget != nullptr) {
      if (const auto budget = lookup_effort_budget(raw, effort_budgets);
          budget.has_value() && *budget > 0) {
        *out_synthesized_budget = *budget;
      }
    }
    if (!extra_kwargs.contains("enable_thinking") && !caps.default_enabled) {
      extra_kwargs["enable_thinking"] = true;
    }
    // Keep prompt tokens identical across effort tiers -> zero KV/GDN invalidation.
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

OrderedJson extract_anthropic_thinking_kwargs(
    OrderedJson &body, const ThinkingCapabilities &caps,
    const std::map<std::string, std::int32_t> &effort_budgets,
    bool apply_budget,
    std::optional<std::int32_t> *out_synthesized_budget = nullptr,
    std::string *out_effective_effort = nullptr) {
  OrderedJson extra_kwargs = OrderedJson::object();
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
    } else if (apply_budget && th.contains("budget_tokens") &&
               !th.at("budget_tokens").is_null()) {
      body["thinking_budget"] = th.at("budget_tokens");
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
  normalize_thinking_and_effort_kwargs(
      caps, extra_kwargs, effort_budgets,
      apply_budget ? out_synthesized_budget : nullptr,
      apply_budget ? out_effective_effort : nullptr);
  return extra_kwargs;
}

std::optional<ThinkingBudget> finalize_chat_intent_and_thinking_budget(
    RequestIntentProfile &intent, bool caller_explicit_thinking,
    bool caller_explicit_max_tokens, const httplib::Request &req,
    const OrderedJson &body, const OrderedJson &normalized_msgs,
    const OrderedJson &tools, const ModelInstance &target,
    const ThinkingCapabilities &thinking_caps,
    const std::string &effective_effort,
    std::optional<std::int32_t> synthesized_budget,
    std::int32_t max_new_tokens, bool max_tokens_clamped, bool explicit_seed,
    PreparedPromptPlan &prompt_plan) {
  std::optional<ThinkingBudget> thinking_budget;
  if (!intent.suppress_thinking) {
    if (!effective_effort.empty()) {
      synthesized_budget = scale_effort_budget_for_max_tokens(
          thinking_caps, effective_effort, target.thinking_effort_budgets,
          max_new_tokens);
    }
    thinking_budget = parse_thinking_budget(
        body, *target.tokenizer, *prompt_plan.prompt_tokens,
        synthesized_budget);
  }
  const std::optional<std::int32_t> existing_budget =
      thinking_budget.has_value()
          ? std::optional<std::int32_t>(thinking_budget->budget)
          : std::nullopt;
  finalize_request_intent_postrender(
      intent, caller_explicit_thinking, caller_explicit_max_tokens,
      prompt_plan.prompt_opens_think, max_new_tokens, max_tokens_clamped,
      explicit_seed, existing_budget);
  if (intent.kind == RequestIntentKind::BoundedAuxiliary) {
    const std::string aux_session = extract_explicit_session_id(
        req, body, normalized_msgs, RequestIntentKind::BoundedAuxiliary);
    std::tie(prompt_plan.session_id, prompt_plan.session_id_hash) =
        PromptPreparationCache::resolve_session_identity(
            target.id, tools, normalized_msgs, aux_session,
            prompt_plan.system_tools_sig_hash,
            RequestIntentKind::BoundedAuxiliary);
    if (intent.synthesized_thinking_budget.has_value()) {
      if (thinking_budget.has_value()) {
        thinking_budget->budget = *intent.synthesized_thinking_budget;
      } else if (target.tokenizer->lookup_token_id("<think>").has_value() &&
                 target.tokenizer->lookup_token_id("</think>").has_value()) {
        thinking_budget = build_thinking_budget(
            *intent.synthesized_thinking_budget, *target.tokenizer,
            *prompt_plan.prompt_tokens);
      }
    }
  } else if (max_tokens_clamped && prompt_plan.prompt_opens_think &&
             thinking_budget.has_value()) {
    const std::int32_t cap =
        max_new_tokens >= 256 ? (max_new_tokens - 256)
                              : std::max<std::int32_t>(0, max_new_tokens / 2);
    thinking_budget->budget = std::min(thinking_budget->budget, cap);
  }
  return thinking_budget;
}

void maybe_record_l3_assistant_turn(
    PromptPreparationCache &cache, std::string_view model_id,
    const Tokenizer &tokenizer, const PreparedPromptPlan &plan,
    const std::vector<std::int32_t> &emitted_tokens,
    const std::string &reasoning_acc, const std::string &content_acc,
    const std::vector<ParsedToolCall> &tool_calls_acc) {
  if (!plan.prompt_tokens || emitted_tokens.empty()) {
    return;
  }
  const auto im_end_id = tokenizer.lookup_token_id("<|im_end|>");
  if (!im_end_id.has_value()) {
    return;
  }
  std::optional<std::size_t> pregen_offset;
  if (plan.pregen_history_token_offset > 0U &&
      plan.pregen_history_token_offset < plan.prompt_tokens->size()) {
    pregen_offset = plan.pregen_history_token_offset;
  } else {
    for (const auto &ckpt : plan.checkpoint_targets) {
      if (ckpt.kind == PrefixCheckpointKind::PreGenHistory) {
        pregen_offset = ckpt.token_offset;
      }
    }
  }
  if (!pregen_offset.has_value() || *pregen_offset >= plan.prompt_tokens->size()) {
    return;
  }
  std::vector<std::int32_t> turn_tokens;
  const std::size_t gen_prefix_len =
      plan.prompt_tokens->size() - *pregen_offset;
  turn_tokens.reserve(gen_prefix_len + emitted_tokens.size() + 4U);
  turn_tokens.insert(
      turn_tokens.end(),
      plan.prompt_tokens->begin() + static_cast<std::ptrdiff_t>(*pregen_offset),
      plan.prompt_tokens->end());
  turn_tokens.insert(turn_tokens.end(), emitted_tokens.begin(),
                     emitted_tokens.end());
  if (!turn_tokens.empty() && turn_tokens.back() == *im_end_id) {
    const auto nl_ids = tokenizer.encode("\n");
    for (const int id : nl_ids) {
      turn_tokens.push_back(static_cast<std::int32_t>(id));
    }
  } else {
    const auto close_ids = tokenizer.encode("<|im_end|>\n");
    for (const int id : close_ids) {
      turn_tokens.push_back(static_cast<std::int32_t>(id));
    }
  }

  OrderedJson assistant_msg = OrderedJson{
      {"role", "assistant"},
      {"content", content_acc},
  };
  if (!reasoning_acc.empty()) {
    assistant_msg["reasoning_content"] = reasoning_acc;
  }
  if (!tool_calls_acc.empty()) {
    OrderedJson tc_arr = OrderedJson::array();
    for (const auto &tc : tool_calls_acc) {
      tc_arr.push_back(OrderedJson{
          {"id", tc.id},
          {"type", "function"},
          {"function",
           OrderedJson{{"name", tc.name}, {"arguments", tc.arguments}}},
      });
    }
    assistant_msg["tool_calls"] = std::move(tc_arr);
  }
  cache.record_assistant_turn_tokens(assistant_msg, std::move(turn_tokens),
                                     model_id);
}

std::optional<int> extract_line_number_from_error(std::string_view message) {
  static const std::regex kLineRe(R"(\bline\s*[:#]?\s*([0-9]+))",
                                  std::regex::icase);
  std::cmatch m;
  if (std::regex_search(message.data(), message.data() + message.size(), m,
                        kLineRe)) {
    try {
      return std::stoi(m[1].str());
    } catch (...) {
    }
  }
  return std::nullopt;
}

std::string generate_random_hex(std::size_t bytes) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::random_device rd;
  std::mt19937_64 gen(
      (static_cast<std::uint64_t>(rd()) << 32U) ^
      static_cast<std::uint64_t>(
          std::chrono::steady_clock::now().time_since_epoch().count()));
  std::string out;
  out.reserve(bytes * 2U);
  for (std::size_t i = 0; i < bytes; ++i) {
    const std::uint8_t b = static_cast<std::uint8_t>(gen() & 0xFFU);
    out.push_back(kHex[(b >> 4U) & 0x0FU]);
    out.push_back(kHex[b & 0x0FU]);
  }
  return out;
}

bool is_queue_overload_error(std::string_view msg) {
  const std::string lower = trim_and_lower_ascii(msg);
  return lower.find("queue") != std::string::npos ||
         lower.find("overload") != std::string::npos ||
         lower.find("capacity") != std::string::npos ||
         lower.find("full") != std::string::npos;
}

} // namespace

struct AuxRuntimeSnapshot {
  std::string url;
  std::string host;
  int port = 0;
  std::string token;
  bool mcp_expose_tools = false;
  bool markitdown_enabled = false;
  bool markitdown_expose_model = false;
  OrderedJson cached_mcp_tools_openai = OrderedJson::array();
  Json cached_virtual_models = Json::array();

  [[nodiscard]] bool endpoint_ready() const noexcept {
    return !host.empty() && port > 0;
  }
};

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
  std::atomic<std::uint64_t> client_disconnects_stream{0};
  std::atomic<std::uint64_t> client_disconnects_non_stream{0};
  std::vector<std::string> resolved_aliases;

  mutable std::shared_mutex aux_mutex_;
  mutable std::shared_ptr<const AuxRuntimeSnapshot> aux_snapshot_ =
      std::make_shared<AuxRuntimeSnapshot>();
  mutable std::mutex aux_launch_mutex_;
  mutable pid_t managed_aux_pid_ = -1;

  PromptPreparationCache prompt_prep_cache_;
  ResponsesStore responses_store_;
  std::unique_ptr<OpenAIResponsesHandler> responses_handler_;

  static constexpr auto kDisconnectPollInterval =
      std::chrono::milliseconds(50);

  static bool is_request_disconnected(const httplib::Request &req) {
    return static_cast<bool>(req.is_connection_closed) &&
           req.is_connection_closed();
  }

  void log_client_disconnect(std::string_view route, std::string_view mode,
                             std::string_view phase) const {
    if (const char *path = std::getenv("MIV_LOG_LEVEL_FILE"); path && *path) {
      std::ifstream setting(path);
      std::string level;
      setting >> level;
      if (level == "ERROR" || level == "WARNING") {
        return;
      }
    }
    std::clog << "[ninfer-metal-serve] INFO client_disconnect route=" << route
              << " mode=" << mode << " phase=" << phase << "\n";
  }

  Impl(ServeConfig cfg, std::shared_ptr<MultiModelHost> host,
       ProviderRegistry registry = {})
      : config(std::move(cfg)), host_(std::move(host)),
        registry_(std::move(registry)) {
    if (const char *tok = std::getenv("MIV_ADMIN_TOKEN"); tok && *tok) {
      admin_token_ = tok;
    }
    if (host_ == nullptr ||
        (!config.allow_empty && host_->model_count() == 0)) {
      throw std::invalid_argument(
          "ServeHttpServer requires a MultiModelHost with at least one model");
    }
    primary_model_id = host_->primary_model_id();
    resolved_aliases = config.server_aliases.empty()
                           ? detect_server_aliases(config.host)
                           : config.server_aliases;
    if (!config.aux_service_url.empty()) {
      auto init_snap = std::make_shared<AuxRuntimeSnapshot>();
      init_snap->url = config.aux_service_url;
      init_snap->token = config.aux_service_token;
      (void)parse_aux_url(config.aux_service_url, init_snap->host,
                          init_snap->port);
      std::unique_lock lock(aux_mutex_);
      aux_snapshot_ = std::move(init_snap);
    }

    // Ensure multipart audio and MarkItDown base64 uploads fit under httplib payload cap.
    const std::size_t audio_bytes =
        static_cast<std::size_t>(
            std::max<std::uint64_t>(1, config.max_audio_upload_mb)) *
        1024ULL * 1024ULL;
    const std::size_t payload_cap = std::max<std::size_t>(
        512ULL * 1024ULL * 1024ULL,
        (audio_bytes * 4ULL) / 3ULL + 16ULL * 1024ULL * 1024ULL);
    server.set_payload_max_length(payload_cap);
    server.set_keep_alive_timeout(120);
    server.set_keep_alive_max_count(1000);
    server.set_tcp_nodelay(true);
    server.set_socket_options([](socket_t sock) {
      httplib::default_socket_options(sock);
      int rcvbuf = 1024 * 1024;
      (void)::setsockopt(sock, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));
      int yes = 1;
      (void)::setsockopt(sock, SOL_SOCKET, SO_KEEPALIVE, &yes, sizeof(yes));
#ifdef __APPLE__
      int idle = 15;
      int intvl = 5;
      int cnt = 3;
      (void)::setsockopt(sock, IPPROTO_TCP, TCP_KEEPALIVE, &idle, sizeof(idle));
      (void)::setsockopt(sock, IPPROTO_TCP, TCP_KEEPINTVL, &intvl,
                         sizeof(intvl));
      (void)::setsockopt(sock, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof(cnt));
#endif
    });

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

    OpenAIResponsesCallbacks resp_cb;
    resp_cb.resolve_model = [this](const OrderedJson &body,
                                   httplib::Response &res) {
      return resolve_target_model(body, res).model;
    };
    resp_cb.merge_mcp_tools = [this](OrderedJson &tools) {
      merge_cached_mcp_tools_openai(tools);
    };
    resp_cb.is_disconnected = [](const httplib::Request &req) {
      return is_request_disconnected(req);
    };
    resp_cb.on_client_disconnect = [this](bool is_stream) {
      (is_stream ? client_disconnects_stream : client_disconnects_non_stream)
          .fetch_add(1, std::memory_order_relaxed);
      log_client_disconnect("/v1/responses",
                            is_stream ? "stream" : "non_stream", "disconnect");
    };
    resp_cb.resolve_priority = [this](const ModelInstance &target,
                                      const OrderedJson &body) {
      return classify_request_priority(target, body);
    };
    responses_handler_ = std::make_unique<OpenAIResponsesHandler>(
        config, *host_, responses_store_, prompt_prep_cache_,
        std::move(resp_cb));

    register_routes();
  }

  ~Impl() { stop_managed_aux(); }

  void stop_managed_aux() const {
    std::lock_guard lock(aux_launch_mutex_);
    if (managed_aux_pid_ <= 0) {
      return;
    }
    const pid_t pid = managed_aux_pid_;
    managed_aux_pid_ = -1;
    (void)::kill(pid, SIGTERM);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    int status = 0;
    while (std::chrono::steady_clock::now() < deadline) {
      const pid_t w = ::waitpid(pid, &status, WNOHANG);
      if (w == pid || w < 0) {
        return;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    (void)::kill(pid, SIGKILL);
    (void)::waitpid(pid, &status, 0);
  }

  std::shared_ptr<const AuxRuntimeSnapshot> get_aux_snapshot() const {
    std::shared_lock lock(aux_mutex_);
    return aux_snapshot_;
  }

  bool aux_enabled() const {
    const auto snap = get_aux_snapshot();
    return snap != nullptr && snap->endpoint_ready();
  }

  static httplib::Headers
  aux_headers_for(const AuxRuntimeSnapshot &snap,
                  const std::string &content_type = {}) {
    httplib::Headers h;
    if (!snap.token.empty()) {
      h.emplace("X-MIV-Aux-Token", snap.token);
    }
    if (!content_type.empty()) {
      h.emplace("Content-Type", content_type);
    }
    return h;
  }

  std::shared_ptr<const AuxRuntimeSnapshot>
  ensure_aux_started_on_demand() const {
    auto snap = get_aux_snapshot();
    if (snap && snap->endpoint_ready()) {
      return snap;
    }
    std::lock_guard launch_lock(aux_launch_mutex_);
    snap = get_aux_snapshot();
    if (snap && snap->endpoint_ready()) {
      return snap;
    }

    const char *py_env = std::getenv("MIV_AUX_PYTHON");
    const char *script_env = std::getenv("MIV_AUX_SCRIPT");
    if (!py_env || !*py_env || !script_env || !*script_env) {
      return snap;
    }
    const std::string py_path(py_env);
    const std::string script_path(script_env);
    const char *cfg_env = std::getenv("MIV_AUX_CONFIG_FILE");
    const std::string token = "aux-" + generate_random_hex(16);

    int pipe_fds[2] = {-1, -1};
    if (::pipe(pipe_fds) != 0) {
      return snap;
    }
    struct FdGuard {
      int fd = -1;
      ~FdGuard() {
        if (fd >= 0) ::close(fd);
      }
    };
    FdGuard read_guard{pipe_fds[0]};
    FdGuard write_guard{pipe_fds[1]};

    posix_spawn_file_actions_t actions;
    if (::posix_spawn_file_actions_init(&actions) != 0) {
      return snap;
    }
    struct ActionsGuard {
      posix_spawn_file_actions_t *a;
      ~ActionsGuard() { ::posix_spawn_file_actions_destroy(a); }
    } actions_guard{&actions};

    (void)::posix_spawn_file_actions_addclose(&actions, read_guard.fd);
    (void)::posix_spawn_file_actions_adddup2(&actions, write_guard.fd,
                                             STDOUT_FILENO);
    (void)::posix_spawn_file_actions_addclose(&actions, write_guard.fd);

    std::vector<std::string> argv_storage = {
        py_path, script_path, "--port", "0", "--token", token,
    };
    if (cfg_env && *cfg_env) {
      argv_storage.emplace_back("--config-file");
      argv_storage.emplace_back(cfg_env);
    }
    std::vector<char *> argv_ptrs;
    argv_ptrs.reserve(argv_storage.size() + 1U);
    for (auto &a : argv_storage) {
      argv_ptrs.push_back(a.data());
    }
    argv_ptrs.push_back(nullptr);

    std::unordered_map<std::string, std::string> env_map;
#ifdef __APPLE__
    char **base_env = *_NSGetEnviron();
#else
    char **base_env = environ;
#endif
    if (base_env != nullptr) {
      for (char **ep = base_env; *ep != nullptr; ++ep) {
        const std::string_view entry(*ep);
        const std::size_t eq = entry.find('=');
        if (eq != std::string_view::npos) {
          env_map[std::string(entry.substr(0, eq))] =
              std::string(entry.substr(eq + 1U));
        }
      }
    }
    if (const char *ph = std::getenv("MIV_AUX_PYTHONHOME"); ph && *ph) {
      env_map["PYTHONHOME"] = ph;
    }
    if (const char *pp = std::getenv("MIV_AUX_PYTHONPATH"); pp && *pp) {
      env_map["PYTHONPATH"] = pp;
    }
    env_map["PYTHONDONTWRITEBYTECODE"] = "1";
    env_map["PYTHONNOUSERSITE"] = "1";

    std::vector<std::string> env_storage;
    env_storage.reserve(env_map.size());
    for (const auto &[k, v] : env_map) {
      env_storage.push_back(k + "=" + v);
    }
    std::vector<char *> env_ptrs;
    env_ptrs.reserve(env_storage.size() + 1U);
    for (auto &e : env_storage) {
      env_ptrs.push_back(e.data());
    }
    env_ptrs.push_back(nullptr);

    pid_t child_pid = -1;
    const int rc = ::posix_spawn(&child_pid, py_path.c_str(), &actions, nullptr,
                                 argv_ptrs.data(), env_ptrs.data());
    ::close(write_guard.fd);
    write_guard.fd = -1;
    if (rc != 0 || child_pid <= 0) {
      return snap;
    }

    std::string line_buf;
    int discovered_port = 0;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(4);
    while (std::chrono::steady_clock::now() < deadline) {
      struct pollfd pfd {};
      pfd.fd = read_guard.fd;
      pfd.events = POLLIN;
      const int pr = ::poll(&pfd, 1, 100);
      if (pr > 0 && (pfd.revents & POLLIN) != 0) {
        char buf[256];
        const ssize_t n = ::read(read_guard.fd, buf, sizeof(buf));
        if (n <= 0) break;
        line_buf.append(buf, static_cast<std::size_t>(n));
        const std::size_t nl = line_buf.find('\n');
        if (nl != std::string::npos) {
          const auto parsed =
              Json::parse(line_buf.substr(0, nl), nullptr, false);
          if (parsed.is_object() && parsed.contains("port") &&
              parsed.at("port").is_number_integer()) {
            const int p = parsed.at("port").get<int>();
            if (p > 0 && p <= 65535) {
              discovered_port = p;
              break;
            }
          }
          break;
        }
      } else {
        int st = 0;
        if (::waitpid(child_pid, &st, WNOHANG) == child_pid) {
          child_pid = -1;
          break;
        }
      }
    }

    if (discovered_port <= 0) {
      if (child_pid > 0) {
        (void)::kill(child_pid, SIGTERM);
        int st = 0;
        (void)::waitpid(child_pid, &st, 0);
      }
      return snap;
    }

    managed_aux_pid_ = child_pid;
    auto next = std::make_shared<AuxRuntimeSnapshot>(
        snap ? *snap : AuxRuntimeSnapshot{});
    next->url = "http://127.0.0.1:" + std::to_string(discovered_port);
    next->host = "127.0.0.1";
    next->port = discovered_port;
    next->token = token;
    {
      std::unique_lock lock(aux_mutex_);
      aux_snapshot_ = next;
    }
    return next;
  }

  std::optional<Json> aux_get_json(const AuxRuntimeSnapshot &snap,
                                   const std::string &path,
                                   int timeout_s = 10) const {
    if (!snap.endpoint_ready()) return std::nullopt;
    httplib::Client cli(snap.host, snap.port);
    cli.set_connection_timeout(2, 0);
    cli.set_read_timeout(timeout_s, 0);
    auto r = cli.Get(path, aux_headers_for(snap));
    if (!r || r->status < 200 || r->status >= 300) return std::nullopt;
    auto parsed = Json::parse(r->body, nullptr, false);
    if (parsed.is_discarded()) return std::nullopt;
    return parsed;
  }

  bool aux_post_json(const AuxRuntimeSnapshot &snap, const std::string &path,
                     const OrderedJson &payload, int &status_out,
                     std::string &body_out, std::string &ct_out,
                     int timeout_s = 120) const {
    if (!snap.endpoint_ready()) return false;
    httplib::Client cli(snap.host, snap.port);
    cli.set_connection_timeout(2, 0);
    cli.set_read_timeout(timeout_s, 0);
    auto r = cli.Post(path, aux_headers_for(snap), payload.dump(),
                      "application/json");
    if (!r) return false;
    status_out = r->status;
    body_out = std::move(r->body);
    ct_out = r->get_header_value("Content-Type");
    if (ct_out.empty()) ct_out = "application/json";
    return true;
  }

  void proxy_to_aux(const httplib::Request &req, httplib::Response &res,
                    const std::string &target_path,
                    bool enforce_audio_limit = false) const {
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
    const auto snap = ensure_aux_started_on_demand();
    if (!snap || !snap->endpoint_ready()) {
      write_openai_error(
          res, 503,
          "Auxiliary Python service is not connected (configure --aux-service-url or run via MIV.app)",
          "server_error", "aux_service_unavailable");
      return;
    }
    httplib::Client cli(snap->host, snap->port);
    cli.set_connection_timeout(3, 0);
    cli.set_read_timeout(600, 0);
    cli.set_write_timeout(120, 0);
    httplib::Headers h = aux_headers_for(*snap);
    if (enforce_audio_limit) {
      h.emplace("X-MIV-Max-Audio-MB",
                std::to_string(config.max_audio_upload_mb));
    }
    if (config.embedding_batch_size > 0) {
      h.emplace("X-MIV-Embedding-Batch-Size",
                std::to_string(config.embedding_batch_size));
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
            .content_type = file.content_type.empty()
                                ? "application/octet-stream"
                                : file.content_type,
        });
      }
      r = cli.Post(target_path, h, items);
    } else {
      r = cli.Post(target_path, h, req.body,
                   ct.empty() ? "application/json" : ct);
    }
    if (!r) {
      write_openai_error(res, 502,
                         "Failed to reach auxiliary service at " + snap->url,
                         "server_error", "aux_service_error");
      return;
    }
    res.status = r->status;
    std::string resp_ct = r->get_header_value("Content-Type");
    if (resp_ct.empty()) resp_ct = "application/json";
    res.set_content(r->body, resp_ct);
  }

  // Zero-RPC in-memory MCP tool merge used identically by /v1/messages/count_tokens,
  // /v1/messages, /v1/chat/completions, and /v1/responses.
  void merge_cached_mcp_tools_openai(OrderedJson &tools) const {
    const auto snap = get_aux_snapshot();
    if (!snap || !snap->mcp_expose_tools ||
        !snap->cached_mcp_tools_openai.is_array() ||
        snap->cached_mcp_tools_openai.empty()) {
      return;
    }
    if (!tools.is_array()) {
      tools = OrderedJson::array();
    }
    std::unordered_set<std::string> existing;
    for (const auto &t : tools) {
      if (t.is_object() && t.contains("function") &&
          t.at("function").is_object()) {
        existing.insert(t.at("function").value("name", ""));
      }
    }
    for (const auto &mt : snap->cached_mcp_tools_openai) {
      if (!mt.is_object() || !mt.contains("function") ||
          !mt.at("function").is_object()) {
        continue;
      }
      const std::string name = mt.at("function").value("name", "");
      if (!name.empty() && existing.insert(name).second) {
        tools.push_back(mt);
      }
    }
  }

  void handle_internal_aux_register(const httplib::Request &req,
                                    httplib::Response &res) {
    OrderedJson body;
    try {
      body = OrderedJson::parse(req.body);
    } catch (const std::exception &err) {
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
    const auto prev = get_aux_snapshot();
    auto next = std::make_shared<AuxRuntimeSnapshot>(
        prev ? *prev : AuxRuntimeSnapshot{});
    if (body.contains("aux_service_url") &&
        body.at("aux_service_url").is_string()) {
      next->url = body.at("aux_service_url").get<std::string>();
      next->host.clear();
      next->port = 0;
      if (!next->url.empty()) {
        (void)parse_aux_url(next->url, next->host, next->port);
      }
    }
    if (body.contains("aux_service_token") &&
        body.at("aux_service_token").is_string()) {
      next->token = body.at("aux_service_token").get<std::string>();
    }
    if (body.contains("mcp_expose_tools") &&
        body.at("mcp_expose_tools").is_boolean()) {
      next->mcp_expose_tools = body.at("mcp_expose_tools").get<bool>();
    }
    if (body.contains("markitdown_enabled") &&
        body.at("markitdown_enabled").is_boolean()) {
      next->markitdown_enabled = body.at("markitdown_enabled").get<bool>();
    }
    if (body.contains("markitdown_expose_model") &&
        body.at("markitdown_expose_model").is_boolean()) {
      next->markitdown_expose_model =
          body.at("markitdown_expose_model").get<bool>();
    }
    if (body.contains("mcp_tools") && body.at("mcp_tools").is_array()) {
      next->cached_mcp_tools_openai = body.at("mcp_tools");
    } else if (!next->mcp_expose_tools) {
      next->cached_mcp_tools_openai = OrderedJson::array();
    }
    if (body.contains("virtual_models") && body.at("virtual_models").is_array()) {
      next->cached_virtual_models =
          Json::parse(body.at("virtual_models").dump(), nullptr, false);
      if (!next->cached_virtual_models.is_array()) {
        next->cached_virtual_models = Json::array();
      }
    } else {
      next->cached_virtual_models = Json::array();
      if (next->markitdown_enabled && next->markitdown_expose_model) {
        next->cached_virtual_models.push_back(Json{
            {"id", "markitdown"},
            {"object", "model"},
            {"created", created_ts},
            {"owned_by", "miv-aux"},
        });
      }
    }
    {
      std::unique_lock lock(aux_mutex_);
      aux_snapshot_ = next;
    }
    write_json_response(
        res, 200,
        {{"ok", true},
         {"aux_available", next->endpoint_ready()},
         {"mcp_tools_count", next->cached_mcp_tools_openai.size()}});
  }

  void handle_internal_mcp_reload(const httplib::Request &req,
                                  httplib::Response &res) {
    const auto snap = get_aux_snapshot();
    if (!snap || !snap->endpoint_ready()) {
      write_json_response(res, 200,
                          {{"ok", true},
                           {"aux_available", false},
                           {"mcp_tools_count", 0}});
      return;
    }
    // Refresh in-memory cached MCP tools once from aux (never on inference hot path).
    if (auto fetched = aux_get_json(*snap, "/internal/mcp/tools?format=openai", 5);
        fetched && fetched->is_object()) {
      auto next = std::make_shared<AuxRuntimeSnapshot>(*snap);
      if (fetched->contains("expose_tools") &&
          fetched->at("expose_tools").is_boolean()) {
        next->mcp_expose_tools = fetched->at("expose_tools").get<bool>();
      }
      if (fetched->contains("tools") && fetched->at("tools").is_array()) {
        next->cached_mcp_tools_openai =
            OrderedJson::parse(fetched->at("tools").dump(), nullptr, false);
        if (!next->cached_mcp_tools_openai.is_array()) {
          next->cached_mcp_tools_openai = OrderedJson::array();
        }
      }
      {
        std::unique_lock lock(aux_mutex_);
        aux_snapshot_ = next;
      }
      write_json_response(
          res, 200,
          {{"ok", true},
           {"aux_available", true},
           {"mcp_tools_count", next->cached_mcp_tools_openai.size()}});
      return;
    }
    (void)req;
    write_json_response(
        res, 200,
        {{"ok", true},
         {"aux_available", true},
         {"mcp_tools_count", snap->cached_mcp_tools_openai.size()}});
  }

  static void add_ane_request(Json &object, const ModelInstance &model) {
    if (model.configured_ane_mode)
      object["prefill_ane_mode"] =
          prefill_ane_mode_to_string(*model.configured_ane_mode);
  }

  static void add_kv_accel_request(Json &object, const ModelInstance &model) {
    if (model.configured_kv_accel_mode)
      object["kv_accel_mode"] =
          kv_accel_mode_to_string(*model.configured_kv_accel_mode);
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
      if (!stats.ple_format.empty())
        model["ple_format"] = stats.ple_format;
      if (!stats.ple_artifact_file.empty())
        model["ple_artifact_file"] = stats.ple_artifact_file;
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
      model["kv_l1_parked_pages"] = stats.kv_l1_parked_pages;
      model["kv_l1_recalled_pages_total"] = stats.kv_l1_recalled_pages_total;
      model["kv_evicted_pages_total"] = stats.kv_evicted_pages_total;
      model["kvmem_offloaded_bytes"] = stats.kvmem_offloaded_bytes;
      model["kvmem_written_bytes_total"] = stats.kvmem_written_bytes_total;
      model["kvmem_recalled_pages_total"] = stats.kvmem_recalled_pages_total;
      model["kvmem_session_restores_total"] =
          stats.kvmem_session_restores_total;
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
    model["mtp_shared_kv_pages"] = stats.mtp_shared_kv_pages;
    model["nvme_index_load_ms"] = stats.nvme_index_load_ms;
    model["nvme_index_entries"] = stats.nvme_index_entries;
    if (stats.max_context > 0) {
      model["max_context"] =
          std::min(model.at("max_context").get<int>(), stats.max_context);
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
    const std::int32_t eff_max_ctx = result.at("max_context").get<std::int32_t>();
    const std::int32_t native_max_pos =
        (m.chat_template != nullptr &&
         m.chat_template->metadata().max_position_embeddings > 0)
            ? m.chat_template->metadata().max_position_embeddings
            : eff_max_ctx;
    const std::int32_t max_out =
        m.max_output_tokens > 0
            ? std::min(m.max_output_tokens, eff_max_ctx)
            : std::min<std::int32_t>(32768,
                                     std::max<std::int32_t>(1, eff_max_ctx / 2));

    result["max_model_len"] = eff_max_ctx;
    result["context_length"] = eff_max_ctx;
    result["context_window"] = eff_max_ctx;
    result["native_max_position_embeddings"] = native_max_pos;
    result["max_output_tokens"] = max_out;
    result["max_tokens"] = max_out;
    result["lora_adapter"] = std::move(lora_adapter);
    result["lora_mode"] = std::move(lora_mode);
    result["lora_buffer_bytes"] = lora_buffer_bytes;
    result["lora_adapted_layers"] = lora_adapted_layers;
    const ThinkingCapabilities thinking_caps = resolve_thinking_capabilities(m);
    result["reasoning_efforts"] = thinking_caps.reasoning_effort.levels;
    result["supported_endpoints"] = Json::array({
        "/v1/responses",
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/v1/chat/completions",
        "/v1/completions",
    });
    result["capabilities"] = {
        {"tool_call", true},
        {"structured_output", false},
        {"json_object_best_effort", true},
        {"stateful_responses", true},
        {"prompt_caching", true},
        {"zstd_compression", true},
        {"thinking",
         {
             {"supported", thinking_caps.supported},
             {"mode", thinking_control_mode_to_string(thinking_caps.mode)},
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

  struct FallbackPolicyData {
    bool enabled = false;
    std::string preferred;
    std::string fast_model;
  };

  FallbackPolicyData read_fallback_policy() const {
    FallbackPolicyData out;
    if (config.model_fallback_file.empty()) {
      return out;
    }
    std::ifstream stream(config.model_fallback_file);
    if (!stream) {
      return out;
    }
    const Json policy = Json::parse(stream, nullptr, false);
    if (!policy.is_object()) {
      return out;
    }
    out.enabled = policy.contains("enabled") && policy.at("enabled") == true;
    if (const auto id = policy.find("preferred");
        id != policy.end() && id->is_string()) {
      out.preferred = id->get<std::string>();
    }
    if (const auto fm = policy.find("fastModel");
        fm != policy.end() && fm->is_string()) {
      out.fast_model = fm->get<std::string>();
    } else if (const auto fm2 = policy.find("fast_model");
               fm2 != policy.end() && fm2->is_string()) {
      out.fast_model = fm2->get<std::string>();
    }
    return out;
  }

  static bool is_model_available(const std::shared_ptr<ModelInstance> &model) {
    if (!model || !model->router || !model->router->is_running()) return false;
    try {
      return model->router->capacity().accepting;
    } catch (const std::exception &) {
      return false;
    }
  }

  std::string effective_fast_model_id(const FallbackPolicyData &policy) const {
    if (!policy.fast_model.empty()) return policy.fast_model;
    return config.fast_model;
  }

  std::shared_ptr<ModelInstance>
  fallback_model(const FallbackPolicyData &policy) const {
    if (!policy.enabled) return nullptr;
    if (!policy.preferred.empty()) {
      const auto preferred = host_->find_model(policy.preferred);
      if (is_model_available(preferred)) return preferred;
    }
    for (const auto &model : host_->models()) {
      if (is_model_available(model)) return model;
    }
    return nullptr;
  }

  RequestPriority classify_request_priority(
      const ModelInstance &target, const OrderedJson &body,
      const httplib::Request *req = nullptr) const {
    if (req != nullptr) {
      const std::string hdr =
          trim_and_lower_ascii(req->get_header_value("X-MIV-Priority"));
      if (hdr == "interactive") return RequestPriority::Interactive;
      if (hdr == "background") return RequestPriority::Background;
      if (hdr == "normal") return RequestPriority::Normal;
    }
    const auto policy = read_fallback_policy();
    const std::string fast_id = effective_fast_model_id(policy);
    if (!fast_id.empty() &&
        (target.id == fast_id ||
         (!target.api_alias.empty() && target.api_alias == fast_id))) {
      return RequestPriority::Interactive;
    }
    if (body.contains("model") && body.at("model").is_string() &&
        is_fast_model_alias(body.at("model").get_ref<const std::string &>())) {
      return RequestPriority::Interactive;
    }
    return RequestPriority::Normal;
  }

  struct ResolvedTargetModel {
    std::shared_ptr<ModelInstance> model;
    RequestPriority priority = RequestPriority::Normal;
  };

  ResolvedTargetModel resolve_target_model(
      const OrderedJson &body, httplib::Response &res,
      const httplib::Request *req = nullptr) const {
    std::string requested;
    if (body.contains("model") && !body.at("model").is_null()) {
      if (!body.at("model").is_string()) {
        write_openai_error(res, 400, "model must be a string",
                           "invalid_request_error", "invalid_model");
        return {};
      }
      requested = body.at("model").get<std::string>();
    }
    if (requested.empty()) {
      const auto all = host_->models();
      if (all.size() == 1) {
        return {all.front(),
                classify_request_priority(*all.front(), body, req)};
      }
      write_openai_error(
          res, 400, "model field is required when multiple models are loaded",
          "invalid_request_error", "missing_model");
      return {};
    }
    auto found = host_->find_model(requested);
    if (found != nullptr) {
      return {found, classify_request_priority(*found, body, req)};
    }
    const auto policy = read_fallback_policy();
    if (is_fast_model_alias(requested)) {
      const std::string fast_id = effective_fast_model_id(policy);
      if (!fast_id.empty()) {
        const auto fast_inst = host_->find_model(fast_id);
        if (is_model_available(fast_inst)) {
          return {fast_inst, RequestPriority::Interactive};
        }
      }
    }
    if (auto fallback = fallback_model(policy)) {
      return {fallback, classify_request_priority(*fallback, body, req)};
    }
    if (req != nullptr && req->path.find("/v1/messages") != std::string::npos) {
      const std::string lower_req = trim_and_lower_ascii(requested);
      if (lower_req.starts_with("claude-") || lower_req == "sonnet" ||
          lower_req == "opus" || lower_req == "haiku") {
        if (!policy.preferred.empty()) {
          if (const auto pref = host_->find_model(policy.preferred);
              is_model_available(pref)) {
            return {pref, classify_request_priority(*pref, body, req)};
          }
        }
        for (const auto &m : host_->models()) {
          if (is_model_available(m)) {
            return {m, classify_request_priority(*m, body, req)};
          }
        }
      }
    }
    write_openai_error(res, 404, "Model '" + requested + "' not found",
                       "invalid_request_error", "model_not_found");
    return {};
  }

  enum class NonStreamRunStatus {
    Completed,
    Disconnected,
    Failed,
  };

  struct NonStreamRunResult {
    NonStreamRunStatus status = NonStreamRunStatus::Completed;
    std::string backend_finish_reason;
    std::optional<RequestStats> started_stats;
    std::optional<RequestStats> final_stats;
    std::string error_msg;
    bool saw_first_token = false;
    std::chrono::steady_clock::time_point started_tp{};
    std::chrono::steady_clock::time_point first_token_tp{};
  };

  template <typename OnTokenFn>
  NonStreamRunResult execute_non_stream_with_disconnect_guard(
      const httplib::Request &req, httplib::Response &res,
      const std::shared_ptr<RequestStream> &req_stream,
      std::string_view route_label, OnTokenFn &&on_token) {
    NonStreamRunResult result;
    std::size_t token_count = 0;
    bool soft_stopped = false;
    TokenEvent ev;
    while (true) {
      if (is_request_disconnected(req)) {
        client_disconnects_non_stream.fetch_add(1, std::memory_order_relaxed);
        log_client_disconnect(route_label, "non_stream", "poll");
        req_stream->cancel();
        res.status = 499;
        result.status = NonStreamRunStatus::Disconnected;
        return result;
      }
      const auto poll_interval = result.saw_first_token
                                     ? kDisconnectPollInterval
                                     : std::chrono::milliseconds(50);
      const auto poll = req_stream->next_event_for(poll_interval, ev);
      if (poll == RequestStream::PollStatus::Closed) {
        break;
      }
      if (poll == RequestStream::PollStatus::Timeout) {
        continue;
      }
      if (ev.kind == EventKind::started) {
        result.started_tp = std::chrono::steady_clock::now();
        if (ev.request_stats.has_value()) {
          result.started_stats = std::move(ev.request_stats);
        }
        continue;
      }
      if (ev.kind == EventKind::tokens) {
        if (soft_stopped) {
          continue;
        }
        if (!result.saw_first_token && !ev.tokens.empty()) {
          result.saw_first_token = true;
          result.first_token_tp = std::chrono::steady_clock::now();
        }
        for (const std::int32_t tok : ev.tokens) {
          ++token_count;
          if ((token_count & 7U) == 0U && is_request_disconnected(req)) {
            client_disconnects_non_stream.fetch_add(1,
                                                    std::memory_order_relaxed);
            log_client_disconnect(route_label, "non_stream", "decode");
            req_stream->cancel();
            res.status = 499;
            result.status = NonStreamRunStatus::Disconnected;
            return result;
          }
          if (on_token(tok)) {
            soft_stopped = true;
            req_stream->stop_generation();
            break;
          }
        }
      } else {
        result.backend_finish_reason = std::move(ev.finish_reason);
        if (ev.request_stats.has_value()) {
          result.final_stats = std::move(ev.request_stats);
        }
        if (ev.kind == EventKind::failed) {
          result.status = NonStreamRunStatus::Failed;
          result.error_msg =
              ev.error.empty() ? "engine generation failed" : ev.error;
        } else if (ev.kind == EventKind::aborted && !soft_stopped) {
          res.status = 499;
          result.status = NonStreamRunStatus::Disconnected;
        }
        break;
      }
    }
    return result;
  }

  struct StreamGuardContext {
    const httplib::Request *http_req = nullptr;
    std::shared_ptr<RequestStream> req_stream;
    std::shared_ptr<std::atomic<bool>> disconnect_recorded;
    std::shared_ptr<std::atomic<bool>> graceful_stop;
    std::atomic<std::uint64_t> *disconnect_counter = nullptr;
    const Impl *owner = nullptr;
    std::string route_label;
    bool client_disconnected = false;

    [[nodiscard]] bool is_disconnected(httplib::DataSink &sink) const noexcept {
      if (!sink.is_writable()) {
        return true;
      }
      return http_req != nullptr && is_request_disconnected(*http_req);
    }

    void mark_graceful_stop() noexcept {
      if (graceful_stop) {
        graceful_stop->store(true, std::memory_order_release);
      }
    }

    void soft_stop() {
      mark_graceful_stop();
      if (req_stream) {
        req_stream->stop_generation();
      }
    }

    void mark_disconnected(std::string_view phase = "write") {
      client_disconnected = true;
      if (req_stream &&
          (!graceful_stop ||
           !graceful_stop->load(std::memory_order_acquire))) {
        req_stream->cancel();
      }
      if (disconnect_recorded &&
          !disconnect_recorded->exchange(true, std::memory_order_relaxed)) {
        if (disconnect_counter) {
          disconnect_counter->fetch_add(1, std::memory_order_relaxed);
        }
        if (owner) {
          owner->log_client_disconnect(route_label, "stream", phase);
        }
      }
    }
  };

  template <typename StreamBodyFn>
  void execute_stream_with_disconnect_guard(
      const httplib::Request &req, httplib::Response &res,
      std::shared_ptr<RequestStream> req_stream, std::string route_label,
      StreamBodyFn &&body_fn) {
    res.set_header("Cache-Control", "no-cache");
    res.set_header("Connection", "keep-alive");
    res.set_header("X-Accel-Buffering", "no");

    auto disconnect_recorded = std::make_shared<std::atomic<bool>>(false);
    auto graceful_stop = std::make_shared<std::atomic<bool>>(false);
    auto releaser_stream = req_stream;

    StreamGuardContext ctx{
        .http_req = &req,
        .req_stream = std::move(req_stream),
        .disconnect_recorded = disconnect_recorded,
        .graceful_stop = graceful_stop,
        .disconnect_counter = &client_disconnects_stream,
        .owner = this,
        .route_label = route_label,
        .client_disconnected = false,
    };

    res.set_chunked_content_provider(
        "text/event-stream; charset=utf-8",
        [ctx = std::move(ctx),
         body_fn = std::forward<StreamBodyFn>(body_fn)](
            std::size_t /*offset*/, httplib::DataSink &sink) mutable {
          body_fn(sink, ctx);
          if (ctx.client_disconnected) {
            return false;
          }
          ctx.mark_graceful_stop();
          sink.done();
          return true;
        },
        [releaser_stream = std::move(releaser_stream),
         disconnect_recorded = std::move(disconnect_recorded),
         graceful_stop = std::move(graceful_stop),
         disconnect_counter = &client_disconnects_stream, owner = this,
         route_label = std::move(route_label)](bool success) {
          if (!success &&
              (!graceful_stop ||
               !graceful_stop->load(std::memory_order_acquire))) {
            if (releaser_stream) {
              releaser_stream->cancel();
            }
            if (disconnect_recorded &&
                !disconnect_recorded->exchange(true,
                                               std::memory_order_relaxed)) {
              disconnect_counter->fetch_add(1, std::memory_order_relaxed);
              owner->log_client_disconnect(route_label, "stream", "releaser");
            }
          }
        });
  }

  void handle_list_models(httplib::Response &res) const {
    Json data = Json::array();
    for (const auto &m : host_->models()) {
      Json obj = model_object(*m);
      data.push_back(obj);
      if (!m->api_alias.empty() && m->api_alias != m->id) {
        Json alias_obj = obj;
        alias_obj["id"] = m->api_alias;
        alias_obj["alias_of"] = m->id;
        data.push_back(std::move(alias_obj));
      }
    }
    const auto snap = get_aux_snapshot();
    if (snap && snap->cached_virtual_models.is_array()) {
      for (const auto &vm : snap->cached_virtual_models) {
        data.push_back(vm);
      }
    }
    write_json_response(res, 200, {{"object", "list"}, {"data", std::move(data)}});
  }

  void handle_get_model(const std::string &requested_id,
                        httplib::Response &res) const {
    const auto found = host_->find_model(requested_id);
    if (found == nullptr) {
      write_openai_error(res, 404, "Model '" + requested_id + "' not found",
                         "invalid_request_error", "model_not_found");
      return;
    }
    write_json_response(res, 200, model_object(*found));
  }

  void handle_get_config_toml(const httplib::Request &req,
                              httplib::Response &res) const {
    ServeConfig effective_cfg = config;
    if (host_->model_count() > 0) {
      std::vector<ModelServeConfig> live_models;
      for (const auto &m : host_->models()) {
        if (m && !m->source_config.model_dir.empty()) {
          live_models.push_back(m->source_config);
        }
      }
      if (!live_models.empty()) {
        effective_cfg.models = std::move(live_models);
        effective_cfg.model_dir.clear();
      }
    }
    const std::string toml = serialize_serve_config_to_toml(effective_cfg);
    if (req.has_param("format") && req.get_param_value("format") == "json") {
      write_json_response(res, 200, {{"toml", toml}});
      return;
    }
    res.status = 200;
    res.set_content(toml, "application/toml; charset=utf-8");
  }

  void handle_validate_config_toml(const httplib::Request &req,
                                   httplib::Response &res) const {
    std::string toml_text;
    std::filesystem::path base_dir;
    const std::string ct = trim_and_lower_ascii(req.get_header_value("Content-Type"));
    if (ct.find("json") != std::string::npos ||
        (!req.body.empty() && req.body.front() == '{')) {
      const Json body = Json::parse(req.body, nullptr, false);
      if (body.is_object() && body.contains("toml") &&
          body.at("toml").is_string()) {
        toml_text = body.at("toml").get<std::string>();
        if (body.contains("base_dir") && body.at("base_dir").is_string()) {
          base_dir = body.at("base_dir").get<std::string>();
        }
      } else {
        toml_text = req.body;
      }
    } else {
      toml_text = req.body;
    }

    if (toml_text.empty()) {
      write_json_response(
          res, 400,
          {{"valid", false},
           {"ok", false},
           {"error",
            {{"message", "TOML payload is empty"},
             {"line", nullptr},
             {"field", "toml"}}}});
      return;
    }

    try {
      const ServeConfig parsed = parse_serve_toml_string(toml_text, base_dir);
      const auto resolved_models = resolve_model_configs(parsed);
      Json models_preview = Json::array();
      for (const auto &m : resolved_models) {
        const std::string id = resolve_model_id(m);
        Json efforts = Json::array();
        if (const auto live = host_->find_model(id); live != nullptr) {
          efforts = resolve_thinking_capabilities(*live).reasoning_effort.levels;
        }
        Json entry = {
            {"id", id},
            {"alias", m.api_alias},
            {"directory", m.model_dir},
            {"model_dir", m.model_dir},
            {"max_context", m.max_context},
            {"max_concurrency", m.max_concurrency},
            {"max_output_tokens",
             m.max_output_tokens > 0
                 ? m.max_output_tokens
                 : std::min<std::int32_t>(32768,
                                          std::max<std::int32_t>(
                                              1, m.max_context / 2))},
            {"kv_dtype", m.kv_dtype},
            {"spec_backend",
             spec_backend_name(m.spec_backend, m.spec_backend_auto)},
            {"reasoning_efforts", std::move(efforts)},
        };
        if (m.prefix_cache_gb.has_value()) {
          entry["prefix_cache_gb"] = *m.prefix_cache_gb;
        }
        models_preview.push_back(std::move(entry));
      }
      const std::uint64_t mem_bytes = resolve_total_memory_budget_bytes(parsed);
      Json resp = {
          {"valid", true},
          {"ok", true},
          {"server",
           {{"host", parsed.host},
            {"port", parsed.port},
            {"clamp_max_tokens", parsed.clamp_max_tokens},
            {"clamp_sampling_params", parsed.clamp_sampling_params},
            {"unsupported_media_policy",
             unsupported_media_policy_to_string(parsed.unsupported_media_policy)},
            {"strict_json_schema_policy",
             strict_json_schema_policy_to_string(
                 parsed.strict_json_schema_policy)},
            {"fast_model", parsed.fast_model}}},
          {"models", std::move(models_preview)},
      };
      if (mem_bytes > 0) {
        resp["estimated_memory_bytes"] = mem_bytes;
        resp["estimated_memory_gb"] =
            static_cast<double>(mem_bytes) /
            static_cast<double>(1024ULL * 1024ULL * 1024ULL);
      }
      write_json_response(res, 200, resp);
    } catch (const std::exception &err) {
      const std::string msg = err.what();
      const auto line = extract_line_number_from_error(msg);
      write_json_response(
          res, 400,
          {{"valid", false},
           {"ok", false},
           {"error",
            {{"message", msg},
             {"line", line.has_value() ? Json(*line) : Json(nullptr)},
             {"field", nullptr}}}});
    }
  }

  void handle_integrations_snippet(const httplib::Request &req,
                                   httplib::Response &res) const {
    const std::string client = trim_and_lower_ascii(
        req.has_param("client") ? req.get_param_value("client") : "");
    if (client.empty()) {
      write_openai_error(
          res, 400,
          "Query parameter 'client' is required (codex|claude|dsh|opencode|crush)",
          "invalid_request_error", "missing_client");
      return;
    }

    std::string model_id =
        req.has_param("model") ? req.get_param_value("model") : "";
    std::shared_ptr<ModelInstance> target;
    if (!model_id.empty()) {
      target = host_->find_model(model_id);
    }
    if (!target) {
      const auto all = host_->models();
      if (!all.empty()) {
        target = all.front();
        if (model_id.empty()) model_id = target->id;
      }
    }
    if (model_id.empty()) {
      model_id = primary_model_id.empty() ? "default" : primary_model_id;
    }

    std::int32_t max_ctx = config.max_context;
    std::int32_t max_out =
        std::min<std::int32_t>(32768, std::max<std::int32_t>(1, max_ctx / 2));
    ThinkingCapabilities caps;
    if (target) {
      max_ctx = target->max_context;
      max_out = target->max_output_tokens > 0
                    ? std::min(target->max_output_tokens, max_ctx)
                    : std::min<std::int32_t>(
                          32768, std::max<std::int32_t>(1, max_ctx / 2));
      caps = resolve_thinking_capabilities(*target);
    }
    std::string effort =
        req.has_param("effort") ? req.get_param_value("effort") : "";
    if (effort.empty()) {
      effort = !caps.reasoning_effort.default_level.empty()
                   ? caps.reasoning_effort.default_level
                   : "xhigh";
    }

    const int port = bound_port.load(std::memory_order_acquire);
    const std::string req_host = req.get_header_value("Host");
    const std::string base_url =
        !req_host.empty()
            ? ("http://" + req_host)
            : ("http://" +
               (config.host == "0.0.0.0" || config.host == "::"
                    ? std::string("127.0.0.1")
                    : config.host) +
               ":" + std::to_string(port > 0 ? port : config.port));
    const std::string fast_id = effective_fast_model_id(read_fallback_policy());

    std::string target_path;
    std::string format;
    std::string content;
    if (client == "codex") {
      target_path = "~/.codex/config.toml";
      format = "toml";
      const std::int32_t compact_limit =
          static_cast<std::int32_t>(static_cast<double>(max_ctx) * 0.85);
      std::ostringstream oss;
      oss << "model = \"" << model_id << "\"\n"
          << "model_provider = \"miv\"\n"
          << "model_reasoning_effort = \"" << effort << "\"\n"
          << "model_context_window = " << max_ctx << "\n"
          << "model_auto_compact_token_limit = " << compact_limit << "\n\n"
          << "[model_providers.miv]\n"
          << "name = \"MIV Local\"\n"
          << "base_url = \"" << base_url << "/v1\"\n"
          << "wire_api = \"responses\"\n"
          << "env_key = \"MIV_API_KEY\"\n"
          << "stream_idle_timeout_ms = 300000\n";
      content = oss.str();
    } else if (client == "claude" || client == "claude-code") {
      target_path = "~/.claude/settings.json";
      format = "json";
      Json env = {
          {"ANTHROPIC_BASE_URL", base_url},
          {"ANTHROPIC_MODEL", model_id},
          {"CLAUDE_CODE_MAX_CONTEXT_TOKENS", std::to_string(max_ctx)},
          {"CLAUDE_CODE_MAX_OUTPUT_TOKENS", std::to_string(max_out)},
      };
      if (max_ctx >= 100000) {
        env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = std::to_string(
            static_cast<std::int32_t>(static_cast<double>(max_ctx) * 0.90));
      }
      if (!fast_id.empty()) {
        env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = fast_id;
      }
      Json cfg = {
          {"env", std::move(env)},
          {"effortLevel", effort},
      };
      content = cfg.dump(2) + "\n";
    } else if (client == "dsh") {
      target_path = "~/.dsh/profiles/desktop/cordis.patch.yml";
      format = "yaml";
      std::ostringstream oss;
      oss << "- id: llm-pi-ai\n"
          << "  name: \"@deepseek-ai/dsh-llm-pi-ai\"\n"
          << "  config:\n"
          << "    providers:\n"
          << "      miv:\n"
          << "        displayName: MIV\n"
          << "        api: openai-responses\n"
          << "        transport: sse\n"
          << "        baseURL: \"" << base_url << "/v1\"\n"
          << "        apiKeyEnv: MIV_API_KEY\n"
          << "        models:\n"
          << "          - id: \"" << model_id << "\"\n"
          << "            name: \"" << model_id << "\"\n"
          << "            contextWindow: " << max_ctx << "\n"
          << "            maxTokens: " << max_out << "\n";
      if (!caps.reasoning_effort.levels.empty()) {
        oss << "            reasoningEfforts: {";
        for (std::size_t i = 0; i < caps.reasoning_effort.levels.size(); ++i) {
          if (i > 0) {
            oss << ", ";
          }
          const auto &lvl = caps.reasoning_effort.levels[i];
          oss << lvl << ": " << lvl;
        }
        oss << "}\n";
      }
      oss << "            input: [text]\n"
          << "- id: agent-default-model\n"
          << "  name: \"@deepseek-ai/dsh-agent-default-model\"\n"
          << "  config:\n"
          << "    provider: miv\n"
          << "    model: \"" << model_id << "\"\n";
      content = oss.str();
    } else if (client == "opencode") {
      target_path = "~/.config/opencode/opencode.json";
      format = "json";
      Json cfg = {
          {"provider",
           {{"miv",
             {{"npm", "@ai-sdk/openai-compatible"},
              {"options", {{"baseURL", base_url + "/v1"}}},
              {"models",
               {{model_id,
                 {{"name", model_id},
                  {"reasoning", caps.supported},
                  {"tool_call", true},
                  {"limit",
                   {{"context", max_ctx}, {"output", max_out}}}}}}}}}}},
      };
      content = cfg.dump(2) + "\n";
    } else if (client == "crush") {
      target_path = ".crush.json";
      format = "json";
      Json cfg = {
          {"providers",
           {{"miv",
             {{"type", "openai-compat"},
              {"base_url", base_url + "/v1"},
              {"models",
               Json::array({{{"id", model_id},
                             {"name", model_id},
                             {"context_window", max_ctx},
                             {"default_max_tokens", max_out},
                             {"can_reason", caps.supported}}})}}}}},
      };
      content = cfg.dump(2) + "\n";
    } else {
      write_openai_error(
          res, 400,
          "Unsupported client '" + client +
              "' (supported: codex, claude, dsh, opencode, crush)",
          "invalid_request_error", "unsupported_client");
      return;
    }

    write_json_response(res, 200,
                        {{"client", client},
                         {"model", model_id},
                         {"target_path", target_path},
                         {"format", format},
                         {"context_window", max_ctx},
                         {"max_output_tokens", max_out},
                         {"effort", effort},
                         {"content", content}});
  }

  void apply_cors_headers(httplib::Response &res) const {
    if (!config.cors) {
      return;
    }
    res.set_header("Access-Control-Allow-Origin", "*");
    res.set_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
    res.set_header(
        "Access-Control-Allow-Headers",
        "Authorization, Content-Type, Content-Encoding, x-api-key, "
        "anthropic-version, anthropic-beta, anthropic-session-id, "
        "x-claude-code-session-id, session_id, X-Session-Id, "
        "conversation_id, X-Conversation-Id, x-codex-turn-metadata, "
        "x-codex-parent-thread-id, x-openai-subagent, x-codex-guardian, "
        "X-MIV-Admin-Token");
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

  bool authorize_request(const httplib::Request &req, httplib::Response &res,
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
            (req.method == "POST" || req.path == "/v1/models" ||
             req.path == "/v1/v1/models")) {
          return true;
        }
        if (mode != "required" && mode != "inherit" && mode != "inference")
          throw std::invalid_argument("unknown access policy");
        const auto &effective = master.empty() ? config.api_key : master;
        if ((mode == "inherit" && effective.empty() && keys.empty()) ||
            matches(effective)) {
          return true;
        }
        for (const auto &item : keys) {
          if (matches(item.at("key").get<std::string>())) return true;
        }
      } catch (const std::exception &) {
        write_openai_error(res, 503,
                           "Cannot read service authentication settings",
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
      server.set_logger([file = std::string(path)](
                            const httplib::Request &req,
                            const httplib::Response &res) {
        static constexpr std::array<const char *, 5> levels = {
            "ERROR", "WARNING", "INFO", "DEBUG", "TRACE"};
        const bool generation =
            req.path == "/v1/chat/completions" ||
            req.path == "/v1/v1/chat/completions" ||
            req.path == "/v1/completions" ||
            req.path == "/v1/v1/completions" || req.path == "/v1/messages" ||
            req.path == "/messages" || req.path == "/v1/v1/messages" ||
            req.path == "/v1/responses" || req.path == "/responses" ||
            req.path == "/v1/v1/responses";
        const int severity = res.status >= 500 ? 0
                             : res.status >= 400 ? 1
                             : generation ? 2
                             : req.path.starts_with("/v1/") ? 3
                                                            : 4;
        std::ifstream setting(file);
        std::string level;
        setting >> level;
        const auto found = std::find(levels.begin(), levels.end(), level);
        const int threshold =
            found == levels.end() ? 2 : static_cast<int>(found - levels.begin());
        if (severity > threshold) return;
        // Never include authorization, bodies, query strings or caller-supplied paths.
        const char *route = generation ? "generation"
                            : req.path.starts_with("/v1/models") ? "models"
                            : req.path == "/health" ? "health"
                            : req.path == "/metrics" ? "metrics"
                                                     : "web";
        const auto line = std::string("[ninfer-metal-serve] ") +
                          levels[severity] + " HTTP " + route + " " +
                          std::to_string(res.status) + "\n";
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
          if (req.path == "/v1/models/load" ||
              req.path == "/v1/models/unload" ||
              req.path == "/internal/aux/register" ||
              req.path == "/internal/mcp/reload" ||
              req.path == "/v1/config/toml" ||
              req.path == "/v1/config/validate-toml") {
            if (!authorize_admin_request(req, res)) {
              return httplib::Server::HandlerResponse::Handled;
            }
          } else if (req.path.starts_with("/v1/") ||
                     req.path == "/responses" ||
                     req.path.starts_with("/responses/") ||
                     req.path == "/messages" ||
                     req.path.starts_with("/messages/")) {
            if (!authorize_request(req, res)) {
              return httplib::Server::HandlerResponse::Handled;
            }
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
    server.Get("/miv/dashboard.css",
               [](const httplib::Request &, httplib::Response &res) {
                 res.set_content(web::css, "text/css; charset=utf-8");
               });
    server.Get("/miv/dashboard.js",
               [](const httplib::Request &, httplib::Response &res) {
                 res.set_content(web::js, "text/javascript; charset=utf-8");
               });
    server.Get("/miv/logo.svg",
               [](const httplib::Request &, httplib::Response &res) {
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

    server.Post("/internal/aux/register",
                [this](const httplib::Request &req, httplib::Response &res) {
                  handle_internal_aux_register(req, res);
                });
    server.Post("/internal/mcp/reload",
                [this](const httplib::Request &req, httplib::Response &res) {
                  handle_internal_mcp_reload(req, res);
                });

    server.Get("/v1/config/toml",
               [this](const httplib::Request &req, httplib::Response &res) {
                 handle_get_config_toml(req, res);
               });
    server.Post("/v1/config/validate-toml",
                [this](const httplib::Request &req, httplib::Response &res) {
                  handle_validate_config_toml(req, res);
                });
    server.Get("/v1/integrations/snippet",
               [this](const httplib::Request &req, httplib::Response &res) {
                 handle_integrations_snippet(req, res);
               });

    server.Get("/v1/models",
               [this](const httplib::Request &, httplib::Response &res) {
                 handle_list_models(res);
               });
    server.Get("/v1/v1/models",
               [this](const httplib::Request &, httplib::Response &res) {
                 handle_list_models(res);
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
                 handle_get_model(req.matches[1].str(), res);
               });
    server.Get(R"(/v1/v1/models/(.+))",
               [this](const httplib::Request &req, httplib::Response &res) {
                 handle_get_model(req.matches[1].str(), res);
               });

    server.Post("/v1/chat/completions",
                [this](const httplib::Request &req, httplib::Response &res) {
                  handle_chat_completions(req, res);
                });
    server.Post("/v1/v1/chat/completions",
                [this](const httplib::Request &req, httplib::Response &res) {
                  handle_chat_completions(req, res);
                });

    server.Post("/v1/completions",
                [this](const httplib::Request &req, httplib::Response &res) {
                  handle_completions(req, res);
                });
    server.Post("/v1/v1/completions",
                [this](const httplib::Request &req, httplib::Response &res) {
                  handle_completions(req, res);
                });

    server.Post("/v1/messages",
                [this](const httplib::Request &req, httplib::Response &res) {
                  handle_anthropic_messages(req, res);
                });
    server.Post("/messages",
                [this](const httplib::Request &req, httplib::Response &res) {
                  handle_anthropic_messages(req, res);
                });
    server.Post("/v1/v1/messages",
                [this](const httplib::Request &req, httplib::Response &res) {
                  handle_anthropic_messages(req, res);
                });

    server.Post("/v1/messages/count_tokens",
                [this](const httplib::Request &req, httplib::Response &res) {
                  handle_anthropic_count_tokens(req, res);
                });
    server.Post("/messages/count_tokens",
                [this](const httplib::Request &req, httplib::Response &res) {
                  handle_anthropic_count_tokens(req, res);
                });
    server.Post("/v1/v1/messages/count_tokens",
                [this](const httplib::Request &req, httplib::Response &res) {
                  handle_anthropic_count_tokens(req, res);
                });

    // OpenAI Responses API (/v1/responses, /responses, /v1/v1/responses).
    // Register exact & sub-resource routes before generic /{id} regex routes.
    for (const char *prefix : {"/v1/responses", "/responses", "/v1/v1/responses"}) {
      const std::string base(prefix);
      server.Post(base + "/input_tokens",
                  [this](const httplib::Request &req, httplib::Response &res) {
                    responses_handler_->handle_input_tokens(req, res);
                  });
      server.Post(base + R"(/([^/]+)/cancel)",
                  [this](const httplib::Request &req, httplib::Response &res) {
                    responses_handler_->handle_cancel(req, res,
                                                      req.matches[1].str());
                  });
      server.Post(base,
                  [this](const httplib::Request &req, httplib::Response &res) {
                    responses_handler_->handle_create(req, res);
                  });
      server.Get(base + R"(/([^/]+)/input_items)",
                 [this](const httplib::Request &req, httplib::Response &res) {
                   responses_handler_->handle_input_items(
                       req, res, req.matches[1].str());
                 });
      server.Get(base + R"(/([^/]+))",
                 [this](const httplib::Request &req, httplib::Response &res) {
                   responses_handler_->handle_get(req, res,
                                                  req.matches[1].str());
                 });
      server.Delete(base + R"(/([^/]+))",
                    [this](const httplib::Request &req,
                           httplib::Response &res) {
                      responses_handler_->handle_delete(req, res,
                                                        req.matches[1].str());
                    });
    }

    server.Post("/v1/models/load",
                [this](const httplib::Request &req, httplib::Response &res) {
                  handle_load_model(req, res);
                });

    server.Post("/v1/models/unload",
                [this](const httplib::Request &req, httplib::Response &res) {
                  handle_unload_model(req, res);
                });

    server.Post("/v1/cache/clear",
                [this](const httplib::Request &req, httplib::Response &res) {
                  prompt_prep_cache_.clear();
                  bool hibernate = false;
                  if (req.has_param("hibernate")) {
                    const std::string hv =
                        trim_and_lower_ascii(req.get_param_value("hibernate"));
                    hibernate = (hv == "true" || hv == "1" || hv == "yes" ||
                                 hv == "on");
                  } else if (!req.body.empty()) {
                    const Json b = Json::parse(req.body, nullptr, false);
                    if (b.is_object() && b.contains("hibernate") &&
                        b.at("hibernate").is_boolean()) {
                      hibernate = b.at("hibernate").get<bool>();
                    }
                  }
                  const std::uint64_t target_bytes =
                      hibernate ? std::numeric_limits<std::uint64_t>::max()
                                : 0ULL;
                  const auto freed = host_->trim_idle_caches(target_bytes);
                  write_json_response(res, 200,
                                      {{"freed_bytes", freed},
                                       {"hibernate", hibernate}});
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
      (void)to_load_options(mcfg);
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
      agg.engine_stats.packed_mtp_classifier_calls +=
          snap.engine_stats.packed_mtp_classifier_calls;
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
      agg.engine_stats.kv_l1_parked_pages +=
          snap.engine_stats.kv_l1_parked_pages;
      agg.engine_stats.kv_l1_recalled_pages_total +=
          snap.engine_stats.kv_l1_recalled_pages_total;
      agg.engine_stats.kv_evicted_pages_total +=
          snap.engine_stats.kv_evicted_pages_total;
      agg.engine_stats.kvmem_offloaded_bytes +=
          snap.engine_stats.kvmem_offloaded_bytes;
      agg.engine_stats.kvmem_written_bytes_total +=
          snap.engine_stats.kvmem_written_bytes_total;
      agg.engine_stats.kvmem_recalled_pages_total +=
          snap.engine_stats.kvmem_recalled_pages_total;
      agg.engine_stats.kvmem_session_restores_total +=
          snap.engine_stats.kvmem_session_restores_total;
      agg.engine_stats.kv_physical_pool_pages +=
          snap.engine_stats.kv_physical_pool_pages;
      agg.engine_stats.kv_logical_max_pages +=
          snap.engine_stats.kv_logical_max_pages;
      agg.engine_stats.nvme_index_load_ms +=
          snap.engine_stats.nvme_index_load_ms;
      agg.engine_stats.nvme_index_entries +=
          snap.engine_stats.nvme_index_entries;
      agg.engine_stats.mtp_shared_kv_pages +=
          snap.engine_stats.mtp_shared_kv_pages;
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
        << "# HELP ninfer_metal_client_disconnects_total Client disconnects "
           "that cancelled generation.\n"
        << "# TYPE ninfer_metal_client_disconnects_total counter\n"
        << "ninfer_metal_client_disconnects_total{mode=\"stream\"} "
        << client_disconnects_stream.load(std::memory_order_relaxed) << "\n"
        << "ninfer_metal_client_disconnects_total{mode=\"non_stream\"} "
        << client_disconnects_non_stream.load(std::memory_order_relaxed)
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
        << "# HELP ninfer_metal_packed_mtp_classifier_calls_total Packed "
           "forwards containing MTP verification and classifier AR.\n"
        << "# TYPE ninfer_metal_packed_mtp_classifier_calls_total counter\n"
        << "ninfer_metal_packed_mtp_classifier_calls_total "
        << agg.engine_stats.packed_mtp_classifier_calls << "\n"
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
        << "# HELP ninfer_metal_kv_l1_parked_pages Current L1 UMA-parked KV pages across loaded models.\n"
        << "# TYPE ninfer_metal_kv_l1_parked_pages gauge\n"
        << "ninfer_metal_kv_l1_parked_pages "
        << agg.engine_stats.kv_l1_parked_pages << "\n"
        << "# HELP ninfer_metal_kv_l1_recalled_pages_total Total L1 UMA-parked KV pages promoted zero-copy back to L0.\n"
        << "# TYPE ninfer_metal_kv_l1_recalled_pages_total counter\n"
        << "ninfer_metal_kv_l1_recalled_pages_total "
        << agg.engine_stats.kv_l1_recalled_pages_total << "\n"
        << "# HELP ninfer_metal_kv_evicted_pages_total Total KV pages evicted by ActKV-Lite.\n"
        << "# TYPE ninfer_metal_kv_evicted_pages_total counter\n"
        << "ninfer_metal_kv_evicted_pages_total "
        << agg.engine_stats.kv_evicted_pages_total << "\n"
        << "# HELP ninfer_metal_kvmem_offloaded_bytes Current NVMe bytes offloaded by KVMem.\n"
        << "# TYPE ninfer_metal_kvmem_offloaded_bytes gauge\n"
        << "ninfer_metal_kvmem_offloaded_bytes "
        << agg.engine_stats.kvmem_offloaded_bytes << "\n"
        << "# HELP ninfer_metal_kvmem_written_bytes_total Bytes written by KV page and session archives.\n"
        << "# TYPE ninfer_metal_kvmem_written_bytes_total counter\n"
        << "ninfer_metal_kvmem_written_bytes_total "
        << agg.engine_stats.kvmem_written_bytes_total << "\n"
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
        << "# HELP ninfer_metal_nvme_index_load_seconds Wall-clock seconds spent loading NVMe prefix-cache manifest index at boot.\n"
        << "# TYPE ninfer_metal_nvme_index_load_seconds gauge\n"
        << "ninfer_metal_nvme_index_load_seconds "
        << format_prometheus_double(agg.engine_stats.nvme_index_load_ms / 1000.0)
        << "\n"
        << "# HELP ninfer_metal_nvme_index_entries Total persisted NVMe prefix-cache index entries loaded at boot.\n"
        << "# TYPE ninfer_metal_nvme_index_entries gauge\n"
        << "ninfer_metal_nvme_index_entries "
        << agg.engine_stats.nvme_index_entries << "\n"
        << "# HELP ninfer_metal_mtp_shared_kv_pages Total shared lossless MTP KV pool pages allocated across loaded models.\n"
        << "# TYPE ninfer_metal_mtp_shared_kv_pages gauge\n"
        << "ninfer_metal_mtp_shared_kv_pages "
        << agg.engine_stats.mtp_shared_kv_pages << "\n"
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

    oss << "# HELP ninfer_metal_prompt_prep_cache_hits_total "
           "PromptPreparationCache hits by tier.\n"
        << "# TYPE ninfer_metal_prompt_prep_cache_hits_total counter\n"
        << "ninfer_metal_prompt_prep_cache_hits_total{level=\"l1_exact\"} "
        << prompt_prep_cache_.l1_hits() << "\n"
        << "ninfer_metal_prompt_prep_cache_hits_total{level=\"l2_delta\"} "
        << prompt_prep_cache_.l2_hits() << "\n"
        << "ninfer_metal_prompt_prep_cache_hits_total{level=\"l3_turn_splice\"} "
        << prompt_prep_cache_.l3_hits() << "\n"
        << "# HELP ninfer_metal_responses_store_records Current stored "
           "/v1/responses records.\n"
        << "# TYPE ninfer_metal_responses_store_records gauge\n"
        << "ninfer_metal_responses_store_records " << responses_store_.size()
        << "\n";

    double arbiter_wait_s = 0.0;
    std::uint64_t arbiter_grants = 0;
    if (const auto arbiter = host_->gpu_arbiter(); arbiter != nullptr) {
      arbiter_wait_s = arbiter->total_wait_seconds();
      arbiter_grants = arbiter->total_grants();
    }
    oss << "# HELP ninfer_metal_gpu_arbiter_wait_seconds_total Cumulative GPU "
           "execution arbiter wait seconds.\n"
        << "# TYPE ninfer_metal_gpu_arbiter_wait_seconds_total counter\n"
        << "ninfer_metal_gpu_arbiter_wait_seconds_total "
        << format_prometheus_double(arbiter_wait_s) << "\n"
        << "# HELP ninfer_metal_gpu_arbiter_grants_total Total GPU execution "
           "arbiter lease grants.\n"
        << "# TYPE ninfer_metal_gpu_arbiter_grants_total counter\n"
        << "ninfer_metal_gpu_arbiter_grants_total " << arbiter_grants << "\n";

    UmaMemorySnapshot uma_snap{};
    std::uint64_t uma_reclaimed_total = 0;
    std::uint64_t uma_hwm_drains_total = 0;
    if (const auto uma_arb = host_->uma_arbiter(); uma_arb != nullptr) {
      uma_snap = uma_arb->snapshot();
      uma_reclaimed_total = uma_arb->total_reclaimed_bytes();
      uma_hwm_drains_total = uma_arb->high_watermark_drains();
    }
    oss << "# HELP ninfer_metal_uma_budget_bytes System-wide UmaMemoryArbiter budget bytes.\n"
        << "# TYPE ninfer_metal_uma_budget_bytes gauge\n"
        << "ninfer_metal_uma_budget_bytes " << uma_snap.total_budget_bytes << "\n"
        << "# HELP ninfer_metal_uma_pinned_bytes Rigid non-reclaimable UMA bytes tracked by UmaMemoryArbiter.\n"
        << "# TYPE ninfer_metal_uma_pinned_bytes gauge\n"
        << "ninfer_metal_uma_pinned_bytes " << uma_snap.pinned_bytes << "\n"
        << "# HELP ninfer_metal_uma_warm_reclaimable_bytes Elastic warm reclaimable UMA bytes (L1 parked + dynamic prefixes).\n"
        << "# TYPE ninfer_metal_uma_warm_reclaimable_bytes gauge\n"
        << "ninfer_metal_uma_warm_reclaimable_bytes "
        << uma_snap.warm_reclaimable_bytes << "\n"
        << "# HELP ninfer_metal_uma_free_headroom_bytes Free UMA headroom bytes before budget cap.\n"
        << "# TYPE ninfer_metal_uma_free_headroom_bytes gauge\n"
        << "ninfer_metal_uma_free_headroom_bytes "
        << uma_snap.free_headroom_bytes << "\n"
        << "# HELP ninfer_metal_uma_reclaimed_bytes_total Cumulative warm UMA bytes reclaimed by UmaMemoryArbiter.\n"
        << "# TYPE ninfer_metal_uma_reclaimed_bytes_total counter\n"
        << "ninfer_metal_uma_reclaimed_bytes_total " << uma_reclaimed_total << "\n"
        << "# HELP ninfer_metal_uma_high_watermark_drains_total Total async high-watermark UMA drain cycles.\n"
        << "# TYPE ninfer_metal_uma_high_watermark_drains_total counter\n"
        << "ninfer_metal_uma_high_watermark_drains_total " << uma_hwm_drains_total
        << "\n";

    res.status = 200;
    res.set_content(oss.str(), "text/plain; version=0.0.4; charset=utf-8");
  }

  void handle_chat_completions(const httplib::Request &req,
                               httplib::Response &res) {
    OrderedJson body;
    try {
      body = OrderedJson::parse(req.body);
    } catch (const OrderedJson::exception &err) {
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
    const auto resolved = resolve_target_model(body, res, &req);
    const auto &target = resolved.model;
    if (target == nullptr) {
      return;
    }
    host_->touch_model_activity(target->id);
    const bool caller_explicit_thinking = has_explicit_thinking_config(body);
    const bool caller_explicit_max_tokens = has_explicit_max_tokens_config(body);
    const bool omitted_temp_candidate = is_omitted_thinking_temperature_candidate(
        body, target->generation_defaults, target->chat_template.get());
    apply_generation_defaults(body, target->generation_defaults,
                              target->chat_template.get());
    if (!body.contains("messages") || !body.at("messages").is_array() ||
        body.at("messages").empty()) {
      write_openai_error(res, 400, "messages must be a non-empty JSON array",
                         "invalid_request_error", "missing_messages");
      return;
    }

    MediaSanitizeResult media_san;
    try {
      media_san = sanitize_messages_for_text_only_model(
          body.at("messages"), config.unsupported_media_policy);
    } catch (const HttpStructuredError &err) {
      write_openai_error(res, err.status, err.what(), err.type, err.code,
                         err.param);
      return;
    }
    if (media_san.stripped_count > 0) {
      res.set_header("X-MIV-Media-Stripped",
                     std::to_string(media_san.stripped_count));
    }

    if (media_san.has_file_parts) {
      const auto snap = ensure_aux_started_on_demand();
      int aux_status = 0;
      std::string aux_body, aux_ct;
      if (!snap || !snap->endpoint_ready() ||
          !aux_post_json(*snap, "/internal/markitdown/preprocess",
                         OrderedJson{{"messages", body.at("messages")}},
                         aux_status, aux_body, aux_ct, 120)) {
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
      auto converted = OrderedJson::parse(aux_body, nullptr, false);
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
    std::optional<PromptLookupMode> prompt_lookup;
    std::vector<std::string> stop_strings;
    PreparedPromptPlan prompt_plan;
    std::int32_t max_new_tokens = 1;
    std::optional<ThinkingBudget> thinking_budget;
    OutputParserOptions parser_opts;
    StructuredOutputRequest so_req;
    RequestIntentProfile intent;
    std::string supersede_key;

    try {
      stream = parse_stream_flag(body);
      include_usage = parse_include_usage(body);
      const auto samp_res =
          resolve_sampling_spec(body, config.clamp_sampling_params);
      sampling = samp_res.spec;
      if (samp_res.clamped_top_k.has_value()) {
        res.set_header("X-MIV-Clamped-Top-K",
                       std::to_string(*samp_res.clamped_top_k));
      }
      prompt_lookup = parse_optional_prompt_lookup(body);
      stop_strings = parse_stop_strings(body);
      so_req = parse_structured_output_request(
          body, config.strict_json_schema_policy, /*is_anthropic=*/false);
      if (so_req.best_effort_json) {
        res.set_header("X-MIV-Structured-Output-Mode",
                       "best_effort_unconstrained");
      }

      bool tools_enabled = true;
      std::string forced_tool_name;
      if (const auto tc_it = body.find("tool_choice");
          tc_it != body.end() && !tc_it->is_null()) {
        if (tc_it->is_string() && *tc_it == "none") {
          tools_enabled = false;
        } else if (tc_it->is_object() && tc_it->contains("function") &&
                   tc_it->at("function").is_object()) {
          forced_tool_name = tc_it->at("function").value("name", "");
        }
      }
      OrderedJson tools;
      if (body.contains("tools") && !body.at("tools").is_null()) {
        if (!body.at("tools").is_array()) {
          throw std::invalid_argument("tools must be an array");
        }
        if (!forced_tool_name.empty()) {
          OrderedJson filtered = OrderedJson::array();
          for (const auto &t : body.at("tools")) {
            if (t.is_object() && t.contains("function") &&
                t.at("function").is_object() &&
                t.at("function").value("name", "") == forced_tool_name) {
              filtered.push_back(t);
            }
          }
          tools = filtered.empty() ? body.at("tools") : std::move(filtered);
        } else {
          tools = body.at("tools");
        }
      }
      if (tools_enabled && forced_tool_name.empty()) {
        merge_cached_mcp_tools_openai(tools);
      }

      OrderedJson extra_kwargs = OrderedJson::object();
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
      const ThinkingCapabilities chat_thinking_caps =
          resolve_thinking_capabilities(*target);
      std::optional<std::int32_t> synthesized_budget;
      std::string effective_effort;
      normalize_thinking_and_effort_kwargs(
          chat_thinking_caps, extra_kwargs, target->thinking_effort_budgets,
          &synthesized_budget, &effective_effort);
      if (!tools_enabled) {
        tools = OrderedJson();
        extra_kwargs.erase("tools");
      }

      if (is_request_disconnected(req)) {
        (stream ? client_disconnects_stream : client_disconnects_non_stream)
            .fetch_add(1, std::memory_order_relaxed);
        log_client_disconnect("/v1/chat/completions",
                              stream ? "stream" : "non_stream", "pre_render");
        res.status = 499;
        return;
      }

      OrderedJson normalized_msgs =
          normalize_system_messages_for_template(body.at("messages"));
      append_best_effort_json_hint(normalized_msgs, so_req.best_effort_json,
                                   so_req.schema_hint);

      const bool tools_empty = !tools.is_array() || tools.empty();
      intent = classify_request_intent_prerender(
          caller_explicit_thinking, so_req.best_effort_json, stream,
          tools_empty, normalized_msgs);
      if (intent.suppress_thinking) {
        apply_intent_thinking_suppression(intent, chat_thinking_caps,
                                          extra_kwargs);
        synthesized_budget.reset();
        effective_effort.clear();
        body.erase("thinking_budget");
      }

      const ClientSessionIdentity sid_info =
          extract_session_identity(req, body, normalized_msgs, intent.kind);
      prompt_plan = prompt_prep_cache_.prepare_chat_prompt(
          target->id, *target->chat_template, *target->tokenizer,
          normalized_msgs, tools, extra_kwargs, {}, /*tools_pinned=*/false,
          /*system_pinned=*/false, sid_info.explicit_session_id,
          [&req]() { return is_request_disconnected(req); }, intent.kind);
      if (!prompt_plan.prompt_tokens || prompt_plan.prompt_tokens->empty()) {
        throw std::invalid_argument("rendered prompt produced zero tokens");
      }

      const auto max_tok_res = resolve_max_new_tokens(
          body, prompt_plan.prompt_tokens->size(), target->max_context, 2048,
          config.clamp_max_tokens);
      max_new_tokens = max_tok_res.max_new_tokens;
      if (max_tok_res.clamped) {
        res.set_header("X-MIV-Clamped-Max-Tokens",
                       std::to_string(max_new_tokens));
      }
      thinking_budget = finalize_chat_intent_and_thinking_budget(
          intent, caller_explicit_thinking, caller_explicit_max_tokens, req,
          body, normalized_msgs, tools, *target, chat_thinking_caps,
          effective_effort, synthesized_budget, max_new_tokens,
          max_tok_res.clamped, sampling.explicit_seed, prompt_plan);
      supersede_key = build_turn_supersede_key(
          sid_info.explicit_thread_id, intent, sid_info.background_auxiliary,
          caller_explicit_max_tokens, max_new_tokens);
      const bool caller_explicit_top_k =
          body.contains("top_k") && !body.at("top_k").is_null();
      const bool has_tools_or_structured =
          (tools_enabled && !tools_empty) || so_req.best_effort_json;
      apply_routed_temperature_if_omitted(
          sampling, omitted_temp_candidate, target->generation_defaults, intent,
          has_tools_or_structured, prompt_plan.prompt_opens_think,
          thinking_budget, caller_explicit_top_k);
      if (sampling.temperature > 0.0F && !sampling.explicit_seed &&
          sampling.seed == 0ULL) {
        sampling.seed = generate_nonzero_sampling_seed();
        sampling.auto_generated_seed = true;
      }

      parser_opts.enable_thinking_split = true;
      parser_opts.initial_in_thinking = prompt_plan.prompt_opens_think;
      parser_opts.enable_tool_parsing = tools_enabled;
      parser_opts.eager_tool_streaming = true;
      parser_opts.stop_strings = std::move(stop_strings);
      parser_opts.tool_param_types = extract_tool_param_types(tools);
    } catch (const RequestCancelledException &) {
      (stream ? client_disconnects_stream : client_disconnects_non_stream)
          .fetch_add(1, std::memory_order_relaxed);
      log_client_disconnect("/v1/chat/completions",
                            stream ? "stream" : "non_stream", "tokenize");
      res.status = 499;
      return;
    } catch (const ContextLengthExceededError &err) {
      write_openai_error(res, 400, err.what(), "invalid_request_error",
                         "context_length_exceeded", err.param);
      return;
    } catch (const HttpStructuredError &err) {
      write_openai_error(res, err.status, err.what(), err.type, err.code,
                         err.param);
      return;
    } catch (const std::exception &err) {
      write_openai_error(res, 400, err.what(), "invalid_request_error");
      return;
    }

    const std::uint64_t seq =
        next_completion_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string completion_id = "chatcmpl-" + std::to_string(seq);
    const std::int64_t created = unix_timestamp_now();
    const std::size_t prompt_token_count = prompt_plan.prompt_tokens->size();
    parser_opts.tool_call_id_prefix = "call_" + std::to_string(seq) + "_";

    SubmitRequest submit_req;
    submit_req.prompt_tokens = *prompt_plan.prompt_tokens;
    submit_req.max_new_tokens = max_new_tokens;
    submit_req.sampling = sampling;
    submit_req.thinking_budget = std::move(thinking_budget);
    submit_req.emit_started_event = true;
    submit_req.priority = resolved.priority;
    submit_req.stream_role = to_session_stream_role(intent.kind);
    submit_req.session_id = prompt_plan.session_id;
    submit_req.session_id_hash = prompt_plan.session_id_hash;
    submit_req.checkpoint_targets = prompt_plan.checkpoint_targets;
    submit_req.prompt_lookup = prompt_lookup;

    if (is_request_disconnected(req)) {
      (stream ? client_disconnects_stream : client_disconnects_non_stream)
          .fetch_add(1, std::memory_order_relaxed);
      log_client_disconnect("/v1/chat/completions",
                            stream ? "stream" : "non_stream", "pre_submit");
      res.status = 499;
      return;
    }

    std::shared_ptr<RequestStream> req_stream;
    try {
      req_stream = std::make_shared<RequestStream>(
          target->router->submit(std::move(submit_req),
                                 std::move(supersede_key)));
    } catch (const std::invalid_argument &err) {
      write_openai_error(res, 400, err.what(), "invalid_request_error");
      return;
    } catch (const std::exception &err) {
      if (is_queue_overload_error(err.what())) {
        res.set_header("Retry-After", "1");
        write_openai_error(res, 429, err.what(), "rate_limit_error",
                           "server_overloaded");
      } else {
        write_openai_error(res, 503, err.what(), "server_error", "overloaded");
      }
      return;
    }

    const auto start_tp = std::chrono::steady_clock::now();

    if (!stream) {
      OutputParser parser(std::move(parser_opts));
      std::string reasoning_acc;
      std::string content_acc;
      std::vector<ParsedToolCall> tool_calls_acc;
      std::vector<std::int32_t> emitted_tokens;
      std::size_t completion_tokens = 0;

      const auto run = execute_non_stream_with_disconnect_guard(
          req, res, req_stream, "/v1/chat/completions",
          [&](std::int32_t tok) -> bool {
            ++completion_tokens;
            emitted_tokens.push_back(tok);
            const auto bytes = safe_decode_token_bytes(*target->tokenizer, tok);
            if (bytes.empty()) {
              return false;
            }
            auto delta = parser.feed_bytes(bytes);
            reasoning_acc.append(delta.reasoning);
            content_acc.append(delta.content);
            for (auto &tc : delta.tool_calls) {
              tool_calls_acc.push_back(std::move(tc));
            }
            return delta.stopped_by_string;
          });

      if (run.status == NonStreamRunStatus::Disconnected) {
        return;
      }
      if (run.status == NonStreamRunStatus::Failed) {
        write_openai_error(res, 500, run.error_msg, "server_error");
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

      const std::string finish_reason = resolve_finish_reason(
          run.backend_finish_reason, parser.stopped_by_string(),
          tool_calls_acc.size());
      if (!parser.stopped_by_string() && finish_reason != "length" &&
          !so_req.best_effort_json) {
        maybe_record_l3_assistant_turn(
            prompt_prep_cache_, target->id, *target->tokenizer, prompt_plan,
            emitted_tokens, reasoning_acc, content_acc, tool_calls_acc);
      }
      if (so_req.best_effort_json && !content_acc.empty()) {
        strip_outer_json_markdown_fence(content_acc);
      }

      const auto end_tp = std::chrono::steady_clock::now();
      const double prompt_ms =
          run.saw_first_token
              ? std::chrono::duration<double, std::milli>(run.first_token_tp -
                                                          start_tp)
                    .count()
              : std::chrono::duration<double, std::milli>(end_tp - start_tp)
                    .count();
      const double predicted_ms =
          run.saw_first_token
              ? std::chrono::duration<double, std::milli>(end_tp -
                                                          run.first_token_tp)
                    .count()
              : 0.0;
      const double predicted_tps =
          predicted_ms > 0.0
              ? (static_cast<double>(completion_tokens) * 1000.0 / predicted_ms)
              : 0.0;

      const auto &effective_stats =
          run.final_stats.has_value() ? run.final_stats : run.started_stats;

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
          {"usage", completion_usage(prompt_token_count, completion_tokens,
                                     effective_stats)},
          {"timings",
           {
               {"prompt_ms", prompt_ms},
               {"predicted_ms", predicted_ms},
               {"predicted_per_second", predicted_tps},
           }},
      };
      if (effective_stats.has_value() && effective_stats->slot_id >= 0) {
        res.set_header("X-MIV-Slot-Id",
                       std::to_string(effective_stats->slot_id));
      }
      write_json_response(res, 200, response);
      return;
    }

    // Streaming SSE response.
    auto tokenizer = target->tokenizer;
    const std::string model_name = target->id;
    const bool best_effort_json = so_req.best_effort_json;

    execute_stream_with_disconnect_guard(
        req, res, std::move(req_stream), "/v1/chat/completions",
        [this, tokenizer = std::move(tokenizer),
         parser_opts = std::move(parser_opts),
         prompt_plan = std::move(prompt_plan), completion_id, created,
         model_name, prompt_token_count, include_usage, best_effort_json,
         keepalive_mode = config.sse_keepalive_mode](
            httplib::DataSink &sink, StreamGuardContext &guard) mutable {
          OutputParser parser(parser_opts);
          std::size_t completion_tokens = 0;
          std::string backend_finish_reason;
          std::optional<RequestStats> started_stats;
          std::optional<RequestStats> final_stats;
          std::string error_msg;
          bool failed = false;
          std::vector<std::int32_t> emitted_tokens;
          std::string reasoning_acc;
          std::string content_acc;
          std::vector<ParsedToolCall> tool_calls_acc;

          const auto emit_delta = [&](const OutputDelta &delta) -> bool {
            if (!delta.reasoning.empty()) {
              reasoning_acc.append(delta.reasoning);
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
              content_acc.append(delta.content);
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
            for (const auto &st : delta.tool_starts) {
              Json chunk = {
                  {"id", completion_id},
                  {"object", "chat.completion.chunk"},
                  {"created", created},
                  {"model", model_name},
                  {"choices",
                   Json::array({{
                       {"index", 0},
                       {"delta",
                        {{"tool_calls",
                          Json::array({{
                              {"index", st.index},
                              {"id", st.id},
                              {"type", "function"},
                              {"function",
                               {{"name", st.name}, {"arguments", ""}}},
                          }})}}},
                       {"finish_reason", nullptr},
                   }})},
              };
              if (!send_sse_json(sink, chunk)) {
                return false;
              }
            }
            for (const auto &ad : delta.tool_arg_deltas) {
              if (ad.partial_json.empty()) {
                continue;
              }
              Json chunk = {
                  {"id", completion_id},
                  {"object", "chat.completion.chunk"},
                  {"created", created},
                  {"model", model_name},
                  {"choices",
                   Json::array({{
                       {"index", 0},
                       {"delta",
                        {{"tool_calls",
                          Json::array({{
                              {"index", ad.index},
                              {"function", {{"arguments", ad.partial_json}}},
                          }})}}},
                       {"finish_reason", nullptr},
                   }})},
              };
              if (!send_sse_json(sink, chunk)) {
                return false;
              }
            }
            for (const auto &tc : delta.tool_calls) {
              tool_calls_acc.push_back(tc);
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
              guard.mark_disconnected("init");
              return;
            }
          }

          auto last_emit = std::chrono::steady_clock::now();
          TokenEvent ev;
          while (true) {
            const auto poll_interval = completion_tokens == 0
                                           ? std::chrono::milliseconds(50)
                                           : kDisconnectPollInterval;
            const auto poll =
                guard.req_stream->next_event_for(poll_interval, ev);
            if (guard.is_disconnected(sink)) {
              guard.mark_disconnected("poll");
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
                  guard.mark_disconnected("keepalive");
                  break;
                }
                last_emit = now;
              }
              continue;
            }
            last_emit = std::chrono::steady_clock::now();
            if (ev.kind == EventKind::started) {
              if (ev.request_stats.has_value()) {
                started_stats = std::move(ev.request_stats);
              }
              continue;
            }
            if (ev.kind == EventKind::tokens) {
              if (parser.stopped_by_string()) {
                continue;
              }
              for (const std::int32_t tok : ev.tokens) {
                ++completion_tokens;
                emitted_tokens.push_back(tok);
                if ((completion_tokens & 7U) == 0U &&
                    guard.is_disconnected(sink)) {
                  guard.mark_disconnected("decode");
                  break;
                }
                const auto bytes = safe_decode_token_bytes(*tokenizer, tok);
                if (bytes.empty()) {
                  continue;
                }
                auto delta = parser.feed_bytes(bytes);
                if (!delta.empty() && !emit_delta(delta)) {
                  guard.mark_disconnected("write");
                  break;
                }
                if (delta.stopped_by_string) {
                  guard.soft_stop();
                  break;
                }
              }
              if (guard.client_disconnected) {
                break;
              }
            } else {
              backend_finish_reason = ev.finish_reason;
              if (ev.request_stats.has_value()) {
                final_stats = std::move(ev.request_stats);
              }
              if (ev.kind == EventKind::finished) {
                guard.mark_graceful_stop();
              } else if (ev.kind == EventKind::aborted &&
                         !parser.stopped_by_string()) {
                guard.mark_graceful_stop();
                backend_finish_reason = "aborted";
              } else if (ev.kind == EventKind::failed) {
                failed = true;
                error_msg = ev.error.empty() ? "engine generation failed"
                                             : ev.error;
              }
              break;
            }
          }

          if (!guard.client_disconnected && failed) {
            (void)send_sse_json(
                sink, make_openai_error_json(error_msg, "server_error"));
          } else if (!guard.client_disconnected &&
                     backend_finish_reason != "aborted") {
            auto tail = parser.finish();
            if (!tail.empty()) {
              (void)emit_delta(tail);
            }
            const std::string finish_reason = resolve_finish_reason(
                backend_finish_reason, parser.stopped_by_string(),
                parser.tool_call_count());
            if (!parser.stopped_by_string() && finish_reason != "length" &&
                !best_effort_json) {
              maybe_record_l3_assistant_turn(
                  prompt_prep_cache_, model_name, *tokenizer, prompt_plan,
                  emitted_tokens, reasoning_acc, content_acc, tool_calls_acc);
            }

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
              const auto &eff_stats =
                  final_stats.has_value() ? final_stats : started_stats;
              Json usage_chunk = {
                  {"id", completion_id},
                  {"object", "chat.completion.chunk"},
                  {"created", created},
                  {"model", model_name},
                  {"choices", Json::array()},
                  {"usage", completion_usage(prompt_token_count,
                                             completion_tokens, eff_stats)},
              };
              (void)send_sse_json(sink, usage_chunk);
            }
            (void)send_sse_done(sink);
          }
        });
  }

  void handle_completions(const httplib::Request &req, httplib::Response &res) {
    OrderedJson body;
    try {
      body = OrderedJson::parse(req.body);
    } catch (const OrderedJson::exception &err) {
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
    const auto resolved = resolve_target_model(body, res, &req);
    const auto &target = resolved.model;
    if (target == nullptr) {
      return;
    }
    host_->touch_model_activity(target->id);
    apply_generation_defaults(body, target->generation_defaults,
                              target->chat_template.get());
    if (!body.contains("prompt") || body.at("prompt").is_null()) {
      write_openai_error(res, 400, "prompt is required",
                         "invalid_request_error", "missing_prompt");
      return;
    }

    bool stream = false;
    bool include_usage = false;
    bool echo = false;
    SamplingSpec sampling;
    std::optional<PromptLookupMode> prompt_lookup;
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
      const auto samp_res =
          resolve_sampling_spec(body, config.clamp_sampling_params);
      sampling = samp_res.spec;
      if (samp_res.clamped_top_k.has_value()) {
        res.set_header("X-MIV-Clamped-Top-K",
                       std::to_string(*samp_res.clamped_top_k));
      }
      prompt_lookup = parse_optional_prompt_lookup(body);
      stop_strings = parse_stop_strings(body);

      if (is_request_disconnected(req)) {
        (stream ? client_disconnects_stream : client_disconnects_non_stream)
            .fetch_add(1, std::memory_order_relaxed);
        log_client_disconnect("/v1/completions",
                              stream ? "stream" : "non_stream", "pre_render");
        res.status = 499;
        return;
      }

      EncodeOptions enc_opts;
      enc_opts.is_cancelled = [&req]() { return is_request_disconnected(req); };

      const auto &prompt_val = body.at("prompt");
      if (prompt_val.is_string()) {
        prompt_text = prompt_val.get<std::string>();
        const auto encoded = target->tokenizer->encode(prompt_text, enc_opts);
        prompt_tokens.assign(encoded.begin(), encoded.end());
      } else if (prompt_val.is_array() && !prompt_val.empty()) {
        if (prompt_val[0].is_string()) {
          if (prompt_val.size() != 1) {
            throw std::invalid_argument(
                "only a single string prompt is supported");
          }
          prompt_text = prompt_val[0].get<std::string>();
          const auto encoded = target->tokenizer->encode(prompt_text, enc_opts);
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

      const auto max_tok_res = resolve_max_new_tokens(
          body, prompt_tokens.size(), target->max_context, 256,
          config.clamp_max_tokens);
      max_new_tokens = max_tok_res.max_new_tokens;
      if (max_tok_res.clamped) {
        res.set_header("X-MIV-Clamped-Max-Tokens",
                       std::to_string(max_new_tokens));
      }
      thinking_budget =
          parse_thinking_budget(body, *target->tokenizer, prompt_tokens);
      if (max_tok_res.clamped && thinking_budget.has_value() &&
          thinking_budget->budget >= max_tok_res.remaining_context) {
        thinking_budget->budget =
            std::max<std::int32_t>(0, max_tok_res.remaining_context - 256);
      }
    } catch (const RequestCancelledException &) {
      (stream ? client_disconnects_stream : client_disconnects_non_stream)
          .fetch_add(1, std::memory_order_relaxed);
      log_client_disconnect("/v1/completions",
                            stream ? "stream" : "non_stream", "tokenize");
      res.status = 499;
      return;
    } catch (const ContextLengthExceededError &err) {
      write_openai_error(res, 400, err.what(), "invalid_request_error",
                         "context_length_exceeded", err.param);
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
    submit_req.emit_started_event = true;
    submit_req.priority = resolved.priority;
    submit_req.prompt_lookup = prompt_lookup;

    if (is_request_disconnected(req)) {
      (stream ? client_disconnects_stream : client_disconnects_non_stream)
          .fetch_add(1, std::memory_order_relaxed);
      log_client_disconnect("/v1/completions",
                            stream ? "stream" : "non_stream", "pre_submit");
      res.status = 499;
      return;
    }

    std::shared_ptr<RequestStream> req_stream;
    try {
      req_stream = std::make_shared<RequestStream>(
          target->router->submit(std::move(submit_req)));
    } catch (const std::invalid_argument &err) {
      write_openai_error(res, 400, err.what(), "invalid_request_error");
      return;
    } catch (const std::exception &err) {
      if (is_queue_overload_error(err.what())) {
        res.set_header("Retry-After", "1");
        write_openai_error(res, 429, err.what(), "rate_limit_error",
                           "server_overloaded");
      } else {
        write_openai_error(res, 503, err.what(), "server_error", "overloaded");
      }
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

      const auto run = execute_non_stream_with_disconnect_guard(
          req, res, req_stream, "/v1/completions",
          [&](std::int32_t tok) -> bool {
            ++completion_tokens;
            const auto bytes = safe_decode_token_bytes(*target->tokenizer, tok);
            if (bytes.empty()) {
              return false;
            }
            auto delta = parser.feed_bytes(bytes);
            text_acc.append(delta.content);
            return delta.stopped_by_string;
          });

      if (run.status == NonStreamRunStatus::Disconnected) {
        return;
      }
      if (run.status == NonStreamRunStatus::Failed) {
        write_openai_error(res, 500, run.error_msg, "server_error");
        return;
      }

      text_acc.append(parser.finish().content);
      const std::string finish_reason = resolve_finish_reason(
          run.backend_finish_reason, parser.stopped_by_string(), 0);
      const auto &eff_stats =
          run.final_stats.has_value() ? run.final_stats : run.started_stats;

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
          {"usage",
           completion_usage(prompt_token_count, completion_tokens, eff_stats)},
      };
      if (eff_stats.has_value() && eff_stats->slot_id >= 0) {
        res.set_header("X-MIV-Slot-Id", std::to_string(eff_stats->slot_id));
      }
      write_json_response(res, 200, response);
      return;
    }

    auto tokenizer = target->tokenizer;
    const std::string model_name = target->id;

    execute_stream_with_disconnect_guard(
        req, res, std::move(req_stream), "/v1/completions",
        [tokenizer = std::move(tokenizer), parser_opts = std::move(parser_opts),
         completion_id, created, model_name, prompt_token_count, include_usage,
         echo, prompt_text, keepalive_mode = config.sse_keepalive_mode](
            httplib::DataSink &sink, StreamGuardContext &guard) mutable {
          OutputParser parser(parser_opts);
          std::size_t completion_tokens = 0;
          std::string backend_finish_reason;
          std::optional<RequestStats> started_stats;
          std::optional<RequestStats> final_stats;
          std::string error_msg;
          bool failed = false;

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
            guard.mark_disconnected("echo");
            return;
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
            guard.mark_disconnected("init");
            return;
          }

          auto last_emit = std::chrono::steady_clock::now();
          TokenEvent ev;
          while (true) {
            const auto poll_interval = completion_tokens == 0
                                           ? std::chrono::milliseconds(50)
                                           : kDisconnectPollInterval;
            const auto poll =
                guard.req_stream->next_event_for(poll_interval, ev);
            if (guard.is_disconnected(sink)) {
              guard.mark_disconnected("poll");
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
                  guard.mark_disconnected("keepalive");
                  break;
                }
                last_emit = now;
              }
              continue;
            }
            last_emit = std::chrono::steady_clock::now();
            if (ev.kind == EventKind::started) {
              if (ev.request_stats.has_value()) {
                started_stats = std::move(ev.request_stats);
              }
              continue;
            }
            if (ev.kind == EventKind::tokens) {
              if (parser.stopped_by_string()) {
                continue;
              }
              for (const std::int32_t tok : ev.tokens) {
                ++completion_tokens;
                if ((completion_tokens & 7U) == 0U &&
                    guard.is_disconnected(sink)) {
                  guard.mark_disconnected("decode");
                  break;
                }
                const auto bytes = safe_decode_token_bytes(*tokenizer, tok);
                if (bytes.empty()) {
                  continue;
                }
                auto delta = parser.feed_bytes(bytes);
                if (!emit_text(delta.content)) {
                  guard.mark_disconnected("write");
                  break;
                }
                if (delta.stopped_by_string) {
                  guard.soft_stop();
                  break;
                }
              }
              if (guard.client_disconnected) {
                break;
              }
            } else {
              backend_finish_reason = ev.finish_reason;
              if (ev.request_stats.has_value()) {
                final_stats = std::move(ev.request_stats);
              }
              if (ev.kind == EventKind::finished) {
                guard.mark_graceful_stop();
              } else if (ev.kind == EventKind::aborted &&
                         !parser.stopped_by_string()) {
                guard.mark_graceful_stop();
                backend_finish_reason = "aborted";
              } else if (ev.kind == EventKind::failed) {
                failed = true;
                error_msg = ev.error.empty() ? "engine generation failed"
                                             : ev.error;
              }
              break;
            }
          }

          if (!guard.client_disconnected && failed) {
            (void)send_sse_json(
                sink, make_openai_error_json(error_msg, "server_error"));
          } else if (!guard.client_disconnected &&
                     backend_finish_reason != "aborted") {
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
              const auto &eff_stats =
                  final_stats.has_value() ? final_stats : started_stats;
              Json usage_chunk = {
                  {"id", completion_id},
                  {"object", "text_completion"},
                  {"created", created},
                  {"model", model_name},
                  {"choices", Json::array()},
                  {"usage", completion_usage(prompt_token_count,
                                             completion_tokens, eff_stats)},
              };
              (void)send_sse_json(sink, usage_chunk);
            }
            (void)send_sse_done(sink);
          }
        });
  }

  struct AnthropicPreparedPlan {
    bool stream = false;
    bool caller_explicit_thinking = false;
    bool caller_explicit_max_tokens = false;
    bool omitted_temp_candidate = false;
    bool tools_enabled = true;
    bool tools_pinned = false;
    StructuredOutputRequest so_req;
    AnthropicConvertedMessages converted;
    OrderedJson tools;
    ThinkingCapabilities thinking_caps;
    OrderedJson extra_kwargs;
    std::optional<std::int32_t> synthesized_budget;
    std::string effective_effort;
    RequestIntentProfile intent;
    ClientSessionIdentity session_identity;
    PreparedPromptPlan prompt_plan;
    bool disconnected_pre_render = false;
  };

  // Single shared Anthropic prompt preparation path used by BOTH
  // /v1/messages/count_tokens and /v1/messages to guarantee 100% token parity.
  AnthropicPreparedPlan prepare_anthropic_messages_plan(
      const httplib::Request &req, httplib::Response &res, OrderedJson &body,
      const ModelInstance &target, const char *endpoint_path) {
    AnthropicPreparedPlan out;
    out.caller_explicit_thinking = has_explicit_thinking_config(body);
    out.caller_explicit_max_tokens = has_explicit_max_tokens_config(body);
    out.omitted_temp_candidate = is_omitted_thinking_temperature_candidate(
        body, target.generation_defaults, target.chat_template.get());
    apply_generation_defaults(body, target.generation_defaults,
                              target.chat_template.get());
    out.stream = parse_stream_flag(body);
    if (body.contains("messages")) {
      const auto media_san = sanitize_messages_for_text_only_model(
          body.at("messages"), config.unsupported_media_policy);
      if (media_san.stripped_count > 0) {
        res.set_header("X-MIV-Media-Stripped",
                       std::to_string(media_san.stripped_count));
      }
    }
    out.so_req = parse_structured_output_request(
        body, config.strict_json_schema_policy, /*is_anthropic=*/true);
    if (out.so_req.best_effort_json) {
      res.set_header("X-MIV-Structured-Output-Mode",
                     "best_effort_unconstrained");
    }

    if (is_request_disconnected(req)) {
      (out.stream ? client_disconnects_stream : client_disconnects_non_stream)
          .fetch_add(1, std::memory_order_relaxed);
      log_client_disconnect(endpoint_path,
                            out.stream ? "stream" : "non_stream", "pre_render");
      res.status = 499;
      out.disconnected_pre_render = true;
      return out;
    }

    out.converted = convert_anthropic_messages_to_openai(body);
    append_best_effort_json_hint(out.converted.messages,
                                 out.so_req.best_effort_json,
                                 out.so_req.schema_hint);

    std::string forced_tool_name;
    if (body.contains("tool_choice") && body.at("tool_choice").is_object()) {
      const std::string tct = body.at("tool_choice").value("type", "");
      if (tct == "none") {
        out.tools_enabled = false;
      } else if (tct == "tool") {
        forced_tool_name = body.at("tool_choice").value("name", "");
      }
    }
    out.tools = out.tools_enabled
                    ? convert_anthropic_tools_to_openai(body, out.tools_pinned,
                                                        forced_tool_name)
                    : OrderedJson();
    if (out.tools_enabled && forced_tool_name.empty()) {
      merge_cached_mcp_tools_openai(out.tools);
    }

    out.thinking_caps = resolve_thinking_capabilities(target);
    out.extra_kwargs = extract_anthropic_thinking_kwargs(
        body, out.thinking_caps, target.thinking_effort_budgets,
        /*apply_budget=*/true, &out.synthesized_budget, &out.effective_effort);

    const bool tools_empty = !out.tools.is_array() || out.tools.empty();
    out.intent = classify_request_intent_prerender(
        out.caller_explicit_thinking, out.so_req.best_effort_json, out.stream,
        tools_empty, out.converted.messages);
    if (out.intent.suppress_thinking) {
      apply_intent_thinking_suppression(out.intent, out.thinking_caps,
                                        out.extra_kwargs);
      out.synthesized_budget.reset();
      out.effective_effort.clear();
      body.erase("thinking_budget");
    }

    out.session_identity = extract_session_identity(
        req, body, out.converted.messages, out.intent.kind);
    out.prompt_plan = prompt_prep_cache_.prepare_chat_prompt(
        target.id, *target.chat_template, *target.tokenizer,
        out.converted.messages, out.tools, out.extra_kwargs,
        out.converted.cache_control_msg_indices, out.tools_pinned,
        out.converted.system_pinned, out.session_identity.explicit_session_id,
        [&req]() { return is_request_disconnected(req); }, out.intent.kind);
    return out;
  }

  void handle_anthropic_count_tokens(const httplib::Request &req,
                                     httplib::Response &res) {
    OrderedJson body;
    try {
      body = OrderedJson::parse(req.body);
    } catch (const OrderedJson::exception &err) {
      write_anthropic_error(res, 400, "invalid_request_error",
                            std::string("Invalid JSON body: ") + err.what());
      return;
    }
    if (!body.is_object()) {
      write_anthropic_error(res, 400, "invalid_request_error",
                            "Request body must be a JSON object");
      return;
    }
    const auto resolved = resolve_target_model(body, res, &req);
    const auto &target = resolved.model;
    if (target == nullptr) return;
    bool stream_flag = false;
    try {
      const auto prepared = prepare_anthropic_messages_plan(
          req, res, body, *target, "/v1/messages/count_tokens");
      stream_flag = prepared.stream;
      if (prepared.disconnected_pre_render) {
        return;
      }
      const std::size_t input_tokens =
          prepared.prompt_plan.prompt_tokens
              ? prepared.prompt_plan.prompt_tokens->size()
              : 0U;
      write_json_response(res, 200, {{"input_tokens", input_tokens}});
    } catch (const RequestCancelledException &) {
      (stream_flag ? client_disconnects_stream : client_disconnects_non_stream)
          .fetch_add(1, std::memory_order_relaxed);
      log_client_disconnect("/v1/messages/count_tokens",
                            stream_flag ? "stream" : "non_stream", "tokenize");
      res.status = 499;
    } catch (const HttpStructuredError &err) {
      write_anthropic_error(res, err.status, err.type, err.what(), err.code,
                            err.param);
    } catch (const std::exception &err) {
      write_anthropic_error(res, 400, "invalid_request_error", err.what());
    }
  }

  void handle_anthropic_messages(const httplib::Request &req,
                                 httplib::Response &res) {
    static const bool trace_requests = [] {
      const char *value = std::getenv("OMLX_M5_TRACE_REQUESTS");
      return value != nullptr && std::string_view(value) == "1";
    }();
    using Clock = std::chrono::steady_clock;
    const auto request_begin = trace_requests ? Clock::now() : Clock::time_point{};
    OrderedJson body;
    try {
      body = OrderedJson::parse(req.body);
    } catch (const OrderedJson::exception &err) {
      write_anthropic_error(res, 400, "invalid_request_error",
                            std::string("Invalid JSON body: ") + err.what());
      return;
    }
    if (!body.is_object()) {
      write_anthropic_error(res, 400, "invalid_request_error",
                            "Request body must be a JSON object");
      return;
    }
    // Zero messages scan unless tools explicitly declares web_search*.
    if (has_anthropic_web_search_tool(body) &&
        is_anthropic_web_search_request(body)) {
      const auto snap = ensure_aux_started_on_demand();
      int aux_status = 0;
      std::string aux_body, aux_ct;
      if (snap && snap->endpoint_ready() &&
          aux_post_json(*snap, "/internal/anthropic/web_search", body,
                        aux_status, aux_body, aux_ct, 60) &&
          aux_status == 200) {
        res.status = 200;
        res.set_content(aux_body, aux_ct);
        return;
      }
    }

    const auto resolved = resolve_target_model(body, res, &req);
    const auto &target = resolved.model;
    if (target == nullptr) return;
    host_->touch_model_activity(target->id);

    bool stream = false;
    SamplingSpec sampling;
    std::optional<PromptLookupMode> prompt_lookup;
    std::vector<std::string> stop_strings;
    PreparedPromptPlan prompt_plan;
    std::int32_t max_new_tokens = 1;
    std::optional<ThinkingBudget> thinking_budget;
    OutputParserOptions parser_opts;
    StructuredOutputRequest so_req;
    RequestIntentProfile intent;
    std::string supersede_key;

    try {
      auto prepared = prepare_anthropic_messages_plan(req, res, body, *target,
                                                      "/v1/messages");
      stream = prepared.stream;
      if (prepared.disconnected_pre_render) {
        return;
      }
      so_req = std::move(prepared.so_req);
      intent = prepared.intent;

      const auto samp_res =
          resolve_sampling_spec(body, config.clamp_sampling_params);
      sampling = samp_res.spec;
      if (samp_res.clamped_top_k.has_value()) {
        res.set_header("X-MIV-Clamped-Top-K",
                       std::to_string(*samp_res.clamped_top_k));
      }
      prompt_lookup = parse_optional_prompt_lookup(body);
      if (body.contains("stop_sequences") &&
          body.at("stop_sequences").is_array()) {
        for (const auto &s : body.at("stop_sequences")) {
          if (s.is_string() && !s.get<std::string>().empty()) {
            stop_strings.push_back(s.get<std::string>());
          }
        }
      }

      prompt_plan = std::move(prepared.prompt_plan);
      if (!prompt_plan.prompt_tokens || prompt_plan.prompt_tokens->empty()) {
        throw std::invalid_argument("rendered prompt produced zero tokens");
      }

      const auto max_tok_res = resolve_max_new_tokens(
          body, prompt_plan.prompt_tokens->size(), target->max_context, 4096,
          config.clamp_max_tokens);
      max_new_tokens = max_tok_res.max_new_tokens;
      if (max_tok_res.clamped) {
        res.set_header("X-MIV-Clamped-Max-Tokens",
                       std::to_string(max_new_tokens));
      }
      thinking_budget = finalize_chat_intent_and_thinking_budget(
          intent, prepared.caller_explicit_thinking,
          prepared.caller_explicit_max_tokens, req, body,
          prepared.converted.messages, prepared.tools, *target,
          prepared.thinking_caps, prepared.effective_effort,
          prepared.synthesized_budget, max_new_tokens, max_tok_res.clamped,
          sampling.explicit_seed, prompt_plan);
      supersede_key = build_turn_supersede_key(
          prepared.session_identity.explicit_thread_id, intent,
          prepared.session_identity.background_auxiliary,
          prepared.caller_explicit_max_tokens, max_new_tokens);
      const bool caller_explicit_top_k =
          body.contains("top_k") && !body.at("top_k").is_null();
      const bool has_tools_or_structured =
          (prepared.tools_enabled && prepared.tools.is_array() &&
           !prepared.tools.empty()) ||
          prepared.so_req.best_effort_json;
      apply_routed_temperature_if_omitted(
          sampling, prepared.omitted_temp_candidate,
          target->generation_defaults, intent, has_tools_or_structured,
          prompt_plan.prompt_opens_think, thinking_budget,
          caller_explicit_top_k);
      if (sampling.temperature > 0.0F && !sampling.explicit_seed &&
          sampling.seed == 0ULL) {
        sampling.seed = generate_nonzero_sampling_seed();
        sampling.auto_generated_seed = true;
      }

      bool eager_tool = true;
      if (body.contains("eager_input_streaming") &&
          body.at("eager_input_streaming").is_boolean()) {
        eager_tool = body.at("eager_input_streaming").get<bool>();
      }

      parser_opts.enable_thinking_split = true;
      parser_opts.initial_in_thinking = prompt_plan.prompt_opens_think;
      parser_opts.enable_tool_parsing = prepared.tools_enabled;
      parser_opts.eager_tool_streaming = eager_tool;
      parser_opts.stop_strings = std::move(stop_strings);
      parser_opts.tool_param_types = extract_tool_param_types(prepared.tools);
    } catch (const RequestCancelledException &) {
      (stream ? client_disconnects_stream : client_disconnects_non_stream)
          .fetch_add(1, std::memory_order_relaxed);
      log_client_disconnect("/v1/messages", stream ? "stream" : "non_stream",
                            "tokenize");
      res.status = 499;
      return;
    } catch (const ContextLengthExceededError &err) {
      const std::size_t reported_tokens =
          err.prompt_tokens >= static_cast<std::size_t>(err.max_context)
              ? err.prompt_tokens
              : (err.prompt_tokens +
                 static_cast<std::size_t>(
                     std::max<std::int64_t>(0, err.requested_max_tokens)));
      write_anthropic_error(res, 400, "invalid_request_error",
                            "prompt is too long: " +
                                std::to_string(reported_tokens) + " tokens > " +
                                std::to_string(err.max_context) + " maximum");
      return;
    } catch (const HttpStructuredError &err) {
      write_anthropic_error(res, err.status, err.type, err.what(), err.code,
                            err.param);
      return;
    } catch (const std::exception &err) {
      write_anthropic_error(res, 400, "invalid_request_error", err.what());
      return;
    }

    const std::uint64_t seq =
        next_completion_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string message_id = "msg_" + std::to_string(seq);
    const std::size_t prompt_token_count = prompt_plan.prompt_tokens->size();
    parser_opts.tool_call_id_prefix = "toolu_" + std::to_string(seq) + "_";

    SubmitRequest submit_req;
    submit_req.prompt_tokens = *prompt_plan.prompt_tokens;
    submit_req.max_new_tokens = max_new_tokens;
    submit_req.sampling = sampling;
    submit_req.thinking_budget = std::move(thinking_budget);
    submit_req.emit_started_event = true;
    submit_req.priority = resolved.priority;
    submit_req.stream_role = to_session_stream_role(intent.kind);
    submit_req.session_id = prompt_plan.session_id;
    submit_req.session_id_hash = prompt_plan.session_id_hash;
    submit_req.checkpoint_targets = prompt_plan.checkpoint_targets;
    submit_req.prompt_lookup = prompt_lookup;

    if (is_request_disconnected(req)) {
      (stream ? client_disconnects_stream : client_disconnects_non_stream)
          .fetch_add(1, std::memory_order_relaxed);
      log_client_disconnect("/v1/messages", stream ? "stream" : "non_stream",
                            "pre_submit");
      res.status = 499;
      return;
    }

    const auto submit_begin = trace_requests ? Clock::now() : Clock::time_point{};
    const auto stream_role = submit_req.stream_role;
    const char *seed_kind = sampling.explicit_seed ? "explicit"
                          : sampling.auto_generated_seed ? "auto" : "none";
    const float effective_temperature = sampling.temperature;
    const auto sample_top_k = sampling.top_k;
    const float sample_top_p = sampling.top_p;
    std::shared_ptr<RequestStream> req_stream;
    try {
      req_stream = std::make_shared<RequestStream>(
          target->router->submit(std::move(submit_req),
                                 std::move(supersede_key)));
    } catch (const std::invalid_argument &err) {
      write_anthropic_error(res, 400, "invalid_request_error", err.what());
      return;
    } catch (const std::exception &err) {
      if (is_queue_overload_error(err.what())) {
        res.set_header("Retry-After", "1");
        write_anthropic_error(res, 429, "rate_limit_error", err.what());
      } else {
        write_anthropic_error(res, 529, "overloaded_error", err.what());
      }
      return;
    }

    const auto engine_id = req_stream->request_id();
    if (!stream) {
      OutputParser parser(std::move(parser_opts));
      std::string reasoning_acc;
      std::string content_acc;
      std::vector<ParsedToolCall> tool_calls_acc;
      std::vector<std::int32_t> emitted_tokens;
      std::size_t completion_tokens = 0;

      const auto run = execute_non_stream_with_disconnect_guard(
          req, res, req_stream, "/v1/messages", [&](std::int32_t tok) -> bool {
            ++completion_tokens;
            emitted_tokens.push_back(tok);
            const auto bytes = safe_decode_token_bytes(*target->tokenizer, tok);
            if (bytes.empty()) return false;
            auto delta = parser.feed_bytes(bytes);
            reasoning_acc.append(delta.reasoning);
            content_acc.append(delta.content);
            for (auto &tc : delta.tool_calls) {
              tool_calls_acc.push_back(std::move(tc));
            }
            return delta.stopped_by_string;
          });

      if (trace_requests) {
        const auto &stats = run.final_stats ? run.final_stats : run.started_stats;
        const auto delta_ms = [](const auto begin, const auto end) {
          return begin == Clock::time_point{} || end == Clock::time_point{}
                     ? 0.0 : std::chrono::duration<double, std::milli>(end - begin).count();
        };
        std::fprintf(stderr, "miv request_non_stream message=%s engine=%llu "
                             "role=%u slot=%d prompt=%zu restored=%llu output=%zu "
                             "prefill_tokens=%llu prefill_tps=%.2f max_m=%u "
                             "prep_ms=%.3f start_ms=%.3f first_engine_ms=%.3f "
                             "total_ms=%.3f failed=%d disconnected=%d\n",
                     message_id.c_str(), static_cast<unsigned long long>(engine_id),
                     static_cast<unsigned>(stream_role), stats ? stats->slot_id : -1,
                     prompt_token_count, static_cast<unsigned long long>(
                         stats ? stats->prefix_restored_tokens : 0),
                     completion_tokens, static_cast<unsigned long long>(
                         stats ? stats->prefill_computed_tokens : 0),
                     stats ? stats->prefill_tps : 0.0, stats ? stats->max_verify_rows : 0U,
                     delta_ms(request_begin, submit_begin), delta_ms(submit_begin, run.started_tp),
                     delta_ms(request_begin, run.first_token_tp),
                     delta_ms(request_begin, Clock::now()),
                     int(run.status == NonStreamRunStatus::Failed),
                     int(run.status == NonStreamRunStatus::Disconnected));
      }
      if (run.status == NonStreamRunStatus::Disconnected) {
        return;
      }
      if (run.status == NonStreamRunStatus::Failed) {
        write_anthropic_error(res, 500, "api_error", run.error_msg);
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

      const std::string openai_finish = resolve_finish_reason(
          run.backend_finish_reason, parser.stopped_by_string(),
          tool_calls_acc.size());
      const std::string stop_reason = map_anthropic_stop_reason(
          openai_finish, !tool_calls_acc.empty(), parser.stopped_by_string());
      if (!parser.stopped_by_string() && openai_finish != "length" &&
          !so_req.best_effort_json) {
        maybe_record_l3_assistant_turn(
            prompt_prep_cache_, target->id, *target->tokenizer, prompt_plan,
            emitted_tokens, reasoning_acc, content_acc, tool_calls_acc);
      }
      if (so_req.best_effort_json && !content_acc.empty()) {
        strip_outer_json_markdown_fence(content_acc);
      }

      Json content_blocks = Json::array();
      if (!reasoning_acc.empty()) {
        content_blocks.push_back({{"type", "thinking"},
                                  {"thinking", reasoning_acc},
                                  {"signature", message_id}});
      }
      if (!content_acc.empty() ||
          (reasoning_acc.empty() && tool_calls_acc.empty())) {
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

      const auto &eff_stats =
          run.final_stats.has_value() ? run.final_stats : run.started_stats;
      if (eff_stats.has_value() && eff_stats->slot_id >= 0) {
        res.set_header("X-MIV-Slot-Id", std::to_string(eff_stats->slot_id));
      }
      const Json stop_seq_json =
          parser.matched_stop_string().has_value()
              ? Json(*parser.matched_stop_string())
              : Json(nullptr);
      write_json_response(
          res, 200,
          {{"id", message_id},
           {"type", "message"},
           {"role", "assistant"},
           {"model", target->id},
           {"content", std::move(content_blocks)},
           {"stop_reason", stop_reason},
           {"stop_sequence", stop_seq_json},
           {"usage", make_anthropic_usage(prompt_token_count, completion_tokens,
                                          eff_stats)}});
      return;
    }

    // Anthropic Messages streaming SSE.
    auto tokenizer = target->tokenizer;
    const std::string model_name = target->id;
    const bool best_effort_json = so_req.best_effort_json;

    execute_stream_with_disconnect_guard(
        req, res, std::move(req_stream), "/v1/messages",
        [this, tokenizer = std::move(tokenizer),
         parser_opts = std::move(parser_opts),
         prompt_plan = std::move(prompt_plan), message_id, model_name,
         prompt_token_count, best_effort_json, engine_id, stream_role,
         seed_kind, effective_temperature, sample_top_k, sample_top_p,
         request_begin, submit_begin,
         keepalive_mode = config.sse_keepalive_mode](
            httplib::DataSink &sink, StreamGuardContext &guard) mutable {
          OutputParser parser(parser_opts);
          std::size_t completion_tokens = 0;
          std::size_t tool_call_count = 0;
          std::string backend_finish_reason;
          std::optional<RequestStats> started_stats;
          std::optional<RequestStats> final_stats;
          std::string error_msg;
          bool failed = false;
          bool message_start_sent = false;
          int block_index = -1;
          std::string active_block_type;
          std::unordered_map<std::size_t, int> open_tool_blocks;
          std::vector<std::int32_t> emitted_tokens;
          std::string reasoning_acc;
          std::string content_acc;
          std::vector<ParsedToolCall> tool_calls_acc;
          Clock::time_point started_at{}, first_engine_token{}, first_content{},
              second_content{}, last_content{};
          double longest_content_gap_ms = 0.0;
          const auto delta_ms = [](auto begin, auto end) {
            return begin == Clock::time_point{} || end == Clock::time_point{}
                       ? -1.0
                       : std::chrono::duration<double, std::milli>(end - begin).count();
          };

          auto ensure_message_start = [&]() -> bool {
            if (message_start_sent) return true;
            message_start_sent = true;
            return send_anthropic_sse(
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
                   {"usage", make_anthropic_usage(prompt_token_count, 0,
                                                  started_stats)}}}});
          };

          auto close_active_block = [&]() -> bool {
            if (block_index >= 0 && !active_block_type.empty()) {
              if (active_block_type == "thinking") {
                if (!send_anthropic_sse(
                        sink, "content_block_delta",
                        {{"type", "content_block_delta"},
                         {"index", block_index},
                         {"delta",
                          {{"type", "signature_delta"},
                           {"signature", message_id}}}})) {
                  return false;
                }
              }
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
            if (!ensure_message_start()) return false;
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
            if (trace_requests &&
                (!delta.reasoning.empty() || !delta.content.empty() ||
                 std::ranges::any_of(delta.tool_arg_deltas, [](const auto &part) {
                   return !part.partial_json.empty();
                 }))) {
              const auto now = Clock::now();
              if (first_content == Clock::time_point{})
                first_content = now;
              else if (second_content == Clock::time_point{})
                second_content = now;
              longest_content_gap_ms =
                  std::max(longest_content_gap_ms, delta_ms(last_content, now));
              last_content = now;
            }
            if (!delta.reasoning.empty()) {
              reasoning_acc.append(delta.reasoning);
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
              content_acc.append(delta.content);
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
            for (const auto &st : delta.tool_starts) {
              if (!ensure_message_start()) return false;
              if (!close_active_block()) return false;
              ++block_index;
              ++tool_call_count;
              active_block_type = "tool_use";
              open_tool_blocks[st.index] = block_index;
              if (!send_anthropic_sse(
                      sink, "content_block_start",
                      {{"type", "content_block_start"},
                       {"index", block_index},
                       {"content_block",
                        {{"type", "tool_use"},
                         {"id", st.id},
                         {"name", st.name},
                         {"input", Json::object()}}}})) {
                return false;
              }
            }
            for (const auto &ad : delta.tool_arg_deltas) {
              if (ad.partial_json.empty()) continue;
              int target_idx = block_index;
              if (const auto it = open_tool_blocks.find(ad.index);
                  it != open_tool_blocks.end()) {
                target_idx = it->second;
              }
              if (target_idx < 0) continue;
              if (!send_anthropic_sse(
                      sink, "content_block_delta",
                      {{"type", "content_block_delta"},
                       {"index", target_idx},
                       {"delta",
                        {{"type", "input_json_delta"},
                         {"partial_json", ad.partial_json}}}})) {
                return false;
              }
            }
            for (const auto &te : delta.tool_ends) {
              const auto it = open_tool_blocks.find(te.index);
              if (it == open_tool_blocks.end()) continue;
              const int closing_idx = it->second;
              open_tool_blocks.erase(it);
              if (closing_idx == block_index && active_block_type == "tool_use") {
                if (!close_active_block()) return false;
              } else {
                if (!send_anthropic_sse(sink, "content_block_stop",
                                        {{"type", "content_block_stop"},
                                         {"index", closing_idx}})) {
                  return false;
                }
              }
            }
            for (const auto &tc : delta.tool_calls) {
              tool_calls_acc.push_back(tc);
            }
            return true;
          };

          auto last_emit = std::chrono::steady_clock::now();
          TokenEvent ev;
          while (true) {
            const auto poll_interval = completion_tokens == 0
                                           ? std::chrono::milliseconds(50)
                                           : kDisconnectPollInterval;
            const auto poll =
                guard.req_stream->next_event_for(poll_interval, ev);
            if (guard.is_disconnected(sink)) {
              guard.mark_disconnected("poll");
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
                if (keepalive_mode == "comment" || !message_start_sent) {
                  ok = send_sse_comment(sink);
                } else {
                  ok = send_anthropic_sse(sink, "ping", {{"type", "ping"}});
                }
                if (!ok) {
                  guard.mark_disconnected("keepalive");
                  break;
                }
                last_emit = now;
              }
              continue;
            }
            last_emit = std::chrono::steady_clock::now();
            if (ev.kind == EventKind::started) {
              if (trace_requests)
                started_at = Clock::now();
              if (ev.request_stats.has_value()) {
                started_stats = std::move(ev.request_stats);
              }
              if (!ensure_message_start()) {
                guard.mark_disconnected("start");
                break;
              }
              continue;
            }
            if (ev.kind == EventKind::tokens) {
              if (trace_requests && first_engine_token == Clock::time_point{} &&
                  !ev.tokens.empty())
                first_engine_token = Clock::now();
              if (parser.stopped_by_string()) {
                continue;
              }
              if (!ensure_message_start()) {
                guard.mark_disconnected("start");
                break;
              }
              for (const std::int32_t tok : ev.tokens) {
                ++completion_tokens;
                emitted_tokens.push_back(tok);
                if ((completion_tokens & 7U) == 0U &&
                    guard.is_disconnected(sink)) {
                  guard.mark_disconnected("decode");
                  break;
                }
                const auto bytes = safe_decode_token_bytes(*tokenizer, tok);
                if (bytes.empty()) continue;
                auto delta = parser.feed_bytes(bytes);
                if (!delta.empty() && !emit_delta(delta)) {
                  guard.mark_disconnected("write");
                  break;
                }
                if (delta.stopped_by_string) {
                  guard.soft_stop();
                  break;
                }
              }
              if (guard.client_disconnected) break;
            } else {
              backend_finish_reason = ev.finish_reason;
              if (ev.request_stats.has_value()) {
                final_stats = std::move(ev.request_stats);
              }
              if (ev.kind == EventKind::finished) {
                guard.mark_graceful_stop();
              } else if (ev.kind == EventKind::aborted &&
                         !parser.stopped_by_string()) {
                guard.mark_graceful_stop();
                backend_finish_reason = "aborted";
              } else if (ev.kind == EventKind::failed) {
                failed = true;
                error_msg = ev.error.empty() ? "engine generation failed"
                                             : ev.error;
              }
              break;
            }
          }

          if (!guard.client_disconnected &&
              backend_finish_reason != "aborted") {
            if (failed) {
              (void)send_anthropic_sse(
                  sink, "error",
                  {{"type", "error"},
                   {"error",
                    {{"type", "api_error"}, {"message", error_msg}}}});
            } else {
              if (ensure_message_start()) {
                auto tail = parser.finish();
                if (!tail.empty()) (void)emit_delta(tail);
                (void)close_active_block();
                for (const auto &[tool_idx, blk_idx] : open_tool_blocks) {
                  (void)tool_idx;
                  (void)send_anthropic_sse(sink, "content_block_stop",
                                           {{"type", "content_block_stop"},
                                            {"index", blk_idx}});
                }
                open_tool_blocks.clear();

                const std::string openai_finish = resolve_finish_reason(
                    backend_finish_reason, parser.stopped_by_string(),
                    tool_call_count);
                const std::string stop_reason = map_anthropic_stop_reason(
                    openai_finish, tool_call_count > 0,
                    parser.stopped_by_string());
                if (!parser.stopped_by_string() && openai_finish != "length" &&
                    !best_effort_json) {
                  maybe_record_l3_assistant_turn(
                      prompt_prep_cache_, model_name, *tokenizer, prompt_plan,
                      emitted_tokens, reasoning_acc, content_acc,
                      tool_calls_acc);
                }

                const auto &eff_stats =
                    final_stats.has_value() ? final_stats : started_stats;
                const Json stop_seq_json =
                    parser.matched_stop_string().has_value()
                        ? Json(*parser.matched_stop_string())
                        : Json(nullptr);
                (void)send_anthropic_sse(
                    sink, "message_delta",
                    {{"type", "message_delta"},
                     {"delta",
                      {{"stop_reason", stop_reason},
                       {"stop_sequence", stop_seq_json}}},
                     {"usage", make_anthropic_usage(prompt_token_count,
                                                    completion_tokens,
                                                    eff_stats)}});
                (void)send_anthropic_sse(sink, "message_stop",
                                         {{"type", "message_stop"}});
              }
            }
          }
          if (trace_requests) {
            const auto &stats = final_stats ? final_stats : started_stats;
            std::fprintf(stderr,
                         "miv request message=%s engine=%llu role=%u slot=%d "
                         "prompt=%zu restored=%llu output=%zu spec_rounds=%llu "
                         "ar_steps=%llu decode_mode=%s fallback=%s cache_kind=%u "
                         "prefill_tokens=%llu prefill_tps=%.2f "
                         "proposed=%llu accepted=%llu committed=%llu "
                         "first_projected=%u first_reused=%u max_m=%u async_commits=%llu "
                         "seed_kind=%s temperature=%.6g top_k=%d top_p=%.6g "
                         "packed_verify=%llu grouped_verify=%llu "
                         "round_wall_ms=%.3f draft_ms=%.3f verify_ms=%.3f "
                         "select_ms=%.3f commit_submit_ms=%.3f prep_ms=%.3f start_ms=%.3f "
                         "first_engine_ms=%.3f first_content_ms=%.3f "
                         "first_gap_ms=%.3f max_content_gap_ms=%.3f tail_ms=%.3f "
                         "total_ms=%.3f prefix_payload_cpu_ms=%.3f failed=%d disconnected=%d\n",
                         message_id.c_str(), static_cast<unsigned long long>(engine_id),
                         static_cast<unsigned>(stream_role), stats ? stats->slot_id : -1,
                         prompt_token_count,
                         static_cast<unsigned long long>(
                             stats ? stats->prefix_restored_tokens : 0),
                         completion_tokens,
                         static_cast<unsigned long long>(stats ? stats->spec_rounds : 0),
                         static_cast<unsigned long long>(stats ? stats->ar_steps : 0),
                         (stats && !stats->decode_mode.empty())
                             ? stats->decode_mode.c_str()
                             : "ar",
                         (stats && !stats->fallback_reason.empty())
                             ? stats->fallback_reason.c_str()
                             : "none",
                         static_cast<unsigned>(stats
                                                   ? stats->matched_checkpoint_kind
                                                   : omlx::m5::PrefixCheckpointKind::PostDecode),
                         static_cast<unsigned long long>(
                             stats ? stats->prefill_computed_tokens : 0),
                         stats ? stats->prefill_tps : 0.0,
                         static_cast<unsigned long long>(stats ? stats->draft_proposed : 0),
                         static_cast<unsigned long long>(stats ? stats->draft_accepted : 0),
                         static_cast<unsigned long long>(stats ? stats->draft_committed : 0),
                         stats ? stats->draft_first_projected : 0,
                         stats ? stats->draft_first_reused : 0,
                         stats ? stats->max_verify_rows : 0,
                         static_cast<unsigned long long>(stats ? stats->async_commits : 0),
                         seed_kind, effective_temperature, sample_top_k, sample_top_p,
                         static_cast<unsigned long long>(stats ? stats->packed_verify_rounds : 0),
                         static_cast<unsigned long long>(stats ? stats->grouped_verify_rounds : 0),
                         stats ? stats->speculative_wall_ms : 0.0,
                         stats ? stats->draft_wall_ms : 0.0,
                         stats ? stats->verify_wall_ms : 0.0,
                         stats ? stats->selector_wall_ms : 0.0,
                         stats ? stats->replay_wall_ms : 0.0,
                         delta_ms(request_begin, submit_begin),
                         delta_ms(submit_begin, started_at),
                         delta_ms(request_begin, first_engine_token),
                         delta_ms(request_begin, first_content),
                         delta_ms(first_content, second_content), longest_content_gap_ms,
                         delta_ms(last_content, Clock::now()),
                         delta_ms(request_begin, Clock::now()),
                         stats ? stats->prefix_payload_cpu_ms : 0.0, int(failed),
                         int(guard.client_disconnected));
            if (stats && stats->draft_proposed != 0) {
              const auto csv = [](const auto &counts) {
                std::string out;
                for (const auto value : counts) {
                  if (!out.empty())
                    out += ',';
                  out += std::to_string(value);
                }
                return out;
              };
              const auto emit = [&](const char *scope, const DraftPositionStats &p) {
                std::fprintf(stderr,
                             "miv draft_positions message=%s scope=%s "
                             "offered=%s reached=%s accepted=%s excluded=%llu\n",
                             message_id.c_str(), scope, csv(p.offered).c_str(),
                             csv(p.reached).c_str(), csv(p.accepted).c_str(),
                             static_cast<unsigned long long>(p.excluded_rounds));
              };
              emit("all", stats->draft_positions);
              emit("first", stats->first_draft_positions);
              emit("thinking_at_start", stats->thinking_draft_positions);
            }
          }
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
  inst.max_output_tokens = config.max_output_tokens;
  inst.thinking_effort_budgets = config.thinking_effort_budgets;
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
    impl_->stop_managed_aux();
  }
}

int ServeHttpServer::bound_port() const noexcept {
  return impl_->bound_port.load(std::memory_order_acquire);
}

const std::string &ServeHttpServer::model_id() const noexcept {
  return impl_->primary_model_id;
}

} // namespace omlx::m5::serve
