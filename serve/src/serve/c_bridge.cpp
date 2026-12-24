#include "serve/c_bridge.h"

#include "omlx_m5/request_stats_json.h"
#include "omlx_m5/types.h"
#include "omlx_m5/vision.h"
#include "omlx_m5/vocab.h"
#include "serve/chat_template.h"
#include "vision_preprocess.h"
#include "serve/config.h"
#include "serve/engine_router.h"
#include "serve/miv_control_plane.h"
#include "serve/multi_model_host.h"
#include "serve/prompt_prep_cache.h"
#include "serve/provider_registry.h"
#include "serve/request_intent.h"
#include "serve/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <list>
#include <locale>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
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

namespace {

using Json = nlohmann::json;
using OrderedJson = omlx::m5::serve::OrderedJson;
using namespace omlx::m5;
using namespace omlx::m5::serve;

constexpr char ascii_lower_ch(char c) noexcept {
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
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

std::string_view sv_from_c(const char *ptr, std::size_t len) noexcept {
  if (ptr == nullptr || len == 0U) {
    return {};
  }
  return std::string_view(ptr, len);
}

std::string trim_and_lower_ascii(std::string_view sv) {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
                         sv.front() == '\r' || sv.front() == '\n')) {
    sv.remove_prefix(1U);
  }
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' ||
                         sv.back() == '\r' || sv.back() == '\n')) {
    sv.remove_suffix(1U);
  }
  std::string out(sv);
  for (char &c : out) {
    c = ascii_lower_ch(c);
  }
  return out;
}

char *alloc_c_string(std::string_view sv, std::size_t *out_len = nullptr) {
  char *buf = static_cast<char *>(std::malloc(sv.size() + 1U));
  if (buf == nullptr) {
    throw std::bad_alloc();
  }
  if (!sv.empty()) {
    std::memcpy(buf, sv.data(), sv.size());
  }
  buf[sv.size()] = '\0';
  if (out_len != nullptr) {
    *out_len = sv.size();
  }
  return buf;
}

std::int32_t *alloc_i32_array(std::span<const std::int32_t> src,
                              std::size_t *out_len = nullptr) {
  if (out_len != nullptr) {
    *out_len = src.size();
  }
  if (src.empty()) {
    return nullptr;
  }
  auto *buf = static_cast<std::int32_t *>(
      std::malloc(src.size() * sizeof(std::int32_t)));
  if (buf == nullptr) {
    throw std::bad_alloc();
  }
  std::memcpy(buf, src.data(), src.size() * sizeof(std::int32_t));
  return buf;
}

MivCheckpointTarget *
alloc_checkpoint_array(std::span<const PrefixCheckpointTarget> src,
                       std::size_t *out_len = nullptr) {
  if (out_len != nullptr) {
    *out_len = src.size();
  }
  if (src.empty()) {
    return nullptr;
  }
  auto *buf = static_cast<MivCheckpointTarget *>(
      std::malloc(src.size() * sizeof(MivCheckpointTarget)));
  if (buf == nullptr) {
    throw std::bad_alloc();
  }
  for (std::size_t i = 0; i < src.size(); ++i) {
    buf[i] = MivCheckpointTarget{
        .token_offset = src[i].token_offset,
        .kind = static_cast<std::uint8_t>(src[i].kind),
        .pin = src[i].pin,
    };
  }
  return buf;
}

HeaderValueLookupFn make_header_lookup(const MivHeaderPair *headers,
                                       std::size_t headers_count) {
  return [headers, headers_count](std::string_view target) -> std::string {
    if (headers == nullptr || headers_count == 0U) {
      return {};
    }
    for (std::size_t i = 0; i < headers_count; ++i) {
      const std::string_view k =
          sv_from_c(headers[i].name, headers[i].name_len);
      if (ascii_iequals(k, target)) {
        return std::string(sv_from_c(headers[i].value, headers[i].value_len));
      }
    }
    return {};
  };
}

struct BridgeHttpError final : public std::runtime_error {
  int status = 400;
  std::string type = "invalid_request_error";
  std::string code;
  std::string param;
  bool retry_after_1s = false;

  BridgeHttpError(int st, std::string tp, std::string cd, std::string pm,
                  std::string msg, bool retry = false)
      : std::runtime_error(std::move(msg)), status(st), type(std::move(tp)),
        code(std::move(cd)), param(std::move(pm)), retry_after_1s(retry) {}
};

void populate_structured_error(MivStructuredErrorOut *out, int status,
                               std::string_view type, std::string_view code,
                               std::string_view param, std::string_view msg,
                               bool retry_after_1s = false) noexcept {
  if (out == nullptr) {
    return;
  }
  *out = MivStructuredErrorOut{};
  out->http_status = status;
  out->retry_after_1s = retry_after_1s;
  try {
    out->error_type = alloc_c_string(type, &out->error_type_len);
    if (!code.empty()) {
      out->error_code = alloc_c_string(code, &out->error_code_len);
    }
    if (!param.empty()) {
      out->error_param = alloc_c_string(param, &out->error_param_len);
    }
    out->message = alloc_c_string(msg, &out->message_len);
  } catch (...) {
  }
}

bool is_queue_overload_error(std::string_view msg) {
  const std::string lower = trim_and_lower_ascii(msg);
  return lower.find("queue") != std::string::npos ||
         lower.find("overload") != std::string::npos ||
         lower.find("capacity") != std::string::npos ||
         lower.find("full") != std::string::npos;
}

std::string base64_encode(std::string_view input) {
  static constexpr char kTable[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((input.size() + 2U) / 3U) * 4U);
  std::size_t i = 0;
  while (i + 3U <= input.size()) {
    const std::uint32_t n =
        (static_cast<std::uint32_t>(static_cast<unsigned char>(input[i])) << 16U) |
        (static_cast<std::uint32_t>(static_cast<unsigned char>(input[i + 1U])) << 8U) |
        static_cast<std::uint32_t>(static_cast<unsigned char>(input[i + 2U]));
    out.push_back(kTable[(n >> 18U) & 0x3FU]);
    out.push_back(kTable[(n >> 12U) & 0x3FU]);
    out.push_back(kTable[(n >> 6U) & 0x3FU]);
    out.push_back(kTable[n & 0x3FU]);
    i += 3U;
  }
  const std::size_t rem = input.size() - i;
  if (rem == 1U) {
    const std::uint32_t n =
        static_cast<std::uint32_t>(static_cast<unsigned char>(input[i])) << 16U;
    out.push_back(kTable[(n >> 18U) & 0x3FU]);
    out.push_back(kTable[(n >> 12U) & 0x3FU]);
    out.push_back('=');
    out.push_back('=');
  } else if (rem == 2U) {
    const std::uint32_t n =
        (static_cast<std::uint32_t>(static_cast<unsigned char>(input[i])) << 16U) |
        (static_cast<std::uint32_t>(static_cast<unsigned char>(input[i + 1U])) << 8U);
    out.push_back(kTable[(n >> 18U) & 0x3FU]);
    out.push_back(kTable[(n >> 12U) & 0x3FU]);
    out.push_back(kTable[(n >> 6U) & 0x3FU]);
    out.push_back('=');
  }
  return out;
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

std::uint64_t generate_nonzero_sampling_seed() noexcept {
  static const std::uint64_t replay_seed = []() noexcept {
    const char *value = std::getenv("OMLX_M5_TRACE_AUTO_SEED");
    if (!value || *value < '1' || *value > '9') {
      return 0ULL;
    }
    char *end = nullptr;
    const auto parsed = std::strtoull(value, &end, 10);
    return *end == '\0' ? parsed : 0ULL;
  }();
  if (replay_seed != 0ULL) {
    return replay_seed;
  }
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

std::int32_t parse_control_integer(
    const OrderedJson &value, std::string_view field, std::int32_t minimum,
    std::int32_t maximum = std::numeric_limits<std::int32_t>::max()) {
  const auto invalid = [&] {
    return std::invalid_argument(std::string(field) +
                                 " must be an integer in [" +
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

struct SamplingResolution {
  SamplingSpec spec;
  std::optional<std::int32_t> clamped_top_k;
};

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
      spec.seed = static_cast<std::uint64_t>(body.at("seed").get<std::int64_t>());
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
  throw std::invalid_argument("prompt_lookup must be 'off', 'auto', or 'on'");
}

std::int32_t resolve_model_default_max_tokens(
    const ModelInstance &target) noexcept {
  if (target.max_output_tokens > 0) {
    return std::min(target.max_output_tokens, target.max_context);
  }
  return std::min<std::int32_t>(
      32768, std::max<std::int32_t>(1, target.max_context / 2));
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
                                              bool clamp_max_tokens,
                                              bool is_anthropic) {
  if (prompt_len >= static_cast<std::size_t>(max_context)) {
    const std::string msg =
        is_anthropic
            ? ("prompt is too long: " + std::to_string(prompt_len) +
               " tokens > " + std::to_string(max_context) + " maximum")
            : ("This model's maximum context length is " +
               std::to_string(max_context) +
               " tokens. However, your messages resulted in " +
               std::to_string(prompt_len) +
               " tokens. Please reduce the length of the messages.");
    throw BridgeHttpError(400, "invalid_request_error",
                          "context_length_exceeded", "messages", msg);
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
        .max_new_tokens =
            std::min(std::max<std::int32_t>(1, default_tokens), remaining),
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
    const std::size_t total_req =
        prompt_len + static_cast<std::size_t>(*requested);
    const std::string msg =
        is_anthropic
            ? ("prompt is too long: " + std::to_string(total_req) +
               " tokens > " + std::to_string(max_context) + " maximum")
            : ("This model's maximum context length is " +
               std::to_string(max_context) + " tokens. However, you requested " +
               std::to_string(total_req) + " tokens (" +
               std::to_string(prompt_len) + " in the messages, " +
               std::to_string(*requested) +
               " in the completion). Please reduce the length of the messages "
               "or completion.");
    throw BridgeHttpError(400, "invalid_request_error",
                          "context_length_exceeded", param_name, msg);
  }
  return MaxNewTokensResolution{
      .max_new_tokens = static_cast<std::int32_t>(*requested),
      .clamped = false,
      .remaining_context = remaining,
  };
}

std::pair<std::string_view, std::string_view>
resolve_model_think_tags(const ChatTemplate *chat_template) noexcept {
  if (chat_template != nullptr) {
    const auto &meta = chat_template->metadata();
    if (!meta.think_open_tag.empty() && !meta.think_close_tag.empty()) {
      return {meta.think_open_tag, meta.think_close_tag};
    }
  }
  return {"<think>", "</think>"};
}

std::vector<std::int32_t> encode_think_tag_tokens(const Tokenizer &tokenizer,
                                                  std::string_view tag) {
  if (tag.empty()) {
    return {};
  }
  if (const auto single = tokenizer.lookup_token_id(tag); single.has_value()) {
    return {*single};
  }
  EncodeOptions enc;
  enc.parse_added_tokens = true;
  const auto ids = tokenizer.encode(tag, enc);
  return {ids.begin(), ids.end()};
}

std::pair<std::vector<std::int32_t>, std::vector<std::int32_t>>
resolve_model_think_token_seqs(const Tokenizer &tokenizer,
                               const ChatTemplate *chat_template) {
  const auto [open_tag, close_tag] = resolve_model_think_tags(chat_template);
  auto start_ids = encode_think_tag_tokens(tokenizer, open_tag);
  auto end_ids = encode_think_tag_tokens(tokenizer, close_tag);
  if ((!start_ids.empty() && !end_ids.empty()) ||
      (open_tag == "<think>" && close_tag == "</think>")) {
    return {std::move(start_ids), std::move(end_ids)};
  }
  return {encode_think_tag_tokens(tokenizer, "<think>"),
          encode_think_tag_tokens(tokenizer, "</think>")};
}

int find_last_think_marker(std::span<const std::int32_t> tokens,
                           std::span<const std::int32_t> open_seq,
                           std::span<const std::int32_t> close_seq) noexcept {
  if (open_seq.empty() || close_seq.empty()) {
    return -1;
  }
  auto rfind_seq = [&](std::span<const std::int32_t> needle)
      -> std::optional<std::size_t> {
    if (needle.empty() || tokens.size() < needle.size()) {
      return std::nullopt;
    }
    for (std::size_t i = tokens.size() - needle.size() + 1U; i-- > 0U;) {
      if (std::equal(needle.begin(), needle.end(),
                     tokens.begin() + static_cast<std::ptrdiff_t>(i))) {
        return i + needle.size();
      }
    }
    return std::nullopt;
  };
  const auto open_end = rfind_seq(open_seq);
  const auto close_end = rfind_seq(close_seq);
  if (!open_end && !close_end) {
    return -1;
  }
  if (open_end && (!close_end || *open_end > *close_end)) {
    return 1;
  }
  return 0;
}

bool contains_token_subspan(std::span<const std::int32_t> haystack,
                            std::span<const std::int32_t> needle) noexcept {
  if (needle.empty() || haystack.size() < needle.size()) {
    return false;
  }
  for (std::size_t i = 0U; i + needle.size() <= haystack.size(); ++i) {
    if (std::equal(needle.begin(), needle.end(),
                   haystack.begin() + static_cast<std::ptrdiff_t>(i))) {
      return true;
    }
  }
  return false;
}

ThinkingBudget build_thinking_budget(
    std::int32_t budget, const Tokenizer &tokenizer,
    std::span<const std::int32_t> prompt_tokens,
    const ChatTemplate *chat_template = nullptr) {
  auto [start_ids, end_ids] =
      resolve_model_think_token_seqs(tokenizer, chat_template);
  if (start_ids.empty() || end_ids.empty()) {
    throw std::invalid_argument(
        "thinking_budget requires a tokenizer with thinking open and close "
        "tokens");
  }

  const bool start_in_thinking =
      find_last_think_marker(prompt_tokens, start_ids, end_ids) == 1;
  const auto [open_tag, close_tag] = resolve_model_think_tags(chat_template);
  (void)open_tag;
  std::string_view eff_close = close_tag;
  const auto check_end = encode_think_tag_tokens(tokenizer, close_tag);
  if (check_end != end_ids) {
    eff_close = "</think>";
  }
  const std::string closing_str =
      "\n" + std::string(eff_close) + "\n\n";
  EncodeOptions enc;
  enc.parse_added_tokens = true;
  const auto raw_closing = tokenizer.encode(closing_str, enc);
  std::vector<std::int32_t> closing(raw_closing.begin(), raw_closing.end());

  ThinkingBudget control{
      .budget = budget,
      .start_in_thinking = start_in_thinking,
      .start_token_ids = std::move(start_ids),
      .end_token_ids = end_ids,
  };
  if (contains_token_subspan(closing, end_ids)) {
    control.force_token_ids = std::move(closing);
  } else {
    control.force_token_ids = std::move(end_ids);
  }
  return control;
}

std::optional<ThinkingBudget> parse_thinking_budget(
    const OrderedJson &body, const Tokenizer &tokenizer,
    std::span<const std::int32_t> prompt_tokens,
    std::optional<std::int32_t> synthesized_budget = std::nullopt,
    const ChatTemplate *chat_template = nullptr) {
  const auto value = body.find("thinking_budget");
  if (value != body.end() && !value->is_null()) {
    const auto budget = parse_control_integer(*value, "thinking_budget", 0);
    return build_thinking_budget(budget, tokenizer, prompt_tokens,
                                 chat_template);
  }
  if (synthesized_budget.has_value() && *synthesized_budget >= 0) {
    const auto [start_ids, end_ids] =
        resolve_model_think_token_seqs(tokenizer, chat_template);
    if (!start_ids.empty() && !end_ids.empty()) {
      return build_thinking_budget(*synthesized_budget, tokenizer,
                                   prompt_tokens, chat_template);
    }
  }
  return std::nullopt;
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
  if (!caps.supported || !caps.supports_thinking_budget ||
      caps.mode != ThinkingControlMode::BudgetSynthesized || effort.empty()) {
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
    return cfg_val;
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
  if (eff_it->is_null()) {
    extra_kwargs.erase("reasoning_effort");
    return;
  }
  auto parse_ascii_int = [](std::string_view sv) -> std::optional<int> {
    if (sv.empty()) {
      return std::nullopt;
    }
    int val = 0;
    const auto *beg = sv.data();
    const auto *end = beg + sv.size();
    const auto [ptr, ec] = std::from_chars(beg, end, val);
    if (ec == std::errc{} && ptr == end) {
      return val;
    }
    return std::nullopt;
  };
  if (caps.reasoning_effort.supports_numeric_range &&
      eff_it->is_number_integer()) {
    const std::int64_t val = eff_it->get<std::int64_t>();
    if (val <= 0 && caps.reasoning_effort.numeric_min >= 1) {
      extra_kwargs["enable_thinking"] = false;
      extra_kwargs.erase("reasoning_effort");
      return;
    }
    const int lo = caps.reasoning_effort.numeric_min;
    const int hi = caps.reasoning_effort.numeric_max > lo
                       ? caps.reasoning_effort.numeric_max
                       : 100;
    const int clamped =
        static_cast<int>(std::clamp<std::int64_t>(val, lo, hi));
    extra_kwargs["reasoning_effort"] = clamped;
    if (out_effective_effort != nullptr) {
      *out_effective_effort = std::to_string(clamped);
    }
    return;
  }
  if (!eff_it->is_string()) {
    extra_kwargs.erase("reasoning_effort");
    return;
  }
  const std::string raw =
      trim_and_lower_ascii(eff_it->get_ref<const std::string &>());
  if (raw.empty()) {
    extra_kwargs.erase("reasoning_effort");
    return;
  }
  if (caps.reasoning_effort.supports_numeric_range) {
    if (const auto parsed = parse_ascii_int(raw); parsed.has_value()) {
      if (*parsed <= 0 && caps.reasoning_effort.numeric_min >= 1) {
        extra_kwargs["enable_thinking"] = false;
        extra_kwargs.erase("reasoning_effort");
        return;
      }
      const int lo = caps.reasoning_effort.numeric_min;
      const int hi = caps.reasoning_effort.numeric_max > lo
                         ? caps.reasoning_effort.numeric_max
                         : 100;
      const int clamped = std::clamp(*parsed, lo, hi);
      extra_kwargs["reasoning_effort"] = clamped;
      if (out_effective_effort != nullptr) {
        *out_effective_effort = std::to_string(clamped);
      }
      return;
    }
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

std::uint32_t sanitize_messages_for_text_only_model(
    OrderedJson &messages, UnsupportedMediaPolicy policy) {
  std::uint32_t stripped_count = 0;
  if (!messages.is_array()) {
    return stripped_count;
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
      ++stripped_count;
      return;
    }
    throw BridgeHttpError(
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
  return stripped_count;
}

// [P2-4] Bounded content-addressed LRU cache of preprocessed BF16 image patches.
// Keyed by raw encoded-image SHA-256 + vision preprocess geometry/normalization
// so multi-turn VLM requests skip PNG/JPEG decoding & vImage resizing.
class VisionPreprocessCache {
public:
  struct Key {
    std::array<std::uint8_t, 32> sha256{};
    std::int64_t effective_max_pixels = 0;
    std::int64_t min_pixels = 0;
    std::int32_t patch_size = 0;
    std::int32_t temporal_patch_size = 0;
    std::int32_t spatial_merge_size = 0;
    std::array<std::uint32_t, 3> mean_bits{};
    std::array<std::uint32_t, 3> std_bits{};
    bool operator==(const Key &) const noexcept = default;
  };

  struct KeyHash {
    std::size_t operator()(const Key &k) const noexcept {
      std::uint64_t h = 0;
      std::memcpy(&h, k.sha256.data(), sizeof(h));
      h ^= static_cast<std::uint64_t>(k.effective_max_pixels) * 0x9E3779B97F4A7C15ULL;
      h ^= static_cast<std::uint64_t>(k.min_pixels) * 0xBF58476D1CE4E5B9ULL;
      h ^= (static_cast<std::uint64_t>(k.patch_size) << 16) ^
           (static_cast<std::uint64_t>(k.temporal_patch_size) << 8) ^
           static_cast<std::uint64_t>(k.spatial_merge_size);
      for (int i = 0; i < 3; ++i) {
        h ^= (static_cast<std::uint64_t>(k.mean_bits[i]) << (i * 11)) ^
             (static_cast<std::uint64_t>(k.std_bits[i]) << (i * 13 + 3));
      }
      return static_cast<std::size_t>(h);
    }
  };

  static Key make_key(const std::array<std::uint8_t, 32> &digest,
                      const QwenVisionConfig &cfg,
                      std::int64_t effective_max_pixels) noexcept {
    Key k;
    k.sha256 = digest;
    k.effective_max_pixels = effective_max_pixels;
    k.min_pixels = cfg.min_pixels;
    k.patch_size = cfg.patch_size;
    k.temporal_patch_size = cfg.temporal_patch_size;
    k.spatial_merge_size = cfg.spatial_merge_size;
    for (std::size_t i = 0; i < 3U; ++i) {
      std::uint32_t mb = 0;
      std::uint32_t sb = 0;
      std::memcpy(&mb, &cfg.image_mean[i], sizeof(mb));
      std::memcpy(&sb, &cfg.image_std[i], sizeof(sb));
      k.mean_bits[i] = mb;
      k.std_bits[i] = sb;
    }
    return k;
  }

  explicit VisionPreprocessCache(
      std::size_t max_entries = 64U,
      std::size_t max_bytes = 64ULL * 1024ULL * 1024ULL)
      : max_entries_(max_entries), max_bytes_(max_bytes) {}

  [[nodiscard]] std::optional<PreprocessedVisionImage> get(const Key &k) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = map_.find(k);
    if (it == map_.end()) {
      return std::nullopt;
    }
    lru_.splice(lru_.begin(), lru_, it->second);
    return it->second->value;
  }

  void put(const Key &k, const PreprocessedVisionImage &img) {
    const std::size_t item_bytes =
        img.patches_bf16.size() * sizeof(std::uint16_t);
    if (item_bytes == 0U || item_bytes > max_bytes_) {
      return;
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (auto it = map_.find(k); it != map_.end()) {
      total_bytes_ -= it->second->bytes;
      it->second->value = img;
      it->second->bytes = item_bytes;
      total_bytes_ += item_bytes;
      lru_.splice(lru_.begin(), lru_, it->second);
    } else {
      lru_.push_front(Entry{k, img, item_bytes});
      map_.emplace(k, lru_.begin());
      total_bytes_ += item_bytes;
    }
    while ((map_.size() > max_entries_ || total_bytes_ > max_bytes_) &&
           !lru_.empty()) {
      const auto &tail = lru_.back();
      total_bytes_ -= tail.bytes;
      map_.erase(tail.key);
      lru_.pop_back();
    }
  }

  VisionPreprocessCacheStats stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    return VisionPreprocessCacheStats{
        .used_bytes = total_bytes_,
        .budget_bytes = max_bytes_,
        .entries = map_.size(),
    };
  }

  VisionCacheClearResult clear_with_counts() {
    std::lock_guard<std::mutex> lock(mu_);
    const VisionCacheClearResult res{
        .freed_bytes = total_bytes_,
        .evicted_entries = map_.size(),
    };
    map_.clear();
    lru_.clear();
    total_bytes_ = 0U;
    return res;
  }

  void clear() { static_cast<void>(clear_with_counts()); }

private:
  struct Entry {
    Key key;
    PreprocessedVisionImage value;
    std::size_t bytes = 0U;
  };
  std::size_t max_entries_;
  std::size_t max_bytes_;
  std::size_t total_bytes_ = 0U;
  std::list<Entry> lru_;
  std::unordered_map<Key, typename std::list<Entry>::iterator, KeyHash> map_;
  mutable std::mutex mu_;
};

// [VISION:Qwen-VL] Extract inline base64 images from OpenAI Chat (`image_url`),
// OpenAI Responses (`input_image`), and Anthropic Messages (`image`, including
// nested `tool_result.content[]`), reject remote HTTP(S) URLs with HTTP 400,
// and replace each image part in-place with a content-addressed marker framed by
// `<|vision_start|>...<|vision_end|>`. Non-image media (`audio`/`video`) is
// handled according to `policy`.
std::uint32_t extract_vision_images_with_placeholders(
    OrderedJson &messages, const QwenVisionConfig &vcfg,
    std::int64_t max_pixels, UnsupportedMediaPolicy policy,
    VisionRequestInput &out_vis, std::vector<std::string> &out_markers,
    VisionPreprocessCache *vision_cache, bool header_only_vision,
    bool uma_under_pressure) {
  std::uint32_t stripped_non_image_count = 0;
  if (!messages.is_array()) {
    return stripped_non_image_count;
  }
  std::optional<std::size_t> last_assistant_idx;
  for (std::size_t i = 0; i < messages.size(); ++i) {
    const auto &msg = messages[i];
    if (msg.is_object() && msg.value("role", "") == "assistant") {
      last_assistant_idx = i;
    }
  }
  auto is_remote_http_url = [](std::string_view s) {
    auto trim = [](std::string_view v) {
      while (!v.empty() &&
             (v.front() == ' ' || v.front() == '\t' || v.front() == '\n' ||
              v.front() == '\r')) {
        v.remove_prefix(1);
      }
      return v;
    };
    const std::string_view t = trim(s);
    auto ieq_prefix = [&](std::string_view p) {
      if (t.size() < p.size())
        return false;
      for (std::size_t i = 0; i < p.size(); ++i) {
        char a = t[i];
        if (a >= 'A' && a <= 'Z')
          a = static_cast<char>(a - 'A' + 'a');
        if (a != p[i])
          return false;
      }
      return true;
    };
    return ieq_prefix("http://") || ieq_prefix("https://");
  };
  auto extract_url_field = [](const OrderedJson &node) -> std::string {
    if (node.is_string()) {
      return node.get<std::string>();
    }
    if (node.is_object()) {
      if (node.contains("url") && node.at("url").is_string()) {
        return node.at("url").get<std::string>();
      }
    }
    return {};
  };
  constexpr std::size_t kMaxImagesPerRequest = 32U;
  constexpr std::uint64_t kMaxTotalImageBytesPerRequest =
      64ULL * 1024ULL * 1024ULL;
  std::size_t image_count = 0U;
  std::uint64_t total_encoded_image_bytes = 0ULL;
  auto estimate_decoded_bytes = [](std::string_view sv) -> std::uint64_t {
    if (sv.starts_with("data:")) {
      const auto comma = sv.find(',');
      if (comma != std::string_view::npos) {
        sv = sv.substr(comma + 1);
      }
    }
    std::uint64_t b64_chars = 0ULL;
    for (unsigned char ch : sv) {
      if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '=') {
        continue;
      }
      ++b64_chars;
    }
    return (b64_chars * 3ULL) / 4ULL;
  };
  auto handle_part = [&](OrderedJson &part, bool is_historical) {
    if (!part.is_object()) {
      return;
    }
    const std::string type = part.value("type", "");
    const bool is_image =
        (type == "image_url" || type == "input_image" || type == "image");
    if (!is_image) {
      if (!is_unsupported_media_part_type(type)) {
        return;
      }
      const bool should_strip =
          policy == UnsupportedMediaPolicy::PlaceholderAll ||
          (policy == UnsupportedMediaPolicy::StripHistorical && is_historical);
      if (should_strip) {
        part = OrderedJson{
            {"type", "text"},
            {"text", "[" + media_modality_label(type) +
                         " omitted: unsupported modality]"},
        };
        ++stripped_non_image_count;
        return;
      }
      throw BridgeHttpError(
          400, "invalid_request_error", "unsupported_media_in_active_turn",
          "messages",
          "unsupported_content_part: media content part '" + type +
              "' is not supported");
    }

    std::string payload;
    if (type == "image_url") {
      if (part.contains("image_url")) {
        payload = extract_url_field(part.at("image_url"));
      }
    } else if (type == "input_image") {
      if (part.contains("image_url")) {
        payload = extract_url_field(part.at("image_url"));
      } else if (part.contains("b64_json") && part.at("b64_json").is_string()) {
        payload = part.at("b64_json").get<std::string>();
      } else if (part.contains("data") && part.at("data").is_string()) {
        payload = part.at("data").get<std::string>();
      }
    } else if (type == "image") {
      if (part.contains("source") && part.at("source").is_object()) {
        const auto &src = part.at("source");
        const std::string src_type = src.value("type", "");
        if (src_type == "url") {
          throw BridgeHttpError(
              400, "invalid_request_error", "unsupported_image_url",
              "messages",
              "Remote image URLs are not supported; provide inline base64 or "
              "data:image/...;base64,... image data.");
        }
        if (src_type == "base64" && src.contains("data") &&
            src.at("data").is_string()) {
          payload = src.at("data").get<std::string>();
        }
      } else if (part.contains("image_url")) {
        payload = extract_url_field(part.at("image_url"));
      } else if (part.contains("data") && part.at("data").is_string()) {
        payload = part.at("data").get<std::string>();
      }
    }
    if (is_remote_http_url(payload)) {
      throw BridgeHttpError(
          400, "invalid_request_error", "unsupported_image_url", "messages",
          "Remote image URLs are not supported; provide inline base64 or "
          "data:image/...;base64,... image data.");
    }
    if (payload.empty()) {
      throw BridgeHttpError(
          400, "invalid_request_error", "invalid_image", "messages",
          "Image content block is missing inline base64 or data URI payload.");
    }
    if (++image_count > kMaxImagesPerRequest) {
      throw BridgeHttpError(
          400, "invalid_request_error", "invalid_image", "messages",
          "Too many images in request (max 32).");
    }
    const std::uint64_t est_bytes = estimate_decoded_bytes(payload);
    if (est_bytes > kMaxTotalImageBytesPerRequest - total_encoded_image_bytes) {
      throw BridgeHttpError(
          400, "invalid_request_error", "invalid_image", "messages",
          "Cumulative image payload exceeds 64 MiB per-request limit.");
    }
    total_encoded_image_bytes += est_bytes;

    std::vector<std::byte> raw_bytes;
    PreprocessedVisionImage pre;
    try {
      if (header_only_vision) {
        pre = omlx::m5::inspect_vision_image_header_only_base64(payload, vcfg,
                                                                max_pixels);
      } else {
        raw_bytes = omlx::m5::decode_base64_image_data(payload);
        if (raw_bytes.size() > 20ULL * 1024ULL * 1024ULL) {
          throw std::invalid_argument(
              "preprocess_vision_image: encoded image exceeds 20 MiB limit");
        }
        const std::array<std::uint8_t, 32> digest =
            omlx::m5::sha256_bytes(raw_bytes);
        const std::int64_t eff_max_pixels = std::clamp<std::int64_t>(
            max_pixels > 0 ? max_pixels : vcfg.max_pixels, vcfg.min_pixels,
            16777216LL);
        VisionPreprocessCache::Key cache_key;
        if (vision_cache != nullptr) {
          cache_key = VisionPreprocessCache::make_key(digest, vcfg,
                                                      eff_max_pixels);
          if (uma_under_pressure) {
            vision_cache->clear();
          } else if (auto cached = vision_cache->get(cache_key)) {
            pre = std::move(*cached);
          }
        }
        if (pre.grid_h == 0 || pre.grid_w == 0 || pre.patches_bf16.empty()) {
          pre = omlx::m5::preprocess_vision_image(raw_bytes, vcfg, max_pixels);
          if (vision_cache != nullptr && !uma_under_pressure) {
            vision_cache->put(cache_key, pre);
          }
        }
      }
    } catch (const std::exception &err) {
      throw BridgeHttpError(400, "invalid_request_error", "invalid_image",
                            "messages",
                            std::string("Invalid image payload: ") + err.what());
    }
    const std::size_t img_idx = out_vis.images.size();
    static constexpr char kHex[] = "0123456789abcdef";
    std::string sha8;
    sha8.reserve(8);
    for (std::size_t i = 0; i < 4U; ++i) {
      const std::uint8_t b = pre.sha256[i];
      sha8.push_back(kHex[(b >> 4) & 0xFU]);
      sha8.push_back(kHex[b & 0xFU]);
    }
    const std::string marker =
        "<<<MIV_IMG_" + std::to_string(img_idx) + "_" + sha8 + ">>>";
    out_vis.images.push_back(std::move(pre));
    out_markers.push_back(marker);
    part = OrderedJson{
        {"type", "text"},
        {"text", marker},
    };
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
      if (part.value("type", "") == "tool_result" &&
          part.contains("content") && part.at("content").is_array()) {
        for (auto &sub : part.at("content")) {
          handle_part(sub, is_historical);
        }
      } else {
        handle_part(part, is_historical);
      }
    }
  }
  return stripped_non_image_count;
}

// Clones cached `plan.prompt_tokens`, expands each `[vision_start, marker,
// vision_end]` placeholder to `vis_tokens` copies of `image_token_id`, populates
// `vis.spans`, and shifts checkpoint offsets & `pregen_history_token_offset`.
void expand_vision_placeholders_in_plan(
    PreparedPromptPlan &plan, VisionRequestInput &vis,
    const QwenVisionConfig &vcfg, const Tokenizer &tok,
    const std::vector<std::string> &markers) {
  if (vis.images.empty() || !plan.prompt_tokens) {
    return;
  }
  const int vis_start_id =
      vcfg.vision_start_token_id >= 0
          ? vcfg.vision_start_token_id
          : tok.lookup_token_id("<|vision_start|>").value_or(-1);
  const int vis_end_id =
      vcfg.vision_end_token_id >= 0
          ? vcfg.vision_end_token_id
          : tok.lookup_token_id("<|vision_end|>").value_or(-1);
  const int img_tok_id =
      vcfg.image_token_id >= 0
          ? vcfg.image_token_id
          : tok.lookup_token_id("<|image_pad|>").value_or(-1);
  if (vis_start_id < 0 || vis_end_id < 0 || img_tok_id < 0) {
    throw BridgeHttpError(
        500, "server_error", "invalid_vision_tokenizer", {},
        "Tokenizer is missing vision boundary/pad special tokens");
  }
  const auto &src = *plan.prompt_tokens;
  std::string stream_bytes;
  stream_bytes.reserve(src.size() * 4U);
  std::vector<std::size_t> tok_beg(src.size());
  std::vector<std::size_t> tok_end(src.size());
  for (std::size_t k = 0; k < src.size(); ++k) {
    tok_beg[k] = stream_bytes.size();
    const DecodedTokenView view = tok.decoded_token(src[k]);
    if (!view.special && !view.bytes.empty()) {
      stream_bytes.append(view.bytes);
    }
    tok_end[k] = stream_bytes.size();
  }

  std::vector<std::int32_t> expanded;
  expanded.reserve(src.size() + vis.images.size() * 256U);
  vis.spans.clear();
  vis.spans.reserve(markers.size());

  std::vector<std::pair<std::size_t, std::int64_t>> shifts;
  shifts.reserve(markers.size());

  const EncodeOptions raw_lit_opts{.parse_added_tokens = false};
  std::size_t cursor = 0;
  std::size_t byte_cursor = 0;
  for (std::size_t i = 0; i < markers.size(); ++i) {
    const std::size_t found = stream_bytes.find(markers[i], byte_cursor);
    if (found == std::string::npos) {
      throw std::runtime_error(
          "failed to locate rendered vision placeholder in prompt tokens");
    }
    const std::size_t found_end = found + markers[i].size();
    std::size_t t_start = cursor;
    while (t_start < src.size() && tok_end[t_start] <= found) {
      ++t_start;
    }
    std::size_t t_end = t_start;
    while (t_end < src.size() && tok_beg[t_end] < found_end) {
      ++t_end;
    }
    if (t_start >= t_end || tok_beg[t_start] > found ||
        tok_end[t_end - 1U] < found_end) {
      throw std::runtime_error(
          "rendered vision placeholder token span alignment failed");
    }

    expanded.insert(expanded.end(),
                    src.begin() + static_cast<std::ptrdiff_t>(cursor),
                    src.begin() + static_cast<std::ptrdiff_t>(t_start));

    std::size_t inserted = 0U;
    if (found > tok_beg[t_start]) {
      const auto leading = std::string_view(stream_bytes)
                               .substr(tok_beg[t_start], found - tok_beg[t_start]);
      const auto l_ids = tok.encode(leading, raw_lit_opts);
      for (const int id : l_ids) {
        expanded.push_back(static_cast<std::int32_t>(id));
      }
      inserted += l_ids.size();
    }

    expanded.push_back(vis_start_id);
    const std::size_t vis_tokens =
        vis.images[i].num_visual_tokens(vcfg.spatial_merge_size);
    const std::size_t pad_offset = expanded.size();
    expanded.insert(expanded.end(), vis_tokens, img_tok_id);
    expanded.push_back(vis_end_id);
    inserted += 2U + vis_tokens;

    if (tok_end[t_end - 1U] > found_end) {
      const auto trailing = std::string_view(stream_bytes)
                                .substr(found_end, tok_end[t_end - 1U] - found_end);
      const auto r_ids = tok.encode(trailing, raw_lit_opts);
      for (const int id : r_ids) {
        expanded.push_back(static_cast<std::int32_t>(id));
      }
      inserted += r_ids.size();
    }

    vis.spans.push_back(VisionImageSpan{
        .image_index = i,
        .token_offset = pad_offset,
        .token_count = vis_tokens,
    });
    const std::int64_t delta =
        static_cast<std::int64_t>(inserted) -
        static_cast<std::int64_t>(t_end - t_start);
    shifts.emplace_back(t_end, delta);
    cursor = t_end;
    byte_cursor = tok_end[t_end - 1U];
  }
  expanded.insert(expanded.end(),
                  src.begin() + static_cast<std::ptrdiff_t>(cursor),
                  src.end());

  auto shift_offset = [&](std::size_t orig) -> std::size_t {
    std::int64_t signed_off = static_cast<std::int64_t>(orig);
    for (const auto &[orig_end, d] : shifts) {
      if (orig >= orig_end) {
        signed_off += d;
      } else {
        break;
      }
    }
    return static_cast<std::size_t>(std::max<std::int64_t>(0, signed_off));
  };
  for (auto &cp : plan.checkpoint_targets) {
    cp.token_offset = shift_offset(cp.token_offset);
  }
  plan.pregen_history_token_offset =
      shift_offset(plan.pregen_history_token_offset);
  plan.prompt_tokens =
      std::make_shared<const std::vector<std::int32_t>>(std::move(expanded));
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
  return it->is_array();
}

std::string_view trim_ws_sv(std::string_view sv) noexcept {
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

std::string_view ltrim_ws_sv(std::string_view sv) noexcept {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
                         sv.front() == '\r' || sv.front() == '\n')) {
    sv.remove_prefix(1U);
  }
  return sv;
}

bool message_has_nonempty_content(const OrderedJson &msg) {
  if (!msg.is_object() || !msg.contains("content") ||
      msg.at("content").is_null()) {
    return false;
  }
  const auto &c = msg.at("content");
  if (c.is_string()) {
    return !c.get_ref<const std::string &>().empty();
  }
  if (c.is_array()) {
    for (const auto &part : c) {
      if (part.is_string() && !part.get_ref<const std::string &>().empty()) {
        return true;
      }
      if (part.is_object()) {
        const std::string ptype = part.value("type", "text");
        if (ptype != "text") {
          return true;
        }
        if (part.contains("text") && part.at("text").is_string() &&
            !part.at("text").get_ref<const std::string &>().empty()) {
          return true;
        }
      }
    }
    return false;
  }
  return true;
}

bool message_has_nonempty_tool_calls(const OrderedJson &msg) noexcept {
  return msg.is_object() && msg.contains("tool_calls") &&
         msg.at("tool_calls").is_array() && !msg.at("tool_calls").empty();
}

OrderedJson merge_message_contents(const OrderedJson &a, const OrderedJson &b) {
  const bool a_null = a.is_null() || (a.is_string() && a.get_ref<const std::string &>().empty());
  const bool b_null = b.is_null() || (b.is_string() && b.get_ref<const std::string &>().empty());
  if (a_null && b_null) {
    return a.is_array() || b.is_array() ? OrderedJson::array() : OrderedJson("");
  }
  if (a_null) {
    return b;
  }
  if (b_null) {
    return a;
  }
  if (a.is_string() && b.is_string()) {
    return OrderedJson(a.get<std::string>() + "\n\n" + b.get<std::string>());
  }
  auto to_parts = [](const OrderedJson &v) -> OrderedJson {
    if (v.is_array()) {
      return v;
    }
    OrderedJson arr = OrderedJson::array();
    if (v.is_string() && !v.get_ref<const std::string &>().empty()) {
      arr.push_back(OrderedJson{{"type", "text"}, {"text", v}});
    } else if (!v.is_null()) {
      arr.push_back(OrderedJson{{"type", "text"}, {"text", v.dump()}});
    }
    return arr;
  };
  OrderedJson merged = to_parts(a);
  for (auto &el : to_parts(b)) {
    merged.push_back(std::move(el));
  }
  return merged;
}

std::string flatten_message_content_to_text(const OrderedJson &msg) {
  if (!msg.is_object() || !msg.contains("content") ||
      msg.at("content").is_null()) {
    return {};
  }
  const auto &c = msg.at("content");
  if (c.is_string()) {
    return c.get<std::string>();
  }
  if (c.is_array()) {
    std::string acc;
    for (const auto &part : c) {
      if (part.is_string()) {
        if (!acc.empty() && !part.get_ref<const std::string &>().empty()) {
          acc.push_back('\n');
        }
        acc.append(part.get_ref<const std::string &>());
      } else if (part.is_object() && part.contains("text") &&
                 part.at("text").is_string()) {
        const auto &t = part.at("text").get_ref<const std::string &>();
        if (!acc.empty() && !t.empty()) {
          acc.push_back('\n');
        }
        acc.append(t);
      }
    }
    return acc;
  }
  return c.dump();
}

OrderedJson normalize_system_messages_for_template(
    const OrderedJson &messages,
    std::vector<std::size_t> *cache_control_indices = nullptr,
    bool preserve_mid_conversation_system = false) {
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
    if (role == "developer" ||
        (role == "system" && i > 0 && !preserve_mid_conversation_system) ||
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

  auto next_non_system_is_tool = [&](std::size_t from_idx) noexcept -> bool {
    for (std::size_t k = from_idx + 1U; k < messages.size(); ++k) {
      const auto &m = messages[k];
      if (!m.is_object() || !m.contains("role") || !m.at("role").is_string()) {
        return false;
      }
      const std::string &r = m.at("role").get_ref<const std::string &>();
      if (r == "system" || r == "developer") {
        continue;
      }
      return r == "tool";
    }
    return false;
  };

  std::string leading_system;
  bool has_leading_system = false;
  bool leading_system_marked = false;
  bool seen_non_system = false;
  OrderedJson tail = OrderedJson::array();
  std::vector<std::size_t> tail_marked;
  std::vector<std::string> deferred_reminders;
  bool deferred_marked = false;

  auto flush_deferred_reminders = [&]() {
    if (deferred_reminders.empty()) {
      return;
    }
    std::string joined;
    for (const auto &rem : deferred_reminders) {
      if (!joined.empty()) {
        joined += "\n\n";
      }
      joined += rem;
    }
    deferred_reminders.clear();
    if (deferred_marked) {
      tail_marked.push_back(tail.size());
      deferred_marked = false;
    }
    tail.push_back(OrderedJson{
        {"role", "user"},
        {"content", std::move(joined)},
    });
  };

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
        } else if (role == "system" && preserve_mid_conversation_system) {
          flush_deferred_reminders();
          OrderedJson kept = msg;
          kept["content"] = text;
          if (is_marked) {
            tail_marked.push_back(tail.size());
          }
          tail.push_back(std::move(kept));
        } else if (keep) {
          std::string wrapped =
              "<system-reminder>\n" + text + "\n</system-reminder>";
          // Never insert a user reminder between assistant(tool_calls) and its
          // contiguous role:"tool" responses.
          if (next_non_system_is_tool(i)) {
            deferred_reminders.push_back(std::move(wrapped));
            deferred_marked = deferred_marked || is_marked;
          } else {
            flush_deferred_reminders();
            if (is_marked) {
              tail_marked.push_back(tail.size());
            }
            tail.push_back(OrderedJson{
                {"role", "user"},
                {"content", std::move(wrapped)},
            });
          }
        } else if (is_marked) {
          if (!deferred_reminders.empty()) {
            deferred_marked = true;
          } else if (!tail.empty()) {
            tail_marked.push_back(tail.size() - 1U);
          } else {
            leading_system_marked = true;
          }
        }
        continue;
      }
      if (role != "tool") {
        flush_deferred_reminders();
      }
    } else {
      flush_deferred_reminders();
    }
    seen_non_system = true;
    if (is_marked) {
      tail_marked.push_back(tail.size());
    }
    tail.push_back(msg);
  }
  flush_deferred_reminders();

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

OrderedJson repair_messages_for_template(
    const OrderedJson &raw_messages, const ChatTemplate *chat_template,
    bool request_continue_final, bool is_anthropic,
    bool *out_continue_final = nullptr,
    std::vector<std::size_t> *cache_control_indices = nullptr) {
  if (out_continue_final != nullptr) {
    *out_continue_final = false;
  }
  if (!raw_messages.is_array()) {
    return raw_messages;
  }

  OrderedJson msgs = raw_messages;
  bool has_partial_final = false;
  if (!msgs.empty() && msgs.back().is_object() &&
      msgs.back().value("role", "") == "assistant" &&
      msgs.back().contains("partial") &&
      msgs.back().at("partial").is_boolean() &&
      msgs.back().at("partial").get<bool>()) {
    has_partial_final = true;
  }
  for (auto &m : msgs) {
    if (m.is_object()) {
      m.erase("partial");
    }
  }

  const bool preserve_mid_sys =
      chat_template != nullptr &&
      chat_template->metadata().preserves_mid_conversation_system;
  msgs = normalize_system_messages_for_template(msgs, cache_control_indices,
                                                preserve_mid_sys);

  bool continue_final = request_continue_final || has_partial_final;
  if (!continue_final && is_anthropic && !msgs.empty() &&
      msgs.back().is_object() &&
      msgs.back().value("role", "") == "assistant" &&
      !message_has_nonempty_tool_calls(msgs.back()) &&
      message_has_nonempty_content(msgs.back())) {
    continue_final = true;
  }

  // Deduplicate identical leading <think>...</think> inside content when
  // reasoning_content already holds the same reasoning text.
  const bool native_rc =
      (chat_template == nullptr) ||
      chat_template->metadata().uses_native_reasoning_content;
  for (auto &m : msgs) {
    if (!m.is_object() || m.value("role", "") != "assistant") {
      continue;
    }
    if (!m.contains("reasoning_content") ||
        !m.at("reasoning_content").is_string()) {
      continue;
    }
    const std::string &rc =
        m.at("reasoning_content").get_ref<const std::string &>();
    if (rc.empty() || !m.contains("content") || !m.at("content").is_string()) {
      continue;
    }
    const std::string &content_str =
        m.at("content").get_ref<const std::string &>();
    const std::string_view ltrimmed = ltrim_ws_sv(content_str);
    struct ThinkTagPair {
      std::string_view open;
      std::string_view close;
    };
    static constexpr ThinkTagPair kThinkPairs[] = {
        {"<think>", "</think>"},
        {"<|channel>thought\n", "<channel|>"},
        {"<|channel>thought", "<channel|>"},
        {"<mm:think>", "</mm:think>"},
        {"<think:opensource>", "</think:opensource>"},
        {"<think:opensource>", "</think>"},
        {"<seed:think>", "</seed:think>"},
        {"<|thought|>", "<|end_thought|>"},
        {"<thought>", "</thought>"},
    };
    for (const auto &pair : kThinkPairs) {
      if (!ltrimmed.starts_with(pair.open)) {
        continue;
      }
      const std::size_t close_pos =
          ltrimmed.find(pair.close, pair.open.size());
      if (close_pos == std::string_view::npos) {
        break;
      }
      const std::string_view inner =
          ltrimmed.substr(pair.open.size(), close_pos - pair.open.size());
      if (trim_ws_sv(inner) == trim_ws_sv(rc)) {
        if (native_rc) {
          std::string_view after =
              ltrimmed.substr(close_pos + pair.close.size());
          while (!after.empty() &&
                 (after.front() == '\r' || after.front() == '\n')) {
            after.remove_prefix(1U);
          }
          m["content"] = std::string(after);
        } else {
          m.erase("reasoning_content");
        }
      }
      break;
    }
  }

  auto make_marked_vec = [&](std::size_t n) {
    std::vector<bool> flags(n, false);
    if (cache_control_indices != nullptr) {
      for (const std::size_t idx : *cache_control_indices) {
        if (idx < n) flags[idx] = true;
      }
    }
    return flags;
  };

  auto apply_marked_vec = [&](const std::vector<bool> &flags) {
    if (cache_control_indices == nullptr) return;
    cache_control_indices->clear();
    for (std::size_t i = 0; i < flags.size(); ++i) {
      if (flags[i]) cache_control_indices->push_back(i);
    }
  };

  // Drop void assistant turns (except trailing assistant when continue_final is active).
  {
    const std::size_t n = msgs.size();
    auto flags = make_marked_vec(n);
    OrderedJson filtered = OrderedJson::array();
    std::vector<bool> next_flags;
    next_flags.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
      const auto &m = msgs[i];
      const bool is_last = (i + 1U == n);
      const bool is_void_assistant =
          m.is_object() && m.value("role", "") == "assistant" &&
          !(continue_final && is_last) && !message_has_nonempty_content(m) &&
          !message_has_nonempty_tool_calls(m) &&
          !(m.contains("tool_responses") && m.at("tool_responses").is_array() &&
            !m.at("tool_responses").empty()) &&
          !(m.contains("reasoning_content") &&
            m.at("reasoning_content").is_string() &&
            !m.at("reasoning_content").get_ref<const std::string &>().empty());
      if (is_void_assistant) {
        if (flags[i] && !next_flags.empty()) {
          next_flags.back() = true;
        }
        continue;
      }
      filtered.push_back(m);
      next_flags.push_back(flags[i]);
    }
    if (!filtered.empty() || msgs.empty()) {
      msgs = std::move(filtered);
      apply_marked_vec(next_flags);
    }
  }

  const bool strict_alternating_template = [&]() {
    if (chat_template == nullptr) return false;
    std::string lower_src = chat_template->source();
    for (char &ch : lower_src) ch = ascii_lower_ch(ch);
    return lower_src.find("alternate") != std::string::npos ||
           lower_src.find("u/a/u/a") != std::string::npos;
  }();

  auto merge_consecutive_roles = [&](bool merge_users) {
    if (msgs.size() < 2U) return;
    const std::size_t n = msgs.size();
    auto flags = make_marked_vec(n);
    OrderedJson merged = OrderedJson::array();
    std::vector<bool> next_flags;
    next_flags.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
      auto &curr = msgs[i];
      if (!merged.empty() && merged.back().is_object() && curr.is_object()) {
        const std::string prev_role = merged.back().value("role", "");
        const std::string curr_role = curr.value("role", "");
        if (prev_role == curr_role &&
            (curr_role == "assistant" ||
             (merge_users && curr_role == "user"))) {
          auto &prev = merged.back();
          prev["content"] = merge_message_contents(
              prev.contains("content") ? prev.at("content") : OrderedJson(""),
              curr.contains("content") ? curr.at("content") : OrderedJson(""));
          if (curr_role == "assistant") {
            const std::string prev_rc =
                (prev.contains("reasoning_content") &&
                 prev.at("reasoning_content").is_string())
                    ? prev.at("reasoning_content").get<std::string>()
                    : std::string{};
            const std::string curr_rc =
                (curr.contains("reasoning_content") &&
                 curr.at("reasoning_content").is_string())
                    ? curr.at("reasoning_content").get<std::string>()
                    : std::string{};
            if (!prev_rc.empty() && !curr_rc.empty()) {
              prev["reasoning_content"] = prev_rc + "\n\n" + curr_rc;
            } else if (!curr_rc.empty()) {
              prev["reasoning_content"] = curr_rc;
            }
            if (message_has_nonempty_tool_calls(curr)) {
              if (!message_has_nonempty_tool_calls(prev)) {
                prev["tool_calls"] = curr.at("tool_calls");
              } else {
                for (const auto &tc : curr.at("tool_calls")) {
                  prev["tool_calls"].push_back(tc);
                }
              }
            }
          }
          next_flags.back() = next_flags.back() || flags[i];
          continue;
        }
      }
      merged.push_back(std::move(curr));
      next_flags.push_back(flags[i]);
    }
    msgs = std::move(merged);
    apply_marked_vec(next_flags);
  };

  merge_consecutive_roles(strict_alternating_template);

  // Sort contiguous role:"tool" messages to match preceding assistant.tool_calls ID order.
  {
    const std::size_t n = msgs.size();
    auto flags = make_marked_vec(n);
    std::unordered_map<std::string, std::size_t> call_order;
    std::size_t i = 0;
    bool reordered = false;
    while (i < n) {
      const auto &m = msgs[i];
      const std::string role = m.is_object() ? m.value("role", "") : "";
      if (role == "assistant") {
        call_order.clear();
        if (message_has_nonempty_tool_calls(m)) {
          const auto &tcs = m.at("tool_calls");
          for (std::size_t k = 0; k < tcs.size(); ++k) {
            if (tcs[k].is_object()) {
              const std::string tid = tcs[k].value("id", "");
              if (!tid.empty() && !call_order.contains(tid)) {
                call_order.emplace(tid, k);
              }
            }
          }
        }
        ++i;
        continue;
      }
      if (role == "tool") {
        const std::size_t run_beg = i;
        while (i < n && msgs[i].is_object() &&
               msgs[i].value("role", "") == "tool") {
          ++i;
        }
        const std::size_t run_len = i - run_beg;
        if (run_len > 1U && !call_order.empty()) {
          std::vector<std::size_t> perm(run_len);
          for (std::size_t k = 0; k < run_len; ++k) perm[k] = k;
          auto rank_of = [&](std::size_t rel) -> std::size_t {
            const std::string tid =
                msgs[run_beg + rel].value("tool_call_id", "");
            const auto it = call_order.find(tid);
            return it != call_order.end()
                       ? it->second
                       : std::numeric_limits<std::size_t>::max();
          };
          std::stable_sort(perm.begin(), perm.end(),
                           [&](std::size_t a, std::size_t b) {
                             return rank_of(a) < rank_of(b);
                           });
          bool changed = false;
          for (std::size_t k = 0; k < run_len; ++k) {
            if (perm[k] != k) {
              changed = true;
              break;
            }
          }
          if (changed) {
            reordered = true;
            std::vector<OrderedJson> tmp_msgs;
            std::vector<bool> tmp_flags;
            tmp_msgs.reserve(run_len);
            tmp_flags.reserve(run_len);
            for (const std::size_t rel : perm) {
              tmp_msgs.push_back(msgs[run_beg + rel]);
              tmp_flags.push_back(flags[run_beg + rel]);
            }
            for (std::size_t k = 0; k < run_len; ++k) {
              msgs[run_beg + k] = std::move(tmp_msgs[k]);
              flags[run_beg + k] = tmp_flags[k];
            }
          }
        }
        continue;
      }
      call_order.clear();
      ++i;
    }
    if (reordered) {
      apply_marked_vec(flags);
    }
  }

  // If the chat template lacks native tool support, downgrade assistant.tool_calls
  // and role:"tool" messages into text and merge adjacent user turns.
  if (chat_template != nullptr && !chat_template->supports_tools()) {
    bool downgraded = false;
    for (auto &m : msgs) {
      if (!m.is_object()) continue;
      const std::string role = m.value("role", "");
      if (role == "assistant" && message_has_nonempty_tool_calls(m)) {
        std::string calls_text;
        for (const auto &tc : m.at("tool_calls")) {
          if (!tc.is_object()) continue;
          std::string name = "unknown";
          std::string args = "{}";
          if (tc.contains("function") && tc.at("function").is_object()) {
            const auto &fn = tc.at("function");
            name = fn.value("name", "unknown");
            if (fn.contains("arguments")) {
              args = fn.at("arguments").is_string()
                         ? fn.at("arguments").get<std::string>()
                         : fn.at("arguments").dump();
            }
          } else {
            name = tc.value("name", "unknown");
          }
          if (!calls_text.empty()) calls_text.push_back('\n');
          calls_text += "[Calling tool: " + name + "(" + args + ")]";
        }
        if (!calls_text.empty()) {
          const std::string existing = flatten_message_content_to_text(m);
          m["content"] =
              existing.empty() ? calls_text : (existing + "\n" + calls_text);
        }
        m.erase("tool_calls");
        downgraded = true;
      } else if (role == "tool") {
        const std::string tool_text = flatten_message_content_to_text(m);
        m = OrderedJson{
            {"role", "user"},
            {"content", "[Tool Result]: " + tool_text},
        };
        downgraded = true;
      }
    }
    if (downgraded) {
      merge_consecutive_roles(strict_alternating_template);
    }
  }

  if (out_continue_final != nullptr && continue_final && !msgs.empty() &&
      msgs.back().is_object() && msgs.back().value("role", "") == "assistant") {
    *out_continue_final = true;
  }
  return msgs;
}

bool has_cache_control_marker(const OrderedJson &obj) noexcept {
  return obj.is_object() && obj.contains("cache_control") &&
         obj.at("cache_control").is_object();
}

struct AnthropicConverted {
  OrderedJson messages = OrderedJson::array();
  std::vector<std::size_t> cache_control_msg_indices;
  bool system_pinned = false;
};

AnthropicConverted convert_anthropic_messages_to_openai(
    const OrderedJson &body) {
  AnthropicConverted result;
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
          const std::string cleaned = strip_client_budget_markers(
              strip_leading_billing_header_line(
                  blk.at("text").get_ref<const std::string &>()));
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
          tool_result_turns.push_back(OrderedJson{
              {"role", role}, {"content", std::exchange(text_acc, {})}});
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
        throw BridgeHttpError(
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
    if (!t.is_object()) {
      continue;
    }
    const std::string ttype =
        (t.contains("type") && t.at("type").is_string())
            ? t.at("type").get<std::string>()
            : std::string{};
    const bool has_input_schema =
        t.contains("input_schema") && t.at("input_schema").is_object();
    if (!has_input_schema &&
        (ttype.starts_with("web_search_") || ttype.starts_with("computer_") ||
         ttype.starts_with("code_execution_") || ttype.starts_with("bash_") ||
         ttype.starts_with("text_editor_") || ttype == "mcp_toolset")) {
      continue;
    }
    if (!t.contains("name") || !t.at("name").is_string()) {
      continue;
    }
    const std::string name = t.at("name").get<std::string>();
    if (!forced_tool_name.empty() && name != forced_tool_name) {
      continue;
    }
    if (forced_tool_name.empty() && t.contains("defer_loading") &&
        t.at("defer_loading").is_boolean() && t.at("defer_loading").get<bool>()) {
      continue;
    }
    if (has_cache_control_marker(t)) {
      tools_pinned = true;
    }
    OrderedJson fn = OrderedJson{{"name", name}};
    if (t.contains("description") && t.at("description").is_string()) {
      fn["description"] = t.at("description");
    }
    if (has_input_schema) {
      fn["parameters"] = t.at("input_schema");
    } else {
      fn["parameters"] = OrderedJson{{"type", "object"},
                                     {"properties", OrderedJson::object()}};
    }
    out.push_back(
        OrderedJson{{"type", "function"}, {"function", std::move(fn)}});
  }
  return out.empty() ? OrderedJson() : out;
}

std::vector<std::vector<std::int32_t>>
parse_stop_token_seqs(const OrderedJson &body, const Tokenizer &tokenizer) {
  std::vector<std::vector<std::int32_t>> seqs;
  if (!body.is_object()) {
    return seqs;
  }
  std::vector<std::string> stop_strings;
  auto collect_stop_field = [&](const char *key) {
    const auto it = body.find(key);
    if (it == body.end() || it->is_null()) {
      return;
    }
    if (it->is_string()) {
      const auto &s = it->get_ref<const std::string &>();
      if (!s.empty()) {
        stop_strings.push_back(s);
      }
    } else if (it->is_array()) {
      for (const auto &item : *it) {
        if (item.is_string()) {
          const auto &s = item.get_ref<const std::string &>();
          if (!s.empty()) {
            stop_strings.push_back(s);
          }
        }
      }
    }
  };
  collect_stop_field("stop");
  collect_stop_field("stop_sequences");

  EncodeOptions enc_opts;
  enc_opts.parse_added_tokens = true;
  for (const auto &s : stop_strings) {
    const auto ids = tokenizer.encode(s, enc_opts);
    if (ids.empty()) {
      continue;
    }
    std::vector<std::int32_t> seq(ids.begin(), ids.end());
    if (std::find(seqs.begin(), seqs.end(), seq) == seqs.end()) {
      seqs.push_back(std::move(seq));
    }
  }
  if (const auto tid_it = body.find("stop_token_ids");
      tid_it != body.end() && tid_it->is_array()) {
    for (const auto &item : *tid_it) {
      if (item.is_number_integer()) {
        const auto v = item.get<std::int64_t>();
        if (v >= 0 && v <= std::numeric_limits<std::int32_t>::max() &&
            tokenizer.is_valid_token(static_cast<int>(v))) {
          std::vector<std::int32_t> seq{static_cast<std::int32_t>(v)};
          if (std::find(seqs.begin(), seqs.end(), seq) == seqs.end()) {
            seqs.push_back(std::move(seq));
          }
        }
      }
    }
  }
  return seqs;
}

std::uint64_t compute_first_non_system_msg_fp(const OrderedJson &msgs) noexcept {
  if (!msgs.is_array()) {
    return 0ULL;
  }
  for (const auto &m : msgs) {
    if (m.is_object() && m.value("role", "") != "system" &&
        m.value("role", "") != "developer") {
      return hash_ordered_json_64(m);
    }
  }
  return 0ULL;
}

std::uint64_t mix_u64(std::uint64_t x) noexcept {
  x ^= x >> 30U;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27U;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31U;
  return x != 0ULL ? x : 1ULL;
}

std::uint64_t hash_token_span(std::span<const std::int32_t> toks,
                              std::uint64_t seed = 0xcbf29ce484222325ULL) noexcept {
  std::uint64_t h = seed;
  for (const std::int32_t t : toks) {
    h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(t));
    h *= 0x100000001b3ULL;
  }
  return mix_u64(h);
}

struct TokenInferredPlan {
  std::vector<PrefixCheckpointTarget> checkpoints;
  bool prompt_opens_think = false;
  std::uint64_t sys_sig_hash = 1ULL;
  std::uint64_t first_turn_fp = 0ULL;
};

TokenInferredPlan infer_plan_from_raw_tokens(
    std::span<const std::int32_t> tokens, const Tokenizer &tokenizer,
    const ChatTemplate *chat_template, bool suppress_thinking,
    bool tools_pinned, bool system_pinned) {
  TokenInferredPlan out;
  if (tokens.empty()) {
    return out;
  }

  const auto [think_start_ids, think_end_ids] =
      resolve_model_think_token_seqs(tokenizer, chat_template);
  if (const int marker = find_last_think_marker(
          tokens, think_start_ids, think_end_ids);
      marker >= 0) {
    out.prompt_opens_think = (marker == 1);
  }

  const auto im_start = tokenizer.lookup_token_id("<|im_start|>");
  const auto im_end = tokenizer.lookup_token_id("<|im_end|>");
  if (!im_start || !im_end) {
    out.sys_sig_hash = mix_u64(
        hash_token_span(tokens.subspan(0, std::min<std::size_t>(64U, tokens.size()))) ^
        (suppress_thinking ? 0x9e3779b97f4a7c15ULL : 0ULL));
    return out;
  }

  std::size_t start_idx = 0U;
  if (chat_template != nullptr && !chat_template->metadata().bos_token.empty()) {
    if (const auto bos =
            tokenizer.lookup_token_id(chat_template->metadata().bos_token);
        bos.has_value() && tokens[0] == *bos) {
      start_idx = 1U;
    }
  }

  auto role_after_im_start = [&](std::size_t idx) -> std::string {
    std::string acc;
    for (std::size_t k = idx + 1U;
         k < std::min(tokens.size(), idx + 6U) && acc.size() < 16U; ++k) {
      if (tokens[k] == *im_end || tokens[k] == *im_start) {
        break;
      }
      acc.append(safe_decode_token_bytes(tokenizer, tokens[k]));
      if (acc.find('\n') != std::string::npos) {
        break;
      }
    }
    return acc;
  };

  // 1) Detect leading <|im_start|>system...<|im_end|>\n block -> SharedPinned
  std::size_t sys_end = start_idx;
  if (start_idx < tokens.size() && tokens[start_idx] == *im_start &&
      role_after_im_start(start_idx).starts_with("system")) {
    for (std::size_t i = start_idx + 1U; i < tokens.size(); ++i) {
      if (tokens[i] == *im_end) {
        sys_end = i + 1U;
        if (sys_end < tokens.size() &&
            safe_decode_token_bytes(tokenizer, tokens[sys_end]) == "\n") {
          ++sys_end;
        }
        break;
      }
    }
    if (sys_end > start_idx && sys_end < tokens.size() &&
        (sys_end >= 256U || tools_pinned || system_pinned)) {
      out.checkpoints.push_back(PrefixCheckpointTarget{
          .token_offset = static_cast<std::uint32_t>(sys_end),
          .kind = PrefixCheckpointKind::SharedPinned,
          .pin = true,
      });
    }
  }

  out.sys_sig_hash = mix_u64(
      hash_token_span(tokens.subspan(0, sys_end)) ^
      (suppress_thinking ? 0x517cc1b727220a95ULL : 0ULL));

  // First non-system turn fingerprint for session affinity.
  if (sys_end < tokens.size() && tokens[sys_end] == *im_start) {
    std::size_t first_end = tokens.size();
    for (std::size_t i = sys_end + 1U; i < tokens.size(); ++i) {
      if (tokens[i] == *im_end) {
        first_end = i + 1U;
        break;
      }
    }
    out.first_turn_fp =
        hash_token_span(tokens.subspan(sys_end, first_end - sys_end));
  }

  // 2) Detect trailing <|im_start|>assistant\n generation prompt -> PreGenHistory
  for (std::size_t i = tokens.size(); i-- > 1U;) {
    if (tokens[i] == *im_start) {
      if (role_after_im_start(i).starts_with("assistant")) {
        if (out.checkpoints.empty() ||
            out.checkpoints.back().token_offset !=
                static_cast<std::uint32_t>(i)) {
          out.checkpoints.push_back(PrefixCheckpointTarget{
              .token_offset = static_cast<std::uint32_t>(i),
              .kind = PrefixCheckpointKind::PreGenHistory,
              .pin = false,
          });
        }
      }
      break;
    }
  }

  std::sort(out.checkpoints.begin(), out.checkpoints.end(),
            [](const PrefixCheckpointTarget &a,
               const PrefixCheckpointTarget &b) {
              return a.token_offset < b.token_offset;
            });
  return out;
}

class FfiGrammarConstraint final : public GrammarConstraint {
public:
  explicit FfiGrammarConstraint(MivGrammarCallbacks cb) noexcept : cb_(cb) {}

  FfiGrammarConstraint(const FfiGrammarConstraint &) = delete;
  FfiGrammarConstraint &operator=(const FfiGrammarConstraint &) = delete;

  ~FfiGrammarConstraint() override {
    if (cb_.destroy != nullptr) {
      cb_.destroy(cb_.ctx);
      cb_.destroy = nullptr;
      cb_.ctx = nullptr;
    }
  }

  [[nodiscard]] std::size_t mask_words() const noexcept override {
    return cb_.mask_words != nullptr ? cb_.mask_words(cb_.ctx) : 0U;
  }

  [[nodiscard]] bool is_active() const noexcept override {
    return cb_.is_active != nullptr ? cb_.is_active(cb_.ctx) : false;
  }

  [[nodiscard]] bool is_terminated() const noexcept override {
    return cb_.is_terminated != nullptr ? cb_.is_terminated(cb_.ctx) : false;
  }

  void fill_lookahead_bitmasks(
      std::span<const std::int32_t> draft_tokens,
      std::span<std::uint32_t> out_words,
      std::uint32_t &out_active_rows_bitmask) override {
    out_active_rows_bitmask = 0U;
    if (cb_.fill_lookahead_bitmasks == nullptr) {
      return;
    }
    cb_.fill_lookahead_bitmasks(
        cb_.ctx,
        draft_tokens.empty() ? nullptr : draft_tokens.data(),
        draft_tokens.size(),
        out_words.empty() ? nullptr : out_words.data(),
        out_words.size(),
        &out_active_rows_bitmask);
  }

  void accept_committed(
      std::span<const std::int32_t> committed_tokens) override {
    if (cb_.accept_committed == nullptr || committed_tokens.empty()) {
      return;
    }
    cb_.accept_committed(cb_.ctx, committed_tokens.data(),
                         committed_tokens.size());
  }

  std::size_t compute_forced_tokens(
      std::size_t max_tokens, std::uint32_t vocab_size,
      std::vector<std::uint32_t> &out_tokens) override {
    if (cb_.compute_forced_tokens == nullptr) {
      return GrammarConstraint::compute_forced_tokens(max_tokens, vocab_size,
                                                      out_tokens);
    }
    out_tokens.clear();
    if (max_tokens == 0U) {
      return 0U;
    }
    out_tokens.resize(max_tokens);
    const std::size_t n =
        cb_.compute_forced_tokens(cb_.ctx, out_tokens.data(), max_tokens);
    std::size_t keep = std::min(n, max_tokens);
    if (vocab_size > 0U) {
      for (std::size_t i = 0U; i < keep; ++i) {
        if (out_tokens[i] >= vocab_size) {
          keep = i;
          break;
        }
      }
    }
    out_tokens.resize(keep);
    return keep;
  }

private:
  MivGrammarCallbacks cb_{};
};

std::shared_ptr<GrammarConstraint>
wrap_grammar_callbacks(const MivGrammarCallbacks *grammar) {
  if (grammar == nullptr) {
    return nullptr;
  }
  if (grammar->ctx == nullptr && grammar->destroy == nullptr &&
      grammar->fill_lookahead_bitmasks == nullptr) {
    return nullptr;
  }
  return std::make_shared<FfiGrammarConstraint>(*grammar);
}

std::uint8_t map_event_kind(EventKind kind) noexcept {
  switch (kind) {
  case EventKind::started:
    return MIV_EVENT_STARTED;
  case EventKind::tokens:
    return MIV_EVENT_TOKENS;
  case EventKind::finished:
    return MIV_EVENT_FINISHED;
  case EventKind::aborted:
    return MIV_EVENT_ABORTED;
  case EventKind::failed:
    return MIV_EVENT_FAILED;
  }
  return MIV_EVENT_FAILED;
}

MivRequestStatsOut convert_request_stats(const RequestStats &st) noexcept {
  return MivRequestStatsOut{
      .prefix_restored_tokens = st.prefix_restored_tokens,
      .prefix_created_tokens = st.prefix_created_tokens,
      .slot_id = st.slot_id,
      .matched_checkpoint_kind =
          static_cast<std::uint8_t>(st.matched_checkpoint_kind),
      .prefill_tps = st.prefill_tps,
      .prefill_computed_tokens = st.prefill_computed_tokens,
      .spec_rounds = st.spec_rounds,
      .ar_steps = st.ar_steps,
      .draft_proposed = st.draft_proposed,
      .draft_accepted = st.draft_accepted,
      .draft_committed = st.draft_committed,
      .async_commits = st.async_commits,
      .packed_verify_rounds = st.packed_verify_rounds,
  };
}

struct SpecTelemetryCounters {
  // Stored in integer microseconds for lock-free atomic accumulation.
  std::atomic<std::uint64_t> spec_verify_us_total{0};
  std::atomic<std::uint64_t> spec_draft_us_total{0};
  std::atomic<std::uint64_t> spec_committed_tokens_total{0};
};

} // namespace

struct MivGatewayContext {
  ServeConfig config;
  std::shared_ptr<MultiModelHost> host;
  ProviderRegistry registry;
  PromptPreparationCache prompt_prep_cache;
  VisionPreprocessCache vision_preprocess_cache;
  MivControlPlane control_plane;
  std::shared_ptr<SpecTelemetryCounters> spec_counters =
      std::make_shared<SpecTelemetryCounters>();

  MivGatewayContext(ServeConfig cfg, std::shared_ptr<MultiModelHost> h,
                    ProviderRegistry reg)
      : config(cfg), host(std::move(h)), registry(reg), prompt_prep_cache(),
        vision_preprocess_cache(),
        control_plane(std::move(cfg), host, std::move(reg),
                      &prompt_prep_cache) {
    control_plane.set_vision_preprocess_cache_hooks(
        [this]() { return vision_preprocess_cache.stats(); },
        [this]() { return vision_preprocess_cache.clear_with_counts(); });
  }
};

struct MivStreamHandle {
  // Declared before `req_stream` so `req_stream` destructs BEFORE `model`.
  std::shared_ptr<ModelInstance> model;
  EngineRouter *router = nullptr;
  std::uint64_t request_id = 0;
  RequestStream req_stream;
  std::shared_ptr<SpecTelemetryCounters> spec_counters;
  std::atomic<bool> spec_counters_recorded{false};
  std::atomic<bool> cancelled{false};
  std::atomic<bool> soft_stopped{false};
  std::atomic<bool> push_started{false};
  std::thread push_thread;
  // Per-API-key in-flight accounting for /health `models[].clients`.
  std::unique_ptr<MivClientLease> client_lease;
  std::optional<std::uint64_t> last_prefix_restored_tokens;

  void note_event(const TokenEvent &ev) noexcept {
    if (ev.request_stats.has_value()) {
      last_prefix_restored_tokens = ev.request_stats->prefix_restored_tokens;
    }
    if (client_lease == nullptr) {
      return;
    }
    client_lease->on_tokens(ev.tokens.size());
    if (ev.kind == EventKind::finished || ev.kind == EventKind::aborted ||
        ev.kind == EventKind::failed) {
      const char *reason = ev.kind == EventKind::finished  ? "finished"
                           : ev.kind == EventKind::aborted ? "aborted"
                                                           : "failed";
      const bool has_cached =
          ev.request_stats.has_value() || last_prefix_restored_tokens.has_value();
      const std::uint64_t cached =
          ev.request_stats.has_value()
              ? ev.request_stats->prefix_restored_tokens
              : last_prefix_restored_tokens.value_or(0ULL);
      client_lease->finish(reason, has_cached, cached);
    }
  }

  MivStreamHandle(std::shared_ptr<ModelInstance> mdl, RequestStream stream,
                  std::shared_ptr<SpecTelemetryCounters> counters = {})
      : model(std::move(mdl)),
        router(model != nullptr ? model->router.get() : nullptr),
        request_id(stream.request_id()), req_stream(std::move(stream)),
        spec_counters(std::move(counters)) {}

  void record_terminal_stats(const TokenEvent &ev) noexcept {
    if (!ev.request_stats.has_value() || spec_counters == nullptr) {
      return;
    }
    const bool is_terminal =
        (ev.kind == EventKind::finished || ev.kind == EventKind::aborted ||
         ev.kind == EventKind::failed);
    if (!is_terminal) {
      return;
    }
    if (spec_counters_recorded.exchange(true, std::memory_order_acq_rel)) {
      return;
    }
    const auto &st = *ev.request_stats;
    if (st.verify_wall_ms > 0.0 && std::isfinite(st.verify_wall_ms)) {
      const auto us = static_cast<std::uint64_t>(
          std::llround(st.verify_wall_ms * 1000.0));
      spec_counters->spec_verify_us_total.fetch_add(us,
                                                    std::memory_order_relaxed);
    }
    if (st.draft_wall_ms > 0.0 && std::isfinite(st.draft_wall_ms)) {
      const auto us = static_cast<std::uint64_t>(
          std::llround(st.draft_wall_ms * 1000.0));
      spec_counters->spec_draft_us_total.fetch_add(us,
                                                   std::memory_order_relaxed);
    }
    if (st.draft_committed > 0U) {
      spec_counters->spec_committed_tokens_total.fetch_add(
          st.draft_committed, std::memory_order_relaxed);
    }
  }

  ~MivStreamHandle() {
    if (push_thread.joinable()) {
      if (!soft_stopped.load(std::memory_order_acquire) && router != nullptr &&
          request_id != 0) {
        (void)router->cancel(request_id);
      }
      push_thread.join();
    }
    if (soft_stopped.load(std::memory_order_acquire)) {
      (void)req_stream.stop_generation();
    }
  }
};

namespace omlx::m5::serve {

MivGatewayContext *miv_gateway_context_create_cpp(
    ServeConfig config, std::shared_ptr<MultiModelHost> host) {
  return new MivGatewayContext(std::move(config), std::move(host),
                               ProviderRegistry{});
}

MivGatewayContext *miv_gateway_context_create_cpp(
    ServeConfig config, std::shared_ptr<MultiModelHost> host,
    ProviderRegistry registry) {
  return new MivGatewayContext(std::move(config), std::move(host),
                               std::move(registry));
}

} // namespace omlx::m5::serve

namespace {

struct PreparedChatInternal {
  std::shared_ptr<ModelInstance> model;
  RequestPriority priority = RequestPriority::Normal;
  PreparedPromptPlan prompt_plan;
  SamplingSpec sampling;
  std::optional<PromptLookupMode> prompt_lookup;
  std::optional<ThinkingBudget> thinking_budget;
  std::vector<std::vector<std::int32_t>> stop_token_seqs;
  std::int32_t max_new_tokens = 1;
  std::int32_t clamped_max_tokens = -1;
  std::int32_t clamped_top_k = -1;
  std::uint32_t media_stripped_count = 0;
  std::shared_ptr<const VisionRequestInput> vision_input;
  RequestIntentProfile intent;
  std::string supersede_key;
};

PreparedChatInternal prepare_chat_internal(MivGatewayContext &ctx,
                                           const MivChatRequestParams &params,
                                           bool header_only_vision = false,
                                           bool count_only = false) {
  const std::string_view req_model =
      sv_from_c(params.model_id, params.model_id_len);
  const std::string_view req_path =
      sv_from_c(params.request_path, params.request_path_len);
  const auto get_header = make_header_lookup(params.headers, params.headers_count);

  auto check_cancel = [&]() {
    if (params.is_cancelled != nullptr &&
        params.is_cancelled(params.cancel_ctx)) {
      throw RequestCancelledException();
    }
  };
  check_cancel();

  OrderedJson body = OrderedJson::object();
  const std::string_view raw_body_sv =
      sv_from_c(params.raw_body_json, params.raw_body_json_len);
  if (!raw_body_sv.empty()) {
    try {
      body = OrderedJson::parse(raw_body_sv);
    } catch (const std::exception &err) {
      throw BridgeHttpError(400, "invalid_request_error", "invalid_json", {},
                            std::string("Invalid JSON body: ") + err.what());
    }
    if (!body.is_object()) {
      throw BridgeHttpError(400, "invalid_request_error", "invalid_request", {},
                            "Request body must be a JSON object");
    }
  }

  std::string effective_req_model(req_model);
  if (effective_req_model.empty() && body.contains("model") &&
      body.at("model").is_string()) {
    effective_req_model = body.at("model").get<std::string>();
  }

  const MivResolvedModel resolved = ctx.control_plane.resolve_target_model(
      effective_req_model, req_path, get_header);
  if (resolved.model == nullptr) {
    throw BridgeHttpError(resolved.error_status, resolved.error_type,
                          resolved.error_code, {}, resolved.error_message);
  }
  const auto &target = resolved.model;
  ctx.host->touch_model_activity(target->id);
  const bool uma_under_pressure =
      ctx.host != nullptr && ctx.host->uma_arbiter() != nullptr &&
      ctx.host->uma_arbiter()->last_pressure_level() >= UmaPressureLevel::Soft;

  PreparedChatInternal out;
  out.model = target;
  out.priority = resolved.priority;

  const bool caller_explicit_thinking = has_explicit_thinking_config(body);
  const bool caller_explicit_max_tokens = has_explicit_max_tokens_config(body);
  const bool caller_had_thinking_budget =
      (body.contains("thinking_budget") &&
       !body.at("thinking_budget").is_null()) ||
      (body.contains("thinking") && body.at("thinking").is_object() &&
       ((body.at("thinking").contains("budget_tokens") &&
         !body.at("thinking").at("budget_tokens").is_null()) ||
        (body.at("thinking").contains("max_tokens") &&
         !body.at("thinking").at("max_tokens").is_null()))) ||
      (body.contains("reasoning") && body.at("reasoning").is_object() &&
       ((body.at("reasoning").contains("budget_tokens") &&
         !body.at("reasoning").at("budget_tokens").is_null()) ||
        (body.at("reasoning").contains("max_tokens") &&
         !body.at("reasoning").at("max_tokens").is_null()))) ||
      (body.contains("chat_template_kwargs") &&
       body.at("chat_template_kwargs").is_object() &&
       body.at("chat_template_kwargs").contains("thinking_budget") &&
       !body.at("chat_template_kwargs").at("thinking_budget").is_null());
  const bool omitted_temp_candidate = is_omitted_thinking_temperature_candidate(
      body, target->generation_defaults, target->chat_template.get());

  apply_generation_defaults_ordered(body, target->generation_defaults,
                                    target->chat_template.get());

  bool stream_flag = false;
  if (body.contains("stream") && body.at("stream").is_boolean()) {
    stream_flag = body.at("stream").get<bool>();
  }

  const auto samp_res =
      resolve_sampling_spec(body, ctx.config.clamp_sampling_params);
  out.sampling = samp_res.spec;
  if (samp_res.clamped_top_k.has_value()) {
    out.clamped_top_k = *samp_res.clamped_top_k;
  }
  out.prompt_lookup = parse_optional_prompt_lookup(body);
  out.stop_token_seqs = parse_stop_token_seqs(body, *target->tokenizer);

  OrderedJson extra_kwargs = OrderedJson::object();
  const std::string_view explicit_kwargs_sv =
      sv_from_c(params.template_kwargs_json, params.template_kwargs_json_len);
  if (!explicit_kwargs_sv.empty()) {
    auto parsed_kw = OrderedJson::parse(explicit_kwargs_sv);
    if (parsed_kw.is_object()) {
      extra_kwargs = std::move(parsed_kw);
    }
  } else if (body.contains("chat_template_kwargs") &&
             !body.at("chat_template_kwargs").is_null()) {
    if (!body.at("chat_template_kwargs").is_object()) {
      throw std::invalid_argument("chat_template_kwargs must be an object");
    }
    extra_kwargs = body.at("chat_template_kwargs");
  }

  OrderedJson normalized_msgs = OrderedJson::array();
  std::vector<std::size_t> cache_indices;
  bool system_pinned = params.system_pinned;
  bool tools_pinned = params.tools_pinned;

  VisionRequestInput extracted_vision;
  std::vector<std::string> vision_markers;

  const std::string_view extra_inst_sv =
      sv_from_c(params.extra_instructions, params.extra_instructions_len);
  const std::string_view explicit_msgs_sv =
      sv_from_c(params.messages_json, params.messages_json_len);
  if (!explicit_msgs_sv.empty()) {
    normalized_msgs = OrderedJson::parse(explicit_msgs_sv);
    if (!normalized_msgs.is_array() ||
        (normalized_msgs.empty() && is_ascii_whitespace_only(extra_inst_sv))) {
      throw BridgeHttpError(400, "invalid_request_error", "missing_messages",
                            "messages",
                            "messages must be a non-empty JSON array");
    }
    out.media_stripped_count =
        target->vision_enabled
            ? extract_vision_images_with_placeholders(
                  normalized_msgs, target->vision_config,
                  target->vision_max_pixels,
                  ctx.config.unsupported_media_policy, extracted_vision,
                  vision_markers, &ctx.vision_preprocess_cache,
                  header_only_vision, uma_under_pressure)
            : sanitize_messages_for_text_only_model(
                  normalized_msgs, ctx.config.unsupported_media_policy);
    if (params.cache_control_msg_indices != nullptr &&
        params.cache_control_msg_indices_len > 0U) {
      cache_indices.reserve(params.cache_control_msg_indices_len);
      for (std::size_t i = 0; i < params.cache_control_msg_indices_len; ++i) {
        cache_indices.push_back(params.cache_control_msg_indices[i]);
      }
    }
    if (!is_ascii_whitespace_only(extra_inst_sv)) {
      OrderedJson with_inst = OrderedJson::array();
      with_inst.push_back(OrderedJson{{"role", "system"},
                                      {"content", std::string(extra_inst_sv)}});
      for (auto &m : normalized_msgs) {
        with_inst.push_back(std::move(m));
      }
      for (std::size_t &idx : cache_indices) {
        ++idx;
      }
      normalized_msgs = std::move(with_inst);
    }
  } else if (params.is_anthropic) {
    if (body.contains("messages")) {
      out.media_stripped_count =
          target->vision_enabled
              ? extract_vision_images_with_placeholders(
                    body.at("messages"), target->vision_config,
                    target->vision_max_pixels,
                    ctx.config.unsupported_media_policy, extracted_vision,
                    vision_markers, &ctx.vision_preprocess_cache,
                    header_only_vision, uma_under_pressure)
              : sanitize_messages_for_text_only_model(
                    body.at("messages"), ctx.config.unsupported_media_policy);
    }
    auto conv = convert_anthropic_messages_to_openai(body);
    normalized_msgs = std::move(conv.messages);
    cache_indices = std::move(conv.cache_control_msg_indices);
    system_pinned = system_pinned || conv.system_pinned;
  } else {
    if (!body.contains("messages") || !body.at("messages").is_array() ||
        body.at("messages").empty()) {
      throw BridgeHttpError(400, "invalid_request_error", "missing_messages",
                            "messages",
                            "messages must be a non-empty JSON array");
    }
    out.media_stripped_count =
        target->vision_enabled
            ? extract_vision_images_with_placeholders(
                  body.at("messages"), target->vision_config,
                  target->vision_max_pixels,
                  ctx.config.unsupported_media_policy, extracted_vision,
                  vision_markers, &ctx.vision_preprocess_cache,
                  header_only_vision, uma_under_pressure)
            : sanitize_messages_for_text_only_model(
                  body.at("messages"), ctx.config.unsupported_media_policy);
    normalized_msgs = body.at("messages");
  }

  const bool is_anthropic_req =
      params.is_anthropic ||
      (req_path.find("/messages") != std::string_view::npos);
  const bool req_continue_final =
      (body.contains("continue_final_message") &&
       body.at("continue_final_message").is_boolean() &&
       body.at("continue_final_message").get<bool>()) ||
      (extra_kwargs.contains("continue_final_message") &&
       extra_kwargs.at("continue_final_message").is_boolean() &&
       extra_kwargs.at("continue_final_message").get<bool>());
  bool effective_continue_final = false;
  normalized_msgs = repair_messages_for_template(
      normalized_msgs, target->chat_template.get(), req_continue_final,
      is_anthropic_req, &effective_continue_final, &cache_indices);
  if (normalized_msgs.empty()) {
    throw BridgeHttpError(400, "invalid_request_error", "missing_messages",
                          "messages",
                          "messages must be a non-empty JSON array");
  }
  if (effective_continue_final) {
    extra_kwargs["continue_final_message"] = true;
  } else {
    extra_kwargs.erase("continue_final_message");
  }

  const std::string_view schema_hint_sv =
      sv_from_c(params.schema_hint, params.schema_hint_len);
  if (params.best_effort_json) {
    append_best_effort_json_hint(normalized_msgs, true, schema_hint_sv);
  }

  bool tools_enabled = true;
  std::string forced_tool_name;
  if (params.is_anthropic) {
    if (body.contains("tool_choice") && body.at("tool_choice").is_object()) {
      const std::string tct = body.at("tool_choice").value("type", "");
      if (tct == "none") {
        tools_enabled = false;
      } else if (tct == "tool") {
        forced_tool_name = body.at("tool_choice").value("name", "");
      }
    }
  } else if (const auto tc_it = body.find("tool_choice");
             tc_it != body.end() && !tc_it->is_null()) {
    if (tc_it->is_string() && *tc_it == "none") {
      tools_enabled = false;
    } else if (tc_it->is_object()) {
      if (tc_it->contains("function") && tc_it->at("function").is_object()) {
        forced_tool_name = tc_it->at("function").value("name", "");
      } else if (tc_it->value("type", "") == "function" &&
                 tc_it->contains("name") && tc_it->at("name").is_string()) {
        forced_tool_name = tc_it->at("name").get<std::string>();
      }
      if (!forced_tool_name.empty()) {
        const auto ns = tc_it->find("namespace");
        if (ns != tc_it->end() && ns->is_string() && !ns->get_ref<const std::string &>().empty()) {
          forced_tool_name = ns->get<std::string>() + "." + forced_tool_name;
        }
      }
    }
  }

  OrderedJson tools;
  const std::string_view explicit_tools_sv =
      sv_from_c(params.tools_json, params.tools_json_len);
  if (!tools_enabled) {
    tools = OrderedJson();
  } else if (!explicit_tools_sv.empty()) {
    const auto parsed_tools = OrderedJson::parse(explicit_tools_sv);
    if (parsed_tools.is_array() && !parsed_tools.empty()) {
      tools = parsed_tools;
    }
  } else if (params.is_anthropic) {
    bool anth_tools_pinned = false;
    tools = convert_anthropic_tools_to_openai(body, anth_tools_pinned,
                                              forced_tool_name);
    tools_pinned = tools_pinned || anth_tools_pinned;
  } else if (body.contains("tools") && !body.at("tools").is_null()) {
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

  if (tools_enabled && params.merge_mcp_tools && forced_tool_name.empty()) {
    ctx.control_plane.merge_cached_mcp_tools_openai(tools);
  }

  const bool caller_had_explicit_budget =
      caller_had_thinking_budget ||
      (extra_kwargs.contains("thinking_budget") &&
       !extra_kwargs.at("thinking_budget").is_null());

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
        if (th.contains("budget_tokens") && !th.at("budget_tokens").is_null()) {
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
  if (body.contains("output_config") && body.at("output_config").is_object()) {
    const auto &oc = body.at("output_config");
    if (oc.contains("effort") && !oc.at("effort").is_null()) {
      extra_kwargs["reasoning_effort"] = oc.at("effort");
    }
  }

  const ThinkingCapabilities thinking_caps = resolve_model_thinking_capabilities(
      target->chat_template.get(), target->tokenizer.get());
  if (extra_kwargs.contains("enable_thinking") &&
      extra_kwargs.at("enable_thinking").is_boolean() &&
      !extra_kwargs.at("enable_thinking").get<bool>()) {
    extra_kwargs.erase("reasoning_effort");
    if (!caller_had_explicit_budget) {
      body.erase("thinking_budget");
    }
  }
  std::optional<std::int32_t> synthesized_budget;
  std::string effective_effort;
  normalize_thinking_and_effort_kwargs(
      thinking_caps, extra_kwargs, target->thinking_effort_budgets,
      &synthesized_budget, &effective_effort);
  if (extra_kwargs.contains("enable_thinking") &&
      extra_kwargs.at("enable_thinking").is_boolean() &&
      !extra_kwargs.at("enable_thinking").get<bool>() &&
      !caller_had_explicit_budget) {
    body.erase("thinking_budget");
  }
  if (!tools_enabled) {
    extra_kwargs.erase("tools");
  }

  check_cancel();

  const bool tools_empty = !tools.is_array() || tools.empty();
  const bool structured_or_best_effort =
      params.has_structured_constraint || params.best_effort_json;
  const std::string_view unmerged_extra_inst =
      explicit_msgs_sv.empty() ? extra_inst_sv : std::string_view{};
  out.intent = classify_request_intent_prerender(
      caller_explicit_thinking, structured_or_best_effort, stream_flag,
      tools_empty, normalized_msgs, unmerged_extra_inst);
  if (out.intent.suppress_thinking) {
    apply_intent_thinking_suppression(out.intent, thinking_caps, extra_kwargs);
    synthesized_budget.reset();
    effective_effort.clear();
    body.erase("thinking_budget");
  }

  const std::uint64_t first_fp = compute_first_non_system_msg_fp(normalized_msgs);
  const ClientSessionIdentity sid_info = resolve_client_session_identity(
      get_header, body, first_fp, out.intent.kind);

  out.prompt_plan = ctx.prompt_prep_cache.prepare_chat_prompt(
      target->id, *target->chat_template, *target->tokenizer, normalized_msgs,
      tools, extra_kwargs, cache_indices, tools_pinned, system_pinned,
      sid_info.explicit_session_id,
      [&params]() {
        return params.is_cancelled != nullptr &&
               params.is_cancelled(params.cancel_ctx);
      },
      out.intent.kind);
  if (!out.prompt_plan.prompt_tokens ||
      out.prompt_plan.prompt_tokens->empty()) {
    throw std::invalid_argument("rendered prompt produced zero tokens");
  }
  if (!extracted_vision.images.empty()) {
    expand_vision_placeholders_in_plan(out.prompt_plan, extracted_vision,
                                       target->vision_config,
                                       *target->tokenizer, vision_markers);
    out.vision_input =
        std::make_shared<const VisionRequestInput>(std::move(extracted_vision));
  }
  if (sid_info.explicit_session_id.empty()) {
    const std::string inherited = get_header("x-miv-inherited-session");
    if (const auto sep = inherited.rfind('|');
        sep != std::string::npos && sep > 0U && sep + 1U < inherited.size()) {
      try {
        const auto h = std::stoull(inherited.substr(sep + 1U));
        if (h != 0ULL) {
          out.prompt_plan.session_id = inherited.substr(0U, sep);
          out.prompt_plan.session_id_hash = h;
        }
      } catch (...) {
      }
    }
  }

  const std::int32_t fallback_max_tokens =
      params.default_max_tokens > 0
          ? params.default_max_tokens
          : resolve_model_default_max_tokens(*target);
  const std::size_t prompt_len = out.prompt_plan.prompt_tokens->size();
  MaxNewTokensResolution max_tok_res;
  if (count_only) {
    const std::int32_t remaining =
        prompt_len < static_cast<std::size_t>(target->max_context)
            ? (target->max_context - static_cast<std::int32_t>(prompt_len))
            : 1;
    max_tok_res = MaxNewTokensResolution{
        .max_new_tokens = std::min(std::max<std::int32_t>(1, fallback_max_tokens),
                                   std::max<std::int32_t>(1, remaining)),
        .clamped = false,
        .remaining_context = remaining,
    };
  } else {
    max_tok_res = resolve_max_new_tokens(
        body, prompt_len, target->max_context, fallback_max_tokens,
        ctx.config.clamp_max_tokens, params.is_anthropic);
  }
  out.max_new_tokens = max_tok_res.max_new_tokens;
  if (max_tok_res.clamped) {
    out.clamped_max_tokens = out.max_new_tokens;
  }

  if (!out.intent.suppress_thinking) {
    if (!effective_effort.empty()) {
      synthesized_budget = scale_effort_budget_for_max_tokens(
          thinking_caps, effective_effort, target->thinking_effort_budgets,
          out.max_new_tokens);
    }
    out.thinking_budget = parse_thinking_budget(
        body, *target->tokenizer, *out.prompt_plan.prompt_tokens,
        synthesized_budget, target->chat_template.get());
  }
  const bool thinking_explicitly_disabled =
      (extra_kwargs.contains("enable_thinking") &&
       extra_kwargs.at("enable_thinking").is_boolean() &&
       !extra_kwargs.at("enable_thinking").get<bool>()) ||
      effective_effort == "none" || effective_effort == "off";
  const std::optional<std::int32_t> existing_budget =
      out.thinking_budget.has_value()
          ? std::optional<std::int32_t>(out.thinking_budget->budget)
          : std::nullopt;
  if (caller_had_explicit_budget || thinking_explicitly_disabled) {
    out.intent.synthesized_thinking_budget.reset();
  } else if (structured_or_best_effort && !out.intent.suppress_thinking &&
             (out.prompt_plan.prompt_opens_think ||
              out.thinking_budget.has_value() || thinking_caps.supported)) {
    out.intent.synthesized_thinking_budget = -2;
  } else {
    out.intent.synthesized_thinking_budget.reset();
  }
  finalize_request_intent_postrender(
      out.intent, caller_explicit_thinking, caller_explicit_max_tokens,
      out.prompt_plan.prompt_opens_think, out.max_new_tokens,
      max_tok_res.clamped, out.sampling.explicit_seed, existing_budget);

  if (out.intent.kind == RequestIntentKind::BoundedAuxiliary) {
    const ClientSessionIdentity aux_sid = resolve_client_session_identity(
        get_header, body, first_fp, RequestIntentKind::BoundedAuxiliary);
    std::tie(out.prompt_plan.session_id, out.prompt_plan.session_id_hash) =
        PromptPreparationCache::resolve_session_identity(
            target->id, tools, normalized_msgs, aux_sid.explicit_session_id,
            out.prompt_plan.system_tools_sig_hash,
            RequestIntentKind::BoundedAuxiliary);
  }
  if (out.intent.synthesized_thinking_budget.has_value() &&
      *out.intent.synthesized_thinking_budget >= 0) {
    if (out.thinking_budget.has_value()) {
      out.thinking_budget->budget = *out.intent.synthesized_thinking_budget;
    } else {
      const auto [start_ids, end_ids] = resolve_model_think_token_seqs(
          *target->tokenizer, target->chat_template.get());
      if (!start_ids.empty() && !end_ids.empty()) {
        out.thinking_budget = build_thinking_budget(
            *out.intent.synthesized_thinking_budget, *target->tokenizer,
            *out.prompt_plan.prompt_tokens, target->chat_template.get());
      }
    }
  } else if (max_tok_res.clamped && out.prompt_plan.prompt_opens_think &&
             out.thinking_budget.has_value()) {
    const std::int32_t cap =
        out.max_new_tokens >= 256
            ? (out.max_new_tokens - 256)
            : std::max<std::int32_t>(0, out.max_new_tokens / 2);
    out.thinking_budget->budget = std::min(out.thinking_budget->budget, cap);
  }

  out.supersede_key = build_turn_supersede_key(
      sid_info.explicit_thread_id, out.intent, sid_info.background_auxiliary,
      caller_explicit_max_tokens, out.max_new_tokens);

  const bool caller_explicit_top_k =
      body.contains("top_k") && !body.at("top_k").is_null();
  const bool has_tools_or_structured =
      (tools_enabled && !tools_empty) || structured_or_best_effort;
  apply_routed_temperature_if_omitted(
      out.sampling, omitted_temp_candidate, target->generation_defaults,
      out.intent, has_tools_or_structured, out.prompt_plan.prompt_opens_think,
      out.thinking_budget, caller_explicit_top_k);
  if (out.sampling.has_any_positive_temperature() &&
      !out.sampling.explicit_seed && out.sampling.seed == 0ULL) {
    out.sampling.seed = generate_nonzero_sampling_seed();
    out.sampling.auto_generated_seed = true;
  }

  return out;
}

void fill_prepared_out_from_chat(const PreparedChatInternal &prep,
                                 std::uint64_t request_id,
                                 MivPreparedSubmitOut *out) {
  if (out == nullptr) {
    return;
  }
  *out = MivPreparedSubmitOut{};
  out->request_id = request_id;
  out->resolved_model_id =
      alloc_c_string(prep.model->id, &out->resolved_model_id_len);
  out->prompt_tokens = alloc_i32_array(*prep.prompt_plan.prompt_tokens,
                                       &out->prompt_tokens_len);
  out->checkpoints = alloc_checkpoint_array(prep.prompt_plan.checkpoint_targets,
                                            &out->checkpoints_len);
  out->pregen_history_token_offset =
      static_cast<std::uint32_t>(prep.prompt_plan.pregen_history_token_offset);
  out->max_new_tokens = prep.max_new_tokens;
  out->clamped_max_tokens = prep.clamped_max_tokens;
  out->clamped_top_k = prep.clamped_top_k;
  out->media_stripped_count = prep.media_stripped_count;
  out->effective_temperature = prep.sampling.temperature;
  out->effective_top_p = prep.sampling.top_p;
  out->effective_min_p = prep.sampling.min_p;
  out->effective_top_k = prep.sampling.top_k;
  out->effective_seed = prep.sampling.seed;
  out->explicit_seed = prep.sampling.explicit_seed;
  out->prompt_opens_think = prep.prompt_plan.prompt_opens_think;
  out->effective_thinking_budget =
      prep.thinking_budget.has_value() ? prep.thinking_budget->budget : -1;
  out->intent_kind = static_cast<std::uint8_t>(prep.intent.kind);
  out->priority = static_cast<std::uint8_t>(prep.priority);
  out->session_id =
      alloc_c_string(prep.prompt_plan.session_id, &out->session_id_len);
  out->session_id_hash = prep.prompt_plan.session_id_hash;
  if (!prep.supersede_key.empty()) {
    out->supersede_key =
        alloc_c_string(prep.supersede_key, &out->supersede_key_len);
  }
}

} // namespace

extern "C" {

void miv_gateway_context_destroy(MivGatewayContext *ctx) noexcept {
  delete ctx;
}

void miv_bridge_stop_managed_aux(const MivGatewayContext *ctx) noexcept {
  if (ctx != nullptr) {
    ctx->control_plane.stop_managed_aux();
  }
}

void miv_bridge_set_bound_port(MivGatewayContext *ctx, int32_t port) noexcept {
  if (ctx != nullptr) {
    ctx->control_plane.set_bound_port(port);
  }
}

int32_t miv_bridge_get_bound_port(const MivGatewayContext *ctx) noexcept {
  if (ctx == nullptr) {
    return -1;
  }
  return ctx->control_plane.bound_port();
}

int32_t miv_bridge_get_server_config_json(const MivGatewayContext *ctx,
                                          char **out_json,
                                          size_t *out_len) noexcept {
  if (ctx == nullptr || out_json == nullptr) {
    return MIV_BRIDGE_ERR_INVALID_ARG;
  }
  *out_json = nullptr;
  if (out_len != nullptr) {
    *out_len = 0;
  }
  try {
    const auto &c = ctx->config;
    Json payload = {
        {"host", c.host},
        {"port", c.port},
        {"cors", c.cors},
        {"allow_empty", c.allow_empty},
        {"sse_keepalive_mode", c.sse_keepalive_mode},
        {"max_audio_upload_mb", c.max_audio_upload_mb},
        {"embedding_batch_size", c.embedding_batch_size},
        {"clamp_max_tokens", c.clamp_max_tokens},
        {"clamp_sampling_params", c.clamp_sampling_params},
        {"unsupported_media_policy",
         unsupported_media_policy_to_string(c.unsupported_media_policy)},
        {"strict_json_schema_policy",
         strict_json_schema_policy_to_string(c.strict_json_schema_policy)},
        {"primary_model_id", ctx->control_plane.primary_model_id()},
    };
    const std::string dumped = payload.dump();
    *out_json = alloc_c_string(dumped, out_len);
    return MIV_BRIDGE_OK;
  } catch (...) {
    return MIV_BRIDGE_ERR_INTERNAL;
  }
}

void miv_bridge_record_client_disconnect(MivGatewayContext *ctx,
                                         const char *route, size_t route_len,
                                         bool is_stream, const char *phase,
                                         size_t phase_len) noexcept {
  if (ctx == nullptr) {
    return;
  }
  const std::string_view r = sv_from_c(route, route_len);
  const std::string_view p = sv_from_c(phase, phase_len);
  ctx->control_plane.record_client_disconnect(
      r.empty() ? std::string_view("/v1/inference") : r, is_stream,
      p.empty() ? std::string_view("disconnect") : p);
}

void miv_bridge_log_http_access(const MivGatewayContext *ctx, const char *path,
                                size_t path_len, int32_t status) noexcept {
  if (ctx == nullptr) {
    return;
  }
  ctx->control_plane.log_http_access(sv_from_c(path, path_len), status);
}

void miv_bridge_set_responses_store_count(MivGatewayContext *ctx,
                                          uint64_t count) noexcept {
  if (ctx != nullptr) {
    ctx->control_plane.set_responses_store_count(count);
  }
}

int32_t miv_bridge_check_auth(const MivGatewayContext *ctx, const char *method,
                              size_t method_len, const char *path,
                              size_t path_len, const MivHeaderPair *headers,
                              size_t headers_count, const char *remote_addr,
                              size_t remote_addr_len,
                              MivAuthResult *out_result) noexcept {
  if (ctx == nullptr || out_result == nullptr) {
    return MIV_BRIDGE_ERR_INVALID_ARG;
  }
  *out_result = MivAuthResult{.allowed = false, .status = 500};
  try {
    const auto decision = ctx->control_plane.check_auth(
        sv_from_c(method, method_len), sv_from_c(path, path_len),
        make_header_lookup(headers, headers_count),
        sv_from_c(remote_addr, remote_addr_len));
    out_result->allowed = decision.allowed;
    out_result->status = decision.status;
    if (!decision.allowed) {
      out_result->content_type =
          alloc_c_string(decision.content_type, &out_result->content_type_len);
      out_result->body = alloc_c_string(decision.body, &out_result->body_len);
    }
    return MIV_BRIDGE_OK;
  } catch (...) {
    return MIV_BRIDGE_ERR_INTERNAL;
  }
}

void miv_auth_result_free(MivAuthResult *res) noexcept {
  if (res == nullptr) {
    return;
  }
  std::free(res->content_type);
  std::free(res->body);
  *res = MivAuthResult{};
}

int32_t miv_bridge_handle_control_route(
    MivGatewayContext *ctx, const char *method, size_t method_len,
    const char *path, size_t path_len, const char *query, size_t query_len,
    const MivHeaderPair *headers, size_t headers_count, const uint8_t *body,
    size_t body_len, const char *remote_addr, size_t remote_addr_len,
    MivControlHttpResponse *out_response) noexcept {
  if (ctx == nullptr || out_response == nullptr) {
    return MIV_BRIDGE_ERR_INVALID_ARG;
  }
  *out_response = MivControlHttpResponse{};
  try {
    MivControlRequest req;
    req.method = std::string(sv_from_c(method, method_len));
    req.path = std::string(sv_from_c(path, path_len));
    req.query = std::string(sv_from_c(query, query_len));
    req.remote_addr = std::string(sv_from_c(remote_addr, remote_addr_len));
    if (headers != nullptr && headers_count > 0U) {
      req.headers.reserve(headers_count);
      for (std::size_t i = 0; i < headers_count; ++i) {
        req.headers.push_back(MivHttpHeader{
            .name = std::string(sv_from_c(headers[i].name, headers[i].name_len)),
            .value =
                std::string(sv_from_c(headers[i].value, headers[i].value_len)),
        });
      }
    }
    if (body != nullptr && body_len > 0U) {
      req.body.assign(reinterpret_cast<const char *>(body), body_len);
    }

    auto handled = ctx->control_plane.handle_route(req);
    if (!handled.has_value()) {
      out_response->handled = false;
      return MIV_BRIDGE_OK;
    }

    if (handled->status == 200 && req.path == "/metrics" &&
        ctx->spec_counters != nullptr) {
      const double verify_ms_total =
          static_cast<double>(ctx->spec_counters->spec_verify_us_total.load(
              std::memory_order_relaxed)) /
          1000.0;
      const double draft_ms_total =
          static_cast<double>(ctx->spec_counters->spec_draft_us_total.load(
              std::memory_order_relaxed)) /
          1000.0;
      const std::uint64_t committed_total =
          ctx->spec_counters->spec_committed_tokens_total.load(
              std::memory_order_relaxed);
      std::ostringstream extra;
      extra.imbue(std::locale::classic());
      extra << std::fixed << std::setprecision(3)
            << "# HELP ninfer_metal_spec_verify_ms_total Cumulative "
               "speculative verify wall time in milliseconds.\n"
            << "# TYPE ninfer_metal_spec_verify_ms_total counter\n"
            << "ninfer_metal_spec_verify_ms_total " << verify_ms_total << "\n"
            << "# HELP ninfer_metal_spec_draft_ms_total Cumulative speculative "
               "draft wall time in milliseconds.\n"
            << "# TYPE ninfer_metal_spec_draft_ms_total counter\n"
            << "ninfer_metal_spec_draft_ms_total " << draft_ms_total << "\n"
            << "# HELP ninfer_metal_spec_committed_tokens_total Speculative "
               "committed tokens.\n"
            << "# TYPE ninfer_metal_spec_committed_tokens_total counter\n"
            << "ninfer_metal_spec_committed_tokens_total " << committed_total
            << "\n";
      extra << omlx::m5::phase_timing::prometheus_text();
      if (!handled->body.empty() && handled->body.back() != '\n') {
        handled->body.push_back('\n');
      }
      handled->body.append(extra.str());
    }

    out_response->handled = true;
    out_response->status = handled->status;
    out_response->content_type =
        alloc_c_string(handled->content_type, &out_response->content_type_len);
    out_response->body = alloc_c_string(handled->body, &out_response->body_len);
    if (!handled->headers.empty()) {
      auto *hdrs = static_cast<MivOwnedHeaderPair *>(std::calloc(
          handled->headers.size(), sizeof(MivOwnedHeaderPair)));
      if (hdrs == nullptr) {
        throw std::bad_alloc();
      }
      out_response->headers = hdrs;
      out_response->headers_count = handled->headers.size();
      for (std::size_t i = 0; i < handled->headers.size(); ++i) {
        hdrs[i].name =
            alloc_c_string(handled->headers[i].name, &hdrs[i].name_len);
        hdrs[i].value =
            alloc_c_string(handled->headers[i].value, &hdrs[i].value_len);
      }
    }
    return MIV_BRIDGE_OK;
  } catch (...) {
    miv_control_http_response_free(out_response);
    return MIV_BRIDGE_ERR_INTERNAL;
  }
}

void miv_control_http_response_free(MivControlHttpResponse *resp) noexcept {
  if (resp == nullptr) {
    return;
  }
  std::free(resp->content_type);
  std::free(resp->body);
  if (resp->headers != nullptr) {
    for (std::size_t i = 0; i < resp->headers_count; ++i) {
      std::free(resp->headers[i].name);
      std::free(resp->headers[i].value);
    }
    std::free(resp->headers);
  }
  *resp = MivControlHttpResponse{};
}

bool miv_bridge_get_dashboard_asset(const char *path, size_t path_len,
                                    MivDashboardAssetView *out_asset) noexcept {
  if (out_asset == nullptr) {
    return false;
  }
  const auto asset =
      MivControlPlane::get_dashboard_asset(sv_from_c(path, path_len));
  if (!asset.found) {
    *out_asset = MivDashboardAssetView{};
    return false;
  }
  *out_asset = MivDashboardAssetView{
      .found = true,
      .data = reinterpret_cast<const uint8_t *>(asset.data),
      .data_len = asset.size,
      .content_type = asset.content_type,
      .is_dashboard_index = asset.is_dashboard_index,
      .csp_header = asset.csp_header,
  };
  return true;
}

int32_t miv_bridge_get_aux_upstream(
    MivGatewayContext *ctx, bool spawn_on_demand,
    MivAuxUpstreamResult *out_upstream) noexcept {
  if (ctx == nullptr || out_upstream == nullptr) {
    return MIV_BRIDGE_ERR_INVALID_ARG;
  }
  *out_upstream = MivAuxUpstreamResult{};
  try {
    const auto info = ctx->control_plane.get_aux_upstream(spawn_on_demand);
    out_upstream->available = info.available;
    out_upstream->base_url =
        alloc_c_string(info.base_url, &out_upstream->base_url_len);
    out_upstream->host = alloc_c_string(info.host, &out_upstream->host_len);
    out_upstream->port = info.port;
    out_upstream->token = alloc_c_string(info.token, &out_upstream->token_len);
    out_upstream->max_audio_upload_mb = info.max_audio_upload_mb;
    out_upstream->embedding_batch_size = info.embedding_batch_size;
    out_upstream->mcp_expose_tools = info.mcp_expose_tools;
    out_upstream->markitdown_enabled = info.markitdown_enabled;
    out_upstream->markitdown_expose_model = info.markitdown_expose_model;
    return MIV_BRIDGE_OK;
  } catch (...) {
    miv_aux_upstream_result_free(out_upstream);
    return MIV_BRIDGE_ERR_INTERNAL;
  }
}

void miv_aux_upstream_result_free(MivAuxUpstreamResult *res) noexcept {
  if (res == nullptr) {
    return;
  }
  std::free(res->base_url);
  std::free(res->host);
  std::free(res->token);
  *res = MivAuxUpstreamResult{};
}

int32_t miv_bridge_get_merged_mcp_tools_json(
    const MivGatewayContext *ctx, const char *existing_tools_json,
    size_t existing_tools_json_len, char **out_json, size_t *out_len) noexcept {
  if (ctx == nullptr || out_json == nullptr) {
    return MIV_BRIDGE_ERR_INVALID_ARG;
  }
  *out_json = nullptr;
  if (out_len != nullptr) {
    *out_len = 0;
  }
  try {
    const std::string merged = ctx->control_plane.get_merged_mcp_tools_json(
        sv_from_c(existing_tools_json, existing_tools_json_len));
    *out_json = alloc_c_string(merged, out_len);
    return MIV_BRIDGE_OK;
  } catch (...) {
    return MIV_BRIDGE_ERR_INTERNAL;
  }
}

bool miv_bridge_is_anthropic_web_search_request(
    const char *raw_body_json, size_t raw_body_json_len) noexcept {
  try {
    const std::string_view sv = sv_from_c(raw_body_json, raw_body_json_len);
    if (sv.empty()) {
      return false;
    }
    const auto body = OrderedJson::parse(sv, nullptr, false);
    if (!body.is_object() || !body.contains("tools") ||
        !body.at("tools").is_array() || !body.contains("messages") ||
        !body.at("messages").is_array()) {
      return false;
    }
    bool has_ws_tool = false;
    for (const auto &t : body.at("tools")) {
      if (!t.is_object()) continue;
      const std::string ttype = t.value("type", "");
      const std::string tname = t.value("name", "");
      if (ttype.starts_with("web_search") || tname == "web_search") {
        has_ws_tool = true;
        break;
      }
    }
    if (!has_ws_tool) {
      return false;
    }
    for (const auto &msg : body.at("messages")) {
      if (!msg.is_object() || msg.value("role", "") != "user" ||
          !msg.contains("content")) {
        continue;
      }
      const auto &c = msg.at("content");
      if (c.is_string()) {
        if (c.get_ref<const std::string &>().find(
                "Perform a web search for the query:") != std::string::npos) {
          return true;
        }
      } else if (c.is_array()) {
        for (const auto &blk : c) {
          if (blk.is_object() && blk.value("type", "") == "text" &&
              blk.value("text", "").find(
                  "Perform a web search for the query:") != std::string::npos) {
            return true;
          }
        }
      }
    }
    return false;
  } catch (...) {
    return false;
  }
}

uint64_t miv_bridge_models_generation(const MivGatewayContext *ctx) noexcept {
  if (ctx == nullptr || ctx->host == nullptr) {
    return 0ULL;
  }
  return ctx->host->models_generation();
}

int32_t miv_bridge_list_loaded_models_metadata_json(
    MivGatewayContext *ctx, char **out_json, size_t *out_len) noexcept {
  if (ctx == nullptr || out_json == nullptr) {
    return MIV_BRIDGE_ERR_INVALID_ARG;
  }
  *out_json = nullptr;
  if (out_len != nullptr) {
    *out_len = 0;
  }
  try {
    Json arr = Json::array();
    for (const auto &m : ctx->host->models()) {
      if (m == nullptr) continue;
      Json model_obj = ctx->control_plane.build_model_object(*m);

      std::filesystem::path model_dir;
      if (!m->source_config.model_dir.empty()) {
        model_dir = expand_user_path(m->source_config.model_dir);
      } else if (m->chat_template != nullptr &&
                 !m->chat_template->metadata().source_name.empty()) {
        std::error_code ec;
        const std::filesystem::path sn(m->chat_template->metadata().source_name);
        if (std::filesystem::is_regular_file(sn, ec)) {
          model_dir = sn.parent_path();
          if (model_dir.filename() == "tokenizer-compat") {
            model_dir = model_dir.parent_path();
          }
        }
      }
      std::string tokenizer_path;
      if (!model_dir.empty()) {
        std::error_code ec;
        const auto tp = model_dir / "tokenizer.json";
        if (std::filesystem::is_regular_file(tp, ec)) {
          tokenizer_path = tp.string();
        } else {
          const auto compat_tp =
              model_dir / "tokenizer-compat" / "tokenizer.json";
          if (std::filesystem::is_regular_file(compat_tp, ec)) {
            tokenizer_path = compat_tp.string();
          }
        }
      }

      const ChatTemplateMetadata empty_meta;
      const ChatTemplateMetadata &meta =
          m->chat_template != nullptr ? m->chat_template->metadata() : empty_meta;
      const ThinkingCapabilities caps = resolve_model_thinking_capabilities(
          m->chat_template.get(), m->tokenizer.get());

      std::string config_model_type = meta.config_model_type;
      if (config_model_type.empty() && !model_dir.empty()) {
        std::error_code ec;
        const auto cfg_path = model_dir / "config.json";
        if (std::filesystem::is_regular_file(cfg_path, ec)) {
          std::ifstream cfg_in(cfg_path);
          if (cfg_in) {
            const Json cfg_json = Json::parse(cfg_in, nullptr, false);
            if (cfg_json.is_object()) {
              if (cfg_json.contains("model_type") &&
                  cfg_json.at("model_type").is_string()) {
                config_model_type =
                    cfg_json.at("model_type").get<std::string>();
              } else if (cfg_json.contains("text_config") &&
                         cfg_json.at("text_config").is_object() &&
                         cfg_json.at("text_config").contains("model_type") &&
                         cfg_json.at("text_config").at("model_type").is_string()) {
                config_model_type = cfg_json.at("text_config")
                                        .at("model_type")
                                        .get<std::string>();
              }
            }
          }
        }
      }

      std::string mt = trim_and_lower_ascii(config_model_type);
      for (char &ch : mt) {
        if (ch == '-') {
          ch = '_';
        }
      }
      const std::string &tmpl = meta.template_source;

      std::string tool_parser;
      if (mt.starts_with("muse_glimmer") ||
          tmpl.find("<atem:function_calls>") != std::string::npos ||
          tmpl.find("to=self<|message|>") != std::string::npos) {
        tool_parser = "muse";
      } else if (mt.starts_with("deepseek_v41") || meta.uses_deepseek_v41_dsml) {
        tool_parser = "deepseek_v41";
      } else if (tmpl.find("｜DSML｜") != std::string::npos ||
                 tmpl.find("|DSML|") != std::string::npos) {
        tool_parser = mt.starts_with("deepseek_v4") ? "deepseek_v4"
                                                    : "deepseek_v32";
      } else if (tmpl.find("｜tool▁calls▁begin｜") != std::string::npos ||
                 tmpl.find("<｜tool▁call▁begin｜>") != std::string::npos ||
                 mt.starts_with("deepseek")) {
        tool_parser = "deepseek_v3";
      } else if (tmpl.find("<arg_key>") != std::string::npos ||
                 mt.starts_with("glm4") || mt.starts_with("glm_4") ||
                 mt.starts_with("glm5") || mt.starts_with("glm_5")) {
        tool_parser = (mt.find("45") != std::string::npos ||
                       mt.find("4_5") != std::string::npos)
                          ? "glm45_moe"
                          : "glm47_moe";
      } else if (tmpl.find("[TOOL_CALLS]") != std::string::npos ||
                 mt.starts_with("mistral") || mt.starts_with("devstral") ||
                 mt.starts_with("mixtral") || mt.starts_with("pixtral")) {
        tool_parser = "mistral";
      } else if (mt.starts_with("minimax_m3") ||
                 tmpl.find("]~b]") != std::string::npos) {
        tool_parser = "minimax_m3";
      } else if (tmpl.find("<invoke name=") != std::string::npos ||
                 tmpl.find("minimax:tool_call") != std::string::npos ||
                 mt.starts_with("minimax")) {
        tool_parser = "minimax_m2";
      } else if (mt.starts_with("kimi_k3")) {
        tool_parser = "kimi_k3";
      } else if (tmpl.find("<|tool_calls_section_begin|>") !=
                     std::string::npos ||
                 mt.starts_with("kimi") || mt == "k2_horizon") {
        tool_parser = "kimik2";
      } else if (tmpl.find("<|tool_call>call:") != std::string::npos ||
                 tmpl.find("<|tool_call>") != std::string::npos ||
                 mt.starts_with("gemma4")) {
        tool_parser = "gemma4";
      } else if (mt.starts_with("gpt_oss") ||
                 (tmpl.find("<|channel|>") != std::string::npos &&
                  tmpl.find("<|start|>") != std::string::npos)) {
        tool_parser = "harmony";
      } else if (tmpl.find("<|tool_call_start|>") != std::string::npos) {
        tool_parser = "hermes";
      } else if (tmpl.find("<|python_tag|>") != std::string::npos) {
        tool_parser = (tmpl.find("[func_name") != std::string::npos ||
                       mt.find("pythonic") != std::string::npos ||
                       mt.starts_with("llama4"))
                          ? "pythonic"
                          : "llama";
      } else if (mt.starts_with("llama") &&
                 tmpl.find("<function=") == std::string::npos &&
                 tmpl.find("<tool_call>") == std::string::npos) {
        tool_parser = mt.starts_with("llama4") ? "pythonic" : "llama";
      } else {
        tool_parser = meta.uses_qwen_xml_tools ? "qwen3_coder" : "qwen25";
      }

      Json reasoning_parser = nullptr;
      if (mt.starts_with("muse_glimmer") ||
          tmpl.find("<atem:function_calls>") != std::string::npos ||
          tmpl.find("to=self<|message|>") != std::string::npos) {
        reasoning_parser = "muse";
      } else if (mt.starts_with("deepseek_v41") || meta.uses_deepseek_v41_dsml) {
        reasoning_parser = "deepseek_v41";
      } else if (mt.starts_with("deepseek_v4")) {
        reasoning_parser = "deepseek_v4";
      } else if (mt.starts_with("deepseek_r1")) {
        reasoning_parser = "deepseek_r1";
      } else if (mt.starts_with("kimi_k3")) {
        reasoning_parser = "kimi_k3";
      } else if (tmpl.find("◁think▷") != std::string::npos) {
        reasoning_parser = "kimi";
      } else if (tmpl.find("<|START_THINKING|>") != std::string::npos) {
        reasoning_parser = "cohere_cmd";
      } else if (tmpl.find("<|content_thinking|>") != std::string::npos ||
                 mt.starts_with("inkling")) {
        reasoning_parser = "inkling";
      } else if (mt.starts_with("hy_v4")) {
        reasoning_parser = "hy_v4";
      } else if ((mt.starts_with("glm4") || mt.starts_with("glm_4") ||
                  mt.starts_with("glm5") || mt.starts_with("glm_5")) &&
                 (caps.supported || caps.supports_thinking_budget)) {
        reasoning_parser = "glm45";
      } else if (mt.starts_with("gpt_oss") ||
                 (tmpl.find("<|channel|>") != std::string::npos &&
                  tmpl.find("<|start|>") != std::string::npos)) {
        reasoning_parser = "harmony";
      } else if (mt.starts_with("minimax") &&
                 tmpl.find("<mm:think>") == std::string::npos &&
                 (caps.supported || caps.supports_thinking_budget ||
                  tmpl.find("<think>") != std::string::npos)) {
        reasoning_parser = "minimax";
      } else if (caps.supported || caps.supports_thinking_budget ||
                 tmpl.find("<think>") != std::string::npos ||
                 tmpl.find("<mm:think>") != std::string::npos ||
                 tmpl.find("<think:opensource>") != std::string::npos ||
                 tmpl.find("<|channel>thought") != std::string::npos ||
                 tmpl.find("<seed:think>") != std::string::npos ||
                 tmpl.find("<|thought|>") != std::string::npos ||
                 tmpl.find("<thought>") != std::string::npos) {
        reasoning_parser = "qwen3";
      }

      Json aliases = Json::array();
      if (!m->api_alias.empty() && m->api_alias != m->id) {
        aliases.push_back(m->api_alias);
      }

      Json entry = {
          {"instance_id", m->instance_id},
          {"id", m->id},
          {"alias", m->api_alias},
          {"aliases", std::move(aliases)},
          {"model_type", config_model_type},
          {"model_dir", model_dir.string()},
          {"tokenizer_path", tokenizer_path},
          {"chat_template_source", meta.source_name},
          {"chat_template_content_format", meta.openai_content ? "openai" : "string"},
          {"thinking_toggle", !caps.supported || meta.thinking_key_name.empty()
                                  ? "none"
                                  : caps.default_enabled ? "default_on" : "default_off"},
          {"thinking_key_name", meta.thinking_key_name.empty()
                                    ? Json(nullptr) : Json(meta.thinking_key_name)},
          {"think_in_prefill", meta.think_in_prefill},
          {"think_open_tag", meta.think_open_tag},
          {"think_close_tag", meta.think_close_tag},
          {"native_reasoning_effort_values", meta.native_reasoning_effort_values},
          {"native_reasoning_effort_off_values", meta.native_reasoning_effort_off_values},
          {"max_context", model_obj.at("max_context")},
          {"max_output_tokens", model_obj.at("max_output_tokens")},
          {"max_concurrency", model_obj.at("max_concurrency")},
          {"native_max_position_embeddings",
           model_obj.at("native_max_position_embeddings")},
          {"vocab_size",
           m->tokenizer != nullptr ? m->tokenizer->vocab_size() : 0U},
          {"bos_token", meta.bos_token},
          {"eos_token", meta.eos_token},
          {"eos_token_ids", meta.eos_token_ids},
          {"generation_defaults", m->generation_defaults},
          {"generation_sampling_defaults", meta.generation_sampling_defaults},
          {"thinking_effort_budgets", m->thinking_effort_budgets},
          {"thinking", model_obj.at("capabilities").at("thinking")},
          {"reasoning_efforts", caps.reasoning_effort.levels},
          {"reasoning_parser", std::move(reasoning_parser)},
          {"tool_parser", std::move(tool_parser)},
          {"capabilities", model_obj.at("capabilities")},
      };
      arr.push_back(std::move(entry));
    }
    const std::string dumped = arr.dump();
    *out_json = alloc_c_string(dumped, out_len);
    return MIV_BRIDGE_OK;
  } catch (...) {
    return MIV_BRIDGE_ERR_INTERNAL;
  }
}

int32_t miv_bridge_resolve_model(
    const MivGatewayContext *ctx, const char *requested_model,
    size_t requested_model_len, const char *request_path,
    size_t request_path_len, const MivHeaderPair *headers,
    size_t headers_count, char **out_resolved_id, size_t *out_resolved_id_len,
    uint8_t *out_priority, MivStructuredErrorOut *out_error) noexcept {
  if (ctx == nullptr || out_resolved_id == nullptr) {
    return MIV_BRIDGE_ERR_INVALID_ARG;
  }
  *out_resolved_id = nullptr;
  if (out_resolved_id_len != nullptr) {
    *out_resolved_id_len = 0;
  }
  try {
    const auto resolved = ctx->control_plane.resolve_target_model(
        sv_from_c(requested_model, requested_model_len),
        sv_from_c(request_path, request_path_len),
        make_header_lookup(headers, headers_count),
        /*check_admission=*/true);
    if (resolved.model == nullptr) {
      if (!resolved.yielded_model_id.empty()) {
        *out_resolved_id =
            alloc_c_string(resolved.yielded_model_id, out_resolved_id_len);
        if (out_priority != nullptr) {
          *out_priority = static_cast<uint8_t>(resolved.priority);
        }
        return MIV_BRIDGE_ERR_MODEL_YIELDED;
      }
      populate_structured_error(out_error, resolved.error_status,
                                resolved.error_type, resolved.error_code, {},
                                resolved.error_message,
                                resolved.retry_after_1s);
      return MIV_BRIDGE_ERR_HTTP_STATUS;
    }
    *out_resolved_id =
        alloc_c_string(resolved.model->id, out_resolved_id_len);
    if (out_priority != nullptr) {
      *out_priority = static_cast<uint8_t>(resolved.priority);
    }
    return MIV_BRIDGE_OK;
  } catch (const std::exception &err) {
    populate_structured_error(out_error, 500, "server_error", {}, {},
                              err.what());
    return MIV_BRIDGE_ERR_INTERNAL;
  } catch (...) {
    return MIV_BRIDGE_ERR_INTERNAL;
  }
}

int32_t miv_bridge_wake_yielded_model(
    MivGatewayContext *ctx, const char *model_id, size_t model_id_len,
    MivStructuredErrorOut *out_error) noexcept {
  if (out_error != nullptr) {
    *out_error = MivStructuredErrorOut{};
  }
  if (ctx == nullptr || ctx->host == nullptr || model_id == nullptr ||
      model_id_len == 0) {
    populate_structured_error(out_error, 400, "invalid_request_error",
                              "missing_model", "model",
                              "model id is required to wake yielded model");
    return MIV_BRIDGE_ERR_INVALID_ARG;
  }
  try {
    const std::string id(model_id, model_id_len);
    std::string err_msg;
    int http_status = 500;
    if (ctx->host->wake_yielded_model(id, &err_msg, &http_status)) {
      return MIV_BRIDGE_OK;
    }
    const int safe_status = http_status >= 400 ? http_status : 503;
    const std::string_view code =
        safe_status == 503
            ? std::string_view("memory_pressure_yielded")
            : (safe_status == 404 ? std::string_view("model_not_found")
                                  : std::string_view("model_wake_failed"));
    const std::string_view err_type =
        safe_status == 404 ? std::string_view("invalid_request_error")
                           : std::string_view("server_error");
    populate_structured_error(out_error, safe_status, err_type, code, {},
                              err_msg.empty() ? "failed to wake yielded model"
                                              : err_msg,
                              safe_status == 503);
    return MIV_BRIDGE_ERR_HTTP_STATUS;
  } catch (const std::exception &err) {
    populate_structured_error(out_error, 500, "server_error", {}, {},
                              err.what());
    return MIV_BRIDGE_ERR_INTERNAL;
  } catch (...) {
    return MIV_BRIDGE_ERR_INTERNAL;
  }
}

int32_t miv_bridge_render_chat_template(
    const MivGatewayContext *ctx, const char *model_id, size_t model_id_len,
    const char *messages_json, size_t messages_len,
    const char *tools_json, size_t tools_len,
    const char *extra_kwargs_json, size_t extra_kwargs_len,
    bool add_generation_prompt, char **out_prompt, size_t *out_len,
    MivStructuredErrorOut *out_error) noexcept {
  if (out_prompt != nullptr) *out_prompt = nullptr;
  if (out_len != nullptr) *out_len = 0;
  if (out_error != nullptr) *out_error = {};
  if (ctx == nullptr || out_prompt == nullptr || out_len == nullptr) {
    return MIV_BRIDGE_ERR_INVALID_ARG;
  }
  try {
    const auto resolved = ctx->control_plane.resolve_target_model(
        sv_from_c(model_id, model_id_len));
    const auto &model = resolved.model;
    if (model == nullptr || model->chat_template == nullptr) {
      populate_structured_error(out_error, 400, "invalid_request_error",
                                "chat_template_unavailable", "model",
                                "Model is not loaded or has no chat template");
      return MIV_BRIDGE_ERR_HTTP_STATUS;
    }
    const auto messages = OrderedJson::parse(sv_from_c(messages_json, messages_len));
    const auto tools_text = sv_from_c(tools_json, tools_len);
    const auto kwargs_text = sv_from_c(extra_kwargs_json, extra_kwargs_len);
    const auto tools = tools_text.empty() ? OrderedJson::array()
                                         : OrderedJson::parse(tools_text);
    auto kwargs = kwargs_text.empty() ? OrderedJson::object()
                                      : OrderedJson::parse(kwargs_text);
    if (!messages.is_array() || !tools.is_array() || !kwargs.is_object()) {
      throw std::invalid_argument("chat template expects messages/tools arrays and a kwargs object");
    }
    const bool req_continue_final =
        (kwargs.contains("continue_final_message") &&
         kwargs.at("continue_final_message").is_boolean() &&
         kwargs.at("continue_final_message").get<bool>()) ||
        (!add_generation_prompt && !messages.empty() &&
         messages.back().is_object() &&
         messages.back().value("role", "") == "assistant");
    bool effective_continue_final = false;
    const OrderedJson repaired_messages = repair_messages_for_template(
        messages, model->chat_template.get(), req_continue_final,
        /*is_anthropic=*/false, &effective_continue_final, nullptr);
    if (effective_continue_final) {
      kwargs["continue_final_message"] = true;
    } else {
      kwargs.erase("continue_final_message");
    }
    // SMG performs a render before invoking the C++ scheduler. Apply the
    // same protocol-to-template effort mapping as the actual prompt path.
    const auto &meta = model->chat_template->metadata();
    const auto effort = kwargs.find("reasoning_effort");
    const bool known_native_effort =
        effort != kwargs.end() &&
        ((effort->is_string() &&
          meta.thinking.mode == ThinkingControlMode::TemplateNative &&
          std::find(meta.thinking.reasoning_effort.levels.begin(),
                    meta.thinking.reasoning_effort.levels.end(),
                    effort->get_ref<const std::string &>()) !=
              meta.thinking.reasoning_effort.levels.end()) ||
         (effort->is_number_integer() &&
          meta.thinking.reasoning_effort.supports_numeric_range &&
          effort->get<std::int64_t>() >=
              meta.thinking.reasoning_effort.numeric_min &&
          effort->get<std::int64_t>() <=
              meta.thinking.reasoning_effort.numeric_max));
    if (!known_native_effort) {
      normalize_thinking_and_effort_kwargs(meta.thinking, kwargs);
    }
    // The model snapshot keeps its immutable compiled program alive across
    // unload; llama-jinja creates a separate execution context for each render.
    const auto rendered = model->chat_template->render_ordered(
        repaired_messages, tools, kwargs,
        !effective_continue_final && add_generation_prompt);
    *out_prompt = alloc_c_string(rendered.prompt_text, out_len);
    return MIV_BRIDGE_OK;
  } catch (const std::exception &err) {
    populate_structured_error(out_error, 400, "invalid_request_error",
                              "chat_template_render_failed", {}, err.what());
    return MIV_BRIDGE_ERR_HTTP_STATUS;
  } catch (...) {
    populate_structured_error(out_error, 500, "server_error",
                              "chat_template_render_failed", {},
                              "Unknown chat template rendering error");
    return MIV_BRIDGE_ERR_INTERNAL;
  }
}

int32_t miv_bridge_encode_text(const MivGatewayContext *ctx,
                               const char *model_id, size_t model_id_len,
                               const char *text, size_t text_len,
                               bool parse_added_tokens, int32_t **out_tokens,
                               size_t *out_tokens_len) noexcept {
  if (ctx == nullptr || out_tokens == nullptr || out_tokens_len == nullptr) {
    return MIV_BRIDGE_ERR_INVALID_ARG;
  }
  *out_tokens = nullptr;
  *out_tokens_len = 0;
  try {
    const auto resolved = ctx->control_plane.resolve_target_model(
        sv_from_c(model_id, model_id_len));
    if (resolved.model == nullptr || resolved.model->tokenizer == nullptr) {
      return MIV_BRIDGE_ERR_INVALID_ARG;
    }
    EncodeOptions opts;
    opts.parse_added_tokens = parse_added_tokens;
    const auto ids =
        resolved.model->tokenizer->encode(sv_from_c(text, text_len), opts);
    std::vector<std::int32_t> i32_ids(ids.begin(), ids.end());
    *out_tokens = alloc_i32_array(i32_ids, out_tokens_len);
    return MIV_BRIDGE_OK;
  } catch (...) {
    return MIV_BRIDGE_ERR_INTERNAL;
  }
}

int32_t miv_bridge_decode_tokens(const MivGatewayContext *ctx,
                                 const char *model_id, size_t model_id_len,
                                 const int32_t *tokens, size_t tokens_len,
                                 bool skip_special_tokens, char **out_bytes,
                                 size_t *out_bytes_len) noexcept {
  if (ctx == nullptr || out_bytes == nullptr) {
    return MIV_BRIDGE_ERR_INVALID_ARG;
  }
  *out_bytes = nullptr;
  if (out_bytes_len != nullptr) {
    *out_bytes_len = 0;
  }
  try {
    const auto resolved = ctx->control_plane.resolve_target_model(
        sv_from_c(model_id, model_id_len));
    if (resolved.model == nullptr || resolved.model->tokenizer == nullptr) {
      return MIV_BRIDGE_ERR_INVALID_ARG;
    }
    const auto &tok = *resolved.model->tokenizer;
    std::string acc;
    if (tokens != nullptr && tokens_len > 0U) {
      acc.reserve(tokens_len * 4U);
      for (std::size_t i = 0; i < tokens_len; ++i) {
        const int id = static_cast<int>(tokens[i]);
        if (!tok.is_valid_token(id)) {
          continue;
        }
        acc.append(tok.decode_token_bytes(id, skip_special_tokens));
      }
    }
    *out_bytes = alloc_c_string(acc, out_bytes_len);
    return MIV_BRIDGE_OK;
  } catch (...) {
    return MIV_BRIDGE_ERR_INTERNAL;
  }
}

int32_t miv_bridge_export_model_vocab_json(
    const MivGatewayContext *ctx, const char *model_id, size_t model_id_len,
    char **out_json, size_t *out_len) noexcept {
  if (ctx == nullptr || out_json == nullptr) {
    return MIV_BRIDGE_ERR_INVALID_ARG;
  }
  *out_json = nullptr;
  if (out_len != nullptr) {
    *out_len = 0;
  }
  try {
    const auto resolved = ctx->control_plane.resolve_target_model(
        sv_from_c(model_id, model_id_len));
    if (resolved.model == nullptr || resolved.model->tokenizer == nullptr) {
      return MIV_BRIDGE_ERR_INVALID_ARG;
    }
    const auto &m = *resolved.model;
    const auto &tok = *m.tokenizer;
    const std::size_t vocab_sz = tok.vocab_size();
    Json tokens_arr = Json::array();
    for (std::size_t id = 0; id < vocab_sz; ++id) {
      const int iid = static_cast<int>(id);
      if (!tok.is_valid_token(iid)) {
        continue;
      }
      const DecodedTokenView view = tok.decoded_token(iid);
      tokens_arr.push_back({
          {"id", id},
          {"bytes_b64", base64_encode(view.bytes)},
          {"special", view.special},
      });
    }
    const ChatTemplateMetadata empty_meta;
    const ChatTemplateMetadata &meta =
        m.chat_template != nullptr ? m.chat_template->metadata() : empty_meta;
    Json out = {
        {"model_id", m.id},
        {"vocab_size", vocab_sz},
        {"bos_token", meta.bos_token},
        {"eos_token", meta.eos_token},
        {"eos_token_ids", meta.eos_token_ids},
        {"tokens", std::move(tokens_arr)},
    };
    const std::string dumped = out.dump();
    *out_json = alloc_c_string(dumped, out_len);
    return MIV_BRIDGE_OK;
  } catch (...) {
    return MIV_BRIDGE_ERR_INTERNAL;
  }
}

int32_t miv_bridge_prepare_chat_only(
    MivGatewayContext *ctx, const MivChatRequestParams *params,
    MivPreparedSubmitOut *out_prepared,
    MivStructuredErrorOut *out_error) noexcept {
  if (ctx == nullptr || params == nullptr || out_prepared == nullptr) {
    return MIV_BRIDGE_ERR_INVALID_ARG;
  }
  *out_prepared = MivPreparedSubmitOut{};
  try {
    const auto prep = prepare_chat_internal(*ctx, *params,
                                            /*header_only_vision=*/true,
                                            /*count_only=*/true);
    fill_prepared_out_from_chat(prep, 0ULL, out_prepared);
    return MIV_BRIDGE_OK;
  } catch (const RequestCancelledException &) {
    return MIV_BRIDGE_ERR_CANCELLED;
  } catch (const BridgeHttpError &err) {
    populate_structured_error(out_error, err.status, err.type, err.code,
                              err.param, err.what(), err.retry_after_1s);
    return MIV_BRIDGE_ERR_HTTP_STATUS;
  } catch (const std::exception &err) {
    populate_structured_error(out_error, 400, "invalid_request_error", {}, {},
                              err.what());
    return MIV_BRIDGE_ERR_HTTP_STATUS;
  } catch (...) {
    return MIV_BRIDGE_ERR_INTERNAL;
  }
}

int32_t miv_bridge_submit_chat(MivGatewayContext *ctx,
                               const MivChatRequestParams *params,
                               const MivGrammarCallbacks *grammar,
                               MivPreparedSubmitOut *out_prepared,
                               MivStreamHandle **out_stream,
                               MivStructuredErrorOut *out_error) noexcept {
  // Wrap grammar immediately so `destroy(ctx)` is guaranteed even on early failure.
  auto grammar_holder = wrap_grammar_callbacks(grammar);
  if (ctx == nullptr || params == nullptr || out_stream == nullptr) {
    return MIV_BRIDGE_ERR_INVALID_ARG;
  }
  *out_stream = nullptr;
  if (out_prepared != nullptr) {
    *out_prepared = MivPreparedSubmitOut{};
  }
  try {
    auto prep = prepare_chat_internal(*ctx, *params,
                                      /*header_only_vision=*/false);
    if (params->is_cancelled != nullptr &&
        params->is_cancelled(params->cancel_ctx)) {
      return MIV_BRIDGE_ERR_CANCELLED;
    }

    SubmitRequest submit_req;
    submit_req.prompt_tokens = *prep.prompt_plan.prompt_tokens;
    submit_req.max_new_tokens = prep.max_new_tokens;
    submit_req.sampling = prep.sampling;
    submit_req.thinking_budget = prep.thinking_budget;
    submit_req.emit_started_event = true;
    submit_req.priority = prep.priority;
    submit_req.stream_role = to_session_stream_role(prep.intent.kind);
    submit_req.session_id = prep.prompt_plan.session_id;
    submit_req.session_id_hash = prep.prompt_plan.session_id_hash;
    submit_req.checkpoint_targets = prep.prompt_plan.checkpoint_targets;
    submit_req.grammar_constraint = std::move(grammar_holder);
    submit_req.prompt_lookup = prep.prompt_lookup;
    submit_req.stop_token_seqs = std::move(prep.stop_token_seqs);
    submit_req.think_in_prefill = prep.prompt_plan.prompt_opens_think;
    if (prep.thinking_budget.has_value()) {
      submit_req.think_start_tokens = prep.thinking_budget->start_token_ids;
      submit_req.think_end_tokens = prep.thinking_budget->end_token_ids;
    } else if (prep.model != nullptr && prep.model->tokenizer != nullptr) {
      auto [think_start, think_end] = resolve_model_think_token_seqs(
          *prep.model->tokenizer, prep.model->chat_template.get());
      submit_req.think_start_tokens = std::move(think_start);
      submit_req.think_end_tokens = std::move(think_end);
    }
    submit_req.vision_input = prep.vision_input;
    submit_req.return_logprobs = params->return_logprobs;
    submit_req.top_logprobs =
        std::clamp<std::int32_t>(params->top_logprobs, 0, 20);
    auto prefill_progress = std::make_shared<PrefillProgressState>();
    submit_req.prefill_progress = prefill_progress;

    RequestStream req_stream = [&]() {
      try {
        return prep.model->router->submit(std::move(submit_req),
                                          prep.supersede_key);
      } catch (const std::invalid_argument &err) {
        throw BridgeHttpError(400, "invalid_request_error", {}, {}, err.what());
      } catch (const std::exception &err) {
        if (is_queue_overload_error(err.what())) {
          throw BridgeHttpError(429, "rate_limit_error", "server_overloaded", {},
                                err.what(), /*retry=*/true);
        }
        throw BridgeHttpError(params->is_anthropic ? 529 : 503,
                              params->is_anthropic ? "overloaded_error"
                                                   : "server_error",
                              "overloaded", {}, err.what());
      }
    }();

    const std::uint64_t req_id = req_stream.request_id();
    if (out_prepared != nullptr) {
      fill_prepared_out_from_chat(prep, req_id, out_prepared);
    }
    auto *handle =
        new MivStreamHandle(prep.model, std::move(req_stream), ctx->spec_counters);
    if (prep.model != nullptr) {
      std::weak_ptr<EngineRouter> weak_router = prep.model->router;
      handle->client_lease = ctx->control_plane.acquire_client_lease(
          prep.model->id,
          make_header_lookup(params->headers, params->headers_count),
          prep.prompt_plan.prompt_tokens != nullptr
              ? prep.prompt_plan.prompt_tokens->size()
              : 0U,
          std::to_string(req_id), std::move(prefill_progress),
          [weak_router, req_id]() {
            if (auto r = weak_router.lock()) {
              (void)r->cancel(req_id);
            }
          });
    }
    *out_stream = handle;
    return MIV_BRIDGE_OK;
  } catch (const RequestCancelledException &) {
    return MIV_BRIDGE_ERR_CANCELLED;
  } catch (const BridgeHttpError &err) {
    populate_structured_error(out_error, err.status, err.type, err.code,
                              err.param, err.what(), err.retry_after_1s);
    return MIV_BRIDGE_ERR_HTTP_STATUS;
  } catch (const std::exception &err) {
    populate_structured_error(out_error, 400, "invalid_request_error", {}, {},
                              err.what());
    return MIV_BRIDGE_ERR_HTTP_STATUS;
  } catch (...) {
    return MIV_BRIDGE_ERR_INTERNAL;
  }
}

int32_t miv_bridge_submit_tokens(MivGatewayContext *ctx,
                                 const MivTokenSubmitParams *params,
                                 const MivGrammarCallbacks *grammar,
                                 MivPreparedSubmitOut *out_prepared,
                                 MivStreamHandle **out_stream,
                                 MivStructuredErrorOut *out_error) noexcept {
  auto grammar_holder = wrap_grammar_callbacks(grammar);
  if (ctx == nullptr || params == nullptr || out_stream == nullptr ||
      params->prompt_tokens == nullptr || params->prompt_tokens_len == 0U) {
    return MIV_BRIDGE_ERR_INVALID_ARG;
  }
  *out_stream = nullptr;
  if (out_prepared != nullptr) {
    *out_prepared = MivPreparedSubmitOut{};
  }

  try {
    const std::string_view req_model =
        sv_from_c(params->model_id, params->model_id_len);
    const std::string_view req_path =
        sv_from_c(params->request_path, params->request_path_len);
    const auto get_header =
        make_header_lookup(params->headers, params->headers_count);
    const bool is_anthropic =
        req_path.find("/messages") != std::string_view::npos;

    const auto resolved = ctx->control_plane.resolve_target_model(
        req_model, req_path, get_header);
    if (resolved.model == nullptr) {
      populate_structured_error(out_error, resolved.error_status,
                                resolved.error_type, resolved.error_code, {},
                                resolved.error_message);
      return MIV_BRIDGE_ERR_HTTP_STATUS;
    }
    const auto &target = resolved.model;
    ctx->host->touch_model_activity(target->id);

    const std::span<const std::int32_t> prompt_span(params->prompt_tokens,
                                                    params->prompt_tokens_len);
    for (const std::int32_t id : prompt_span) {
      if (!target->tokenizer->is_valid_token(static_cast<int>(id))) {
        throw BridgeHttpError(400, "invalid_request_error", "invalid_token",
                              "prompt", "prompt token id out of range");
      }
    }

    OrderedJson raw_body = OrderedJson::object();
    const std::string_view raw_body_sv =
        sv_from_c(params->raw_body_json, params->raw_body_json_len);
    if (!raw_body_sv.empty()) {
      auto parsed = OrderedJson::parse(raw_body_sv, nullptr, false);
      if (parsed.is_object()) {
        raw_body = std::move(parsed);
      }
    }

    // Resolve max_new_tokens & clamping against model max_context.
    if (prompt_span.size() >= static_cast<std::size_t>(target->max_context)) {
      const std::string msg =
          is_anthropic
              ? ("prompt is too long: " + std::to_string(prompt_span.size()) +
                 " tokens > " + std::to_string(target->max_context) + " maximum")
              : ("This model's maximum context length is " +
                 std::to_string(target->max_context) +
                 " tokens. However, your messages resulted in " +
                 std::to_string(prompt_span.size()) +
                 " tokens. Please reduce the length of the messages.");
      throw BridgeHttpError(400, "invalid_request_error",
                            "context_length_exceeded", "messages", msg);
    }
    const std::int32_t remaining =
        target->max_context - static_cast<std::int32_t>(prompt_span.size());
    const std::int32_t fallback_max =
        params->default_max_tokens > 0
            ? params->default_max_tokens
            : resolve_model_default_max_tokens(*target);
    std::int32_t max_new_tokens =
        params->max_new_tokens > 0 ? params->max_new_tokens
                                   : std::min(fallback_max, remaining);
    bool max_clamped = false;
    if (max_new_tokens > remaining) {
      if (ctx->config.clamp_max_tokens) {
        max_new_tokens = remaining;
        max_clamped = true;
      } else {
        throw BridgeHttpError(
            400, "invalid_request_error", "context_length_exceeded",
            "max_tokens",
            "Requested tokens exceed model maximum context length of " +
                std::to_string(target->max_context));
      }
    }

    // Build SamplingSpec + model defaults when temperature was omitted.
    SamplingSpec sampling;
    std::int32_t clamped_top_k = -1;
    const bool omitted_temp_candidate =
        params->temperature_omitted &&
        is_omitted_thinking_temperature_candidate(
            raw_body, target->generation_defaults,
            target->chat_template.get());

    OrderedJson effective_sampling_json =
        !raw_body.empty() ? raw_body : OrderedJson::object();
    if (raw_body.empty()) {
      if (!params->temperature_omitted) {
        effective_sampling_json["temperature"] = params->temperature;
      }
      if (params->top_p > 0.0F) {
        effective_sampling_json["top_p"] = params->top_p;
      }
      if (params->min_p > 0.0F) {
        effective_sampling_json["min_p"] = params->min_p;
      }
      if (params->caller_explicit_top_k || params->top_k >= 0) {
        effective_sampling_json["top_k"] = params->top_k;
      }
      if (params->explicit_seed) {
        effective_sampling_json["seed"] = params->seed;
      }
      if (params->repetition_penalty > 0.0F) {
        effective_sampling_json["repetition_penalty"] =
            params->repetition_penalty;
      }
      effective_sampling_json["presence_penalty"] = params->presence_penalty;
      effective_sampling_json["frequency_penalty"] = params->frequency_penalty;
      if (params->repetition_context_size > 0) {
        effective_sampling_json["repetition_context_size"] =
            params->repetition_context_size;
      }
    }
    apply_generation_defaults_ordered(effective_sampling_json,
                                      target->generation_defaults,
                                      target->chat_template.get());
    const auto samp_res = resolve_sampling_spec(
        effective_sampling_json, ctx->config.clamp_sampling_params);
    sampling = samp_res.spec;
    if (samp_res.clamped_top_k.has_value()) {
      clamped_top_k = *samp_res.clamped_top_k;
    }
    const auto parsed_prompt_lookup =
        !raw_body.empty() ? parse_optional_prompt_lookup(raw_body)
                          : std::optional<PromptLookupMode>{};

    // Checkpoints & prompt_opens_think.
    std::vector<PrefixCheckpointTarget> checkpoints;
    bool prompt_opens_think = false;
    std::uint64_t sys_sig_hash = 1ULL;
    std::uint64_t first_turn_fp = 0ULL;
    if (params->checkpoints != nullptr && params->checkpoints_len > 0U) {
      checkpoints.reserve(params->checkpoints_len);
      for (std::size_t i = 0; i < params->checkpoints_len; ++i) {
        if (params->checkpoints[i].token_offset > 0U &&
            params->checkpoints[i].token_offset < prompt_span.size()) {
          checkpoints.push_back(PrefixCheckpointTarget{
              .token_offset = params->checkpoints[i].token_offset,
              .kind = static_cast<PrefixCheckpointKind>(
                  params->checkpoints[i].kind),
              .pin = params->checkpoints[i].pin,
          });
        }
      }
      const auto inferred = infer_plan_from_raw_tokens(
          prompt_span, *target->tokenizer, target->chat_template.get(),
          params->suppress_thinking, params->tools_pinned,
          params->system_pinned);
      prompt_opens_think = inferred.prompt_opens_think;
      sys_sig_hash = inferred.sys_sig_hash;
      first_turn_fp = inferred.first_turn_fp;
    } else if (params->auto_infer_checkpoints) {
      auto inferred = infer_plan_from_raw_tokens(
          prompt_span, *target->tokenizer, target->chat_template.get(),
          params->suppress_thinking, params->tools_pinned,
          params->system_pinned);
      checkpoints = std::move(inferred.checkpoints);
      prompt_opens_think = inferred.prompt_opens_think;
      sys_sig_hash = inferred.sys_sig_hash;
      first_turn_fp = inferred.first_turn_fp;
    }

    // RequestIntent + ThinkingBudget synthesis.
    const bool has_structured_constraint =
        (grammar_holder != nullptr) || params->best_effort_json;
    RequestIntentProfile intent;
    if (!params->caller_explicit_thinking &&
        (params->suppress_thinking || has_structured_constraint)) {
      intent.kind = RequestIntentKind::StructuredClassifier;
      intent.suppress_thinking = true;
    }

    const ThinkingCapabilities thinking_caps =
        resolve_model_thinking_capabilities(target->chat_template.get(),
                                            target->tokenizer.get());
    std::optional<ThinkingBudget> thinking_budget;
    if (!intent.suppress_thinking) {
      std::optional<std::int32_t> synth_budget;
      const std::string_view effort_sv =
          sv_from_c(params->reasoning_effort, params->reasoning_effort_len);
      if (!effort_sv.empty()) {
        synth_budget = scale_effort_budget_for_max_tokens(
            thinking_caps, trim_and_lower_ascii(effort_sv),
            target->thinking_effort_budgets, max_new_tokens);
      }
      if (params->explicit_thinking_budget >= 0) {
        thinking_budget = build_thinking_budget(
            params->explicit_thinking_budget, *target->tokenizer, prompt_span,
            target->chat_template.get());
      } else if (synth_budget.has_value() && *synth_budget >= 0) {
        const auto [start_ids, end_ids] = resolve_model_think_token_seqs(
            *target->tokenizer, target->chat_template.get());
        if (!start_ids.empty() && !end_ids.empty()) {
          thinking_budget = build_thinking_budget(
              *synth_budget, *target->tokenizer, prompt_span,
              target->chat_template.get());
        }
      }
    }

    const std::optional<std::int32_t> existing_budget =
        thinking_budget.has_value()
            ? std::optional<std::int32_t>(thinking_budget->budget)
            : std::nullopt;
    if (!intent.suppress_thinking && !params->suppress_thinking &&
        has_structured_constraint && params->explicit_thinking_budget < 0 &&
        (prompt_opens_think || thinking_budget.has_value())) {
      intent.synthesized_thinking_budget = -2;
    }
    finalize_request_intent_postrender(
        intent, params->caller_explicit_thinking,
        params->caller_explicit_max_tokens, prompt_opens_think, max_new_tokens,
        max_clamped, sampling.explicit_seed, existing_budget);
    if (intent.synthesized_thinking_budget.has_value() &&
        *intent.synthesized_thinking_budget >= 0) {
      if (thinking_budget.has_value()) {
        thinking_budget->budget = *intent.synthesized_thinking_budget;
      } else {
        const auto [start_ids, end_ids] = resolve_model_think_token_seqs(
            *target->tokenizer, target->chat_template.get());
        if (!start_ids.empty() && !end_ids.empty()) {
          thinking_budget = build_thinking_budget(
              *intent.synthesized_thinking_budget, *target->tokenizer,
              prompt_span, target->chat_template.get());
        }
      }
    } else if (max_clamped && prompt_opens_think &&
               thinking_budget.has_value()) {
      const std::int32_t cap =
          max_new_tokens >= 256 ? (max_new_tokens - 256)
                                : std::max<std::int32_t>(0, max_new_tokens / 2);
      thinking_budget->budget = std::min(thinking_budget->budget, cap);
    }

    // 3-state Dynamic Phase Temperature Routing.
    const bool has_tools_or_structured =
        params->has_tools_or_structured || params->best_effort_json ||
        grammar_holder != nullptr;
    apply_routed_temperature_if_omitted(
        sampling, omitted_temp_candidate, target->generation_defaults, intent,
        has_tools_or_structured, prompt_opens_think, thinking_budget,
        params->caller_explicit_top_k);
    if (sampling.has_any_positive_temperature() && !sampling.explicit_seed &&
        sampling.seed == 0ULL) {
      sampling.seed = generate_nonzero_sampling_seed();
      sampling.auto_generated_seed = true;
    }

    // Session identity & turn preemption supersede_key.
    const ClientSessionIdentity sid_info = resolve_client_session_identity(
        get_header, raw_body, first_turn_fp, intent.kind);
    std::string session_id(
        sv_from_c(params->explicit_session_id, params->explicit_session_id_len));
    std::uint64_t session_id_hash = params->explicit_session_id_hash;
    if (session_id.empty()) {
      if (!sid_info.explicit_session_id.empty()) {
        std::tie(session_id, session_id_hash) =
            PromptPreparationCache::resolve_session_identity(
                target->id, OrderedJson(), OrderedJson(),
                sid_info.explicit_session_id, sys_sig_hash, intent.kind);
      } else {
        session_id_hash = mix_u64(
            sys_sig_hash ^ (first_turn_fp * 0x9e3779b97f4a7c15ULL) ^
            static_cast<std::uint64_t>(intent.kind));
        char hex[17];
        std::snprintf(hex, sizeof(hex), "%016llx",
                      static_cast<unsigned long long>(session_id_hash));
        session_id = std::string("auto_") + hex;
      }
    } else if (session_id_hash == 0ULL) {
      std::uint64_t h = 0xcbf29ce484222325ULL;
      for (const unsigned char c : session_id) {
        h = (h ^ c) * 0x100000001b3ULL;
      }
      session_id_hash = mix_u64(h ^ sys_sig_hash);
    }

    std::string supersede_key(sv_from_c(params->explicit_supersede_key,
                                        params->explicit_supersede_key_len));
    if (supersede_key.empty()) {
      supersede_key = build_turn_supersede_key(
          sid_info.explicit_thread_id, intent, sid_info.background_auxiliary,
          params->caller_explicit_max_tokens, max_new_tokens);
    }

    SubmitRequest submit_req;
    submit_req.prompt_tokens.assign(prompt_span.begin(), prompt_span.end());
    submit_req.max_new_tokens = max_new_tokens;
    submit_req.sampling = sampling;
    submit_req.pin_prefix = params->pin_prefix;
    submit_req.thinking_budget = thinking_budget;
    submit_req.emit_started_event = true;
    submit_req.priority = resolved.priority;
    submit_req.stream_role = to_session_stream_role(intent.kind);
    submit_req.session_id = session_id;
    submit_req.session_id_hash = session_id_hash;
    submit_req.checkpoint_targets = checkpoints;
    submit_req.grammar_constraint = std::move(grammar_holder);
    if (parsed_prompt_lookup.has_value()) {
      submit_req.prompt_lookup = *parsed_prompt_lookup;
    } else if (params->prompt_lookup_mode >= 0 &&
               params->prompt_lookup_mode <= 2) {
      submit_req.prompt_lookup =
          static_cast<PromptLookupMode>(params->prompt_lookup_mode);
    }
    if (params->stop_tokens_flat != nullptr &&
        params->stop_seq_offsets != nullptr && params->stop_seqs_count > 0U) {
      submit_req.stop_token_seqs.reserve(params->stop_seqs_count);
      for (std::size_t i = 0; i < params->stop_seqs_count; ++i) {
        const std::size_t beg = params->stop_seq_offsets[i];
        const std::size_t end = params->stop_seq_offsets[i + 1U];
        if (end > beg) {
          submit_req.stop_token_seqs.emplace_back(
              params->stop_tokens_flat + beg, params->stop_tokens_flat + end);
        }
      }
    } else if (!raw_body.empty()) {
      submit_req.stop_token_seqs =
          parse_stop_token_seqs(raw_body, *target->tokenizer);
    }
    submit_req.think_in_prefill = prompt_opens_think;
    if (thinking_budget.has_value()) {
      submit_req.think_start_tokens = thinking_budget->start_token_ids;
      submit_req.think_end_tokens = thinking_budget->end_token_ids;
    } else if (target->tokenizer != nullptr) {
      auto [think_start, think_end] = resolve_model_think_token_seqs(
          *target->tokenizer, target->chat_template.get());
      submit_req.think_start_tokens = std::move(think_start);
      submit_req.think_end_tokens = std::move(think_end);
    }

    submit_req.return_logprobs = params->return_logprobs;
    submit_req.top_logprobs =
        std::clamp<std::int32_t>(params->top_logprobs, 0, 20);
    auto prefill_progress = std::make_shared<PrefillProgressState>();
    submit_req.prefill_progress = prefill_progress;

    RequestStream req_stream = [&]() {
      try {
        return target->router->submit(std::move(submit_req), supersede_key);
      } catch (const std::invalid_argument &err) {
        throw BridgeHttpError(400, "invalid_request_error", {}, {}, err.what());
      } catch (const std::exception &err) {
        if (is_queue_overload_error(err.what())) {
          throw BridgeHttpError(429, "rate_limit_error", "server_overloaded", {},
                                err.what(), /*retry=*/true);
        }
        throw BridgeHttpError(is_anthropic ? 529 : 503,
                              is_anthropic ? "overloaded_error" : "server_error",
                              "overloaded", {}, err.what());
      }
    }();

    const std::uint64_t req_id = req_stream.request_id();
    if (out_prepared != nullptr) {
      *out_prepared = MivPreparedSubmitOut{};
      out_prepared->request_id = req_id;
      out_prepared->resolved_model_id =
          alloc_c_string(target->id, &out_prepared->resolved_model_id_len);
      out_prepared->prompt_tokens =
          alloc_i32_array(prompt_span, &out_prepared->prompt_tokens_len);
      out_prepared->checkpoints =
          alloc_checkpoint_array(checkpoints, &out_prepared->checkpoints_len);
      std::uint32_t pregen_off = 0U;
      for (const auto &ckpt : checkpoints) {
        if (ckpt.kind == PrefixCheckpointKind::PreGenHistory) {
          pregen_off = static_cast<std::uint32_t>(ckpt.token_offset);
        }
      }
      out_prepared->pregen_history_token_offset = pregen_off;
      out_prepared->max_new_tokens = max_new_tokens;
      out_prepared->clamped_max_tokens = max_clamped ? max_new_tokens : -1;
      out_prepared->clamped_top_k = clamped_top_k;
      out_prepared->effective_temperature = sampling.temperature;
      out_prepared->effective_top_p = sampling.top_p;
      out_prepared->effective_min_p = sampling.min_p;
      out_prepared->effective_top_k = sampling.top_k;
      out_prepared->effective_seed = sampling.seed;
      out_prepared->explicit_seed = sampling.explicit_seed;
      out_prepared->prompt_opens_think = prompt_opens_think;
      out_prepared->effective_thinking_budget =
          thinking_budget.has_value() ? thinking_budget->budget : -1;
      out_prepared->intent_kind = static_cast<std::uint8_t>(intent.kind);
      out_prepared->priority = static_cast<std::uint8_t>(resolved.priority);
      out_prepared->session_id =
          alloc_c_string(session_id, &out_prepared->session_id_len);
      out_prepared->session_id_hash = session_id_hash;
      if (!supersede_key.empty()) {
        out_prepared->supersede_key =
            alloc_c_string(supersede_key, &out_prepared->supersede_key_len);
      }
    }

    auto *handle =
        new MivStreamHandle(target, std::move(req_stream), ctx->spec_counters);
    {
      std::weak_ptr<EngineRouter> weak_router = target->router;
      handle->client_lease = ctx->control_plane.acquire_client_lease(
          target->id, get_header, params->prompt_tokens_len,
          std::to_string(req_id), std::move(prefill_progress),
          [weak_router, req_id]() {
            if (auto r = weak_router.lock()) {
              (void)r->cancel(req_id);
            }
          });
    }
    *out_stream = handle;
    return MIV_BRIDGE_OK;
  } catch (const BridgeHttpError &err) {
    populate_structured_error(out_error, err.status, err.type, err.code,
                              err.param, err.what(), err.retry_after_1s);
    return MIV_BRIDGE_ERR_HTTP_STATUS;
  } catch (const std::exception &err) {
    populate_structured_error(out_error, 400, "invalid_request_error", {}, {},
                              err.what());
    return MIV_BRIDGE_ERR_HTTP_STATUS;
  } catch (...) {
    return MIV_BRIDGE_ERR_INTERNAL;
  }
}

int32_t miv_bridge_record_assistant_turn(
    MivGatewayContext *ctx, const char *model_id, size_t model_id_len,
    const int32_t *prompt_tokens, size_t prompt_tokens_len,
    uint32_t pregen_checkpoint_offset, const int32_t *emitted_tokens,
    size_t emitted_tokens_len, const char *reasoning_text,
    size_t reasoning_text_len, const char *content_text,
    size_t content_text_len, const char *tool_calls_json,
    size_t tool_calls_json_len) noexcept {
  if (ctx == nullptr || prompt_tokens == nullptr || emitted_tokens == nullptr ||
      emitted_tokens_len == 0U || pregen_checkpoint_offset == 0U ||
      pregen_checkpoint_offset >= prompt_tokens_len) {
    return MIV_BRIDGE_ERR_INVALID_ARG;
  }
  try {
    const std::string_view mid = sv_from_c(model_id, model_id_len);
    const auto target = ctx->control_plane.resolve_target_model(mid).model;
    if (target == nullptr || target->tokenizer == nullptr) {
      return MIV_BRIDGE_ERR_INVALID_ARG;
    }
    const auto im_end_id = target->tokenizer->lookup_token_id("<|im_end|>");
    std::vector<std::int32_t> turn_tokens;
    turn_tokens.reserve(
        (prompt_tokens_len - pregen_checkpoint_offset) + emitted_tokens_len + 4U);
    turn_tokens.insert(turn_tokens.end(),
                       prompt_tokens + pregen_checkpoint_offset,
                       prompt_tokens + prompt_tokens_len);
    turn_tokens.insert(turn_tokens.end(), emitted_tokens,
                       emitted_tokens + emitted_tokens_len);
    if (im_end_id.has_value()) {
      if (!turn_tokens.empty() && turn_tokens.back() == *im_end_id) {
        for (const int id : target->tokenizer->encode("\n")) {
          turn_tokens.push_back(static_cast<std::int32_t>(id));
        }
      } else {
        for (const int id : target->tokenizer->encode("<|im_end|>\n")) {
          turn_tokens.push_back(static_cast<std::int32_t>(id));
        }
      }
    } else if (target->chat_template != nullptr &&
               target->chat_template->metadata().uses_deepseek_v41_dsml) {
      const auto ds_eos_id =
          target->tokenizer->lookup_token_id("<｜end▁of▁sentence｜>");
      if (!ds_eos_id.has_value()) {
        return MIV_BRIDGE_OK;
      }
      if (turn_tokens.empty() || turn_tokens.back() != *ds_eos_id) {
        turn_tokens.push_back(*ds_eos_id);
      }
    } else if (target->chat_template != nullptr &&
               target->chat_template->metadata().uses_muse_channel_atem) {
      const auto muse_eot_id = target->tokenizer->lookup_token_id("<|eot|>");
      const auto muse_end_text_id =
          target->tokenizer->lookup_token_id("<|end_of_text|>");
      if (!muse_eot_id.has_value()) {
        return MIV_BRIDGE_OK;
      }
      if (!turn_tokens.empty() && muse_end_text_id.has_value() &&
          turn_tokens.back() == *muse_end_text_id) {
        turn_tokens.back() = *muse_eot_id;
      } else if (turn_tokens.empty() || turn_tokens.back() != *muse_eot_id) {
        turn_tokens.push_back(*muse_eot_id);
      }
    } else {
      return MIV_BRIDGE_OK;
    }

    OrderedJson assistant_msg = OrderedJson{
        {"role", "assistant"},
        {"content", std::string(sv_from_c(content_text, content_text_len))},
    };
    const std::string_view reasoning_sv =
        sv_from_c(reasoning_text, reasoning_text_len);
    if (!reasoning_sv.empty()) {
      assistant_msg["reasoning_content"] = std::string(reasoning_sv);
    }
    const std::string_view tc_sv =
        sv_from_c(tool_calls_json, tool_calls_json_len);
    if (!tc_sv.empty()) {
      auto parsed_tc = OrderedJson::parse(tc_sv, nullptr, false);
      if (parsed_tc.is_array() && !parsed_tc.empty()) {
        assistant_msg["tool_calls"] = std::move(parsed_tc);
      }
    }
    ctx->prompt_prep_cache.record_assistant_turn_tokens(
        assistant_msg, std::move(turn_tokens), target->id);
    return MIV_BRIDGE_OK;
  } catch (...) {
    return MIV_BRIDGE_ERR_INTERNAL;
  }
}

uint64_t miv_stream_request_id(const MivStreamHandle *stream) noexcept {
  return stream != nullptr ? stream->request_id : 0ULL;
}

int32_t miv_stream_next_event_ms(MivStreamHandle *stream, uint32_t timeout_ms,
                                 MivStreamEvent *out_event) noexcept {
  if (stream == nullptr || out_event == nullptr) {
    return MIV_STREAM_POLL_ERROR;
  }
  *out_event = MivStreamEvent{};
  try {
    TokenEvent ev;
    if (timeout_ms == UINT32_MAX) {
      while (true) {
        if (stream->cancelled.load(std::memory_order_acquire)) {
          const auto st =
              stream->req_stream.next_event_for(std::chrono::milliseconds(5), ev);
          if (st != RequestStream::PollStatus::Event) {
            return MIV_STREAM_POLL_CLOSED;
          }
          break;
        }
        const auto st =
            stream->req_stream.next_event_for(std::chrono::milliseconds(25), ev);
        if (st == RequestStream::PollStatus::Event) {
          break;
        }
        if (st == RequestStream::PollStatus::Closed) {
          return MIV_STREAM_POLL_CLOSED;
        }
      }
    } else {
      std::uint32_t remaining = timeout_ms;
      while (true) {
        if (stream->cancelled.load(std::memory_order_acquire)) {
          const auto st =
              stream->req_stream.next_event_for(std::chrono::milliseconds(0), ev);
          if (st != RequestStream::PollStatus::Event) {
            return MIV_STREAM_POLL_CLOSED;
          }
          break;
        }
        const std::uint32_t slice = std::min<std::uint32_t>(remaining, 25U);
        const auto st = stream->req_stream.next_event_for(
            std::chrono::milliseconds(slice), ev);
        if (st == RequestStream::PollStatus::Event) {
          break;
        }
        if (st == RequestStream::PollStatus::Closed) {
          return MIV_STREAM_POLL_CLOSED;
        }
        if (remaining <= slice) {
          return MIV_STREAM_POLL_TIMEOUT;
        }
        remaining -= slice;
      }
    }

    if (ev.kind == EventKind::aborted &&
        stream->soft_stopped.load(std::memory_order_acquire)) {
      ev.kind = EventKind::finished;
      if (ev.finish_reason.empty() || ev.finish_reason == "cancelled") {
        ev.finish_reason = "stop";
      }
    }

    out_event->request_id = ev.request_id;
    out_event->kind = map_event_kind(ev.kind);
    if (!ev.tokens.empty()) {
      out_event->tokens = alloc_i32_array(ev.tokens, &out_event->tokens_len);
      if (stream->model != nullptr && stream->model->tokenizer != nullptr) {
        std::string decoded;
        decoded.reserve(ev.tokens.size() * 4U);
        for (const std::int32_t tok : ev.tokens) {
          decoded.append(
              safe_decode_token_bytes(*stream->model->tokenizer, tok));
        }
        out_event->decoded_bytes =
            alloc_c_string(decoded, &out_event->decoded_bytes_len);
      }
    }
    if (!ev.finish_reason.empty()) {
      out_event->finish_reason =
          alloc_c_string(ev.finish_reason, &out_event->finish_reason_len);
    }
    if (!ev.error.empty()) {
      out_event->error = alloc_c_string(ev.error, &out_event->error_len);
    }
    stream->note_event(ev);
    if (ev.request_stats.has_value()) {
      stream->record_terminal_stats(ev);
      out_event->has_stats = true;
      out_event->stats = convert_request_stats(*ev.request_stats);
    }
    return MIV_STREAM_POLL_EVENT;
  } catch (...) {
    miv_stream_event_free(out_event);
    return MIV_STREAM_POLL_ERROR;
  }
}

int32_t miv_stream_start_push(
    MivStreamHandle *stream, void *user_ctx,
    bool (*on_event)(void *user_ctx, const MivStreamEventView *event),
    void (*on_done)(void *user_ctx)) noexcept {
  if (stream == nullptr || on_event == nullptr) {
    return MIV_BRIDGE_ERR_INVALID_ARG;
  }
  if (stream->push_started.exchange(true, std::memory_order_acq_rel)) {
    return MIV_BRIDGE_ERR_INVALID_ARG;
  }
  try {
    stream->push_thread = std::thread([stream, user_ctx, on_event, on_done]() {
      struct DoneGuard {
        void *ctx;
        void (*done)(void *);
        ~DoneGuard() {
          if (done != nullptr) {
            done(ctx);
          }
        }
      } guard{user_ctx, on_done};

      std::string decoded_buf;
      std::vector<MivTokenLogprobStepView> lp_steps_buf;
      std::vector<MivTokenLogprobEntryView> lp_top_buf;
      bool saw_terminal = false;
      auto cancel_deadline = std::chrono::steady_clock::time_point::max();
      while (true) {
        const bool is_cancelled =
            stream->cancelled.load(std::memory_order_acquire);
        if (is_cancelled) {
          if (cancel_deadline == std::chrono::steady_clock::time_point::max()) {
            cancel_deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(100);
          } else if (std::chrono::steady_clock::now() >= cancel_deadline) {
            break;
          }
        }
        TokenEvent ev;
        const bool pt_on = omlx::m5::phase_timing::enabled();
        const double pt_wait0 = pt_on ? omlx::m5::phase_timing::now_us() : 0.0;
        const auto st = stream->req_stream.next_event_for(
            std::chrono::milliseconds(is_cancelled ? 5 : 25), ev);
        if (st == RequestStream::PollStatus::Timeout) {
          continue;
        }
        if (st == RequestStream::PollStatus::Closed) {
          break;
        }
        double pt_t = 0.0;
        if (pt_on) {
          using omlx::m5::phase_timing::BridgePhase;
          pt_t = omlx::m5::phase_timing::now_us();
          omlx::m5::phase_timing::record_bridge(BridgePhase::wait,
                                                pt_t - pt_wait0);
          const double emit_us = omlx::m5::phase_timing::last_emit_us();
          if (!ev.tokens.empty() && emit_us > 0.0 && emit_us <= pt_t)
            omlx::m5::phase_timing::record_bridge(BridgePhase::handoff,
                                                  pt_t - emit_us);
        }
        if (ev.kind == EventKind::aborted &&
            stream->soft_stopped.load(std::memory_order_acquire)) {
          ev.kind = EventKind::finished;
          if (ev.finish_reason.empty() || ev.finish_reason == "cancelled") {
            ev.finish_reason = "stop";
          }
        }
        decoded_buf.clear();
        if (!ev.tokens.empty() && stream->model != nullptr &&
            stream->model->tokenizer != nullptr) {
          decoded_buf.reserve(ev.tokens.size() * 4U);
          for (const std::int32_t tok : ev.tokens) {
            decoded_buf.append(
                safe_decode_token_bytes(*stream->model->tokenizer, tok));
          }
        }
        if (pt_on) {
          const double now = omlx::m5::phase_timing::now_us();
          omlx::m5::phase_timing::record_bridge(
              omlx::m5::phase_timing::BridgePhase::detok, now - pt_t);
          pt_t = now;
        }
        MivStreamEventView view{};
        view.request_id = ev.request_id;
        view.kind = map_event_kind(ev.kind);
        view.tokens = ev.tokens.empty() ? nullptr : ev.tokens.data();
        view.tokens_len = ev.tokens.size();
        view.decoded_bytes = decoded_buf.data();
        view.decoded_bytes_len = decoded_buf.size();
        view.finish_reason = ev.finish_reason.data();
        view.finish_reason_len = ev.finish_reason.size();
        view.error = ev.error.data();
        view.error_len = ev.error.size();
        lp_steps_buf.clear();
        lp_top_buf.clear();
        if (!ev.logprobs.empty()) {
          lp_steps_buf.reserve(ev.logprobs.size());
          for (const auto &step_lp : ev.logprobs) {
            const std::uint32_t off =
                static_cast<std::uint32_t>(lp_top_buf.size());
            const std::uint32_t len =
                static_cast<std::uint32_t>(step_lp.top_logprobs.size());
            for (const auto &top : step_lp.top_logprobs) {
              lp_top_buf.push_back(MivTokenLogprobEntryView{
                  .token_id = top.token_id,
                  .logprob = top.logprob,
              });
            }
            lp_steps_buf.push_back(MivTokenLogprobStepView{
                .token_id = step_lp.token_id,
                .logprob = step_lp.logprob,
                .top_offset = off,
                .top_len = len,
            });
          }
          view.logprob_steps = lp_steps_buf.data();
          view.logprob_steps_len = lp_steps_buf.size();
          view.top_logprobs_flat =
              lp_top_buf.empty() ? nullptr : lp_top_buf.data();
          view.top_logprobs_flat_len = lp_top_buf.size();
        }
        stream->note_event(ev);
        if (ev.request_stats.has_value()) {
          stream->record_terminal_stats(ev);
          view.has_stats = true;
          view.stats = convert_request_stats(*ev.request_stats);
        }
        const bool keep_going = on_event(user_ctx, &view);
        if (pt_on)
          omlx::m5::phase_timing::record_bridge(
              omlx::m5::phase_timing::BridgePhase::callback,
              omlx::m5::phase_timing::now_us() - pt_t);
        const bool is_terminal =
            (ev.kind == EventKind::finished || ev.kind == EventKind::aborted ||
             ev.kind == EventKind::failed);
        if (is_terminal) {
          saw_terminal = true;
          break;
        }
        if (!keep_going) {
          if (!stream->soft_stopped.load(std::memory_order_acquire) &&
              stream->router != nullptr && stream->request_id != 0) {
            (void)stream->router->cancel(stream->request_id);
          }
          saw_terminal = true;
          break;
        }
      }
      if (!saw_terminal && stream->cancelled.load(std::memory_order_acquire)) {
        static constexpr std::string_view kCancelled = "cancelled";
        MivStreamEventView view{};
        view.request_id = stream->request_id;
        view.kind = MIV_EVENT_ABORTED;
        view.finish_reason = kCancelled.data();
        view.finish_reason_len = kCancelled.size();
        (void)on_event(user_ctx, &view);
      }
    });
    return MIV_BRIDGE_OK;
  } catch (...) {
    stream->push_started.store(false, std::memory_order_release);
    return MIV_BRIDGE_ERR_INTERNAL;
  }
}

void miv_stream_cancel(MivStreamHandle *stream) noexcept {
  if (stream == nullptr) {
    return;
  }
  stream->cancelled.store(true, std::memory_order_release);
  if (stream->router != nullptr && stream->request_id != 0) {
    try {
      (void)stream->router->cancel(stream->request_id);
    } catch (...) {
    }
  }
}

bool miv_stream_soft_stop(MivStreamHandle *stream) noexcept {
  if (stream == nullptr) {
    return false;
  }
  stream->soft_stopped.store(true, std::memory_order_release);
  if (stream->router != nullptr && stream->request_id != 0) {
    try {
      return stream->router->stop_generation(stream->request_id);
    } catch (...) {
    }
  }
  return false;
}

void miv_stream_destroy(MivStreamHandle *stream) noexcept {
  if (stream == nullptr) {
    return;
  }
  if (!stream->soft_stopped.load(std::memory_order_acquire)) {
    miv_stream_cancel(stream);
  }
  delete stream;
}

void miv_bridge_free_string(char *ptr) noexcept { std::free(ptr); }

void miv_bridge_free_i32_array(int32_t *ptr) noexcept { std::free(ptr); }

void miv_prepared_submit_out_free(MivPreparedSubmitOut *out) noexcept {
  if (out == nullptr) {
    return;
  }
  std::free(out->resolved_model_id);
  std::free(out->prompt_tokens);
  std::free(out->checkpoints);
  std::free(out->session_id);
  std::free(out->supersede_key);
  *out = MivPreparedSubmitOut{};
}

void miv_structured_error_out_free(MivStructuredErrorOut *err) noexcept {
  if (err == nullptr) {
    return;
  }
  std::free(err->error_type);
  std::free(err->error_code);
  std::free(err->error_param);
  std::free(err->message);
  *err = MivStructuredErrorOut{};
}

void miv_stream_event_free(MivStreamEvent *ev) noexcept {
  if (ev == nullptr) {
    return;
  }
  std::free(ev->tokens);
  std::free(ev->decoded_bytes);
  std::free(ev->finish_reason);
  std::free(ev->error);
  *ev = MivStreamEvent{};
}

} // extern "C"
