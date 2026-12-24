#include "serve/prompt_prep_cache.h"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace omlx::m5::serve {
namespace {

constexpr std::string_view kImStart = "<|im_start|>";
constexpr std::string_view kImEnd = "<|im_end|>";
constexpr std::string_view kImStartSystem = "<|im_start|>system";
constexpr std::string_view kImStartAssistant = "<|im_start|>assistant";
constexpr std::string_view kDsUser = "<｜User｜>";
constexpr std::string_view kDsSystem = "<｜System｜>";
constexpr std::string_view kDsEos = "<｜end▁of▁sentence｜>";
constexpr std::string_view kDeltaAnchorContent = "__MIV_DELTA_ANCHOR__";
constexpr std::size_t kAutoPinSystemMinTokens = 256U;
constexpr std::size_t kMaxExplicitCacheControlBreakpoints = 4U;
constexpr std::size_t kMaxCachedPrefixTextBytes = 2U * 1024U * 1024U;

struct Hash128 {
  std::uint64_t lo = 0;
  std::uint64_t hi = 0;
};

class DualHasher {
public:
  DualHasher() = default;

  void feed_u8(std::uint8_t byte) noexcept {
    h1_ ^= static_cast<std::uint64_t>(byte);
    h1_ *= 0x100000001b3ULL;
    h2_ ^= static_cast<std::uint64_t>(byte) + 0x9e3779b97f4a7c15ULL;
    h2_ *= 0x9e3779b185ebca87ULL;
    h2_ = std::rotl(h2_, 27);
  }

  void feed_u64(std::uint64_t value) noexcept {
    for (int shift = 0; shift < 64; shift += 8) {
      feed_u8(static_cast<std::uint8_t>((value >> shift) & 0xffU));
    }
  }

  void feed_bytes(std::string_view bytes) noexcept {
    feed_u64(static_cast<std::uint64_t>(bytes.size()));
    for (const char ch : bytes) {
      feed_u8(static_cast<std::uint8_t>(static_cast<unsigned char>(ch)));
    }
  }

  void feed_json(const OrderedJson &value) noexcept {
    if (value.is_null()) {
      feed_u8(0x01);
    } else if (value.is_boolean()) {
      feed_u8(value.get<bool>() ? 0x02 : 0x03);
    } else if (value.is_number_integer()) {
      feed_u8(0x04);
      feed_u64(static_cast<std::uint64_t>(value.get<std::int64_t>()));
    } else if (value.is_number_unsigned()) {
      feed_u8(0x05);
      feed_u64(value.get<std::uint64_t>());
    } else if (value.is_number_float()) {
      feed_u8(0x06);
      const double d = value.get<double>();
      const double norm = (d == 0.0) ? 0.0 : d;
      feed_u64(std::bit_cast<std::uint64_t>(norm));
    } else if (value.is_string()) {
      feed_u8(0x07);
      feed_bytes(value.get_ref<const std::string &>());
    } else if (value.is_array()) {
      feed_u8(0x08);
      feed_u64(static_cast<std::uint64_t>(value.size()));
      for (const auto &elem : value) {
        feed_json(elem);
      }
    } else if (value.is_object()) {
      feed_u8(0x09);
      feed_u64(static_cast<std::uint64_t>(value.size()));
      for (const auto &item : value.items()) {
        feed_bytes(item.key());
        feed_json(item.value());
      }
    } else {
      feed_u8(0x0a);
      feed_bytes(value.dump());
    }
  }

  [[nodiscard]] Hash128 finish() const noexcept {
    auto mix = [](std::uint64_t x) noexcept {
      x ^= x >> 30U;
      x *= 0xbf58476d1ce4e5b9ULL;
      x ^= x >> 27U;
      x *= 0x94d049bb133111ebULL;
      return x ^ (x >> 31U);
    };
    return Hash128{.lo = mix(h1_), .hi = mix(h2_)};
  }

private:
  std::uint64_t h1_ = 0xcbf29ce484222325ULL;
  std::uint64_t h2_ = 0x517cc1b727220a95ULL;
};

Hash128 hash_json_128(const OrderedJson &value) noexcept {
  DualHasher h;
  h.feed_json(value);
  return h.finish();
}

std::string_view trim_ascii_ws(std::string_view sv) noexcept {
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
  return sv;
}

void feed_sorted_json(DualHasher &h, const nlohmann::json &value) noexcept {
  if (value.is_null()) {
    h.feed_u8(0x01);
  } else if (value.is_boolean()) {
    h.feed_u8(value.get<bool>() ? 0x02 : 0x03);
  } else if (value.is_number_integer()) {
    h.feed_u8(0x04);
    h.feed_u64(static_cast<std::uint64_t>(value.get<std::int64_t>()));
  } else if (value.is_number_unsigned()) {
    h.feed_u8(0x05);
    h.feed_u64(value.get<std::uint64_t>());
  } else if (value.is_number_float()) {
    h.feed_u8(0x06);
    const double d = value.get<double>();
    const double norm = (d == 0.0) ? 0.0 : d;
    h.feed_u64(std::bit_cast<std::uint64_t>(norm));
  } else if (value.is_string()) {
    h.feed_u8(0x07);
    h.feed_bytes(value.get_ref<const std::string &>());
  } else if (value.is_array()) {
    h.feed_u8(0x08);
    h.feed_u64(static_cast<std::uint64_t>(value.size()));
    for (const auto &elem : value) {
      feed_sorted_json(h, elem);
    }
  } else if (value.is_object()) {
    h.feed_u8(0x09);
    h.feed_u64(static_cast<std::uint64_t>(value.size()));
    for (const auto &item : value.items()) {
      h.feed_bytes(item.key());
      feed_sorted_json(h, item.value());
    }
  } else {
    h.feed_u8(0x0a);
    h.feed_bytes(value.dump());
  }
}

nlohmann::json ordered_to_sorted_json(const OrderedJson &value) {
  if (value.is_null()) {
    return nullptr;
  }
  if (value.is_boolean()) {
    return value.get<bool>();
  }
  if (value.is_number_unsigned()) {
    return value.get<std::uint64_t>();
  }
  if (value.is_number_integer()) {
    return value.get<std::int64_t>();
  }
  if (value.is_number_float()) {
    return value.get<double>();
  }
  if (value.is_string()) {
    return value.get<std::string>();
  }
  if (value.is_array()) {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto &el : value) {
      arr.push_back(ordered_to_sorted_json(el));
    }
    return arr;
  }
  if (value.is_object()) {
    nlohmann::json obj = nlohmann::json::object();
    for (const auto &item : value.items()) {
      obj[item.key()] = ordered_to_sorted_json(item.value());
    }
    return obj;
  }
  return nullptr;
}

nlohmann::json canonicalize_tool_arguments(const OrderedJson &args) {
  if (args.is_null()) {
    return nlohmann::json::object();
  }
  if (args.is_string()) {
    const std::string_view trimmed =
        trim_ascii_ws(args.get_ref<const std::string &>());
    if (trimmed.empty()) {
      return nlohmann::json::object();
    }
    nlohmann::json parsed =
        nlohmann::json::parse(trimmed.begin(), trimmed.end(), nullptr, false);
    if (!parsed.is_discarded() && parsed.is_object()) {
      return parsed;
    }
    return std::string(args.get_ref<const std::string &>());
  }
  return ordered_to_sorted_json(args);
}

std::string message_role(const OrderedJson &msg) {
  if (!msg.is_object()) {
    return {};
  }
  const auto it = msg.find("role");
  if (it == msg.end() || !it->is_string()) {
    return {};
  }
  return it->get<std::string>();
}

Hash128 compute_canonical_l3_assistant_key(const OrderedJson &norm_msg,
                                           std::string_view model_id) {
  DualHasher h;
  h.feed_bytes("l3_canon_v1");
  h.feed_bytes(model_id);
  h.feed_bytes(message_role(norm_msg));

  if (!norm_msg.contains("content") || norm_msg.at("content").is_null()) {
    h.feed_u8(0x07);
    h.feed_bytes("");
  } else if (norm_msg.at("content").is_string()) {
    h.feed_u8(0x07);
    h.feed_bytes(norm_msg.at("content").get_ref<const std::string &>());
  } else {
    h.feed_json(norm_msg.at("content"));
  }

  std::string_view reasoning_sv;
  if (norm_msg.contains("reasoning_content") &&
      norm_msg.at("reasoning_content").is_string()) {
    reasoning_sv = trim_ascii_ws(
        norm_msg.at("reasoning_content").get_ref<const std::string &>());
  } else if (norm_msg.contains("reasoning") &&
             norm_msg.at("reasoning").is_string()) {
    reasoning_sv =
        trim_ascii_ws(norm_msg.at("reasoning").get_ref<const std::string &>());
  }
  h.feed_bytes(reasoning_sv);

  if (norm_msg.contains("tool_calls") && norm_msg.at("tool_calls").is_array()) {
    const auto &tcs = norm_msg.at("tool_calls");
    h.feed_u64(static_cast<std::uint64_t>(tcs.size()));
    for (const auto &tc : tcs) {
      if (!tc.is_object()) {
        h.feed_u8(0x00);
        continue;
      }
      h.feed_u8(0x01);
      const std::string id =
          (tc.contains("id") && tc.at("id").is_string())
              ? tc.at("id").get<std::string>()
              : std::string{};
      std::string fn_name;
      OrderedJson fn_args = OrderedJson::object();
      if (tc.contains("function") && tc.at("function").is_object()) {
        const auto &fn = tc.at("function");
        if (fn.contains("name") && fn.at("name").is_string()) {
          fn_name = fn.at("name").get<std::string>();
        }
        if (fn.contains("arguments")) {
          fn_args = fn.at("arguments");
        }
      } else {
        if (tc.contains("name") && tc.at("name").is_string()) {
          fn_name = tc.at("name").get<std::string>();
        }
        if (tc.contains("arguments")) {
          fn_args = tc.at("arguments");
        }
      }
      h.feed_bytes(id);
      h.feed_bytes(fn_name);
      feed_sorted_json(h, canonicalize_tool_arguments(fn_args));
    }
  } else {
    h.feed_u64(0U);
  }

  return h.finish();
}

std::string hex16(std::uint64_t value) {
  char buf[17];
  std::snprintf(buf, sizeof(buf), "%016llx",
                static_cast<unsigned long long>(value));
  return std::string(buf, 16);
}

void check_cancelled(const std::function<bool()> &is_cancelled) {
  if (is_cancelled && is_cancelled()) {
    throw RequestCancelledException();
  }
}

// Collect all non-literal <|im_end|> (plus optional single trailing '\n') end byte offsets
// within text[0..limit).
std::vector<std::size_t> collect_turn_end_offsets(
    std::string_view text, std::size_t limit,
    std::span<const ByteSpan> literal_spans) {
  std::vector<std::size_t> ends;
  const std::size_t clamped = std::min(limit, text.size());
  std::size_t pos = 0;
  while (pos + kImEnd.size() <= clamped) {
    const std::size_t found = text.find(kImEnd, pos);
    if (found == std::string_view::npos || found + kImEnd.size() > clamped) {
      break;
    }
    const std::size_t tag_end = found + kImEnd.size();
    if (!overlaps(literal_spans, found, tag_end)) {
      std::size_t turn_end = tag_end;
      if (turn_end < clamped && text[turn_end] == '\n') {
        ++turn_end;
      }
      ends.push_back(turn_end);
    }
    pos = tag_end;
  }
  return ends;
}

// Locate the exact byte offset where the trailing generation prompt begins (i.e.
// add_generation_prompt=false end) in O(1) for ChatML/Qwen templates.
std::optional<std::size_t> find_chatml_history_byte_end(
    std::string_view text, std::span<const ByteSpan> literal_spans) {
  std::size_t search_end = text.size();
  while (search_end >= kImEnd.size()) {
    const std::size_t found = text.rfind(kImEnd, search_end - kImEnd.size());
    if (found == std::string_view::npos) {
      return std::nullopt;
    }
    const std::size_t tag_end = found + kImEnd.size();
    if (!overlaps(literal_spans, found, tag_end)) {
      std::size_t after = tag_end;
      if (after < text.size() && text[after] == '\n') {
        ++after;
      }
      if (after < text.size() &&
          text.substr(after).starts_with(kImStartAssistant) &&
          !overlaps(literal_spans, after, after + kImStartAssistant.size())) {
        return after;
      }
      return std::nullopt;
    }
    if (found == 0) {
      break;
    }
    search_end = found;
  }
  return std::nullopt;
}

// Locate the end of the initial <|im_start|>system...<|im_end|>\n block if present.
std::optional<std::size_t> find_system_tools_byte_end(
    std::string_view text, std::size_t history_byte_end,
    std::string_view bos_token, std::span<const ByteSpan> literal_spans) {
  std::size_t start = 0;
  if (!bos_token.empty() && text.starts_with(bos_token) &&
      !overlaps(literal_spans, 0, bos_token.size())) {
    start = bos_token.size();
  }
  if (start + kImStartSystem.size() > history_byte_end ||
      !text.substr(start).starts_with(kImStartSystem) ||
      overlaps(literal_spans, start, start + kImStartSystem.size())) {
    return std::nullopt;
  }
  std::size_t pos = start + kImStartSystem.size();
  while (pos + kImEnd.size() <= history_byte_end) {
    const std::size_t found = text.find(kImEnd, pos);
    if (found == std::string_view::npos ||
        found + kImEnd.size() > history_byte_end) {
      return std::nullopt;
    }
    const std::size_t tag_end = found + kImEnd.size();
    if (!overlaps(literal_spans, found, tag_end)) {
      std::size_t turn_end = tag_end;
      if (turn_end < history_byte_end && text[turn_end] == '\n') {
        ++turn_end;
      }
      return turn_end;
    }
    pos = tag_end;
  }
  return std::nullopt;
}

// Map message indices in normalized_messages[0..N) to logical ChatML turn numbers,
// accounting for synthetic system+tools turns and consecutive tool-message merging.
struct LogicalTurnMapping {
  std::vector<std::size_t> msg_to_turn;
  std::size_t total_turns = 0;
};

LogicalTurnMapping build_logical_turn_mapping(
    const OrderedJson &messages, bool has_leading_system_turn) {
  LogicalTurnMapping mapping;
  if (!messages.is_array() || messages.empty()) {
    return mapping;
  }
  const std::size_t n = messages.size();
  mapping.msg_to_turn.resize(n, 0);
  const std::string first_role = message_role(messages[0]);
  std::size_t turn = 0;
  if (has_leading_system_turn && first_role != "system") {
    // Turn 0 is the template-synthesized system/tools block before messages[0].
    turn = 1;
  }
  std::string prev_role;
  for (std::size_t i = 0; i < n; ++i) {
    const std::string role = message_role(messages[i]);
    if (i == 0) {
      mapping.msg_to_turn[i] = turn;
    } else if (role == "tool" && prev_role == "tool") {
      // Consecutive tool turns merge into a single <|im_start|>user block.
      mapping.msg_to_turn[i] = turn;
    } else {
      ++turn;
      mapping.msg_to_turn[i] = turn;
    }
    prev_role = role;
  }
  mapping.total_turns = turn + 1U;
  return mapping;
}

bool ends_with_chatml_turn_close(std::string_view text) noexcept {
  if (text.ends_with("\n") && text.size() > kImEnd.size()) {
    return text.substr(0, text.size() - 1U).ends_with(kImEnd);
  }
  return text.ends_with(kImEnd);
}

int checkpoint_priority(PrefixCheckpointKind kind) noexcept {
  switch (kind) {
  case PrefixCheckpointKind::SharedPinned:
    return 3;
  case PrefixCheckpointKind::PreGenHistory:
    return 2;
  case PrefixCheckpointKind::SessionAnchor:
    return 1;
  case PrefixCheckpointKind::PostDecode:
    return 0;
  }
  return 0;
}

std::vector<PrefixCheckpointTarget> normalize_checkpoints(
    std::vector<PrefixCheckpointTarget> targets, std::size_t max_exclusive) {
  std::vector<PrefixCheckpointTarget> filtered;
  filtered.reserve(targets.size());
  for (const auto &t : targets) {
    if (t.token_offset > 0U &&
        static_cast<std::size_t>(t.token_offset) < max_exclusive) {
      filtered.push_back(t);
    }
  }
  std::sort(filtered.begin(), filtered.end(),
            [](const PrefixCheckpointTarget &a,
               const PrefixCheckpointTarget &b) {
              return a.token_offset < b.token_offset;
            });
  std::vector<PrefixCheckpointTarget> merged;
  merged.reserve(filtered.size());
  for (const auto &t : filtered) {
    if (!merged.empty() && merged.back().token_offset == t.token_offset) {
      auto &dst = merged.back();
      dst.pin = dst.pin || t.pin;
      if (checkpoint_priority(t.kind) > checkpoint_priority(dst.kind)) {
        dst.kind = t.kind;
      }
    } else {
      merged.push_back(t);
    }
  }
  return merged;
}

bool template_kwargs_clear_history_thinking(const OrderedJson &kwargs) {
  if (!kwargs.is_object()) {
    return false;
  }
  if (const auto it = kwargs.find("preserve_thinking");
      it != kwargs.end() && it->is_boolean() && !it->get<bool>()) {
    return true;
  }
  if (const auto it = kwargs.find("clear_thinking");
      it != kwargs.end() && it->is_boolean() && it->get<bool>()) {
    return true;
  }
  return false;
}

bool dsv41_effective_drop_thinking(const OrderedJson &normalized_tools,
                                   const OrderedJson &kwargs) {
  if (normalized_tools.is_array() && !normalized_tools.empty()) {
    return false;
  }
  bool thinking = true;
  if (kwargs.is_object()) {
    if (const auto it = kwargs.find("thinking_mode");
        it != kwargs.end() && it->is_string()) {
      thinking = (it->get_ref<const std::string &>() == "thinking");
    } else if (const auto it2 = kwargs.find("thinking");
               it2 != kwargs.end() && it2->is_boolean()) {
      thinking = it2->get<bool>();
    } else if (const auto it3 = kwargs.find("enable_thinking");
               it3 != kwargs.end() && it3->is_boolean()) {
      thinking = it3->get<bool>();
    } else if (const auto it4 = kwargs.find("reasoning_effort");
               it4 != kwargs.end() && it4->is_string() &&
               it4->get_ref<const std::string &>() == "none") {
      thinking = false;
    }
  }
  bool drop_thinking = true;
  if (kwargs.is_object()) {
    if (const auto it = kwargs.find("drop_thinking");
        it != kwargs.end() && it->is_boolean()) {
      drop_thinking = it->get<bool>();
    }
  }
  return thinking && drop_thinking;
}

std::optional<DeltaTurnEncodeResult> try_render_and_encode_dsv41_delta_turns(
    const ChatTemplate &tmpl, const Tokenizer &tok,
    std::string_view prev_last_role, const OrderedJson *prev_assistant_msg,
    const OrderedJson &delta_messages, const OrderedJson &normalized_tools,
    const OrderedJson &template_kwargs, bool add_generation_prompt,
    const std::function<bool()> &is_cancelled) {
  if (!delta_messages.is_array() || delta_messages.empty()) {
    return std::nullopt;
  }
  if (prev_last_role != "assistant") {
    return std::nullopt;
  }
  if (dsv41_effective_drop_thinking(normalized_tools, template_kwargs)) {
    return std::nullopt;
  }
  const std::string delta_first_role = message_role(delta_messages[0]);
  if (delta_first_role != "user" && delta_first_role != "tool" &&
      delta_first_role != "system") {
    return std::nullopt;
  }

  check_cancelled(is_cancelled);

  OrderedJson anchor_only = OrderedJson::array();
  anchor_only.push_back(OrderedJson{
      {"role", "system"},
      {"content", ""},
  });
  anchor_only.push_back(OrderedJson{
      {"role", "user"},
      {"content", std::string(kDeltaAnchorContent)},
  });
  if (prev_assistant_msg != nullptr && prev_assistant_msg->is_object()) {
    anchor_only.push_back(*prev_assistant_msg);
  } else {
    anchor_only.push_back(OrderedJson{
        {"role", "assistant"},
        {"content", "ok"},
    });
  }

  OrderedJson anchored_delta = anchor_only;
  for (const auto &msg : delta_messages) {
    anchored_delta.push_back(msg);
  }

  ChatRenderResult anchor_rendered = tmpl.render_ordered(
      anchor_only, normalized_tools, template_kwargs,
      /*add_generation_prompt=*/false);
  if (anchor_rendered.prompt_text.empty() ||
      !anchor_rendered.prompt_text.ends_with(kDsEos)) {
    return std::nullopt;
  }

  check_cancelled(is_cancelled);

  ChatRenderResult anchored_nogen = tmpl.render_ordered(
      anchored_delta, normalized_tools, template_kwargs,
      /*add_generation_prompt=*/false);
  ChatRenderResult anchored_gen = add_generation_prompt
                                      ? tmpl.render_ordered(
                                            anchored_delta, normalized_tools,
                                            template_kwargs,
                                            /*add_generation_prompt=*/true)
                                      : anchored_nogen;
  const std::size_t strip_len = anchor_rendered.prompt_text.size();
  if (anchored_gen.prompt_text.size() <= strip_len ||
      anchored_nogen.prompt_text.size() <= strip_len ||
      !anchored_gen.prompt_text.starts_with(anchor_rendered.prompt_text) ||
      !anchored_nogen.prompt_text.starts_with(anchor_rendered.prompt_text) ||
      !anchored_gen.prompt_text.starts_with(anchored_nogen.prompt_text)) {
    return std::nullopt;
  }

  std::string delta_text = anchored_gen.prompt_text.substr(strip_len);
  const std::size_t delta_history_byte_end =
      anchored_nogen.prompt_text.size() - strip_len;
  std::vector<ByteSpan> delta_spans;
  delta_spans.reserve(anchored_gen.literal_spans.size());
  for (const ByteSpan span : anchored_gen.literal_spans) {
    if (span.end <= strip_len) {
      continue;
    }
    if (span.begin < strip_len) {
      return std::nullopt;
    }
    delta_spans.push_back(
        ByteSpan{.begin = span.begin - strip_len, .end = span.end - strip_len});
  }

  const bool starts_user =
      delta_text.starts_with(kDsUser) && !overlaps(delta_spans, 0, kDsUser.size());
  const bool starts_sys =
      delta_text.starts_with(kDsSystem) && !overlaps(delta_spans, 0, kDsSystem.size());
  if (!starts_user && !starts_sys) {
    return std::nullopt;
  }

  std::vector<std::size_t> byte_boundaries = {delta_history_byte_end};
  EncodeOptions encode_opts;
  encode_opts.is_cancelled = is_cancelled;
  const BoundaryEncodedText encoded = tok.encode_with_boundaries(
      delta_text, byte_boundaries, encode_opts, delta_spans);

  DeltaTurnEncodeResult out;
  out.delta_text = std::move(delta_text);
  out.delta_literal_spans = std::move(delta_spans);
  out.delta_tokens.reserve(encoded.input_ids.size());
  for (const int id : encoded.input_ids) {
    out.delta_tokens.push_back(static_cast<std::int32_t>(id));
  }
  out.delta_history_byte_end = delta_history_byte_end;
  out.delta_history_token_count =
      encoded.boundaries[0].exact_frontier.value_or(
          encoded.boundaries[0].stable_frontier);
  out.prompt_opens_think = anchored_gen.prompt_opens_think;
  return out;
}

std::optional<DeltaTurnEncodeResult> try_render_and_encode_muse_delta_turns(
    const ChatTemplate &tmpl, const Tokenizer &tok,
    std::string_view prev_last_role,
    const OrderedJson &all_normalized_messages, std::size_t matched_k,
    const OrderedJson *prev_assistant_msg, const OrderedJson &delta_messages,
    const OrderedJson &normalized_tools, const OrderedJson &template_kwargs,
    bool add_generation_prompt, const std::function<bool()> &is_cancelled) {
  constexpr std::string_view kMuseStart = "<|start|>";
  constexpr std::string_view kMuseEot = "<|eot|>";
  if (!delta_messages.is_array() || delta_messages.empty()) {
    return std::nullopt;
  }
  const std::string delta_first_role = message_role(delta_messages[0]);
  // Muse chat_template.jinja uses <|eom|> when consecutive messages share a role;
  // only splice across alternating roles where the prior turn closes with <|eot|>.
  if (delta_first_role.empty() || delta_first_role == prev_last_role) {
    return std::nullopt;
  }
  check_cancelled(is_cancelled);

  OrderedJson anchor_only = OrderedJson::array();
  anchor_only.push_back(OrderedJson{
      {"role", "system"},
      {"content", ""},
  });
  anchor_only.push_back(OrderedJson{
      {"role", "user"},
      {"content", std::string(kDeltaAnchorContent)},
  });

  // Ensure any tool message lacking an explicit name resolves its tool_call_id
  // via the matching preceding assistant message (chat_template.jinja:237-246).
  std::vector<std::string> needed_tcids;
  for (const auto &msg : delta_messages) {
    if (message_role(msg) != "tool") {
      continue;
    }
    const bool has_name =
        msg.contains("name") && msg["name"].is_string() &&
        !msg["name"].get_ref<const std::string &>().empty();
    if (!has_name && msg.contains("tool_call_id") &&
        msg["tool_call_id"].is_string()) {
      needed_tcids.push_back(msg["tool_call_id"].get<std::string>());
    }
  }
  bool pushed_prev_asst = false;
  if (!needed_tcids.empty() && all_normalized_messages.is_array()) {
    const std::size_t scan_end =
        std::min<std::size_t>(all_normalized_messages.size(), matched_k + 1U);
    for (std::size_t i = 0; i < scan_end; ++i) {
      const auto &m = all_normalized_messages[i];
      if (message_role(m) != "assistant" || !m.contains("tool_calls") ||
          !m["tool_calls"].is_array()) {
        continue;
      }
      bool matches = false;
      for (const auto &tc : m["tool_calls"]) {
        if (tc.is_object() && tc.contains("id") && tc["id"].is_string()) {
          const auto &id = tc["id"].get_ref<const std::string &>();
          if (std::find(needed_tcids.begin(), needed_tcids.end(), id) !=
              needed_tcids.end()) {
            matches = true;
            break;
          }
        }
      }
      if (matches) {
        if (prev_assistant_msg != nullptr && i == matched_k) {
          pushed_prev_asst = true;
        }
        anchor_only.push_back(m);
      }
    }
  }
  if (!pushed_prev_asst && prev_assistant_msg != nullptr &&
      prev_assistant_msg->is_object() && prev_last_role == "assistant") {
    anchor_only.push_back(*prev_assistant_msg);
  }
  if (prev_last_role == "assistant" &&
      message_role(anchor_only.back()) != "assistant") {
    anchor_only.push_back(OrderedJson{
        {"role", "assistant"},
        {"content", "ok"},
    });
  }

  OrderedJson anchored_delta = anchor_only;
  for (const auto &msg : delta_messages) {
    anchored_delta.push_back(msg);
  }

  ChatRenderResult anchor_rendered = tmpl.render_ordered(
      anchor_only, normalized_tools, template_kwargs,
      /*add_generation_prompt=*/false);
  if (anchor_rendered.prompt_text.empty() ||
      !anchor_rendered.prompt_text.ends_with(kMuseEot)) {
    return std::nullopt;
  }

  check_cancelled(is_cancelled);

  ChatRenderResult anchored_nogen = tmpl.render_ordered(
      anchored_delta, normalized_tools, template_kwargs,
      /*add_generation_prompt=*/false);
  ChatRenderResult anchored_gen = add_generation_prompt
                                      ? tmpl.render_ordered(
                                            anchored_delta, normalized_tools,
                                            template_kwargs,
                                            /*add_generation_prompt=*/true)
                                      : anchored_nogen;
  const std::size_t strip_len = anchor_rendered.prompt_text.size();
  if (anchored_gen.prompt_text.size() <= strip_len ||
      anchored_nogen.prompt_text.size() <= strip_len ||
      !anchored_gen.prompt_text.starts_with(anchor_rendered.prompt_text) ||
      !anchored_nogen.prompt_text.starts_with(anchor_rendered.prompt_text) ||
      !anchored_gen.prompt_text.starts_with(anchored_nogen.prompt_text)) {
    return std::nullopt;
  }

  std::string delta_text = anchored_gen.prompt_text.substr(strip_len);
  const std::size_t delta_history_byte_end =
      anchored_nogen.prompt_text.size() - strip_len;
  std::vector<ByteSpan> delta_spans;
  delta_spans.reserve(anchored_gen.literal_spans.size());
  for (const ByteSpan span : anchored_gen.literal_spans) {
    if (span.end <= strip_len) {
      continue;
    }
    if (span.begin < strip_len) {
      return std::nullopt;
    }
    delta_spans.push_back(
        ByteSpan{.begin = span.begin - strip_len, .end = span.end - strip_len});
  }
  if (!delta_text.starts_with(kMuseStart) ||
      overlaps(delta_spans, 0, kMuseStart.size())) {
    return std::nullopt;
  }

  std::vector<std::size_t> byte_boundaries = {delta_history_byte_end};
  EncodeOptions encode_opts;
  encode_opts.is_cancelled = is_cancelled;
  const BoundaryEncodedText encoded = tok.encode_with_boundaries(
      delta_text, byte_boundaries, encode_opts, delta_spans);

  DeltaTurnEncodeResult out;
  out.delta_text = std::move(delta_text);
  out.delta_literal_spans = std::move(delta_spans);
  out.delta_tokens.reserve(encoded.input_ids.size());
  for (const int id : encoded.input_ids) {
    out.delta_tokens.push_back(static_cast<std::int32_t>(id));
  }
  out.delta_history_byte_end = delta_history_byte_end;
  out.delta_history_token_count =
      encoded.boundaries[0].exact_frontier.value_or(
          encoded.boundaries[0].stable_frontier);
  out.prompt_opens_think = anchored_gen.prompt_opens_think;
  return out;
}

std::vector<std::int32_t> to_int32_tokens(const std::vector<int> &src) {
  std::vector<std::int32_t> out;
  out.reserve(src.size());
  for (const int id : src) {
    out.push_back(static_cast<std::int32_t>(id));
  }
  return out;
}

} // namespace

std::uint64_t hash_ordered_json_64(const OrderedJson &value) noexcept {
  return hash_json_128(value).lo;
}

std::uint64_t PromptPreparationCache::compute_system_tools_sig_hash(
    const OrderedJson &normalized_messages,
    const OrderedJson &normalized_tools,
    bool suppress_thinking) noexcept {
  DualHasher h;
  h.feed_bytes("sys_tools_sig_v1");
  if (normalized_messages.is_array()) {
    for (const auto &msg : normalized_messages) {
      const std::string role = message_role(msg);
      if (role == "system" || role == "developer") {
        h.feed_bytes(role);
        if (msg.contains("content")) {
          h.feed_json(msg.at("content"));
        } else {
          h.feed_u8(0);
        }
      } else {
        break;
      }
    }
  }
  if (normalized_tools.is_array() && !normalized_tools.empty()) {
    h.feed_json(normalized_tools);
  } else {
    h.feed_u8(0);
  }
  h.feed_u8(suppress_thinking ? 1U : 0U);
  const std::uint64_t lo = h.finish().lo;
  return lo != 0ULL ? lo : 1ULL;
}

std::pair<std::string, std::uint64_t>
PromptPreparationCache::resolve_session_identity(
    std::string_view model_id,
    const OrderedJson &normalized_tools,
    const OrderedJson &normalized_messages,
    std::string explicit_session_id,
    std::uint64_t system_tools_sig_hash,
    RequestIntentKind intent_kind) {
  (void)normalized_tools;
  auto ensure_nonzero = [](std::uint64_t v) noexcept -> std::uint64_t {
    return v != 0ULL ? v : 1ULL;
  };
  if (!explicit_session_id.empty()) {
    DualHasher h;
    h.feed_bytes("sid_v2");
    h.feed_bytes(explicit_session_id);
    h.feed_u64(system_tools_sig_hash);
    h.feed_u8(static_cast<std::uint8_t>(intent_kind));
    const std::uint64_t digest = ensure_nonzero(h.finish().lo);
    std::string derived_id = std::move(explicit_session_id);
    if (intent_kind == RequestIntentKind::StructuredClassifier) {
      derived_id += "#classifier";
    } else if (intent_kind == RequestIntentKind::BoundedAuxiliary) {
      derived_id += "#aux";
    }
    return {std::move(derived_id), digest};
  }

  DualHasher h;
  h.feed_bytes("auto_session_v2");
  h.feed_bytes(model_id);
  h.feed_u64(system_tools_sig_hash);
  h.feed_u8(static_cast<std::uint8_t>(intent_kind));
  if (intent_kind == RequestIntentKind::MainInteractive &&
      normalized_messages.is_array()) {
    for (const auto &msg : normalized_messages) {
      const std::string role = message_role(msg);
      if (role != "system" && role != "developer") {
        h.feed_bytes("first");
        h.feed_json(msg);
        break;
      }
    }
  }
  const std::uint64_t digest = ensure_nonzero(h.finish().lo);
  return {"auto_" + hex16(digest), digest};
}

PromptPreparationCache::PromptPreparationCache(
    std::size_t l1_capacity, std::chrono::seconds l1_ttl,
    std::size_t l2_capacity, std::size_t l3_capacity)
    : l1_capacity_(l1_capacity), l1_ttl_(l1_ttl), l2_capacity_(l2_capacity),
      l3_capacity_(l3_capacity) {}

std::optional<DeltaTurnEncodeResult>
PromptPreparationCache::try_render_and_encode_delta_turns(
    const ChatTemplate &tmpl, const Tokenizer &tok,
    std::string_view prev_last_role, const OrderedJson &delta_messages,
    const OrderedJson &template_kwargs, bool add_generation_prompt,
    std::span<const std::size_t> extra_delta_msg_indices,
    const std::function<bool()> &is_cancelled) {
  if (!delta_messages.is_array() || delta_messages.empty()) {
    return std::nullopt;
  }

  const std::string delta_first_role = message_role(delta_messages[0]);
  if (delta_first_role.empty() || delta_first_role == "system") {
    return std::nullopt;
  }
  // Consecutive tool turns merge into one <|im_start|>user block in Qwen templates.
  if (prev_last_role == "tool" && delta_first_role == "tool") {
    return std::nullopt;
  }

  const bool clears_history_thinking =
      template_kwargs_clear_history_thinking(template_kwargs);
  for (const auto &msg : delta_messages) {
    const std::string role = message_role(msg);
    if (role == "system") {
      return std::nullopt;
    }
    if (clears_history_thinking && role == "user") {
      return std::nullopt;
    }
  }

  check_cancelled(is_cancelled);

  OrderedJson anchor_kwargs =
      template_kwargs.is_object() ? template_kwargs : OrderedJson::object();
  if (!anchor_kwargs.contains("preserve_thinking")) {
    anchor_kwargs["preserve_thinking"] = true;
  }
  if (!anchor_kwargs.contains("clear_thinking")) {
    anchor_kwargs["clear_thinking"] = false;
  }

  OrderedJson anchor_only = OrderedJson::array();
  anchor_only.push_back(OrderedJson{
      {"role", "user"},
      {"content", std::string(kDeltaAnchorContent)},
  });

  OrderedJson anchored_delta = OrderedJson::array();
  anchored_delta.push_back(anchor_only[0]);
  for (const auto &msg : delta_messages) {
    anchored_delta.push_back(msg);
  }

  const OrderedJson empty_tools;
  ChatRenderResult anchor_rendered = tmpl.render_ordered(
      anchor_only, empty_tools, anchor_kwargs, /*add_generation_prompt=*/false);
  if (anchor_rendered.prompt_text.empty() ||
      !ends_with_chatml_turn_close(anchor_rendered.prompt_text)) {
    return std::nullopt;
  }

  check_cancelled(is_cancelled);

  ChatRenderResult anchored_rendered = tmpl.render_ordered(
      anchored_delta, empty_tools, anchor_kwargs, add_generation_prompt);
  const std::size_t strip_len = anchor_rendered.prompt_text.size();
  if (anchored_rendered.prompt_text.size() <= strip_len ||
      !anchored_rendered.prompt_text.starts_with(anchor_rendered.prompt_text)) {
    return std::nullopt;
  }

  std::string delta_text = anchored_rendered.prompt_text.substr(strip_len);
  std::vector<ByteSpan> delta_spans;
  delta_spans.reserve(anchored_rendered.literal_spans.size());
  for (const ByteSpan span : anchored_rendered.literal_spans) {
    if (span.end <= strip_len) {
      continue;
    }
    if (span.begin < strip_len) {
      return std::nullopt;
    }
    delta_spans.push_back(
        ByteSpan{.begin = span.begin - strip_len, .end = span.end - strip_len});
  }

  // Enforce hard BPE merge barrier: delta must begin with a non-literal <|im_start|>.
  if (!delta_text.starts_with(kImStart) ||
      overlaps(delta_spans, 0, kImStart.size())) {
    return std::nullopt;
  }

  std::size_t delta_history_byte_end = delta_text.size();
  if (add_generation_prompt) {
    const auto found = find_chatml_history_byte_end(delta_text, delta_spans);
    if (!found.has_value()) {
      return std::nullopt;
    }
    delta_history_byte_end = *found;
  } else if (!ends_with_chatml_turn_close(delta_text)) {
    return std::nullopt;
  }

  std::vector<std::size_t> byte_boundaries;
  byte_boundaries.reserve(1U + extra_delta_msg_indices.size());
  byte_boundaries.push_back(delta_history_byte_end);

  std::vector<std::size_t> extra_boundary_slots;
  if (!extra_delta_msg_indices.empty()) {
    const auto turn_ends = collect_turn_end_offsets(
        delta_text, delta_history_byte_end, delta_spans);
    const auto mapping = build_logical_turn_mapping(
        delta_messages, /*has_leading_system_turn=*/false);
    const bool turns_match = (turn_ends.size() == mapping.total_turns);
    extra_boundary_slots.resize(extra_delta_msg_indices.size(),
                                static_cast<std::size_t>(-1));
    for (std::size_t i = 0; i < extra_delta_msg_indices.size(); ++i) {
      const std::size_t m = extra_delta_msg_indices[i];
      if (m >= delta_messages.size()) {
        continue;
      }
      if (turns_match) {
        const std::size_t turn_idx = mapping.msg_to_turn[m];
        if (turn_idx < turn_ends.size()) {
          extra_boundary_slots[i] = byte_boundaries.size();
          byte_boundaries.push_back(turn_ends[turn_idx]);
        }
      } else if (m + 1U == delta_messages.size()) {
        extra_boundary_slots[i] = 0U;
      }
    }
  }

  EncodeOptions encode_opts;
  encode_opts.is_cancelled = is_cancelled;
  const BoundaryEncodedText encoded = tok.encode_with_boundaries(
      delta_text, byte_boundaries, encode_opts, delta_spans);

  DeltaTurnEncodeResult out;
  out.delta_text = std::move(delta_text);
  out.delta_literal_spans = std::move(delta_spans);
  out.delta_tokens.reserve(encoded.input_ids.size());
  for (const int id : encoded.input_ids) {
    out.delta_tokens.push_back(static_cast<std::int32_t>(id));
  }
  out.delta_history_byte_end = delta_history_byte_end;
  out.delta_history_token_count =
      encoded.boundaries[0].exact_frontier.value_or(
          encoded.boundaries[0].stable_frontier);
  out.prompt_opens_think = anchored_rendered.prompt_opens_think;
  if (!extra_boundary_slots.empty()) {
    out.extra_boundary_token_offsets.reserve(extra_boundary_slots.size());
    for (const std::size_t slot : extra_boundary_slots) {
      if (slot == static_cast<std::size_t>(-1)) {
        out.extra_boundary_token_offsets.push_back(0U);
      } else {
        out.extra_boundary_token_offsets.push_back(
            encoded.boundaries[slot].exact_frontier.value_or(
                encoded.boundaries[slot].stable_frontier));
      }
    }
  }
  return out;
}

PreparedPromptPlan PromptPreparationCache::prepare_chat_prompt(
    std::string_view model_id, const ChatTemplate &tmpl, const Tokenizer &tok,
    const OrderedJson &normalized_messages, const OrderedJson &normalized_tools,
    const OrderedJson &template_kwargs,
    std::span<const std::size_t> explicit_cache_control_msg_indices,
    bool tools_pinned, bool system_pinned, std::string explicit_session_id,
    const std::function<bool()> &is_cancelled,
    RequestIntentKind intent_kind) {
  check_cancelled(is_cancelled);

  // Deduplicate & cap explicit cache_control message indices (max 4, preserving ascending order).
  std::vector<std::size_t> explicit_indices;
  if (normalized_messages.is_array() && !explicit_cache_control_msg_indices.empty()) {
    explicit_indices.assign(explicit_cache_control_msg_indices.begin(),
                            explicit_cache_control_msg_indices.end());
    std::sort(explicit_indices.begin(), explicit_indices.end());
    explicit_indices.erase(
        std::unique(explicit_indices.begin(), explicit_indices.end()),
        explicit_indices.end());
    explicit_indices.erase(
        std::remove_if(explicit_indices.begin(), explicit_indices.end(),
                       [&](std::size_t idx) {
                         return idx >= normalized_messages.size();
                       }),
        explicit_indices.end());
    if (explicit_indices.size() > kMaxExplicitCacheControlBreakpoints) {
      explicit_indices.erase(
          explicit_indices.begin(),
          explicit_indices.end() -
              static_cast<std::ptrdiff_t>(kMaxExplicitCacheControlBreakpoints));
    }
  }

  // Compute L1 full request hash and incremental per-message prefix keys in a single pass.
  const Hash128 tools_hash = hash_json_128(normalized_tools);
  const Hash128 kwargs_hash = hash_json_128(template_kwargs);

  DualHasher l2_running;
  l2_running.feed_bytes("l2_prefix");
  l2_running.feed_bytes(model_id);
  l2_running.feed_u64(tools_hash.lo);
  l2_running.feed_u64(tools_hash.hi);
  l2_running.feed_u64(kwargs_hash.lo);
  l2_running.feed_u64(kwargs_hash.hi);
  l2_running.feed_u8(tools_pinned ? 1U : 0U);
  l2_running.feed_u8(system_pinned ? 1U : 0U);

  const std::size_t msg_count =
      normalized_messages.is_array() ? normalized_messages.size() : 0U;
  std::vector<L1Key> prefix_keys;
  prefix_keys.reserve(msg_count);
  for (std::size_t i = 0; i < msg_count; ++i) {
    l2_running.feed_json(normalized_messages[i]);
    const Hash128 ph = l2_running.finish();
    prefix_keys.push_back(L1Key{.lo = ph.lo, .hi = ph.hi});
  }

  DualHasher full_hasher;
  full_hasher.feed_bytes("l1_full");
  full_hasher.feed_bytes(model_id);
  full_hasher.feed_u64(tools_hash.lo);
  full_hasher.feed_u64(tools_hash.hi);
  full_hasher.feed_u64(kwargs_hash.lo);
  full_hasher.feed_u64(kwargs_hash.hi);
  if (!prefix_keys.empty()) {
    full_hasher.feed_u64(prefix_keys.back().lo);
    full_hasher.feed_u64(prefix_keys.back().hi);
  }
  full_hasher.feed_u64(static_cast<std::uint64_t>(explicit_indices.size()));
  for (const std::size_t idx : explicit_indices) {
    full_hasher.feed_u64(static_cast<std::uint64_t>(idx));
  }
  full_hasher.feed_u8(tools_pinned ? 1U : 0U);
  full_hasher.feed_u8(system_pinned ? 1U : 0U);
  const Hash128 full_digest = full_hasher.finish();
  const L1Key l1_key{.lo = full_digest.lo, .hi = full_digest.hi};

  const bool suppress_thinking =
      (intent_kind == RequestIntentKind::StructuredClassifier) ||
      (template_kwargs.is_object() &&
       template_kwargs.contains("enable_thinking") &&
       template_kwargs.at("enable_thinking").is_boolean() &&
       !template_kwargs.at("enable_thinking").get<bool>());
  const std::uint64_t system_tools_sig_hash = compute_system_tools_sig_hash(
      normalized_messages, normalized_tools, suppress_thinking);

  auto [session_id, session_id_hash] = resolve_session_identity(
      model_id, normalized_tools, normalized_messages,
      std::move(explicit_session_id), system_tools_sig_hash, intent_kind);

  const auto now = std::chrono::steady_clock::now();

  // --- L1 exact lookup (< 0.05ms count_tokens -> messages reuse) ---
  if (l1_capacity_ > 0U) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = l1_index_.find(l1_key);
    if (it != l1_index_.end()) {
      if (now - it->second->stored_at <= l1_ttl_) {
        l1_lru_.splice(l1_lru_.begin(), l1_lru_, it->second);
        l1_hits_.fetch_add(1U, std::memory_order_relaxed);
        PreparedPromptPlan cached_plan = it->second->plan;
        cached_plan.system_tools_sig_hash = system_tools_sig_hash;
        cached_plan.session_id = std::move(session_id);
        cached_plan.session_id_hash = session_id_hash;
        return cached_plan;
      }
      l1_lru_.erase(it->second);
      l1_index_.erase(it);
    }
  }

  auto store_l1_and_l2 =
      [&](const PreparedPromptPlan &plan,
          std::optional<IncrementalMessagePrefix> new_prefix) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto store_time = std::chrono::steady_clock::now();
        if (l1_capacity_ > 0U) {
          if (const auto it = l1_index_.find(l1_key); it != l1_index_.end()) {
            it->second->plan = plan;
            it->second->stored_at = store_time;
            l1_lru_.splice(l1_lru_.begin(), l1_lru_, it->second);
          } else {
            while (l1_lru_.size() >= l1_capacity_) {
              l1_index_.erase(l1_lru_.back().key);
              l1_lru_.pop_back();
            }
            l1_lru_.push_front(
                L1Entry{.key = l1_key, .plan = plan, .stored_at = store_time});
            l1_index_[l1_key] = l1_lru_.begin();
          }
        }
        if (l2_capacity_ > 0U && new_prefix.has_value() && !prefix_keys.empty()) {
          const L1Key pkey = prefix_keys.back();
          new_prefix->prefix_key_hash = pkey.lo;
          new_prefix->prefix_key_hash_hi = pkey.hi;
          if (const auto it = l2_index_.find(pkey); it != l2_index_.end()) {
            it->second->prefix = std::move(*new_prefix);
            l2_lru_.splice(l2_lru_.begin(), l2_lru_, it->second);
          } else {
            while (l2_lru_.size() >= l2_capacity_) {
              l2_index_.erase(l2_lru_.back().key);
              l2_lru_.pop_back();
            }
            l2_lru_.push_front(
                L2Entry{.key = pkey, .prefix = std::move(*new_prefix)});
            l2_index_[pkey] = l2_lru_.begin();
          }
        }
      };

  // --- L2 (+ L3) incremental prefix path ---
  if (l2_capacity_ > 0U && msg_count >= 2U) {
    std::optional<IncrementalMessagePrefix> matched_prefix;
    std::size_t matched_k = 0;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (std::size_t k = msg_count - 1U; k >= 1U; --k) {
        const auto it = l2_index_.find(prefix_keys[k - 1U]);
        if (it == l2_index_.end() || it->second->prefix.message_count != k) {
          continue;
        }
        const std::string delta_first_role = message_role(normalized_messages[k]);
        if (it->second->prefix.last_message_role == "tool" &&
            delta_first_role == "tool") {
          continue;
        }
        matched_prefix = it->second->prefix;
        matched_k = k;
        l2_lru_.splice(l2_lru_.begin(), l2_lru_, it->second);
        break;
      }
    }

    if (matched_prefix.has_value() && !matched_prefix->prefix_tokens.empty()) {
      // Check L3 exact assistant turn token splice when delta starts with an assistant turn.
      std::optional<AssistantTurnTokenRecord> l3_match;
      if (l3_capacity_ > 0U &&
          message_role(normalized_messages[matched_k]) == "assistant" &&
          matched_k + 1U < msg_count) {
        OrderedJson norm_asst = normalized_messages[matched_k];
        normalize_single_message_ordered(norm_asst);

        DualHasher scoped_ah;
        scoped_ah.feed_bytes("l3_model");
        scoped_ah.feed_bytes(model_id);
        scoped_ah.feed_json(norm_asst);
        const Hash128 sh = scoped_ah.finish();
        const L1Key skey{.lo = sh.lo, .hi = sh.hi};
        const Hash128 ah = hash_json_128(norm_asst);
        const L1Key akey{.lo = ah.lo, .hi = ah.hi};
        const Hash128 ch_scoped =
            compute_canonical_l3_assistant_key(norm_asst, model_id);
        const L1Key ckey_scoped{.lo = ch_scoped.lo, .hi = ch_scoped.hi};
        const Hash128 ch_unscoped =
            compute_canonical_l3_assistant_key(norm_asst, {});
        const L1Key ckey_unscoped{.lo = ch_unscoped.lo, .hi = ch_unscoped.hi};

        std::lock_guard<std::mutex> lock(mutex_);
        std::optional<std::list<L3Entry>::iterator> matched_l3;
        if (const auto it = l3_index_.find(skey); it != l3_index_.end()) {
          matched_l3 = it->second;
        } else if (const auto it2 = l3_index_.find(akey);
                   it2 != l3_index_.end()) {
          matched_l3 = it2->second;
        } else if (const auto cit = l3_canonical_index_.find(ckey_scoped);
                   cit != l3_canonical_index_.end()) {
          matched_l3 = cit->second;
        } else if (const auto cit2 = l3_canonical_index_.find(ckey_unscoped);
                   cit2 != l3_canonical_index_.end()) {
          matched_l3 = cit2->second;
        }
        if (matched_l3.has_value() &&
            !(*matched_l3)->record.exact_turn_tokens.empty()) {
          l3_match = (*matched_l3)->record;
          l3_lru_.splice(l3_lru_.begin(), l3_lru_, *matched_l3);
        }
      }

      const std::size_t delta_start =
          l3_match.has_value() ? (matched_k + 1U) : matched_k;
      const std::string_view prev_role =
          l3_match.has_value()
              ? std::string_view("assistant")
              : std::string_view(matched_prefix->last_message_role);

      OrderedJson delta_messages = OrderedJson::array();
      for (std::size_t i = delta_start; i < msg_count; ++i) {
        delta_messages.push_back(normalized_messages[i]);
      }

      std::vector<std::size_t> delta_explicit_indices;
      for (const std::size_t idx : explicit_indices) {
        if (idx >= delta_start) {
          delta_explicit_indices.push_back(idx - delta_start);
        }
      }

      const OrderedJson *prev_asst_ptr =
          (l3_match.has_value() && matched_k < msg_count)
              ? &normalized_messages[matched_k]
              : nullptr;
      auto delta_res =
          tmpl.metadata().uses_muse_channel_atem
              ? try_render_and_encode_muse_delta_turns(
                    tmpl, tok, prev_role, normalized_messages, matched_k,
                    prev_asst_ptr, delta_messages, normalized_tools,
                    template_kwargs, /*add_generation_prompt=*/true,
                    is_cancelled)
              : (tmpl.metadata().uses_deepseek_v41_dsml
                     ? try_render_and_encode_dsv41_delta_turns(
                           tmpl, tok, prev_role, prev_asst_ptr, delta_messages,
                           normalized_tools, template_kwargs,
                           /*add_generation_prompt=*/true, is_cancelled)
                     : try_render_and_encode_delta_turns(
                           tmpl, tok, prev_role, delta_messages,
                           template_kwargs, /*add_generation_prompt=*/true,
                           delta_explicit_indices, is_cancelled));
      if (delta_res.has_value()) {
        std::vector<std::int32_t> combined_tokens;
        const std::size_t l3_tok_count =
            l3_match.has_value() ? l3_match->exact_turn_tokens.size() : 0U;
        combined_tokens.reserve(matched_prefix->prefix_tokens.size() +
                                l3_tok_count + delta_res->delta_tokens.size());
        combined_tokens.insert(combined_tokens.end(),
                               matched_prefix->prefix_tokens.begin(),
                               matched_prefix->prefix_tokens.end());
        if (l3_match.has_value()) {
          combined_tokens.insert(combined_tokens.end(),
                                 l3_match->exact_turn_tokens.begin(),
                                 l3_match->exact_turn_tokens.end());
        }
        const std::size_t delta_tok_base = combined_tokens.size();
        combined_tokens.insert(combined_tokens.end(),
                               delta_res->delta_tokens.begin(),
                               delta_res->delta_tokens.end());

        const std::size_t history_tok_end =
            delta_tok_base + delta_res->delta_history_token_count;

        std::vector<PrefixCheckpointTarget> checkpoints =
            matched_prefix->prefix_checkpoints;
        if (l3_match.has_value()) {
          // If caller explicitly pinned the L3 assistant message itself:
          if (std::binary_search(explicit_indices.begin(),
                                 explicit_indices.end(), matched_k)) {
            checkpoints.push_back(PrefixCheckpointTarget{
                .token_offset = static_cast<std::uint32_t>(delta_tok_base),
                .kind = PrefixCheckpointKind::SharedPinned,
                .pin = true,
            });
          }
        }
        for (const std::size_t rel_off :
             delta_res->extra_boundary_token_offsets) {
          if (rel_off > 0U) {
            checkpoints.push_back(PrefixCheckpointTarget{
                .token_offset =
                    static_cast<std::uint32_t>(delta_tok_base + rel_off),
                .kind = PrefixCheckpointKind::SharedPinned,
                .pin = true,
            });
          }
        }
        // Always add <think>-independent PreGenHistory checkpoint.
        if (history_tok_end > 0U && history_tok_end < combined_tokens.size()) {
          checkpoints.push_back(PrefixCheckpointTarget{
              .token_offset = static_cast<std::uint32_t>(history_tok_end),
              .kind = PrefixCheckpointKind::PreGenHistory,
              .pin = false,
          });
        }
        checkpoints = normalize_checkpoints(std::move(checkpoints),
                                            combined_tokens.size());

        // Preserve pinned/structural checkpoints for future L2 turns (exclude stale PreGenHistory).
        std::vector<PrefixCheckpointTarget> next_prefix_ckpts;
        next_prefix_ckpts.reserve(checkpoints.size());
        for (const auto &c : checkpoints) {
          if (c.kind == PrefixCheckpointKind::SharedPinned) {
            next_prefix_ckpts.push_back(c);
          }
        }

        IncrementalMessagePrefix next_prefix;
        next_prefix.message_count = msg_count;
        next_prefix.last_message_role =
            message_role(normalized_messages[msg_count - 1U]);
        if (!l3_match.has_value() && !matched_prefix->rendered_prefix_text.empty() &&
            matched_prefix->rendered_prefix_text.size() +
                    delta_res->delta_history_byte_end <=
                kMaxCachedPrefixTextBytes) {
          next_prefix.rendered_prefix_text.reserve(
              matched_prefix->rendered_prefix_text.size() +
              delta_res->delta_history_byte_end);
          next_prefix.rendered_prefix_text = matched_prefix->rendered_prefix_text;
          const std::size_t text_base = next_prefix.rendered_prefix_text.size();
          next_prefix.rendered_prefix_text.append(
              delta_res->delta_text.data(), delta_res->delta_history_byte_end);
          next_prefix.literal_spans = matched_prefix->literal_spans;
          for (const ByteSpan span : delta_res->delta_literal_spans) {
            if (span.end <= delta_res->delta_history_byte_end) {
              next_prefix.literal_spans.push_back(
                  ByteSpan{.begin = text_base + span.begin,
                           .end = text_base + span.end});
            }
          }
        }
        next_prefix.prefix_tokens.assign(
            combined_tokens.begin(),
            combined_tokens.begin() +
                static_cast<std::ptrdiff_t>(history_tok_end));
        next_prefix.prefix_checkpoints = std::move(next_prefix_ckpts);

        PreparedPromptPlan plan;
        plan.full_request_hash = full_digest.lo;
        plan.system_tools_sig_hash = system_tools_sig_hash;
        plan.session_id_hash = session_id_hash;
        plan.session_id = std::move(session_id);
        const std::size_t combined_total = combined_tokens.size();
        plan.prompt_tokens = std::make_shared<const std::vector<std::int32_t>>(
            std::move(combined_tokens));
        plan.checkpoint_targets = std::move(checkpoints);
        if (history_tok_end > 0U && history_tok_end < combined_total) {
          plan.pregen_history_token_offset = history_tok_end;
        }
        plan.prompt_opens_think = delta_res->prompt_opens_think;

        l2_hits_.fetch_add(1U, std::memory_order_relaxed);
        if (l3_match.has_value()) {
          l3_hits_.fetch_add(1U, std::memory_order_relaxed);
        }
        store_l1_and_l2(plan, std::move(next_prefix));
        return plan;
      }
    }
  }

  // --- Full 1-pass render + semantic boundary extraction ---
  check_cancelled(is_cancelled);

  const ChatRenderResult rendered = tmpl.render_ordered(
      normalized_messages, normalized_tools, template_kwargs,
      /*add_generation_prompt=*/true);
  if (rendered.prompt_text.empty()) {
    throw std::invalid_argument("rendered prompt is empty");
  }

  check_cancelled(is_cancelled);

  // 1. Locate history_byte_end (add_generation_prompt=false end, <think>-independent).
  std::optional<std::size_t> history_byte_end =
      find_chatml_history_byte_end(rendered.prompt_text, rendered.literal_spans);
  if (!history_byte_end.has_value()) {
    // Fallback for non-ChatML custom templates: render without generation prompt.
    const ChatRenderResult no_gen = tmpl.render_ordered(
        normalized_messages, normalized_tools, template_kwargs,
        /*add_generation_prompt=*/false);
    if (!no_gen.prompt_text.empty() &&
        no_gen.prompt_text.size() < rendered.prompt_text.size() &&
        rendered.prompt_text.starts_with(no_gen.prompt_text)) {
      history_byte_end = no_gen.prompt_text.size();
    }
  }

  const std::size_t scan_limit =
      history_byte_end.value_or(rendered.prompt_text.size());

  // 2. Locate system_tools_byte_end:
  //    Fast path: ChatML <|im_start|>system...<|im_end|>\n.
  //    Fallback: Template-agnostic prefix render for Gemma-4, Llama-3, Mistral,
  //    or custom Jinja templates when tools or leading system/developer exist.
  const std::optional<std::size_t> chatml_system_byte_end =
      find_system_tools_byte_end(rendered.prompt_text, scan_limit,
                                 tmpl.metadata().bos_token,
                                 rendered.literal_spans);
  std::optional<std::size_t> system_tools_byte_end = chatml_system_byte_end;
  if (!system_tools_byte_end.has_value()) {
    const bool has_tools =
        normalized_tools.is_array() && !normalized_tools.empty();
    std::size_t sys_k = 0U;
    while (sys_k < msg_count) {
      const std::string role = message_role(normalized_messages[sys_k]);
      if (role == "system" || role == "developer") {
        ++sys_k;
      } else {
        break;
      }
    }
    if (has_tools || sys_k > 0U) {
      if (sys_k == msg_count) {
        if (history_byte_end.has_value() && *history_byte_end > 0U) {
          system_tools_byte_end = *history_byte_end;
        }
      } else {
        OrderedJson sys_slice = OrderedJson::array();
        for (std::size_t i = 0U; i < sys_k; ++i) {
          sys_slice.push_back(normalized_messages[i]);
        }
        try {
          const ChatRenderResult sys_rendered = tmpl.render_ordered(
              sys_slice, normalized_tools, template_kwargs,
              /*add_generation_prompt=*/false);
          if (!sys_rendered.prompt_text.empty() &&
              sys_rendered.prompt_text.size() <= scan_limit &&
              rendered.prompt_text.starts_with(sys_rendered.prompt_text)) {
            system_tools_byte_end = sys_rendered.prompt_text.size();
          }
        } catch (...) {
        }

        if (!system_tools_byte_end.has_value()) {
          static constexpr std::string_view kSysProbe =
              "__MIV_SYS_PROBE_ANCHOR__";
          OrderedJson probe_msgs = std::move(sys_slice);
          probe_msgs.push_back(OrderedJson{
              {"role", "user"},
              {"content", std::string(kSysProbe)},
          });
          try {
            const ChatRenderResult probe = tmpl.render_ordered(
                probe_msgs, normalized_tools, template_kwargs,
                /*add_generation_prompt=*/false);
            const std::size_t marker_pos = probe.prompt_text.find(kSysProbe);
            bool has_real_prefix = (sys_k > 0U);
            if (!has_real_prefix && has_tools &&
                marker_pos != std::string::npos) {
              const ChatRenderResult probe_no_tools = tmpl.render_ordered(
                  probe_msgs, OrderedJson(), template_kwargs,
                  /*add_generation_prompt=*/false);
              const std::size_t no_tools_pos =
                  probe_no_tools.prompt_text.find(kSysProbe);
              has_real_prefix =
                  (no_tools_pos != marker_pos) ||
                  (probe.prompt_text.substr(0U, marker_pos) !=
                   probe_no_tools.prompt_text.substr(
                       0U, std::min(no_tools_pos,
                                    probe_no_tools.prompt_text.size())));
            }
            if (has_real_prefix && marker_pos != std::string::npos &&
                marker_pos > 0U) {
              const std::size_t max_cmp = std::min(marker_pos, scan_limit);
              std::size_t common = 0U;
              while (common < max_cmp &&
                     rendered.prompt_text[common] == probe.prompt_text[common]) {
                ++common;
              }
              if (common > 0U) {
                system_tools_byte_end = common;
              }
            }
          } catch (...) {
          }
        }
      }
    }
  }

  // 3. Collect all byte boundaries for a SINGLE encode_with_boundaries pass.
  struct PendingBoundary {
    std::size_t byte_offset = 0;
    PrefixCheckpointKind kind = PrefixCheckpointKind::SessionAnchor;
    bool pin = false;
    bool is_auto_system = false;
    bool is_history_end = false;
  };
  std::vector<PendingBoundary> pending;
  pending.reserve(2U + explicit_indices.size());

  if (system_tools_byte_end.has_value() && *system_tools_byte_end > 0U &&
      *system_tools_byte_end <= rendered.prompt_text.size()) {
    pending.push_back(PendingBoundary{
        .byte_offset = *system_tools_byte_end,
        .kind = PrefixCheckpointKind::SharedPinned,
        .pin = true,
        .is_auto_system = true,
        .is_history_end = false,
    });
  }

  if (!explicit_indices.empty()) {
    const auto turn_ends = collect_turn_end_offsets(
        rendered.prompt_text, scan_limit, rendered.literal_spans);
    const auto mapping = build_logical_turn_mapping(
        normalized_messages, chatml_system_byte_end.has_value());
    const bool turns_match = (turn_ends.size() == mapping.total_turns);
    for (const std::size_t msg_idx : explicit_indices) {
      std::size_t byte_off = 0;
      if (turns_match) {
        const std::size_t turn_idx = mapping.msg_to_turn[msg_idx];
        if (turn_idx < turn_ends.size()) {
          byte_off = turn_ends[turn_idx];
        }
      } else if (msg_idx + 1U == msg_count && history_byte_end.has_value()) {
        byte_off = *history_byte_end;
      }
      if (byte_off > 0U && byte_off <= rendered.prompt_text.size()) {
        pending.push_back(PendingBoundary{
            .byte_offset = byte_off,
            .kind = PrefixCheckpointKind::SharedPinned,
            .pin = true,
            .is_auto_system = false,
            .is_history_end = false,
        });
      }
    }
  }

  std::optional<std::size_t> history_pending_idx;
  if (history_byte_end.has_value() && *history_byte_end > 0U &&
      *history_byte_end < rendered.prompt_text.size()) {
    history_pending_idx = pending.size();
    pending.push_back(PendingBoundary{
        .byte_offset = *history_byte_end,
        .kind = PrefixCheckpointKind::PreGenHistory,
        .pin = false,
        .is_auto_system = false,
        .is_history_end = true,
    });
  }

  std::vector<std::size_t> byte_boundaries;
  byte_boundaries.reserve(pending.size());
  for (const auto &p : pending) {
    byte_boundaries.push_back(p.byte_offset);
  }

  EncodeOptions encode_opts;
  encode_opts.is_cancelled = is_cancelled;
  const BoundaryEncodedText encoded = tok.encode_with_boundaries(
      rendered.prompt_text, byte_boundaries, encode_opts,
      rendered.literal_spans);

  if (encoded.input_ids.empty()) {
    throw std::invalid_argument("rendered prompt produced zero tokens");
  }

  std::vector<std::int32_t> prompt_tokens = to_int32_tokens(encoded.input_ids);
  const std::size_t total_tokens = prompt_tokens.size();

  std::vector<PrefixCheckpointTarget> checkpoints;
  checkpoints.reserve(pending.size());
  std::size_t history_tok_end = 0;

  for (std::size_t i = 0; i < pending.size(); ++i) {
    const std::size_t tok_off =
        encoded.boundaries[i].exact_frontier.value_or(
            encoded.boundaries[i].stable_frontier);
    if (pending[i].is_history_end) {
      history_tok_end = tok_off;
    }
    if (tok_off == 0U || tok_off >= total_tokens) {
      continue;
    }
    if (pending[i].is_auto_system && !tools_pinned && !system_pinned &&
        tok_off < kAutoPinSystemMinTokens) {
      continue;
    }
    checkpoints.push_back(PrefixCheckpointTarget{
        .token_offset = static_cast<std::uint32_t>(tok_off),
        .kind = pending[i].kind,
        .pin = pending[i].pin,
    });
  }

  checkpoints = normalize_checkpoints(std::move(checkpoints), total_tokens);

  // Build L2 prefix cache record if we have a verified ChatML turn-closed history boundary
  // or a DeepSeek-V4.1 history boundary with drop_thinking disabled.
  const bool dsv41_l2_eligible =
      tmpl.metadata().uses_deepseek_v41_dsml &&
      !dsv41_effective_drop_thinking(normalized_tools, template_kwargs) &&
      history_tok_end > 0U && history_tok_end < total_tokens;
  const bool muse_l2_eligible =
      tmpl.metadata().uses_muse_channel_atem && history_byte_end.has_value() &&
      std::string_view(rendered.prompt_text)
          .substr(0, *history_byte_end)
          .ends_with("<|eot|>");
  std::optional<IncrementalMessagePrefix> new_prefix;
  if (l2_capacity_ > 0U && msg_count > 0U && history_byte_end.has_value() &&
      history_pending_idx.has_value() && history_tok_end > 0U &&
      history_tok_end < total_tokens &&
      (ends_with_chatml_turn_close(std::string_view(rendered.prompt_text)
                                       .substr(0, *history_byte_end)) ||
       dsv41_l2_eligible || muse_l2_eligible)) {
    IncrementalMessagePrefix pref;
    pref.message_count = msg_count;
    pref.last_message_role = message_role(normalized_messages[msg_count - 1U]);
    if (*history_byte_end <= kMaxCachedPrefixTextBytes) {
      pref.rendered_prefix_text =
          rendered.prompt_text.substr(0, *history_byte_end);
      for (const ByteSpan span : rendered.literal_spans) {
        if (span.end <= *history_byte_end) {
          pref.literal_spans.push_back(span);
        }
      }
    }
    pref.prefix_tokens.assign(
        prompt_tokens.begin(),
        prompt_tokens.begin() + static_cast<std::ptrdiff_t>(history_tok_end));
    for (const auto &c : checkpoints) {
      if (c.kind == PrefixCheckpointKind::SharedPinned) {
        pref.prefix_checkpoints.push_back(c);
      }
    }
    new_prefix = std::move(pref);
  }

  PreparedPromptPlan plan;
  plan.full_request_hash = full_digest.lo;
  plan.system_tools_sig_hash = system_tools_sig_hash;
  plan.session_id_hash = session_id_hash;
  plan.session_id = std::move(session_id);
  plan.prompt_tokens = std::make_shared<const std::vector<std::int32_t>>(
      std::move(prompt_tokens));
  plan.checkpoint_targets = std::move(checkpoints);
  if (history_tok_end > 0U && history_tok_end < total_tokens) {
    plan.pregen_history_token_offset = history_tok_end;
  }
  plan.prompt_opens_think = rendered.prompt_opens_think;

  store_l1_and_l2(plan, std::move(new_prefix));
  return plan;
}

void PromptPreparationCache::record_assistant_turn_tokens(
    const OrderedJson &assistant_message,
    std::vector<std::int32_t> exact_turn_tokens,
    std::string_view model_id) {
  if (l3_capacity_ == 0U || exact_turn_tokens.empty() ||
      !assistant_message.is_object()) {
    return;
  }
  OrderedJson norm_msg = assistant_message;
  normalize_single_message_ordered(norm_msg);

  Hash128 digest{};
  if (!model_id.empty()) {
    DualHasher h;
    h.feed_bytes("l3_model");
    h.feed_bytes(model_id);
    h.feed_json(norm_msg);
    digest = h.finish();
  } else {
    digest = hash_json_128(norm_msg);
  }
  const L1Key key{.lo = digest.lo, .hi = digest.hi};
  const Hash128 canon_digest =
      compute_canonical_l3_assistant_key(norm_msg, model_id);
  const L1Key canon_key{.lo = canon_digest.lo, .hi = canon_digest.hi};
  AssistantTurnTokenRecord rec{
      .assistant_msg_hash = digest.lo,
      .assistant_msg_hash_hi = digest.hi,
      .exact_turn_tokens = std::move(exact_turn_tokens),
  };

  std::lock_guard<std::mutex> lock(mutex_);
  if (const auto it = l3_index_.find(key); it != l3_index_.end()) {
    if (const auto cit = l3_canonical_index_.find(it->second->canonical_key);
        cit != l3_canonical_index_.end() && cit->second == it->second) {
      l3_canonical_index_.erase(cit);
    }
    it->second->canonical_key = canon_key;
    it->second->record = std::move(rec);
    l3_lru_.splice(l3_lru_.begin(), l3_lru_, it->second);
    l3_canonical_index_[canon_key] = it->second;
    return;
  }
  while (l3_lru_.size() >= l3_capacity_) {
    const auto back_it = std::prev(l3_lru_.end());
    l3_index_.erase(back_it->key);
    if (const auto cit = l3_canonical_index_.find(back_it->canonical_key);
        cit != l3_canonical_index_.end() && cit->second == back_it) {
      l3_canonical_index_.erase(cit);
    }
    l3_lru_.pop_back();
  }
  l3_lru_.push_front(L3Entry{
      .key = key, .canonical_key = canon_key, .record = std::move(rec)});
  l3_index_[key] = l3_lru_.begin();
  l3_canonical_index_[canon_key] = l3_lru_.begin();
}

void PromptPreparationCache::clear() {
  std::lock_guard<std::mutex> lock(mutex_);
  l1_index_.clear();
  l1_lru_.clear();
  l2_index_.clear();
  l2_lru_.clear();
  l3_index_.clear();
  l3_canonical_index_.clear();
  l3_lru_.clear();
}

} // namespace omlx::m5::serve
