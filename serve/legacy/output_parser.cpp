#include "serve/output_parser.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

namespace omlx::m5::serve {
namespace {

constexpr std::string_view kThinkOpen = "<think>";
constexpr std::string_view kThinkClose = "</think>";
constexpr std::string_view kToolOpen = "<tool_call>";
constexpr std::string_view kToolClose = "</tool_call>";
constexpr std::string_view kFunctionOpen = "<function=";
constexpr std::string_view kFunctionClose = "</function>";
constexpr std::string_view kParamOpen = "<parameter=";
constexpr std::string_view kParamClose = "</parameter>";
constexpr std::string_view kReplacementChar = "\xEF\xBF\xBD";
constexpr std::size_t kMaxNestedParamNameLen = 128;

std::size_t longest_suffix_matching_prefix(std::string_view text,
                                           std::string_view needle) noexcept {
  if (needle.size() <= 1 || text.empty()) {
    return 0;
  }
  const std::size_t max_len = std::min(text.size(), needle.size() - 1);
  for (std::size_t len = max_len; len > 0; --len) {
    if (text.substr(text.size() - len) == needle.substr(0, len)) {
      return len;
    }
  }
  return 0;
}

std::string_view trim_ascii(std::string_view text) noexcept {
  while (!text.empty() &&
         std::isspace(static_cast<unsigned char>(text.front()))) {
    text.remove_prefix(1);
  }
  while (!text.empty() &&
         std::isspace(static_cast<unsigned char>(text.back()))) {
    text.remove_suffix(1);
  }
  return text;
}

std::size_t leading_ascii_ws(std::string_view text) noexcept {
  std::size_t pos = 0;
  while (pos < text.size() &&
         std::isspace(static_cast<unsigned char>(text[pos]))) {
    ++pos;
  }
  return pos;
}

std::string_view strip_single_edge_newlines(std::string_view text) noexcept {
  if (text.starts_with("\r\n")) {
    text.remove_prefix(2);
  } else if (text.starts_with('\n')) {
    text.remove_prefix(1);
  }
  if (text.ends_with("\r\n")) {
    text.remove_suffix(2);
  } else if (text.ends_with('\n')) {
    text.remove_suffix(1);
  }
  return text;
}

void append_json_escaped(std::string &dst, std::string_view src) {
  static constexpr char kHex[] = "0123456789abcdef";
  for (const unsigned char ch : src) {
    switch (ch) {
    case '"':
      dst.append("\\\"");
      break;
    case '\\':
      dst.append("\\\\");
      break;
    case '\b':
      dst.append("\\b");
      break;
    case '\f':
      dst.append("\\f");
      break;
    case '\n':
      dst.append("\\n");
      break;
    case '\r':
      dst.append("\\r");
      break;
    case '\t':
      dst.append("\\t");
      break;
    default:
      if (ch < 0x20U) {
        dst.append("\\u00");
        dst.push_back(kHex[(ch >> 4U) & 0x0FU]);
        dst.push_back(kHex[ch & 0x0FU]);
      } else {
        dst.push_back(static_cast<char>(ch));
      }
      break;
    }
  }
}

std::string encode_json_string(std::string_view src) {
  std::string out;
  out.reserve(src.size() + 2);
  out.push_back('"');
  append_json_escaped(out, src);
  out.push_back('"');
  return out;
}

bool is_typed_non_string_param(std::string_view schema_type) noexcept {
  return schema_type == "number" || schema_type == "integer" ||
         schema_type == "boolean" || schema_type == "object" ||
         schema_type == "array";
}

// Find matching </parameter> respecting nested <parameter=NAME>...</parameter>.
std::size_t find_matching_param_close(std::string_view text,
                                      std::size_t start) noexcept {
  std::size_t pos = start;
  std::size_t depth = 0;
  while (pos < text.size()) {
    const std::size_t lt = text.find('<', pos);
    if (lt == std::string_view::npos) {
      return std::string_view::npos;
    }
    const std::string_view rem = text.substr(lt);
    if (rem.starts_with(kParamClose)) {
      if (depth == 0) {
        return lt;
      }
      --depth;
      pos = lt + kParamClose.size();
      continue;
    }
    if (rem.starts_with(kParamOpen)) {
      std::size_t scan = kParamOpen.size();
      bool matched = false;
      while (scan < rem.size() && (scan - kParamOpen.size()) <= kMaxNestedParamNameLen) {
        if (rem[scan] == '>') {
          if (scan > kParamOpen.size()) {
            ++depth;
          }
          pos = lt + scan + 1;
          matched = true;
          break;
        }
        if (rem[scan] == '\n' || rem[scan] == '\r' || rem[scan] == '<') {
          break;
        }
        ++scan;
      }
      if (matched) {
        continue;
      }
    }
    pos = lt + 1;
  }
  return std::string_view::npos;
}

bool is_valid_utf8_sequence(std::string_view bytes, std::size_t &seq_len,
                            bool &incomplete) noexcept {
  incomplete = false;
  seq_len = 1;
  if (bytes.empty()) {
    return false;
  }
  const auto b0 = static_cast<unsigned char>(bytes[0]);
  if (b0 < 0x80U) {
    seq_len = 1;
    return true;
  }
  if (b0 >= 0xC2U && b0 <= 0xDFU) {
    if (bytes.size() < 2) {
      incomplete = true;
      return false;
    }
    const auto b1 = static_cast<unsigned char>(bytes[1]);
    if ((b1 & 0xC0U) != 0x80U) {
      return false;
    }
    seq_len = 2;
    return true;
  }
  if (b0 >= 0xE0U && b0 <= 0xEFU) {
    if (bytes.size() >= 2) {
      const auto b1 = static_cast<unsigned char>(bytes[1]);
      if ((b1 & 0xC0U) != 0x80U) {
        return false;
      }
      if (b0 == 0xE0U && b1 < 0xA0U) {
        return false; // Overlong
      }
      if (b0 == 0xEDU && b1 >= 0xA0U) {
        return false; // UTF-16 surrogate
      }
    }
    if (bytes.size() < 3) {
      incomplete = true;
      return false;
    }
    const auto b2 = static_cast<unsigned char>(bytes[2]);
    if ((b2 & 0xC0U) != 0x80U) {
      return false;
    }
    seq_len = 3;
    return true;
  }
  if (b0 >= 0xF0U && b0 <= 0xF4U) {
    if (bytes.size() >= 2) {
      const auto b1 = static_cast<unsigned char>(bytes[1]);
      if ((b1 & 0xC0U) != 0x80U) {
        return false;
      }
      if (b0 == 0xF0U && b1 < 0x90U) {
        return false; // Overlong
      }
      if (b0 == 0xF4U && b1 > 0x8FU) {
        return false; // > U+10FFFF
      }
    }
    if (bytes.size() >= 3) {
      const auto b2 = static_cast<unsigned char>(bytes[2]);
      if ((b2 & 0xC0U) != 0x80U) {
        return false;
      }
    }
    if (bytes.size() < 4) {
      incomplete = true;
      return false;
    }
    const auto b3 = static_cast<unsigned char>(bytes[3]);
    if ((b3 & 0xC0U) != 0x80U) {
      return false;
    }
    seq_len = 4;
    return true;
  }
  return false;
}

nlohmann::ordered_json parse_xml_param_value(std::string_view raw_value,
                                             std::string_view schema_type) {
  const std::string_view value = strip_single_edge_newlines(raw_value);
  if (schema_type == "string" || value.empty()) {
    return std::string(value);
  }
  const std::string_view trimmed = trim_ascii(value);
  if (trimmed.empty()) {
    return std::string(value);
  }
  const bool looks_json_literal =
      trimmed == "true" || trimmed == "false" || trimmed == "null" ||
      trimmed.front() == '{' || trimmed.front() == '[' ||
      trimmed.front() == '-' ||
      std::isdigit(static_cast<unsigned char>(trimmed.front()));
  if (looks_json_literal || schema_type == "integer" ||
      schema_type == "number" || schema_type == "boolean" ||
      schema_type == "object" || schema_type == "array") {
    try {
      auto parsed = nlohmann::ordered_json::parse(trimmed);
      if (schema_type.empty() ||
          (schema_type == "boolean" && parsed.is_boolean()) ||
          (schema_type == "integer" && parsed.is_number_integer()) ||
          (schema_type == "number" && parsed.is_number()) ||
          (schema_type == "object" && parsed.is_object()) ||
          (schema_type == "array" && parsed.is_array())) {
        return parsed;
      }
    } catch (...) {
      // Fallback to raw string.
    }
  }
  return std::string(value);
}

} // namespace

OutputParser::OutputParser(OutputParserOptions options)
    : options_(std::move(options)) {
  // Drop any empty stop strings defensively.
  std::erase_if(options_.stop_strings,
                [](const std::string &s) { return s.empty(); });
  if (options_.enable_thinking_split && options_.initial_in_thinking) {
    state_ = State::Thinking;
  }
}

std::string OutputParser::decode_utf8(std::string_view raw_bytes,
                                      bool flushing) {
  utf8_pending_.append(raw_bytes);
  std::string out;
  out.reserve(utf8_pending_.size());
  std::size_t pos = 0;
  while (pos < utf8_pending_.size()) {
    std::size_t seq_len = 0;
    bool incomplete = false;
    const std::string_view rem(utf8_pending_.data() + pos,
                               utf8_pending_.size() - pos);
    if (is_valid_utf8_sequence(rem, seq_len, incomplete)) {
      out.append(rem.substr(0, seq_len));
      pos += seq_len;
      continue;
    }
    if (incomplete && !flushing) {
      break;
    }
    out.append(kReplacementChar);
    pos += 1;
  }
  utf8_pending_.erase(0, pos);
  return out;
}

std::string OutputParser::apply_stop_strings(std::string_view valid_utf8,
                                             bool flushing) {
  if (options_.stop_strings.empty()) {
    return std::string(valid_utf8);
  }
  stop_buffer_.append(valid_utf8);

  std::size_t earliest_pos = std::string::npos;
  const std::string *matched_stop = nullptr;
  for (const auto &stop : options_.stop_strings) {
    const std::size_t pos = stop_buffer_.find(stop);
    if (pos != std::string::npos && pos < earliest_pos) {
      earliest_pos = pos;
      matched_stop = &stop;
    }
  }
  if (earliest_pos != std::string::npos) {
    std::string released = stop_buffer_.substr(0, earliest_pos);
    stop_buffer_.clear();
    stopped_by_string_ = true;
    matched_stop_string_ = *matched_stop;
    return released;
  }
  if (flushing) {
    std::string released = std::move(stop_buffer_);
    stop_buffer_.clear();
    return released;
  }

  std::size_t holdback = 0;
  for (const auto &stop : options_.stop_strings) {
    holdback =
        std::max(holdback, longest_suffix_matching_prefix(stop_buffer_, stop));
  }
  const std::size_t release_len = stop_buffer_.size() - holdback;
  std::string released = stop_buffer_.substr(0, release_len);
  stop_buffer_.erase(0, release_len);
  return released;
}

void OutputParser::emit_content(std::string_view text, OutputDelta &out) {
  while (!text.empty() && skip_post_think_newlines_ > 0) {
    if (text.starts_with("\r\n")) {
      text.remove_prefix(2);
      --skip_post_think_newlines_;
    } else if (text.front() == '\n') {
      text.remove_prefix(1);
      --skip_post_think_newlines_;
    } else {
      skip_post_think_newlines_ = 0;
      break;
    }
  }
  if (!text.empty()) {
    skip_post_think_newlines_ = 0;
    out.content.append(text);
  }
}

void OutputParser::emit_reasoning(std::string_view text, OutputDelta &out) {
  if (skip_leading_think_newline_ && !text.empty()) {
    if (text.starts_with("\r\n")) {
      text.remove_prefix(2);
    } else if (text.front() == '\n') {
      text.remove_prefix(1);
    }
    skip_leading_think_newline_ = false;
  }
  if (!text.empty()) {
    out.reasoning.append(text);
  }
}

void OutputParser::reset_tool_state() {
  tool_mode_ = ToolMode::Detect;
  tool_buffer_.clear();
  active_tool_ = ParsedToolCall{};
  active_tool_started_ = false;
  active_tool_ended_ = false;
  active_tool_members_ = 0;
  xml_param_name_.clear();
  xml_param_type_.clear();
  xml_param_is_buffered_ = false;
  xml_nested_param_depth_ = 0;
  xml_str_tail_.clear();
  xml_buffered_value_.clear();
}

std::string_view
OutputParser::lookup_param_schema_type(std::string_view fn_name,
                                       std::string_view param_name) const {
  const auto schema_it = options_.tool_param_types.find(std::string(fn_name));
  if (schema_it == options_.tool_param_types.end()) {
    return {};
  }
  const auto pit = schema_it->second.find(std::string(param_name));
  if (pit == schema_it->second.end()) {
    return {};
  }
  return pit->second;
}

void OutputParser::emit_tool_arg_delta(std::string_view partial_json,
                                       bool parameter_complete,
                                       OutputDelta &out) {
  if (partial_json.empty() && !parameter_complete) {
    return;
  }
  active_tool_.arguments.append(partial_json);
  if (!out.tool_arg_deltas.empty()) {
    auto &last = out.tool_arg_deltas.back();
    if (last.index == active_tool_.index && !last.parameter_complete) {
      last.partial_json.append(partial_json);
      last.parameter_complete = parameter_complete;
      return;
    }
  }
  out.tool_arg_deltas.push_back(ToolCallArgumentsDelta{
      .index = active_tool_.index,
      .partial_json = std::string(partial_json),
      .parameter_complete = parameter_complete,
  });
}

void OutputParser::emit_xml_string_raw(std::string_view bytes,
                                       OutputDelta &out) {
  if (bytes.empty()) {
    return;
  }
  xml_str_tail_.append(bytes);
  std::size_t keep = 0;
  if (xml_str_tail_.ends_with("\r\n")) {
    keep = 2;
  } else if (xml_str_tail_.ends_with('\r') || xml_str_tail_.ends_with('\n')) {
    keep = 1;
  }
  const std::size_t emit_count = xml_str_tail_.size() - keep;
  if (emit_count > 0) {
    std::string escaped;
    escaped.reserve(emit_count + 8);
    append_json_escaped(escaped,
                        std::string_view(xml_str_tail_).substr(0, emit_count));
    emit_tool_arg_delta(escaped, false, out);
    xml_str_tail_.erase(0, emit_count);
  }
}

void OutputParser::finish_xml_string_param(OutputDelta &out) {
  if (xml_str_tail_.ends_with("\r\n")) {
    xml_str_tail_.resize(xml_str_tail_.size() - 2);
  } else if (xml_str_tail_.ends_with('\n')) {
    xml_str_tail_.pop_back();
  }
  std::string tail_json;
  tail_json.reserve(xml_str_tail_.size() + 2);
  append_json_escaped(tail_json, xml_str_tail_);
  tail_json.push_back('"');
  emit_tool_arg_delta(tail_json, true, out);
  xml_str_tail_.clear();
  xml_param_name_.clear();
  xml_param_type_.clear();
  xml_nested_param_depth_ = 0;
  tool_mode_ = ToolMode::XmlParams;
}

void OutputParser::finish_xml_buffered_param(OutputDelta &out) {
  const auto parsed =
      parse_xml_param_value(xml_buffered_value_, xml_param_type_);
  std::string piece;
  piece.push_back(active_tool_members_++ == 0 ? '{' : ',');
  piece.append(encode_json_string(xml_param_name_));
  piece.push_back(':');
  piece.append(parsed.dump());
  emit_tool_arg_delta(piece, true, out);
  xml_buffered_value_.clear();
  xml_param_name_.clear();
  xml_param_type_.clear();
  xml_nested_param_depth_ = 0;
  tool_mode_ = ToolMode::XmlParams;
}

void OutputParser::finish_active_xml_tool(bool complete, OutputDelta &out) {
  if (!active_tool_started_ || active_tool_ended_) {
    return;
  }
  emit_tool_arg_delta(active_tool_members_ == 0 ? "{}" : "}", true, out);
  out.tool_ends.push_back(ToolCallEndDelta{
      .index = active_tool_.index,
      .complete = complete,
  });
  active_tool_ended_ = true;
  if (complete) {
    out.tool_calls.push_back(active_tool_);
  }
}

bool OutputParser::try_parse_json_tool_call(std::string_view body,
                                            ParsedToolCall &parsed) const {
  const std::string_view trimmed = trim_ascii(body);
  if (trimmed.empty() || trimmed.front() != '{') {
    return false;
  }
  try {
    const auto obj = nlohmann::ordered_json::parse(trimmed);
    if (!obj.is_object() || !obj.contains("name") ||
        !obj.at("name").is_string()) {
      return false;
    }
    parsed.name = obj.at("name").get<std::string>();
    if (parsed.name.empty()) {
      return false;
    }
    if (!obj.contains("arguments") || obj.at("arguments").is_null()) {
      parsed.arguments = "{}";
    } else if (obj.at("arguments").is_string()) {
      parsed.arguments = obj.at("arguments").get<std::string>();
    } else {
      parsed.arguments = obj.at("arguments").dump();
    }
    return true;
  } catch (...) {
    return false;
  }
}

bool OutputParser::try_parse_xml_tool_call(std::string_view body,
                                           ParsedToolCall &parsed) const {
  const std::size_t fn_pos = body.find(kFunctionOpen);
  if (fn_pos == std::string_view::npos) {
    return false;
  }
  const std::size_t name_begin = fn_pos + kFunctionOpen.size();
  const std::size_t name_end = body.find('>', name_begin);
  if (name_end == std::string_view::npos) {
    return false;
  }
  const std::string_view fn_name =
      trim_ascii(body.substr(name_begin, name_end - name_begin));
  if (fn_name.empty()) {
    return false;
  }

  const std::size_t cursor = name_end + 1;
  const std::size_t fn_close = body.find(kFunctionClose, cursor);
  const std::size_t fn_limit =
      fn_close == std::string_view::npos ? body.size() : fn_close;
  const std::string_view fn_body = body.substr(cursor, fn_limit - cursor);

  nlohmann::ordered_json args = nlohmann::ordered_json::object();

  std::size_t p_cursor = 0;
  while (p_cursor < fn_body.size()) {
    const std::size_t p_open = fn_body.find(kParamOpen, p_cursor);
    if (p_open == std::string_view::npos) {
      break;
    }
    const std::size_t pname_begin = p_open + kParamOpen.size();
    const std::size_t pname_end = fn_body.find('>', pname_begin);
    if (pname_end == std::string_view::npos) {
      return false;
    }
    const std::string_view pname =
        trim_ascii(fn_body.substr(pname_begin, pname_end - pname_begin));
    if (pname.empty()) {
      return false;
    }
    const std::size_t val_begin = pname_end + 1;
    const std::size_t val_end = find_matching_param_close(fn_body, val_begin);
    if (val_end == std::string_view::npos) {
      return false;
    }
    const std::string_view schema_type =
        lookup_param_schema_type(fn_name, pname);
    args[std::string(pname)] = parse_xml_param_value(
        fn_body.substr(val_begin, val_end - val_begin), schema_type);
    p_cursor = val_end + kParamClose.size();
  }

  parsed.name = std::string(fn_name);
  parsed.arguments = args.dump();
  return true;
}

bool OutputParser::try_parse_tool_call(std::string_view body,
                                       ParsedToolCall &parsed) const {
  if (try_parse_json_tool_call(body, parsed)) {
    return true;
  }
  return try_parse_xml_tool_call(body, parsed);
}

void OutputParser::process_tool_call(bool flushing, OutputDelta &out) {
  auto finish_buffered_block = [&](bool parse_as_json_only) {
    const std::size_t close_pos = tool_buffer_.find(kToolClose);
    if (close_pos == std::string::npos) {
      if (flushing) {
        std::string fallback(kToolOpen);
        fallback.append(tool_buffer_);
        reset_tool_state();
        state_ = State::Content;
        emit_content(fallback, out);
      }
      return;
    }
    const std::string_view body(tool_buffer_.data(), close_pos);
    ParsedToolCall parsed;
    const bool ok = parse_as_json_only ? try_parse_json_tool_call(body, parsed)
                                       : try_parse_tool_call(body, parsed);
    if (ok) {
      parsed.index = next_tool_index_++;
      parsed.id = options_.tool_call_id_prefix + std::to_string(parsed.index);
      out.tool_starts.push_back(ToolCallStartDelta{
          .index = parsed.index,
          .id = parsed.id,
          .name = parsed.name,
      });
      out.tool_arg_deltas.push_back(ToolCallArgumentsDelta{
          .index = parsed.index,
          .partial_json = parsed.arguments,
          .parameter_complete = true,
      });
      out.tool_ends.push_back(ToolCallEndDelta{
          .index = parsed.index,
          .complete = true,
      });
      out.tool_calls.push_back(std::move(parsed));
    } else {
      std::string fallback(kToolOpen);
      fallback.append(body);
      fallback.append(kToolClose);
      emit_content(fallback, out);
    }
    std::string remainder = tool_buffer_.substr(close_pos + kToolClose.size());
    reset_tool_state();
    state_ = State::Content;
    if (!remainder.empty()) {
      channel_buffer_ = std::move(remainder);
    }
  };

  if (!options_.eager_tool_streaming) {
    finish_buffered_block(/*parse_as_json_only=*/false);
    return;
  }

  for (;;) {
    switch (tool_mode_) {
    case ToolMode::Detect: {
      const std::size_t ws = leading_ascii_ws(tool_buffer_);
      const std::string_view rem = std::string_view(tool_buffer_).substr(ws);
      if (rem.empty()) {
        if (flushing) {
          std::string fallback(kToolOpen);
          fallback.append(tool_buffer_);
          reset_tool_state();
          state_ = State::Content;
          emit_content(fallback, out);
        }
        return;
      }
      if (rem.front() == '{') {
        tool_mode_ = ToolMode::Json;
        continue;
      }
      if (rem.starts_with(kFunctionOpen)) {
        const std::size_t gt = rem.find('>', kFunctionOpen.size());
        if (gt == std::string_view::npos) {
          if (rem.find(kToolClose) != std::string_view::npos) {
            tool_mode_ = ToolMode::BufferedFallback;
            continue;
          }
          if (flushing) {
            std::string fallback(kToolOpen);
            fallback.append(tool_buffer_);
            reset_tool_state();
            state_ = State::Content;
            emit_content(fallback, out);
          }
          return;
        }
        const std::string_view fn_name = trim_ascii(
            rem.substr(kFunctionOpen.size(), gt - kFunctionOpen.size()));
        if (fn_name.empty()) {
          tool_mode_ = ToolMode::BufferedFallback;
          continue;
        }
        active_tool_ = ParsedToolCall{};
        active_tool_.index = next_tool_index_++;
        active_tool_.id =
            options_.tool_call_id_prefix + std::to_string(active_tool_.index);
        active_tool_.name = std::string(fn_name);
        active_tool_started_ = true;
        active_tool_ended_ = false;
        active_tool_members_ = 0;
        out.tool_starts.push_back(ToolCallStartDelta{
            .index = active_tool_.index,
            .id = active_tool_.id,
            .name = active_tool_.name,
        });
        tool_buffer_.erase(0, ws + gt + 1);
        tool_mode_ = ToolMode::XmlParams;
        continue;
      }
      if (!flushing && kFunctionOpen.starts_with(rem)) {
        return;
      }
      tool_mode_ = ToolMode::BufferedFallback;
      continue;
    }

    case ToolMode::Json:
      finish_buffered_block(/*parse_as_json_only=*/true);
      return;

    case ToolMode::BufferedFallback:
      finish_buffered_block(/*parse_as_json_only=*/false);
      return;

    case ToolMode::XmlParams: {
      const std::size_t ws = leading_ascii_ws(tool_buffer_);
      if (ws > 0) {
        tool_buffer_.erase(0, ws);
      }
      const std::string_view sv(tool_buffer_);
      if (sv.empty()) {
        if (flushing) {
          finish_active_xml_tool(/*complete=*/false, out);
          reset_tool_state();
          state_ = State::Content;
        }
        return;
      }
      if (sv.starts_with(kParamOpen)) {
        const std::size_t gt = sv.find('>', kParamOpen.size());
        if (gt == std::string_view::npos) {
          if (flushing) {
            finish_active_xml_tool(/*complete=*/false, out);
            reset_tool_state();
            state_ = State::Content;
          }
          return;
        }
        std::string pname(
            trim_ascii(sv.substr(kParamOpen.size(), gt - kParamOpen.size())));
        tool_buffer_.erase(0, gt + 1);
        if (pname.empty()) {
          continue;
        }
        xml_param_type_ =
            std::string(lookup_param_schema_type(active_tool_.name, pname));
        xml_param_name_ = std::move(pname);
        xml_param_is_buffered_ = is_typed_non_string_param(xml_param_type_);
        xml_nested_param_depth_ = 0;
        xml_str_tail_.clear();
        xml_buffered_value_.clear();
        tool_mode_ = ToolMode::XmlParamValueStart;
        continue;
      }
      if (sv.starts_with(kFunctionClose)) {
        tool_buffer_.erase(0, kFunctionClose.size());
        finish_active_xml_tool(/*complete=*/true, out);
        tool_mode_ = ToolMode::XmlAfterFunction;
        continue;
      }
      if (sv.starts_with(kToolClose)) {
        finish_active_xml_tool(/*complete=*/true, out);
        std::string remainder = tool_buffer_.substr(kToolClose.size());
        reset_tool_state();
        state_ = State::Content;
        if (!remainder.empty()) {
          channel_buffer_ = std::move(remainder);
        }
        return;
      }
      if (!flushing &&
          (kParamOpen.starts_with(sv) || kFunctionClose.starts_with(sv) ||
           kToolClose.starts_with(sv))) {
        return;
      }
      // Skip unexpected non-tag text between parameters until the next '<'.
      const std::size_t next_lt = sv.find('<', 1);
      if (next_lt != std::string_view::npos) {
        tool_buffer_.erase(0, next_lt);
        continue;
      }
      tool_buffer_.clear();
      if (flushing) {
        finish_active_xml_tool(/*complete=*/false, out);
        reset_tool_state();
        state_ = State::Content;
      }
      return;
    }

    case ToolMode::XmlParamValueStart: {
      if (xml_param_is_buffered_) {
        tool_mode_ = ToolMode::XmlBufferedValue;
        continue;
      }
      if (tool_buffer_.empty()) {
        if (flushing) {
          finish_active_xml_tool(/*complete=*/false, out);
          reset_tool_state();
          state_ = State::Content;
        }
        return;
      }
      if (!flushing && tool_buffer_ == "\r") {
        return;
      }
      if (tool_buffer_.starts_with("\r\n")) {
        tool_buffer_.erase(0, 2);
      } else if (tool_buffer_.front() == '\n') {
        tool_buffer_.erase(0, 1);
      }
      std::string header;
      header.push_back(active_tool_members_++ == 0 ? '{' : ',');
      header.append(encode_json_string(xml_param_name_));
      header.append(":\"");
      emit_tool_arg_delta(header, false, out);
      tool_mode_ = ToolMode::XmlStringValue;
      continue;
    }

    case ToolMode::XmlStringValue: {
      const std::size_t lt = tool_buffer_.find('<');
      if (lt == std::string::npos) {
        emit_xml_string_raw(tool_buffer_, out);
        tool_buffer_.clear();
        if (flushing) {
          finish_xml_string_param(out);
          finish_active_xml_tool(/*complete=*/false, out);
          reset_tool_state();
          state_ = State::Content;
        }
        return;
      }
      if (lt > 0) {
        emit_xml_string_raw(std::string_view(tool_buffer_).substr(0, lt), out);
        tool_buffer_.erase(0, lt);
        continue;
      }
      const std::string_view sv(tool_buffer_);
      if (sv.starts_with(kParamClose)) {
        tool_buffer_.erase(0, kParamClose.size());
        if (xml_nested_param_depth_ > 0) {
          --xml_nested_param_depth_;
          emit_xml_string_raw(kParamClose, out);
          continue;
        }
        finish_xml_string_param(out);
        continue;
      }
      if (!flushing && kParamClose.starts_with(sv)) {
        return;
      }
      if (sv.starts_with(kParamOpen)) {
        std::size_t scan = kParamOpen.size();
        bool decided = false;
        while (scan < sv.size() &&
               (scan - kParamOpen.size()) <= kMaxNestedParamNameLen) {
          if (sv[scan] == '>') {
            if (scan > kParamOpen.size()) {
              ++xml_nested_param_depth_;
            }
            emit_xml_string_raw(sv.substr(0, scan + 1), out);
            tool_buffer_.erase(0, scan + 1);
            decided = true;
            break;
          }
          if (sv[scan] == '\n' || sv[scan] == '\r' || sv[scan] == '<') {
            emit_xml_string_raw(sv.substr(0, 1), out);
            tool_buffer_.erase(0, 1);
            decided = true;
            break;
          }
          ++scan;
        }
        if (decided) {
          continue;
        }
        if (scan - kParamOpen.size() > kMaxNestedParamNameLen) {
          emit_xml_string_raw(sv.substr(0, 1), out);
          tool_buffer_.erase(0, 1);
          continue;
        }
        if (!flushing) {
          return;
        }
        emit_xml_string_raw(sv, out);
        tool_buffer_.clear();
        finish_xml_string_param(out);
        finish_active_xml_tool(/*complete=*/false, out);
        reset_tool_state();
        state_ = State::Content;
        return;
      }
      if (!flushing && kParamOpen.starts_with(sv)) {
        return;
      }
      emit_xml_string_raw(sv.substr(0, 1), out);
      tool_buffer_.erase(0, 1);
      continue;
    }

    case ToolMode::XmlBufferedValue: {
      const std::size_t lt = tool_buffer_.find('<');
      if (lt == std::string::npos) {
        xml_buffered_value_.append(tool_buffer_);
        tool_buffer_.clear();
        if (flushing) {
          if (!xml_buffered_value_.empty()) {
            finish_xml_buffered_param(out);
          }
          finish_active_xml_tool(/*complete=*/false, out);
          reset_tool_state();
          state_ = State::Content;
        }
        return;
      }
      if (lt > 0) {
        xml_buffered_value_.append(tool_buffer_, 0, lt);
        tool_buffer_.erase(0, lt);
        continue;
      }
      const std::string_view sv(tool_buffer_);
      if (sv.starts_with(kParamClose)) {
        tool_buffer_.erase(0, kParamClose.size());
        if (xml_nested_param_depth_ > 0) {
          --xml_nested_param_depth_;
          xml_buffered_value_.append(kParamClose);
          continue;
        }
        finish_xml_buffered_param(out);
        continue;
      }
      if (!flushing && kParamClose.starts_with(sv)) {
        return;
      }
      if (sv.starts_with(kParamOpen)) {
        std::size_t scan = kParamOpen.size();
        bool decided = false;
        while (scan < sv.size() &&
               (scan - kParamOpen.size()) <= kMaxNestedParamNameLen) {
          if (sv[scan] == '>') {
            if (scan > kParamOpen.size()) {
              ++xml_nested_param_depth_;
            }
            xml_buffered_value_.append(sv.substr(0, scan + 1));
            tool_buffer_.erase(0, scan + 1);
            decided = true;
            break;
          }
          if (sv[scan] == '\n' || sv[scan] == '\r' || sv[scan] == '<') {
            xml_buffered_value_.push_back('<');
            tool_buffer_.erase(0, 1);
            decided = true;
            break;
          }
          ++scan;
        }
        if (decided) {
          continue;
        }
        if (scan - kParamOpen.size() > kMaxNestedParamNameLen) {
          xml_buffered_value_.push_back('<');
          tool_buffer_.erase(0, 1);
          continue;
        }
        if (!flushing) {
          return;
        }
        xml_buffered_value_.append(sv);
        tool_buffer_.clear();
        finish_xml_buffered_param(out);
        finish_active_xml_tool(/*complete=*/false, out);
        reset_tool_state();
        state_ = State::Content;
        return;
      }
      if (!flushing && kParamOpen.starts_with(sv)) {
        return;
      }
      xml_buffered_value_.push_back('<');
      tool_buffer_.erase(0, 1);
      continue;
    }

    case ToolMode::XmlAfterFunction: {
      const std::size_t ws = leading_ascii_ws(tool_buffer_);
      if (ws > 0) {
        tool_buffer_.erase(0, ws);
      }
      const std::string_view sv(tool_buffer_);
      if (sv.empty()) {
        if (flushing) {
          reset_tool_state();
          state_ = State::Content;
        }
        return;
      }
      if (sv.starts_with(kToolClose)) {
        std::string remainder = tool_buffer_.substr(kToolClose.size());
        reset_tool_state();
        state_ = State::Content;
        if (!remainder.empty()) {
          channel_buffer_ = std::move(remainder);
        }
        return;
      }
      if (sv.starts_with(kFunctionOpen)) {
        // Multiple <function=...> blocks within one <tool_call>.
        std::string remainder = std::move(tool_buffer_);
        reset_tool_state();
        tool_buffer_ = std::move(remainder);
        continue;
      }
      if (!flushing &&
          (kToolClose.starts_with(sv) || kFunctionOpen.starts_with(sv))) {
        return;
      }
      const std::size_t close_pos = sv.find(kToolClose);
      if (close_pos != std::string_view::npos) {
        std::string remainder =
            tool_buffer_.substr(close_pos + kToolClose.size());
        reset_tool_state();
        state_ = State::Content;
        if (!remainder.empty()) {
          channel_buffer_ = std::move(remainder);
        }
        return;
      }
      if (flushing) {
        std::string tail = std::move(tool_buffer_);
        reset_tool_state();
        state_ = State::Content;
        emit_content(tail, out);
      }
      return;
    }
    }
  }
}

void OutputParser::process_channels(std::string_view text, bool flushing,
                                    OutputDelta &out) {
  if (!options_.enable_thinking_split && !options_.enable_tool_parsing) {
    out.content.append(text);
    return;
  }

  channel_buffer_.append(text);

  while (!channel_buffer_.empty()) {
    if (state_ == State::Content) {
      const std::size_t think_pos = options_.enable_thinking_split
                                        ? channel_buffer_.find(kThinkOpen)
                                        : std::string::npos;
      const std::size_t tool_pos = options_.enable_tool_parsing
                                       ? channel_buffer_.find(kToolOpen)
                                       : std::string::npos;

      if (think_pos != std::string::npos &&
          (tool_pos == std::string::npos || think_pos < tool_pos)) {
        if (think_pos > 0) {
          emit_content(std::string_view(channel_buffer_).substr(0, think_pos),
                       out);
        }
        channel_buffer_.erase(0, think_pos + kThinkOpen.size());
        state_ = State::Thinking;
        skip_leading_think_newline_ = true;
        continue;
      }
      if (tool_pos != std::string::npos) {
        if (tool_pos > 0) {
          emit_content(std::string_view(channel_buffer_).substr(0, tool_pos),
                       out);
        }
        channel_buffer_.erase(0, tool_pos + kToolOpen.size());
        state_ = State::ToolCall;
        reset_tool_state();
        continue;
      }

      if (flushing) {
        emit_content(channel_buffer_, out);
        channel_buffer_.clear();
        break;
      }

      std::size_t holdback = 0;
      if (options_.enable_thinking_split) {
        holdback = std::max(
            holdback,
            longest_suffix_matching_prefix(channel_buffer_, kThinkOpen));
      }
      if (options_.enable_tool_parsing) {
        holdback = std::max(
            holdback,
            longest_suffix_matching_prefix(channel_buffer_, kToolOpen));
      }
      const std::size_t emit_len = channel_buffer_.size() - holdback;
      if (emit_len > 0) {
        emit_content(std::string_view(channel_buffer_).substr(0, emit_len),
                     out);
        channel_buffer_.erase(0, emit_len);
      }
      break;
    }

    if (state_ == State::Thinking) {
      const std::size_t close_pos = channel_buffer_.find(kThinkClose);
      if (close_pos != std::string::npos) {
        if (close_pos > 0) {
          emit_reasoning(std::string_view(channel_buffer_).substr(0, close_pos),
                         out);
        }
        channel_buffer_.erase(0, close_pos + kThinkClose.size());
        state_ = State::Content;
        skip_leading_think_newline_ = false;
        skip_post_think_newlines_ = 2;
        continue;
      }
      if (flushing) {
        emit_reasoning(channel_buffer_, out);
        channel_buffer_.clear();
        break;
      }
      const std::size_t holdback =
          longest_suffix_matching_prefix(channel_buffer_, kThinkClose);
      const std::size_t emit_len = channel_buffer_.size() - holdback;
      if (emit_len > 0) {
        emit_reasoning(std::string_view(channel_buffer_).substr(0, emit_len),
                       out);
        channel_buffer_.erase(0, emit_len);
      }
      break;
    }

    // State::ToolCall
    tool_buffer_.append(channel_buffer_);
    channel_buffer_.clear();
    process_tool_call(flushing, out);
    if (channel_buffer_.empty()) {
      break;
    }
  }

  if (flushing && state_ == State::ToolCall) {
    process_tool_call(true, out);
    if (!channel_buffer_.empty()) {
      std::string tail = std::move(channel_buffer_);
      channel_buffer_.clear();
      process_channels(tail, true, out);
    }
  }
}

OutputDelta OutputParser::feed_bytes(std::string_view raw_bytes) {
  OutputDelta out;
  if (finished_ || stopped_by_string_) {
    out.stopped_by_string = stopped_by_string_;
    out.matched_stop_string = matched_stop_string_;
    return out;
  }
  const std::string valid = decode_utf8(raw_bytes, false);
  if (valid.empty()) {
    return out;
  }
  const std::string released = apply_stop_strings(valid, false);
  if (!released.empty()) {
    process_channels(released, false, out);
  }
  if (stopped_by_string_) {
    process_channels({}, true, out);
    out.stopped_by_string = true;
    out.matched_stop_string = matched_stop_string_;
  }
  return out;
}

OutputDelta OutputParser::finish() {
  OutputDelta out;
  if (finished_) {
    out.stopped_by_string = stopped_by_string_;
    out.matched_stop_string = matched_stop_string_;
    return out;
  }
  finished_ = true;
  if (!stopped_by_string_) {
    const std::string tail_utf8 = decode_utf8({}, true);
    const std::string released = apply_stop_strings(tail_utf8, true);
    process_channels(released, true, out);
  } else {
    process_channels({}, true, out);
  }
  out.stopped_by_string = stopped_by_string_;
  out.matched_stop_string = matched_stop_string_;
  return out;
}

} // namespace omlx::m5::serve
