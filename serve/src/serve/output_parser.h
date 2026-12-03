#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace omlx::m5::serve {

struct ParsedToolCall {
  std::size_t index = 0;
  std::string id;
  std::string name;
  std::string arguments;
};

struct ToolCallStartDelta {
  std::size_t index = 0;
  std::string id;
  std::string name;
};

struct ToolCallArgumentsDelta {
  std::size_t index = 0;
  std::string partial_json;
  bool parameter_complete = false;
};

struct ToolCallEndDelta {
  std::size_t index = 0;
  bool complete = true;
};

struct OutputDelta {
  std::string reasoning;
  std::string content;
  std::vector<ParsedToolCall> tool_calls;
  bool stopped_by_string = false;
  std::optional<std::string> matched_stop_string;
  std::vector<ToolCallStartDelta> tool_starts;
  std::vector<ToolCallArgumentsDelta> tool_arg_deltas;
  std::vector<ToolCallEndDelta> tool_ends;

  [[nodiscard]] bool empty() const noexcept {
    return reasoning.empty() && content.empty() && tool_calls.empty() &&
           tool_starts.empty() && tool_arg_deltas.empty() && tool_ends.empty();
  }
};

struct OutputParserOptions {
  bool enable_thinking_split = true;
  bool initial_in_thinking = false;
  bool enable_tool_parsing = true;
  std::vector<std::string> stop_strings;
  std::string tool_call_id_prefix = "call_";
  // Optional map: function_name -> (parameter_name -> JSON schema type string)
  std::unordered_map<std::string, std::unordered_map<std::string, std::string>>
      tool_param_types;
  bool eager_tool_streaming = true;
};

class OutputParser {
public:
  explicit OutputParser(OutputParserOptions options = {});

  OutputDelta feed_bytes(std::string_view raw_bytes);
  OutputDelta finish();

  [[nodiscard]] bool stopped_by_string() const noexcept {
    return stopped_by_string_;
  }
  [[nodiscard]] const std::optional<std::string> &
  matched_stop_string() const noexcept {
    return matched_stop_string_;
  }
  [[nodiscard]] std::size_t tool_call_count() const noexcept {
    return next_tool_index_;
  }

private:
  enum class State {
    Content,
    Thinking,
    ToolCall,
  };

  enum class ToolMode {
    Detect,
    Json,
    BufferedFallback,
    XmlParams,
    XmlParamValueStart,
    XmlStringValue,
    XmlBufferedValue,
    XmlAfterFunction,
  };

  std::string decode_utf8(std::string_view raw_bytes, bool flushing);
  std::string apply_stop_strings(std::string_view valid_utf8, bool flushing);
  void process_channels(std::string_view text, bool flushing, OutputDelta &out);
  void process_tool_call(bool flushing, OutputDelta &out);
  void reset_tool_state();
  void emit_content(std::string_view text, OutputDelta &out);
  void emit_reasoning(std::string_view text, OutputDelta &out);
  void emit_tool_arg_delta(std::string_view partial_json,
                           bool parameter_complete, OutputDelta &out);
  void emit_xml_string_raw(std::string_view bytes, OutputDelta &out);
  void finish_xml_string_param(OutputDelta &out);
  void finish_xml_buffered_param(OutputDelta &out);
  void finish_active_xml_tool(bool complete, OutputDelta &out);
  [[nodiscard]] std::string_view
  lookup_param_schema_type(std::string_view fn_name,
                           std::string_view param_name) const;
  bool try_parse_tool_call(std::string_view body, ParsedToolCall &parsed) const;
  bool try_parse_json_tool_call(std::string_view body,
                                ParsedToolCall &parsed) const;
  bool try_parse_xml_tool_call(std::string_view body,
                               ParsedToolCall &parsed) const;

  OutputParserOptions options_;
  State state_ = State::Content;
  ToolMode tool_mode_ = ToolMode::Detect;
  bool stopped_by_string_ = false;
  std::optional<std::string> matched_stop_string_;
  bool finished_ = false;
  bool skip_leading_think_newline_ = false;
  int skip_post_think_newlines_ = 0;

  std::string utf8_pending_;
  std::string stop_buffer_;
  std::string channel_buffer_;
  std::string tool_buffer_;
  std::size_t next_tool_index_ = 0;

  // Incremental XML tool-call state
  ParsedToolCall active_tool_;
  bool active_tool_started_ = false;
  bool active_tool_ended_ = false;
  std::size_t active_tool_members_ = 0;
  std::string xml_param_name_;
  std::string xml_param_type_;
  bool xml_param_is_buffered_ = false;
  std::size_t xml_nested_param_depth_ = 0;
  std::string xml_str_tail_;
  std::string xml_buffered_value_;
};

} // namespace omlx::m5::serve
