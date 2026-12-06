use async_trait::async_trait;
use openai_protocol::common::Tool;
use serde_json::{Deserializer, Value};

use crate::{
    errors::{ParserError, ParserResult},
    parsers::helpers,
    partial_json::PartialJson,
    traits::ToolParser,
    types::{FunctionCall, StreamingParseResult, ToolCall},
};

/// Qwen JSON format parser for tool calls
///
/// Handles Qwen 2.5 / Qwen 3 JSON envelopes:
/// `<tool_call>\n{"name": "func", "arguments": {...}}\n</tool_call>`
/// as well as newline-less `<tool_call>{"name": "func", "arguments": {...}}</tool_call>`,
/// double-encoded string `arguments`, and literal `</tool_call>` inside JSON strings.
pub struct QwenParser {
    partial_json: PartialJson,
    buffer: String,
    prev_tool_call_arr: Vec<Value>,
    current_tool_id: i32,
    current_tool_name_sent: bool,
    streamed_args_for_tool: Vec<String>,
    in_envelope: bool,
}

impl QwenParser {
    pub fn new() -> Self {
        Self {
            partial_json: PartialJson::default(),
            buffer: String::new(),
            prev_tool_call_arr: Vec::new(),
            current_tool_id: -1,
            current_tool_name_sent: false,
            streamed_args_for_tool: Vec::new(),
            in_envelope: false,
        }
    }

    fn parse_single_object(obj: Value, declared_tools: &[Tool]) -> ParserResult<Option<ToolCall>> {
        let norm = helpers::normalize_tool_call_fields(obj);
        let Some(raw_name) = norm.get("name").and_then(Value::as_str) else {
            return Ok(None);
        };
        if raw_name.trim().is_empty() {
            return Ok(None);
        }
        let name = helpers::resolve_declared_tool_name(declared_tools, raw_name)
            .unwrap_or_else(|| raw_name.to_string());
        let empty_obj = Value::Object(serde_json::Map::new());
        let args = norm.get("arguments").unwrap_or(&empty_obj);
        let unwrapped = helpers::unwrap_json_object_arguments(args);
        let arguments = serde_json::to_string(&unwrapped)
            .map_err(|e| ParserError::ParsingFailed(e.to_string()))?;

        Ok(Some(ToolCall {
            function: FunctionCall { name, arguments },
        }))
    }

    fn parse_complete_inner(
        &self,
        text: &str,
        declared_tools: &[Tool],
    ) -> ParserResult<(String, Vec<ToolCall>)> {
        const START_TAG: &str = "<tool_call>";
        const END_TAG: &str = "</tool_call>";

        if !self.has_tool_markers(text) {
            return Ok((text.to_string(), vec![]));
        }

        let mut calls = Vec::new();
        let mut first_pos: Option<usize> = None;
        let mut cursor = 0;

        while let Some(rel) = text[cursor..].find(START_TAG) {
            let tag_pos = cursor + rel;
            let after_start = tag_pos + START_TAG.len();
            let ws_len = text[after_start..].len() - text[after_start..].trim_start().len();
            let json_start = after_start + ws_len;
            if json_start >= text.len() {
                break;
            }

            let mut stream = Deserializer::from_str(&text[json_start..]).into_iter::<Value>();
            if let Some(Ok(val)) = stream.next() {
                let json_end = json_start + stream.byte_offset();
                let after_json = &text[json_end..];
                let end_ws = after_json.len() - after_json.trim_start().len();
                let close_pos = json_end + end_ws;
                let next_cursor = if text[close_pos..].starts_with(END_TAG) {
                    close_pos + END_TAG.len()
                } else {
                    json_end
                };

                let items: Vec<Value> = match val {
                    Value::Array(arr) => arr,
                    obj @ Value::Object(_) => vec![obj],
                    _ => vec![],
                };
                let mut matched_any = false;
                for item in items {
                    if let Ok(Some(tc)) = Self::parse_single_object(item, declared_tools) {
                        matched_any = true;
                        calls.push(tc);
                    }
                }
                if matched_any && first_pos.is_none() {
                    first_pos = Some(tag_pos);
                }
                cursor = next_cursor;
            } else {
                cursor = after_start;
            }
        }

        let Some(idx) = first_pos else {
            return Ok((text.to_string(), vec![]));
        };
        Ok((text[..idx].to_string(), calls))
    }
}

impl Default for QwenParser {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl ToolParser for QwenParser {
    async fn parse_complete(&self, text: &str) -> ParserResult<(String, Vec<ToolCall>)> {
        self.parse_complete_inner(text, &[])
    }

    async fn parse_complete_with_tools(
        &self,
        text: &str,
        tools: &[Tool],
    ) -> ParserResult<(String, Vec<ToolCall>)> {
        self.parse_complete_inner(text, tools)
    }

    async fn parse_incremental(
        &mut self,
        chunk: &str,
        tools: &[Tool],
    ) -> ParserResult<StreamingParseResult> {
        const START_TAG: &str = "<tool_call>";
        const END_TAG: &str = "</tool_call>";

        self.buffer.push_str(chunk);
        let tool_indices = helpers::get_tool_indices(tools);
        let mut normal_text = String::new();
        let mut calls = Vec::new();

        loop {
            if !self.in_envelope {
                // Absorb any residual whitespace + `</tool_call>` right after a completed JSON call.
                if self.current_tool_id >= 0 {
                    let trimmed_len = self.buffer.trim_start().len();
                    let ws_len = self.buffer.len() - trimmed_len;
                    let rem = &self.buffer[ws_len..];
                    if rem.is_empty() {
                        break;
                    }
                    if rem.starts_with(END_TAG) {
                        self.buffer.drain(..ws_len + END_TAG.len());
                        continue;
                    }
                    if END_TAG.starts_with(rem) {
                        break;
                    }
                }

                if let Some(pos) = self.buffer.find(START_TAG) {
                    if pos > 0 && self.current_tool_id == -1 {
                        normal_text.push_str(&self.buffer[..pos]);
                    }
                    self.buffer.drain(..pos + START_TAG.len());
                    self.in_envelope = true;
                    continue;
                }

                let hold = helpers::ends_with_partial_token(&self.buffer, START_TAG).unwrap_or(0);
                let emit = self.buffer.len() - hold;
                if emit > 0 {
                    if self.current_tool_id == -1 {
                        normal_text.push_str(&self.buffer[..emit]);
                    }
                    self.buffer.drain(..emit);
                }
                break;
            }

            // Inside `<tool_call> ... </tool_call>`.
            let ws_len = self.buffer.len() - self.buffer.trim_start().len();
            if ws_len > 0 && !self.current_tool_name_sent {
                self.buffer.drain(..ws_len);
            }
            if self.buffer.is_empty() {
                break;
            }

            let prev_id = self.current_tool_id;
            let current_text = self.buffer.clone();
            let sub = helpers::handle_json_tool_streaming_with_options(
                &current_text,
                0,
                &mut self.partial_json,
                &tool_indices,
                &mut self.buffer,
                &mut self.current_tool_id,
                &mut self.current_tool_name_sent,
                &mut self.streamed_args_for_tool,
                &mut self.prev_tool_call_arr,
                true,
            )?;

            if !sub.normal_text.is_empty() && self.current_tool_id == -1 {
                normal_text.push_str(&sub.normal_text);
            }
            calls.extend(sub.calls);

            if self.current_tool_id > prev_id && prev_id >= -1 && !self.current_tool_name_sent {
                // JSON object for this `<tool_call>` completed!
                self.in_envelope = false;
                continue;
            }
            break;
        }

        Ok(StreamingParseResult { normal_text, calls })
    }

    fn has_tool_markers(&self, text: &str) -> bool {
        text.contains("<tool_call>")
    }

    fn get_unstreamed_tool_args(&self) -> Option<Vec<crate::types::ToolCallItem>> {
        helpers::get_unstreamed_args(&self.prev_tool_call_arr, &self.streamed_args_for_tool)
    }

    fn take_unstreamed_normal_text(&mut self) -> String {
        helpers::take_unstreamed_normal_text(&mut self.buffer, self.current_tool_id)
    }

    fn reset(&mut self) {
        self.in_envelope = false;
        helpers::reset_parser_state(
            &mut self.buffer,
            &mut self.prev_tool_call_arr,
            &mut self.current_tool_id,
            &mut self.current_tool_name_sent,
            &mut self.streamed_args_for_tool,
        );
    }
}
