use async_trait::async_trait;
use openai_protocol::common::Tool;
use serde_json::{Deserializer, Value};

use crate::{
    errors::{ParserError, ParserResult},
    parsers::helpers,
    partial_json::PartialJson,
    traits::ToolParser,
    types::{FunctionCall, StreamingParseResult, ToolCall, ToolCallItem},
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum MistralStreamMode {
    Outside,
    AfterMarker,
    JsonArray,
    Devstral,
}

/// Mistral & Devstral format parser for tool calls
///
/// Supports:
/// - `[TOOL_CALLS] [{"name": "func", "arguments": {...}}, ...]`
/// - Spaceless `[TOOL_CALLS][{"name": "func", "arguments": {...}}, ...]`
/// - Devstral `[TOOL_CALLS]func_name[ARGS]{...}` (and optional `[CALL_ID]...`)
pub struct MistralParser {
    partial_json: PartialJson,
    buffer: String,
    prev_tool_call_arr: Vec<Value>,
    current_tool_id: i32,
    current_tool_name_sent: bool,
    streamed_args_for_tool: Vec<String>,
    mode: MistralStreamMode,
    devstral_fn_name: String,
}

impl MistralParser {
    pub fn build_structural_tag(tools: &[Tool], at_least_one: bool) -> Value {
        let mut tags = Vec::new();
        for tool in tools {
            let name = &tool.function.name;
            if name.is_empty() {
                continue;
            }
            let schema = &tool.function.parameters;
            let name_json = serde_json::to_string(name).unwrap_or_default();
            tags.push(serde_json::json!({
                "begin": format!("{{\"name\": {name_json}, \"arguments\": "),
                "content": {
                    "type": "json_schema",
                    "json_schema": schema,
                },
                "end": "}",
            }));
        }
        serde_json::json!({
            "format": {
                "type": "triggered_tags",
                "triggers": ["[TOOL_CALLS]"],
                "tags": [{
                    "begin": "[TOOL_CALLS] [",
                    "content": {
                        "type": "tags_with_separator",
                        "tags": tags,
                        "separator": ", ",
                    },
                    "end": "]",
                }],
                "at_least_one": at_least_one,
            }
        })
    }

    pub fn new() -> Self {
        Self {
            partial_json: PartialJson::default(),
            buffer: String::new(),
            prev_tool_call_arr: Vec::new(),
            current_tool_id: -1,
            current_tool_name_sent: false,
            streamed_args_for_tool: Vec::new(),
            mode: MistralStreamMode::Outside,
            devstral_fn_name: String::new(),
        }
    }

    fn extract_json_array(text: &str, array_start: usize) -> Option<(&str, usize)> {
        let bytes = text.as_bytes();
        if bytes.get(array_start).copied() != Some(b'[') {
            return None;
        }
        let mut bracket_count = 0i32;
        let mut in_string = false;
        let mut escape_next = false;
        for (offset, &ch) in bytes[array_start..].iter().enumerate() {
            if escape_next {
                escape_next = false;
                continue;
            }
            if ch == b'\\' && in_string {
                escape_next = true;
                continue;
            }
            if ch == b'"' {
                in_string = !in_string;
                continue;
            }
            if !in_string {
                if ch == b'[' {
                    bracket_count += 1;
                } else if ch == b']' {
                    bracket_count -= 1;
                    if bracket_count == 0 {
                        let end = array_start + offset + 1;
                        return Some((&text[array_start..end], end));
                    }
                }
            }
        }
        None
    }

    fn clean_devstral_name(raw: &str) -> &str {
        let trimmed = raw.trim();
        let without_call_id = trimmed
            .split_once("[CALL_ID]")
            .map_or(trimmed, |(name, _)| name.trim());
        without_call_id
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

    fn parse_json_array(json_str: &str, declared_tools: &[Tool]) -> ParserResult<Vec<ToolCall>> {
        let value: Value = serde_json::from_str(json_str)
            .map_err(|e| ParserError::ParsingFailed(e.to_string()))?;
        let mut out = Vec::new();
        match value {
            Value::Array(arr) => {
                for item in arr {
                    if let Some(tc) = Self::parse_single_object(item, declared_tools)? {
                        out.push(tc);
                    }
                }
            }
            obj @ Value::Object(_) => {
                if let Some(tc) = Self::parse_single_object(obj, declared_tools)? {
                    out.push(tc);
                }
            }
            _ => {}
        }
        Ok(out)
    }

    fn parse_complete_inner(
        &self,
        text: &str,
        declared_tools: &[Tool],
    ) -> ParserResult<(String, Vec<ToolCall>)> {
        const MARKER: &str = "[TOOL_CALLS]";

        let Some(first_idx) = text.find(MARKER) else {
            return Ok((text.to_string(), vec![]));
        };
        let normal_text_before = text[..first_idx].to_string();
        let mut tools_out = Vec::new();
        let mut cursor = first_idx;

        while cursor < text.len() {
            let ws = text[cursor..].len() - text[cursor..].trim_start().len();
            cursor += ws;
            if cursor >= text.len() {
                break;
            }
            if let Some(after_marker) = text[cursor..].strip_prefix(MARKER) {
                cursor += MARKER.len() + (after_marker.len() - after_marker.trim_start().len());
            } else if tools_out.is_empty() {
                break;
            }
            if cursor >= text.len() {
                break;
            }

            if text[cursor..].starts_with('[') && !text[cursor..].starts_with("[ARGS]") {
                if let Some((arr_str, next_pos)) = Self::extract_json_array(text, cursor) {
                    if let Ok(parsed) = Self::parse_json_array(arr_str, declared_tools) {
                        tools_out.extend(parsed);
                        cursor = next_pos;
                        continue;
                    }
                }
                break;
            }

            // Devstral format: `func_name[ARGS]{...}`
            if let Some(args_rel) = text[cursor..].find("[ARGS]") {
                let raw_name = Self::clean_devstral_name(&text[cursor..cursor + args_rel]);
                if !raw_name.is_empty() && !raw_name.contains('\n') {
                    let after_args = cursor + args_rel + "[ARGS]".len();
                    let json_ws = text[after_args..].len() - text[after_args..].trim_start().len();
                    let json_start = after_args + json_ws;
                    let mut stream =
                        Deserializer::from_str(&text[json_start..]).into_iter::<Value>();
                    if let Some(Ok(args_val)) = stream.next() {
                        let json_end = json_start + stream.byte_offset();
                        let unwrapped = helpers::unwrap_json_object_arguments(&args_val);
                        let arguments = serde_json::to_string(&unwrapped)
                            .map_err(|e| ParserError::ParsingFailed(e.to_string()))?;
                        let name = helpers::resolve_declared_tool_name(declared_tools, raw_name)
                            .unwrap_or_else(|| raw_name.to_string());
                        tools_out.push(ToolCall {
                            function: FunctionCall { name, arguments },
                        });
                        cursor = json_end;
                        continue;
                    }
                }
            }
            break;
        }

        if tools_out.is_empty() {
            return Ok((text.to_string(), vec![]));
        }
        Ok((normal_text_before, tools_out))
    }
}

impl Default for MistralParser {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl ToolParser for MistralParser {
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
        const MARKER: &str = "[TOOL_CALLS]";

        self.buffer.push_str(chunk);
        let tool_indices = helpers::get_tool_indices(tools);
        let mut normal_text = String::new();
        let mut calls = Vec::new();

        loop {
            match self.mode {
                MistralStreamMode::Outside => {
                    if let Some(pos) = self.buffer.find(MARKER) {
                        if pos > 0 && self.current_tool_id == -1 {
                            normal_text.push_str(&self.buffer[..pos]);
                        }
                        self.buffer.drain(..pos + MARKER.len());
                        self.mode = MistralStreamMode::AfterMarker;
                        continue;
                    }
                    // After a Devstral call, a second `func_name[ARGS]{...}` may follow directly.
                    if self.current_tool_id > 0 && self.buffer.contains("[ARGS]") {
                        self.mode = MistralStreamMode::Devstral;
                        continue;
                    }
                    let hold = helpers::ends_with_partial_token(&self.buffer, MARKER).unwrap_or(0);
                    let emit = self.buffer.len() - hold;
                    if emit > 0 {
                        if self.current_tool_id == -1 {
                            normal_text.push_str(&self.buffer[..emit]);
                        }
                        self.buffer.drain(..emit);
                    }
                    break;
                }
                MistralStreamMode::AfterMarker => {
                    let ws = self.buffer.len() - self.buffer.trim_start().len();
                    if ws > 0 {
                        self.buffer.drain(..ws);
                    }
                    if self.buffer.is_empty() {
                        break;
                    }
                    if self.buffer.starts_with('[') && !self.buffer.starts_with("[ARGS]") {
                        // Could be `[` of `[TOOL_CALLS][{...}]`, unless `[A` prefix of `[ARGS]` — `[TOOL_CALLS]` never precedes bare `[ARGS]` without a name.
                        self.buffer.drain(..1);
                        self.mode = MistralStreamMode::JsonArray;
                        continue;
                    }
                    self.mode = MistralStreamMode::Devstral;
                    continue;
                }
                MistralStreamMode::JsonArray => {
                    if !self.current_tool_name_sent {
                        let trimmed_start = self
                            .buffer
                            .trim_start_matches(|c: char| c.is_whitespace() || c == ',');
                        let drop_len = self.buffer.len() - trimmed_start.len();
                        if drop_len > 0 {
                            self.buffer.drain(..drop_len);
                        }
                        if self.buffer.is_empty() {
                            break;
                        }
                        if self.buffer.starts_with(']') {
                            self.buffer.drain(..1);
                            self.mode = MistralStreamMode::Outside;
                            continue;
                        }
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
                    calls.extend(sub.calls);
                    if self.current_tool_id > prev_id && !self.current_tool_name_sent {
                        continue;
                    }
                    break;
                }
                MistralStreamMode::Devstral => {
                    if !self.current_tool_name_sent {
                        let Some(args_pos) = self.buffer.find("[ARGS]") else {
                            if self.buffer.len() > 256 || self.buffer.contains('\n') {
                                self.mode = MistralStreamMode::Outside;
                            }
                            break;
                        };
                        let raw_name = Self::clean_devstral_name(&self.buffer[..args_pos]).to_string();
                        self.buffer.drain(..args_pos + "[ARGS]".len());
                        if raw_name.is_empty() {
                            self.mode = MistralStreamMode::Outside;
                            continue;
                        }
                        let name = helpers::resolve_declared_tool_name(tools, &raw_name)
                            .unwrap_or(raw_name);
                        if self.current_tool_id == -1 {
                            self.current_tool_id = 0;
                        }
                        helpers::ensure_capacity(
                            self.current_tool_id,
                            &mut self.prev_tool_call_arr,
                            &mut self.streamed_args_for_tool,
                        );
                        self.devstral_fn_name.clone_from(&name);
                        self.current_tool_name_sent = true;
                        calls.push(ToolCallItem {
                            tool_index: self.current_tool_id as usize,
                            name: Some(name),
                            parameters: String::new(),
                        });
                    }

                    let ws = self.buffer.len() - self.buffer.trim_start().len();
                    if ws > 0 {
                        self.buffer.drain(..ws);
                    }
                    if self.buffer.is_empty() {
                        break;
                    }

                    let mut stream = Deserializer::from_str(&self.buffer).into_iter::<Value>();
                    if let Some(Ok(args_val)) = stream.next() {
                        let json_end = stream.byte_offset();
                        let unwrapped = helpers::unwrap_json_object_arguments(&args_val);
                        let args_str = serde_json::to_string(&unwrapped)
                            .map_err(|e| ParserError::ParsingFailed(e.to_string()))?;
                        let tool_id = self.current_tool_id as usize;
                        helpers::ensure_capacity(
                            self.current_tool_id,
                            &mut self.prev_tool_call_arr,
                            &mut self.streamed_args_for_tool,
                        );
                        self.prev_tool_call_arr[tool_id] = serde_json::json!({
                            "name": self.devstral_fn_name,
                            "arguments": unwrapped,
                        });
                        self.streamed_args_for_tool[tool_id].clone_from(&args_str);
                        calls.push(ToolCallItem {
                            tool_index: tool_id,
                            name: None,
                            parameters: args_str,
                        });
                        self.buffer.drain(..json_end);
                        self.current_tool_name_sent = false;
                        self.devstral_fn_name.clear();
                        self.current_tool_id += 1;
                        self.mode = MistralStreamMode::Outside;
                        continue;
                    }
                    break;
                }
            }
        }

        Ok(StreamingParseResult { normal_text, calls })
    }

    fn has_tool_markers(&self, text: &str) -> bool {
        text.contains("[TOOL_CALLS]")
    }

    fn get_unstreamed_tool_args(&self) -> Option<Vec<ToolCallItem>> {
        helpers::get_unstreamed_args(&self.prev_tool_call_arr, &self.streamed_args_for_tool)
    }

    fn take_unstreamed_normal_text(&mut self) -> String {
        helpers::take_unstreamed_normal_text(&mut self.buffer, self.current_tool_id)
    }

    fn reset(&mut self) {
        helpers::reset_parser_state(
            &mut self.buffer,
            &mut self.prev_tool_call_arr,
            &mut self.current_tool_id,
            &mut self.current_tool_name_sent,
            &mut self.streamed_args_for_tool,
        );
        self.mode = MistralStreamMode::Outside;
        self.devstral_fn_name.clear();
    }
}
