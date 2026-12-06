use async_trait::async_trait;
use openai_protocol::common::Tool;
use serde_json::Value;

use crate::{
    errors::{ParserError, ParserResult},
    parsers::helpers,
    traits::ToolParser,
    types::{FunctionCall, StreamingParseResult, ToolCall, ToolCallItem},
};

/// Qwen XML format parser for tool calls
///
/// Handles the Qwen XML format:
/// `<tool_call>\n<function=name>\n<parameter=key>value</parameter>\n</function>\n</tool_call>`
/// as well as multiple `<function=...>` blocks in one `<tool_call>` envelope and
/// wrapper-less naked `<function=name>...</function>` calls.
pub struct QwenXmlParser {
    /// Buffer for accumulating incomplete patterns across chunks
    buffer: String,

    /// Stores complete tool call info (name and arguments) for each tool being parsed
    prev_tool_call_arr: Vec<Value>,

    /// Index of currently streaming tool call (-1 means no active tool)
    current_tool_id: i32,

    /// Flag for whether current tool's name has been sent to client
    current_tool_name_sent: bool,

    /// Tracks raw JSON string content streamed to client for each tool's arguments
    streamed_args_for_tool: Vec<String>,

    /// Token configuration
    tool_call_start_token: &'static str,
    tool_call_end_token: &'static str,

    /// XML format streaming state
    in_envelope: bool,
    in_function: bool,
    absorb_orphan_close: bool,
    current_function_name: String,
    current_parameters: serde_json::Map<String, Value>,
}

/// Parse a raw parameter value when no schema type is declared.
///
/// Strips at most one leading `\r?\n` and at most one trailing `\r?\n` around
/// the XML tag boundary while preserving all horizontal spaces and tabs so code
/// indentation in `write_file` / `edit_file` / `apply_patch` is never corrupted.
fn safe_val(raw: &str) -> Value {
    let stripped = helpers::strip_single_edge_newlines(raw);
    let trimmed = stripped.trim();

    if !trimmed.is_empty() {
        // Try JSON parsing on trimmed scalar/container literals
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            return v;
        }

        // Handle Python-style literals (True, False, None)
        match trimmed {
            "True" => return Value::Bool(true),
            "False" => return Value::Bool(false),
            "None" => return Value::Null,
            _ => {}
        }
    }

    // Fall back to string with horizontal indentation intact
    Value::String(stripped.to_string())
}

/// Coerce an XML parameter value by its declared schema type, falling back to
/// [`safe_val`] inference when the type is unknown.
fn coerce_value(raw: &str, declared_type: Option<&str>) -> Value {
    let stripped = helpers::strip_single_edge_newlines(raw);
    helpers::coerce_by_schema_type(stripped, declared_type).unwrap_or_else(|| safe_val(raw))
}

#[inline]
fn skip_ascii_ws(s: &str, mut pos: usize) -> usize {
    let bytes = s.as_bytes();
    while pos < bytes.len() && matches!(bytes[pos], b' ' | b'\t' | b'\r' | b'\n') {
        pos += 1;
    }
    pos
}

#[inline]
fn is_valid_fn_ident(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':'))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NakedFnCheck<'a> {
    Confirmed { name: &'a str, body_offset: usize },
    NeedMore,
    Rejected,
}

/// Checks `<function=NAME>` starting at `s` (`s.starts_with("<function=")`).
/// Requires `>` to be followed (after optional whitespace) by `<parameter=` or `</function>`.
fn check_naked_function(s: &str, is_eof: bool) -> NakedFnCheck<'_> {
    let Some(after) = s.strip_prefix("<function=") else {
        return NakedFnCheck::Rejected;
    };
    let Some(gt) = after.find('>') else {
        if !is_eof
            && after.len() < 128
            && after
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':'))
        {
            return NakedFnCheck::NeedMore;
        }
        return NakedFnCheck::Rejected;
    };
    let raw_name = after[..gt].trim();
    if !is_valid_fn_ident(raw_name) {
        return NakedFnCheck::Rejected;
    }
    let body_offset = "<function=".len() + gt + 1;
    let after_ws = &s[skip_ascii_ws(s, body_offset)..];
    if after_ws.starts_with("<parameter=") || after_ws.starts_with("</function>") {
        return NakedFnCheck::Confirmed {
            name: raw_name,
            body_offset,
        };
    }
    if !is_eof
        && (after_ws.is_empty()
            || "<parameter=".starts_with(after_ws)
            || "</function>".starts_with(after_ws))
    {
        return NakedFnCheck::NeedMore;
    }
    NakedFnCheck::Rejected
}

/// Checks if `s[lt_pos..]` opens a nested `<parameter=NAME>` tag; returns index past `>`.
fn match_nested_param_open(s: &str, lt_pos: usize) -> Option<usize> {
    let rem = s.get(lt_pos..)?.strip_prefix("<parameter=")?;
    let bytes = rem.as_bytes();
    let max_scan = bytes.len().min(129);
    for (i, &b) in bytes[..max_scan].iter().enumerate() {
        if b == b'>' {
            return (i > 0).then_some(lt_pos + "<parameter=".len() + i + 1);
        }
        if matches!(b, b'\r' | b'\n' | b'<') {
            return None;
        }
    }
    None
}

/// Checks whether text immediately following `</parameter>` at depth 0 is a
/// structural XML boundary (`<parameter=`, `</function>`, `</tool_call>`, or EOF).
/// Returns `None` during streaming when more bytes are needed to decide.
fn check_after_param_close(after_close: &str, is_eof: bool) -> Option<bool> {
    let ws = skip_ascii_ws(after_close, 0);
    let rem = &after_close[ws..];
    if rem.is_empty() {
        return if is_eof { Some(true) } else { None };
    }
    if rem.starts_with("<parameter=")
        || rem.starts_with("</function>")
        || rem.starts_with("</tool_call>")
    {
        return Some(true);
    }
    if !is_eof
        && ("<parameter=".starts_with(rem)
            || "</function>".starts_with(rem)
            || "</tool_call>".starts_with(rem))
    {
        return None;
    }
    Some(false)
}

enum ParamValueScan {
    Complete { val_end: usize, after_close: usize },
    Incomplete,
}

/// Depth-aware & CDATA-aware scan for the closing `</parameter>` of a parameter
/// value starting at `val_start` in `s`.
fn find_param_value_end(s: &str, val_start: usize, is_eof: bool) -> ParamValueScan {
    let mut pos = val_start;
    let mut depth: usize = 0;
    let mut loose_close: Option<(usize, usize)> = None;

    while let Some(rel_lt) = s[pos..].find('<') {
        let lt = pos + rel_lt;
        let rem = &s[lt..];

        if rem.starts_with("<![CDATA[") {
            let body = lt + "<![CDATA[".len();
            let Some(rel_end) = s[body..].find("]]>") else {
                return ParamValueScan::Incomplete;
            };
            pos = body + rel_end + "]]>".len();
            continue;
        }
        if !is_eof && "<![CDATA[".starts_with(rem) {
            return ParamValueScan::Incomplete;
        }

        if rem.starts_with("</parameter>") {
            let after_close = lt + "</parameter>".len();
            if depth > 0 {
                if loose_close.is_none() && check_after_param_close(&s[after_close..], is_eof) == Some(true) {
                    loose_close = Some((lt, after_close));
                }
                depth -= 1;
                pos = after_close;
                continue;
            }
            match check_after_param_close(&s[after_close..], is_eof) {
                Some(true) => {
                    return ParamValueScan::Complete {
                        val_end: lt,
                        after_close,
                    };
                }
                None => return ParamValueScan::Incomplete,
                Some(false) => {
                    pos = after_close;
                    continue;
                }
            }
        }
        if !is_eof && "</parameter>".starts_with(rem) {
            return ParamValueScan::Incomplete;
        }

        if rem.starts_with("<parameter=") {
            if let Some(next_pos) = match_nested_param_open(s, lt) {
                depth += 1;
                pos = next_pos;
                continue;
            }
            let after_open = &rem["<parameter=".len()..];
            if !is_eof
                && after_open.len() <= 128
                && !after_open.bytes().any(|b| matches!(b, b'\r' | b'\n' | b'<'))
            {
                return ParamValueScan::Incomplete;
            }
        }
        if !is_eof && "<parameter=".starts_with(rem) {
            return ParamValueScan::Incomplete;
        }

        pos = lt + 1;
    }

    if is_eof {
        if let Some((val_end, after_close)) = loose_close {
            return ParamValueScan::Complete {
                val_end,
                after_close,
            };
        }
    }
    ParamValueScan::Incomplete
}

/// Scans `<parameter=KEY>VALUE</parameter>` entries inside a function body
/// (starting right after `<function=NAME>`). Returns all complete `(key, raw_value)`
/// pairs and `Some(fn_close_end)` when depth-0 `</function>` was reached.
fn scan_function_body<'a>(body: &'a str, is_eof: bool) -> (Vec<(&'a str, &'a str)>, Option<usize>) {
    let mut params = Vec::new();
    let mut cursor = 0;

    while cursor < body.len() {
        cursor = skip_ascii_ws(body, cursor);
        if cursor >= body.len() {
            break;
        }
        let rem = &body[cursor..];
        if rem.starts_with("</function>") {
            return (params, Some(cursor + "</function>".len()));
        }
        if rem.starts_with("<parameter=") {
            let after_open = &rem["<parameter=".len()..];
            let Some(gt_rel) = after_open.find('>') else {
                break;
            };
            let key = after_open[..gt_rel].trim();
            let val_start = cursor + "<parameter=".len() + gt_rel + 1;
            match find_param_value_end(body, val_start, is_eof) {
                ParamValueScan::Complete {
                    val_end,
                    after_close,
                } => {
                    if !key.is_empty() {
                        params.push((key, &body[val_start..val_end]));
                    }
                    cursor = after_close;
                    continue;
                }
                ParamValueScan::Incomplete => break,
            }
        }
        if !is_eof && ("</function>".starts_with(rem) || "<parameter=".starts_with(rem)) {
            break;
        }
        // Skip unexpected text outside parameter tags up to next `<`.
        if let Some(next_lt) = rem[1..].find('<') {
            cursor += 1 + next_lt;
        } else {
            break;
        }
    }

    (params, None)
}

fn trailing_start_prefix_len(s: &str) -> usize {
    let mut best = 0;
    for marker in ["<tool_call>", "<function="] {
        if let Some(k) = helpers::ends_with_partial_token(s, marker) {
            best = best.max(k);
        }
    }
    best
}

impl QwenXmlParser {
    /// Create a new Qwen XML parser
    pub fn new() -> Self {
        Self {
            buffer: String::new(),
            prev_tool_call_arr: Vec::new(),
            current_tool_id: -1,
            current_tool_name_sent: false,
            streamed_args_for_tool: Vec::new(),
            tool_call_start_token: "<tool_call>",
            tool_call_end_token: "</tool_call>",
            in_envelope: false,
            in_function: false,
            absorb_orphan_close: false,
            current_function_name: String::new(),
            current_parameters: serde_json::Map::new(),
        }
    }

    fn build_tool_call(
        raw_name: &str,
        raw_params: &[(&str, &str)],
        tools: &[Tool],
    ) -> ParserResult<Option<ToolCall>> {
        let trimmed_name = raw_name.trim();
        if trimmed_name.is_empty() {
            return Ok(None);
        }
        let function_name = helpers::resolve_declared_tool_name(tools, trimmed_name)
            .unwrap_or_else(|| trimmed_name.to_string());
        let param_types = helpers::param_types_for_function(tools, &function_name);
        let mut parameters = serde_json::Map::new();
        for &(key, val) in raw_params {
            let json_val = coerce_value(val, param_types.get(key).map(String::as_str));
            parameters.insert(key.to_string(), json_val);
        }
        let arguments = serde_json::to_string(&parameters)
            .map_err(|e| ParserError::ParsingFailed(e.to_string()))?;
        Ok(Some(ToolCall {
            function: FunctionCall {
                name: function_name,
                arguments,
            },
        }))
    }

    fn begin_streaming_function(&mut self, raw_name: &str, tools: &[Tool]) -> ToolCallItem {
        let function_name = helpers::resolve_declared_tool_name(tools, raw_name)
            .unwrap_or_else(|| raw_name.to_string());
        self.current_function_name.clone_from(&function_name);
        self.current_tool_name_sent = true;
        self.in_function = true;
        self.current_parameters.clear();

        if self.current_tool_id == -1 {
            self.current_tool_id = 0;
        }
        helpers::ensure_capacity(
            self.current_tool_id,
            &mut self.prev_tool_call_arr,
            &mut self.streamed_args_for_tool,
        );
        self.prev_tool_call_arr[self.current_tool_id as usize] = serde_json::json!({
            "name": function_name,
            "arguments": {}
        });
        ToolCallItem {
            tool_index: self.current_tool_id as usize,
            name: Some(function_name),
            parameters: String::new(),
        }
    }

    fn stream_parsed_parameters(
        &mut self,
        tools: &[Tool],
        raw_params: &[(&str, &str)],
    ) -> Vec<ToolCallItem> {
        let mut calls = Vec::new();
        let param_types = helpers::param_types_for_function(tools, &self.current_function_name);
        let mut new_params = serde_json::Map::new();
        for &(key, value) in raw_params {
            let json_value = coerce_value(value, param_types.get(key).map(String::as_str));
            new_params.insert(key.to_string(), json_value);
        }

        if new_params != self.current_parameters {
            let current_args = &mut self.streamed_args_for_tool[self.current_tool_id as usize];
            if self.current_parameters.is_empty() {
                let mut items = Vec::new();
                for (key, value) in &new_params {
                    let key_json =
                        serde_json::to_string(key).unwrap_or_else(|_| format!("\"{key}\""));
                    let value_json = serde_json::to_string(value).unwrap_or_default();
                    items.push(format!("{key_json}: {value_json}"));
                }
                let json_fragment = format!("{{{}", items.join(", "));
                calls.push(ToolCallItem {
                    tool_index: self.current_tool_id as usize,
                    name: None,
                    parameters: json_fragment.clone(),
                });
                *current_args = json_fragment;
            } else {
                let new_keys: Vec<_> = new_params
                    .keys()
                    .filter(|k| !self.current_parameters.contains_key(*k))
                    .collect();
                if !new_keys.is_empty() {
                    let mut continuation_parts = Vec::new();
                    for key in new_keys {
                        if let Some(value) = new_params.get(key) {
                            let key_json =
                                serde_json::to_string(key).unwrap_or_else(|_| format!("\"{key}\""));
                            let value_json = serde_json::to_string(value).unwrap_or_default();
                            continuation_parts.push(format!("{key_json}: {value_json}"));
                        }
                    }
                    let json_fragment = format!(", {}", continuation_parts.join(", "));
                    calls.push(ToolCallItem {
                        tool_index: self.current_tool_id as usize,
                        name: None,
                        parameters: json_fragment.clone(),
                    });
                    current_args.push_str(&json_fragment);
                }
            }

            self.current_parameters.clone_from(&new_params);
            if let Some(tool_obj) =
                self.prev_tool_call_arr[self.current_tool_id as usize].as_object_mut()
            {
                tool_obj.insert("arguments".to_string(), Value::Object(new_params));
            }
        }

        calls
    }

    fn finish_streaming_function(&mut self) -> ToolCallItem {
        let current_args = &mut self.streamed_args_for_tool[self.current_tool_id as usize];
        let closing = if current_args.is_empty() { "{}" } else { "}" };
        current_args.push_str(closing);
        let item = ToolCallItem {
            tool_index: self.current_tool_id as usize,
            name: None,
            parameters: closing.to_string(),
        };
        self.in_function = false;
        self.current_tool_name_sent = false;
        self.current_function_name.clear();
        self.current_parameters.clear();
        self.current_tool_id += 1;
        item
    }

    fn find_next_naked_fn_in_buf(s: &str) -> (Option<(usize, String, usize)>, Option<usize>) {
        let mut search = 0;
        while let Some(rel) = s[search..].find("<function=") {
            let pos = search + rel;
            match check_naked_function(&s[pos..], false) {
                NakedFnCheck::Confirmed { name, body_offset } => {
                    return (Some((pos, name.to_string(), pos + body_offset)), None);
                }
                NakedFnCheck::NeedMore => return (None, Some(pos)),
                NakedFnCheck::Rejected => {
                    search = pos + "<function=".len();
                }
            }
        }
        (None, None)
    }

    /// Shared depth-aware non-streaming parse supporting multiple `<function=...>`
    /// per `<tool_call>` envelope and naked `<function=...>` calls.
    fn parse_complete_inner(
        &self,
        text: &str,
        tools: &[Tool],
    ) -> ParserResult<(String, Vec<ToolCall>)> {
        if !self.has_tool_markers(text) {
            return Ok((text.to_string(), vec![]));
        }

        let mut parsed = Vec::new();
        let mut first_call_pos: Option<usize> = None;
        let mut cursor = 0;

        while cursor < text.len() {
            let tc_pos = text[cursor..].find(self.tool_call_start_token).map(|p| cursor + p);
            let mut bare_found: Option<(usize, &str, usize)> = None;
            let mut search_fn = cursor;
            while let Some(rel) = text[search_fn..].find("<function=") {
                let fpos = search_fn + rel;
                if tc_pos.is_some_and(|tp| tp < fpos) {
                    break;
                }
                if let NakedFnCheck::Confirmed { name, body_offset } =
                    check_naked_function(&text[fpos..], true)
                {
                    bare_found = Some((fpos, name, fpos + body_offset));
                    break;
                }
                search_fn = fpos + "<function=".len();
            }

            match (tc_pos, bare_found) {
                (Some(tp), bf) if bf.is_none_or(|(bp, _, _)| tp <= bp) => {
                    let mut inner = tp + self.tool_call_start_token.len();
                    let mut any_in_env = false;
                    while inner < text.len() {
                        inner = skip_ascii_ws(text, inner);
                        if inner >= text.len() {
                            break;
                        }
                        if text[inner..].starts_with(self.tool_call_end_token) {
                            inner += self.tool_call_end_token.len();
                            break;
                        }
                        if let Some(after_fn) = text[inner..].strip_prefix("<function=") {
                            let Some(gt) = after_fn.find('>') else {
                                break;
                            };
                            let fn_name = after_fn[..gt].trim();
                            let body_start = inner + "<function=".len() + gt + 1;
                            let (raw_params, fn_end) = scan_function_body(&text[body_start..], true);
                            let Some(rel_end) = fn_end else {
                                break;
                            };
                            if let Ok(Some(tc)) = Self::build_tool_call(fn_name, &raw_params, tools) {
                                if first_call_pos.is_none() {
                                    first_call_pos = Some(tp);
                                }
                                any_in_env = true;
                                parsed.push(tc);
                            }
                            inner = body_start + rel_end;
                            continue;
                        }
                        break;
                    }
                    cursor = if any_in_env {
                        inner
                    } else {
                        tp + self.tool_call_start_token.len()
                    };
                }
                (_, Some((bp, fn_name, body_start))) => {
                    let (raw_params, fn_end) = scan_function_body(&text[body_start..], true);
                    let Some(rel_end) = fn_end else {
                        cursor = body_start;
                        continue;
                    };
                    let mut end_pos = body_start + rel_end;
                    let ws_after = skip_ascii_ws(text, end_pos);
                    if text[ws_after..].starts_with(self.tool_call_end_token) {
                        end_pos = ws_after + self.tool_call_end_token.len();
                    }
                    if let Ok(Some(tc)) = Self::build_tool_call(fn_name, &raw_params, tools) {
                        if first_call_pos.is_none() {
                            first_call_pos = Some(bp);
                        }
                        parsed.push(tc);
                    }
                    cursor = end_pos;
                }
                (Some(_), _) => unreachable!(),
                (None, None) => break,
            }
        }

        let Some(first_pos) = first_call_pos else {
            return Ok((text.to_string(), vec![]));
        };
        Ok((text[..first_pos].to_string(), parsed))
    }

    fn reset_streaming_state(&mut self) {
        self.in_envelope = false;
        self.in_function = false;
        self.absorb_orphan_close = false;
        self.current_tool_name_sent = false;
        self.current_function_name.clear();
        self.current_parameters.clear();
    }
}

impl Default for QwenXmlParser {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl ToolParser for QwenXmlParser {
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
        self.buffer.push_str(chunk);

        let mut normal_text = String::new();
        let mut calls: Vec<ToolCallItem> = vec![];

        loop {
            // State 1: Outside `<tool_call>` and outside `<function=...>`.
            if !self.in_envelope && !self.in_function {
                if self.absorb_orphan_close {
                    let ws = skip_ascii_ws(&self.buffer, 0);
                    let rem = &self.buffer[ws..];
                    if rem.is_empty() {
                        break;
                    }
                    if rem.starts_with(self.tool_call_end_token) {
                        self.buffer.drain(..ws + self.tool_call_end_token.len());
                        self.absorb_orphan_close = false;
                        continue;
                    }
                    if self.tool_call_end_token.starts_with(rem) {
                        break;
                    }
                    self.absorb_orphan_close = false;
                }

                let tc_pos = self.buffer.find(self.tool_call_start_token);
                let (naked_confirmed, naked_hold) = Self::find_next_naked_fn_in_buf(&self.buffer);

                // If an undecided `<function=` candidate appears before `<tool_call>`, hold from it.
                if let Some(hp) = naked_hold.filter(|&hp| tc_pos.is_none_or(|tp| hp < tp)) {
                    if hp > 0 {
                        let piece = &self.buffer[..hp];
                        if self.current_tool_id == -1 || !piece.trim().is_empty() {
                            normal_text.push_str(piece);
                        }
                        self.buffer.drain(..hp);
                    }
                    break;
                }

                match (tc_pos, naked_confirmed) {
                    (Some(tp), nc) if nc.as_ref().is_none_or(|(bp, _, _)| tp <= *bp) => {
                        if tp > 0 {
                            let piece = &self.buffer[..tp];
                            if self.current_tool_id == -1 || !piece.trim().is_empty() {
                                normal_text.push_str(piece);
                            }
                        }
                        self.buffer.drain(..tp + self.tool_call_start_token.len());
                        self.in_envelope = true;
                        continue;
                    }
                    (_, Some((bp, fn_name, body_start))) => {
                        if bp > 0 {
                            let piece = &self.buffer[..bp];
                            if self.current_tool_id == -1 || !piece.trim().is_empty() {
                                normal_text.push_str(piece);
                            }
                        }
                        self.buffer.drain(..body_start);
                        calls.push(self.begin_streaming_function(&fn_name, tools));
                        continue;
                    }
                    (Some(_), _) => unreachable!(),
                    (None, None) => {
                        let hold = trailing_start_prefix_len(&self.buffer);
                        let emit = self.buffer.len() - hold;
                        if emit > 0 {
                            let piece = &self.buffer[..emit];
                            if self.current_tool_id == -1 || !piece.trim().is_empty() {
                                normal_text.push_str(piece);
                            }
                            self.buffer.drain(..emit);
                        }
                        break;
                    }
                }
            }

            // State 2: Inside `<tool_call>...</tool_call>`, waiting for `<function=...>` or `</tool_call>`.
            if self.in_envelope && !self.in_function {
                let ws = skip_ascii_ws(&self.buffer, 0);
                if ws > 0 {
                    self.buffer.drain(..ws);
                }
                if self.buffer.is_empty() {
                    break;
                }
                if self.buffer.starts_with(self.tool_call_end_token) {
                    self.buffer.drain(..self.tool_call_end_token.len());
                    self.in_envelope = false;
                    continue;
                }
                if let Some(after_fn) = self.buffer.strip_prefix("<function=") {
                    let Some(gt) = after_fn.find('>') else {
                        if after_fn.len() > 128 || after_fn.contains('\n') {
                            self.in_envelope = false;
                            normal_text.push_str(&self.buffer);
                            self.buffer.clear();
                        }
                        break;
                    };
                    let raw_name = after_fn[..gt].trim().to_string();
                    let header_len = "<function=".len() + gt + 1;
                    self.buffer.drain(..header_len);
                    if raw_name.is_empty() {
                        self.in_envelope = false;
                        normal_text.push_str(&self.buffer);
                        self.buffer.clear();
                        break;
                    }
                    calls.push(self.begin_streaming_function(&raw_name, tools));
                    continue;
                }
                if self.tool_call_end_token.starts_with(&self.buffer)
                    || "<function=".starts_with(&self.buffer)
                {
                    break;
                }
                // Skip stray non-tag text inside `<tool_call>` up to next `<`.
                if let Some(next_lt) = self.buffer[1..].find('<') {
                    self.buffer.drain(..1 + next_lt);
                    continue;
                }
                break;
            }

            // State 3: Inside `<function=NAME>...</function>`.
            if self.in_function {
                let (param_calls, fn_close_end) = {
                    let (raw_params, fn_end) = scan_function_body(&self.buffer, false);
                    // Avoid borrow conflict by collecting owned slices only when changed.
                    let owned_params: Vec<(String, String)> = raw_params
                        .into_iter()
                        .map(|(k, v)| (k.to_string(), v.to_string()))
                        .collect();
                    let refs: Vec<(&str, &str)> = owned_params
                        .iter()
                        .map(|(k, v)| (k.as_str(), v.as_str()))
                        .collect();
                    let streamed = self.stream_parsed_parameters(tools, &refs);
                    (streamed, fn_end)
                };
                calls.extend(param_calls);

                if let Some(close_end) = fn_close_end {
                    let was_naked = !self.in_envelope;
                    calls.push(self.finish_streaming_function());
                    self.buffer.drain(..close_end);
                    if was_naked {
                        self.absorb_orphan_close = true;
                    }
                    continue;
                }
                break;
            }
        }

        Ok(StreamingParseResult { normal_text, calls })
    }

    fn has_tool_markers(&self, text: &str) -> bool {
        text.contains(self.tool_call_start_token)
            || (text.contains("<function=") && text.contains("</function>"))
    }

    fn take_unstreamed_normal_text(&mut self) -> String {
        helpers::take_unstreamed_normal_text(&mut self.buffer, self.current_tool_id)
    }

    fn get_unstreamed_tool_args(&self) -> Option<Vec<ToolCallItem>> {
        let tool_index = self.prev_tool_call_arr.len().checked_sub(1)?;
        let actual = self.streamed_args_for_tool.get(tool_index)?;
        let expected = self.prev_tool_call_arr[tool_index].get("arguments")?;
        if !actual.is_empty()
            && serde_json::from_str::<Value>(&format!("{actual}}}"))
                .ok()
                .as_ref()
                == Some(expected)
        {
            return Some(vec![ToolCallItem {
                tool_index,
                name: None,
                parameters: "}".to_string(),
            }]);
        }
        helpers::get_unstreamed_args(&self.prev_tool_call_arr, &self.streamed_args_for_tool)
    }

    fn reset(&mut self) {
        helpers::reset_parser_state(
            &mut self.buffer,
            &mut self.prev_tool_call_arr,
            &mut self.current_tool_id,
            &mut self.current_tool_name_sent,
            &mut self.streamed_args_for_tool,
        );
        self.reset_streaming_state();
    }
}

#[cfg(test)]
mod tests {
    use openai_protocol::common::Function;

    use super::*;

    #[test]
    fn test_safe_val_json() {
        assert_eq!(safe_val("42"), Value::Number(42.into()));
        assert_eq!(safe_val("1.5"), serde_json::json!(1.5));
        assert_eq!(safe_val("true"), Value::Bool(true));
        assert_eq!(safe_val("false"), Value::Bool(false));
        assert_eq!(safe_val("null"), Value::Null);
        assert_eq!(
            safe_val(r#"{"key": "value"}"#),
            serde_json::json!({"key": "value"})
        );
        assert_eq!(safe_val(r"[1, 2, 3]"), serde_json::json!([1, 2, 3]));
    }

    #[test]
    fn test_safe_val_python_literals() {
        assert_eq!(safe_val("True"), Value::Bool(true));
        assert_eq!(safe_val("False"), Value::Bool(false));
        assert_eq!(safe_val("None"), Value::Null);
    }

    #[test]
    fn test_safe_val_string_fallback_preserves_horizontal_indentation() {
        assert_eq!(
            safe_val("hello world"),
            Value::String("hello world".to_string())
        );
        assert_eq!(
            safe_val("  spaces  "),
            Value::String("  spaces  ".to_string())
        );
        assert_eq!(
            safe_val("\n    if x {\n        run();\n    }\n"),
            Value::String("    if x {\n        run();\n    }".to_string())
        );
    }

    #[test]
    fn test_safe_val_preserves_html_entities() {
        assert_eq!(
            safe_val("&lt;div&gt;"),
            Value::String("&lt;div&gt;".to_string())
        );
        assert_eq!(
            safe_val("Tom &amp; Jerry"),
            Value::String("Tom &amp; Jerry".to_string())
        );
        assert_eq!(safe_val("it&#39;s"), Value::String("it&#39;s".to_string()));
        assert_eq!(safe_val("&#x3C;"), Value::String("&#x3C;".to_string()));
    }

    fn tool_with_props(props: Value) -> Vec<Tool> {
        vec![Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "f".to_string(),
                description: None,
                parameters: serde_json::json!({"type": "object", "properties": props}),
                strict: None,
            },
        }]
    }

    #[tokio::test]
    async fn test_schema_aware_coercion_keeps_strings_and_unions() {
        let tools = tool_with_props(serde_json::json!({
            "limit": {"type": "string"},
            "flag": {"type": "string"},
            "opt_code": {"type": ["string", "null"]},
            "any_bool_str": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "coords": {"type": "string"},
            "cfg": {"type": "string"},
            "count": {"type": "integer"},
        }));
        let text = "<tool_call>\n<function=f>\n\
            <parameter=limit>4</parameter>\n\
            <parameter=flag>true</parameter>\n\
            <parameter=opt_code>007</parameter>\n\
            <parameter=any_bool_str>true</parameter>\n\
            <parameter=coords>[60,30]</parameter>\n\
            <parameter=cfg>{\"a\": 1}</parameter>\n\
            <parameter=count>5</parameter>\n\
            </function>\n</tool_call>";
        let (_, calls) = QwenXmlParser::new()
            .parse_complete_with_tools(text, &tools)
            .await
            .unwrap();
        assert_eq!(calls.len(), 1);
        let args: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args["limit"], Value::String("4".to_string()));
        assert_eq!(args["flag"], Value::String("true".to_string()));
        assert_eq!(args["opt_code"], Value::String("007".to_string()));
        assert_eq!(args["any_bool_str"], Value::String("true".to_string()));
        assert_eq!(args["coords"], Value::String("[60,30]".to_string()));
        assert_eq!(args["cfg"], Value::String("{\"a\": 1}".to_string()));
        assert_eq!(args["count"], Value::Number(5.into()));
    }

    #[tokio::test]
    async fn test_streaming_schema_aware_coercion() {
        let tools = tool_with_props(serde_json::json!({
            "limit": {"type": "string"},
            "count": {"type": "integer"},
        }));
        let text = "<tool_call>\n<function=f>\n\
            <parameter=limit>4</parameter>\n\
            <parameter=count>5</parameter>\n\
            </function>\n</tool_call>";
        let result = QwenXmlParser::new()
            .parse_incremental(text, &tools)
            .await
            .unwrap();
        let args: String = result.calls.iter().map(|c| c.parameters.as_str()).collect();
        assert!(
            args.contains(r#""limit": "4""#),
            "string param must stay string: {args}"
        );
        assert!(
            args.contains(r#""count": 5"#),
            "int param must coerce: {args}"
        );
    }

    #[tokio::test]
    async fn test_arg_values_with_entities_roundtrip_unchanged() {
        let literal = "<a>Tom &amp; Jerry</a> &lt;x&gt; it&#39;s";
        let text = format!(
            "<tool_call>\n<function=f>\n\
             <parameter=content>\n{literal}\n</parameter>\n\
             </function>\n</tool_call>"
        );

        let (_, calls) = QwenXmlParser::new().parse_complete(&text).await.unwrap();
        assert_eq!(calls.len(), 1);
        let args: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args["content"], Value::String(literal.to_string()));

        let tools = tool_with_props(serde_json::json!({
            "content": {"type": "string"},
        }));
        let (_, calls) = QwenXmlParser::new()
            .parse_complete_with_tools(&text, &tools)
            .await
            .unwrap();
        let args: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args["content"], Value::String(literal.to_string()));
    }

    #[tokio::test]
    async fn test_indentation_and_literal_closing_tags_inside_write_file() {
        let tools = vec![Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "write_file".to_string(),
                description: None,
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"}
                    }
                }),
                strict: None,
            },
        }];

        let file_content = concat!(
            "    fn example() {\n",
            "        let close_p = \"</parameter>\";\n",
            "        let close_f = \"</function>\";\n",
            "        let close_tc = \"</tool_call>\";\n",
            "        let nested = \"<parameter=inner>val</parameter>\n</function>\n</tool_call>\";\n",
            "\t\treturn;\n",
            "    }\n"
        );
        let payload = format!(
            "<tool_call>\n<function=write_file>\n\
             <parameter=path>\nsrc/parser.rs\n</parameter>\n\
             <parameter=content>\n{file_content}\n</parameter>\n\
             </function>\n</tool_call>"
        );

        // 1. Complete parse
        let (normal, calls) = QwenXmlParser::new()
            .parse_complete_with_tools(&payload, &tools)
            .await
            .unwrap();
        assert!(normal.is_empty());
        assert_eq!(calls.len(), 1);
        let args: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args["path"], "src/parser.rs");
        assert_eq!(args["content"], file_content);

        // 2. Streaming parse with tiny 5-byte chunks splitting closing tags
        let mut stream_parser = QwenXmlParser::new();
        let mut streamed_args = String::new();
        let mut streamed_name = None;
        for ch in payload.as_bytes().chunks(5) {
            let s = std::str::from_utf8(ch).unwrap();
            let r = stream_parser.parse_incremental(s, &tools).await.unwrap();
            for item in r.calls {
                if item.name.is_some() {
                    streamed_name = item.name;
                }
                streamed_args.push_str(&item.parameters);
            }
        }
        assert_eq!(streamed_name.as_deref(), Some("write_file"));
        let streamed_val: Value = serde_json::from_str(&streamed_args).unwrap();
        assert_eq!(streamed_val["content"], file_content);
    }

    #[tokio::test]
    async fn test_multi_function_envelope_and_naked_second_call_without_close_tag() {
        let tools = tool_with_props(serde_json::json!({
            "cmd": {"type": "string"},
        }));
        let payload = concat!(
            "Prose mentioning <function=foo> is a tag.\n",
            "<tool_call>\n",
            "<function=f><parameter=cmd>echo 1</parameter></function>\n",
            "<function=f><parameter=cmd>echo 2</parameter></function>\n",
            "</tool_call>\n",
            "<function=f>\n<parameter=cmd>\n  echo 3\n</parameter>\n</function>"
        );

        let (normal, calls) = QwenXmlParser::new()
            .parse_complete_with_tools(payload, &tools)
            .await
            .unwrap();
        assert_eq!(normal, "Prose mentioning <function=foo> is a tag.\n");
        assert_eq!(calls.len(), 3);
        let a2: Value = serde_json::from_str(&calls[2].function.arguments).unwrap();
        assert_eq!(a2["cmd"], "  echo 3");

        let mut sp = QwenXmlParser::new();
        let mut norm_s = String::new();
        let mut by_idx: std::collections::BTreeMap<usize, (String, String)> = Default::default();
        for ch in payload.as_bytes().chunks(7) {
            let r = sp
                .parse_incremental(std::str::from_utf8(ch).unwrap(), &tools)
                .await
                .unwrap();
            norm_s.push_str(&r.normal_text);
            for c in r.calls {
                let entry = by_idx.entry(c.tool_index).or_default();
                if let Some(n) = c.name {
                    entry.0 = n;
                }
                entry.1.push_str(&c.parameters);
            }
        }
        assert_eq!(norm_s, "Prose mentioning <function=foo> is a tag.\n");
        assert_eq!(by_idx.len(), 3);
        let s2: Value = serde_json::from_str(&by_idx[&2].1).unwrap();
        assert_eq!(s2["cmd"], "  echo 3");
    }
}
