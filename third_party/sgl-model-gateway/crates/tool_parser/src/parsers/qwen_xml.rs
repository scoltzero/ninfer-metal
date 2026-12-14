use std::{fmt::Write as _, sync::OnceLock};

use async_trait::async_trait;
use openai_protocol::common::Tool;
use serde_json::Value;

use crate::{
    errors::{ParserError, ParserResult},
    parsers::helpers,
    traits::ToolParser,
    types::{FunctionCall, StreamingParseResult, ToolCall, ToolCallItem},
};

fn q4_s9_stream_xml_tool_disabled() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(|| {
        std::env::var("OMLX_M5_DISABLE_Q4_S9_STREAM_XML_TOOL")
            .ok()
            .is_some_and(|v| {
                let t = v.trim();
                !t.is_empty() && t != "0" && !t.eq_ignore_ascii_case("false")
            })
    })
}

/// State for an open `<parameter=KEY>...</parameter>` inside a streaming function call.
enum ActiveParam {
    /// Declared `"string"` parameter streamed incrementally as JSON string chunks.
    StreamingString {
        key: String,
        /// True immediately after `<parameter=KEY>` until at most one leading `\r?\n`
        /// has been checked/stripped (matching `helpers::strip_single_edge_newlines`).
        leading_nl_pending: bool,
        /// Nesting depth of literal `<parameter=...>` tags inside the string value.
        depth: usize,
        /// Whether the scanner is currently inside a literal `<![CDATA[...]]>` span.
        in_cdata: bool,
        /// Raw unescaped string content emitted so far (for `prev_tool_call_arr` parity).
        accumulated_value: String,
    },
    /// Declared scalar (`integer`, `number`, `boolean`) parameter whose JSON key
    /// is streamed immediately upon `<parameter=key>` and whose value is emitted
    /// immediately upon `</parameter>` without waiting for the next tag prefix.
    StreamingScalar {
        key: String,
        declared_type: Option<String>,
    },
    /// Non-string (`array`, `object`, or scalar when disabled), untyped,
    /// empty-key, or duplicate-key parameter buffered until depth-0 `</parameter>`.
    Buffered {
        key: String,
        declared_type: Option<String>,
        skip_emit: bool,
    },
}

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
    active_param: Option<ActiveParam>,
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

/// Find the earliest boundary ending a scalar parameter value: either a proper
/// `</parameter>` close tag (which is consumed) or a structural tag
/// (`</function>`, `</tool_call>`, `<parameter=`) emitted when the model
/// omitted `</parameter>` (which is left in the buffer for State 3).
fn find_scalar_param_end(s: &str) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for (marker, consume) in [
        ("</parameter>", true),
        ("</function>", false),
        ("</tool_call>", false),
        ("<parameter=", false),
    ] {
        if let Some(pos) = s.find(marker) {
            let consume_end = if consume { pos + marker.len() } else { pos };
            if best.is_none_or(|(best_pos, _)| pos < best_pos) {
                best = Some((pos, consume_end));
            }
        }
    }
    best
}

/// Coerce a declared scalar (`integer`/`number`/`boolean`) parameter value,
/// returning `Value::Null` when empty and stripping trailing typo close tags
/// like `</param>` before falling back to `coerce_value`.
fn coerce_scalar_value(raw: &str, declared_type: Option<&str>) -> Value {
    let trimmed = helpers::strip_single_edge_newlines(raw).trim();
    if trimmed.is_empty() {
        return Value::Null;
    }
    if let Some(v) = helpers::coerce_by_schema_type(trimmed, declared_type) {
        return v;
    }
    if let Some(lt) = trimmed.find("</") {
        let before = trimmed[..lt].trim();
        if before.is_empty() {
            return Value::Null;
        }
        if let Some(v) = helpers::coerce_by_schema_type(before, declared_type) {
            return v;
        }
    }
    coerce_value(raw, declared_type)
}

/// Detect a complete mismatched close tag (e.g. `</param>`) at EOF so EOF
/// recovery rescues typo-closed scalars while returning `None` for truly
/// mid-value truncated outputs (e.g. `42` with no close tag).
fn find_scalar_eof_typo_close(s: &str) -> Option<usize> {
    let lt = s.find("</")?;
    s[lt..].contains('>').then_some(lt)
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
    if !q4_s9_stream_xml_tool_disabled() {
        if rem.starts_with("<param") || rem.starts_with("</func") || rem.starts_with("</tool") {
            return Some(true);
        }
        if !is_eof
            && ("<param".starts_with(rem)
                || "</func".starts_with(rem)
                || "</tool".starts_with(rem))
        {
            return None;
        }
        return Some(false);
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

enum StringStreamStep {
    Complete {
        val_end: usize,
        after_close: usize,
    },
    Partial {
        emit_end: usize,
        new_depth: usize,
        new_in_cdata: bool,
    },
}

/// Appends `s` as JSON string content (without surrounding quotes) matching RFC 8259 / `serde_json`.
fn push_json_escaped_str(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut start = 0;
    for (i, &b) in bytes.iter().enumerate() {
        let esc: Option<&str> = match b {
            b'"' => Some("\\\""),
            b'\\' => Some("\\\\"),
            0x08 => Some("\\b"),
            0x0c => Some("\\f"),
            b'\n' => Some("\\n"),
            b'\r' => Some("\\r"),
            b'\t' => Some("\\t"),
            0x00..=0x1f => None,
            _ => continue,
        };
        if start < i {
            out.push_str(&s[start..i]);
        }
        if let Some(seq) = esc {
            out.push_str(seq);
        } else {
            let _ = write!(out, "\\u{b:04x}");
        }
        start = i + 1;
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
}

/// Strips at most one trailing `\r\n` or `\n` (matching the trailing half of
/// `helpers::strip_single_edge_newlines`).
#[inline]
fn strip_one_trailing_newline(s: &str) -> &str {
    if let Some(rest) = s.strip_suffix("\r\n") {
        rest
    } else if let Some(rest) = s.strip_suffix('\n') {
        rest
    } else {
        s
    }
}

/// Trailing bytes (0..=2) of `s` that could turn out to be the single stripped
/// edge newline right before `</parameter>` (`\r\n`, `\n`, or `\r` awaiting `\n`).
#[inline]
fn trailing_edge_newline_hold(s: &str) -> usize {
    if s.ends_with("\r\n") {
        2
    } else if s.ends_with('\n') || s.ends_with('\r') {
        1
    } else {
        0
    }
}

/// Incremental depth- and CDATA-aware scan of an active `"string"` parameter buffer.
/// Emits every confirmed character immediately while holding back only the minimal
/// trailing bytes needed to avoid splitting a closing tag, nested tag opener, CDATA
/// delimiter, or single trailing edge newline before `</parameter>`.
fn scan_streaming_string(buf: &str, mut depth: usize, mut in_cdata: bool) -> StringStreamStep {
    let mut pos = 0;

    loop {
        if in_cdata {
            if let Some(rel_end) = buf[pos..].find("]]>") {
                pos += rel_end + "]]>".len();
                in_cdata = false;
                continue;
            }
            let tail = &buf[pos..];
            let hold = if tail.ends_with("]]") {
                2
            } else if tail.ends_with(']') {
                1
            } else {
                0
            };
            return StringStreamStep::Partial {
                emit_end: buf.len() - hold,
                new_depth: depth,
                new_in_cdata: true,
            };
        }

        let Some(rel_lt) = buf[pos..].find('<') else {
            let hold = if depth == 0 {
                trailing_edge_newline_hold(buf)
            } else {
                0
            };
            return StringStreamStep::Partial {
                emit_end: buf.len() - hold,
                new_depth: depth,
                new_in_cdata: false,
            };
        };

        let lt = pos + rel_lt;
        let rem = &buf[lt..];

        if rem.starts_with("<![CDATA[") {
            pos = lt + "<![CDATA[".len();
            in_cdata = true;
            continue;
        }
        if "<![CDATA[".starts_with(rem) {
            let hold = if depth == 0 {
                trailing_edge_newline_hold(&buf[..lt])
            } else {
                0
            };
            return StringStreamStep::Partial {
                emit_end: lt - hold,
                new_depth: depth,
                new_in_cdata: false,
            };
        }

        if rem.starts_with("</parameter>") {
            let after_close = lt + "</parameter>".len();
            if depth > 0 {
                depth -= 1;
                pos = after_close;
                continue;
            }
            match check_after_param_close(&buf[after_close..], false) {
                Some(true) => {
                    return StringStreamStep::Complete {
                        val_end: lt,
                        after_close,
                    };
                }
                None => {
                    let hold = trailing_edge_newline_hold(&buf[..lt]);
                    return StringStreamStep::Partial {
                        emit_end: lt - hold,
                        new_depth: 0,
                        new_in_cdata: false,
                    };
                }
                Some(false) => {
                    pos = after_close;
                    continue;
                }
            }
        }
        if "</parameter>".starts_with(rem) {
            let hold = if depth == 0 {
                trailing_edge_newline_hold(&buf[..lt])
            } else {
                0
            };
            return StringStreamStep::Partial {
                emit_end: lt - hold,
                new_depth: depth,
                new_in_cdata: false,
            };
        }

        if let Some(after_open) = rem.strip_prefix("<parameter=") {
            if let Some(next_pos) = match_nested_param_open(buf, lt) {
                depth += 1;
                pos = next_pos;
                continue;
            }
            if after_open.len() <= 128
                && !after_open
                    .bytes()
                    .any(|b| matches!(b, b'\r' | b'\n' | b'<'))
            {
                let hold = if depth == 0 {
                    trailing_edge_newline_hold(&buf[..lt])
                } else {
                    0
                };
                return StringStreamStep::Partial {
                    emit_end: lt - hold,
                    new_depth: depth,
                    new_in_cdata: false,
                };
            }
        }
        if "<parameter=".starts_with(rem) {
            let hold = if depth == 0 {
                trailing_edge_newline_hold(&buf[..lt])
            } else {
                0
            };
            return StringStreamStep::Partial {
                emit_end: lt - hold,
                new_depth: depth,
                new_in_cdata: false,
            };
        }

        pos = lt + 1;
    }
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
                ParamValueScan::Incomplete => {
                    if is_eof {
                        if let Some(fn_rel) = body[val_start..].find("</function>") {
                            let slice = &body[val_start..val_start + fn_rel];
                            if !slice.contains("<parameter=") && !slice.contains("<function=") {
                                if !key.is_empty() {
                                    params.push((key, slice));
                                }
                                return (params, Some(val_start + fn_rel + "</function>".len()));
                            }
                        }
                    }
                    break;
                }
            }
        }
        if !is_eof && ("</function>".starts_with(rem) || "<parameter=".starts_with(rem)) {
            break;
        }
        // Skip unexpected text outside parameter tags up to next `<`.
        let skip = rem.chars().next().map_or(0, char::len_utf8);
        if let Some(next_lt) = rem[skip..].find('<') {
            cursor += skip + next_lt;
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
            active_param: None,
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
            let declared_type = param_types.get(key).map(String::as_str);
            let json_val = if matches!(declared_type, Some("integer" | "number" | "boolean")) {
                coerce_scalar_value(val, declared_type)
            } else {
                coerce_value(val, declared_type)
            };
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
        self.active_param = None;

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

    /// Appends a JSON argument fragment to `streamed_args_for_tool` and coalesces it
    /// into the last parameter-only `ToolCallItem` for the active tool call.
    fn push_param_fragment(&mut self, calls: &mut Vec<ToolCallItem>, fragment: &str) {
        if fragment.is_empty() {
            return;
        }
        let tool_index = self.current_tool_id as usize;
        self.streamed_args_for_tool[tool_index].push_str(fragment);
        if let Some(last) = calls
            .last_mut()
            .filter(|c| c.tool_index == tool_index && c.name.is_none())
        {
            last.parameters.push_str(fragment);
        } else {
            calls.push(ToolCallItem {
                tool_index,
                name: None,
                parameters: fragment.to_string(),
            });
        }
    }

    fn param_prefix(&self, tool_index: usize) -> &'static str {
        let actual = self.streamed_args_for_tool[tool_index].as_str();
        if actual.is_empty() {
            "{"
        } else if actual == "{" {
            ""
        } else {
            ", "
        }
    }

    fn commit_completed_param(&mut self, key: String, value: Value) {
        self.current_parameters.insert(key, value);
        let tool_index = self.current_tool_id as usize;
        if let Some(tool_obj) = self.prev_tool_call_arr[tool_index].as_object_mut() {
            tool_obj.insert(
                "arguments".to_string(),
                Value::Object(self.current_parameters.clone()),
            );
        }
    }

    fn finish_streaming_function(&mut self, calls: &mut Vec<ToolCallItem>) {
        let tool_index = self.current_tool_id as usize;
        let closing = if self.streamed_args_for_tool[tool_index].is_empty() {
            "{}"
        } else {
            "}"
        };
        self.push_param_fragment(calls, closing);
        self.in_function = false;
        self.active_param = None;
        self.current_tool_name_sent = false;
        self.current_function_name.clear();
        self.current_parameters.clear();
        self.current_tool_id += 1;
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
        self.active_param = None;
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
                        if !q4_s9_stream_xml_tool_disabled() {
                            self.push_param_fragment(&mut calls, "{");
                        }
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
                    if !q4_s9_stream_xml_tool_disabled() {
                        self.push_param_fragment(&mut calls, "{");
                    }
                    continue;
                }
                if self.tool_call_end_token.starts_with(&self.buffer)
                    || "<function=".starts_with(&self.buffer)
                {
                    break;
                }
                // Skip stray non-tag text inside `<tool_call>` up to next `<`.
                let skip = self.buffer.chars().next().map_or(0, char::len_utf8);
                if let Some(next_lt) = self.buffer[skip..].find('<') {
                    self.buffer.drain(..skip + next_lt);
                    continue;
                }
                self.buffer.clear();
                break;
            }

            // State 3: Inside `<function=NAME>...</function>`.
            if self.in_function {
                if let Some(mut active) = self.active_param.take() {
                    match &mut active {
                        ActiveParam::StreamingString {
                            key,
                            leading_nl_pending,
                            depth,
                            in_cdata,
                            accumulated_value,
                        } => {
                            if *leading_nl_pending {
                                if self.buffer.is_empty() || self.buffer == "\r" {
                                    self.active_param = Some(active);
                                    break;
                                }
                                if self.buffer.starts_with("\r\n") {
                                    self.buffer.drain(..2);
                                } else if self.buffer.starts_with('\n') {
                                    self.buffer.drain(..1);
                                }
                                *leading_nl_pending = false;
                                if self.buffer.is_empty() {
                                    self.active_param = Some(active);
                                    break;
                                }
                            }

                            match scan_streaming_string(&self.buffer, *depth, *in_cdata) {
                                StringStreamStep::Complete {
                                    val_end,
                                    after_close,
                                } => {
                                    let final_piece =
                                        strip_one_trailing_newline(&self.buffer[..val_end]);
                                    let mut frag = String::with_capacity(final_piece.len() + 1);
                                    push_json_escaped_str(&mut frag, final_piece);
                                    frag.push('"');
                                    accumulated_value.push_str(final_piece);
                                    let completed_key = std::mem::take(key);
                                    let completed_val = std::mem::take(accumulated_value);
                                    self.buffer.drain(..after_close);
                                    self.push_param_fragment(&mut calls, &frag);
                                    self.commit_completed_param(
                                        completed_key,
                                        Value::String(completed_val),
                                    );
                                    continue;
                                }
                                StringStreamStep::Partial {
                                    emit_end,
                                    new_depth,
                                    new_in_cdata,
                                } => {
                                    if emit_end > 0 {
                                        let mut frag = String::with_capacity(emit_end);
                                        push_json_escaped_str(&mut frag, &self.buffer[..emit_end]);
                                        accumulated_value.push_str(&self.buffer[..emit_end]);
                                        self.buffer.drain(..emit_end);
                                        self.push_param_fragment(&mut calls, &frag);
                                        *depth = new_depth;
                                        *in_cdata = new_in_cdata;
                                    }
                                    self.active_param = Some(active);
                                    break;
                                }
                            }
                        }
                        ActiveParam::StreamingScalar {
                            key,
                            declared_type,
                        } => {
                            if let Some((val_end, consume_end)) =
                                find_scalar_param_end(&self.buffer)
                            {
                                let json_value = coerce_scalar_value(
                                    &self.buffer[..val_end],
                                    declared_type.as_deref(),
                                );
                                let value_json =
                                    serde_json::to_string(&json_value).unwrap_or_default();
                                let completed_key = std::mem::take(key);
                                self.buffer.drain(..consume_end);
                                self.push_param_fragment(&mut calls, &value_json);
                                self.commit_completed_param(completed_key, json_value);
                                continue;
                            }
                            self.active_param = Some(active);
                            break;
                        }
                        ActiveParam::Buffered {
                            key,
                            declared_type,
                            skip_emit,
                        } => match find_param_value_end(&self.buffer, 0, false) {
                            ParamValueScan::Complete {
                                val_end,
                                after_close,
                            } => {
                                if !*skip_emit {
                                    let json_value = coerce_value(
                                        &self.buffer[..val_end],
                                        declared_type.as_deref(),
                                    );
                                    let key_json = serde_json::to_string(key.as_str())
                                        .unwrap_or_else(|_| format!("\"{key}\""));
                                    let value_json =
                                        serde_json::to_string(&json_value).unwrap_or_default();
                                    let tool_index = self.current_tool_id as usize;
                                    let prefix = self.param_prefix(tool_index);
                                    let frag = format!("{prefix}{key_json}: {value_json}");
                                    let completed_key = std::mem::take(key);
                                    self.push_param_fragment(&mut calls, &frag);
                                    self.commit_completed_param(completed_key, json_value);
                                }
                                self.buffer.drain(..after_close);
                                continue;
                            }
                            ParamValueScan::Incomplete => {
                                self.active_param = Some(active);
                                break;
                            }
                        },
                    }
                }

                // Between parameters inside `<function=NAME>...</function>`.
                let ws = skip_ascii_ws(&self.buffer, 0);
                if ws > 0 {
                    self.buffer.drain(..ws);
                }
                if self.buffer.is_empty() {
                    break;
                }
                if self.buffer.starts_with("</function>") {
                    let was_naked = !self.in_envelope;
                    self.finish_streaming_function(&mut calls);
                    self.buffer.drain(.."</function>".len());
                    if was_naked {
                        self.absorb_orphan_close = true;
                    }
                    continue;
                }
                if self.buffer.starts_with(self.tool_call_end_token) {
                    self.finish_streaming_function(&mut calls);
                    self.buffer.drain(..self.tool_call_end_token.len());
                    self.in_envelope = false;
                    continue;
                }
                if let Some(after_open) = self.buffer.strip_prefix("<parameter=") {
                    let Some(gt_rel) = after_open.find('>') else {
                        break;
                    };
                    let key = after_open[..gt_rel].trim().to_string();
                    let header_len = "<parameter=".len() + gt_rel + 1;
                    self.buffer.drain(..header_len);

                    let skip_emit = key.is_empty() || self.current_parameters.contains_key(&key);
                    let declared_type = if skip_emit {
                        None
                    } else {
                        helpers::param_types_for_function(tools, &self.current_function_name)
                            .remove(&key)
                    };

                    if !skip_emit && declared_type.as_deref() == Some("string") {
                        let key_json = serde_json::to_string(&key)
                            .unwrap_or_else(|_| format!("\"{key}\""));
                        let tool_index = self.current_tool_id as usize;
                        let prefix = self.param_prefix(tool_index);
                        let open_frag = format!("{prefix}{key_json}: \"");
                        self.push_param_fragment(&mut calls, &open_frag);
                        self.active_param = Some(ActiveParam::StreamingString {
                            key,
                            leading_nl_pending: true,
                            depth: 0,
                            in_cdata: false,
                            accumulated_value: String::new(),
                        });
                    } else if !skip_emit
                        && !q4_s9_stream_xml_tool_disabled()
                        && matches!(
                            declared_type.as_deref(),
                            Some("integer" | "number" | "boolean")
                        )
                    {
                        let key_json = serde_json::to_string(&key)
                            .unwrap_or_else(|_| format!("\"{key}\""));
                        let tool_index = self.current_tool_id as usize;
                        let prefix = self.param_prefix(tool_index);
                        let open_frag = format!("{prefix}{key_json}: ");
                        self.push_param_fragment(&mut calls, &open_frag);
                        self.active_param = Some(ActiveParam::StreamingScalar {
                            key,
                            declared_type,
                        });
                    } else {
                        self.active_param = Some(ActiveParam::Buffered {
                            key,
                            declared_type,
                            skip_emit,
                        });
                    }
                    continue;
                }
                if "</function>".starts_with(&self.buffer)
                    || self.tool_call_end_token.starts_with(&self.buffer)
                    || "<parameter=".starts_with(&self.buffer)
                {
                    break;
                }
                // Skip unexpected text outside parameter tags up to next `<`.
                let skip = self.buffer.chars().next().map_or(0, char::len_utf8);
                if let Some(next_lt) = self.buffer[skip..].find('<') {
                    self.buffer.drain(..skip + next_lt);
                    continue;
                }
                self.buffer.clear();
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

        if let Some(active) = &self.active_param {
            match active {
                ActiveParam::StreamingString {
                    leading_nl_pending: false,
                    depth: 0,
                    in_cdata: false,
                    ..
                } => {
                    if let ParamValueScan::Complete { val_end, .. } =
                        find_param_value_end(&self.buffer, 0, true)
                    {
                        let final_piece = strip_one_trailing_newline(&self.buffer[..val_end]);
                        let mut suffix = String::with_capacity(final_piece.len() + 2);
                        push_json_escaped_str(&mut suffix, final_piece);
                        suffix.push_str("\"}");
                        return Some(vec![ToolCallItem {
                            tool_index,
                            name: None,
                            parameters: suffix,
                        }]);
                    }
                    return None;
                }
                ActiveParam::StreamingString { .. } => return None,
                ActiveParam::StreamingScalar { declared_type, .. } => {
                    if let Some(val_end) = find_scalar_param_end(&self.buffer)
                        .map(|(val_end, _)| val_end)
                        .or_else(|| find_scalar_eof_typo_close(&self.buffer))
                    {
                        let json_value = coerce_scalar_value(
                            &self.buffer[..val_end],
                            declared_type.as_deref(),
                        );
                        let value_json =
                            serde_json::to_string(&json_value).unwrap_or_default();
                        return Some(vec![ToolCallItem {
                            tool_index,
                            name: None,
                            parameters: format!("{value_json}}}"),
                        }]);
                    }
                    return None;
                }
                ActiveParam::Buffered {
                    key,
                    declared_type,
                    skip_emit: false,
                } => {
                    if let ParamValueScan::Complete { val_end, .. } =
                        find_param_value_end(&self.buffer, 0, true)
                    {
                        let json_value =
                            coerce_value(&self.buffer[..val_end], declared_type.as_deref());
                        let key_json = serde_json::to_string(key.as_str())
                            .unwrap_or_else(|_| format!("\"{key}\""));
                        let value_json =
                            serde_json::to_string(&json_value).unwrap_or_default();
                        let prefix = self.param_prefix(tool_index);
                        return Some(vec![ToolCallItem {
                            tool_index,
                            name: None,
                            parameters: format!("{prefix}{key_json}: {value_json}}}"),
                        }]);
                    }
                    return None;
                }
                ActiveParam::Buffered { skip_emit: true, .. } => {}
            }
        }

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

    #[test]
    fn test_push_json_escaped_str_matches_serde_json() {
        let mut sample = String::new();
        for byte in 0u8..=127u8 {
            sample.push(byte as char);
        }
        sample.push_str("中文🚀\u{2028}slash/quote\"back\\tab\tcr\rnl\n");

        let mut escaped = String::new();
        push_json_escaped_str(&mut escaped, &sample);
        let expected = serde_json::to_string(&sample).unwrap();
        assert_eq!(escaped, expected[1..expected.len() - 1]);
    }

    #[tokio::test]
    async fn test_incremental_streaming_write_file_emits_deltas_before_close() {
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

        let code = concat!(
            "pub fn greet(name: &str) -> String {\n",
            "    let path = \"C:\\\\Users\\\\dev\\\\file.txt\";\n",
            "    let msg = format!(\"Hello, \\\"{name}\\\"!\\t中文🚀\");\n",
            "    let ctrl = \"a\x08b\x0cc\x01d\";\n",
            "    format!(\"{path}: {msg} {ctrl}\")\n",
            "}\n"
        );
        let prefix = "<tool_call>\n<function=write_file>\n<parameter=path>\nsrc/greet.rs\n</parameter>\n<parameter=content>\n";
        let suffix = "\n</parameter>\n</function>\n</tool_call>";

        let mut parser = QwenXmlParser::new();
        let mut streamed_args = String::new();
        let mut content_delta_events = 0usize;

        // Feed header up to start of `content` value.
        for ch in prefix.chars().collect::<Vec<_>>().chunks(4) {
            let s: String = ch.iter().collect();
            let r = parser.parse_incremental(&s, &tools).await.unwrap();
            for item in r.calls {
                streamed_args.push_str(&item.parameters);
            }
        }
        assert!(
            streamed_args.contains(r#""path": "src/greet.rs""#),
            "path should already be streamed: {streamed_args}"
        );
        assert!(
            streamed_args.ends_with(r#", "content": ""#),
            "content key + opening quote should emit immediately on tag open: {streamed_args}"
        );

        // Stream the file body in tiny 5-char token-like chunks BEFORE `</parameter>` arrives.
        for ch in code.chars().collect::<Vec<_>>().chunks(5) {
            let s: String = ch.iter().collect();
            let r = parser.parse_incremental(&s, &tools).await.unwrap();
            for item in r.calls {
                if item.name.is_none() && !item.parameters.is_empty() {
                    content_delta_events += 1;
                    streamed_args.push_str(&item.parameters);
                }
            }
        }
        assert!(
            content_delta_events >= 20,
            "expected incremental streaming chunks before </parameter>, got {content_delta_events}"
        );
        // Almost the entire content should already have been flushed (at most 2-byte newline holdback).
        assert!(
            streamed_args.contains("pub fn greet"),
            "content body must stream before </parameter>: {streamed_args}"
        );

        // Finish closing tags in 3-char chunks.
        for ch in suffix.chars().collect::<Vec<_>>().chunks(3) {
            let s: String = ch.iter().collect();
            let r = parser.parse_incremental(&s, &tools).await.unwrap();
            for item in r.calls {
                streamed_args.push_str(&item.parameters);
            }
        }

        let parsed: Value = serde_json::from_str(&streamed_args).unwrap();
        assert_eq!(parsed["path"], "src/greet.rs");
        assert_eq!(parsed["content"], code);
        assert_eq!(parser.streamed_args_for_tool.len(), 1);
        assert_eq!(parser.streamed_args_for_tool[0], streamed_args);
        assert_eq!(parser.prev_tool_call_arr[0]["arguments"], parsed);
        assert!(parser.get_unstreamed_tool_args().is_none());
    }

    #[tokio::test]
    async fn test_incremental_streaming_edge_newlines_across_chunk_sizes() {
        let tools = tool_with_props(serde_json::json!({
            "content": {"type": "string"},
        }));

        let raw_values = [
            "",
            "\n",
            "\r\n",
            "\n\n",
            "\r\n\r\n",
            "\r\n\n",
            "\n\r\n",
            "\r\n\r\n\n",
            "\r",
            "a\r",
            "a\r\n",
            "a\r\n\n",
            "a\n\r\n",
            "\n  indented line 1\r\n  indented line 2\r\n",
            "\n\n  keep leading and trailing blank line\n\n",
        ];

        for raw in raw_values {
            let payload = format!(
                "<tool_call>\n<function=f>\n<parameter=content>{raw}</parameter>\n</function>\n</tool_call>"
            );
            let (_, complete_calls) = QwenXmlParser::new()
                .parse_complete_with_tools(&payload, &tools)
                .await
                .unwrap();
            assert_eq!(complete_calls.len(), 1);
            let expected: Value =
                serde_json::from_str(&complete_calls[0].function.arguments).unwrap();

            for chunk_size in [1usize, 2, 3, 5] {
                let mut parser = QwenXmlParser::new();
                let mut streamed = String::new();
                for ch in payload.as_bytes().chunks(chunk_size) {
                    let s = std::str::from_utf8(ch).unwrap();
                    let r = parser.parse_incremental(s, &tools).await.unwrap();
                    for item in r.calls {
                        streamed.push_str(&item.parameters);
                    }
                }
                let actual: Value = serde_json::from_str(&streamed).unwrap_or_else(|e| {
                    panic!("invalid JSON for raw={raw:?} chunk={chunk_size}: {e}\nstreamed={streamed}")
                });
                assert_eq!(
                    actual, expected,
                    "mismatch for raw={raw:?} chunk_size={chunk_size}"
                );
            }
        }
    }

    #[tokio::test]
    async fn test_incremental_streaming_partial_tags_nested_params_and_cdata() {
        let tools = tool_with_props(serde_json::json!({
            "content": {"type": "string"},
        }));

        let content = concat!(
            "line1 </paragraph> not a close\n",
            "let a = \"</parameter>\";\n",
            "let b = \"<parameter=inner>nested\n</parameter>\n</function>\";\n",
            "let c = \"<![CDATA[raw </parameter> inside cdata]]>\";\n",
            "let d = \"<parameter=not_closed_tag\nstill literal\";\n",
            "end"
        );
        let payload = format!(
            "<tool_call>\n<function=f>\n<parameter=content>\n{content}\n</parameter>\n</function>\n</tool_call>"
        );

        let (_, complete_calls) = QwenXmlParser::new()
            .parse_complete_with_tools(&payload, &tools)
            .await
            .unwrap();
        let expected: Value =
            serde_json::from_str(&complete_calls[0].function.arguments).unwrap();
        assert_eq!(expected["content"], content);

        for chunk_size in [1usize, 2, 3, 5, 7, 13] {
            let mut parser = QwenXmlParser::new();
            let mut streamed = String::new();
            let mut delta_count = 0usize;
            for ch in payload.as_bytes().chunks(chunk_size) {
                let s = std::str::from_utf8(ch).unwrap();
                let r = parser.parse_incremental(s, &tools).await.unwrap();
                for item in r.calls {
                    if item.name.is_none() && !item.parameters.is_empty() {
                        delta_count += 1;
                    }
                    streamed.push_str(&item.parameters);
                }
            }
            let actual: Value = serde_json::from_str(&streamed).unwrap_or_else(|e| {
                panic!("invalid JSON at chunk_size={chunk_size}: {e}\nstreamed={streamed}")
            });
            assert_eq!(actual, expected, "mismatch at chunk_size={chunk_size}");
            assert!(
                delta_count > 5,
                "expected multi-delta streaming at chunk_size={chunk_size}, got {delta_count}"
            );
        }
    }

    #[tokio::test]
    async fn test_incremental_streaming_mixed_string_and_non_string_read_file() {
        let tools = vec![Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "read_file".to_string(),
                description: None,
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "offset": {"type": "integer"},
                        "limit": {"type": "integer"},
                        "raw": {"type": "boolean"},
                        "tags": {"type": "array"},
                        "meta": {"type": "object"}
                    }
                }),
                strict: None,
            },
        }];

        let payload = concat!(
            "<tool_call>\n<function=read_file>\n",
            "<parameter=path>\nsrc/very/long/module/path/streaming_parser.rs\n</parameter>\n",
            "<parameter=offset>\n120\n</parameter>\n",
            "<parameter=limit>\n50\n</parameter>\n",
            "<parameter=raw>\ntrue\n</parameter>\n",
            "<parameter=tags>\n[\"rust\", \"xml\"]\n</parameter>\n",
            "<parameter=meta>\n{\"version\": 2}\n</parameter>\n",
            "<parameter=untyped_num>\n42\n</parameter>\n",
            "</function>\n</tool_call>"
        );

        let mut parser = QwenXmlParser::new();
        let mut streamed = String::new();
        let mut path_chunks_before_offset = 0usize;
        for ch in payload.as_bytes().chunks(6) {
            let s = std::str::from_utf8(ch).unwrap();
            let r = parser.parse_incremental(s, &tools).await.unwrap();
            for item in r.calls {
                if item.name.is_none() && !item.parameters.is_empty() {
                    if !streamed.contains("\"offset\"") && !item.parameters.contains("\"offset\"") {
                        path_chunks_before_offset += 1;
                    }
                    streamed.push_str(&item.parameters);
                }
            }
        }
        assert!(
            path_chunks_before_offset >= 5,
            "path string parameter must stream incrementally before offset arrives, got {path_chunks_before_offset}"
        );
        let parsed: Value = serde_json::from_str(&streamed).unwrap();
        assert_eq!(parsed["path"], "src/very/long/module/path/streaming_parser.rs");
        assert_eq!(parsed["offset"], 120);
        assert_eq!(parsed["limit"], 50);
        assert_eq!(parsed["raw"], true);
        assert_eq!(parsed["tags"], serde_json::json!(["rust", "xml"]));
        assert_eq!(parsed["meta"], serde_json::json!({"version": 2}));
        assert_eq!(parsed["untyped_num"], 42);
    }

    #[tokio::test]
    async fn test_incremental_streaming_eof_recovery_and_duplicate_keys() {
        let tools = tool_with_props(serde_json::json!({
            "path": {"type": "string"},
            "offset": {"type": "integer"},
        }));

        // 1. Stream ends right after `</parameter>` without `</function>`: EOF flush closes string + object.
        let mut p1 = QwenXmlParser::new();
        let mut acc1 = String::new();
        let r1 = p1
            .parse_incremental("<tool_call><function=f><parameter=path>\nsrc/a.rs\n</parameter>", &tools)
            .await
            .unwrap();
        for c in r1.calls {
            acc1.push_str(&c.parameters);
        }
        let flush1 = p1.get_unstreamed_tool_args().unwrap();
        for c in flush1 {
            acc1.push_str(&c.parameters);
        }
        let v1: Value = serde_json::from_str(&acc1).unwrap();
        assert_eq!(v1["path"], "src/a.rs");

        // 2. Truncated mid-string (no `</parameter>`): does not fabricate fake closing JSON.
        let mut p2 = QwenXmlParser::new();
        let _ = p2
            .parse_incremental("<tool_call><function=f><parameter=path>\nsrc/partial", &tools)
            .await
            .unwrap();
        assert!(p2.get_unstreamed_tool_args().is_none());

        // 3. Duplicate key does not emit duplicate JSON key, and empty function emits `{}`.
        let mut p3 = QwenXmlParser::new();
        let mut acc3 = String::new();
        let r3 = p3
            .parse_incremental(
                "<tool_call><function=f><parameter=path>first.rs</parameter><parameter=path>dup.rs</parameter></function></tool_call>",
                &tools,
            )
            .await
            .unwrap();
        for c in r3.calls {
            acc3.push_str(&c.parameters);
        }
        assert_eq!(acc3, r#"{"path": "first.rs"}"#);

        let mut p4 = QwenXmlParser::new();
        let mut acc4 = String::new();
        let r4 = p4
            .parse_incremental("<tool_call><function=f></function></tool_call>", &tools)
            .await
            .unwrap();
        for c in r4.calls {
            acc4.push_str(&c.parameters);
        }
        assert_eq!(acc4, "{}");

        // 4. Stray multi-byte UTF-8 text inside `<tool_call>` and before `<parameter=...>`
        // must never panic on char boundaries in either streaming or complete mode.
        let stray_in_fn = "<tool_call>\n<function=f>中文🚀<parameter=path>ok.rs</parameter>\n<parameter=offset>7</parameter>\n</function>\n</tool_call>";
        let (_, complete_calls) = QwenXmlParser::new()
            .parse_complete_with_tools(stray_in_fn, &tools)
            .await
            .unwrap();
        assert_eq!(complete_calls.len(), 1);
        let vc: Value = serde_json::from_str(&complete_calls[0].function.arguments).unwrap();
        assert_eq!(vc["path"], "ok.rs");
        assert_eq!(vc["offset"], 7);

        let stray_in_env_and_fn = "<tool_call>中文🚀<function=f>中文🚀<parameter=path>ok.rs</parameter>\n<parameter=offset>7</parameter>\n</function></tool_call>";
        let mut p5 = QwenXmlParser::new();
        let mut acc5 = String::new();
        for ch in stray_in_env_and_fn.chars().collect::<Vec<_>>().chunks(3) {
            let s: String = ch.iter().collect();
            let r5 = p5.parse_incremental(&s, &tools).await.unwrap();
            for c in r5.calls {
                acc5.push_str(&c.parameters);
            }
        }
        let v5: Value = serde_json::from_str(&acc5).unwrap();
        assert_eq!(v5["path"], "ok.rs");
        assert_eq!(v5["offset"], 7);
    }

    #[tokio::test]
    async fn test_incremental_streaming_early_open_and_scalar_params() {
        let tools = vec![Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "read_file".to_string(),
                description: None,
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                        "raw": {"type": "boolean"}
                    }
                }),
                strict: None,
            },
        }];

        let mut parser = QwenXmlParser::new();
        let mut streamed = String::new();

        // 1. Opening `<function=read_file>` emits `{` immediately before any `<parameter=...>`.
        let r_fn = parser
            .parse_incremental("<tool_call>\n<function=read_file>\n", &tools)
            .await
            .unwrap();
        assert_eq!(r_fn.calls.len(), 2);
        assert_eq!(r_fn.calls[0].name.as_deref(), Some("read_file"));
        assert_eq!(r_fn.calls[0].parameters, "");
        assert_eq!(r_fn.calls[1].name, None);
        assert_eq!(r_fn.calls[1].parameters, "{");
        streamed.push_str(&r_fn.calls[1].parameters);

        // 2. `<parameter=path>a.rs</parameter>\n<param` closes `path` on shortened `<param` prefix!
        let r_path = parser
            .parse_incremental("<parameter=path>\na.rs\n</parameter>\n<param", &tools)
            .await
            .unwrap();
        for c in r_path.calls {
            streamed.push_str(&c.parameters);
        }
        assert_eq!(streamed, r#"{"path": "a.rs""#);

        // 3. `eter=start_line>` emits `, "start_line": ` immediately BEFORE value arrives.
        let r_skey = parser.parse_incremental("eter=start_line>\n", &tools).await.unwrap();
        for c in r_skey.calls {
            streamed.push_str(&c.parameters);
        }
        assert_eq!(streamed, r#"{"path": "a.rs", "start_line": "#);

        // 4. Value + `</parameter>` emits `1` immediately WITHOUT waiting for `<parameter=end_line>`.
        let r_sval = parser.parse_incremental("1\n</parameter>", &tools).await.unwrap();
        for c in r_sval.calls {
            streamed.push_str(&c.parameters);
        }
        assert_eq!(streamed, r#"{"path": "a.rs", "start_line": 1"#);

        // 5. Finish remaining scalars and closing tags.
        let r_rest = parser
            .parse_incremental(
                "\n<parameter=end_line>80</parameter>\n<parameter=raw>true</parameter>\n</function>\n</tool_call>",
                &tools,
            )
            .await
            .unwrap();
        for c in r_rest.calls {
            streamed.push_str(&c.parameters);
        }
        let parsed: Value = serde_json::from_str(&streamed).unwrap();
        assert_eq!(parsed["path"], "a.rs");
        assert_eq!(parsed["start_line"], 1);
        assert_eq!(parsed["end_line"], 80);
        assert_eq!(parsed["raw"], true);

        // 6. EOF recovery after scalar `</parameter>` without `</function>`, and None on truncated scalar.
        let mut p_eof = QwenXmlParser::new();
        let mut eof_acc = String::new();
        let r_eof = p_eof
            .parse_incremental("<tool_call><function=read_file><parameter=start_line>42</parameter>", &tools)
            .await
            .unwrap();
        for c in r_eof.calls {
            eof_acc.push_str(&c.parameters);
        }
        let flush = p_eof.get_unstreamed_tool_args().unwrap();
        for c in flush {
            eof_acc.push_str(&c.parameters);
        }
        let v_eof: Value = serde_json::from_str(&eof_acc).unwrap();
        assert_eq!(v_eof["start_line"], 42);

        let mut p_trunc = QwenXmlParser::new();
        let _ = p_trunc
            .parse_incremental("<tool_call><function=read_file><parameter=start_line>42", &tools)
            .await
            .unwrap();
        assert!(p_trunc.get_unstreamed_tool_args().is_none());
    }

    #[tokio::test]
    async fn test_streaming_scalar_missing_close_tag_and_typo_recovery() {
        let tools = vec![Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "exec_command".to_string(),
                description: None,
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "cmd": {"type": "string"},
                        "yield_time_ms": {"type": "integer"},
                        "workdir": {"type": "string"}
                    }
                }),
                strict: None,
            },
        }];

        let cmd = r#"node /Users/luochuhan/.codex/skills/anysearch/scripts/anysearch_cli.js batch_search --queries '[{"query":"Apple NAX vector unit M5 GPU"},{"query":"Apple M5 GPU architecture NAX acceleration unit"},{"query":"Apple NAX unit"}]' 2>&1 | head -90"#;

        // Cases with `</function>` supported by both streaming and parse_complete_with_tools.
        let complete_cases = vec![
            (
                "missing </parameter> before </function>",
                format!(
                    "<tool_call>\n<function=exec_command>\n<parameter=cmd>\n{cmd}\n</parameter>\n<parameter=yield_time_ms>\n45000\n</function>\n</tool_call>"
                ),
                serde_json::json!(45000),
                None::<&str>,
            ),
            (
                "typo </param> before </function>",
                format!(
                    "<tool_call>\n<function=exec_command>\n<parameter=cmd>\n{cmd}\n</parameter>\n<parameter=yield_time_ms>\n45000\n</param>\n</function>\n</tool_call>"
                ),
                serde_json::json!(45000),
                None,
            ),
            (
                "empty scalar before </function>",
                format!(
                    "<tool_call>\n<function=exec_command>\n<parameter=cmd>\n{cmd}\n</parameter>\n<parameter=yield_time_ms>\n</function>\n</tool_call>"
                ),
                Value::Null,
                None,
            ),
        ];

        for (label, payload, expected_yield, expected_workdir) in &complete_cases {
            let (_, complete_calls) = QwenXmlParser::new()
                .parse_complete_with_tools(payload, &tools)
                .await
                .unwrap();
            assert_eq!(complete_calls.len(), 1, "complete failed for {label}");
            let complete_args: Value =
                serde_json::from_str(&complete_calls[0].function.arguments).unwrap();
            assert_eq!(complete_args["cmd"], *cmd, "{label}");
            assert_eq!(complete_args["yield_time_ms"], *expected_yield, "{label}");

            for chunk_size in [1usize, 3, 7, 13] {
                let mut parser = QwenXmlParser::new();
                let mut streamed = String::new();
                for ch in payload.as_bytes().chunks(chunk_size) {
                    let r = parser
                        .parse_incremental(std::str::from_utf8(ch).unwrap(), &tools)
                        .await
                        .unwrap();
                    for item in r.calls {
                        streamed.push_str(&item.parameters);
                    }
                }
                if let Some(unstreamed) = parser.get_unstreamed_tool_args() {
                    for item in unstreamed {
                        streamed.push_str(&item.parameters);
                    }
                }
                let parsed: Value = serde_json::from_str(&streamed).unwrap_or_else(|e| {
                    panic!("invalid JSON for {label} chunk={chunk_size}: {e}\nstreamed={streamed}")
                });
                assert_eq!(parsed["cmd"], *cmd, "{label} chunk={chunk_size}");
                assert_eq!(
                    parsed["yield_time_ms"], *expected_yield,
                    "{label} chunk={chunk_size}"
                );
                if let Some(wd) = expected_workdir {
                    assert_eq!(parsed["workdir"], *wd, "{label} chunk={chunk_size}");
                }
            }
        }

        // Streaming-specific structural cases: missing </function> before </tool_call> and missing </parameter> before next <parameter=>.
        let streaming_cases = vec![
            (
                "missing </parameter> and </function> before </tool_call>",
                format!(
                    "<tool_call>\n<function=exec_command>\n<parameter=cmd>\n{cmd}\n</parameter>\n<parameter=yield_time_ms>\n45000\n</tool_call>"
                ),
                serde_json::json!(45000),
                None,
            ),
            (
                "missing </parameter> before next <parameter=workdir>",
                format!(
                    "<tool_call>\n<function=exec_command>\n<parameter=cmd>\n{cmd}\n</parameter>\n<parameter=yield_time_ms>\n45000\n<parameter=workdir>\n/tmp\n</parameter>\n</function>\n</tool_call>"
                ),
                serde_json::json!(45000),
                Some("/tmp"),
            ),
        ];

        for (label, payload, expected_yield, expected_workdir) in &streaming_cases {
            for chunk_size in [1usize, 3, 7, 13] {
                let mut parser = QwenXmlParser::new();
                let mut streamed = String::new();
                for ch in payload.as_bytes().chunks(chunk_size) {
                    let r = parser
                        .parse_incremental(std::str::from_utf8(ch).unwrap(), &tools)
                        .await
                        .unwrap();
                    for item in r.calls {
                        streamed.push_str(&item.parameters);
                    }
                }
                if let Some(unstreamed) = parser.get_unstreamed_tool_args() {
                    for item in unstreamed {
                        streamed.push_str(&item.parameters);
                    }
                }
                let parsed: Value = serde_json::from_str(&streamed).unwrap_or_else(|e| {
                    panic!("invalid JSON for {label} chunk={chunk_size}: {e}\nstreamed={streamed}")
                });
                assert_eq!(parsed["cmd"], *cmd, "{label} chunk={chunk_size}");
                assert_eq!(
                    parsed["yield_time_ms"], *expected_yield,
                    "{label} chunk={chunk_size}"
                );
                if let Some(wd) = expected_workdir {
                    assert_eq!(parsed["workdir"], *wd, "{label} chunk={chunk_size}");
                }
            }
        }

        // Typo </param> at EOF without </function> or </tool_call> is recovered by get_unstreamed_tool_args.
        let mut p_typo_eof = QwenXmlParser::new();
        let mut typo_eof_acc = String::new();
        let typo_eof_payload = format!(
            "<tool_call><function=exec_command><parameter=cmd>{cmd}</parameter><parameter=yield_time_ms>45000</param>"
        );
        let r_typo = p_typo_eof
            .parse_incremental(&typo_eof_payload, &tools)
            .await
            .unwrap();
        for c in r_typo.calls {
            typo_eof_acc.push_str(&c.parameters);
        }
        for c in p_typo_eof.get_unstreamed_tool_args().unwrap() {
            typo_eof_acc.push_str(&c.parameters);
        }
        let v_typo: Value = serde_json::from_str(&typo_eof_acc).unwrap();
        assert_eq!(v_typo["cmd"], cmd);
        assert_eq!(v_typo["yield_time_ms"], 45000);
    }
}
