//! Outbound reasoning and multi-dialect tool-call decorators for `miv-gateway`.
//!
//! Included directly from `scheduler.rs` so `lib.rs` does not need edits.

use smg::{
    openai_protocol::common::Tool,
    reasoning_parser::{ParseError, ParserResult as ReasonResult, ReasoningParser},
    tool_parser::{
        errors::{ParserError, ParserResult},
        parsers::{helpers, QwenXmlParser},
        types::{FunctionCall, ToolCallItem},
        PythonicParser, QwenParser, StreamingParseResult, ToolCall, ToolParser,
    },
};
use serde_json::Value;

const THINK_OPEN_TAGS: &[&str] = &[
    "<think>",
    "<mm:think>",
    "<think:opensource>",
    "<|channel>thought\n",
    "<|channel>thought",
    "<seed:think>",
    "<thought>",
    "<|thought|>",
];

const THINK_CLOSE_TAGS: &[&str] = &[
    "</think>",
    "</mm:think>",
    "</think:opensource>",
    "<channel|>",
    "</seed:think>",
    "</thought>",
    "<|end_thought|>",
];

const IMPLICIT_TOOL_OPENERS: &[&str] = &[
    "<tool_call>",
    "<｜DSML｜ calls>",
    "<｜DSML｜tool_calls>",
    "<｜DSML｜function_calls>",
    "<｜tool▁calls▁begin｜>",
    "[TOOL_CALLS]",
    "<|tool_call_start|>",
    "<|tool_call>call:",
    "<function=",
];

const HERMES_START: &str = "<|tool_call_start|>";
const HERMES_END: &str = "<|tool_call_end|>";

fn trailing_any_prefix_len(s: &str, markers: &[&str]) -> usize {
    let mut best = 0;
    for &marker in markers {
        let max_k = marker.len().saturating_sub(1).min(s.len());
        for k in (1..=max_k).rev() {
            if s.is_char_boundary(s.len() - k)
                && marker.is_char_boundary(k)
                && s[s.len() - k..] == marker[..k]
            {
                best = best.max(k);
                break;
            }
        }
    }
    best
}

fn find_earliest_tag<'a>(s: &str, tags: &'a [&'a str]) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for &tag in tags {
        if let Some(pos) = s.find(tag) {
            if best.is_none_or(|(bp, bt)| pos < bp || (pos == bp && tag.len() > bt.len())) {
                best = Some((pos, tag));
            }
        }
    }
    best
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum NakedFnStatus {
    Confirmed,
    NeedMore,
    Rejected,
}

/// Checks whether `s` (starting at `"<function="`) is a genuine Qwen XML naked
/// function call (`<function=NAME>` followed after optional whitespace by
/// `<parameter=` or `</function>`) vs inline prose (`<function=foo> is a tag`).
pub(crate) fn classify_naked_function(s: &str, is_eof: bool) -> NakedFnStatus {
    let Some(after_prefix) = s.strip_prefix("<function=") else {
        return NakedFnStatus::Rejected;
    };
    let Some(gt) = after_prefix.find('>') else {
        if !is_eof
            && after_prefix.len() < 128
            && !after_prefix.is_empty()
            && after_prefix
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':'))
        {
            return NakedFnStatus::NeedMore;
        }
        if !is_eof && after_prefix.is_empty() {
            return NakedFnStatus::NeedMore;
        }
        return NakedFnStatus::Rejected;
    };
    let raw_name = after_prefix[..gt].trim();
    let valid_ident = !raw_name.is_empty()
        && raw_name.len() <= 128
        && raw_name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':'));
    if !valid_ident {
        return NakedFnStatus::Rejected;
    }
    let after_gt = &after_prefix[gt + 1..];
    let trimmed = after_gt.trim_start_matches([' ', '\t', '\r', '\n']);
    if trimmed.starts_with("<parameter=") || trimmed.starts_with("</function>") {
        return NakedFnStatus::Confirmed;
    }
    if !is_eof
        && (trimmed.is_empty()
            || "<parameter=".starts_with(trimmed)
            || "</function>".starts_with(trimmed))
    {
        return NakedFnStatus::NeedMore;
    }
    NakedFnStatus::Rejected
}

#[derive(Clone, Copy)]
enum ImplicitToolMatch {
    Found(usize),
    HoldFrom(usize),
    None,
}

/// Finds the earliest tool-call opener inside an unclosed `<think>` buffer.
fn find_implicit_tool_opener(s: &str, is_eof: bool) -> ImplicitToolMatch {
    let mut best_found: Option<usize> = None;
    let mut best_hold: Option<usize> = None;

    for &opener in IMPLICIT_TOOL_OPENERS {
        let mut search_from = 0;
        while let Some(rel) = s[search_from..].find(opener) {
            let pos = search_from + rel;
            if opener == "<function=" {
                match classify_naked_function(&s[pos..], is_eof) {
                    NakedFnStatus::Confirmed => {
                        best_found = Some(best_found.map_or(pos, |b| b.min(pos)));
                        break;
                    }
                    NakedFnStatus::NeedMore => {
                        best_hold = Some(best_hold.map_or(pos, |b| b.min(pos)));
                        break;
                    }
                    NakedFnStatus::Rejected => {
                        search_from = pos + opener.len();
                        continue;
                    }
                }
            } else {
                best_found = Some(best_found.map_or(pos, |b| b.min(pos)));
                break;
            }
        }
    }

    match (best_found, best_hold) {
        (Some(f), Some(h)) => {
            if f <= h {
                ImplicitToolMatch::Found(f)
            } else {
                ImplicitToolMatch::HoldFrom(h)
            }
        }
        (Some(f), None) => ImplicitToolMatch::Found(f),
        (None, Some(h)) => ImplicitToolMatch::HoldFrom(h),
        (None, None) => ImplicitToolMatch::None,
    }
}

/// Streaming-safe reasoning decorator supporting `<think>`, `<mm:think>`,
/// `<think:opensource>`, `<|channel>thought...<channel|>`, `<|thought|>`,
/// leading-only prose/code protection, stray leading `</think>` absorption,
/// and implicit reasoning close on tool-call openers (`#1392`).
pub(crate) struct MivQwen3ReasoningParser {
    in_reasoning: bool,
    stripped_start: bool,
    closed_reasoning: bool,
    emitted_reasoning: bool,
    seen_non_ws_normal: bool,
    trim_reasoning_lead: bool,
    trim_normal_lead: bool,
    buf: String,
}

impl MivQwen3ReasoningParser {
    pub(crate) fn new() -> Self {
        Self::new_with_initial_state(false)
    }

    pub(crate) fn new_with_initial_state(in_reasoning: bool) -> Self {
        Self {
            in_reasoning,
            stripped_start: false,
            closed_reasoning: false,
            emitted_reasoning: false,
            seen_non_ws_normal: false,
            trim_reasoning_lead: true,
            trim_normal_lead: false,
            buf: String::new(),
        }
    }

    fn all_open_and_close_markers() -> &'static [&'static str] {
        &[
            "<think>",
            "<mm:think>",
            "<think:opensource>",
            "<|channel>thought\n",
            "<|channel>thought",
            "<seed:think>",
            "<thought>",
            "<|thought|>",
            "</think>",
            "</mm:think>",
            "</think:opensource>",
            "<channel|>",
            "</seed:think>",
            "</thought>",
            "<|end_thought|>",
        ]
    }

    fn all_close_and_tool_markers() -> &'static [&'static str] {
        &[
            "</think>",
            "</mm:think>",
            "</think:opensource>",
            "<channel|>",
            "</seed:think>",
            "</thought>",
            "<|end_thought|>",
            "<tool_call>",
            "<｜DSML｜ calls>",
            "<｜DSML｜tool_calls>",
            "<｜DSML｜function_calls>",
            "<｜tool▁calls▁begin｜>",
            "[TOOL_CALLS]",
            "<|tool_call_start|>",
            "<|tool_call>call:",
            "<function=",
        ]
    }
}

impl ReasoningParser for MivQwen3ReasoningParser {
    fn detect_and_parse_reasoning(&mut self, text: &str) -> Result<ReasonResult, ParseError> {
        let mut text = text;
        if self.in_reasoning {
            // Absorb an empty prefill/reconciliation close tag (e.g. `</think>` injected
            // when `prompt_opens_think == false` while `require_reasoning == true`) without
            // locking out a subsequent model-emitted `<think>...</think>` block.
            let trimmed_lead = text.trim_start_matches([' ', '\t', '\r', '\n']);
            if let Some((0, close_tag)) = find_earliest_tag(trimmed_lead, THINK_CLOSE_TAGS) {
                text = trimmed_lead[close_tag.len()..].trim_start_matches(['\r', '\n']);
                self.in_reasoning = false;
                self.stripped_start = false;
            }
        }
        if text.is_empty() {
            return Ok(ReasonResult::normal(String::new()));
        }

        let mut prefix_normal = String::new();
        let body = if self.in_reasoning {
            // Prompt already opened thinking; strip a duplicate leading open tag if echoed.
            let trimmed_lead = text.trim_start_matches([' ', '\t', '\r', '\n']);
            if let Some((0, open_tag)) = find_earliest_tag(trimmed_lead, THINK_OPEN_TAGS) {
                &trimmed_lead[open_tag.len()..]
            } else {
                text
            }
        } else {
            if self.closed_reasoning || self.seen_non_ws_normal {
                return Ok(ReasonResult::normal(text.to_string()));
            }
            // Absorb a stray leading `</think>` before any non-whitespace content.
            if let Some((cpos, ctag)) = find_earliest_tag(text, THINK_CLOSE_TAGS) {
                let open_first = find_earliest_tag(text, THINK_OPEN_TAGS);
                if open_first.is_none_or(|(opos, _)| cpos < opos) && text[..cpos].trim().is_empty() {
                    text = text[cpos + ctag.len()..].trim_start_matches(['\r', '\n']);
                    if text.is_empty() {
                        self.closed_reasoning = true;
                        return Ok(ReasonResult::normal(String::new()));
                    }
                }
            }

            let open_hit = find_earliest_tag(text, THINK_OPEN_TAGS);
            let Some((idx, open_tag)) = open_hit else {
                if !text.trim().is_empty() {
                    self.seen_non_ws_normal = true;
                }
                return Ok(ReasonResult::normal(text.to_string()));
            };

            let before = &text[..idx];
            if !before.trim().is_empty() {
                // Leading-only guard: non-whitespace normal prose/code already appeared
                // outside reasoning, so keep both `before` and `<think>...` as literal normal text!
                self.seen_non_ws_normal = true;
                return Ok(ReasonResult::normal(text.to_string()));
            }
            // Preserve any non-newline horizontal prefix before `<think>`.
            let clean_before = before.trim_matches(['\r', '\n']);
            if !clean_before.is_empty() {
                prefix_normal.push_str(clean_before);
            }
            self.in_reasoning = true;
            self.stripped_start = true;
            &text[idx + open_tag.len()..]
        };

        let close_hit = find_earliest_tag(body, THINK_CLOSE_TAGS);
        let tool_hit = match find_implicit_tool_opener(body, true) {
            ImplicitToolMatch::Found(pos) => Some(pos),
            _ => None,
        };

        // Check if an implicit tool opener appears before any `</think>` (or when `</think>` is absent).
        if let Some(tpos) = tool_hit.filter(|&tp| close_hit.is_none_or(|(cp, _)| tp < cp)) {
            self.in_reasoning = false;
            self.closed_reasoning = true;
            let reasoning = body[..tpos].trim_matches(['\r', '\n']).to_string();
            let mut normal = prefix_normal;
            normal.push_str(&body[tpos..]);
            return Ok(ReasonResult::new(normal, reasoning));
        }

        let Some((end_idx, close_tag)) = close_hit else {
            // `self.in_reasoning` remains `true` so callers can tell `<think>` was unclosed.
            let r = body.trim_matches(['\r', '\n']).to_string();
            return Ok(ReasonResult::new(prefix_normal, r));
        };

        self.in_reasoning = false;
        self.closed_reasoning = true;
        let reasoning = body[..end_idx].trim_matches(['\r', '\n']).to_string();
        let after = body[end_idx + close_tag.len()..].trim_start_matches(['\r', '\n']);
        if !after.trim().is_empty() {
            self.seen_non_ws_normal = true;
        }
        let mut normal = prefix_normal;
        normal.push_str(after);
        Ok(ReasonResult::new(normal, reasoning))
    }

    fn parse_reasoning_streaming_incremental(&mut self, text: &str) -> Result<ReasonResult, ParseError> {
        // Fast path: once reasoning is closed (or non-ws normal prose locked out tags)
        // and no leading newline trim or buffered tail remains, pass chunks straight through.
        if !self.in_reasoning
            && (self.closed_reasoning || self.seen_non_ws_normal)
            && !self.trim_normal_lead
            && self.buf.is_empty()
        {
            return Ok(ReasonResult::normal(text.to_string()));
        }

        // Fast path inside active reasoning: every close tag and implicit tool opener
        // begins with `<` or `[`, so plain tokens without either byte bypass all 13
        // substring searches and trailing-prefix comparisons.
        if self.in_reasoning
            && !self.trim_reasoning_lead
            && self.buf.is_empty()
            && !text.as_bytes().iter().any(|&b| b == b'<' || b == b'[')
        {
            if !text.trim().is_empty() {
                self.emitted_reasoning = true;
            }
            return Ok(ReasonResult::reasoning(text.to_string()));
        }

        self.buf.push_str(text);
        let mut reasoning_out = String::new();
        let mut normal_out = String::new();

        for _ in 0..2 {
            if !self.in_reasoning && !self.closed_reasoning && !self.seen_non_ws_normal && !self.stripped_start {
                if !self.buf.as_bytes().contains(&b'<') {
                    let piece = std::mem::take(&mut self.buf);
                    if !piece.trim().is_empty() {
                        self.seen_non_ws_normal = true;
                    }
                    normal_out.push_str(&piece);
                    return Ok(ReasonResult::new(normal_out, reasoning_out));
                }
                let open_hit = find_earliest_tag(&self.buf, THINK_OPEN_TAGS);
                let close_hit = find_earliest_tag(&self.buf, THINK_CLOSE_TAGS);

                if let Some((cpos, ctag)) = close_hit.filter(|&(cp, _)| open_hit.is_none_or(|(op, _)| cp < op)) {
                    if self.buf[..cpos].trim().is_empty() {
                        // Stray leading `</think>` before any content: absorb without locking out `<think>`.
                        self.buf.drain(..cpos + ctag.len());
                        self.trim_normal_lead = true;
                        continue;
                    } else {
                        // Non-whitespace prose preceded `</think>` without `<think>`: lock out tags.
                        self.seen_non_ws_normal = true;
                    }
                } else if let Some((idx, open_tag)) = open_hit {
                    let before = &self.buf[..idx];
                    if !before.trim().is_empty() {
                        // Non-whitespace normal text preceded `<think>`: treat `<think>` as literal prose/code!
                        self.seen_non_ws_normal = true;
                    } else {
                        let clean_before = before.trim_matches(['\r', '\n']);
                        if !clean_before.is_empty() {
                            normal_out.push_str(clean_before);
                        }
                        self.buf.drain(..idx + open_tag.len());
                        self.in_reasoning = true;
                        self.stripped_start = true;
                        self.trim_reasoning_lead = true;
                    }
                } else {
                    let hold = trailing_any_prefix_len(&self.buf, Self::all_open_and_close_markers());
                    let emit = self.buf.len() - hold;
                    if emit > 0 {
                        let piece = &self.buf[..emit];
                        if !piece.trim().is_empty() {
                            self.seen_non_ws_normal = true;
                        }
                        normal_out.push_str(piece);
                        self.buf.drain(..emit);
                    }
                    return Ok(ReasonResult::new(normal_out, reasoning_out));
                }
            }

            if self.in_reasoning {
                // If prompt prefilled `<think>` and model echoed an open tag at byte 0, strip it.
                if self.trim_reasoning_lead {
                    if let Some((0, open_tag)) = find_earliest_tag(&self.buf, THINK_OPEN_TAGS) {
                        self.buf.drain(..open_tag.len());
                    } else if THINK_OPEN_TAGS.iter().any(|t| t.starts_with(&self.buf) && !self.buf.is_empty()) {
                        return Ok(ReasonResult::new(normal_out, reasoning_out));
                    }
                    let trimmed = self.buf.trim_start_matches(['\r', '\n']).len();
                    let drop_n = self.buf.len() - trimmed;
                    if drop_n > 0 {
                        self.buf.drain(..drop_n);
                    }
                    if !self.buf.is_empty()
                        && find_earliest_tag(&self.buf, THINK_CLOSE_TAGS).is_none_or(|(cp, _)| cp > 0)
                        && !THINK_CLOSE_TAGS.iter().any(|t| t.starts_with(&self.buf))
                    {
                        self.trim_reasoning_lead = false;
                    }
                }

                if !self.buf.as_bytes().iter().any(|&b| b == b'<' || b == b'[') {
                    let piece = std::mem::take(&mut self.buf);
                    if !piece.is_empty() {
                        if !piece.trim().is_empty() {
                            self.emitted_reasoning = true;
                        }
                        reasoning_out.push_str(&piece);
                    }
                    return Ok(ReasonResult::new(normal_out, reasoning_out));
                }

                let close_hit = find_earliest_tag(&self.buf, THINK_CLOSE_TAGS);
                let tool_match = find_implicit_tool_opener(&self.buf, false);

                let implicit_pos = match tool_match {
                    ImplicitToolMatch::Found(tp) if close_hit.is_none_or(|(cp, _)| tp < cp) => Some(tp),
                    _ => None,
                };

                if let Some(tpos) = implicit_pos {
                    let r_piece = self.buf[..tpos].trim_end_matches(['\r', '\n']);
                    if !r_piece.is_empty() {
                        self.emitted_reasoning = true;
                        reasoning_out.push_str(r_piece);
                    }
                    self.buf.drain(..tpos);
                    self.in_reasoning = false;
                    self.closed_reasoning = true;
                    self.trim_normal_lead = false;
                    break;
                } else if let Some((end_idx, close_tag)) = close_hit {
                    let raw_before = &self.buf[..end_idx];
                    let r_piece = raw_before.trim_end_matches(['\r', '\n']);
                    let after_has_content = !self.buf[end_idx + close_tag.len()..]
                        .trim_start_matches(['\r', '\n'])
                        .is_empty();
                    let was_empty = !self.emitted_reasoning && r_piece.trim().is_empty();
                    if !r_piece.is_empty() {
                        self.emitted_reasoning = true;
                        reasoning_out.push_str(r_piece);
                    } else if self.emitted_reasoning && !raw_before.is_empty() && !after_has_content {
                        reasoning_out.push_str(raw_before);
                    }
                    self.buf.drain(..end_idx + close_tag.len());
                    self.in_reasoning = false;
                    self.trim_normal_lead = true;
                    if was_empty {
                        // Synthetic/empty prefill close (`</think>`): allow a real `<think>` right after!
                        self.stripped_start = false;
                        continue;
                    }
                    self.closed_reasoning = true;
                    break;
                } else {
                    let tail_hold = trailing_any_prefix_len(&self.buf, Self::all_close_and_tool_markers());
                    let mut emit = self.buf.len() - tail_hold;
                    if let ImplicitToolMatch::HoldFrom(hpos) = tool_match {
                        emit = emit.min(hpos);
                    }
                    if emit > 0 {
                        if !self.buf[..emit].trim().is_empty() {
                            self.emitted_reasoning = true;
                        }
                        reasoning_out.push_str(&self.buf[..emit]);
                        self.buf.drain(..emit);
                    }
                    return Ok(ReasonResult::new(normal_out, reasoning_out));
                }
            }
            break;
        }

        if !self.in_reasoning {
            if self.trim_normal_lead {
                let trimmed = self.buf.trim_start_matches(['\r', '\n']).len();
                let drop_n = self.buf.len() - trimmed;
                if drop_n > 0 {
                    self.buf.drain(..drop_n);
                }
                if !self.buf.is_empty() {
                    self.trim_normal_lead = false;
                }
            }
            if !self.buf.is_empty() {
                if !self.buf.trim().is_empty() {
                    self.seen_non_ws_normal = true;
                }
                normal_out.push_str(&self.buf);
                self.buf.clear();
            }
        }

        Ok(ReasonResult::new(normal_out, reasoning_out))
    }

    fn flush(&mut self) -> Result<ReasonResult, ParseError> {
        let rest = std::mem::take(&mut self.buf);
        if self.in_reasoning {
            if let ImplicitToolMatch::Found(tpos) = find_implicit_tool_opener(&rest, true) {
                self.in_reasoning = false;
                self.closed_reasoning = true;
                let r = rest[..tpos].trim_end_matches(['\r', '\n']).to_string();
                let n = rest[tpos..].to_string();
                return Ok(ReasonResult::new(n, r));
            }
            Ok(ReasonResult::reasoning(rest.trim_end_matches(['\r', '\n']).to_string()))
        } else {
            let s = if self.trim_normal_lead {
                rest.trim_start_matches(['\r', '\n']).to_string()
            } else {
                rest
            };
            Ok(ReasonResult::normal(s))
        }
    }

    fn reset(&mut self) {
        *self = Self::new();
    }

    fn model_type(&self) -> &str {
        "miv_qwen3"
    }

    fn is_in_reasoning(&self) -> bool {
        self.in_reasoning
    }

    fn mark_reasoning_started(&mut self) {
        self.in_reasoning = true;
        self.stripped_start = true;
        self.trim_reasoning_lead = true;
    }

    fn mark_think_start_stripped(&mut self) {
        self.stripped_start = true;
    }
}

/// Finds `HERMES_END` (`<|tool_call_end|>`) outside string literals so literal
/// `<|tool_call_end|>` inside tool arguments does not truncate the call.
fn find_hermes_end_outside_strings(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let end_bytes = HERMES_END.as_bytes();
    let mut in_quote: Option<u8> = None;
    let mut escaped = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = in_quote {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == q {
                in_quote = None;
            }
            i += 1;
            continue;
        }
        if b == b'"' || b == b'\'' {
            in_quote = Some(b);
            i += 1;
            continue;
        }
        if bytes[i..].starts_with(end_bytes) {
            return Some(i);
        }
        i += 1;
    }
    None
}

async fn parse_hermes_payload(payload: &str, tools: &[Tool]) -> ParserResult<Vec<ToolCall>> {
    let trimmed = payload.trim();
    if trimmed.is_empty() {
        return Ok(vec![]);
    }
    // 1. Try JSON object or array (`{"name": ..., "arguments": ...}` or `[{...}]`).
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        let items: Vec<Value> = match val {
            Value::Array(arr) => arr,
            obj @ Value::Object(_) => vec![obj],
            _ => vec![],
        };
        let mut out = Vec::new();
        for item in items {
            let norm = helpers::normalize_tool_call_fields(item);
            let Some(raw_name) = norm.get("name").and_then(Value::as_str) else {
                continue;
            };
            let name = helpers::resolve_declared_tool_name(tools, raw_name)
                .unwrap_or_else(|| raw_name.to_string());
            let args_val = norm
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
            let args_obj = match args_val {
                Value::String(s) => serde_json::from_str::<Value>(&s)
                    .ok()
                    .filter(Value::is_object)
                    .unwrap_or(Value::String(s)),
                other => other,
            };
            let arguments = serde_json::to_string(&args_obj)
                .map_err(|e| ParserError::ParsingFailed(e.to_string()))?;
            out.push(ToolCall {
                function: FunctionCall { name, arguments },
            });
        }
        if !out.is_empty() {
            return Ok(out);
        }
    }

    // 2. Pythonic `[func(k=v, ...)]` or `func(k=v, ...)`.
    let bracketed = if trimmed.starts_with('[') && trimmed.ends_with(']') {
        trimmed.to_string()
    } else {
        format!("[{trimmed}]")
    };
    let (_, mut py_calls) = PythonicParser::new().parse_complete(&bracketed).await?;
    for call in &mut py_calls {
        if let Some(resolved) = helpers::resolve_declared_tool_name(tools, &call.function.name) {
            call.function.name = resolved;
        }
    }
    Ok(py_calls)
}

#[derive(Default)]
struct HermesStreamParser {
    buffer: String,
    in_call: bool,
    next_tool_index: usize,
}

impl HermesStreamParser {
    async fn parse_complete(&self, text: &str, tools: &[Tool]) -> ParserResult<(String, Vec<ToolCall>)> {
        let Some(first_idx) = text.find(HERMES_START) else {
            return Ok((text.to_string(), vec![]));
        };
        let normal_text = text[..first_idx].to_string();
        let mut calls = Vec::new();
        let mut cursor = first_idx;
        while let Some(rel_start) = text[cursor..].find(HERMES_START) {
            let body_start = cursor + rel_start + HERMES_START.len();
            let Some(rel_end) = find_hermes_end_outside_strings(&text[body_start..]) else {
                break;
            };
            let payload = &text[body_start..body_start + rel_end];
            if let Ok(parsed) = parse_hermes_payload(payload, tools).await {
                calls.extend(parsed);
            }
            cursor = body_start + rel_end + HERMES_END.len();
        }
        if calls.is_empty() {
            return Ok((text.to_string(), vec![]));
        }
        Ok((normal_text, calls))
    }

    async fn parse_incremental(
        &mut self,
        chunk: &str,
        tools: &[Tool],
    ) -> ParserResult<StreamingParseResult> {
        self.buffer.push_str(chunk);
        let mut normal_text = String::new();
        let mut items = Vec::new();

        loop {
            if !self.in_call {
                if let Some(pos) = self.buffer.find(HERMES_START) {
                    normal_text.push_str(&self.buffer[..pos]);
                    self.buffer.drain(..pos + HERMES_START.len());
                    self.in_call = true;
                } else {
                    let hold = trailing_any_prefix_len(&self.buffer, &[HERMES_START]);
                    let emit = self.buffer.len() - hold;
                    if emit > 0 && self.next_tool_index == 0 {
                        normal_text.push_str(&self.buffer[..emit]);
                    }
                    self.buffer.drain(..emit);
                    break;
                }
            }

            if self.in_call {
                let Some(end_pos) = find_hermes_end_outside_strings(&self.buffer) else {
                    break;
                };
                let payload = self.buffer[..end_pos].to_string();
                self.buffer.drain(..end_pos + HERMES_END.len());
                self.in_call = false;
                if let Ok(parsed) = parse_hermes_payload(&payload, tools).await {
                    for tc in parsed {
                        let idx = self.next_tool_index;
                        self.next_tool_index += 1;
                        items.push(ToolCallItem {
                            tool_index: idx,
                            name: Some(tc.function.name),
                            parameters: String::new(),
                        });
                        items.push(ToolCallItem {
                            tool_index: idx,
                            name: None,
                            parameters: tc.function.arguments,
                        });
                    }
                }
            }
        }

        Ok(StreamingParseResult {
            normal_text,
            calls: items,
        })
    }

    fn take_unstreamed_normal_text(&mut self) -> String {
        let rem = std::mem::take(&mut self.buffer);
        if self.next_tool_index == 0 && !self.in_call {
            rem
        } else {
            String::new()
        }
    }

    fn reset(&mut self) {
        self.buffer.clear();
        self.in_call = false;
        self.next_tool_index = 0;
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum QwenToolDialect {
    Undecided,
    Xml,
    Json,
    Hermes,
}

/// Multi-dialect Qwen + Hermes tool-call parser supporting:
/// - Qwen3-Coder / Qwen3.5+ XML (`<tool_call>\n<function=...>`, multi-function, and naked `<function=...>`)
/// - Qwen2.5 / Qwen3 JSON (`<tool_call>{"name": ...}</tool_call>`)
/// - Hermes (`<|tool_call_start|>[fn(k=v)]<|tool_call_end|>` and `<|tool_call_start|>{...}<|tool_call_end|>`)
pub(crate) struct MivQwenToolParser {
    xml: QwenXmlParser,
    json: QwenParser,
    hermes: HermesStreamParser,
    dialect: QwenToolDialect,
    pending: String,
}

impl MivQwenToolParser {
    pub(crate) fn new() -> Self {
        Self {
            xml: QwenXmlParser::new(),
            json: QwenParser::new(),
            hermes: HermesStreamParser::default(),
            dialect: QwenToolDialect::Undecided,
            pending: String::new(),
        }
    }

    fn find_first_naked_function(s: &str) -> (Option<usize>, Option<usize>) {
        let mut search = 0;
        while let Some(rel) = s[search..].find("<function=") {
            let pos = search + rel;
            match classify_naked_function(&s[pos..], false) {
                NakedFnStatus::Confirmed => return (Some(pos), None),
                NakedFnStatus::NeedMore => return (None, Some(pos)),
                NakedFnStatus::Rejected => {
                    search = pos + "<function=".len();
                }
            }
        }
        (None, None)
    }
}

#[tonic::async_trait]
impl ToolParser for MivQwenToolParser {
    async fn parse_complete(&self, output: &str) -> ParserResult<(String, Vec<ToolCall>)> {
        self.parse_complete_with_tools(output, &[]).await
    }

    async fn parse_complete_with_tools(
        &self,
        output: &str,
        tools: &[Tool],
    ) -> ParserResult<(String, Vec<ToolCall>)> {
        if output.contains(HERMES_START) {
            self.hermes.parse_complete(output, tools).await
        } else if output.contains("<function=") {
            self.xml.parse_complete_with_tools(output, tools).await
        } else {
            self.json.parse_complete_with_tools(output, tools).await
        }
    }

    async fn parse_incremental(
        &mut self,
        chunk: &str,
        tools: &[Tool],
    ) -> ParserResult<StreamingParseResult> {
        match self.dialect {
            QwenToolDialect::Xml => return self.xml.parse_incremental(chunk, tools).await,
            QwenToolDialect::Json => return self.json.parse_incremental(chunk, tools).await,
            QwenToolDialect::Hermes => return self.hermes.parse_incremental(chunk, tools).await,
            QwenToolDialect::Undecided => {}
        }

        // Fast path: all Qwen/Hermes tool markers start with `<`, so chunks
        // without `<` pass directly as normal text with zero marker scans.
        if self.pending.is_empty() && !chunk.as_bytes().contains(&b'<') {
            return Ok(StreamingParseResult {
                normal_text: chunk.to_string(),
                calls: vec![],
            });
        }

        self.pending.push_str(chunk);
        if !self.pending.as_bytes().contains(&b'<') {
            let normal = std::mem::take(&mut self.pending);
            return Ok(StreamingParseResult { normal_text: normal, calls: vec![] });
        }
        let hermes_pos = self.pending.find(HERMES_START);
        let tc_pos = self.pending.find("<tool_call>");
        let (fn_confirmed, fn_hold) = Self::find_first_naked_function(&self.pending);

        // Determine the earliest confirmed marker.
        let earliest = [
            hermes_pos.map(|p| (p, 0u8)),
            tc_pos.map(|p| (p, 1u8)),
            fn_confirmed.map(|p| (p, 2u8)),
        ]
        .into_iter()
        .flatten()
        .min_by_key(|&(p, _)| p);

        if let Some((pos, kind)) = earliest {
            // If an undecided `<function=` candidate precedes `pos`, wait for more bytes first.
            if fn_hold.is_some_and(|hp| hp < pos) {
                let hp = fn_hold.unwrap();
                let normal = self.pending[..hp].to_string();
                self.pending.drain(..hp);
                return Ok(StreamingParseResult { normal_text: normal, calls: vec![] });
            }

            match kind {
                0 => {
                    self.dialect = QwenToolDialect::Hermes;
                    let buf = std::mem::take(&mut self.pending);
                    return self.hermes.parse_incremental(&buf, tools).await;
                }
                1 => {
                    let after = self.pending[pos + "<tool_call>".len()..].trim_start();
                    if after.is_empty() {
                        let normal = self.pending[..pos].to_string();
                        self.pending.drain(..pos);
                        return Ok(StreamingParseResult { normal_text: normal, calls: vec![] });
                    }
                    self.dialect = if after.starts_with('<') {
                        QwenToolDialect::Xml
                    } else {
                        QwenToolDialect::Json
                    };
                    let buf = std::mem::take(&mut self.pending);
                    return match self.dialect {
                        QwenToolDialect::Xml => self.xml.parse_incremental(&buf, tools).await,
                        QwenToolDialect::Json => self.json.parse_incremental(&buf, tools).await,
                        _ => unreachable!(),
                    };
                }
                2 => {
                    self.dialect = QwenToolDialect::Xml;
                    let buf = std::mem::take(&mut self.pending);
                    return self.xml.parse_incremental(&buf, tools).await;
                }
                _ => unreachable!(),
            }
        }

        if let Some(hp) = fn_hold {
            let normal = self.pending[..hp].to_string();
            self.pending.drain(..hp);
            return Ok(StreamingParseResult { normal_text: normal, calls: vec![] });
        }

        let hold = trailing_any_prefix_len(&self.pending, &["<tool_call>", "<function=", HERMES_START]);
        let emit_len = self.pending.len() - hold;
        let normal = self.pending[..emit_len].to_string();
        self.pending.drain(..emit_len);
        Ok(StreamingParseResult { normal_text: normal, calls: vec![] })
    }

    fn has_tool_markers(&self, text: &str) -> bool {
        text.contains(HERMES_START)
            || self.xml.has_tool_markers(text)
            || self.json.has_tool_markers(text)
    }

    fn get_unstreamed_tool_args(&self) -> Option<Vec<ToolCallItem>> {
        match self.dialect {
            QwenToolDialect::Xml => self.xml.get_unstreamed_tool_args(),
            QwenToolDialect::Json => self.json.get_unstreamed_tool_args(),
            QwenToolDialect::Hermes | QwenToolDialect::Undecided => None,
        }
    }

    fn take_unstreamed_normal_text(&mut self) -> String {
        let mut out = std::mem::take(&mut self.pending);
        match self.dialect {
            QwenToolDialect::Xml => out.push_str(&self.xml.take_unstreamed_normal_text()),
            QwenToolDialect::Json => out.push_str(&self.json.take_unstreamed_normal_text()),
            QwenToolDialect::Hermes => out.push_str(&self.hermes.take_unstreamed_normal_text()),
            QwenToolDialect::Undecided => {}
        }
        out
    }

    fn reset(&mut self) {
        self.xml.reset();
        self.json.reset();
        self.hermes.reset();
        self.dialect = QwenToolDialect::Undecided;
        self.pending.clear();
    }
}
