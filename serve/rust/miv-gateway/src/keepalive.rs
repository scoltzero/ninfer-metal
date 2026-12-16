//! Protocol-aware SSE keepalives, SSE identity/model/sequence normalization,
//! and non-streaming JSON leading-whitespace keepalives.

use std::{
    borrow::Cow,
    collections::VecDeque,
    future::Future,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Weak,
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use axum::{
    body::{to_bytes, Body},
    http::{header, HeaderValue, StatusCode},
    response::Response,
};
use bytes::Bytes;
use futures_util::{stream, StreamExt as _};
use serde::{
    de::{self, Deserializer, IgnoredAny, SeqAccess, Visitor},
    Deserialize,
};
use serde_json::{json, Value};

use crate::{
    ffi::StructuredError,
    inference::{
        InFlightResponse, ReqCtx, CHAT_PATH, COMPLETIONS_PATH, MAX_INFERENCE_BODY_BYTES,
        MESSAGES_PATH, RESPONSES_PATH,
    },
    server::GatewayAppState,
};

pub const SSE_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(10);
pub const SSE_INITIAL_PEEK_GRACE: Duration = Duration::from_millis(50);
pub const JSON_KEEPALIVE_GRACE: Duration = Duration::from_secs(2);

pub const KEEPALIVE_COMMENT: &[u8] = b": keep-alive\n\n";
pub const KEEPALIVE_ANTHROPIC_PING: &[u8] = b"event: ping\ndata: {\"type\":\"ping\"}\n\n";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeepaliveMode {
    Chunk,
    Comment,
    Off,
}

impl KeepaliveMode {
    pub fn from_config(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "false" | "0" => Self::Off,
            "comment" => Self::Comment,
            _ => Self::Chunk,
        }
    }
}

fn next_keepalive_seq() -> u64 {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    SEQ.fetch_add(1, Ordering::Relaxed)
}

pub fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

pub fn mint_keepalive_id(path: &str) -> Option<String> {
    if path == CHAT_PATH {
        Some(format!("chatcmpl-miv-{:016x}", next_keepalive_seq()))
    } else if path == COMPLETIONS_PATH {
        Some(format!("cmpl-miv-{:016x}", next_keepalive_seq()))
    } else {
        None
    }
}

pub fn make_pre_wake_keepalive_frame(
    mode: KeepaliveMode,
    path: &str,
    pre_minted_id: Option<&str>,
    created_ts: u64,
    display_model: &str,
    include_role: bool,
) -> Option<Bytes> {
    match mode {
        KeepaliveMode::Off => None,
        KeepaliveMode::Comment => Some(Bytes::from_static(KEEPALIVE_COMMENT)),
        KeepaliveMode::Chunk => {
            if path == CHAT_PATH {
                let id = pre_minted_id.unwrap_or("chatcmpl-miv");
                Some(format_chat_keepalive_chunk(
                    id,
                    created_ts,
                    display_model,
                    include_role,
                ))
            } else if path == COMPLETIONS_PATH {
                let id = pre_minted_id.unwrap_or("cmpl-miv");
                Some(format_completion_keepalive_chunk(id, created_ts, display_model))
            } else if path.starts_with(MESSAGES_PATH) {
                Some(Bytes::from_static(KEEPALIVE_ANTHROPIC_PING))
            } else {
                Some(Bytes::from_static(KEEPALIVE_COMMENT))
            }
        }
    }
}

pub fn format_chat_keepalive_chunk(
    id: &str,
    created: u64,
    model: &str,
    include_role: bool,
) -> Bytes {
    let delta = if include_role {
        json!({"role": "assistant", "content": ""})
    } else {
        json!({"content": ""})
    };
    let payload = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": Value::Null,
        }],
    });
    Bytes::from(format!("data: {payload}\n\n"))
}

pub fn format_completion_keepalive_chunk(id: &str, created: u64, model: &str) -> Bytes {
    let payload = json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "text": "",
            "logprobs": Value::Null,
            "finish_reason": Value::Null,
        }],
    });
    Bytes::from(format!("data: {payload}\n\n"))
}

pub fn format_responses_in_progress_chunk(response: &Value, sequence_number: u64) -> Bytes {
    let payload = json!({
        "type": "response.in_progress",
        "sequence_number": sequence_number,
        "response": response,
    });
    Bytes::from(format!("event: response.in_progress\ndata: {payload}\n\n"))
}

/// Rewrites `"model"` across OpenAI Chat/Completions, Anthropic `message_start`,
/// and OpenAI Responses JSON payloads.
pub fn rewrite_model_in_json(val: &mut Value, echo_model: &str) -> bool {
    let mut changed = false;
    if let Some(obj) = val.as_object_mut() {
        if obj.get("model").is_some_and(Value::is_string) {
            obj.insert("model".into(), Value::String(echo_model.to_string()));
            changed = true;
        }
        if let Some(msg) = obj.get_mut("message").and_then(Value::as_object_mut) {
            if msg.get("model").is_some_and(Value::is_string) {
                msg.insert("model".into(), Value::String(echo_model.to_string()));
                changed = true;
            }
        }
        if let Some(resp) = obj.get_mut("response").and_then(Value::as_object_mut) {
            if resp.get("model").is_some_and(Value::is_string) {
                resp.insert("model".into(), Value::String(echo_model.to_string()));
                changed = true;
            }
        }
    }
    changed
}

/// Given `bytes` starting at the opening `"` of a JSON string literal,
/// returns the index immediately past the closing `"`, or `None` if malformed.
#[inline]
fn skip_json_string(bytes: &[u8], open_quote: usize) -> Option<usize> {
    if bytes.get(open_quote) != Some(&b'"') {
        return None;
    }
    let mut i = open_quote + 1;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => return Some(i + 1),
            b'\\' => i += 2,
            _ => i += 1,
        }
    }
    None
}

/// Zero-DOM fast path for rewriting standard compact OpenAI SSE `data:` JSON lines
/// (`chat.completion.chunk` / `text_completion`) produced by SMG without parsing
/// into `serde_json::Value` (`IndexMap`) or re-serializing the token body.
///
/// Only touches top-level header fields strictly before `"choices":[` (`id`, `model`)
/// and a leading `"role":"...",` inside `choices[0].delta` when another field follows
/// in `delta` (guaranteeing `delta` stays non-empty). Returns `false` on pure-role
/// frames, non-compact whitespace, or any unexpected structure so the caller falls
/// back to the full `serde_json::Value` path.
fn try_fast_rewrite_openai_data_line(
    payload: &str,
    pre_minted_id_json: Option<&str>,
    strip_duplicate_chat_role: bool,
    echo_model_json: Option<&str>,
    out: &mut String,
) -> bool {
    let bytes = payload.as_bytes();
    if !payload.starts_with("{\"id\":\"") {
        return false;
    }
    let Some(id_end) = skip_json_string(bytes, 6) else {
        return false;
    };

    let mut pos = id_end;
    let mut model_span: Option<(usize, usize)> = None;
    let mut is_openai_chunk = false;
    let choices_pos: usize;

    loop {
        let rem = &payload[pos..];
        if rem.starts_with(",\"choices\":[") {
            choices_pos = pos + ",\"choices\":[".len();
            break;
        }
        if rem.starts_with(",\"object\":\"") {
            let val_start = pos + ",\"object\":".len();
            let Some(val_end) = skip_json_string(bytes, val_start) else {
                return false;
            };
            let obj = &payload[val_start..val_end];
            if obj == "\"chat.completion.chunk\"" || obj == "\"text_completion\"" {
                is_openai_chunk = true;
            }
            pos = val_end;
        } else if rem.starts_with(",\"created\":") {
            let mut d = pos + ",\"created\":".len();
            let start_d = d;
            while d < bytes.len() && bytes[d].is_ascii_digit() {
                d += 1;
            }
            if d == start_d {
                return false;
            }
            pos = d;
        } else if rem.starts_with(",\"model\":\"") {
            let val_start = pos + ",\"model\":".len();
            let Some(val_end) = skip_json_string(bytes, val_start) else {
                return false;
            };
            model_span = Some((val_start, val_end));
            pos = val_end;
        } else if rem.starts_with(",\"system_fingerprint\":") {
            let val_start = pos + ",\"system_fingerprint\":".len();
            if bytes.get(val_start) == Some(&b'"') {
                let Some(val_end) = skip_json_string(bytes, val_start) else {
                    return false;
                };
                pos = val_end;
            } else if payload[val_start..].starts_with("null") {
                pos = val_start + 4;
            } else {
                return false;
            }
        } else {
            return false;
        }
    }

    if !is_openai_chunk || (echo_model_json.is_some() && model_span.is_none()) {
        return false;
    }

    let role_remove_span = if strip_duplicate_chat_role {
        let after_choices = &payload[choices_pos..];
        if after_choices.starts_with(']') {
            None
        } else if let Some(after_delta_open) = after_choices.strip_prefix("{\"index\":0,\"delta\":{") {
            let delta_inner = choices_pos + "{\"index\":0,\"delta\":{".len();
            if after_delta_open.starts_with("\"role\":\"") {
                let role_val_start = delta_inner + "\"role\":".len();
                let Some(role_val_end) = skip_json_string(bytes, role_val_start) else {
                    return false;
                };
                // Only splice inline when another key immediately follows `"role":"..."`
                // so `delta` is guaranteed non-empty; pure role-only frames fall back to
                // the Value path for full `pure_role_noop` block dropping.
                if bytes.get(role_val_end) == Some(&b',') {
                    Some((delta_inner, role_val_end + 1))
                } else {
                    return false;
                }
            } else if after_delta_open.starts_with("\"content\":")
                || after_delta_open.starts_with("\"reasoning_content\":")
                || after_delta_open.starts_with("\"tool_calls\":")
                || after_delta_open.starts_with('}')
            {
                None
            } else {
                return false;
            }
        } else {
            return false;
        }
    } else {
        None
    };

    out.push_str("data: ");
    let mut cursor = 0;
    if let Some(new_id) = pre_minted_id_json {
        out.push_str(&payload[cursor..6]);
        out.push_str(new_id);
        cursor = id_end;
    }
    if let (Some(new_model), Some((ms, me))) = (echo_model_json, model_span) {
        out.push_str(&payload[cursor..ms]);
        out.push_str(new_model);
        cursor = me;
    }
    if let Some((rs, re)) = role_remove_span {
        out.push_str(&payload[cursor..rs]);
        cursor = re;
    }
    out.push_str(&payload[cursor..]);
    true
}

/// Rewrites SSE `data:` JSON frames for pre-minted stream IDs, duplicate
/// `"role": "assistant"` removal after initial keepalive, echoed `model`,
/// and `/v1/responses` `sequence_number` offsets.
/// Returns `None` when no rewrite is active (caller reuses original `Bytes`).
#[cfg_attr(not(test), allow(dead_code))]
pub fn rewrite_sse_chunk(
    chunk: &[u8],
    pre_minted_id: Option<&str>,
    strip_duplicate_chat_role: bool,
    echo_model: Option<&str>,
    responses_seq_offset: u64,
) -> Option<Bytes> {
    if pre_minted_id.is_none() && echo_model.is_none() && responses_seq_offset == 0 {
        return None;
    }
    let pre_minted_id_json = pre_minted_id.and_then(|s| serde_json::to_string(s).ok());
    let echo_model_json = echo_model.and_then(|s| serde_json::to_string(s).ok());
    rewrite_sse_chunk_prequoted(
        chunk,
        pre_minted_id,
        pre_minted_id_json.as_deref(),
        strip_duplicate_chat_role,
        echo_model,
        echo_model_json.as_deref(),
        responses_seq_offset,
    )
}

fn rewrite_sse_chunk_prequoted(
    chunk: &[u8],
    pre_minted_id: Option<&str>,
    pre_minted_id_json: Option<&str>,
    strip_duplicate_chat_role: bool,
    echo_model: Option<&str>,
    echo_model_json: Option<&str>,
    responses_seq_offset: u64,
) -> Option<Bytes> {
    if pre_minted_id.is_none() && echo_model.is_none() && responses_seq_offset == 0 {
        return None;
    }
    let Ok(text) = std::str::from_utf8(chunk) else {
        return None;
    };
    // Zero-copy bypass for echo-model-only streams (e.g. Anthropic `/v1/messages`
    // `content_block_delta` frames when aliasing `claude-*`): frames without
    // `"model"` cannot be modified by `rewrite_model_in_json`.
    if pre_minted_id.is_none()
        && !strip_duplicate_chat_role
        && responses_seq_offset == 0
        && !text.contains("\"model\"")
    {
        return None;
    }

    let normalized: Cow<'_, str> = if text.as_bytes().contains(&b'\r') {
        Cow::Owned(text.replace("\r\n", "\n"))
    } else {
        Cow::Borrowed(text)
    };
    let mut out = String::with_capacity(text.len() + 32);
    let mut block_buf = String::new();
    for block in normalized.split("\n\n") {
        let trimmed = block.trim_matches('\n');
        if trimmed.is_empty() {
            continue;
        }
        block_buf.clear();
        let mut drop_block = false;
        let mut first_line = true;
        for line in trimmed.lines() {
            let push_sep = |buf: &mut String, first: &mut bool| {
                if !*first {
                    buf.push('\n');
                }
                *first = false;
            };
            let Some(raw_data) = line.strip_prefix("data:") else {
                push_sep(&mut block_buf, &mut first_line);
                block_buf.push_str(line);
                continue;
            };
            let payload_str = raw_data.trim();
            if payload_str == "[DONE]" || !payload_str.starts_with('{') {
                push_sep(&mut block_buf, &mut first_line);
                block_buf.push_str(line);
                continue;
            }
            if responses_seq_offset == 0 {
                let save_len = block_buf.len();
                let save_first = first_line;
                push_sep(&mut block_buf, &mut first_line);
                if try_fast_rewrite_openai_data_line(
                    payload_str,
                    pre_minted_id_json,
                    strip_duplicate_chat_role,
                    echo_model_json,
                    &mut block_buf,
                ) {
                    continue;
                }
                block_buf.truncate(save_len);
                first_line = save_first;
            }
            let Ok(mut val) = serde_json::from_str::<Value>(payload_str) else {
                push_sep(&mut block_buf, &mut first_line);
                block_buf.push_str(line);
                continue;
            };
            if let Some(id) = pre_minted_id {
                if val.get("id").is_some_and(Value::is_string) {
                    val["id"] = Value::String(id.to_string());
                }
            }
            if strip_duplicate_chat_role {
                let mut pure_role_noop = false;
                let usage_null = val.get("usage").is_none_or(Value::is_null);
                if let Some(choice0) = val
                    .get_mut("choices")
                    .and_then(Value::as_array_mut)
                    .and_then(|c| c.first_mut())
                {
                    let finish_null = choice0.get("finish_reason").is_none_or(Value::is_null);
                    if let Some(delta) = choice0.get_mut("delta").and_then(Value::as_object_mut) {
                        if delta.remove("role").is_some()
                            && delta.is_empty()
                            && finish_null
                            && usage_null
                        {
                            pure_role_noop = true;
                        }
                    }
                }
                if pure_role_noop {
                    drop_block = true;
                    break;
                }
            }
            if let Some(em) = echo_model {
                rewrite_model_in_json(&mut val, em);
            }
            if responses_seq_offset > 0 {
                if let Some(seq) = val.get("sequence_number").and_then(Value::as_u64) {
                    val["sequence_number"] = json!(seq + responses_seq_offset);
                }
            }
            push_sep(&mut block_buf, &mut first_line);
            block_buf.push_str("data: ");
            if let Ok(s) = serde_json::to_string(&val) {
                block_buf.push_str(&s);
            }
        }
        if drop_block || block_buf.is_empty() {
            continue;
        }
        out.push_str(&block_buf);
        out.push_str("\n\n");
    }
    Some(Bytes::from(out))
}

#[derive(Clone, Debug)]
struct CompactionSseRewriter {
    injected: crate::compaction::InjectedCompaction,
    emitted: bool,
}

impl CompactionSseRewriter {
    fn new(injected: crate::compaction::InjectedCompaction) -> Self {
        Self {
            injected,
            emitted: false,
        }
    }

    fn rewrite_chunk(&mut self, chunk: &[u8], responses_seq_offset: &mut u64) -> Bytes {
        let Ok(text) = std::str::from_utf8(chunk) else {
            return Bytes::copy_from_slice(chunk);
        };
        let normalized: Cow<'_, str> = if text.as_bytes().contains(&b'\r') {
            Cow::Owned(text.replace("\r\n", "\n"))
        } else {
            Cow::Borrowed(text)
        };
        let mut out = String::with_capacity(text.len() + 256);
        let mut chunk_extra_seq: u64 = 0;

        for block in normalized.split("\n\n") {
            let trimmed = block.trim_matches('\n');
            if trimmed.is_empty() {
                continue;
            }
            let mut event_line: Option<&str> = None;
            let mut data_payload: Option<&str> = None;
            for line in trimmed.lines() {
                if line.starts_with("event:") {
                    event_line = Some(line);
                } else if let Some(d) = line.strip_prefix("data:") {
                    data_payload = Some(d.trim());
                }
            }
            let Some(payload_str) = data_payload.filter(|p| p.starts_with('{')) else {
                out.push_str(trimmed);
                out.push_str("\n\n");
                continue;
            };
            let Ok(mut val) = serde_json::from_str::<Value>(payload_str) else {
                out.push_str(trimmed);
                out.push_str("\n\n");
                continue;
            };

            match &self.injected {
                crate::compaction::InjectedCompaction::Anthropic { summary } => {
                    let ev_type = val.get("type").and_then(Value::as_str).unwrap_or("").to_string();
                    let push_synthetic_blocks = |buf: &mut String| {
                        buf.push_str("event: content_block_start\ndata: ");
                        buf.push_str(
                            &json!({
                                "type": "content_block_start",
                                "index": 0,
                                "content_block": {"type": "compaction", "content": ""}
                            })
                            .to_string(),
                        );
                        buf.push_str("\n\nevent: content_block_delta\ndata: ");
                        buf.push_str(
                            &json!({
                                "type": "content_block_delta",
                                "index": 0,
                                "delta": {"type": "compaction_delta", "content": summary}
                            })
                            .to_string(),
                        );
                        buf.push_str("\n\nevent: content_block_stop\ndata: ");
                        buf.push_str(&json!({"type": "content_block_stop", "index": 0}).to_string());
                        buf.push_str("\n\n");
                    };

                    if ev_type == "message_start" {
                        out.push_str(trimmed);
                        out.push_str("\n\n");
                        if !self.emitted {
                            push_synthetic_blocks(&mut out);
                            self.emitted = true;
                        }
                    } else if matches!(
                        ev_type.as_str(),
                        "content_block_start" | "content_block_delta" | "content_block_stop"
                    ) {
                        if !self.emitted {
                            push_synthetic_blocks(&mut out);
                            self.emitted = true;
                        }
                        if let Some(idx) = val.get("index").and_then(Value::as_u64) {
                            val["index"] = json!(idx + 1);
                        }
                        if let Some(ev) = event_line {
                            out.push_str(ev);
                            out.push('\n');
                        }
                        out.push_str("data: ");
                        if let Ok(s) = serde_json::to_string(&val) {
                            out.push_str(&s);
                        }
                        out.push_str("\n\n");
                    } else {
                        out.push_str(trimmed);
                        out.push_str("\n\n");
                    }
                }
                crate::compaction::InjectedCompaction::Responses {
                    id,
                    encrypted_content,
                } => {
                    let cmp_item = json!({
                        "id": id,
                        "type": "compaction",
                        "encrypted_content": encrypted_content,
                    });
                    if chunk_extra_seq > 0 {
                        if let Some(seq) = val.get("sequence_number").and_then(Value::as_u64) {
                            val["sequence_number"] = json!(seq + chunk_extra_seq);
                        }
                    }
                    let ev_type = val.get("type").and_then(Value::as_str).unwrap_or("").to_string();
                    if !self.emitted && ev_type == "response.in_progress" {
                        let base_seq = val.get("sequence_number").and_then(Value::as_u64).unwrap_or(1);
                        if let Some(ev) = event_line {
                            out.push_str(ev);
                            out.push('\n');
                        }
                        out.push_str("data: ");
                        if let Ok(s) = serde_json::to_string(&val) {
                            out.push_str(&s);
                        }
                        out.push_str("\n\n");

                        out.push_str("event: response.output_item.added\ndata: ");
                        out.push_str(
                            &json!({
                                "type": "response.output_item.added",
                                "output_index": 0,
                                "sequence_number": base_seq + 1,
                                "item": cmp_item,
                            })
                            .to_string(),
                        );
                        out.push_str("\n\nevent: response.output_item.done\ndata: ");
                        out.push_str(
                            &json!({
                                "type": "response.output_item.done",
                                "output_index": 0,
                                "sequence_number": base_seq + 2,
                                "item": cmp_item,
                            })
                            .to_string(),
                        );
                        out.push_str("\n\n");

                        self.emitted = true;
                        chunk_extra_seq += 2;
                        *responses_seq_offset += 2;
                    } else if !self.emitted && ev_type == "response.output_item.added" {
                        let base_seq = val.get("sequence_number").and_then(Value::as_u64).unwrap_or(1);
                        out.push_str("event: response.output_item.added\ndata: ");
                        out.push_str(
                            &json!({
                                "type": "response.output_item.added",
                                "output_index": 0,
                                "sequence_number": base_seq,
                                "item": cmp_item,
                            })
                            .to_string(),
                        );
                        out.push_str("\n\nevent: response.output_item.done\ndata: ");
                        out.push_str(
                            &json!({
                                "type": "response.output_item.done",
                                "output_index": 0,
                                "sequence_number": base_seq + 1,
                                "item": cmp_item,
                            })
                            .to_string(),
                        );
                        out.push_str("\n\n");

                        self.emitted = true;
                        chunk_extra_seq += 2;
                        *responses_seq_offset += 2;

                        val["sequence_number"] = json!(base_seq + 2);
                        if let Some(oi) = val.get("output_index").and_then(Value::as_u64) {
                            val["output_index"] = json!(oi + 1);
                        }
                        if let Some(ev) = event_line {
                            out.push_str(ev);
                            out.push('\n');
                        }
                        out.push_str("data: ");
                        if let Ok(s) = serde_json::to_string(&val) {
                            out.push_str(&s);
                        }
                        out.push_str("\n\n");
                    } else if self.emitted {
                        if let Some(oi) = val.get("output_index").and_then(Value::as_u64) {
                            val["output_index"] = json!(oi + 1);
                        }
                        if matches!(ev_type.as_str(), "response.completed" | "response.incomplete") {
                            if let Some(arr) = val
                                .pointer_mut("/response/output")
                                .and_then(Value::as_array_mut)
                            {
                                arr.insert(0, cmp_item);
                            }
                        }
                        if let Some(ev) = event_line {
                            out.push_str(ev);
                            out.push('\n');
                        }
                        out.push_str("data: ");
                        if let Ok(s) = serde_json::to_string(&val) {
                            out.push_str(&s);
                        }
                        out.push_str("\n\n");
                    } else {
                        out.push_str(trimmed);
                        out.push_str("\n\n");
                    }
                }
            }
        }
        Bytes::from(out)
    }
}

#[derive(Default)]
struct ResponsesKeepaliveTracker {
    response_snapshot: Option<Value>,
    last_smg_seq: u64,
    seq_offset: u64,
    prefilling: bool,
}

impl ResponsesKeepaliveTracker {
    fn observe_sse_text(&mut self, sse_text: &str, echo_model: Option<&str>) -> Option<(String, String, i64, bool)> {
        let mut created_meta = None;
        let mut saw_completed = false;
        for line in sse_text.lines() {
            let Some(data) = line.strip_prefix("data:") else { continue };
            let trimmed = data.trim();
            if !trimmed.starts_with('{') {
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(trimmed) else { continue };
            if let Some(seq) = v.get("sequence_number").and_then(Value::as_u64) {
                self.last_smg_seq = seq;
            }
            match v.get("type").and_then(Value::as_str).unwrap_or("") {
                "response.created" => {
                    if let Some(mut r) = v.get("response").cloned() {
                        if let Some(em) = echo_model {
                            if r.is_object() {
                                r["model"] = Value::String(em.to_string());
                            }
                        }
                        let id = r.get("id").and_then(Value::as_str).unwrap_or("").to_string();
                        let model = r.get("model").and_then(Value::as_str).unwrap_or("").to_string();
                        let created_at = r.get("created_at").and_then(Value::as_i64).unwrap_or(0);
                        if !id.is_empty() {
                            created_meta = Some((id, model, created_at, false));
                        }
                        self.response_snapshot = Some(r);
                        self.prefilling = true;
                    }
                }
                "response.in_progress" => {}
                "response.completed" => {
                    self.prefilling = false;
                    saw_completed = true;
                }
                _ => {
                    self.prefilling = false;
                }
            }
        }
        if let Some(ref mut meta) = created_meta {
            meta.3 = saw_completed;
        } else if saw_completed {
            return Some((String::new(), String::new(), 0, true));
        }
        created_meta
    }
}

/// Deserializes only the first element of a JSON array, skipping any tail elements
/// with `IgnoredAny` so single-choice streaming frames never allocate a `Vec`.
struct FirstElem<T>(Option<T>);

impl<T> Default for FirstElem<T> {
    fn default() -> Self {
        Self(None)
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for FirstElem<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct FirstElemVisitor<T>(std::marker::PhantomData<T>);
        impl<'de, T: Deserialize<'de>> Visitor<'de> for FirstElemVisitor<T> {
            type Value = FirstElem<T>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON array")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let first = seq.next_element::<T>()?;
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(FirstElem(first))
            }
        }
        deserializer.deserialize_seq(FirstElemVisitor(std::marker::PhantomData))
    }
}

/// Deserializes `Cow<'a, str>` borrowing directly from the JSON slice when
/// unescaped, and allocating only when the string contains JSON escapes.
fn deserialize_cow_opt<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Cow<'de, str>>, D::Error> {
    struct CowOptVisitor;
    impl<'de> Visitor<'de> for CowOptVisitor {
        type Value = Option<Cow<'de, str>>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an optional string")
        }
        fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }
        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }
        fn visit_some<D2: Deserializer<'de>>(self, d: D2) -> Result<Self::Value, D2::Error> {
            d.deserialize_str(self)
        }
        fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
            Ok(Some(Cow::Borrowed(v)))
        }
        fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
            Ok(Some(Cow::Owned(v.to_owned())))
        }
        fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
            Ok(Some(Cow::Owned(v)))
        }
    }
    deserializer.deserialize_option(CowOptVisitor)
}

#[derive(Deserialize)]
struct ChatL3Frame<'a> {
    #[serde(default, borrow)]
    choices: FirstElem<ChatL3Choice<'a>>,
}

#[derive(Deserialize)]
struct ChatL3Choice<'a> {
    #[serde(default, borrow)]
    delta: Option<ChatL3Delta<'a>>,
}

#[derive(Deserialize)]
struct ChatL3Delta<'a> {
    #[serde(default, borrow, deserialize_with = "deserialize_cow_opt")]
    content: Option<Cow<'a, str>>,
    #[serde(default, borrow, deserialize_with = "deserialize_cow_opt")]
    reasoning_content: Option<Cow<'a, str>>,
    #[serde(default, borrow, deserialize_with = "deserialize_cow_opt")]
    reasoning: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    tool_calls: Option<Vec<ChatL3ToolCall<'a>>>,
}

#[derive(Deserialize)]
struct ChatL3ToolCall<'a> {
    #[serde(default)]
    index: usize,
    #[serde(default, borrow, deserialize_with = "deserialize_cow_opt")]
    id: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    function: Option<ChatL3Fn<'a>>,
}

#[derive(Deserialize)]
struct ChatL3Fn<'a> {
    #[serde(default, borrow, deserialize_with = "deserialize_cow_opt")]
    name: Option<Cow<'a, str>>,
    #[serde(default, borrow, deserialize_with = "deserialize_cow_opt")]
    arguments: Option<Cow<'a, str>>,
}

#[derive(Deserialize)]
struct AnthropicL3Frame<'a> {
    #[serde(rename = "type", default, borrow, deserialize_with = "deserialize_cow_opt")]
    kind: Option<Cow<'a, str>>,
    #[serde(default)]
    index: usize,
    #[serde(default, borrow)]
    delta: Option<AnthropicL3Delta<'a>>,
    #[serde(default)]
    content_block: Option<Value>,
}

#[derive(Deserialize)]
struct AnthropicL3Delta<'a> {
    #[serde(rename = "type", default, borrow, deserialize_with = "deserialize_cow_opt")]
    kind: Option<Cow<'a, str>>,
    #[serde(default, borrow, deserialize_with = "deserialize_cow_opt")]
    text: Option<Cow<'a, str>>,
    #[serde(default, borrow, deserialize_with = "deserialize_cow_opt")]
    thinking: Option<Cow<'a, str>>,
    #[serde(default, borrow, deserialize_with = "deserialize_cow_opt")]
    partial_json: Option<Cow<'a, str>>,
}

#[derive(Default)]
struct SseToolCallAcc {
    id: String,
    name: String,
    arguments: String,
}

#[derive(Default)]
struct SseL3Accumulator {
    content: String,
    reasoning: String,
    tool_calls: Vec<(usize, SseToolCallAcc)>,
    anthropic_block_tool_slot: Vec<(usize, usize)>,
    flushed: bool,
}

impl SseL3Accumulator {
    fn slot_for_index(&mut self, index: usize) -> &mut SseToolCallAcc {
        if let Some(pos) = self.tool_calls.iter().position(|(idx, _)| *idx == index) {
            return &mut self.tool_calls[pos].1;
        }
        self.tool_calls.push((index, SseToolCallAcc::default()));
        &mut self.tool_calls.last_mut().unwrap().1
    }

    fn observe_sse_text(&mut self, path: &str, sse_text: &str) {
        let is_chat = path == CHAT_PATH;
        if !is_chat && !path.starts_with(MESSAGES_PATH) {
            return;
        }
        let mut skip_next_anthropic_data = false;
        for line in sse_text.lines() {
            if !is_chat {
                if let Some(ev) = line.strip_prefix("event:") {
                    let ev = ev.trim();
                    skip_next_anthropic_data =
                        ev != "content_block_delta" && ev != "content_block_start";
                    continue;
                }
                if line.is_empty() {
                    skip_next_anthropic_data = false;
                    continue;
                }
            }
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            if !is_chat && skip_next_anthropic_data {
                skip_next_anthropic_data = false;
                continue;
            }
            let trimmed = data.trim();
            if !trimmed.starts_with('{') {
                continue;
            }
            if is_chat {
                let Ok(frame) = serde_json::from_str::<ChatL3Frame<'_>>(trimmed) else {
                    continue;
                };
                let Some(delta) = frame.choices.0.and_then(|c| c.delta) else {
                    continue;
                };
                if let Some(c) = delta.content {
                    self.content.push_str(&c);
                }
                if let Some(r) = delta.reasoning_content.or(delta.reasoning) {
                    self.reasoning.push_str(&r);
                }
                if let Some(tcs) = delta.tool_calls {
                    for tc in tcs {
                        let slot = self.slot_for_index(tc.index);
                        if let Some(id) = tc.id {
                            if !id.is_empty() {
                                slot.id.clear();
                                slot.id.push_str(&id);
                            }
                        }
                        if let Some(fn_obj) = tc.function {
                            if let Some(name) = fn_obj.name {
                                slot.name.push_str(&name);
                            }
                            if let Some(args) = fn_obj.arguments {
                                slot.arguments.push_str(&args);
                            }
                        }
                    }
                }
            } else {
                let Ok(frame) = serde_json::from_str::<AnthropicL3Frame<'_>>(trimmed) else {
                    continue;
                };
                match frame.kind.as_deref().unwrap_or("") {
                    "content_block_start" => {
                        let blk_idx = frame.index;
                        if let Some(cb) = frame.content_block {
                            if cb.get("type").and_then(Value::as_str) == Some("tool_use") {
                                let tc_pos = self.tool_calls.len();
                                let mut acc = SseToolCallAcc::default();
                                acc.id = cb
                                    .get("id")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string();
                                acc.name = cb
                                    .get("name")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string();
                                if let Some(inp) = cb.get("input").filter(|x| {
                                    x.as_object().is_some_and(|m| !m.is_empty())
                                }) {
                                    acc.arguments = inp.to_string();
                                }
                                self.tool_calls.push((tc_pos, acc));
                                self.anthropic_block_tool_slot.push((blk_idx, tc_pos));
                            }
                        }
                    }
                    "content_block_delta" => {
                        let blk_idx = frame.index;
                        let Some(delta) = frame.delta else {
                            continue;
                        };
                        match delta.kind.as_deref().unwrap_or("") {
                            "text_delta" => {
                                if let Some(t) = delta.text {
                                    self.content.push_str(&t);
                                }
                            }
                            "thinking_delta" => {
                                if let Some(t) = delta.thinking {
                                    self.reasoning.push_str(&t);
                                }
                            }
                            "input_json_delta" => {
                                if let Some(p) = delta.partial_json {
                                    if let Some((_, tc_pos)) = self
                                        .anthropic_block_tool_slot
                                        .iter()
                                        .find(|(bi, _)| *bi == blk_idx)
                                        .copied()
                                    {
                                        if let Some((_, acc)) = self.tool_calls.get_mut(tc_pos) {
                                            acc.arguments.push_str(&p);
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    fn flush(&mut self, state: &GatewayAppState, ctx: &ReqCtx) {
        if self.flushed {
            return;
        }
        self.flushed = true;
        let tool_calls_json = if self.tool_calls.is_empty() {
            String::new()
        } else {
            let mut ordered = std::mem::take(&mut self.tool_calls);
            ordered.sort_by_key(|(idx, _)| *idx);
            let arr: Vec<Value> = ordered
                .into_iter()
                .map(|(_, tc)| {
                    json!({
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments,
                        },
                    })
                })
                .collect();
            serde_json::to_string(&arr).unwrap_or_default()
        };
        crate::inference::record_l3_turn_from_parsed(
            state,
            ctx,
            &self.content,
            &self.reasoning,
            &tool_calls_json,
        );
    }
}

struct SseLifecycleGuard {
    state: Weak<GatewayAppState>,
    path: String,
    ctx: Arc<ReqCtx>,
    entry: Option<Arc<InFlightResponse>>,
    completed: bool,
    saw_real_chunk: bool,
}

impl SseLifecycleGuard {
    fn mark_completed(&mut self) {
        self.completed = true;
    }
}

impl Drop for SseLifecycleGuard {
    fn drop(&mut self) {
        if !self.completed {
            self.ctx.cancel();
        }
        if let Some(st) = self.state.upgrade() {
            if let Some(e) = self.entry.take() {
                if let Ok(mut m) = st.active_responses.lock() {
                    m.remove(&e.id);
                }
            }
            if !self.completed {
                let phase = if self.saw_real_chunk { "decode" } else { "prefill" };
                st.bridge.record_client_disconnect(&self.path, true, phase);
            }
        }
    }
}

pub fn format_sse_error_frame(path: &str, err_type: &str, msg: &str) -> Bytes {
    if path.starts_with(MESSAGES_PATH) {
        Bytes::from(format!(
            "event: error\ndata: {}\n\n",
            json!({"type": "error", "error": {"type": err_type, "message": msg}})
        ))
    } else {
        Bytes::from(format!(
            "data: {}\n\n",
            json!({"error": {"message": msg, "type": err_type, "param": Value::Null, "code": Value::Null}})
        ))
    }
}

pub type AdaptedSseStream = Pin<Box<dyn futures_util::Stream<Item = Result<Bytes, axum::Error>> + Send>>;

pub async fn wrap_sse_response(
    state: Arc<GatewayAppState>,
    path: String,
    ctx: Arc<ReqCtx>,
    echo_model: Option<String>,
    display_model: String,
    mode: KeepaliveMode,
    resp: Response<Body>,
) -> Result<Response<Body>, StructuredError> {
    wrap_sse_response_with_minted(state, path, ctx, echo_model, display_model, mode, resp, None, false).await
}

pub async fn wrap_sse_response_with_minted(
    state: Arc<GatewayAppState>,
    path: String,
    ctx: Arc<ReqCtx>,
    echo_model: Option<String>,
    display_model: String,
    mode: KeepaliveMode,
    resp: Response<Body>,
    pre_minted_override: Option<String>,
    pre_sent_initial_keepalive: bool,
) -> Result<Response<Body>, StructuredError> {
    let is_sse = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.starts_with("text/event-stream"));
    if !is_sse {
        return Ok(resp);
    }

    let (parts, body) = resp.into_parts();
    let adapted = build_adapted_sse_stream(
        state,
        path,
        ctx,
        echo_model,
        display_model,
        mode,
        body,
        pre_minted_override,
        pre_sent_initial_keepalive,
    )
    .await?;
    Ok(Response::from_parts(parts, Body::from_stream(adapted)))
}

#[allow(clippy::too_many_arguments)]
pub async fn build_adapted_sse_stream(
    state: Arc<GatewayAppState>,
    path: String,
    ctx: Arc<ReqCtx>,
    echo_model: Option<String>,
    display_model: String,
    mode: KeepaliveMode,
    body: Body,
    pre_minted_override: Option<String>,
    pre_sent_initial_keepalive: bool,
) -> Result<AdaptedSseStream, StructuredError> {
    let mut inner = body.into_data_stream();

    let peeked = if pre_sent_initial_keepalive {
        None
    } else {
        // Brief grace peek so fast pre-submit errors (`thinking_budget: -1`, context overflow,
        // unsupported sampling, 429) return real HTTP 4xx/5xx before committing 200 SSE headers,
        // while long prefills immediately flush headers + initial keepalive at <= 50ms.
        match tokio::time::timeout(SSE_INITIAL_PEEK_GRACE, inner.next()).await {
            Ok(item) => {
                if let Some(err) = ctx.error.lock().ok().and_then(|mut e| e.take()) {
                    return Err(err);
                }
                Some(item)
            }
            Err(_) => {
                if let Some(err) = ctx.error.lock().ok().and_then(|mut e| e.take()) {
                    return Err(err);
                }
                None
            }
        }
    };

    let created_ts = unix_timestamp_secs();
    let mut queued: VecDeque<Bytes> = VecDeque::new();
    let pre_minted_id: Option<String> = pre_minted_override.or_else(|| {
        if mode == KeepaliveMode::Chunk {
            mint_keepalive_id(&path)
        } else {
            None
        }
    });

    if !pre_sent_initial_keepalive {
        match mode {
            KeepaliveMode::Off => {}
            KeepaliveMode::Comment => {
                queued.push_back(Bytes::from_static(KEEPALIVE_COMMENT));
            }
            KeepaliveMode::Chunk => {
                if path == CHAT_PATH {
                    if let Some(id) = pre_minted_id.as_deref() {
                        queued.push_back(format_chat_keepalive_chunk(
                            id,
                            created_ts,
                            &display_model,
                            true,
                        ));
                    }
                } else if path == COMPLETIONS_PATH {
                    if let Some(id) = pre_minted_id.as_deref() {
                        queued.push_back(format_completion_keepalive_chunk(
                            id,
                            created_ts,
                            &display_model,
                        ));
                    }
                }
            }
        }
    }

    let guard = SseLifecycleGuard {
        state: Arc::downgrade(&state),
        path: path.clone(),
        ctx: ctx.clone(),
        entry: None,
        completed: false,
        saw_real_chunk: false,
    };

    struct LoopState<S> {
        inner: S,
        peeked: Option<Option<Result<Bytes, axum::Error>>>,
        queued: VecDeque<Bytes>,
        state: Arc<GatewayAppState>,
        ctx: Arc<ReqCtx>,
        path: String,
        echo_model: Option<String>,
        echo_model_json: Option<String>,
        display_model: String,
        mode: KeepaliveMode,
        pre_minted_id: Option<String>,
        pre_minted_id_json: Option<String>,
        created_ts: u64,
        last_activity: tokio::time::Instant,
        keepalive_sleep: Pin<Box<tokio::time::Sleep>>,
        responses: ResponsesKeepaliveTracker,
        compaction_sse: Option<CompactionSseRewriter>,
        l3_acc: SseL3Accumulator,
        guard: SseLifecycleGuard,
        ended: bool,
    }

    let compaction_sse = ctx
        .injected_compaction
        .lock()
        .ok()
        .and_then(|mut g| g.take())
        .map(CompactionSseRewriter::new);
    let echo_model_json = echo_model
        .as_deref()
        .and_then(|s| serde_json::to_string(s).ok());
    let pre_minted_id_json = pre_minted_id
        .as_deref()
        .and_then(|s| serde_json::to_string(s).ok());
    let now = tokio::time::Instant::now();
    let init = LoopState {
        inner,
        peeked,
        queued,
        state,
        ctx,
        path,
        echo_model,
        echo_model_json,
        display_model,
        mode,
        pre_minted_id,
        pre_minted_id_json,
        created_ts,
        last_activity: now,
        keepalive_sleep: Box::pin(tokio::time::sleep_until(now + SSE_KEEPALIVE_INTERVAL)),
        responses: ResponsesKeepaliveTracker::default(),
        compaction_sse,
        l3_acc: SseL3Accumulator::default(),
        guard,
        ended: false,
    };

    let adapted = stream::unfold(init, |mut st| async move {
        loop {
            if let Some(front) = st.queued.pop_front() {
                return Some((Ok::<Bytes, axum::Error>(front), st));
            }
            if st.ended {
                st.guard.mark_completed();
                return None;
            }

            let next_item = if let Some(p) = st.peeked.take() {
                st.last_activity = tokio::time::Instant::now();
                p
            } else if st.mode == KeepaliveMode::Off {
                st.inner.next().await
            } else {
                // Lazy keepalive timer: avoid registering/cancelling a new Tokio timer wheel
                // entry on every decode token; only check `last_activity` if the 10s sleep fires.
                tokio::select! {
                    biased;
                    item = st.inner.next() => {
                        st.last_activity = tokio::time::Instant::now();
                        item
                    }
                    _ = &mut st.keepalive_sleep => {
                        let now = tokio::time::Instant::now();
                        let next_deadline = st.last_activity + SSE_KEEPALIVE_INTERVAL;
                        if now < next_deadline {
                            st.keepalive_sleep.as_mut().reset(next_deadline);
                            continue;
                        }
                        st.last_activity = now;
                        st.keepalive_sleep.as_mut().reset(now + SSE_KEEPALIVE_INTERVAL);
                        let ka = match st.mode {
                            KeepaliveMode::Off => continue,
                            KeepaliveMode::Comment => Bytes::from_static(KEEPALIVE_COMMENT),
                            KeepaliveMode::Chunk => {
                                if st.path == CHAT_PATH {
                                    let id = st.pre_minted_id.as_deref().unwrap_or("chatcmpl-miv");
                                    format_chat_keepalive_chunk(
                                        id,
                                        st.created_ts,
                                        &st.display_model,
                                        false,
                                    )
                                } else if st.path == COMPLETIONS_PATH {
                                    let id = st.pre_minted_id.as_deref().unwrap_or("cmpl-miv");
                                    format_completion_keepalive_chunk(
                                        id,
                                        st.created_ts,
                                        &st.display_model,
                                    )
                                } else if st.path.starts_with(MESSAGES_PATH) {
                                    Bytes::from_static(KEEPALIVE_ANTHROPIC_PING)
                                } else if st.path == RESPONSES_PATH {
                                    if st.responses.prefilling {
                                        if let Some(snap) = st.responses.response_snapshot.as_ref() {
                                            st.responses.seq_offset += 1;
                                            let seq =
                                                st.responses.last_smg_seq + st.responses.seq_offset;
                                            format_responses_in_progress_chunk(snap, seq)
                                        } else {
                                            Bytes::from_static(KEEPALIVE_COMMENT)
                                        }
                                    } else {
                                        Bytes::from_static(KEEPALIVE_COMMENT)
                                    }
                                } else {
                                    Bytes::from_static(KEEPALIVE_COMMENT)
                                }
                            }
                        };
                        return Some((Ok(ka), st));
                    }
                }
            };

            let Some(item) = next_item else {
                st.ended = true;
                st.guard.completed = true;
                if st.ctx.l3_capture_enabled.load(Ordering::Acquire) {
                    st.l3_acc.flush(&st.state, &st.ctx);
                }
                if st.ctx.has_error.load(Ordering::Acquire) {
                    if let Some(err) = st.ctx.error.lock().ok().and_then(|mut e| e.take()) {
                        let et = if st.path.starts_with(MESSAGES_PATH) && err.http_status >= 500 {
                            "api_error"
                        } else {
                            err.error_type.as_str()
                        };
                        return Some((Ok(format_sse_error_frame(&st.path, et, &err.message)), st));
                    }
                }
                if st.path == RESPONSES_PATH {
                    if let Some(entry) = st.guard.entry.as_ref() {
                        if entry.cancelled_via_api.load(Ordering::Acquire) {
                            let frame = format!(
                                "event: response.cancelled\ndata: {}\n\n",
                                json!({"type": "response.cancelled", "response": entry.snapshot("cancelled")})
                            );
                            return Some((Ok(Bytes::from(frame)), st));
                        }
                    }
                }
                return None;
            };

            let Ok(chunk) = item else {
                st.ended = true;
                return Some((item, st));
            };
            st.guard.saw_real_chunk = true;
            let text = std::str::from_utf8(&chunk).unwrap_or("");
            let l3_active = st.ctx.l3_capture_enabled.load(Ordering::Acquire);
            if l3_active {
                st.l3_acc.observe_sse_text(&st.path, text);
            }
            if st.path == RESPONSES_PATH {
                if text.contains("response.completed")
                    || text.contains("response.failed")
                    || text.contains("response.incomplete")
                {
                    st.guard.completed = true;
                }
            } else if st.path.starts_with(MESSAGES_PATH) {
                if text.contains("message_stop") {
                    st.guard.completed = true;
                    if l3_active {
                        st.l3_acc.flush(&st.state, &st.ctx);
                    }
                }
            } else if text.contains("[DONE]") {
                st.guard.completed = true;
                if l3_active {
                    st.l3_acc.flush(&st.state, &st.ctx);
                }
            }

            if st.path == RESPONSES_PATH {
                if let Some((id, model, created_at, _saw_completed)) =
                    st.responses.observe_sse_text(text, st.echo_model.as_deref())
                {
                    if !id.is_empty() && st.guard.entry.is_none() {
                        let entry = Arc::new(InFlightResponse {
                            id: id.clone(),
                            model,
                            created_at,
                            ctx: st.ctx.clone(),
                            cancelled_via_api: AtomicBool::new(false),
                            deleted: AtomicBool::new(false),
                        });
                        let already_deleted = st
                            .state
                            .deleted_responses
                            .lock()
                            .ok()
                            .is_some_and(|mut d| d.contains(&id));
                        if already_deleted {
                            entry.deleted.store(true, Ordering::Release);
                            entry.cancel();
                        } else if let Ok(mut m) = st.state.active_responses.lock() {
                            m.insert(id.clone(), entry.clone());
                        }
                        if let Some(ps) = st.ctx.prepared_session.lock().ok().and_then(|g| g.clone()) {
                            if let Ok(mut rs) = st.state.response_sessions.lock() {
                                rs.insert(id.clone(), ps);
                            }
                        }
                        if let Some(em) = st.echo_model.as_ref() {
                            if let Ok(mut rm) = st.state.response_models.lock() {
                                rm.insert(id, em.clone());
                            }
                        }
                        st.guard.entry = Some(entry);
                    }
                }
            }

            if st.ctx.has_error.load(Ordering::Acquire) {
                if let Some(err) = st.ctx.error.lock().ok().and_then(|mut e| e.take()) {
                    st.ended = true;
                    st.guard.completed = true;
                    let et = if st.path.starts_with(MESSAGES_PATH) && err.http_status >= 500 {
                        "api_error"
                    } else {
                        err.error_type.as_str()
                    };
                    return Some((Ok(format_sse_error_frame(&st.path, et, &err.message)), st));
                }

                if let Some(msg) = st.ctx.stream_error.lock().ok().and_then(|g| g.clone()) {
                    if text.contains("\"error\"")
                        || text.contains("[DONE]")
                        || text.contains("response.completed")
                    {
                        st.ended = true;
                        st.guard.completed = true;
                        let et = if st.path.starts_with(MESSAGES_PATH) {
                            "api_error"
                        } else {
                            "server_error"
                        };
                        return Some((Ok(format_sse_error_frame(&st.path, et, &msg)), st));
                    }
                }
            }

            if st.path == RESPONSES_PATH {
                let is_aborted = st.ctx.aborted.load(Ordering::Acquire)
                    || st.guard.entry.as_ref().is_some_and(|e| {
                        e.cancelled_via_api.load(Ordering::Acquire)
                            || e.deleted.load(Ordering::Acquire)
                    });
                if is_aborted
                    && (text.contains("response.completed")
                        || text.contains("response.failed")
                        || text.contains("response.incomplete")
                        || text.contains("\"type\":\"error\""))
                {
                    st.ended = true;
                    st.guard.completed = true;
                    let frame = if let Some(entry) = st.guard.entry.as_ref() {
                        if entry.cancelled_via_api.load(Ordering::Acquire) {
                            format!(
                                "event: response.cancelled\ndata: {}\n\n",
                                json!({"type": "response.cancelled", "response": entry.snapshot("cancelled")})
                            )
                        } else {
                            format!(
                                "event: response.incomplete\ndata: {}\n\n",
                                json!({
                                    "type": "response.incomplete",
                                    "response": {
                                        "id": entry.id,
                                        "object": "response",
                                        "created_at": entry.created_at,
                                        "model": entry.model,
                                        "status": "incomplete",
                                        "incomplete_details": {"reason": "superseded"},
                                        "output": [],
                                    }
                                })
                            )
                        }
                    } else {
                        String::new()
                    };
                    if frame.is_empty() {
                        return None;
                    }
                    return Some((Ok(Bytes::from(frame)), st));
                }
            }

            let strip_dup_role = st.path == CHAT_PATH && st.pre_minted_id.is_some();
            let mut out_chunk = rewrite_sse_chunk_prequoted(
                &chunk,
                st.pre_minted_id.as_deref(),
                st.pre_minted_id_json.as_deref(),
                strip_dup_role,
                st.echo_model.as_deref(),
                st.echo_model_json.as_deref(),
                st.responses.seq_offset,
            )
            .unwrap_or(chunk);
            if out_chunk.is_empty() {
                continue;
            }
            if let Some(ref mut comp_rewriter) = st.compaction_sse {
                out_chunk = comp_rewriter.rewrite_chunk(&out_chunk, &mut st.responses.seq_offset);
                if out_chunk.is_empty() {
                    continue;
                }
            }
            return Some((Ok(out_chunk), st));
        }
    });

    Ok(Box::pin(adapted))
}

struct JsonDisconnectGuard {
    state: Weak<GatewayAppState>,
    path: String,
    ctx: Arc<ReqCtx>,
    completed: bool,
}

impl Drop for JsonDisconnectGuard {
    fn drop(&mut self) {
        if !self.completed {
            self.ctx.cancel();
            if let Some(st) = self.state.upgrade() {
                st.bridge
                    .record_client_disconnect(&self.path, false, "prefill_or_decode");
            }
        }
    }
}

/// Races a non-streaming inference future against a 2.0s grace timer.
/// Fast completions and fast 4xx/5xx rejections return their exact HTTP status
/// and headers immediately; long prefills commit `200 OK` (`application/json`)
/// and yield a single `" "` space every 10s until the final JSON body is ready.
pub async fn run_with_json_keepalive<F>(
    state: Arc<GatewayAppState>,
    path: String,
    ctx: Arc<ReqCtx>,
    mode: KeepaliveMode,
    fut: F,
) -> Response<Body>
where
    F: Future<Output = Response<Body>> + Send + 'static,
{
    let mut guard = JsonDisconnectGuard {
        state: Arc::downgrade(&state),
        path,
        ctx: ctx.clone(),
        completed: false,
    };
    if mode == KeepaliveMode::Off {
        let resp = fut.await;
        guard.completed = true;
        return resp;
    }
    let mut pinned = Box::pin(fut);
    if let Ok(resp) = tokio::time::timeout(JSON_KEEPALIVE_GRACE, &mut pinned).await {
        guard.completed = true;
        return resp;
    }
    while !ctx.is_submitted() {
        let notified = ctx.submitted_notify.notified();
        if ctx.is_submitted() {
            break;
        }
        tokio::select! {
            biased;
            resp = &mut pinned => {
                guard.completed = true;
                return resp;
            }
            _ = notified => {}
        }
    }

    struct JsonKeepaliveState<Fut> {
        fut: Option<Fut>,
        guard: JsonDisconnectGuard,
        sent_initial_space: bool,
    }

    let body_stream = stream::unfold(
        JsonKeepaliveState {
            fut: Some(pinned),
            guard,
            sent_initial_space: false,
        },
        |mut st| async move {
            let fut = st.fut.as_mut()?;
            if !st.sent_initial_space {
                st.sent_initial_space = true;
                return Some((Ok::<Bytes, std::convert::Infallible>(Bytes::from_static(b" ")), st));
            }
            loop {
                match tokio::time::timeout(SSE_KEEPALIVE_INTERVAL, fut.as_mut()).await {
                    Err(_) => {
                        return Some((Ok(Bytes::from_static(b" ")), st));
                    }
                    Ok(final_resp) => {
                        st.guard.completed = true;
                        st.fut = None;
                        let bytes = to_bytes(final_resp.into_body(), MAX_INFERENCE_BODY_BYTES)
                            .await
                            .unwrap_or_else(|_| Bytes::from_static(b"{}"));
                        return Some((Ok(bytes), st));
                    }
                }
            }
        },
    );

    let mut builder = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, HeaderValue::from_static("application/json; charset=utf-8"));
    if let Ok(hs) = ctx.resp_headers.lock() {
        for (k, v) in hs.iter() {
            if let Ok(hv) = HeaderValue::from_str(v) {
                builder = builder.header(*k, hv);
            }
        }
    }
    builder
        .body(Body::from_stream(body_stream))
        .unwrap_or_else(|_| Response::new(Body::empty()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keepalive_mode_parses_defaults_and_variants() {
        assert_eq!(KeepaliveMode::from_config(""), KeepaliveMode::Chunk);
        assert_eq!(KeepaliveMode::from_config("chunk"), KeepaliveMode::Chunk);
        assert_eq!(KeepaliveMode::from_config("comment"), KeepaliveMode::Comment);
        assert_eq!(KeepaliveMode::from_config("off"), KeepaliveMode::Off);
    }

    #[test]
    fn chat_and_completion_keepalive_chunks_match_openai_wire_contract() {
        let initial = format_chat_keepalive_chunk("chatcmpl-miv-1", 1700000000, "claude-sonnet", true);
        let s = std::str::from_utf8(&initial).unwrap();
        assert!(s.starts_with("data: ") && s.ends_with("\n\n"));
        let v: Value = serde_json::from_str(s.trim_start_matches("data: ").trim()).unwrap();
        assert_eq!(v["id"], "chatcmpl-miv-1");
        assert_eq!(v["object"], "chat.completion.chunk");
        assert_eq!(v["model"], "claude-sonnet");
        assert_eq!(v["choices"][0]["delta"], json!({"role": "assistant", "content": ""}));
        assert!(v["choices"][0]["finish_reason"].is_null());

        let follow = format_chat_keepalive_chunk("chatcmpl-miv-1", 1700000000, "claude-sonnet", false);
        let vf: Value = serde_json::from_str(
            std::str::from_utf8(&follow).unwrap().trim_start_matches("data: ").trim(),
        )
        .unwrap();
        assert_eq!(vf["choices"][0]["delta"], json!({"content": ""}));

        let cmpl = format_completion_keepalive_chunk("cmpl-miv-1", 1700000000, "miv/qwen");
        let vc: Value = serde_json::from_str(
            std::str::from_utf8(&cmpl).unwrap().trim_start_matches("data: ").trim(),
        )
        .unwrap();
        assert_eq!(vc["id"], "cmpl-miv-1");
        assert_eq!(vc["object"], "text_completion");
        assert_eq!(vc["choices"][0]["text"], "");
    }

    #[test]
    fn rewrite_sse_chunk_aligns_id_model_role_and_responses_sequence() {
        // Pure role-only SMG opening chunk is suppressed after initial keepalive role chunk.
        let role_only = br#"data: {"id":"chatcmpl-smg","object":"chat.completion.chunk","created":1,"model":"Qwen-Internal","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}

"#;
        let r0 = rewrite_sse_chunk(role_only, Some("chatcmpl-miv-42"), true, Some("omlx/qwen"), 0).unwrap();
        assert!(r0.is_empty());

        // Real content chunk gets unified `id`, echoed `model`, and stripped duplicate `role`.
        let content_chunk = br#"data: {"id":"chatcmpl-smg","object":"chat.completion.chunk","created":1,"model":"Qwen-Internal","choices":[{"index":0,"delta":{"role":"assistant","content":"Hi"},"finish_reason":null}]}

data: [DONE]

"#;
        let r1 = rewrite_sse_chunk(content_chunk, Some("chatcmpl-miv-42"), true, Some("omlx/qwen"), 0).unwrap();
        let r1_text = std::str::from_utf8(&r1).unwrap();
        assert!(r1_text.contains("data: [DONE]\n\n"));
        let first_line = r1_text.lines().next().unwrap().strip_prefix("data: ").unwrap();
        let parsed: Value = serde_json::from_str(first_line).unwrap();
        assert_eq!(parsed["id"], "chatcmpl-miv-42");
        assert_eq!(parsed["model"], "omlx/qwen");
        assert_eq!(parsed["choices"][0]["delta"], json!({"content": "Hi"}));

        // Responses event shifts `sequence_number` by keepalive offset and rewrites `response.model`.
        let resp_ev = br#"event: response.completed
data: {"type":"response.completed","sequence_number":3,"response":{"id":"resp_1","model":"Qwen-Internal","status":"completed"}}

"#;
        let r2 = rewrite_sse_chunk(resp_ev, None, false, Some("claude-opus-4-6"), 2).unwrap();
        let r2_text = std::str::from_utf8(&r2).unwrap();
        assert!(r2_text.starts_with("event: response.completed\n"));
        let dline = r2_text.lines().nth(1).unwrap().strip_prefix("data: ").unwrap();
        let pv: Value = serde_json::from_str(dline).unwrap();
        assert_eq!(pv["sequence_number"], 5);
        assert_eq!(pv["response"]["model"], "claude-opus-4-6");
    }

    #[test]
    fn rewrite_sse_chunk_fast_path_preserves_embedded_strings_and_bypasses_anthropic_deltas() {
        // Content containing literal `"role":"assistant"` and `"model":"fake"` must stay intact
        // while top-level `id`, `model`, and leading `delta.role` are rewritten without DOM parse.
        let embedded = br#"data: {"id":"chatcmpl-smg","object":"chat.completion.chunk","created":1,"model":"Qwen4-35B-A3B","system_fingerprint":"fp_1","choices":[{"index":0,"delta":{"role":"assistant","content":"{\"role\":\"assistant\",\"model\":\"fake\"}","reasoning_content":null},"logprobs":null,"finish_reason":null}]}

"#;
        let rw = rewrite_sse_chunk(embedded, Some("chatcmpl-miv-99"), true, Some("omlx/qwen"), 0)
            .unwrap();
        let rw_str = std::str::from_utf8(&rw).unwrap();
        let line = rw_str.lines().next().unwrap().strip_prefix("data: ").unwrap();
        let v: Value = serde_json::from_str(line).unwrap();
        assert_eq!(v["id"], "chatcmpl-miv-99");
        assert_eq!(v["model"], "omlx/qwen");
        assert_eq!(v["system_fingerprint"], "fp_1");
        assert!(v["choices"][0]["delta"].get("role").is_none());
        assert_eq!(
            v["choices"][0]["delta"]["content"],
            r#"{"role":"assistant","model":"fake"}"#
        );

        // Usage-only final chunk (`choices: []`) with `pre_minted_id` + `echo_model`.
        let usage_only = br#"data: {"id":"chatcmpl-smg","object":"chat.completion.chunk","created":1,"model":"Qwen4-35B-A3B","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}

"#;
        let rwu = rewrite_sse_chunk(usage_only, Some("chatcmpl-miv-99"), true, Some("omlx/qwen"), 0)
            .unwrap();
        let vu: Value = serde_json::from_str(
            std::str::from_utf8(&rwu)
                .unwrap()
                .lines()
                .next()
                .unwrap()
                .strip_prefix("data: ")
                .unwrap(),
        )
        .unwrap();
        assert_eq!(vu["id"], "chatcmpl-miv-99");
        assert_eq!(vu["model"], "omlx/qwen");
        assert_eq!(vu["usage"]["completion_tokens"], 5);

        // Anthropic `content_block_delta` with `echo_model` must zero-copy bypass (`None`),
        // whereas `message_start` must rewrite `message.model`.
        let anth_delta = b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\n";
        assert!(
            rewrite_sse_chunk(anth_delta, None, false, Some("claude-sonnet-4-6"), 0).is_none(),
            "Anthropic content_block_delta without model field must zero-copy bypass"
        );
        let anth_start = b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"Qwen4-35B-A3B\",\"role\":\"assistant\",\"content\":[]}}\n\n";
        let rws = rewrite_sse_chunk(anth_start, None, false, Some("claude-sonnet-4-6"), 0).unwrap();
        let sline = std::str::from_utf8(&rws)
            .unwrap()
            .lines()
            .nth(1)
            .unwrap()
            .strip_prefix("data: ")
            .unwrap();
        let vs: Value = serde_json::from_str(sline).unwrap();
        assert_eq!(vs["message"]["model"], "claude-sonnet-4-6");

        // Non-standard key order where `"model"` appears AFTER `"choices"` must fall back
        // to the Value path so `echo_model` rewrite is never silently skipped.
        let model_after_choices = br#"data: {"id":"chatcmpl-smg","object":"chat.completion.chunk","created":1,"choices":[{"index":0,"delta":{"role":"assistant","content":"ok"},"finish_reason":null}],"model":"Qwen4-35B-A3B"}

"#;
        let rwm = rewrite_sse_chunk(
            model_after_choices,
            Some("chatcmpl-miv-99"),
            true,
            Some("omlx/qwen"),
            0,
        )
        .unwrap();
        let vm: Value = serde_json::from_str(
            std::str::from_utf8(&rwm)
                .unwrap()
                .lines()
                .next()
                .unwrap()
                .strip_prefix("data: ")
                .unwrap(),
        )
        .unwrap();
        assert_eq!(vm["id"], "chatcmpl-miv-99");
        assert_eq!(vm["model"], "omlx/qwen");
        assert!(vm["choices"][0]["delta"].get("role").is_none());
        assert_eq!(vm["choices"][0]["delta"]["content"], "ok");
    }

    #[test]
    fn sse_l3_accumulator_typed_deserializer_handles_chat_and_anthropic_escaped_deltas() {
        let mut chat_acc = SseL3Accumulator::default();
        chat_acc.observe_sse_text(
            CHAT_PATH,
            concat!(
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"plan\\nstep 1\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"Hello \\\"world\\\"\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\": \\\"\"}}]}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"a.rs\\\"}\"}}]}}]}\n\n",
                "data: [DONE]\n\n"
            ),
        );
        assert_eq!(chat_acc.reasoning, "plan\nstep 1");
        assert_eq!(chat_acc.content, "Hello \"world\"");
        assert_eq!(chat_acc.tool_calls.len(), 1);
        assert_eq!(chat_acc.tool_calls[0].1.id, "call_1");
        assert_eq!(chat_acc.tool_calls[0].1.name, "read_file");
        assert_eq!(chat_acc.tool_calls[0].1.arguments, r#"{"path": "a.rs"}"#);

        let mut msg_acc = SseL3Accumulator::default();
        msg_acc.observe_sse_text(
            MESSAGES_PATH,
            concat!(
                "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\"}}\n\n",
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"think\\nmore\"}}\n\n",
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi!\"}}\n\n",
                "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"write_file\",\"input\":{}}}\n\n",
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\": \\\"x.rs\\\", \"}}\n\n",
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\\\"content\\\": \\\"fn f() {}\\\"}\"}}\n\n",
                "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
            ),
        );
        assert_eq!(msg_acc.reasoning, "think\nmore");
        assert_eq!(msg_acc.content, "hi!");
        assert_eq!(msg_acc.tool_calls.len(), 1);
        assert_eq!(msg_acc.tool_calls[0].1.id, "toolu_1");
        assert_eq!(msg_acc.tool_calls[0].1.name, "write_file");
        assert_eq!(
            msg_acc.tool_calls[0].1.arguments,
            r#"{"path": "x.rs", "content": "fn f() {}"}"#
        );
    }

    #[test]
    fn compaction_sse_rewriter_injects_anthropic_block_and_shifts_indices() {
        let mut rw = CompactionSseRewriter::new(crate::compaction::InjectedCompaction::Anthropic {
            summary: "Compacted summary 42".into(),
        });
        let chunk = concat!(
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\"}}\n\n",
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\n",
            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
        );
        let mut seq_off = 0;
        let out = rw.rewrite_chunk(chunk.as_bytes(), &mut seq_off);
        let out_str = std::str::from_utf8(&out).unwrap();
        let blocks: Vec<Value> = out_str
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .collect();
        assert_eq!(blocks[0]["type"], "message_start");
        assert_eq!(blocks[1]["type"], "content_block_start");
        assert_eq!(blocks[1]["index"], 0);
        assert_eq!(blocks[1]["content_block"]["type"], "compaction");
        assert_eq!(blocks[2]["type"], "content_block_delta");
        assert_eq!(blocks[2]["index"], 0);
        assert_eq!(blocks[2]["delta"]["type"], "compaction_delta");
        assert_eq!(blocks[2]["delta"]["content"], "Compacted summary 42");
        assert_eq!(blocks[3]["type"], "content_block_stop");
        assert_eq!(blocks[3]["index"], 0);
        assert_eq!(blocks[4]["type"], "content_block_start");
        assert_eq!(blocks[4]["index"], 1);
        assert_eq!(blocks[5]["index"], 1);
        assert_eq!(blocks[6]["index"], 1);
        assert_eq!(blocks[7]["type"], "message_stop");
    }

    #[test]
    fn compaction_sse_rewriter_injects_responses_item_and_preserves_monotonic_seq() {
        let mut rw = CompactionSseRewriter::new(crate::compaction::InjectedCompaction::Responses {
            id: "cmp_1".into(),
            encrypted_content: "miv-compact-v1.abc".into(),
        });
        let chunk1 = concat!(
            "event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":\"r1\"}}\n\n",
            "event: response.in_progress\ndata: {\"type\":\"response.in_progress\",\"sequence_number\":1}\n\n",
            "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"sequence_number\":2,\"item\":{\"id\":\"msg_1\",\"type\":\"message\"}}\n\n"
        );
        let mut seq_off = 0;
        let out1 = rw.rewrite_chunk(chunk1.as_bytes(), &mut seq_off);
        assert_eq!(seq_off, 2);

        let chunk2_raw = concat!(
            "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"sequence_number\":3,\"item\":{\"id\":\"msg_1\",\"type\":\"message\"}}\n\n",
            "event: response.completed\ndata: {\"type\":\"response.completed\",\"sequence_number\":4,\"response\":{\"id\":\"r1\",\"output\":[{\"id\":\"msg_1\",\"type\":\"message\"}]}}\n\n"
        );
        let chunk2_pre = rewrite_sse_chunk(chunk2_raw.as_bytes(), None, false, None, seq_off).unwrap();
        let out2 = rw.rewrite_chunk(&chunk2_pre, &mut seq_off);

        let combined = format!(
            "{}{}",
            std::str::from_utf8(&out1).unwrap(),
            std::str::from_utf8(&out2).unwrap()
        );
        let events: Vec<Value> = combined
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .collect();
        let seqs: Vec<u64> = events
            .iter()
            .map(|e| e["sequence_number"].as_u64().unwrap())
            .collect();
        assert_eq!(seqs, vec![0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(events[2]["output_index"], 0);
        assert_eq!(events[2]["item"]["type"], "compaction");
        assert_eq!(events[4]["output_index"], 1);
        assert_eq!(events[5]["output_index"], 1);
        let completed_out = events[6]["response"]["output"].as_array().unwrap();
        assert_eq!(completed_out.len(), 2);
        assert_eq!(completed_out[0]["type"], "compaction");
        assert_eq!(completed_out[0]["id"], "cmp_1");
        assert_eq!(completed_out[1]["id"], "msg_1");
    }
}
