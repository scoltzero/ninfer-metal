//! Protocol-aware SSE keepalives, SSE identity/model/sequence normalization,
//! and non-streaming JSON leading-whitespace keepalives.

use std::{
    collections::VecDeque,
    future::Future,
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

fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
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

/// Rewrites SSE `data:` JSON frames for pre-minted stream IDs, duplicate
/// `"role": "assistant"` removal after initial keepalive, echoed `model`,
/// and `/v1/responses` `sequence_number` offsets.
/// Returns `None` when no rewrite is active (caller reuses original `Bytes`).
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
    let Ok(text) = std::str::from_utf8(chunk) else {
        return None;
    };
    let mut out = String::with_capacity(text.len() + 32);
    let normalized = text.replace("\r\n", "\n");
    for block in normalized.split("\n\n") {
        let trimmed = block.trim_matches('\n');
        if trimmed.is_empty() {
            continue;
        }
        let mut block_lines: Vec<String> = Vec::new();
        let mut drop_block = false;
        for line in trimmed.lines() {
            let Some(raw_data) = line.strip_prefix("data:") else {
                block_lines.push(line.to_string());
                continue;
            };
            let payload_str = raw_data.trim();
            if payload_str == "[DONE]" || !payload_str.starts_with('{') {
                block_lines.push(line.to_string());
                continue;
            }
            let Ok(mut val) = serde_json::from_str::<Value>(payload_str) else {
                block_lines.push(line.to_string());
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
            block_lines.push(format!("data: {val}"));
        }
        if drop_block || block_lines.is_empty() {
            continue;
        }
        out.push_str(&block_lines.join("\n"));
        out.push_str("\n\n");
    }
    Some(Bytes::from(out))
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
        if path != CHAT_PATH && !path.starts_with(MESSAGES_PATH) {
            return;
        }
        for line in sse_text.lines() {
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let trimmed = data.trim();
            if !trimmed.starts_with('{') {
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };
            if path == CHAT_PATH {
                let Some(delta) = v.pointer("/choices/0/delta") else {
                    continue;
                };
                if let Some(c) = delta.get("content").and_then(Value::as_str) {
                    self.content.push_str(c);
                }
                if let Some(r) = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .and_then(Value::as_str)
                {
                    self.reasoning.push_str(r);
                }
                if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                    for tc in tcs {
                        let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                        let slot = self.slot_for_index(idx);
                        if let Some(id) = tc.get("id").and_then(Value::as_str) {
                            if !id.is_empty() {
                                slot.id = id.to_string();
                            }
                        }
                        if let Some(fn_obj) = tc.get("function") {
                            if let Some(name) = fn_obj.get("name").and_then(Value::as_str) {
                                slot.name.push_str(name);
                            }
                            if let Some(args) = fn_obj.get("arguments").and_then(Value::as_str) {
                                slot.arguments.push_str(args);
                            }
                        }
                    }
                }
            } else {
                match v.get("type").and_then(Value::as_str).unwrap_or("") {
                    "content_block_start" => {
                        let blk_idx = v.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                        if let Some(cb) = v.get("content_block") {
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
                        let blk_idx = v.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                        let Some(delta) = v.get("delta") else {
                            continue;
                        };
                        match delta.get("type").and_then(Value::as_str).unwrap_or("") {
                            "text_delta" => {
                                if let Some(t) = delta.get("text").and_then(Value::as_str) {
                                    self.content.push_str(t);
                                }
                            }
                            "thinking_delta" => {
                                if let Some(t) = delta.get("thinking").and_then(Value::as_str) {
                                    self.reasoning.push_str(t);
                                }
                            }
                            "input_json_delta" => {
                                if let Some(p) = delta.get("partial_json").and_then(Value::as_str) {
                                    if let Some((_, tc_pos)) = self
                                        .anthropic_block_tool_slot
                                        .iter()
                                        .find(|(bi, _)| *bi == blk_idx)
                                        .copied()
                                    {
                                        if let Some((_, acc)) = self.tool_calls.get_mut(tc_pos) {
                                            acc.arguments.push_str(p);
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

fn format_sse_error_frame(path: &str, err_type: &str, msg: &str) -> Bytes {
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

pub async fn wrap_sse_response(
    state: Arc<GatewayAppState>,
    path: String,
    ctx: Arc<ReqCtx>,
    echo_model: Option<String>,
    display_model: String,
    mode: KeepaliveMode,
    resp: Response<Body>,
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
    let mut inner = body.into_data_stream();

    // Brief grace peek so fast pre-submit errors (`thinking_budget: -1`, context overflow,
    // unsupported sampling, 429) return real HTTP 4xx/5xx before committing 200 SSE headers,
    // while long prefills immediately flush headers + initial keepalive at <= 50ms.
    let peeked = match tokio::time::timeout(SSE_INITIAL_PEEK_GRACE, inner.next()).await {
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
    };

    let created_ts = unix_timestamp_secs();
    let mut queued: VecDeque<Bytes> = VecDeque::new();
    let mut pre_minted_id: Option<String> = None;

    match mode {
        KeepaliveMode::Off => {}
        KeepaliveMode::Comment => {
            queued.push_back(Bytes::from_static(KEEPALIVE_COMMENT));
        }
        KeepaliveMode::Chunk => {
            if path == CHAT_PATH {
                let id = format!("chatcmpl-miv-{:016x}", next_keepalive_seq());
                queued.push_back(format_chat_keepalive_chunk(&id, created_ts, &display_model, true));
                pre_minted_id = Some(id);
            } else if path == COMPLETIONS_PATH {
                let id = format!("cmpl-miv-{:016x}", next_keepalive_seq());
                queued.push_back(format_completion_keepalive_chunk(&id, created_ts, &display_model));
                pre_minted_id = Some(id);
            }
        }
    }

    let guard = SseLifecycleGuard {
        state: Arc::downgrade(&state),
        path: path.clone(),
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
        display_model: String,
        mode: KeepaliveMode,
        pre_minted_id: Option<String>,
        created_ts: u64,
        responses: ResponsesKeepaliveTracker,
        l3_acc: SseL3Accumulator,
        guard: SseLifecycleGuard,
        ended: bool,
    }

    let init = LoopState {
        inner,
        peeked,
        queued,
        state,
        ctx,
        path,
        echo_model,
        display_model,
        mode,
        pre_minted_id,
        created_ts,
        responses: ResponsesKeepaliveTracker::default(),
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
                p
            } else if st.mode == KeepaliveMode::Off {
                st.inner.next().await
            } else {
                match tokio::time::timeout(SSE_KEEPALIVE_INTERVAL, st.inner.next()).await {
                    Ok(item) => item,
                    Err(_) => {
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
                st.l3_acc.flush(&st.state, &st.ctx);
                if let Some(err) = st.ctx.error.lock().ok().and_then(|mut e| e.take()) {
                    let et = if st.path.starts_with(MESSAGES_PATH) && err.http_status >= 500 {
                        "api_error"
                    } else {
                        err.error_type.as_str()
                    };
                    return Some((Ok(format_sse_error_frame(&st.path, et, &err.message)), st));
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
            st.l3_acc.observe_sse_text(&st.path, text);
            if text.contains("[DONE]")
                || text.contains("message_stop")
                || text.contains("response.completed")
                || text.contains("response.failed")
                || text.contains("response.incomplete")
            {
                st.guard.completed = true;
                if text.contains("[DONE]") || text.contains("message_stop") {
                    st.l3_acc.flush(&st.state, &st.ctx);
                }
            }

            if st.path == RESPONSES_PATH {
                if let Some((id, model, created_at, saw_completed)) =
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
                            .is_some_and(|d| d.contains(&id));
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
                    if saw_completed
                        && st.ctx.json.get("store").and_then(Value::as_bool) != Some(false)
                    {
                        let n = st
                            .state
                            .responses_store_count
                            .fetch_add(1, Ordering::AcqRel)
                            + 1;
                        st.state.bridge.set_responses_store_count(n);
                    }
                }
            }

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

            let is_aborted = st.ctx.aborted.load(Ordering::Acquire)
                || st.guard.entry.as_ref().is_some_and(|e| {
                    e.cancelled_via_api.load(Ordering::Acquire)
                        || e.deleted.load(Ordering::Acquire)
                });
            if st.path == RESPONSES_PATH
                && is_aborted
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

            let strip_dup_role = st.path == CHAT_PATH && st.pre_minted_id.is_some();
            if let Some(rewritten) = rewrite_sse_chunk(
                &chunk,
                st.pre_minted_id.as_deref(),
                strip_dup_role,
                st.echo_model.as_deref(),
                st.responses.seq_offset,
            ) {
                if rewritten.is_empty() {
                    continue;
                }
                return Some((Ok(rewritten), st));
            }

            return Some((Ok(chunk), st));
        }
    });

    Ok(Response::from_parts(parts, Body::from_stream(adapted)))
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
            if let Ok(g) = self.ctx.stream_handle.lock() {
                if let Some(h) = g.as_ref() {
                    h.cancel();
                }
            }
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
    if mode == KeepaliveMode::Off {
        return fut.await;
    }
    let mut pinned = Box::pin(fut);
    if let Ok(resp) = tokio::time::timeout(JSON_KEEPALIVE_GRACE, &mut pinned).await {
        return resp;
    }

    let guard = JsonDisconnectGuard {
        state: Arc::downgrade(&state),
        path,
        ctx: ctx.clone(),
        completed: false,
    };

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
}
