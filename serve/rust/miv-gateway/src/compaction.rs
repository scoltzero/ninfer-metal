//! Server-side conversation compaction (`/v1/responses/compact` and shared
//! budget-aware local summarization helpers for gateway compaction workflows).

use std::{
    collections::{HashMap, HashSet},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    body::{to_bytes, Body},
    extract::{Request, State},
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::Response,
};
use bytes::Bytes;
use futures_util::stream;
use serde_json::{json, Value};
use smg::llm_tokenizer::traits::{Decoder as _, Encoder as _};

use crate::{
    compat,
    error_json::{json_status_response, openai_error_response},
    ffi::{
        MivRequestStatsOut, StructuredError, MIV_EVENT_ABORTED, MIV_EVENT_FAILED,
        MIV_EVENT_FINISHED, MIV_EVENT_TOKENS,
    },
    inference::{
        finalize_responses_history, miv_error_response, prefetch_and_inherit_responses_chain,
        preprocess_markitdown_files, resolve_or_wake_model, responses_input_to_messages,
        ChatParams, StoredChainEntries, CHAT_PATH, MAX_INFERENCE_BODY_BYTES, MESSAGES_PATH,
        RESPONSES_PATH,
    },
    scheduler::strip_reasoning_output,
    server::GatewayAppState,
};

static NEXT_COMPACT_SEQ: AtomicU64 = AtomicU64::new(1);

const DEFAULT_COMPACTION_SYSTEM_PROMPT: &str = "\
You are a conversation compaction assistant. Produce a concise, high-signal handoff summary of the conversation so work can continue seamlessly without the raw prior transcript.\n\
Preserve:\n\
1. The user's core goal, requirements, and explicit constraints.\n\
2. Completed work, key file paths, symbols, commands, and verified outcomes.\n\
3. Important design decisions, caveats, and unresolved errors or blockers.\n\
4. The exact immediate next steps.\n\
Output ONLY the handoff summary itself without preamble or meta-commentary.";

const COMPACTION_TRIGGER_USER_PROMPT: &str =
    "Summarize the conversation above into a concise, complete handoff summary so work can resume seamlessly without the earlier transcript.";

const MINIMAL_SYSTEM_PROMPT: &str = "Summarize concisely.";
const MINIMAL_TRIGGER_PROMPT: &str = "Summarize.";

pub struct CompactionRequest {
    pub resolved_model_id: String,
    pub messages: Vec<Value>,
    pub custom_instructions: Option<String>,
    pub headers: HeaderMap,
    pub max_context: usize,
}

#[derive(Debug, Clone)]
pub struct CompactionOutcome {
    pub summary: String,
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
}

#[derive(Clone, Debug)]
pub enum InjectedCompaction {
    Anthropic {
        summary: String,
    },
    Responses {
        id: String,
        encrypted_content: String,
    },
}

pub enum ContextManagementAction {
    Continue {
        mutated: bool,
        injected: Option<InjectedCompaction>,
        cleared_responses_chain: bool,
    },
    EarlyResponse(Response<Body>),
}

pub(crate) fn compute_summary_reserve(max_context: usize) -> usize {
    if max_context == 0 {
        return 2048;
    }
    (max_context / 4)
        .clamp(16, 4096)
        .min(max_context.saturating_sub(16).max(1))
}

fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn next_id(prefix: &str) -> String {
    let ts = unix_timestamp_secs();
    let seq = NEXT_COMPACT_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}_{ts}_{seq}")
}

fn floor_char_boundary(s: &str, max_bytes: usize) -> usize {
    if max_bytes >= s.len() {
        return s.len();
    }
    let mut idx = max_bytes;
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary(s: &str, start_bytes: usize) -> usize {
    if start_bytes >= s.len() {
        return s.len();
    }
    let mut idx = start_bytes;
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

fn truncate_middle_chars(s: &str, max_chars: usize) -> String {
    let char_count = s.chars().count();
    if char_count <= max_chars {
        return s.to_string();
    }
    if max_chars <= 24 {
        let end = s
            .char_indices()
            .nth(max_chars)
            .map_or(s.len(), |(i, _)| i);
        return s[..end].to_string();
    }
    let marker = "\n...[truncated]...\n";
    let keep = max_chars.saturating_sub(marker.chars().count()).max(8);
    let head_chars = keep / 2;
    let tail_chars = keep - head_chars;
    let head_end = s
        .char_indices()
        .nth(head_chars)
        .map_or(s.len(), |(i, _)| i);
    let tail_start = s
        .char_indices()
        .nth(char_count.saturating_sub(tail_chars))
        .map_or(0, |(i, _)| i);
    format!(
        "{}{marker}{}",
        &s[..floor_char_boundary(s, head_end)],
        &s[ceil_char_boundary(s, tail_start)..]
    )
}

fn flatten_content_to_text(content: &Value) -> String {
    match content {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Array(parts) => {
            let mut lines = Vec::new();
            for part in parts {
                if matches!(
                    part.get("type").and_then(Value::as_str),
                    Some("input_image" | "image_url" | "image" | "input_file" | "file")
                ) {
                    lines.push("[attachment]".to_string());
                } else if let Some(text) = part
                    .get("text")
                    .or_else(|| part.get("refusal"))
                    .or_else(|| part.get("thinking"))
                    .and_then(Value::as_str)
                {
                    if !text.is_empty() {
                        lines.push(text.to_string());
                    }
                }
            }
            lines.join("\n")
        }
        Value::Object(_) => content.to_string(),
        other => other.to_string(),
    }
}

pub(crate) fn build_compaction_chat_messages(
    history: &[Value],
    custom_instructions: Option<&str>,
) -> Vec<Value> {
    let sys_prompt = match custom_instructions.map(str::trim).filter(|s| !s.is_empty()) {
        Some(custom) => format!(
            "{DEFAULT_COMPACTION_SYSTEM_PROMPT}\n\nAdditional caller instructions:\n{custom}"
        ),
        None => DEFAULT_COMPACTION_SYSTEM_PROMPT.to_string(),
    };

    let mut out = Vec::with_capacity(history.len() + 2);
    out.push(json!({
        "role": "system",
        "content": sys_prompt,
    }));

    for msg in history {
        let Some(obj) = msg.as_object() else {
            continue;
        };
        let role = obj.get("role").and_then(Value::as_str).unwrap_or("user");
        let text = obj
            .get("content")
            .map(flatten_content_to_text)
            .unwrap_or_default();
        let reasoning = obj
            .get("reasoning_content")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty());
        let tool_calls = obj
            .get("tool_calls")
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty());

        match role {
            "system" | "developer" => {
                if !text.trim().is_empty() {
                    out.push(json!({
                        "role": "user",
                        "content": format!("[Instruction context]\n{text}"),
                    }));
                }
            }
            "tool" => {
                let mut m = json!({
                    "role": "tool",
                    "content": text,
                });
                if let Some(id) = obj.get("tool_call_id").and_then(Value::as_str) {
                    m["tool_call_id"] = Value::String(id.to_string());
                }
                out.push(m);
            }
            "assistant" => {
                if text.trim().is_empty() && reasoning.is_none() && tool_calls.is_none() {
                    continue;
                }
                let mut m = serde_json::Map::new();
                m.insert("role".into(), json!("assistant"));
                m.insert(
                    "content".into(),
                    if text.is_empty() && tool_calls.is_some() {
                        Value::Null
                    } else {
                        Value::String(text)
                    },
                );
                if let Some(r) = reasoning {
                    m.insert("reasoning_content".into(), Value::String(r.to_string()));
                }
                if let Some(tcs) = tool_calls {
                    m.insert("tool_calls".into(), Value::Array(tcs.clone()));
                }
                out.push(Value::Object(m));
            }
            other => {
                if !text.trim().is_empty() {
                    out.push(json!({
                        "role": other,
                        "content": text,
                    }));
                }
            }
        }
    }

    out.push(json!({
        "role": "user",
        "content": COMPACTION_TRIGGER_USER_PROMPT,
    }));
    out
}

fn truncate_message_content(msg: &mut Value, max_chars: usize) -> bool {
    let mut changed = false;
    if let Some(s) = msg.get("content").and_then(Value::as_str) {
        if s.chars().count() > max_chars {
            msg["content"] = Value::String(truncate_middle_chars(s, max_chars));
            changed = true;
        }
    }
    if let Some(r) = msg.get("reasoning_content").and_then(Value::as_str) {
        if r.chars().count() > max_chars {
            msg["reasoning_content"] = Value::String(truncate_middle_chars(r, max_chars));
            changed = true;
        }
    }
    if let Some(tcs) = msg.get_mut("tool_calls").and_then(Value::as_array_mut) {
        for tc in tcs {
            if let Some(args) = tc
                .pointer("/function/arguments")
                .and_then(Value::as_str)
            {
                if args.chars().count() > max_chars {
                    let clipped = json!({
                        "_truncated_args": truncate_middle_chars(args, max_chars)
                    })
                    .to_string();
                    if let Some(f) = tc.get_mut("function").and_then(Value::as_object_mut) {
                        f.insert("arguments".into(), Value::String(clipped));
                        changed = true;
                    }
                }
            }
        }
    }
    changed
}

fn is_compacted_anchor(msg: &Value) -> bool {
    msg.get("content")
        .and_then(Value::as_str)
        .is_some_and(|s| s.starts_with("[Compacted context]"))
}

pub(crate) fn fit_messages_to_budget<F>(
    mut messages: Vec<Value>,
    budget_tokens: usize,
    mut measure: F,
) -> Vec<Value>
where
    F: FnMut(&[Value]) -> usize,
{
    if messages.is_empty() || measure(&messages) <= budget_tokens {
        return messages;
    }

    let has_system = messages
        .first()
        .and_then(|m| m.get("role"))
        .and_then(Value::as_str)
        == Some("system");
    let body_start = usize::from(has_system);
    let body_end = messages.len().saturating_sub(1); // last element is trigger user message

    // Stage 1: Progressively truncate tool outputs first, then older turns.
    for &cap in &[1600usize, 600, 200, 80] {
        let mut mutated = false;
        for msg in messages[body_start..body_end].iter_mut() {
            if msg.get("role").and_then(Value::as_str) == Some("tool") {
                mutated |= truncate_message_content(msg, cap);
            }
        }
        if mutated && measure(&messages) <= budget_tokens {
            return messages;
        }

        let mut other_mutated = false;
        let last_body_idx = body_end.saturating_sub(1);
        for (offset, msg) in messages[body_start..body_end].iter_mut().enumerate() {
            let idx = body_start + offset;
            if cap >= 600 && idx == last_body_idx {
                continue;
            }
            if msg.get("role").and_then(Value::as_str) != Some("tool") {
                other_mutated |= truncate_message_content(msg, cap);
            }
        }
        if other_mutated && measure(&messages) <= budget_tokens {
            return messages;
        }
    }

    // Stage 2: Fold oldest middle turns while keeping an anchor (last compacted
    // summary or first user turn) and the most recent context tail.
    if body_end > body_start + 1 {
        let sys_msg = has_system.then(|| messages[0].clone());
        let trigger_msg = messages.last().cloned().unwrap();
        let mut body: Vec<Value> = messages[body_start..body_end].to_vec();

        let anchor_rel = body
            .iter()
            .rposition(is_compacted_anchor)
            .or_else(|| {
                body.iter()
                    .position(|m| m.get("role").and_then(Value::as_str) == Some("user"))
            })
            .unwrap_or(0);
        let anchor_msg = body.remove(anchor_rel);

        let mut omitted = false;
        let build_candidate = |sys: &Option<Value>,
                               anc: &Value,
                               omit: bool,
                               tail: &[Value],
                               trig: &Value| {
            let mut v = Vec::with_capacity(4 + tail.len());
            if let Some(s) = sys {
                v.push(s.clone());
            }
            v.push(anc.clone());
            if omit {
                v.push(json!({
                    "role": "user",
                    "content": "[... earlier turns omitted for compaction ...]"
                }));
            }
            v.extend(tail.iter().cloned());
            v.push(trig.clone());
            v
        };

        while !body.is_empty() {
            let cand = build_candidate(&sys_msg, &anchor_msg, omitted, &body, &trigger_msg);
            if measure(&cand) <= budget_tokens {
                return cand;
            }
            if body.len() == 1 && omitted {
                let cand_no_omit = build_candidate(&sys_msg, &anchor_msg, false, &body, &trigger_msg);
                if measure(&cand_no_omit) <= budget_tokens {
                    return cand_no_omit;
                }
            }
            let drop_n = if body.len() > 16 { body.len() / 2 } else { 1 };
            body.drain(0..drop_n);
            omitted = true;
        }

        let cand = build_candidate(&sys_msg, &anchor_msg, omitted, &[], &trigger_msg);
        if measure(&cand) <= budget_tokens {
            return cand;
        }
        messages = build_candidate(&sys_msg, &anchor_msg, false, &[], &trigger_msg);
        if measure(&messages) <= budget_tokens {
            return messages;
        }
    }

    // Stage 3: Hard clip remaining oversized messages & shrink boilerplate if needed
    // for ultra-small context windows (never fail with context_length_exceeded).
    for _ in 0..12 {
        if measure(&messages) <= budget_tokens {
            return messages;
        }
        let end = messages.len().saturating_sub(1);
        let mut longest: Option<(usize, usize)> = None;
        for (idx, msg) in messages[body_start..end].iter().enumerate() {
            let abs = body_start + idx;
            let len = msg
                .get("content")
                .and_then(Value::as_str)
                .map_or(0, |s| s.chars().count());
            if len > 24 && longest.is_none_or(|(_, best)| len > best) {
                longest = Some((abs, len));
            }
        }
        if let Some((idx, len)) = longest {
            truncate_message_content(&mut messages[idx], (len / 2).max(16));
            continue;
        }
        if has_system
            && messages[0]
                .get("content")
                .and_then(Value::as_str)
                .is_some_and(|s| s.len() > MINIMAL_SYSTEM_PROMPT.len())
        {
            messages[0]["content"] = Value::String(MINIMAL_SYSTEM_PROMPT.to_string());
            continue;
        }
        if let Some(last) = messages.last_mut() {
            if last
                .get("content")
                .and_then(Value::as_str)
                .is_some_and(|s| s.len() > MINIMAL_TRIGGER_PROMPT.len())
            {
                last["content"] = Value::String(MINIMAL_TRIGGER_PROMPT.to_string());
                continue;
            }
        }
        if messages.len() > body_start + 1 {
            messages.remove(body_start);
            continue;
        }
        break;
    }

    messages
}

fn build_chat_body_bytes(
    resolved_model_id: &str,
    messages: &[Value],
    max_tokens: usize,
) -> Bytes {
    let val = json!({
        "model": resolved_model_id,
        "messages": messages,
        "max_tokens": max_tokens.max(1),
        "temperature": 0.0,
        "stream": false,
        "chat_template_kwargs": { "enable_thinking": false },
    });
    Bytes::from(serde_json::to_vec(&val).unwrap_or_default())
}

fn build_compact_headers(source: &HeaderMap) -> HeaderMap {
    let mut headers = source.clone();
    headers.remove(header::CONTENT_LENGTH);
    headers.insert("x-openai-subagent", HeaderValue::from_static("compact"));
    headers
}

pub async fn run_local_compaction(
    state: &Arc<GatewayAppState>,
    req: CompactionRequest,
) -> Result<CompactionOutcome, StructuredError> {
    let summary_reserve = compute_summary_reserve(req.max_context);
    let input_budget = if req.max_context > 0 {
        req.max_context.saturating_sub(summary_reserve).max(16)
    } else {
        usize::MAX
    };

    let initial_messages =
        build_compaction_chat_messages(&req.messages, req.custom_instructions.as_deref());
    let compact_headers = build_compact_headers(&req.headers);
    let model_id = req.resolved_model_id.clone();

    let (prepared, stream) = {
        let st = state.clone();
        let headers_for_task = compact_headers;
        let mid = model_id.clone();
        tokio::task::spawn_blocking(move || {
            let trimmed_messages = if input_budget < usize::MAX {
                fit_messages_to_budget(initial_messages, input_budget, |candidate| {
                    let body_bytes = build_chat_body_bytes(&mid, candidate, summary_reserve);
                    let body_json = json!({"model": &mid});
                    let Some(params) = ChatParams::from_request(
                        CHAT_PATH,
                        &headers_for_task,
                        &body_bytes,
                        &body_json,
                        false,
                        None,
                    ) else {
                        return usize::MAX;
                    };
                    params
                        .with_c(|p| st.bridge.prepare_chat_only(p))
                        .map_or(usize::MAX, |prep| prep.prompt_tokens_len)
                })
            } else {
                initial_messages
            };

            let final_body = build_chat_body_bytes(&mid, &trimmed_messages, summary_reserve);
            let body_json = json!({"model": &mid});
            let params = ChatParams::from_request(
                CHAT_PATH,
                &headers_for_task,
                &final_body,
                &body_json,
                false,
                None,
            )
            .ok_or_else(StructuredError::internal)?;
            params.with_c(|p| st.bridge.submit_chat(p, None))
        })
        .await
        .map_err(|_| StructuredError::internal())??
    };

    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    if !stream.start_push(tx) {
        return Err(StructuredError::internal());
    }

    let mut emitted_ids: Vec<i32> = Vec::new();
    let mut final_stats: Option<MivRequestStatsOut> = None;
    while let Some(ev) = rx.recv().await {
        match ev.kind {
            MIV_EVENT_TOKENS => emitted_ids.extend_from_slice(&ev.tokens),
            MIV_EVENT_FINISHED => {
                final_stats = ev.stats;
                break;
            }
            MIV_EVENT_FAILED => {
                return Err(StructuredError {
                    http_status: 500,
                    error_type: "server_error".into(),
                    error_code: "compaction_failed".into(),
                    error_param: String::new(),
                    message: if ev.error.is_empty() {
                        "compaction generation failed".into()
                    } else {
                        ev.error
                    },
                    retry_after_1s: false,
                });
            }
            MIV_EVENT_ABORTED => {
                return Err(StructuredError {
                    http_status: 499,
                    error_type: "server_error".into(),
                    error_code: "compaction_aborted".into(),
                    error_param: String::new(),
                    message: "compaction request aborted".into(),
                    retry_after_1s: false,
                });
            }
            _ => {}
        }
    }
    drop(stream);

    let plane = state.plane().ok_or_else(StructuredError::internal)?;
    let tokenizer = plane
        .tokenizer_for(&req.resolved_model_id)
        .await
        .ok_or_else(StructuredError::internal)?;

    let u32_ids: Vec<u32> = emitted_ids
        .iter()
        .filter_map(|&id| u32::try_from(id).ok())
        .collect();
    let raw_text = tokenizer.decode(&u32_ids, true).unwrap_or_default();
    let (normal, reasoning) = strip_reasoning_output(&raw_text, prepared.prompt_opens_think);

    let summary = if !normal.trim().is_empty() {
        normal.trim().to_string()
    } else if !reasoning.trim().is_empty() {
        reasoning.trim().to_string()
    } else {
        "Conversation history compacted.".to_string()
    };

    let input_tokens = prepared.prompt_tokens_len as u64;
    let cached_tokens = final_stats
        .map_or(0, |s| s.prefix_restored_tokens)
        .min(input_tokens);
    let output_tokens = emitted_ids.len() as u64;
    let reasoning_tokens = if reasoning.trim().is_empty() {
        0
    } else {
        tokenizer
            .encode(&reasoning, false)
            .map(|e| e.token_ids().len() as u64)
            .unwrap_or(0)
            .min(output_tokens)
    };

    Ok(CompactionOutcome {
        summary,
        input_tokens,
        cached_tokens,
        output_tokens,
        reasoning_tokens,
    })
}

/// `POST /v1/responses/compact`: OpenAI Responses remote compaction endpoint.
pub async fn handle_compact_response(
    State(state): State<Arc<GatewayAppState>>,
    req: Request,
) -> Response<Body> {
    let (parts, body) = req.into_parts();
    let Ok(raw) = to_bytes(body, MAX_INFERENCE_BODY_BYTES).await else {
        return openai_error_response(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Request body too large",
            "invalid_request_error",
            Some("payload_too_large"),
            None,
        );
    };
    let mut json: Value = match serde_json::from_slice::<Value>(&raw) {
        Ok(v) if v.is_object() => v,
        _ => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "Request body must be a JSON object",
                "invalid_request_error",
                Some("invalid_json"),
                None,
            );
        }
    };

    state.sync_models().await;

    let requested = json
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let resolved_model_id =
        match resolve_or_wake_model(&state, &requested, RESPONSES_PATH, &parts.headers).await {
            Ok(id) => {
                json["model"] = Value::String(id.clone());
                id
            }
            Err(err) => return miv_error_response(RESPONSES_PATH, &err),
        };

    let has_input = json.get("input").is_some_and(|v| !v.is_null());
    let has_prev = json
        .get("previous_response_id")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.is_empty());
    let has_conv = json.get("conversation").is_some_and(|v| !v.is_null());
    if !has_input && !has_prev && !has_conv {
        return openai_error_response(
            StatusCode::BAD_REQUEST,
            "One of `input`, `previous_response_id`, or `conversation` is required",
            "invalid_request_error",
            Some("missing_input"),
            Some("input"),
        );
    }

    if let Err(err_resp) = preprocess_markitdown_files(&state, RESPONSES_PATH, &mut json).await {
        return err_resp;
    }

    let prefetched_chain = match prefetch_and_inherit_responses_chain(&state, &mut json).await {
        Ok((chain_opt, _)) => chain_opt,
        Err(err) => return miv_error_response(RESPONSES_PATH, &err),
    };

    if let Err(err) = compat::normalize(RESPONSES_PATH, &mut json) {
        return miv_error_response(RESPONSES_PATH, &err);
    }

    let history_json = match finalize_responses_history(&state, &json, prefetched_chain.as_ref()).await {
        Ok(Some(s)) => serde_json::from_str::<Value>(&s).unwrap_or_else(|_| json!([])),
        Ok(None) => responses_input_to_messages(json.get("input").unwrap_or(&Value::Null)),
        Err(err) => return miv_error_response(RESPONSES_PATH, &err),
    };
    let history = history_json.as_array().cloned().unwrap_or_default();

    let custom_instructions = json
        .get("instructions")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let max_context = state.model_max_context(&resolved_model_id);

    let outcome = match run_local_compaction(
        &state,
        CompactionRequest {
            resolved_model_id,
            messages: history,
            custom_instructions,
            headers: parts.headers,
            max_context,
        },
    )
    .await
    {
        Ok(o) => o,
        Err(err) => return miv_error_response(RESPONSES_PATH, &err),
    };

    let encrypted_content = compat::encode_miv_compaction_blob(&outcome.summary);
    let payload = json!({
        "id": next_id("resp_cmp"),
        "object": "response.compaction",
        "created_at": unix_timestamp_secs(),
        "output": [
            {
                "id": next_id("cmp"),
                "type": "compaction",
                "encrypted_content": encrypted_content,
            }
        ],
        "usage": {
            "input_tokens": outcome.input_tokens,
            "input_tokens_details": {
                "cached_tokens": outcome.cached_tokens,
            },
            "output_tokens": outcome.output_tokens,
            "output_tokens_details": {
                "reasoning_tokens": outcome.reasoning_tokens,
            },
            "total_tokens": outcome.input_tokens + outcome.output_tokens,
        }
    });

    json_status_response(StatusCode::OK, &payload)
}

// ---------------------------------------------------------------------------
// Anthropic `context_management.edits` & Responses in-band `context_management`
// ---------------------------------------------------------------------------

const CLEARED_TOOL_RESULT_TEXT: &str = "[Tool result cleared by context_management]";

pub(crate) fn apply_anthropic_clear_tool_uses(
    messages: &mut [Value],
    edit: &Value,
    current_tokens: Option<usize>,
) -> bool {
    let trigger_type = edit
        .pointer("/trigger/type")
        .and_then(Value::as_str)
        .unwrap_or("input_tokens");
    let trigger_val = edit
        .pointer("/trigger/value")
        .and_then(Value::as_u64)
        .map(|v| v as usize);

    let mut tool_use_names: HashMap<String, String> = HashMap::new();
    let mut all_tool_results: Vec<(usize, usize, String)> = Vec::new();
    for (i, msg) in messages.iter().enumerate() {
        let Some(parts) = msg.get("content").and_then(Value::as_array) else {
            continue;
        };
        for (j, part) in parts.iter().enumerate() {
            match part.get("type").and_then(Value::as_str) {
                Some("tool_use") => {
                    if let (Some(id), Some(name)) = (
                        part.get("id").and_then(Value::as_str),
                        part.get("name").and_then(Value::as_str),
                    ) {
                        tool_use_names.insert(id.to_string(), name.to_string());
                    }
                }
                Some("tool_result") => {
                    let tuid = part
                        .get("tool_use_id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    all_tool_results.push((i, j, tuid));
                }
                _ => {}
            }
        }
    }

    let triggered = if trigger_type == "tool_uses" {
        all_tool_results.len() >= trigger_val.unwrap_or(5)
    } else {
        current_tokens.is_some_and(|t| t >= trigger_val.unwrap_or(100_000))
    };
    if !triggered {
        return false;
    }

    let exclude_tools: HashSet<&str> = edit
        .get("exclude_tools")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let clearable: Vec<(usize, usize, String)> = all_tool_results
        .into_iter()
        .filter(|(_, _, tuid)| {
            tool_use_names
                .get(tuid)
                .is_none_or(|name| !exclude_tools.contains(name.as_str()))
        })
        .collect();

    let keep_n = edit
        .pointer("/keep/value")
        .and_then(Value::as_u64)
        .unwrap_or(3) as usize;
    if clearable.len() <= keep_n {
        return false;
    }

    let clear_end = clearable.len() - keep_n;
    let clear_tool_inputs = edit
        .get("clear_tool_inputs")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut cleared_ids: HashSet<String> = HashSet::new();
    let mut mutated = false;

    for (msg_idx, part_idx, tuid) in &clearable[..clear_end] {
        if let Some(part) = messages[*msg_idx]
            .get_mut("content")
            .and_then(Value::as_array_mut)
            .and_then(|arr| arr.get_mut(*part_idx))
        {
            let already = part.get("content").and_then(Value::as_str) == Some(CLEARED_TOOL_RESULT_TEXT);
            if !already {
                part["content"] = Value::String(CLEARED_TOOL_RESULT_TEXT.to_string());
                mutated = true;
            }
            if clear_tool_inputs && !tuid.is_empty() {
                cleared_ids.insert(tuid.clone());
            }
        }
    }

    if clear_tool_inputs && !cleared_ids.is_empty() {
        for msg in messages.iter_mut() {
            let Some(parts) = msg.get_mut("content").and_then(Value::as_array_mut) else {
                continue;
            };
            for part in parts.iter_mut() {
                if part.get("type").and_then(Value::as_str) == Some("tool_use")
                    && part
                        .get("id")
                        .and_then(Value::as_str)
                        .is_some_and(|id| cleared_ids.contains(id))
                    && part.get("input") != Some(&json!({}))
                {
                    part["input"] = json!({});
                    mutated = true;
                }
            }
        }
    }

    mutated
}

pub(crate) fn apply_anthropic_clear_thinking(messages: &mut [Value], edit: &Value) -> bool {
    if edit.get("keep").and_then(Value::as_str) == Some("all") {
        return false;
    }
    let keep_turns = edit
        .pointer("/keep/value")
        .and_then(Value::as_u64)
        .unwrap_or(1) as usize;

    let mut thinking_msg_indices: Vec<usize> = Vec::new();
    for (i, msg) in messages.iter().enumerate() {
        if msg.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let has_thinking = msg
            .get("content")
            .and_then(Value::as_array)
            .is_some_and(|parts| {
                parts.iter().any(|p| {
                    matches!(
                        p.get("type").and_then(Value::as_str),
                        Some("thinking" | "redacted_thinking")
                    )
                })
            });
        if has_thinking {
            thinking_msg_indices.push(i);
        }
    }

    if thinking_msg_indices.len() <= keep_turns {
        return false;
    }

    let clear_end = thinking_msg_indices.len() - keep_turns;
    let mut mutated = false;
    for &idx in &thinking_msg_indices[..clear_end] {
        if let Some(parts) = messages[idx].get_mut("content").and_then(Value::as_array_mut) {
            let before = parts.len();
            parts.retain(|p| {
                !matches!(
                    p.get("type").and_then(Value::as_str),
                    Some("thinking" | "redacted_thinking")
                )
            });
            if parts.len() != before {
                if parts.is_empty() {
                    parts.push(json!({"type": "text", "text": ""}));
                }
                mutated = true;
            }
        }
    }

    mutated
}

fn anthropic_messages_to_compaction_history(json: &Value) -> Vec<Value> {
    let mut out = Vec::new();
    let Some(messages) = json.get("messages").and_then(Value::as_array) else {
        return out;
    };
    for msg in messages {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
        let content = msg.get("content").unwrap_or(&Value::Null);
        match content {
            Value::String(s) => {
                if !s.trim().is_empty() {
                    out.push(json!({"role": role, "content": s}));
                }
            }
            Value::Array(parts) => {
                if role == "assistant" {
                    let mut text_parts = Vec::new();
                    let mut tool_calls = Vec::new();
                    for part in parts {
                        match part.get("type").and_then(Value::as_str).unwrap_or("") {
                            "text" => {
                                if let Some(t) = part.get("text").and_then(Value::as_str) {
                                    if !t.trim().is_empty() {
                                        text_parts.push(t.to_string());
                                    }
                                }
                            }
                            "tool_use" => {
                                let id = part.get("id").and_then(Value::as_str).unwrap_or("");
                                let name = part.get("name").and_then(Value::as_str).unwrap_or("");
                                let args = part
                                    .get("input")
                                    .map(|v| v.to_string())
                                    .unwrap_or_else(|| "{}".to_string());
                                tool_calls.push(json!({
                                    "id": id,
                                    "type": "function",
                                    "function": {"name": name, "arguments": args},
                                }));
                            }
                            _ => {}
                        }
                    }
                    if !text_parts.is_empty() || !tool_calls.is_empty() {
                        let mut m = serde_json::Map::new();
                        m.insert("role".into(), json!("assistant"));
                        m.insert(
                            "content".into(),
                            if text_parts.is_empty() {
                                Value::Null
                            } else {
                                Value::String(text_parts.join("\n"))
                            },
                        );
                        if !tool_calls.is_empty() {
                            m.insert("tool_calls".into(), Value::Array(tool_calls));
                        }
                        out.push(Value::Object(m));
                    }
                } else {
                    let mut text_parts = Vec::new();
                    let mut tool_msgs = Vec::new();
                    for part in parts {
                        match part.get("type").and_then(Value::as_str).unwrap_or("") {
                            "tool_result" => {
                                let tuid = part
                                    .get("tool_use_id")
                                    .and_then(Value::as_str)
                                    .unwrap_or("");
                                let res_text = part
                                    .get("content")
                                    .map(flatten_content_to_text)
                                    .unwrap_or_default();
                                tool_msgs.push(json!({
                                    "role": "tool",
                                    "tool_call_id": tuid,
                                    "content": res_text,
                                }));
                            }
                            "image" | "document" => {
                                text_parts.push("[attachment]".to_string());
                            }
                            _ => {
                                if let Some(t) = part.get("text").and_then(Value::as_str) {
                                    if !t.trim().is_empty() {
                                        text_parts.push(t.to_string());
                                    }
                                }
                            }
                        }
                    }
                    out.extend(tool_msgs);
                    if !text_parts.is_empty() {
                        out.push(json!({
                            "role": role,
                            "content": text_parts.join("\n"),
                        }));
                    }
                }
            }
            _ => {}
        }
    }
    out
}

fn trailing_plain_user_text(messages: &[Value]) -> Option<String> {
    let last = messages.last()?;
    if last.get("role").and_then(Value::as_str) != Some("user") {
        return None;
    }
    match last.get("content") {
        Some(Value::String(s)) => (!s.trim().is_empty()).then(|| s.clone()),
        Some(Value::Array(parts)) => {
            if parts
                .iter()
                .any(|p| p.get("type").and_then(Value::as_str) == Some("tool_result"))
            {
                return None;
            }
            let text = flatten_content_to_text(&Value::Array(parts.clone()));
            (!text.trim().is_empty()).then_some(text)
        }
        _ => None,
    }
}

async fn measure_prompt_tokens(
    state: &Arc<GatewayAppState>,
    path: &str,
    headers: &HeaderMap,
    json: &Value,
    resolved_messages_json: Option<String>,
) -> Option<usize> {
    let body_bytes = Bytes::from(serde_json::to_vec(json).unwrap_or_default());
    let params = ChatParams::from_request(
        path,
        headers,
        &body_bytes,
        json,
        false,
        resolved_messages_json.as_deref(),
    )?;
    let st = state.clone();
    tokio::task::spawn_blocking(move || params.with_c(|p| st.bridge.prepare_chat_only(p)))
        .await
        .ok()?
        .ok()
        .map(|prep| prep.prompt_tokens_len)
}

fn build_anthropic_paused_compaction_response(
    display_model: &str,
    outcome: &CompactionOutcome,
    is_stream: bool,
) -> Response<Body> {
    let msg_id = next_id("msg_cmp");
    if !is_stream {
        let payload = json!({
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": display_model,
            "content": [
                {
                    "type": "compaction",
                    "content": outcome.summary,
                }
            ],
            "stop_reason": "compaction",
            "stop_sequence": Value::Null,
            "usage": {
                "input_tokens": outcome.input_tokens,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": outcome.cached_tokens,
                "output_tokens": outcome.output_tokens,
            }
        });
        return json_status_response(StatusCode::OK, &payload);
    }

    let events = vec![
        format!(
            "event: message_start\ndata: {}\n\n",
            json!({
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": display_model,
                    "stop_reason": Value::Null,
                    "stop_sequence": Value::Null,
                    "usage": {
                        "input_tokens": outcome.input_tokens,
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": outcome.cached_tokens,
                        "output_tokens": 0,
                    }
                }
            })
        ),
        format!(
            "event: content_block_start\ndata: {}\n\n",
            json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "compaction", "content": ""}
            })
        ),
        format!(
            "event: content_block_delta\ndata: {}\n\n",
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "compaction_delta", "content": outcome.summary}
            })
        ),
        format!(
            "event: content_block_stop\ndata: {}\n\n",
            json!({"type": "content_block_stop", "index": 0})
        ),
        format!(
            "event: message_delta\ndata: {}\n\n",
            json!({
                "type": "message_delta",
                "delta": {"stop_reason": "compaction", "stop_sequence": Value::Null},
                "usage": {"output_tokens": outcome.output_tokens}
            })
        ),
        format!(
            "event: message_stop\ndata: {}\n\n",
            json!({"type": "message_stop"})
        ),
    ];

    let body_stream = stream::iter(
        events
            .into_iter()
            .map(|e| Ok::<Bytes, axum::Error>(Bytes::from(e))),
    );
    let mut resp = Response::new(Body::from_stream(body_stream));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    resp.headers_mut().insert(
        header::HeaderName::from_static("x-accel-buffering"),
        HeaderValue::from_static("no"),
    );
    resp
}

pub async fn apply_anthropic_context_management(
    state: &Arc<GatewayAppState>,
    headers: &HeaderMap,
    json: &mut Value,
    resolved_model_id: &str,
    display_model: &str,
    is_stream: bool,
) -> Result<ContextManagementAction, StructuredError> {
    let Some(edits) = json
        .pointer("/context_management/edits")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .cloned()
    else {
        return Ok(ContextManagementAction::Continue {
            mutated: false,
            injected: None,
            cleared_responses_chain: false,
        });
    };

    let mut mutated = false;
    let mut cached_tokens: Option<usize> = None;

    for edit in &edits {
        let edit_type = edit.get("type").and_then(Value::as_str).unwrap_or("");
        if edit_type.starts_with("clear_tool_uses") {
            let need_tokens = edit
                .pointer("/trigger/type")
                .and_then(Value::as_str)
                .unwrap_or("input_tokens")
                != "tool_uses";
            if need_tokens && cached_tokens.is_none() {
                cached_tokens =
                    measure_prompt_tokens(state, MESSAGES_PATH, headers, json, None).await;
            }
            let did = json
                .get_mut("messages")
                .and_then(Value::as_array_mut)
                .is_some_and(|msgs| apply_anthropic_clear_tool_uses(msgs, edit, cached_tokens));
            if did {
                mutated = true;
                cached_tokens = None;
            }
        } else if edit_type.starts_with("clear_thinking") {
            let did = json
                .get_mut("messages")
                .and_then(Value::as_array_mut)
                .is_some_and(|msgs| apply_anthropic_clear_thinking(msgs, edit));
            if did {
                mutated = true;
                cached_tokens = None;
            }
        } else if edit_type.starts_with("compact") {
            let max_context = state.model_max_context(resolved_model_id);
            let default_threshold = if max_context > 0 {
                150_000usize.min((max_context * 85) / 100).max(16)
            } else {
                150_000usize
            };
            let trigger_val = edit
                .pointer("/trigger/value")
                .and_then(Value::as_u64)
                .map_or(default_threshold, |v| v as usize);

            if cached_tokens.is_none() {
                cached_tokens =
                    measure_prompt_tokens(state, MESSAGES_PATH, headers, json, None).await;
            }
            if cached_tokens.is_none_or(|t| t < trigger_val) {
                continue;
            }

            let history = anthropic_messages_to_compaction_history(json);
            if history.is_empty() {
                continue;
            }
            let custom_instructions = edit
                .get("instructions")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);

            let outcome = run_local_compaction(
                state,
                CompactionRequest {
                    resolved_model_id: resolved_model_id.to_string(),
                    messages: history,
                    custom_instructions,
                    headers: headers.clone(),
                    max_context,
                },
            )
            .await?;

            let pause = edit
                .get("pause_after_compaction")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if pause {
                return Ok(ContextManagementAction::EarlyResponse(
                    build_anthropic_paused_compaction_response(display_model, &outcome, is_stream),
                ));
            }

            let keep_last_text = json
                .get("messages")
                .and_then(Value::as_array)
                .and_then(|msgs| trailing_plain_user_text(msgs))
                .filter(|t| t.chars().count() <= max_context.max(4096));

            let mut rebuilt = Vec::with_capacity(2);
            if let Some(last_text) = keep_last_text {
                rebuilt.push(json!({
                    "role": "user",
                    "content": [{"type": "text", "text": format!("[Compacted context]\n{}", outcome.summary)}],
                }));
                rebuilt.push(json!({
                    "role": "user",
                    "content": [{"type": "text", "text": last_text}],
                }));
            } else {
                rebuilt.push(json!({
                    "role": "user",
                    "content": [{
                        "type": "text",
                        "text": format!(
                            "[Compacted context]\n{}\n\nContinue answering the user's latest request based on the compacted context above.",
                            outcome.summary
                        )
                    }],
                }));
            }
            json["messages"] = Value::Array(rebuilt);
            return Ok(ContextManagementAction::Continue {
                mutated: true,
                injected: Some(InjectedCompaction::Anthropic {
                    summary: outcome.summary,
                }),
                cleared_responses_chain: false,
            });
        }
    }

    Ok(ContextManagementAction::Continue {
        mutated,
        injected: None,
        cleared_responses_chain: false,
    })
}

pub async fn apply_responses_context_management(
    state: &Arc<GatewayAppState>,
    headers: &HeaderMap,
    json: &mut Value,
    resolved_model_id: &str,
    prefetched_chain: Option<&StoredChainEntries>,
) -> Result<ContextManagementAction, StructuredError> {
    let Some(entry) = json
        .get("context_management")
        .and_then(Value::as_array)
        .and_then(|arr| {
            arr.iter()
                .find(|e| e.get("type").and_then(Value::as_str) == Some("compaction"))
        })
        .cloned()
    else {
        return Ok(ContextManagementAction::Continue {
            mutated: false,
            injected: None,
            cleared_responses_chain: false,
        });
    };

    let max_context = state.model_max_context(resolved_model_id);
    let default_threshold = if max_context > 0 {
        150_000usize.min((max_context * 85) / 100).max(16)
    } else {
        150_000usize
    };
    let threshold = entry
        .get("compact_threshold")
        .and_then(Value::as_u64)
        .filter(|&v| v > 0)
        .map_or(default_threshold, |v| v as usize);

    let resolved_messages_json =
        finalize_responses_history(state, json, prefetched_chain).await?;
    let current_tokens = measure_prompt_tokens(
        state,
        RESPONSES_PATH,
        headers,
        json,
        resolved_messages_json.clone(),
    )
    .await;

    if current_tokens.is_none_or(|t| t < threshold) {
        return Ok(ContextManagementAction::Continue {
            mutated: false,
            injected: None,
            cleared_responses_chain: false,
        });
    }

    let history_val = if let Some(s) = resolved_messages_json {
        serde_json::from_str::<Value>(&s).unwrap_or_else(|_| json!([]))
    } else {
        responses_input_to_messages(json.get("input").unwrap_or(&Value::Null))
    };
    let history = history_val.as_array().cloned().unwrap_or_default();
    if history.is_empty() {
        return Ok(ContextManagementAction::Continue {
            mutated: false,
            injected: None,
            cleared_responses_chain: false,
        });
    }

    let custom_instructions = json
        .get("instructions")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let outcome = run_local_compaction(
        state,
        CompactionRequest {
            resolved_model_id: resolved_model_id.to_string(),
            messages: history.clone(),
            custom_instructions,
            headers: headers.clone(),
            max_context,
        },
    )
    .await?;

    let cmp_id = next_id("cmp");
    let encrypted_content = compat::encode_miv_compaction_blob(&outcome.summary);

    let keep_last_text = trailing_plain_user_text(&history)
        .filter(|t| t.chars().count() <= max_context.max(4096));
    let mut compacted_input = Vec::with_capacity(2);
    if let Some(last_text) = keep_last_text {
        compacted_input.push(json!({
            "type": "message",
            "role": "user",
            "content": format!("[Compacted context]\n{}", outcome.summary),
        }));
        compacted_input.push(json!({
            "type": "message",
            "role": "user",
            "content": last_text,
        }));
    } else {
        compacted_input.push(json!({
            "type": "message",
            "role": "user",
            "content": format!(
                "[Compacted context]\n{}\n\nContinue answering the user's latest request based on the compacted context above.",
                outcome.summary
            ),
        }));
    }

    if let Some(obj) = json.as_object_mut() {
        obj.insert("input".into(), Value::Array(compacted_input));
        obj.remove("previous_response_id");
        obj.remove("conversation");
    }

    Ok(ContextManagementAction::Continue {
        mutated: true,
        injected: Some(InjectedCompaction::Responses {
            id: cmp_id,
            encrypted_content,
        }),
        cleared_responses_chain: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_decode_miv_compaction_blob_roundtrip() {
        let original = "Goal: fix compaction.\nFiles: compat.rs, compaction.rs (中文测试)";
        let blob = compat::encode_miv_compaction_blob(original);
        assert!(blob.starts_with(compat::MIV_COMPACTION_BLOB_PREFIX));
        assert_eq!(compat::decode_miv_compaction_blob(&blob).as_deref(), Some(original));
        assert_eq!(compat::decode_miv_compaction_blob("gAAAAABother"), None);
    }

    #[test]
    fn compute_summary_reserve_scales_for_tiny_and_large_contexts() {
        assert_eq!(compute_summary_reserve(0), 2048);
        assert_eq!(compute_summary_reserve(64), 16);
        assert_eq!(compute_summary_reserve(2048), 512);
        assert_eq!(compute_summary_reserve(131072), 4096);
    }

    #[test]
    fn fit_messages_to_budget_truncates_tool_outputs_before_dropping_turns() {
        let big_tool = "x".repeat(4000);
        let history = vec![
            json!({"role": "user", "content": "Inspect the codebase"}),
            json!({"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "cat", "arguments": "{}"}}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": big_tool}),
            json!({"role": "user", "content": "Now summarize"}),
        ];
        let msgs = build_compaction_chat_messages(&history, None);
        let char_cost = |cand: &[Value]| -> usize {
            cand.iter()
                .map(|m| {
                    m.get("content")
                        .and_then(Value::as_str)
                        .map_or(20, str::len)
                        + 10
                })
                .sum()
        };
        let fitted = fit_messages_to_budget(msgs, 2500, char_cost);
        assert!(char_cost(&fitted) <= 2500);
        // All turns preserved, only the tool output was truncated.
        assert_eq!(fitted.len(), 6);
        let tool_content = fitted[3]["content"].as_str().unwrap();
        assert!(tool_content.contains("...[truncated]..."));
    }

    #[test]
    fn fit_messages_to_budget_folds_middle_turns_and_clips_single_giant_message() {
        let mut history = vec![json!({"role": "user", "content": "ANCHOR_TASK_GOAL"})];
        for i in 0..20 {
            history.push(json!({"role": "assistant", "content": format!("Step {i} details {}", "a".repeat(200))}));
            history.push(json!({"role": "user", "content": format!("Feedback {i}")}));
        }
        history.push(json!({"role": "user", "content": format!("FINAL_USER_TURN {}", "z".repeat(1200))}));
        let msgs = build_compaction_chat_messages(&history, None);
        let char_cost = |cand: &[Value]| -> usize {
            cand.iter()
                .map(|m| {
                    m.get("content")
                        .and_then(Value::as_str)
                        .map_or(10, |s| s.chars().count())
                        + 10
                })
                .sum()
        };
        let fitted = fit_messages_to_budget(msgs, 850, char_cost);
        assert!(char_cost(&fitted) <= 850, "cost={} > 850", char_cost(&fitted));
        let joined = serde_json::to_string(&fitted).unwrap();
        assert!(joined.contains("ANCHOR_TASK_GOAL"));
        assert!(joined.contains("FINAL_USER_TURN"));

        // Ultra-tight budget still converges cleanly.
        let tiny_fitted = fit_messages_to_budget(fitted, 64, char_cost);
        assert!(char_cost(&tiny_fitted) <= 64, "tiny cost={} > 64", char_cost(&tiny_fitted));
    }

    #[test]
    fn strip_reasoning_output_strips_think_tags_with_and_without_prefill_open() {
        let (normal1, reason1) =
            strip_reasoning_output("<think>private cot</think>\nFinal summary", false);
        assert_eq!(reason1, "private cot");
        assert_eq!(normal1, "Final summary");

        let (normal2, reason2) =
            strip_reasoning_output("prefill cot</think>\nClean summary", true);
        assert_eq!(reason2, "prefill cot");
        assert_eq!(normal2, "Clean summary");
    }

    #[test]
    fn anthropic_clear_tool_uses_clears_old_and_respects_keep_exclude_and_clear_inputs() {
        let mut msgs = vec![
            json!({"role": "user", "content": "start"}),
            json!({
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "tu_1", "name": "tool_a", "input": {"q": "old"}},
                    {"type": "tool_use", "id": "tu_2", "name": "tool_keep", "input": {"q": "keep"}},
                    {"type": "tool_use", "id": "tu_3", "name": "tool_b", "input": {"q": "last"}}
                ]
            }),
            json!({
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": "HUGE_RESULT_1"},
                    {"type": "tool_result", "tool_use_id": "tu_2", "content": "KEEP_EXCLUDED_RESULT"},
                    {"type": "tool_result", "tool_use_id": "tu_3", "content": "KEEP_RECENT_RESULT"}
                ]
            }),
        ];
        let edit = json!({
            "type": "clear_tool_uses_20250919",
            "trigger": {"type": "tool_uses", "value": 2},
            "keep": {"type": "tool_uses", "value": 1},
            "exclude_tools": ["tool_keep"],
            "clear_tool_inputs": true
        });
        assert!(apply_anthropic_clear_tool_uses(&mut msgs, &edit, None));
        assert_eq!(msgs[2]["content"][0]["content"], CLEARED_TOOL_RESULT_TEXT);
        assert_eq!(msgs[2]["content"][1]["content"], "KEEP_EXCLUDED_RESULT");
        assert_eq!(msgs[2]["content"][2]["content"], "KEEP_RECENT_RESULT");
        assert_eq!(msgs[1]["content"][0]["input"], json!({}));
        assert_eq!(msgs[1]["content"][1]["input"], json!({"q": "keep"}));
        assert_eq!(msgs[1]["content"][2]["input"], json!({"q": "last"}));
    }

    #[test]
    fn anthropic_clear_thinking_respects_all_and_keep_turns() {
        let orig = vec![
            json!({"role": "user", "content": "q1"}),
            json!({
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "old thought 1", "signature": "s1"},
                    {"type": "text", "text": "ans1"}
                ]
            }),
            json!({"role": "user", "content": "q2"}),
            json!({
                "role": "assistant",
                "content": [
                    {"type": "redacted_thinking", "data": "enc"},
                    {"type": "text", "text": "ans2"}
                ]
            }),
            json!({"role": "user", "content": "q3"}),
            json!({
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "latest thought", "signature": "s3"},
                    {"type": "text", "text": "ans3"}
                ]
            }),
        ];

        let mut keep_all = orig.clone();
        assert!(!apply_anthropic_clear_thinking(
            &mut keep_all,
            &json!({"type": "clear_thinking_20251015", "keep": "all"})
        ));

        let mut keep_one = orig;
        assert!(apply_anthropic_clear_thinking(
            &mut keep_one,
            &json!({"type": "clear_thinking_20251015", "keep": {"type": "thinking_turns", "value": 1}})
        ));
        assert_eq!(keep_one[1]["content"].as_array().unwrap().len(), 1);
        assert_eq!(keep_one[1]["content"][0]["text"], "ans1");
        assert_eq!(keep_one[3]["content"].as_array().unwrap().len(), 1);
        assert_eq!(keep_one[3]["content"][0]["text"], "ans2");
        assert_eq!(keep_one[5]["content"].as_array().unwrap().len(), 2);
        assert_eq!(keep_one[5]["content"][0]["thinking"], "latest thought");
    }
}
