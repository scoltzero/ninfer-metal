//! Per-request MIV context threaded from the HTTP edge into the in-process
//! `SglangScheduler` (via a gRPC metadata key injected by smg's trace hook),
//! plus the shared MIV chat-parameter builder used by both generation and
//! `count_tokens` / `input_tokens` so token counts match exactly.

use std::{
    collections::HashMap,
    ptr,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, OnceLock,
    },
    time::Duration,
};

use axum::{
    body::{to_bytes, Body},
    extract::{FromRequest, Path, Request, State},
    http::{header, HeaderMap, HeaderValue, StatusCode, Uri},
    middleware::Next,
    response::Response,
};
use bytes::Bytes;
use futures_util::{stream, StreamExt as _};
use serde_json::{json, Value};
use smg::{
    openai_protocol::{messages::CreateMessageRequest, responses::ResponsesRequest, validated::ValidatedJson},
    smg_data_connector::{ConversationId, ListParams, ResponseId, SortOrder},
    smg_external_router::persistence_utils::item_to_json,
    smg_grpc_client::TraceInjector,
};
use tokio::sync::Notify;
use tonic::metadata::{MetadataMap, MetadataValue};

use crate::{
    compat::{self, qualified_name, responses_tools_to_openai},
    error_json::{anthropic_error_response, json_status_response, openai_error_response},
    ffi::{HeaderPairs, MivChatRequestParams, StreamHandle, StructuredError},
    keepalive::{self, KeepaliveMode},
    server::GatewayAppState,
};

pub const CTX_METADATA_KEY: &str = "x-miv-ctx";
pub const MAX_INFERENCE_BODY_BYTES: usize = 256 * 1024 * 1024;

/// Inference endpoints whose prompt is prepared by MIV (`miv_bridge_*_chat`).
pub const CHAT_PATH: &str = "/v1/chat/completions";
pub const MESSAGES_PATH: &str = "/v1/messages";
pub const RESPONSES_PATH: &str = "/v1/responses";
pub const COMPLETIONS_PATH: &str = "/v1/completions";
pub const TOKENIZE_PATH: &str = "/v1/tokenize";
pub const DETOKENIZE_PATH: &str = "/v1/detokenize";

#[derive(Clone, Debug)]
pub struct L3TurnCapture {
    pub model_id: String,
    pub prompt_tokens: Vec<i32>,
    pub pregen_checkpoint_offset: u32,
    pub emitted_tokens: Vec<i32>,
}

static NEXT_CTX_ID: AtomicU64 = AtomicU64::new(1);

pub struct ReqCtx {
    pub id: u64,
    pub path: String,
    pub headers: HeaderMap,
    pub body: Bytes,
    pub json: Value,
    /// Pre-tokenized `/v1/completions` integer prompt (`"prompt": [300]`).
    pub prompt_token_ids: Option<Vec<i32>>,
    /// Pre-resolved chained messages JSON for `/v1/responses` with `previous_response_id`.
    pub resolved_messages_json: Option<String>,
    /// MIV response headers (`X-MIV-Clamped-*`, `X-MIV-Media-Stripped`) set by the scheduler.
    pub resp_headers: Mutex<Vec<(&'static str, String)>>,
    /// Prepared `(session_id, session_id_hash)` for `/v1/responses` continuation inheritance.
    pub prepared_session: Mutex<Option<(String, u64)>>,
    /// Engine-side prompt + emitted tokens captured at stream completion for L3 turn splice.
    pub l3_turn: Mutex<Option<L3TurnCapture>>,
    /// MIV structured error from prompt preparation / submission, rendered at the edge.
    pub error: Mutex<Option<StructuredError>>,
    /// Mid-stream engine failure message (`MIV_EVENT_FAILED`) for SSE error formatting.
    pub stream_error: Mutex<Option<String>>,
    /// Live engine stream handle for in-flight `/v1/responses/{id}/cancel` and `DELETE`.
    pub stream_handle: Mutex<Option<Arc<StreamHandle>>>,
    /// Optional server-side compaction item to prepend to the main turn output.
    pub injected_compaction: Mutex<Option<crate::compaction::InjectedCompaction>>,
    /// Optional downstream context (used during pre-wake keepalive to forward cancellation).
    pub delegate: Mutex<Option<Arc<ReqCtx>>>,
    /// Set when the engine stream terminated via `MIV_EVENT_ABORTED`.
    pub aborted: AtomicBool,
    /// Shared cooperative cancellation flag observed by prompt preparation and disconnects.
    pub cancelled: Arc<AtomicBool>,
    /// Set once `execute_submit` dispatches work to the backend (gates JSON keepalive whitespace).
    pub submitted: AtomicBool,
    /// Notifies waiters when `submitted` or `cancelled` changes.
    pub submitted_notify: Notify,
    /// Set when `prepared.pregen_checkpoint_offset > 0` so `keepalive.rs` only
    /// parses SSE frames for L3 turn capture when an L3 checkpoint is active.
    pub l3_capture_enabled: AtomicBool,
    /// Fast-path flag set whenever `error` or `stream_error` is populated so
    /// per-token SSE streaming avoids locking both mutexes on healthy frames.
    pub has_error: AtomicBool,
}

impl ReqCtx {
    pub fn next_id() -> u64 {
        NEXT_CTX_ID.fetch_add(1, Ordering::Relaxed)
    }

    pub fn new_wake_placeholder(path: &str, headers: &HeaderMap, pre_submitted: bool) -> Self {
        Self {
            id: Self::next_id(),
            path: path.to_string(),
            headers: headers.clone(),
            body: Bytes::new(),
            json: Value::Null,
            prompt_token_ids: None,
            resolved_messages_json: None,
            resp_headers: Mutex::new(Vec::new()),
            prepared_session: Mutex::new(None),
            l3_turn: Mutex::new(None),
            error: Mutex::new(None),
            stream_error: Mutex::new(None),
            stream_handle: Mutex::new(None),
            injected_compaction: Mutex::new(None),
            delegate: Mutex::new(None),
            aborted: AtomicBool::new(false),
            cancelled: Arc::new(AtomicBool::new(false)),
            submitted: AtomicBool::new(pre_submitted),
            submitted_notify: Notify::new(),
            l3_capture_enabled: AtomicBool::new(false),
            has_error: AtomicBool::new(false),
        }
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        self.submitted_notify.notify_waiters();
        if let Ok(g) = self.stream_handle.lock() {
            if let Some(h) = g.as_ref() {
                h.cancel();
            }
        }
        if let Ok(g) = self.delegate.lock() {
            if let Some(d) = g.as_ref() {
                d.cancel();
            }
        }
    }

    pub fn mark_submitted(&self) {
        self.submitted.store(true, Ordering::Release);
        self.submitted_notify.notify_waiters();
    }

    pub fn is_submitted(&self) -> bool {
        self.submitted.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_error(&self, err: StructuredError) {
        if let Ok(mut g) = self.error.lock() {
            *g = Some(err);
        }
        self.has_error.store(true, Ordering::Release);
    }

    #[inline]
    pub fn set_stream_error(&self, msg: String, only_if_empty: bool) {
        if let Ok(mut g) = self.stream_error.lock() {
            if !only_if_empty || g.is_none() {
                *g = Some(msg);
            }
        }
        self.has_error.store(true, Ordering::Release);
    }
}

pub fn record_l3_turn_from_parsed(
    state: &GatewayAppState,
    ctx: &ReqCtx,
    content: &str,
    reasoning: &str,
    tool_calls_json: &str,
) {
    if ctx.aborted.load(Ordering::Acquire) {
        return;
    }
    let Some(cap) = ctx.l3_turn.lock().ok().and_then(|mut g| g.take()) else {
        return;
    };
    if cap.pregen_checkpoint_offset == 0 || cap.emitted_tokens.is_empty() {
        return;
    }
    state.bridge.record_assistant_turn(
        &cap.model_id,
        &cap.prompt_tokens,
        cap.pregen_checkpoint_offset,
        &cap.emitted_tokens,
        reasoning,
        content,
        tool_calls_json,
    );
}

fn record_l3_from_response_json(
    state: &GatewayAppState,
    path: &str,
    ctx: &ReqCtx,
    resp_json: &Value,
) {
    if path == CHAT_PATH {
        let Some(msg) = resp_json.pointer("/choices/0/message") else {
            return;
        };
        let content = msg.get("content").and_then(Value::as_str).unwrap_or("");
        let reasoning = msg
            .get("reasoning_content")
            .or_else(|| msg.get("reasoning"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let tool_calls_json = msg
            .get("tool_calls")
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty())
            .and_then(|a| serde_json::to_string(a).ok())
            .unwrap_or_default();
        record_l3_turn_from_parsed(state, ctx, content, reasoning, &tool_calls_json);
    } else if path.starts_with(MESSAGES_PATH) {
        let Some(blocks) = resp_json.get("content").and_then(Value::as_array) else {
            return;
        };
        let mut text_acc = String::new();
        let mut thinking_acc = String::new();
        let mut tool_calls: Vec<Value> = Vec::new();
        for blk in blocks {
            match blk.get("type").and_then(Value::as_str).unwrap_or("") {
                "text" => {
                    if let Some(t) = blk.get("text").and_then(Value::as_str) {
                        if !text_acc.is_empty() && !t.is_empty() {
                            text_acc.push('\n');
                        }
                        text_acc.push_str(t);
                    }
                }
                "thinking" => {
                    if let Some(t) = blk.get("thinking").and_then(Value::as_str) {
                        if !thinking_acc.is_empty() && !t.is_empty() {
                            thinking_acc.push('\n');
                        }
                        thinking_acc.push_str(t);
                    }
                }
                "tool_use" => {
                    let id = blk.get("id").and_then(Value::as_str).unwrap_or("");
                    let name = blk.get("name").and_then(Value::as_str).unwrap_or("");
                    let args = blk
                        .get("input")
                        .cloned()
                        .unwrap_or_else(|| json!({}));
                    tool_calls.push(json!({
                        "id": id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": args,
                        },
                    }));
                }
                _ => {}
            }
        }
        let tool_calls_json = if tool_calls.is_empty() {
            String::new()
        } else {
            serde_json::to_string(&tool_calls).unwrap_or_default()
        };
        record_l3_turn_from_parsed(state, ctx, &text_acc, &thinking_acc, &tool_calls_json);
    }
}

pub struct InFlightResponse {
    pub id: String,
    pub model: String,
    pub created_at: i64,
    pub ctx: Arc<ReqCtx>,
    pub cancelled_via_api: AtomicBool,
    pub deleted: AtomicBool,
}

impl InFlightResponse {
    pub fn snapshot(&self, status: &str) -> Value {
        json!({
            "id": self.id,
            "object": "response",
            "created_at": self.created_at,
            "model": self.model,
            "status": status,
            "output": [],
        })
    }

    pub fn cancel(&self) {
        self.ctx.cancel();
    }
}

tokio::task_local! {
    static CURRENT: Arc<ReqCtx>;
}

fn table() -> &'static Mutex<HashMap<u64, Arc<ReqCtx>>> {
    static T: OnceLock<Mutex<HashMap<u64, Arc<ReqCtx>>>> = OnceLock::new();
    T.get_or_init(Default::default)
}

/// Removes a `ReqCtx` entry from `table()` on scope exit (normal return, early exit,
/// or future cancellation on client disconnect).
struct CtxTableGuard(u64);

impl Drop for CtxTableGuard {
    fn drop(&mut self) {
        if let Ok(mut t) = table().lock() {
            t.remove(&self.0);
        }
    }
}

/// Propagates premature HTTP handler drop / disconnect to `ReqCtx::cancel()`.
struct DisconnectCancelGuard {
    ctx: Arc<ReqCtx>,
    armed: bool,
}

impl DisconnectCancelGuard {
    fn new(ctx: Arc<ReqCtx>) -> Self {
        Self { ctx, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for DisconnectCancelGuard {
    fn drop(&mut self) {
        if self.armed {
            self.ctx.cancel();
        }
    }
}

/// Looks up the context referenced by an incoming gRPC request's metadata.
pub fn ctx_from_metadata(md: &MetadataMap) -> Option<Arc<ReqCtx>> {
    let key: u64 = md.get(CTX_METADATA_KEY)?.to_str().ok()?.parse().ok()?;
    table().lock().ok()?.get(&key).cloned()
}

/// smg calls this on the HTTP handler task right before each scheduler RPC.
pub struct CtxInjector;

impl TraceInjector for CtxInjector {
    fn inject(&self, metadata: &mut MetadataMap) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        if let Ok(ctx) = CURRENT.try_with(Arc::clone) {
            let key = ctx.id;
            if let Ok(mut t) = table().lock() {
                t.insert(key, ctx);
            }
            metadata.insert(CTX_METADATA_KEY, MetadataValue::from(key));
        }
        Ok(())
    }
}

fn bad_format_err(param: &str, msg: impl Into<String>) -> StructuredError {
    StructuredError {
        http_status: 400,
        error_type: "invalid_request_error".into(),
        error_code: "invalid_response_format".into(),
        error_param: param.into(),
        message: msg.into(),
        retry_after_1s: false,
    }
}

/// Validates structured-output format shapes before `smg`'s serde layer so
/// non-boolean `strict` or missing `schema` return MIV's `invalid_response_format` code.
pub fn validate_structured_format(path: &str, json: &Value) -> Result<(), StructuredError> {
    let (fmt, param) = if path.starts_with(MESSAGES_PATH) {
        (json.pointer("/output_config/format"), "output_config.format")
    } else if path.starts_with(RESPONSES_PATH) {
        (json.pointer("/text/format"), "text.format")
    } else {
        (json.get("response_format"), "response_format")
    };
    let Some(fmt) = fmt else { return Ok(()) };
    if fmt.is_null() {
        return Ok(());
    }
    let Some(obj) = fmt.as_object() else {
        return Err(bad_format_err(param, format!("{param} must be an object")));
    };
    for s in [obj.get("strict"), fmt.pointer("/json_schema/strict")].into_iter().flatten() {
        if !s.is_null() && !s.is_boolean() {
            return Err(bad_format_err(param, "strict must be a boolean"));
        }
    }
    if obj.get("type").and_then(Value::as_str) == Some("json_schema") {
        let schema = if path.starts_with(MESSAGES_PATH) || path.starts_with(RESPONSES_PATH) {
            obj.get("schema").or_else(|| fmt.pointer("/json_schema/schema"))
        } else {
            fmt.pointer("/json_schema/schema").or_else(|| obj.get("schema"))
        };
        if !schema.is_some_and(Value::is_object) {
            return Err(bad_format_err(param, "json_schema requires a JSON object schema"));
        }
    }
    Ok(())
}

/// Validates integer control fields before streaming begins so invalid values
/// always return HTTP 400 rather than opening an SSE 200 stream.
fn validate_pre_sse_controls(json: &Value) -> Result<(), StructuredError> {
    if let Some(tb) = json.get("thinking_budget").filter(|v| !v.is_null()) {
        let valid = tb.as_i64().is_some_and(|n| n >= 0 && n <= i64::from(i32::MAX));
        if !valid {
            return Err(StructuredError {
                http_status: 400,
                error_type: "invalid_request_error".into(),
                error_code: "invalid_thinking_budget".into(),
                error_param: "thinking_budget".into(),
                message: "thinking_budget must be a non-negative integer".into(),
                retry_after_1s: false,
            });
        }
    }
    if let Some(rcs) = json.get("repetition_context_size").filter(|v| !v.is_null()) {
        let valid = rcs.as_i64().is_some_and(|n| n >= 1 && n <= 32768);
        if !valid {
            return Err(StructuredError {
                http_status: 400,
                error_type: "invalid_request_error".into(),
                error_code: "invalid_repetition_context_size".into(),
                error_param: "repetition_context_size".into(),
                message: "repetition_context_size must be a positive integer".into(),
                retry_after_1s: false,
            });
        }
    }
    Ok(())
}

fn parse_i32_tokens(arr: &[Value]) -> Result<Vec<i32>, StructuredError> {
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        let Some(id) = v.as_i64().and_then(|n| i32::try_from(n).ok()).filter(|&n| n >= 0) else {
            return Err(StructuredError {
                http_status: 400,
                error_type: "invalid_request_error".into(),
                error_code: String::new(),
                error_param: "prompt".into(),
                message: "prompt token IDs must be non-negative 32-bit integers".into(),
                retry_after_1s: false,
            });
        };
        out.push(id);
    }
    Ok(out)
}

/// Extracts OpenAI `/v1/completions` pre-tokenized integer array prompts (`[300]`
/// or `[[300]]`) and substitutes a placeholder string for `smg`'s `StringOrArray`.
fn extract_completion_token_prompt(smg_json: &mut Value) -> Result<Option<Vec<i32>>, StructuredError> {
    let Some(Value::Array(arr)) = smg_json.get("prompt") else {
        return Ok(None);
    };
    if arr.is_empty() {
        return Err(StructuredError {
            http_status: 400,
            error_type: "invalid_request_error".into(),
            error_code: String::new(),
            error_param: "prompt".into(),
            message: "prompt array must not be empty".into(),
            retry_after_1s: false,
        });
    }
    let ids = if arr.iter().all(|v| v.as_i64().is_some()) {
        Some(parse_i32_tokens(arr)?)
    } else if arr.len() == 1
        && arr[0]
            .as_array()
            .is_some_and(|inner| !inner.is_empty() && inner.iter().all(|v| v.as_i64().is_some()))
    {
        Some(parse_i32_tokens(arr[0].as_array().unwrap())?)
    } else {
        None
    };
    if ids.is_some() {
        if let Some(obj) = smg_json.as_object_mut() {
            obj.insert("prompt".into(), Value::String(" ".into()));
        }
    }
    Ok(ids)
}

fn sanitize_media_parts(parts: &mut [Value], mutated: &mut bool) {
    for p in parts.iter_mut() {
        let ptype = p.get("type").and_then(Value::as_str);
        if matches!(
            ptype,
            Some(
                "input_image"
                    | "input_file"
                    | "file"
                    | "image_url"
                    | "image"
                    | "input_audio"
                    | "audio_url"
                    | "video"
                    | "video_url"
                    | "document"
            )
        ) {
            *p = json!({"type": "text", "text": ""});
            *mutated = true;
        } else if ptype == Some("tool_result") {
            if let Some(Value::Array(sub_parts)) = p.get_mut("content") {
                sanitize_media_parts(sub_parts, mutated);
            }
        }
    }
}

/// Strips non-text multimodal parts (`image_url`, `image`, `input_audio`, `video`, `file`)
/// from the JSON copy handed to `smg` so `smg` never attempts external media
/// fetches; C++ `miv_bridge_submit_chat` still inspects the untouched raw body to
/// handle native vision / strip historical media (`X-MIV-Media-Stripped`) / reject unsupported media.
fn strip_media_for_smg(path: &str, smg_json: &mut Value) -> bool {
    let mut mutated = false;
    if matches!(path, CHAT_PATH | MESSAGES_PATH) {
        if let Some(Value::Array(msgs)) = smg_json.get_mut("messages") {
            for m in msgs {
                if let Some(Value::Array(parts)) = m.get_mut("content") {
                    sanitize_media_parts(parts, &mut mutated);
                }
            }
        }
    } else if path == RESPONSES_PATH {
        if let Some(Value::Array(items)) = smg_json.get_mut("input") {
            for it in items {
                let item_type = it.get("type").and_then(Value::as_str);
                if matches!(item_type, Some("function_call_output" | "custom_tool_call_output")) {
                    if let Some(Value::Array(parts)) = it.get_mut("output") {
                        for part in parts {
                            match part.get("type").and_then(Value::as_str) {
                                Some("input_image" | "image_url" | "image") => {
                                    *part = json!({"type": "input_text", "text": "[image attachment]"});
                                    mutated = true;
                                }
                                Some("input_file" | "file" | "input_audio" | "audio_url" | "video" | "video_url" | "document") => {
                                    *part = json!({"type": "input_text", "text": ""});
                                    mutated = true;
                                }
                                _ => {}
                            }
                        }
                    }
                    continue;
                }
                let is_message = match item_type {
                    Some("message") => true,
                    None => it.get("role").is_some(),
                    _ => false,
                };
                if !is_message {
                    continue;
                }
                if let Some(Value::Array(parts)) = it.get_mut("content") {
                    for part in parts {
                        if matches!(
                            part.get("type").and_then(Value::as_str),
                            Some(
                                "input_image"
                                    | "input_file"
                                    | "file"
                                    | "image_url"
                                    | "image"
                                    | "input_audio"
                                    | "audio_url"
                                    | "video"
                                    | "video_url"
                                    | "document"
                            )
                        ) {
                            *part = json!({"type": "input_text", "text": ""});
                            mutated = true;
                        }
                    }
                }
            }
        }
    }
    mutated
}

fn extract_inline_file_fields(part: &Value) -> (String, Option<String>, bool) {
    let fobj = part.get("file").and_then(Value::as_object);
    let filename = fobj
        .and_then(|o| o.get("filename"))
        .or_else(|| part.get("filename"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("document")
        .to_string();
    let file_data = fobj
        .and_then(|o| o.get("file_data").or_else(|| o.get("data")))
        .or_else(|| part.get("file_data").or_else(|| part.get("data")))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let has_file_id = fobj
        .and_then(|o| o.get("file_id"))
        .or_else(|| part.get("file_id"))
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty());
    (filename, file_data, has_file_id)
}

async fn post_markitdown_preprocess(
    state: &Arc<GatewayAppState>,
    payload: &Value,
) -> Option<Result<Value, Response<Body>>> {
    let st = state.clone();
    let aux = tokio::task::spawn_blocking(move || st.bridge.aux_upstream(true))
        .await
        .ok()
        .flatten()?;
    let url = format!("{}/internal/markitdown/preprocess", aux.base_url.trim_end_matches('/'));
    let mut rb = state
        .aux_client
        .post(&url)
        .header(header::CONTENT_TYPE.as_str(), "application/json");
    if !aux.token.is_empty() {
        rb = rb.header("X-MIV-Aux-Token", &aux.token);
    }
    let resp = rb.json(payload).send().await.ok()?;
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let ct = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| HeaderValue::from_bytes(v.as_bytes()).ok())
        .unwrap_or_else(|| HeaderValue::from_static("application/json"));
    let bytes = resp.bytes().await.ok()?;
    if !status.is_success() {
        let err_resp = Response::builder()
            .status(status)
            .header(header::CONTENT_TYPE, ct)
            .body(Body::from(bytes))
            .unwrap_or_else(|_| Response::new(Body::empty()));
        return Some(Err(err_resp));
    }
    serde_json::from_slice::<Value>(&bytes).ok().map(Ok)
}

/// Preprocesses inline `"type": "file"` / `"input_file"` parts via Aux
/// `POST /internal/markitdown/preprocess` when Aux is available, while turning
/// historical `file_data`-less filename stubs into harmless text markers.
pub(crate) async fn preprocess_markitdown_files(
    state: &Arc<GatewayAppState>,
    path: &str,
    json: &mut Value,
) -> Result<bool, Response<Body>> {
    let mut mutated = false;
    if path == CHAT_PATH {
        let mut needs_aux = false;
        if let Some(msgs) = json.get_mut("messages").and_then(Value::as_array_mut) {
            for msg in msgs {
                let Some(parts) = msg.get_mut("content").and_then(Value::as_array_mut) else {
                    continue;
                };
                for part in parts {
                    if !matches!(part.get("type").and_then(Value::as_str), Some("file" | "input_file")) {
                        continue;
                    }
                    let (filename, file_data, has_file_id) = extract_inline_file_fields(part);
                    if let Some(fd) = file_data {
                        *part = json!({"type": "file", "file": {"filename": filename, "file_data": fd}});
                        needs_aux = true;
                        mutated = true;
                    } else if has_file_id {
                        needs_aux = true;
                    } else {
                        *part = json!({"type": "text", "text": format!("<!-- File: {filename} -->")});
                        mutated = true;
                    }
                }
            }
        }
        if needs_aux {
            let payload = json!({"messages": json.get("messages").cloned().unwrap_or_else(|| json!([]))});
            if let Some(res) = post_markitdown_preprocess(state, &payload).await {
                let converted = res?;
                if let Some(msgs) = converted.get("messages").filter(|v| v.is_array()) {
                    json["messages"] = msgs.clone();
                    mutated = true;
                } else if converted.get("model").is_some() && converted.is_object() {
                    *json = converted;
                    mutated = true;
                }
            }
        }
    } else if path == RESPONSES_PATH {
        let mut file_locs: Vec<(usize, Option<usize>)> = Vec::new();
        let mut synth_parts: Vec<Value> = Vec::new();
        if let Some(items) = json.get_mut("input").and_then(Value::as_array_mut) {
            for (i, it) in items.iter_mut().enumerate() {
                if matches!(it.get("type").and_then(Value::as_str), Some("input_file" | "file"))
                    && it.get("role").is_none()
                {
                    let (filename, file_data, has_file_id) = extract_inline_file_fields(it);
                    if let Some(fd) = file_data {
                        file_locs.push((i, None));
                        synth_parts.push(json!({"type": "file", "file": {"filename": filename, "file_data": fd}}));
                    } else if !has_file_id {
                        *it = json!({"type": "message", "role": "user", "content": [{"type": "input_text", "text": format!("<!-- File: {filename} -->")}]});
                        mutated = true;
                    }
                    continue;
                }
                let Some(parts) = it.get_mut("content").and_then(Value::as_array_mut) else {
                    continue;
                };
                for (j, part) in parts.iter_mut().enumerate() {
                    if !matches!(part.get("type").and_then(Value::as_str), Some("input_file" | "file")) {
                        continue;
                    }
                    let (filename, file_data, has_file_id) = extract_inline_file_fields(part);
                    if let Some(fd) = file_data {
                        file_locs.push((i, Some(j)));
                        synth_parts.push(json!({"type": "file", "file": {"filename": filename, "file_data": fd}}));
                    } else if !has_file_id {
                        *part = json!({"type": "input_text", "text": format!("<!-- File: {filename} -->")});
                        mutated = true;
                    }
                }
            }
        }
        if !synth_parts.is_empty() {
            let payload = json!({"messages": [{"role": "user", "content": synth_parts}]});
            if let Some(res) = post_markitdown_preprocess(state, &payload).await {
                let converted = res?;
                if let Some(conv_parts) = converted.pointer("/messages/0/content").and_then(Value::as_array) {
                    if let Some(items) = json.get_mut("input").and_then(Value::as_array_mut) {
                        for ((i, j_opt), cpart) in file_locs.into_iter().zip(conv_parts.iter()) {
                            let text = cpart.get("text").and_then(Value::as_str).unwrap_or("");
                            match j_opt {
                                Some(j) => {
                                    if let Some(parts) = items.get_mut(i).and_then(|m| m.get_mut("content")).and_then(Value::as_array_mut) {
                                        if let Some(slot) = parts.get_mut(j) {
                                            *slot = json!({"type": "input_text", "text": text});
                                            mutated = true;
                                        }
                                    }
                                }
                                None => {
                                    if let Some(slot) = items.get_mut(i) {
                                        *slot = json!({"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]});
                                        mutated = true;
                                    }
                                }
                            }
                        }
                    }
                } else if let Some(inp) = converted.get("input") {
                    json["input"] = inp.clone();
                    mutated = true;
                }
            }
        }
    }
    Ok(mutated)
}

async fn ensure_anthropic_error_envelope(resp: Response<Body>) -> Response<Body> {
    if resp.status().as_u16() < 400 {
        return resp;
    }
    let status = resp.status();
    let (parts, body) = resp.into_parts();
    let Ok(bytes) = to_bytes(body, 2 * 1024 * 1024).await else {
        return anthropic_error_response(status, "api_error", "error response read failed", None, None);
    };
    if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
        if v.get("type").and_then(Value::as_str) == Some("error")
            && v.get("error").is_some_and(Value::is_object)
        {
            return Response::from_parts(parts, Body::from(bytes));
        }
        let default_type = match status.as_u16() {
            401 => "authentication_error",
            403 => "permission_error",
            404 => "not_found_error",
            429 => "rate_limit_error",
            500..=599 => "api_error",
            _ => "invalid_request_error",
        };
        let err_obj = v.get("error").and_then(Value::as_object);
        let err_type = err_obj
            .and_then(|o| o.get("type"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(default_type);
        let msg = err_obj
            .and_then(|o| o.get("message"))
            .and_then(Value::as_str)
            .or_else(|| v.get("message").and_then(Value::as_str))
            .unwrap_or("Invalid request");
        let code = err_obj
            .and_then(|o| o.get("code"))
            .and_then(|c| c.as_str().map(str::to_string));
        let param = err_obj
            .and_then(|o| o.get("param"))
            .and_then(Value::as_str)
            .map(str::to_string);
        let mut wrapped = anthropic_error_response(
            status,
            err_type,
            msg,
            code.as_deref(),
            param.as_deref(),
        );
        for (k, hv) in &parts.headers {
            if k != header::CONTENT_TYPE && k != header::CONTENT_LENGTH {
                wrapped.headers_mut().insert(k.clone(), hv.clone());
            }
        }
        return wrapped;
    }
    let fallback_msg = String::from_utf8_lossy(&bytes);
    let msg = if fallback_msg.trim().is_empty() {
        "Request failed"
    } else {
        fallback_msg.trim()
    };
    anthropic_error_response(status, "invalid_request_error", msg, None, None)
}

async fn intercept_tokenize_or_detokenize(
    state: Arc<GatewayAppState>,
    req: Request,
    next: Next,
) -> Response<Body> {
    let (mut parts, body) = req.into_parts();
    let path = parts.uri.path().to_string();
    let Ok(raw) = to_bytes(body, MAX_INFERENCE_BODY_BYTES).await else {
        return openai_error_response(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Request body too large",
            "invalid_request_error",
            Some("payload_too_large"),
            None,
        );
    };
    state.sync_models().await;
    let Ok(mut json) = serde_json::from_slice::<Value>(&raw) else {
        return next.run(Request::from_parts(parts, Body::from(raw))).await;
    };
    if !json.is_object() {
        return next.run(Request::from_parts(parts, Body::from(raw))).await;
    }

    let requested = json
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let resolved_id = match resolve_or_wake_model(&state, &requested, &path, &parts.headers).await {
        Ok(id) => id,
        Err(err) => {
            if requested.is_empty() && err.http_status != 503 {
                if let Some(primary) = state.primary_or_first_model_id() {
                    primary
                } else {
                    return miv_error_response(&path, &err);
                }
            } else {
                return miv_error_response(&path, &err);
            }
        }
    };
    json["model"] = Value::String(resolved_id.clone());

    if path == TOKENIZE_PATH {
        let prompt_missing = json.get("prompt").is_none_or(Value::is_null);
        if prompt_missing {
            if let Some(text_val) = json.get("text").filter(|v| !v.is_null()).cloned() {
                json["prompt"] = text_val;
            } else if json.get("messages").is_some_and(Value::is_array) {
                let _ = compat::normalize(CHAT_PATH, &mut json);
                let messages = json["messages"].as_array().cloned().unwrap_or_default();
                let tools = json.get("tools").and_then(Value::as_array).cloned();
                let mut kwargs = json
                    .get("chat_template_kwargs")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();
                if let Some(re) = json.get("reasoning_effort").filter(|v| !v.is_null()) {
                    kwargs
                        .entry("reasoning_effort".to_string())
                        .or_insert_with(|| re.clone());
                }
                let add_gen = if json
                    .get("continue_final_message")
                    .and_then(Value::as_bool)
                    == Some(true)
                {
                    false
                } else {
                    json.get("add_generation_prompt")
                        .and_then(Value::as_bool)
                        .unwrap_or(true)
                };
                let bridge = state.bridge.clone();
                let mid = resolved_id.clone();
                let rendered = tokio::task::spawn_blocking(move || {
                    bridge.render_chat_template(&mid, &messages, tools.as_deref(), &kwargs, add_gen)
                })
                .await;
                match rendered {
                    Ok(Ok(prompt)) => {
                        json["prompt"] = Value::String(prompt);
                    }
                    Ok(Err(e)) => {
                        return openai_error_response(
                            StatusCode::BAD_REQUEST,
                            &e.to_string(),
                            "invalid_request_error",
                            Some("chat_template_error"),
                            Some("messages"),
                        );
                    }
                    Err(_) => {
                        return openai_error_response(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "chat template render task failed",
                            "server_error",
                            None,
                            None,
                        );
                    }
                }
            }
        }
    }

    parts.headers.remove(header::CONTENT_LENGTH);
    let out_bytes = serde_json::to_vec(&json).unwrap_or_else(|_| raw.to_vec());
    next.run(Request::from_parts(parts, Body::from(out_bytes))).await
}

fn is_tool_choice_blocking_mcp(body: &Value, anthropic: bool) -> bool {
    match body.get("tool_choice") {
        Some(Value::String(s)) => s == "none",
        Some(Value::Object(o)) if anthropic => matches!(o.get("type").and_then(Value::as_str), Some("none" | "tool")),
        Some(Value::Object(o)) => o.contains_key("function") || o.get("type").and_then(Value::as_str) == Some("function"),
        _ => false,
    }
}

/// Injects cached MCP tools into the request so smg's tool parser and the
/// MIV prompt both see them (OpenAI, Anthropic, and Responses tool shapes).
fn merge_mcp_tools(state: &GatewayAppState, path: &str, body: &mut Value) {
    let anthropic = path == MESSAGES_PATH;
    if path == COMPLETIONS_PATH || !body.is_object() || is_tool_choice_blocking_mcp(body, anthropic) {
        return;
    }
    let Some(merged) = state.bridge.merged_mcp_tools_json("[]") else { return };
    let Ok(Value::Array(mcp)) = serde_json::from_str::<Value>(&merged) else { return };
    if mcp.is_empty() {
        return;
    }
    let tools = body
        .as_object_mut()
        .map(|o| o.entry("tools").or_insert_with(|| json!([])));
    let Some(Value::Array(tools)) = tools else { return };
    let name_of = |t: &Value| -> Option<String> {
        t.get("function")
            .and_then(|f| f.get("name"))
            .or_else(|| t.get("name"))
            .and_then(Value::as_str)
            .map(str::to_string)
    };
    let mut seen: Vec<String> = tools.iter().filter_map(name_of).collect();
    for t in mcp {
        let Some(f) = t.get("function") else { continue };
        let Some(name) = f.get("name").and_then(Value::as_str) else { continue };
        if seen.iter().any(|s| s == name) {
            continue;
        }
        seen.push(name.to_string());
        let desc = f.get("description").cloned().unwrap_or(Value::Null);
        let params = f.get("parameters").cloned().unwrap_or_else(|| json!({"type": "object"}));
        tools.push(match path {
            MESSAGES_PATH => json!({"name": name, "description": desc, "input_schema": params}),
            RESPONSES_PATH => json!({"type": "function", "name": name, "description": desc, "parameters": params}),
            _ => t.clone(),
        });
    }
}

pub(crate) async fn resolve_or_wake_model(
    state: &Arc<GatewayAppState>,
    requested: &str,
    path: &str,
    headers: &http::HeaderMap,
) -> Result<String, StructuredError> {
    match state.bridge.resolve_model(requested, path, headers)? {
        crate::ffi::ResolveModelOutcome::Loaded(id) => {
            state.ensure_model_registered(&id).await;
            Ok(id)
        }
        crate::ffi::ResolveModelOutcome::Yielded(canonical_id) => {
            let bridge = state.bridge.clone();
            let wake_id = canonical_id.clone();
            tokio::task::spawn_blocking(move || bridge.wake_yielded_model(&wake_id))
                .await
                .map_err(|_| StructuredError::internal())??;
            state.ensure_model_registered(&canonical_id).await;
            Ok(canonical_id)
        }
    }
}

pub fn miv_error_response(path: &str, err: &StructuredError) -> Response<Body> {
    let status = StatusCode::from_u16(err.http_status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let opt = |s: &str| (!s.is_empty()).then_some(s.to_string());
    let mut resp = if path.starts_with(MESSAGES_PATH) {
        anthropic_error_response(status, &err.error_type, &err.message, opt(&err.error_code).as_deref(), opt(&err.error_param).as_deref())
    } else {
        openai_error_response(status, &err.message, &err.error_type, opt(&err.error_code).as_deref(), opt(&err.error_param).as_deref())
    };
    if err.retry_after_1s {
        resp.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
    }
    resp
}

fn clamp_f64_field(obj: &mut serde_json::Map<String, Value>, key: &str, lo: f64, hi: f64) -> bool {
    let Some(v) = obj.get(key).and_then(Value::as_f64) else {
        return false;
    };
    let clamped = v.clamp(lo, hi);
    if (clamped - v).abs() > f64::EPSILON {
        obj.insert(key.into(), json!(clamped));
        return true;
    }
    false
}

fn smg_request_body(path: &str, json: &Value, model_supports_thinking: bool) -> (Value, bool) {
    let mut smg_json = json.clone();
    let mut smg_changed = false;
    if let Some(obj) = smg_json.as_object_mut() {
        // Clamp out-of-range sampling parameters on `smg_json` ONLY so SMG's
        // ValidatedJson passes requests through to C++ `clamp_sampling_params`.
        smg_changed |= clamp_f64_field(obj, "temperature", 0.0, 2.0);
        smg_changed |= clamp_f64_field(obj, "min_p", 0.0, 1.0);
        smg_changed |= clamp_f64_field(obj, "frequency_penalty", -2.0, 2.0);
        smg_changed |= clamp_f64_field(obj, "presence_penalty", -2.0, 2.0);
        if let Some(rp) = obj.get("repetition_penalty").and_then(Value::as_f64) {
            if rp > 2.0 {
                obj.insert("repetition_penalty".into(), json!(2.0));
                smg_changed = true;
            }
        }
        if let Some(tp) = obj.get("top_p").and_then(Value::as_f64) {
            if tp > 1.0 {
                obj.insert("top_p".into(), json!(1.0));
                smg_changed = true;
            } else if tp <= 0.0 {
                let temp_zero = obj
                    .get("temperature")
                    .and_then(Value::as_f64)
                    .is_some_and(|t| t == 0.0);
                obj.insert("top_p".into(), json!(if temp_zero { 1.0 } else { 0.0001 }));
                smg_changed = true;
            }
        }
        if let Some(tk) = obj.get("top_k").and_then(Value::as_i64) {
            if path == MESSAGES_PATH && tk <= 0 {
                obj.remove("top_k");
                smg_changed = true;
            } else if tk <= 0 && tk != -1 {
                obj.insert("top_k".into(), json!(-1));
                smg_changed = true;
            }
        }
        if let Some(stop_val) = obj.get_mut("stop") {
            match stop_val {
                Value::Null => {
                    obj.remove("stop");
                    smg_changed = true;
                }
                Value::String(s) if s.is_empty() => {
                    obj.remove("stop");
                    smg_changed = true;
                }
                Value::Array(arr) => {
                    let before_len = arr.len();
                    arr.retain(|v| v.as_str().is_some_and(|s| !s.is_empty()));
                    if arr.len() > 4 {
                        arr.truncate(4);
                    }
                    if arr.len() != before_len {
                        smg_changed = true;
                    }
                    if arr.is_empty() {
                        obj.remove("stop");
                        smg_changed = true;
                    }
                }
                _ => {}
            }
        }

        if path == MESSAGES_PATH {
            if obj.get("max_tokens").is_none_or(Value::is_null) {
                obj.insert("max_tokens".into(), json!(32768));
                smg_changed = true;
            }
            // Empty `{"thinking": {}}` or `null` has no `type` discriminator for smg's tagged enum.
            if obj.get("thinking").is_some_and(|t| {
                t.is_null() || t.as_object().is_some_and(|m| !m.contains_key("type"))
            }) {
                obj.remove("thinking");
                smg_changed = true;
            }
            if obj
                .get("thinking")
                .and_then(|t| t.get("type"))
                .and_then(Value::as_str)
                == Some("enabled")
            {
                let mut budget = obj
                    .get("thinking")
                    .and_then(|t| t.get("budget_tokens"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                if budget == 0 {
                    budget = 1024;
                    if let Some(tobj) = obj.get_mut("thinking").and_then(Value::as_object_mut) {
                        tobj.insert("budget_tokens".into(), json!(1024));
                        smg_changed = true;
                    }
                }
                let max_tok = obj
                    .get("max_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(32768);
                if max_tok <= budget {
                    obj.insert("max_tokens".into(), json!(budget + 1024));
                    smg_changed = true;
                }
            } else if !obj.contains_key("thinking") && model_supports_thinking {
                let explicit_off = obj.get("enable_thinking").and_then(Value::as_bool)
                    == Some(false)
                    || obj
                        .get("chat_template_kwargs")
                        .and_then(|k| k.get("enable_thinking"))
                        .and_then(Value::as_bool)
                        == Some(false)
                    || obj.get("thinking_budget").and_then(Value::as_i64) == Some(0);
                if !explicit_off {
                    obj.insert("thinking".into(), json!({"type": "adaptive"}));
                    smg_changed = true;
                }
            }
        }
    }
    if smg_json.is_object() && strip_media_for_smg(path, &mut smg_json) {
        smg_changed = true;
    }
    (smg_json, smg_changed)
}

enum PrepareOutcome {
    Ready(Arc<ReqCtx>, Request),
    EarlyResponse(Response<Body>),
}

/// Resolves and normalizes an incoming inference body into a downstream `ReqCtx` + `Request`.
#[allow(clippy::too_many_arguments)]
async fn prepare_and_build_ctx(
    state: &Arc<GatewayAppState>,
    path: &str,
    raw: Bytes,
    mut parts: http::request::Parts,
    mut json: Value,
    resolved_model_id: &str,
    display_model: &str,
    is_stream: bool,
    mut changed: bool,
    shared_cancelled: Option<Arc<AtomicBool>>,
    outer_ctx: Option<&Arc<ReqCtx>>,
) -> Result<PrepareOutcome, Response<Body>> {
    // MarkItDown inline `type: "file"` / `"input_file"` preprocessing before `compat::normalize`.
    if json.is_object() && matches!(path, CHAT_PATH | RESPONSES_PATH) {
        match preprocess_markitdown_files(state, path, &mut json).await {
            Ok(md_mutated) => changed |= md_mutated,
            Err(err_resp) => return Err(err_resp),
        }
    }

    // Pre-fetch `previous_response_id` chain so omitted `instructions` & `tools`
    // are inherited into `json` BEFORE `compat::normalize` and `smg_request_body`.
    let mut prefetched_chain = if path == RESPONSES_PATH && json.is_object() {
        match prefetch_and_inherit_responses_chain(state, &mut json).await {
            Ok((chain_opt, inherited)) => {
                changed |= inherited;
                chain_opt
            }
            Err(err) => return Err(miv_error_response(path, &err)),
        }
    } else {
        None
    };

    let before = json.get("tools").map(|t| t.as_array().map_or(0, Vec::len));
    merge_mcp_tools(state, path, &mut json);
    match compat::normalize(path, &mut json) {
        Ok(normalized) => changed |= normalized,
        Err(err) => return Err(miv_error_response(path, &err)),
    }

    let mut injected_compaction = None;
    if path == MESSAGES_PATH && json.get("context_management").is_some_and(Value::is_object) {
        match crate::compaction::apply_anthropic_context_management(
            state,
            &parts.headers,
            &mut json,
            resolved_model_id,
            display_model,
            is_stream,
        )
        .await
        {
            Ok(crate::compaction::ContextManagementAction::Continue {
                mutated, injected, ..
            }) => {
                changed |= mutated;
                injected_compaction = injected;
            }
            Ok(crate::compaction::ContextManagementAction::EarlyResponse(resp)) => {
                return Ok(PrepareOutcome::EarlyResponse(resp));
            }
            Err(err) => return Err(miv_error_response(path, &err)),
        }
    } else if path == RESPONSES_PATH && json.get("context_management").is_some_and(Value::is_array) {
        match crate::compaction::apply_responses_context_management(
            state,
            &parts.headers,
            &mut json,
            resolved_model_id,
            prefetched_chain.as_ref(),
        )
        .await
        {
            Ok(crate::compaction::ContextManagementAction::Continue {
                mutated,
                injected,
                cleared_responses_chain,
            }) => {
                changed |= mutated;
                injected_compaction = injected;
                if cleared_responses_chain {
                    prefetched_chain = None;
                }
            }
            Ok(crate::compaction::ContextManagementAction::EarlyResponse(resp)) => {
                return Ok(PrepareOutcome::EarlyResponse(resp));
            }
            Err(err) => return Err(miv_error_response(path, &err)),
        }
    }
    let miv_body =
        if changed || json.get("tools").map(|t| t.as_array().map_or(0, Vec::len)) != before {
            Bytes::from(serde_json::to_vec(&json).unwrap_or_else(|_| raw.to_vec()))
        } else {
            raw
        };

    let model_supports_thinking =
        !resolved_model_id.is_empty() && state.model_has_reasoning_parser(resolved_model_id);
    let (mut smg_json, mut smg_changed) =
        smg_request_body(path, &json, model_supports_thinking);

    let resolved_messages_json = if path == RESPONSES_PATH {
        if let Some(prev_id) = json.get("previous_response_id").and_then(Value::as_str) {
            if let Some((sid, shash)) = state
                .response_sessions
                .lock()
                .ok()
                .and_then(|mut m| m.get_cloned(&prev_id.to_string()))
            {
                if let Ok(hv) = HeaderValue::from_str(&format!("{sid}|{shash}")) {
                    parts.headers.insert("x-miv-inherited-session", hv);
                }
            }
        }
        match finalize_responses_history(state, &json, prefetched_chain.as_ref()).await {
            Ok(history) => history,
            Err(err) => return Err(miv_error_response(path, &err)),
        }
    } else {
        None
    };
    let prompt_token_ids = if path == COMPLETIONS_PATH && smg_json.is_object() {
        match extract_completion_token_prompt(&mut smg_json) {
            Ok(Some(ids)) => {
                smg_changed = true;
                Some(ids)
            }
            Ok(None) => None,
            Err(err) => return Err(miv_error_response(path, &err)),
        }
    } else {
        None
    };
    let smg_body = if smg_changed {
        Bytes::from(serde_json::to_vec(&smg_json).unwrap_or_else(|_| miv_body.to_vec()))
    } else {
        miv_body.clone()
    };

    parts.headers.remove(header::CONTENT_LENGTH);
    let mut miv_headers = parts.headers.clone();
    parts.headers.remove("x-miv-inherited-session");
    let ctx = Arc::new(ReqCtx {
        id: ReqCtx::next_id(),
        path: path.to_string(),
        headers: std::mem::take(&mut miv_headers),
        body: miv_body,
        json,
        prompt_token_ids,
        resolved_messages_json,
        resp_headers: Mutex::new(Vec::new()),
        prepared_session: Mutex::new(None),
        l3_turn: Mutex::new(None),
        error: Mutex::new(None),
        stream_error: Mutex::new(None),
        stream_handle: Mutex::new(None),
        injected_compaction: Mutex::new(injected_compaction),
        delegate: Mutex::new(None),
        aborted: AtomicBool::new(false),
        cancelled: shared_cancelled.unwrap_or_else(|| Arc::new(AtomicBool::new(false))),
        submitted: AtomicBool::new(false),
        submitted_notify: Notify::new(),
        l3_capture_enabled: AtomicBool::new(false),
        has_error: AtomicBool::new(false),
    });
    if let Some(outer) = outer_ctx {
        if let Ok(mut g) = outer.delegate.lock() {
            *g = Some(ctx.clone());
        }
        if outer.cancelled.load(Ordering::Acquire) {
            ctx.cancel();
        }
    }
    Ok(PrepareOutcome::Ready(ctx, Request::from_parts(parts, Body::from(smg_body))))
}

async fn finish_non_stream_response(
    state_inner: &Arc<GatewayAppState>,
    path_inner: &str,
    ctx_inner: &Arc<ReqCtx>,
    echo_inner: Option<&str>,
    mut resp: Response<Body>,
) -> Response<Body> {
    if let Some(err) = ctx_inner.error.lock().ok().and_then(|mut e| e.take()) {
        return miv_error_response(path_inner, &err);
    }
    if let Some(msg) = ctx_inner
        .stream_error
        .lock()
        .ok()
        .and_then(|mut g| g.take())
    {
        let err = StructuredError {
            http_status: 500,
            error_type: if path_inner.starts_with(MESSAGES_PATH) {
                "api_error"
            } else {
                "server_error"
            }
            .into(),
            error_code: "generation_failed".into(),
            error_param: String::new(),
            message: msg,
            retry_after_1s: false,
        };
        return miv_error_response(path_inner, &err);
    }
    if let Ok(hs) = ctx_inner.resp_headers.lock() {
        for (k, v) in hs.iter() {
            if let Ok(hv) = HeaderValue::from_str(v) {
                resp.headers_mut().insert(*k, hv);
            }
        }
    }
    if path_inner.starts_with(MESSAGES_PATH) && resp.status().as_u16() >= 400 {
        return ensure_anthropic_error_envelope(resp).await;
    }
    let injected = ctx_inner
        .injected_compaction
        .lock()
        .ok()
        .and_then(|mut g| g.take());
    let has_l3_turn = matches!(path_inner, CHAT_PATH | MESSAGES_PATH)
        && ctx_inner.l3_turn.lock().ok().is_some_and(|g| g.is_some());
    if resp.status() == StatusCode::OK
        && (path_inner == RESPONSES_PATH
            || echo_inner.is_some()
            || has_l3_turn
            || injected.is_some())
    {
        let (mut rparts, rbody) = resp.into_parts();
        let Ok(bytes) = to_bytes(rbody, MAX_INFERENCE_BODY_BYTES).await else {
            return openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "response body read failed",
                "server_error",
                None,
                None,
            );
        };
        let mut out_bytes = bytes;
        if let Ok(mut v) = serde_json::from_slice::<Value>(&out_bytes) {
            if has_l3_turn {
                record_l3_from_response_json(state_inner, path_inner, ctx_inner, &v);
            }
            let mut body_mutated = false;
            if let Some(inj) = injected {
                match inj {
                    crate::compaction::InjectedCompaction::Anthropic { summary } => {
                        if let Some(arr) = v.get_mut("content").and_then(Value::as_array_mut) {
                            arr.insert(
                                0,
                                json!({
                                    "type": "compaction",
                                    "content": summary,
                                }),
                            );
                            body_mutated = true;
                        }
                    }
                    crate::compaction::InjectedCompaction::Responses {
                        id,
                        encrypted_content,
                    } => {
                        if let Some(arr) = v.get_mut("output").and_then(Value::as_array_mut) {
                            arr.insert(
                                0,
                                json!({
                                    "id": id,
                                    "type": "compaction",
                                    "encrypted_content": encrypted_content,
                                }),
                            );
                            body_mutated = true;
                        }
                    }
                }
            }
            if path_inner == RESPONSES_PATH {
                if let Some(id) = v.get("id").and_then(Value::as_str) {
                    if let Some(ps) =
                        ctx_inner.prepared_session.lock().ok().and_then(|g| g.clone())
                    {
                        if let Ok(mut rs) = state_inner.response_sessions.lock() {
                            rs.insert(id.to_string(), ps);
                        }
                    }
                    if let Some(em) = echo_inner {
                        if let Ok(mut rm) = state_inner.response_models.lock() {
                            rm.insert(id.to_string(), em.to_string());
                        }
                    }
                }
            }
            if let Some(em) = echo_inner {
                body_mutated |= keepalive::rewrite_model_in_json(&mut v, em);
            }
            if body_mutated {
                if let Ok(vec) = serde_json::to_vec(&v) {
                    rparts.headers.remove(header::CONTENT_LENGTH);
                    out_bytes = Bytes::from(vec);
                }
            }
        }
        resp = Response::from_parts(rparts, Body::from(out_bytes));
    }
    resp
}

async fn extract_error_fields_for_sse(resp: Response<Body>) -> (String, String) {
    let status = resp.status();
    if let Ok(bytes) = to_bytes(resp.into_body(), 256 * 1024).await {
        if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
            if let Some(err_obj) = v.get("error").and_then(Value::as_object) {
                let et = err_obj
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("server_error")
                    .to_string();
                let msg = err_obj
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("request failed")
                    .to_string();
                return (et, msg);
            }
        }
    }
    ("server_error".to_string(), format!("upstream status {status}"))
}

async fn finish_sse_error_check(
    path: &str,
    ctx: &Arc<ReqCtx>,
    mut resp: Response<Body>,
) -> Result<Response<Body>, (String, String)> {
    if let Some(err) = ctx.error.lock().ok().and_then(|mut e| e.take()) {
        let et = if path.starts_with(MESSAGES_PATH) && err.http_status >= 500 {
            "api_error".to_string()
        } else {
            err.error_type
        };
        return Err((et, err.message));
    }
    if let Ok(hs) = ctx.resp_headers.lock() {
        for (k, v) in hs.iter() {
            if let Ok(hv) = HeaderValue::from_str(v) {
                resp.headers_mut().insert(*k, hv);
            }
        }
    }
    if resp.status().as_u16() >= 400 {
        return Err(extract_error_fields_for_sse(resp).await);
    }
    let is_sse = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.starts_with("text/event-stream"));
    if !is_sse {
        return Err(("server_error".to_string(), "expected event-stream response".to_string()));
    }
    Ok(resp)
}

/// Wraps the smg data plane: buffers inference bodies, runs Aux hooks,
/// normalizes cross-harness quirks, injects MCP tools, scopes the per-request
/// MIV context, and applies protocol-aware keepalives + model/error rewrites.
pub async fn inference_ctx_layer(
    State(state): State<Arc<GatewayAppState>>,
    req: Request,
    next: Next,
) -> Response<Body> {
    let path = req.uri().path().to_string();
    if req.method() == http::Method::POST
        && matches!(path.as_str(), TOKENIZE_PATH | DETOKENIZE_PATH)
    {
        return intercept_tokenize_or_detokenize(state, req, next).await;
    }
    let is_inference = req.method() == http::Method::POST
        && matches!(
            path.as_str(),
            CHAT_PATH | MESSAGES_PATH | RESPONSES_PATH | COMPLETIONS_PATH
        );
    if !is_inference {
        return next.run(req).await;
    }
    let (parts, body) = req.into_parts();
    let Ok(raw) = to_bytes(body, MAX_INFERENCE_BODY_BYTES).await else {
        let r = openai_error_response(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Request body too large",
            "invalid_request_error",
            Some("payload_too_large"),
            None,
        );
        return if path.starts_with(MESSAGES_PATH) {
            ensure_anthropic_error_envelope(r).await
        } else {
            r
        };
    };

    // Claude Code nested `WebSearch` interception -> Aux `/internal/anthropic/web_search`.
    if path == MESSAGES_PATH && state.bridge.is_anthropic_web_search_request(&raw) {
        let st = state.clone();
        let aux_ready = tokio::task::spawn_blocking(move || st.bridge.aux_upstream(true))
            .await
            .ok()
            .flatten()
            .is_some();
        if aux_ready {
            let mut ws_parts = parts.clone();
            if let Ok(ws_uri) = Uri::from_maybe_shared("/internal/anthropic/web_search") {
                ws_parts.uri = ws_uri;
                let ws_resp = crate::aux_proxy::proxy(
                    state.clone(),
                    Request::from_parts(ws_parts, Body::from(raw.clone())),
                    false,
                )
                .await;
                if ws_resp.status() == StatusCode::OK {
                    return ws_resp;
                }
            }
        }
    }

    let mut json: Value = serde_json::from_slice(&raw).unwrap_or(Value::Null);
    if path == CHAT_PATH
        && json
            .get("model")
            .and_then(Value::as_str)
            .is_some_and(|m| m.eq_ignore_ascii_case("markitdown"))
    {
        return crate::aux_proxy::proxy(state, Request::from_parts(parts, Body::from(raw)), false)
            .await;
    }
    if json.is_object() {
        if let Err(err) = validate_structured_format(&path, &json) {
            return miv_error_response(&path, &err);
        }
        if let Err(err) = validate_pre_sse_controls(&json) {
            return miv_error_response(&path, &err);
        }
    }
    state.sync_models().await;

    let is_stream = json.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let keepalive_mode =
        KeepaliveMode::from_config(state.bridge.server_config().effective_keepalive_mode());

    let mut changed = false;
    let mut echo_model: Option<String> = None;
    let mut resolved_model_id = String::new();
    let mut display_model = String::new();
    let mut pending_yield_wake: Option<tokio::task::JoinHandle<Result<(), StructuredError>>> = None;

    if let Some(obj) = json.as_object_mut() {
        // Route by MIV's model resolution so smg sees the canonical loaded id,
        // while preserving `requested` to echo back to strict clients.
        let requested = obj.get("model").and_then(Value::as_str).unwrap_or("").to_string();
        match state.bridge.resolve_model(&requested, &path, &parts.headers) {
            Ok(crate::ffi::ResolveModelOutcome::Loaded(id)) => {
                if state.is_echoable_alias(&requested, &id) {
                    display_model = requested.clone();
                    echo_model = Some(requested);
                } else {
                    display_model = id.clone();
                }
                if id != obj.get("model").and_then(Value::as_str).unwrap_or("") {
                    obj.insert("model".into(), Value::String(id.clone()));
                    changed = true;
                }
                resolved_model_id = id;
            }
            Ok(crate::ffi::ResolveModelOutcome::Yielded(canonical_id)) => {
                if state.is_echoable_alias(&requested, &canonical_id) {
                    display_model = requested.clone();
                    echo_model = Some(requested);
                } else {
                    display_model = canonical_id.clone();
                }
                if canonical_id != obj.get("model").and_then(Value::as_str).unwrap_or("") {
                    obj.insert("model".into(), Value::String(canonical_id.clone()));
                    changed = true;
                }
                resolved_model_id = canonical_id.clone();

                let bridge = state.bridge.clone();
                let wake_id = canonical_id;
                let mut wake_task =
                    tokio::task::spawn_blocking(move || bridge.wake_yielded_model(&wake_id));

                if keepalive_mode == KeepaliveMode::Off {
                    match wake_task.await {
                        Ok(Ok(())) => {}
                        Ok(Err(err)) => return miv_error_response(&path, &err),
                        Err(_) => return miv_error_response(&path, &StructuredError::internal()),
                    }
                } else {
                    let grace = if is_stream {
                        keepalive::SSE_INITIAL_PEEK_GRACE
                    } else {
                        Duration::from_millis(250)
                    };
                    match tokio::time::timeout(grace, &mut wake_task).await {
                        Ok(Ok(Ok(()))) => {}
                        Ok(Ok(Err(err))) => return miv_error_response(&path, &err),
                        Ok(Err(_)) => {
                            return miv_error_response(&path, &StructuredError::internal())
                        }
                        Err(_) => pending_yield_wake = Some(wake_task),
                    }
                }
            }
            Err(err) => return miv_error_response(&path, &err),
        }
    }

    if pending_yield_wake.is_none() && !resolved_model_id.is_empty() {
        state.ensure_model_registered(&resolved_model_id).await;
    }

    if let Some(wake_task) = pending_yield_wake {
        if !is_stream {
            let outer_ctx = Arc::new(ReqCtx::new_wake_placeholder(&path, &parts.headers, true));
            let state_inner = state.clone();
            let path_inner = path.clone();
            let outer_inner = outer_ctx.clone();
            let echo_inner = echo_model.clone();
            let display_inner = display_model.clone();
            let resolved_inner = resolved_model_id;
            let fut = async move {
                match wake_task.await {
                    Ok(Ok(())) => {}
                    Ok(Err(err)) => return miv_error_response(&path_inner, &err),
                    Err(_) => {
                        return miv_error_response(&path_inner, &StructuredError::internal())
                    }
                }
                state_inner.ensure_model_registered(&resolved_inner).await;
                let (ctx_inner, req_inner) = match prepare_and_build_ctx(
                    &state_inner,
                    &path_inner,
                    raw,
                    parts,
                    json,
                    &resolved_inner,
                    &display_inner,
                    false,
                    changed,
                    Some(outer_inner.cancelled.clone()),
                    Some(&outer_inner),
                )
                .await
                {
                    Ok(PrepareOutcome::Ready(ctx, req)) => (ctx, req),
                    Ok(PrepareOutcome::EarlyResponse(early)) => return early,
                    Err(err_resp) => return err_resp,
                };
                let resp = {
                    let _tbl_guard = CtxTableGuard(ctx_inner.id);
                    CURRENT.scope(ctx_inner.clone(), next.run(req_inner)).await
                };
                finish_non_stream_response(
                    &state_inner,
                    &path_inner,
                    &ctx_inner,
                    echo_inner.as_deref(),
                    resp,
                )
                .await
            };
            return keepalive::run_with_json_keepalive(
                state,
                path,
                outer_ctx,
                keepalive_mode,
                fut,
            )
            .await;
        }

        // Streaming cold-wake: wake exceeded `SSE_INITIAL_PEEK_GRACE`, so commit
        // 200 SSE immediately and emit keepalives while wake + prefill proceed.
        let pre_id = (keepalive_mode == KeepaliveMode::Chunk)
            .then(|| keepalive::mint_keepalive_id(&path))
            .flatten();
        let created_ts = keepalive::unix_timestamp_secs();
        let outer_ctx = Arc::new(ReqCtx::new_wake_placeholder(&path, &parts.headers, false));
        let dc_guard = DisconnectCancelGuard::new(outer_ctx.clone());

        enum PreWakePhase {
            SendInitial(tokio::task::JoinHandle<Result<(), StructuredError>>),
            WaitingWake(tokio::task::JoinHandle<Result<(), StructuredError>>),
            Forwarding(keepalive::AdaptedSseStream),
            Done,
        }

        struct PreWakeStreamState {
            phase: PreWakePhase,
            state: Arc<GatewayAppState>,
            path: String,
            raw: Option<Bytes>,
            parts: Option<http::request::Parts>,
            json: Option<Value>,
            resolved_model_id: String,
            changed: bool,
            echo_model: Option<String>,
            display_model: String,
            mode: KeepaliveMode,
            pre_id: Option<String>,
            created_ts: u64,
            outer_ctx: Arc<ReqCtx>,
            next: Option<Next>,
            dc_guard: DisconnectCancelGuard,
        }

        let init = PreWakeStreamState {
            phase: PreWakePhase::SendInitial(wake_task),
            state,
            path,
            raw: Some(raw),
            parts: Some(parts),
            json: Some(json),
            resolved_model_id,
            changed,
            echo_model,
            display_model,
            mode: keepalive_mode,
            pre_id,
            created_ts,
            outer_ctx,
            next: Some(next),
            dc_guard,
        };

        let body_stream = stream::unfold(init, |mut st| async move {
            loop {
                match std::mem::replace(&mut st.phase, PreWakePhase::Done) {
                    PreWakePhase::SendInitial(wake_handle) => {
                        st.phase = PreWakePhase::WaitingWake(wake_handle);
                        if let Some(frame) = keepalive::make_pre_wake_keepalive_frame(
                            st.mode,
                            &st.path,
                            st.pre_id.as_deref(),
                            st.created_ts,
                            &st.display_model,
                            true,
                        ) {
                            return Some((Ok::<Bytes, axum::Error>(frame), st));
                        }
                    }
                    PreWakePhase::WaitingWake(mut handle) => {
                        match tokio::time::timeout(keepalive::SSE_KEEPALIVE_INTERVAL, &mut handle)
                            .await
                        {
                            Err(_) => {
                                st.phase = PreWakePhase::WaitingWake(handle);
                                if let Some(frame) = keepalive::make_pre_wake_keepalive_frame(
                                    st.mode,
                                    &st.path,
                                    st.pre_id.as_deref(),
                                    st.created_ts,
                                    &st.display_model,
                                    false,
                                ) {
                                    return Some((Ok(frame), st));
                                }
                            }
                            Ok(wake_res) => {
                                match wake_res {
                                    Ok(Ok(())) => {}
                                    Ok(Err(err)) => {
                                        st.dc_guard.disarm();
                                        let et = if st.path.starts_with(MESSAGES_PATH)
                                            && err.http_status >= 500
                                        {
                                            "api_error"
                                        } else {
                                            err.error_type.as_str()
                                        };
                                        return Some((
                                            Ok(keepalive::format_sse_error_frame(
                                                &st.path,
                                                et,
                                                &err.message,
                                            )),
                                            st,
                                        ));
                                    }
                                    Err(_) => {
                                        st.dc_guard.disarm();
                                        return Some((
                                            Ok(keepalive::format_sse_error_frame(
                                                &st.path,
                                                "server_error",
                                                "model wake failed",
                                            )),
                                            st,
                                        ));
                                    }
                                }
                                st.state.ensure_model_registered(&st.resolved_model_id).await;
                                let Some(raw) = st.raw.take() else { return None };
                                let Some(parts) = st.parts.take() else { return None };
                                let Some(json) = st.json.take() else { return None };
                                let Some(next_mw) = st.next.take() else { return None };
                                let (ctx_inner, req_inner) = match prepare_and_build_ctx(
                                    &st.state,
                                    &st.path,
                                    raw,
                                    parts,
                                    json,
                                    &st.resolved_model_id,
                                    &st.display_model,
                                    true,
                                    st.changed,
                                    Some(st.outer_ctx.cancelled.clone()),
                                    Some(&st.outer_ctx),
                                )
                                .await
                                {
                                    Ok(PrepareOutcome::Ready(ctx, req)) => (ctx, req),
                                    Ok(PrepareOutcome::EarlyResponse(early)) => {
                                        st.dc_guard.disarm();
                                        st.phase = PreWakePhase::Forwarding(Box::pin(
                                            early.into_body().into_data_stream(),
                                        ));
                                        continue;
                                    }
                                    Err(err_resp) => {
                                        st.dc_guard.disarm();
                                        let (et, msg) =
                                            extract_error_fields_for_sse(err_resp).await;
                                        return Some((
                                            Ok(keepalive::format_sse_error_frame(
                                                &st.path, &et, &msg,
                                            )),
                                            st,
                                        ));
                                    }
                                };
                                let resp = {
                                    let _tbl_guard = CtxTableGuard(ctx_inner.id);
                                    CURRENT
                                        .scope(ctx_inner.clone(), next_mw.run(req_inner))
                                        .await
                                };
                                let resp = match finish_sse_error_check(&st.path, &ctx_inner, resp)
                                    .await
                                {
                                    Ok(r) => r,
                                    Err((et, msg)) => {
                                        st.dc_guard.disarm();
                                        return Some((
                                            Ok(keepalive::format_sse_error_frame(
                                                &st.path, &et, &msg,
                                            )),
                                            st,
                                        ));
                                    }
                                };
                                match keepalive::build_adapted_sse_stream(
                                    st.state.clone(),
                                    st.path.clone(),
                                    ctx_inner,
                                    st.echo_model.clone(),
                                    st.display_model.clone(),
                                    st.mode,
                                    resp.into_body(),
                                    st.pre_id.take(),
                                    true,
                                )
                                .await
                                {
                                    Ok(adapted) => {
                                        st.dc_guard.disarm();
                                        st.phase = PreWakePhase::Forwarding(adapted);
                                    }
                                    Err(err) => {
                                        st.dc_guard.disarm();
                                        let et = if st.path.starts_with(MESSAGES_PATH)
                                            && err.http_status >= 500
                                        {
                                            "api_error"
                                        } else {
                                            err.error_type.as_str()
                                        };
                                        return Some((
                                            Ok(keepalive::format_sse_error_frame(
                                                &st.path,
                                                et,
                                                &err.message,
                                            )),
                                            st,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                    PreWakePhase::Forwarding(mut adapted) => {
                        if let Some(item) = adapted.next().await {
                            st.phase = PreWakePhase::Forwarding(adapted);
                            return Some((item, st));
                        }
                        return None;
                    }
                    PreWakePhase::Done => return None,
                }
            }
        });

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
        return resp;
    }

    let (ctx, req) = match prepare_and_build_ctx(
        &state,
        &path,
        raw,
        parts,
        json,
        &resolved_model_id,
        &display_model,
        is_stream,
        changed,
        None,
        None,
    )
    .await
    {
        Ok(PrepareOutcome::Ready(ctx, req)) => (ctx, req),
        Ok(PrepareOutcome::EarlyResponse(early)) => return early,
        Err(err_resp) => return err_resp,
    };

    if !is_stream {
        let state_inner = state.clone();
        let path_inner = path.clone();
        let ctx_inner = ctx.clone();
        let echo_inner = echo_model.clone();
        let fut = async move {
            let resp = {
                let _tbl_guard = CtxTableGuard(ctx_inner.id);
                CURRENT.scope(ctx_inner.clone(), next.run(req)).await
            };
            finish_non_stream_response(
                &state_inner,
                &path_inner,
                &ctx_inner,
                echo_inner.as_deref(),
                resp,
            )
            .await
        };
        return keepalive::run_with_json_keepalive(state, path, ctx, keepalive_mode, fut).await;
    }

    let mut dc_guard = DisconnectCancelGuard::new(ctx.clone());
    let mut resp = {
        let _tbl_guard = CtxTableGuard(ctx.id);
        CURRENT.scope(ctx.clone(), next.run(req)).await
    };
    if let Some(err) = ctx.error.lock().ok().and_then(|mut e| e.take()) {
        dc_guard.disarm();
        return miv_error_response(&path, &err);
    }
    if let Ok(hs) = ctx.resp_headers.lock() {
        for (k, v) in hs.iter() {
            if let Ok(hv) = HeaderValue::from_str(v) {
                resp.headers_mut().insert(*k, hv);
            }
        }
    }
    if path.starts_with(MESSAGES_PATH) && resp.status().as_u16() >= 400 {
        dc_guard.disarm();
        return ensure_anthropic_error_envelope(resp).await;
    }
    match keepalive::wrap_sse_response(
        state,
        path.clone(),
        ctx,
        echo_model,
        display_model,
        keepalive_mode,
        resp,
    )
    .await
    {
        Ok(sse_resp) => {
            dc_guard.disarm();
            sse_resp
        }
        Err(err) => {
            dc_guard.disarm();
            miv_error_response(&path, &err)
        }
    }
}

// ---------------------------------------------------------------------------
// MIV chat-parameter builder (shared by generate + count_tokens/input_tokens)
// ---------------------------------------------------------------------------

/// Owned backing storage for a `MivChatRequestParams`.
pub struct ChatParams {
    pub path: &'static str,
    pub body: Bytes,
    pub messages_json: Option<String>,
    pub tools_json: Option<String>,
    pub instructions: Option<String>,
    pub headers: HeaderMap,
    pub has_constraint: bool,
    pub best_effort_json: bool,
    pub schema_hint: Option<String>,
    pub cancel_flag: Option<Arc<AtomicBool>>,
    pub return_logprobs: bool,
    pub top_logprobs: i32,
}

unsafe extern "C" fn chat_is_cancelled_cb(ctx: *const std::ffi::c_void) -> bool {
    if ctx.is_null() {
        return false;
    }
    // SAFETY: `cancel_ctx` borrows `self.cancel_flag`'s `AtomicBool` for the
    // duration of the synchronous `with_c` FFI call.
    let flag = unsafe { &*(ctx.cast::<AtomicBool>()) };
    flag.load(Ordering::Acquire)
}

impl ChatParams {
    /// Returns `None` for requests MIV cannot prepare from the raw body alone
    /// (Responses continuation via `previous_response_id`, whose history lives
    /// in smg's response store); those use the smg-rendered tokens instead.
    pub fn from_request(
        path: &str,
        headers: &HeaderMap,
        body: &Bytes,
        json: &Value,
        has_constraint: bool,
        resolved_messages: Option<&str>,
    ) -> Option<Self> {
        let path: &'static str = match path {
            p if p.starts_with(MESSAGES_PATH) => MESSAGES_PATH,
            p if p.starts_with(RESPONSES_PATH) => RESPONSES_PATH,
            CHAT_PATH => CHAT_PATH,
            _ => return None,
        };
        let (mut messages_json, mut tools_json, mut instructions) = (None, None, None);
        if path == RESPONSES_PATH {
            if let Some(m) = resolved_messages {
                messages_json = Some(m.to_string());
            } else {
                if json.get("previous_response_id").is_some_and(|v| !v.is_null()) {
                    return None;
                }
                messages_json = Some(responses_input_to_messages(json.get("input")?).to_string());
            }
            tools_json = json.get("tools").and_then(Value::as_array).map(|t| responses_tools_to_openai(t).to_string());
            instructions = json.get("instructions").and_then(Value::as_str).map(str::to_string);
        }
        Some(Self {
            path,
            body: body.clone(),
            messages_json,
            tools_json,
            instructions,
            headers: headers.clone(),
            has_constraint,
            best_effort_json: false,
            schema_hint: None,
            cancel_flag: None,
            return_logprobs: false,
            top_logprobs: 0,
        })
    }

    /// Calls `f` with a C view borrowing `self`.
    pub fn with_c<R>(&self, f: impl FnOnce(&MivChatRequestParams) -> R) -> R {
        let hp = HeaderPairs::from_http(&self.headers);
        let s = |o: &Option<String>| o.as_deref().map_or((ptr::null(), 0), |v| (v.as_ptr().cast(), v.len()));
        let (msgs, msgs_len) = s(&self.messages_json);
        let (tools, tools_len) = s(&self.tools_json);
        let (instr, instr_len) = s(&self.instructions);
        let (hint, hint_len) = s(&self.schema_hint);
        let (is_cancelled, cancel_ctx) = match self.cancel_flag.as_ref() {
            Some(flag) => (
                Some(chat_is_cancelled_cb as unsafe extern "C" fn(*const std::ffi::c_void) -> bool),
                Arc::as_ptr(flag).cast(),
            ),
            None => (None, ptr::null()),
        };
        let p = MivChatRequestParams {
            model_id: ptr::null(),
            model_id_len: 0,
            request_path: self.path.as_ptr().cast(),
            request_path_len: self.path.len(),
            raw_body_json: self.body.as_ptr().cast(),
            raw_body_json_len: self.body.len(),
            messages_json: msgs,
            messages_json_len: msgs_len,
            tools_json: tools,
            tools_json_len: tools_len,
            template_kwargs_json: ptr::null(),
            template_kwargs_json_len: 0,
            extra_instructions: instr,
            extra_instructions_len: instr_len,
            headers: hp.as_ptr(),
            headers_count: hp.len(),
            cache_control_msg_indices: ptr::null(),
            cache_control_msg_indices_len: 0,
            tools_pinned: false,
            system_pinned: false,
            is_anthropic: self.path == MESSAGES_PATH,
            // MCP tools were already merged into the body at the edge.
            merge_mcp_tools: false,
            has_structured_constraint: self.has_constraint && !self.best_effort_json,
            best_effort_json: self.best_effort_json,
            schema_hint: hint,
            schema_hint_len: hint_len,
            default_max_tokens: 0,
            is_cancelled,
            cancel_ctx,
            return_logprobs: self.return_logprobs,
            top_logprobs: self.top_logprobs,
        };
        f(&p)
    }
}

fn is_image_content_part(part: &Value) -> bool {
    matches!(
        part.get("type").and_then(Value::as_str),
        Some("input_image" | "image_url" | "image")
    )
}

fn content_parts_preserving_images(content: &Value, is_tool_output: bool) -> Value {
    if let Value::Array(parts) = content {
        if parts.iter().any(is_image_content_part) {
            let mut normalized = Vec::with_capacity(parts.len());
            for p in parts {
                if is_image_content_part(p) {
                    normalized.push(p.clone());
                } else if let Some(text) = p
                    .get("text")
                    .or_else(|| p.get("refusal"))
                    .and_then(Value::as_str)
                {
                    if !text.is_empty() {
                        normalized.push(json!({"type": "text", "text": text}));
                    }
                }
            }
            return Value::Array(normalized);
        }
    }
    if is_tool_output {
        tool_output_text_of_parts(content)
    } else {
        text_of_parts(content)
    }
}

fn text_of_parts(content: &Value) -> Value {
    match content {
        Value::Array(parts) => Value::String(
            parts
                .iter()
                .filter_map(|p| {
                    p.get("text")
                        .or_else(|| p.get("refusal"))
                        .and_then(Value::as_str)
                })
                .collect::<Vec<_>>()
                .join("\n"),
        ),
        Value::Object(_) => Value::String(content.to_string()),
        other => other.clone(),
    }
}

fn tool_output_text_of_parts(content: &Value) -> Value {
    match content {
        Value::Array(parts) => Value::String(
            parts
                .iter()
                .filter_map(|p| {
                    if matches!(
                        p.get("type").and_then(Value::as_str),
                        Some("input_image" | "image_url" | "image")
                    ) {
                        Some("[image attachment]")
                    } else {
                        p.get("text")
                            .or_else(|| p.get("refusal"))
                            .and_then(Value::as_str)
                    }
                })
                .collect::<Vec<_>>()
                .join("\n"),
        ),
        Value::Object(_) => Value::String(content.to_string()),
        Value::Null => Value::String(String::new()),
        other => other.clone(),
    }
}

fn decode_smg_reasoning_blob(blob: &str) -> Option<String> {
    use base64::Engine as _;
    let payload = blob.strip_prefix("smg-reasoning-v1.")?;
    let bytes = base64::engine::general_purpose::STANDARD.decode(payload).ok()?;
    String::from_utf8(bytes).ok()
}

fn extract_reasoning_item_text(it: &Value) -> Option<String> {
    let mut text = it
        .get("content")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default();
    if text.is_empty() {
        text = it
            .get("encrypted_content")
            .and_then(Value::as_str)
            .and_then(decode_smg_reasoning_blob)
            .unwrap_or_default();
    }
    if text.is_empty() {
        text = it
            .get("summary")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|p| {
                        p.as_str().or_else(|| {
                            matches!(
                                p.get("type").and_then(Value::as_str),
                                None | Some("summary_text" | "text")
                            )
                            .then(|| p.get("text").and_then(Value::as_str))
                            .flatten()
                        })
                    })
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .unwrap_or_default();
    }
    (!text.is_empty()).then_some(text)
}

/// Converts a Responses `input` (string or item list) into chat messages,
/// merging consecutive assistant-side items (`reasoning`, `message`, `function_call`)
/// into a single assistant turn so Jinja templates receive one coherent turn.
pub fn responses_input_to_messages(input: &Value) -> Value {
    let Value::Array(items) = input else {
        return json!([{"role": "user", "content": input}]);
    };
    let mut out: Vec<Value> = Vec::with_capacity(items.len());
    for it in items {
        match it.get("type").and_then(Value::as_str) {
            Some("function_call" | "custom_tool_call") => {
                let arguments = if it["type"] == "custom_tool_call" {
                    json!({"input": it["input"]}).to_string()
                } else {
                    it["arguments"].as_str().unwrap_or("{}").to_string()
                };
                let call = json!({
                    "id": it["call_id"],
                    "type": "function",
                    "function": {"name": qualified_name(it), "arguments": arguments},
                });
                match out.last_mut() {
                    Some(m) if m.get("role").and_then(Value::as_str) == Some("assistant") => {
                        if m.get("tool_calls").is_none() {
                            m["tool_calls"] = json!([]);
                        }
                        m["tool_calls"].as_array_mut().unwrap().push(call);
                    }
                    _ => out.push(json!({
                        "role": "assistant",
                        "content": Value::Null,
                        "tool_calls": [call],
                    })),
                }
                if let Some(output) = it.get("output").filter(|v| !v.is_null()) {
                    out.push(json!({
                        "role": "tool",
                        "tool_call_id": it["call_id"],
                        "content": content_parts_preserving_images(output, true),
                    }));
                }
            }
            Some("function_call_output" | "custom_tool_call_output") => out.push(json!({
                "role": "tool",
                "tool_call_id": it.get("call_id"),
                "content": content_parts_preserving_images(it.get("output").unwrap_or(&Value::Null), true),
            })),
            Some("reasoning") => {
                if let Some(r_text) = extract_reasoning_item_text(it) {
                    match out.last_mut() {
                        Some(m) if m.get("role").and_then(Value::as_str) == Some("assistant") => {
                            match m.get_mut("reasoning_content") {
                                Some(Value::String(existing)) if !existing.is_empty() => {
                                    existing.push('\n');
                                    existing.push_str(&r_text);
                                }
                                _ => {
                                    m["reasoning_content"] = Value::String(r_text);
                                }
                            }
                        }
                        _ => out.push(json!({
                            "role": "assistant",
                            "content": Value::Null,
                            "reasoning_content": r_text,
                        })),
                    }
                }
            }
            Some("compaction" | "compaction_summary") => {
                if let Some(lowered) = crate::compat::lower_responses_compaction_item(it) {
                    if let Some(role) = lowered.get("role").and_then(Value::as_str) {
                        out.push(json!({
                            "role": role,
                            "content": lowered.get("content").cloned().unwrap_or(Value::Null),
                        }));
                    }
                }
            }
            _ => {
                if let Some(role) = it.get("role").and_then(Value::as_str) {
                    let content = content_parts_preserving_images(
                        it.get("content").unwrap_or(&Value::Null),
                        false,
                    );
                    if role == "assistant" {
                        if let Some(m) = out.last_mut().filter(|m| {
                            m.get("role").and_then(Value::as_str) == Some("assistant")
                        }) {
                            match (&m["content"], &content) {
                                (Value::Null, _) => m["content"] = content,
                                (Value::String(s), _) if s.is_empty() => m["content"] = content,
                                (Value::String(a), Value::String(b)) if !b.is_empty() => {
                                    m["content"] = Value::String(format!("{a}\n{b}"));
                                }
                                _ => {}
                            }
                            continue;
                        }
                    }
                    out.push(json!({"role": role, "content": content}));
                }
            }
        }
    }
    Value::Array(out)
}

pub(crate) type StoredChainEntries = Vec<(Value, Value)>;

async fn fetch_response_chain(
    state: &GatewayAppState,
    prev_id: &str,
) -> Result<StoredChainEntries, StructuredError> {
    let Some(plane) = state.plane() else {
        return Err(StructuredError {
            http_status: 503,
            error_type: "server_error".into(),
            error_code: String::new(),
            error_param: String::new(),
            message: "gateway response store not initialized".into(),
            retry_after_1s: false,
        });
    };
    let chain = plane
        .response_storage()
        .get_response_chain(&ResponseId::from(prev_id), None)
        .await
        .map_err(|e| StructuredError {
            http_status: 400,
            error_type: "invalid_request_error".into(),
            error_code: "previous_response_not_found".into(),
            error_param: "previous_response_id".into(),
            message: format!("Previous response '{prev_id}' not found: {e}"),
            retry_after_1s: false,
        })?;
    if chain.responses.is_empty() {
        return Err(StructuredError {
            http_status: 400,
            error_type: "invalid_request_error".into(),
            error_code: "previous_response_not_found".into(),
            error_param: "previous_response_id".into(),
            message: format!("Previous response with id '{prev_id}' not found."),
            retry_after_1s: false,
        });
    }
    Ok(chain
        .responses
        .into_iter()
        .map(|s| (s.input, s.raw_response))
        .collect())
}

/// Fetches the `previous_response_id` chain and inherits the latest non-empty
/// `instructions` and `tools` into `json` when omitted or `null` on the follow-up turn.
pub(crate) async fn prefetch_and_inherit_responses_chain(
    state: &GatewayAppState,
    json: &mut Value,
) -> Result<(Option<StoredChainEntries>, bool), StructuredError> {
    let prev = json.get("previous_response_id").filter(|v| !v.is_null());
    let conv = json.get("conversation").filter(|v| !v.is_null());
    if prev.is_some() && conv.is_some() {
        return Err(StructuredError {
            http_status: 400,
            error_type: "invalid_request_error".into(),
            error_code: "mutually_exclusive_parameters".into(),
            error_param: "conversation".into(),
            message: "Use either conversation or previous_response_id, not both".into(),
            retry_after_1s: false,
        });
    }
    let Some(prev_id) = prev.and_then(Value::as_str).filter(|s| !s.is_empty()) else {
        return Ok((None, false));
    };
    let chain = fetch_response_chain(state, prev_id).await?;
    let mut inherited_instructions: Option<String> = None;
    let mut inherited_tools: Option<Vec<Value>> = None;
    for (_, raw_response) in &chain {
        if let Some(inst) = raw_response
            .get("instructions")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            inherited_instructions = Some(inst.to_string());
        }
        if let Some(tools) = raw_response
            .get("tools")
            .and_then(Value::as_array)
            .filter(|t| !t.is_empty())
        {
            inherited_tools = Some(tools.clone());
        }
    }
    let mut mutated = false;
    if let Some(obj) = json.as_object_mut() {
        if obj.get("instructions").is_none_or(Value::is_null) {
            if let Some(inst) = inherited_instructions {
                obj.insert("instructions".into(), Value::String(inst));
                mutated = true;
            }
        }
        if obj.get("tools").is_none_or(Value::is_null) {
            if let Some(tools) = inherited_tools {
                obj.insert("tools".into(), Value::Array(tools));
                mutated = true;
            }
        }
    }
    Ok((Some(chain), mutated))
}

fn chain_messages_json(chain: &[(Value, Value)], current_input: Option<&Value>) -> String {
    let mut items: Vec<Value> = Vec::new();
    for (stored_input, raw_response) in chain {
        match stored_input {
            Value::Array(arr) => items.extend(arr.iter().cloned()),
            Value::String(s) => items.push(json!({"role": "user", "content": s})),
            _ => {}
        }
        if let Some(Value::Array(out_arr)) = raw_response.get("output") {
            for item in out_arr {
                items.push(item.clone());
            }
        }
    }
    append_current_input(&mut items, current_input);
    let mut wrapper = json!({"input": items});
    let _ = crate::compat::normalize(RESPONSES_PATH, &mut wrapper);
    responses_input_to_messages(&wrapper["input"]).to_string()
}

fn append_current_input(items: &mut Vec<Value>, input: Option<&Value>) {
    match input {
        Some(Value::Array(arr)) => items.extend(arr.iter().cloned()),
        None | Some(Value::Null) => {}
        Some(other) => items.push(json!({"role": "user", "content": other})),
    }
}

pub(crate) async fn finalize_responses_history(
    state: &GatewayAppState,
    json: &Value,
    prefetched_chain: Option<&StoredChainEntries>,
) -> Result<Option<String>, StructuredError> {
    let input = json.get("input");
    if let Some(chain) = prefetched_chain {
        return Ok(Some(chain_messages_json(chain, input)));
    }
    let prev = json.get("previous_response_id").filter(|v| !v.is_null());
    let conv = json.get("conversation").filter(|v| !v.is_null());
    let error = |param: &str, code: &str, msg: &str, status: u16| StructuredError {
        http_status: status,
        error_type: if status < 500 {
            "invalid_request_error"
        } else {
            "server_error"
        }
        .into(),
        error_code: code.into(),
        error_param: param.into(),
        message: msg.into(),
        retry_after_1s: false,
    };
    if prev.is_some() && conv.is_some() {
        return Err(error(
            "conversation",
            "mutually_exclusive_parameters",
            "Use either conversation or previous_response_id, not both",
            400,
        ));
    }
    if let Some(prev_id) = prev.and_then(Value::as_str).filter(|s| !s.is_empty()) {
        let chain = fetch_response_chain(state, prev_id).await?;
        return Ok(Some(chain_messages_json(&chain, input)));
    }
    let Some(id) = conv.and_then(|v| v.as_str().or_else(|| v.get("id").and_then(Value::as_str)))
    else {
        return Ok(None);
    };
    let unavailable = || {
        error(
            "conversation",
            "conversation_history_unavailable",
            "Cannot read conversation history",
            503,
        )
    };
    let plane = state.plane().ok_or_else(unavailable)?;
    let id = ConversationId::from(id);
    if plane
        .conversation_storage()
        .get_conversation(&id)
        .await
        .map_err(|_| unavailable())?
        .is_none()
    {
        return Err(error(
            "conversation",
            "conversation_not_found",
            "Conversation not found",
            404,
        ));
    }
    let storage = plane.conversation_item_storage();
    let mut after = None;
    let mut stored = Vec::new();
    loop {
        let batch = storage
            .list_items(
                &id,
                ListParams {
                    limit: 100,
                    order: SortOrder::Asc,
                    after,
                },
            )
            .await
            .map_err(|_| unavailable())?;
        let more = batch.len() == 100;
        after = batch.last().map(|item| item.id.0.clone());
        stored.extend(batch);
        if !more {
            break;
        }
    }
    // The in-memory link index ties by ID at one-second resolution. Actual
    // creation times retain the order of tool calls and results in a turn.
    stored.sort_by_key(|item| item.created_at);
    let mut items: Vec<Value> = stored
        .iter()
        .map(|item| {
            let mut wire = item_to_json(item);
            if let Some(namespace) = item.content.get("namespace") {
                wire["namespace"] = namespace.clone();
            }
            wire
        })
        .collect();
    append_current_input(&mut items, input);
    Ok(Some(
        responses_input_to_messages(&Value::Array(items)).to_string(),
    ))
}

/// `POST /v1/messages/count_tokens` and `POST /v1/responses/input_tokens`:
/// token count from the exact MIV prompt preparation used for generation.
pub async fn handle_count_tokens(State(state): State<Arc<GatewayAppState>>, req: Request) -> Response<Body> {
    let (parts, body) = req.into_parts();
    let path = parts.uri.path().to_string();
    let Ok(raw) = to_bytes(body, MAX_INFERENCE_BODY_BYTES).await else {
        let r = openai_error_response(StatusCode::PAYLOAD_TOO_LARGE, "Request body too large", "invalid_request_error", Some("payload_too_large"), None);
        return if path.starts_with(MESSAGES_PATH) { ensure_anthropic_error_envelope(r).await } else { r };
    };
    let gen_path = if path.starts_with(MESSAGES_PATH) { MESSAGES_PATH } else { RESPONSES_PATH };
    let mut json: Value = serde_json::from_slice(&raw).unwrap_or(Value::Null);
    if json.is_object() {
        if let Err(err) = validate_structured_format(gen_path, &json) {
            return miv_error_response(&path, &err);
        }
    }
    state.sync_models().await;
    let mut changed = false;
    let mut resolved_model_id = String::new();
    if let Some(obj) = json.as_object_mut() {
        let requested = obj.get("model").and_then(Value::as_str).unwrap_or("").to_string();
        match resolve_or_wake_model(&state, &requested, gen_path, &parts.headers).await {
            Ok(id) => {
                if id != requested {
                    obj.insert("model".into(), Value::String(id.clone()));
                    changed = true;
                }
                resolved_model_id = id;
            }
            Err(err) => return miv_error_response(&path, &err),
        }
    }
    if json.is_object() && gen_path == RESPONSES_PATH {
        match preprocess_markitdown_files(&state, gen_path, &mut json).await {
            Ok(md_mutated) => changed |= md_mutated,
            Err(err_resp) => return err_resp,
        }
    }
    let prefetched_chain = if gen_path == RESPONSES_PATH && json.is_object() {
        match prefetch_and_inherit_responses_chain(&state, &mut json).await {
            Ok((chain_opt, inherited)) => {
                changed |= inherited;
                chain_opt
            }
            Err(err) => return miv_error_response(&path, &err),
        }
    } else {
        None
    };
    let before = json.get("tools").and_then(Value::as_array).map(Vec::len);
    merge_mcp_tools(&state, gen_path, &mut json);
    changed |= json.get("tools").and_then(Value::as_array).map(Vec::len) != before;
    match compat::normalize(gen_path, &mut json) {
        Ok(normalized) => changed |= normalized,
        Err(err) => return miv_error_response(&path, &err),
    }
    let body = if changed { Bytes::from(json.to_string()) } else { raw };
    let model_supports_thinking =
        !resolved_model_id.is_empty() && state.model_has_reasoning_parser(&resolved_model_id);
    let (smg_json, smg_changed) = smg_request_body(gen_path, &json, model_supports_thinking);
    let mut validation_request = Request::new(if smg_changed { Body::from(smg_json.to_string()) } else { Body::from(body.clone()) });
    if let Some(content_type) = parts.headers.get(header::CONTENT_TYPE) {
        validation_request.headers_mut().insert(header::CONTENT_TYPE, content_type.clone());
    }
    let validated = if gen_path == RESPONSES_PATH {
        ValidatedJson::<ResponsesRequest>::from_request(validation_request, &()).await.map(|_| ())
    } else {
        ValidatedJson::<CreateMessageRequest>::from_request(validation_request, &()).await.map(|_| ())
    };
    if let Err(response) = validated {
        return if path.starts_with(MESSAGES_PATH) {
            ensure_anthropic_error_envelope(response).await
        } else {
            response
        };
    }
    let history = if gen_path == RESPONSES_PATH {
        match finalize_responses_history(&state, &json, prefetched_chain.as_ref()).await {
            Ok(history) => history,
            Err(err) => return miv_error_response(&path, &err),
        }
    } else { None };
    let has_constraint = crate::scheduler::request_json_schema(gen_path, &json).is_some();
    let Some(params) = ChatParams::from_request(gen_path, &parts.headers, &body, &json, has_constraint, history.as_deref()) else {
        let r = openai_error_response(StatusCode::BAD_REQUEST, "input is required", "invalid_request_error", Some("missing_input"), Some("input"));
        return if path.starts_with(MESSAGES_PATH) { ensure_anthropic_error_envelope(r).await } else { r };
    };
    let st = state.clone();
    let res = tokio::task::spawn_blocking(move || params.with_c(|p| st.bridge.prepare_chat_only(p))).await;
    match res {
        Ok(Ok(prep)) => json_status_response(StatusCode::OK, &json!({"input_tokens": prep.prompt_tokens_len})),
        Ok(Err(err)) => miv_error_response(&path, &err),
        Err(_) => {
            let r = openai_error_response(StatusCode::INTERNAL_SERVER_ERROR, "token count task failed", "server_error", None, None);
            if path.starts_with(MESSAGES_PATH) { ensure_anthropic_error_envelope(r).await } else { r }
        }
    }
}

/// `GET /v1/responses/{id}`: serves in-flight (`status: "in_progress"`),
/// cancelled (`status: "cancelled"`), and persisted completed responses.
pub async fn handle_get_response(
    State(state): State<Arc<GatewayAppState>>,
    Path(id): Path<String>,
) -> Response<Body> {
    if state.deleted_responses.lock().ok().is_some_and(|mut d| d.contains(&id)) {
        return openai_error_response(StatusCode::NOT_FOUND, &format!("Response '{id}' not found"), "not_found_error", Some("response_not_found"), None);
    }
    if let Some(active) = state.active_responses.lock().ok().and_then(|m| m.get(&id).cloned()) {
        let status = if active.cancelled_via_api.load(Ordering::Acquire) { "cancelled" } else { "in_progress" };
        return json_status_response(StatusCode::OK, &active.snapshot(status));
    }
    if let Some(cancelled) = state.cancelled_responses.lock().ok().and_then(|mut m| m.get_cloned(&id)) {
        return json_status_response(StatusCode::OK, &cancelled);
    }
    if let Some(plane) = state.plane() {
        if let Ok(Some(stored)) = plane.response_storage().get_response(&ResponseId::from(id.as_str())).await {
            if let Some(em) = state.response_models.lock().ok().and_then(|mut m| m.get_cloned(&id)) {
                let mut payload = stored.raw_response.clone();
                keepalive::rewrite_model_in_json(&mut payload, &em);
                return json_status_response(StatusCode::OK, &payload);
            }
            return json_status_response(StatusCode::OK, &stored.raw_response);
        }
    }
    openai_error_response(StatusCode::NOT_FOUND, &format!("Response '{id}' not found"), "not_found_error", Some("response_not_found"), None)
}

/// `POST /v1/responses/{id}/cancel`: immediately aborts an in-flight stream and
/// records `status: "cancelled"` for subsequent `GET /v1/responses/{id}` calls.
pub async fn handle_cancel_response(
    State(state): State<Arc<GatewayAppState>>,
    Path(id): Path<String>,
) -> Response<Body> {
    if state.deleted_responses.lock().ok().is_some_and(|mut d| d.contains(&id)) {
        return openai_error_response(StatusCode::NOT_FOUND, &format!("Response '{id}' not found"), "not_found_error", Some("response_not_found"), None);
    }
    if let Some(active) = state.active_responses.lock().ok().and_then(|m| m.get(&id).cloned()) {
        active.cancelled_via_api.store(true, Ordering::Release);
        let snap = active.snapshot("cancelled");
        if let Ok(mut c) = state.cancelled_responses.lock() {
            c.insert(id.clone(), snap.clone());
        }
        active.cancel();
        return json_status_response(StatusCode::OK, &snap);
    }
    if let Some(cancelled) = state.cancelled_responses.lock().ok().and_then(|mut m| m.get_cloned(&id)) {
        return json_status_response(StatusCode::OK, &cancelled);
    }
    if let Some(plane) = state.plane() {
        if let Ok(Some(_)) = plane.response_storage().get_response(&ResponseId::from(id.as_str())).await {
            return openai_error_response(StatusCode::BAD_REQUEST, "Cannot cancel completed response", "invalid_request_error", Some("response_already_completed"), None);
        }
    }
    openai_error_response(StatusCode::NOT_FOUND, &format!("Response '{id}' not found"), "not_found_error", Some("response_not_found"), None)
}

/// `DELETE /v1/responses/{id}`: aborts if in flight and removes from storage.
pub async fn handle_delete_response(
    State(state): State<Arc<GatewayAppState>>,
    Path(id): Path<String>,
) -> Response<Body> {
    let mut found = false;
    if let Some(active) = state.active_responses.lock().ok().and_then(|mut m| m.remove(&id)) {
        active.deleted.store(true, Ordering::Release);
        active.cancel();
        found = true;
    }
    if state.cancelled_responses.lock().ok().and_then(|mut c| c.remove(&id)).is_some() {
        found = true;
    }
    if let Some(plane) = state.plane() {
        let rid = ResponseId::from(id.as_str());
        if let Ok(Some(_)) = plane.response_storage().get_response(&rid).await {
            let _ = plane.response_storage().delete_response(&rid).await;
            found = true;
        }
    }
    if found {
        if let Ok(mut d) = state.deleted_responses.lock() {
            d.insert(id.clone(), ());
        }
        return json_status_response(StatusCode::OK, &json!({"id": id, "object": "response.deleted", "deleted": true}));
    }
    openai_error_response(StatusCode::NOT_FOUND, &format!("Response '{id}' not found"), "not_found_error", Some("response_not_found"), None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use smg::openai_protocol::responses::ResponsesRequest;

    #[test]
    fn messages_strip_media_sanitizes_nested_tool_result_images() {
        let mut body = json!({
            "model": "test",
            "max_tokens": 64,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "check screenshot"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "tu_1", "name": "read_file", "input": {"path": "a.png"}}
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu_1",
                            "content": [
                                {"type": "text", "text": "file contents:"},
                                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}
                            ]
                        }
                    ]
                }
            ]
        });
        assert!(strip_media_for_smg(MESSAGES_PATH, &mut body));
        assert_eq!(body["messages"][0]["content"][1], json!({"type": "text", "text": ""}));
        assert_eq!(
            body["messages"][2]["content"][0]["content"][1],
            json!({"type": "text", "text": ""})
        );
        assert!(!strip_media_for_smg(MESSAGES_PATH, &mut body));
        assert!(serde_json::from_value::<smg::openai_protocol::messages::CreateMessageRequest>(body).is_ok());
    }

    #[test]
    fn responses_media_filter_preserves_codex_tool_turn() {
        let mut body = json!({"model":"test","store":false,"stream":true,"input":[
            {"type":"message","role":"user","content":[
                {"type":"input_text","text":"Read marker"},
                {"type":"input_image","image_url":"https://example.invalid/photo.png"}
            ]},
            {"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"Use a tool"}]},
            {"type":"function_call","call_id":"call_1","name":"exec_command","arguments":"{}"},
            {"type":"function_call_output","call_id":"call_1","output":"marker"}
        ]});
        let original = body.clone();
        assert!(strip_media_for_smg(RESPONSES_PATH, &mut body));
        assert_eq!(body["input"][0]["content"][1], json!({"type":"input_text","text":""}));
        assert_eq!(body["input"][1], original["input"][1]);
        assert_eq!(body["input"][2], original["input"][2]);
        assert_eq!(body["input"][3], original["input"][3]);
        assert!(!strip_media_for_smg(RESPONSES_PATH, &mut body));
        assert!(serde_json::from_value::<ResponsesRequest>(body).is_ok());
    }

    #[tokio::test]
    async fn responses_input_merges_reasoning_message_and_tool_calls_and_accepts_extra_tool_fields() {
        use base64::Engine as _;

        let blob = format!(
            "smg-reasoning-v1.{}",
            base64::engine::general_purpose::STANDARD.encode("encrypted step")
        );
        let input = json!([
            {"type": "message", "role": "user", "content": "Inspect C:\\codex\\unraid_strings.txt"},
            {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "Plan step 1"}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Checking file:"}]},
            {"type": "function_call", "call_id": "call_1", "name": "read_file", "namespace": "workspace", "arguments": "{\"path\":\"C:\\\\codex\\\\unraid_strings.txt\"}"},
            {"type": "function_call_output", "call_id": "call_1", "output": ""},
            {"type": "reasoning", "summary": [], "content": [], "encrypted_content": blob},
            {"type": "message", "role": "assistant", "content": ""}
        ]);
        let msgs = responses_input_to_messages(&input);
        let arr = msgs.as_array().unwrap();
        assert_eq!(arr.len(), 4);
        assert_eq!(arr[1]["role"], "assistant");
        assert_eq!(arr[1]["reasoning_content"], "Plan step 1");
        assert_eq!(arr[1]["content"], "Checking file:");
        assert_eq!(arr[1]["tool_calls"][0]["function"]["name"], "workspace.read_file");
        assert_eq!(arr[2]["role"], "tool");
        assert_eq!(arr[3]["role"], "assistant");
        assert_eq!(arr[3]["reasoning_content"], "encrypted step");

        // Verify relaxed ResponsesRequest accepts extra tool fields (`defer_loading`),
        // empty assistant/custom_tool_call_output items, and non-`conv_` conversation IDs.
        let lenient_req = json!({
            "model": "Qwen3.8-27B",
            "conversation": "eb430b2c-1234-4567-89ab-cdef01234567",
            "tools": [
                {
                    "type": "function",
                    "name": "exec_command",
                    "defer_loading": false,
                    "cache_control": {"type": "ephemeral"},
                    "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}
                }
            ],
            "input": [
                {"role": "assistant", "content": ""},
                {"type": "custom_tool_call_output", "call_id": "c1", "output": ""}
            ]
        });
        let mut vreq = Request::new(Body::from(lenient_req.to_string()));
        vreq.headers_mut()
            .insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
        assert!(ValidatedJson::<ResponsesRequest>::from_request(vreq, &()).await.is_ok());
    }

    #[test]
    fn smg_shim_and_responses_summary_and_media_placeholders_work() {
        // 1. `previous_response_id` no longer skips `strip_media_for_smg`, `"file"` is stripped,
        // and `input_image` inside `function_call_output` leaves `[image attachment]`.
        let mut cont = json!({
            "model": "test",
            "previous_response_id": "resp_123",
            "input": [
                {"type": "message", "role": "user", "content": [
                    {"type": "file", "file": {"filename": "a.pdf", "file_data": "AAAA"}}
                ]},
                {"type": "function_call_output", "call_id": "c1", "output": [
                    {"type": "input_text", "text": "screenshot captured"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
                ]}
            ]
        });
        assert!(strip_media_for_smg(RESPONSES_PATH, &mut cont));
        assert_eq!(cont["input"][0]["content"][0], json!({"type": "input_text", "text": ""}));
        assert_eq!(
            cont["input"][1]["output"][1],
            json!({"type": "input_text", "text": "[image attachment]"})
        );

        // 2. `responses_input_to_messages` joins text parts with `\n`, extracts `summary[]`
        // fallback on `reasoning`, and preserves image parts for C++ VLM / text-only policy handling.
        let msgs = responses_input_to_messages(&json!([
            {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "line 1"},
                {"type": "input_text", "text": "line 2"}
            ]},
            {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "see image"},
                {"type": "input_image", "image_url": "data:image/png;base64,BBBB"}
            ]},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "thought via summary"}], "content": []},
            {"type": "function_call", "call_id": "c1", "name": "snap", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": [
                {"type": "input_text", "text": "done"},
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
            ]}
        ]));
        assert_eq!(msgs[0]["content"], "line 1\nline 2");
        assert_eq!(
            msgs[1]["content"],
            json!([
                {"type": "text", "text": "see image"},
                {"type": "input_image", "image_url": "data:image/png;base64,BBBB"}
            ])
        );
        assert_eq!(msgs[2]["reasoning_content"], "thought via summary");
        assert_eq!(
            msgs[3]["content"],
            json!([
                {"type": "text", "text": "done"},
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
            ])
        );

        // 3. `smg_request_body` sets `max_tokens: 32768`, `adaptive` thinking on thinking models
        // (respecting explicit `enable_thinking: false`), defaults `budget_tokens: 1024` on
        // `enabled`, and clamps sampling + >4 stops on `smg_json` without touching `json`.
        let anth_orig = json!({
            "model": "qwen-think",
            "max_tokens": null,
            "temperature": 3.5,
            "top_p": 0.0,
            "messages": [{"role": "user", "content": "hi"}]
        });
        let (smg_anth, ch) = smg_request_body(MESSAGES_PATH, &anth_orig, true);
        assert!(ch);
        assert_eq!(smg_anth["max_tokens"], 32768);
        assert_eq!(smg_anth["thinking"], json!({"type": "adaptive"}));
        assert_eq!(smg_anth["temperature"], 2.0);
        assert_eq!(smg_anth["top_p"], 0.0001);
        assert!(anth_orig["max_tokens"].is_null());

        let anth_off = json!({
            "model": "qwen-think",
            "enable_thinking": false,
            "messages": [{"role": "user", "content": "hi"}]
        });
        let (smg_off, _) = smg_request_body(MESSAGES_PATH, &anth_off, true);
        assert!(smg_off.get("thinking").is_none());

        let anth_enabled = json!({
            "model": "qwen-think",
            "max_tokens": 512,
            "thinking": {"type": "enabled"},
            "messages": [{"role": "user", "content": "hi"}]
        });
        let (smg_en, _) = smg_request_body(MESSAGES_PATH, &anth_enabled, true);
        assert_eq!(smg_en["thinking"]["budget_tokens"], 1024);
        assert_eq!(smg_en["max_tokens"], 2048);

        let chat_stops = json!({
            "model": "qwen",
            "stop": ["a", "b", "c", "d", "e", "f"],
            "presence_penalty": -5.0,
            "messages": [{"role": "user", "content": "hi"}]
        });
        let (smg_chat, _) = smg_request_body(CHAT_PATH, &chat_stops, false);
        assert_eq!(smg_chat["stop"], json!(["a", "b", "c", "d"]));
        assert_eq!(smg_chat["presence_penalty"], -2.0);
        assert_eq!(chat_stops["stop"].as_array().unwrap().len(), 6);
    }

    #[test]
    fn memory_pressure_yield_error_sets_503_and_retry_after() {
        assert_eq!(crate::ffi::MIV_BRIDGE_ERR_MODEL_YIELDED, 5);
        let err = StructuredError {
            http_status: 503,
            error_type: "server_error".to_string(),
            error_code: "memory_pressure_yielded".to_string(),
            error_param: String::new(),
            message: "Model is currently yielded under host memory pressure".to_string(),
            retry_after_1s: true,
        };
        let resp_openai = miv_error_response(CHAT_PATH, &err);
        assert_eq!(resp_openai.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            resp_openai
                .headers()
                .get(header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok()),
            Some("1")
        );

        let resp_anth = miv_error_response(MESSAGES_PATH, &err);
        assert_eq!(resp_anth.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            resp_anth
                .headers()
                .get(header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok()),
            Some("1")
        );
    }

    #[test]
    fn req_ctx_monotonic_id_and_table_guard_cleanup() {
        let h = HeaderMap::new();
        let c1 = Arc::new(ReqCtx::new_wake_placeholder(CHAT_PATH, &h, false));
        let c2 = Arc::new(ReqCtx::new_wake_placeholder(CHAT_PATH, &h, false));
        assert!(c2.id > c1.id);

        {
            let _g = CtxTableGuard(c1.id);
            table().lock().unwrap().insert(c1.id, c1.clone());
            let mut md = MetadataMap::new();
            md.insert(CTX_METADATA_KEY, MetadataValue::from(c1.id));
            assert!(ctx_from_metadata(&md).is_some());
        }
        let mut md = MetadataMap::new();
        md.insert(CTX_METADATA_KEY, MetadataValue::from(c1.id));
        assert!(ctx_from_metadata(&md).is_none());

        c1.cancel();
        assert!(c1.cancelled.load(Ordering::Acquire));
    }
}
