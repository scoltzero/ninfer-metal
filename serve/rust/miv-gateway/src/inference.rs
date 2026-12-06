//! Per-request MIV context threaded from the HTTP edge into the in-process
//! `SglangScheduler` (via a gRPC metadata key injected by smg's trace hook),
//! plus the shared MIV chat-parameter builder used by both generation and
//! `count_tokens` / `input_tokens` so token counts match exactly.

use std::{
    collections::HashMap,
    ptr,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, OnceLock, Weak,
    },
};

use axum::{
    body::{to_bytes, Body},
    extract::{FromRequest, Path, Request, State},
    http::{header, HeaderMap, HeaderValue, StatusCode},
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
use tonic::metadata::{MetadataMap, MetadataValue};

use crate::{
    compat::{self, qualified_name, responses_tools_to_openai},
    error_json::{anthropic_error_response, json_status_response, openai_error_response},
    ffi::{HeaderPairs, MivChatRequestParams, StreamHandle, StructuredError},
    server::GatewayAppState,
};

pub const CTX_METADATA_KEY: &str = "x-miv-ctx";
const MAX_INFERENCE_BODY_BYTES: usize = 256 * 1024 * 1024;

/// Inference endpoints whose prompt is prepared by MIV (`miv_bridge_*_chat`).
pub const CHAT_PATH: &str = "/v1/chat/completions";
pub const MESSAGES_PATH: &str = "/v1/messages";
pub const RESPONSES_PATH: &str = "/v1/responses";
pub const COMPLETIONS_PATH: &str = "/v1/completions";

pub struct ReqCtx {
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
    /// MIV structured error from prompt preparation / submission, rendered at the edge.
    pub error: Mutex<Option<StructuredError>>,
    /// Mid-stream engine failure message (`MIV_EVENT_FAILED`) for SSE error formatting.
    pub stream_error: Mutex<Option<String>>,
    /// Live engine stream handle for in-flight `/v1/responses/{id}/cancel` and `DELETE`.
    pub stream_handle: Mutex<Option<Arc<StreamHandle>>>,
    /// Set when the engine stream terminated via `MIV_EVENT_ABORTED`.
    pub aborted: AtomicBool,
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
        if let Ok(g) = self.ctx.stream_handle.lock() {
            if let Some(h) = g.as_ref() {
                h.cancel();
            }
        }
    }
}

struct ActiveResponseGuard {
    state: Weak<GatewayAppState>,
    entry: Option<Arc<InFlightResponse>>,
}

impl Drop for ActiveResponseGuard {
    fn drop(&mut self) {
        if let (Some(st), Some(e)) = (self.state.upgrade(), self.entry.take()) {
            if let Ok(mut m) = st.active_responses.lock() {
                m.remove(&e.id);
            }
        }
    }
}

tokio::task_local! {
    static CURRENT: Arc<ReqCtx>;
}

fn table() -> &'static Mutex<HashMap<u64, Arc<ReqCtx>>> {
    static T: OnceLock<Mutex<HashMap<u64, Arc<ReqCtx>>>> = OnceLock::new();
    T.get_or_init(Default::default)
}

fn key_of(ctx: &Arc<ReqCtx>) -> u64 {
    Arc::as_ptr(ctx) as usize as u64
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
            let key = key_of(&ctx);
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

/// Strips non-text multimodal parts (`image_url`, `image`, `input_audio`, `video`)
/// from the JSON copy handed to `smg` so `smg` never attempts external media
/// fetches; C++ `miv_bridge_submit_chat` still inspects the untouched raw body to
/// strip historical media (`X-MIV-Media-Stripped`) and reject active-turn media.
fn strip_media_for_smg(path: &str, smg_json: &mut Value) -> bool {
    let mut mutated = false;
    let sanitize_parts = |parts: &mut Vec<Value>, mutated: &mut bool| {
        for p in parts.iter_mut() {
            if matches!(p.get("type").and_then(Value::as_str),
                Some("input_image" | "input_file" | "image_url" | "image" | "input_audio" | "audio_url" | "video" | "video_url" | "document")
            ) {
                *p = json!({"type": "text", "text": ""});
                *mutated = true;
            }
        }
    };
    if matches!(path, CHAT_PATH | MESSAGES_PATH) {
        if let Some(Value::Array(msgs)) = smg_json.get_mut("messages") {
            for m in msgs {
                if let Some(Value::Array(parts)) = m.get_mut("content") {
                    sanitize_parts(parts, &mut mutated);
                }
            }
        }
    } else if path == RESPONSES_PATH
        && !smg_json.get("previous_response_id").is_some_and(|v| !v.is_null())
    {
        if let Some(Value::Array(items)) = smg_json.get_mut("input") {
            for it in items {
                // Only messages carry media here. Reasoning has its own typed parts.
                let is_message = match it.get("type").and_then(Value::as_str) {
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
                            Some("input_image" | "input_file" | "image_url" | "image" | "input_audio" | "video")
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

fn try_parse_response_created(sse_text: &str) -> Option<(String, String, i64)> {
    if !sse_text.contains("response.created") {
        return None;
    }
    for line in sse_text.lines() {
        let Some(data) = line.strip_prefix("data:") else { continue };
        let Ok(v) = serde_json::from_str::<Value>(data.trim()) else { continue };
        if v.get("type").and_then(Value::as_str) != Some("response.created") {
            continue;
        }
        let r = v.get("response")?;
        let id = r.get("id")?.as_str()?.to_string();
        let model = r.get("model").and_then(Value::as_str).unwrap_or("").to_string();
        let created_at = r.get("created_at").and_then(Value::as_i64).unwrap_or(0);
        return Some((id, model, created_at));
    }
    None
}

fn wrap_sse_stream_errors(
    state: Arc<GatewayAppState>,
    path: String,
    ctx: Arc<ReqCtx>,
    resp: Response<Body>,
) -> Response<Body> {
    let is_sse = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.starts_with("text/event-stream"));
    if !is_sse {
        return resp;
    }
    let (parts, body) = resp.into_parts();
    let inner = body.into_data_stream();
    let guard = ActiveResponseGuard {
        state: Arc::downgrade(&state),
        entry: None,
    };
    let adapted = stream::unfold(
        (inner, state, ctx, path, guard, false),
        |(mut inner, state, ctx, path, mut guard, ended)| async move {
            if ended {
                return None;
            }
            let Some(item) = inner.next().await else {
                if path == RESPONSES_PATH {
                    if let Some(entry) = guard.entry.as_ref() {
                        if entry.cancelled_via_api.load(Ordering::Acquire) {
                            let frame = format!(
                                "event: response.cancelled\ndata: {}\n\n",
                                json!({"type": "response.cancelled", "response": entry.snapshot("cancelled")})
                            );
                            return Some((Ok(Bytes::from(frame)), (inner, state, ctx, path, guard, true)));
                        }
                    }
                }
                return None;
            };
            let Ok(chunk) = item else {
                return Some((item, (inner, state, ctx, path, guard, true)));
            };
            let text = std::str::from_utf8(&chunk).unwrap_or("");

            if path == RESPONSES_PATH && guard.entry.is_none() {
                if let Some((id, model, created_at)) = try_parse_response_created(text) {
                    let entry = Arc::new(InFlightResponse {
                        id: id.clone(),
                        model,
                        created_at,
                        ctx: ctx.clone(),
                        cancelled_via_api: AtomicBool::new(false),
                        deleted: AtomicBool::new(false),
                    });
                    let already_deleted = state
                        .deleted_responses
                        .lock()
                        .ok()
                        .is_some_and(|d| d.contains(&id));
                    if already_deleted {
                        entry.deleted.store(true, Ordering::Release);
                        entry.cancel();
                    } else if let Ok(mut m) = state.active_responses.lock() {
                        m.insert(id.clone(), entry.clone());
                    }
                    if let Some(ps) = ctx.prepared_session.lock().ok().and_then(|g| g.clone()) {
                        if let Ok(mut rs) = state.response_sessions.lock() {
                            rs.insert(id, ps);
                        }
                    }
                    guard.entry = Some(entry);
                }
            }

            if let Some(msg) = ctx.stream_error.lock().ok().and_then(|g| g.clone()) {
                if text.contains("\"error\"") || text.contains("[DONE]") || text.contains("response.completed") {
                    let frame = if path.starts_with(MESSAGES_PATH) {
                        format!(
                            "event: error\ndata: {}\n\n",
                            json!({"type": "error", "error": {"type": "api_error", "message": msg}})
                        )
                    } else {
                        format!(
                            "data: {}\n\n",
                            json!({"error": {"message": msg, "type": "server_error", "param": null, "code": null}})
                        )
                    };
                    return Some((Ok(Bytes::from(frame)), (inner, state, ctx, path, guard, true)));
                }
            }

            let is_aborted = ctx.aborted.load(Ordering::Acquire)
                || guard.entry.as_ref().is_some_and(|e| {
                    e.cancelled_via_api.load(Ordering::Acquire)
                        || e.deleted.load(Ordering::Acquire)
                });
            if path == RESPONSES_PATH
                && is_aborted
                && (text.contains("response.completed")
                    || text.contains("response.failed")
                    || text.contains("response.incomplete")
                    || text.contains("\"type\":\"error\""))
            {
                let frame = if let Some(entry) = guard.entry.as_ref() {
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
                return Some((Ok(Bytes::from(frame)), (inner, state, ctx, path, guard, true)));
            }

            Some((Ok(chunk), (inner, state, ctx, path, guard, false)))
        },
    );
    Response::from_parts(parts, Body::from_stream(adapted))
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

fn smg_request_body(path: &str, json: &Value) -> (Value, bool) {
    let mut smg_json = json.clone();
    let mut smg_changed = false;
    if let Some(obj) = smg_json.as_object_mut() {
        // smg validates top_k as -1 (unlimited) or >= 1; MIV also accepts top_k = 0.
        if obj.get("top_k").and_then(Value::as_i64) == Some(0) {
            obj.insert("top_k".into(), json!(-1));
            smg_changed = true;
        }
        if path == MESSAGES_PATH && !obj.contains_key("max_tokens") {
            obj.insert("max_tokens".into(), json!(32768));
            smg_changed = true;
        }
        // Empty `{"thinking": {}}` has no `type` discriminator for smg's tagged enum;
        // C++ still inspects the untouched `miv_body`.
        if path == MESSAGES_PATH
            && obj
                .get("thinking")
                .and_then(Value::as_object)
                .is_some_and(|t| !t.contains_key("type"))
        {
            obj.remove("thinking");
            smg_changed = true;
        }
    }
    if smg_json.is_object() && strip_media_for_smg(path, &mut smg_json) {
        smg_changed = true;
    }
    (smg_json, smg_changed)
}

/// Wraps the smg data plane: buffers inference bodies, injects MCP tools,
/// scopes the per-request MIV context, and applies MIV headers / errors.
pub async fn inference_ctx_layer(
    State(state): State<Arc<GatewayAppState>>,
    req: Request,
    next: Next,
) -> Response<Body> {
    let path = req.uri().path().to_string();
    let is_inference = req.method() == http::Method::POST
        && matches!(path.as_str(), CHAT_PATH | MESSAGES_PATH | RESPONSES_PATH | COMPLETIONS_PATH);
    if !is_inference {
        return next.run(req).await;
    }
    let (mut parts, body) = req.into_parts();
    let Ok(raw) = to_bytes(body, MAX_INFERENCE_BODY_BYTES).await else {
        return openai_error_response(StatusCode::PAYLOAD_TOO_LARGE, "Request body too large", "invalid_request_error", Some("payload_too_large"), None);
    };
    let mut json: Value = serde_json::from_slice(&raw).unwrap_or(Value::Null);
    if path == CHAT_PATH
        && json.get("model").and_then(Value::as_str).is_some_and(|m| m.eq_ignore_ascii_case("markitdown"))
    {
        return crate::aux_proxy::proxy(state, Request::from_parts(parts, Body::from(raw)), false).await;
    }
    if json.is_object() {
        if let Err(err) = validate_structured_format(&path, &json) {
            return miv_error_response(&path, &err);
        }
    }
    state.sync_models().await;
    let mut changed = false;
    if let Some(obj) = json.as_object_mut() {
        // Route by MIV's model resolution so smg sees the canonical loaded id.
        let requested = obj.get("model").and_then(Value::as_str).unwrap_or("").to_string();
        match state.bridge.resolve_model(&requested, &path, &parts.headers) {
            Ok(id) if id != requested => {
                obj.insert("model".into(), Value::String(id));
                changed = true;
            }
            Ok(_) => {}
            Err(err) => return miv_error_response(&path, &err),
        }
    }
    let before = json.get("tools").map(|t| t.as_array().map_or(0, Vec::len));
    merge_mcp_tools(&state, &path, &mut json);
    match compat::normalize(&path, &mut json) {
        Ok(normalized) => changed |= normalized,
        Err(err) => return miv_error_response(&path, &err),
    }
    let miv_body = if changed || json.get("tools").map(|t| t.as_array().map_or(0, Vec::len)) != before {
        Bytes::from(serde_json::to_vec(&json).unwrap_or_else(|_| raw.to_vec()))
    } else {
        raw
    };

    let (mut smg_json, mut smg_changed) = smg_request_body(&path, &json);
    let resolved_messages_json = if path == RESPONSES_PATH {
        if let Some(prev_id) = json.get("previous_response_id").and_then(Value::as_str) {
            if let Some((sid, shash)) = state.response_sessions.lock().ok().and_then(|m| m.get(prev_id).cloned()) {
                if let Ok(hv) = HeaderValue::from_str(&format!("{sid}|{shash}")) {
                    parts.headers.insert("x-miv-inherited-session", hv);
                }
            }
        }
        match resolve_responses_history(&state, &json).await {
            Ok(history) => history,
            Err(err) => return miv_error_response(&path, &err),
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
            Err(err) => return miv_error_response(&path, &err),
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
        path: path.clone(),
        headers: std::mem::take(&mut miv_headers),
        body: miv_body,
        json,
        prompt_token_ids,
        resolved_messages_json,
        resp_headers: Mutex::new(Vec::new()),
        prepared_session: Mutex::new(None),
        error: Mutex::new(None),
        stream_error: Mutex::new(None),
        stream_handle: Mutex::new(None),
        aborted: AtomicBool::new(false),
    });
    let req = Request::from_parts(parts, Body::from(smg_body));
    let mut resp = CURRENT.scope(ctx.clone(), next.run(req)).await;
    if let Ok(mut t) = table().lock() {
        t.remove(&key_of(&ctx));
    }
    if let Some(err) = ctx.error.lock().ok().and_then(|mut e| e.take()) {
        return miv_error_response(&path, &err);
    }
    let is_sse = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.starts_with("text/event-stream"));
    if !is_sse {
        if let Some(msg) = ctx.stream_error.lock().ok().and_then(|mut g| g.take()) {
            let err = StructuredError {
                http_status: 500,
                error_type: if path.starts_with(MESSAGES_PATH) {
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
            return miv_error_response(&path, &err);
        }
    }
    if let Ok(hs) = ctx.resp_headers.lock() {
        for (k, v) in hs.iter() {
            if let Ok(v) = HeaderValue::from_str(v) {
                resp.headers_mut().insert(*k, v);
            }
        }
    }
    if path == RESPONSES_PATH && resp.status() == StatusCode::OK && !is_sse {
        if let Some(ps) = ctx.prepared_session.lock().ok().and_then(|g| g.clone()) {
            let (rparts, rbody) = resp.into_parts();
            if let Ok(bytes) = to_bytes(rbody, MAX_INFERENCE_BODY_BYTES).await {
                if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
                    if let Some(id) = v.get("id").and_then(Value::as_str) {
                        if let Ok(mut rs) = state.response_sessions.lock() {
                            rs.insert(id.to_string(), ps);
                        }
                    }
                }
                resp = Response::from_parts(rparts, Body::from(bytes));
            } else {
                return openai_error_response(StatusCode::INTERNAL_SERVER_ERROR, "response body read failed", "server_error", None, None);
            }
        }
    }
    wrap_sse_stream_errors(state, path, ctx, resp)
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
            is_cancelled: None,
            cancel_ctx: ptr::null(),
        };
        f(&p)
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
                .join(""),
        ),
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
                        "content": text_of_parts(output),
                    }));
                }
            }
            Some("function_call_output" | "custom_tool_call_output") => out.push(json!({
                "role": "tool",
                "tool_call_id": it.get("call_id"),
                "content": text_of_parts(it.get("output").unwrap_or(&Value::Null)),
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
            _ => {
                if let Some(role) = it.get("role").and_then(Value::as_str) {
                    let content = text_of_parts(it.get("content").unwrap_or(&Value::Null));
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

async fn resolve_responses_chain_messages(
    state: &GatewayAppState,
    prev_id: &str,
    current_input: Option<&Value>,
) -> Result<String, StructuredError> {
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
    let mut items: Vec<Value> = Vec::new();
    for stored in &chain.responses {
        match &stored.input {
            Value::Array(arr) => items.extend(arr.iter().cloned()),
            Value::String(s) => items.push(json!({"role": "user", "content": s})),
            _ => {}
        }
        if let Some(Value::Array(out_arr)) = stored.raw_response.get("output") {
            for item in out_arr {
                items.push(item.clone());
            }
        }
    }
    append_current_input(&mut items, current_input);
    Ok(responses_input_to_messages(&Value::Array(items)).to_string())
}

fn append_current_input(items: &mut Vec<Value>, input: Option<&Value>) {
    match input {
        Some(Value::Array(arr)) => items.extend(arr.iter().cloned()),
        None | Some(Value::Null) => {}
        Some(other) => items.push(json!({"role": "user", "content": other})),
    }
}

async fn resolve_responses_history(state: &GatewayAppState, json: &Value) -> Result<Option<String>, StructuredError> {
    let input = json.get("input");
    let prev = json.get("previous_response_id").filter(|v| !v.is_null());
    let conv = json.get("conversation").filter(|v| !v.is_null());
    let error = |param: &str, code: &str, msg: &str, status: u16| StructuredError {
        http_status: status,
        error_type: if status < 500 { "invalid_request_error" } else { "server_error" }.into(),
        error_code: code.into(), error_param: param.into(), message: msg.into(), retry_after_1s: false,
    };
    if prev.is_some() && conv.is_some() {
        return Err(error("conversation", "mutually_exclusive_parameters", "Use either conversation or previous_response_id, not both", 400));
    }
    if let Some(prev) = prev.and_then(Value::as_str).filter(|s| !s.is_empty()) {
        return resolve_responses_chain_messages(state, prev, input).await.map(Some);
    }
    let Some(id) = conv.and_then(|v| v.as_str().or_else(|| v.get("id").and_then(Value::as_str))) else {
        return Ok(None);
    };
    let unavailable = || error("conversation", "conversation_history_unavailable", "Cannot read conversation history", 503);
    let plane = state.plane().ok_or_else(unavailable)?;
    let id = ConversationId::from(id);
    if plane.conversation_storage().get_conversation(&id).await.map_err(|_| unavailable())?.is_none() {
        return Err(error("conversation", "conversation_not_found", "Conversation not found", 404));
    }
    let storage = plane.conversation_item_storage();
    let mut after = None;
    let mut stored = Vec::new();
    loop {
        let batch = storage.list_items(&id, ListParams { limit: 100, order: SortOrder::Asc, after }).await.map_err(|_| unavailable())?;
        let more = batch.len() == 100;
        after = batch.last().map(|item| item.id.0.clone());
        stored.extend(batch);
        if !more { break; }
    }
    // The in-memory link index ties by ID at one-second resolution. Actual
    // creation times retain the order of tool calls and results in a turn.
    stored.sort_by_key(|item| item.created_at);
    let mut items: Vec<Value> = stored.iter().map(|item| {
        let mut wire = item_to_json(item);
        if let Some(namespace) = item.content.get("namespace") {
            wire["namespace"] = namespace.clone();
        }
        wire
    }).collect();
    append_current_input(&mut items, input);
    Ok(Some(responses_input_to_messages(&Value::Array(items)).to_string()))
}

/// `POST /v1/messages/count_tokens` and `POST /v1/responses/input_tokens`:
/// token count from the exact MIV prompt preparation used for generation.
pub async fn handle_count_tokens(State(state): State<Arc<GatewayAppState>>, req: Request) -> Response<Body> {
    let (parts, body) = req.into_parts();
    let path = parts.uri.path().to_string();
    let Ok(raw) = to_bytes(body, MAX_INFERENCE_BODY_BYTES).await else {
        return openai_error_response(StatusCode::PAYLOAD_TOO_LARGE, "Request body too large", "invalid_request_error", Some("payload_too_large"), None);
    };
    let gen_path = if path.starts_with(MESSAGES_PATH) { MESSAGES_PATH } else { RESPONSES_PATH };
    let mut json: Value = serde_json::from_slice(&raw).unwrap_or(Value::Null);
    if json.is_object() {
        if let Err(err) = validate_structured_format(gen_path, &json) {
            return miv_error_response(&path, &err);
        }
    }
    let mut changed = false;
    if let Some(obj) = json.as_object_mut() {
        let requested = obj.get("model").and_then(Value::as_str).unwrap_or("");
        match state.bridge.resolve_model(requested, gen_path, &parts.headers) {
            Ok(id) if id != requested => { obj.insert("model".into(), Value::String(id)); changed = true; }
            Ok(_) => {}
            Err(err) => return miv_error_response(&path, &err),
        }
    }
    let before = json.get("tools").and_then(Value::as_array).map(Vec::len);
    merge_mcp_tools(&state, gen_path, &mut json);
    changed |= json.get("tools").and_then(Value::as_array).map(Vec::len) != before;
    match compat::normalize(gen_path, &mut json) {
        Ok(normalized) => changed |= normalized,
        Err(err) => return miv_error_response(&path, &err),
    }
    let body = if changed { Bytes::from(json.to_string()) } else { raw };
    let (smg_json, smg_changed) = smg_request_body(gen_path, &json);
    let mut validation_request = Request::new(if smg_changed { Body::from(smg_json.to_string()) } else { Body::from(body.clone()) });
    if let Some(content_type) = parts.headers.get(header::CONTENT_TYPE) {
        validation_request.headers_mut().insert(header::CONTENT_TYPE, content_type.clone());
    }
    let validated = if gen_path == RESPONSES_PATH {
        ValidatedJson::<ResponsesRequest>::from_request(validation_request, &()).await.map(|_| ())
    } else {
        ValidatedJson::<CreateMessageRequest>::from_request(validation_request, &()).await.map(|_| ())
    };
    if let Err(response) = validated { return response; }
    let history = if gen_path == RESPONSES_PATH {
        match resolve_responses_history(&state, &json).await {
            Ok(history) => history,
            Err(err) => return miv_error_response(&path, &err),
        }
    } else { None };
    let has_constraint = crate::scheduler::request_json_schema(gen_path, &json).is_some();
    let Some(params) = ChatParams::from_request(gen_path, &parts.headers, &body, &json, has_constraint, history.as_deref()) else {
        return openai_error_response(StatusCode::BAD_REQUEST, "input is required", "invalid_request_error", Some("missing_input"), Some("input"));
    };
    let st = state.clone();
    let res = tokio::task::spawn_blocking(move || params.with_c(|p| st.bridge.prepare_chat_only(p))).await;
    match res {
        Ok(Ok(prep)) => json_status_response(StatusCode::OK, &json!({"input_tokens": prep.prompt_tokens_len})),
        Ok(Err(err)) => miv_error_response(&path, &err),
        Err(_) => openai_error_response(StatusCode::INTERNAL_SERVER_ERROR, "token count task failed", "server_error", None, None),
    }
}

/// `GET /v1/responses/{id}`: serves in-flight (`status: "in_progress"`),
/// cancelled (`status: "cancelled"`), and persisted completed responses.
pub async fn handle_get_response(
    State(state): State<Arc<GatewayAppState>>,
    Path(id): Path<String>,
) -> Response<Body> {
    if state.deleted_responses.lock().ok().is_some_and(|d| d.contains(&id)) {
        return openai_error_response(StatusCode::NOT_FOUND, &format!("Response '{id}' not found"), "not_found_error", Some("response_not_found"), None);
    }
    if let Some(active) = state.active_responses.lock().ok().and_then(|m| m.get(&id).cloned()) {
        let status = if active.cancelled_via_api.load(Ordering::Acquire) { "cancelled" } else { "in_progress" };
        return json_status_response(StatusCode::OK, &active.snapshot(status));
    }
    if let Some(cancelled) = state.cancelled_responses.lock().ok().and_then(|m| m.get(&id).cloned()) {
        return json_status_response(StatusCode::OK, &cancelled);
    }
    if let Some(plane) = state.plane() {
        if let Ok(Some(stored)) = plane.response_storage().get_response(&ResponseId::from(id.as_str())).await {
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
    if state.deleted_responses.lock().ok().is_some_and(|d| d.contains(&id)) {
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
    if let Some(cancelled) = state.cancelled_responses.lock().ok().and_then(|m| m.get(&id).cloned()) {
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
            d.insert(id.clone());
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

    #[test]
    fn responses_input_merges_reasoning_message_and_tool_calls_and_accepts_extra_tool_fields() {
        use base64::Engine as _;
        use validator::Validate as _;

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
        let parsed: ResponsesRequest = serde_json::from_value(lenient_req).expect("lenient deserialize");
        assert!(parsed.validate().is_ok());
    }
}
