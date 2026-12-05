//! Per-request MIV context threaded from the HTTP edge into the in-process
//! `SglangScheduler` (via a gRPC metadata key injected by smg's trace hook),
//! plus the shared MIV chat-parameter builder used by both generation and
//! `count_tokens` / `input_tokens` so token counts match exactly.

use std::{
    collections::HashMap,
    ptr,
    sync::{Arc, Mutex, OnceLock},
};

use axum::{
    body::{to_bytes, Body},
    extract::{Request, State},
    http::{header, HeaderMap, HeaderValue, StatusCode},
    middleware::Next,
    response::Response,
};
use bytes::Bytes;
use serde_json::{json, Value};
use smg::smg_grpc_client::TraceInjector;
use tonic::metadata::{MetadataMap, MetadataValue};

use crate::{
    error_json::{anthropic_error_response, json_status_response, openai_error_response},
    ffi::{HeaderPairs, MivChatRequestParams, StructuredError},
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
    /// MIV response headers (`X-MIV-Clamped-*`, `X-MIV-Media-Stripped`) set by the scheduler.
    pub resp_headers: Mutex<Vec<(&'static str, String)>>,
    /// MIV structured error from prompt preparation / submission, rendered at the edge.
    pub error: Mutex<Option<StructuredError>>,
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
    let body = if changed || json.get("tools").map(|t| t.as_array().map_or(0, Vec::len)) != before {
        Bytes::from(serde_json::to_vec(&json).unwrap_or_else(|_| raw.to_vec()))
    } else {
        raw
    };
    parts.headers.remove(header::CONTENT_LENGTH);
    let ctx = Arc::new(ReqCtx {
        path: path.clone(),
        headers: parts.headers.clone(),
        body: body.clone(),
        json,
        resp_headers: Mutex::new(Vec::new()),
        error: Mutex::new(None),
    });
    let req = Request::from_parts(parts, Body::from(body));
    let mut resp = CURRENT.scope(ctx.clone(), next.run(req)).await;
    if let Ok(mut t) = table().lock() {
        t.remove(&key_of(&ctx));
    }
    if let Some(err) = ctx.error.lock().ok().and_then(|mut e| e.take()) {
        return miv_error_response(&path, &err);
    }
    if let Ok(hs) = ctx.resp_headers.lock() {
        for (k, v) in hs.iter() {
            if let Ok(v) = HeaderValue::from_str(v) {
                resp.headers_mut().insert(*k, v);
            }
        }
    }
    resp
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
}

impl ChatParams {
    /// Returns `None` for requests MIV cannot prepare from the raw body alone
    /// (Responses continuation via `previous_response_id`, whose history lives
    /// in smg's response store); those use the smg-rendered tokens instead.
    pub fn from_request(path: &str, headers: &HeaderMap, body: &Bytes, json: &Value, has_constraint: bool) -> Option<Self> {
        let path: &'static str = match path {
            p if p.starts_with(MESSAGES_PATH) => MESSAGES_PATH,
            p if p.starts_with(RESPONSES_PATH) => RESPONSES_PATH,
            CHAT_PATH => CHAT_PATH,
            _ => return None,
        };
        let (mut messages_json, mut tools_json, mut instructions) = (None, None, None);
        if path == RESPONSES_PATH {
            if json.get("previous_response_id").is_some_and(|v| !v.is_null()) {
                return None;
            }
            messages_json = Some(responses_input_to_messages(json.get("input")?).to_string());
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
        })
    }

    /// Calls `f` with a C view borrowing `self`.
    pub fn with_c<R>(&self, f: impl FnOnce(&MivChatRequestParams) -> R) -> R {
        let hp = HeaderPairs::from_http(&self.headers);
        let s = |o: &Option<String>| o.as_deref().map_or((ptr::null(), 0), |v| (v.as_ptr().cast(), v.len()));
        let (msgs, msgs_len) = s(&self.messages_json);
        let (tools, tools_len) = s(&self.tools_json);
        let (instr, instr_len) = s(&self.instructions);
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
            has_structured_constraint: self.has_constraint,
            best_effort_json: false,
            schema_hint: ptr::null(),
            schema_hint_len: 0,
            default_max_tokens: if self.path == MESSAGES_PATH { 4096 } else { 0 },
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
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join(""),
        ),
        other => other.clone(),
    }
}

/// Converts a Responses `input` (string or item list) into chat messages.
pub fn responses_input_to_messages(input: &Value) -> Value {
    let Value::Array(items) = input else {
        return json!([{"role": "user", "content": input}]);
    };
    let mut out: Vec<Value> = Vec::with_capacity(items.len());
    for it in items {
        match it.get("type").and_then(Value::as_str) {
            Some("function_call") => {
                let call = json!({
                    "id": it.get("call_id").cloned().unwrap_or(Value::Null),
                    "type": "function",
                    "function": {"name": it.get("name"), "arguments": it.get("arguments")},
                });
                match out.last_mut() {
                    Some(m) if m.get("role").and_then(Value::as_str) == Some("assistant")
                        && m.get("tool_calls").is_some() =>
                    {
                        if let Some(Value::Array(tc)) = m.get_mut("tool_calls") {
                            tc.push(call);
                        }
                    }
                    _ => out.push(json!({"role": "assistant", "content": Value::Null, "tool_calls": [call]})),
                }
            }
            Some("function_call_output") => out.push(json!({
                "role": "tool",
                "tool_call_id": it.get("call_id"),
                "content": text_of_parts(it.get("output").unwrap_or(&Value::Null)),
            })),
            Some("reasoning") => {}
            _ => {
                if let Some(role) = it.get("role").and_then(Value::as_str) {
                    out.push(json!({"role": role, "content": text_of_parts(it.get("content").unwrap_or(&Value::Null))}));
                }
            }
        }
    }
    Value::Array(out)
}

fn responses_tools_to_openai(tools: &[Value]) -> Value {
    Value::Array(
        tools
            .iter()
            .filter(|t| t.get("type").and_then(Value::as_str) == Some("function"))
            .map(|t| {
                json!({"type": "function", "function": {
                    "name": t.get("name"),
                    "description": t.get("description"),
                    "parameters": t.get("parameters").cloned().unwrap_or_else(|| json!({"type": "object"})),
                }})
            })
            .collect(),
    )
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
    let before = json.get("tools").map(|t| t.as_array().map_or(0, Vec::len));
    merge_mcp_tools(&state, gen_path, &mut json);
    let body = if json.get("tools").map(|t| t.as_array().map_or(0, Vec::len)) != before {
        Bytes::from(serde_json::to_vec(&json).unwrap_or_default())
    } else {
        raw
    };
    let has_constraint = crate::scheduler::request_json_schema(gen_path, &json).is_some();
    let Some(params) = ChatParams::from_request(gen_path, &parts.headers, &body, &json, has_constraint) else {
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
