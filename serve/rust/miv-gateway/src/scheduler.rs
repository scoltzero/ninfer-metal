//! In-process `SglangScheduler` gRPC service (over `tokio::io::duplex`, no TCP)
//! that hands smg's tokenized requests to the MIV C++ engine through
//! `c_bridge.h`, plus the smg data-plane bootstrap and dynamic model sync.

use std::{
    collections::HashMap,
    io,
    pin::Pin,
    sync::{
        atomic::{AtomicU8, Ordering},
        Arc, Weak,
    },
};

use futures_util::{stream, Stream, StreamExt as _};
use hyper_util::rt::TokioIo;
use serde_json::Value;
use smg::{
    app_context::AppContext,
    config::{HealthCheckConfig, RouterConfig},
    llm_tokenizer::TokenizerRegistry,
    middleware::AuthConfig,
    openai_protocol::{
        common::Tool, model_card::ModelCard, worker::HealthCheckConfig as WorkerHealthConfig,
    },
    reasoning_parser::{ParseError, ParserResult as ReasonResult, ReasoningParser},
    routers::{
        gateway::Gateway,
        grpc::{BackendClient, GrpcClient},
        factory::router_ids,
        RouterFactory,
    },
    server::{build_app, AppState},
    smg_grpc_client::{
        common_proto as common,
        sglang_proto::{
            self as pb, generate_response::Response as GenResp,
            sampling_params::Constraint,
            sglang_scheduler_server::{SglangScheduler, SglangSchedulerServer},
        },
        SglangSchedulerClient,
    },
    tool_parser::{
        errors::ParserResult,
        parsers::QwenXmlParser,
        types::ToolCallItem,
        QwenParser, StreamingParseResult, ToolCall, ToolParser,
    },
    worker::{BasicWorkerBuilder, ConnectionMode, RuntimeType, Worker},
};
use tokio::{sync::mpsc, task::JoinHandle};
use tonic::{transport::Endpoint, Request, Response, Status};

use crate::{
    ffi::{
        LoadedModelMetadata, MivTokenSubmitParams, OwnedStreamEvent, PreparedSubmit, StreamHandle,
        StructuredError, MIV_EVENT_ABORTED, MIV_EVENT_FAILED, MIV_EVENT_FINISHED, MIV_EVENT_STARTED,
        MIV_EVENT_TOKENS,
    },
    grammar::LlgConstraint,
    inference::{ctx_from_metadata, ChatParams, CtxInjector, ReqCtx, COMPLETIONS_PATH, MESSAGES_PATH, RESPONSES_PATH},
    server::GatewayAppState,
    tokenizer::BridgeTokenizer,
};

type BoxStream<T> = Pin<Box<dyn Stream<Item = Result<T, Status>> + Send>>;

/// JSON Schema requested by the raw body (used where smg does not emit a
/// constraint itself, e.g. Anthropic `output_config.format`).
pub fn request_json_schema(path: &str, json: &Value) -> Option<String> {
    let fmt = if path.starts_with(MESSAGES_PATH) {
        json.pointer("/output_config/format")?
    } else if path.starts_with(RESPONSES_PATH) {
        json.pointer("/text/format")?
    } else {
        json.get("response_format")?
    };
    match fmt.get("type")?.as_str()? {
        "json_object" => Some(r#"{"type":"object"}"#.to_string()),
        "json_schema" => {
            let schema = fmt.get("schema").or_else(|| fmt.pointer("/json_schema/schema"))?;
            schema.is_object().then(|| schema.to_string())
        }
        _ => None,
    }
}

fn has_key(json: &Value, keys: &[&str]) -> bool {
    keys.iter().any(|k| json.get(*k).is_some_and(|v| !v.is_null()))
}

fn status_from(err: &StructuredError) -> Status {
    match err.http_status {
        429 | 503 | 529 => Status::resource_exhausted(err.message.clone()),
        400..=499 => Status::invalid_argument(err.message.clone()),
        _ => Status::internal(err.message.clone()),
    }
}

pub struct MivScheduler {
    model_id: String,
    state: Weak<GatewayAppState>,
}

impl MivScheduler {
    fn record_headers(ctx: Option<&ReqCtx>, p: &PreparedSubmit) {
        let Some(ctx) = ctx else { return };
        if p.session_id_hash != 0 && !p.session_id.is_empty() {
            if let Ok(mut ps) = ctx.prepared_session.lock() {
                *ps = Some((p.session_id.clone(), p.session_id_hash));
            }
        }
        let Ok(mut h) = ctx.resp_headers.lock() else { return };
        if p.clamped_max_tokens >= 0 {
            h.push(("x-miv-clamped-max-tokens", p.clamped_max_tokens.to_string()));
        }
        if p.clamped_top_k >= 0 {
            h.push(("x-miv-clamped-top-k", p.clamped_top_k.to_string()));
        }
        if p.media_stripped_count > 0 {
            h.push(("x-miv-media-stripped", p.media_stripped_count.to_string()));
        }
    }

    fn submit_tokens(
        &self,
        state: &GatewayAppState,
        req: &pb::GenerateRequest,
        sp: &pb::SamplingParams,
        ctx: Option<&ReqCtx>,
        has_constraint: bool,
        best_effort_json: bool,
        grammar: Option<&crate::ffi::MivGrammarCallbacks>,
    ) -> Result<(PreparedSubmit, StreamHandle), StructuredError> {
        let empty = Value::Null;
        let json = ctx.map_or(&empty, |c| &c.json);
        let path = ctx.map_or(COMPLETIONS_PATH, |c| c.path.as_str());
        let prompt: Vec<i32> = if let Some(ids) = ctx.and_then(|c| c.prompt_token_ids.as_ref()) {
            ids.clone()
        } else {
            req.tokenized
                .as_ref()
                .map(|t| t.input_ids.iter().map(|&x| x as i32).collect())
                .unwrap_or_default()
        };
        let stop_flat: Vec<i32> = sp.stop_token_ids.iter().map(|&x| x as i32).collect();
        let stop_offsets: Vec<usize> = (0..=stop_flat.len()).collect();
        let headers = ctx.map(|c| crate::ffi::HeaderPairs::from_http(&c.headers));
        let body = ctx.map(|c| &c.body[..]).unwrap_or(&[]);
        let explicit_top_k = has_key(json, &["top_k"]);
        let seed = json.get("seed").and_then(Value::as_i64);
        let params = MivTokenSubmitParams {
            model_id: self.model_id.as_ptr().cast(),
            model_id_len: self.model_id.len(),
            request_path: path.as_ptr().cast(),
            request_path_len: path.len(),
            prompt_tokens: prompt.as_ptr(),
            prompt_tokens_len: prompt.len(),
            max_new_tokens: sp.max_new_tokens.map_or(0, |n| i32::try_from(n).unwrap_or(i32::MAX)),
            default_max_tokens: if path == COMPLETIONS_PATH { 256 } else { 0 },
            caller_explicit_max_tokens: has_key(json, &["max_tokens", "max_completion_tokens", "max_output_tokens"]),
            temperature_omitted: !has_key(json, &["temperature"]),
            temperature: sp.temperature,
            top_p: sp.top_p,
            min_p: sp.min_p,
            top_k: if explicit_top_k { sp.top_k } else { -1 },
            caller_explicit_top_k: explicit_top_k,
            seed: seed.unwrap_or(0) as u64,
            explicit_seed: seed.is_some(),
            repetition_penalty: sp.repetition_penalty,
            presence_penalty: sp.presence_penalty,
            frequency_penalty: sp.frequency_penalty,
            repetition_context_size: 0,
            stop_tokens_flat: stop_flat.as_ptr(),
            stop_seq_offsets: stop_offsets.as_ptr(),
            stop_seqs_count: stop_flat.len(),
            prompt_lookup_mode: -1,
            caller_explicit_thinking: false,
            suppress_thinking: false,
            explicit_thinking_budget: -1,
            reasoning_effort: std::ptr::null(),
            reasoning_effort_len: 0,
            has_tools_or_structured: has_constraint
                || best_effort_json
                || json.get("tools").and_then(Value::as_array).is_some_and(|t| !t.is_empty()),
            best_effort_json,
            stream: req.stream,
            checkpoints: std::ptr::null(),
            checkpoints_len: 0,
            auto_infer_checkpoints: true,
            pin_prefix: false,
            tools_pinned: false,
            system_pinned: false,
            explicit_session_id: std::ptr::null(),
            explicit_session_id_len: 0,
            explicit_session_id_hash: 0,
            explicit_supersede_key: std::ptr::null(),
            explicit_supersede_key_len: 0,
            headers: headers.as_ref().map_or(std::ptr::null(), |h| h.as_ptr()),
            headers_count: headers.as_ref().map_or(0, |h| h.len()),
            raw_body_json: body.as_ptr().cast(),
            raw_body_json_len: body.len(),
        };
        state.bridge.submit_tokens(&params, grammar)
    }
}

struct StreamState {
    rx: mpsc::UnboundedReceiver<OwnedStreamEvent>,
    /// Keeps the engine stream alive; dropping the last reference cancels it.
    _handle: Arc<StreamHandle>,
    active: Weak<GatewayAppState>,
    req_ctx: Option<Arc<ReqCtx>>,
    request_id: String,
    streaming: bool,
    prompt_tokens: u32,
    completion: u32,
    cached: u32,
    prefix_ids: Vec<u32>,
    output: Vec<u32>,
    done: bool,
}

impl Drop for StreamState {
    fn drop(&mut self) {
        if let Some(st) = self.active.upgrade() {
            if let Ok(mut m) = st.active_streams.lock() {
                m.remove(&self.request_id);
            }
        }
    }
}

fn finish_reason(kind: u8, reason: &str) -> &'static str {
    if kind == MIV_EVENT_ABORTED || reason.contains("abort") {
        "abort"
    } else if reason == "length" || reason == "max_tokens" {
        "length"
    } else {
        "stop"
    }
}

fn response_stream(s: StreamState) -> BoxStream<pb::GenerateResponse> {
    Box::pin(stream::unfold(s, |mut s| async move {
        loop {
            if s.done {
                return None;
            }
            let Some(ev) = s.rx.recv().await else {
                s.done = true;
                if let Some(c) = &s.req_ctx {
                    c.aborted.store(true, Ordering::Release);
                }
                return Some((Err(Status::aborted("engine stream closed")), s));
            };
            if let Some(stats) = ev.stats {
                s.cached = u32::try_from(stats.prefix_restored_tokens).unwrap_or(u32::MAX);
            }
            match ev.kind {
                MIV_EVENT_STARTED => continue,
                MIV_EVENT_TOKENS => {
                    let mut ids: Vec<u32> = ev.tokens.iter().filter_map(|&t| u32::try_from(t).ok()).collect();
                    if ids.is_empty() {
                        continue;
                    }
                    s.completion += ids.len() as u32;
                    if !s.prefix_ids.is_empty() {
                        let mut combined = std::mem::take(&mut s.prefix_ids);
                        combined.extend_from_slice(&ids);
                        ids = combined;
                    }
                    if !s.streaming {
                        s.output.extend_from_slice(&ids);
                        continue;
                    }
                    let chunk = pb::GenerateStreamChunk {
                        token_ids: ids,
                        prompt_tokens: s.prompt_tokens,
                        completion_tokens: s.completion,
                        cached_tokens: s.cached,
                        ..Default::default()
                    };
                    let rid = s.request_id.clone();
                    return Some((Ok(pb::GenerateResponse { request_id: rid, response: Some(GenResp::Chunk(chunk)) }), s));
                }
                MIV_EVENT_FINISHED | MIV_EVENT_ABORTED => {
                    s.done = true;
                    if ev.kind == MIV_EVENT_ABORTED {
                        if let Some(c) = &s.req_ctx {
                            c.aborted.store(true, Ordering::Release);
                        }
                    }
                    let complete = pb::GenerateComplete {
                        output_ids: std::mem::take(&mut s.output),
                        finish_reason: finish_reason(ev.kind, &ev.finish_reason).to_string(),
                        prompt_tokens: s.prompt_tokens,
                        completion_tokens: s.completion,
                        cached_tokens: s.cached,
                        ..Default::default()
                    };
                    let rid = s.request_id.clone();
                    return Some((Ok(pb::GenerateResponse { request_id: rid, response: Some(GenResp::Complete(complete)) }), s));
                }
                MIV_EVENT_FAILED => {
                    s.done = true;
                    let msg = if ev.error.is_empty() { "engine generation failed".to_string() } else { ev.error };
                    if let Some(c) = &s.req_ctx {
                        if let Ok(mut g) = c.stream_error.lock() {
                            *g = Some(msg.clone());
                        }
                    }
                    return Some((Err(Status::internal(msg)), s));
                }
                _ => continue,
            }
        }
    }))
}

#[tonic::async_trait]
impl SglangScheduler for MivScheduler {
    type GenerateStream = BoxStream<pb::GenerateResponse>;
    type GetTokenizerStream = BoxStream<common::GetTokenizerChunk>;
    type SubscribeKvEventsStream = BoxStream<common::KvEventBatch>;

    async fn generate(&self, request: Request<pb::GenerateRequest>) -> Result<Response<Self::GenerateStream>, Status> {
        let state = self.state.upgrade().ok_or_else(|| Status::unavailable("gateway stopped"))?;
        let ctx = ctx_from_metadata(request.metadata());
        let req = request.into_inner();
        let sp = req.sampling_params.clone().unwrap_or_default();
        let constraint = sp.constraint.clone().or_else(|| {
            ctx.as_ref()
                .and_then(|c| request_json_schema(&c.path, &c.json))
                .map(Constraint::JsonSchema)
        });

        let schema_hint = match &constraint {
            Some(Constraint::JsonSchema(s)) => Some(s.clone()),
            _ => None,
        };
        let mut best_effort_json = false;
        let think_init = Arc::new(AtomicU8::new(0));
        let grammar = match &constraint {
            None => None,
            Some(c) => {
                let st = state.clone();
                let model = self.model_id.clone();
                let c = c.clone();
                let ti = think_init.clone();
                let built = tokio::task::spawn_blocking(move || {
                    let env = st.grammar.get_or_build(&st.bridge, &model)?;
                    LlgConstraint::compile(env, &c, ti)
                })
                .await
                .map_err(|e| Status::internal(e.to_string()))?;
                match built {
                    Ok(g) => Some(g.into_callbacks()),
                    Err(msg) => {
                        let reject_policy =
                            state.bridge.server_config().strict_json_schema_policy == "reject";
                        if !reject_policy {
                            best_effort_json = true;
                            if let Some(c) = &ctx {
                                if let Ok(mut h) = c.resp_headers.lock() {
                                    h.push((
                                        "x-miv-structured-output-mode",
                                        "best_effort_unconstrained".to_string(),
                                    ));
                                }
                            }
                            None
                        } else {
                            if let Some(c) = &ctx {
                                if let Ok(mut e) = c.error.lock() {
                                    *e = Some(StructuredError {
                                        http_status: 400,
                                        error_type: "invalid_request_error".into(),
                                        error_code: "invalid_response_format".into(),
                                        error_param: "response_format".into(),
                                        message: msg.clone(),
                                        retry_after_1s: false,
                                    });
                                }
                            }
                            return Err(Status::invalid_argument(msg));
                        }
                    }
                }
            }
        };

        let mut chat = ctx.as_ref().and_then(|c| {
            ChatParams::from_request(
                &c.path,
                &c.headers,
                &c.body,
                &c.json,
                constraint.is_some(),
                c.resolved_messages_json.as_deref(),
            )
        });
        if let Some(p) = &mut chat {
            p.best_effort_json = best_effort_json;
            p.schema_hint = schema_hint;
        }
        let st = state.clone();
        let sched_model = self.model_id.clone();
        let ctx2 = ctx.clone();
        let req2 = req.clone();
        let has_constraint = constraint.is_some() && !best_effort_json;
        let has_chat = chat.is_some();
        let submitted = tokio::task::spawn_blocking(move || {
            let me = MivScheduler { model_id: sched_model.clone(), state: Arc::downgrade(&st) };
            let res = match &chat {
                Some(p) => p.with_c(|c| st.bridge.submit_chat(c, grammar.as_ref())),
                None => me.submit_tokens(&st, &req2, &sp, ctx2.as_deref(), has_constraint, best_effort_json, grammar.as_ref()),
            };
            res.map(|(prep, h)| {
                let prefix_ids: Vec<u32> = if has_chat && prep.prompt_opens_think != req2.require_reasoning {
                    let tag = if prep.prompt_opens_think { "<think>" } else { "</think>" };
                    st.bridge
                        .encode_text(&sched_model, tag, false)
                        .unwrap_or_default()
                        .into_iter()
                        .filter_map(|t| u32::try_from(t).ok())
                        .collect()
                } else {
                    Vec::new()
                };
                (prep, h, prefix_ids)
            })
        })
        .await
        .map_err(|e| Status::internal(e.to_string()))?;

        let (prepared, handle, prefix_ids) = match submitted {
            Ok(v) => v,
            Err(err) => {
                let status = status_from(&err);
                if let Some(c) = &ctx {
                    if let Ok(mut e) = c.error.lock() {
                        *e = Some(err);
                    }
                }
                return Err(status);
            }
        };
        think_init.store(if prepared.prompt_opens_think { 1 } else { 2 }, Ordering::Release);
        Self::record_headers(ctx.as_deref(), &prepared);

        let handle = Arc::new(handle);
        if let Some(c) = &ctx {
            if let Ok(mut sh) = c.stream_handle.lock() {
                *sh = Some(handle.clone());
            }
        }
        let (tx, rx) = mpsc::unbounded_channel();
        if !handle.start_push(tx) {
            return Err(Status::internal("failed to start engine event pump"));
        }
        if let Ok(mut m) = state.active_streams.lock() {
            m.insert(req.request_id.clone(), handle.clone());
        }
        let s = StreamState {
            rx,
            _handle: handle,
            active: Arc::downgrade(&state),
            req_ctx: ctx,
            request_id: req.request_id,
            streaming: req.stream,
            prompt_tokens: u32::try_from(prepared.prompt_tokens_len).unwrap_or(u32::MAX),
            completion: 0,
            cached: 0,
            prefix_ids,
            output: Vec::new(),
            done: false,
        };
        Ok(Response::new(response_stream(s)))
    }

    async fn abort(&self, request: Request<pb::AbortRequest>) -> Result<Response<pb::AbortResponse>, Status> {
        let rid = request.into_inner().request_id;
        let handle = self
            .state
            .upgrade()
            .and_then(|st| st.active_streams.lock().ok().and_then(|m| m.get(&rid).cloned()));
        if let Some(h) = &handle {
            h.cancel();
        }
        Ok(Response::new(pb::AbortResponse { success: handle.is_some(), message: String::new() }))
    }

    async fn health_check(&self, _: Request<pb::HealthCheckRequest>) -> Result<Response<pb::HealthCheckResponse>, Status> {
        Ok(Response::new(pb::HealthCheckResponse { healthy: true, message: String::new() }))
    }

    async fn embed(&self, _: Request<pb::EmbedRequest>) -> Result<Response<pb::EmbedResponse>, Status> {
        Err(Status::unimplemented("embeddings are served by the auxiliary service"))
    }
    async fn get_model_info(&self, _: Request<pb::GetModelInfoRequest>) -> Result<Response<pb::GetModelInfoResponse>, Status> {
        Err(Status::unimplemented("model metadata is registered in-process"))
    }
    async fn get_server_info(&self, _: Request<pb::GetServerInfoRequest>) -> Result<Response<pb::GetServerInfoResponse>, Status> {
        Err(Status::unimplemented("server info is served by /v1/server-info"))
    }
    async fn get_loads(&self, _: Request<pb::GetLoadsRequest>) -> Result<Response<pb::GetLoadsResponse>, Status> {
        Err(Status::unimplemented("load reporting is not used"))
    }
    async fn flush_cache(&self, _: Request<common::FlushCacheRequest>) -> Result<Response<common::FlushCacheResponse>, Status> {
        Err(Status::unimplemented("use /v1/cache/clear"))
    }
    async fn start_profile(&self, _: Request<common::StartProfileRequest>) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("profiling is not supported"))
    }
    async fn stop_profile(&self, _: Request<common::StopProfileRequest>) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("profiling is not supported"))
    }
    async fn get_tokenizer(&self, _: Request<common::GetTokenizerRequest>) -> Result<Response<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("tokenizer is registered in-process"))
    }
    async fn subscribe_kv_events(&self, _: Request<common::SubscribeKvEventsRequest>) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        Err(Status::unimplemented("kv events are not exported"))
    }
    async fn load_lo_ra_adapter(&self, _: Request<pb::LoadLoRaAdapterRequest>) -> Result<Response<pb::LoadLoRaAdapterResponse>, Status> {
        Err(Status::unimplemented("LoRA is configured at model load"))
    }
    async fn unload_lo_ra_adapter(&self, _: Request<pb::UnloadLoRaAdapterRequest>) -> Result<Response<pb::UnloadLoRaAdapterResponse>, Status> {
        Err(Status::unimplemented("LoRA is configured at model load"))
    }
    async fn list_loaded_lo_ra_adapters(&self, _: Request<pb::ListLoadedLoRaAdaptersRequest>) -> Result<Response<pb::ListLoadedLoRaAdaptersResponse>, Status> {
        Err(Status::unimplemented("LoRA is configured at model load"))
    }
}

/// Serves `svc` on in-memory duplex pipes and returns a channel dialing it.
fn inproc_channel(svc: MivScheduler) -> Result<(tonic::transport::Channel, JoinHandle<()>), String> {
    let (conn_tx, conn_rx) = mpsc::unbounded_channel::<tokio::io::DuplexStream>();
    let incoming = tokio_stream::wrappers::UnboundedReceiverStream::new(conn_rx).map(Ok::<_, io::Error>);
    let server = tokio::spawn(async move {
        let _ = tonic::transport::Server::builder()
            .add_service(SglangSchedulerServer::new(svc))
            .serve_with_incoming(incoming)
            .await;
    });
    let connector = tower::service_fn(move |_: http::Uri| {
        let tx = conn_tx.clone();
        async move {
            let (client, server) = tokio::io::duplex(1 << 20);
            tx.send(server).map_err(|_| io::Error::other("in-process scheduler stopped"))?;
            Ok::<_, io::Error>(TokioIo::new(client))
        }
    });
    let channel = Endpoint::from_static("http://inproc.miv")
        .connect_with_connector_lazy(connector);
    Ok((channel, server))
}


struct Registered {
    url: String,
    tokenizer_id: String,
    server: JoinHandle<()>,
}

/// smg app context + per-model in-process workers.
pub struct SmgPlane {
    ctx: Arc<AppContext>,
    models: tokio::sync::Mutex<HashMap<String, Registered>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum QwenToolDialect {
    Undecided,
    Xml,
    Json,
}

/// Dual Qwen tool-call parser supporting both Qwen3-Coder/Qwen3.8 XML
/// (`<tool_call>\n<function=...>`) and Qwen2.5/Qwen3 JSON
/// (`<tool_call>\n{"name": ...}`).
struct MivQwenToolParser {
    xml: QwenXmlParser,
    json: QwenParser,
    dialect: QwenToolDialect,
    pending: String,
}

impl MivQwenToolParser {
    fn new() -> Self {
        Self {
            xml: QwenXmlParser::new(),
            json: QwenParser::new(),
            dialect: QwenToolDialect::Undecided,
            pending: String::new(),
        }
    }

    fn trailing_marker_prefix_len(s: &str) -> usize {
        let mut best = 0;
        for marker in ["<tool_call>", "<function="] {
            let max_k = (marker.len() - 1).min(s.len());
            for k in (1..=max_k).rev() {
                if s.is_char_boundary(s.len() - k) && s[s.len() - k..] == marker[..k] {
                    best = best.max(k);
                    break;
                }
            }
        }
        best
    }
}

#[tonic::async_trait]
impl ToolParser for MivQwenToolParser {
    async fn parse_complete(&self, output: &str) -> ParserResult<(String, Vec<ToolCall>)> {
        if output.contains("<function=") {
            self.xml.parse_complete(output).await
        } else {
            self.json.parse_complete(output).await
        }
    }

    async fn parse_complete_with_tools(
        &self,
        output: &str,
        tools: &[Tool],
    ) -> ParserResult<(String, Vec<ToolCall>)> {
        if output.contains("<function=") {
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
            QwenToolDialect::Undecided => {}
        }
        self.pending.push_str(chunk);
        let tc_pos = self.pending.find("<tool_call>");
        let fn_pos = self.pending.find("<function=");
        if let Some(pos) = tc_pos.filter(|&p| fn_pos.is_none_or(|fp| p <= fp)) {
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
                QwenToolDialect::Undecided => unreachable!(),
            };
        }
        if let Some(pos) = fn_pos {
            let after = &self.pending[pos + "<function=".len()..];
            if let Some(gt) = after.find('>') {
                let raw_name = after[..gt].trim();
                let valid_ident = !raw_name.is_empty()
                    && raw_name
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':'));
                if valid_ident {
                    let prefix_normal = self.pending[..pos].to_string();
                    let rest = self.pending[pos..].to_string();
                    self.pending.clear();
                    self.dialect = QwenToolDialect::Xml;
                    let synthesized = format!("<tool_call>{rest}");
                    let mut res = self.xml.parse_incremental(&synthesized, tools).await?;
                    if !prefix_normal.is_empty() {
                        res.normal_text = format!("{prefix_normal}{}", res.normal_text);
                    }
                    return Ok(res);
                }
            } else if after.len() < 128 && !after.contains('\n') {
                let normal = self.pending[..pos].to_string();
                self.pending.drain(..pos);
                return Ok(StreamingParseResult { normal_text: normal, calls: vec![] });
            }
        }
        let hold = Self::trailing_marker_prefix_len(&self.pending);
        let emit_len = self.pending.len() - hold;
        let normal = self.pending[..emit_len].to_string();
        self.pending.drain(..emit_len);
        Ok(StreamingParseResult { normal_text: normal, calls: vec![] })
    }

    fn has_tool_markers(&self, text: &str) -> bool {
        self.xml.has_tool_markers(text) || self.json.has_tool_markers(text)
    }

    fn get_unstreamed_tool_args(&self) -> Option<Vec<ToolCallItem>> {
        match self.dialect {
            QwenToolDialect::Xml => self.xml.get_unstreamed_tool_args(),
            QwenToolDialect::Json => self.json.get_unstreamed_tool_args(),
            QwenToolDialect::Undecided => None,
        }
    }

    fn take_unstreamed_normal_text(&mut self) -> String {
        let mut out = std::mem::take(&mut self.pending);
        match self.dialect {
            QwenToolDialect::Xml => out.push_str(&self.xml.take_unstreamed_normal_text()),
            QwenToolDialect::Json => out.push_str(&self.json.take_unstreamed_normal_text()),
            QwenToolDialect::Undecided => {}
        }
        out
    }

    fn reset(&mut self) {
        self.xml.reset();
        self.json.reset();
        self.dialect = QwenToolDialect::Undecided;
        self.pending.clear();
    }
}

/// Streaming-safe Qwen3/Qwen3.8 `<think>...</think>` parser that holds back
/// split tag prefixes (`<th`+`ink>`, `</thi`+`nk>`) across chunk boundaries and
/// trims separator newlines around `<think>` and `</think>`.
struct MivQwen3ReasoningParser {
    in_reasoning: bool,
    stripped_start: bool,
    closed_reasoning: bool,
    trim_reasoning_lead: bool,
    trim_normal_lead: bool,
    buf: String,
}

impl MivQwen3ReasoningParser {
    const START: &'static str = "<think>";
    const END: &'static str = "</think>";

    fn new() -> Self {
        Self {
            in_reasoning: false,
            stripped_start: false,
            closed_reasoning: false,
            trim_reasoning_lead: true,
            trim_normal_lead: false,
            buf: String::new(),
        }
    }

    fn trailing_prefix_len(s: &str, marker: &str) -> usize {
        let max_k = (marker.len() - 1).min(s.len());
        for k in (1..=max_k).rev() {
            if s.is_char_boundary(s.len() - k) && s[s.len() - k..] == marker[..k] {
                return k;
            }
        }
        0
    }
}

impl ReasoningParser for MivQwen3ReasoningParser {
    fn detect_and_parse_reasoning(&mut self, text: &str) -> Result<ReasonResult, ParseError> {
        let in_r = self.in_reasoning || text.contains(Self::START);
        if !in_r {
            return Ok(ReasonResult::normal(text.to_string()));
        }
        let body = if let Some(idx) = text.find(Self::START) {
            &text[idx + Self::START.len()..]
        } else {
            text
        };
        let Some(end_idx) = body.find(Self::END) else {
            let r = body.trim_matches(['\r', '\n']).to_string();
            return Ok(ReasonResult::reasoning(r));
        };
        let reasoning = body[..end_idx].trim_matches(['\r', '\n']).to_string();
        let normal = body[end_idx + Self::END.len()..]
            .trim_start_matches(['\r', '\n'])
            .to_string();
        Ok(ReasonResult::new(normal, reasoning))
    }

    fn parse_reasoning_streaming_incremental(&mut self, text: &str) -> Result<ReasonResult, ParseError> {
        self.buf.push_str(text);
        let mut reasoning_out = String::new();
        let mut normal_out = String::new();

        if !self.in_reasoning && !self.closed_reasoning && !self.stripped_start {
            if let Some(idx) = self.buf.find(Self::START) {
                if idx > 0 {
                    normal_out.push_str(&self.buf[..idx]);
                }
                self.buf.drain(..idx + Self::START.len());
                self.in_reasoning = true;
                self.stripped_start = true;
                self.trim_reasoning_lead = true;
            } else {
                let hold = Self::trailing_prefix_len(&self.buf, Self::START);
                let emit = self.buf.len() - hold;
                normal_out.push_str(&self.buf[..emit]);
                self.buf.drain(..emit);
                return Ok(ReasonResult::new(normal_out, reasoning_out));
            }
        }

        if self.in_reasoning {
            if self.trim_reasoning_lead {
                let trimmed = self.buf.trim_start_matches(['\r', '\n']).len();
                let drop_n = self.buf.len() - trimmed;
                if drop_n > 0 {
                    self.buf.drain(..drop_n);
                }
                if !self.buf.is_empty() {
                    self.trim_reasoning_lead = false;
                }
            }
            if let Some(end_idx) = self.buf.find(Self::END) {
                let r_piece = self.buf[..end_idx].trim_end_matches(['\r', '\n']);
                reasoning_out.push_str(r_piece);
                self.buf.drain(..end_idx + Self::END.len());
                self.in_reasoning = false;
                self.closed_reasoning = true;
                self.trim_normal_lead = true;
            } else {
                let hold = Self::trailing_prefix_len(&self.buf, Self::END);
                let emit = self.buf.len() - hold;
                reasoning_out.push_str(&self.buf[..emit]);
                self.buf.drain(..emit);
                return Ok(ReasonResult::new(normal_out, reasoning_out));
            }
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
                normal_out.push_str(&self.buf);
                self.buf.clear();
            }
        }

        Ok(ReasonResult::new(normal_out, reasoning_out))
    }

    fn flush(&mut self) -> Result<ReasonResult, ParseError> {
        let rest = std::mem::take(&mut self.buf);
        if self.in_reasoning {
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

impl SmgPlane {
    pub fn response_storage(&self) -> &Arc<dyn smg::smg_data_connector::ResponseStorage> {
        &self.ctx.response_storage
    }

    pub fn conversation_storage(&self) -> &dyn smg::smg_data_connector::ConversationStorage {
        self.ctx.conversation_storage.as_ref()
    }

    pub fn conversation_item_storage(&self) -> &dyn smg::smg_data_connector::ConversationItemStorage {
        self.ctx.conversation_item_storage.as_ref()
    }

    /// Builds the smg app (must run inside the Tokio runtime).
    pub async fn build() -> Result<(Arc<Self>, axum::Router), String> {
        let rc = RouterConfig::builder()
            .regular_mode(vec![])
            .grpc_connection()
            .memory_history()
            .disable_tokenizer_autoload(true)
            .disable_load_monitoring(true)
            .worker_overload_protection(false)
            .disable_retries()
            .circuit_breaker(false)
            .health_check_config(HealthCheckConfig { disable_health_check: true, ..Default::default() })
            .build()
            .map_err(|e| format!("smg router config: {e}"))?;
        let ctx = Arc::new(
            AppContext::from_config(rc, 1800, None, None)
                .await
                .map_err(|e| format!("smg app context: {e}"))?,
        );
        if let Some(f) = &ctx.reasoning_parser_factory {
            f.registry()
                .register_parser("miv_qwen3", || Box::new(MivQwen3ReasoningParser::new()));
        }
        if let Some(f) = &ctx.tool_parser_factory {
            f.registry()
                .register_parser("miv_qwen", || Box::new(MivQwenToolParser::new()));
        }
        let gw = Arc::new(Gateway::new(ctx.worker_registry.clone()));
        let router = RouterFactory::create_router(&ctx)
            .await
            .map_err(|e| format!("smg router: {e}"))?;
        gw.register_router(router_ids::GRPC_REGULAR, Arc::from(router));
        let state = Arc::new(AppState {
            router: gw.clone(),
            context: ctx.clone(),
            admission_queue: None,
            gateway: Some(gw),
            mesh_handler: None,
            mesh_adapters: None,
            probe_state: smg::health::ProbeState::new(ctx.inflight_tracker.clone()),
        });
        let app = build_app(state, AuthConfig::new(None), AuthConfig::new(None), None, 256 << 20, vec!["x-request-id".into()], vec![])
            .map_err(|e| format!("smg app: {e}"))?;
        Ok((Arc::new(Self { ctx, models: tokio::sync::Mutex::new(HashMap::new()) }), app))
    }

    /// Aborts all in-process gRPC model tasks when the gateway stops.
    pub async fn shutdown(&self) {
        let mut models = self.models.lock().await;
        for (id, r) in models.drain() {
            self.ctx.worker_registry.remove_by_url(&r.url);
            self.ctx.policy_registry.on_worker_removed(&id);
            self.ctx.tokenizer_registry.remove(&r.tokenizer_id);
            r.server.abort();
        }
    }

    /// Registers newly loaded models and removes unloaded ones.
    pub async fn sync(&self, state: &Arc<GatewayAppState>, loaded: &[LoadedModelMetadata]) {
        let mut models = self.models.lock().await;
        let removed: Vec<String> = models.keys().filter(|id| !loaded.iter().any(|m| &m.id == *id)).cloned().collect();
        for id in removed {
            if let Some(r) = models.remove(&id) {
                self.ctx.worker_registry.remove_by_url(&r.url);
                self.ctx.policy_registry.on_worker_removed(&id);
                self.ctx.tokenizer_registry.remove(&r.tokenizer_id);
                r.server.abort();
            }
        }
        let added: Vec<&LoadedModelMetadata> = loaded.iter().filter(|m| !models.contains_key(&m.id)).collect();
        for meta in added {
            match self.register(state, meta).await {
                Ok(r) => {
                    models.insert(meta.id.clone(), r);
                }
                Err(e) => eprintln!("[miv-gateway] failed to register model '{}': {e}", meta.id),
            }
        }
    }

    async fn register(&self, state: &Arc<GatewayAppState>, meta: &LoadedModelMetadata) -> Result<Registered, String> {
        let bridge = state.bridge.clone();
        let m = meta.clone();
        let tok = tokio::task::spawn_blocking(move || BridgeTokenizer::new(bridge, &m))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let tokenizer_id = TokenizerRegistry::generate_id();
        let tok: Arc<dyn smg::llm_tokenizer::traits::Tokenizer> = Arc::new(tok);
        self.ctx
            .tokenizer_registry
            .load(&tokenizer_id, &meta.id, "miv-inproc", || async move { Ok::<_, String>(tok) })
            .await
            .map_err(|e| format!("tokenizer registration: {e:?}"))?;

        let (channel, server) = inproc_channel(MivScheduler { model_id: meta.id.clone(), state: Arc::downgrade(state) })?;
        let client = SglangSchedulerClient::from_channel_with_trace_injector(channel, Arc::new(CtxInjector));
        let mut card = ModelCard::new(meta.id.clone()).with_aliases(meta.aliases.clone());
        let rp = match meta.reasoning_parser.as_deref().filter(|s| !s.is_empty()) {
            None | Some("qwen3" | "qwen3_thinking") => "miv_qwen3",
            Some(other) => other,
        };
        card = card.with_reasoning_parser(rp);
        if let Some(tp) = meta.tool_parser.as_deref().filter(|s| !s.is_empty()) {
            let mapped = match tp {
                "qwen3_coder" | "qwen25" | "qwen" | "qwen_xml" | "qwen_coder" => "miv_qwen",
                other => other,
            };
            card = card.with_tool_parser(mapped);
        }
        let url = format!("grpc://inproc/{}", meta.id);
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url.clone())
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .health_config(WorkerHealthConfig { disable_health_check: true, ..Default::default() })
                .backend_client(BackendClient::Grpc(GrpcClient::Sglang(client)))
                .model(card)
                .build(),
        );
        self.ctx.worker_registry.register_or_replace(worker.clone());
        self.ctx.policy_registry.on_worker_added(&meta.id, None);
        worker.set_completion_sink(Some(self.ctx.policy_registry.completion_sink()));
        Ok(Registered { url, tokenizer_id, server })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use smg::openai_protocol::common::Function;

    fn make_tool(name: &str) -> Tool {
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: name.to_string(),
                description: None,
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {"path": {"type": "string"}}
                }),
                strict: None,
            },
        }
    }

    #[tokio::test]
    async fn qwen_xml_parser_handles_undeclared_namespaced_and_bare_windows_tool_calls() {
        // 1. Screenshot 1 exact reproduction: model emits `<tool_call><function=read_file>...`
        // while Windows Codex only declared `exec_command`. Must NOT strip `<tool_call>` and leak XML!
        let only_exec = vec![make_tool("exec_command")];
        let mut parser = MivQwenToolParser::new();
        let chunks = [
            "REA CLI ready:\n<tool_",
            "call>\n<function=read_file>\n<parameter=path>\nC:\\codex\\unraid_strings.txt\n</parameter>\n</function>\n</tool_call>",
        ];
        let mut normal = String::new();
        let mut call_name = None;
        let mut args = String::new();
        for ch in chunks {
            let r = parser.parse_incremental(ch, &only_exec).await.unwrap();
            normal.push_str(&r.normal_text);
            for c in r.calls {
                if c.name.is_some() {
                    call_name = c.name;
                }
                args.push_str(&c.parameters);
            }
        }
        normal.push_str(&parser.take_unstreamed_normal_text());
        assert_eq!(normal, "REA CLI ready:\n");
        assert_eq!(call_name.as_deref(), Some("read_file"));
        let parsed_args: Value = serde_json::from_str(&args).unwrap();
        assert_eq!(parsed_args["path"], r"C:\codex\unraid_strings.txt");

        // 2. Namespaced tool (`workspace.read_file`) matched by bare `<function=read_file>`
        let namespaced = vec![make_tool("workspace.read_file")];
        let mut parser2 = MivQwenToolParser::new();
        let r2 = parser2
            .parse_incremental(
                "<tool_call>\n<function=read_file>\n<parameter=path>C:\\codex\\unraid_strings.txt</parameter>\n</function>\n</tool_call>",
                &namespaced,
            )
            .await
            .unwrap();
        assert_eq!(r2.calls[0].name.as_deref(), Some("workspace.read_file"));

        // 3. Bare `<function=read_file>...</function>\n</tool_call>` without `<tool_call>` (heretic fine-tune)
        let mut parser3 = MivQwenToolParser::new();
        let bare = "<function=read_file>\n<parameter=path>\nC:\\codex\\unraid_strings.txt\n</parameter>\n</function>\n</tool_call>";
        let r3 = parser3.parse_incremental(bare, &only_exec).await.unwrap();
        assert!(r3.normal_text.is_empty());
        assert_eq!(r3.calls[0].name.as_deref(), Some("read_file"));
        let args3: String = r3.calls.iter().map(|c| c.parameters.as_str()).collect();
        let v3: Value = serde_json::from_str(&args3).unwrap();
        assert_eq!(v3["path"], r"C:\codex\unraid_strings.txt");

        let (norm_complete, complete_calls) = parser3
            .parse_complete_with_tools(bare, &only_exec)
            .await
            .unwrap();
        assert!(norm_complete.is_empty());
        assert_eq!(complete_calls.len(), 1);
        assert_eq!(complete_calls[0].function.name, "read_file");
    }
}
