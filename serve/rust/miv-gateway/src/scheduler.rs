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
    openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig as WorkerHealthConfig},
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
        grammar: Option<&crate::ffi::MivGrammarCallbacks>,
    ) -> Result<(PreparedSubmit, StreamHandle), StructuredError> {
        let empty = Value::Null;
        let json = ctx.map_or(&empty, |c| &c.json);
        let path = ctx.map_or(COMPLETIONS_PATH, |c| c.path.as_str());
        let prompt: Vec<i32> = req
            .tokenized
            .as_ref()
            .map(|t| t.input_ids.iter().map(|&x| x as i32).collect())
            .unwrap_or_default();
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
                || json.get("tools").and_then(Value::as_array).is_some_and(|t| !t.is_empty()),
            best_effort_json: false,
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
    request_id: String,
    streaming: bool,
    prompt_tokens: u32,
    completion: u32,
    cached: u32,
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
                return Some((Err(Status::aborted("engine stream closed")), s));
            };
            if let Some(stats) = ev.stats {
                s.cached = u32::try_from(stats.prefix_restored_tokens).unwrap_or(u32::MAX);
            }
            match ev.kind {
                MIV_EVENT_STARTED => continue,
                MIV_EVENT_TOKENS => {
                    let ids: Vec<u32> = ev.tokens.iter().map(|&t| t as u32).collect();
                    s.completion += ids.len() as u32;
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
        };

        let chat = ctx.as_ref().and_then(|c| ChatParams::from_request(&c.path, &c.headers, &c.body, &c.json, constraint.is_some()));
        let st = state.clone();
        let sched_model = self.model_id.clone();
        let ctx2 = ctx.clone();
        let req2 = req.clone();
        let has_constraint = constraint.is_some();
        let submitted = tokio::task::spawn_blocking(move || {
            let me = MivScheduler { model_id: sched_model, state: Arc::downgrade(&st) };
            match &chat {
                Some(p) => p.with_c(|c| st.bridge.submit_chat(c, grammar.as_ref())),
                None => me.submit_tokens(&st, &req2, &sp, ctx2.as_deref(), has_constraint, grammar.as_ref()),
            }
        })
        .await
        .map_err(|e| Status::internal(e.to_string()))?;

        let (prepared, handle) = match submitted {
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
            request_id: req.request_id,
            streaming: req.stream,
            prompt_tokens: u32::try_from(prepared.prompt_tokens_len).unwrap_or(u32::MAX),
            completion: 0,
            cached: 0,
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

impl SmgPlane {
    /// Builds the smg app (must run inside the Tokio runtime).
    pub async fn build() -> Result<(Arc<Self>, axum::Router), String> {
        let rc = RouterConfig::builder()
            .regular_mode(vec![])
            .grpc_connection()
            .memory_history()
            .disable_tokenizer_autoload(true)
            .health_check_config(HealthCheckConfig { disable_health_check: true, ..Default::default() })
            .build()
            .map_err(|e| format!("smg router config: {e}"))?;
        let ctx = Arc::new(
            AppContext::from_config(rc, 1800, None, None)
                .await
                .map_err(|e| format!("smg app context: {e}"))?,
        );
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
        if let Some(rp) = meta.reasoning_parser.as_deref().filter(|s| !s.is_empty()) {
            card = card.with_reasoning_parser(rp);
        }
        if let Some(tp) = meta.tool_parser.as_deref().filter(|s| !s.is_empty()) {
            // smg registers Qwen3 XML tool calls as `qwen_coder`.
            card = card.with_tool_parser(if tp == "qwen3_coder" { "qwen_coder" } else { tp });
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
