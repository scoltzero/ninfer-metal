use std::{
    collections::HashMap,
    ffi::CString,
    net::TcpListener as StdTcpListener,
    sync::{
        atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering},
        Arc, Mutex, OnceLock,
    },
    time::Duration,
};

use axum::{
    body::Body,
    routing::{any, get, post},
    Router,
};
use hyper::body::Incoming;
use hyper_util::{
    rt::{TokioExecutor, TokioIo},
    server::{conn::auto::Builder as ConnBuilder, graceful::GracefulShutdown},
};
use tokio::{net::TcpListener, runtime::Runtime, sync::Notify, task::JoinSet};
use tower::{ServiceBuilder, ServiceExt as _};

use crate::{
    aux_proxy::{build_aux_http_client, handle_aux_audio_upload, handle_aux_passthrough},
    control_routes::{self, handle_control},
    ffi::{Bridge, LoadedModelMetadata, MivGatewayContext, StreamHandle},
    grammar::GrammarEnvCache,
    inference::{
        handle_cancel_response, handle_count_tokens, handle_delete_response, handle_get_response,
        inference_ctx_layer, InFlightResponse,
    },
    middleware::{MivPreRoutingLayer, PeerAddr},
    responses_store::BoundedTtlMap,
    scheduler::SmgPlane,
};

fn build_runtime() -> Result<Runtime, String> {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(std::thread::available_parallelism().map_or(4, |n| n.get().clamp(2, 8)))
        .thread_name("miv-gateway")
        .enable_all()
        .build()
        .map_err(|e| format!("failed to start Tokio runtime: {e}"))
}

pub struct GatewayAppState {
    pub bridge: Arc<Bridge>,
    pub cors: bool,
    pub max_audio_upload_mb: u64,
    pub aux_client: reqwest::Client,
    pub grammar: GrammarEnvCache,
    /// Cached loaded model metadata synced from C++ (`sync_models`).
    pub loaded_models: Mutex<Vec<LoadedModelMetadata>>,
    /// smg request id -> live engine stream (for `Abort` RPCs and shutdown).
    pub active_streams: Mutex<HashMap<String, Arc<StreamHandle>>>,
    /// In-flight `/v1/responses` streams keyed by `resp_*` id.
    pub active_responses: Mutex<HashMap<String, Arc<InFlightResponse>>>,
    /// Responses cancelled via `POST /v1/responses/{id}/cancel`.
    pub cancelled_responses: Mutex<BoundedTtlMap<String, serde_json::Value>>,
    /// Responses deleted via `DELETE /v1/responses/{id}` while in flight.
    pub deleted_responses: Mutex<BoundedTtlMap<String, ()>>,
    /// `resp_*` id -> `(session_id, session_id_hash)` for `previous_response_id` inheritance.
    pub response_sessions: Mutex<BoundedTtlMap<String, (String, u64)>>,
    /// `resp_*` id -> requested model alias for `GET /v1/responses/{id}` echo parity.
    pub response_models: Mutex<BoundedTtlMap<String, String>>,
    /// Tracked count of persisted responses reported to C++ telemetry.
    pub responses_store_count: Arc<AtomicU64>,
    plane: OnceLock<Arc<SmgPlane>>,
    models_generation: AtomicU64,
    sync_lock: tokio::sync::Mutex<()>,
}

impl GatewayAppState {
    pub fn plane(&self) -> Option<&Arc<SmgPlane>> {
        self.plane.get()
    }
    /// Mirrors C++ loaded models into smg's worker/tokenizer registries.
    /// Cheap when nothing changed (one FFI fingerprint read).
    pub async fn sync_models(self: &Arc<Self>) {
        self.sync_models_inner(None).await;
    }

    /// Ensures `model_id` is present in smg's worker registry, forcing a resync
    /// if the worker is missing or the host generation advanced.
    pub async fn ensure_model_registered(self: &Arc<Self>, model_id: &str) {
        if model_id.is_empty() {
            return;
        }
        self.sync_models_inner(Some(model_id)).await;
    }

    async fn sync_models_inner(self: &Arc<Self>, required_model: Option<&str>) {
        let Some(plane) = self.plane.get().cloned() else { return };
        let missing_required = required_model.is_some_and(|id| !plane.has_worker(id));
        if !missing_required
            && self.bridge.models_generation() == self.models_generation.load(Ordering::Acquire)
        {
            return;
        }
        let _guard = self.sync_lock.lock().await;
        let missing_required = required_model.is_some_and(|id| !plane.has_worker(id));
        let generation_before = self.bridge.models_generation();
        if !missing_required
            && generation_before == self.models_generation.load(Ordering::Acquire)
        {
            return;
        }
        let bridge = self.bridge.clone();
        let Ok(Some(loaded)) =
            tokio::task::spawn_blocking(move || bridge.list_loaded_models()).await
        else {
            self.models_generation.store(u64::MAX, Ordering::Release);
            return;
        };
        let all_ok = plane.sync(self, &loaded).await;
        let ids: Vec<String> = loaded.iter().map(|m| m.id.clone()).collect();
        self.grammar.retain(&ids);
        if let Ok(mut g) = self.loaded_models.lock() {
            *g = loaded;
        }
        let generation_after = self.bridge.models_generation();
        let required_still_missing = required_model.is_some_and(|id| !plane.has_worker(id));
        if all_ok
            && !required_still_missing
            && generation_after == generation_before
            && generation_after != 0
        {
            self.models_generation.store(generation_after, Ordering::Release);
        } else {
            self.models_generation.store(u64::MAX, Ordering::Release);
        }
    }

    pub fn model_has_reasoning_parser(&self, resolved_id: &str) -> bool {
        self.loaded_models
            .lock()
            .ok()
            .and_then(|models| {
                models.iter().find(|m| m.id == resolved_id).map(|m| {
                    m.reasoning_parser
                        .as_deref()
                        .is_some_and(|s| !s.trim().is_empty())
                        || m.think_in_prefill
                })
            })
            .unwrap_or(false)
    }

    pub fn model_max_context(&self, resolved_id: &str) -> usize {
        self.loaded_models
            .lock()
            .ok()
            .and_then(|models| {
                models
                    .iter()
                    .find(|m| m.id == resolved_id)
                    .map(|m| m.max_context)
            })
            .unwrap_or(0)
    }

    /// Returns true when `requested` is a recognized alias, case-variant, Claude
    /// tier slot, or `<provider>/<model>` prefix of `resolved_id` (echo `requested`),
    /// vs an unknown missing model redirected by `model_fallback_file` (echo `resolved_id`).
    pub fn is_echoable_alias(&self, requested: &str, resolved_id: &str) -> bool {
        if requested.is_empty() || requested == resolved_id {
            return false;
        }
        let check_stem = |s: &str| -> bool {
            let lower = s.to_ascii_lowercase();
            if s.eq_ignore_ascii_case(resolved_id)
                || lower.starts_with("claude-")
                || matches!(lower.as_str(), "opus" | "sonnet" | "haiku" | "default")
            {
                return true;
            }
            self.loaded_models
                .lock()
                .ok()
                .and_then(|models| {
                    models
                        .iter()
                        .find(|m| m.id == resolved_id)
                        .map(|m| m.aliases.iter().any(|a| a.eq_ignore_ascii_case(s)))
                })
                .unwrap_or(false)
        };
        check_stem(requested)
            || requested
                .split_once('/')
                .is_some_and(|(_, tail)| !tail.is_empty() && check_stem(tail))
    }

    pub fn primary_or_first_model_id(&self) -> Option<String> {
        let cfg_primary = self.bridge.server_config().primary_model_id;
        if !cfg_primary.is_empty() {
            return Some(cfg_primary);
        }
        self.loaded_models.lock().ok().and_then(|models| {
            models
                .iter()
                .find(|m| !m.model_type.eq_ignore_ascii_case("markitdown"))
                .or_else(|| models.first())
                .map(|m| m.id.clone())
        })
    }

    fn cancel_all_streams(&self) {
        if let Ok(m) = self.active_streams.lock() {
            for h in m.values() {
                h.cancel();
            }
        }
    }
}

pub struct MivGatewayServer {
    rt: Mutex<Option<Runtime>>,
    state: Arc<GatewayAppState>,
    listener: Mutex<Option<StdTcpListener>>,
    app: Mutex<Option<Router>>,
    port: AtomicI32,
    stopped: AtomicBool,
    shutdown: Arc<Notify>,
    last_error: Mutex<CString>,
}

impl Drop for MivGatewayServer {
    fn drop(&mut self) {
        self.stop();
        if let Ok(mut g) = self.rt.lock() {
            if let Some(rt) = g.take() {
                rt.shutdown_background();
            }
        }
    }
}

impl MivGatewayServer {
    /// # Safety
    /// `ctx` must outlive the server.
    pub unsafe fn new(ctx: *mut MivGatewayContext) -> Self {
        let bridge = Arc::new(unsafe { Bridge::from_raw(ctx) });
        let cfg = bridge.server_config();
        let state = Arc::new(GatewayAppState {
            bridge,
            cors: cfg.cors,
            max_audio_upload_mb: cfg.max_audio_upload_mb,
            aux_client: build_aux_http_client(),
            grammar: GrammarEnvCache::default(),
            loaded_models: Mutex::new(Vec::new()),
            active_streams: Mutex::new(HashMap::new()),
            active_responses: Mutex::new(HashMap::new()),
            cancelled_responses: Mutex::new(BoundedTtlMap::new(2048, Duration::from_secs(3600))),
            deleted_responses: Mutex::new(BoundedTtlMap::new(4096, Duration::from_secs(3600))),
            response_sessions: Mutex::new(BoundedTtlMap::new(4096, Duration::from_secs(3600))),
            response_models: Mutex::new(BoundedTtlMap::new(4096, Duration::from_secs(3600))),
            responses_store_count: Arc::new(AtomicU64::new(0)),
            plane: OnceLock::new(),
            models_generation: AtomicU64::new(u64::MAX),
            sync_lock: tokio::sync::Mutex::new(()),
        });
        let (rt, init_err) = match build_runtime() {
            Ok(rt) => (Some(rt), CString::default()),
            Err(e) => (None, CString::new(e.replace('\0', " ")).unwrap_or_default()),
        };
        Self {
            rt: Mutex::new(rt),
            state,
            listener: Mutex::new(None),
            app: Mutex::new(None),
            port: AtomicI32::new(0),
            stopped: AtomicBool::new(false),
            shutdown: Arc::new(Notify::new()),
            last_error: Mutex::new(init_err),
        }
    }

    pub fn set_error(&self, msg: impl Into<String>) {
        if let (Ok(c), Ok(mut g)) = (CString::new(msg.into().replace('\0', " ")), self.last_error.lock()) {
            *g = c;
        }
    }

    pub fn last_error_ptr(&self) -> *const std::ffi::c_char {
        self.last_error.lock().map_or(c"".as_ptr(), |g| g.as_ptr())
    }

    pub fn port(&self) -> i32 {
        self.port.load(Ordering::Acquire)
    }

    fn with_rt<R>(&self, f: impl FnOnce(&Runtime) -> Result<R, String>) -> Result<R, String> {
        let guard = self.rt.lock().map_err(|_| "runtime lock poisoned".to_string())?;
        let rt = guard.as_ref().ok_or_else(|| "Tokio runtime unavailable".to_string())?;
        f(rt)
    }

    pub fn bind(&self, host: &str, port: u16) -> Result<u16, String> {
        let l = StdTcpListener::bind((host, port)).map_err(|e| {
            if port == 0 {
                format!("failed to bind to ephemeral port on {host}: {e}")
            } else {
                format!("failed to bind HTTP server to {host}:{port}: {e}")
            }
        })?;
        l.set_nonblocking(true).map_err(|e| e.to_string())?;
        let bound = l.local_addr().map_err(|e| e.to_string())?.port();
        self.port.store(i32::from(bound), Ordering::Release);
        self.state.bridge.set_bound_port(bound);
        if tokio::runtime::Handle::try_current().is_err() && self.state.plane.get().is_none() {
            let state = self.state.clone();
            let built = self.with_rt(|rt| {
                rt.block_on(async move {
                    let (plane, smg_app) = SmgPlane::build(&state).await?;
                    let _ = state.plane.set(plane);
                    state.sync_models().await;
                    Ok::<Router, String>(build_router(state, smg_app))
                })
            })?;
            if let Ok(mut g) = self.app.lock() {
                *g = Some(built);
            }
        }
        if let Ok(mut g) = self.listener.lock() {
            *g = Some(l);
        }
        Ok(bound)
    }

    pub fn stop(&self) {
        self.stopped.store(true, Ordering::Release);
        self.shutdown.notify_waiters();
    }

    pub fn listen_after_bind(&self) -> Result<(), String> {
        let l = self
            .listener
            .lock()
            .map_err(|_| "listener lock poisoned".to_string())?
            .take()
            .ok_or_else(|| "listen_after_bind() called before bind()".to_string())?;
        let prebuilt = self.app.lock().ok().and_then(|mut g| g.take());
        let state = self.state.clone();
        let shutdown = self.shutdown.clone();
        let already_stopped = self.stopped.load(Ordering::Acquire);
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        self.with_rt(|rt| {
            rt.spawn(async move {
                let res = Self::serve_task(state, shutdown, already_stopped, l, prebuilt).await;
                let _ = done_tx.send(res);
            });
            done_rx.blocking_recv().map_err(|_| "gateway accept task cancelled".to_string())?
        })
    }

    async fn serve_task(
        state: Arc<GatewayAppState>,
        shutdown: Arc<Notify>,
        already_stopped: bool,
        l: StdTcpListener,
        prebuilt: Option<Router>,
    ) -> Result<(), String> {
        let stop = shutdown.notified();
        tokio::pin!(stop);
        stop.as_mut().enable();
        if already_stopped {
            if let Some(plane) = state.plane.get() {
                plane.shutdown().await;
            }
            return Ok(());
        }
        let listener = TcpListener::from_std(l).map_err(|e| e.to_string())?;

        let app = if let Some(built) = prebuilt {
            built
        } else {
            let (plane, smg_app) = SmgPlane::build(&state).await?;
            let _ = state.plane.set(plane);
            state.sync_models().await;
            build_router(state.clone(), smg_app)
        };
        let svc = ServiceBuilder::new()
            .layer(MivPreRoutingLayer { state: state.clone() })
            .service(app);

        let graceful = GracefulShutdown::new();
        let mut conns = JoinSet::new();
        loop {
            tokio::select! {
                biased;
                _ = &mut stop => break,
                accepted = listener.accept() => {
                    let Ok((tcp, peer)) = accepted else {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                        continue;
                    };
                    let _ = tcp.set_nodelay(true);
                    let svc = svc.clone();
                    let hyper_svc = hyper::service::service_fn(move |mut req: http::Request<Incoming>| {
                        req.extensions_mut().insert(PeerAddr(peer));
                        svc.clone().oneshot(req.map(Body::new))
                    });
                    let conn = ConnBuilder::new(TokioExecutor::new())
                        .serve_connection_with_upgrades(TokioIo::new(tcp), hyper_svc)
                        .into_owned();
                    let watched = graceful.watch(conn);
                    conns.spawn(async move { let _ = watched.await; });
                    while conns.try_join_next().is_some() {}
                }
            }
        }
        drop(listener);
        state.cancel_all_streams();
        let grace_ms = std::env::var("MIV_SHUTDOWN_GRACE_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(3000)
            .clamp(50, 30_000);
        let _ = tokio::time::timeout(Duration::from_millis(grace_ms), graceful.shutdown()).await;
        conns.abort_all();
        while conns.join_next().await.is_some() {}
        if let Some(plane) = state.plane.get() {
            plane.shutdown().await;
        }
        Ok(())
    }
}

/// MIV routes take precedence; everything else falls through to smg.
fn build_router(state: Arc<GatewayAppState>, smg_app: Router) -> Router {
    let smg_app = smg_app.layer(axum::middleware::from_fn_with_state(state.clone(), inference_ctx_layer));
    Router::new()
        // MIV control plane, telemetry and dashboard (C++ MivControlPlane).
        .route("/", any(handle_control))
        .route("/miv", any(handle_control))
        .route("/miv/{*path}", any(handle_control))
        .route("/health", any(handle_control))
        .route("/metrics", any(handle_control))
        .route("/v1/models", any(handle_control))
        .route("/v1/models/status", get(control_routes::forward))
        .route("/v1/models/{*id}", any(handle_control))
        .route("/v1/server-info", any(handle_control))
        .route("/v1/usage/requests", get(control_routes::forward))
        .route("/v1/cache/clear", any(handle_control))
        .route("/v1/cache/reap", any(handle_control))
        .route("/v1/requests/{id}/cancel", any(handle_control))
        .route("/v1/storage/volumes", any(handle_control))
        .route("/v1/config/toml", any(handle_control))
        .route("/v1/config/validate-toml", any(handle_control))
        .route("/v1/integrations/snippet", any(handle_control))
        .route("/internal/aux/register", any(handle_control))
        .route("/internal/mcp/reload", any(handle_control))
        // Token counting, compaction & in-flight /v1/responses lifecycle.
        .route("/v1/messages/count_tokens", post(handle_count_tokens))
        .route("/v1/responses/input_tokens", post(handle_count_tokens))
        .route("/v1/responses/compact", post(crate::compaction::handle_compact_response))
        .route("/v1/responses/{id}", get(handle_get_response).delete(handle_delete_response))
        .route("/v1/responses/{id}/cancel", post(handle_cancel_response))
        // Streaming auxiliary sidecar proxy.
        .route("/v1/audio/transcriptions", post(handle_aux_audio_upload))
        .route("/v1/audio/translations", post(handle_aux_audio_upload))
        .route("/v1/audio/process", post(handle_aux_audio_upload))
        .route("/v1/audio/{*rest}", get(handle_aux_passthrough).post(handle_aux_passthrough))
        .route("/v1/embeddings", post(handle_aux_passthrough))
        .route("/v1/rerank", post(handle_aux_passthrough))
        .route("/rerank", post(handle_aux_passthrough))
        .route("/v1/web/{*rest}", get(handle_aux_passthrough).post(handle_aux_passthrough))
        .route("/v1/mcp/{*rest}", get(handle_aux_passthrough).post(handle_aux_passthrough))
        .with_state(state)
        .fallback_service(smg_app)
}
