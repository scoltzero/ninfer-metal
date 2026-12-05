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
    control_routes::handle_control,
    ffi::{Bridge, MivGatewayContext, StreamHandle},
    grammar::GrammarEnvCache,
    inference::{handle_count_tokens, inference_ctx_layer},
    middleware::{MivPreRoutingLayer, PeerAddr},
    scheduler::SmgPlane,
};

fn runtime() -> Result<&'static Runtime, String> {
    static RT: OnceLock<Result<Runtime, String>> = OnceLock::new();
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(std::thread::available_parallelism().map_or(4, |n| n.get().clamp(2, 8)))
            .thread_name("miv-gateway")
            .enable_all()
            .build()
            .map_err(|e| format!("failed to start Tokio runtime: {e}"))
    })
    .as_ref()
    .map_err(Clone::clone)
}

pub struct GatewayAppState {
    pub bridge: Arc<Bridge>,
    pub cors: bool,
    pub max_audio_upload_mb: u64,
    pub aux_client: reqwest::Client,
    pub grammar: GrammarEnvCache,
    /// smg request id -> live engine stream (for `Abort` RPCs and shutdown).
    pub active_streams: Mutex<HashMap<String, Arc<StreamHandle>>>,
    plane: OnceLock<Arc<SmgPlane>>,
    models_generation: AtomicU64,
    sync_lock: tokio::sync::Mutex<()>,
}

impl GatewayAppState {
    /// Mirrors C++ loaded models into smg's worker/tokenizer registries.
    /// Cheap when nothing changed (one FFI fingerprint read).
    pub async fn sync_models(self: &Arc<Self>) {
        let Some(plane) = self.plane.get().cloned() else { return };
        if self.bridge.models_generation() == self.models_generation.load(Ordering::Acquire) {
            return;
        }
        let _guard = self.sync_lock.lock().await;
        let generation = self.bridge.models_generation();
        if generation == self.models_generation.load(Ordering::Acquire) {
            return;
        }
        let bridge = self.bridge.clone();
        let loaded = tokio::task::spawn_blocking(move || bridge.list_loaded_models())
            .await
            .unwrap_or_default();
        plane.sync(self, &loaded).await;
        let ids: Vec<String> = loaded.iter().map(|m| m.id.clone()).collect();
        self.grammar.retain(&ids);
        self.models_generation.store(generation, Ordering::Release);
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
    state: Arc<GatewayAppState>,
    listener: Mutex<Option<StdTcpListener>>,
    port: AtomicI32,
    stopped: AtomicBool,
    shutdown: Notify,
    last_error: Mutex<CString>,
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
            active_streams: Mutex::new(HashMap::new()),
            plane: OnceLock::new(),
            models_generation: AtomicU64::new(u64::MAX),
            sync_lock: tokio::sync::Mutex::new(()),
        });
        Self {
            state,
            listener: Mutex::new(None),
            port: AtomicI32::new(0),
            stopped: AtomicBool::new(false),
            shutdown: Notify::new(),
            last_error: Mutex::new(CString::default()),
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
        runtime()?.block_on(self.serve(l))
    }

    async fn serve(&self, l: StdTcpListener) -> Result<(), String> {
        let stop = self.shutdown.notified();
        tokio::pin!(stop);
        stop.as_mut().enable();
        if self.stopped.load(Ordering::Acquire) {
            return Ok(());
        }
        let listener = TcpListener::from_std(l).map_err(|e| e.to_string())?;

        let (plane, smg_app) = SmgPlane::build().await?;
        let _ = self.state.plane.set(plane);
        self.state.sync_models().await;
        let app = build_router(self.state.clone(), smg_app);
        let svc = ServiceBuilder::new()
            .layer(MivPreRoutingLayer { state: self.state.clone() })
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
        self.state.cancel_all_streams();
        let _ = tokio::time::timeout(Duration::from_secs(1), graceful.shutdown()).await;
        conns.abort_all();
        while conns.join_next().await.is_some() {}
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
        .route("/v1/models/{*id}", any(handle_control))
        .route("/v1/server-info", any(handle_control))
        .route("/v1/cache/clear", any(handle_control))
        .route("/v1/config/toml", any(handle_control))
        .route("/v1/config/validate-toml", any(handle_control))
        .route("/v1/integrations/snippet", any(handle_control))
        .route("/internal/aux/register", any(handle_control))
        .route("/internal/mcp/reload", any(handle_control))
        // Token counting with exact MIV prompt parity (not provided by smg's gRPC router).
        .route("/v1/messages/count_tokens", post(handle_count_tokens))
        .route("/v1/responses/input_tokens", post(handle_count_tokens))
        // Streaming auxiliary sidecar proxy.
        .route("/v1/audio/transcriptions", post(handle_aux_audio_upload))
        .route("/v1/audio/translations", post(handle_aux_audio_upload))
        .route("/v1/audio/process", post(handle_aux_audio_upload))
        .route("/v1/audio/{*rest}", get(handle_aux_passthrough).post(handle_aux_passthrough))
        .route("/v1/embeddings", post(handle_aux_passthrough))
        .route("/v1/web/{*rest}", get(handle_aux_passthrough).post(handle_aux_passthrough))
        .route("/v1/mcp/{*rest}", get(handle_aux_passthrough).post(handle_aux_passthrough))
        .with_state(state)
        .fallback_service(smg_app)
}
