//! Streaming reverse proxy to the auxiliary Python sidecar. Request and
//! response bodies are streamed chunk-by-chunk (no full-body buffering), so
//! large audio uploads never sit in RAM.

use std::{
    io,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, OnceLock,
    },
    time::Duration,
};

use axum::{
    body::Body,
    extract::State,
    http::{header, HeaderValue, Method, Request, StatusCode},
    response::Response,
};
use futures_util::StreamExt;

use crate::{error_json::openai_error_response, server::GatewayAppState};

pub fn build_aux_http_client() -> reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            reqwest::Client::builder()
                .connect_timeout(Duration::from_secs(3))
                .read_timeout(Duration::from_secs(600))
                .no_proxy()
                .build()
                .unwrap_or_default()
        })
        .clone()
}

fn too_large(limit_mb: u64) -> Response<Body> {
    openai_error_response(
        StatusCode::PAYLOAD_TOO_LARGE,
        &format!("Audio upload exceeds maximum allowed size of {limit_mb} MB"),
        "invalid_request_error",
        Some("payload_too_large"),
        None,
    )
}

pub(crate) async fn proxy(state: Arc<GatewayAppState>, req: Request<Body>, audio_limit: bool) -> Response<Body> {
    let limit_mb = state.max_audio_upload_mb;
    let limit_bytes = limit_mb.saturating_mul(1024 * 1024);
    let declared_len = req
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok());
    if audio_limit && declared_len.is_some_and(|n| n > limit_bytes) {
        return too_large(limit_mb);
    }

    // May spawn the managed sidecar on first use (blocking, C++ side).
    let st = state.clone();
    let upstream = tokio::task::spawn_blocking(move || st.bridge.aux_upstream(true))
        .await
        .ok()
        .flatten();
    let Some(aux) = upstream else {
        return openai_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Auxiliary Python service is not connected (configure --aux-service-url or run via MIV.app)",
            "server_error",
            Some("aux_service_unavailable"),
            None,
        );
    };

    let (parts, body) = req.into_parts();
    let url = format!(
        "{}{}",
        aux.base_url.trim_end_matches('/'),
        parts.uri.path_and_query().map_or("/", |pq| pq.as_str())
    );
    let method = reqwest::Method::from_bytes(parts.method.as_str().as_bytes())
        .unwrap_or(reqwest::Method::POST);
    let mut rb = state.aux_client.request(method, &url);
    if !aux.token.is_empty() {
        rb = rb.header("X-MIV-Aux-Token", &aux.token);
    }
    if audio_limit {
        rb = rb.header("X-MIV-Max-Audio-MB", limit_mb.to_string());
    }
    if aux.embedding_batch_size > 0 {
        rb = rb.header("X-MIV-Embedding-Batch-Size", aux.embedding_batch_size.to_string());
    }
    for name in [header::CONTENT_TYPE, header::ACCEPT] {
        if let Some(v) = parts.headers.get(&name) {
            rb = rb.header(name.as_str(), v.as_bytes());
        }
    }

    let exceeded = Arc::new(AtomicBool::new(false));
    if parts.method != Method::GET && parts.method != Method::HEAD {
        if let Some(n) = declared_len {
            rb = rb.header(header::CONTENT_LENGTH.as_str(), n);
        }
        let seen = AtomicU64::new(0);
        let flag = exceeded.clone();
        let stream = body.into_data_stream().map(move |chunk| {
            let chunk = chunk.map_err(io::Error::other)?;
            let total = seen.fetch_add(chunk.len() as u64, Ordering::Relaxed) + chunk.len() as u64;
            if audio_limit && total > limit_bytes {
                flag.store(true, Ordering::Release);
                return Err(io::Error::new(io::ErrorKind::InvalidData, "audio upload too large"));
            }
            Ok(chunk)
        });
        rb = rb.body(reqwest::Body::wrap_stream(stream));
    }

    let upstream_resp = match rb.send().await {
        Ok(r) => r,
        Err(_) if exceeded.load(Ordering::Acquire) => return too_large(limit_mb),
        Err(_) => {
            return openai_error_response(
                StatusCode::BAD_GATEWAY,
                &format!("Failed to reach auxiliary service at {}", aux.base_url),
                "server_error",
                Some("aux_service_error"),
                None,
            )
        }
    };

    let status = StatusCode::from_u16(upstream_resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let content_type = upstream_resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| HeaderValue::from_bytes(v.as_bytes()).ok())
        .unwrap_or_else(|| HeaderValue::from_static("application/json"));
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, content_type)
        .body(Body::from_stream(upstream_resp.bytes_stream()))
        .unwrap_or_else(|_| Response::new(Body::empty()))
}

/// `/v1/audio/{transcriptions,translations,process}`: enforces `max_audio_upload_mb`.
pub async fn handle_aux_audio_upload(State(state): State<Arc<GatewayAppState>>, req: Request<Body>) -> Response<Body> {
    proxy(state, req, true).await
}

/// `/v1/audio/{speech,voices}`, `/v1/embeddings`, `/v1/web/*`, `/v1/mcp/*`.
pub async fn handle_aux_passthrough(State(state): State<Arc<GatewayAppState>>, req: Request<Body>) -> Response<Body> {
    proxy(state, req, false).await
}
