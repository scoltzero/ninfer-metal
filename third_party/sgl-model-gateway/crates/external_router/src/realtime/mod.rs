//! Realtime API transport, shared across routers (OpenAI, HTTP).
//!
//! Supports three transport mechanisms:
//! - **WebSocket** (server-to-server): Bidirectional WS proxy with transparent MCP interception
//! - **WebRTC** (browser-to-server): Dual peer-connection relay; SMG terminates both sides
//! - **REST**: Ephemeral token generation (`client_secrets`, `sessions`, `transcription_sessions`)

pub mod proxy;
pub mod registry;
pub mod rest;
#[cfg(feature = "realtime-webrtc")]
pub mod webrtc;
#[cfg(not(feature = "realtime-webrtc"))]
pub mod webrtc {
    use std::sync::Arc;

    use axum::{
        body::Bytes,
        http::{request::Parts, HeaderMap, HeaderValue, StatusCode},
        response::{IntoResponse, Response},
    };

    use super::{RealtimeLabels, RealtimeRegistry};
    use crate::worker::ExternalWorker;

    pub struct WebRtcParsedRequest {
        pub model: String,
        pub sdp: String,
        pub session_config: Option<serde_json::Value>,
    }

    pub async fn parse_webrtc_request(
        _parts: &Parts,
        _body: &Bytes,
        _query_model: &str,
    ) -> Result<WebRtcParsedRequest, Response> {
        Err((
            StatusCode::NOT_IMPLEMENTED,
            "Realtime WebRTC disabled (compile smg-external-router with feature `realtime-webrtc`)",
        )
            .into_response())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "matches enabled feature signature"
    )]
    pub async fn handle_realtime_webrtc(
        _labels: RealtimeLabels,
        _headers: HeaderMap,
        _parsed: WebRtcParsedRequest,
        _worker: Result<Arc<dyn ExternalWorker>, Response>,
        _auth_header: Option<HeaderValue>,
        _bind_addr: std::net::IpAddr,
        _stun_server: Option<String>,
        _realtime_registry: Arc<RealtimeRegistry>,
    ) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Realtime WebRTC disabled (compile smg-external-router with feature `realtime-webrtc`)",
        )
            .into_response()
    }
}
#[cfg(feature = "realtime-webrtc")]
pub mod webrtc_bridge;
pub mod ws;

pub use registry::RealtimeRegistry;

use crate::metrics::metrics_labels;

/// Metrics labels identifying which router drives a realtime relay.
///
/// The shared transport helpers are provider-agnostic; each router passes
/// its own labels so metrics attribute realtime traffic correctly — the
/// HTTP router's local workers are `regular`, not `external`.
#[derive(Clone, Copy)]
pub struct RealtimeLabels {
    /// Router label (e.g. `openai`, `http`).
    pub router: &'static str,
    /// Backend label (e.g. `external`, `regular`).
    pub backend: &'static str,
}

impl RealtimeLabels {
    /// Labels for the OpenAI router relaying to an external provider.
    pub const OPENAI: Self = Self {
        router: metrics_labels::ROUTER_OPENAI,
        backend: metrics_labels::BACKEND_EXTERNAL,
    };

    /// Labels for the HTTP router relaying to a local self-hosted worker.
    pub const HTTP: Self = Self {
        router: metrics_labels::ROUTER_HTTP,
        backend: metrics_labels::BACKEND_REGULAR,
    };
}
