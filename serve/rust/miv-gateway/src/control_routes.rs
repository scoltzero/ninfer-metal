use std::sync::Arc;

use axum::{
    body::{to_bytes, Body},
    extract::State,
    http::{Request, StatusCode},
    response::Response,
};

use crate::{
    error_json::openai_error_response,
    middleware::{reply_to_response, PeerAddr},
    server::GatewayAppState,
};

const MAX_CONTROL_BODY_BYTES: usize = 16 * 1024 * 1024;

/// Delegates MIV control-plane routes (`/health`, `/metrics`, `/v1/models*`,
/// `/v1/server-info`, `/v1/cache/clear`, `/v1/config/*`, `/v1/integrations/snippet`,
/// `/`, `/miv/*`, `/internal/aux/register`, `/internal/mcp/reload`) to C++.
/// Runs on the blocking pool: load/unload/cache-clear can take seconds.
pub async fn handle_control(
    State(state): State<Arc<GatewayAppState>>,
    req: Request<Body>,
) -> Response<Body> {
    let (parts, body) = req.into_parts();
    let Ok(body) = to_bytes(body, MAX_CONTROL_BODY_BYTES).await else {
        return openai_error_response(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Request body too large",
            "invalid_request_error",
            Some("payload_too_large"),
            None,
        );
    };
    let remote = parts
        .extensions
        .get::<PeerAddr>()
        .map(|p| p.0.ip().to_string())
        .unwrap_or_default();
    let path = parts.uri.path().to_string();
    let is_model_mutation = path == "/v1/models/load" ||
        path == "/v1/models/unload" ||
        path == "/v1/models/pin";

    let st = state.clone();
    let reply = tokio::task::spawn_blocking(move || {
        st.bridge.handle_control_route(
            parts.method.as_str(),
            parts.uri.path(),
            parts.uri.query().unwrap_or(""),
            &parts.headers,
            &body,
            &remote,
        )
    })
    .await
    .ok()
    .flatten();

    let Some(reply) = reply else {
        return openai_error_response(
            StatusCode::NOT_FOUND,
            "Endpoint not found",
            "invalid_request_error",
            Some("not_found"),
            None,
        );
    };
    if is_model_mutation {
        state.sync_models().await;
    }
    reply_to_response(reply)
}

pub use handle_control as forward;
