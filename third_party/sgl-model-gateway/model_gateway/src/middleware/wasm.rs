//! WASM middleware passthrough (WASM runtime pruned for single-node macOS builds).

use std::sync::Arc;

use axum::{
    body::Body,
    extract::{Request, State},
    middleware::Next,
    response::Response,
};

use crate::server::AppState;

pub async fn wasm_middleware(
    State(_app_state): State<Arc<AppState>>,
    request: Request<Body>,
    next: Next,
) -> Response {
    next.run(request).await
}
