//! Stubbed WebAssembly (WASM) module support (disabled for single-node macOS builds).

pub mod config {
    #[derive(Debug, Clone, Default)]
    pub struct WasmRuntimeConfig;
}

pub mod module_manager {
    use super::config::WasmRuntimeConfig;

    #[derive(Debug, Default)]
    pub struct WasmModuleManager;

    impl WasmModuleManager {
        pub fn new(_config: WasmRuntimeConfig) -> Self {
            Self
        }
    }
}

pub mod route {
    use std::sync::Arc;

    use axum::{
        extract::{Path, State},
        http::StatusCode,
        response::{IntoResponse, Response},
    };

    use crate::server::AppState;

    pub async fn add_wasm_module(State(_state): State<Arc<AppState>>) -> Response {
        (StatusCode::NOT_IMPLEMENTED, "WASM plugins disabled").into_response()
    }

    pub async fn remove_wasm_module(
        State(_state): State<Arc<AppState>>,
        Path(_module_uuid): Path<String>,
    ) -> Response {
        (StatusCode::NOT_IMPLEMENTED, "WASM plugins disabled").into_response()
    }

    pub async fn list_wasm_modules(State(_state): State<Arc<AppState>>) -> Response {
        (StatusCode::NOT_IMPLEMENTED, "WASM plugins disabled").into_response()
    }
}
