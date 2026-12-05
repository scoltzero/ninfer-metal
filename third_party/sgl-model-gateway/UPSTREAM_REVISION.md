# Upstream Revision

- **Project**: Shepherd Model Gateway (`smg`, formerly `sgl-model-gateway` in `sgl-project/sglang`)
- **Upstream Repository**: `https://github.com/lightseekorg/smg.git` (spun out from `https://github.com/sgl-project/sglang.git`)
- **Tag**: `v1.12.0`
- **Commit SHA**: `dcc5cb0b8f2a64694938c10f02c6caaa0c40d5ef`
- **Commit Date**: `2026-10-08T10:31:52-07:00`
- **License**: Apache License, Version 2.0 (see [`LICENSE`](./LICENSE))

## License Notice

Copyright The SGLang / Shepherd Model Gateway Authors.
Licensed under the Apache License, Version 2.0 (the "License"); you may not use
these files except in compliance with the License. You may obtain a copy of the
License at <http://www.apache.org/licenses/LICENSE-2.0> or in [`LICENSE`](./LICENSE).

## Local Vendoring Adjustments (Single-Node macOS / MIV Embedding)

1. Pruned non-Rust bindings (`bindings/python`, `bindings/golang`, `clients/`,
   `crates/grpc_client/{go,python}`), test/benchmark harnesses, and unused crates
   (`crates/wasm`, `crates/symphony`, `crates/radix_tree`, `crates/mock_worker`,
   `crates/engine_servicer`, `crates/engine_zmq_adapter`).
2. Gated datacenter / native-C dependencies behind optional Cargo features
   (disabled by default):
   - `data-connector`: `oracle`, `postgres`, `redis` (default: `MemoryResponseStorage` + `NoOp`)
   - `smg`: `kubernetes` (`kube`/`k8s-openapi`), `wasm` (`wasmtime`/`smg-wasm`),
     `jemalloc` (`tikv-jemallocator`), `providers` (`smg-external-router` cloud providers)
   - `smg-external-router`: `realtime-webrtc` (`str0m` / OpenSSL)
3. Added `protoc-bin-vendored` fallback in `crates/grpc_client/build.rs` and
   `crates/mesh/build.rs` so builds do not require a system `protoc` binary.
4. Added in-process `from_channel` / `from_channel_with_trace_injector`
   constructors on `smg_grpc_client::SglangSchedulerClient` (and siblings) so
   `serve/rust/miv-gateway` can attach an in-memory `tokio::io::duplex` Tonic
   channel without TCP loopback.
5. Added default-on `llguidance` constrained-decoding helpers
   (`smg::constrained_decoding`) and top-level crate re-exports in
   `model_gateway/src/lib.rs` for in-process embedding.
