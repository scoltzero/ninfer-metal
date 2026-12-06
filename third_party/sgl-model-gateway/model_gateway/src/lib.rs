pub mod app_context;
pub mod config;
#[cfg(feature = "llguidance")]
pub mod constrained_decoding;
pub mod endpoints;
pub mod health;
pub mod mesh;
pub mod mesh_discovery;
pub mod middleware;
pub mod observability;
pub mod policies;
pub mod rate_limit;
pub mod rl_adapter;
pub mod routers;
pub mod server;
pub mod service_discovery;
pub mod tenant;
pub mod version;
pub mod wasm;
pub mod worker;
pub mod workflow;

// Re-export core workspace crates so embedders (e.g. `miv-gateway`) can import
// protocols, parsers, tokenizer, response storage, gRPC scheduler traits/clients,
// and llguidance constrained-decoding primitives directly through `smg`.
pub use kv_index;
#[cfg(feature = "llguidance")]
pub use llguidance;
pub use llm_tokenizer;
pub use openai_protocol;
pub use reasoning_parser;
pub use smg_auth;
pub use smg_data_connector;
pub use smg_external_router;
pub use smg_grpc_client;
pub use smg_mcp;
pub use tool_parser;
