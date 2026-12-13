//! Data connector module for response storage and conversation storage.
//!
//! Provides storage backends for:
//! - Conversations
//! - Conversation items
//! - Responses
//!
//! Supported backends:
//! - Memory (default)
//! - None (no-op)
//! - Oracle ATP
//! - Postgres
//! - Redis

#[cfg(any(feature = "oracle", feature = "postgres", feature = "redis"))]
mod common;
pub mod config;
pub mod context;
mod core;
mod factory;
mod hooked;
pub mod hooks;
mod memory;
mod noop;
#[cfg(feature = "oracle")]
mod oracle;
#[cfg(feature = "oracle")]
mod oracle_migrations;
#[cfg(feature = "postgres")]
mod postgres;
#[cfg(feature = "postgres")]
mod postgres_migrations;
#[cfg(feature = "redis")]
mod redis;
pub mod schema;
#[cfg(any(feature = "oracle", feature = "postgres"))]
pub(crate) mod versioning;

// Re-export config types
// Re-export core types and traits
pub use core::{
    Conversation, ConversationId, ConversationItem, ConversationItemId, ConversationItemStorage,
    ConversationStorage, ListParams, NewConversation, NewConversationItem, ResponseChain,
    ResponseId, ResponseResult, ResponseStorage, ResponseStorageError, SortOrder, StoredResponse,
};

pub use config::{HistoryBackend, OracleConfig, PostgresConfig, RedisConfig};
// Re-export hook infrastructure
pub use context::{
    current_extra_columns, current_request_context, with_extra_columns, with_request_context,
    RequestContext,
};
// Re-export factory
pub use factory::{create_storage, StorageBundle, StorageFactoryConfig};
pub use hooks::{BeforeHookResult, ExtraColumns, HookError, StorageHook, StorageOperation};
// Re-export memory implementations for testing
pub use memory::{MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage};
// Re-export schema config types
pub use schema::{ColumnDef, SchemaConfig, TableConfig};
