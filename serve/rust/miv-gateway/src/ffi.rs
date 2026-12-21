//! Raw `extern "C"` bindings to `serve/src/serve/c_bridge.h` plus thin safe wrappers.


use std::{
    ffi::{c_char, c_void},
    ptr, slice,
};

use bytes::Bytes;
use serde::Deserialize;

// ---------------------------------------------------------------------------
// Raw C ABI (mirrors c_bridge.h exactly)
// ---------------------------------------------------------------------------

#[repr(C)]
pub struct MivGatewayContext {
    _private: [u8; 0],
}

#[repr(C)]
pub struct MivStreamHandle {
    _private: [u8; 0],
}

pub const MIV_BRIDGE_OK: i32 = 0;
pub const MIV_BRIDGE_ERR_MODEL_YIELDED: i32 = 5;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResolveModelOutcome {
    Loaded(String),
    Yielded(String),
}

#[repr(C)]
pub struct MivHeaderPair {
    pub name: *const c_char,
    pub name_len: usize,
    pub value: *const c_char,
    pub value_len: usize,
}

#[repr(C)]
pub struct MivOwnedHeaderPair {
    pub name: *mut c_char,
    pub name_len: usize,
    pub value: *mut c_char,
    pub value_len: usize,
}

#[repr(C)]
pub struct MivAuthResult {
    pub allowed: bool,
    pub status: i32,
    pub content_type: *mut c_char,
    pub content_type_len: usize,
    pub body: *mut c_char,
    pub body_len: usize,
}

#[repr(C)]
pub struct MivControlHttpResponse {
    pub handled: bool,
    pub status: i32,
    pub content_type: *mut c_char,
    pub content_type_len: usize,
    pub body: *mut c_char,
    pub body_len: usize,
    pub headers: *mut MivOwnedHeaderPair,
    pub headers_count: usize,
}

#[repr(C)]
pub struct MivAuxUpstreamResult {
    pub available: bool,
    pub base_url: *mut c_char,
    pub base_url_len: usize,
    pub host: *mut c_char,
    pub host_len: usize,
    pub port: i32,
    pub token: *mut c_char,
    pub token_len: usize,
    pub max_audio_upload_mb: u64,
    pub embedding_batch_size: u32,
    pub mcp_expose_tools: bool,
    pub markitdown_enabled: bool,
    pub markitdown_expose_model: bool,
}

#[repr(C)]
pub struct MivStructuredErrorOut {
    pub http_status: i32,
    pub error_type: *mut c_char,
    pub error_type_len: usize,
    pub error_code: *mut c_char,
    pub error_code_len: usize,
    pub error_param: *mut c_char,
    pub error_param_len: usize,
    pub message: *mut c_char,
    pub message_len: usize,
    pub retry_after_1s: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MivCheckpointTarget {
    pub token_offset: u32,
    pub kind: u8,
    pub pin: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MivGrammarCallbacks {
    pub ctx: *mut c_void,
    pub mask_words: Option<unsafe extern "C" fn(ctx: *const c_void) -> usize>,
    pub is_active: Option<unsafe extern "C" fn(ctx: *const c_void) -> bool>,
    pub is_terminated: Option<unsafe extern "C" fn(ctx: *const c_void) -> bool>,
    pub fill_lookahead_bitmasks: Option<
        unsafe extern "C" fn(
            ctx: *mut c_void,
            draft_tokens: *const i32,
            draft_tokens_len: usize,
            out_words: *mut u32,
            out_words_len: usize,
            out_active_rows_bitmask: *mut u32,
        ),
    >,
    pub accept_committed: Option<
        unsafe extern "C" fn(ctx: *mut c_void, committed: *const i32, committed_len: usize),
    >,
    pub destroy: Option<unsafe extern "C" fn(ctx: *mut c_void)>,
    pub compute_forced_tokens: Option<
        unsafe extern "C" fn(ctx: *mut c_void, out_tokens: *mut u32, max_tokens: usize) -> usize,
    >,
}

unsafe impl Send for MivGrammarCallbacks {}

#[repr(C)]
pub struct MivPreparedSubmitOut {
    pub request_id: u64,
    pub resolved_model_id: *mut c_char,
    pub resolved_model_id_len: usize,
    pub prompt_tokens: *mut i32,
    pub prompt_tokens_len: usize,
    pub checkpoints: *mut MivCheckpointTarget,
    pub checkpoints_len: usize,
    pub pregen_history_token_offset: u32,
    pub max_new_tokens: i32,
    pub clamped_max_tokens: i32,
    pub clamped_top_k: i32,
    pub media_stripped_count: u32,
    pub effective_temperature: f32,
    pub effective_top_p: f32,
    pub effective_min_p: f32,
    pub effective_top_k: i32,
    pub effective_seed: u64,
    pub explicit_seed: bool,
    pub prompt_opens_think: bool,
    pub effective_thinking_budget: i32,
    pub intent_kind: u8,
    pub priority: u8,
    pub session_id: *mut c_char,
    pub session_id_len: usize,
    pub session_id_hash: u64,
    pub supersede_key: *mut c_char,
    pub supersede_key_len: usize,
}

#[repr(C)]
pub struct MivChatRequestParams {
    pub model_id: *const c_char,
    pub model_id_len: usize,
    pub request_path: *const c_char,
    pub request_path_len: usize,
    pub raw_body_json: *const c_char,
    pub raw_body_json_len: usize,
    pub messages_json: *const c_char,
    pub messages_json_len: usize,
    pub tools_json: *const c_char,
    pub tools_json_len: usize,
    pub template_kwargs_json: *const c_char,
    pub template_kwargs_json_len: usize,
    pub extra_instructions: *const c_char,
    pub extra_instructions_len: usize,
    pub headers: *const MivHeaderPair,
    pub headers_count: usize,
    pub cache_control_msg_indices: *const u32,
    pub cache_control_msg_indices_len: usize,
    pub tools_pinned: bool,
    pub system_pinned: bool,
    pub is_anthropic: bool,
    pub merge_mcp_tools: bool,
    pub has_structured_constraint: bool,
    pub best_effort_json: bool,
    pub schema_hint: *const c_char,
    pub schema_hint_len: usize,
    pub default_max_tokens: i32,
    pub is_cancelled: Option<unsafe extern "C" fn(*const c_void) -> bool>,
    pub cancel_ctx: *const c_void,
    pub return_logprobs: bool,
    pub top_logprobs: i32,
}

#[repr(C)]
pub struct MivTokenSubmitParams {
    pub model_id: *const c_char,
    pub model_id_len: usize,
    pub request_path: *const c_char,
    pub request_path_len: usize,
    pub prompt_tokens: *const i32,
    pub prompt_tokens_len: usize,
    pub max_new_tokens: i32,
    pub default_max_tokens: i32,
    pub caller_explicit_max_tokens: bool,
    pub temperature_omitted: bool,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: i32,
    pub caller_explicit_top_k: bool,
    pub seed: u64,
    pub explicit_seed: bool,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_context_size: i32,
    pub stop_tokens_flat: *const i32,
    pub stop_seq_offsets: *const usize,
    pub stop_seqs_count: usize,
    pub prompt_lookup_mode: i8,
    pub caller_explicit_thinking: bool,
    pub suppress_thinking: bool,
    pub explicit_thinking_budget: i32,
    pub reasoning_effort: *const c_char,
    pub reasoning_effort_len: usize,
    pub has_tools_or_structured: bool,
    pub best_effort_json: bool,
    pub stream: bool,
    pub checkpoints: *const MivCheckpointTarget,
    pub checkpoints_len: usize,
    pub auto_infer_checkpoints: bool,
    pub pin_prefix: bool,
    pub tools_pinned: bool,
    pub system_pinned: bool,
    pub explicit_session_id: *const c_char,
    pub explicit_session_id_len: usize,
    pub explicit_session_id_hash: u64,
    pub explicit_supersede_key: *const c_char,
    pub explicit_supersede_key_len: usize,
    pub headers: *const MivHeaderPair,
    pub headers_count: usize,
    pub raw_body_json: *const c_char,
    pub raw_body_json_len: usize,
    pub return_logprobs: bool,
    pub top_logprobs: i32,
}

pub const MIV_EVENT_STARTED: u8 = 0;
pub const MIV_EVENT_TOKENS: u8 = 1;
pub const MIV_EVENT_FINISHED: u8 = 2;
pub const MIV_EVENT_ABORTED: u8 = 3;
pub const MIV_EVENT_FAILED: u8 = 4;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MivRequestStatsOut {
    pub prefix_restored_tokens: u64,
    pub prefix_created_tokens: u64,
    pub slot_id: i32,
    pub matched_checkpoint_kind: u8,
    pub prefill_tps: f64,
    pub prefill_computed_tokens: u64,
    pub spec_rounds: u64,
    pub ar_steps: u64,
    pub draft_proposed: u64,
    pub draft_accepted: u64,
    pub draft_committed: u64,
    pub async_commits: u64,
    pub packed_verify_rounds: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MivTokenLogprobEntryView {
    pub token_id: i32,
    pub logprob: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MivTokenLogprobStepView {
    pub token_id: i32,
    pub logprob: f32,
    pub top_offset: u32,
    pub top_len: u32,
}

#[repr(C)]
pub struct MivStreamEventView {
    pub request_id: u64,
    pub kind: u8,
    pub tokens: *const i32,
    pub tokens_len: usize,
    pub decoded_bytes: *const c_char,
    pub decoded_bytes_len: usize,
    pub finish_reason: *const c_char,
    pub finish_reason_len: usize,
    pub error: *const c_char,
    pub error_len: usize,
    pub has_stats: bool,
    pub stats: MivRequestStatsOut,
    pub logprob_steps: *const MivTokenLogprobStepView,
    pub logprob_steps_len: usize,
    pub top_logprobs_flat: *const MivTokenLogprobEntryView,
    pub top_logprobs_flat_len: usize,
}

extern "C" {
    fn miv_bridge_set_bound_port(ctx: *mut MivGatewayContext, port: i32);
    fn miv_bridge_get_server_config_json(
        ctx: *const MivGatewayContext,
        out_json: *mut *mut c_char,
        out_len: *mut usize,
    ) -> i32;
    fn miv_bridge_log_http_access(
        ctx: *const MivGatewayContext,
        path: *const c_char,
        path_len: usize,
        status: i32,
    );
    fn miv_bridge_record_client_disconnect(
        ctx: *mut MivGatewayContext,
        route: *const c_char,
        route_len: usize,
        is_stream: bool,
        phase: *const c_char,
        phase_len: usize,
    );
    fn miv_bridge_set_responses_store_count(ctx: *mut MivGatewayContext, count: u64);

    fn miv_bridge_check_auth(
        ctx: *const MivGatewayContext,
        method: *const c_char,
        method_len: usize,
        path: *const c_char,
        path_len: usize,
        headers: *const MivHeaderPair,
        headers_count: usize,
        remote_addr: *const c_char,
        remote_addr_len: usize,
        out_result: *mut MivAuthResult,
    ) -> i32;
    fn miv_auth_result_free(res: *mut MivAuthResult);

    fn miv_bridge_handle_control_route(
        ctx: *mut MivGatewayContext,
        method: *const c_char,
        method_len: usize,
        path: *const c_char,
        path_len: usize,
        query: *const c_char,
        query_len: usize,
        headers: *const MivHeaderPair,
        headers_count: usize,
        body: *const u8,
        body_len: usize,
        remote_addr: *const c_char,
        remote_addr_len: usize,
        out_response: *mut MivControlHttpResponse,
    ) -> i32;
    fn miv_control_http_response_free(resp: *mut MivControlHttpResponse);

    fn miv_bridge_get_aux_upstream(
        ctx: *mut MivGatewayContext,
        spawn_on_demand: bool,
        out_upstream: *mut MivAuxUpstreamResult,
    ) -> i32;
    fn miv_aux_upstream_result_free(res: *mut MivAuxUpstreamResult);

    fn miv_bridge_get_merged_mcp_tools_json(
        ctx: *const MivGatewayContext,
        existing_tools_json: *const c_char,
        existing_tools_json_len: usize,
        out_json: *mut *mut c_char,
        out_len: *mut usize,
    ) -> i32;
    fn miv_bridge_is_anthropic_web_search_request(
        raw_body_json: *const c_char,
        raw_body_json_len: usize,
    ) -> bool;

    fn miv_bridge_resolve_model(
        ctx: *const MivGatewayContext,
        requested_model: *const c_char,
        requested_model_len: usize,
        request_path: *const c_char,
        request_path_len: usize,
        headers: *const MivHeaderPair,
        headers_count: usize,
        out_resolved_id: *mut *mut c_char,
        out_resolved_id_len: *mut usize,
        out_priority: *mut u8,
        out_error: *mut MivStructuredErrorOut,
    ) -> i32;
    fn miv_bridge_wake_yielded_model(
        ctx: *mut MivGatewayContext,
        model_id: *const c_char,
        model_id_len: usize,
        out_error: *mut MivStructuredErrorOut,
    ) -> i32;
    fn miv_bridge_models_generation(ctx: *const MivGatewayContext) -> u64;
    fn miv_bridge_list_loaded_models_metadata_json(
        ctx: *mut MivGatewayContext,
        out_json: *mut *mut c_char,
        out_len: *mut usize,
    ) -> i32;
    fn miv_bridge_export_model_vocab_json(
        ctx: *const MivGatewayContext,
        model_id: *const c_char,
        model_id_len: usize,
        out_json: *mut *mut c_char,
        out_len: *mut usize,
    ) -> i32;
    fn miv_bridge_render_chat_template(
        ctx: *const MivGatewayContext,
        model_id: *const c_char,
        model_id_len: usize,
        messages_json: *const c_char,
        messages_len: usize,
        tools_json: *const c_char,
        tools_len: usize,
        extra_kwargs_json: *const c_char,
        extra_kwargs_len: usize,
        add_generation_prompt: bool,
        out_prompt: *mut *mut c_char,
        out_len: *mut usize,
        out_error: *mut MivStructuredErrorOut,
    ) -> i32;
    fn miv_bridge_encode_text(
        ctx: *const MivGatewayContext,
        model_id: *const c_char,
        model_id_len: usize,
        text: *const c_char,
        text_len: usize,
        parse_added_tokens: bool,
        out_tokens: *mut *mut i32,
        out_tokens_len: *mut usize,
    ) -> i32;

    fn miv_bridge_prepare_chat_only(
        ctx: *mut MivGatewayContext,
        params: *const MivChatRequestParams,
        out_prepared: *mut MivPreparedSubmitOut,
        out_error: *mut MivStructuredErrorOut,
    ) -> i32;
    fn miv_bridge_submit_chat(
        ctx: *mut MivGatewayContext,
        params: *const MivChatRequestParams,
        grammar: *const MivGrammarCallbacks,
        out_prepared: *mut MivPreparedSubmitOut,
        out_stream: *mut *mut MivStreamHandle,
        out_error: *mut MivStructuredErrorOut,
    ) -> i32;
    fn miv_bridge_submit_tokens(
        ctx: *mut MivGatewayContext,
        params: *const MivTokenSubmitParams,
        grammar: *const MivGrammarCallbacks,
        out_prepared: *mut MivPreparedSubmitOut,
        out_stream: *mut *mut MivStreamHandle,
        out_error: *mut MivStructuredErrorOut,
    ) -> i32;
    fn miv_bridge_record_assistant_turn(
        ctx: *mut MivGatewayContext,
        model_id: *const c_char,
        model_id_len: usize,
        prompt_tokens: *const i32,
        prompt_tokens_len: usize,
        pregen_checkpoint_offset: u32,
        emitted_tokens: *const i32,
        emitted_tokens_len: usize,
        reasoning_text: *const c_char,
        reasoning_text_len: usize,
        content_text: *const c_char,
        content_text_len: usize,
        tool_calls_json: *const c_char,
        tool_calls_json_len: usize,
    ) -> i32;

    fn miv_stream_start_push(
        stream: *mut MivStreamHandle,
        user_ctx: *mut c_void,
        on_event: unsafe extern "C" fn(*mut c_void, *const MivStreamEventView) -> bool,
        on_done: Option<unsafe extern "C" fn(*mut c_void)>,
    ) -> i32;
    #[cfg_attr(test, allow(dead_code))]
    pub fn miv_stream_cancel(stream: *mut MivStreamHandle);
    pub fn miv_stream_destroy(stream: *mut MivStreamHandle);

    fn miv_bridge_free_string(ptr: *mut c_char);
    fn miv_bridge_free_i32_array(ptr: *mut i32);
    fn miv_prepared_submit_out_free(out: *mut MivPreparedSubmitOut);
    fn miv_structured_error_out_free(err: *mut MivStructuredErrorOut);
}

/// Zero-initialized C out-structs (all fields are plain pointers/ints/bools).
macro_rules! zeroed_default {
    ($($t:ty),*) => {$(
        impl Default for $t {
            fn default() -> Self {
                // SAFETY: repr(C) POD struct; all-zero is a valid "empty" value.
                unsafe { std::mem::zeroed() }
            }
        }
    )*};
}
zeroed_default!(
    MivStructuredErrorOut,
    MivPreparedSubmitOut,
    MivAuthResult,
    MivControlHttpResponse,
    MivAuxUpstreamResult
);

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

unsafe fn owned_bytes(p: *const c_char, len: usize) -> Vec<u8> {
    if p.is_null() || len == 0 {
        Vec::new()
    } else {
        unsafe { slice::from_raw_parts(p as *const u8, len) }.to_vec()
    }
}

unsafe fn owned_string(p: *const c_char, len: usize) -> String {
    String::from_utf8_lossy(&unsafe { owned_bytes(p, len) }).into_owned()
}

/// Takes ownership of a `char*` allocated by C++ and frees it.
unsafe fn take_c_string(p: *mut c_char, len: usize) -> Option<String> {
    if p.is_null() {
        return None;
    }
    let s = unsafe { owned_string(p, len) };
    unsafe { miv_bridge_free_string(p) };
    Some(s)
}

pub struct HeaderPairs<'a> {
    pairs: Vec<MivHeaderPair>,
    _marker: std::marker::PhantomData<&'a ()>,
}

impl<'a> HeaderPairs<'a> {
    pub fn from_http(headers: &'a http::HeaderMap) -> Self {
        let pairs = headers
            .iter()
            .map(|(k, v)| MivHeaderPair {
                name: k.as_str().as_ptr() as *const c_char,
                name_len: k.as_str().len(),
                value: v.as_bytes().as_ptr() as *const c_char,
                value_len: v.as_bytes().len(),
            })
            .collect();
        Self {
            pairs,
            _marker: std::marker::PhantomData,
        }
    }

    pub fn as_ptr(&self) -> *const MivHeaderPair {
        self.pairs.as_ptr()
    }

    pub fn len(&self) -> usize {
        self.pairs.len()
    }
}

// ---------------------------------------------------------------------------
// Safe wrappers
// ---------------------------------------------------------------------------

pub struct HttpReply {
    pub status: u16,
    pub content_type: String,
    pub headers: Vec<(String, String)>,
    pub body: Bytes,
}

#[derive(Clone, Debug, Default)]
pub struct AuxUpstream {
    pub base_url: String,
    pub token: String,
    pub embedding_batch_size: u32,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct ServerConfigView {
    #[serde(default)]
    pub cors: bool,
    #[serde(default)]
    pub sse_keepalive_mode: String,
    #[serde(default)]
    pub max_audio_upload_mb: u64,
    #[serde(default)]
    pub strict_json_schema_policy: String,
    #[serde(default)]
    pub primary_model_id: String,
}

impl ServerConfigView {
    pub fn effective_keepalive_mode(&self) -> &str {
        let m = self.sse_keepalive_mode.trim();
        if m.is_empty() {
            "chunk"
        } else {
            m
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct LoadedModelMetadata {
    #[serde(default)]
    pub instance_id: u64,
    pub id: String,
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub chat_template_content_format: String,
    #[serde(default)]
    pub thinking_toggle: String,
    #[serde(default)]
    pub thinking_key_name: Option<String>,
    #[serde(default)]
    pub think_in_prefill: bool,
    #[serde(default)]
    pub think_open_tag: String,
    #[serde(default)]
    pub think_close_tag: String,
    #[serde(default)]
    pub native_reasoning_effort_values: Vec<String>,
    #[serde(default)]
    pub native_reasoning_effort_off_values: Vec<String>,
    #[serde(default)]
    pub bos_token: String,
    #[serde(default)]
    pub eos_token: String,
    #[serde(default)]
    pub eos_token_ids: Vec<i32>,
    #[serde(default)]
    pub reasoning_parser: Option<String>,
    #[serde(default)]
    pub tool_parser: Option<String>,
    #[serde(default)]
    pub max_context: usize,
}

#[derive(Clone, Debug, Deserialize)]
pub struct VocabToken {
    pub id: u32,
    pub bytes_b64: String,
    #[serde(default)]
    pub special: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ModelVocab {
    pub vocab_size: usize,
    #[serde(default)]
    pub eos_token_ids: Vec<i32>,
    pub tokens: Vec<VocabToken>,
}

#[derive(Clone, Debug)]
pub struct StructuredError {
    pub http_status: u16,
    pub error_type: String,
    pub error_code: String,
    pub error_param: String,
    pub message: String,
    pub retry_after_1s: bool,
}

pub struct PreparedSubmit {
    pub resolved_model_id: String,
    pub prompt_tokens_len: usize,
    pub prompt_tokens: Vec<i32>,
    pub pregen_checkpoint_offset: u32,
    pub clamped_max_tokens: i32,
    pub clamped_top_k: i32,
    pub media_stripped_count: u32,
    pub prompt_opens_think: bool,
    pub session_id: String,
    pub session_id_hash: u64,
}

/// Thread-safe handle to the C++ `MivGatewayContext` (owned by C++ caller).
pub struct Bridge {
    ctx: *mut MivGatewayContext,
}

unsafe impl Send for Bridge {}
unsafe impl Sync for Bridge {}

impl Bridge {
    /// # Safety
    /// `ctx` must outlive the returned `Bridge`.
    pub unsafe fn from_raw(ctx: *mut MivGatewayContext) -> Self {
        Self { ctx }
    }

    pub fn set_bound_port(&self, port: u16) {
        unsafe { miv_bridge_set_bound_port(self.ctx, i32::from(port)) }
    }

    pub fn server_config(&self) -> ServerConfigView {
        let mut out: *mut c_char = ptr::null_mut();
        let mut len = 0usize;
        let rc = unsafe { miv_bridge_get_server_config_json(self.ctx, &mut out, &mut len) };
        let json = unsafe { take_c_string(out, len) };
        if rc != MIV_BRIDGE_OK {
            return ServerConfigView::default();
        }
        json.and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }


    pub fn log_http_access(&self, path: &str, status: u16) {
        unsafe {
            miv_bridge_log_http_access(
                self.ctx,
                path.as_ptr() as *const c_char,
                path.len(),
                i32::from(status),
            )
        }
    }

    pub fn record_client_disconnect(&self, route: &str, is_stream: bool, phase: &str) {
        unsafe {
            miv_bridge_record_client_disconnect(
                self.ctx,
                route.as_ptr() as *const c_char,
                route.len(),
                is_stream,
                phase.as_ptr() as *const c_char,
                phase.len(),
            )
        }
    }

    pub fn set_responses_store_count(&self, count: u64) {
        unsafe { miv_bridge_set_responses_store_count(self.ctx, count) }
    }

    pub fn is_anthropic_web_search_request(&self, raw_body_json: &[u8]) -> bool {
        unsafe {
            miv_bridge_is_anthropic_web_search_request(
                raw_body_json.as_ptr() as *const c_char,
                raw_body_json.len(),
            )
        }
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn record_assistant_turn(
        &self,
        model_id: &str,
        prompt_tokens: &[i32],
        pregen_checkpoint_offset: u32,
        emitted_tokens: &[i32],
        reasoning_text: &str,
        content_text: &str,
        tool_calls_json: &str,
    ) -> bool {
        let rc = unsafe {
            miv_bridge_record_assistant_turn(
                self.ctx,
                model_id.as_ptr() as *const c_char,
                model_id.len(),
                prompt_tokens.as_ptr(),
                prompt_tokens.len(),
                pregen_checkpoint_offset,
                emitted_tokens.as_ptr(),
                emitted_tokens.len(),
                reasoning_text.as_ptr() as *const c_char,
                reasoning_text.len(),
                content_text.as_ptr() as *const c_char,
                content_text.len(),
                tool_calls_json.as_ptr() as *const c_char,
                tool_calls_json.len(),
            )
        };
        rc == MIV_BRIDGE_OK
    }

    /// Returns `None` when allowed, or the denial reply.
    pub fn check_auth(
        &self,
        method: &str,
        path: &str,
        headers: &http::HeaderMap,
        remote_addr: &str,
    ) -> Option<HttpReply> {
        let hp = HeaderPairs::from_http(headers);
        let mut res = MivAuthResult {
            allowed: false,
            status: 500,
            content_type: ptr::null_mut(),
            content_type_len: 0,
            body: ptr::null_mut(),
            body_len: 0,
        };
        let rc = unsafe {
            miv_bridge_check_auth(
                self.ctx,
                method.as_ptr() as *const c_char,
                method.len(),
                path.as_ptr() as *const c_char,
                path.len(),
                hp.as_ptr(),
                hp.len(),
                remote_addr.as_ptr() as *const c_char,
                remote_addr.len(),
                &mut res,
            )
        };
        if rc == MIV_BRIDGE_OK && res.allowed {
            unsafe { miv_auth_result_free(&mut res) };
            return None;
        }
        let reply = HttpReply {
            status: u16::try_from(res.status).unwrap_or(500),
            content_type: unsafe { owned_string(res.content_type, res.content_type_len) },
            headers: Vec::new(),
            body: Bytes::from(unsafe { owned_bytes(res.body, res.body_len) }),
        };
        unsafe { miv_auth_result_free(&mut res) };
        Some(reply)
    }

    pub fn handle_control_route(
        &self,
        method: &str,
        path: &str,
        query: &str,
        headers: &http::HeaderMap,
        body: &[u8],
        remote_addr: &str,
    ) -> Option<HttpReply> {
        let hp = HeaderPairs::from_http(headers);
        let mut resp = MivControlHttpResponse {
            handled: false,
            status: 500,
            content_type: ptr::null_mut(),
            content_type_len: 0,
            body: ptr::null_mut(),
            body_len: 0,
            headers: ptr::null_mut(),
            headers_count: 0,
        };
        let rc = unsafe {
            miv_bridge_handle_control_route(
                self.ctx,
                method.as_ptr() as *const c_char,
                method.len(),
                path.as_ptr() as *const c_char,
                path.len(),
                query.as_ptr() as *const c_char,
                query.len(),
                hp.as_ptr(),
                hp.len(),
                body.as_ptr(),
                body.len(),
                remote_addr.as_ptr() as *const c_char,
                remote_addr.len(),
                &mut resp,
            )
        };
        if rc != MIV_BRIDGE_OK || !resp.handled {
            unsafe { miv_control_http_response_free(&mut resp) };
            return None;
        }
        let mut extra = Vec::with_capacity(resp.headers_count);
        if !resp.headers.is_null() {
            for h in unsafe { slice::from_raw_parts(resp.headers, resp.headers_count) } {
                extra.push(unsafe {
                    (
                        owned_string(h.name, h.name_len),
                        owned_string(h.value, h.value_len),
                    )
                });
            }
        }
        let reply = HttpReply {
            status: u16::try_from(resp.status).unwrap_or(500),
            content_type: unsafe { owned_string(resp.content_type, resp.content_type_len) },
            headers: extra,
            body: Bytes::from(unsafe { owned_bytes(resp.body, resp.body_len) }),
        };
        unsafe { miv_control_http_response_free(&mut resp) };
        Some(reply)
    }

    pub fn aux_upstream(&self, spawn_on_demand: bool) -> Option<AuxUpstream> {
        let mut res = MivAuxUpstreamResult {
            available: false,
            base_url: ptr::null_mut(),
            base_url_len: 0,
            host: ptr::null_mut(),
            host_len: 0,
            port: 0,
            token: ptr::null_mut(),
            token_len: 0,
            max_audio_upload_mb: 0,
            embedding_batch_size: 0,
            mcp_expose_tools: false,
            markitdown_enabled: false,
            markitdown_expose_model: false,
        };
        let rc = unsafe { miv_bridge_get_aux_upstream(self.ctx, spawn_on_demand, &mut res) };
        let out = (rc == MIV_BRIDGE_OK && res.available).then(|| AuxUpstream {
            base_url: unsafe { owned_string(res.base_url, res.base_url_len) },
            token: unsafe { owned_string(res.token, res.token_len) },
            embedding_batch_size: res.embedding_batch_size,
        });
        unsafe { miv_aux_upstream_result_free(&mut res) };
        out.filter(|u| !u.base_url.is_empty())
    }

    /// Merges cached MCP tools (OpenAI format) into `existing_tools_json`.
    pub fn merged_mcp_tools_json(&self, existing_tools_json: &str) -> Option<String> {
        let mut out: *mut c_char = ptr::null_mut();
        let mut len = 0usize;
        let rc = unsafe {
            miv_bridge_get_merged_mcp_tools_json(
                self.ctx,
                existing_tools_json.as_ptr() as *const c_char,
                existing_tools_json.len(),
                &mut out,
                &mut len,
            )
        };
        let s = unsafe { take_c_string(out, len) };
        (rc == MIV_BRIDGE_OK).then_some(s).flatten()
    }

    /// Resolves a requested model name (aliases, fast_model, fallback file,
    /// single-model default, `claude-*` on /v1/messages) to a loaded or yielded model id.
    pub fn resolve_model(&self, requested: &str, path: &str, headers: &http::HeaderMap) -> Result<ResolveModelOutcome, StructuredError> {
        let hp = HeaderPairs::from_http(headers);
        let mut out: *mut c_char = ptr::null_mut();
        let mut len = 0usize;
        let mut prio = 0u8;
        let mut err = MivStructuredErrorOut::default();
        let rc = unsafe {
            miv_bridge_resolve_model(
                self.ctx,
                requested.as_ptr().cast(),
                requested.len(),
                path.as_ptr().cast(),
                path.len(),
                hp.as_ptr(),
                hp.len(),
                &mut out,
                &mut len,
                &mut prio,
                &mut err,
            )
        };
        let id = unsafe { take_c_string(out, len) };
        if rc == MIV_BRIDGE_ERR_MODEL_YIELDED {
            unsafe { miv_structured_error_out_free(&mut err) };
            return id
                .map(ResolveModelOutcome::Yielded)
                .ok_or_else(StructuredError::internal);
        }
        unsafe { finish_submit(rc, MivPreparedSubmitOut::default(), ptr::null_mut(), err) }?;
        id.map(ResolveModelOutcome::Loaded)
            .ok_or_else(StructuredError::internal)
    }

    pub fn wake_yielded_model(&self, model_id: &str) -> Result<(), StructuredError> {
        let mut err = MivStructuredErrorOut::default();
        let rc = unsafe {
            miv_bridge_wake_yielded_model(
                self.ctx,
                model_id.as_ptr().cast(),
                model_id.len(),
                &mut err,
            )
        };
        unsafe { finish_submit(rc, MivPreparedSubmitOut::default(), ptr::null_mut(), err) }?;
        Ok(())
    }

    pub fn models_generation(&self) -> u64 {
        unsafe { miv_bridge_models_generation(self.ctx) }
    }

    pub fn list_loaded_models(&self) -> Option<Vec<LoadedModelMetadata>> {
        let mut out: *mut c_char = ptr::null_mut();
        let mut len = 0usize;
        let rc =
            unsafe { miv_bridge_list_loaded_models_metadata_json(self.ctx, &mut out, &mut len) };
        let s = unsafe { take_c_string(out, len) };
        if rc != MIV_BRIDGE_OK {
            return None;
        }
        s.and_then(|j| serde_json::from_str(&j).ok())
    }

    pub fn render_chat_template(
        &self,
        model_id: &str,
        messages: &[serde_json::Value],
        tools: Option<&[serde_json::Value]>,
        extra_kwargs: &serde_json::Map<String, serde_json::Value>,
        add_generation_prompt: bool,
    ) -> anyhow::Result<String> {
        let messages = serde_json::to_vec(messages)?;
        let tools = tools.map(serde_json::to_vec).transpose()?.unwrap_or_default();
        let kwargs = serde_json::to_vec(extra_kwargs)?;
        let mut prompt = ptr::null_mut();
        let mut len = 0;
        let mut err = MivStructuredErrorOut::default();
        let rc = unsafe {
            miv_bridge_render_chat_template(
                self.ctx,
                model_id.as_ptr().cast(), model_id.len(),
                messages.as_ptr().cast(), messages.len(),
                tools.as_ptr().cast(), tools.len(),
                kwargs.as_ptr().cast(), kwargs.len(),
                add_generation_prompt, &mut prompt, &mut len, &mut err,
            )
        };
        let prompt = unsafe { take_c_string(prompt, len) };
        let message = unsafe { owned_string(err.message, err.message_len) };
        unsafe { miv_structured_error_out_free(&mut err) };
        match (rc, prompt) {
            (MIV_BRIDGE_OK, Some(prompt)) => Ok(prompt),
            (_, _) if !message.is_empty() => Err(anyhow::anyhow!("{message}")),
            _ => Err(anyhow::anyhow!("chat template bridge failed ({rc})")),
        }
    }

    pub fn export_model_vocab(&self, model_id: &str) -> Option<ModelVocab> {
        let mut out: *mut c_char = ptr::null_mut();
        let mut len = 0usize;
        let rc = unsafe {
            miv_bridge_export_model_vocab_json(
                self.ctx,
                model_id.as_ptr() as *const c_char,
                model_id.len(),
                &mut out,
                &mut len,
            )
        };
        let s = unsafe { take_c_string(out, len) };
        if rc != MIV_BRIDGE_OK {
            return None;
        }
        s.and_then(|j| serde_json::from_str(&j).ok())
    }

    pub fn encode_text(&self, model_id: &str, text: &str, parse_added_tokens: bool) -> Option<Vec<i32>> {
        let mut out: *mut i32 = ptr::null_mut();
        let mut len = 0usize;
        let rc = unsafe {
            miv_bridge_encode_text(
                self.ctx,
                model_id.as_ptr() as *const c_char,
                model_id.len(),
                text.as_ptr() as *const c_char,
                text.len(),
                parse_added_tokens,
                &mut out,
                &mut len,
            )
        };
        let v = if out.is_null() {
            Vec::new()
        } else {
            let v = unsafe { slice::from_raw_parts(out, len) }.to_vec();
            unsafe { miv_bridge_free_i32_array(out) };
            v
        };
        (rc == MIV_BRIDGE_OK).then_some(v)
    }


    /// Runs MIV prompt preparation only (count_tokens / input_tokens parity).
    pub fn prepare_chat_only(&self, params: &MivChatRequestParams) -> Result<PreparedSubmit, StructuredError> {
        let mut prepared = MivPreparedSubmitOut::default();
        let mut err = MivStructuredErrorOut::default();
        let rc = unsafe { miv_bridge_prepare_chat_only(self.ctx, params, &mut prepared, &mut err) };
        unsafe { finish_submit(rc, prepared, ptr::null_mut(), err) }.map(|(p, _)| p)
    }

    /// Runs full MIV chat preparation and submits. Ownership of `grammar.ctx`
    /// transfers to C++ unconditionally.
    pub fn submit_chat(
        &self,
        params: &MivChatRequestParams,
        grammar: Option<&MivGrammarCallbacks>,
    ) -> Result<(PreparedSubmit, StreamHandle), StructuredError> {
        let mut prepared = MivPreparedSubmitOut::default();
        let mut stream: *mut MivStreamHandle = ptr::null_mut();
        let mut err = MivStructuredErrorOut::default();
        let rc = unsafe {
            miv_bridge_submit_chat(
                self.ctx,
                params,
                grammar.map_or(ptr::null(), |g| g as *const MivGrammarCallbacks),
                &mut prepared,
                &mut stream,
                &mut err,
            )
        };
        unsafe { finish_submit(rc, prepared, stream, err) }
            .and_then(|(p, s)| s.map(|s| (p, s)).ok_or_else(StructuredError::internal))
    }

    /// Submits pre-tokenized prompt tokens through MIV pre-submit hooks.
    /// Ownership of `grammar.ctx` transfers to C++ unconditionally.
    pub fn submit_tokens(
        &self,
        params: &MivTokenSubmitParams,
        grammar: Option<&MivGrammarCallbacks>,
    ) -> Result<(PreparedSubmit, StreamHandle), StructuredError> {
        let mut prepared = MivPreparedSubmitOut::default();
        let mut stream: *mut MivStreamHandle = ptr::null_mut();
        let mut err = MivStructuredErrorOut::default();
        let rc = unsafe {
            miv_bridge_submit_tokens(
                self.ctx,
                params,
                grammar.map_or(ptr::null(), |g| g as *const MivGrammarCallbacks),
                &mut prepared,
                &mut stream,
                &mut err,
            )
        };
        unsafe { finish_submit(rc, prepared, stream, err) }
            .and_then(|(p, s)| s.map(|s| (p, s)).ok_or_else(StructuredError::internal))
    }
}

impl StructuredError {
    pub fn internal() -> Self {
        Self {
            http_status: 500,
            error_type: "server_error".into(),
            error_code: String::new(),
            error_param: String::new(),
            message: "engine submission failed".into(),
            retry_after_1s: false,
        }
    }
}

/// Converts C++ submit outputs into owned Rust values and frees them.
unsafe fn finish_submit(
    rc: i32,
    mut prepared: MivPreparedSubmitOut,
    stream: *mut MivStreamHandle,
    mut err: MivStructuredErrorOut,
) -> Result<(PreparedSubmit, Option<StreamHandle>), StructuredError> {
    let result = if rc == MIV_BRIDGE_OK {
        let prompt_tokens = if prepared.prompt_tokens.is_null() || prepared.prompt_tokens_len == 0 {
            Vec::new()
        } else {
            unsafe { slice::from_raw_parts(prepared.prompt_tokens, prepared.prompt_tokens_len) }
                .to_vec()
        };
        let pregen_checkpoint_offset =
            if prepared.pregen_history_token_offset > 0
                && (prepared.pregen_history_token_offset as usize) < prepared.prompt_tokens_len
            {
                prepared.pregen_history_token_offset
            } else if prepared.checkpoints.is_null() || prepared.checkpoints_len == 0 {
                0
            } else {
                unsafe { slice::from_raw_parts(prepared.checkpoints, prepared.checkpoints_len) }
                    .iter()
                    .find(|c| c.kind == 2)
                    .map_or(0, |c| c.token_offset)
            };
        Ok((
            PreparedSubmit {
                resolved_model_id: unsafe {
                    owned_string(prepared.resolved_model_id, prepared.resolved_model_id_len)
                },
                prompt_tokens_len: prepared.prompt_tokens_len,
                prompt_tokens,
                pregen_checkpoint_offset,
                clamped_max_tokens: prepared.clamped_max_tokens,
                clamped_top_k: prepared.clamped_top_k,
                media_stripped_count: prepared.media_stripped_count,
                prompt_opens_think: prepared.prompt_opens_think,
                session_id: unsafe { owned_string(prepared.session_id, prepared.session_id_len) },
                session_id_hash: prepared.session_id_hash,
            },
            (!stream.is_null()).then_some(StreamHandle { raw: stream }),
        ))
    } else {
        if !stream.is_null() {
            unsafe { miv_stream_destroy(stream) };
        }
        let mut se = StructuredError {
            http_status: u16::try_from(err.http_status).ok().filter(|s| *s >= 400).unwrap_or(500),
            error_type: unsafe { owned_string(err.error_type, err.error_type_len) },
            error_code: unsafe { owned_string(err.error_code, err.error_code_len) },
            error_param: unsafe { owned_string(err.error_param, err.error_param_len) },
            message: unsafe { owned_string(err.message, err.message_len) },
            retry_after_1s: err.retry_after_1s,
        };
        if se.error_type.is_empty() {
            se.error_type = if se.http_status >= 500 { "server_error" } else { "invalid_request_error" }.into();
        }
        Err(se)
    };
    unsafe {
        miv_structured_error_out_free(&mut err);
        miv_prepared_submit_out_free(&mut prepared);
    }
    result
}

// ---------------------------------------------------------------------------
// Stream handle (RAII: Drop cancels + destroys immediately)
// ---------------------------------------------------------------------------

/// Owned C++ `MivStreamHandle`. Dropping it (e.g. when hyper observes the
/// client disconnect and drops the response body, or an `Abort` RPC arrives)
/// calls `miv_stream_destroy`, which hard-cancels any still-running request.
pub struct StreamHandle {
    raw: *mut MivStreamHandle,
}

unsafe impl Send for StreamHandle {}
unsafe impl Sync for StreamHandle {}


#[derive(Clone, Debug)]
pub struct OwnedTokenLogprob {
    pub token_id: u32,
    pub logprob: f32,
    pub top_tokens: Vec<(u32, f32)>,
}

pub struct OwnedStreamEvent {
    pub kind: u8,
    pub tokens: Vec<i32>,
    pub logprobs: Vec<OwnedTokenLogprob>,
    pub finish_reason: String,
    pub error: String,
    pub stats: Option<MivRequestStatsOut>,
}

impl StreamHandle {

    pub fn cancel(&self) {
        #[cfg(not(test))]
        unsafe {
            miv_stream_cancel(self.raw);
        }
    }


    /// Starts the C++ push pump on a dedicated thread; events are delivered
    /// to `tx` without polling latency. The pump ends at the terminal event
    /// or as soon as `tx` is closed (receiver dropped).
    pub fn start_push(&self, tx: tokio::sync::mpsc::UnboundedSender<OwnedStreamEvent>) -> bool {
        let user = Box::into_raw(Box::new(tx)) as *mut c_void;
        let rc = unsafe { miv_stream_start_push(self.raw, user, push_on_event, Some(push_on_done)) };
        rc == MIV_BRIDGE_OK
    }
}

impl Drop for StreamHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            #[cfg(not(test))]
            unsafe {
                miv_stream_destroy(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

unsafe extern "C" fn push_on_event(user: *mut c_void, ev: *const MivStreamEventView) -> bool {
    if user.is_null() || ev.is_null() {
        return false;
    }
    let tx = unsafe { &*(user as *const tokio::sync::mpsc::UnboundedSender<OwnedStreamEvent>) };
    let ev = unsafe { &*ev };
    let tokens = if ev.tokens.is_null() || ev.tokens_len == 0 {
        Vec::new()
    } else {
        unsafe { slice::from_raw_parts(ev.tokens, ev.tokens_len) }.to_vec()
    };
    let logprobs = if ev.logprob_steps.is_null() || ev.logprob_steps_len == 0 {
        Vec::new()
    } else {
        let steps = unsafe { slice::from_raw_parts(ev.logprob_steps, ev.logprob_steps_len) };
        let flat = if ev.top_logprobs_flat.is_null() || ev.top_logprobs_flat_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(ev.top_logprobs_flat, ev.top_logprobs_flat_len) }
        };
        let mut out = Vec::with_capacity(steps.len());
        for s in steps {
            let start = s.top_offset as usize;
            let end = start.saturating_add(s.top_len as usize).min(flat.len());
            let top_tokens = if start < end {
                flat[start..end]
                    .iter()
                    .filter_map(|e| u32::try_from(e.token_id).ok().map(|id| (id, e.logprob)))
                    .collect()
            } else {
                Vec::new()
            };
            out.push(OwnedTokenLogprob {
                token_id: u32::try_from(s.token_id).unwrap_or(0),
                logprob: s.logprob,
                top_tokens,
            });
        }
        out
    };
    let owned = OwnedStreamEvent {
        kind: ev.kind,
        tokens,
        logprobs,
        finish_reason: unsafe { owned_string(ev.finish_reason, ev.finish_reason_len) },
        error: unsafe { owned_string(ev.error, ev.error_len) },
        stats: ev.has_stats.then_some(ev.stats),
    };
    tx.send(owned).is_ok()
}

unsafe extern "C" fn push_on_done(user: *mut c_void) {
    if !user.is_null() {
        drop(unsafe {
            Box::from_raw(user as *mut tokio::sync::mpsc::UnboundedSender<OwnedStreamEvent>)
        });
    }
}
