//! In-process `SglangScheduler` gRPC service (over `tokio::io::duplex`, no TCP)
//! that hands smg's tokenized requests to the MIV C++ engine through
//! `c_bridge.h`, plus the smg data-plane bootstrap and dynamic model sync.

use std::{
    collections::HashMap,
    io,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicU8, Ordering},
        Arc, Mutex as StdMutex, Weak,
    },
    time::Duration,
};

use futures_util::{stream, Stream, StreamExt as _};
use hyper_util::rt::TokioIo;
use serde_json::Value;
use smg::{
    app_context::{AppContext, AppContextBuilder},
    config::{HealthCheckConfig, RouterConfig},
    llm_tokenizer::TokenizerRegistry,
    middleware::AuthConfig,
    openai_protocol::model_card::ModelCard,
    openai_protocol::worker::HealthCheckConfig as WorkerHealthConfig,
    routers::{
        factory::router_ids,
        gateway::Gateway,
        grpc::{BackendClient, GrpcClient},
        RouterFactory,
    },
    server::{build_app, AppState},
    smg_grpc_client::{
        common_proto as common,
        sglang_proto::{
            self as pb, generate_response::Response as GenResp,
            sampling_params::Constraint,
            sglang_scheduler_server::{SglangScheduler, SglangSchedulerServer},
        },
        SglangSchedulerClient,
    },
    worker::{BasicWorkerBuilder, ConnectionMode, RuntimeType, Worker},
};
use tokio::{sync::mpsc, task::JoinHandle};
use tonic::{transport::Endpoint, Request, Response, Status};

use crate::{
    ffi::{
        LoadedModelMetadata, MivGrammarCallbacks, MivTokenSubmitParams, OwnedStreamEvent,
        OwnedTokenLogprob, PreparedSubmit, StreamHandle, StructuredError, MIV_EVENT_ABORTED,
        MIV_EVENT_FAILED, MIV_EVENT_FINISHED, MIV_EVENT_STARTED, MIV_EVENT_TOKENS,
    },
    grammar::{build_tool_choice_constraint, LlgConstraint},
    inference::{
        ctx_from_metadata, ChatParams, CtxInjector, ReqCtx, COMPLETIONS_PATH, MESSAGES_PATH,
        RESPONSES_PATH,
    },
    responses_store::{BoundedResponseStorage, BoundedTtlMap},
    server::GatewayAppState,
    tokenizer::{utf8_incomplete_suffix_len, BridgeTokenizer},
};

#[path = "output_decorator.rs"]
mod output_decorator;
use output_decorator::{
    MivMuseReasoningParser, MivMuseToolParser, MivQwen3ReasoningParser, MivQwenToolParser,
};

type BoxStream<T> = Pin<Box<dyn Stream<Item = Result<T, Status>> + Send>>;

/// JSON Schema requested by the raw body (used where smg does not emit a
/// constraint itself, e.g. Anthropic `output_config.format`).
pub fn request_json_schema(path: &str, json: &Value) -> Option<String> {
    let fmt = if path.starts_with(MESSAGES_PATH) {
        json.pointer("/output_config/format")?
    } else if path.starts_with(RESPONSES_PATH) {
        json.pointer("/text/format")?
    } else {
        json.get("response_format")?
    };
    match fmt.get("type")?.as_str()? {
        "json_object" => Some(r#"{"type":"object"}"#.to_string()),
        "json_schema" => {
            let schema = fmt.get("schema").or_else(|| fmt.pointer("/json_schema/schema"))?;
            schema.is_object().then(|| schema.to_string())
        }
        _ => None,
    }
}

fn has_key(json: &Value, keys: &[&str]) -> bool {
    keys.iter().any(|k| json.get(*k).is_some_and(|v| !v.is_null()))
}

fn status_from(err: &StructuredError) -> Status {
    match err.http_status {
        429 | 503 | 529 => Status::resource_exhausted(err.message.clone()),
        400..=499 => Status::invalid_argument(err.message.clone()),
        _ => Status::internal(err.message.clone()),
    }
}

fn constraint_is_empty(c: &Constraint) -> bool {
    match c {
        Constraint::JsonSchema(s) | Constraint::Regex(s) | Constraint::StructuralTag(s) => {
            s.trim().is_empty()
        }
        _ => false,
    }
}

/// Returns how many trailing token IDs (0..=3) in `ids` form an incomplete
/// UTF-8 multi-byte codepoint suffix and should be held until the next token
/// (or EOS) completes the character.
fn trailing_incomplete_utf8_tokens(
    tokenizer: &BridgeTokenizer,
    skip_special_tokens: bool,
    ids: &[u32],
) -> usize {
    if ids.is_empty() {
        return 0;
    }
    // Zero-allocation O(1) fast path: find the last non-empty piece.
    // An ASCII trailing byte (< 0x80) always terminates a complete UTF-8 codepoint.
    let Some(last_idx) = ids
        .iter()
        .rposition(|&id| !tokenizer.visible_piece_bytes(id, skip_special_tokens).is_empty())
    else {
        return 0;
    };
    let last_piece = tokenizer.visible_piece_bytes(ids[last_idx], skip_special_tokens);
    if last_piece[last_piece.len() - 1] < 0x80 {
        return 0;
    }
    // Single-token non-ASCII fast path: inspect slice directly with zero allocations.
    if ids.len() == 1 {
        return usize::from(utf8_incomplete_suffix_len(last_piece) > 0);
    }

    let mut raw = Vec::with_capacity(ids.len() * 8);
    let mut byte_ends = Vec::with_capacity(ids.len());
    for &id in ids {
        raw.extend_from_slice(tokenizer.visible_piece_bytes(id, skip_special_tokens));
        byte_ends.push(raw.len());
    }
    let inc = utf8_incomplete_suffix_len(&raw);
    if inc == 0 {
        return 0;
    }
    let valid_end = raw.len() - inc;
    let first_incomplete_idx = byte_ends
        .iter()
        .position(|&end| end > valid_end)
        .unwrap_or(ids.len());
    let hold = ids.len() - first_incomplete_idx;
    // Never hold back more than 3 trailing tokens (a 4-byte UTF-8 sequence has at most 3 prefix bytes).
    if hold <= 3 {
        hold
    } else {
        0
    }
}

pub struct MivScheduler {
    model_id: String,
    tool_parser: Option<String>,
    reasoning_parser: Option<String>,
    think_open_tag: String,
    think_close_tag: String,
    state: Weak<GatewayAppState>,
    tokenizer: Arc<BridgeTokenizer>,
    early_aborts: Arc<StdMutex<BoundedTtlMap<String, ()>>>,
}

impl MivScheduler {
    fn record_headers(ctx: Option<&ReqCtx>, p: &PreparedSubmit) {
        let Some(ctx) = ctx else { return };
        if p.pregen_checkpoint_offset > 0 {
            ctx.l3_capture_enabled.store(true, Ordering::Release);
        }
        if p.session_id_hash != 0 && !p.session_id.is_empty() {
            if let Ok(mut ps) = ctx.prepared_session.lock() {
                *ps = Some((p.session_id.clone(), p.session_id_hash));
            }
        }
        let Ok(mut h) = ctx.resp_headers.lock() else { return };
        if p.clamped_max_tokens >= 0 {
            h.push(("x-miv-clamped-max-tokens", p.clamped_max_tokens.to_string()));
        }
        if p.clamped_top_k >= 0 {
            h.push(("x-miv-clamped-top-k", p.clamped_top_k.to_string()));
        }
        if p.media_stripped_count > 0 {
            h.push(("x-miv-media-stripped", p.media_stripped_count.to_string()));
        }
    }

    fn submit_tokens(
        model_id: &str,
        state: &GatewayAppState,
        req: &pb::GenerateRequest,
        sp: &pb::SamplingParams,
        ctx: Option<&ReqCtx>,
        has_constraint: bool,
        best_effort_json: bool,
        grammar: Option<&MivGrammarCallbacks>,
    ) -> Result<(PreparedSubmit, StreamHandle), StructuredError> {
        let empty = Value::Null;
        let json = ctx.map_or(&empty, |c| &c.json);
        let path = ctx.map_or(COMPLETIONS_PATH, |c| c.path.as_str());
        let prompt: Vec<i32> = if let Some(ids) = ctx.and_then(|c| c.prompt_token_ids.as_ref()) {
            ids.clone()
        } else {
            req.tokenized
                .as_ref()
                .map(|t| t.input_ids.iter().map(|&x| x as i32).collect())
                .unwrap_or_default()
        };
        let stop_flat: Vec<i32> = sp.stop_token_ids.iter().map(|&x| x as i32).collect();
        let stop_offsets: Vec<usize> = (0..=stop_flat.len()).collect();
        let headers = ctx.map(|c| crate::ffi::HeaderPairs::from_http(&c.headers));
        let body = ctx.map(|c| &c.body[..]).unwrap_or(&[]);
        let explicit_top_k = has_key(json, &["top_k"]);
        let seed = json.get("seed").and_then(Value::as_i64);
        let params = MivTokenSubmitParams {
            model_id: model_id.as_ptr().cast(),
            model_id_len: model_id.len(),
            request_path: path.as_ptr().cast(),
            request_path_len: path.len(),
            prompt_tokens: prompt.as_ptr(),
            prompt_tokens_len: prompt.len(),
            max_new_tokens: sp.max_new_tokens.map_or(0, |n| i32::try_from(n).unwrap_or(i32::MAX)),
            default_max_tokens: if path == COMPLETIONS_PATH { 256 } else { 0 },
            caller_explicit_max_tokens: has_key(json, &["max_tokens", "max_completion_tokens", "max_output_tokens"]),
            temperature_omitted: !has_key(json, &["temperature"]),
            temperature: sp.temperature,
            top_p: sp.top_p,
            min_p: sp.min_p,
            top_k: if explicit_top_k { sp.top_k } else { -1 },
            caller_explicit_top_k: explicit_top_k,
            seed: seed.unwrap_or(0) as u64,
            explicit_seed: seed.is_some(),
            repetition_penalty: sp.repetition_penalty,
            presence_penalty: sp.presence_penalty,
            frequency_penalty: sp.frequency_penalty,
            repetition_context_size: 0,
            stop_tokens_flat: stop_flat.as_ptr(),
            stop_seq_offsets: stop_offsets.as_ptr(),
            stop_seqs_count: stop_flat.len(),
            prompt_lookup_mode: -1,
            caller_explicit_thinking: false,
            suppress_thinking: false,
            explicit_thinking_budget: -1,
            reasoning_effort: std::ptr::null(),
            reasoning_effort_len: 0,
            has_tools_or_structured: has_constraint
                || best_effort_json
                || json.get("tools").and_then(Value::as_array).is_some_and(|t| !t.is_empty()),
            best_effort_json,
            stream: req.stream,
            checkpoints: std::ptr::null(),
            checkpoints_len: 0,
            auto_infer_checkpoints: true,
            pin_prefix: false,
            tools_pinned: false,
            system_pinned: false,
            explicit_session_id: std::ptr::null(),
            explicit_session_id_len: 0,
            explicit_session_id_hash: 0,
            explicit_supersede_key: std::ptr::null(),
            explicit_supersede_key_len: 0,
            headers: headers.as_ref().map_or(std::ptr::null(), |h| h.as_ptr()),
            headers_count: headers.as_ref().map_or(0, |h| h.len()),
            raw_body_json: body.as_ptr().cast(),
            raw_body_json_len: body.len(),
            return_logprobs: req.return_logprob,
            top_logprobs: req.top_logprobs_num.clamp(0, 20),
        };
        state.bridge.submit_tokens(&params, grammar)
    }

    fn execute_submit(
        sched_model: &str,
        reasoning_parser: Option<&str>,
        think_open_tag: &str,
        think_close_tag: &str,
        state: &GatewayAppState,
        chat: Option<&ChatParams>,
        req: &pb::GenerateRequest,
        sp: &pb::SamplingParams,
        ctx: Option<&ReqCtx>,
        has_constraint: bool,
        best_effort_json: bool,
        grammar: Option<&MivGrammarCallbacks>,
    ) -> Result<(PreparedSubmit, StreamHandle, Vec<u32>), StructuredError> {
        let has_chat = chat.is_some();
        let res = match chat {
            Some(p) => p.with_c(|c| state.bridge.submit_chat(c, grammar)),
            None => Self::submit_tokens(
                sched_model,
                state,
                req,
                sp,
                ctx,
                has_constraint,
                best_effort_json,
                grammar,
            ),
        };
        res.map(|(prep, h)| {
            // [MODEL:Muse-Glimmer-1.5-30B] Muse emits `to=self<|message|>` / `to=user<|message|>`
            // channel headers directly rather than prefilled `<think>` tags.
            let is_muse_channel = matches!(reasoning_parser, Some("muse") | Some("muse_glimmer"));
            let prefix_ids: Vec<u32> = if has_chat && !is_muse_channel && prep.prompt_opens_think != req.require_reasoning {
                let tag = if prep.prompt_opens_think {
                    if think_open_tag.is_empty() { "<think>" } else { think_open_tag }
                } else if think_close_tag.is_empty() {
                    "</think>"
                } else {
                    think_close_tag
                };
                state
                    .bridge
                    .encode_text(sched_model, tag, true)
                    .unwrap_or_default()
                    .into_iter()
                    .filter_map(|t| u32::try_from(t).ok())
                    .collect()
            } else {
                Vec::new()
            };
            (prep, h, prefix_ids)
        })
    }
}

struct StreamState {
    rx: mpsc::UnboundedReceiver<OwnedStreamEvent>,
    /// Keeps the engine stream alive; dropping the last reference cancels it.
    _handle: Arc<StreamHandle>,
    active: Weak<GatewayAppState>,
    tokenizer: Arc<BridgeTokenizer>,
    skip_special_tokens: bool,
    return_logprob: bool,
    req_ctx: Option<Arc<ReqCtx>>,
    request_id: String,
    streaming: bool,
    prompt_tokens: u32,
    completion: u32,
    cached: u32,
    prefix_ids: Vec<u32>,
    utf8_hold_ids: Vec<u32>,
    utf8_hold_logprobs: Vec<OwnedTokenLogprob>,
    pending_complete: Option<pb::GenerateComplete>,
    output: Vec<u32>,
    output_logprobs: Vec<OwnedTokenLogprob>,
    l3_model_id: String,
    l3_prompt_tokens: Vec<i32>,
    l3_pregen_offset: u32,
    l3_emitted_tokens: Vec<i32>,
    done: bool,
}

fn build_proto_output_logprobs(steps: &[OwnedTokenLogprob]) -> Option<pb::OutputLogProbs> {
    if steps.is_empty() {
        return None;
    }
    let mut token_logprobs = Vec::with_capacity(steps.len());
    let mut token_ids = Vec::with_capacity(steps.len());
    let mut top_logprobs = Vec::with_capacity(steps.len());
    for step in steps {
        token_logprobs.push(step.logprob);
        token_ids.push(step.token_id);
        let mut values = Vec::with_capacity(step.top_tokens.len());
        let mut ids = Vec::with_capacity(step.top_tokens.len());
        for &(id, lp) in &step.top_tokens {
            values.push(lp);
            ids.push(id);
        }
        top_logprobs.push(pb::TopLogProbs {
            values,
            token_ids: ids,
        });
    }
    Some(pb::OutputLogProbs {
        token_logprobs,
        token_ids,
        top_logprobs,
        token_ids_logprobs: Vec::new(),
    })
}

impl Drop for StreamState {
    fn drop(&mut self) {
        if let Some(st) = self.active.upgrade() {
            if let Ok(mut m) = st.active_streams.lock() {
                m.remove(&self.request_id);
            }
        }
    }
}

fn finish_reason(kind: u8, reason: &str) -> &'static str {
    if kind == MIV_EVENT_ABORTED || reason.contains("abort") {
        "abort"
    } else if reason == "length" || reason == "max_tokens" {
        "length"
    } else {
        "stop"
    }
}

async fn next_stream_response(s: &mut StreamState) -> Option<Result<pb::GenerateResponse, Status>> {
    loop {
        if s.done {
            return None;
        }
        if let Some(complete) = s.pending_complete.take() {
            s.done = true;
            return Some(Ok(pb::GenerateResponse {
                request_id: s.request_id.clone(),
                response: Some(GenResp::Complete(complete)),
            }));
        }
        let Some(ev) = s.rx.recv().await else {
            s.done = true;
            if let Some(c) = &s.req_ctx {
                c.aborted.store(true, Ordering::Release);
            }
            return Some(Err(Status::aborted("engine stream closed")));
        };
        if let Some(stats) = ev.stats {
            s.cached = u32::try_from(stats.prefix_restored_tokens).unwrap_or(u32::MAX);
        }
        match ev.kind {
            MIV_EVENT_STARTED => continue,
            MIV_EVENT_TOKENS => {
                if ev.tokens.is_empty() {
                    continue;
                }
                if s.l3_pregen_offset > 0 {
                    s.l3_emitted_tokens.extend_from_slice(&ev.tokens);
                }
                // Single-allocation token Vec on the hot path (no intermediate `incoming` Vec).
                let mut ids = Vec::with_capacity(
                    s.prefix_ids.len() + s.utf8_hold_ids.len() + ev.tokens.len(),
                );
                let mut had_incoming = false;
                if s.prefix_ids.is_empty() && s.utf8_hold_ids.is_empty() {
                    for &t in &ev.tokens {
                        if let Ok(id) = u32::try_from(t) {
                            ids.push(id);
                            had_incoming = true;
                        }
                    }
                    if !had_incoming {
                        continue;
                    }
                } else {
                    if !ev.tokens.iter().any(|&t| t >= 0) {
                        continue;
                    }
                    if !s.prefix_ids.is_empty() {
                        ids.append(&mut s.prefix_ids);
                    }
                    if !s.utf8_hold_ids.is_empty() {
                        ids.append(&mut s.utf8_hold_ids);
                    }
                    for &t in &ev.tokens {
                        if let Ok(id) = u32::try_from(t) {
                            ids.push(id);
                        }
                    }
                }

                let mut lps = Vec::new();
                if s.return_logprob && !ev.logprobs.is_empty() {
                    if !s.utf8_hold_logprobs.is_empty() {
                        lps.append(&mut s.utf8_hold_logprobs);
                    }
                    lps.extend(ev.logprobs);
                } else if s.return_logprob && !s.utf8_hold_logprobs.is_empty() {
                    lps.append(&mut s.utf8_hold_logprobs);
                }

                if !s.streaming {
                    s.completion += ids.len() as u32;
                    s.output.extend_from_slice(&ids);
                    if !lps.is_empty() {
                        s.output_logprobs.extend(lps);
                    }
                    continue;
                }

                let hold = trailing_incomplete_utf8_tokens(
                    &s.tokenizer,
                    s.skip_special_tokens,
                    &ids,
                );
                if hold > 0 {
                    let emit_len = ids.len() - hold;
                    s.utf8_hold_ids.extend_from_slice(&ids[emit_len..]);
                    ids.truncate(emit_len);
                    if !lps.is_empty() {
                        let keep_lp = lps.len().saturating_sub(hold);
                        s.utf8_hold_logprobs.extend(lps.drain(keep_lp..));
                    }
                }
                if ids.is_empty() {
                    continue;
                }
                s.completion += ids.len() as u32;
                let chunk = pb::GenerateStreamChunk {
                    token_ids: ids,
                    prompt_tokens: s.prompt_tokens,
                    completion_tokens: s.completion,
                    cached_tokens: s.cached,
                    output_logprobs: build_proto_output_logprobs(&lps),
                    ..Default::default()
                };
                return Some(Ok(pb::GenerateResponse {
                    request_id: s.request_id.clone(),
                    response: Some(GenResp::Chunk(chunk)),
                }));
            }
            MIV_EVENT_FINISHED | MIV_EVENT_ABORTED => {
                if ev.kind == MIV_EVENT_ABORTED {
                    if let Some(c) = &s.req_ctx {
                        c.aborted.store(true, Ordering::Release);
                    }
                } else if s.l3_pregen_offset > 0 && !s.l3_emitted_tokens.is_empty() {
                    if let Some(c) = &s.req_ctx {
                        if let Ok(mut g) = c.l3_turn.lock() {
                            *g = Some(crate::inference::L3TurnCapture {
                                model_id: std::mem::take(&mut s.l3_model_id),
                                prompt_tokens: std::mem::take(&mut s.l3_prompt_tokens),
                                pregen_checkpoint_offset: s.l3_pregen_offset,
                                emitted_tokens: std::mem::take(&mut s.l3_emitted_tokens),
                            });
                        }
                    }
                }
                let mut tail = Vec::new();
                if !s.prefix_ids.is_empty() {
                    tail.append(&mut s.prefix_ids);
                }
                if !s.utf8_hold_ids.is_empty() {
                    tail.append(&mut s.utf8_hold_ids);
                }
                let tail_lps = std::mem::take(&mut s.utf8_hold_logprobs);
                if !s.streaming {
                    if !tail.is_empty() {
                        s.completion += tail.len() as u32;
                        s.output.extend_from_slice(&tail);
                    }
                    if !tail_lps.is_empty() {
                        s.output_logprobs.extend(tail_lps);
                    }
                    s.done = true;
                    let complete = pb::GenerateComplete {
                        output_ids: std::mem::take(&mut s.output),
                        finish_reason: finish_reason(ev.kind, &ev.finish_reason).to_string(),
                        prompt_tokens: s.prompt_tokens,
                        completion_tokens: s.completion,
                        cached_tokens: s.cached,
                        output_logprobs: build_proto_output_logprobs(&s.output_logprobs),
                        ..Default::default()
                    };
                    return Some(Ok(pb::GenerateResponse {
                        request_id: s.request_id.clone(),
                        response: Some(GenResp::Complete(complete)),
                    }));
                }

                if !tail.is_empty() {
                    s.completion += tail.len() as u32;
                    let complete = pb::GenerateComplete {
                        output_ids: Vec::new(),
                        finish_reason: finish_reason(ev.kind, &ev.finish_reason).to_string(),
                        prompt_tokens: s.prompt_tokens,
                        completion_tokens: s.completion,
                        cached_tokens: s.cached,
                        ..Default::default()
                    };
                    s.pending_complete = Some(complete);
                    let chunk = pb::GenerateStreamChunk {
                        token_ids: tail,
                        prompt_tokens: s.prompt_tokens,
                        completion_tokens: s.completion,
                        cached_tokens: s.cached,
                        output_logprobs: build_proto_output_logprobs(&tail_lps),
                        ..Default::default()
                    };
                    return Some(Ok(pb::GenerateResponse {
                        request_id: s.request_id.clone(),
                        response: Some(GenResp::Chunk(chunk)),
                    }));
                }

                s.done = true;
                let complete = pb::GenerateComplete {
                    output_ids: std::mem::take(&mut s.output),
                    finish_reason: finish_reason(ev.kind, &ev.finish_reason).to_string(),
                    prompt_tokens: s.prompt_tokens,
                    completion_tokens: s.completion,
                    cached_tokens: s.cached,
                    ..Default::default()
                };
                return Some(Ok(pb::GenerateResponse {
                    request_id: s.request_id.clone(),
                    response: Some(GenResp::Complete(complete)),
                }));
            }
            MIV_EVENT_FAILED => {
                s.done = true;
                let msg = if ev.error.is_empty() {
                    "engine generation failed".to_string()
                } else {
                    ev.error
                };
                if let Some(c) = &s.req_ctx {
                    c.set_stream_error(msg.clone(), false);
                }
                return Some(Err(Status::internal(msg)));
            }
            _ => continue,
        }
    }
}

fn response_stream(s: StreamState) -> BoxStream<pb::GenerateResponse> {
    Box::pin(stream::unfold(s, |mut s| async move {
        let item = next_stream_response(&mut s).await?;
        Some((item, s))
    }))
}

struct SubmitCancelGuard {
    cancelled: Arc<AtomicBool>,
    ctx: Option<Arc<ReqCtx>>,
    disarmed: bool,
}

impl Drop for SubmitCancelGuard {
    fn drop(&mut self) {
        if !self.disarmed {
            self.cancelled.store(true, Ordering::Release);
            if let Some(c) = &self.ctx {
                c.cancel();
            }
        }
    }
}

type SubmitOutcome = Result<Option<(PreparedSubmit, StreamHandle, Vec<u32>)>, StructuredError>;

struct PendingStreamSubmit {
    submit_handle: JoinHandle<SubmitOutcome>,
    cancel_guard: SubmitCancelGuard,
    state: Arc<GatewayAppState>,
    tokenizer: Arc<BridgeTokenizer>,
    early_aborts: Arc<StdMutex<BoundedTtlMap<String, ()>>>,
    think_init: Arc<AtomicU8>,
    ctx: Option<Arc<ReqCtx>>,
    request_id: String,
    skip_special_tokens: bool,
    return_logprob: bool,
}

enum StreamingDriver {
    Submitting(Box<PendingStreamSubmit>),
    Running(StreamState),
    Done,
}

/// Direct streaming driver: returns immediately before `spawn_blocking(execute_submit)`
/// finishes (so HTTP 200 SSE headers & keepalives flush immediately on long prefills),
/// then transitions in-place to polling `StreamState::rx` with zero relay task or
/// extra `mpsc::channel` hop per token.
fn direct_streaming_response(pending: PendingStreamSubmit) -> BoxStream<pb::GenerateResponse> {
    Box::pin(stream::unfold(
        StreamingDriver::Submitting(Box::new(pending)),
        |mut driver| async move {
            loop {
                match driver {
                    StreamingDriver::Done => return None,
                    StreamingDriver::Running(mut s) => {
                        let item = next_stream_response(&mut s).await?;
                        return Some((item, StreamingDriver::Running(s)));
                    }
                    StreamingDriver::Submitting(mut p) => {
                        let submitted = (&mut p.submit_handle).await;
                        p.cancel_guard.disarmed = true;
                        let (prepared, handle, prefix_ids) = match submitted {
                            Ok(Ok(Some(v))) => v,
                            Ok(Ok(None)) => return None,
                            Ok(Err(err)) => {
                                let status = status_from(&err);
                                if let Some(c) = &p.ctx {
                                    c.set_stream_error(err.message.clone(), true);
                                    c.set_error(err);
                                }
                                return Some((Err(status), StreamingDriver::Done));
                            }
                            Err(join_err) => {
                                let msg = join_err.to_string();
                                if let Some(c) = &p.ctx {
                                    c.set_stream_error(msg.clone(), true);
                                }
                                return Some((Err(Status::internal(msg)), StreamingDriver::Done));
                            }
                        };

                        p.think_init.store(
                            if prepared.prompt_opens_think { 1 } else { 2 },
                            Ordering::Release,
                        );
                        MivScheduler::record_headers(p.ctx.as_deref(), &prepared);

                        let handle = Arc::new(handle);
                        if let Some(c) = &p.ctx {
                            if let Ok(mut sh) = c.stream_handle.lock() {
                                *sh = Some(handle.clone());
                            }
                            c.mark_submitted();
                            if c.cancelled.load(Ordering::Acquire) {
                                handle.cancel();
                                return None;
                            }
                        }
                        let was_early_aborted = p
                            .early_aborts
                            .lock()
                            .ok()
                            .is_some_and(|mut s| s.remove(&p.request_id).is_some());
                        if was_early_aborted {
                            handle.cancel();
                            return None;
                        }
                        let (tx, rx) = mpsc::unbounded_channel();
                        if !handle.start_push(tx) {
                            return Some((
                                Err(Status::internal("failed to start engine event pump")),
                                StreamingDriver::Done,
                            ));
                        }
                        if let Ok(mut m) = p.state.active_streams.lock() {
                            m.insert(p.request_id.clone(), handle.clone());
                        }
                        driver = StreamingDriver::Running(StreamState {
                            rx,
                            _handle: handle,
                            active: Arc::downgrade(&p.state),
                            tokenizer: p.tokenizer,
                            skip_special_tokens: p.skip_special_tokens,
                            return_logprob: p.return_logprob,
                            req_ctx: p.ctx,
                            request_id: p.request_id,
                            streaming: true,
                            prompt_tokens: u32::try_from(prepared.prompt_tokens_len)
                                .unwrap_or(u32::MAX),
                            completion: 0,
                            cached: 0,
                            prefix_ids,
                            utf8_hold_ids: Vec::new(),
                            utf8_hold_logprobs: Vec::new(),
                            pending_complete: None,
                            output: Vec::new(),
                            output_logprobs: Vec::new(),
                            l3_model_id: prepared.resolved_model_id,
                            l3_prompt_tokens: prepared.prompt_tokens,
                            l3_pregen_offset: prepared.pregen_checkpoint_offset,
                            l3_emitted_tokens: Vec::new(),
                            done: false,
                        });
                    }
                }
            }
        },
    ))
}

#[tonic::async_trait]
impl SglangScheduler for MivScheduler {
    type GenerateStream = BoxStream<pb::GenerateResponse>;
    type GetTokenizerStream = BoxStream<common::GetTokenizerChunk>;
    type SubscribeKvEventsStream = BoxStream<common::KvEventBatch>;

    async fn generate(&self, request: Request<pb::GenerateRequest>) -> Result<Response<Self::GenerateStream>, Status> {
        let state = self.state.upgrade().ok_or_else(|| Status::unavailable("gateway stopped"))?;
        let ctx = ctx_from_metadata(request.metadata());
        let req = request.into_inner();
        let sp = req.sampling_params.clone().unwrap_or_default();
        let explicit_constraint = sp
            .constraint
            .clone()
            .filter(|c| !constraint_is_empty(c))
            .or_else(|| {
                ctx.as_ref()
                    .and_then(|c| request_json_schema(&c.path, &c.json))
                    .map(Constraint::JsonSchema)
            });
        let tool_choice_constraint = if explicit_constraint.is_none() {
            ctx.as_ref().and_then(|c| {
                build_tool_choice_constraint(&c.path, &c.json, self.tool_parser.as_deref())
            })
        } else {
            None
        };
        let is_tool_choice_grammar =
            explicit_constraint.is_none() && tool_choice_constraint.is_some();
        let constraint = explicit_constraint.or(tool_choice_constraint);

        let schema_hint = match &constraint {
            Some(Constraint::JsonSchema(s)) => Some(s.clone()),
            _ => None,
        };
        let mut best_effort_json = false;
        let think_init = Arc::new(AtomicU8::new(0));
        let mut active_grammar_compiled = false;
        let grammar = match &constraint {
            None => None,
            Some(c) => {
                let st = state.clone();
                let model = self.model_id.clone();
                let c = c.clone();
                let ti = think_init.clone();
                let built = tokio::task::spawn_blocking(move || {
                    let env = st.grammar.get_or_build(&st.bridge, &model)?;
                    LlgConstraint::compile(env, &c, ti)
                })
                .await
                .map_err(|e| Status::internal(e.to_string()))?;
                match built {
                    Ok(g) => {
                        active_grammar_compiled = true;
                        Some(g.into_callbacks())
                    }
                    Err(msg) => {
                        if is_tool_choice_grammar {
                            None
                        } else {
                            let reject_policy =
                                state.bridge.server_config().strict_json_schema_policy == "reject";
                            if !reject_policy {
                                best_effort_json = true;
                                if let Some(c) = &ctx {
                                    if let Ok(mut h) = c.resp_headers.lock() {
                                        h.push((
                                            "x-miv-structured-output-mode",
                                            "best_effort_unconstrained".to_string(),
                                        ));
                                    }
                                }
                                None
                            } else {
                                if let Some(c) = &ctx {
                                    c.set_error(StructuredError {
                                        http_status: 400,
                                        error_type: "invalid_request_error".into(),
                                        error_code: "invalid_response_format".into(),
                                        error_param: "response_format".into(),
                                        message: msg.clone(),
                                        retry_after_1s: false,
                                    });
                                }
                                return Err(Status::invalid_argument(msg));
                            }
                        }
                    }
                }
            }
        };

        let has_explicit_constraint =
            schema_hint.is_some() || (!is_tool_choice_grammar && active_grammar_compiled);
        let mut chat = ctx.as_ref().and_then(|c| {
            ChatParams::from_request(
                &c.path,
                &c.headers,
                &c.body,
                &c.json,
                has_explicit_constraint,
                c.resolved_messages_json.as_deref(),
            )
        });
        if let Some(p) = &mut chat {
            p.best_effort_json = best_effort_json;
            p.schema_hint = schema_hint;
            p.return_logprobs = req.return_logprob;
            p.top_logprobs = req.top_logprobs_num.clamp(0, 20);
        }
        let has_constraint = has_explicit_constraint && !best_effort_json;
        let skip_special_tokens = sp.skip_special_tokens;
        let return_logprob = req.return_logprob;

        // Streaming path: start `execute_submit` on the blocking pool and return the
        // response stream immediately so SMG flushes HTTP 200 SSE headers and keepalives
        // can fire throughout long 100K+ prefills, without any relay task/channel hop.
        if req.stream {
            let sched_model = self.model_id.clone();
            let reasoning_parser = self.reasoning_parser.clone();
            let think_open_tag = self.think_open_tag.clone();
            let think_close_tag = self.think_close_tag.clone();
            let st_submit = state.clone();
            let ctx_submit = ctx.clone();
            let request_id = req.request_id.clone();
            let cancelled = ctx
                .as_ref()
                .map(|c| c.cancelled.clone())
                .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
            if let Some(p) = &mut chat {
                p.cancel_flag = Some(cancelled.clone());
            }
            let cancelled_bg = cancelled.clone();
            let submit_handle = tokio::task::spawn_blocking(move || {
                let res = MivScheduler::execute_submit(
                    &sched_model,
                    reasoning_parser.as_deref(),
                    &think_open_tag,
                    &think_close_tag,
                    &st_submit,
                    chat.as_ref(),
                    &req,
                    &sp,
                    ctx_submit.as_deref(),
                    has_constraint,
                    best_effort_json,
                    grammar.as_ref(),
                );
                match res {
                    Ok((prepared, handle, prefix_ids)) => {
                        if cancelled_bg.load(Ordering::Acquire) {
                            handle.cancel();
                            drop(handle);
                            Ok(None)
                        } else {
                            Ok(Some((prepared, handle, prefix_ids)))
                        }
                    }
                    Err(err) => Err(err),
                }
            });
            return Ok(Response::new(direct_streaming_response(PendingStreamSubmit {
                submit_handle,
                cancel_guard: SubmitCancelGuard {
                    cancelled,
                    ctx: ctx.clone(),
                    disarmed: false,
                },
                state,
                tokenizer: self.tokenizer.clone(),
                early_aborts: self.early_aborts.clone(),
                think_init,
                ctx,
                request_id,
                skip_special_tokens,
                return_logprob,
            })));
        }

        // Non-streaming (`!req.stream`): keep synchronous `submit_chat` error return
        // so HTTP 400 validation errors are returned directly with proper status codes.
        if let Some(p) = &mut chat {
            p.cancel_flag = ctx.as_ref().map(|c| c.cancelled.clone());
        }
        let st = state.clone();
        let sched_model = self.model_id.clone();
        let reasoning_parser = self.reasoning_parser.clone();
        let think_open_tag = self.think_open_tag.clone();
        let think_close_tag = self.think_close_tag.clone();
        let ctx2 = ctx.clone();
        let req2 = req.clone();
        let submitted = tokio::task::spawn_blocking(move || {
            MivScheduler::execute_submit(
                &sched_model,
                reasoning_parser.as_deref(),
                &think_open_tag,
                &think_close_tag,
                &st,
                chat.as_ref(),
                &req2,
                &sp,
                ctx2.as_deref(),
                has_constraint,
                best_effort_json,
                grammar.as_ref(),
            )
        })
        .await
        .map_err(|e| Status::internal(e.to_string()))?;

        let (prepared, handle, prefix_ids) = match submitted {
            Ok(v) => v,
            Err(err) => {
                let status = status_from(&err);
                if let Some(c) = &ctx {
                    c.set_error(err);
                }
                return Err(status);
            }
        };
        think_init.store(if prepared.prompt_opens_think { 1 } else { 2 }, Ordering::Release);
        Self::record_headers(ctx.as_deref(), &prepared);

        let handle = Arc::new(handle);
        if let Some(c) = &ctx {
            if let Ok(mut sh) = c.stream_handle.lock() {
                *sh = Some(handle.clone());
            }
            c.mark_submitted();
            if c.cancelled.load(Ordering::Acquire) {
                handle.cancel();
                return Err(Status::cancelled("request cancelled"));
            }
        }
        let (tx, rx) = mpsc::unbounded_channel();
        if !handle.start_push(tx) {
            return Err(Status::internal("failed to start engine event pump"));
        }
        if let Ok(mut m) = state.active_streams.lock() {
            m.insert(req.request_id.clone(), handle.clone());
        }
        let s = StreamState {
            rx,
            _handle: handle,
            active: Arc::downgrade(&state),
            tokenizer: self.tokenizer.clone(),
            skip_special_tokens,
            return_logprob,
            req_ctx: ctx,
            request_id: req.request_id,
            streaming: false,
            prompt_tokens: u32::try_from(prepared.prompt_tokens_len).unwrap_or(u32::MAX),
            completion: 0,
            cached: 0,
            prefix_ids,
            utf8_hold_ids: Vec::new(),
            utf8_hold_logprobs: Vec::new(),
            pending_complete: None,
            output: Vec::new(),
            output_logprobs: Vec::new(),
            l3_model_id: prepared.resolved_model_id,
            l3_prompt_tokens: prepared.prompt_tokens,
            l3_pregen_offset: prepared.pregen_checkpoint_offset,
            l3_emitted_tokens: Vec::new(),
            done: false,
        };
        Ok(Response::new(response_stream(s)))
    }

    async fn abort(&self, request: Request<pb::AbortRequest>) -> Result<Response<pb::AbortResponse>, Status> {
        let rid = request.into_inner().request_id;
        let handle = self
            .state
            .upgrade()
            .and_then(|st| st.active_streams.lock().ok().and_then(|m| m.get(&rid).cloned()));
        if let Some(h) = &handle {
            h.cancel();
        } else if let Ok(mut ea) = self.early_aborts.lock() {
            ea.insert(rid, ());
        }
        Ok(Response::new(pb::AbortResponse { success: true, message: String::new() }))
    }

    async fn health_check(&self, _: Request<pb::HealthCheckRequest>) -> Result<Response<pb::HealthCheckResponse>, Status> {
        Ok(Response::new(pb::HealthCheckResponse { healthy: true, message: String::new() }))
    }

    async fn embed(&self, _: Request<pb::EmbedRequest>) -> Result<Response<pb::EmbedResponse>, Status> {
        Err(Status::unimplemented("embeddings are served by the auxiliary service"))
    }
    async fn get_model_info(&self, _: Request<pb::GetModelInfoRequest>) -> Result<Response<pb::GetModelInfoResponse>, Status> {
        Err(Status::unimplemented("model metadata is registered in-process"))
    }
    async fn get_server_info(&self, _: Request<pb::GetServerInfoRequest>) -> Result<Response<pb::GetServerInfoResponse>, Status> {
        Err(Status::unimplemented("server info is served by /v1/server-info"))
    }
    async fn get_loads(&self, _: Request<pb::GetLoadsRequest>) -> Result<Response<pb::GetLoadsResponse>, Status> {
        Err(Status::unimplemented("load reporting is not used"))
    }
    async fn flush_cache(&self, _: Request<common::FlushCacheRequest>) -> Result<Response<common::FlushCacheResponse>, Status> {
        Err(Status::unimplemented("use /v1/cache/clear"))
    }
    async fn start_profile(&self, _: Request<common::StartProfileRequest>) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("profiling is not supported"))
    }
    async fn stop_profile(&self, _: Request<common::StopProfileRequest>) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("profiling is not supported"))
    }
    async fn get_tokenizer(&self, _: Request<common::GetTokenizerRequest>) -> Result<Response<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("tokenizer is registered in-process"))
    }
    async fn subscribe_kv_events(&self, _: Request<common::SubscribeKvEventsRequest>) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        Err(Status::unimplemented("kv events are not exported"))
    }
    async fn load_lo_ra_adapter(&self, _: Request<pb::LoadLoRaAdapterRequest>) -> Result<Response<pb::LoadLoRaAdapterResponse>, Status> {
        Err(Status::unimplemented("LoRA is configured at model load"))
    }
    async fn unload_lo_ra_adapter(&self, _: Request<pb::UnloadLoRaAdapterRequest>) -> Result<Response<pb::UnloadLoRaAdapterResponse>, Status> {
        Err(Status::unimplemented("LoRA is configured at model load"))
    }
    async fn list_loaded_lo_ra_adapters(&self, _: Request<pb::ListLoadedLoRaAdaptersRequest>) -> Result<Response<pb::ListLoadedLoRaAdaptersResponse>, Status> {
        Err(Status::unimplemented("LoRA is configured at model load"))
    }
}

/// Serves `svc` on in-memory duplex pipes and returns a channel dialing it.
fn inproc_channel(svc: MivScheduler) -> Result<(tonic::transport::Channel, JoinHandle<()>), String> {
    let (conn_tx, conn_rx) = mpsc::unbounded_channel::<tokio::io::DuplexStream>();
    let incoming = tokio_stream::wrappers::UnboundedReceiverStream::new(conn_rx).map(Ok::<_, io::Error>);
    let server = tokio::spawn(async move {
        let _ = tonic::transport::Server::builder()
            .add_service(
                SglangSchedulerServer::new(svc)
                    .max_decoding_message_size(64 * 1024 * 1024)
                    .max_encoding_message_size(64 * 1024 * 1024),
            )
            .serve_with_incoming(incoming)
            .await;
    });
    let connector = tower::service_fn(move |_: http::Uri| {
        let tx = conn_tx.clone();
        async move {
            let (client, server) = tokio::io::duplex(1 << 20);
            tx.send(server).map_err(|_| io::Error::other("in-process scheduler stopped"))?;
            Ok::<_, io::Error>(TokioIo::new(client))
        }
    });
    let channel = Endpoint::from_static("http://inproc.miv")
        .connect_with_connector_lazy(connector);
    Ok((channel, server))
}


struct Registered {
    instance_id: u64,
    url: String,
    tokenizer_id: String,
    tokenizer: Arc<BridgeTokenizer>,
    server: JoinHandle<()>,
}

/// Strips `<think>...</think>` (or alternate model reasoning tags) from a completed
/// generation, returning `(normal_text, reasoning_text)`.
pub(crate) fn strip_reasoning_output(text: &str, prompt_opens_think: bool) -> (String, String) {
    use smg::reasoning_parser::ReasoningParser as _;
    let mut parser = MivQwen3ReasoningParser::new_with_initial_state(prompt_opens_think);
    match parser.detect_and_parse_reasoning(text) {
        Ok(res) => (res.normal_text, res.reasoning_text),
        Err(_) => (text.to_string(), String::new()),
    }
}

/// smg app context + per-model in-process workers.
pub struct SmgPlane {
    ctx: Arc<AppContext>,
    models: tokio::sync::Mutex<HashMap<String, Registered>>,
}

fn map_reasoning_parser_name(raw: Option<&str>, has_parser: impl Fn(&str) -> bool) -> String {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return "miv_qwen3".to_string();
    };
    let candidate = match s {
        "muse" | "muse_glimmer" => "muse",
        "qwen3" | "qwen3_thinking" | "qwen" | "hermes" | "gemma4" | "gemma"
        | "minimax_m3" | "miv_qwen3" => "miv_qwen3",
        "deepseek-r1" | "deepseek_r1" => "deepseek_r1",
        "glm45" | "glm47" | "glm5" | "glm-5" => "glm45",
        "minimax" | "minimax_m2" => "minimax",
        "kimi" | "kimi_k2" => "kimi",
        "kimi_k25" | "kimi-k2.5" => "kimi_k25",
        "kimi_thinking" | "kimi-k2-thinking" => "kimi_thinking",
        "kimi_k3" | "kimi-k3" => "kimi_k3",
        "deepseek_v31" | "deepseek-v3.1" => "deepseek_v31",
        "deepseek_v4" | "deepseek-v4" => "deepseek_v4",
        "deepseek_v41" | "deepseek-v4.1" => "deepseek_v41",
        other => other,
    };
    if candidate == "miv_qwen3" || has_parser(candidate) {
        candidate.to_string()
    } else {
        "miv_qwen3".to_string()
    }
}

fn map_tool_parser_name(raw: Option<&str>, has_parser: impl Fn(&str) -> bool) -> String {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return "miv_qwen".to_string();
    };
    let candidate = match s {
        "muse" | "muse_glimmer" => "muse",
        "qwen3_coder" | "qwen25" | "qwen" | "qwen_xml" | "qwen_coder" | "hermes"
        | "json_tools" | "miv_qwen" => "miv_qwen",
        "deepseek_v3" | "deepseek" => "deepseek",
        "deepseek_v31" | "deepseek31" => "deepseek31",
        "deepseek_v32" | "deepseek32" => "deepseek32",
        "deepseek_v4" => "deepseek_v4",
        "deepseek_v41" => "deepseek_v41",
        "glm45" | "glm45_moe" | "glm4_moe" => "glm45_moe",
        "glm47" | "glm47_moe" | "glm5" | "glm-5" => "glm47_moe",
        "mistral" | "devstral" => "mistral",
        "minimax" | "minimax_m2" => "minimax_m2",
        "minimax_m3" => "minimax_m3",
        "kimi" | "kimi_k2" | "kimik2" => "kimik2",
        "kimi_k3" => "kimi_k3",
        "llama" | "llama3" | "llama3_json" => "llama",
        "pythonic" | "llama4" => "pythonic",
        other => other,
    };
    if candidate == "miv_qwen" || has_parser(candidate) {
        candidate.to_string()
    } else {
        "miv_qwen".to_string()
    }
}

impl SmgPlane {
    pub fn response_storage(&self) -> &Arc<dyn smg::smg_data_connector::ResponseStorage> {
        &self.ctx.response_storage
    }

    pub fn conversation_storage(&self) -> &dyn smg::smg_data_connector::ConversationStorage {
        self.ctx.conversation_storage.as_ref()
    }

    pub fn conversation_item_storage(&self) -> &dyn smg::smg_data_connector::ConversationItemStorage {
        self.ctx.conversation_item_storage.as_ref()
    }

    /// Builds the smg app (must run inside the Tokio runtime).
    pub async fn build(state: &Arc<GatewayAppState>) -> Result<(Arc<Self>, axum::Router), String> {
        let rc = RouterConfig::builder()
            .regular_mode(vec![])
            .grpc_connection()
            .memory_history()
            .disable_tokenizer_autoload(true)
            .disable_load_monitoring(true)
            .worker_overload_protection(false)
            .disable_retries()
            .circuit_breaker(false)
            .health_check_config(HealthCheckConfig { disable_health_check: true, ..Default::default() })
            .build()
            .map_err(|e| format!("smg router config: {e}"))?;
        let count = state.responses_store_count.clone();
        let bridge = state.bridge.clone();
        let ctx = Arc::new(
            AppContextBuilder::from_config(rc, 1800, None, None)
                .await
                .map_err(|e| format!("smg app context: {e}"))?
                .response_storage(Arc::new(BoundedResponseStorage::from_env_with_hook(
                    Arc::new(move |n| {
                        count.store(n, Ordering::Release);
                        bridge.set_responses_store_count(n);
                    }),
                )))
                .build()
                .map_err(|e| format!("smg app context build: {e}"))?,
        );
        if let Some(f) = &ctx.reasoning_parser_factory {
            f.registry()
                .register_parser("miv_qwen3", || Box::new(MivQwen3ReasoningParser::new()));
            f.registry()
                .register_parser("muse", || Box::new(MivMuseReasoningParser::new()));
        }
        if let Some(f) = &ctx.tool_parser_factory {
            f.registry()
                .register_parser("miv_qwen", || Box::new(MivQwenToolParser::new()));
            f.registry()
                .register_parser("muse", || Box::new(MivMuseToolParser::new()));
        }
        let gw = Arc::new(Gateway::new(ctx.worker_registry.clone()));
        let router = RouterFactory::create_router(&ctx)
            .await
            .map_err(|e| format!("smg router: {e}"))?;
        gw.register_router(router_ids::GRPC_REGULAR, Arc::from(router));
        let state = Arc::new(AppState {
            router: gw.clone(),
            context: ctx.clone(),
            admission_queue: None,
            gateway: Some(gw),
            mesh_handler: None,
            mesh_adapters: None,
            probe_state: smg::health::ProbeState::new(ctx.inflight_tracker.clone()),
        });
        let app = build_app(state, AuthConfig::new(None), AuthConfig::new(None), None, 256 << 20, vec!["x-request-id".into()], vec![])
            .map_err(|e| format!("smg app: {e}"))?;
        Ok((Arc::new(Self { ctx, models: tokio::sync::Mutex::new(HashMap::new()) }), app))
    }

    /// Aborts all in-process gRPC model tasks when the gateway stops.
    pub async fn shutdown(&self) {
        let mut models = self.models.lock().await;
        for (id, r) in models.drain() {
            self.ctx.worker_registry.remove_by_url(&r.url);
            self.ctx.policy_registry.on_worker_removed(&id);
            self.ctx.tokenizer_registry.remove(&r.tokenizer_id);
            r.server.abort();
        }
    }

    pub fn has_worker(&self, model_id: &str) -> bool {
        self.ctx.worker_registry.contains_model(model_id)
    }

    pub async fn tokenizer_for(&self, model_id: &str) -> Option<Arc<BridgeTokenizer>> {
        let models = self.models.lock().await;
        models.get(model_id).map(|r| r.tokenizer.clone())
    }

    /// Registers newly loaded models and removes unloaded ones.
    /// Returns `true` iff every loaded model is registered without error.
    pub async fn sync(&self, state: &Arc<GatewayAppState>, loaded: &[LoadedModelMetadata]) -> bool {
        let mut models = self.models.lock().await;
        let removed: Vec<String> = models
            .iter()
            .filter(|(id, r)| {
                let matching = loaded.iter().find(|m| &m.id == *id);
                match matching {
                    None => true,
                    Some(meta) => {
                        (meta.instance_id != 0
                            && r.instance_id != 0
                            && r.instance_id != meta.instance_id)
                            || !self.ctx.worker_registry.contains_model(id)
                    }
                }
            })
            .map(|(id, _)| id.clone())
            .collect();
        for id in removed {
            if let Some(r) = models.remove(&id) {
                self.ctx.worker_registry.remove_by_url(&r.url);
                self.ctx.policy_registry.on_worker_removed(&id);
                self.ctx.tokenizer_registry.remove(&r.tokenizer_id);
                r.server.abort();
            }
        }
        let added: Vec<&LoadedModelMetadata> = loaded.iter().filter(|m| !models.contains_key(&m.id)).collect();
        let mut all_ok = true;
        for meta in added {
            match self.register(state, meta).await {
                Ok(r) => {
                    models.insert(meta.id.clone(), r);
                }
                Err(e) => {
                    eprintln!("[miv-gateway] failed to register model '{}': {e}", meta.id);
                    all_ok = false;
                }
            }
        }
        all_ok
    }

    async fn register(&self, state: &Arc<GatewayAppState>, meta: &LoadedModelMetadata) -> Result<Registered, String> {
        let bridge = state.bridge.clone();
        let m = meta.clone();
        let tok = tokio::task::spawn_blocking(move || BridgeTokenizer::new(bridge, &m))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let tok = Arc::new(tok);
        let reg_tok = tok.clone();
        let sched_tok = tok.clone();
        let tokenizer_id = TokenizerRegistry::generate_id();
        let dyn_tok: Arc<dyn smg::llm_tokenizer::traits::Tokenizer> = tok;
        self.ctx
            .tokenizer_registry
            .load(&tokenizer_id, &meta.id, "miv-inproc", || async move { Ok::<_, String>(dyn_tok) })
            .await
            .map_err(|e| format!("tokenizer registration: {e:?}"))?;

        let (channel, server) = inproc_channel(MivScheduler {
            model_id: meta.id.clone(),
            tool_parser: meta.tool_parser.clone(),
            reasoning_parser: meta.reasoning_parser.clone(),
            think_open_tag: meta.think_open_tag.clone(),
            think_close_tag: meta.think_close_tag.clone(),
            state: Arc::downgrade(state),
            tokenizer: sched_tok,
            early_aborts: Arc::new(StdMutex::new(BoundedTtlMap::new(4096, Duration::from_secs(60)))),
        })?;
        let client = SglangSchedulerClient::from_channel_with_trace_injector(channel, Arc::new(CtxInjector));
        let mut card = ModelCard::new(meta.id.clone()).with_aliases(meta.aliases.clone());
        let rp = map_reasoning_parser_name(meta.reasoning_parser.as_deref(), |name| {
            self.ctx
                .reasoning_parser_factory
                .as_ref()
                .is_some_and(|f| f.registry().has_parser(name))
        });
        let tp = map_tool_parser_name(meta.tool_parser.as_deref(), |name| {
            self.ctx
                .tool_parser_factory
                .as_ref()
                .is_some_and(|f| f.registry().has_parser(name))
        });
        card = card.with_reasoning_parser(rp).with_tool_parser(tp);
        let url = format!("grpc://inproc/{}", meta.id);
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url.clone())
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .health_config(WorkerHealthConfig { disable_health_check: true, ..Default::default() })
                .backend_client(BackendClient::Grpc(GrpcClient::Sglang(client)))
                .model(card)
                .build(),
        );
        self.ctx.worker_registry.register_or_replace(worker.clone());
        self.ctx.policy_registry.on_worker_added(&meta.id, None);
        worker.set_completion_sink(Some(self.ctx.policy_registry.completion_sink()));
        Ok(Registered { instance_id: meta.instance_id, url, tokenizer_id, tokenizer: reg_tok, server })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use smg::{
        openai_protocol::common::{Function, Tool},
        reasoning_parser::ReasoningParser,
        tool_parser::{parsers::MistralParser, ToolParser},
    };

    fn make_tool(name: &str) -> Tool {
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: name.to_string(),
                description: None,
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {"path": {"type": "string"}}
                }),
                strict: None,
            },
        }
    }

    #[tokio::test]
    async fn qwen_xml_parser_handles_undeclared_namespaced_and_bare_windows_tool_calls() {
        // 1. Screenshot 1 exact reproduction: model emits `<tool_call><function=read_file>...`
        // while Windows Codex only declared `exec_command`. Must NOT strip `<tool_call>` and leak XML!
        let only_exec = vec![make_tool("exec_command")];
        let mut parser = MivQwenToolParser::new();
        let chunks = [
            "REA CLI ready:\n<tool_",
            "call>\n<function=read_file>\n<parameter=path>\nC:\\codex\\unraid_strings.txt\n</parameter>\n</function>\n</tool_call>",
        ];
        let mut normal = String::new();
        let mut call_name = None;
        let mut args = String::new();
        for ch in chunks {
            let r = parser.parse_incremental(ch, &only_exec).await.unwrap();
            normal.push_str(&r.normal_text);
            for c in r.calls {
                if c.name.is_some() {
                    call_name = c.name;
                }
                args.push_str(&c.parameters);
            }
        }
        normal.push_str(&parser.take_unstreamed_normal_text());
        assert_eq!(normal, "REA CLI ready:\n");
        assert_eq!(call_name.as_deref(), Some("read_file"));
        let parsed_args: Value = serde_json::from_str(&args).unwrap();
        assert_eq!(parsed_args["path"], r"C:\codex\unraid_strings.txt");

        // 2. Namespaced tool (`workspace.read_file`) matched by bare `<function=read_file>`
        let namespaced = vec![make_tool("workspace.read_file")];
        let mut parser2 = MivQwenToolParser::new();
        let r2 = parser2
            .parse_incremental(
                "<tool_call>\n<function=read_file>\n<parameter=path>C:\\codex\\unraid_strings.txt</parameter>\n</function>\n</tool_call>",
                &namespaced,
            )
            .await
            .unwrap();
        assert_eq!(r2.calls[0].name.as_deref(), Some("workspace.read_file"));

        // 3. Bare `<function=read_file>...</function>\n</tool_call>` without `<tool_call>` (heretic fine-tune)
        let mut parser3 = MivQwenToolParser::new();
        let bare = "<function=read_file>\n<parameter=path>\nC:\\codex\\unraid_strings.txt\n</parameter>\n</function>\n</tool_call>";
        let r3 = parser3.parse_incremental(bare, &only_exec).await.unwrap();
        assert!(r3.normal_text.is_empty());
        assert_eq!(r3.calls[0].name.as_deref(), Some("read_file"));
        let args3: String = r3.calls.iter().map(|c| c.parameters.as_str()).collect();
        let v3: Value = serde_json::from_str(&args3).unwrap();
        assert_eq!(v3["path"], r"C:\codex\unraid_strings.txt");

        let (norm_complete, complete_calls) = parser3
            .parse_complete_with_tools(bare, &only_exec)
            .await
            .unwrap();
        assert!(norm_complete.is_empty());
        assert_eq!(complete_calls.len(), 1);
        assert_eq!(complete_calls[0].function.name, "read_file");
    }

    #[tokio::test]
    async fn write_file_preserves_indentation_literal_closing_tags_and_union_string_coercion() {
        let tools = vec![Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "mcp__fs:write_file".to_string(),
                description: None,
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": ["string", "null"]},
                        "mode": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                        "flag": {"oneOf": [{"type": "null"}, {"type": "string"}]},
                        "content": {"type": ["string", "null"]}
                    }
                }),
                strict: None,
            },
        }];

        let code = "    if ok {\n        let a = \"</parameter>\";\n        let b = \"</tool_call>\";\n\t\tlet c = \"<parameter=x>1</parameter>\\n</function>\\n</tool_call>\";\n    }";
        let xml = format!(
            "<tool_call>\n<function=write_file>\n\
             <parameter=path>\nsrc/lib.rs\n</parameter>\n\
             <parameter=mode>007</parameter>\n\
             <parameter=flag>true</parameter>\n\
             <parameter=content>\n{code}\n</parameter>\n\
             </function>\n</tool_call>"
        );

        let parser = MivQwenToolParser::new();
        let (_, calls) = parser.parse_complete_with_tools(&xml, &tools).await.unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "mcp__fs:write_file");
        let v: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(v["mode"], Value::String("007".into()));
        assert_eq!(v["flag"], Value::String("true".into()));
        assert_eq!(v["content"], Value::String(code.into()));

        // Newline-less Qwen JSON with literal `</tool_call>` inside string + double-encoded args
        let json_call = r#"<tool_call>{"name":"write_file","arguments":"{\"path\":\"007\",\"content\":\"literal </tool_call> tag\"}"}</tool_call>"#;
        let jp = MivQwenToolParser::new();
        let (_, jcalls) = jp.parse_complete_with_tools(json_call, &tools).await.unwrap();
        assert_eq!(jcalls.len(), 1);
        assert_eq!(jcalls[0].function.name, "mcp__fs:write_file");
        let jv: Value = serde_json::from_str(&jcalls[0].function.arguments).unwrap();
        assert_eq!(jv["content"], "literal </tool_call> tag");

        // Hermes & Mistral Devstral fallbacks
        let hermes_out = "<|tool_call_start|>[write_file(path='a.py', mode='007')]<|tool_call_end|>";
        let (_, hcalls) = MivQwenToolParser::new()
            .parse_complete_with_tools(hermes_out, &tools)
            .await
            .unwrap();
        assert_eq!(hcalls.len(), 1);
        assert_eq!(hcalls[0].function.name, "mcp__fs:write_file");

        let mistral_p = MistralParser::new();
        let (_, mcalls1) = mistral_p
            .parse_complete_with_tools(r#"[TOOL_CALLS][{"name":"write_file","arguments":{"path":"x"}}]"#, &tools)
            .await
            .unwrap();
        assert_eq!(mcalls1.len(), 1);
        assert_eq!(mcalls1[0].function.name, "mcp__fs:write_file");
        let (_, mcalls2) = mistral_p
            .parse_complete_with_tools(r#"[TOOL_CALLS]write_file[ARGS]{"path":"y"}"#, &tools)
            .await
            .unwrap();
        assert_eq!(mcalls2.len(), 1);
        assert_eq!(mcalls2[0].function.name, "mcp__fs:write_file");
    }

    #[test]
    fn reasoning_decorator_preserves_pre_think_prose_and_closes_on_implicit_tool() {
        // 1. Pre-`<think>` prose/code block preservation (never discard `&text[..idx]`)
        let mut rp = MivQwen3ReasoningParser::new();
        let prose = "Example tag:\n```xml\n<think>demo</think>\n```\nDone.";
        let res = rp.detect_and_parse_reasoning(prose).unwrap();
        assert_eq!(res.reasoning_text, "");
        assert_eq!(res.normal_text, prose);

        // Streaming parity on pre-`<think>` prose
        let mut rps = MivQwen3ReasoningParser::new();
        let mut n_acc = String::new();
        let mut r_acc = String::new();
        for ch in ["Example tag:\n", "<th", "ink>demo</think>\nDone."] {
            let step = rps.parse_reasoning_streaming_incremental(ch).unwrap();
            n_acc.push_str(&step.normal_text);
            r_acc.push_str(&step.reasoning_text);
        }
        let fl = rps.flush().unwrap();
        n_acc.push_str(&fl.normal_text);
        r_acc.push_str(&fl.reasoning_text);
        assert_eq!(r_acc, "");
        assert_eq!(n_acc, "Example tag:\n<think>demo</think>\nDone.");

        // 2. Leading spaces before `<think>` preserved + subsequent `<think>` in answer kept literal
        let mut rp2 = MivQwen3ReasoningParser::new();
        let r2 = rp2
            .detect_and_parse_reasoning("  <mm:think>\nplan\n</mm:think>\nUse <think>x</think>.")
            .unwrap();
        assert_eq!(r2.reasoning_text, "plan");
        assert_eq!(r2.normal_text, "  Use <think>x</think>.");

        // 3. Gemma 4 `<|channel>thought\n...<channel|>` + stray leading `</think>` absorption
        let mut rp3 = MivQwen3ReasoningParser::new();
        let r3 = rp3
            .detect_and_parse_reasoning("<|channel>thought\ngemma plan\n<channel|>\nFinal")
            .unwrap();
        assert_eq!(r3.reasoning_text, "gemma plan");
        assert_eq!(r3.normal_text, "Final");

        let mut rp_stray = MivQwen3ReasoningParser::new();
        let r_stray = rp_stray.detect_and_parse_reasoning("  </think>\nClean answer").unwrap();
        assert_eq!(r_stray.reasoning_text, "");
        assert_eq!(r_stray.normal_text, "Clean answer");

        // 4. Implicit reasoning close on tool opener (#1392) without `</think>`
        let mut rp_tool = MivQwen3ReasoningParser::new();
        rp_tool.mark_reasoning_started();
        let mut nt = String::new();
        let mut rt = String::new();
        for ch in ["need to read file\n<tool_", "call>\n<function=read_file></function>\n</tool_call>"] {
            let step = rp_tool.parse_reasoning_streaming_incremental(ch).unwrap();
            nt.push_str(&step.normal_text);
            rt.push_str(&step.reasoning_text);
        }
        assert_eq!(rt.trim(), "need to read file");
        assert_eq!(nt, "<tool_call>\n<function=read_file></function>\n</tool_call>");

        // 5. UTF-8 multi-byte incomplete suffix detection
        assert_eq!(utf8_incomplete_suffix_len(&[0xE4]), 1);
        assert_eq!(utf8_incomplete_suffix_len(&[0xE4, 0xB8]), 2);
        assert_eq!(utf8_incomplete_suffix_len(&[0xE4, 0xB8, 0xAD]), 0);
        assert_eq!(utf8_incomplete_suffix_len("😀".as_bytes()), 0);
        assert_eq!(utf8_incomplete_suffix_len(&"😀".as_bytes()[..3]), 3);
    }

    #[test]
    fn reasoning_decorator_avoids_silent_gap_on_close_and_newline_chunks() {
        // 1. Standalone `\n</think>` + `\n\nAnswer` must never emit an empty transition round.
        let mut r1 = MivQwen3ReasoningParser::new();
        r1.mark_reasoning_started();
        let s1 = r1.parse_reasoning_streaming_incremental("thought").unwrap();
        assert_eq!(s1.reasoning_text, "thought");
        let s2 = r1.parse_reasoning_streaming_incremental("\n</think>").unwrap();
        assert_eq!(s2.reasoning_text, "\n");
        assert_eq!(s2.normal_text, "");
        let s3 = r1.parse_reasoning_streaming_incremental("\n\nAnswer").unwrap();
        assert_eq!(s3.normal_text, "Answer");

        // 2. Standalone `\n\n` chunk right after `</think>` trims cleanly without leaking a leading newline,
        //    and `\n</think>` emits the pre-close newline inside reasoning_text.
        let mut r2 = MivQwen3ReasoningParser::new();
        r2.mark_reasoning_started();
        let p1 = r2.parse_reasoning_streaming_incremental("thought").unwrap();
        assert_eq!(p1.reasoning_text, "thought");
        let p2 = r2.parse_reasoning_streaming_incremental("\n</think>").unwrap();
        assert_eq!(p2.reasoning_text, "\n");
        let p3 = r2.parse_reasoning_streaming_incremental("\n\n").unwrap();
        assert_eq!(p3.normal_text, "");
        let p4 = r2.parse_reasoning_streaming_incremental("Answer").unwrap();
        assert_eq!(p4.normal_text, "Answer");

        // 3. Same-chunk forced transition emits reasoning + stripped answer together.
        let mut r3 = MivQwen3ReasoningParser::new();
        r3.mark_reasoning_started();
        let f1 = r3
            .parse_reasoning_streaming_incremental("thought\n</think>\n\nAnswer")
            .unwrap();
        assert_eq!(f1.reasoning_text, "thought");
        assert_eq!(f1.normal_text, "Answer");
    }

    #[tokio::test]
    async fn miv_qwen_tool_parser_streams_write_file_string_params_incrementally() {
        let tools = vec![Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "write_file".to_string(),
                description: None,
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"}
                    }
                }),
                strict: None,
            },
        }];

        let mut parser = MivQwenToolParser::new();
        let payload = concat!(
            "<tool_call>\n<function=write_file>\n",
            "<parameter=path>\nsrc/main.rs\n</parameter>\n",
            "<parameter=content>\nfn main() {\n    println!(\"hi\");\n}\n</parameter>\n",
            "</function>\n</tool_call>"
        );
        let mut streamed_args = String::new();
        let mut delta_chunks_before_close = 0usize;
        let close_offset = payload.rfind("</parameter>").unwrap();
        let mut fed = 0usize;
        for ch in payload.as_bytes().chunks(5) {
            let s = std::str::from_utf8(ch).unwrap();
            fed += ch.len();
            let r = parser.parse_incremental(s, &tools).await.unwrap();
            for item in r.calls {
                if item.name.is_none() && !item.parameters.is_empty() && fed < close_offset {
                    delta_chunks_before_close += 1;
                }
                streamed_args.push_str(&item.parameters);
            }
        }
        assert!(
            delta_chunks_before_close >= 8,
            "MivQwenToolParser must stream XML string params incrementally, got {delta_chunks_before_close}"
        );
        let parsed: Value = serde_json::from_str(&streamed_args).unwrap();
        assert_eq!(parsed["path"], "src/main.rs");
        assert_eq!(parsed["content"], "fn main() {\n    println!(\"hi\");\n}");
    }

    #[test]
    fn reasoning_decorator_supports_gemma4_seed_and_thought_tags() {
        let cases = [
            ("<|channel>thought\nstep 1<channel|>Final answer", "step 1", "Final answer"),
            ("<seed:think>plan</seed:think>ok", "plan", "ok"),
            ("<thought>check</thought>done", "check", "done"),
        ];
        for (input, expected_reason, expected_normal) in cases {
            let mut parser = MivQwen3ReasoningParser::new();
            let res = parser.detect_and_parse_reasoning(input).unwrap();
            assert_eq!(res.reasoning_text, expected_reason, "input={input}");
            assert_eq!(res.normal_text, expected_normal, "input={input}");

            let mut inc = MivQwen3ReasoningParser::new();
            let mut got_r = String::new();
            let mut got_n = String::new();
            for ch in input.as_bytes().chunks(3) {
                let s = std::str::from_utf8(ch).unwrap();
                let out = inc.parse_reasoning_streaming_incremental(s).unwrap();
                got_r.push_str(&out.reasoning_text);
                got_n.push_str(&out.normal_text);
            }
            assert_eq!(got_r, expected_reason, "streaming input={input}");
            assert_eq!(got_n, expected_normal, "streaming input={input}");
        }
    }

    #[test]
    fn loaded_model_metadata_deserializes_instance_id_with_zero_default() {
        let with_id: LoadedModelMetadata =
            serde_json::from_str(r#"{"instance_id":42,"id":"qwen4"}"#).unwrap();
        assert_eq!(with_id.instance_id, 42);
        assert_eq!(with_id.id, "qwen4");

        let without_id: LoadedModelMetadata = serde_json::from_str(r#"{"id":"qwen4"}"#).unwrap();
        assert_eq!(without_id.instance_id, 0);
        assert_eq!(without_id.id, "qwen4");
    }

    #[tokio::test]
    async fn deepseek_v41_parsers_and_24_turn_parallel_tool_streaming() {
        let rf = smg::reasoning_parser::ParserFactory::new();
        let tf = smg::tool_parser::ParserFactory::new();
        assert_eq!(
            map_reasoning_parser_name(Some("deepseek_v41"), |n| rf.registry().has_parser(n)),
            "deepseek_v41"
        );
        assert_eq!(
            map_tool_parser_name(Some("deepseek_v41"), |n| tf.registry().has_parser(n)),
            "deepseek_v41"
        );

        let tools = vec![
            Tool {
                tool_type: "function".to_string(),
                function: Function {
                    name: "read_file".to_string(),
                    description: None,
                    parameters: serde_json::json!({"type": "object", "properties": {"path": {"type": "string"}}}),
                    strict: None,
                },
            },
            Tool {
                tool_type: "function".to_string(),
                function: Function {
                    name: "run_cmd".to_string(),
                    description: None,
                    parameters: serde_json::json!({"type": "object", "properties": {"cmd": {"type": "string"}, "timeout": {"type": "integer"}}}),
                    strict: None,
                },
            },
        ];

        for turn in 0..24 {
            let mut rp = rf
                .registry()
                .create_parser("deepseek_v41")
                .expect("deepseek_v41 reasoning parser");
            let mut tp = tf
                .registry()
                .create_parser("deepseek_v41")
                .expect("deepseek_v41 tool parser");

            let full_turn = format!(
                "<think>step {turn} reasoning</think>\n\n\
                 <｜DSML｜ calls>\n\
                 <｜DSML｜ invoke name=\"read_file\">\n\
                 <｜DSML｜ parameter name=\"path\" string=\"true\">file_{turn}.txt</｜DSML｜ parameter>\n\
                 </｜DSML｜ invoke>\n\
                 <｜DSML｜ invoke name=\"run_cmd\">\n\
                 <｜DSML｜ parameter name=\"cmd\" string=\"true\">echo {turn}</｜DSML｜ parameter>\n\
                 <｜DSML｜ parameter name=\"timeout\" string=\"false\">10</｜DSML｜ parameter>\n\
                 </｜DSML｜ invoke>\n\
                 </｜DSML｜ calls>"
            );
            let mut normal_stream = String::new();
            let mut reason_stream = String::new();
            let mut cursor = 0usize;
            while cursor < full_turn.len() {
                let mut end = (cursor + 7).min(full_turn.len());
                while end < full_turn.len() && !full_turn.is_char_boundary(end) {
                    end += 1;
                }
                let piece = &full_turn[cursor..end];
                let r = rp.parse_reasoning_streaming_incremental(piece).unwrap();
                reason_stream.push_str(&r.reasoning_text);
                normal_stream.push_str(&r.normal_text);
                cursor = end;
            }
            assert_eq!(reason_stream, format!("step {turn} reasoning"));
            assert!(normal_stream.contains("<｜DSML｜ calls>"));

            let parsed_tp = tp
                .parse_incremental(&normal_stream, &tools)
                .await
                .unwrap();
            let mut distinct_indices: std::collections::HashSet<usize> = parsed_tp
                .calls
                .iter()
                .map(|c| c.tool_index)
                .collect();
            if let Some(rest) = tp.get_unstreamed_tool_args() {
                for c in rest {
                    distinct_indices.insert(c.tool_index);
                }
            }
            let tool_names: Vec<&str> = parsed_tp
                .calls
                .iter()
                .filter_map(|c| c.name.as_deref())
                .collect();
            assert_eq!(distinct_indices.len(), 2, "turn {turn} expected 2 parallel DSML invokes");
            assert_eq!(tool_names, vec!["read_file", "run_cmd"], "turn {turn} tool names mismatch");
        }
    }

    #[tokio::test]
    async fn muse_channel_reasoning_and_atem_tool_streaming() {
        let rf = smg::reasoning_parser::ParserFactory::new();
        let tf = smg::tool_parser::ParserFactory::new();
        rf.registry().register_parser("muse", || Box::new(MivMuseReasoningParser::new()));
        tf.registry().register_parser("muse", || Box::new(MivMuseToolParser::new()));
        assert_eq!(
            map_reasoning_parser_name(Some("muse_glimmer"), |n| rf.registry().has_parser(n)),
            "muse"
        );
        assert_eq!(
            map_tool_parser_name(Some("muse"), |n| tf.registry().has_parser(n)),
            "muse"
        );

        let tools = vec![
            Tool {
                tool_type: "function".to_string(),
                function: Function {
                    name: "get_weather".to_string(),
                    description: None,
                    parameters: serde_json::json!({
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {"type": "integer"},
                            "metric": {"type": "boolean"}
                        }
                    }),
                    strict: None,
                },
            },
            Tool {
                tool_type: "function".to_string(),
                function: Function {
                    name: "calc".to_string(),
                    description: None,
                    parameters: serde_json::json!({
                        "type": "object",
                        "properties": {"expr": {"type": "string"}}
                    }),
                    strict: None,
                },
            },
        ];

        // 1. Standard leading `to=self` + `to=user` with 1-char streaming.
        let sample1 = " to=self<|message|>17*23=391<|eom|><|start|>assistant to=user<|message|>391<|eot|>";
        let mut rp = MivMuseReasoningParser::new();
        let mut r_acc = String::new();
        let mut n_acc = String::new();
        for ch in sample1.chars() {
            let mut b = [0u8; 4];
            let s = ch.encode_utf8(&mut b);
            let res = rp.parse_reasoning_streaming_incremental(s).unwrap();
            r_acc.push_str(&res.reasoning_text);
            n_acc.push_str(&res.normal_text);
        }
        let fl = rp.flush().unwrap();
        r_acc.push_str(&fl.reasoning_text);
        n_acc.push_str(&fl.normal_text);
        assert_eq!(r_acc, "17*23=391");
        assert_eq!(n_acc, "391");

        // 2. `to=self` + `to=commentary` + `to=user`.
        let mut rp2 = MivMuseReasoningParser::new();
        let r2 = rp2.detect_and_parse_reasoning(
            "<|start|>assistant to=self<|message|>plan<|eom|>\
             <|start|>assistant to=commentary<|message|>Checking...<|eom|>\
             <|start|>assistant to=user<|message|>Done!<|eot|>",
        ).unwrap();
        assert_eq!(r2.reasoning_text, "plan");
        assert_eq!(r2.normal_text, "Checking...Done!");

        // 3. Unclosed `to=self` followed by tool channel header + multi-invoke ATEM XML.
        let unclosed_with_hdr = " to=self<|message|>Need weather and math\
            <|start|>assistant to=get_weather<|message|>\
            <atem:function_calls>\n\
            <atem:invoke name=\"get_weather\">\n\
            <atem:parameter name=\"city\">Paris &amp; Lyon</atem:parameter>\n\
            <atem:parameter name=\"days\">3</atem:parameter>\n\
            <atem:parameter name=\"metric\">true</atem:parameter>\n\
            </atem:invoke>\n\
            <atem:invoke name=\"calc\">\n\
            <atem:parameter name=\"expr\">17*23</atem:parameter>\n\
            </atem:invoke>\n\
            </atem:function_calls><|eot|>";
        let mut rp3 = MivMuseReasoningParser::new();
        let r3 = rp3.detect_and_parse_reasoning(unclosed_with_hdr).unwrap();
        assert_eq!(r3.reasoning_text, "Need weather and math");
        assert!(r3.normal_text.contains("<atem:function_calls>"));

        let mut tp = MivMuseToolParser::new();
        let mut calls = Vec::new();
        let mut t_norm = String::new();
        for chunk in r3.normal_text.as_bytes().chunks(5) {
            let s = std::str::from_utf8(chunk).unwrap();
            let res = tp.parse_incremental(s, &tools).await.unwrap();
            t_norm.push_str(&res.normal_text);
            calls.extend(res.calls);
        }
        t_norm.push_str(&tp.take_unstreamed_normal_text());
        assert!(t_norm.trim().is_empty());
        let names: Vec<&str> = calls.iter().filter_map(|c| c.name.as_deref()).collect();
        assert_eq!(names, vec!["get_weather", "calc"]);
        let args0: serde_json::Value = serde_json::from_str(&calls[1].parameters).unwrap();
        assert_eq!(args0["city"], "Paris & Lyon");
        assert_eq!(args0["days"], 3);
        assert_eq!(args0["metric"], true);
        let args1: serde_json::Value = serde_json::from_str(&calls[3].parameters).unwrap();
        assert_eq!(args1["expr"], "17*23");

        // 4. Unclosed `to=self` followed directly by bare `<atem:function_calls>`.
        let mut rp4 = MivMuseReasoningParser::new();
        let r4 = rp4.detect_and_parse_reasoning(
            " to=self<|message|>think<atem:function_calls><atem:invoke name=\"calc\"><atem:parameter name=\"expr\">2+2</atem:parameter></atem:invoke></atem:function_calls>"
        ).unwrap();
        assert_eq!(r4.reasoning_text, "think");
        let (_, bare_calls) = MivMuseToolParser::new().parse_complete_with_tools(&r4.normal_text, &tools).await.unwrap();
        assert_eq!(bare_calls.len(), 1);
        assert_eq!(bare_calls[0].function.name, "calc");

        // 5. Streaming after mark_reasoning_started() strips leading ` to=self<|message|>`.
        let mut rp5 = MivMuseReasoningParser::new();
        rp5.mark_reasoning_started();
        let mut r5 = String::new();
        let mut n5 = String::new();
        for ch in [" to=", "self", "<|message|>", "plan", "<|eom|><|start|>assistant to=user<|message|>391"] {
            let step = rp5.parse_reasoning_streaming_incremental(ch).unwrap();
            r5.push_str(&step.reasoning_text);
            n5.push_str(&step.normal_text);
        }
        let f5 = rp5.flush().unwrap();
        r5.push_str(&f5.reasoning_text);
        n5.push_str(&f5.normal_text);
        assert_eq!(r5, "plan");
        assert_eq!(n5, "391");

        // 6. Direct ` to=user<|message|>391` after mark_reasoning_started() stays in normal.
        let mut rp6 = MivMuseReasoningParser::new();
        rp6.mark_reasoning_started();
        let s6 = rp6.parse_reasoning_streaming_incremental(" to=user<|message|>391").unwrap();
        let f6 = rp6.flush().unwrap();
        assert_eq!(format!("{}{}", s6.reasoning_text, f6.reasoning_text), "");
        assert_eq!(format!("{}{}", s6.normal_text, f6.normal_text), "391");

        // 7. Prefilled reasoning body without leading header still routes to reasoning.
        let mut rp7 = MivMuseReasoningParser::new();
        rp7.mark_reasoning_started();
        let s7 = rp7.parse_reasoning_streaming_incremental("We need to compute.<|eom|><|start|>assistant to=user<|message|>391").unwrap();
        let f7 = rp7.flush().unwrap();
        assert_eq!(format!("{}{}", s7.reasoning_text, f7.reasoning_text), "We need to compute.");
        assert_eq!(format!("{}{}", s7.normal_text, f7.normal_text), "391");

        // 8. Streaming tool call after mark_reasoning_started() strips header & preserves ATEM XML.
        let mut rp8 = MivMuseReasoningParser::new();
        rp8.mark_reasoning_started();
        let mut r8 = String::new();
        let mut n8 = String::new();
        for ch in [
            " to=self<|message|>",
            "Call weather.",
            "<|eom|><|start|>assistant to=get_weather<|message|>",
            "<atem:function_calls><atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Paris</atem:parameter></atem:invoke></atem:function_calls><|eot|>",
        ] {
            let step = rp8.parse_reasoning_streaming_incremental(ch).unwrap();
            r8.push_str(&step.reasoning_text);
            n8.push_str(&step.normal_text);
        }
        let f8 = rp8.flush().unwrap();
        r8.push_str(&f8.reasoning_text);
        n8.push_str(&f8.normal_text);
        assert_eq!(r8, "Call weather.");
        let (_, calls8) = MivMuseToolParser::new().parse_complete_with_tools(&n8, &tools).await.unwrap();
        assert_eq!(calls8.len(), 1);
        assert_eq!(calls8[0].function.name, "get_weather");
    }
}
