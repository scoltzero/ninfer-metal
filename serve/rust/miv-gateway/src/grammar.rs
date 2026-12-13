//! `llguidance` structured-output constraint exposed to C++ as `MivGrammarCallbacks`
//! (`SubmitRequest::grammar_constraint`), driving both single-token and
//! speculative-lookahead bitmask decoding.

use std::{
    collections::HashMap,
    ffi::c_void,
    sync::{
        atomic::{AtomicU8, Ordering},
        Arc, Mutex, RwLock,
    },
};

use base64::Engine as _;
use smg::{
    constrained_decoding::{build_parser_factory_from_token_bytes, new_sglang_constraint_matcher, Matcher, ParserFactory},
    smg_grpc_client::sglang_proto::sampling_params::Constraint,
};

use crate::ffi::{Bridge, MivGrammarCallbacks};

/// Per-model llguidance tokenizer environment, built once from the C++ vocab.
pub struct GrammarEnv {
    factory: ParserFactory,
    mask_words: usize,
    eos_ids: Vec<u32>,
    think_starts: Vec<u32>,
    think_ends: Vec<i32>,
    ws_mask: Vec<u32>,
    ws_tokens: Vec<bool>,
}

fn is_ascii_ws_only(bytes: &[u8]) -> bool {
    !bytes.is_empty() && bytes.iter().all(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
}

impl GrammarEnv {
    fn build(bridge: &Bridge, model_id: &str) -> Result<Self, String> {
        let vocab = bridge
            .export_model_vocab(model_id)
            .ok_or_else(|| format!("cannot export vocabulary for model '{model_id}'"))?;
        let mut words = vec![Vec::new(); vocab.vocab_size];
        let mut think_starts = Vec::new();
        let mut think_ends = Vec::new();
        let b64 = base64::engine::general_purpose::STANDARD;
        for t in vocab.tokens {
            let Ok(bytes) = b64.decode(t.bytes_b64.as_bytes()) else { continue };
            let id = t.id as usize;
            if id >= words.len() {
                words.resize(id + 1, Vec::new());
            }
            if matches!(
                bytes.as_slice(),
                b"<think>"
                    | b"<mm:think>"
                    | b"<think:opensource>"
                    | b"<|channel>"
                    | b"<seed:think>"
                    | b"<thought>"
                    | b"<|thought|>"
            ) {
                think_starts.push(t.id);
            }
            if matches!(
                bytes.as_slice(),
                b"</think>"
                    | b"</mm:think>"
                    | b"</think:opensource>"
                    | b"<|end_thought|>"
                    | b"<channel|>"
                    | b"</seed:think>"
                    | b"</thought>"
            ) {
                think_ends.push(t.id as i32);
            }
            words[id] = bytes;
        }
        let eos_ids: Vec<u32> = vocab
            .eos_token_ids
            .iter()
            .filter_map(|&e| u32::try_from(e).ok())
            .collect();
        let n_usize = words.len();
        let mask_words = n_usize.div_ceil(32);
        let mut ws_mask = vec![0u32; mask_words];
        let mut ws_tokens = vec![false; n_usize];
        for (i, w) in words.iter().enumerate() {
            if is_ascii_ws_only(w) && !eos_ids.contains(&(i as u32)) {
                ws_tokens[i] = true;
                ws_mask[i >> 5] |= 1 << (i & 31);
            }
        }
        let n = n_usize as u32;
        let primary_eos = eos_ids.first().copied().unwrap_or(n.saturating_sub(1));
        let factory = build_parser_factory_from_token_bytes(words, n, primary_eos)
            .map_err(|e| format!("llguidance init failed for '{model_id}': {e}"))?;
        Ok(Self {
            factory,
            mask_words,
            eos_ids,
            think_starts,
            think_ends,
            ws_mask,
            ws_tokens,
        })
    }

    #[inline]
    fn is_think_start(&self, tok: i32) -> bool {
        u32::try_from(tok).is_ok_and(|t| self.think_starts.contains(&t))
    }

    #[inline]
    fn is_think_end(&self, tok: i32) -> bool {
        self.think_ends.contains(&tok)
    }

    #[inline]
    fn is_ws_token(&self, tok: i32) -> bool {
        usize::try_from(tok).is_ok_and(|i| self.ws_tokens.get(i).copied().unwrap_or(false))
    }
}

/// Caches `GrammarEnv` per model id; cleared for unloaded models on sync.
#[derive(Default)]
pub struct GrammarEnvCache {
    envs: RwLock<HashMap<String, Arc<GrammarEnv>>>,
}

impl GrammarEnvCache {
    pub fn get_or_build(&self, bridge: &Bridge, model_id: &str) -> Result<Arc<GrammarEnv>, String> {
        if let Some(env) = self.envs.read().ok().and_then(|g| g.get(model_id).cloned()) {
            return Ok(env);
        }
        let env = Arc::new(GrammarEnv::build(bridge, model_id)?);
        if let Ok(mut g) = self.envs.write() {
            g.insert(model_id.to_string(), env.clone());
        }
        Ok(env)
    }

    pub fn retain(&self, loaded_ids: &[String]) {
        if let Ok(mut g) = self.envs.write() {
            g.retain(|k, _| loaded_ids.contains(k));
        }
    }
}

const MAX_PRE_ROOT_WS_TOKENS: u8 = 16;

#[derive(Clone, Copy)]
struct Cursor {
    in_thinking: bool,
    seen_any_token: bool,
    started_grammar: bool,
    ws_count: u8,
}

struct State {
    matcher: Matcher,
    /// `None` until the engine reports whether the prepared prompt opens `<think>`.
    in_thinking: Option<bool>,
    seen_any_token: bool,
    started_grammar: bool,
    ws_count: u8,
    terminated: bool,
}

pub struct LlgConstraint {
    env: Arc<GrammarEnv>,
    /// 0 = unknown, 1 = prompt opens `<think>`, 2 = it does not. Written by the
    /// scheduler right after submission (prompt is prepared inside C++).
    prompt_think: Arc<AtomicU8>,
    allow_leading_ws: bool,
    state: Mutex<State>,
}

impl LlgConstraint {
    /// Compiles `constraint`; returns an error for invalid schemas/regexes so
    /// the request fails with HTTP 400 before reaching the engine.
    pub fn compile(env: Arc<GrammarEnv>, constraint: &Constraint, prompt_think: Arc<AtomicU8>) -> Result<Self, String> {
        let matcher = new_sglang_constraint_matcher(&env.factory, constraint)
            .map_err(|e| format!("invalid structured output constraint: {e}"))?;
        if let Some(err) = matcher.get_error() {
            return Err(format!("invalid structured output constraint: {err}"));
        }
        let allow_leading_ws = matches!(constraint, Constraint::JsonSchema(_));
        Ok(Self {
            env,
            prompt_think,
            allow_leading_ws,
            state: Mutex::new(State {
                matcher,
                in_thinking: None,
                seen_any_token: false,
                started_grammar: false,
                ws_count: 0,
                terminated: false,
            }),
        })
    }

    pub fn into_callbacks(self) -> MivGrammarCallbacks {
        MivGrammarCallbacks {
            ctx: Box::into_raw(Box::new(self)) as *mut c_void,
            mask_words: Some(cb_mask_words),
            is_active: Some(cb_is_active),
            is_terminated: Some(cb_is_terminated),
            fill_lookahead_bitmasks: Some(cb_fill_lookahead_bitmasks),
            accept_committed: Some(cb_accept_committed),
            destroy: Some(cb_destroy),
        }
    }

    /// Current thinking state, latching the prompt result once it is known.
    fn thinking(&self, st: &mut State) -> bool {
        if st.in_thinking.is_none() {
            match self.prompt_think.load(Ordering::Acquire) {
                1 => st.in_thinking = Some(true),
                2 => st.in_thinking = Some(false),
                _ => return false,
            }
        }
        st.in_thinking == Some(true)
    }

    fn cursor(&self, st: &mut State) -> Cursor {
        Cursor {
            in_thinking: self.thinking(st),
            seen_any_token: st.seen_any_token,
            started_grammar: st.started_grammar,
            ws_count: st.ws_count,
        }
    }

    fn is_eos(&self, tok: i32) -> bool {
        u32::try_from(tok).is_ok_and(|t| self.env.eos_ids.contains(&t))
    }

    fn allow_eos(&self, row: &mut [u32]) {
        for &e in &self.env.eos_ids {
            if let Some(w) = row.get_mut((e >> 5) as usize) {
                *w |= 1 << (e & 31);
            }
        }
    }

    /// Writes the allowed-token mask for `m`'s current state. Returns false
    /// when the matcher is in an error state (row left unconstrained).
    fn fill_row(&self, m: &mut Matcher, cur: Cursor, row: &mut [u32]) -> bool {
        if m.is_stopped() {
            row.fill(0);
            self.allow_eos(row);
            return true;
        }
        let Ok(vob) = m.compute_mask() else {
            return false;
        };
        row.fill(0);
        let src = vob.as_slice();
        let n = src.len().min(row.len());
        row[..n].copy_from_slice(&src[..n]);
        // Allow `<think>` at token 0 even when `prompt_opens_think == false`.
        if !cur.seen_any_token {
            for &ts in &self.env.think_starts {
                if let Some(w) = row.get_mut((ts >> 5) as usize) {
                    *w |= 1 << (ts & 31);
                }
            }
        }
        // Allow separator whitespace (`\n`, `\r`, spaces) between `</think>` (or BOF)
        // and the root JSON `{`/`[` without advancing or failing `llguidance`.
        if !cur.started_grammar && self.allow_leading_ws && cur.ws_count < MAX_PRE_ROOT_WS_TOKENS {
            let wn = self.env.ws_mask.len().min(row.len());
            for (dst, &wm) in row[..wn].iter_mut().zip(&self.env.ws_mask[..wn]) {
                *dst |= wm;
            }
        }
        // llguidance only knows the primary EOS; mirror it to every model EOS id.
        if self.env.eos_ids.first().is_some_and(|&e| vob.is_allowed(e)) {
            self.allow_eos(row);
        }
        true
    }

    /// Advances thinking/matcher state by one token. Returns false when the
    /// token is rejected by the grammar (caller stops lookahead).
    fn advance(&self, m: &mut Matcher, cur: &mut Cursor, tok: i32) -> bool {
        if !cur.seen_any_token && !cur.in_thinking && self.env.is_think_start(tok) {
            cur.seen_any_token = true;
            cur.in_thinking = true;
            return true;
        }
        cur.seen_any_token = true;
        if cur.in_thinking {
            if self.env.is_think_end(tok) {
                cur.in_thinking = false;
                cur.ws_count = 0;
            }
            return true;
        }
        if !cur.started_grammar
            && self.allow_leading_ws
            && cur.ws_count < MAX_PRE_ROOT_WS_TOKENS
            && self.env.is_ws_token(tok)
        {
            cur.ws_count += 1;
            return true;
        }
        cur.started_grammar = true;
        u32::try_from(tok).is_ok_and(|t| !m.is_stopped() && m.consume_token(t).is_ok())
    }
}

fn this<'a>(ctx: *const c_void) -> Option<&'a LlgConstraint> {
    // SAFETY: ctx is the Box<LlgConstraint> created in into_callbacks, alive until destroy.
    (!ctx.is_null()).then(|| unsafe { &*(ctx as *const LlgConstraint) })
}

unsafe extern "C" fn cb_mask_words(ctx: *const c_void) -> usize {
    this(ctx).map_or(0, |c| c.env.mask_words)
}

unsafe extern "C" fn cb_is_active(ctx: *const c_void) -> bool {
    this(ctx)
        .and_then(|c| c.state.lock().ok().map(|mut s| !c.thinking(&mut s) && !s.terminated))
        .unwrap_or(false)
}

unsafe extern "C" fn cb_is_terminated(ctx: *const c_void) -> bool {
    this(ctx)
        .and_then(|c| c.state.lock().ok().map(|s| s.terminated))
        .unwrap_or(true)
}

/// Row 0 is the mask for the next token at the committed state; row `i+1` is
/// the mask after tentatively accepting `draft[..=i]`. Draft tokens are applied
/// to a deep clone only, so uncommitted lookahead never leaks into the
/// committed matcher. Rows beyond a grammar-rejected or EOS draft token are
/// unreachable and left unconstrained (inactive bit cleared).
unsafe extern "C" fn cb_fill_lookahead_bitmasks(
    ctx: *mut c_void,
    draft: *const i32,
    draft_len: usize,
    out_words: *mut u32,
    out_words_len: usize,
    out_active: *mut u32,
) {
    if out_active.is_null() {
        return;
    }
    unsafe { *out_active = 0 };
    let Some(c) = this(ctx) else { return };
    let words = c.env.mask_words;
    let rows = (draft_len + 1).min(32);
    if out_words.is_null() || words == 0 || out_words_len < rows * words {
        return;
    }
    let draft = if draft.is_null() || draft_len == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(draft, draft_len) }
    };
    let out = unsafe { std::slice::from_raw_parts_mut(out_words, rows * words) };
    let Ok(mut st) = c.state.lock() else { return };
    if st.terminated {
        return;
    }
    let mut cur = c.cursor(&mut st);

    let mut active = 0u32;
    if draft.is_empty() {
        if !cur.in_thinking && c.fill_row(&mut st.matcher, cur, &mut out[..words]) {
            active = 1;
        }
        unsafe { *out_active = active };
        return;
    }

    let mut m = st.matcher.deep_clone();
    drop(st);
    for (i, row) in out.chunks_exact_mut(words).enumerate() {
        if !cur.in_thinking {
            if !c.fill_row(&mut m, cur, row) {
                break;
            }
            active |= 1 << i;
        }
        let Some(&tok) = draft.get(i) else { break };
        if c.is_eos(tok) || !c.advance(&mut m, &mut cur, tok) {
            break;
        }
    }
    unsafe { *out_active = active };
}

unsafe extern "C" fn cb_accept_committed(ctx: *mut c_void, toks: *const i32, len: usize) {
    let Some(c) = this(ctx) else { return };
    if toks.is_null() || len == 0 {
        return;
    }
    let toks = unsafe { std::slice::from_raw_parts(toks, len) };
    let Ok(mut guard) = c.state.lock() else { return };
    let st = &mut *guard;
    let mut cur = c.cursor(st);
    for &tok in toks {
        if st.terminated {
            break;
        }
        if c.is_eos(tok) {
            st.terminated = true;
            break;
        }
        // A grammar-rejected committed token can only come from a forced token
        // (thinking-budget close); the matcher then stays in error and stops masking.
        let _ = c.advance(&mut st.matcher, &mut cur, tok);
    }
    if st.in_thinking.is_some() {
        st.in_thinking = Some(cur.in_thinking);
    }
    st.seen_any_token = cur.seen_any_token;
    st.started_grammar = cur.started_grammar;
    st.ws_count = cur.ws_count;
}

unsafe extern "C" fn cb_destroy(ctx: *mut c_void) {
    if !ctx.is_null() {
        drop(unsafe { Box::from_raw(ctx as *mut LlgConstraint) });
    }
}
