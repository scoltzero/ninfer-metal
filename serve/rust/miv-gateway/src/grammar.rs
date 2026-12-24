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
    constrained_decoding::{
        build_parser_factory_from_token_bytes, new_sglang_constraint_matcher,
        toktrie::TokTrie, Matcher, ParserFactory,
    },
    smg_grpc_client::sglang_proto::sampling_params::Constraint,
};

use crate::{
    ffi::{Bridge, MivGrammarCallbacks},
    inference::MESSAGES_PATH,
};

type BpeEncoder = Arc<dyn Fn(&str) -> Option<Vec<i32>> + Send + Sync>;

/// Per-model llguidance tokenizer environment, built once from the C++ vocab.
pub struct GrammarEnv {
    factory: ParserFactory,
    encoder: Option<BpeEncoder>,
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
    fn build(bridge: &Arc<Bridge>, model_id: &str) -> Result<Self, String> {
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
        let enc_bridge = bridge.clone();
        let enc_model = model_id.to_string();
        let encoder: BpeEncoder =
            Arc::new(move |text: &str| enc_bridge.encode_text(&enc_model, text, false));
        Ok(Self {
            factory,
            encoder: Some(encoder),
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
    pub fn get_or_build(&self, bridge: &Arc<Bridge>, model_id: &str) -> Result<Arc<GrammarEnv>, String> {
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
        let allow_leading_ws = matches!(
            constraint,
            Constraint::JsonSchema(_) | Constraint::EbnfGrammar(_)
        );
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
            compute_forced_tokens: Some(cb_compute_forced_tokens),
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

unsafe extern "C" fn cb_compute_forced_tokens(
    ctx: *mut c_void,
    out_tokens: *mut u32,
    max_tokens: usize,
) -> usize {
    if out_tokens.is_null() || max_tokens == 0 {
        return 0;
    }
    let Some(c) = this(ctx) else { return 0 };
    let Ok(mut st) = c.state.lock() else { return 0 };
    if st.terminated || c.thinking(&mut st) || st.matcher.is_stopped() || st.matcher.is_error() {
        return 0;
    }
    // Row 0 still allows `<think>` before any token or leading whitespace before
    // the grammar root; do not skip draft until the grammar itself owns row 0.
    if !st.started_grammar && (!st.seen_any_token || c.allow_leading_ws) {
        return 0;
    }
    // Do NOT call compute_ff_bytes() on committed st.matcher (mutates parser cache).
    // Clone first, extract forced bytes, tokenize with marker support, and validate
    // every candidate token with try_consume_tokens() against the grammar state.
    let mut m = st.matcher.deep_clone();
    drop(st);
    let ff_bytes = m.compute_ff_bytes();
    if ff_bytes.is_empty() {
        return 0;
    }
    let Ok(tok_env) = m.tok_env() else { return 0 };
    let trie = tok_env.tok_trie();
    let toks: Vec<u32> = if let Some(encode) = &c.env.encoder {
        if !ff_bytes.contains(&TokTrie::SPECIAL_TOKEN_MARKER) {
            if let Ok(text) = std::str::from_utf8(&ff_bytes) {
                let bpe = encode(text).and_then(|ids| {
                    let vocab_n = trie.vocab_size() as u32;
                    let converted: Vec<u32> = ids
                        .into_iter()
                        .map(|id| u32::try_from(id).ok().filter(|&u| u < vocab_n))
                        .collect::<Option<Vec<_>>>()?;
                    (trie.decode_raw(&converted) == ff_bytes).then_some(converted)
                });
                bpe.unwrap_or_else(|| tok_env.tokenize_bytes_marker(&ff_bytes).0)
            } else {
                tok_env.tokenize_bytes_marker(&ff_bytes).0
            }
        } else {
            tok_env.tokenize_bytes_marker(&ff_bytes).0
        }
    } else {
        tok_env.tokenize_bytes_marker(&ff_bytes).0
    };
    if toks.is_empty() {
        return 0;
    }
    let mut candidate = Vec::with_capacity(toks.len().min(max_tokens));
    let mut truncated_by_max = false;
    let mut stopped_at_eos = false;
    for &tok in &toks {
        if c.env.eos_ids.contains(&tok) {
            stopped_at_eos = true;
            break;
        }
        if candidate.len() >= max_tokens {
            truncated_by_max = true;
            break;
        }
        candidate.push(tok);
    }
    if candidate.is_empty() {
        return 0;
    }
    let mut valid_n = m.try_consume_tokens(&candidate).unwrap_or(0);
    if valid_n == 0 {
        return 0;
    }
    // Avoid emitting a trailing forced token whose bytes are a proper prefix of
    // a longer vocab token (e.g., `"` when the model's BPE prefers `":` or `",`).
    if !truncated_by_max && !stopped_at_eos && valid_n == candidate.len() && !m.is_stopped() {
        let last_bytes = trie.token(candidate[valid_n - 1]);
        if !last_bytes.is_empty()
            && trie
                .child_at_bytes(trie.root(), last_bytes)
                .is_some_and(|node| node.subtree_size() > 1)
        {
            valid_n -= 1;
        }
    }
    if valid_n == 0 {
        return 0;
    }
    let out = unsafe { std::slice::from_raw_parts_mut(out_tokens, max_tokens) };
    out[..valid_n].copy_from_slice(&candidate[..valid_n]);
    valid_n
}

unsafe extern "C" fn cb_destroy(ctx: *mut c_void) {
    if !ctx.is_null() {
        drop(unsafe { Box::from_raw(ctx as *mut LlgConstraint) });
    }
}

struct DeclaredTool {
    name: String,
    schema: serde_json::Value,
}

fn sanitize_parameters_schema(raw: Option<&serde_json::Value>) -> serde_json::Value {
    match raw {
        Some(serde_json::Value::Object(map)) if !map.is_empty() => {
            serde_json::Value::Object(map.clone())
        }
        _ => serde_json::json!({"type": "object"}),
    }
}

fn extract_declared_tools(json: &serde_json::Value) -> Vec<DeclaredTool> {
    let Some(arr) = json.get("tools").and_then(serde_json::Value::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(obj) = item.as_object() else { continue };
        // OpenAI Chat: {"type":"function","function":{"name":...,"parameters":...}}
        if let Some(func) = obj.get("function").and_then(serde_json::Value::as_object) {
            if let Some(name) = func.get("name").and_then(serde_json::Value::as_str) {
                if !name.is_empty() {
                    out.push(DeclaredTool {
                        name: name.to_string(),
                        schema: sanitize_parameters_schema(func.get("parameters")),
                    });
                }
            }
            continue;
        }
        // OpenAI Responses: {"type":"function","name":...,"parameters":...}
        if obj.get("type").and_then(serde_json::Value::as_str) == Some("function") {
            if let Some(name) = obj.get("name").and_then(serde_json::Value::as_str) {
                if !name.is_empty() {
                    out.push(DeclaredTool {
                        name: name.to_string(),
                        schema: sanitize_parameters_schema(obj.get("parameters")),
                    });
                }
            }
            continue;
        }
        // Anthropic Messages: {"name":...,"input_schema":...}
        if let Some(name) = obj.get("name").and_then(serde_json::Value::as_str) {
            if !name.is_empty() && obj.contains_key("input_schema") {
                out.push(DeclaredTool {
                    name: name.to_string(),
                    schema: sanitize_parameters_schema(obj.get("input_schema")),
                });
            }
        }
    }
    out
}

fn parse_allowed_tool_names(path: &str, tc: &serde_json::Value, declared: &[DeclaredTool]) -> Option<Vec<String>> {
    if let Some(s) = tc.as_str() {
        return match s {
            "required" => Some(declared.iter().map(|t| t.name.clone()).collect()),
            _ => None,
        };
    }
    let obj = tc.as_object()?;
    let ttype = obj.get("type").and_then(serde_json::Value::as_str).unwrap_or("");
    if path.starts_with(MESSAGES_PATH) {
        return match ttype {
            "any" => Some(declared.iter().map(|t| t.name.clone()).collect()),
            "tool" => obj
                .get("name")
                .and_then(serde_json::Value::as_str)
                .map(|n| vec![n.to_string()]),
            _ => None,
        };
    }
    match ttype {
        "required" | "any" => Some(declared.iter().map(|t| t.name.clone()).collect()),
        "function" => {
            let name = obj
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(serde_json::Value::as_str)
                .or_else(|| obj.get("name").and_then(serde_json::Value::as_str))?;
            Some(vec![name.to_string()])
        }
        "tool" => obj
            .get("name")
            .and_then(serde_json::Value::as_str)
            .map(|n| vec![n.to_string()]),
        "allowed_tools" => {
            let mode = obj.get("mode").and_then(serde_json::Value::as_str).unwrap_or("auto");
            if mode != "required" {
                return None;
            }
            let tools = obj.get("tools").and_then(serde_json::Value::as_array)?;
            let mut names = Vec::with_capacity(tools.len());
            for item in tools {
                if let Some(n) = item
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(serde_json::Value::as_str)
                    .or_else(|| item.get("name").and_then(serde_json::Value::as_str))
                {
                    names.push(n.to_string());
                }
            }
            (!names.is_empty()).then_some(names)
        }
        _ => None,
    }
}

fn lark_quote(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string())
}

/// Builds an `llguidance` Lark constraint enforcing `tool_choice` (`"required"`,
/// Anthropic `{"type":"any"}`, or a pinned tool/function name) when the active
/// model uses a Qwen/Hermes tool syntax and no explicit `response_format`
/// constraint is set. Returns `None` for `"auto"`, `"none"`, empty `tools`,
/// or non-Qwen/Hermes tool dialects.
pub fn build_tool_choice_constraint(
    path: &str,
    json: &serde_json::Value,
    tool_parser: Option<&str>,
) -> Option<Constraint> {
    let tc = json.get("tool_choice")?;
    if tc.is_null() {
        return None;
    }
    let declared = extract_declared_tools(json);
    if declared.is_empty() {
        return None;
    }
    let allowed_names = parse_allowed_tool_names(path, tc, &declared)?;
    let allowed: Vec<&DeclaredTool> = declared
        .iter()
        .filter(|t| allowed_names.iter().any(|n| n == &t.name))
        .collect();
    if allowed.is_empty() {
        return None;
    }

    match tool_parser {
        Some("deepseek_v41") => {
            let invoke_alts: Vec<String> = allowed
                .iter()
                .map(|t| lark_quote(&format!("<｜DSML｜ invoke name=\"{}\">", t.name)))
                .collect();
            let lark = format!(
                "start: WS calls_block WS\n\
                 calls_block: \"<｜DSML｜ calls>\" WS invoke_call+ \"</｜DSML｜ calls>\"\n\
                 invoke_call: invoke_open WS param* \"</｜DSML｜ invoke>\" WS\n\
                 invoke_open: {}\n\
                 param: param_open param_val WS\n\
                 param_open: \"<｜DSML｜ parameter name=\\\"\" PARAM_NAME \"\\\" \" param_bool\n\
                 param_bool: \"string=\\\"true\\\">\" | \"string=\\\"false\\\">\"\n\
                 param_val[suffix=\"</｜DSML｜ parameter>\", lazy]: /.*/s\n\
                 PARAM_NAME: /[A-Za-z0-9_.\\-]+/\n\
                 WS: /[ \\t\\r\\n]*/\n",
                invoke_alts.join(" | ")
            );
            Some(Constraint::EbnfGrammar(lark))
        }
        Some("qwen3_coder") => {
            let fn_alts: Vec<String> = allowed
                .iter()
                .map(|t| lark_quote(&format!("<function={}>", t.name)))
                .collect();
            let lark = format!(
                "start: WS call+\n\
                 call: \"<tool_call>\" WS fn_call WS \"</tool_call>\" WS\n\
                 fn_call: fn_open WS param* \"</function>\"\n\
                 fn_open: {}\n\
                 param: param_open param_val WS\n\
                 param_open: \"<parameter=\" PARAM_NAME \">\"\n\
                 param_val[suffix=\"</parameter>\", lazy]: /.*/s\n\
                 PARAM_NAME: /[A-Za-z0-9_.\\-]+/\n\
                 WS: /[ \\t\\r\\n]*/\n",
                fn_alts.join(" | ")
            );
            Some(Constraint::EbnfGrammar(lark))
        }
        Some("qwen25") | Some("hermes") | Some("miv_qwen") | None => {
            let (open_tag, close_tag) = if tool_parser == Some("hermes") {
                ("<|tool_call_start|>", "<|tool_call_end|>")
            } else {
                ("<tool_call>", "</tool_call>")
            };
            let call_schemas: Vec<serde_json::Value> = allowed
                .iter()
                .map(|t| {
                    serde_json::json!({
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "const": t.name},
                            "arguments": t.schema,
                        },
                        "required": ["name", "arguments"],
                        "additionalProperties": false,
                    })
                })
                .collect();
            let schema = if call_schemas.len() == 1 {
                call_schemas.into_iter().next()?
            } else {
                serde_json::json!({"anyOf": call_schemas})
            };
            let schema_line = serde_json::to_string(&schema).ok()?;
            let lark = format!(
                "start: WS call+\n\
                 call: {} WS call_json WS {} WS\n\
                 call_json: %json {}\n\
                 WS: /[ \\t\\r\\n]*/\n",
                lark_quote(open_tag),
                lark_quote(close_tag),
                schema_line
            );
            Some(Constraint::EbnfGrammar(lark))
        }
        // Specialized non-Qwen formats keep native template/sampling behavior.
        Some(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::CHAT_PATH;

    fn test_factory() -> ParserFactory {
        // Minimal byte-level vocab covering ASCII printable characters + whitespace + EOS.
        let mut words: Vec<Vec<u8>> = (0u8..=127u8).map(|b| vec![b]).collect();
        let eos_id = words.len() as u32;
        words.push(b"<|im_end|>".to_vec());
        let vocab_size = words.len() as u32;
        build_parser_factory_from_token_bytes(words, vocab_size, eos_id).expect("factory")
    }

    fn accepts_text_eos(
        factory: &ParserFactory,
        eos_id: u32,
        constraint: &Constraint,
        text: &str,
    ) -> bool {
        let Ok(mut matcher) = new_sglang_constraint_matcher(factory, constraint) else {
            return false;
        };
        if matcher.get_error().is_some() {
            return false;
        }
        for &b in text.as_bytes() {
            let tok = u32::from(b);
            let Ok(vob) = matcher.compute_mask() else {
                return false;
            };
            if !vob.is_allowed(tok) {
                return false;
            }
            if matcher.consume_token(tok).is_err() {
                return false;
            }
        }
        matcher
            .compute_mask()
            .is_ok_and(|vob| vob.is_allowed(eos_id))
    }

    fn accepts_text(factory: &ParserFactory, constraint: &Constraint, text: &str) -> bool {
        accepts_text_eos(factory, 128, constraint, text)
    }

    fn utf8_test_factory() -> ParserFactory {
        let mut words: Vec<Vec<u8>> = (0u8..=255u8).map(|b| vec![b]).collect();
        let eos_id = words.len() as u32;
        words.push("<｜end▁of▁sentence｜>".as_bytes().to_vec());
        let vocab_size = words.len() as u32;
        build_parser_factory_from_token_bytes(words, vocab_size, eos_id).expect("utf8 factory")
    }

    #[test]
    fn tool_choice_constraint_respects_mode_and_dialect() {
        let body_auto = serde_json::json!({
            "tools": [{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}],
            "tool_choice": "auto"
        });
        assert!(build_tool_choice_constraint(CHAT_PATH, &body_auto, Some("qwen25")).is_none());

        let body_req = serde_json::json!({
            "tools": [
                {"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}},
                {"type":"function","function":{"name":"write_file","parameters":{"type":"object","properties":{"code":{"type":"string"}},"required":["code"]}}}
            ],
            "tool_choice": {"type": "function", "function": {"name": "write_file"}}
        });

        let factory = test_factory();
        let json_c = build_tool_choice_constraint(CHAT_PATH, &body_req, Some("qwen25")).expect("qwen25 constraint");
        assert!(accepts_text(
            &factory,
            &json_c,
            "<tool_call>\n{\"name\": \"write_file\", \"arguments\": {\"code\": \"x\"}}\n</tool_call>"
        ));
        assert!(!accepts_text(&factory, &json_c, "Sure, I can help with that."));
        assert!(!accepts_text(
            &factory,
            &json_c,
            "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"/tmp/a\"}}\n</tool_call>"
        ));

        let xml_c = build_tool_choice_constraint(CHAT_PATH, &body_req, Some("qwen3_coder")).expect("qwen3_coder constraint");
        assert!(accepts_text(
            &factory,
            &xml_c,
            "<tool_call>\n<function=write_file>\n<parameter=code>if a < b {}</parameter>\n</function>\n</tool_call>"
        ));
        assert!(!accepts_text(&factory, &xml_c, "Plain answer without tool"));
        assert!(!accepts_text(
            &factory,
            &xml_c,
            "<tool_call>\n<function=read_file>\n<parameter=path>/tmp/a</parameter>\n</function>\n</tool_call>"
        ));

        let anth_any = serde_json::json!({
            "tools": [{"name":"ping","input_schema":{"type":"object"}}],
            "tool_choice": {"type": "any"}
        });
        assert!(build_tool_choice_constraint(MESSAGES_PATH, &anth_any, Some("qwen25")).is_some());
        assert!(build_tool_choice_constraint(CHAT_PATH, &body_req, Some("mistral")).is_none());

        let utf8_factory = utf8_test_factory();
        let dsv41_c = build_tool_choice_constraint(CHAT_PATH, &body_req, Some("deepseek_v41"))
            .expect("deepseek_v41 constraint");
        assert!(accepts_text_eos(
            &utf8_factory,
            256,
            &dsv41_c,
            "<｜DSML｜ calls>\n\
             <｜DSML｜ invoke name=\"write_file\">\n\
             <｜DSML｜ parameter name=\"code\" string=\"true\">print(1)</｜DSML｜ parameter>\n\
             </｜DSML｜ invoke>\n\
             </｜DSML｜ calls>"
        ));
        assert!(!accepts_text_eos(&utf8_factory, 256, &dsv41_c, "Plain answer without tool"));
        assert!(!accepts_text_eos(
            &utf8_factory,
            256,
            &dsv41_c,
            "<｜DSML｜ calls>\n\
             <｜DSML｜ invoke name=\"read_file\">\n\
             <｜DSML｜ parameter name=\"path\" string=\"true\">/tmp/a</｜DSML｜ parameter>\n\
             </｜DSML｜ invoke>\n\
             </｜DSML｜ calls>"
        ));
    }

    #[test]
    fn compute_forced_tokens_extracts_structural_runs_without_mutation() {
        let factory = test_factory();
        let env = Arc::new(GrammarEnv {
            factory,
            encoder: None,
            mask_words: 129usize.div_ceil(32),
            eos_ids: vec![128],
            think_starts: Vec::new(),
            think_ends: Vec::new(),
            ws_mask: vec![0; 129usize.div_ceil(32)],
            ws_tokens: vec![false; 129],
        });

        let schema = serde_json::json!({
            "type": "object",
            "properties": {"status": {"type": "string"}},
            "required": ["status"],
            "additionalProperties": false
        })
        .to_string();
        let prompt_think = Arc::new(AtomicU8::new(2));
        let c = LlgConstraint::compile(env.clone(), &Constraint::JsonSchema(schema), prompt_think)
            .expect("compile json schema");
        let cb = c.into_callbacks();
        let query_ff = |cb: &MivGrammarCallbacks| -> Vec<u32> {
            let mut buf = [0u32; 16];
            let n = unsafe { (cb.compute_forced_tokens.unwrap())(cb.ctx, buf.as_mut_ptr(), buf.len()) };
            buf[..n].to_vec()
        };

        let query_row0_mask = |cb: &MivGrammarCallbacks| -> (Vec<u32>, u32) {
            let words = 129usize.div_ceil(32);
            let mut row = vec![0u32; words];
            let mut active = 0u32;
            unsafe {
                (cb.fill_lookahead_bitmasks.unwrap())(
                    cb.ctx,
                    std::ptr::null(),
                    0,
                    row.as_mut_ptr(),
                    row.len(),
                    &mut active,
                );
            }
            (row, active)
        };

        // Before `started_grammar` (allow_leading_ws=true), must return empty.
        assert!(query_ff(&cb).is_empty());

        // Commit `{"` -> grammar forces `status"` (multi-token run), non-mutating.
        let open = [i32::from(b'{'), i32::from(b'"')];
        unsafe { (cb.accept_committed.unwrap())(cb.ctx, open.as_ptr(), open.len()) };
        let (mask_before, active_before) = query_row0_mask(&cb);
        let ff1 = query_ff(&cb);
        let ff2 = query_ff(&cb);
        let (mask_after, active_after) = query_row0_mask(&cb);
        assert_eq!(active_before, active_after);
        assert_eq!(mask_before, mask_after);
        assert_eq!(ff1, ff2);
        assert!(ff1.len() >= 2, "expected forced chain len >= 2, got {ff1:?}");
        let forced_str: String = ff1.iter().map(|&t| t as u8 as char).collect();
        assert!(forced_str.contains("status\""), "unexpected forced bytes: {forced_str:?}");

        // While inside `<think>`, must return empty.
        let body_req = serde_json::json!({
            "tools": [{"type":"function","function":{"name":"edit_file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}}}],
            "tool_choice": {"type": "function", "function": {"name": "edit_file"}}
        });
        let tc = build_tool_choice_constraint(CHAT_PATH, &body_req, Some("qwen25")).expect("tool_choice");
        let think_on = Arc::new(AtomicU8::new(1));
        let c2 = LlgConstraint::compile(env.clone(), &tc, think_on).expect("compile tool_choice");
        let cb2 = c2.into_callbacks();
        assert!(query_ff(&cb2).is_empty());

        // After `<tool_call>\n{"` on pinned tool_choice, forces `name`/`edit_file`.
        let think_off = Arc::new(AtomicU8::new(2));
        let c3 = LlgConstraint::compile(env, &tc, think_off).expect("compile tool_choice 2");
        let cb3 = c3.into_callbacks();
        let prefix: Vec<i32> = b"<tool_call>\n{\"".iter().map(|&b| i32::from(b)).collect();
        unsafe { (cb3.accept_committed.unwrap())(cb3.ctx, prefix.as_ptr(), prefix.len()) };
        let (tc_mask_before, tc_active_before) = query_row0_mask(&cb3);
        let tc_ff = query_ff(&cb3);
        let (tc_mask_after, tc_active_after) = query_row0_mask(&cb3);
        assert_eq!(tc_active_before, tc_active_after);
        assert_eq!(tc_mask_before, tc_mask_after);
        assert!(tc_ff.len() >= 2, "expected tool_choice forced chain len >= 2, got {tc_ff:?}");
        let tc_str: String = tc_ff.iter().map(|&t| t as u8 as char).collect();
        assert!(tc_str.contains("name"), "unexpected tool_choice forced bytes: {tc_str:?}");

        unsafe {
            (cb.destroy.unwrap())(cb.ctx);
            (cb2.destroy.unwrap())(cb2.ctx);
            (cb3.destroy.unwrap())(cb3.ctx);
        }
    }

    #[test]
    fn compute_forced_tokens_chops_extendable_trailing_boundary_token() {
        // ASCII single bytes + `":` so `"` is extendable (subtree_size > 1) while
        // `s/t/a/u` are leaves.
        let mut words: Vec<Vec<u8>> = (0u8..=127u8).map(|b| vec![b]).collect();
        let eos_id = words.len() as u32;
        words.push(b"<|im_end|>".to_vec());
        words.push(b"\":".to_vec());
        let vocab_size = words.len() as u32;
        let mask_words = (vocab_size as usize).div_ceil(32);
        let factory = build_parser_factory_from_token_bytes(words, vocab_size, eos_id).expect("factory");
        let env = Arc::new(GrammarEnv {
            factory,
            encoder: None,
            mask_words,
            eos_ids: vec![eos_id],
            think_starts: Vec::new(),
            think_ends: Vec::new(),
            ws_mask: vec![0; mask_words],
            ws_tokens: vec![false; vocab_size as usize],
        });
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"status": {"type": "string"}},
            "required": ["status"],
            "additionalProperties": false
        })
        .to_string();
        let c = LlgConstraint::compile(env, &Constraint::JsonSchema(schema), Arc::new(AtomicU8::new(2)))
            .expect("compile schema");
        let cb = c.into_callbacks();
        let open = [i32::from(b'{'), i32::from(b'"')];
        unsafe { (cb.accept_committed.unwrap())(cb.ctx, open.as_ptr(), open.len()) };

        // Full forced chain ends in `"`, which is extendable by `":` -> chopped.
        let mut full_buf = [0u32; 16];
        let full_n = unsafe {
            (cb.compute_forced_tokens.unwrap())(cb.ctx, full_buf.as_mut_ptr(), full_buf.len())
        };
        let full_str: String = full_buf[..full_n].iter().map(|&t| t as u8 as char).collect();
        assert_eq!(full_str, "status", "expected trailing extendable '\"' to be chopped");

        // When truncated by max_tokens, the trailing token is interior and must be kept.
        let mut trunc_buf = [0u32; 4];
        let trunc_n = unsafe {
            (cb.compute_forced_tokens.unwrap())(cb.ctx, trunc_buf.as_mut_ptr(), trunc_buf.len())
        };
        let trunc_str: String = trunc_buf[..trunc_n].iter().map(|&t| t as u8 as char).collect();
        assert_eq!(trunc_str, "stat", "expected truncated chain not to be chopped");

        unsafe { (cb.destroy.unwrap())(cb.ctx) };
    }
}
