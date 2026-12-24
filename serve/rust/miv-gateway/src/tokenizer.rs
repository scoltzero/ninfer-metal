//! smg `Tokenizer` backed by the C++ engine tokenizer, so token ids seen by the
//! gateway always match the engine exactly (including synthetic in-memory test
//! models that have no `tokenizer.json` on disk).

use std::{
    collections::HashMap,
    sync::{Arc, Mutex, OnceLock},
};

use anyhow::{anyhow, Result};
use base64::Engine as _;
use smg::llm_tokenizer::{
    chat_template::{
        ChatTemplateContentFormat, ChatTemplateParams, ThinkingKeyName, ThinkingToggle,
    },
    traits::{Decoder, Encoder, Encoding, SpecialTokens, TokenIdType, Tokenizer},
};

use serde_json::{Map, Value};

use crate::ffi::{Bridge, LoadedModelMetadata};

// The upstream trait requires static slices. Deduplicate them across model
// reloads, with an upper bound even when templates use custom effort words.
fn static_efforts(values: &[String]) -> Result<&'static [&'static str]> {
    type Efforts = &'static [&'static str];
    static CACHE: OnceLock<Mutex<HashMap<Vec<String>, Efforts>>> = OnceLock::new();
    if values.is_empty() {
        return Ok(&[]);
    }
    let mut cache = CACHE.get_or_init(Mutex::default).lock().unwrap();
    if let Some(&cached) = cache.get(values) {
        return Ok(cached);
    }
    if cache.len() >= 1024 || values.len() > 64 || values.iter().any(|s| s.len() > 128) {
        return Err(anyhow!(
            "chat template native reasoning effort cache limit exceeded"
        ));
    }
    let stored: Efforts = values
        .iter()
        .map(|s| -> &'static str { Box::leak(s.clone().into_boxed_str()) })
        .collect::<Vec<_>>()
        .leak();
    cache.insert(values.to_vec(), stored);
    Ok(stored)
}

/// Returns the length (1..=3) of a trailing incomplete UTF-8 multi-byte sequence,
/// or 0 when `bytes` ends on a complete codepoint (or invalid non-prefix byte).
pub fn utf8_incomplete_suffix_len(mut bytes: &[u8]) -> usize {
    while let Err(e) = std::str::from_utf8(bytes) {
        match e.error_len() {
            None => return bytes.len() - e.valid_up_to(),
            Some(k) => bytes = &bytes[e.valid_up_to() + k..],
        }
    }
    0
}

/// Structural reasoning & tool-call markers across all supported model families
/// that must survive `skip_special_tokens = true` during decoding.
pub fn is_preserved_protocol_token(s: &str) -> bool {
    matches!(
        s,
        "<think>"
            | "</think>"
            | "<tool_call>"
            | "</tool_call>"
            | "<｜DSML｜"
            | "<｜tool▁calls▁begin｜>"
            | "<｜tool▁call▁begin｜>"
            | "<｜tool▁calls▁end｜>"
            | "<｜tool▁call▁end｜>"
            | "<｜tool▁sep｜>"
            | "[TOOL_CALLS]"
            | "[ARGS]"
            | "<|tool_call_start|>"
            | "<|tool_call_end|>"
            | "<|channel>"
            | "<channel|>"
            | "<|tool_call>"
            | "<tool_call|>"
            | "<mm:think>"
            | "</mm:think>"
            | "<think:opensource>"
            | "</think:opensource>"
            | "<seed:think>"
            | "</seed:think>"
            | "<thought>"
            | "</thought>"
            | "<|thought|>"
            | "<|end_thought|>"
            | "<|python_tag|>"
            | "<|start|>"
            | "<|channel|>"
            | "<|message|>"
            | "<|eom|>"
            | "<|call|>"
    ) || s.starts_with("<｜DSML｜")
        || s.starts_with("</｜DSML｜")
}

pub struct BridgeTokenizer {
    bridge: Arc<Bridge>,
    model_id: String,
    pieces: Vec<Vec<u8>>,
    special: Vec<bool>,
    by_text: HashMap<String, TokenIdType>,
    special_tokens: SpecialTokens,
    eos_ids: Vec<TokenIdType>,
    content_format: ChatTemplateContentFormat,
    thinking_toggle: ThinkingToggle,
    thinking_key: Option<ThinkingKeyName>,
    think_in_prefill: bool,
    effort_on: &'static [&'static str],
    effort_off: &'static [&'static str],
}

impl BridgeTokenizer {
    pub fn new(bridge: Arc<Bridge>, meta: &LoadedModelMetadata) -> Result<Self> {
        let vocab = bridge
            .export_model_vocab(&meta.id)
            .ok_or_else(|| anyhow!("cannot export vocabulary for model '{}'", meta.id))?;
        let n = vocab.vocab_size.max(vocab.tokens.len());
        let mut pieces = vec![Vec::new(); n];
        let mut special = vec![false; n];
        let mut by_text = HashMap::with_capacity(n);
        let mut additional = Vec::new();
        let b64 = base64::engine::general_purpose::STANDARD;
        for t in vocab.tokens {
            let Ok(bytes) = b64.decode(t.bytes_b64.as_bytes()) else {
                continue;
            };
            let id = t.id as usize;
            if id >= pieces.len() {
                pieces.resize(id + 1, Vec::new());
                special.resize(id + 1, false);
            }
            let mut is_special = t.special;
            if let Ok(s) = std::str::from_utf8(&bytes) {
                by_text.entry(s.to_string()).or_insert(t.id);
                if is_preserved_protocol_token(s) {
                    // Structural reasoning/tool markers must survive `skip_special_tokens = true`
                    // during incremental decoding even when `tokenizer.json` marks them special.
                    is_special = false;
                } else if t.special {
                    additional.push(s.to_string());
                }
            }
            special[id] = is_special;
            pieces[id] = bytes;
        }

        let non_empty = |s: &String| (!s.is_empty()).then(|| s.clone());
        Ok(Self {
            bridge,
            model_id: meta.id.clone(),
            pieces,
            special,
            by_text,
            special_tokens: SpecialTokens {
                bos_token: non_empty(&meta.bos_token),
                eos_token: non_empty(&meta.eos_token),
                additional_special_tokens: additional,
                ..Default::default()
            },
            eos_ids: meta
                .eos_token_ids
                .iter()
                .filter_map(|&e| u32::try_from(e).ok())
                .collect(),
            content_format: match meta.chat_template_content_format.as_str() {
                "openai" => ChatTemplateContentFormat::OpenAI,
                _ => ChatTemplateContentFormat::String,
            },
            thinking_toggle: match meta.thinking_toggle.as_str() {
                "default_on" => ThinkingToggle::DefaultOn,
                "default_off" => ThinkingToggle::DefaultOff,
                _ => ThinkingToggle::None,
            },
            thinking_key: match meta.thinking_key_name.as_deref() {
                Some("enable_thinking") => Some(ThinkingKeyName::EnableThinking),
                Some("thinking") => Some(ThinkingKeyName::Thinking),
                Some("thinking_mode") => Some(ThinkingKeyName::ThinkingMode),
                Some("reasoning_effort") => Some(ThinkingKeyName::ReasoningEffort),
                _ => None,
            },
            think_in_prefill: meta.think_in_prefill,
            effort_on: static_efforts(&meta.native_reasoning_effort_values)?,
            effort_off: static_efforts(&meta.native_reasoning_effort_off_values)?,
        })
    }

    /// Raw piece bytes for `id` when visible (empty for skipped special tokens or out-of-range IDs).
    #[inline]
    pub fn visible_piece_bytes(&self, id: TokenIdType, skip_special_tokens: bool) -> &[u8] {
        let i = id as usize;
        if skip_special_tokens && self.special.get(i).copied().unwrap_or(false) {
            return &[];
        }
        self.pieces.get(i).map_or(&[], Vec::as_slice)
    }
}

impl Encoder for BridgeTokenizer {
    fn encode(&self, input: &str, _add_special_tokens: bool) -> Result<Encoding> {
        let ids = self
            .bridge
            .encode_text(&self.model_id, input, true)
            .ok_or_else(|| anyhow!("tokenization failed for model '{}'", self.model_id))?;
        Ok(Encoding::Plain(ids.into_iter().map(|t| t as u32).collect()))
    }

    fn encode_batch(&self, inputs: &[&str], add_special_tokens: bool) -> Result<Vec<Encoding>> {
        inputs
            .iter()
            .map(|s| self.encode(s, add_special_tokens))
            .collect()
    }
}

impl Decoder for BridgeTokenizer {
    fn decode(&self, token_ids: &[TokenIdType], skip_special_tokens: bool) -> Result<String> {
        let mut out = Vec::new();
        for &id in token_ids {
            let p = self.visible_piece_bytes(id, skip_special_tokens);
            if !p.is_empty() {
                out.extend_from_slice(p);
            }
        }
        Ok(String::from_utf8_lossy(&out).into_owned())
    }

    fn decode_step(
        &self,
        token_id: TokenIdType,
        ids: &mut Vec<TokenIdType>,
        prefix: &mut String,
        prefix_index: &mut usize,
        skip_special_tokens: bool,
    ) -> Result<Option<String>> {
        if !prefix.is_empty() {
            prefix.clear();
        }
        *prefix_index = 0;
        let piece = self.visible_piece_bytes(token_id, skip_special_tokens);
        if piece.is_empty() {
            return Ok(None);
        }
        // Fast path (99.9% of T=1 decode steps): single complete valid UTF-8 token
        // avoids allocating an intermediate `Vec<u8>` and validating UTF-8 twice.
        if ids.is_empty() {
            if let Ok(s) = std::str::from_utf8(piece) {
                return Ok(Some(s.to_owned()));
            }
        }
        ids.push(token_id);
        let mut raw = Vec::with_capacity(ids.len() * 8);
        for &id in ids.iter() {
            raw.extend_from_slice(self.visible_piece_bytes(id, skip_special_tokens));
        }
        if utf8_incomplete_suffix_len(&raw) > 0 && ids.len() < 4 {
            return Ok(None);
        }
        ids.clear();
        if raw.is_empty() {
            Ok(None)
        } else {
            let text = match String::from_utf8(raw) {
                Ok(s) => s,
                Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
            };
            Ok(Some(text))
        }
    }
}

impl Tokenizer for BridgeTokenizer {
    fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    fn get_special_tokens(&self) -> &SpecialTokens {
        &self.special_tokens
    }

    fn token_to_id(&self, token: &str) -> Option<TokenIdType> {
        self.by_text.get(token).copied()
    }

    fn id_to_token(&self, id: TokenIdType) -> Option<String> {
        self.pieces
            .get(id as usize)
            .map(|p| String::from_utf8_lossy(p).into_owned())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn apply_chat_template(
        &self,
        messages: &[Value],
        params: ChatTemplateParams,
    ) -> Result<String> {
        let mut kwargs = Map::new();
        if let Some(tokens) = params.special_tokens {
            for (name, value) in [
                ("bos_token", &tokens.bos_token),
                ("eos_token", &tokens.eos_token),
                ("unk_token", &tokens.unk_token),
                ("pad_token", &tokens.pad_token),
            ] {
                if let Some(value) = value {
                    kwargs.insert(name.into(), Value::String(value.clone()));
                }
            }
        }
        if let Some(documents) = params.documents {
            kwargs.insert("documents".into(), Value::Array(documents.to_vec()));
        }
        kwargs.extend(
            params
                .template_kwargs
                .into_iter()
                .flatten()
                .map(|(k, v)| (k.clone(), v.clone())),
        );
        if let (Some(thinking), Some(key)) = (params.thinking, self.thinking_key) {
            let name = key.as_kwarg();
            if !kwargs.contains_key(name) {
                let value = match key {
                    ThinkingKeyName::EnableThinking | ThinkingKeyName::Thinking => {
                        Some(Value::Bool(thinking))
                    }
                    ThinkingKeyName::ThinkingMode => {
                        Some(Value::from(if thinking { "enabled" } else { "disabled" }))
                    }
                    ThinkingKeyName::ReasoningEffort => {
                        let values = if thinking {
                            self.effort_on
                        } else {
                            self.effort_off
                        };
                        values.first().map(|&value| Value::from(value))
                    }
                };
                if let Some(value) = value {
                    kwargs.insert(name.into(), value);
                }
            }
        }
        self.bridge.render_chat_template(
            &self.model_id,
            messages,
            params.tools,
            &kwargs,
            params.add_generation_prompt,
        )
    }

    fn chat_template_content_format(&self) -> ChatTemplateContentFormat {
        self.content_format
    }

    fn thinking_toggle(&self) -> ThinkingToggle {
        self.thinking_toggle
    }

    fn thinking_key_name(&self) -> Option<ThinkingKeyName> {
        self.thinking_key
    }

    fn native_reasoning_effort_values(&self) -> &'static [&'static str] {
        self.effort_on
    }

    fn native_reasoning_effort_off_values(&self) -> &'static [&'static str] {
        self.effort_off
    }

    fn think_in_prefill(&self) -> bool {
        self.think_in_prefill
    }

    fn eos_token_ids(&self) -> &[TokenIdType] {
        &self.eos_ids
    }
}
