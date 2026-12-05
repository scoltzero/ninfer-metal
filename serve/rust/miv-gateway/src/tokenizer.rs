//! smg `Tokenizer` backed by the C++ engine tokenizer, so token ids seen by the
//! gateway always match the engine exactly (including synthetic in-memory test
//! models that have no `tokenizer.json` on disk).

use std::{collections::HashMap, sync::Arc};

use anyhow::{anyhow, Result};
use base64::Engine as _;
use smg::llm_tokenizer::{
    chat_template::{ChatTemplateContentFormat, ChatTemplateParams, ThinkingKeyName, ThinkingToggle},
    traits::{Decoder, Encoder, Encoding, SpecialTokens, TokenIdType, Tokenizer},
    ChatTemplateState,
};

use crate::ffi::{Bridge, LoadedModelMetadata};

pub struct BridgeTokenizer {
    bridge: Arc<Bridge>,
    model_id: String,
    pieces: Vec<Vec<u8>>,
    special: Vec<bool>,
    by_text: HashMap<String, TokenIdType>,
    special_tokens: SpecialTokens,
    eos_ids: Vec<TokenIdType>,
    template: ChatTemplateState,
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
            let Ok(bytes) = b64.decode(t.bytes_b64.as_bytes()) else { continue };
            let id = t.id as usize;
            if id >= pieces.len() {
                pieces.resize(id + 1, Vec::new());
                special.resize(id + 1, false);
            }
            if let Ok(s) = std::str::from_utf8(&bytes) {
                by_text.entry(s.to_string()).or_insert(t.id);
                if t.special {
                    additional.push(s.to_string());
                }
            }
            special[id] = t.special;
            pieces[id] = bytes;
        }
        let template = ChatTemplateState::new(
            (!meta.chat_template.is_empty()).then(|| sanitize_hf_chat_template(&meta.chat_template)),
        )?;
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
            eos_ids: meta.eos_token_ids.iter().filter_map(|&e| u32::try_from(e).ok()).collect(),
            template,
        })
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
        inputs.iter().map(|s| self.encode(s, add_special_tokens)).collect()
    }
}

impl Decoder for BridgeTokenizer {
    fn decode(&self, token_ids: &[TokenIdType], skip_special_tokens: bool) -> Result<String> {
        let mut out = Vec::new();
        for &id in token_ids {
            let i = id as usize;
            if skip_special_tokens && self.special.get(i).copied().unwrap_or(false) {
                continue;
            }
            if let Some(p) = self.pieces.get(i) {
                out.extend_from_slice(p);
            }
        }
        Ok(String::from_utf8_lossy(&out).into_owned())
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

    fn apply_chat_template(&self, messages: &[serde_json::Value], params: ChatTemplateParams) -> Result<String> {
        self.template.apply(messages, params)
    }

    fn chat_template_content_format(&self) -> ChatTemplateContentFormat {
        self.template.content_format()
    }

    fn thinking_toggle(&self) -> ThinkingToggle {
        self.template.thinking_toggle()
    }

    fn thinking_key_name(&self) -> Option<ThinkingKeyName> {
        self.template.thinking_key_name()
    }

    fn native_reasoning_effort_values(&self) -> &'static [&'static str] {
        self.template.native_reasoning_effort_values()
    }

    fn native_reasoning_effort_off_values(&self) -> &'static [&'static str] {
        self.template.native_reasoning_effort_off_values()
    }

    fn think_in_prefill(&self) -> bool {
        self.template.think_in_prefill()
    }

    fn set_chat_template(&mut self, template: String) -> Result<()> {
        self.template.set(sanitize_hf_chat_template(&template))
    }

    fn eos_token_ids(&self) -> &[TokenIdType] {
        &self.eos_ids
    }
}

/// Replaces HuggingFace's Jinja2 `{% generation %}` / `{% endgeneration %}`
/// assistant-mask extension tags (unsupported by minijinja) with no-op Jinja
/// comments preserving any `-`/`+` whitespace trim modifiers.
pub(crate) fn sanitize_hf_chat_template(template: &str) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(start) = rest.find("{%") {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + 2..];
        let Some(end_rel) = after_open.find("%}") else {
            out.push_str(&rest[start..]);
            return out;
        };
        let raw_inner = &after_open[..end_rel];
        let (left_mod, after_left) = match raw_inner.as_bytes().first() {
            Some(b'-') => ("-", &raw_inner[1..]),
            Some(b'+') => ("+", &raw_inner[1..]),
            _ => ("", raw_inner),
        };
        let (right_mod, core) = match after_left.as_bytes().last() {
            Some(b'-') => ("-", &after_left[..after_left.len() - 1]),
            Some(b'+') => ("+", &after_left[..after_left.len() - 1]),
            _ => ("", after_left),
        };
        if matches!(core.trim(), "generation" | "endgeneration") {
            out.push_str("{#");
            out.push_str(left_mod);
            out.push(' ');
            out.push_str(right_mod);
            out.push_str("#}");
        } else {
            out.push_str(&rest[start..start + 2 + end_rel + 2]);
        }
        rest = &after_open[end_rel + 2..];
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen38_generation_tags_compile_and_render() {
        let tpl = r#"{%- set image_count = namespace(value=0) %}
{%- set ns = namespace(last_query_index=messages|length - 1) %}
{%- for message in messages %}
    {%- if message.role == "user" %}
        {{- '<|im_start|>user\n' + message.content + '<|im_end|>\n' }}
    {%- elif message.role == "assistant" %}
        {{- '<|im_start|>assistant\n' }}
        {%- generation %}
        {{- message.content }}
        {{- '<|im_end|>' }}
        {%- endgeneration %}
        {{- '\n' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- else %}
        {{- '<think>\n' }}
    {%- endif %}
{%- endif %}"#;
        let state = ChatTemplateState::new(Some(sanitize_hf_chat_template(tpl))).expect("template compiles");
        assert!(state.think_in_prefill());
        let msgs = vec![
            serde_json::json!({"role": "user", "content": "hi"}),
            serde_json::json!({"role": "assistant", "content": "hello"}),
            serde_json::json!({"role": "user", "content": "next"}),
        ];
        let rendered = state
            .apply(
                &msgs,
                ChatTemplateParams {
                    add_generation_prompt: true,
                    ..Default::default()
                },
            )
            .expect("template renders");
        assert_eq!(
            rendered,
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nhello<|im_end|>\n<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
    }
}
