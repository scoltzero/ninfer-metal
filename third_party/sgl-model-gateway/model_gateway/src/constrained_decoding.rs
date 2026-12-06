//! Constrained decoding (JSON Schema, regex, Lark/CFG) helpers backed by `llguidance`.
//!
//! Designed for embedding `smg` in-process with native token-mask samplers
//! (e.g. speculative lookahead bitmasks + committed token acceptance).

use std::{path::Path, sync::Arc};

use anyhow::{anyhow, Result};
pub use llguidance::{
    self,
    api::TopLevelGrammar,
    token_bytes_from_tokenizer_json,
    toktrie::{self, ApproximateTokEnv, SimpleVob, TokEnv, TokRxInfo, TokTrie, TokenId},
    CommitResult, Constraint, Matcher, ParserFactory, TokenParser,
};
use smg_grpc_client::sglang_proto::sampling_params;

/// Build an `llguidance` [`TokEnv`] from raw per-token byte slices (e.g. from
/// `miv_bridge_export_model_vocab_json` for synthetic in-memory test models).
pub fn build_tok_env_from_token_bytes(
    mut words: Vec<Vec<u8>>,
    vocab_size: u32,
    eos_token_id: u32,
) -> TokEnv {
    if words.len() < vocab_size as usize {
        words.resize(vocab_size as usize, Vec::new());
    }
    let info = TokRxInfo::new(words.len() as u32, eos_token_id);
    let trie = TokTrie::from(&info, &words);
    Arc::new(ApproximateTokEnv::new(trie))
}

/// Build an `llguidance` [`ParserFactory`] from raw per-token byte slices.
pub fn build_parser_factory_from_token_bytes(
    words: Vec<Vec<u8>>,
    vocab_size: u32,
    eos_token_id: u32,
) -> Result<ParserFactory> {
    let tok_env = build_tok_env_from_token_bytes(words, vocab_size, eos_token_id);
    let mut factory = ParserFactory::new_simple(&tok_env)?;
    factory.quiet();
    Ok(factory)
}

/// Build an `llguidance` [`TokEnv`] from parsed HuggingFace `tokenizer.json` JSON,
/// given vocabulary size and EOS token ID.
pub fn build_tok_env_from_tokenizer_json(
    tokenizer_json: &serde_json::Value,
    vocab_size: u32,
    eos_token_id: u32,
) -> Result<TokEnv> {
    let words = token_bytes_from_tokenizer_json(tokenizer_json)?;
    Ok(build_tok_env_from_token_bytes(
        words,
        vocab_size,
        eos_token_id,
    ))
}

/// Build an `llguidance` [`ParserFactory`] directly from a `tokenizer.json` file on disk.
pub fn build_parser_factory_from_file(
    tokenizer_json_path: impl AsRef<Path>,
    vocab_size: u32,
    eos_token_id: u32,
) -> Result<ParserFactory> {
    let bytes = std::fs::read(tokenizer_json_path.as_ref())?;
    let json: serde_json::Value = serde_json::from_slice(&bytes)?;
    let tok_env = build_tok_env_from_tokenizer_json(&json, vocab_size, eos_token_id)?;
    let mut factory = ParserFactory::new_simple(&tok_env)?;
    factory.quiet();
    Ok(factory)
}

/// Compile a JSON Schema (as a JSON string) into an `llguidance` [`Matcher`].
pub fn new_json_schema_matcher(factory: &ParserFactory, json_schema: &str) -> Result<Matcher> {
    let schema_value: serde_json::Value = serde_json::from_str(json_schema)
        .map_err(|e| anyhow!("invalid json_schema constraint: {e}"))?;
    let grammar = TopLevelGrammar::from_json_schema(schema_value);
    Ok(Matcher::new(factory.create_parser(grammar)))
}

/// Compile a regex pattern into an `llguidance` [`Matcher`].
pub fn new_regex_matcher(factory: &ParserFactory, regex: &str) -> Result<Matcher> {
    let grammar = TopLevelGrammar::from_regex(regex);
    Ok(Matcher::new(factory.create_parser(grammar)))
}

/// Compile a Lark grammar (or JSON grammar list) into an `llguidance` [`Matcher`].
pub fn new_lark_matcher(factory: &ParserFactory, grammar_str: &str) -> Result<Matcher> {
    let grammar = TopLevelGrammar::from_lark_or_grammar_list(grammar_str)?;
    Ok(Matcher::new(factory.create_parser(grammar)))
}

/// Compile a `sglang_proto::sampling_params::Constraint` into an `llguidance` [`Matcher`].
pub fn new_sglang_constraint_matcher(
    factory: &ParserFactory,
    constraint: &sampling_params::Constraint,
) -> Result<Matcher> {
    match constraint {
        sampling_params::Constraint::JsonSchema(schema) => new_json_schema_matcher(factory, schema),
        sampling_params::Constraint::Regex(rx) => new_regex_matcher(factory, rx),
        sampling_params::Constraint::EbnfGrammar(lark) => new_lark_matcher(factory, lark),
        sampling_params::Constraint::StructuralTag(tag) => new_lark_matcher(factory, tag),
    }
}
