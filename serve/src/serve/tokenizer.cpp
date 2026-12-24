// Copyright 2026 The NInfer Authors / omlx-backend-m5ultra-ninfer contributors.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
//
// Adapted from ninfer/src/text/tokenizer.cpp (Apache-2.0).
// Modifications:
// - Moved into namespace omlx::m5::serve and updated include paths.
// - Added BpeSplit::LetterDigit1 regex support for Qwen3.8-27B-4bit tokenizers.
// - Made tokenizer_config_json optional when constructing Tokenizer.
// - Added lookup_token_id() for resolving special/EOS token strings to IDs.

#include "serve/tokenizer.h"

#include "serve/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cctype>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace omlx::m5::serve {
namespace {

using Json = nlohmann::json;
namespace uni = omlx::m5::serve::unicode_internal;

constexpr std::int64_t kMaxTokenId = 1'000'000;

constexpr std::string_view kQwenSplitPattern =
    R"qwen((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)qwen";

constexpr std::string_view kLetterDigit3Pattern =
    R"glm((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)glm";

constexpr std::string_view kLetterDigit1Pattern =
    R"ld1((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)ld1";

// [MODEL:Muse-Glimmer-1.5-30B] o200k-style split regex used by Muse-Glimmer-1.5-30B.
constexpr std::string_view kMuseGlimmerSplitPattern =
    R"muse([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)muse";

constexpr std::string_view kDeepSeekDigit3Pattern = R"(\p{N}{1,3})";

constexpr std::string_view kDeepSeekCjkPattern =
    "[\xE4\xB8\x80-\xE9\xBE\xA5\xE3\x81\x80-\xE3\x82\x9F\xE3\x82\xA0-\xE3\x83\xBF]+";

constexpr std::string_view kDeepSeekV3MainSplitPattern =
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|"
    "[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+|"
    " ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";

BpePipeline parse_pipeline(const Json &root, const Json &model) {
  const auto require = [](bool valid, const char *field) {
    if (!valid) {
      throw std::invalid_argument(std::string("tokenizer.json ") + field +
                                  " is not supported by the tokenizer");
    }
  };
  const auto type = [](const Json &value, const char *name) {
    return value.is_object() && value.contains("type") && value["type"] == name;
  };
  BpePipeline pipeline;
  if (root.contains("normalizer") && !root["normalizer"].is_null()) {
    const auto &norm = root["normalizer"];
    if (type(norm, "NFC")) {
      pipeline.normalize_nfc = true;
    } else if (type(norm, "Sequence") && norm.contains("normalizers") &&
               norm["normalizers"].is_array()) {
      const auto &norms = norm["normalizers"];
      if (norms.empty()) {
        pipeline.normalize_nfc = false;
      } else if (norms.size() == 1 && type(norms[0], "NFC")) {
        pipeline.normalize_nfc = true;
      } else {
        require(false, "normalizer");
      }
    } else {
      require(false, "normalizer");
    }
  }
  require(root.contains("pre_tokenizer"), "pre_tokenizer");
  {
    const auto &pre = root["pre_tokenizer"];
    require(type(pre, "Sequence") && pre.contains("pretokenizers") &&
                pre["pretokenizers"].is_array(),
            "pre_tokenizer");
    const auto &pts = pre["pretokenizers"];
    const auto check_split = [&](const Json &node, const char *field) -> std::string {
      require(type(node, "Split") && node.contains("pattern") &&
                  node["pattern"].is_object() &&
                  node.value("behavior", std::string{}) == "Isolated" &&
                  node.value("invert", Json(false)) == false,
              field);
      return node["pattern"].value("Regex", std::string{});
    };
    const auto check_byte_level = [&](const Json &node) {
      require(type(node, "ByteLevel") &&
                  node.value("add_prefix_space", Json(true)) == false &&
                  node.value("use_regex", Json(true)) == false,
              "pre_tokenizer.ByteLevel");
    };
    if (pts.size() == 2) {
      const auto pattern = check_split(pts[0], "pre_tokenizer.Split");
      if (pattern == kQwenSplitPattern) {
        pipeline.split = BpeSplit::LetterMarkDigit1;
      } else if (pattern == kLetterDigit3Pattern) {
        pipeline.split = BpeSplit::LetterDigit3;
      } else if (pattern == kLetterDigit1Pattern) {
        pipeline.split = BpeSplit::LetterDigit1;
      } else if (pattern == kMuseGlimmerSplitPattern) {
        pipeline.split = BpeSplit::MuseGlimmer;
      } else {
        require(false, "pre_tokenizer.Split.pattern");
      }
      check_byte_level(pts[1]);
    } else if (pts.size() == 4) {
      require(check_split(pts[0], "pre_tokenizer.Split") == kDeepSeekDigit3Pattern &&
                  check_split(pts[1], "pre_tokenizer.Split") == kDeepSeekCjkPattern &&
                  check_split(pts[2], "pre_tokenizer.Split") ==
                      kDeepSeekV3MainSplitPattern,
              "pre_tokenizer.Split.pattern");
      check_byte_level(pts[3]);
      pipeline.split = BpeSplit::DeepSeekV3;
    } else {
      require(false, "pre_tokenizer");
    }
  }
  require(root.contains("decoder") && type(root["decoder"], "ByteLevel"),
          "decoder");
  if (root.contains("post_processor") && !root["post_processor"].is_null()) {
    // [MODEL:Muse-Glimmer-1.5-30B] Accept TemplateProcessing without auto-prepending BOS
    // in encode(); chat_template.jinja emits bos_token and c_bridge encodes raw tags/stops.
    require(type(root["post_processor"], "ByteLevel") ||
                type(root["post_processor"], "TemplateProcessing"),
            "post_processor");
  }
  if (model.contains("dropout") && !model["dropout"].is_null()) {
    require(model["dropout"].is_number() && model["dropout"] == 0,
            "model.dropout");
  }
  for (const char *field : {"continuing_subword_prefix", "end_of_word_suffix"}) {
    require(!model.contains(field) || model[field].is_null() ||
                model[field] == "",
            field);
  }
  require(!model.contains("ignore_merges") ||
              model["ignore_merges"].is_boolean(),
          "model.ignore_merges");
  pipeline.ignore_merges = model.value("ignore_merges", false);
  require(!model.contains("unk_token") || model["unk_token"].is_null(),
          "model.unk_token");
  require(model.value("byte_fallback", Json(false)) == false,
          "model.byte_fallback");
  return pipeline;
}

struct VocabMetadata {
  std::vector<std::string> id_to_token;
  std::unordered_map<std::string, int> token_to_id;
  std::unordered_set<int> occupied_ids;
};

Json read_json_asset(std::string_view contents, std::string_view label) {
  try {
    return Json::parse(contents);
  } catch (const nlohmann::json::exception &ex) {
    throw std::invalid_argument("malformed " + std::string(label) + ": " +
                                ex.what());
  }
}

const Json &require_object_field(const Json &object, const char *field,
                                 std::string_view label) {
  if (!object.is_object() || !object.contains(field)) {
    throw std::invalid_argument("missing field " + std::string(field) + " in " +
                                std::string(label));
  }
  const Json &value = object.at(field);
  if (!value.is_object()) {
    throw std::invalid_argument("field " + std::string(field) +
                                " must be object in " + std::string(label));
  }
  return value;
}

const Json &require_array_field(const Json &object, const char *field,
                                std::string_view label) {
  if (!object.is_object() || !object.contains(field)) {
    throw std::invalid_argument("missing field " + std::string(field) + " in " +
                                std::string(label));
  }
  const Json &value = object.at(field);
  if (!value.is_array()) {
    throw std::invalid_argument("field " + std::string(field) +
                                " must be array in " + std::string(label));
  }
  return value;
}

int parse_token_id(const Json &value, const char *field,
                   std::string_view label) {
  if (!value.is_number_integer()) {
    throw std::invalid_argument("field " + std::string(field) +
                                " must be integer in " + std::string(label));
  }
  if (value.is_number_unsigned()) {
    const std::uint64_t id = value.get<std::uint64_t>();
    if (id > static_cast<std::uint64_t>(kMaxTokenId)) {
      throw std::invalid_argument("field " + std::string(field) +
                                  " id is out of range in " +
                                  std::string(label));
    }
    return static_cast<int>(id);
  }

  const std::int64_t id = value.get<std::int64_t>();
  if (id < 0) {
    throw std::invalid_argument("field " + std::string(field) +
                                " has negative id in " + std::string(label));
  }
  if (id > kMaxTokenId) {
    throw std::invalid_argument("field " + std::string(field) +
                                " id is out of range in " + std::string(label));
  }
  return static_cast<int>(id);
}

std::string require_string_field(const Json &object, const char *field,
                                 std::string_view label) {
  if (!object.is_object() || !object.contains(field) ||
      !object.at(field).is_string()) {
    throw std::invalid_argument("field " + std::string(field) +
                                " must be string in " + std::string(label));
  }
  return object.at(field).get<std::string>();
}

bool require_bool_field(const Json &object, const char *field,
                        std::string_view label) {
  if (!object.is_object() || !object.contains(field) ||
      !object.at(field).is_boolean()) {
    throw std::invalid_argument("field " + std::string(field) +
                                " must be boolean in " + std::string(label));
  }
  return object.at(field).get<bool>();
}

VocabMetadata load_vocab(const Json &model, std::string_view label) {
  if (!model.contains("type") || !model.at("type").is_string() ||
      model.at("type").get<std::string>() != "BPE") {
    throw std::invalid_argument("field model.type must be BPE in " +
                                std::string(label));
  }
  const Json &vocab = require_object_field(model, "vocab", label);
  if (vocab.empty()) {
    throw std::invalid_argument("field model.vocab must not be empty in " +
                                std::string(label));
  }

  int max_id = -1;
  VocabMetadata metadata;
  for (const auto &item : vocab.items()) {
    const int id = parse_token_id(item.value(), "model.vocab", label);
    if (!metadata.occupied_ids.insert(id).second) {
      throw std::invalid_argument("field model.vocab has duplicate id in " +
                                  std::string(label));
    }
    max_id = std::max(max_id, id);
  }

  metadata.id_to_token.resize(static_cast<std::size_t>(max_id + 1));
  for (const auto &item : vocab.items()) {
    const int id = parse_token_id(item.value(), "model.vocab", label);
    metadata.id_to_token.at(static_cast<std::size_t>(id)) = item.key();
    metadata.token_to_id.emplace(item.key(), id);
  }
  return metadata;
}

AddedToken parse_added_token(const Json &item, std::string_view label) {
  if (!item.is_object()) {
    throw std::invalid_argument("field added_tokens item must be object in " +
                                std::string(label));
  }
  AddedToken token;
  if (!item.contains("id")) {
    throw std::invalid_argument("missing field added_tokens.id in " +
                                std::string(label));
  }
  token.id = parse_token_id(item.at("id"), "added_tokens.id", label);
  token.content = require_string_field(item, "content", label);
  token.single_word = require_bool_field(item, "single_word", label);
  token.lstrip = require_bool_field(item, "lstrip", label);
  token.rstrip = require_bool_field(item, "rstrip", label);
  token.normalized = require_bool_field(item, "normalized", label);
  token.special = require_bool_field(item, "special", label);
  return token;
}

AddedToken parse_added_token_decoder_entry(int id, const Json &item,
                                           std::string_view label) {
  if (!item.is_object()) {
    throw std::invalid_argument(
        "field added_tokens_decoder item must be object in " +
        std::string(label));
  }
  AddedToken token;
  token.id = id;
  token.content = require_string_field(item, "content", label);
  token.single_word = require_bool_field(item, "single_word", label);
  token.lstrip = require_bool_field(item, "lstrip", label);
  token.rstrip = require_bool_field(item, "rstrip", label);
  token.normalized = require_bool_field(item, "normalized", label);
  token.special = require_bool_field(item, "special", label);
  return token;
}

void validate_supported_added_token(const AddedToken &token,
                                    bool normalize_nfc,
                                    std::string_view label) {
  if (token.content.empty()) {
    throw std::invalid_argument("added token content must not be empty in " +
                                std::string(label));
  }
  if (token.single_word || token.lstrip || token.rstrip ||
      (token.normalized && normalize_nfc)) {
    throw std::invalid_argument(
        "Tokenizer only supports added tokens with single_word=false, "
        "lstrip=false, rstrip=false, and normalized=false (when NFC is active) in " +
        std::string(label));
  }
}

bool same_added_token(const AddedToken &lhs, const AddedToken &rhs) noexcept {
  return lhs.id == rhs.id && lhs.content == rhs.content &&
         lhs.single_word == rhs.single_word && lhs.lstrip == rhs.lstrip &&
         lhs.rstrip == rhs.rstrip && lhs.normalized == rhs.normalized &&
         lhs.special == rhs.special;
}

int parse_added_token_decoder_id(std::string_view key, std::string_view label) {
  std::int64_t parsed = -1;
  const auto [end, error] =
      std::from_chars(key.data(), key.data() + key.size(), parsed);
  if (error != std::errc{} || end != key.data() + key.size() || parsed < 0 ||
      parsed > kMaxTokenId || std::to_string(parsed) != key) {
    throw std::invalid_argument(
        "added_tokens_decoder key must be a nonnegative token id in " +
        std::string(label));
  }
  return static_cast<int>(parsed);
}

std::vector<AddedToken> load_added_tokens(
    const Json &root, std::string_view label, bool normalize_nfc,
    std::vector<std::string> &id_to_token,
    const std::unordered_set<int> &occupied_vocab_ids,
    const std::unordered_map<std::string, int> &occupied_vocab_tokens) {
  if (!root.contains("added_tokens") || root.at("added_tokens").is_null()) {
    return {};
  }
  const Json &added = require_array_field(root, "added_tokens", label);
  std::vector<AddedToken> tokens;
  tokens.reserve(added.size());
  std::unordered_set<int> seen_added_ids;
  std::unordered_map<std::string, int> seen_added_contents;
  for (const Json &item : added) {
    AddedToken token = parse_added_token(item, label);
    validate_supported_added_token(token, normalize_nfc, label);
    const auto index = static_cast<std::size_t>(token.id);
    const bool id_in_vocab = occupied_vocab_ids.contains(token.id);
    const auto content_in_vocab = occupied_vocab_tokens.find(token.content);
    const bool identical_vocab_entry =
        id_in_vocab && content_in_vocab != occupied_vocab_tokens.end() &&
        content_in_vocab->second == token.id && index < id_to_token.size() &&
        id_to_token[index] == token.content;
    if (id_in_vocab && !identical_vocab_entry) {
      throw std::invalid_argument("field added_tokens overlaps existing id in " +
                                  std::string(label));
    }
    if (!seen_added_ids.insert(token.id).second) {
      throw std::invalid_argument("field added_tokens has duplicate id in " +
                                  std::string(label));
    }
    if ((content_in_vocab != occupied_vocab_tokens.end() &&
         !identical_vocab_entry) ||
        !seen_added_contents.emplace(token.content, token.id).second) {
      throw std::invalid_argument(
          "field added_tokens has duplicate content mapping in " +
          std::string(label));
    }
    if (index >= id_to_token.size()) {
      id_to_token.resize(index + 1);
    }
    id_to_token.at(static_cast<std::size_t>(token.id)) = token.content;
    tokens.push_back(std::move(token));
  }
  return tokens;
}

void merge_added_tokens_decoder(
    const Json &root, std::string_view label, bool normalize_nfc,
    std::vector<std::string> &id_to_token,
    const std::unordered_set<int> &occupied_vocab_ids,
    const std::unordered_map<std::string, int> &occupied_vocab_tokens,
    std::vector<AddedToken> &tokens) {
  if (!root.contains("added_tokens_decoder") ||
      root.at("added_tokens_decoder").is_null()) {
    return;
  }
  const Json &decoder =
      require_object_field(root, "added_tokens_decoder", label);
  std::unordered_map<int, std::size_t> token_by_id;
  std::unordered_map<std::string, int> token_by_content;
  std::unordered_set<int> decoder_ids;
  token_by_id.reserve(tokens.size() + decoder.size());
  token_by_content.reserve(tokens.size() + decoder.size());
  for (std::size_t index = 0; index < tokens.size(); ++index) {
    token_by_id.emplace(tokens[index].id, index);
    token_by_content.emplace(tokens[index].content, tokens[index].id);
  }

  for (const auto &item : decoder.items()) {
    const int id = parse_added_token_decoder_id(item.key(), label);
    if (!decoder_ids.insert(id).second) {
      throw std::invalid_argument(
          "added_tokens_decoder has duplicate id mapping in " +
          std::string(label));
    }
    AddedToken token = parse_added_token_decoder_entry(id, item.value(), label);
    validate_supported_added_token(token, normalize_nfc, label);

    const auto existing_id = token_by_id.find(id);
    if (existing_id != token_by_id.end()) {
      if (!same_added_token(tokens.at(existing_id->second), token)) {
        throw std::invalid_argument(
            "conflicting added-token definition for id " + std::to_string(id) +
            " between tokenizer.json and tokenizer_config.json");
      }
      continue;
    }
    const auto index = static_cast<std::size_t>(id);
    const bool id_in_vocab = occupied_vocab_ids.contains(id);
    const auto content_in_vocab = occupied_vocab_tokens.find(token.content);
    const bool identical_vocab_entry =
        id_in_vocab && content_in_vocab != occupied_vocab_tokens.end() &&
        content_in_vocab->second == id && index < id_to_token.size() &&
        id_to_token[index] == token.content;
    if (id_in_vocab && !identical_vocab_entry) {
      throw std::invalid_argument(
          "added_tokens_decoder overlaps vocabulary id " + std::to_string(id));
    }
    if (token_by_content.contains(token.content) ||
        (content_in_vocab != occupied_vocab_tokens.end() &&
         !identical_vocab_entry)) {
      throw std::invalid_argument(
          "conflicting added-token content mapping for " + token.content);
    }

    if (index >= id_to_token.size()) {
      id_to_token.resize(index + 1);
    }
    if (!id_to_token[index].empty() && !identical_vocab_entry) {
      throw std::invalid_argument("duplicate tokenizer mapping for id " +
                                  std::to_string(id));
    }
    id_to_token[index] = token.content;
    token_by_id.emplace(id, tokens.size());
    token_by_content.emplace(token.content, id);
    tokens.push_back(std::move(token));
  }
  std::sort(tokens.begin(), tokens.end(),
            [](const AddedToken &lhs, const AddedToken &rhs) {
              return lhs.id < rhs.id;
            });
}

std::uint64_t merge_pair_key(int left, int right) noexcept {
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32U) |
         static_cast<std::uint32_t>(right);
}

BpeMergeTable load_bpe_merge_rules(
    const Json &model, std::string_view label,
    const std::unordered_map<std::string, int> &token_to_id) {
  const Json &merges = require_array_field(model, "merges", label);
  BpeMergeTable rules;
  rules.reset(merges.size());
  int rank = 0;
  for (const Json &item : merges) {
    std::string left;
    std::string right;
    if (item.is_array() && item.size() == 2 && item[0].is_string() &&
        item[1].is_string()) {
      left = item[0].get<std::string>();
      right = item[1].get<std::string>();
    } else if (item.is_string()) {
      const std::string pair = item.get<std::string>();
      const std::size_t space = pair.find(' ');
      if (space == std::string::npos || space == 0 ||
          space + 1 >= pair.size() ||
          pair.find(' ', space + 1) != std::string::npos) {
        throw std::invalid_argument("malformed model.merges entry in " +
                                    std::string(label));
      }
      left = pair.substr(0, space);
      right = pair.substr(space + 1);
    } else {
      throw std::invalid_argument(
          "field model.merges must contain symbol pairs in " +
          std::string(label));
    }
    const auto left_id = token_to_id.find(left);
    const auto right_id = token_to_id.find(right);
    const auto result_id = token_to_id.find(left + right);
    if (left_id == token_to_id.end() || right_id == token_to_id.end() ||
        result_id == token_to_id.end()) {
      throw std::invalid_argument(
          "model.merges references a symbol outside model.vocab in " +
          std::string(label));
    }
    const bool inserted = rules.insert(
        merge_pair_key(left_id->second, right_id->second),
        BpeMergeRule{.rank = rank++, .result = result_id->second});
    if (!inserted) {
      throw std::invalid_argument("duplicate merge pair in model.merges");
    }
  }
  return rules;
}

std::unordered_map<std::uint32_t, char> build_byte_level_decoder() {
  std::unordered_map<std::uint32_t, char> decoder;
  std::uint32_t next = 256;
  for (int byte = 0; byte <= std::numeric_limits<unsigned char>::max();
       ++byte) {
    const bool visible = (byte >= 33 && byte <= 126) ||
                         (byte >= 161 && byte <= 172) ||
                         (byte >= 174 && byte <= 255);
    const std::uint32_t codepoint =
        visible ? static_cast<std::uint32_t>(byte) : next++;
    decoder.emplace(codepoint,
                    static_cast<char>(static_cast<unsigned char>(byte)));
  }
  return decoder;
}

std::string decode_byte_level_token(std::string_view token, int id) {
  static const std::unordered_map<std::uint32_t, char> byte_decoder =
      build_byte_level_decoder();
  std::string bytes;
  const std::vector<uni::CodepointSpan> codepoints = uni::utf8_codepoints(
      token, "Tokenizer::decode token id " + std::to_string(id));
  bytes.reserve(codepoints.size());
  for (const uni::CodepointSpan &codepoint : codepoints) {
    const auto byte =
        byte_decoder.find(static_cast<std::uint32_t>(codepoint.value));
    if (byte == byte_decoder.end()) {
      throw std::invalid_argument(
          "Tokenizer::decode token id " + std::to_string(id) +
          " contains a character outside the byte-level alphabet");
    }
    bytes.push_back(byte->second);
  }
  return bytes;
}

std::array<std::string, 256> build_byte_level_encoder() {
  std::array<std::string, 256> encoder;
  std::uint32_t next = 256;
  for (int byte = 0; byte <= std::numeric_limits<unsigned char>::max();
       ++byte) {
    const bool visible = (byte >= 33 && byte <= 126) ||
                         (byte >= 161 && byte <= 172) ||
                         (byte >= 174 && byte <= 255);
    const std::uint32_t codepoint =
        visible ? static_cast<std::uint32_t>(byte) : next++;
    encoder[static_cast<unsigned char>(byte)] =
        uni::codepoint_to_utf8(static_cast<std::int32_t>(codepoint));
  }
  return encoder;
}

bool is_newline(std::int32_t codepoint) noexcept {
  return codepoint == '\r' || codepoint == '\n';
}

template <BpeSplit Split>
bool is_word_letter(std::int32_t codepoint) noexcept {
  return uni::is_letter(codepoint) ||
         (Split == BpeSplit::LetterMarkDigit1 && uni::is_mark(codepoint));
}

bool is_non_newline_non_letter_non_number(std::int32_t codepoint) noexcept {
  return !is_newline(codepoint) && !uni::is_letter(codepoint) &&
         !uni::is_number(codepoint);
}

template <BpeSplit Split> bool is_symbol(std::int32_t codepoint) noexcept {
  return !uni::is_whitespace(codepoint) && !is_word_letter<Split>(codepoint) &&
         !uni::is_number(codepoint);
}

bool ascii_ci_matches(std::string_view text, std::size_t offset,
                      std::string_view suffix) {
  if (offset + suffix.size() > text.size()) {
    return false;
  }
  for (std::size_t i = 0; i < suffix.size(); ++i) {
    const unsigned char lhs = static_cast<unsigned char>(text[offset + i]);
    const unsigned char rhs = static_cast<unsigned char>(suffix[i]);
    if (std::tolower(lhs) != std::tolower(rhs)) {
      return false;
    }
  }
  return true;
}

uni::CodepointSpan input_codepoint_at(std::string_view text,
                                      std::size_t offset) {
  return uni::utf8_codepoint_at(text, offset, "Tokenizer::encode input");
}

template <BpeSplit Split>
std::size_t word_end(std::string_view text, std::size_t begin) {
  const uni::CodepointSpan first = input_codepoint_at(text, begin);
  const std::size_t after_first = begin + first.length;
  const std::int32_t cp = first.value;

  if (cp == '\'') {
    // Unicode case-insensitive 's also matches LONG S (U+017F).
    if (text.substr(after_first).starts_with("\xC5\xBF")) {
      return after_first + 2;
    }
    constexpr std::string_view suffixes[] = {"s", "t",  "re", "ve",
                                             "m", "ll", "d"};
    for (std::string_view suffix : suffixes) {
      if (ascii_ci_matches(text, after_first, suffix)) {
        return after_first + suffix.size();
      }
    }
  }

  const bool has_next = after_first < text.size();
  const std::int32_t next =
      has_next ? input_codepoint_at(text, after_first).value : 0;
  if (is_word_letter<Split>(cp) ||
      (is_non_newline_non_letter_non_number(cp) && has_next &&
       is_word_letter<Split>(next))) {
    std::size_t end = is_word_letter<Split>(cp) ? begin : after_first;
    while (end < text.size()) {
      const uni::CodepointSpan value = input_codepoint_at(text, end);
      if (!is_word_letter<Split>(value.value)) {
        break;
      }
      end += value.length;
    }
    return end;
  }

  if (uni::is_number(cp)) {
    std::size_t end = after_first;
    if constexpr (Split == BpeSplit::LetterDigit3) {
      for (int count = 1; count < 3 && end < text.size(); ++count) {
        const auto value = input_codepoint_at(text, end);
        if (!uni::is_number(value.value)) {
          break;
        }
        end += value.length;
      }
    }
    return end;
  }

  if ((cp == ' ' && has_next && is_symbol<Split>(next)) ||
      is_symbol<Split>(cp)) {
    std::size_t end = cp == ' ' ? after_first : begin;
    while (end < text.size()) {
      const uni::CodepointSpan value = input_codepoint_at(text, end);
      if (!is_symbol<Split>(value.value)) {
        break;
      }
      end += value.length;
    }
    while (end < text.size()) {
      const uni::CodepointSpan value = input_codepoint_at(text, end);
      if (!is_newline(value.value)) {
        break;
      }
      end += value.length;
    }
    return end;
  }

  if (uni::is_whitespace(cp)) {
    std::size_t end = begin;
    std::size_t last_begin = begin;
    std::size_t last_newline_end = std::string_view::npos;
    std::size_t count = 0;
    while (end < text.size()) {
      const uni::CodepointSpan value = input_codepoint_at(text, end);
      if (!uni::is_whitespace(value.value)) {
        break;
      }
      last_begin = end;
      end += value.length;
      ++count;
      if (is_newline(value.value)) {
        last_newline_end = end;
      }
    }
    if (last_newline_end != std::string_view::npos) {
      return last_newline_end;
    }
    if (end == text.size()) {
      return end;
    }
    return count >= 2 ? last_begin : end;
  }

  return after_first;
}

bool is_deepseek_cjk(std::int32_t codepoint) noexcept {
  return (codepoint >= 0x4E00 && codepoint <= 0x9FA5) ||
         (codepoint >= 0x3040 && codepoint <= 0x309F) ||
         (codepoint >= 0x30A0 && codepoint <= 0x30FF);
}

bool is_ascii_punct(std::int32_t codepoint) noexcept {
  return (codepoint >= 0x21 && codepoint <= 0x2F) ||
         (codepoint >= 0x3A && codepoint <= 0x40) ||
         (codepoint >= 0x5B && codepoint <= 0x60) ||
         (codepoint >= 0x7B && codepoint <= 0x7E);
}

bool is_ascii_alpha(std::int32_t codepoint) noexcept {
  return (codepoint >= 'A' && codepoint <= 'Z') ||
         (codepoint >= 'a' && codepoint <= 'z');
}

bool is_dsv3_lm(std::int32_t codepoint) noexcept {
  return uni::is_letter(codepoint) || uni::is_mark(codepoint);
}

bool is_dsv3_ps(std::int32_t codepoint) noexcept {
  return uni::is_punctuation(codepoint) || uni::is_symbol(codepoint);
}

bool is_dsv3_lm_prefix(std::int32_t codepoint) noexcept {
  return !is_newline(codepoint) && !uni::is_letter(codepoint) &&
         !is_dsv3_ps(codepoint);
}

std::size_t dsv3_pass3_match_at(std::string_view piece, std::size_t pos) {
  const uni::CodepointSpan first = input_codepoint_at(piece, pos);
  const std::size_t after_first = pos + first.length;
  const std::int32_t cp0 = first.value;
  const bool has_next = after_first < piece.size();
  const std::int32_t cp1 =
      has_next ? input_codepoint_at(piece, after_first).value : 0;

  if (is_ascii_punct(cp0) && has_next && is_ascii_alpha(cp1)) {
    std::size_t end = after_first;
    while (end < piece.size()) {
      const auto value = input_codepoint_at(piece, end);
      if (!is_ascii_alpha(value.value)) {
        break;
      }
      end += value.length;
    }
    return end;
  }

  if (is_dsv3_lm(cp0) ||
      (is_dsv3_lm_prefix(cp0) && has_next && is_dsv3_lm(cp1))) {
    std::size_t end = is_dsv3_lm(cp0) ? pos : after_first;
    while (end < piece.size()) {
      const auto value = input_codepoint_at(piece, end);
      if (!is_dsv3_lm(value.value)) {
        break;
      }
      end += value.length;
    }
    return end;
  }

  if (is_dsv3_ps(cp0) || (cp0 == ' ' && has_next && is_dsv3_ps(cp1))) {
    std::size_t end = (cp0 == ' ') ? after_first : pos;
    while (end < piece.size()) {
      const auto value = input_codepoint_at(piece, end);
      if (!is_dsv3_ps(value.value)) {
        break;
      }
      end += value.length;
    }
    while (end < piece.size()) {
      const auto value = input_codepoint_at(piece, end);
      if (!is_newline(value.value)) {
        break;
      }
      end += value.length;
    }
    return end;
  }

  if (uni::is_whitespace(cp0)) {
    std::size_t end = pos;
    std::size_t last_begin = pos;
    std::size_t last_newline_end = std::string_view::npos;
    std::size_t count = 0;
    while (end < piece.size()) {
      const auto value = input_codepoint_at(piece, end);
      if (!uni::is_whitespace(value.value)) {
        break;
      }
      last_begin = end;
      end += value.length;
      ++count;
      if (is_newline(value.value)) {
        last_newline_end = end;
      }
    }
    if (last_newline_end != std::string_view::npos) {
      return last_newline_end;
    }
    if (end == piece.size()) {
      return end;
    }
    return count >= 2 ? last_begin : end;
  }

  return 0;
}

std::size_t deepseek_v3_word_end(std::string_view text, std::size_t begin) {
  const uni::CodepointSpan first = input_codepoint_at(text, begin);
  if (uni::is_number(first.value)) {
    std::size_t end = begin + first.length;
    for (int count = 1; count < 3 && end < text.size(); ++count) {
      const auto value = input_codepoint_at(text, end);
      if (!uni::is_number(value.value)) {
        break;
      }
      end += value.length;
    }
    return end;
  }

  std::size_t piece_end = begin + first.length;
  if (is_deepseek_cjk(first.value)) {
    while (piece_end < text.size()) {
      const auto value = input_codepoint_at(text, piece_end);
      if (!is_deepseek_cjk(value.value)) {
        break;
      }
      piece_end += value.length;
    }
  } else {
    while (piece_end < text.size()) {
      const auto value = input_codepoint_at(text, piece_end);
      if (uni::is_number(value.value) || is_deepseek_cjk(value.value)) {
        break;
      }
      piece_end += value.length;
    }
  }

  const std::string_view piece = text.substr(begin, piece_end - begin);
  const std::size_t m = dsv3_pass3_match_at(piece, 0);
  if (m > 0) {
    return begin + m;
  }
  std::size_t pos = input_codepoint_at(piece, 0).length;
  while (pos < piece.size()) {
    if (dsv3_pass3_match_at(piece, pos) > 0) {
      break;
    }
    pos += input_codepoint_at(piece, pos).length;
  }
  return begin + pos;
}

bool is_muse_u(std::int32_t codepoint) noexcept {
  return (uni::is_letter(codepoint) && !uni::is_lower_letter(codepoint)) ||
         uni::is_mark(codepoint);
}

bool is_muse_l(std::int32_t codepoint) noexcept {
  return (uni::is_letter(codepoint) &&
          !uni::is_upper_or_title_letter(codepoint)) ||
         uni::is_mark(codepoint);
}

bool is_muse_sym(std::int32_t codepoint) noexcept {
  return !uni::is_whitespace(codepoint) && !uni::is_letter(codepoint) &&
         !uni::is_number(codepoint);
}

std::size_t consume_optional_contraction(std::string_view text,
                                         std::size_t pos) {
  if (pos >= text.size()) {
    return pos;
  }
  const uni::CodepointSpan first = input_codepoint_at(text, pos);
  if (first.value != '\'') {
    return pos;
  }
  const std::size_t after_first = pos + first.length;
  // Unicode case-insensitive 's also matches LONG S (U+017F).
  if (text.substr(after_first).starts_with("\xC5\xBF")) {
    return after_first + 2;
  }
  constexpr std::string_view suffixes[] = {"s", "t", "re", "ve", "m", "ll", "d"};
  for (std::string_view suffix : suffixes) {
    if (ascii_ci_matches(text, after_first, suffix)) {
      return after_first + suffix.size();
    }
  }
  return pos;
}

std::size_t muse_match_u_star_l_plus(std::string_view text, std::size_t start) {
  std::size_t end = start;
  std::size_t last_l_end = std::string_view::npos;
  while (end < text.size()) {
    const uni::CodepointSpan value = input_codepoint_at(text, end);
    if (!is_muse_u(value.value)) {
      break;
    }
    end += value.length;
    if (is_muse_l(value.value)) {
      last_l_end = end;
    }
  }
  if (end < text.size() && is_muse_l(input_codepoint_at(text, end).value)) {
    while (end < text.size()) {
      const uni::CodepointSpan value = input_codepoint_at(text, end);
      if (!is_muse_l(value.value)) {
        break;
      }
      end += value.length;
    }
    return end;
  }
  return last_l_end;
}

std::size_t muse_match_u_plus_l_star(std::string_view text, std::size_t start) {
  if (start >= text.size()) {
    return std::string_view::npos;
  }
  const uni::CodepointSpan first = input_codepoint_at(text, start);
  if (!is_muse_u(first.value)) {
    return std::string_view::npos;
  }
  std::size_t end = start + first.length;
  while (end < text.size()) {
    const uni::CodepointSpan value = input_codepoint_at(text, end);
    if (!is_muse_u(value.value)) {
      break;
    }
    end += value.length;
  }
  while (end < text.size()) {
    const uni::CodepointSpan value = input_codepoint_at(text, end);
    if (!is_muse_l(value.value)) {
      break;
    }
    end += value.length;
  }
  return end;
}

// [MODEL:Muse-Glimmer-1.5-30B] Implements kMuseGlimmerSplitPattern exactly.
std::size_t muse_glimmer_word_end(std::string_view text, std::size_t begin) {
  const uni::CodepointSpan first = input_codepoint_at(text, begin);
  const std::size_t after_first = begin + first.length;
  const std::int32_t cp = first.value;
  const bool has_next = after_first < text.size();
  const std::int32_t next =
      has_next ? input_codepoint_at(text, after_first).value : 0;

  if (is_non_newline_non_letter_non_number(cp)) {
    if (const std::size_t m = muse_match_u_star_l_plus(text, after_first);
        m != std::string_view::npos) {
      return consume_optional_contraction(text, m);
    }
  }
  if (const std::size_t m = muse_match_u_star_l_plus(text, begin);
      m != std::string_view::npos) {
    return consume_optional_contraction(text, m);
  }

  if (is_non_newline_non_letter_non_number(cp)) {
    if (const std::size_t m = muse_match_u_plus_l_star(text, after_first);
        m != std::string_view::npos) {
      return consume_optional_contraction(text, m);
    }
  }
  if (const std::size_t m = muse_match_u_plus_l_star(text, begin);
      m != std::string_view::npos) {
    return consume_optional_contraction(text, m);
  }

  if (uni::is_number(cp)) {
    std::size_t end = after_first;
    for (int count = 1; count < 3 && end < text.size(); ++count) {
      const auto value = input_codepoint_at(text, end);
      if (!uni::is_number(value.value)) {
        break;
      }
      end += value.length;
    }
    return end;
  }

  if ((cp == ' ' && has_next && is_muse_sym(next)) || is_muse_sym(cp)) {
    std::size_t end = (cp == ' ') ? after_first : begin;
    while (end < text.size()) {
      const uni::CodepointSpan value = input_codepoint_at(text, end);
      if (!is_muse_sym(value.value)) {
        break;
      }
      end += value.length;
    }
    while (end < text.size()) {
      const uni::CodepointSpan value = input_codepoint_at(text, end);
      if (!is_newline(value.value) && value.value != '/') {
        break;
      }
      end += value.length;
    }
    return end;
  }

  if (uni::is_whitespace(cp)) {
    std::size_t end = begin;
    std::size_t last_begin = begin;
    std::size_t last_newline_end = std::string_view::npos;
    std::size_t count = 0;
    while (end < text.size()) {
      const uni::CodepointSpan value = input_codepoint_at(text, end);
      if (!uni::is_whitespace(value.value)) {
        break;
      }
      last_begin = end;
      end += value.length;
      ++count;
      if (is_newline(value.value)) {
        last_newline_end = end;
      }
    }
    if (last_newline_end != std::string_view::npos) {
      return last_newline_end;
    }
    if (end == text.size()) {
      return end;
    }
    return count >= 2 ? last_begin : end;
  }

  return after_first;
}

std::size_t dispatch_word_end(BpeSplit split, std::string_view text,
                              std::size_t begin) {
  switch (split) {
  case BpeSplit::LetterMarkDigit1:
    return word_end<BpeSplit::LetterMarkDigit1>(text, begin);
  case BpeSplit::LetterDigit3:
    return word_end<BpeSplit::LetterDigit3>(text, begin);
  case BpeSplit::LetterDigit1:
    return word_end<BpeSplit::LetterDigit1>(text, begin);
  case BpeSplit::DeepSeekV3:
    return deepseek_v3_word_end(text, begin);
  case BpeSplit::MuseGlimmer:
    return muse_glimmer_word_end(text, begin);
  }
  return word_end<BpeSplit::LetterMarkDigit1>(text, begin);
}

bool is_stop_token_id(std::span<const int> stop_token_ids, int id) {
  return std::find(stop_token_ids.begin(), stop_token_ids.end(), id) !=
         stop_token_ids.end();
}

struct BpeNode {
  int symbol = -1;
  int previous = -1;
  int next = -1;
  std::size_t end = 0;
  std::uint32_t generation = 0;
  bool live = true;
};

struct BpeCandidate {
  int rank = 0;
  int left = -1;
  int right = -1;
  int result = -1;
  std::uint32_t left_generation = 0;
  std::uint32_t right_generation = 0;
};

struct BpeWordEnd {
  std::size_t normalized_offset = 0;
  std::size_t token_frontier = 0;
};

struct LaterBpeCandidate {
  bool operator()(const BpeCandidate &lhs,
                  const BpeCandidate &rhs) const noexcept {
    if (lhs.rank != rhs.rank) {
      return lhs.rank > rhs.rank;
    }
    return lhs.left > rhs.left;
  }
};

struct BpeScratch {
  std::vector<BpeNode> nodes;
  std::vector<BpeCandidate> candidates;
};

std::array<int, 256>
load_byte_token_ids(const std::unordered_map<std::string, int> &token_to_id) {
  static const std::array<std::string, 256> byte_encoder =
      build_byte_level_encoder();
  std::array<int, 256> ids;
  ids.fill(-1);
  for (std::size_t byte = 0; byte < ids.size(); ++byte) {
    const auto token = token_to_id.find(byte_encoder[byte]);
    if (token != token_to_id.end()) {
      ids[byte] = token->second;
    }
  }
  return ids;
}

constexpr std::size_t kCancelCheckByteStride = 16U * 1024U;
constexpr std::size_t kBpeSegmentBytes = 32U * 1024U;
constexpr std::size_t kBpeSegmentScanBytes = 8U * 1024U;
constexpr std::size_t kBpeSegmentCacheMaxBytes = 32U * 1024U * 1024U;

// [MODEL:Qwen4-35B-A3B] Stage 6B (WI-S2): rollback toggle for >32 KiB BPE
// segment caching (also disabled by master INFLIGHT_PREFIX_SHARE toggle).
[[nodiscard]] bool q4_s10_bpe_segment_cache_disabled() noexcept {
  if (const char *env =
          std::getenv("OMLX_M5_DISABLE_Q4_S10_INFLIGHT_PREFIX_SHARE");
      env != nullptr && std::string_view(env) == "1") {
    return true;
  }
  if (const char *env = std::getenv("OMLX_M5_DISABLE_Q4_S10_BPE_SEGMENT_CACHE");
      env != nullptr && std::string_view(env) == "1") {
    return true;
  }
  return false;
}

[[nodiscard]] bool is_ascii_alnum(unsigned char ch) noexcept {
  return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
         (ch >= '0' && ch <= '9');
}

// Safe cut predicate guaranteed invariant across uni::normalize_nfc and all
// three BpeSplit variants (LetterMarkDigit1, LetterDigit3, LetterDigit1).
[[nodiscard]] bool is_safe_bpe_segment_cut(std::string_view text,
                                           std::size_t cut) noexcept {
  if (cut == 0U || cut >= text.size()) {
    return false;
  }
  const unsigned char prev = static_cast<unsigned char>(text[cut - 1U]);
  const unsigned char next = static_cast<unsigned char>(text[cut]);
  // Rule 1: ASCII alphanumeric before ASCII space.
  if (is_ascii_alnum(prev) && next == ' ') {
    return true;
  }
  // Rule 2: Newline before non-whitespace ASCII printable (excluding '/' so
  // Muse-Glimmer Branch 4's [\r\n/]* cannot split across a segment cut).
  if (prev == '\n' && next >= 0x21U && next <= 0x7EU && next != '/') {
    return true;
  }
  // Rule 3: Newline before valid non-ASCII UTF-8 letter starter (non-mark).
  if (prev == '\n' && next >= 0x80U) {
    std::int32_t cp = -1;
    std::size_t len = 0U;
    if (next >= 0xC2U && next <= 0xDFU) {
      if (cut + 2U <= text.size()) {
        const unsigned char b1 = static_cast<unsigned char>(text[cut + 1U]);
        if ((b1 & 0xC0U) == 0x80U) {
          cp = ((next & 0x1FU) << 6U) | (b1 & 0x3FU);
          len = 2U;
        }
      }
    } else if (next >= 0xE0U && next <= 0xEFU) {
      if (cut + 3U <= text.size()) {
        const unsigned char b1 = static_cast<unsigned char>(text[cut + 1U]);
        const unsigned char b2 = static_cast<unsigned char>(text[cut + 2U]);
        if ((b1 & 0xC0U) == 0x80U && (b2 & 0xC0U) == 0x80U) {
          cp = ((next & 0x0FU) << 12U) | ((b1 & 0x3FU) << 6U) | (b2 & 0x3FU);
          if (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) {
            len = 3U;
          }
        }
      }
    } else if (next >= 0xF0U && next <= 0xF4U) {
      if (cut + 4U <= text.size()) {
        const unsigned char b1 = static_cast<unsigned char>(text[cut + 1U]);
        const unsigned char b2 = static_cast<unsigned char>(text[cut + 2U]);
        const unsigned char b3 = static_cast<unsigned char>(text[cut + 3U]);
        if ((b1 & 0xC0U) == 0x80U && (b2 & 0xC0U) == 0x80U &&
            (b3 & 0xC0U) == 0x80U) {
          cp = ((next & 0x07U) << 18U) | ((b1 & 0x3FU) << 12U) |
               ((b2 & 0x3FU) << 6U) | (b3 & 0x3FU);
          if (cp >= 0x10000 && cp <= 0x10FFFF) {
            len = 4U;
          }
        }
      }
    }
    if (len > 0U && uni::is_letter(cp) && !uni::is_mark(cp)) {
      return true;
    }
  }
  return false;
}

struct SegmentCacheKey {
  std::uint64_t lo = 0;
  std::uint64_t hi = 0;
  std::size_t size = 0;
  bool operator==(const SegmentCacheKey &) const noexcept = default;
};

struct SegmentCacheKeyHash {
  std::size_t operator()(const SegmentCacheKey &k) const noexcept {
    return static_cast<std::size_t>(k.lo ^ (k.hi * 0x9e3779b97f4a7c15ULL) ^
                                    (std::uint64_t(k.size) * 0xbf58476d1ce4e5b9ULL));
  }
};

[[nodiscard]] SegmentCacheKey hash_segment_key(std::string_view text) noexcept {
  std::uint64_t h1 = 0xcbf29ce484222325ULL;
  std::uint64_t h2 = 0x517cc1b727220a95ULL;
  for (unsigned char b : text) {
    h1 ^= std::uint64_t(b);
    h1 *= 0x100000001b3ULL;
    h2 ^= std::uint64_t(b) + 0x9e3779b97f4a7c15ULL;
    h2 *= 0x9e3779b185ebca87ULL;
    h2 = std::rotl(h2, 27);
  }
  auto mix = [](std::uint64_t x) noexcept {
    x ^= x >> 30U;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27U;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31U);
  };
  return SegmentCacheKey{.lo = mix(h1), .hi = mix(h2), .size = text.size()};
}

struct CachedBpeSegment {
  std::string text;
  std::vector<int> token_ids;
  std::size_t accounted_bytes = 0;
};

inline void check_cancelled(const std::function<bool()> *is_cancelled) {
  if (is_cancelled != nullptr && (*is_cancelled)()) {
    throw RequestCancelledException();
  }
}

bool append_normalized_bpe_ids(
    std::vector<int> &ids, std::string_view normalized,
    const BpePipeline &pipeline, const TokenBytesMap &whole_tokens,
    const BpeMergeTable &merge_rules,
    const std::array<int, 256> &byte_token_ids, std::size_t max_tokens,
    BpeScratch &scratch, std::vector<std::size_t> *token_ends = nullptr,
    std::vector<BpeWordEnd> *word_ends = nullptr,
    const std::function<bool()> *is_cancelled = nullptr) {
  if (normalized.empty()) {
    return true;
  }
  if (ids.size() == max_tokens) {
    return false;
  }
  check_cancelled(is_cancelled);

  std::size_t next_cancel_check = kCancelCheckByteStride;
  for (std::size_t begin = 0; begin < normalized.size();) {
    if (is_cancelled != nullptr && begin >= next_cancel_check) {
      if ((*is_cancelled)()) {
        throw RequestCancelledException();
      }
      next_cancel_check = begin + kCancelCheckByteStride;
    }
    const std::size_t end = dispatch_word_end(pipeline.split, normalized, begin);
    const std::string_view word(normalized.data() + begin, end - begin);
    if (pipeline.ignore_merges) {
      if (const auto found = whole_tokens.find(word);
          found != whole_tokens.end()) {
        ids.push_back(found->second);
        if (token_ends) {
          token_ends->push_back(end);
        }
        if (ids.size() == max_tokens) {
          return false;
        }
        if (word_ends) {
          word_ends->push_back({end, ids.size()});
        }
        begin = end;
        continue;
      }
    }
    auto &nodes = scratch.nodes;
    nodes.clear();
    nodes.reserve(word.size());
    for (std::size_t index = 0; index < word.size(); ++index) {
      const unsigned char byte = static_cast<unsigned char>(word[index]);
      const int symbol = byte_token_ids[byte];
      if (symbol < 0) {
        throw std::invalid_argument(
            "Tokenizer::encode produced byte symbol outside vocabulary");
      }
      nodes.push_back(
          BpeNode{.symbol = symbol,
                  .previous = index == 0 ? -1 : static_cast<int>(index - 1),
                  .next = index + 1 == word.size()
                              ? -1
                              : static_cast<int>(index + 1),
                  .end = index + 1});
    }

    auto &queue = scratch.candidates;
    queue.clear();
    const auto push_candidate = [&](int left, bool heap_ready) {
      if (left < 0 || !nodes[static_cast<std::size_t>(left)].live) {
        return;
      }
      const int right = nodes[static_cast<std::size_t>(left)].next;
      if (right < 0) {
        return;
      }
      const BpeMergeEntry *rule = merge_rules.find(
          merge_pair_key(nodes[static_cast<std::size_t>(left)].symbol,
                         nodes[static_cast<std::size_t>(right)].symbol));
      if (rule == nullptr) {
        return;
      }
      queue.push_back(BpeCandidate{
          .rank = rule->rank,
          .left = left,
          .right = right,
          .result = rule->result,
          .left_generation = nodes[static_cast<std::size_t>(left)].generation,
          .right_generation = nodes[static_cast<std::size_t>(right)].generation,
      });
      if (heap_ready) {
        std::push_heap(queue.begin(), queue.end(), LaterBpeCandidate{});
      }
    };
    for (std::size_t index = 0; index + 1 < nodes.size(); ++index) {
      push_candidate(static_cast<int>(index), false);
    }
    std::make_heap(queue.begin(), queue.end(), LaterBpeCandidate{});
    while (!queue.empty()) {
      std::pop_heap(queue.begin(), queue.end(), LaterBpeCandidate{});
      const BpeCandidate candidate = queue.back();
      queue.pop_back();
      BpeNode &left = nodes[static_cast<std::size_t>(candidate.left)];
      BpeNode &right = nodes[static_cast<std::size_t>(candidate.right)];
      if (!left.live || !right.live || left.next != candidate.right ||
          left.generation != candidate.left_generation ||
          right.generation != candidate.right_generation) {
        continue;
      }
      left.symbol = candidate.result;
      left.end = right.end;
      ++left.generation;
      left.next = right.next;
      right.live = false;
      ++right.generation;
      if (left.next >= 0) {
        nodes[static_cast<std::size_t>(left.next)].previous = candidate.left;
      }
      push_candidate(left.previous, true);
      push_candidate(candidate.left, true);
    }
    for (int node = nodes.empty() ? -1 : 0; node >= 0;
         node = nodes[static_cast<std::size_t>(node)].next) {
      ids.push_back(nodes[static_cast<std::size_t>(node)].symbol);
      if (token_ends != nullptr) {
        token_ends->push_back(begin +
                              nodes[static_cast<std::size_t>(node)].end);
      }
      if (ids.size() == max_tokens) {
        return false;
      }
    }
    if (word_ends != nullptr) {
      word_ends->push_back(
          BpeWordEnd{.normalized_offset = end, .token_frontier = ids.size()});
    }
    begin = end;
  }
  return true;
}

struct IndexedByteBoundary {
  std::size_t offset = 0;
  std::size_t index = 0;
};

bool append_ordinary_text(
    BoundaryEncodedText &encoded, std::string_view text,
    std::size_t text_offset, std::span<const IndexedByteBoundary> boundaries,
    const BpePipeline &pipeline, const TokenBytesMap &whole_tokens,
    const BpeMergeTable &merge_rules,
    const std::array<int, 256> &byte_token_ids, std::size_t max_tokens,
    BpeScratch &scratch,
    const std::function<bool()> *is_cancelled = nullptr) {
  const std::size_t token_base = encoded.input_ids.size();
  if (text.empty()) {
    for (const IndexedByteBoundary boundary : boundaries) {
      encoded.boundaries[boundary.index] = TokenBoundaryResult{
          .exact_frontier = token_base, .stable_frontier = token_base};
    }
    return true;
  }
  check_cancelled(is_cancelled);

  const std::string nfc =
      pipeline.normalize_nfc ? uni::normalize_nfc(text) : std::string{};
  const std::string_view normalized =
      pipeline.normalize_nfc ? std::string_view(nfc) : text;
  const bool has_internal_boundary = std::any_of(
      boundaries.begin(), boundaries.end(), [&](IndexedByteBoundary boundary) {
        const std::size_t local = boundary.offset - text_offset;
        return local != 0 && local != text.size();
      });
  std::vector<std::size_t> token_ends;
  std::vector<BpeWordEnd> word_ends;
  if (has_internal_boundary) {
    token_ends.reserve(normalized.size());
  }
  if (!append_normalized_bpe_ids(
          encoded.input_ids, normalized, pipeline, whole_tokens, merge_rules,
          byte_token_ids, max_tokens, scratch,
          has_internal_boundary ? &token_ends : nullptr,
          has_internal_boundary ? &word_ends : nullptr, is_cancelled)) {
    return false;
  }
  const std::size_t token_end = encoded.input_ids.size();
  if (!has_internal_boundary) {
    for (const IndexedByteBoundary boundary : boundaries) {
      const std::size_t frontier =
          boundary.offset == text_offset ? token_base : token_end;
      encoded.boundaries[boundary.index] = TokenBoundaryResult{
          .exact_frontier = frontier, .stable_frontier = frontier};
    }
    return true;
  }

  std::vector<std::size_t> normalized_boundaries(boundaries.size());
  if (!pipeline.normalize_nfc) {
    for (std::size_t i = 0; i < boundaries.size(); ++i) {
      normalized_boundaries[i] = boundaries[i].offset - text_offset;
    }
  } else {
    std::string independently_normalized;
    independently_normalized.reserve(normalized.size());
    std::size_t raw_begin = 0;
    for (std::size_t request = 0; request < boundaries.size(); ++request) {
      const std::size_t raw_end = boundaries[request].offset - text_offset;
      if (raw_end != raw_begin) {
        independently_normalized +=
            uni::normalize_nfc(text.substr(raw_begin, raw_end - raw_begin));
        raw_begin = raw_end;
      }
      normalized_boundaries[request] = independently_normalized.size();
    }
    if (raw_begin != text.size()) {
      independently_normalized += uni::normalize_nfc(text.substr(raw_begin));
    }

    if (independently_normalized != normalized) {
      for (const IndexedByteBoundary boundary : boundaries) {
        const std::size_t local = boundary.offset - text_offset;
        if (local == 0 || local == text.size()) {
          const std::size_t frontier = local == 0 ? token_base : token_end;
          encoded.boundaries[boundary.index] = TokenBoundaryResult{
              .exact_frontier = frontier, .stable_frontier = frontier};
        } else {
          encoded.boundaries[boundary.index] = TokenBoundaryResult{
              .exact_frontier = std::nullopt, .stable_frontier = token_base};
        }
      }
      return true;
    }
  }

  std::size_t token_cursor = 0;
  std::size_t word_cursor = 0;
  std::size_t stable_frontier = token_base;
  for (std::size_t request = 0; request < boundaries.size(); ++request) {
    const std::size_t normalized_boundary = normalized_boundaries[request];
    while (token_cursor < token_ends.size() &&
           token_ends[token_cursor] <= normalized_boundary) {
      ++token_cursor;
    }
    while (word_cursor < word_ends.size() &&
           word_ends[word_cursor].normalized_offset <= normalized_boundary) {
      stable_frontier = word_ends[word_cursor].token_frontier;
      ++word_cursor;
    }
    const bool exact =
        normalized_boundary == 0 ||
        (token_cursor != 0 &&
         token_ends[token_cursor - 1] == normalized_boundary);
    const std::size_t frontier = token_base + token_cursor;
    encoded.boundaries[boundaries[request].index] = TokenBoundaryResult{
        .exact_frontier =
            exact ? std::optional<std::size_t>(frontier) : std::nullopt,
        .stable_frontier = stable_frontier};
  }
  return true;
}

} // namespace

class BpeSegmentCache {
public:
  [[nodiscard]] std::shared_ptr<const CachedBpeSegment>
  find(std::string_view text, const SegmentCacheKey &key) {
    std::shared_ptr<const CachedBpeSegment> candidate;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const auto it = index_.find(key);
      if (it == index_.end()) {
        return nullptr;
      }
      candidate = it->second->payload;
      if (candidate && candidate->text == text) {
        lru_.splice(lru_.begin(), lru_, it->second);
        hits_.fetch_add(1U, std::memory_order_relaxed);
        return candidate;
      }
    }
    return nullptr;
  }

  void insert(const SegmentCacheKey &key, std::string_view text,
              std::span<const int> ids) {
    const std::size_t entry_bytes = text.size() + ids.size() * sizeof(int);
    if (entry_bytes == 0U || entry_bytes > kBpeSegmentCacheMaxBytes) {
      return;
    }
    auto payload = std::make_shared<CachedBpeSegment>();
    payload->text.assign(text.data(), text.size());
    payload->token_ids.assign(ids.begin(), ids.end());
    payload->accounted_bytes = entry_bytes;

    std::lock_guard<std::mutex> lock(mutex_);
    if (const auto it = index_.find(key); it != index_.end()) {
      if (it->second->payload->text == text) {
        lru_.splice(lru_.begin(), lru_, it->second);
        return;
      }
      total_bytes_ -= it->second->payload->accounted_bytes;
      lru_.erase(it->second);
      index_.erase(it);
    }
    while (!lru_.empty() &&
           total_bytes_ + entry_bytes > kBpeSegmentCacheMaxBytes) {
      total_bytes_ -= lru_.back().payload->accounted_bytes;
      index_.erase(lru_.back().key);
      lru_.pop_back();
    }
    lru_.push_front(Entry{.key = key, .payload = std::move(payload)});
    index_.emplace(key, lru_.begin());
    total_bytes_ += entry_bytes;
  }

  void record_miss() noexcept {
    misses_.fetch_add(1U, std::memory_order_relaxed);
  }

  [[nodiscard]] std::uint64_t hits() const noexcept {
    return hits_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] std::uint64_t misses() const noexcept {
    return misses_.load(std::memory_order_relaxed);
  }

  void clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    index_.clear();
    lru_.clear();
    total_bytes_ = 0U;
  }

private:
  struct Entry {
    SegmentCacheKey key;
    std::shared_ptr<const CachedBpeSegment> payload;
  };
  std::mutex mutex_;
  std::list<Entry> lru_;
  std::unordered_map<SegmentCacheKey, std::list<Entry>::iterator,
                     SegmentCacheKeyHash>
      index_;
  std::size_t total_bytes_ = 0U;
  std::atomic<std::uint64_t> hits_{0};
  std::atomic<std::uint64_t> misses_{0};
};

Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer &&) noexcept = default;
Tokenizer &Tokenizer::operator=(Tokenizer &&) noexcept = default;

Tokenizer::Tokenizer(TokenizerResources resources)
    : segment_cache_(std::make_unique<BpeSegmentCache>()) {
  if (resources.tokenizer_json.empty()) {
    throw std::invalid_argument("tokenizer.json content is empty");
  }
  constexpr std::string_view tokenizer_label = "tokenizer.json";
  constexpr std::string_view tokenizer_config_label = "tokenizer_config.json";
  const Json root = read_json_asset(resources.tokenizer_json, tokenizer_label);
  const Json &model = require_object_field(root, "model", tokenizer_label);
  pipeline_ = parse_pipeline(root, model);

  VocabMetadata vocab_metadata = load_vocab(model, tokenizer_label);
  decoded_token_bytes_ = std::move(vocab_metadata.id_to_token);
  valid_token_ids_.resize(decoded_token_bytes_.size());
  for (const int id : vocab_metadata.occupied_ids) {
    valid_token_ids_.at(static_cast<std::size_t>(id)) = true;
  }
  added_tokens_ = load_added_tokens(
      root, tokenizer_label, pipeline_.normalize_nfc, decoded_token_bytes_,
      vocab_metadata.occupied_ids, vocab_metadata.token_to_id);
  if (!resources.tokenizer_config_json.empty()) {
    const Json tokenizer_config = read_json_asset(
        resources.tokenizer_config_json, tokenizer_config_label);
    if (!tokenizer_config.is_object()) {
      throw std::invalid_argument(
          "tokenizer_config.json must contain a JSON object");
    }
    merge_added_tokens_decoder(
        tokenizer_config, tokenizer_config_label, pipeline_.normalize_nfc,
        decoded_token_bytes_, vocab_metadata.occupied_ids,
        vocab_metadata.token_to_id, added_tokens_);
  }
  added_token_by_content_.reserve(added_tokens_.size());
  for (std::size_t index = 0; index < added_tokens_.size(); ++index) {
    const std::string &content = added_tokens_[index].content;
    if (!content.empty()) {
      added_token_candidates_[static_cast<unsigned char>(content.front())]
          .push_back(index);
      added_token_by_content_.emplace(content, added_tokens_[index].id);
    }
  }
  for (auto &candidates : added_token_candidates_) {
    std::sort(candidates.begin(), candidates.end(),
              [&](std::size_t left, std::size_t right) {
                return added_tokens_[left].content.size() >
                       added_tokens_[right].content.size();
              });
  }
  if (valid_token_ids_.size() < decoded_token_bytes_.size()) {
    valid_token_ids_.resize(decoded_token_bytes_.size());
  }
  std::vector<bool> added_token_ids(decoded_token_bytes_.size());
  special_token_ids_.resize(decoded_token_bytes_.size());
  for (const AddedToken &token : added_tokens_) {
    const auto index = static_cast<std::size_t>(token.id);
    valid_token_ids_.at(index) = true;
    added_token_ids.at(index) = true;
    special_token_ids_.at(index) = token.special;
  }
  for (std::size_t index = 0; index < decoded_token_bytes_.size(); ++index) {
    if (valid_token_ids_[index] && !added_token_ids[index]) {
      decoded_token_bytes_[index] = decode_byte_level_token(
          decoded_token_bytes_[index], static_cast<int>(index));
    }
  }
  bpe_merge_rules_ =
      load_bpe_merge_rules(model, tokenizer_label, vocab_metadata.token_to_id);
  byte_token_ids_ = load_byte_token_ids(vocab_metadata.token_to_id);
  if (pipeline_.ignore_merges) {
    whole_token_ids_.reserve(vocab_metadata.occupied_ids.size());
    for (const int id : vocab_metadata.occupied_ids) {
      whole_token_ids_.emplace(
          decoded_token_bytes_[static_cast<std::size_t>(id)], id);
    }
  }
}

std::vector<int> Tokenizer::encode(std::string_view text,
                                   EncodeOptions options) const {
  BoundaryEncodedText encoded =
      encode_with_boundaries(text, {}, std::move(options));
  return std::move(encoded.input_ids);
}

BoundaryEncodedText Tokenizer::encode_with_boundaries(
    std::string_view text, std::span<const std::size_t> byte_boundaries,
    EncodeOptions options, std::span<const ByteSpan> literal_spans) const {
  const std::function<bool()> *is_cancelled =
      options.is_cancelled ? &options.is_cancelled : nullptr;
  check_cancelled(is_cancelled);

  std::size_t previous_end = 0;
  for (const auto span : literal_spans) {
    if (span.begin < previous_end || span.begin >= span.end ||
        span.end > text.size()) {
      throw std::invalid_argument(
          "Tokenizer literal spans must be ordered disjoint input ranges");
    }
    previous_end = span.end;
  }
  BoundaryEncodedText encoded;
  encoded.boundaries.resize(byte_boundaries.size());
  std::vector<IndexedByteBoundary> boundaries;
  boundaries.reserve(byte_boundaries.size());
  for (std::size_t index = 0; index < byte_boundaries.size(); ++index) {
    if (byte_boundaries[index] > text.size()) {
      throw std::out_of_range("Tokenizer byte boundary exceeds input text");
    }
    boundaries.push_back(
        IndexedByteBoundary{.offset = byte_boundaries[index], .index = index});
  }
  std::stable_sort(boundaries.begin(), boundaries.end(),
                   [](IndexedByteBoundary lhs, IndexedByteBoundary rhs) {
                     return lhs.offset < rhs.offset;
                   });
  if (options.max_tokens == 0) {
    return encoded;
  }

  BpeScratch scratch;
  std::size_t boundary_cursor = 0;
  const auto boundary_end_through = [&](std::size_t offset) {
    std::size_t end = boundary_cursor;
    while (end < boundaries.size() && boundaries[end].offset <= offset) {
      ++end;
    }
    return end;
  };
  const auto append_ordinary = [&](std::size_t begin, std::size_t end) {
    const std::size_t request_end = boundary_end_through(end);
    const std::size_t span_len = end - begin;
    if (!q4_s10_bpe_segment_cache_disabled() && segment_cache_ != nullptr &&
        span_len >= kBpeSegmentBytes) {
      const std::string_view ordinary = text.substr(begin, span_len);
      std::size_t seg_start = 0U;
      bool complete = true;
      while (seg_start < ordinary.size()) {
        check_cancelled(is_cancelled);
        std::size_t seg_end = ordinary.size();
        bool cacheable_seg = false;
        if (ordinary.size() - seg_start >= kBpeSegmentBytes) {
          const std::size_t scan_begin = seg_start + kBpeSegmentBytes;
          const std::size_t scan_end =
              std::min(ordinary.size(), scan_begin + kBpeSegmentScanBytes);
          for (std::size_t cut = scan_begin; cut < scan_end; ++cut) {
            if (is_safe_bpe_segment_cut(ordinary, cut)) {
              seg_end = cut;
              cacheable_seg = true;
              break;
            }
          }
        }
        const std::size_t abs_start = begin + seg_start;
        const std::size_t abs_end = begin + seg_end;
        const std::size_t seg_bnd_end = boundary_end_through(abs_end);
        const auto seg_bnds =
            std::span<const IndexedByteBoundary>(boundaries)
                .subspan(boundary_cursor, seg_bnd_end - boundary_cursor);
        const bool has_internal_bnd = std::any_of(
            seg_bnds.begin(), seg_bnds.end(), [&](IndexedByteBoundary b) {
              return b.offset > abs_start && b.offset < abs_end;
            });
        const std::string_view seg = ordinary.substr(seg_start, seg_end - seg_start);
        if (cacheable_seg && !has_internal_bnd) {
          const std::size_t token_base = encoded.input_ids.size();
          const SegmentCacheKey key = hash_segment_key(seg);
          if (const auto cached = segment_cache_->find(seg, key)) {
            const std::size_t avail =
                (options.max_tokens > encoded.input_ids.size())
                    ? (options.max_tokens - encoded.input_ids.size())
                    : 0U;
            if (cached->token_ids.size() > avail) {
              encoded.input_ids.insert(encoded.input_ids.end(),
                                       cached->token_ids.begin(),
                                       cached->token_ids.begin() +
                                           static_cast<std::ptrdiff_t>(avail));
              complete = false;
              boundary_cursor = seg_bnd_end;
              break;
            }
            encoded.input_ids.insert(encoded.input_ids.end(),
                                     cached->token_ids.begin(),
                                     cached->token_ids.end());
            const std::size_t token_end = encoded.input_ids.size();
            for (const IndexedByteBoundary b : seg_bnds) {
              const std::size_t frontier =
                  (b.offset == abs_start) ? token_base : token_end;
              encoded.boundaries[b.index] = TokenBoundaryResult{
                  .exact_frontier = frontier, .stable_frontier = frontier};
            }
          } else {
            segment_cache_->record_miss();
            if (!append_ordinary_text(encoded, seg, abs_start, seg_bnds,
                                      pipeline_, whole_token_ids_,
                                      bpe_merge_rules_, byte_token_ids_,
                                      options.max_tokens, scratch,
                                      is_cancelled)) {
              complete = false;
              boundary_cursor = seg_bnd_end;
              break;
            }
            const std::size_t token_end = encoded.input_ids.size();
            segment_cache_->insert(
                key, seg,
                std::span<const int>(encoded.input_ids)
                    .subspan(token_base, token_end - token_base));
          }
        } else {
          if (!append_ordinary_text(encoded, seg, abs_start, seg_bnds,
                                    pipeline_, whole_token_ids_,
                                    bpe_merge_rules_, byte_token_ids_,
                                    options.max_tokens, scratch,
                                    is_cancelled)) {
            complete = false;
            boundary_cursor = seg_bnd_end;
            break;
          }
        }
        boundary_cursor = seg_bnd_end;
        seg_start = seg_end;
      }
      boundary_cursor = request_end;
      return complete;
    }
    const bool complete = append_ordinary_text(
        encoded, text.substr(begin, span_len), begin,
        std::span<const IndexedByteBoundary>(boundaries)
            .subspan(boundary_cursor, request_end - boundary_cursor),
        pipeline_, whole_token_ids_, bpe_merge_rules_, byte_token_ids_,
        options.max_tokens, scratch, is_cancelled);
    boundary_cursor = request_end;
    return complete;
  };

  if (!options.parse_added_tokens) {
    (void)append_ordinary(0, text.size());
    return encoded;
  }

  std::size_t ordinary_begin = 0;
  std::size_t pos = 0;
  std::size_t next_scan_cancel_check = kCancelCheckByteStride;
  while (pos < text.size()) {
    if (is_cancelled != nullptr && pos >= next_scan_cancel_check) {
      check_cancelled(is_cancelled);
      next_scan_cancel_check = pos + kCancelCheckByteStride;
    }
    const AddedToken *match_token = nullptr;
    const auto &candidates =
        added_token_candidates_[static_cast<unsigned char>(text[pos])];
    for (const std::size_t index : candidates) {
      const AddedToken &token = added_tokens_[index];
      if (token.content.size() <= text.size() - pos &&
          text.compare(pos, token.content.size(), token.content) == 0 &&
          !overlaps(literal_spans, pos, pos + token.content.size())) {
        match_token = &token;
        break;
      }
    }

    if (match_token == nullptr) {
      ++pos;
      continue;
    }

    if (!append_ordinary(ordinary_begin, pos)) {
      return encoded;
    }

    const std::size_t token_end = pos + match_token->content.size();
    const std::size_t stable_frontier = encoded.input_ids.size();
    while (boundary_cursor < boundaries.size() &&
           boundaries[boundary_cursor].offset < token_end) {
      encoded.boundaries[boundaries[boundary_cursor].index] =
          TokenBoundaryResult{.exact_frontier = std::nullopt,
                              .stable_frontier = stable_frontier};
      ++boundary_cursor;
    }
    encoded.input_ids.push_back(match_token->id);
    if (encoded.input_ids.size() == options.max_tokens) {
      return encoded;
    }
    while (boundary_cursor < boundaries.size() &&
           boundaries[boundary_cursor].offset == token_end) {
      encoded.boundaries[boundaries[boundary_cursor].index] =
          TokenBoundaryResult{.exact_frontier = encoded.input_ids.size(),
                              .stable_frontier = encoded.input_ids.size()};
      ++boundary_cursor;
    }
    pos = token_end;
    ordinary_begin = pos;
  }
  (void)append_ordinary(ordinary_begin, text.size());
  return encoded;
}

std::string Tokenizer::decode(std::span<const int> ids,
                              DecodeOptions options) const {
  std::string text;
  const std::size_t terminal_stop_index =
      (!ids.empty() && is_stop_token_id(options.stop_token_ids, ids.back()))
          ? ids.size() - 1
          : ids.size();

  for (std::size_t i = 0; i < ids.size(); ++i) {
    const int id = ids[i];
    if (i == terminal_stop_index) {
      continue;
    }
    text += decode_token_bytes(id, options.skip_special_tokens);
  }
  (void)uni::utf8_codepoints(text, "Tokenizer::decode reconstructed output");
  return text;
}

DecodedTokenView Tokenizer::decoded_token(int id) const {
  if (id < 0) {
    throw std::invalid_argument(
        "Tokenizer::decode received negative token id " + std::to_string(id));
  }
  const auto index = static_cast<std::size_t>(id);
  if (index >= decoded_token_bytes_.size() || index >= valid_token_ids_.size() ||
      !valid_token_ids_.at(index)) {
    throw std::out_of_range("Tokenizer::decode token id " + std::to_string(id) +
                            " is outside loaded vocabulary");
  }
  return DecodedTokenView{.bytes = decoded_token_bytes_[index],
                          .special = special_token_ids_[index]};
}

std::string_view Tokenizer::decode_token_bytes(int id,
                                               bool skip_special_tokens) const {
  const DecodedTokenView token = decoded_token(id);
  return skip_special_tokens && token.special ? std::string_view{}
                                              : token.bytes;
}

std::optional<int>
Tokenizer::lookup_token_id(std::string_view token_text) const noexcept {
  if (token_text.empty()) {
    return std::nullopt;
  }
  if (const auto it = added_token_by_content_.find(token_text);
      it != added_token_by_content_.end()) {
    return it->second;
  }
  if (!whole_token_ids_.empty()) {
    if (const auto it = whole_token_ids_.find(token_text);
        it != whole_token_ids_.end()) {
      return it->second;
    }
  }
  for (std::size_t id = 0; id < decoded_token_bytes_.size(); ++id) {
    if (valid_token_ids_[id] && decoded_token_bytes_[id] == token_text) {
      return static_cast<int>(id);
    }
  }
  return std::nullopt;
}

bool Tokenizer::is_special_token(int id) const noexcept {
  return id >= 0 && static_cast<std::size_t>(id) < special_token_ids_.size() &&
         special_token_ids_[static_cast<std::size_t>(id)];
}

bool Tokenizer::is_valid_token(int id) const noexcept {
  return id >= 0 && static_cast<std::size_t>(id) < valid_token_ids_.size() &&
         valid_token_ids_[static_cast<std::size_t>(id)];
}

bool Tokenizer::has_exact_token_domain(std::size_t size) const noexcept {
  return valid_token_ids_.size() == size &&
         std::find(valid_token_ids_.begin(), valid_token_ids_.end(), false) ==
             valid_token_ids_.end();
}

std::uint64_t Tokenizer::segment_cache_hits() const noexcept {
  return segment_cache_ ? segment_cache_->hits() : 0ULL;
}

std::uint64_t Tokenizer::segment_cache_misses() const noexcept {
  return segment_cache_ ? segment_cache_->misses() : 0ULL;
}

void Tokenizer::clear_segment_cache() const {
  if (segment_cache_) {
    segment_cache_->clear();
  }
}

} // namespace omlx::m5::serve
