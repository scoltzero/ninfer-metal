#include "omlx_m5/model_config.h"

#include "omlx_m5/artifact.h"
#include "omlx_m5/materialization.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace omlx::m5 {

namespace {

using Json = nlohmann::json;

const Json *find_nonnull_field(const Json &primary, const Json &secondary,
                               std::string_view key) {
  if (const auto it = primary.find(key);
      it != primary.end() && !it->is_null()) {
    return &(*it);
  }
  if (&primary != &secondary) {
    if (const auto it = secondary.find(key);
        it != secondary.end() && !it->is_null()) {
      return &(*it);
    }
  }
  return nullptr;
}

std::optional<std::string> optional_string(const Json &value,
                                           std::string_view key) {
  const auto it = value.find(key);
  if (it == value.end() || it->is_null()) {
    return std::nullopt;
  }
  if (!it->is_string()) {
    throw std::runtime_error("invalid string model config field: " +
                             std::string(key));
  }
  return it->get<std::string>();
}

QuantizationSpec parse_quantization_spec(const Json &value,
                                         const QuantizationSpec &fallback,
                                         bool compact_ple = false) {
  QuantizationSpec result = fallback;
  const bool has_bits = value.contains("bits") && !value.at("bits").is_null();
  const bool has_group =
      value.contains("group_size") && !value.at("group_size").is_null();
  const bool has_mode = value.contains("mode") && !value.at("mode").is_null();
  const bool has_quant_method =
      value.contains("quant_method") && !value.at("quant_method").is_null();
  if (has_bits) {
    result.bits = value.at("bits").get<std::int32_t>();
  }
  if (has_group) {
    result.group_size = value.at("group_size").get<std::int32_t>();
  }
  if (has_mode) {
    result.mode = value.at("mode").get<std::string>();
  } else if (has_quant_method) {
    result.mode = value.at("quant_method").get<std::string>();
  } else if (result.bits != 4 || result.group_size != 32) {
    // MLX mixed MXFP4 configs omit mode on protected affine overrides.
    result.mode = "affine";
  }
  if (result.mode == "mxfp4") {
    if (!has_bits) {
      result.bits = 4;
    }
    if (!has_group) {
      result.group_size = 32;
    }
  } else if (result.mode == "mivfp4" || result.mode == "mivfp4e") {
    if (!has_bits) {
      result.bits = 4;
    }
    if (!has_group) {
      result.group_size = 64;
    }
  } else if (result.mode == "nvfp4" || result.mode == "compressed-tensors") {
    if (!has_bits) {
      result.bits = 4;
    }
    if (!has_group) {
      result.group_size = 16;
    }
  } else if (result.mode == "fp8") {
    if (!has_bits) {
      result.bits = 8;
    }
    if (!has_group) {
      result.group_size = 32;
      if (value.contains("weight_block_size") &&
          value.at("weight_block_size").is_array() &&
          !value.at("weight_block_size").empty() &&
          value.at("weight_block_size").at(0).is_number_integer()) {
        result.group_size = value.at("weight_block_size").at(0).get<std::int32_t>();
      }
    }
  } else if (result.mode == "mivt" || result.mode == "mivt25e") {
    if (!has_bits) {
      result.bits = 3;
    }
    if (!has_group) {
      result.group_size = 16;
    }
  } else if (result.mode == "affine" && !has_group &&
             result.group_size != 64 && result.group_size != 128) {
    result.group_size = 64;
  }
  const bool affine =
      result.mode == "affine" &&
      (result.bits == 3 || result.bits == 4 || result.bits == 5 ||
       result.bits == 6 || result.bits == 8) &&
      (result.group_size == 64 || result.group_size == 128 ||
       (compact_ple && result.group_size == 32 &&
        (result.bits == 4 || result.bits == 8)));
  const bool mxfp4 =
      result.mode == "mxfp4" && result.bits == 4 && result.group_size == 32;
  const bool mivfp4 = (result.mode == "mivfp4" || result.mode == "mivfp4e") &&
                      result.bits == 4 && result.group_size == 64;
  const bool nvfp4 =
      (result.mode == "nvfp4" || result.mode == "compressed-tensors") &&
      result.bits == 4 && (result.group_size == 16 || result.group_size == 32);
  const bool fp8 =
      result.mode == "fp8" && result.bits == 8 &&
      (result.group_size == 32 || result.group_size == 64 ||
       result.group_size == 128);
  const bool mivt =
      (result.mode == "mivt" || result.mode == "mivt25e") &&
      (result.bits == 2 || result.bits == 3) &&
      (result.group_size == 16 || result.group_size == 64);
  if (!affine && !mxfp4 && !mivfp4 && !nvfp4 && !fp8 && !mivt) {
    throw std::runtime_error("unsupported Qwen quantization specification");
  }
  return result;
}

std::int32_t required_positive_i32_fallback(const Json &primary,
                                            const Json &secondary,
                                            std::string_view key) {
  const Json *found = find_nonnull_field(primary, secondary, key);
  if (found == nullptr) {
    throw std::runtime_error("missing model config field: " + std::string(key));
  }
  if (!found->is_number_integer()) {
    throw std::runtime_error("invalid integer model config field: " +
                             std::string(key));
  }
  const auto parsed = found->get<std::int64_t>();
  if (parsed <= 0 || parsed > std::numeric_limits<std::int32_t>::max()) {
    throw std::runtime_error("model config field must be positive: " +
                             std::string(key));
  }
  return static_cast<std::int32_t>(parsed);
}

std::int32_t optional_i32_fallback(const Json &primary, const Json &secondary,
                                   std::string_view key,
                                   std::int32_t fallback) {
  const Json *found = find_nonnull_field(primary, secondary, key);
  if (found == nullptr) {
    return fallback;
  }
  if (!found->is_number_integer()) {
    throw std::runtime_error("invalid integer model config field: " +
                             std::string(key));
  }
  const auto parsed = found->get<std::int64_t>();
  if (parsed < std::numeric_limits<std::int32_t>::min() ||
      parsed > std::numeric_limits<std::int32_t>::max()) {
    throw std::runtime_error("integer model config field out of range: " +
                             std::string(key));
  }
  return static_cast<std::int32_t>(parsed);
}

double optional_double_fallback(const Json &primary, const Json &secondary,
                                std::string_view key, double fallback) {
  const Json *found = find_nonnull_field(primary, secondary, key);
  if (found == nullptr) {
    return fallback;
  }
  if (!found->is_number()) {
    throw std::runtime_error("invalid numeric model config field: " +
                             std::string(key));
  }
  return found->get<double>();
}

bool optional_bool_fallback(const Json &primary, const Json &secondary,
                            std::string_view key, bool fallback) {
  const Json *found = find_nonnull_field(primary, secondary, key);
  if (found == nullptr) {
    return fallback;
  }
  if (!found->is_boolean()) {
    throw std::runtime_error("invalid boolean model config field: " +
                             std::string(key));
  }
  return found->get<bool>();
}

// [MODEL:DeepSeek-V4.1-Flash] 64-bit integer and array config helpers.
std::int64_t optional_i64_fallback(const Json &primary, const Json &secondary,
                                   std::string_view key,
                                   std::int64_t fallback) {
  const Json *found = find_nonnull_field(primary, secondary, key);
  if (found == nullptr) {
    return fallback;
  }
  if (!found->is_number_integer()) {
    throw std::runtime_error("invalid int64 model config field: " +
                             std::string(key));
  }
  return found->get<std::int64_t>();
}

std::vector<std::int32_t> optional_i32_array_fallback(const Json &primary,
                                                      const Json &secondary,
                                                      std::string_view key) {
  const Json *found = find_nonnull_field(primary, secondary, key);
  if (found == nullptr) {
    return {};
  }
  if (!found->is_array()) {
    throw std::runtime_error("invalid array model config field: " +
                             std::string(key));
  }
  std::vector<std::int32_t> out;
  out.reserve(found->size());
  for (const auto &elem : *found) {
    if (!elem.is_number_integer()) {
      throw std::runtime_error("invalid integer element in model config array: " +
                               std::string(key));
    }
    const auto v = elem.get<std::int64_t>();
    if (v < std::numeric_limits<std::int32_t>::min() ||
        v > std::numeric_limits<std::int32_t>::max()) {
      throw std::runtime_error("integer array element out of range: " +
                               std::string(key));
    }
    out.push_back(static_cast<std::int32_t>(v));
  }
  return out;
}

std::vector<std::int64_t> optional_i64_array_fallback(const Json &primary,
                                                      const Json &secondary,
                                                      std::string_view key) {
  const Json *found = find_nonnull_field(primary, secondary, key);
  if (found == nullptr) {
    return {};
  }
  if (!found->is_array()) {
    throw std::runtime_error("invalid int64 array model config field: " +
                             std::string(key));
  }
  std::vector<std::int64_t> out;
  out.reserve(found->size());
  for (const auto &elem : *found) {
    if (!elem.is_number_integer()) {
      throw std::runtime_error("invalid int64 element in model config array: " +
                               std::string(key));
    }
    out.push_back(elem.get<std::int64_t>());
  }
  return out;
}

std::vector<double> optional_double_array_fallback(const Json &primary,
                                                   const Json &secondary,
                                                   std::string_view key) {
  const Json *found = find_nonnull_field(primary, secondary, key);
  if (found == nullptr) {
    return {};
  }
  if (!found->is_array()) {
    throw std::runtime_error("invalid numeric array model config field: " +
                             std::string(key));
  }
  std::vector<double> out;
  out.reserve(found->size());
  for (const auto &elem : *found) {
    if (!elem.is_number()) {
      throw std::runtime_error("invalid numeric element in model config array: " +
                               std::string(key));
    }
    const double v = elem.get<double>();
    if (!std::isfinite(v) || v < 0.0) {
      throw std::runtime_error("numeric array element invalid: " +
                               std::string(key));
    }
    out.push_back(v);
  }
  return out;
}

std::int32_t parse_eos_token_id_value(const Json &elem_or_val) {
  if (elem_or_val.is_null()) {
    return -1;
  }
  if (elem_or_val.is_number_integer()) {
    const auto parsed = elem_or_val.get<std::int64_t>();
    if (parsed < std::numeric_limits<std::int32_t>::min() ||
        parsed > std::numeric_limits<std::int32_t>::max()) {
      throw std::runtime_error("eos_token_id is out of range");
    }
    return static_cast<std::int32_t>(parsed);
  }
  if (elem_or_val.is_array()) {
    if (elem_or_val.empty()) {
      return -1;
    }
    for (const auto &elem : elem_or_val) {
      if (!elem.is_number_integer()) {
        throw std::runtime_error("eos_token_id array must contain integers");
      }
      const auto parsed = elem.get<std::int64_t>();
      if (parsed < std::numeric_limits<std::int32_t>::min() ||
          parsed > std::numeric_limits<std::int32_t>::max()) {
        throw std::runtime_error("eos_token_id array value is out of range");
      }
    }
    return static_cast<std::int32_t>(elem_or_val.front().get<std::int64_t>());
  }
  throw std::runtime_error(
      "eos_token_id must be an integer, integer array, or null");
}

std::int32_t parse_eos_token_id(const Json &text, const Json &root) {
  if (const auto it = text.find("eos_token_id"); it != text.end()) {
    return parse_eos_token_id_value(*it);
  }
  if (&text != &root) {
    if (const auto it = root.find("eos_token_id"); it != root.end()) {
      return parse_eos_token_id_value(*it);
    }
  }
  return -1;
}

} // namespace

QuantizationSpec
QwenModelConfig::quantization_for(std::string_view module_name) const {
  const auto it = quantization_overrides.find(std::string(module_name));
  return it == quantization_overrides.end() ? default_quantization : it->second;
}

std::int32_t QwenModelConfig::full_attention_layers() const {
  return static_cast<std::int32_t>(
      std::ranges::count(layer_types, LayerType::full_attention));
}

std::int32_t QwenModelConfig::linear_attention_layers() const {
  return static_cast<std::int32_t>(
      std::ranges::count(layer_types, LayerType::linear_attention));
}

std::int32_t QwenModelConfig::mla_attention_layers() const {
  return static_cast<std::int32_t>(
      std::ranges::count(layer_types, LayerType::mla_attention));
}

std::size_t QwenModelConfig::sliding_attention_layers() const noexcept {
  return static_cast<std::size_t>(std::ranges::count_if(
      layer_sliding_windows, [](std::uint32_t w) { return w > 0U; }));
}

std::uint32_t
QwenModelConfig::sliding_window_for_layer(std::size_t layer) const noexcept {
  return layer < layer_sliding_windows.size() ? layer_sliding_windows[layer]
                                              : 0U;
}

double
QwenModelConfig::rope_theta_for_layer(std::size_t layer) const noexcept {
  return layer < layer_rope_theta.size() ? layer_rope_theta[layer] : rope_theta;
}

// [MODEL:Muse-Glimmer-1.5-30B] Semantic + geometry gate (never bare shape).
bool QwenModelConfig::is_muse_glimmer_15_30b() const noexcept {
  return is_muse_glimmer && hidden_size == 6656 && num_hidden_layers == 52 &&
         num_attention_heads == 32 && num_key_value_heads == 2 &&
         head_dim == 128;
}

QwenModelConfig
load_qwen_model_config(const std::filesystem::path &config_path) {
  std::ifstream input(config_path);
  if (!input) {
    throw std::runtime_error("unable to open config " + config_path.string());
  }
  Json root;
  try {
    root = Json::parse(input);
  } catch (const Json::exception &error) {
    throw std::runtime_error("invalid model config JSON: " +
                             std::string(error.what()));
  }
  if (!root.is_object()) {
    throw std::runtime_error("model config root must be an object");
  }
  const bool has_text_config =
      root.contains("text_config") && !root.at("text_config").is_null();
  if (has_text_config && !root.at("text_config").is_object()) {
    throw std::runtime_error("model config text_config must be an object");
  }
  const auto &text = has_text_config ? root.at("text_config") : root;

  try {
    QwenModelConfig config;
    config.model_type = optional_string(root, "model_type")
                            .value_or(optional_string(text, "model_type").value_or(""));
    config.text_model_type =
        optional_string(text, "model_type").value_or(config.model_type);
    config.dtype = optional_string(text, "dtype")
                       .value_or(optional_string(text, "torch_dtype")
                                     .value_or(optional_string(root, "dtype")
                                                   .value_or(optional_string(root, "torch_dtype")
                                                                 .value_or("bfloat16"))));
    config.hidden_size =
        required_positive_i32_fallback(text, root, "hidden_size");
    config.num_hidden_layers =
        required_positive_i32_fallback(text, root, "num_hidden_layers");
    config.hc_count = optional_i32_fallback(text, root, "hc_count", 1);
    // [MODEL:DeepSeek-V4.1-Flash] Isolate DeepSeek-V4.1 detection explicitly
    // before Qwen4 so hc_count / MoE fields never collide.
    const auto is_dsv41_type = [](std::string_view mt) noexcept {
      return mt == "deepseek_v41" || mt == "deepseek_v41_text";
    };
    config.is_deepseek_v41 = is_dsv41_type(config.model_type) ||
                             is_dsv41_type(config.text_model_type);
    // [MODEL:Muse-Glimmer-1.5-30B] Explicit model_type detection (never bare shape).
    const auto is_muse_type = [](std::string_view mt) noexcept {
      return mt == "muse_glimmer" || mt == "muse_glimmer_text";
    };
    config.is_muse_glimmer = !config.is_deepseek_v41 &&
                             (is_muse_type(config.model_type) ||
                              is_muse_type(config.text_model_type));
    const auto is_qwen4_type = [](std::string_view mt) noexcept {
      return mt == "qwen4_exp" || mt == "qwen4_exp_text" || mt == "qwen4" ||
             mt == "qwen4_text" || mt == "qwen4_moe" || mt == "qwen4_moe_text";
    };
    config.is_qwen4_exp = !config.is_deepseek_v41 && !config.is_muse_glimmer &&
                          (is_qwen4_type(config.model_type) ||
                           is_qwen4_type(config.text_model_type) ||
                           config.hc_count > 1);
    if (config.is_deepseek_v41) {
      config.o_lora_rank = optional_i32_fallback(text, root, "o_lora_rank", 0);
      config.o_groups = optional_i32_fallback(text, root, "o_groups", 0);
      config.swiglu_limit =
          optional_double_fallback(text, root, "swiglu_limit", 0.0);
      config.sliding_window =
          optional_i32_fallback(text, root, "sliding_window", 0);
      config.moe_topk_method =
          optional_string(text, "topk_method")
              .value_or(optional_string(root, "topk_method").value_or(""));
      config.compress_ratios =
          optional_i32_array_fallback(text, root, "compress_ratios");
      if (!config.compress_ratios.empty() &&
          config.compress_ratios.size() <
              static_cast<std::size_t>(config.num_hidden_layers)) {
        throw std::runtime_error(
            "DeepSeek-V4.1 compress_ratios shorter than num_hidden_layers");
      }
      config.compress_rope_theta =
          optional_double_fallback(text, root, "compress_rope_theta", 0.0);
      config.kv_source_layer_ids =
          optional_i32_array_fallback(text, root, "kv_source_layer_ids");
      config.index_source_layer_ids =
          optional_i32_array_fallback(text, root, "index_source_layer_ids");
      config.index_n_heads =
          optional_i32_fallback(text, root, "index_n_heads", 0);
      config.index_head_dim =
          optional_i32_fallback(text, root, "index_head_dim", 0);
      config.index_topk = optional_i32_fallback(text, root, "index_topk", 0);
      config.candidate_source_layer_id =
          optional_i32_fallback(text, root, "candidate_source_layer_id", -1);
      config.candidate_topk_blocks =
          optional_i32_fallback(text, root, "candidate_topk_blocks", 0);
      config.candidate_block_size =
          optional_i32_fallback(text, root, "candidate_block_size", 0);
      config.hc_mult = optional_i32_fallback(text, root, "hc_mult", 1);
      if (config.hc_mult < 2) {
        throw std::runtime_error("DeepSeek-V4.1 requires hc_mult >= 2");
      }
      config.hc_sinkhorn_iters =
          optional_i32_fallback(text, root, "hc_sinkhorn_iters", 20);
      config.hc_eps = optional_double_fallback(text, root, "hc_eps", 1.0e-6);
      config.engram_layer_ids =
          optional_i32_array_fallback(text, root, "engram_layer_ids");
      config.engram_num_embeddings =
          optional_i64_array_fallback(text, root, "engram_num_embeddings");
      if (config.engram_num_embeddings.size() !=
          config.engram_layer_ids.size()) {
        throw std::runtime_error(
            "DeepSeek-V4.1 engram_num_embeddings length mismatch");
      }
      config.engram_max_ngram_size =
          optional_i32_fallback(text, root, "engram_max_ngram_size", 0);
      config.engram_vocab_size =
          optional_i64_fallback(text, root, "engram_vocab_size", 0);
      config.engram_n_heads =
          optional_i32_fallback(text, root, "engram_n_heads", 0);
      config.engram_head_dim =
          optional_i32_fallback(text, root, "engram_head_dim", 0);
      config.engram_pad_token_id =
          optional_i32_fallback(text, root, "engram_pad_token_id", -1);
      config.engram_compressed_vocab_size =
          optional_i32_fallback(text, root, "engram_compressed_vocab_size", 0);
      config.num_nextn_predict_layers =
          optional_i32_fallback(text, root, "num_nextn_predict_layers", 0);
      config.dspark_block_size =
          optional_i32_fallback(text, root, "dspark_block_size", 0);
      config.dspark_noise_token_id =
          optional_i32_fallback(text, root, "dspark_noise_token_id", -1);
      config.dspark_target_layer_ids =
          optional_i32_array_fallback(text, root, "dspark_target_layer_ids");
      config.dspark_markov_rank =
          optional_i32_fallback(text, root, "dspark_markov_rank", 0);
      config.dspark_n_routed_experts =
          optional_i32_fallback(text, root, "dspark_n_routed_experts", 0);
      config.dspark_num_experts_per_tok =
          optional_i32_fallback(text, root, "dspark_num_experts_per_tok", 0);
      config.has_official_fp4_kv = !config.kv_source_layer_ids.empty();
    }
    if (config.is_qwen4_exp) {
      const auto positive = [&](std::string_view key) {
        return required_positive_i32_fallback(text, root, key);
      };
      config.hc_lowrank = positive("hc_lowrank");
      if (config.hc_count < 2 ||
          int64_t(config.hc_count) * config.hidden_size > INT32_MAX)
        throw std::runtime_error("invalid hyper-connection width");
      const auto gate =
          optional_string(text, "output_gate_type").value_or("sigmoid");
      if (gate != "sigmoid" && gate != "silu")
        throw std::runtime_error("unsupported GDN output gate");
      config.gdn_gate_sigmoid = gate == "sigmoid";
      if (const auto *ids = find_nonnull_field(text, root, "ple_layer_ids")) {
        if (!ids->is_array())
          throw std::runtime_error("PLE layer IDs must be an array");
        for (const auto &id : *ids) {
          if (!id.is_number_integer() || id < 1 ||
              id > config.num_hidden_layers)
            throw std::runtime_error("PLE layer ID out of range");
          const auto layer = id.get<std::int32_t>() - 1;
          if (std::ranges::find(config.ple_layer_ids, layer) !=
              config.ple_layer_ids.end())
            throw std::runtime_error("duplicate PLE layer ID");
          config.ple_layer_ids.push_back(layer);
        }
      }
      if (!config.ple_layer_ids.empty()) {
        config.ple_embed_dim = positive("ple_embed_dim");
        config.ple_conv_kernel_size = positive("ple_conv_kernel_size");
        config.ngram_size = positive("ngram_size");
        config.heads_per_ngram = positive("heads_per_ngram");
        config.split_ngram_parts = positive("split_ngram_parts");
        const auto heads =
            int64_t(config.ngram_size - 1) * config.heads_per_ngram;
        if (heads < 1 || config.ple_embed_dim % heads ||
            int64_t(config.ple_conv_kernel_size - 1) * config.ngram_size >
                INT32_MAX)
          throw std::runtime_error("invalid PLE geometry");
      }
      config.indexer_n_heads = positive("indexer_n_heads");
      config.indexer_kv_heads = positive("indexer_kv_heads");
      config.indexer_head_dim = positive("indexer_head_dim");
      config.indexer_budget = positive("indexer_budget");
      config.indexer_compress_ratio = positive("indexer_compress_ratio");
      if (config.indexer_kv_heads != 1 ||
          config.indexer_budget % config.indexer_compress_ratio)
        throw std::runtime_error("invalid QSA indexer geometry");
    }
    config.num_experts = optional_i32_fallback(
        text, root, "num_experts",
        optional_i32_fallback(
            text, root, "n_routed_experts",
            optional_i32_fallback(text, root, "num_local_experts", 0)));
    config.num_experts_per_token = optional_i32_fallback(
        text, root, "num_experts_per_tok",
        optional_i32_fallback(text, root, "num_experts_per_token", 0));
    config.shared_expert_intermediate_size =
        optional_i32_fallback(text, root, "shared_expert_intermediate_size", 0);
    config.first_k_dense_replace =
        optional_i32_fallback(text, root, "first_k_dense_replace", 0);
    if (config.first_k_dense_replace < 0) {
      throw std::runtime_error("first_k_dense_replace cannot be negative");
    }
    config.kv_lora_rank = optional_i32_fallback(text, root, "kv_lora_rank", 0);
    config.q_lora_rank = optional_i32_fallback(text, root, "q_lora_rank", 0);
    config.qk_nope_head_dim =
        optional_i32_fallback(text, root, "qk_nope_head_dim", 0);
    config.qk_rope_head_dim =
        optional_i32_fallback(text, root, "qk_rope_head_dim", 0);
    config.v_head_dim = optional_i32_fallback(text, root, "v_head_dim", 0);
    config.is_mla = (config.kv_lora_rank > 0);
    if (config.is_mla &&
        (config.qk_nope_head_dim <= 0 || config.qk_rope_head_dim <= 0 ||
         config.v_head_dim <= 0 || config.q_lora_rank < 0)) {
      throw std::runtime_error("invalid DeepSeek MLA geometry");
    }
    const std::string default_scoring = config.is_mla ? "sigmoid" : "softmax";
    config.moe_scoring_func =
        optional_string(text, "scoring_func")
            .value_or(optional_string(root, "scoring_func")
                          .value_or(optional_string(text, "score_func")
                                        .value_or(optional_string(root, "score_func")
                                                      .value_or(default_scoring))));
    config.moe_n_group = optional_i32_fallback(text, root, "n_group", 1);
    config.moe_topk_group = optional_i32_fallback(text, root, "topk_group", 1);
    config.routed_scaling_factor =
        optional_double_fallback(text, root, "routed_scaling_factor", 1.0);
    config.norm_topk_prob =
        optional_bool_fallback(text, root, "norm_topk_prob", true);
    if (config.num_experts < 0 || config.num_experts_per_token < 0 ||
        config.shared_expert_intermediate_size < 0) {
      throw std::runtime_error("invalid MoE model geometry");
    }
    if (config.num_experts == 0) {
      config.num_experts_per_token = 0;
      config.intermediate_size = optional_i32_fallback(
          text, root, "intermediate_size",
          optional_i32_fallback(text, root, "moe_intermediate_size", 0));
      config.dense_intermediate_size = config.intermediate_size;
    } else if (config.num_experts < 2 ||
               config.num_experts >
                   ((config.is_qwen4_exp || config.is_deepseek_v41) ? 512 : 256) ||
               config.num_experts_per_token < 1 ||
               config.num_experts_per_token >
                   ((config.is_qwen4_exp || config.is_deepseek_v41) ? 16 : 8) ||
               config.num_experts_per_token > config.num_experts) {
      throw std::runtime_error("invalid MoE model geometry");
    } else {
      config.intermediate_size = optional_i32_fallback(
          text, root, "moe_intermediate_size",
          optional_i32_fallback(text, root, "intermediate_size", 0));
      config.dense_intermediate_size = optional_i32_fallback(
          text, root, "intermediate_size", config.intermediate_size);
      if (config.shared_expert_intermediate_size == 0) {
        const std::int32_t n_shared =
            optional_i32_fallback(text, root, "n_shared_experts", 0);
        if (n_shared > 0 && config.intermediate_size > 0) {
          config.shared_expert_intermediate_size =
              n_shared * config.intermediate_size;
        }
      }
    }
    if (config.intermediate_size <= 0) {
      throw std::runtime_error(
          "missing model config field: intermediate_size/moe_intermediate_size");
    }

    config.vocab_size =
        required_positive_i32_fallback(text, root, "vocab_size");
    config.num_attention_heads =
        required_positive_i32_fallback(text, root, "num_attention_heads");
    config.num_key_value_heads = optional_i32_fallback(
        text, root, "num_key_value_heads", config.num_attention_heads);
    if (config.num_key_value_heads <= 0 ||
        config.num_attention_heads % config.num_key_value_heads != 0) {
      throw std::runtime_error(
          "num_attention_heads must be divisible by num_key_value_heads");
    }
    if (find_nonnull_field(text, root, "head_dim") != nullptr) {
      config.head_dim = required_positive_i32_fallback(text, root, "head_dim");
    } else if (config.is_mla) {
      config.head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim;
    } else {
      if (config.hidden_size % config.num_attention_heads != 0) {
        throw std::runtime_error(
            "hidden_size must be divisible by num_attention_heads when head_dim is omitted");
      }
      config.head_dim = config.hidden_size / config.num_attention_heads;
    }

    if (config.sliding_window == 0) {
      config.sliding_window =
          optional_i32_fallback(text, root, "sliding_window", 0);
    }
    if (const Json *lt_field = find_nonnull_field(text, root, "layer_types");
        lt_field != nullptr) {
      if (!lt_field->is_array()) {
        throw std::runtime_error("layer_types must be an array");
      }
      const auto layer_types = lt_field->get<std::vector<std::string>>();
      if (layer_types.size() !=
          static_cast<std::size_t>(config.num_hidden_layers)) {
        throw std::runtime_error(
            "layer_types length does not match num_hidden_layers");
      }
      config.layer_types.reserve(layer_types.size());
      config.layer_sliding_windows.assign(layer_types.size(), 0U);
      for (std::size_t i = 0; i < layer_types.size(); ++i) {
        const auto &layer_type = layer_types[i];
        if (layer_type == "linear_attention") {
          config.layer_types.push_back(LayerType::linear_attention);
        } else if (layer_type == "full_attention" ||
                   (config.is_qwen4_exp &&
                    layer_type == "qwen_sparse_attention")) {
          config.layer_types.push_back(LayerType::full_attention);
        } else if (layer_type == "sliding_attention") {
          // Map sliding_attention to full_attention so existing GQA paths
          // stay unified; per-layer window length is tracked in layer_sliding_windows.
          config.layer_types.push_back(LayerType::full_attention);
          if (config.sliding_window > 0) {
            config.layer_sliding_windows[i] =
                static_cast<std::uint32_t>(config.sliding_window);
          }
        } else if (layer_type == "mla_attention") {
          config.layer_types.push_back(LayerType::mla_attention);
          config.is_mla = true;
        } else {
          throw std::runtime_error("unsupported Qwen layer type: " +
                                   layer_type);
        }
      }
    } else {
      config.layer_types.assign(
          static_cast<std::size_t>(config.num_hidden_layers),
          config.is_mla ? LayerType::mla_attention : LayerType::full_attention);
      config.layer_sliding_windows.assign(
          static_cast<std::size_t>(config.num_hidden_layers), 0U);
    }

    config.linear_num_key_heads =
        optional_i32_fallback(text, root, "linear_num_key_heads", 0);
    config.linear_num_value_heads =
        optional_i32_fallback(text, root, "linear_num_value_heads", 0);
    config.linear_key_head_dim =
        optional_i32_fallback(text, root, "linear_key_head_dim", 0);
    config.linear_value_head_dim =
        optional_i32_fallback(text, root, "linear_value_head_dim", 0);
    config.linear_conv_kernel_dim =
        optional_i32_fallback(text, root, "linear_conv_kernel_dim", 0);
    if (config.linear_attention_layers() > 0) {
      if (config.linear_num_key_heads <= 0 ||
          config.linear_num_value_heads <= 0 ||
          config.linear_key_head_dim <= 0 ||
          config.linear_value_head_dim <= 0 ||
          config.linear_conv_kernel_dim <= 0) {
        throw std::runtime_error(
            "linear_attention layers require positive linear_* geometry");
      }
      if (config.linear_num_value_heads % config.linear_num_key_heads != 0) {
        throw std::runtime_error(
            "linear_num_value_heads must be divisible by linear_num_key_heads");
      }
    } else if (config.linear_num_key_heads < 0 ||
               config.linear_num_value_heads < 0 ||
               config.linear_key_head_dim < 0 ||
               config.linear_value_head_dim < 0 ||
               config.linear_conv_kernel_dim < 0) {
      throw std::runtime_error("linear_* geometry fields cannot be negative");
    }

    if (find_nonnull_field(text, root, "max_position_embeddings") != nullptr) {
      config.max_position_embeddings =
          required_positive_i32_fallback(text, root, "max_position_embeddings");
    } else {
      config.max_position_embeddings = 32768;
    }
    config.eos_token_id = parse_eos_token_id(text, root);
    config.rms_norm_eps =
        optional_double_fallback(text, root, "rms_norm_eps", 1.0e-6);
    if (!std::isfinite(config.rms_norm_eps) || !(config.rms_norm_eps > 0.0)) {
      throw std::runtime_error("rms_norm_eps must be positive");
    }

    config.rope_theta =
        optional_double_fallback(text, root, "rope_theta", 10000.0);
    config.partial_rotary_factor =
        optional_double_fallback(text, root, "partial_rotary_factor", 1.0);
    if (const Json *rope_ptr = find_nonnull_field(text, root, "rope_parameters");
        rope_ptr != nullptr) {
      if (!rope_ptr->is_object()) {
        throw std::runtime_error("rope_parameters must be an object");
      }
      if (rope_ptr->contains("rope_theta") &&
          !rope_ptr->at("rope_theta").is_null()) {
        config.rope_theta = rope_ptr->at("rope_theta").get<double>();
      }
      if (rope_ptr->contains("partial_rotary_factor") &&
          !rope_ptr->at("partial_rotary_factor").is_null()) {
        config.partial_rotary_factor =
            rope_ptr->at("partial_rotary_factor").get<double>();
      }
      if (rope_ptr->contains("mrope_interleaved") &&
          !rope_ptr->at("mrope_interleaved").is_null()) {
        config.rope_interleaved = rope_ptr->at("mrope_interleaved").get<bool>();
      }
      if (rope_ptr->contains("mrope_section") &&
          rope_ptr->at("mrope_section").is_array() &&
          rope_ptr->at("mrope_section").size() == 3) {
        for (std::size_t idx = 0; idx < 3; ++idx) {
          config.vision_config.mrope_section[idx] =
              rope_ptr->at("mrope_section").at(idx).get<std::int32_t>();
        }
      }
    } else if (const Json *rs_ptr =
                   find_nonnull_field(text, root, "rope_scaling");
               rs_ptr != nullptr && rs_ptr->is_object()) {
      if (rs_ptr->contains("rope_theta") &&
          !rs_ptr->at("rope_theta").is_null()) {
        config.rope_theta = rs_ptr->at("rope_theta").get<double>();
      }
      if (rs_ptr->contains("partial_rotary_factor") &&
          !rs_ptr->at("partial_rotary_factor").is_null()) {
        config.partial_rotary_factor =
            rs_ptr->at("partial_rotary_factor").get<double>();
      }
      // [MODEL:DeepSeek-V4.1-Flash] Parse YaRN rope_scaling metadata.
      if (rs_ptr->contains("rope_type") && rs_ptr->at("rope_type").is_string()) {
        config.rope_scaling_type = rs_ptr->at("rope_type").get<std::string>();
      }
      config.rope_scaling_factor =
          optional_double_fallback(*rs_ptr, *rs_ptr, "factor", 1.0);
      config.rope_yarn_beta_fast =
          optional_double_fallback(*rs_ptr, *rs_ptr, "beta_fast", 32.0);
      config.rope_yarn_beta_slow =
          optional_double_fallback(*rs_ptr, *rs_ptr, "beta_slow", 1.0);
      config.rope_original_max_position_embeddings = optional_i32_fallback(
          *rs_ptr, *rs_ptr, "original_max_position_embeddings", 0);
    }
    if (!std::isfinite(config.rope_theta) || !(config.rope_theta > 0.0) ||
        !std::isfinite(config.partial_rotary_factor) ||
        !(config.partial_rotary_factor > 0.0) ||
        config.partial_rotary_factor > 1.0) {
      throw std::runtime_error("invalid RoPE parameters");
    }

    config.rope_interleaved =
        optional_bool_fallback(text, root, "rope_interleaved",
                               config.rope_interleaved);
    config.layer_rope_theta =
        optional_double_array_fallback(text, root, "layer_rope_theta");
    if (!config.layer_rope_theta.empty() &&
        config.layer_rope_theta.size() !=
            static_cast<std::size_t>(config.num_hidden_layers)) {
      throw std::runtime_error(
          "layer_rope_theta length does not match num_hidden_layers");
    }
    config.post_norm_eps =
        optional_double_fallback(text, root, "post_norm_eps",
                                 config.rms_norm_eps);
    config.qk_scale_factor =
        optional_double_fallback(text, root, "qk_scale_factor", 1.0);
    config.output_multiplier =
        optional_double_fallback(text, root, "output_multiplier", 1.0);
    config.final_logit_softcapping =
        optional_double_fallback(text, root, "final_logit_softcapping", 0.0);
    if (!std::isfinite(config.post_norm_eps) || !(config.post_norm_eps > 0.0) ||
        !std::isfinite(config.qk_scale_factor) ||
        !(config.qk_scale_factor > 0.0) ||
        !std::isfinite(config.output_multiplier) ||
        !std::isfinite(config.final_logit_softcapping) ||
        config.final_logit_softcapping < 0.0) {
      throw std::runtime_error("invalid Muse-Glimmer norm/scaling parameters");
    }
    // [MODEL:Muse-Glimmer-1.5-30B] Apply verified upstream semantic contract.
    if (config.is_muse_glimmer) {
      config.has_attn_output_gate = true;
      config.has_separate_attn_gate = true;
      config.has_qk_norm = false;
      config.has_weightless_qk_norm = true;
      config.has_embed_norm = true;
      config.has_sandwich_norm = true;
      config.layer_norm_offset = 1.0;
      config.final_norm_offset = 0.0;
      config.rope_interleaved = false;
      config.partial_rotary_factor = 1.0;
    } else {
      config.post_norm_eps = config.rms_norm_eps;
    }
    config.tie_word_embeddings =
        optional_bool_fallback(text, root, "tie_word_embeddings", false);
    if (const Json *gate_f =
            find_nonnull_field(text, root, "has_attn_output_gate");
        gate_f != nullptr) {
      if (!gate_f->is_boolean()) {
        throw std::runtime_error(
            "invalid boolean model config field: has_attn_output_gate");
      }
      config.has_attn_output_gate = gate_f->get<bool>();
      config.has_attn_output_gate_explicit = true;
    } else if (const Json *gate_alt =
                   find_nonnull_field(text, root, "attn_output_gate");
               gate_alt != nullptr) {
      if (!gate_alt->is_boolean()) {
        throw std::runtime_error(
            "invalid boolean model config field: attn_output_gate");
      }
      config.has_attn_output_gate = gate_alt->get<bool>();
      config.has_attn_output_gate_explicit = true;
    } else if (config.is_mla || config.is_deepseek_v41) {
      config.has_attn_output_gate = false;
    }
    config.has_qk_norm = optional_bool_fallback(
        text, root, "has_qk_norm",
        !config.is_mla && !config.is_deepseek_v41 && !config.is_muse_glimmer);
    config.has_shared_expert_gate = optional_bool_fallback(
        text, root, "has_shared_expert_gate",
        !config.is_mla && !config.is_deepseek_v41);

    const Json *quant_ptr = find_nonnull_field(root, text, "quantization");
    if (quant_ptr == nullptr) {
      quant_ptr = find_nonnull_field(root, text, "quantization_config");
    }
    if (quant_ptr != nullptr && quant_ptr->is_object()) {
      const auto &quantization = *quant_ptr;
      // [MODEL:DeepSeek-V4.1-Flash] Capture official mixed-precision metadata.
      if (config.is_deepseek_v41) {
        if (quantization.contains("weight_block_size") &&
            quantization.at("weight_block_size").is_array() &&
            quantization.at("weight_block_size").size() == 2) {
          config.official_fp8_block_size[0] =
              quantization.at("weight_block_size").at(0).get<std::int32_t>();
          config.official_fp8_block_size[1] =
              quantization.at("weight_block_size").at(1).get<std::int32_t>();
        }
        config.official_scale_fmt =
            optional_string(quantization, "scale_fmt").value_or("");
        config.official_expert_dtype =
            optional_string(quantization, "expert_dtype").value_or("");
      }
      const bool has_top_spec = quantization.contains("bits") ||
                                quantization.contains("group_size") ||
                                quantization.contains("mode") ||
                                quantization.contains("quant_method");
      if (has_top_spec) {
        const bool is_unquant_16 =
            quantization.contains("bits") &&
            quantization.at("bits").is_number_integer() &&
            quantization.at("bits").get<std::int64_t>() >= 16;
        if (!is_unquant_16) {
          config.default_quantization =
              parse_quantization_spec(quantization, QuantizationSpec{});
        }
      }
      for (const auto &[key, value] : quantization.items()) {
        if (!value.is_object()) {
          continue;
        }
        if (!value.contains("bits") && !value.contains("group_size") &&
            !value.contains("mode") && !value.contains("quant_method")) {
          continue;
        }
        if (value.contains("bits") && value.at("bits").is_number_integer() &&
            value.at("bits").get<std::int64_t>() >= 16) {
          continue;
        }
        config.quantization_overrides.emplace(
            key, parse_quantization_spec(
                     value, config.default_quantization,
                     config.is_qwen4_exp &&
                         key.find(".ple_embedding.ngram_embedding.shard") !=
                             std::string::npos));
      }
    }
    // [VISION:Qwen-VL] Parse multimodal token IDs and vision_config if present.
    config.vision_config.image_token_id =
        optional_i32_fallback(root, text, "image_token_id", -1);
    config.vision_config.vision_start_token_id =
        optional_i32_fallback(root, text, "vision_start_token_id", -1);
    config.vision_config.vision_end_token_id =
        optional_i32_fallback(root, text, "vision_end_token_id", -1);
    if (const auto vc_it = root.find("vision_config");
        vc_it != root.end() && vc_it->is_object()) {
      const Json &vc = *vc_it;
      auto &v = config.vision_config;
      v.enabled = true;
      v.hidden_size = optional_i32_fallback(vc, vc, "hidden_size", v.hidden_size);
      v.intermediate_size = optional_i32_fallback(
          vc, vc, "intermediate_size", v.intermediate_size);
      v.num_heads = optional_i32_fallback(
          vc, vc, "num_heads",
          optional_i32_fallback(vc, vc, "num_attention_heads", v.num_heads));
      v.depth = optional_i32_fallback(
          vc, vc, "depth",
          optional_i32_fallback(vc, vc, "num_hidden_layers", v.depth));
      v.in_channels = optional_i32_fallback(vc, vc, "in_channels", v.in_channels);
      v.patch_size = optional_i32_fallback(vc, vc, "patch_size", v.patch_size);
      v.temporal_patch_size = optional_i32_fallback(
          vc, vc, "temporal_patch_size", v.temporal_patch_size);
      v.spatial_merge_size = optional_i32_fallback(
          vc, vc, "spatial_merge_size", v.spatial_merge_size);
      v.num_position_embeddings = optional_i32_fallback(
          vc, vc, "num_position_embeddings", v.num_position_embeddings);
      v.out_hidden_size = optional_i32_fallback(
          vc, vc, "out_hidden_size",
          config.hidden_size > 0 ? config.hidden_size : v.out_hidden_size);
      v.norm_eps =
          optional_double_fallback(vc, vc, "layer_norm_eps", v.norm_eps);
      v.use_postshuffle_norm = optional_bool_fallback(
          vc, vc, "use_postshuffle_norm", v.use_postshuffle_norm);
      if (config.is_deepseek_v41) {
        v.downsample_ratio =
            optional_i32_fallback(vc, vc, "downsample_ratio", 0);
        v.max_image_tokens =
            optional_i32_fallback(vc, vc, "max_image_tokens", 0);
        v.rope_theta =
            optional_double_fallback(vc, vc, "rope_theta", v.rope_theta);
        if (const auto mp_it = vc.find("min_pixels");
            mp_it != vc.end() && mp_it->is_number_integer()) {
          v.min_pixels = mp_it->get<std::int64_t>();
        }
      }
      if (v.hidden_size <= 0 || v.intermediate_size <= 0 || v.num_heads <= 0 ||
          v.depth <= 0 || v.in_channels <= 0 || v.patch_size <= 0 ||
          v.temporal_patch_size <= 0 || v.spatial_merge_size <= 0 ||
          v.num_position_embeddings <= 0 || v.out_hidden_size <= 0 ||
          (v.hidden_size % v.num_heads) != 0) {
        throw std::runtime_error(
            "invalid vision_config geometry in config.json");
      }
    }
    return config;
  } catch (const Json::exception &error) {
    throw std::runtime_error("invalid model config JSON: " +
                             std::string(error.what()));
  }
}

void apply_qwen_preprocessor_config(QwenModelConfig &config,
                                    const std::filesystem::path &model_dir) {
  const auto pp_path = model_dir / "preprocessor_config.json";
  std::ifstream in(pp_path);
  if (!in.is_open()) {
    return;
  }
  const std::string json_text((std::istreambuf_iterator<char>(in)),
                              std::istreambuf_iterator<char>());
  if (json_text.empty()) {
    return;
  }
  try {
    const Json root = Json::parse(json_text);
    if (!root.is_object()) {
      return;
    }
    auto &v = config.vision_config;
    v.patch_size = optional_i32_fallback(root, root, "patch_size", v.patch_size);
    v.temporal_patch_size = optional_i32_fallback(
        root, root, "temporal_patch_size", v.temporal_patch_size);
    v.spatial_merge_size =
        optional_i32_fallback(root, root, "merge_size", v.spatial_merge_size);
    if (const auto size_it = root.find("size");
        size_it != root.end() && size_it->is_object()) {
      if (const auto s_it = size_it->find("shortest_edge");
          s_it != size_it->end() && s_it->is_number_integer()) {
        const auto val = s_it->get<std::int64_t>();
        if (val >= 65536LL && val <= 16777216LL) {
          v.min_pixels = val;
        }
      }
    }
    if (const auto mp_it = root.find("min_pixels");
        mp_it != root.end() && mp_it->is_number_integer()) {
      const auto val = mp_it->get<std::int64_t>();
      if (val >= 65536LL && val <= 16777216LL) {
        v.min_pixels = val;
      }
    }
    // Intentionally keep default max_pixels = 2073600 even when
    // preprocessor_config.json specifies longest_edge = 16777216; only
    // explicit LoadOptions::vision_max_pixels overrides up to 16777216.
    auto parse_vec3 = [&](std::string_view key, std::array<float, 3> &dst) {
      if (const auto it = root.find(key);
          it != root.end() && it->is_array() && it->size() == 3) {
        for (std::size_t i = 0; i < 3; ++i) {
          if (it->at(i).is_number()) {
            dst[i] = it->at(i).get<float>();
          }
        }
      }
    };
    parse_vec3("image_mean", v.image_mean);
    parse_vec3("image_std", v.image_std);
  } catch (const Json::exception &) {
    // Malformed optional preprocessor_config.json falls back cleanly to defaults.
  }
}

void reconcile_qwen_config_with_artifact(QwenModelConfig &config,
                                         const ArtifactModel &artifact) {
  const auto is_text_obj = [](const ArtifactObject &obj) {
    return classify_model_component(obj.name) == ModelComponent::text;
  };
  const auto find_text_suffix =
      [&](std::string_view suffix) -> const ArtifactObject * {
    for (const auto &obj : artifact.objects()) {
      if (!is_text_obj(obj)) {
        continue;
      }
      if (obj.name == suffix || obj.name.ends_with(suffix) ||
          obj.name == std::string(suffix) + ".weight" ||
          obj.name.ends_with(std::string(suffix) + ".weight")) {
        return &obj;
      }
    }
    return nullptr;
  };

  for (std::size_t layer = 0; layer < config.layer_types.size(); ++layer) {
    if (find_text_suffix("layers." + std::to_string(layer) +
                         ".linear_attn.in_proj_qkv") != nullptr) {
      config.layer_types[layer] = LayerType::linear_attention;
    } else if (find_text_suffix("layers." + std::to_string(layer) +
                                ".self_attn.kv_a_proj_with_mqa") != nullptr) {
      config.layer_types[layer] = LayerType::mla_attention;
      config.is_mla = true;
    }
  }
  if (config.is_mla) {
    config.has_attn_output_gate = false;
    config.has_qk_norm = false;
  }

  for (std::size_t layer = 0; layer < config.layer_types.size(); ++layer) {
    if (config.is_deepseek_v41) {
      break;
    }
    if (config.layer_types[layer] != LayerType::full_attention) {
      continue;
    }
    const std::string attn_prefix =
        "layers." + std::to_string(layer) + ".self_attn.";
    const ArtifactObject *q_obj = find_text_suffix(attn_prefix + "q_proj");
    if (q_obj != nullptr) {
      if (q_obj->shape.size() != 2) {
        throw std::invalid_argument("full-attention q_proj must be rank-2: " +
                                    q_obj->name);
      }
      const std::uint64_t q_base =
          static_cast<std::uint64_t>(config.num_attention_heads) *
          static_cast<std::uint64_t>(config.head_dim);
      const bool has_sep_gate =
          find_text_suffix(attn_prefix + "gate_proj") != nullptr;
      if (q_obj->shape[0] == q_base) {
        // [MODEL:Muse-Glimmer-1.5-30B] Separate self_attn.gate_proj [q, h]
        // keeps q_proj at q_base while enabling gated attention output.
        if (has_sep_gate) {
          config.has_attn_output_gate = true;
          config.has_separate_attn_gate = true;
        } else {
          config.has_attn_output_gate = false;
        }
      } else if (q_obj->shape[0] == 2ULL * q_base) {
        config.has_attn_output_gate = true;
        config.has_separate_attn_gate = false;
      } else {
        throw std::invalid_argument(
            "unexpected self_attn.q_proj out_features=" +
            std::to_string(q_obj->shape[0]) + " in " + q_obj->name +
            " (expected " + std::to_string(q_base) + " or " +
            std::to_string(2ULL * q_base) + ")");
      }
      const bool has_qn = find_text_suffix(attn_prefix + "q_norm") != nullptr;
      const bool has_kn = find_text_suffix(attn_prefix + "k_norm") != nullptr;
      if (has_qn != has_kn) {
        throw std::invalid_argument(
            "asymmetric self_attn q_norm/k_norm in artifact layer " +
            std::to_string(layer));
      }
      config.has_qk_norm = has_qn;
      break;
    }
  }

  if (config.num_experts == 0) {
    const ArtifactObject *mlp_gate = find_text_suffix(".mlp.gate_proj");
    if (mlp_gate == nullptr) {
      mlp_gate = find_text_suffix("layers.0.mlp.gate_proj");
    }
    if (mlp_gate != nullptr && mlp_gate->shape.size() == 2 &&
        mlp_gate->shape[0] > 0) {
      config.intermediate_size =
          static_cast<std::int32_t>(mlp_gate->shape[0]);
    }
  } else if (config.num_experts > 0) {
    const ArtifactObject *exp_gate =
        find_text_suffix(".mlp.switch_mlp.gate_proj");
    if (exp_gate == nullptr) {
      exp_gate = find_text_suffix("layers.0.mlp.switch_mlp.gate_proj");
    }
    if (exp_gate == nullptr) {
      exp_gate = find_text_suffix(".mlp.experts.gate_proj");
    }
    if (exp_gate == nullptr) {
      exp_gate = find_text_suffix("layers.0.mlp.experts.gate_proj");
    }
    if (exp_gate != nullptr && exp_gate->shape.size() == 3 &&
        exp_gate->shape[1] > 0) {
      config.intermediate_size =
          static_cast<std::int32_t>(exp_gate->shape[1]);
    }
    if (config.first_k_dense_replace > 0) {
      const ArtifactObject *dense_gate =
          find_text_suffix("layers.0.mlp.gate_proj");
      if (dense_gate != nullptr && dense_gate->shape.size() == 2 &&
          dense_gate->shape[0] > 0) {
        config.dense_intermediate_size =
            static_cast<std::int32_t>(dense_gate->shape[0]);
      }
    }
    const ArtifactObject *sh_gate_proj =
        find_text_suffix(".mlp.shared_expert.gate_proj");
    if (sh_gate_proj == nullptr) {
      sh_gate_proj = find_text_suffix("layers.0.mlp.shared_expert.gate_proj");
    }
    if (sh_gate_proj == nullptr) {
      sh_gate_proj = find_text_suffix(".mlp.shared_experts.gate_proj");
    }
    if (sh_gate_proj == nullptr) {
      sh_gate_proj = find_text_suffix("layers.0.mlp.shared_experts.gate_proj");
    }
    if (sh_gate_proj == nullptr && config.is_deepseek_v41) {
      sh_gate_proj = find_text_suffix(".ffn.shared_experts.w1");
      if (sh_gate_proj == nullptr) {
        sh_gate_proj = find_text_suffix("layers.0.ffn.shared_experts.w1");
      }
    }
    if (sh_gate_proj == nullptr) {
      config.shared_expert_intermediate_size = 0;
      config.has_shared_expert_gate = false;
    } else {
      if (sh_gate_proj->shape.size() == 2 && sh_gate_proj->shape[0] > 0) {
        config.shared_expert_intermediate_size =
            static_cast<std::int32_t>(sh_gate_proj->shape[0]);
      }
      const bool has_seg =
          find_text_suffix(".mlp.shared_expert_gate") != nullptr ||
          find_text_suffix("layers.0.mlp.shared_expert_gate") != nullptr;
      config.has_shared_expert_gate = has_seg;
    }
  }

  bool has_dedicated_lm_head = false;
  for (const auto &obj : artifact.objects()) {
    if (is_text_obj(obj) &&
        (obj.name == "lm_head" || obj.name == "lm_head.weight" ||
         obj.name.ends_with(".lm_head") ||
         obj.name.ends_with(".lm_head.weight") ||
         (config.is_deepseek_v41 &&
          (obj.name == "head" || obj.name == "head.weight" ||
           obj.name.ends_with(".head") ||
           obj.name.ends_with(".head.weight"))))) {
      has_dedicated_lm_head = true;
      break;
    }
  }
  if (!has_dedicated_lm_head) {
    config.tie_word_embeddings = true;
  }
}

void validate_qwen38_27b_target(const QwenModelConfig &config) {
  const bool valid =
      config.model_type == "qwen3_5" &&
      config.text_model_type == "qwen3_5_text" && config.dtype == "bfloat16" &&
      config.hidden_size == 5120 && config.num_hidden_layers == 64 &&
      config.intermediate_size == 17408 && config.vocab_size == 248320 &&
      config.num_attention_heads == 24 && config.num_key_value_heads == 4 &&
      config.head_dim == 256 && config.linear_num_key_heads == 16 &&
      config.linear_num_value_heads == 48 &&
      config.linear_key_head_dim == 128 &&
      config.linear_value_head_dim == 128 &&
      config.linear_conv_kernel_dim == 4 &&
      config.full_attention_layers() == 16 &&
      config.linear_attention_layers() == 48 &&
      config.default_quantization.bits == 4 &&
      config.default_quantization.group_size == 64 &&
      config.default_quantization.mode == "affine";
  if (!valid) {
    throw std::runtime_error(
        "model config does not match the fixed Qwen3.8-27B oQ4e target");
  }
}

} // namespace omlx::m5
