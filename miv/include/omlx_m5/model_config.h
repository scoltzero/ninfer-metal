#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "omlx_m5/vision.h"

namespace omlx::m5 {

class ArtifactModel;

enum class LayerType {
  linear_attention,
  full_attention,
  mla_attention,
};

struct QuantizationSpec {
  std::int32_t bits = 4;
  std::int32_t group_size = 64;
  std::string mode = "affine";
};

struct QwenModelConfig {
  std::string model_type;
  std::string text_model_type;
  std::string dtype;
  std::int32_t hidden_size = 0;
  std::int32_t num_hidden_layers = 0;
  std::int32_t intermediate_size = 0;
  std::int32_t dense_intermediate_size = 0;
  std::int32_t first_k_dense_replace = 0;
  std::int32_t num_experts = 0;
  std::int32_t num_experts_per_token = 0;
  std::int32_t shared_expert_intermediate_size = 0;
  std::string moe_scoring_func = "softmax";
  std::int32_t moe_n_group = 1;
  std::int32_t moe_topk_group = 1;
  double routed_scaling_factor = 1.0;
  bool norm_topk_prob = true;
  bool is_qwen4_exp = false;
  bool gdn_gate_sigmoid = false;
  std::int32_t hc_count = 1, hc_lowrank = 0;
  std::vector<std::int32_t> ple_layer_ids; // zero-based runtime indices
  std::int32_t ple_embed_dim = 0, ple_conv_kernel_size = 0;
  std::int32_t ngram_size = 0, heads_per_ngram = 0, split_ngram_parts = 0;
  std::int32_t indexer_n_heads = 0, indexer_kv_heads = 0, indexer_head_dim = 0;
  std::int32_t indexer_budget = 0, indexer_compress_ratio = 0;
  bool is_mla = false;
  std::int32_t kv_lora_rank = 0;
  std::int32_t q_lora_rank = 0;
  std::int32_t qk_nope_head_dim = 0;
  std::int32_t qk_rope_head_dim = 0;
  std::int32_t v_head_dim = 0;
  std::int32_t vocab_size = 0;
  std::int32_t num_attention_heads = 0;
  std::int32_t num_key_value_heads = 0;
  std::int32_t head_dim = 0;
  std::int32_t linear_num_key_heads = 0;
  std::int32_t linear_num_value_heads = 0;
  std::int32_t linear_key_head_dim = 0;
  std::int32_t linear_value_head_dim = 0;
  std::int32_t linear_conv_kernel_dim = 0;
  std::int32_t max_position_embeddings = 0;
  std::int32_t eos_token_id = -1;
  double rms_norm_eps = 1.0e-6;
  double rope_theta = 10000.0;
  double partial_rotary_factor = 1.0;
  bool rope_interleaved = true;
  bool has_attn_output_gate = true;
  bool has_attn_output_gate_explicit = false;
  bool has_qk_norm = true;
  bool has_shared_expert_gate = true;
  bool tie_word_embeddings = false;
  std::vector<LayerType> layer_types;
  QuantizationSpec default_quantization;
  std::unordered_map<std::string, QuantizationSpec> quantization_overrides;
  // [VISION:Qwen-VL] Vision encoder, token boundaries, MRoPE sections, and
  // pixel budget configuration.
  QwenVisionConfig vision_config;

  [[nodiscard]] bool has_vision() const noexcept {
    return vision_config.enabled && vision_config.image_token_id >= 0 &&
           vision_config.vision_start_token_id >= 0 &&
           vision_config.vision_end_token_id >= 0 &&
           vision_config.out_hidden_size > 0;
  }

  [[nodiscard]] QuantizationSpec
  quantization_for(std::string_view module_name) const;
  [[nodiscard]] std::int32_t full_attention_layers() const;
  [[nodiscard]] std::int32_t linear_attention_layers() const;
  [[nodiscard]] std::int32_t mla_attention_layers() const;
};

[[nodiscard]] QwenModelConfig
load_qwen_model_config(const std::filesystem::path &config_path);
void apply_qwen_preprocessor_config(QwenModelConfig &config,
                                    const std::filesystem::path &model_dir);
void reconcile_qwen_config_with_artifact(QwenModelConfig &config,
                                         const ArtifactModel &artifact);
void validate_qwen38_27b_target(const QwenModelConfig &config);

} // namespace omlx::m5
