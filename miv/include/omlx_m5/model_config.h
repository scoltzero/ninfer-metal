#pragma once

#include <array>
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
  // [MODEL:DeepSeek-V4.1-Flash] Isolated CED + CSA2 + Sinkhorn HC + Engram +
  // DSpark MTP geometry & quantization fields.
  bool is_deepseek_v41 = false;
  std::int32_t o_lora_rank = 0;
  std::int32_t o_groups = 0;
  double swiglu_limit = 0.0;
  std::int32_t sliding_window = 0;
  std::string moe_topk_method;
  std::vector<std::int32_t> compress_ratios;
  double compress_rope_theta = 0.0;
  std::vector<std::int32_t> kv_source_layer_ids;
  std::vector<std::int32_t> index_source_layer_ids;
  std::int32_t index_n_heads = 0;
  std::int32_t index_head_dim = 0;
  std::int32_t index_topk = 0;
  std::int32_t candidate_source_layer_id = -1;
  std::int32_t candidate_topk_blocks = 0;
  std::int32_t candidate_block_size = 0;
  std::int32_t hc_mult = 1;
  std::int32_t hc_sinkhorn_iters = 0;
  double hc_eps = 1.0e-6;
  std::vector<std::int32_t> engram_layer_ids;
  std::vector<std::int64_t> engram_num_embeddings;
  std::int32_t engram_max_ngram_size = 0;
  std::int64_t engram_vocab_size = 0;
  std::int32_t engram_n_heads = 0;
  std::int32_t engram_head_dim = 0;
  std::int32_t engram_pad_token_id = -1;
  std::int32_t engram_compressed_vocab_size = 0;
  std::int32_t num_nextn_predict_layers = 0;
  std::int32_t dspark_block_size = 0;
  std::int32_t dspark_noise_token_id = -1;
  std::vector<std::int32_t> dspark_target_layer_ids;
  std::int32_t dspark_markov_rank = 0;
  std::int32_t dspark_n_routed_experts = 0;
  std::int32_t dspark_num_experts_per_tok = 0;
  std::string rope_scaling_type;
  double rope_scaling_factor = 1.0;
  double rope_yarn_beta_fast = 32.0;
  double rope_yarn_beta_slow = 1.0;
  std::int32_t rope_original_max_position_embeddings = 0;
  std::array<std::int32_t, 2> official_fp8_block_size{0, 0};
  std::string official_scale_fmt;
  std::string official_expert_dtype;
  bool has_official_fp4_kv = false;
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
  // [MODEL:Muse-Glimmer-1.5-30B] Semantic fields for Muse-Glimmer sandwich-norm
  // hybrid SWA-2048 + Global NoPE dense architecture.
  bool is_muse_glimmer = false;
  bool has_separate_attn_gate = false;
  bool has_embed_norm = false;
  bool has_weightless_qk_norm = false;
  bool has_sandwich_norm = false;
  double layer_norm_offset = 0.0;
  double final_norm_offset = 0.0;
  double post_norm_eps = 1.0e-5;
  double qk_scale_factor = 1.0;
  double output_multiplier = 1.0;
  double final_logit_softcapping = 0.0;
  std::vector<std::uint32_t> layer_sliding_windows;
  std::vector<double> layer_rope_theta;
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
  [[nodiscard]] std::size_t sliding_attention_layers() const noexcept;
  [[nodiscard]] std::uint32_t
  sliding_window_for_layer(std::size_t layer) const noexcept;
  [[nodiscard]] double rope_theta_for_layer(std::size_t layer) const noexcept;
  [[nodiscard]] bool is_muse_glimmer_15_30b() const noexcept;
};

[[nodiscard]] QwenModelConfig
load_qwen_model_config(const std::filesystem::path &config_path);
void apply_qwen_preprocessor_config(QwenModelConfig &config,
                                    const std::filesystem::path &model_dir);
void reconcile_qwen_config_with_artifact(QwenModelConfig &config,
                                         const ArtifactModel &artifact);
void validate_qwen38_27b_target(const QwenModelConfig &config);

} // namespace omlx::m5
