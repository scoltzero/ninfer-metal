#pragma once

// [MODEL:DeepSeek-V4.1-Flash] Physically isolated forward skeleton and Metal
// kernel dispatch helpers for DeepSeek-V4.1-Flash-1214 (Staggered 4-Stream
// Sinkhorn HC, CED 20+20 CSA2 + MLA, 384x6 MoE, Row-FP8 Engram, DSpark MTP,
// and ViT/Aligner Vision Tower). Must NEVER be merged into Qwen forward paths.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "omlx_m5/artifact.h"
#include "omlx_m5/deepseek_engram.h"
#include "omlx_m5/metal.h"
#include "omlx_m5/model_config.h"

namespace omlx::m5::dsv41 {

enum class PrecisionMode : std::uint8_t {
  fp32_reference = 0,
  bf16_quant_sim = 1,
};

enum class KvCacheMode : std::uint8_t {
  fp32 = 0,
  official_fp4_kv = 1,
};

struct DebugOverrides {
  bool disable_rope_inverse = false;
  bool disable_attn_sink = false;
  bool disable_shared_kv_owner = false;
  bool disable_swiglu_limit = false;
  bool disable_engram_signed_sqrt = false;
};

struct DeepSeekV41Config {
  std::int32_t vocab_size = 0;
  std::int32_t hidden_size = 0;
  std::int32_t moe_intermediate_size = 0;
  std::int32_t num_hidden_layers = 0;
  std::int32_t num_attention_heads = 0;
  std::int32_t num_key_value_heads = 1;
  std::int32_t head_dim = 0;
  std::int32_t qk_rope_head_dim = 0;
  std::int32_t q_lora_rank = 0;
  std::int32_t o_lora_rank = 0;
  std::int32_t o_groups = 1;
  double rms_norm_eps = 1.0e-20;
  double swiglu_limit = 10.0;
  std::int32_t sliding_window = 128;

  // MoE routing
  std::int32_t n_routed_experts = 0;
  std::int32_t num_experts_per_tok = 0;
  std::string scoring_func = "sqrtsoftplus";
  double gate_temp = 1.0;
  bool norm_topk_prob = true;
  double routed_scaling_factor = 1.5;

  // CED / CSA2 / YaRN
  std::vector<std::int32_t> compress_ratios;
  std::vector<std::int32_t> kv_source_layer_ids;
  std::vector<std::int32_t> index_source_layer_ids;
  double rope_theta = 10000.0;
  double compress_rope_theta = 160000.0;
  std::int32_t rope_original_max_position_embeddings = 0;
  double rope_scaling_factor = 1.0;
  double rope_yarn_beta_fast = 32.0;
  double rope_yarn_beta_slow = 1.0;
  std::int32_t index_n_heads = 0;
  std::int32_t index_head_dim = 0;
  std::int32_t index_topk = 0;
  std::int32_t candidate_source_layer_id = -1;
  std::int32_t candidate_topk_blocks = 0;
  std::int32_t candidate_block_size = 0;

  // 4-Stream Sinkhorn HC
  std::int32_t hc_mult = 4;
  std::int32_t hc_sinkhorn_iters = 20;
  double hc_eps = 1.0e-6;

  // Engram
  std::vector<std::int32_t> engram_layer_ids;
  std::vector<std::int64_t> engram_num_embeddings;
  std::int32_t engram_max_ngram_size = 4;
  std::int64_t engram_vocab_size = 0;
  std::int32_t engram_n_heads = 8;
  std::int32_t engram_head_dim = 256;
  std::int32_t engram_pad_token_id = 2;
  std::int32_t engram_compressed_vocab_size = 0;

  // DSpark MTP
  std::int32_t num_nextn_predict_layers = 0;
  std::int32_t dspark_block_size = 0;
  std::int32_t dspark_noise_token_id = -1;
  std::vector<std::int32_t> dspark_target_layer_ids;
  std::int32_t dspark_markov_rank = 256;
  std::int32_t dspark_n_routed_experts = 0;
  std::int32_t dspark_num_experts_per_tok = 0;

  // Vision
  bool vision_enabled = false;
  std::int32_t vision_num_layers = 0;
  std::int32_t vision_hidden_size = 1024;
  std::int32_t vision_num_heads = 16;
  std::int32_t vision_intermediate_size = 2816;
  std::int32_t vision_patch_size = 14;
  double vision_rope_theta = 10000.0;
  std::int32_t vision_downsample_ratio = 3;
  std::int32_t image_token_id = 129264;

  // Runtime capacity
  std::int32_t max_batch_size = 4;
  std::int32_t max_seq_len = 512;

  [[nodiscard]] static DeepSeekV41Config
  from_qwen_config(const QwenModelConfig &src, std::int32_t max_batch = 4,
                   std::int32_t max_seq = 512);
};

struct LinearWeight {
  std::int32_t out_features = 0;
  std::int32_t in_features = 0;
  std::vector<float> weight; // row-major [out_features, in_features]
};

struct ExpertWeights {
  LinearWeight w1; // [inter, dim]
  LinearWeight w2; // [dim, inter]
  LinearWeight w3; // [inter, dim]
};

struct GateWeights {
  LinearWeight weight;          // [E, dim]
  std::vector<float> bias;      // [E]
  std::vector<float> bias_vl;   // optional [E]
};

struct CompressorWeights {
  std::vector<float> norm; // [head_dim]
  LinearWeight wkv;        // [head_dim, dim]
  LinearWeight wgate;      // [head_dim, dim] (only when compress_ratio > 1)
};

struct IndexerWeights {
  LinearWeight wq_b;         // [index_n_heads * index_head_dim, q_lora_rank]
  LinearWeight weights_proj; // [index_n_heads, dim]
  LinearWeight wk;           // optional [index_head_dim, head_dim]
  std::vector<float> k_norm; // optional [index_head_dim]
};

struct EngramWeights {
  std::int64_t num_embeddings = 0;
  // Either dense float rows [num_embeddings, engram_head_dim] OR packed
  // row-interleaved 264 B/row [num_embeddings * 264] native FP8+UE8M0.
  std::vector<float> embed_f32;
  std::vector<std::uint8_t> embed_fp8_rows;
  std::shared_ptr<DeepSeekEngramTable> offload_table;
  LinearWeight wkv;           // [dim * (hc_mult + 1), n_hash_cols * head_dim]
  std::vector<float> q_weight; // [hc_mult, dim]
  std::vector<float> k_weight; // [hc_mult, dim]
};

struct LayerWeights {
  std::vector<float> attn_norm; // [dim]
  std::vector<float> ffn_norm;  // [dim]

  std::vector<float> hc_attn_fn;    // [(2+hc)*hc, hc*dim]
  std::vector<float> hc_attn_base;  // [(2+hc)*hc]
  std::vector<float> hc_attn_scale; // [3]
  std::vector<float> hc_ffn_fn;     // [(2+hc)*hc, hc*dim]
  std::vector<float> hc_ffn_base;   // [(2+hc)*hc]
  std::vector<float> hc_ffn_scale;  // [3]

  LinearWeight wq_a;              // [q_lora_rank, dim]
  std::vector<float> q_norm;      // [q_lora_rank]
  LinearWeight wq_b;              // [n_heads * head_dim, q_lora_rank]
  LinearWeight wkv;               // [head_dim, dim]
  std::vector<float> kv_norm;     // [head_dim]
  LinearWeight wo_a;              // [o_groups * o_lora_rank, n_heads * head_dim / o_groups]
  LinearWeight wo_b;              // [dim, o_groups * o_lora_rank]
  std::vector<float> attn_sink;   // [n_heads]

  std::optional<CompressorWeights> compressor;
  std::optional<IndexerWeights> indexer;
  std::optional<EngramWeights> engram;

  GateWeights gate;
  std::vector<ExpertWeights> experts;
  ExpertWeights shared_experts;
};

struct DSparkMtpWeights {
  LayerWeights block;
  // stage_id == 0
  LinearWeight main_proj;       // [dim, dim * len(target_layer_ids)]
  std::vector<float> main_norm; // [dim]
  // stage_id == n_mtp_layers - 1
  std::vector<float> norm;             // [dim]
  LinearWeight markov_embed;           // [vocab_size, markov_rank]
  LinearWeight markov_head;            // [vocab_size, markov_rank]
  LinearWeight confidence_proj;        // [1, dim + markov_rank]
};

struct VisionBlockWeights {
  std::vector<float> norm1;       // [vision_dim]
  LinearWeight wqkv;              // [3 * vision_dim, vision_dim]
  std::vector<float> wqkv_bias;   // [3 * vision_dim]
  LinearWeight wo;                // [vision_dim, vision_dim]
  std::vector<float> wo_bias;     // [vision_dim]
  std::vector<float> norm2;       // [vision_dim]
  LinearWeight mlp_w1;            // [2 * vision_inter, vision_dim]
  LinearWeight mlp_w2;            // [vision_dim, vision_inter]
};

struct VisionWeights {
  LinearWeight patch_proj;          // [vision_dim, 3 * patch^2]
  std::vector<float> patch_bias;    // [vision_dim]
  std::vector<VisionBlockWeights> blocks;
  std::vector<float> norm;          // [vision_dim]
  LinearWeight aligner_w1;          // [dim, vision_dim * r^2]
  std::vector<float> aligner_w1_bias; // [dim]
  LinearWeight aligner_w2;          // [dim, dim]
  std::vector<float> aligner_w2_bias; // [dim]
  std::vector<float> image_start;   // [dim]
  std::vector<float> image_end;     // [dim]
  std::vector<float> image_newline; // [dim]
};

struct EngramHashTable {
  std::vector<std::int64_t> token_map;   // [vocab_size]
  std::int64_t compressed_vocab_size = 0;
  std::int64_t pad_id = 0;
  std::vector<std::int64_t> multipliers; // [n_engram_layers, max_ngram_size]
  std::vector<std::int64_t> primes;      // [n_engram_layers, n_hash_cols]
  std::vector<std::int64_t> offsets;     // [n_engram_layers, n_hash_cols]
  std::int32_t n_hash_cols = 0;
};

struct DeepSeekV41Weights {
  LinearWeight embed;      // [vocab_size, dim]
  std::vector<float> norm; // [dim]
  LinearWeight head;       // [vocab_size, dim]
  std::vector<LayerWeights> layers;
  std::vector<DSparkMtpWeights> mtp;
  std::optional<VisionWeights> vision;
  std::optional<EngramHashTable> engram_hash_table;
};

struct DeepSeekV41ImageInput {
  std::int32_t start = 0;
  std::int32_t n_vit_h = 0;
  std::int32_t n_vit_w = 0;
  // types values match official image_processor.py:
  // TEXT=-1, IMAGE_START=0, IMAGE=1, IMAGE_NEW_LINE=2, IMAGE_END=3
  std::vector<std::int32_t> types;
  std::vector<float> patches; // [n_vit_h * n_vit_w, 3 * patch_size^2]
};

struct CompressedKvEntry {
  std::vector<float> fp32;
  std::vector<std::uint8_t> fp4_codes;   // [head_dim / 2] when official_fp4_kv
  std::vector<std::uint8_t> fp4_scales;  // [head_dim / 16] F8_E4M3FN when official_fp4_kv
};

struct DeepSeekV41State {
  std::int32_t batch_size = 0;
  std::int32_t max_seq_len = 0;
  KvCacheMode kv_cache_mode = KvCacheMode::fp32;

  // Owner maps resolved strictly from config layer lists
  std::vector<std::int32_t> kv_owner_layer;
  std::vector<std::int32_t> index_owner_layer;

  // Per backbone layer window KV ring cache: [batch * window * head_dim]
  std::vector<std::vector<float>> window_kv_cache;
  // Compressed KV cache allocated ONLY for kv_owner_layer[l] == l
  // Outer key = layer index (empty vector for non-owners)
  std::vector<std::vector<CompressedKvEntry>> compress_kv_cache;
  // Compressor incomplete-group state for owners with compress_ratio > 1
  std::vector<std::vector<float>> comp_kv_state;
  std::vector<std::vector<float>> comp_score_state;
  // Indexer K cache allocated ONLY for kv_source_layers ∩ index_source_layers
  std::vector<std::vector<float>> index_k_cache;

  // Engram rolling compressed token history: [batch * max_seq_len]
  std::vector<std::int64_t> engram_token_cache;

  // DSpark window KV cache per MTP layer: [batch * window * head_dim]
  std::vector<std::vector<float>> mtp_window_kv_cache;

  [[nodiscard]] static DeepSeekV41State
  allocate(const DeepSeekV41Config &cfg, std::int32_t batch_size,
           KvCacheMode kv_mode = KvCacheMode::fp32);
  void reset();
};

struct ForwardOutput {
  std::vector<float> logits;      // [batch * (full_logits ? seq : 1) * vocab]
  std::vector<float> main_hidden; // [batch * seq * (n_target * dim)]
  // Per-layer diagnostics populated only when requested (e.g. Tiny parity tests)
  std::vector<std::vector<float>> engram_outputs; // per engram layer [B*S*hc*D]
  std::vector<std::vector<float>> layer_outputs;  // [n_layers][B*S*hc*D]
  std::vector<float> pre_norm_hidden;             // [B*S*D]
};

struct DSparkOutput {
  std::vector<std::int32_t> output_ids; // [batch * (block_size + 1)]
  std::vector<float> logits;            // [batch * block_size * vocab]
  std::vector<float> confidence;        // [batch * block_size]
};

// Reference FP4/FP8 scalar helpers (exposed for tests and parity verification)
[[nodiscard]] float bf16_round_f32(float v) noexcept;
void fp8_block32_quant_dequant_f32(std::span<float> data, bool round_ue8m0);
void fp4_act_quant_dequant_f32(std::span<float> data, std::int32_t block_size,
                               bool e4m3_scale);
void precompute_freqs_cos_sin(std::int32_t rope_dim, std::int32_t seqlen,
                              std::int32_t orig_seqlen, double theta,
                              double factor, double beta_fast, double beta_slow,
                              std::vector<float> &out_cos_sin);
void apply_rotary_interleaved_f32(std::span<float> x,
                                  std::span<const float> cos_sin,
                                  std::int32_t bsz, std::int32_t seqlen,
                                  std::int32_t heads, std::int32_t stride,
                                  std::int32_t rope_dim, bool inverse);

// Build default synthetic token_map / primes if not overridden
[[nodiscard]] EngramHashTable
build_engram_hash_table(const DeepSeekV41Config &cfg,
                        std::span<const std::int64_t> custom_token_map = {});

// Artifact loader decoding .miv v2 objects via ArtifactModel::decode_weight_row()
[[nodiscard]] DeepSeekV41Weights load_weights_from_artifact(
    const ArtifactModel &artifact, const DeepSeekV41Config &cfg,
    EngramResidency engram_residency = EngramResidency::mmap_offload);

// Vision encoding (official inference/vision.py parity)
[[nodiscard]] std::vector<float>
encode_vision_image(const DeepSeekV41Config &cfg, const VisionWeights &vis,
                    std::span<const float> patches, std::int32_t n_vit_h,
                    std::int32_t n_vit_w,
                    PrecisionMode mode = PrecisionMode::fp32_reference);

// Main backbone forward (Prefill, Chunked Prefill, Cached Decode, Multimodal)
[[nodiscard]] ForwardOutput forward_backbone(
    const DeepSeekV41Config &cfg, const DeepSeekV41Weights &weights,
    DeepSeekV41State &state, std::span<const std::int32_t> input_ids,
    std::int32_t batch_size, std::int32_t seq_len, std::int32_t start_pos,
    PrecisionMode mode = PrecisionMode::fp32_reference,
    bool full_logits = false, bool collect_layer_trace = false,
    std::span<const DeepSeekV41ImageInput> images = {},
    std::span<const std::int32_t> token_types = {},
    std::span<const std::int64_t> precomputed_hashes = {},
    const DebugOverrides &overrides = {});

// DSpark 3L MTP forward_spec (seed at start_pos==0, draft at start_pos>0)
[[nodiscard]] std::optional<DSparkOutput> forward_dspark(
    const DeepSeekV41Config &cfg, const DeepSeekV41Weights &weights,
    DeepSeekV41State &state, std::span<const std::int32_t> input_ids,
    std::span<const float> main_hidden, std::int32_t batch_size,
    std::int32_t seq_len, std::int32_t start_pos,
    PrecisionMode mode = PrecisionMode::fp32_reference,
    const DebugOverrides &overrides = {});

// Isolated Metal GPU kernel runner for the 4 Stage-2 .metallib libraries
class DeepSeekV41MetalRunner final {
public:
  explicit DeepSeekV41MetalRunner(const MetalContext &context,
                                  const std::filesystem::path &libraries_dir);
  ~DeepSeekV41MetalRunner();
  DeepSeekV41MetalRunner(DeepSeekV41MetalRunner &&) noexcept;
  DeepSeekV41MetalRunner &operator=(DeepSeekV41MetalRunner &&) noexcept;
  DeepSeekV41MetalRunner(const DeepSeekV41MetalRunner &) = delete;
  DeepSeekV41MetalRunner &operator=(const DeepSeekV41MetalRunner &) = delete;

  void hc_split_sinkhorn(std::span<const float> mixes,
                         std::span<const float> hc_scale,
                         std::span<const float> hc_base, std::uint32_t n,
                         std::uint32_t hc_mult, std::uint32_t sinkhorn_iters,
                         float eps, std::vector<float> &pre_out,
                         std::vector<float> &post_out,
                         std::vector<float> &comb_out) const;

  [[nodiscard]] std::vector<float> hc_pre(std::span<const float> x,
                                          std::span<const float> pre_mix,
                                          std::uint32_t n, std::uint32_t d,
                                          std::uint32_t hc_mult) const;

  [[nodiscard]] std::vector<float> hc_post(std::span<const float> x_sub,
                                           std::span<const float> residual,
                                           std::span<const float> post,
                                           std::span<const float> comb,
                                           std::uint32_t n, std::uint32_t d,
                                           std::uint32_t hc_mult) const;

  [[nodiscard]] std::vector<float>
  rope_interleaved(std::span<const float> x, std::span<const float> cos_sin,
                   std::uint32_t bsz, std::uint32_t seq_len,
                   std::uint32_t heads, std::uint32_t stride,
                   std::uint32_t rope_dim, bool inverse) const;

  [[nodiscard]] std::vector<float>
  sparse_attn(std::span<const float> q, std::span<const float> kv,
              std::span<const float> attn_sink,
              std::span<const std::int32_t> topk_idxs, std::uint32_t bsz,
              std::uint32_t seq_len, std::uint32_t heads, std::uint32_t d,
              std::uint32_t kv_len, std::uint32_t topk, float softmax_scale,
              bool disable_attn_sink = false) const;

  [[nodiscard]] std::vector<float>
  grouped_wo_a(std::span<const float> o, std::span<const float> wo_a,
               std::uint32_t n, std::uint32_t o_groups, std::uint32_t group_in,
               std::uint32_t o_lora_rank) const;

  [[nodiscard]] std::vector<float>
  fp4_kv_quant_dequant(std::span<const float> kv) const;

  void moe_gate_route(std::span<const float> logits, std::span<const float> bias,
                      std::span<const float> bias_vl,
                      std::span<const std::uint8_t> image_mask, std::uint32_t n,
                      std::uint32_t num_experts, std::uint32_t top_k,
                      std::uint32_t score_func_id, bool norm_topk_prob,
                      float gate_temp, float route_scale,
                      std::vector<std::int32_t> &topk_indices_out,
                      std::vector<float> &topk_weights_out) const;

  [[nodiscard]] std::vector<float>
  clamped_swiglu(std::span<const float> gate, std::span<const float> up,
                 std::span<const float> row_weight, std::uint32_t rows,
                 std::uint32_t inter_dim, float swiglu_limit) const;

  [[nodiscard]] std::vector<float>
  engram_dequant_fp8_row(std::span<const std::uint8_t> packed_rows,
                         std::uint32_t num_rows) const;

  [[nodiscard]] std::vector<std::uint16_t>
  engram_dequant_fp8_row_bf16(std::span<const std::uint8_t> packed_rows,
                              std::uint32_t num_rows,
                              std::uint32_t head_dim = 256) const;

  [[nodiscard]] std::vector<float>
  engram_dequant_q6_row_f32(std::span<const std::uint8_t> packed_rows,
                            std::uint32_t num_rows,
                            std::uint32_t head_dim = 256) const;

  [[nodiscard]] std::vector<std::uint16_t>
  engram_dequant_q6_row_bf16(std::span<const std::uint8_t> packed_rows,
                             std::uint32_t num_rows,
                             std::uint32_t head_dim = 256) const;

  [[nodiscard]] std::vector<float>
  engram_gate_inject(std::span<const float> h, std::span<const float> key,
                     std::span<const float> value,
                     std::span<const float> q_weight,
                     std::span<const float> k_weight,
                     std::span<const std::uint8_t> token_mask, std::uint32_t n,
                     std::uint32_t hc_mult, std::uint32_t dim, float eps,
                     bool disable_signed_sqrt = false) const;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace omlx::m5::dsv41
