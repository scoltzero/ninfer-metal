#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

#include "omlx_m5/artifact.h"
#include "omlx_m5/metal.h"
#include "omlx_m5/model_config.h"
#include "omlx_m5/vision.h"

namespace omlx::m5 {

// [VISION:Qwen-VL] Check if artifact carries Qwen-VL visual weights
// (`model.visual.patch_embed.proj.weight` or `visual.patch_embed.proj.weight`).
[[nodiscard]] bool has_vision_weights(const ArtifactModel &artifact);

// Total byte size of all ModelComponent::vision weights declared in artifact.
[[nodiscard]] std::uint64_t
estimate_vision_weight_bytes(const ArtifactModel &artifact);

// Fold SpinQuant global orthogonal rotation R1 ([H, H], row-major F32) into the
// unrotated final linear projection W_fc2 ([H, K]) and bias ([H]):
//   (x @ W^T + b) @ R1 = x @ (R1^T @ W)^T + (b @ R1)
// Output BF16 weights (`W'_fc2`) and bias (`b'_fc2`) match post-R1 `embed_tokens`.
void fold_spinquant_r1_into_linear_bf16(
    std::span<const float> r1_hh, std::span<const std::uint16_t> w_bf16,
    std::span<const std::uint16_t> b_bf16, std::uint32_t out_h,
    std::uint32_t in_k, std::vector<std::uint16_t> &out_w_bf16,
    std::vector<std::uint16_t> &out_b_bf16);

struct QwenVisionBlockWeights {
  MetalBuffer norm1_weight;
  MetalBuffer norm1_bias;
  MetalBuffer attn_qkv_weight;
  MetalBuffer attn_qkv_bias;
  MetalBuffer attn_proj_weight;
  MetalBuffer attn_proj_bias;
  MetalBuffer norm2_weight;
  MetalBuffer norm2_bias;
  MetalBuffer mlp_fc1_weight;
  MetalBuffer mlp_fc1_bias;
  MetalBuffer mlp_fc2_weight;
  MetalBuffer mlp_fc2_bias;
};

class QwenVisionEngine final {
public:
  QwenVisionEngine(const QwenVisionEngine &) = delete;
  QwenVisionEngine &operator=(const QwenVisionEngine &) = delete;
  ~QwenVisionEngine();

  [[nodiscard]] static std::unique_ptr<QwenVisionEngine> create(
      const MetalContext &context, const ArtifactModel &artifact,
      const QwenModelConfig &config, const std::filesystem::path &model_dir,
      const std::filesystem::path &libraries_dir = {});

  struct SyntheticWeights {
    std::vector<std::uint16_t> patch_embed_weight;
    std::vector<std::uint16_t> patch_embed_bias;
    std::vector<std::uint16_t> pos_embed_weight;
    struct Block {
      std::vector<std::uint16_t> norm1_weight;
      std::vector<std::uint16_t> norm1_bias;
      std::vector<std::uint16_t> attn_qkv_weight;
      std::vector<std::uint16_t> attn_qkv_bias;
      std::vector<std::uint16_t> attn_proj_weight;
      std::vector<std::uint16_t> attn_proj_bias;
      std::vector<std::uint16_t> norm2_weight;
      std::vector<std::uint16_t> norm2_bias;
      std::vector<std::uint16_t> mlp_fc1_weight;
      std::vector<std::uint16_t> mlp_fc1_bias;
      std::vector<std::uint16_t> mlp_fc2_weight;
      std::vector<std::uint16_t> mlp_fc2_bias;
    };
    std::vector<Block> blocks;
    std::vector<std::uint16_t> merger_norm_weight;
    std::vector<std::uint16_t> merger_norm_bias;
    std::vector<std::uint16_t> merger_fc1_weight;
    std::vector<std::uint16_t> merger_fc1_bias;
    std::vector<std::uint16_t> merger_fc2_weight;
    std::vector<std::uint16_t> merger_fc2_bias;
    bool merger_postshuffle_norm = false;
  };

  // Test-only factory for synthetic ViT parity tests without a .miv file.
  [[nodiscard]] static std::unique_ptr<QwenVisionEngine> create_synthetic(
      const MetalContext &context, const QwenVisionConfig &config,
      const SyntheticWeights &weights,
      const std::filesystem::path &libraries_dir);

  [[nodiscard]] const QwenVisionConfig &config() const noexcept;
  [[nodiscard]] std::uint64_t weight_bytes() const noexcept;
  [[nodiscard]] bool r1_folded() const noexcept;
  [[nodiscard]] bool merger_postshuffle_norm() const noexcept;

  // Phase 3 populates Metal 4 ViT + PatchMerger execution.
  // Returns `[total_visual_tokens, out_hidden_size]` BF16 buffer slice.
  [[nodiscard]] MetalBuffer
  encode_images(std::span<const PreprocessedVisionImage> images);

private:
  struct Impl;
  explicit QwenVisionEngine(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace omlx::m5
