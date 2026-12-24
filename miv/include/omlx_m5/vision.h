#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace omlx::m5 {

// [VISION:Qwen-VL] Native Qwen3-VL / Qwen3.5 / Qwen4 vision encoder and
// multimodal RoPE configuration parsed from model config.json and
// preprocessor_config.json.
struct QwenVisionConfig {
  bool enabled = false;

  // ViT geometry
  std::int32_t hidden_size = 1152;
  std::int32_t intermediate_size = 4304;
  std::int32_t num_heads = 16;
  std::int32_t depth = 27;
  std::int32_t in_channels = 3;
  std::int32_t patch_size = 16;
  std::int32_t temporal_patch_size = 2;
  std::int32_t spatial_merge_size = 2;
  std::int32_t num_position_embeddings = 2304;
  std::int32_t out_hidden_size = 0;
  double norm_eps = 1e-6;
  bool use_postshuffle_norm = false;
  // [MODEL:DeepSeek-V4.1-Flash] Optional DeepSeek-V4.1 ViT parameters.
  std::int32_t downsample_ratio = 0;
  std::int32_t max_image_tokens = 0;
  double rope_theta = 10000.0;

  // Language/vision boundary token IDs
  std::int32_t image_token_id = -1;
  std::int32_t vision_start_token_id = -1;
  std::int32_t vision_end_token_id = -1;

  // Interleaved MRoPE [T, H, W] section counts over freq_dim = rotary_dim / 2.
  std::array<std::int32_t, 3> mrope_section = {11, 11, 10};

  // Image preprocessor pixel bounds and normalization stats.
  std::int64_t min_pixels = 65536;
  std::int64_t max_pixels = 2073600;
  std::array<float, 3> image_mean = {0.5f, 0.5f, 0.5f};
  std::array<float, 3> image_std = {0.5f, 0.5f, 0.5f};

  [[nodiscard]] constexpr std::int32_t head_dim() const noexcept {
    return num_heads > 0 ? (hidden_size / num_heads) : 0;
  }

  [[nodiscard]] constexpr std::int32_t resize_factor() const noexcept {
    return patch_size * spatial_merge_size;
  }

  [[nodiscard]] constexpr std::int32_t patch_dim() const noexcept {
    return in_channels * temporal_patch_size * patch_size * patch_size;
  }

  [[nodiscard]] constexpr std::int32_t merge_unit() const noexcept {
    return spatial_merge_size * spatial_merge_size;
  }
};

// Preprocessed single image packed in exact Qwen-VL patch order:
// [grid_t * grid_h * grid_w, in_channels * temporal_patch_size * patch_size^2]
// stored as IEEE-754 BF16 (`uint16_t` upper 16 bits of float32).
struct PreprocessedVisionImage {
  std::array<std::uint8_t, 32> sha256{};
  std::int32_t grid_t = 1;
  std::int32_t grid_h = 0;
  std::int32_t grid_w = 0;
  std::vector<std::uint16_t> patches_bf16;

  [[nodiscard]] std::size_t num_patches() const noexcept {
    if (grid_t <= 0 || grid_h <= 0 || grid_w <= 0) {
      return 0;
    }
    return static_cast<std::size_t>(grid_t) * static_cast<std::size_t>(grid_h) *
           static_cast<std::size_t>(grid_w);
  }

  [[nodiscard]] std::size_t num_visual_tokens(
      std::int32_t spatial_merge_size) const noexcept {
    if (spatial_merge_size <= 0) {
      return 0;
    }
    const std::size_t merge_area =
        static_cast<std::size_t>(spatial_merge_size) *
        static_cast<std::size_t>(spatial_merge_size);
    return num_patches() / merge_area;
  }
};

// Contiguous range of `<image_pad>` tokens inside `SubmitRequest::prompt_tokens`
// belonging to `images[image_index]`.
struct VisionImageSpan {
  std::size_t image_index = 0;
  std::size_t token_offset = 0;
  std::size_t token_count = 0;
};

struct VisionRequestInput {
  std::vector<PreprocessedVisionImage> images;
  std::vector<VisionImageSpan> spans;
};

}  // namespace omlx::m5
