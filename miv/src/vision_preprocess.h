#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "omlx_m5/vision.h"

namespace omlx::m5 {

struct ResizedImageDims {
  std::int32_t height = 0;
  std::int32_t width = 0;
};

// Decode RFC-4648 base64 payload or `data:image/...;base64,...` data URI
// into raw encoded image bytes (PNG/JPEG/WebP/HEIC/GIF).
[[nodiscard]] std::vector<std::byte>
decode_base64_image_data(std::string_view input);

// Exact Qwen2-VL / Qwen3-VL / Qwen4 smart_resize: rounds image dimensions to
// multiples of `factor` (default 32 = patch_size * spatial_merge_size) within
// [min_pixels, max_pixels] while preserving aspect ratio.
[[nodiscard]] ResizedImageDims
qwen_vl_smart_resize(std::int32_t height, std::int32_t width,
                     std::int32_t factor, std::int64_t min_pixels,
                     std::int64_t max_pixels);

// Compute SHA-256 digest of raw bytes.
[[nodiscard]] std::array<std::uint8_t, 32>
sha256_bytes(std::span<const std::byte> data) noexcept;

// Decode raw image bytes (ImageIO + CoreGraphics), EXIF-orient to sRGB,
// bicubic-resize via vImage, normalize, and pack into `[N_patches, 3*2*16*16]`
// BF16 in exact Qwen-VL spatial-merge patch order.
[[nodiscard]] PreprocessedVisionImage preprocess_vision_image(
    std::span<const std::byte> encoded_bytes, const QwenVisionConfig &cfg,
    std::int64_t max_pixels_override = 0);

[[nodiscard]] PreprocessedVisionImage preprocess_vision_image_base64(
    std::string_view b64_or_data_uri, const QwenVisionConfig &cfg,
    std::int64_t max_pixels_override = 0);

// Inspect encoded image header via CGImageSourceCopyPropertiesAtIndex to
// compute content SHA-256 and exact (grid_t, grid_h, grid_w) without decoding
// pixel buffers (`patches_bf16` stays empty). Falls back to full preprocess
// only when the image container omits pixel dimensions in its header.
[[nodiscard]] PreprocessedVisionImage inspect_vision_image_header_only(
    std::span<const std::byte> encoded_bytes, const QwenVisionConfig &cfg,
    std::int64_t max_pixels_override = 0);

[[nodiscard]] PreprocessedVisionImage inspect_vision_image_header_only_base64(
    std::string_view b64_or_data_uri, const QwenVisionConfig &cfg,
    std::int64_t max_pixels_override = 0);

}  // namespace omlx::m5
