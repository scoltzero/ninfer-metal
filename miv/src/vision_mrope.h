#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

#include "omlx_m5/vision.h"

namespace omlx::m5 {

struct QwenMropePositions {
  // Flattened [3, total_tokens] where axis 0 = T, axis 1 = H, axis 2 = W.
  std::vector<std::int32_t> pos_3xt;
  // Length = total_tokens: -1 for text token, >= 0 index into encoded vision_embeds.
  std::vector<std::int32_t> vision_token_idx;
  // Decode/continuation RoPE position adjustment: max_pos + 1 - total_tokens.
  std::int64_t mrope_position_delta = 0;
  std::size_t total_tokens = 0;
  std::size_t total_visual_tokens = 0;
};

// [VISION:Qwen-VL] Compute exact 3D MRoPE coordinates matching HF/MLX Qwen3-VL,
// Qwen3.5, and Qwen4 get_rope_index, plus per-token scatter indices.
[[nodiscard]] inline QwenMropePositions compute_qwen_mrope_positions(
    std::span<const std::int32_t> prompt_tokens, const QwenVisionConfig &cfg,
    const VisionRequestInput &vision) {
  const std::size_t T = prompt_tokens.size();
  const std::int32_t merge = cfg.spatial_merge_size;
  if (merge <= 0) {
    throw std::invalid_argument(
        "compute_qwen_mrope_positions: invalid spatial_merge_size");
  }

  QwenMropePositions out;
  out.total_tokens = T;
  out.pos_3xt.assign(3U * T, 0);
  out.vision_token_idx.assign(T, -1);

  std::int32_t *pt = out.pos_3xt.data();
  std::int32_t *ph = out.pos_3xt.data() + T;
  std::int32_t *pw = out.pos_3xt.data() + 2U * T;

  std::size_t cursor = 0;
  std::int64_t st_idx = 0;
  std::size_t vis_cursor = 0;

  for (const auto &span : vision.spans) {
    if (span.image_index >= vision.images.size()) {
      throw std::out_of_range(
          "compute_qwen_mrope_positions: span.image_index out of range");
    }
    if (span.token_offset < cursor || span.token_offset + span.token_count > T) {
      throw std::invalid_argument(
          "compute_qwen_mrope_positions: invalid or overlapping image span");
    }
    const auto &im = vision.images[span.image_index];
    if (im.grid_t <= 0 || im.grid_h <= 0 || im.grid_w <= 0 ||
        (im.grid_h % merge) != 0 || (im.grid_w % merge) != 0) {
      throw std::invalid_argument(
          "compute_qwen_mrope_positions: invalid image grid_thw");
    }
    const std::int32_t llm_t = im.grid_t;
    const std::int32_t llm_h = im.grid_h / merge;
    const std::int32_t llm_w = im.grid_w / merge;
    const std::size_t expected_tokens =
        static_cast<std::size_t>(llm_t) * static_cast<std::size_t>(llm_h) *
        static_cast<std::size_t>(llm_w);
    if (span.token_count != expected_tokens) {
      throw std::invalid_argument(
          "compute_qwen_mrope_positions: span.token_count does not match "
          "image grid_thw");
    }

    // Preceding text segment
    while (cursor < span.token_offset) {
      const std::int32_t p = static_cast<std::int32_t>(st_idx);
      pt[cursor] = p;
      ph[cursor] = p;
      pw[cursor] = p;
      ++cursor;
      ++st_idx;
    }

    // Validate token IDs if configured (optional sanity guard)
    if (cfg.image_token_id >= 0) {
      for (std::size_t k = 0; k < span.token_count; ++k) {
        if (prompt_tokens[cursor + k] != cfg.image_token_id) {
          throw std::invalid_argument(
              "compute_qwen_mrope_positions: expected image_token_id inside "
              "VisionImageSpan");
        }
      }
    }

    // Image segment: T, H, W coordinates matching MLX get_rope_index
    for (std::int32_t tt = 0; tt < llm_t; ++tt) {
      for (std::int32_t hh = 0; hh < llm_h; ++hh) {
        for (std::int32_t ww = 0; ww < llm_w; ++ww) {
          pt[cursor] = static_cast<std::int32_t>(st_idx + tt);
          ph[cursor] = static_cast<std::int32_t>(st_idx + hh);
          pw[cursor] = static_cast<std::int32_t>(st_idx + ww);
          out.vision_token_idx[cursor] = static_cast<std::int32_t>(vis_cursor);
          ++cursor;
          ++vis_cursor;
        }
      }
    }
    st_idx += std::max({llm_t, llm_h, llm_w});
  }

  // Trailing text segment
  while (cursor < T) {
    const std::int32_t p = static_cast<std::int32_t>(st_idx);
    pt[cursor] = p;
    ph[cursor] = p;
    pw[cursor] = p;
    ++cursor;
    ++st_idx;
  }

  out.total_visual_tokens = vis_cursor;
  out.mrope_position_delta = st_idx - static_cast<std::int64_t>(T);
  return out;
}

[[nodiscard]] inline std::uint64_t vision_splitmix64(std::uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// [VISION:Qwen-VL] Collision-free uint32 prefix-cache keys: image-pad tokens are
// keyed by SHA-256 + grid_thw + patch offset with high bit 0x80000000 set.
[[nodiscard]] inline std::vector<std::uint32_t> build_prefix_cache_tokens(
    std::span<const std::int32_t> prompt_tokens,
    const VisionRequestInput *vision) {
  std::vector<std::uint32_t> out;
  out.reserve(prompt_tokens.size());
  for (const auto t : prompt_tokens) {
    out.push_back(static_cast<std::uint32_t>(t));
  }
  if (vision == nullptr || vision->images.empty() || vision->spans.empty()) {
    return out;
  }
  for (const auto &span : vision->spans) {
    if (span.image_index >= vision->images.size() ||
        span.token_offset >= out.size() ||
        span.token_offset + span.token_count > out.size()) {
      continue;
    }
    const auto &im = vision->images[span.image_index];
    std::uint64_t fp = 0x517cc1b727220a95ULL;
    for (std::size_t i = 0; i < 4U; ++i) {
      std::uint64_t w = 0ULL;
      std::memcpy(&w, im.sha256.data() + i * 8U, 8U);
      fp ^= vision_splitmix64(w + static_cast<std::uint64_t>(i));
      fp = vision_splitmix64(fp);
    }
    fp ^= vision_splitmix64(
        (static_cast<std::uint64_t>(im.grid_t) * 1315423911ULL) ^
        (static_cast<std::uint64_t>(im.grid_h) << 20) ^
        static_cast<std::uint64_t>(im.grid_w));
    for (std::size_t k = 0; k < span.token_count; ++k) {
      const std::uint32_t tok =
          static_cast<std::uint32_t>(
              vision_splitmix64(fp ^ static_cast<std::uint64_t>(k))) &
          0x7FFFFFFFU;
      out[span.token_offset + k] = 0x80000000U | tok;
    }
  }
  return out;
}

}  // namespace omlx::m5
