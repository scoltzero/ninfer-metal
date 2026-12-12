#include "omlx_m5/model_config.h"
#include "qwen_vision.h"

#include <bit>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void expect(bool cond, const char *msg) {
  if (!cond) {
    throw std::runtime_error(msg);
  }
}

std::uint16_t f32_to_bf16(float v) noexcept {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
  const std::uint32_t lsb = (bits >> 16) & 1U;
  return static_cast<std::uint16_t>((bits + 0x7FFFU + lsb) >> 16);
}

float bf16_to_f32(std::uint16_t b) noexcept {
  return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16);
}

void test_vision_config_and_preprocessor_parsing() {
  const auto tmp_dir = std::filesystem::temp_directory_path() /
                       "omlx_m5_vision_config_test_dir";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  {
    std::ofstream out(tmp_dir / "config.json");
    out << R"json({
      "model_type": "qwen3_5",
      "image_token_id": 248056,
      "vision_start_token_id": 248053,
      "vision_end_token_id": 248054,
      "text_config": {
        "model_type": "qwen3_5_text",
        "hidden_size": 5120,
        "num_hidden_layers": 64,
        "intermediate_size": 17408,
        "num_attention_heads": 24,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "vocab_size": 248320,
        "rope_parameters": {
          "rope_theta": 10000000,
          "partial_rotary_factor": 0.25,
          "mrope_interleaved": true,
          "mrope_section": [11, 11, 10]
        }
      },
      "vision_config": {
        "depth": 27,
        "hidden_size": 1152,
        "intermediate_size": 4304,
        "num_heads": 16,
        "in_channels": 3,
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "num_position_embeddings": 2304,
        "out_hidden_size": 5120
      }
    })json";
  }
  {
    std::ofstream out(tmp_dir / "preprocessor_config.json");
    out << R"json({
      "size": {"longest_edge": 16777216, "shortest_edge": 131072},
      "patch_size": 16,
      "temporal_patch_size": 2,
      "merge_size": 2,
      "image_mean": [0.48145466, 0.4578275, 0.40821073],
      "image_std": [0.26862954, 0.26130258, 0.27577711]
    })json";
  }

  auto cfg = omlx::m5::load_qwen_model_config(tmp_dir / "config.json");
  expect(cfg.has_vision(), "expected has_vision() true");
  expect(cfg.rope_interleaved, "expected rope_interleaved true");
  expect(cfg.vision_config.mrope_section[0] == 11 &&
             cfg.vision_config.mrope_section[1] == 11 &&
             cfg.vision_config.mrope_section[2] == 10,
         "mrope_section mismatch");
  expect(cfg.vision_config.image_token_id == 248056, "image_token_id mismatch");
  expect(cfg.vision_config.vision_start_token_id == 248053,
         "vision_start_token_id mismatch");
  expect(cfg.vision_config.vision_end_token_id == 248054,
         "vision_end_token_id mismatch");
  expect(cfg.vision_config.out_hidden_size == 5120,
         "out_hidden_size mismatch");
  expect(cfg.vision_config.max_pixels == 2073600,
         "default max_pixels should stay 2073600");

  omlx::m5::apply_qwen_preprocessor_config(cfg, tmp_dir);
  expect(cfg.vision_config.min_pixels == 131072,
         "min_pixels should come from preprocessor_config shortest_edge");
  expect(cfg.vision_config.max_pixels == 2073600,
         "preprocessor longest_edge should not override 2073600 default");
  expect(std::fabs(cfg.vision_config.image_mean[0] - 0.48145466F) < 1e-5F,
         "image_mean mismatch");

  std::filesystem::remove_all(tmp_dir);
}

void test_spinquant_r1_fold() {
  // Construct 4x4 orthogonal-like R1 and W [4, 3], b [4], x [3], verify:
  // (x @ W^T + b) @ R1 == x @ W'^T + b'
  constexpr std::uint32_t H = 4;
  constexpr std::uint32_t K = 3;
  const std::vector<float> r1 = {
      0.5F,  0.5F,  0.5F,  0.5F,   //
      0.5F, -0.5F,  0.5F, -0.5F,   //
      0.5F,  0.5F, -0.5F, -0.5F,   //
      0.5F, -0.5F, -0.5F,  0.5F,   //
  };
  const std::vector<float> w_raw = {
      1.25F, -0.5F,  0.25F,  //
      -1.0F,  2.0F,  0.75F,  //
      0.5F,   1.5F, -1.25F,  //
      -0.25F, 0.75F,  1.0F,  //
  };
  const std::vector<float> b_raw = {0.5F, -1.0F, 1.5F, 0.25F};
  std::vector<std::uint16_t> w_bf16(H * K), b_bf16(H);
  for (std::size_t i = 0; i < w_raw.size(); ++i) w_bf16[i] = f32_to_bf16(w_raw[i]);
  for (std::size_t i = 0; i < b_raw.size(); ++i) b_bf16[i] = f32_to_bf16(b_raw[i]);

  std::vector<std::uint16_t> w_rot, b_rot;
  omlx::m5::fold_spinquant_r1_into_linear_bf16(r1, w_bf16, b_bf16, H, K, w_rot,
                                               b_rot);

  const std::vector<float> x = {1.5F, -2.25F, 0.75F};
  std::vector<float> y(H, 0.0F);
  for (std::uint32_t r = 0; r < H; ++r) {
    float acc = b_raw[r];
    for (std::uint32_t k = 0; k < K; ++k) {
      acc += w_raw[r * K + k] * x[k];
    }
    y[r] = acc;
  }
  std::vector<float> y_then_r1(H, 0.0F);
  for (std::uint32_t i = 0; i < H; ++i) {
    for (std::uint32_t r = 0; r < H; ++r) {
      y_then_r1[i] += y[r] * r1[r * H + i];
    }
  }
  for (std::uint32_t i = 0; i < H; ++i) {
    float got = bf16_to_f32(b_rot[i]);
    for (std::uint32_t k = 0; k < K; ++k) {
      got += bf16_to_f32(w_rot[i * K + k]) * x[k];
    }
    expect(std::fabs(got - y_then_r1[i]) < 0.05F,
           "R1 linear fold parity failed");
  }
}

}  // namespace

int main() {
  test_vision_config_and_preprocessor_parsing();
  test_spinquant_r1_fold();
  std::cout << "omlx_m5_vision_config_tests: PASS\n";
  return 0;
}
