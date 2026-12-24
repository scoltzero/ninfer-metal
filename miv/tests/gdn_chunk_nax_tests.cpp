#include "../src/gdn_prefill.h"
#include "../src/w4a8_nax.h"
#include "omlx_m5/artifact.h"
#include "omlx_m5/quantization.h"
#include "omlx_m5/qwen_forward.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

using namespace omlx::m5;
using namespace omlx::m5::detail::forward;
using Json = nlohmann::json;

namespace {

void require(bool ok, std::string_view msg) {
  if (!ok) {
    throw std::runtime_error("GDN-CHUNK-NAX TEST FAIL: " + std::string(msg));
  }
}

struct ScopedEnv {
  std::string name;
  std::optional<std::string> prev;
  ScopedEnv(std::string key, const char *val) : name(std::move(key)) {
    if (const char *old = std::getenv(name.c_str())) {
      prev = std::string(old);
    }
    if (val != nullptr) {
      setenv(name.c_str(), val, 1);
    } else {
      unsetenv(name.c_str());
    }
  }
  ~ScopedEnv() {
    if (prev.has_value()) {
      setenv(name.c_str(), prev->c_str(), 1);
    } else {
      unsetenv(name.c_str());
    }
  }
};

struct ErrorStats {
  double max_abs = 0.0;
  double rel_l2 = 0.0;
};

ErrorStats compare_f32(std::span<const float> actual,
                       std::span<const float> expected,
                       std::string_view label) {
  require(actual.size() == expected.size(),
          std::string(label) + ": size mismatch");
  double diff_sq = 0.0;
  double ref_sq = 0.0;
  double max_abs = 0.0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    require(std::isfinite(actual[i]),
            std::string(label) + ": non-finite actual value at index " +
                std::to_string(i));
    require(std::isfinite(expected[i]),
            std::string(label) + ": non-finite expected value at index " +
                std::to_string(i));
    const double d = std::abs(double(actual[i]) - double(expected[i]));
    max_abs = std::max(max_abs, d);
    diff_sq += d * d;
    ref_sq += double(expected[i]) * double(expected[i]);
  }
  const double rel_l2 = std::sqrt(diff_sq / std::max(ref_sq, 1e-12));
  require(std::isfinite(max_abs) && std::isfinite(rel_l2),
          std::string(label) + ": non-finite error summary");
  return {.max_abs = max_abs, .rel_l2 = rel_l2};
}

float f16_bits_to_float(std::uint16_t h) {
  const std::uint32_t sign = std::uint32_t(h & 0x8000U) << 16U;
  const std::uint32_t exp = (h >> 10U) & 0x1FU;
  const std::uint32_t mant = h & 0x03FFU;
  if (exp == 0U) {
    if (mant == 0U) {
      return std::bit_cast<float>(sign);
    }
    const float mag = std::ldexp(float(mant), -24);
    return (sign != 0U) ? -mag : mag;
  }
  if (exp == 31U) {
    const std::uint32_t bits = sign | 0x7F800000U | (mant << 13U);
    return std::bit_cast<float>(bits);
  }
  const std::uint32_t bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
  return std::bit_cast<float>(bits);
}

std::vector<float> read_f32_buf(const MetalBuffer &buf, std::size_t count) {
  const auto raw = buf.read(0, count * sizeof(float));
  std::vector<float> out(count);
  std::memcpy(out.data(), raw.data(), raw.size());
  return out;
}

std::vector<std::uint16_t> read_u16_buf(const MetalBuffer &buf,
                                        std::size_t count) {
  const auto raw = buf.read(0, count * sizeof(std::uint16_t));
  std::vector<std::uint16_t> out(count);
  std::memcpy(out.data(), raw.data(), raw.size());
  return out;
}

std::vector<float> u16_bf16_to_f32(std::span<const std::uint16_t> words) {
  std::vector<float> out(words.size());
  for (std::size_t i = 0; i < words.size(); ++i) {
    out[i] = bf16_to_float(words[i]);
  }
  return out;
}

std::vector<float> u16_f16_to_f32(std::span<const std::uint16_t> words) {
  std::vector<float> out(words.size());
  for (std::size_t i = 0; i < words.size(); ++i) {
    out[i] = f16_bits_to_float(words[i]);
  }
  return out;
}

float round_bf16(float x) { return bf16_to_float(float_to_bf16(x)); }

std::pair<float, float> split_bf16_pair(float x) {
  const float hi = round_bf16(x);
  const float lo = round_bf16(x - hi);
  return {hi, lo};
}

// Exact CPU reference of the Two-Stage C=64 BF16-NAX + IEEE FP32-State algorithm
// (validating the mathematical formulation across all hosts).
void cpu_gdn_chunk_c64(U32 tokens, U32 hk_count, U32 hv_count,
                       std::span<const std::uint16_t> convolved_bf16,
                       std::span<const std::uint16_t> a_bf16,
                       std::span<const std::uint16_t> b_bf16,
                       std::span<const std::uint16_t> a_log_bf16,
                       std::span<const std::uint16_t> dt_bias_bf16,
                       std::vector<float> &state,
                       std::vector<std::uint16_t> &recurrent_out) {
  constexpr U32 C = 64U;
  constexpr U32 D = 128U;
  const U32 repeat = hv_count / hk_count;
  const U32 key_width = hk_count * D;
  const U32 value_width = hv_count * D;
  const U32 conv_width = 2U * key_width + value_width;
  const float inv_scale = 1.0f / std::sqrt(128.0f);
  const float inv_scale_sq = 1.0f / 128.0f;

  recurrent_out.assign(std::size_t(tokens) * value_width, 0U);

  for (U32 hv = 0; hv < hv_count; ++hv) {
    const U32 hk = hv / repeat;
    const float dt_bias_val = bf16_to_float(dt_bias_bf16[hv]);
    const float neg_exp_a = -std::exp(bf16_to_float(a_log_bf16[hv]));

    for (U32 c = 0; c * C < tokens; ++c) {
      const U32 t0 = c * C;
      const U32 clen = std::min<U32>(C, tokens - t0);

      std::array<float, C * D> nk{};
      std::array<float, C * D> nq{};
      std::array<float, C> G{};
      std::array<float, C> beta{};
      std::array<float, C> prefix{};
      std::array<float, C> suffix{};

      float g_cum = 0.0f;
      for (U32 r = 0; r < C; ++r) {
        if (r < clen) {
          const std::size_t row_base = std::size_t(t0 + r) * conv_width;
          float q_sq = 0.0f;
          float k_sq = 0.0f;
          for (U32 d = 0; d < D; ++d) {
            const float qv = bf16_to_float(convolved_bf16[row_base + hk * D + d]);
            const float kv =
                bf16_to_float(convolved_bf16[row_base + key_width + hk * D + d]);
            nq[r * D + d] = qv;
            nk[r * D + d] = kv;
            q_sq += qv * qv;
            k_sq += kv * kv;
          }
          const float q_inv =
              (1.0f / std::sqrt(q_sq * inv_scale_sq + 1.0e-6f)) * inv_scale_sq;
          const float k_inv =
              (1.0f / std::sqrt(k_sq * inv_scale_sq + 1.0e-6f)) * inv_scale;
          for (U32 d = 0; d < D; ++d) {
            nq[r * D + d] = round_bf16(nq[r * D + d] * q_inv);
            nk[r * D + d] = round_bf16(nk[r * D + d] * k_inv);
          }
          const std::size_t h_idx = std::size_t(t0 + r) * hv_count + hv;
          const float act = bf16_to_float(a_bf16[h_idx]) + dt_bias_val;
          const float sp = act > 20.0f ? act : std::log(1.0f + std::exp(act));
          const float g_val = std::min(0.0f, neg_exp_a * sp);
          g_cum = std::min(0.0f, g_cum + g_val);
          beta[r] = 1.0f / (1.0f + std::exp(-bf16_to_float(b_bf16[h_idx])));
        }
        G[r] = g_cum;
        prefix[r] = std::exp(G[r]);
      }
      const float g_last = G[C - 1U];
      const float decay_last = std::exp(g_last);
      for (U32 r = 0; r < C; ++r) {
        suffix[r] = std::exp(std::min(0.0f, g_last - G[r]));
      }

      std::array<float, C * C> L{};
      for (U32 i = 0; i < clen; ++i) {
        for (U32 j = 0; j < i; ++j) {
          float dot = 0.0f;
          for (U32 d = 0; d < D; ++d) {
            dot += nk[i * D + d] * nk[j * D + d];
          }
          L[i * C + j] =
              beta[i] * std::exp(std::min(0.0f, G[i] - G[j])) * dot;
        }
      }

      std::array<float, C * C> X{};
      std::array<float, C * C> solve_hi{};
      std::array<float, C * C> solve_lo{};
      for (U32 i = 0; i < clen; ++i) {
        for (U32 j = 0; j <= i; ++j) {
          float x_val = 0.0f;
          if (i == j) {
            x_val = 1.0f;
          } else {
            float s = 0.0f;
            for (U32 k = j; k < i; ++k) {
              s += L[i * C + k] * X[k * C + j];
            }
            x_val = -s;
          }
          X[i * C + j] = x_val;
          const auto [shi, slo] = split_bf16_pair(x_val * beta[j]);
          solve_hi[i * C + j] = shi;
          solve_lo[i * C + j] = slo;
        }
      }

      std::array<float, C * C> mqk_hi{};
      std::array<float, C * C> mqk_lo{};
      for (U32 i = 0; i < clen; ++i) {
        for (U32 j = 0; j <= i; ++j) {
          float dot = 0.0f;
          for (U32 d = 0; d < D; ++d) {
            dot += nq[i * D + d] * nk[j * D + d];
          }
          const auto [mhi, mlo] =
              split_bf16_pair(std::exp(std::min(0.0f, G[i] - G[j])) * dot);
          mqk_hi[i * C + j] = mhi;
          mqk_lo[i * C + j] = mlo;
        }
      }

      float *state_hv = state.data() + std::size_t(hv * D) * D;
      std::array<float, D * D> s_hi{};
      std::array<float, D * D> s_lo{};
      for (std::size_t idx = 0; idx < D * D; ++idx) {
        const auto [hi, lo] = split_bf16_pair(state_hv[idx]);
        s_hi[idx] = hi;
        s_lo[idx] = lo;
      }

      std::array<float, C * D> rhs_hi{};
      std::array<float, C * D> rhs_lo{};
      for (U32 r = 0; r < clen; ++r) {
        const std::size_t v_base =
            std::size_t(t0 + r) * conv_width + 2U * key_width + hv * D;
        for (U32 dv = 0; dv < D; ++dv) {
          float pred_hi = 0.0f;
          float pred_lo = 0.0f;
          const float *s_row_hi = s_hi.data() + std::size_t(dv) * D;
          const float *s_row_lo = s_lo.data() + std::size_t(dv) * D;
          for (U32 d = 0; d < D; ++d) {
            pred_hi += nk[r * D + d] * s_row_hi[d];
            pred_lo += nk[r * D + d] * s_row_lo[d];
          }
          const float vv = bf16_to_float(convolved_bf16[v_base + dv]);
          const auto [rhi, rlo] =
              split_bf16_pair(vv - prefix[r] * (pred_hi + pred_lo));
          rhs_hi[r * D + dv] = rhi;
          rhs_lo[r * D + dv] = rlo;
        }
      }

      std::array<float, C * D> delta_hi{};
      std::array<float, C * D> delta_lo{};
      for (U32 r = 0; r < clen; ++r) {
        for (U32 dv = 0; dv < D; ++dv) {
          float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
          for (U32 k = 0; k <= r; ++k) {
            acc0 += solve_hi[r * C + k] * rhs_hi[k * D + dv];
            acc1 += solve_lo[r * C + k] * rhs_hi[k * D + dv];
            acc2 += solve_hi[r * C + k] * rhs_lo[k * D + dv];
          }
          const auto [dhi, dlo] = split_bf16_pair((acc0 + acc1) + acc2);
          delta_hi[r * D + dv] = dhi;
          delta_lo[r * D + dv] = dlo;
        }
      }

      for (U32 r = 0; r < clen; ++r) {
        for (U32 dv = 0; dv < D; ++dv) {
          float hist_hi = 0.0f;
          float hist_lo = 0.0f;
          const float *s_row_hi = s_hi.data() + std::size_t(dv) * D;
          const float *s_row_lo = s_lo.data() + std::size_t(dv) * D;
          for (U32 d = 0; d < D; ++d) {
            hist_hi += nq[r * D + d] * s_row_hi[d];
            hist_lo += nq[r * D + d] * s_row_lo[d];
          }
          float intra0 = 0.0f, intra1 = 0.0f, intra2 = 0.0f;
          for (U32 k = 0; k <= r; ++k) {
            intra0 += mqk_hi[r * C + k] * delta_hi[k * D + dv];
            intra1 += mqk_lo[r * C + k] * delta_hi[k * D + dv];
            intra2 += mqk_hi[r * C + k] * delta_lo[k * D + dv];
          }
          const float h_tot = prefix[r] * (hist_hi + hist_lo);
          recurrent_out[std::size_t(t0 + r) * value_width + hv * D + dv] =
              float_to_bf16(((h_tot + intra0) + intra1) + intra2);
        }
      }

      for (U32 dv = 0; dv < D; ++dv) {
        float *s_row = state_hv + std::size_t(dv) * D;
        for (U32 d = 0; d < D; ++d) {
          float add_s = 0.0f;
          for (U32 r = 0; r < clen; ++r) {
            const float d_f = delta_hi[r * D + dv] + delta_lo[r * D + dv];
            const auto [dshi, dslo] = split_bf16_pair(suffix[r] * d_f);
            add_s += dshi * nk[r * D + d];
            add_s += dslo * nk[r * D + d];
          }
          s_row[d] = decay_last * s_row[d] + add_s;
        }
      }
    }
  }
}

Json test_memory_and_pipeline_invariants(const MetalContext &ctx,
                                         const std::filesystem::path &libs,
                                         bool &gpu_pipeline_ready) {
  const auto metallib_path = libs / "omlx_m5_gdn_chunk_nax.metallib";
  require(std::filesystem::is_regular_file(metallib_path) &&
              std::filesystem::file_size(metallib_path) > 0,
          "omlx_m5_gdn_chunk_nax.metallib missing or empty");

  // Qwen3.5-35B-A3B head geometry: Hk=16, Hv=32, Dk=128, Dv=128.
  QwenModelConfig cfg35b;
  cfg35b.model_type = "qwen3_5_text";
  cfg35b.hidden_size = 5120;
  cfg35b.intermediate_size = 17408;
  cfg35b.vocab_size = 248320;
  cfg35b.num_hidden_layers = 4;
  cfg35b.layer_types = {LayerType::linear_attention, LayerType::linear_attention,
                        LayerType::linear_attention, LayerType::full_attention};
  cfg35b.num_attention_heads = 24;
  cfg35b.num_key_value_heads = 4;
  cfg35b.head_dim = 256;
  cfg35b.linear_num_key_heads = 16;
  cfg35b.linear_num_value_heads = 32;
  cfg35b.linear_key_head_dim = 128;
  cfg35b.linear_value_head_dim = 128;
  cfg35b.linear_conv_kernel_dim = 4;

  const auto ws_1k = gdn_chunk_nax_workspace_layout(1024U, 16U, 32U);
  require(ws_1k.max_chunks == 16U && ws_1k.qk_bytes == 8388608ULL &&
              ws_1k.ctrl_bytes == 17170432ULL &&
              ws_1k.total_bytes == 25559040ULL &&
              ws_1k.total_bytes <= (2ULL << 30),
          "C=64 GDN chunk workspace layout disagrees with 24.375 MiB <= 2 GiB spec");

  const auto ws_2k = gdn_chunk_nax_workspace_layout(2048U, 16U, 48U);
  require(ws_2k.max_chunks == 32U && ws_2k.total_bytes == 68288512ULL &&
              ws_2k.total_bytes <= (2ULL << 30),
          "27B 2048-row C=64 GDN chunk workspace layout disagrees with <= 2 GiB spec");

  const auto primary_plan = plan_qwen_forward_memory(
      cfg35b, 65536U, 2U, false, true, false, true, true, false, 0U, 1024U, false);
  const auto secondary_plan = plan_qwen_forward_memory(
      cfg35b, 65536U, 2U, false, true, false, true, true, false, 0U, 16U, true);

  bool saw_primary_ws = false;
  for (const auto &b : primary_plan.buffers) {
    require(b.name.find(".scratch") == std::string::npos,
            "forbidden .scratch substring in primary plan: " + b.name);
    if (b.name == "qwen.workspace.gdn_chunk") {
      require(b.bytes == ws_1k.total_bytes && !b.state,
              "qwen.workspace.gdn_chunk wrong byte size or state flag");
      saw_primary_ws = true;
    }
  }
  require(saw_primary_ws,
          "qwen.workspace.gdn_chunk missing from primary 1024-row memory plan");

  for (const auto &b : secondary_plan.buffers) {
    require(b.name != "qwen.workspace.gdn_chunk",
            "secondary 16-row slot unexpectedly allocated qwen.workspace.gdn_chunk");
  }

  {
    ScopedEnv clear_force("OMLX_M5_FORCE_GDN_CHUNK_NAX", nullptr);
    ScopedEnv clear_dis("OMLX_M5_DISABLE_GDN_CHUNK_NAX", nullptr);
    const bool default_eligible =
        gdn_chunk_nax_runtime_eligible(ctx, libs, 16U, 32U, 128U, 128U);
    require(default_eligible == ctx.device_capability().is_apple10_or_newer,
            "default gdn_chunk_nax_runtime_eligible disagrees with Apple10+ gate");
    require(!gdn_chunk_nax_runtime_eligible(ctx, libs, 16U, 32U, 64U, 128U) &&
                !gdn_chunk_nax_runtime_eligible(ctx, libs, 16U, 32U, 128U, 64U),
            "non-128 head_dim unexpectedly accepted by gdn_chunk_nax_runtime_eligible");
  }
  const char *sv_env = std::getenv("MTL_SHADER_VALIDATION");
  const bool shader_validation_active =
      sv_env != nullptr && std::string_view(sv_env) != "0" &&
      !std::string_view(sv_env).empty();
  const U64 sram_scale = shader_validation_active ? 2ULL : 1ULL;
  const U64 sram_pad = shader_validation_active ? 256ULL : 0ULL;

  ctx.register_library(
      {.key = "test.gdn_layer", .path = libs / "omlx_m5_gdn_layer.metallib"});
  const auto conv_vec_info = ctx.warmup_pipeline(
      {.key = "test.gdn_conv_silu_vec4_t8",
       .library_key = "test.gdn_layer",
       .function_name = "omlx_m5_gdn_conv_silu_vec4_t8",
       .variant = "test",
       .support_indirect_command_buffers =
           ctx.capabilities().profile.compute_icb_eligible});
  require(conv_vec_info.static_threadgroup_memory_bytes <= sram_pad,
          "omlx_m5_gdn_conv_silu_vec4_t8 expected 0 B static TG SRAM");

  U64 prep_tg_bytes = 0;
  U64 prep_conv_tg_bytes = 0;
  U64 rec_tg_bytes = 0;
  U64 rec_conv_dv32_tg_bytes = 0;
  U64 rec_dv16_flex_tg_bytes = 0;
  U64 rec_conv_dv16_flex_tg_bytes = 0;
  U64 rec_dv32_flex_tg_bytes = 0;
  U64 rec_conv_dv32_flex_tg_bytes = 0;
  U64 rec_dv64_tg_bytes = 0;
  U64 rec_conv_dv64_tg_bytes = 0;
  U64 ng_inplace_bf16_tg_bytes = 0;
  U64 ng_inplace_f16_tg_bytes = 0;
  U64 rec_mega_bf16_tg_bytes = 0;
  U64 rec_mega_f16_tg_bytes = 0;
  std::string pipeline_note = "ok";
  try {
    ctx.register_library(
        {.key = "test.gdn_chunk_nax", .path = metallib_path});
    const bool icb_ok = ctx.capabilities().profile.compute_icb_eligible;
    const auto prep_info = ctx.warmup_pipeline(
        {.key = "test.gdn_chunk_prepare_c64",
         .library_key = "test.gdn_chunk_nax",
         .function_name = "omlx_m5_gdn_chunk_prepare_c64",
         .variant = "test",
         .support_indirect_command_buffers = icb_ok});
    const auto prep_conv_info = ctx.warmup_pipeline(
        {.key = "test.gdn_chunk_prepare_conv_c64",
         .library_key = "test.gdn_chunk_nax",
         .function_name = "omlx_m5_gdn_chunk_prepare_conv_c64",
         .variant = "test",
         .support_indirect_command_buffers = icb_ok});
    const auto rec_info = ctx.warmup_pipeline(
        {.key = "test.gdn_chunk_recurrence_c64",
         .library_key = "test.gdn_chunk_nax",
         .function_name = "omlx_m5_gdn_chunk_recurrence_c64",
         .variant = "test",
         .support_indirect_command_buffers = icb_ok});
    const auto rec_conv_dv32_info = ctx.warmup_pipeline(
        {.key = "test.gdn_chunk_recurrence_conv_dv32_c64",
         .library_key = "test.gdn_chunk_nax",
         .function_name = "omlx_m5_gdn_chunk_recurrence_conv_dv32_c64",
         .variant = "test",
         .support_indirect_command_buffers = icb_ok});
    const auto rec_dv16_flex_info = ctx.warmup_pipeline(
        {.key = "test.gdn_chunk_recurrence_dv16_flex_c64",
         .library_key = "test.gdn_chunk_nax",
         .function_name = "omlx_m5_gdn_chunk_recurrence_dv16_flex_c64",
         .variant = "test",
         .support_indirect_command_buffers = icb_ok});
    const auto rec_conv_dv16_flex_info = ctx.warmup_pipeline(
        {.key = "test.gdn_chunk_recurrence_conv_dv16_flex_c64",
         .library_key = "test.gdn_chunk_nax",
         .function_name = "omlx_m5_gdn_chunk_recurrence_conv_dv16_flex_c64",
         .variant = "test",
         .support_indirect_command_buffers = icb_ok});
    const auto rec_dv32_flex_info = ctx.warmup_pipeline(
        {.key = "test.gdn_chunk_recurrence_dv32_flex_c64",
         .library_key = "test.gdn_chunk_nax",
         .function_name = "omlx_m5_gdn_chunk_recurrence_dv32_flex_c64",
         .variant = "test",
         .support_indirect_command_buffers = icb_ok});
    const auto rec_conv_dv32_flex_info = ctx.warmup_pipeline(
        {.key = "test.gdn_chunk_recurrence_conv_dv32_flex_c64",
         .library_key = "test.gdn_chunk_nax",
         .function_name = "omlx_m5_gdn_chunk_recurrence_conv_dv32_flex_c64",
         .variant = "test",
         .support_indirect_command_buffers = icb_ok});
    const auto rec_dv64_info = ctx.warmup_pipeline(
        {.key = "test.gdn_chunk_recurrence_dv64_c64",
         .library_key = "test.gdn_chunk_nax",
         .function_name = "omlx_m5_gdn_chunk_recurrence_dv64_c64",
         .variant = "test",
         .support_indirect_command_buffers = icb_ok});
    const auto rec_conv_dv64_info = ctx.warmup_pipeline(
        {.key = "test.gdn_chunk_recurrence_conv_dv64_c64",
         .library_key = "test.gdn_chunk_nax",
         .function_name = "omlx_m5_gdn_chunk_recurrence_conv_dv64_c64",
         .variant = "test",
         .support_indirect_command_buffers = icb_ok});
    const auto ng_bf16_info = ctx.warmup_pipeline(
        {.key = "test.gdn_chunk_norm_gate_inplace_bf16_c64",
         .library_key = "test.gdn_chunk_nax",
         .function_name = "omlx_m5_gdn_chunk_norm_gate_inplace_bf16_c64",
         .variant = "test",
         .support_indirect_command_buffers = icb_ok});
    const auto ng_f16_info = ctx.warmup_pipeline(
        {.key = "test.gdn_chunk_norm_gate_inplace_f16_c64",
         .library_key = "test.gdn_chunk_nax",
         .function_name = "omlx_m5_gdn_chunk_norm_gate_inplace_f16_c64",
         .variant = "test",
         .support_indirect_command_buffers = icb_ok});
    const auto rec_bf16_info = ctx.warmup_pipeline(
        {.key = "test.gdn_chunk_recurrence_mega_bf16_c64",
         .library_key = "test.gdn_chunk_nax",
         .function_name = "omlx_m5_gdn_chunk_recurrence_mega_bf16_c64",
         .variant = "test",
         .support_indirect_command_buffers = icb_ok});
    const auto rec_f16_info = ctx.warmup_pipeline(
        {.key = "test.gdn_chunk_recurrence_mega_f16_c64",
         .library_key = "test.gdn_chunk_nax",
         .function_name = "omlx_m5_gdn_chunk_recurrence_mega_f16_c64",
         .variant = "test",
         .support_indirect_command_buffers = icb_ok});

    prep_tg_bytes = prep_info.static_threadgroup_memory_bytes;
    prep_conv_tg_bytes = prep_conv_info.static_threadgroup_memory_bytes;
    rec_tg_bytes = rec_info.static_threadgroup_memory_bytes;
    rec_conv_dv32_tg_bytes = rec_conv_dv32_info.static_threadgroup_memory_bytes;
    rec_dv16_flex_tg_bytes = rec_dv16_flex_info.static_threadgroup_memory_bytes;
    rec_conv_dv16_flex_tg_bytes =
        rec_conv_dv16_flex_info.static_threadgroup_memory_bytes;
    rec_dv32_flex_tg_bytes = rec_dv32_flex_info.static_threadgroup_memory_bytes;
    rec_conv_dv32_flex_tg_bytes =
        rec_conv_dv32_flex_info.static_threadgroup_memory_bytes;
    rec_dv64_tg_bytes = rec_dv64_info.static_threadgroup_memory_bytes;
    rec_conv_dv64_tg_bytes = rec_conv_dv64_info.static_threadgroup_memory_bytes;
    ng_inplace_bf16_tg_bytes = ng_bf16_info.static_threadgroup_memory_bytes;
    ng_inplace_f16_tg_bytes = ng_f16_info.static_threadgroup_memory_bytes;
    rec_mega_bf16_tg_bytes = rec_bf16_info.static_threadgroup_memory_bytes;
    rec_mega_f16_tg_bytes = rec_f16_info.static_threadgroup_memory_bytes;

    require(prep_info.max_threads_per_threadgroup >= 128ULL &&
                prep_conv_info.max_threads_per_threadgroup >= 128ULL &&
                rec_info.max_threads_per_threadgroup >= 128ULL &&
                rec_conv_dv32_info.max_threads_per_threadgroup >= 128ULL &&
                rec_dv16_flex_info.max_threads_per_threadgroup >= 128ULL &&
                rec_conv_dv16_flex_info.max_threads_per_threadgroup >= 128ULL &&
                rec_dv32_flex_info.max_threads_per_threadgroup >= 128ULL &&
                rec_conv_dv32_flex_info.max_threads_per_threadgroup >= 128ULL &&
                rec_dv64_info.max_threads_per_threadgroup >= 128ULL &&
                rec_conv_dv64_info.max_threads_per_threadgroup >= 128ULL &&
                ng_bf16_info.max_threads_per_threadgroup >= 128ULL &&
                ng_f16_info.max_threads_per_threadgroup >= 128ULL &&
                rec_bf16_info.max_threads_per_threadgroup >= 256ULL &&
                rec_f16_info.max_threads_per_threadgroup >= 256ULL,
            "GDN chunk NAX max_threads_per_threadgroup below required width");

    const U64 apple10_cap = 32768ULL;
    const U64 sram_cap = 16384ULL * sram_scale;
    const U64 dv16_cap = 10240ULL * sram_scale;
    require(prep_tg_bytes <= apple10_cap && prep_conv_tg_bytes <= apple10_cap &&
                rec_tg_bytes <= apple10_cap &&
                rec_conv_dv32_tg_bytes <= apple10_cap &&
                rec_dv16_flex_tg_bytes <= apple10_cap &&
                rec_conv_dv16_flex_tg_bytes <= apple10_cap &&
                rec_dv32_flex_tg_bytes <= apple10_cap &&
                rec_conv_dv32_flex_tg_bytes <= apple10_cap &&
                rec_dv64_tg_bytes <= apple10_cap &&
                rec_conv_dv64_tg_bytes <= apple10_cap &&
                ng_inplace_bf16_tg_bytes <= sram_pad &&
                ng_inplace_f16_tg_bytes <= sram_pad &&
                rec_mega_bf16_tg_bytes <= apple10_cap &&
                rec_mega_f16_tg_bytes <= apple10_cap,
            "GDN chunk NAX static TG SRAM exceeded 32,768 B Apple10 limit");
    require(prep_tg_bytes <= sram_cap && prep_conv_tg_bytes <= sram_cap &&
                rec_tg_bytes <= sram_cap &&
                rec_conv_dv32_tg_bytes <= sram_cap &&
                rec_dv16_flex_tg_bytes <= dv16_cap &&
                rec_conv_dv16_flex_tg_bytes <= dv16_cap &&
                rec_dv32_flex_tg_bytes <= sram_cap &&
                rec_conv_dv32_flex_tg_bytes <= sram_cap &&
                rec_dv64_tg_bytes <= sram_cap &&
                rec_conv_dv64_tg_bytes <= sram_cap &&
                rec_mega_bf16_tg_bytes <= sram_cap &&
                rec_mega_f16_tg_bytes <= sram_cap,
            "GDN chunk NAX static TG SRAM exceeded WP3.3 ceiling (16 KiB / 10 KiB dv16)");
    gpu_pipeline_ready = true;
  } catch (const std::exception &ex) {
    throw std::runtime_error(
        std::string("Apple10+ failed to compile GDN chunk NAX pipeline: ") +
        ex.what());
  }

  return {{"metallib_bytes", std::filesystem::file_size(metallib_path)},
          {"workspace_bytes_35b_1k", ws_1k.total_bytes},
          {"workspace_bytes_27b_2k", ws_2k.total_bytes},
          {"gpu_pipeline_ready", gpu_pipeline_ready},
          {"conv_vec4_t8_tg_sram_bytes",
           conv_vec_info.static_threadgroup_memory_bytes},
          {"prepare_c64_tg_sram_bytes", prep_tg_bytes},
          {"prepare_conv_c64_tg_sram_bytes", prep_conv_tg_bytes},
          {"recurrence_c64_tg_sram_bytes", rec_tg_bytes},
          {"recurrence_conv_dv32_c64_tg_sram_bytes", rec_conv_dv32_tg_bytes},
          {"recurrence_dv16_flex_c64_tg_sram_bytes", rec_dv16_flex_tg_bytes},
          {"recurrence_conv_dv16_flex_c64_tg_sram_bytes",
           rec_conv_dv16_flex_tg_bytes},
          {"recurrence_dv32_flex_c64_tg_sram_bytes", rec_dv32_flex_tg_bytes},
          {"recurrence_conv_dv32_flex_c64_tg_sram_bytes",
           rec_conv_dv32_flex_tg_bytes},
          {"recurrence_dv64_c64_tg_sram_bytes", rec_dv64_tg_bytes},
          {"recurrence_conv_dv64_c64_tg_sram_bytes", rec_conv_dv64_tg_bytes},
          {"norm_gate_inplace_bf16_tg_sram_bytes", ng_inplace_bf16_tg_bytes},
          {"norm_gate_inplace_f16_tg_sram_bytes", ng_inplace_f16_tg_bytes},
          {"recurrence_mega_bf16_c64_tg_sram_bytes", rec_mega_bf16_tg_bytes},
          {"recurrence_mega_f16_c64_tg_sram_bytes", rec_mega_f16_tg_bytes},
          {"pipeline_note", pipeline_note}};
}

Json test_operator_parity(const MetalContext &ctx,
                          const std::filesystem::path &libs,
                          bool gpu_pipeline_ready) {
  // Exercise across T = {64, 73, 100, 128, 512, 1024} (partial tail chunks at
  // T=73 [clen=9 <= 32] and T=100 [clen=36 > 32]), dynamic capacity=1024 -> live=100
  // ICB patching, 0-ULP conv_silu_vec4_t8, mega_bf16 + mega_f16 epilogue fusion,
  // and extreme-decay NaN guard!
  constexpr U32 hk = 4U;
  constexpr U32 hv = 12U; // repeat = 3 (matches Qwen3.8-27B Hk=16, Hv=48!)
  constexpr U32 kd = 128U;
  constexpr U32 vd = 128U;
  constexpr U32 gv = hv * vd;
  constexpr U32 conv_w = 2U * hk * kd + gv;
  constexpr U32 max_t = 1024U;

  std::vector<std::uint16_t> qkv_words(std::size_t(max_t) * conv_w);
  std::vector<std::uint16_t> conv_wt_words(std::size_t(conv_w) * 4U);
  std::vector<std::uint16_t> init_hist_words(3U * conv_w);
  std::vector<std::uint16_t> z_words(std::size_t(max_t) * gv);
  std::vector<std::uint16_t> norm_wt_words(vd);
  std::vector<std::uint16_t> a_words(std::size_t(max_t) * hv);
  std::vector<std::uint16_t> b_words(std::size_t(max_t) * hv);
  std::vector<std::uint16_t> a_log_words(hv);
  std::vector<std::uint16_t> dt_bias_words(hv);
  std::vector<float> init_state(std::size_t(gv) * kd);

  for (std::size_t i = 0; i < qkv_words.size(); ++i) {
    const float val =
        float(int((i * 37ULL + 19ULL) % 251ULL) - 125) / 64.0f;
    qkv_words[i] = float_to_bf16(val);
  }
  for (std::size_t i = 0; i < conv_wt_words.size(); ++i) {
    const float val =
        float(int((i * 17ULL + 5ULL) % 89ULL) - 44) / 64.0f;
    conv_wt_words[i] = float_to_bf16(val);
  }
  for (std::size_t i = 0; i < init_hist_words.size(); ++i) {
    const float val =
        float(int((i * 23ULL + 11ULL) % 131ULL) - 65) / 64.0f;
    init_hist_words[i] = float_to_bf16(val);
  }
  for (std::size_t i = 0; i < z_words.size(); ++i) {
    const float val =
        float(int((i * 31ULL + 13ULL) % 197ULL) - 98) / 64.0f;
    z_words[i] = float_to_bf16(val);
  }
  for (U32 d = 0; d < vd; ++d) {
    norm_wt_words[d] = float_to_bf16(0.75f + 0.5f * float(d % 17U) / 16.0f);
  }
  for (std::size_t i = 0; i < a_words.size(); ++i) {
    const float av = float(int((i * 13ULL + 7ULL) % 101ULL) - 55) / 16.0f;
    const float bv = float(int((i * 29ULL + 3ULL) % 97ULL) - 48) / 16.0f;
    a_words[i] = float_to_bf16(av);
    b_words[i] = float_to_bf16(bv);
  }
  for (U32 h = 0; h < hv; ++h) {
    a_log_words[h] = float_to_bf16(-1.2f + 0.2f * float(h));
    dt_bias_words[h] = float_to_bf16(-0.5f + 0.08f * float(h));
  }
  for (std::size_t i = 0; i < init_state.size(); ++i) {
    init_state[i] = float(int((i * 43ULL + 11ULL) % 199ULL) - 99) / 256.0f;
  }

  auto qkv_buf = ctx.upload(std::as_bytes(std::span(qkv_words)));
  auto conv_wt_buf = ctx.upload(std::as_bytes(std::span(conv_wt_words)));
  auto hist_ref_buf = ctx.make_buffer(init_hist_words.size() * sizeof(std::uint16_t));
  auto hist_nax_buf = ctx.make_buffer(init_hist_words.size() * sizeof(std::uint16_t));
  auto conv_buf = ctx.make_buffer(std::size_t(max_t) * conv_w * sizeof(std::uint16_t));
  auto conv_vec_buf = ctx.make_buffer(std::size_t(max_t) * conv_w * sizeof(std::uint16_t));
  auto z_buf = ctx.upload(std::as_bytes(std::span(z_words)));
  auto norm_wt_buf = ctx.upload(std::as_bytes(std::span(norm_wt_words)));
  auto a_buf = ctx.upload(std::as_bytes(std::span(a_words)));
  auto b_buf = ctx.upload(std::as_bytes(std::span(b_words)));
  auto a_log_buf = ctx.upload(std::as_bytes(std::span(a_log_words)));
  auto dt_bias_buf = ctx.upload(std::as_bytes(std::span(dt_bias_words)));
  auto state_seq_buf = ctx.make_buffer(init_state.size() * sizeof(float));
  auto rec_seq_buf = ctx.make_buffer(std::size_t(max_t) * gv * sizeof(std::uint16_t));
  auto out_seq_bf16_buf = ctx.make_buffer(std::size_t(max_t) * gv * sizeof(std::uint16_t));
  auto out_seq_f16_buf = ctx.make_buffer(std::size_t(max_t) * gv * sizeof(std::uint16_t));
  auto state_nax_buf = ctx.make_buffer(init_state.size() * sizeof(float));
  auto rec_nax_buf = ctx.make_buffer(std::size_t(max_t) * gv * sizeof(std::uint16_t));
  auto out_nax_bf16_buf = ctx.make_buffer(std::size_t(max_t) * gv * sizeof(std::uint16_t));
  auto out_nax_f16_buf = ctx.make_buffer(std::size_t(max_t) * gv * sizeof(std::uint16_t));
  const auto ws_layout = gdn_chunk_nax_workspace_layout(max_t, hk, hv);
  auto ws_buf = ctx.make_private_buffer(ws_layout.total_bytes);

  // 0. Verify 0-ULP bit-identity of `omlx_m5_gdn_conv_silu_vec4_t8` vs `omlx_m5_gdn_conv_silu_2d`!
  for (U32 ct : {4U, 8U, 13U, 64U, 100U, 1024U}) {
    hist_ref_buf.write(std::as_bytes(std::span(init_hist_words)));
    hist_nax_buf.write(std::as_bytes(std::span(init_hist_words)));
    const auto params =
        words({hk, hv, kd, vd, conv_w, 4U, ct, word(1.0e-6f)});
    {
      Encoder e(ctx, libs, ct, "test.conv2d.ref." + std::to_string(ct));
      auto &d = e.emit("gdn_layer", "omlx_m5_gdn_conv_silu_2d",
                       {.width = conv_w, .height = ct}, {.width = 64, .height = 4},
                       {{&qkv_buf, 0, qkv_buf.size()},
                        {&conv_wt_buf, 0, conv_wt_buf.size()},
                        {&hist_ref_buf, 0, hist_ref_buf.size()},
                        {&conv_buf, 0, conv_buf.size()}});
      e.dynamic(d, 4, params);
      auto &ch = e.emit("gdn_layer", "omlx_m5_gdn_commit_history",
                        {.width = conv_w}, {.width = 256},
                        {{&hist_ref_buf, 0, hist_ref_buf.size()},
                         {&qkv_buf, 0, qkv_buf.size()}});
      e.dynamic(ch, 2, params);
      auto prof = e.finish(false);
      const std::array calls{MetalCommandInvocation{
          .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
      (void)ctx.execute_batch(calls);
    }
    {
      Encoder e(ctx, libs, ct, "test.conv_vec4." + std::to_string(ct));
      emit_gdn_conv_silu(e, ct, conv_w, {&qkv_buf, 0, qkv_buf.size()},
                         {&conv_wt_buf, 0, conv_wt_buf.size()},
                         {&hist_nax_buf, 0, hist_nax_buf.size()},
                         {&conv_vec_buf, 0, conv_vec_buf.size()}, params);
      auto prof = e.finish(false);
      const std::array calls{MetalCommandInvocation{
          .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
      (void)ctx.execute_batch(calls);
    }
    require(read_u16_buf(conv_buf, std::size_t(ct) * conv_w) ==
                    read_u16_buf(conv_vec_buf, std::size_t(ct) * conv_w) &&
                read_u16_buf(hist_ref_buf, init_hist_words.size()) ==
                    read_u16_buf(hist_nax_buf, init_hist_words.size()),
            "omlx_m5_gdn_conv_silu_vec4_t8 0-ULP mismatch at T=" +
                std::to_string(ct));
  }

  // Materialize full max_t convolved words for standalone recurrence tests.
  const auto conv_words = read_u16_buf(conv_buf, std::size_t(max_t) * conv_w);

  auto run_seq_gpu = [&](U32 live_t, U32 mp) {
    hist_ref_buf.write(std::as_bytes(std::span(init_hist_words)));
    state_seq_buf.write(std::as_bytes(std::span(init_state)));
    Encoder e(ctx, libs, live_t, "test.gdn.seq." + std::to_string(live_t));
    const auto params =
        words({hk, hv, kd, vd, conv_w, 4U, live_t, word(1.0e-6f)});
    emit_gdn_conv_silu(e, live_t, conv_w, {&qkv_buf, 0, qkv_buf.size()},
                       {&conv_wt_buf, 0, conv_wt_buf.size()},
                       {&hist_ref_buf, 0, hist_ref_buf.size()},
                       {&conv_buf, 0, conv_buf.size()}, params);
    emit_gdn_recurrent_forward(
        e, live_t, gv, kd, vd, {&conv_buf, 0, conv_buf.size()},
        {&a_buf, 0, a_buf.size()}, {&b_buf, 0, b_buf.size()},
        {&a_log_buf, 0, a_log_buf.size()},
        {&dt_bias_buf, 0, dt_bias_buf.size()},
        {&state_seq_buf, 0, state_seq_buf.size()},
        {&rec_seq_buf, 0, rec_seq_buf.size()}, params, 8U);
    auto &ng_bf16 = e.emit(
        "gdn_layer", "omlx_m5_gdn_norm_gate",
        {.width = 32, .height = U64(live_t) * hv}, {.width = 32},
        {{&rec_seq_buf, 0, rec_seq_buf.size()},
         {&z_buf, 0, z_buf.size()},
         {&norm_wt_buf, 0, norm_wt_buf.size()},
         {&out_seq_bf16_buf, 0, out_seq_bf16_buf.size()}});
    e.dynamic(ng_bf16, 4, params);
    auto &ng_f16 = e.emit(
        "gdn_layer", "omlx_m5_gdn_norm_gate_f16",
        {.width = 32, .height = U64(mp) * hv}, {.width = 32},
        {{&rec_seq_buf, 0, rec_seq_buf.size()},
         {&z_buf, 0, z_buf.size()},
         {&norm_wt_buf, 0, norm_wt_buf.size()},
         {&out_seq_f16_buf, 0, out_seq_f16_buf.size()}});
    e.dynamic(ng_f16, 4, params);
    auto prof = e.finish(true);
    const std::array calls{MetalCommandInvocation{
        .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
    (void)ctx.execute_batch(calls);
  };

  Json width_reports = Json::array();
  for (U32 live_t : {64U, 73U, 100U, 128U, 512U, 1024U}) {
    const U32 cap_t = (live_t == 100U) ? 1024U : ((live_t == 73U) ? 128U : live_t);
    const U32 mp = ((cap_t + 7U) / 8U) * 8U;
    run_seq_gpu(live_t, mp);
    const auto seq_rec =
        u16_bf16_to_f32(read_u16_buf(rec_seq_buf, std::size_t(live_t) * gv));
    const auto seq_out_bf16 =
        u16_bf16_to_f32(read_u16_buf(out_seq_bf16_buf, std::size_t(live_t) * gv));
    const auto seq_out_f16 =
        u16_f16_to_f32(read_u16_buf(out_seq_f16_buf, std::size_t(live_t) * gv));
    const auto seq_state = read_f32_buf(state_seq_buf, init_state.size());
    const auto seq_hist = read_u16_buf(hist_ref_buf, init_hist_words.size());

    std::vector<float> cpu_state = init_state;
    std::vector<std::uint16_t> cpu_rec_u16;
    cpu_gdn_chunk_c64(live_t, hk, hv, conv_words, a_words, b_words, a_log_words,
                      dt_bias_words, cpu_state, cpu_rec_u16);
    const auto cpu_rec = u16_bf16_to_f32(cpu_rec_u16);

    const auto cpu_rec_err =
        compare_f32(cpu_rec, seq_rec, "cpu_chunk_rec_T" + std::to_string(live_t));
    const auto cpu_st_err =
        compare_f32(cpu_state, seq_state, "cpu_chunk_st_T" + std::to_string(live_t));
    require(cpu_rec_err.max_abs <= 2.5e-2 && cpu_rec_err.rel_l2 <= 5.0e-3 &&
                cpu_st_err.max_abs <= 5.0e-3 && cpu_st_err.rel_l2 <= 3.0e-3,
            "CPU C=64 BF16-NAX chunk reference diverged from sequential recurrence at T=" +
                std::to_string(live_t));

    Json entry = {{"tokens", live_t},
                  {"cpu_rec_max_abs", cpu_rec_err.max_abs},
                  {"cpu_state_max_abs", cpu_st_err.max_abs}};

    if (gpu_pipeline_ready) {
      // A) Standalone `emit_gdn_recurrent_forward` (`omlx_m5_gdn_chunk_{prepare,recurrence}_c64`)
      {
        Encoder e(ctx, libs, cap_t,
                  "test.gdn.nax.standalone.cap" + std::to_string(cap_t) + ".live" +
                      std::to_string(live_t));
        const auto params =
            words({hk, hv, kd, vd, conv_w, 4U, cap_t, word(1.0e-6f)});
        emit_gdn_recurrent_forward(
            e, cap_t, gv, kd, vd, {&conv_buf, 0, conv_buf.size()},
            {&a_buf, 0, a_buf.size()}, {&b_buf, 0, b_buf.size()},
            {&a_log_buf, 0, a_log_buf.size()},
            {&dt_bias_buf, 0, dt_bias_buf.size()},
            {&state_nax_buf, 0, state_nax_buf.size()},
            {&rec_nax_buf, 0, rec_nax_buf.size()}, params, 8U,
            {&ws_buf, 0, ws_buf.size()}, true, hk, hv);
        require(e.profile.gdn_numeric_contract_id ==
                    "gdn.chunk64_bf16_nax.f32_state.conv_bf16.v1",
                "standalone chunk64 NAX contract ID not set");
        auto prof = e.finish(true);
        for (const auto &patch : prof.patches) {
          const U32 v = live_t * patch.multiplier;
          std::memcpy(prof.parameter_data.data() + patch.offset + patch.word * 4U,
                      &v, 4U);
        }
        prof.parameters.write("step", prof.parameter_data);

        std::vector<std::uint16_t> sentinel(std::size_t(max_t) * gv, 0xa5a5U);
        for (bool use_icb : {false, true}) {
          if (use_icb && !prof.icb.has_value()) {
            continue;
          }
          state_nax_buf.write(std::as_bytes(std::span(init_state)));
          rec_nax_buf.write(std::as_bytes(std::span(sentinel)));
          if (use_icb) {
            (void)ctx.replay_icb(*prof.icb);
          } else {
            const std::array calls{MetalCommandInvocation{
                .plan = &prof.plan,
                .bindings = prof.bindings,
                .parameters = &prof.parameters}};
            (void)ctx.execute_batch(calls);
          }
          const auto all_u16 = read_u16_buf(rec_nax_buf, std::size_t(max_t) * gv);
          for (std::size_t idx = std::size_t(live_t) * gv; idx < all_u16.size();
               ++idx) {
            require(all_u16[idx] == 0xa5a5U,
                    "GDN chunk64 NAX overwrote sentinel past live_t");
          }
          const auto gpu_rec = u16_bf16_to_f32(std::span<const std::uint16_t>(
              all_u16.data(), std::size_t(live_t) * gv));
          const auto gpu_state = read_f32_buf(state_nax_buf, init_state.size());

          const auto rec_err = compare_f32(
              gpu_rec, seq_rec, "gpu_nax_rec_T" + std::to_string(live_t));
          const auto st_err = compare_f32(
              gpu_state, seq_state, "gpu_nax_st_T" + std::to_string(live_t));
          const auto vs_cpu_st = compare_f32(
              gpu_state, cpu_state, "gpu_vs_cpu_st_T" + std::to_string(live_t));
          require(rec_err.max_abs <= 2.5e-2 && rec_err.rel_l2 <= 5.0e-3 &&
                      st_err.max_abs <= 5.0e-3 && st_err.rel_l2 <= 3.0e-3 &&
                      vs_cpu_st.max_abs <= 2.0e-3,
                  "GPU C=64 NAX kernel diverged at T=" + std::to_string(live_t) +
                      " rec_max=" + std::to_string(rec_err.max_abs) +
                      " rec_rel=" + std::to_string(rec_err.rel_l2) +
                      " state_max=" + std::to_string(st_err.max_abs) +
                      " state_rel=" + std::to_string(st_err.rel_l2) +
                      " cpu_state_max=" + std::to_string(vs_cpu_st.max_abs));
          entry[use_icb ? "gpu_icb_rec_max_abs" : "gpu_rec_max_abs"] =
              rec_err.max_abs;
          entry[use_icb ? "gpu_icb_state_max_abs" : "gpu_state_max_abs"] =
              st_err.max_abs;
          entry[use_icb ? "gpu_icb_vs_cpu_state_max_abs" : "gpu_vs_cpu_state_max_abs"] =
              vs_cpu_st.max_abs;
        }
      }

      // B) Full Monolithic Mega-Prefill (`try_emit_gdn_mega_prefill`, both BF16 & FP16 epilogues!)
      const auto standalone_rec_u16 =
          read_u16_buf(rec_nax_buf, std::size_t(live_t) * gv);
      const auto standalone_state = read_f32_buf(state_nax_buf, init_state.size());

      // Compute 0-ULP reference of norm_gate(standalone_rec_u16) so we verify the
      // fused epilogue is 0-ULP bit-for-bit identical to separate norm_gate{_f16}!
      rec_seq_buf.write(std::as_bytes(std::span(standalone_rec_u16)));
      {
        Encoder en(ctx, libs, live_t, "test.epilogue.exact." + std::to_string(live_t));
        const auto p8 = words({hk, hv, kd, vd, conv_w, 4U, live_t, word(1.0e-6f)});
        auto &d1 = en.emit("gdn_layer", "omlx_m5_gdn_norm_gate",
                           {.width = 32, .height = U64(live_t) * hv}, {.width = 32},
                           {{&rec_seq_buf, 0, rec_seq_buf.size()},
                            {&z_buf, 0, z_buf.size()},
                            {&norm_wt_buf, 0, norm_wt_buf.size()},
                            {&out_seq_bf16_buf, 0, out_seq_bf16_buf.size()}});
        en.dynamic(d1, 4, p8);
        auto &d2 = en.emit("gdn_layer", "omlx_m5_gdn_norm_gate_f16",
                           {.width = 32, .height = U64(mp) * hv}, {.width = 32},
                           {{&rec_seq_buf, 0, rec_seq_buf.size()},
                            {&z_buf, 0, z_buf.size()},
                            {&norm_wt_buf, 0, norm_wt_buf.size()},
                            {&out_seq_f16_buf, 0, out_seq_f16_buf.size()}});
        en.dynamic(d2, 4, p8);
        auto prof = en.finish(false);
        const std::array calls{MetalCommandInvocation{
            .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
        (void)ctx.execute_batch(calls);
      }
      const auto exact_epilogue_bf16 =
          read_u16_buf(out_seq_bf16_buf, std::size_t(live_t) * gv);
      const auto exact_epilogue_f16 =
          read_u16_buf(out_seq_f16_buf, std::size_t(live_t) * gv);

      for (bool out_f16 : {false, true}) {
        Encoder e(ctx, libs, cap_t,
                  std::string("test.gdn.mega.") + (out_f16 ? "f16." : "bf16.") +
                      std::to_string(live_t));
        const auto p8 = words({hk, hv, kd, vd, conv_w, 4U, cap_t, word(1.0e-6f)});
        const auto p9 =
            words({hk, hv, kd, vd, conv_w, 4U, cap_t, word(1.0e-6f), mp});
        Ref dst_ref = out_f16 ? Ref{&out_nax_f16_buf, 0, out_nax_f16_buf.size()}
                              : Ref{&out_nax_bf16_buf, 0, out_nax_bf16_buf.size()};
        const bool ok = try_emit_gdn_mega_prefill(
            e, cap_t, gv, hk, hv, kd, vd, conv_w,
            {&qkv_buf, 0, qkv_buf.size()},
            {&conv_wt_buf, 0, conv_wt_buf.size()},
            {&hist_nax_buf, 0, hist_nax_buf.size()},
            {&a_buf, 0, a_buf.size()},
            {&b_buf, 0, b_buf.size()},
            {&a_log_buf, 0, a_log_buf.size()},
            {&dt_bias_buf, 0, dt_bias_buf.size()},
            {&state_nax_buf, 0, state_nax_buf.size()},
            {&z_buf, 0, z_buf.size()},
            {&norm_wt_buf, 0, norm_wt_buf.size()},
            dst_ref, out_f16, {&ws_buf, 0, ws_buf.size()}, true, p8, p9, true);
        require(ok && e.profile.gdn_numeric_contract_id ==
                          "gdn.chunk64_bf16_nax.f32_state.mega_v1",
                "try_emit_gdn_mega_prefill failed to emit mega contract");
        auto prof = e.finish(true);
        for (const auto &patch : prof.patches) {
          const U32 v = live_t * patch.multiplier;
          std::memcpy(prof.parameter_data.data() + patch.offset + patch.word * 4U,
                      &v, 4U);
        }
        prof.parameters.write("step", prof.parameter_data);

        std::vector<std::uint16_t> sentinel(std::size_t(max_t) * gv, 0x5a5aU);
        hist_nax_buf.write(std::as_bytes(std::span(init_hist_words)));
        state_nax_buf.write(std::as_bytes(std::span(init_state)));
        if (out_f16) {
          out_nax_f16_buf.write(std::as_bytes(std::span(sentinel)));
        } else {
          out_nax_bf16_buf.write(std::as_bytes(std::span(sentinel)));
        }
        if (prof.icb.has_value()) {
          (void)ctx.replay_icb(*prof.icb);
        } else {
          const std::array calls{MetalCommandInvocation{
              .plan = &prof.plan,
              .bindings = prof.bindings,
              .parameters = &prof.parameters}};
          (void)ctx.execute_batch(calls);
        }

        // Verify 0-ULP bit-exact match of fused conv + fused epilogue + state + history!
        require(read_f32_buf(state_nax_buf, init_state.size()) == standalone_state,
                "mega prefill state 0-ULP mismatch vs standalone chunk64 at T=" +
                    std::to_string(live_t));
        require(read_u16_buf(hist_nax_buf, init_hist_words.size()) == seq_hist,
                "mega prefill committed history 0-ULP mismatch at T=" +
                    std::to_string(live_t));
        if (!out_f16) {
          const auto all_bf16 =
              read_u16_buf(out_nax_bf16_buf, std::size_t(max_t) * gv);
          require(std::equal(exact_epilogue_bf16.begin(),
                             exact_epilogue_bf16.end(), all_bf16.begin()),
                  "mega_bf16 epilogue 0-ULP mismatch vs gdn_norm_gate at T=" +
                      std::to_string(live_t));
          for (std::size_t idx = std::size_t(live_t) * gv; idx < all_bf16.size();
               ++idx) {
            require(all_bf16[idx] == 0x5a5aU,
                    "mega_bf16 overwrote sentinel past live_t");
          }
          const auto end_err =
              compare_f32(u16_bf16_to_f32(exact_epilogue_bf16), seq_out_bf16,
                          "mega_bf16_vs_seq");
          require(end_err.max_abs <= 8.0e-2 && end_err.rel_l2 <= 1.5e-2,
                  "mega_bf16 diverged from sequential output at T=" +
                      std::to_string(live_t) +
                      " (max_abs=" + std::to_string(end_err.max_abs) +
                      ", rel_l2=" + std::to_string(end_err.rel_l2) + ")");
          entry["mega_bf16_vs_seq_max_abs"] = end_err.max_abs;
        } else {
          const auto all_f16 =
              read_u16_buf(out_nax_f16_buf, std::size_t(max_t) * gv);
          require(std::equal(exact_epilogue_f16.begin(),
                             exact_epilogue_f16.end(), all_f16.begin()),
                  "mega_f16 epilogue 0-ULP mismatch vs gdn_norm_gate_f16 at T=" +
                      std::to_string(live_t));
          const U32 pad_end = std::min(mp, ((live_t + 63U) / 64U) * 64U);
          for (std::size_t idx = std::size_t(live_t) * gv;
               idx < std::size_t(pad_end) * gv; ++idx) {
            require(all_f16[idx] == 0x0000U,
                    "mega_f16 failed to zero-pad tail row up to ceil64(live_t)");
          }
          for (std::size_t idx = std::size_t(pad_end) * gv; idx < all_f16.size();
               ++idx) {
            require(all_f16[idx] == 0x5a5aU,
                    "mega_f16 overwrote sentinel past ceil64(live_t)");
          }
          const auto end_err =
              compare_f32(u16_f16_to_f32(exact_epilogue_f16), seq_out_f16,
                          "mega_f16_vs_seq");
          require(end_err.max_abs <= 8.0e-2 && end_err.rel_l2 <= 1.5e-2,
                  "mega_f16 diverged from sequential output at T=" +
                      std::to_string(live_t) +
                      " (max_abs=" + std::to_string(end_err.max_abs) +
                      ", rel_l2=" + std::to_string(end_err.rel_l2) + ")");
          entry["mega_f16_vs_seq_max_abs"] = end_err.max_abs;
        }
      }
    }
    width_reports.push_back(std::move(entry));
  }

  // Extreme negative log-decay NaN-immunity test (G_63 < -1000 where exp(G_63)==0 -> 0/0 in naive ratio!)
  {
    std::vector<std::uint16_t> strong_a(std::size_t(100U) * hv,
                                        float_to_bf16(32.0f));
    std::vector<std::uint16_t> strong_alog(hv, float_to_bf16(1.8f));
    a_buf.write(std::as_bytes(std::span(strong_a)));
    a_log_buf.write(std::as_bytes(std::span(strong_alog)));

    run_seq_gpu(100U, 104U);
    const auto seq_rec =
        u16_bf16_to_f32(read_u16_buf(rec_seq_buf, std::size_t(100U) * gv));
    const auto seq_st = read_f32_buf(state_seq_buf, init_state.size());

    std::vector<float> cpu_st = init_state;
    std::vector<std::uint16_t> cpu_rec_u16;
    cpu_gdn_chunk_c64(100U, hk, hv, conv_words, strong_a, b_words, strong_alog,
                      dt_bias_words, cpu_st, cpu_rec_u16);
    const auto cpu_err =
        compare_f32(u16_bf16_to_f32(cpu_rec_u16), seq_rec, "strong_decay_cpu");
    const auto cpu_st_err = compare_f32(cpu_st, seq_st, "strong_decay_cpu_st");
    require(cpu_err.max_abs <= 2.5e-2 && cpu_err.rel_l2 <= 1.0e-2 &&
                cpu_st_err.max_abs <= 5.0e-3 && cpu_st_err.rel_l2 <= 1.0e-2,
            "strong-decay NaN-proof CPU check failed (rec_max=" +
                std::to_string(cpu_err.max_abs) +
                ", rec_rel=" + std::to_string(cpu_err.rel_l2) +
                ", st_max=" + std::to_string(cpu_st_err.max_abs) +
                ", st_rel=" + std::to_string(cpu_st_err.rel_l2) + ")");

    if (gpu_pipeline_ready) {
      state_nax_buf.write(std::as_bytes(std::span(init_state)));
      Encoder e(ctx, libs, 128U, "test.gdn.nax.strong_decay");
      const auto params =
          words({hk, hv, kd, vd, conv_w, 4U, 128U, word(1.0e-6f)});
      emit_gdn_recurrent_forward(
          e, 128U, gv, kd, vd, {&conv_buf, 0, conv_buf.size()},
          {&a_buf, 0, a_buf.size()}, {&b_buf, 0, b_buf.size()},
          {&a_log_buf, 0, a_log_buf.size()},
          {&dt_bias_buf, 0, dt_bias_buf.size()},
          {&state_nax_buf, 0, state_nax_buf.size()},
          {&rec_nax_buf, 0, rec_nax_buf.size()}, params, 8U,
          {&ws_buf, 0, ws_buf.size()}, true, hk, hv);
      auto prof = e.finish(false);
      for (const auto &patch : prof.patches) {
        const U32 v = 100U * patch.multiplier;
        std::memcpy(prof.parameter_data.data() + patch.offset + patch.word * 4U,
                    &v, 4U);
      }
      prof.parameters.write("step", prof.parameter_data);
      const std::array calls{MetalCommandInvocation{
          .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
      (void)ctx.execute_batch(calls);
      const auto gpu_rec =
          u16_bf16_to_f32(read_u16_buf(rec_nax_buf, std::size_t(100U) * gv));
      const auto gpu_st = read_f32_buf(state_nax_buf, init_state.size());
      const auto g_err = compare_f32(gpu_rec, seq_rec, "strong_decay_gpu");
      const auto gs_err = compare_f32(gpu_st, seq_st, "strong_decay_gpu_st");
      require(g_err.max_abs <= 2.5e-2 && g_err.rel_l2 <= 1.0e-2 &&
                  gs_err.max_abs <= 5.0e-3 && gs_err.rel_l2 <= 1.0e-2,
              "strong-decay NaN-proof GPU check failed (rec_max=" +
                  std::to_string(g_err.max_abs) +
                  ", rec_rel=" + std::to_string(g_err.rel_l2) +
                  ", st_max=" + std::to_string(gs_err.max_abs) +
                  ", st_rel=" + std::to_string(gs_err.rel_l2) + ")");
    }
  }

  return width_reports;
}

Json test_dv64_zero_ulp_parity(const MetalContext &ctx,
                                const std::filesystem::path &libs,
                                bool gpu_pipeline_ready) {
  // Verify heuristic and OMLX_M5_GDN_STAGE2_SLICE override first.
  {
    ScopedEnv clear_slice("OMLX_M5_GDN_STAGE2_SLICE", nullptr);
    require(!gdn_stage2_use_dv64(48U, 80U), "Hv=48 on 80-core defaults to dv32");
    require(!gdn_stage2_use_dv64(48U, 64U), "Hv=48 on 64-core defaults to dv32");
    require(!gdn_stage2_use_dv64(32U, 80U), "Hv=32 on 80-core defaults to dv32");
    require(!gdn_stage2_use_dv64(32U, 64U), "Hv=32 on 64-core defaults to dv32");
    require(!gdn_stage2_use_dv64(48U, 0U), "default gpu_cores=80 defaults to dv32 for Hv=48");
    require(!gdn_stage2_use_dv64(32U, 0U), "default gpu_cores=80 defaults to dv32 for Hv=32");
  }
  {
    ScopedEnv force_64("OMLX_M5_GDN_STAGE2_SLICE", "64");
    require(gdn_stage2_use_dv64(32U, 80U), "OMLX_M5_GDN_STAGE2_SLICE=64 override failed");
  }
  {
    ScopedEnv force_32("OMLX_M5_GDN_STAGE2_SLICE", "32");
    require(!gdn_stage2_use_dv64(48U, 80U), "OMLX_M5_GDN_STAGE2_SLICE=32 override failed");
  }

  if (!gpu_pipeline_ready) {
    return {{"skipped", true}};
  }

  Json reports = Json::array();
  constexpr U32 kd = 128U;
  constexpr U32 vd = 128U;
  constexpr U32 max_t = 2048U;

  struct Geom {
    const char *name;
    U32 hk;
    U32 hv;
  };
  for (const auto &g : std::array<Geom, 2>{{{"27b_hv48", 16U, 48U}, {"35b_hv32", 16U, 32U}}}) {
    const U32 hk = g.hk;
    const U32 hv = g.hv;
    const U32 gv = hv * vd;
    const U32 conv_w = 2U * hk * kd + gv;

    std::vector<std::uint16_t> qkv_words(std::size_t(max_t) * conv_w);
    std::vector<std::uint16_t> conv_wt_words(std::size_t(conv_w) * 4U);
    std::vector<std::uint16_t> init_hist_words(3U * conv_w);
    std::vector<std::uint16_t> z_words(std::size_t(max_t) * gv);
    std::vector<std::uint16_t> norm_wt_words(vd);
    std::vector<std::uint16_t> a_words(std::size_t(max_t) * hv);
    std::vector<std::uint16_t> b_words(std::size_t(max_t) * hv);
    std::vector<std::uint16_t> a_log_words(hv);
    std::vector<std::uint16_t> dt_bias_words(hv);
    std::vector<float> init_state(std::size_t(gv) * kd);

    for (std::size_t i = 0; i < qkv_words.size(); ++i) {
      qkv_words[i] = float_to_bf16(float(int((i * 37ULL + 19ULL + hv) % 251ULL) - 125) / 64.0f);
    }
    for (std::size_t i = 0; i < conv_wt_words.size(); ++i) {
      conv_wt_words[i] = float_to_bf16(float(int((i * 17ULL + 5ULL) % 89ULL) - 44) / 64.0f);
    }
    for (std::size_t i = 0; i < init_hist_words.size(); ++i) {
      init_hist_words[i] = float_to_bf16(float(int((i * 23ULL + 11ULL) % 131ULL) - 65) / 64.0f);
    }
    for (std::size_t i = 0; i < z_words.size(); ++i) {
      z_words[i] = float_to_bf16(float(int((i * 31ULL + 13ULL) % 197ULL) - 98) / 64.0f);
    }
    for (U32 d = 0; d < vd; ++d) {
      norm_wt_words[d] = float_to_bf16(0.75f + 0.5f * float(d % 17U) / 16.0f);
    }
    for (std::size_t i = 0; i < a_words.size(); ++i) {
      a_words[i] = float_to_bf16(float(int((i * 13ULL + 7ULL) % 101ULL) - 55) / 16.0f);
      b_words[i] = float_to_bf16(float(int((i * 29ULL + 3ULL) % 97ULL) - 48) / 16.0f);
    }
    for (U32 h = 0; h < hv; ++h) {
      a_log_words[h] = float_to_bf16(-1.2f + 0.05f * float(h));
      dt_bias_words[h] = float_to_bf16(-0.5f + 0.03f * float(h));
    }
    for (std::size_t i = 0; i < init_state.size(); ++i) {
      init_state[i] = float(int((i * 43ULL + 11ULL) % 199ULL) - 99) / 256.0f;
    }

    auto qkv_buf = ctx.upload(std::as_bytes(std::span(qkv_words)));
    auto conv_wt_buf = ctx.upload(std::as_bytes(std::span(conv_wt_words)));
    auto hist_32_buf = ctx.make_buffer(init_hist_words.size() * 2ULL);
    auto hist_64_buf = ctx.make_buffer(init_hist_words.size() * 2ULL);
    auto z_buf = ctx.upload(std::as_bytes(std::span(z_words)));
    auto norm_wt_buf = ctx.upload(std::as_bytes(std::span(norm_wt_words)));
    auto a_buf = ctx.upload(std::as_bytes(std::span(a_words)));
    auto b_buf = ctx.upload(std::as_bytes(std::span(b_words)));
    auto a_log_buf = ctx.upload(std::as_bytes(std::span(a_log_words)));
    auto dt_bias_buf = ctx.upload(std::as_bytes(std::span(dt_bias_words)));
    auto state_32_buf = ctx.make_buffer(init_state.size() * sizeof(float));
    auto state_64_buf = ctx.make_buffer(init_state.size() * sizeof(float));
    auto rec_32_buf = ctx.make_buffer(std::size_t(max_t) * gv * 2ULL);
    auto rec_64_buf = ctx.make_buffer(std::size_t(max_t) * gv * 2ULL);
    const auto ws_layout = gdn_chunk_nax_workspace_layout(max_t, hk, hv);
    auto ws_buf = ctx.make_private_buffer(ws_layout.total_bytes);

    for (U32 live_t : {64U, 128U, 193U, 2048U}) {
      const U32 mp = ((live_t + 7U) / 8U) * 8U;
      const auto p9 = words({hk, hv, kd, vd, conv_w, 4U, live_t, word(1.0e-6f), mp});
      const auto ws_t = gdn_chunk_nax_workspace_layout(live_t, hk, hv);
      const Ref qk_ref{&ws_buf, 0, ws_t.qk_bytes};
      const Ref ctrl_ref{&ws_buf, ws_t.qk_bytes, ws_t.ctrl_bytes};

      // Direct Stage 1 + Stage 2 raw recurrent_out & state0 0-ULP comparison: dv32 vs dv64!
      auto run_stage2 = [&](bool use_dv64, MetalBuffer &st_buf, MetalBuffer &rec_buf) {
        st_buf.write(std::as_bytes(std::span(init_state)));
        std::vector<std::uint16_t> sentinel(std::size_t(live_t) * gv, 0xA5A5U);
        rec_buf.write(std::as_bytes(std::span(sentinel)));
        hist_32_buf.write(std::as_bytes(std::span(init_hist_words)));
        Encoder e(ctx, libs, live_t,
                  std::string("test.gdn.") + g.name + (use_dv64 ? ".dv64.T" : ".dv32.T") +
                      std::to_string(live_t));
        auto &prep = e.emit(
            "gdn_chunk_nax", "omlx_m5_gdn_chunk_prepare_conv_c64",
            {.width = U64(hk) * 128U, .height = ws_t.max_chunks}, {.width = 128U},
            {{&qkv_buf, 0, qkv_buf.size()},
             {&conv_wt_buf, 0, conv_wt_buf.size()},
             {&hist_32_buf, 0, hist_32_buf.size()},
             {&a_buf, 0, a_buf.size()},
             {&b_buf, 0, b_buf.size()},
             {&a_log_buf, 0, a_log_buf.size()},
             {&dt_bias_buf, 0, dt_bias_buf.size()},
             qk_ref,
             ctrl_ref});
        e.dynamic(prep, 9, p9);
        auto &rec = e.emit(
            "gdn_chunk_nax",
            use_dv64 ? "omlx_m5_gdn_chunk_recurrence_conv_dv64_c64"
                     : "omlx_m5_gdn_chunk_recurrence_conv_dv32_c64",
            {.width = U64(hv) * 128U, .height = use_dv64 ? 2U : 4U}, {.width = 128U},
            {{&qkv_buf, 0, qkv_buf.size()},
             {&conv_wt_buf, 0, conv_wt_buf.size()},
             {&hist_32_buf, 0, hist_32_buf.size()},
             qk_ref,
             ctrl_ref,
             {&st_buf, 0, st_buf.size()},
             {&rec_buf, 0, rec_buf.size()}});
        e.dynamic(rec, 7, p9);
        auto prof = e.finish(false);
        const std::array calls{MetalCommandInvocation{
            .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
        (void)ctx.execute_batch(calls);
      };

      run_stage2(false, state_32_buf, rec_32_buf);
      run_stage2(true, state_64_buf, rec_64_buf);

      const auto rec32 = read_u16_buf(rec_32_buf, std::size_t(live_t) * gv);
      const auto rec64 = read_u16_buf(rec_64_buf, std::size_t(live_t) * gv);
      const auto st32 = read_f32_buf(state_32_buf, init_state.size());
      const auto st64 = read_f32_buf(state_64_buf, init_state.size());

      if (rec32 != rec64) {
        std::size_t first_i = 0;
        while (first_i < rec32.size() && rec32[first_i] == rec64[first_i]) ++first_i;
        require(false,
                std::string(g.name) + " dv64 vs dv32 recurrent_out 0-ULP mismatch at T=" +
                    std::to_string(live_t) + " i=" + std::to_string(first_i) +
                    " rec32=" + std::to_string(rec32[first_i]) +
                    " rec64=" + std::to_string(rec64[first_i]));
      }
      require(st32 == st64,
              std::string(g.name) + " dv64 vs dv32 state0 0-ULP mismatch at T=" +
                  std::to_string(live_t));

      // Also verify try_emit_gdn_mega_prefill with OMLX_M5_GDN_STAGE2_SLICE=64 vs =32!
      const auto p8 = words({hk, hv, kd, vd, conv_w, 4U, live_t, word(1.0e-6f)});
      auto run_mega = [&](const char *slice_val, MetalBuffer &st_buf,
                          MetalBuffer &hist_buf, MetalBuffer &out_buf) {
        ScopedEnv env_slice("OMLX_M5_GDN_STAGE2_SLICE", slice_val);
        st_buf.write(std::as_bytes(std::span(init_state)));
        hist_buf.write(std::as_bytes(std::span(init_hist_words)));
        Encoder e(ctx, libs, live_t,
                  std::string("test.gdn.mega.") + g.name + ".s" + slice_val + ".T" +
                      std::to_string(live_t));
        const bool ok = try_emit_gdn_mega_prefill(
            e, live_t, gv, hk, hv, kd, vd, conv_w,
            {&qkv_buf, 0, qkv_buf.size()},
            {&conv_wt_buf, 0, conv_wt_buf.size()},
            {&hist_buf, 0, hist_buf.size()},
            {&a_buf, 0, a_buf.size()},
            {&b_buf, 0, b_buf.size()},
            {&a_log_buf, 0, a_log_buf.size()},
            {&dt_bias_buf, 0, dt_bias_buf.size()},
            {&st_buf, 0, st_buf.size()},
            {&z_buf, 0, z_buf.size()},
            {&norm_wt_buf, 0, norm_wt_buf.size()},
            {&out_buf, 0, out_buf.size()}, false, {&ws_buf, 0, ws_buf.size()},
            true, p8, p9, false, 80U);
        require(ok, "try_emit_gdn_mega_prefill failed in dv64 test");
        auto prof = e.finish(false);
        const std::array calls{MetalCommandInvocation{
            .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
        (void)ctx.execute_batch(calls);
      };
      run_mega("32", state_32_buf, hist_32_buf, rec_32_buf);
      run_mega("64", state_64_buf, hist_64_buf, rec_64_buf);
      require(read_u16_buf(rec_32_buf, std::size_t(live_t) * gv) ==
                  read_u16_buf(rec_64_buf, std::size_t(live_t) * gv),
              std::string(g.name) + " mega dv64 vs dv32 output 0-ULP mismatch at T=" +
                  std::to_string(live_t));
      require(read_f32_buf(state_32_buf, init_state.size()) ==
                  read_f32_buf(state_64_buf, init_state.size()),
              std::string(g.name) + " mega dv64 vs dv32 state0 0-ULP mismatch at T=" +
                  std::to_string(live_t));
      require(read_u16_buf(hist_32_buf, init_hist_words.size()) ==
                  read_u16_buf(hist_64_buf, init_hist_words.size()),
              std::string(g.name) + " mega dv64 vs dv32 history 0-ULP mismatch at T=" +
                  std::to_string(live_t));

      reports.push_back({{"geom", g.name},
                         {"hk", hk},
                         {"hv", hv},
                         {"tokens", live_t},
                         {"zero_ulp_exact", true}});
    }
  }

  return reports;
}

Json test_wp33_adaptive_scheduler_and_flex_parity(
    const MetalContext &ctx, const std::filesystem::path &libs,
    bool gpu_pipeline_ready) {
  // 1. Deterministic 64-core & 80-core zero-straggler wave schedule verification.
  {
    ScopedEnv clear_slice("OMLX_M5_GDN_STAGE2_SLICE", nullptr);
    ScopedEnv clear_pers("OMLX_M5_GDN_STAGE2_PERSISTENT", nullptr);
    {
      ScopedEnv fake64("OMLX_M5_FAKE_GPU_CORES", "64");
      const auto s27_64 = select_gdn_stage2_schedule(48U, 80U);
      require(s27_64.use_dv16 && s27_64.slices_per_head == 8U &&
                  s27_64.total_tasks == 384U && s27_64.launch_tgs == 384U,
              "WP3.3 27B/64c must select dv16_flex K_dv=8 (384 tasks = 6 TGs/core)");
      const auto s35_64 = select_gdn_stage2_schedule(32U, 80U);
      require(s35_64.use_dv16 && s35_64.slices_per_head == 8U &&
                  s35_64.total_tasks == 256U && s35_64.launch_tgs == 256U,
              "WP3.3 35B/64c must select dv16_flex K_dv=8 (256 tasks = 1.00 wave @ 4 TGs/core)");
      const auto s35_64_q4 =
          select_gdn_stage2_schedule(32U, 80U, 128U, /*use_qwen4_hilo=*/true);
      require(s35_64_q4.use_dv16 && s35_64_q4.slices_per_head == 8U &&
                  s35_64_q4.total_tasks == 256U && s35_64_q4.launch_tgs == 256U,
              "P4 Qwen4 35B/64c must select exact dv=16 K_dv=8 (256 tasks)");
    }
    {
      ScopedEnv fake80("OMLX_M5_FAKE_GPU_CORES", "80");
      const auto s27_80 = select_gdn_stage2_schedule(48U, 64U);
      require(s27_80.use_dv16 && s27_80.slices_per_head == 8U &&
                  s27_80.total_tasks == 384U && s27_80.launch_tgs == 384U,
              "WP3.3 27B/80c must select dv16_flex K_dv=8 (384 tasks <= 400 slots = 1.00 wave)");
      const auto s35_80 = select_gdn_stage2_schedule(32U, 64U);
      require(s35_80.use_dv16 && s35_80.slices_per_head == 10U &&
                  s35_80.total_tasks == 320U && s35_80.launch_tgs == 320U,
              "WP3.3 35B/80c must select dv16_flex K_dv=10 (320 tasks = 1.00 wave @ 4 TGs/core)");
      const auto s35_80_q4 =
          select_gdn_stage2_schedule(32U, 64U, 128U, /*use_qwen4_hilo=*/true);
      require(s35_80_q4.use_dv16 && s35_80_q4.slices_per_head == 8U &&
                  s35_80_q4.total_tasks == 256U && s35_80_q4.launch_tgs == 256U,
              "P4 Qwen4 35B/80c must select exact dv=16 K_dv=8 (256 tasks)");
      const auto s35_40_q4 =
          select_gdn_stage2_schedule(32U, 40U, 128U, /*use_qwen4_hilo=*/true);
      require(s35_40_q4.use_dv16 && s35_40_q4.slices_per_head == 8U &&
                  s35_40_q4.total_tasks == 256U && s35_40_q4.launch_tgs == 256U,
              "Qwen4 35B/40c must select exact dv=16 K_dv=8 (256 tasks)");
      const auto s35_20_q4 =
          select_gdn_stage2_schedule(32U, 20U, 128U, /*use_qwen4_hilo=*/true);
      require(s35_20_q4.use_dv16 && s35_20_q4.slices_per_head == 8U &&
                  s35_20_q4.total_tasks == 256U && s35_20_q4.launch_tgs == 256U,
              "Qwen4 35B/20c must select exact dv=16 K_dv=8 (256 tasks)");
    }
    {
      ScopedEnv fake80("OMLX_M5_FAKE_GPU_CORES", "80");
      ScopedEnv pers("OMLX_M5_GDN_STAGE2_PERSISTENT", "1");
      const auto s27_p = select_gdn_stage2_schedule(48U, 80U);
      require(s27_p.use_dv16 && s27_p.total_tasks == 384U &&
                  s27_p.launch_tgs == 240U,
              "WP3.3 persistent mode 27B/80c must cap launch_tgs to 80*3=240");
    }
    {
      ScopedEnv ov16("OMLX_M5_GDN_STAGE2_SLICE", "16x10");
      const auto s = select_gdn_stage2_schedule(32U, 64U);
      require(s.use_dv16 && s.slices_per_head == 10U && s.total_tasks == 320U,
              "WP3.3 OMLX_M5_GDN_STAGE2_SLICE=16x10 override failed");
    }
    {
      ScopedEnv ov32("OMLX_M5_GDN_STAGE2_SLICE", "32x5");
      const auto s = select_gdn_stage2_schedule(48U, 64U);
      require(!s.use_dv16 && s.slices_per_head == 5U && s.total_tasks == 240U,
              "WP3.3 OMLX_M5_GDN_STAGE2_SLICE=32x5 override failed");
    }
    // Full 8-SKU official Apple M5 matrix ({8, 10, 16, 20, 32, 40, 64, 80} x {Hv=48, 32}):
    {
      ScopedEnv clear_fake("OMLX_M5_FAKE_GPU_CORES", nullptr);
      struct SkuCase {
        U32 cores;
        U32 hv;
        U32 expected_k_dv;
      };
      const std::array<SkuCase, 16> m5_matrix{{
          {8U, 48U, 8U},
          {8U, 32U, 8U},
          {10U, 48U, 10U},
          {10U, 32U, 10U},
          {16U, 48U, 8U},
          {16U, 32U, 8U},
          {20U, 48U, 10U},
          {20U, 32U, 10U},
          {32U, 48U, 8U},
          {32U, 32U, 8U},
          {40U, 48U, 10U},
          {40U, 32U, 10U},
          {64U, 48U, 8U},
          {64U, 32U, 8U},
          {80U, 48U, 8U},
          {80U, 32U, 10U},
      }};
      for (const auto &c : m5_matrix) {
        const auto s_direct = select_gdn_stage2_schedule(c.hv, c.cores);
        const std::string cores_s = std::to_string(c.cores);
        ScopedEnv fake_env("OMLX_M5_FAKE_GPU_CORES", cores_s.c_str());
        const auto s_env = select_gdn_stage2_schedule(c.hv, 80U);
        for (const auto &s :
             std::array<GdnStage2Schedule, 2>{{s_direct, s_env}}) {
          const U32 expected_tasks = c.hv * c.expected_k_dv;
          require(s.use_dv16 && !s.use_legacy_dv64 &&
                      s.slices_per_head == c.expected_k_dv &&
                      s.total_tasks == expected_tasks &&
                      s.launch_tgs == expected_tasks,
                  "WP-2 M5 GDN Stage 2 schedule mismatch for cores=" + cores_s +
                      " Hv=" + std::to_string(c.hv) + " got K_dv=" +
                      std::to_string(s.slices_per_head));
          if (c.cores == 80U && c.hv == 48U) {
            require(s.total_tasks == 384U && s.total_tasks <= c.cores * 5U,
                    "WP-2 80c/Hv=48 must stay single-wave 384 <= 400");
          } else {
            require((s.total_tasks % c.cores) == 0U,
                    "WP-2 M5 GDN Stage 2 must achieve zero tail stragglers for cores=" +
                        cores_s + " Hv=" + std::to_string(c.hv));
          }
        }
      }
      // Multi-wave non-divisible fallback: prefer K_dv=10 only when strictly fewer
      // wasted core-slots without adding extra waves, otherwise K_dv=8.
      const auto fb_prefer10 = select_gdn_stage2_schedule(25U, 28U);
      require(fb_prefer10.use_dv16 && fb_prefer10.slices_per_head == 10U &&
                  fb_prefer10.total_tasks == 250U,
              "WP-2 fallback (cores=28, Hv=25) must pick K_dv=10 (same 2 waves, waste 2 < 24)");
      const auto fb_keep8_waste = select_gdn_stage2_schedule(24U, 28U);
      require(fb_keep8_waste.use_dv16 && fb_keep8_waste.slices_per_head == 8U &&
                  fb_keep8_waste.total_tasks == 192U,
              "WP-2 fallback (cores=28, Hv=24) must keep K_dv=8 (waste 4 < 12)");
      const auto fb_keep8_wave = select_gdn_stage2_schedule(21U, 18U);
      require(fb_keep8_wave.use_dv16 && fb_keep8_wave.slices_per_head == 8U &&
                  fb_keep8_wave.total_tasks == 168U,
              "WP-2 fallback (cores=18, Hv=21) must keep K_dv=8 (K_dv=10 adds 3rd wave)");
    }
  }

  if (!gpu_pipeline_ready) {
    return {{"schedule_verified", true}, {"gpu_skipped", true}};
  }

  // 2. GPU 0-ULP bit-exact parity of dv16_flex (K_dv=8,10), dv32_flex (K_dv=4,5),
  //    and persistent strided queue vs Wave 3 dv32 across Hv=48 (27B) & Hv=32 (35B)!
  Json parity_rows = Json::array();
  constexpr U32 kd = 128U;
  constexpr U32 vd = 128U;
  constexpr U32 max_t = 512U;

  struct Geom {
    const char *name;
    U32 hk;
    U32 hv;
  };
  for (const auto &g :
       std::array<Geom, 2>{{{"27b_hv48", 16U, 48U}, {"35b_hv32", 16U, 32U}}}) {
    const U32 hk = g.hk;
    const U32 hv = g.hv;
    const U32 gv = hv * vd;
    const U32 conv_w = 2U * hk * kd + gv;

    std::vector<std::uint16_t> qkv_words(std::size_t(max_t) * conv_w);
    std::vector<std::uint16_t> conv_wt_words(std::size_t(conv_w) * 4U);
    std::vector<std::uint16_t> init_hist_words(3U * conv_w);
    std::vector<std::uint16_t> z_words(std::size_t(max_t) * gv);
    std::vector<std::uint16_t> norm_wt_words(vd);
    std::vector<std::uint16_t> a_words(std::size_t(max_t) * hv);
    std::vector<std::uint16_t> b_words(std::size_t(max_t) * hv);
    std::vector<std::uint16_t> a_log_words(hv);
    std::vector<std::uint16_t> dt_bias_words(hv);
    std::vector<float> init_state(std::size_t(gv) * kd);

    for (std::size_t i = 0; i < qkv_words.size(); ++i) {
      qkv_words[i] = float_to_bf16(
          float(int((i * 41ULL + 13ULL + hv) % 251ULL) - 125) / 64.0f);
    }
    for (std::size_t i = 0; i < conv_wt_words.size(); ++i) {
      conv_wt_words[i] =
          float_to_bf16(float(int((i * 19ULL + 7ULL) % 89ULL) - 44) / 64.0f);
    }
    for (std::size_t i = 0; i < init_hist_words.size(); ++i) {
      init_hist_words[i] =
          float_to_bf16(float(int((i * 23ULL + 3ULL) % 131ULL) - 65) / 64.0f);
    }
    for (std::size_t i = 0; i < z_words.size(); ++i) {
      z_words[i] =
          float_to_bf16(float(int((i * 31ULL + 17ULL) % 197ULL) - 98) / 64.0f);
    }
    for (U32 d = 0; d < vd; ++d) {
      norm_wt_words[d] = float_to_bf16(0.75f + 0.5f * float(d % 17U) / 16.0f);
    }
    for (std::size_t i = 0; i < a_words.size(); ++i) {
      a_words[i] =
          float_to_bf16(float(int((i * 13ULL + 7ULL) % 101ULL) - 55) / 16.0f);
      b_words[i] =
          float_to_bf16(float(int((i * 29ULL + 3ULL) % 97ULL) - 48) / 16.0f);
    }
    for (U32 h = 0; h < hv; ++h) {
      a_log_words[h] = float_to_bf16(-1.1f + 0.04f * float(h));
      dt_bias_words[h] = float_to_bf16(-0.4f + 0.025f * float(h));
    }
    for (std::size_t i = 0; i < init_state.size(); ++i) {
      init_state[i] =
          float(int((i * 43ULL + 11ULL) % 199ULL) - 99) / 256.0f;
    }

    auto qkv_buf = ctx.upload(std::as_bytes(std::span(qkv_words)));
    auto conv_wt_buf = ctx.upload(std::as_bytes(std::span(conv_wt_words)));
    auto hist_buf = ctx.make_buffer(init_hist_words.size() * 2ULL);
    auto z_buf = ctx.upload(std::as_bytes(std::span(z_words)));
    auto norm_wt_buf = ctx.upload(std::as_bytes(std::span(norm_wt_words)));
    auto a_buf = ctx.upload(std::as_bytes(std::span(a_words)));
    auto b_buf = ctx.upload(std::as_bytes(std::span(b_words)));
    auto a_log_buf = ctx.upload(std::as_bytes(std::span(a_log_words)));
    auto dt_bias_buf = ctx.upload(std::as_bytes(std::span(dt_bias_words)));
    auto state_ref_buf = ctx.make_buffer(init_state.size() * sizeof(float));
    auto state_test_buf = ctx.make_buffer(init_state.size() * sizeof(float));
    auto out_ref_buf = ctx.make_buffer(std::size_t(max_t) * gv * 2ULL);
    auto out_test_buf = ctx.make_buffer(std::size_t(max_t) * gv * 2ULL);
    const auto ws_layout = gdn_chunk_nax_workspace_layout(max_t, hk, hv);
    auto ws_buf = ctx.make_private_buffer(ws_layout.total_bytes);

    for (U32 live_t : {73U, 193U, 512U}) {
      const U32 mp = ((live_t + 7U) / 8U) * 8U;
      const auto p8 = words({hk, hv, kd, vd, conv_w, 4U, live_t, word(1.0e-6f)});
      const auto p9 =
          words({hk, hv, kd, vd, conv_w, 4U, live_t, word(1.0e-6f), mp});

      auto run_mode = [&](const char *slice_env, const char *pers_env,
                          U32 fake_cores, MetalBuffer &st_buf,
                          MetalBuffer &out_buf) {
        ScopedEnv e_slice("OMLX_M5_GDN_STAGE2_SLICE", slice_env);
        ScopedEnv e_pers("OMLX_M5_GDN_STAGE2_PERSISTENT", pers_env);
        const std::string cores_s = std::to_string(fake_cores);
        ScopedEnv e_cores("OMLX_M5_FAKE_GPU_CORES", cores_s.c_str());
        st_buf.write(std::as_bytes(std::span(init_state)));
        hist_buf.write(std::as_bytes(std::span(init_hist_words)));
        std::vector<std::uint16_t> sentinel(std::size_t(live_t) * gv, 0x5A5AU);
        out_buf.write(std::as_bytes(std::span(sentinel)));
        Encoder e(ctx, libs, live_t,
                  std::string("test.wp33.") + g.name + "." +
                      (slice_env ? slice_env : "auto") + ".c" + cores_s + ".T" +
                      std::to_string(live_t));
        const bool ok = try_emit_gdn_mega_prefill(
            e, live_t, gv, hk, hv, kd, vd, conv_w,
            {&qkv_buf, 0, qkv_buf.size()},
            {&conv_wt_buf, 0, conv_wt_buf.size()},
            {&hist_buf, 0, hist_buf.size()},
            {&a_buf, 0, a_buf.size()},
            {&b_buf, 0, b_buf.size()},
            {&a_log_buf, 0, a_log_buf.size()},
            {&dt_bias_buf, 0, dt_bias_buf.size()},
            {&st_buf, 0, st_buf.size()},
            {&z_buf, 0, z_buf.size()},
            {&norm_wt_buf, 0, norm_wt_buf.size()},
            {&out_buf, 0, out_buf.size()}, false, {&ws_buf, 0, ws_buf.size()},
            true, p8, p9, false, fake_cores);
        require(ok, "WP3.3 try_emit_gdn_mega_prefill failed");
        auto prof = e.finish(false);
        const std::array calls{MetalCommandInvocation{
            .plan = &prof.plan,
            .bindings = prof.bindings,
            .parameters = &prof.parameters}};
        (void)ctx.execute_batch(calls);
      };

      // Reference for dv16_flex schedules: dv16x8 direct; reference for dv32_flex: dv32x4 direct.
      run_mode("16x8", "0", 80U, state_ref_buf, out_ref_buf);
      const auto ref16_out = read_u16_buf(out_ref_buf, std::size_t(live_t) * gv);
      const auto ref16_st = read_f32_buf(state_ref_buf, init_state.size());

      run_mode("32x4", "0", 80U, state_ref_buf, out_ref_buf);
      const auto ref32_out = read_u16_buf(out_ref_buf, std::size_t(live_t) * gv);
      const auto ref32_st = read_f32_buf(state_ref_buf, init_state.size());

      struct Variant {
        const char *label;
        const char *slice;
        const char *pers;
        U32 cores;
        bool is_dv32;
      };
      const std::array<Variant, 8> variants{{
          {"auto_20c", nullptr, "0", 20U, false},
          {"auto_40c", nullptr, "0", 40U, false},
          {"auto_64c", nullptr, "0", 64U, false},
          {"auto_80c", nullptr, "0", 80U, false},
          {"dv16x8", "16x8", "0", 64U, false},
          {"dv16x10_direct", "16x10", "0", 80U, false},
          {"dv16x10_persistent", "16x10", "1", 80U, false},
          {"dv32x5", "32x5", "0", 80U, true},
      }};
      for (const auto &v : variants) {
        run_mode(v.slice, v.pers, v.cores, state_test_buf, out_test_buf);
        const auto got_out =
            read_u16_buf(out_test_buf, std::size_t(live_t) * gv);
        const auto got_st = read_f32_buf(state_test_buf, init_state.size());
        const auto &exp_out = v.is_dv32 ? ref32_out : ref16_out;
        const auto &exp_st = v.is_dv32 ? ref32_st : ref16_st;
        require(got_out == exp_out,
                std::string("WP3.3 0-ULP output mismatch: ") + g.name + " " +
                    v.label + " T=" + std::to_string(live_t));
        require(got_st == exp_st,
                std::string("WP3.3 0-ULP state mismatch: ") + g.name + " " +
                    v.label + " T=" + std::to_string(live_t));
      }

      parity_rows.push_back({{"geom", g.name},
                             {"tokens", live_t},
                             {"variants_0ulp_exact", variants.size()}});
    }
  }
  return {{"schedule_verified", true}, {"parity", parity_rows}};
}

Json run_qwen_fixture_integration(const MetalContext &ctx,
                                  const std::filesystem::path &root,
                                  const std::filesystem::path &libs,
                                  bool gpu_pipeline_ready,
                                  std::string_view label) {
  const auto cfg = load_qwen_model_config(root / "source/config.json");
  const auto artifact = ArtifactModel::open(root / "model.omlxm5", true);
  const auto weights =
      materialize_model(artifact, plan_model_materialization(artifact, ctx), ctx);
  const auto layers = build_qwen_layer_catalog(artifact, cfg, 1024, 64);
  const std::array<U32, 2> taps{0, 1};

  auto make_toks = [&](U32 n, U32 seed) {
    std::vector<U32> out(n);
    for (U32 i = 0; i < n; ++i) {
      out[i] = (73U * (i + seed) + 17U) % U32(cfg.vocab_size);
    }
    return out;
  };

  ScopedEnv env_disable("OMLX_M5_DISABLE_GDN_CHUNK_NAX", "1");
  QwenForward seq_fwd(ctx, weights, layers, cfg, 1024, libs, taps, false, true, std::nullopt, false, false, std::nullopt,
                      LinearNumericPolicy::RowExactPortableV1,
                      SamplingContract::PositionCoupledV1,
                      omlx::m5::AttentionNumericPolicy::RowExactV1);

  require(seq_fwd.inspect_profile(64).gdn_numeric_contract_id ==
                  "gdn.sequential.simd32.f32_state.conv_bf16.v1" &&
              seq_fwd.inspect_profile(1024).gdn_numeric_contract_id ==
                  "gdn.sequential.simd32.f32_state.conv_bf16.v1",
          std::string(label) + ": disabled GDN chunk NAX left sequential contract");

  if (!gpu_pipeline_ready) {
    return {{"fixture", label},
            {"qwen_chunk_nax_executed", false},
            {"sequential_fallback_verified", true}};
  }

  ScopedEnv env_enable("OMLX_M5_DISABLE_GDN_CHUNK_NAX", "0");
  ScopedEnv env_force("OMLX_M5_FORCE_GDN_CHUNK_NAX", "1");
  QwenForward chunk_fwd(ctx, weights, layers, cfg, 1024, libs, taps, false,
                        true, std::nullopt, false, false, std::nullopt,
                        LinearNumericPolicy::RowExactPortableV1,
                        SamplingContract::PositionCoupledV1,
                        omlx::m5::AttentionNumericPolicy::RowExactV1);
  QwenForward chunk_teacher(ctx, weights, layers, cfg, 1024, libs, taps, false,
                            true, std::nullopt, false, false,
                            std::nullopt,
                            LinearNumericPolicy::RowExactPortableV1,
                            SamplingContract::PositionCoupledV1,
                            omlx::m5::AttentionNumericPolicy::RowExactV1);

  // 1. T < 64 and verify MUST stay 0-ULP sequential!
  for (U32 cap : {1U, 8U, 32U}) {
    require(chunk_fwd.inspect_profile(cap).gdn_numeric_contract_id ==
                "gdn.sequential.simd32.f32_state.conv_bf16.v1",
            std::string(label) + ": T < 64 profile switched GDN contract");
  }
  require(chunk_fwd.inspect_profile(8, true).gdn_numeric_contract_id ==
              "gdn.sequential.simd32.f32_state.conv_bf16.v1",
          std::string(label) + ": verify profile switched GDN contract");
  const std::string expected_mega_contract =
      gdn_state_fp16_enabled() ? "gdn.chunk64_bf16_nax.f16_state.mega_v1"
                               : "gdn.chunk64_bf16_nax.f32_state.mega_v1";
  for (U32 cap : {64U, 128U, 512U, 1024U}) {
    require(chunk_fwd.inspect_profile(cap).gdn_numeric_contract_id ==
                expected_mega_contract,
            std::string(label) + ": T >= 64 profile did not install mega_v1 contract");
  }

  const GpuSamplingOptions coupled_opts{
      .contract = SamplingContract::PositionCoupledV1};

  for (U32 short_t : {1U, 8U, 16U, 24U, 32U}) {
    seq_fwd.reset();
    chunk_fwd.reset();
    const auto toks = make_toks(short_t, short_t * 11U);
    const auto rs = seq_fwd.run(toks, coupled_opts, true);
    const auto rc = chunk_fwd.run(toks, coupled_opts, true);
    require(rs.logits == rc.logits && rs.hidden == rc.hidden &&
                seq_fwd.inspect_recurrent_state() ==
                    chunk_fwd.inspect_recurrent_state(),
            std::string(label) + ": capacity < 64 0-ULP broken at T=" +
                std::to_string(short_t));
  }

  // 2. Prefill parity across T = {63, 64, 73, 100, 128, 512, 1024} + direct == ICB!
  double max_logit_abs = 0.0;
  for (U32 prefill_t : {63U, 64U, 73U, 100U, 128U, 512U, 1024U}) {
    const auto toks = make_toks(prefill_t, prefill_t * 3U);
    seq_fwd.reset();
    chunk_fwd.reset();
    const auto rs = seq_fwd.run(toks, coupled_opts, true, true);
    const auto rc_icb = chunk_fwd.run(toks, coupled_opts, true, true);
    chunk_fwd.reset();
    const auto rc_dir = chunk_fwd.run(toks, coupled_opts, true, false);
    require(rc_icb.logits == rc_dir.logits && rc_icb.hidden == rc_dir.hidden,
            std::string(label) + ": ICB vs direct mismatch at T=" +
                std::to_string(prefill_t));
    const auto logit_err = compare_f32(
        rc_icb.logits, rs.logits,
        std::string(label) + "_logits_T" + std::to_string(prefill_t));
    const auto hid_err = compare_f32(
        rc_icb.hidden, rs.hidden,
        std::string(label) + "_hidden_T" + std::to_string(prefill_t));
    max_logit_abs = std::max(max_logit_abs, logit_err.max_abs);
    require(logit_err.max_abs <= 0.12 && logit_err.rel_l2 <= 0.015 &&
                hid_err.max_abs <= 0.12 && hid_err.rel_l2 <= 0.015,
            std::string(label) + ": prefill accuracy out of tolerance at T=" +
                std::to_string(prefill_t));
  }

  // 3. Coupled AR == DFlash2 verify/commit 0-ULP post-prefill parity after T=100 chunked prefill!
  const auto prompt100 = make_toks(100U, 900U);
  const auto draft8 = make_toks(8U, 999U);
  chunk_fwd.reset();
  chunk_teacher.reset();
  (void)chunk_fwd.run(prompt100, coupled_opts);
  (void)chunk_teacher.run(prompt100, coupled_opts);
  require(chunk_fwd.inspect_recurrent_state() ==
              chunk_teacher.inspect_recurrent_state(),
          std::string(label) + ": coupled prefill recurrent state diverged");
  const auto ver = chunk_fwd.verify(draft8, coupled_opts, true);
  (void)chunk_fwd.commit_prefix(5U);
  for (U32 r = 0; r < 5U; ++r) {
    const auto step = chunk_teacher.run(
        std::span<const U32>(draft8).subspan(r, 1U), coupled_opts, true);
    require(std::equal(step.logits.begin(), step.logits.end(),
                       ver.logits.begin() + std::size_t(r) * cfg.vocab_size),
            std::string(label) + ": post-chunk-prefill verify/AR 0-ULP logits mismatch");
  }
  require(chunk_fwd.inspect_recurrent_state() ==
              chunk_teacher.inspect_recurrent_state(),
          std::string(label) + ": post-chunk-prefill commit/AR 0-ULP state mismatch");

  // 4. Secondary 16-row slot delegated prefill (T=24 -> tb8, T=54 -> tb8, T=73 & T=100 -> chunk64_mega)
  //    MUST match standalone 1024-row solo 0-ULP bit-for-bit!
  QwenForward primary_slot(
      ctx, weights, layers, cfg, 1024, libs, taps, false, true,
      std::nullopt, false, true, std::nullopt,
      LinearNumericPolicy::RowExactPortableV1,
      SamplingContract::PositionCoupledV1,
      omlx::m5::AttentionNumericPolicy::RowExactV1, false, "bf16", nullptr);
  QwenForward secondary_slot(ctx, weights, layers, cfg, 1024, libs, taps, false,
                             true, std::nullopt, false, true,
                             std::nullopt,
                             LinearNumericPolicy::RowExactPortableV1,
                             SamplingContract::PositionCoupledV1,
                             omlx::m5::AttentionNumericPolicy::RowExactV1,
                             false, "bf16", &primary_slot);
  require(secondary_slot.memory_plan().workspace_rows == 16U,
          "secondary_slot workspace_rows expected 16");
  for (U32 deleg_t : {24U, 54U, 73U, 100U}) {
    const auto p_toks = make_toks(deleg_t, 1200U + deleg_t);
    secondary_slot.reset();
    chunk_teacher.reset();
    const auto r_sec = secondary_slot.run(p_toks, coupled_opts);
    const auto r_solo = chunk_teacher.run(p_toks, coupled_opts);
    require(r_sec.token == r_solo.token &&
                secondary_slot.read_last_logits_bf16() ==
                    chunk_teacher.read_last_logits_bf16() &&
                secondary_slot.inspect_recurrent_state() ==
                    chunk_teacher.inspect_recurrent_state(),
            std::string(label) +
                ": secondary 16-row delegated prefill 0-ULP mismatch vs solo at T=" +
                std::to_string(deleg_t));
  }

  return {{"fixture", label},
          {"qwen_chunk_nax_executed", true},
          {"max_logit_abs_vs_seq", max_logit_abs},
          {"dispatch_count_t1024", chunk_fwd.inspect_profile(1024).dispatch_count},
          {"seq_dispatch_count_t1024", seq_fwd.inspect_profile(1024).dispatch_count},
          {"short_t_0ulp_verified", true},
          {"coupled_verify_0ulp_verified", true},
          {"secondary_delegated_0ulp_verified", true}};
}

Json test_qwen_forward_integration(const MetalContext &ctx,
                                   const std::filesystem::path &fixtures,
                                   const std::filesystem::path &libs,
                                   bool gpu_pipeline_ready) {
  Json reports = Json::array();
  reports.push_back(run_qwen_fixture_integration(
      ctx, fixtures / "affine", libs, gpu_pipeline_ready, "affine"));
  reports.push_back(run_qwen_fixture_integration(
      ctx, fixtures / "mxfp4", libs, gpu_pipeline_ready, "mxfp4"));
  return reports;
}

std::vector<std::int8_t> read_i8_buf(const MetalBuffer &buf,
                                     std::size_t count) {
  const auto raw = buf.read(0, count);
  std::vector<std::int8_t> out(count);
  std::memcpy(out.data(), raw.data(), raw.size());
  return out;
}

Json test_qwen4_gdn_mega_and_t1(const MetalContext &ctx,
                                const std::filesystem::path &libs,
                                bool gpu_pipeline_ready) {
  const bool icb_ok = ctx.capabilities().profile.compute_icb_eligible;
  const char *sv_env = std::getenv("MTL_SHADER_VALIDATION");
  const bool shader_val = sv_env != nullptr && std::string_view(sv_env) != "0" &&
                          !std::string_view(sv_env).empty();
  const U64 sram_scale = shader_val ? 2ULL : 1ULL;
  const U64 sram_pad = shader_val ? 256ULL : 0ULL;

  // 1. Pipeline & static TG SRAM checks for Qwen4 T=1 mega-kernel, verify conv,
  //    and C=64 chunked NAX kernels.
  for (const char *fn : {"omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate",
                         "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_silu",
                         "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_f16",
                         "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_silu_f16"}) {
    const auto info = ctx.warmup_pipeline(
        {.key = std::string("test.q4.") + fn,
         .library_key = "test.gdn_layer",
         .function_name = fn,
         .variant = "test",
         .support_indirect_command_buffers = icb_ok});
    require(info.max_threads_per_threadgroup >= 512ULL,
            std::string(fn) + " max_threads_per_threadgroup < 512");
    require(info.static_threadgroup_memory_bytes <= 4096ULL * sram_scale,
            std::string(fn) + " static TG SRAM unexpectedly high");
  }
  for (const char *fn : {"omlx_m5_qwen4_gdn_t1_recurrent_norm_gate",
                         "omlx_m5_qwen4_gdn_t1_recurrent_norm_gate_silu",
                         "omlx_m5_qwen4_gdn_conv_silu_vec4_t1",
                         "omlx_m5_qwen4_gdn_conv_silu_vec4_t8_verify_save",
                         "omlx_m5_qwen4_gdn_norm_gate_f16"}) {
    const auto info = ctx.warmup_pipeline(
        {.key = std::string("test.q4.") + fn,
         .library_key = "test.gdn_layer",
         .function_name = fn,
         .variant = "test",
         .support_indirect_command_buffers = icb_ok});
    require(info.max_threads_per_threadgroup >= 256ULL,
            std::string(fn) + " max_threads_per_threadgroup < 256");
  }

  // Exact Qwen3.8-Flash-Next geometry for T=1 decode & verify conv parity:
  // Hk = 16, Hv = 48, Dk = 128, Dv = 128, conv = 10240, gv = 6144.
  constexpr U32 q4_hk = 16U;
  constexpr U32 q4_hv = 48U;
  constexpr U32 kd = 128U;
  constexpr U32 vd = 128U;
  constexpr U32 q4_gv = q4_hv * vd;
  constexpr U32 q4_conv = 2U * q4_hk * kd + q4_gv;
  constexpr U32 ver_max_t = 8U;

  std::vector<std::uint16_t> q4_qkv(std::size_t(ver_max_t) * q4_conv);
  std::vector<std::uint16_t> q4_cw(std::size_t(q4_conv) * 4U);
  std::vector<std::uint16_t> q4_hist(3U * q4_conv);
  std::vector<std::uint16_t> q4_z(std::size_t(ver_max_t) * q4_gv);
  std::vector<std::uint16_t> q4_nw(vd);
  std::vector<std::uint16_t> q4_a(std::size_t(ver_max_t) * q4_hv);
  std::vector<std::uint16_t> q4_b(std::size_t(ver_max_t) * q4_hv);
  std::vector<std::uint16_t> q4_alog(q4_hv);
  std::vector<std::uint16_t> q4_dt(q4_hv);
  std::vector<float> q4_state(std::size_t(q4_gv) * kd);

  for (std::size_t i = 0; i < q4_qkv.size(); ++i) {
    q4_qkv[i] = float_to_bf16(
        float(int((i * 37ULL + 19ULL) % 251ULL) - 125) / 64.0f);
  }
  for (std::size_t i = 0; i < q4_cw.size(); ++i) {
    q4_cw[i] =
        float_to_bf16(float(int((i * 17ULL + 5ULL) % 89ULL) - 44) / 64.0f);
  }
  for (std::size_t i = 0; i < q4_hist.size(); ++i) {
    q4_hist[i] =
        float_to_bf16(float(int((i * 23ULL + 11ULL) % 131ULL) - 65) / 64.0f);
  }
  for (std::size_t i = 0; i < q4_z.size(); ++i) {
    q4_z[i] =
        float_to_bf16(float(int((i * 31ULL + 13ULL) % 197ULL) - 98) / 64.0f);
  }
  for (U32 d = 0; d < vd; ++d) {
    q4_nw[d] = float_to_bf16(0.75f + 0.5f * float(d % 17U) / 16.0f);
  }
  for (std::size_t i = 0; i < q4_a.size(); ++i) {
    q4_a[i] =
        float_to_bf16(float(int((i * 13ULL + 7ULL) % 101ULL) - 55) / 16.0f);
    q4_b[i] =
        float_to_bf16(float(int((i * 29ULL + 3ULL) % 97ULL) - 48) / 16.0f);
  }
  for (U32 h = 0; h < q4_hv; ++h) {
    q4_alog[h] = float_to_bf16(-1.2f + 0.04f * float(h));
    q4_dt[h] = float_to_bf16(-0.5f + 0.02f * float(h));
  }
  for (std::size_t i = 0; i < q4_state.size(); ++i) {
    q4_state[i] = float(int((i * 43ULL + 11ULL) % 199ULL) - 99) / 256.0f;
  }

  auto qkv_b = ctx.upload(std::as_bytes(std::span(q4_qkv)));
  auto cw_b = ctx.upload(std::as_bytes(std::span(q4_cw)));
  auto hist_ref_b = ctx.make_buffer(q4_hist.size() * 2ULL);
  auto hist_opt_b = ctx.make_buffer(q4_hist.size() * 2ULL);
  auto conv_ref_b = ctx.make_buffer(q4_qkv.size() * 2ULL);
  auto conv_opt_b = ctx.make_buffer(q4_qkv.size() * 2ULL);
  auto rqkv_opt_b = ctx.make_buffer(q4_qkv.size() * 2ULL);
  auto z_b = ctx.upload(std::as_bytes(std::span(q4_z)));
  auto nw_b = ctx.upload(std::as_bytes(std::span(q4_nw)));
  auto a_b = ctx.upload(std::as_bytes(std::span(q4_a)));
  auto b_b = ctx.upload(std::as_bytes(std::span(q4_b)));
  auto alog_b = ctx.upload(std::as_bytes(std::span(q4_alog)));
  auto dt_b = ctx.upload(std::as_bytes(std::span(q4_dt)));
  auto st_ref_b = ctx.make_buffer(q4_state.size() * sizeof(float));
  auto st_opt_b = ctx.make_buffer(q4_state.size() * sizeof(float));
  auto rec_ref_b = ctx.make_buffer(std::size_t(q4_gv) * 2ULL);
  auto out_ref_b = ctx.make_buffer(std::size_t(q4_gv) * 2ULL);
  auto out_opt_b = ctx.make_buffer(std::size_t(q4_gv) * 2ULL);

  // 2. Qwen4 T=1 Fused Mega-Kernel (48 TGs x 512 threads) 0-ULP vs 3-dispatch ref!
  for (bool sig : {true, false}) {
    const auto p8 =
        words({q4_hk, q4_hv, kd, vd, q4_conv, 4U, 1U, word(1.0e-6f)});
    hist_ref_b.write(std::as_bytes(std::span(q4_hist)));
    st_ref_b.write(std::as_bytes(std::span(q4_state)));
    {
      Encoder e(ctx, libs, 1U,
                std::string("test.q4.t1.ref.") + (sig ? "sig" : "silu"));
      auto &d_conv = e.emit("gdn_layer", "omlx_m5_qwen4_gdn_conv_silu",
                            {.width = q4_conv}, {.width = 128U},
                            {{&qkv_b, 0, qkv_b.size()},
                             {&cw_b, 0, cw_b.size()},
                             {&hist_ref_b, 0, hist_ref_b.size()},
                             {&conv_ref_b, 0, conv_ref_b.size()}});
      e.dynamic(d_conv, 4, p8);
      auto &d_rec = e.emit("gdn_layer", "omlx_m5_qwen4_gdn_recurrent",
                           {.width = 32U, .height = q4_gv}, {.width = 32U},
                           {{&conv_ref_b, 0, conv_ref_b.size()},
                            {&a_b, 0, a_b.size()},
                            {&b_b, 0, b_b.size()},
                            {&alog_b, 0, alog_b.size()},
                            {&dt_b, 0, dt_b.size()},
                            {&st_ref_b, 0, st_ref_b.size()},
                            {&rec_ref_b, 0, rec_ref_b.size()}});
      e.dynamic(d_rec, 7, p8);
      auto &d_ng = e.emit("gdn_layer",
                          sig ? "omlx_m5_qwen4_gdn_norm_gate"
                              : "omlx_m5_gdn_norm_gate",
                          {.width = 32U, .height = q4_hv}, {.width = 32U},
                          {{&rec_ref_b, 0, rec_ref_b.size()},
                           {&z_b, 0, z_b.size()},
                           {&nw_b, 0, nw_b.size()},
                           {&out_ref_b, 0, out_ref_b.size()}});
      e.dynamic(d_ng, 4, p8);
      auto prof = e.finish(false);
      const std::array calls{MetalCommandInvocation{
          .plan = &prof.plan,
          .bindings = prof.bindings,
          .parameters = &prof.parameters}};
      (void)ctx.execute_batch(calls);
    }
    const auto ref_out = read_u16_buf(out_ref_b, q4_gv);
    const auto ref_st = read_f32_buf(st_ref_b, q4_state.size());
    const auto ref_hist = read_u16_buf(hist_ref_b, q4_hist.size());

    for (bool use_icb : {false, true}) {
      hist_opt_b.write(std::as_bytes(std::span(q4_hist)));
      st_opt_b.write(std::as_bytes(std::span(q4_state)));
      std::vector<std::uint16_t> sentinel(q4_gv, 0x5A5AU);
      out_opt_b.write(std::as_bytes(std::span(sentinel)));
      Encoder e(ctx, libs, 1U,
                std::string("test.q4.t1.mega.") + (sig ? "sig." : "silu.") +
                    (use_icb ? "icb" : "dir"));
      auto &d_fused = e.emit(
          "gdn_layer",
          sig ? "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate"
              : "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_silu",
          {.width = 512U, .height = q4_hv}, {.width = 512U},
          {{&qkv_b, 0, qkv_b.size()},
           {&cw_b, 0, cw_b.size()},
           {&hist_opt_b, 0, hist_opt_b.size()},
           {&a_b, 0, a_b.size()},
           {&b_b, 0, b_b.size()},
           {&alog_b, 0, alog_b.size()},
           {&dt_b, 0, dt_b.size()},
           {&st_opt_b, 0, st_opt_b.size()},
           {&z_b, 0, z_b.size()},
           {&nw_b, 0, nw_b.size()},
           {&out_opt_b, 0, out_opt_b.size()}});
      e.dynamic(d_fused, 11, p8, 6U);
      auto &d_ch = e.emit("gdn_layer", "omlx_m5_gdn_commit_history_vec4_t1",
                          {.width = q4_conv / 4U}, {.width = 256U},
                          {{&hist_opt_b, 0, hist_opt_b.size()},
                           {&qkv_b, 0, qkv_b.size()}});
      e.dynamic(d_ch, 2, p8, 6U);
      auto prof = e.finish(use_icb);
      if (use_icb && prof.icb.has_value()) {
        (void)ctx.replay_icb(*prof.icb);
      } else {
        const std::array calls{MetalCommandInvocation{
            .plan = &prof.plan,
            .bindings = prof.bindings,
            .parameters = &prof.parameters}};
        (void)ctx.execute_batch(calls);
      }
      require(read_u16_buf(out_opt_b, q4_gv) == ref_out,
              "Qwen4 T=1 fused mega-kernel output 0-ULP mismatch");
      require(read_f32_buf(st_opt_b, q4_state.size()) == ref_st,
              "Qwen4 T=1 fused mega-kernel state 0-ULP mismatch");
      require(read_u16_buf(hist_opt_b, q4_hist.size()) == ref_hist,
              "Qwen4 T=1 fused mega-kernel history 0-ULP mismatch");
    }

    // Also verify standalone `qwen4_gdn_conv_silu_vec4_t1` + `qwen4_gdn_t1_recurrent_norm_gate`.
    hist_opt_b.write(std::as_bytes(std::span(q4_hist)));
    st_opt_b.write(std::as_bytes(std::span(q4_state)));
    {
      Encoder e(ctx, libs, 1U,
                std::string("test.q4.t1.rec_ng.") + (sig ? "sig" : "silu"));
      auto &d_c1 = e.emit("gdn_layer", "omlx_m5_qwen4_gdn_conv_silu_vec4_t1",
                          {.width = q4_conv / 4U}, {.width = 64U},
                          {{&qkv_b, 0, qkv_b.size()},
                           {&cw_b, 0, cw_b.size()},
                           {&hist_opt_b, 0, hist_opt_b.size()},
                           {&conv_opt_b, 0, conv_opt_b.size()}});
      e.dynamic(d_c1, 4, p8);
      auto &d_rng = e.emit(
          "gdn_layer",
          sig ? "omlx_m5_qwen4_gdn_t1_recurrent_norm_gate"
              : "omlx_m5_qwen4_gdn_t1_recurrent_norm_gate_silu",
          {.width = 256U, .height = q4_hv}, {.width = 256U},
          {{&conv_opt_b, 0, conv_opt_b.size()},
           {&a_b, 0, a_b.size()},
           {&b_b, 0, b_b.size()},
           {&alog_b, 0, alog_b.size()},
           {&dt_b, 0, dt_b.size()},
           {&st_opt_b, 0, st_opt_b.size()},
           {&z_b, 0, z_b.size()},
           {&nw_b, 0, nw_b.size()},
           {&out_opt_b, 0, out_opt_b.size()}});
      e.dynamic(d_rng, 9, p8);
      auto prof = e.finish(false);
      const std::array calls{MetalCommandInvocation{
          .plan = &prof.plan,
          .bindings = prof.bindings,
          .parameters = &prof.parameters}};
      (void)ctx.execute_batch(calls);
    }
    require(read_u16_buf(out_opt_b, q4_gv) == ref_out &&
                read_f32_buf(st_opt_b, q4_state.size()) == ref_st &&
                read_u16_buf(hist_opt_b, q4_hist.size()) == ref_hist,
            "Qwen4 T=1 conv_vec4_t1 + recurrent_norm_gate 0-ULP mismatch");

    // Round-2 1-dispatch split-head + in-place-history mega-kernels (s1, s4, s8):
    // 0-ULP exact on output, state, AND in-place history (direct & ICB) + done_buf==0!
    auto done_b = ctx.make_buffer(256ULL);
    done_b.zero();
    auto rec_scr_b = ctx.make_buffer(std::size_t(q4_gv) * 2ULL);
    struct InplaceVariant {
      U32 slices;
      U32 threads;
      const char *fn_sig;
      const char *fn_silu;
      U64 max_sram;
    };
    const std::array<InplaceVariant, 3> variants{{
        {1U, 512U, "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s1",
         "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_silu_s1", 4096ULL},
        {4U, 128U, "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s4",
         "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_silu_s4", 2048ULL},
        {8U, 128U, "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s8",
         "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_silu_s8", 2048ULL},
    }};
    for (const auto &v : variants) {
      const char *fn = sig ? v.fn_sig : v.fn_silu;
      const auto info = ctx.warmup_pipeline(
          {.key = std::string("test.q4.r2.") + fn,
           .library_key = "test.gdn_layer",
           .function_name = fn,
           .variant = "test",
           .support_indirect_command_buffers = icb_ok});
      require(info.static_threadgroup_memory_bytes <= v.max_sram * sram_scale,
              std::string(fn) + " static TG SRAM exceeded cap");
      for (bool use_icb : {false, true}) {
        hist_opt_b.write(std::as_bytes(std::span(q4_hist)));
        st_opt_b.write(std::as_bytes(std::span(q4_state)));
        done_b.zero();
        std::vector<std::uint16_t> sentinel(q4_gv, 0x5A5AU);
        out_opt_b.write(std::as_bytes(std::span(sentinel)));
        Encoder e(ctx, libs, 1U,
                  std::string("test.q4.t1.r2.") + fn +
                      (use_icb ? ".icb" : ".dir"));
        auto &d_fused = e.emit(
            "gdn_layer", fn,
            {.width = U64(v.slices) * U64(v.threads), .height = q4_hv},
            {.width = v.threads},
            {{&qkv_b, 0, qkv_b.size()},
             {&cw_b, 0, cw_b.size()},
             {&hist_opt_b, 0, hist_opt_b.size()},
             {&a_b, 0, a_b.size()},
             {&b_b, 0, b_b.size()},
             {&alog_b, 0, alog_b.size()},
             {&dt_b, 0, dt_b.size()},
             {&st_opt_b, 0, st_opt_b.size()},
             {&z_b, 0, z_b.size()},
             {&nw_b, 0, nw_b.size()},
             {&out_opt_b, 0, out_opt_b.size()},
             {&rec_scr_b, 0, rec_scr_b.size()},
             {&done_b, 0, done_b.size()}});
        e.dynamic(d_fused, 13, p8, 6U);
        auto prof = e.finish(use_icb);
        require(prof.plan.dispatch_count() == 1U,
                std::string(fn) + " must be 1 dispatch");
        if (use_icb && prof.icb.has_value()) {
          (void)ctx.replay_icb(*prof.icb);
        } else {
          const std::array calls{MetalCommandInvocation{
              .plan = &prof.plan,
              .bindings = prof.bindings,
              .parameters = &prof.parameters}};
          (void)ctx.execute_batch(calls);
        }
        require(read_u16_buf(out_opt_b, q4_gv) == ref_out,
                std::string(fn) + " output 0-ULP mismatch");
        require(read_f32_buf(st_opt_b, q4_state.size()) == ref_st,
                std::string(fn) + " state 0-ULP mismatch");
        require(read_u16_buf(hist_opt_b, q4_hist.size()) == ref_hist,
                std::string(fn) + " in-place history 0-ULP mismatch");
        const auto done_bytes_raw = done_b.read(0, 256ULL);
        for (const std::byte bval : done_bytes_raw) {
          require(bval == std::byte{0},
                  std::string(fn) + " left non-zero atomic counter in done_buf");
        }
      }
    }
  }

  // Round-2 100-iteration multi-step ICB stress test for s4 & s8 (verifies
  // 0-ULP bit-exact sequential state + history evolution & self-resetting atomics).
  {
    const auto p8 =
        words({q4_hk, q4_hv, kd, vd, q4_conv, 4U, 1U, word(1.0e-6f)});
    auto done_b = ctx.make_buffer(256ULL);
    auto rec_scr_b = ctx.make_buffer(std::size_t(q4_gv) * 2ULL);
    hist_ref_b.write(std::as_bytes(std::span(q4_hist)));
    st_ref_b.write(std::as_bytes(std::span(q4_state)));
    {
      Encoder e_ref(ctx, libs, 1U, "test.q4.t1.r2.stress100.ref");
      auto &d_conv = e_ref.emit("gdn_layer", "omlx_m5_qwen4_gdn_conv_silu",
                                {.width = q4_conv}, {.width = 128U},
                                {{&qkv_b, 0, qkv_b.size()},
                                 {&cw_b, 0, cw_b.size()},
                                 {&hist_ref_b, 0, hist_ref_b.size()},
                                 {&conv_ref_b, 0, conv_ref_b.size()}});
      e_ref.dynamic(d_conv, 4, p8);
      auto &d_rec = e_ref.emit("gdn_layer", "omlx_m5_qwen4_gdn_recurrent",
                               {.width = 32U, .height = q4_gv}, {.width = 32U},
                               {{&conv_ref_b, 0, conv_ref_b.size()},
                                {&a_b, 0, a_b.size()},
                                {&b_b, 0, b_b.size()},
                                {&alog_b, 0, alog_b.size()},
                                {&dt_b, 0, dt_b.size()},
                                {&st_ref_b, 0, st_ref_b.size()},
                                {&rec_ref_b, 0, rec_ref_b.size()}});
      e_ref.dynamic(d_rec, 7, p8);
      auto &d_ng = e_ref.emit("gdn_layer", "omlx_m5_qwen4_gdn_norm_gate",
                              {.width = 32U, .height = q4_hv}, {.width = 32U},
                              {{&rec_ref_b, 0, rec_ref_b.size()},
                               {&z_b, 0, z_b.size()},
                               {&nw_b, 0, nw_b.size()},
                               {&out_ref_b, 0, out_ref_b.size()}});
      e_ref.dynamic(d_ng, 4, p8);
      auto prof = e_ref.finish(false);
      const std::array calls{MetalCommandInvocation{
          .plan = &prof.plan,
          .bindings = prof.bindings,
          .parameters = &prof.parameters}};
      for (int step = 0; step < 100; ++step) {
        (void)ctx.execute_batch(calls);
      }
    }
    const auto ref100_out = read_u16_buf(out_ref_b, q4_gv);
    const auto ref100_st = read_f32_buf(st_ref_b, q4_state.size());
    const auto ref100_hist = read_u16_buf(hist_ref_b, q4_hist.size());

    for (const auto &[slices, fn] : std::array<std::pair<U32, const char *>, 2>{{
             {4U, "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s4"},
             {8U, "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s8"},
         }}) {
      hist_opt_b.write(std::as_bytes(std::span(q4_hist)));
      st_opt_b.write(std::as_bytes(std::span(q4_state)));
      done_b.zero();
      Encoder e(ctx, libs, 1U, std::string("test.q4.t1.r2.stress100.") + fn);
      auto &d_fused = e.emit(
          "gdn_layer", fn,
          {.width = U64(slices) * 128ULL, .height = q4_hv}, {.width = 128U},
          {{&qkv_b, 0, qkv_b.size()},
           {&cw_b, 0, cw_b.size()},
           {&hist_opt_b, 0, hist_opt_b.size()},
           {&a_b, 0, a_b.size()},
           {&b_b, 0, b_b.size()},
           {&alog_b, 0, alog_b.size()},
           {&dt_b, 0, dt_b.size()},
           {&st_opt_b, 0, st_opt_b.size()},
           {&z_b, 0, z_b.size()},
           {&nw_b, 0, nw_b.size()},
           {&out_opt_b, 0, out_opt_b.size()},
           {&rec_scr_b, 0, rec_scr_b.size()},
           {&done_b, 0, done_b.size()}});
      e.dynamic(d_fused, 13, p8, 6U);
      auto prof = e.finish(true);
      for (int step = 0; step < 100; ++step) {
        if (prof.icb.has_value()) {
          (void)ctx.replay_icb(*prof.icb);
        } else {
          const std::array calls{MetalCommandInvocation{
              .plan = &prof.plan,
              .bindings = prof.bindings,
              .parameters = &prof.parameters}};
          (void)ctx.execute_batch(calls);
        }
      }
      require(read_u16_buf(out_opt_b, q4_gv) == ref100_out,
              std::string(fn) + " 100-step ICB output 0-ULP mismatch");
      require(read_f32_buf(st_opt_b, q4_state.size()) == ref100_st,
              std::string(fn) + " 100-step ICB state 0-ULP mismatch");
      require(read_u16_buf(hist_opt_b, q4_hist.size()) == ref100_hist,
              std::string(fn) + " 100-step ICB history 0-ULP mismatch");
      for (const std::byte bval : done_b.read(0, 256ULL)) {
        require(bval == std::byte{0},
                std::string(fn) + " 100-step ICB left non-zero done_buf");
      }
    }

    // Verify F16 output + pad-row zeroing (8 rows) & `tokens==0` early-exit
    // for inplace_s1/s4/s8_f16 (0-ULP vs legacy `conv_recurrent_norm_gate_f16`).
    auto out_f16_ref = ctx.make_buffer(8ULL * q4_gv * 2ULL);
    auto out_f16_opt = ctx.make_buffer(8ULL * q4_gv * 2ULL);
    hist_ref_b.write(std::as_bytes(std::span(q4_hist)));
    st_ref_b.write(std::as_bytes(std::span(q4_state)));
    {
      Encoder e(ctx, libs, 1U, "test.q4.t1.r2.f16.ref");
      auto &d = e.emit("gdn_layer",
                       "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_f16",
                       {.width = 512U, .height = q4_hv}, {.width = 512U},
                       {{&qkv_b, 0, qkv_b.size()},
                        {&cw_b, 0, cw_b.size()},
                        {&hist_ref_b, 0, hist_ref_b.size()},
                        {&a_b, 0, a_b.size()},
                        {&b_b, 0, b_b.size()},
                        {&alog_b, 0, alog_b.size()},
                        {&dt_b, 0, dt_b.size()},
                        {&st_ref_b, 0, st_ref_b.size()},
                        {&z_b, 0, z_b.size()},
                        {&nw_b, 0, nw_b.size()},
                        {&out_f16_ref, 0, out_f16_ref.size()}});
      e.dynamic(d, 11, p8, 6U);
      auto prof = e.finish(false);
      const std::array calls{MetalCommandInvocation{
          .plan = &prof.plan,
          .bindings = prof.bindings,
          .parameters = &prof.parameters}};
      (void)ctx.execute_batch(calls);
    }
    const auto ref_f16 = read_u16_buf(out_f16_ref, 8ULL * q4_gv);
    for (const auto &[slices, thr, fn] :
         std::array<std::tuple<U32, U32, const char *>, 3>{{
             {1U, 512U, "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s1_f16"},
             {4U, 128U, "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s4_f16"},
             {8U, 128U, "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s8_f16"},
         }}) {
      hist_opt_b.write(std::as_bytes(std::span(q4_hist)));
      st_opt_b.write(std::as_bytes(std::span(q4_state)));
      done_b.zero();
      std::vector<std::uint16_t> poison(8ULL * q4_gv, 0x5A5AU);
      out_f16_opt.write(std::as_bytes(std::span(poison)));
      Encoder e(ctx, libs, 1U, std::string("test.q4.t1.r2.") + fn);
      auto &d = e.emit("gdn_layer", fn,
                       {.width = U64(slices) * U64(thr), .height = q4_hv},
                       {.width = thr},
                       {{&qkv_b, 0, qkv_b.size()},
                        {&cw_b, 0, cw_b.size()},
                        {&hist_opt_b, 0, hist_opt_b.size()},
                        {&a_b, 0, a_b.size()},
                        {&b_b, 0, b_b.size()},
                        {&alog_b, 0, alog_b.size()},
                        {&dt_b, 0, dt_b.size()},
                        {&st_opt_b, 0, st_opt_b.size()},
                        {&z_b, 0, z_b.size()},
                        {&nw_b, 0, nw_b.size()},
                        {&out_f16_opt, 0, out_f16_opt.size()},
                        {&rec_scr_b, 0, rec_scr_b.size()},
                        {&done_b, 0, done_b.size()}});
      e.dynamic(d, 13, p8, 6U);
      auto prof = e.finish(true);
      if (prof.icb.has_value()) {
        (void)ctx.replay_icb(*prof.icb);
      } else {
        const std::array calls{MetalCommandInvocation{
            .plan = &prof.plan,
            .bindings = prof.bindings,
            .parameters = &prof.parameters}};
        (void)ctx.execute_batch(calls);
      }
      require(read_u16_buf(out_f16_opt, 8ULL * q4_gv) == ref_f16,
              std::string(fn) + " f16 output+pad 0-ULP mismatch");
      for (const std::byte bval : done_b.read(0, 256ULL)) {
        require(bval == std::byte{0},
                std::string(fn) + " left non-zero done_buf");
      }
    }
  }

  // 3. Qwen4 Fused Verify Conv (`omlx_m5_qwen4_gdn_conv_silu_vec4_t8_verify_save`)
  //    0-ULP vs `omlx_m5_qwen4_gdn_conv_silu`, leaving `state1` strictly untouched!
  for (U32 vt : {1U, 2U, 3U, 4U, 5U, 8U}) {
    hist_ref_b.write(std::as_bytes(std::span(q4_hist)));
    hist_opt_b.write(std::as_bytes(std::span(q4_hist)));
    std::vector<std::uint16_t> sentinel(std::size_t(ver_max_t) * q4_conv, 0x5A5AU);
    conv_opt_b.write(std::as_bytes(std::span(sentinel)));
    rqkv_opt_b.write(std::as_bytes(std::span(sentinel)));
    const auto p_ref =
        words({q4_hk, q4_hv, kd, vd, q4_conv, 4U, vt, word(1.0e-6f)});
    const auto p_cap =
        words({q4_hk, q4_hv, kd, vd, q4_conv, 4U, ver_max_t, word(1.0e-6f)});
    {
      Encoder e(ctx, libs, vt, "test.q4.ver_conv.ref." + std::to_string(vt));
      auto &d = e.emit("gdn_layer", "omlx_m5_qwen4_gdn_conv_silu",
                       {.width = q4_conv}, {.width = 128U},
                       {{&qkv_b, 0, qkv_b.size()},
                        {&cw_b, 0, cw_b.size()},
                        {&hist_ref_b, 0, hist_ref_b.size()},
                        {&conv_ref_b, 0, conv_ref_b.size()}});
      e.dynamic(d, 4, p_ref);
      auto prof = e.finish(false);
      const std::array calls{MetalCommandInvocation{
          .plan = &prof.plan,
          .bindings = prof.bindings,
          .parameters = &prof.parameters}};
      (void)ctx.execute_batch(calls);
    }
    {
      Encoder e(ctx, libs, ver_max_t,
                "test.q4.ver_conv.fused." + std::to_string(vt));
      auto &d = e.emit("gdn_layer",
                       "omlx_m5_qwen4_gdn_conv_silu_vec4_t8_verify_save",
                       {.width = (q4_conv + 3U) / 4U, .height = 1U},
                       {.width = 64U, .height = 2U},
                       {{&qkv_b, 0, qkv_b.size()},
                        {&cw_b, 0, cw_b.size()},
                        {&hist_opt_b, 0, hist_opt_b.size()},
                        {&conv_opt_b, 0, conv_opt_b.size()},
                        {&rqkv_opt_b, 0, rqkv_opt_b.size()}});
      e.dynamic(d, 5, p_cap, 6U);
      auto prof = e.finish(true);
      for (const auto &patch : prof.patches) {
        const U32 v = vt * patch.multiplier;
        std::memcpy(prof.parameter_data.data() + patch.offset + patch.word * 4U,
                    &v, 4U);
      }
      prof.parameters.write("step", prof.parameter_data);
      if (prof.icb.has_value()) {
        (void)ctx.replay_icb(*prof.icb);
      } else {
        const std::array calls{MetalCommandInvocation{
            .plan = &prof.plan,
            .bindings = prof.bindings,
            .parameters = &prof.parameters}};
        (void)ctx.execute_batch(calls);
      }
    }
    const std::size_t active_elems = std::size_t(vt) * q4_conv;
    require(read_u16_buf(conv_opt_b, active_elems) ==
                read_u16_buf(conv_ref_b, active_elems),
            "Qwen4 fused verify conv output 0-ULP mismatch at T=" +
                std::to_string(vt));
    const auto got_rqkv = read_u16_buf(rqkv_opt_b, active_elems);
    require(std::equal(got_rqkv.begin(), got_rqkv.end(), q4_qkv.begin()),
            "Qwen4 fused verify conv replay_qkv mismatch at T=" +
                std::to_string(vt));
    require(read_u16_buf(hist_opt_b, q4_hist.size()) == q4_hist,
            "Qwen4 fused verify conv unexpectedly mutated state1");
  }

  if (!gpu_pipeline_ready) {
    return {{"t1_mega_0ulp_verified", true},
            {"verify_conv_0ulp_verified", true},
            {"chunk64_gpu_skipped", true}};
  }

  // 4. Pipeline SRAM audit for Qwen4 C=64 chunked NAX kernels.
  const U64 sram_cap = 16384ULL * sram_scale;
  const U64 dv16_cap = 10240ULL * sram_scale;
  for (const auto &[fn, cap] : std::vector<std::pair<const char *, U64>>{
           {"omlx_m5_qwen4_gdn_chunk_prepare_c64", sram_cap},
           {"omlx_m5_qwen4_gdn_chunk_prepare_conv_c64", sram_cap},
           {"omlx_m5_qwen4_gdn_chunk_recurrence_conv_dv16_flex_c64", dv16_cap},
           {"omlx_m5_qwen4_gdn_chunk_recurrence_conv_dv32_flex_c64", sram_cap},
           {"omlx_m5_qwen4_gdn_chunk_recurrence_conv_dv64_c64", sram_cap},
           {"omlx_m5_qwen4_gdn_chunk_norm_gate_inplace_bf16_c64", sram_pad},
           {"omlx_m5_qwen4_gdn_chunk_norm_gate_inplace_f16_c64", sram_pad}}) {
    const auto info = ctx.warmup_pipeline(
        {.key = std::string("test.q4.nax.") + fn,
         .library_key = "test.gdn_chunk_nax",
         .function_name = fn,
         .variant = "test",
         .support_indirect_command_buffers = icb_ok});
    require(info.max_threads_per_threadgroup >= 128ULL &&
                info.static_threadgroup_memory_bytes <= cap,
            std::string(fn) + " exceeded WP3.3 SRAM/thread budget");
  }

  // 5. Qwen4 C=64 Chunked NAX Prefill (BF16 + Fused W4A8 A8 Stage 3!) vs
  //    exact Qwen4 reference (`qwen4_gdn_conv_silu_vec4_t8` +
  //    `qwen4_gdn_recurrent_tb8` + `qwen4_gdn_norm_gate`).
  constexpr U32 hk = 4U;
  constexpr U32 hv = 12U; // repeat = 3 (exact Qwen3.8-Flash-Next ratio 48/16!)
  constexpr U32 gv = hv * vd;
  constexpr U32 conv_w = 2U * hk * kd + gv;
  constexpr U32 max_t = 4096U;

  std::vector<std::uint16_t> qkv_w(std::size_t(max_t) * conv_w);
  std::vector<std::uint16_t> cw_w(std::size_t(conv_w) * 4U);
  std::vector<std::uint16_t> hist_w(3U * conv_w);
  std::vector<std::uint16_t> z_w(std::size_t(max_t) * gv);
  std::vector<std::uint16_t> nw_w(vd);
  std::vector<std::uint16_t> a_w(std::size_t(max_t) * hv);
  std::vector<std::uint16_t> b_w(std::size_t(max_t) * hv);
  std::vector<std::uint16_t> alog_w(hv);
  std::vector<std::uint16_t> dt_w(hv);
  std::vector<float> st_w(std::size_t(gv) * kd);

  for (std::size_t i = 0; i < qkv_w.size(); ++i)
    qkv_w[i] = float_to_bf16(float(int((i * 41ULL + 17ULL) % 251ULL) - 125) / 64.0f);
  for (std::size_t i = 0; i < cw_w.size(); ++i)
    cw_w[i] = float_to_bf16(float(int((i * 19ULL + 7ULL) % 89ULL) - 44) / 64.0f);
  for (std::size_t i = 0; i < hist_w.size(); ++i)
    hist_w[i] = float_to_bf16(float(int((i * 23ULL + 5ULL) % 131ULL) - 65) / 64.0f);
  for (std::size_t i = 0; i < z_w.size(); ++i)
    z_w[i] = float_to_bf16(float(int((i * 31ULL + 11ULL) % 197ULL) - 98) / 64.0f);
  for (U32 d = 0; d < vd; ++d)
    nw_w[d] = float_to_bf16(0.75f + 0.5f * float(d % 17U) / 16.0f);
  for (std::size_t i = 0; i < a_w.size(); ++i) {
    a_w[i] = float_to_bf16(float(int((i * 13ULL + 9ULL) % 101ULL) - 55) / 16.0f);
    b_w[i] = float_to_bf16(float(int((i * 29ULL + 5ULL) % 97ULL) - 48) / 16.0f);
  }
  for (U32 h = 0; h < hv; ++h) {
    alog_w[h] = float_to_bf16(-1.1f + 0.18f * float(h));
    dt_w[h] = float_to_bf16(-0.45f + 0.07f * float(h));
  }
  for (std::size_t i = 0; i < st_w.size(); ++i)
    st_w[i] = float(int((i * 43ULL + 13ULL) % 199ULL) - 99) / 256.0f;

  auto p_qkv = ctx.upload(std::as_bytes(std::span(qkv_w)));
  auto p_cw = ctx.upload(std::as_bytes(std::span(cw_w)));
  auto p_hist_ref = ctx.make_buffer(hist_w.size() * 2ULL);
  auto p_hist_opt = ctx.make_buffer(hist_w.size() * 2ULL);
  auto p_conv = ctx.make_buffer(qkv_w.size() * 2ULL);
  auto p_z = ctx.upload(std::as_bytes(std::span(z_w)));
  auto p_nw = ctx.upload(std::as_bytes(std::span(nw_w)));
  auto p_a = ctx.upload(std::as_bytes(std::span(a_w)));
  auto p_b = ctx.upload(std::as_bytes(std::span(b_w)));
  auto p_alog = ctx.upload(std::as_bytes(std::span(alog_w)));
  auto p_dt = ctx.upload(std::as_bytes(std::span(dt_w)));
  auto p_st_ref = ctx.make_buffer(st_w.size() * sizeof(float));
  auto p_st_opt = ctx.make_buffer(st_w.size() * sizeof(float));
  auto p_rec_ref = ctx.make_buffer(std::size_t(max_t) * gv * 2ULL);
  auto p_out_ref = ctx.make_buffer(std::size_t(max_t) * gv * 2ULL);
  auto p_out_opt = ctx.make_buffer(std::size_t(max_t) * gv * 2ULL);
  auto p_out_a8 = ctx.make_buffer(std::size_t(max_t) * gv * 2ULL);
  const auto ws_l = gdn_chunk_nax_workspace_layout(max_t, hk, hv);
  auto p_ws = ctx.make_private_buffer(ws_l.total_bytes);

  const bool has_w4a8 =
      std::filesystem::is_regular_file(libs / "omlx_m5_w4a8_nax.metallib");
  const auto a8_l = w4a8_nax_workspace_layout(256U, gv);
  auto a8_qa_opt = ctx.make_buffer(a8_l.qa_bytes);
  auto a8_sa_opt = ctx.make_buffer(a8_l.sa_bytes);
  auto a8_ra_opt = ctx.make_buffer(a8_l.ra_bytes);
  auto a8_qa_ref = ctx.make_buffer(a8_l.qa_bytes);
  auto a8_sa_ref = ctx.make_buffer(a8_l.sa_bytes);
  auto a8_ra_ref = ctx.make_buffer(a8_l.ra_bytes);

  Json q4_prefill_reports = Json::array();
  double worst_out_max_abs = 0.0;
  double worst_out_rel_l2 = 0.0;
  double worst_st_max_abs = 0.0;
  double worst_st_rel_l2 = 0.0;

  for (U32 live_t : {64U, 73U, 100U, 128U, 256U, 4096U}) {
    const U32 cap_t = (live_t == 100U) ? 256U : ((live_t == 73U) ? 128U : live_t);
    const U32 mp = w4a8_nax_mp(cap_t);
    const auto p8_live =
        words({hk, hv, kd, vd, conv_w, 4U, live_t, word(1.0e-6f)});
    const auto p8_cap =
        words({hk, hv, kd, vd, conv_w, 4U, cap_t, word(1.0e-6f)});
    const auto p9_cap =
        words({hk, hv, kd, vd, conv_w, 4U, cap_t, word(1.0e-6f), mp});

    // Reference Qwen4 prefill: conv_silu_vec4_t8 + commit_history +
    // qwen4_gdn_recurrent_tb8 + qwen4_gdn_norm_gate.
    p_hist_ref.write(std::as_bytes(std::span(hist_w)));
    p_st_ref.write(std::as_bytes(std::span(st_w)));
    {
      Encoder e(ctx, libs, live_t, "test.q4.prefill.ref." + std::to_string(live_t));
      emit_gdn_conv_silu(e, live_t, conv_w, {&p_qkv, 0, p_qkv.size()},
                         {&p_cw, 0, p_cw.size()},
                         {&p_hist_ref, 0, p_hist_ref.size()},
                         {&p_conv, 0, p_conv.size()}, p8_live, false,
                         /*qwen4_round_conv=*/true);
      auto &d_tb8 = e.emit("gdn_layer", "omlx_m5_qwen4_gdn_recurrent_tb8",
                           {.width = 128U, .height = gv / 16U}, {.width = 128U},
                           {{&p_conv, 0, p_conv.size()},
                            {&p_a, 0, p_a.size()},
                            {&p_b, 0, p_b.size()},
                            {&p_alog, 0, p_alog.size()},
                            {&p_dt, 0, p_dt.size()},
                            {&p_st_ref, 0, p_st_ref.size()},
                            {&p_rec_ref, 0, p_rec_ref.size()}});
      e.dynamic(d_tb8, 7, p8_live);
      auto &d_ng = e.emit("gdn_layer", "omlx_m5_qwen4_gdn_norm_gate",
                          {.width = 32U, .height = U64(live_t) * hv},
                          {.width = 32U},
                          {{&p_rec_ref, 0, p_rec_ref.size()},
                           {&p_z, 0, p_z.size()},
                           {&p_nw, 0, p_nw.size()},
                           {&p_out_ref, 0, p_out_ref.size()}});
      e.dynamic(d_ng, 4, p8_live);
      auto prof = e.finish(false);
      const std::array calls{MetalCommandInvocation{
          .plan = &prof.plan,
          .bindings = prof.bindings,
          .parameters = &prof.parameters}};
      (void)ctx.execute_batch(calls);
    }
    const auto ref_out_f32 =
        u16_bf16_to_f32(read_u16_buf(p_out_ref, std::size_t(live_t) * gv));
    const auto ref_st_f32 = read_f32_buf(p_st_ref, st_w.size());
    const auto ref_hist = read_u16_buf(p_hist_ref, hist_w.size());

    // Qwen4 C=64 Mega-Prefill (BF16) across default dv16x8, dv16x10, and legacy dv32x4, dv64.
    std::vector<std::uint16_t> bf16_mega_u16;
    std::vector<float> bf16_mega_st;
    std::vector<std::uint16_t> legacy_mega_u16;
    std::vector<float> legacy_mega_st;
    for (const char *slice_env : {"16x8", "16x10", "32x4", "64"}) {
      const bool is_legacy_dv32 =
          (std::string_view(slice_env) == "32x4" ||
           std::string_view(slice_env) == "64");
      ScopedEnv e_sl("OMLX_M5_GDN_STAGE2_SLICE", slice_env);
      p_hist_opt.write(std::as_bytes(std::span(hist_w)));
      p_st_opt.write(std::as_bytes(std::span(st_w)));
      std::vector<std::uint16_t> sentinel(std::size_t(max_t) * gv, 0x5A5AU);
      p_out_opt.write(std::as_bytes(std::span(sentinel)));

      Encoder e(ctx, libs, cap_t,
                std::string("test.q4.mega.bf16.") + slice_env + ".T" +
                    std::to_string(live_t));
      const bool ok = try_emit_gdn_mega_prefill(
          e, cap_t, gv, hk, hv, kd, vd, conv_w,
          {&p_qkv, 0, p_qkv.size()}, {&p_cw, 0, p_cw.size()},
          {&p_hist_opt, 0, p_hist_opt.size()}, {&p_a, 0, p_a.size()},
          {&p_b, 0, p_b.size()}, {&p_alog, 0, p_alog.size()},
          {&p_dt, 0, p_dt.size()}, {&p_st_opt, 0, p_st_opt.size()},
          {&p_z, 0, p_z.size()}, {&p_nw, 0, p_nw.size()},
          {&p_out_opt, 0, p_out_opt.size()}, false, {&p_ws, 0, p_ws.size()},
          true, p8_cap, p9_cap, /*dynamic_tokens=*/true, 80U, {}, {}, {}, 0U,
          false, 1.0e-6f, {}, {}, 0U, false, false, false,
          /*qwen4_l2=*/true, /*sigmoid_gate=*/true);
      require(ok && e.profile.gdn_numeric_contract_id ==
                        "gdn.chunk64_bf16_nax.f32_state.mega_v1",
              "Qwen4 try_emit_gdn_mega_prefill (BF16) failed");
      auto prof = e.finish(true);
      for (const auto &patch : prof.patches) {
        const U32 v = live_t * patch.multiplier;
        std::memcpy(prof.parameter_data.data() + patch.offset + patch.word * 4U,
                    &v, 4U);
      }
      prof.parameters.write("step", prof.parameter_data);
      if (prof.icb.has_value()) {
        (void)ctx.replay_icb(*prof.icb);
      } else {
        const std::array calls{MetalCommandInvocation{
            .plan = &prof.plan,
            .bindings = prof.bindings,
            .parameters = &prof.parameters}};
        (void)ctx.execute_batch(calls);
      }

      const auto got_out_u16 =
          read_u16_buf(p_out_opt, std::size_t(live_t) * gv);
      const auto got_st = read_f32_buf(p_st_opt, st_w.size());
      const auto got_hist = read_u16_buf(p_hist_opt, hist_w.size());
      require(got_hist == ref_hist,
              "Qwen4 C=64 mega prefill history 0-ULP mismatch at T=" +
                  std::to_string(live_t));
      if (!is_legacy_dv32) {
        if (bf16_mega_u16.empty()) {
          bf16_mega_u16 = got_out_u16;
          bf16_mega_st = got_st;
        } else {
          require(got_out_u16 == bf16_mega_u16 && got_st == bf16_mega_st,
                  std::string("Qwen4 C=64 dv16_flex slice ") + slice_env +
                      " diverged from 16x8 at T=" + std::to_string(live_t));
        }
      } else {
        if (legacy_mega_u16.empty()) {
          legacy_mega_u16 = got_out_u16;
          legacy_mega_st = got_st;
        } else {
          require(got_out_u16 == legacy_mega_u16 && got_st == legacy_mega_st,
                  std::string("Qwen4 C=64 legacy slice ") + slice_env +
                      " diverged from 32x4 at T=" + std::to_string(live_t));
        }
      }
    }

    const auto got_out_f32 = u16_bf16_to_f32(bf16_mega_u16);
    const auto out_err =
        compare_f32(got_out_f32, ref_out_f32,
                    "qwen4_mega_bf16_out_T" + std::to_string(live_t));
    const auto st_err =
        compare_f32(bf16_mega_st, ref_st_f32,
                    "qwen4_mega_bf16_state_T" + std::to_string(live_t));
    const auto ref_out_u16 = read_u16_buf(p_out_ref, std::size_t(live_t) * gv);
    std::uint32_t max_bf16_ulp_ge01 = 0U;
    std::size_t exact_0ulp_cnt = 0U;
    for (std::size_t k = 0; k < bf16_mega_u16.size(); ++k) {
      const std::uint16_t a16 = bf16_mega_u16[k];
      const std::uint16_t b16 = ref_out_u16[k];
      if (a16 == b16) {
        ++exact_0ulp_cnt;
      } else if (std::max(std::abs(got_out_f32[k]), std::abs(ref_out_f32[k])) >=
                 0.1f) {
        const auto to_ord = [](std::uint16_t u) -> std::int32_t {
          return (u & 0x8000U) ? -std::int32_t(u & 0x7FFFU) : std::int32_t(u);
        };
        const std::uint32_t ulp =
            static_cast<std::uint32_t>(std::abs(to_ord(a16) - to_ord(b16)));
        max_bf16_ulp_ge01 = std::max(max_bf16_ulp_ge01, ulp);
      }
    }
    require(out_err.max_abs <= 2.5e-2 && out_err.rel_l2 <= 5.0e-4 &&
                st_err.max_abs <= 5.0e-5 && st_err.rel_l2 <= 5.0e-5,
            "Qwen4 C=64 mega prefill out of tolerance vs tb8 ref at T=" +
                std::to_string(live_t) +
                " (out_max=" + std::to_string(out_err.max_abs) +
                ", out_rel=" + std::to_string(out_err.rel_l2) +
                ", st_max=" + std::to_string(st_err.max_abs) + ")");
    worst_out_max_abs = std::max(worst_out_max_abs, out_err.max_abs);
    worst_out_rel_l2 = std::max(worst_out_rel_l2, out_err.rel_l2);
    worst_st_max_abs = std::max(worst_st_max_abs, st_err.max_abs);
    worst_st_rel_l2 = std::max(worst_st_rel_l2, st_err.rel_l2);

    if (live_t == 4096U) {
      // Also verify standalone Stage 1+2 recurrent output (pre-RMSNorm) at T=4096.
      p_st_opt.write(std::as_bytes(std::span(st_w)));
      {
        Encoder e(ctx, libs, live_t, "test.q4.rec_only.T4096");
        emit_gdn_recurrent_forward(
            e, live_t, gv, kd, vd, {&p_conv, 0, p_conv.size()},
            {&p_a, 0, p_a.size()}, {&p_b, 0, p_b.size()},
            {&p_alog, 0, p_alog.size()}, {&p_dt, 0, p_dt.size()},
            {&p_st_opt, 0, p_st_opt.size()}, {&p_out_opt, 0, p_out_opt.size()},
            p8_live, 8U, {&p_ws, 0, p_ws.size()}, /*allow_chunk_nax=*/true,
            hk, hv, /*dynamic_tokens=*/false, 80U, /*qwen4_l2=*/true);
        auto prof = e.finish(false);
        const std::array calls{MetalCommandInvocation{
            .plan = &prof.plan,
            .bindings = prof.bindings,
            .parameters = &prof.parameters}};
        (void)ctx.execute_batch(calls);
      }
      const auto ref_rec_f32 =
          u16_bf16_to_f32(read_u16_buf(p_rec_ref, std::size_t(live_t) * gv));
      const auto got_rec_f32 =
          u16_bf16_to_f32(read_u16_buf(p_out_opt, std::size_t(live_t) * gv));
      const auto rec_err =
          compare_f32(got_rec_f32, ref_rec_f32, "qwen4_rec_bf16_T4096");
      require(rec_err.max_abs <= 5.0e-3 && rec_err.rel_l2 <= 5.0e-4,
              "Qwen4 C=64 Stage-2 recurrent out of tolerance vs tb8 ref at T=4096"
              " (rec_max=" + std::to_string(rec_err.max_abs) +
                  ", rec_rel=" + std::to_string(rec_err.rel_l2) + ")");

      double aa = 0.0, bb = 0.0, ab = 0.0;
      for (std::size_t k = 0; k < got_out_f32.size(); ++k) {
        aa += double(got_out_f32[k]) * got_out_f32[k];
        bb += double(ref_out_f32[k]) * ref_out_f32[k];
        ab += double(got_out_f32[k]) * ref_out_f32[k];
      }
      const double cos_sim = ab / std::sqrt(aa * bb);
      require(cos_sim >= 0.9999999,
              "Qwen4 C=64 T=4096 cosine similarity degraded: " +
                  std::to_string(cos_sim));
      q4_prefill_reports.push_back({{"tokens", live_t},
                                    {"cap", cap_t},
                                    {"cosine", cos_sim},
                                    {"max_bf16_ulp_ge01", max_bf16_ulp_ge01},
                                    {"exact_0ulp_ratio",
                                     double(exact_0ulp_cnt) /
                                         double(got_out_f32.size())},
                                    {"rec_max_abs", rec_err.max_abs},
                                    {"rec_rel_l2", rec_err.rel_l2},
                                    {"out_max_abs", out_err.max_abs},
                                    {"out_rel_l2", out_err.rel_l2},
                                    {"state_max_abs", st_err.max_abs},
                                    {"state_rel_l2", st_err.rel_l2},
                                    {"a8_0ulp_verified", false}});
      break;
    }

    // Qwen4 C=64 Mega-Prefill with Fused W4A8 Stage 3 (fwht64=false/true &
    // skip_ra=false/true, sigmoid_gate=true): 0-ULP bit-exact to BF16 Stage 3 +
    // standalone quantize_a8_g64!
    if (has_w4a8) {
      const auto a8_cap_l = w4a8_nax_workspace_layout(cap_t, gv);
      for (bool fwht64 : {false, true}) {
        for (bool skip_ra : {false, true}) {
          p_hist_opt.write(std::as_bytes(std::span(hist_w)));
          p_st_opt.write(std::as_bytes(std::span(st_w)));
          const std::vector<float> ra_sentinel(a8_cap_l.ra_bytes / 4ULL, -7.25f);
          if (skip_ra) {
            a8_ra_opt.write(std::as_bytes(std::span(ra_sentinel)));
          }
          {
            Encoder e(ctx, libs, cap_t,
                      std::string("test.q4.mega.a8.") +
                          (fwht64 ? "fwht." : "raw.") +
                          (skip_ra ? "nora." : "ra.") +
                          std::to_string(live_t));
            const bool ok = try_emit_gdn_mega_prefill(
                e, cap_t, gv, hk, hv, kd, vd, conv_w,
                {&p_qkv, 0, p_qkv.size()}, {&p_cw, 0, p_cw.size()},
                {&p_hist_opt, 0, p_hist_opt.size()}, {&p_a, 0, p_a.size()},
                {&p_b, 0, p_b.size()}, {&p_alog, 0, p_alog.size()},
                {&p_dt, 0, p_dt.size()}, {&p_st_opt, 0, p_st_opt.size()},
                {&p_z, 0, p_z.size()}, {&p_nw, 0, p_nw.size()},
                {&p_out_a8, 0, p_out_a8.size()}, false, {&p_ws, 0, p_ws.size()},
                true, p8_cap, p9_cap, /*dynamic_tokens=*/true, 80U,
                {&a8_qa_opt, 0, a8_cap_l.qa_bytes},
                {&a8_sa_opt, 0, a8_cap_l.sa_bytes},
                {&a8_ra_opt, 0, a8_cap_l.ra_bytes}, a8_cap_l.mp,
                /*a8_write_bf16=*/true, 1.0e-6f, {}, {}, 0U, false,
                /*a8_fwht64=*/fwht64, /*a8_skip_ra=*/skip_ra,
                /*qwen4_l2=*/true, /*sigmoid_gate=*/true);
            require(ok && e.profile.gdn_numeric_contract_id ==
                              "gdn.chunk64_bf16_nax.f32_state.mega_a8_v1",
                    "Qwen4 try_emit_gdn_mega_prefill (W4A8) failed");
            auto prof = e.finish(true);
            for (const auto &patch : prof.patches) {
              const U32 v = live_t * patch.multiplier;
              std::memcpy(
                  prof.parameter_data.data() + patch.offset + patch.word * 4U,
                  &v, 4U);
            }
            prof.parameters.write("step", prof.parameter_data);
            if (prof.icb.has_value()) {
              (void)ctx.replay_icb(*prof.icb);
            } else {
              const std::array calls{MetalCommandInvocation{
                  .plan = &prof.plan,
                  .bindings = prof.bindings,
                  .parameters = &prof.parameters}};
              (void)ctx.execute_batch(calls);
            }
          }
          // Reference 2-pass: quantize BF16 Stage-3 output via standalone quantize_a8_g64.
          if (!skip_ra) {
            p_out_opt.write(std::as_bytes(std::span(bf16_mega_u16)));
            Encoder e(ctx, libs, cap_t,
                      std::string("test.q4.a8.ref.") +
                          (fwht64 ? "fwht." : "raw.") + std::to_string(live_t));
            emit_quantize_a8_g64(e, {&p_out_opt, 0, p_out_opt.size()},
                                 {&a8_qa_ref, 0, a8_cap_l.qa_bytes},
                                 {&a8_sa_ref, 0, a8_cap_l.sa_bytes},
                                 {&a8_ra_ref, 0, a8_cap_l.ra_bytes}, gv,
                                 /*explicit_t=*/live_t,
                                 /*mp_override=*/a8_cap_l.mp, fwht64);
            auto prof = e.finish(false);
            const std::array calls{MetalCommandInvocation{
                .plan = &prof.plan,
                .bindings = prof.bindings,
                .parameters = &prof.parameters}};
            (void)ctx.execute_batch(calls);
          }
          require(read_u16_buf(p_out_a8, std::size_t(live_t) * gv) ==
                      bf16_mega_u16,
                  "Qwen4 fused A8 Stage-3 BF16 writeback 0-ULP mismatch");
          require(read_f32_buf(p_st_opt, st_w.size()) == bf16_mega_st,
                  "Qwen4 fused A8 Stage-3 state 0-ULP mismatch");
          require(read_i8_buf(a8_qa_opt, a8_cap_l.qa_bytes) ==
                      read_i8_buf(a8_qa_ref, a8_cap_l.qa_bytes),
                  "Qwen4 fused A8 Stage-3 Qa 0-ULP mismatch");
          require(read_f32_buf(a8_sa_opt, a8_cap_l.sa_bytes / 4ULL) ==
                      read_f32_buf(a8_sa_ref, a8_cap_l.sa_bytes / 4ULL),
                  "Qwen4 fused A8 Stage-3 Sa 0-ULP mismatch");
          if (skip_ra) {
            require(read_f32_buf(a8_ra_opt, a8_cap_l.ra_bytes / 4ULL) ==
                        ra_sentinel,
                    "Qwen4 fused A8 Stage-3 skip_ra modified Ra buffer");
          } else {
            require(read_f32_buf(a8_ra_opt, a8_cap_l.ra_bytes / 4ULL) ==
                        read_f32_buf(a8_ra_ref, a8_cap_l.ra_bytes / 4ULL),
                    "Qwen4 fused A8 Stage-3 Ra 0-ULP mismatch");
          }
        }
      }
    }

    q4_prefill_reports.push_back({{"tokens", live_t},
                                  {"cap", cap_t},
                                  {"out_max_abs", out_err.max_abs},
                                  {"out_rel_l2", out_err.rel_l2},
                                  {"state_max_abs", st_err.max_abs},
                                  {"state_rel_l2", st_err.rel_l2},
                                  {"a8_0ulp_verified", has_w4a8}});
  }

  return {{"t1_mega_48x512_0ulp_verified", true},
          {"verify_conv_0ulp_verified", true},
          {"chunk64_worst_out_max_abs", worst_out_max_abs},
          {"chunk64_worst_out_rel_l2", worst_out_rel_l2},
          {"chunk64_worst_state_max_abs", worst_st_max_abs},
          {"chunk64_worst_state_rel_l2", worst_st_rel_l2},
          {"chunk64_reports", q4_prefill_reports}};
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 3) {
      throw std::invalid_argument(
          "usage: omlx_m5_gdn_chunk_nax_tests <qwen_fixtures> <metallib_dir>");
    }
    const std::filesystem::path fixtures = argv[1];
    const std::filesystem::path libs = argv[2];
    {
      // Regression check for TEST-3: compare_f32 must reject NaN in expected.
      const std::array<float, 2> finite_vals{0.0f, 1.0f};
      const std::array<float, 2> nan_vals{0.0f, std::numeric_limits<float>::quiet_NaN()};
      bool rejected = false;
      try {
        (void)compare_f32(finite_vals, nan_vals, "nan_expected_guard");
      } catch (const std::runtime_error &) {
        rejected = true;
      }
      require(rejected, "compare_f32 failed to reject NaN in expected");
    }
    auto ctx = MetalContext::create();

    bool gpu_pipeline_ready = false;
    const auto inv =
        test_memory_and_pipeline_invariants(ctx, libs, gpu_pipeline_ready);
    const auto op = test_operator_parity(ctx, libs, gpu_pipeline_ready);
    const auto dv64 = test_dv64_zero_ulp_parity(ctx, libs, gpu_pipeline_ready);
    const auto wp33 = test_wp33_adaptive_scheduler_and_flex_parity(
        ctx, libs, gpu_pipeline_ready);
    const auto q4 = test_qwen4_gdn_mega_and_t1(ctx, libs, gpu_pipeline_ready);
    const auto e2e =
        test_qwen_forward_integration(ctx, fixtures, libs, gpu_pipeline_ready);

    std::cout << Json({{"schema", "omlx-m5-t1b-gdn-mega-c64-v1"},
                       {"device", ctx.capabilities().device_name},
                       {"invariants", inv},
                       {"operator_parity", op},
                       {"dv64_zero_ulp_parity", dv64},
                       {"wp33_adaptive_scheduler", wp33},
                       {"qwen4_gdn_opt", q4},
                       {"qwen_integration", e2e},
                       {"passed", true}})
                     .dump(2)
              << '\n';
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
