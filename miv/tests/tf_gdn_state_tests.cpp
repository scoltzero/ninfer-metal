#include "../src/gdn_prefill.h"
#include "omlx_m5/artifact.h"
#include "omlx_m5/qwen_forward.h"
#include "omlx_m5/qwen_memory.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

using namespace omlx::m5;
using namespace omlx::m5::detail::forward;
using Json = nlohmann::json;

namespace {
void require(bool b, std::string_view m) {
  if (!b)
    throw std::runtime_error(std::string(m));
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

std::uint16_t float_to_bf16_bits(float x) {
  const std::uint32_t u = std::bit_cast<std::uint32_t>(x);
  return std::uint16_t((u + 0x7FFFU + ((u >> 16U) & 1U)) >> 16U);
}

float bf16_bits_to_float(std::uint16_t b) {
  return std::bit_cast<float>(std::uint32_t(b) << 16U);
}

std::uint16_t float_to_f16_bits(float x) {
  const float c = std::clamp(x, -65504.0f, 65504.0f);
  const std::uint32_t u = std::bit_cast<std::uint32_t>(c);
  const std::uint32_t sign = (u >> 16U) & 0x8000U;
  const int exp = int((u >> 23U) & 0xFFU) - 127;
  const std::uint32_t mant = u & 0x007FFFFFU;
  if (exp > 15) {
    return std::uint16_t(sign | 0x7BFFU);
  }
  if (exp >= -14) {
    const std::uint32_t h_exp = std::uint32_t(exp + 15);
    const std::uint32_t rem = mant & 0x1FFFU;
    std::uint32_t h_mant = mant >> 13U;
    if (rem > 0x1000U || (rem == 0x1000U && (h_mant & 1U))) {
      ++h_mant;
      if (h_mant == 0x400U) {
        h_mant = 0;
        if (h_exp + 1U >= 31U) {
          return std::uint16_t(sign | 0x7BFFU);
        }
        return std::uint16_t(sign | ((h_exp + 1U) << 10U));
      }
    }
    return std::uint16_t(sign | (h_exp << 10U) | h_mant);
  }
  if (exp < -25) {
    return std::uint16_t(sign);
  }
  const std::uint32_t full = 0x00800000U | mant;
  const std::uint32_t shift = std::uint32_t(-14 - exp + 13);
  std::uint32_t h_mant = full >> shift;
  const std::uint32_t half_bit = 1U << (shift - 1U);
  const std::uint32_t mask = (1U << shift) - 1U;
  const std::uint32_t rem = full & mask;
  if (rem > half_bit || (rem == half_bit && (h_mant & 1U))) {
    ++h_mant;
  }
  return std::uint16_t(sign | h_mant);
}

float f16_bits_to_float(std::uint16_t h) {
  const std::uint32_t sign = std::uint32_t(h & 0x8000U) << 16U;
  const std::uint32_t exp = (h >> 10U) & 0x1FU;
  const std::uint32_t mant = h & 0x03FFU;
  if (exp == 0U) {
    if (mant == 0U) {
      return std::bit_cast<float>(sign);
    }
    float v = float(mant) * std::ldexp(1.0f, -24);
    return (sign != 0U) ? -v : v;
  }
  if (exp == 31U) {
    const std::uint32_t inf_or_nan = sign | 0x7F800000U | (mant << 13U);
    return std::bit_cast<float>(inf_or_nan);
  }
  const std::uint32_t f_bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
  return std::bit_cast<float>(f_bits);
}

std::int32_t ordered_u16_key(std::uint16_t bits) {
  return (bits & 0x8000U) ? -std::int32_t(bits & 0x7FFFU) : std::int32_t(bits);
}

std::uint32_t u16_ulp_diff(std::uint16_t a, std::uint16_t b) {
  return std::uint32_t(std::abs(ordered_u16_key(a) - ordered_u16_key(b)));
}

std::vector<std::uint16_t> read_u16_buf(const MetalBuffer &buf,
                                        std::size_t count) {
  const auto raw = buf.read(0, count * 2ULL);
  std::vector<std::uint16_t> out(count);
  std::memcpy(out.data(), raw.data(), count * 2ULL);
  return out;
}

std::vector<float> read_f32_buf(const MetalBuffer &buf, std::size_t count) {
  const auto raw = buf.read(0, count * 4ULL);
  std::vector<float> out(count);
  std::memcpy(out.data(), raw.data(), count * 4ULL);
  return out;
}

std::vector<float> read_f16_as_f32_buf(const MetalBuffer &buf,
                                       std::size_t count) {
  const auto bits = read_u16_buf(buf, count);
  std::vector<float> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    out[i] = f16_bits_to_float(bits[i]);
    require(std::isfinite(out[i]), "non-finite IEEE FP16 state element");
  }
  return out;
}

double max_abs_diff_f32(std::span<const float> a, std::span<const float> b) {
  require(a.size() == b.size(), "f32 diff size mismatch");
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    require(std::isfinite(a[i]) && std::isfinite(b[i]),
            "non-finite value in f32 diff");
    m = std::max(m, std::abs(double(a[i]) - double(b[i])));
  }
  return m;
}

double cosine_f32(std::span<const float> a, std::span<const float> b) {
  require(a.size() == b.size(), "cosine size mismatch");
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += double(a[i]) * double(b[i]);
    na += double(a[i]) * double(a[i]);
    nb += double(b[i]) * double(b[i]);
  }
  return dot / std::max(std::sqrt(na * nb), 1e-12);
}

std::uint32_t next_u32(std::uint32_t &s) {
  s ^= s << 13U;
  s ^= s >> 17U;
  s ^= s << 5U;
  return s;
}

float rand_f32(std::uint32_t &s, float scale = 0.5f) {
  const float u = float(next_u32(s) & 0xFFFFU) / 32768.0f - 1.0f;
  return u * scale;
}

std::vector<U32> tokens(U32 count, U32 offset = 0) {
  std::vector<U32> t(count);
  for (U32 i = 0; i < count; ++i)
    t[i] = (71 * (i + offset) + 256) % 257;
  return t;
}

void finite_state(const std::vector<std::byte> &bytes,
                  const QwenModelConfig &c) {
  const std::uint64_t state = std::uint64_t(c.linear_num_value_heads) *
                              c.linear_value_head_dim * c.linear_key_head_dim;
  const std::uint64_t conv =
      (2ULL * c.linear_num_key_heads * c.linear_key_head_dim +
       std::uint64_t(c.linear_num_value_heads) * c.linear_value_head_dim) *
      (c.linear_conv_kernel_dim - 1);
  const bool st_fp16 = gdn_state_fp16_enabled();
  std::uint64_t offset = 0;
  for (int layer = 0; layer < c.linear_attention_layers(); ++layer) {
    if (st_fp16) {
      for (std::uint64_t i = 0; i < state; ++i) {
        std::uint16_t bits;
        std::memcpy(&bits, bytes.data() + offset + i * 2, 2);
        require((bits & 0x7C00U) != 0x7C00U, "nonfinite FP16 recurrent state");
      }
      offset += state * 2;
    } else {
      for (std::uint64_t i = 0; i < state; ++i) {
        float x;
        std::memcpy(&x, bytes.data() + offset + i * 4, 4);
        require(std::isfinite(x), "nonfinite FP32 recurrent state");
      }
      offset += state * 4;
    }
    for (std::uint64_t i = 0; i < conv; ++i) {
      std::uint16_t bits;
      std::memcpy(&bits, bytes.data() + offset + i * 2, 2);
      require(std::isfinite(std::bit_cast<float>(std::uint32_t(bits) << 16)),
              "nonfinite conv history");
    }
    offset += conv * 2;
  }
  require(offset == bytes.size(), "state inspection geometry mismatch");
}

void equal_row(const QwenForwardResult &batch, const QwenForwardResult &solo,
               U32 row, U32 h, U32 v) {
  require(batch.hidden.size() >= (row + 1) * h && solo.hidden.size() == h,
          "state test hidden geometry");
  require(std::equal(solo.hidden.begin(), solo.hidden.end(),
                     batch.hidden.begin() + row * h),
          "GDN chain solo/window hidden bit mismatch");
  require(std::equal(solo.logits.begin(), solo.logits.end(),
                     batch.logits.begin() + row * v),
          "GDN chain solo/window logits bit mismatch");
}

Json mode(const std::filesystem::path &fixtures,
          const std::filesystem::path &libs, const char *name) {
  const auto root = fixtures / name;
  auto cfg = load_qwen_model_config(root / "source/config.json");
  auto artifact = ArtifactModel::open(root / "model.omlxm5", true);
  auto ca = MetalContext::create(), cb = MetalContext::create();
  auto wa = materialize_model(artifact, plan_model_materialization(artifact, ca), ca);
  auto wb = materialize_model(artifact, plan_model_materialization(artifact, cb), cb);
  auto layers = build_qwen_layer_catalog(artifact, cfg, 2048, 64);
  const std::array<U32, 2> taps{0, 1};
  QwenForward batch(ca, wa, layers, cfg, 2048, libs, taps, false, true, false,
                    {}, false, false, {}, LinearNumericPolicy::RowExactPortableV1,
                    SamplingContract::LegacyRejectionV1,
                    AttentionNumericPolicy::RowExactV1);
  QwenForward solo(cb, wb, layers, cfg, 2048, libs, taps, false, true, false,
                   {}, false, false, {}, LinearNumericPolicy::RowExactPortableV1,
                   SamplingContract::LegacyRejectionV1,
                   AttentionNumericPolicy::RowExactV1);
  require(batch.inspect_profile(8).gdn_row_exact_eligible &&
              batch.inspect_profile(8, true).gdn_row_exact_eligible &&
              batch.inspect_profile(8).gdn_numeric_contract_id ==
                  batch.inspect_profile(1).gdn_numeric_contract_id,
          "actual installed GDN contract missing across run/verify widths");
  U32 width_cases = 0, prefix_cases = 0, abort_cases = 0, long_steps = 0;
  for (U32 history : {0U, 1U, 3U, 63U, 64U, 65U, 127U, 129U})
    for (U32 width = 1; width <= 8; ++width) {
      const auto prompt = tokens(history), input = tokens(width, history);
      batch.reset();
      solo.reset();
      if (history) {
        (void)batch.run(prompt);
        (void)solo.run(prompt);
      }
      const auto full = batch.run(input, {}, true);
      for (U32 row = 0; row < width; ++row) {
        const auto step = solo.run(std::span(input).subspan(row, 1), {}, true);
        equal_row(full, step, row, cfg.hidden_size, cfg.vocab_size);
      }
      require(batch.inspect_recurrent_state() == solo.inspect_recurrent_state(),
              "GDN/conv final state differs across W");
      ++width_cases;
      finite_state(batch.inspect_recurrent_state(), cfg);
      for (U32 accepted = 0; accepted <= width; ++accepted) {
        batch.reset();
        solo.reset();
        if (history) {
          (void)batch.run(prompt);
          (void)solo.run(prompt);
        }
        const auto committed = batch.inspect_recurrent_state();
        const auto verified = batch.verify(input, {}, true);
        require(batch.inspect_recurrent_state() == committed &&
                    batch.position() == history,
                "verify modified committed GDN/conv");
        (void)batch.commit_prefix(accepted);
        for (U32 r = 0; r < accepted; ++r) {
          auto step = solo.run(std::span(input).subspan(r, 1), {}, true);
          equal_row(verified, step, r, cfg.hidden_size, cfg.vocab_size);
        }
        require(batch.position() == solo.position() &&
                    batch.inspect_recurrent_state() ==
                        solo.inspect_recurrent_state(),
                "accepted-prefix Replay FP32/conv bit mismatch");
        const auto next = tokens(1, history + accepted);
        const auto a = batch.run(next, {}, true), b = solo.run(next, {}, true);
        require(a.logits == b.logits && a.hidden == b.hidden &&
                    batch.inspect_recurrent_state() ==
                        solo.inspect_recurrent_state(),
                "Replay continuation differs");
        ++prefix_cases;
      }
      batch.reset();
      if (history)
        (void)batch.run(prompt);
      const auto before = batch.inspect_recurrent_state();
      (void)batch.verify(input);
      batch.abort_verify();
      require(before == batch.inspect_recurrent_state() &&
                  batch.position() == history,
              "abort polluted GDN/conv");
      ++abort_cases;
    }
  batch.reset();
  solo.reset();
  (void)batch.run(tokens(33));
  (void)solo.run(tokens(33));
  for (U32 round = 0; round < 128; ++round) {
    const U32 width = round % 8 + 1, accepted = round % (width + 1);
    auto input = tokens(width, batch.position());
    (void)batch.verify(input);
    (void)batch.commit_prefix(accepted);
    for (U32 r = 0; r < accepted; ++r)
      (void)solo.run(std::span(input).subspan(r, 1));
    const auto next = tokens(1, batch.position());
    auto a = batch.run(next, {}, true), b = solo.run(next, {}, true);
    require(a.logits == b.logits &&
                batch.inspect_recurrent_state() ==
                    solo.inspect_recurrent_state(),
            "long Replay state drift");
    ++long_steps;
    finite_state(batch.inspect_recurrent_state(), cfg);
  }
  return {{"model", name},
          {"width_cases", width_cases},
          {"accepted_prefix_cases", prefix_cases},
          {"abort_cases", abort_cases},
          {"long_replay_rounds", long_steps},
          {"final_position", batch.position()},
          {"state_bytes", batch.inspect_recurrent_state().size()},
          {"whole_model_scope", "small control target"},
          {"passed", true}};
}

// ============================================================================
// Stage-3 Node P4a Verification & 36L Standalone Microbench:
//   - P4a-1 FP32 (`_p4`): 128 B-padded done_buf & rec_scratch, float4 prefetch,
//     <= 1 BF16 ULP vs unfused ref, 0-ULP history, 100-iter ICB 0-deadlock.
//   - P4a-2 IEEE FP16 (`_f16state`): memory plan 2.0x reduction (BF16 rejected),
//     T=1 decode, decay=0.998 non-stagnation, speculative verify+replay 0-ULP
//     consistency, T>1 tb8/scalar, and C=64 NAX chunked prefill (dv16/dv32/dv64).
//   - 36L DRAM-bound ICB microbench (`old s4/s8` vs `p4 s4/s8` vs `f16state s4/s8`).
// ============================================================================
Json run_p4a_verification(const std::filesystem::path &libs) {
  auto ctx = MetalContext::create();
  ctx.register_library(
      {.key = "p4a.gdn_layer", .path = libs / "omlx_m5_gdn_layer.metallib"});
  const bool icb_ok = ctx.capabilities().profile.compute_icb_eligible;
  const char *sv_env = std::getenv("MTL_SHADER_VALIDATION");
  const bool shader_val = sv_env != nullptr && std::string_view(sv_env) != "0" &&
                          !std::string_view(sv_env).empty();
  const U64 sram_scale = shader_val ? 2ULL : 1ULL;

  // 1. Memory plan & env helper tests (`fp32` default, `bf16` rejected, `fp16` 2.0x smaller)
  {
    QwenModelConfig q4_cfg{};
    q4_cfg.num_hidden_layers = 4;
    q4_cfg.layer_types = {LayerType::linear_attention,
                          LayerType::linear_attention,
                          LayerType::linear_attention,
                          LayerType::full_attention};
    q4_cfg.hidden_size = 2560;
    q4_cfg.intermediate_size = 640;
    q4_cfg.vocab_size = 248320;
    q4_cfg.num_attention_heads = 24;
    q4_cfg.num_key_value_heads = 2;
    q4_cfg.head_dim = 256;
    q4_cfg.linear_num_key_heads = 16;
    q4_cfg.linear_num_value_heads = 48;
    q4_cfg.linear_key_head_dim = 128;
    q4_cfg.linear_value_head_dim = 128;
    q4_cfg.linear_conv_kernel_dim = 4;
    q4_cfg.num_experts = 512;
    q4_cfg.num_experts_per_token = 10;
    q4_cfg.shared_expert_intermediate_size = 640;

    auto find_buf_bytes = [](const QwenForwardMemoryPlan &p,
                             std::string_view name) -> U64 {
      for (const auto &b : p.buffers) {
        if (b.name == name)
          return b.bytes;
      }
      throw std::runtime_error("missing buffer in memory plan: " +
                               std::string(name));
    };

    {
      ScopedEnv env("OMLX_M5_GDN_STATE_DTYPE", nullptr);
      require(!gdn_state_fp16_enabled(), "default GDN state dtype must be fp32");
      const auto p32 = plan_qwen_forward_memory(q4_cfg, 2048, 0, false, true,
                                                true, false, false, false, 0,
                                                64);
      require(find_buf_bytes(p32, "state.0.0") == 48ULL * 128ULL * 128ULL * 4ULL,
              "default state.0.0 must be 3.00 MiB (FP32)");
    }
    {
      // BF16 is strictly banned and must stay FP32!
      ScopedEnv env("OMLX_M5_GDN_STATE_DTYPE", "bf16");
      require(!gdn_state_fp16_enabled(), "BF16 GDN state must be rejected");
      const auto p_bf = plan_qwen_forward_memory(q4_cfg, 2048, 0, false, true,
                                                 true, false, false, false, 0,
                                                 64);
      require(find_buf_bytes(p_bf, "state.0.0") == 48ULL * 128ULL * 128ULL * 4ULL,
              "bf16 env must fall back to FP32 state.0.0");
    }
    {
      ScopedEnv env("OMLX_M5_GDN_STATE_DTYPE", "fp16");
      require(gdn_state_fp16_enabled(), "fp16 GDN state must be enabled");
      const auto p16 = plan_qwen_forward_memory(q4_cfg, 2048, 0, false, true,
                                                true, false, false, false, 0,
                                                64);
      require(find_buf_bytes(p16, "state.0.0") == 48ULL * 128ULL * 128ULL * 2ULL,
              "fp16 state.0.0 must be 1.50 MiB (2 B/elem)");
    }
  }

  // Exact Qwen3.8-Flash-Next GDN dimensions:
  constexpr U32 kh = 16U;
  constexpr U32 hv = 48U;
  constexpr U32 kd = 128U;
  constexpr U32 vd = 128U;
  constexpr U32 gv = hv * vd;                 // 6,144
  constexpr U32 conv = 2U * kh * kd + gv;     // 10,240
  constexpr U32 state_elems = gv * kd;        // 786,432 (3.00 MiB FP32 / 1.50 MiB FP16)
  constexpr U64 done_p4_bytes = (hv + kh) * 128ULL; // 8,192 B (128 B/head)
  constexpr U64 rec_p4_bytes = U64(hv) * 8ULL * 128ULL; // 49,152 B (128 B/slice)

  std::uint32_t rng = 0x51A7E4A1U;
  std::vector<std::uint16_t> qkv_h(conv), cw_h(conv * 4U), hist_h(3U * conv),
      a_h(hv), b_h(hv), alog_h(hv), dt_h(hv), z_h(gv), nw_h(vd);
  std::vector<float> state_f32(state_elems);
  std::vector<std::uint16_t> state_f16_bits(state_elems);
  for (auto &v : qkv_h) v = float_to_bf16_bits(rand_f32(rng, 0.8f));
  for (auto &v : cw_h) v = float_to_bf16_bits(rand_f32(rng, 0.4f));
  for (auto &v : hist_h) v = float_to_bf16_bits(rand_f32(rng, 0.8f));
  for (auto &v : a_h) v = float_to_bf16_bits(rand_f32(rng, 0.5f) - 1.5f);
  for (auto &v : b_h) v = float_to_bf16_bits(rand_f32(rng, 1.0f));
  for (auto &v : alog_h) v = float_to_bf16_bits(rand_f32(rng, 0.5f) - 1.0f);
  for (auto &v : dt_h) v = float_to_bf16_bits(rand_f32(rng, 0.4f));
  for (auto &v : z_h) v = float_to_bf16_bits(rand_f32(rng, 1.2f));
  for (auto &v : nw_h) v = float_to_bf16_bits(0.5f + std::abs(rand_f32(rng, 0.5f)));
  for (std::size_t i = 0; i < state_elems; ++i) {
    const float f = rand_f32(rng, 0.6f);
    state_f32[i] = f;
    state_f16_bits[i] = float_to_f16_bits(f);
  }

  auto qkv_b = ctx.upload(std::as_bytes(std::span(qkv_h)));
  auto cw_b = ctx.upload(std::as_bytes(std::span(cw_h)));
  auto a_b = ctx.upload(std::as_bytes(std::span(a_h)));
  auto b_b = ctx.upload(std::as_bytes(std::span(b_h)));
  auto alog_b = ctx.upload(std::as_bytes(std::span(alog_h)));
  auto dt_b = ctx.upload(std::as_bytes(std::span(dt_h)));
  auto z_b = ctx.upload(std::as_bytes(std::span(z_h)));
  auto nw_b = ctx.upload(std::as_bytes(std::span(nw_h)));

  auto hist_ref_b = ctx.make_buffer(hist_h.size() * 2ULL);
  auto hist_opt_b = ctx.make_buffer(hist_h.size() * 2ULL);
  auto st_ref_b = ctx.make_buffer(state_f32.size() * 4ULL);
  auto st_opt_b = ctx.make_buffer(state_f32.size() * 4ULL);
  auto st_f16_b = ctx.make_buffer(state_f16_bits.size() * 2ULL);
  auto conv_ref_b = ctx.make_buffer(conv * 2ULL);
  auto rec_ref_b = ctx.make_buffer(gv * 2ULL);
  auto out_ref_b = ctx.make_buffer(gv * 2ULL);
  auto out_opt_b = ctx.make_buffer(gv * 2ULL);
  auto out_f16_ref_b = ctx.make_buffer(8ULL * gv * 2ULL);
  auto out_f16_opt_b = ctx.make_buffer(8ULL * gv * 2ULL);
  auto rec_p4_b = ctx.make_buffer(rec_p4_bytes);
  auto done_p4_b = ctx.make_buffer(done_p4_bytes);

  const auto p8_t1 = words({kh, hv, kd, vd, conv, 4U, 1U, word(1.0e-6f)});
  const auto p8_t0 = words({kh, hv, kd, vd, conv, 4U, 0U, word(1.0e-6f)});

  // Helper to run unfused FP32 reference for T=1 (BF16 or F16 out, sigmoid or silu)
  auto run_unfused_ref = [&](bool sig_gate, bool out_f16, int steps,
                             const std::vector<float> &init_st) {
    hist_ref_b.write(std::as_bytes(std::span(hist_h)));
    st_ref_b.write(std::as_bytes(std::span(init_st)));
    if (out_f16) {
      out_f16_ref_b.zero();
    }
    Encoder e(ctx, libs, 1U,
              std::string("p4a.ref.") + (sig_gate ? "sig." : "silu.") +
                  (out_f16 ? "f16" : "bf16"));
    auto &dc = e.emit("gdn_layer", "omlx_m5_qwen4_gdn_conv_silu",
                      {.width = conv}, {.width = 128U},
                      {{&qkv_b, 0, qkv_b.size()},
                       {&cw_b, 0, cw_b.size()},
                       {&hist_ref_b, 0, hist_ref_b.size()},
                       {&conv_ref_b, 0, conv_ref_b.size()}});
    e.dynamic(dc, 4, p8_t1);
    auto &dr = e.emit("gdn_layer", "omlx_m5_qwen4_gdn_recurrent",
                      {.width = 32U, .height = gv}, {.width = 32U},
                      {{&conv_ref_b, 0, conv_ref_b.size()},
                       {&a_b, 0, a_b.size()},
                       {&b_b, 0, b_b.size()},
                       {&alog_b, 0, alog_b.size()},
                       {&dt_b, 0, dt_b.size()},
                       {&st_ref_b, 0, st_ref_b.size()},
                       {&rec_ref_b, 0, rec_ref_b.size()}});
    e.dynamic(dr, 7, p8_t1);
    if (out_f16) {
      auto &dn = e.emit("gdn_layer",
                        sig_gate ? "omlx_m5_qwen4_gdn_norm_gate_f16"
                                 : "omlx_m5_gdn_norm_gate_f16",
                        {.width = 32U, .height = 8ULL * hv}, {.width = 32U},
                        {{&rec_ref_b, 0, rec_ref_b.size()},
                         {&z_b, 0, z_b.size()},
                         {&nw_b, 0, nw_b.size()},
                         {&out_f16_ref_b, 0, out_f16_ref_b.size()}});
      e.dynamic(dn, 4, p8_t1);
    } else {
      auto &dn = e.emit("gdn_layer",
                        sig_gate ? "omlx_m5_qwen4_gdn_norm_gate"
                                 : "omlx_m5_gdn_norm_gate",
                        {.width = 32U, .height = hv}, {.width = 32U},
                        {{&rec_ref_b, 0, rec_ref_b.size()},
                         {&z_b, 0, z_b.size()},
                         {&nw_b, 0, nw_b.size()},
                         {&out_ref_b, 0, out_ref_b.size()}});
      e.dynamic(dn, 4, p8_t1);
    }
    auto prof = e.finish(false);
    const std::array calls{MetalCommandInvocation{
        .plan = &prof.plan,
        .bindings = prof.bindings,
        .parameters = &prof.parameters}};
    for (int s = 0; s < steps; ++s) {
      (void)ctx.execute_batch(calls);
    }
  };

  // 2. P4a-1 FP32 verification across ALL 12 `_p4` kernels (s1/s4/s8 x sig/silu x bf16/f16)
  Json pso_stats = Json::object();
  U32 p4a1_max_ulp_all = 0U;
  double p4a1_max_state_diff = 0.0;
  for (bool sig_gate : {true, false}) {
    for (bool out_f16 : {false, true}) {
      run_unfused_ref(sig_gate, out_f16, 1, state_f32);
      const auto ref_out =
          out_f16 ? read_u16_buf(out_f16_ref_b, 8ULL * gv)
                  : read_u16_buf(out_ref_b, gv);
      const auto ref_st = read_f32_buf(st_ref_b, state_elems);
      const auto ref_hist = read_u16_buf(hist_ref_b, hist_h.size());

      for (const U32 slices : {1U, 4U, 8U}) {
        const U32 thr = (slices == 1U) ? 512U : 128U;
        std::string fn = "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace";
        if (!sig_gate) fn += "_silu";
        fn += "_s" + std::to_string(slices);
        if (out_f16) fn += "_f16";
        fn += "_p4";

        const auto info = ctx.warmup_pipeline(
            {.key = "p4a.pso." + fn,
             .library_key = "p4a.gdn_layer",
             .function_name = fn,
             .variant = "test",
             .support_indirect_command_buffers = icb_ok});
        require(info.max_threads_per_threadgroup >= thr,
                fn + ": maxT below required threadgroup width");
        require(info.static_threadgroup_memory_bytes <=
                    (slices == 1U ? 2560ULL : 1536ULL) * sram_scale,
                fn + ": static TG SRAM exceeded cap");
        if (sig_gate && !out_f16) {
          pso_stats[fn] = {
              {"maxT", info.max_threads_per_threadgroup},
              {"sram_bytes", info.static_threadgroup_memory_bytes}};
        }

        for (bool use_icb : {false, true}) {
          hist_opt_b.write(std::as_bytes(std::span(hist_h)));
          st_opt_b.write(std::as_bytes(std::span(state_f32)));
          done_p4_b.zero();
          auto &dst_b = out_f16 ? out_f16_opt_b : out_opt_b;
          std::vector<std::uint16_t> poison(out_f16 ? (8ULL * gv) : gv, 0x5A5AU);
          dst_b.write(std::as_bytes(std::span(poison)));

          Encoder e(ctx, libs, 1U,
                    "p4a.run." + fn + (use_icb ? ".icb" : ".dir"));
          auto &d = e.emit(
              "gdn_layer", fn,
              {.width = U64(slices) * U64(thr), .height = hv}, {.width = thr},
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
               {&dst_b, 0, dst_b.size()},
               {&rec_p4_b, 0, rec_p4_b.size()},
               {&done_p4_b, 0, done_p4_b.size()}});
          e.dynamic(d, 13, p8_t1, 6U);
          auto prof = e.finish(use_icb);
          require(prof.plan.dispatch_count() == 1U, fn + ": must be 1 dispatch");
          if (use_icb && prof.icb.has_value()) {
            (void)ctx.replay_icb(*prof.icb);
          } else {
            const std::array calls{MetalCommandInvocation{
                .plan = &prof.plan,
                .bindings = prof.bindings,
                .parameters = &prof.parameters}};
            (void)ctx.execute_batch(calls);
          }

          const auto got_out =
              read_u16_buf(dst_b, out_f16 ? (8ULL * gv) : gv);
          U32 max_ulp = 0U;
          for (std::size_t i = 0; i < ref_out.size(); ++i) {
            if (out_f16 && i >= gv) {
              require(got_out[i] == 0U, fn + ": F16 pad row not zeroed");
            } else if (out_f16) {
              const std::uint16_t g_bf =
                  float_to_bf16_bits(f16_bits_to_float(got_out[i]));
              const std::uint16_t r_bf =
                  float_to_bf16_bits(f16_bits_to_float(ref_out[i]));
              max_ulp = std::max(max_ulp, u16_ulp_diff(g_bf, r_bf));
            } else {
              max_ulp = std::max(max_ulp, u16_ulp_diff(got_out[i], ref_out[i]));
            }
          }
          require(max_ulp <= 1U,
                  fn + ": output BF16 ULP exceeded bound (" +
                      std::to_string(max_ulp) + ")");
          p4a1_max_ulp_all = std::max(p4a1_max_ulp_all, max_ulp);
          const auto got_st = read_f32_buf(st_opt_b, state_elems);
          const double st_diff = max_abs_diff_f32(got_st, ref_st);
          require(st_diff < 1e-5, fn + ": FP32 state diff too large");
          p4a1_max_state_diff = std::max(p4a1_max_state_diff, st_diff);
          require(read_u16_buf(hist_opt_b, hist_h.size()) == ref_hist,
                  fn + ": in-place history 0-ULP mismatch");
          for (const std::byte bv : done_p4_b.read(0, done_p4_bytes)) {
            require(bv == std::byte{0}, fn + ": left non-zero done_buf");
          }
        }
      }
    }
  }

  // Verify tokens==0 early-exit on F16 pad-row zeroing (`s4_f16_p4` & `s8_f16_f16state`)
  for (const auto &[slices, fn, f16_st] :
       std::array<std::tuple<U32, const char *, bool>, 2>{{
           {4U, "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s4_f16_p4", false},
           {8U, "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s8_f16_f16state", true},
       }}) {
    std::vector<std::uint16_t> poison(8ULL * gv, 0x5A5AU);
    out_f16_opt_b.write(std::as_bytes(std::span(poison)));
    done_p4_b.zero();
    auto &sb = f16_st ? st_f16_b : st_opt_b;
    Encoder e(ctx, libs, 1U, std::string("p4a.t0.") + fn);
    auto &d = e.emit("gdn_layer", fn,
                     {.width = U64(slices) * 128ULL, .height = hv},
                     {.width = 128U},
                     {{&qkv_b, 0, qkv_b.size()},
                      {&cw_b, 0, cw_b.size()},
                      {&hist_opt_b, 0, hist_opt_b.size()},
                      {&a_b, 0, a_b.size()},
                      {&b_b, 0, b_b.size()},
                      {&alog_b, 0, alog_b.size()},
                      {&dt_b, 0, dt_b.size()},
                      {&sb, 0, sb.size()},
                      {&z_b, 0, z_b.size()},
                      {&nw_b, 0, nw_b.size()},
                      {&out_f16_opt_b, 0, out_f16_opt_b.size()},
                      {&rec_p4_b, 0, rec_p4_b.size()},
                      {&done_p4_b, 0, done_p4_b.size()}});
    e.dynamic(d, 13, p8_t0, 6U);
    auto prof = e.finish(false);
    const std::array calls{MetalCommandInvocation{
        .plan = &prof.plan,
        .bindings = prof.bindings,
        .parameters = &prof.parameters}};
    (void)ctx.execute_batch(calls);
    for (const auto v : read_u16_buf(out_f16_opt_b, 8ULL * gv)) {
      require(v == 0U, std::string(fn) + ": tokens==0 did not zero F16 output");
    }
  }

  // 3. 100-iteration ICB stress test (`0`-deadlock, self-resetting `done_buf == 0`)
  run_unfused_ref(true, false, 100, state_f32);
  const auto ref100_out = read_u16_buf(out_ref_b, gv);
  const auto ref100_st = read_f32_buf(st_ref_b, state_elems);
  const auto ref100_hist = read_u16_buf(hist_ref_b, hist_h.size());
  U32 stress100_max_ulp = 0U;
  for (const auto &[slices, fn] : std::array<std::pair<U32, const char *>, 2>{{
           {4U, "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s4_p4"},
           {8U, "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s8_p4"},
       }}) {
    hist_opt_b.write(std::as_bytes(std::span(hist_h)));
    st_opt_b.write(std::as_bytes(std::span(state_f32)));
    done_p4_b.zero();
    Encoder e(ctx, libs, 1U, std::string("p4a.stress100.") + fn);
    auto &d = e.emit("gdn_layer", fn,
                     {.width = U64(slices) * 128ULL, .height = hv},
                     {.width = 128U},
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
                      {&rec_p4_b, 0, rec_p4_b.size()},
                      {&done_p4_b, 0, done_p4_b.size()}});
    e.dynamic(d, 13, p8_t1, 6U);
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
    const auto got100_out = read_u16_buf(out_opt_b, gv);
    for (std::size_t i = 0; i < gv; ++i) {
      stress100_max_ulp =
          std::max(stress100_max_ulp, u16_ulp_diff(got100_out[i], ref100_out[i]));
    }
    require(stress100_max_ulp <= 1U,
            std::string(fn) + ": 100-iter ICB output ULP > 1");
    require(max_abs_diff_f32(read_f32_buf(st_opt_b, state_elems), ref100_st) < 1e-4,
            std::string(fn) + ": 100-iter ICB state drift");
    require(read_u16_buf(hist_opt_b, hist_h.size()) == ref100_hist,
            std::string(fn) + ": 100-iter ICB history mismatch");
    for (const std::byte bv : done_p4_b.read(0, done_p4_bytes)) {
      require(bv == std::byte{0},
              std::string(fn) + ": 100-iter ICB left non-zero done_buf");
    }
  }

  // 4. P4a-2 IEEE FP16 State: T=1 decode (s1 == s4 == s8 bit-exact, vs FP32 ref)
  run_unfused_ref(true, false, 1, state_f32);
  const auto ref1_out_bf16 = read_u16_buf(out_ref_b, gv);
  const auto ref1_st_f32 = read_f32_buf(st_ref_b, state_elems);
  const auto ref1_hist = read_u16_buf(hist_ref_b, hist_h.size());
  std::vector<float> ref1_out_f32(gv);
  for (std::size_t i = 0; i < gv; ++i)
    ref1_out_f32[i] = bf16_bits_to_float(ref1_out_bf16[i]);

  std::vector<std::uint16_t> f16_s1_out, f16_s1_st_bits;
  double f16_t1_state_max_diff = 0.0;
  double f16_t1_out_cos = 0.0;
  for (const U32 slices : {1U, 4U, 8U}) {
    const U32 thr = (slices == 1U) ? 512U : 128U;
    const std::string fn =
        "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s" +
        std::to_string(slices) + "_f16state";
    const auto info = ctx.warmup_pipeline(
        {.key = "p4a.pso." + fn,
         .library_key = "p4a.gdn_layer",
         .function_name = fn,
         .variant = "test",
         .support_indirect_command_buffers = icb_ok});
    pso_stats[fn] = {{"maxT", info.max_threads_per_threadgroup},
                     {"sram_bytes", info.static_threadgroup_memory_bytes}};
    hist_opt_b.write(std::as_bytes(std::span(hist_h)));
    st_f16_b.write(std::as_bytes(std::span(state_f16_bits)));
    done_p4_b.zero();
    Encoder e(ctx, libs, 1U, "p4a.f16." + fn);
    auto &d = e.emit("gdn_layer", fn,
                     {.width = U64(slices) * U64(thr), .height = hv},
                     {.width = thr},
                     {{&qkv_b, 0, qkv_b.size()},
                      {&cw_b, 0, cw_b.size()},
                      {&hist_opt_b, 0, hist_opt_b.size()},
                      {&a_b, 0, a_b.size()},
                      {&b_b, 0, b_b.size()},
                      {&alog_b, 0, alog_b.size()},
                      {&dt_b, 0, dt_b.size()},
                      {&st_f16_b, 0, st_f16_b.size()},
                      {&z_b, 0, z_b.size()},
                      {&nw_b, 0, nw_b.size()},
                      {&out_opt_b, 0, out_opt_b.size()},
                      {&rec_p4_b, 0, rec_p4_b.size()},
                      {&done_p4_b, 0, done_p4_b.size()}});
    e.dynamic(d, 13, p8_t1, 6U);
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
    const auto got_out_u16 = read_u16_buf(out_opt_b, gv);
    const auto got_st_u16 = read_u16_buf(st_f16_b, state_elems);
    const auto got_st_f32 = read_f16_as_f32_buf(st_f16_b, state_elems);
    std::vector<float> got_out_f32(gv);
    for (std::size_t i = 0; i < gv; ++i)
      got_out_f32[i] = bf16_bits_to_float(got_out_u16[i]);

    if (slices == 1U) {
      f16_s1_out = got_out_u16;
      f16_s1_st_bits = got_st_u16;
    } else {
      require(got_out_u16 == f16_s1_out,
              fn + ": output must be 0-ULP bit-identical to s1_f16state");
      require(got_st_u16 == f16_s1_st_bits,
              fn + ": FP16 state must be 0-ULP bit-identical to s1_f16state");
    }
    f16_t1_state_max_diff =
        std::max(f16_t1_state_max_diff, max_abs_diff_f32(got_st_f32, ref1_st_f32));
    f16_t1_out_cos = cosine_f32(got_out_f32, ref1_out_f32);
    require(f16_t1_state_max_diff < 5e-3,
            fn + ": FP16 state diverged from FP32 ref");
    require(f16_t1_out_cos > 0.99999,
            fn + ": FP16 output cosine below 0.99999");
    require(read_u16_buf(hist_opt_b, hist_h.size()) == ref1_hist,
            fn + ": history mismatch");
    for (const std::byte bv : done_p4_b.read(0, done_p4_bytes)) {
      require(bv == std::byte{0}, fn + ": non-zero done_buf");
    }
  }

  // 5. IEEE FP16 Decay Non-Stagnation Test (`decay = 0.998`, where BF16 freezes!):
  // 16 steps with v=0, beta=0 (pure decay) -> s_final should be ~1.0 * 0.998^16 = 0.96847
  // (BF16 would stay frozen at 1.00000 forever!).
  {
    std::vector<std::uint16_t> one_f16(state_elems, float_to_f16_bits(1.0f));
    std::vector<std::uint16_t> zero_conv(conv, 0U);
    // decay = exp(-exp(a_log) * softplus(a + dt)) = 0.998 -> -ln(0.998) = 0.002002
    // Choose a_log = ln(0.002002) = -6.2136, a + dt = softplus^-1(1.0) = ln(e - 1) = 0.54132
    std::vector<std::uint16_t> alog_d(hv, float_to_bf16_bits(-6.2136f));
    std::vector<std::uint16_t> a_d(hv, float_to_bf16_bits(0.54132f));
    std::vector<std::uint16_t> dt_d(hv, float_to_bf16_bits(0.0f));
    std::vector<std::uint16_t> b_d(hv, float_to_bf16_bits(-20.0f)); // beta ~ 0
    auto zc_b = ctx.upload(std::as_bytes(std::span(zero_conv)));
    auto ad_b = ctx.upload(std::as_bytes(std::span(a_d)));
    auto bd_b = ctx.upload(std::as_bytes(std::span(b_d)));
    auto ald_b = ctx.upload(std::as_bytes(std::span(alog_d)));
    auto dtd_b = ctx.upload(std::as_bytes(std::span(dt_d)));
    st_f16_b.write(std::as_bytes(std::span(one_f16)));
    Encoder e(ctx, libs, 1U, "p4a.f16.decay_nonstagnation");
    auto &dr = e.emit("gdn_layer", "omlx_m5_qwen4_gdn_recurrent_f16state",
                      {.width = 32U, .height = gv}, {.width = 32U},
                      {{&zc_b, 0, zc_b.size()},
                       {&ad_b, 0, ad_b.size()},
                       {&bd_b, 0, bd_b.size()},
                       {&ald_b, 0, ald_b.size()},
                       {&dtd_b, 0, dtd_b.size()},
                       {&st_f16_b, 0, st_f16_b.size()},
                       {&rec_ref_b, 0, rec_ref_b.size()}});
    e.dynamic(dr, 7, p8_t1);
    auto prof = e.finish(false);
    const std::array calls{MetalCommandInvocation{
        .plan = &prof.plan,
        .bindings = prof.bindings,
        .parameters = &prof.parameters}};
    for (int step = 0; step < 16; ++step) {
      (void)ctx.execute_batch(calls);
    }
    const auto decayed = read_f16_as_f32_buf(st_f16_b, 128);
    const float expected_decay16 = std::pow(0.998f, 16.0f); // ~0.9685
    require(decayed[0] < 0.975f &&
                std::abs(decayed[0] - expected_decay16) < 5e-3f,
            "IEEE FP16 state failed decay non-stagnation test (got " +
                std::to_string(decayed[0]) + ")");
  }

  // 6. P4a-2 Speculative Verify + Replay Rollback Parity (`W = 4`, `accepted = 0..4`):
  // Verify `emit_gdn_recurrent_verify` (auto-detects FP16!) + `replay_prefix_f16state`
  // + `replay_prefix_commit_history_f16state` are 0-ULP bit-exact vs `gdn_recurrent_f16state`
  // and `gdn_recurrent_tb8_f16state`!
  {
    constexpr U32 W = 4U;
    std::vector<std::uint16_t> qkv_w(W * conv), a_w(W * hv), b_w(W * hv);
    for (auto &v : qkv_w) v = float_to_bf16_bits(rand_f32(rng, 0.7f));
    for (auto &v : a_w) v = float_to_bf16_bits(rand_f32(rng, 0.5f) - 1.5f);
    for (auto &v : b_w) v = float_to_bf16_bits(rand_f32(rng, 0.9f));
    auto qkv_w_b = ctx.upload(std::as_bytes(std::span(qkv_w)));
    auto a_w_b = ctx.upload(std::as_bytes(std::span(a_w)));
    auto b_w_b = ctx.upload(std::as_bytes(std::span(b_w)));
    auto conv_w_b = ctx.make_buffer(W * conv * 2ULL);
    auto rqkv_w_b = ctx.make_buffer(W * conv * 2ULL);
    auto rec_ver_b = ctx.make_buffer(W * gv * 2ULL);
    auto rec_fwd_b = ctx.make_buffer(W * gv * 2ULL);
    auto rkeys_b = ctx.make_buffer(W * kh * kd * 4ULL);
    auto rdec_b = ctx.make_buffer(W * hv * 4ULL);
    auto rdel_b = ctx.make_buffer(W * gv * 4ULL);
    auto st_ver_b = ctx.make_buffer(state_elems * 2ULL);
    auto st_fwd_b = ctx.make_buffer(state_elems * 2ULL);
    auto hist_ver_b = ctx.make_buffer(hist_h.size() * 2ULL);
    auto hist_fwd_b = ctx.make_buffer(hist_h.size() * 2ULL);

    const auto p_w = words({kh, hv, kd, vd, conv, 4U, W, word(1.0e-6f)});
    hist_ver_b.write(std::as_bytes(std::span(hist_h)));
    st_ver_b.write(std::as_bytes(std::span(state_f16_bits)));

    // Run verify (conv_silu_verify_save + emit_gdn_recurrent_verify auto-FP16)
    {
      Encoder e(ctx, libs, W, "p4a.f16.verify_w4");
      auto &cv = e.emit("gdn_layer",
                        "omlx_m5_qwen4_gdn_conv_silu_vec4_t8_verify_save",
                        {.width = (conv + 3U) / 4U, .height = (W + 7U) / 8U},
                        {.width = 64U, .height = 2U},
                        {{&qkv_w_b, 0, qkv_w_b.size()},
                         {&cw_b, 0, cw_b.size()},
                         {&hist_ver_b, 0, hist_ver_b.size()},
                         {&conv_w_b, 0, conv_w_b.size()},
                         {&rqkv_w_b, 0, rqkv_w_b.size()}});
      e.dynamic(cv, 5, p_w, 6U);
      emit_gdn_recurrent_verify(
          e, gv, kd, vd, {&conv_w_b, 0, conv_w_b.size()},
          {&a_w_b, 0, a_w_b.size()}, {&b_w_b, 0, b_w_b.size()},
          {&alog_b, 0, alog_b.size()}, {&dt_b, 0, dt_b.size()},
          {&st_ver_b, 0, st_ver_b.size()}, {&rec_ver_b, 0, rec_ver_b.size()},
          {&rkeys_b, 0, rkeys_b.size()}, {&rdec_b, 0, rdec_b.size()},
          {&rdel_b, 0, rdel_b.size()}, p_w, /*qwen4_l2=*/true);
      auto prof = e.finish(false);
      const std::array calls{MetalCommandInvocation{
          .plan = &prof.plan,
          .bindings = prof.bindings,
          .parameters = &prof.parameters}};
      (void)ctx.execute_batch(calls);
    }
    // Verify must NOT mutate committed FP16 state0 or conv history!
    require(read_u16_buf(st_ver_b, state_elems) == state_f16_bits,
            "FP16 verify modified committed state0");
    require(read_u16_buf(hist_ver_b, hist_h.size()) == hist_h,
            "FP16 verify modified committed history");

    const auto ver_rec = read_u16_buf(rec_ver_b, W * gv);
    // Test commit_prefix for accepted = 0..4 using BOTH replay kernels vs forward!
    for (U32 acc = 0U; acc <= W; ++acc) {
      const auto p_acc = words({kh, hv, kd, vd, conv, 4U, acc, word(1.0e-6f)});
      hist_fwd_b.write(std::as_bytes(std::span(hist_h)));
      st_fwd_b.write(std::as_bytes(std::span(state_f16_bits)));
      if (acc > 0U) {
        Encoder ef(ctx, libs, acc, "p4a.f16.fwd_acc" + std::to_string(acc));
        emit_gdn_conv_silu(ef, acc, conv, {&qkv_w_b, 0, qkv_w_b.size()},
                           {&cw_b, 0, cw_b.size()},
                           {&hist_fwd_b, 0, hist_fwd_b.size()},
                           {&conv_w_b, 0, conv_w_b.size()}, p_acc, true, true);
        // Use tb8 when acc == 4 (tb8_min_tokens=4) and scalar when acc < 4!
        emit_gdn_recurrent_forward(
            ef, acc, gv, kd, vd, {&conv_w_b, 0, conv_w_b.size()},
            {&a_w_b, 0, a_w_b.size()}, {&b_w_b, 0, b_w_b.size()},
            {&alog_b, 0, alog_b.size()}, {&dt_b, 0, dt_b.size()},
            {&st_fwd_b, 0, st_fwd_b.size()}, {&rec_fwd_b, 0, rec_fwd_b.size()},
            p_acc, /*tb8_min_tokens=*/4U, {}, false, kh, hv, true, 80U,
            /*qwen4_l2=*/true);
        auto prof = ef.finish(false);
        const std::array calls{MetalCommandInvocation{
            .plan = &prof.plan,
            .bindings = prof.bindings,
            .parameters = &prof.parameters}};
        (void)ctx.execute_batch(calls);
        const auto fwd_rec = read_u16_buf(rec_fwd_b, acc * gv);
        require(std::equal(fwd_rec.begin(), fwd_rec.end(), ver_rec.begin()),
                "FP16 verify vs forward recurrent mismatch at acc=" +
                    std::to_string(acc));
      }
      const auto exp_st_u16 = read_u16_buf(st_fwd_b, state_elems);
      const auto exp_hist_u16 = read_u16_buf(hist_fwd_b, hist_h.size());

      // (a) Fused `omlx_m5_gdn_replay_prefix_commit_history_f16state`
      st_ver_b.write(std::as_bytes(std::span(state_f16_bits)));
      hist_ver_b.write(std::as_bytes(std::span(hist_h)));
      {
        const U64 state_tgs = (U64(gv) * (kd >> 2U) + 127ULL) >> 7ULL;
        const U64 hist_tgs = (U64(conv >> 2U) + 127ULL) >> 7ULL;
        Encoder er(ctx, libs, acc, "p4a.f16.replay_fused_" + std::to_string(acc));
        auto &d = er.emit("gdn_layer",
                          "omlx_m5_gdn_replay_prefix_commit_history_f16state",
                          {.width = (state_tgs + hist_tgs) * 128ULL},
                          {.width = 128U},
                          {{&st_ver_b, 0, st_ver_b.size()},
                           {&rkeys_b, 0, rkeys_b.size()},
                           {&rdec_b, 0, rdec_b.size()},
                           {&rdel_b, 0, rdel_b.size()},
                           {&hist_ver_b, 0, hist_ver_b.size()},
                           {&rqkv_w_b, 0, rqkv_w_b.size()}});
        er.dynamic(d, 6, p_acc, 6U);
        auto prof = er.finish(false);
        const std::array calls{MetalCommandInvocation{
            .plan = &prof.plan,
            .bindings = prof.bindings,
            .parameters = &prof.parameters}};
        (void)ctx.execute_batch(calls);
      }
      require(read_u16_buf(st_ver_b, state_elems) == exp_st_u16,
              "FP16 fused replay_prefix_commit_history state 0-ULP mismatch");
      require(read_u16_buf(hist_ver_b, hist_h.size()) == exp_hist_u16,
              "FP16 fused replay_prefix_commit_history history mismatch");

      // (b) Unfused `omlx_m5_gdn_replay_prefix_f16state`
      st_ver_b.write(std::as_bytes(std::span(state_f16_bits)));
      {
        Encoder er(ctx, libs, acc, "p4a.f16.replay_unfused_" + std::to_string(acc));
        auto &d = er.emit("gdn_layer", "omlx_m5_gdn_replay_prefix_f16state",
                          {.width = U64(gv) * kd}, {.width = 128U},
                          {{&st_ver_b, 0, st_ver_b.size()},
                           {&rkeys_b, 0, rkeys_b.size()},
                           {&rdec_b, 0, rdec_b.size()},
                           {&rdel_b, 0, rdel_b.size()}});
        er.dynamic(d, 4, p_acc, 6U);
        auto prof = er.finish(false);
        const std::array calls{MetalCommandInvocation{
            .plan = &prof.plan,
            .bindings = prof.bindings,
            .parameters = &prof.parameters}};
        (void)ctx.execute_batch(calls);
      }
      require(read_u16_buf(st_ver_b, state_elems) == exp_st_u16,
              "FP16 unfused replay_prefix state 0-ULP mismatch");
    }
  }

  // 7. P4a-2 Chunked C=64 NAX Prefill (`T = 128`, 2 chunks) across dv16/dv32/dv64!
  Json chunk_nax_f16_stats = Json::object();
  const auto nax_lib = libs / "omlx_m5_gdn_chunk_nax.metallib";
  if (std::filesystem::is_regular_file(nax_lib)) {
    constexpr U32 T_pre = 128U;
    std::vector<std::uint16_t> qkv_p(T_pre * conv), a_p(T_pre * hv),
        b_p(T_pre * hv), z_p(T_pre * gv);
    for (auto &v : qkv_p) v = float_to_bf16_bits(rand_f32(rng, 0.6f));
    for (auto &v : a_p) v = float_to_bf16_bits(rand_f32(rng, 0.4f) - 1.5f);
    for (auto &v : b_p) v = float_to_bf16_bits(rand_f32(rng, 0.8f));
    for (auto &v : z_p) v = float_to_bf16_bits(rand_f32(rng, 1.0f));
    auto qkv_p_b = ctx.upload(std::as_bytes(std::span(qkv_p)));
    auto a_p_b = ctx.upload(std::as_bytes(std::span(a_p)));
    auto b_p_b = ctx.upload(std::as_bytes(std::span(b_p)));
    auto z_p_b = ctx.upload(std::as_bytes(std::span(z_p)));
    const auto ws_lay = gdn_chunk_nax_workspace_layout(T_pre, kh, hv);
    auto chunk_ws_b = ctx.make_buffer(ws_lay.total_bytes);
    auto out_p32_b = ctx.make_buffer(U64(T_pre) * gv * 2ULL);
    auto out_p16_b = ctx.make_buffer(U64(T_pre) * gv * 2ULL);
    const auto p8_pre = words({kh, hv, kd, vd, conv, 4U, T_pre, word(1.0e-6f)});
    const auto p9_pre =
        words({kh, hv, kd, vd, conv, 4U, T_pre, word(1.0e-6f), 0U});

    for (const char *slice_mode : {"16", "32", "64"}) {
      ScopedEnv s_env("OMLX_M5_GDN_STAGE2_SLICE", slice_mode);
      // FP32 mega prefill reference
      hist_ref_b.write(std::as_bytes(std::span(hist_h)));
      st_ref_b.write(std::as_bytes(std::span(state_f32)));
      {
        Encoder e32(ctx, libs, T_pre,
                    std::string("p4a.nax.f32.") + slice_mode);
        const bool ok = try_emit_gdn_mega_prefill(
            e32, T_pre, gv, kh, hv, kd, vd, conv, {&qkv_p_b, 0, qkv_p_b.size()},
            {&cw_b, 0, cw_b.size()}, {&hist_ref_b, 0, hist_ref_b.size()},
            {&a_p_b, 0, a_p_b.size()}, {&b_p_b, 0, b_p_b.size()},
            {&alog_b, 0, alog_b.size()}, {&dt_b, 0, dt_b.size()},
            {&st_ref_b, 0, st_ref_b.size()}, {&z_p_b, 0, z_p_b.size()},
            {&nw_b, 0, nw_b.size()}, {&out_p32_b, 0, out_p32_b.size()}, false,
            {&chunk_ws_b, 0, chunk_ws_b.size()}, true, p8_pre, p9_pre, true,
            80U, {}, {}, {}, 0U, false, 1.0e-6f, {}, {}, 0U, false, false,
            false, /*qwen4_l2=*/true, /*sigmoid_gate=*/true);
        require(ok, "FP32 try_emit_gdn_mega_prefill returned false");
        auto prof = e32.finish(false);
        const std::array calls{MetalCommandInvocation{
            .plan = &prof.plan,
            .bindings = prof.bindings,
            .parameters = &prof.parameters}};
        (void)ctx.execute_batch(calls);
      }
      // FP16 mega prefill (auto-detected from st_f16_b.size() == gv * kd * 2!)
      hist_opt_b.write(std::as_bytes(std::span(hist_h)));
      st_f16_b.write(std::as_bytes(std::span(state_f16_bits)));
      {
        Encoder e16(ctx, libs, T_pre,
                    std::string("p4a.nax.f16.") + slice_mode);
        const bool ok = try_emit_gdn_mega_prefill(
            e16, T_pre, gv, kh, hv, kd, vd, conv, {&qkv_p_b, 0, qkv_p_b.size()},
            {&cw_b, 0, cw_b.size()}, {&hist_opt_b, 0, hist_opt_b.size()},
            {&a_p_b, 0, a_p_b.size()}, {&b_p_b, 0, b_p_b.size()},
            {&alog_b, 0, alog_b.size()}, {&dt_b, 0, dt_b.size()},
            {&st_f16_b, 0, st_f16_b.size()}, {&z_p_b, 0, z_p_b.size()},
            {&nw_b, 0, nw_b.size()}, {&out_p16_b, 0, out_p16_b.size()}, false,
            {&chunk_ws_b, 0, chunk_ws_b.size()}, true, p8_pre, p9_pre, true,
            80U, {}, {}, {}, 0U, false, 1.0e-6f, {}, {}, 0U, false, false,
            false, /*qwen4_l2=*/true, /*sigmoid_gate=*/true);
        require(ok, "FP16 try_emit_gdn_mega_prefill returned false");
        require(e16.profile.gdn_numeric_contract_id.find("f16_state") !=
                    std::string::npos,
                "FP16 chunk prefill contract id missing f16_state");
        auto prof = e16.finish(false);
        const std::array calls{MetalCommandInvocation{
            .plan = &prof.plan,
            .bindings = prof.bindings,
            .parameters = &prof.parameters}};
        (void)ctx.execute_batch(calls);
      }

      const auto out32_u16 = read_u16_buf(out_p32_b, U64(T_pre) * gv);
      const auto out16_u16 = read_u16_buf(out_p16_b, U64(T_pre) * gv);
      std::vector<float> o32(out32_u16.size()), o16(out16_u16.size());
      for (std::size_t i = 0; i < o32.size(); ++i) {
        o32[i] = bf16_bits_to_float(out32_u16[i]);
        o16[i] = bf16_bits_to_float(out16_u16[i]);
      }
      const auto st32_end = read_f32_buf(st_ref_b, state_elems);
      const auto st16_end = read_f16_as_f32_buf(st_f16_b, state_elems);
      const double out_cos = cosine_f32(o16, o32);
      const double st_cos = cosine_f32(st16_end, st32_end);
      const double st_diff = max_abs_diff_f32(st16_end, st32_end);
      require(out_cos > 0.9999,
              std::string("FP16 NAX prefill out cosine low on dv") + slice_mode);
      require(st_cos > 0.9999 && st_diff < 2e-2,
              std::string("FP16 NAX prefill state drift on dv") + slice_mode);
      require(read_u16_buf(hist_opt_b, hist_h.size()) ==
                  read_u16_buf(hist_ref_b, hist_h.size()),
              "FP16 NAX prefill history mismatch");
      chunk_nax_f16_stats[std::string("dv") + slice_mode] = {
          {"out_cosine", out_cos},
          {"state_cosine", st_cos},
          {"state_max_abs", st_diff}};
    }
  }

  // 8. 36L Standalone DRAM-Bound GPU Microbench (old s4/s8 vs p4 s4/s8 vs f16state s4/s8)
  Json bench36 = Json::object();
  {
    constexpr U32 kLayers = 36U;
    std::vector<MetalBuffer> st32_layers;
    std::vector<MetalBuffer> st16_layers;
    std::vector<MetalBuffer> hist_layers;
    st32_layers.reserve(kLayers);
    st16_layers.reserve(kLayers);
    hist_layers.reserve(kLayers);
    for (U32 l = 0; l < kLayers; ++l) {
      st32_layers.push_back(ctx.make_buffer(U64(state_elems) * 4ULL));
      st16_layers.push_back(ctx.make_buffer(U64(state_elems) * 2ULL));
      hist_layers.push_back(ctx.make_buffer(hist_h.size() * 2ULL));
      st32_layers.back().zero();
      st16_layers.back().zero();
      hist_layers.back().zero();
    }
    auto done_old_b = ctx.make_buffer(256ULL);
    auto rec_old_b = ctx.make_buffer(U64(gv) * 2ULL);
    done_old_b.zero();
    done_p4_b.zero();

    const int warmup = shader_val ? 1 : 5;
    const int iters = shader_val ? 3 : 20;

    struct BenchCase {
      const char *label;
      const char *fn;
      U32 slices;
      bool is_p4;
      bool is_f16;
    };
    const std::array<BenchCase, 6> cases{{
        {"old_s4_fp32", "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s4", 4U, false, false},
        {"old_s8_fp32", "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s8", 8U, false, false},
        {"p4_s4_fp32", "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s4_p4", 4U, true, false},
        {"p4_s8_fp32", "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s8_p4", 8U, true, false},
        {"p4_s4_fp16", "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s4_f16state", 4U, true, true},
        {"p4_s8_fp16", "omlx_m5_qwen4_gdn_t1_conv_recurrent_norm_gate_inplace_s8_f16state", 8U, true, true},
    }};

    using BenchProfile = decltype(std::declval<Encoder &>().finish(true));
    std::vector<BenchProfile> profiles;
    profiles.reserve(cases.size());
    for (const auto &bc : cases) {
      auto &db = bc.is_p4 ? done_p4_b : done_old_b;
      auto &rb = bc.is_p4 ? rec_p4_b : rec_old_b;
      db.zero();
      Encoder e(ctx, libs, 1U, std::string("p4a.bench36.") + bc.label);
      for (U32 l = 0; l < kLayers; ++l) {
        auto &sb = bc.is_f16 ? st16_layers[l] : st32_layers[l];
        auto &d = e.emit("gdn_layer", bc.fn,
                         {.width = U64(bc.slices) * 128ULL, .height = hv},
                         {.width = 128U},
                         {{&qkv_b, 0, qkv_b.size()},
                          {&cw_b, 0, cw_b.size()},
                          {&hist_layers[l], 0, hist_layers[l].size()},
                          {&a_b, 0, a_b.size()},
                          {&b_b, 0, b_b.size()},
                          {&alog_b, 0, alog_b.size()},
                          {&dt_b, 0, dt_b.size()},
                          {&sb, 0, sb.size()},
                          {&z_b, 0, z_b.size()},
                          {&nw_b, 0, nw_b.size()},
                          {&out_opt_b, 0, out_opt_b.size()},
                          {&rb, 0, rb.size()},
                          {&db, 0, db.size()}});
        e.dynamic(d, 13, p8_t1, 6U);
      }
      profiles.push_back(e.finish(true));
    }

    auto run_prof = [&](BenchProfile &prof) -> double {
      if (prof.icb.has_value()) {
        return ctx.replay_icb(*prof.icb).timing.gpu_ms;
      }
      const std::array calls{MetalCommandInvocation{
          .plan = &prof.plan,
          .bindings = prof.bindings,
          .parameters = &prof.parameters}};
      return ctx.execute_batch(calls).timing.gpu_ms;
    };

    std::array<std::vector<double>, 6> samples;
    for (int i = 0; i < warmup; ++i) {
      for (std::size_t ci = 0; ci < cases.size(); ++ci) {
        (void)run_prof(profiles[ci]);
      }
    }
    for (int i = 0; i < iters; ++i) {
      for (std::size_t ci = 0; ci < cases.size(); ++ci) {
        samples[ci].push_back(run_prof(profiles[ci]));
      }
    }
    for (std::size_t ci = 0; ci < cases.size(); ++ci) {
      const auto &bc = cases[ci];
      auto &s = samples[ci];
      std::sort(s.begin(), s.end());
      const double min_ms = s.front();
      const double med_ms = s[s.size() / 2U];
      const double rw_bytes =
          double(kLayers) * 2.0 * double(state_elems) * (bc.is_f16 ? 2.0 : 4.0);
      const double gb_s = (med_ms > 0.0) ? (rw_bytes / (med_ms * 1e6)) : 0.0;
      const double peak_gb_s =
          (min_ms > 0.0) ? (rw_bytes / (min_ms * 1e6)) : 0.0;
      bench36[bc.label] = {{"min_gpu_ms", min_ms},
                           {"median_gpu_ms", med_ms},
                           {"us_per_layer", (med_ms * 1000.0) / double(kLayers)},
                           {"state_rw_gb_s", gb_s},
                           {"peak_rw_gb_s", peak_gb_s}};
    }
  }

  // 9. [MODEL:Qwen3.8-27B] Phase 6B-2 (WI6.6): 16-node speculative tree verify + fold parity
  Json wi66_tree = Json::object();
  {
    struct TestSpecTreeRow {
      U32 anc_mask;
      U16 parent;
      U16 depth;
    };
    constexpr U32 T_tree = 16U;
    // Balanced multi-branch 16-node tree (depths 0..5):
    // 0 -> {1, 2}; 1 -> 3 -> 6 -> 9 -> {13, 15};
    // 2 -> {4 -> 7 -> 10, 5 -> {8 -> 12, 11 -> 14}}
    const std::array<U16, T_tree> parents{
        0xFFFFU, 0U, 0U, 1U, 2U, 2U, 3U, 4U,
        5U,      6U, 7U, 5U, 8U, 9U, 11U, 9U};
    std::array<TestSpecTreeRow, T_tree> tree_rows{};
    for (U32 r = 0U; r < T_tree; ++r) {
      if (r == 0U) {
        tree_rows[r] = {1U, 0xFFFFU, 0U};
      } else {
        const U16 par = parents[r];
        tree_rows[r] = {tree_rows[par].anc_mask | (1U << r), par,
                        U16(tree_rows[par].depth + 1U)};
      }
    }
    auto tree_rows_b = ctx.upload(std::as_bytes(std::span(tree_rows)));

    std::vector<std::uint16_t> qkv_t(U64(T_tree) * conv),
        a_t(U64(T_tree) * hv), b_t(U64(T_tree) * hv), z_t(U64(T_tree) * gv);
    for (auto &v : qkv_t) v = float_to_bf16_bits(rand_f32(rng, 0.7f));
    for (auto &v : a_t) v = float_to_bf16_bits(rand_f32(rng, 0.5f) - 1.5f);
    for (auto &v : b_t) v = float_to_bf16_bits(rand_f32(rng, 0.9f));
    for (auto &v : z_t) v = float_to_bf16_bits(rand_f32(rng, 1.1f));
    auto qkv_t_b = ctx.upload(std::as_bytes(std::span(qkv_t)));
    auto a_t_b = ctx.upload(std::as_bytes(std::span(a_t)));
    auto b_t_b = ctx.upload(std::as_bytes(std::span(b_t)));
    auto z_t_b = ctx.upload(std::as_bytes(std::span(z_t)));

    auto out_t_b = ctx.make_buffer(U64(T_tree) * gv * 2ULL);
    auto out_t_f16_b = ctx.make_buffer(U64(T_tree) * gv * 2ULL);
    auto out_lin_b = ctx.make_buffer(8ULL * gv * 2ULL);
    auto rqkv_t_b = ctx.make_buffer(U64(T_tree) * conv * 2ULL);
    auto rkeys_t_b = ctx.make_buffer(U64(T_tree) * kh * kd * 4ULL);
    auto rdec_t_b = ctx.make_buffer(U64(T_tree) * hv * 4ULL);
    auto rdel_t_b = ctx.make_buffer(U64(T_tree) * gv * 4ULL);
    auto rec_t_b = ctx.make_buffer(U64(hv) * 8ULL * 16ULL * 8ULL * 4ULL);
    auto done_t_b = ctx.make_buffer(done_p4_bytes);
    done_t_b.zero();

    auto qkv_p_b = ctx.make_buffer(8ULL * conv * 2ULL);
    auto a_p_b = ctx.make_buffer(8ULL * hv * 2ULL);
    auto b_p_b = ctx.make_buffer(8ULL * hv * 2ULL);
    auto z_p_b = ctx.make_buffer(8ULL * gv * 2ULL);
    auto rqkv_p_b = ctx.make_buffer(8ULL * conv * 2ULL);
    auto rkeys_p_b = ctx.make_buffer(8ULL * kh * kd * 4ULL);
    auto rdec_p_b = ctx.make_buffer(8ULL * hv * 4ULL);
    auto rdel_p_b = ctx.make_buffer(8ULL * gv * 4ULL);
    auto apath_b = ctx.make_buffer(U64(T_tree) * 4ULL);

    const auto p_t16 = words({kh, hv, kd, vd, conv, 4U, T_tree, word(1.0e-6f)});
    const std::vector<std::vector<U32>> test_paths{
        {0U, 1U, 3U, 6U, 9U, 15U},
        {0U, 2U, 5U, 11U, 14U},
        {0U, 2U, 4U, 7U, 10U},
        {0U},
    };
    const U64 fold_state_tgs = (U64(gv) * (kd >> 2U) + 127ULL) >> 7ULL;
    const U64 fold_hist_tgs = (U64(conv >> 2U) + 127ULL) >> 7ULL;

    for (bool f16_state : {false, true}) {
      const char *tree_fn = f16_state
                                ? "omlx_m5_gdn_verify_tree16_s8_mega_f16state"
                                : "omlx_m5_gdn_verify_tree16_s8_mega";
      const char *tree_f16_fn =
          f16_state ? "omlx_m5_gdn_verify_tree16_s8_mega_f16_f16state"
                    : "omlx_m5_gdn_verify_tree16_s8_mega_f16";
      const char *lin_fn = f16_state
                               ? "omlx_m5_gdn_verify_t8_s8_mega_f16state"
                               : "omlx_m5_gdn_verify_t8_s8_mega";
      const char *fold_fn = f16_state
                                ? "omlx_m5_gdn_fold_tree_path_f16state"
                                : "omlx_m5_gdn_fold_tree_path";
      const char *rep_fn =
          f16_state ? "omlx_m5_gdn_replay_prefix_commit_history_f16state"
                    : "omlx_m5_gdn_replay_prefix_commit_history";

      // Check PSO SRAM limits on both BF16 & F16-output Tree16 kernels.
      for (const char *kfn : {tree_fn, tree_f16_fn}) {
        const auto pinfo = ctx.warmup_pipeline(
            {.key = std::string("wi66.pso.") + kfn,
             .library_key = "p4a.gdn_layer",
             .function_name = kfn,
             .variant = "test",
             .support_indirect_command_buffers = icb_ok});
        require(pinfo.max_threads_per_threadgroup >= 128U &&
                    pinfo.static_threadgroup_memory_bytes <= 16384ULL * sram_scale,
                std::string(kfn) + ": SRAM/threadgroup limit exceeded");
      }

      auto &st_tree_b = f16_state ? st_f16_b : st_opt_b;
      auto st_ref_local_b =
          ctx.make_buffer(U64(state_elems) * (f16_state ? 2ULL : 4ULL));
      if (f16_state) {
        st_tree_b.write(std::as_bytes(std::span(state_f16_bits)));
      } else {
        st_tree_b.write(std::as_bytes(std::span(state_f32)));
      }
      hist_opt_b.write(std::as_bytes(std::span(hist_h)));

      // 1. Run Tree16 verify (read-only state & history!)
      {
        Encoder e(ctx, libs, T_tree, std::string("wi66.tree16.") + (f16_state ? "f16" : "f32"));
        auto &d = e.emit("gdn_layer", tree_fn,
                         {.width = 8ULL * 128ULL, .height = hv}, {.width = 128U},
                         {{&qkv_t_b, 0, qkv_t_b.size()},
                          {&cw_b, 0, cw_b.size()},
                          {&hist_opt_b, 0, hist_opt_b.size()},
                          {&a_t_b, 0, a_t_b.size()},
                          {&b_t_b, 0, b_t_b.size()},
                          {&alog_b, 0, alog_b.size()},
                          {&dt_b, 0, dt_b.size()},
                          {&st_tree_b, 0, st_tree_b.size()},
                          {&z_t_b, 0, z_t_b.size()},
                          {&nw_b, 0, nw_b.size()},
                          {&out_t_b, 0, out_t_b.size()},
                          {&rqkv_t_b, 0, rqkv_t_b.size()},
                          {&rkeys_t_b, 0, rkeys_t_b.size()},
                          {&rdec_t_b, 0, rdec_t_b.size()},
                          {&rdel_t_b, 0, rdel_t_b.size()},
                          {&rec_t_b, 0, rec_t_b.size()},
                          {&done_t_b, 0, done_t_b.size()},
                          {&tree_rows_b, 0, tree_rows_b.size()}});
        e.dynamic(d, 18U, p_t16, 6U);
        auto prof = e.finish(false);
        const std::array calls{MetalCommandInvocation{
            .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
        (void)ctx.execute_batch(calls);
      }
      // Verify F16 output variant executes cleanly on live tree buffers too.
      {
        Encoder e(ctx, libs, T_tree, std::string("wi66.tree16_f16out.") + (f16_state ? "f16" : "f32"));
        auto &d = e.emit("gdn_layer", tree_f16_fn,
                         {.width = 8ULL * 128ULL, .height = hv}, {.width = 128U},
                         {{&qkv_t_b, 0, qkv_t_b.size()},
                          {&cw_b, 0, cw_b.size()},
                          {&hist_opt_b, 0, hist_opt_b.size()},
                          {&a_t_b, 0, a_t_b.size()},
                          {&b_t_b, 0, b_t_b.size()},
                          {&alog_b, 0, alog_b.size()},
                          {&dt_b, 0, dt_b.size()},
                          {&st_tree_b, 0, st_tree_b.size()},
                          {&z_t_b, 0, z_t_b.size()},
                          {&nw_b, 0, nw_b.size()},
                          {&out_t_f16_b, 0, out_t_f16_b.size()},
                          {&rqkv_t_b, 0, rqkv_t_b.size()},
                          {&rkeys_t_b, 0, rkeys_t_b.size()},
                          {&rdec_t_b, 0, rdec_t_b.size()},
                          {&rdel_t_b, 0, rdel_t_b.size()},
                          {&rec_t_b, 0, rec_t_b.size()},
                          {&done_t_b, 0, done_t_b.size()},
                          {&tree_rows_b, 0, tree_rows_b.size()}});
        e.dynamic(d, 18U, p_t16, 6U);
        auto prof = e.finish(false);
        const std::array calls{MetalCommandInvocation{
            .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
        (void)ctx.execute_batch(calls);
      }

      // Assert persistent state and history were NOT mutated by Tree16 verify!
      if (f16_state) {
        require(read_u16_buf(st_tree_b, state_elems) == state_f16_bits,
                "WI6.6 Tree16 F16-state verify mutated persistent state0");
      } else {
        require(read_f32_buf(st_tree_b, state_elems) == state_f32,
                "WI6.6 Tree16 FP32-state verify mutated persistent state0");
      }
      require(read_u16_buf(hist_opt_b, hist_h.size()) == hist_h,
              "WI6.6 Tree16 verify mutated persistent history");

      const auto tree_out = read_u16_buf(out_t_b, U64(T_tree) * gv);
      U32 max_out_ulp = 0U;
      double max_out_abs = 0.0;
      double min_out_cos = 1.0;
      double max_state_diff = 0.0;

      for (const auto &path : test_paths) {
        const U32 plen = U32(path.size());
        const auto p_len = words({kh, hv, kd, vd, conv, 4U, plen, word(1.0e-6f)});
        std::vector<std::uint16_t> qkv_p(U64(plen) * conv), a_p(U64(plen) * hv),
            b_p(U64(plen) * hv), z_p(U64(plen) * gv);
        for (U32 s = 0U; s < plen; ++s) {
          const U32 node = path[s];
          std::copy_n(qkv_t.begin() + U64(node) * conv, conv,
                      qkv_p.begin() + U64(s) * conv);
          std::copy_n(a_t.begin() + U64(node) * hv, hv,
                      a_p.begin() + U64(s) * hv);
          std::copy_n(b_t.begin() + U64(node) * hv, hv,
                      b_p.begin() + U64(s) * hv);
          std::copy_n(z_t.begin() + U64(node) * gv, gv,
                      z_p.begin() + U64(s) * gv);
        }
        qkv_p_b.write(std::as_bytes(std::span(qkv_p)));
        a_p_b.write(std::as_bytes(std::span(a_p)));
        b_p_b.write(std::as_bytes(std::span(b_p)));
        z_p_b.write(std::as_bytes(std::span(z_p)));

        std::array<U32, T_tree> ap_arr{};
        std::copy_n(path.begin(), plen, ap_arr.begin());
        apath_b.write(std::as_bytes(std::span(ap_arr)));

        // Linear reference: verify_t8 + replay_prefix_commit_history
        if (f16_state) {
          st_ref_local_b.write(std::as_bytes(std::span(state_f16_bits)));
          st_tree_b.write(std::as_bytes(std::span(state_f16_bits)));
        } else {
          st_ref_local_b.write(std::as_bytes(std::span(state_f32)));
          st_tree_b.write(std::as_bytes(std::span(state_f32)));
        }
        hist_ref_b.write(std::as_bytes(std::span(hist_h)));
        hist_opt_b.write(std::as_bytes(std::span(hist_h)));
        {
          Encoder el(ctx, libs, plen, "wi66.lin_ref");
          auto &dv = el.emit("gdn_layer", lin_fn,
                             {.width = 8ULL * 128ULL, .height = hv}, {.width = 128U},
                             {{&qkv_p_b, 0, qkv_p_b.size()},
                              {&cw_b, 0, cw_b.size()},
                              {&hist_ref_b, 0, hist_ref_b.size()},
                              {&a_p_b, 0, a_p_b.size()},
                              {&b_p_b, 0, b_p_b.size()},
                              {&alog_b, 0, alog_b.size()},
                              {&dt_b, 0, dt_b.size()},
                              {&st_ref_local_b, 0, st_ref_local_b.size()},
                              {&z_p_b, 0, z_p_b.size()},
                              {&nw_b, 0, nw_b.size()},
                              {&out_lin_b, 0, out_lin_b.size()},
                              {&rqkv_p_b, 0, rqkv_p_b.size()},
                              {&rkeys_p_b, 0, rkeys_p_b.size()},
                              {&rdec_p_b, 0, rdec_p_b.size()},
                              {&rdel_p_b, 0, rdel_p_b.size()},
                              {&rec_t_b, 0, rec_t_b.size()},
                              {&done_t_b, 0, done_t_b.size()}});
          el.dynamic(dv, 17U, p_len, 6U);
          auto &dr = el.emit("gdn_layer", rep_fn,
                             {.width = (fold_state_tgs + fold_hist_tgs) * 128ULL},
                             {.width = 128U},
                             {{&st_ref_local_b, 0, st_ref_local_b.size()},
                              {&rkeys_p_b, 0, rkeys_p_b.size()},
                              {&rdec_p_b, 0, rdec_p_b.size()},
                              {&rdel_p_b, 0, rdel_p_b.size()},
                              {&hist_ref_b, 0, hist_ref_b.size()},
                              {&rqkv_p_b, 0, rqkv_p_b.size()}});
          el.dynamic(dr, 6U, p_len, 6U);
          auto prof = el.finish(false);
          const std::array calls{MetalCommandInvocation{
              .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
          (void)ctx.execute_batch(calls);
        }

        // Tree fold commit on winning path
        {
          Encoder ef(ctx, libs, plen, "wi66.tree_fold");
          auto &df = ef.emit("gdn_layer", fold_fn,
                             {.width = (fold_state_tgs + fold_hist_tgs) * 128ULL},
                             {.width = 128U},
                             {{&st_tree_b, 0, st_tree_b.size()},
                              {&rkeys_t_b, 0, rkeys_t_b.size()},
                              {&rdec_t_b, 0, rdec_t_b.size()},
                              {&rdel_t_b, 0, rdel_t_b.size()},
                              {&hist_opt_b, 0, hist_opt_b.size()},
                              {&rqkv_t_b, 0, rqkv_t_b.size()},
                              {&apath_b, 0, apath_b.size()}});
          ef.dynamic(df, 7U, p_len, 6U);
          auto prof = ef.finish(false);
          const std::array calls{MetalCommandInvocation{
              .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
          (void)ctx.execute_batch(calls);
        }

        const auto lin_out = read_u16_buf(out_lin_b, U64(plen) * gv);
        std::vector<float> vo_tree(U64(plen) * gv), vo_lin(U64(plen) * gv);
        for (U32 s = 0U; s < plen; ++s) {
          const U32 node = path[s];
          for (U32 g = 0U; g < gv; ++g) {
            const auto tb = tree_out[U64(node) * gv + g];
            const auto lb = lin_out[U64(s) * gv + g];
            max_out_ulp = std::max(max_out_ulp, u16_ulp_diff(tb, lb));
            const float ft = bf16_bits_to_float(tb);
            const float fl = bf16_bits_to_float(lb);
            vo_tree[U64(s) * gv + g] = ft;
            vo_lin[U64(s) * gv + g] = fl;
            max_out_abs = std::max(max_out_abs, double(std::abs(ft - fl)));
          }
        }
        const double out_cos = cosine_f32(vo_tree, vo_lin);
        min_out_cos = std::min(min_out_cos, out_cos);
        require(read_u16_buf(hist_opt_b, hist_h.size()) ==
                    read_u16_buf(hist_ref_b, hist_h.size()),
                "WI6.6 Tree16 fold history mismatch");
        if (f16_state) {
          const auto st_tree_end = read_f16_as_f32_buf(st_tree_b, state_elems);
          const auto st_lin_end =
              read_f16_as_f32_buf(st_ref_local_b, state_elems);
          const double st_diff = max_abs_diff_f32(st_tree_end, st_lin_end);
          const double st_cos = cosine_f32(st_tree_end, st_lin_end);
          max_state_diff = std::max(max_state_diff, st_diff);
          require(out_cos > 0.9999 && st_cos > 0.9999 && st_diff < 2e-2,
                  "WI6.6 Tree16 F16-state fold parity exceeded tolerance");
        } else {
          const auto st_tree_end = read_f32_buf(st_tree_b, state_elems);
          const auto st_lin_end = read_f32_buf(st_ref_local_b, state_elems);
          const double st_diff = max_abs_diff_f32(st_tree_end, st_lin_end);
          max_state_diff = std::max(max_state_diff, st_diff);
          require(out_cos > 0.99999 && max_out_abs < 8e-3 && st_diff < 1e-5,
                  "WI6.6 Tree16 FP32-state verify/fold exceeded tolerance: plen=" +
                      std::to_string(plen) + " max_out_ulp=" +
                      std::to_string(max_out_ulp) + " max_out_abs=" +
                      std::to_string(max_out_abs) + " out_cos=" +
                      std::to_string(out_cos) + " st_diff=" +
                      std::to_string(st_diff));
        }
      }
      wi66_tree[f16_state ? "f16_state" : "f32_state"] = {
          {"max_bf16_ulp", max_out_ulp},
          {"max_out_abs", max_out_abs},
          {"min_out_cosine", min_out_cos},
          {"max_state_diff", max_state_diff},
          {"history_bit_exact", true},
          {"passed", true}};

      // 2. Also verify 2-stage decoupled fast kernels (`prep_qk_gram` + `verify_tree16_s8_fast*`)
      auto prep_b = ctx.make_buffer(73728ULL * 4ULL);
      const char *fast_fn = f16_state
                                ? "omlx_m5_gdn_verify_tree16_s8_fast_f16state"
                                : "omlx_m5_gdn_verify_tree16_s8_fast";
      const char *fast_f16_fn =
          f16_state ? "omlx_m5_gdn_verify_tree16_s8_fast_f16_f16state"
                    : "omlx_m5_gdn_verify_tree16_s8_fast_f16";
      for (const char *kfn : {"omlx_m5_gdn_tree16_prep_qk_gram", fast_fn, fast_f16_fn}) {
        const auto pinfo = ctx.warmup_pipeline(
            {.key = std::string("wi66.fast.pso.") + kfn,
             .library_key = "p4a.gdn_layer",
             .function_name = kfn,
             .variant = "test",
             .support_indirect_command_buffers = icb_ok});
        require(pinfo.max_threads_per_threadgroup >= 128U &&
                    pinfo.static_threadgroup_memory_bytes <= 16384ULL * sram_scale,
                std::string(kfn) + ": SRAM/threadgroup limit exceeded");
      }
      if (f16_state) {
        st_tree_b.write(std::as_bytes(std::span(state_f16_bits)));
      } else {
        st_tree_b.write(std::as_bytes(std::span(state_f32)));
      }
      hist_opt_b.write(std::as_bytes(std::span(hist_h)));
      auto out_fast_b = ctx.make_buffer(U64(T_tree) * gv * 2ULL);
      auto out_fast_f16_b = ctx.make_buffer(U64(T_tree) * gv * 2ULL);
      {
        Encoder e(ctx, libs, T_tree, std::string("wi66.tree16_fast.") + (f16_state ? "f16" : "f32"));
        auto &dp = e.emit("gdn_layer", "omlx_m5_gdn_tree16_prep_qk_gram",
                          {.width = 256ULL, .height = kh}, {.width = 256U},
                          {{&qkv_t_b, 0, qkv_t_b.size()},
                           {&cw_b, 0, cw_b.size()},
                           {&hist_opt_b, 0, hist_opt_b.size()},
                           {&rqkv_t_b, 0, rqkv_t_b.size()},
                           {&rkeys_t_b, 0, rkeys_t_b.size()},
                           {&tree_rows_b, 0, tree_rows_b.size()},
                           {&prep_b, 0, prep_b.size()}});
        e.dynamic(dp, 7U, p_t16, 6U);
        auto &df = e.emit("gdn_layer", fast_fn,
                          {.width = 8ULL * 128ULL, .height = hv}, {.width = 128U},
                          {{&qkv_t_b, 0, qkv_t_b.size()},
                           {&cw_b, 0, cw_b.size()},
                           {&hist_opt_b, 0, hist_opt_b.size()},
                           {&a_t_b, 0, a_t_b.size()},
                           {&b_t_b, 0, b_t_b.size()},
                           {&alog_b, 0, alog_b.size()},
                           {&dt_b, 0, dt_b.size()},
                           {&st_tree_b, 0, st_tree_b.size()},
                           {&z_t_b, 0, z_t_b.size()},
                           {&nw_b, 0, nw_b.size()},
                           {&out_fast_b, 0, out_fast_b.size()},
                           {&rqkv_t_b, 0, rqkv_t_b.size()},
                           {&rkeys_t_b, 0, rkeys_t_b.size()},
                           {&rdec_t_b, 0, rdec_t_b.size()},
                           {&rdel_t_b, 0, rdel_t_b.size()},
                           {&rec_t_b, 0, rec_t_b.size()},
                           {&done_t_b, 0, done_t_b.size()},
                           {&tree_rows_b, 0, tree_rows_b.size()},
                           {&prep_b, 0, prep_b.size()}});
        e.dynamic(df, 19U, p_t16, 6U);
        auto &df16 = e.emit("gdn_layer", fast_f16_fn,
                            {.width = 8ULL * 128ULL, .height = hv}, {.width = 128U},
                            {{&qkv_t_b, 0, qkv_t_b.size()},
                             {&cw_b, 0, cw_b.size()},
                             {&hist_opt_b, 0, hist_opt_b.size()},
                             {&a_t_b, 0, a_t_b.size()},
                             {&b_t_b, 0, b_t_b.size()},
                             {&alog_b, 0, alog_b.size()},
                             {&dt_b, 0, dt_b.size()},
                             {&st_tree_b, 0, st_tree_b.size()},
                             {&z_t_b, 0, z_t_b.size()},
                             {&nw_b, 0, nw_b.size()},
                             {&out_fast_f16_b, 0, out_fast_f16_b.size()},
                             {&rqkv_t_b, 0, rqkv_t_b.size()},
                             {&rkeys_t_b, 0, rkeys_t_b.size()},
                             {&rdec_t_b, 0, rdec_t_b.size()},
                             {&rdel_t_b, 0, rdel_t_b.size()},
                             {&rec_t_b, 0, rec_t_b.size()},
                             {&done_t_b, 0, done_t_b.size()},
                             {&tree_rows_b, 0, tree_rows_b.size()},
                             {&prep_b, 0, prep_b.size()}});
        e.dynamic(df16, 19U, p_t16, 6U);
        auto prof = e.finish(false);
        const std::array calls{MetalCommandInvocation{
            .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
        (void)ctx.execute_batch(calls);
      }
      const auto fast_out = read_u16_buf(out_fast_b, U64(T_tree) * gv);
      std::vector<float> vf_fast(U64(T_tree) * gv), vf_mega(U64(T_tree) * gv);
      double max_fast_abs = 0.0;
      for (U64 idx = 0ULL; idx < U64(T_tree) * gv; ++idx) {
        vf_fast[idx] = bf16_bits_to_float(fast_out[idx]);
        vf_mega[idx] = bf16_bits_to_float(tree_out[idx]);
        max_fast_abs = std::max(max_fast_abs, double(std::abs(vf_fast[idx] - vf_mega[idx])));
      }
      const double fast_cos = cosine_f32(vf_fast, vf_mega);
      require(fast_cos > 0.99999 && max_fast_abs < 8e-3,
              "WI6.6 Tree16 fast verify parity mismatch vs mega: abs=" +
                  std::to_string(max_fast_abs) + " cos=" + std::to_string(fast_cos));
      wi66_tree[f16_state ? "f16_state_fast" : "f32_state_fast"] = {
          {"max_out_abs_vs_mega", max_fast_abs},
          {"out_cosine_vs_mega", fast_cos},
          {"passed", true}};

      // 3. Stage 7 (WI7.3): Verify 80-core prep_v2 + 4-SG fast_v2 is 0-ULP bit-exact vs fast v1.
      if (!f16_state) {
        auto prep_v2_b = ctx.make_buffer(89088ULL * 4ULL);
        const char *fast_v2_fn = "omlx_m5_gdn_verify_tree16_s8_fast_v2";
        const char *fast_v2_f16_fn = "omlx_m5_gdn_verify_tree16_s8_fast_v2_f16";
        for (const char *kfn :
             {"omlx_m5_gdn_tree16_prep_qk_gram_v2", fast_v2_fn, fast_v2_f16_fn}) {
          const auto pinfo = ctx.warmup_pipeline(
              {.key = std::string("wi73.fastv2.pso.") + kfn,
               .library_key = "p4a.gdn_layer",
               .function_name = kfn,
               .variant = "test",
               .support_indirect_command_buffers = icb_ok});
          require(pinfo.max_threads_per_threadgroup >= 128U &&
                      pinfo.static_threadgroup_memory_bytes <= 16384ULL * sram_scale,
                  std::string(kfn) + ": SRAM/threadgroup limit exceeded");
        }
        auto rqkv_v2_b = ctx.make_buffer(rqkv_t_b.size());
        auto rkeys_v2_b = ctx.make_buffer(rkeys_t_b.size());
        auto rdec_v2_b = ctx.make_buffer(rdec_t_b.size());
        auto rdel_v2_b = ctx.make_buffer(rdel_t_b.size());
        auto out_v2_b = ctx.make_buffer(U64(T_tree) * gv * 2ULL);
        auto out_v2_f16_b = ctx.make_buffer(U64(T_tree) * gv * 2ULL);
        st_tree_b.write(std::as_bytes(std::span(state_f32)));
        hist_opt_b.write(std::as_bytes(std::span(hist_h)));
        {
          Encoder e(ctx, libs, T_tree, "wi73.tree16_fast_v2.f32");
          auto &dp = e.emit("gdn_layer", "omlx_m5_gdn_tree16_prep_qk_gram_v2",
                            {.width = 5ULL * 256ULL, .height = kh}, {.width = 256U},
                            {{&qkv_t_b, 0, qkv_t_b.size()},
                             {&cw_b, 0, cw_b.size()},
                             {&hist_opt_b, 0, hist_opt_b.size()},
                             {&a_t_b, 0, a_t_b.size()},
                             {&b_t_b, 0, b_t_b.size()},
                             {&alog_b, 0, alog_b.size()},
                             {&dt_b, 0, dt_b.size()},
                             {&rqkv_v2_b, 0, rqkv_v2_b.size()},
                             {&rkeys_v2_b, 0, rkeys_v2_b.size()},
                             {&rdec_v2_b, 0, rdec_v2_b.size()},
                             {&tree_rows_b, 0, tree_rows_b.size()},
                             {&prep_v2_b, 0, prep_v2_b.size()}});
          e.dynamic(dp, 12U, p_t16, 6U);
          auto &df = e.emit("gdn_layer", fast_v2_fn,
                            {.width = 8ULL * 128ULL, .height = hv}, {.width = 128U},
                            {{&qkv_t_b, 0, qkv_t_b.size()},
                             {&cw_b, 0, cw_b.size()},
                             {&hist_opt_b, 0, hist_opt_b.size()},
                             {&a_t_b, 0, a_t_b.size()},
                             {&b_t_b, 0, b_t_b.size()},
                             {&alog_b, 0, alog_b.size()},
                             {&dt_b, 0, dt_b.size()},
                             {&st_tree_b, 0, st_tree_b.size()},
                             {&z_t_b, 0, z_t_b.size()},
                             {&nw_b, 0, nw_b.size()},
                             {&out_v2_b, 0, out_v2_b.size()},
                             {&rqkv_v2_b, 0, rqkv_v2_b.size()},
                             {&rkeys_v2_b, 0, rkeys_v2_b.size()},
                             {&rdec_v2_b, 0, rdec_v2_b.size()},
                             {&rdel_v2_b, 0, rdel_v2_b.size()},
                             {&rec_t_b, 0, rec_t_b.size()},
                             {&done_t_b, 0, done_t_b.size()},
                             {&tree_rows_b, 0, tree_rows_b.size()},
                             {&prep_v2_b, 0, prep_v2_b.size()}});
          e.dynamic(df, 19U, p_t16, 6U);
          auto &df16 = e.emit("gdn_layer", fast_v2_f16_fn,
                              {.width = 8ULL * 128ULL, .height = hv}, {.width = 128U},
                              {{&qkv_t_b, 0, qkv_t_b.size()},
                               {&cw_b, 0, cw_b.size()},
                               {&hist_opt_b, 0, hist_opt_b.size()},
                               {&a_t_b, 0, a_t_b.size()},
                               {&b_t_b, 0, b_t_b.size()},
                               {&alog_b, 0, alog_b.size()},
                               {&dt_b, 0, dt_b.size()},
                               {&st_tree_b, 0, st_tree_b.size()},
                               {&z_t_b, 0, z_t_b.size()},
                               {&nw_b, 0, nw_b.size()},
                               {&out_v2_f16_b, 0, out_v2_f16_b.size()},
                               {&rqkv_v2_b, 0, rqkv_v2_b.size()},
                               {&rkeys_v2_b, 0, rkeys_v2_b.size()},
                               {&rdec_v2_b, 0, rdec_v2_b.size()},
                               {&rdel_v2_b, 0, rdel_v2_b.size()},
                               {&rec_t_b, 0, rec_t_b.size()},
                               {&done_t_b, 0, done_t_b.size()},
                               {&tree_rows_b, 0, tree_rows_b.size()},
                               {&prep_v2_b, 0, prep_v2_b.size()}});
          e.dynamic(df16, 19U, p_t16, 6U);
          auto prof = e.finish(false);
          const std::array calls{MetalCommandInvocation{
              .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
          (void)ctx.execute_batch(calls);
        }
        const auto v2_out = read_u16_buf(out_v2_b, U64(T_tree) * gv);
        for (U64 idx = 0ULL; idx < U64(T_tree) * gv; ++idx) {
          require(u16_ulp_diff(v2_out[idx], fast_out[idx]) == 0U,
                  "WI7.3 Tree16 fast_v2 out mismatch vs fast v1 at idx=" + std::to_string(idx));
        }
        const auto rdec_v1 = read_f32_buf(rdec_t_b, U64(T_tree) * hv);
        const auto rdec_v2 = read_f32_buf(rdec_v2_b, U64(T_tree) * hv);
        require(max_abs_diff_f32(rdec_v1, rdec_v2) == 0.0, "WI7.3 replay_decays mismatch");
        const auto rdel_v1 = read_f32_buf(rdel_t_b, U64(T_tree) * gv);
        const auto rdel_v2 = read_f32_buf(rdel_v2_b, U64(T_tree) * gv);
        require(max_abs_diff_f32(rdel_v1, rdel_v2) == 0.0, "WI7.3 replay_deltas mismatch");
        wi66_tree["f32_state_fast_v2"] = {{"zero_ulp_vs_v1", true}, {"passed", true}};
      }
    }
  }

  // 10. [MODEL:Qwen3.8-Flash-Next] WI6.8a: T=9..16 verify_t16_s8_mega[_f16state]
  //     0-ULP parity across T={9,12,16} vs two-step T=8 verify + replay + T<=8 verify,
  //     plus 20x replay at T=16 confirming done_buf == 0 & bit-exact output.
  Json wi68a_t16 = Json::object();
  {
    constexpr U32 T_MAX = 16U;
    std::vector<std::uint16_t> qkv_16(U64(T_MAX) * conv), a_16(U64(T_MAX) * hv),
        b_16(U64(T_MAX) * hv), z_16(U64(T_MAX) * gv);
    for (auto &v : qkv_16) v = float_to_bf16_bits(rand_f32(rng, 0.7f));
    for (auto &v : a_16) v = float_to_bf16_bits(rand_f32(rng, 0.5f) - 1.5f);
    for (auto &v : b_16) v = float_to_bf16_bits(rand_f32(rng, 0.9f));
    for (auto &v : z_16) v = float_to_bf16_bits(rand_f32(rng, 1.1f));

    auto qkv16_b = ctx.upload(std::as_bytes(std::span(qkv_16)));
    auto a16_b = ctx.upload(std::as_bytes(std::span(a_16)));
    auto b16_b = ctx.upload(std::as_bytes(std::span(b_16)));
    auto z16_b = ctx.upload(std::as_bytes(std::span(z_16)));
    auto out16_b = ctx.make_buffer(U64(T_MAX) * gv * 2ULL);
    auto rqkv16_b = ctx.make_buffer(U64(T_MAX) * conv * 2ULL);
    auto rkeys16_b = ctx.make_buffer(U64(T_MAX) * kh * kd * 4ULL);
    auto rdec16_b = ctx.make_buffer(U64(T_MAX) * hv * 4ULL);
    auto rdel16_b = ctx.make_buffer(U64(T_MAX) * gv * 4ULL);
    auto rec16_b = ctx.make_buffer(U64(hv) * 4096ULL);
    auto done16_b = ctx.make_buffer(done_p4_bytes);

    auto qkv_seg_b = ctx.make_buffer(8ULL * conv * 2ULL);
    auto a_seg_b = ctx.make_buffer(8ULL * hv * 2ULL);
    auto b_seg_b = ctx.make_buffer(8ULL * hv * 2ULL);
    auto z_seg_b = ctx.make_buffer(8ULL * gv * 2ULL);
    auto out_seg_b = ctx.make_buffer(8ULL * gv * 2ULL);
    auto rqkv_seg_b = ctx.make_buffer(8ULL * conv * 2ULL);
    auto rkeys_seg_b = ctx.make_buffer(8ULL * kh * kd * 4ULL);
    auto rdec_seg_b = ctx.make_buffer(8ULL * hv * 4ULL);
    auto rdel_seg_b = ctx.make_buffer(8ULL * gv * 4ULL);
    const U64 fold_state_tgs = (U64(gv) * (kd >> 2U) + 127ULL) >> 7ULL;
    const U64 fold_hist_tgs = (U64(conv >> 2U) + 127ULL) >> 7ULL;

    for (bool f16_state : {false, true}) {
      const char *fn_t16 = f16_state
                               ? "omlx_m5_qwen4_gdn_verify_t16_s8_mega_f16state"
                               : "omlx_m5_qwen4_gdn_verify_t16_s8_mega";
      const char *fn_t8 = f16_state
                              ? "omlx_m5_qwen4_gdn_verify_t8_s8_mega_f16state"
                              : "omlx_m5_qwen4_gdn_verify_t8_s8_mega";
      const char *fn_rep = f16_state
                               ? "omlx_m5_gdn_replay_prefix_commit_history_f16state"
                               : "omlx_m5_gdn_replay_prefix_commit_history";
      const auto pinfo = ctx.warmup_pipeline(
          {.key = std::string("wi68a.pso.") + fn_t16,
           .library_key = "p4a.gdn_layer",
           .function_name = fn_t16,
           .variant = "test",
           .support_indirect_command_buffers = icb_ok});
      require(pinfo.max_threads_per_threadgroup >= 128U &&
                  pinfo.static_threadgroup_memory_bytes <= 16384ULL * sram_scale,
              std::string(fn_t16) + ": SRAM/threadgroup limit exceeded");

      auto &st_t16_b = f16_state ? st_f16_b : st_opt_b;
      auto st_ref_b_loc =
          ctx.make_buffer(U64(state_elems) * (f16_state ? 2ULL : 4ULL));
      for (const U32 T : {9U, 12U, 16U}) {
        if (f16_state) {
          st_t16_b.write(std::as_bytes(std::span(state_f16_bits)));
          st_ref_b_loc.write(std::as_bytes(std::span(state_f16_bits)));
        } else {
          st_t16_b.write(std::as_bytes(std::span(state_f32)));
          st_ref_b_loc.write(std::as_bytes(std::span(state_f32)));
        }
        hist_opt_b.write(std::as_bytes(std::span(hist_h)));
        hist_ref_b.write(std::as_bytes(std::span(hist_h)));
        done16_b.zero();
        out16_b.zero();

        const auto p_t = words({kh, hv, kd, vd, conv, 4U, T, word(1.0e-6f)});
        {
          Encoder e(ctx, libs, T, std::string("wi68a.") + fn_t16 + ".t" + std::to_string(T));
          auto &d = e.emit("gdn_layer", fn_t16,
                           {.width = 8ULL * 128ULL, .height = hv}, {.width = 128U},
                           {{&qkv16_b, 0, qkv16_b.size()},
                            {&cw_b, 0, cw_b.size()},
                            {&hist_opt_b, 0, hist_opt_b.size()},
                            {&a16_b, 0, a16_b.size()},
                            {&b16_b, 0, b16_b.size()},
                            {&alog_b, 0, alog_b.size()},
                            {&dt_b, 0, dt_b.size()},
                            {&st_t16_b, 0, st_t16_b.size()},
                            {&z16_b, 0, z16_b.size()},
                            {&nw_b, 0, nw_b.size()},
                            {&out16_b, 0, out16_b.size()},
                            {&rqkv16_b, 0, rqkv16_b.size()},
                            {&rkeys16_b, 0, rkeys16_b.size()},
                            {&rdec16_b, 0, rdec16_b.size()},
                            {&rdel16_b, 0, rdel16_b.size()},
                            {&rec16_b, 0, rec16_b.size()},
                            {&done16_b, 0, done16_b.size()}});
          e.dynamic(d, 17U, p_t, 6U);
          auto prof = e.finish(false);
          const std::array calls{MetalCommandInvocation{
              .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
          (void)ctx.execute_batch(calls);
        }
        // State and conv history remain strictly read-only.
        require(read_u16_buf(hist_opt_b, hist_h.size()) == hist_h,
                std::string(fn_t16) + ": mutated persistent conv history");
        if (f16_state) {
          require(read_u16_buf(st_t16_b, state_elems) == state_f16_bits,
                  std::string(fn_t16) + ": mutated persistent FP16 state");
        } else {
          require(max_abs_diff_f32(read_f32_buf(st_t16_b, state_elems), state_f32) == 0.0,
                  std::string(fn_t16) + ": mutated persistent FP32 state");
        }
        for (const std::byte bv : done16_b.read(0, done_p4_bytes)) {
          require(bv == std::byte{0}, std::string(fn_t16) + ": non-zero done_buf");
        }

        // Baseline reference: T=8 verify -> replay(8) -> (T-8) verify
        const U32 t_rem = T - 8U;
        const auto p_8 = words({kh, hv, kd, vd, conv, 4U, 8U, word(1.0e-6f)});
        const auto p_rem = words({kh, hv, kd, vd, conv, 4U, t_rem, word(1.0e-6f)});
        {
          Encoder e1(ctx, libs, 8U, "wi68a.ref1");
          auto &d1 = e1.emit("gdn_layer", fn_t8,
                             {.width = 8ULL * 128ULL, .height = hv}, {.width = 128U},
                             {{&qkv16_b, 0, qkv16_b.size()},
                              {&cw_b, 0, cw_b.size()},
                              {&hist_ref_b, 0, hist_ref_b.size()},
                              {&a16_b, 0, a16_b.size()},
                              {&b16_b, 0, b16_b.size()},
                              {&alog_b, 0, alog_b.size()},
                              {&dt_b, 0, dt_b.size()},
                              {&st_ref_b_loc, 0, st_ref_b_loc.size()},
                              {&z16_b, 0, z16_b.size()},
                              {&nw_b, 0, nw_b.size()},
                              {&out_seg_b, 0, out_seg_b.size()},
                              {&rqkv_seg_b, 0, rqkv_seg_b.size()},
                              {&rkeys_seg_b, 0, rkeys_seg_b.size()},
                              {&rdec_seg_b, 0, rdec_seg_b.size()},
                              {&rdel_seg_b, 0, rdel_seg_b.size()},
                              {&rec16_b, 0, rec16_b.size()},
                              {&done16_b, 0, done16_b.size()}});
          e1.dynamic(d1, 17U, p_8, 6U);
          auto &dr = e1.emit("gdn_layer", fn_rep,
                             {.width = (fold_state_tgs + fold_hist_tgs) * 128ULL},
                             {.width = 128U},
                             {{&st_ref_b_loc, 0, st_ref_b_loc.size()},
                              {&rkeys_seg_b, 0, rkeys_seg_b.size()},
                              {&rdec_seg_b, 0, rdec_seg_b.size()},
                              {&rdel_seg_b, 0, rdel_seg_b.size()},
                              {&hist_ref_b, 0, hist_ref_b.size()},
                              {&rqkv_seg_b, 0, rqkv_seg_b.size()}});
          e1.dynamic(dr, 6U, p_8, 6U);
          auto prof = e1.finish(false);
          const std::array calls{MetalCommandInvocation{
              .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
          (void)ctx.execute_batch(calls);
        }
        const auto ref0_out = read_u16_buf(out_seg_b, 8ULL * gv);
        const auto ref0_rqkv = read_u16_buf(rqkv_seg_b, 8ULL * conv);
        const auto ref0_rkeys = read_f32_buf(rkeys_seg_b, 8ULL * kh * kd);
        const auto ref0_rdec = read_f32_buf(rdec_seg_b, 8ULL * hv);
        const auto ref0_rdel = read_f32_buf(rdel_seg_b, 8ULL * gv);

        qkv_seg_b.write(std::as_bytes(std::span(qkv_16).subspan(8ULL * conv, U64(t_rem) * conv)));
        a_seg_b.write(std::as_bytes(std::span(a_16).subspan(8ULL * hv, U64(t_rem) * hv)));
        b_seg_b.write(std::as_bytes(std::span(b_16).subspan(8ULL * hv, U64(t_rem) * hv)));
        z_seg_b.write(std::as_bytes(std::span(z_16).subspan(8ULL * gv, U64(t_rem) * gv)));
        {
          Encoder e2(ctx, libs, t_rem, "wi68a.ref2");
          auto &d2 = e2.emit("gdn_layer", fn_t8,
                             {.width = 8ULL * 128ULL, .height = hv}, {.width = 128U},
                             {{&qkv_seg_b, 0, qkv_seg_b.size()},
                              {&cw_b, 0, cw_b.size()},
                              {&hist_ref_b, 0, hist_ref_b.size()},
                              {&a_seg_b, 0, a_seg_b.size()},
                              {&b_seg_b, 0, b_seg_b.size()},
                              {&alog_b, 0, alog_b.size()},
                              {&dt_b, 0, dt_b.size()},
                              {&st_ref_b_loc, 0, st_ref_b_loc.size()},
                              {&z_seg_b, 0, z_seg_b.size()},
                              {&nw_b, 0, nw_b.size()},
                              {&out_seg_b, 0, out_seg_b.size()},
                              {&rqkv_seg_b, 0, rqkv_seg_b.size()},
                              {&rkeys_seg_b, 0, rkeys_seg_b.size()},
                              {&rdec_seg_b, 0, rdec_seg_b.size()},
                              {&rdel_seg_b, 0, rdel_seg_b.size()},
                              {&rec16_b, 0, rec16_b.size()},
                              {&done16_b, 0, done16_b.size()}});
          e2.dynamic(d2, 17U, p_rem, 6U);
          auto prof = e2.finish(false);
          const std::array calls{MetalCommandInvocation{
              .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
          (void)ctx.execute_batch(calls);
        }
        const auto ref1_out = read_u16_buf(out_seg_b, U64(t_rem) * gv);
        const auto ref1_rqkv = read_u16_buf(rqkv_seg_b, U64(t_rem) * conv);
        const auto ref1_rkeys = read_f32_buf(rkeys_seg_b, U64(t_rem) * kh * kd);
        const auto ref1_rdec = read_f32_buf(rdec_seg_b, U64(t_rem) * hv);
        const auto ref1_rdel = read_f32_buf(rdel_seg_b, U64(t_rem) * gv);

        std::vector<std::uint16_t> exp_out(ref0_out);
        exp_out.insert(exp_out.end(), ref1_out.begin(), ref1_out.end());
        std::vector<std::uint16_t> exp_rqkv(ref0_rqkv);
        exp_rqkv.insert(exp_rqkv.end(), ref1_rqkv.begin(), ref1_rqkv.end());
        std::vector<float> exp_rkeys(ref0_rkeys);
        exp_rkeys.insert(exp_rkeys.end(), ref1_rkeys.begin(), ref1_rkeys.end());
        std::vector<float> exp_rdec(ref0_rdec);
        exp_rdec.insert(exp_rdec.end(), ref1_rdec.begin(), ref1_rdec.end());
        std::vector<float> exp_rdel(ref0_rdel);
        exp_rdel.insert(exp_rdel.end(), ref1_rdel.begin(), ref1_rdel.end());

        require(read_u16_buf(out16_b, U64(T) * gv) == exp_out,
                std::string(fn_t16) + " out 0-ULP mismatch at T=" + std::to_string(T));
        require(read_u16_buf(rqkv16_b, U64(T) * conv) == exp_rqkv,
                std::string(fn_t16) + " replay_qkv mismatch at T=" + std::to_string(T));
        require(max_abs_diff_f32(read_f32_buf(rkeys16_b, U64(T) * kh * kd), exp_rkeys) == 0.0,
                std::string(fn_t16) + " replay_keys mismatch at T=" + std::to_string(T));
        require(max_abs_diff_f32(read_f32_buf(rdec16_b, U64(T) * hv), exp_rdec) == 0.0,
                std::string(fn_t16) + " replay_decays mismatch at T=" + std::to_string(T));
        require(max_abs_diff_f32(read_f32_buf(rdel16_b, U64(T) * gv), exp_rdel) == 0.0,
                std::string(fn_t16) + " replay_deltas mismatch at T=" + std::to_string(T));
      }

      // 20-replay ICB stress at T=16 (done_buf == 0, bit-exact)
      const auto ref16_out = read_u16_buf(out16_b, U64(T_MAX) * gv);
      const auto p16 = words({kh, hv, kd, vd, conv, 4U, T_MAX, word(1.0e-6f)});
      Encoder e20(ctx, libs, T_MAX, std::string("wi68a.rep20.") + fn_t16);
      auto &d20 = e20.emit("gdn_layer", fn_t16,
                           {.width = 8ULL * 128ULL, .height = hv}, {.width = 128U},
                           {{&qkv16_b, 0, qkv16_b.size()},
                            {&cw_b, 0, cw_b.size()},
                            {&hist_opt_b, 0, hist_opt_b.size()},
                            {&a16_b, 0, a16_b.size()},
                            {&b16_b, 0, b16_b.size()},
                            {&alog_b, 0, alog_b.size()},
                            {&dt_b, 0, dt_b.size()},
                            {&st_t16_b, 0, st_t16_b.size()},
                            {&z16_b, 0, z16_b.size()},
                            {&nw_b, 0, nw_b.size()},
                            {&out16_b, 0, out16_b.size()},
                            {&rqkv16_b, 0, rqkv16_b.size()},
                            {&rkeys16_b, 0, rkeys16_b.size()},
                            {&rdec16_b, 0, rdec16_b.size()},
                            {&rdel16_b, 0, rdel16_b.size()},
                            {&rec16_b, 0, rec16_b.size()},
                            {&done16_b, 0, done16_b.size()}});
      e20.dynamic(d20, 17U, p16, 6U);
      auto prof20 = e20.finish(icb_ok);
      for (int rep = 0; rep < 20; ++rep) {
        if (prof20.icb.has_value()) {
          (void)ctx.replay_icb(*prof20.icb);
        } else {
          const std::array calls{MetalCommandInvocation{
              .plan = &prof20.plan, .bindings = prof20.bindings, .parameters = &prof20.parameters}};
          (void)ctx.execute_batch(calls);
        }
      }
      require(read_u16_buf(out16_b, U64(T_MAX) * gv) == ref16_out,
              std::string(fn_t16) + ": 20-replay drifted");
      for (const std::byte bv : done16_b.read(0, done_p4_bytes)) {
        require(bv == std::byte{0}, std::string(fn_t16) + ": 20-replay left non-zero done_buf");
      }
      wi68a_t16[f16_state ? "f16_state" : "f32_state"] = {
          {"zero_ulp_out_and_4_replay_bufs", true},
          {"replays_20_ok", true},
          {"passed", true}};
    }
  }

  return {{"p4a1_max_bf16_ulp", p4a1_max_ulp_all},
          {"p4a1_max_state_diff", p4a1_max_state_diff},
          {"stress100_max_bf16_ulp", stress100_max_ulp},
          {"p4a2_t1_state_max_diff", f16_t1_state_max_diff},
          {"p4a2_t1_out_cosine", f16_t1_out_cos},
          {"p4a2_chunk_nax", chunk_nax_f16_stats},
          {"wi66_tree16_gdn", wi66_tree},
          {"wi68a_t16_gdn", wi68a_t16},
          {"pso_stats", pso_stats},
          {"bench_36l_icb", bench36},
          {"passed", true}};
}
} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 3)
      throw std::invalid_argument("tf_gdn_state_tests FIXTURES LIBRARIES");
    Json modes = Json::array();
    for (const char *name : {"affine", "mxfp4", "moe-affine", "moe-mxfp4"})
      modes.push_back(mode(argv[1], argv[2], name));
    Json p4a = run_p4a_verification(argv[2]);
    std::cout << Json({{"schema", "omlx-m5-p07-tf-state-v1"},
                       {"modes", modes},
                       {"p4a", p4a},
                       {"passed", true},
                       {"m5_device_qualified", false},
                       {"full_target_model_claimed", false}})
                     .dump(2)
              << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "P07-TF: " << e.what() << '\n';
    return 1;
  }
}
