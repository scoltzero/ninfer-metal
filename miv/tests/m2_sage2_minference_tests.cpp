// Module 2 Route B.1 (SageAttention2) & Route B.2 (MInference) Verification Gate:
//   1. Hardware Metal 4.1 cooperative_tensor identity & lane-coordinate probes
//      for INT8 16x32x128 and MXFP8 16x128x32 + <= 28.5 KiB SRAM assertions.
//   2. Inter-tile mu_K (+8/-8 bias) + 15x attention-sink outlier + valid_k=5
//      NaN/Inf page-tail trap regression test (0 NaNs, cos_sim >= 0.9992 on BOTH
//      MXFP8 and FP16 P x V, across both BF16 and Affine4Group128 KV!).
//   3. MInference Vertical-Slash retrieval gate at 16K and 64K with planted
//      vertical needle (pos=7777) & slash diagonals (lag=512 & non-local lag=2048)
//      verifying GQA max-pooling, active_indices retention, short-context bypass
//      (<4096), CacheBlend non-contiguous positions, and output cos_sim >= 0.995.

#include "attention_sage2.h"
#include "qwen4_index.h"
#include "omlx_m5/metal.h"
#include "omlx_m5/model_config.h"
#include "omlx_m5/quantization.h"
#include "omlx_m5/qwen_forward.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <nlohmann/json.hpp>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace omlx::m5;
using namespace omlx::m5::detail::forward;
using Json = nlohmann::json;

namespace {

void require(bool ok, const std::string &msg) {
  if (!ok) {
    throw std::runtime_error("M2-SAGE2-MINF FAIL: " + msg);
  }
}

struct ScopedEnv {
  std::string key;
  std::optional<std::string> prev;
  ScopedEnv(std::string k, const char *v) : key(std::move(k)) {
    if (const char *old = std::getenv(key.c_str()))
      prev = std::string(old);
    if (v)
      setenv(key.c_str(), v, 1);
    else
      unsetenv(key.c_str());
  }
  ~ScopedEnv() {
    if (prev)
      setenv(key.c_str(), prev->c_str(), 1);
    else
      unsetenv(key.c_str());
  }
};

std::vector<std::uint16_t> read_u16(const MetalBuffer &buf, U64 count) {
  const auto raw = buf.read(0, count * 2ULL);
  std::vector<std::uint16_t> out(count);
  std::memcpy(out.data(), raw.data(), count * 2ULL);
  return out;
}

std::vector<U32> read_u32(const MetalBuffer &buf, U64 count) {
  const auto raw = buf.read(0, count * 4ULL);
  std::vector<U32> out(count);
  std::memcpy(out.data(), raw.data(), count * 4ULL);
  return out;
}

std::vector<float> read_f32(const MetalBuffer &buf, U64 count) {
  const auto raw = buf.read(0, count * 4ULL);
  std::vector<float> out(count);
  std::memcpy(out.data(), raw.data(), count * 4ULL);
  return out;
}

U64 affine4_page_bytes(U32 page_tokens, U32 kvh, U32 hd) {
  const U64 vec_bytes = U64(hd / 2u) + 16ull;
  const U64 head_bytes = U64(page_tokens) * vec_bytes + 32ull;
  return U64(kvh) * head_bytes;
}

QwenModelConfig make_cfg(U32 qh, U32 kvh, U32 hd = 256u) {
  QwenModelConfig c{};
  c.hidden_size = 5120;
  c.num_attention_heads = qh;
  c.num_key_value_heads = kvh;
  c.head_dim = hd;
  c.partial_rotary_factor = 0.25;
  c.rope_theta = 1000000.0;
  c.rms_norm_eps = 1e-6;
  return c;
}

void exec_profile(const MetalContext &ctx, Profile &p) {
  const std::array calls{
      MetalCommandInvocation{.plan = &p.plan,
                             .bindings = p.bindings,
                             .parameters = &p.parameters}};
  static_cast<void>(ctx.execute_batch(calls));
}

struct MetricSummary {
  double cos_sim = 0.0;
  double max_abs = 0.0;
  double rel_l2 = 0.0;
  U64 non_finite = 0;
};

MetricSummary compare_bf16_vs_f32(std::span<const std::uint16_t> actual,
                                  std::span<const float> ref) {
  require(actual.size() == ref.size(), "compare size mismatch");
  double dot = 0.0, na = 0.0, nr = 0.0, err2 = 0.0, max_abs = 0.0;
  U64 nf = 0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double a = bf16_to_float(actual[i]);
    const double r = ref[i];
    if (!std::isfinite(a) || !std::isfinite(r)) {
      ++nf;
      continue;
    }
    dot += a * r;
    na += a * a;
    nr += r * r;
    const double d = std::abs(a - r);
    max_abs = std::max(max_abs, d);
    err2 += d * d;
  }
  MetricSummary m{};
  m.non_finite = nf;
  m.max_abs = max_abs;
  m.cos_sim = (na > 0.0 && nr > 0.0) ? (dot / std::sqrt(na * nr)) : 1.0;
  m.rel_l2 = std::sqrt(err2 / std::max(nr, 1e-12));
  return m;
}

MetricSummary compare_bf16_vs_bf16(std::span<const std::uint16_t> a,
                                   std::span<const std::uint16_t> b) {
  std::vector<float> bf(b.size());
  for (std::size_t i = 0; i < b.size(); ++i) {
    bf[i] = bf16_to_float(b[i]);
  }
  return compare_bf16_vs_f32(a, bf);
}

// ============================================================================
// Test 1: Hardware Identity & Lane-Coordinate Probes + SRAM <= 28.5 KiB Gate
// ============================================================================
Json test_hardware_probes_and_sram(const MetalContext &ctx,
                                   const std::filesystem::path &libs) {
  ctx.register_library(
      {.key = "m2.sage2", .path = libs / "omlx_m5_attention_sage2.metallib"});
  ctx.register_library(
      {.key = "m2.minf",
       .path = libs / "omlx_m5_attention_minference.metallib"});

  // 1A. Verify WP2.2 SRAM caps:
  //     - ALL attention_sage2.metal kernels <= 15.5 KiB (15,872 B)
  //     - ALL attention_minference.metal kernels <= 16.0 KiB (16,384 B)
  // Note: MTL_SHADER_VALIDATION=1 instruments TG memory (~2x static TG bytes).
  const char *sv_env = std::getenv("MTL_SHADER_VALIDATION");
  const bool sv_on = sv_env != nullptr && std::string_view(sv_env) != "0" &&
                     !std::string_view(sv_env).empty();
  const U64 sage2_sram_cap = sv_on ? 32768ULL : 15872ULL;
  const U64 minf_sram_cap = sv_on ? 32768ULL : 16384ULL;
  Json sram = Json::object();
  Json max_tptg = Json::object();
  for (const char *fn : {
           "omlx_m5_sage2_compute_valid_kv",
           "omlx_m5_sage2_prepare_k_affine4_g128_hd256",
           "omlx_m5_sage2_prepare_k_bf16_hd256",
       }) {
    const auto pi = ctx.warmup_pipeline(
        {.key = std::string("m2.s2.") + fn,
         .library_key = "m2.sage2",
         .function_name = fn,
         .variant = "v1"});
    require(pi.static_threadgroup_memory_bytes <= sage2_sram_cap,
            std::string(fn) + " exceeded 15.5 KiB SRAM cap: " +
                std::to_string(pi.static_threadgroup_memory_bytes));
    require(pi.max_threads_per_threadgroup >= 256ULL,
            std::string(fn) + " max_threads_per_threadgroup < 256: " +
                std::to_string(pi.max_threads_per_threadgroup));
    sram[fn] = pi.static_threadgroup_memory_bytes;
    max_tptg[fn] = pi.max_threads_per_threadgroup;
  }
  for (const char *fn : {
           "qwen4_index_scores_nax",
           "qwen4_sparse_attention_prefill_nax_affine4_planar_hd256",
           "qwen4_sparse_attention_prefill_nax_bf16_hd256",
           "qwen4_qsa_prefill_union_g4",
       }) {
    const auto pi = ctx.warmup_pipeline(
        {.key = std::string("m2.qsa.") + fn,
         .library_key = "m2.sage2",
         .function_name = fn,
         .variant = "v1"});
    require(pi.static_threadgroup_memory_bytes <= sage2_sram_cap,
            std::string(fn) + " exceeded 15.5 KiB SRAM cap: " +
                std::to_string(pi.static_threadgroup_memory_bytes));
    require(pi.max_threads_per_threadgroup >= 128ULL,
            std::string(fn) + " max_threads_per_threadgroup < 128: " +
                std::to_string(pi.max_threads_per_threadgroup));
    sram[fn] = pi.static_threadgroup_memory_bytes;
    max_tptg[fn] = pi.max_threads_per_threadgroup;
  }
  const U64 qsa_g4_sram_cap = sv_on ? 32768ULL : 14848ULL;
  for (const char *fn : {
           "qwen4_sparse_attention_prefill_g4_nax_affine4_planar_hd256",
           "qwen4_sparse_attention_prefill_g4_nax_bf16_hd256",
           "qwen4_sparse_attention_prefill_g4_nax_split_partial_affine4_planar_hd256",
           "qwen4_sparse_attention_prefill_g4_nax_split_partial_bf16_hd256",
       }) {
    const auto pi = ctx.warmup_pipeline(
        {.key = std::string("m2.qsa.") + fn,
         .library_key = "m2.sage2",
         .function_name = fn,
         .variant = "v1"});
    require(pi.static_threadgroup_memory_bytes <= qsa_g4_sram_cap,
            std::string(fn) + " exceeded 14.5 KiB SRAM cap: " +
                std::to_string(pi.static_threadgroup_memory_bytes));
    require(pi.max_threads_per_threadgroup >= 256ULL,
            std::string(fn) + " max_threads_per_threadgroup < 256: " +
                std::to_string(pi.max_threads_per_threadgroup));
    sram[fn] = pi.static_threadgroup_memory_bytes;
    max_tptg[fn] = pi.max_threads_per_threadgroup;
  }
  const U64 qsa_g4_gqa12_sram_cap = sv_on ? 32768ULL : 10800ULL;
  for (const char *fn : {
           "qwen4_sparse_attention_prefill_g4_gqa12_nax_affine4_planar_hd256",
           "qwen4_sparse_attention_prefill_g4_gqa12_nax_bf16_hd256",
       }) {
    const auto pi = ctx.warmup_pipeline(
        {.key = std::string("m2.qsa.") + fn,
         .library_key = "m2.sage2",
         .function_name = fn,
         .variant = "v1"});
    require(pi.static_threadgroup_memory_bytes <= qsa_g4_gqa12_sram_cap,
            std::string(fn) + " exceeded 10.8 KiB SRAM cap: " +
                std::to_string(pi.static_threadgroup_memory_bytes));
    require(pi.max_threads_per_threadgroup >= 384ULL,
            std::string(fn) + " max_threads_per_threadgroup < 384: " +
                std::to_string(pi.max_threads_per_threadgroup));
    sram[fn] = pi.static_threadgroup_memory_bytes;
    max_tptg[fn] = pi.max_threads_per_threadgroup;
  }
  for (const U32 wm : {2u}) {
    const U64 need_tptg = U64(wm) * 128ULL;
    for (const bool is_aff4 : {true, false}) {
      for (const Sage2PvMode pv : {Sage2PvMode::Mxfp8, Sage2PvMode::Fp16}) {
        for (const bool sp : {false, true}) {
          const char *fn = sage2_kernel_name(wm, is_aff4, pv, sp);
          const auto pi = ctx.warmup_pipeline(
              {.key = std::string("m2.s2.") + fn,
               .library_key = "m2.sage2",
               .function_name = fn,
               .variant = "v1"});
          require(pi.static_threadgroup_memory_bytes <= sage2_sram_cap,
                  std::string(fn) + " exceeded 15.5 KiB SRAM cap: " +
                      std::to_string(pi.static_threadgroup_memory_bytes));
          require(pi.max_threads_per_threadgroup >= need_tptg,
                  std::string(fn) + " max_threads_per_threadgroup < " +
                      std::to_string(need_tptg) + ": " +
                      std::to_string(pi.max_threads_per_threadgroup));
          sram[fn] = pi.static_threadgroup_memory_bytes;
          max_tptg[fn] = pi.max_threads_per_threadgroup;
        }
      }
    }
  }
  for (const char *fn : {
           "omlx_m5_minference_probe_stats_i8",
           "omlx_m5_minference_probe_reduce_and_clear",
           "omlx_m5_minference_probe_accum_i8",
           "omlx_m5_minference_select_topk",
           "omlx_m5_minference_build_indices",
       }) {
    const auto pi = ctx.warmup_pipeline(
        {.key = std::string("m2.mf.") + fn,
         .library_key = "m2.minf",
         .function_name = fn,
         .variant = "v1"});
    require(pi.static_threadgroup_memory_bytes <= minf_sram_cap,
            std::string(fn) + " exceeded 16.0 KiB SRAM cap: " +
                std::to_string(pi.static_threadgroup_memory_bytes));
    require(pi.max_threads_per_threadgroup >= 256ULL,
            std::string(fn) + " max_threads_per_threadgroup < 256: " +
                std::to_string(pi.max_threads_per_threadgroup));
    if (std::string_view(fn) == "omlx_m5_minference_build_indices" && !sv_on) {
      require(pi.static_threadgroup_memory_bytes <= 2048ULL,
              "minference_build_indices exceeded 2 KiB SRAM cap: " +
                  std::to_string(pi.static_threadgroup_memory_bytes));
    }
    sram[fn] = pi.static_threadgroup_memory_bytes;
    max_tptg[fn] = pi.max_threads_per_threadgroup;
  }

  // 1B. INT8 16x32x128 Identity & Exact Matrix Multiply Probe
  std::vector<std::int8_t> q_i8(16 * 128);
  std::vector<std::int8_t> k_i8(32 * 128);
  for (int r = 0; r < 16; ++r)
    for (int d = 0; d < 128; ++d)
      q_i8[r * 128 + d] = std::int8_t(((r * 13 + d * 7 + 5) % 251) - 125);
  for (int c = 0; c < 32; ++c)
    for (int d = 0; d < 128; ++d)
      k_i8[c * 128 + d] = std::int8_t(((c * 19 + d * 11 + 3) % 251) - 125);

  const auto qb = ctx.upload(std::as_bytes(std::span(q_i8)));
  const auto kb = ctx.upload(std::as_bytes(std::span(k_i8)));
  auto sb = ctx.make_buffer(16 * 32 * sizeof(std::int32_t));
  auto cb = ctx.make_buffer(32 * 16 * 2 * sizeof(U32));
  Encoder e_i8(ctx, libs, 16u, "m2.probe.int8");
  auto &d_i8 = e_i8.emit("attention_sage2", "omlx_m5_sage2_probe_int8_16x32x128",
                         {.width = 32u}, {.width = 32u},
                         {{&qb, 0, qb.size()},
                          {&kb, 0, kb.size()},
                          {&sb, 0, sb.size()},
                          {&cb, 0, cb.size()}});
  e_i8.dynamic(d_i8, 4, words({0u}));
  auto p_i8 = e_i8.finish();
  exec_profile(ctx, p_i8);

  const auto s_raw = sb.read(0, sb.size());
  std::vector<std::int32_t> s_gpu(16 * 32);
  std::memcpy(s_gpu.data(), s_raw.data(), s_raw.size());
  for (int r = 0; r < 16; ++r) {
    for (int c = 0; c < 32; ++c) {
      std::int32_t ref = 0;
      for (int d = 0; d < 128; ++d) {
        ref += std::int32_t(q_i8[r * 128 + d]) * std::int32_t(k_i8[c * 128 + d]);
      }
      require(s_gpu[r * 32 + c] == ref,
              "INT8 16x32x128 probe mismatch at (" + std::to_string(r) + "," +
                  std::to_string(c) + "): got " +
                  std::to_string(s_gpu[r * 32 + c]) + " vs " +
                  std::to_string(ref));
    }
  }
  const auto coords = read_u32(cb, 32 * 16 * 2);
  std::vector<int> visit(16 * 32, 0);
  for (int idx = 0; idx < 32 * 16; ++idx) {
    const U32 r = coords[idx * 2];
    const U32 c = coords[idx * 2 + 1];
    require(r < 16u && c < 32u, "INT8 probe coordinate out of bounds");
    ++visit[r * 32 + c];
  }
  for (int x : visit) {
    require(x == 1, "INT8 cooperative_tensor coordinate coverage not bijective");
  }

  // 1C. MXFP8 16x128x32 Probe (multi-scale channels varying 100x!)
  std::vector<float> p_mat(16 * 32);
  std::vector<float> v_mat(32 * 128);
  for (int r = 0; r < 16; ++r) {
    float row_sum = 0.0f;
    for (int k = 0; k < 32; ++k) {
      const float x = std::exp(float(((r * 5 + k * 7) % 13) - 6) * 0.25f);
      p_mat[r * 32 + k] = x;
      row_sum += x;
    }
    for (int k = 0; k < 32; ++k) p_mat[r * 32 + k] /= row_sum;
  }
  for (int k = 0; k < 32; ++k) {
    for (int d = 0; d < 128; ++d) {
      const float ch_scale = (d % 16 == 0) ? 10.0f : ((d % 7 == 0) ? 0.1f : 1.0f);
      const float val = float(((k * 23 + d * 17 + 9) % 101) - 50) / 50.0f;
      v_mat[k * 128 + d] = val * ch_scale;
    }
  }
  const auto pb_mx = ctx.upload(std::as_bytes(std::span(p_mat)));
  const auto vb_mx = ctx.upload(std::as_bytes(std::span(v_mat)));
  auto ob_mx = ctx.make_buffer(16 * 128 * sizeof(float));
  Encoder e_mx(ctx, libs, 16u, "m2.probe.mxfp8");
  auto &d_mx = e_mx.emit("attention_sage2", "omlx_m5_sage2_probe_mxfp8_16x128x32",
                         {.width = 32u}, {.width = 32u},
                         {{&pb_mx, 0, pb_mx.size()},
                          {&vb_mx, 0, vb_mx.size()},
                          {&ob_mx, 0, ob_mx.size()}});
  e_mx.dynamic(d_mx, 3, words({0u}));
  auto p_mx = e_mx.finish();
  exec_profile(ctx, p_mx);

  const auto o_gpu = read_f32(ob_mx, 16 * 128);
  // Compute both exact FP32 reference and exact IEEE FP8-E4M3 x MXFP8-UE8M0 reference.
  auto quant_fp8_e4m3 = [](float x) -> float {
    const float s = (x < 0.0f) ? -1.0f : 1.0f;
    const float ax = std::abs(x);
    if (ax == 0.0f) return 0.0f;
    const int e = std::clamp(int(std::floor(std::log2(ax))), -6, 8);
    const float step = std::ldexp(1.0f, e - 3);
    const float q = std::min(448.0f, std::rint(ax / step) * step);
    return s * q;
  };
  std::vector<float> p_q(16 * 32), v_q(32 * 128);
  for (int i = 0; i < 16 * 32; ++i) {
    p_q[i] = quant_fp8_e4m3(p_mat[i] * 448.0f) / 448.0f;
  }
  for (int d = 0; d < 128; ++d) {
    float vmax = 0.0f;
    for (int k = 0; k < 32; ++k) vmax = std::max(vmax, std::abs(v_mat[k * 128 + d]));
    const int exp = int(std::ceil(std::log2(double(vmax) / 448.0)));
    const float sc = float(std::ldexp(1.0, exp));
    for (int k = 0; k < 32; ++k) {
      v_q[k * 128 + d] = quant_fp8_e4m3(v_mat[k * 128 + d] / sc) * sc;
    }
  }
  double dot = 0.0, ng = 0.0, nr = 0.0;
  double q_max_abs = 0.0;
  for (int r = 0; r < 16; ++r) {
    for (int d = 0; d < 128; ++d) {
      double ref = 0.0;
      double ref_q = 0.0;
      for (int k = 0; k < 32; ++k) {
        ref += double(p_mat[r * 32 + k]) * double(v_mat[k * 128 + d]);
        ref_q += double(p_q[r * 32 + k]) * double(v_q[k * 128 + d]);
      }
      const double g = o_gpu[r * 128 + d];
      require(std::isfinite(g), "MXFP8 probe produced non-finite value");
      dot += g * ref;
      ng += g * g;
      nr += ref * ref;
      q_max_abs = std::max(q_max_abs, std::abs(g - ref_q));
    }
  }
  const double mxfp8_cos = dot / std::sqrt(ng * nr);
  require(mxfp8_cos >= 0.998 && q_max_abs <= 1e-4,
          "MXFP8 16x128x32 probe mismatch: cos_sim=" + std::to_string(mxfp8_cos) +
              " q_max_abs=" + std::to_string(q_max_abs));

  // 1D. Mixed INT8 x FP32 -> FP32 16x16x128 Delta NAX Probe
  std::vector<float> mu_mat(16 * 128);
  for (int b = 0; b < 16; ++b)
    for (int d = 0; d < 128; ++d)
      mu_mat[b * 128 + d] =
          float(((b * 37 + d * 13 + 11) % 201) - 100) * 0.08f;
  const auto mub = ctx.upload(std::as_bytes(std::span(mu_mat)));
  auto db_out = ctx.make_buffer(16 * 16 * sizeof(float));
  auto fb_out = ctx.make_buffer(4 * sizeof(U32));
  Encoder e_del(ctx, libs, 16u, "m2.probe.delta");
  auto &d_del = e_del.emit("attention_sage2", "omlx_m5_sage2_probe_delta_16x16x128",
                           {.width = 32u}, {.width = 32u},
                           {{&qb, 0, qb.size()},
                            {&mub, 0, mub.size()},
                            {&db_out, 0, db_out.size()},
                            {&fb_out, 0, fb_out.size()}});
  e_del.dynamic(d_del, 4, words({0u}));
  auto p_del = e_del.finish();
  exec_profile(ctx, p_del);

  const auto d_gpu = read_f32(db_out, 16 * 16);
  const auto d_flags = read_u32(fb_out, 4);
  double delta_max_abs = 0.0;
  for (int r = 0; r < 16; ++r) {
    for (int b = 0; b < 16; ++b) {
      double ref = 0.0;
      for (int d = 0; d < 128; ++d) {
        ref += double(q_i8[r * 128 + d]) * double(mu_mat[b * 128 + d]);
      }
      require(std::isfinite(d_gpu[r * 16 + b]), "Delta probe non-finite");
      delta_max_abs = std::max(delta_max_abs, std::abs(double(d_gpu[r * 16 + b]) - ref));
    }
  }
  require(delta_max_abs <= 1e-2,
          "INT8xFP32 16x16x128 Delta probe mismatch: max_abs=" +
              std::to_string(delta_max_abs));

  return {{"int8_16x32x128_exact", true},
          {"int8_coords_bijective", true},
          {"delta_16x16x128_max_abs", delta_max_abs},
          {"delta_ct_q_matches_mu", d_flags[0] != 0u},
          {"delta_ct_q_cap", d_flags[1]},
          {"delta_ct_qm_cap", d_flags[2]},
          {"delta_ct_df_cap", d_flags[3]},
          {"mxfp8_16x128x32_cos_sim", mxfp8_cos},
          {"mxfp8_16x128x32_exact_q_max_abs", q_max_abs},
          {"all_sage2_sram_le_15_5kib", true},
          {"all_minf_sram_le_16_0kib", true},
          {"sram_bytes", sram},
          {"max_threads_per_threadgroup", max_tptg}};
}

// ============================================================================
// Test 2: Inter-Tile mu_K (+8/-8 bias) + 15x Sink Outlier + valid_k=5 NaN Tail
// ============================================================================
Json test_mu_k_sink_nan_trap(const MetalContext &ctx,
                             const std::filesystem::path &libs, U32 qh, U32 kvh,
                             bool is_affine4, U32 history = 101u) {
  constexpr U32 hd = 256u;
  constexpr U32 page_tokens = 64u;
  // Default history=101, tokens=64 -> total_kv=165 (5*32+5, valid_k=5).
  // Also tested with history=549 -> total_kv=613 (19*32+5, crossing 16-block Delta boundary!).
  constexpr U32 tokens = 64u;
  const U32 total_kv = history + tokens;
  const U32 pages = (total_kv + page_tokens - 1u) / page_tokens;

  const auto cfg = make_cfg(qh, kvh, hd);
  const U32 q_stride = qh * hd * 2u;
  const U32 kv_width = kvh * hd;

  std::vector<U32> positions(tokens);
  for (U32 t = 0; t < tokens; ++t) positions[t] = history + t;
  std::vector<U32> page_table(pages);
  std::iota(page_table.begin(), page_table.end(), 0u);
  std::reverse(page_table.begin(), page_table.end());

  std::vector<std::uint16_t> query(U64(tokens) * q_stride);
  for (U32 t = 0; t < tokens; ++t) {
    for (U32 h = 0; h < qh; ++h) {
      const U64 base = U64(t) * q_stride + U64(h) * 2u * hd;
      for (U32 d = 0; d < hd; ++d) {
        // Post-RMSNorm scale (~O(1)) so softmax has realistic attention sharpness
        // while still stressing +8/-8 inter-tile mu_K shifts and 15x sink outlier.
        const float qv =
            float(((t * 17u + h * 29u + d * 13u + 7u) % 251u) - 125.0f) / 96.0f;
        const float gv =
            float(((t * 11u + h * 19u + d * 5u + 3u) % 211u) - 105.0f) / 128.0f;
        query[base + d] = float_to_bf16(qv);
        query[base + hd + d] = float_to_bf16(gv);
      }
    }
  }

  // Construct adversarial KV:
  //   - Tile 0 (pos 0..31):  +8.0f channel bias on d in [64..256), PLUS 15x outlier at sink pos=0!
  //   - Tile 1 (pos 32..63): -8.0f channel bias on d in [64..256)!
  //   - Tile 2 (pos 64..95): +6.0f bias; Tile 3: -6.0f bias; Tile 4: +4.0f; Tile 5 (valid_k=5): -4.0f
  std::vector<std::uint16_t> raw_k(U64(total_kv) * kv_width);
  std::vector<std::uint16_t> raw_v(U64(total_kv) * kv_width);
  for (U32 pos = 0; pos < total_kv; ++pos) {
    const U32 tile = pos / 32u;
    float tile_bias = 0.0f;
    const U32 tmod = tile % 6u;
    if (tmod == 0u) tile_bias = +8.0f;
    else if (tmod == 1u) tile_bias = -8.0f;
    else if (tmod == 2u) tile_bias = +6.0f;
    else if (tmod == 3u) tile_bias = -6.0f;
    else if (tmod == 4u) tile_bias = +4.0f;
    else tile_bias = -4.0f;

    for (U32 h = 0; h < kvh; ++h) {
      const U64 base = (U64(pos) * kvh + h) * hd;
      for (U32 d = 0; d < hd; ++d) {
        float kv =
            float(((pos * 23u + h * 37u + d * 11u + 19u) % 251u) - 125.0f) /
            128.0f;
        if (pos == 0u) {
          // 15x attention-sink outlier norm on token j=0!
          kv *= 15.0f;
        }
        if (d >= 64u) {
          // Alternating +8 / -8 persistent channel bias per tile!
          const float sign_d = ((d & 1u) == 0u) ? 1.0f : -1.0f;
          kv += tile_bias * sign_d * 0.25f;
          if (d >= 64u && d < 80u) {
            kv += tile_bias; // Exact +8.0 / -8.0 strong bias on 16 channels!
          }
        }
        // Structured + pseudo-random V activations (realistic LLM value distribution
        // without artificial 21x white-noise cancellation).
        const float v_struct =
            0.45f * std::sin(0.07f * float(d) + 0.3f * float(h) +
                             0.25f * float(tile));
        const float vv =
            v_struct +
            float(((pos * 13u + h * 41u + d * 7u + 29u) % 251u) - 125.0f) /
                160.0f;
        raw_k[base + d] = float_to_bf16(kv);
        raw_v[base + d] = float_to_bf16(vv);
      }
    }
  }

  const auto qb = ctx.upload(std::as_bytes(std::span(query)));
  const auto ptb = ctx.upload(std::as_bytes(std::span(page_table)));
  const auto posb = ctx.upload(std::as_bytes(std::span(positions)));
  const auto ref_of = [](const MetalBuffer &b) { return Ref{&b, 0u, b.size()}; };

  std::optional<MetalBuffer> kb_storage, vb_storage;
  if (!is_affine4) {
    // Poison unwritten tail slots (pos 165..191 -> slots 5..31 of kb=5!) with BF16 NaN!
    std::vector<std::uint16_t> paged_k(U64(pages) * page_tokens * kv_width,
                                       0x7fc0u);
    std::vector<std::uint16_t> paged_v(paged_k.size(), 0x7fc0u);
    for (U32 pos = 0; pos < total_kv; ++pos) {
      const U64 phys = U64(page_table[pos / page_tokens]) * page_tokens +
                       (pos % page_tokens);
      std::copy_n(raw_k.begin() + U64(pos) * kv_width, kv_width,
                  paged_k.begin() + phys * kv_width);
      std::copy_n(raw_v.begin() + U64(pos) * kv_width, kv_width,
                  paged_v.begin() + phys * kv_width);
    }
    // Also inject +Inf in a few unwritten tail slots to test Inf guarding too.
    const U64 tail_phys = U64(page_table[total_kv / page_tokens]) * page_tokens +
                          (total_kv % page_tokens);
    paged_k[tail_phys * kv_width] = 0x7f80u;
    paged_v[tail_phys * kv_width] = 0x7f80u;
    kb_storage.emplace(ctx.upload(std::as_bytes(std::span(paged_k))));
    vb_storage.emplace(ctx.upload(std::as_bytes(std::span(paged_v))));
  } else {
    const U64 pbytes = affine4_page_bytes(page_tokens, kvh, hd);
    // Poison entire slab with 0x7e (half NaN = 0x7e7e) -> unwritten meta scale/zero = NaN!
    std::vector<std::uint8_t> poison(U64(pages) * pbytes, 0x7eu);
    kb_storage.emplace(ctx.upload(std::as_bytes(std::span(poison))));
    vb_storage.emplace(ctx.upload(std::as_bytes(std::span(poison))));

    const auto k_in = ctx.upload(std::as_bytes(std::span(raw_k)));
    const auto v_in = ctx.upload(std::as_bytes(std::span(raw_v)));
    const auto app_params =
        words({qh, kvh, hd, total_kv, 0u, pages * page_tokens, page_tokens,
               pages, q_stride, hd * 2u, kv_width, kv_width, q_stride, hd * 2u});
    Encoder enc_app(ctx, libs, total_kv, "m2.trap.aff4.append");
    emit_paged_kv_append_affine4_g128(enc_app, cfg, total_kv, ref_of(k_in),
                                      ref_of(v_in), ref_of(*kb_storage),
                                      ref_of(*vb_storage), ref_of(ptb),
                                      app_params);
    auto prof_app = enc_app.finish();
    exec_profile(ctx, prof_app);
  }

  const auto params = words({qh, kvh, hd, tokens, history, pages * page_tokens,
                             page_tokens, pages, q_stride, hd * 2u, kv_width,
                             kv_width, q_stride, hd * 2u});

  // Reference exact attention output on the exact same paged KV slab:
  // Use Apple10 NAX Flash-Prefill on M5 (Apple10+), or portable exact SIMD32 /
  // FOSCAR NAX Chunk16 on M4 (Apple9, where Frag16x16 lane layout differs).
  const bool use_apple10_flash_ref =
      ctx.capabilities().device_name.starts_with("Apple M5") ||
      ctx.capabilities().profile.probe.apple_gpu_family >= 10;
  auto out_exact = ctx.make_buffer(U64(tokens) * qh * hd * 2ULL);
  Encoder enc_ex(ctx, libs, tokens, "m2.trap.exact");
  if (is_affine4) {
    if (use_apple10_flash_ref) {
      emit_paged_flash_prefill_affine4_g128(
          enc_ex, cfg, tokens, ref_of(qb), sub(ref_of(qb), hd * 2u),
          ref_of(*kb_storage), ref_of(*vb_storage), ref_of(out_exact),
          ref_of(ptb), ref_of(posb), params);
    } else {
      emit_paged_attention_affine4_g128(
          enc_ex, cfg, tokens, /*split=*/false, total_kv, pages * page_tokens,
          pages, ref_of(qb), sub(ref_of(qb), hd * 2u), ref_of(*kb_storage),
          ref_of(*vb_storage), ref_of(out_exact), ref_of(ptb), ref_of(posb),
          Ref{}, Ref{}, Ref{}, params);
    }
  } else {
    if (use_apple10_flash_ref) {
      emit_paged_flash_prefill_nax(
          enc_ex, cfg, tokens, ref_of(qb), sub(ref_of(qb), hd * 2u),
          ref_of(*kb_storage), ref_of(*vb_storage), ref_of(out_exact),
          ref_of(ptb), ref_of(posb), params);
    } else {
      emit_paged_causal_attention_exact_gqa(
          enc_ex, ctx, libs, cfg, tokens, /*strict_two_pass=*/false, ref_of(qb),
          sub(ref_of(qb), hd * 2u), ref_of(*kb_storage), ref_of(*vb_storage),
          ref_of(out_exact), ref_of(ptb), ref_of(posb), params);
    }
  }
  auto prof_ex = enc_ex.finish();
  exec_profile(ctx, prof_ex);
  const U64 out_elems = U64(tokens) * qh * hd;
  const auto exact_bits = read_u16(out_exact, out_elems);

  // Also compute independent FP32 reference for BF16 KV so we don't rely solely on GPU ref.
  std::vector<float> fp32_ref;
  if (!is_affine4) {
    fp32_ref.resize(out_elems, 0.0f);
    for (U32 tok = 0; tok < tokens; ++tok) {
      const U32 qpos = positions[tok];
      for (U32 h = 0; h < qh; ++h) {
        const U32 kvh_i = h / (qh / kvh);
        std::vector<double> sc(qpos + 1u);
        double mx = -INFINITY;
        for (U32 p = 0; p <= qpos; ++p) {
          double dot = 0.0;
          const U64 qb_off = U64(tok) * q_stride + U64(h) * 2u * hd;
          const U64 kb_off = (U64(p) * kvh + kvh_i) * hd;
          for (U32 d = 0; d < hd; ++d) {
            dot += double(bf16_to_float(query[qb_off + d])) *
                   double(bf16_to_float(raw_k[kb_off + d]));
          }
          sc[p] = dot / std::sqrt(double(hd));
          mx = std::max(mx, sc[p]);
        }
        double denom = 0.0;
        std::vector<double> acc(hd, 0.0);
        for (U32 p = 0; p <= qpos; ++p) {
          const double w = std::exp(sc[p] - mx);
          denom += w;
          const U64 vb_off = (U64(p) * kvh + kvh_i) * hd;
          for (U32 d = 0; d < hd; ++d) {
            acc[d] += w * double(bf16_to_float(raw_v[vb_off + d]));
          }
        }
        const U64 gb_off = U64(tok) * q_stride + U64(h) * 2u * hd + hd;
        const U64 ob_off = (U64(tok) * qh + h) * hd;
        for (U32 d = 0; d < hd; ++d) {
          const double g = bf16_to_float(query[gb_off + d]);
          fp32_ref[ob_off + d] = float((acc[d] / denom) / (1.0 + std::exp(-g)));
        }
      }
    }
  }

  const auto kv_ws_lo = plan_sage2_kv_workspace(kvh, total_kv);
  auto kv_ws = ctx.make_private_buffer(kv_ws_lo.total_bytes);

  Json modes = Json::object();
  for (const char *mode_str : {"fp16", "mxfp8"}) {
    ScopedEnv env_pv("OMLX_M5_SAGE2_PV_MODE", mode_str);
    auto out_s2 = ctx.make_buffer(out_elems * 2ULL);
    Encoder enc_s2(ctx, libs, tokens, std::string("m2.trap.sage2.") + mode_str);
    // Also verify short-context MInference bypass (total_kv < 4096):
    // exactly 3 dispatches (compute_valid_kv + prepare_k + sage2_attn, 0 MInf)!
    emit_paged_flash_prefill_sage2(
        enc_s2, cfg, tokens, total_kv, is_affine4, /*sparse_minference=*/true,
        ref_of(qb), sub(ref_of(qb), hd * 2u), ref_of(*kb_storage),
        ref_of(*vb_storage), ref_of(out_s2), ref_of(ptb), ref_of(posb), params,
        ref_of(kv_ws), kv_ws_lo);
    auto prof_s2 = enc_s2.finish();
    require(prof_s2.plan.dispatch_count() == 3u,
            "Short-context (<4096) MInference bypass failed: dispatches=" +
                std::to_string(prof_s2.plan.dispatch_count()));
    require(prof_s2.attention_kernel.find(mode_str) != std::string::npos,
            "OMLX_M5_SAGE2_PV_MODE=" + std::string(mode_str) +
                " did not select matching kernel: " + prof_s2.attention_kernel);
    exec_profile(ctx, prof_s2);

    const auto s2_bits = read_u16(out_s2, out_elems);
    const auto m_exact = compare_bf16_vs_bf16(s2_bits, exact_bits);
    require(m_exact.non_finite == 0u,
            "Sage2 produced NaN/Inf on valid_k=5 NaN-tail trap (" +
                std::string(mode_str) + ")");
    require(m_exact.cos_sim >= 0.9992,
            "Sage2 mu_K/sink trap cos_sim < 0.9992 (" + std::string(mode_str) +
                ", kv=" + (is_affine4 ? "affine4" : "bf16") +
                "): " + std::to_string(m_exact.cos_sim));
    double fp32_cos = m_exact.cos_sim;
    if (!is_affine4) {
      const auto m_fp32 = compare_bf16_vs_f32(s2_bits, fp32_ref);
      require(m_fp32.non_finite == 0u && m_fp32.cos_sim >= 0.9992,
              "Sage2 vs FP32 exact cos_sim < 0.9992 (" + std::string(mode_str) +
                  "): " + std::to_string(m_fp32.cos_sim));
      fp32_cos = m_fp32.cos_sim;
    }

    modes[mode_str] = {{"kernel", prof_s2.attention_kernel},
                       {"non_finite", m_exact.non_finite},
                       {"cos_sim_vs_exact", m_exact.cos_sim},
                       {"cos_sim_vs_fp32", fp32_cos},
                       {"max_abs", m_exact.max_abs},
                       {"short_ctx_minf_bypassed", true}};
  }

  return {{"qh", qh},
          {"kvh", kvh},
          {"kv", is_affine4 ? "affine4_g128" : "bf16"},
          {"valid_k_tail", 5u},
          {"modes", modes}};
}

// ============================================================================
// Test 3: MInference Synthetic Vertical Needle (pos=7777) & Slash (lag=512 &
//         non-local lag=2048) Retrieval Test at 16K & 64K
// ============================================================================
Json test_minference_needle_slash(const MetalContext &ctx,
                                  const std::filesystem::path &libs,
                                  U32 total_kv, U32 tokens, bool is_affine4,
                                  bool non_contiguous_pos = false) {
  constexpr U32 qh = 24u;
  constexpr U32 kvh = 4u;
  constexpr U32 repeat = 6u;
  constexpr U32 hd = 256u;
  constexpr U32 page_tokens = 64u;
  constexpr U32 kNeedlePos = 7777u;
  constexpr U32 kNeedleBlk = kNeedlePos / 32u; // 243
  constexpr U32 kSlashLagShort = 512u;         // delta = 16 (covered by N_local=32)
  constexpr U32 kSlashLagFar = 2048u;          // delta = 64 (> N_local=32 -> must be selected by Top-K_S!)

  const auto cfg = make_cfg(qh, kvh, hd);
  const U32 span = non_contiguous_pos ? (tokens * 2u) : tokens;
  const U32 history = total_kv - span;
  const U32 pages = (total_kv + page_tokens - 1u) / page_tokens;
  const U32 q_stride = qh * hd * 2u;
  const U32 kv_width = kvh * hd;

  std::vector<U32> positions(tokens);
  for (U32 t = 0; t < tokens; ++t) {
    positions[t] = non_contiguous_pos ? (history + t * 2u) : (history + t);
  }
  std::vector<U32> page_table(pages);
  std::iota(page_table.begin(), page_table.end(), 0u);
  std::reverse(page_table.begin(), page_table.end());

  // Construct orthonormal template directions for:
  //   - Vertical needle (aligned with query head g=2 ONLY -> tests GQA max_g pooling!)
  //   - Far slash lag=2048 (aligned with query head g=4 ONLY -> tests GQA max_g pooling + Top-K_S!)
  //   - Short slash lag=512 (aligned with query head g=1)
  //   - Attention sink pos < 4 (aligned with heads g=0,3,5 -> tests mandatory N_sink=4!)
  std::array<float, hd> dir_needle{}, dir_slash_far{}, dir_slash_short{},
      dir_sink{};
  for (U32 d = 0; d < hd; ++d) {
    dir_needle[d] = (d < 64u) ? ((d & 1u) ? 0.5f : -0.5f) : 0.0f;
    dir_slash_far[d] = (d >= 64u && d < 128u) ? ((d & 2u) ? 0.5f : -0.5f) : 0.0f;
    dir_slash_short[d] = (d >= 128u && d < 192u) ? ((d & 1u) ? 0.5f : -0.5f) : 0.0f;
    dir_sink[d] = (d >= 192u) ? ((d & 2u) ? 0.5f : -0.5f) : 0.0f;
  }

  std::vector<std::uint16_t> query(U64(tokens) * q_stride);
  for (U32 t = 0; t < tokens; ++t) {
    for (U32 h = 0; h < qh; ++h) {
      const U32 g = h % repeat;
      const U64 base = U64(t) * q_stride + U64(h) * 2u * hd;
      for (U32 d = 0; d < hd; ++d) {
        float qv =
            float(int((t * 13u + h * 7u + d * 11u) % 65u) - 32) / 256.0f;
        if (g == 2u) qv += 3.5f * dir_needle[d];
        else if (g == 4u) qv += 3.5f * dir_slash_far[d];
        else if (g == 1u) qv += 3.0f * dir_slash_short[d];
        else qv += 3.5f * dir_sink[d];
        query[base + d] = float_to_bf16(qv);
        query[base + hd + d] = float_to_bf16(0.5f);
      }
    }
  }

  std::vector<std::uint16_t> raw_k(U64(total_kv) * kv_width);
  std::vector<std::uint16_t> raw_v(U64(total_kv) * kv_width);
  for (U32 pos = 0; pos < total_kv; ++pos) {
    const bool is_needle = (pos == kNeedlePos);
    const bool is_slash_far =
        (pos + kSlashLagFar >= history && pos + kSlashLagFar < total_kv);
    const bool is_slash_short =
        (pos + kSlashLagShort >= history && pos + kSlashLagShort < total_kv);
    for (U32 h = 0; h < kvh; ++h) {
      const U64 base = (U64(pos) * kvh + h) * hd;
      for (U32 d = 0; d < hd; ++d) {
        float kv =
            float(int((pos * 19u + h * 29u + d * 5u) % 65u) - 32) / 256.0f;
        float vv =
            float(int((pos * 7u + h * 17u + d * 13u) % 65u) - 32) / 256.0f;
        if (pos < 4u) {
          // Strong attention sink (realistic LLM streaming/sink pattern)
          kv += 4.5f * dir_sink[d];
          vv += (d >= 192u) ? 1.5f : -0.5f;
        }
        if (is_needle) {
          kv += 4.5f * dir_needle[d];
          vv = (d < 64u) ? 2.5f : -1.5f;
        }
        if (is_slash_far) {
          kv += 4.5f * dir_slash_far[d];
          vv += (d >= 64u && d < 128u) ? 2.0f : 0.0f;
        }
        if (is_slash_short) {
          kv += 4.0f * dir_slash_short[d];
          vv += (d >= 128u && d < 192u) ? 1.8f : 0.0f;
        }
        raw_k[base + d] = float_to_bf16(kv);
        raw_v[base + d] = float_to_bf16(vv);
      }
    }
  }

  const auto qb = ctx.upload(std::as_bytes(std::span(query)));
  const auto ptb = ctx.upload(std::as_bytes(std::span(page_table)));
  const auto posb = ctx.upload(std::as_bytes(std::span(positions)));
  const auto ref_of = [](const MetalBuffer &b) { return Ref{&b, 0u, b.size()}; };

  std::optional<MetalBuffer> kb_storage, vb_storage;
  if (!is_affine4) {
    std::vector<std::uint16_t> paged_k(U64(pages) * page_tokens * kv_width,
                                       0x7fc0u);
    std::vector<std::uint16_t> paged_v(paged_k.size(), 0x7fc0u);
    for (U32 pos = 0; pos < total_kv; ++pos) {
      const U64 phys = U64(page_table[pos / page_tokens]) * page_tokens +
                       (pos % page_tokens);
      std::copy_n(raw_k.begin() + U64(pos) * kv_width, kv_width,
                  paged_k.begin() + phys * kv_width);
      std::copy_n(raw_v.begin() + U64(pos) * kv_width, kv_width,
                  paged_v.begin() + phys * kv_width);
    }
    kb_storage.emplace(ctx.upload(std::as_bytes(std::span(paged_k))));
    vb_storage.emplace(ctx.upload(std::as_bytes(std::span(paged_v))));
  } else {
    const U64 pbytes = affine4_page_bytes(page_tokens, kvh, hd);
    kb_storage.emplace(ctx.make_buffer(U64(pages) * pbytes));
    vb_storage.emplace(ctx.make_buffer(U64(pages) * pbytes));
    const auto k_in = ctx.upload(std::as_bytes(std::span(raw_k)));
    const auto v_in = ctx.upload(std::as_bytes(std::span(raw_v)));
    const auto app_params =
        words({qh, kvh, hd, total_kv, 0u, pages * page_tokens, page_tokens,
               pages, q_stride, hd * 2u, kv_width, kv_width, q_stride, hd * 2u});
    Encoder enc_app(ctx, libs, total_kv, "m2.minf.aff4.append");
    emit_paged_kv_append_affine4_g128(enc_app, cfg, total_kv, ref_of(k_in),
                                      ref_of(v_in), ref_of(*kb_storage),
                                      ref_of(*vb_storage), ref_of(ptb),
                                      app_params);
    auto prof_app = enc_app.finish();
    exec_profile(ctx, prof_app);
  }

  const auto params = words({qh, kvh, hd, tokens, history, pages * page_tokens,
                             page_tokens, pages, q_stride, hd * 2u, kv_width,
                             kv_width, q_stride, hd * 2u});

  // 1. Exact dense reference (Apple10 Flash-NAX on M5; portable exact on Apple9 M4)
  const bool use_apple10_flash_ref =
      ctx.capabilities().device_name.starts_with("Apple M5") ||
      ctx.capabilities().profile.probe.apple_gpu_family >= 10;
  const U64 out_elems = U64(tokens) * qh * hd;
  auto out_dense = ctx.make_buffer(out_elems * 2ULL);
  Encoder enc_d(ctx, libs, tokens, "m2.minf.dense");
  if (is_affine4) {
    if (use_apple10_flash_ref) {
      emit_paged_flash_prefill_affine4_g128(
          enc_d, cfg, tokens, ref_of(qb), sub(ref_of(qb), hd * 2u),
          ref_of(*kb_storage), ref_of(*vb_storage), ref_of(out_dense),
          ref_of(ptb), ref_of(posb), params);
    } else {
      emit_paged_attention_affine4_g128(
          enc_d, cfg, tokens, /*split=*/false, total_kv, pages * page_tokens,
          pages, ref_of(qb), sub(ref_of(qb), hd * 2u), ref_of(*kb_storage),
          ref_of(*vb_storage), ref_of(out_dense), ref_of(ptb), ref_of(posb),
          Ref{}, Ref{}, Ref{}, params);
    }
  } else {
    if (use_apple10_flash_ref) {
      emit_paged_flash_prefill_nax(
          enc_d, cfg, tokens, ref_of(qb), sub(ref_of(qb), hd * 2u),
          ref_of(*kb_storage), ref_of(*vb_storage), ref_of(out_dense),
          ref_of(ptb), ref_of(posb), params);
    } else {
      emit_paged_causal_attention_exact_gqa(
          enc_d, ctx, libs, cfg, tokens, /*strict_two_pass=*/false, ref_of(qb),
          sub(ref_of(qb), hd * 2u), ref_of(*kb_storage), ref_of(*vb_storage),
          ref_of(out_dense), ref_of(ptb), ref_of(posb), params);
    }
  }
  auto prof_d = enc_d.finish();
  exec_profile(ctx, prof_d);
  const auto dense_bits = read_u16(out_dense, out_elems);

  // 2. Sage2 + MInference sparse path (allocate <= 2.26 MiB scratch + sage2_kv_ws!)
  const auto lo = plan_minference_scratch(tokens, qh, kvh, total_kv);
  require(lo.total_bytes <= 2370000ull,
          "MInference scratch exceeded 2.26 MiB budget: " +
              std::to_string(lo.total_bytes));
  const auto kv_ws_lo = plan_sage2_kv_workspace(kvh, total_kv);
  auto kv_ws = ctx.make_private_buffer(kv_ws_lo.total_bytes);
  auto scratch = ctx.make_buffer(lo.total_bytes);
  auto out_sp = ctx.make_buffer(out_elems * 2ULL);

  Encoder enc_sp(ctx, libs, tokens, "m2.minf.sparse");
  emit_paged_flash_prefill_sage2(
      enc_sp, cfg, tokens, total_kv, is_affine4, /*sparse_minference=*/true,
      ref_of(qb), sub(ref_of(qb), hd * 2u), ref_of(*kb_storage),
      ref_of(*vb_storage), ref_of(out_sp), ref_of(ptb), ref_of(posb), params,
      ref_of(kv_ws), kv_ws_lo, ref_of(scratch), Sage2PvMode::Fp16);
  auto prof_sp = enc_sp.finish();
  exec_profile(ctx, prof_sp);

  // Inspect active_counts & active_indices for every (kvh, q_blk)!
  const auto tier = select_sage2_tier(tokens, qh, kvh);
  const U32 n_q_blocks = (tokens + tier.bm_tok - 1u) / tier.bm_tok;
  const auto cnt_raw =
      scratch.read(lo.active_counts_off, lo.active_counts_bytes);
  const auto idx_raw =
      scratch.read(lo.active_indices_off, lo.active_indices_bytes);
  std::vector<U32> active_counts(U64(kvh) * lo.max_q_blocks);
  std::vector<std::uint16_t> active_indices(U64(kvh) * lo.max_q_blocks *
                                            lo.active_stride);
  std::memcpy(active_counts.data(), cnt_raw.data(),
              active_counts.size() * sizeof(U32));
  std::memcpy(active_indices.data(), idx_raw.data(),
              active_indices.size() * sizeof(std::uint16_t));

  U32 max_active_seen = 0;
  for (U32 h = 0; h < kvh; ++h) {
    for (U32 qb_i = 0; qb_i < n_q_blocks; ++qb_i) {
      const U64 slot = U64(h) * lo.max_q_blocks + qb_i;
      const U32 cnt = active_counts[slot];
      max_active_seen = std::max(max_active_seen, cnt);
      const U32 total_blks = total_kv / 32u;
      require(cnt > 0u && cnt < total_blks,
              "MInference did not sparsify blocks: cnt=" + std::to_string(cnt));

      const std::uint16_t *arr = active_indices.data() + slot * lo.active_stride;
      bool has_needle = false;
      bool has_slash_short = false;
      bool has_slash_far = false;
      const U32 q_pos0 = positions[qb_i * tier.bm_tok];
      const U32 expected_short_blk = (q_pos0 - kSlashLagShort) / 32u;
      const U32 expected_far_blk = (q_pos0 - kSlashLagFar) / 32u;

      for (U32 i = 0; i < cnt; ++i) {
        if (i > 0u) {
          require(arr[i] > arr[i - 1u],
                  "active_indices not strictly ascending!");
        }
        if (arr[i] == kNeedleBlk) has_needle = true;
        if (arr[i] == expected_short_blk) has_slash_short = true;
        if (arr[i] == expected_far_blk) has_slash_far = true;
      }
      // Verify mandatory sink blocks 0..3 retained!
      require(cnt >= 4u && arr[0] == 0u && arr[1] == 1u && arr[2] == 2u &&
                  arr[3] == 3u,
              "Mandatory N_sink=4 blocks missing!");
      if (!has_needle || !has_slash_far || !has_slash_short) {
        const auto vs_raw = scratch.read(lo.v_score_off, lo.v_score_bytes);
        const auto ds_raw = scratch.read(lo.d_score_off, lo.d_score_bytes);
        const auto tc_raw = scratch.read(lo.top_counts_off, lo.top_counts_bytes);
        const auto tv_raw = scratch.read(lo.top_v_idx_off, lo.top_v_idx_bytes);
        const auto ts_raw = scratch.read(lo.top_s_lag_off, lo.top_s_lag_bytes);
        const auto mg_raw = scratch.read(lo.probe_m_global_off, lo.probe_m_global_bytes);
        const auto iz_raw = scratch.read(lo.probe_inv_z_off, lo.probe_inv_z_bytes);
        std::vector<float> vs(kvh * lo.max_kv_blocks), ds(kvh * lo.max_kv_blocks);
        std::vector<U32> tc(kvh * 2);
        std::vector<std::uint16_t> tv(kvh * lo.top_stride), ts(kvh * lo.top_stride);
        std::vector<float> mg(64 * qh), iz(64 * qh);
        std::memcpy(vs.data(), vs_raw.data(), vs.size() * 4);
        std::memcpy(ds.data(), ds_raw.data(), ds.size() * 4);
        std::memcpy(tc.data(), tc_raw.data(), tc.size() * 4);
        std::memcpy(tv.data(), tv_raw.data(), tv.size() * 2);
        std::memcpy(ts.data(), ts_raw.data(), ts.size() * 2);
        std::memcpy(mg.data(), mg_raw.data(), mg.size() * 4);
        std::memcpy(iz.data(), iz_raw.data(), iz.size() * 4);
        std::cerr << "[minf-diag] h=" << h << " qb=" << qb_i << " cnt=" << cnt
                  << " top_v_cnt=" << tc[h*2] << " top_s_cnt=" << tc[h*2+1]
                  << " vs[243]=" << vs[h*lo.max_kv_blocks + 243]
                  << " vs[0]=" << vs[h*lo.max_kv_blocks + 0]
                  << " vs[447]=" << vs[h*lo.max_kv_blocks + 447]
                  << " ds[64]=" << ds[h*lo.max_kv_blocks + 64]
                  << " mg[0..5]=" << mg[0] << "," << mg[1] << "," << mg[2] << "," << mg[3] << "," << mg[4] << "," << mg[5]
                  << " iz[2]=" << iz[2]
                  << " top_v[0..7]=" << tv[h*lo.top_stride+0] << "," << tv[h*lo.top_stride+1] << "," << tv[h*lo.top_stride+2] << "," << tv[h*lo.top_stride+3]
                  << "," << tv[h*lo.top_stride+4] << "," << tv[h*lo.top_stride+5] << "," << tv[h*lo.top_stride+6] << "," << tv[h*lo.top_stride+7]
                  << " top_s[0..3]=" << ts[h*lo.top_stride+0] << "," << ts[h*lo.top_stride+1] << "," << ts[h*lo.top_stride+2] << "," << ts[h*lo.top_stride+3]
                  << '\n';
      }
      require(has_needle,
              "Vertical needle block 243 (pos=7777) missed at kvh=" +
                  std::to_string(h) + " q_blk=" + std::to_string(qb_i));
      require(has_slash_short,
              "Slash lag=512 block missed at kvh=" + std::to_string(h) +
                  " q_blk=" + std::to_string(qb_i));
      require(has_slash_far,
              "Non-local slash lag=2048 block missed at kvh=" +
                  std::to_string(h) + " q_blk=" + std::to_string(qb_i));
    }
  }

  const auto sp_bits = read_u16(out_sp, out_elems);
  const auto m_fp16 = compare_bf16_vs_bf16(sp_bits, dense_bits);
  require(m_fp16.non_finite == 0u && m_fp16.cos_sim >= 0.995,
          "MInference FP16 PV cos_sim < 0.995 at L=" +
              std::to_string(total_kv) + ": " + std::to_string(m_fp16.cos_sim));

  // Also test MXFP8 PV under MInference at this depth!
  auto out_sp_mx = ctx.make_buffer(out_elems * 2ULL);
  Encoder enc_sp_mx(ctx, libs, tokens, "m2.minf.sparse.mxfp8");
  emit_paged_flash_prefill_sage2(
      enc_sp_mx, cfg, tokens, total_kv, is_affine4, /*sparse_minference=*/true,
      ref_of(qb), sub(ref_of(qb), hd * 2u), ref_of(*kb_storage),
      ref_of(*vb_storage), ref_of(out_sp_mx), ref_of(ptb), ref_of(posb), params,
      ref_of(kv_ws), kv_ws_lo, ref_of(scratch), Sage2PvMode::Mxfp8);
  auto prof_sp_mx = enc_sp_mx.finish();
  exec_profile(ctx, prof_sp_mx);
  const auto sp_mx_bits = read_u16(out_sp_mx, out_elems);
  const auto m_mx = compare_bf16_vs_bf16(sp_mx_bits, dense_bits);
  require(m_mx.non_finite == 0u && m_mx.cos_sim >= 0.995,
          "MInference MXFP8 PV cos_sim < 0.995 at L=" +
              std::to_string(total_kv) + ": " + std::to_string(m_mx.cos_sim));

  return {{"total_kv", total_kv},
          {"tokens", tokens},
          {"kv", is_affine4 ? "affine4_g128" : "bf16"},
          {"scratch_bytes", lo.total_bytes},
          {"total_blocks", total_kv / 32u},
          {"max_active_blocks", max_active_seen},
          {"active_ratio", double(max_active_seen) / double(total_kv / 32u)},
          {"needle_pos_7777_retained", true},
          {"slash_lag_512_retained", true},
          {"slash_lag_2048_retained", true},
          {"fp16pv_cos_sim", m_fp16.cos_sim},
          {"mxfp8pv_cos_sim", m_mx.cos_sim}};
}

// ============================================================================
// Test 4: Reusable-Profile Dynamic-Token Patching (capacity=256 -> live=65, 19)
//         for MInference + SageAttention2 (Wave 2 Profile/ICB contract!)
// ============================================================================
Json test_minference_reusable_profile_patch(const MetalContext &ctx,
                                            const std::filesystem::path &libs) {
  constexpr U32 qh = 24u;
  constexpr U32 kvh = 4u;
  constexpr U32 repeat = 6u;
  constexpr U32 hd = 256u;
  constexpr U32 page_tokens = 64u;
  constexpr U32 capacity = 256u;
  constexpr U32 total_kv = 16384u;
  constexpr U32 kNeedlePos = 7777u;
  constexpr U32 kNeedleBlk = kNeedlePos / 32u; // 243
  constexpr U32 kSlashLagFar = 2048u;

  const auto cfg = make_cfg(qh, kvh, hd);
  const U32 pages = (total_kv + page_tokens - 1u) / page_tokens;
  const U32 q_stride = qh * hd * 2u;
  const U32 kv_width = kvh * hd;
  const U32 history = total_kv - capacity;

  std::vector<U32> page_table(pages);
  std::iota(page_table.begin(), page_table.end(), 0u);
  std::reverse(page_table.begin(), page_table.end());

  std::array<float, hd> dir_needle{}, dir_slash_far{}, dir_sink{};
  for (U32 d = 0; d < hd; ++d) {
    dir_needle[d] = (d < 64u) ? ((d & 1u) ? 0.5f : -0.5f) : 0.0f;
    dir_slash_far[d] =
        (d >= 64u && d < 128u) ? ((d & 2u) ? 0.5f : -0.5f) : 0.0f;
    dir_sink[d] = (d >= 192u) ? ((d & 2u) ? 0.5f : -0.5f) : 0.0f;
  }

  // Populate 16K Affine4 KV cache once.
  std::vector<std::uint16_t> raw_k(U64(total_kv) * kv_width);
  std::vector<std::uint16_t> raw_v(U64(total_kv) * kv_width);
  for (U32 pos = 0; pos < total_kv; ++pos) {
    const bool is_needle = (pos == kNeedlePos);
    const bool is_slash_far =
        (pos + kSlashLagFar >= history && pos + kSlashLagFar < total_kv);
    for (U32 h = 0; h < kvh; ++h) {
      const U64 base = (U64(pos) * kvh + h) * hd;
      for (U32 d = 0; d < hd; ++d) {
        float kv =
            float(int((pos * 19u + h * 29u + d * 5u) % 65u) - 32) / 256.0f;
        float vv =
            float(int((pos * 7u + h * 17u + d * 13u) % 65u) - 32) / 256.0f;
        if (pos < 4u) {
          kv += 4.5f * dir_sink[d];
          vv += (d >= 192u) ? 1.5f : -0.5f;
        }
        if (is_needle) {
          kv += 4.5f * dir_needle[d];
          vv = (d < 64u) ? 2.5f : -1.5f;
        }
        if (is_slash_far) {
          kv += 4.5f * dir_slash_far[d];
          vv += (d >= 64u && d < 128u) ? 2.0f : 0.0f;
        }
        raw_k[base + d] = float_to_bf16(kv);
        raw_v[base + d] = float_to_bf16(vv);
      }
    }
  }

  const auto ref_of = [](const MetalBuffer &b) {
    return Ref{&b, 0u, b.size()};
  };
  const auto ptb = ctx.upload(std::as_bytes(std::span(page_table)));
  const U64 pbytes = affine4_page_bytes(page_tokens, kvh, hd);
  auto kb = ctx.make_buffer(U64(pages) * pbytes);
  auto vb = ctx.make_buffer(U64(pages) * pbytes);
  {
    const auto k_in = ctx.upload(std::as_bytes(std::span(raw_k)));
    const auto v_in = ctx.upload(std::as_bytes(std::span(raw_v)));
    const auto app_params =
        words({qh, kvh, hd, total_kv, 0u, pages * page_tokens, page_tokens,
               pages, q_stride, hd * 2u, kv_width, kv_width, q_stride, hd * 2u});
    Encoder enc_app(ctx, libs, total_kv, "m2.minf.patch.append");
    emit_paged_kv_append_affine4_g128(enc_app, cfg, total_kv, ref_of(k_in),
                                      ref_of(v_in), ref_of(kb), ref_of(vb),
                                      ref_of(ptb), app_params);
    auto prof_app = enc_app.finish();
    exec_profile(ctx, prof_app);
  }

  auto qb = ctx.make_buffer(U64(capacity) * q_stride * 2ULL);
  auto posb = ctx.make_buffer(U64(capacity) * sizeof(U32));
  auto out_sp = ctx.make_buffer(U64(capacity) * qh * hd * 2ULL);

  const auto lo = plan_minference_scratch(capacity, qh, kvh, total_kv);
  auto scratch = ctx.make_buffer(lo.total_bytes);
  const auto kv_ws_lo = plan_sage2_kv_workspace(kvh, total_kv);
  auto kv_ws = ctx.make_private_buffer(kv_ws_lo.total_bytes);

  // Compile ONE reusable Profile at capacity=256!
  const auto cap_params = words({qh, kvh, hd, capacity, history,
                                 pages * page_tokens, page_tokens, pages,
                                 q_stride, hd * 2u, kv_width, kv_width,
                                 q_stride, hd * 2u});
  Encoder enc_sp(ctx, libs, capacity, "m2.minf.reusable.cap256");
  emit_paged_flash_prefill_sage2(
      enc_sp, cfg, capacity, total_kv, /*is_affine4=*/true,
      /*sparse_minference=*/true, ref_of(qb), sub(ref_of(qb), hd * 2u),
      ref_of(kb), ref_of(vb), ref_of(out_sp), ref_of(ptb), ref_of(posb),
      cap_params, ref_of(kv_ws), kv_ws_lo, ref_of(scratch), Sage2PvMode::Fp16);
  auto prof_sp = enc_sp.finish();

  // Verify BOTH MInference (mp_bytes) AND Sage2 (sp_bytes) registered patches!
  require(prof_sp.patches.size() >= 4u,
          "MInference + Sage2 profile missing dynamic (tok_word, pos_word) patches: " +
              std::to_string(prof_sp.patches.size()));

  const auto apply_patches = [](Profile &prof, U32 live_t, U32 live_pos) {
    for (const auto &p : prof.patches) {
      const U32 val = (p.position ? live_pos : live_t) * p.multiplier;
      std::memcpy(prof.parameter_data.data() + p.offset +
                      U64(p.word) * sizeof(U32),
                  &val, sizeof(U32));
    }
    prof.parameters.write("step", prof.parameter_data);
  };

  const bool use_apple10_flash_ref =
      ctx.capabilities().device_name.starts_with("Apple M5") ||
      ctx.capabilities().profile.probe.apple_gpu_family >= 10;
  const auto tier = select_sage2_tier(capacity, qh, kvh);

  Json runs = Json::array();
  for (const U32 live_tokens : {65u, 19u}) {
    // Poison tail [live_tokens..capacity) with BF16 NaN in query, 0xdeadbeef in
    // positions (OOB trap!), and 0xa5a5 sentinel in output!
    std::vector<std::uint16_t> query_buf(U64(capacity) * q_stride, 0x7fc0u);
    std::vector<U32> pos_buf(capacity, 0xdeadbeefu);
    for (U32 t = 0; t < live_tokens; ++t) {
      pos_buf[t] = history + t;
      for (U32 h = 0; h < qh; ++h) {
        const U32 g = h % repeat;
        const U64 base = U64(t) * q_stride + U64(h) * 2u * hd;
        for (U32 d = 0; d < hd; ++d) {
          float qv =
              float(int((t * 13u + h * 7u + d * 11u) % 65u) - 32) / 256.0f;
          if (g == 2u) qv += 3.5f * dir_needle[d];
          else if (g == 4u) qv += 3.5f * dir_slash_far[d];
          else qv += 3.5f * dir_sink[d];
          query_buf[base + d] = float_to_bf16(qv);
          query_buf[base + hd + d] = float_to_bf16(0.5f);
        }
      }
    }
    qb.write(std::as_bytes(std::span(query_buf)));
    posb.write(std::as_bytes(std::span(pos_buf)));
    std::vector<std::uint16_t> sentinel(U64(capacity) * qh * hd, 0xa5a5u);
    out_sp.write(std::as_bytes(std::span(sentinel)));

    // Patch & replay the SAME capacity=256 Profile for live_tokens!
    apply_patches(prof_sp, live_tokens, history);
    exec_profile(ctx, prof_sp);

    // Exact dense reference for live_tokens only.
    const U64 live_elems = U64(live_tokens) * qh * hd;
    auto out_dense = ctx.make_buffer(live_elems * 2ULL);
    const auto live_params = words({qh, kvh, hd, live_tokens, history,
                                    pages * page_tokens, page_tokens, pages,
                                    q_stride, hd * 2u, kv_width, kv_width,
                                    q_stride, hd * 2u});
    Encoder enc_d(ctx, libs, live_tokens, "m2.minf.patch.dense");
    if (use_apple10_flash_ref) {
      emit_paged_flash_prefill_affine4_g128(
          enc_d, cfg, live_tokens, ref_of(qb), sub(ref_of(qb), hd * 2u),
          ref_of(kb), ref_of(vb), ref_of(out_dense), ref_of(ptb), ref_of(posb),
          live_params);
    } else {
      emit_paged_attention_affine4_g128(
          enc_d, cfg, live_tokens, /*split=*/false, total_kv,
          pages * page_tokens, pages, ref_of(qb), sub(ref_of(qb), hd * 2u),
          ref_of(kb), ref_of(vb), ref_of(out_dense), ref_of(ptb), ref_of(posb),
          Ref{}, Ref{}, Ref{}, live_params);
    }
    auto prof_d = enc_d.finish();
    exec_profile(ctx, prof_d);

    const auto full_sp_bits = read_u16(out_sp, U64(capacity) * qh * hd);
    const auto dense_bits = read_u16(out_dense, live_elems);

    // Verify tail [live_tokens..capacity) was NOT overwritten!
    for (U64 i = live_elems; i < full_sp_bits.size(); ++i) {
      require(full_sp_bits[i] == 0xa5a5u,
              "Patched-profile MInference+Sage2 wrote past live_tokens=" +
                  std::to_string(live_tokens));
    }

    std::vector<std::uint16_t> live_sp_bits(full_sp_bits.begin(),
                                            full_sp_bits.begin() + live_elems);
    const auto m = compare_bf16_vs_bf16(live_sp_bits, dense_bits);
    require(m.non_finite == 0u && m.cos_sim >= 0.995,
            "Patched-profile MInference+Sage2 cos_sim < 0.995 for live_tokens=" +
                std::to_string(live_tokens) + ": " + std::to_string(m.cos_sim));

    // Verify needle & far slash retained in active_indices for live q_blks.
    const U32 live_n_qblks = (live_tokens + tier.bm_tok - 1u) / tier.bm_tok;
    const auto cnt_raw =
        scratch.read(lo.active_counts_off, lo.active_counts_bytes);
    const auto idx_raw =
        scratch.read(lo.active_indices_off, lo.active_indices_bytes);
    std::vector<U32> active_counts(U64(kvh) * lo.max_q_blocks);
    std::vector<std::uint16_t> active_indices(U64(kvh) * lo.max_q_blocks *
                                              lo.active_stride);
    std::memcpy(active_counts.data(), cnt_raw.data(),
                active_counts.size() * sizeof(U32));
    std::memcpy(active_indices.data(), idx_raw.data(),
                active_indices.size() * sizeof(std::uint16_t));
    for (U32 h = 0; h < kvh; ++h) {
      for (U32 qb_i = 0; qb_i < live_n_qblks; ++qb_i) {
        const U64 slot = U64(h) * lo.max_q_blocks + qb_i;
        const U32 cnt = active_counts[slot];
        const std::uint16_t *arr =
            active_indices.data() + slot * lo.active_stride;
        bool has_needle = false, has_far = false;
        const U32 exp_far_blk = (pos_buf[qb_i * tier.bm_tok] - kSlashLagFar) / 32u;
        for (U32 i = 0; i < cnt; ++i) {
          if (i > 0u) require(arr[i] > arr[i - 1u], "Non-ascending active_indices");
          if (arr[i] == kNeedleBlk) has_needle = true;
          if (arr[i] == exp_far_blk) has_far = true;
        }
        require(cnt >= 4u && arr[0] == 0u && arr[3] == 3u,
                "Patched-profile sinks missing");
        require(has_needle && has_far,
                "Patched-profile missed needle or far slash at live_tokens=" +
                    std::to_string(live_tokens));
      }
    }

    runs.push_back({{"capacity", capacity},
                    {"live_tokens", live_tokens},
                    {"tail_untouched", true},
                    {"cos_sim", m.cos_sim},
                    {"non_finite", m.non_finite}});
  }

  return {{"patches_registered", prof_sp.patches.size()}, {"runs", runs}};
}

// ============================================================================
// Test 5: Wide-Span Scattered CacheBlend MInference (32K KV, single q_blk
//         spanning pos=100..32700 -> zero gap blowup, self-attn + far slash!)
// ============================================================================
Json test_minference_wide_span_cacheblend(const MetalContext &ctx,
                                          const std::filesystem::path &libs) {
  constexpr U32 qh = 24u;
  constexpr U32 kvh = 4u;
  constexpr U32 repeat = 6u;
  constexpr U32 hd = 256u;
  constexpr U32 page_tokens = 64u;
  constexpr U32 total_kv = 32768u;
  constexpr U32 tokens = 32u; // WM=6 -> bm_tok=16 -> q_blk 0 has 16 tokens!
  constexpr U32 kNeedlePos = 7777u;
  constexpr U32 kNeedleBlk = kNeedlePos / 32u; // 243
  constexpr U32 kSlashLagFar = 2048u;
  constexpr U32 kSelfFarPos = 32700u;
  constexpr U32 kSelfFarBlk = kSelfFarPos / 32u;                    // 1021
  constexpr U32 kFarSlashBlk = (kSelfFarPos - kSlashLagFar) / 32u;  // 957

  const auto cfg = make_cfg(qh, kvh, hd);
  const U32 pages = (total_kv + page_tokens - 1u) / page_tokens;
  const U32 q_stride = qh * hd * 2u;
  const U32 kv_width = kvh * hd;

  // q_blk 0 (bm_tok=5 on wm2, 8 on wm3) spans pos=100..101 (tok 0..1) AND
  // pos=32698..32700 (tok 2..4)!
  std::vector<U32> positions(tokens);
  positions[0] = 100u;
  positions[1] = 101u;
  for (U32 t = 2u; t < 16u; ++t) positions[t] = 32698u + (t - 2u);
  for (U32 t = 16u; t < 32u; ++t) positions[t] = 32712u + (t - 16u);
  require(positions[0] == 100u && positions[4] == kSelfFarPos,
          "Wide-span CacheBlend positions setup error");

  std::vector<U32> page_table(pages);
  std::iota(page_table.begin(), page_table.end(), 0u);
  std::reverse(page_table.begin(), page_table.end());

  std::array<float, hd> dir_needle{}, dir_slash_far{}, dir_self{}, dir_sink{};
  for (U32 d = 0; d < hd; ++d) {
    dir_needle[d] = (d < 64u) ? ((d & 1u) ? 0.5f : -0.5f) : 0.0f;
    dir_slash_far[d] =
        (d >= 64u && d < 128u) ? ((d & 2u) ? 0.5f : -0.5f) : 0.0f;
    dir_self[d] = (d >= 128u && d < 192u) ? ((d & 1u) ? 0.5f : -0.5f) : 0.0f;
    dir_sink[d] = (d >= 192u) ? ((d & 2u) ? 0.5f : -0.5f) : 0.0f;
  }

  std::vector<std::uint16_t> query(U64(tokens) * q_stride);
  for (U32 t = 0; t < tokens; ++t) {
    for (U32 h = 0; h < qh; ++h) {
      const U32 g = h % repeat;
      const U64 base = U64(t) * q_stride + U64(h) * 2u * hd;
      for (U32 d = 0; d < hd; ++d) {
        float qv =
            float(int((t * 13u + h * 7u + d * 11u) % 65u) - 32) / 256.0f;
        if (g == 2u) qv += 3.5f * dir_needle[d];
        else if (g == 4u) qv += 3.5f * dir_slash_far[d];
        else if (g == 1u) qv += 4.0f * dir_self[d];
        else qv += 3.5f * dir_sink[d];
        query[base + d] = float_to_bf16(qv);
        query[base + hd + d] = float_to_bf16(0.5f);
      }
    }
  }

  std::vector<std::uint16_t> raw_k(U64(total_kv) * kv_width);
  std::vector<std::uint16_t> raw_v(U64(total_kv) * kv_width);
  for (U32 pos = 0; pos < total_kv; ++pos) {
    const bool is_needle = (pos == kNeedlePos);
    const bool is_slash_far =
        (pos + kSlashLagFar >= 32698u && pos + kSlashLagFar <= 32727u);
    const bool is_self_far = (pos >= 32698u && pos <= 32727u);
    const bool is_self_near = (pos >= 100u && pos <= 101u);
    for (U32 h = 0; h < kvh; ++h) {
      const U64 base = (U64(pos) * kvh + h) * hd;
      for (U32 d = 0; d < hd; ++d) {
        float kv =
            float(int((pos * 19u + h * 29u + d * 5u) % 65u) - 32) / 256.0f;
        float vv =
            float(int((pos * 7u + h * 17u + d * 13u) % 65u) - 32) / 256.0f;
        if (pos < 4u) {
          kv += 4.5f * dir_sink[d];
          vv += (d >= 192u) ? 1.5f : -0.5f;
        }
        if (is_needle) {
          kv += 4.5f * dir_needle[d];
          vv = (d < 64u) ? 2.5f : -1.5f;
        }
        if (is_slash_far) {
          kv += 4.5f * dir_slash_far[d];
          vv += (d >= 64u && d < 128u) ? 2.2f : 0.0f;
        }
        if (is_self_far) {
          kv += 4.8f * dir_self[d];
          vv += (d >= 128u && d < 192u) ? 3.0f : -0.8f;
        } else if (is_self_near) {
          kv += 4.0f * dir_self[d];
          vv += (d >= 128u && d < 192u) ? -2.0f : 0.6f;
        }
        raw_k[base + d] = float_to_bf16(kv);
        raw_v[base + d] = float_to_bf16(vv);
      }
    }
  }

  const auto ref_of = [](const MetalBuffer &b) {
    return Ref{&b, 0u, b.size()};
  };
  const auto qb = ctx.upload(std::as_bytes(std::span(query)));
  const auto ptb = ctx.upload(std::as_bytes(std::span(page_table)));
  const auto posb = ctx.upload(std::as_bytes(std::span(positions)));
  const U64 pbytes = affine4_page_bytes(page_tokens, kvh, hd);
  auto kb = ctx.make_buffer(U64(pages) * pbytes);
  auto vb = ctx.make_buffer(U64(pages) * pbytes);
  {
    const auto k_in = ctx.upload(std::as_bytes(std::span(raw_k)));
    const auto v_in = ctx.upload(std::as_bytes(std::span(raw_v)));
    const auto app_params =
        words({qh, kvh, hd, total_kv, 0u, pages * page_tokens, page_tokens,
               pages, q_stride, hd * 2u, kv_width, kv_width, q_stride, hd * 2u});
    Encoder enc_app(ctx, libs, total_kv, "m2.minf.wide.append");
    emit_paged_kv_append_affine4_g128(enc_app, cfg, total_kv, ref_of(k_in),
                                      ref_of(v_in), ref_of(kb), ref_of(vb),
                                      ref_of(ptb), app_params);
    auto prof_app = enc_app.finish();
    exec_profile(ctx, prof_app);
  }

  const auto params = words({qh, kvh, hd, tokens, 0u, pages * page_tokens,
                             page_tokens, pages, q_stride, hd * 2u, kv_width,
                             kv_width, q_stride, hd * 2u});
  const U64 out_elems = U64(tokens) * qh * hd;
  auto out_dense = ctx.make_buffer(out_elems * 2ULL);
  const bool use_apple10_flash_ref =
      ctx.capabilities().device_name.starts_with("Apple M5") ||
      ctx.capabilities().profile.probe.apple_gpu_family >= 10;
  Encoder enc_d(ctx, libs, tokens, "m2.minf.wide.dense");
  if (use_apple10_flash_ref) {
    emit_paged_flash_prefill_affine4_g128(
        enc_d, cfg, tokens, ref_of(qb), sub(ref_of(qb), hd * 2u), ref_of(kb),
        ref_of(vb), ref_of(out_dense), ref_of(ptb), ref_of(posb), params);
  } else {
    emit_paged_attention_affine4_g128(
        enc_d, cfg, tokens, /*split=*/false, total_kv, pages * page_tokens,
        pages, ref_of(qb), sub(ref_of(qb), hd * 2u), ref_of(kb), ref_of(vb),
        ref_of(out_dense), ref_of(ptb), ref_of(posb), Ref{}, Ref{}, Ref{},
        params);
  }
  auto prof_d = enc_d.finish();
  exec_profile(ctx, prof_d);
  const auto dense_bits = read_u16(out_dense, out_elems);

  const auto lo = plan_minference_scratch(tokens, qh, kvh, total_kv);
  auto scratch = ctx.make_buffer(lo.total_bytes);
  const auto kv_ws_lo = plan_sage2_kv_workspace(kvh, total_kv);
  auto kv_ws = ctx.make_private_buffer(kv_ws_lo.total_bytes);
  auto out_fp16 = ctx.make_buffer(out_elems * 2ULL);
  Encoder enc_fp16(ctx, libs, tokens, "m2.minf.wide.fp16");
  emit_paged_flash_prefill_sage2(
      enc_fp16, cfg, tokens, total_kv, /*is_affine4=*/true,
      /*sparse_minference=*/true, ref_of(qb), sub(ref_of(qb), hd * 2u),
      ref_of(kb), ref_of(vb), ref_of(out_fp16), ref_of(ptb), ref_of(posb),
      params, ref_of(kv_ws), kv_ws_lo, ref_of(scratch), Sage2PvMode::Fp16);
  auto prof_fp16 = enc_fp16.finish();
  exec_profile(ctx, prof_fp16);

  // Inspect q_blk 0 (the wide-span block spanning pos=100..32700)!
  const auto cnt_raw =
      scratch.read(lo.active_counts_off, lo.active_counts_bytes);
  const auto idx_raw =
      scratch.read(lo.active_indices_off, lo.active_indices_bytes);
  std::vector<U32> active_counts(U64(kvh) * lo.max_q_blocks);
  std::vector<std::uint16_t> active_indices(U64(kvh) * lo.max_q_blocks *
                                            lo.active_stride);
  std::memcpy(active_counts.data(), cnt_raw.data(),
              active_counts.size() * sizeof(U32));
  std::memcpy(active_indices.data(), idx_raw.data(),
              active_indices.size() * sizeof(std::uint16_t));

  U32 max_qblk0_active = 0u;
  for (U32 h = 0; h < kvh; ++h) {
    const U64 slot0 = U64(h) * lo.max_q_blocks + 0u;
    const U32 cnt = active_counts[slot0];
    max_qblk0_active = std::max(max_qblk0_active, cnt);
    require(cnt > 0u && cnt < lo.active_stride,
            "Wide-span CacheBlend q_blk 0 overflowed active_stride (gap blowup!): cnt=" +
                std::to_string(cnt));
    const std::uint16_t *arr = active_indices.data() + slot0 * lo.active_stride;
    bool has_self_far = false, has_needle = false, has_far_slash = false;
    for (U32 i = 0; i < cnt; ++i) {
      if (i > 0u) require(arr[i] > arr[i - 1u], "Non-ascending active_indices");
      if (arr[i] == kSelfFarBlk) has_self_far = true;
      if (arr[i] == kNeedleBlk) has_needle = true;
      if (arr[i] == kFarSlashBlk) has_far_slash = true;
    }
    require(cnt >= 4u && arr[0] == 0u && arr[3] == 3u,
            "Wide-span CacheBlend sinks missing");
    require(has_self_far,
            "Wide-span CacheBlend dropped self-attention block 1021 (pos=32700)!");
    require(has_needle, "Wide-span CacheBlend dropped needle block 243!");
    require(has_far_slash,
            "Wide-span CacheBlend dropped far slash block 957 for pos=32700!");
  }

  const auto m_fp16 = compare_bf16_vs_bf16(read_u16(out_fp16, out_elems), dense_bits);
  require(m_fp16.non_finite == 0u && m_fp16.cos_sim >= 0.995,
          "Wide-span CacheBlend FP16 PV cos_sim < 0.995: " +
              std::to_string(m_fp16.cos_sim));

  auto out_mx = ctx.make_buffer(out_elems * 2ULL);
  Encoder enc_mx(ctx, libs, tokens, "m2.minf.wide.mxfp8");
  emit_paged_flash_prefill_sage2(
      enc_mx, cfg, tokens, total_kv, /*is_affine4=*/true,
      /*sparse_minference=*/true, ref_of(qb), sub(ref_of(qb), hd * 2u),
      ref_of(kb), ref_of(vb), ref_of(out_mx), ref_of(ptb), ref_of(posb),
      params, ref_of(kv_ws), kv_ws_lo, ref_of(scratch), Sage2PvMode::Mxfp8);
  auto prof_mx = enc_mx.finish();
  exec_profile(ctx, prof_mx);
  const auto m_mx = compare_bf16_vs_bf16(read_u16(out_mx, out_elems), dense_bits);
  require(m_mx.non_finite == 0u && m_mx.cos_sim >= 0.995,
          "Wide-span CacheBlend MXFP8 PV cos_sim < 0.995: " +
              std::to_string(m_mx.cos_sim));

  return {{"total_kv", total_kv},
          {"q_blk0_span", "100..32700"},
          {"q_blk0_max_active_blocks", max_qblk0_active},
          {"active_stride", lo.active_stride},
          {"self_attn_blk_1021_retained", true},
          {"needle_blk_243_retained", true},
          {"far_slash_blk_957_retained", true},
          {"fp16pv_cos_sim", m_fp16.cos_sim},
          {"mxfp8pv_cos_sim", m_mx.cos_sim}};
}

Json test_wp2_memory_plan_accounting() {
  QwenModelConfig cfg = make_cfg(24u, 4u, 256u);
  cfg.hidden_size = 5120;
  cfg.intermediate_size = 17408;
  cfg.num_hidden_layers = 64;
  cfg.vocab_size = 248320;
  cfg.linear_num_key_heads = 16;
  cfg.linear_num_value_heads = 48;
  cfg.linear_key_head_dim = 128;
  cfg.linear_value_head_dim = 128;
  cfg.linear_conv_kernel_dim = 4;
  cfg.layer_types.assign(64u, LayerType::linear_attention);
  for (std::size_t i = 3u; i < 64u; i += 4u) {
    cfg.layer_types[i] = LayerType::full_attention;
  }

  constexpr U32 kMaxCtx = 131072u;
  const auto plan_off = plan_qwen_forward_memory(
      cfg, kMaxCtx, 0u, false, false, false, false, false, false, 0u, 2048u,
      true, 0u, true, true, true, false);
  const auto plan_on = plan_qwen_forward_memory(
      cfg, kMaxCtx, 0u, false, false, false, false, false, false, 0u, 2048u,
      true, 0u, true, true, true, true);
  const auto kv_lo = plan_sage2_kv_workspace(4u, kMaxCtx);

  require(plan_off.sage2_kv_workspace_bytes == 0ULL,
          "Secondary/non-Sage2 plan must allocate 0 B for sage2_kv_workspace");
  require(plan_on.sage2_kv_workspace_bytes == kv_lo.total_bytes &&
              plan_on.sage2_kv_workspace_bytes > 0ULL,
          "Primary Sage2 plan sage2_kv_workspace_bytes mismatch");
  require(plan_on.buffer_bytes() ==
              plan_off.buffer_bytes() + kv_lo.total_bytes &&
          plan_on.workspace_bytes ==
              plan_off.workspace_bytes + kv_lo.total_bytes,
          "buffer_bytes/workspace_bytes must include sage2_kv_workspace_bytes exactly once");
  require((kv_lo.k_int8_off & 255ULL) == 0ULL &&
              (kv_lo.mu_k_off & 255ULL) == 0ULL &&
              (kv_lo.s_k_off & 255ULL) == 0ULL &&
              (kv_lo.valid_kv_off & 255ULL) == 0ULL,
          "Sage2KvWorkspaceLayout sub-buffers must be 256-byte aligned");
  require((kv_lo.pad_kv_blocks % 16ULL) == 0ULL &&
              kv_lo.pad_kv_blocks >= kv_lo.max_kv_blocks,
          "Sage2KvWorkspaceLayout pad_kv_blocks must be 16-block aligned");
  return {{"max_context", kMaxCtx},
          {"k_int8_bytes", kv_lo.k_int8_bytes},
          {"mu_k_bytes", kv_lo.mu_k_bytes},
          {"s_k_bytes", kv_lo.s_k_bytes},
          {"total_workspace_bytes", kv_lo.total_bytes},
          {"secondary_slot_bytes", plan_off.sage2_kv_workspace_bytes}};
}

// ============================================================================
// Test 6: Qwen4 QSA Prefill Route B — `qwen4_index_scores_nax` Parity & Masking
//   T in {32, 64}, num_blocks in {256, 2048}, with and without evicted pages.
// ============================================================================
Json test_qwen4_index_scores_nax(const MetalContext &ctx,
                                 const std::filesystem::path &libs) {
  constexpr U32 nh = 4u;
  constexpr U32 d = 128u;
  constexpr U32 ratio = 4u;
  constexpr U32 page_tokens = 64u;
  const auto ref_of = [](const MetalBuffer &b) {
    return Ref{&b, 0u, b.size()};
  };

  Json cases = Json::array();
  for (const U32 tokens : {32u, 64u}) {
    for (const U32 num_blocks : {256u, 2048u}) {
      const U32 max_context = num_blocks * ratio;
      const U32 topk = (num_blocks >= 2048u) ? 512u : 64u;
      const U32 start_pos = max_context - tokens;
      const U32 num_pages = (max_context + page_tokens - 1u) / page_tokens;

      QwenModelConfig cfg = make_cfg(24u, 2u, 256u);
      cfg.is_qwen4_exp = true;
      cfg.indexer_n_heads = int(nh);
      cfg.indexer_head_dim = int(d);
      cfg.indexer_compress_ratio = int(ratio);
      cfg.indexer_budget = int(topk * ratio);

      std::vector<std::uint16_t> q_bf16(U64(tokens) * nh * d);
      std::vector<std::uint16_t> k_bf16(U64(num_blocks) * d);
      for (U32 t = 0; t < tokens; ++t) {
        for (U32 h = 0; h < nh; ++h) {
          for (U32 j = 0; j < d; ++j) {
            const float v =
                float(int((t * 37u + h * 19u + j * 13u + 7u) % 251u) - 125) /
                64.0f;
            q_bf16[(U64(t) * nh + h) * d + j] = float_to_bf16(v);
          }
        }
      }
      for (U32 b = 0; b < num_blocks; ++b) {
        // Modulate block norm so top-512 separation reflects real LLM indexer scores.
        const float blk_gain =
            ((b % 17u) == 0u) ? 2.4f : (((b % 5u) == 0u) ? 1.5f : 0.7f);
        for (U32 j = 0; j < d; ++j) {
          const float v =
              blk_gain *
              float(int((b * 29u + j * 11u + 5u) % 251u) - 125) / 64.0f;
          k_bf16[U64(b) * d + j] = float_to_bf16(v);
        }
      }

      std::vector<U32> pages(num_pages);
      for (U32 lp = 0; lp < num_pages; ++lp) {
        // Evict every 7th page (excluding page 0) when mask_evicted is enabled.
        pages[lp] = ((lp > 0u) && ((lp % 7u) == 3u)) ? 0xFFFFFFFFu : lp;
      }

      const auto qb = ctx.upload(std::as_bytes(std::span(q_bf16)));
      const auto kb = ctx.upload(std::as_bytes(std::span(k_bf16)));
      const auto pb = ctx.upload(std::as_bytes(std::span(pages)));

      for (const bool mask_evicted : {false, true}) {
        constexpr float kSentinel = 12345.5f;
        std::vector<float> init_scores(U64(tokens) * num_blocks, kSentinel);
        auto sb = ctx.upload(std::as_bytes(std::span(init_scores)));

        Encoder enc(ctx, libs, tokens,
                    "m2.qsa.idx." + std::to_string(tokens) + "." +
                        std::to_string(num_blocks) + "." +
                        (mask_evicted ? "ev" : "plain"));
        emit_qwen4_index_scores_nax(
            enc, cfg, max_context, tokens, ref_of(qb), ref_of(kb), ref_of(sb),
            std::nullopt, std::nullopt, mask_evicted ? ref_of(pb) : Ref{},
            page_tokens, mask_evicted ? 1U : 0U, start_pos);
        auto prof = enc.finish();
        exec_profile(ctx, prof);

        const auto gpu_scores = read_f32(sb, U64(tokens) * num_blocks);
        const double inv_sqrt_d = 1.0 / std::sqrt(double(d));
        double dot = 0.0, ng = 0.0, nr = 0.0, max_abs = 0.0;
        U64 evicted_checked = 0;
        double min_recall = 1.0;

        for (U32 t = 0; t < tokens; ++t) {
          const U32 count_t = (start_pos + t + 1u) / ratio;
          require(count_t > topk && count_t <= num_blocks,
                  "Unexpected QSA index test count_t");
          std::vector<std::pair<float, U32>> ref_row(count_t);
          std::vector<std::pair<float, U32>> gpu_row(count_t);

          for (U32 b = 0; b < num_blocks; ++b) {
            const float gv = gpu_scores[U64(t) * num_blocks + b];
            if (b >= count_t) {
              require(gv == kSentinel,
                      "qwen4_index_scores_nax overwrote causal tail b >= count_t");
              continue;
            }
            const U32 lpage = (b * ratio) / page_tokens;
            const bool is_ev = mask_evicted && (pages[lpage] == 0xFFFFFFFFu);
            if (is_ev) {
              U32 gbits = 0u;
              std::memcpy(&gbits, &gv, sizeof(U32));
              require(gbits == 0xFF800000u && std::isinf(gv) && gv < 0.0f,
                      "Evicted block was not strictly -INFINITY (0xFF800000u)");
              ++evicted_checked;
              ref_row[b] = {-INFINITY, b};
              gpu_row[b] = {gv, b};
              continue;
            }
            double sum = 0.0;
            for (U32 h = 0; h < nh; ++h) {
              double hd_dot = 0.0;
              for (U32 j = 0; j < d; ++j) {
                hd_dot += double(bf16_to_float(q_bf16[(U64(t) * nh + h) * d + j])) *
                          double(bf16_to_float(k_bf16[U64(b) * d + j]));
              }
              if (hd_dot > 0.0) {
                sum += hd_dot;
              }
            }
            const double rv = sum * inv_sqrt_d;
            require(std::isfinite(gv), "qwen4_index_scores_nax produced non-finite score");
            dot += double(gv) * rv;
            ng += double(gv) * double(gv);
            nr += rv * rv;
            max_abs = std::max(max_abs, std::abs(double(gv) - rv));
            ref_row[b] = {float(rv), b};
            gpu_row[b] = {gv, b};
          }

          if (num_blocks >= 2048u) {
            auto cmp = [](const std::pair<float, U32> &a,
                          const std::pair<float, U32> &b) {
              if (a.first != b.first) return a.first > b.first;
              return a.second > b.second;
            };
            std::partial_sort(ref_row.begin(), ref_row.begin() + topk,
                              ref_row.end(), cmp);
            std::partial_sort(gpu_row.begin(), gpu_row.begin() + topk,
                              gpu_row.end(), cmp);
            std::vector<U32> ref_ids(topk), gpu_ids(topk);
            for (U32 i = 0; i < topk; ++i) {
              ref_ids[i] = ref_row[i].second;
              gpu_ids[i] = gpu_row[i].second;
            }
            std::sort(ref_ids.begin(), ref_ids.end());
            std::sort(gpu_ids.begin(), gpu_ids.end());
            U32 hit = 0u;
            std::size_t ia = 0, ib = 0;
            while (ia < topk && ib < topk) {
              if (ref_ids[ia] == gpu_ids[ib]) {
                ++hit;
                ++ia;
                ++ib;
              } else if (ref_ids[ia] < gpu_ids[ib]) {
                ++ia;
              } else {
                ++ib;
              }
            }
            min_recall = std::min(min_recall, double(hit) / double(topk));
          }
        }

        const double cos_sim =
            (ng > 0.0 && nr > 0.0) ? (dot / std::sqrt(ng * nr)) : 1.0;
        require(cos_sim >= 0.9999,
                "qwen4_index_scores_nax cos_sim < 0.9999: " +
                    std::to_string(cos_sim));
        if (mask_evicted) {
          require(evicted_checked > 0u, "No evicted blocks checked");
        }
        if (num_blocks >= 2048u) {
          require(min_recall >= 0.995,
                  "qwen4_index_scores_nax top-512 recall < 99.5%: " +
                      std::to_string(min_recall));
        }

        cases.push_back({{"tokens", tokens},
                         {"num_blocks", num_blocks},
                         {"mask_evicted", mask_evicted},
                         {"cos_sim", cos_sim},
                         {"max_abs", max_abs},
                         {"evicted_checked", evicted_checked},
                         {"top512_min_recall", min_recall}});
      }
    }
  }
  return cases;
}

// ============================================================================
// Test 6b: Stage 2A (WI-P2a) — `qwen4_index_scores_bm64_nax` Parity & Masking
//   T in {64, 67, 128, 256}, num_blocks in {256, 2048}, with/without evicted.
//   Validates FP64 reference AND exact parity vs `qwen4_index_scores_nax`.
// ============================================================================
Json test_qwen4_index_scores_bm64_nax(const MetalContext &ctx,
                                      const std::filesystem::path &libs) {
  constexpr U32 nh = 4u;
  constexpr U32 d = 128u;
  constexpr U32 ratio = 4u;
  constexpr U32 page_tokens = 64u;
  const auto ref_of = [](const MetalBuffer &b) {
    return Ref{&b, 0u, b.size()};
  };
  auto cmp_score = [](const std::pair<float, U32> &a,
                      const std::pair<float, U32> &b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second > b.second;
  };
  auto topk_recall = [&](std::vector<std::pair<float, U32>> &a,
                         std::vector<std::pair<float, U32>> &b,
                         U32 topk) -> double {
    std::partial_sort(a.begin(), a.begin() + topk, a.end(), cmp_score);
    std::partial_sort(b.begin(), b.begin() + topk, b.end(), cmp_score);
    std::vector<U32> ia_ids(topk), ib_ids(topk);
    for (U32 i = 0; i < topk; ++i) {
      ia_ids[i] = a[i].second;
      ib_ids[i] = b[i].second;
    }
    std::sort(ia_ids.begin(), ia_ids.end());
    std::sort(ib_ids.begin(), ib_ids.end());
    U32 hit = 0u;
    std::size_t ia = 0, ib = 0;
    while (ia < topk && ib < topk) {
      if (ia_ids[ia] == ib_ids[ib]) {
        ++hit;
        ++ia;
        ++ib;
      } else if (ia_ids[ia] < ib_ids[ib]) {
        ++ia;
      } else {
        ++ib;
      }
    }
    return double(hit) / double(topk);
  };

  Json cases = Json::array();
  for (const U32 tokens : {64u, 67u, 128u, 256u}) {
    for (const U32 num_blocks : {256u, 2048u}) {
      const U32 max_context = num_blocks * ratio;
      const U32 topk = (num_blocks >= 2048u) ? 512u : 64u;
      const U32 start_pos = max_context - tokens;
      const U32 num_pages = (max_context + page_tokens - 1u) / page_tokens;

      QwenModelConfig cfg = make_cfg(24u, 2u, 256u);
      cfg.is_qwen4_exp = true;
      cfg.hidden_size = 2048;
      cfg.num_experts = 256;
      cfg.indexer_n_heads = int(nh);
      cfg.indexer_head_dim = int(d);
      cfg.indexer_compress_ratio = int(ratio);
      cfg.indexer_budget = int(topk * ratio);

      std::vector<std::uint16_t> q_bf16(U64(tokens) * nh * d);
      std::vector<std::uint16_t> k_bf16(U64(num_blocks) * d);
      for (U32 t = 0; t < tokens; ++t) {
        for (U32 h = 0; h < nh; ++h) {
          for (U32 j = 0; j < d; ++j) {
            const float v =
                float(int((t * 37u + h * 19u + j * 13u + 7u) % 251u) - 125) /
                64.0f;
            q_bf16[(U64(t) * nh + h) * d + j] = float_to_bf16(v);
          }
        }
      }
      for (U32 b = 0; b < num_blocks; ++b) {
        const float blk_gain =
            ((b % 17u) == 0u) ? 2.4f : (((b % 5u) == 0u) ? 1.5f : 0.7f);
        for (U32 j = 0; j < d; ++j) {
          const float v =
              blk_gain *
              float(int((b * 29u + j * 11u + 5u) % 251u) - 125) / 64.0f;
          k_bf16[U64(b) * d + j] = float_to_bf16(v);
        }
      }

      std::vector<U32> pages(num_pages);
      for (U32 lp = 0; lp < num_pages; ++lp) {
        pages[lp] = ((lp > 0u) && ((lp % 7u) == 3u)) ? 0xFFFFFFFFu : lp;
      }

      const auto qb = ctx.upload(std::as_bytes(std::span(q_bf16)));
      const auto kb = ctx.upload(std::as_bytes(std::span(k_bf16)));
      const auto pb = ctx.upload(std::as_bytes(std::span(pages)));

      for (const bool mask_evicted : {false, true}) {
        constexpr float kSentinel = 12345.5f;
        std::vector<float> init_scores(U64(tokens) * num_blocks, kSentinel);
        auto sb_bm64 = ctx.upload(std::as_bytes(std::span(init_scores)));
        auto sb_nax = ctx.upload(std::as_bytes(std::span(init_scores)));

        Encoder enc_bm64(ctx, libs, tokens,
                         "m2.qsa.idx64." + std::to_string(tokens) + "." +
                             std::to_string(num_blocks) + "." +
                             (mask_evicted ? "ev" : "plain"));
        emit_qwen4_index_scores_bm64_nax(
            enc_bm64, cfg, max_context, tokens, ref_of(qb), ref_of(kb),
            ref_of(sb_bm64), std::nullopt, std::nullopt,
            mask_evicted ? ref_of(pb) : Ref{}, page_tokens,
            mask_evicted ? 1U : 0U, start_pos);
        auto prof_bm64 = enc_bm64.finish();
        exec_profile(ctx, prof_bm64);

        Encoder enc_nax(ctx, libs, tokens,
                        "m2.qsa.idx16ref." + std::to_string(tokens) + "." +
                            std::to_string(num_blocks) + "." +
                            (mask_evicted ? "ev" : "plain"));
        emit_qwen4_index_scores_nax(
            enc_nax, cfg, max_context, tokens, ref_of(qb), ref_of(kb),
            ref_of(sb_nax), std::nullopt, std::nullopt,
            mask_evicted ? ref_of(pb) : Ref{}, page_tokens,
            mask_evicted ? 1U : 0U, start_pos);
        auto prof_nax = enc_nax.finish();
        exec_profile(ctx, prof_nax);

        const auto gpu_scores = read_f32(sb_bm64, U64(tokens) * num_blocks);
        const auto nax_scores = read_f32(sb_nax, U64(tokens) * num_blocks);
        const double inv_sqrt_d = 1.0 / std::sqrt(double(d));
        double dot = 0.0, ng = 0.0, nr = 0.0, max_abs = 0.0;
        double max_abs_vs_nax = 0.0;
        U64 evicted_checked = 0;
        double min_recall = 1.0;
        double min_recall_vs_nax = 1.0;

        for (U32 t = 0; t < tokens; ++t) {
          const U32 count_t = (start_pos + t + 1u) / ratio;
          require(count_t > topk && count_t <= num_blocks,
                  "Unexpected QSA index bm64 test count_t");
          std::vector<std::pair<float, U32>> ref_row(count_t);
          std::vector<std::pair<float, U32>> gpu_row(count_t);
          std::vector<std::pair<float, U32>> nax_row(count_t);

          for (U32 b = 0; b < num_blocks; ++b) {
            const float gv = gpu_scores[U64(t) * num_blocks + b];
            const float nv = nax_scores[U64(t) * num_blocks + b];
            if (b >= count_t) {
              require(gv == kSentinel,
                      "qwen4_index_scores_bm64_nax overwrote causal tail");
              continue;
            }
            const U32 lpage = (b * ratio) / page_tokens;
            const bool is_ev = mask_evicted && (pages[lpage] == 0xFFFFFFFFu);
            if (is_ev) {
              U32 gbits = 0u;
              std::memcpy(&gbits, &gv, sizeof(U32));
              require(gbits == 0xFF800000u && std::isinf(gv) && gv < 0.0f,
                      "BM64 evicted block was not strictly -INFINITY");
              ++evicted_checked;
              ref_row[b] = {-INFINITY, b};
              gpu_row[b] = {gv, b};
              nax_row[b] = {nv, b};
              continue;
            }
            double sum = 0.0;
            for (U32 h = 0; h < nh; ++h) {
              double hd_dot = 0.0;
              for (U32 j = 0; j < d; ++j) {
                hd_dot +=
                    double(bf16_to_float(q_bf16[(U64(t) * nh + h) * d + j])) *
                    double(bf16_to_float(k_bf16[U64(b) * d + j]));
              }
              if (hd_dot > 0.0) {
                sum += hd_dot;
              }
            }
            const double rv = sum * inv_sqrt_d;
            require(std::isfinite(gv),
                    "qwen4_index_scores_bm64_nax produced non-finite score");
            dot += double(gv) * rv;
            ng += double(gv) * double(gv);
            nr += rv * rv;
            max_abs = std::max(max_abs, std::abs(double(gv) - rv));
            max_abs_vs_nax =
                std::max(max_abs_vs_nax, std::abs(double(gv) - double(nv)));
            ref_row[b] = {float(rv), b};
            gpu_row[b] = {gv, b};
            nax_row[b] = {nv, b};
          }

          if (num_blocks >= 2048u) {
            auto gpu_copy = gpu_row;
            min_recall =
                std::min(min_recall, topk_recall(ref_row, gpu_row, topk));
            min_recall_vs_nax =
                std::min(min_recall_vs_nax, topk_recall(nax_row, gpu_copy, topk));
          }
        }

        const double cos_sim =
            (ng > 0.0 && nr > 0.0) ? (dot / std::sqrt(ng * nr)) : 1.0;
        require(cos_sim >= 0.9999,
                "qwen4_index_scores_bm64_nax cos_sim < 0.9999: " +
                    std::to_string(cos_sim));
        require(max_abs_vs_nax <= 1e-4,
                "qwen4_index_scores_bm64_nax max_abs_vs_nax > 1e-4: " +
                    std::to_string(max_abs_vs_nax));
        if (mask_evicted) {
          require(evicted_checked > 0u, "BM64 no evicted blocks checked");
        }
        if (num_blocks >= 2048u) {
          require(min_recall >= 0.995,
                  "qwen4_index_scores_bm64_nax top-512 recall < 99.5%: " +
                      std::to_string(min_recall));
          require(min_recall_vs_nax == 1.0,
                  "qwen4_index_scores_bm64_nax top-512 recall vs nax < 1.0: " +
                      std::to_string(min_recall_vs_nax));
        }

        cases.push_back({{"tokens", tokens},
                         {"num_blocks", num_blocks},
                         {"mask_evicted", mask_evicted},
                         {"cos_sim", cos_sim},
                         {"max_abs", max_abs},
                         {"max_abs_vs_nax", max_abs_vs_nax},
                         {"evicted_checked", evicted_checked},
                         {"top512_min_recall", min_recall},
                         {"top512_min_recall_vs_nax", min_recall_vs_nax}});
      }
    }
  }
  return cases;
}

// ============================================================================
// Test 7: Qwen4 QSA Prefill Route B —
//   `qwen4_sparse_attention_prefill_nax_{affine4_planar,bf16}_hd256` Parity
//   T = 32, pos = 2048, qh = 24, kvh = 2, hd = 256, ratio = 4, topk = 512.
// ============================================================================
Json test_qwen4_sparse_attention_prefill_nax_hd256(
    const MetalContext &ctx, const std::filesystem::path &libs) {
  constexpr U32 tokens = 32u;
  constexpr U32 start_pos = 2048u;
  constexpr U32 qh = 24u;
  constexpr U32 kvh = 2u;
  constexpr U32 hd = 256u;
  constexpr U32 ratio = 4u;
  constexpr U32 topk = 512u;
  constexpr U32 page_tokens = 64u;
  constexpr U32 total_kv = start_pos + tokens; // 2080 (complete = 512..520)
  constexpr U32 pages = (total_kv + page_tokens - 1u) / page_tokens; // 33
  constexpr U32 q_stride = qh * hd * 2u;
  constexpr U32 kv_width = kvh * hd;
  constexpr U32 repeat = qh / kvh;

  QwenModelConfig cfg = make_cfg(qh, kvh, hd);
  cfg.is_qwen4_exp = true;
  cfg.indexer_n_heads = 4;
  cfg.indexer_head_dim = 128;
  cfg.indexer_compress_ratio = int(ratio);
  cfg.indexer_budget = int(topk * ratio);

  std::vector<U32> page_table(pages);
  std::iota(page_table.begin(), page_table.end(), 0u);
  std::reverse(page_table.begin(), page_table.end());

  std::vector<std::uint16_t> query(U64(tokens) * q_stride);
  for (U32 t = 0; t < tokens; ++t) {
    for (U32 h = 0; h < qh; ++h) {
      const U64 base = U64(t) * q_stride + U64(h) * 2u * hd;
      for (U32 d = 0; d < hd; ++d) {
        const float qv =
            float(int((t * 17u + h * 29u + d * 13u + 7u) % 251u) - 125) / 80.0f;
        const float gv =
            float(int((t * 11u + h * 19u + d * 5u + 3u) % 211u) - 105) / 100.0f;
        query[base + d] = float_to_bf16(qv);
        query[base + hd + d] = float_to_bf16(gv);
      }
    }
  }

  std::vector<std::uint16_t> raw_k(U64(total_kv) * kv_width);
  std::vector<std::uint16_t> raw_v(U64(total_kv) * kv_width);
  for (U32 pos = 0; pos < total_kv; ++pos) {
    for (U32 h = 0; h < kvh; ++h) {
      const U64 base = (U64(pos) * kvh + h) * hd;
      for (U32 d = 0; d < hd; ++d) {
        const float kv =
            float(int((pos * 23u + h * 37u + d * 11u + 19u) % 251u) - 125) /
            96.0f;
        const float vv =
            0.35f * std::sin(0.05f * float(d) + 0.2f * float(pos & 31u)) +
            float(int((pos * 13u + h * 41u + d * 7u + 29u) % 251u) - 125) /
                140.0f;
        raw_k[base + d] = float_to_bf16(kv);
        raw_v[base + d] = float_to_bf16(vv);
      }
    }
  }

  // Build valid ascending sparse block selections for every token t.
  std::vector<U32> selected(U64(tokens) * topk, 0u);
  for (U32 t = 0; t < tokens; ++t) {
    const U32 end = start_pos + t + 1u;
    const U32 complete = end / ratio;
    if (complete > topk) {
      const U32 skip = complete - topk;
      for (U32 i = 0; i < topk; ++i) {
        // Keep sinks (0..3) and drop blocks near (4 + (t % skip)) so every row
        // has a distinct sparse selection within [0, complete).
        const U32 blk = (i < 4u) ? i : (i + skip);
        selected[U64(t) * topk + i] = blk;
      }
    } else {
      for (U32 i = 0; i < topk; ++i) {
        selected[U64(t) * topk + i] = i;
      }
    }
  }

  const auto ref_of = [](const MetalBuffer &b) {
    return Ref{&b, 0u, b.size()};
  };
  const auto qb = ctx.upload(std::as_bytes(std::span(query)));
  const auto ptb = ctx.upload(std::as_bytes(std::span(page_table)));
  const auto selb = ctx.upload(std::as_bytes(std::span(selected)));
  const U64 out_elems = U64(tokens) * qh * hd;

  auto f16_bits_to_float = [](std::uint16_t h) -> float {
    const U32 s = (U32(h) & 0x8000u) << 16u;
    const U32 e = (U32(h) >> 10u) & 0x1Fu;
    const U32 m = U32(h) & 0x3FFu;
    U32 f = 0u;
    if (e == 0u) {
      if (m != 0u) {
        int exp = -14;
        U32 mant = m;
        while ((mant & 0x400u) == 0u) {
          mant <<= 1u;
          --exp;
        }
        mant &= 0x3FFu;
        f = s | (U32(exp + 127) << 23u) | (mant << 13u);
      } else {
        f = s;
      }
    } else if (e == 31u) {
      f = s | 0x7F800000u | (m << 13u);
    } else {
      f = s | ((e + 112u) << 23u) | (m << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(float));
    return out;
  };

  auto dequant_affine4_planar =
      [&](const std::vector<std::byte> &raw, U32 phys, U32 within, U32 kvh_i,
          std::array<float, hd> &dst) {
        const U64 head_codes = U64(page_tokens) * 128ull;
        const U64 head_bytes = head_codes + U64(page_tokens) * 16ull + 32ull;
        const U64 page_bytes = U64(kvh) * head_bytes;
        const auto *page_ptr =
            reinterpret_cast<const std::uint8_t *>(raw.data()) +
            U64(phys) * page_bytes;
        const auto *codes = page_ptr + U64(kvh_i) * head_codes;
        const auto *meta_u16 = reinterpret_cast<const std::uint16_t *>(
            page_ptr + U64(kvh) * head_codes +
            (U64(kvh_i) * page_tokens + within) * 16ull);
        for (U32 grp = 0; grp < 2u; ++grp) {
          const float sc = f16_bits_to_float(meta_u16[grp]);
          const float zr = f16_bits_to_float(meta_u16[4u + grp]);
          const auto *row_c = codes + (U64(grp) * page_tokens + within) * 64ull;
          for (U32 j = 0; j < 128u; ++j) {
            const U32 nib = (U32(row_c[j >> 1u]) >> ((j & 1u) * 4u)) & 15u;
            dst[grp * 128u + j] = sc * float(nib) + zr;
          }
        }
      };

  Json results = Json::object();
  for (const U32 kv_mode : {0u, 2u}) {
    const bool is_aff4 = (kv_mode == 2u);
    std::optional<MetalBuffer> kb_storage, vb_storage;
    std::vector<float> ref_k_f32(U64(total_kv) * kv_width);
    std::vector<float> ref_v_f32(U64(total_kv) * kv_width);

    if (!is_aff4) {
      std::vector<std::uint16_t> paged_k(U64(pages) * page_tokens * kv_width,
                                         0u);
      std::vector<std::uint16_t> paged_v(paged_k.size(), 0u);
      for (U32 pos = 0; pos < total_kv; ++pos) {
        const U64 phys = U64(page_table[pos / page_tokens]) * page_tokens +
                         (pos % page_tokens);
        std::copy_n(raw_k.begin() + U64(pos) * kv_width, kv_width,
                    paged_k.begin() + phys * kv_width);
        std::copy_n(raw_v.begin() + U64(pos) * kv_width, kv_width,
                    paged_v.begin() + phys * kv_width);
      }
      kb_storage.emplace(ctx.upload(std::as_bytes(std::span(paged_k))));
      vb_storage.emplace(ctx.upload(std::as_bytes(std::span(paged_v))));
      for (std::size_t i = 0; i < raw_k.size(); ++i) {
        ref_k_f32[i] = bf16_to_float(raw_k[i]);
        ref_v_f32[i] = bf16_to_float(raw_v[i]);
      }
    } else {
      const U64 pbytes = affine4_page_bytes(page_tokens, kvh, hd);
      kb_storage.emplace(ctx.make_buffer(U64(pages) * pbytes));
      vb_storage.emplace(ctx.make_buffer(U64(pages) * pbytes));
      const auto k_in = ctx.upload(std::as_bytes(std::span(raw_k)));
      const auto v_in = ctx.upload(std::as_bytes(std::span(raw_v)));
      const auto app_params =
          words({qh, kvh, hd, total_kv, 0u, pages * page_tokens, page_tokens,
                 pages, q_stride, hd * 2u, kv_width, kv_width, q_stride,
                 hd * 2u});
      Encoder enc_app(ctx, libs, total_kv, "m2.qsa.prefill.aff4.append");
      emit_paged_kv_append_affine4_g128(enc_app, cfg, total_kv, ref_of(k_in),
                                        ref_of(v_in), ref_of(*kb_storage),
                                        ref_of(*vb_storage), ref_of(ptb),
                                        app_params);
      auto prof_app = enc_app.finish();
      exec_profile(ctx, prof_app);

      const auto k_raw = kb_storage->read(0, kb_storage->size());
      const auto v_raw = vb_storage->read(0, vb_storage->size());
      for (U32 pos = 0; pos < total_kv; ++pos) {
        const U32 phys = page_table[pos / page_tokens];
        const U32 within = pos % page_tokens;
        for (U32 h = 0; h < kvh; ++h) {
          std::array<float, hd> kv_vec{}, vv_vec{};
          dequant_affine4_planar(k_raw, phys, within, h, kv_vec);
          dequant_affine4_planar(v_raw, phys, within, h, vv_vec);
          const U64 base = (U64(pos) * kvh + h) * hd;
          std::copy(kv_vec.begin(), kv_vec.end(), ref_k_f32.begin() + base);
          std::copy(vv_vec.begin(), vv_vec.end(), ref_v_f32.begin() + base);
        }
      }
    }

    auto out_buf = ctx.make_buffer(out_elems * 2ULL);
    const auto params = words({qh, kvh, hd, tokens, start_pos,
                               pages * page_tokens, page_tokens, pages,
                               q_stride, hd * 2u, kv_width, kv_width, q_stride,
                               hd * 2u});
    Encoder enc(ctx, libs, tokens,
                is_aff4 ? "m2.qsa.prefill.aff4" : "m2.qsa.prefill.bf16");
    emit_qwen4_sparse_attention_prefill_nax_hd256(
        enc, cfg, tokens, kv_mode, ref_of(qb), sub(ref_of(qb), hd * 2u),
        ref_of(*kb_storage), ref_of(*vb_storage), ref_of(out_buf), ref_of(ptb),
        ref_of(selb), params);
    auto prof = enc.finish();
    exec_profile(ctx, prof);
    const auto gpu_bits = read_u16(out_buf, out_elems);

    // Exact FP64 CPU reference over the exact selected blocks + causal tail.
    std::vector<float> cpu_ref(out_elems, 0.0f);
    for (U32 t = 0; t < tokens; ++t) {
      const U32 end = start_pos + t + 1u;
      const U32 complete = end / ratio;
      const U32 tail = end % ratio;
      const bool is_sparse = (complete > topk);
      const U32 full_blocks = is_sparse ? topk : complete;
      std::vector<U32> kv_positions;
      kv_positions.reserve(full_blocks * ratio + tail);
      for (U32 bi = 0; bi < full_blocks; ++bi) {
        const U32 blk = is_sparse ? selected[U64(t) * topk + bi] : bi;
        for (U32 k = 0; k < ratio; ++k) {
          kv_positions.push_back(blk * ratio + k);
        }
      }
      for (U32 k = 0; k < tail; ++k) {
        kv_positions.push_back(complete * ratio + k);
      }

      for (U32 h = 0; h < qh; ++h) {
        const U32 kvh_i = h / repeat;
        const U64 qb_off = U64(t) * q_stride + U64(h) * 2u * hd;
        const U64 gb_off = qb_off + hd;
        const U64 ob_off = (U64(t) * qh + h) * hd;
        std::vector<double> sc(kv_positions.size());
        double mx = -INFINITY;
        for (std::size_t idx = 0; idx < kv_positions.size(); ++idx) {
          const U32 pos = kv_positions[idx];
          const U64 kb_off = (U64(pos) * kvh + kvh_i) * hd;
          double dot = 0.0;
          for (U32 d = 0; d < hd; ++d) {
            dot += double(bf16_to_float(query[qb_off + d])) *
                   double(ref_k_f32[kb_off + d]);
          }
          sc[idx] = dot / 16.0;
          mx = std::max(mx, sc[idx]);
        }
        double denom = 0.0;
        std::array<double, hd> acc{};
        for (std::size_t idx = 0; idx < kv_positions.size(); ++idx) {
          const double w = std::exp(sc[idx] - mx);
          denom += w;
          const U32 pos = kv_positions[idx];
          const U64 vb_off = (U64(pos) * kvh + kvh_i) * hd;
          for (U32 d = 0; d < hd; ++d) {
            acc[d] += w * double(ref_v_f32[vb_off + d]);
          }
        }
        for (U32 d = 0; d < hd; ++d) {
          const double g = bf16_to_float(query[gb_off + d]);
          const double sig = 1.0 / (1.0 + std::exp(-g));
          cpu_ref[ob_off + d] = float((acc[d] / denom) * sig);
        }
      }
    }

    const auto m = compare_bf16_vs_f32(gpu_bits, cpu_ref);
    const std::string tag = is_aff4 ? "affine4_planar" : "bf16";
    require(m.non_finite == 0u,
            "qwen4_sparse_attention_prefill_nax_" + tag +
                "_hd256 produced non-finite values");
    require(m.cos_sim >= 0.9995 && m.max_abs <= 1e-2,
            "qwen4_sparse_attention_prefill_nax_" + tag +
                "_hd256 parity failed: cos_sim=" + std::to_string(m.cos_sim) +
                " max_abs=" + std::to_string(m.max_abs));
    results[tag] = {{"kernel", prof.attention_kernel},
                    {"cos_sim", m.cos_sim},
                    {"max_abs", m.max_abs},
                    {"rel_l2", m.rel_l2},
                    {"non_finite", m.non_finite}};
  }
  return results;
}

// ============================================================================
// Test 8: Stage 8 WI2 — Qwen4-35B-A3B 10L QSA Prefill G=4 Exact-Union Parity
//   Covers dense branch (start=0), mixed dense+sparse boundary (start=2049),
//   deep sparse with t % 4 != 0 (tokens=29, start=2101), unsorted selected[],
//   both affine4_planar (kv_mode=2) & bf16 (kv_mode=0), exact 1-token parity,
//   and gating (OMLX_M5_DISABLE_Q4_PREFILL_G4=1, Flash-Next h=2560 E=512, E=16).
// ============================================================================
Json test_qwen4_sparse_attention_prefill_g4_nax_hd256(
    const MetalContext &ctx, const std::filesystem::path &libs) {
  constexpr U32 qh = 16u;
  constexpr U32 kvh = 2u;
  constexpr U32 hd = 256u;
  constexpr U32 ratio = 4u;
  constexpr U32 topk = 512u;
  constexpr U32 page_tokens = 64u;
  constexpr U32 q_stride = qh * hd * 2u;
  constexpr U32 kv_width = kvh * hd;
  constexpr U64 kUnionStride = 2052ULL;

  QwenModelConfig cfg = make_cfg(qh, kvh, hd);
  cfg.is_qwen4_exp = true;
  cfg.hidden_size = 2048;
  cfg.num_experts = 256;
  cfg.indexer_n_heads = 4;
  cfg.indexer_head_dim = 128;
  cfg.indexer_compress_ratio = int(ratio);
  cfg.indexer_budget = int(topk * ratio);

  struct CaseSpec {
    const char *name;
    U32 tokens;
    U32 start_pos;
    bool unsorted;
  };
  const std::array<CaseSpec, 4> cases = {{
      {"dense_t19_s0", 19u, 0u, false},
      {"mixed_boundary_t17_s2049", 17u, 2049u, false},
      {"sparse_unsorted_t29_s2101", 29u, 2101u, true},
      {"sparse_sorted_t21_s2205", 21u, 2205u, false},
  }};

  const auto ref_of = [](const MetalBuffer &b) {
    return Ref{&b, 0u, b.size()};
  };
  Json out_json = Json::object();

  for (const auto &cs : cases) {
    const U32 tokens = cs.tokens;
    const U32 start_pos = cs.start_pos;
    const U32 total_kv = start_pos + tokens;
    const U32 pages = (total_kv + page_tokens - 1u) / page_tokens;

    std::vector<U32> page_table(pages);
    std::iota(page_table.begin(), page_table.end(), 0u);
    std::reverse(page_table.begin(), page_table.end());

    std::vector<std::uint16_t> query(U64(tokens) * q_stride);
    for (U32 t = 0; t < tokens; ++t) {
      for (U32 h = 0; h < qh; ++h) {
        const U64 base = U64(t) * q_stride + U64(h) * 2u * hd;
        for (U32 d = 0; d < hd; ++d) {
          const float qv =
              float(int((t * 17u + h * 29u + d * 13u + 7u) % 251u) - 125) / 80.0f;
          const float gv =
              float(int((t * 11u + h * 19u + d * 5u + 3u) % 211u) - 105) / 100.0f;
          query[base + d] = float_to_bf16(qv);
          query[base + hd + d] = float_to_bf16(gv);
        }
      }
    }

    std::vector<std::uint16_t> raw_k(U64(total_kv) * kv_width);
    std::vector<std::uint16_t> raw_v(U64(total_kv) * kv_width);
    for (U32 pos = 0; pos < total_kv; ++pos) {
      for (U32 h = 0; h < kvh; ++h) {
        const U64 base = (U64(pos) * kvh + h) * hd;
        for (U32 d = 0; d < hd; ++d) {
          const float kv =
              float(int((pos * 23u + h * 37u + d * 11u + 19u) % 251u) - 125) /
              96.0f;
          const float vv =
              0.35f * std::sin(0.05f * float(d) + 0.2f * float(pos & 31u)) +
              float(int((pos * 13u + h * 41u + d * 7u + 29u) % 251u) - 125) /
                  140.0f;
          raw_k[base + d] = float_to_bf16(kv);
          raw_v[base + d] = float_to_bf16(vv);
        }
      }
    }

    std::vector<U32> selected(U64(tokens) * topk, 0xDEADBEEFu);
    for (U32 t = 0; t < tokens; ++t) {
      const U32 end = start_pos + t + 1u;
      const U32 complete = end / ratio;
      if (complete > topk) {
        const U32 skip = complete - topk;
        std::vector<U32> row_sel(topk);
        for (U32 i = 0; i < topk; ++i) {
          const U32 shift = (t + i) % (skip + 1u);
          (void)shift;
          // Distinct per-token subset with high overlap + varying boundary drops.
          const U32 drop_pos = 4u + ((t * 3u) % (topk - 8u));
          row_sel[i] = (i < drop_pos) ? i : (i + skip);
        }
        if (cs.unsorted) {
          std::reverse(row_sel.begin(), row_sel.end());
        }
        std::copy(row_sel.begin(), row_sel.end(), selected.begin() + U64(t) * topk);
      }
    }

    const auto qb = ctx.upload(std::as_bytes(std::span(query)));
    const auto ptb = ctx.upload(std::as_bytes(std::span(page_table)));
    const auto selb = ctx.upload(std::as_bytes(std::span(selected)));
    const U32 num_groups = (tokens + 3u) / 4u;
    auto union_packed_buf = ctx.make_buffer(U64(num_groups) * kUnionStride * 4ULL);
    auto union_count_buf = ctx.make_buffer(U64(num_groups) * 4ULL);
    const U64 out_elems = U64(tokens) * qh * hd;

    Json case_json = Json::object();
    for (const U32 kv_mode : {0u, 2u}) {
      const bool is_aff4 = (kv_mode == 2u);
      std::optional<MetalBuffer> kb_storage, vb_storage;
      if (!is_aff4) {
        std::vector<std::uint16_t> paged_k(U64(pages) * page_tokens * kv_width, 0u);
        std::vector<std::uint16_t> paged_v(paged_k.size(), 0u);
        for (U32 pos = 0; pos < total_kv; ++pos) {
          const U64 phys = U64(page_table[pos / page_tokens]) * page_tokens +
                           (pos % page_tokens);
          std::copy_n(raw_k.begin() + U64(pos) * kv_width, kv_width,
                      paged_k.begin() + phys * kv_width);
          std::copy_n(raw_v.begin() + U64(pos) * kv_width, kv_width,
                      paged_v.begin() + phys * kv_width);
        }
        kb_storage.emplace(ctx.upload(std::as_bytes(std::span(paged_k))));
        vb_storage.emplace(ctx.upload(std::as_bytes(std::span(paged_v))));
      } else {
        const U64 pbytes = affine4_page_bytes(page_tokens, kvh, hd);
        kb_storage.emplace(ctx.make_buffer(U64(pages) * pbytes));
        vb_storage.emplace(ctx.make_buffer(U64(pages) * pbytes));
        const auto k_in = ctx.upload(std::as_bytes(std::span(raw_k)));
        const auto v_in = ctx.upload(std::as_bytes(std::span(raw_v)));
        const auto app_params =
            words({qh, kvh, hd, total_kv, 0u, pages * page_tokens, page_tokens,
                   pages, q_stride, hd * 2u, kv_width, kv_width, q_stride,
                   hd * 2u});
        Encoder enc_app(ctx, libs, total_kv,
                        std::string("m2.qsa.g4.app.") + cs.name);
        emit_paged_kv_append_affine4_g128(enc_app, cfg, total_kv, ref_of(k_in),
                                          ref_of(v_in), ref_of(*kb_storage),
                                          ref_of(*vb_storage), ref_of(ptb),
                                          app_params);
        auto prof_app = enc_app.finish();
        exec_profile(ctx, prof_app);
      }

      const auto params = words({qh, kvh, hd, tokens, start_pos,
                                 pages * page_tokens, page_tokens, pages,
                                 q_stride, hd * 2u, kv_width, kv_width, q_stride,
                                 hd * 2u});
      auto out_ref_buf = ctx.make_buffer(out_elems * 2ULL);
      auto out_g4_buf = ctx.make_buffer(out_elems * 2ULL);

      // 1. Reference 1-token/TG NAX kernel.
      {
        Encoder enc_ref(ctx, libs, tokens,
                        std::string("m2.qsa.g4.ref.") + cs.name + "." +
                            std::to_string(kv_mode));
        emit_qwen4_sparse_attention_hd256(
            enc_ref, cfg, tokens, kv_mode, ref_of(qb), sub(ref_of(qb), hd * 2u),
            ref_of(*kb_storage), ref_of(*vb_storage), ref_of(out_ref_buf),
            ref_of(ptb), ref_of(selb), Ref{}, Ref{}, Ref{}, params, std::nullopt,
            std::nullopt, 80u, /*allow_split=*/false, Ref{},
            /*use_nax_prefill=*/true, false, false,
            /*allow_q4_35b_prefill_g4=*/false);
        auto prof_ref = enc_ref.finish();
        require(prof_ref.attention_kernel.find("_g4_nax_") == std::string::npos,
                "1-token reference unexpectedly routed to G=4 kernel");
        exec_profile(ctx, prof_ref);
      }

      // 2. Stage 8 WI2 G=4 exact-union NAX kernel (non-split).
      {
        ScopedEnv enable_g4("OMLX_M5_DISABLE_Q4_PREFILL_G4", nullptr);
        ScopedEnv dis_cspl("OMLX_M5_DISABLE_Q4_S10_QSA_CHUNK_SPLIT", "1");
        Encoder enc_g4(ctx, libs, tokens,
                       std::string("m2.qsa.g4.cand.") + cs.name + "." +
                           std::to_string(kv_mode));
        emit_qwen4_sparse_attention_hd256(
            enc_g4, cfg, tokens, kv_mode, ref_of(qb), sub(ref_of(qb), hd * 2u),
            ref_of(*kb_storage), ref_of(*vb_storage), ref_of(out_g4_buf),
            ref_of(ptb), ref_of(selb), Ref{}, Ref{}, Ref{}, params, std::nullopt,
            std::nullopt, 80u, /*allow_split=*/false, Ref{},
            /*use_nax_prefill=*/true, false, false,
            /*allow_q4_35b_prefill_g4=*/true, ref_of(union_packed_buf),
            ref_of(union_count_buf));
        auto prof_g4 = enc_g4.finish();
        require(prof_g4.attention_kernel.find("_g4_nax_") != std::string::npos,
                "G=4 exact-union failed to route to G=4 kernel: " +
                    prof_g4.attention_kernel);
        exec_profile(ctx, prof_g4);
      }

      const auto ref_bits = read_u16(out_ref_buf, out_elems);
      const auto g4_bits = read_u16(out_g4_buf, out_elems);
      std::vector<float> ref_f32(out_elems);
      for (U64 i = 0; i < out_elems; ++i) {
        ref_f32[i] = bf16_to_float(ref_bits[i]);
      }
      const auto m = compare_bf16_vs_f32(g4_bits, ref_f32);
      const std::string tag = is_aff4 ? "affine4_planar" : "bf16";
      case_json[tag] = {{"cos_sim", m.cos_sim},
                        {"max_abs", m.max_abs},
                        {"rel_l2", m.rel_l2},
                        {"non_finite", m.non_finite}};
      require(m.non_finite == 0u,
              std::string(cs.name) + " " + tag + " produced non-finite values");
      require(m.cos_sim >= 0.9995 && m.max_abs <= 1e-2,
              std::string(cs.name) + " " + tag +
                  " G=4 vs 1-token parity failed: cos_sim=" +
                  std::to_string(m.cos_sim) +
                  " max_abs=" + std::to_string(m.max_abs));
    }
    out_json[cs.name] = std::move(case_json);
  }

  // Stage 3B (WI-P3b): G=4 Split-KV parity, gating, and M5U T-sweep micro-bench.
  {
    auto split_max_b = ctx.make_buffer(32ULL * qh * 64ULL * 4ULL);
    auto split_sum_b = ctx.make_buffer(32ULL * qh * 64ULL * 4ULL);
    auto split_out_b = ctx.make_buffer(32ULL * qh * 64ULL * 256ULL * 4ULL);

    struct SpCase {
      const char *name;
      U32 tokens;
      U32 start_pos;
      bool evict;
    };
    const std::array<SpCase, 4> sp_cases = {{
        {"dense_t19_s0", 19u, 0u, false},
        {"mixed_boundary_t17_s2049", 17u, 2049u, false},
        {"sparse_t128_s16384", 128u, 16384u, false},
        {"evicted_tail_t5_s2112", 5u, 2112u, true},
    }};
    Json sp_json = Json::object();
    for (const auto &sc : sp_cases) {
      const U32 tokens = sc.tokens;
      const U32 start_pos = sc.start_pos;
      const U32 total_kv = start_pos + tokens;
      const U32 pages = (total_kv + page_tokens - 1u) / page_tokens;
      std::vector<U32> page_table(pages);
      std::iota(page_table.begin(), page_table.end(), 0u);
      if (sc.evict) {
        for (U32 lp = 2u; lp + 2u < pages; lp += 5u) page_table[lp] = 0xFFFFFFFFu;
      }
      std::vector<U32> dense_pt(pages);
      std::iota(dense_pt.begin(), dense_pt.end(), 0u);
      std::vector<std::uint16_t> query(U64(tokens) * q_stride);
      for (U64 i = 0; i < query.size(); ++i)
        query[i] = float_to_bf16(float(int((i * 19u + 7u) % 251u) - 125) / 90.0f);
      std::vector<std::uint16_t> raw_k(U64(total_kv) * kv_width);
      std::vector<std::uint16_t> raw_v(U64(total_kv) * kv_width);
      for (U64 i = 0; i < raw_k.size(); ++i) {
        raw_k[i] = float_to_bf16(float(int((i * 23u + 13u) % 251u) - 125) / 100.0f);
        raw_v[i] = float_to_bf16(float(int((i * 17u + 29u) % 251u) - 125) / 120.0f);
      }
      std::vector<U32> selected(U64(tokens) * topk, 0u);
      for (U32 t = 0; t < tokens; ++t) {
        const U32 comp = (start_pos + t + 1u) / ratio;
        if (comp > topk) {
          for (U32 i = 0; i < topk; ++i)
            selected[U64(t) * topk + i] = (i * 3u + t) % comp;
        }
      }
      const auto qb = ctx.upload(std::as_bytes(std::span(query)));
      const auto ptb = ctx.upload(std::as_bytes(std::span(page_table)));
      const auto dptb = ctx.upload(std::as_bytes(std::span(dense_pt)));
      const auto selb = ctx.upload(std::as_bytes(std::span(selected)));
      const U32 num_groups = (tokens + 3u) / 4u;
      auto up_b = ctx.make_buffer(U64(num_groups) * kUnionStride * 4ULL);
      auto uc_b = ctx.make_buffer(U64(num_groups) * 4ULL);
      const U64 out_elems = U64(tokens) * qh * hd;
      Json cj = Json::object();
      for (const U32 kv_mode : {2u, 0u}) {
        const bool is_aff4 = (kv_mode == 2u);
        std::optional<MetalBuffer> kb, vb;
        if (!is_aff4) {
          std::vector<std::uint16_t> pk(U64(pages) * page_tokens * kv_width, 0u);
          std::vector<std::uint16_t> pv(pk.size(), 0u);
          for (U32 pos = 0; pos < total_kv; ++pos) {
            const U32 lp = pos / page_tokens;
            if (page_table[lp] == 0xFFFFFFFFu) continue;
            const U64 ph = U64(page_table[lp]) * page_tokens + (pos % page_tokens);
            std::copy_n(raw_k.begin() + U64(pos) * kv_width, kv_width, pk.begin() + ph * kv_width);
            std::copy_n(raw_v.begin() + U64(pos) * kv_width, kv_width, pv.begin() + ph * kv_width);
          }
          kb.emplace(ctx.upload(std::as_bytes(std::span(pk))));
          vb.emplace(ctx.upload(std::as_bytes(std::span(pv))));
        } else {
          const U64 pbytes = affine4_page_bytes(page_tokens, kvh, hd);
          kb.emplace(ctx.make_buffer(U64(pages) * pbytes));
          vb.emplace(ctx.make_buffer(U64(pages) * pbytes));
          const auto k_in = ctx.upload(std::as_bytes(std::span(raw_k)));
          const auto v_in = ctx.upload(std::as_bytes(std::span(raw_v)));
          const auto app_p = words({qh, kvh, hd, total_kv, 0u, pages * page_tokens,
                                    page_tokens, pages, q_stride, hd * 2u, kv_width,
                                    kv_width, q_stride, hd * 2u});
          Encoder ea(ctx, libs, total_kv, std::string("m2.s3b.app.") + sc.name);
          emit_paged_kv_append_affine4_g128(ea, cfg, total_kv, ref_of(k_in),
                                            ref_of(v_in), ref_of(*kb), ref_of(*vb),
                                            ref_of(dptb), app_p);
          auto pa = ea.finish();
          exec_profile(ctx, pa);
        }
        const auto params = words({qh, kvh, hd, tokens, start_pos,
                                   pages * page_tokens, page_tokens, pages,
                                   q_stride, hd * 2u, kv_width, kv_width,
                                   q_stride, hd * 2u});
        auto out_old = ctx.make_buffer(out_elems * 2ULL);
        auto out_sp = ctx.make_buffer(out_elems * 2ULL);
        {
          ScopedEnv en_g4("OMLX_M5_DISABLE_Q4_PREFILL_G4", nullptr);
          ScopedEnv dis_sp("OMLX_M5_DISABLE_Q4_S10_QSA_CHUNK_SPLIT", "1");
          Encoder e(ctx, libs, tokens, std::string("m2.s3b.old.") + sc.name);
          emit_qwen4_sparse_attention_hd256(
              e, cfg, tokens, kv_mode, ref_of(qb), sub(ref_of(qb), hd * 2u),
              ref_of(*kb), ref_of(*vb), ref_of(out_old), ref_of(ptb),
              ref_of(selb), ref_of(split_max_b), ref_of(split_sum_b),
              ref_of(split_out_b), params, std::nullopt, std::nullopt, 80u,
              false, Ref{}, true, false, false, true, ref_of(up_b),
              ref_of(uc_b));
          auto p = e.finish();
          require(p.attention_kernel.find("_split_partial_") == std::string::npos,
                  "OMLX_M5_DISABLE_Q4_S10_QSA_CHUNK_SPLIT=1 did not disable split");
          exec_profile(ctx, p);
        }
        U32 used_splits = 1u;
        {
          ScopedEnv en_g4("OMLX_M5_DISABLE_Q4_PREFILL_G4", nullptr);
          ScopedEnv en_sp("OMLX_M5_DISABLE_Q4_S10_QSA_CHUNK_SPLIT", nullptr);
          Encoder e(ctx, libs, tokens, std::string("m2.s3b.sp.") + sc.name);
          emit_qwen4_sparse_attention_hd256(
              e, cfg, tokens, kv_mode, ref_of(qb), sub(ref_of(qb), hd * 2u),
              ref_of(*kb), ref_of(*vb), ref_of(out_sp), ref_of(ptb),
              ref_of(selb), ref_of(split_max_b), ref_of(split_sum_b),
              ref_of(split_out_b), params, std::nullopt, std::nullopt, 80u,
              false, Ref{}, true, false, false, true, ref_of(up_b),
              ref_of(uc_b));
          auto p = e.finish();
          require(!p.split_attention,
                  "Stage 3B must not set profile.split_attention when "
                  "context_envelope == 0");
          require(p.attention_kernel.find("_split_partial_") != std::string::npos,
                  "Stage 3B did not route shallow chunk to split_partial: " +
                      p.attention_kernel);
          used_splits = p.split_count;
          exec_profile(ctx, p);
        }
        const auto old_b = read_u16(out_old, out_elems);
        const auto sp_b = read_u16(out_sp, out_elems);
        std::vector<float> old_f(out_elems);
        for (U64 i = 0; i < out_elems; ++i) old_f[i] = bf16_to_float(old_b[i]);
        const auto mm = compare_bf16_vs_f32(sp_b, old_f);
        cj[is_aff4 ? "affine4_planar" : "bf16"] = {
            {"splits", used_splits},
            {"cos_sim", mm.cos_sim},
            {"max_abs", mm.max_abs},
            {"non_finite", mm.non_finite}};
        require(mm.non_finite == 0u && mm.cos_sim >= 0.9998 &&
                    mm.max_abs <= 5e-3,
                std::string("Stage 3B parity fail [") + sc.name + "]: cos=" +
                    std::to_string(mm.cos_sim) +
                    " max_abs=" + std::to_string(mm.max_abs));
      }
      sp_json[sc.name] = std::move(cj);
    }

    // Gating checks: MAX_T=64 disables at T=128; T=512 (256>=160 TGs) stays non-split.
    {
      auto dummy = ctx.make_buffer(65536ULL);
      auto up = ctx.make_buffer(128ULL * kUnionStride * 4ULL);
      auto uc = ctx.make_buffer(1024ULL);
      {
        ScopedEnv mt("OMLX_M5_Q4_S10_QSA_CHUNK_SPLIT_MAX_T", "64");
        const auto ap = words({qh, kvh, hd, 128u, 16384u, 32768u, page_tokens,
                               512u, q_stride, hd * 2u, kv_width, kv_width,
                               q_stride, hd * 2u});
        Encoder e(ctx, libs, 128u, "m2.s3b.gate.maxt64");
        emit_qwen4_sparse_attention_hd256(
            e, cfg, 128u, 2u, ref_of(dummy), ref_of(dummy), ref_of(dummy),
            ref_of(dummy), ref_of(dummy), ref_of(dummy), ref_of(dummy),
            ref_of(split_max_b), ref_of(split_sum_b), ref_of(split_out_b), ap,
            std::nullopt, std::nullopt, 80u, false, Ref{}, true, false, false,
            true, ref_of(up), ref_of(uc));
        auto p = e.finish();
        require(p.attention_kernel ==
                    "qwen4_sparse_attention_prefill_g4_nax_affine4_planar_hd256",
                "MAX_T=64 did not disable split at T=128");
      }
      {
        ScopedEnv mt("OMLX_M5_Q4_S10_QSA_CHUNK_SPLIT_MAX_T", nullptr);
        const auto ap = words({qh, kvh, hd, 512u, 16384u, 32768u, page_tokens,
                               512u, q_stride, hd * 2u, kv_width, kv_width,
                               q_stride, hd * 2u});
        Encoder e(ctx, libs, 512u, "m2.s3b.gate.t512");
        emit_qwen4_sparse_attention_hd256(
            e, cfg, 512u, 2u, ref_of(dummy), ref_of(dummy), ref_of(dummy),
            ref_of(dummy), ref_of(dummy), ref_of(dummy), ref_of(dummy),
            ref_of(split_max_b), ref_of(split_sum_b), ref_of(split_out_b), ap,
            std::nullopt, std::nullopt, 80u, false, Ref{}, true, false, false,
            true, ref_of(up), ref_of(uc));
        auto p = e.finish();
        require(p.attention_kernel ==
                    "qwen4_sparse_attention_prefill_g4_nax_affine4_planar_hd256",
                "T=512 (256 TGs >= 160) unexpectedly split");
      }
    }

    // Pure GPU micro-benchmark sweep: T in {16, 32, 64, 128, 256} at start_pos=16384.
    {
      const U32 start_pos = 16384u;
      const U32 max_t = 256u;
      const U32 total_kv = start_pos + max_t;
      const U32 pages = (total_kv + page_tokens - 1u) / page_tokens;
      std::vector<U32> pt(pages);
      std::iota(pt.begin(), pt.end(), 0u);
      const auto ptb = ctx.upload(std::as_bytes(std::span(pt)));
      const U32 complete = start_pos / ratio;
      std::vector<std::uint16_t> query(U64(max_t) * q_stride, float_to_bf16(0.05f));
      std::vector<U32> selected(U64(max_t) * topk, 0u);
      for (U32 t = 0; t < max_t; ++t) {
        const U32 drop = (t * 2u) % (topk - 8u);
        for (U32 i = 0; i < topk; ++i)
          selected[U64(t) * topk + i] = (i < drop) ? i : (i + (complete - topk));
      }
      const auto qb = ctx.upload(std::as_bytes(std::span(query)));
      const auto selb = ctx.upload(std::as_bytes(std::span(selected)));
      auto up_b = ctx.make_buffer(U64(max_t / 4u) * kUnionStride * 4ULL);
      auto uc_b = ctx.make_buffer(U64(max_t / 4u) * 4ULL);
      auto out_b = ctx.make_buffer(U64(max_t) * qh * hd * 2ULL);
      auto kb = ctx.make_buffer(U64(pages) * affine4_page_bytes(page_tokens, kvh, hd));
      auto vb = ctx.make_buffer(U64(pages) * affine4_page_bytes(page_tokens, kvh, hd));
      kb.zero();
      vb.zero();
      Json sweep = Json::object();
      for (const U32 tokens : {16u, 32u, 64u, 128u, 256u}) {
        const auto params = words({qh, kvh, hd, tokens, start_pos,
                                   pages * page_tokens, page_tokens, pages,
                                   q_stride, hd * 2u, kv_width, kv_width,
                                   q_stride, hd * 2u});
        auto run_one = [&](bool use_split) -> std::pair<double, U32> {
          ScopedEnv en_g4("OMLX_M5_DISABLE_Q4_PREFILL_G4", nullptr);
          ScopedEnv sp_env("OMLX_M5_DISABLE_Q4_S10_QSA_CHUNK_SPLIT",
                           use_split ? nullptr : "1");
          Encoder e(ctx, libs, tokens,
                    std::string("m2.s3b.sw.") + std::to_string(tokens) + "." +
                        (use_split ? "sp" : "old"));
          emit_qwen4_sparse_attention_hd256(
              e, cfg, tokens, 2u, ref_of(qb), sub(ref_of(qb), hd * 2u),
              ref_of(kb), ref_of(vb), ref_of(out_b), ref_of(ptb), ref_of(selb),
              ref_of(split_max_b), ref_of(split_sum_b), ref_of(split_out_b),
              params, std::nullopt, std::nullopt, 80u, false, Ref{}, true,
              false, false, true, ref_of(up_b), ref_of(uc_b));
          auto p = e.finish();
          const std::array calls{
              MetalCommandInvocation{.plan = &p.plan,
                                     .bindings = p.bindings,
                                     .parameters = &p.parameters}};
          for (int w = 0; w < 2; ++w) static_cast<void>(ctx.execute_batch(calls));
          std::vector<double> ts;
          for (int it = 0; it < 5; ++it)
            ts.push_back(ctx.execute_batch(calls).timing.gpu_ms);
          std::sort(ts.begin(), ts.end());
          return {ts[2], p.split_count};
        };
        const auto [old_ms, old_sp] = run_one(false);
        const auto [new_ms, new_sp] = run_one(true);
        (void)old_sp;
        sweep["t" + std::to_string(tokens)] = {
            {"splits", new_sp},
            {"old_ms", old_ms},
            {"split_ms", new_ms},
            {"speedup_x", old_ms / std::max(1e-6, new_ms)}};
      }
      sp_json["sweep_aff4_s16384"] = std::move(sweep);
    }
    out_json["stage3b_split_kv"] = std::move(sp_json);
  }

  // Verify gating: OMLX_M5_DISABLE_Q4_PREFILL_G4=1, Flash-Next (h=2560, E=512),
  // and small fixture (h=128, E=16) must stay on 1-token / non-G4 path.
  {
    const U32 tokens = 16u;
    const auto params = words({qh, kvh, hd, tokens, 2048u, 4096u, page_tokens,
                               64u, q_stride, hd * 2u, kv_width, kv_width,
                               q_stride, hd * 2u});
    auto dummy = ctx.make_buffer(65536ULL);
    auto up = ctx.make_buffer(4ULL * kUnionStride * 4ULL);
    auto uc = ctx.make_buffer(256ULL);
    {
      ScopedEnv dis("OMLX_M5_DISABLE_Q4_PREFILL_G4", "1");
      Encoder e(ctx, libs, tokens, "m2.qsa.g4.gate.env");
      emit_qwen4_sparse_attention_hd256(
          e, cfg, tokens, 2u, ref_of(dummy), ref_of(dummy), ref_of(dummy),
          ref_of(dummy), ref_of(dummy), ref_of(dummy), ref_of(dummy), Ref{},
          Ref{}, Ref{}, params, std::nullopt, std::nullopt, 80u, false, Ref{},
          true, false, false, true, ref_of(up), ref_of(uc));
      const auto p = e.finish();
      require(p.attention_kernel ==
                  "qwen4_sparse_attention_prefill_nax_affine4_planar_hd256",
              "OMLX_M5_DISABLE_Q4_PREFILL_G4=1 did not fall back to 1-token: " +
                  p.attention_kernel);
    }
    {
      ScopedEnv en("OMLX_M5_DISABLE_Q4_PREFILL_G4", nullptr);
      QwenModelConfig flash_next = cfg;
      flash_next.hidden_size = 2560;
      flash_next.num_experts = 512;
      Encoder e(ctx, libs, tokens, "m2.qsa.g4.gate.flashnext");
      emit_qwen4_sparse_attention_hd256(
          e, flash_next, tokens, 2u, ref_of(dummy), ref_of(dummy),
          ref_of(dummy), ref_of(dummy), ref_of(dummy), ref_of(dummy),
          ref_of(dummy), Ref{}, Ref{}, Ref{}, params, std::nullopt,
          std::nullopt, 80u, false, Ref{}, true, false, false, true, ref_of(up),
          ref_of(uc));
      const auto p = e.finish();
      require(p.attention_kernel ==
                  "qwen4_sparse_attention_prefill_nax_affine4_planar_hd256",
              "Flash-Next (h=2560, E=512) unexpectedly routed to G=4: " +
                  p.attention_kernel);
    }
    {
      ScopedEnv en("OMLX_M5_DISABLE_Q4_PREFILL_G4", nullptr);
      QwenModelConfig small_fix = cfg;
      small_fix.hidden_size = 128;
      small_fix.num_experts = 16;
      Encoder e(ctx, libs, tokens, "m2.qsa.g4.gate.small");
      emit_qwen4_sparse_attention_hd256(
          e, small_fix, tokens, 2u, ref_of(dummy), ref_of(dummy),
          ref_of(dummy), ref_of(dummy), ref_of(dummy), ref_of(dummy),
          ref_of(dummy), Ref{}, Ref{}, Ref{}, params, std::nullopt,
          std::nullopt, 80u, false, Ref{}, true, false, false, true, ref_of(up),
          ref_of(uc));
      const auto p = e.finish();
      require(p.attention_kernel ==
                  "qwen4_sparse_attention_prefill_nax_affine4_planar_hd256",
              "Small fixture (h=128, E=16) unexpectedly routed to G=4: " +
                  p.attention_kernel);
    }
    {
      // ExactNax / RowExact strict fallback (use_nax_prefill=false / allow=false)
      ScopedEnv en("OMLX_M5_DISABLE_Q4_PREFILL_G4", nullptr);
      Encoder e(ctx, libs, tokens, "m2.qsa.g4.gate.row_exact");
      emit_qwen4_sparse_attention_hd256(
          e, cfg, tokens, 2u, ref_of(dummy), ref_of(dummy), ref_of(dummy),
          ref_of(dummy), ref_of(dummy), ref_of(dummy), ref_of(dummy), Ref{},
          Ref{}, Ref{}, params, std::nullopt, std::nullopt, 80u, false, Ref{},
          /*use_nax_prefill=*/false, false, false, /*allow_g4=*/false,
          ref_of(up), ref_of(uc));
      const auto p = e.finish();
      require(p.attention_kernel.find("_g4_nax_") == std::string::npos,
              "RowExact/ExactNax unexpectedly routed to G=4: " +
                  p.attention_kernel);
    }
  }

  return out_json;
}

// [MODEL:Qwen3.8-Flash-Next] Stage 3 WI3.2: 3-Tile GQA=12 G=4 Exact-Union NAX
// Prefill (`384t, 9,376 B SRAM`) Parity + Evicted + Gating Gate.
Json test_qwen4_sparse_attention_prefill_g4_gqa12_nax_hd256(
    const MetalContext &ctx, const std::filesystem::path &libs) {
  constexpr U32 qh = 24u, kvh = 2u, hd = 256u, page_tokens = 64u;
  constexpr U32 ratio = 4u, topk = 512u;
  constexpr U32 total_kv = 4608u;
  constexpr U32 page_count = (total_kv + page_tokens - 1u) / page_tokens;

  auto cfg = make_cfg(qh, kvh, hd);
  cfg.is_qwen4_exp = true;
  cfg.hidden_size = 2560;
  cfg.num_experts = 512;
  cfg.indexer_n_heads = 4;
  cfg.indexer_head_dim = 128;
  cfg.indexer_compress_ratio = ratio;
  cfg.indexer_budget = topk * ratio;

  const auto ref_of = [](const MetalBuffer &b) { return Ref{&b, 0u, b.size()}; };

  std::vector<std::uint16_t> k_in_u16(size_t(total_kv) * kvh * hd);
  std::vector<std::uint16_t> v_in_u16(size_t(total_kv) * kvh * hd);
  for (size_t i = 0; i < k_in_u16.size(); ++i) {
    const float kv = 0.35f * std::sin(float((i % 97u) + 1u) * 0.13f);
    const float vv = 0.35f * std::cos(float((i % 89u) + 1u) * 0.17f);
    k_in_u16[i] = float_to_bf16(kv);
    v_in_u16[i] = float_to_bf16(vv);
  }
  const auto k_in = ctx.upload(std::as_bytes(std::span(k_in_u16)));
  const auto v_in = ctx.upload(std::as_bytes(std::span(v_in_u16)));

  // Permuted physical page table plus an alternate copy with logical page 19 evicted.
  std::vector<U32> phys_pages(page_count);
  std::iota(phys_pages.begin(), phys_pages.end(), 0u);
  for (U32 i = 0; i < page_count; ++i) {
    const U32 j = (i * 29u + 7u) % page_count;
    std::swap(phys_pages[i], phys_pages[j]);
  }
  const auto pt_full = ctx.upload(std::as_bytes(std::span(phys_pages)));
  std::vector<U32> phys_evicted = phys_pages;
  phys_evicted[19] = 0xFFFFFFFFu;
  const auto pt_evicted = ctx.upload(std::as_bytes(std::span(phys_evicted)));

  // Allocate & populate BF16 and Affine4-planar KV caches using pt_full.
  const U64 bf16_pbytes = U64(page_tokens) * kvh * hd * 2ULL;
  const U64 aff4_pbytes = affine4_page_bytes(page_tokens, kvh, hd);
  auto kc_bf16 = ctx.make_buffer(U64(page_count) * bf16_pbytes);
  auto vc_bf16 = ctx.make_buffer(U64(page_count) * bf16_pbytes);
  auto kc_aff4 = ctx.make_buffer(U64(page_count) * aff4_pbytes);
  auto vc_aff4 = ctx.make_buffer(U64(page_count) * aff4_pbytes);
  {
    const auto app_p = words(
        {qh, kvh, hd, total_kv, 0u, total_kv, page_tokens, page_count,
         qh * hd * 2u, hd * 2u, kvh * hd, kvh * hd, qh * hd * 2u, hd * 2u});
    Encoder enc_app(ctx, libs, total_kv, "m2.qsa.g4_g12.append");
    auto &d_bf = enc_app.emit(
        "attention_postprocess", "omlx_m5_paged_kv_append",
        {.width = U64(total_kv) * kvh * hd}, {.width = 128u},
        {ref_of(k_in), ref_of(v_in), ref_of(kc_bf16), ref_of(vc_bf16),
         ref_of(pt_full)});
    enc_app.dynamic(d_bf, 5, app_p);
    emit_paged_kv_append_affine4_g128(
        enc_app, cfg, total_kv, ref_of(k_in), ref_of(v_in), ref_of(kc_aff4),
        ref_of(vc_aff4), ref_of(pt_full), app_p, std::nullopt, std::nullopt);
    auto prof_app = enc_app.finish();
    exec_profile(ctx, prof_app);
  }

  struct G4Case {
    const char *name;
    U32 start;
    U32 tokens;
    bool evicted;
  };
  const std::vector<G4Case> cases{
      {"dense_t20", 0u, 20u, false},
      {"mixed_straddle_2048", 2038u, 20u, false},
      {"sparse_t35_unsorted", 4096u, 35u, false},
      {"sparse_t16_evicted", 4096u, 16u, true},
  };

  Json out_json = Json::object();
  for (U32 kv_mode : {0u, 2u}) {
    const bool is_aff4 = (kv_mode == 2u);
    const std::string tag = is_aff4 ? "affine4_planar" : "bf16";
    const MetalBuffer &kc = is_aff4 ? kc_aff4 : kc_bf16;
    const MetalBuffer &vc = is_aff4 ? vc_aff4 : vc_bf16;

    Json kv_report = Json::object();
    for (const auto &cs : cases) {
      std::vector<std::uint16_t> q_u16(size_t(cs.tokens) * qh * hd);
      std::vector<std::uint16_t> g_u16(size_t(cs.tokens) * qh * hd);
      for (size_t i = 0; i < q_u16.size(); ++i) {
        q_u16[i] = float_to_bf16(0.45f * std::sin(float((i % 73u) + 3u) * 0.11f));
        g_u16[i] = float_to_bf16(0.30f * std::cos(float((i % 61u) + 5u) * 0.09f));
      }
      const auto q_buf = ctx.upload(std::as_bytes(std::span(q_u16)));
      const auto g_buf = ctx.upload(std::as_bytes(std::span(g_u16)));

      std::vector<U32> sel_vec(size_t(cs.tokens) * topk, 0u);
      for (U32 t = 0; t < cs.tokens; ++t) {
        const U32 comp = (cs.start + t + 1u) / ratio;
        if (comp > topk) {
          std::vector<U32> blks(topk);
          const U32 step = std::max<U32>(1u, comp / topk);
          for (U32 j = 0; j < topk; ++j) {
            U32 b = (j * step + (t * 7u)) % comp;
            blks[j] = b;
          }
          // Plant blocks inside evicted page 19 (tokens 1216..1279 -> blocks 304..319).
          if (cs.evicted) {
            blks[0] = 304u;
            blks[1] = 310u;
          }
          // Deduplicate cleanly then leave partially unsorted for mixed/unsorted check.
          std::sort(blks.begin(), blks.end());
          blks.erase(std::unique(blks.begin(), blks.end()), blks.end());
          U32 cand = 0u;
          while (blks.size() < topk && cand < comp) {
            if (!std::binary_search(blks.begin(), blks.end(), cand)) {
              blks.push_back(cand);
              std::sort(blks.begin(), blks.end());
            }
            ++cand;
          }
          if (std::string_view(cs.name) == "sparse_t35_unsorted") {
            std::reverse(blks.begin(), blks.begin() + 32);
          }
          std::memcpy(sel_vec.data() + size_t(t) * topk, blks.data(),
                      topk * sizeof(U32));
        }
      }
      const auto sel_buf = ctx.upload(std::as_bytes(std::span(sel_vec)));
      const MetalBuffer &pt_buf = cs.evicted ? pt_evicted : pt_full;

      auto out_ref = ctx.make_buffer(U64(cs.tokens) * qh * hd * 2ULL);
      auto out_g4 = ctx.make_buffer(U64(cs.tokens) * qh * hd * 2ULL);
      auto dummy = ctx.make_buffer(4096ULL);
      const U32 num_groups = (cs.tokens + 3u) / 4u;
      auto union_packed =
          ctx.make_buffer(U64(num_groups) * 2052ULL * sizeof(U32));
      auto union_count = ctx.make_buffer(U64(num_groups) * sizeof(U32));

      auto attn_params_ref = words(
          {qh, kvh, hd, cs.tokens, cs.start, total_kv, page_tokens, page_count,
           qh * hd, hd, kvh * hd, kvh * hd, qh * hd, hd});
      Encoder enc_ref(ctx, libs, cs.tokens, "m2.qsa.g4_g12.ref");
      (void)emit_qwen4_sparse_attention_hd256(
          enc_ref, cfg, cs.tokens, kv_mode, ref_of(q_buf), ref_of(g_buf),
          ref_of(kc), ref_of(vc), ref_of(out_ref), ref_of(pt_buf),
          ref_of(sel_buf), ref_of(dummy), ref_of(dummy), ref_of(dummy),
          std::move(attn_params_ref), std::nullopt, std::nullopt, 80u, false,
          ref_of(dummy), /*use_nax_prefill=*/true, false, false, false, {}, {},
          false, /*allow_q4_flash_prefill_g4=*/false);
      auto p_ref = enc_ref.finish();
      exec_profile(ctx, p_ref);

      auto attn_params_g4 = words(
          {qh, kvh, hd, cs.tokens, cs.start, total_kv, page_tokens, page_count,
           qh * hd, hd, kvh * hd, kvh * hd, qh * hd, hd});
      Encoder enc_g4(ctx, libs, cs.tokens, "m2.qsa.g4_g12.test");
      (void)emit_qwen4_sparse_attention_hd256(
          enc_g4, cfg, cs.tokens, kv_mode, ref_of(q_buf), ref_of(g_buf),
          ref_of(kc), ref_of(vc), ref_of(out_g4), ref_of(pt_buf),
          ref_of(sel_buf), ref_of(dummy), ref_of(dummy), ref_of(dummy),
          std::move(attn_params_g4), std::nullopt, std::nullopt, 80u, false,
          ref_of(dummy), /*use_nax_prefill=*/true, false, false, false,
          ref_of(union_packed), ref_of(union_count), false,
          /*allow_q4_flash_prefill_g4=*/true);
      auto p_g4 = enc_g4.finish();
      const std::string want_fn =
          is_aff4
              ? "qwen4_sparse_attention_prefill_g4_gqa12_nax_affine4_planar_hd256"
              : "qwen4_sparse_attention_prefill_g4_gqa12_nax_bf16_hd256";
      require(p_g4.attention_kernel == want_fn,
              "Expected " + want_fn + ", got " + p_g4.attention_kernel);
      exec_profile(ctx, p_g4);

      const auto r_u16 = read_u16(out_ref, U64(cs.tokens) * qh * hd);
      const auto g_res = read_u16(out_g4, U64(cs.tokens) * qh * hd);
      const auto ms = compare_bf16_vs_bf16(g_res, r_u16);
      const double tol = is_aff4 ? 4.0e-3 : 2.5e-3;
      require(ms.non_finite == 0 && ms.cos_sim >= 0.9999 && ms.max_abs < tol,
              tag + " " + cs.name + " parity fail: cos=" +
                  std::to_string(ms.cos_sim) + " max_abs=" +
                  std::to_string(ms.max_abs) + " nf=" +
                  std::to_string(ms.non_finite));
      kv_report[cs.name] = {{"cos", ms.cos_sim}, {"max_abs", ms.max_abs}};
    }
    out_json[tag] = std::move(kv_report);
  }

  // Gating checks: disable env + allow=false + Qwen4-35B-A3B untouched.
  {
    auto dummy = ctx.make_buffer(U64(8) * 2052ULL * sizeof(U32));
    {
      ScopedEnv dis("OMLX_M5_DISABLE_Q4_PREFILL_G4", "1");
      Encoder enc(ctx, libs, 20u, "m2.qsa.g4_g12.gate_off");
      auto ap = words({qh, kvh, hd, 20u, 0u, total_kv, page_tokens, page_count,
                       qh * hd, hd, kvh * hd, kvh * hd, qh * hd, hd});
      (void)emit_qwen4_sparse_attention_hd256(
          enc, cfg, 20u, 2u, ref_of(dummy), ref_of(dummy), ref_of(dummy),
          ref_of(dummy), ref_of(dummy), ref_of(dummy), ref_of(dummy),
          ref_of(dummy), ref_of(dummy), ref_of(dummy), std::move(ap),
          std::nullopt, std::nullopt, 80u, false, ref_of(dummy), true, false,
          false, false, ref_of(dummy), ref_of(dummy), false, true);
      auto p = enc.finish(false);
      require(p.attention_kernel ==
                  "qwen4_sparse_attention_prefill_nax_affine4_planar_hd256",
              "OMLX_M5_DISABLE_Q4_PREFILL_G4=1 did not bypass g4_gqa12: " +
                  p.attention_kernel);
    }
    {
      ScopedEnv clr("OMLX_M5_DISABLE_Q4_PREFILL_G4", nullptr);
      auto cfg35b = cfg;
      cfg35b.hidden_size = 2048;
      cfg35b.num_experts = 256;
      cfg35b.num_attention_heads = 16;
      Encoder enc(ctx, libs, 20u, "m2.qsa.g4_35b.gate");
      auto ap = words({16u, kvh, hd, 20u, 0u, total_kv, page_tokens,
                       page_count, 16u * hd, hd, kvh * hd, kvh * hd, 16u * hd,
                       hd});
      (void)emit_qwen4_sparse_attention_hd256(
          enc, cfg35b, 20u, 2u, ref_of(dummy), ref_of(dummy), ref_of(dummy),
          ref_of(dummy), ref_of(dummy), ref_of(dummy), ref_of(dummy),
          ref_of(dummy), ref_of(dummy), ref_of(dummy), std::move(ap),
          std::nullopt, std::nullopt, 80u, false, ref_of(dummy), true, false,
          false, /*allow_q4_35b_prefill_g4=*/true, ref_of(dummy),
          ref_of(dummy), false, /*allow_q4_flash_prefill_g4=*/true);
      auto p = enc.finish(false);
      require(p.attention_kernel ==
                  "qwen4_sparse_attention_prefill_g4_nax_affine4_planar_hd256",
              "Qwen4-35B G4 regressed to: " + p.attention_kernel);
    }
  }
  return out_json;
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2) {
      throw std::invalid_argument(
          "usage: m2_sage2_minference_tests METALLIB_DIR");
    }
    const std::filesystem::path libs(argv[1]);
    const auto ctx = MetalContext::create();

    Json report;
    report["device"] = ctx.capabilities().device_name;
    report["hardware_probes"] = test_hardware_probes_and_sram(ctx, libs);
    report["wp2_memory_accounting"] = test_wp2_memory_plan_accounting();

    Json trap_cases = Json::array();
    trap_cases.push_back(test_mu_k_sink_nan_trap(ctx, libs, 24u, 4u, false, 101u));
    trap_cases.push_back(test_mu_k_sink_nan_trap(ctx, libs, 24u, 4u, true, 101u));
    trap_cases.push_back(test_mu_k_sink_nan_trap(ctx, libs, 24u, 4u, true, 549u));
    trap_cases.push_back(test_mu_k_sink_nan_trap(ctx, libs, 16u, 2u, false, 101u));
    trap_cases.push_back(test_mu_k_sink_nan_trap(ctx, libs, 16u, 2u, true, 101u));
    report["mu_k_sink_nan_trap"] = trap_cases;

    Json minf_cases = Json::array();
    minf_cases.push_back(
        test_minference_needle_slash(ctx, libs, 16384u, 128u, false));
    minf_cases.push_back(
        test_minference_needle_slash(ctx, libs, 16384u, 128u, true));
    minf_cases.push_back(
        test_minference_needle_slash(ctx, libs, 16384u, 128u, true, true));
    minf_cases.push_back(
        test_minference_needle_slash(ctx, libs, 65536u, 128u, true));
    report["minference_retrieval"] = minf_cases;

    report["reusable_profile_patch"] =
        test_minference_reusable_profile_patch(ctx, libs);
    report["wide_span_cacheblend"] =
        test_minference_wide_span_cacheblend(ctx, libs);
    report["qwen4_index_scores_nax"] = test_qwen4_index_scores_nax(ctx, libs);
    report["qwen4_index_scores_bm64_nax"] =
        test_qwen4_index_scores_bm64_nax(ctx, libs);
    report["qwen4_sparse_attention_prefill_nax_hd256"] =
        test_qwen4_sparse_attention_prefill_nax_hd256(ctx, libs);
    report["qwen4_sparse_attention_prefill_g4_nax_hd256"] =
        test_qwen4_sparse_attention_prefill_g4_nax_hd256(ctx, libs);
    report["qwen4_sparse_attention_prefill_g4_gqa12_nax_hd256"] =
        test_qwen4_sparse_attention_prefill_g4_gqa12_nax_hd256(ctx, libs);

    report["passed"] = true;
    std::cout << report.dump(2) << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
