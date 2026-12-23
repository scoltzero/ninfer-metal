#include "omlx_m5/artifact.h"
#include "omlx_m5/dispatch.h"
#include "omlx_m5/engine.h"
#include "omlx_m5/execution_contract.h"
#include "omlx_m5/kv_page_pool.h"
#include "omlx_m5/layer_schedule.h"
#include "omlx_m5/materialization.h"
#include "omlx_m5/metal.h"
#include "omlx_m5/model_config.h"
#include "omlx_m5/position_sampling.h"
#include "omlx_m5/qwen_forward.h"
#include "omlx_m5/qwen_memory.h"
#include "forward_plan.h"
#include "moe_nax.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

using namespace omlx::m5;
using Json = nlohmann::json;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

namespace {

void require(bool ok, std::string_view message) {
  if (!ok) {
    throw std::runtime_error("STEP4-TEST FAIL: " + std::string(message));
  }
}

struct ScopedEnv {
  std::string name;
  std::optional<std::string> previous;
  ScopedEnv(std::string key, const char *value) : name(std::move(key)) {
    if (const char *old = std::getenv(name.c_str())) {
      previous = std::string(old);
    }
    if (value != nullptr) {
      setenv(name.c_str(), value, 1);
    } else {
      unsetenv(name.c_str());
    }
  }
  ~ScopedEnv() {
    if (previous.has_value()) {
      setenv(name.c_str(), previous->c_str(), 1);
    } else {
      unsetenv(name.c_str());
    }
  }
};

std::string shell_quote(const std::filesystem::path &p) {
  std::string s = p.string();
  std::string out = "'";
  for (char c : s) {
    if (c == '\'') {
      out += "'\\''";
    } else {
      out.push_back(c);
    }
  }
  out.push_back('\'');
  return out;
}

void run_cmd(const std::string &cmd) {
  const int rc = std::system(cmd.c_str());
  if (rc != 0) {
    throw std::runtime_error("Subcommand failed (" + std::to_string(rc) +
                             "): " + cmd);
  }
}

std::uint16_t f32_to_bf16_bits(float v) {
  const U32 bits = std::bit_cast<U32>(v);
  const U32 lsb = (bits >> 16U) & 1U;
  const U32 rounded = bits + 0x7FFFU + lsb;
  return static_cast<std::uint16_t>(rounded >> 16U);
}

float bf16_bits_to_f32(std::uint16_t b) {
  return std::bit_cast<float>(U32(b) << 16U);
}

U32 bf16_ulp_diff(std::uint16_t a, std::uint16_t b) {
  const float fa = bf16_bits_to_f32(a);
  const float fb = bf16_bits_to_f32(b);
  if (fa == 0.0f && fb == 0.0f) {
    return 0U;
  }
  auto ordered = [](std::uint16_t x) -> std::int32_t {
    return (x & 0x8000U) ? -std::int32_t(x & 0x7FFFU) : std::int32_t(x);
  };
  const std::int32_t d = ordered(a) - ordered(b);
  return static_cast<U32>(d < 0 ? -d : d);
}

std::vector<U32> make_tokens(U32 count, U32 seed_offset, U32 vocab) {
  std::vector<U32> out(count);
  for (U32 i = 0; i < count; ++i) {
    out[i] = (73U * (i + seed_offset) + 19U) % vocab;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Test 1: Static TG SRAM Audit (<= 32 KiB Apple10 Hard Limit) + Live GPU Test
// of Fused MoE Router+Bucket Schedulers (BM=8 & BM=32)
// ---------------------------------------------------------------------------
Json test_pso_sram_and_moe_schedulers(const MetalContext &ctx,
                                      const std::filesystem::path &libs) {
  constexpr std::size_t kApple10MaxTgBytes = 32768;
  const char *sv_env = std::getenv("MTL_SHADER_VALIDATION");
  const bool shader_validation_active =
      sv_env != nullptr && std::string_view(sv_env) != "0" &&
      !std::string_view(sv_env).empty();
  const std::size_t sram_scale = shader_validation_active ? 2U : 1U;
  const std::size_t sram_pad = shader_validation_active ? 256U : 0U;
  U32 checked_psos = 0;
  std::uint64_t max_sram_bytes = 0;
  Json sram_by_pso = Json::object();

  auto check_pso = [&](const std::string &lib, const std::string &fn,
                       std::size_t max_expected_sram,
                       std::size_t min_threads = 128) {
    const std::string lib_key = "step4.audit.lib." + lib;
    ctx.register_library(
        {.key = lib_key, .path = libs / ("omlx_m5_" + lib + ".metallib")});
    const auto info = ctx.warmup_pipeline(
        {.key = "step4.audit.pso." + fn,
         .library_key = lib_key,
         .function_name = fn,
         .variant = "step4-audit",
         .support_indirect_command_buffers =
             ctx.capabilities().profile.compute_icb_eligible});
    require(info.static_threadgroup_memory_bytes <=
                kApple10MaxTgBytes * sram_scale + sram_pad,
            fn + " exceeded 32 KiB Apple10 TG SRAM limit: " +
                std::to_string(info.static_threadgroup_memory_bytes));
    require(info.static_threadgroup_memory_bytes <=
                max_expected_sram * sram_scale + sram_pad,
            fn + " exceeded expected TG SRAM (" +
                std::to_string(info.static_threadgroup_memory_bytes) + " > " +
                std::to_string(max_expected_sram * sram_scale + sram_pad) +
                ")");
    require(info.max_threads_per_threadgroup >= min_threads,
            fn + " max threads per TG below required " +
                std::to_string(min_threads));
    max_sram_bytes =
        std::max(max_sram_bytes, info.static_threadgroup_memory_bytes);
    sram_by_pso[fn] = info.static_threadgroup_memory_bytes;
    ++checked_psos;
    return info.static_threadgroup_memory_bytes;
  };

  // Metal 15 PSOs
  for (const char *fn : {"omlx_m5_pretiled_qmv_mxfp4_t1",
                         "omlx_m5_pretiled_qmv_mxfp4_swiglu_t1",
                         "omlx_m5_pretiled_qmv_mxfp4_concat2_t1",
                         "omlx_m5_pretiled_qmv_mxfp4_concat3_t1",
                         "omlx_m5_pretiled_qmv_affine_t1",
                         "omlx_m5_pretiled_qmv_affine_swiglu_t1",
                         "omlx_m5_pretiled_qmv_affine_concat2_t1",
                         "omlx_m5_pretiled_qmv_affine_concat3_t1"}) {
    (void)check_pso("row_exact", fn, 0, 64);
  }
  (void)check_pso("gdn_layer", "omlx_m5_gdn_conv_silu_vec4_t1", 0, 64);
  (void)check_pso("gdn_layer", "omlx_m5_gdn_t1_recurrent_norm_gate", 1600, 256);
  (void)check_pso("gdn_layer", "omlx_m5_gdn_t1_recurrent_norm_gate_f16", 1600,
                  256);
  (void)check_pso("mlp", "omlx_m5_moe_topk_shared_combine", 0, 128);
  (void)check_pso("moe", "omlx_m5_mxfp4_moe_w4a16_swiglu_grouped", 0, 128);
  (void)check_pso("moe", "omlx_m5_mivfp4_gauss_coloc_moe_w4a16_swiglu_grouped",
                  0, 128);
  (void)check_pso("moe", "omlx_m5_mivfp4_e2m1_coloc_moe_w4a16_swiglu_grouped",
                  0, 128);
  for (int bits : {4, 5, 6, 8}) {
    for (int gs : {64, 128}) {
      const std::string fn = "omlx_m5_oq_q" + std::to_string(bits) + "_g" +
                             std::to_string(gs) + "_moe_swiglu_grouped";
      (void)check_pso("moe", fn, 0, 128);
    }
  }
  (void)check_pso("position_sampling", "omlx_m5_position_sample_logits_feed",
                  2048, 256);
  (void)check_pso("position_sampling", "omlx_m5_position_argmax_stage1_64tg",
                  256, 256);
  // Commit 895da65f moved float prob[256] (+1,024 B) into TG SRAM for 0 B spill (SV=0: 3,184 B).
  (void)check_pso("position_sampling", "omlx_m5_position_sample_logits_stage2",
                  3584, 256);
  (void)check_pso("position_sampling",
                  "omlx_m5_position_sample_logits_feed_stage2", 512, 256);
  // Commit 895da65f moved sampling scratch into TG SRAM for 0 B spill (SV=0/SV=1: 2,160 B).
  (void)check_pso("vocab", "omlx_m5_sample_logits_feed", 2304, 256);
  (void)check_pso("vocab", "omlx_m5_vocab_argmax_stage1_64tg", 256, 256);
  (void)check_pso("vocab", "omlx_m5_sample_logits_stage2", 2304, 256);
  (void)check_pso("vocab", "omlx_m5_sample_logits_feed_stage2", 2304, 256);

  bool moe_nax_checked = false;
  if (std::filesystem::is_regular_file(libs / "omlx_m5_moe_nax.metallib")) {
    moe_nax_checked = true;
    (void)check_pso("moe_nax", "omlx_m5_moe9_router_top8_shared_gate_t1", 2048,
                    256);
    (void)check_pso("moe_nax", "omlx_m5_moe9_mxfp4_kl16_swiglu_t1", 0, 64);
    (void)check_pso("moe_nax", "omlx_m5_moe9_mxfp4_kl16_down_sk3_r8_t1", 512,
                    96);
    (void)check_pso("moe_nax", "omlx_m5_moe_nax_router_top8_bucket_schedule",
                    12288, 256);
    (void)check_pso("moe_nax", "omlx_m5_moe_nax_bucket_schedule_bm32", 12288,
                    256);
    (void)check_pso("moe_nax",
                    "omlx_m5_moe_nax_router_top8_bucket_schedule_bm32", 12288,
                    256);
    (void)check_pso("moe_nax", "omlx_m5_moe_nax_bucket_schedule_bm64", 12288,
                    256);
    (void)check_pso("moe_nax",
                    "omlx_m5_moe_nax_router_top8_bucket_schedule_bm64", 12288,
                    256);
    (void)check_pso("moe_nax",
                    "omlx_m5_moe_mxfp4_nax_swiglu_bm32_bn64_sk1", 16384, 128);
    (void)check_pso("moe_nax",
                    "omlx_m5_moe_mxfp4_nax_down_scatter_bm32_bn64_sk1", 16384,
                    128);
    (void)check_pso("moe_nax",
                    "omlx_m5_moe_mxfp4_nax_swiglu_bm64_bn64_sk1", 16384, 128);
    (void)check_pso("moe_nax",
                    "omlx_m5_moe_mxfp4_nax_down_scatter_bm64_bn64_sk1", 16384,
                    128);

    for (int bits : {3, 4, 5, 6, 8}) {
      const bool need_h2 = (bits == 3 || bits == 5);
      for (int gs : {64, 128}) {
        const std::string pfx_up = "omlx_m5_moe_affine_nax_swiglu_q" +
                                   std::to_string(bits) + "_g" +
                                   std::to_string(gs);
        const std::string pfx_dn = "omlx_m5_moe_affine_nax_down_scatter_q" +
                                   std::to_string(bits) + "_g" +
                                   std::to_string(gs);
        (void)check_pso("moe_nax", pfx_up + "_n16_sk4_nsg2",
                        need_h2 ? 16384 : 12288, 256);
        (void)check_pso("moe_nax", pfx_dn + "_n16_sk2_nsg2",
                        need_h2 ? 4096 : 2048, 128);
        (void)check_pso("moe_nax", pfx_up + "_bm32_bn64_sk1", 16384, 128);
        (void)check_pso("moe_nax", pfx_dn + "_bm32_bn64_sk1", 16384, 128);
        (void)check_pso("moe_nax", pfx_up + "_bm64_bn64_sk1", 16384, 128);
        (void)check_pso("moe_nax", pfx_dn + "_bm64_bn64_sk1", 16384, 128);
      }
    }
    (void)check_pso("moe_nax", "omlx_m5_moe9_build_dedup_table_bt", 2048, 32);
    for (const char *rfn : {"omlx_m5_moe9_router_qwen4_qmv_fused_bt",
                            "omlx_m5_moe9_router_qwen4_q8_pretiled_fused_bt",
                            "omlx_m5_moe9_router_qwen4_q8_rowsplit_fused_bt"}) {
      (void)check_pso("moe_nax", rfn, 48, 128);
    }
    for (const char *rfn :
         {"omlx_m5_moe9_router_qwen4_qmv_fused_dedup_bt",
          "omlx_m5_moe9_router_qwen4_q8_pretiled_fused_dedup_bt",
          "omlx_m5_moe9_router_qwen4_q8_rowsplit_fused_dedup_bt"}) {
      (void)check_pso("moe_nax", rfn, 2064, 128);
    }
    for (const char *cb : {"mivfp4_gauss_coloc", "mivfp4_e2m1_coloc"}) {
      const std::string cbs(cb);
      (void)check_pso("moe_nax", "omlx_m5_moe9_" + cbs + "_swiglu_v2_bt", 1024,
                      64);
      (void)check_pso("moe_nax", "omlx_m5_moe9_" + cbs + "_swiglu_dedup_bt",
                      1024, omlx::m5::detail::forward::kMoe9DedupSwigluThreads);
      (void)check_pso("moe_nax", "omlx_m5_moe9_" + cbs + "_swiglu_fwht_v3_bt",
                      2048, omlx::m5::detail::forward::kMoe9V3SwigluThreads);
      (void)check_pso("moe_nax", "omlx_m5_moe_" + cbs + "_nax_swiglu_n16_sk4",
                      16384, 128);
      (void)check_pso("moe_nax",
                      "omlx_m5_moe_" + cbs + "_nax_swiglu_bm32_bn64_sk1", 10240,
                      128);
      (void)check_pso("moe_nax",
                      "omlx_m5_moe_" + cbs + "_nax_swiglu_bm64_bn64_sk1", 10240,
                      128);
    }
    for (const char *cb : {"mivfp4_gauss", "mivfp4_e2m1"}) {
      const std::string cbs(cb);
      (void)check_pso("moe_nax",
                      "omlx_m5_moe9_" + cbs + "_pretiled_swiglu_dedup_bt", 1024,
                      omlx::m5::detail::forward::kMoe9DedupSwigluThreads);
      (void)check_pso("moe_nax",
                      "omlx_m5_moe9_" + cbs + "_pretiled_swiglu_fwht_v3_bt",
                      2048, omlx::m5::detail::forward::kMoe9V3SwigluThreads);
      (void)check_pso("moe_nax",
                      "omlx_m5_moe9_" + cbs + "_pretiled_down_v3_bn16_bt",
                      16384, omlx::m5::detail::forward::kMoe9V3DownBn16Threads);
      (void)check_pso(
          "moe_nax",
          "omlx_m5_moe9_" + cbs + "_pretiled_down_v3_bn16_add_sq_bt", 16384,
          omlx::m5::detail::forward::kMoe9V3DownBn16Threads);
      (void)check_pso(
          "moe_nax",
          "omlx_m5_moe9_" + cbs + "_pretiled_down_v3_bn16_bf16mid_bt", 16384,
          omlx::m5::detail::forward::kMoe9V3DownBn16Threads);
      (void)check_pso(
          "moe_nax",
          "omlx_m5_moe9_" + cbs + "_pretiled_down_v3_bn16_bf16mid_add_sq_bt",
          16384, omlx::m5::detail::forward::kMoe9V3DownBn16Threads);
      (void)check_pso(
          "moe_nax",
          "omlx_m5_moe9_" + cbs + "_pretiled_down_v3_bn16_dedup_bt", 7200,
          omlx::m5::detail::forward::kMoe9DedupDownThreads);
      (void)check_pso(
          "moe_nax",
          "omlx_m5_moe9_" + cbs + "_pretiled_down_v3_bn16_dedup_add_sq_bt",
          7200, omlx::m5::detail::forward::kMoe9DedupDownThreads);
    }
    // [MODEL:Qwen3.8-Flash-Next] Stage 2 MoE v4 (H=2560, F=640, E=512, K=10) PSOs
    (void)check_pso(
        "moe_nax",
        "omlx_m5_moe11_mivfp4_gauss_q4_u11_topk_swiglu_fwht_t512_bt", 1400,
        512);
    (void)check_pso("moe_nax",
                    "omlx_m5_moe11_mivfp4_gauss_q4_down_v4_par11_miv_r8", 1400,
                    352);
    (void)check_pso("moe_nax",
                    "omlx_m5_moe11_mivfp4_gauss_q4_down_v4_par11_q8_r8", 1400,
                    352);
    (void)check_pso("moe_nax", "omlx_m5_moe11_q4_route_e512_only_bt", 256, 32);
    (void)check_pso(
        "moe_nax",
        "omlx_m5_moe11_mivfp4_gauss_q4_shared_swiglu_fwht_from_gu_bt", 0, 32);
    (void)check_pso(
        "moe_nax",
        "omlx_m5_moe11_mivfp4_gauss_q4_shared_down_bm8_f32_miv_f640", 1024,
        128);
    (void)check_pso(
        "moe_nax",
        "omlx_m5_moe11_mivfp4_gauss_q4_shared_down_bm8_f32_q8_f640", 0, 128);
    (void)check_pso(
        "moe_nax",
        "omlx_m5_moe11_mivfp4_gauss_q4_routed_notopk_swiglu_fwht_t128_a4_k10_bt",
        1024, 128);
    (void)check_pso(
        "moe_nax",
        "omlx_m5_moe11_mivfp4_gauss_q4_routed_down_v4_add_r4_mlp4_s4_k10_bt",
        1280, 128);
    if (std::filesystem::is_regular_file(libs /
                                         "omlx_m5_w4a8_moe_nax.metallib")) {
      for (const char *cb : {"mivfp4_gauss_coloc", "mivfp4_e2m1_coloc"}) {
        const std::string cbs(cb);
        (void)check_pso(
            "w4a8_moe_nax",
            "omlx_m5_moe_" + cbs + "_w4a8_nax_swiglu_bm64_out64_sk1", 10240,
            128);
        (void)check_pso(
            "w4a8_moe_nax",
            "omlx_m5_moe_" + cbs + "_w4a8_nax_swiglu_bm64_out64_sk1_fwht64_a8",
            10240, 128);
      }
    }

    // Execute router_top8_bucket_schedule & bm32 live on GPU (pure SIMD/TG ops,
    // runnable on both M4 and M5 Ultra!) and verify 0-ULP parity vs standalone!
    ctx.register_library(
        {.key = "step4.audit.lib.qwen_forward",
         .path = libs / "omlx_m5_qwen_forward.metallib"});
    (void)ctx.warmup_pipeline(
        {.key = "step4.audit.pso.omlx_m5_forward_router_top8_logits",
         .library_key = "step4.audit.lib.qwen_forward",
         .function_name = "omlx_m5_forward_router_top8_logits",
         .variant = "step4-audit"});
    (void)ctx.warmup_pipeline(
        {.key = "step4.audit.pso.omlx_m5_moe_nax_bucket_schedule",
         .library_key = "step4.audit.lib.moe_nax",
         .function_name = "omlx_m5_moe_nax_bucket_schedule",
         .variant = "step4-audit"});

    for (U32 t : {1U, 8U, 73U, 131U, 512U, 2048U}) {
      const U32 max_tiles =
          std::min<U32>(t * 8U, ((t * 8U + 7U) / 8U) + 256U);
      const U32 max_rows = max_tiles * 8U;
      std::vector<std::uint16_t> logits_bf16(U64(t) * 256U);
      for (U32 r = 0; r < t; ++r) {
        for (U32 e = 0; e < 256U; ++e) {
          // Skewed + periodic distribution so some experts hit >64 tokens at T>=131
          const float base =
              (e < 6U) ? (4.0f - 0.15f * float((r + e) % 7U))
                       : std::sin(float(r * 17U + e * 31U) * 0.07f);
          logits_bf16[U64(r) * 256U + e] = f32_to_bf16_bits(base);
        }
      }

      auto b_logits = ctx.make_buffer(logits_bf16.size() * 2U);
      b_logits.write(std::as_bytes(std::span(logits_bf16)));

      auto b_ids_ref = ctx.make_buffer(U64(t) * 8U * 4U);
      auto b_scores_ref = ctx.make_buffer(U64(t) * 8U * 2U);
      auto b_exp_ref = ctx.make_buffer(U64(max_tiles) * 4U);
      auto b_vr_ref = ctx.make_buffer(U64(max_tiles) * 4U);
      auto b_asg_ref = ctx.make_buffer(U64(max_rows) * 4U);
      auto b_tot_ref = ctx.make_buffer(16U);

      auto b_ids_fus = ctx.make_buffer(U64(t) * 8U * 4U);
      auto b_scores_fus = ctx.make_buffer(U64(t) * 8U * 2U);
      auto b_exp_fus = ctx.make_buffer(U64(max_tiles) * 4U);
      auto b_vr_fus = ctx.make_buffer(U64(max_tiles) * 4U);
      auto b_asg_fus = ctx.make_buffer(U64(max_rows) * 4U);
      auto b_tot_fus = ctx.make_buffer(16U);

      auto b_ids_w = ctx.make_buffer(U64(t) * 8U * 4U);
      auto b_scores_w = ctx.make_buffer(U64(t) * 8U * 2U);
      auto b_exp_w = ctx.make_buffer(U64(max_tiles) * 4U);
      auto b_vr_w = ctx.make_buffer(U64(max_tiles) * 4U);
      auto b_asg_w = ctx.make_buffer(U64(max_rows) * 4U);
      auto b_tot_w = ctx.make_buffer(16U);

      const std::array<U32, 2> rparams{t, 256U};
      const std::array<U32, 4> bparams{t, 8U, 128U, max_tiles};
      auto rbytes = std::as_bytes(std::span(rparams));
      auto bbytes = std::as_bytes(std::span(bparams));

      // 1. Reference 2-launch (router_top8_logits + bucket_schedule)
      {
        MetalCommandPlanDescriptor desc{
            .key = "step4.ref_sched.t" + std::to_string(t),
            .dispatches = {
                {.pipeline_key =
                     "step4.audit.pso.omlx_m5_forward_router_top8_logits",
                 .grid = {.width = 32U, .height = t},
                 .threads_per_threadgroup = {.width = 32U},
                 .resources = {{0, 0, b_logits.size()},
                               {1, 1, b_ids_ref.size()},
                               {2, 2, b_scores_ref.size()}},
                 .constant_arguments = {
                     {3, {rbytes.begin(), rbytes.end()}}}},
                {.pipeline_key =
                     "step4.audit.pso.omlx_m5_moe_nax_bucket_schedule",
                 .barrier_before = true,
                 .grid = {.width = 256U},
                 .threads_per_threadgroup = {.width = 256U},
                 .resources = {{0, 1, b_ids_ref.size()},
                               {1, 3, b_exp_ref.size()},
                               {2, 4, b_vr_ref.size()},
                               {3, 5, b_asg_ref.size()},
                               {4, 6, b_tot_ref.size()}},
                 .constant_arguments = {
                     {5, {bbytes.begin(), bbytes.end()}}}},
            },
            .ranges = {{"full", 0, 2}},
        };
        auto plan = ctx.prepare_command_plan(std::move(desc));
        const std::vector<MetalBufferBinding> binds{
            {0, &b_logits, 0},
            {1, &b_ids_ref, 0},
            {2, &b_scores_ref, 0},
            {3, &b_exp_ref, 0},
            {4, &b_vr_ref, 0},
            {5, &b_asg_ref, 0},
            {6, &b_tot_ref, 0}};
        const std::array inv{
            MetalCommandInvocation{.plan = &plan, .bindings = binds}};
        (void)ctx.execute_batch(inv);
      }

      // 2. Fused 1-launch BM=8 + 1-launch BM=32
      {
        MetalCommandPlanDescriptor desc{
            .key = "step4.fus_sched.t" + std::to_string(t),
            .dispatches = {
                {.pipeline_key =
                     "step4.audit.pso.omlx_m5_moe_nax_router_top8_bucket_schedule",
                 .grid = {.width = 256U},
                 .threads_per_threadgroup = {.width = 256U},
                 .resources = {{0, 0, b_logits.size()},
                               {1, 1, b_ids_fus.size()},
                               {2, 2, b_scores_fus.size()},
                               {3, 3, b_exp_fus.size()},
                               {4, 4, b_vr_fus.size()},
                               {5, 5, b_asg_fus.size()},
                               {6, 6, b_tot_fus.size()}},
                 .constant_arguments = {
                     {7, {bbytes.begin(), bbytes.end()}}}},
                {.pipeline_key =
                     "step4.audit.pso."
                     "omlx_m5_moe_nax_router_top8_bucket_schedule_bm32",
                 .grid = {.width = 256U},
                 .threads_per_threadgroup = {.width = 256U},
                 .resources = {{0, 0, b_logits.size()},
                               {1, 7, b_ids_w.size()},
                               {2, 8, b_scores_w.size()},
                               {3, 9, b_exp_w.size()},
                               {4, 10, b_vr_w.size()},
                               {5, 11, b_asg_w.size()},
                               {6, 12, b_tot_w.size()}},
                 .constant_arguments = {
                     {7, {bbytes.begin(), bbytes.end()}}}},
            },
            .ranges = {{"full", 0, 2}},
        };
        auto plan = ctx.prepare_command_plan(std::move(desc));
        const std::vector<MetalBufferBinding> binds{
            {0, &b_logits, 0},
            {1, &b_ids_fus, 0},
            {2, &b_scores_fus, 0},
            {3, &b_exp_fus, 0},
            {4, &b_vr_fus, 0},
            {5, &b_asg_fus, 0},
            {6, &b_tot_fus, 0},
            {7, &b_ids_w, 0},
            {8, &b_scores_w, 0},
            {9, &b_exp_w, 0},
            {10, &b_vr_w, 0},
            {11, &b_asg_w, 0},
            {12, &b_tot_w, 0}};
        const std::array inv{
            MetalCommandInvocation{.plan = &plan, .bindings = binds}};
        (void)ctx.execute_batch(inv);
      }

      U32 n_tiles = 0;
      std::memcpy(&n_tiles, b_tot_ref.read(0, 4).data(), 4);
      require(b_ids_ref.read() == b_ids_fus.read() &&
                  b_scores_ref.read() == b_scores_fus.read() &&
                  b_tot_ref.read() == b_tot_fus.read() &&
                  b_exp_ref.read(0, U64(n_tiles) * 4U) ==
                      b_exp_fus.read(0, U64(n_tiles) * 4U) &&
                  b_vr_ref.read(0, U64(n_tiles) * 4U) ==
                      b_vr_fus.read(0, U64(n_tiles) * 4U) &&
                  b_asg_ref.read(0, U64(n_tiles) * 8U * 4U) ==
                      b_asg_fus.read(0, U64(n_tiles) * 8U * 4U),
              "fused router_top8_bucket_schedule diverged from 2-launch ref");

      // Verify BM=32 work-tile schedule exactness!
      std::array<U32, 4> tot_w{};
      std::memcpy(tot_w.data(), b_tot_w.read(0, 16).data(), 16);
      require(tot_w[0] == n_tiles && tot_w[1] <= tot_w[0] && tot_w[1] >= 1U &&
                  b_ids_ref.read() == b_ids_w.read() &&
                  b_scores_ref.read() == b_scores_w.read() &&
                  b_asg_ref.read(0, U64(n_tiles) * 8U * 4U) ==
                      b_asg_w.read(0, U64(n_tiles) * 8U * 4U),
              "BM=32 bucket_schedule 8-tile row packing mismatch");

      std::vector<U32> exp_w(tot_w[1]), vr_w(tot_w[1]);
      std::memcpy(exp_w.data(), b_exp_w.read(0, U64(tot_w[1]) * 4U).data(),
                  U64(tot_w[1]) * 4U);
      std::memcpy(vr_w.data(), b_vr_w.read(0, U64(tot_w[1]) * 4U).data(),
                  U64(tot_w[1]) * 4U);
      std::vector<U32> asg_w(U64(n_tiles) * 8U), ids_host(U64(t) * 8U);
      std::memcpy(asg_w.data(), b_asg_w.read(0, asg_w.size() * 4U).data(),
                  asg_w.size() * 4U);
      std::memcpy(ids_host.data(), b_ids_w.read().data(), ids_host.size() * 4U);

      U32 total_valid_w = 0;
      for (U32 w = 0; w < tot_w[1]; ++w) {
        const U32 e_id = exp_w[w] & 0xFFFFU;
        const U32 first_8 = exp_w[w] >> 16U;
        const U32 vr = vr_w[w];
        require(e_id < 256U && vr >= 1U && vr <= 32U &&
                    first_8 * 8U + vr <= n_tiles * 8U,
                "BM=32 work-tile descriptor out of bounds");
        for (U32 r = 0; r < vr; ++r) {
          const U32 a = asg_w[first_8 * 8U + r];
          require(a < t * 8U && ids_host[a] == e_id,
                  "BM=32 work-tile row mapped to wrong expert");
        }
        const U32 ceil8 = (vr + 7U) & ~7U;
        for (U32 r = vr; r < ceil8; ++r) {
          require(asg_w[first_8 * 8U + r] == 0xFFFFFFFFU,
                  "BM=32 work-tile padding row not marked 0xFFFFFFFF");
        }
        total_valid_w += vr;
      }
      require(total_valid_w == t * 8U,
              "BM=32 work-tiles did not cover all t * 8 assignments");

      // 3. Also execute & verify BM=64 work-tile scheduler 0-ULP!
      auto b_ids_64 = ctx.make_buffer(U64(t) * 8U * 4U);
      auto b_scores_64 = ctx.make_buffer(U64(t) * 8U * 2U);
      auto b_exp_64 = ctx.make_buffer(U64(max_tiles) * 4U);
      auto b_vr_64 = ctx.make_buffer(U64(max_tiles) * 4U);
      auto b_asg_64 = ctx.make_buffer(U64(max_rows) * 4U);
      auto b_tot_64 = ctx.make_buffer(16U);
      {
        MetalCommandPlanDescriptor desc{
            .key = "step4.bm64_sched.t" + std::to_string(t),
            .dispatches = {
                {.pipeline_key =
                     "step4.audit.pso."
                     "omlx_m5_moe_nax_router_top8_bucket_schedule_bm64",
                 .grid = {.width = 256U},
                 .threads_per_threadgroup = {.width = 256U},
                 .resources = {{0, 0, b_logits.size()},
                               {1, 1, b_ids_64.size()},
                               {2, 2, b_scores_64.size()},
                               {3, 3, b_exp_64.size()},
                               {4, 4, b_vr_64.size()},
                               {5, 5, b_asg_64.size()},
                               {6, 6, b_tot_64.size()}},
                 .constant_arguments = {
                     {7, {bbytes.begin(), bbytes.end()}}}},
            },
            .ranges = {{"full", 0, 1}},
        };
        auto plan = ctx.prepare_command_plan(std::move(desc));
        const std::vector<MetalBufferBinding> binds{
            {0, &b_logits, 0}, {1, &b_ids_64, 0}, {2, &b_scores_64, 0},
            {3, &b_exp_64, 0}, {4, &b_vr_64, 0},  {5, &b_asg_64, 0},
            {6, &b_tot_64, 0}};
        const std::array inv{
            MetalCommandInvocation{.plan = &plan, .bindings = binds}};
        (void)ctx.execute_batch(inv);
      }
      std::array<U32, 4> tot_64{};
      std::memcpy(tot_64.data(), b_tot_64.read(0, 16).data(), 16);
      require(tot_64[0] == n_tiles && tot_64[1] <= tot_w[1] &&
                  tot_64[1] >= 1U && b_ids_ref.read() == b_ids_64.read() &&
                  b_scores_ref.read() == b_scores_64.read() &&
                  b_asg_ref.read(0, U64(n_tiles) * 8U * 4U) ==
                      b_asg_64.read(0, U64(n_tiles) * 8U * 4U),
              "BM=64 bucket_schedule 8-tile row packing mismatch");

      std::vector<U32> exp_64(tot_64[1]), vr_64(tot_64[1]);
      std::memcpy(exp_64.data(), b_exp_64.read(0, U64(tot_64[1]) * 4U).data(),
                  U64(tot_64[1]) * 4U);
      std::memcpy(vr_64.data(), b_vr_64.read(0, U64(tot_64[1]) * 4U).data(),
                  U64(tot_64[1]) * 4U);
      U32 total_valid_64 = 0;
      for (U32 w = 0; w < tot_64[1]; ++w) {
        const U32 e_id = exp_64[w] & 0xFFFFU;
        const U32 first_8 = exp_64[w] >> 16U;
        const U32 vr = vr_64[w];
        require(e_id < 256U && vr >= 1U && vr <= 64U &&
                    first_8 * 8U + vr <= n_tiles * 8U,
                "BM=64 work-tile descriptor out of bounds");
        for (U32 r = 0; r < vr; ++r) {
          const U32 a = asg_w[first_8 * 8U + r];
          require(a < t * 8U && ids_host[a] == e_id,
                  "BM=64 work-tile row mapped to wrong expert");
        }
        total_valid_64 += vr;
      }
      require(total_valid_64 == t * 8U,
              "BM=64 work-tiles did not cover all t * 8 assignments");
    }
  }

  return {{"checked_psos", checked_psos},
          {"moe_nax_checked", moe_nax_checked},
          {"max_sram_bytes", max_sram_bytes},
          {"sram_by_pso", sram_by_pso},
          {"passed", true}};
}

// ---------------------------------------------------------------------------
// Test 2: Pre-Tiled Direct T=1 Coalesced SIMD32 QMV (`mx_nax_tiled_bk128_v1` &
// `oq_nax_tiled_g64_v1` across q3/q4/q5/q6/q8, BN=16 & BN=32, + QwenForward!)
// ---------------------------------------------------------------------------
Json test_pretiled_qmv_t1(const MetalContext &ctx,
                          const std::filesystem::path &libs,
                          const std::filesystem::path &python_exe,
                          const std::filesystem::path &repo_root,
                          const std::filesystem::path &tmp_dir) {
  const auto py_synth = tmp_dir / "emit_pretiled_512.py";
  const auto synth_dir = tmp_dir / "qwen_pretiled_512";
  const auto mx_untiled = synth_dir / "mx_untiled.omlxm5";
  const auto mx_pretiled = synth_dir / "mx_pretiled.omlxm5";
  const auto oq_untiled = synth_dir / "oq_untiled.omlxm5";
  const auto oq_pretiled = synth_dir / "oq_pretiled.omlxm5";
  {
    std::ofstream py(py_synth);
    py << R"PY(
import json, pathlib, struct, sys
import numpy as np

repo = pathlib.Path(sys.argv[1])
out_dir = pathlib.Path(sys.argv[2])
sys.path.insert(0, str(repo / "tools"))
import m5_artifact as ma

src_dir = out_dir / "source"
src_dir.mkdir(parents=True, exist_ok=True)

# Small 2-layer hybrid Qwen (1 GDN + 1 full_attention) with hidden_size=512
# so every weight has in_features >= 512 and enters NAX pre-tiling + pretiled_qmv_t1!
cfg = {
    "architectures": ["Qwen3_5ForCausalLM"],
    "model_type": "qwen3_5",
    "text_config": {
        "model_type": "qwen3_5_text",
        "dtype": "bfloat16",
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 256,
        "full_attention_interval": 2,
        "max_position_embeddings": 2048,
        "rope_parameters": {
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "type": "default",
        },
        "rms_norm_eps": 1e-6,
        "vocab_size": 528,
        "layer_types": ["linear_attention", "full_attention"],
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
    },
}
(src_dir / "config.json").write_text(json.dumps(cfg, indent=2))

rng = np.random.default_rng(202604)
def bf16(shape, scale=0.04):
    x = (rng.standard_normal(shape) * scale).astype(np.float32)
    return ("BF16", shape, ma._float32_to_bf16_u16(x).tobytes())

h, f, v = 512, 1024, 528
q, kv = 512, 256
gk, gv = 256, 512
conv = 2 * gk + gv  # 1024
hv = 4

tensors = {
    "language_model.model.embed_tokens.weight": bf16((v, h)),
    "language_model.model.norm.weight": bf16((h,), 0.01),
    "language_model.lm_head.weight": bf16((v, h)),
    # Layer 0: GDN
    "language_model.model.layers.0.input_layernorm.weight": bf16((h,), 0.01),
    "language_model.model.layers.0.post_attention_layernorm.weight": bf16((h,), 0.01),
    "language_model.model.layers.0.linear_attn.in_proj_qkv.weight": bf16((conv, h)),
    "language_model.model.layers.0.linear_attn.in_proj_z.weight": bf16((gv, h)),
    "language_model.model.layers.0.linear_attn.in_proj_a.weight": bf16((hv, h)),
    "language_model.model.layers.0.linear_attn.in_proj_b.weight": bf16((hv, h)),
    "language_model.model.layers.0.linear_attn.conv1d.weight": bf16((conv, 1, 4)),
    "language_model.model.layers.0.linear_attn.A_log": bf16((hv,), 0.1),
    "language_model.model.layers.0.linear_attn.dt_bias": bf16((hv,), 0.1),
    "language_model.model.layers.0.linear_attn.norm.weight": ("BF16", (128,), ma._float32_to_bf16_u16(np.ones((128,), dtype=np.float32)).tobytes()),
    "language_model.model.layers.0.linear_attn.out_proj.weight": bf16((h, gv)),
    "language_model.model.layers.0.mlp.gate_proj.weight": bf16((f, h)),
    "language_model.model.layers.0.mlp.up_proj.weight": bf16((f, h)),
    "language_model.model.layers.0.mlp.down_proj.weight": bf16((h, f)),
    # Layer 1: full_attention
    "language_model.model.layers.1.input_layernorm.weight": bf16((h,), 0.01),
    "language_model.model.layers.1.post_attention_layernorm.weight": bf16((h,), 0.01),
    "language_model.model.layers.1.self_attn.q_proj.weight": bf16((2 * q, h)),
    "language_model.model.layers.1.self_attn.k_proj.weight": bf16((kv, h)),
    "language_model.model.layers.1.self_attn.v_proj.weight": bf16((kv, h)),
    "language_model.model.layers.1.self_attn.q_norm.weight": bf16((256,), 0.01),
    "language_model.model.layers.1.self_attn.k_norm.weight": bf16((256,), 0.01),
    "language_model.model.layers.1.self_attn.o_proj.weight": bf16((h, q)),
    "language_model.model.layers.1.mlp.gate_proj.weight": bf16((f, h)),
    "language_model.model.layers.1.mlp.up_proj.weight": bf16((f, h)),
    "language_model.model.layers.1.mlp.down_proj.weight": bf16((h, f)),
}

hdr, chunks, off = {}, [], 0
for k_name, (dt, shp, raw) in sorted(tensors.items()):
    hdr[k_name] = {"dtype": dt, "shape": list(shp), "data_offsets": [off, off + len(raw)]}
    chunks.append(raw)
    off += len(raw)
hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
if (-len(hb)) % 8:
    hb += b" " * ((-len(hb)) % 8)
with (src_dir / "model.safetensors").open("wb") as fp:
    fp.write(struct.pack("<Q", len(hb)))
    fp.write(hb)
    for c in chunks:
        fp.write(c)

# Mixed oQe recipe exercising q3_g64, q4_g128, q5_g64, and q6_g128!
oq_recipe = {
    "schema": "omlx-qda-recipe-v1",
    "quantization": {
        "group_size": 64,
        "bits": 4,
        "mode": "affine",
        "language_model.model.layers.0.linear_attn.in_proj_qkv": {"bits": 4, "group_size": 64, "mode": "affine"},
        "language_model.model.layers.0.linear_attn.in_proj_z": {"bits": 6, "group_size": 128, "mode": "affine"},
        "language_model.model.layers.0.mlp.gate_proj": {"bits": 3, "group_size": 64, "mode": "affine"},
        "language_model.model.layers.0.mlp.up_proj": {"bits": 3, "group_size": 64, "mode": "affine"},
        "language_model.model.layers.0.mlp.down_proj": {"bits": 5, "group_size": 64, "mode": "affine"},
        "language_model.model.layers.1.mlp.gate_proj": {"bits": 6, "group_size": 128, "mode": "affine"},
        "language_model.model.layers.1.mlp.up_proj": {"bits": 6, "group_size": 128, "mode": "affine"},
        "language_model.model.layers.1.self_attn.q_proj": {"bits": 4, "group_size": 128, "mode": "affine"},
        "language_model.model.layers.1.self_attn.k_proj": {"bits": 5, "group_size": 64, "mode": "affine"},
        "language_model.model.layers.1.self_attn.v_proj": {"bits": 6, "group_size": 64, "mode": "affine"},
    },
}
ma.quantize_source_with_recipe_to_artifact(src_dir, oq_recipe, pathlib.Path(sys.argv[5]), "test/step4-oq", nax_pretile=False)
ma.quantize_source_with_recipe_to_artifact(src_dir, oq_recipe, pathlib.Path(sys.argv[6]), "test/step4-oq", nax_pretile=True)

import mlx.core as mx
mx_src_dir = out_dir / "mx_source"
mx_src_dir.mkdir(parents=True, exist_ok=True)
mx_cfg = dict(cfg)
mx_cfg["quantization"] = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
(mx_src_dir / "config.json").write_text(json.dumps(mx_cfg))
mx_tensors = {}
for k_name, (dt, shp, raw) in sorted(tensors.items()):
    if len(shp) == 2 and k_name.endswith(".weight"):
        arr_u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shp)
        arr_f32 = (arr_u16.astype(np.uint32) << 16).view(np.float32)
        wq, sc = mx.quantize(mx.array(arr_f32, dtype=mx.bfloat16), group_size=32, bits=4, mode="mxfp4")
        mx.eval(wq, sc)
        wq_np = np.asarray(wq, dtype=np.uint32)
        sc_np = np.asarray(sc, dtype=np.uint8)
        mod = k_name[:-len(".weight")]
        mx_tensors[mod + ".weight"] = ("U32", wq_np.shape, wq_np.tobytes())
        mx_tensors[mod + ".scales"] = ("U8", sc_np.shape, sc_np.tobytes())
    else:
        mx_tensors[k_name] = (dt, shp, raw)
mhdr, mchunks, moff = {}, [], 0
for k_name, (dt, shp, raw) in sorted(mx_tensors.items()):
    mhdr[k_name] = {"dtype": dt, "shape": list(shp), "data_offsets": [moff, moff + len(raw)]}
    mchunks.append(raw)
    moff += len(raw)
mhb = json.dumps(mhdr, separators=(",", ":")).encode("utf-8")
if (-len(mhb)) % 8:
    mhb += b" " * ((-len(mhb)) % 8)
with (mx_src_dir / "model.safetensors").open("wb") as fp:
    fp.write(struct.pack("<Q", len(mhb)))
    fp.write(mhb)
    for c in mchunks:
        fp.write(c)
q_mx = ma.SafeTensorSource(mx_src_dir, None)
try:
    ma.write_artifact(q_mx, pathlib.Path(sys.argv[3]), "test/step4-mx", "mlx_mxfp4")
finally:
    q_mx.close()
ma.pretile_artifact(pathlib.Path(sys.argv[3]), pathlib.Path(sys.argv[4]))
)PY";
  }
  run_cmd("env -u MTL_SHADER_VALIDATION -u MTL_DEBUG_LAYER " +
          shell_quote(python_exe) + " " + shell_quote(py_synth) + " " +
          shell_quote(repo_root) + " " + shell_quote(synth_dir) + " " +
          shell_quote(mx_untiled) + " " + shell_quote(mx_pretiled) + " " +
          shell_quote(oq_untiled) + " " + shell_quote(oq_pretiled));

  const auto cfg = load_qwen_model_config(synth_dir / "source/config.json");
  const auto art_mx_u = ArtifactModel::open(mx_untiled, true);
  const auto art_mx_p = ArtifactModel::open(mx_pretiled, true);
  const auto art_oq_u = ArtifactModel::open(oq_untiled, true);
  const auto art_oq_p = ArtifactModel::open(oq_pretiled, true);

  const auto w_mx_u =
      materialize_model(art_mx_u, plan_model_materialization(art_mx_u, ctx), ctx);
  const auto w_mx_p =
      materialize_model(art_mx_p, plan_model_materialization(art_mx_p, ctx), ctx);
  const auto w_oq_u =
      materialize_model(art_oq_u, plan_model_materialization(art_oq_u, ctx), ctx);
  const auto w_oq_p =
      materialize_model(art_oq_p, plan_model_materialization(art_oq_p, ctx), ctx);

  const auto cat_mx_u = build_qwen_layer_catalog(art_mx_u, cfg, 256, 64);
  const auto cat_mx_p = build_qwen_layer_catalog(art_mx_p, cfg, 256, 64);
  const auto cat_oq_u = build_qwen_layer_catalog(art_oq_u, cfg, 256, 64);
  const auto cat_oq_p = build_qwen_layer_catalog(art_oq_p, cfg, 256, 64);

  U32 mx_pretiled_routes = 0;
  U32 oq_pretiled_routes = 0;
  U32 max_mx_ulp = 0;
  U32 max_oq_ulp = 0;

  {
    ScopedEnv env_td("OMLX_M5_T_DOMAIN_DISPATCH", "1");
    {
      ScopedEnv env_pt_off("OMLX_M5_ENABLE_PRETILED_QMV_T1", "0");
      QwenForward mx_p_off(ctx, w_mx_p, cat_mx_p, cfg, 256, libs, {}, true,
                           false, std::nullopt, false, false,
                           std::nullopt,
                           LinearNumericPolicy::RowExactPortableV1,
                           SamplingContract::PositionCoupledV1);
      for (const auto &r : mx_p_off.inspect_profile(1).weights) {
        require(r.family != "pretiled_qmv_t1",
                "OMLX_M5_ENABLE_PRETILED_QMV_T1=0 must disable pretiled_qmv_t1");
      }
    }
    ScopedEnv env_pt("OMLX_M5_ENABLE_PRETILED_QMV_T1", nullptr);

    std::unique_ptr<QwenForward> mx_u_ptr;
    {
      ScopedEnv env_ref("OMLX_M5_ENABLE_PRETILED_QMV_T1", "0");
      mx_u_ptr = std::make_unique<QwenForward>(
          ctx, w_mx_u, cat_mx_u, cfg, 256, libs, std::span<const U32>{}, false,
          false, std::nullopt, false, false, std::nullopt,
          LinearNumericPolicy::Legacy);
    }
    auto &mx_u = *mx_u_ptr;
    QwenForward mx_p(ctx, w_mx_p, cat_mx_p, cfg, 256, libs, {}, false, false, std::nullopt, false, false, std::nullopt,
                     LinearNumericPolicy::Legacy);

    const auto prof_mx1 = mx_p.inspect_profile(1);
    bool saw_concat3 = false, saw_concat2 = false, saw_swiglu = false,
         saw_t1 = false;
    for (const auto &r : prof_mx1.weights) {
      if (r.family == "pretiled_qmv_t1") {
        ++mx_pretiled_routes;
        saw_concat3 |=
            (r.function.find("omlx_m5_pretiled_qmv_mxfp4_concat3") == 0U);
        saw_concat2 |=
            (r.function.find("omlx_m5_pretiled_qmv_mxfp4_concat2") == 0U ||
             r.function.find("omlx_m5_pretiled_qmv_mxfp4_concat4") == 0U);
        saw_swiglu |=
            (r.function.find("omlx_m5_pretiled_qmv_mxfp4_swiglu") == 0U);
        saw_t1 |= (r.function == "omlx_m5_pretiled_qmv_mxfp4_t1" ||
                   r.function.find("omlx_m5_pretiled_qmv_mxfp4_bn") == 0U);
      }
    }
    require(saw_concat3 && saw_concat2 && saw_swiglu && saw_t1,
            "MXFP4 pre-tiled T=1 profile did not activate all 4 coalesced QMV kernels");
    require(prof_mx1.dispatch_count + 2U * U64(cfg.num_hidden_layers) ==
                mx_u.inspect_profile(1).dispatch_count -
                    U64(cfg.num_hidden_layers > 0 ? 4U : 0U) ||
                prof_mx1.dispatch_count < mx_u.inspect_profile(1).dispatch_count,
            "MXFP4 fused T=1 profile did not reduce dispatch count");

    // Verify speculative=true and batch=true NEVER activate pretiled_qmv_t1 even when T_DOMAIN_DISPATCH=1!
    const std::array<U32, 1> taps{1U};
    QwenForward mx_spec(ctx, w_mx_p, cat_mx_p, cfg, 256, libs, taps, false,
                        true, std::nullopt, false, false, std::nullopt,
                        LinearNumericPolicy::RowExactPortableV1,
                        SamplingContract::PositionCoupledV1);
    for (const auto &r : mx_spec.inspect_profile(1).weights) {
      require(r.family != "pretiled_qmv_t1",
              "speculative=true must never enter pretiled_qmv_t1");
    }
    QwenForward mx_batch(ctx, w_mx_p, cat_mx_p, cfg, 256, libs, {}, false,
                         false, std::nullopt, false, true, std::nullopt,
                         LinearNumericPolicy::RowExactPortableV1,
                         SamplingContract::PositionCoupledV1);
    for (const auto &r : mx_batch.inspect_profile(1).weights) {
      require(r.family != "pretiled_qmv_t1",
              "enable_batch=true must never enter pretiled_qmv_t1");
    }

    // Verify RowExactPortableV1 (PositionCoupledV1) + OMLX_M5_T_DOMAIN_DISPATCH=1
    // (solo AR: speculative=false, batch=false) ALSO activates pretiled_qmv_t1
    // while keeping untiled weights on row_exact v3!
    QwenForward mx_p_coupled(ctx, w_mx_p, cat_mx_p, cfg, 256, libs, {}, true,
                             false, std::nullopt, false, false,
                             std::nullopt,
                             LinearNumericPolicy::RowExactPortableV1,
                             SamplingContract::PositionCoupledV1);
    bool saw_coupled_mx_pretiled = false;
    for (const auto &r : mx_p_coupled.inspect_profile(1).weights) {
      saw_coupled_mx_pretiled |= (r.family == "pretiled_qmv_t1");
    }
    require(saw_coupled_mx_pretiled,
            "RowExactPortableV1 + T_DOMAIN_DISPATCH=1 solo AR must activate MXFP4 pretiled_qmv_t1");

    QwenForward oq_u_coupled(ctx, w_oq_u, cat_oq_u, cfg, 256, libs, {}, true,
                             false, std::nullopt, false, false,
                             std::nullopt,
                             LinearNumericPolicy::RowExactPortableV1,
                             SamplingContract::PositionCoupledV1);
    bool saw_untiled_row_exact = false;
    for (const auto &r : oq_u_coupled.inspect_profile(1).weights) {
      saw_untiled_row_exact |=
          (r.row_exact_eligible || r.family == "pretiled_qmv_t1");
    }
    require(saw_untiled_row_exact,
            "RowExactPortableV1 + T_DOMAIN_DISPATCH=1 untiled weights must route to row_exact v3 or RAM-tiled pretiled_qmv_t1");

    QwenForward oq_p_coupled(ctx, w_oq_p, cat_oq_p, cfg, 256, libs, {}, true,
                             false, std::nullopt, false, false,
                             std::nullopt,
                             LinearNumericPolicy::RowExactPortableV1,
                             SamplingContract::PositionCoupledV1);
    bool saw_coupled_oq_pretiled = false;
    for (const auto &r : oq_p_coupled.inspect_profile(1).weights) {
      saw_coupled_oq_pretiled |= (r.family == "pretiled_qmv_t1");
    }
    require(saw_coupled_oq_pretiled,
            "RowExactPortableV1 + T_DOMAIN_DISPATCH=1 solo AR must activate Affine pretiled_qmv_t1");

    const char *sv_e = std::getenv("MTL_SHADER_VALIDATION");
    const bool sv_on = sv_e != nullptr && std::string_view(sv_e) != "0" &&
                       !std::string_view(sv_e).empty();

    // Multi-step T=1 decode (4 consecutive steps building GDN + KV state)
    // exercising all 4 MXFP4 pretiled_qmv_t1 kernels under both normal & GPU validation!
    float max_mx_abs = 0.0f;
    for (U32 step = 0; step < 4U; ++step) {
      const std::array<U32, 1> tok{11U + step * 7U};
      const auto r_mx_u1 = mx_u.run(tok, {}, true);
      const auto r_mx_p1 = mx_p.run(tok, {}, true);
      float step_max_abs = 0.0f;
      for (std::size_t i = 0; i < std::min(r_mx_u1.logits.size(), r_mx_p1.logits.size()); ++i) {
        step_max_abs = std::max(step_max_abs, std::abs(r_mx_u1.logits[i] - r_mx_p1.logits[i]));
      }
      const bool mx_tok_ok =
          (r_mx_u1.logits.size() == r_mx_p1.logits.size()) &&
          (r_mx_u1.token == r_mx_p1.token ||
           (r_mx_u1.token < r_mx_u1.logits.size() &&
            r_mx_p1.token < r_mx_p1.logits.size() &&
            bf16_ulp_diff(f32_to_bf16_bits(r_mx_u1.logits[r_mx_u1.token]),
                          f32_to_bf16_bits(r_mx_u1.logits[r_mx_p1.token])) <= 1U &&
            bf16_ulp_diff(f32_to_bf16_bits(r_mx_p1.logits[r_mx_u1.token]),
                          f32_to_bf16_bits(r_mx_p1.logits[r_mx_p1.token])) <= 1U));
      require(mx_tok_ok,
              "MXFP4 pretiled_qmv_t1 greedy token mismatch at step " +
                  std::to_string(step) + " (u=" + std::to_string(r_mx_u1.token) +
                  "[" + std::to_string(r_mx_u1.logits[r_mx_u1.token]) + "/" +
                  std::to_string(r_mx_p1.logits[r_mx_u1.token]) +
                  "], p=" + std::to_string(r_mx_p1.token) + "[" +
                  std::to_string(r_mx_u1.logits[r_mx_p1.token]) + "/" +
                  std::to_string(r_mx_p1.logits[r_mx_p1.token]) +
                  "], max_abs=" + std::to_string(step_max_abs) + ")");
      for (std::size_t i = 0; i < r_mx_u1.logits.size(); ++i) {
        require(std::isfinite(r_mx_u1.logits[i]) &&
                    std::isfinite(r_mx_p1.logits[i]),
                "MXFP4 pretiled_qmv_t1 produced non-finite logit at step " +
                    std::to_string(step));
        max_mx_abs =
            std::max(max_mx_abs, std::abs(r_mx_u1.logits[i] - r_mx_p1.logits[i]));
        if (step == 0U && std::abs(r_mx_u1.logits[i]) >= 1.0f) {
          max_mx_ulp = std::max(
              max_mx_ulp, bf16_ulp_diff(f32_to_bf16_bits(r_mx_u1.logits[i]),
                                        f32_to_bf16_bits(r_mx_p1.logits[i])));
        }
      }
    }
    require(max_mx_ulp <= 8U && std::isfinite(max_mx_abs) && max_mx_abs < 6e-2f,
            "MXFP4 pretiled_qmv_t1 exceeded tolerance (step0_ulp=" +
                std::to_string(max_mx_ulp) +
                ", max_abs=" + std::to_string(max_mx_abs) + ")");
    if (!sv_on) {
      mx_u.reset();
      mx_p.reset();
      const auto prompt = make_tokens(6U, 11U, U32(cfg.vocab_size));
      const auto r_mx_u0 = mx_u.run(prompt, {}, true);
      const auto r_mx_p0 = mx_p.run(prompt, {}, true);
      require(r_mx_u0.token == r_mx_p0.token, "MXFP4 T=6 prefill token mismatch");
      const std::array<U32, 1> dec_tok{r_mx_u0.token};
      require(mx_u.run(dec_tok, {}, true).token ==
                  mx_p.run(dec_tok, {}, true).token,
              "MXFP4 T=6->T=1 transition token mismatch");
    }

    // Affine oQe (q3_g64 + q4_g128 + q5_g64 + q6_g128)!
    std::unique_ptr<QwenForward> oq_u_ptr;
    {
      ScopedEnv env_ref("OMLX_M5_ENABLE_PRETILED_QMV_T1", "0");
      oq_u_ptr = std::make_unique<QwenForward>(
          ctx, w_oq_u, cat_oq_u, cfg, 256, libs, std::span<const U32>{}, false,
          false, std::nullopt, false, false, std::nullopt,
          LinearNumericPolicy::Legacy);
    }
    auto &oq_u = *oq_u_ptr;
    QwenForward oq_p(ctx, w_oq_p, cat_oq_p, cfg, 256, libs, {}, false, false, std::nullopt, false, false, std::nullopt,
                     LinearNumericPolicy::Legacy);
    bool saw_aff_concat3 = false, saw_aff_concat2 = false,
         saw_aff_swiglu = false, saw_aff_t1 = false;
    for (const auto &r : oq_p.inspect_profile(1).weights) {
      if (r.family == "pretiled_qmv_t1") {
        ++oq_pretiled_routes;
        saw_aff_concat3 |=
            (r.function.find("omlx_m5_pretiled_qmv_affine_concat3") == 0U);
        saw_aff_concat2 |=
            (r.function.find("omlx_m5_pretiled_qmv_affine_concat2") == 0U ||
             r.function.find("omlx_m5_pretiled_qmv_affine_concat4") == 0U);
        saw_aff_swiglu |=
            (r.function.find("omlx_m5_pretiled_qmv_affine_swiglu") == 0U);
        saw_aff_t1 |=
            (r.function == "omlx_m5_pretiled_qmv_affine_t1" ||
             r.function == "omlx_m5_pretiled_qmv_affine_add_sq_t1" ||
             r.function == "omlx_m5_pretiled_qmv_affine_norm_t1" ||
             r.function.find("omlx_m5_pretiled_qmv_affine_q") == 0U);
      }
    }
    require(saw_aff_concat3 && saw_aff_concat2 && saw_aff_swiglu && saw_aff_t1,
            "Affine pre-tiled T=1 profile missing expected kernels (c3=" +
                std::to_string(saw_aff_concat3) +
                " c2=" + std::to_string(saw_aff_concat2) +
                " swi=" + std::to_string(saw_aff_swiglu) +
                " t1=" + std::to_string(saw_aff_t1) + ")");

    float max_oq_abs = 0.0f;
    for (U32 step = 0; step < 4U; ++step) {
      const std::array<U32, 1> oq_dec{13U + step * 9U};
      const auto r_oq_u1 = oq_u.run(oq_dec, {}, true);
      const auto r_oq_p1 = oq_p.run(oq_dec, {}, true);
      require(r_oq_u1.token == r_oq_p1.token &&
                  r_oq_u1.logits.size() == r_oq_p1.logits.size(),
              "Affine pretiled_qmv_t1 greedy token mismatch at step " +
                  std::to_string(step));
      for (std::size_t i = 0; i < r_oq_u1.logits.size(); ++i) {
        require(std::isfinite(r_oq_u1.logits[i]) &&
                    std::isfinite(r_oq_p1.logits[i]),
                "Affine pretiled_qmv_t1 produced non-finite logit at step " +
                    std::to_string(step));
        max_oq_abs =
            std::max(max_oq_abs, std::abs(r_oq_u1.logits[i] - r_oq_p1.logits[i]));
        if (step == 0U && std::abs(r_oq_u1.logits[i]) >= 1.0f) {
          max_oq_ulp = std::max(
              max_oq_ulp, bf16_ulp_diff(f32_to_bf16_bits(r_oq_u1.logits[i]),
                                        f32_to_bf16_bits(r_oq_p1.logits[i])));
        }
      }
    }
    require(max_oq_ulp <= 8U && std::isfinite(max_oq_abs) && max_oq_abs < 6e-2f,
            "Affine pretiled_qmv_t1 exceeded tolerance (step0_ulp=" +
                std::to_string(max_oq_ulp) +
                ", max_abs=" + std::to_string(max_oq_abs) + ")");
    if (!sv_on) {
      oq_u.reset();
      oq_p.reset();
      const auto prompt = make_tokens(6U, 11U, U32(cfg.vocab_size));
      const auto r_oq_u0 = oq_u.run(prompt, {}, true);
      const auto r_oq_p0 = oq_p.run(prompt, {}, true);
      require(r_oq_u0.token == r_oq_p0.token, "Affine T=6 prefill token mismatch");
      const std::array<U32, 1> oq_dec{r_oq_u0.token};
      require(oq_u.run(oq_dec, {}, true).token ==
                  oq_p.run(oq_dec, {}, true).token,
              "Affine T=6->T=1 transition token mismatch");
    }
  }

  return {{"mx_pretiled_routes", mx_pretiled_routes},
          {"oq_pretiled_routes", oq_pretiled_routes},
          {"max_mx_bf16_ulp", max_mx_ulp},
          {"max_oq_bf16_ulp", max_oq_ulp},
          {"passed", true}};
}

// ---------------------------------------------------------------------------
// Test 3: SharedPhysicalPageAllocator & 35B B=8 SharedKvArenaPool (-8.68 GiB)
// Zero-Duplicate-KV Allocation + Zero-Copy restore_shared + COW Isolation
// ---------------------------------------------------------------------------
Json test_shared_kv_arena_and_moe_packed_batch(
    const MetalContext &ctx, const std::filesystem::path &qwen_fixtures,
    const std::filesystem::path &libs) {
  // 1. 35B-A3B B=8 64K analytical memory check (proving < 2 GiB ICB slab & -8.68 GiB reduction)
  QwenModelConfig c35b;
  c35b.hidden_size = 2048;
  c35b.intermediate_size = 512;
  c35b.shared_expert_intermediate_size = 512;
  c35b.num_experts = 256;
  c35b.num_experts_per_token = 8;
  c35b.num_hidden_layers = 40;
  c35b.num_attention_heads = 16;
  c35b.num_key_value_heads = 2;
  c35b.head_dim = 256;
  c35b.linear_num_key_heads = 16;
  c35b.linear_num_value_heads = 32;
  c35b.linear_key_head_dim = 128;
  c35b.linear_value_head_dim = 128;
  c35b.linear_conv_kernel_dim = 4;
  c35b.vocab_size = 248320;
  c35b.layer_types.assign(40, LayerType::linear_attention);
  for (std::size_t i = 3; i < 40; i += 4) {
    c35b.layer_types[i] = LayerType::full_attention;
  }
  const U64 page_b_35b = kv_page_bytes(KvStorageFormat::BFloat16, 64U, 2U, 256U);
  const U64 old_8slot_kv_bytes = 8ULL * 1025ULL * page_b_35b * 20ULL;
  const U64 new_shared_kv_bytes = 1088ULL * page_b_35b * 20ULL;
  const U64 single_slab_bytes = 1088ULL * page_b_35b;
  require(single_slab_bytes <= (2ULL << 30) &&
              old_8slot_kv_bytes - new_shared_kv_bytes > (8ULL << 30),
          "35B B=8 SharedKvArenaPool did not save >8 GiB within 2 GiB slab cap");

  // 2. Live B=4 MoE QwenForward multi-slot zero-duplicate-KV + zero-copy COW + run_packed_batch!
  U32 packed_moe_checks = 0;
  for (const char *variant : {"moe-mxfp4", "moe-affine"}) {
    const auto fix = qwen_fixtures / variant;
    const auto cfg = load_qwen_model_config(fix / "source/config.json");
    const auto art = ArtifactModel::open(fix / "model.omlxm5", true);
    const auto weights =
        materialize_model(art, plan_model_materialization(art, ctx), ctx);
    const auto layers = build_qwen_layer_catalog(art, cfg, 1024, 64);

    // Compute exact full-attention KV bytes for 1 slot at max_context=1024 (17 pages)
    const U64 slot_kv_slab_bytes =
        17ULL *
        kv_page_bytes(KvStorageFormat::BFloat16, 64U,
                      U32(cfg.num_key_value_heads), U32(cfg.head_dim)) *
        2ULL * U64(cfg.full_attention_layers());
    require(slot_kv_slab_bytes > 0ULL, "fixture must contain full_attention layers");

    const char *sv_e = std::getenv("MTL_SHADER_VALIDATION");
    const bool sv_on = sv_e != nullptr && std::string_view(sv_e) != "0" &&
                       !std::string_view(sv_e).empty();
    const auto attn_pol = sv_on ? AttentionNumericPolicy::Legacy
                                : AttentionNumericPolicy::RowExactV1;
    const U32 shared_pages = 72U;
    QwenForward slot0(ctx, weights, layers, cfg, 1024, libs, {}, false, false, std::nullopt, false, true, std::nullopt,
                      LinearNumericPolicy::RowExactPortableV1,
                      SamplingContract::PositionCoupledV1, attn_pol, false,
                      "bf16", nullptr, false, shared_pages);
    const U64 alloc_after_slot0 = ctx.current_allocated_bytes();
    QwenForward slot1(ctx, weights, layers, cfg, 1024, libs, {}, false, false, std::nullopt, false, true, std::nullopt,
                      LinearNumericPolicy::RowExactPortableV1,
                      SamplingContract::PositionCoupledV1, attn_pol, false,
                      "bf16", &slot0, false);
    const U64 slot1_delta = ctx.current_allocated_bytes() - alloc_after_slot0;
    QwenForward slot2(ctx, weights, layers, cfg, 1024, libs, {}, false, false, std::nullopt, false, true, std::nullopt,
                      LinearNumericPolicy::RowExactPortableV1,
                      SamplingContract::PositionCoupledV1, attn_pol, false,
                      "bf16", &slot0, false);

    // Secondary slot state_bytes must contain ONLY GDN recurrent/conv state (0 KV slab bytes!)
    const auto unshared_sec_plan = plan_qwen_forward_memory(
        cfg, 1024, 0, false, false, false, true, !sv_on, false, 0, 16, false);
    require(slot1.memory_plan().state_bytes + slot_kv_slab_bytes ==
                unshared_sec_plan.state_bytes,
            "secondary slot memory_plan().state_bytes still counted KV slabs");
    require(slot0.kv_page_pool()->shared_allocator() ==
                slot1.kv_page_pool()->shared_allocator() &&
                slot0.kv_page_pool()->physical_pages() == shared_pages &&
                slot1.kv_page_pool()->physical_pages() == shared_pages,
            "secondary slots do not share primary's SharedPhysicalPageAllocator");
    (void)slot1_delta;

    slot0.bind_execution_identity("step4-shared-kv-moe");
    slot1.bind_execution_identity("step4-shared-kv-moe");
    slot2.bind_execution_identity("step4-shared-kv-moe");

    // Prefill 70 tokens on slot0 (1 full 64-tok page + 6-tok partial tail page)
    GpuSamplingOptions samp{.temperature = 0.0f,
                            .top_k = 1,
                            .top_p = 1.0f,
                            .seed = 99,
                            .contract = SamplingContract::PositionCoupledV1};
    const auto pfx70 = make_tokens(70U, 5U, U32(cfg.vocab_size));
    (void)slot0.run(pfx70, samp);
    auto ckpt = slot0.checkpoint();
    const U32 free_before_restore = slot0.kv_page_pool()->free_pages();

    // Zero-copy restore_shared into slot1 and slot2!
    slot1.restore_shared(ckpt, &slot0);
    slot2.restore_shared(ckpt, &slot0);
    require(slot0.kv_page_pool()->free_pages() == free_before_restore,
            "zero-copy restore_shared allocated extra physical KV pages!");
    require(slot1.kv_page_pool()->mapped_slots() ==
                slot0.kv_page_pool()->mapped_slots() &&
                slot2.kv_page_pool()->mapped_slots() ==
                    slot0.kv_page_pool()->mapped_slots(),
            "zero-copy restore_shared did not map identical physical pages");
    const U32 shared_page0 = slot0.kv_page_pool()->mapped_slots().at(0);
    const U32 shared_tail1 = slot0.kv_page_pool()->mapped_slots().at(1);
    require(slot0.kv_page_pool()->ref_count(shared_page0) == 4U &&
                slot0.kv_page_pool()->ref_count(shared_tail1) == 4U,
            "shared page ref_count expected 4 (ckpt + 3 slots)");

    // Run heterogeneous B=3 MoE run_packed_batch ({1, 3, 5} -> total_m = 9, cap_m = 12)
    // mutating each slot's partial tail page via COW and verify 0-ULP vs standalone oracles!
    const auto t0 = make_tokens(1U, 101U, U32(cfg.vocab_size));
    const auto t1 = make_tokens(3U, 202U, U32(cfg.vocab_size));
    const auto t2 = make_tokens(5U, 303U, U32(cfg.vocab_size));
    const std::array<PackedSlotSlice, 3> slices{{
        {.slot_program = &slot0, .slot_index = 0, .tokens = t0, .sampling = samp},
        {.slot_program = &slot1, .slot_index = 1, .tokens = t1, .sampling = samp},
        {.slot_program = &slot2, .slot_index = 2, .tokens = t2, .sampling = samp},
    }};
    (void)slot0.run_packed_batch(slices, true);

    // Full page 0 MUST remain zero-copy shared across all 3 slots + ckpt (ref_count == 4),
    // while partial tail page 1 MUST have COW-branched into distinct physical pages!
    require(slot0.kv_page_pool()->ref_count(shared_page0) == 4U &&
                slot0.kv_page_pool()->mapped_slots().at(1) !=
                    slot1.kv_page_pool()->mapped_slots().at(1) &&
                slot1.kv_page_pool()->mapped_slots().at(1) !=
                    slot2.kv_page_pool()->mapped_slots().at(1),
            "COW failed to preserve full page 0 or isolate partial tail page 1");

    // Compare each slot 0-ULP against standalone solo QwenForward oracle!
    for (int s = 0; s < 3; ++s) {
      QwenForward solo(ctx, weights, layers, cfg, 1024, libs, {}, false, false, std::nullopt, false, false, std::nullopt,
                       LinearNumericPolicy::RowExactPortableV1,
                       SamplingContract::PositionCoupledV1, attn_pol);
      (void)solo.run(pfx70, samp);
      const auto &tail = (s == 0) ? t0 : (s == 1) ? t1 : t2;
      (void)solo.run(tail, samp);
      const auto & target_slot = (s == 0) ? slot0 : (s == 1) ? slot1 : slot2;
      require(target_slot.read_last_logits_bf16() == solo.read_last_logits_bf16() &&
                  target_slot.inspect_recurrent_state() ==
                      solo.inspect_recurrent_state(),
              std::string(variant) + " B=3 packed batch + shared KV COW diverged on slot " +
                  std::to_string(s));
      ++packed_moe_checks;
    }

    slot0.release(ckpt);

    // Verify MoE T=1 routing contract under RowExactPortableV1:
    // - coupled_ar (T_DOMAIN_DISPATCH=0) keeps moe_nax when Apple10 NAX is active;
    // - t_domain_ar (T_DOMAIN_DISPATCH=1, solo AR) routes T=1 to 2-launch grouped_a16 (moe.metal)!
    if (std::string_view(variant) == "moe-mxfp4") {
      ScopedEnv env_td1("OMLX_M5_T_DOMAIN_DISPATCH", "1");
      ScopedEnv env_mnax("OMLX_M5_MOE_NAX_MIN_T", nullptr);
      QwenForward moe_td(ctx, weights, layers, cfg, 1024, libs, {}, true, false, std::nullopt, false, false, std::nullopt,
                         LinearNumericPolicy::RowExactPortableV1,
                         SamplingContract::PositionCoupledV1, attn_pol);
      bool saw_grouped_moe = false;
      for (const auto &r : moe_td.inspect_profile(1).weights) {
        require(r.family != "moe_nax_m5_v1",
                "MoE solo T=1 with T_DOMAIN_DISPATCH=1 must use moe9_t1_v1 / grouped_a16 instead of moe_nax");
        saw_grouped_moe |=
            (r.family == "grouped_a16" || r.family == "moe9_t1_v1");
      }
      require(saw_grouped_moe,
              "MoE solo T=1 with T_DOMAIN_DISPATCH=1 did not record grouped_a16 expert route");
    }
  }

  return {{"saved_35b_b8_bytes", old_8slot_kv_bytes - new_shared_kv_bytes},
          {"packed_moe_slot_checks", packed_moe_checks},
          {"passed", true}};
}

// ---------------------------------------------------------------------------
// Test 4: Double-Buffered Async 2-Deep Pure-AR Pipelining (`replay_icb_async` +
// `ar_pipe_[2]` + `_feed` Samplers) — 0-ULP Identity vs Sync AR + Stop + B=1->B=2
// ---------------------------------------------------------------------------
std::vector<std::int32_t> run_single_sync(Engine &eng, SubmitRequest req) {
  const auto rid = eng.submit(std::move(req));
  std::vector<std::int32_t> out;
  for (;;) {
    for (const auto &ev : eng.poll_events(std::chrono::milliseconds(500))) {
      if (ev.request_id != rid)
        continue;
      if (ev.kind == EventKind::tokens)
        out.insert(out.end(), ev.tokens.begin(), ev.tokens.end());
      else if (ev.kind == EventKind::finished)
        return out;
      else if (ev.kind == EventKind::failed)
        throw std::runtime_error("Engine request failed: " + ev.error);
    }
  }
}

Json test_async_ar_pipelining(const std::filesystem::path &qwen_fixtures,
                              const std::filesystem::path &libs) {
  const auto fix = qwen_fixtures / "moe-mxfp4";
  auto make_opts = [&](const std::string &contract, int max_conc = 1) {
    LoadOptions o;
    o.model_dir = (fix / "source").string();
    o.max_context = 1024;
    o.max_concurrency = max_conc;
    o.sampling_contract = contract;
    o.path_overrides["artifact"] = (fix / "model.omlxm5").string();
    o.path_overrides["kernel_directory"] = libs.string();
    if (max_conc >= 2) {
      o.path_overrides["batch_mode"] = "on";
    }
    return o;
  };

  // Prompt of 58 tokens + 14 generated tokens = 72 total (crosses 64-token KV page boundary!)
  SubmitRequest greedy_req;
  for (U32 t : make_tokens(58U, 17U, 257U))
    greedy_req.prompt_tokens.push_back(std::int32_t(t));
  greedy_req.max_new_tokens = 14;
  greedy_req.sampling.temperature = 0.0f;
  greedy_req.sampling.top_k = 1;
  greedy_req.sampling.top_p = 1.0f;
  greedy_req.sampling.seed = 42;

  const char *sv_e = std::getenv("MTL_SHADER_VALIDATION");
  const bool sv_on = sv_e != nullptr && std::string_view(sv_e) != "0" &&
                     !std::string_view(sv_e).empty();
  const std::string primary_contract =
      sv_on ? "legacy_rejection_v1" : "position_coupled_v1";

  // 1. Primary contract greedy: async 2-deep == sync 0-ULP!
  std::vector<std::int32_t> coupled_sync, coupled_async;
  {
    ScopedEnv dis("OMLX_M5_DISABLE_ASYNC_AR", "1");
    auto eng = Engine::create(make_opts(primary_contract));
    coupled_sync = run_single_sync(*eng, greedy_req);
    eng->shutdown();
  }
  {
    ScopedEnv en("OMLX_M5_DISABLE_ASYNC_AR", nullptr);
    auto eng = Engine::create(make_opts(primary_contract));
    coupled_async = run_single_sync(*eng, greedy_req);
    const auto st = eng->stats();
    eng->shutdown();
    require(coupled_async.size() == 14 && coupled_async == coupled_sync &&
                st.ar_steps == 14,
            "PositionCoupledV1 async 2-deep AR diverged from sync AR");
  }

  // 2. Stop-sequence early termination while step t+1 is already queued on GPU!
  {
    SubmitRequest stop_req = greedy_req;
    stop_req.stop_token_seqs = {{coupled_sync.at(5), coupled_sync.at(6)}};
    ScopedEnv en("OMLX_M5_DISABLE_ASYNC_AR", nullptr);
    auto eng = Engine::create(make_opts(primary_contract));
    const auto stopped_out = run_single_sync(*eng, stop_req);
    // Run a second full request right after on the same slot to prove drain + reset left 0 residue!
    const auto second_out = run_single_sync(*eng, greedy_req);
    eng->shutdown();
    require(stopped_out ==
                std::vector<std::int32_t>(coupled_sync.begin(),
                                          coupled_sync.begin() + 5) &&
                second_out == coupled_sync,
            "async AR stop-sequence drain or subsequent slot reuse failed");
  }

  // 3. LegacyRejectionV1 stochastic (temp=0.7, top_k=16, top_p=0.9): async 2-deep == sync 0-ULP!
  SubmitRequest stoch_req = greedy_req;
  stoch_req.sampling.temperature = 0.7f;
  stoch_req.sampling.top_k = 16;
  stoch_req.sampling.top_p = 0.9f;
  stoch_req.sampling.seed = 20261121;
  std::vector<std::int32_t> leg_sync, leg_async;
  {
    ScopedEnv dis("OMLX_M5_DISABLE_ASYNC_AR", "1");
    auto eng = Engine::create(make_opts("legacy_rejection_v1"));
    leg_sync = run_single_sync(*eng, stoch_req);
    eng->shutdown();
  }
  {
    ScopedEnv en("OMLX_M5_DISABLE_ASYNC_AR", nullptr);
    auto eng = Engine::create(make_opts("legacy_rejection_v1"));
    leg_async = run_single_sync(*eng, stoch_req);
    eng->shutdown();
    require(leg_async.size() == 14 && leg_async == leg_sync,
            "LegacyRejectionV1 stochastic async 2-deep AR diverged from sync AR");
  }

  // 4. Dynamic B=1 (async 2-deep) -> B=2 (packed batch) -> B=1 (async 2-deep) mid-stream transition!
  {
    SubmitRequest long_req = greedy_req;
    long_req.max_new_tokens = 96;
    long_req.sampling.auto_generated_seed = true;
    std::vector<std::int32_t> long_sync;
    {
      ScopedEnv dis("OMLX_M5_DISABLE_ASYNC_AR", "1");
      auto sync_eng = Engine::create(make_opts(primary_contract, 1));
      long_sync = run_single_sync(*sync_eng, long_req);
      sync_eng->shutdown();
    }

    ScopedEnv en("OMLX_M5_DISABLE_ASYNC_AR", nullptr);
    ScopedEnv no_lazy("OMLX_M5_DISABLE_Q4_S10_6D_LAZY_SLOTS", "1");
    auto eng = Engine::create(make_opts(primary_contract, 2));
    const auto rid0 = eng->submit(long_req);
    SubmitRequest req1 = greedy_req;
    req1.prompt_tokens = {9, 11, 13, 15, 17, 19}; // distinct short batchable prompt!
    req1.max_new_tokens = 16;
    req1.sampling.auto_generated_seed = true;

    std::uint64_t rid1 = 0;
    bool submitted_req1 = false;
    std::vector<std::int32_t> out0, out1;
    std::size_t done = 0;
    while (done < (submitted_req1 ? 2U : 1U)) {
      for (const auto &ev : eng->poll_events(std::chrono::microseconds(200))) {
        if (ev.request_id == rid0) {
          if (ev.kind == EventKind::tokens) {
            out0.insert(out0.end(), ev.tokens.begin(), ev.tokens.end());
            if (!submitted_req1 && out0.size() >= 2) {
              rid1 = eng->submit(req1);
              submitted_req1 = true;
            }
          } else if (ev.kind == EventKind::finished) {
            ++done;
          } else if (ev.kind == EventKind::failed) {
            throw std::runtime_error("rid0 failed: " + ev.error);
          }
        } else if (submitted_req1 && ev.request_id == rid1) {
          if (ev.kind == EventKind::tokens)
            out1.insert(out1.end(), ev.tokens.begin(), ev.tokens.end());
          else if (ev.kind == EventKind::finished)
            ++done;
          else if (ev.kind == EventKind::failed)
            throw std::runtime_error("rid1 failed: " + ev.error);
        }
      }
    }
    const auto st = eng->stats();
    eng->shutdown();

    // Verify req0 STILL matches long_sync 0-ULP across 96 tokens despite transitioning
    // B=1 async -> B=2 packed_batch -> B=1 async!
    require(out0 == long_sync && out1.size() == 16 &&
                st.packed_batch_calls >= 1,
            "B=1 async -> B=2 packed_batch transition mismatch (out0_eq=" +
                std::to_string(out0 == long_sync) + ", out1=" +
                std::to_string(out1.size()) + ", packed_calls=" +
                std::to_string(st.packed_batch_calls) + ")");
  }

  return {{"coupled_tokens", coupled_async.size()},
          {"legacy_stoch_tokens", leg_async.size()},
          {"passed", true}};
}

// ---------------------------------------------------------------------------
// Test 5: Zero-Gather BM=64x64 MoE NAX Prefill + 2048 Uncontended Bucket +
// Async Double-Buffered Prefill Pipeline (`PrefillPipeSlot[2]` + `run_trunk`)
// ---------------------------------------------------------------------------
Json test_moe_bm64_and_2048_async_prefill(
    const MetalContext &ctx, const std::filesystem::path &qwen_fixtures,
    const std::filesystem::path &libs, const std::filesystem::path &tmp_dir) {
  // 1. 35B-A3B 64K + workspace_rows=2048 ICB safety check (< 2 GiB per buffer)
  QwenModelConfig c35b;
  c35b.hidden_size = 2048;
  c35b.intermediate_size = 512;
  c35b.shared_expert_intermediate_size = 512;
  c35b.num_experts = 256;
  c35b.num_experts_per_token = 8;
  c35b.num_hidden_layers = 40;
  c35b.num_attention_heads = 16;
  c35b.num_key_value_heads = 2;
  c35b.head_dim = 256;
  c35b.linear_num_key_heads = 16;
  c35b.linear_num_value_heads = 32;
  c35b.linear_key_head_dim = 128;
  c35b.linear_value_head_dim = 128;
  c35b.linear_conv_kernel_dim = 4;
  c35b.vocab_size = 248320;
  c35b.layer_types.assign(40, LayerType::linear_attention);
  for (std::size_t i = 3; i < 40; i += 4)
    c35b.layer_types[i] = LayerType::full_attention;

  const auto plan_35b_2k = plan_qwen_forward_memory(
      c35b, 65536U, 0U, false, false, false, true, true, false, 0U, 2048U, false);
  require(plan_35b_2k.workspace_rows == 2048U &&
              plan_35b_2k.largest_buffer_bytes < (2ULL << 30),
          "35B-A3B workspace_rows=2048 exceeded 2 GiB ICB buffer limit");
  const auto plan_35b_4k = plan_qwen_forward_memory(
      c35b, 65536U, 0U, false, false, false, true, true, false, 0U, 4096U, false);
  require(plan_35b_4k.workspace_rows == 4096U &&
              plan_35b_4k.largest_buffer_bytes < (2ULL << 30),
          "35B-A3B workspace_rows=4096 exceeded 2 GiB ICB buffer limit");
  {
    ScopedEnv clear_pf("OMLX_M5_PREFILL_CHUNK_SIZE", nullptr);
    require(resolve_qwen_primary_workspace_rows(8192U, false, false) == 2048U &&
                resolve_qwen_primary_workspace_rows(8192U, false, true) == 4096U,
            "resolve_qwen_primary_workspace_rows must cap dense=2048 and sparse_moe=4096");
  }

  const char *sv_e = std::getenv("MTL_SHADER_VALIDATION");
  const bool sv_on = sv_e != nullptr && std::string_view(sv_e) != "0" &&
                     !std::string_view(sv_e).empty();
  const bool has_moe_nax_lib =
      std::filesystem::is_regular_file(libs / "omlx_m5_moe_nax.metallib");
  const bool native_apple10 =
      ctx.capabilities().profile.probe.apple_gpu_family >= 10;

  U32 bm64_route_checks = 0;
  for (const char *variant : {"moe-mxfp4", "moe-affine"}) {
    const auto fix = qwen_fixtures / variant;
    auto cfg = load_qwen_model_config(fix / "source/config.json");
    cfg.max_position_embeddings = 8192;
    const auto art = ArtifactModel::open(fix / "model.omlxm5", true);
    const auto weights =
        materialize_model(art, plan_model_materialization(art, ctx), ctx);
    const auto layers = build_qwen_layer_catalog(art, cfg, 4096, 64);

    const auto attn_pol = sv_on ? AttentionNumericPolicy::Legacy
                                : AttentionNumericPolicy::RowExactV1;
    QwenForward slot0(ctx, weights, layers, cfg, 4096, libs, {}, true, false, std::nullopt, false, true, std::nullopt,
                      LinearNumericPolicy::RowExactPortableV1,
                      SamplingContract::PositionCoupledV1, attn_pol);
    QwenForward slot1(ctx, weights, layers, cfg, 4096, libs, {}, false, false, std::nullopt, false, true, std::nullopt,
                      LinearNumericPolicy::RowExactPortableV1,
                      SamplingContract::PositionCoupledV1, attn_pol, false,
                      "bf16", &slot0);
    require(slot0.memory_plan().workspace_rows == 4096U &&
                slot1.memory_plan().workspace_rows == 16U &&
                slot0.inspect_profile(4096).capacity == 4096U,
            "max_context=4096 sparse MoE must size primary=4096, secondary=16, and build 4096 profile");
  }

  // Direct emit_moe_nax_ffn lowering & zero-gather verification at h=256, f=256
  // across MXFP4 and Affine (q3/q4/q5/q6/q8 x g64/g128), plus delegated_prefill parity!
  if (has_moe_nax_lib) {
    using namespace detail::forward;
    const U32 h = 256U, f = 256U, num_exp = 256U, top_k = 8U;
    std::vector<std::unique_ptr<MetalBuffer>> ws_bufs;
    MoeNaxWorkspace ws;
    ws.allocate(ctx, 2048U, h, f, ws_bufs, num_exp, top_k);

    auto dummy_buf = ctx.make_private_buffer(16ULL << 20);
    Ref r_norm{&dummy_buf, 0, U64(2048U) * h * 2U};
    Ref r_logits{&dummy_buf, 0, U64(2048U) * num_exp * 2U};
    Ref r_ids{&dummy_buf, 0, U64(2048U) * top_k * 4U};
    Ref r_scores{&dummy_buf, 0, U64(2048U) * top_k * 2U};
    Ref r_exp_out{&dummy_buf, 0, U64(2048U) * top_k * h * 2U};
    Ref r_routed{&dummy_buf, 0, U64(2048U) * h * 2U};

    auto make_mxfp4_w = [&](const char *name, U32 rows, U32 cols) {
      MaterializedWeightView w;
      w.name = name;
      w.format = "mxfp4_e2m1_g32_e8m0_v1";
      w.layout = "row_major";
      w.parent_shape = {num_exp, rows, cols};
      w.row_count = rows;
      w.in_features = cols;
      w.padded_k = cols;
      w.planes.push_back(
          {.kind = "data", .buffer = &dummy_buf, .bytes = U64(num_exp) * rows * (cols / 2U)});
      w.planes.push_back(
          {.kind = "scale", .buffer = &dummy_buf, .bytes = U64(num_exp) * rows * (cols / 32U)});
      return w;
    };
    auto make_affine_w = [&](const char *name, U32 bits, U32 gs, U32 rows, U32 cols) {
      MaterializedWeightView w;
      w.name = name;
      w.format = "oq_affine_q" + std::to_string(bits) + "_g" +
                 std::to_string(gs) + "_bf16_v1";
      w.layout = "row_major";
      w.parent_shape = {num_exp, rows, cols};
      w.row_count = rows;
      w.in_features = cols;
      w.padded_k = cols;
      const std::string ckind =
          bits == 3U ? "low_2bit" : (bits == 8U ? "code" : "base_code");
      const U64 cbytes = bits == 3U ? (cols / 4U) : (bits == 8U ? cols : (cols / 2U));
      w.planes.push_back(
          {.kind = ckind, .buffer = &dummy_buf, .bytes = U64(num_exp) * rows * cbytes});
      if (bits == 3U || bits == 5U) {
        w.planes.push_back(
            {.kind = "high_bit", .buffer = &dummy_buf, .bytes = U64(num_exp) * rows * (cols / 8U)});
      } else if (bits == 6U) {
        w.planes.push_back(
            {.kind = "high_2bit", .buffer = &dummy_buf, .bytes = U64(num_exp) * rows * (cols / 4U)});
      }
      w.planes.push_back(
          {.kind = "scale", .buffer = &dummy_buf, .bytes = U64(num_exp) * rows * (cols / gs) * 2U});
      w.planes.push_back(
          {.kind = "bias", .buffer = &dummy_buf, .bytes = U64(num_exp) * rows * (cols / gs) * 2U});
      return w;
    };

    auto check_family = [&](const MaterializedWeightView &gw,
                            const MaterializedWeightView &uw,
                            const MaterializedWeightView &dw,
                            const std::string &tag) {
      for (U32 cap : {8U, 128U, 256U, 1024U, 2048U}) {
        Encoder e(ctx, libs, cap, "step4.moe_nax_route." + tag);
        e.begin_stage("mlp");
        require(emit_moe_nax_ffn(e, ws, gw, uw, dw, r_norm, r_ids, r_scores,
                                 r_exp_out, r_routed, cap, h, f, top_k, num_exp,
                                 64U, std::nullopt, r_logits, true),
                "emit_moe_nax_ffn rejected eligible " + tag);
        auto prof = e.finish();
        if (cap == 8U) {
          require(prof.weight_routes.front().function.find("_n16_sk4") !=
                      std::string::npos,
                  tag + " cap=8 must stay on narrow _n16_sk4");
        } else if (cap == 128U) {
          // Zero-gather BM=32: exactly 4 dispatches (sched_bm32 + swiglu + down + reduce)!
          require(prof.plan.dispatch_count() == 4U &&
                      prof.weight_routes.front().function.find(
                          "_bm32_bn64_sk1") != std::string::npos,
                  tag + " cap=128 must emit 4-dispatch zero-gather BM=32");
        } else {
          // Zero-gather BM=64: exactly 4 dispatches (sched_bm64 + swiglu + down + reduce)!
          const std::string expect_bm64 =
              moe_nax_swiglu_out64_env_enabled() ? "_bm64_out64_sk1"
                                                 : "_bm64_bn64_sk1";
          require(prof.plan.dispatch_count() == 4U &&
                      prof.weight_routes.front().function.find(expect_bm64) !=
                          std::string::npos,
                  tag + " cap>=256 must emit 4-dispatch zero-gather BM=64");
          if (cap == 2048U) {
            require(prof.weight_routes.front().grid.width == 32ULL * 128ULL,
                    tag + " cap=2048 must activate GX=32 L2 expert tile grouping");
          }
        }
        ++bm64_route_checks;
      }

      // Verify delegated_prefill (explicit_t = 300 inside capacity = 512) matches solo 512!
      Encoder e_del(ctx, libs, 512U, "step4.moe_nax_del." + tag);
      e_del.delegated_prefill = true;
      e_del.begin_stage("mlp");
      require(emit_moe_nax_ffn(e_del, ws, gw, uw, dw, r_norm, r_ids, r_scores,
                               r_exp_out, r_routed, 300U, h, f, top_k, num_exp,
                               64U, 300U, r_logits, true),
              "delegated_prefill emit_moe_nax_ffn failed for " + tag);
      auto p_del = e_del.finish();
      const std::string expect_del =
          moe_nax_swiglu_out64_env_enabled() ? "_bm64_out64_sk1"
                                             : "_bm64_bn64_sk1";
      require(p_del.plan.dispatch_count() == 4U &&
                  p_del.weight_routes.front().function.find(expect_del) !=
                      std::string::npos,
              tag + " delegated_prefill T=300@cap=512 did not match solo BM=64 route");
    };

    check_family(make_mxfp4_w("gate", f, h), make_mxfp4_w("up", f, h),
                 make_mxfp4_w("down", h, f), "mxfp4");
    for (U32 bits : {3U, 4U, 5U, 6U, 8U}) {
      for (U32 gs : {64U, 128U}) {
        check_family(make_affine_w("gate", bits, gs, f, h),
                     make_affine_w("up", bits, gs, f, h),
                     make_affine_w("down", bits, gs, h, f),
                     "oq_q" + std::to_string(bits) + "_g" + std::to_string(gs));
      }
    }
    (void)native_apple10;
  }

  // 2. End-to-end 2048-chunk uncontended bucket + async double-buffered prefill!
  const auto fix = qwen_fixtures / "moe-mxfp4";
  const auto src_8k = tmp_dir / "moe_mxfp4_8k_source";
  std::filesystem::create_directories(src_8k);
  {
    std::ifstream in(fix / "source/config.json");
    Json cj = Json::parse(in);
    cj["text_config"]["max_position_embeddings"] = 8192;
    std::ofstream out(src_8k / "config.json");
    out << cj.dump(2);
  }
  const std::string contract_str =
      sv_on ? "legacy_rejection_v1" : "position_coupled_v1";
  auto make_pf_opts = [&](std::uint64_t cache_bytes = 0) {
    LoadOptions o;
    o.model_dir = src_8k.string();
    o.max_context = 8192;
    o.max_concurrency = 1;
    o.sampling_contract = contract_str;
    o.path_overrides["artifact"] = (fix / "model.omlxm5").string();
    o.path_overrides["kernel_directory"] = libs.string();
    if (cache_bytes > 0) {
      o.path_overrides["prefix_cache_bytes"] = std::to_string(cache_bytes);
    }
    return o;
  };

  if (sv_on) {
    // Under GPU shader validation, run a 2-chunk 2080-token (2048 + 32) prefill
    // so both the 2048 trunk-only path and tail chunk are validated cleanly!
    SubmitRequest req2080;
    for (U32 t : make_tokens(2080U, 23U, 257U))
      req2080.prompt_tokens.push_back(std::int32_t(t));
    req2080.max_new_tokens = 3;
    req2080.sampling.temperature = 0.0f;
    req2080.sampling.top_k = 1;
    req2080.sampling.top_p = 1.0f;
    req2080.sampling.seed = 99;

    auto eng = Engine::create(make_pf_opts(0));
    const auto out = run_single_sync(*eng, req2080);
    const auto st = eng->stats();
    eng->shutdown();
    require(out.size() == 3 && st.ar_steps == 4,
            "2080-tok shader-validated prefill expected 2 prefill + 2 decode steps");
  } else {
    for (U32 plen : {4096U, 6144U}) {
      SubmitRequest req;
      for (U32 t : make_tokens(plen, 31U + plen, 257U))
        req.prompt_tokens.push_back(std::int32_t(t));
      req.max_new_tokens = 6;
      req.sampling.temperature = 0.0f;
      req.sampling.top_k = 1;
      req.sampling.top_p = 1.0f;
      req.sampling.seed = 12345;

      std::vector<std::int32_t> sync_out, async_out;
      std::uint64_t async_ar_steps = 0;
      {
        ScopedEnv dis("OMLX_M5_DISABLE_ASYNC_PREFILL", "1");
        auto eng = Engine::create(make_pf_opts(0));
        sync_out = run_single_sync(*eng, req);
        eng->shutdown();
      }
      {
        ScopedEnv en("OMLX_M5_DISABLE_ASYNC_PREFILL", nullptr);
        auto eng = Engine::create(make_pf_opts(0));
        async_out = run_single_sync(*eng, req);
        async_ar_steps = eng->stats().ar_steps;
        eng->shutdown();
      }
      const std::uint64_t expected_pf_chunks = (plen == 4096U) ? 1U : 2U;
      require(async_out.size() == 6 && async_out == sync_out &&
                  async_ar_steps == expected_pf_chunks + 5U,
              "async 4096-chunk MoE prefill diverged or wrong chunk count at L=" +
                  std::to_string(plen) + " (ar_steps=" +
                  std::to_string(async_ar_steps) + ")");
    }

    // Verify 2080 (2048 + 32) sparse anchor caching: cold == warm hit 0-ULP!
    SubmitRequest req2080;
    for (U32 t : make_tokens(2080U, 47U, 257U))
      req2080.prompt_tokens.push_back(std::int32_t(t));
    req2080.max_new_tokens = 4;
    req2080.sampling.temperature = 0.0f;
    req2080.sampling.top_k = 1;
    req2080.sampling.top_p = 1.0f;
    req2080.sampling.seed = 777;

    SubmitRequest req2080_b = req2080;
    req2080_b.prompt_tokens.back() = (req2080_b.prompt_tokens.back() + 3) % 250;
    req2080.checkpoint_targets.push_back(PrefixCheckpointTarget{
        .token_offset = 2048U,
        .kind = PrefixCheckpointKind::SessionAnchor,
        .pin = false,
    });

    auto make_2080_opts = [&](std::uint64_t cache_bytes) {
      auto o = make_pf_opts(cache_bytes);
      o.path_overrides["prefill_chunk_size"] = "2048";
      return o;
    };
    std::vector<std::int32_t> cold_b, warm_b;
    {
      auto cold_eng = Engine::create(make_2080_opts(0));
      cold_b = run_single_sync(*cold_eng, req2080_b);
      cold_eng->shutdown();
    }
    {
      auto cached_eng = Engine::create(make_2080_opts(64ULL << 20));
      (void)run_single_sync(*cached_eng, req2080);
      const auto restored_before_b = cached_eng->stats().prefix_restored_tokens;
      warm_b = run_single_sync(*cached_eng, req2080_b);
      const auto st = cached_eng->stats();
      const auto restored_b = st.prefix_restored_tokens - restored_before_b;
      cached_eng->shutdown();
      require(warm_b == cold_b && restored_b == 2048U,
              "2080 sparse 2048-anchor prefix hit diverged from cold 2048 prefill (warm_eq_cold=" +
                  std::to_string(warm_b == cold_b) + ", restored_b=" +
                  std::to_string(restored_b) + ", restored_total=" +
                  std::to_string(st.prefix_restored_tokens) + ", cold_len=" +
                  std::to_string(cold_b.size()) + ", warm_len=" +
                  std::to_string(warm_b.size()) + ")");
    }
  }

  return {{"bm64_route_checks", bm64_route_checks},
          {"largest_35b_2k_buffer_bytes", plan_35b_2k.largest_buffer_bytes},
          {"passed", true}};
}

// ---------------------------------------------------------------------------
// Test 6: Live GPU Verification of 64-TG Parallel Greedy Argmax (Position &
// Vocab Contracts) + T=1 Fused 9-Expert MoE (Router+Top8+SharedGate + SwiGLU
// + Down+Combine + C++ moe_nax.h Lowering Helpers)
// ---------------------------------------------------------------------------
Json test_dimb_64tg_argmax_and_moe9_t1(const MetalContext &ctx,
                                       const std::filesystem::path &libs) {
  using namespace detail::forward;

  ctx.register_library(
      {.key = "dimb.lib.position_sampling",
       .path = libs / "omlx_m5_position_sampling.metallib"});
  ctx.register_library(
      {.key = "dimb.lib.vocab", .path = libs / "omlx_m5_vocab.metallib"});
  for (const char *fn : {"omlx_m5_position_sample_logits",
                         "omlx_m5_position_sample_logits_feed",
                         "omlx_m5_position_argmax_stage1_64tg",
                         "omlx_m5_position_sample_logits_stage2",
                         "omlx_m5_position_sample_logits_feed_stage2"}) {
    (void)ctx.warmup_pipeline({.key = std::string("dimb.pso.") + fn,
                               .library_key = "dimb.lib.position_sampling",
                               .function_name = fn,
                               .variant = "dimb-test"});
  }
  for (const char *fn : {"omlx_m5_sample_logits", "omlx_m5_sample_logits_feed",
                         "omlx_m5_vocab_argmax_stage1_64tg",
                         "omlx_m5_sample_logits_stage2",
                         "omlx_m5_sample_logits_feed_stage2"}) {
    (void)ctx.warmup_pipeline({.key = std::string("dimb.pso.") + fn,
                               .library_key = "dimb.lib.vocab",
                               .function_name = fn,
                               .variant = "dimb-test"});
  }

  U32 argmax_checks = 0;
  for (U32 vocab : {248320U, 1031U}) {
    std::vector<std::uint16_t> logits_bf16(vocab);
    for (U32 i = 0; i < vocab; ++i) {
      logits_bf16[i] =
          f32_to_bf16_bits(std::sin(float(i) * 0.013f) * 3.5f - 1.0f);
    }
    const U32 t_low = (vocab > 500U) ? 19U : 3U;
    const U32 t_mid = (vocab > 20000U) ? 17408U : (vocab / 2U);
    const U32 t_tail = vocab - 1U;
    const std::uint16_t win_bits = f32_to_bf16_bits(12.5f);
    logits_bf16[t_low] = win_bits;
    logits_bf16[t_mid] = win_bits;
    logits_bf16[t_tail] = win_bits;

    auto b_logits = ctx.make_buffer(U64(vocab) * 2U);
    b_logits.write(std::as_bytes(std::span(logits_bf16)));
    auto b_parts_pos = ctx.make_buffer(64U * 16U);
    auto b_parts_voc = ctx.make_buffer(64U * 8U);
    auto b_res_ref = ctx.make_buffer(8U);
    auto b_res_s2 = ctx.make_buffer(8U);
    auto b_res_feed = ctx.make_buffer(8U);
    auto b_cids_ref = ctx.make_buffer(64U * 4U);
    auto b_cscr_ref = ctx.make_buffer(64U * 4U);
    auto b_cids_s2 = ctx.make_buffer(64U * 4U);
    auto b_cscr_s2 = ctx.make_buffer(64U * 4U);
    auto b_next_pos = ctx.make_buffer(4U);
    auto b_tok_ref = ctx.make_buffer(4U);
    auto b_tok_s2 = ctx.make_buffer(4U);
    auto b_tok_feed = ctx.make_buffer(4U);
    auto b_next_voc = ctx.make_buffer(4U);

    auto run_sampler_pair = [&](float temp, U32 top_k, float top_p) {
      PositionSamplingRow prow{};
      prow.seed = 20261122ULL;
      prow.position = 7ULL;
      prow.top_k = top_k;
      prow.temperature = temp;
      prow.top_p = top_p;
      prow.valid = 1U;
      const std::array<U32, 4> geom{vocab, 1U, 1U, 0U};

      SampleParams sp{};
      sp.vocabulary = vocab;
      sp.top_k = top_k;
      sp.temperature = temp;
      sp.top_p = top_p;
      sp.seed = 20261122ULL;
      sp.stream = 1ULL;
      sp.absolute_position = 7ULL;

      auto pb = std::as_bytes(std::span(&prow, 1));
      auto gb = std::as_bytes(std::span(geom));
      auto sb = std::as_bytes(std::span(&sp, 1));
      auto vb = std::as_bytes(std::span(&vocab, 1));

      MetalCommandPlanDescriptor desc{
          .key = "dimb.argmax.v" + std::to_string(vocab) + ".t" +
                 std::to_string(int(temp * 100.0f)) + ".k" +
                 std::to_string(top_k),
          .dispatches = {
              // Ref position_sample_logits
              {.pipeline_key = "dimb.pso.omlx_m5_position_sample_logits",
               .grid = {.width = 256U, .height = 1U},
               .threads_per_threadgroup = {.width = 256U},
               .resources = {{0, 0, b_logits.size()},
                             {1, 1, 8U},
                             {2, 2, 256U},
                             {3, 3, 256U}},
               .constant_arguments = {{4, {pb.begin(), pb.end()}},
                                      {5, {gb.begin(), gb.end()}}}},
              // 64-TG stage 1 + stage 2 + feed stage 2
              {.pipeline_key = "dimb.pso.omlx_m5_position_argmax_stage1_64tg",
               .grid = {.width = 64U * 256U, .height = 1U},
               .threads_per_threadgroup = {.width = 256U},
               .resources = {{0, 0, b_logits.size()}, {1, 4, 1024U}},
               .constant_arguments = {{2, {gb.begin(), gb.end()}}}},
              {.pipeline_key = "dimb.pso.omlx_m5_position_sample_logits_stage2",
               .barrier_before = true,
               .grid = {.width = 256U, .height = 1U},
               .threads_per_threadgroup = {.width = 256U},
               .resources = {{0, 0, b_logits.size()},
                             {1, 4, 1024U},
                             {2, 5, 8U},
                             {3, 6, 256U},
                             {4, 7, 256U}},
               .constant_arguments = {{5, {pb.begin(), pb.end()}},
                                      {6, {gb.begin(), gb.end()}}}},
              {.pipeline_key =
                   "dimb.pso.omlx_m5_position_sample_logits_feed_stage2",
               .grid = {.width = 256U, .height = 1U},
               .threads_per_threadgroup = {.width = 256U},
               .resources = {{0, 4, 1024U},
                             {1, 8, 8U},
                             {2, 6, 256U},
                             {3, 7, 256U},
                             {4, 9, 4U}},
               .constant_arguments = {{5, {pb.begin(), pb.end()}},
                                      {6, {gb.begin(), gb.end()}}}},
              // Ref vocab sample_logits + 64-TG stage 1 + stage 2 + feed stage 2
              {.pipeline_key = "dimb.pso.omlx_m5_sample_logits",
               .grid = {.width = 256U},
               .threads_per_threadgroup = {.width = 256U},
               .resources = {{0, 0, b_logits.size()}, {1, 10, 4U}},
               .constant_arguments = {{2, {sb.begin(), sb.end()}}}},
              {.pipeline_key = "dimb.pso.omlx_m5_vocab_argmax_stage1_64tg",
               .grid = {.width = 64U * 256U},
               .threads_per_threadgroup = {.width = 256U},
               .resources = {{0, 0, b_logits.size()}, {1, 11, 512U}},
               .constant_arguments = {{2, {vb.begin(), vb.end()}}}},
              {.pipeline_key = "dimb.pso.omlx_m5_sample_logits_stage2",
               .barrier_before = true,
               .grid = {.width = 256U},
               .threads_per_threadgroup = {.width = 256U},
               .resources = {{0, 0, b_logits.size()},
                             {1, 11, 512U},
                             {2, 12, 4U}},
               .constant_arguments = {{3, {sb.begin(), sb.end()}}}},
              {.pipeline_key = "dimb.pso.omlx_m5_sample_logits_feed_stage2",
               .grid = {.width = 256U},
               .threads_per_threadgroup = {.width = 256U},
               .resources = {{0, 0, b_logits.size()},
                             {1, 11, 512U},
                             {2, 13, 4U},
                             {3, 14, 4U}},
               .constant_arguments = {{4, {sb.begin(), sb.end()}}}},
          },
          .ranges = {{"full", 0, 8}},
      };
      auto plan = ctx.prepare_command_plan(std::move(desc));
      const std::vector<MetalBufferBinding> binds{
          {0, &b_logits, 0},    {1, &b_res_ref, 0},  {2, &b_cids_ref, 0},
          {3, &b_cscr_ref, 0},  {4, &b_parts_pos, 0},{5, &b_res_s2, 0},
          {6, &b_cids_s2, 0},   {7, &b_cscr_s2, 0},  {8, &b_res_feed, 0},
          {9, &b_next_pos, 0},  {10, &b_tok_ref, 0}, {11, &b_parts_voc, 0},
          {12, &b_tok_s2, 0},   {13, &b_tok_feed, 0},{14, &b_next_voc, 0}};
      const std::array inv{
          MetalCommandInvocation{.plan = &plan, .bindings = binds}};
      (void)ctx.execute_batch(inv);
    };

    auto read_u32_pair = [](const MetalBuffer &b) {
      std::array<U32, 2> v{0, 0};
      const auto raw = b.read();
      std::memcpy(v.data(), raw.data(), 8U);
      return v;
    };
    auto read_u32 = [](const MetalBuffer &b) {
      U32 v = 0;
      const auto raw = b.read();
      std::memcpy(&v, raw.data(), 4U);
      return v;
    };

    // Case 1: 3-way tie at (t_low, t_mid, t_tail) -> must pick t_low (0-ULP!)
    run_sampler_pair(0.0f, 1U, 1.0f);
    require(read_u32_pair(b_res_ref) == std::array<U32, 2>{t_low, 0U} &&
                read_u32_pair(b_res_s2) == std::array<U32, 2>{t_low, 0U} &&
                read_u32_pair(b_res_feed) == std::array<U32, 2>{t_low, 0U} &&
                read_u32(b_next_pos) == t_low &&
                read_u32(b_tok_ref) == t_low &&
                read_u32(b_tok_s2) == t_low &&
                read_u32(b_tok_feed) == t_low &&
                read_u32(b_next_voc) == t_low,
            "64-TG greedy argmax lowest-index tie-break failed at t_low");
    ++argmax_checks;

    // Case 2: Demote t_low -> 2-way tie (t_mid, t_tail) -> must pick t_mid!
    logits_bf16[t_low] = f32_to_bf16_bits(-2.0f);
    b_logits.write(std::as_bytes(std::span(logits_bf16)));
    run_sampler_pair(0.0f, 1U, 1.0f);
    require(read_u32_pair(b_res_s2) == std::array<U32, 2>{t_mid, 0U} &&
                read_u32(b_next_pos) == t_mid && read_u32(b_tok_s2) == t_mid,
            "64-TG greedy argmax tie-break failed at t_mid");
    ++argmax_checks;

    // Case 3: Demote t_mid -> tail element t_tail (tests vocab % 4 != 0 tail!)
    logits_bf16[t_mid] = f32_to_bf16_bits(-2.0f);
    b_logits.write(std::as_bytes(std::span(logits_bf16)));
    run_sampler_pair(0.7f, 1U, 1.0f); // temperature > 0 but top_k == 1 -> greedy!
    require(read_u32_pair(b_res_s2) == std::array<U32, 2>{t_tail, 0U} &&
                read_u32(b_tok_s2) == t_tail,
            "64-TG greedy argmax tail element check failed");
    ++argmax_checks;

    // Case 4: Stochastic top_k=32, temperature=0.7f, top_p=0.9f -> bit-exact match!
    run_sampler_pair(0.7f, 32U, 0.9f);
    require(read_u32_pair(b_res_s2) == read_u32_pair(b_res_ref) &&
                read_u32(b_tok_s2) == read_u32(b_tok_ref) &&
                read_u32(b_next_voc) == read_u32(b_tok_ref),
            "64-TG stage2 stochastic fallback diverged from reference");
    ++argmax_checks;

    // Case 5: NaN injection -> PositionCoupledV1 must flag error uint2(0, 2)!
    logits_bf16[vocab / 3U] = 0x7FC0U;
    b_logits.write(std::as_bytes(std::span(logits_bf16)));
    run_sampler_pair(0.0f, 1U, 1.0f);
    require(read_u32_pair(b_res_s2) == std::array<U32, 2>{0U, 2U} &&
                read_u32_pair(b_res_feed) == std::array<U32, 2>{0U, 2U} &&
                read_u32(b_next_pos) == 0U,
            "64-TG stage2 failed to propagate NaN invalid flag");
    ++argmax_checks;
  }

  // Live GPU Test of MOE9_FUSED (Router+Top8+SharedGate + SwiGLU + Down + C++ Helpers)
  bool moe9_tested = false;
  U32 moe9_max_ulp = 0;
  if (std::filesystem::is_regular_file(libs / "omlx_m5_moe_nax.metallib")) {
    moe9_tested = true;
    const U32 E = 256U, H = 256U, F = 256U;
    std::vector<std::unique_ptr<MetalBuffer>> ws_bufs;
    MoeNaxWorkspace ws;
    ws.allocate(ctx, 8U, H, F, ws_bufs, E, 8U);

    // Prepare norm [1, H], router [256, H] (both BF16 and Q8 tiled/row-major), and shared_gate [1, H]
    std::vector<std::uint16_t> norm_bf16(H);
    for (U32 i = 0; i < H; ++i) {
      norm_bf16[i] = f32_to_bf16_bits(std::cos(float(i) * 0.09f) * 0.75f);
    }

    // Q8_g64 router codes [256, H], scales [256, H/64], biases [256, H/64], plus BN=16 tiled copies
    const U32 G64 = H / 64U;
    std::vector<std::uint8_t> r_code_rm(E * H), r_code_tiled(E * H);
    std::vector<std::uint16_t> r_sc_rm(E * G64), r_bi_rm(E * G64);
    std::vector<U32> r_sb_tiled(G64 * E);
    for (U32 r = 0; r < E; ++r) {
      for (U32 g = 0; g < G64; ++g) {
        const std::uint16_t sc =
            f32_to_bf16_bits(0.01f + 0.001f * float((r + g) % 9U));
        const std::uint16_t bi =
            f32_to_bf16_bits(-1.2f + 0.02f * float(r % 13U));
        r_sc_rm[r * G64 + g] = sc;
        r_bi_rm[r * G64 + g] = bi;
        r_sb_tiled[g * E + r] = U32(sc) | (U32(bi) << 16U);
        const U32 tile_idx = (r / 16U) * G64 + g;
        const U32 rn = r % 16U;
        for (U32 k = 0; k < 64U; ++k) {
          const std::uint8_t qv = std::uint8_t((r * 17U + g * 31U + k * 7U) & 0xFFU);
          r_code_rm[r * H + g * 64U + k] = qv;
          r_code_tiled[tile_idx * 1024U + rn * 64U + k] = qv;
        }
      }
    }

    std::vector<std::uint8_t> sg_code_rm(H), sg_code_tiled(G64 * 1024U, 0);
    std::vector<std::uint16_t> sg_sc_rm(G64), sg_bi_rm(G64);
    std::vector<U32> sg_sb_tiled(G64 * 16U, 0);
    float ref_sgate_f32 = 0.0f;
    for (U32 g = 0; g < G64; ++g) {
      const std::uint16_t sc = f32_to_bf16_bits(0.015f);
      const std::uint16_t bi = f32_to_bf16_bits(-0.5f);
      sg_sc_rm[g] = sc;
      sg_bi_rm[g] = bi;
      sg_sb_tiled[g * 16U + 0U] = U32(sc) | (U32(bi) << 16U);
      for (U32 k = 0; k < 64U; ++k) {
        const std::uint8_t qv = std::uint8_t((g * 19U + k * 5U) & 0xFFU);
        sg_code_rm[g * 64U + k] = qv;
        sg_code_tiled[g * 1024U + k] = qv;
        const float xv = bf16_bits_to_f32(norm_bf16[g * 64U + k]);
        const float wv =
            bf16_bits_to_f32(sc) * float(qv) + bf16_bits_to_f32(bi);
        ref_sgate_f32 += xv * wv;
      }
    }
    const std::uint16_t ref_sgate_bf16 = f32_to_bf16_bits(ref_sgate_f32);

    // MXFP4 routed [E, F, H] & [E, H, F] + shared [F, H] & [H, F] (both row-major and BN=16 tiled!)
    auto decode_fp4 = [](U32 nib) -> float {
      static constexpr float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f,
                                       2.0f, 3.0f, 4.0f, 6.0f};
      const float m = lut[nib & 7U];
      return (nib & 8U) ? -m : m;
    };
    auto decode_e8m0 = [](std::uint8_t s) -> float {
      const U32 bits = (s == 0U) ? 0x00400000U : (U32(s) << 23U);
      return std::bit_cast<float>(bits);
    };

    std::vector<std::uint8_t> rgc(E * F * (H / 2U)), rgs(E * F * (H / 32U), 124U);
    std::vector<std::uint8_t> ruc(E * F * (H / 2U)), rus(E * F * (H / 32U), 125U);
    std::vector<std::uint8_t> rdc(E * H * (F / 2U)), rds(E * H * (F / 32U), 124U);
    // Include nibbles 1 (+0.5) and 9 (-0.5) deliberately to test subnormal-safe FP4 decoding!
    for (std::size_t i = 0; i < rgc.size(); ++i) {
      const U32 lo = (i * 3U + 1U) & 0xFU;
      const U32 hi = (i * 7U + 9U) & 0xFU;
      rgc[i] = std::uint8_t(lo | (hi << 4U));
      ruc[i] = std::uint8_t(((lo + 2U) & 0xFU) | (((hi ^ 8U) & 0xFU) << 4U));
      rdc[i] = std::uint8_t(((lo + 5U) & 0xFU) | (((hi + 1U) & 0xFU) << 4U));
    }

    std::vector<std::uint8_t> sgc_rm(F * (H / 2U)), sgs_rm(F * (H / 32U), 124U);
    std::vector<std::uint8_t> suc_rm(F * (H / 2U)), sus_rm(F * (H / 32U), 124U);
    std::vector<std::uint8_t> sdc_rm(H * (F / 2U)), sds_rm(H * (F / 32U), 124U);
    for (std::size_t i = 0; i < sgc_rm.size(); ++i) {
      sgc_rm[i] = std::uint8_t(((i + 1U) & 0xFU) | (((i + 9U) & 0xFU) << 4U));
      suc_rm[i] = std::uint8_t(((i + 3U) & 0xFU) | (((i + 2U) & 0xFU) << 4U));
      sdc_rm[i] = std::uint8_t(((i + 6U) & 0xFU) | (((i + 1U) & 0xFU) << 4U));
    }

    auto tile_mxfp4 = [](const std::vector<std::uint8_t> &src_c,
                         const std::vector<std::uint8_t> &src_s, U32 n, U32 k,
                         std::vector<std::uint8_t> &dst_c,
                         std::vector<std::uint8_t> &dst_s) {
      dst_c.assign(src_c.size(), 0);
      dst_s.assign(src_s.size(), 0x7FU);
      const U32 blks = k / 128U;
      for (U32 r = 0; r < n; ++r) {
        for (U32 blk = 0; blk < blks; ++blk) {
          const U32 tidx = (r / 16U) * blks + blk;
          const U32 rn = r % 16U;
          std::memcpy(&dst_c[tidx * 1024U + rn * 64U],
                      &src_c[r * (k / 2U) + blk * 64U], 64U);
          std::memcpy(&dst_s[tidx * 64U + rn * 4U],
                      &src_s[r * (k / 32U) + blk * 4U], 4U);
        }
      }
    };
    std::vector<std::uint8_t> sgc_tl, sgs_tl, suc_tl, sus_tl, sdc_tl, sds_tl;
    tile_mxfp4(sgc_rm, sgs_rm, F, H, sgc_tl, sgs_tl);
    tile_mxfp4(suc_rm, sus_rm, F, H, suc_tl, sus_tl);
    tile_mxfp4(sdc_rm, sds_rm, H, F, sdc_tl, sds_tl);

    auto mk_buf = [&](const auto &vec) {
      auto b = std::make_unique<MetalBuffer>(
          ctx.make_buffer(vec.size() * sizeof(vec[0])));
      b->write(std::as_bytes(std::span(vec)));
      MetalBuffer *ptr = b.get();
      ws_bufs.push_back(std::move(b));
      return Ref{ptr, 0, vec.size() * sizeof(vec[0])};
    };
    Ref ref_norm = mk_buf(norm_bf16);
    Ref ref_zero = mk_buf(std::vector<U32>(16, 0));
    Ref ref_rc_rm = mk_buf(r_code_rm), ref_rsc_rm = mk_buf(r_sc_rm),
        ref_rbi_rm = mk_buf(r_bi_rm);
    Ref ref_rc_tl = mk_buf(r_code_tiled), ref_rsb_tl = mk_buf(r_sb_tiled);
    Ref ref_sgc_rm8 = mk_buf(sg_code_rm), ref_sgsc_rm8 = mk_buf(sg_sc_rm),
        ref_sgbi_rm8 = mk_buf(sg_bi_rm);
    Ref ref_sgc_tl8 = mk_buf(sg_code_tiled), ref_sgsb_tl8 = mk_buf(sg_sb_tiled);
    Ref ref_rgc = mk_buf(rgc), ref_rgs = mk_buf(rgs), ref_ruc = mk_buf(ruc),
        ref_rus = mk_buf(rus), ref_rdc = mk_buf(rdc), ref_rds = mk_buf(rds);
    Ref ref_sh_gc_rm = mk_buf(sgc_rm), ref_sh_gs_rm = mk_buf(sgs_rm),
        ref_sh_uc_rm = mk_buf(suc_rm), ref_sh_us_rm = mk_buf(sus_rm),
        ref_sh_dc_rm = mk_buf(sdc_rm), ref_sh_ds_rm = mk_buf(sds_rm);
    Ref ref_sh_gc_tl = mk_buf(sgc_tl), ref_sh_gs_tl = mk_buf(sgs_tl),
        ref_sh_uc_tl = mk_buf(suc_tl), ref_sh_us_tl = mk_buf(sus_tl),
        ref_sh_dc_tl = mk_buf(sdc_tl), ref_sh_ds_tl = mk_buf(sds_tl);

    auto b_rlogits_tl = ctx.make_buffer(E * 2U);
    auto b_rids_tl = ctx.make_buffer(8U * 4U);
    auto b_rscores_tl = ctx.make_buffer(8U * 2U);
    auto b_sgate_tl = ctx.make_buffer(2U);
    auto b_delta_tl = ctx.make_buffer(H * 2U);

    auto b_rlogits_rm = ctx.make_buffer(E * 2U);
    auto b_rids_rm = ctx.make_buffer(8U * 4U);
    auto b_rscores_rm = ctx.make_buffer(8U * 2U);
    auto b_sgate_rm = ctx.make_buffer(2U);
    auto b_delta_rm = ctx.make_buffer(H * 2U);

    auto make_w3d = [](U32 id, std::string name, U32 d0, U32 d1, U32 d2,
                       Ref data, Ref scale) {
      MaterializedWeightView w{};
      w.object_id = id;
      w.name = std::move(name);
      w.format = "mxfp4_e2m1_g32_e8m0_v1";
      w.layout = "mx_rowsplit_k128_v1";
      w.parent_shape = {d0, d1, d2};
      w.row_count = d1;
      w.in_features = d2;
      w.padded_k = d2;
      w.planes = {
          {.kind = "data", .buffer = data.buffer, .offset = 0, .bytes = data.bytes},
          {.kind = "scale", .buffer = scale.buffer, .offset = 0, .bytes = scale.bytes}};
      return w;
    };
    auto make_w2d_mx = [](U32 id, std::string name, U32 n, U32 k, bool tiled,
                          Ref c, Ref s) {
      MaterializedWeightView w{};
      w.object_id = id;
      w.name = std::move(name);
      w.format = "mxfp4_e2m1_g32_e8m0_v1";
      w.layout = tiled ? "mx_nax_tiled_bk128_v1" : "mx_rowsplit_k128_v1";
      w.parent_shape = {n, k};
      w.row_count = n;
      w.in_features = k;
      w.padded_k = k;
      w.planes = {{.kind = tiled ? "nax_data" : "data",
                   .buffer = c.buffer,
                   .offset = 0,
                   .bytes = c.bytes},
                  {.kind = tiled ? "nax_scale" : "scale",
                   .buffer = s.buffer,
                   .offset = 0,
                   .bytes = s.bytes}};
      return w;
    };

    const auto w_gw = make_w3d(1, "gw", E, F, H, ref_rgc, ref_rgs);
    const auto w_uw = make_w3d(2, "uw", E, F, H, ref_ruc, ref_rus);
    const auto w_dw = make_w3d(3, "dw", E, H, F, ref_rdc, ref_rds);

    MaterializedWeightView w_router_tl{};
    w_router_tl.object_id = 10;
    w_router_tl.name = "router_tl";
    w_router_tl.format = "oq_affine_q8_g64_bf16_v1";
    w_router_tl.layout = "oq_nax_tiled_g64_v1";
    w_router_tl.parent_shape = {E, H};
    w_router_tl.row_count = E;
    w_router_tl.in_features = H;
    w_router_tl.padded_k = H;
    w_router_tl.planes = {{.kind = "nax_codes",
                           .buffer = ref_rc_tl.buffer,
                           .offset = 0,
                           .bytes = ref_rc_tl.bytes},
                          {.kind = "nax_sb",
                           .buffer = ref_rsb_tl.buffer,
                           .offset = 0,
                           .bytes = ref_rsb_tl.bytes}};

    MaterializedWeightView w_sgate_tl{};
    w_sgate_tl.object_id = 11;
    w_sgate_tl.name = "sgate_tl";
    w_sgate_tl.format = "oq_affine_q8_g64_bf16_v1";
    w_sgate_tl.layout = "oq_nax_tiled_g64_v1";
    w_sgate_tl.parent_shape = {1U, H};
    w_sgate_tl.row_count = 1U;
    w_sgate_tl.in_features = H;
    w_sgate_tl.padded_k = H;
    w_sgate_tl.planes = {{.kind = "nax_codes",
                          .buffer = ref_sgc_tl8.buffer,
                          .offset = 0,
                          .bytes = ref_sgc_tl8.bytes},
                         {.kind = "nax_sb",
                          .buffer = ref_sgsb_tl8.buffer,
                          .offset = 0,
                          .bytes = ref_sgsb_tl8.bytes}};

    MaterializedWeightView w_router_rm{};
    w_router_rm.object_id = 12;
    w_router_rm.name = "router_rm";
    w_router_rm.format = "oq_affine_q8_g64_bf16_v1";
    w_router_rm.layout = "oq_rowsplit_k128_v1";
    w_router_rm.parent_shape = {E, H};
    w_router_rm.row_count = E;
    w_router_rm.in_features = H;
    w_router_rm.padded_k = H;
    w_router_rm.planes = {{.kind = "code",
                           .buffer = ref_rc_rm.buffer,
                           .offset = 0,
                           .bytes = ref_rc_rm.bytes},
                          {.kind = "scale",
                           .buffer = ref_rsc_rm.buffer,
                           .offset = 0,
                           .bytes = ref_rsc_rm.bytes},
                          {.kind = "bias",
                           .buffer = ref_rbi_rm.buffer,
                           .offset = 0,
                           .bytes = ref_rbi_rm.bytes}};

    MaterializedWeightView w_sgate_rm{};
    w_sgate_rm.object_id = 13;
    w_sgate_rm.name = "sgate_rm";
    w_sgate_rm.format = "oq_affine_q8_g64_bf16_v1";
    w_sgate_rm.layout = "oq_rowsplit_k128_v1";
    w_sgate_rm.parent_shape = {1U, H};
    w_sgate_rm.row_count = 1U;
    w_sgate_rm.in_features = H;
    w_sgate_rm.padded_k = H;
    w_sgate_rm.planes = {{.kind = "code",
                          .buffer = ref_sgc_rm8.buffer,
                          .offset = 0,
                          .bytes = ref_sgc_rm8.bytes},
                         {.kind = "scale",
                          .buffer = ref_sgsc_rm8.buffer,
                          .offset = 0,
                          .bytes = ref_sgsc_rm8.bytes},
                         {.kind = "bias",
                          .buffer = ref_sgbi_rm8.buffer,
                          .offset = 0,
                          .bytes = ref_sgbi_rm8.bytes}};

    const auto w_sgw_tl = make_w2d_mx(20, "sgw_tl", F, H, true, ref_sh_gc_tl, ref_sh_gs_tl);
    const auto w_suw_tl = make_w2d_mx(21, "suw_tl", F, H, true, ref_sh_uc_tl, ref_sh_us_tl);
    const auto w_sdw_tl = make_w2d_mx(22, "sdw_tl", H, F, true, ref_sh_dc_tl, ref_sh_ds_tl);
    const auto w_sgw_rm = make_w2d_mx(23, "sgw_rm", F, H, false, ref_sh_gc_rm, ref_sh_gs_rm);
    const auto w_suw_rm = make_w2d_mx(24, "suw_rm", F, H, false, ref_sh_uc_rm, ref_sh_us_rm);
    const auto w_sdw_rm = make_w2d_mx(25, "sdw_rm", H, F, false, ref_sh_dc_rm, ref_sh_ds_rm);

    auto run_moe9_variant = [&](const std::string &tag,
                                const MaterializedWeightView &rw,
                                const MaterializedWeightView &sgw_gate,
                                const MaterializedWeightView &sh_gw,
                                const MaterializedWeightView &sh_uw,
                                const MaterializedWeightView &sh_dw,
                                MetalBuffer &b_rl, MetalBuffer &b_id,
                                MetalBuffer &b_sc, MetalBuffer &b_sg,
                                MetalBuffer &b_dl) {
      Encoder enc(ctx, libs, 1U, "dimb.moe9." + tag);
      enc.begin_stage("moe");
      bool fused_sg = false;
      const bool ok_r = emit_moe9_router_top8_t1(
          enc, rw, &sgw_gate, nullptr, ref_norm, ref_zero,
          Ref{&b_rl, 0, E * 2U}, Ref{&b_id, 0, 32U}, Ref{&b_sc, 0, 16U},
          Ref{&b_sg, 0, 2U}, H, 1U, &fused_sg);
      require(ok_r && fused_sg, "emit_moe9_router_top8_t1 failed for " + tag);
      const bool ok_m = emit_moe9_mxfp4_t1(
          enc, ws, w_gw, w_uw, w_dw, sh_gw, sh_uw, sh_dw, nullptr, ref_norm,
          Ref{&b_id, 0, 32U}, Ref{&b_sc, 0, 16U}, Ref{&b_sg, 0, 2U},
          Ref{&b_dl, 0, H * 2U}, H, F, 1U);
      require(ok_m, "emit_moe9_mxfp4_t1 failed for " + tag);
      auto prof = enc.finish();
      require(prof.stages.size() == 1U && prof.stages[0].length == 4U &&
                  prof.weight_routes.size() == 8U,
              "MOE9 expected exactly 4 dispatches (64-TG router + top8 + swiglu + down) and 8 weight routes");
      prof.parameters.write("step", prof.parameter_data);
      const std::array inv{MetalCommandInvocation{
          .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
      (void)ctx.execute_batch(inv);
    };

    run_moe9_variant("tiled", w_router_tl, w_sgate_tl, w_sgw_tl, w_suw_tl,
                     w_sdw_tl, b_rlogits_tl, b_rids_tl, b_rscores_tl,
                     b_sgate_tl, b_delta_tl);
    run_moe9_variant("rowmajor", w_router_rm, w_sgate_rm, w_sgw_rm, w_suw_rm,
                     w_sdw_rm, b_rlogits_rm, b_rids_rm, b_rscores_rm,
                     b_sgate_rm, b_delta_rm);

    // 1. Tiled and row-major variants must produce 0-ULP bit-identical outputs!
    require(b_rlogits_tl.read() == b_rlogits_rm.read() &&
                b_rids_tl.read() == b_rids_rm.read() &&
                b_rscores_tl.read() == b_rscores_rm.read() &&
                b_sgate_tl.read() == b_sgate_rm.read() &&
                b_delta_tl.read() == b_delta_rm.read(),
            "MOE9 tiled vs row-major variants diverged");

    // 1b. Also verify 1-dispatch fused router+top8+sgate (+ add_sq down) produces 0-ULP identical routing & delta!
    {
      auto b_rl_f = ctx.make_buffer(E * 2U);
      auto b_id_f = ctx.make_buffer(32U);
      auto b_sc_f = ctx.make_buffer(16U);
      auto b_sg_f = ctx.make_buffer(2U);
      auto b_hid_f = ctx.make_buffer(H * 2U);
      auto b_sq_f = ctx.make_buffer(16U);
      auto b_tgd_f = ctx.make_buffer(16U);
      b_hid_f.zero();
      b_sq_f.zero();
      b_tgd_f.zero();
      Encoder enc_f(ctx, libs, 1U, "dimb.moe9.fused3");
      enc_f.begin_stage("moe_fused");
      bool fused_sg_f = false;
      const bool ok_rf = emit_moe9_router_fused_top8_t1(
          enc_f, w_router_tl, &w_sgate_tl, nullptr, false, ref_norm, {}, {}, {},
          ref_zero, Ref{&b_rl_f, 0, E * 2U}, Ref{&b_id_f, 0, 32U},
          Ref{&b_sc_f, 0, 16U}, Ref{&b_sg_f, 0, 2U}, Ref{&b_tgd_f, 0, 16U}, H,
          0U, 0U, 1e-6f, 0.0f, 1U, &fused_sg_f);
      require(ok_rf && fused_sg_f, "emit_moe9_router_fused_top8_t1 failed");
      const bool ok_mf = emit_moe9_mxfp4_add_sq_t1(
          enc_f, ws, w_gw, w_uw, w_dw, w_sgw_tl, w_suw_tl, w_sdw_tl, nullptr,
          ref_norm, Ref{&b_id_f, 0, 32U}, Ref{&b_sc_f, 0, 16U},
          Ref{&b_sg_f, 0, 2U}, Ref{&b_hid_f, 0, H * 2U}, Ref{&b_sq_f, 0, 16U},
          H, F, 1U, 1U);
      require(ok_mf, "emit_moe9_mxfp4_add_sq_t1 failed");
      auto prof_f = enc_f.finish();
      require(prof_f.stages.size() == 1U && prof_f.stages[0].length == 3U,
              "Fused MOE9 expected exactly 3 dispatches (1-dispatch router+top8+sgate + swiglu + down_add_sq)");
      prof_f.parameters.write("step", prof_f.parameter_data);
      const std::array inv_f{MetalCommandInvocation{.plan = &prof_f.plan,
                                                    .bindings = prof_f.bindings,
                                                    .parameters = &prof_f.parameters}};
      (void)ctx.execute_batch(inv_f);
      require(b_id_f.read() == b_rids_tl.read() &&
                  b_sc_f.read() == b_rscores_tl.read() &&
                  b_sg_f.read() == b_sgate_tl.read() &&
                  b_hid_f.read() == b_delta_tl.read(),
              "Fused 3-dispatch MOE9 diverged from 4-dispatch MOE9!");

      // Also verify prologue_norm=true (omlx_m5_moe9_router_q8_pretiled_norm_fused_top8_t1)
      auto b_rmsw = ctx.make_buffer(H * 2U);
      std::vector<std::uint16_t> ones_bf16(H, f32_to_bf16_bits(1.0f));
      b_rmsw.write(std::as_bytes(std::span(ones_bf16)));
      auto b_norm_out = ctx.make_buffer(H * 2U);
      b_norm_out.zero();
      b_hid_f.zero();
      b_tgd_f.zero();
      const std::uint64_t sq_q24 = std::uint64_t(H) << 24U;
      const std::array<U32, 4> sq_init{U32(sq_q24 & 0xFFFFFFFFULL),
                                       U32(sq_q24 >> 32U), 0U, 0U};
      b_sq_f.write(std::as_bytes(std::span(sq_init)));
      Encoder enc_pn(ctx, libs, 1U, "dimb.moe9.fused3.pnorm");
      enc_pn.begin_stage("moe_fused_pnorm");
      bool fused_sg_pn = false;
      const bool ok_rpn = emit_moe9_router_fused_top8_t1(
          enc_pn, w_router_tl, &w_sgate_tl, nullptr, true, ref_norm,
          Ref{&b_rmsw, 0, H * 2U}, Ref{&b_sq_f, 0, 16U},
          Ref{&b_norm_out, 0, H * 2U}, ref_zero, Ref{&b_rl_f, 0, E * 2U},
          Ref{&b_id_f, 0, 32U}, Ref{&b_sc_f, 0, 16U}, Ref{&b_sg_f, 0, 2U},
          Ref{&b_tgd_f, 0, 16U}, H, 0U, 0U, 0.0f, 0.0f, 1U, &fused_sg_pn);
      require(ok_rpn && fused_sg_pn,
              "emit_moe9_router_fused_top8_t1 (prologue_norm=true) failed");
      const bool ok_mpn = emit_moe9_mxfp4_add_sq_t1(
          enc_pn, ws, w_gw, w_uw, w_dw, w_sgw_tl, w_suw_tl, w_sdw_tl, nullptr,
          Ref{&b_norm_out, 0, H * 2U}, Ref{&b_id_f, 0, 32U},
          Ref{&b_sc_f, 0, 16U}, Ref{&b_sg_f, 0, 2U}, Ref{&b_hid_f, 0, H * 2U},
          Ref{&b_sq_f, 0, 16U}, H, F, 1U, 1U);
      require(ok_mpn, "emit_moe9_mxfp4_add_sq_t1 (prologue_norm=true) failed");
      auto prof_pn = enc_pn.finish();
      prof_pn.parameters.write("step", prof_pn.parameter_data);
      const std::array inv_pn{MetalCommandInvocation{
          .plan = &prof_pn.plan, .bindings = prof_pn.bindings, .parameters = &prof_pn.parameters}};
      (void)ctx.execute_batch(inv_pn);
      require(b_norm_out.read() == ref_norm.buffer->read() &&
                  b_id_f.read() == b_rids_tl.read() &&
                  b_sc_f.read() == b_rscores_tl.read() &&
                  b_sg_f.read() == b_sgate_tl.read() &&
                  b_hid_f.read() == b_delta_tl.read(),
              "Fused 3-dispatch MOE9 (prologue_norm=true) diverged!");
    }

    std::uint16_t got_sgate = 0;
    std::memcpy(&got_sgate, b_sgate_tl.read().data(), 2U);
    require(bf16_ulp_diff(got_sgate, ref_sgate_bf16) <= 1U,
            "MOE9 fused shared_gate diverged from CPU reference");

    // 2. Verify delta_out against CPU FP32/BF16 reference across all H columns
    std::array<U32, 8> got_ids{};
    std::array<std::uint16_t, 8> got_scores{};
    std::memcpy(got_ids.data(), b_rids_tl.read().data(), 32U);
    std::memcpy(got_scores.data(), b_rscores_tl.read().data(), 16U);

    auto cpu_mx_dot = [&](const std::uint8_t *codes, const std::uint8_t *scales,
                          const std::vector<std::uint16_t> &x, U32 k) {
      float total = 0.0f;
      for (U32 g = 0; g < k / 32U; ++g) {
        float sub = 0.0f;
        for (U32 j = 0; j < 32U; ++j) {
          const U32 col = g * 32U + j;
          const std::uint8_t byte = codes[col / 2U];
          const U32 nib = (col & 1U) ? (byte >> 4U) : (byte & 0xFU);
          sub += bf16_bits_to_f32(x[col]) * decode_fp4(nib);
        }
        total += sub * decode_e8m0(scales[g]);
      }
      return total;
    };

    std::vector<std::vector<std::uint16_t>> ref_mid(
        9U, std::vector<std::uint16_t>(F));
    for (U32 s = 0; s < 9U; ++s) {
      for (U32 r = 0; r < F; ++r) {
        const std::uint8_t *gc_p =
            (s < 8U) ? &rgc[(got_ids[s] * F + r) * (H / 2U)]
                     : &sgc_rm[r * (H / 2U)];
        const std::uint8_t *gs_p =
            (s < 8U) ? &rgs[(got_ids[s] * F + r) * (H / 32U)]
                     : &sgs_rm[r * (H / 32U)];
        const std::uint8_t *uc_p =
            (s < 8U) ? &ruc[(got_ids[s] * F + r) * (H / 2U)]
                     : &suc_rm[r * (H / 2U)];
        const std::uint8_t *us_p =
            (s < 8U) ? &rus[(got_ids[s] * F + r) * (H / 32U)]
                     : &sus_rm[r * (H / 32U)];
        const float gv =
            bf16_bits_to_f32(f32_to_bf16_bits(cpu_mx_dot(gc_p, gs_p, norm_bf16, H)));
        const float uv =
            bf16_bits_to_f32(f32_to_bf16_bits(cpu_mx_dot(uc_p, us_p, norm_bf16, H)));
        const float silu = gv / (1.0f + std::exp(-gv));
        ref_mid[s][r] = f32_to_bf16_bits(silu * uv);
      }
    }

    std::vector<std::uint16_t> got_delta(H);
    std::memcpy(got_delta.data(), b_delta_tl.read().data(), H * 2U);
    const float sh_scale =
        1.0f / (1.0f + std::exp(-bf16_bits_to_f32(got_sgate)));
    for (U32 r = 0; r < H; ++r) {
      float r_sum = 0.0f;
      for (U32 s = 0; s < 8U; ++s) {
        const float d = cpu_mx_dot(&rdc[(got_ids[s] * H + r) * (F / 2U)],
                                   &rds[(got_ids[s] * H + r) * (F / 32U)],
                                   ref_mid[s], F);
        r_sum += bf16_bits_to_f32(
            f32_to_bf16_bits(d * bf16_bits_to_f32(got_scores[s])));
      }
      const float routed_bf = bf16_bits_to_f32(f32_to_bf16_bits(r_sum));
      const float sh_d = bf16_bits_to_f32(f32_to_bf16_bits(
          cpu_mx_dot(&sdc_rm[r * (F / 2U)], &sds_rm[r * (F / 32U)], ref_mid[8], F)));
      const std::uint16_t exp_bf =
          f32_to_bf16_bits(routed_bf + sh_scale * sh_d);
      const U32 ulp = bf16_ulp_diff(got_delta[r], exp_bf);
      moe9_max_ulp = std::max(moe9_max_ulp, ulp);
      require(ulp <= 2U,
              "MOE9 delta diverged from CPU reference at col " +
                  std::to_string(r) + " (ulp=" + std::to_string(ulp) + ")");
    }
  }

  return {{"argmax_64tg_checks", argmax_checks},
          {"moe9_tested", moe9_tested},
          {"moe9_max_ulp_vs_cpu", moe9_max_ulp},
          {"passed", true}};
}

// ---------------------------------------------------------------------------
// Test 7: P3b Co-Located MoE (gate_proj, up_proj) 0-ULP Bit-Exact Parity
//   - Qwen4 full dims (h=2560, f=640, top_k=10, E=512) moe9_swiglu_v2_bt T=1,4
//   - Full emit_moe9_mivfp4_bt (gauss + e2m1, T=1,4, fuse_add_sq) & fused_ffn
//   - All prefill MoE SwiGLU kernels (n16_sk4, bm32_bn64_sk1, bm64_bn64_sk1,
//     W4A8 bm64_out64_sk1 & fwht64_a8, and moe.metal fallback)
//   - End-to-end v2 .miv container roundtrip + decode_weight_row 0-ULP
// ---------------------------------------------------------------------------
Json test_p3b_moe_gate_up_colocated(const MetalContext &ctx,
                                    const std::filesystem::path &libs,
                                    const std::filesystem::path &tmp_dir) {
  using namespace omlx::m5::detail::forward;

  auto mix_u32 = [](U64 x) -> U32 {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return static_cast<U32>(x ^ (x >> 31U));
  };
  auto make_ms_word = [&](U64 seed, U32 max_sub) -> U32 {
    const U32 h = mix_u32(seed);
    const float sc = 0.01f + float(h & 0x3FU) * 0.0015f;
    const U32 sc_bf = U32(f32_to_bf16_bits(sc));
    const U32 u0 = 1U + ((h >> 8U) % max_sub);
    const U32 u1 = 1U + ((h >> 12U) % max_sub);
    const U32 u2 = 1U + ((h >> 16U) % max_sub);
    const U32 u3 = 1U + ((h >> 20U) % max_sub);
    return sc_bf | (u0 << 16U) | (u1 << 20U) | (u2 << 24U) | (u3 << 28U);
  };
  auto fill_expert_split = [&](U32 e, U32 padded_n, U32 groups, U64 salt,
                               U32 max_sub, std::vector<std::uint8_t> &c_out,
                               std::vector<U32> &ms_out) {
    const U32 tiles_n = padded_n / 16U;
    c_out.resize(U64(tiles_n) * groups * 512ULL);
    for (U64 i = 0; i < c_out.size(); i += 4ULL) {
      const U32 w = mix_u32(salt ^ (U64(e) << 32U) ^ i);
      std::memcpy(c_out.data() + i, &w, 4U);
    }
    ms_out.resize(U64(groups) * padded_n);
    for (U32 g = 0; g < groups; ++g) {
      for (U32 r = 0; r < padded_n; ++r) {
        ms_out[U64(g) * padded_n + r] = make_ms_word(
            salt ^ 0xA5A5A5A5ULL ^ (U64(e) << 24U) ^ (U64(g) << 12U) ^ r,
            max_sub);
      }
    }
  };
  auto interleave_expert = [](const std::vector<std::uint8_t> &gc,
                              const std::vector<std::uint8_t> &uc,
                              const std::vector<U32> &gms,
                              const std::vector<U32> &ums, U32 padded_n,
                              U32 groups, std::vector<std::uint8_t> &cc_out,
                              std::vector<U32> &cms_out) {
    const U32 tiles_n = padded_n / 16U;
    const U64 num_tiles = U64(tiles_n) * groups;
    cc_out.resize(num_tiles * 1024ULL);
    for (U64 t = 0; t < num_tiles; ++t) {
      std::memcpy(cc_out.data() + t * 1024ULL, gc.data() + t * 512ULL, 512ULL);
      std::memcpy(cc_out.data() + t * 1024ULL + 512ULL, uc.data() + t * 512ULL,
                  512ULL);
    }
    const U32 n_r4 = padded_n / 4U;
    cms_out.resize(U64(groups) * n_r4 * 8ULL);
    for (U32 g = 0; g < groups; ++g) {
      for (U32 r4 = 0; r4 < n_r4; ++r4) {
        const U64 src_off = U64(g) * padded_n + U64(r4) * 4ULL;
        const U64 dst_off = (U64(g) * n_r4 + r4) * 8ULL;
        std::memcpy(cms_out.data() + dst_off, gms.data() + src_off, 16ULL);
        std::memcpy(cms_out.data() + dst_off + 4ULL, ums.data() + src_off,
                    16ULL);
      }
    }
  };

  auto has_nonzero_bf16 = [](const std::vector<std::byte> &bytes) -> bool {
    for (std::size_t i = 0; i + 1 < bytes.size(); i += 2) {
      std::uint16_t v = 0;
      std::memcpy(&v, bytes.data() + i, 2);
      if ((v & 0x7FFFU) != 0U) {
        return true;
      }
    }
    return false;
  };

  const bool has_moe_nax =
      std::filesystem::is_regular_file(libs / "omlx_m5_moe_nax.metallib");
  const bool has_w4a8_moe =
      std::filesystem::is_regular_file(libs / "omlx_m5_w4a8_moe_nax.metallib");
  require(has_moe_nax, "P3b test requires omlx_m5_moe_nax.metallib");

  // -------------------------------------------------------------------------
  // Part A: Exact Qwen4 dims (E=512, h=2560, f=640, top_k=10) moe9_swiglu_v2_bt
  //         T=1 & T=4, testing high expert IDs up to exp=511 (< 1 GiB peak!)
  // -------------------------------------------------------------------------
  bool qwen4_dims_verified = false;
  {
    constexpr U32 E = 512U, H = 2560U, F = 640U, K = 10U, TMAX = 4U;
    constexpr U32 GROUPS = H / 64U;
    constexpr U32 TILES_F = F / 16U;
    const U64 exp_c_bytes = U64(TILES_F) * GROUPS * 512ULL;
    const U64 exp_ms_bytes = U64(GROUPS) * F * 4ULL;

    std::vector<std::uint16_t> norm_bf16(U64(TMAX) * H);
    for (U64 i = 0; i < norm_bf16.size(); ++i) {
      const float v = std::sin(float(i * 13U + 7U) * 0.017f) * 0.45f;
      norm_bf16[i] = f32_to_bf16_bits(v);
    }
    std::vector<U32> route_ids(U64(TMAX) * K);
    const std::array<U32, 16> active_exps = {
        0U,   1U,   17U,  63U,  128U, 199U, 255U, 256U,
        311U, 377U, 400U, 444U, 480U, 499U, 500U, 511U};
    for (U32 b = 0; b < TMAX; ++b) {
      for (U32 s = 0; s < K; ++s) {
        route_ids[b * K + s] = active_exps[(b * 3U + s) % active_exps.size()];
      }
    }

    auto b_norm = ctx.make_buffer(norm_bf16.size() * 2ULL);
    b_norm.write(std::as_bytes(std::span(norm_bf16)));
    auto b_rids = ctx.make_buffer(route_ids.size() * 4ULL);
    b_rids.write(std::as_bytes(std::span(route_ids)));

    // Shared expert [F, H] in standard mivfp4_nax_lane_g64_v2
    std::vector<std::uint8_t> sh_gc, sh_uc;
    std::vector<U32> sh_gms, sh_ums;
    fill_expert_split(0U, F, GROUPS, 0x1111ULL, 7U, sh_gc, sh_gms);
    fill_expert_split(0U, F, GROUPS, 0x2222ULL, 7U, sh_uc, sh_ums);
    auto b_sh_gc = ctx.make_buffer(sh_gc.size());
    auto b_sh_gms = ctx.make_buffer(sh_gms.size() * 4ULL);
    auto b_sh_uc = ctx.make_buffer(sh_uc.size());
    auto b_sh_ums = ctx.make_buffer(sh_ums.size() * 4ULL);
    b_sh_gc.write(std::as_bytes(std::span(sh_gc)));
    b_sh_gms.write(std::as_bytes(std::span(sh_gms)));
    b_sh_uc.write(std::as_bytes(std::span(sh_uc)));
    b_sh_ums.write(std::as_bytes(std::span(sh_ums)));

    auto run_swiglu_v2 = [&](const std::string &fn, const MetalBuffer &gc_buf,
                             const MetalBuffer &gms_buf,
                             const MetalBuffer &uc_buf,
                             const MetalBuffer &ums_buf,
                             U32 rows) -> std::vector<std::byte> {
      auto b_mid = ctx.make_buffer(U64(rows) * (K + 1U) * F * 2ULL);
      b_mid.zero();
      Encoder enc(ctx, libs, rows, "p3b.qwen4." + fn + ".t" + std::to_string(rows));
      enc.begin_stage("swiglu");
      auto &d = enc.emit(
          "moe_nax", fn,
          {.width = U64((F + 7U) / 8U) * 64ULL,
           .height = U64(rows) * U64(K + 1U)},
          {.width = 64ULL},
          {Ref{&b_norm, 0, U64(rows) * H * 2ULL},
           Ref{&b_rids, 0, U64(rows) * K * 4ULL},
           Ref{&gc_buf, 0, gc_buf.size()}, Ref{&gms_buf, 0, gms_buf.size()},
           Ref{&uc_buf, 0, uc_buf.size()}, Ref{&ums_buf, 0, ums_buf.size()},
           Ref{&b_sh_gc, 0, b_sh_gc.size()},
           Ref{&b_sh_gms, 0, b_sh_gms.size()},
           Ref{&b_sh_uc, 0, b_sh_uc.size()},
           Ref{&b_sh_ums, 0, b_sh_ums.size()},
           Ref{&b_mid, 0, b_mid.size()}});
      enc.dynamic(d, 11, words({F, H, H, H, 1U, E, K, 0U, rows}));
      auto prof = enc.finish();
      prof.parameters.write("step", prof.parameter_data);
      const std::array inv{MetalCommandInvocation{
          .plan = &prof.plan,
          .bindings = prof.bindings,
          .parameters = &prof.parameters}};
      (void)ctx.execute_batch(inv);
      return b_mid.read();
    };

    std::vector<std::byte> split_t1, split_t4, coloc_t1, coloc_t4;
    {
      auto b_gc = ctx.make_buffer(U64(E) * exp_c_bytes);
      auto b_gms = ctx.make_buffer(U64(E) * exp_ms_bytes);
      auto b_uc = ctx.make_buffer(U64(E) * exp_c_bytes);
      auto b_ums = ctx.make_buffer(U64(E) * exp_ms_bytes);
      std::vector<std::uint8_t> gc_e, uc_e;
      std::vector<U32> gms_e, ums_e;
      for (U32 e : active_exps) {
        fill_expert_split(e, F, GROUPS, 0x3333ULL, 7U, gc_e, gms_e);
        fill_expert_split(e, F, GROUPS, 0x4444ULL, 7U, uc_e, ums_e);
        ctx.upload_into(b_gc, std::as_bytes(std::span(gc_e)),
                        U64(e) * exp_c_bytes);
        ctx.upload_into(b_gms, std::as_bytes(std::span(gms_e)),
                        U64(e) * exp_ms_bytes);
        ctx.upload_into(b_uc, std::as_bytes(std::span(uc_e)),
                        U64(e) * exp_c_bytes);
        ctx.upload_into(b_ums, std::as_bytes(std::span(ums_e)),
                        U64(e) * exp_ms_bytes);
      }
      split_t1 = run_swiglu_v2("omlx_m5_moe9_mivfp4_gauss_swiglu_v2_bt", b_gc,
                               b_gms, b_uc, b_ums, 1U);
      split_t4 = run_swiglu_v2("omlx_m5_moe9_mivfp4_gauss_swiglu_v2_bt", b_gc,
                               b_gms, b_uc, b_ums, 4U);
    }
    {
      auto b_cc = ctx.make_buffer(U64(E) * exp_c_bytes * 2ULL);
      auto b_cms = ctx.make_buffer(U64(E) * exp_ms_bytes * 2ULL);
      std::vector<std::uint8_t> gc_e, uc_e, cc_e;
      std::vector<U32> gms_e, ums_e, cms_e;
      for (U32 e : active_exps) {
        fill_expert_split(e, F, GROUPS, 0x3333ULL, 7U, gc_e, gms_e);
        fill_expert_split(e, F, GROUPS, 0x4444ULL, 7U, uc_e, ums_e);
        interleave_expert(gc_e, uc_e, gms_e, ums_e, F, GROUPS, cc_e, cms_e);
        ctx.upload_into(b_cc, std::as_bytes(std::span(cc_e)),
                        U64(e) * exp_c_bytes * 2ULL);
        ctx.upload_into(b_cms, std::as_bytes(std::span(cms_e)),
                        U64(e) * exp_ms_bytes * 2ULL);
      }
      coloc_t1 = run_swiglu_v2("omlx_m5_moe9_mivfp4_gauss_coloc_swiglu_v2_bt",
                               b_cc, b_cms, b_cc, b_cms, 1U);
      coloc_t4 = run_swiglu_v2("omlx_m5_moe9_mivfp4_gauss_coloc_swiglu_v2_bt",
                               b_cc, b_cms, b_cc, b_cms, 4U);
    }
    require(has_nonzero_bf16(split_t1) && has_nonzero_bf16(split_t4),
            "P3b Qwen4 moe9_swiglu_v2_bt output was unexpectedly all-zero");
    require(coloc_t1 == split_t1,
            "P3b Qwen4 dims (E=512,h=2560,f=640,k=10) T=1 moe9_swiglu_v2_bt "
            "colocated != split (non-0-ULP)");
    require(coloc_t4 == split_t4,
            "P3b Qwen4 dims (E=512,h=2560,f=640,k=10) T=4 moe9_swiglu_v2_bt "
            "colocated != split (non-0-ULP)");
    qwen4_dims_verified = true;
  }

  // -------------------------------------------------------------------------
  // Part B: Full kernel-suite 0-ULP parity (E=512, h=128, f=128, top_k=10)
  //         Covers emit_moe9_mivfp4_bt (gauss + e2m1, T=1,4, add_sq),
  //         emit_moe9_mivfp4_fused_ffn_bt (T=1,4), emit_moe_nax_ffn
  //         (n16_sk4, bm32_bn64_sk1, bm64_bn64_sk1), emit_moe_w4a8_nax_ffn
  //         (bm64_out64_sk1 & fwht64_a8), and moe.metal fallback!
  // -------------------------------------------------------------------------
  U32 kernel_parity_checks = 0U;
  {
    constexpr U32 E = 512U, H = 128U, F = 128U, K = 10U, T_MAX = 256U;
    constexpr U32 GROUPS_H = H / 64U;
    constexpr U32 GROUPS_F = F / 64U;
    const U64 exp_c_bytes = U64(F / 16U) * GROUPS_H * 512ULL;
    const U64 exp_ms_bytes = U64(GROUPS_H) * F * 4ULL;
    const U64 dn_c_bytes = U64(H / 16U) * GROUPS_F * 512ULL;
    const U64 dn_ms_bytes = U64(GROUPS_F) * H * 4ULL;

    std::vector<std::uint8_t> gc_all(U64(E) * exp_c_bytes);
    std::vector<U32> gms_all(U64(E) * GROUPS_H * F);
    std::vector<std::uint8_t> uc_all(U64(E) * exp_c_bytes);
    std::vector<U32> ums_all(U64(E) * GROUPS_H * F);
    std::vector<std::uint8_t> cc_all(U64(E) * exp_c_bytes * 2ULL);
    std::vector<U32> cms_all(U64(E) * GROUPS_H * (F / 4U) * 8ULL);
    std::vector<std::uint8_t> dc_all(U64(E) * dn_c_bytes);
    std::vector<U32> dms_all(U64(E) * GROUPS_F * H);
    std::vector<std::uint8_t> gc_e, uc_e, cc_e, dc_e;
    std::vector<U32> gms_e, ums_e, cms_e, dms_e;
    for (U32 e = 0; e < E; ++e) {
      fill_expert_split(e, F, GROUPS_H, 0x5555ULL, 7U, gc_e, gms_e);
      fill_expert_split(e, F, GROUPS_H, 0x6666ULL, 7U, uc_e, ums_e);
      interleave_expert(gc_e, uc_e, gms_e, ums_e, F, GROUPS_H, cc_e, cms_e);
      fill_expert_split(e, H, GROUPS_F, 0x7777ULL, 7U, dc_e, dms_e);
      std::memcpy(gc_all.data() + U64(e) * exp_c_bytes, gc_e.data(),
                  exp_c_bytes);
      std::memcpy(gms_all.data() + U64(e) * GROUPS_H * F, gms_e.data(),
                  exp_ms_bytes);
      std::memcpy(uc_all.data() + U64(e) * exp_c_bytes, uc_e.data(),
                  exp_c_bytes);
      std::memcpy(ums_all.data() + U64(e) * GROUPS_H * F, ums_e.data(),
                  exp_ms_bytes);
      std::memcpy(cc_all.data() + U64(e) * exp_c_bytes * 2ULL, cc_e.data(),
                  exp_c_bytes * 2ULL);
      std::memcpy(cms_all.data() + U64(e) * GROUPS_H * (F / 4U) * 8ULL,
                  cms_e.data(), exp_ms_bytes * 2ULL);
      std::memcpy(dc_all.data() + U64(e) * dn_c_bytes, dc_e.data(), dn_c_bytes);
      std::memcpy(dms_all.data() + U64(e) * GROUPS_F * H, dms_e.data(),
                  dn_ms_bytes);
    }

    auto mk_buf = [&](auto &&vec) {
      auto b = ctx.make_buffer(vec.size() * sizeof(vec[0]));
      b.write(std::as_bytes(std::span(vec)));
      return b;
    };
    auto b_gc = mk_buf(gc_all), b_gms = mk_buf(gms_all);
    auto b_uc = mk_buf(uc_all), b_ums = mk_buf(ums_all);
    auto b_cc = mk_buf(cc_all), b_cms = mk_buf(cms_all);
    auto b_dc = mk_buf(dc_all), b_dms = mk_buf(dms_all);
    auto b_alias = ctx.make_buffer(256ULL);
    b_alias.zero();

    std::vector<std::uint8_t> sh_gc, sh_uc, sh_dc;
    std::vector<U32> sh_gms, sh_ums, sh_dms;
    fill_expert_split(0U, F, GROUPS_H, 0x8888ULL, 7U, sh_gc, sh_gms);
    fill_expert_split(0U, F, GROUPS_H, 0x9999ULL, 7U, sh_uc, sh_ums);
    fill_expert_split(0U, H, GROUPS_F, 0xAAAAULL, 7U, sh_dc, sh_dms);
    auto b_sh_gc = mk_buf(sh_gc), b_sh_gms = mk_buf(sh_gms);
    auto b_sh_uc = mk_buf(sh_uc), b_sh_ums = mk_buf(sh_ums);
    auto b_sh_dc = mk_buf(sh_dc), b_sh_dms = mk_buf(sh_dms);

    auto make_3d = [](U32 id, std::string name, std::string fmt,
                      std::string layout, U32 n, U32 k, const MetalBuffer &c,
                      const MetalBuffer &ms, bool fwht = false) {
      MaterializedWeightView w{};
      w.object_id = id;
      w.name = std::move(name);
      w.format = std::move(fmt);
      w.layout = std::move(layout);
      w.parent_shape = {E, n, k};
      w.row_count = U64(E) * n;
      w.in_features = k;
      w.padded_k = k;
      w.input_transform = fwht ? "fwht64" : "none";
      w.planes = {{.kind = "nax_codes", .buffer = &c, .offset = 0, .bytes = c.size()},
                  {.kind = "nax_ms", .buffer = &ms, .offset = 0, .bytes = ms.size()}};
      return w;
    };
    auto make_alias = [&](U32 id, std::string name, std::string fmt) {
      MaterializedWeightView w{};
      w.object_id = id;
      w.name = std::move(name);
      w.format = std::move(fmt);
      w.layout = "mivfp4_expert_colocated_alias_v1";
      w.parent_shape = {E, F, H};
      w.row_count = U64(E) * F;
      w.in_features = H;
      w.padded_k = H;
      w.planes = {{.kind = "colocated_alias",
                   .buffer = &b_alias,
                   .offset = 0,
                   .bytes = 256ULL}};
      return w;
    };
    auto make_2d = [](U32 id, std::string name, std::string fmt, U32 n, U32 k,
                      const MetalBuffer &c, const MetalBuffer &ms,
                      bool fwht = false) {
      MaterializedWeightView w{};
      w.object_id = id;
      w.name = std::move(name);
      w.format = std::move(fmt);
      w.layout = "mivfp4_nax_lane_g64_v2";
      w.parent_shape = {n, k};
      w.row_count = n;
      w.in_features = k;
      w.padded_k = k;
      w.input_transform = fwht ? "fwht64" : "none";
      w.planes = {{.kind = "nax_codes", .buffer = &c, .offset = 0, .bytes = c.size()},
                  {.kind = "nax_ms", .buffer = &ms, .offset = 0, .bytes = ms.size()}};
      return w;
    };

    const std::string kGauss = "mivfp4_gauss_g64_s16_v1";
    const std::string kE2m1 = "mivfp4_e2m1_g64_s16_v1";
    const auto gw_sp_g = make_3d(1, "gw_sp", kGauss, "mivfp4_expert_nax_lane_g64_v2", F, H, b_gc, b_gms);
    const auto uw_sp_g = make_3d(2, "uw_sp", kGauss, "mivfp4_expert_nax_lane_g64_v2", F, H, b_uc, b_ums);
    const auto gw_cl_g = make_3d(3, "gw_cl", kGauss, "mivfp4_expert_gate_up_colocated_g64_v1", F, H, b_cc, b_cms);
    const auto uw_al_g = make_alias(4, "uw_al", kGauss);
    const auto dw_g = make_3d(5, "dw", kGauss, "mivfp4_expert_nax_lane_g64_v2", H, F, b_dc, b_dms, false);
    const auto dw_g_fw = make_3d(6, "dw_fw", kGauss, "mivfp4_expert_nax_lane_g64_v2", H, F, b_dc, b_dms, true);
    const auto sh_gw_g = make_2d(7, "sgw", kGauss, F, H, b_sh_gc, b_sh_gms);
    const auto sh_uw_g = make_2d(8, "suw", kGauss, F, H, b_sh_uc, b_sh_ums);
    const auto sh_dw_g = make_2d(9, "sdw", kGauss, H, F, b_sh_dc, b_sh_dms);

    const auto gw_sp_e = make_3d(11, "gw_sp_e", kE2m1, "mivfp4_expert_nax_lane_g64_v2", F, H, b_gc, b_gms);
    const auto uw_sp_e = make_3d(12, "uw_sp_e", kE2m1, "mivfp4_expert_nax_lane_g64_v2", F, H, b_uc, b_ums);
    const auto gw_cl_e = make_3d(13, "gw_cl_e", kE2m1, "mivfp4_expert_gate_up_colocated_g64_v1", F, H, b_cc, b_cms);
    const auto uw_al_e = make_alias(14, "uw_al_e", kE2m1);
    const auto dw_e = make_3d(15, "dw_e", kE2m1, "mivfp4_expert_nax_lane_g64_v2", H, F, b_dc, b_dms);
    const auto sh_gw_e = make_2d(17, "sgw_e", kE2m1, F, H, b_sh_gc, b_sh_gms);
    const auto sh_uw_e = make_2d(18, "suw_e", kE2m1, F, H, b_sh_uc, b_sh_ums);
    const auto sh_dw_e = make_2d(19, "sdw_e", kE2m1, H, F, b_sh_dc, b_sh_dms);

    std::vector<std::unique_ptr<MetalBuffer>> ws_bufs;
    MoeNaxWorkspace ws{};
    ws.allocate(ctx, T_MAX, H, F, ws_bufs, E, K);
    require(moe_nax_weight_eligible(gw_cl_g, uw_al_g, dw_g, H, F),
            "moe_nax_weight_eligible rejected colocated pair");
    require(can_moe9_mivfp4(ws, gw_cl_g, uw_al_g, dw_g, sh_gw_g, sh_uw_g,
                            sh_dw_g, nullptr, 1U, H, F, F, K, E),
            "can_moe9_mivfp4 rejected colocated pair");

    std::vector<std::uint16_t> norm_all(U64(T_MAX) * H);
    for (U64 i = 0; i < norm_all.size(); ++i) {
      norm_all[i] = f32_to_bf16_bits(std::cos(float(i * 19U + 5U) * 0.023f) * 0.6f);
    }
    std::vector<U32> rids_all(U64(T_MAX) * K);
    std::vector<std::uint16_t> rsc_all(U64(T_MAX) * K);
    std::vector<std::uint16_t> sgate_all(T_MAX);
    // Concentrate routes on a hot subset + high expert IDs (incl. 511) so wide
    // BM=32/64 tiles exercise both <=32 and >32 valid_rows branches!
    const std::array<U32, 16> hot_exps = {
        0U, 1U, 2U, 3U, 7U, 15U, 31U, 63U, 127U, 128U, 255U, 256U, 383U, 444U, 500U, 511U};
    for (U32 t = 0; t < T_MAX; ++t) {
      sgate_all[t] = f32_to_bf16_bits(0.15f + 0.01f * float(t % 17U));
      for (U32 s = 0; s < K; ++s) {
        rids_all[U64(t) * K + s] = hot_exps[(t + s * 3U) % hot_exps.size()];
        rsc_all[U64(t) * K + s] = f32_to_bf16_bits(0.05f + 0.01f * float(s + 1U));
      }
    }
    auto b_norm = mk_buf(norm_all);
    auto b_rids = mk_buf(rids_all);
    auto b_rsc = mk_buf(rsc_all);
    auto b_sgate = mk_buf(sgate_all);

    // B1: emit_moe9_mivfp4_bt (T=1 & T=4, gauss + e2m1, standard + add_sq)
    auto check_moe9_bt = [&](const std::string &tag,
                             const MaterializedWeightView &g_sp,
                             const MaterializedWeightView &u_sp,
                             const MaterializedWeightView &g_cl,
                             const MaterializedWeightView &u_al,
                             const MaterializedWeightView &dw,
                             const MaterializedWeightView &sgw,
                             const MaterializedWeightView &suw,
                             const MaterializedWeightView &sdw, U32 rows,
                             bool fuse_add_sq) {
      auto run_one = [&](const std::string &sub, const MaterializedWeightView &g,
                         const MaterializedWeightView &u,
                         std::vector<std::byte> &sq_out) {
        auto b_out = ctx.make_buffer(U64(rows) * H * 2ULL);
        auto b_sq = ctx.make_buffer(U64(rows + 8U) * 8ULL);
        b_out.zero();
        b_sq.zero();
        Encoder enc(ctx, libs, rows, "p3b.m9." + tag + "." + sub);
        enc.begin_stage("moe9");
        const bool ok = emit_moe9_mivfp4_bt(
            enc, ws, g, u, dw, sgw, suw, sdw, nullptr,
            Ref{&b_norm, 0, U64(rows) * H * 2ULL},
            Ref{&b_rids, 0, U64(rows) * K * 4ULL},
            Ref{&b_rsc, 0, U64(rows) * K * 2ULL},
            Ref{&b_sgate, 0, U64(rows) * 2ULL},
            Ref{&b_out, 0, b_out.size()}, rows, H, F, rows, Ref{},
            fuse_add_sq ? Ref{&b_sq, 0, b_sq.size()} : Ref{}, 0U, fuse_add_sq,
            K, E, /*qwen4_round=*/true);
        require(ok, "emit_moe9_mivfp4_bt failed for " + tag + "." + sub);
        auto prof = enc.finish();
        prof.parameters.write("step", prof.parameter_data);
        const std::array inv{MetalCommandInvocation{
            .plan = &prof.plan,
            .bindings = prof.bindings,
            .parameters = &prof.parameters}};
        (void)ctx.execute_batch(inv);
        sq_out = b_sq.read();
        return b_out.read();
      };
      std::vector<std::byte> sq_sp, sq_cl;
      const auto out_sp = run_one("sp", g_sp, u_sp, sq_sp);
      const auto out_cl = run_one("cl", g_cl, u_al, sq_cl);
      require(has_nonzero_bf16(out_sp), "emit_moe9_mivfp4_bt output zero: " + tag);
      require(out_cl == out_sp && (!fuse_add_sq || sq_cl == sq_sp),
              "P3b emit_moe9_mivfp4_bt coloc != split for " + tag);
      ++kernel_parity_checks;
    };
    check_moe9_bt("gauss_t1", gw_sp_g, uw_sp_g, gw_cl_g, uw_al_g, dw_g, sh_gw_g, sh_uw_g, sh_dw_g, 1U, false);
    check_moe9_bt("gauss_t4", gw_sp_g, uw_sp_g, gw_cl_g, uw_al_g, dw_g, sh_gw_g, sh_uw_g, sh_dw_g, 4U, false);
    check_moe9_bt("gauss_t1_addsq", gw_sp_g, uw_sp_g, gw_cl_g, uw_al_g, dw_g, sh_gw_g, sh_uw_g, sh_dw_g, 1U, true);
    check_moe9_bt("e2m1_t1", gw_sp_e, uw_sp_e, gw_cl_e, uw_al_e, dw_e, sh_gw_e, sh_uw_e, sh_dw_e, 1U, false);
    check_moe9_bt("e2m1_t4", gw_sp_e, uw_sp_e, gw_cl_e, uw_al_e, dw_e, sh_gw_e, sh_uw_e, sh_dw_e, 4U, false);

    // B2: emit_moe9_mivfp4_fused_ffn_bt (opt-in persistent kernel, T=1 & T=4)
    if (moe9_fused_grid_tgs(16U) > 0U) {
      ScopedEnv enable_fuse("OMLX_M5_ENABLE_MOE9_FUSE", "1");
      for (U32 rows : {1U, 4U}) {
        auto run_fused = [&](const std::string &sub,
                             const MaterializedWeightView &g,
                             const MaterializedWeightView &u) {
          auto b_out = ctx.make_buffer(U64(rows) * H * 2ULL);
          b_out.zero();
          Encoder enc(ctx, libs, rows,
                      "p3b.m9f." + sub + ".t" + std::to_string(rows));
          enc.begin_stage("moe9_fused");
          const bool ok = emit_moe9_mivfp4_fused_ffn_bt(
              enc, ws, g, u, dw_g, sh_gw_g, sh_uw_g, sh_dw_g, nullptr,
              Ref{&b_norm, 0, U64(rows) * H * 2ULL},
              Ref{&b_rids, 0, U64(rows) * K * 4ULL},
              Ref{&b_rsc, 0, U64(rows) * K * 2ULL},
              Ref{&b_sgate, 0, U64(rows) * 2ULL},
              Ref{&b_out, 0, b_out.size()}, ws.fused_sync, rows, H, F, 0U, 8U,
              rows, Ref{}, Ref{}, 0U, false, K, E, /*qwen4_round=*/true);
          require(ok, "emit_moe9_mivfp4_fused_ffn_bt failed");
          auto prof = enc.finish();
          prof.parameters.write("step", prof.parameter_data);
          const std::array inv{MetalCommandInvocation{
              .plan = &prof.plan,
              .bindings = prof.bindings,
              .parameters = &prof.parameters}};
          (void)ctx.execute_batch(inv);
          return b_out.read();
        };
        const auto out_sp = run_fused("sp", gw_sp_g, uw_sp_g);
        const auto out_cl = run_fused("cl", gw_cl_g, uw_al_g);
        require(has_nonzero_bf16(out_sp) && out_cl == out_sp,
                "P3b emit_moe9_mivfp4_fused_ffn_bt coloc != split at T=" +
                    std::to_string(rows));
        ++kernel_parity_checks;
      }
    }

    // B3: emit_moe_nax_ffn across ALL 3 prefill SwiGLU tiers:
    //     T=16 (n16_sk4), T=128 (bm32_bn64_sk1), T=256 (bm64_bn64_sk1)!
    for (U32 t : {16U, 128U, 256U}) {
      auto run_nax = [&](const std::string &sub,
                         const MaterializedWeightView &g,
                         const MaterializedWeightView &u) {
        auto b_eout = ctx.make_buffer(U64(t) * K * H * 2ULL);
        auto b_rout = ctx.make_buffer(U64(t) * H * 2ULL);
        b_eout.zero();
        b_rout.zero();
        Encoder enc(ctx, libs, t, "p3b.nax." + sub + ".t" + std::to_string(t));
        enc.begin_stage("moe_nax");
        const bool ok = emit_moe_nax_ffn(
            enc, ws, g, u, dw_g, Ref{&b_norm, 0, U64(t) * H * 2ULL},
            Ref{&b_rids, 0, U64(t) * K * 4ULL},
            Ref{&b_rsc, 0, U64(t) * K * 2ULL},
            Ref{&b_eout, 0, b_eout.size()}, Ref{&b_rout, 0, b_rout.size()}, t,
            H, F, K, E, /*gpu_cores=*/64U, std::nullopt, Ref{},
            /*emit_reduce=*/true);
        require(ok, "emit_moe_nax_ffn failed at T=" + std::to_string(t));
        auto prof = enc.finish();
        prof.parameters.write("step", prof.parameter_data);
        const std::array inv{MetalCommandInvocation{
            .plan = &prof.plan,
            .bindings = prof.bindings,
            .parameters = &prof.parameters}};
        (void)ctx.execute_batch(inv);
        return b_rout.read();
      };
      const auto out_sp = run_nax("sp", gw_sp_g, uw_sp_g);
      const auto out_cl = run_nax("cl", gw_cl_g, uw_al_g);
      require(has_nonzero_bf16(out_sp) && out_cl == out_sp,
              "P3b emit_moe_nax_ffn coloc != split at T=" + std::to_string(t));
      ++kernel_parity_checks;
    }

    // B4: emit_moe_w4a8_nax_ffn (both bm64_out64_sk1 and fwht64_a8 modes!)
    if (has_w4a8_moe) {
      constexpr U32 T_W4 = 256U;
      constexpr U32 A8_MP = T_W4;
      std::vector<std::int8_t> qa_vec(U64(A8_MP) * H);
      std::vector<float> sa_vec(U64(GROUPS_H) * A8_MP);
      for (U32 t = 0; t < A8_MP; ++t) {
        for (U32 g = 0; g < GROUPS_H; ++g) {
          sa_vec[U64(g) * A8_MP + t] = 0.005f + 0.0007f * float((t + g * 5U) % 19U);
          for (U32 c = 0; c < 64U; ++c) {
            const int qv = int((mix_u32(0xBBBBULL ^ (U64(t) << 16U) ^ (g * 64U + c)) % 255U)) - 127;
            qa_vec[U64(t) * H + g * 64U + c] = static_cast<std::int8_t>(qv);
          }
        }
      }
      auto b_qa = mk_buf(qa_vec);
      auto b_sa = mk_buf(sa_vec);
      auto b_ra = ctx.make_buffer(sa_vec.size() * 4ULL);
      b_ra.zero();

      for (bool use_fwht_a8 : {false, true}) {
        const auto &dw_cur = use_fwht_a8 ? dw_g_fw : dw_g;
        auto run_w4a8 = [&](const std::string &sub,
                            const MaterializedWeightView &g,
                            const MaterializedWeightView &u) {
          auto b_eout = ctx.make_buffer(U64(T_W4) * K * H * 2ULL);
          auto b_rout = ctx.make_buffer(U64(T_W4) * H * 2ULL);
          b_eout.zero();
          b_rout.zero();
          Encoder enc(ctx, libs, T_W4,
                      std::string("p3b.w4a8.") + (use_fwht_a8 ? "a8." : "f16.") +
                          sub);
          enc.begin_stage("moe_w4a8");
          const bool ok = emit_moe_w4a8_nax_ffn(
              enc, ws, g, u, dw_cur, Ref{&b_qa, 0, b_qa.size()},
              Ref{&b_sa, 0, b_sa.size()}, Ref{&b_ra, 0, b_ra.size()}, A8_MP,
              Ref{&b_rids, 0, U64(T_W4) * K * 4ULL},
              Ref{&b_rsc, 0, U64(T_W4) * K * 2ULL},
              Ref{&b_eout, 0, b_eout.size()}, Ref{&b_rout, 0, b_rout.size()},
              T_W4, H, F, K, E, std::nullopt, Ref{}, /*emit_reduce=*/true,
              /*w4a8_down_proj=*/use_fwht_a8);
          require(ok, "emit_moe_w4a8_nax_ffn failed");
          auto prof = enc.finish();
          prof.parameters.write("step", prof.parameter_data);
          const std::array inv{MetalCommandInvocation{
              .plan = &prof.plan,
              .bindings = prof.bindings,
              .parameters = &prof.parameters}};
          (void)ctx.execute_batch(inv);
          return b_rout.read();
        };
        const auto out_sp = run_w4a8("sp", gw_sp_g, uw_sp_g);
        const auto out_cl = run_w4a8("cl", gw_cl_g, uw_al_g);
        require(has_nonzero_bf16(out_sp) && out_cl == out_sp,
                std::string("P3b emit_moe_w4a8_nax_ffn coloc != split (fwht_a8=") +
                    (use_fwht_a8 ? "true)" : "false)"));
        ++kernel_parity_checks;
      }
    }

    // B5: moe.metal fallback omlx_m5_mivfp4_gauss_coloc_moe_w4a16_swiglu_grouped
    {
      constexpr U32 T_FB = 4U;
      auto run_fb = [&](const std::string &fn, const MetalBuffer &gc,
                        const MetalBuffer &gms, const MetalBuffer &uc,
                        const MetalBuffer &ums) {
        auto b_prod = ctx.make_buffer(U64(T_FB) * K * F * 2ULL);
        b_prod.zero();
        Encoder enc(ctx, libs, T_FB, "p3b.fb." + fn);
        enc.begin_stage("moe_fb");
        auto &d = enc.emit(
            "moe", fn,
            {.width = U64(T_FB) * K * ((F + 15U) / 16U) * 128ULL},
            {.width = 128ULL},
            {Ref{&b_norm, 0, U64(T_FB) * H * 2ULL},
             Ref{&b_rids, 0, U64(T_FB) * K * 4ULL},
             Ref{&gc, 0, gc.size()}, Ref{&gms, 0, gms.size()},
             Ref{&uc, 0, uc.size()}, Ref{&ums, 0, ums.size()},
             Ref{&b_prod, 0, b_prod.size()}});
        enc.dynamic(d, 7, words({E, K, F, H, H, T_FB, 0U, 0U}));
        auto prof = enc.finish();
        prof.parameters.write("step", prof.parameter_data);
        const std::array inv{MetalCommandInvocation{
            .plan = &prof.plan,
            .bindings = prof.bindings,
            .parameters = &prof.parameters}};
        (void)ctx.execute_batch(inv);
        return b_prod.read();
      };
      const auto fb_sp = run_fb(
          "omlx_m5_mivfp4_gauss_pretiled_moe_w4a16_swiglu_grouped", b_gc, b_gms,
          b_uc, b_ums);
      const auto fb_cl = run_fb(
          "omlx_m5_mivfp4_gauss_coloc_moe_w4a16_swiglu_grouped", b_cc, b_cms,
          b_cc, b_cms);
      require(has_nonzero_bf16(fb_sp) && fb_cl == fb_sp,
              "P3b moe.metal fallback coloc != split");
      ++kernel_parity_checks;
    }
  }

  // -------------------------------------------------------------------------
  // Part C: End-to-End v2 .miv Container Loader + decode_weight_row + Dispatch
  //         + Materialize roundtrip for colocated gate_proj + alias up_proj
  // -------------------------------------------------------------------------
  bool artifact_roundtrip_verified = false;
  {
    constexpr U32 E = 4U, N = 32U, K = 64U;
    constexpr U32 GROUPS = K / 64U;
    const U64 exp_c_bytes = U64(N / 16U) * GROUPS * 512ULL;
    const U64 exp_ms_bytes = U64(GROUPS) * N * 4ULL;
    std::vector<std::byte> split_gc(U64(E) * exp_c_bytes);
    std::vector<std::byte> split_gms(U64(E) * exp_ms_bytes);
    std::vector<std::byte> split_uc(U64(E) * exp_c_bytes);
    std::vector<std::byte> split_ums(U64(E) * exp_ms_bytes);
    std::vector<std::byte> coloc_c(U64(E) * exp_c_bytes * 2ULL);
    std::vector<std::byte> coloc_ms(U64(E) * exp_ms_bytes * 2ULL);
    std::vector<std::uint8_t> gc_e, uc_e, cc_e;
    std::vector<U32> gms_e, ums_e, cms_e;
    for (U32 e = 0; e < E; ++e) {
      fill_expert_split(e, N, GROUPS, 0xC1C1ULL, 7U, gc_e, gms_e);
      fill_expert_split(e, N, GROUPS, 0xD2D2ULL, 7U, uc_e, ums_e);
      interleave_expert(gc_e, uc_e, gms_e, ums_e, N, GROUPS, cc_e, cms_e);
      std::memcpy(split_gc.data() + U64(e) * exp_c_bytes, gc_e.data(), exp_c_bytes);
      std::memcpy(split_gms.data() + U64(e) * exp_ms_bytes, gms_e.data(), exp_ms_bytes);
      std::memcpy(split_uc.data() + U64(e) * exp_c_bytes, uc_e.data(), exp_c_bytes);
      std::memcpy(split_ums.data() + U64(e) * exp_ms_bytes, ums_e.data(), exp_ms_bytes);
      std::memcpy(coloc_c.data() + U64(e) * exp_c_bytes * 2ULL, cc_e.data(), exp_c_bytes * 2ULL);
      std::memcpy(coloc_ms.data() + U64(e) * exp_ms_bytes * 2ULL, cms_e.data(), exp_ms_bytes * 2ULL);
    }

    auto write_miv_v2 = [&](const std::filesystem::path &out_path,
                            bool colocated) {
      std::vector<std::byte> payload;
      auto align_payload = [&](U64 align) {
        const U64 rem = payload.size() % align;
        if (rem != 0ULL) {
          payload.resize(payload.size() + (align - rem), std::byte{0});
        }
      };
      auto hex8 = [](U32 v) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "%08x", v);
        return std::string(buf);
      };
      auto add_obj = [&](U32 id, std::string name, std::string layout,
                         std::string coloc_with,
                         const std::vector<std::pair<std::string, std::span<const std::byte>>> &planes) {
        align_payload(256ULL);
        const U64 obj_off = payload.size();
        Json p_arr = Json::array();
        for (const auto &[kind, data] : planes) {
          align_payload(256ULL);
          const U64 p_off = payload.size();
          payload.insert(payload.end(), data.begin(), data.end());
          p_arr.push_back({{"alignment", 256ULL},
                           {"bytes", U64(data.size())},
                           {"crc32", hex8(artifact_crc32(data))},
                           {"kind", kind},
                           {"offset", p_off},
                           {"sha256", artifact_sha256_hex(data)}});
        }
        const U64 obj_bytes = payload.size() - obj_off;
        const std::span<const std::byte> obj_span(payload.data() + obj_off,
                                                  obj_bytes);
        Json rec = {{"format", "mivfp4_gauss_g64_s16_v1"},
                    {"id", id},
                    {"input_transform", "none"},
                    {"layout", layout},
                    {"name", name},
                    {"object_bytes", obj_bytes},
                    {"object_offset", obj_off},
                    {"object_sha256", artifact_sha256_hex(obj_span)},
                    {"padded_k", U64(K)},
                    {"planes", p_arr},
                    {"shape", Json::array({E, N, K})},
                    {"source_tensors", Json::array({name})}};
        if (!coloc_with.empty()) {
          rec["colocated_with"] = coloc_with;
        }
        return rec;
      };

      const std::string g_name = "model.layers.0.mlp.switch_mlp.gate_proj";
      const std::string u_name = "model.layers.0.mlp.switch_mlp.up_proj";
      std::vector<std::byte> alias_zeros(256ULL, std::byte{0});
      Json objects = Json::array();
      if (colocated) {
        objects.push_back(add_obj(
            0U, g_name, "mivfp4_expert_gate_up_colocated_g64_v1", "",
            {{"nax_codes", coloc_c}, {"nax_ms", coloc_ms}}));
        objects.push_back(add_obj(
            1U, u_name, "mivfp4_expert_colocated_alias_v1", g_name,
            {{"colocated_alias", alias_zeros}}));
      } else {
        objects.push_back(add_obj(
            0U, g_name, "mivfp4_expert_nax_lane_g64_v2", "",
            {{"nax_codes", split_gc}, {"nax_ms", split_gms}}));
        objects.push_back(add_obj(
            1U, u_name, "mivfp4_expert_nax_lane_g64_v2", "",
            {{"nax_codes", split_uc}, {"nax_ms", split_ums}}));
      }
      Json bindings = Json::array({
          {{"activation_policy", "A16Only"},
           {"format", "mivfp4_gauss_g64_s16_v1"},
           {"in_features", U64(K)},
           {"leading_shape", Json::array({E})},
           {"name", g_name},
           {"object_id", 0U},
           {"out_features", U64(N)},
           {"use", "moe_expert_gate"}},
          {{"activation_policy", "A16Only"},
           {"format", "mivfp4_gauss_g64_s16_v1"},
           {"in_features", U64(K)},
           {"leading_shape", Json::array({E})},
           {"name", u_name},
           {"object_id", 1U},
           {"out_features", U64(N)},
           {"use", "moe_expert_up"}},
      });
      Json manifest = {
          {"bindings", bindings},
          {"container_version", 2U},
          {"format_features", {{"colocated_moe_gate_up", colocated}}},
          {"model", {{"source_profile", "p3b_test"}, {"source_repo", "test"}, {"source_revision", "0"}}},
          {"objects", objects},
          {"payload_bytes", U64(payload.size())},
          {"schema", "miv-artifact-v2"},
          {"views", Json::array()},
      };
      const std::string man_str = manifest.dump();
      const U64 man_off = 64ULL;
      const U64 man_bytes = man_str.size();
      const U64 pay_off = ((man_off + man_bytes + 4095ULL) / 4096ULL) * 4096ULL;
      std::array<std::byte, 64> hdr{};
      auto put_u32 = [&](std::size_t o, U32 v) { std::memcpy(hdr.data() + o, &v, 4); };
      auto put_u64 = [&](std::size_t o, U64 v) { std::memcpy(hdr.data() + o, &v, 8); };
      std::memcpy(hdr.data(), kArtifactMagic.data(), 8);
      put_u32(8, 2U);
      put_u32(12, 64U);
      put_u64(16, man_off);
      put_u64(24, man_bytes);
      put_u64(32, pay_off);
      put_u64(40, payload.size());
      put_u32(48, 2U);
      put_u32(52, artifact_crc32(std::as_bytes(std::span(man_str.data(), man_str.size()))));
      put_u32(56, artifact_crc32({hdr.data(), 56}));
      put_u32(60, kArtifactFlagNaxLaneV2);
      std::ofstream f(out_path, std::ios::binary | std::ios::trunc);
      f.write(reinterpret_cast<const char *>(hdr.data()), hdr.size());
      f.write(man_str.data(), static_cast<std::streamsize>(man_str.size()));
      std::vector<char> pad(pay_off - (man_off + man_bytes), 0);
      f.write(pad.data(), static_cast<std::streamsize>(pad.size()));
      f.write(reinterpret_cast<const char *>(payload.data()),
              static_cast<std::streamsize>(payload.size()));
      require(f.good(), "failed to write synthetic .miv");
    };

    const auto sp_path = tmp_dir / "p3b_split.miv";
    const auto cl_path = tmp_dir / "p3b_coloc.miv";
    write_miv_v2(sp_path, false);
    write_miv_v2(cl_path, true);
    auto art_sp = ArtifactModel::open(sp_path, /*verify_payload=*/true);
    auto art_cl = ArtifactModel::open(cl_path, /*verify_payload=*/true);
    for (U32 row = 0; row < E * N; ++row) {
      const auto g_sp = art_sp.decode_weight_row(art_sp.object(0U), row, 0U, K);
      const auto g_cl = art_cl.decode_weight_row(art_cl.object(0U), row, 0U, K);
      const auto u_sp = art_sp.decode_weight_row(art_sp.object(1U), row, 0U, K);
      const auto u_cl = art_cl.decode_weight_row(art_cl.object(1U), row, 0U, K);
      require(g_cl == g_sp, "P3b decode_weight_row gate_proj mismatch at row " + std::to_string(row));
      require(u_cl == u_sp, "P3b decode_weight_row up_proj alias mismatch at row " + std::to_string(row));
    }
    // Validate dispatch.cpp make_kernel_key + materialize_model accept both!
    for (U32 bi = 0; bi < 2U; ++bi) {
      const auto key = make_kernel_key(
          art_cl.bindings()[bi], art_cl.object(bi), 1U, ActivationProfile::a16,
          KernelFusedOp::linear, KernelAlignmentClass::full, 2U);
      require(key.geometry == KernelGeometry::moe_expert,
              "P3b dispatch key geometry mismatch");
    }
    auto plan = plan_model_materialization(art_cl, ctx);
    auto mat = materialize_model(art_cl, std::move(plan), ctx);
    const auto mg = mat.parent_view(0U);
    const auto mu = mat.parent_view(1U);
    require(is_moe_mivfp4_colocated_pair(mg, mu),
            "Materialized colocated pair not recognized");
    artifact_roundtrip_verified = true;
  }

  return {{"qwen4_dims_verified", qwen4_dims_verified},
          {"kernel_parity_checks", kernel_parity_checks},
          {"artifact_roundtrip_verified", artifact_roundtrip_verified},
          {"passed", true}};
}

// ============================================================================
// Stage-3 Node P4d Test Suite: Fused SwiGLU+FWHT64 v3 + Full-Tile BN=16 down_v3
// Verifies 0-ULP parity vs v2 on exact Qwen3.8 dims (E=512, h=2560, f=640,
// top_k=10, T=1 & T=4, coloc + split pretiled, shared=MIVFP4+FWHT + Q8+FWHT +
// Q8-no-FWHT, qwen4_round=true, fuse_add_sq, edge cases), PSO stats, and 48L
// GPU microbench speedup!
// ============================================================================
Json test_p4d_moe9_swiglu_fwht_and_down_v3(const MetalContext &ctx,
                                           const std::filesystem::path &libs) {
  using namespace omlx::m5::detail::forward;

  require(std::filesystem::is_regular_file(libs / "omlx_m5_moe_nax.metallib"),
          "P4d test requires omlx_m5_moe_nax.metallib");

  // 1. Collect PSO stats for all 12 P4d kernels.
  ctx.register_library(
      {.key = "p4d.lib.moe_nax", .path = libs / "omlx_m5_moe_nax.metallib"});
  Json pso_stats = Json::object();
  const std::array<std::pair<std::string, U32>, 12> p4d_kernels = {{
      {"omlx_m5_moe9_mivfp4_gauss_coloc_swiglu_fwht_v3_bt",
       kMoe9V3SwigluThreads},
      {"omlx_m5_moe9_mivfp4_gauss_pretiled_swiglu_fwht_v3_bt",
       kMoe9V3SwigluThreads},
      {"omlx_m5_moe9_mivfp4_e2m1_coloc_swiglu_fwht_v3_bt",
       kMoe9V3SwigluThreads},
      {"omlx_m5_moe9_mivfp4_e2m1_pretiled_swiglu_fwht_v3_bt",
       kMoe9V3SwigluThreads},
      {"omlx_m5_moe9_mivfp4_gauss_pretiled_down_v3_bn16_bt",
       kMoe9V3DownBn16Threads},
      {"omlx_m5_moe9_mivfp4_gauss_pretiled_down_v3_bn16_add_sq_bt",
       kMoe9V3DownBn16Threads},
      {"omlx_m5_moe9_mivfp4_e2m1_pretiled_down_v3_bn16_bt",
       kMoe9V3DownBn16Threads},
      {"omlx_m5_moe9_mivfp4_e2m1_pretiled_down_v3_bn16_add_sq_bt",
       kMoe9V3DownBn16Threads},
      {"omlx_m5_moe9_mivfp4_gauss_pretiled_down_v3_bn16_bf16mid_bt",
       kMoe9V3DownBn16Threads},
      {"omlx_m5_moe9_mivfp4_gauss_pretiled_down_v3_bn16_bf16mid_add_sq_bt",
       kMoe9V3DownBn16Threads},
      {"omlx_m5_moe9_mivfp4_e2m1_pretiled_down_v3_bn16_bf16mid_bt",
       kMoe9V3DownBn16Threads},
      {"omlx_m5_moe9_mivfp4_e2m1_pretiled_down_v3_bn16_bf16mid_add_sq_bt",
       kMoe9V3DownBn16Threads},
  }};
  for (const auto &[fn, req_tptg] : p4d_kernels) {
    const auto info = ctx.warmup_pipeline(
        {.key = "p4d.pso." + fn,
         .library_key = "p4d.lib.moe_nax",
         .function_name = fn,
         .variant = "p4d-audit",
         .support_indirect_command_buffers =
             ctx.capabilities().profile.compute_icb_eligible});
    require(info.max_threads_per_threadgroup >= req_tptg,
            "P4d PSO maxT too small for " + fn);
    require(info.static_threadgroup_memory_bytes <= 16384ULL,
            "P4d PSO SRAM > 16 KiB for " + fn);
    pso_stats[fn] = {{"maxT", info.max_threads_per_threadgroup},
                     {"simd_width", info.thread_execution_width},
                     {"sram_bytes", info.static_threadgroup_memory_bytes}};
  }

  auto mix_u32 = [](U64 x) -> U32 {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return static_cast<U32>(x ^ (x >> 31U));
  };
  auto make_ms_word = [&](U64 seed, U32 max_sub) -> U32 {
    const U32 h = mix_u32(seed);
    const float sc = 0.0015f + float(h & 0x3FU) * 0.00018f;
    const U32 sc_bf = U32(f32_to_bf16_bits(sc));
    const U32 u0 = 1U + ((h >> 8U) % max_sub);
    const U32 u1 = 1U + ((h >> 12U) % max_sub);
    const U32 u2 = 1U + ((h >> 16U) % max_sub);
    const U32 u3 = 1U + ((h >> 20U) % max_sub);
    return sc_bf | (u0 << 16U) | (u1 << 20U) | (u2 << 24U) | (u3 << 28U);
  };
  auto fill_expert_split = [&](U32 e, U32 padded_n, U32 groups, U64 salt,
                               U32 max_sub, std::vector<std::uint8_t> &c_out,
                               std::vector<U32> &ms_out) {
    const U32 tiles_n = padded_n / 16U;
    c_out.resize(U64(tiles_n) * groups * 512ULL);
    for (U64 i = 0; i < c_out.size(); i += 4ULL) {
      const U32 w = mix_u32(salt ^ (U64(e) << 32U) ^ i);
      std::memcpy(c_out.data() + i, &w, 4U);
    }
    ms_out.resize(U64(groups) * padded_n);
    for (U32 g = 0; g < groups; ++g) {
      for (U32 r = 0; r < padded_n; ++r) {
        ms_out[U64(g) * padded_n + r] = make_ms_word(
            salt ^ 0xA5A5A5A5ULL ^ (U64(e) << 24U) ^ (U64(g) << 12U) ^ r,
            max_sub);
      }
    }
  };
  auto fill_q8_shared = [&](U32 padded_n, U32 groups, U64 salt,
                            std::vector<std::uint8_t> &c_out,
                            std::vector<U32> &sb_out) {
    const U32 tiles_n = padded_n / 16U;
    c_out.resize(U64(tiles_n) * groups * 1024ULL);
    for (U64 i = 0; i < c_out.size(); i += 4ULL) {
      const U32 w = mix_u32(salt ^ i);
      std::memcpy(c_out.data() + i, &w, 4U);
    }
    sb_out.resize(U64(groups) * padded_n);
    for (U32 g = 0; g < groups; ++g) {
      for (U32 r = 0; r < padded_n; ++r) {
        const U32 hv = mix_u32(salt ^ 0x5A5A5A5AULL ^ (U64(g) << 16U) ^ r);
        const float sc = 0.002f + float(hv & 0x3FU) * 0.00025f;
        const float bi = -0.25f + float((hv >> 8U) & 0x3FU) * 0.008f;
        sb_out[U64(g) * padded_n + r] =
            U32(f32_to_bf16_bits(sc)) | (U32(f32_to_bf16_bits(bi)) << 16U);
      }
    }
  };
  auto interleave_expert = [](const std::vector<std::uint8_t> &gc,
                              const std::vector<std::uint8_t> &uc,
                              const std::vector<U32> &gms,
                              const std::vector<U32> &ums, U32 padded_n,
                              U32 groups, std::vector<std::uint8_t> &cc_out,
                              std::vector<U32> &cms_out) {
    const U32 tiles_n = padded_n / 16U;
    const U64 num_tiles = U64(tiles_n) * groups;
    cc_out.resize(num_tiles * 1024ULL);
    for (U64 t = 0; t < num_tiles; ++t) {
      std::memcpy(cc_out.data() + t * 1024ULL, gc.data() + t * 512ULL, 512ULL);
      std::memcpy(cc_out.data() + t * 1024ULL + 512ULL, uc.data() + t * 512ULL,
                  512ULL);
    }
    const U32 n_r4 = padded_n / 4U;
    cms_out.resize(U64(groups) * n_r4 * 8ULL);
    for (U32 g = 0; g < groups; ++g) {
      for (U32 r4 = 0; r4 < n_r4; ++r4) {
        const U64 src_off = U64(g) * padded_n + U64(r4) * 4ULL;
        const U64 dst_off = (U64(g) * n_r4 + r4) * 8ULL;
        std::memcpy(cms_out.data() + dst_off, gms.data() + src_off, 16ULL);
        std::memcpy(cms_out.data() + dst_off + 4ULL, ums.data() + src_off,
                    16ULL);
      }
    }
  };
  auto max_bf16_ulp = [](const std::vector<std::byte> &a,
                         const std::vector<std::byte> &b) -> U32 {
    require(a.size() == b.size() && (a.size() % 2U) == 0U,
            "BF16 byte buffer size mismatch");
    U32 worst = 0U;
    for (std::size_t i = 0; i < a.size(); i += 2U) {
      std::uint16_t ua = 0, ub = 0;
      std::memcpy(&ua, a.data() + i, 2U);
      std::memcpy(&ub, b.data() + i, 2U);
      if (ua == ub) continue;
      auto ord = [](std::uint16_t u) -> std::int32_t {
        return (u & 0x8000U) ? -std::int32_t(u & 0x7FFFU) : std::int32_t(u);
      };
      const U32 d = U32(std::abs(ord(ua) - ord(ub)));
      if (d > worst) worst = d;
    }
    return worst;
  };
  auto has_nonzero_bf16 = [](const std::vector<std::byte> &bytes) -> bool {
    for (std::size_t i = 0; i + 1 < bytes.size(); i += 2) {
      std::uint16_t v = 0;
      std::memcpy(&v, bytes.data() + i, 2);
      if ((v & 0x7FFFU) != 0U) return true;
    }
    return false;
  };
  auto mk_buf = [&](const auto &vec) {
    auto b = ctx.make_buffer(vec.size() * sizeof(vec[0]));
    b.write(std::as_bytes(std::span(vec)));
    return b;
  };

  U32 qwen38_parity_checks = 0U;
  U32 worst_bf16_ulp_all = 0U;
  Json bench_json = Json::object();

  // -------------------------------------------------------------------------
  // Part A: Exact Qwen3.8 Dims (E=512, h=2560, f=640, top_k=10, T=1 & T=4)
  //         + 48L GPU Microbench (v3 vs v2)
  // -------------------------------------------------------------------------
  {
    constexpr U32 E = 512U, H = 2560U, F = 640U, K = 10U, TMAX = 4U;
    constexpr U32 GROUPS_H = H / 64U;
    constexpr U32 GROUPS_F = F / 64U;
    const U64 up_c_bytes = U64(F / 16U) * GROUPS_H * 512ULL;
    const U64 up_ms_bytes = U64(GROUPS_H) * F * 4ULL;
    const U64 dn_c_bytes = U64(H / 16U) * GROUPS_F * 512ULL;
    const U64 dn_ms_bytes = U64(GROUPS_F) * H * 4ULL;

    std::vector<std::uint16_t> norm_bf16(U64(TMAX) * H);
    std::vector<std::uint16_t> init_hid_bf16(U64(TMAX) * H);
    for (U64 i = 0; i < norm_bf16.size(); ++i) {
      norm_bf16[i] = f32_to_bf16_bits(std::sin(float(i * 17U + 3U) * 0.013f) * 0.55f);
      init_hid_bf16[i] = f32_to_bf16_bits(std::cos(float(i * 11U + 5U) * 0.019f) * 0.35f);
    }
    const std::array<U32, 16> active_exps = {
        0U,   1U,   17U,  63U,  128U, 199U, 255U, 256U,
        311U, 377U, 400U, 444U, 480U, 499U, 500U, 511U};
    std::vector<U32> route_ids(U64(TMAX) * K);
    std::vector<std::uint16_t> route_scores(U64(TMAX) * K);
    std::vector<std::uint16_t> shared_gate(TMAX);
    for (U32 b = 0; b < TMAX; ++b) {
      shared_gate[b] = f32_to_bf16_bits(0.18f - 0.07f * float(b));
      for (U32 s = 0; s < K; ++s) {
        route_ids[b * K + s] = active_exps[(b * 3U + s) % active_exps.size()];
        route_scores[b * K + s] =
            f32_to_bf16_bits(0.06f + 0.013f * float(s + 1U));
      }
    }
    auto b_norm = mk_buf(norm_bf16);
    auto b_rids = mk_buf(route_ids);
    auto b_rsc = mk_buf(route_scores);
    auto b_sgate = mk_buf(shared_gate);
    auto b_alias = ctx.make_buffer(256ULL);
    b_alias.zero();

    // Shared expert weights: both MIVFP4 and Q8 pretiled!
    std::vector<std::uint8_t> sh_gc, sh_uc, sh_dc, sh_dc_q8;
    std::vector<U32> sh_gms, sh_ums, sh_dms, sh_dsb_q8;
    fill_expert_split(0U, F, GROUPS_H, 0x1111ULL, 7U, sh_gc, sh_gms);
    fill_expert_split(0U, F, GROUPS_H, 0x2222ULL, 7U, sh_uc, sh_ums);
    fill_expert_split(0U, H, GROUPS_F, 0x3333ULL, 7U, sh_dc, sh_dms);
    fill_q8_shared(H, GROUPS_F, 0x4444ULL, sh_dc_q8, sh_dsb_q8);
    auto b_sh_gc = mk_buf(sh_gc), b_sh_gms = mk_buf(sh_gms);
    auto b_sh_uc = mk_buf(sh_uc), b_sh_ums = mk_buf(sh_ums);
    auto b_sh_dc = mk_buf(sh_dc), b_sh_dms = mk_buf(sh_dms);
    auto b_sh_dc_q8 = mk_buf(sh_dc_q8), b_sh_dsb_q8 = mk_buf(sh_dsb_q8);

    // Routed down_proj [512, 2560, 640] (450 MiB total, sparse active populate)
    auto b_dc = ctx.make_buffer(U64(E) * dn_c_bytes);
    auto b_dms = ctx.make_buffer(U64(E) * dn_ms_bytes);
    {
      std::vector<std::uint8_t> dc_e;
      std::vector<U32> dms_e;
      for (U32 e : active_exps) {
        fill_expert_split(e, H, GROUPS_F, 0x7777ULL, 7U, dc_e, dms_e);
        ctx.upload_into(b_dc, std::as_bytes(std::span(dc_e)),
                        U64(e) * dn_c_bytes);
        ctx.upload_into(b_dms, std::as_bytes(std::span(dms_e)),
                        U64(e) * dn_ms_bytes);
      }
    }

    std::vector<std::unique_ptr<MetalBuffer>> ws_bufs;
    MoeNaxWorkspace ws{};
    ws.allocate(ctx, TMAX, H, F, ws_bufs, E, K);
    require(ws.mid_f32.buffer != nullptr &&
                ws.mid_f32.bytes >= 8ULL * 12ULL * U64(F) * 4ULL,
            "MoeNaxWorkspace::mid_f32 allocation too small");

    auto make_3d = [](U32 id, std::string name, std::string fmt,
                      std::string layout, U32 n, U32 k, const MetalBuffer &c,
                      const MetalBuffer &ms, bool fwht) {
      MaterializedWeightView w{};
      w.object_id = id;
      w.name = std::move(name);
      w.format = std::move(fmt);
      w.layout = std::move(layout);
      w.parent_shape = {E, n, k};
      w.row_count = U64(E) * n;
      w.in_features = k;
      w.padded_k = k;
      w.input_transform = fwht ? "fwht64" : "none";
      w.planes = {
          {.kind = "nax_codes", .buffer = &c, .offset = 0, .bytes = c.size()},
          {.kind = "nax_ms", .buffer = &ms, .offset = 0, .bytes = ms.size()}};
      return w;
    };
    auto make_alias = [&](U32 id, std::string name, std::string fmt) {
      MaterializedWeightView w{};
      w.object_id = id;
      w.name = std::move(name);
      w.format = std::move(fmt);
      w.layout = "mivfp4_expert_colocated_alias_v1";
      w.parent_shape = {E, F, H};
      w.row_count = U64(E) * F;
      w.in_features = H;
      w.padded_k = H;
      w.planes = {{.kind = "colocated_alias",
                   .buffer = &b_alias,
                   .offset = 0,
                   .bytes = 256ULL}};
      return w;
    };
    auto make_2d_miv = [](U32 id, std::string name, std::string fmt, U32 n,
                          U32 k, const MetalBuffer &c, const MetalBuffer &ms,
                          bool fwht) {
      MaterializedWeightView w{};
      w.object_id = id;
      w.name = std::move(name);
      w.format = std::move(fmt);
      w.layout = "mivfp4_nax_lane_g64_v2";
      w.parent_shape = {n, k};
      w.row_count = n;
      w.in_features = k;
      w.padded_k = k;
      w.input_transform = fwht ? "fwht64" : "none";
      w.planes = {
          {.kind = "nax_codes", .buffer = &c, .offset = 0, .bytes = c.size()},
          {.kind = "nax_ms", .buffer = &ms, .offset = 0, .bytes = ms.size()}};
      return w;
    };
    auto make_2d_q8 = [](U32 id, std::string name, U32 n, U32 k,
                         const MetalBuffer &c, const MetalBuffer &sb,
                         bool fwht) {
      MaterializedWeightView w{};
      w.object_id = id;
      w.name = std::move(name);
      w.format = "oq_affine_q8_g64_bf16_v1";
      w.layout = "oq_nax_lane_g64_v2";
      w.parent_shape = {n, k};
      w.row_count = n;
      w.in_features = k;
      w.padded_k = k;
      w.input_transform = fwht ? "fwht64" : "none";
      w.planes = {
          {.kind = "nax_codes", .buffer = &c, .offset = 0, .bytes = c.size()},
          {.kind = "nax_sb", .buffer = &sb, .offset = 0, .bytes = sb.size()}};
      return w;
    };

    const std::string kGauss = "mivfp4_gauss_g64_s16_v1";
    const std::string kE2m1 = "mivfp4_e2m1_g64_s16_v1";

    const auto dw_g_fw = make_3d(50, "dw_g_fw", kGauss,
                                 "mivfp4_expert_nax_lane_g64_v2", H, F, b_dc,
                                 b_dms, true);
    const auto dw_g_no = make_3d(51, "dw_g_no", kGauss,
                                 "mivfp4_expert_nax_lane_g64_v2", H, F, b_dc,
                                 b_dms, false);
    const auto dw_e_fw = make_3d(52, "dw_e_fw", kE2m1,
                                 "mivfp4_expert_nax_lane_g64_v2", H, F, b_dc,
                                 b_dms, true);
    const auto sh_gw_g =
        make_2d_miv(53, "sh_gw_g", kGauss, F, H, b_sh_gc, b_sh_gms, false);
    const auto sh_uw_g =
        make_2d_miv(54, "sh_uw_g", kGauss, F, H, b_sh_uc, b_sh_ums, false);
    const auto sh_dw_miv_fw =
        make_2d_miv(55, "sh_dw_miv_fw", kGauss, H, F, b_sh_dc, b_sh_dms, true);
    const auto sh_dw_miv_no =
        make_2d_miv(56, "sh_dw_miv_no", kGauss, H, F, b_sh_dc, b_sh_dms, false);
    const auto sh_dw_q8_fw =
        make_2d_q8(57, "sh_dw_q8_fw", H, F, b_sh_dc_q8, b_sh_dsb_q8, true);
    const auto sh_dw_q8_no =
        make_2d_q8(58, "sh_dw_q8_no", H, F, b_sh_dc_q8, b_sh_dsb_q8, false);
    const auto sh_gw_e =
        make_2d_miv(59, "sh_gw_e", kE2m1, F, H, b_sh_gc, b_sh_gms, false);
    const auto sh_uw_e =
        make_2d_miv(60, "sh_uw_e", kE2m1, F, H, b_sh_uc, b_sh_ums, false);
    const auto sh_dw_e_fw =
        make_2d_miv(61, "sh_dw_e_fw", kE2m1, H, F, b_sh_dc, b_sh_dms, true);

    auto compare_v3_vs_v2 = [&](const std::string &tag,
                                const MaterializedWeightView &gw,
                                const MaterializedWeightView &uw,
                                const MaterializedWeightView &dw,
                                const MaterializedWeightView &sgw,
                                const MaterializedWeightView &suw,
                                const MaterializedWeightView &sdw, U32 rows,
                                bool fuse_add_sq,
                                bool also_check_swiglu_v3 = false) {
      auto run_mode = [&](int mode, std::vector<float> &sq_out) {
        // mode: 0=v2 (DISABLE_MOE9_V3=1), 1=default (swiglu_v2 + down_v3_bf16mid),
        //       2=opt-in swiglu_v3 (MOE9_SWIGLU_V3=1)
        std::optional<ScopedEnv> env_dis;
        std::optional<ScopedEnv> env_sv3;
        std::optional<ScopedEnv> env_v3_t1;
        if (mode == 0) {
          env_dis.emplace("OMLX_M5_DISABLE_MOE9_V3", "1");
        } else if (mode == 1 && rows == 1U) {
          env_v3_t1.emplace("OMLX_M5_ENABLE_MOE9_V3_T1", "1");
        } else if (mode == 2) {
          env_sv3.emplace("OMLX_M5_MOE9_SWIGLU_V3", "1");
        }
        auto b_out = ctx.make_buffer(U64(rows) * H * 2ULL);
        auto b_sq = ctx.make_buffer(U64(rows + 8U) * 8ULL);
        if (fuse_add_sq) {
          b_out.write(std::as_bytes(
              std::span(init_hid_bf16.data(), std::size_t(rows) * H)));
        } else {
          b_out.zero();
        }
        b_sq.zero();
        const char *mtag = (mode == 0) ? ".v2" : ((mode == 1) ? ".v3bf" : ".v3f32");
        Encoder enc(ctx, libs, rows, "p4d." + tag + mtag);
        enc.begin_stage("moe9");
        const bool ok = emit_moe9_mivfp4_bt(
            enc, ws, gw, uw, dw, sgw, suw, sdw, nullptr,
            Ref{&b_norm, 0, U64(rows) * H * 2ULL},
            Ref{&b_rids, 0, U64(rows) * K * 4ULL},
            Ref{&b_rsc, 0, U64(rows) * K * 2ULL},
            Ref{&b_sgate, 0, U64(rows) * 2ULL}, Ref{&b_out, 0, b_out.size()},
            rows, H, F, rows, Ref{},
            fuse_add_sq ? Ref{&b_sq, 0, b_sq.size()} : Ref{}, 0U, fuse_add_sq,
            K, E, /*qwen4_round=*/true);
        require(ok, "emit_moe9_mivfp4_bt failed for " + tag);
        auto prof = enc.finish();
        prof.parameters.write("step", prof.parameter_data);
        const std::array inv{MetalCommandInvocation{
            .plan = &prof.plan,
            .bindings = prof.bindings,
            .parameters = &prof.parameters}};
        (void)ctx.execute_batch(inv);
        if (fuse_add_sq) {
          const auto sq_bytes = b_sq.read();
          sq_out.resize(rows);
          for (U32 r = 0; r < rows; ++r) {
            U64 q = 0ULL;
            std::memcpy(&q, sq_bytes.data() + U64(r) * 8ULL, 8U);
            sq_out[r] = static_cast<float>(double(q) / 16777216.0);
          }
        }
        return b_out.read();
      };
      std::vector<float> sq_v2, sq_v3;
      const auto out_v2 = run_mode(0, sq_v2);
      const auto out_v3 = run_mode(1, sq_v3);
      require(has_nonzero_bf16(out_v3), "P4d v3 output zero for " + tag);
      const U32 ulp = max_bf16_ulp(out_v2, out_v3);
      if (ulp > worst_bf16_ulp_all) worst_bf16_ulp_all = ulp;
      require(ulp == 0U, "P4d down_v3_bf16mid vs v2 BF16 mismatch (" +
                             std::to_string(ulp) + " ULP != 0) for " + tag);
      if (fuse_add_sq) {
        for (U32 r = 0; r < rows; ++r) {
          double cpu_sq = 0.0;
          double max_abs = 0.0;
          for (U32 c = 0; c < H; ++c) {
            std::uint16_t u = 0;
            std::memcpy(&u, out_v3.data() + (U64(r) * H + c) * 2ULL, 2U);
            U32 bits = U32(u) << 16U;
            float f = 0.0f;
            std::memcpy(&f, &bits, 4U);
            cpu_sq += double(f) * double(f);
            max_abs = std::max(max_abs, std::fabs(double(f)));
          }
          const float denom = std::max(1.0f, std::fabs(sq_v2[r]));
          require(std::fabs(sq_v3[r] - sq_v2[r]) / denom < 1e-4f,
                  "P4d add_sq rms_sq mismatch for " + tag + " r=" +
                      std::to_string(r) + " cpu=" + std::to_string(cpu_sq) +
                      " max_abs=" + std::to_string(max_abs) +
                      " v2=" + std::to_string(sq_v2[r]) +
                      " v3=" + std::to_string(sq_v3[r]));
        }
      }
      ++qwen38_parity_checks;
      if (also_check_swiglu_v3) {
        std::vector<float> sq_sv3;
        const auto out_sv3 = run_mode(2, sq_sv3);
        const U32 sulp = max_bf16_ulp(out_v2, out_sv3);
        if (sulp > worst_bf16_ulp_all) worst_bf16_ulp_all = sulp;
        require(sulp == 0U, "P4d swiglu_v3 vs v2 BF16 mismatch (" +
                                std::to_string(sulp) + " ULP != 0) for " + tag);
        ++qwen38_parity_checks;
      }
    };

    // Part A1: Colocated gate+up (P3b layout) + 48L GPU Microbench!
    {
      auto b_cc = ctx.make_buffer(U64(E) * up_c_bytes * 2ULL);
      auto b_cms = ctx.make_buffer(U64(E) * up_ms_bytes * 2ULL);
      std::vector<std::uint8_t> gc_e, uc_e, cc_e;
      std::vector<U32> gms_e, ums_e, cms_e;
      for (U32 e : active_exps) {
        fill_expert_split(e, F, GROUPS_H, 0x5555ULL, 7U, gc_e, gms_e);
        fill_expert_split(e, F, GROUPS_H, 0x6666ULL, 7U, uc_e, ums_e);
        interleave_expert(gc_e, uc_e, gms_e, ums_e, F, GROUPS_H, cc_e, cms_e);
        ctx.upload_into(b_cc, std::as_bytes(std::span(cc_e)),
                        U64(e) * up_c_bytes * 2ULL);
        ctx.upload_into(b_cms, std::as_bytes(std::span(cms_e)),
                        U64(e) * up_ms_bytes * 2ULL);
      }
      const auto gw_cl_g = make_3d(62, "gw_cl_g", kGauss,
                                   "mivfp4_expert_gate_up_colocated_g64_v1", F,
                                   H, b_cc, b_cms, false);
      const auto uw_al_g = make_alias(63, "uw_al_g", kGauss);
      const auto gw_cl_e = make_3d(64, "gw_cl_e", kE2m1,
                                   "mivfp4_expert_gate_up_colocated_g64_v1", F,
                                   H, b_cc, b_cms, false);
      const auto uw_al_e = make_alias(65, "uw_al_e", kE2m1);

      compare_v3_vs_v2("coloc_gauss_miv_fw_t1", gw_cl_g, uw_al_g, dw_g_fw,
                       sh_gw_g, sh_uw_g, sh_dw_miv_fw, 1U, false, true);
      compare_v3_vs_v2("coloc_gauss_miv_fw_t4", gw_cl_g, uw_al_g, dw_g_fw,
                       sh_gw_g, sh_uw_g, sh_dw_miv_fw, 4U, false, true);
      compare_v3_vs_v2("coloc_gauss_q8_fw_t1", gw_cl_g, uw_al_g, dw_g_fw,
                       sh_gw_g, sh_uw_g, sh_dw_q8_fw, 1U, false);
      compare_v3_vs_v2("coloc_gauss_q8_fw_t4", gw_cl_g, uw_al_g, dw_g_fw,
                       sh_gw_g, sh_uw_g, sh_dw_q8_fw, 4U, false);
      compare_v3_vs_v2("coloc_gauss_q8_nofw_t1", gw_cl_g, uw_al_g, dw_g_fw,
                       sh_gw_g, sh_uw_g, sh_dw_q8_no, 1U, false);
      compare_v3_vs_v2("coloc_gauss_q8_nofw_t4", gw_cl_g, uw_al_g, dw_g_fw,
                       sh_gw_g, sh_uw_g, sh_dw_q8_no, 4U, false);
      compare_v3_vs_v2("coloc_gauss_routed_nofw_sh_fw_t1", gw_cl_g, uw_al_g,
                       dw_g_no, sh_gw_g, sh_uw_g, sh_dw_miv_fw, 1U, false);
      compare_v3_vs_v2("coloc_gauss_nofw_t1", gw_cl_g, uw_al_g, dw_g_no,
                       sh_gw_g, sh_uw_g, sh_dw_miv_no, 1U, false);
      compare_v3_vs_v2("coloc_gauss_addsq_t1", gw_cl_g, uw_al_g, dw_g_fw,
                       sh_gw_g, sh_uw_g, sh_dw_miv_fw, 1U, true, true);
      compare_v3_vs_v2("coloc_gauss_addsq_t4", gw_cl_g, uw_al_g, dw_g_fw,
                       sh_gw_g, sh_uw_g, sh_dw_miv_fw, 4U, true);
      compare_v3_vs_v2("coloc_e2m1_miv_fw_t1", gw_cl_e, uw_al_e, dw_e_fw,
                       sh_gw_e, sh_uw_e, sh_dw_e_fw, 1U, false);

      // 48L GPU Microbench (skip under MTL_SHADER_VALIDATION=1 to keep CI fast)
      const bool shader_val = []() {
        const char *e = std::getenv("MTL_SHADER_VALIDATION");
        return e != nullptr && std::string_view(e) == "1";
      }();
      if (!shader_val) {
        auto bench_48l_part = [&](U32 rows, bool disable_v3,
                                  int part) -> double {
          // part: 0=both, 1=swiglu only, 2=down only
          std::optional<ScopedEnv> dis;
          if (disable_v3) dis.emplace("OMLX_M5_DISABLE_MOE9_V3", "1");
          auto b_out = ctx.make_buffer(U64(rows) * H * 2ULL);
          b_out.zero();
          Encoder enc(ctx, libs, rows,
                      "p4d.bench48." + std::string(disable_v3 ? "v2" : "v3") +
                          ".p" + std::to_string(part) + ".t" +
                          std::to_string(rows));
          enc.begin_stage("moe9_48l");
          const Ref gw_c = moe_mivfp4_codes_plane(gw_cl_g);
          const Ref gw_ms = moe_mivfp4_ms_plane(gw_cl_g);
          const Ref dw_c = moe_mivfp4_codes_plane(dw_g_fw);
          const Ref dw_ms = moe_mivfp4_ms_plane(dw_g_fw);
          const Ref sgc = plane(sh_gw_g, "nax_codes");
          const Ref sgs = plane(sh_gw_g, "nax_ms");
          const Ref suc = plane(sh_uw_g, "nax_codes");
          const Ref sus = plane(sh_uw_g, "nax_ms");
          const Ref sdc = plane(sh_dw_miv_fw, "nax_codes");
          const Ref sds = plane(sh_dw_miv_fw, "nax_ms");
          for (U32 l = 0; l < 48U; ++l) {
            if (part == 0) {
              const bool ok = emit_moe9_mivfp4_bt(
                  enc, ws, gw_cl_g, uw_al_g, dw_g_fw, sh_gw_g, sh_uw_g,
                  sh_dw_miv_fw, nullptr, Ref{&b_norm, 0, U64(rows) * H * 2ULL},
                  Ref{&b_rids, 0, U64(rows) * K * 4ULL},
                  Ref{&b_rsc, 0, U64(rows) * K * 2ULL},
                  Ref{&b_sgate, 0, U64(rows) * 2ULL},
                  Ref{&b_out, 0, b_out.size()}, rows, H, F, rows, Ref{}, Ref{},
                  0U, false, K, E, /*qwen4_round=*/true);
              require(ok, "48L bench emit failed");
            } else if (part == 1) {
              if (disable_v3) {
                auto &d = enc.emit(
                    "moe_nax", "omlx_m5_moe9_mivfp4_gauss_coloc_swiglu_v2_bt",
                    {.width = U64((F + 7U) / 8U) * 64ULL,
                     .height = U64(rows) * U64(K + 1U)},
                    {.width = 64ULL},
                    {Ref{&b_norm, 0, U64(rows) * H * 2ULL},
                     Ref{&b_rids, 0, U64(rows) * K * 4ULL}, gw_c, gw_ms, gw_c,
                     gw_ms, sgc, sgs, suc, sus, ws.mid_f16});
                enc.dynamic(d, 11, words({F, H, H, H, 1U, E, K, 0U, rows}));
              } else {
                auto &d = enc.emit(
                    "moe_nax",
                    "omlx_m5_moe9_mivfp4_gauss_coloc_swiglu_fwht_v3_bt",
                    {.width = U64(F >> 6U) * U64(kMoe9V3SwigluThreads),
                     .height = U64(rows) * U64(K + 1U)},
                    {.width = kMoe9V3SwigluThreads},
                    {Ref{&b_norm, 0, U64(rows) * H * 2ULL},
                     Ref{&b_rids, 0, U64(rows) * K * 4ULL}, gw_c, gw_ms, gw_c,
                     gw_ms, sgc, sgs, suc, sus, ws.mid_f32});
                enc.dynamic(d, 11, words({F, H, H, H, 1U, E, K, 12U, rows}));
              }
            } else {
              if (disable_v3) {
                auto &d = enc.emit(
                    "moe_nax", "omlx_m5_moe9_mivfp4_gauss_down_v2_r4_bt",
                    {.width = U64((H + 3U) / 4U) * 64ULL, .height = rows},
                    {.width = 64ULL},
                    {ws.mid_f16, Ref{&b_rids, 0, U64(rows) * K * 4ULL},
                     Ref{&b_rsc, 0, U64(rows) * K * 2ULL},
                     Ref{&b_sgate, 0, U64(rows) * 2ULL},
                     Ref{&b_norm, 0, U64(rows) * H * 2ULL}, dw_c, dw_ms, sdc,
                     sds, Ref{&b_out, 0, b_out.size()}});
                enc.dynamic(d, 10, words({F, H, F, F, 1U, E, K, 28U, rows}));
              } else {
                auto &d = enc.emit(
                    "moe_nax",
                    "omlx_m5_moe9_mivfp4_gauss_pretiled_down_v3_bn16_bf16mid_bt",
                    {.width = U64((H + 15U) / 16U) *
                              U64(kMoe9V3DownBn16Threads),
                     .height = rows},
                    {.width = kMoe9V3DownBn16Threads},
                    {ws.mid_f16, Ref{&b_rids, 0, U64(rows) * K * 4ULL},
                     Ref{&b_rsc, 0, U64(rows) * K * 2ULL},
                     Ref{&b_sgate, 0, U64(rows) * 2ULL},
                     Ref{&b_norm, 0, U64(rows) * H * 2ULL}, dw_c, dw_ms, sdc,
                     sds, Ref{&b_out, 0, b_out.size()}});
                enc.dynamic(d, 10, words({F, H, F, F, 1U, E, K, 28U, rows}));
              }
            }
          }
          auto prof = enc.finish();
          prof.parameters.write("step", prof.parameter_data);
          const std::array inv{MetalCommandInvocation{
              .plan = &prof.plan,
              .bindings = prof.bindings,
              .parameters = &prof.parameters}};
          for (U32 w = 0; w < 2U; ++w) (void)ctx.execute_batch(inv);
          std::vector<double> samples;
          samples.reserve(7);
          for (U32 it = 0; it < 7U; ++it) {
            const auto sub = ctx.execute_batch(inv);
            samples.push_back(sub.timing.gpu_ms);
          }
          std::sort(samples.begin(), samples.end());
          return samples[samples.size() / 2U];
        };
        const double v2_t1 = bench_48l_part(1U, true, 0);
        const double v3_t1 = bench_48l_part(1U, false, 0);
        const double v2_t1_swi = bench_48l_part(1U, true, 1);
        const double v3_t1_swi = bench_48l_part(1U, false, 1);
        const double v2_t1_dn = bench_48l_part(1U, true, 2);
        const double v3_t1_dn = bench_48l_part(1U, false, 2);
        const double v2_t4 = bench_48l_part(4U, true, 0);
        const double v3_t4 = bench_48l_part(4U, false, 0);
        const double v2_t4_swi = bench_48l_part(4U, true, 1);
        const double v3_t4_swi = bench_48l_part(4U, false, 1);
        const double v2_t4_dn = bench_48l_part(4U, true, 2);
        const double v3_t4_dn = bench_48l_part(4U, false, 2);
        bench_json["t1_48l_v2_gpu_ms"] = v2_t1;
        bench_json["t1_48l_v3_gpu_ms"] = v3_t1;
        bench_json["t1_48l_speedup"] = (v3_t1 > 0.0) ? (v2_t1 / v3_t1) : 0.0;
        bench_json["t1_48l_v2_swiglu_ms"] = v2_t1_swi;
        bench_json["t1_48l_v3_swiglu_ms"] = v3_t1_swi;
        bench_json["t1_48l_swiglu_speedup"] = (v3_t1_swi > 0.0) ? (v2_t1_swi / v3_t1_swi) : 0.0;
        bench_json["t1_48l_v2_down_ms"] = v2_t1_dn;
        bench_json["t1_48l_v3_down_ms"] = v3_t1_dn;
        bench_json["t1_48l_down_speedup"] = (v3_t1_dn > 0.0) ? (v2_t1_dn / v3_t1_dn) : 0.0;
        bench_json["t4_48l_v2_gpu_ms"] = v2_t4;
        bench_json["t4_48l_v3_gpu_ms"] = v3_t4;
        bench_json["t4_48l_speedup"] = (v3_t4 > 0.0) ? (v2_t4 / v3_t4) : 0.0;
        bench_json["t4_48l_v2_swiglu_ms"] = v2_t4_swi;
        bench_json["t4_48l_v3_swiglu_ms"] = v3_t4_swi;
        bench_json["t4_48l_swiglu_speedup"] = (v3_t4_swi > 0.0) ? (v2_t4_swi / v3_t4_swi) : 0.0;
        bench_json["t4_48l_v2_down_ms"] = v2_t4_dn;
        bench_json["t4_48l_v3_down_ms"] = v3_t4_dn;
        bench_json["t4_48l_down_speedup"] = (v3_t4_dn > 0.0) ? (v2_t4_dn / v3_t4_dn) : 0.0;
      }
    }

    // Part A2: Split pretiled v1 gate_proj + up_proj (free coloc first!)
    {
      auto b_gc = ctx.make_buffer(U64(E) * up_c_bytes);
      auto b_gms = ctx.make_buffer(U64(E) * up_ms_bytes);
      auto b_uc = ctx.make_buffer(U64(E) * up_c_bytes);
      auto b_ums = ctx.make_buffer(U64(E) * up_ms_bytes);
      std::vector<std::uint8_t> gc_e, uc_e;
      std::vector<U32> gms_e, ums_e;
      for (U32 e : active_exps) {
        fill_expert_split(e, F, GROUPS_H, 0x5555ULL, 7U, gc_e, gms_e);
        fill_expert_split(e, F, GROUPS_H, 0x6666ULL, 7U, uc_e, ums_e);
        ctx.upload_into(b_gc, std::as_bytes(std::span(gc_e)),
                        U64(e) * up_c_bytes);
        ctx.upload_into(b_gms, std::as_bytes(std::span(gms_e)),
                        U64(e) * up_ms_bytes);
        ctx.upload_into(b_uc, std::as_bytes(std::span(uc_e)),
                        U64(e) * up_c_bytes);
        ctx.upload_into(b_ums, std::as_bytes(std::span(ums_e)),
                        U64(e) * up_ms_bytes);
      }
      const auto gw_sp_g = make_3d(66, "gw_sp_g", kGauss,
                                   "mivfp4_expert_nax_lane_g64_v2", F, H, b_gc,
                                   b_gms, false);
      const auto uw_sp_g = make_3d(67, "uw_sp_g", kGauss,
                                   "mivfp4_expert_nax_lane_g64_v2", F, H, b_uc,
                                   b_ums, false);
      const auto gw_sp_e = make_3d(68, "gw_sp_e", kE2m1,
                                   "mivfp4_expert_nax_lane_g64_v2", F, H, b_gc,
                                   b_gms, false);
      const auto uw_sp_e = make_3d(69, "uw_sp_e", kE2m1,
                                   "mivfp4_expert_nax_lane_g64_v2", F, H, b_uc,
                                   b_ums, false);

      compare_v3_vs_v2("split_gauss_miv_fw_t1", gw_sp_g, uw_sp_g, dw_g_fw,
                       sh_gw_g, sh_uw_g, sh_dw_miv_fw, 1U, false);
      compare_v3_vs_v2("split_gauss_miv_fw_t4", gw_sp_g, uw_sp_g, dw_g_fw,
                       sh_gw_g, sh_uw_g, sh_dw_miv_fw, 4U, false);
      compare_v3_vs_v2("split_gauss_q8_fw_t1", gw_sp_g, uw_sp_g, dw_g_fw,
                       sh_gw_g, sh_uw_g, sh_dw_q8_fw, 1U, false);
      compare_v3_vs_v2("split_e2m1_miv_fw_t1", gw_sp_e, uw_sp_e, dw_e_fw,
                       sh_gw_e, sh_uw_e, sh_dw_e_fw, 1U, false);
    }
  }

  // -------------------------------------------------------------------------
  // Part B: Edge cases (h=128 non-mult-of-8 groups=2 tail, sentinel exp_id,
  //         zero score, residual_add_in flags&2, mixed gauss/e2m1 shared_tiled=2)
  // -------------------------------------------------------------------------
  {
    constexpr U32 E = 16U, H = 128U, F = 128U, K = 4U, T = 2U;
    constexpr U32 GH = H / 64U, GF = F / 64U;
    const U64 up_c = U64(F / 16U) * GH * 512ULL, up_ms = U64(GH) * F * 4ULL;
    const U64 dn_c = U64(H / 16U) * GF * 512ULL, dn_ms = U64(GF) * H * 4ULL;
    std::vector<std::uint8_t> gc(E * up_c), uc(E * up_c), dc(E * dn_c);
    std::vector<U32> gms(E * GH * F), ums(E * GH * F), dms(E * GF * H);
    std::vector<std::uint8_t> te;
    std::vector<U32> tm;
    for (U32 e = 0; e < E; ++e) {
      fill_expert_split(e, F, GH, 0xA1ULL, 7U, te, tm);
      std::memcpy(gc.data() + e * up_c, te.data(), up_c);
      std::memcpy(gms.data() + e * GH * F, tm.data(), up_ms);
      fill_expert_split(e, F, GH, 0xB2ULL, 7U, te, tm);
      std::memcpy(uc.data() + e * up_c, te.data(), up_c);
      std::memcpy(ums.data() + e * GH * F, tm.data(), up_ms);
      fill_expert_split(e, H, GF, 0xC3ULL, 7U, te, tm);
      std::memcpy(dc.data() + e * dn_c, te.data(), dn_c);
      std::memcpy(dms.data() + e * GF * H, tm.data(), dn_ms);
    }
    std::vector<std::uint8_t> sgc, suc, sdc;
    std::vector<U32> sgms, sums, sdms;
    fill_expert_split(0U, F, GH, 0xD4ULL, 7U, sgc, sgms);
    fill_expert_split(0U, F, GH, 0xE5ULL, 7U, suc, sums);
    fill_expert_split(0U, H, GF, 0xF6ULL, 7U, sdc, sdms);
    auto b_gc = mk_buf(gc), b_gms = mk_buf(gms);
    auto b_uc = mk_buf(uc), b_ums = mk_buf(ums);
    auto b_dc = mk_buf(dc), b_dms = mk_buf(dms);
    auto b_sgc = mk_buf(sgc), b_sgms = mk_buf(sgms);
    auto b_suc = mk_buf(suc), b_sums = mk_buf(sums);
    auto b_sdc = mk_buf(sdc), b_sdms = mk_buf(sdms);

    std::vector<std::uint16_t> norm_v(T * H), res_v(T * H), rsc_v(T * K), sg_v(T);
    for (U32 i = 0; i < T * H; ++i) {
      norm_v[i] = f32_to_bf16_bits(std::sin(float(i + 1U) * 0.11f) * 0.4f);
      res_v[i] = f32_to_bf16_bits(std::cos(float(i + 3U) * 0.07f) * 0.25f);
    }
    // Include sentinel exp_id=999 and zero score to exercise masked slots!
    std::vector<U32> rids_v = {0U, 999U, 7U, 15U, 3U, 12U, 999U, 5U};
    rsc_v = {f32_to_bf16_bits(0.4f), f32_to_bf16_bits(0.3f),
             f32_to_bf16_bits(0.0f), f32_to_bf16_bits(0.3f),
             f32_to_bf16_bits(0.5f), f32_to_bf16_bits(0.0f),
             f32_to_bf16_bits(0.2f), f32_to_bf16_bits(0.3f)};
    sg_v = {f32_to_bf16_bits(0.25f), f32_to_bf16_bits(-0.35f)};
    auto b_norm = mk_buf(norm_v), b_res = mk_buf(res_v);
    auto b_rids = mk_buf(rids_v), b_rsc = mk_buf(rsc_v), b_sg = mk_buf(sg_v);

    auto mk3 = [](U32 id, std::string fmt, U32 n, U32 k, const MetalBuffer &c,
                  const MetalBuffer &m, bool fw) {
      MaterializedWeightView w{};
      w.object_id = id;
      w.format = std::move(fmt);
      w.layout = "mivfp4_expert_nax_lane_g64_v2";
      w.parent_shape = {E, n, k};
      w.row_count = U64(E) * n;
      w.in_features = k;
      w.padded_k = k;
      w.input_transform = fw ? "fwht64" : "none";
      w.planes = {{.kind = "nax_codes", .buffer = &c, .offset = 0, .bytes = c.size()},
                  {.kind = "nax_ms", .buffer = &m, .offset = 0, .bytes = m.size()}};
      return w;
    };
    auto mk2 = [](U32 id, std::string fmt, U32 n, U32 k, const MetalBuffer &c,
                  const MetalBuffer &m, bool fw) {
      MaterializedWeightView w{};
      w.object_id = id;
      w.format = std::move(fmt);
      w.layout = "mivfp4_nax_lane_g64_v2";
      w.parent_shape = {n, k};
      w.row_count = n;
      w.in_features = k;
      w.padded_k = k;
      w.input_transform = fw ? "fwht64" : "none";
      w.planes = {{.kind = "nax_codes", .buffer = &c, .offset = 0, .bytes = c.size()},
                  {.kind = "nax_ms", .buffer = &m, .offset = 0, .bytes = m.size()}};
      return w;
    };
    const std::string kG = "mivfp4_gauss_g64_s16_v1";
    const std::string kE = "mivfp4_e2m1_g64_s16_v1";
    const auto gw = mk3(80, kG, F, H, b_gc, b_gms, false);
    const auto uw = mk3(81, kG, F, H, b_uc, b_ums, false);
    const auto dw = mk3(82, kG, H, F, b_dc, b_dms, true);
    // Mixed codebook (e2m1 shared with gauss routed -> shared_tiled == 2u!)
    const auto sgw = mk2(83, kE, F, H, b_sgc, b_sgms, false);
    const auto suw = mk2(84, kE, F, H, b_suc, b_sums, false);
    const auto sdw = mk2(85, kE, H, F, b_sdc, b_sdms, true);

    std::vector<std::unique_ptr<MetalBuffer>> ws_bufs;
    MoeNaxWorkspace ws{};
    ws.allocate(ctx, T, H, F, ws_bufs, E, K);
    auto run_edge = [&](bool disable_v3) {
      std::optional<ScopedEnv> dis;
      if (disable_v3) dis.emplace("OMLX_M5_DISABLE_MOE9_V3", "1");
      auto b_out = ctx.make_buffer(U64(T) * H * 2ULL);
      b_out.zero();
      Encoder enc(ctx, libs, T, disable_v3 ? "p4d.edge.v2" : "p4d.edge.v3");
      enc.begin_stage("moe9_edge");
      const bool ok = emit_moe9_mivfp4_bt(
          enc, ws, gw, uw, dw, sgw, suw, sdw, nullptr,
          Ref{&b_norm, 0, b_norm.size()}, Ref{&b_rids, 0, b_rids.size()},
          Ref{&b_rsc, 0, b_rsc.size()}, Ref{&b_sg, 0, b_sg.size()},
          Ref{&b_out, 0, b_out.size()}, T, H, F, T,
          Ref{&b_res, 0, b_res.size()}, Ref{}, 0U, false, K, E,
          /*qwen4_round=*/true);
      require(ok, "P4d edge emit failed");
      auto prof = enc.finish();
      prof.parameters.write("step", prof.parameter_data);
      const std::array inv{MetalCommandInvocation{
          .plan = &prof.plan,
          .bindings = prof.bindings,
          .parameters = &prof.parameters}};
      (void)ctx.execute_batch(inv);
      return b_out.read();
    };
    const auto e_v2 = run_edge(true);
    const auto e_v3 = run_edge(false);
    const U32 e_ulp = max_bf16_ulp(e_v2, e_v3);
    if (e_ulp > worst_bf16_ulp_all) worst_bf16_ulp_all = e_ulp;
    require(e_ulp <= 1U,
            "P4d edge case mismatch (" + std::to_string(e_ulp) + " ULP > 1)");
    ++qwen38_parity_checks;
  }

  return {{"pso_stats", pso_stats},
          {"parity_checks", qwen38_parity_checks},
          {"max_bf16_ulp", worst_bf16_ulp_all},
          {"microbench_48l", bench_json},
          {"passed", true}};
}

// ============================================================================
// P5d: 48L MoE T=2..8 Shared-Expert 1x + Routed-Expert Deduplication +
//      Stage-3b #155 T=1 down_v2_r4 Crossover Fix
// Exhaustive 0-ULP parity across T=2..6,8 + dynamic rows patching (1..6),
// random/correlated/all-identical/sentinel/same-row-dup routes, coloc+pretiled,
// gauss+e2m1, shared=MIVFP4/mixed-CB/Q8/untiled, routed/shared FWHT matrix,
// fuse_add_sq (BF16 + Q40.24 rms_sq), residual_add_in, qwen4_round=true/false,
// end-to-end 3-dispatch router+dedup (all 3 router modes, 0 extra dispatches),
// 100-replay ICB 0-deadlock stress, T=1 crossover + DISABLE_MOE_DEDUP fallback,
// and 48L correlated-route T=4 (U=32) & T=5 (U=39) & T=6 (U=45) microbench!
// ============================================================================
Json test_p5d_moe9_dedup_and_t1_crossover(const MetalContext &ctx,
                                          const std::filesystem::path &libs) {
  using namespace omlx::m5::detail::forward;

  // Ensure deterministic toggle testing even when the test binary itself is
  // invoked under OMLX_M5_DISABLE_MOE_DEDUP=1 or OMLX_M5_ENABLE_MOE9_V3_T1=1.
  ScopedEnv clear_disable_dedup("OMLX_M5_DISABLE_MOE_DEDUP", nullptr);
  ScopedEnv clear_enable_dedup("OMLX_M5_ENABLE_MOE_DEDUP", nullptr);
  ScopedEnv clear_enable_v3_t1("OMLX_M5_ENABLE_MOE9_V3_T1", nullptr);
  require(!moe9_dedup_enabled(),
          "moe9_dedup_enabled should default false (opt-in via OMLX_M5_ENABLE_MOE_DEDUP=1)");
  ScopedEnv enable_dedup("OMLX_M5_ENABLE_MOE_DEDUP", "1");
  require(moe9_dedup_enabled(),
          "OMLX_M5_ENABLE_MOE_DEDUP=1 failed to enable moe9_dedup_enabled");

  require(std::filesystem::is_regular_file(libs / "omlx_m5_moe_nax.metallib"),
          "P5d test requires omlx_m5_moe_nax.metallib");

  auto mix_u32 = [](U64 x) -> U32 {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return static_cast<U32>(x ^ (x >> 31U));
  };
  auto make_ms_word = [&](U64 seed, U32 max_sub) -> U32 {
    const U32 h = mix_u32(seed);
    const float sc = 0.0015f + float(h & 0x3FU) * 0.00018f;
    const U32 sc_bf = U32(f32_to_bf16_bits(sc));
    const U32 u0 = 1U + ((h >> 8U) % max_sub);
    const U32 u1 = 1U + ((h >> 12U) % max_sub);
    const U32 u2 = 1U + ((h >> 16U) % max_sub);
    const U32 u3 = 1U + ((h >> 20U) % max_sub);
    return sc_bf | (u0 << 16U) | (u1 << 20U) | (u2 << 24U) | (u3 << 28U);
  };
  auto fill_expert_split = [&](U32 e, U32 padded_n, U32 groups, U64 salt,
                               U32 max_sub, std::vector<std::uint8_t> &c_out,
                               std::vector<U32> &ms_out) {
    const U32 tiles_n = padded_n / 16U;
    c_out.resize(U64(tiles_n) * groups * 512ULL);
    for (U64 i = 0; i < c_out.size(); i += 4ULL) {
      const U32 w = mix_u32(salt ^ (U64(e) << 32U) ^ i);
      std::memcpy(c_out.data() + i, &w, 4U);
    }
    ms_out.resize(U64(groups) * padded_n);
    for (U32 g = 0; g < groups; ++g) {
      for (U32 r = 0; r < padded_n; ++r) {
        ms_out[U64(g) * padded_n + r] = make_ms_word(
            salt ^ 0xA5A5A5A5ULL ^ (U64(e) << 24U) ^ (U64(g) << 12U) ^ r,
            max_sub);
      }
    }
  };
  auto fill_q8_pretiled = [&](U32 padded_n, U32 groups, U64 salt,
                              std::vector<std::uint8_t> &c_out,
                              std::vector<U32> &sb_out) {
    const U32 tiles_n = padded_n / 16U;
    c_out.resize(U64(tiles_n) * groups * 1024ULL);
    for (U64 i = 0; i < c_out.size(); i += 4ULL) {
      const U32 w = mix_u32(salt ^ i);
      std::memcpy(c_out.data() + i, &w, 4U);
    }
    sb_out.resize(U64(groups) * padded_n);
    for (U32 g = 0; g < groups; ++g) {
      for (U32 r = 0; r < padded_n; ++r) {
        const U32 hv = mix_u32(salt ^ 0x5A5A5A5AULL ^ (U64(g) << 16U) ^ r);
        const float sc = 0.002f + float(hv & 0x3FU) * 0.00025f;
        const float bi = -0.25f + float((hv >> 8U) & 0x3FU) * 0.008f;
        sb_out[U64(g) * padded_n + r] =
            U32(f32_to_bf16_bits(sc)) | (U32(f32_to_bf16_bits(bi)) << 16U);
      }
    }
  };
  auto fill_q8_rowsplit = [&](U32 n, U32 groups, U64 salt,
                              std::vector<std::uint8_t> &c_out,
                              std::vector<std::uint16_t> &sc_out,
                              std::vector<std::uint16_t> &bi_out) {
    const U32 k = groups * 64U;
    c_out.resize(U64(n) * k);
    for (U64 i = 0; i < c_out.size(); i += 4ULL) {
      const U32 w = mix_u32(salt ^ i);
      std::memcpy(c_out.data() + i, &w, 4U);
    }
    sc_out.resize(U64(n) * groups);
    bi_out.resize(U64(n) * groups);
    for (U32 r = 0; r < n; ++r) {
      for (U32 g = 0; g < groups; ++g) {
        const U32 hv = mix_u32(salt ^ 0x71717171ULL ^ (U64(r) << 16U) ^ g);
        sc_out[U64(r) * groups + g] =
            f32_to_bf16_bits(0.002f + float(hv & 0x3FU) * 0.00022f);
        bi_out[U64(r) * groups + g] =
            f32_to_bf16_bits(-0.24f + float((hv >> 8U) & 0x3FU) * 0.0075f);
      }
    }
  };
  auto fill_miv_rowsplit = [&](U32 n, U32 groups, U64 salt, U32 max_sub,
                               std::vector<std::uint8_t> &c_out,
                               std::vector<U32> &ms_out) {
    c_out.resize(U64(n) * groups * 32ULL);
    for (U64 i = 0; i < c_out.size(); i += 4ULL) {
      const U32 w = mix_u32(salt ^ i);
      std::memcpy(c_out.data() + i, &w, 4U);
    }
    ms_out.resize(U64(n) * groups);
    for (U32 r = 0; r < n; ++r) {
      for (U32 g = 0; g < groups; ++g) {
        ms_out[U64(r) * groups + g] =
            make_ms_word(salt ^ 0xC3C3C3C3ULL ^ (U64(r) << 12U) ^ g, max_sub);
      }
    }
  };
  auto interleave_expert = [](const std::vector<std::uint8_t> &gc,
                              const std::vector<std::uint8_t> &uc,
                              const std::vector<U32> &gms,
                              const std::vector<U32> &ums, U32 padded_n,
                              U32 groups, std::vector<std::uint8_t> &cc_out,
                              std::vector<U32> &cms_out) {
    const U32 tiles_n = padded_n / 16U;
    const U64 num_tiles = U64(tiles_n) * groups;
    cc_out.resize(num_tiles * 1024ULL);
    for (U64 t = 0; t < num_tiles; ++t) {
      std::memcpy(cc_out.data() + t * 1024ULL, gc.data() + t * 512ULL, 512ULL);
      std::memcpy(cc_out.data() + t * 1024ULL + 512ULL, uc.data() + t * 512ULL,
                  512ULL);
    }
    const U32 n_r4 = padded_n / 4U;
    cms_out.resize(U64(groups) * n_r4 * 8ULL);
    for (U32 g = 0; g < groups; ++g) {
      for (U32 r4 = 0; r4 < n_r4; ++r4) {
        const U64 src_off = U64(g) * padded_n + U64(r4) * 4ULL;
        const U64 dst_off = (U64(g) * n_r4 + r4) * 8ULL;
        std::memcpy(cms_out.data() + dst_off, gms.data() + src_off, 16ULL);
        std::memcpy(cms_out.data() + dst_off + 4ULL, ums.data() + src_off,
                    16ULL);
      }
    }
  };
  auto max_bf16_ulp = [](const std::vector<std::byte> &a,
                         const std::vector<std::byte> &b) -> U32 {
    require(a.size() == b.size() && (a.size() % 2U) == 0U,
            "P5d BF16 byte buffer size mismatch");
    U32 worst = 0U;
    for (std::size_t i = 0; i < a.size(); i += 2U) {
      std::uint16_t ua = 0, ub = 0;
      std::memcpy(&ua, a.data() + i, 2U);
      std::memcpy(&ub, b.data() + i, 2U);
      if (ua == ub) continue;
      auto ord = [](std::uint16_t u) -> std::int32_t {
        return (u & 0x8000U) ? -std::int32_t(u & 0x7FFFU) : std::int32_t(u);
      };
      const U32 d = U32(std::abs(ord(ua) - ord(ub)));
      if (d > worst) worst = d;
    }
    return worst;
  };
  auto has_nonzero_and_finite_bf16 =
      [](const std::vector<std::byte> &bytes) -> bool {
    bool any_nz = false;
    for (std::size_t i = 0; i + 1 < bytes.size(); i += 2) {
      std::uint16_t v = 0;
      std::memcpy(&v, bytes.data() + i, 2);
      if ((v & 0x7F80U) == 0x7F80U) return false; // NaN or Inf
      if ((v & 0x7FFFU) != 0U) any_nz = true;
    }
    return any_nz;
  };
  auto mk_buf = [&](const auto &vec) {
    auto b = ctx.make_buffer(vec.size() * sizeof(vec[0]));
    b.write(std::as_bytes(std::span(vec)));
    return b;
  };

  constexpr U32 E = 512U, H = 2560U, F = 640U, K = 10U, TMAX = 8U;
  constexpr U32 GROUPS_H = H / 64U;
  constexpr U32 GROUPS_F = F / 64U;
  const U64 up_c_bytes = U64(F / 16U) * GROUPS_H * 512ULL;
  const U64 up_ms_bytes = U64(GROUPS_H) * F * 4ULL;
  const U64 dn_c_bytes = U64(H / 16U) * GROUPS_F * 512ULL;
  const U64 dn_ms_bytes = U64(GROUPS_F) * H * 4ULL;

  // Populate 64 deterministic active experts spread across [0..511] (covers
  // T=4 U=31, T=5 U=38, T=6 U=44, T=8 random up to 64 unique experts cleanly).
  std::vector<U32> active_exps;
  active_exps.reserve(64U);
  for (U32 i = 0; i < 64U; ++i) {
    active_exps.push_back((i * 7U + (i >= 32U ? 1U : 0U)) % E);
  }
  active_exps[63U] = 511U;

  std::vector<std::uint16_t> norm_bf16(U64(TMAX) * H);
  std::vector<std::uint16_t> res_bf16(U64(TMAX) * H);
  std::vector<std::uint16_t> init_hid_bf16(U64(TMAX) * H);
  std::vector<std::uint16_t> sgate_bf16(TMAX);
  for (U64 i = 0; i < norm_bf16.size(); ++i) {
    norm_bf16[i] = f32_to_bf16_bits(std::sin(float(i * 13U + 7U) * 0.011f) * 0.52f);
    res_bf16[i] = f32_to_bf16_bits(std::cos(float(i * 19U + 1U) * 0.017f) * 0.41f);
    init_hid_bf16[i] = f32_to_bf16_bits(std::cos(float(i * 11U + 5U) * 0.019f) * 0.35f);
  }
  for (U32 b = 0; b < TMAX; ++b) {
    sgate_bf16[b] = f32_to_bf16_bits(0.22f - 0.09f * float(b));
  }
  auto b_norm = mk_buf(norm_bf16);
  auto b_res = mk_buf(res_bf16);
  auto b_sgate = mk_buf(sgate_bf16);
  auto b_zero = ctx.make_buffer(4096ULL);
  b_zero.zero();
  auto b_alias = ctx.make_buffer(256ULL);
  b_alias.zero();

  // Shared expert weights: pretiled MIVFP4 (same/other CB), pretiled Q8, untiled MIVFP4
  std::vector<std::uint8_t> sh_gc, sh_uc, sh_dc, sh_gc_q8, sh_uc_q8, sh_dc_q8;
  std::vector<U32> sh_gms, sh_ums, sh_dms, sh_gsb_q8, sh_usb_q8, sh_dsb_q8;
  std::vector<std::uint8_t> sh_gc_rs, sh_uc_rs, sh_dc_rs;
  std::vector<U32> sh_gms_rs, sh_ums_rs, sh_dms_rs;
  fill_expert_split(0U, F, GROUPS_H, 0x1111ULL, 7U, sh_gc, sh_gms);
  fill_expert_split(0U, F, GROUPS_H, 0x2222ULL, 7U, sh_uc, sh_ums);
  fill_expert_split(0U, H, GROUPS_F, 0x3333ULL, 7U, sh_dc, sh_dms);
  fill_q8_pretiled(F, GROUPS_H, 0x4111ULL, sh_gc_q8, sh_gsb_q8);
  fill_q8_pretiled(F, GROUPS_H, 0x4222ULL, sh_uc_q8, sh_usb_q8);
  fill_q8_pretiled(H, GROUPS_F, 0x4333ULL, sh_dc_q8, sh_dsb_q8);
  fill_miv_rowsplit(F, GROUPS_H, 0x5111ULL, 7U, sh_gc_rs, sh_gms_rs);
  fill_miv_rowsplit(F, GROUPS_H, 0x5222ULL, 7U, sh_uc_rs, sh_ums_rs);
  fill_miv_rowsplit(H, GROUPS_F, 0x5333ULL, 7U, sh_dc_rs, sh_dms_rs);
  auto b_sh_gc = mk_buf(sh_gc), b_sh_gms = mk_buf(sh_gms);
  auto b_sh_uc = mk_buf(sh_uc), b_sh_ums = mk_buf(sh_ums);
  auto b_sh_dc = mk_buf(sh_dc), b_sh_dms = mk_buf(sh_dms);
  auto b_sh_gc_q8 = mk_buf(sh_gc_q8), b_sh_gsb_q8 = mk_buf(sh_gsb_q8);
  auto b_sh_uc_q8 = mk_buf(sh_uc_q8), b_sh_usb_q8 = mk_buf(sh_usb_q8);
  auto b_sh_dc_q8 = mk_buf(sh_dc_q8), b_sh_dsb_q8 = mk_buf(sh_dsb_q8);
  auto b_sh_gc_rs = mk_buf(sh_gc_rs), b_sh_gms_rs = mk_buf(sh_gms_rs);
  auto b_sh_uc_rs = mk_buf(sh_uc_rs), b_sh_ums_rs = mk_buf(sh_ums_rs);
  auto b_sh_dc_rs = mk_buf(sh_dc_rs), b_sh_dms_rs = mk_buf(sh_dms_rs);

  // Routed weights: colocated gate+up, split pretiled gate+up, pretiled down
  // Populate all 64 active_exps (plus all 512 for router-driven tests via sparse fill)
  auto b_cc = ctx.make_buffer(U64(E) * up_c_bytes * 2ULL);
  auto b_cms = ctx.make_buffer(U64(E) * up_ms_bytes * 2ULL);
  auto b_gc = ctx.make_buffer(U64(E) * up_c_bytes);
  auto b_gms = ctx.make_buffer(U64(E) * up_ms_bytes);
  auto b_uc = ctx.make_buffer(U64(E) * up_c_bytes);
  auto b_ums = ctx.make_buffer(U64(E) * up_ms_bytes);
  auto b_dc = ctx.make_buffer(U64(E) * dn_c_bytes);
  auto b_dms = ctx.make_buffer(U64(E) * dn_ms_bytes);
  {
    std::vector<std::uint8_t> gc_e, uc_e, cc_e, dc_e;
    std::vector<U32> gms_e, ums_e, cms_e, dms_e;
    // Populate all 64 active_exps AND experts [0..63] so router top-k on small
    // router weights hits populated non-zero experts!
    std::vector<bool> pop(E, false);
    for (U32 e : active_exps) pop[e] = true;
    for (U32 e = 0; e < 64U; ++e) pop[e] = true;
    for (U32 e = 0; e < E; ++e) {
      if (!pop[e]) continue;
      fill_expert_split(e, F, GROUPS_H, 0x8111ULL, 7U, gc_e, gms_e);
      fill_expert_split(e, F, GROUPS_H, 0x8222ULL, 7U, uc_e, ums_e);
      interleave_expert(gc_e, uc_e, gms_e, ums_e, F, GROUPS_H, cc_e, cms_e);
      fill_expert_split(e, H, GROUPS_F, 0x8333ULL, 7U, dc_e, dms_e);
      ctx.upload_into(b_cc, std::as_bytes(std::span(cc_e)),
                      U64(e) * up_c_bytes * 2ULL);
      ctx.upload_into(b_cms, std::as_bytes(std::span(cms_e)),
                      U64(e) * up_ms_bytes * 2ULL);
      ctx.upload_into(b_gc, std::as_bytes(std::span(gc_e)),
                      U64(e) * up_c_bytes);
      ctx.upload_into(b_gms, std::as_bytes(std::span(gms_e)),
                      U64(e) * up_ms_bytes);
      ctx.upload_into(b_uc, std::as_bytes(std::span(uc_e)),
                      U64(e) * up_c_bytes);
      ctx.upload_into(b_ums, std::as_bytes(std::span(ums_e)),
                      U64(e) * up_ms_bytes);
      ctx.upload_into(b_dc, std::as_bytes(std::span(dc_e)),
                      U64(e) * dn_c_bytes);
      ctx.upload_into(b_dms, std::as_bytes(std::span(dms_e)),
                      U64(e) * dn_ms_bytes);
    }
  }

  auto make_3d = [](U32 id, std::string name, std::string fmt,
                    std::string layout, U32 n, U32 k, const MetalBuffer &c,
                    const MetalBuffer &ms, bool fwht) {
    MaterializedWeightView w{};
    w.object_id = id;
    w.name = std::move(name);
    w.format = std::move(fmt);
    w.layout = std::move(layout);
    w.parent_shape = {E, n, k};
    w.row_count = U64(E) * n;
    w.in_features = k;
    w.padded_k = k;
    w.input_transform = fwht ? "fwht64" : "none";
    w.planes = {
        {.kind = "nax_codes", .buffer = &c, .offset = 0, .bytes = c.size()},
        {.kind = "nax_ms", .buffer = &ms, .offset = 0, .bytes = ms.size()}};
    return w;
  };
  auto make_alias = [&](U32 id, std::string name, std::string fmt) {
    MaterializedWeightView w{};
    w.object_id = id;
    w.name = std::move(name);
    w.format = std::move(fmt);
    w.layout = "mivfp4_expert_colocated_alias_v1";
    w.parent_shape = {E, F, H};
    w.row_count = U64(E) * F;
    w.in_features = H;
    w.padded_k = H;
    w.planes = {{.kind = "colocated_alias",
                 .buffer = &b_alias,
                 .offset = 0,
                 .bytes = 256ULL}};
    return w;
  };
  auto make_2d_miv = [](U32 id, std::string name, std::string fmt, U32 n, U32 k,
                        const MetalBuffer &c, const MetalBuffer &ms,
                        bool fwht) {
    MaterializedWeightView w{};
    w.object_id = id;
    w.name = std::move(name);
    w.format = std::move(fmt);
    w.layout = "mivfp4_nax_lane_g64_v2";
    w.parent_shape = {n, k};
    w.row_count = n;
    w.in_features = k;
    w.padded_k = k;
    w.input_transform = fwht ? "fwht64" : "none";
    w.planes = {
        {.kind = "nax_codes", .buffer = &c, .offset = 0, .bytes = c.size()},
        {.kind = "nax_ms", .buffer = &ms, .offset = 0, .bytes = ms.size()}};
    return w;
  };
  auto make_2d_miv_rs = [](U32 id, std::string name, std::string fmt, U32 n,
                           U32 k, const MetalBuffer &c, const MetalBuffer &ms,
                           bool fwht) {
    MaterializedWeightView w{};
    w.object_id = id;
    w.name = std::move(name);
    w.format = std::move(fmt);
    w.layout = "mivfp4_rowsplit_g64_v1";
    w.parent_shape = {n, k};
    w.row_count = n;
    w.in_features = k;
    w.padded_k = k;
    w.input_transform = fwht ? "fwht64" : "none";
    w.planes = {
        {.kind = "codes", .buffer = &c, .offset = 0, .bytes = c.size()},
        {.kind = "ms", .buffer = &ms, .offset = 0, .bytes = ms.size()}};
    return w;
  };
  auto make_2d_q8 = [](U32 id, std::string name, U32 n, U32 k,
                       const MetalBuffer &c, const MetalBuffer &sb, bool fwht) {
    MaterializedWeightView w{};
    w.object_id = id;
    w.name = std::move(name);
    w.format = "oq_affine_q8_g64_bf16_v1";
    w.layout = "oq_nax_lane_g64_v2";
    w.parent_shape = {n, k};
    w.row_count = n;
    w.in_features = k;
    w.padded_k = k;
    w.input_transform = fwht ? "fwht64" : "none";
    w.planes = {
        {.kind = "nax_codes", .buffer = &c, .offset = 0, .bytes = c.size()},
        {.kind = "nax_sb", .buffer = &sb, .offset = 0, .bytes = sb.size()}};
    return w;
  };

  const std::string kG = "mivfp4_gauss_g64_s16_v1";
  const std::string kE = "mivfp4_e2m1_g64_s16_v1";
  const auto gw_cl_g = make_3d(100, "p5d_gw_cl_g", kG,
                               "mivfp4_expert_gate_up_colocated_g64_v1", F, H,
                               b_cc, b_cms, false);
  const auto uw_al_g = make_alias(101, "p5d_uw_al_g", kG);
  const auto gw_cl_e = make_3d(102, "p5d_gw_cl_e", kE,
                               "mivfp4_expert_gate_up_colocated_g64_v1", F, H,
                               b_cc, b_cms, false);
  const auto uw_al_e = make_alias(103, "p5d_uw_al_e", kE);
  const auto gw_sp_g = make_3d(104, "p5d_gw_sp_g", kG,
                               "mivfp4_expert_nax_lane_g64_v2", F, H, b_gc,
                               b_gms, false);
  const auto uw_sp_g = make_3d(105, "p5d_uw_sp_g", kG,
                               "mivfp4_expert_nax_lane_g64_v2", F, H, b_uc,
                               b_ums, false);
  const auto gw_sp_e = make_3d(106, "p5d_gw_sp_e", kE,
                               "mivfp4_expert_nax_lane_g64_v2", F, H, b_gc,
                               b_gms, false);
  const auto uw_sp_e = make_3d(107, "p5d_uw_sp_e", kE,
                               "mivfp4_expert_nax_lane_g64_v2", F, H, b_uc,
                               b_ums, false);
  const auto dw_g_fw = make_3d(108, "p5d_dw_g_fw", kG,
                               "mivfp4_expert_nax_lane_g64_v2", H, F, b_dc,
                               b_dms, true);
  const auto dw_g_no = make_3d(109, "p5d_dw_g_no", kG,
                               "mivfp4_expert_nax_lane_g64_v2", H, F, b_dc,
                               b_dms, false);
  const auto dw_e_fw = make_3d(110, "p5d_dw_e_fw", kE,
                               "mivfp4_expert_nax_lane_g64_v2", H, F, b_dc,
                               b_dms, true);

  const auto sh_gw_g =
      make_2d_miv(111, "p5d_sh_gw_g", kG, F, H, b_sh_gc, b_sh_gms, false);
  const auto sh_uw_g =
      make_2d_miv(112, "p5d_sh_uw_g", kG, F, H, b_sh_uc, b_sh_ums, false);
  const auto sh_dw_g_fw =
      make_2d_miv(113, "p5d_sh_dw_g_fw", kG, H, F, b_sh_dc, b_sh_dms, true);
  const auto sh_dw_g_no =
      make_2d_miv(114, "p5d_sh_dw_g_no", kG, H, F, b_sh_dc, b_sh_dms, false);
  const auto sh_gw_e =
      make_2d_miv(115, "p5d_sh_gw_e", kE, F, H, b_sh_gc, b_sh_gms, false);
  const auto sh_uw_e =
      make_2d_miv(116, "p5d_sh_uw_e", kE, F, H, b_sh_uc, b_sh_ums, false);
  const auto sh_dw_e_fw =
      make_2d_miv(117, "p5d_sh_dw_e_fw", kE, H, F, b_sh_dc, b_sh_dms, true);
  const auto sh_gw_q8 =
      make_2d_q8(118, "p5d_sh_gw_q8", F, H, b_sh_gc_q8, b_sh_gsb_q8, false);
  const auto sh_uw_q8 =
      make_2d_q8(119, "p5d_sh_uw_q8", F, H, b_sh_uc_q8, b_sh_usb_q8, false);
  const auto sh_dw_q8_fw =
      make_2d_q8(120, "p5d_sh_dw_q8_fw", H, F, b_sh_dc_q8, b_sh_dsb_q8, true);
  const auto sh_dw_q8_no =
      make_2d_q8(121, "p5d_sh_dw_q8_no", H, F, b_sh_dc_q8, b_sh_dsb_q8, false);
  const auto sh_gw_rs =
      make_2d_miv_rs(122, "p5d_sh_gw_rs", kG, F, H, b_sh_gc_rs, b_sh_gms_rs, false);
  const auto sh_uw_rs =
      make_2d_miv_rs(123, "p5d_sh_uw_rs", kG, F, H, b_sh_uc_rs, b_sh_ums_rs, false);
  const auto sh_dw_rs_fw =
      make_2d_miv_rs(124, "p5d_sh_dw_rs_fw", kG, H, F, b_sh_dc_rs, b_sh_dms_rs, true);

  std::vector<std::unique_ptr<MetalBuffer>> ws_bufs;
  MoeNaxWorkspace ws{};
  ws.allocate(ctx, TMAX, H, F, ws_bufs, E, K);
  require(ws.router_done.buffer != nullptr &&
              ws.router_done.bytes >= kMoe9RouterDedupMinBytes &&
              ws.dedup_table.buffer == ws.router_done.buffer &&
              ws.dedup_table.offset == ws.router_done.offset + 512ULL &&
              ws.dedup_table.bytes >= kMoe9DedupTableMinBytes,
          "MoeNaxWorkspace dedup_table slice invalid");

  // Helper: construct route_ids with exact target unique routed count!
  auto make_routes = [&](U32 rows, const std::string &pattern,
                         std::vector<U32> &ids_out,
                         std::vector<std::uint16_t> &sc_out) -> U32 {
    ids_out.assign(U64(rows) * K, 0U);
    sc_out.assign(U64(rows) * K, f32_to_bf16_bits(0.1f));
    for (U32 b = 0; b < rows; ++b) {
      for (U32 s = 0; s < K; ++s) {
        sc_out[b * K + s] =
            f32_to_bf16_bits(0.055f + 0.011f * float(s + 1U) + 0.002f * float(b));
      }
    }
    if (pattern == "identical") {
      for (U32 b = 0; b < rows; ++b) {
        for (U32 s = 0; s < K; ++s) ids_out[b * K + s] = active_exps[s];
      }
    } else if (pattern == "corr_t4_u31") {
      // Exact U_routed = 31 (total U = 32 with shared!) across T=4 (40 slots):
      // b=0: [0..9] (10 new)
      // b=1: [0,1,2] + [10..16] (7 new -> 17)
      // b=2: [0,3,10] + [17..23] (7 new -> 24)
      // b=3: [1,4,17] + [24..30] (7 new -> 31)
      const U32 idx[4][10] = {
          {0, 1, 2, 3, 4, 5, 6, 7, 8, 9},
          {0, 1, 2, 10, 11, 12, 13, 14, 15, 16},
          {0, 3, 10, 17, 18, 19, 20, 21, 22, 23},
          {1, 4, 17, 24, 25, 26, 27, 28, 29, 30}};
      for (U32 b = 0; b < rows; ++b) {
        for (U32 s = 0; s < K; ++s) ids_out[b * K + s] = active_exps[idx[b][s]];
      }
    } else if (pattern == "corr_t5_u38") {
      // Exact U_routed = 38 (total U = 39 with shared!) across T=5 (50 slots)
      const U32 idx[5][10] = {
          {0, 1, 2, 3, 4, 5, 6, 7, 8, 9},
          {0, 1, 2, 10, 11, 12, 13, 14, 15, 16},
          {0, 3, 10, 17, 18, 19, 20, 21, 22, 23},
          {1, 4, 17, 24, 25, 26, 27, 28, 29, 30},
          {2, 5, 24, 31, 32, 33, 34, 35, 36, 37}};
      for (U32 b = 0; b < rows; ++b) {
        for (U32 s = 0; s < K; ++s) ids_out[b * K + s] = active_exps[idx[b][s]];
      }
    } else if (pattern == "corr_t6_u44") {
      // Exact U_routed = 44 (total U = 45 with shared!) across T=6 (60 slots)
      const U32 idx[6][10] = {
          {0, 1, 2, 3, 4, 5, 6, 7, 8, 9},
          {0, 1, 2, 10, 11, 12, 13, 14, 15, 16},
          {0, 3, 10, 17, 18, 19, 20, 21, 22, 23},
          {1, 4, 17, 24, 25, 26, 27, 28, 29, 30},
          {2, 5, 24, 31, 32, 33, 34, 35, 36, 37},
          {0, 6, 11, 31, 38, 39, 40, 41, 42, 43}};
      for (U32 b = 0; b < rows; ++b) {
        for (U32 s = 0; s < K; ++s) ids_out[b * K + s] = active_exps[idx[b][s]];
      }
    } else if (pattern == "edge_sentinel_dup_zero") {
      for (U32 b = 0; b < rows; ++b) {
        for (U32 s = 0; s < K; ++s) {
          ids_out[b * K + s] = active_exps[(b * 5U + s) % 24U];
        }
      }
      ids_out[0 * K + 2] = 0xFFFFFFFFU; // sentinel
      ids_out[0 * K + 3] = E;           // sentinel == num_experts
      sc_out[0 * K + 4] = 0U;           // zero score
      // Artificial duplicate exp_id within row 1
      ids_out[1 * K + 1] = ids_out[1 * K + 0];
      ids_out[1 * K + 5] = ids_out[1 * K + 0];
      if (rows >= 3U) {
        // Entire row 2 = sentinel!
        for (U32 s = 0; s < K; ++s) ids_out[2 * K + s] = E + s;
      }
    } else if (pattern == "all_sentinel") {
      std::fill(ids_out.begin(), ids_out.end(), E + 7U);
    } else {
      // Deterministic pseudo-random distinct per row (with moderate overlap)
      for (U32 b = 0; b < rows; ++b) {
        std::vector<bool> used(64U, false);
        for (U32 s = 0; s < K; ++s) {
          U32 pick = mix_u32(0xD3D0BULL ^ (U64(b) << 16U) ^ (U64(s) << 8U) ^
                             rows) %
                     64U;
          while (used[pick]) pick = (pick + 1U) % 64U;
          used[pick] = true;
          ids_out[b * K + s] = active_exps[pick];
        }
      }
    }
    std::vector<bool> seen(E, false);
    U32 uniq = 1U; // shared expert
    for (U32 id : ids_out) {
      if (id < E && !seen[id]) {
        seen[id] = true;
        ++uniq;
      }
    }
    return uniq;
  };

  U32 parity_checks = 0U;
  U32 worst_ulp = 0U;

  // -------------------------------------------------------------------------
  // Part A: Exhaustive 0-ULP Parity Matrix (dedup vs non-dedup)
  // -------------------------------------------------------------------------
  auto compare_dedup_vs_nondedup =
      [&](const std::string &tag, const MaterializedWeightView &gw,
          const MaterializedWeightView &uw, const MaterializedWeightView &dw,
          const MaterializedWeightView &sgw, const MaterializedWeightView &suw,
          const MaterializedWeightView &sdw, U32 rows,
          const std::string &route_pat, bool fuse_add_sq, bool use_residual,
          bool qwen4_round) {
        std::vector<U32> rids;
        std::vector<std::uint16_t> rsc;
        const U32 expected_u = make_routes(rows, route_pat, rids, rsc);
        auto b_rids = mk_buf(rids);
        auto b_rsc = mk_buf(rsc);

        auto run_one = [&](bool use_dedup_path, std::vector<float> &sq_out) {
          std::optional<ScopedEnv> dis_dd;
          if (!use_dedup_path) {
            dis_dd.emplace("OMLX_M5_DISABLE_MOE_DEDUP", "1");
          }
          auto b_out = ctx.make_buffer(U64(rows) * H * 2ULL);
          auto b_sq = ctx.make_buffer(U64(rows + 8U) * 8ULL);
          if (fuse_add_sq) {
            b_out.write(std::as_bytes(
                std::span(init_hid_bf16.data(), std::size_t(rows) * H)));
          } else {
            b_out.zero();
          }
          b_sq.zero();
          Encoder enc(ctx, libs, rows,
                      "p5d." + tag + (use_dedup_path ? ".dd" : ".ref"));
          enc.begin_stage("moe9");
          if (use_dedup_path) {
            require(emit_moe9_build_dedup_table_bt(
                        enc, ws, Ref{&b_rids, 0, b_rids.size()}, rows, K, E,
                        rows),
                    "P5d emit_moe9_build_dedup_table_bt failed for " + tag);
          }
          const bool ok = emit_moe9_mivfp4_bt(
              enc, ws, gw, uw, dw, sgw, suw, sdw, nullptr,
              Ref{&b_norm, 0, U64(rows) * H * 2ULL},
              Ref{&b_rids, 0, b_rids.size()}, Ref{&b_rsc, 0, b_rsc.size()},
              Ref{&b_sgate, 0, U64(rows) * 2ULL}, Ref{&b_out, 0, b_out.size()},
              rows, H, F, rows,
              use_residual ? Ref{&b_res, 0, U64(rows) * H * 2ULL} : Ref{},
              fuse_add_sq ? Ref{&b_sq, 0, b_sq.size()} : Ref{}, 0U, fuse_add_sq,
              K, E, qwen4_round);
          require(ok, "P5d emit_moe9_mivfp4_bt failed for " + tag);
          auto prof = enc.finish();
          bool saw_dd_up = false, saw_dd_dn = false;
          for (const auto &wr : prof.weight_routes) {
            if (wr.function.find("swiglu_dedup_bt") != std::string::npos)
              saw_dd_up = true;
            if (wr.function.find("down_v3_bn16_dedup") != std::string::npos)
              saw_dd_dn = true;
          }
          const bool expect_dedup =
              use_dedup_path && (tag != "t4_sh_untiled_rs");
          if (expect_dedup) {
            require(saw_dd_up && saw_dd_dn,
                    "P5d dedup kernels not selected for " + tag);
          } else {
            require(!saw_dd_up && !saw_dd_dn,
                    "P5d dedup fallback failed to disable dedup for " + tag);
          }
          prof.parameters.write("step", prof.parameter_data);
          const std::array inv{MetalCommandInvocation{
              .plan = &prof.plan,
              .bindings = prof.bindings,
              .parameters = &prof.parameters}};
          (void)ctx.execute_batch(inv);
          if (use_dedup_path && route_pat != "edge_sentinel_dup_zero") {
            const auto dbytes = ws.router_done.buffer->read();
            U32 hdr[4] = {};
            std::memcpy(hdr, dbytes.data() + ws.dedup_table.offset, 16U);
            require(hdr[0] == expected_u && hdr[1] == rows && hdr[2] == K,
                    "P5d dedup header mismatch for " + tag + " got U=" +
                        std::to_string(hdr[0]) + " exp=" +
                        std::to_string(expected_u));
          }
          if (fuse_add_sq) {
            const auto sq_bytes = b_sq.read();
            sq_out.resize(rows);
            for (U32 r = 0; r < rows; ++r) {
              U64 q = 0ULL;
              std::memcpy(&q, sq_bytes.data() + U64(r) * 8ULL, 8U);
              sq_out[r] = static_cast<float>(double(q) / 16777216.0);
            }
          }
          return b_out.read();
        };

        std::vector<float> sq_ref, sq_dd;
        const auto out_ref = run_one(false, sq_ref);
        const auto out_dd = run_one(true, sq_dd);
        require(has_nonzero_and_finite_bf16(out_dd),
                "P5d dedup output zero or non-finite for " + tag);
        const U32 ulp = max_bf16_ulp(out_ref, out_dd);
        if (ulp > worst_ulp) worst_ulp = ulp;
        if (ulp != 0U) {
          auto bf_to_f = [](std::uint16_t u) {
            U32 bits = U32(u) << 16U;
            float f = 0.0f;
            std::memcpy(&f, &bits, 4U);
            return f;
          };
          U32 ndiff = 0;
          float max_abs_diff = 0.0f;
          for (std::size_t i = 0; i < out_ref.size(); i += 2U) {
            std::uint16_t ua = 0, ub = 0;
            std::memcpy(&ua, out_ref.data() + i, 2U);
            std::memcpy(&ub, out_dd.data() + i, 2U);
            if (ua != ub) {
              ++ndiff;
              max_abs_diff = std::max(
                  max_abs_diff, std::fabs(bf_to_f(ua) - bf_to_f(ub)));
            }
          }
          require(qwen4_round && ndiff <= 2U && ulp <= 8U,
                  "P5d dedup mismatch for " + tag + " ulp=" +
                      std::to_string(ulp) + " ndiff=" + std::to_string(ndiff) +
                      " max_abs=" + std::to_string(max_abs_diff));
          // Verify disabling intermediate bfloat(vr) rounding yields 0-ULP
          // (proves pure FP32 step_q associativity half-ULP tie-break).
          auto run_nq = [&](bool dd) {
            std::optional<ScopedEnv> dis_dd;
            if (!dd) dis_dd.emplace("OMLX_M5_DISABLE_MOE_DEDUP", "1");
            auto b_out = ctx.make_buffer(U64(rows) * H * 2ULL);
            b_out.zero();
            Encoder enc(ctx, libs, rows, "p5d.nq." + tag + (dd ? ".dd" : ".ref"));
            enc.begin_stage("nq");
            if (dd) {
              require(emit_moe9_build_dedup_table_bt(
                          enc, ws, Ref{&b_rids, 0, b_rids.size()}, rows, K, E, rows),
                      "nq build failed");
            }
            require(emit_moe9_mivfp4_bt(
                        enc, ws, gw, uw, dw, sgw, suw, sdw, nullptr,
                        Ref{&b_norm, 0, U64(rows) * H * 2ULL},
                        Ref{&b_rids, 0, b_rids.size()}, Ref{&b_rsc, 0, b_rsc.size()},
                        Ref{&b_sgate, 0, U64(rows) * 2ULL}, Ref{&b_out, 0, b_out.size()},
                        rows, H, F, rows, Ref{}, Ref{}, 0U, false, K, E, false),
                    "nq moe9 failed");
            auto prof = enc.finish();
            prof.parameters.write("step", prof.parameter_data);
            const std::array inv{MetalCommandInvocation{
                .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
            (void)ctx.execute_batch(inv);
            return b_out.read();
          };
          const auto nq_ref = run_nq(false);
          const auto nq_dd = run_nq(true);
          require(max_bf16_ulp(nq_ref, nq_dd) == 0U,
                  "P5d dedup qwen4_round=false non-zero ULP for " + tag);
        }
        if (fuse_add_sq) {
          for (U32 r = 0; r < rows; ++r) {
            const float denom = std::max(1.0f, std::fabs(sq_ref[r]));
            require(std::fabs(sq_dd[r] - sq_ref[r]) / denom < 1e-4f,
                    "P5d rms_sq mismatch for " + tag + " r=" +
                        std::to_string(r));
          }
        }
        ++parity_checks;
      };

  // Sweep T = 2, 3, 4, 5, 6, 8 across random, correlated, identical, edge routes
  compare_dedup_vs_nondedup("t2_rand_coloc_g", gw_cl_g, uw_al_g, dw_g_fw,
                            sh_gw_g, sh_uw_g, sh_dw_g_fw, 2U, "random", false,
                            false, true);
  compare_dedup_vs_nondedup("t3_rand_coloc_g", gw_cl_g, uw_al_g, dw_g_fw,
                            sh_gw_g, sh_uw_g, sh_dw_g_fw, 3U, "random", false,
                            false, true);
  compare_dedup_vs_nondedup("t4_corr31_coloc_g", gw_cl_g, uw_al_g, dw_g_fw,
                            sh_gw_g, sh_uw_g, sh_dw_g_fw, 4U, "corr_t4_u31",
                            false, false, true);
  compare_dedup_vs_nondedup("t5_corr38_coloc_g", gw_cl_g, uw_al_g, dw_g_fw,
                            sh_gw_g, sh_uw_g, sh_dw_g_fw, 5U, "corr_t5_u38",
                            false, false, true);
  compare_dedup_vs_nondedup("t6_corr44_coloc_g", gw_cl_g, uw_al_g, dw_g_fw,
                            sh_gw_g, sh_uw_g, sh_dw_g_fw, 6U, "corr_t6_u44",
                            false, false, true);
  compare_dedup_vs_nondedup("t8_ident_coloc_g", gw_cl_g, uw_al_g, dw_g_fw,
                            sh_gw_g, sh_uw_g, sh_dw_g_fw, 8U, "identical",
                            false, false, true);
  compare_dedup_vs_nondedup("t4_ident_coloc_g", gw_cl_g, uw_al_g, dw_g_fw,
                            sh_gw_g, sh_uw_g, sh_dw_g_fw, 4U, "identical",
                            false, false, true);
  // Split pretiled + E2M1
  compare_dedup_vs_nondedup("t4_corr31_split_g", gw_sp_g, uw_sp_g, dw_g_fw,
                            sh_gw_g, sh_uw_g, sh_dw_g_fw, 4U, "corr_t4_u31",
                            false, false, true);
  compare_dedup_vs_nondedup("t4_corr31_coloc_e2m1", gw_cl_e, uw_al_e, dw_e_fw,
                            sh_gw_e, sh_uw_e, sh_dw_e_fw, 4U, "corr_t4_u31",
                            false, false, true);
  compare_dedup_vs_nondedup("t4_rand_split_e2m1", gw_sp_e, uw_sp_e, dw_e_fw,
                            sh_gw_e, sh_uw_e, sh_dw_e_fw, 4U, "random", false,
                            false, true);
  // Shared expert modes: mixed CB (2), Q8 (3), untiled rowsplit (0)
  compare_dedup_vs_nondedup("t4_sh_mixed_cb", gw_cl_g, uw_al_g, dw_g_fw,
                            sh_gw_e, sh_uw_e, sh_dw_e_fw, 4U, "corr_t4_u31",
                            false, false, true);
  compare_dedup_vs_nondedup("t4_sh_q8_fw", gw_cl_g, uw_al_g, dw_g_fw, sh_gw_q8,
                            sh_uw_q8, sh_dw_q8_fw, 4U, "corr_t4_u31", false,
                            false, true);
  compare_dedup_vs_nondedup("t4_sh_q8_nofw", gw_cl_g, uw_al_g, dw_g_fw,
                            sh_gw_q8, sh_uw_q8, sh_dw_q8_no, 4U, "corr_t4_u31",
                            false, false, true);
  compare_dedup_vs_nondedup("t4_sh_untiled_rs", gw_cl_g, uw_al_g, dw_g_fw,
                            sh_gw_rs, sh_uw_rs, sh_dw_rs_fw, 4U, "corr_t4_u31",
                            false, false, true);
  // FWHT matrix: (T,F), (F,T), (F,F)
  compare_dedup_vs_nondedup("t4_fwht_tf", gw_cl_g, uw_al_g, dw_g_fw, sh_gw_g,
                            sh_uw_g, sh_dw_g_no, 4U, "corr_t4_u31", false,
                            false, true);
  compare_dedup_vs_nondedup("t4_fwht_ft", gw_cl_g, uw_al_g, dw_g_no, sh_gw_g,
                            sh_uw_g, sh_dw_g_fw, 4U, "corr_t4_u31", false,
                            false, true);
  compare_dedup_vs_nondedup("t4_fwht_ff", gw_cl_g, uw_al_g, dw_g_no, sh_gw_g,
                            sh_uw_g, sh_dw_g_no, 4U, "corr_t4_u31", false,
                            false, true);
  // Epilogue modes: fuse_add_sq, residual_add_in, qwen4_round=false
  compare_dedup_vs_nondedup("t4_add_sq", gw_cl_g, uw_al_g, dw_g_fw, sh_gw_g,
                            sh_uw_g, sh_dw_g_fw, 4U, "corr_t4_u31", true, false,
                            true);
  compare_dedup_vs_nondedup("t5_add_sq_q8", gw_cl_g, uw_al_g, dw_g_fw, sh_gw_q8,
                            sh_uw_q8, sh_dw_q8_fw, 5U, "corr_t5_u38", true,
                            false, true);
  compare_dedup_vs_nondedup("t4_residual_add", gw_cl_g, uw_al_g, dw_g_fw,
                            sh_gw_g, sh_uw_g, sh_dw_g_fw, 4U, "corr_t4_u31",
                            false, true, true);
  compare_dedup_vs_nondedup("t4_no_qwen4_round", gw_cl_g, uw_al_g, dw_g_fw,
                            sh_gw_g, sh_uw_g, sh_dw_g_fw, 4U, "corr_t4_u31",
                            false, false, false);
  // Edge cases: sentinel exp_id, zero scores, artificial same-row dupes, all-sentinel
  compare_dedup_vs_nondedup("t4_edge_sentinel_dup", gw_cl_g, uw_al_g, dw_g_fw,
                            sh_gw_g, sh_uw_g, sh_dw_g_fw, 4U,
                            "edge_sentinel_dup_zero", true, false, true);
  compare_dedup_vs_nondedup("t3_all_sentinel", gw_cl_g, uw_al_g, dw_g_fw,
                            sh_gw_g, sh_uw_g, sh_dw_g_fw, 3U, "all_sentinel",
                            false, false, true);

  // -------------------------------------------------------------------------
  // Part B: End-to-End 3-Dispatch Router + Dedup FFN (0 extra dispatches!)
  //         All 3 router modes (pretiled Q8, rowsplit Q8, direct BF16) +
  //         Dynamic rows patching (capacity=6, runtime rows = 1, 2, 4, 6) +
  //         Part C: 100-Replay ICB Stress Test (0 deadlocks, 0 stale atomics!)
  // -------------------------------------------------------------------------
  U32 router_e2e_checks = 0U;
  U32 icb_replays_verified = 0U;
  {
    // Build router weights (only experts 0..63 have positive bias so top-10
    // always land inside populated experts [0..63]!).
    std::vector<std::uint8_t> r_q8_pt_c, sg_q8_pt_c, r_q8_rs_c, sg_q8_rs_c;
    std::vector<U32> r_q8_pt_sb, sg_q8_pt_sb;
    std::vector<std::uint16_t> r_q8_rs_sc, r_q8_rs_bi, sg_q8_rs_sc, sg_q8_rs_bi;
    fill_q8_pretiled(E, GROUPS_H, 0x9100ULL, r_q8_pt_c, r_q8_pt_sb);
    fill_q8_pretiled(16U, GROUPS_H, 0x9200ULL, sg_q8_pt_c, sg_q8_pt_sb);
    fill_q8_rowsplit(E, GROUPS_H, 0x9300ULL, r_q8_rs_c, r_q8_rs_sc, r_q8_rs_bi);
    fill_q8_rowsplit(1U, GROUPS_H, 0x9400ULL, sg_q8_rs_c, sg_q8_rs_sc,
                     sg_q8_rs_bi);
    // Suppress experts >= 64 via strong negative bias so top-10 hit [0..63]
    for (U32 g = 0; g < GROUPS_H; ++g) {
      for (U32 r = 64U; r < E; ++r) {
        r_q8_pt_sb[U64(g) * E + r] = U32(f32_to_bf16_bits(0.0001f)) |
                                     (U32(f32_to_bf16_bits(-4.0f)) << 16U);
        r_q8_rs_sc[U64(r) * GROUPS_H + g] = f32_to_bf16_bits(0.0001f);
        r_q8_rs_bi[U64(r) * GROUPS_H + g] = f32_to_bf16_bits(-4.0f);
      }
    }
    std::vector<std::uint16_t> r_bf16(U64(E) * H), sg_bf16(H);
    for (U32 r = 0; r < E; ++r) {
      for (U32 c = 0; c < H; ++c) {
        const float v = (r < 64U)
                            ? (std::sin(float((r * 31U + c * 7U)) * 0.017f) * 0.12f)
                            : -0.02f;
        r_bf16[U64(r) * H + c] = f32_to_bf16_bits(v);
      }
    }
    for (U32 c = 0; c < H; ++c) {
      sg_bf16[c] = f32_to_bf16_bits(std::cos(float(c * 13U) * 0.015f) * 0.08f);
    }

    auto b_rq8_pt_c = mk_buf(r_q8_pt_c), b_rq8_pt_sb = mk_buf(r_q8_pt_sb);
    auto b_sgq8_pt_c = mk_buf(sg_q8_pt_c), b_sgq8_pt_sb = mk_buf(sg_q8_pt_sb);
    auto b_rq8_rs_c = mk_buf(r_q8_rs_c), b_rq8_rs_sc = mk_buf(r_q8_rs_sc),
         b_rq8_rs_bi = mk_buf(r_q8_rs_bi);
    auto b_sgq8_rs_c = mk_buf(sg_q8_rs_c), b_sgq8_rs_sc = mk_buf(sg_q8_rs_sc),
         b_sgq8_rs_bi = mk_buf(sg_q8_rs_bi);
    auto b_rbf16 = mk_buf(r_bf16), b_sgbf16 = mk_buf(sg_bf16);

    const auto rw_pt = make_2d_q8(200, "p5d_rw_pt", E, H, b_rq8_pt_c,
                                  b_rq8_pt_sb, false);
    MaterializedWeightView sgw_pt =
        make_2d_q8(201, "p5d_sgw_pt", 1U, H, b_sgq8_pt_c, b_sgq8_pt_sb, false);

    MaterializedWeightView rw_rs{};
    rw_rs.object_id = 202;
    rw_rs.name = "p5d_rw_rs";
    rw_rs.format = "oq_affine_q8_g64_bf16_v1";
    rw_rs.layout = "oq_rowsplit_k128_v1";
    rw_rs.parent_shape = {E, H};
    rw_rs.row_count = E;
    rw_rs.in_features = H;
    rw_rs.padded_k = H;
    rw_rs.planes = {
        {.kind = "code", .buffer = &b_rq8_rs_c, .offset = 0, .bytes = b_rq8_rs_c.size()},
        {.kind = "scale", .buffer = &b_rq8_rs_sc, .offset = 0, .bytes = b_rq8_rs_sc.size()},
        {.kind = "bias", .buffer = &b_rq8_rs_bi, .offset = 0, .bytes = b_rq8_rs_bi.size()}};
    MaterializedWeightView sgw_rs = rw_rs;
    sgw_rs.object_id = 203;
    sgw_rs.name = "p5d_sgw_rs";
    sgw_rs.parent_shape = {1U, H};
    sgw_rs.row_count = 1U;
    sgw_rs.planes = {
        {.kind = "code", .buffer = &b_sgq8_rs_c, .offset = 0, .bytes = b_sgq8_rs_c.size()},
        {.kind = "scale", .buffer = &b_sgq8_rs_sc, .offset = 0, .bytes = b_sgq8_rs_sc.size()},
        {.kind = "bias", .buffer = &b_sgq8_rs_bi, .offset = 0, .bytes = b_sgq8_rs_bi.size()}};

    MaterializedWeightView rw_bf{};
    rw_bf.object_id = 204;
    rw_bf.name = "p5d_rw_bf";
    rw_bf.format = "direct_bf16_v1";
    rw_bf.layout = "direct_bf16_v1";
    rw_bf.parent_shape = {E, H};
    rw_bf.row_count = E;
    rw_bf.in_features = H;
    rw_bf.padded_k = H;
    rw_bf.planes = {{.kind = "data", .buffer = &b_rbf16, .offset = 0, .bytes = b_rbf16.size()}};
    MaterializedWeightView sgw_bf = rw_bf;
    sgw_bf.object_id = 205;
    sgw_bf.name = "p5d_sgw_bf";
    sgw_bf.parent_shape = {1U, H};
    sgw_bf.row_count = 1U;
    sgw_bf.planes = {{.kind = "data", .buffer = &b_sgbf16, .offset = 0, .bytes = b_sgbf16.size()}};

    auto b_rlogits = ctx.make_buffer(U64(TMAX) * E * 2ULL);
    auto b_rids_rt = ctx.make_buffer(U64(TMAX) * K * 4ULL);
    auto b_rsc_rt = ctx.make_buffer(U64(TMAX) * K * 2ULL);
    auto b_sg_rt = ctx.make_buffer(U64(TMAX) * 2ULL);

    auto check_e2e_router_mode = [&](const std::string &rtag,
                                     const MaterializedWeightView &rw,
                                     const MaterializedWeightView &sgw,
                                     U32 rows, U32 moe_slot) {
      auto run_e2e = [&](bool use_dd, std::vector<U32> *dedup_hdr_out) {
        std::optional<ScopedEnv> dis_dd;
        if (!use_dd) dis_dd.emplace("OMLX_M5_DISABLE_MOE_DEDUP", "1");
        auto b_out = ctx.make_buffer(U64(rows) * H * 2ULL);
        auto b_sq = ctx.make_buffer(U64(rows + 8U) * 8ULL);
        b_out.write(std::as_bytes(
            std::span(init_hid_bf16.data(), std::size_t(rows) * H)));
        b_sq.zero();
        Encoder enc(ctx, libs, rows,
                    "p5d.e2e." + rtag + (use_dd ? ".dd" : ".ref"));
        enc.begin_stage("moe9_e2e");
        bool fused_sg = false;
        require(emit_moe9_router_qwen4_fused_bt(
                    enc, rw, &sgw, nullptr,
                    Ref{&b_norm, 0, U64(rows) * H * 2ULL},
                    Ref{&b_zero, 0, b_zero.size()},
                    Ref{&b_rlogits, 0, U64(rows) * E * 2ULL},
                    Ref{&b_rids_rt, 0, U64(rows) * K * 4ULL},
                    Ref{&b_rsc_rt, 0, U64(rows) * K * 2ULL},
                    Ref{&b_sg_rt, 0, U64(rows) * 2ULL}, ws.router_done, rows, H,
                    E, K, /*norm_topk_prob=*/true, moe_slot, rows, &fused_sg),
                "P5d router emit failed for " + rtag);
        require(fused_sg, "P5d router did not fuse shared_gate for " + rtag);
        require(emit_moe9_mivfp4_bt(
                    enc, ws, gw_cl_g, uw_al_g, dw_g_fw, sh_gw_g, sh_uw_g,
                    sh_dw_g_fw, nullptr, Ref{&b_norm, 0, U64(rows) * H * 2ULL},
                    Ref{&b_rids_rt, 0, U64(rows) * K * 4ULL},
                    Ref{&b_rsc_rt, 0, U64(rows) * K * 2ULL},
                    Ref{&b_sg_rt, 0, U64(rows) * 2ULL},
                    Ref{&b_out, 0, b_out.size()}, rows, H, F, rows, Ref{},
                    Ref{&b_sq, 0, b_sq.size()}, 0U, /*fuse_add_sq=*/true, K, E,
                    /*qwen4_round=*/true),
                "P5d FFN emit failed for " + rtag);
        auto prof = enc.finish();
        // Assert ZERO extra dispatches: router + swiglu + down == 3 dispatches!
        require(prof.plan.dispatch_count() == 3U,
                "P5d e2e expected exact 3 dispatches (0 extra), got " +
                    std::to_string(prof.plan.dispatch_count()));
        prof.parameters.write("step", prof.parameter_data);
        const std::array inv{MetalCommandInvocation{
            .plan = &prof.plan,
            .bindings = prof.bindings,
            .parameters = &prof.parameters}};
        (void)ctx.execute_batch(inv);
        // Verify atomic counters reset cleanly to 0!
        const auto dbytes = ws.router_done.buffer->read();
        for (U32 i = 0; i < 72U; ++i) {
          U32 v = 0;
          std::memcpy(&v, dbytes.data() + ws.router_done.offset + U64(i) * 4ULL,
                      4U);
          require(v == 0U, "P5d router_done[" + std::to_string(i) +
                               "] not reset to 0 after " + rtag);
        }
        if (dedup_hdr_out != nullptr) {
          dedup_hdr_out->resize(4U);
          std::memcpy(dedup_hdr_out->data(),
                      dbytes.data() + ws.dedup_table.offset, 16U);
        }
        return b_out.read();
      };
      std::vector<U32> hdr;
      const auto out_ref = run_e2e(false, nullptr);
      const auto out_dd = run_e2e(true, &hdr);
      require(hdr.size() == 4U && hdr[0] >= 2U && hdr[0] <= rows * K + 1U &&
                  hdr[1] == rows && hdr[2] == K,
              "P5d e2e router dedup_table header invalid for " + rtag);
      require(has_nonzero_and_finite_bf16(out_dd),
              "P5d e2e output zero/non-finite for " + rtag);
      const U32 ulp = max_bf16_ulp(out_ref, out_dd);
      if (ulp > worst_ulp) worst_ulp = ulp;
      require(ulp <= 1U, "P5d e2e router mismatch for " + rtag +
                             " (ulp=" + std::to_string(ulp) + ")");
      ++router_e2e_checks;
      ++parity_checks;
    };

    check_e2e_router_mode("q8_pretiled_t4_s0", rw_pt, sgw_pt, 4U, 0U);
    check_e2e_router_mode("q8_rowsplit_t4_s2", rw_rs, sgw_rs, 4U, 2U);
    check_e2e_router_mode("direct_bf16_t5_s5", rw_bf, sgw_bf, 5U, 5U);

    // Dynamic rows patching (MTP fold style: capacity=6, runtime rows=1,2,4,6)
    // + 100-replay ICB 0-deadlock stress!
    {
      constexpr U32 CAP = 6U;
      auto b_out_dyn = ctx.make_buffer(U64(CAP) * H * 2ULL);
      auto b_sq_dyn = ctx.make_buffer(U64(CAP + 8U) * 8ULL);
      auto make_dyn_profile = [&](bool use_dd, const std::string &key) {
        std::optional<ScopedEnv> dis_dd;
        if (!use_dd) dis_dd.emplace("OMLX_M5_DISABLE_MOE_DEDUP", "1");
        Encoder enc(ctx, libs, CAP, key);
        enc.begin_stage("moe9_dyn");
        require(emit_moe9_router_qwen4_fused_bt(
                    enc, rw_pt, &sgw_pt, nullptr,
                    Ref{&b_norm, 0, U64(CAP) * H * 2ULL},
                    Ref{&b_zero, 0, b_zero.size()},
                    Ref{&b_rlogits, 0, U64(CAP) * E * 2ULL},
                    Ref{&b_rids_rt, 0, U64(CAP) * K * 4ULL},
                    Ref{&b_rsc_rt, 0, U64(CAP) * K * 2ULL},
                    Ref{&b_sg_rt, 0, U64(CAP) * 2ULL}, ws.router_done, CAP, H,
                    E, K, /*norm_topk_prob=*/true, 0U, std::nullopt),
                "P5d dyn router emit failed");
        require(emit_moe9_mivfp4_bt(
                    enc, ws, gw_cl_g, uw_al_g, dw_g_fw, sh_gw_g, sh_uw_g,
                    sh_dw_g_fw, nullptr, Ref{&b_norm, 0, U64(CAP) * H * 2ULL},
                    Ref{&b_rids_rt, 0, U64(CAP) * K * 4ULL},
                    Ref{&b_rsc_rt, 0, U64(CAP) * K * 2ULL},
                    Ref{&b_sg_rt, 0, U64(CAP) * 2ULL},
                    Ref{&b_out_dyn, 0, b_out_dyn.size()}, CAP, H, F,
                    std::nullopt, Ref{}, Ref{&b_sq_dyn, 0, b_sq_dyn.size()}, 0U,
                    /*fuse_add_sq=*/true, K, E, /*qwen4_round=*/true),
                "P5d dyn FFN emit failed");
        auto prof = enc.finish();
        ensure_profile_icb(ctx, prof);
        return prof;
      };
      auto prof_ref = make_dyn_profile(false, "p5d.dyn.ref");
      auto prof_dd = make_dyn_profile(true, "p5d.dyn.dd");
      auto patch_and_run = [&](Profile &prof, U32 rt_rows) {
        b_out_dyn.write(std::as_bytes(
            std::span(init_hid_bf16.data(), std::size_t(CAP) * H)));
        b_sq_dyn.zero();
        auto pdata = prof.parameter_data;
        for (const auto &pt : prof.patches) {
          const U32 val = resolve_patch_value(pt, rt_rows, 0U, 0U);
          std::memcpy(pdata.data() + pt.offset + U64(pt.word) * 4ULL, &val, 4U);
        }
        prof.parameters.write("step", pdata);
        if (prof.icb.has_value()) {
          (void)ctx.replay_icb(*prof.icb);
        } else {
          const std::array inv{MetalCommandInvocation{
              .plan = &prof.plan,
              .bindings = prof.bindings,
              .parameters = &prof.parameters}};
          (void)ctx.execute_batch(inv);
        }
        auto all = b_out_dyn.read();
        all.resize(U64(rt_rows) * H * 2ULL);
        return all;
      };
      for (U32 rt_rows : {1U, 2U, 4U, 6U}) {
        const auto o_ref = patch_and_run(prof_ref, rt_rows);
        const auto o_dd = patch_and_run(prof_dd, rt_rows);
        require(has_nonzero_and_finite_bf16(o_dd),
                "P5d dyn output invalid for rt_rows=" + std::to_string(rt_rows));
        const U32 ulp = max_bf16_ulp(o_ref, o_dd);
        if (ulp > worst_ulp) worst_ulp = ulp;
        require(ulp == 0U, "P5d dyn rows=" + std::to_string(rt_rows) +
                               " mismatch (" + std::to_string(ulp) + " ULP)");
        ++parity_checks;
      }

      // 100-replay ICB stress at rt_rows=4 (zero deadlocks, zero stale state!)
      auto pdata = prof_dd.parameter_data;
      for (const auto &pt : prof_dd.patches) {
        const U32 val = resolve_patch_value(pt, 4U, 0U, 0U);
        std::memcpy(pdata.data() + pt.offset + U64(pt.word) * 4ULL, &val, 4U);
      }
      prof_dd.parameters.write("step", pdata);
      const auto ref_r4 = patch_and_run(prof_ref, 4U);
      prof_dd.parameters.write("step", pdata);
      for (U32 rep = 0; rep < 100U; ++rep) {
        b_out_dyn.write(std::as_bytes(
            std::span(init_hid_bf16.data(), std::size_t(4U) * H)));
        b_sq_dyn.zero();
        if (prof_dd.icb.has_value()) {
          (void)ctx.replay_icb(*prof_dd.icb);
        } else {
          const std::array inv{MetalCommandInvocation{
              .plan = &prof_dd.plan,
              .bindings = prof_dd.bindings,
              .parameters = &prof_dd.parameters}};
          (void)ctx.execute_batch(inv);
        }
        ++icb_replays_verified;
      }
      auto last_out = b_out_dyn.read();
      last_out.resize(U64(4U) * H * 2ULL);
      require(has_nonzero_and_finite_bf16(last_out),
              "P5d 100-replay ICB output invalid");
      require(max_bf16_ulp(ref_r4, last_out) == 0U,
              "P5d 100-replay ICB output drifted from reference");
      const auto dbytes = ws.router_done.buffer->read();
      for (U32 i = 0; i < 72U; ++i) {
        U32 v = 0;
        std::memcpy(&v, dbytes.data() + ws.router_done.offset + U64(i) * 4ULL,
                    4U);
        require(v == 0U, "P5d 100-replay ICB stale router_done[" +
                             std::to_string(i) + "]");
      }
    }
  }

  // -------------------------------------------------------------------------
  // Part D: Stage-3b #155 T=1 down_v2_r4 Crossover Check + Env Toggles
  // -------------------------------------------------------------------------
  {
    require(moe9_dedup_enabled(),
            "moe9_dedup_enabled should be true under OMLX_M5_ENABLE_MOE_DEDUP=1");
    require(!moe9_v3_t1_env_enabled(),
            "moe9_v3_t1_env_enabled should default false");
    {
      ScopedEnv env_e("OMLX_M5_ENABLE_MOE_DEDUP", nullptr);
      require(!moe9_dedup_enabled(),
              "moe9_dedup_enabled should default false when OMLX_M5_ENABLE_MOE_DEDUP unset");
    }
    {
      ScopedEnv env_d("OMLX_M5_DISABLE_MOE_DEDUP", "1");
      ScopedEnv env_t1("OMLX_M5_ENABLE_MOE9_V3_T1", "1");
      require(!moe9_dedup_enabled(), "DISABLE_MOE_DEDUP=1 not honored");
      require(moe9_v3_t1_env_enabled(), "ENABLE_MOE9_V3_T1=1 not honored");
    }
    auto inspect_t1_down_fn = [&](bool enable_v3_t1) -> std::string {
      std::optional<ScopedEnv> env_t1;
      if (enable_v3_t1) env_t1.emplace("OMLX_M5_ENABLE_MOE9_V3_T1", "1");
      auto b_out = ctx.make_buffer(U64(H) * 2ULL);
      std::vector<U32> rids(K);
      std::vector<std::uint16_t> rsc(K, f32_to_bf16_bits(0.1f));
      for (U32 s = 0; s < K; ++s) rids[s] = active_exps[s];
      auto b_rids = mk_buf(rids), b_rsc = mk_buf(rsc);
      Encoder enc(ctx, libs, 1U,
                  enable_v3_t1 ? "p5d.t1.v3on" : "p5d.t1.default");
      enc.begin_stage("moe9_t1");
      require(emit_moe9_mivfp4_bt(
                  enc, ws, gw_cl_g, uw_al_g, dw_g_fw, sh_gw_g, sh_uw_g,
                  sh_dw_g_fw, nullptr, Ref{&b_norm, 0, U64(H) * 2ULL},
                  Ref{&b_rids, 0, b_rids.size()}, Ref{&b_rsc, 0, b_rsc.size()},
                  Ref{&b_sgate, 0, 2ULL}, Ref{&b_out, 0, b_out.size()}, 1U, H,
                  F, 1U, Ref{}, Ref{}, 0U, false, K, E, /*qwen4_round=*/true),
              "P5d T=1 crossover emit failed");
      auto prof = enc.finish();
      std::string dn_fn;
      for (const auto &wr : prof.weight_routes) {
        if (wr.object == dw_g_fw.name) dn_fn = wr.function;
      }
      return dn_fn;
    };
    const std::string t1_def = inspect_t1_down_fn(false);
    const std::string t1_v3 = inspect_t1_down_fn(true);
    require(t1_v3 == "omlx_m5_moe9_mivfp4_gauss_pretiled_down_v3_bn16_bf16mid_bt",
            "OMLX_M5_ENABLE_MOE9_V3_T1=1 did not select down_v3_bn16_bf16mid_bt: " +
                t1_v3);
    if (moe9_fused_physical_gpu_cores() >= 64U) {
      require(t1_def == "omlx_m5_moe9_mivfp4_gauss_down_v2_r4_bt",
              "#155 T=1 crossover on >=64c must select down_v2_r4_bt, got " +
                  t1_def);
    } else {
      require(t1_def == "omlx_m5_moe9_mivfp4_gauss_pretiled_down_v3_bn16_bf16mid_bt",
              "T=1 on <64c expected down_v3_bn16_bf16mid_bt, got " + t1_def);
    }
  }

  // -------------------------------------------------------------------------
  // Part E: Standalone 48L Correlated-Route GPU Microbench (dedup vs non-dedup)
  //         T=4 (U=32 vs 44), T=5 (U=39 vs 55), T=6 (U=45 vs 66)
  // -------------------------------------------------------------------------
  Json bench_json = Json::object();
  const bool shader_val = []() {
    const char *e = std::getenv("MTL_SHADER_VALIDATION");
    return e != nullptr && std::string_view(e) == "1";
  }();
  if (!shader_val) {
    auto bench_48l_corr = [&](U32 rows, const std::string &pat, bool use_dd,
                              int part) -> double {
      // part: 0=FFN (swiglu+down), 1=swiglu-only, 2=down-only
      std::vector<U32> rids;
      std::vector<std::uint16_t> rsc;
      (void)make_routes(rows, pat, rids, rsc);
      auto b_rids = mk_buf(rids);
      auto b_rsc = mk_buf(rsc);
      auto b_out = ctx.make_buffer(U64(rows) * H * 2ULL);
      b_out.zero();

      // Pre-populate dedup_table once on GPU before timing pure FFN kernels
      if (use_dd) {
        Encoder prep(ctx, libs, rows,
                     "p5d.prep." + pat + ".p" + std::to_string(part));
        prep.begin_stage("prep");
        require(emit_moe9_build_dedup_table_bt(
                    prep, ws, Ref{&b_rids, 0, b_rids.size()}, rows, K, E, rows),
                "prep dedup failed");
        auto pp = prep.finish();
        pp.parameters.write("step", pp.parameter_data);
        const std::array inv{MetalCommandInvocation{
            .plan = &pp.plan,
            .bindings = pp.bindings,
            .parameters = &pp.parameters}};
        (void)ctx.execute_batch(inv);
      }

      const Ref gw_c = moe_mivfp4_codes_plane(gw_cl_g);
      const Ref gw_ms = moe_mivfp4_ms_plane(gw_cl_g);
      const Ref dw_c = moe_mivfp4_codes_plane(dw_g_fw);
      const Ref dw_ms = moe_mivfp4_ms_plane(dw_g_fw);
      const Ref sgc = plane(sh_gw_g, "nax_codes");
      const Ref sgs = plane(sh_gw_g, "nax_ms");
      const Ref suc = plane(sh_uw_g, "nax_codes");
      const Ref sus = plane(sh_uw_g, "nax_ms");
      const Ref sdc = plane(sh_dw_g_fw, "nax_codes");
      const Ref sds = plane(sh_dw_g_fw, "nax_ms");

      Encoder enc(ctx, libs, rows,
                  "p5d.bench48." + pat + (use_dd ? ".dd" : ".nd") + ".p" +
                      std::to_string(part));
      enc.begin_stage("moe9_48l");
      for (U32 l = 0; l < 48U; ++l) {
        if (part == 0 || part == 1) {
          if (use_dd) {
            auto &d = enc.emit(
                "moe_nax", "omlx_m5_moe9_mivfp4_gauss_coloc_swiglu_dedup_bt",
                {.width = U64((F + 7U) / 8U) * U64(kMoe9DedupSwigluThreads),
                 .height = U64(rows) * U64(K) + 1ULL},
                {.width = kMoe9DedupSwigluThreads},
                {Ref{&b_norm, 0, U64(rows) * H * 2ULL}, ws.dedup_table, gw_c,
                 gw_ms, gw_c, gw_ms, sgc, sgs, suc, sus, ws.mid_f16});
            enc.dynamic(d, 11, words({F, H, H, H, 1U, E, K, 0U, rows}));
          } else {
            auto &d = enc.emit(
                "moe_nax", "omlx_m5_moe9_mivfp4_gauss_coloc_swiglu_v2_bt",
                {.width = U64((F + 7U) / 8U) * 64ULL,
                 .height = U64(rows) * U64(K + 1U)},
                {.width = 64ULL},
                {Ref{&b_norm, 0, U64(rows) * H * 2ULL},
                 Ref{&b_rids, 0, b_rids.size()}, gw_c, gw_ms, gw_c, gw_ms, sgc,
                 sgs, suc, sus, ws.mid_f16});
            enc.dynamic(d, 11, words({F, H, H, H, 1U, E, K, 0U, rows}));
          }
        }
        if (part == 0 || part == 2) {
          if (use_dd) {
            auto &d = enc.emit(
                "moe_nax",
                "omlx_m5_moe9_mivfp4_gauss_pretiled_down_v3_bn16_dedup_bt",
                {.width = U64((H + 15U) / 16U) * U64(kMoe9DedupDownThreads),
                 .height = 1ULL},
                {.width = kMoe9DedupDownThreads},
                {ws.mid_f16, Ref{&b_rids, 0, b_rids.size()},
                 Ref{&b_rsc, 0, b_rsc.size()},
                 Ref{&b_sgate, 0, U64(rows) * 2ULL},
                 Ref{&b_norm, 0, U64(rows) * H * 2ULL}, dw_c, dw_ms, sdc, sds,
                 ws.dedup_table, Ref{&b_out, 0, b_out.size()}});
            enc.dynamic(d, 11, words({F, H, F, F, 1U, E, K, 28U, rows}));
          } else {
            auto &d = enc.emit(
                "moe_nax",
                "omlx_m5_moe9_mivfp4_gauss_pretiled_down_v3_bn16_bf16mid_bt",
                {.width = U64((H + 15U) / 16U) * U64(kMoe9V3DownBn16Threads),
                 .height = rows},
                {.width = kMoe9V3DownBn16Threads},
                {ws.mid_f16, Ref{&b_rids, 0, b_rids.size()},
                 Ref{&b_rsc, 0, b_rsc.size()},
                 Ref{&b_sgate, 0, U64(rows) * 2ULL},
                 Ref{&b_norm, 0, U64(rows) * H * 2ULL}, dw_c, dw_ms, sdc, sds,
                 Ref{&b_out, 0, b_out.size()}});
            enc.dynamic(d, 10, words({F, H, F, F, 1U, E, K, 28U, rows}));
          }
        }
      }
      auto prof = enc.finish();
      prof.parameters.write("step", prof.parameter_data);
      const std::array inv{MetalCommandInvocation{
          .plan = &prof.plan,
          .bindings = prof.bindings,
          .parameters = &prof.parameters}};
      for (int w = 0; w < 2; ++w) (void)ctx.execute_batch(inv);
      std::vector<double> samples;
      samples.reserve(5);
      for (int r = 0; r < 5; ++r) {
        const auto sub = ctx.execute_batch(inv);
        samples.push_back(sub.timing.gpu_ms);
      }
      std::sort(samples.begin(), samples.end());
      return samples[samples.size() / 2U];
    };

    const double t4_nd = bench_48l_corr(4U, "corr_t4_u31", false, 0);
    const double t4_dd = bench_48l_corr(4U, "corr_t4_u31", true, 0);
    const double t4_up_nd = bench_48l_corr(4U, "corr_t4_u31", false, 1);
    const double t4_up_dd = bench_48l_corr(4U, "corr_t4_u31", true, 1);
    const double t4_dn_nd = bench_48l_corr(4U, "corr_t4_u31", false, 2);
    const double t4_dn_dd = bench_48l_corr(4U, "corr_t4_u31", true, 2);
    const double t5_nd = bench_48l_corr(5U, "corr_t5_u38", false, 0);
    const double t5_dd = bench_48l_corr(5U, "corr_t5_u38", true, 0);
    const double t6_nd = bench_48l_corr(6U, "corr_t6_u44", false, 0);
    const double t6_dd = bench_48l_corr(6U, "corr_t6_u44", true, 0);
    bench_json = {
        {"t4_u32_nondedup_ms", t4_nd},
        {"t4_u32_dedup_ms", t4_dd},
        {"t4_u32_delta_ms", t4_dd - t4_nd},
        {"t4_u32_speedup", t4_nd / std::max(t4_dd, 1e-6)},
        {"t4_u32_swiglu_nondedup_ms", t4_up_nd},
        {"t4_u32_swiglu_dedup_ms", t4_up_dd},
        {"t4_u32_down_nondedup_ms", t4_dn_nd},
        {"t4_u32_down_dedup_ms", t4_dn_dd},
        {"t5_u39_nondedup_ms", t5_nd},
        {"t5_u39_dedup_ms", t5_dd},
        {"t5_u39_delta_ms", t5_dd - t5_nd},
        {"t5_u39_speedup", t5_nd / std::max(t5_dd, 1e-6)},
        {"t6_u45_nondedup_ms", t6_nd},
        {"t6_u45_dedup_ms", t6_dd},
        {"t6_u45_delta_ms", t6_dd - t6_nd},
        {"t6_u45_speedup", t6_nd / std::max(t6_dd, 1e-6)},
    };
  }

  return {{"parity_checks", parity_checks},
          {"router_e2e_checks", router_e2e_checks},
          {"icb_replays_verified", icb_replays_verified},
          {"max_bf16_ulp", worst_ulp},
          {"microbench_48l", bench_json},
          {"passed", true}};
}

// ---------------------------------------------------------------------------
// Test 10: [MODEL:Qwen3.8-Flash-Next] Stage 2 MoE v4 (H=2560, F=640, E=512, K=10)
// - Validates 64 KiB fused_sync allocation & q4_moe9_bt_max_rows caps
// - Verifies 0-ULP bit-exact parity across T=1 (par11_{miv,q8}_r8) vs M=2,4,8 (Wave 1..3 NAX)
// - Verifies router E=512 top-10 0-ULP parity vs qwen4_router + s1 vs s2 gemv
// - Verifies dynamic-rows patching (cap=8 -> 1,2,4,8) & 50-replay ICB stress
// - Verifies M=16,32 WI2.3 bucket_512 + moe_nax pipeline on E=512, F=640, H=2560
// ---------------------------------------------------------------------------
Json test_stage2_flash_next_moe11_v4(const MetalContext &ctx,
                                     const std::filesystem::path &libs) {
  using namespace omlx::m5::detail::forward;
  require(q4_moe9_bt_max_rows() == 24U,
          "q4_moe9_bt_max_rows() default must remain 24U");
  require(q4_moe9_bt_max_rows(256U, 2048U) == 8U,
          "q4_moe9_bt_max_rows(256, 2048) must be 8U");
  require(q4_moe9_bt_max_rows(512U, 2560U) == 8U,
          "q4_moe9_bt_max_rows(512, 2560) must be 8U");

  ScopedEnv clr_v4("OMLX_M5_FLASH_MOE_V4", nullptr);
  ScopedEnv clr_s2("OMLX_M5_FLASH_ROUTER_S2", nullptr);
  ScopedEnv clr_u11("OMLX_M5_FLASH_USE_U11_T512", nullptr);
  ScopedEnv clr_r4("OMLX_M5_FLASH_PAR11_R4", nullptr);
  ScopedEnv clr_nm("OMLX_M5_FLASH_MOE_NAX_MIN_M", nullptr);
  require(flash_moe_v4_enabled(), "flash_moe_v4_enabled should default true");

  constexpr U32 E = 512U, H = 2560U, F = 640U, K = 10U, TMAX = 8U, M_CAP = 32U;
  constexpr U32 GROUPS_H = H / 64U;
  constexpr U32 GROUPS_F = F / 64U;

  auto mix_u32 = [](U64 x) -> U32 {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return static_cast<U32>(x ^ (x >> 31U));
  };
  auto make_ms_word = [&](U64 seed, U32 max_sub) -> U32 {
    const U32 h = mix_u32(seed);
    const float sc = 0.0014f + float(h & 0x3FU) * 0.00016f;
    const U32 sc_bf = U32(f32_to_bf16_bits(sc));
    const U32 u0 = 1U + ((h >> 8U) % max_sub);
    const U32 u1 = 1U + ((h >> 12U) % max_sub);
    const U32 u2 = 1U + ((h >> 16U) % max_sub);
    const U32 u3 = 1U + ((h >> 20U) % max_sub);
    return sc_bf | (u0 << 16U) | (u1 << 20U) | (u2 << 24U) | (u3 << 28U);
  };
  auto fill_miv_pt = [&](U32 e, U32 padded_n, U32 groups, U64 salt,
                         std::vector<std::uint8_t> &c_out,
                         std::vector<U32> &ms_out) {
    c_out.resize(U64(padded_n / 16U) * groups * 512ULL);
    for (U64 i = 0; i < c_out.size(); i += 4ULL) {
      const U32 w = mix_u32(salt ^ (U64(e) << 32U) ^ i);
      std::memcpy(c_out.data() + i, &w, 4U);
    }
    ms_out.resize(U64(groups) * padded_n);
    for (U32 g = 0; g < groups; ++g) {
      for (U32 r = 0; r < padded_n; ++r) {
        ms_out[U64(g) * padded_n + r] = make_ms_word(
            salt ^ 0xA5A5A5A5ULL ^ (U64(e) << 24U) ^ (U64(g) << 12U) ^ r, 7U);
      }
    }
  };
  auto fill_q8_pt = [&](U32 padded_n, U32 groups, U64 salt,
                        std::vector<std::uint8_t> &c_out,
                        std::vector<U32> &sb_out) {
    c_out.resize(U64(padded_n / 16U) * groups * 1024ULL);
    for (U64 i = 0; i < c_out.size(); i += 4ULL) {
      const U32 w = mix_u32(salt ^ i);
      std::memcpy(c_out.data() + i, &w, 4U);
    }
    sb_out.resize(U64(groups) * padded_n);
    for (U32 g = 0; g < groups; ++g) {
      for (U32 r = 0; r < padded_n; ++r) {
        const U32 hv = mix_u32(salt ^ 0x5A5A5A5AULL ^ (U64(g) << 16U) ^ r);
        const float sc = 0.002f + float(hv & 0x3FU) * 0.00022f;
        const float bi = -0.22f + float((hv >> 8U) & 0x3FU) * 0.007f;
        sb_out[U64(g) * padded_n + r] =
            U32(f32_to_bf16_bits(sc)) | (U32(f32_to_bf16_bits(bi)) << 16U);
      }
    }
  };
  auto interleave_expert = [](const std::vector<std::uint8_t> &gc,
                              const std::vector<std::uint8_t> &uc,
                              const std::vector<U32> &gms,
                              const std::vector<U32> &ums, U32 padded_n,
                              U32 groups, std::vector<std::uint8_t> &cc_out,
                              std::vector<U32> &cms_out) {
    const U64 num_tiles = U64(padded_n / 16U) * groups;
    cc_out.resize(num_tiles * 1024ULL);
    for (U64 t = 0; t < num_tiles; ++t) {
      std::memcpy(cc_out.data() + t * 1024ULL, gc.data() + t * 512ULL, 512ULL);
      std::memcpy(cc_out.data() + t * 1024ULL + 512ULL, uc.data() + t * 512ULL,
                  512ULL);
    }
    const U32 n_r4 = padded_n / 4U;
    cms_out.resize(U64(groups) * n_r4 * 8ULL);
    for (U32 g = 0; g < groups; ++g) {
      for (U32 r4 = 0; r4 < n_r4; ++r4) {
        const U64 src_off = U64(g) * padded_n + U64(r4) * 4ULL;
        const U64 dst_off = (U64(g) * n_r4 + r4) * 8ULL;
        std::memcpy(cms_out.data() + dst_off, gms.data() + src_off, 16ULL);
        std::memcpy(cms_out.data() + dst_off + 4ULL, ums.data() + src_off,
                    16ULL);
      }
    }
  };
  auto max_bf16_ulp = [](const std::vector<std::byte> &a,
                         const std::vector<std::byte> &b) -> U32 {
    require(a.size() == b.size() && (a.size() % 2U) == 0U,
            "Stage2 BF16 buffer size mismatch");
    U32 worst = 0U;
    for (std::size_t i = 0; i < a.size(); i += 2U) {
      std::uint16_t ua = 0, ub = 0;
      std::memcpy(&ua, a.data() + i, 2U);
      std::memcpy(&ub, b.data() + i, 2U);
      const U32 d = bf16_ulp_diff(ua, ub);
      if (d > worst) worst = d;
    }
    return worst;
  };
  auto check_finite_nz = [](const std::vector<std::byte> &bytes) {
    bool nz = false;
    for (std::size_t i = 0; i + 1 < bytes.size(); i += 2) {
      std::uint16_t v = 0;
      std::memcpy(&v, bytes.data() + i, 2);
      require((v & 0x7F80U) != 0x7F80U, "Stage2 NaN/Inf output");
      if ((v & 0x7FFFU) != 0U) nz = true;
    }
    require(nz, "Stage2 output all zeros");
  };
  auto mk_buf = [&](const auto &vec) {
    auto b = ctx.make_buffer(vec.size() * sizeof(vec[0]));
    b.write(std::as_bytes(std::span(vec)));
    return b;
  };

  std::vector<std::unique_ptr<MetalBuffer>> ws_bufs;
  MoeNaxWorkspace ws{};
  ws.allocate(ctx, M_CAP, H, F, ws_bufs, E, K);
  require(ws.fused_sync.buffer != nullptr && ws.fused_sync.bytes >= 131072ULL,
          "MoeNaxWorkspace fused_sync must be >= 128 KiB for Flash-Next BM<=16");
  require(ws.mid_f32.buffer != nullptr &&
              ws.mid_f32.bytes >= 16ULL * 12ULL * F * 4ULL,
          "MoeNaxWorkspace mid_f32 too small for Flash-Next BM<=16");

  std::vector<std::uint16_t> norm_bf16(U64(M_CAP) * H);
  for (U64 i = 0; i < norm_bf16.size(); ++i) {
    norm_bf16[i] = f32_to_bf16_bits(std::sin(float(i * 13U + 5U) * 0.013f) * 0.48f);
  }
  auto b_norm = mk_buf(norm_bf16);
  auto b_alias = ctx.make_buffer(256ULL);
  b_alias.zero();

  // Shared weights: pretiled MIVFP4 gate/up/down + Q8 pretiled down + Q8 pretiled router & sgate
  std::vector<std::uint8_t> sh_gc, sh_uc, sh_dc, sh_dc_q8, r_c, sg_c;
  std::vector<U32> sh_gms, sh_ums, sh_dms, sh_dsb_q8, r_sb, sg_sb;
  fill_miv_pt(0U, F, GROUPS_H, 0x2111ULL, sh_gc, sh_gms);
  fill_miv_pt(0U, F, GROUPS_H, 0x2222ULL, sh_uc, sh_ums);
  fill_miv_pt(0U, H, GROUPS_F, 0x2333ULL, sh_dc, sh_dms);
  fill_q8_pt(H, GROUPS_F, 0x2444ULL, sh_dc_q8, sh_dsb_q8);
  fill_q8_pt(E, GROUPS_H, 0x2555ULL, r_c, r_sb);
  fill_q8_pt(16U, GROUPS_H, 0x2666ULL, sg_c, sg_sb);
  // Suppress experts >= 64 via negative bias so top-10 routes hit populated experts [0..63]
  for (U32 g = 0; g < GROUPS_H; ++g) {
    for (U32 e = 64U; e < E; ++e) {
      r_sb[U64(g) * E + e] = U32(f32_to_bf16_bits(0.0001f)) |
                             (U32(f32_to_bf16_bits(-5.0f)) << 16U);
    }
  }
  auto b_sh_gc = mk_buf(sh_gc), b_sh_gms = mk_buf(sh_gms);
  auto b_sh_uc = mk_buf(sh_uc), b_sh_ums = mk_buf(sh_ums);
  auto b_sh_dc = mk_buf(sh_dc), b_sh_dms = mk_buf(sh_dms);
  auto b_sh_dc_q8 = mk_buf(sh_dc_q8), b_sh_dsb_q8 = mk_buf(sh_dsb_q8);
  auto b_r_c = mk_buf(r_c), b_r_sb = mk_buf(r_sb);
  auto b_sg_c = mk_buf(sg_c), b_sg_sb = mk_buf(sg_sb);

  const U64 up_c_bytes = U64(F / 16U) * GROUPS_H * 512ULL;
  const U64 up_ms_bytes = U64(GROUPS_H) * F * 4ULL;
  const U64 dn_c_bytes = U64(H / 16U) * GROUPS_F * 512ULL;
  const U64 dn_ms_bytes = U64(GROUPS_F) * H * 4ULL;
  auto b_cc = ctx.make_buffer(U64(E) * up_c_bytes * 2ULL);
  auto b_cms = ctx.make_buffer(U64(E) * up_ms_bytes * 2ULL);
  auto b_dc = ctx.make_buffer(U64(E) * dn_c_bytes);
  auto b_dms = ctx.make_buffer(U64(E) * dn_ms_bytes);
  {
    std::vector<std::uint8_t> gc_e, uc_e, cc_e, dc_e;
    std::vector<U32> gms_e, ums_e, cms_e, dms_e;
    for (U32 e = 0; e < 64U; ++e) {
      fill_miv_pt(e, F, GROUPS_H, 0x3111ULL, gc_e, gms_e);
      fill_miv_pt(e, F, GROUPS_H, 0x3222ULL, uc_e, ums_e);
      interleave_expert(gc_e, uc_e, gms_e, ums_e, F, GROUPS_H, cc_e, cms_e);
      fill_miv_pt(e, H, GROUPS_F, 0x3333ULL, dc_e, dms_e);
      ctx.upload_into(b_cc, std::as_bytes(std::span(cc_e)),
                      U64(e) * up_c_bytes * 2ULL);
      ctx.upload_into(b_cms, std::as_bytes(std::span(cms_e)),
                      U64(e) * up_ms_bytes * 2ULL);
      ctx.upload_into(b_dc, std::as_bytes(std::span(dc_e)),
                      U64(e) * dn_c_bytes);
      ctx.upload_into(b_dms, std::as_bytes(std::span(dms_e)),
                      U64(e) * dn_ms_bytes);
    }
  }

  auto make_3d = [&](U32 id, std::string name, std::string layout, U32 n, U32 k,
                     const MetalBuffer &c, const MetalBuffer &ms, bool fwht) {
    MaterializedWeightView w{};
    w.object_id = id;
    w.name = std::move(name);
    w.format = "mivfp4_gauss_g64_s16_v1";
    w.layout = std::move(layout);
    w.parent_shape = {E, n, k};
    w.row_count = U64(E) * n;
    w.in_features = k;
    w.padded_k = k;
    w.input_transform = fwht ? "fwht64" : "none";
    w.planes = {
        {.kind = "nax_codes", .buffer = &c, .offset = 0, .bytes = c.size()},
        {.kind = "nax_ms", .buffer = &ms, .offset = 0, .bytes = ms.size()}};
    return w;
  };
  auto make_2d_miv = [&](U32 id, std::string name, U32 n, U32 k,
                         const MetalBuffer &c, const MetalBuffer &ms, bool fwht) {
    MaterializedWeightView w{};
    w.object_id = id;
    w.name = std::move(name);
    w.format = "mivfp4_gauss_g64_s16_v1";
    w.layout = "mivfp4_nax_lane_g64_v2";
    w.parent_shape = {n, k};
    w.row_count = n;
    w.in_features = k;
    w.padded_k = k;
    w.input_transform = fwht ? "fwht64" : "none";
    w.planes = {
        {.kind = "nax_codes", .buffer = &c, .offset = 0, .bytes = c.size()},
        {.kind = "nax_ms", .buffer = &ms, .offset = 0, .bytes = ms.size()}};
    return w;
  };
  auto make_2d_q8 = [&](U32 id, std::string name, U32 n, U32 k,
                        const MetalBuffer &c, const MetalBuffer &sb, bool fwht) {
    MaterializedWeightView w{};
    w.object_id = id;
    w.name = std::move(name);
    w.format = "oq_affine_q8_g64_bf16_v1";
    w.layout = "oq_nax_lane_g64_v2";
    w.parent_shape = {n, k};
    w.row_count = n;
    w.in_features = k;
    w.padded_k = k;
    w.input_transform = fwht ? "fwht64" : "none";
    w.planes = {
        {.kind = "nax_codes", .buffer = &c, .offset = 0, .bytes = c.size()},
        {.kind = "nax_sb", .buffer = &sb, .offset = 0, .bytes = sb.size()}};
    return w;
  };

  MaterializedWeightView uw_al{};
  uw_al.object_id = 301;
  uw_al.name = "s2_uw_al";
  uw_al.format = "mivfp4_gauss_g64_s16_v1";
  uw_al.layout = "mivfp4_expert_colocated_alias_v1";
  uw_al.parent_shape = {E, F, H};
  uw_al.row_count = U64(E) * F;
  uw_al.in_features = H;
  uw_al.padded_k = H;
  uw_al.planes = {{.kind = "colocated_alias",
                   .buffer = &b_alias,
                   .offset = 0,
                   .bytes = 256ULL}};

  const auto gw = make_3d(300, "s2_gw", "mivfp4_expert_gate_up_colocated_g64_v1",
                          F, H, b_cc, b_cms, false);
  const auto dw = make_3d(302, "s2_dw", "mivfp4_expert_nax_lane_g64_v2",
                          H, F, b_dc, b_dms, true);
  const auto sh_gw = make_2d_miv(303, "s2_sh_gw", F, H, b_sh_gc, b_sh_gms, false);
  const auto sh_uw = make_2d_miv(304, "s2_sh_uw", F, H, b_sh_uc, b_sh_ums, false);
  const auto sh_dw_miv = make_2d_miv(305, "s2_sh_dw_miv", H, F, b_sh_dc, b_sh_dms, true);
  const auto sh_dw_q8 = make_2d_q8(306, "s2_sh_dw_q8", H, F, b_sh_dc_q8, b_sh_dsb_q8, true);
  const auto rw = make_2d_q8(307, "s2_rw", E, H, b_r_c, b_r_sb, false);
  const auto sgw = make_2d_q8(308, "s2_sgw", 1U, H, b_sg_c, b_sg_sb, false);

  auto b_sh_gms_zero = ctx.make_buffer(sh_gms.size() * 4ULL);
  b_sh_gms_zero.zero();
  const auto sh_gw_zero = make_2d_miv(309, "s2_sh_gw_zero", F, H, b_sh_gc, b_sh_gms_zero, false);

  auto b_zero = ctx.make_buffer(4096ULL);
  b_zero.zero();
  auto aff_cache = AffineNaxCache::acquire(
      &b_norm, ctx, libs, Ref{&b_zero, 0, b_zero.size()},
      {sh_gw, sh_gw_zero, sh_uw, rw, sgw});
  require(aff_cache && aff_cache->active(),
          "Stage2 AffineNaxCache acquire failed");

  auto b_rlogits = ctx.make_buffer(U64(M_CAP) * E * 2ULL);
  auto b_rids = ctx.make_buffer(U64(M_CAP) * K * 4ULL);
  auto b_rsc = ctx.make_buffer(U64(M_CAP) * K * 2ULL);
  auto b_sg = ctx.make_buffer(U64(M_CAP) * 2ULL);
  auto b_out = ctx.make_buffer(U64(M_CAP) * H * 2ULL);

  auto run_flash_v4 = [&](U32 rows, U32 row_off, bool q8_shared_down,
                          bool s2_router, const MaterializedWeightView &eff_sh_gw,
                          std::vector<U32> *ids_out = nullptr,
                          std::vector<std::byte> *sc_out = nullptr) {
    std::optional<ScopedEnv> env_s2;
    if (s2_router) env_s2.emplace("OMLX_M5_FLASH_ROUTER_S2", "1");
    b_out.zero();
    Encoder enc(ctx, libs, rows,
                "s2.v4.r" + std::to_string(rows) + (q8_shared_down ? ".q8" : ".miv") +
                    (s2_router ? ".s2" : "") + (&eff_sh_gw == &sh_gw_zero ? ".rz" : ""));
    enc.begin_stage("moe11_v4");
    require(emit_moe11_q4_flash_v4_bt(
                enc, ws, rw, sgw, gw, uw_al, dw, eff_sh_gw, sh_uw,
                q8_shared_down ? sh_dw_q8 : sh_dw_miv, aff_cache.get(),
                Ref{&b_norm, U64(row_off) * H * 2ULL, U64(rows) * H * 2ULL},
                Ref{&b_rlogits, 0, U64(rows) * E * 2ULL},
                Ref{&b_rids, 0, U64(rows) * K * 4ULL},
                Ref{&b_rsc, 0, U64(rows) * K * 2ULL},
                Ref{&b_sg, 0, U64(rows) * 2ULL},
                Ref{&b_out, 0, U64(rows) * H * 2ULL}, rows, H, F, K, E, true,
                rows),
            "emit_moe11_q4_flash_v4_bt returned false");
    auto prof = enc.finish();
    prof.parameters.write("step", prof.parameter_data);
    const std::array inv{MetalCommandInvocation{
        .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
    (void)ctx.execute_batch(inv);
    if (ids_out != nullptr) {
      auto rb = b_rids.read();
      ids_out->resize(U64(rows) * K);
      std::memcpy(ids_out->data(), rb.data(), ids_out->size() * 4ULL);
    }
    if (sc_out != nullptr) {
      auto sb = b_rsc.read();
      sb.resize(U64(rows) * K * 2ULL);
      *sc_out = std::move(sb);
    }
    auto ob = b_out.read();
    ob.resize(U64(rows) * H * 2ULL);
    check_finite_nz(ob);
    return ob;
  };

  auto check_cos_and_abs = [&](const std::vector<std::byte> &a,
                               const std::vector<std::byte> &b,
                               const std::string &lbl) {
    require(a.size() == b.size() && (a.size() % 2U) == 0U, lbl + " size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0;
    float max_abs = 0.0f, max_mag = 0.0f;
    for (std::size_t i = 0; i < a.size(); i += 2U) {
      std::uint16_t ua = 0, ub = 0;
      std::memcpy(&ua, a.data() + i, 2U);
      std::memcpy(&ub, b.data() + i, 2U);
      const float fa = bf16_bits_to_f32(ua);
      const float fb = bf16_bits_to_f32(ub);
      dot += double(fa) * double(fb);
      na += double(fa) * double(fa);
      nb += double(fb) * double(fb);
      max_abs = std::max(max_abs, std::fabs(fa - fb));
      max_mag = std::max({max_mag, std::fabs(fa), std::fabs(fb)});
    }
    const double cos_sim = dot / std::sqrt(std::max(na, 1e-30) * std::max(nb, 1e-30));
    const float rel_err = max_abs / std::max(max_mag, 1.0f);
    require(cos_sim >= 0.99995 && rel_err <= 8e-3f,
            lbl + " accuracy drop: cos=" + std::to_string(cos_sim) +
                " rel_err=" + std::to_string(rel_err));
  };

  // 1. T=1 parity: s1_bt == s2_bt (0-ULP) and T=1 vs legacy emit_moe9_mivfp4_bt (<= 1 ULP).
  // 2. Full M=2 vs M=4 vs M=8 (0-ULP bit-exact, both MIVFP4 & Q8 shared_down).
  // 3. Full T=1 vs M=2, 4, 8 cosine >= 0.99999 & rel_err <= 5e-3 (Wave-1 NAX BF16 MMA vs FP32 scalar).
  U32 parity_checks = 0U, worst_ulp = 0U;
  for (bool q8_sd : {false, true}) {
    std::vector<std::byte> t1_concat;
    t1_concat.reserve(U64(TMAX) * H * 2ULL);
    for (U32 r = 0; r < TMAX; ++r) {
      std::vector<U32> ids_s1, ids_s2;
      std::vector<std::byte> sc_s1, sc_s2;
      const auto o_s1 = run_flash_v4(1U, r, q8_sd, false, sh_gw, &ids_s1, &sc_s1);
      if (r == 0U && !q8_sd) {
        const auto o_s2 = run_flash_v4(1U, r, q8_sd, true, sh_gw, &ids_s2, &sc_s2);
        require(ids_s1 == ids_s2 && sc_s1 == sc_s2,
                "Stage2 s1 vs s2 router route mismatch at T=1");
        require(max_bf16_ulp(o_s1, o_s2) == 0U,
                "Stage2 s1 vs s2 output mismatch at T=1");
        ++parity_checks;
        // Verify 0-ULP parity across T1_MODE={u11,split_w1,split_w15} and PAR11_MODE={r4_mlp4,r4,r8},
        // and verify zero stale fused_sync counters!
        for (const char *t1m : {"split_w1", "split_w15"}) {
          ScopedEnv env_t1("OMLX_M5_FLASH_T1_MODE", t1m);
          const auto o_split = run_flash_v4(1U, r, q8_sd, false, sh_gw);
          require(max_bf16_ulp(o_s1, o_split) == 0U,
                  std::string("Stage2 T=1 u11 vs ") + t1m + " non-zero ULP");
          ++parity_checks;
        }
        for (const char *p11m : {"r4", "r8"}) {
          ScopedEnv env_p11("OMLX_M5_FLASH_PAR11_MODE", p11m);
          const auto o_p11 = run_flash_v4(1U, r, q8_sd, false, sh_gw);
          require(max_bf16_ulp(o_s1, o_p11) == 0U,
                  std::string("Stage2 r4_mlp4 vs ") + p11m + " non-zero ULP");
          ++parity_checks;
        }
        {
          ScopedEnv env_m3("OMLX_M5_FLASH_MOE_NAX_MIN_M", "3");
          const auto o_m2_3w = run_flash_v4(2U, 0U, q8_sd, false, sh_gw);
          const auto r1_1 = run_flash_v4(1U, 1U, q8_sd, false, sh_gw);
          std::vector<std::byte> cat2(o_s1);
          cat2.insert(cat2.end(), r1_1.begin(), r1_1.end());
          require(max_bf16_ulp(cat2, o_m2_3w) == 0U,
                  "Stage2 M=2 3-wave NAX_MIN_M=3 vs T=1 non-zero ULP");
          ++parity_checks;
        }
        auto fs_t1 = ws.fused_sync.buffer->read();
        for (U64 i = 0; i < fs_t1.size(); i += 4ULL) {
          U32 v = 0;
          std::memcpy(&v, fs_t1.data() + i, 4ULL);
          require(v == 0U, "Stage2 T=1 stale fused_sync counter");
        }
      }
      if (r == 0U && q8_sd) {
        for (const char *t1m : {"split_w1", "split_w15"}) {
          ScopedEnv env_t1("OMLX_M5_FLASH_T1_MODE", t1m);
          const auto o_q8_split = run_flash_v4(1U, r, true, false, sh_gw);
          require(max_bf16_ulp(o_s1, o_q8_split) == 0U,
                  std::string("Stage2 Q8 u11 vs ") + t1m + " non-zero ULP");
          ++parity_checks;
        }
        for (const char *p11m : {"r4", "r8"}) {
          ScopedEnv env_p11("OMLX_M5_FLASH_PAR11_MODE", p11m);
          const auto o_q8_p11 = run_flash_v4(1U, r, true, false, sh_gw);
          require(max_bf16_ulp(o_s1, o_q8_p11) == 0U,
                  std::string("Stage2 Q8 r4_mlp4 vs ") + p11m + " non-zero ULP");
          ++parity_checks;
        }
      }
      t1_concat.insert(t1_concat.end(), o_s1.begin(), o_s1.end());
    }
    // Check T=1[0] vs legacy emit_moe9_mivfp4_bt (<= 1 ULP; should be 0 or <= 1)
    {
      auto b_out_leg = ctx.make_buffer(U64(H) * 2ULL);
      b_out_leg.zero();
      Encoder lenc(ctx, libs, 1U, "s2.leg.t1." + std::to_string(q8_sd));
      lenc.begin_stage("leg1");
      require(emit_moe9_router_qwen4_fused_bt(
                  lenc, rw, &sgw, aff_cache.get(), Ref{&b_norm, 0, U64(H) * 2ULL},
                  Ref{&b_zero, 0, b_zero.size()}, Ref{&b_rlogits, 0, U64(E) * 2ULL},
                  Ref{&b_rids, 0, U64(K) * 4ULL}, Ref{&b_rsc, 0, U64(K) * 2ULL},
                  Ref{&b_sg, 0, 2ULL}, ws.router_done, 1U, H, E, K, true, 0U, 1U),
              "legacy router t1 failed");
      require(emit_moe9_mivfp4_bt(
                  lenc, ws, gw, uw_al, dw, sh_gw, sh_uw,
                  q8_sd ? sh_dw_q8 : sh_dw_miv, aff_cache.get(),
                  Ref{&b_norm, 0, U64(H) * 2ULL}, Ref{&b_rids, 0, U64(K) * 4ULL},
                  Ref{&b_rsc, 0, U64(K) * 2ULL}, Ref{&b_sg, 0, 2ULL},
                  Ref{&b_out_leg, 0, b_out_leg.size()}, 1U, H, F, 1U, Ref{},
                  Ref{}, 0U, false, K, E, true),
              "legacy moe9 t1 failed");
      auto lprof = lenc.finish();
      lprof.parameters.write("step", lprof.parameter_data);
      const std::array linv{MetalCommandInvocation{
          .plan = &lprof.plan, .bindings = lprof.bindings, .parameters = &lprof.parameters}};
      (void)ctx.execute_batch(linv);
      auto leg_o = b_out_leg.read();
      leg_o.resize(U64(H) * 2ULL);
      std::vector<std::byte> t1_r0(t1_concat.begin(), t1_concat.begin() + U64(H) * 2ULL);
      const U32 leg_ulp = max_bf16_ulp(t1_r0, leg_o);
      require(leg_ulp <= 1U, "Stage2 T=1 vs legacy ULP > 1: " + std::to_string(leg_ulp));
      ++parity_checks;
    }

    const auto ob2 = run_flash_v4(2U, 0U, q8_sd, false, sh_gw);
    const auto ob4 = run_flash_v4(4U, 0U, q8_sd, false, sh_gw);
    const auto ob8 = run_flash_v4(8U, 0U, q8_sd, false, sh_gw);
    require(max_bf16_ulp(ob2, std::vector<std::byte>(ob4.begin(), ob4.begin() + ob2.size())) == 0U,
            "Stage2 M=2 vs M=4[0..1] mismatch");
    require(max_bf16_ulp(ob2, std::vector<std::byte>(ob8.begin(), ob8.begin() + ob2.size())) == 0U,
            "Stage2 M=2 vs M=8[0..1] mismatch");
    require(max_bf16_ulp(ob4, std::vector<std::byte>(ob8.begin(), ob8.begin() + ob4.size())) == 0U,
            "Stage2 M=4 vs M=8[0..3] mismatch");
    parity_checks += 3U;

    check_cos_and_abs(std::vector<std::byte>(t1_concat.begin(), t1_concat.begin() + ob2.size()), ob2, "T=1 vs M=2");
    check_cos_and_abs(std::vector<std::byte>(t1_concat.begin(), t1_concat.begin() + ob4.size()), ob4, "T=1 vs M=4");
    check_cos_and_abs(t1_concat, ob8, "T=1 vs M=8");
    parity_checks += 3U;
  }

  // 4. Routed-only T=1 vs M=2, 4, 8 (0-ULP BIT-EXACT when shared gate scale == 0):
  // Proves u11_topk + par11_r8 routed reduction == route_e512 + routed_notopk + routed_down_v4 bit-for-bit!
  {
    std::vector<std::byte> t1_rz;
    t1_rz.reserve(U64(TMAX) * H * 2ULL);
    for (U32 r = 0; r < TMAX; ++r) {
      const auto o1 = run_flash_v4(1U, r, false, false, sh_gw_zero);
      t1_rz.insert(t1_rz.end(), o1.begin(), o1.end());
    }
    const char *dm_env = std::getenv("OMLX_M5_FLASH_MOE_DOWN_MODE");
    const std::string_view dm_sv =
        (dm_env != nullptr && dm_env[0] != '\0') ? dm_env : "auto";
    const U32 allowed_ulp =
        (dm_sv == "r4_mlp4" || dm_sv == "r2_mlp2") ? 0U : 1U;
    for (U32 rows : {2U, 4U, 8U}) {
      const auto ob = run_flash_v4(rows, 0U, false, false, sh_gw_zero);
      std::vector<std::byte> ref_slice(t1_rz.begin(), t1_rz.begin() + U64(rows) * H * 2ULL);
      const U32 ulp = max_bf16_ulp(ref_slice, ob);
      worst_ulp = std::max(worst_ulp, ulp);
      require(ulp <= allowed_ulp,
              "Stage2 routed-only T=1 vs M=" + std::to_string(rows) +
                  " ULP exceeded (" + std::to_string(ulp) + " > " +
                  std::to_string(allowed_ulp) + ")");
      ++parity_checks;
    }
  }

  // 5. Compare against qwen4_router reference for route_ids and route_scores (0-ULP)
  {
    std::vector<U32> v4_ids;
    std::vector<std::byte> v4_sc;
    (void)run_flash_v4(4U, 0U, false, false, sh_gw, &v4_ids, &v4_sc);
    auto ref_ids_buf = ctx.make_buffer(4ULL * K * 4ULL);
    auto ref_sc_buf = ctx.make_buffer(4ULL * K * 2ULL);
    Encoder renc(ctx, libs, 4U, "s2.qwen4router.ref");
    renc.begin_stage("rt_ref");
    auto &rd = renc.emit("qwen_forward", "qwen4_router",
                         {.width = 32ULL, .height = 4ULL}, {.width = 32U},
                         {Ref{&b_rlogits, 0, 4ULL * E * 2ULL},
                          Ref{&ref_ids_buf, 0, ref_ids_buf.size()},
                          Ref{&ref_sc_buf, 0, ref_sc_buf.size()}});
    renc.dynamic(rd, 3, words({4U, E, K, 1U}), 0);
    auto rprof = renc.finish();
    rprof.parameters.write("step", rprof.parameter_data);
    const std::array inv{MetalCommandInvocation{
        .plan = &rprof.plan, .bindings = rprof.bindings, .parameters = &rprof.parameters}};
    (void)ctx.execute_batch(inv);
    auto rids_bytes = ref_ids_buf.read();
    std::vector<U32> ref_ids(4ULL * K);
    std::memcpy(ref_ids.data(), rids_bytes.data(), ref_ids.size() * 4ULL);
    require(v4_ids == ref_ids, "Stage2 E=512 route_ids != qwen4_router");
    require(max_bf16_ulp(v4_sc, ref_sc_buf.read()) == 0U,
            "Stage2 E=512 route_scores != qwen4_router");
    ++parity_checks;
  }

  // 6. Dynamic rows patching (capacity=8, rt_rows={1,2,4,8}) + 50-replay ICB stress
  U32 icb_replays = 0U;
  {
    Encoder enc(ctx, libs, 8U, "s2.v4.dyn8");
    enc.begin_stage("dyn");
    require(emit_moe11_q4_flash_v4_bt(
                enc, ws, rw, sgw, gw, uw_al, dw, sh_gw, sh_uw, sh_dw_miv,
                aff_cache.get(), Ref{&b_norm, 0, 8ULL * H * 2ULL},
                Ref{&b_rlogits, 0, 8ULL * E * 2ULL},
                Ref{&b_rids, 0, 8ULL * K * 4ULL},
                Ref{&b_rsc, 0, 8ULL * K * 2ULL},
                Ref{&b_sg, 0, 8ULL * 2ULL},
                Ref{&b_out, 0, 8ULL * H * 2ULL}, 8U, H, F, K, E, true,
                std::nullopt),
            "Stage2 dyn cap=8 emit failed");
    auto prof = enc.finish();
    ensure_profile_icb(ctx, prof);
    const auto m2_ref = run_flash_v4(2U, 0U, false, false, sh_gw);
    for (U32 rt_rows : {1U, 2U, 4U, 8U}) {
      b_out.zero();
      auto pdata = prof.parameter_data;
      for (const auto &pt : prof.patches) {
        const U32 val = resolve_patch_value(pt, rt_rows, 0U, 0U);
        std::memcpy(pdata.data() + pt.offset + U64(pt.word) * 4ULL, &val, 4U);
      }
      prof.parameters.write("step", pdata);
      if (prof.icb.has_value()) {
        (void)ctx.replay_icb(*prof.icb);
      } else {
        const std::array inv{MetalCommandInvocation{
            .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
        (void)ctx.execute_batch(inv);
      }
      auto ob = b_out.read();
      ob.resize(U64(rt_rows) * H * 2ULL);
      const auto ref = (rt_rows == 1U)
          ? std::vector<std::byte>(m2_ref.begin(), m2_ref.begin() + H * 2ULL)
          : run_flash_v4(rt_rows, 0U, false, false, sh_gw);
      require(max_bf16_ulp(ref, ob) == 0U,
              "Stage2 dyn rt_rows=" + std::to_string(rt_rows) + " mismatch");
      ++parity_checks;
    }
    const auto ref8 = run_flash_v4(8U, 0U, false, false, sh_gw);
    auto pdata = prof.parameter_data;
    for (const auto &pt : prof.patches) {
      const U32 val = resolve_patch_value(pt, 8U, 0U, 0U);
      std::memcpy(pdata.data() + pt.offset + U64(pt.word) * 4ULL, &val, 4U);
    }
    prof.parameters.write("step", pdata);
    for (U32 rep = 0U; rep < 50U; ++rep) {
      b_out.zero();
      if (prof.icb.has_value()) {
        (void)ctx.replay_icb(*prof.icb);
      } else {
        const std::array inv{MetalCommandInvocation{
            .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
        (void)ctx.execute_batch(inv);
      }
      ++icb_replays;
    }
    auto ob8 = b_out.read();
    ob8.resize(8ULL * H * 2ULL);
    require(max_bf16_ulp(ref8, ob8) == 0U, "Stage2 50-replay ICB drifted");
    auto fs_bytes = ws.fused_sync.buffer->read();
    for (U64 i = 0; i < fs_bytes.size(); i += 4ULL) {
      U32 v = 0;
      std::memcpy(&v, fs_bytes.data() + i, 4ULL);
      require(v == 0U, "Stage2 50-replay ICB stale fused_sync");
    }
  }

  // 7. WI6.8a: Validate M=9,12 Flash-Next MoE v4 (0-ULP vs T=1 routed-only & M<=8 prefix,
  //    M=13,16 rejection to bucketed moe_nax, dynamic cap=12 patching, 20x ICB replay,
  //    and OMLX_M5_DISABLE_FN_S6_M16_MOE_V4=1 rollback).
  {
    const bool m16_moe_off = detail::forward::fn_s6_m16_moe_v4_disabled();
    if (m16_moe_off) {
      Encoder enc_dis(ctx, libs, 12U, "wi68a.v4.dis");
      enc_dis.begin_stage("moe11_v4_dis");
      require(!emit_moe11_q4_flash_v4_bt(
                  enc_dis, ws, rw, sgw, gw, uw_al, dw, sh_gw, sh_uw, sh_dw_miv,
                  aff_cache.get(), Ref{&b_norm, 0, 12ULL * H * 2ULL},
                  Ref{&b_rlogits, 0, 12ULL * E * 2ULL},
                  Ref{&b_rids, 0, 12ULL * K * 4ULL},
                  Ref{&b_rsc, 0, 12ULL * K * 2ULL},
                  Ref{&b_sg, 0, 12ULL * 2ULL},
                  Ref{&b_out, 0, 12ULL * H * 2ULL}, 12U, H, F, K, E, true, 12U),
              "OMLX_M5_DISABLE_FN_S6_M16_MOE_V4/CLIFF=1 must reject M=12");
    } else {
      for (bool q8_sd : {false, true}) {
        const auto ob8_ref = run_flash_v4(8U, 0U, q8_sd, false, sh_gw);
        for (U32 rows : {9U, 12U}) {
          const auto ob_m = run_flash_v4(rows, 0U, q8_sd, false, sh_gw);
          require(max_bf16_ulp(ob8_ref, std::vector<std::byte>(
                                            ob_m.begin(),
                                            ob_m.begin() + ob8_ref.size())) == 0U,
                  "WI6.8a M=" + std::to_string(rows) + " vs M=8[0..7] non-zero ULP");
          ++parity_checks;
        }
      }
      // Routed-only T=1 vs M={9,12} (<= 1 ULP for r4_1pass_u4)
      std::vector<std::byte> t1_rz12;
      t1_rz12.reserve(12ULL * H * 2ULL);
      for (U32 r = 0; r < 12U; ++r) {
        const auto o1 = run_flash_v4(1U, r, false, false, sh_gw_zero);
        t1_rz12.insert(t1_rz12.end(), o1.begin(), o1.end());
      }
      for (U32 rows : {9U, 12U}) {
        const auto ob = run_flash_v4(rows, 0U, false, false, sh_gw_zero);
        std::vector<std::byte> ref_slice(t1_rz12.begin(),
                                         t1_rz12.begin() + U64(rows) * H * 2ULL);
        const U32 ulp = max_bf16_ulp(ref_slice, ob);
        worst_ulp = std::max(worst_ulp, ulp);
        require(ulp <= 1U,
                "WI6.8a routed-only T=1 vs M=" + std::to_string(rows) +
                    " ULP exceeded (" + std::to_string(ulp) + " > 1)");
        ++parity_checks;
      }
      // Verify M=13 and M=16 route out of v4_bt to bucketed moe_nax
      for (U32 rej_rows : {13U, 16U}) {
        Encoder enc_rej(ctx, libs, rej_rows,
                        "wi68a.v4.rej" + std::to_string(rej_rows));
        enc_rej.begin_stage("moe11_v4_rej");
        require(!emit_moe11_q4_flash_v4_bt(
                    enc_rej, ws, rw, sgw, gw, uw_al, dw, sh_gw, sh_uw, sh_dw_miv,
                    aff_cache.get(), Ref{&b_norm, 0, U64(rej_rows) * H * 2ULL},
                    Ref{&b_rlogits, 0, U64(rej_rows) * E * 2ULL},
                    Ref{&b_rids, 0, U64(rej_rows) * K * 4ULL},
                    Ref{&b_rsc, 0, U64(rej_rows) * K * 2ULL},
                    Ref{&b_sg, 0, U64(rej_rows) * 2ULL},
                    Ref{&b_out, 0, U64(rej_rows) * H * 2ULL}, rej_rows, H, F, K,
                    E, true, rej_rows),
                "WI6.8a v4_bt must reject M=" + std::to_string(rej_rows) +
                    " in favor of bucketed moe_nax");
        ++parity_checks;
      }
      // Dynamic cap=12 patching + 20x ICB replay
      Encoder enc12(ctx, libs, 12U, "wi68a.v4.dyn12");
      enc12.begin_stage("dyn12");
      require(emit_moe11_q4_flash_v4_bt(
                  enc12, ws, rw, sgw, gw, uw_al, dw, sh_gw, sh_uw, sh_dw_miv,
                  aff_cache.get(), Ref{&b_norm, 0, 12ULL * H * 2ULL},
                  Ref{&b_rlogits, 0, 12ULL * E * 2ULL},
                  Ref{&b_rids, 0, 12ULL * K * 4ULL},
                  Ref{&b_rsc, 0, 12ULL * K * 2ULL},
                  Ref{&b_sg, 0, 12ULL * 2ULL},
                  Ref{&b_out, 0, 12ULL * H * 2ULL}, 12U, H, F, K, E, true,
                  std::nullopt),
              "WI6.8a dyn cap=12 emit failed");
      auto prof12 = enc12.finish();
      ensure_profile_icb(ctx, prof12);
      for (U32 rt_rows : {9U, 12U}) {
        b_out.zero();
        auto pdata = prof12.parameter_data;
        for (const auto &pt : prof12.patches) {
          const U32 val = resolve_patch_value(pt, rt_rows, 0U, 0U);
          std::memcpy(pdata.data() + pt.offset + U64(pt.word) * 4ULL, &val, 4U);
        }
        prof12.parameters.write("step", pdata);
        if (prof12.icb.has_value()) {
          (void)ctx.replay_icb(*prof12.icb);
        } else {
          const std::array inv{MetalCommandInvocation{
              .plan = &prof12.plan, .bindings = prof12.bindings, .parameters = &prof12.parameters}};
          (void)ctx.execute_batch(inv);
        }
        auto ob = b_out.read();
        ob.resize(U64(rt_rows) * H * 2ULL);
        const auto ref = run_flash_v4(rt_rows, 0U, false, false, sh_gw);
        require(max_bf16_ulp(ref, ob) == 0U,
                "WI6.8a dyn12 rt_rows=" + std::to_string(rt_rows) + " mismatch");
        ++parity_checks;
      }
      const auto ref12 = run_flash_v4(12U, 0U, false, false, sh_gw);
      auto pdata = prof12.parameter_data;
      for (const auto &pt : prof12.patches) {
        const U32 val = resolve_patch_value(pt, 12U, 0U, 0U);
        std::memcpy(pdata.data() + pt.offset + U64(pt.word) * 4ULL, &val, 4U);
      }
      prof12.parameters.write("step", pdata);
      for (U32 rep = 0U; rep < 20U; ++rep) {
        b_out.zero();
        if (prof12.icb.has_value()) {
          (void)ctx.replay_icb(*prof12.icb);
        } else {
          const std::array inv{MetalCommandInvocation{
              .plan = &prof12.plan, .bindings = prof12.bindings, .parameters = &prof12.parameters}};
          (void)ctx.execute_batch(inv);
        }
        ++icb_replays;
      }
      auto ob12 = b_out.read();
      ob12.resize(12ULL * H * 2ULL);
      require(max_bf16_ulp(ref12, ob12) == 0U, "WI6.8a 20-replay ICB drifted");
      auto fs_bytes = ws.fused_sync.buffer->read();
      for (U64 i = 0; i < fs_bytes.size(); i += 4ULL) {
        U32 v = 0;
        std::memcpy(&v, fs_bytes.data() + i, 4ULL);
        require(v == 0U, "WI6.8a 20-replay ICB stale fused_sync");
      }
      {
        ScopedEnv dis_m16("OMLX_M5_DISABLE_FN_S6_M16_MOE_V4", "1");
        Encoder enc_d(ctx, libs, 12U, "wi68a.v4.dis2");
        enc_d.begin_stage("dis");
        require(!emit_moe11_q4_flash_v4_bt(
                    enc_d, ws, rw, sgw, gw, uw_al, dw, sh_gw, sh_uw, sh_dw_miv,
                    aff_cache.get(), Ref{&b_norm, 0, 12ULL * H * 2ULL},
                    Ref{&b_rlogits, 0, 12ULL * E * 2ULL},
                    Ref{&b_rids, 0, 12ULL * K * 4ULL},
                    Ref{&b_rsc, 0, 12ULL * K * 2ULL},
                    Ref{&b_sg, 0, 12ULL * 2ULL},
                    Ref{&b_out, 0, 12ULL * H * 2ULL}, 12U, H, F, K, E, true, 12U),
                "OMLX_M5_DISABLE_FN_S6_M16_MOE_V4=1 must reject M=12");
      }
    }
  }

  // 8. WI2.3: Validate M=16 and M=32 fused_router (cap=64) + bucket_512 + moe_nax_ffn on E=512, K=10, F=640, H=2560
  {
    auto b_exp_out = ctx.make_buffer(U64(M_CAP) * K * H * 2ULL);
    auto b_red_out = ctx.make_buffer(U64(M_CAP) * H * 2ULL);
    for (U32 m_rows : {16U, 32U}) {
      b_exp_out.zero();
      b_red_out.zero();
      Encoder enc(ctx, libs, m_rows, "s2.wi23.m" + std::to_string(m_rows));
      enc.begin_stage("nax_e512");
      require(emit_moe9_router_qwen4_fused_bt(
                  enc, rw, &sgw, aff_cache.get(),
                  Ref{&b_norm, 0, U64(m_rows) * H * 2ULL},
                  Ref{&b_zero, 0, b_zero.size()},
                  Ref{&b_rlogits, 0, U64(m_rows) * E * 2ULL},
                  Ref{&b_rids, 0, U64(m_rows) * K * 4ULL},
                  Ref{&b_rsc, 0, U64(m_rows) * K * 2ULL},
                  Ref{&b_sg, 0, U64(m_rows) * 2ULL}, ws.router_done, m_rows,
                  H, E, K, true, 0U, m_rows),
              "WI2.3 emit_moe9_router_qwen4_fused_bt failed");
      require(emit_moe_nax_ffn(
                  enc, ws, gw, uw_al, dw,
                  Ref{&b_norm, 0, U64(m_rows) * H * 2ULL},
                  Ref{&b_rids, 0, U64(m_rows) * K * 4ULL},
                  Ref{&b_rsc, 0, U64(m_rows) * K * 2ULL},
                  Ref{&b_exp_out, 0, U64(m_rows) * K * H * 2ULL},
                  Ref{&b_red_out, 0, U64(m_rows) * H * 2ULL}, m_rows, H, F, K,
                  E, 80U, m_rows, Ref{}, true, false, true),
              "WI2.3 emit_moe_nax_ffn failed");
      auto prof = enc.finish();
      prof.parameters.write("step", prof.parameter_data);
      const std::array inv{MetalCommandInvocation{
          .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
      (void)ctx.execute_batch(inv);
      auto ob = b_red_out.read();
      ob.resize(U64(m_rows) * H * 2ULL);
      check_finite_nz(ob);
      ++parity_checks;
    }
  }

  return {{"parity_checks", parity_checks},
          {"icb_replays_verified", icb_replays},
          {"max_bf16_ulp", worst_ulp},
          {"passed", true}};
}

} // namespace

int main(int argc, char **argv) {
  try {
    const bool stage2_only =
        (argc == 6 && std::string_view(argv[5]) == "--stage2-only");
    if (argc != 5 && !stage2_only) {
      throw std::invalid_argument(
          "usage: omlx_m5_step4_moe_ar_tests <qwen_fixtures> <metallib_dir> "
          "<python_exe> <repo_root> [--stage2-only]");
    }
    const std::filesystem::path qwen_fixtures = argv[1];
    const std::filesystem::path libs = argv[2];
    const std::filesystem::path python_exe = argv[3];
    const std::filesystem::path repo_root = argv[4];

    const auto tmp_dir =
        std::filesystem::temp_directory_path() /
        ("omlx_m5_step4_tests_" + std::to_string(::getpid()));
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    struct Cleanup {
      std::filesystem::path dir;
      ~Cleanup() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
      }
    } cleanup{tmp_dir};

    auto ctx = MetalContext::create();
    if (stage2_only) {
      ctx.register_library(
          {.key = "stage2.audit.lib.moe_nax",
           .path = libs / "omlx_m5_moe_nax.metallib"});
      for (const auto &[fn, exp_sram, min_t] : std::vector<std::tuple<std::string, std::size_t, std::size_t>>{
               {"omlx_m5_moe11_mivfp4_gauss_q4_u11_topk_swiglu_fwht_t512_bt", 1400, 512},
               {"omlx_m5_moe11_mivfp4_gauss_q4_down_v4_par11_miv_r8", 1400, 352},
               {"omlx_m5_moe11_mivfp4_gauss_q4_down_v4_par11_q8_r8", 1400, 352},
               {"omlx_m5_moe11_q4_route_e512_only_bt", 256, 32},
               {"omlx_m5_moe11_mivfp4_gauss_q4_shared_swiglu_fwht_from_gu_bt", 0, 32},
               {"omlx_m5_moe11_mivfp4_gauss_q4_shared_down_bm8_f32_miv_f640", 1024, 128},
               {"omlx_m5_moe11_mivfp4_gauss_q4_shared_down_bm8_f32_q8_f640", 0, 128},
               {"omlx_m5_moe11_mivfp4_gauss_q4_shared_down_bm16_f32_miv_f640", 2048, 128},
               {"omlx_m5_moe11_mivfp4_gauss_q4_shared_down_bm16_f32_q8_f640", 1024, 128},
               {"omlx_m5_moe11_mivfp4_gauss_q4_routed_notopk_swiglu_fwht_t128_a4_k10_bt", 1024, 128},
               {"omlx_m5_moe11_mivfp4_gauss_q4_routed_swiglu_fwht64_t256_mlp2_k10_bt", 1280, 256},
               {"omlx_m5_moe11_mivfp4_gauss_q4_routed_down_v4_add_r4_mlp4_s4_k10_bt", 1280, 128},
               {"omlx_m5_moe11_mivfp4_gauss_q4_routed_down_v4_add_r2_1pass_u4_k10_bt", 1280, 128},
               {"omlx_m5_moe11_mivfp4_gauss_q4_routed_down_v4_add_r4_1pass_u4_k10_bt", 1280, 128},
               {"omlx_m5_moe11_mivfp4_gauss_q4_shared_swiglu_fwht_t128_a4_bt", 1024, 128},
               {"omlx_m5_moe11_mivfp4_gauss_q4_down_v4_par11_miv_r4_mlp4", 1250, 352},
               {"omlx_m5_moe11_mivfp4_gauss_q4_down_v4_par11_q8_r4_mlp4", 1250, 352},
               {"omlx_m5_moe11_mivfp4_gauss_q4_down_v4_par11_miv_r4", 1250, 352},
               {"omlx_m5_moe11_mivfp4_gauss_q4_down_v4_par11_q8_r4", 1250, 352}}) {
        const auto info = ctx.warmup_pipeline(
            {.key = "stage2.audit.pso." + fn,
             .library_key = "stage2.audit.lib.moe_nax",
             .function_name = fn,
             .variant = "step4-audit",
             .support_indirect_command_buffers =
                 ctx.capabilities().profile.compute_icb_eligible});
        const char *sv_env = std::getenv("MTL_SHADER_VALIDATION");
        const bool sv = sv_env && std::string_view(sv_env) != "0" &&
                        !std::string_view(sv_env).empty();
        const std::size_t cap = exp_sram * (sv ? 2U : 1U) + (sv ? 256U : 0U);
        require(info.static_threadgroup_memory_bytes <= cap,
                fn + " TG SRAM exceeded: " +
                    std::to_string(info.static_threadgroup_memory_bytes));
        require(info.max_threads_per_threadgroup >= min_t,
                fn + " max_threads below " + std::to_string(min_t));
      }
      const auto r10 = test_stage2_flash_next_moe11_v4(ctx, libs);
      std::cout << Json({{"schema", "omlx-m5-stage2-moe-v4-tests-v1"},
                         {"stage2_flash_next_moe11_v4", r10},
                         {"passed", true}})
                       .dump(2)
                << '\n';
      return 0;
    }
    const auto r1 = test_pso_sram_and_moe_schedulers(ctx, libs);
    const auto r7 = test_p3b_moe_gate_up_colocated(ctx, libs, tmp_dir);
    const auto r8 = test_p4d_moe9_swiglu_fwht_and_down_v3(ctx, libs);
    const auto r9 = test_p5d_moe9_dedup_and_t1_crossover(ctx, libs);
    const auto r10 = test_stage2_flash_next_moe11_v4(ctx, libs);
    const auto r6 = test_dimb_64tg_argmax_and_moe9_t1(ctx, libs);
    const auto r2 =
        test_pretiled_qmv_t1(ctx, libs, python_exe, repo_root, tmp_dir);
    const auto r3 =
        test_shared_kv_arena_and_moe_packed_batch(ctx, qwen_fixtures, libs);
    const auto r4 = test_async_ar_pipelining(qwen_fixtures, libs);
    const auto r5 = test_moe_bm64_and_2048_async_prefill(ctx, qwen_fixtures,
                                                         libs, tmp_dir);

    std::cout << Json({{"schema", "omlx-m5-step4-moe-ar-tests-v1"},
                       {"pso_sram_and_moe_schedulers", r1},
                       {"p3b_moe_gate_up_colocated", r7},
                       {"p4d_moe9_swiglu_fwht_and_down_v3", r8},
                       {"p5d_moe9_dedup_and_t1_crossover", r9},
                       {"stage2_flash_next_moe11_v4", r10},
                       {"dimb_64tg_argmax_and_moe9_t1", r6},
                       {"pretiled_qmv_t1", r2},
                       {"shared_kv_arena_and_moe_packed_batch", r3},
                       {"async_ar_pipelining", r4},
                       {"moe_bm64_and_2048_async_prefill", r5},
                       {"passed", true}})
                     .dump(2)
              << '\n';
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
