// [MODEL:DeepSeek-V4.1-Flash] Stage 5 Acceptance Suite: Tri-State MIVT2.5e
// Metal 4 Kernels, Rollback Switches, Cold-DRAM Micro-Probes, 4-Layer Real
// Parity & Single-CB MTLSharedEvent Engram Bridge (WI5.1-WI5.4).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "omlx_m5/artifact.h"
#include "omlx_m5/deepseek_engram.h"
#include "omlx_m5/deepseek_v41_mivt.h"
#include "omlx_m5/metal.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using Json = nlohmann::json;

namespace {

using namespace omlx::m5;
using namespace omlx::m5::dsv41;

[[nodiscard]] std::uint16_t f32_to_f16_bits(float v) noexcept {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
  const std::uint32_t sign = (bits >> 16U) & 0x8000U;
  std::int32_t exp = static_cast<std::int32_t>((bits >> 23U) & 0xFFU) - 127 + 15;
  std::uint32_t mant = (bits >> 13U) & 0x03FFU;
  if (exp <= 0) {
    return static_cast<std::uint16_t>(sign);
  }
  if (exp >= 31) {
    return static_cast<std::uint16_t>(sign | 0x7C00U);
  }
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10U) | mant);
}

[[nodiscard]] double cosine_sim(std::span<const float> a,
                                std::span<const float> b) {
  if (a.size() != b.size()) {
    throw std::runtime_error("cosine_sim size mismatch");
  }
  double dot = 0.0;
  double na = 0.0;
  double nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double va = a[i];
    const double vb = b[i];
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  if (na == 0.0 || nb == 0.0) {
    return 0.0;
  }
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

template <typename T>
[[nodiscard]] std::vector<T> read_pod_vec(const MetalBuffer &buf, std::size_t count) {
  std::vector<T> out(count);
  if (count > 0) {
    const auto bytes = buf.view(0, static_cast<std::uint64_t>(count * sizeof(T)));
    std::memcpy(out.data(), bytes.data(), count * sizeof(T));
  }
  return out;
}

[[nodiscard]] double max_abs_diff(std::span<const float> a,
                                  std::span<const float> b) {
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    m = std::max(m, std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
  }
  return m;
}

MivtExpertLayerGpu make_synthetic_layer(const MetalContext &ctx,
                                        MivtFormatId w13_fmt,
                                        MivtFormatId w2_fmt,
                                        std::uint32_t num_experts,
                                        std::uint32_t hidden,
                                        std::uint32_t inter,
                                        std::uint32_t top_k,
                                        std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  const auto fill_words = [&](std::uint32_t n_d, std::uint32_t k_d,
                              MivtFormatId fmt) {
    const std::size_t cnt =
        static_cast<std::size_t>(num_experts) * (n_d / 16U) * (k_d / 16U) *
        mivt_words_per_tile(fmt);
    std::vector<std::uint32_t> out(cnt);
    for (auto &w : out) {
      w = static_cast<std::uint32_t>(rng());
    }
    return out;
  };
  const auto fill_rscale = [&](std::uint32_t n_d, float base_sc) {
    std::vector<std::uint16_t> out(static_cast<std::size_t>(num_experts) * n_d);
    std::uniform_real_distribution<float> dist(0.7F * base_sc, 1.3F * base_sc);
    for (auto &rs : out) {
      rs = f32_to_f16_bits(dist(rng));
    }
    return out;
  };
  const auto fill_signs = [&](std::uint32_t count_e, std::uint32_t bits_per_e) {
    std::vector<std::uint8_t> out(
        static_cast<std::size_t>(count_e) * (bits_per_e / 8U));
    for (auto &b : out) {
      b = static_cast<std::uint8_t>(rng() & 0xFFU);
    }
    return out;
  };

  auto w1_w = fill_words(inter, hidden, w13_fmt);
  auto w3_w = fill_words(inter, hidden, w13_fmt);
  auto w2_w = fill_words(hidden, inter, w2_fmt);
  auto w1_r = fill_rscale(inter, 0.035F);
  auto w3_r = fill_rscale(inter, 0.035F);
  auto w2_r = fill_rscale(hidden, 0.035F);
  auto w1_o = fill_signs(num_experts, inter);
  auto w3_o = fill_signs(num_experts, inter);
  auto w2_o = fill_signs(num_experts, hidden);
  auto w13_i = fill_signs(num_experts, hidden);
  auto w2_i = fill_signs(num_experts, inter);

  return upload_mivt_expert_layer_from_vectors(
      ctx, w13_fmt, w2_fmt, num_experts, hidden, inter, top_k, w1_w, w1_r, w1_o,
      w3_w, w3_r, w3_o, w2_w, w2_r, w2_o, w13_i, w2_i, true, 10.0F);
}

void write_synthetic_engram_file(const std::filesystem::path &path,
                                 std::uint64_t num_rows, std::uint32_t head_dim,
                                 std::vector<std::uint8_t> &raw_table_out) {
  const std::uint64_t rb = engram_row_bytes(head_dim, EngramRowFormat::fp8_e4m3_ue8m0_row_v1);
  raw_table_out.resize(num_rows * rb, 0U);
  std::mt19937_64 rng(20261216ULL);
  for (std::uint64_t r = 0; r < num_rows; ++r) {
    auto *row_ptr = raw_table_out.data() + r * rb;
    for (std::uint32_t c = 0; c < head_dim; ++c) {
      // Valid finite E4M3FN codes (exponent 1..12, mantissa 0..7)
      const std::uint8_t sgn = ((rng() & 1ULL) != 0ULL) ? 0x80U : 0x00U;
      const std::uint8_t code = static_cast<std::uint8_t>(0x10U + (rng() % 80ULL));
      row_ptr[c] = static_cast<std::uint8_t>(sgn | code);
    }
    for (std::uint32_t g = 0; g < head_dim / 32U; ++g) {
      row_ptr[head_dim + g] = static_cast<std::uint8_t>(124U + (rng() % 5U));
    }
  }
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  ofs.write(reinterpret_cast<const char *>(raw_table_out.data()),
            static_cast<std::streamsize>(raw_table_out.size()));
}

int run_unit_tests(const MetalContext &ctx, const std::filesystem::path &lib_dir) {
  DeepSeekV41MivtEngine engine(ctx, lib_dir);
  const std::uint32_t num_experts = 16;
  const std::uint32_t h = 256;
  const std::uint32_t inter = 128;
  const std::uint32_t top_k = 4;

  std::mt19937 rng(42);
  std::normal_distribution<float> xdist(0.0F, 0.5F);
  Json report = {{"mode", "unit"}, {"apple10", engine.is_apple10()}, {"checks", Json::array()}};

  for (const auto &[fmt13, fmt2, label] :
       std::array<std::tuple<MivtFormatId, MivtFormatId, std::string>, 3>{
           std::make_tuple(MivtFormatId::t2, MivtFormatId::t2p5, "t2_t2p5"),
           std::make_tuple(MivtFormatId::t2p5, MivtFormatId::t3, "t2p5_t3"),
           std::make_tuple(MivtFormatId::t3, MivtFormatId::t3, "t3_t3")}) {
    auto layer = make_synthetic_layer(
        ctx, fmt13, fmt2, num_experts, h, inter, top_k,
        static_cast<std::uint64_t>(fmt13) * 97ULL + 13ULL);

    // 1. M=1 Decode (v3 direct winner) vs exact CPU reference
    std::vector<float> x1(h);
    for (auto &v : x1) {
      v = xdist(rng);
    }
    std::vector<std::int32_t> topk1 = {1, 4, 7, 12};
    std::vector<float> rw1 = {0.40F, 0.25F, 0.20F, 0.15F};
    const auto cpu_y1 = cpu_reference_mivt_moe_f32(layer, x1, topk1, rw1, 1);

    MivtMoeRunStats st4{};
    const auto gpu_4 = engine.forward_decode_m1(
        layer, x1, topk1, rw1, MivtDecodeVariant::four_lane, &st4);
    const double cos4 = cosine_sim(cpu_y1, gpu_4);
    const double mad4 = max_abs_diff(cpu_y1, gpu_4);
    if (cos4 < 0.99999 || mad4 > 1.0e-3) {
      throw std::runtime_error("Decode M=1 parity failed on " + label +
                               " cos4=" + std::to_string(cos4));
    }

    // 2. M=5 (BM=8) and M=16 (BM=16) Verify NAX vs CPU reference
    for (std::uint32_t m_ver : {5U, 16U}) {
      std::vector<float> xm(static_cast<std::size_t>(m_ver) * h);
      for (auto &v : xm) {
        v = xdist(rng);
      }
      std::vector<std::int32_t> tkm(static_cast<std::size_t>(m_ver) * top_k);
      std::vector<float> rwm(static_cast<std::size_t>(m_ver) * top_k);
      for (std::uint32_t r = 0; r < m_ver; ++r) {
        for (std::uint32_t s = 0; s < top_k; ++s) {
          tkm[r * top_k + s] =
              static_cast<std::int32_t>((s < 2U) ? (s + 1U) : ((r + s) % num_experts));
          rwm[r * top_k + s] = 0.25F;
        }
      }
      const auto cpu_ym = cpu_reference_mivt_moe_f32(layer, xm, tkm, rwm, m_ver);
      MivtMoeRunStats stv{};
      const auto gpu_vm = engine.forward_verify_nax(layer, xm, tkm, rwm, m_ver, &stv);
      const double cosv = cosine_sim(cpu_ym, gpu_vm);
      if (cosv < 0.9995) {
        throw std::runtime_error("Verify M=" + std::to_string(m_ver) +
                                 " failed on " + label +
                                 " cos=" + std::to_string(cosv));
      }

      // RowExactPortableV1 T=1 vs T=M bit-exact determinism
      MivtMoeRunStats st_re0{}, st_re1{};
      const auto re_batch = engine.forward(
          layer, xm, tkm, rwm, m_ver, MivtNumericPolicy::row_exact_portable_v1,
          MivtDecodeVariant::four_lane, &st_re0);
      const auto re_row0 = engine.forward(
          layer, std::span<const float>(xm).first(h),
          std::span<const std::int32_t>(tkm).first(top_k),
          std::span<const float>(rwm).first(top_k), 1U,
          MivtNumericPolicy::row_exact_portable_v1,
          MivtDecodeVariant::four_lane, &st_re1);
      if (max_abs_diff(std::span<const float>(re_batch).first(h), re_row0) != 0.0) {
        throw std::runtime_error("RowExactPortableV1 T=1 vs T=M diff != 0");
      }
    }

    // 3. M=96 Prefill W(2.5-3)A8 NAX (Heterogeneous hot BM=64 + tail BM=16 AND uniform BM=64)
    const std::uint32_t m_pre = 96U;
    std::vector<float> xp(static_cast<std::size_t>(m_pre) * h);
    for (auto &v : xp) {
      v = xdist(rng);
    }
    std::vector<std::int32_t> tkp(static_cast<std::size_t>(m_pre) * top_k);
    std::vector<float> rwp(static_cast<std::size_t>(m_pre) * top_k, 0.25F);
    for (std::uint32_t r = 0; r < m_pre; ++r) {
      tkp[r * top_k + 0] = 0; // hot expert (96 tokens -> BM=64)
      tkp[r * top_k + 1] = 1; // hot expert (96 tokens -> BM=64)
      tkp[r * top_k + 2] = static_cast<std::int32_t>(2U + (r % 8U)); // tail (12 tokens -> BM=16)
      tkp[r * top_k + 3] = static_cast<std::int32_t>(10U + (r % 6U)); // tail (16 tokens -> BM=16)
    }
    const auto cpu_yp = cpu_reference_mivt_moe_f32(layer, xp, tkp, rwp, m_pre);
    MivtMoeRunStats st_het{}, st_uni{};
    const auto gpu_het =
        engine.forward_wxa8_prefill(layer, xp, tkp, rwp, m_pre, true, &st_het);
    const auto gpu_uni =
        engine.forward_wxa8_prefill(layer, xp, tkp, rwp, m_pre, false, &st_uni);
    if (st_het.hot_tiles_bm64 == 0U || st_het.tail_tiles_bm16 == 0U) {
      throw std::runtime_error("Expected both hot BM=64 and tail BM=16 tiles in hetero mode");
    }
    if (st_uni.tail_tiles_bm16 != 0U) {
      throw std::runtime_error("Expected 0 tail tiles when hetero_bm=false");
    }
    const double cos_het = cosine_sim(cpu_yp, gpu_het);
    const double cos_uni = cosine_sim(cpu_yp, gpu_uni);
    if (cos_het < 0.998 || cos_uni < 0.998) {
      throw std::runtime_error("WxA8 prefill parity failed on " + label +
                               " cos_het=" + std::to_string(cos_het) +
                               " cos_uni=" + std::to_string(cos_uni));
    }

    report["checks"].push_back({{"precision", label},
                                {"decode_v3_cos", cos4},
                                {"wxa8_hetero_cos", cos_het},
                                {"wxa8_uniform_cos", cos_uni},
                                {"hot_tiles_bm64", st_het.hot_tiles_bm64},
                                {"tail_tiles_bm16", st_het.tail_tiles_bm16}});
  }

  // 4. Verify rollback switches & plan_key_suffix uniqueness
  MivtRuntimeFlags f_default{};
  MivtRuntimeFlags f_no_wxa8{.disable_wxa8 = true};
  DeepSeekV41MivtEngine eng_nowxa8(ctx, lib_dir, f_no_wxa8);
  auto layer_t3 = make_synthetic_layer(ctx, MivtFormatId::t3, MivtFormatId::t3,
                                       8, h, inter, top_k, 777ULL);
  std::vector<float> x20(static_cast<std::size_t>(20U) * h, 0.1F);
  std::vector<std::int32_t> tk20(static_cast<std::size_t>(20U) * top_k, 0);
  std::vector<float> rw20(static_cast<std::size_t>(20U) * top_k, 0.25F);
  MivtMoeRunStats st_nw{};
  static_cast<void>(eng_nowxa8.forward(layer_t3, x20, tk20, rw20, 20U,
                                       MivtNumericPolicy::position_coupled_v1,
                                       MivtDecodeVariant::four_lane, &st_nw));
  if (st_nw.regime != MivtRegime::verify_nax) {
    throw std::runtime_error("OMLX_M5_DISABLE_MIVT_WXA8 failed to route back to Verify NAX");
  }
  if (f_default.plan_key_suffix(MivtFormatId::t2p5, MivtFormatId::t3, 64,
                                MivtNumericPolicy::position_coupled_v1) ==
      f_no_wxa8.plan_key_suffix(MivtFormatId::t2p5, MivtFormatId::t3, 64,
                                MivtNumericPolicy::position_coupled_v1)) {
    throw std::runtime_error("plan_key_suffix collided across rollback flags");
  }

  // 5. WI5.4: Single Continuous MTLCommandBuffer + MTLSharedEvent Engram Bridge
  std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "dsv41_stage5_engram_unit";
  std::filesystem::create_directories(tmp_dir);
  std::vector<std::uint8_t> raw_l1, raw_l14;
  write_synthetic_engram_file(tmp_dir / "l1.bin", 64, 256, raw_l1);
  write_synthetic_engram_file(tmp_dir / "l14.bin", 64, 256, raw_l14);

  auto tbl_l1 = DeepSeekEngramTable::from_raw_file(
      tmp_dir / "l1.bin", 0, 64, 256, EngramRowFormat::fp8_e4m3_ue8m0_row_v1,
      EngramResidency::mmap_offload);
  auto tbl_l14 = DeepSeekEngramTable::from_raw_file(
      tmp_dir / "l14.bin", 0, 64, 256, EngramRowFormat::fp8_e4m3_ue8m0_row_v1,
      EngramResidency::mmap_offload);
  DeepSeekEngramSharedEventBridge bridge(ctx, lib_dir, {tbl_l1, tbl_l14}, 64, false);

  std::vector<std::int64_t> ids_l1 = {3, 17, 29, 44, 61, 8};
  std::vector<std::int64_t> ids_l14 = {5, 11, 22, 33, 55, 62};
  bridge.begin_step_async(1ULL, {ids_l1, ids_l14});

  const std::size_t out_bytes = ids_l1.size() * 256ULL * sizeof(std::uint16_t);
  auto dst_l1 = ctx.make_buffer(out_bytes);
  auto dst_l14 = ctx.make_buffer(out_bytes);
  id<MTLCommandQueue> q =
      (__bridge id<MTLCommandQueue>)ctx.native_mtl_command_queue();
  id<MTLCommandBuffer> cb = [q commandBuffer];
  bridge.encode_wait_and_dequant_into_cb((__bridge void *)cb, 1ULL, 0, dst_l1);
  bridge.encode_wait_and_dequant_into_cb((__bridge void *)cb, 1ULL, 1, dst_l14);
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.status != MTLCommandBufferStatusCompleted) {
    throw std::runtime_error("Single-CB MTLSharedEvent Engram bridge failed");
  }

  const auto check_0ulp = [&](const std::shared_ptr<const DeepSeekEngramTable> &tbl,
                              const std::vector<std::int64_t> &ids,
                              const MetalBuffer &gpu_buf) {
    const auto packed = tbl->read_rows_packed(ids);
    std::vector<std::uint16_t> ref_bf16(ids.size() * 256ULL);
    tbl->dequant_packed_rows_bf16(packed, static_cast<std::uint32_t>(ids.size()),
                                  ref_bf16);
    const auto gpu_bf16 = read_pod_vec<std::uint16_t>(gpu_buf, ref_bf16.size());
    if (ref_bf16 != gpu_bf16) {
      throw std::runtime_error("Engram SharedEvent single-CB output mismatch (!= 0-ULP)");
    }
  };
  check_0ulp(tbl_l1, ids_l1, dst_l1);
  check_0ulp(tbl_l14, ids_l14, dst_l14);
  std::filesystem::remove_all(tmp_dir);

  report["engram_shared_event_0ulp"] = true;
  report["passed"] = true;
  std::cout << report.dump(2) << '\n';
  return 0;
}

int run_cold_probes(const MetalContext &ctx, const std::filesystem::path &lib_dir) {
  DeepSeekV41MivtEngine engine(ctx, lib_dir);
  Json out = {{"mode", "probe"}, {"apple10", engine.is_apple10()}, {"results", Json::array()}};

  const std::uint32_t pool_e = 144;
  const std::uint32_t h = 5120;
  const std::uint32_t inter = 2304;
  const std::uint32_t top_k = 6;

  for (const auto &[fmt13, fmt2, tag] :
       std::array<std::tuple<MivtFormatId, MivtFormatId, std::string>, 2>{
           std::make_tuple(MivtFormatId::t2p5, MivtFormatId::t3, "t2p5_w13_t3_w2"),
           std::make_tuple(MivtFormatId::t3, MivtFormatId::t3, "t3_all")}) {
    auto pool = make_synthetic_layer(ctx, fmt13, fmt2, pool_e, h, inter, top_k,
                                     9001ULL + static_cast<std::uint64_t>(fmt13));

    const auto record = [&](const MivtColdDramProbeResult &r) {
      out["results"].push_back({{"group", tag},
                                {"label", r.label},
                                {"p50_us", r.p50_us},
                                {"p10_us", r.p10_us},
                                {"p90_us", r.p90_us},
                                {"cold_gb_s", r.cold_gb_s},
                                {"effective_tflops", r.effective_tflops},
                                {"bytes_per_dispatch", r.bytes_per_dispatch}});
    };

    record(engine.probe_cold_decode(pool, MivtDecodeVariant::four_lane, 32, 4));
    record(engine.probe_cold_verify(pool, 5U, 32, 4));
    record(engine.probe_cold_verify(pool, 8U, 32, 4));
    record(engine.probe_cold_verify(pool, 16U, 32, 4));
    record(engine.probe_cold_prefill(pool, 512U, false, false, 30, 3));
    record(engine.probe_cold_prefill(pool, 512U, true, false, 30, 3));
    record(engine.probe_cold_prefill(pool, 512U, true, true, 30, 3));
    record(engine.probe_cold_prefill(pool, 2048U, false, false, 30, 3));
    record(engine.probe_cold_prefill(pool, 2048U, true, false, 30, 3));
    record(engine.probe_cold_prefill(pool, 2048U, true, true, 30, 3));
  }

  std::cout << out.dump(2) << '\n';
  return 0;
}

int run_real4l_tests(const MetalContext &ctx,
                     const std::filesystem::path &lib_dir,
                     const std::filesystem::path &model_dir) {
  DeepSeekV41MivtEngine engine(ctx, lib_dir);
  const auto model_art = ArtifactModel::open(model_dir / "model.miv", false);
  const auto engram_art = ArtifactModel::open(model_dir / "engram.miv", false);

  Json report = {{"mode", "real4l"},
                 {"apple10", engine.is_apple10()},
                 {"model_dir", model_dir.string()},
                 {"layers", Json::array()}};

  std::mt19937 rng(121405);
  std::normal_distribution<float> xdist(0.0F, 0.35F);

  for (std::uint32_t li = 0; li < 4U; ++li) {
    auto layer = upload_mivt_expert_layer_from_artifact(
        ctx, model_art, "layers." + std::to_string(li), 48U);
    const std::uint32_t h = layer.hidden_size;
    const std::uint32_t k = layer.top_k;

    // 1. M=1 Decode
    std::vector<float> x1(h);
    for (auto &v : x1) {
      v = xdist(rng);
    }
    std::vector<std::int32_t> tk1 = {0, 3, 9, 14, 27, 41};
    std::vector<float> rw1 = {0.30F, 0.25F, 0.15F, 0.12F, 0.10F, 0.08F};
    const auto cpu_y1 = cpu_reference_mivt_moe_f32(layer, x1, tk1, rw1, 1);
    const auto gpu_d1 = engine.forward_decode_m1(
        layer, x1, tk1, rw1, MivtDecodeVariant::four_lane);
    const double cos_d1 = cosine_sim(cpu_y1, gpu_d1);
    if (cos_d1 < 0.99999) {
      throw std::runtime_error("Real L" + std::to_string(li) + " M=1 cos=" +
                               std::to_string(cos_d1));
    }

    // 2. Real T=64 W(2.5-3)A8 Prefill vs W(2.5-3)A16 & 5-sec T=1 vs T=64 RowExact
    const std::uint32_t m64 = 64U;
    std::vector<float> x64(static_cast<std::size_t>(m64) * h);
    for (auto &v : x64) {
      v = xdist(rng);
    }
    std::vector<std::int32_t> tk64(static_cast<std::size_t>(m64) * k);
    std::vector<float> rw64(static_cast<std::size_t>(m64) * k);
    for (std::uint32_t r = 0; r < m64; ++r) {
      for (std::uint32_t s = 0; s < k; ++s) {
        tk64[r * k + s] =
            static_cast<std::int32_t>((s < 2U) ? (s * 2U) : ((r * 5U + s * 7U) % 48U));
        rw64[r * k + s] = rw1[s];
      }
    }
    const auto gpu_a16 = engine.forward_verify_nax(layer, x64, tk64, rw64, m64);
    const auto gpu_a8 = engine.forward_wxa8_prefill(layer, x64, tk64, rw64, m64, true);
    const double cos_a8_vs_a16 = cosine_sim(gpu_a16, gpu_a8);

    const auto re_64 = engine.forward(
        layer, x64, tk64, rw64, m64, MivtNumericPolicy::row_exact_portable_v1);
    const auto re_1 = engine.forward(
        layer, std::span<const float>(x64).first(h),
        std::span<const std::int32_t>(tk64).first(k),
        std::span<const float>(rw64).first(k), 1U,
        MivtNumericPolicy::row_exact_portable_v1);
    const double t1_t64_diff =
        max_abs_diff(std::span<const float>(re_64).first(h), re_1);

    if (cos_a8_vs_a16 < 0.999 || t1_t64_diff != 0.0) {
      throw std::runtime_error(
          "Real L" + std::to_string(li) + " failed gate: cos_a8_vs_a16=" +
          std::to_string(cos_a8_vs_a16) + " t1_t64_diff=" +
          std::to_string(t1_t64_diff));
    }

    report["layers"].push_back({{"layer", li},
                                {"w13_format", std::string(mivt_format_name(layer.w13_format))},
                                {"w2_format", std::string(mivt_format_name(layer.w2_format))},
                                {"decode_cos_vs_cpu", cos_d1},
                                {"wxa8_vs_wa16_cos", cos_a8_vs_a16},
                                {"row_exact_t1_vs_t64_max_abs_diff", t1_t64_diff}});
  }

  // Real 189 GiB SSD engram.miv L1 + L14 via single-CB MTLSharedEvent bridge
  auto tbl1 = DeepSeekEngramTable::from_artifact(
      engram_art, "layers.1.engram.embed", EngramResidency::mmap_offload);
  auto tbl14 = DeepSeekEngramTable::from_artifact(
      engram_art, "layers.14.engram.embed", EngramResidency::mmap_offload);
  DeepSeekEngramSharedEventBridge bridge(ctx, lib_dir, {tbl1, tbl14}, 64, false);
  std::vector<std::int64_t> r1 = {123456, 7890123, 55555555, 198765432, 300123456, 42};
  std::vector<std::int64_t> r14 = {987654, 4321098, 77777777, 211111111, 350000123, 99};

  const auto t0 = std::chrono::steady_clock::now();
  bridge.begin_step_async(7ULL, {r1, r14});
  auto dst1 = ctx.make_buffer(r1.size() * 256ULL * sizeof(std::uint16_t));
  auto dst14 = ctx.make_buffer(r14.size() * 256ULL * sizeof(std::uint16_t));
  id<MTLCommandQueue> q =
      (__bridge id<MTLCommandQueue>)ctx.native_mtl_command_queue();
  id<MTLCommandBuffer> cb = [q commandBuffer];
  bridge.encode_wait_and_dequant_into_cb((__bridge void *)cb, 7ULL, 0, dst1);
  bridge.encode_wait_and_dequant_into_cb((__bridge void *)cb, 7ULL, 1, dst14);
  [cb commit];
  [cb waitUntilCompleted];
  const double bridge_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
          .count();

  const auto verify_real_engram = [&](const std::shared_ptr<const DeepSeekEngramTable> &tbl,
                                      const std::vector<std::int64_t> &ids,
                                      const MetalBuffer &gpu_b) {
    const auto pk = tbl->read_rows_packed(ids);
    std::vector<std::uint16_t> ref_bf16(ids.size() * 256ULL);
    tbl->dequant_packed_rows_bf16(pk, static_cast<std::uint32_t>(ids.size()),
                                  ref_bf16);
    const auto gpu_bf16 = read_pod_vec<std::uint16_t>(gpu_b, ref_bf16.size());
    if (ref_bf16 != gpu_bf16) {
      throw std::runtime_error("Real engram.miv SharedEvent 0-ULP mismatch");
    }
  };
  verify_real_engram(tbl1, r1, dst1);
  verify_real_engram(tbl14, r14, dst14);

  report["real_engram_shared_event_0ulp"] = true;
  report["real_engram_bridge_ms"] = bridge_ms;
  report["engram_metal_resident_bytes"] =
      tbl1->metal_resident_bytes() + tbl14->metal_resident_bytes();
  report["passed"] = true;
  std::cout << report.dump(2) << '\n';
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 2) {
      std::cerr << "Usage: " << argv[0]
                << " <metallib_dir> [--mode unit|probe|real4l] [--model-dir <dir>]\n";
      return 2;
    }
    const std::filesystem::path lib_dir = argv[1];
    std::string mode = "unit";
    std::filesystem::path model_dir;
    for (int i = 2; i < argc; ++i) {
      const std::string_view arg = argv[i];
      if (arg == "--mode" && i + 1 < argc) {
        mode = argv[++i];
      } else if (arg == "--model-dir" && i + 1 < argc) {
        model_dir = argv[++i];
      }
    }
    auto ctx = MetalContext::create();
    if (mode == "unit") {
      return run_unit_tests(ctx, lib_dir);
    }
    if (mode == "probe") {
      return run_cold_probes(ctx, lib_dir);
    }
    if (mode == "real4l") {
      if (model_dir.empty()) {
        throw std::invalid_argument("--model-dir is required for --mode real4l");
      }
      return run_real4l_tests(ctx, lib_dir, model_dir);
    }
    throw std::invalid_argument("Unknown mode: " + mode);
  } catch (const std::exception &ex) {
    std::cerr << "dsv41_stage5_tests error: " << ex.what() << '\n';
    return 1;
  }
}
