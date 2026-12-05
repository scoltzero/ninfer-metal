#include "omlx_m5/artifact.h"
#include "omlx_m5/engine.h"
#include "omlx_m5/layer_schedule.h"
#include "omlx_m5/metal.h"
#include "omlx_m5/model_config.h"
#include "omlx_m5/qwen_forward.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace omlx::m5;
using namespace std::chrono_literals;

namespace {

void require(bool ok, const std::string &why) {
  if (!ok) {
    throw std::runtime_error(why);
  }
}

uint16_t f32_to_bf16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
    return static_cast<uint16_t>((u >> 16u) | 0x0040u);
  }
  const uint32_t lsb = (u >> 16u) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16u);
}

float bf16_to_f32(uint16_t b) {
  uint32_t u = uint32_t(b) << 16u;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

std::vector<float> bf16_vec_to_f32(std::span<const std::byte> src) {
  require((src.size() & 1ULL) == 0ULL, "odd BF16 byte count");
  std::vector<float> dst(src.size() / 2ULL);
  for (std::size_t i = 0; i < dst.size(); ++i) {
    uint16_t raw = 0;
    std::memcpy(&raw, src.data() + i * 2ULL, 2);
    dst[i] = bf16_to_f32(raw);
  }
  return dst;
}

double cosine_similarity(std::span<const float> a, std::span<const float> b) {
  require(a.size() == b.size() && !a.empty(), "cosine vector size mismatch");
  double dot = 0.0;
  double na = 0.0;
  double nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += double(a[i]) * double(b[i]);
    na += double(a[i]) * double(a[i]);
    nb += double(b[i]) * double(b[i]);
  }
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

struct MetalHarness {
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  id<MTLCommandQueue> queue = [device newCommandQueue];
  id<MTLLibrary> qwen_lib = nil;
  id<MTLLibrary> mlp_lib = nil;
  id<MTLLibrary> w4a8_lib = nil;

  explicit MetalHarness(const std::filesystem::path &lib_dir) {
    require(device != nil && queue != nil, "Metal device/queue unavailable");
    auto load_lib = [&](const char *file, bool required) -> id<MTLLibrary> {
      const auto p = lib_dir / file;
      if (!std::filesystem::is_regular_file(p)) {
        require(!required, std::string("missing metallib: ") + p.string());
        return nil;
      }
      NSError *err = nil;
      auto url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:p.c_str()]];
      id<MTLLibrary> lib = [device newLibraryWithURL:url error:&err];
      require(lib != nil, std::string("failed loading metallib: ") + p.string());
      return lib;
    };
    qwen_lib = load_lib("omlx_m5_qwen_forward.metallib", true);
    mlp_lib = load_lib("omlx_m5_mlp.metallib", true);
    w4a8_lib = load_lib("omlx_m5_w4a8_nax.metallib", false);
  }

  id<MTLBuffer> make_buf(std::size_t bytes) {
    id<MTLBuffer> b = [device newBufferWithLength:std::max<std::size_t>(bytes, 16)
                                          options:MTLResourceStorageModeShared];
    require(b != nil, "Metal buffer allocation failed");
    std::memset(b.contents, 0, b.length);
    return b;
  }

  id<MTLComputePipelineState> pso(id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    require(fn != nil, std::string("missing Metal function: ") + [name UTF8String]);
    id<MTLComputePipelineState> p =
        [device newComputePipelineStateWithFunction:fn error:&err];
    require(p != nil, std::string("PSO compile failed: ") + [name UTF8String]);
    return p;
  }

  void run_threads(id<MTLComputePipelineState> p, NSArray<id<MTLBuffer>> *bufs,
                   const void *params, std::size_t pbytes, MTLSize grid,
                   MTLSize tg) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p];
    for (NSUInteger i = 0; i < bufs.count; ++i) {
      [enc setBuffer:bufs[i] offset:0 atIndex:i];
    }
    [enc setBytes:params length:pbytes atIndex:bufs.count];
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    require(cb.status == MTLCommandBufferStatusCompleted, "Metal dispatch failed");
  }
};

void test_fused_moe_combine_zero_ulp(MetalHarness &m) {
  constexpr uint32_t T = 53u;
  constexpr uint32_t K = 10u;
  constexpr uint32_t H = 2560u;
  const std::size_t exp_n = std::size_t(T) * K * H;
  const std::size_t sc_n = std::size_t(T) * K;
  const std::size_t out_n = std::size_t(T) * H;

  std::vector<uint16_t> exp_init(exp_n);
  std::vector<uint16_t> sc_init(sc_n);
  std::vector<uint16_t> sh_init(out_n);
  std::vector<uint16_t> sg_init(T);
  for (std::size_t i = 0; i < exp_n; ++i) {
    exp_init[i] = f32_to_bf16(std::sin(float(i) * 0.017f) * 1.3f);
  }
  for (std::size_t i = 0; i < sc_n; ++i) {
    sc_init[i] = f32_to_bf16(0.05f + 0.09f * float(i % K));
  }
  for (std::size_t i = 0; i < out_n; ++i) {
    sh_init[i] = f32_to_bf16(std::cos(float(i) * 0.013f) * 0.9f);
  }
  for (std::size_t i = 0; i < T; ++i) {
    sg_init[i] = f32_to_bf16(std::sin(float(i) * 0.31f) * 1.8f);
  }

  auto b_exp_ref = m.make_buf(exp_n * 2);
  auto b_exp_opt = m.make_buf(exp_n * 2);
  auto b_sc = m.make_buf(sc_n * 2);
  auto b_sh = m.make_buf(out_n * 2);
  auto b_sg = m.make_buf(T * 2);
  auto b_out_ref = m.make_buf(out_n * 2);
  auto b_out_opt = m.make_buf(out_n * 2);
  auto b_red_ref = m.make_buf(out_n * 2);
  auto b_red_opt = m.make_buf(out_n * 2);
  std::memcpy(b_exp_ref.contents, exp_init.data(), exp_n * 2);
  std::memcpy(b_exp_opt.contents, exp_init.data(), exp_n * 2);
  std::memcpy(b_sc.contents, sc_init.data(), sc_n * 2);
  std::memcpy(b_sh.contents, sh_init.data(), out_n * 2);
  std::memcpy(b_sg.contents, sg_init.data(), T * 2);

  const uint32_t p[4] = {T, K, H, 0u};
  m.run_threads(m.pso(m.qwen_lib, @"qwen4_weight_experts"),
                @[ b_exp_ref, b_sc ], p, sizeof(p),
                MTLSizeMake(exp_n, 1, 1), MTLSizeMake(128, 1, 1));
  m.run_threads(m.pso(m.qwen_lib, @"qwen4_shared_combine"),
                @[ b_exp_ref, b_sh, b_sg, b_out_ref ], p, sizeof(p),
                MTLSizeMake(out_n, 1, 1), MTLSizeMake(128, 1, 1));
  m.run_threads(m.pso(m.mlp_lib, @"omlx_m5_moe_topk_reduce"),
                @[ b_exp_ref, b_red_ref ], p, sizeof(p),
                MTLSizeMake(out_n, 1, 1), MTLSizeMake(128, 1, 1));

  m.run_threads(m.pso(m.qwen_lib, @"qwen4_weighted_shared_combine"),
                @[ b_exp_opt, b_sc, b_sh, b_sg, b_out_opt ], p, sizeof(p),
                MTLSizeMake(std::size_t(T) * (H >> 2u), 1, 1),
                MTLSizeMake(128, 1, 1));
  m.run_threads(m.pso(m.qwen_lib, @"qwen4_weighted_topk_reduce"),
                @[ b_exp_opt, b_sc, b_red_opt ], p, sizeof(p),
                MTLSizeMake(std::size_t(T) * (H >> 2u), 1, 1),
                MTLSizeMake(128, 1, 1));

  require(std::memcmp(b_out_ref.contents, b_out_opt.contents, out_n * 2) == 0,
          "qwen4_weighted_shared_combine must be 0-ULP bit-exact");
  require(std::memcmp(b_red_ref.contents, b_red_opt.contents, out_n * 2) == 0,
          "qwen4_weighted_topk_reduce must be 0-ULP bit-exact");
}

void test_fused_w4a8_hc_kernels_zero_ulp(MetalHarness &m) {
  if (m.w4a8_lib == nil) {
    return;
  }
  constexpr uint32_t rows = 53u;
  constexpr uint32_t mp = 64u;
  constexpr uint32_t H = 256u;
  constexpr uint32_t streams = 4u;
  constexpr uint32_t W = H * streams;
  constexpr uint32_t rank = 128u;
  const float eps = 1e-6f;

  struct HcP {
    uint32_t rows, h, streams;
    float eps;
  };
  struct QuantP {
    uint32_t k, mp, reserved, rows;
  };
  struct GnA8P {
    uint32_t rows, h, streams, mp;
    float eps;
    uint32_t flags;
  };
  struct ActA8P {
    uint32_t rows, k, streams, mp, flags;
  };
  struct MixA8P {
    uint32_t rows, h, streams, mp, flags;
  };

  for (const bool deferred : {false, true}) {
    for (const bool fwht : {false, true}) {
      auto x_ref = m.make_buf(std::size_t(rows) * W * 2);
      auto x_opt = m.make_buf(std::size_t(rows) * W * 2);
      auto br = m.make_buf(std::size_t(rows) * H * 2);
      auto inj = m.make_buf(std::size_t(rows) * streams * 2);
      auto nw = m.make_buf(std::size_t(W) * 2);
      auto y_ref = m.make_buf(std::size_t(rows) * W * 2);
      auto y_opt = m.make_buf(std::size_t(rows) * W * 2);

      auto *xp = static_cast<uint16_t *>(x_ref.contents);
      for (std::size_t i = 0; i < std::size_t(rows) * W; ++i) {
        xp[i] = f32_to_bf16(std::sin(float(i) * 0.021f) * 2.1f);
      }
      std::memcpy(x_opt.contents, x_ref.contents, std::size_t(rows) * W * 2);
      auto *bp = static_cast<uint16_t *>(br.contents);
      for (std::size_t i = 0; i < std::size_t(rows) * H; ++i) {
        bp[i] = f32_to_bf16(std::cos(float(i) * 0.019f) * 1.4f);
      }
      auto *ip = static_cast<uint16_t *>(inj.contents);
      for (std::size_t i = 0; i < std::size_t(rows) * streams; ++i) {
        ip[i] = f32_to_bf16(0.4f + 0.3f * std::sin(float(i) * 0.37f));
      }
      auto *wp = static_cast<uint16_t *>(nw.contents);
      for (std::size_t i = 0; i < W; ++i) {
        wp[i] = f32_to_bf16(0.15f * std::cos(float(i) * 0.07f));
      }

      const std::size_t qa_bytes = std::size_t(mp) * W;
      const std::size_t sra_bytes = std::size_t(W / 64u) * mp * 4;
      auto qa_ref = m.make_buf(qa_bytes);
      auto sa_ref = m.make_buf(sra_bytes);
      auto ra_ref = m.make_buf(sra_bytes);
      auto qa_opt = m.make_buf(qa_bytes);
      auto sa_opt = m.make_buf(sra_bytes);
      auto ra_opt = m.make_buf(sra_bytes);
      std::memset(qa_opt.contents, 0x5A, qa_bytes);
      std::memset(sa_opt.contents, 0x5A, sra_bytes);
      std::memset(ra_opt.contents, 0x5A, sra_bytes);

      const HcP hcp{rows, H, streams, eps};
      if (deferred) {
        m.run_threads(m.pso(m.qwen_lib, @"qwen4_write_group_norm"),
                      @[ x_ref, br, inj, nw, y_ref ], &hcp, sizeof(hcp),
                      MTLSizeMake(256, std::size_t(rows) * streams, 1),
                      MTLSizeMake(256, 1, 1));
      } else {
        m.run_threads(m.pso(m.qwen_lib, @"qwen4_group_norm"),
                      @[ x_ref, nw, y_ref ], &hcp, sizeof(hcp),
                      MTLSizeMake(256, std::size_t(rows) * streams, 1),
                      MTLSizeMake(256, 1, 1));
      }
      const QuantP qp{W, mp, 0u, rows};
      m.run_threads(
          m.pso(m.w4a8_lib, fwht ? @"omlx_m5_quantize_a8_g64_fwht64"
                                 : @"omlx_m5_quantize_a8_g64"),
          @[ y_ref, qa_ref, sa_ref, ra_ref ], &qp, sizeof(qp),
          MTLSizeMake(std::size_t(W / 64u) * 32u, mp, 1), MTLSizeMake(32, 1, 1));

      const GnA8P gnp{rows, H, streams, mp, eps, fwht ? 1u : 0u};
      if (deferred) {
        m.run_threads(m.pso(m.w4a8_lib, @"omlx_m5_qwen4_write_group_norm_a8_g64"),
                      @[ x_opt, br, inj, nw, y_opt, qa_opt, sa_opt, ra_opt ],
                      &gnp, sizeof(gnp),
                      MTLSizeMake(256, std::size_t(mp) * streams, 1),
                      MTLSizeMake(256, 1, 1));
      } else {
        m.run_threads(m.pso(m.w4a8_lib, @"omlx_m5_qwen4_group_norm_a8_g64"),
                      @[ x_opt, nw, y_opt, qa_opt, sa_opt, ra_opt ], &gnp,
                      sizeof(gnp),
                      MTLSizeMake(256, std::size_t(mp) * streams, 1),
                      MTLSizeMake(256, 1, 1));
      }
      require(std::memcmp(x_ref.contents, x_opt.contents,
                          std::size_t(rows) * W * 2) == 0,
              "qwen4_group_norm_a8_g64 x writeback mismatch");
      require(std::memcmp(y_ref.contents, y_opt.contents,
                          std::size_t(rows) * W * 2) == 0,
              "qwen4_group_norm_a8_g64 y_bf16 mismatch");
      require(std::memcmp(qa_ref.contents, qa_opt.contents, qa_bytes) == 0,
              "qwen4_group_norm_a8_g64 qa mismatch");
      require(std::memcmp(sa_ref.contents, sa_opt.contents, sra_bytes) == 0,
              "qwen4_group_norm_a8_g64 sa mismatch");
      require(std::memcmp(ra_ref.contents, ra_opt.contents, sra_bytes) == 0,
              "qwen4_group_norm_a8_g64 ra mismatch");
    }
  }

  for (const bool fwht : {false, true}) {
    auto down_ref = m.make_buf(std::size_t(rows) * rank * 2);
    auto down_opt = m.make_buf(std::size_t(rows) * rank * 2);
    auto *dp = static_cast<uint16_t *>(down_ref.contents);
    for (std::size_t i = 0; i < std::size_t(rows) * rank; ++i) {
      dp[i] = f32_to_bf16(std::sin(float(i) * 0.031f) * 3.0f);
    }
    std::memcpy(down_opt.contents, down_ref.contents,
                std::size_t(rows) * rank * 2);

    const std::size_t qa_bytes = std::size_t(mp) * rank;
    const std::size_t sra_bytes = std::size_t(rank / 64u) * mp * 4;
    auto qa_ref = m.make_buf(qa_bytes);
    auto sa_ref = m.make_buf(sra_bytes);
    auto ra_ref = m.make_buf(sra_bytes);
    auto qa_opt = m.make_buf(qa_bytes);
    auto sa_opt = m.make_buf(sra_bytes);
    auto ra_opt = m.make_buf(sra_bytes);
    std::memset(qa_opt.contents, 0x7F, qa_bytes);

    const HcP act_ref_p{rows, rank, streams, 0.0f};
    m.run_threads(m.pso(m.qwen_lib, @"qwen4_mix_activation"), @[ down_ref ],
                  &act_ref_p, sizeof(act_ref_p),
                  MTLSizeMake(std::size_t(rows) * rank, 1, 1),
                  MTLSizeMake(128, 1, 1));
    const QuantP qp{rank, mp, 0u, rows};
    m.run_threads(
        m.pso(m.w4a8_lib, fwht ? @"omlx_m5_quantize_a8_g64_fwht64"
                               : @"omlx_m5_quantize_a8_g64"),
        @[ down_ref, qa_ref, sa_ref, ra_ref ], &qp, sizeof(qp),
        MTLSizeMake(std::size_t(rank / 64u) * 32u, mp, 1), MTLSizeMake(32, 1, 1));

    const ActA8P act_opt_p{rows, rank, streams, mp, 1u | (fwht ? 2u : 0u)};
    m.run_threads(m.pso(m.w4a8_lib, @"omlx_m5_qwen4_mix_activation_a8_g64"),
                  @[ down_opt, qa_opt, sa_opt, ra_opt ], &act_opt_p,
                  sizeof(act_opt_p),
                  MTLSizeMake(std::size_t(rank / 64u) * 32u, mp, 1),
                  MTLSizeMake(32, 1, 1));
    require(std::memcmp(down_ref.contents, down_opt.contents,
                        std::size_t(rows) * rank * 2) == 0,
            "qwen4_mix_activation_a8_g64 bf16 mismatch");
    require(std::memcmp(qa_ref.contents, qa_opt.contents, qa_bytes) == 0 &&
                std::memcmp(sa_ref.contents, sa_opt.contents, sra_bytes) == 0 &&
                std::memcmp(ra_ref.contents, ra_opt.contents, sra_bytes) == 0,
            "qwen4_mix_activation_a8_g64 quant mismatch");
  }

  for (const bool fwht : {false, true}) {
    auto up = m.make_buf(std::size_t(rows) * W * 2);
    auto normed = m.make_buf(std::size_t(rows) * W * 2);
    auto out_ref = m.make_buf(std::size_t(rows) * H * 2);
    auto out_opt = m.make_buf(std::size_t(rows) * H * 2);
    auto *up_p = static_cast<uint16_t *>(up.contents);
    auto *nm_p = static_cast<uint16_t *>(normed.contents);
    for (std::size_t i = 0; i < std::size_t(rows) * W; ++i) {
      up_p[i] = f32_to_bf16(std::sin(float(i) * 0.027f) * 1.9f);
      nm_p[i] = f32_to_bf16(std::cos(float(i) * 0.023f) * 1.5f);
    }
    const std::size_t qa_bytes = std::size_t(mp) * H;
    const std::size_t sra_bytes = std::size_t(H / 64u) * mp * 4;
    auto qa_ref = m.make_buf(qa_bytes);
    auto sa_ref = m.make_buf(sra_bytes);
    auto ra_ref = m.make_buf(sra_bytes);
    auto qa_opt = m.make_buf(qa_bytes);
    auto sa_opt = m.make_buf(sra_bytes);
    auto ra_opt = m.make_buf(sra_bytes);
    std::memset(qa_opt.contents, 0x33, qa_bytes);

    const HcP mix_ref_p{rows, H, streams, 0.0f};
    m.run_threads(m.pso(m.qwen_lib, @"qwen4_mix"), @[ up, normed, out_ref ],
                  &mix_ref_p, sizeof(mix_ref_p),
                  MTLSizeMake(std::size_t(rows) * H, 1, 1),
                  MTLSizeMake(128, 1, 1));
    const QuantP qp{H, mp, 0u, rows};
    m.run_threads(
        m.pso(m.w4a8_lib, fwht ? @"omlx_m5_quantize_a8_g64_fwht64"
                               : @"omlx_m5_quantize_a8_g64"),
        @[ out_ref, qa_ref, sa_ref, ra_ref ], &qp, sizeof(qp),
        MTLSizeMake(std::size_t(H / 64u) * 32u, mp, 1), MTLSizeMake(32, 1, 1));

    const MixA8P mix_opt_p{rows, H, streams, mp, fwht ? 1u : 0u};
    m.run_threads(m.pso(m.w4a8_lib, @"omlx_m5_qwen4_mix_a8_g64"),
                  @[ up, normed, out_opt, qa_opt, sa_opt, ra_opt ], &mix_opt_p,
                  sizeof(mix_opt_p),
                  MTLSizeMake(std::size_t(H / 64u) * 32u, mp, 1),
                  MTLSizeMake(32, 1, 1));
    require(std::memcmp(out_ref.contents, out_opt.contents,
                        std::size_t(rows) * H * 2) == 0,
            "qwen4_mix_a8_g64 bf16 mismatch");
    require(std::memcmp(qa_ref.contents, qa_opt.contents, qa_bytes) == 0 &&
                std::memcmp(sa_ref.contents, sa_opt.contents, sra_bytes) == 0 &&
                std::memcmp(ra_ref.contents, ra_opt.contents, sra_bytes) == 0,
            "qwen4_mix_a8_g64 quant mismatch");
  }
}

void test_chunk_prefill_last_row_head_and_verify_parity(
    const std::filesystem::path &fixture_dir,
    const std::filesystem::path &lib_dir) {
  auto ctx = MetalContext::create();
  auto artifact = ArtifactModel::open(fixture_dir / "model.miv", true);
  auto cfg = load_qwen_model_config(fixture_dir / "source/config.json");
  reconcile_qwen_config_with_artifact(cfg, artifact);
  auto catalog = build_qwen_layer_catalog(artifact, cfg, 128);
  auto plan = plan_model_materialization(artifact, ctx, {.ple_residency = "resident"});
  auto weights = materialize_model(artifact, std::move(plan), ctx);

  QwenForward fast_pf(ctx, weights, catalog, cfg, 128, lib_dir, {},
                      /*inspect_routes=*/false, /*speculative=*/true,
                      /*enable_m4_short_routes=*/false, std::nullopt,
                      /*enable_attention_split=*/true, /*enable_batch=*/true,
                      std::nullopt, LinearNumericPolicy::RowExactPortableV1,
                      SamplingContract::PositionCoupledV1,
                      AttentionNumericPolicy::Legacy,
                      /*inspect_tensors_workspace=*/false);
  QwenForward full_ws(ctx, weights, catalog, cfg, 128, lib_dir, {},
                      /*inspect_routes=*/false, /*speculative=*/true,
                      /*enable_m4_short_routes=*/false, std::nullopt,
                      /*enable_attention_split=*/true, /*enable_batch=*/true,
                      std::nullopt, LinearNumericPolicy::RowExactPortableV1,
                      SamplingContract::PositionCoupledV1,
                      AttentionNumericPolicy::Legacy,
                      /*inspect_tensors_workspace=*/true);

  std::vector<std::uint32_t> prompt(80);
  for (std::size_t i = 0; i < prompt.size(); ++i) {
    prompt[i] = std::uint32_t((i * 11U + 5U) % 110U) + 8U;
  }
  const GpuSamplingOptions samp{
      .temperature = 0.0F,
      .top_k = 1U,
      .top_p = 1.0F,
      .seed = 7ULL,
      .contract = SamplingContract::PositionCoupledV1,
  };

  // 1. Multi-chunk run_trunk (64, skips final_hc) + final chunk (16 > 8, uses
  // extract_last_row_head + 1-row final_hc + t=1 lm_head) vs full-row reference.
  fast_pf.reset();
  (void)fast_pf.run_trunk(std::span(prompt).subspan(0, 64), true);
  const auto fast_res =
      fast_pf.run(std::span(prompt).subspan(64, 16), samp, /*inspect=*/false,
                  /*use_icb=*/true);
  const auto fast_last_logits = bf16_vec_to_f32(fast_pf.read_last_logits_bf16());

  // Verify inspect_tensors replay on fast_pf (tokens.size() == 16 > 8) still
  // reconstructs all 16 * vocab logits from preserved 4-stream hc_hidden.
  fast_pf.reset();
  (void)fast_pf.run_trunk(std::span(prompt).subspan(0, 64), true);
  const auto fast_inspect =
      fast_pf.run(std::span(prompt).subspan(64, 16), samp, /*inspect=*/true);
  require(fast_inspect.logits.size() == 16ULL * std::size_t(cfg.vocab_size),
          "inspect_tensors on extract_last_row_head chunk must return all rows");

  full_ws.reset();
  const auto full_res = full_ws.run(prompt, samp, /*inspect=*/true);
  require(full_res.logits.size() == prompt.size() * std::size_t(cfg.vocab_size),
          "full_ws must return all prompt rows");
  const std::span<const float> ref_last_row(
      full_res.logits.data() +
          (prompt.size() - 1ULL) * std::size_t(cfg.vocab_size),
      std::size_t(cfg.vocab_size));

  const double cos_chunk = cosine_similarity(fast_last_logits, ref_last_row);
  require(cos_chunk >= 0.9999,
          "extract_last_row_head + trunk_only cosine dropped: " +
              std::to_string(cos_chunk));
  require(fast_res.token == full_res.token,
          "extract_last_row_head sampled token diverged from full-row prefill");

  // Also compare against sequential T=1 step-by-step prefill oracle.
  fast_pf.reset();
  std::uint32_t seq_tok = 0U;
  for (std::size_t i = 0; i < prompt.size(); ++i) {
    const std::array<std::uint32_t, 1> one{prompt[i]};
    seq_tok = fast_pf.run(one, samp, false, true).token;
  }
  const auto seq_last_logits = bf16_vec_to_f32(fast_pf.read_last_logits_bf16());
  const double cos_seq = cosine_similarity(fast_last_logits, seq_last_logits);
  require(cos_seq >= 0.9999 && fast_res.token == seq_tok,
          "chunk prefill diverged from sequential T=1 oracle");

  // 2. Multi-row MTP verify (T=4) still computes full [4, vocab] logits cleanly.
  const std::array<std::uint32_t, 4> draft{12U, 19U, 27U, 35U};
  const auto ver = fast_pf.verify(draft, samp, /*inspect_tensors=*/true);
  require(ver.logits.size() == 4ULL * std::size_t(cfg.vocab_size),
          "verify(T=4) must still produce all 4 rows of logits");
  fast_pf.abort_verify();
}

void test_dual_slot_ttft_and_tail_batching(
    const std::filesystem::path &fixture_dir,
    const std::filesystem::path &lib_dir) {
  auto make_opts = [&](int conc, bool mtp) {
    LoadOptions o;
    o.model_dir = (fixture_dir / "source").string();
    o.max_context = 1024;
    o.max_concurrency = conc;
    o.ple_residency = "resident";
    o.kv_dtype = "bf16";
    o.sampling_contract = "position_coupled_v1";
    o.prefill_linear_mode = PrefillLinearMode::Auto;
    o.speculative.backend =
        mtp ? SpeculativeBackend::mtp : SpeculativeBackend::none;
    o.path_overrides["artifact"] = (fixture_dir / "model.miv").string();
    o.path_overrides["qwen_ar_metallib"] =
        (lib_dir / "omlx_m5_qwen_ar.metallib").string();
    if (conc >= 2) {
      o.path_overrides["batch_mode"] = "on";
    }
    return o;
  };
  auto make_req = [](std::uint32_t seed, std::size_t len, std::int32_t gen) {
    SubmitRequest r;
    r.prompt_tokens.reserve(len);
    for (std::size_t i = 0; i < len; ++i) {
      std::uint32_t tok = (31U * std::uint32_t(i) + seed * 17U + 3U) % 120U + 8U;
      r.prompt_tokens.push_back(std::int32_t(tok));
    }
    r.max_new_tokens = gen;
    r.sampling.temperature = 0.0F;
    r.sampling.top_k = 1;
    r.sampling.top_p = 1.0F;
    r.sampling.seed = seed;
    return r;
  };
  auto run_all = [](Engine &eng, const std::vector<SubmitRequest> &reqs) {
    std::vector<std::uint64_t> ids;
    for (const auto &r : reqs) {
      ids.push_back(eng.submit(r));
    }
    std::map<std::uint64_t, std::vector<std::int32_t>> out;
    std::size_t done = 0;
    const auto deadline = std::chrono::steady_clock::now() + 30s;
    while (done < ids.size()) {
      require(std::chrono::steady_clock::now() < deadline,
              "timed out waiting for NativeBackend dual-slot requests");
      for (const auto &ev : eng.poll_events(50ms)) {
        if (ev.kind == EventKind::tokens) {
          auto &dst = out[ev.request_id];
          dst.insert(dst.end(), ev.tokens.begin(), ev.tokens.end());
        } else if (ev.kind == EventKind::finished) {
          ++done;
        } else {
          throw std::runtime_error("engine request failed: " + ev.error);
        }
      }
    }
    std::vector<std::vector<std::int32_t>> ordered;
    ordered.reserve(ids.size());
    for (auto id : ids) {
      ordered.push_back(std::move(out[id]));
    }
    return ordered;
  };

  // Pair 1: 8 + 16 = 24 <= 24 (max-capacity Packed Multi-Slot TTFT Prefill).
  // Pair 2: 257 + 518 (multi-chunk trunk + 1-token packed tail & 6-token tail).
  const std::vector<SubmitRequest> ttft_pair = {
      make_req(11U, 8U, 6),
      make_req(22U, 16U, 6),
  };
  const std::vector<SubmitRequest> tail_pair = {
      make_req(33U, 257U, 6),
      make_req(44U, 518U, 6),
  };

  for (const bool use_mtp : {false, true}) {
    auto serial = Engine::create(make_opts(1, use_mtp));
    const auto oracle_ttft = run_all(*serial, ttft_pair);
    const auto oracle_tail = run_all(*serial, tail_pair);
    serial->shutdown();

    auto dual = Engine::create(make_opts(2, use_mtp));
    const auto got_ttft = run_all(*dual, ttft_pair);
    const auto after_ttft = dual->stats();
    require(got_ttft == oracle_ttft,
            "dual-slot Packed TTFT output diverged (mtp=" +
                std::to_string(use_mtp) + ")");
    require(after_ttft.packed_batch_calls > 0U,
            "expected packed_batch_calls > 0 on dual-slot Packed TTFT");

    const auto got_tail = run_all(*dual, tail_pair);
    require(got_tail == oracle_tail,
            "dual-slot prefill-tail batching diverged (mtp=" +
                std::to_string(use_mtp) + ")");
    dual->shutdown();
  }
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      require(argc >= 3, "usage: omlx_m5_qwen4_prefill_opt_tests <fixture_dir> <metal_dir>");
      const std::filesystem::path fixture_dir(argv[1]);
      const std::filesystem::path metal_dir(argv[2]);

      MetalHarness harness(metal_dir);
      test_fused_moe_combine_zero_ulp(harness);
      test_fused_w4a8_hc_kernels_zero_ulp(harness);
      test_chunk_prefill_last_row_head_and_verify_parity(fixture_dir, metal_dir);
      test_dual_slot_ttft_and_tail_batching(fixture_dir, metal_dir);

      std::cout << "PASS omlx_m5_qwen4_prefill_opt_tests\n";
      return 0;
    } catch (const std::exception &ex) {
      std::cerr << "FAIL omlx_m5_qwen4_prefill_opt_tests: " << ex.what() << "\n";
      return 1;
    }
  }
}
