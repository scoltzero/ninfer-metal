#include "omlx_m5/engine.h"
#include "omlx_m5/model_config.h"
#include "omlx_m5/quantization.h"
#include "omlx_m5/vision.h"
#include "qwen_vision.h"
#include "serve/tokenizer.h"
#include "vision_mrope.h"
#include "vision_preprocess.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace omlx::m5;
using namespace std::chrono_literals;

namespace {

void require(bool cond, const char *msg) {
  if (!cond) {
    throw std::runtime_error(msg);
  }
}

struct MetalHelper {
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  id<MTLCommandQueue> queue = [device newCommandQueue];

  id<MTLBuffer> alloc(std::size_t bytes) {
    id<MTLBuffer> buf =
        [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    require(buf != nil, "Metal allocation failed");
    std::memset(buf.contents, 0, bytes);
    return buf;
  }

  id<MTLComputePipelineState> pipeline(const std::filesystem::path &lib_path,
                                       NSString *name) {
    NSError *err = nil;
    NSURL *url =
        [NSURL fileURLWithPath:[NSString stringWithUTF8String:lib_path.c_str()]];
    id<MTLLibrary> lib = [device newLibraryWithURL:url error:&err];
    require(lib != nil, "failed to load metallib");
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    require(fn != nil, "missing Metal kernel function");
    id<MTLComputePipelineState> pso =
        [device newComputePipelineStateWithFunction:fn error:&err];
    require(pso != nil, "failed to create compute PSO");
    return pso;
  }

  void dispatch_threads(id<MTLComputePipelineState> pso,
                        NSArray<id<MTLBuffer>> *buffers,
                        const void *param_bytes, std::size_t param_len,
                        const void *extra_bytes, std::size_t extra_len,
                        MTLSize grid, MTLSize tg) {
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:pso];
    NSUInteger idx = 0;
    for (; idx < buffers.count; ++idx) {
      [enc setBuffer:buffers[idx] offset:0 atIndex:idx];
    }
    if (extra_bytes != nullptr && extra_len > 0) {
      [enc setBytes:extra_bytes length:extra_len atIndex:idx++];
    }
    if (param_bytes != nullptr && param_len > 0) {
      [enc setBytes:param_bytes length:param_len atIndex:idx++];
    }
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    require(cmd.status == MTLCommandBufferStatusCompleted,
            "Metal dispatch failed");
  }

  void dispatch_tgs(id<MTLComputePipelineState> pso,
                    NSArray<id<MTLBuffer>> *buffers, const void *param_bytes,
                    std::size_t param_len, const void *extra_bytes,
                    std::size_t extra_len, MTLSize tgs, MTLSize tg) {
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:pso];
    NSUInteger idx = 0;
    for (; idx < buffers.count; ++idx) {
      [enc setBuffer:buffers[idx] offset:0 atIndex:idx];
    }
    if (extra_bytes != nullptr && extra_len > 0) {
      [enc setBytes:extra_bytes length:extra_len atIndex:idx++];
    }
    if (param_bytes != nullptr && param_len > 0) {
      [enc setBytes:param_bytes length:param_len atIndex:idx++];
    }
    [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tg];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    require(cmd.status == MTLCommandBufferStatusCompleted,
            "Metal tg dispatch failed");
  }
};

struct VisionScatterParamsCPU {
  std::uint32_t tokens;
  std::uint32_t dim;
};

struct AttentionPostprocessParamsCPU {
  std::uint32_t query_heads;
  std::uint32_t key_value_heads;
  std::uint32_t head_dim;
  std::uint32_t rotary_dim;
  std::uint32_t tokens;
  std::uint32_t query_token_stride;
  std::uint32_t query_head_stride;
  std::uint32_t key_token_stride;
  std::uint32_t key_head_stride;
  std::uint32_t start_position;
  float epsilon;
  float theta;
  float weight_offset;
};

struct Q4RopeCPU {
  std::uint32_t qh, kh, d, rot, tokens, qrow, qhead, krow, khead, start;
  float eps, theta, off;
};

struct Q4RopeDeltaCPU {
  Q4RopeCPU base;
  std::int32_t rope_delta;
};

struct QsaParamsCPU {
  std::uint32_t rows, start, nh, d, ratio, topk, max_blocks, rotary;
  float eps, theta;
};

struct QsaParamsDeltaCPU {
  QsaParamsCPU base;
  std::int32_t rope_delta;
};

void fill_bf16(std::uint16_t *ptr, std::size_t n, std::uint32_t seed,
               float scale = 0.25F) {
  std::uint32_t s = seed;
  for (std::size_t i = 0; i < n; ++i) {
    s = s * 1664525U + 1013904223U;
    const float v =
        (static_cast<float>((s >> 16) & 0xFFFFU) / 32768.0F - 1.0F) * scale;
    ptr[i] = float_to_bf16(v);
  }
}

void test_compute_mrope_positions() {
  QwenVisionConfig cfg;
  cfg.spatial_merge_size = 2;
  cfg.image_token_id = 248056;
  cfg.mrope_section = {11, 11, 10};

  PreprocessedVisionImage im0;
  im0.grid_t = 1;
  im0.grid_h = 4;  // merged H = 2
  im0.grid_w = 6;  // merged W = 3 => 6 tokens
  im0.sha256.fill(0x11U);

  PreprocessedVisionImage im1;
  im1.grid_t = 1;
  im1.grid_h = 6;  // merged H = 3
  im1.grid_w = 4;  // merged W = 2 => 6 tokens
  im1.sha256.fill(0x22U);

  // Single image: [0..3] text (4) + [4..9] img0 (6) + [10..12] text (3) = 13
  {
    std::vector<std::int32_t> prompt = {1, 2, 3, 248053, 248056, 248056, 248056,
                                        248056, 248056, 248056, 248054, 4, 5};
    VisionRequestInput vis;
    vis.images = {im0};
    vis.spans = {VisionImageSpan{0U, 4U, 6U}};
    const auto res = compute_qwen_mrope_positions(prompt, cfg, vis);
    require(res.total_tokens == 13U && res.total_visual_tokens == 6U,
            "single image counts mismatch");
    require(res.mrope_position_delta == -3,
            "single image mrope_position_delta expected -3");
    const std::size_t T = res.total_tokens;
    // Preceding text
    for (std::size_t i = 0; i < 4U; ++i) {
      require(res.pos_3xt[i] == std::int32_t(i) &&
                  res.pos_3xt[T + i] == std::int32_t(i) &&
                  res.pos_3xt[2 * T + i] == std::int32_t(i) &&
                  res.vision_token_idx[i] == -1,
              "single image pre-text MRoPE mismatch");
    }
    // Image tokens: T=[4..], H=[4,4,4,5,5,5], W=[4,5,6,4,5,6]
    const std::array<int, 6> exp_h = {4, 4, 4, 5, 5, 5};
    const std::array<int, 6> exp_w = {4, 5, 6, 4, 5, 6};
    for (std::size_t k = 0; k < 6U; ++k) {
      const std::size_t p = 4U + k;
      require(res.pos_3xt[p] == 4 && res.pos_3xt[T + p] == exp_h[k] &&
                  res.pos_3xt[2 * T + p] == exp_w[k] &&
                  res.vision_token_idx[p] == std::int32_t(k),
              "single image visual MRoPE mismatch");
    }
    // Trailing text starts at st_idx = 4 + max(1, 2, 3) = 7
    for (std::size_t k = 0; k < 3U; ++k) {
      const std::size_t p = 10U + k;
      const int e = 7 + int(k);
      require(res.pos_3xt[p] == e && res.pos_3xt[T + p] == e &&
                  res.pos_3xt[2 * T + p] == e && res.vision_token_idx[p] == -1,
              "single image post-text MRoPE mismatch");
    }
  }

  // Two images: text(2) + img0(6) + text(2) + img1(6) + text(2) = 18
  // img0 max dim=3 -> next text at 2+3=5 -> text(2) reaches 7 ->
  // img1 max dim=3 -> trailing text at 7+3=10..11 -> st_idx=12 -> delta=-6.
  {
    std::vector<std::int32_t> prompt = {10, 248053, 248056, 248056, 248056,
                                        248056, 248056, 248056, 248054, 248053,
                                        248056, 248056, 248056, 248056, 248056,
                                        248056, 248054, 11};
    VisionRequestInput vis;
    vis.images = {im0, im1};
    vis.spans = {VisionImageSpan{0U, 2U, 6U}, VisionImageSpan{1U, 10U, 6U}};
    const auto res = compute_qwen_mrope_positions(prompt, cfg, vis);
    require(res.total_tokens == 18U && res.total_visual_tokens == 12U,
            "multi image counts mismatch");
    require(res.mrope_position_delta == -6,
            "multi image mrope_position_delta expected -6");
    const std::size_t T = res.total_tokens;
    require(res.vision_token_idx[9] == -1 && res.pos_3xt[9] == 6 &&
                res.pos_3xt[T + 9] == 6 && res.pos_3xt[2 * T + 9] == 6,
            "multi image middle separator MRoPE mismatch");
    require(res.vision_token_idx[10] == 6 && res.vision_token_idx[15] == 11 &&
                res.pos_3xt[10] == 7 && res.pos_3xt[T + 15] == 9 &&
                res.pos_3xt[2 * T + 15] == 8,
            "multi image second span MRoPE mismatch");
    require(res.pos_3xt[17] == 11 && res.pos_3xt[T + 17] == 11 &&
                res.pos_3xt[2 * T + 17] == 11,
            "multi image trailing text MRoPE mismatch");
  }
}

void test_prefix_cache_tokens() {
  std::vector<std::int32_t> prompt = {10, 248053, 248056, 248056, 248056,
                                      248056, 248054, 42};
  const auto plain = build_prefix_cache_tokens(prompt, nullptr);
  require(plain.size() == prompt.size() && plain[2] == 248056U,
          "pure text prefix key altered");

  PreprocessedVisionImage im_a;
  im_a.grid_t = 1;
  im_a.grid_h = 4;
  im_a.grid_w = 4;
  im_a.sha256.fill(0xAAU);

  PreprocessedVisionImage im_b = im_a;
  im_b.sha256[31] = 0xABU;

  VisionRequestInput va{.images = {im_a}, .spans = {VisionImageSpan{0U, 2U, 4U}}};
  VisionRequestInput vb{.images = {im_b}, .spans = {VisionImageSpan{0U, 2U, 4U}}};
  const auto ka1 = build_prefix_cache_tokens(prompt, &va);
  const auto ka2 = build_prefix_cache_tokens(prompt, &va);
  const auto kb = build_prefix_cache_tokens(prompt, &vb);
  require(ka1 == ka2, "identical image must produce identical prefix key");
  require(ka1[0] == 10U && ka1[1] == 248053U && ka1[6] == 248054U &&
              ka1[7] == 42U,
          "non-image prefix keys must match prompt tokens");
  for (std::size_t k = 2U; k < 6U; ++k) {
    require((ka1[k] & 0x80000000U) != 0U && (kb[k] & 0x80000000U) != 0U &&
                ka1[k] != kb[k],
            "distinct image hashes collided in prefix cache tokens");
  }
}

std::uint32_t mrope_axis_cpu(std::uint32_t pair,
                             const std::array<std::uint32_t, 4> &cfg) {
  if ((pair % 3U) == 1U && pair < cfg[2] * 3U)
    return 1U;
  if ((pair % 3U) == 2U && pair < cfg[3] * 3U)
    return 2U;
  return 0U;
}

void test_metal_kernels(const std::filesystem::path &lib_dir) {
  MetalHelper m;

  // 1. omlx_m5_embed_vision_scatter_bf16
  {
    auto pso = m.pipeline(lib_dir / "omlx_m5_qwen_vision.metallib",
                          @"omlx_m5_embed_vision_scatter_bf16");
    constexpr std::uint32_t T = 6, D = 64, V = 3;
    id<MTLBuffer> hid = m.alloc(T * D * 2);
    id<MTLBuffer> vis = m.alloc(V * D * 2);
    id<MTLBuffer> idx = m.alloc(T * 4);
    fill_bf16(static_cast<std::uint16_t *>(hid.contents), T * D, 11U, 0.5F);
    fill_bf16(static_cast<std::uint16_t *>(vis.contents), V * D, 99U, 0.5F);
    std::vector<std::uint16_t> orig(T * D);
    std::memcpy(orig.data(), hid.contents, T * D * 2);
    auto *idx_p = static_cast<std::int32_t *>(idx.contents);
    idx_p[0] = -1;
    idx_p[1] = 2;
    idx_p[2] = 0;
    idx_p[3] = 1;
    idx_p[4] = -1;
    idx_p[5] = -1;
    VisionScatterParamsCPU sp{T, D};
    m.dispatch_threads(pso, @[ hid, vis, idx ], &sp, sizeof(sp), nullptr, 0,
                       MTLSizeMake(D, T, 1), MTLSizeMake(D, 1, 1));
    const auto *got = static_cast<const std::uint16_t *>(hid.contents);
    const auto *v_p = static_cast<const std::uint16_t *>(vis.contents);
    for (std::uint32_t t = 0; t < T; ++t) {
      for (std::uint32_t d = 0; d < D; ++d) {
        const std::uint16_t exp =
            (idx_p[t] >= 0) ? v_p[idx_p[t] * D + d] : orig[t * D + d];
        require(got[t * D + d] == exp,
                "omlx_m5_embed_vision_scatter_bf16 mismatch");
      }
    }
  }

  // 2. omlx_m5_attention_qk_norm_rope_mrope (Qwen3.8-27B path)
  {
    auto pso = m.pipeline(lib_dir / "omlx_m5_attention_postprocess.metallib",
                          @"omlx_m5_attention_qk_norm_rope_mrope");
    constexpr std::uint32_t QH = 2, KH = 1, HD = 64, ROT = 32, T = 4;
    constexpr std::uint32_t STRIDE = 6, START = 1;
    const std::array<std::uint32_t, 4> cfg{STRIDE, 6U, 5U, 5U};
    id<MTLBuffer> q = m.alloc(T * QH * HD * 2);
    id<MTLBuffer> k = m.alloc(T * KH * HD * 2);
    id<MTLBuffer> qn = m.alloc(HD * 2);
    id<MTLBuffer> kn = m.alloc(HD * 2);
    id<MTLBuffer> mp = m.alloc(3 * STRIDE * 4);
    fill_bf16(static_cast<std::uint16_t *>(q.contents), T * QH * HD, 21U);
    fill_bf16(static_cast<std::uint16_t *>(k.contents), T * KH * HD, 22U);
    fill_bf16(static_cast<std::uint16_t *>(qn.contents), HD, 23U, 0.1F);
    fill_bf16(static_cast<std::uint16_t *>(kn.contents), HD, 24U, 0.1F);
    auto *mp_p = static_cast<std::int32_t *>(mp.contents);
    for (std::uint32_t a = 0; a < 3; ++a)
      for (std::uint32_t i = 0; i < STRIDE; ++i)
        mp_p[a * STRIDE + i] = int(i + a * 3 + 1);

    std::vector<float> q_ref(T * QH * HD), k_ref(T * KH * HD);
    for (std::size_t i = 0; i < q_ref.size(); ++i)
      q_ref[i] = bf16_to_float(static_cast<const std::uint16_t *>(q.contents)[i]);
    for (std::size_t i = 0; i < k_ref.size(); ++i)
      k_ref[i] = bf16_to_float(static_cast<const std::uint16_t *>(k.contents)[i]);

    AttentionPostprocessParamsCPU ap{
        QH, KH, HD, ROT, T, QH * HD, HD, KH * HD, HD, START, 1e-6F, 10000000.0F,
        1.0F};
    m.dispatch_tgs(pso, @[ q, k, qn, kn, mp ], &ap, sizeof(ap), cfg.data(),
                   sizeof(cfg), MTLSizeMake(1, T * (QH + KH), 1),
                   MTLSizeMake(32, 1, 1));

    const auto *qn_p = static_cast<const std::uint16_t *>(qn.contents);
    const auto *kn_p = static_cast<const std::uint16_t *>(kn.contents);
    double max_diff = 0.0;
    for (std::uint32_t tok = 0; tok < T; ++tok) {
      for (std::uint32_t lh = 0; lh < QH + KH; ++lh) {
        const bool is_q = lh < QH;
        const std::uint32_t h = is_q ? lh : (lh - QH);
        const auto *norm_p = is_q ? qn_p : kn_p;
        float *ref_row =
            is_q ? (q_ref.data() + (tok * QH + h) * HD)
                 : (k_ref.data() + (tok * KH + h) * HD);
        const std::uint16_t *gpu_row =
            static_cast<const std::uint16_t *>(is_q ? q.contents : k.contents) +
            (is_q ? (tok * QH + h) * HD : (tok * KH + h) * HD);
        double sq = 0.0;
        for (std::uint32_t c = 0; c < HD; ++c) sq += ref_row[c] * ref_row[c];
        const double inv = 1.0 / std::sqrt(sq / HD + ap.epsilon);
        const std::uint32_t gtok = std::min(START + tok, STRIDE - 1U);
        std::vector<double> expected(HD);
        for (std::uint32_t p = 0; p < ROT / 2U; ++p) {
          const double a =
              ref_row[p] * inv * (bf16_to_float(norm_p[p]) + ap.weight_offset);
          const double b = ref_row[p + ROT / 2U] * inv *
                           (bf16_to_float(norm_p[p + ROT / 2U]) +
                            ap.weight_offset);
          const std::uint32_t ax = mrope_axis_cpu(p, cfg);
          const double pos = mp_p[ax * STRIDE + gtok];
          const double ang = pos / std::pow(ap.theta, double(2U * p) / ROT);
          const double cs = std::cos(ang), sn = std::sin(ang);
          expected[p] = a * cs - b * sn;
          expected[p + ROT / 2U] = a * sn + b * cs;
        }
        for (std::uint32_t c = ROT; c < HD; ++c) {
          expected[c] = ref_row[c] * inv *
                        (bf16_to_float(norm_p[c]) + ap.weight_offset);
        }
        for (std::uint32_t c = 0; c < HD; ++c) {
          max_diff = std::max(
              max_diff, std::fabs(double(bf16_to_float(gpu_row[c])) - expected[c]));
        }
      }
    }
    require(max_diff < 2e-2,
            "omlx_m5_attention_qk_norm_rope_mrope exceeded tolerance");
  }

  // 3. qwen4_qk_rope_mrope & qwen4_qk_rope_delta (Qwen4 / Flash-Next path)
  {
    const auto qwen_lib = lib_dir / "omlx_m5_qwen_forward.metallib";
    auto pso_mrope = m.pipeline(qwen_lib, @"qwen4_qk_rope_mrope");
    auto pso_delta = m.pipeline(qwen_lib, @"qwen4_qk_rope_delta");
    auto pso_plain = m.pipeline(qwen_lib, @"qwen4_qk_rope");
    constexpr std::uint32_t QH = 2, KH = 1, D = 64, ROT = 64, T = 4;
    const std::array<std::uint32_t, 4> cfg{T, 11U, 11U, 10U};

    id<MTLBuffer> q = m.alloc(T * QH * D * 2), k = m.alloc(T * KH * D * 2);
    id<MTLBuffer> qw = m.alloc(D * 2), kw = m.alloc(D * 2);
    id<MTLBuffer> mp = m.alloc(3 * T * 4);
    fill_bf16(static_cast<std::uint16_t *>(q.contents), T * QH * D, 31U);
    fill_bf16(static_cast<std::uint16_t *>(k.contents), T * KH * D, 32U);
    fill_bf16(static_cast<std::uint16_t *>(qw.contents), D, 33U, 0.1F);
    fill_bf16(static_cast<std::uint16_t *>(kw.contents), D, 34U, 0.1F);
    auto *mp_p = static_cast<std::int32_t *>(mp.contents);
    for (std::uint32_t a = 0; a < 3; ++a)
      for (std::uint32_t i = 0; i < T; ++i)
        mp_p[a * T + i] = int(i * 2 + a);

    // Compare uniform MRoPE positions vs qwen4_qk_rope at matching coords:
    // Also check mixed T/H/W coords vs CPU FP64 ref.
    std::vector<float> q_in(T * QH * D), k_in(T * KH * D);
    for (std::size_t i = 0; i < q_in.size(); ++i)
      q_in[i] = bf16_to_float(static_cast<const std::uint16_t *>(q.contents)[i]);
    for (std::size_t i = 0; i < k_in.size(); ++i)
      k_in[i] = bf16_to_float(static_cast<const std::uint16_t *>(k.contents)[i]);

    Q4RopeCPU qp{QH, KH, D, ROT, T, QH * D, D, KH * D, D, 0U,
                 1e-6F, 10000000.0F, 1.0F};
    m.dispatch_tgs(pso_mrope, @[ q, k, qw, kw, mp ], &qp, sizeof(qp),
                   cfg.data(), sizeof(cfg), MTLSizeMake(1, T * (QH + KH), 1),
                   MTLSizeMake(64, 1, 1));
    double max_diff = 0.0;
    const auto *qw_p = static_cast<const std::uint16_t *>(qw.contents);
    const auto *kw_p = static_cast<const std::uint16_t *>(kw.contents);
    for (std::uint32_t tok = 0; tok < T; ++tok) {
      for (std::uint32_t lh = 0; lh < QH + KH; ++lh) {
        const bool is_q = lh < QH;
        const std::uint32_t h = is_q ? lh : (lh - QH);
        const auto *w_p = is_q ? qw_p : kw_p;
        const float *in_row = is_q ? (q_in.data() + (tok * QH + h) * D)
                                   : (k_in.data() + (tok * KH + h) * D);
        const auto *gpu_row =
            static_cast<const std::uint16_t *>(is_q ? q.contents : k.contents) +
            (is_q ? (tok * QH + h) * D : (tok * KH + h) * D);
        double sq = 0.0;
        for (std::uint32_t c = 0; c < D; ++c) sq += in_row[c] * in_row[c];
        const double inv = 1.0 / std::sqrt(sq / D + qp.eps);
        for (std::uint32_t p = 0; p < ROT / 2U; ++p) {
          const double a =
              in_row[p] * inv * (bf16_to_float(w_p[p]) + qp.off);
          const double b =
              in_row[p + ROT / 2U] * inv *
              (bf16_to_float(w_p[p + ROT / 2U]) + qp.off);
          const std::uint32_t ax = mrope_axis_cpu(p, cfg);
          const double pos = mp_p[ax * T + tok];
          const double ang = pos / std::pow(qp.theta, double(2U * p) / ROT);
          const double cs = std::cos(ang), sn = std::sin(ang);
          max_diff = std::max(
              max_diff, std::fabs(double(bf16_to_float(gpu_row[p])) -
                                  (a * cs - b * sn)));
          max_diff = std::max(
              max_diff, std::fabs(double(bf16_to_float(gpu_row[p + ROT / 2U])) -
                                  (a * sn + b * cs)));
        }
      }
    }
    require(max_diff < 2e-2, "qwen4_qk_rope_mrope exceeded tolerance");

    // Verify qwen4_qk_rope_delta(start=20, delta=-12) bit-exact matches
    // qwen4_qk_rope(start=8).
    id<MTLBuffer> q1 = m.alloc(T * QH * D * 2), k1 = m.alloc(T * KH * D * 2);
    id<MTLBuffer> q2 = m.alloc(T * QH * D * 2), k2 = m.alloc(T * KH * D * 2);
    fill_bf16(static_cast<std::uint16_t *>(q1.contents), T * QH * D, 41U);
    fill_bf16(static_cast<std::uint16_t *>(k1.contents), T * KH * D, 42U);
    std::memcpy(q2.contents, q1.contents, q1.length);
    std::memcpy(k2.contents, k1.contents, k1.length);
    Q4RopeCPU qp_ref = qp;
    qp_ref.start = 8U;
    Q4RopeDeltaCPU qp_d{qp, -12};
    qp_d.base.start = 20U;
    m.dispatch_tgs(pso_plain, @[ q1, k1, qw, kw ], &qp_ref, sizeof(qp_ref),
                   nullptr, 0, MTLSizeMake(1, T * (QH + KH), 1),
                   MTLSizeMake(64, 1, 1));
    m.dispatch_tgs(pso_delta, @[ q2, k2, qw, kw ], &qp_d, sizeof(qp_d), nullptr,
                   0, MTLSizeMake(1, T * (QH + KH), 1), MTLSizeMake(64, 1, 1));
    require(std::memcmp(q1.contents, q2.contents, q1.length) == 0 &&
                std::memcmp(k1.contents, k2.contents, k1.length) == 0,
            "qwen4_qk_rope_delta must be bit-identical to shifted start");
  }

  // 4. qwen4_index_prep_mrope & qwen4_index_prep_delta
  {
    const auto qwen_lib = lib_dir / "omlx_m5_qwen_forward.metallib";
    auto pso_im = m.pipeline(qwen_lib, @"qwen4_index_prep_mrope");
    auto pso_id = m.pipeline(qwen_lib, @"qwen4_index_prep_delta");
    auto pso_ip = m.pipeline(qwen_lib, @"qwen4_index_prep");
    constexpr std::uint32_t ROWS = 4, START = 4, NH = 2, D = 64, RATIO = 2,
                            TOPK = 0, MAXBLK = 16, ROT = 64;
    const std::array<std::uint32_t, 4> cfg{START + ROWS, 11U, 11U, 10U};

    id<MTLBuffer> qk = m.alloc(ROWS * (NH + 1) * D * 2);
    id<MTLBuffer> qw = m.alloc(D * 2), kw = m.alloc(D * 2);
    id<MTLBuffer> raw1 = m.alloc(64 * D * 2), pooled1 = m.alloc(MAXBLK * D * 2),
                  qry1 = m.alloc(ROWS * NH * D * 2);
    id<MTLBuffer> raw2 = m.alloc(64 * D * 2), pooled2 = m.alloc(MAXBLK * D * 2),
                  qry2 = m.alloc(ROWS * NH * D * 2);
    id<MTLBuffer> mp = m.alloc(3 * (START + ROWS) * 4);
    fill_bf16(static_cast<std::uint16_t *>(qk.contents), ROWS * (NH + 1) * D, 51U);
    fill_bf16(static_cast<std::uint16_t *>(qw.contents), D, 52U, 0.1F);
    fill_bf16(static_cast<std::uint16_t *>(kw.contents), D, 53U, 0.1F);
    auto *mp_p = static_cast<std::int32_t *>(mp.contents);
    // Use 1D uniform coords offset by +5 vs qwen4_index_prep_delta with
    // rope_delta = +5 so raw/pooled indices match while RoPE coords match!
    for (std::uint32_t a = 0; a < 3; ++a)
      for (std::uint32_t i = 0; i < START + ROWS; ++i)
        mp_p[a * (START + ROWS) + i] = int(i + 5U);

    QsaParamsCPU sp{ROWS, START, NH, D, RATIO, TOPK, MAXBLK, ROT, 1e-6F,
                    10000000.0F};
    QsaParamsDeltaCPU spd{sp, 5};
    // Compare delta vs MRoPE when MRoPE is uniform pos = i + 5:
    m.dispatch_tgs(pso_im, @[ qk, qw, kw, raw1, pooled1, qry1, mp ], &sp,
                   sizeof(sp), cfg.data(), sizeof(cfg),
                   MTLSizeMake(1, ROWS * (NH + 1), 1), MTLSizeMake(32, 1, 1));
    m.dispatch_tgs(pso_id, @[ qk, qw, kw, raw2, pooled2, qry2 ], &spd,
                   sizeof(spd), nullptr, 0, MTLSizeMake(1, ROWS * (NH + 1), 1),
                   MTLSizeMake(32, 1, 1));
    // Verify bytes differ only up to cos/sin trig precision (actually exact!)
    const auto *p1 = static_cast<const std::uint16_t *>(pooled1.contents);
    const auto *p2 = static_cast<const std::uint16_t *>(pooled2.contents);
    const auto *q1p = static_cast<const std::uint16_t *>(qry1.contents);
    const auto *q2p = static_cast<const std::uint16_t *>(qry2.contents);
    double max_d = 0.0;
    for (std::size_t i = 0; i < MAXBLK * D; ++i)
      max_d = std::max(max_d, std::fabs(double(bf16_to_float(p1[i])) -
                                        double(bf16_to_float(p2[i]))));
    for (std::size_t i = 0; i < ROWS * NH * D; ++i)
      max_d = std::max(max_d, std::fabs(double(bf16_to_float(q1p[i])) -
                                        double(bf16_to_float(q2p[i]))));
    require(max_d < 1e-4, "qwen4_index_prep_mrope vs delta mismatch");
    (void)pso_ip;
  }
}

std::string slurp_file(const std::filesystem::path &path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in.is_open()) {
    throw std::runtime_error("failed to open file: " + path.string());
  }
  const auto sz = in.tellg();
  in.seekg(0, std::ios::beg);
  std::string out(static_cast<std::size_t>(sz), '\0');
  if (sz > 0) {
    in.read(out.data(), sz);
  }
  return out;
}

std::vector<int> run_turn(Engine &engine, const SubmitRequest &req) {
  const auto id = engine.submit(req);
  const auto deadline = std::chrono::steady_clock::now() + 180s;
  std::vector<int> generated;
  std::optional<std::uint32_t> restored;
  while (std::chrono::steady_clock::now() < deadline) {
    for (const auto &ev : engine.poll_events(25ms)) {
      if (ev.request_id != id)
        continue;
      if (ev.kind == EventKind::tokens) {
        generated.insert(generated.end(), ev.tokens.begin(), ev.tokens.end());
      } else if (ev.kind == EventKind::finished) {
        if (ev.request_stats.has_value()) {
          restored = ev.request_stats->prefix_restored_tokens;
        }
        std::cout << "  finished gen_tokens=" << generated.size()
                  << " prefix_restored=" << restored.value_or(0U)
                  << " prefill_tps="
                  << (ev.request_stats ? ev.request_stats->prefill_tps : 0.0)
                  << "\n";
        return generated;
      } else if (ev.kind == EventKind::failed || ev.kind == EventKind::aborted) {
        throw std::runtime_error("smoke generation failed: " + ev.error);
      }
    }
  }
  throw std::runtime_error("smoke generation timed out");
}

int run_vision_smoke(const std::filesystem::path &model_dir,
                     const std::filesystem::path &lib_dir,
                     const std::filesystem::path &image_path) {
  auto cfg = load_qwen_model_config(model_dir / "config.json");
  apply_qwen_preprocessor_config(cfg, model_dir);
  const std::string tok_json = slurp_file(model_dir / "tokenizer.json");
  std::string tok_cfg;
  if (std::filesystem::is_regular_file(model_dir / "tokenizer_config.json")) {
    tok_cfg = slurp_file(model_dir / "tokenizer_config.json");
  }
  omlx::m5::serve::Tokenizer tokenizer(
      {.tokenizer_json = tok_json, .tokenizer_config_json = tok_cfg});

  const std::string raw_img = slurp_file(image_path);
  const auto pre = preprocess_vision_image(
      std::span<const std::byte>(
          reinterpret_cast<const std::byte *>(raw_img.data()), raw_img.size()),
      cfg.vision_config);
  const std::size_t vis_tokens =
      pre.num_visual_tokens(cfg.vision_config.spatial_merge_size);

  const int im_start = tokenizer.lookup_token_id("<|im_start|>").value();
  const int im_end = tokenizer.lookup_token_id("<|im_end|>").value();
  const int vis_start = cfg.vision_config.vision_start_token_id >= 0
                            ? cfg.vision_config.vision_start_token_id
                            : tokenizer.lookup_token_id("<|vision_start|>").value();
  const int vis_end = cfg.vision_config.vision_end_token_id >= 0
                          ? cfg.vision_config.vision_end_token_id
                          : tokenizer.lookup_token_id("<|vision_end|>").value();
  const int img_tok = cfg.vision_config.image_token_id >= 0
                          ? cfg.vision_config.image_token_id
                          : tokenizer.lookup_token_id("<|image_pad|>").value();

  LoadOptions lo;
  lo.model_dir = model_dir.string();
  lo.kv_dtype = "bf16";
  lo.max_context = 4096;
  lo.max_concurrency = 1;
  lo.prefix_cache_nvme_spill = false;
  lo.prefix_cache_persist_on_shutdown = false;
  lo.path_overrides["rolling_prefix_cache"] = "on";
  lo.path_overrides["prefix_cache_bytes"] = "2147483648";
  lo.path_overrides["qwen_ar_metallib"] =
      (lib_dir / "omlx_m5_qwen_ar.metallib").string();
  lo.path_overrides["artifact"] = (model_dir / "model.miv").string();

  std::cout << "Loading " << model_dir.filename().string()
            << " grid=[" << pre.grid_t << "," << pre.grid_h << ","
            << pre.grid_w << "] vis_tokens=" << vis_tokens << "\n";
  auto engine = Engine::create(lo);
  const auto st = engine->stats();
  require(st.has_vision, "loaded model did not enable vision");

  auto append_text = [&](std::vector<std::int32_t> &dst, std::string_view s) {
    const auto ids = tokenizer.encode(s);
    dst.insert(dst.end(), ids.begin(), ids.end());
  };

  auto vis_in = std::make_shared<VisionRequestInput>();
  vis_in->images.push_back(pre);

  std::vector<std::int32_t> p1;
  p1.push_back(im_start);
  append_text(p1, "user\n");
  p1.push_back(vis_start);
  const std::size_t span_off = p1.size();
  p1.insert(p1.end(), vis_tokens, img_tok);
  p1.push_back(vis_end);
  append_text(p1, "Describe all shapes and colors in this image in one short sentence.");
  p1.push_back(im_end);
  append_text(p1, "\n");
  p1.push_back(im_start);
  // Pre-close empty think block so all models answer concisely without spending budget in <think>.
  append_text(p1, "assistant\n<think>\n\n</think>\n\n");
  vis_in->spans.push_back(VisionImageSpan{0U, span_off, vis_tokens});

  std::vector<std::vector<std::int32_t>> stops = {{im_end}};
  if (const auto eot = tokenizer.lookup_token_id("<|endoftext|>")) {
    stops.push_back({*eot});
  }

  SubmitRequest r1;
  r1.prompt_tokens = p1;
  r1.max_new_tokens = 64;
  r1.sampling.temperature = 0.0F;
  r1.stop_token_seqs = stops;
  r1.vision_input = vis_in;

  std::cout << "Turn 1 (prompt_tokens=" << p1.size() << "):\n";
  const auto g1 = run_turn(*engine, r1);
  const std::string t1 = tokenizer.decode(g1, {.skip_special_tokens = true});
  std::cout << "Turn 1 answer: " << t1 << "\n";
  require(!t1.empty(), "Turn 1 answer is empty");

  // Turn 2: append Turn 1 answer + follow-up question to test Prefix Cache hit after image span.
  std::vector<std::int32_t> p2 = p1;
  p2.insert(p2.end(), g1.begin(), g1.end());
  if (p2.back() != im_end) p2.push_back(im_end);
  append_text(p2, "\n");
  p2.push_back(im_start);
  append_text(p2, "user\nList only the colors visible in the image.");
  p2.push_back(im_end);
  append_text(p2, "\n");
  p2.push_back(im_start);
  append_text(p2, "assistant\n<think>\n\n</think>\n\n");

  SubmitRequest r2;
  r2.prompt_tokens = p2;
  r2.max_new_tokens = 48;
  r2.sampling.temperature = 0.0F;
  r2.stop_token_seqs = stops;
  r2.vision_input = vis_in;

  std::cout << "Turn 2 (prompt_tokens=" << p2.size() << "):\n";
  const auto id2 = engine->submit(r2);
  std::vector<int> g2;
  std::uint32_t restored2 = 0;
  const auto deadline2 = std::chrono::steady_clock::now() + 180s;
  while (std::chrono::steady_clock::now() < deadline2) {
    bool done = false;
    for (const auto &ev : engine->poll_events(25ms)) {
      if (ev.request_id != id2) continue;
      if (ev.kind == EventKind::tokens) {
        g2.insert(g2.end(), ev.tokens.begin(), ev.tokens.end());
      } else if (ev.kind == EventKind::finished) {
        restored2 = ev.request_stats ? ev.request_stats->prefix_restored_tokens : 0U;
        std::cout << "  finished gen_tokens=" << g2.size()
                  << " prefix_restored=" << restored2
                  << " prefill_tps="
                  << (ev.request_stats ? ev.request_stats->prefill_tps : 0.0)
                  << "\n";
        done = true;
        break;
      } else if (ev.kind == EventKind::failed || ev.kind == EventKind::aborted) {
        throw std::runtime_error("Turn 2 failed: " + ev.error);
      }
    }
    if (done) break;
  }
  const std::string t2 = tokenizer.decode(g2, {.skip_special_tokens = true});
  std::cout << "Turn 2 answer: " << t2 << "\n";
  require(restored2 >= span_off + vis_tokens,
          "Turn 2 failed to hit prefix cache past vision span");
  require(!t2.empty(), "Turn 2 answer is empty");
  engine->shutdown();
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc >= 5 && std::string_view(argv[1]) == "--vision-smoke") {
    return run_vision_smoke(argv[2], argv[3], argv[4]);
  }
  if (argc < 2) {
    throw std::runtime_error("usage: omlx_m5_vision_mrope_tests <metallib_dir>");
  }
  test_compute_mrope_positions();
  test_prefix_cache_tokens();
  test_metal_kernels(argv[1]);
  std::cout << "omlx_m5_vision_mrope_tests: PASS\n";
  return 0;
}
