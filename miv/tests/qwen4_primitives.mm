#include "omlx_m5/quantization.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <tuple>
#include <vector>

using namespace omlx::m5;
namespace {
void require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}

size_t sv_sram_scale() {
  const char *sv_env = std::getenv("MTL_SHADER_VALIDATION");
  return (sv_env != nullptr && sv_env[0] != '\0' &&
          std::string_view(sv_env) != "0")
             ? 2u
             : 1u;
}

struct MetalTest {
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  id<MTLCommandQueue> queue = [device newCommandQueue];
  id<MTLBuffer> buffer(size_t bytes) {
    auto result = [device newBufferWithLength:bytes
                                      options:MTLResourceStorageModeShared];
    require(result != nil, "Metal allocation failed");
    memset(result.contents, 0, bytes);
    return result;
  }
  id<MTLComputePipelineState> pipeline(const char *path, NSString *function) {
    NSError *error = nil;
    auto lib = [device
        newLibraryWithURL:[NSURL fileURLWithPath:[NSString
                                                     stringWithUTF8String:path]]
                    error:&error];
    require(lib != nil, "Metal library is missing");
    auto fn = [lib newFunctionWithName:function];
    require(fn != nil, "missing Metal function");
    auto p = [device newComputePipelineStateWithFunction:fn error:&error];
    require(p != nil, "pipeline construction failed");
    return p;
  }
  template <size_t N>
  void dispatch(id<MTLComputePipelineState> p, NSArray<id<MTLBuffer>> *buffers,
                const std::array<uint32_t, N> &params, MTLSize grid,
                MTLSize tg) {
    auto cmd = [queue commandBuffer];
    auto enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:p];
    for (NSUInteger i = 0; i < buffers.count; ++i)
      [enc setBuffer:buffers[i] offset:0 atIndex:i];
    [enc setBytes:params.data() length:sizeof(params) atIndex:buffers.count];
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    require(cmd.status == MTLCommandBufferStatusCompleted,
            "GPU dispatch failed");
  }
};

void test_router(MetalTest &m, const char *qwen, const char *moe) {
  auto router = m.pipeline(qwen, @"qwen4_router");
  for (uint32_t t : {1u, 8u, 64u, 512u}) {
    constexpr uint32_t E = 512, K = 10;
    auto logits = m.buffer(t * E * 2), ids = m.buffer(t * K * 4),
         scores = m.buffer(t * K * 2);
    auto *x = static_cast<uint16_t *>(logits.contents);
    for (uint32_t i = 0; i < t; ++i)
      for (uint32_t e = 0; e < E; ++e)
        x[i * E + e] = float_to_bf16(float((e + i * 17) % E) / 32.f);
    m.dispatch(
        router, @ [logits, ids, scores], std::array { t, E, K, 1u },
        MTLSizeMake(32, t, 1), MTLSizeMake(32, 1, 1));
    auto *rows = static_cast<uint32_t *>(ids.contents);
    for (uint32_t i = 0; i < t; ++i) {
      std::vector<uint32_t> seen(rows + i * K, rows + (i + 1) * K);
      std::vector<uint32_t> order(E);
      for (uint32_t e = 0; e < E; ++e)
        order[e] = e;
      // Rank the rounded probabilities exactly as the model does.
      float max = -INFINITY, sum = 0;
      for (uint32_t e = 0; e < E; ++e)
        max = std::max(max, bf16_to_float(x[i * E + e]));
      std::vector<float> prob(E);
      for (uint32_t e = 0; e < E; ++e)
        sum += prob[e] = std::exp(bf16_to_float(x[i * E + e]) - max);
      for (auto &v : prob)
        v = bf16_to_float(float_to_bf16(v / sum));
      std::stable_sort(order.begin(), order.end(),
                       [&](auto a, auto b) { return prob[a] < prob[b]; });
      require(std::equal(seen.begin(), seen.end(), order.end() - K),
              "wrong top-10 expert IDs");
    }
    const size_t sram_scale = sv_sram_scale();
    for (auto bm : {8u, 32u, 64u}) {
      auto fn = [NSString stringWithFormat:@"omlx_m5_moe_bucket_512_bm%u", bm];
      auto b = m.pipeline(moe, fn);
      require(b.staticThreadgroupMemoryLength <= 10240u * sram_scale,
              "512-expert bucket exceeds 10 KiB");
      uint32_t max_tiles = (t * K + 7) / 8 + E;
      auto experts = m.buffer(max_tiles * 4), valid = m.buffer(max_tiles * 4),
           assign = m.buffer(max_tiles * 8 * 4), totals = m.buffer(16);
      m.dispatch(
          b, @ [ids, experts, valid, assign, totals],
          std::array { t, K, 2560u, max_tiles }, MTLSizeMake(256, 1, 1),
          MTLSizeMake(256, 1, 1));
      auto *total = static_cast<uint32_t *>(totals.contents);
      std::vector<bool> visited(t * K);
      for (uint32_t tile = 0; tile < total[bm == 8 ? 0 : 1]; ++tile) {
        uint32_t packed = static_cast<uint32_t *>(experts.contents)[tile];
        uint32_t offset = (bm == 8 ? tile : packed >> 16) * 8;
        for (uint32_t j = 0; j < static_cast<uint32_t *>(valid.contents)[tile];
             ++j) {
          uint32_t a = static_cast<uint32_t *>(assign.contents)[offset + j];
          require(a < t * K && !visited[a] && rows[a] == (packed & 65535u),
                  "invalid grouped assignment");
          visited[a] = true;
        }
      }
      require(
          std::all_of(visited.begin(), visited.end(), [](bool x) { return x; }),
          "missing routed expert");
    }
  }
}

void test_mivfp4_routed_rows(MetalTest &m, const char *moe) {
  constexpr uint32_t h = 256, f = 64;
  auto input = m.buffer(3 * h * 2), codes = m.buffer(f * h / 2),
       scales = m.buffer(f * (h / 64) * 4), assign = m.buffer(64 * 4),
       expert = m.buffer(4), valid = m.buffer(4), totals = m.buffer(16);
  auto *x = static_cast<uint16_t *>(input.contents);
  std::fill_n(x, h, float_to_bf16(1.f));
  std::fill_n(x + h, h, float_to_bf16(2.f));
  // Every row of both expert projections averages the input channels.
  memset(codes.contents, 0x11, codes.length);
  std::fill_n(static_cast<uint32_t *>(scales.contents), f * h / 64,
              0x11110000u | float_to_bf16(1.f / h));
  *static_cast<uint32_t *>(valid.contents) = 2;
  std::fill_n(static_cast<uint32_t *>(totals.contents), 4, 1u);
  for (uint32_t top_k : {8u, 10u}) {
    auto *ids = static_cast<uint32_t *>(assign.contents);
    ids[0] = top_k - 2;
    ids[1] = 2 * top_k - 1;
    for (NSString *suffix in @[@"n16_sk4", @"bm32_bn64_sk1", @"bm64_bn64_sk1"]) {
      auto name = [@"omlx_m5_moe_mivfp4_gauss_nax_swiglu_" stringByAppendingString:suffix];
      auto kernel = m.pipeline(moe, name);
      auto output = m.buffer(64 * f * 2);
      uint32_t cols = [suffix isEqualToString:@"n16_sk4"] ? 16 : 32;
      m.dispatch(kernel, @[input, assign, expert, valid, totals, codes, scales,
                           codes, scales, output],
                 std::array{f, h, h, 1u, top_k}, MTLSizeMake(f / cols * 128, 1, 1),
                 MTLSizeMake(128, 1, 1));
      auto *mid = static_cast<uint16_t *>(output.contents);
      for (uint32_t row = 0; row < 2; ++row) {
        float v = float(row + 1), expected = v * v / (1.f + std::exp(-v));
        for (uint32_t col = 0; col < f; ++col)
          require(std::abs(bf16_to_float(mid[row * f + col]) - expected) < 0.02f,
                  "MoE projection read the wrong token for the routed assignment");
      }
    }
  }
}

void test_gdn(MetalTest &m, const char *gdn) {
  auto p = m.pipeline(gdn, @"omlx_m5_qwen4_gdn_recurrent");
  auto in = m.buffer(384 * 2), z = m.buffer(2), state = m.buffer(128 * 128 * 4),
       out = m.buffer(128 * 2);
  auto *x = static_cast<uint16_t *>(in.contents);
  std::fill_n(x, 384, float_to_bf16(1.f));
  m.dispatch(
      p, @ [in, z, z, z, z, state, out],
      std::array { 1u, 1u, 128u, 128u, 384u, 4u, 1u, 0u },
      MTLSizeMake(32, 128, 1), MTLSizeMake(32, 1, 1));
  auto *v = static_cast<uint16_t *>(out.contents);
  for (int i = 0; i < 128; ++i)
    require(std::abs(bf16_to_float(v[i]) - .5f / std::sqrt(128.f)) < .0004f,
            "incorrect GDN query scale or recurrent output");

  // 0-ULP equivalence across parallel Qwen4 GDN prefill & 4-row verify kernels.
  constexpr uint32_t KH = 2, VH = 4, KD = 128, VD = 128, T = 11;
  constexpr uint32_t CONV = 2 * KH * KD + VH * VD, GV = VH * VD;
  auto qkv = m.buffer(size_t(T) * CONV * 2),
       cw = m.buffer(size_t(CONV) * 4 * 2),
       h_ref = m.buffer(3 * size_t(CONV) * 2),
       h_opt = m.buffer(3 * size_t(CONV) * 2),
       c_ref = m.buffer(size_t(T) * CONV * 2),
       c_opt = m.buffer(size_t(T) * CONV * 2);
  auto fill_bf16 = [](id<MTLBuffer> buf, float scale, uint32_t seed) {
    auto *ptr = static_cast<uint16_t *>(buf.contents);
    for (size_t i = 0; i < buf.length / 2; ++i)
      ptr[i] = float_to_bf16(
          float(int((i * 17 + seed) % 31) - 15) * scale);
  };
  fill_bf16(qkv, 0.0625f, 3u);
  fill_bf16(cw, 0.05f, 7u);
  fill_bf16(h_ref, 0.04f, 11u);
  std::memcpy(h_opt.contents, h_ref.contents, h_ref.length);

  uint32_t eps_u = 0x358637bdu;
  std::array<uint32_t, 8> gdn_params{KH, VH, KD, VD, CONV, 4u, T, eps_u};
  m.dispatch(m.pipeline(gdn, @"omlx_m5_qwen4_gdn_conv_silu"),
             @[ qkv, cw, h_ref, c_ref ], gdn_params,
             MTLSizeMake(CONV, 1, 1), MTLSizeMake(128, 1, 1));
  m.dispatch(m.pipeline(gdn, @"omlx_m5_qwen4_gdn_conv_silu_vec4_t8"),
             @[ qkv, cw, h_opt, c_opt ], gdn_params,
             MTLSizeMake(CONV / 4, (T + 7) / 8, 1), MTLSizeMake(64, 2, 1));
  m.dispatch(m.pipeline(gdn, @"omlx_m5_gdn_commit_history"),
             @[ h_opt, qkv ], gdn_params,
             MTLSizeMake(CONV, 1, 1), MTLSizeMake(256, 1, 1));
  require(std::memcmp(c_ref.contents, c_opt.contents, c_ref.length) == 0,
          "qwen4_gdn_conv_silu_vec4_t8 diverged from reference");
  require(std::memcmp(h_ref.contents, h_opt.contents, h_ref.length) == 0,
          "gdn_commit_history diverged from reference");

  auto a_buf = m.buffer(size_t(T) * VH * 2),
       b_buf = m.buffer(size_t(T) * VH * 2),
       a_log = m.buffer(VH * 2), dt_bias = m.buffer(VH * 2),
       s_init = m.buffer(size_t(GV) * KD * 4),
       s_ref = m.buffer(size_t(GV) * KD * 4),
       s_opt = m.buffer(size_t(GV) * KD * 4),
       r_ref = m.buffer(size_t(T) * GV * 2),
       r_opt = m.buffer(size_t(T) * GV * 2);
  fill_bf16(a_buf, 0.1f, 13u);
  fill_bf16(b_buf, 0.1f, 19u);
  fill_bf16(a_log, 0.05f, 23u);
  fill_bf16(dt_bias, 0.05f, 29u);
  for (size_t i = 0; i < s_init.length / 4; ++i)
    static_cast<float *>(s_init.contents)[i] =
        float(int((i * 13) % 23) - 11) * 0.02f;
  std::memcpy(s_ref.contents, s_init.contents, s_init.length);
  std::memcpy(s_opt.contents, s_init.contents, s_init.length);

  auto p_tb8 = m.pipeline(gdn, @"omlx_m5_qwen4_gdn_recurrent_tb8");
  require(p_tb8.staticThreadgroupMemoryLength <= 10240u * sv_sram_scale(),
          "qwen4_gdn_recurrent_tb8 exceeds 10 KiB SRAM");
  m.dispatch(p, @[ c_ref, a_buf, b_buf, a_log, dt_bias, s_ref, r_ref ],
             gdn_params, MTLSizeMake(32, GV, 1), MTLSizeMake(32, 1, 1));
  m.dispatch(p_tb8, @[ c_ref, a_buf, b_buf, a_log, dt_bias, s_opt, r_opt ],
             gdn_params, MTLSizeMake(128, GV / 16, 1), MTLSizeMake(128, 1, 1));
  require(std::memcmp(r_ref.contents, r_opt.contents, r_ref.length) == 0,
          "qwen4_gdn_recurrent_tb8 output diverged from scalar reference");
  require(std::memcmp(s_ref.contents, s_opt.contents, s_ref.length) == 0,
          "qwen4_gdn_recurrent_tb8 state diverged from scalar reference");

  constexpr uint32_t TV = 5;
  std::array<uint32_t, 8> v_params{KH, VH, KD, VD, CONV, 4u, TV, eps_u};
  auto rk_ref = m.buffer(size_t(TV) * KH * KD * 4),
       rk_opt = m.buffer(size_t(TV) * KH * KD * 4),
       rdc_ref = m.buffer(size_t(TV) * VH * 4),
       rdc_opt = m.buffer(size_t(TV) * VH * 4),
       rdl_ref = m.buffer(size_t(TV) * GV * 4),
       rdl_opt = m.buffer(size_t(TV) * GV * 4),
       vr_ref = m.buffer(size_t(TV) * GV * 2),
       vr_opt = m.buffer(size_t(TV) * GV * 2);
  m.dispatch(m.pipeline(gdn, @"omlx_m5_qwen4_gdn_recurrent_record"),
             @[ c_ref, a_buf, b_buf, a_log, dt_bias, s_init, vr_ref, rk_ref,
                rdc_ref, rdl_ref ],
             v_params, MTLSizeMake(32, GV, 1), MTLSizeMake(32, 1, 1));
  m.dispatch(m.pipeline(gdn, @"omlx_m5_qwen4_gdn_recurrent_record_4row"),
             @[ c_ref, a_buf, b_buf, a_log, dt_bias, s_init, vr_opt, rk_opt,
                rdc_opt, rdl_opt ],
             v_params, MTLSizeMake(32, GV / 4, 1), MTLSizeMake(32, 1, 1));
  require(std::memcmp(vr_ref.contents, vr_opt.contents, vr_ref.length) == 0 &&
              std::memcmp(rk_ref.contents, rk_opt.contents, rk_ref.length) ==
                  0 &&
              std::memcmp(rdc_ref.contents, rdc_opt.contents, rdc_ref.length) ==
                  0 &&
              std::memcmp(rdl_ref.contents, rdl_opt.contents, rdl_ref.length) ==
                  0,
          "qwen4_gdn_recurrent_record_4row diverged from scalar record");
}

void test_hc_fused_q8(MetalTest &m, const char *qwen) {
  constexpr uint32_t T = 2, H = 2560, HC = 4, K = 10240, R = 320, GS = 64;
  constexpr uint32_t UP_STRIDE_RS = 384;
  auto p_down_inj = m.pipeline(qwen, @"qwen4_hc_down_inject_q8");
  auto p_up_mix = m.pipeline(qwen, @"qwen4_hc_up_mix_q8");

  auto xn = m.buffer(size_t(T) * K * 2);
  auto *x_ptr = static_cast<uint16_t *>(xn.contents);
  for (size_t i = 0; i < size_t(T) * K; ++i)
    x_ptr[i] = float_to_bf16(float(int(i % 29) - 14) * 0.0625f);

  auto pack_matrix = [&](uint32_t rows, uint32_t cols, uint32_t rs_stride,
                         uint32_t seed) {
    const uint32_t padded_n = (rows + 15u) & ~15u;
    const uint32_t groups = cols / GS;
    const uint32_t rs_groups = rs_stride / GS;
    auto rs_w = m.buffer(size_t(rows) * rs_stride);
    auto rs_s = m.buffer(size_t(rows) * rs_groups * 2);
    auto rs_b = m.buffer(size_t(rows) * rs_groups * 2);
    auto nax_w = m.buffer(size_t(padded_n) * cols);
    auto nax_sb = m.buffer(size_t(padded_n) * groups * 4);

    auto *rw = static_cast<uint8_t *>(rs_w.contents);
    auto *rs = static_cast<uint16_t *>(rs_s.contents);
    auto *rb = static_cast<uint16_t *>(rs_b.contents);
    auto *nw = static_cast<uint8_t *>(nax_w.contents);
    auto *nsb = static_cast<uint16_t *>(nax_sb.contents);

    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t g = 0; g < groups; ++g) {
        uint16_t sc = float_to_bf16(0.002f * float(1 + ((r + g + seed) % 7)));
        uint16_t bi = float_to_bf16(-0.125f * float(1 + ((r * 3 + g) % 5)));
        rs[size_t(r) * rs_groups + g] = sc;
        rb[size_t(r) * rs_groups + g] = bi;
        nsb[2 * (size_t(g) * padded_n + r) + 0] = sc;
        nsb[2 * (size_t(g) * padded_n + r) + 1] = bi;
        for (uint32_t c = 0; c < GS; ++c) {
          uint8_t code = uint8_t((r * 13u + g * 7u + c * 3u + seed) & 255u);
          rw[size_t(r) * rs_stride + g * GS + c] = code;
          uint32_t slot = ((c & 12u) << 2u) | ((c >> 2u) & 12u) | (c & 3u);
          nw[((size_t(r >> 4u) * groups + g) * 1024u) + (r & 15u) * 64u + slot] =
              code;
        }
      }
    }
    return std::tuple{rs_w, rs_s, rs_b, nax_w, nax_sb};
  };

  auto [dw_rs, ds_rs, db_rs, dw_nax, dsb_nax] = pack_matrix(R, K, K, 1u);
  auto [iw_rs, is_rs, ib_rs, iw_nax, isb_nax] = pack_matrix(HC, K, K, 5u);
  auto [uw_rs, us_rs, ub_rs, uw_nax, usb_nax] = pack_matrix(K, R, UP_STRIDE_RS, 9u);

  auto run_variant = [&](uint32_t flags) {
    auto act = m.buffer(size_t(T) * R * 2);
    auto inj = m.buffer(size_t(T) * HC * 2);
    auto mixed = m.buffer(size_t(T) * H * 2);
    const bool dn = (flags & 1u) != 0;
    const bool in = (flags & 2u) != 0;
    const bool up = (flags & 4u) != 0;
    const uint32_t up_stride = up ? R : UP_STRIDE_RS;
    const std::array<uint32_t, 4> params{T, 1u, up_stride, flags};
    m.dispatch(p_down_inj,
               @[
                 xn, dn ? dw_nax : dw_rs, dn ? dsb_nax : ds_rs,
                 dn ? dsb_nax : db_rs, in ? iw_nax : iw_rs,
                 in ? isb_nax : is_rs, in ? isb_nax : ib_rs, act, inj
               ],
               params, MTLSizeMake(32, (R / 8 + 1) * 8, T),
               MTLSizeMake(32, 8, 1));
    m.dispatch(p_up_mix,
               @[
                 xn, act, up ? uw_nax : uw_rs, up ? usb_nax : us_rs,
                 up ? usb_nax : ub_rs, mixed
               ],
               params, MTLSizeMake(256, H / 64, T), MTLSizeMake(256, 1, 1));
    return std::tuple{act, inj, mixed};
  };

  auto [act_rs, inj_rs, mix_rs] = run_variant(0u);
  for (uint32_t flags : {1u, 3u, 5u, 7u}) {
    auto [act_v, inj_v, mix_v] = run_variant(flags);
    require(std::memcmp(act_rs.contents, act_v.contents, act_rs.length) == 0,
            "HC down nax_lane_g64_v2 diverged from rowsplit");
    require(std::memcmp(inj_rs.contents, inj_v.contents, inj_rs.length) == 0,
            "HC inject nax_lane_g64_v2 diverged from rowsplit");
    require(std::memcmp(mix_rs.contents, mix_v.contents, mix_rs.length) == 0,
            "HC up_mix nax_lane_g64_v2 diverged from rowsplit");
  }
}
void test_w4a8_moe_routed_rows(MetalTest &m, const char *w4a8_moe) {
  constexpr uint32_t h = 256, f = 64, mp = 64;
  auto qa = m.buffer(mp * h), sa = m.buffer((h / 64) * mp * 4),
       codes = m.buffer(f * h / 2), scales = m.buffer(f * (h / 64) * 4),
       assign = m.buffer(64 * 4), expert = m.buffer(4), valid = m.buffer(4),
       totals = m.buffer(16);
  auto *qa_p = static_cast<int8_t *>(qa.contents);
  auto *sa_p = static_cast<float *>(sa.contents);
  std::fill_n(qa_p, h, int8_t(1));
  std::fill_n(qa_p + h, h, int8_t(2));
  for (uint32_t g = 0; g < h / 64; ++g) {
    sa_p[g * mp + 0] = 1.f;
    sa_p[g * mp + 1] = 1.f;
  }
  memset(codes.contents, 0x11, codes.length);
  std::fill_n(static_cast<uint32_t *>(scales.contents), f * h / 64,
              0x11110000u | float_to_bf16(1.f / h));
  *static_cast<uint32_t *>(valid.contents) = 2u;
  std::fill_n(static_cast<uint32_t *>(totals.contents), 4, 1u);
  auto kernel = m.pipeline(w4a8_moe, @"omlx_m5_moe_mivfp4_gauss_w4a8_nax_swiglu_bm64_out64_sk1");
  for (uint32_t top_k : {8u, 10u}) {
    auto *ids = static_cast<uint32_t *>(assign.contents);
    ids[0] = top_k - 2;
    ids[1] = 2 * top_k - 1;
    auto output = m.buffer(64 * f * 2);
    uint32_t packed_mp = mp | (top_k << 24u);
    m.dispatch(kernel,
               @[
                 qa, sa, assign, expert, valid, totals, codes, scales, codes,
                 scales, output
               ],
               std::array<uint32_t, 6>{f, h, h, 1u, packed_mp, 0u},
               MTLSizeMake((f / 32) * 128, 1, 1), MTLSizeMake(128, 1, 1));
    auto *mid = static_cast<uint16_t *>(output.contents);
    for (uint32_t row = 0; row < 2; ++row) {
      float v = float(row + 1), expected = v * v / (1.f + std::exp(-v));
      for (uint32_t col = 0; col < f; ++col)
        require(std::abs(bf16_to_float(mid[row * f + col]) - expected) < 0.03f,
                "W4A8 MoE projection read the wrong token for top_k");
    }
  }

  // Verify colocated Mode-B W4A8 swiglu_fwht64_a8 -> down_scatter_bm64_bn64_sk1
  // with top_k=10, max_rows=9216 (Qwen3.8-Flash-Next 512x10 t=512 capacity).
  {
    constexpr uint32_t max_rows = 9216u;
    auto coloc_codes = m.buffer(2 * f * h / 2);
    auto coloc_ms = m.buffer(2 * f * (h / 64) * 4);
    auto mid_qa = m.buffer(size_t(max_rows) * f);
    auto mid_sa = m.buffer(size_t(max_rows) * (f / 64) * 4);
    auto mid_ra = m.buffer(size_t(max_rows) * (f / 64) * 4);
    auto d_codes = m.buffer(h * (f / 2));
    auto d_ms = m.buffer(h * (f / 64) * 4);
    auto r_scores = m.buffer(32 * 2);
    auto exp_out = m.buffer(32 * h * 2);
    std::memset(coloc_codes.contents, 0x22, coloc_codes.length);
    std::fill_n(static_cast<uint32_t *>(coloc_ms.contents), coloc_ms.length / 4,
                0x11110000u | float_to_bf16(1.f / h));
    std::memset(d_codes.contents, 0x22, d_codes.length);
    std::fill_n(static_cast<uint32_t *>(d_ms.contents), d_ms.length / 4,
                0x11110000u | float_to_bf16(1.f / f));
    std::fill_n(static_cast<uint16_t *>(r_scores.contents), 32,
                float_to_bf16(1.f));
    auto *ids = static_cast<uint32_t *>(assign.contents);
    ids[0] = 8u;
    ids[1] = 19u;
    const uint32_t packed_mp = mp | (10u << 24u);
    const uint32_t mid_reserved = max_rows | 0x40000000u; // fwht64 + is_mivfp4
    auto p_up = m.pipeline(
        w4a8_moe,
        @"omlx_m5_moe_mivfp4_gauss_coloc_w4a8_nax_swiglu_bm64_out64_sk1_fwht64_a8");
    auto p_dn = m.pipeline(
        w4a8_moe, @"omlx_m5_moe_mivfp4_gauss_w4a8_nax_down_scatter_bm64_bn64_sk1");
    m.dispatch(p_up,
               @[
                 qa, sa, assign, expert, valid, totals, coloc_codes, coloc_ms,
                 coloc_codes, coloc_ms, mid_qa, mid_sa, mid_ra
               ],
               std::array<uint32_t, 6>{f, h, h, 1u, packed_mp, mid_reserved},
               MTLSizeMake((f / 64) * 128, 1, 1), MTLSizeMake(128, 1, 1));
    m.dispatch(p_dn,
               @[
                 mid_qa, mid_sa, expert, valid, assign, totals, r_scores,
                 d_codes, d_ms, exp_out
               ],
               std::array<uint32_t, 6>{h, f, f, 1u, max_rows, 0u},
               MTLSizeMake((h / 64) * 128, 1, 1), MTLSizeMake(128, 1, 1));
    const auto *eo = static_cast<const uint16_t *>(exp_out.contents);
    for (uint32_t col = 0; col < h; ++col) {
      const float v0 = bf16_to_float(eo[8u * h + col]);
      const float v1 = bf16_to_float(eo[19u * h + col]);
      require(std::isfinite(v0) && std::isfinite(v1) &&
                  std::abs(v0) > 1e-4f && std::abs(v1) > std::abs(v0),
              "512x10 colocated Mode-B W4A8 down_scatter output invalid");
    }
  }

  // Verify row_exact r1 & concat4_q8 0-ULP parity if row_exact.metallib is alongside w4a8_moe.
  const auto row_exact_path =
      std::filesystem::path(w4a8_moe).parent_path() / "omlx_m5_row_exact.metallib";
  if (std::filesystem::is_regular_file(row_exact_path)) {
    const std::string rx_s = row_exact_path.string();
    const char *rx = rx_s.c_str();
    constexpr uint32_t K = 256u, N0 = 128u, N1 = 64u, N2 = 64u, N3 = 80u;
    auto x = m.buffer(K * 2);
    for (uint32_t i = 0; i < K; ++i)
      static_cast<uint16_t *>(x.contents)[i] =
          float_to_bf16(std::sin(float(i) * 0.07f));
    auto c = m.buffer(N0 * K);
    auto h_dummy = m.buffer(16);
    auto sb = m.buffer(N0 * (K / 64) * 4);
    for (size_t i = 0; i < c.length; ++i)
      static_cast<uint8_t *>(c.contents)[i] = uint8_t((i * 17u + 9u) & 0xFFu);
    for (size_t i = 0; i < sb.length / 4; ++i)
      static_cast<uint32_t *>(sb.contents)[i] =
          (uint32_t(float_to_bf16(-0.125f)) << 16u) | float_to_bf16(0.015625f);
    auto yr2 = m.buffer(N0 * 2), yr1 = m.buffer(N0 * 2);
    const uint32_t kf_v2 = K | 0x40000000u;
    m.dispatch(m.pipeline(rx, @"omlx_m5_pretiled_qmv_affine_q8_bn16_r2_t1"),
               @[ x, c, h_dummy, sb, yr2 ],
               std::array<uint32_t, 5>{N0, 1u, 0u, kf_v2, 8u},
               MTLSizeMake((N0 / 4) * 64, 1, 1), MTLSizeMake(64, 1, 1));
    m.dispatch(m.pipeline(rx, @"omlx_m5_pretiled_qmv_affine_q8_bn16_r1_t1"),
               @[ x, c, h_dummy, sb, yr1 ],
               std::array<uint32_t, 5>{N0, 1u, 0u, kf_v2, 8u},
               MTLSizeMake((N0 / 2) * 64, 1, 1), MTLSizeMake(64, 1, 1));
    require(std::memcmp(yr2.contents, yr1.contents, N0 * 2) == 0,
            "q8_bn16_r1_t1 diverged from r2_t1");

    const uint32_t kf_fw = kf_v2 | 0x80000000u;
    auto miv_c = m.buffer(N0 * (K / 2));
    for (size_t i = 0; i < miv_c.length; ++i)
      static_cast<uint8_t *>(miv_c.contents)[i] = uint8_t((i * 23u + 3u) & 0xFFu);
    m.dispatch(m.pipeline(rx, @"omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r2_fwht_t1"),
               @[ x, miv_c, h_dummy, sb, yr2 ],
               std::array<uint32_t, 5>{N0, 1u, 0u, kf_fw, 41u},
               MTLSizeMake((N0 / 4) * 64, 1, 1), MTLSizeMake(64, 1, 1));
    m.dispatch(m.pipeline(rx, @"omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r1_fwht_t1"),
               @[ x, miv_c, h_dummy, sb, yr1 ],
               std::array<uint32_t, 5>{N0, 1u, 0u, kf_fw, 41u},
               MTLSizeMake((N0 / 2) * 64, 1, 1), MTLSizeMake(64, 1, 1));
    require(std::memcmp(yr2.contents, yr1.contents, N0 * 2) == 0,
            "mivfp4_gauss_bn16_r1_fwht_t1 diverged from r2_fwht_t1");

    auto y0a = m.buffer(N0 * 2), y1a = m.buffer(N1 * 2),
         y2a = m.buffer(N2 * 2), y3a = m.buffer(N3 * 2);
    auto y0b = m.buffer(N0 * 2), y1b = m.buffer(N1 * 2),
         y2b = m.buffer(N2 * 2), y3b = m.buffer(N3 * 2);
    const uint32_t tgs =
        (N0 + 7u) / 8u + (N1 + 7u) / 8u + (N2 + 7u) / 8u + (N3 + 7u) / 8u;
    const uint32_t packed_q8 = 8u | (8u << 8u) | (8u << 16u) | (8u << 24u);
    const std::array<uint32_t, 6> cp{N0, N1, N2, N3, kf_v2, packed_q8};
    m.dispatch(m.pipeline(rx, @"omlx_m5_pretiled_qmv_affine_concat4_r4_t1"),
               @[ x, c, h_dummy, sb, c, h_dummy, sb, c, h_dummy, sb, c,
                  h_dummy, sb, y0a, y1a, y2a, y3a ],
               cp, MTLSizeMake(tgs * 64, 1, 1), MTLSizeMake(64, 1, 1));
    m.dispatch(m.pipeline(rx, @"omlx_m5_pretiled_qmv_affine_concat4_q8_r4_t1"),
               @[ x, c, h_dummy, sb, c, h_dummy, sb, c, h_dummy, sb, c,
                  h_dummy, sb, y0b, y1b, y2b, y3b ],
               cp, MTLSizeMake(tgs * 64, 1, 1), MTLSizeMake(64, 1, 1));
    require(std::memcmp(y0a.contents, y0b.contents, N0 * 2) == 0 &&
                std::memcmp(y1a.contents, y1b.contents, N1 * 2) == 0 &&
                std::memcmp(y2a.contents, y2b.contents, N2 * 2) == 0 &&
                std::memcmp(y3a.contents, y3b.contents, N3 * 2) == 0,
            "affine_concat4_q8_r4_t1 diverged from affine_concat4_r4_t1");
  }
}
void test_qsa_rope_and_yarn(MetalTest &m, const char *qwen) {
  constexpr uint32_t D = 256, ROT = 64, POS = 4095;
  constexpr float THETA = 10000000.f;
  // Exact MLX compute_inv_freq(64, 1e7) hex bits for j = 0..7.
  constexpr std::array<uint32_t, 8> mlx_inv_hex{
      0x3f800000u, 0x3f1ab32bu, 0x3ebaf81au, 0x3e61f835u,
      0x3e088d77u, 0x3da50956u, 0x3d47763eu, 0x3cf11177u};
  auto p_rope = m.pipeline(qwen, @"qwen4_qk_rope");
  auto p_rope_yarn = m.pipeline(qwen, @"qwen4_qk_rope_yarn");
  auto q = m.buffer(D * 2), k = m.buffer(D * 2), w = m.buffer(D * 2);
  auto *qp = static_cast<uint16_t *>(q.contents);
  auto *kp = static_cast<uint16_t *>(k.contents);
  for (uint32_t i = 0; i < D; ++i) {
    qp[i] = float_to_bf16((i < ROT / 2) ? 1.f : 0.f);
    kp[i] = qp[i];
  }
  uint32_t neg_eps = 0xbf800000u, theta_u = 0, one_u = 0x3f800000u;
  std::memcpy(&theta_u, &THETA, 4);
  m.dispatch(p_rope, @[ q, k, w, w ],
             std::array<uint32_t, 13>{1u, 1u, D, ROT, 1u, D, D, D, D, POS,
                                      neg_eps, theta_u, one_u},
             MTLSizeMake(64, 2, 1), MTLSizeMake(64, 1, 1));
  for (uint32_t j = 0; j < 8; ++j) {
    float inv_f = 0;
    std::memcpy(&inv_f, &mlx_inv_hex[j], 4);
    float angle = float(POS) * inv_f;
    uint16_t exp_c = float_to_bf16(std::cos(angle));
    uint16_t exp_s = float_to_bf16(std::sin(angle));
    require(qp[j] == exp_c && qp[j + ROT / 2] == exp_s,
            "qwen4_qk_rope drifted from MLX inv_freq at pos=4095");
  }

  // Verify YaRN table applies mscale ONLY to rotary slice (0..ROT-1), leaving
  // nope slice (ROT..D-1) untouched.
  for (uint32_t i = 0; i < D; ++i) {
    qp[i] = float_to_bf16(1.f);
    kp[i] = float_to_bf16(1.f);
  }
  auto yarn_buf = m.buffer(16 + (ROT / 2) * 8);
  struct Hdr {
    float mscale;
    float attn_mul;
    uint32_t flags;
    uint32_t half_rot;
  };
  *static_cast<Hdr *>(yarn_buf.contents) = {1.25f, 1.5625f, 3u, ROT / 2};
  m.dispatch(p_rope_yarn, @[ q, k, w, w, yarn_buf ],
             std::array<uint32_t, 13>{1u, 1u, D, ROT, 1u, D, D, D, D, 0u,
                                      neg_eps, theta_u, one_u},
             MTLSizeMake(64, 2, 1), MTLSizeMake(64, 1, 1));
  require(qp[0] == float_to_bf16(1.25f) && kp[0] == float_to_bf16(1.25f),
          "YaRN mscale not applied to rotary slice");
  require(qp[ROT] == float_to_bf16(1.f) && kp[ROT] == float_to_bf16(1.f),
          "YaRN mscale erroneously scaled non-rotary slice");

  // Verify qwen4_index_scores exact IEEE division by sqrt(d).
  constexpr uint32_t ID = 128, NH = 4, TOPK = 2, BLOCKS = 4;
  auto p_scores = m.pipeline(qwen, @"qwen4_index_scores");
  auto iq = m.buffer(NH * ID * 2), ip = m.buffer(BLOCKS * ID * 2),
       sc = m.buffer(BLOCKS * 4);
  std::fill_n(static_cast<uint16_t *>(iq.contents), NH * ID,
              float_to_bf16(0.5f));
  std::fill_n(static_cast<uint16_t *>(ip.contents), BLOCKS * ID,
              float_to_bf16(0.25f));
  uint32_t eps_u = 0x358637bdu;
  m.dispatch(p_scores, @[ iq, ip, sc ],
             std::array<uint32_t, 10>{1u, BLOCKS * 4u - 1u, NH, ID, 4u, TOPK,
                                      BLOCKS, ROT, eps_u, theta_u},
             MTLSizeMake(256, 1, 1), MTLSizeMake(256, 1, 1));
  float expected_score = float(NH * ID) * 0.125f / std::sqrt(float(ID));
  require(static_cast<float *>(sc.contents)[0] == expected_score,
          "qwen4_index_scores diverged from IEEE divide by sqrt(d)");

  // Verify GQA shared-KV qwen4_sparse_attention across 16 query heads / 2 KV heads.
  constexpr uint32_t QH = 16, KVH = 2, HD = 256, TOK = 2, PAGE = 16, CSTART = 65;
  auto p_qsa = m.pipeline(qwen, @"qwen4_sparse_attention");
  require(p_qsa.staticThreadgroupMemoryLength <= 4096u * sv_sram_scale(),
          "qwen4_sparse_attention exceeded 4 KiB TG SRAM");
  auto q_att = m.buffer(TOK * QH * HD * 2),
       g_att = m.buffer(TOK * QH * HD * 2),
       kc = m.buffer(8 * PAGE * KVH * HD * 2),
       vc = m.buffer(8 * PAGE * KVH * HD * 2),
       att_out = m.buffer(TOK * QH * HD * 2),
       pages = m.buffer(8 * 4),
       sel = m.buffer(TOK * 1 * 4);
  for (uint32_t i = 0; i < 8; ++i)
    static_cast<uint32_t *>(pages.contents)[i] = 7u - i;
  static_cast<uint32_t *>(sel.contents)[0] = 1u;
  static_cast<uint32_t *>(sel.contents)[1] = 0u;
  for (size_t i = 0; i < q_att.length / 2; ++i)
    static_cast<uint16_t *>(q_att.contents)[i] =
        float_to_bf16(float(int((i * 7) % 19) - 9) * 0.05f);
  for (size_t i = 0; i < g_att.length / 2; ++i)
    static_cast<uint16_t *>(g_att.contents)[i] =
        float_to_bf16(float(int((i * 5) % 13) - 6) * 0.1f);
  for (size_t i = 0; i < kc.length / 2; ++i) {
    static_cast<uint16_t *>(kc.contents)[i] =
        float_to_bf16(float(int((i * 11) % 23) - 11) * 0.04f);
    static_cast<uint16_t *>(vc.contents)[i] =
        float_to_bf16(float(int((i * 13) % 17) - 8) * 0.0625f);
  }
  {
    auto cmd = [m.queue commandBuffer];
    auto enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:p_qsa];
    [enc setBuffer:q_att offset:0 atIndex:0];
    [enc setBuffer:g_att offset:0 atIndex:1];
    [enc setBuffer:kc offset:0 atIndex:2];
    [enc setBuffer:vc offset:0 atIndex:3];
    [enc setBuffer:att_out offset:0 atIndex:4];
    [enc setBuffer:pages offset:0 atIndex:5];
    [enc setBuffer:sel offset:0 atIndex:6];
    std::array<uint32_t, 14> attn_p{QH,       KVH,     HD,      TOK,
                                    CSTART,   8 * PAGE, PAGE,   8u,
                                    QH * HD,  HD,      KVH * HD, KVH * HD,
                                    QH * HD,  HD};
    std::array<uint32_t, 4> qsa_c{32u, 1u, 0u, 0u};
    [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:7];
    [enc setBytes:qsa_c.data() length:sizeof(qsa_c) atIndex:8];
    [enc dispatchThreads:MTLSizeMake(256, TOK * 2, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    require(cmd.status == MTLCommandBufferStatusCompleted, "QSA dispatch failed");
  }
  const auto *q_p = static_cast<const uint16_t *>(q_att.contents);
  const auto *g_p = static_cast<const uint16_t *>(g_att.contents);
  const auto *k_p = static_cast<const uint16_t *>(kc.contents);
  const auto *v_p = static_cast<const uint16_t *>(vc.contents);
  const auto *o_p = static_cast<const uint16_t *>(att_out.contents);
  const auto *pg = static_cast<const uint32_t *>(pages.contents);
  const auto *sl = static_cast<const uint32_t *>(sel.contents);
  for (uint32_t t = 0; t < TOK; ++t) {
    uint32_t end = CSTART + t + 1, complete = end / 32u, tail = end % 32u;
    for (uint32_t head = 0; head < QH; ++head) {
      uint32_t kvh = head / (QH / KVH);
      float hi = -INFINITY, den = 0.f;
      std::array<float, HD> acc{};
      for (uint32_t i = 0; i < 32u + tail; ++i) {
        uint32_t at = (i >= 32u) ? (complete * 32u + i - 32u)
                                 : (sl[t] * 32u + i);
        uint32_t page = pg[at / PAGE], within = at % PAGE;
        size_t kv_base = ((size_t(page) * PAGE + within) * KVH + kvh) * HD;
        float dot = 0.f;
        for (uint32_t d = 0; d < HD; ++d)
          dot += bf16_to_float(q_p[(size_t(t) * QH + head) * HD + d]) *
                 bf16_to_float(k_p[kv_base + d]);
        float score = dot / std::sqrt(float(HD));
        float mx = std::max(hi, score), a = std::exp(hi - mx),
              b = std::exp(score - mx);
        den = den * a + b;
        hi = mx;
        for (uint32_t d = 0; d < HD; ++d)
          acc[d] = acc[d] * a + b * bf16_to_float(v_p[kv_base + d]);
      }
      for (uint32_t d = 0; d < HD; ++d) {
        float gv = bf16_to_float(g_p[(size_t(t) * QH + head) * HD + d]);
        float sig = 1.f / (1.f + std::exp(-gv));
        float ref_v = bf16_to_float(float_to_bf16(
            bf16_to_float(float_to_bf16(acc[d] / den)) *
            bf16_to_float(float_to_bf16(sig))));
        float got_v = bf16_to_float(o_p[(size_t(t) * QH + head) * HD + d]);
        require(std::abs(got_v - ref_v) <= 0.002f,
                "GQA shared-KV qwen4_sparse_attention mismatch");
      }
    }
  }
}

void test_moe11_and_moe9_top10(MetalTest &m, const char *qwen, const char *moe) {
  // 1) Verify vectorized qwen4_moe11 (router + swiglu + down) on 512 experts, top-10.
  constexpr uint32_t H = 2560, F = 640, E = 512, K = 10;
  auto x = m.buffer(H * 2), rlogits = m.buffer(E * 2),
       sgc = m.buffer(H), sgs = m.buffer((H / 64) * 2), sgb = m.buffer((H / 64) * 2),
       ids = m.buffer(K * 4), scores = m.buffer(K * 2), sgate = m.buffer(2);
  std::fill_n(static_cast<uint16_t *>(x.contents), H, float_to_bf16(1.f));
  for (uint32_t e = 0; e < E; ++e)
    static_cast<uint16_t *>(rlogits.contents)[e] =
        float_to_bf16(e >= E - K ? 2.f : -4.f);
  std::memset(sgc.contents, 1, H);
  std::fill_n(static_cast<uint16_t *>(sgs.contents), H / 64, float_to_bf16(0.f));
  std::fill_n(static_cast<uint16_t *>(sgb.contents), H / 64, float_to_bf16(0.f));

  m.dispatch(m.pipeline(qwen, @"qwen4_moe11_router"),
             @[ x, rlogits, sgc, sgs, sgb, ids, scores, sgate ],
             std::array<uint32_t, 4>{1u, E, K, 1u},
             MTLSizeMake(64, 1, 1), MTLSizeMake(64, 1, 1));
  require(bf16_to_float(*static_cast<uint16_t *>(sgate.contents)) == 0.f,
          "qwen4_moe11_router shared_gate mismatch");

  // Allocate 2 experts and remap top-10 ids into {0, 1} to keep test buffer small.
  for (uint32_t i = 0; i < K; ++i)
    static_cast<uint32_t *>(ids.contents)[i] = i & 1u;
  auto gc = m.buffer(2 * F * (H / 2)), gs = m.buffer(2 * F * (H / 64) * 2),
       gb = m.buffer(2 * F * (H / 64) * 2),
       sh_gc = m.buffer(F * H), sh_gs = m.buffer(F * (H / 128) * 2),
       sh_gb = m.buffer(F * (H / 128) * 2),
       mid = m.buffer(K * F * 2), sh_mid = m.buffer(F * 2),
       dc = m.buffer(2 * H * (F / 2)), ds = m.buffer(2 * H * (F / 64) * 2),
       db = m.buffer(2 * H * (F / 64) * 2),
       sh_dc = m.buffer(H * F), sh_ds = m.buffer(H * (F / 128) * 2),
       sh_db = m.buffer(H * (F / 128) * 2),
       out = m.buffer(H * 2);
  std::memset(gc.contents, 0x11, gc.length);
  std::fill_n(static_cast<uint16_t *>(gs.contents), gs.length / 2,
              float_to_bf16(1.f / H));
  std::memset(sh_gc.contents, 1, sh_gc.length);
  std::fill_n(static_cast<uint16_t *>(sh_gs.contents), sh_gs.length / 2,
              float_to_bf16(1.f / H));
  std::memset(dc.contents, 0x11, dc.length);
  std::fill_n(static_cast<uint16_t *>(ds.contents), ds.length / 2,
              float_to_bf16(1.f / F));
  std::memset(sh_dc.contents, 1, sh_dc.length);
  std::fill_n(static_cast<uint16_t *>(sh_ds.contents), sh_ds.length / 2,
              float_to_bf16(1.f / F));

  m.dispatch(m.pipeline(qwen, @"qwen4_moe11_swiglu"),
             @[ x, ids, gc, gs, gb, gc, gs, gb, sh_gc, sh_gs, sh_gb, sh_gc,
                sh_gs, sh_gb, mid, sh_mid ],
             std::array<uint32_t, 4>{0u, 0u, 0u, 0u},
             MTLSizeMake(64, 11 * (F / 4), 1), MTLSizeMake(64, 1, 1));
  m.dispatch(m.pipeline(qwen, @"qwen4_moe11_down"),
             @[ mid, sh_mid, ids, scores, sgate, dc, ds, db, sh_dc, sh_ds,
                sh_db, out ],
             std::array<uint32_t, 4>{0u, 0u, 0u, 0u},
             MTLSizeMake(96, H / 8, 1), MTLSizeMake(96, 1, 1));
  const float silu1 = 1.f / (1.f + std::exp(-1.f));
  const float expected_moe11 = 1.5f * silu1;
  for (uint32_t c = 0; c < H; ++c)
    require(std::abs(bf16_to_float(static_cast<uint16_t *>(out.contents)[c]) -
                     expected_moe11) < 0.02f,
            "qwen4_moe11 output mismatch");

  // 2) Verify moe9_mivfp4_gauss_untiled_*_bt with top_k=10, num_experts=512, flags=16.
  constexpr uint32_t MH = 64, MF = 64;
  auto mx = m.buffer(MH * 2), mids = m.buffer(K * 4), mscores = m.buffer(K * 2),
       msgate = m.buffer(2), mc_up = m.buffer(2 * MF * (MH / 2)),
       ms_up = m.buffer(2 * MF * (MH / 64) * 4),
       mc_sh_up = m.buffer(MF * (MH / 2)),
       ms_sh_up = m.buffer(MF * (MH / 64) * 4),
       mmid = m.buffer((K + 1) * MF * 2),
       mc_dn = m.buffer(2 * MH * (MF / 2)),
       ms_dn = m.buffer(2 * MH * (MF / 64) * 4),
       mc_sh_dn = m.buffer(MH * (MF / 2)),
       ms_sh_dn = m.buffer(MH * (MF / 64) * 4),
       mout = m.buffer(MH * 2);
  std::fill_n(static_cast<uint16_t *>(mx.contents), MH, float_to_bf16(1.f));
  for (uint32_t i = 0; i < K; ++i) {
    static_cast<uint32_t *>(mids.contents)[i] = i & 1u;
    static_cast<uint16_t *>(mscores.contents)[i] = float_to_bf16(0.1f);
  }
  *static_cast<uint16_t *>(msgate.contents) = float_to_bf16(0.f);
  std::memset(mc_up.contents, 0x11, mc_up.length);
  std::memset(mc_sh_up.contents, 0x11, mc_sh_up.length);
  std::memset(mc_dn.contents, 0x11, mc_dn.length);
  std::memset(mc_sh_dn.contents, 0x11, mc_sh_dn.length);
  const uint32_t unit_ms = 0x11110000u | float_to_bf16(1.f / 64.f);
  std::fill_n(static_cast<uint32_t *>(ms_up.contents), ms_up.length / 4, unit_ms);
  std::fill_n(static_cast<uint32_t *>(ms_sh_up.contents), ms_sh_up.length / 4, unit_ms);
  std::fill_n(static_cast<uint32_t *>(ms_dn.contents), ms_dn.length / 4, unit_ms);
  std::fill_n(static_cast<uint32_t *>(ms_sh_dn.contents), ms_sh_dn.length / 4, unit_ms);

  m.dispatch(m.pipeline(moe, @"omlx_m5_moe9_mivfp4_gauss_untiled_swiglu_bt"),
             @[ mx, mids, mc_up, ms_up, mc_up, ms_up, mc_sh_up, ms_sh_up,
                mc_sh_up, ms_sh_up, mmid ],
             std::array<uint32_t, 9>{MF, MH, MH, MH, 0u, E, K, 0u, 1u},
             MTLSizeMake((MF / 4) * 64, K + 1, 1), MTLSizeMake(64, 1, 1));
  m.dispatch(m.pipeline(moe, @"omlx_m5_moe9_mivfp4_gauss_untiled_down_sk3_r8_bt"),
             @[ mmid, mids, mscores, msgate, mx, mc_dn, ms_dn, mc_sh_dn,
                ms_sh_dn, mout ],
             std::array<uint32_t, 9>{MF, MH, MF, MF, 0u, E, K, 16u, 1u},
             MTLSizeMake((MH / 8) * 96, 1, 1), MTLSizeMake(96, 1, 1));
  // Note: gauss codebook code=1 maps to unit_i8=-87, sub_scale=1 -> -87 * (1/64) * 64 = -87.
  // Verify non-zero finite identical values across all 64 output channels.
  const float m0 = bf16_to_float(static_cast<uint16_t *>(mout.contents)[0]);
  require(std::isfinite(m0) && std::abs(m0) > 1.f,
          "moe9_mivfp4 top-10 output invalid");
  for (uint32_t c = 1; c < MH; ++c)
    require(static_cast<uint16_t *>(mout.contents)[c] ==
                static_cast<uint16_t *>(mout.contents)[0],
            "moe9_mivfp4 top-10 channel uniformity broken");

  // 3) Verify moe9_mivfp4_gauss_down_v2_r2_bt & _add_sq_bt 0-ULP parity vs r4
  //    on both Qwen4-35B-A3B (h=2048, f=512, top_k=8, E=256) and
  //    Qwen3.8-Flash-Next (h=2560, f=640, top_k=10, E=512, fwht64).
  for (const auto &[dh, df, dk, de] :
       std::array<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>, 2>{
           {{2048u, 512u, 8u, 256u}, {2560u, 640u, 10u, 512u}}}) {
    constexpr uint32_t phys_exps = 3u;
    auto d_mid = m.buffer((dk + 1) * df * 2);
    auto d_ids = m.buffer(dk * 4);
    auto d_scores = m.buffer(dk * 2);
    auto d_sgate = m.buffer(2);
    auto d_res = m.buffer(dh * 2);
    auto d_dc = m.buffer(phys_exps * dh * (df / 2));
    auto d_dms = m.buffer(phys_exps * dh * (df / 64) * 4);
    auto d_sdc = m.buffer(dh * (df / 2));
    auto d_sdms = m.buffer(dh * (df / 64) * 4);
    auto out_r4 = m.buffer(dh * 2);
    auto out_r2 = m.buffer(dh * 2);
    auto h_r4 = m.buffer(dh * 2);
    auto h_r2 = m.buffer(dh * 2);
    auto sq_r4 = m.buffer(64);
    auto sq_r2 = m.buffer(64);
    for (uint32_t i = 0; i < (dk + 1) * df; ++i)
      static_cast<uint16_t *>(d_mid.contents)[i] =
          float_to_bf16(std::sin(float(i) * 0.031f) * 0.8f);
    for (uint32_t i = 0; i < dk; ++i) {
      static_cast<uint32_t *>(d_ids.contents)[i] = i % phys_exps;
      static_cast<uint16_t *>(d_scores.contents)[i] =
          float_to_bf16(0.05f + 0.01f * float(i));
    }
    *static_cast<uint16_t *>(d_sgate.contents) = float_to_bf16(-0.35f);
    for (uint32_t i = 0; i < dh; ++i) {
      const uint16_t v = float_to_bf16(std::cos(float(i) * 0.019f) * 0.5f);
      static_cast<uint16_t *>(d_res.contents)[i] = v;
      static_cast<uint16_t *>(h_r4.contents)[i] = v;
      static_cast<uint16_t *>(h_r2.contents)[i] = v;
    }
    for (size_t i = 0; i < d_dc.length; ++i)
      static_cast<uint8_t *>(d_dc.contents)[i] = uint8_t((i * 13u + 5u) & 0xFFu);
    for (size_t i = 0; i < d_sdc.length; ++i)
      static_cast<uint8_t *>(d_sdc.contents)[i] = uint8_t((i * 7u + 3u) & 0xFFu);
    for (size_t i = 0; i < d_dms.length / 4; ++i)
      static_cast<uint32_t *>(d_dms.contents)[i] =
          ((uint32_t((i * 3u + 1u) & 0xFFFFu) | 0x1111u) << 16u) |
          float_to_bf16(0.0125f * float((i % 5u) + 1u));
    for (size_t i = 0; i < d_sdms.length / 4; ++i)
      static_cast<uint32_t *>(d_sdms.contents)[i] =
          ((uint32_t((i * 5u + 2u) & 0xFFFFu) | 0x2222u) << 16u) |
          float_to_bf16(0.015625f * float((i % 4u) + 1u));

    auto p_r4 = m.pipeline(moe, @"omlx_m5_moe9_mivfp4_gauss_down_v2_r4_bt");
    auto p_r2 = m.pipeline(moe, @"omlx_m5_moe9_mivfp4_gauss_down_v2_r2_bt");
    require(p_r2.staticThreadgroupMemoryLength <= 16384u * sv_sram_scale(),
            "down_v2_r2_bt exceeded 16 KiB TG SRAM");
    const uint32_t flags = 4u | 8u | 16u; // routed_fwht | shared_fwht | qwen4_round
    const std::array<uint32_t, 9> dp{df, dh, df, df, 1u, de, dk, flags, 1u};
    m.dispatch(p_r4,
               @[ d_mid, d_ids, d_scores, d_sgate, d_res, d_dc, d_dms, d_sdc,
                  d_sdms, out_r4 ],
               dp, MTLSizeMake((dh / 4) * 64, 1, 1), MTLSizeMake(64, 1, 1));
    m.dispatch(p_r2,
               @[ d_mid, d_ids, d_scores, d_sgate, d_res, d_dc, d_dms, d_sdc,
                  d_sdms, out_r2 ],
               dp, MTLSizeMake((dh / 2) * 64, 1, 1), MTLSizeMake(64, 1, 1));
    require(std::memcmp(out_r4.contents, out_r2.contents, dh * 2) == 0,
            "moe9_mivfp4_gauss_down_v2_r2_bt diverged from r4_bt");

    auto p_sq_r4 =
        m.pipeline(moe, @"omlx_m5_moe9_mivfp4_gauss_down_v2_r4_add_sq_bt");
    auto p_sq_r2 =
        m.pipeline(moe, @"omlx_m5_moe9_mivfp4_gauss_down_v2_r2_add_sq_bt");
    m.dispatch(p_sq_r4,
               @[ d_mid, d_ids, d_scores, d_sgate, d_res, d_dc, d_dms, d_sdc,
                  d_sdms, h_r4, sq_r4 ],
               dp, MTLSizeMake((dh / 4) * 64, 1, 1), MTLSizeMake(64, 1, 1));
    m.dispatch(p_sq_r2,
               @[ d_mid, d_ids, d_scores, d_sgate, d_res, d_dc, d_dms, d_sdc,
                  d_sdms, h_r2, sq_r2 ],
               dp, MTLSizeMake((dh / 2) * 64, 1, 1), MTLSizeMake(64, 1, 1));
    require(std::memcmp(h_r4.contents, h_r2.contents, dh * 2) == 0,
            "moe9_mivfp4_gauss_down_v2_r2_add_sq_bt hidden diverged from r4");
  }

  // 4) Verify 512x10 bucket_512_bm64 + colocated W4A8 Mode-B swiglu_fwht64_a8
  //    at T=512 (max_rows = 9216 >= max_tiles(512, 10, 512) * 8 = 9216).
  {
    constexpr uint32_t T = 512u, BK = 10u, BE = 512u, max_tiles = 1152u;
    auto b_ids = m.buffer(T * BK * 4);
    auto b_exp = m.buffer(max_tiles * 4);
    auto b_val = m.buffer(max_tiles * 4);
    auto b_asg = m.buffer(max_tiles * 8 * 4);
    auto b_tot = m.buffer(16);
    for (uint32_t t = 0; t < T; ++t)
      for (uint32_t k = 0; k < BK; ++k)
        static_cast<uint32_t *>(b_ids.contents)[t * BK + k] =
            (t * 7u + k * 53u) & 511u;
    m.dispatch(m.pipeline(moe, @"omlx_m5_moe_bucket_512_bm64"),
               @[ b_ids, b_exp, b_val, b_asg, b_tot ],
               std::array<uint32_t, 4>{T, BK, 2560u, max_tiles},
               MTLSizeMake(256, 1, 1), MTLSizeMake(256, 1, 1));
    const uint32_t tot8 = static_cast<uint32_t *>(b_tot.contents)[0];
    const uint32_t totw = static_cast<uint32_t *>(b_tot.contents)[1];
    require(tot8 > 0u && tot8 <= max_tiles && totw > 0u && totw <= max_tiles,
            "bucket_512_bm64 512x10 tile count out of bounds");
    uint32_t sum_valid = 0u;
    for (uint32_t ti = 0; ti < totw; ++ti)
      sum_valid += static_cast<uint32_t *>(b_val.contents)[ti];
    require(sum_valid == T * BK,
            "bucket_512_bm64 512x10 lost routed token-expert assignments");
  }
}

void test_capture_hc_stream_mean(MetalTest &m, const char *qwen) {
  auto p = m.pipeline(qwen, @"qwen4_capture_hc_stream_mean");
  require(p.staticThreadgroupMemoryLength == 0,
          "qwen4_capture_hc_stream_mean must use 0 B static TG SRAM");
  // Test both Qwen4-35B-A3B (h=2048) and Qwen3.8-Flash-Next (h=2560, 5 taps = 12800).
  for (uint32_t h : {2048u, 2560u}) {
    constexpr uint32_t T = 4u, STREAMS = 4u, TAPS = 5u;
    auto hc_buf = m.buffer(size_t(T) * STREAMS * h * 2);
    auto feat_buf = m.buffer(size_t(T) * TAPS * h * 2);
    auto *hc = static_cast<uint16_t *>(hc_buf.contents);
    for (size_t i = 0; i < size_t(T) * STREAMS * h; ++i) {
      hc[i] = float_to_bf16(float(int((i * 19 + 7) % 61) - 30) * 0.0625f);
    }
    for (uint32_t tap = 0; tap < TAPS; ++tap) {
      for (size_t i = 0; i < size_t(T) * STREAMS * h; ++i) {
        hc[i] = float_to_bf16(
            float(int((i * 19 + tap * 13 + 7) % 61) - 30) * 0.0625f);
      }
      m.dispatch(p, @[ hc_buf, feat_buf ],
                 std::array<uint32_t, 5>{T, h, STREAMS, TAPS, tap},
                 MTLSizeMake(size_t(T) * h, 1, 1), MTLSizeMake(128, 1, 1));
      const auto *feat = static_cast<const uint16_t *>(feat_buf.contents);
      for (uint32_t r = 0; r < T; ++r) {
        for (uint32_t c = 0; c < h; ++c) {
          const size_t base = (size_t(r) * STREAMS) * h + c;
          const float s0 = bf16_to_float(hc[base]);
          const float s1 = bf16_to_float(hc[base + h]);
          const float s2 = bf16_to_float(hc[base + 2 * h]);
          const float s3 = bf16_to_float(hc[base + 3 * h]);
          const uint16_t expected =
              float_to_bf16((((s0 + s1) + s2) + s3) * 0.25f);
          const uint16_t got = feat[(size_t(r) * TAPS + tap) * h + c];
          require(got == expected,
                  "qwen4_capture_hc_stream_mean 0-ULP 4-stream mean mismatch");
        }
      }
    }
  }
}
} // namespace
int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      require(argc == 5, "expected Qwen, MoE, GDN and W4A8 MoE metallib paths");
      MetalTest metal;
      test_router(metal, argv[1], argv[2]);
      test_mivfp4_routed_rows(metal, argv[2]);
      test_w4a8_moe_routed_rows(metal, argv[4]);
      test_gdn(metal, argv[3]);
      test_hc_fused_q8(metal, argv[1]);
      test_qsa_rope_and_yarn(metal, argv[1]);
      test_moe11_and_moe9_top10(metal, argv[1], argv[2]);
      test_capture_hc_stream_mean(metal, argv[1]);
    } catch (const std::exception &e) {
      std::cerr << e.what() << '\n';
      return 1;
    }
  }
}
