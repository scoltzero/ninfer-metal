#include "omlx_m5/artifact.h"
#include "omlx_m5/layer_schedule.h"
#include "omlx_m5/model_config.h"
#include "omlx_m5/qwen4_ple.h"
#include "omlx_m5/qwen_memory.h"
#include "omlx_m5/quantization.h"
#include "affine_nax_cache.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using namespace omlx::m5;
using namespace omlx::m5::detail::forward;

namespace {

void require(bool ok, const std::string &message) {
  if (!ok)
    throw std::runtime_error(message);
}

uint16_t bf16_ulp_diff(uint16_t a, uint16_t b) {
  if (a == b)
    return 0;
  auto ordered = [](uint16_t x) -> int32_t {
    return (x & 0x8000u) ? (0x8000 - int32_t(x)) : int32_t(x);
  };
  return static_cast<uint16_t>(std::abs(ordered(a) - ordered(b)));
}

struct MetalTest {
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  id<MTLCommandQueue> queue = [device newCommandQueue];
  id<MTLLibrary> qwen_lib = nil;

  explicit MetalTest(const char *qwen_path) {
    require(device != nil && queue != nil, "Metal device/queue unavailable");
    NSError *error = nil;
    qwen_lib = [device
        newLibraryWithURL:[NSURL fileURLWithPath:[NSString
                                                     stringWithUTF8String:qwen_path]]
                    error:&error];
    require(qwen_lib != nil, "failed to load qwen_forward metallib");
  }

  id<MTLBuffer> buffer(size_t bytes) {
    auto b = [device newBufferWithLength:std::max<size_t>(bytes, 16)
                                 options:MTLResourceStorageModeShared];
    require(b != nil, "Metal buffer allocation failed");
    std::memset(b.contents, 0, b.length);
    return b;
  }

  id<MTLComputePipelineState> pipeline(NSString *name) {
    NSError *error = nil;
    auto fn = [qwen_lib newFunctionWithName:name];
    require(fn != nil,
            std::string("missing Metal function: ") + [name UTF8String]);
    auto p = [device newComputePipelineStateWithFunction:fn error:&error];
    require(p != nil,
            std::string("pipeline build failed: ") + [name UTF8String]);
    return p;
  }

  void dispatch(id<MTLComputePipelineState> p, NSArray<id<MTLBuffer>> *buffers,
                const void *params, size_t params_bytes, MTLSize grid,
                MTLSize tg) {
    auto cmd = [queue commandBuffer];
    auto enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:p];
    for (NSUInteger i = 0; i < buffers.count; ++i)
      [enc setBuffer:buffers[i] offset:0 atIndex:i];
    [enc setBytes:params length:params_bytes atIndex:buffers.count];
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    require(cmd.status == MTLCommandBufferStatusCompleted,
            "Metal dispatch failed");
  }
};

struct HcNormDownParamsCpu {
  uint32_t rows;
  uint32_t inject;
  uint32_t deferred;
  uint32_t flags;
  uint32_t inj_in_off;
  uint32_t inj_out_off;
  float eps;
  uint32_t pad;
};

struct PleShardDescCpu {
  uint64_t first_row;
  uint64_t end_row;
  uint64_t code_offset;
  uint64_t scale_offset;
  uint64_t bias_offset;
  uint32_t code_seg;
  uint32_t scale_seg;
  uint32_t bias_seg;
  uint32_t pad;
};
static_assert(sizeof(PleShardDescCpu) == 56);

struct PleResidentLookupParamsCpu {
  uint32_t rows;
  uint32_t start;
  uint32_t n;
  uint32_t heads_per_ngram;
  uint32_t eos;
  uint32_t heads;
  uint32_t width;
  uint32_t bits;
  uint32_t num_shards;
  uint32_t groups_per_head;
  uint64_t batch_first;
  uint64_t batch_end;
  float weight_scale;
  uint32_t pad;
};
static_assert(sizeof(PleResidentLookupParamsCpu) == 64);

struct PleNormGateConvParamsCpu {
  uint32_t rows;
  uint32_t start;
  uint32_t h;
  uint32_t streams;
  uint32_t taps;
  uint32_t dilation;
  uint32_t ring;
  float eps;
};

void fill_bf16(id<MTLBuffer> buf, float scale, uint32_t seed) {
  auto *p = static_cast<uint16_t *>(buf.contents);
  const size_t n = buf.length / 2;
  for (size_t i = 0; i < n; ++i)
    p[i] = float_to_bf16(
        float(int(((i * 19u + seed * 7u) ^ (i >> 3u)) % 31u) - 15) * scale);
}

// Test 1: Fused norm+down+inject_t160 & up_mix_t320 vs reference kernels across
// T=1, 4, 16, deferred=0/1, inject=0/1, rowsplit & nax_lane_g64_v2, plus
// ping-pong inj_slot safety!
void test_hc_fused_t80_t640(MetalTest &m) {
  constexpr uint32_t H = 2560, HC = 4, K = 10240, R = 320, GS = 64;
  constexpr uint32_t UP_STRIDE_RS = 384;
  constexpr float EPS = 1e-6f;

  auto p_gn = m.pipeline(@"qwen4_group_norm");
  auto p_wgn = m.pipeline(@"qwen4_write_group_norm");
  auto p_down_leg = m.pipeline(@"qwen4_hc_down_inject_q8");
  auto p_up_leg = m.pipeline(@"qwen4_hc_up_mix_q8");
  auto p_norm_down_80 = m.pipeline(@"qwen4_hc_norm_down_inject_q8_t80");
  auto p_up_640 = m.pipeline(@"qwen4_hc_up_mix_q8_t640");

  require(p_norm_down_80.staticThreadgroupMemoryLength <= 256,
          "qwen4_hc_norm_down_inject_q8_t80 SRAM > 256B");
  require(p_up_640.staticThreadgroupMemoryLength == 0,
          "qwen4_hc_up_mix_q8_t640 expected 0B TG SRAM");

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
        const uint16_t sc =
            float_to_bf16(0.0015f * float(1 + ((r + g + seed) % 7)));
        const uint16_t bi =
            float_to_bf16(-0.125f * float(1 + ((r * 3 + g + seed) % 5)));
        rs[size_t(r) * rs_groups + g] = sc;
        rb[size_t(r) * rs_groups + g] = bi;
        nsb[2 * (size_t(g) * padded_n + r) + 0] = sc;
        nsb[2 * (size_t(g) * padded_n + r) + 1] = bi;
        for (uint32_t c = 0; c < GS; ++c) {
          const uint8_t code =
              uint8_t((r * 13u + g * 7u + c * 5u + seed) & 255u);
          rw[size_t(r) * rs_stride + g * GS + c] = code;
          const uint32_t slot = ((c & 12u) << 2u) | ((c >> 2u) & 12u) | (c & 3u);
          nw[((size_t(r >> 4u) * groups + g) * 1024u) + (r & 15u) * 64u + slot] =
              code;
        }
      }
    }
    return std::tuple{rs_w, rs_s, rs_b, nax_w, nax_sb};
  };

  auto [dw_rs, ds_rs, db_rs, dw_nax, dsb_nax] = pack_matrix(R, K, K, 1u);
  auto [iw_rs, is_rs, ib_rs, iw_nax, isb_nax] = pack_matrix(HC, K, K, 5u);
  auto [uw_rs, us_rs, ub_rs, uw_nax, usb_nax] =
      pack_matrix(K, R, UP_STRIDE_RS, 9u);

  auto nw = m.buffer(K * 2);
  fill_bf16(nw, 0.05f, 31u);

  uint32_t eps_u = 0;
  std::memcpy(&eps_u, &EPS, 4);

  for (uint32_t T : {1u, 4u, 16u}) {
    auto hc_init = m.buffer(size_t(T) * K * 2);
    auto delta = m.buffer(size_t(T) * H * 2);
    auto inj_init = m.buffer(size_t(T) * HC * 2);
    fill_bf16(hc_init, 0.0625f, 11u + T);
    fill_bf16(delta, 0.04f, 17u + T);
    fill_bf16(inj_init, 0.1f, 23u + T);

    for (uint32_t deferred : {0u, 1u}) {
      for (uint32_t inject : {0u, 1u}) {
        // Reference path: legacy 1-SG group_norm/write_group_norm + legacy down + legacy up (flags=0).
        auto hc_ref = m.buffer(size_t(T) * K * 2);
        auto normed_ref = m.buffer(size_t(T) * K * 2);
        auto act_ref = m.buffer(size_t(T) * R * 2);
        auto inj_ref = m.buffer(size_t(T) * HC * 2);
        auto mix_ref = m.buffer(size_t(T) * H * 2);
        std::memcpy(hc_ref.contents, hc_init.contents, hc_init.length);
        std::memcpy(inj_ref.contents, inj_init.contents, inj_init.length);

        const std::array<uint32_t, 4> gn_p{T, H, HC, eps_u};
        if (deferred) {
          m.dispatch(p_wgn, @[ hc_ref, delta, inj_ref, nw, normed_ref ],
                     gn_p.data(), sizeof(gn_p), MTLSizeMake(32, T * HC, 1),
                     MTLSizeMake(32, 1, 1));
        } else {
          m.dispatch(p_gn, @[ hc_ref, nw, normed_ref ], gn_p.data(),
                     sizeof(gn_p), MTLSizeMake(32, T * HC, 1),
                     MTLSizeMake(32, 1, 1));
        }
        const std::array<uint32_t, 4> leg_p{T, inject, UP_STRIDE_RS, 0u};
        m.dispatch(p_down_leg,
                   @[
                     normed_ref, dw_rs, ds_rs, db_rs, iw_rs, is_rs, ib_rs,
                     act_ref, inj_ref
                   ],
                   leg_p.data(), sizeof(leg_p),
                   MTLSizeMake(32, (R / 8 + inject) * 8, T),
                   MTLSizeMake(32, 8, 1));
        m.dispatch(p_up_leg, @[ normed_ref, act_ref, uw_rs, us_rs, ub_rs, mix_ref ],
                   leg_p.data(), sizeof(leg_p), MTLSizeMake(256, H / 64, T),
                   MTLSizeMake(256, 1, 1));

        // New fused path: test both rowsplit (flags=0) and nax_lane_g64_v2 (flags=7),
        // with ping-pong inj_slot=1 -> inj_slot=0!
        std::vector<uint16_t> prev_act_nax, prev_inj_nax, prev_mix_nax;
        for (uint32_t flags : {0u, 7u}) {
          const bool dn = (flags & 1u) != 0;
          const bool in = (flags & 2u) != 0;
          const bool up = (flags & 4u) != 0;
          auto hc_src = m.buffer(size_t(T) * K * 2);
          auto hc_dst = m.buffer(size_t(T) * K * 2);
          auto normed_opt = m.buffer(size_t(T) * K * 2);
          auto act_opt = m.buffer(size_t(T) * R * 2);
          auto inj_pp = m.buffer(size_t(T) * HC * 2 * 2); // 2 ping-pong slots!
          auto mix_opt = m.buffer(size_t(T) * H * 2);
          std::memcpy(hc_src.contents, hc_init.contents, hc_init.length);
          // Place input inject in slot 1, write output inject to slot 0!
          const uint32_t in_off = T * HC;
          const uint32_t out_off = 0u;
          std::memcpy(static_cast<uint16_t *>(inj_pp.contents) + in_off,
                      inj_init.contents, inj_init.length);

          HcNormDownParamsCpu nd_p{T,      inject,  deferred, flags & 3u,
                                   in_off, out_off, EPS,      0u};
          m.dispatch(p_norm_down_80,
                     @[
                       hc_src, delta, nw, hc_dst, normed_opt,
                       dn ? dw_nax : dw_rs, dn ? dsb_nax : ds_rs,
                       dn ? dsb_nax : db_rs, in ? iw_nax : iw_rs,
                       in ? isb_nax : is_rs, in ? isb_nax : ib_rs, act_opt,
                       inj_pp
                     ],
                     &nd_p, sizeof(nd_p), MTLSizeMake(32, (R / 4) * 8, T),
                     MTLSizeMake(32, 8, 1));

          const uint32_t up_stride = up ? R : UP_STRIDE_RS;
          const std::array<uint32_t, 4> up_p{T, inject, up_stride, flags};
          m.dispatch(p_up_640,
                     @[
                       normed_opt, act_opt, up ? uw_nax : uw_rs,
                       up ? usb_nax : us_rs, up ? usb_nax : ub_rs, mix_opt
                     ],
                     up_p.data(), sizeof(up_p), MTLSizeMake(32, H / 4, T),
                     MTLSizeMake(32, 1, 1));

          // Verify hc_dst (if deferred) matches hc_ref 0-ULP!
          if (deferred) {
            require(std::memcmp(hc_ref.contents, hc_dst.contents,
                                size_t(T) * K * 2) == 0,
                    "fused hc_dst diverged from write_group_norm");
          }
          // Verify hc_normed <= 1 BF16 ULP!
          {
            const auto *a = static_cast<const uint16_t *>(normed_ref.contents);
            const auto *b = static_cast<const uint16_t *>(normed_opt.contents);
            uint16_t max_u = 0;
            for (size_t i = 0; i < size_t(T) * K; ++i)
              max_u = std::max(max_u, bf16_ulp_diff(a[i], b[i]));
            require(max_u <= 1, "fused hc_normed ULP > 1: " + std::to_string(max_u));
          }
          // Verify act (hc_down) <= 1 BF16 ULP!
          {
            const auto *a = static_cast<const uint16_t *>(act_ref.contents);
            const auto *b = static_cast<const uint16_t *>(act_opt.contents);
            uint16_t max_u = 0;
            for (size_t i = 0; i < size_t(T) * R; ++i)
              max_u = std::max(max_u, bf16_ulp_diff(a[i], b[i]));
            require(max_u <= 1, "fused hc_down ULP > 1: " + std::to_string(max_u));
          }
          // Verify inject output <= 1 BF16 ULP (and slot 1 was untouched)!
          if (inject) {
            const auto *a = static_cast<const uint16_t *>(inj_ref.contents);
            const auto *b = static_cast<const uint16_t *>(inj_pp.contents) + out_off;
            uint16_t max_u = 0;
            for (size_t i = 0; i < size_t(T) * HC; ++i)
              max_u = std::max(max_u, bf16_ulp_diff(a[i], b[i]));
            require(max_u <= 1, "fused hc_inject ULP > 1: " + std::to_string(max_u));
            require(std::memcmp(static_cast<const uint16_t *>(inj_pp.contents) + in_off,
                                inj_init.contents, inj_init.length) == 0,
                    "ping-pong input inject slot was clobbered");
          }
          // Verify mixed (norm) <= 1 BF16 ULP!
          {
            const auto *a = static_cast<const uint16_t *>(mix_ref.contents);
            const auto *b = static_cast<const uint16_t *>(mix_opt.contents);
            uint16_t max_u = 0;
            for (size_t i = 0; i < size_t(T) * H; ++i)
              max_u = std::max(max_u, bf16_ulp_diff(a[i], b[i]));
            require(max_u <= 1, "fused up_mix_t320 ULP > 1: " + std::to_string(max_u));
          }

          // Verify flags=0 (rowsplit) and flags=7 (nax_v2) are 0-ULP bit-exact!
          const auto *ap = static_cast<const uint16_t *>(act_opt.contents);
          const auto *ip = static_cast<const uint16_t *>(inj_pp.contents) + out_off;
          const auto *mp = static_cast<const uint16_t *>(mix_opt.contents);
          if (flags == 0u) {
            prev_act_nax.assign(ap, ap + size_t(T) * R);
            prev_inj_nax.assign(ip, ip + size_t(T) * HC);
            prev_mix_nax.assign(mp, mp + size_t(T) * H);
          } else {
            require(std::equal(prev_act_nax.begin(), prev_act_nax.end(), ap),
                    "t160 down nax_v2 != rowsplit");
            if (inject)
              require(std::equal(prev_inj_nax.begin(), prev_inj_nax.end(), ip),
                      "t160 inject nax_v2 != rowsplit");
            require(std::equal(prev_mix_nax.begin(), prev_mix_nax.end(), mp),
                    "t320 up_mix nax_v2 != rowsplit");
          }
        }
      }
    }
  }

  // Microbenchmark T=1 (100 iterations): old 3-dispatch chain vs new 2-dispatch fused!
  auto hc_b0 = m.buffer(K * 2), hc_b1 = m.buffer(K * 2), del_b = m.buffer(H * 2),
       nm_b = m.buffer(K * 2), act_b = m.buffer(R * 2), inj_b = m.buffer(HC * 4),
       mix_b = m.buffer(H * 2);
  fill_bf16(hc_b0, 0.05f, 1u);
  fill_bf16(del_b, 0.05f, 2u);
  fill_bf16(inj_b, 0.1f, 3u);
  auto bench = [&](int iters, bool fused) {
    auto cmd = [m.queue commandBuffer];
    auto enc = [cmd computeCommandEncoder];
    const std::array<uint32_t, 4> gn_p{1u, H, HC, eps_u};
    const std::array<uint32_t, 4> leg_p{1u, 1u, R, 7u};
    HcNormDownParamsCpu nd_p{1u, 1u, 1u, 3u, 0u, HC, EPS, 0u};
    for (int it = 0; it < iters; ++it) {
      if (!fused) {
        [enc setComputePipelineState:p_wgn];
        [enc setBuffer:hc_b0 offset:0 atIndex:0];
        [enc setBuffer:del_b offset:0 atIndex:1];
        [enc setBuffer:inj_b offset:0 atIndex:2];
        [enc setBuffer:nw offset:0 atIndex:3];
        [enc setBuffer:nm_b offset:0 atIndex:4];
        [enc setBytes:gn_p.data() length:sizeof(gn_p) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(32, HC, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:p_down_leg];
        [enc setBuffer:nm_b offset:0 atIndex:0];
        [enc setBuffer:dw_nax offset:0 atIndex:1];
        [enc setBuffer:dsb_nax offset:0 atIndex:2];
        [enc setBuffer:dsb_nax offset:0 atIndex:3];
        [enc setBuffer:iw_nax offset:0 atIndex:4];
        [enc setBuffer:isb_nax offset:0 atIndex:5];
        [enc setBuffer:isb_nax offset:0 atIndex:6];
        [enc setBuffer:act_b offset:0 atIndex:7];
        [enc setBuffer:inj_b offset:0 atIndex:8];
        [enc setBytes:leg_p.data() length:sizeof(leg_p) atIndex:9];
        [enc dispatchThreads:MTLSizeMake(32, (R / 8 + 1) * 8, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        [enc setComputePipelineState:p_up_leg];
        [enc setBuffer:nm_b offset:0 atIndex:0];
        [enc setBuffer:act_b offset:0 atIndex:1];
        [enc setBuffer:uw_nax offset:0 atIndex:2];
        [enc setBuffer:usb_nax offset:0 atIndex:3];
        [enc setBuffer:usb_nax offset:0 atIndex:4];
        [enc setBuffer:mix_b offset:0 atIndex:5];
        [enc setBytes:leg_p.data() length:sizeof(leg_p) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(256, H / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      } else {
        [enc setComputePipelineState:p_norm_down_80];
        [enc setBuffer:hc_b0 offset:0 atIndex:0];
        [enc setBuffer:del_b offset:0 atIndex:1];
        [enc setBuffer:nw offset:0 atIndex:2];
        [enc setBuffer:hc_b1 offset:0 atIndex:3];
        [enc setBuffer:nm_b offset:0 atIndex:4];
        [enc setBuffer:dw_nax offset:0 atIndex:5];
        [enc setBuffer:dsb_nax offset:0 atIndex:6];
        [enc setBuffer:dsb_nax offset:0 atIndex:7];
        [enc setBuffer:iw_nax offset:0 atIndex:8];
        [enc setBuffer:isb_nax offset:0 atIndex:9];
        [enc setBuffer:isb_nax offset:0 atIndex:10];
        [enc setBuffer:act_b offset:0 atIndex:11];
        [enc setBuffer:inj_b offset:0 atIndex:12];
        [enc setBytes:&nd_p length:sizeof(nd_p) atIndex:13];
        [enc dispatchThreads:MTLSizeMake(32, (R / 4) * 8, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        [enc setComputePipelineState:p_up_640];
        [enc setBuffer:nm_b offset:0 atIndex:0];
        [enc setBuffer:act_b offset:0 atIndex:1];
        [enc setBuffer:uw_nax offset:0 atIndex:2];
        [enc setBuffer:usb_nax offset:0 atIndex:3];
        [enc setBuffer:usb_nax offset:0 atIndex:4];
        [enc setBuffer:mix_b offset:0 atIndex:5];
        [enc setBytes:leg_p.data() length:sizeof(leg_p) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(32, H / 4, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      }
    }
    [enc endEncoding];
    const auto t0 = std::chrono::steady_clock::now();
    [cmd commit];
    [cmd waitUntilCompleted];
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
  };
  (void)bench(5, false);
  (void)bench(5, true);
  const double ms_leg = bench(97, false);
  const double ms_opt = bench(97, true);
  std::cout << "[PASS] HC fused t80+t640 (T=1,4,16; nax_v2==rowsplit 0-ULP; "
            << "97x HC local GPU: " << (ms_leg * 97.0) << " ms -> "
            << (ms_opt * 97.0) << " ms)\n";
}

// Test 2: Widened group_norm & write_group_norm (tg=256 vs tg=32) at T=1,4,64,256.
void test_widened_norms(MetalTest &m) {
  constexpr uint32_t H = 2560, HC = 4, K = 10240;
  constexpr float EPS = 1e-6f;
  uint32_t eps_u = 0;
  std::memcpy(&eps_u, &EPS, 4);
  auto p_gn = m.pipeline(@"qwen4_group_norm");
  auto p_wgn = m.pipeline(@"qwen4_write_group_norm");
  auto w = m.buffer(K * 2);
  fill_bf16(w, 0.05f, 3u);

  for (uint32_t T : {1u, 4u, 64u, 256u}) {
    auto x0 = m.buffer(size_t(T) * K * 2);
    auto x1 = m.buffer(size_t(T) * K * 2);
    auto br = m.buffer(size_t(T) * H * 2);
    auto inj = m.buffer(size_t(T) * HC * 2);
    auto y0 = m.buffer(size_t(T) * K * 2);
    auto y1 = m.buffer(size_t(T) * K * 2);
    fill_bf16(x0, 0.0625f, 5u + T);
    std::memcpy(x1.contents, x0.contents, x0.length);
    fill_bf16(br, 0.04f, 9u + T);
    fill_bf16(inj, 0.1f, 13u + T);
    const std::array<uint32_t, 4> p{T, H, HC, eps_u};

    m.dispatch(p_gn, @[ x0, w, y0 ], p.data(), sizeof(p),
               MTLSizeMake(32, T * HC, 1), MTLSizeMake(32, 1, 1));
    m.dispatch(p_gn, @[ x0, w, y1 ], p.data(), sizeof(p),
               MTLSizeMake(256, T * HC, 1), MTLSizeMake(256, 1, 1));
    uint16_t max_u = 0;
    for (size_t i = 0; i < size_t(T) * K; ++i)
      max_u = std::max(max_u, bf16_ulp_diff(static_cast<uint16_t *>(y0.contents)[i],
                                            static_cast<uint16_t *>(y1.contents)[i]));
    require(max_u <= 1, "qwen4_group_norm tg256 vs tg32 ULP > 1");

    m.dispatch(p_wgn, @[ x0, br, inj, w, y0 ], p.data(), sizeof(p),
               MTLSizeMake(32, T * HC, 1), MTLSizeMake(32, 1, 1));
    m.dispatch(p_wgn, @[ x1, br, inj, w, y1 ], p.data(), sizeof(p),
               MTLSizeMake(256, T * HC, 1), MTLSizeMake(256, 1, 1));
    require(std::memcmp(x0.contents, x1.contents, x0.length) == 0,
            "qwen4_write_group_norm residual add diverged");
    max_u = 0;
    for (size_t i = 0; i < size_t(T) * K; ++i)
      max_u = std::max(max_u, bf16_ulp_diff(static_cast<uint16_t *>(y0.contents)[i],
                                            static_cast<uint16_t *>(y1.contents)[i]));
    require(max_u <= 1, "qwen4_write_group_norm tg256 vs tg32 ULP > 1");
  }
  std::cout << "[PASS] Widened group_norm & write_group_norm (T=1,4,64,256)\n";
}

// Test 3: Single-dispatch 128-shard resident PLE hash+lookup (16 segments &
// multi-batch >20 segments, Q4 and Q8, T=1,4,64,256) vs 129-dispatch ref!
void test_ple_single_dispatch_lookup(MetalTest &m) {
  constexpr uint32_t NGRAM = 3, HEADS_PER = 8, HEADS = (NGRAM - 1) * HEADS_PER;
  constexpr uint32_t WIDTH = 160, EMB = HEADS * WIDTH, NUM_SHARDS = 128;
  constexpr uint32_t ROWS_PER_SHARD = 64, EOS = 2u;
  constexpr float WSCALE = 0.75f;

  auto p_hash = m.pipeline(@"qwen4_hash");
  auto p_lookup = m.pipeline(@"qwen4_ple_lookup");
  auto p_fused = m.pipeline(@"qwen4_ple_hash_lookup_resident");

  auto mul_b = m.buffer(NGRAM * 8);
  auto off_b = m.buffer(HEADS * 8);
  auto sz_b = m.buffer(HEADS * 8);
  auto *mp = static_cast<int64_t *>(mul_b.contents);
  auto *op = static_cast<int64_t *>(off_b.contents);
  auto *sp = static_cast<int64_t *>(sz_b.contents);
  mp[0] = 6364136223846793005LL;
  mp[1] = 1442695040888963407LL;
  mp[2] = -7046029254386353131LL;
  const uint64_t total_rows = uint64_t(NUM_SHARDS) * ROWS_PER_SHARD;
  for (uint32_t h = 0; h < HEADS; ++h) {
    op[h] = int64_t(h * (total_rows / HEADS));
    sp[h] = int64_t(total_rows / HEADS);
  }

  for (uint32_t bits : {4u, 8u}) {
    const size_t code_row_b = WIDTH * bits / 8;
    const size_t sb_row_b = (WIDTH / 32) * 2;
    const size_t shard_code_b = ROWS_PER_SHARD * code_row_b;
    const size_t shard_sb_b = ROWS_PER_SHARD * sb_row_b;
    const size_t shard_stride = ((shard_code_b + 2 * shard_sb_b) + 255u) & ~255u;

    // Pack 128 shards across 16 distinct MTLBuffers (8 shards/segment), matching
    // Qwen3.8-Flash-Next's ~16 x 2 GiB segment layout!
    constexpr uint32_t NUM_SEGS = 16;
    std::vector<id<MTLBuffer>> segs;
    segs.reserve(NUM_SEGS);
    for (uint32_t s = 0; s < NUM_SEGS; ++s)
      segs.push_back(m.buffer(8 * shard_stride));

    std::vector<PleShardDescCpu> descs(NUM_SHARDS);
    for (uint32_t sh = 0; sh < NUM_SHARDS; ++sh) {
      const uint32_t seg_idx = sh / 8u;
      const uint32_t in_seg = sh % 8u;
      const uint64_t base = uint64_t(in_seg) * shard_stride;
      const uint64_t c_off = base;
      const uint64_t s_off = base + shard_code_b;
      const uint64_t b_off = s_off + shard_sb_b;
      descs[sh] = {uint64_t(sh) * ROWS_PER_SHARD,
                   uint64_t(sh + 1) * ROWS_PER_SHARD,
                   c_off,
                   s_off,
                   b_off,
                   seg_idx,
                   seg_idx,
                   seg_idx,
                   0u};
      auto *raw = static_cast<uint8_t *>(segs[seg_idx].contents);
      for (size_t k = 0; k < shard_code_b; ++k)
        raw[c_off + k] = uint8_t((sh * 37u + k * 13u + bits) & 255u);
      auto *sc = reinterpret_cast<uint16_t *>(raw + s_off);
      auto *bi = reinterpret_cast<uint16_t *>(raw + b_off);
      for (size_t k = 0; k < shard_sb_b / 2; ++k) {
        sc[k] = float_to_bf16(0.01f * float(1 + ((sh + k) % 9)));
        bi[k] = float_to_bf16(-0.05f * float(1 + ((sh * 3 + k) % 7)));
      }
    }
    auto desc_buf = m.buffer(descs.size() * sizeof(PleShardDescCpu));
    std::memcpy(desc_buf.contents, descs.data(),
                descs.size() * sizeof(PleShardDescCpu));
    auto zero_buf = m.buffer(256);

    for (uint32_t T : {1u, 4u, 64u, 256u}) {
      constexpr uint32_t START = 5;
      auto hist = m.buffer((START + T) * 4);
      auto *hp = static_cast<uint32_t *>(hist.contents);
      for (uint32_t i = 0; i < START + T; ++i)
        hp[i] = (i == 3 || i == 20) ? EOS : (100u + i * 73u);

      auto indices = m.buffer(size_t(T) * HEADS * 8);
      auto out_ref = m.buffer(size_t(T) * EMB * 2);
      auto out_opt = m.buffer(size_t(T) * EMB * 2);

      // Reference: 1 hash + 128 shard lookup dispatches in 1 command buffer!
      {
        auto cmd = [m.queue commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:p_hash];
        [enc setBuffer:hist offset:0 atIndex:0];
        [enc setBuffer:mul_b offset:0 atIndex:1];
        [enc setBuffer:off_b offset:0 atIndex:2];
        [enc setBuffer:sz_b offset:0 atIndex:3];
        [enc setBuffer:indices offset:0 atIndex:4];
        const std::array<uint32_t, 5> hp_p{T, START, NGRAM, HEADS_PER, EOS};
        [enc setBytes:hp_p.data() length:sizeof(hp_p) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(T * HEADS, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_lookup];
        uint32_t ws_u = 0;
        std::memcpy(&ws_u, &WSCALE, 4);
        for (uint32_t sh = 0; sh < NUM_SHARDS; ++sh) {
          const auto &d = descs[sh];
          [enc setBuffer:indices offset:0 atIndex:0];
          [enc setBuffer:segs[d.code_seg] offset:d.code_offset atIndex:1];
          [enc setBuffer:segs[d.scale_seg] offset:d.scale_offset atIndex:2];
          [enc setBuffer:segs[d.bias_seg] offset:d.bias_offset atIndex:3];
          [enc setBuffer:out_ref offset:0 atIndex:4];
          const std::array<uint32_t, 10> lp{
              T,
              HEADS,
              WIDTH,
              bits,
              uint32_t(d.first_row),
              uint32_t(d.first_row >> 32),
              uint32_t(d.end_row),
              uint32_t(d.end_row >> 32),
              ws_u,
              0u};
          [enc setBytes:lp.data() length:sizeof(lp) atIndex:5];
          [enc dispatchThreads:MTLSizeMake(T * EMB, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        require(cmd.status == MTLCommandBufferStatusCompleted,
                "PLE ref 129-dispatch failed");
      }

      // Optimized: 1 SINGLE dispatch!
      NSMutableArray<id<MTLBuffer>> *bufs = [NSMutableArray arrayWithCapacity:26];
      [bufs addObject:hist];
      [bufs addObject:mul_b];
      [bufs addObject:off_b];
      [bufs addObject:sz_b];
      [bufs addObject:desc_buf];
      [bufs addObject:out_opt];
      for (uint32_t k = 0; k < 20; ++k)
        [bufs addObject:(k < NUM_SEGS ? segs[k] : zero_buf)];

      PleResidentLookupParamsCpu fp{T,     START,  NGRAM,       HEADS_PER,
                                    EOS,   HEADS,  WIDTH,       bits,
                                    NUM_SHARDS, WIDTH / 32u, 0ULL,
                                    total_rows, WSCALE, 0u};
      m.dispatch(p_fused, bufs, &fp, sizeof(fp),
                 MTLSizeMake(32, size_t(T) * HEADS * (WIDTH / 32u), 1),
                 MTLSizeMake(32, 1, 1));

      require(std::memcmp(out_ref.contents, out_opt.contents, out_ref.length) == 0,
              "qwen4_ple_hash_lookup_resident diverged from 129-dispatch ref");
    }
  }
  std::cout << "[PASS] PLE 129->1 single-dispatch lookup (Q4+Q8, 128 shards/16 segs, T=1,4,64,256, 0-ULP)\n";
}

// Test 4: Fused PLE post-projection kernels (T=1 norm_gate_conv_t1 & T=4,64,256
// norm_gate_norm + ple_conv) vs original 5-dispatch chain!
void test_ple_fused_post_proj(MetalTest &m) {
  constexpr uint32_t H = 2560, HC = 4, W = H * HC, TAPS = 4, DIL = 3;
  constexpr uint32_t RING = (TAPS - 1) * DIL + 8;
  constexpr float EPS = 1e-6f;
  uint32_t eps_u = 0;
  std::memcpy(&eps_u, &EPS, 4);

  auto p_gn = m.pipeline(@"qwen4_group_norm");
  auto p_gate = m.pipeline(@"qwen4_ple_gate");
  auto p_conv = m.pipeline(@"qwen4_ple_conv");
  auto p_ngn = m.pipeline(@"qwen4_ple_norm_gate_norm");
  auto p_ngc1 = m.pipeline(@"qwen4_ple_norm_gate_conv_t1");

  auto w_k = m.buffer(W * 2), w_q = m.buffer(W * 2), w_c = m.buffer(W * 2),
       conv_w = m.buffer(size_t(W) * TAPS * 2);
  fill_bf16(w_k, 0.05f, 1u);
  fill_bf16(w_q, 0.05f, 2u);
  fill_bf16(w_c, 0.05f, 3u);
  fill_bf16(conv_w, 0.05f, 4u);

  // T = 1 across multiple positions (cold history + ring wraparound!)
  for (uint32_t pos : {0u, 1u, 3u, 9u, 25u}) {
    auto pk = m.buffer(W * 2), pv = m.buffer(H * 2);
    auto h_ref = m.buffer(W * 2), h_opt = m.buffer(W * 2);
    auto hist_ref = m.buffer(size_t(RING) * W * 2),
         hist_opt = m.buffer(size_t(RING) * W * 2);
    auto tmp_up = m.buffer(W * 2), tmp_nm = m.buffer(W * 2),
         pk_ref = m.buffer(W * 2);
    fill_bf16(pk, 0.0625f, 10u + pos);
    fill_bf16(pv, 0.0625f, 20u + pos);
    fill_bf16(h_ref, 0.0625f, 30u + pos);
    fill_bf16(hist_ref, 0.04f, 40u + pos);
    std::memcpy(pk_ref.contents, pk.contents, pk.length);
    std::memcpy(h_opt.contents, h_ref.contents, h_ref.length);
    std::memcpy(hist_opt.contents, hist_ref.contents, hist_ref.length);

    const std::array<uint32_t, 4> hc_p{1u, H, HC, eps_u};
    const std::array<uint32_t, 6> cv_p{1u, pos, W, TAPS, DIL, RING};
    m.dispatch(p_gn, @[ pk_ref, w_k, tmp_up ], hc_p.data(), sizeof(hc_p),
               MTLSizeMake(32, HC, 1), MTLSizeMake(32, 1, 1));
    m.dispatch(p_gn, @[ h_ref, w_q, tmp_nm ], hc_p.data(), sizeof(hc_p),
               MTLSizeMake(32, HC, 1), MTLSizeMake(32, 1, 1));
    m.dispatch(p_gate, @[ tmp_up, tmp_nm, pv, pk_ref ], hc_p.data(),
               sizeof(hc_p), MTLSizeMake(32, HC, 1), MTLSizeMake(32, 1, 1));
    m.dispatch(p_gn, @[ pk_ref, w_c, tmp_nm ], hc_p.data(), sizeof(hc_p),
               MTLSizeMake(32, HC, 1), MTLSizeMake(32, 1, 1));
    m.dispatch(p_conv, @[ tmp_nm, conv_w, pk_ref, hist_ref, h_ref ],
               cv_p.data(), sizeof(cv_p), MTLSizeMake(W, 1, 1),
               MTLSizeMake(128, 1, 1));

    PleNormGateConvParamsCpu fp{1u, pos, H, HC, TAPS, DIL, RING, EPS};
    m.dispatch(p_ngc1, @[ pk, pv, w_k, w_q, w_c, conv_w, hist_opt, h_opt ], &fp,
               sizeof(fp), MTLSizeMake(256, HC, 1), MTLSizeMake(256, 1, 1));

    uint16_t max_h = 0, max_hist = 0;
    for (size_t i = 0; i < W; ++i)
      max_h = std::max(max_h, bf16_ulp_diff(static_cast<uint16_t *>(h_ref.contents)[i],
                                            static_cast<uint16_t *>(h_opt.contents)[i]));
    for (size_t i = 0; i < size_t(RING) * W; ++i)
      max_hist = std::max(
          max_hist,
          bf16_ulp_diff(static_cast<uint16_t *>(hist_ref.contents)[i],
                        static_cast<uint16_t *>(hist_opt.contents)[i]));
    require(max_h <= 1 && max_hist <= 1,
            "qwen4_ple_norm_gate_conv_t1 ULP > 1 at pos=" + std::to_string(pos));
  }

  // T = 4, 64, 256: qwen4_ple_norm_gate_norm + qwen4_ple_conv vs 5-dispatch ref
  for (uint32_t T : {4u, 64u, 256u}) {
    auto pk0 = m.buffer(size_t(T) * W * 2), pk1 = m.buffer(size_t(T) * W * 2);
    auto pv = m.buffer(size_t(T) * H * 2);
    auto h0 = m.buffer(size_t(T) * W * 2), h1 = m.buffer(size_t(T) * W * 2);
    auto hist0 = m.buffer(size_t(RING) * W * 2),
         hist1 = m.buffer(size_t(RING) * W * 2);
    auto tmp_up = m.buffer(size_t(T) * W * 2),
         nm0 = m.buffer(size_t(T) * W * 2), nm1 = m.buffer(size_t(T) * W * 2);
    fill_bf16(pk0, 0.0625f, 50u + T);
    fill_bf16(pv, 0.0625f, 60u + T);
    fill_bf16(h0, 0.0625f, 70u + T);
    fill_bf16(hist0, 0.04f, 80u + T);
    std::memcpy(pk1.contents, pk0.contents, pk0.length);
    std::memcpy(h1.contents, h0.contents, h0.length);
    std::memcpy(hist1.contents, hist0.contents, hist0.length);

    const std::array<uint32_t, 4> hc_p{T, H, HC, eps_u};
    const std::array<uint32_t, 6> cv_p{T, 5u, W, TAPS, DIL, RING};

    m.dispatch(p_gn, @[ pk0, w_k, tmp_up ], hc_p.data(), sizeof(hc_p),
               MTLSizeMake(32, T * HC, 1), MTLSizeMake(32, 1, 1));
    m.dispatch(p_gn, @[ h0, w_q, nm0 ], hc_p.data(), sizeof(hc_p),
               MTLSizeMake(32, T * HC, 1), MTLSizeMake(32, 1, 1));
    m.dispatch(p_gate, @[ tmp_up, nm0, pv, pk0 ], hc_p.data(), sizeof(hc_p),
               MTLSizeMake(32, T * HC, 1), MTLSizeMake(32, 1, 1));
    m.dispatch(p_gn, @[ pk0, w_c, nm0 ], hc_p.data(), sizeof(hc_p),
               MTLSizeMake(32, T * HC, 1), MTLSizeMake(32, 1, 1));
    m.dispatch(p_conv, @[ nm0, conv_w, pk0, hist0, h0 ], cv_p.data(),
               sizeof(cv_p), MTLSizeMake(W, 1, 1), MTLSizeMake(128, 1, 1));

    m.dispatch(p_ngn, @[ pk1, h1, pv, w_k, w_q, w_c, nm1 ], hc_p.data(),
               sizeof(hc_p), MTLSizeMake(256, T * HC, 1),
               MTLSizeMake(256, 1, 1));
    m.dispatch(p_conv, @[ nm1, conv_w, pk1, hist1, h1 ], cv_p.data(),
               sizeof(cv_p), MTLSizeMake(W, 1, 1), MTLSizeMake(128, 1, 1));

    uint16_t max_h = 0, max_hist = 0;
    for (size_t i = 0; i < size_t(T) * W; ++i)
      max_h = std::max(max_h, bf16_ulp_diff(static_cast<uint16_t *>(h0.contents)[i],
                                            static_cast<uint16_t *>(h1.contents)[i]));
    for (size_t i = 0; i < size_t(RING) * W; ++i)
      max_hist = std::max(
          max_hist,
          bf16_ulp_diff(static_cast<uint16_t *>(hist0.contents)[i],
                        static_cast<uint16_t *>(hist1.contents)[i]));
    require(max_h <= 1 && max_hist <= 1,
            "qwen4_ple_norm_gate_norm ULP > 1 at T=" + std::to_string(T));
  }
  std::cout << "[PASS] PLE fused norm_gate_conv_t1 & norm_gate_norm (T=1,4,64,256, <=1 ULP)\n";
}

// Test 5: Affine NAX k=320 eligibility, odd groups sk=1, and W4A8 memory sizing!
void test_nax_eligibility_and_memory_plan() {
  MaterializedWeightView hc_up_v2{};
  hc_up_v2.format = "oq_affine_q8_g64_bf16_v1";
  hc_up_v2.layout = "oq_nax_lane_g64_v2";
  hc_up_v2.parent_shape = {10240, 320};
  hc_up_v2.row_count = 10240;
  hc_up_v2.in_features = 320;
  hc_up_v2.padded_k = 320;
  require(affine_nax_weight_eligible(hc_up_v2),
          "hc_up [10240,320] nax_lane_g64_v2 must be NAX-eligible");

  MaterializedWeightView hc_up_rs = hc_up_v2;
  hc_up_rs.layout = "oq_rowsplit_k128_v1";
  hc_up_rs.padded_k = 384;
  require(affine_nax_weight_eligible(hc_up_rs),
          "hc_up [10240,320] rowsplit padded_k=384 must be NAX-eligible");

  MaterializedWeightView bad_k = hc_up_v2;
  bad_k.in_features = 96;
  bad_k.padded_k = 128;
  require(!affine_nax_weight_eligible(bad_k),
          "in_features=96 (not % 64) must be rejected");

  MaterializedWeightView tiny_router = hc_up_rs;
  tiny_router.parent_shape = {256, 128};
  tiny_router.row_count = 256;
  tiny_router.in_features = 128;
  tiny_router.padded_k = 128;
  require(!affine_nax_weight_eligible(tiny_router),
          "Q8/G64 in_features=128 (< 256) must stay off wide BF16 NAX");

  // Verify odd groups=5 (k=320) picks sk=1, while k=2560 keeps sk=8!
  require(affine_nax_split_k(10240u, 320u, 8u) == 1u,
          "k=320 (groups=5) should use sk=1");
  require(affine_nax_split_k(320u, 10240u, 8u) == 8u,
          "k=10240 (groups=160) should keep sk=8");
  require(affine_nax_split_k(2560u, 2560u, 8u) == 8u,
          "k=2560 (groups=40) should keep sk=8");

  // Verify plan_qwen_forward_memory sizes a8_qa for k >= 10240 and hc_inject for 2x slots!
  QwenModelConfig cfg{};
  cfg.is_qwen4_exp = true;
  cfg.hidden_size = 2560;
  cfg.intermediate_size = 640;
  cfg.shared_expert_intermediate_size = 640;
  cfg.vocab_size = 248320;
  cfg.num_hidden_layers = 4;
  cfg.layer_types = {LayerType::linear_attention, LayerType::linear_attention,
                     LayerType::linear_attention, LayerType::full_attention};
  cfg.num_attention_heads = 24;
  cfg.num_key_value_heads = 2;
  cfg.head_dim = 256;
  cfg.has_attn_output_gate = true;
  cfg.linear_num_key_heads = 16;
  cfg.linear_num_value_heads = 48;
  cfg.linear_key_head_dim = 128;
  cfg.linear_value_head_dim = 128;
  cfg.linear_conv_kernel_dim = 4;
  cfg.num_experts = 512;
  cfg.num_experts_per_token = 10;
  cfg.hc_count = 4;
  cfg.hc_lowrank = 320;
  cfg.ple_layer_ids = {2};
  cfg.ple_embed_dim = 2560;
  cfg.ngram_size = 3;
  cfg.heads_per_ngram = 8;
  cfg.ple_conv_kernel_size = 4;
  cfg.indexer_budget = 2048;
  cfg.indexer_compress_ratio = 4;
  cfg.indexer_n_heads = 4;
  cfg.indexer_head_dim = 128;

  const auto plan = plan_qwen_forward_memory(
      cfg, /*max_context=*/4096, /*feature_count=*/0, /*inspect_routes=*/false,
      /*speculative=*/false, /*split_attention=*/false,
      /*position_sampling=*/false, /*exact_attention=*/false,
      /*inspect_tensors=*/false, /*feature_ring_rows=*/0,
      /*workspace_rows=*/256, /*affine4_kv=*/true, /*kv_pool_pages=*/0,
      /*flash_nax_prefill=*/false, /*enable_w4a8_workspace=*/true);

  auto find_buf = [&](std::string_view name) -> uint64_t {
    for (const auto &b : plan.buffers)
      if (b.name == name)
        return b.bytes;
    throw std::runtime_error("missing buffer in plan: " + std::string(name));
  };
  const uint64_t a8_qa_bytes = find_buf("a8_qa");
  const uint64_t a8_sa_bytes = find_buf("a8_sa");
  const uint64_t hc_inj_bytes = find_buf("hc_inject");
  require(a8_qa_bytes >= 256ULL * 10240ULL,
          "a8_qa too small for hc_down k=10240: " + std::to_string(a8_qa_bytes));
  require(a8_sa_bytes >= 256ULL * (10240ULL / 64ULL) * 4ULL,
          "a8_sa too small for hc_down k=10240");
  require(hc_inj_bytes >= 256ULL * 4ULL * 2ULL * 2ULL,
          "hc_inject too small for 2x ping-pong slots");
  std::cout << "[PASS] NAX k=320 eligibility (sk=1) & W4A8/HC memory plan (a8_qa="
            << a8_qa_bytes << " B, hc_inject=" << hc_inj_bytes << " B)\n";
}

void test_ple_mmap_vs_pread(const std::filesystem::path &fixture_dir) {
  auto artifact = ArtifactModel::open(fixture_dir / "model.miv", true);
  auto cfg = load_qwen_model_config(fixture_dir / "source/config.json");
  reconcile_qwen_config_with_artifact(cfg, artifact);
  auto catalog = build_qwen_layer_catalog(artifact, cfg, 64);
  std::string layer_prefix;
  for (const auto &layer : catalog.layers()) {
    if (layer.ple) {
      layer_prefix = layer.prefix;
      break;
    }
  }
  require(!layer_prefix.empty(), "expected PLE layer in qwen4 fixture");

  ::unsetenv("OMLX_M5_PLE_DISABLE_MMAP");
  PleNgramTable mmap_table(artifact, cfg, layer_prefix);
  require(mmap_table.is_mmap_active(),
          "expected PleNgramTable true mmap to be active by default");

  const std::array<uint32_t, 12> tokens{9, 11, 7, 12, 19, 11, 23, 8, 15, 13, 6, 7};
  std::vector<uint32_t> hist_mmap, hist_pread;
  const auto rows_mmap = mmap_table.indices(tokens, hist_mmap);
  mmap_table.advise_rows(rows_mmap);
  const auto packed_mmap = mmap_table.read_rows(rows_mmap);
  require(mmap_table.rows_read() == rows_mmap.size(),
          "unexpected rows_read count in mmap mode");

  ::setenv("OMLX_M5_PLE_DISABLE_MMAP", "1", 1);
  PleNgramTable pread_table(artifact, cfg, layer_prefix);
  ::unsetenv("OMLX_M5_PLE_DISABLE_MMAP");
  require(!pread_table.is_mmap_active(),
          "expected OMLX_M5_PLE_DISABLE_MMAP=1 to disable mmap");

  const auto rows_pread = pread_table.indices(tokens, hist_pread);
  require(rows_mmap == rows_pread && hist_mmap == hist_pread,
          "PLE hash indices mismatch between mmap and pread tables");
  pread_table.advise_rows(rows_pread);
  const auto packed_pread = pread_table.read_rows(rows_pread);
  require(packed_mmap.codes == packed_pread.codes,
          "PLE mmap vs pread codes mismatch");
  require(packed_mmap.scales == packed_pread.scales,
          "PLE mmap vs pread scales mismatch");
  require(packed_mmap.biases == packed_pread.biases,
          "PLE mmap vs pread biases mismatch");
  std::cout << "[PASS] PleNgramTable true mmap + MADV_WILLNEED == pread fallback ("
            << rows_mmap.size() << " rows, " << mmap_table.shards.size()
            << " shards, 0-byte diff)\n";
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      require(argc == 2 || argc == 3,
              "expected qwen_forward metallib path [optional qwen4 fixture dir]");
      test_nax_eligibility_and_memory_plan();
      MetalTest metal(argv[1]);
      test_hc_fused_t80_t640(metal);
      test_widened_norms(metal);
      test_ple_single_dispatch_lookup(metal);
      test_ple_fused_post_proj(metal);
      if (argc == 3)
        test_ple_mmap_vs_pread(argv[2]);
      std::cout << "ALL HC+PLE OPT TESTS PASSED\n";
      return 0;
    } catch (const std::exception &e) {
      std::cerr << "FAIL: " << e.what() << '\n';
      return 1;
    }
  }
}
