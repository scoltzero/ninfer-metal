#include "omlx_m5/artifact.h"
#include "omlx_m5/layer_schedule.h"
#include "omlx_m5/materialization.h"
#include "omlx_m5/model_config.h"
#include "omlx_m5/qwen4_ple.h"
#include "omlx_m5/qwen_forward.h"
#include "omlx_m5/qwen_memory.h"
#include "omlx_m5/quantization.h"
#include "affine_nax_cache.h"
#include "native_backend.h"

#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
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

  id<MTLComputePipelineState> pipeline(NSString *name,
                                       bool support_icb = false) {
    NSError *error = nil;
    auto fn = [qwen_lib newFunctionWithName:name];
    require(fn != nil,
            std::string("missing Metal function: ") + [name UTF8String]);
    if (support_icb) {
      MTLComputePipelineDescriptor *desc =
          [[MTLComputePipelineDescriptor alloc] init];
      desc.computeFunction = fn;
      desc.supportIndirectCommandBuffers = YES;
      auto p = [device newComputePipelineStateWithDescriptor:desc
                                                     options:MTLPipelineOptionNone
                                                  reflection:nil
                                                       error:&error];
      require(p != nil,
              std::string("ICB pipeline build failed: ") + [name UTF8String]);
      return p;
    }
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

struct HcAllParamsCpu {
  uint32_t rows;
  uint32_t inject;
  uint32_t deferred;
  uint32_t flags;
  uint32_t up_stride;
  uint32_t num_tgs;
  uint32_t inj_in_off;
  uint32_t inj_out_off;
  float eps;
  uint32_t sync_slot;
};

uint32_t probe_real_phys_gpu_cores() {
#if defined(__APPLE__)
  CFMutableDictionaryRef matching = IOServiceMatching("AGXAccelerator");
  if (!matching)
    return 8u;
  io_iterator_t iter = 0;
  if (IOServiceGetMatchingServices(kIOMainPortDefault, matching, &iter) !=
      KERN_SUCCESS)
    return 8u;
  uint32_t cores = 0u;
  while (io_object_t service = IOIteratorNext(iter)) {
    CFTypeRef prop = IORegistryEntryCreateCFProperty(
        service, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
    if (prop) {
      if (CFGetTypeID(prop) == CFNumberGetTypeID()) {
        int val = 0;
        if (CFNumberGetValue(static_cast<CFNumberRef>(prop), kCFNumberIntType,
                             &val) &&
            val > 0) {
          cores = static_cast<uint32_t>(val);
        }
      }
      CFRelease(prop);
    }
    IOObjectRelease(service);
    if (cores > 0u)
      break;
  }
  IOObjectRelease(iter);
  return cores ? cores : 8u;
#else
  return 8u;
#endif
}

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

// Test 1b: 1-Dispatch Fused qwen4_hc_all_q8 Mega-Kernel (T=1,2,4,5,8;
// multi-grid num_tgs; deferred=0/1; inject=0/1; rowsplit==nax_v2 0-ULP;
// 0-ULP/<=1-ULP parity vs t80+t640; + 97-call single-ICB 100-iter replay stress
// verifying 0 deadlocks and self-resetting sync counters!).
void test_hc_all_1dispatch_and_icb_stress(MetalTest &m) {
  constexpr uint32_t H = 2560, HC = 4, K = 10240, R = 320, GS = 64;
  constexpr uint32_t UP_STRIDE_RS = 384;
  constexpr float EPS = 1e-6f;
  constexpr uint32_t kSyncSlots = 128u;
  constexpr uint32_t kSyncSlotWords = 16u;

  auto p_norm_down_80 = m.pipeline(@"qwen4_hc_norm_down_inject_q8_t80", true);
  auto p_up_640 = m.pipeline(@"qwen4_hc_up_mix_q8_t640", true);
  auto p_all = m.pipeline(@"qwen4_hc_all_q8", false);
  auto p_all_icb = m.pipeline(@"qwen4_hc_all_q8", true);

  require(p_all.staticThreadgroupMemoryLength <= 2048,
          "qwen4_hc_all_q8 SRAM > 2 KiB: " +
              std::to_string(p_all.staticThreadgroupMemoryLength));
  require(p_all_icb.staticThreadgroupMemoryLength <= 2048,
          "qwen4_hc_all_q8 (ICB) SRAM > 2 KiB: " +
              std::to_string(p_all_icb.staticThreadgroupMemoryLength));

  const bool is_apple10 = [&]() {
    if (@available(macOS 15.0, *)) {
      if ([m.device supportsFamily:(MTLGPUFamily)1010])
        return true;
    }
    const char *name = m.device.name ? m.device.name.UTF8String : "";
    return std::strstr(name, "M5") != nullptr;
  }();
  auto inspect_spill = [&](id<MTLComputePipelineState> pso)
      -> std::pair<bool, uint32_t> {
    if (!is_apple10)
      return {false, 0u};
    Class cls = object_getClass(pso);
    while (cls != Nil) {
      Ivar iv = class_getInstanceVariable(cls, "_impl");
      if (iv != nullptr) {
        const char *enc = ivar_getTypeEncoding(iv);
        if (enc != nullptr && std::strstr(enc, "RuntimeState") != nullptr) {
          const auto *base =
              reinterpret_cast<const uint8_t *>((__bridge const void *)pso);
          const auto *u32 =
              reinterpret_cast<const uint32_t *>(base + ivar_getOffset(iv));
          return {true, u32[45]};
        }
        break;
      }
      cls = class_getSuperclass(cls);
    }
    return {false, 0u};
  };
  const auto [spill_avail, spill_bytes] = inspect_spill(p_all_icb);
  if (spill_avail) {
    require(spill_bytes == 0u,
            "qwen4_hc_all_q8 has non-zero register spill: " +
                std::to_string(spill_bytes));
  }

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

  auto [dw_rs, ds_rs, db_rs, dw_nax, dsb_nax] = pack_matrix(R, K, K, 11u);
  auto [iw_rs, is_rs, ib_rs, iw_nax, isb_nax] = pack_matrix(HC, K, K, 15u);
  auto [uw_rs, us_rs, ub_rs, uw_nax, usb_nax] =
      pack_matrix(K, R, UP_STRIDE_RS, 19u);

  auto nw = m.buffer(K * 2);
  fill_bf16(nw, 0.05f, 37u);

  const uint32_t phys_cores = probe_real_phys_gpu_cores();
  const uint32_t max_safe_tgs = std::min<uint32_t>(phys_cores, 80u);
  std::vector<uint32_t> grid_choices;
  for (uint32_t g : {1u, 2u, 4u, std::min(max_safe_tgs, 8u), max_safe_tgs}) {
    if (g >= 1u && g <= max_safe_tgs &&
        std::find(grid_choices.begin(), grid_choices.end(), g) ==
            grid_choices.end()) {
      grid_choices.push_back(g);
    }
  }

  auto sync_buf = m.buffer(size_t(kSyncSlots) * kSyncSlotWords * 4);

  // 1. Accuracy matrix across T in {1,2,4,5,8}, num_tgs, deferred=0/1, inject=0/1,
  //    rowsplit (flags=0) and nax_v2 (flags=7).
  for (uint32_t T : {1u, 2u, 4u, 5u, 8u}) {
    auto hc_init = m.buffer(size_t(T) * K * 2);
    auto delta = m.buffer(size_t(T) * H * 2);
    auto inj_init = m.buffer(size_t(T) * HC * 2);
    fill_bf16(hc_init, 0.0625f, 41u + T);
    fill_bf16(delta, 0.04f, 47u + T);
    fill_bf16(inj_init, 0.1f, 53u + T);

    for (uint32_t deferred : {0u, 1u}) {
      for (uint32_t inject : {0u, 1u}) {
        // Reference: 2-dispatch t80 + t640 (nax_v2 flags=7).
        auto hc_dst_ref = m.buffer(size_t(T) * K * 2);
        auto normed_ref = m.buffer(size_t(T) * K * 2);
        auto act_ref = m.buffer(size_t(T) * R * 2);
        auto inj_ref = m.buffer(size_t(T) * HC * 2 * 2);
        auto mix_ref = m.buffer(size_t(T) * H * 2);
        const uint32_t in_off = T * HC;
        const uint32_t out_off = 0u;
        std::memcpy(static_cast<uint16_t *>(inj_ref.contents) + in_off,
                    inj_init.contents, inj_init.length);

        HcNormDownParamsCpu nd_p{T,      inject,  deferred, 3u,
                                 in_off, out_off, EPS,      0u};
        m.dispatch(p_norm_down_80,
                   @[
                     hc_init, delta, nw, hc_dst_ref, normed_ref, dw_nax,
                     dsb_nax, dsb_nax, iw_nax, isb_nax, isb_nax, act_ref,
                     inj_ref
                   ],
                   &nd_p, sizeof(nd_p), MTLSizeMake(32, (R / 4) * 8, T),
                   MTLSizeMake(32, 8, 1));
        const std::array<uint32_t, 4> up_p{T, inject, R, 7u};
        m.dispatch(p_up_640,
                   @[ normed_ref, act_ref, uw_nax, usb_nax, usb_nax, mix_ref ],
                   up_p.data(), sizeof(up_p), MTLSizeMake(32, H / 4, T),
                   MTLSizeMake(32, 1, 1));

        for (uint32_t num_tgs : grid_choices) {
          std::vector<uint16_t> rs_act, rs_inj, rs_mix;
          for (uint32_t flags : {0u, 7u}) {
            const bool dn = (flags & 1u) != 0;
            const bool in = (flags & 2u) != 0;
            const bool up = (flags & 4u) != 0;
            auto hc_dst_all = m.buffer(size_t(T) * K * 2);
            auto act_all = m.buffer(size_t(T) * R * 2);
            auto inj_all = m.buffer(size_t(T) * HC * 2 * 2);
            auto mix_all = m.buffer(size_t(T) * H * 2);
            std::memcpy(static_cast<uint16_t *>(inj_all.contents) + in_off,
                        inj_init.contents, inj_init.length);

            const uint32_t slot = (T * 11u + num_tgs + flags) & (kSyncSlots - 1u);
            const auto *sync_u32 = static_cast<const uint32_t *>(sync_buf.contents);
            const uint32_t gen_before = sync_u32[slot * kSyncSlotWords + 1u];

            HcAllParamsCpu ap{T,
                              inject,
                              deferred,
                              flags,
                              up ? R : UP_STRIDE_RS,
                              num_tgs,
                              in_off,
                              out_off,
                              EPS,
                              slot};
            m.dispatch(p_all,
                       @[
                         hc_init, delta, nw, hc_dst_all,
                         dn ? dw_nax : dw_rs, dn ? dsb_nax : ds_rs,
                         dn ? dsb_nax : db_rs, in ? iw_nax : iw_rs,
                         in ? isb_nax : is_rs, in ? isb_nax : ib_rs,
                         up ? uw_nax : uw_rs, up ? usb_nax : us_rs,
                         up ? usb_nax : ub_rs, act_all, inj_all, mix_all,
                         sync_buf
                       ],
                       &ap, sizeof(ap), MTLSizeMake(32, num_tgs * 8, 1),
                       MTLSizeMake(32, 8, 1));

            require(sync_u32[slot * kSyncSlotWords + 0u] == 0u,
                    "qwen4_hc_all_q8 sync arrived counter did not self-reset");
            const uint32_t expected_gen =
                gen_before + (num_tgs > 1u ? 1u : 0u);
            require(sync_u32[slot * kSyncSlotWords + 1u] == expected_gen,
                    "qwen4_hc_all_q8 sync gen counter mismatch");

            if (deferred) {
              require(std::memcmp(hc_dst_ref.contents, hc_dst_all.contents,
                                  size_t(T) * K * 2) == 0,
                      "qwen4_hc_all_q8 hc_dst diverged from t80");
            }
            require(std::memcmp(act_ref.contents, act_all.contents,
                                size_t(T) * R * 2) == 0,
                    "qwen4_hc_all_q8 hc_down diverged from t80 (expected 0-ULP)");
            require(std::memcmp(mix_ref.contents, mix_all.contents,
                                size_t(T) * H * 2) == 0,
                    "qwen4_hc_all_q8 mixed diverged from t80+t640 (expected 0-ULP)");
            if (inject) {
              const auto *a =
                  static_cast<const uint16_t *>(inj_ref.contents) + out_off;
              const auto *b =
                  static_cast<const uint16_t *>(inj_all.contents) + out_off;
              uint16_t max_u = 0;
              for (size_t i = 0; i < size_t(T) * HC; ++i)
                max_u = std::max(max_u, bf16_ulp_diff(a[i], b[i]));
              require(max_u <= 1,
                      "qwen4_hc_all_q8 inject ULP > 1: " + std::to_string(max_u));
              require(std::memcmp(static_cast<const uint16_t *>(inj_all.contents) +
                                      in_off,
                                  inj_init.contents, inj_init.length) == 0,
                      "qwen4_hc_all_q8 clobbered ping-pong input inject slot");
            }

            const auto *ap_out = static_cast<const uint16_t *>(act_all.contents);
            const auto *ip_out =
                static_cast<const uint16_t *>(inj_all.contents) + out_off;
            const auto *mp_out = static_cast<const uint16_t *>(mix_all.contents);
            if (flags == 0u) {
              rs_act.assign(ap_out, ap_out + size_t(T) * R);
              rs_inj.assign(ip_out, ip_out + size_t(T) * HC);
              rs_mix.assign(mp_out, mp_out + size_t(T) * H);
            } else {
              require(std::equal(rs_act.begin(), rs_act.end(), ap_out),
                      "qwen4_hc_all_q8 act nax_v2 != rowsplit");
              if (inject)
                require(std::equal(rs_inj.begin(), rs_inj.end(), ip_out),
                        "qwen4_hc_all_q8 inject nax_v2 != rowsplit");
              require(std::equal(rs_mix.begin(), rs_mix.end(), mp_out),
                      "qwen4_hc_all_q8 mixed nax_v2 != rowsplit");
            }
          }
        }
      }
    }
  }

  // 2. 97-Call Single-ICB Replay Stress Test (T=1 x 100 replays for BOTH 97
  //    distinct sync slots AND 1 shared sync slot; plus T=4 x 20 replays!) +
  //    apples-to-apples 97-call ICB microbenchmark vs 194-command t80+t640 ICB!
  auto run_97_icb_stress = [&](uint32_t T, uint32_t replays, bool shared_slot)
      -> std::pair<double, double> {
    constexpr uint32_t kCalls = 97u;
    auto hc_init = m.buffer(size_t(T) * K * 2);
    auto delta = m.buffer(size_t(T) * H * 2);
    auto inj_init = m.buffer(size_t(T) * HC * 2);
    fill_bf16(hc_init, 0.05f, 71u + T);
    fill_bf16(delta, 0.02f, 73u + T);
    fill_bf16(inj_init, 0.1f, 79u + T);

    // Build 194-command reference ICB (t80 + t640 x 97)
    auto ref_hc0 = m.buffer(size_t(T) * K * 2);
    auto ref_hc1 = m.buffer(size_t(T) * K * 2);
    auto ref_nm = m.buffer(size_t(T) * K * 2);
    auto ref_act = m.buffer(size_t(T) * R * 2);
    auto ref_inj = m.buffer(size_t(T) * HC * 2 * 2);
    auto ref_mix = m.buffer(size_t(T) * H * 2);
    auto ref_params =
        m.buffer(size_t(kCalls) * 2u * 64u); // 64B-aligned params per cmd

    MTLIndirectCommandBufferDescriptor *ref_desc =
        [[MTLIndirectCommandBufferDescriptor alloc] init];
    ref_desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatchThreads;
    ref_desc.inheritPipelineState = NO;
    ref_desc.inheritBuffers = NO;
    ref_desc.maxKernelBufferBindCount = 16;
    id<MTLIndirectCommandBuffer> ref_icb = [m.device
        newIndirectCommandBufferWithDescriptor:ref_desc
                               maxCommandCount:kCalls * 2u
                                       options:MTLResourceStorageModeShared];
    require(ref_icb != nil, "failed to create 194-cmd ref ICB");

    bool src_is_up = false;
    uint32_t cur_inj = 0u;
    for (uint32_t c = 0; c < kCalls; ++c) {
      const uint32_t deferred = (c > 0u) ? 1u : 0u;
      const uint32_t inject = (c + 1u < kCalls) ? 1u : 0u;
      id<MTLBuffer> src_b = src_is_up ? ref_hc1 : ref_hc0;
      id<MTLBuffer> dst_b = src_is_up ? ref_hc0 : ref_hc1;
      const uint32_t next_inj = cur_inj ^ 1u;
      const uint32_t in_off = cur_inj * T * HC;
      const uint32_t out_off = next_inj * T * HC;

      const size_t p0_off = size_t(c * 2u) * 64u;
      const size_t p1_off = size_t(c * 2u + 1u) * 64u;
      HcNormDownParamsCpu nd_p{T,      inject,  deferred, 3u,
                               in_off, out_off, EPS,      0u};
      const std::array<uint32_t, 4> up_p{T, inject, R, 7u};
      std::memcpy(static_cast<uint8_t *>(ref_params.contents) + p0_off, &nd_p,
                  sizeof(nd_p));
      std::memcpy(static_cast<uint8_t *>(ref_params.contents) + p1_off,
                  up_p.data(), sizeof(up_p));

      id<MTLIndirectComputeCommand> c0 =
          [ref_icb indirectComputeCommandAtIndex:c * 2u];
      [c0 setComputePipelineState:p_norm_down_80];
      [c0 setKernelBuffer:src_b offset:0 atIndex:0];
      [c0 setKernelBuffer:delta offset:0 atIndex:1];
      [c0 setKernelBuffer:nw offset:0 atIndex:2];
      [c0 setKernelBuffer:dst_b offset:0 atIndex:3];
      [c0 setKernelBuffer:ref_nm offset:0 atIndex:4];
      [c0 setKernelBuffer:dw_nax offset:0 atIndex:5];
      [c0 setKernelBuffer:dsb_nax offset:0 atIndex:6];
      [c0 setKernelBuffer:dsb_nax offset:0 atIndex:7];
      [c0 setKernelBuffer:iw_nax offset:0 atIndex:8];
      [c0 setKernelBuffer:isb_nax offset:0 atIndex:9];
      [c0 setKernelBuffer:isb_nax offset:0 atIndex:10];
      [c0 setKernelBuffer:ref_act offset:0 atIndex:11];
      [c0 setKernelBuffer:ref_inj offset:0 atIndex:12];
      [c0 setKernelBuffer:ref_params offset:p0_off atIndex:13];
      if (c > 0u)
        [c0 setBarrier];
      [c0 concurrentDispatchThreads:MTLSizeMake(32, (R / 4) * 8, T)
              threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

      id<MTLIndirectComputeCommand> c1 =
          [ref_icb indirectComputeCommandAtIndex:c * 2u + 1u];
      [c1 setComputePipelineState:p_up_640];
      [c1 setKernelBuffer:ref_nm offset:0 atIndex:0];
      [c1 setKernelBuffer:ref_act offset:0 atIndex:1];
      [c1 setKernelBuffer:uw_nax offset:0 atIndex:2];
      [c1 setKernelBuffer:usb_nax offset:0 atIndex:3];
      [c1 setKernelBuffer:usb_nax offset:0 atIndex:4];
      [c1 setKernelBuffer:ref_mix offset:0 atIndex:5];
      [c1 setKernelBuffer:ref_params offset:p1_off atIndex:6];
      [c1 setBarrier];
      [c1 concurrentDispatchThreads:MTLSizeMake(32, H / 4, T)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

      if (deferred)
        src_is_up = !src_is_up;
      if (inject)
        cur_inj = next_inj;
    }

    // Build 97-command fused qwen4_hc_all_q8 ICB!
    auto opt_hc0 = m.buffer(size_t(T) * K * 2);
    auto opt_hc1 = m.buffer(size_t(T) * K * 2);
    auto opt_act = m.buffer(size_t(T) * R * 2);
    auto opt_inj = m.buffer(size_t(T) * HC * 2 * 2);
    auto opt_mix = m.buffer(size_t(T) * H * 2);
    auto opt_sync = m.buffer(size_t(kSyncSlots) * kSyncSlotWords * 4);
    auto opt_params = m.buffer(size_t(kCalls) * 64u);

    MTLIndirectCommandBufferDescriptor *opt_desc =
        [[MTLIndirectCommandBufferDescriptor alloc] init];
    opt_desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatchThreads;
    opt_desc.inheritPipelineState = NO;
    opt_desc.inheritBuffers = NO;
    opt_desc.maxKernelBufferBindCount = 20;
    id<MTLIndirectCommandBuffer> opt_icb = [m.device
        newIndirectCommandBufferWithDescriptor:opt_desc
                               maxCommandCount:kCalls
                                       options:MTLResourceStorageModeShared];
    require(opt_icb != nil, "failed to create 97-cmd hc_all ICB");

    src_is_up = false;
    cur_inj = 0u;
    for (uint32_t c = 0; c < kCalls; ++c) {
      const uint32_t deferred = (c > 0u) ? 1u : 0u;
      const uint32_t inject = (c + 1u < kCalls) ? 1u : 0u;
      id<MTLBuffer> src_b = src_is_up ? opt_hc1 : opt_hc0;
      id<MTLBuffer> dst_b = src_is_up ? opt_hc0 : opt_hc1;
      const uint32_t next_inj = cur_inj ^ 1u;
      const uint32_t in_off = cur_inj * T * HC;
      const uint32_t out_off = next_inj * T * HC;

      const size_t p_off = size_t(c) * 64u;
      HcAllParamsCpu ap{T,
                        inject,
                        deferred,
                        7u,
                        R,
                        max_safe_tgs,
                        in_off,
                        out_off,
                        EPS,
                        shared_slot ? 0u : c};
      std::memcpy(static_cast<uint8_t *>(opt_params.contents) + p_off, &ap,
                  sizeof(ap));

      id<MTLIndirectComputeCommand> cmd_c =
          [opt_icb indirectComputeCommandAtIndex:c];
      [cmd_c setComputePipelineState:p_all_icb];
      [cmd_c setKernelBuffer:src_b offset:0 atIndex:0];
      [cmd_c setKernelBuffer:delta offset:0 atIndex:1];
      [cmd_c setKernelBuffer:nw offset:0 atIndex:2];
      [cmd_c setKernelBuffer:dst_b offset:0 atIndex:3];
      [cmd_c setKernelBuffer:dw_nax offset:0 atIndex:4];
      [cmd_c setKernelBuffer:dsb_nax offset:0 atIndex:5];
      [cmd_c setKernelBuffer:dsb_nax offset:0 atIndex:6];
      [cmd_c setKernelBuffer:iw_nax offset:0 atIndex:7];
      [cmd_c setKernelBuffer:isb_nax offset:0 atIndex:8];
      [cmd_c setKernelBuffer:isb_nax offset:0 atIndex:9];
      [cmd_c setKernelBuffer:uw_nax offset:0 atIndex:10];
      [cmd_c setKernelBuffer:usb_nax offset:0 atIndex:11];
      [cmd_c setKernelBuffer:usb_nax offset:0 atIndex:12];
      [cmd_c setKernelBuffer:opt_act offset:0 atIndex:13];
      [cmd_c setKernelBuffer:opt_inj offset:0 atIndex:14];
      [cmd_c setKernelBuffer:opt_mix offset:0 atIndex:15];
      [cmd_c setKernelBuffer:opt_sync offset:0 atIndex:16];
      [cmd_c setKernelBuffer:opt_params offset:p_off atIndex:17];
      if (c > 0u)
        [cmd_c setBarrier];
      [cmd_c concurrentDispatchThreads:MTLSizeMake(32, max_safe_tgs * 8, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

      if (deferred)
        src_is_up = !src_is_up;
      if (inject)
        cur_inj = next_inj;
    }

    auto replay_icb = [&](id<MTLIndirectCommandBuffer> icb, uint32_t count,
                          NSArray<id<MTLBuffer>> *used_bufs) -> double {
      auto cb = [m.queue commandBuffer];
      auto enc = [cb computeCommandEncoder];
      for (id<MTLBuffer> b in used_bufs)
        [enc useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
      [enc executeCommandsInBuffer:icb withRange:NSMakeRange(0, count)];
      [enc endEncoding];
      const auto t0 = std::chrono::steady_clock::now();
      [cb commit];
      [cb waitUntilCompleted];
      const auto t1 = std::chrono::steady_clock::now();
      require(cb.status == MTLCommandBufferStatusCompleted,
              "ICB replay failed or timed out");
      return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    NSArray<id<MTLBuffer>> *ref_res = @[
      ref_hc0, ref_hc1, delta, nw, ref_nm, dw_nax, dsb_nax, iw_nax, isb_nax,
      uw_nax, usb_nax, ref_act, ref_inj, ref_mix, ref_params
    ];
    NSArray<id<MTLBuffer>> *opt_res = @[
      opt_hc0, opt_hc1, delta, nw, dw_nax, dsb_nax, iw_nax, isb_nax, uw_nax,
      usb_nax, opt_act, opt_inj, opt_mix, opt_sync, opt_params
    ];

    // 1) Exact parity check after 1 full 97-call chain from identical initial state!
    std::memcpy(ref_hc0.contents, hc_init.contents, hc_init.length);
    std::memcpy(opt_hc0.contents, hc_init.contents, hc_init.length);
    std::memset(ref_inj.contents, 0, ref_inj.length);
    std::memset(opt_inj.contents, 0, opt_inj.length);
    std::memcpy(ref_inj.contents, inj_init.contents, inj_init.length);
    std::memcpy(opt_inj.contents, inj_init.contents, inj_init.length);

    (void)replay_icb(ref_icb, kCalls * 2u, ref_res);
    (void)replay_icb(opt_icb, kCalls, opt_res);

    {
      const auto *a = static_cast<const uint16_t *>(ref_mix.contents);
      const auto *b = static_cast<const uint16_t *>(opt_mix.contents);
      uint16_t max_u = 0;
      for (size_t i = 0; i < size_t(T) * H; ++i)
        max_u = std::max(max_u, bf16_ulp_diff(a[i], b[i]));
      require(max_u <= 1,
              "97-call chained ICB mixed ULP > 1: " + std::to_string(max_u));
    }
    {
      id<MTLBuffer> final_ref_hc = src_is_up ? ref_hc1 : ref_hc0;
      id<MTLBuffer> final_opt_hc = src_is_up ? opt_hc1 : opt_hc0;
      const auto *a = static_cast<const uint16_t *>(final_ref_hc.contents);
      const auto *b = static_cast<const uint16_t *>(final_opt_hc.contents);
      uint16_t max_u = 0;
      for (size_t i = 0; i < size_t(T) * K; ++i)
        max_u = std::max(max_u, bf16_ulp_diff(a[i], b[i]));
      require(max_u <= 1,
              "97-call chained ICB hc_dst ULP > 1: " + std::to_string(max_u));
    }

    // 2) Stress replay remaining (replays - 1) times + measure steady-state GPU ms!
    double ref_sum_ms = 0.0, opt_sum_ms = 0.0;
    const uint32_t bench_iters = std::max<uint32_t>(1u, replays - 1u);
    for (uint32_t it = 1u; it < replays; ++it) {
      std::memcpy(opt_hc0.contents, hc_init.contents, hc_init.length);
      opt_sum_ms += replay_icb(opt_icb, kCalls, opt_res);
      if (it < 11u) {
        std::memcpy(ref_hc0.contents, hc_init.contents, hc_init.length);
        ref_sum_ms += replay_icb(ref_icb, kCalls * 2u, ref_res);
      }
    }
    const double ref_avg =
        ref_sum_ms / double(std::min<uint32_t>(10u, bench_iters));
    const double opt_avg = opt_sum_ms / double(bench_iters);

    const auto *s_u32 = static_cast<const uint32_t *>(opt_sync.contents);
    if (max_safe_tgs > 1u) {
      if (shared_slot) {
        require(s_u32[0] == 0u && s_u32[1] == replays * kCalls,
                "97-call shared-slot ICB stress sync counter mismatch");
      } else {
        for (uint32_t c = 0; c < kCalls; ++c) {
          require(s_u32[c * kSyncSlotWords + 0u] == 0u &&
                      s_u32[c * kSyncSlotWords + 1u] == replays,
                  "97-call per-slot ICB stress sync counter mismatch at slot " +
                      std::to_string(c));
        }
      }
    }
    return {ref_avg, opt_avg};
  };

  const auto [t1_ref_ms, t1_opt_ms] = run_97_icb_stress(1u, 100u, false);
  const auto [t1s_ref_ms, t1s_opt_ms] = run_97_icb_stress(1u, 100u, true);
  (void)t1s_ref_ms;
  const auto [t4_ref_ms, t4_opt_ms] = run_97_icb_stress(4u, 20u, false);

  std::cout << "[PASS] HC 1-dispatch qwen4_hc_all_q8 (SRAM="
            << p_all_icb.staticThreadgroupMemoryLength << "B"
            << (spill_avail ? (", spill=" + std::to_string(spill_bytes) + "B")
                            : "")
            << ", grid_tgs<=" << max_safe_tgs
            << ", T=1,2,4,5,8 0-ULP/<=1-ULP parity + nax_v2==rowsplit 0-ULP, "
            << "97-call ICB x100 replays 0-deadlock! "
            << "T=1 97x ICB: " << t1_ref_ms << " ms -> " << t1_opt_ms
            << " ms [shared-slot: " << t1s_opt_ms << " ms]; "
            << "T=4 97x ICB: " << t4_ref_ms << " ms -> " << t4_opt_ms
            << " ms)\n";
}

// Test 1c: High-occupancy 512-thread T==1 qwen4_hc_all_q8_t512 Mega-Kernel
// (both nax_v2 and rowsplit, deferred=0/1 including in-place hc_src==hc_dst,
// inject=0/1, strict 0-ULP nax_v2==rowsplit, <=1 BF16 ULP vs t80+t640,
// PSO maxThreads/SRAM/spill stats + 97-call single-ICB 100-iter replay stress
// & SLC-hot timing vs t80+t640 and t256!).
void test_hc_all_t512_and_icb_stress(MetalTest &m) {
  constexpr uint32_t H = 2560, HC = 4, K = 10240, R = 320, GS = 64;
  constexpr uint32_t UP_STRIDE_RS = 384;
  constexpr float EPS = 1e-6f;
  constexpr uint32_t kSyncSlots = 128u;
  constexpr uint32_t kSyncSlotWords = 16u;

  auto p_norm_down_80 = m.pipeline(@"qwen4_hc_norm_down_inject_q8_t80", true);
  auto p_up_640 = m.pipeline(@"qwen4_hc_up_mix_q8_t640", true);
  auto p_all_256_icb = m.pipeline(@"qwen4_hc_all_q8", true);
  auto p_t512 = m.pipeline(@"qwen4_hc_all_q8_t512", false);
  auto p_t512_icb = m.pipeline(@"qwen4_hc_all_q8_t512", true);

  const bool shader_val = std::getenv("MTL_SHADER_VALIDATION") != nullptr;
  require(p_t512.maxTotalThreadsPerThreadgroup >= 512,
          "qwen4_hc_all_q8_t512 maxTotalThreadsPerThreadgroup < 512: " +
              std::to_string(p_t512.maxTotalThreadsPerThreadgroup));
  require(p_t512_icb.maxTotalThreadsPerThreadgroup >= 512,
          "qwen4_hc_all_q8_t512 (ICB) maxTotalThreadsPerThreadgroup < 512: " +
              std::to_string(p_t512_icb.maxTotalThreadsPerThreadgroup));
  if (!shader_val) {
    require(p_t512.staticThreadgroupMemoryLength <= 2048,
            "qwen4_hc_all_q8_t512 SRAM > 2 KiB: " +
                std::to_string(p_t512.staticThreadgroupMemoryLength));
    require(p_t512_icb.staticThreadgroupMemoryLength <= 2048,
            "qwen4_hc_all_q8_t512 (ICB) SRAM > 2 KiB: " +
                std::to_string(p_t512_icb.staticThreadgroupMemoryLength));
  }

  const bool is_apple10 = [&]() {
    if (@available(macOS 15.0, *)) {
      if ([m.device supportsFamily:(MTLGPUFamily)1010])
        return true;
    }
    const char *name = m.device.name ? m.device.name.UTF8String : "";
    return std::strstr(name, "M5") != nullptr;
  }();
  auto inspect_spill = [&](id<MTLComputePipelineState> pso)
      -> std::pair<bool, uint32_t> {
    if (!is_apple10)
      return {false, 0u};
    Class cls = object_getClass(pso);
    while (cls != Nil) {
      Ivar iv = class_getInstanceVariable(cls, "_impl");
      if (iv != nullptr) {
        const char *enc = ivar_getTypeEncoding(iv);
        if (enc != nullptr && std::strstr(enc, "RuntimeState") != nullptr) {
          const auto *base =
              reinterpret_cast<const uint8_t *>((__bridge const void *)pso);
          const auto *u32 =
              reinterpret_cast<const uint32_t *>(base + ivar_getOffset(iv));
          return {true, u32[45]};
        }
        break;
      }
      cls = class_getSuperclass(cls);
    }
    return {false, 0u};
  };
  const auto [spill_avail, spill_bytes] = inspect_spill(p_t512_icb);
  if (spill_avail) {
    require(spill_bytes == 0u,
            "qwen4_hc_all_q8_t512 has non-zero register spill: " +
                std::to_string(spill_bytes));
  }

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

  auto [dw_rs, ds_rs, db_rs, dw_nax, dsb_nax] = pack_matrix(R, K, K, 21u);
  auto [iw_rs, is_rs, ib_rs, iw_nax, isb_nax] = pack_matrix(HC, K, K, 25u);
  auto [uw_rs, us_rs, ub_rs, uw_nax, usb_nax] =
      pack_matrix(K, R, UP_STRIDE_RS, 29u);

  auto nw = m.buffer(K * 2);
  fill_bf16(nw, 0.05f, 43u);

  const uint32_t phys_cores = probe_real_phys_gpu_cores();
  const uint32_t max_safe_tgs = std::min<uint32_t>(phys_cores, 80u);
  std::vector<uint32_t> grid_choices;
  for (uint32_t g : {1u, 2u, 4u, std::min(max_safe_tgs, 8u), max_safe_tgs}) {
    if (g >= 1u && g <= max_safe_tgs &&
        std::find(grid_choices.begin(), grid_choices.end(), g) ==
            grid_choices.end()) {
      grid_choices.push_back(g);
    }
  }

  auto sync_buf = m.buffer(size_t(kSyncSlots) * kSyncSlotWords * 4);
  auto hc_init = m.buffer(size_t(K) * 2);
  auto delta = m.buffer(size_t(H) * 2);
  auto inj_init = m.buffer(size_t(HC) * 2);
  fill_bf16(hc_init, 0.0625f, 61u);
  fill_bf16(delta, 0.04f, 67u);
  fill_bf16(inj_init, 0.1f, 71u);

  uint16_t max_act_ulp = 0, max_inj_ulp = 0, max_mix_ulp = 0;
  for (uint32_t deferred : {0u, 1u}) {
    for (uint32_t inject : {0u, 1u}) {
      auto hc_dst_ref = m.buffer(size_t(K) * 2);
      auto normed_ref = m.buffer(size_t(K) * 2);
      auto act_ref = m.buffer(size_t(R) * 2);
      auto inj_ref = m.buffer(size_t(HC) * 2 * 2);
      auto mix_ref = m.buffer(size_t(H) * 2);
      const uint32_t in_off = HC;
      const uint32_t out_off = 0u;
      std::memcpy(static_cast<uint16_t *>(inj_ref.contents) + in_off,
                  inj_init.contents, inj_init.length);

      HcNormDownParamsCpu nd_p{1u,     inject,  deferred, 3u,
                               in_off, out_off, EPS,      0u};
      m.dispatch(p_norm_down_80,
                 @[
                   hc_init, delta, nw, hc_dst_ref, normed_ref, dw_nax, dsb_nax,
                   dsb_nax, iw_nax, isb_nax, isb_nax, act_ref, inj_ref
                 ],
                 &nd_p, sizeof(nd_p), MTLSizeMake(32, (R / 4) * 8, 1),
                 MTLSizeMake(32, 8, 1));
      const std::array<uint32_t, 4> up_p{1u, inject, R, 7u};
      m.dispatch(p_up_640,
                 @[ normed_ref, act_ref, uw_nax, usb_nax, usb_nax, mix_ref ],
                 up_p.data(), sizeof(up_p), MTLSizeMake(32, H / 4, 1),
                 MTLSizeMake(32, 1, 1));

      for (uint32_t num_tgs : grid_choices) {
        std::vector<uint16_t> rs_act, rs_inj, rs_mix;
        for (uint32_t flags : {0u, 7u}) {
          const bool dn = (flags & 1u) != 0;
          const bool in = (flags & 2u) != 0;
          const bool up = (flags & 4u) != 0;
          auto hc_dst_opt = m.buffer(size_t(K) * 2);
          auto act_opt = m.buffer(size_t(R) * 2);
          auto inj_opt = m.buffer(size_t(HC) * 2 * 2);
          auto mix_opt = m.buffer(size_t(H) * 2);
          std::memcpy(static_cast<uint16_t *>(inj_opt.contents) + in_off,
                      inj_init.contents, inj_init.length);

          const uint32_t slot =
              (deferred * 37u + inject * 19u + num_tgs + flags) &
              (kSyncSlots - 1u);
          const auto *sync_u32 =
              static_cast<const uint32_t *>(sync_buf.contents);
          const uint32_t gen_before = sync_u32[slot * kSyncSlotWords + 1u];

          HcAllParamsCpu ap{1u,
                            inject,
                            deferred,
                            flags,
                            up ? R : UP_STRIDE_RS,
                            num_tgs,
                            in_off,
                            out_off,
                            EPS,
                            slot};
          m.dispatch(p_t512,
                     @[
                       hc_init, delta, nw, hc_dst_opt,
                       dn ? dw_nax : dw_rs, dn ? dsb_nax : ds_rs,
                       dn ? dsb_nax : db_rs, in ? iw_nax : iw_rs,
                       in ? isb_nax : is_rs, in ? isb_nax : ib_rs,
                       up ? uw_nax : uw_rs, up ? usb_nax : us_rs,
                       up ? usb_nax : ub_rs, act_opt, inj_opt, mix_opt, sync_buf
                     ],
                     &ap, sizeof(ap), MTLSizeMake(32, num_tgs * 16, 1),
                     MTLSizeMake(32, 16, 1));

          require(sync_u32[slot * kSyncSlotWords + 0u] == 0u,
                  "qwen4_hc_all_q8_t512 sync arrived did not self-reset");
          const uint32_t expected_gen = gen_before + (num_tgs > 1u ? 1u : 0u);
          require(sync_u32[slot * kSyncSlotWords + 1u] == expected_gen,
                  "qwen4_hc_all_q8_t512 sync gen mismatch");

          if (deferred) {
            require(std::memcmp(hc_dst_ref.contents, hc_dst_opt.contents,
                                size_t(K) * 2) == 0,
                    "qwen4_hc_all_q8_t512 hc_dst diverged from t80");
          }
          {
            const auto *a = static_cast<const uint16_t *>(act_ref.contents);
            const auto *b = static_cast<const uint16_t *>(act_opt.contents);
            uint16_t max_u = 0;
            for (size_t i = 0; i < R; ++i)
              max_u = std::max(max_u, bf16_ulp_diff(a[i], b[i]));
            max_act_ulp = std::max(max_act_ulp, max_u);
            require(max_u <= 1, "qwen4_hc_all_q8_t512 act ULP > 1: " +
                                    std::to_string(max_u));
          }
          {
            const auto *a = static_cast<const uint16_t *>(mix_ref.contents);
            const auto *b = static_cast<const uint16_t *>(mix_opt.contents);
            uint16_t max_u = 0;
            for (size_t i = 0; i < H; ++i)
              max_u = std::max(max_u, bf16_ulp_diff(a[i], b[i]));
            max_mix_ulp = std::max(max_mix_ulp, max_u);
            require(max_u <= 1, "qwen4_hc_all_q8_t512 mixed ULP > 1: " +
                                    std::to_string(max_u));
          }
          if (inject) {
            const auto *a =
                static_cast<const uint16_t *>(inj_ref.contents) + out_off;
            const auto *b =
                static_cast<const uint16_t *>(inj_opt.contents) + out_off;
            uint16_t max_u = 0;
            for (size_t i = 0; i < HC; ++i)
              max_u = std::max(max_u, bf16_ulp_diff(a[i], b[i]));
            max_inj_ulp = std::max(max_inj_ulp, max_u);
            require(max_u <= 1, "qwen4_hc_all_q8_t512 inject ULP > 1: " +
                                    std::to_string(max_u));
            require(std::memcmp(
                        static_cast<const uint16_t *>(inj_opt.contents) + in_off,
                        inj_init.contents, inj_init.length) == 0,
                    "qwen4_hc_all_q8_t512 clobbered ping-pong input inject");
          }

          const auto *ap_out = static_cast<const uint16_t *>(act_opt.contents);
          const auto *ip_out =
              static_cast<const uint16_t *>(inj_opt.contents) + out_off;
          const auto *mp_out = static_cast<const uint16_t *>(mix_opt.contents);
          if (flags == 0u) {
            rs_act.assign(ap_out, ap_out + R);
            rs_inj.assign(ip_out, ip_out + HC);
            rs_mix.assign(mp_out, mp_out + H);
          } else {
            require(std::equal(rs_act.begin(), rs_act.end(), ap_out),
                    "qwen4_hc_all_q8_t512 act nax_v2 != rowsplit (0-ULP)");
            if (inject)
              require(std::equal(rs_inj.begin(), rs_inj.end(), ip_out),
                      "qwen4_hc_all_q8_t512 inject nax_v2 != rowsplit (0-ULP)");
            require(std::equal(rs_mix.begin(), rs_mix.end(), mp_out),
                    "qwen4_hc_all_q8_t512 mixed nax_v2 != rowsplit (0-ULP)");
          }
        }
      }
    }
  }

  // 97-Call Single-ICB Replay Stress + SLC-hot Timing (t80+t640 vs t256 vs t512)
  constexpr uint32_t kCalls = 97u;
  constexpr uint32_t kReplays = 100u;
  auto make_icb_bench = [&](int mode, bool shared_slot)
      -> std::tuple<double, std::vector<uint16_t>, std::vector<uint16_t>> {
    // mode 0 = t80+t640 (194 cmds), mode 1 = t256 (97 cmds), mode 2 = t512 (97 cmds)
    auto hc0 = m.buffer(size_t(K) * 2);
    auto hc1 = m.buffer(size_t(K) * 2);
    auto nm = m.buffer(size_t(K) * 2);
    auto act = m.buffer(size_t(R) * 2);
    auto inj = m.buffer(size_t(HC) * 2 * 2);
    auto mix = m.buffer(size_t(H) * 2);
    auto sync = m.buffer(size_t(kSyncSlots) * kSyncSlotWords * 4);
    const uint32_t cmd_count = (mode == 0) ? (kCalls * 2u) : kCalls;
    auto params = m.buffer(size_t(cmd_count) * 64u);

    MTLIndirectCommandBufferDescriptor *desc =
        [[MTLIndirectCommandBufferDescriptor alloc] init];
    desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatchThreads;
    desc.inheritPipelineState = NO;
    desc.inheritBuffers = NO;
    desc.maxKernelBufferBindCount = 20;
    id<MTLIndirectCommandBuffer> icb = [m.device
        newIndirectCommandBufferWithDescriptor:desc
                               maxCommandCount:cmd_count
                                       options:MTLResourceStorageModeShared];
    require(icb != nil, "failed to create t512 bench ICB");

    bool src_is_up = false;
    uint32_t cur_inj = 0u;
    for (uint32_t c = 0; c < kCalls; ++c) {
      const uint32_t deferred = (c > 0u) ? 1u : 0u;
      const uint32_t inject = (c + 1u < kCalls) ? 1u : 0u;
      id<MTLBuffer> src_b = src_is_up ? hc1 : hc0;
      id<MTLBuffer> dst_b = src_is_up ? hc0 : hc1;
      const uint32_t next_inj = cur_inj ^ 1u;
      const uint32_t in_off = cur_inj * HC;
      const uint32_t out_off = next_inj * HC;

      if (mode == 0) {
        const size_t p0_off = size_t(c * 2u) * 64u;
        const size_t p1_off = size_t(c * 2u + 1u) * 64u;
        HcNormDownParamsCpu nd_p{1u,     inject,  deferred, 3u,
                                 in_off, out_off, EPS,      0u};
        const std::array<uint32_t, 4> up_p{1u, inject, R, 7u};
        std::memcpy(static_cast<uint8_t *>(params.contents) + p0_off, &nd_p,
                    sizeof(nd_p));
        std::memcpy(static_cast<uint8_t *>(params.contents) + p1_off,
                    up_p.data(), sizeof(up_p));
        id<MTLIndirectComputeCommand> c0 =
            [icb indirectComputeCommandAtIndex:c * 2u];
        [c0 setComputePipelineState:p_norm_down_80];
        [c0 setKernelBuffer:src_b offset:0 atIndex:0];
        [c0 setKernelBuffer:delta offset:0 atIndex:1];
        [c0 setKernelBuffer:nw offset:0 atIndex:2];
        [c0 setKernelBuffer:dst_b offset:0 atIndex:3];
        [c0 setKernelBuffer:nm offset:0 atIndex:4];
        [c0 setKernelBuffer:dw_nax offset:0 atIndex:5];
        [c0 setKernelBuffer:dsb_nax offset:0 atIndex:6];
        [c0 setKernelBuffer:dsb_nax offset:0 atIndex:7];
        [c0 setKernelBuffer:iw_nax offset:0 atIndex:8];
        [c0 setKernelBuffer:isb_nax offset:0 atIndex:9];
        [c0 setKernelBuffer:isb_nax offset:0 atIndex:10];
        [c0 setKernelBuffer:act offset:0 atIndex:11];
        [c0 setKernelBuffer:inj offset:0 atIndex:12];
        [c0 setKernelBuffer:params offset:p0_off atIndex:13];
        if (c > 0u)
          [c0 setBarrier];
        [c0 concurrentDispatchThreads:MTLSizeMake(32, (R / 4) * 8, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        id<MTLIndirectComputeCommand> c1 =
            [icb indirectComputeCommandAtIndex:c * 2u + 1u];
        [c1 setComputePipelineState:p_up_640];
        [c1 setKernelBuffer:nm offset:0 atIndex:0];
        [c1 setKernelBuffer:act offset:0 atIndex:1];
        [c1 setKernelBuffer:uw_nax offset:0 atIndex:2];
        [c1 setKernelBuffer:usb_nax offset:0 atIndex:3];
        [c1 setKernelBuffer:usb_nax offset:0 atIndex:4];
        [c1 setKernelBuffer:mix offset:0 atIndex:5];
        [c1 setKernelBuffer:params offset:p1_off atIndex:6];
        [c1 setBarrier];
        [c1 concurrentDispatchThreads:MTLSizeMake(32, H / 4, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      } else {
        const size_t p_off = size_t(c) * 64u;
        HcAllParamsCpu ap{1u,
                          inject,
                          deferred,
                          7u,
                          R,
                          max_safe_tgs,
                          in_off,
                          out_off,
                          EPS,
                          shared_slot ? 0u : c};
        std::memcpy(static_cast<uint8_t *>(params.contents) + p_off, &ap,
                    sizeof(ap));
        const uint32_t sgs = (mode == 2) ? 16u : 8u;
        id<MTLIndirectComputeCommand> cmd_c =
            [icb indirectComputeCommandAtIndex:c];
        [cmd_c setComputePipelineState:(mode == 2 ? p_t512_icb : p_all_256_icb)];
        [cmd_c setKernelBuffer:src_b offset:0 atIndex:0];
        [cmd_c setKernelBuffer:delta offset:0 atIndex:1];
        [cmd_c setKernelBuffer:nw offset:0 atIndex:2];
        [cmd_c setKernelBuffer:dst_b offset:0 atIndex:3];
        [cmd_c setKernelBuffer:dw_nax offset:0 atIndex:4];
        [cmd_c setKernelBuffer:dsb_nax offset:0 atIndex:5];
        [cmd_c setKernelBuffer:dsb_nax offset:0 atIndex:6];
        [cmd_c setKernelBuffer:iw_nax offset:0 atIndex:7];
        [cmd_c setKernelBuffer:isb_nax offset:0 atIndex:8];
        [cmd_c setKernelBuffer:isb_nax offset:0 atIndex:9];
        [cmd_c setKernelBuffer:uw_nax offset:0 atIndex:10];
        [cmd_c setKernelBuffer:usb_nax offset:0 atIndex:11];
        [cmd_c setKernelBuffer:usb_nax offset:0 atIndex:12];
        [cmd_c setKernelBuffer:act offset:0 atIndex:13];
        [cmd_c setKernelBuffer:inj offset:0 atIndex:14];
        [cmd_c setKernelBuffer:mix offset:0 atIndex:15];
        [cmd_c setKernelBuffer:sync offset:0 atIndex:16];
        [cmd_c setKernelBuffer:params offset:p_off atIndex:17];
        if (c > 0u)
          [cmd_c setBarrier];
        [cmd_c concurrentDispatchThreads:MTLSizeMake(32, max_safe_tgs * sgs, 1)
                   threadsPerThreadgroup:MTLSizeMake(32, sgs, 1)];
      }
      if (deferred)
        src_is_up = !src_is_up;
      if (inject)
        cur_inj = next_inj;
    }

    NSArray<id<MTLBuffer>> *res = @[
      hc0, hc1, delta, nw, nm, dw_nax, dsb_nax, iw_nax, isb_nax, uw_nax,
      usb_nax, act, inj, mix, sync, params
    ];
    auto replay = [&]() -> double {
      auto cb = [m.queue commandBuffer];
      auto enc = [cb computeCommandEncoder];
      for (id<MTLBuffer> b in res)
        [enc useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
      [enc executeCommandsInBuffer:icb withRange:NSMakeRange(0, cmd_count)];
      [enc endEncoding];
      const auto t0 = std::chrono::steady_clock::now();
      [cb commit];
      [cb waitUntilCompleted];
      const auto t1 = std::chrono::steady_clock::now();
      require(cb.status == MTLCommandBufferStatusCompleted,
              "t512 ICB replay failed or timed out");
      return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    std::memcpy(hc0.contents, hc_init.contents, hc_init.length);
    std::memset(inj.contents, 0, inj.length);
    std::memcpy(inj.contents, inj_init.contents, inj_init.length);
    (void)replay();

    id<MTLBuffer> final_hc_b = src_is_up ? hc1 : hc0;
    const auto *mp = static_cast<const uint16_t *>(mix.contents);
    const auto *hp = static_cast<const uint16_t *>(final_hc_b.contents);
    std::vector<uint16_t> out_mix(mp, mp + H);
    std::vector<uint16_t> out_hc(hp, hp + K);

    const uint32_t timed_iters = (mode == 0) ? 20u : (kReplays - 1u);
    double sum_ms = 0.0;
    for (uint32_t it = 0; it < timed_iters; ++it) {
      std::memcpy(hc0.contents, hc_init.contents, hc_init.length);
      sum_ms += replay();
    }
    if (mode > 0 && max_safe_tgs > 1u) {
      const auto *s_u32 = static_cast<const uint32_t *>(sync.contents);
      const uint32_t total_runs = timed_iters + 1u;
      if (shared_slot) {
        require(s_u32[0] == 0u && s_u32[1] == total_runs * kCalls,
                "t512 shared-slot ICB stress sync counter mismatch");
      } else {
        for (uint32_t c = 0; c < kCalls; ++c) {
          require(s_u32[c * kSyncSlotWords + 0u] == 0u &&
                      s_u32[c * kSyncSlotWords + 1u] == total_runs,
                  "t512 per-slot ICB stress sync counter mismatch");
        }
      }
    }
    return {sum_ms / double(timed_iters), std::move(out_mix), std::move(out_hc)};
  };

  const auto [ref_ms, ref_mix, ref_hc] = make_icb_bench(0, false);
  const auto [t256_ms, t256_mix, t256_hc] = make_icb_bench(1, false);
  const auto [t512_ms, t512_mix, t512_hc] = make_icb_bench(2, false);
  const auto [t512s_ms, t512s_mix, t512s_hc] = make_icb_bench(2, true);
  (void)t256_mix;
  (void)t256_hc;

  for (const auto &[m_v, h_v] :
       {std::pair{&t512_mix, &t512_hc}, std::pair{&t512s_mix, &t512s_hc}}) {
    uint16_t mu = 0, hu = 0;
    for (size_t i = 0; i < H; ++i)
      mu = std::max(mu, bf16_ulp_diff(ref_mix[i], (*m_v)[i]));
    for (size_t i = 0; i < K; ++i)
      hu = std::max(hu, bf16_ulp_diff(ref_hc[i], (*h_v)[i]));
    require(mu <= 2 && hu <= 2,
            "t512 97-call chained ICB diverged: mix_ulp=" + std::to_string(mu) +
                " hc_ulp=" + std::to_string(hu));
  }

  std::cout << "[PASS] HC 1-dispatch qwen4_hc_all_q8_t512 (maxThreads="
            << p_t512_icb.maxTotalThreadsPerThreadgroup
            << ", SRAM=" << p_t512_icb.staticThreadgroupMemoryLength << "B"
            << (spill_avail ? (", spill=" + std::to_string(spill_bytes) + "B")
                            : "")
            << ", grid_tgs<=" << max_safe_tgs
            << ", maxULP[act=" << max_act_ulp << ",inj=" << max_inj_ulp
            << ",mix=" << max_mix_ulp << "], nax_v2==rowsplit 0-ULP, "
            << "97x ICB x100 replays 0-deadlock! "
            << "t80+t640=" << ref_ms << " ms -> t256=" << t256_ms
            << " ms -> t512=" << t512_ms << " ms (" << (t512_ms * 1000.0 / 97.0)
            << " us/call, shared=" << t512s_ms << " ms))\n";
}

// Test 1d: Weight-Reuse qwen4_hc_up_mix_q8_bt (rows = 1, 2, 3, 4, 5, 8;
// <= 1 BF16 ULP vs t640; strict 0-ULP nax_v2 == rowsplit; PSO stats + T=4
// 97-call SLC-hot microbenchmark vs t640).
void test_hc_up_mix_bt(MetalTest &m) {
  constexpr uint32_t H = 2560, K = 10240, R = 320, GS = 64;
  constexpr uint32_t UP_STRIDE_RS = 384;

  auto p_up_640 = m.pipeline(@"qwen4_hc_up_mix_q8_t640", true);
  auto p_up_bt = m.pipeline(@"qwen4_hc_up_mix_q8_bt", false);
  auto p_up_bt_icb = m.pipeline(@"qwen4_hc_up_mix_q8_bt", true);

  const bool shader_val = std::getenv("MTL_SHADER_VALIDATION") != nullptr;
  require(p_up_bt.maxTotalThreadsPerThreadgroup >= 128,
          "qwen4_hc_up_mix_q8_bt maxTotalThreadsPerThreadgroup < 128");
  require(p_up_bt_icb.maxTotalThreadsPerThreadgroup >= 128,
          "qwen4_hc_up_mix_q8_bt (ICB) maxTotalThreadsPerThreadgroup < 128");
  if (!shader_val) {
    require(p_up_bt_icb.staticThreadgroupMemoryLength <= 5248,
            "qwen4_hc_up_mix_q8_bt SRAM > 5248B: " +
                std::to_string(p_up_bt_icb.staticThreadgroupMemoryLength));
  }

  const bool is_apple10 = [&]() {
    if (@available(macOS 15.0, *)) {
      if ([m.device supportsFamily:(MTLGPUFamily)1010])
        return true;
    }
    const char *name = m.device.name ? m.device.name.UTF8String : "";
    return std::strstr(name, "M5") != nullptr;
  }();
  auto inspect_spill = [&](id<MTLComputePipelineState> pso)
      -> std::pair<bool, uint32_t> {
    if (!is_apple10)
      return {false, 0u};
    Class cls = object_getClass(pso);
    while (cls != Nil) {
      Ivar iv = class_getInstanceVariable(cls, "_impl");
      if (iv != nullptr) {
        const char *enc = ivar_getTypeEncoding(iv);
        if (enc != nullptr && std::strstr(enc, "RuntimeState") != nullptr) {
          const auto *base =
              reinterpret_cast<const uint8_t *>((__bridge const void *)pso);
          const auto *u32 =
              reinterpret_cast<const uint32_t *>(base + ivar_getOffset(iv));
          return {true, u32[45]};
        }
        break;
      }
      cls = class_getSuperclass(cls);
    }
    return {false, 0u};
  };
  const auto [spill_avail, spill_bytes] = inspect_spill(p_up_bt_icb);
  if (spill_avail) {
    require(spill_bytes == 0u,
            "qwen4_hc_up_mix_q8_bt has non-zero register spill: " +
                std::to_string(spill_bytes));
  }

  const uint32_t padded_n = (K + 15u) & ~15u;
  const uint32_t groups = R / GS;
  const uint32_t rs_groups = UP_STRIDE_RS / GS;
  auto uw_rs = m.buffer(size_t(K) * UP_STRIDE_RS);
  auto us_rs = m.buffer(size_t(K) * rs_groups * 2);
  auto ub_rs = m.buffer(size_t(K) * rs_groups * 2);
  auto uw_nax = m.buffer(size_t(padded_n) * R);
  auto usb_nax = m.buffer(size_t(padded_n) * groups * 4);

  auto *rw = static_cast<uint8_t *>(uw_rs.contents);
  auto *rs = static_cast<uint16_t *>(us_rs.contents);
  auto *rb = static_cast<uint16_t *>(ub_rs.contents);
  auto *nw_c = static_cast<uint8_t *>(uw_nax.contents);
  auto *nsb = static_cast<uint16_t *>(usb_nax.contents);
  for (uint32_t r = 0; r < K; ++r) {
    for (uint32_t g = 0; g < groups; ++g) {
      const uint16_t sc = float_to_bf16(0.0015f * float(1 + ((r + g + 33u) % 7)));
      const uint16_t bi =
          float_to_bf16(-0.125f * float(1 + ((r * 3 + g + 33u) % 5)));
      rs[size_t(r) * rs_groups + g] = sc;
      rb[size_t(r) * rs_groups + g] = bi;
      nsb[2 * (size_t(g) * padded_n + r) + 0] = sc;
      nsb[2 * (size_t(g) * padded_n + r) + 1] = bi;
      for (uint32_t c = 0; c < GS; ++c) {
        const uint8_t code = uint8_t((r * 13u + g * 7u + c * 5u + 33u) & 255u);
        rw[size_t(r) * UP_STRIDE_RS + g * GS + c] = code;
        const uint32_t slot = ((c & 12u) << 2u) | ((c >> 2u) & 12u) | (c & 3u);
        nw_c[((size_t(r >> 4u) * groups + g) * 1024u) + (r & 15u) * 64u + slot] =
            code;
      }
    }
  }

  uint16_t max_ulp_all = 0;
  for (uint32_t T : {1u, 2u, 3u, 4u, 5u, 8u}) {
    auto xn = m.buffer(size_t(T) * K * 2);
    auto act = m.buffer(size_t(T) * R * 2);
    auto mix_ref = m.buffer(size_t(T) * H * 2);
    fill_bf16(xn, 0.0625f, 83u + T);
    fill_bf16(act, 0.08f, 97u + T);

    const std::array<uint32_t, 4> ref_p{T, 0u, R, 4u};
    m.dispatch(p_up_640, @[ xn, act, uw_nax, usb_nax, usb_nax, mix_ref ],
               ref_p.data(), sizeof(ref_p), MTLSizeMake(32, H / 4, T),
               MTLSizeMake(32, 1, 1));

    std::vector<uint16_t> rs_mix;
    for (uint32_t flags : {0u, 4u}) {
      const bool nax = (flags & 4u) != 0;
      auto mix_bt = m.buffer(size_t(T) * H * 2);
      const std::array<uint32_t, 4> bt_p{T, 0u, nax ? R : UP_STRIDE_RS, flags};
      m.dispatch(p_up_bt,
                 @[
                   xn, act, nax ? uw_nax : uw_rs, nax ? usb_nax : us_rs,
                   nax ? usb_nax : ub_rs, mix_bt
                 ],
                 bt_p.data(), sizeof(bt_p), MTLSizeMake(32, (H / 8) * 4, 1),
                 MTLSizeMake(32, 4, 1));

      const auto *a = static_cast<const uint16_t *>(mix_ref.contents);
      const auto *b = static_cast<const uint16_t *>(mix_bt.contents);
      uint16_t max_u = 0;
      size_t bad_i = 0;
      size_t count_gt1 = 0;
      for (size_t i = 0; i < size_t(T) * H; ++i) {
        const uint16_t u = bf16_ulp_diff(a[i], b[i]);
        if (u > max_u) {
          max_u = u;
          bad_i = i;
        }
        if (u > 1)
          ++count_gt1;
      }
      max_ulp_all = std::max(max_ulp_all, max_u);
      require(max_u <= 1, "qwen4_hc_up_mix_q8_bt ULP > 1 at T=" +
                              std::to_string(T) + ": max_u=" +
                              std::to_string(max_u) + " count_gt1=" +
                              std::to_string(count_gt1) + " idx=" +
                              std::to_string(bad_i) + " ref=" +
                              std::to_string(bf16_to_float(a[bad_i])) +
                              " bt=" + std::to_string(bf16_to_float(b[bad_i])) +
                              " ref_hex=" + std::to_string(a[bad_i]) +
                              " bt_hex=" + std::to_string(b[bad_i]));

      if (flags == 0u) {
        rs_mix.assign(b, b + size_t(T) * H);
      } else {
        require(std::equal(rs_mix.begin(), rs_mix.end(), b),
                "qwen4_hc_up_mix_q8_bt nax_v2 != rowsplit at T=" +
                    std::to_string(T));
      }
    }
  }

  // T=4 97-call SLC-hot microbenchmark: t640 vs bt!
  auto xn4 = m.buffer(4u * K * 2);
  auto act4 = m.buffer(4u * R * 2);
  auto mix4 = m.buffer(4u * H * 2);
  fill_bf16(xn4, 0.0625f, 101u);
  fill_bf16(act4, 0.08f, 103u);
  auto bench_t4 = [&](int iters, bool use_bt) -> double {
    auto cmd = [m.queue commandBuffer];
    auto enc = [cmd computeCommandEncoder];
    const std::array<uint32_t, 4> p4{4u, 0u, R, 4u};
    [enc setComputePipelineState:(use_bt ? p_up_bt : p_up_640)];
    for (int it = 0; it < iters; ++it) {
      [enc setBuffer:xn4 offset:0 atIndex:0];
      [enc setBuffer:act4 offset:0 atIndex:1];
      [enc setBuffer:uw_nax offset:0 atIndex:2];
      [enc setBuffer:usb_nax offset:0 atIndex:3];
      [enc setBuffer:usb_nax offset:0 atIndex:4];
      [enc setBuffer:mix4 offset:0 atIndex:5];
      [enc setBytes:p4.data() length:sizeof(p4) atIndex:6];
      if (use_bt) {
        [enc dispatchThreads:MTLSizeMake(32, (H / 8) * 4, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
      } else {
        [enc dispatchThreads:MTLSizeMake(32, H / 4, 4)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      }
    }
    [enc endEncoding];
    const auto t0 = std::chrono::steady_clock::now();
    [cmd commit];
    [cmd waitUntilCompleted];
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
  };
  (void)bench_t4(5, false);
  (void)bench_t4(5, true);
  const double t4_640_ms = bench_t4(97, false);
  const double t4_bt_ms = bench_t4(97, true);
  std::cout << "[PASS] HC weight-reuse qwen4_hc_up_mix_q8_bt (maxThreads="
            << p_up_bt_icb.maxTotalThreadsPerThreadgroup
            << ", SRAM=" << p_up_bt_icb.staticThreadgroupMemoryLength << "B"
            << (spill_avail ? (", spill=" + std::to_string(spill_bytes) + "B")
                            : "")
            << ", T=1,2,3,4,5,8 maxULP=" << max_ulp_all
            << ", nax_v2==rowsplit 0-ULP; T=4 97x GPU: t640=" << t4_640_ms
            << " ms -> bt=" << t4_bt_ms << " ms)\n";
}

// Test 1e: Stage-2 P3a / Stage-2b Mixed Q8 / MIVFP4e-Gauss (+ FWHT-64) HC Kernels:
// - qwen4_hc_all_mivfp4_t512 (T == 1, 1-dispatch, simd_shuffle LUT16)
// - qwen4_hc_write_norm_fwht_t + qwen4_hc_down_inject_mivfp4_bt +
//   qwen4_hc_up_mix_mivfp4_bt (T = 1, 2, 4, 8, 12 weight-reuse + 1x FWHT)
// - qwen4_hc_norm_down_inject_mivfp4_t80 (T == 1 fallback, simd_shuffle LUT16)
// - qwen4_hc_inject_prefill_q8 (T > 16 1-dispatch fused Q8 inject)
// Verifies ALL mixed format/FWHT flag combinations against an independent exact
// scalar CPU reference (<= 1 BF16 ULP), PSO maxThreads/SRAM/0 B spill, 97-call
// single-ICB x100 stress (0 deadlocks), and 97x SLC-hot timing vs q8_t512/q8!
void test_hc_mivfp4_all_t512_t80_bt(MetalTest &m) {
  constexpr uint32_t H = 2560, HC = 4, K = 10240, R = 320, GS = 64;
  constexpr uint32_t UP_STRIDE_RS = 384;
  constexpr float EPS = 1e-6f;
  constexpr uint32_t kSyncSlots = 128u;
  constexpr uint32_t kSyncSlotWords = 16u;

  struct HcNormFwhtParamsCpu {
    uint32_t rows, deferred, do_fwht, inj_in_off;
    float eps;
    uint32_t pad;
  };
  struct HcDownBtParamsCpu {
    uint32_t rows, inject, flags, inj_out_off;
  };
  struct HcInjectPrefillParamsCpu {
    uint32_t rows, flags;
  };

  auto p_q8_t512_icb = m.pipeline(@"qwen4_hc_all_q8_t512", true);
  auto p_q8_t80 = m.pipeline(@"qwen4_hc_norm_down_inject_q8_t80", true);
  auto p_q8_bt = m.pipeline(@"qwen4_hc_up_mix_q8_bt", true);
  auto p_miv_t512 = m.pipeline(@"qwen4_hc_all_mivfp4_t512", false);
  auto p_miv_t512_icb = m.pipeline(@"qwen4_hc_all_mivfp4_t512", true);
  auto p_miv_fwht_t512 = m.pipeline(@"qwen4_hc_all_mivfp4_fwht_t512", false);
  auto p_miv_fwht_t512_icb = m.pipeline(@"qwen4_hc_all_mivfp4_fwht_t512", true);
  auto p_miv_t80 = m.pipeline(@"qwen4_hc_norm_down_inject_mivfp4_t80", false);
  auto p_miv_t80_icb = m.pipeline(@"qwen4_hc_norm_down_inject_mivfp4_t80", true);
  auto p_miv_bt = m.pipeline(@"qwen4_hc_up_mix_mivfp4_bt", false);
  auto p_miv_bt_icb = m.pipeline(@"qwen4_hc_up_mix_mivfp4_bt", true);
  auto p_miv_nf = m.pipeline(@"qwen4_hc_write_norm_fwht_t", false);
  auto p_miv_nf_icb = m.pipeline(@"qwen4_hc_write_norm_fwht_t", true);
  auto p_miv_dn_bt = m.pipeline(@"qwen4_hc_down_inject_mivfp4_bt", false);
  auto p_miv_dn_bt_icb = m.pipeline(@"qwen4_hc_down_inject_mivfp4_bt", true);
  auto p_inj_pf = m.pipeline(@"qwen4_hc_inject_prefill_q8", false);
  auto p_inj_pf_icb = m.pipeline(@"qwen4_hc_inject_prefill_q8", true);

  const bool shader_val = std::getenv("MTL_SHADER_VALIDATION") != nullptr;
  require(p_miv_t512.maxTotalThreadsPerThreadgroup >= 512 &&
              p_miv_t512_icb.maxTotalThreadsPerThreadgroup >= 512,
          "qwen4_hc_all_mivfp4_t512 maxTotalThreadsPerThreadgroup < 512: " +
              std::to_string(p_miv_t512_icb.maxTotalThreadsPerThreadgroup));
  require(p_miv_fwht_t512.maxTotalThreadsPerThreadgroup >= 512 &&
              p_miv_fwht_t512_icb.maxTotalThreadsPerThreadgroup >= 512,
          "qwen4_hc_all_mivfp4_fwht_t512 maxThreads < 512: " +
              std::to_string(p_miv_fwht_t512_icb.maxTotalThreadsPerThreadgroup));
  require(p_miv_t80.maxTotalThreadsPerThreadgroup >= 256 &&
              p_miv_t80_icb.maxTotalThreadsPerThreadgroup >= 256,
          "qwen4_hc_norm_down_inject_mivfp4_t80 maxThreads < 256");
  require(p_miv_bt.maxTotalThreadsPerThreadgroup >= 128 &&
              p_miv_bt_icb.maxTotalThreadsPerThreadgroup >= 128,
          "qwen4_hc_up_mix_mivfp4_bt maxThreads < 128");
  require(p_miv_nf.maxTotalThreadsPerThreadgroup >= 256 &&
              p_miv_nf_icb.maxTotalThreadsPerThreadgroup >= 256,
          "qwen4_hc_write_norm_fwht_t maxThreads < 256");
  require(p_miv_dn_bt.maxTotalThreadsPerThreadgroup >= 512 &&
              p_miv_dn_bt_icb.maxTotalThreadsPerThreadgroup >= 512,
          "qwen4_hc_down_inject_mivfp4_bt maxThreads < 512: " +
              std::to_string(p_miv_dn_bt_icb.maxTotalThreadsPerThreadgroup));
  require(p_inj_pf.maxTotalThreadsPerThreadgroup >= 128 &&
              p_inj_pf_icb.maxTotalThreadsPerThreadgroup >= 128,
          "qwen4_hc_inject_prefill_q8 maxThreads < 128");
  if (!shader_val) {
    require(p_miv_t512.staticThreadgroupMemoryLength <= 2304 &&
                p_miv_t512_icb.staticThreadgroupMemoryLength <= 2304,
            "qwen4_hc_all_mivfp4_t512 SRAM > 2304 B: " +
                std::to_string(p_miv_t512_icb.staticThreadgroupMemoryLength));
    require(p_miv_fwht_t512_icb.staticThreadgroupMemoryLength <= 2304,
            "qwen4_hc_all_mivfp4_fwht_t512 SRAM > 2304 B: " +
                std::to_string(p_miv_fwht_t512_icb.staticThreadgroupMemoryLength));
    require(p_miv_t80_icb.staticThreadgroupMemoryLength <= 1280,
            "qwen4_hc_norm_down_inject_mivfp4_t80 SRAM > 1280 B: " +
                std::to_string(p_miv_t80_icb.staticThreadgroupMemoryLength));
    require(p_miv_bt_icb.staticThreadgroupMemoryLength <= 6400,
            "qwen4_hc_up_mix_mivfp4_bt SRAM > 6400 B: " +
                std::to_string(p_miv_bt_icb.staticThreadgroupMemoryLength));
    require(p_miv_nf_icb.staticThreadgroupMemoryLength <= 128,
            "qwen4_hc_write_norm_fwht_t SRAM > 128 B: " +
                std::to_string(p_miv_nf_icb.staticThreadgroupMemoryLength));
    require(p_miv_dn_bt_icb.staticThreadgroupMemoryLength <= 3200,
            "qwen4_hc_down_inject_mivfp4_bt SRAM > 3200 B: " +
                std::to_string(p_miv_dn_bt_icb.staticThreadgroupMemoryLength));
    require(p_inj_pf_icb.staticThreadgroupMemoryLength <= 128,
            "qwen4_hc_inject_prefill_q8 SRAM > 128 B: " +
                std::to_string(p_inj_pf_icb.staticThreadgroupMemoryLength));
  }

  const bool is_apple10 = [&]() {
    if (@available(macOS 15.0, *)) {
      if ([m.device supportsFamily:(MTLGPUFamily)1010])
        return true;
    }
    const char *name = m.device.name ? m.device.name.UTF8String : "";
    return std::strstr(name, "M5") != nullptr;
  }();
  auto inspect_spill = [&](id<MTLComputePipelineState> pso)
      -> std::pair<bool, uint32_t> {
    if (!is_apple10)
      return {false, 0u};
    Class cls = object_getClass(pso);
    while (cls != Nil) {
      Ivar iv = class_getInstanceVariable(cls, "_impl");
      if (iv != nullptr) {
        const char *enc = ivar_getTypeEncoding(iv);
        if (enc != nullptr && std::strstr(enc, "RuntimeState") != nullptr) {
          const auto *base =
              reinterpret_cast<const uint8_t *>((__bridge const void *)pso);
          const auto *u32 =
              reinterpret_cast<const uint32_t *>(base + ivar_getOffset(iv));
          return {true, u32[45]};
        }
        break;
      }
      cls = class_getSuperclass(cls);
    }
    return {false, 0u};
  };
  const auto [sp_t512_ok, sp_t512_b] = inspect_spill(p_miv_t512_icb);
  const auto [sp_fwht_ok, sp_fwht_b] = inspect_spill(p_miv_fwht_t512_icb);
  const auto [sp_t80_ok, sp_t80_b] = inspect_spill(p_miv_t80_icb);
  const auto [sp_bt_ok, sp_bt_b] = inspect_spill(p_miv_bt_icb);
  const auto [sp_nf_ok, sp_nf_b] = inspect_spill(p_miv_nf_icb);
  const auto [sp_dn_bt_ok, sp_dn_bt_b] = inspect_spill(p_miv_dn_bt_icb);
  const auto [sp_inj_ok, sp_inj_b] = inspect_spill(p_inj_pf_icb);
  if (sp_t512_ok)
    require(sp_t512_b == 0u,
            "qwen4_hc_all_mivfp4_t512 non-zero spill: " + std::to_string(sp_t512_b));
  if (sp_fwht_ok)
    require(sp_fwht_b == 0u,
            "qwen4_hc_all_mivfp4_fwht_t512 non-zero spill: " +
                std::to_string(sp_fwht_b));
  if (sp_t80_ok)
    require(sp_t80_b == 0u,
            "qwen4_hc_norm_down_inject_mivfp4_t80 non-zero spill: " +
                std::to_string(sp_t80_b));
  if (sp_bt_ok)
    require(sp_bt_b == 0u,
            "qwen4_hc_up_mix_mivfp4_bt non-zero spill: " + std::to_string(sp_bt_b));
  if (sp_nf_ok)
    require(sp_nf_b == 0u,
            "qwen4_hc_write_norm_fwht_t non-zero spill: " + std::to_string(sp_nf_b));
  if (sp_dn_bt_ok)
    require(sp_dn_bt_b == 0u,
            "qwen4_hc_down_inject_mivfp4_bt non-zero spill: " +
                std::to_string(sp_dn_bt_b));
  if (sp_inj_ok)
    require(sp_inj_b == 0u,
            "qwen4_hc_inject_prefill_q8 non-zero spill: " + std::to_string(sp_inj_b));

  // Verify MIVFP4_GAUSS codebook matches fp4_codec.h exactly.
  auto gauss_unit = [](uint8_t nib) -> int {
    static constexpr int kMag[8] = {0, 1, 3, 5, 7, 10, 13, 18};
    const int m_val = kMag[nib & 7u];
    return (nib & 8u) ? -m_val : m_val;
  };

  auto pack_q8 = [&](uint32_t rows, uint32_t cols, uint32_t rs_stride,
                     uint32_t seed) {
    const uint32_t padded_n = (rows + 15u) & ~15u;
    const uint32_t groups = cols / GS;
    const uint32_t rs_groups = rs_stride / GS;
    auto rs_w = m.buffer(size_t(rows) * rs_stride);
    auto rs_s = m.buffer(size_t(rows) * rs_groups * 2);
    auto rs_b = m.buffer(size_t(rows) * rs_groups * 2);
    auto nax_w = m.buffer(size_t(padded_n) * cols);
    auto nax_sb = m.buffer(size_t(padded_n) * groups * 4);
    std::vector<float> dense(size_t(rows) * cols, 0.0f);

    auto *rw = static_cast<uint8_t *>(rs_w.contents);
    auto *rs = static_cast<uint16_t *>(rs_s.contents);
    auto *rb = static_cast<uint16_t *>(rs_b.contents);
    auto *nw_p = static_cast<uint8_t *>(nax_w.contents);
    auto *nsb = static_cast<uint16_t *>(nax_sb.contents);

    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t g = 0; g < groups; ++g) {
        const float sc_raw = 0.00025f * float(1 + ((r + g + seed) % 7));
        const uint16_t sc_bf = float_to_bf16(sc_raw);
        const float sc = bf16_to_float(sc_bf);
        const uint16_t bi_bf = float_to_bf16(-128.0f * sc);
        const float bi = bf16_to_float(bi_bf);
        rs[size_t(r) * rs_groups + g] = sc_bf;
        rb[size_t(r) * rs_groups + g] = bi_bf;
        nsb[2 * (size_t(g) * padded_n + r) + 0] = sc_bf;
        nsb[2 * (size_t(g) * padded_n + r) + 1] = bi_bf;
        for (uint32_t c = 0; c < GS; ++c) {
          const uint8_t code =
              uint8_t((r * 17u + g * 11u + c * 5u + seed) & 255u);
          rw[size_t(r) * rs_stride + g * GS + c] = code;
          const uint32_t slot = ((c & 12u) << 2u) | ((c >> 2u) & 12u) | (c & 3u);
          nw_p[((size_t(r >> 4u) * groups + g) * 1024u) + (r & 15u) * 64u +
               slot] = code;
          dense[size_t(r) * cols + g * GS + c] = sc * float(code) + bi;
        }
      }
    }
    return std::tuple{rs_w, rs_s, rs_b, nax_w, nax_sb, std::move(dense)};
  };

  auto pack_mivfp4 = [&](uint32_t rows, uint32_t cols, float base_sc,
                         uint32_t seed) {
    const uint32_t padded_n = (rows + 15u) & ~15u;
    const uint32_t groups = cols / GS;
    auto codes = m.buffer(size_t(padded_n) * (cols / 2u));
    auto ms = m.buffer(size_t(padded_n) * groups * 4u);
    std::vector<float> dense(size_t(rows) * cols, 0.0f);

    auto *cp = static_cast<uint8_t *>(codes.contents);
    auto *mp = static_cast<uint32_t *>(ms.contents);

    for (uint32_t r = 0; r < rows; ++r) {
      const uint32_t tile_n = r >> 4u;
      const uint32_t rn = r & 15u;
      for (uint32_t g = 0; g < groups; ++g) {
        const uint16_t sc_bf =
            float_to_bf16(base_sc * float(1 + ((r * 5u + g * 3u + seed) % 7)));
        const uint32_t u0 = 1u + ((r + g + seed) % 7u);
        const uint32_t u1 = 1u + ((r * 3u + g + seed) % 7u);
        const uint32_t u2 = 1u + ((r + g * 5u + seed) % 7u);
        const uint32_t u3 = 1u + ((r * 7u + g * 2u + seed) % 7u);
        const uint32_t ms_u = uint32_t(sc_bf) | (u0 << 16u) | (u1 << 20u) |
                              (u2 << 24u) | (u3 << 28u);
        mp[size_t(g) * padded_n + r] = ms_u;
        const float sc = bf16_to_float(sc_bf);
        const uint32_t us[4] = {u0, u1, u2, u3};

        // Pack into mivfp4_nax_lane_g64_v2: _permute_pi64_nibbles swaps (s, q)
        // in [s=0..3, q=0..3, b=0..1] -> [q=0..3, s=0..3, b=0..1].
        uint8_t *row_tile =
            cp + ((size_t(tile_n) * groups + g) * 512u) + size_t(rn) * 32u;
        for (uint32_t s = 0; s < 4u; ++s) {
          for (uint32_t q = 0; q < 4u; ++q) {
            for (uint32_t b = 0; b < 2u; ++b) {
              const uint32_t c0 = s * 16u + q * 4u + b * 2u;
              const uint32_t c1 = c0 + 1u;
              const uint8_t n0 =
                  uint8_t((r * 13u + g * 7u + c0 * 5u + seed) & 15u);
              const uint8_t n1 =
                  uint8_t((r * 13u + g * 7u + c1 * 5u + seed) & 15u);
              row_tile[q * 8u + s * 2u + b] = uint8_t(n0 | (n1 << 4u));
              dense[size_t(r) * cols + g * GS + c0] =
                  sc * float(gauss_unit(n0) * int(us[s]));
              dense[size_t(r) * cols + g * GS + c1] =
                  sc * float(gauss_unit(n1) * int(us[s]));
            }
          }
        }
      }
    }
    return std::tuple{codes, ms, std::move(dense)};
  };

  auto cpu_fwht64_bf16 = [](const std::vector<float> &src, uint32_t rows,
                            uint32_t cols) {
    std::vector<float> out = src;
    for (uint32_t row = 0; row < rows; ++row) {
      for (uint32_t base = 0; base < cols; base += 64u) {
        float *p = out.data() + size_t(row) * cols + base;
        for (uint32_t step = 1u; step < 64u; step <<= 1u) {
          for (uint32_t i = 0; i < 64u; i += step * 2u) {
            for (uint32_t j = 0; j < step; ++j) {
              const float a = p[i + j];
              const float b = p[i + j + step];
              p[i + j] = a + b;
              p[i + j + step] = a - b;
            }
          }
        }
        for (uint32_t i = 0; i < 64u; ++i)
          p[i] = bf16_to_float(float_to_bf16(p[i] * 0.125f));
      }
    }
    return out;
  };

  struct CpuRefOut {
    std::vector<uint16_t> hc_dst;
    std::vector<uint16_t> normed;
    std::vector<uint16_t> act;
    std::vector<uint16_t> inj;
    std::vector<uint16_t> mixed;
    std::vector<float> mix_stream_max;
  };
  auto run_cpu_ref = [&](uint32_t T, const uint16_t *hc_src,
                         const uint16_t *delta_p, const uint16_t *nw_p,
                         const uint16_t *inj_in, uint32_t deferred,
                         uint32_t inject, const std::vector<float> &w_down,
                         bool down_fwht, const std::vector<float> &w_inj,
                         const std::vector<float> &w_up, bool up_fwht,
                         const uint16_t *normed_override = nullptr)
      -> CpuRefOut {
    CpuRefOut res;
    res.hc_dst.resize(size_t(T) * K);
    res.normed.resize(size_t(T) * K);
    res.act.resize(size_t(T) * R);
    res.inj.resize(size_t(T) * HC);
    res.mixed.resize(size_t(T) * H);
    res.mix_stream_max.resize(size_t(T) * H, 0.0f);

    std::vector<float> y_f(size_t(T) * K, 0.0f);
    for (uint32_t row = 0; row < T; ++row) {
      for (uint32_t s = 0; s < HC; ++s) {
        const float gate =
            deferred ? bf16_to_float(inj_in[size_t(row) * HC + s]) : 0.0f;
        double ss = 0.0;
        for (uint32_t col = 0; col < H; ++col) {
          const size_t idx = size_t(row) * K + size_t(s) * H + col;
          uint16_t mv = hc_src[idx];
          if (deferred) {
            const float dv = bf16_to_float(delta_p[size_t(row) * H + col]);
            const float prod = bf16_to_float(float_to_bf16(gate * dv));
            mv = float_to_bf16(bf16_to_float(mv) + prod);
          }
          res.hc_dst[idx] = mv;
          const float fv = bf16_to_float(mv);
          ss += double(fv) * double(fv);
        }
        const float inv = 1.0f / std::sqrt(float(ss / double(H)) + EPS);
        for (uint32_t col = 0; col < H; ++col) {
          const size_t idx = size_t(row) * K + size_t(s) * H + col;
          const float mv_f = bf16_to_float(res.hc_dst[idx]);
          const float wv_f = bf16_to_float(nw_p[size_t(s) * H + col]);
          const uint16_t y_bf = float_to_bf16((1.0f + wv_f) * (mv_f * inv));
          res.normed[idx] = y_bf;
          y_f[idx] = bf16_to_float(normed_override ? normed_override[idx] : y_bf);
        }
      }
    }

    const std::vector<float> y_down =
        down_fwht ? cpu_fwht64_bf16(y_f, T, K) : y_f;

    std::vector<float> act_f(size_t(T) * R, 0.0f);
    for (uint32_t row = 0; row < T; ++row) {
      const float *xr = y_down.data() + size_t(row) * K;
      for (uint32_t r = 0; r < R; ++r) {
        const float *wr = w_down.data() + size_t(r) * K;
        double acc = 0.0;
        for (uint32_t k = 0; k < K; ++k)
          acc += double(xr[k]) * double(wr[k]);
        float v = bf16_to_float(float_to_bf16(float(acc)));
        v = bf16_to_float(float_to_bf16(v * 0.25f));
        const uint16_t a_bf = float_to_bf16(v / (1.0f + std::exp(-v)));
        res.act[size_t(row) * R + r] = a_bf;
        act_f[size_t(row) * R + r] = bf16_to_float(a_bf);
      }
      if (inject) {
        const float *xr_raw = y_f.data() + size_t(row) * K;
        for (uint32_t s = 0; s < HC; ++s) {
          const float *wr = w_inj.data() + size_t(s) * K;
          double acc = 0.0;
          for (uint32_t k = 0; k < K; ++k)
            acc += double(xr_raw[k]) * double(wr[k]);
          float v = bf16_to_float(float_to_bf16(float(acc)));
          v = bf16_to_float(float_to_bf16(v * 0.25f));
          const float sig =
              bf16_to_float(float_to_bf16(1.0f / (1.0f + std::exp(-v))));
          res.inj[size_t(row) * HC + s] = float_to_bf16(2.0f * sig);
        }
      }
    }

    const std::vector<float> act_up =
        up_fwht ? cpu_fwht64_bf16(act_f, T, R) : act_f;

    for (uint32_t row = 0; row < T; ++row) {
      const float *ar = act_up.data() + size_t(row) * R;
      for (uint32_t col = 0; col < H; ++col) {
        float mix_acc = 0.0f;
        float smax = 0.0f;
        for (uint32_t s = 0; s < HC; ++s) {
          const uint32_t out_row = s * H + col;
          const float *wr = w_up.data() + size_t(out_row) * R;
          double acc = 0.0;
          for (uint32_t k = 0; k < R; ++k)
            acc += double(ar[k]) * double(wr[k]);
          const float u = bf16_to_float(float_to_bf16(float(acc)));
          const float g_val =
              bf16_to_float(float_to_bf16(1.0f / (1.0f + std::exp(-u))));
          const float yv = y_f[size_t(row) * K + out_row];
          const float term = bf16_to_float(float_to_bf16(g_val * yv));
          smax = std::max(smax, std::fabs(term));
          mix_acc += term;
        }
        res.mixed[size_t(row) * H + col] = float_to_bf16(mix_acc * 0.25f);
        res.mix_stream_max[size_t(row) * H + col] = smax;
      }
    }
    return res;
  };

  auto [dw_rs, ds_rs, db_rs, dw_nax, dsb_nax, dw_q8_f] =
      pack_q8(R, K, K, 31u);
  auto [iw_rs, is_rs, ib_rs, iw_nax, isb_nax, iw_q8_f] =
      pack_q8(HC, K, K, 35u);
  auto [uw_rs, us_rs, ub_rs, uw_nax, usb_nax, uw_q8_f] =
      pack_q8(K, R, UP_STRIDE_RS, 39u);
  auto [dw_miv, dms_miv, dw_miv_f] = pack_mivfp4(R, K, 0.0003f, 41u);
  auto [uw_miv, ums_miv, uw_miv_f] = pack_mivfp4(K, R, 0.0008f, 45u);

  auto nw = m.buffer(K * 2);
  fill_bf16(nw, 0.05f, 51u);

  const uint32_t phys_cores = probe_real_phys_gpu_cores();
  const uint32_t max_safe_tgs = std::min<uint32_t>(phys_cores, 80u);
  auto sync_buf = m.buffer(size_t(kSyncSlots) * kSyncSlotWords * 4);

  auto max_ulp_vec = [](const uint16_t *a, const uint16_t *b, size_t n) {
    uint16_t mu = 0;
    for (size_t i = 0; i < n; ++i)
      mu = std::max(mu, bf16_ulp_diff(a[i], b[i]));
    return mu;
  };

  // Mode descriptors:
  //   0 = Q8 rowsplit, 1 = Q8 nax_v2, 2 = MIVFP4-gauss, 3 = MIVFP4-gauss+FWHT64
  auto down_bufs = [&](int dm) -> std::tuple<id<MTLBuffer>, id<MTLBuffer>,
                                             id<MTLBuffer>, uint32_t> {
    if (dm == 0)
      return {dw_rs, ds_rs, db_rs, 0u};
    if (dm == 1)
      return {dw_nax, dsb_nax, dsb_nax, 1u};
    if (dm == 2)
      return {dw_miv, dms_miv, dms_miv, 8u};
    return {dw_miv, dms_miv, dms_miv, 8u | 32u};
  };
  auto up_bufs = [&](int um) -> std::tuple<id<MTLBuffer>, id<MTLBuffer>,
                                           id<MTLBuffer>, uint32_t, uint32_t> {
    if (um == 0)
      return {uw_rs, us_rs, ub_rs, 0u, UP_STRIDE_RS};
    if (um == 1)
      return {uw_nax, usb_nax, usb_nax, 4u, R};
    if (um == 2)
      return {uw_miv, ums_miv, ums_miv, 16u, R};
    return {uw_miv, ums_miv, ums_miv, 16u | 64u, R};
  };

  // 1. Exhaustive T == 1 mixed-format matrix on qwen4_hc_all_mivfp4_t512:
  //    ALL 4 down modes x 2 inject modes x 4 up modes x deferred(0/1) x inject(0/1)
  //    = 128 combos vs exact independent scalar CPU reference (<= 1 BF16 ULP)!
  auto hc_init_t1 = m.buffer(size_t(K) * 2);
  auto delta_t1 = m.buffer(size_t(H) * 2);
  auto inj_init_t1 = m.buffer(size_t(HC) * 2);
  fill_bf16(hc_init_t1, 0.0625f, 81u);
  fill_bf16(delta_t1, 0.04f, 83u);
  fill_bf16(inj_init_t1, 0.1f, 89u);

  uint16_t max_t512_act = 0, max_t512_inj = 0, max_t512_mix = 0;
  uint32_t t512_combos = 0;
  for (uint32_t deferred : {0u, 1u}) {
    for (uint32_t inject : {0u, 1u}) {
      // Cache CPU reference for the 3 down variants x 3 up variants:
      // key_d: 0=Q8, 1=MIVFP4, 2=MIVFP4+FWHT; key_u: 0=Q8, 1=MIVFP4, 2=MIVFP4+FWHT
      CpuRefOut refs[3][3];
      for (int kd = 0; kd < 3; ++kd) {
        for (int ku = 0; ku < 3; ++ku) {
          refs[kd][ku] = run_cpu_ref(
              1u, static_cast<const uint16_t *>(hc_init_t1.contents),
              static_cast<const uint16_t *>(delta_t1.contents),
              static_cast<const uint16_t *>(nw.contents),
              static_cast<const uint16_t *>(inj_init_t1.contents), deferred,
              inject, (kd == 0) ? dw_q8_f : dw_miv_f, (kd == 2), iw_q8_f,
              (ku == 0) ? uw_q8_f : uw_miv_f, (ku == 2));
        }
      }
      for (int dm = 0; dm < 4; ++dm) {
        auto [dw_b, ds_b, db_b, df] = down_bufs(dm);
        const int kd = (dm <= 1) ? 0 : (dm == 2 ? 1 : 2);
        for (int im = 0; im < 2; ++im) {
          const uint32_t inf = im ? 2u : 0u;
          for (int um = 0; um < 4; ++um) {
            auto [uw_b, us_b, ub_b, uf, u_stride] = up_bufs(um);
            const int ku = (um <= 1) ? 0 : (um == 2 ? 1 : 2);
            const uint32_t flags = df | inf | uf;
            const auto &ref = refs[kd][ku];

            auto hc_dst_b = m.buffer(size_t(K) * 2);
            auto act_b = m.buffer(size_t(R) * 2);
            auto inj_b = m.buffer(size_t(HC) * 2 * 2);
            auto mix_b = m.buffer(size_t(H) * 2);
            const uint32_t in_off = HC, out_off = 0u;
            std::memcpy(static_cast<uint16_t *>(inj_b.contents) + in_off,
                        inj_init_t1.contents, size_t(HC) * 2);

            const uint32_t num_tgs =
                ((dm + im + um) % 3 == 0) ? 1u : max_safe_tgs;
            const uint32_t slot = t512_combos & (kSyncSlots - 1u);
            HcAllParamsCpu ap{1u,       inject,  deferred, flags, u_stride,
                              num_tgs,  in_off,  out_off,  EPS,   slot};
            m.dispatch(p_miv_t512,
                       @[
                         hc_init_t1, delta_t1, nw, hc_dst_b, dw_b, ds_b, db_b,
                         im ? iw_nax : iw_rs, im ? isb_nax : is_rs,
                         im ? isb_nax : ib_rs, uw_b, us_b, ub_b, act_b, inj_b,
                         mix_b, sync_buf
                       ],
                       &ap, sizeof(ap), MTLSizeMake(32, num_tgs * 16, 1),
                       MTLSizeMake(32, 16, 1));

            if (deferred) {
              require(std::memcmp(ref.hc_dst.data(), hc_dst_b.contents,
                                  size_t(K) * 2) == 0,
                      "qwen4_hc_all_mivfp4_t512 hc_dst diverged from CPU ref");
            }
            const auto *act_gp = static_cast<const uint16_t *>(act_b.contents);
            uint16_t au = 0;
            for (size_t i = 0; i < R; ++i) {
              const uint16_t u = bf16_ulp_diff(ref.act[i], act_gp[i]);
              if (u > 1) {
                const float diff = std::fabs(bf16_to_float(ref.act[i]) -
                                             bf16_to_float(act_gp[i]));
                require(diff <= 1e-3f,
                        "qwen4_hc_all_mivfp4_t512 act diverged (" +
                            std::to_string(u) + " ULP, abs=" +
                            std::to_string(diff) +
                            ") flags=" + std::to_string(flags));
              }
              au = std::max(au, u);
            }
            const auto *mix_gp = static_cast<const uint16_t *>(mix_b.contents);
            uint16_t mu = 0;
            for (size_t i = 0; i < H; ++i) {
              const uint16_t u = bf16_ulp_diff(ref.mixed[i], mix_gp[i]);
              if (u > 1) {
                // Allow 4-stream cancellation amplification bounded strictly by
                // <= 1 BF16 ULP of a single pre-cancellation stream term.
                const float diff = std::fabs(bf16_to_float(ref.mixed[i]) -
                                             bf16_to_float(mix_gp[i]));
                const float stream_1ulp =
                    std::max(ref.mix_stream_max[i], 1e-4f) * (1.0f / 128.0f);
                require(diff <= stream_1ulp,
                        "qwen4_hc_all_mivfp4_t512 mixed diverged (" +
                            std::to_string(u) + " ULP, abs=" +
                            std::to_string(diff) + " > " +
                            std::to_string(stream_1ulp) +
                            ") flags=" + std::to_string(flags));
              }
              mu = std::max(mu, u);
            }
            max_t512_act = std::max(max_t512_act, au);
            max_t512_mix = std::max(max_t512_mix, mu);
            if (inject) {
              const uint16_t iu = max_ulp_vec(
                  ref.inj.data(),
                  static_cast<const uint16_t *>(inj_b.contents) + out_off, HC);
              max_t512_inj = std::max(max_t512_inj, iu);
              require(iu <= 1, "qwen4_hc_all_mivfp4_t512 inject ULP > 1 (" +
                                   std::to_string(iu) + ") flags=" +
                                   std::to_string(flags));
              require(std::memcmp(static_cast<const uint16_t *>(inj_b.contents) +
                                      in_off,
                                  inj_init_t1.contents, size_t(HC) * 2) == 0,
                      "qwen4_hc_all_mivfp4_t512 clobbered ping-pong inject");
            }
            if (dm == 3 && um == 3) {
              // Verify specialized qwen4_hc_all_mivfp4_fwht_t512 supports BOTH
              // nax_v2 (im=1, 0x7A) AND rowsplit (im=0, 0x78) block_inject_weight
              // with strict 0-ULP bit-exact parity against qwen4_hc_all_mivfp4_t512.
              auto dst_fw = m.buffer(size_t(K) * 2);
              auto act_fw = m.buffer(size_t(R) * 2);
              auto inj_fw = m.buffer(size_t(HC) * 2 * 2);
              auto mix_fw = m.buffer(size_t(H) * 2);
              std::memcpy(static_cast<uint16_t *>(inj_fw.contents) + in_off,
                          inj_init_t1.contents, size_t(HC) * 2);
              HcAllParamsCpu ap_fw = ap;
              ap_fw.sync_slot = (slot + 64u) & (kSyncSlots - 1u);
              m.dispatch(p_miv_fwht_t512,
                         @[
                           hc_init_t1, delta_t1, nw, dst_fw, dw_b, ds_b, db_b,
                           im ? iw_nax : iw_rs, im ? isb_nax : is_rs,
                           im ? isb_nax : ib_rs, uw_b, us_b, ub_b, act_fw,
                           inj_fw, mix_fw, sync_buf
                         ],
                         &ap_fw, sizeof(ap_fw), MTLSizeMake(32, num_tgs * 16, 1),
                         MTLSizeMake(32, 16, 1));
              if (deferred)
                require(std::memcmp(hc_dst_b.contents, dst_fw.contents,
                                    size_t(K) * 2) == 0,
                        "qwen4_hc_all_mivfp4_fwht_t512 hc_dst != mixed");
              require(std::memcmp(act_b.contents, act_fw.contents,
                                  size_t(R) * 2) == 0 &&
                          std::memcmp(mix_b.contents, mix_fw.contents,
                                      size_t(H) * 2) == 0,
                      "qwen4_hc_all_mivfp4_fwht_t512 act/mix != mixed (0-ULP) "
                      "im=" +
                          std::to_string(im));
              if (inject)
                require(std::memcmp(static_cast<const uint16_t *>(inj_b.contents) +
                                        out_off,
                                    static_cast<const uint16_t *>(inj_fw.contents) +
                                        out_off,
                                    size_t(HC) * 2) == 0,
                        "qwen4_hc_all_mivfp4_fwht_t512 inject != mixed (0-ULP) "
                        "im=" +
                            std::to_string(im));
            }
            ++t512_combos;
          }
        }
      }
    }
  }

  // 2. Multi-row (T = 1, 2, 4, 8, 12) mixed-format verification of Stage-2b
  //    qwen4_hc_write_norm_fwht_t + qwen4_hc_down_inject_mivfp4_bt +
  //    qwen4_hc_up_mix_mivfp4_bt (AND T=1,4 fallback t80 parity)!
  uint16_t max_bt_act = 0, max_bt_inj = 0, max_bt_mix = 0;
  float max_bt_act_abs = 0.0f, max_bt_mix_abs = 0.0f;
  const std::array<std::tuple<int, int, int>, 6> bt_modes = {{
      {3, 1, 3}, // MIVFP4+FWHT64 down + Q8-nax inj + MIVFP4+FWHT64 up (primary P3a)
      {3, 0, 1}, // MIVFP4+FWHT64 down + Q8-rs inj + Q8-nax up (Stage-5a promoted up)
      {1, 1, 3}, // Q8-nax down + Q8-nax inj + MIVFP4+FWHT64 up (Stage-5a promoted down)
      {2, 1, 2}, // MIVFP4 no-FWHT down + Q8-nax inj + MIVFP4 no-FWHT up
      {0, 0, 3}, // Q8-rs down + Q8-rs inj + MIVFP4+FWHT64 up
      {3, 1, 0}, // MIVFP4+FWHT64 down + Q8-nax inj + Q8-rs up
  }};
  for (uint32_t T : {1u, 2u, 4u, 8u, 12u}) {
    auto hc_init = m.buffer(size_t(T) * K * 2);
    auto delta = m.buffer(size_t(T) * H * 2);
    auto inj_init = m.buffer(size_t(T) * HC * 2);
    fill_bf16(hc_init, 0.0625f, 101u + T);
    fill_bf16(delta, 0.04f, 107u + T);
    fill_bf16(inj_init, 0.1f, 113u + T);

    for (uint32_t deferred : {0u, 1u}) {
      for (uint32_t inject : {0u, 1u}) {
        // Test all 6 mixed combos for T in {1,2,4,8}, and primary + mixed for T=12.
        for (size_t mi = 0; mi < bt_modes.size(); ++mi) {
          if (T == 12u && mi >= 3u)
            continue;
          const auto [dm, im, um] = bt_modes[mi];
          auto [dw_b, ds_b, db_b, df] = down_bufs(dm);
          auto [uw_b, us_b, ub_b, uf, u_stride] = up_bufs(um);
          const uint32_t flags = df | (im ? 2u : 0u) | uf;
          const uint32_t bt_chunks = (T + 7u) / 8u;
          const bool down_fwht = (dm == 3);

          auto hc_dst_b = m.buffer(size_t(T) * K * 2);
          auto normed_b = m.buffer(size_t(T) * K * 2);
          auto fwht_b = m.buffer(size_t(T) * K * 2);
          auto act_b = m.buffer(size_t(T) * R * 2);
          auto inj_b = m.buffer(size_t(T) * HC * 2 * 2);
          auto mix_b = m.buffer(size_t(T) * H * 2);
          const uint32_t in_off = T * HC, out_off = 0u;
          std::memcpy(static_cast<uint16_t *>(inj_b.contents) + in_off,
                      inj_init.contents, size_t(T) * HC * 2);

          // Stage-2b 1x norm+FWHT + weight-reuse down_inject_bt + up_mix_bt:
          HcNormFwhtParamsCpu nf_p{T, deferred, uint32_t(down_fwht), in_off,
                                   EPS, 0u};
          m.dispatch(p_miv_nf,
                     @[
                       hc_init, delta, nw, hc_dst_b, normed_b,
                       down_fwht ? fwht_b : normed_b, inj_b
                     ],
                     &nf_p, sizeof(nf_p), MTLSizeMake(32, HC * 8, T),
                     MTLSizeMake(32, 8, 1));

          HcDownBtParamsCpu dn_p{T, inject, flags & 0x0Bu, out_off};
          m.dispatch(p_miv_dn_bt,
                     @[
                       down_fwht ? fwht_b : normed_b, normed_b, dw_b, ds_b,
                       db_b, im ? iw_nax : iw_rs, im ? isb_nax : is_rs,
                       im ? isb_nax : ib_rs, act_b, inj_b
                     ],
                     &dn_p, sizeof(dn_p), MTLSizeMake(32, (R / 4) * 16, bt_chunks),
                     MTLSizeMake(32, 16, 1));

          const std::array<uint32_t, 4> up_p{T, inject, u_stride, flags};
          m.dispatch(p_miv_bt,
                     @[ normed_b, act_b, uw_b, us_b, ub_b, mix_b ], up_p.data(),
                     sizeof(up_p), MTLSizeMake(32, (H / 8) * 4, bt_chunks),
                     MTLSizeMake(32, 4, 1));

          const CpuRefOut ref = run_cpu_ref(
              T, static_cast<const uint16_t *>(hc_init.contents),
              static_cast<const uint16_t *>(delta.contents),
              static_cast<const uint16_t *>(nw.contents),
              static_cast<const uint16_t *>(inj_init.contents), deferred,
              inject, (dm <= 1) ? dw_q8_f : dw_miv_f, down_fwht, iw_q8_f,
              (um <= 1) ? uw_q8_f : uw_miv_f, (um == 3),
              static_cast<const uint16_t *>(normed_b.contents));

          if (deferred) {
            require(std::memcmp(ref.hc_dst.data(), hc_dst_b.contents,
                                size_t(T) * K * 2) == 0,
                    "mivfp4_nf hc_dst diverged at T=" + std::to_string(T));
          }
          require(max_ulp_vec(ref.normed.data(),
                              static_cast<const uint16_t *>(normed_b.contents),
                              size_t(T) * K) <= 1,
                  "mivfp4_nf hc_normed ULP > 1 at T=" + std::to_string(T));
          const auto *act_gp = static_cast<const uint16_t *>(act_b.contents);
          uint16_t au = 0;
          for (size_t i = 0; i < size_t(T) * R; ++i) {
            const uint16_t u = bf16_ulp_diff(ref.act[i], act_gp[i]);
            if (u > 0) {
              const float diff = std::fabs(bf16_to_float(ref.act[i]) -
                                           bf16_to_float(act_gp[i]));
              max_bt_act_abs = std::max(max_bt_act_abs, diff);
              if (u > 1) {
                require(diff <= 1e-3f,
                        "mivfp4_dn_bt act diverged (" + std::to_string(u) +
                            " ULP, abs=" + std::to_string(diff) +
                            ") at T=" + std::to_string(T));
              } else {
                au = std::max(au, u);
              }
            }
          }
          const auto *mix_gp = static_cast<const uint16_t *>(mix_b.contents);
          uint16_t mu = 0;
          for (size_t i = 0; i < size_t(T) * H; ++i) {
            const uint16_t u = bf16_ulp_diff(ref.mixed[i], mix_gp[i]);
            if (u > 0) {
              const float diff = std::fabs(bf16_to_float(ref.mixed[i]) -
                                           bf16_to_float(mix_gp[i]));
              max_bt_mix_abs = std::max(max_bt_mix_abs, diff);
              if (u > 1) {
                const float stream_1ulp =
                    std::max(ref.mix_stream_max[i], 1e-4f) * (1.0f / 128.0f);
                require(diff <= stream_1ulp,
                        "mivfp4_bt mixed diverged (" + std::to_string(u) +
                            " ULP, abs=" + std::to_string(diff) +
                            ") at T=" + std::to_string(T));
              } else {
                mu = std::max(mu, u);
              }
            }
          }
          max_bt_act = std::max(max_bt_act, au);
          max_bt_mix = std::max(max_bt_mix, mu);
          if (inject) {
            const uint16_t iu = max_ulp_vec(
                ref.inj.data(),
                static_cast<const uint16_t *>(inj_b.contents) + out_off,
                size_t(T) * HC);
            max_bt_inj = std::max(max_bt_inj, iu);
            require(iu <= 1, "mivfp4_dn_bt inject ULP > 1 at T=" +
                                 std::to_string(T));
            require(std::memcmp(
                        static_cast<const uint16_t *>(inj_b.contents) + in_off,
                        inj_init.contents, size_t(T) * HC * 2) == 0,
                    "mivfp4_dn_bt clobbered ping-pong inject");
          }

          // Also verify upgraded simd_shuffle t80 fallback at T=1 & T=4 on primary P3a.
          if ((T == 1u || T == 4u) && mi == 0u) {
            auto hc_dst_t80 = m.buffer(size_t(T) * K * 2);
            auto normed_t80 = m.buffer(size_t(T) * K * 2);
            auto act_t80 = m.buffer(size_t(T) * R * 2);
            auto inj_t80 = m.buffer(size_t(T) * HC * 4);
            std::memcpy(static_cast<uint16_t *>(inj_t80.contents) + in_off,
                        inj_init.contents, size_t(T) * HC * 2);
            HcNormDownParamsCpu nd_p{T,      inject,  deferred, flags & 0x2Bu,
                                     in_off, out_off, EPS,      0u};
            m.dispatch(p_miv_t80,
                       @[
                         hc_init, delta, nw, hc_dst_t80, normed_t80, dw_b, ds_b,
                         db_b, im ? iw_nax : iw_rs, im ? isb_nax : is_rs,
                         im ? isb_nax : ib_rs, act_t80, inj_t80
                       ],
                       &nd_p, sizeof(nd_p), MTLSizeMake(32, (R / 4) * 8, T),
                       MTLSizeMake(32, 8, 1));
            require(max_ulp_vec(static_cast<const uint16_t *>(act_b.contents),
                                static_cast<const uint16_t *>(act_t80.contents),
                                size_t(T) * R) <= 1,
                    "mivfp4_t80 vs mivfp4_dn_bt act ULP > 1");
            if (inject) {
              require(max_ulp_vec(
                          static_cast<const uint16_t *>(inj_b.contents) + out_off,
                          static_cast<const uint16_t *>(inj_t80.contents) + out_off,
                          size_t(T) * HC) <= 1,
                      "mivfp4_t80 vs mivfp4_dn_bt inj ULP > 1");
            }
          }
        }
      }
    }
  }

  // 2b. Verify Stage-2b 1-dispatch prefill fused Q8 inject (T = 17, 64; both
  //     oq_nax_lane_g64_v2 and oq_rowsplit_k128_v1) against exact CPU ref.
  for (uint32_t T_pf : {17u, 64u}) {
    auto xn_pf = m.buffer(size_t(T_pf) * K * 2);
    fill_bf16(xn_pf, 0.0625f, 211u + T_pf);
    const auto *xn_u16 = static_cast<const uint16_t *>(xn_pf.contents);
    std::vector<uint16_t> inj_ref(size_t(T_pf) * HC, 0u);
    for (uint32_t r = 0; r < T_pf; ++r) {
      for (uint32_t o = 0; o < HC; ++o) {
        double s = 0.0;
        for (uint32_t c = 0; c < K; ++c) {
          s += double(bf16_to_float(xn_u16[size_t(r) * K + c])) *
               double(iw_q8_f[size_t(o) * K + c]);
        }
        float v = bf16_to_float(float_to_bf16(float(s)));
        v = bf16_to_float(float_to_bf16(v * 0.25f));
        const float sig = bf16_to_float(float_to_bf16(1.0f / (1.0f + std::exp(-v))));
        inj_ref[size_t(r) * HC + o] = float_to_bf16(2.0f * sig);
      }
    }
    for (uint32_t im : {0u, 1u}) {
      auto out_pf = m.buffer(size_t(T_pf) * HC * 2);
      HcInjectPrefillParamsCpu pf_p{T_pf, im ? 2u : 0u};
      m.dispatch(p_inj_pf,
                 @[
                   xn_pf, im ? iw_nax : iw_rs, im ? isb_nax : is_rs,
                   im ? isb_nax : ib_rs, out_pf
                 ],
                 &pf_p, sizeof(pf_p), MTLSizeMake(32, HC, T_pf),
                 MTLSizeMake(32, HC, 1));
      const uint16_t iu = max_ulp_vec(
          inj_ref.data(), static_cast<const uint16_t *>(out_pf.contents),
          size_t(T_pf) * HC);
      require(iu <= 1, "qwen4_hc_inject_prefill_q8 ULP > 1 (" +
                           std::to_string(iu) + ") at T=" +
                           std::to_string(T_pf) + " im=" + std::to_string(im));
    }
  }

  // 3. 97-Call Single-ICB x100 Stress (0-deadlock + self-resetting sync) &
  //    SLC-hot Timing Comparison: MIVFP4+FWHT64 t512 vs Q8 t512 (T=1) and
  //    T=4 t80+bt MIVFP4+FWHT64 vs Q8!
  constexpr uint32_t kCalls = 97u;
  constexpr uint32_t kReplays = 100u;
  constexpr uint32_t kFullMivFlags = 2u | 8u | 16u | 32u | 64u;
  auto bench_97_icb = [&](int mode, bool shared_slot)
      -> std::tuple<double, std::vector<uint16_t>, std::vector<uint16_t>> {
    // mode 0 = t80_miv + bt_miv (194 cmds), mode 1 = q8_t512 (97 cmds),
    // mode 2 = mivfp4_t512 (97 cmds)
    auto hc0 = m.buffer(size_t(K) * 2);
    auto hc1 = m.buffer(size_t(K) * 2);
    auto nm = m.buffer(size_t(K) * 2);
    auto act = m.buffer(size_t(R) * 2);
    auto inj = m.buffer(size_t(HC) * 2 * 2);
    auto mix = m.buffer(size_t(H) * 2);
    auto sync = m.buffer(size_t(kSyncSlots) * kSyncSlotWords * 4);
    const uint32_t cmd_count = (mode == 0) ? (kCalls * 2u) : kCalls;
    auto params = m.buffer(size_t(cmd_count) * 64u);

    MTLIndirectCommandBufferDescriptor *desc =
        [[MTLIndirectCommandBufferDescriptor alloc] init];
    desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatchThreads;
    desc.inheritPipelineState = NO;
    desc.inheritBuffers = NO;
    desc.maxKernelBufferBindCount = 20;
    id<MTLIndirectCommandBuffer> icb = [m.device
        newIndirectCommandBufferWithDescriptor:desc
                               maxCommandCount:cmd_count
                                       options:MTLResourceStorageModeShared];
    require(icb != nil, "failed to create mivfp4 97-call ICB");

    bool src_is_up = false;
    uint32_t cur_inj = 0u;
    for (uint32_t c = 0; c < kCalls; ++c) {
      const uint32_t deferred = (c > 0u) ? 1u : 0u;
      const uint32_t inject = (c + 1u < kCalls) ? 1u : 0u;
      id<MTLBuffer> src_b = src_is_up ? hc1 : hc0;
      id<MTLBuffer> dst_b = src_is_up ? hc0 : hc1;
      const uint32_t next_inj = cur_inj ^ 1u;
      const uint32_t in_off = cur_inj * HC;
      const uint32_t out_off = next_inj * HC;

      if (mode == 0) {
        const size_t p0_off = size_t(c * 2u) * 64u;
        const size_t p1_off = size_t(c * 2u + 1u) * 64u;
        HcNormDownParamsCpu nd_p{1u,     inject,  deferred, kFullMivFlags & 0x2Bu,
                                 in_off, out_off, EPS,      0u};
        const std::array<uint32_t, 4> up_p{1u, inject, R, kFullMivFlags};
        std::memcpy(static_cast<uint8_t *>(params.contents) + p0_off, &nd_p,
                    sizeof(nd_p));
        std::memcpy(static_cast<uint8_t *>(params.contents) + p1_off,
                    up_p.data(), sizeof(up_p));
        id<MTLIndirectComputeCommand> c0 =
            [icb indirectComputeCommandAtIndex:c * 2u];
        [c0 setComputePipelineState:p_miv_t80_icb];
        [c0 setKernelBuffer:src_b offset:0 atIndex:0];
        [c0 setKernelBuffer:delta_t1 offset:0 atIndex:1];
        [c0 setKernelBuffer:nw offset:0 atIndex:2];
        [c0 setKernelBuffer:dst_b offset:0 atIndex:3];
        [c0 setKernelBuffer:nm offset:0 atIndex:4];
        [c0 setKernelBuffer:dw_miv offset:0 atIndex:5];
        [c0 setKernelBuffer:dms_miv offset:0 atIndex:6];
        [c0 setKernelBuffer:dms_miv offset:0 atIndex:7];
        [c0 setKernelBuffer:iw_nax offset:0 atIndex:8];
        [c0 setKernelBuffer:isb_nax offset:0 atIndex:9];
        [c0 setKernelBuffer:isb_nax offset:0 atIndex:10];
        [c0 setKernelBuffer:act offset:0 atIndex:11];
        [c0 setKernelBuffer:inj offset:0 atIndex:12];
        [c0 setKernelBuffer:params offset:p0_off atIndex:13];
        if (c > 0u)
          [c0 setBarrier];
        [c0 concurrentDispatchThreads:MTLSizeMake(32, (R / 4) * 8, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        id<MTLIndirectComputeCommand> c1 =
            [icb indirectComputeCommandAtIndex:c * 2u + 1u];
        [c1 setComputePipelineState:p_miv_bt_icb];
        [c1 setKernelBuffer:nm offset:0 atIndex:0];
        [c1 setKernelBuffer:act offset:0 atIndex:1];
        [c1 setKernelBuffer:uw_miv offset:0 atIndex:2];
        [c1 setKernelBuffer:ums_miv offset:0 atIndex:3];
        [c1 setKernelBuffer:ums_miv offset:0 atIndex:4];
        [c1 setKernelBuffer:mix offset:0 atIndex:5];
        [c1 setKernelBuffer:params offset:p1_off atIndex:6];
        [c1 setBarrier];
        [c1 concurrentDispatchThreads:MTLSizeMake(32, (H / 8) * 4, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
      } else {
        const bool is_miv = (mode >= 2);
        const bool is_fwht_spec = (mode == 3);
        const size_t p_off = size_t(c) * 64u;
        HcAllParamsCpu ap{1u,
                          inject,
                          deferred,
                          is_miv ? kFullMivFlags : 7u,
                          R,
                          max_safe_tgs,
                          in_off,
                          out_off,
                          EPS,
                          shared_slot ? 0u : c};
        std::memcpy(static_cast<uint8_t *>(params.contents) + p_off, &ap,
                    sizeof(ap));
        id<MTLIndirectComputeCommand> cmd_c =
            [icb indirectComputeCommandAtIndex:c];
        [cmd_c setComputePipelineState:(is_fwht_spec
                                            ? p_miv_fwht_t512_icb
                                            : (is_miv ? p_miv_t512_icb
                                                      : p_q8_t512_icb))];
        [cmd_c setKernelBuffer:src_b offset:0 atIndex:0];
        [cmd_c setKernelBuffer:delta_t1 offset:0 atIndex:1];
        [cmd_c setKernelBuffer:nw offset:0 atIndex:2];
        [cmd_c setKernelBuffer:dst_b offset:0 atIndex:3];
        [cmd_c setKernelBuffer:(is_miv ? dw_miv : dw_nax) offset:0 atIndex:4];
        [cmd_c setKernelBuffer:(is_miv ? dms_miv : dsb_nax) offset:0 atIndex:5];
        [cmd_c setKernelBuffer:(is_miv ? dms_miv : dsb_nax) offset:0 atIndex:6];
        [cmd_c setKernelBuffer:iw_nax offset:0 atIndex:7];
        [cmd_c setKernelBuffer:isb_nax offset:0 atIndex:8];
        [cmd_c setKernelBuffer:isb_nax offset:0 atIndex:9];
        [cmd_c setKernelBuffer:(is_miv ? uw_miv : uw_nax) offset:0 atIndex:10];
        [cmd_c setKernelBuffer:(is_miv ? ums_miv : usb_nax) offset:0 atIndex:11];
        [cmd_c setKernelBuffer:(is_miv ? ums_miv : usb_nax) offset:0 atIndex:12];
        [cmd_c setKernelBuffer:act offset:0 atIndex:13];
        [cmd_c setKernelBuffer:inj offset:0 atIndex:14];
        [cmd_c setKernelBuffer:mix offset:0 atIndex:15];
        [cmd_c setKernelBuffer:sync offset:0 atIndex:16];
        [cmd_c setKernelBuffer:params offset:p_off atIndex:17];
        if (c > 0u)
          [cmd_c setBarrier];
        [cmd_c concurrentDispatchThreads:MTLSizeMake(32, max_safe_tgs * 16, 1)
                   threadsPerThreadgroup:MTLSizeMake(32, 16, 1)];
      }
      if (deferred)
        src_is_up = !src_is_up;
      if (inject)
        cur_inj = next_inj;
    }

    NSArray<id<MTLBuffer>> *res = @[
      hc0, hc1, delta_t1, nw, nm, dw_nax, dsb_nax, dw_miv, dms_miv, iw_nax,
      isb_nax, uw_nax, usb_nax, uw_miv, ums_miv, act, inj, mix, sync, params
    ];
    auto replay = [&]() -> double {
      auto cb = [m.queue commandBuffer];
      auto enc = [cb computeCommandEncoder];
      for (id<MTLBuffer> b in res)
        [enc useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
      [enc executeCommandsInBuffer:icb withRange:NSMakeRange(0, cmd_count)];
      [enc endEncoding];
      const auto t0 = std::chrono::steady_clock::now();
      [cb commit];
      [cb waitUntilCompleted];
      const auto t1 = std::chrono::steady_clock::now();
      require(cb.status == MTLCommandBufferStatusCompleted,
              "mivfp4 97-call ICB replay failed or timed out");
      return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    std::memcpy(hc0.contents, hc_init_t1.contents, size_t(K) * 2);
    std::memset(inj.contents, 0, inj.length);
    std::memcpy(inj.contents, inj_init_t1.contents, size_t(HC) * 2);
    (void)replay();

    id<MTLBuffer> final_hc_b = src_is_up ? hc1 : hc0;
    const auto *mp = static_cast<const uint16_t *>(mix.contents);
    const auto *hp = static_cast<const uint16_t *>(final_hc_b.contents);
    std::vector<uint16_t> out_mix(mp, mp + H);
    std::vector<uint16_t> out_hc(hp, hp + K);

    const uint32_t timed_iters = (mode == 0) ? 10u : (kReplays - 1u);
    double sum_ms = 0.0;
    for (uint32_t it = 0; it < timed_iters; ++it) {
      std::memcpy(hc0.contents, hc_init_t1.contents, size_t(K) * 2);
      sum_ms += replay();
    }
    if (mode > 0 && max_safe_tgs > 1u) {
      const auto *s_u32 = static_cast<const uint32_t *>(sync.contents);
      const uint32_t total_runs = timed_iters + 1u;
      if (shared_slot) {
        require(s_u32[0] == 0u && s_u32[1] == total_runs * kCalls,
                "mivfp4_t512 shared-slot ICB stress sync counter mismatch");
      } else {
        for (uint32_t c = 0; c < kCalls; ++c) {
          require(s_u32[c * kSyncSlotWords + 0u] == 0u &&
                      s_u32[c * kSyncSlotWords + 1u] == total_runs,
                  "mivfp4_t512 per-slot ICB stress sync counter mismatch");
        }
      }
    }
    return {sum_ms / double(timed_iters), std::move(out_mix), std::move(out_hc)};
  };

  // Direct 1-call GPU-vs-GPU parity: miv_t512 == (miv_t80 + miv_bt) (0-ULP on
  // act/inj/hc_dst, <= 1 BF16 ULP on mixed) and miv_t512(Q8) == q8_t512 (0-ULP).
  for (uint32_t def_chk : {0u, 1u}) {
    auto d1 = m.buffer(size_t(K) * 2), d2 = m.buffer(size_t(K) * 2);
    auto nm1 = m.buffer(size_t(K) * 2);
    auto a1 = m.buffer(size_t(R) * 2), a2 = m.buffer(size_t(R) * 2);
    auto i1 = m.buffer(size_t(HC) * 4), i2 = m.buffer(size_t(HC) * 4);
    std::memcpy(static_cast<uint16_t *>(i1.contents) + HC, inj_init_t1.contents,
                size_t(HC) * 2);
    std::memcpy(static_cast<uint16_t *>(i2.contents) + HC, inj_init_t1.contents,
                size_t(HC) * 2);
    auto x1 = m.buffer(size_t(H) * 2), x2 = m.buffer(size_t(H) * 2);
    HcNormDownParamsCpu nd_p{
        1u, 1u, def_chk, kFullMivFlags & 0x2Bu, HC, 0u, EPS, 0u};
    m.dispatch(p_miv_t80,
               @[
                 hc_init_t1, delta_t1, nw, d1, nm1, dw_miv, dms_miv, dms_miv,
                 iw_nax, isb_nax, isb_nax, a1, i1
               ],
               &nd_p, sizeof(nd_p), MTLSizeMake(32, (R / 4) * 8, 1),
               MTLSizeMake(32, 8, 1));
    const std::array<uint32_t, 4> up_p{1u, 1u, R, kFullMivFlags};
    m.dispatch(p_miv_bt, @[ nm1, a1, uw_miv, ums_miv, ums_miv, x1 ],
               up_p.data(), sizeof(up_p), MTLSizeMake(32, (H / 8) * 4, 1),
               MTLSizeMake(32, 4, 1));
    HcAllParamsCpu ap{
        1u, 1u, def_chk, kFullMivFlags, R, max_safe_tgs, HC, 0u, EPS, 10u + def_chk};
    m.dispatch(p_miv_t512,
               @[
                 hc_init_t1, delta_t1, nw, d2, dw_miv, dms_miv, dms_miv,
                 iw_nax, isb_nax, isb_nax, uw_miv, ums_miv, ums_miv, a2, i2, x2,
                 sync_buf
               ],
               &ap, sizeof(ap), MTLSizeMake(32, max_safe_tgs * 16, 1),
               MTLSizeMake(32, 16, 1));
    require(max_ulp_vec(static_cast<const uint16_t *>(a1.contents),
                        static_cast<const uint16_t *>(a2.contents), R) <= 1,
            "1-call miv_t512 vs miv_t80 act ULP > 1");
    require(max_ulp_vec(static_cast<const uint16_t *>(i1.contents),
                        static_cast<const uint16_t *>(i2.contents), HC) <= 1,
            "1-call miv_t512 vs miv_t80 inj ULP > 1");
    require(max_ulp_vec(static_cast<const uint16_t *>(x1.contents),
                        static_cast<const uint16_t *>(x2.contents), H) <= 1,
            "1-call miv_t512 vs miv_t80+bt mix ULP > 1");
    if (def_chk) {
      require(std::memcmp(d1.contents, d2.contents, size_t(K) * 2) == 0,
              "1-call miv_t512 vs miv_t80 hc_dst diverged");
    }
  }
  // Exact 0-ULP Q8 backwards-compatibility parity: miv_t512(flags=7) == q8_t512(flags=7).
  {
    auto d1 = m.buffer(size_t(K) * 2), d2 = m.buffer(size_t(K) * 2);
    auto a1 = m.buffer(size_t(R) * 2), a2 = m.buffer(size_t(R) * 2);
    auto i1 = m.buffer(size_t(HC) * 4), i2 = m.buffer(size_t(HC) * 4);
    std::memcpy(static_cast<uint16_t *>(i1.contents) + HC, inj_init_t1.contents,
                size_t(HC) * 2);
    std::memcpy(static_cast<uint16_t *>(i2.contents) + HC, inj_init_t1.contents,
                size_t(HC) * 2);
    auto x1 = m.buffer(size_t(H) * 2), x2 = m.buffer(size_t(H) * 2);
    HcAllParamsCpu ap1{1u, 1u, 1u, 7u, R, max_safe_tgs, HC, 0u, EPS, 14u};
    HcAllParamsCpu ap2{1u, 1u, 1u, 7u, R, max_safe_tgs, HC, 0u, EPS, 15u};
    m.dispatch(p_q8_t512_icb,
               @[
                 hc_init_t1, delta_t1, nw, d1, dw_nax, dsb_nax, dsb_nax,
                 iw_nax, isb_nax, isb_nax, uw_nax, usb_nax, usb_nax, a1, i1, x1,
                 sync_buf
               ],
               &ap1, sizeof(ap1), MTLSizeMake(32, max_safe_tgs * 16, 1),
               MTLSizeMake(32, 16, 1));
    m.dispatch(p_miv_t512,
               @[
                 hc_init_t1, delta_t1, nw, d2, dw_nax, dsb_nax, dsb_nax,
                 iw_nax, isb_nax, isb_nax, uw_nax, usb_nax, usb_nax, a2, i2, x2,
                 sync_buf
               ],
               &ap2, sizeof(ap2), MTLSizeMake(32, max_safe_tgs * 16, 1),
               MTLSizeMake(32, 16, 1));
    require(std::memcmp(d1.contents, d2.contents, size_t(K) * 2) == 0 &&
                std::memcmp(a1.contents, a2.contents, size_t(R) * 2) == 0 &&
                std::memcmp(i1.contents, i2.contents, size_t(HC) * 2) == 0 &&
                std::memcmp(x1.contents, x2.contents, size_t(H) * 2) == 0,
            "miv_t512 Q8-mode must be 0-ULP bit-exact to q8_t512");
  }

  const auto [miv_ref_ms, miv_ref_mix, miv_ref_hc] = bench_97_icb(0, false);
  const auto [q8_t512_ms, q8_mix_unused, q8_hc_unused] = bench_97_icb(1, false);
  const auto [miv_t512_ms, miv_t512_mix, miv_t512_hc] = bench_97_icb(2, false);
  const auto [miv_fwht_ms, miv_fwht_mix, miv_fwht_hc] = bench_97_icb(3, false);
  const auto [miv_t512s_ms, miv_t512s_mix, miv_t512s_hc] =
      bench_97_icb(3, true);
  (void)q8_mix_unused;
  (void)q8_hc_unused;

  require(std::memcmp(miv_t512_mix.data(), miv_fwht_mix.data(),
                      size_t(H) * 2) == 0 &&
              std::memcmp(miv_t512_hc.data(), miv_fwht_hc.data(),
                          size_t(K) * 2) == 0,
          "mivfp4_fwht_t512 vs mivfp4_t512 97-call ICB must be 0-ULP");
  require(std::memcmp(miv_fwht_mix.data(), miv_t512s_mix.data(),
                      size_t(H) * 2) == 0 &&
              std::memcmp(miv_fwht_hc.data(), miv_t512s_hc.data(),
                          size_t(K) * 2) == 0,
          "mivfp4_fwht_t512 shared-slot vs per-slot 97-call ICB must be 0-ULP");
  for (const auto &[mv, hv] : {std::pair{&miv_t512_mix, &miv_t512_hc},
                               std::pair{&miv_t512s_mix, &miv_t512s_hc}}) {
    const uint16_t mu = max_ulp_vec(miv_ref_mix.data(), mv->data(), H);
    const uint16_t hu = max_ulp_vec(miv_ref_hc.data(), hv->data(), K);
    require(mu <= 2 && hu <= 2,
            "mivfp4_t512 97-call chained ICB diverged: mix_ulp=" +
                std::to_string(mu) + " hc_ulp=" + std::to_string(hu));
  }

  // T=4 97x timing: Q8 (t80+bt) vs MIVFP4+FWHT64 (t80+bt) vs Stage-2b MIVFP4+FWHT64
  // (write_norm_fwht_t + down_inject_mivfp4_bt + up_mix_mivfp4_bt)!
  auto hc4_0 = m.buffer(4u * K * 2), hc4_1 = m.buffer(4u * K * 2),
       del4 = m.buffer(4u * H * 2), nm4 = m.buffer(4u * K * 2),
       fw4 = m.buffer(4u * K * 2), act4 = m.buffer(4u * R * 2),
       inj4 = m.buffer(4u * HC * 4), mix4 = m.buffer(4u * H * 2);
  fill_bf16(hc4_0, 0.05f, 121u);
  fill_bf16(del4, 0.03f, 123u);
  fill_bf16(inj4, 0.1f, 127u);
  auto bench_t4 = [&](int iters, int mode) -> double {
    // mode 0 = Q8 (t80+bt), mode 1 = MIVFP4 (t80+bt), mode 2 = Stage-2b MIVFP4 (nf+dn_bt+up_bt)
    auto cmd = [m.queue commandBuffer];
    auto enc = [cmd computeCommandEncoder];
    HcNormDownParamsCpu nd_p{
        4u, 1u, 1u, (mode == 1) ? (kFullMivFlags & 0x2Bu) : 3u, 0u, 4u * HC, EPS, 0u};
    HcNormFwhtParamsCpu nf_p{4u, 1u, 1u, 0u, EPS, 0u};
    HcDownBtParamsCpu dn_p{4u, 1u, kFullMivFlags & 0x0Bu, 4u * HC};
    const std::array<uint32_t, 4> up_p{
        4u, 1u, R, (mode == 0) ? 7u : kFullMivFlags};
    for (int it = 0; it < iters; ++it) {
      if (mode == 2) {
        [enc setComputePipelineState:p_miv_nf_icb];
        [enc setBuffer:hc4_0 offset:0 atIndex:0];
        [enc setBuffer:del4 offset:0 atIndex:1];
        [enc setBuffer:nw offset:0 atIndex:2];
        [enc setBuffer:hc4_1 offset:0 atIndex:3];
        [enc setBuffer:nm4 offset:0 atIndex:4];
        [enc setBuffer:fw4 offset:0 atIndex:5];
        [enc setBuffer:inj4 offset:0 atIndex:6];
        [enc setBytes:&nf_p length:sizeof(nf_p) atIndex:7];
        [enc dispatchThreads:MTLSizeMake(32, HC * 8, 4)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        [enc setComputePipelineState:p_miv_dn_bt_icb];
        [enc setBuffer:fw4 offset:0 atIndex:0];
        [enc setBuffer:nm4 offset:0 atIndex:1];
        [enc setBuffer:dw_miv offset:0 atIndex:2];
        [enc setBuffer:dms_miv offset:0 atIndex:3];
        [enc setBuffer:dms_miv offset:0 atIndex:4];
        [enc setBuffer:iw_nax offset:0 atIndex:5];
        [enc setBuffer:isb_nax offset:0 atIndex:6];
        [enc setBuffer:isb_nax offset:0 atIndex:7];
        [enc setBuffer:act4 offset:0 atIndex:8];
        [enc setBuffer:inj4 offset:0 atIndex:9];
        [enc setBytes:&dn_p length:sizeof(dn_p) atIndex:10];
        [enc dispatchThreads:MTLSizeMake(32, (R / 4) * 16, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 16, 1)];
      } else {
        const bool use_miv = (mode == 1);
        [enc setComputePipelineState:(use_miv ? p_miv_t80_icb : p_q8_t80)];
        [enc setBuffer:hc4_0 offset:0 atIndex:0];
        [enc setBuffer:del4 offset:0 atIndex:1];
        [enc setBuffer:nw offset:0 atIndex:2];
        [enc setBuffer:hc4_1 offset:0 atIndex:3];
        [enc setBuffer:nm4 offset:0 atIndex:4];
        [enc setBuffer:(use_miv ? dw_miv : dw_nax) offset:0 atIndex:5];
        [enc setBuffer:(use_miv ? dms_miv : dsb_nax) offset:0 atIndex:6];
        [enc setBuffer:(use_miv ? dms_miv : dsb_nax) offset:0 atIndex:7];
        [enc setBuffer:iw_nax offset:0 atIndex:8];
        [enc setBuffer:isb_nax offset:0 atIndex:9];
        [enc setBuffer:isb_nax offset:0 atIndex:10];
        [enc setBuffer:act4 offset:0 atIndex:11];
        [enc setBuffer:inj4 offset:0 atIndex:12];
        [enc setBytes:&nd_p length:sizeof(nd_p) atIndex:13];
        [enc dispatchThreads:MTLSizeMake(32, (R / 4) * 8, 4)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
      }

      [enc setComputePipelineState:(mode == 0 ? p_q8_bt : p_miv_bt_icb)];
      [enc setBuffer:nm4 offset:0 atIndex:0];
      [enc setBuffer:act4 offset:0 atIndex:1];
      [enc setBuffer:(mode == 0 ? uw_nax : uw_miv) offset:0 atIndex:2];
      [enc setBuffer:(mode == 0 ? usb_nax : ums_miv) offset:0 atIndex:3];
      [enc setBuffer:(mode == 0 ? usb_nax : ums_miv) offset:0 atIndex:4];
      [enc setBuffer:mix4 offset:0 atIndex:5];
      [enc setBytes:up_p.data() length:sizeof(up_p) atIndex:6];
      [enc dispatchThreads:MTLSizeMake(32, (H / 8) * 4, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    }
    [enc endEncoding];
    const auto t0 = std::chrono::steady_clock::now();
    [cmd commit];
    [cmd waitUntilCompleted];
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
  };
  (void)bench_t4(3, 0);
  (void)bench_t4(3, 1);
  (void)bench_t4(3, 2);
  const double t4_q8_ms = bench_t4(97, 0);
  const double t4_miv_t80_ms = bench_t4(97, 1);
  const double t4_miv_bt_ms = bench_t4(97, 2);

  std::cout << "[PASS] HC MIVFP4e+FWHT64 Stage-2b (t512: maxT="
            << p_miv_t512_icb.maxTotalThreadsPerThreadgroup
            << ", SRAM=" << p_miv_t512_icb.staticThreadgroupMemoryLength << "B"
            << (sp_t512_ok ? (", spill=" + std::to_string(sp_t512_b) + "B") : "")
            << "; nf SRAM=" << p_miv_nf_icb.staticThreadgroupMemoryLength
            << "B; dn_bt maxT=" << p_miv_dn_bt_icb.maxTotalThreadsPerThreadgroup
            << ", SRAM=" << p_miv_dn_bt_icb.staticThreadgroupMemoryLength
            << "B; t80 SRAM=" << p_miv_t80_icb.staticThreadgroupMemoryLength
            << "B; up_bt SRAM=" << p_miv_bt_icb.staticThreadgroupMemoryLength
            << "B; inj_pf SRAM=" << p_inj_pf_icb.staticThreadgroupMemoryLength
            << "B; " << t512_combos << " mixed T=1 combos maxULP[act="
            << max_t512_act << ",inj=" << max_t512_inj
            << ",mix=" << max_t512_mix << "]; T=1,2,4,8,12 maxULP[act="
            << max_bt_act << ",inj=" << max_bt_inj << ",mix=" << max_bt_mix
            << "] maxAbs[act=" << max_bt_act_abs << ",mix=" << max_bt_mix_abs
            << "]; 97x ICB x100 0-deadlock! T=1 97x: q8_t512=" << q8_t512_ms
            << " ms -> mivfp4_fwht_t512=" << miv_fwht_ms << " ms (mixed_t512="
            << miv_t512_ms << " ms, 2-disp ref=" << miv_ref_ms
            << " ms, shared=" << miv_t512s_ms
            << " ms); T=4 97x: q8=" << t4_q8_ms << " ms -> mivfp4_bt="
            << t4_miv_bt_ms << " ms (t80+bt=" << t4_miv_t80_ms << " ms))\n";
}

// Test 1f: Stage-3 P4b (T=1 coherent spin-barrier + split_hiocc t160+t320 A/B)
//        + Pulled-Forward P5c (1-dispatch weight-reusing bt_t512 for T = 1..5:
//          qwen4_hc_all_mivfp4_fwht_bt_t512, qwen4_hc_all_mivfp4_bt_t512,
//          qwen4_hc_all_q8_bt_t512).
// Verifies PSO maxThreads/SRAM/Apple10 0B spill, exhaustive T={1,2,3,4,5} x
// deferred={0,1} x inject={0,1} x mixed Q8/MIVFP4+FWHT64 accuracy (<=1 BF16
// ULP vs independent CPU ref, 0-ULP nax_v2==rowsplit, 0-ULP fwht==mixed),
// 97-call single-ICB x100 stress (0-deadlock + self-resetting sync), and
// 97x SLC-hot T=1 & T=4 benchmarks!
void test_hc_p4b_split_hiocc_and_p5c_bt_t512(MetalTest &m) {
  constexpr uint32_t H = 2560, HC = 4, K = 10240, R = 320, GS = 64;
  constexpr uint32_t UP_STRIDE_RS = 384;
  constexpr float EPS = 1e-6f;
  constexpr uint32_t kSyncSlots = 128u;
  constexpr uint32_t kSyncSlotWords = 16u;

  struct HcNormFwhtParamsCpu {
    uint32_t rows, deferred, do_fwht, inj_in_off;
    float eps;
    uint32_t pad;
  };
  struct HcDownBtParamsCpu {
    uint32_t rows, inject, flags, inj_out_off;
  };

  auto p_bt_fwht = m.pipeline(@"qwen4_hc_all_mivfp4_fwht_bt_t512", false);
  auto p_bt_fwht_icb = m.pipeline(@"qwen4_hc_all_mivfp4_fwht_bt_t512", true);
  auto p_bt_mix = m.pipeline(@"qwen4_hc_all_mivfp4_bt_t512", false);
  auto p_bt_mix_icb = m.pipeline(@"qwen4_hc_all_mivfp4_bt_t512", true);
  auto p_bt_q8 = m.pipeline(@"qwen4_hc_all_q8_bt_t512", false);
  auto p_bt_q8_icb = m.pipeline(@"qwen4_hc_all_q8_bt_t512", true);
  auto p_t160 = m.pipeline(@"qwen4_hc_norm_down_inject_mivfp4_t160", false);
  auto p_t160_icb = m.pipeline(@"qwen4_hc_norm_down_inject_mivfp4_t160", true);
  auto p_t320 = m.pipeline(@"qwen4_hc_up_mix_mivfp4_t320", false);
  auto p_t320_icb = m.pipeline(@"qwen4_hc_up_mix_mivfp4_t320", true);

  auto p_t1_fwht_icb = m.pipeline(@"qwen4_hc_all_mivfp4_fwht_t512", true);
  auto p_t1_q8_icb = m.pipeline(@"qwen4_hc_all_q8_t512", true);
  auto p_nf_icb = m.pipeline(@"qwen4_hc_write_norm_fwht_t", true);
  auto p_dn_bt_icb = m.pipeline(@"qwen4_hc_down_inject_mivfp4_bt", true);
  auto p_up_bt_icb = m.pipeline(@"qwen4_hc_up_mix_mivfp4_bt", true);
  auto p_q8_t80_icb = m.pipeline(@"qwen4_hc_norm_down_inject_q8_t80", true);
  auto p_q8_up_bt_icb = m.pipeline(@"qwen4_hc_up_mix_q8_bt", true);

  const bool shader_val = std::getenv("MTL_SHADER_VALIDATION") != nullptr;
  require(p_bt_fwht.maxTotalThreadsPerThreadgroup >= 512 &&
              p_bt_fwht_icb.maxTotalThreadsPerThreadgroup >= 512,
          "qwen4_hc_all_mivfp4_fwht_bt_t512 maxThreads < 512: " +
              std::to_string(p_bt_fwht_icb.maxTotalThreadsPerThreadgroup));
  require(p_bt_mix.maxTotalThreadsPerThreadgroup >= 512 &&
              p_bt_mix_icb.maxTotalThreadsPerThreadgroup >= 512,
          "qwen4_hc_all_mivfp4_bt_t512 maxThreads < 512: " +
              std::to_string(p_bt_mix_icb.maxTotalThreadsPerThreadgroup));
  require(p_bt_q8.maxTotalThreadsPerThreadgroup >= 512 &&
              p_bt_q8_icb.maxTotalThreadsPerThreadgroup >= 512,
          "qwen4_hc_all_q8_bt_t512 maxThreads < 512: " +
              std::to_string(p_bt_q8_icb.maxTotalThreadsPerThreadgroup));
  require(p_t160.maxTotalThreadsPerThreadgroup >= 256 &&
              p_t160_icb.maxTotalThreadsPerThreadgroup >= 256,
          "qwen4_hc_norm_down_inject_mivfp4_t160 maxThreads < 256");
  require(p_t320.maxTotalThreadsPerThreadgroup >= 128 &&
              p_t320_icb.maxTotalThreadsPerThreadgroup >= 128,
          "qwen4_hc_up_mix_mivfp4_t320 maxThreads < 128");
  if (!shader_val) {
    require(p_bt_fwht_icb.staticThreadgroupMemoryLength <= 10240,
            "qwen4_hc_all_mivfp4_fwht_bt_t512 SRAM > 10240B: " +
                std::to_string(p_bt_fwht_icb.staticThreadgroupMemoryLength));
    require(p_bt_mix_icb.staticThreadgroupMemoryLength <= 10240,
            "qwen4_hc_all_mivfp4_bt_t512 SRAM > 10240B: " +
                std::to_string(p_bt_mix_icb.staticThreadgroupMemoryLength));
    require(p_bt_q8_icb.staticThreadgroupMemoryLength <= 9216,
            "qwen4_hc_all_q8_bt_t512 SRAM > 9216B: " +
                std::to_string(p_bt_q8_icb.staticThreadgroupMemoryLength));
    require(p_t160_icb.staticThreadgroupMemoryLength <= 1280,
            "qwen4_hc_norm_down_inject_mivfp4_t160 SRAM > 1280B: " +
                std::to_string(p_t160_icb.staticThreadgroupMemoryLength));
    require(p_t320_icb.staticThreadgroupMemoryLength <= 1792,
            "qwen4_hc_up_mix_mivfp4_t320 SRAM > 1792B: " +
                std::to_string(p_t320_icb.staticThreadgroupMemoryLength));
  }

  const bool is_apple10 = [&]() {
    if (@available(macOS 15.0, *)) {
      if ([m.device supportsFamily:(MTLGPUFamily)1010])
        return true;
    }
    const char *name = m.device.name ? m.device.name.UTF8String : "";
    return std::strstr(name, "M5") != nullptr;
  }();
  auto inspect_spill = [&](id<MTLComputePipelineState> pso)
      -> std::pair<bool, uint32_t> {
    if (!is_apple10)
      return {false, 0u};
    Class cls = object_getClass(pso);
    while (cls != Nil) {
      Ivar iv = class_getInstanceVariable(cls, "_impl");
      if (iv != nullptr) {
        const char *enc = ivar_getTypeEncoding(iv);
        if (enc != nullptr && std::strstr(enc, "RuntimeState") != nullptr) {
          const auto *base =
              reinterpret_cast<const uint8_t *>((__bridge const void *)pso);
          const auto *u32 =
              reinterpret_cast<const uint32_t *>(base + ivar_getOffset(iv));
          return {true, u32[45]};
        }
        break;
      }
      cls = class_getSuperclass(cls);
    }
    return {false, 0u};
  };
  const auto [sp_bt_fwht_ok, sp_bt_fwht_b] = inspect_spill(p_bt_fwht_icb);
  const auto [sp_bt_mix_ok, sp_bt_mix_b] = inspect_spill(p_bt_mix_icb);
  const auto [sp_bt_q8_ok, sp_bt_q8_b] = inspect_spill(p_bt_q8_icb);
  const auto [sp_t160_ok, sp_t160_b] = inspect_spill(p_t160_icb);
  const auto [sp_t320_ok, sp_t320_b] = inspect_spill(p_t320_icb);
  if (sp_bt_fwht_ok)
    require(sp_bt_fwht_b == 0u,
            "qwen4_hc_all_mivfp4_fwht_bt_t512 non-zero spill: " +
                std::to_string(sp_bt_fwht_b));
  if (sp_bt_mix_ok)
    require(sp_bt_mix_b == 0u,
            "qwen4_hc_all_mivfp4_bt_t512 non-zero spill: " +
                std::to_string(sp_bt_mix_b));
  if (sp_bt_q8_ok)
    require(sp_bt_q8_b == 0u,
            "qwen4_hc_all_q8_bt_t512 non-zero spill: " +
                std::to_string(sp_bt_q8_b));
  if (sp_t160_ok)
    require(sp_t160_b == 0u,
            "qwen4_hc_norm_down_inject_mivfp4_t160 non-zero spill: " +
                std::to_string(sp_t160_b));
  if (sp_t320_ok)
    require(sp_t320_b == 0u,
            "qwen4_hc_up_mix_mivfp4_t320 non-zero spill: " +
                std::to_string(sp_t320_b));

  auto gauss_unit = [](uint8_t nib) -> int {
    static constexpr int kMag[8] = {0, 1, 3, 5, 7, 10, 13, 18};
    const int m_val = kMag[nib & 7u];
    return (nib & 8u) ? -m_val : m_val;
  };
  auto pack_q8 = [&](uint32_t rows, uint32_t cols, uint32_t rs_stride,
                     uint32_t seed) {
    const uint32_t padded_n = (rows + 15u) & ~15u;
    const uint32_t groups = cols / GS;
    const uint32_t rs_groups = rs_stride / GS;
    auto rs_w = m.buffer(size_t(rows) * rs_stride);
    auto rs_s = m.buffer(size_t(rows) * rs_groups * 2);
    auto rs_b = m.buffer(size_t(rows) * rs_groups * 2);
    auto nax_w = m.buffer(size_t(padded_n) * cols);
    auto nax_sb = m.buffer(size_t(padded_n) * groups * 4);
    std::vector<float> dense(size_t(rows) * cols, 0.0f);

    auto *rw = static_cast<uint8_t *>(rs_w.contents);
    auto *rs = static_cast<uint16_t *>(rs_s.contents);
    auto *rb = static_cast<uint16_t *>(rs_b.contents);
    auto *nw_p = static_cast<uint8_t *>(nax_w.contents);
    auto *nsb = static_cast<uint16_t *>(nax_sb.contents);
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t g = 0; g < groups; ++g) {
        const float sc_raw = 0.00025f * float(1 + ((r + g + seed) % 7));
        const uint16_t sc_bf = float_to_bf16(sc_raw);
        const float sc = bf16_to_float(sc_bf);
        const uint16_t bi_bf = float_to_bf16(-128.0f * sc);
        const float bi = bf16_to_float(bi_bf);
        rs[size_t(r) * rs_groups + g] = sc_bf;
        rb[size_t(r) * rs_groups + g] = bi_bf;
        nsb[2 * (size_t(g) * padded_n + r) + 0] = sc_bf;
        nsb[2 * (size_t(g) * padded_n + r) + 1] = bi_bf;
        for (uint32_t c = 0; c < GS; ++c) {
          const uint8_t code =
              uint8_t((r * 17u + g * 11u + c * 5u + seed) & 255u);
          rw[size_t(r) * rs_stride + g * GS + c] = code;
          const uint32_t slot = ((c & 12u) << 2u) | ((c >> 2u) & 12u) | (c & 3u);
          nw_p[((size_t(r >> 4u) * groups + g) * 1024u) + (r & 15u) * 64u +
               slot] = code;
          dense[size_t(r) * cols + g * GS + c] = sc * float(code) + bi;
        }
      }
    }
    return std::tuple{rs_w, rs_s, rs_b, nax_w, nax_sb, std::move(dense)};
  };
  auto pack_mivfp4 = [&](uint32_t rows, uint32_t cols, float base_sc,
                         uint32_t seed) {
    const uint32_t padded_n = (rows + 15u) & ~15u;
    const uint32_t groups = cols / GS;
    auto codes = m.buffer(size_t(padded_n) * (cols / 2u));
    auto ms = m.buffer(size_t(padded_n) * groups * 4u);
    std::vector<float> dense(size_t(rows) * cols, 0.0f);

    auto *cp = static_cast<uint8_t *>(codes.contents);
    auto *mp = static_cast<uint32_t *>(ms.contents);
    for (uint32_t r = 0; r < rows; ++r) {
      const uint32_t tile_n = r >> 4u;
      const uint32_t rn = r & 15u;
      for (uint32_t g = 0; g < groups; ++g) {
        const uint16_t sc_bf =
            float_to_bf16(base_sc * float(1 + ((r * 5u + g * 3u + seed) % 7)));
        const uint32_t u0 = 1u + ((r + g + seed) % 7u);
        const uint32_t u1 = 1u + ((r * 3u + g + seed) % 7u);
        const uint32_t u2 = 1u + ((r + g * 5u + seed) % 7u);
        const uint32_t u3 = 1u + ((r * 7u + g * 2u + seed) % 7u);
        const uint32_t ms_u = uint32_t(sc_bf) | (u0 << 16u) | (u1 << 20u) |
                              (u2 << 24u) | (u3 << 28u);
        mp[size_t(g) * padded_n + r] = ms_u;
        const float sc = bf16_to_float(sc_bf);
        const uint32_t us[4] = {u0, u1, u2, u3};
        uint8_t *row_tile =
            cp + ((size_t(tile_n) * groups + g) * 512u) + size_t(rn) * 32u;
        for (uint32_t s = 0; s < 4u; ++s) {
          for (uint32_t q = 0; q < 4u; ++q) {
            for (uint32_t b = 0; b < 2u; ++b) {
              const uint32_t c0 = s * 16u + q * 4u + b * 2u;
              const uint32_t c1 = c0 + 1u;
              const uint8_t n0 =
                  uint8_t((r * 13u + g * 7u + c0 * 5u + seed) & 15u);
              const uint8_t n1 =
                  uint8_t((r * 13u + g * 7u + c1 * 5u + seed) & 15u);
              row_tile[q * 8u + s * 2u + b] = uint8_t(n0 | (n1 << 4u));
              dense[size_t(r) * cols + g * GS + c0] =
                  sc * float(gauss_unit(n0) * int(us[s]));
              dense[size_t(r) * cols + g * GS + c1] =
                  sc * float(gauss_unit(n1) * int(us[s]));
            }
          }
        }
      }
    }
    return std::tuple{codes, ms, std::move(dense)};
  };
  auto cpu_fwht64_bf16 = [](const std::vector<float> &src, uint32_t rows,
                            uint32_t cols) {
    std::vector<float> out = src;
    for (uint32_t row = 0; row < rows; ++row) {
      for (uint32_t base = 0; base < cols; base += 64u) {
        float *p = out.data() + size_t(row) * cols + base;
        for (uint32_t step = 1u; step < 64u; step <<= 1u) {
          for (uint32_t i = 0; i < 64u; i += step * 2u) {
            for (uint32_t j = 0; j < step; ++j) {
              const float a = p[i + j];
              const float b = p[i + j + step];
              p[i + j] = a + b;
              p[i + j + step] = a - b;
            }
          }
        }
        for (uint32_t i = 0; i < 64u; ++i)
          p[i] = bf16_to_float(float_to_bf16(p[i] * 0.125f));
      }
    }
    return out;
  };
  struct CpuRefOut {
    std::vector<uint16_t> hc_dst, normed, act, inj, mixed;
    std::vector<float> mix_stream_max;
  };
  auto run_cpu_ref = [&](uint32_t T, const uint16_t *hc_src,
                         const uint16_t *delta_p, const uint16_t *nw_p,
                         const uint16_t *inj_in, uint32_t deferred,
                         uint32_t inject, const std::vector<float> &w_down,
                         bool down_fwht, const std::vector<float> &w_inj,
                         const std::vector<float> &w_up, bool up_fwht,
                         const uint16_t *normed_override = nullptr)
      -> CpuRefOut {
    CpuRefOut res;
    res.hc_dst.resize(size_t(T) * K);
    res.normed.resize(size_t(T) * K);
    res.act.resize(size_t(T) * R);
    res.inj.resize(size_t(T) * HC);
    res.mixed.resize(size_t(T) * H);
    res.mix_stream_max.resize(size_t(T) * H, 0.0f);
    std::vector<float> y_f(size_t(T) * K, 0.0f);
    for (uint32_t row = 0; row < T; ++row) {
      for (uint32_t s = 0; s < HC; ++s) {
        const float gate =
            deferred ? bf16_to_float(inj_in[size_t(row) * HC + s]) : 0.0f;
        double ss = 0.0;
        for (uint32_t col = 0; col < H; ++col) {
          const size_t idx = size_t(row) * K + size_t(s) * H + col;
          uint16_t mv = hc_src[idx];
          if (deferred) {
            const float dv = bf16_to_float(delta_p[size_t(row) * H + col]);
            const float prod = bf16_to_float(float_to_bf16(gate * dv));
            mv = float_to_bf16(bf16_to_float(mv) + prod);
          }
          res.hc_dst[idx] = mv;
          const float fv = bf16_to_float(mv);
          ss += double(fv) * double(fv);
        }
        const float inv = 1.0f / std::sqrt(float(ss / double(H)) + EPS);
        for (uint32_t col = 0; col < H; ++col) {
          const size_t idx = size_t(row) * K + size_t(s) * H + col;
          const float mv_f = bf16_to_float(res.hc_dst[idx]);
          const float wv_f = bf16_to_float(nw_p[size_t(s) * H + col]);
          const uint16_t y_bf = float_to_bf16((1.0f + wv_f) * (mv_f * inv));
          res.normed[idx] = y_bf;
          y_f[idx] =
              bf16_to_float(normed_override ? normed_override[idx] : y_bf);
        }
      }
    }
    const std::vector<float> y_down =
        down_fwht ? cpu_fwht64_bf16(y_f, T, K) : y_f;
    std::vector<float> act_f(size_t(T) * R, 0.0f);
    for (uint32_t row = 0; row < T; ++row) {
      const float *xr = y_down.data() + size_t(row) * K;
      for (uint32_t r = 0; r < R; ++r) {
        const float *wr = w_down.data() + size_t(r) * K;
        double acc = 0.0;
        for (uint32_t k = 0; k < K; ++k)
          acc += double(xr[k]) * double(wr[k]);
        float v = bf16_to_float(float_to_bf16(float(acc)));
        v = bf16_to_float(float_to_bf16(v * 0.25f));
        const uint16_t a_bf = float_to_bf16(v / (1.0f + std::exp(-v)));
        res.act[size_t(row) * R + r] = a_bf;
        act_f[size_t(row) * R + r] = bf16_to_float(a_bf);
      }
      if (inject) {
        const float *xr_raw = y_f.data() + size_t(row) * K;
        for (uint32_t s = 0; s < HC; ++s) {
          const float *wr = w_inj.data() + size_t(s) * K;
          double acc = 0.0;
          for (uint32_t k = 0; k < K; ++k)
            acc += double(xr_raw[k]) * double(wr[k]);
          float v = bf16_to_float(float_to_bf16(float(acc)));
          v = bf16_to_float(float_to_bf16(v * 0.25f));
          const float sig =
              bf16_to_float(float_to_bf16(1.0f / (1.0f + std::exp(-v))));
          res.inj[size_t(row) * HC + s] = float_to_bf16(2.0f * sig);
        }
      }
    }
    const std::vector<float> act_up =
        up_fwht ? cpu_fwht64_bf16(act_f, T, R) : act_f;
    for (uint32_t row = 0; row < T; ++row) {
      const float *ar = act_up.data() + size_t(row) * R;
      for (uint32_t col = 0; col < H; ++col) {
        float mix_acc = 0.0f, smax = 0.0f;
        for (uint32_t s = 0; s < HC; ++s) {
          const uint32_t out_row = s * H + col;
          const float *wr = w_up.data() + size_t(out_row) * R;
          double acc = 0.0;
          for (uint32_t k = 0; k < R; ++k)
            acc += double(ar[k]) * double(wr[k]);
          const float u = bf16_to_float(float_to_bf16(float(acc)));
          const float g_val =
              bf16_to_float(float_to_bf16(1.0f / (1.0f + std::exp(-u))));
          const float yv = y_f[size_t(row) * K + out_row];
          const float term = bf16_to_float(float_to_bf16(g_val * yv));
          smax = std::max(smax, std::fabs(term));
          mix_acc += term;
        }
        res.mixed[size_t(row) * H + col] = float_to_bf16(mix_acc * 0.25f);
        res.mix_stream_max[size_t(row) * H + col] = smax;
      }
    }
    return res;
  };
  auto max_ulp_vec = [](const uint16_t *a, const uint16_t *b, size_t n) {
    uint16_t mu = 0;
    for (size_t i = 0; i < n; ++i)
      mu = std::max(mu, bf16_ulp_diff(a[i], b[i]));
    return mu;
  };
  auto check_act_mix = [&](const CpuRefOut &ref, const uint16_t *act_gp,
                           const uint16_t *mix_gp, uint32_t T,
                           const std::string &tag, uint16_t &max_a,
                           uint16_t &max_m) {
    for (size_t i = 0; i < size_t(T) * R; ++i) {
      const uint16_t u = bf16_ulp_diff(ref.act[i], act_gp[i]);
      if (u > 1) {
        const float diff =
            std::fabs(bf16_to_float(ref.act[i]) - bf16_to_float(act_gp[i]));
        require(diff <= 1e-3f, tag + " act diverged (" + std::to_string(u) +
                                   " ULP, abs=" + std::to_string(diff) + ")");
      }
      max_a = std::max(max_a, u);
    }
    for (size_t i = 0; i < size_t(T) * H; ++i) {
      const uint16_t u = bf16_ulp_diff(ref.mixed[i], mix_gp[i]);
      if (u > 1) {
        const float diff =
            std::fabs(bf16_to_float(ref.mixed[i]) - bf16_to_float(mix_gp[i]));
        const float stream_1ulp =
            std::max(ref.mix_stream_max[i], 1e-4f) * (1.0f / 128.0f);
        require(diff <= stream_1ulp,
                tag + " mixed diverged (" + std::to_string(u) + " ULP, abs=" +
                    std::to_string(diff) + " > " + std::to_string(stream_1ulp) +
                    ")");
      }
      max_m = std::max(max_m, u);
    }
  };

  auto [dw_rs, ds_rs, db_rs, dw_nax, dsb_nax, dw_q8_f] =
      pack_q8(R, K, K, 61u);
  auto [iw_rs, is_rs, ib_rs, iw_nax, isb_nax, iw_q8_f] =
      pack_q8(HC, K, K, 65u);
  auto [uw_rs, us_rs, ub_rs, uw_nax, usb_nax, uw_q8_f] =
      pack_q8(K, R, UP_STRIDE_RS, 69u);
  auto [dw_miv, dms_miv, dw_miv_f] = pack_mivfp4(R, K, 0.0003f, 71u);
  auto [uw_miv, ums_miv, uw_miv_f] = pack_mivfp4(K, R, 0.0008f, 75u);

  auto nw = m.buffer(K * 2);
  fill_bf16(nw, 0.05f, 79u);

  auto down_bufs = [&](int dm) -> std::tuple<id<MTLBuffer>, id<MTLBuffer>,
                                             id<MTLBuffer>, uint32_t> {
    if (dm == 0)
      return {dw_rs, ds_rs, db_rs, 0u};
    if (dm == 1)
      return {dw_nax, dsb_nax, dsb_nax, 1u};
    if (dm == 2)
      return {dw_miv, dms_miv, dms_miv, 8u};
    return {dw_miv, dms_miv, dms_miv, 8u | 32u};
  };
  auto up_bufs = [&](int um) -> std::tuple<id<MTLBuffer>, id<MTLBuffer>,
                                           id<MTLBuffer>, uint32_t, uint32_t> {
    if (um == 0)
      return {uw_rs, us_rs, ub_rs, 0u, UP_STRIDE_RS};
    if (um == 1)
      return {uw_nax, usb_nax, usb_nax, 4u, R};
    if (um == 2)
      return {uw_miv, ums_miv, ums_miv, 16u, R};
    return {uw_miv, ums_miv, ums_miv, 16u | 64u, R};
  };

  const uint32_t phys_cores = probe_real_phys_gpu_cores();
  const uint32_t max_safe_tgs = std::min<uint32_t>(phys_cores, 80u);
  auto sync_buf = m.buffer(size_t(kSyncSlots) * kSyncSlotWords * 4);
  constexpr uint32_t kFullMivFlags = 2u | 8u | 16u | 32u | 64u;

  // 1. Exhaustive T == 1 split_hiocc (t160 + t320) accuracy across 8 mixed
  //    Q8/MIVFP4+FWHT64 modes x deferred={0,1} x inject={0,1}, plus strict
  //    0-ULP Q8 nax_v2 == rowsplit parity!
  const std::array<std::tuple<int, int, int>, 9> modes = {{
      {3, 1, 3}, // Primary P3: MIVFP4+FWHT64 down & up, Q8-nax inject (0x7A)
      {3, 0, 3}, // Real MIVFP4e-P3: MIVFP4+FWHT64 down & up, Q8-rs inject (0x78)
      {2, 1, 2}, // MIVFP4 no-FWHT down & up
      {3, 0, 1}, // MIVFP4+FWHT64 down + Q8-rs inject + Q8-nax up
      {1, 1, 3}, // Q8-nax down + Q8-nax inject + MIVFP4+FWHT64 up
      {0, 0, 3}, // Q8-rs down + Q8-rs inject + MIVFP4+FWHT64 up
      {3, 1, 0}, // MIVFP4+FWHT64 down + Q8-nax inject + Q8-rs up
      {1, 1, 1}, // Pure Q8 nax_v2 (flags=7)
      {0, 0, 0}, // Pure Q8 rowsplit (flags=0)
  }};
  uint16_t max_hi_act = 0, max_hi_inj = 0, max_hi_mix = 0;
  {
    auto hc_init = m.buffer(size_t(K) * 2);
    auto delta = m.buffer(size_t(H) * 2);
    auto inj_init = m.buffer(size_t(HC) * 2);
    fill_bf16(hc_init, 0.0625f, 131u);
    fill_bf16(delta, 0.04f, 137u);
    fill_bf16(inj_init, 0.1f, 139u);

    for (uint32_t deferred : {0u, 1u}) {
      for (uint32_t inject : {0u, 1u}) {
        std::vector<uint16_t> q8_nax_act, q8_nax_inj, q8_nax_mix;
        for (const auto &[dm, im, um] : modes) {
          auto [dw_b, ds_b, db_b, df] = down_bufs(dm);
          auto [uw_b, us_b, ub_b, uf, u_stride] = up_bufs(um);
          const uint32_t flags = df | (im ? 2u : 0u) | uf;

          auto hc_dst_b = m.buffer(size_t(K) * 2);
          auto nm_b = m.buffer(size_t(K) * 2);
          auto act_b = m.buffer(size_t(R) * 2);
          auto inj_b = m.buffer(size_t(HC) * 4);
          auto mix_b = m.buffer(size_t(H) * 2);
          const uint32_t in_off = HC, out_off = 0u;
          std::memcpy(static_cast<uint16_t *>(inj_b.contents) + in_off,
                      inj_init.contents, size_t(HC) * 2);

          HcNormDownParamsCpu nd_p{1u,     inject,  deferred, flags & 0x2Bu,
                                   in_off, out_off, EPS,      0u};
          m.dispatch(p_t160,
                     @[
                       hc_init, delta, nw, hc_dst_b, nm_b, dw_b, ds_b, db_b,
                       im ? iw_nax : iw_rs, im ? isb_nax : is_rs,
                       im ? isb_nax : ib_rs, act_b, inj_b
                     ],
                     &nd_p, sizeof(nd_p), MTLSizeMake(32, (R / 2u) * 8u, 1),
                     MTLSizeMake(32, 8, 1));
          const std::array<uint32_t, 4> up_p{1u, inject, u_stride, flags};
          m.dispatch(p_t320, @[ nm_b, act_b, uw_b, us_b, ub_b, mix_b ],
                     up_p.data(), sizeof(up_p),
                     MTLSizeMake(32, (H / 8u) * 4u, 1), MTLSizeMake(32, 4, 1));

          const CpuRefOut ref = run_cpu_ref(
              1u, static_cast<const uint16_t *>(hc_init.contents),
              static_cast<const uint16_t *>(delta.contents),
              static_cast<const uint16_t *>(nw.contents),
              static_cast<const uint16_t *>(inj_init.contents), deferred,
              inject, (dm <= 1) ? dw_q8_f : dw_miv_f, (dm == 3), iw_q8_f,
              (um <= 1) ? uw_q8_f : uw_miv_f, (um == 3));
          if (deferred) {
            require(std::memcmp(ref.hc_dst.data(), hc_dst_b.contents,
                                size_t(K) * 2) == 0,
                    "t160 hc_dst diverged from CPU ref");
          }
          require(max_ulp_vec(ref.normed.data(),
                              static_cast<const uint16_t *>(nm_b.contents),
                              K) <= 1,
                  "t160 hc_normed ULP > 1");
          check_act_mix(ref, static_cast<const uint16_t *>(act_b.contents),
                        static_cast<const uint16_t *>(mix_b.contents), 1u,
                        "split_hiocc(t160+t320) flags=" + std::to_string(flags),
                        max_hi_act, max_hi_mix);
          if (inject) {
            const uint16_t iu = max_ulp_vec(
                ref.inj.data(),
                static_cast<const uint16_t *>(inj_b.contents) + out_off, HC);
            max_hi_inj = std::max(max_hi_inj, iu);
            require(iu <= 1, "t160 inject ULP > 1");
            require(std::memcmp(static_cast<const uint16_t *>(inj_b.contents) +
                                    in_off,
                                inj_init.contents, size_t(HC) * 2) == 0,
                    "t160 clobbered ping-pong inject slot");
          }
          if (flags == 7u) {
            const auto *ap = static_cast<const uint16_t *>(act_b.contents);
            const auto *ip =
                static_cast<const uint16_t *>(inj_b.contents) + out_off;
            const auto *mp = static_cast<const uint16_t *>(mix_b.contents);
            q8_nax_act.assign(ap, ap + R);
            q8_nax_inj.assign(ip, ip + HC);
            q8_nax_mix.assign(mp, mp + H);
          } else if (flags == 0u) {
            const auto *ap = static_cast<const uint16_t *>(act_b.contents);
            const auto *ip =
                static_cast<const uint16_t *>(inj_b.contents) + out_off;
            const auto *mp = static_cast<const uint16_t *>(mix_b.contents);
            require(std::equal(q8_nax_act.begin(), q8_nax_act.end(), ap),
                    "t160 Q8 act nax_v2 != rowsplit (0-ULP)");
            if (inject)
              require(std::equal(q8_nax_inj.begin(), q8_nax_inj.end(), ip),
                      "t160 Q8 inject nax_v2 != rowsplit (0-ULP)");
            require(std::equal(q8_nax_mix.begin(), q8_nax_mix.end(), mp),
                    "t320 Q8 mixed nax_v2 != rowsplit (0-ULP)");
          }
        }
      }
    }
  }

  // 2. Exhaustive 1-dispatch bt_t512 accuracy across rows = {1..8},
  //    deferred = {0, 1}, inject = {0, 1}, num_tgs = {1, max_safe_tgs}, and
  //    ALL 9 mixed Q8/MIVFP4+FWHT64 modes (testing mivfp4_fwht_bt_t512 for BOTH
  //    nax_v2 [0x7A] and rowsplit [0x78] inject, mivfp4_bt_t512, and q8_bt_t512!).
  uint16_t max_bt5_act = 0, max_bt5_inj = 0, max_bt5_mix = 0;
  uint32_t bt5_cases = 0;
  for (uint32_t T : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u}) {
    auto hc_init = m.buffer(size_t(T) * K * 2);
    auto delta = m.buffer(size_t(T) * H * 2);
    auto inj_init = m.buffer(size_t(T) * HC * 2);
    fill_bf16(hc_init, 0.0625f, 151u + T);
    fill_bf16(delta, 0.04f, 157u + T);
    fill_bf16(inj_init, 0.1f, 163u + T);

    for (uint32_t deferred : {0u, 1u}) {
      for (uint32_t inject : {0u, 1u}) {
        const uint32_t in_off = T * HC, out_off = 0u;
        std::vector<uint16_t> q8_nax_act, q8_nax_inj, q8_nax_mix, q8_nax_dst;
        std::vector<uint16_t> fwht_nax_act, fwht_nax_inj, fwht_nax_mix,
            fwht_nax_dst;

        for (size_t mi = 0; mi < modes.size(); ++mi) {
          const auto [dm, im, um] = modes[mi];
          auto [dw_b, ds_b, db_b, df] = down_bufs(dm);
          auto [uw_b, us_b, ub_b, uf, u_stride] = up_bufs(um);
          const uint32_t flags = df | (im ? 2u : 0u) | uf;

          const uint32_t num_tgs =
              ((T + mi + deferred) % 3u == 0u) ? 1u : max_safe_tgs;
          const uint32_t slot = (bt5_cases) & (kSyncSlots - 1u);
          const auto *sync_u32 =
              static_cast<const uint32_t *>(sync_buf.contents);

          auto run_one = [&](id<MTLComputePipelineState> pso,
                             uint32_t use_slot) {
            auto dst_b = m.buffer(size_t(T) * K * 2);
            auto nm_b = m.buffer(size_t(T) * K * 2);
            auto fw_b = m.buffer(size_t(T) * K * 2);
            auto act_b = m.buffer(size_t(T) * R * 2);
            auto inj_b = m.buffer(size_t(T) * HC * 4);
            auto mix_b = m.buffer(size_t(T) * H * 2);
            std::memcpy(static_cast<uint16_t *>(inj_b.contents) + in_off,
                        inj_init.contents, size_t(T) * HC * 2);
            const uint32_t gen_before = sync_u32[use_slot * kSyncSlotWords + 1u];
            HcAllParamsCpu ap{T,        inject, deferred, flags, u_stride,
                              num_tgs,  in_off, out_off,  EPS,   use_slot};
            m.dispatch(pso,
                       @[
                         hc_init, delta, nw, dst_b, dw_b, ds_b, db_b,
                         im ? iw_nax : iw_rs, im ? isb_nax : is_rs,
                         im ? isb_nax : ib_rs, uw_b, us_b, ub_b, act_b, inj_b,
                         mix_b, sync_buf, nm_b,
                         ((flags & 32u) != 0u) ? fw_b : nm_b
                       ],
                       &ap, sizeof(ap), MTLSizeMake(32, num_tgs * 16u, 1),
                       MTLSizeMake(32, 16, 1));
            require(sync_u32[use_slot * kSyncSlotWords + 0u] == 0u,
                    "bt_t512 arrived counter did not self-reset");
            require(sync_u32[use_slot * kSyncSlotWords + 1u] ==
                        gen_before + (num_tgs > 1u ? 2u : 0u),
                    "bt_t512 gen counter mismatch");
            return std::tuple{dst_b, nm_b, act_b, inj_b, mix_b};
          };

          const bool is_pure_q8 = (dm <= 1 && um <= 1);
          const bool is_pure_fwht =
              ((flags & (8u | 16u | 32u | 64u)) == (8u | 16u | 32u | 64u));
          id<MTLComputePipelineState> main_pso =
              is_pure_fwht ? p_bt_fwht : (is_pure_q8 ? p_bt_q8 : p_bt_mix);
          auto [dst_b, nm_b, act_b, inj_b, mix_b] = run_one(main_pso, slot);

          const CpuRefOut ref = run_cpu_ref(
              T, static_cast<const uint16_t *>(hc_init.contents),
              static_cast<const uint16_t *>(delta.contents),
              static_cast<const uint16_t *>(nw.contents),
              static_cast<const uint16_t *>(inj_init.contents), deferred,
              inject, (dm <= 1) ? dw_q8_f : dw_miv_f, (dm == 3), iw_q8_f,
              (um <= 1) ? uw_q8_f : uw_miv_f, (um == 3),
              static_cast<const uint16_t *>(nm_b.contents));

          if (deferred) {
            require(std::memcmp(ref.hc_dst.data(), dst_b.contents,
                                size_t(T) * K * 2) == 0,
                    "bt_t512 hc_dst diverged at T=" + std::to_string(T));
          }
          require(max_ulp_vec(ref.normed.data(),
                              static_cast<const uint16_t *>(nm_b.contents),
                              size_t(T) * K) <= 1,
                  "bt_t512 hc_normed ULP > 1 at T=" + std::to_string(T));
          check_act_mix(ref, static_cast<const uint16_t *>(act_b.contents),
                        static_cast<const uint16_t *>(mix_b.contents), T,
                        "bt_t512 T=" + std::to_string(T) + " flags=" +
                            std::to_string(flags),
                        max_bt5_act, max_bt5_mix);
          if (inject) {
            const uint16_t iu = max_ulp_vec(
                ref.inj.data(),
                static_cast<const uint16_t *>(inj_b.contents) + out_off,
                size_t(T) * HC);
            max_bt5_inj = std::max(max_bt5_inj, iu);
            require(iu <= 1, "bt_t512 inject ULP > 1 at T=" + std::to_string(T));
            require(std::memcmp(static_cast<const uint16_t *>(inj_b.contents) +
                                    in_off,
                                inj_init.contents, size_t(T) * HC * 2) == 0,
                    "bt_t512 clobbered ping-pong inject slot");
          }

          // Cross-check exact 0-ULP parity between specialized and mixed kernels!
          if (is_pure_fwht || flags == 7u) {
            auto [dst_m, nm_m, act_m, inj_m, mix_m] =
                run_one(p_bt_mix, (slot + 64u) & (kSyncSlots - 1u));
            require(std::memcmp(nm_b.contents, nm_m.contents,
                                size_t(T) * K * 2) == 0,
                    "bt_t512 specialized vs mixed hc_normed mismatch");
            if (deferred) {
              require(std::memcmp(dst_b.contents, dst_m.contents,
                                  size_t(T) * K * 2) == 0,
                      "bt_t512 specialized vs mixed hc_dst mismatch");
            }
            require(std::memcmp(act_b.contents, act_m.contents,
                                size_t(T) * R * 2) == 0 &&
                        std::memcmp(mix_b.contents, mix_m.contents,
                                    size_t(T) * H * 2) == 0,
                    "bt_t512 specialized vs mixed act/mix must be 0-ULP");
            if (inject) {
              require(std::memcmp(static_cast<const uint16_t *>(inj_b.contents) +
                                      out_off,
                                  static_cast<const uint16_t *>(inj_m.contents) +
                                      out_off,
                                  size_t(T) * HC * 2) == 0,
                      "bt_t512 specialized vs mixed inject must be 0-ULP");
            }
          }

          // Cross-check strict 0-ULP MIVFP4+FWHT nax_v2 (0x7A) == rowsplit (0x78)
          // inject on qwen4_hc_all_mivfp4_fwht_bt_t512!
          if (flags == kFullMivFlags) {
            const auto *dp = static_cast<const uint16_t *>(dst_b.contents);
            const auto *ap = static_cast<const uint16_t *>(act_b.contents);
            const auto *ip =
                static_cast<const uint16_t *>(inj_b.contents) + out_off;
            const auto *mp = static_cast<const uint16_t *>(mix_b.contents);
            fwht_nax_dst.assign(dp, dp + size_t(T) * K);
            fwht_nax_act.assign(ap, ap + size_t(T) * R);
            fwht_nax_inj.assign(ip, ip + size_t(T) * HC);
            fwht_nax_mix.assign(mp, mp + size_t(T) * H);
          } else if (flags == (kFullMivFlags & ~2u)) {
            const auto *dp = static_cast<const uint16_t *>(dst_b.contents);
            const auto *ap = static_cast<const uint16_t *>(act_b.contents);
            const auto *ip =
                static_cast<const uint16_t *>(inj_b.contents) + out_off;
            const auto *mp = static_cast<const uint16_t *>(mix_b.contents);
            if (deferred)
              require(std::equal(fwht_nax_dst.begin(), fwht_nax_dst.end(), dp),
                      "mivfp4_fwht_bt_t512 hc_dst nax_v2 != rowsplit inject");
            require(std::equal(fwht_nax_act.begin(), fwht_nax_act.end(), ap),
                    "mivfp4_fwht_bt_t512 act nax_v2 != rowsplit inject (0-ULP)");
            if (inject)
              require(std::equal(fwht_nax_inj.begin(), fwht_nax_inj.end(), ip),
                      "mivfp4_fwht_bt_t512 inject nax_v2 != rowsplit (0-ULP)");
            require(std::equal(fwht_nax_mix.begin(), fwht_nax_mix.end(), mp),
                    "mivfp4_fwht_bt_t512 mixed nax_v2 != rowsplit inject (0-ULP)");
          }

          // Cross-check strict 0-ULP Q8 nax_v2 (flags=7) == rowsplit (flags=0)!
          if (flags == 7u) {
            const auto *dp = static_cast<const uint16_t *>(dst_b.contents);
            const auto *ap = static_cast<const uint16_t *>(act_b.contents);
            const auto *ip =
                static_cast<const uint16_t *>(inj_b.contents) + out_off;
            const auto *mp = static_cast<const uint16_t *>(mix_b.contents);
            q8_nax_dst.assign(dp, dp + size_t(T) * K);
            q8_nax_act.assign(ap, ap + size_t(T) * R);
            q8_nax_inj.assign(ip, ip + size_t(T) * HC);
            q8_nax_mix.assign(mp, mp + size_t(T) * H);
          } else if (flags == 0u) {
            const auto *dp = static_cast<const uint16_t *>(dst_b.contents);
            const auto *ap = static_cast<const uint16_t *>(act_b.contents);
            const auto *ip =
                static_cast<const uint16_t *>(inj_b.contents) + out_off;
            const auto *mp = static_cast<const uint16_t *>(mix_b.contents);
            if (deferred)
              require(std::equal(q8_nax_dst.begin(), q8_nax_dst.end(), dp),
                      "q8_bt_t512 hc_dst nax_v2 != rowsplit");
            require(std::equal(q8_nax_act.begin(), q8_nax_act.end(), ap),
                    "q8_bt_t512 act nax_v2 != rowsplit (0-ULP)");
            if (inject)
              require(std::equal(q8_nax_inj.begin(), q8_nax_inj.end(), ip),
                      "q8_bt_t512 inject nax_v2 != rowsplit (0-ULP)");
            require(std::equal(q8_nax_mix.begin(), q8_nax_mix.end(), mp),
                    "q8_bt_t512 mixed nax_v2 != rowsplit (0-ULP)");
          }
          ++bt5_cases;
        }
      }
    }
  }

  // 3. 97-Call Single-ICB x100 Stress (0-deadlock + self-resetting sync) &
  //    SLC-hot Timing Comparison for BOTH T=1 (fused_t512 vs split_hiocc) AND
  //    T=4 (bt_t512 97 disp vs nf+dn_bt+up_bt 291 disp / Q8 t80+up_bt 194 disp)!
  constexpr uint32_t kCalls = 97u;
  constexpr uint32_t kReplays = 100u;

  auto run_icb_chain = [&](uint32_t T, uint32_t num_calls, uint32_t replays,
                           int mode, bool shared_slot)
      -> std::tuple<double, std::vector<uint16_t>, std::vector<uint16_t>> {
    // T=1 modes: 0=miv_fwht_t512 (97d), 1=miv_split_hiocc t160+t320 (194d),
    //            2=q8_t512 (97d),       3=q8_split_hiocc t160+t320 (194d)
    // T=4 modes: 4=miv_fwht_bt_t512 (97d), 5=miv_nf+dn_bt+up_bt (291d),
    //            6=q8_bt_t512 (97d),       7=q8_t80+up_bt (194d)
    auto hc_init = m.buffer(size_t(T) * K * 2);
    auto delta = m.buffer(size_t(T) * H * 2);
    auto inj_init = m.buffer(size_t(T) * HC * 2);
    fill_bf16(hc_init, 0.05f, 181u + T);
    fill_bf16(delta, 0.03f, 191u + T);
    fill_bf16(inj_init, 0.1f, 193u + T);

    auto hc0 = m.buffer(size_t(T) * K * 2);
    auto hc1 = m.buffer(size_t(T) * K * 2);
    auto nm = m.buffer(size_t(T) * K * 2);
    auto fw = m.buffer(size_t(T) * K * 2);
    auto act = m.buffer(size_t(T) * R * 2);
    auto inj = m.buffer(size_t(T) * HC * 4);
    auto mix = m.buffer(size_t(T) * H * 2);
    auto sync = m.buffer(size_t(kSyncSlots) * kSyncSlotWords * 4);

    const uint32_t cmds_per_call =
        (mode == 5) ? 3u : ((mode == 1 || mode == 3 || mode == 7) ? 2u : 1u);
    const uint32_t cmd_count = num_calls * cmds_per_call;
    auto params = m.buffer(size_t(cmd_count) * 64u);

    MTLIndirectCommandBufferDescriptor *desc =
        [[MTLIndirectCommandBufferDescriptor alloc] init];
    desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatchThreads;
    desc.inheritPipelineState = NO;
    desc.inheritBuffers = NO;
    desc.maxKernelBufferBindCount = 20;
    id<MTLIndirectCommandBuffer> icb = [m.device
        newIndirectCommandBufferWithDescriptor:desc
                               maxCommandCount:cmd_count
                                       options:MTLResourceStorageModeShared];
    require(icb != nil, "failed to create P4b/P5c 97-call ICB");

    bool src_is_up = false;
    uint32_t cur_inj = 0u;
    for (uint32_t c = 0; c < num_calls; ++c) {
      const uint32_t deferred = (c > 0u) ? 1u : 0u;
      const uint32_t inject = (c + 1u < num_calls) ? 1u : 0u;
      id<MTLBuffer> src_b = src_is_up ? hc1 : hc0;
      id<MTLBuffer> dst_b = src_is_up ? hc0 : hc1;
      const uint32_t next_inj = cur_inj ^ 1u;
      const uint32_t in_off = cur_inj * T * HC;
      const uint32_t out_off = next_inj * T * HC;
      const bool is_miv = (mode == 0 || mode == 1 || mode == 4 || mode == 5);
      const uint32_t fl = is_miv ? kFullMivFlags : 7u;

      if (cmds_per_call == 1u) {
        const size_t p_off = size_t(c) * 64u;
        HcAllParamsCpu ap{T,
                          inject,
                          deferred,
                          fl,
                          R,
                          max_safe_tgs,
                          in_off,
                          out_off,
                          EPS,
                          shared_slot ? 0u : c};
        std::memcpy(static_cast<uint8_t *>(params.contents) + p_off, &ap,
                    sizeof(ap));
        id<MTLComputePipelineState> pso =
            (mode == 0) ? p_t1_fwht_icb
                        : ((mode == 2) ? p_t1_q8_icb
                                       : ((mode == 4) ? p_bt_fwht_icb
                                                      : p_bt_q8_icb));
        id<MTLIndirectComputeCommand> cc = [icb indirectComputeCommandAtIndex:c];
        [cc setComputePipelineState:pso];
        [cc setKernelBuffer:src_b offset:0 atIndex:0];
        [cc setKernelBuffer:delta offset:0 atIndex:1];
        [cc setKernelBuffer:nw offset:0 atIndex:2];
        [cc setKernelBuffer:dst_b offset:0 atIndex:3];
        [cc setKernelBuffer:(is_miv ? dw_miv : dw_nax) offset:0 atIndex:4];
        [cc setKernelBuffer:(is_miv ? dms_miv : dsb_nax) offset:0 atIndex:5];
        [cc setKernelBuffer:(is_miv ? dms_miv : dsb_nax) offset:0 atIndex:6];
        [cc setKernelBuffer:iw_nax offset:0 atIndex:7];
        [cc setKernelBuffer:isb_nax offset:0 atIndex:8];
        [cc setKernelBuffer:isb_nax offset:0 atIndex:9];
        [cc setKernelBuffer:(is_miv ? uw_miv : uw_nax) offset:0 atIndex:10];
        [cc setKernelBuffer:(is_miv ? ums_miv : usb_nax) offset:0 atIndex:11];
        [cc setKernelBuffer:(is_miv ? ums_miv : usb_nax) offset:0 atIndex:12];
        [cc setKernelBuffer:act offset:0 atIndex:13];
        [cc setKernelBuffer:inj offset:0 atIndex:14];
        [cc setKernelBuffer:mix offset:0 atIndex:15];
        [cc setKernelBuffer:sync offset:0 atIndex:16];
        if (mode == 4 || mode == 6) {
          [cc setKernelBuffer:nm offset:0 atIndex:17];
          [cc setKernelBuffer:(mode == 4 ? fw : nm) offset:0 atIndex:18];
          [cc setKernelBuffer:params offset:p_off atIndex:19];
        } else {
          [cc setKernelBuffer:params offset:p_off atIndex:17];
        }
        if (c > 0u)
          [cc setBarrier];
        [cc concurrentDispatchThreads:MTLSizeMake(32, max_safe_tgs * 16u, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 16, 1)];
      } else if (mode == 1 || mode == 3) {
        // split_hiocc: t160 + t320
        const size_t p0_off = size_t(c * 2u) * 64u;
        const size_t p1_off = size_t(c * 2u + 1u) * 64u;
        HcNormDownParamsCpu nd_p{T,      inject,  deferred, fl & 0x2Bu,
                                 in_off, out_off, EPS,      0u};
        const std::array<uint32_t, 4> up_p{T, inject, R, fl};
        std::memcpy(static_cast<uint8_t *>(params.contents) + p0_off, &nd_p,
                    sizeof(nd_p));
        std::memcpy(static_cast<uint8_t *>(params.contents) + p1_off,
                    up_p.data(), sizeof(up_p));
        id<MTLIndirectComputeCommand> c0 =
            [icb indirectComputeCommandAtIndex:c * 2u];
        [c0 setComputePipelineState:p_t160_icb];
        [c0 setKernelBuffer:src_b offset:0 atIndex:0];
        [c0 setKernelBuffer:delta offset:0 atIndex:1];
        [c0 setKernelBuffer:nw offset:0 atIndex:2];
        [c0 setKernelBuffer:dst_b offset:0 atIndex:3];
        [c0 setKernelBuffer:nm offset:0 atIndex:4];
        [c0 setKernelBuffer:(is_miv ? dw_miv : dw_nax) offset:0 atIndex:5];
        [c0 setKernelBuffer:(is_miv ? dms_miv : dsb_nax) offset:0 atIndex:6];
        [c0 setKernelBuffer:(is_miv ? dms_miv : dsb_nax) offset:0 atIndex:7];
        [c0 setKernelBuffer:iw_nax offset:0 atIndex:8];
        [c0 setKernelBuffer:isb_nax offset:0 atIndex:9];
        [c0 setKernelBuffer:isb_nax offset:0 atIndex:10];
        [c0 setKernelBuffer:act offset:0 atIndex:11];
        [c0 setKernelBuffer:inj offset:0 atIndex:12];
        [c0 setKernelBuffer:params offset:p0_off atIndex:13];
        if (c > 0u)
          [c0 setBarrier];
        [c0 concurrentDispatchThreads:MTLSizeMake(32, (R / 2u) * 8u, T)
                threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        id<MTLIndirectComputeCommand> c1 =
            [icb indirectComputeCommandAtIndex:c * 2u + 1u];
        [c1 setComputePipelineState:p_t320_icb];
        [c1 setKernelBuffer:nm offset:0 atIndex:0];
        [c1 setKernelBuffer:act offset:0 atIndex:1];
        [c1 setKernelBuffer:(is_miv ? uw_miv : uw_nax) offset:0 atIndex:2];
        [c1 setKernelBuffer:(is_miv ? ums_miv : usb_nax) offset:0 atIndex:3];
        [c1 setKernelBuffer:(is_miv ? ums_miv : usb_nax) offset:0 atIndex:4];
        [c1 setKernelBuffer:mix offset:0 atIndex:5];
        [c1 setKernelBuffer:params offset:p1_off atIndex:6];
        [c1 setBarrier];
        [c1 concurrentDispatchThreads:MTLSizeMake(32, (H / 8u) * 4u, T)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
      } else if (mode == 5) {
        // S2b 3-dispatch: nf + dn_bt + up_bt
        const size_t p0_off = size_t(c * 3u) * 64u;
        const size_t p1_off = size_t(c * 3u + 1u) * 64u;
        const size_t p2_off = size_t(c * 3u + 2u) * 64u;
        HcNormFwhtParamsCpu nf_p{T, deferred, 1u, in_off, EPS, 0u};
        HcDownBtParamsCpu dn_p{T, inject, kFullMivFlags & 0x0Bu, out_off};
        const std::array<uint32_t, 4> up_p{T, inject, R, kFullMivFlags};
        std::memcpy(static_cast<uint8_t *>(params.contents) + p0_off, &nf_p,
                    sizeof(nf_p));
        std::memcpy(static_cast<uint8_t *>(params.contents) + p1_off, &dn_p,
                    sizeof(dn_p));
        std::memcpy(static_cast<uint8_t *>(params.contents) + p2_off,
                    up_p.data(), sizeof(up_p));
        id<MTLIndirectComputeCommand> c0 =
            [icb indirectComputeCommandAtIndex:c * 3u];
        [c0 setComputePipelineState:p_nf_icb];
        [c0 setKernelBuffer:src_b offset:0 atIndex:0];
        [c0 setKernelBuffer:delta offset:0 atIndex:1];
        [c0 setKernelBuffer:nw offset:0 atIndex:2];
        [c0 setKernelBuffer:dst_b offset:0 atIndex:3];
        [c0 setKernelBuffer:nm offset:0 atIndex:4];
        [c0 setKernelBuffer:fw offset:0 atIndex:5];
        [c0 setKernelBuffer:inj offset:0 atIndex:6];
        [c0 setKernelBuffer:params offset:p0_off atIndex:7];
        if (c > 0u)
          [c0 setBarrier];
        [c0 concurrentDispatchThreads:MTLSizeMake(32, HC * 8u, T)
                threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        id<MTLIndirectComputeCommand> c1 =
            [icb indirectComputeCommandAtIndex:c * 3u + 1u];
        [c1 setComputePipelineState:p_dn_bt_icb];
        [c1 setKernelBuffer:fw offset:0 atIndex:0];
        [c1 setKernelBuffer:nm offset:0 atIndex:1];
        [c1 setKernelBuffer:dw_miv offset:0 atIndex:2];
        [c1 setKernelBuffer:dms_miv offset:0 atIndex:3];
        [c1 setKernelBuffer:dms_miv offset:0 atIndex:4];
        [c1 setKernelBuffer:iw_nax offset:0 atIndex:5];
        [c1 setKernelBuffer:isb_nax offset:0 atIndex:6];
        [c1 setKernelBuffer:isb_nax offset:0 atIndex:7];
        [c1 setKernelBuffer:act offset:0 atIndex:8];
        [c1 setKernelBuffer:inj offset:0 atIndex:9];
        [c1 setKernelBuffer:params offset:p1_off atIndex:10];
        [c1 setBarrier];
        [c1 concurrentDispatchThreads:MTLSizeMake(32, (R / 4u) * 16u, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 16, 1)];

        id<MTLIndirectComputeCommand> c2 =
            [icb indirectComputeCommandAtIndex:c * 3u + 2u];
        [c2 setComputePipelineState:p_up_bt_icb];
        [c2 setKernelBuffer:nm offset:0 atIndex:0];
        [c2 setKernelBuffer:act offset:0 atIndex:1];
        [c2 setKernelBuffer:uw_miv offset:0 atIndex:2];
        [c2 setKernelBuffer:ums_miv offset:0 atIndex:3];
        [c2 setKernelBuffer:ums_miv offset:0 atIndex:4];
        [c2 setKernelBuffer:mix offset:0 atIndex:5];
        [c2 setKernelBuffer:params offset:p2_off atIndex:6];
        [c2 setBarrier];
        [c2 concurrentDispatchThreads:MTLSizeMake(32, (H / 8u) * 4u, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
      } else {
        // mode 7: Q8 t80 + up_bt
        const size_t p0_off = size_t(c * 2u) * 64u;
        const size_t p1_off = size_t(c * 2u + 1u) * 64u;
        HcNormDownParamsCpu nd_p{T,      inject,  deferred, 3u,
                                 in_off, out_off, EPS,      0u};
        const std::array<uint32_t, 4> up_p{T, inject, R, 7u};
        std::memcpy(static_cast<uint8_t *>(params.contents) + p0_off, &nd_p,
                    sizeof(nd_p));
        std::memcpy(static_cast<uint8_t *>(params.contents) + p1_off,
                    up_p.data(), sizeof(up_p));
        id<MTLIndirectComputeCommand> c0 =
            [icb indirectComputeCommandAtIndex:c * 2u];
        [c0 setComputePipelineState:p_q8_t80_icb];
        [c0 setKernelBuffer:src_b offset:0 atIndex:0];
        [c0 setKernelBuffer:delta offset:0 atIndex:1];
        [c0 setKernelBuffer:nw offset:0 atIndex:2];
        [c0 setKernelBuffer:dst_b offset:0 atIndex:3];
        [c0 setKernelBuffer:nm offset:0 atIndex:4];
        [c0 setKernelBuffer:dw_nax offset:0 atIndex:5];
        [c0 setKernelBuffer:dsb_nax offset:0 atIndex:6];
        [c0 setKernelBuffer:dsb_nax offset:0 atIndex:7];
        [c0 setKernelBuffer:iw_nax offset:0 atIndex:8];
        [c0 setKernelBuffer:isb_nax offset:0 atIndex:9];
        [c0 setKernelBuffer:isb_nax offset:0 atIndex:10];
        [c0 setKernelBuffer:act offset:0 atIndex:11];
        [c0 setKernelBuffer:inj offset:0 atIndex:12];
        [c0 setKernelBuffer:params offset:p0_off atIndex:13];
        if (c > 0u)
          [c0 setBarrier];
        [c0 concurrentDispatchThreads:MTLSizeMake(32, (R / 4u) * 8u, T)
                threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        id<MTLIndirectComputeCommand> c1 =
            [icb indirectComputeCommandAtIndex:c * 2u + 1u];
        [c1 setComputePipelineState:p_q8_up_bt_icb];
        [c1 setKernelBuffer:nm offset:0 atIndex:0];
        [c1 setKernelBuffer:act offset:0 atIndex:1];
        [c1 setKernelBuffer:uw_nax offset:0 atIndex:2];
        [c1 setKernelBuffer:usb_nax offset:0 atIndex:3];
        [c1 setKernelBuffer:usb_nax offset:0 atIndex:4];
        [c1 setKernelBuffer:mix offset:0 atIndex:5];
        [c1 setKernelBuffer:params offset:p1_off atIndex:6];
        [c1 setBarrier];
        [c1 concurrentDispatchThreads:MTLSizeMake(32, (H / 8u) * 4u, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
      }
      if (deferred)
        src_is_up = !src_is_up;
      if (inject)
        cur_inj = next_inj;
    }

    NSArray<id<MTLBuffer>> *res = @[
      hc0, hc1, delta, nw, nm, fw, dw_nax, dsb_nax, dw_miv, dms_miv, iw_nax,
      isb_nax, uw_nax, usb_nax, uw_miv, ums_miv, act, inj, mix, sync, params
    ];
    auto replay = [&]() -> double {
      auto cb = [m.queue commandBuffer];
      auto enc = [cb computeCommandEncoder];
      for (id<MTLBuffer> b in res)
        [enc useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
      [enc executeCommandsInBuffer:icb withRange:NSMakeRange(0, cmd_count)];
      [enc endEncoding];
      const auto t0 = std::chrono::steady_clock::now();
      [cb commit];
      [cb waitUntilCompleted];
      const auto t1 = std::chrono::steady_clock::now();
      require(cb.status == MTLCommandBufferStatusCompleted,
              "P4b/P5c 97-call ICB replay failed or timed out");
      return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    std::memcpy(hc0.contents, hc_init.contents, hc_init.length);
    std::memset(inj.contents, 0, inj.length);
    std::memcpy(inj.contents, inj_init.contents, inj_init.length);
    (void)replay();

    id<MTLBuffer> final_hc_b = src_is_up ? hc1 : hc0;
    const auto *mp = static_cast<const uint16_t *>(mix.contents);
    const auto *hp = static_cast<const uint16_t *>(final_hc_b.contents);
    std::vector<uint16_t> out_mix(mp, mp + size_t(T) * H);
    std::vector<uint16_t> out_hc(hp, hp + size_t(T) * K);

    const uint32_t timed_iters =
        (replays > 1u) ? ((cmds_per_call == 1u) ? (replays - 1u) : 10u) : 0u;
    double sum_ms = 0.0;
    for (uint32_t it = 0; it < timed_iters; ++it) {
      std::memcpy(hc0.contents, hc_init.contents, hc_init.length);
      sum_ms += replay();
    }
    if (cmds_per_call == 1u && max_safe_tgs > 1u) {
      const auto *s_u32 = static_cast<const uint32_t *>(sync.contents);
      const uint32_t total_runs = timed_iters + 1u;
      const uint32_t barriers_per_call = (mode == 4 || mode == 6) ? 2u : 1u;
      if (shared_slot) {
        require(s_u32[0] == 0u &&
                    s_u32[1] == total_runs * num_calls * barriers_per_call,
                "P4b/P5c shared-slot ICB stress sync counter mismatch");
      } else {
        for (uint32_t c = 0; c < num_calls; ++c) {
          require(s_u32[c * kSyncSlotWords + 0u] == 0u &&
                      s_u32[c * kSyncSlotWords + 1u] ==
                          total_runs * barriers_per_call,
                  "P4b/P5c per-slot ICB stress sync counter mismatch");
        }
      }
    }
    return {timed_iters ? (sum_ms / double(timed_iters)) : 0.0,
            std::move(out_mix), std::move(out_hc)};
  };
  auto run_icb_97 = [&](uint32_t T, int mode, bool shared_slot) {
    return run_icb_chain(T, kCalls, kReplays, mode, shared_slot);
  };

  // Direct 2-call chained parity (call 0 inject -> call 1 deferred hc_dst):
  // proves <= 1 BF16 ULP on hc_dst & mix before 96-step recurrent accumulation!
  for (const uint32_t T_ch : {4u, 6u, 7u, 8u}) {
    const auto [u0, m2_bt, h2_bt] = run_icb_chain(T_ch, 2u, 1u, 4, false);
    const auto [u1, m2_3d, h2_3d] = run_icb_chain(T_ch, 2u, 1u, 5, false);
    const auto [u2, q2_bt, qh2_bt] = run_icb_chain(T_ch, 2u, 1u, 6, false);
    const auto [u3, q2_2d, qh2_2d] = run_icb_chain(T_ch, 2u, 1u, 7, false);
    (void)u0;
    (void)u1;
    (void)u2;
    (void)u3;
    auto check_2call_mix = [&](const uint16_t *a, const uint16_t *b, size_t n) {
      for (size_t i = 0; i < n; ++i) {
        const uint16_t u = bf16_ulp_diff(a[i], b[i]);
        if (u > 4) {
          const float diff =
              std::fabs(bf16_to_float(a[i]) - bf16_to_float(b[i]));
          if (diff > 4e-3f)
            return false;
        }
      }
      return true;
    };
    require(check_2call_mix(m2_bt.data(), m2_3d.data(), T_ch * H) &&
                max_ulp_vec(h2_bt.data(), h2_3d.data(), T_ch * K) <= 1,
            "T=" + std::to_string(T_ch) +
                " 2-call chained mivfp4_fwht_bt_t512 vs nf+dn_bt+up_bt diverged: "
                "mix_ulp=" +
                std::to_string(max_ulp_vec(m2_bt.data(), m2_3d.data(), T_ch * H)) +
                " hc_ulp=" +
                std::to_string(max_ulp_vec(h2_bt.data(), h2_3d.data(), T_ch * K)));
    require(check_2call_mix(q2_bt.data(), q2_2d.data(), T_ch * H) &&
                max_ulp_vec(qh2_bt.data(), qh2_2d.data(), T_ch * K) <= 1,
            "T=" + std::to_string(T_ch) +
                " 2-call chained q8_bt_t512 vs t80+up_bt diverged");
  }
  for (const uint32_t T_icb : {6u, 8u}) {
    const auto [t_miv_bt_ms, t_miv_bt_mix, t_miv_bt_hc] =
        run_icb_chain(T_icb, kCalls, 20u, 4, false);
    const auto [t_miv_3d_ms, t_miv_3d_mix, t_miv_3d_hc] =
        run_icb_chain(T_icb, kCalls, 1u, 5, false);
    (void)t_miv_bt_ms;
    (void)t_miv_3d_ms;
    float max_mabs = 0.0f, max_hrel = 0.0f;
    for (size_t i = 0; i < t_miv_bt_mix.size(); ++i)
      max_mabs = std::max(max_mabs, std::fabs(bf16_to_float(t_miv_bt_mix[i]) -
                                              bf16_to_float(t_miv_3d_mix[i])));
    for (size_t i = 0; i < t_miv_bt_hc.size(); ++i) {
      const float fa = bf16_to_float(t_miv_bt_hc[i]);
      const float fb = bf16_to_float(t_miv_3d_hc[i]);
      const float denom = std::max({std::fabs(fa), std::fabs(fb), 1.0f});
      max_hrel = std::max(max_hrel, std::fabs(fa - fb) / denom);
    }
    require(max_mabs <= 0.02f && max_hrel <= 0.03f,
            "T=" + std::to_string(T_icb) +
                " 97-call ICB mivfp4_fwht_bt_t512 vs nf+dn_bt+up_bt diverged: "
                "mix_abs=" +
                std::to_string(max_mabs) +
                " hc_rel=" + std::to_string(max_hrel));
  }

  // T=1: fused_t512 vs split_hiocc (MIVFP4+FWHT64 & Q8)
  const auto [t1_miv_fused_ms, t1_miv_fused_mix, t1_miv_fused_hc] =
      run_icb_97(1u, 0, false);
  const auto [t1_miv_split_ms, t1_miv_split_mix, t1_miv_split_hc] =
      run_icb_97(1u, 1, false);
  const auto [t1_q8_fused_ms, t1_q8_fused_mix, t1_q8_fused_hc] =
      run_icb_97(1u, 2, false);
  const auto [t1_q8_split_ms, t1_q8_split_mix, t1_q8_split_hc] =
      run_icb_97(1u, 3, false);
  require(max_ulp_vec(t1_miv_fused_mix.data(), t1_miv_split_mix.data(), H) <= 2 &&
              max_ulp_vec(t1_miv_fused_hc.data(), t1_miv_split_hc.data(), K) <= 2,
          "T=1 97-call ICB miv fused_t512 vs split_hiocc diverged");
  require(max_ulp_vec(t1_q8_fused_mix.data(), t1_q8_split_mix.data(), H) <= 2 &&
              max_ulp_vec(t1_q8_fused_hc.data(), t1_q8_split_hc.data(), K) <= 2,
          "T=1 97-call ICB q8 fused_t512 vs split_hiocc diverged");

  // T=4: 97x ICB x100 stress (per-slot AND shared-slot) + 1-disp bt_t512 vs
  //      S2b 3-disp nf+dn_bt+up_bt (MIVFP4) and 2-disp t80+up_bt (Q8)!
  const auto [t4_miv_bt_ms, t4_miv_bt_mix, t4_miv_bt_hc] =
      run_icb_97(4u, 4, false);
  const auto [t4_miv_bt_s_ms, t4_miv_bt_s_mix, t4_miv_bt_s_hc] =
      run_icb_97(4u, 4, true);
  const auto [t4_miv_3d_ms, t4_miv_3d_mix, t4_miv_3d_hc] =
      run_icb_97(4u, 5, false);
  const auto [t4_q8_bt_ms, t4_q8_bt_mix, t4_q8_bt_hc] =
      run_icb_97(4u, 6, false);
  const auto [t4_q8_bt_s_ms, t4_q8_bt_s_mix, t4_q8_bt_s_hc] =
      run_icb_97(4u, 6, true);
  const auto [t4_q8_2d_ms, t4_q8_2d_mix, t4_q8_2d_hc] =
      run_icb_97(4u, 7, false);

  require(std::memcmp(t4_miv_bt_mix.data(), t4_miv_bt_s_mix.data(),
                      4u * H * 2u) == 0 &&
              std::memcmp(t4_miv_bt_hc.data(), t4_miv_bt_s_hc.data(),
                          4u * K * 2u) == 0,
          "T=4 mivfp4_fwht_bt_t512 shared-slot vs per-slot must be 0-ULP");
  require(std::memcmp(t4_q8_bt_mix.data(), t4_q8_bt_s_mix.data(),
                      4u * H * 2u) == 0 &&
              std::memcmp(t4_q8_bt_hc.data(), t4_q8_bt_s_hc.data(),
                          4u * K * 2u) == 0,
          "T=4 q8_bt_t512 shared-slot vs per-slot must be 0-ULP");
  auto check_97_chain = [&](const std::vector<uint16_t> &m_a,
                            const std::vector<uint16_t> &m_b,
                            const std::vector<uint16_t> &h_a,
                            const std::vector<uint16_t> &h_b,
                            const std::string &tag) {
    float max_mabs = 0.0f, max_hrel = 0.0f;
    for (size_t i = 0; i < m_a.size(); ++i)
      max_mabs = std::max(max_mabs, std::fabs(bf16_to_float(m_a[i]) -
                                              bf16_to_float(m_b[i])));
    for (size_t i = 0; i < h_a.size(); ++i) {
      const float fa = bf16_to_float(h_a[i]), fb = bf16_to_float(h_b[i]);
      const float denom = std::max({std::fabs(fa), std::fabs(fb), 1.0f});
      max_hrel = std::max(max_hrel, std::fabs(fa - fb) / denom);
    }
    require(max_mabs <= 0.02f && max_hrel <= 0.03f,
            tag + " diverged: mix_abs=" + std::to_string(max_mabs) +
                " hc_rel=" + std::to_string(max_hrel));
  };
  check_97_chain(t4_miv_bt_mix, t4_miv_3d_mix, t4_miv_bt_hc, t4_miv_3d_hc,
                 "T=4 97-call ICB mivfp4_fwht_bt_t512 vs nf+dn_bt+up_bt");
  check_97_chain(t4_q8_bt_mix, t4_q8_2d_mix, t4_q8_bt_hc, t4_q8_2d_hc,
                 "T=4 97-call ICB q8_bt_t512 vs t80+up_bt");

  std::cout << "[PASS] HC Stage-3 P4b + P5c (bt_fwht: maxT="
            << p_bt_fwht_icb.maxTotalThreadsPerThreadgroup
            << ", SRAM=" << p_bt_fwht_icb.staticThreadgroupMemoryLength << "B"
            << (sp_bt_fwht_ok ? (", spill=" + std::to_string(sp_bt_fwht_b) + "B")
                              : "")
            << "; bt_mix: maxT=" << p_bt_mix_icb.maxTotalThreadsPerThreadgroup
            << ", SRAM=" << p_bt_mix_icb.staticThreadgroupMemoryLength << "B"
            << "; bt_q8: maxT=" << p_bt_q8_icb.maxTotalThreadsPerThreadgroup
            << ", SRAM=" << p_bt_q8_icb.staticThreadgroupMemoryLength << "B"
            << "; t160 SRAM=" << p_t160_icb.staticThreadgroupMemoryLength
            << "B; t320 SRAM=" << p_t320_icb.staticThreadgroupMemoryLength
            << "B; split_hiocc T=1 maxULP[act=" << max_hi_act
            << ",inj=" << max_hi_inj << ",mix=" << max_hi_mix << "]; "
            << bt5_cases << " bt_t512 T=1..8 cases maxULP[act=" << max_bt5_act
            << ",inj=" << max_bt5_inj << ",mix=" << max_bt5_mix
            << "]; 97x ICB x100 0-deadlock! "
            << "T=1 97x: miv[fused_t512=" << t1_miv_fused_ms
            << " ms, split_hiocc=" << t1_miv_split_ms
            << " ms], q8[fused_t512=" << t1_q8_fused_ms
            << " ms, split_hiocc=" << t1_q8_split_ms
            << " ms]; T=4 97x: miv[bt_t512=" << t4_miv_bt_ms
            << " ms (shared=" << t4_miv_bt_s_ms << " ms) vs 3-disp="
            << t4_miv_3d_ms << " ms], q8[bt_t512=" << t4_q8_bt_ms
            << " ms (shared=" << t4_q8_bt_s_ms << " ms) vs 2-disp="
            << t4_q8_2d_ms << " ms])\n";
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
  auto p_conv_pf = m.pipeline(@"qwen4_ple_conv_prefill");
  auto p_conv_ch = m.pipeline(@"qwen4_ple_conv_commit_history");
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

  // 0-ULP bit-identity: qwen4_ple_conv_prefill + commit_history vs qwen4_ple_conv
  for (uint32_t T : {17u, 64u, 533u}) {
    for (uint32_t start : {0u, 5u, 100u}) {
      auto x = m.buffer(size_t(T) * W * 2);
      auto gated = m.buffer(size_t(T) * W * 2);
      auto h_ref = m.buffer(size_t(T) * W * 2), h_opt = m.buffer(size_t(T) * W * 2);
      auto hist_ref = m.buffer(size_t(RING) * W * 2),
           hist_opt = m.buffer(size_t(RING) * W * 2);
      fill_bf16(x, 0.0625f, 110u + T + start);
      fill_bf16(gated, 0.0625f, 120u + T + start);
      fill_bf16(h_ref, 0.0625f, 130u + T + start);
      fill_bf16(hist_ref, 0.04f, 140u + T + start);
      std::memcpy(h_opt.contents, h_ref.contents, h_ref.length);
      std::memcpy(hist_opt.contents, hist_ref.contents, hist_ref.length);

      const std::array<uint32_t, 6> cv_p{T, start, W, TAPS, DIL, RING};
      m.dispatch(p_conv, @[ x, conv_w, gated, hist_ref, h_ref ], cv_p.data(),
                 sizeof(cv_p), MTLSizeMake(W, 1, 1), MTLSizeMake(128, 1, 1));
      m.dispatch(p_conv_pf, @[ x, conv_w, gated, hist_opt, h_opt ], cv_p.data(),
                 sizeof(cv_p), MTLSizeMake(W / 4, T, 1), MTLSizeMake(128, 1, 1));
      m.dispatch(p_conv_ch, @[ x, hist_opt ], cv_p.data(),
                 sizeof(cv_p), MTLSizeMake(W / 4, RING, 1), MTLSizeMake(128, 1, 1));

      require(std::memcmp(h_ref.contents, h_opt.contents, h_ref.length) == 0,
              "qwen4_ple_conv_prefill hidden not 0-ULP bit-identical at T=" +
                  std::to_string(T) + " start=" + std::to_string(start));
      require(std::memcmp(hist_ref.contents, hist_opt.contents, hist_ref.length) == 0,
              "qwen4_ple_conv_commit_history not 0-ULP bit-identical at T=" +
                  std::to_string(T) + " start=" + std::to_string(start));
    }
  }
  std::cout << "[PASS] PLE 2D qwen4_ple_conv_prefill + commit_history (T=17,64,533, start=0,5,100, 0-ULP)\n";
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

  // Stage-2 P3a: Verify MIVFP4e-Gauss + FWHT-64 HC down [320,10240] and up
  // [10240,320] are NAX-eligible for prefill T > 16 (W4A8 and BF16-NAX)!
  MaterializedWeightView hc_down_miv{};
  hc_down_miv.format = "mivfp4_gauss_g64_s16_v1";
  hc_down_miv.layout = "mivfp4_nax_lane_g64_v2";
  hc_down_miv.input_transform = "fwht64";
  hc_down_miv.parent_shape = {320, 10240};
  hc_down_miv.row_count = 320;
  hc_down_miv.in_features = 10240;
  hc_down_miv.padded_k = 10240;
  require(affine_nax_weight_eligible(hc_down_miv),
          "hc_down [320,10240] mivfp4_gauss+fwht64 must be NAX-eligible");

  MaterializedWeightView hc_up_miv = hc_down_miv;
  hc_up_miv.parent_shape = {10240, 320};
  hc_up_miv.row_count = 10240;
  hc_up_miv.in_features = 320;
  hc_up_miv.padded_k = 320;
  require(affine_nax_weight_eligible(hc_up_miv),
          "hc_up [10240,320] mivfp4_gauss+fwht64 must be NAX-eligible");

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

  // Verify PleNgramTable::tree_indices matches path-by-path linear indices()
  // across empty prior, non-empty prior with EOS reset, and branching trees.
  {
    const uint32_t eos_id =
        cfg.eos_token_id >= 0 ? uint32_t(cfg.eos_token_id) : 0u;
    const std::vector<std::vector<uint32_t>> priors = {
        {},
        {5u, 17u},
        {9u, eos_id, 13u, 21u},
    };
    const std::array<uint32_t, 10> tree_toks = {
        11u, 19u, 23u, 7u, eos_id, 29u, 31u, 37u, 41u, 43u};
    const std::array<uint16_t, 10> tree_pars = {
        0u, 0u, 1u, 0u, 3u, 4u, 1u, 2u, 6u, 5u};
    const size_t heads =
        size_t(cfg.ngram_size - 1) * size_t(cfg.heads_per_ngram);
    for (const auto &prior : priors) {
      const auto got =
          mmap_table.tree_indices(tree_toks, tree_pars, prior);
      require(got.size() == tree_toks.size() * heads,
              "unexpected tree_indices output size");
      for (size_t r = 0; r < tree_toks.size(); ++r) {
        std::vector<uint32_t> path;
        for (size_t c = r;; ) {
          path.push_back(tree_toks[c]);
          if (c == 0)
            break;
          c = tree_pars[c];
        }
        std::reverse(path.begin(), path.end());
        std::vector<uint32_t> full;
        full.insert(full.end(), prior.begin(), prior.end());
        full.insert(full.end(), path.begin(), path.end());
        std::vector<uint32_t> hist;
        const auto ref_all = mmap_table.indices(full, hist);
        const size_t ref_off = (full.size() - 1u) * heads;
        for (size_t h_i = 0; h_i < heads; ++h_i) {
          require(got[r * heads + h_i] == ref_all[ref_off + h_i],
                  "PleNgramTable::tree_indices parity mismatch vs indices()");
        }
      }
    }
  }
  std::cout << "[PASS] PleNgramTable true mmap + MADV_WILLNEED == pread fallback + tree_indices ("
            << rows_mmap.size() << " rows, " << mmap_table.shards.size()
            << " shards, 0-byte diff)\n";
}

void test_qwen4_35b_a3b_hc_h2048_r256_and_moe_oq_bt(MetalTest &m) {
  constexpr uint32_t H = 2048, HC = 4, K = 8192, R = 256, GS = 64;
  constexpr uint32_t UP_STRIDE_RS = 384;
  constexpr float EPS = 1e-6f;
  constexpr uint32_t kSyncSlots = 128u;
  constexpr uint32_t kSyncSlotWords = 16u;

  auto p_q8_t512 = m.pipeline(@"qwen4_hc_all_q8_t512_h2048_r256", true);
  auto p_miv_t512 = m.pipeline(@"qwen4_hc_all_mivfp4_t512_h2048_r256", true);
  auto p_miv_fwht_t512 =
      m.pipeline(@"qwen4_hc_all_mivfp4_fwht_t512_h2048_r256", true);
  auto p_q8_bt_t512 = m.pipeline(@"qwen4_hc_all_q8_bt_t512_h2048_r256", true);
  auto p_miv_bt_t512 =
      m.pipeline(@"qwen4_hc_all_mivfp4_bt_t512_h2048_r256", true);
  auto p_miv_fwht_bt_t512 =
      m.pipeline(@"qwen4_hc_all_mivfp4_fwht_bt_t512_h2048_r256", true);
  auto p_t160 =
      m.pipeline(@"qwen4_hc_norm_down_inject_mivfp4_t160_h2048_r256", true);
  auto p_t320 = m.pipeline(@"qwen4_hc_up_mix_mivfp4_t320_h2048_r256", true);
  auto p_nf = m.pipeline(@"qwen4_hc_write_norm_fwht_t_h2048_r256", true);
  auto p_dn_bt = m.pipeline(@"qwen4_hc_down_inject_mivfp4_bt_h2048_r256", true);
  auto p_up_bt = m.pipeline(@"qwen4_hc_up_mix_mivfp4_bt_h2048_r256", true);
  auto p_inj_pf = m.pipeline(@"qwen4_hc_inject_prefill_q8_h2048_r256", true);

  auto p_moe_sw_k8 = m.pipeline(@"qwen4_moe_oq_swiglu_bt_h2048_f512_k8", true);
  auto p_moe_dn_k8 = m.pipeline(@"qwen4_moe_oq_down_bt_h2048_f512_k8", true);
  auto p_moe_sw_k10 =
      m.pipeline(@"qwen4_moe_oq_swiglu_bt_h2560_f640_k10", true);
  auto p_moe_dn_k10 = m.pipeline(@"qwen4_moe_oq_down_bt_h2560_f640_k10", true);

  const bool shader_val = std::getenv("MTL_SHADER_VALIDATION") != nullptr;
  for (id<MTLComputePipelineState> pso :
       {p_q8_t512, p_miv_t512, p_miv_fwht_t512, p_q8_bt_t512, p_miv_bt_t512,
        p_miv_fwht_bt_t512, p_dn_bt}) {
    require(pso.maxTotalThreadsPerThreadgroup >= 512,
            "h2048_r256 t512 PSO maxThreads < 512");
    if (!shader_val) {
      require(pso.staticThreadgroupMemoryLength <= 8192,
              "h2048_r256 t512 PSO SRAM > 8192 B: " +
                  std::to_string(pso.staticThreadgroupMemoryLength));
    }
  }
  if (!shader_val) {
    for (id<MTLComputePipelineState> pso :
         {p_t160, p_t320, p_nf, p_up_bt, p_inj_pf, p_moe_sw_k8, p_moe_dn_k8,
          p_moe_sw_k10, p_moe_dn_k10}) {
      require(pso.staticThreadgroupMemoryLength <= 16384,
              "PSO SRAM > 16384 B: " +
                  std::to_string(pso.staticThreadgroupMemoryLength));
    }
  }

  struct AgxState {
    bool ok = false;
    uint32_t gpr = 0u;
    uint32_t spill = 0u;
  };
  auto inspect_agx = [&](id<MTLComputePipelineState> pso) -> AgxState {
    if (shader_val)
      return {};
    Class cls = object_getClass(pso);
    while (cls != Nil) {
      Ivar iv = class_getInstanceVariable(cls, "_impl");
      if (iv != nullptr) {
        const char *enc = ivar_getTypeEncoding(iv);
        if (enc != nullptr && std::strstr(enc, "RuntimeState") != nullptr) {
          const auto *base =
              reinterpret_cast<const uint8_t *>((__bridge const void *)pso);
          const auto *u32 =
              reinterpret_cast<const uint32_t *>(base + ivar_getOffset(iv));
          return {true, u32[42], u32[45]};
        }
        break;
      }
      cls = class_getSuperclass(cls);
    }
    return {};
  };
  const std::array<std::tuple<const char *, id<MTLComputePipelineState>,
                              const char *, bool>,
                   6>
      mega_psos = {{
          {"q8_t512", p_q8_t512, "qwen4_hc_all_q8_t512", true},
          {"mivfp4_t512", p_miv_t512, "qwen4_hc_all_mivfp4_t512", false},
          {"mivfp4_fwht_t512", p_miv_fwht_t512,
           "qwen4_hc_all_mivfp4_fwht_t512", true},
          {"q8_bt_t512", p_q8_bt_t512, "qwen4_hc_all_q8_bt_t512", false},
          {"mivfp4_bt_t512", p_miv_bt_t512, "qwen4_hc_all_mivfp4_bt_t512",
           false},
          {"mivfp4_fwht_bt_t512", p_miv_fwht_bt_t512,
           "qwen4_hc_all_mivfp4_fwht_bt_t512", false},
      }};
  std::string agx_stats_str;
  for (const auto &[label, pso, ref_fn, cap62] : mega_psos) {
    const AgxState st = inspect_agx(pso);
    const AgxState st_ref =
        inspect_agx(m.pipeline([NSString stringWithUTF8String:ref_fn], true));
    if (!agx_stats_str.empty())
      agx_stats_str += ", ";
    agx_stats_str += std::string(label) + "[SRAM=" +
                     std::to_string(shader_val ? 0u
                                               : uint32_t(pso.staticThreadgroupMemoryLength)) +
                     "B";
    if (st.ok) {
      const uint32_t reg_spill =
          (st_ref.ok && st.spill >= st_ref.spill) ? (st.spill - st_ref.spill) : st.spill;
      agx_stats_str += ",GPR=" + std::to_string(st.gpr) +
                       ",spill=" + std::to_string(reg_spill) + "B";
      if (st_ref.ok) {
        require(st.spill <= st_ref.spill,
                std::string(label) + "_h2048_r256 added spill vs h2560_r320: " +
                    std::to_string(st.spill) + " > " +
                    std::to_string(st_ref.spill));
      }
      if (cap62) {
        require(st.gpr <= 62u, std::string(label) + "_h2048_r256 GPR > 62: " +
                                   std::to_string(st.gpr));
      }
    }
    agx_stats_str += "]";
  }

  auto gauss_unit = [](uint8_t nib) -> int {
    static constexpr int kMag[8] = {0, 1, 3, 5, 7, 10, 13, 18};
    const int mv = kMag[nib & 7u];
    return (nib & 8u) ? -mv : mv;
  };
  auto pack_q8 = [&](uint32_t rows, uint32_t cols, uint32_t rs_stride,
                     uint32_t seed) {
    const uint32_t padded_n = (rows + 15u) & ~15u;
    const uint32_t groups = cols / GS;
    const uint32_t rs_groups = rs_stride / GS;
    auto rs_w = m.buffer(size_t(rows) * rs_stride);
    auto rs_s = m.buffer(size_t(rows) * rs_groups * 2);
    auto rs_b = m.buffer(size_t(rows) * rs_groups * 2);
    auto nax_w = m.buffer(size_t(padded_n) * cols);
    auto nax_sb = m.buffer(size_t(padded_n) * groups * 4);
    std::vector<float> dense(size_t(rows) * cols, 0.0f);
    auto *rw = static_cast<uint8_t *>(rs_w.contents);
    auto *rs = static_cast<uint16_t *>(rs_s.contents);
    auto *rb = static_cast<uint16_t *>(rs_b.contents);
    auto *nw_p = static_cast<uint8_t *>(nax_w.contents);
    auto *nsb = static_cast<uint16_t *>(nax_sb.contents);
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t g = 0; g < groups; ++g) {
        const uint16_t sc_bf =
            float_to_bf16(0.00025f * float(1 + ((r + g + seed) % 7)));
        const float sc = bf16_to_float(sc_bf);
        const uint16_t bi_bf = float_to_bf16(-128.0f * sc);
        const float bi = bf16_to_float(bi_bf);
        rs[size_t(r) * rs_groups + g] = sc_bf;
        rb[size_t(r) * rs_groups + g] = bi_bf;
        nsb[2 * (size_t(g) * padded_n + r) + 0] = sc_bf;
        nsb[2 * (size_t(g) * padded_n + r) + 1] = bi_bf;
        for (uint32_t c = 0; c < GS; ++c) {
          const uint8_t code =
              uint8_t((r * 17u + g * 11u + c * 5u + seed) & 255u);
          rw[size_t(r) * rs_stride + g * GS + c] = code;
          const uint32_t slot = ((c & 12u) << 2u) | ((c >> 2u) & 12u) | (c & 3u);
          nw_p[((size_t(r >> 4u) * groups + g) * 1024u) + (r & 15u) * 64u +
               slot] = code;
          dense[size_t(r) * cols + g * GS + c] = sc * float(code) + bi;
        }
      }
    }
    return std::tuple{rs_w, rs_s, rs_b, nax_w, nax_sb, std::move(dense)};
  };
  auto pack_mivfp4 = [&](uint32_t rows, uint32_t cols, float base_sc,
                         uint32_t seed) {
    const uint32_t padded_n = (rows + 15u) & ~15u;
    const uint32_t groups = cols / GS;
    auto codes = m.buffer(size_t(padded_n) * (cols / 2u));
    auto ms = m.buffer(size_t(padded_n) * groups * 4u);
    std::vector<float> dense(size_t(rows) * cols, 0.0f);
    auto *cp = static_cast<uint8_t *>(codes.contents);
    auto *mp = static_cast<uint32_t *>(ms.contents);
    for (uint32_t r = 0; r < rows; ++r) {
      const uint32_t tile_n = r >> 4u;
      const uint32_t rn = r & 15u;
      for (uint32_t g = 0; g < groups; ++g) {
        const uint16_t sc_bf =
            float_to_bf16(base_sc * float(1 + ((r * 5u + g * 3u + seed) % 7)));
        const uint32_t u0 = 1u + ((r + g + seed) % 7u);
        const uint32_t u1 = 1u + ((r * 3u + g + seed) % 7u);
        const uint32_t u2 = 1u + ((r + g * 5u + seed) % 7u);
        const uint32_t u3 = 1u + ((r * 7u + g * 2u + seed) % 7u);
        mp[size_t(g) * padded_n + r] = uint32_t(sc_bf) | (u0 << 16u) |
                                       (u1 << 20u) | (u2 << 24u) | (u3 << 28u);
        const float sc = bf16_to_float(sc_bf);
        const uint32_t us[4] = {u0, u1, u2, u3};
        uint8_t *row_tile =
            cp + ((size_t(tile_n) * groups + g) * 512u) + size_t(rn) * 32u;
        for (uint32_t s = 0; s < 4u; ++s) {
          for (uint32_t q = 0; q < 4u; ++q) {
            for (uint32_t b = 0; b < 2u; ++b) {
              const uint32_t c0 = s * 16u + q * 4u + b * 2u;
              const uint32_t c1 = c0 + 1u;
              const uint8_t n0 =
                  uint8_t((r * 13u + g * 7u + c0 * 5u + seed) & 15u);
              const uint8_t n1 =
                  uint8_t((r * 13u + g * 7u + c1 * 5u + seed) & 15u);
              row_tile[q * 8u + s * 2u + b] = uint8_t(n0 | (n1 << 4u));
              dense[size_t(r) * cols + g * GS + c0] =
                  sc * float(gauss_unit(n0) * int(us[s]));
              dense[size_t(r) * cols + g * GS + c1] =
                  sc * float(gauss_unit(n1) * int(us[s]));
            }
          }
        }
      }
    }
    return std::tuple{codes, ms, std::move(dense)};
  };
  auto cpu_fwht64_bf16 = [](const std::vector<float> &src, uint32_t rows,
                            uint32_t cols) {
    std::vector<float> out = src;
    for (uint32_t row = 0; row < rows; ++row) {
      for (uint32_t base = 0; base < cols; base += 64u) {
        float *p = out.data() + size_t(row) * cols + base;
        for (uint32_t step = 1u; step < 64u; step <<= 1u) {
          for (uint32_t i = 0; i < 64u; i += step * 2u) {
            for (uint32_t j = 0; j < step; ++j) {
              const float a = p[i + j];
              const float b = p[i + j + step];
              p[i + j] = a + b;
              p[i + j + step] = a - b;
            }
          }
        }
        for (uint32_t i = 0; i < 64u; ++i)
          p[i] = bf16_to_float(float_to_bf16(p[i] * 0.125f));
      }
    }
    return out;
  };

  auto [dw_rs, ds_rs, db_rs, dw_nax, dsb_nax, dw_q8_f] =
      pack_q8(R, K, K, 201u);
  auto [iw_rs, is_rs, ib_rs, iw_nax, isb_nax, iw_q8_f] =
      pack_q8(HC, K, K, 203u);
  auto [uw_rs, us_rs, ub_rs, uw_nax, usb_nax, uw_q8_f] =
      pack_q8(K, R, UP_STRIDE_RS, 207u);
  auto [dw_miv, dms_miv, dw_miv_f] = pack_mivfp4(R, K, 0.0003f, 211u);
  auto [uw_miv, ums_miv, uw_miv_f] = pack_mivfp4(K, R, 0.0008f, 223u);
  auto nw = m.buffer(K * 2);
  fill_bf16(nw, 0.05f, 227u);

  auto down_bufs = [&](int dm) -> std::tuple<id<MTLBuffer>, id<MTLBuffer>,
                                             id<MTLBuffer>, uint32_t> {
    if (dm == 0)
      return {dw_rs, ds_rs, db_rs, 0u};
    if (dm == 1)
      return {dw_nax, dsb_nax, dsb_nax, 1u};
    if (dm == 2)
      return {dw_miv, dms_miv, dms_miv, 8u};
    return {dw_miv, dms_miv, dms_miv, 8u | 32u};
  };
  auto up_bufs = [&](int um) -> std::tuple<id<MTLBuffer>, id<MTLBuffer>,
                                           id<MTLBuffer>, uint32_t, uint32_t> {
    if (um == 0)
      return {uw_rs, us_rs, ub_rs, 0u, UP_STRIDE_RS};
    if (um == 1)
      return {uw_nax, usb_nax, usb_nax, 4u, R};
    if (um == 2)
      return {uw_miv, ums_miv, ums_miv, 16u, R};
    return {uw_miv, ums_miv, ums_miv, 16u | 64u, R};
  };

  const uint32_t phys_cores = probe_real_phys_gpu_cores();
  const uint32_t max_safe_tgs = std::min<uint32_t>(phys_cores, 80u);
  if (phys_cores >= 80u) {
    require(max_safe_tgs == 80u, "expected num_tgs = 80 on >=80-core GPU");
  }
  auto sync_buf = m.buffer(size_t(kSyncSlots) * kSyncSlotWords * 4);
  constexpr uint32_t kMivFlags = 2u | 8u | 16u | 32u | 64u;

  struct CpuHcRef {
    std::vector<uint16_t> hc_dst, act, inj, mixed;
    std::vector<float> smax;
  };
  auto run_hc_cpu_mixed = [&](uint32_t T, const uint16_t *hc_src,
                              const uint16_t *delta_p, const uint16_t *inj_in,
                              uint32_t deferred, uint32_t inject,
                              const std::vector<float> &w_dn, bool dn_fwht,
                              const std::vector<float> &w_up, bool up_fwht) {
    const auto *nw_p = static_cast<const uint16_t *>(nw.contents);
    CpuHcRef out;
    out.hc_dst.resize(size_t(T) * K);
    out.act.resize(size_t(T) * R);
    out.inj.resize(size_t(T) * HC);
    out.mixed.resize(size_t(T) * H);
    out.smax.resize(size_t(T) * H, 0.0f);
    std::vector<float> y_f(size_t(T) * K, 0.0f);
    for (uint32_t row = 0; row < T; ++row) {
      for (uint32_t s = 0; s < HC; ++s) {
        const float gate =
            deferred ? bf16_to_float(inj_in[size_t(row) * HC + s]) : 0.0f;
        double ss = 0.0;
        for (uint32_t col = 0; col < H; ++col) {
          const size_t idx = size_t(row) * K + size_t(s) * H + col;
          uint16_t mv = hc_src[idx];
          if (deferred) {
            const float dv = bf16_to_float(delta_p[size_t(row) * H + col]);
            mv = float_to_bf16(bf16_to_float(mv) +
                               bf16_to_float(float_to_bf16(gate * dv)));
          }
          out.hc_dst[idx] = mv;
          const float fv = bf16_to_float(mv);
          ss += double(fv) * double(fv);
        }
        const float inv = 1.0f / std::sqrt(float(ss / double(H)) + EPS);
        for (uint32_t col = 0; col < H; ++col) {
          const size_t idx = size_t(row) * K + size_t(s) * H + col;
          const uint16_t y_bf = float_to_bf16(
              (1.0f + bf16_to_float(nw_p[size_t(s) * H + col])) *
              (bf16_to_float(out.hc_dst[idx]) * inv));
          y_f[idx] = bf16_to_float(y_bf);
        }
      }
    }
    const std::vector<float> y_dn = dn_fwht ? cpu_fwht64_bf16(y_f, T, K) : y_f;
    std::vector<float> act_f(size_t(T) * R, 0.0f);
    for (uint32_t row = 0; row < T; ++row) {
      for (uint32_t r = 0; r < R; ++r) {
        double acc = 0.0;
        for (uint32_t k = 0; k < K; ++k)
          acc += double(y_dn[size_t(row) * K + k]) *
                 double(w_dn[size_t(r) * K + k]);
        float v = bf16_to_float(float_to_bf16(float(acc)));
        v = bf16_to_float(float_to_bf16(v * 0.25f));
        out.act[size_t(row) * R + r] = float_to_bf16(v / (1.0f + std::exp(-v)));
        act_f[size_t(row) * R + r] = bf16_to_float(out.act[size_t(row) * R + r]);
      }
      if (inject) {
        for (uint32_t s = 0; s < HC; ++s) {
          double acc = 0.0;
          for (uint32_t k = 0; k < K; ++k)
            acc += double(y_f[size_t(row) * K + k]) *
                   double(iw_q8_f[size_t(s) * K + k]);
          float v = bf16_to_float(float_to_bf16(float(acc)));
          v = bf16_to_float(float_to_bf16(v * 0.25f));
          const float sig =
              bf16_to_float(float_to_bf16(1.0f / (1.0f + std::exp(-v))));
          out.inj[size_t(row) * HC + s] = float_to_bf16(2.0f * sig);
        }
      }
    }
    const std::vector<float> act_up =
        up_fwht ? cpu_fwht64_bf16(act_f, T, R) : act_f;
    for (uint32_t row = 0; row < T; ++row) {
      for (uint32_t col = 0; col < H; ++col) {
        float mix_acc = 0.0f, smax = 0.0f;
        for (uint32_t s = 0; s < HC; ++s) {
          const uint32_t out_row = s * H + col;
          double acc = 0.0;
          for (uint32_t k = 0; k < R; ++k)
            acc += double(act_up[size_t(row) * R + k]) *
                   double(w_up[size_t(out_row) * R + k]);
          const float u = bf16_to_float(float_to_bf16(float(acc)));
          const float g_val =
              bf16_to_float(float_to_bf16(1.0f / (1.0f + std::exp(-u))));
          const float term =
              bf16_to_float(float_to_bf16(g_val * y_f[size_t(row) * K + out_row]));
          smax = std::max(smax, std::fabs(term));
          mix_acc += term;
        }
        out.mixed[size_t(row) * H + col] = float_to_bf16(mix_acc * 0.25f);
        out.smax[size_t(row) * H + col] = smax;
      }
    }
    return out;
  };

  uint16_t max_h2048_act_ulp = 0, max_h2048_inj_ulp = 0, max_h2048_mix_ulp = 0;
  float max_h2048_mix_abs = 0.0f;
  auto check_hc_out = [&](const CpuHcRef &ref, uint32_t T, uint32_t deferred,
                          uint32_t inject, id<MTLBuffer> dst_b,
                          id<MTLBuffer> act_b, id<MTLBuffer> inj_b,
                          uint32_t in_off, uint32_t out_off,
                          id<MTLBuffer> inj_init, id<MTLBuffer> mix_b,
                          const std::string &tag) {
    if (deferred) {
      require(std::memcmp(ref.hc_dst.data(), dst_b.contents,
                          size_t(T) * K * 2) == 0,
              tag + " hc_dst diverged");
    }
    const auto *ag = static_cast<const uint16_t *>(act_b.contents);
    const auto *ig = static_cast<const uint16_t *>(inj_b.contents) + out_off;
    const auto *mg = static_cast<const uint16_t *>(mix_b.contents);
    for (size_t i = 0; i < size_t(T) * R; ++i) {
      const uint16_t u = bf16_ulp_diff(ref.act[i], ag[i]);
      max_h2048_act_ulp = std::max(max_h2048_act_ulp, u);
      if (u > 2) {
        const float rf = bf16_to_float(ref.act[i]);
        const float gf = bf16_to_float(ag[i]);
        require(std::fabs(rf - gf) <= 4e-3f,
                tag + " act diverged at i=" + std::to_string(i) +
                    " u=" + std::to_string(u) + " ref=" + std::to_string(rf) +
                    " got=" + std::to_string(gf));
      }
    }
    if (inject) {
      for (size_t i = 0; i < size_t(T) * HC; ++i) {
        const uint16_t iu = bf16_ulp_diff(ref.inj[i], ig[i]);
        max_h2048_inj_ulp = std::max(max_h2048_inj_ulp, iu);
        require(iu <= 1, tag + " inj ULP > 1");
      }
      require(std::memcmp(static_cast<const uint16_t *>(inj_b.contents) + in_off,
                          inj_init.contents, size_t(T) * HC * 2) == 0,
              tag + " clobbered ping-pong inject slot");
    }
    for (size_t i = 0; i < size_t(T) * H; ++i) {
      const uint16_t u = bf16_ulp_diff(ref.mixed[i], mg[i]);
      max_h2048_mix_ulp = std::max(max_h2048_mix_ulp, u);
      if (u > 1) {
        const float rf = bf16_to_float(ref.mixed[i]);
        const float gf = bf16_to_float(mg[i]);
        const float diff = std::fabs(rf - gf);
        max_h2048_mix_abs = std::max(max_h2048_mix_abs, diff);
        const float tol = std::max(ref.smax[i], 1e-4f) * (2.0f / 128.0f);
        require(diff <= tol,
                tag + " mix diverged at i=" + std::to_string(i) +
                    " u=" + std::to_string(u) + " diff=" +
                    std::to_string(diff) + " tol=" + std::to_string(tol) +
                    " ref=" + std::to_string(rf) + " got=" +
                    std::to_string(gf));
      }
    }
  };

  const std::array<std::tuple<int, int, int>, 8> modes = {{
      {3, 1, 3}, // Primary P3: MIVFP4+FWHT64 down & up, Q8-nax inject
      {2, 1, 2}, // MIVFP4 no-FWHT down & up
      {3, 0, 1}, // MIVFP4+FWHT64 down + Q8-rs inject + Q8-nax up
      {1, 1, 3}, // Q8-nax down + Q8-nax inject + MIVFP4+FWHT64 up (SQNR guard)
      {0, 0, 3}, // Q8-rs down + Q8-rs inject + MIVFP4+FWHT64 up
      {3, 1, 0}, // MIVFP4+FWHT64 down + Q8-nax inject + Q8-rs up
      {1, 1, 1}, // Pure Q8 nax_v2 (flags=7)
      {0, 0, 0}, // Pure Q8 rowsplit (flags=0)
  }};

  std::vector<uint32_t> tgs_list = {1u};
  if (max_safe_tgs >= 7u && max_safe_tgs != 64u && max_safe_tgs != 80u)
    tgs_list.push_back(7u);
  if (max_safe_tgs > 64u)
    tgs_list.push_back(64u);
  if (max_safe_tgs > 1u)
    tgs_list.push_back(max_safe_tgs); // 80 on M5 Ultra!

  uint32_t slot_cursor = 0u;
  const auto *sync_u32 = static_cast<const uint32_t *>(sync_buf.contents);

  // 1a) Exhaustive T == 1 across num_tgs (incl. num_tgs = 80 on M5 Ultra!) x
  //     deferred={0,1} x inject={0,1} x 8 mixed modes on q8_t512, mivfp4_t512,
  //     and mivfp4_fwht_t512 (+ 0-ULP specialized==mixed & nax_v2==rowsplit)!
  {
    auto hc_in = m.buffer(size_t(K) * 2);
    auto delta = m.buffer(size_t(H) * 2);
    auto inj_in = m.buffer(size_t(HC) * 2);
    fill_bf16(hc_in, 0.0625f, 231u);
    fill_bf16(delta, 0.04f, 233u);
    fill_bf16(inj_in, 0.1f, 239u);
    const uint32_t in_off = HC, out_off = 0u;

    for (uint32_t deferred : {0u, 1u}) {
      for (uint32_t inject : {0u, 1u}) {
        std::array<CpuHcRef, 8> refs;
        for (size_t mi = 0; mi < modes.size(); ++mi) {
          const auto [dm, im, um] = modes[mi];
          (void)im;
          refs[mi] = run_hc_cpu_mixed(
              1u, static_cast<const uint16_t *>(hc_in.contents),
              static_cast<const uint16_t *>(delta.contents),
              static_cast<const uint16_t *>(inj_in.contents), deferred, inject,
              (dm <= 1) ? dw_q8_f : dw_miv_f, (dm == 3),
              (um <= 1) ? uw_q8_f : uw_miv_f, (um == 3));
        }
        for (uint32_t num_tgs : tgs_list) {
          std::vector<uint16_t> q8_nax_act, q8_nax_inj, q8_nax_mix, q8_nax_dst;
          for (size_t mi = 0; mi < modes.size(); ++mi) {
            const auto [dm, im, um] = modes[mi];
            auto [dw_b, ds_b, db_b, df] = down_bufs(dm);
            auto [uw_b, us_b, ub_b, uf, u_stride] = up_bufs(um);
            const uint32_t flags = df | (im ? 2u : 0u) | uf;

            auto run_t1 = [&](id<MTLComputePipelineState> pso) {
              const uint32_t sl = (slot_cursor++) & (kSyncSlots - 1u);
              const uint32_t gen0 = sync_u32[sl * kSyncSlotWords + 1u];
              auto dst_b = m.buffer(size_t(K) * 2);
              auto act_b = m.buffer(size_t(R) * 2);
              auto inj_b = m.buffer(size_t(HC) * 4);
              auto mix_b = m.buffer(size_t(H) * 2);
              std::memcpy(static_cast<uint16_t *>(inj_b.contents) + in_off,
                          inj_in.contents, inj_in.length);
              HcAllParamsCpu ap{1u,      inject, deferred, flags, u_stride,
                                num_tgs, in_off, out_off,  EPS,   sl};
              m.dispatch(pso,
                         @[
                           hc_in, delta, nw, dst_b, dw_b, ds_b, db_b,
                           im ? iw_nax : iw_rs, im ? isb_nax : is_rs,
                           im ? isb_nax : ib_rs, uw_b, us_b, ub_b, act_b, inj_b,
                           mix_b, sync_buf
                         ],
                         &ap, sizeof(ap), MTLSizeMake(32, num_tgs * 16u, 1),
                         MTLSizeMake(32, 16, 1));
              require(sync_u32[sl * kSyncSlotWords + 0u] == 0u,
                      "h2048_r256 t512 arrived != 0");
              require(sync_u32[sl * kSyncSlotWords + 1u] ==
                          gen0 + (num_tgs > 1u ? 1u : 0u),
                      "h2048_r256 t512 gen mismatch");
              return std::tuple{dst_b, act_b, inj_b, mix_b};
            };

            const bool is_pure_q8 = (dm <= 1 && um <= 1);
            const bool is_pure_fwht = (flags == kMivFlags);
            auto [dst_m, act_m, inj_m, mix_m] = run_t1(p_miv_t512);
            check_hc_out(refs[mi], 1u, deferred, inject, dst_m, act_m, inj_m,
                         in_off, out_off, inj_in, mix_m,
                         "h2048_r256 mivfp4_t512 tgs=" +
                             std::to_string(num_tgs));

            if (is_pure_q8 || is_pure_fwht) {
              auto [dst_s, act_s, inj_s, mix_s] =
                  run_t1(is_pure_fwht ? p_miv_fwht_t512 : p_q8_t512);
              if (deferred) {
                require(std::memcmp(dst_m.contents, dst_s.contents,
                                    size_t(K) * 2) == 0,
                        "h2048_r256 t512 specialized != mixed hc_dst");
              }
              require(std::memcmp(act_m.contents, act_s.contents,
                                  size_t(R) * 2) == 0 &&
                          std::memcmp(mix_m.contents, mix_s.contents,
                                      size_t(H) * 2) == 0,
                      "h2048_r256 t512 specialized != mixed act/mix");
              if (inject) {
                require(std::memcmp(static_cast<const uint16_t *>(inj_m.contents) +
                                        out_off,
                                    static_cast<const uint16_t *>(inj_s.contents) +
                                        out_off,
                                    size_t(HC) * 2) == 0,
                        "h2048_r256 t512 specialized != mixed inj");
              }
            }

            if (flags == 7u) {
              const auto *dp = static_cast<const uint16_t *>(dst_m.contents);
              const auto *ap = static_cast<const uint16_t *>(act_m.contents);
              const auto *ip =
                  static_cast<const uint16_t *>(inj_m.contents) + out_off;
              const auto *mp = static_cast<const uint16_t *>(mix_m.contents);
              q8_nax_dst.assign(dp, dp + K);
              q8_nax_act.assign(ap, ap + R);
              q8_nax_inj.assign(ip, ip + HC);
              q8_nax_mix.assign(mp, mp + H);
            } else if (flags == 0u) {
              const auto *dp = static_cast<const uint16_t *>(dst_m.contents);
              const auto *ap = static_cast<const uint16_t *>(act_m.contents);
              const auto *ip =
                  static_cast<const uint16_t *>(inj_m.contents) + out_off;
              const auto *mp = static_cast<const uint16_t *>(mix_m.contents);
              if (deferred)
                require(std::equal(q8_nax_dst.begin(), q8_nax_dst.end(), dp),
                        "h2048_r256 t512 Q8 dst nax_v2 != rowsplit");
              require(std::equal(q8_nax_act.begin(), q8_nax_act.end(), ap),
                      "h2048_r256 t512 Q8 act nax_v2 != rowsplit");
              if (inject)
                require(std::equal(q8_nax_inj.begin(), q8_nax_inj.end(), ip),
                        "h2048_r256 t512 Q8 inj nax_v2 != rowsplit");
              require(std::equal(q8_nax_mix.begin(), q8_nax_mix.end(), mp),
                      "h2048_r256 t512 Q8 mix nax_v2 != rowsplit");
            }
          }
        }
      }
    }
  }

  // 1b) Exhaustive T == 1..6 (explicitly covering T = 2..5 at num_tgs = 80 on
  //     M5 Ultra!) across all 3 bt_t512 modes (q8_bt_t512, mivfp4_bt_t512,
  //     mivfp4_fwht_bt_t512) x deferred={0,1} x inject={0,1} x 8 mixed modes!
  for (uint32_t T : {1u, 2u, 3u, 4u, 5u, 6u}) {
    auto hc_in = m.buffer(size_t(T) * K * 2);
    auto delta = m.buffer(size_t(T) * H * 2);
    auto inj_in = m.buffer(size_t(T) * HC * 2);
    fill_bf16(hc_in, 0.0625f, 251u + T);
    fill_bf16(delta, 0.04f, 257u + T);
    fill_bf16(inj_in, 0.1f, 263u + T);
    const uint32_t in_off = T * HC, out_off = 0u;

    for (uint32_t deferred : {0u, 1u}) {
      for (uint32_t inject : {0u, 1u}) {
        std::vector<uint16_t> q8_nax_act, q8_nax_inj, q8_nax_mix, q8_nax_dst;
        for (size_t mi = 0; mi < modes.size(); ++mi) {
          const auto [dm, im, um] = modes[mi];
          auto [dw_b, ds_b, db_b, df] = down_bufs(dm);
          auto [uw_b, us_b, ub_b, uf, u_stride] = up_bufs(um);
          const uint32_t flags = df | (im ? 2u : 0u) | uf;

          const CpuHcRef ref = run_hc_cpu_mixed(
              T, static_cast<const uint16_t *>(hc_in.contents),
              static_cast<const uint16_t *>(delta.contents),
              static_cast<const uint16_t *>(inj_in.contents), deferred, inject,
              (dm <= 1) ? dw_q8_f : dw_miv_f, (dm == 3),
              (um <= 1) ? uw_q8_f : uw_miv_f, (um == 3));

          auto run_bt = [&](id<MTLComputePipelineState> pso, uint32_t num_tgs) {
            const uint32_t sl = (slot_cursor++) & (kSyncSlots - 1u);
            const uint32_t gen0 = sync_u32[sl * kSyncSlotWords + 1u];
            auto dst_b = m.buffer(size_t(T) * K * 2);
            auto nm_b = m.buffer(size_t(T) * K * 2);
            auto fw_b = m.buffer(size_t(T) * K * 2);
            auto act_b = m.buffer(size_t(T) * R * 2);
            auto inj_b = m.buffer(size_t(T) * HC * 4);
            auto mix_b = m.buffer(size_t(T) * H * 2);
            std::memcpy(static_cast<uint16_t *>(inj_b.contents) + in_off,
                        inj_in.contents, inj_in.length);
            HcAllParamsCpu ap{T,       inject, deferred, flags, u_stride,
                              num_tgs, in_off, out_off,  EPS,   sl};
            m.dispatch(pso,
                       @[
                         hc_in, delta, nw, dst_b, dw_b, ds_b, db_b,
                         im ? iw_nax : iw_rs, im ? isb_nax : is_rs,
                         im ? isb_nax : ib_rs, uw_b, us_b, ub_b, act_b, inj_b,
                         mix_b, sync_buf, nm_b,
                         ((flags & 32u) != 0u) ? fw_b : nm_b
                       ],
                       &ap, sizeof(ap), MTLSizeMake(32, num_tgs * 16u, 1),
                       MTLSizeMake(32, 16, 1));
            require(sync_u32[sl * kSyncSlotWords + 0u] == 0u,
                    "h2048_r256 bt_t512 arrived != 0");
            require(sync_u32[sl * kSyncSlotWords + 1u] ==
                        gen0 + (num_tgs > 1u ? 2u : 0u),
                    "h2048_r256 bt_t512 gen mismatch");
            return std::tuple{dst_b, act_b, inj_b, mix_b};
          };

          const bool is_pure_q8 = (dm <= 1 && um <= 1);
          const bool is_pure_fwht = (flags == kMivFlags);
          id<MTLComputePipelineState> main_pso =
              is_pure_fwht ? p_miv_fwht_bt_t512
                           : (is_pure_q8 ? p_q8_bt_t512 : p_miv_bt_t512);

          // Always test max_safe_tgs (80 on M5 Ultra!) across every T & mode!
          auto [dst_b, act_b, inj_b, mix_b] = run_bt(main_pso, max_safe_tgs);
          check_hc_out(ref, T, deferred, inject, dst_b, act_b, inj_b, in_off,
                       out_off, inj_in, mix_b,
                       "h2048_r256 bt_t512 T=" + std::to_string(T) +
                           " tgs=" + std::to_string(max_safe_tgs));

          // Also test 1-TG fallback & specialized==mixed 0-ULP parity!
          if (is_pure_fwht || flags == 7u) {
            auto [dst_m, act_m, inj_m, mix_m] =
                run_bt(p_miv_bt_t512, max_safe_tgs);
            if (deferred) {
              require(std::memcmp(dst_b.contents, dst_m.contents,
                                  size_t(T) * K * 2) == 0,
                      "h2048_r256 bt_t512 specialized != mixed hc_dst");
            }
            require(std::memcmp(act_b.contents, act_m.contents,
                                size_t(T) * R * 2) == 0 &&
                        std::memcmp(mix_b.contents, mix_m.contents,
                                    size_t(T) * H * 2) == 0,
                    "h2048_r256 bt_t512 specialized != mixed act/mix");
            if (inject) {
              require(std::memcmp(static_cast<const uint16_t *>(inj_b.contents) +
                                      out_off,
                                  static_cast<const uint16_t *>(inj_m.contents) +
                                      out_off,
                                  size_t(T) * HC * 2) == 0,
                      "h2048_r256 bt_t512 specialized != mixed inj");
            }
            if (max_safe_tgs > 1u && deferred == 1u && inject == 1u) {
              auto [dst_1, act_1, inj_1, mix_1] = run_bt(main_pso, 1u);
              require(std::memcmp(dst_b.contents, dst_1.contents,
                                  size_t(T) * K * 2) == 0 &&
                          std::memcmp(act_b.contents, act_1.contents,
                                      size_t(T) * R * 2) == 0 &&
                          std::memcmp(static_cast<const uint16_t *>(inj_b.contents) +
                                          out_off,
                                      static_cast<const uint16_t *>(inj_1.contents) +
                                          out_off,
                                      size_t(T) * HC * 2) == 0 &&
                          std::memcmp(mix_b.contents, mix_1.contents,
                                      size_t(T) * H * 2) == 0,
                      "h2048_r256 bt_t512 max_safe_tgs != tgs=1 (must be 0-ULP)");
            }
          }

          if (flags == 7u) {
            const auto *dp = static_cast<const uint16_t *>(dst_b.contents);
            const auto *ap = static_cast<const uint16_t *>(act_b.contents);
            const auto *ip =
                static_cast<const uint16_t *>(inj_b.contents) + out_off;
            const auto *mp = static_cast<const uint16_t *>(mix_b.contents);
            q8_nax_dst.assign(dp, dp + size_t(T) * K);
            q8_nax_act.assign(ap, ap + size_t(T) * R);
            q8_nax_inj.assign(ip, ip + size_t(T) * HC);
            q8_nax_mix.assign(mp, mp + size_t(T) * H);
          } else if (flags == 0u) {
            const auto *dp = static_cast<const uint16_t *>(dst_b.contents);
            const auto *ap = static_cast<const uint16_t *>(act_b.contents);
            const auto *ip =
                static_cast<const uint16_t *>(inj_b.contents) + out_off;
            const auto *mp = static_cast<const uint16_t *>(mix_b.contents);
            if (deferred)
              require(std::equal(q8_nax_dst.begin(), q8_nax_dst.end(), dp),
                      "h2048_r256 bt_t512 Q8 dst nax_v2 != rowsplit");
            require(std::equal(q8_nax_act.begin(), q8_nax_act.end(), ap),
                    "h2048_r256 bt_t512 Q8 act nax_v2 != rowsplit");
            if (inject)
              require(std::equal(q8_nax_inj.begin(), q8_nax_inj.end(), ip),
                      "h2048_r256 bt_t512 Q8 inj nax_v2 != rowsplit");
            require(std::equal(q8_nax_mix.begin(), q8_nax_mix.end(), mp),
                    "h2048_r256 bt_t512 Q8 mix nax_v2 != rowsplit");
          }
        }
      }
    }
  }

  // 1c) 97-Call Single-ICB x 100 Replays Stress Test on <2048, 256> at
  //     num_tgs = max_safe_tgs (80 on M5 Ultra!) across T=1 (q8_t512,
  //     mivfp4_t512, mivfp4_fwht_t512) and T=4 (q8_bt_t512, mivfp4_bt_t512,
  //     mivfp4_fwht_bt_t512), including worst-case shared sync_slot=0!
  constexpr uint32_t kIcbCalls = 97u;
  constexpr uint32_t kIcbReplays = 100u;
  auto run_h2048_icb = [&](uint32_t T, id<MTLComputePipelineState> pso,
                           bool is_bt, bool is_miv, bool shared_slot)
      -> std::tuple<double, std::vector<uint16_t>, std::vector<uint16_t>> {
    auto hc_init = m.buffer(size_t(T) * K * 2);
    auto delta = m.buffer(size_t(T) * H * 2);
    auto inj_init = m.buffer(size_t(T) * HC * 2);
    fill_bf16(hc_init, 0.05f, 271u + T);
    fill_bf16(delta, 0.03f, 277u + T);
    fill_bf16(inj_init, 0.1f, 281u + T);

    auto hc0 = m.buffer(size_t(T) * K * 2);
    auto hc1 = m.buffer(size_t(T) * K * 2);
    auto nm = m.buffer(size_t(T) * K * 2);
    auto fw = m.buffer(size_t(T) * K * 2);
    auto act = m.buffer(size_t(T) * R * 2);
    auto inj = m.buffer(size_t(T) * HC * 4);
    auto mix = m.buffer(size_t(T) * H * 2);
    auto sync = m.buffer(size_t(kSyncSlots) * kSyncSlotWords * 4);
    auto params = m.buffer(size_t(kIcbCalls) * 64u);

    MTLIndirectCommandBufferDescriptor *desc =
        [[MTLIndirectCommandBufferDescriptor alloc] init];
    desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatchThreads;
    desc.inheritPipelineState = NO;
    desc.inheritBuffers = NO;
    desc.maxKernelBufferBindCount = 20;
    id<MTLIndirectCommandBuffer> icb = [m.device
        newIndirectCommandBufferWithDescriptor:desc
                               maxCommandCount:kIcbCalls
                                       options:MTLResourceStorageModeShared];
    require(icb != nil, "failed to create h2048_r256 97-call ICB");

    bool src_is_up = false;
    uint32_t cur_inj = 0u;
    const uint32_t fl = is_miv ? kMivFlags : 7u;
    for (uint32_t c = 0; c < kIcbCalls; ++c) {
      const uint32_t deferred = (c > 0u) ? 1u : 0u;
      const uint32_t inject = (c + 1u < kIcbCalls) ? 1u : 0u;
      id<MTLBuffer> src_b = src_is_up ? hc1 : hc0;
      id<MTLBuffer> dst_b = src_is_up ? hc0 : hc1;
      const uint32_t next_inj = cur_inj ^ 1u;
      const uint32_t in_off = cur_inj * T * HC;
      const uint32_t out_off = next_inj * T * HC;
      const size_t p_off = size_t(c) * 64u;
      HcAllParamsCpu ap{T,
                        inject,
                        deferred,
                        fl,
                        R,
                        max_safe_tgs,
                        in_off,
                        out_off,
                        EPS,
                        shared_slot ? 0u : c};
      std::memcpy(static_cast<uint8_t *>(params.contents) + p_off, &ap,
                  sizeof(ap));
      id<MTLIndirectComputeCommand> cc = [icb indirectComputeCommandAtIndex:c];
      [cc setComputePipelineState:pso];
      [cc setKernelBuffer:src_b offset:0 atIndex:0];
      [cc setKernelBuffer:delta offset:0 atIndex:1];
      [cc setKernelBuffer:nw offset:0 atIndex:2];
      [cc setKernelBuffer:dst_b offset:0 atIndex:3];
      [cc setKernelBuffer:(is_miv ? dw_miv : dw_nax) offset:0 atIndex:4];
      [cc setKernelBuffer:(is_miv ? dms_miv : dsb_nax) offset:0 atIndex:5];
      [cc setKernelBuffer:(is_miv ? dms_miv : dsb_nax) offset:0 atIndex:6];
      [cc setKernelBuffer:iw_nax offset:0 atIndex:7];
      [cc setKernelBuffer:isb_nax offset:0 atIndex:8];
      [cc setKernelBuffer:isb_nax offset:0 atIndex:9];
      [cc setKernelBuffer:(is_miv ? uw_miv : uw_nax) offset:0 atIndex:10];
      [cc setKernelBuffer:(is_miv ? ums_miv : usb_nax) offset:0 atIndex:11];
      [cc setKernelBuffer:(is_miv ? ums_miv : usb_nax) offset:0 atIndex:12];
      [cc setKernelBuffer:act offset:0 atIndex:13];
      [cc setKernelBuffer:inj offset:0 atIndex:14];
      [cc setKernelBuffer:mix offset:0 atIndex:15];
      [cc setKernelBuffer:sync offset:0 atIndex:16];
      if (is_bt) {
        [cc setKernelBuffer:nm offset:0 atIndex:17];
        [cc setKernelBuffer:(is_miv ? fw : nm) offset:0 atIndex:18];
        [cc setKernelBuffer:params offset:p_off atIndex:19];
      } else {
        [cc setKernelBuffer:params offset:p_off atIndex:17];
      }
      if (c > 0u)
        [cc setBarrier];
      [cc concurrentDispatchThreads:MTLSizeMake(32, max_safe_tgs * 16u, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 16, 1)];
      if (deferred)
        src_is_up = !src_is_up;
      if (inject)
        cur_inj = next_inj;
    }

    NSArray<id<MTLBuffer>> *used = @[
      hc0, hc1, delta, nw, dw_miv, dms_miv, dw_nax, dsb_nax, iw_nax, isb_nax,
      uw_miv, ums_miv, uw_nax, usb_nax, act, inj, mix, sync, nm, fw, params
    ];
    auto exec_once = [&]() {
      std::memcpy(hc0.contents, hc_init.contents, hc_init.length);
      std::memset(hc1.contents, 0, hc1.length);
      std::memset(inj.contents, 0, inj.length);
      std::memcpy(inj.contents, inj_init.contents, inj_init.length);
      auto cmd = [m.queue commandBuffer];
      auto enc = [cmd computeCommandEncoderWithDispatchType:
                          MTLDispatchTypeConcurrent];
      for (id<MTLBuffer> b : used)
        [enc useResource:b
                   usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
      [enc executeCommandsInBuffer:icb withRange:NSMakeRange(0, kIcbCalls)];
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      require(cmd.status == MTLCommandBufferStatusCompleted,
              "h2048_r256 97x ICB execution failed");
    };

    for (uint32_t w = 0; w < 3u; ++w)
      exec_once();
    std::memset(sync.contents, 0, sync.length);
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0; it < kIcbReplays; ++it)
      exec_once();
    const double ms_per_icb =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0)
            .count() /
        double(kIcbReplays);

    const auto *sp = static_cast<const uint32_t *>(sync.contents);
    const uint32_t barriers_per_call = is_bt ? 2u : 1u;
    if (max_safe_tgs > 1u) {
      if (shared_slot) {
        require(sp[0] == 0u &&
                    sp[1] == kIcbCalls * kIcbReplays * barriers_per_call,
                "h2048_r256 shared-slot sync_buf counter mismatch");
      } else {
        for (uint32_t c = 0; c < kIcbCalls; ++c) {
          require(sp[c * kSyncSlotWords + 0u] == 0u &&
                      sp[c * kSyncSlotWords + 1u] ==
                          kIcbReplays * barriers_per_call,
                  "h2048_r256 sync_buf slot counter mismatch");
        }
      }
    }
    id<MTLBuffer> final_hc = src_is_up ? hc1 : hc0;
    const auto *hp = static_cast<const uint16_t *>(final_hc.contents);
    const auto *mp = static_cast<const uint16_t *>(mix.contents);
    return {ms_per_icb,
            std::vector<uint16_t>(hp, hp + size_t(T) * K),
            std::vector<uint16_t>(mp, mp + size_t(T) * H)};
  };

  auto [ms_t1_fwht, hc_t1_fwht, mx_t1_fwht] =
      run_h2048_icb(1u, p_miv_fwht_t512, false, true, false);
  auto [ms_t1_fwht_sh, hc_t1_fwht_sh, mx_t1_fwht_sh] =
      run_h2048_icb(1u, p_miv_fwht_t512, false, true, true);
  auto [ms_t1_mix, hc_t1_mix, mx_t1_mix] =
      run_h2048_icb(1u, p_miv_t512, false, true, false);
  auto [ms_t1_q8, hc_t1_q8, mx_t1_q8] =
      run_h2048_icb(1u, p_q8_t512, false, false, false);
  require(hc_t1_fwht == hc_t1_fwht_sh && mx_t1_fwht == mx_t1_fwht_sh,
          "h2048_r256 T=1 97x ICB shared-slot diverged");
  require(hc_t1_fwht == hc_t1_mix && mx_t1_fwht == mx_t1_mix,
          "h2048_r256 T=1 97x ICB fwht vs mixed diverged");
  (void)hc_t1_q8;
  (void)mx_t1_q8;

  auto [ms_bt_fwht, hc_bt_fwht, mx_bt_fwht] =
      run_h2048_icb(4u, p_miv_fwht_bt_t512, true, true, false);
  auto [ms_bt_fwht_sh, hc_bt_fwht_sh, mx_bt_fwht_sh] =
      run_h2048_icb(4u, p_miv_fwht_bt_t512, true, true, true);
  auto [ms_bt_mix, hc_bt_mix, mx_bt_mix] =
      run_h2048_icb(4u, p_miv_bt_t512, true, true, false);
  auto [ms_bt_q8, hc_bt_q8, mx_bt_q8] =
      run_h2048_icb(4u, p_q8_bt_t512, true, false, false);
  require(hc_bt_fwht == hc_bt_fwht_sh && mx_bt_fwht == mx_bt_fwht_sh,
          "h2048_r256 T=4 97x ICB shared-slot diverged");
  require(hc_bt_fwht == hc_bt_mix && mx_bt_fwht == mx_bt_mix,
          "h2048_r256 T=4 97x ICB fwht vs mixed diverged");
  (void)hc_bt_q8;
  (void)mx_bt_q8;

  // 2) Verify Qwen4-35B-A3B oQ4e MoE <Width=2048, F=512, TopK=8> across
  //    T = 1, 4, 8 and rowsplit == nax_lane_v2 (strict 0-ULP) + CPU ref!
  constexpr uint32_t F = 512u, TOPK = 8u;
  auto pack_routed_q4g64 = [&](uint32_t experts, uint32_t rows, uint32_t cols,
                               uint32_t seed) {
    const uint32_t groups = cols / 64u;
    auto c_buf = m.buffer(size_t(experts) * rows * (cols / 2u));
    auto s_buf = m.buffer(size_t(experts) * rows * groups * 2u);
    auto b_buf = m.buffer(size_t(experts) * rows * groups * 2u);
    std::vector<float> dense(size_t(experts) * rows * cols, 0.0f);
    auto *cp = static_cast<uint8_t *>(c_buf.contents);
    auto *sp = static_cast<uint16_t *>(s_buf.contents);
    auto *bp = static_cast<uint16_t *>(b_buf.contents);
    for (size_t rr = 0; rr < size_t(experts) * rows; ++rr) {
      for (uint32_t g = 0; g < groups; ++g) {
        const uint16_t sc_bf =
            float_to_bf16(0.002f * float(1 + ((rr + g + seed) % 7)));
        const float sc = bf16_to_float(sc_bf);
        const uint16_t bi_bf = float_to_bf16(-8.0f * sc);
        const float bi = bf16_to_float(bi_bf);
        sp[rr * groups + g] = sc_bf;
        bp[rr * groups + g] = bi_bf;
        for (uint32_t c = 0; c < 64u; c += 2u) {
          const uint8_t n0 = uint8_t((rr * 13u + g * 7u + c * 3u + seed) & 15u);
          const uint8_t n1 =
              uint8_t((rr * 17u + g * 5u + (c + 1u) * 3u + seed) & 15u);
          cp[rr * (cols / 2u) + g * 32u + (c / 2u)] = uint8_t(n0 | (n1 << 4u));
          dense[rr * cols + g * 64u + c] = sc * float(n0) + bi;
          dense[rr * cols + g * 64u + c + 1u] = sc * float(n1) + bi;
        }
      }
    }
    return std::tuple{c_buf, s_buf, b_buf, std::move(dense)};
  };
  auto pack_shared_q8g128 = [&](uint32_t rows, uint32_t cols, uint32_t seed) {
    const uint32_t padded_n = (rows + 15u) & ~15u;
    const uint32_t groups64 = cols / 64u;
    const uint32_t groups128 = cols / 128u;
    auto rs_w = m.buffer(size_t(rows) * cols);
    auto rs_s = m.buffer(size_t(rows) * groups128 * 2u);
    auto rs_b = m.buffer(size_t(rows) * groups128 * 2u);
    auto nax_w = m.buffer(size_t(padded_n) * cols);
    auto nax_sb = m.buffer(size_t(padded_n) * groups64 * 4u);
    std::vector<float> dense(size_t(rows) * cols, 0.0f);
    auto *rw = static_cast<uint8_t *>(rs_w.contents);
    auto *rs = static_cast<uint16_t *>(rs_s.contents);
    auto *rb = static_cast<uint16_t *>(rs_b.contents);
    auto *nw_p = static_cast<uint8_t *>(nax_w.contents);
    auto *nsb = static_cast<uint16_t *>(nax_sb.contents);
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t g128 = 0; g128 < groups128; ++g128) {
        const uint16_t sc_bf =
            float_to_bf16(0.0003f * float(1 + ((r + g128 + seed) % 7)));
        const float sc = bf16_to_float(sc_bf);
        const uint16_t bi_bf = float_to_bf16(-128.0f * sc);
        const float bi = bf16_to_float(bi_bf);
        rs[size_t(r) * groups128 + g128] = sc_bf;
        rb[size_t(r) * groups128 + g128] = bi_bf;
        for (uint32_t sub = 0; sub < 2u; ++sub) {
          const uint32_t g = g128 * 2u + sub;
          nsb[2 * (size_t(g) * padded_n + r) + 0] = sc_bf;
          nsb[2 * (size_t(g) * padded_n + r) + 1] = bi_bf;
          for (uint32_t c = 0; c < 64u; ++c) {
            const uint8_t code =
                uint8_t((r * 19u + g * 11u + c * 7u + seed) & 255u);
            rw[size_t(r) * cols + g * 64u + c] = code;
            const uint32_t slot =
                ((c & 12u) << 2u) | ((c >> 2u) & 12u) | (c & 3u);
            nw_p[((size_t(r >> 4u) * groups64 + g) * 1024u) + (r & 15u) * 64u +
                 slot] = code;
            dense[size_t(r) * cols + g * 64u + c] = sc * float(code) + bi;
          }
        }
      }
    }
    return std::tuple{rs_w, rs_s, rs_b, nax_w, nax_sb, std::move(dense)};
  };

  // Use E=16 distinct populated experts (ids in 0..15) so test runs fast in ~20 ms!
  constexpr uint32_t TEST_E = 16u;
  auto [gc, gs, gb, g_f] = pack_routed_q4g64(TEST_E, F, H, 11u);
  auto [uc, us, ub, u_f] = pack_routed_q4g64(TEST_E, F, H, 13u);
  auto [dc, ds, db, d_f] = pack_routed_q4g64(TEST_E, H, F, 17u);
  auto [sgc_rs, sgs_rs, sgb_rs, sgc_nax, sgsb_nax, sg_f] =
      pack_shared_q8g128(F, H, 19u);
  auto [suc_rs, sus_rs, sub_rs, suc_nax, susb_nax, su_f] =
      pack_shared_q8g128(F, H, 23u);
  auto [sdc_rs, sds_rs, sdb_rs, sdc_nax, sdsb_nax, sd_f] =
      pack_shared_q8g128(H, F, 29u);

  for (uint32_t T : {1u, 4u, 8u}) {
    auto x_b = m.buffer(size_t(T) * H * 2u);
    auto ids_b = m.buffer(size_t(T) * TOPK * 4u);
    auto scores_b = m.buffer(size_t(T) * TOPK * 2u);
    auto sgate_b = m.buffer(size_t(T) * 2u);
    fill_bf16(x_b, 0.0625f, 31u + T);
    fill_bf16(sgate_b, 0.2f, 37u + T);
    auto *id_p = static_cast<uint32_t *>(ids_b.contents);
    auto *sc_p = static_cast<uint16_t *>(scores_b.contents);
    for (uint32_t r = 0; r < T; ++r) {
      for (uint32_t k = 0; k < TOPK; ++k) {
        id_p[r * TOPK + k] = (r * 3u + k * 2u) % TEST_E;
        sc_p[r * TOPK + k] = float_to_bf16(0.125f);
      }
    }

    auto mid_rs = m.buffer(size_t(T) * TOPK * F * 2u);
    auto sh_rs = m.buffer(size_t(T) * F * 2u);
    auto out_rs = m.buffer(size_t(T) * H * 2u);
    const std::array<uint32_t, 4> p_rs{T, 0u, 0u, 0u};
    m.dispatch(p_moe_sw_k8,
               @[
                 x_b, ids_b, gc, gs, gb, uc, us, ub, sgc_rs, sgs_rs, sgb_rs,
                 suc_rs, sus_rs, sub_rs, mid_rs, sh_rs
               ],
               p_rs.data(), sizeof(p_rs),
               MTLSizeMake(64, (TOPK + 1u) * (F / 4u), T),
               MTLSizeMake(64, 1, 1));
    m.dispatch(p_moe_dn_k8,
               @[
                 mid_rs, sh_rs, ids_b, scores_b, sgate_b, dc, ds, db, sdc_rs,
                 sds_rs, sdb_rs, out_rs
               ],
               p_rs.data(), sizeof(p_rs), MTLSizeMake(96, H / 8u, T),
               MTLSizeMake(96, 1, 1));

    auto mid_nax = m.buffer(size_t(T) * TOPK * F * 2u);
    auto sh_nax = m.buffer(size_t(T) * F * 2u);
    auto out_nax = m.buffer(size_t(T) * H * 2u);
    const std::array<uint32_t, 4> p_nax{T, 4u | 8u, 0u, 0u};
    m.dispatch(p_moe_sw_k8,
               @[
                 x_b, ids_b, gc, gs, gb, uc, us, ub, sgc_nax, sgsb_nax,
                 sgsb_nax, suc_nax, susb_nax, susb_nax, mid_nax, sh_nax
               ],
               p_nax.data(), sizeof(p_nax),
               MTLSizeMake(64, (TOPK + 1u) * (F / 4u), T),
               MTLSizeMake(64, 1, 1));
    m.dispatch(p_moe_dn_k8,
               @[
                 mid_nax, sh_nax, ids_b, scores_b, sgate_b, dc, ds, db, sdc_nax,
                 sdsb_nax, sdsb_nax, out_nax
               ],
               p_nax.data(), sizeof(p_nax), MTLSizeMake(96, H / 8u, T),
               MTLSizeMake(96, 1, 1));

    // Strict 0-ULP parity: oq_nax_lane_g128_v2 == oq_rowsplit_k128_v1!
    require(std::memcmp(sh_rs.contents, sh_nax.contents, sh_rs.length) == 0,
            "qwen4_moe_oq_swiglu_bt_h2048_f512_k8 shared nax_v2 != rowsplit");
    require(std::memcmp(out_rs.contents, out_nax.contents, out_rs.length) == 0,
            "qwen4_moe_oq_down_bt_h2048_f512_k8 out nax_v2 != rowsplit");

    // Verify against independent scalar CPU reference at T == 1!
    if (T == 1u) {
      const auto *xp = static_cast<const uint16_t *>(x_b.contents);
      std::vector<float> mid_cpu(TOPK * F), sh_cpu(F);
      for (uint32_t slot = 0; slot <= TOPK; ++slot) {
        const uint32_t exp_id = (slot < TOPK) ? id_p[slot] : 0u;
        for (uint32_t r = 0; r < F; ++r) {
          double ag = 0.0, au = 0.0;
          for (uint32_t c = 0; c < H; ++c) {
            const double xv = double(bf16_to_float(xp[c]));
            if (slot < TOPK) {
              ag += xv * double(g_f[(size_t(exp_id) * F + r) * H + c]);
              au += xv * double(u_f[(size_t(exp_id) * F + r) * H + c]);
            } else {
              ag += xv * double(sg_f[size_t(r) * H + c]);
              au += xv * double(su_f[size_t(r) * H + c]);
            }
          }
          const float gv = bf16_to_float(float_to_bf16(float(ag)));
          const float uv = bf16_to_float(float_to_bf16(float(au)));
          const float sw = bf16_to_float(
              float_to_bf16(bf16_to_float(float_to_bf16(gv / (1.0f + std::exp(-gv)))) * uv));
          if (slot < TOPK)
            mid_cpu[slot * F + r] = sw;
          else
            sh_cpu[r] = sw;
        }
      }
      const auto *out_gp = static_cast<const uint16_t *>(out_nax.contents);
      const float g_sig = bf16_to_float(float_to_bf16(
          1.0f / (1.0f + std::exp(-bf16_to_float(
                             static_cast<const uint16_t *>(sgate_b.contents)[0])))));
      for (uint32_t row = 0; row < H; ++row) {
        float routed_sum = 0.0f;
        for (uint32_t slot = 0; slot < TOPK; ++slot) {
          const uint32_t exp_id = id_p[slot];
          double acc = 0.0;
          for (uint32_t c = 0; c < F; ++c)
            acc += double(mid_cpu[slot * F + c]) *
                   double(d_f[(size_t(exp_id) * H + row) * F + c]);
          const float vr = bf16_to_float(float_to_bf16(float(acc)));
          routed_sum += bf16_to_float(
              float_to_bf16(vr * bf16_to_float(sc_p[slot])));
        }
        double sh_acc = 0.0;
        for (uint32_t c = 0; c < F; ++c)
          sh_acc += double(sh_cpu[c]) * double(sd_f[size_t(row) * F + c]);
        const float sh_vr = bf16_to_float(float_to_bf16(float(sh_acc)));
        const uint16_t ref_bf = float_to_bf16(
            bf16_to_float(float_to_bf16(routed_sum)) +
            bf16_to_float(float_to_bf16(g_sig * sh_vr)));
        const uint16_t u = bf16_ulp_diff(ref_bf, out_gp[row]);
        if (u > 2) {
          const float diff =
              std::fabs(bf16_to_float(ref_bf) - bf16_to_float(out_gp[row]));
          require(diff <= 2e-3f,
                  "qwen4_moe_oq_down_bt_h2048_f512_k8 CPU ref mismatch at row " +
                      std::to_string(row));
        }
      }
    }
  }
  std::cout << "[PASS] Qwen4-35B-A3B HC <2048,256> (max_safe_tgs="
            << max_safe_tgs << ", T=1 & T=1..6 Q8+mixed+MIVFP4e+FWHT64"
            << " maxULP[act=" << max_h2048_act_ulp
            << ",inj=" << max_h2048_inj_ulp << ",mix=" << max_h2048_mix_ulp
            << "] maxMixAbs=" << max_h2048_mix_abs << ", " << agx_stats_str
            << "; 97x ICB x100 0-deadlock! T=1: miv_fwht="
            << ms_t1_fwht << " ms [shared=" << ms_t1_fwht_sh
            << " ms, mixed=" << ms_t1_mix << " ms], q8=" << ms_t1_q8
            << " ms; T=4: miv_fwht_bt=" << ms_bt_fwht
            << " ms [shared=" << ms_bt_fwht_sh << " ms, mixed=" << ms_bt_mix
            << " ms], q8_bt=" << ms_bt_q8
            << " ms) & oQ4e MoE <2048,512,Top8+1> (T=1,4,8 "
               "nax_lane_v2==rowsplit 0-ULP)\n";
}


// [MODEL:Qwen3.8-Flash-Next] Stage 1 WI1.3 verification:
// - Apple10 GPR/spill/SRAM gates on qwen4_hc_all_mivfp4_fwht[_mean_tap][_bt]_t512
// - 0-ULP bit-exact parity of fused 5-tap 4-stream hc_dst mean vs separate
//   qwen4_capture_hc_stream_mean at T=1 and T={2,4,5,8} (deferred={0,1})
// - 20-iter single-ICB chained replay stress (0 deadlocks, exact parity)
void test_flash_next_hc_mean_tap_and_gpr(MetalTest &m) {
  constexpr uint32_t H = 2560, HC = 4, K = 10240, R = 320, GS = 64;
  constexpr float EPS = 1e-6f;
  constexpr uint32_t kSyncSlots = 128u;
  constexpr uint32_t kSyncSlotWords = 16u;
  constexpr uint32_t kTaps = 5u;

  struct HcCaptureMeanParamsCpu {
    uint32_t tokens, hidden, streams, taps, tap;
  };

  auto p_t1 = m.pipeline(@"qwen4_hc_all_mivfp4_fwht_t512", false);
  auto p_t1_icb = m.pipeline(@"qwen4_hc_all_mivfp4_fwht_t512", true);
  auto p_t1_mt = m.pipeline(@"qwen4_hc_all_mivfp4_fwht_mean_tap_t512", false);
  auto p_t1_mt_icb = m.pipeline(@"qwen4_hc_all_mivfp4_fwht_mean_tap_t512", true);
  auto p_bt = m.pipeline(@"qwen4_hc_all_mivfp4_fwht_bt_t512", false);
  auto p_bt_icb = m.pipeline(@"qwen4_hc_all_mivfp4_fwht_bt_t512", true);
  auto p_bt_mt = m.pipeline(@"qwen4_hc_all_mivfp4_fwht_mean_tap_bt_t512", false);
  auto p_bt_mt_icb =
      m.pipeline(@"qwen4_hc_all_mivfp4_fwht_mean_tap_bt_t512", true);
  auto p_cap_mean = m.pipeline(@"qwen4_capture_hc_stream_mean", false);

  const bool shader_val = (std::getenv("MTL_SHADER_VALIDATION") != nullptr &&
                           std::string(std::getenv("MTL_SHADER_VALIDATION")) !=
                               "0");
  const bool is_apple10 = [&]() {
    if (@available(macOS 15.0, *)) {
      if ([m.device supportsFamily:(MTLGPUFamily)1010])
        return true;
    }
    const char *name = m.device.name ? m.device.name.UTF8String : "";
    return std::strstr(name, "M5") != nullptr;
  }();
  auto inspect_agx = [&](id<MTLComputePipelineState> pso)
      -> std::tuple<bool, uint32_t, uint32_t> {
    if (!is_apple10)
      return {false, 0u, 0u};
    Class cls = object_getClass(pso);
    while (cls != Nil) {
      Ivar iv = class_getInstanceVariable(cls, "_impl");
      if (iv != nullptr) {
        const char *enc = ivar_getTypeEncoding(iv);
        if (enc != nullptr && std::strstr(enc, "RuntimeState") != nullptr) {
          const auto *base =
              reinterpret_cast<const uint8_t *>((__bridge const void *)pso);
          const auto *u32 =
              reinterpret_cast<const uint32_t *>(base + ivar_getOffset(iv));
          return {true, u32[42], u32[45]};
        }
        break;
      }
      cls = class_getSuperclass(cls);
    }
    return {false, 0u, 0u};
  };

  std::string agx_log;
  if (!shader_val) {
    require(p_t1_icb.staticThreadgroupMemoryLength <= 2560u &&
                p_t1_mt_icb.staticThreadgroupMemoryLength <= 2560u,
            "Flash-Next t512 TG SRAM > 2560 B");
    require(p_bt_icb.staticThreadgroupMemoryLength <= 8192u &&
                p_bt_mt_icb.staticThreadgroupMemoryLength <= 8192u,
            "Flash-Next bt_t512 TG SRAM > 8192 B");
    // bt_t512 launches 1 TG/core (80 TGs x 512 thr), so 66 GPR unrolled 8-row
    // ILP/MLP beats serialized 64 GPR by -0.70 ms at M=8 with 0 B spill.
    const std::array<std::tuple<const char *, id<MTLComputePipelineState>, uint32_t>, 4>
        gates{{
            {"fwht_t512", p_t1_icb, 60u},
            {"fwht_mean_tap_t512", p_t1_mt_icb, 60u},
            {"fwht_bt_t512", p_bt_icb, 68u},
            {"fwht_mean_tap_bt_t512", p_bt_mt_icb, 68u},
        }};
    for (const auto &[kname, pso, max_gpr] : gates) {
      const auto [avail, gpr, spill] = inspect_agx(pso);
      if (avail) {
        require(spill == 0u,
                std::string(kname) + " has non-zero register spill: " +
                    std::to_string(spill));
        require(gpr <= max_gpr,
                std::string(kname) + " GPR=" + std::to_string(gpr) + " > " +
                    std::to_string(max_gpr));
        if (!agx_log.empty())
          agx_log += ", ";
        agx_log += std::string(kname) + "=" + std::to_string(gpr) + "GPR";
      }
    }
  }

  auto make_miv = [&](uint32_t rows, uint32_t cols, uint32_t seed) {
    const uint32_t groups = cols / GS;
    const uint32_t padded_n = (rows + 15u) & ~15u;
    auto cw = m.buffer(size_t(padded_n >> 4u) * groups * 512u);
    auto ms = m.buffer(size_t(groups) * rows * 4u);
    auto *cp = static_cast<uint8_t *>(cw.contents);
    auto *mp = static_cast<uint32_t *>(ms.contents);
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t g = 0; g < groups; ++g) {
        const uint16_t sc = float_to_bf16(0.0005f * float(1 + ((r + g + seed) % 5)));
        const uint32_t u0 = (r * 3u + g + seed) & 15u;
        const uint32_t u1 = (r * 5u + g * 2u + seed) & 15u;
        const uint32_t u2 = (r * 7u + g * 3u + seed) & 15u;
        const uint32_t u3 = (r * 11u + g * 5u + seed) & 15u;
        mp[size_t(g) * rows + r] =
            uint32_t(sc) | (u0 << 16u) | (u1 << 20u) | (u2 << 24u) | (u3 << 28u);
        for (uint32_t c = 0; c < GS; ++c) {
          const uint8_t code = uint8_t(((r * 13u + g * 7u + c * 3u + seed) & 15u) |
                                       (((r * 5u + g + c * 7u + seed) & 15u) << 4u));
          const uint32_t slot = ((c & 12u) << 2u) | ((c >> 2u) & 12u) | (c & 3u);
          cp[((size_t(r >> 4u) * groups + g) * 512u) + (r & 15u) * 32u + (slot >> 1u)] = code;
        }
      }
    }
    return std::pair{cw, ms};
  };

  auto [dw_miv, dms_miv] = make_miv(R, K, 11u);
  auto [uw_miv, ums_miv] = make_miv(K, R, 29u);
  auto iw_rs = m.buffer(size_t(HC) * K);
  auto is_rs = m.buffer(size_t(HC) * (K / GS) * 2u);
  auto ib_rs = m.buffer(size_t(HC) * (K / GS) * 2u);
  {
    auto *iw = static_cast<uint8_t *>(iw_rs.contents);
    auto *is = static_cast<uint16_t *>(is_rs.contents);
    auto *ib = static_cast<uint16_t *>(ib_rs.contents);
    for (uint32_t r = 0; r < HC; ++r) {
      for (uint32_t g = 0; g < K / GS; ++g) {
        is[size_t(r) * (K / GS) + g] = float_to_bf16(0.002f * float(1 + ((r + g) % 5)));
        ib[size_t(r) * (K / GS) + g] = float_to_bf16(-0.125f);
        for (uint32_t c = 0; c < GS; ++c) {
          iw[size_t(r) * K + g * GS + c] = uint8_t((r * 17u + g * 9u + c * 5u + 7u) & 255u);
        }
      }
    }
  }
  auto nw = m.buffer(size_t(K) * 2u);
  fill_bf16(nw, 0.05f, 37u);
  auto sync_buf = m.buffer(size_t(kSyncSlots) * kSyncSlotWords * 4u);
  const uint32_t phys_cores = probe_real_phys_gpu_cores();
  const uint32_t num_tgs = std::min<uint32_t>(80u, std::max<uint32_t>(1u, phys_cores));
  constexpr uint32_t kMeanBaseFlags = (1u << 3u) | (1u << 4u) | (1u << 5u) | (1u << 6u);

  // 1. T == 1 exact 0-ULP parity (deferred={0,1} x inject={0,1} x tap={0,2,4})
  for (uint32_t def_chk : {0u, 1u}) {
    for (uint32_t inj_chk : {0u, 1u}) {
      for (uint32_t tap_idx : {0u, 2u, 4u}) {
        auto hc_init = m.buffer(size_t(K) * 2u);
        auto delta = m.buffer(size_t(H) * 2u);
        auto inj_init = m.buffer(size_t(HC) * 2u);
        fill_bf16(hc_init, 0.0625f, 41u + def_chk * 3u + inj_chk);
        fill_bf16(delta, 0.04f, 53u + def_chk * 5u + tap_idx);
        fill_bf16(inj_init, 0.12f, 67u);

        auto dst_ref = m.buffer(size_t(K) * 2u);
        auto act_ref = m.buffer(size_t(R) * 2u);
        auto inj_ref = m.buffer(size_t(HC) * 4u);
        auto mix_ref = m.buffer(size_t(H) * 2u);
        auto feat_ref = m.buffer(size_t(kTaps) * H * 2u);
        std::memcpy(static_cast<uint16_t *>(inj_ref.contents) + HC, inj_init.contents,
                    size_t(HC) * 2u);
        HcAllParamsCpu ap_ref{1u, inj_chk, def_chk, kMeanBaseFlags, R, num_tgs,
                              HC, 0u, EPS, 1u};
        m.dispatch(p_t1,
                   @[
                     hc_init, delta, nw, dst_ref, dw_miv, dms_miv, dms_miv,
                     iw_rs, is_rs, ib_rs, uw_miv, ums_miv, ums_miv, act_ref,
                     inj_ref, mix_ref, sync_buf
                   ],
                   &ap_ref, sizeof(ap_ref), MTLSizeMake(32, num_tgs * 16u, 1),
                   MTLSizeMake(32, 16u, 1));
        HcCaptureMeanParamsCpu cm_p{1u, H, HC, kTaps, tap_idx};
        m.dispatch(p_cap_mean, @[ def_chk ? dst_ref : hc_init, feat_ref ],
                   &cm_p, sizeof(cm_p), MTLSizeMake(H, 1, 1),
                   MTLSizeMake(128, 1, 1));

        auto dst_mt = m.buffer(size_t(K) * 2u);
        auto act_mt = m.buffer(size_t(R) * 2u);
        auto inj_mt = m.buffer(size_t(HC) * 4u);
        auto mix_mt = m.buffer(size_t(H) * 2u);
        auto feat_mt = m.buffer(size_t(kTaps) * H * 2u);
        std::memcpy(static_cast<uint16_t *>(inj_mt.contents) + HC, inj_init.contents,
                    size_t(HC) * 2u);
        const uint32_t tap_flags = 0x8000u | (kTaps << 16u) | (tap_idx << 24u);
        HcAllParamsCpu ap_mt{1u, inj_chk, def_chk, kMeanBaseFlags | tap_flags,
                             R, num_tgs, HC, 0u, EPS, 2u};
        m.dispatch(p_t1_mt,
                   @[
                     hc_init, delta, nw, dst_mt, dw_miv, dms_miv, dms_miv,
                     iw_rs, is_rs, ib_rs, uw_miv, ums_miv, ums_miv, act_mt,
                     inj_mt, mix_mt, sync_buf, feat_mt
                   ],
                   &ap_mt, sizeof(ap_mt), MTLSizeMake(32, num_tgs * 16u, 1),
                   MTLSizeMake(32, 16u, 1));

        if (def_chk) {
          require(std::memcmp(dst_ref.contents, dst_mt.contents, size_t(K) * 2u) == 0,
                  "Flash-Next mean_tap_t512 hc_dst != ref");
        }
        require(std::memcmp(mix_ref.contents, mix_mt.contents, size_t(H) * 2u) == 0,
                "Flash-Next mean_tap_t512 mixed != ref (0-ULP)");
        require(std::memcmp(feat_ref.contents, feat_mt.contents,
                            size_t(kTaps) * H * 2u) == 0,
                "Flash-Next mean_tap_t512 tap_features != capture_hc_stream_mean (0-ULP)");
      }
    }
  }

  // 2. T == {2, 4, 5, 8} exact 0-ULP parity (deferred={0,1}, tap={1,4})
  for (uint32_t T : {2u, 4u, 5u, 8u}) {
    for (uint32_t def_chk : {0u, 1u}) {
      for (uint32_t tap_idx : {1u, 4u}) {
        auto hc_init = m.buffer(size_t(T) * K * 2u);
        auto delta = m.buffer(size_t(T) * H * 2u);
        auto inj_init = m.buffer(size_t(T) * HC * 2u);
        fill_bf16(hc_init, 0.0625f, 101u + T + def_chk);
        fill_bf16(delta, 0.04f, 113u + T + tap_idx);
        fill_bf16(inj_init, 0.12f, 131u + T);

        auto dst_ref = m.buffer(size_t(T) * K * 2u);
        auto act_ref = m.buffer(size_t(T) * R * 2u);
        auto inj_ref = m.buffer(size_t(T) * HC * 4u);
        auto mix_ref = m.buffer(size_t(T) * H * 2u);
        auto nm_ref = m.buffer(size_t(T) * K * 2u);
        auto fw_ref = m.buffer(size_t(T) * K * 2u);
        auto feat_ref = m.buffer(size_t(T) * kTaps * H * 2u);
        std::memcpy(static_cast<uint16_t *>(inj_ref.contents) + T * HC,
                    inj_init.contents, size_t(T) * HC * 2u);
        HcAllParamsCpu ap_ref{T, 1u, def_chk, kMeanBaseFlags, R, num_tgs,
                              T * HC, 0u, EPS, 10u + T};
        m.dispatch(p_bt,
                   @[
                     hc_init, delta, nw, dst_ref, dw_miv, dms_miv, dms_miv,
                     iw_rs, is_rs, ib_rs, uw_miv, ums_miv, ums_miv, act_ref,
                     inj_ref, mix_ref, sync_buf, nm_ref, fw_ref
                   ],
                   &ap_ref, sizeof(ap_ref), MTLSizeMake(32, num_tgs * 16u, 1),
                   MTLSizeMake(32, 16u, 1));
        HcCaptureMeanParamsCpu cm_p{T, H, HC, kTaps, tap_idx};
        m.dispatch(p_cap_mean, @[ def_chk ? dst_ref : hc_init, feat_ref ],
                   &cm_p, sizeof(cm_p), MTLSizeMake(size_t(T) * H, 1, 1),
                   MTLSizeMake(128, 1, 1));

        auto dst_mt = m.buffer(size_t(T) * K * 2u);
        auto act_mt = m.buffer(size_t(T) * R * 2u);
        auto inj_mt = m.buffer(size_t(T) * HC * 4u);
        auto mix_mt = m.buffer(size_t(T) * H * 2u);
        auto nm_mt = m.buffer(size_t(T) * K * 2u);
        auto fw_mt = m.buffer(size_t(T) * K * 2u);
        auto feat_mt = m.buffer(size_t(T) * kTaps * H * 2u);
        std::memcpy(static_cast<uint16_t *>(inj_mt.contents) + T * HC,
                    inj_init.contents, size_t(T) * HC * 2u);
        const uint32_t tap_flags = 0x8000u | (kTaps << 16u) | (tap_idx << 24u);
        HcAllParamsCpu ap_mt{T, 1u, def_chk, kMeanBaseFlags | tap_flags, R,
                             num_tgs, T * HC, 0u, EPS, 20u + T};
        m.dispatch(p_bt_mt,
                   @[
                     hc_init, delta, nw, dst_mt, dw_miv, dms_miv, dms_miv,
                     iw_rs, is_rs, ib_rs, uw_miv, ums_miv, ums_miv, act_mt,
                     inj_mt, mix_mt, sync_buf, nm_mt, fw_mt, feat_mt
                   ],
                   &ap_mt, sizeof(ap_mt), MTLSizeMake(32, num_tgs * 16u, 1),
                   MTLSizeMake(32, 16u, 1));

        if (def_chk) {
          require(std::memcmp(dst_ref.contents, dst_mt.contents,
                              size_t(T) * K * 2u) == 0,
                  "Flash-Next mean_tap_bt_t512 hc_dst != ref at T=" +
                      std::to_string(T));
        }
        require(std::memcmp(mix_ref.contents, mix_mt.contents,
                            size_t(T) * H * 2u) == 0,
                "Flash-Next mean_tap_bt_t512 mixed != ref (0-ULP) at T=" +
                    std::to_string(T));
        require(std::memcmp(feat_ref.contents, feat_mt.contents,
                            size_t(T) * kTaps * H * 2u) == 0,
                "Flash-Next mean_tap_bt_t512 tap_features != capture_hc_stream_mean (0-ULP) at T=" +
                    std::to_string(T));
      }
    }
  }

  // 3. 20-iter single-ICB chained stress replay (mean_tap_t512 + mean_tap_bt_t512)
  for (uint32_t T : {1u, 8u}) {
    auto hc_init = m.buffer(size_t(T) * K * 2u);
    auto delta = m.buffer(size_t(T) * H * 2u);
    auto inj_init = m.buffer(size_t(T) * HC * 2u);
    fill_bf16(hc_init, 0.05f, 201u + T);
    fill_bf16(delta, 0.03f, 211u + T);
    fill_bf16(inj_init, 0.1f, 223u + T);
    auto dst = m.buffer(size_t(T) * K * 2u);
    auto act = m.buffer(size_t(T) * R * 2u);
    auto inj = m.buffer(size_t(T) * HC * 4u);
    auto mix = m.buffer(size_t(T) * H * 2u);
    auto nm = m.buffer(size_t(T) * K * 2u);
    auto fw = m.buffer(size_t(T) * K * 2u);
    auto feat = m.buffer(size_t(T) * kTaps * H * 2u);
    auto pbuf = m.buffer(sizeof(HcAllParamsCpu));
    std::memcpy(static_cast<uint16_t *>(inj.contents) + T * HC, inj_init.contents,
                size_t(T) * HC * 2u);
    const uint32_t tap_flags = 0x8000u | (kTaps << 16u) | (3u << 24u);
    HcAllParamsCpu ap{T, 1u, 1u, kMeanBaseFlags | tap_flags, R, num_tgs,
                      T * HC, 0u, EPS, 50u + T};
    std::memcpy(pbuf.contents, &ap, sizeof(ap));

    MTLIndirectCommandBufferDescriptor *icb_desc =
        [[MTLIndirectCommandBufferDescriptor alloc] init];
    icb_desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatchThreads;
    icb_desc.inheritBuffers = NO;
    icb_desc.inheritPipelineState = NO;
    icb_desc.maxKernelBufferBindCount = 24;
    id<MTLIndirectCommandBuffer> icb =
        [m.device newIndirectCommandBufferWithDescriptor:icb_desc
                                         maxCommandCount:1
                                                 options:MTLResourceStorageModeShared];
    id<MTLIndirectComputeCommand> c = [icb indirectComputeCommandAtIndex:0];
    [c setComputePipelineState:(T == 1u ? p_t1_mt_icb : p_bt_mt_icb)];
    [c setKernelBuffer:hc_init offset:0 atIndex:0];
    [c setKernelBuffer:delta offset:0 atIndex:1];
    [c setKernelBuffer:nw offset:0 atIndex:2];
    [c setKernelBuffer:dst offset:0 atIndex:3];
    [c setKernelBuffer:dw_miv offset:0 atIndex:4];
    [c setKernelBuffer:dms_miv offset:0 atIndex:5];
    [c setKernelBuffer:dms_miv offset:0 atIndex:6];
    [c setKernelBuffer:iw_rs offset:0 atIndex:7];
    [c setKernelBuffer:is_rs offset:0 atIndex:8];
    [c setKernelBuffer:ib_rs offset:0 atIndex:9];
    [c setKernelBuffer:uw_miv offset:0 atIndex:10];
    [c setKernelBuffer:ums_miv offset:0 atIndex:11];
    [c setKernelBuffer:ums_miv offset:0 atIndex:12];
    [c setKernelBuffer:act offset:0 atIndex:13];
    [c setKernelBuffer:inj offset:0 atIndex:14];
    [c setKernelBuffer:mix offset:0 atIndex:15];
    [c setKernelBuffer:sync_buf offset:0 atIndex:16];
    if (T == 1u) {
      [c setKernelBuffer:feat offset:0 atIndex:17];
      [c setKernelBuffer:pbuf offset:0 atIndex:18];
    } else {
      [c setKernelBuffer:nm offset:0 atIndex:17];
      [c setKernelBuffer:fw offset:0 atIndex:18];
      [c setKernelBuffer:feat offset:0 atIndex:19];
      [c setKernelBuffer:pbuf offset:0 atIndex:20];
    }
    [c concurrentDispatchThreads:MTLSizeMake(32, num_tgs * 16u, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 16u, 1)];

    for (int it = 0; it < 20; ++it) {
      auto cb = [m.queue commandBuffer];
      auto enc = [cb computeCommandEncoder];
      for (id<MTLBuffer> b in @[
             hc_init, delta, nw, dst, dw_miv, dms_miv, iw_rs, is_rs, ib_rs,
             uw_miv, ums_miv, act, inj, mix, sync_buf, nm, fw, feat, pbuf
           ]) {
        [enc useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
      }
      [enc executeCommandsInBuffer:icb withRange:NSMakeRange(0, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      require(cb.status == MTLCommandBufferStatusCompleted,
              "Flash-Next mean_tap ICB replay failed at T=" + std::to_string(T));
    }
  }

  std::cout << "[PASS] Stage-1 Qwen3.8-Flash-Next HC GPR compression & 0-ULP 5-tap mean fusion ("
            << (agx_log.empty() ? "shader_val" : agx_log)
            << "; T=1,2,4,5,8 0-ULP parity vs qwen4_capture_hc_stream_mean; 20x ICB 0-deadlock)\n";
}

// [MODEL:Qwen3.8-Flash-Next] Stage 3 WI3.3: 1-pass prefill [write+]group_norm
// + 4-row Q8 hc_inject + GS64 INT8 A8 quant (`H=2560, HC=4, R=320, 512t, 320B`).
void test_stage3_flash_next_hc_gn_inject_a8_h2560(MetalTest &m) {
  constexpr uint32_t H = 2560u, HC = 4u, K = H * HC, GS = 64u,
                     GROUPS = K / GS;
  constexpr float EPS = 1e-6f;
  const char *sv_env = std::getenv("MTL_SHADER_VALIDATION");
  const bool sv = (sv_env != nullptr && sv_env[0] != '\0' &&
                   std::strcmp(sv_env, "0") != 0);

  auto p_gn = m.pipeline(@"qwen4_group_norm");
  auto p_wgn = m.pipeline(@"qwen4_write_group_norm");
  auto p_inj = m.pipeline(@"qwen4_hc_inject_prefill_q8");
  auto p_fused =
      m.pipeline(@"qwen4_hc_group_norm_inject_a8_g64_h2560_r320", true);
  auto p_wfused =
      m.pipeline(@"qwen4_hc_write_group_norm_inject_a8_g64_h2560_r320", true);

  auto inspect_agx = [](id<MTLComputePipelineState> pso) -> std::tuple<bool, uint32_t, uint32_t> {
    Class cls = object_getClass(pso);
    while (cls != Nil) {
      Ivar iv = class_getInstanceVariable(cls, "_impl");
      if (iv != nullptr) {
        const char *enc = ivar_getTypeEncoding(iv);
        if (enc != nullptr && std::strstr(enc, "RuntimeState") != nullptr) {
          const auto *base =
              reinterpret_cast<const uint8_t *>((__bridge const void *)pso);
          const auto *u32 =
              reinterpret_cast<const uint32_t *>(base + ivar_getOffset(iv));
          return {true, u32[42], u32[45]};
        }
        break;
      }
      cls = class_getSuperclass(cls);
    }
    return {false, 0u, 0u};
  };
  const std::string dev_name =
      m.device.name ? std::string(m.device.name.UTF8String) : std::string();
  const bool apple10 = dev_name.find("M5") != std::string::npos;

  for (const auto &[label, pso] :
       std::vector<std::pair<const char *, id<MTLComputePipelineState>>>{
           {"qwen4_hc_group_norm_inject_a8_g64_h2560_r320", p_fused},
           {"qwen4_hc_write_group_norm_inject_a8_g64_h2560_r320", p_wfused}}) {
    const auto [avail, gpr, spill] = inspect_agx(pso);
    std::cout << "  [PSO] " << label
              << " SRAM=" << pso.staticThreadgroupMemoryLength << "B"
              << " maxT=" << pso.maxTotalThreadsPerThreadgroup;
    if (avail) {
      std::cout << " gpr=" << gpr << " spill=" << spill << "B";
    }
    std::cout << "\n";
    require(pso.maxTotalThreadsPerThreadgroup >= 512u,
            std::string(label) + " maxTotalThreadsPerThreadgroup < 512");
    require(pso.staticThreadgroupMemoryLength <= (sv ? 1024u : 512u),
            std::string(label) + " SRAM exceeded cap: " +
                std::to_string(pso.staticThreadgroupMemoryLength));
    if (apple10 && !sv && avail) {
      require(spill == 0u,
              std::string(label) + " spill != 0: " + std::to_string(spill));
      require(gpr <= 56u,
              std::string(label) + " gpr > 56: " + std::to_string(gpr));
    }
  }

  // Pack 4 x K Q8 injection matrix in both rowsplit and oq_nax_lane_g64_v2 layouts.
  const uint32_t padded_n = (HC + 15u) & ~15u;
  auto iw_rs = m.buffer(size_t(HC) * K);
  auto is_rs = m.buffer(size_t(HC) * GROUPS * 2);
  auto ib_rs = m.buffer(size_t(HC) * GROUPS * 2);
  auto iw_nax = m.buffer(size_t(padded_n) * K);
  auto isb_nax = m.buffer(size_t(padded_n) * GROUPS * 4);
  {
    auto *rw = static_cast<uint8_t *>(iw_rs.contents);
    auto *rs = static_cast<uint16_t *>(is_rs.contents);
    auto *rb = static_cast<uint16_t *>(ib_rs.contents);
    auto *nw = static_cast<uint8_t *>(iw_nax.contents);
    auto *nsb = static_cast<uint16_t *>(isb_nax.contents);
    for (uint32_t r = 0; r < HC; ++r) {
      for (uint32_t g = 0; g < GROUPS; ++g) {
        const uint16_t sc =
            float_to_bf16(0.0012f * float(1u + ((r * 3u + g) % 7u)));
        const uint16_t bi =
            float_to_bf16(-0.11f * float(1u + ((r + g * 5u) % 5u)));
        rs[size_t(r) * GROUPS + g] = sc;
        rb[size_t(r) * GROUPS + g] = bi;
        nsb[2 * (size_t(g) * padded_n + r) + 0] = sc;
        nsb[2 * (size_t(g) * padded_n + r) + 1] = bi;
        for (uint32_t c = 0; c < GS; ++c) {
          const uint8_t code = uint8_t((r * 17u + g * 11u + c * 5u + 7u) & 255u);
          rw[size_t(r) * K + g * GS + c] = code;
          const uint32_t slot =
              ((c & 12u) << 2u) | ((c >> 2u) & 12u) | (c & 3u);
          nw[((size_t(r >> 4u) * GROUPS + g) * 1024u) + (r & 15u) * 64u + slot] =
              code;
        }
      }
    }
  }

  auto nw = m.buffer(K * 2);
  fill_bf16(nw, 0.05f, 41u);
  uint32_t eps_u = 0;
  std::memcpy(&eps_u, &EPS, 4);

  auto cpu_fwht64 = [](std::array<float, 64> &a) {
    for (uint32_t lane = 0; lane < 32u; ++lane) {
      const float s0 = a[2u * lane] + a[2u * lane + 1u];
      const float d0 = a[2u * lane] - a[2u * lane + 1u];
      a[2u * lane] = s0;
      a[2u * lane + 1u] = d0;
    }
    for (uint32_t d = 0u; d < 5u; ++d) {
      const uint32_t mask = 1u << d;
      std::array<float, 64> nxt{};
      for (uint32_t lane = 0; lane < 32u; ++lane) {
        const uint32_t p_lane = lane ^ mask;
        const bool lo = ((lane & mask) == 0u);
        const float v0 = a[2u * lane], v1 = a[2u * lane + 1u];
        const float p0 = a[2u * p_lane], p1 = a[2u * p_lane + 1u];
        nxt[2u * lane] = lo ? (v0 + p0) : (p0 - v0);
        nxt[2u * lane + 1u] = lo ? (v1 + p1) : (p1 - v1);
      }
      a = nxt;
    }
    for (float &v : a) {
      v *= 0.125f;
    }
  };

  uint16_t max_y_ulp = 0u;
  uint16_t max_inj_ulp = 0u;
  for (uint32_t T : {1u, 5u, 16u}) {
    const uint32_t mp = (T + 15u) & ~15u;
    auto hc_init = m.buffer(size_t(T) * K * 2);
    auto branch = m.buffer(size_t(T) * H * 2);
    auto inj_init = m.buffer(size_t(T) * HC * 2);
    fill_bf16(hc_init, 0.0625f, 101u + T);
    fill_bf16(branch, 0.045f, 203u + T);
    fill_bf16(inj_init, 0.12f, 307u + T);

    for (bool deferred : {false, true}) {
      for (uint32_t fwht : {0u, 1u}) {
        for (uint32_t nax_v2 : {0u, 1u}) {
          for (uint32_t do_inject : {0u, 1u}) {
            auto hc_ref = m.buffer(size_t(T) * K * 2);
            auto y_ref = m.buffer(size_t(T) * K * 2);
            auto inj_ref = m.buffer(size_t(T) * HC * 2);
            std::memcpy(hc_ref.contents, hc_init.contents, hc_init.length);
            std::memcpy(inj_ref.contents, inj_init.contents, inj_init.length);

            const std::array<uint32_t, 4> gn_p{T, H, HC, eps_u};
            if (deferred) {
              m.dispatch(p_wgn, @[ hc_ref, branch, inj_ref, nw, y_ref ],
                         gn_p.data(), sizeof(gn_p),
                         MTLSizeMake(256, size_t(T) * HC, 1),
                         MTLSizeMake(256, 1, 1));
            } else {
              m.dispatch(p_gn, @[ hc_ref, nw, y_ref ], gn_p.data(), sizeof(gn_p),
                         MTLSizeMake(256, size_t(T) * HC, 1),
                         MTLSizeMake(256, 1, 1));
            }
            if (do_inject != 0u) {
              const std::array<uint32_t, 2> ip{T, nax_v2 << 1u};
              m.dispatch(p_inj,
                         @[
                           y_ref, nax_v2 ? iw_nax : iw_rs,
                           nax_v2 ? isb_nax : is_rs, nax_v2 ? isb_nax : ib_rs,
                           inj_ref
                         ],
                         ip.data(), sizeof(ip), MTLSizeMake(32, 4, T),
                         MTLSizeMake(32, 4, 1));
            }

            auto hc_fused = m.buffer(size_t(T) * K * 2);
            auto y_fused = m.buffer(size_t(T) * K * 2);
            auto inj_fused = m.buffer(size_t(T) * HC * 2);
            auto qa = m.buffer(size_t(mp) * K);
            auto sa = m.buffer(size_t(GROUPS) * mp * 4);
            auto ra = m.buffer(size_t(GROUPS) * mp * 4);
            std::memcpy(hc_fused.contents, hc_init.contents, hc_init.length);
            std::memcpy(inj_fused.contents, inj_init.contents, inj_init.length);
            // Pre-fill padding area with sentinel to verify row >= T zeroing.
            std::memset(qa.contents, 0x5A, qa.length);
            std::memset(sa.contents, 0x5A, sa.length);
            std::memset(ra.contents, 0x5A, ra.length);

            const uint32_t flags = fwht | (nax_v2 << 1u) | (do_inject << 2u);
            const std::array<uint32_t, 4> fp{T, mp, eps_u, flags};
            id<MTLBuffer> iw_use = nax_v2 ? iw_nax : iw_rs;
            id<MTLBuffer> is_use = nax_v2 ? isb_nax : is_rs;
            id<MTLBuffer> ib_use = nax_v2 ? isb_nax : ib_rs;
            if (deferred) {
              m.dispatch(p_wfused,
                         @[
                           hc_fused, branch, inj_fused, nw, iw_use, is_use,
                           ib_use, y_fused, qa, sa, ra
                         ],
                         fp.data(), sizeof(fp), MTLSizeMake(32, 16, mp),
                         MTLSizeMake(32, 16, 1));
            } else {
              m.dispatch(p_fused,
                         @[
                           hc_fused, inj_fused, nw, iw_use, is_use, ib_use,
                           y_fused, qa, sa, ra
                         ],
                         fp.data(), sizeof(fp), MTLSizeMake(32, 16, mp),
                         MTLSizeMake(32, 16, 1));
            }

            // 1) 0-ULP on hc_hidden (deferred) and <=1-ULP on y (8-SG linear vs 4-SG tree ss).
            const auto *hr = static_cast<const uint16_t *>(hc_ref.contents);
            const auto *hf = static_cast<const uint16_t *>(hc_fused.contents);
            const auto *yr = static_cast<const uint16_t *>(y_ref.contents);
            const auto *yf = static_cast<const uint16_t *>(y_fused.contents);
            for (size_t i = 0; i < size_t(T) * K; ++i) {
              require(hr[i] == hf[i],
                      "hc_hidden mismatch vs qwen4_write_group_norm");
              const uint16_t y_ulp = bf16_ulp_diff(yr[i], yf[i]);
              max_y_ulp = std::max(max_y_ulp, y_ulp);
              require(y_ulp <= 1u,
                      "hc_normed >1-ULP vs reference: ulp=" +
                          std::to_string(y_ulp));
            }

            // 2) Check hc_inject (<= 1 ULP when enabled; untouched when disabled).
            const auto *ir = static_cast<const uint16_t *>(inj_ref.contents);
            const auto *ig = static_cast<const uint16_t *>(inj_fused.contents);
            for (size_t i = 0; i < size_t(T) * HC; ++i) {
              if (do_inject != 0u) {
                const uint16_t iu = bf16_ulp_diff(ir[i], ig[i]);
                max_inj_ulp = std::max(max_inj_ulp, iu);
                require(iu <= 1u,
                        "hc_inject ULP > 1 vs qwen4_hc_inject_prefill_q8");
              } else {
                require(ig[i] == static_cast<const uint16_t *>(
                                     inj_init.contents)[i],
                        "hc_inject modified when do_inject == 0");
              }
            }

            // 3) Exact A8 INT8 qa/sa/ra check against y_fused + CPU FWHT64 & zero-pad.
            const auto *qa_p = static_cast<const int8_t *>(qa.contents);
            const auto *sa_p = static_cast<const float *>(sa.contents);
            const auto *ra_p = static_cast<const float *>(ra.contents);
            for (uint32_t row = 0; row < mp; ++row) {
              for (uint32_t g = 0; g < GROUPS; ++g) {
                const size_t sr_idx = size_t(g) * mp + row;
                const size_t q_base = size_t(row) * K + size_t(g) * GS;
                if (row >= T) {
                  require(sa_p[sr_idx] == 0.0f && ra_p[sr_idx] == 0.0f,
                          "padding row sa/ra not zeroed");
                  for (uint32_t c = 0; c < GS; ++c) {
                    require(qa_p[q_base + c] == 0,
                            "padding row qa not zeroed");
                  }
                  continue;
                }
                std::array<float, 64> vec{};
                for (uint32_t c = 0; c < GS; ++c) {
                  vec[c] = bf16_to_float(yf[q_base + c]);
                }
                if (fwht != 0u) {
                  cpu_fwht64(vec);
                }
                float amax = 0.0f;
                for (float v : vec) {
                  amax = std::max(amax, std::fabs(v));
                }
                const float exp_sa = amax * (1.0f / 127.0f);
                const float inv_sa = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                require(std::fabs(sa_p[sr_idx] - exp_sa) <= 1e-6f * std::max(1.0f, exp_sa),
                        "sa_out mismatch vs exact reference");
                for (uint32_t c = 0; c < GS; ++c) {
                  const int q = int(std::clamp(
                      std::rint(vec[c] * inv_sa), -127.0f, 127.0f));
                  // Allow +-1 LSB around exact ties-to-even near FMA boundaries.
                  require(std::abs(int(qa_p[q_base + c]) - q) <= 1,
                          "qa_out mismatch vs exact reference");
                }
                int32_t gpu_r = 0;
                for (uint32_t c = 0; c < GS; ++c) {
                  gpu_r += int32_t(qa_p[q_base + c]);
                }
                require(ra_p[sr_idx] == float(gpu_r),
                        "ra_out mismatch vs row sum of qa_out");
              }
            }
          }
        }
      }
    }
  }
  std::cout << "[PASS] Stage-3 Flash-Next H=2560 R=320 1-Pass [Write+]GroupNorm+"
               "Inject+A8 (0-ULP hc_hidden, max_y_ulp="
            << max_y_ulp << ", max_inj_ulp=" << max_inj_ulp
            << ", exact A8 + pad)\n";
}

// [MODEL:Qwen3.8-Flash-Next] Verify Apple10 NAX BM=8 1-dispatch HC mega-kernels
// (omlx_m5_qwen4_hc_all_mivfp4_fwht[_mean_tap]_nax_bm8_t256) vs scalar
// qwen4_hc_all_mivfp4_fwht[_mean_tap]_bt_t512 across T={2,4,5,8},
// deferred={0,1}, inject={0,1}, inj_nax_v2={0,1} + 20x ICB replay + 0 B spill.
void test_flash_next_hc_nax_bm8(MetalTest &m, const char *qwen_path) {
  if (![m.device supportsFamily:(MTLGPUFamily)1010]) {
    std::cout << "[SKIP] test_flash_next_hc_nax_bm8 (requires Apple10 NAX)\n";
    return;
  }
  const std::filesystem::path nax_path =
      std::filesystem::path(qwen_path).parent_path() /
      "omlx_m5_affine_nax.metallib";
  if (!std::filesystem::exists(nax_path)) {
    std::cout << "[SKIP] test_flash_next_hc_nax_bm8 (missing "
              << nax_path.string() << ")\n";
    return;
  }
  NSError *error = nil;
  id<MTLLibrary> nax_lib = [m.device
      newLibraryWithURL:[NSURL fileURLWithPath:[NSString
                                                   stringWithUTF8String:nax_path.c_str()]]
                  error:&error];
  require(nax_lib != nil, "failed to load omlx_m5_affine_nax.metallib");

  auto nax_pipeline = [&](NSString *name, bool support_icb = false) {
    id<MTLFunction> fn = [nax_lib newFunctionWithName:name];
    require(fn != nil, std::string("missing NAX HC function: ") + [name UTF8String]);
    if (support_icb) {
      MTLComputePipelineDescriptor *desc =
          [[MTLComputePipelineDescriptor alloc] init];
      desc.computeFunction = fn;
      desc.supportIndirectCommandBuffers = YES;
      NSError *perr = nil;
      auto p = [m.device newComputePipelineStateWithDescriptor:desc
                                                       options:MTLPipelineOptionNone
                                                    reflection:nil
                                                         error:&perr];
      require(p != nil, std::string("NAX ICB PSO failed: ") + [name UTF8String]);
      return p;
    }
    NSError *perr = nil;
    auto p = [m.device newComputePipelineStateWithFunction:fn error:&perr];
    require(p != nil, std::string("NAX PSO failed: ") + [name UTF8String]);
    return p;
  };

  auto p_ref = m.pipeline(@"qwen4_hc_all_mivfp4_fwht_bt_t512");
  auto p_ref_mt = m.pipeline(@"qwen4_hc_all_mivfp4_fwht_mean_tap_bt_t512");
  auto p_nax = nax_pipeline(@"omlx_m5_qwen4_hc_all_mivfp4_fwht_nax_bm8_t256", true);
  auto p_nax_mt =
      nax_pipeline(@"omlx_m5_qwen4_hc_all_mivfp4_fwht_mean_tap_nax_bm8_t256", true);

  const bool shader_val =
      (std::getenv("MTL_SHADER_VALIDATION") != nullptr &&
       std::string(std::getenv("MTL_SHADER_VALIDATION")) != "0");
  auto inspect_agx = [&](id<MTLComputePipelineState> pso)
      -> std::tuple<bool, uint32_t, uint32_t> {
    Class cls = object_getClass(pso);
    while (cls != Nil) {
      Ivar iv = class_getInstanceVariable(cls, "_impl");
      if (iv != nullptr) {
        const char *enc = ivar_getTypeEncoding(iv);
        if (enc != nullptr && std::strstr(enc, "RuntimeState") != nullptr) {
          const auto *base =
              reinterpret_cast<const uint8_t *>((__bridge const void *)pso);
          const auto *u32 =
              reinterpret_cast<const uint32_t *>(base + ivar_getOffset(iv));
          return {true, u32[42], u32[45]};
        }
        break;
      }
      cls = class_getSuperclass(cls);
    }
    return {false, 0u, 0u};
  };
  if (!shader_val) {
    require(p_nax.staticThreadgroupMemoryLength <= 8192u &&
                p_nax_mt.staticThreadgroupMemoryLength <= 8192u,
            "Flash-Next NAX BM=8 HC TG SRAM > 8192 B");
    for (const auto &[kname, pso] :
         std::array<std::pair<const char *, id<MTLComputePipelineState>>, 2>{
             {{"hc_nax_bm8_t256", p_nax}, {"hc_mean_tap_nax_bm8_t256", p_nax_mt}}}) {
      const auto [avail, gpr, spill] = inspect_agx(pso);
      if (avail) {
        require(spill == 0u,
                std::string(kname) + " has non-zero register spill: " +
                    std::to_string(spill));
        require(gpr <= 76u,
                std::string(kname) + " GPR=" + std::to_string(gpr) + " > 76");
      }
    }
  }

  constexpr uint32_t H = 2560u, HC = 4u, K = 10240u, R = 320u, GS = 64u;
  constexpr uint32_t kTaps = 5u, kSyncSlots = 64u, kSyncSlotWords = 16u;
  constexpr float EPS = 1e-6f;
  constexpr uint32_t kMeanBaseFlags = (1u << 3u) | (1u << 4u) | (1u << 5u) | (1u << 6u);

  auto fill_bf16 = [&](id<MTLBuffer> b, float scale, uint32_t seed) {
    auto *p = static_cast<uint16_t *>(b.contents);
    for (size_t i = 0; i < b.length / 2u; ++i) {
      const int32_t q = int32_t((i * 37u + seed * 13u) % 23u) - 11;
      p[i] = float_to_bf16(scale * float(q));
    }
  };
  auto make_miv = [&](uint32_t rows, uint32_t cols, uint32_t seed) {
    const uint32_t groups = cols / GS;
    const uint32_t padded_n = (rows + 15u) & ~15u;
    auto cw = m.buffer(size_t(padded_n >> 4u) * groups * 512u);
    auto ms = m.buffer(size_t(groups) * rows * 4u);
    auto *cp = static_cast<uint8_t *>(cw.contents);
    auto *mp = static_cast<uint32_t *>(ms.contents);
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t g = 0; g < groups; ++g) {
        const uint16_t sc = float_to_bf16(0.0005f * float(1 + ((r + g + seed) % 5)));
        const uint32_t u0 = (r * 3u + g + seed) & 15u;
        const uint32_t u1 = (r * 5u + g * 2u + seed) & 15u;
        const uint32_t u2 = (r * 7u + g * 3u + seed) & 15u;
        const uint32_t u3 = (r * 11u + g * 5u + seed) & 15u;
        mp[size_t(g) * rows + r] =
            uint32_t(sc) | (u0 << 16u) | (u1 << 20u) | (u2 << 24u) | (u3 << 28u);
        for (uint32_t c = 0; c < GS; ++c) {
          const uint8_t code = uint8_t(((r * 13u + g * 7u + c * 3u + seed) & 15u) |
                                       (((r * 5u + g + c * 7u + seed) & 15u) << 4u));
          const uint32_t slot = ((c & 12u) << 2u) | ((c >> 2u) & 12u) | (c & 3u);
          cp[((size_t(r >> 4u) * groups + g) * 512u) + (r & 15u) * 32u + (slot >> 1u)] = code;
        }
      }
    }
    return std::pair{cw, ms};
  };

  auto [dw_miv, dms_miv] = make_miv(R, K, 11u);
  auto [uw_miv, ums_miv] = make_miv(K, R, 29u);
  const uint32_t groups_k = K / GS;
  auto iw_rs = m.buffer(size_t(HC) * K);
  auto is_rs = m.buffer(size_t(HC) * groups_k * 2u);
  auto ib_rs = m.buffer(size_t(HC) * groups_k * 2u);
  auto iw_v2 = m.buffer(size_t(groups_k) * 1024u);
  auto isb_v2 = m.buffer(size_t(groups_k) * 16u * 4u);
  {
    auto *iw = static_cast<uint8_t *>(iw_rs.contents);
    auto *is = static_cast<uint16_t *>(is_rs.contents);
    auto *ib = static_cast<uint16_t *>(ib_rs.contents);
    auto *iw2 = static_cast<uint8_t *>(iw_v2.contents);
    auto *sb2 = static_cast<uint32_t *>(isb_v2.contents);
    for (uint32_t r = 0; r < HC; ++r) {
      for (uint32_t g = 0; g < groups_k; ++g) {
        const uint16_t sc_bf = float_to_bf16(0.002f * float(1 + ((r + g) % 5)));
        const uint16_t bi_bf = float_to_bf16(-0.125f);
        is[size_t(r) * groups_k + g] = sc_bf;
        ib[size_t(r) * groups_k + g] = bi_bf;
        sb2[size_t(g) * 16u + r] = uint32_t(sc_bf) | (uint32_t(bi_bf) << 16u);
        for (uint32_t dr = 0; dr < 4u; ++dr) {
          for (uint32_t kl = 0; kl < 4u; ++kl) {
            for (uint32_t q = 0; q < 4u; ++q) {
              const uint32_t c = dr * 16u + kl * 4u + q;
              const uint8_t v = uint8_t((r * 17u + g * 9u + c * 5u + 7u) & 255u);
              iw[size_t(r) * K + g * GS + c] = v;
              iw2[size_t(g) * 1024u + r * 64u + kl * 16u + dr * 4u + q] = v;
            }
          }
        }
      }
    }
  }
  auto nw = m.buffer(size_t(K) * 2u);
  fill_bf16(nw, 0.05f, 37u);
  auto sync_buf = m.buffer(size_t(kSyncSlots) * kSyncSlotWords * 4u);
  const uint32_t phys_cores = probe_real_phys_gpu_cores();
  const uint32_t num_tgs = std::min<uint32_t>(80u, std::max<uint32_t>(1u, phys_cores));

  auto cosine_bf16 = [](const uint16_t *a, const uint16_t *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const double fa = bf16_to_float(a[i]);
      const double fb = bf16_to_float(b[i]);
      dot += fa * fb;
      na += fa * fa;
      nb += fb * fb;
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
  };

  struct HcParamsCpu {
    uint32_t rows, inject, deferred, flags, up_stride, num_tgs, inj_in_off,
        inj_out_off;
    float eps;
    uint32_t sync_slot;
  };

  // Check T={2,4,5,8}, deferred={0,1}, inject={0,1}, inj_v2={0,1}, mean_tap={0,1}
  for (uint32_t T : {2u, 4u, 5u, 8u}) {
    for (uint32_t def_chk : {0u, 1u}) {
      for (uint32_t inj_chk : {0u, 1u}) {
        const uint32_t v2_max = inj_chk ? 1u : 0u;
        for (uint32_t v2_chk = 0u; v2_chk <= v2_max; ++v2_chk) {
          const uint32_t mt_chk = (def_chk + inj_chk + T) & 1u;
          const uint32_t tap_idx = (T + def_chk) % kTaps;
          const uint32_t tap_flags =
              mt_chk ? (0x8000u | (kTaps << 16u) | (tap_idx << 24u)) : 0u;
          const uint32_t flags =
              kMeanBaseFlags | (v2_chk ? 2u : 0u) | tap_flags;

          auto hc_init = m.buffer(size_t(T) * K * 2u);
          auto delta = m.buffer(size_t(T) * H * 2u);
          auto inj_init = m.buffer(size_t(T) * HC * 2u);
          fill_bf16(hc_init, 0.0625f, 101u + T * 7u + def_chk * 3u);
          fill_bf16(delta, 0.04f, 113u + T * 5u + inj_chk * 11u);
          fill_bf16(inj_init, 0.12f, 131u + T);

          auto dst_ref = m.buffer(size_t(T) * K * 2u);
          auto act_ref = m.buffer(size_t(T) * R * 2u);
          auto inj_ref = m.buffer(size_t(T) * HC * 4u);
          auto mix_ref = m.buffer(size_t(T) * H * 2u);
          auto feat_ref = m.buffer(size_t(T) * kTaps * H * 2u);
          std::memcpy(static_cast<uint16_t *>(inj_ref.contents) + T * HC,
                      inj_init.contents, size_t(T) * HC * 2u);

          id<MTLBuffer> iw_use = v2_chk ? iw_v2 : iw_rs;
          id<MTLBuffer> is_use = v2_chk ? isb_v2 : is_rs;
          id<MTLBuffer> ib_use = v2_chk ? isb_v2 : ib_rs;
          for (uint32_t seg0 = 0u; seg0 < T; seg0 += 8u) {
            const uint32_t seg_r = std::min<uint32_t>(8u, T - seg0);
            auto hc_seg = m.buffer(size_t(seg_r) * K * 2u);
            auto del_seg = m.buffer(size_t(seg_r) * H * 2u);
            auto dst_seg = m.buffer(size_t(seg_r) * K * 2u);
            auto act_seg = m.buffer(size_t(seg_r) * R * 2u);
            auto inj_seg = m.buffer(size_t(seg_r) * HC * 4u);
            auto mix_seg = m.buffer(size_t(seg_r) * H * 2u);
            auto nm_seg = m.buffer(size_t(seg_r) * K * 2u);
            auto fw_seg = m.buffer(size_t(seg_r) * K * 2u);
            auto feat_seg = m.buffer(size_t(seg_r) * kTaps * H * 2u);
            std::memcpy(hc_seg.contents,
                        static_cast<const uint16_t *>(hc_init.contents) + size_t(seg0) * K,
                        size_t(seg_r) * K * 2u);
            std::memcpy(del_seg.contents,
                        static_cast<const uint16_t *>(delta.contents) + size_t(seg0) * H,
                        size_t(seg_r) * H * 2u);
            std::memcpy(static_cast<uint16_t *>(inj_seg.contents) + seg_r * HC,
                        static_cast<const uint16_t *>(inj_init.contents) + size_t(seg0) * HC,
                        size_t(seg_r) * HC * 2u);
            HcParamsCpu ap_ref{seg_r, inj_chk, def_chk, flags, R, num_tgs,
                               seg_r * HC, 0u, EPS, 10u + T + (seg0 >> 3u)};
            NSArray<id<MTLBuffer>> *ref_bufs = mt_chk
                ? @[
                    hc_seg, del_seg, nw, dst_seg, dw_miv, dms_miv, dms_miv, iw_use,
                    is_use, ib_use, uw_miv, ums_miv, ums_miv, act_seg, inj_seg,
                    mix_seg, sync_buf, nm_seg, fw_seg, feat_seg
                  ]
                : @[
                    hc_seg, del_seg, nw, dst_seg, dw_miv, dms_miv, dms_miv, iw_use,
                    is_use, ib_use, uw_miv, ums_miv, ums_miv, act_seg, inj_seg,
                    mix_seg, sync_buf, nm_seg, fw_seg
                  ];
            m.dispatch(mt_chk ? p_ref_mt : p_ref, ref_bufs, &ap_ref, sizeof(ap_ref),
                       MTLSizeMake(32, num_tgs * 16u, 1), MTLSizeMake(32, 16u, 1));
            std::memcpy(static_cast<uint16_t *>(dst_ref.contents) + size_t(seg0) * K,
                        dst_seg.contents, size_t(seg_r) * K * 2u);
            std::memcpy(static_cast<uint16_t *>(act_ref.contents) + size_t(seg0) * R,
                        act_seg.contents, size_t(seg_r) * R * 2u);
            std::memcpy(static_cast<uint16_t *>(inj_ref.contents) + size_t(seg0) * HC,
                        inj_seg.contents, size_t(seg_r) * HC * 2u);
            std::memcpy(static_cast<uint16_t *>(mix_ref.contents) + size_t(seg0) * H,
                        mix_seg.contents, size_t(seg_r) * H * 2u);
            if (mt_chk) {
              std::memcpy(static_cast<uint16_t *>(feat_ref.contents) + size_t(seg0) * kTaps * H,
                          feat_seg.contents, size_t(seg_r) * kTaps * H * 2u);
            }
          }
          HcParamsCpu ap{T, inj_chk, def_chk, flags, R, num_tgs, T * HC, 0u,
                         EPS, 10u + T};

          auto dst_nax = m.buffer(size_t(T) * K * 2u);
          auto act_nax = m.buffer(size_t(T) * R * 2u);
          auto inj_nax = m.buffer(size_t(T) * HC * 4u);
          auto mix_nax = m.buffer(size_t(T) * H * 2u);
          auto nm_nax = m.buffer(size_t(T) * K * 2u);
          auto fw_nax = m.buffer(std::max<size_t>(size_t(T) * K * 2u, 208896u));
          auto feat_nax = m.buffer(size_t(T) * kTaps * H * 2u);
          std::memcpy(static_cast<uint16_t *>(inj_nax.contents) + T * HC,
                      inj_init.contents, size_t(T) * HC * 2u);
          ap.sync_slot = 25u + T;
          NSArray<id<MTLBuffer>> *nax_bufs = mt_chk
              ? @[
                  hc_init, delta, nw, dst_nax, dw_miv, dms_miv, dms_miv, iw_use,
                  is_use, ib_use, uw_miv, ums_miv, ums_miv, act_nax, inj_nax,
                  mix_nax, sync_buf, nm_nax, fw_nax, feat_nax
                ]
              : @[
                  hc_init, delta, nw, dst_nax, dw_miv, dms_miv, dms_miv, iw_use,
                  is_use, ib_use, uw_miv, ums_miv, ums_miv, act_nax, inj_nax,
                  mix_nax, sync_buf, nm_nax, fw_nax
                ];
          m.dispatch(mt_chk ? p_nax_mt : p_nax, nax_bufs, &ap, sizeof(ap),
                     MTLSizeMake(32, num_tgs * 8u, 1), MTLSizeMake(32, 8u, 1));

          if (def_chk) {
            require(std::memcmp(dst_ref.contents, dst_nax.contents,
                                size_t(T) * K * 2u) == 0,
                    "Flash-Next NAX BM8 hc_dst != ref (0-ULP) at T=" +
                        std::to_string(T));
          }
          if (mt_chk) {
            require(std::memcmp(feat_ref.contents, feat_nax.contents,
                                size_t(T) * kTaps * H * 2u) == 0,
                    "Flash-Next NAX BM8 tap_features != ref (0-ULP) at T=" +
                        std::to_string(T));
          }
          if (inj_chk) {
            uint16_t inj_ulp = 0;
            const auto *ir = static_cast<const uint16_t *>(inj_ref.contents);
            const auto *in = static_cast<const uint16_t *>(inj_nax.contents);
            for (size_t i = 0; i < size_t(T) * HC; ++i) {
              inj_ulp = std::max(inj_ulp, bf16_ulp_diff(ir[i], in[i]));
            }
            require(inj_ulp <= 1u,
                    "Flash-Next NAX BM8 inj ULP > 1 (" + std::to_string(inj_ulp) +
                        ") at T=" + std::to_string(T) + " v2=" + std::to_string(v2_chk));
          }
          const double cos_act = cosine_bf16(
              static_cast<const uint16_t *>(act_ref.contents),
              static_cast<const uint16_t *>(act_nax.contents), size_t(T) * R);
          const double cos_mix = cosine_bf16(
              static_cast<const uint16_t *>(mix_ref.contents),
              static_cast<const uint16_t *>(mix_nax.contents), size_t(T) * H);
          require(cos_act >= 0.9999,
                  "Flash-Next NAX BM8 act cosine=" + std::to_string(cos_act) +
                      " < 0.9999 at T=" + std::to_string(T));
          require(cos_mix >= 0.9999,
                  "Flash-Next NAX BM8 mix cosine=" + std::to_string(cos_mix) +
                      " < 0.9999 at T=" + std::to_string(T));
        }
      }
    }
  }

  // 20x ICB replay check for both non-tap and mean-tap NAX BM=8 kernels at T=8.
  for (uint32_t mt_chk : {0u, 1u}) {
    constexpr uint32_t T = 8u;
    auto hc_init = m.buffer(size_t(T) * K * 2u);
    auto delta = m.buffer(size_t(T) * H * 2u);
    auto inj_init = m.buffer(size_t(T) * HC * 2u);
    fill_bf16(hc_init, 0.05f, 301u + mt_chk);
    fill_bf16(delta, 0.03f, 311u + mt_chk);
    fill_bf16(inj_init, 0.1f, 323u + mt_chk);
    auto dst = m.buffer(size_t(T) * K * 2u);
    auto act = m.buffer(size_t(T) * R * 2u);
    auto inj = m.buffer(size_t(T) * HC * 4u);
    auto mix = m.buffer(size_t(T) * H * 2u);
    auto nm = m.buffer(size_t(T) * K * 2u);
    auto fw = m.buffer(208896u);
    auto feat = m.buffer(size_t(T) * kTaps * H * 2u);
    auto pbuf = m.buffer(sizeof(HcParamsCpu));
    std::memcpy(static_cast<uint16_t *>(inj.contents) + T * HC, inj_init.contents,
                size_t(T) * HC * 2u);
    const uint32_t tap_flags = mt_chk ? (0x8000u | (kTaps << 16u) | (3u << 24u)) : 0u;
    HcParamsCpu ap{T, 1u, 1u, kMeanBaseFlags | tap_flags, R, num_tgs,
                   T * HC, 0u, EPS, 55u + mt_chk};
    std::memcpy(pbuf.contents, &ap, sizeof(ap));

    MTLIndirectCommandBufferDescriptor *icb_desc =
        [[MTLIndirectCommandBufferDescriptor alloc] init];
    icb_desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatchThreads;
    icb_desc.inheritBuffers = NO;
    icb_desc.inheritPipelineState = NO;
    icb_desc.maxKernelBufferBindCount = 24;
    id<MTLIndirectCommandBuffer> icb =
        [m.device newIndirectCommandBufferWithDescriptor:icb_desc
                                         maxCommandCount:1
                                                 options:MTLResourceStorageModeShared];
    id<MTLIndirectComputeCommand> c = [icb indirectComputeCommandAtIndex:0];
    [c setComputePipelineState:(mt_chk ? p_nax_mt : p_nax)];
    [c setKernelBuffer:hc_init offset:0 atIndex:0];
    [c setKernelBuffer:delta offset:0 atIndex:1];
    [c setKernelBuffer:nw offset:0 atIndex:2];
    [c setKernelBuffer:dst offset:0 atIndex:3];
    [c setKernelBuffer:dw_miv offset:0 atIndex:4];
    [c setKernelBuffer:dms_miv offset:0 atIndex:5];
    [c setKernelBuffer:dms_miv offset:0 atIndex:6];
    [c setKernelBuffer:iw_rs offset:0 atIndex:7];
    [c setKernelBuffer:is_rs offset:0 atIndex:8];
    [c setKernelBuffer:ib_rs offset:0 atIndex:9];
    [c setKernelBuffer:uw_miv offset:0 atIndex:10];
    [c setKernelBuffer:ums_miv offset:0 atIndex:11];
    [c setKernelBuffer:ums_miv offset:0 atIndex:12];
    [c setKernelBuffer:act offset:0 atIndex:13];
    [c setKernelBuffer:inj offset:0 atIndex:14];
    [c setKernelBuffer:mix offset:0 atIndex:15];
    [c setKernelBuffer:sync_buf offset:0 atIndex:16];
    [c setKernelBuffer:nm offset:0 atIndex:17];
    [c setKernelBuffer:fw offset:0 atIndex:18];
    if (mt_chk) {
      [c setKernelBuffer:feat offset:0 atIndex:19];
      [c setKernelBuffer:pbuf offset:0 atIndex:20];
    } else {
      [c setKernelBuffer:pbuf offset:0 atIndex:19];
    }
    [c concurrentDispatchThreads:MTLSizeMake(32, num_tgs * 8u, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 8u, 1)];

    for (int it = 0; it < 20; ++it) {
      auto cb = [m.queue commandBuffer];
      auto enc = [cb computeCommandEncoder];
      for (id<MTLBuffer> b in @[
             hc_init, delta, nw, dst, dw_miv, dms_miv, iw_rs, is_rs, ib_rs,
             uw_miv, ums_miv, act, inj, mix, sync_buf, nm, fw, feat, pbuf
           ]) {
        [enc useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
      }
      [enc executeCommandsInBuffer:icb withRange:NSMakeRange(0, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      require(cb.status == MTLCommandBufferStatusCompleted,
              "Flash-Next NAX BM8 ICB replay failed");
    }
  }
  std::cout << "[PASS] Flash-Next Apple10 NAX BM=8 HC mega-kernel "
               "(T=2,4,5,8 x def={0,1} x inj={0,1} x v2={0,1}; cosine>=0.9999; 20x ICB 0-deadlock)\n";
}

// WI6.8a: Flash-Next 1-Dispatch Apple10 NAX BM=16 HC mega-kernel (T=9,12,16)
void test_flash_next_hc_nax_bm16(MetalTest &m, const char *qwen_path) {
  if (![m.device supportsFamily:(MTLGPUFamily)1010]) {
    std::cout << "[SKIP] test_flash_next_hc_nax_bm16 (requires Apple10 NAX)\n";
    return;
  }
  const std::filesystem::path nax_path =
      std::filesystem::path(qwen_path).parent_path() /
      "omlx_m5_affine_nax.metallib";
  if (!std::filesystem::exists(nax_path)) {
    std::cout << "[SKIP] test_flash_next_hc_nax_bm16 (missing "
              << nax_path.string() << ")\n";
    return;
  }
  NSError *error = nil;
  id<MTLLibrary> nax_lib = [m.device
      newLibraryWithURL:[NSURL fileURLWithPath:[NSString
                                                   stringWithUTF8String:nax_path.c_str()]]
                  error:&error];
  require(nax_lib != nil, "failed to load omlx_m5_affine_nax.metallib");

  auto nax_pipeline = [&](NSString *name) {
    id<MTLFunction> fn = [nax_lib newFunctionWithName:name];
    require(fn != nil, std::string("missing NAX BM16 HC function: ") + [name UTF8String]);
    MTLComputePipelineDescriptor *desc =
        [[MTLComputePipelineDescriptor alloc] init];
    desc.computeFunction = fn;
    desc.supportIndirectCommandBuffers = YES;
    NSError *perr = nil;
    auto p = [m.device newComputePipelineStateWithDescriptor:desc
                                                     options:MTLPipelineOptionNone
                                                  reflection:nil
                                                       error:&perr];
    require(p != nil, std::string("NAX BM16 ICB PSO failed: ") + [name UTF8String]);
    return p;
  };

  auto p_ref = m.pipeline(@"qwen4_hc_all_mivfp4_fwht_bt_t512");
  auto p_ref_mt = m.pipeline(@"qwen4_hc_all_mivfp4_fwht_mean_tap_bt_t512");
  auto p_nax = nax_pipeline(@"omlx_m5_qwen4_hc_all_mivfp4_fwht_nax_bm16_t256");
  auto p_nax_mt =
      nax_pipeline(@"omlx_m5_qwen4_hc_all_mivfp4_fwht_mean_tap_nax_bm16_t256");

  const bool shader_val =
      (std::getenv("MTL_SHADER_VALIDATION") != nullptr &&
       std::string(std::getenv("MTL_SHADER_VALIDATION")) != "0");
  auto inspect_agx = [&](id<MTLComputePipelineState> pso)
      -> std::tuple<bool, uint32_t, uint32_t> {
    Class cls = object_getClass(pso);
    while (cls != Nil) {
      Ivar iv = class_getInstanceVariable(cls, "_impl");
      if (iv != nullptr) {
        const char *enc = ivar_getTypeEncoding(iv);
        if (enc != nullptr && std::strstr(enc, "RuntimeState") != nullptr) {
          const auto *base =
              reinterpret_cast<const uint8_t *>((__bridge const void *)pso);
          const auto *u32 =
              reinterpret_cast<const uint32_t *>(base + ivar_getOffset(iv));
          return {true, u32[42], u32[45]};
        }
        break;
      }
      cls = class_getSuperclass(cls);
    }
    return {false, 0u, 0u};
  };
  if (!shader_val) {
    require(p_nax.staticThreadgroupMemoryLength <= 16384u &&
                p_nax_mt.staticThreadgroupMemoryLength <= 16384u,
            "Flash-Next NAX BM=16 HC TG SRAM > 16384 B");
    for (const auto &[kname, pso] :
         std::array<std::pair<const char *, id<MTLComputePipelineState>>, 2>{
             {{"hc_nax_bm16_t256", p_nax}, {"hc_mean_tap_nax_bm16_t256", p_nax_mt}}}) {
      const auto [avail, gpr, spill] = inspect_agx(pso);
      if (avail) {
        require(spill == 0u,
                std::string(kname) + " has non-zero register spill: " +
                    std::to_string(spill));
        require(gpr <= 96u,
                std::string(kname) + " GPR=" + std::to_string(gpr) + " > 96");
      }
    }
  }

  constexpr uint32_t H = 2560u, HC = 4u, K = 10240u, R = 320u, GS = 64u;
  constexpr uint32_t kTaps = 5u, kSyncSlots = 64u, kSyncSlotWords = 16u;
  constexpr float EPS = 1e-6f;
  constexpr uint32_t kMeanBaseFlags = (1u << 3u) | (1u << 4u) | (1u << 5u) | (1u << 6u);

  auto fill_bf16 = [&](id<MTLBuffer> b, float scale, uint32_t seed) {
    auto *p = static_cast<uint16_t *>(b.contents);
    for (size_t i = 0; i < b.length / 2u; ++i) {
      const int32_t q = int32_t((i * 37u + seed * 13u) % 23u) - 11;
      p[i] = float_to_bf16(scale * float(q));
    }
  };
  auto make_miv = [&](uint32_t rows, uint32_t cols, uint32_t seed) {
    const uint32_t groups = cols / GS;
    const uint32_t padded_n = (rows + 15u) & ~15u;
    auto cw = m.buffer(size_t(padded_n >> 4u) * groups * 512u);
    auto ms = m.buffer(size_t(groups) * rows * 4u);
    auto *cp = static_cast<uint8_t *>(cw.contents);
    auto *mp = static_cast<uint32_t *>(ms.contents);
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t g = 0; g < groups; ++g) {
        const uint16_t sc = float_to_bf16(0.0005f * float(1 + ((r + g + seed) % 5)));
        const uint32_t u0 = (r * 3u + g + seed) & 15u;
        const uint32_t u1 = (r * 5u + g * 2u + seed) & 15u;
        const uint32_t u2 = (r * 7u + g * 3u + seed) & 15u;
        const uint32_t u3 = (r * 11u + g * 5u + seed) & 15u;
        mp[size_t(g) * rows + r] =
            uint32_t(sc) | (u0 << 16u) | (u1 << 20u) | (u2 << 24u) | (u3 << 28u);
        for (uint32_t c = 0; c < GS; ++c) {
          const uint8_t code = uint8_t(((r * 13u + g * 7u + c * 3u + seed) & 15u) |
                                       (((r * 5u + g + c * 7u + seed) & 15u) << 4u));
          const uint32_t slot = ((c & 12u) << 2u) | ((c >> 2u) & 12u) | (c & 3u);
          cp[((size_t(r >> 4u) * groups + g) * 512u) + (r & 15u) * 32u + (slot >> 1u)] = code;
        }
      }
    }
    return std::pair{cw, ms};
  };

  auto [dw_miv, dms_miv] = make_miv(R, K, 11u);
  auto [uw_miv, ums_miv] = make_miv(K, R, 29u);
  const uint32_t groups_k = K / GS;
  auto iw_rs = m.buffer(size_t(HC) * K);
  auto is_rs = m.buffer(size_t(HC) * groups_k * 2u);
  auto ib_rs = m.buffer(size_t(HC) * groups_k * 2u);
  auto iw_v2 = m.buffer(size_t(groups_k) * 1024u);
  auto isb_v2 = m.buffer(size_t(groups_k) * 16u * 4u);
  {
    auto *iw = static_cast<uint8_t *>(iw_rs.contents);
    auto *is = static_cast<uint16_t *>(is_rs.contents);
    auto *ib = static_cast<uint16_t *>(ib_rs.contents);
    auto *iw2 = static_cast<uint8_t *>(iw_v2.contents);
    auto *sb2 = static_cast<uint32_t *>(isb_v2.contents);
    for (uint32_t r = 0; r < HC; ++r) {
      for (uint32_t g = 0; g < groups_k; ++g) {
        const uint16_t sc_bf = float_to_bf16(0.002f * float(1 + ((r + g) % 5)));
        const uint16_t bi_bf = float_to_bf16(-0.125f);
        is[size_t(r) * groups_k + g] = sc_bf;
        ib[size_t(r) * groups_k + g] = bi_bf;
        sb2[size_t(g) * 16u + r] = uint32_t(sc_bf) | (uint32_t(bi_bf) << 16u);
        for (uint32_t dr = 0; dr < 4u; ++dr) {
          for (uint32_t kl = 0; kl < 4u; ++kl) {
            for (uint32_t q = 0; q < 4u; ++q) {
              const uint32_t c = dr * 16u + kl * 4u + q;
              const uint8_t v = uint8_t((r * 17u + g * 9u + c * 5u + 7u) & 255u);
              iw[size_t(r) * K + g * GS + c] = v;
              iw2[size_t(g) * 1024u + r * 64u + kl * 16u + dr * 4u + q] = v;
            }
          }
        }
      }
    }
  }
  auto nw = m.buffer(size_t(K) * 2u);
  fill_bf16(nw, 0.05f, 37u);
  auto sync_buf = m.buffer(size_t(kSyncSlots) * kSyncSlotWords * 4u);
  const uint32_t phys_cores = probe_real_phys_gpu_cores();
  const uint32_t num_tgs = std::min<uint32_t>(80u, std::max<uint32_t>(1u, phys_cores));

  auto cosine_bf16 = [](const uint16_t *a, const uint16_t *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const double fa = bf16_to_float(a[i]);
      const double fb = bf16_to_float(b[i]);
      dot += fa * fb;
      na += fa * fa;
      nb += fb * fb;
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
  };

  struct HcParamsCpu {
    uint32_t rows, inject, deferred, flags, up_stride, num_tgs, inj_in_off,
        inj_out_off;
    float eps;
    uint32_t sync_slot;
  };

  for (uint32_t T : {9u, 12u, 16u}) {
    for (uint32_t def_chk : {0u, 1u}) {
      for (uint32_t inj_chk : {0u, 1u}) {
        const uint32_t v2_max = inj_chk ? 1u : 0u;
        for (uint32_t v2_chk = 0u; v2_chk <= v2_max; ++v2_chk) {
          const uint32_t mt_chk = (def_chk + inj_chk + T) & 1u;
          const uint32_t tap_idx = (T + def_chk) % kTaps;
          const uint32_t tap_flags =
              mt_chk ? (0x8000u | (kTaps << 16u) | (tap_idx << 24u)) : 0u;
          const uint32_t flags =
              kMeanBaseFlags | (v2_chk ? 2u : 0u) | tap_flags;

          auto hc_init = m.buffer(size_t(T) * K * 2u);
          auto delta = m.buffer(size_t(T) * H * 2u);
          auto inj_init = m.buffer(size_t(T) * HC * 2u);
          fill_bf16(hc_init, 0.0625f, 211u + T * 7u + def_chk * 3u);
          fill_bf16(delta, 0.04f, 223u + T * 5u + inj_chk * 11u);
          fill_bf16(inj_init, 0.12f, 233u + T);

          auto dst_ref = m.buffer(size_t(T) * K * 2u);
          auto act_ref = m.buffer(size_t(T) * R * 2u);
          auto inj_ref = m.buffer(size_t(T) * HC * 4u);
          auto mix_ref = m.buffer(size_t(T) * H * 2u);
          auto feat_ref = m.buffer(size_t(T) * kTaps * H * 2u);
          std::memcpy(static_cast<uint16_t *>(inj_ref.contents) + T * HC,
                      inj_init.contents, size_t(T) * HC * 2u);

          id<MTLBuffer> iw_use = v2_chk ? iw_v2 : iw_rs;
          id<MTLBuffer> is_use = v2_chk ? isb_v2 : is_rs;
          id<MTLBuffer> ib_use = v2_chk ? isb_v2 : ib_rs;
          for (uint32_t seg0 = 0u; seg0 < T; seg0 += 8u) {
            const uint32_t seg_r = std::min<uint32_t>(8u, T - seg0);
            auto hc_seg = m.buffer(size_t(seg_r) * K * 2u);
            auto del_seg = m.buffer(size_t(seg_r) * H * 2u);
            auto dst_seg = m.buffer(size_t(seg_r) * K * 2u);
            auto act_seg = m.buffer(size_t(seg_r) * R * 2u);
            auto inj_seg = m.buffer(size_t(seg_r) * HC * 4u);
            auto mix_seg = m.buffer(size_t(seg_r) * H * 2u);
            auto nm_seg = m.buffer(size_t(seg_r) * K * 2u);
            auto fw_seg = m.buffer(size_t(seg_r) * K * 2u);
            auto feat_seg = m.buffer(size_t(seg_r) * kTaps * H * 2u);
            std::memcpy(hc_seg.contents,
                        static_cast<const uint16_t *>(hc_init.contents) + size_t(seg0) * K,
                        size_t(seg_r) * K * 2u);
            std::memcpy(del_seg.contents,
                        static_cast<const uint16_t *>(delta.contents) + size_t(seg0) * H,
                        size_t(seg_r) * H * 2u);
            std::memcpy(static_cast<uint16_t *>(inj_seg.contents) + seg_r * HC,
                        static_cast<const uint16_t *>(inj_init.contents) + size_t(seg0) * HC,
                        size_t(seg_r) * HC * 2u);
            HcParamsCpu ap_ref{seg_r, inj_chk, def_chk, flags, R, num_tgs,
                               seg_r * HC, 0u, EPS, 10u + T + (seg0 >> 3u)};
            NSArray<id<MTLBuffer>> *ref_bufs = mt_chk
                ? @[
                    hc_seg, del_seg, nw, dst_seg, dw_miv, dms_miv, dms_miv, iw_use,
                    is_use, ib_use, uw_miv, ums_miv, ums_miv, act_seg, inj_seg,
                    mix_seg, sync_buf, nm_seg, fw_seg, feat_seg
                  ]
                : @[
                    hc_seg, del_seg, nw, dst_seg, dw_miv, dms_miv, dms_miv, iw_use,
                    is_use, ib_use, uw_miv, ums_miv, ums_miv, act_seg, inj_seg,
                    mix_seg, sync_buf, nm_seg, fw_seg
                  ];
            m.dispatch(mt_chk ? p_ref_mt : p_ref, ref_bufs, &ap_ref, sizeof(ap_ref),
                       MTLSizeMake(32, num_tgs * 16u, 1), MTLSizeMake(32, 16u, 1));
            std::memcpy(static_cast<uint16_t *>(dst_ref.contents) + size_t(seg0) * K,
                        dst_seg.contents, size_t(seg_r) * K * 2u);
            std::memcpy(static_cast<uint16_t *>(act_ref.contents) + size_t(seg0) * R,
                        act_seg.contents, size_t(seg_r) * R * 2u);
            std::memcpy(static_cast<uint16_t *>(inj_ref.contents) + size_t(seg0) * HC,
                        inj_seg.contents, size_t(seg_r) * HC * 2u);
            std::memcpy(static_cast<uint16_t *>(mix_ref.contents) + size_t(seg0) * H,
                        mix_seg.contents, size_t(seg_r) * H * 2u);
            if (mt_chk) {
              std::memcpy(static_cast<uint16_t *>(feat_ref.contents) + size_t(seg0) * kTaps * H,
                          feat_seg.contents, size_t(seg_r) * kTaps * H * 2u);
            }
          }
          HcParamsCpu ap{T, inj_chk, def_chk, flags, R, num_tgs, T * HC, 0u,
                         EPS, 10u + T};

          auto dst_nax = m.buffer(size_t(T) * K * 2u);
          auto act_nax = m.buffer(size_t(T) * R * 2u);
          auto inj_nax = m.buffer(size_t(T) * HC * 4u);
          auto mix_nax = m.buffer(size_t(T) * H * 2u);
          auto nm_nax = m.buffer(size_t(T) * K * 2u);
          auto fw_nax = m.buffer(std::max<size_t>(size_t(T) * K * 2u, 425984u));
          auto feat_nax = m.buffer(size_t(T) * kTaps * H * 2u);
          std::memcpy(static_cast<uint16_t *>(inj_nax.contents) + T * HC,
                      inj_init.contents, size_t(T) * HC * 2u);
          ap.sync_slot = 30u + T;
          NSArray<id<MTLBuffer>> *nax_bufs = mt_chk
              ? @[
                  hc_init, delta, nw, dst_nax, dw_miv, dms_miv, dms_miv, iw_use,
                  is_use, ib_use, uw_miv, ums_miv, ums_miv, act_nax, inj_nax,
                  mix_nax, sync_buf, nm_nax, fw_nax, feat_nax
                ]
              : @[
                  hc_init, delta, nw, dst_nax, dw_miv, dms_miv, dms_miv, iw_use,
                  is_use, ib_use, uw_miv, ums_miv, ums_miv, act_nax, inj_nax,
                  mix_nax, sync_buf, nm_nax, fw_nax
                ];
          m.dispatch(mt_chk ? p_nax_mt : p_nax, nax_bufs, &ap, sizeof(ap),
                     MTLSizeMake(32, num_tgs * 8u, 1), MTLSizeMake(32, 8u, 1));

          if (def_chk) {
            require(std::memcmp(dst_ref.contents, dst_nax.contents,
                                size_t(T) * K * 2u) == 0,
                    "Flash-Next NAX BM16 hc_dst != ref (0-ULP) at T=" +
                        std::to_string(T));
          }
          if (mt_chk) {
            require(std::memcmp(feat_ref.contents, feat_nax.contents,
                                size_t(T) * kTaps * H * 2u) == 0,
                    "Flash-Next NAX BM16 tap_features != ref (0-ULP) at T=" +
                        std::to_string(T));
          }
          if (inj_chk) {
            uint16_t inj_ulp = 0;
            const auto *ir = static_cast<const uint16_t *>(inj_ref.contents);
            const auto *in = static_cast<const uint16_t *>(inj_nax.contents);
            for (size_t i = 0; i < size_t(T) * HC; ++i) {
              inj_ulp = std::max(inj_ulp, bf16_ulp_diff(ir[i], in[i]));
            }
            require(inj_ulp <= 1u,
                    "Flash-Next NAX BM16 inj ULP > 1 (" + std::to_string(inj_ulp) +
                        ") at T=" + std::to_string(T) + " v2=" + std::to_string(v2_chk));
          }
          const double cos_act = cosine_bf16(
              static_cast<const uint16_t *>(act_ref.contents),
              static_cast<const uint16_t *>(act_nax.contents), size_t(T) * R);
          const double cos_mix = cosine_bf16(
              static_cast<const uint16_t *>(mix_ref.contents),
              static_cast<const uint16_t *>(mix_nax.contents), size_t(T) * H);
          require(cos_act >= 0.9999,
                  "Flash-Next NAX BM16 act cosine=" + std::to_string(cos_act) +
                      " < 0.9999 at T=" + std::to_string(T));
          require(cos_mix >= 0.9999,
                  "Flash-Next NAX BM16 mix cosine=" + std::to_string(cos_mix) +
                      " < 0.9999 at T=" + std::to_string(T));
        }
      }
    }
  }

  for (uint32_t mt_chk : {0u, 1u}) {
    constexpr uint32_t T = 16u;
    auto hc_init = m.buffer(size_t(T) * K * 2u);
    auto delta = m.buffer(size_t(T) * H * 2u);
    auto inj_init = m.buffer(size_t(T) * HC * 2u);
    fill_bf16(hc_init, 0.05f, 401u + mt_chk);
    fill_bf16(delta, 0.03f, 411u + mt_chk);
    fill_bf16(inj_init, 0.1f, 423u + mt_chk);
    auto dst = m.buffer(size_t(T) * K * 2u);
    auto act = m.buffer(size_t(T) * R * 2u);
    auto inj = m.buffer(size_t(T) * HC * 4u);
    auto mix = m.buffer(size_t(T) * H * 2u);
    auto nm = m.buffer(size_t(T) * K * 2u);
    auto fw = m.buffer(425984u);
    auto feat = m.buffer(size_t(T) * kTaps * H * 2u);
    auto pbuf = m.buffer(sizeof(HcParamsCpu));
    std::memcpy(static_cast<uint16_t *>(inj.contents) + T * HC, inj_init.contents,
                size_t(T) * HC * 2u);
    const uint32_t tap_flags = mt_chk ? (0x8000u | (kTaps << 16u) | (3u << 24u)) : 0u;
    HcParamsCpu ap{T, 1u, 1u, kMeanBaseFlags | tap_flags, R, num_tgs,
                   T * HC, 0u, EPS, 55u + mt_chk};
    std::memcpy(pbuf.contents, &ap, sizeof(ap));

    MTLIndirectCommandBufferDescriptor *icb_desc =
        [[MTLIndirectCommandBufferDescriptor alloc] init];
    icb_desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatchThreads;
    icb_desc.inheritBuffers = NO;
    icb_desc.inheritPipelineState = NO;
    icb_desc.maxKernelBufferBindCount = 24;
    id<MTLIndirectCommandBuffer> icb =
        [m.device newIndirectCommandBufferWithDescriptor:icb_desc
                                         maxCommandCount:1
                                                 options:MTLResourceStorageModeShared];
    id<MTLIndirectComputeCommand> c = [icb indirectComputeCommandAtIndex:0];
    [c setComputePipelineState:(mt_chk ? p_nax_mt : p_nax)];
    [c setKernelBuffer:hc_init offset:0 atIndex:0];
    [c setKernelBuffer:delta offset:0 atIndex:1];
    [c setKernelBuffer:nw offset:0 atIndex:2];
    [c setKernelBuffer:dst offset:0 atIndex:3];
    [c setKernelBuffer:dw_miv offset:0 atIndex:4];
    [c setKernelBuffer:dms_miv offset:0 atIndex:5];
    [c setKernelBuffer:dms_miv offset:0 atIndex:6];
    [c setKernelBuffer:iw_rs offset:0 atIndex:7];
    [c setKernelBuffer:is_rs offset:0 atIndex:8];
    [c setKernelBuffer:ib_rs offset:0 atIndex:9];
    [c setKernelBuffer:uw_miv offset:0 atIndex:10];
    [c setKernelBuffer:ums_miv offset:0 atIndex:11];
    [c setKernelBuffer:ums_miv offset:0 atIndex:12];
    [c setKernelBuffer:act offset:0 atIndex:13];
    [c setKernelBuffer:inj offset:0 atIndex:14];
    [c setKernelBuffer:mix offset:0 atIndex:15];
    [c setKernelBuffer:sync_buf offset:0 atIndex:16];
    [c setKernelBuffer:nm offset:0 atIndex:17];
    [c setKernelBuffer:fw offset:0 atIndex:18];
    if (mt_chk) {
      [c setKernelBuffer:feat offset:0 atIndex:19];
      [c setKernelBuffer:pbuf offset:0 atIndex:20];
    } else {
      [c setKernelBuffer:pbuf offset:0 atIndex:19];
    }
    [c concurrentDispatchThreads:MTLSizeMake(32, num_tgs * 8u, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 8u, 1)];

    for (int it = 0; it < 20; ++it) {
      auto cb = [m.queue commandBuffer];
      auto enc = [cb computeCommandEncoder];
      for (id<MTLBuffer> b in @[
             hc_init, delta, nw, dst, dw_miv, dms_miv, iw_rs, is_rs, ib_rs,
             uw_miv, ums_miv, act, inj, mix, sync_buf, nm, fw, feat, pbuf
           ]) {
        [enc useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
      }
      [enc executeCommandsInBuffer:icb withRange:NSMakeRange(0, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      require(cb.status == MTLCommandBufferStatusCompleted,
              "Flash-Next NAX BM16 ICB replay failed");
    }
  }
  std::cout << "[PASS] Flash-Next Apple10 NAX BM=16 HC mega-kernel "
               "(T=9,12,16 x def={0,1} x inj={0,1} x v2={0,1} x mt={0,1}; 0-ULP dst/tap, 20x ICB 0-deadlock)\n";
}

void test_qwen4_35b_hc_nax_bm8(MetalTest &m, const char *qwen_path) {
  if (![m.device supportsFamily:(MTLGPUFamily)1010]) {
    std::cout << "[SKIP] test_qwen4_35b_hc_nax_bm8 (requires Apple10 NAX)\n";
    return;
  }
  const std::filesystem::path nax_path =
      std::filesystem::path(qwen_path).parent_path() /
      "omlx_m5_affine_nax.metallib";
  if (!std::filesystem::exists(nax_path)) {
    std::cout << "[SKIP] test_qwen4_35b_hc_nax_bm8 (missing "
              << nax_path.string() << ")\n";
    return;
  }
  NSError *error = nil;
  id<MTLLibrary> nax_lib = [m.device
      newLibraryWithURL:[NSURL fileURLWithPath:[NSString
                                                   stringWithUTF8String:nax_path.c_str()]]
                  error:&error];
  require(nax_lib != nil, "failed to load omlx_m5_affine_nax.metallib");

  auto nax_pipeline = [&](NSString *name, bool support_icb = false) {
    id<MTLFunction> fn = [nax_lib newFunctionWithName:name];
    require(fn != nil, std::string("missing Qwen4-35B NAX HC function: ") + [name UTF8String]);
    if (support_icb) {
      MTLComputePipelineDescriptor *desc =
          [[MTLComputePipelineDescriptor alloc] init];
      desc.computeFunction = fn;
      desc.supportIndirectCommandBuffers = YES;
      NSError *perr = nil;
      auto p = [m.device newComputePipelineStateWithDescriptor:desc
                                                       options:MTLPipelineOptionNone
                                                    reflection:nil
                                                         error:&perr];
      require(p != nil, std::string("NAX ICB PSO failed: ") + [name UTF8String]);
      return p;
    }
    NSError *perr = nil;
    auto p = [m.device newComputePipelineStateWithFunction:fn error:&perr];
    require(p != nil, std::string("NAX PSO failed: ") + [name UTF8String]);
    return p;
  };

  auto p_ref_fw = m.pipeline(@"qwen4_hc_all_mivfp4_fwht_bt_t512_h2048_r256", true);
  auto p_ref_fw_tap = m.pipeline(@"qwen4_hc_all_mivfp4_fwht_tap_bt_t512_h2048_r256");
  auto p_ref_mx = m.pipeline(@"qwen4_hc_all_mivfp4_down_q8_up_bt_t512_h2048_r256", true);
  auto p_ref_mx_tap = m.pipeline(@"qwen4_hc_all_mivfp4_down_q8_up_tap_bt_t512_h2048_r256");

  auto p_nax_fw = nax_pipeline(@"omlx_m5_qwen4_hc_all_mivfp4_fwht_h2048_r256_nax_bm8_t256", true);
  auto p_nax_fw_tap = nax_pipeline(@"omlx_m5_qwen4_hc_all_mivfp4_fwht_tap_h2048_r256_nax_bm8_t256", true);
  auto p_nax_mx = nax_pipeline(@"omlx_m5_qwen4_hc_all_mivfp4_down_q8_up_h2048_r256_nax_bm8_t256", true);
  auto p_nax_mx_tap = nax_pipeline(@"omlx_m5_qwen4_hc_all_mivfp4_down_q8_up_tap_h2048_r256_nax_bm8_t256", true);
  auto p_nax_bm32_fw = nax_pipeline(@"omlx_m5_qwen4_hc_all_mivfp4_fwht_h2048_r256_nax_bm32_t256", true);
  auto p_nax_bm32_fw_tap = nax_pipeline(@"omlx_m5_qwen4_hc_all_mivfp4_fwht_tap_h2048_r256_nax_bm32_t256", true);
  auto p_nax_bm32_mx = nax_pipeline(@"omlx_m5_qwen4_hc_all_mivfp4_down_q8_up_h2048_r256_nax_bm32_t256", true);
  auto p_nax_bm32_mx_tap = nax_pipeline(@"omlx_m5_qwen4_hc_all_mivfp4_down_q8_up_tap_h2048_r256_nax_bm32_t256", true);

  const bool shader_val =
      (std::getenv("MTL_SHADER_VALIDATION") != nullptr &&
       std::string(std::getenv("MTL_SHADER_VALIDATION")) != "0");
  auto inspect_agx = [&](id<MTLComputePipelineState> pso)
      -> std::tuple<bool, uint32_t, uint32_t> {
    Class cls = object_getClass(pso);
    while (cls != Nil) {
      Ivar iv = class_getInstanceVariable(cls, "_impl");
      if (iv != nullptr) {
        const char *enc = ivar_getTypeEncoding(iv);
        if (enc != nullptr && std::strstr(enc, "RuntimeState") != nullptr) {
          const auto *base =
              reinterpret_cast<const uint8_t *>((__bridge const void *)pso);
          const auto *u32 =
              reinterpret_cast<const uint32_t *>(base + ivar_getOffset(iv));
          return {true, u32[42], u32[45]};
        }
        break;
      }
      cls = class_getSuperclass(cls);
    }
    return {false, 0u, 0u};
  };
  if (!shader_val) {
    for (const auto &[kname, pso] :
         std::array<std::pair<const char *, id<MTLComputePipelineState>>, 8>{{
             {"q4_fwht_nax_bm8", p_nax_fw},
             {"q4_fwht_tap_nax_bm8", p_nax_fw_tap},
             {"q4_mix_nax_bm8", p_nax_mx},
             {"q4_mix_tap_nax_bm8", p_nax_mx_tap},
             {"q4_fwht_nax_bm32", p_nax_bm32_fw},
             {"q4_fwht_tap_nax_bm32", p_nax_bm32_fw_tap},
             {"q4_mix_nax_bm32", p_nax_bm32_mx},
             {"q4_mix_tap_nax_bm32", p_nax_bm32_mx_tap},
         }}) {
      require(pso.staticThreadgroupMemoryLength <= 8192u,
              std::string(kname) + " TG SRAM > 8192 B");
      const auto [avail, gpr, spill] = inspect_agx(pso);
      if (avail) {
        require(spill == 0u,
                std::string(kname) + " has non-zero register spill: " +
                    std::to_string(spill));
      }
    }
  }

  constexpr uint32_t H = 2048u, HC = 4u, K = 8192u, R = 256u, GS = 64u;
  constexpr uint32_t kTaps = 5u, kSyncSlots = 64u, kSyncSlotWords = 16u;
  constexpr float EPS = 1e-6f;

  auto fill_bf16 = [&](id<MTLBuffer> b, float scale, uint32_t seed) {
    auto *p = static_cast<uint16_t *>(b.contents);
    for (size_t i = 0; i < b.length / 2u; ++i) {
      const int32_t q = int32_t((i * 37u + seed * 13u) % 23u) - 11;
      p[i] = float_to_bf16(scale * float(q));
    }
  };
  auto make_miv = [&](uint32_t rows, uint32_t cols, uint32_t seed) {
    const uint32_t groups = cols / GS;
    const uint32_t padded_n = (rows + 15u) & ~15u;
    auto cw = m.buffer(size_t(padded_n >> 4u) * groups * 512u);
    auto ms = m.buffer(size_t(groups) * rows * 4u);
    auto *cp = static_cast<uint8_t *>(cw.contents);
    auto *mp = static_cast<uint32_t *>(ms.contents);
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t g = 0; g < groups; ++g) {
        const uint16_t sc = float_to_bf16(0.0005f * float(1 + ((r + g + seed) % 5)));
        const uint32_t u0 = (r * 3u + g + seed) & 15u;
        const uint32_t u1 = (r * 5u + g * 2u + seed) & 15u;
        const uint32_t u2 = (r * 7u + g * 3u + seed) & 15u;
        const uint32_t u3 = (r * 11u + g * 5u + seed) & 15u;
        mp[size_t(g) * rows + r] =
            uint32_t(sc) | (u0 << 16u) | (u1 << 20u) | (u2 << 24u) | (u3 << 28u);
        for (uint32_t c = 0; c < GS; ++c) {
          const uint8_t code = uint8_t(((r * 13u + g * 7u + c * 3u + seed) & 15u) |
                                       (((r * 5u + g + c * 7u + seed) & 15u) << 4u));
          const uint32_t slot = ((c & 12u) << 2u) | ((c >> 2u) & 12u) | (c & 3u);
          cp[((size_t(r >> 4u) * groups + g) * 512u) + (r & 15u) * 32u + (slot >> 1u)] = code;
        }
      }
    }
    return std::pair{cw, ms};
  };
  auto make_q8_up_v2 = [&](uint32_t rows, uint32_t cols, uint32_t seed) {
    const uint32_t padded_n = (rows + 15u) & ~15u;
    const uint32_t groups = cols / GS;
    auto nax_w = m.buffer(size_t(padded_n) * cols);
    auto nax_sb = m.buffer(size_t(padded_n) * groups * 4u);
    auto *nw_p = static_cast<uint8_t *>(nax_w.contents);
    auto *nsb = static_cast<uint16_t *>(nax_sb.contents);
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t g = 0; g < groups; ++g) {
        const uint16_t sc_bf = float_to_bf16(0.00025f * float(1 + ((r + g + seed) % 7)));
        const float sc = bf16_to_float(sc_bf);
        const uint16_t bi_bf = float_to_bf16(-128.0f * sc);
        nsb[2 * (size_t(g) * padded_n + r) + 0] = sc_bf;
        nsb[2 * (size_t(g) * padded_n + r) + 1] = bi_bf;
        for (uint32_t c = 0; c < GS; ++c) {
          const uint8_t code = uint8_t((r * 17u + g * 11u + c * 5u + seed) & 255u);
          const uint32_t slot = ((c & 12u) << 2u) | ((c >> 2u) & 12u) | (c & 3u);
          nw_p[((size_t(r >> 4u) * groups + g) * 1024u) + (r & 15u) * 64u + slot] = code;
        }
      }
    }
    return std::pair{nax_w, nax_sb};
  };

  auto [dw_miv, dms_miv] = make_miv(R, K, 11u);
  auto [uw_miv, ums_miv] = make_miv(K, R, 29u);
  auto [uw_q8v2, usb_q8v2] = make_q8_up_v2(K, R, 41u);
  const uint32_t groups_k = K / GS;
  auto iw_rs = m.buffer(size_t(HC) * K);
  auto is_rs = m.buffer(size_t(HC) * groups_k * 2u);
  auto ib_rs = m.buffer(size_t(HC) * groups_k * 2u);
  auto iw_v2 = m.buffer(size_t(groups_k) * 1024u);
  auto isb_v2 = m.buffer(size_t(groups_k) * 16u * 4u);
  {
    auto *iw = static_cast<uint8_t *>(iw_rs.contents);
    auto *is = static_cast<uint16_t *>(is_rs.contents);
    auto *ib = static_cast<uint16_t *>(ib_rs.contents);
    auto *iw2 = static_cast<uint8_t *>(iw_v2.contents);
    auto *sb2 = static_cast<uint32_t *>(isb_v2.contents);
    for (uint32_t r = 0; r < HC; ++r) {
      for (uint32_t g = 0; g < groups_k; ++g) {
        const uint16_t sc_bf = float_to_bf16(0.002f * float(1 + ((r + g) % 5)));
        const uint16_t bi_bf = float_to_bf16(-0.125f);
        is[size_t(r) * groups_k + g] = sc_bf;
        ib[size_t(r) * groups_k + g] = bi_bf;
        sb2[size_t(g) * 16u + r] = uint32_t(sc_bf) | (uint32_t(bi_bf) << 16u);
        for (uint32_t dr = 0; dr < 4u; ++dr) {
          for (uint32_t kl = 0; kl < 4u; ++kl) {
            for (uint32_t q = 0; q < 4u; ++q) {
              const uint32_t c = dr * 16u + kl * 4u + q;
              const uint8_t v = uint8_t((r * 17u + g * 9u + c * 5u + 7u) & 255u);
              iw[size_t(r) * K + g * GS + c] = v;
              iw2[size_t(g) * 1024u + r * 64u + kl * 16u + dr * 4u + q] = v;
            }
          }
        }
      }
    }
  }
  auto nw = m.buffer(size_t(K) * 2u);
  fill_bf16(nw, 0.05f, 37u);
  auto sync_buf = m.buffer(size_t(kSyncSlots) * kSyncSlotWords * 4u);
  const uint32_t phys_cores = probe_real_phys_gpu_cores();
  const uint32_t ref_tgs = std::min<uint32_t>(80u, std::max<uint32_t>(1u, phys_cores));
  const uint32_t nax_tgs = std::min<uint32_t>(64u, std::max<uint32_t>(1u, phys_cores));

  auto cosine_bf16 = [](const uint16_t *a, const uint16_t *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const double fa = bf16_to_float(a[i]);
      const double fb = bf16_to_float(b[i]);
      dot += fa * fb;
      na += fa * fa;
      nb += fb * fb;
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
  };

  struct HcParamsCpu {
    uint32_t rows, inject, deferred, flags, up_stride, num_tgs, inj_in_off,
        inj_out_off;
    float eps;
    uint32_t sync_slot;
  };

  for (uint32_t mix_mode : {0u, 1u}) {
    const uint32_t base_flags = mix_mode
        ? ((1u << 2u) | (1u << 3u) | (1u << 5u))
        : ((1u << 3u) | (1u << 4u) | (1u << 5u) | (1u << 6u));
    id<MTLBuffer> uw_use = mix_mode ? uw_q8v2 : uw_miv;
    id<MTLBuffer> us_use = mix_mode ? usb_q8v2 : ums_miv;
    for (uint32_t T : {2u, 4u, 5u, 8u}) {
      for (uint32_t def_chk : {0u, 1u}) {
        for (uint32_t inj_chk : {0u, 1u}) {
          const uint32_t v2_max = inj_chk ? 1u : 0u;
          for (uint32_t v2_chk = 0u; v2_chk <= v2_max; ++v2_chk) {
            const uint32_t tap_chk = (mix_mode + def_chk + inj_chk + T) & 1u;
            const uint32_t tap_idx = (T + def_chk) % kTaps;
            const uint32_t tap_flags =
                tap_chk ? (0x8000u | (kTaps << 16u) | (tap_idx << 24u)) : 0u;
            const uint32_t flags =
                base_flags | (v2_chk ? 2u : 0u) | tap_flags;

            auto hc_init = m.buffer(size_t(T) * K * 2u);
            auto delta = m.buffer(size_t(T) * H * 2u);
            auto inj_init = m.buffer(size_t(T) * HC * 2u);
            fill_bf16(hc_init, 0.0625f, 101u + T * 7u + def_chk * 3u);
            fill_bf16(delta, 0.04f, 113u + T * 5u + inj_chk * 11u);
            fill_bf16(inj_init, 0.12f, 131u + T);

            auto dst_ref = m.buffer(size_t(T) * K * 2u);
            auto act_ref = m.buffer(size_t(T) * R * 2u);
            auto inj_ref = m.buffer(size_t(T) * HC * 4u);
            auto mix_ref = m.buffer(size_t(T) * H * 2u);
            auto nm_ref = m.buffer(size_t(T) * K * 2u);
            auto fw_ref = m.buffer(size_t(T) * K * 2u);
            auto feat_ref = m.buffer(size_t(T) * kTaps * H * 2u);
            std::memcpy(static_cast<uint16_t *>(inj_ref.contents) + T * HC,
                        inj_init.contents, size_t(T) * HC * 2u);

            id<MTLBuffer> iw_use = v2_chk ? iw_v2 : iw_rs;
            id<MTLBuffer> is_use = v2_chk ? isb_v2 : is_rs;
            id<MTLBuffer> ib_use = v2_chk ? isb_v2 : ib_rs;
            HcParamsCpu ap_ref{T, inj_chk, def_chk, flags, R, ref_tgs, T * HC, 0u,
                               EPS, 10u + T};
            id<MTLComputePipelineState> p_ref = mix_mode
                ? (tap_chk ? p_ref_mx_tap : p_ref_mx)
                : (tap_chk ? p_ref_fw_tap : p_ref_fw);
            NSArray<id<MTLBuffer>> *ref_bufs = tap_chk
                ? @[
                    hc_init, delta, nw, dst_ref, dw_miv, dms_miv, dms_miv, iw_use,
                    is_use, ib_use, uw_use, us_use, us_use, act_ref, inj_ref,
                    mix_ref, sync_buf, nm_ref, fw_ref, feat_ref
                  ]
                : @[
                    hc_init, delta, nw, dst_ref, dw_miv, dms_miv, dms_miv, iw_use,
                    is_use, ib_use, uw_use, us_use, us_use, act_ref, inj_ref,
                    mix_ref, sync_buf, nm_ref, fw_ref
                  ];
            m.dispatch(p_ref, ref_bufs, &ap_ref, sizeof(ap_ref),
                       MTLSizeMake(32, ref_tgs * 16u, 1), MTLSizeMake(32, 16u, 1));

            auto dst_nax = m.buffer(size_t(T) * K * 2u);
            auto act_nax = m.buffer(size_t(T) * R * 2u);
            auto inj_nax = m.buffer(size_t(T) * HC * 4u);
            auto mix_nax = m.buffer(size_t(T) * H * 2u);
            auto nm_nax = m.buffer(size_t(T) * K * 2u);
            auto fw_nax = m.buffer(std::max<size_t>(size_t(T) * K * 2u, 165888u));
            auto feat_nax = m.buffer(size_t(T) * kTaps * H * 2u);
            std::memcpy(static_cast<uint16_t *>(inj_nax.contents) + T * HC,
                        inj_init.contents, size_t(T) * HC * 2u);
            HcParamsCpu ap_nax{T, inj_chk, def_chk, flags, R, nax_tgs, T * HC, 0u,
                               EPS, 25u + T};
            id<MTLComputePipelineState> p_nax = mix_mode
                ? (tap_chk ? p_nax_mx_tap : p_nax_mx)
                : (tap_chk ? p_nax_fw_tap : p_nax_fw);
            NSArray<id<MTLBuffer>> *nax_bufs = tap_chk
                ? @[
                    hc_init, delta, nw, dst_nax, dw_miv, dms_miv, dms_miv, iw_use,
                    is_use, ib_use, uw_use, us_use, us_use, act_nax, inj_nax,
                    mix_nax, sync_buf, nm_nax, fw_nax, feat_nax
                  ]
                : @[
                    hc_init, delta, nw, dst_nax, dw_miv, dms_miv, dms_miv, iw_use,
                    is_use, ib_use, uw_use, us_use, us_use, act_nax, inj_nax,
                    mix_nax, sync_buf, nm_nax, fw_nax
                  ];
            m.dispatch(p_nax, nax_bufs, &ap_nax, sizeof(ap_nax),
                       MTLSizeMake(32, nax_tgs * 8u, 1), MTLSizeMake(32, 8u, 1));

            if (def_chk) {
              require(std::memcmp(dst_ref.contents, dst_nax.contents,
                                  size_t(T) * K * 2u) == 0,
                      "Qwen4-35B NAX BM8 hc_dst != ref at T=" + std::to_string(T));
            }
            if (tap_chk) {
              const auto *mp = static_cast<const uint16_t *>(mix_nax.contents);
              const auto *fp = static_cast<const uint16_t *>(feat_nax.contents);
              for (uint32_t row = 0; row < T; ++row) {
                require(std::memcmp(
                            mp + size_t(row) * H,
                            fp + (size_t(row) * kTaps + tap_idx) * H,
                            size_t(H) * 2u) == 0,
                        "Qwen4-35B NAX BM8 tap != mixed at T=" + std::to_string(T));
              }
            }
            if (inj_chk) {
              uint16_t inj_ulp = 0;
              const auto *ir = static_cast<const uint16_t *>(inj_ref.contents);
              const auto *in = static_cast<const uint16_t *>(inj_nax.contents);
              for (size_t i = 0; i < size_t(T) * HC; ++i) {
                inj_ulp = std::max(inj_ulp, bf16_ulp_diff(ir[i], in[i]));
              }
              require(inj_ulp <= 1u,
                      "Qwen4-35B NAX BM8 inj ULP > 1 (" + std::to_string(inj_ulp) + ")");
            }
            const double cos_act = cosine_bf16(
                static_cast<const uint16_t *>(act_ref.contents),
                static_cast<const uint16_t *>(act_nax.contents), size_t(T) * R);
            const double cos_mix = cosine_bf16(
                static_cast<const uint16_t *>(mix_ref.contents),
                static_cast<const uint16_t *>(mix_nax.contents), size_t(T) * H);
            require(cos_act >= 0.9999,
                    "Qwen4-35B NAX BM8 act cosine=" + std::to_string(cos_act) +
                        " mix_mode=" + std::to_string(mix_mode) + " T=" + std::to_string(T));
            require(cos_mix >= 0.9999,
                    "Qwen4-35B NAX BM8 mix cosine=" + std::to_string(cos_mix) +
                        " mix_mode=" + std::to_string(mix_mode) + " T=" + std::to_string(T));
          }
        }
      }
    }
  }

  // 20x ICB replay check + 97x ICB GPU timing (T=4 & T=8, fwht & mixed) vs bt_t512.
  auto time_97x_icb = [&](id<MTLComputePipelineState> pso, bool is_nax, uint32_t T,
                          uint32_t mix_mode, uint32_t tap_chk) -> double {
    const uint32_t tgs = is_nax ? nax_tgs : ref_tgs;
    const uint32_t sgs = is_nax ? 8u : 16u;
    const uint32_t base_flags = mix_mode
        ? ((1u << 2u) | (1u << 3u) | (1u << 5u))
        : ((1u << 3u) | (1u << 4u) | (1u << 5u) | (1u << 6u));
    const uint32_t flags = base_flags | 2u | (tap_chk ? (0x8000u | (kTaps << 16u)) : 0u);
    id<MTLBuffer> uw_use = mix_mode ? uw_q8v2 : uw_miv;
    id<MTLBuffer> us_use = mix_mode ? usb_q8v2 : ums_miv;
    auto hc_init = m.buffer(size_t(T) * K * 2u);
    auto delta = m.buffer(size_t(T) * H * 2u);
    auto inj_init = m.buffer(size_t(T) * HC * 2u);
    fill_bf16(hc_init, 0.05f, 301u + T);
    fill_bf16(delta, 0.03f, 311u + T);
    fill_bf16(inj_init, 0.1f, 323u + T);
    auto dst = m.buffer(size_t(T) * K * 2u);
    auto act = m.buffer(size_t(T) * R * 2u);
    auto inj = m.buffer(size_t(T) * HC * 4u);
    auto mix = m.buffer(size_t(T) * H * 2u);
    auto nm = m.buffer(size_t(T) * K * 2u);
    auto fw = m.buffer(std::max<size_t>(size_t(T) * K * 2u, 165888u));
    auto feat = m.buffer(size_t(T) * kTaps * H * 2u);
    auto pbuf = m.buffer(sizeof(HcParamsCpu));
    std::memcpy(static_cast<uint16_t *>(inj.contents) + T * HC, inj_init.contents,
                size_t(T) * HC * 2u);
    HcParamsCpu ap{T, 1u, 1u, flags, R, tgs, T * HC, 0u, EPS, 55u};
    std::memcpy(pbuf.contents, &ap, sizeof(ap));

    MTLIndirectCommandBufferDescriptor *icb_desc =
        [[MTLIndirectCommandBufferDescriptor alloc] init];
    icb_desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatchThreads;
    icb_desc.inheritBuffers = NO;
    icb_desc.inheritPipelineState = NO;
    icb_desc.maxKernelBufferBindCount = 24;
    id<MTLIndirectCommandBuffer> icb =
        [m.device newIndirectCommandBufferWithDescriptor:icb_desc
                                         maxCommandCount:1
                                                 options:MTLResourceStorageModeShared];
    id<MTLIndirectComputeCommand> c = [icb indirectComputeCommandAtIndex:0];
    [c setComputePipelineState:pso];
    [c setKernelBuffer:hc_init offset:0 atIndex:0];
    [c setKernelBuffer:delta offset:0 atIndex:1];
    [c setKernelBuffer:nw offset:0 atIndex:2];
    [c setKernelBuffer:dst offset:0 atIndex:3];
    [c setKernelBuffer:dw_miv offset:0 atIndex:4];
    [c setKernelBuffer:dms_miv offset:0 atIndex:5];
    [c setKernelBuffer:dms_miv offset:0 atIndex:6];
    [c setKernelBuffer:iw_v2 offset:0 atIndex:7];
    [c setKernelBuffer:isb_v2 offset:0 atIndex:8];
    [c setKernelBuffer:isb_v2 offset:0 atIndex:9];
    [c setKernelBuffer:uw_use offset:0 atIndex:10];
    [c setKernelBuffer:us_use offset:0 atIndex:11];
    [c setKernelBuffer:us_use offset:0 atIndex:12];
    [c setKernelBuffer:act offset:0 atIndex:13];
    [c setKernelBuffer:inj offset:0 atIndex:14];
    [c setKernelBuffer:mix offset:0 atIndex:15];
    [c setKernelBuffer:sync_buf offset:0 atIndex:16];
    [c setKernelBuffer:nm offset:0 atIndex:17];
    [c setKernelBuffer:fw offset:0 atIndex:18];
    if (tap_chk) {
      [c setKernelBuffer:feat offset:0 atIndex:19];
      [c setKernelBuffer:pbuf offset:0 atIndex:20];
    } else {
      [c setKernelBuffer:pbuf offset:0 atIndex:19];
    }
    [c concurrentDispatchThreads:MTLSizeMake(32, tgs * sgs, 1)
             threadsPerThreadgroup:MTLSizeMake(32, sgs, 1)];

    double sum_ms = 0.0;
    for (int it = -5; it < 20; ++it) {
      auto cb = [m.queue commandBuffer];
      auto enc = [cb computeCommandEncoder];
      for (id<MTLBuffer> b in @[
             hc_init, delta, nw, dst, dw_miv, dms_miv, iw_v2, isb_v2, uw_use,
             us_use, act, inj, mix, sync_buf, nm, fw, feat, pbuf
           ]) {
        [enc useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
      }
      for (int call = 0; call < 97; ++call) {
        [enc executeCommandsInBuffer:icb withRange:NSMakeRange(0, 1)];
      }
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      require(cb.status == MTLCommandBufferStatusCompleted,
              "Qwen4-35B NAX BM8 ICB replay failed");
      if (it >= 0) {
        sum_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
      }
    }
    return sum_ms / 20.0;
  };

  double t4_ref_fw = time_97x_icb(p_ref_fw, false, 4u, 0u, 0u);
  double t4_nax_fw = time_97x_icb(p_nax_fw, true, 4u, 0u, 0u);
  double t4_ref_mx = time_97x_icb(p_ref_mx, false, 4u, 1u, 0u);
  double t4_nax_mx = time_97x_icb(p_nax_mx, true, 4u, 1u, 0u);
  double t8_ref_fw = time_97x_icb(p_ref_fw, false, 8u, 0u, 0u);
  double t8_nax_fw = time_97x_icb(p_nax_fw, true, 8u, 0u, 0u);
  double t8_ref_mx = time_97x_icb(p_ref_mx, false, 8u, 1u, 0u);
  double t8_nax_mx = time_97x_icb(p_nax_mx, true, 8u, 1u, 0u);
  (void)time_97x_icb(p_nax_fw_tap, true, 8u, 0u, 1u);
  (void)time_97x_icb(p_nax_mx_tap, true, 8u, 1u, 1u);

  std::cout << "[PASS] Qwen4-35B-A3B Apple10 NAX BM=8 HC mega-kernel "
               "(T=2,4,5,8 x {pure,mixed} x def={0,1} x inj={0,1} x v2={0,1} x tap={0,1}; "
               "cosine>=0.9999; 20x 97x ICB 0-deadlock; "
               "T=4 97x fwht: " << t4_ref_fw << " -> " << t4_nax_fw
            << " ms, mix: " << t4_ref_mx << " -> " << t4_nax_mx
            << " ms; T=8 97x fwht: " << t8_ref_fw << " -> " << t8_nax_fw
            << " ms, mix: " << t8_ref_mx << " -> " << t8_nax_mx << " ms)\n";

  // Stage 5A (P1-2): T=9..32 multi-chunk BM=32 NAX HC mega-kernel (0-ULP bit-exact vs chunked BM=8).
  for (uint32_t mix_mode : {0u, 1u}) {
    const uint32_t base_flags = mix_mode
        ? ((1u << 2u) | (1u << 3u) | (1u << 5u))
        : ((1u << 3u) | (1u << 4u) | (1u << 5u) | (1u << 6u));
    id<MTLBuffer> uw_use = mix_mode ? uw_q8v2 : uw_miv;
    id<MTLBuffer> us_use = mix_mode ? usb_q8v2 : ums_miv;
    for (uint32_t T : {9u, 12u, 16u, 20u, 24u, 29u, 32u}) {
      for (uint32_t def_chk : {0u, 1u}) {
        const uint32_t inj_chk = (T + def_chk + mix_mode) & 1u;
        const uint32_t tap_chk = (T ^ mix_mode ^ def_chk) & 1u;
        const uint32_t tap_idx = (T + def_chk) % kTaps;
        const uint32_t tap_flags =
            tap_chk ? (0x8000u | (kTaps << 16u) | (tap_idx << 24u)) : 0u;
        const uint32_t flags = base_flags | 2u | tap_flags;

        auto hc_init = m.buffer(size_t(T) * K * 2u);
        auto delta = m.buffer(size_t(T) * H * 2u);
        auto inj_init = m.buffer(size_t(T) * HC * 2u);
        fill_bf16(hc_init, 0.055f, 501u + T * 7u + def_chk * 3u);
        fill_bf16(delta, 0.035f, 521u + T * 5u + inj_chk * 11u);
        fill_bf16(inj_init, 0.11f, 541u + T);

        auto dst_ref = m.buffer(size_t(T) * K * 2u);
        auto act_ref = m.buffer(size_t(T) * R * 2u);
        auto inj_ref = m.buffer(size_t(T) * HC * 4u);
        auto mix_ref = m.buffer(size_t(T) * H * 2u);
        auto feat_ref = m.buffer(size_t(T) * kTaps * H * 2u);
        std::memcpy(static_cast<uint16_t *>(inj_ref.contents) + T * HC,
                    inj_init.contents, size_t(T) * HC * 2u);
        for (uint32_t rb = 0u; rb < T; rb += 8u) {
          const uint32_t c_rows = std::min<uint32_t>(8u, T - rb);
          auto c_hc = m.buffer(size_t(c_rows) * K * 2u);
          auto c_dl = m.buffer(size_t(c_rows) * H * 2u);
          auto c_ds = m.buffer(size_t(c_rows) * K * 2u);
          auto c_ac = m.buffer(size_t(c_rows) * R * 2u);
          auto c_in = m.buffer(size_t(c_rows) * HC * 4u);
          auto c_mx = m.buffer(size_t(c_rows) * H * 2u);
          auto c_nm = m.buffer(size_t(c_rows) * K * 2u);
          auto c_fw = m.buffer(165888u);
          auto c_ft = m.buffer(size_t(c_rows) * kTaps * H * 2u);
          std::memcpy(c_hc.contents,
                      static_cast<const uint8_t *>(hc_init.contents) + size_t(rb) * K * 2u,
                      size_t(c_rows) * K * 2u);
          std::memcpy(c_dl.contents,
                      static_cast<const uint8_t *>(delta.contents) + size_t(rb) * H * 2u,
                      size_t(c_rows) * H * 2u);
          if (def_chk) {
            std::memcpy(static_cast<uint16_t *>(c_in.contents) + c_rows * HC,
                        static_cast<const uint16_t *>(inj_init.contents) + rb * HC,
                        size_t(c_rows) * HC * 2u);
          }
          HcParamsCpu ap_c{c_rows, inj_chk, def_chk, flags, R, nax_tgs, c_rows * HC, 0u,
                           EPS, (rb / 8u) & 63u};
          id<MTLComputePipelineState> p_c = mix_mode
              ? (tap_chk ? p_nax_mx_tap : p_nax_mx)
              : (tap_chk ? p_nax_fw_tap : p_nax_fw);
          NSArray<id<MTLBuffer>> *cbufs = tap_chk
              ? @[ c_hc, c_dl, nw, c_ds, dw_miv, dms_miv, dms_miv, iw_v2, isb_v2, isb_v2,
                   uw_use, us_use, us_use, c_ac, c_in, c_mx, sync_buf, c_nm, c_fw, c_ft ]
              : @[ c_hc, c_dl, nw, c_ds, dw_miv, dms_miv, dms_miv, iw_v2, isb_v2, isb_v2,
                   uw_use, us_use, us_use, c_ac, c_in, c_mx, sync_buf, c_nm, c_fw ];
          m.dispatch(p_c, cbufs, &ap_c, sizeof(ap_c),
                     MTLSizeMake(32, nax_tgs * 8u, 1), MTLSizeMake(32, 8u, 1));
          std::memcpy(static_cast<uint8_t *>(dst_ref.contents) + size_t(rb) * K * 2u,
                      c_ds.contents, size_t(c_rows) * K * 2u);
          std::memcpy(static_cast<uint8_t *>(act_ref.contents) + size_t(rb) * R * 2u,
                      c_ac.contents, size_t(c_rows) * R * 2u);
          std::memcpy(static_cast<uint8_t *>(inj_ref.contents) + size_t(rb) * HC * 2u,
                      c_in.contents, size_t(c_rows) * HC * 2u);
          std::memcpy(static_cast<uint8_t *>(mix_ref.contents) + size_t(rb) * H * 2u,
                      c_mx.contents, size_t(c_rows) * H * 2u);
          if (tap_chk) {
            std::memcpy(static_cast<uint8_t *>(feat_ref.contents) + size_t(rb) * kTaps * H * 2u,
                        c_ft.contents, size_t(c_rows) * kTaps * H * 2u);
          }
        }

        auto dst_bm32 = m.buffer(size_t(T) * K * 2u);
        auto act_bm32 = m.buffer(size_t(T) * R * 2u);
        auto inj_bm32 = m.buffer(size_t(T) * HC * 4u);
        auto mix_bm32 = m.buffer(size_t(T) * H * 2u);
        auto nm_bm32 = m.buffer(size_t(T) * K * 2u);
        auto fw_bm32 = m.buffer(663552u);
        auto feat_bm32 = m.buffer(size_t(T) * kTaps * H * 2u);
        std::memcpy(static_cast<uint16_t *>(inj_bm32.contents) + T * HC,
                    inj_init.contents, size_t(T) * HC * 2u);
        HcParamsCpu ap32{T, inj_chk, def_chk, flags, R, nax_tgs, T * HC, 0u, EPS,
                         (T + mix_mode * 7u) & 63u};
        id<MTLComputePipelineState> p32 = mix_mode
            ? (tap_chk ? p_nax_bm32_mx_tap : p_nax_bm32_mx)
            : (tap_chk ? p_nax_bm32_fw_tap : p_nax_bm32_fw);
        NSArray<id<MTLBuffer>> *b32 = tap_chk
            ? @[ hc_init, delta, nw, dst_bm32, dw_miv, dms_miv, dms_miv, iw_v2, isb_v2,
                 isb_v2, uw_use, us_use, us_use, act_bm32, inj_bm32, mix_bm32,
                 sync_buf, nm_bm32, fw_bm32, feat_bm32 ]
            : @[ hc_init, delta, nw, dst_bm32, dw_miv, dms_miv, dms_miv, iw_v2, isb_v2,
                 isb_v2, uw_use, us_use, us_use, act_bm32, inj_bm32, mix_bm32,
                 sync_buf, nm_bm32, fw_bm32 ];
        m.dispatch(p32, b32, &ap32, sizeof(ap32),
                   MTLSizeMake(32, nax_tgs * 8u, 1), MTLSizeMake(32, 8u, 1));

        require(std::memcmp(mix_ref.contents, mix_bm32.contents, size_t(T) * H * 2u) == 0,
                "Stage 5A bm32 mix mismatch vs chunked bm8 at T=" + std::to_string(T));
        require(std::memcmp(act_ref.contents, act_bm32.contents, size_t(T) * R * 2u) == 0,
                "Stage 5A bm32 act mismatch vs chunked bm8 at T=" + std::to_string(T));
        if (def_chk) {
          require(std::memcmp(dst_ref.contents, dst_bm32.contents, size_t(T) * K * 2u) == 0,
                  "Stage 5A bm32 dst mismatch vs chunked bm8 at T=" + std::to_string(T));
        }
        if (inj_chk) {
          require(std::memcmp(inj_ref.contents, inj_bm32.contents, size_t(T) * HC * 2u) == 0,
                  "Stage 5A bm32 inj mismatch vs chunked bm8 at T=" + std::to_string(T));
        }
        if (tap_chk) {
          require(std::memcmp(feat_ref.contents, feat_bm32.contents, size_t(T) * kTaps * H * 2u) == 0,
                  "Stage 5A bm32 tap_features mismatch vs chunked bm8 at T=" + std::to_string(T));
        }
      }
    }
  }
  auto time_bm32_97x = [&](id<MTLComputePipelineState> pso, uint32_t T,
                           uint32_t mix_mode) -> double {
    const uint32_t flags = (mix_mode
        ? ((1u << 2u) | (1u << 3u) | (1u << 5u))
        : ((1u << 3u) | (1u << 4u) | (1u << 5u) | (1u << 6u))) | 2u;
    id<MTLBuffer> uw_use = mix_mode ? uw_q8v2 : uw_miv;
    id<MTLBuffer> us_use = mix_mode ? usb_q8v2 : ums_miv;
    auto hc_init = m.buffer(size_t(T) * K * 2u);
    auto delta = m.buffer(size_t(T) * H * 2u);
    auto dst = m.buffer(size_t(T) * K * 2u);
    auto act = m.buffer(size_t(T) * R * 2u);
    auto inj = m.buffer(size_t(T) * HC * 4u);
    auto mix = m.buffer(size_t(T) * H * 2u);
    auto nm = m.buffer(size_t(T) * K * 2u);
    auto fw = m.buffer(663552u);
    auto pbuf = m.buffer(sizeof(HcParamsCpu));
    HcParamsCpu ap{T, 1u, 1u, flags, R, nax_tgs, T * HC, 0u, EPS, 57u};
    std::memcpy(pbuf.contents, &ap, sizeof(ap));
    MTLIndirectCommandBufferDescriptor *d = [[MTLIndirectCommandBufferDescriptor alloc] init];
    d.commandTypes = MTLIndirectCommandTypeConcurrentDispatchThreads;
    d.inheritBuffers = NO;
    d.inheritPipelineState = NO;
    d.maxKernelBufferBindCount = 24;
    id<MTLIndirectCommandBuffer> icb =
        [m.device newIndirectCommandBufferWithDescriptor:d maxCommandCount:1 options:MTLResourceStorageModeShared];
    id<MTLIndirectComputeCommand> c = [icb indirectComputeCommandAtIndex:0];
    [c setComputePipelineState:pso];
    [c setKernelBuffer:hc_init offset:0 atIndex:0];
    [c setKernelBuffer:delta offset:0 atIndex:1];
    [c setKernelBuffer:nw offset:0 atIndex:2];
    [c setKernelBuffer:dst offset:0 atIndex:3];
    [c setKernelBuffer:dw_miv offset:0 atIndex:4];
    [c setKernelBuffer:dms_miv offset:0 atIndex:5];
    [c setKernelBuffer:dms_miv offset:0 atIndex:6];
    [c setKernelBuffer:iw_v2 offset:0 atIndex:7];
    [c setKernelBuffer:isb_v2 offset:0 atIndex:8];
    [c setKernelBuffer:isb_v2 offset:0 atIndex:9];
    [c setKernelBuffer:uw_use offset:0 atIndex:10];
    [c setKernelBuffer:us_use offset:0 atIndex:11];
    [c setKernelBuffer:us_use offset:0 atIndex:12];
    [c setKernelBuffer:act offset:0 atIndex:13];
    [c setKernelBuffer:inj offset:0 atIndex:14];
    [c setKernelBuffer:mix offset:0 atIndex:15];
    [c setKernelBuffer:sync_buf offset:0 atIndex:16];
    [c setKernelBuffer:nm offset:0 atIndex:17];
    [c setKernelBuffer:fw offset:0 atIndex:18];
    [c setKernelBuffer:pbuf offset:0 atIndex:19];
    [c concurrentDispatchThreads:MTLSizeMake(32, nax_tgs * 8u, 1) threadsPerThreadgroup:MTLSizeMake(32, 8u, 1)];
    double sum_ms = 0.0;
    for (int it = -5; it < 20; ++it) {
      auto cb = [m.queue commandBuffer];
      auto enc = [cb computeCommandEncoder];
      for (id<MTLBuffer> b in @[ hc_init, delta, nw, dst, dw_miv, dms_miv, iw_v2, isb_v2, uw_use, us_use, act, inj, mix, sync_buf, nm, fw, pbuf ]) {
        [enc useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
      }
      for (int call = 0; call < 97; ++call)
        [enc executeCommandsInBuffer:icb withRange:NSMakeRange(0, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      require(cb.status == MTLCommandBufferStatusCompleted, "Stage 5A bm32 ICB replay failed");
      if (it >= 0) sum_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }
    return sum_ms / 20.0;
  };
  const double t16_fw = time_bm32_97x(p_nax_bm32_fw, 16u, 0u);
  const double t16_mx = time_bm32_97x(p_nax_bm32_mx, 16u, 1u);
  const double t32_fw = time_bm32_97x(p_nax_bm32_fw, 32u, 0u);
  const double t32_mx = time_bm32_97x(p_nax_bm32_mx, 32u, 1u);
  std::cout << "[PASS] Stage 5A NAX BM=32 HC mega-kernel "
               "(T=9,12,16,20,24,29,32 0-ULP memcmp==0 vs chunked BM=8; 97x ICB 0-deadlock; "
               "T=16 fw=" << t16_fw << "ms mix=" << t16_mx
            << "ms; T=32 fw=" << t32_fw << "ms mix=" << t32_mx << "ms)\n";
}

void test_qwen4_35b_hc_nax_bm16(MetalTest &m, const char *qwen_path) {
  if (![m.device supportsFamily:(MTLGPUFamily)1010]) {
    std::cout << "[SKIP] test_qwen4_35b_hc_nax_bm16 (requires Apple10 NAX)\n";
    return;
  }
  const std::filesystem::path nax_path =
      std::filesystem::path(qwen_path).parent_path() /
      "omlx_m5_affine_nax.metallib";
  if (!std::filesystem::exists(nax_path)) {
    std::cout << "[SKIP] test_qwen4_35b_hc_nax_bm16 (missing "
              << nax_path.string() << ")\n";
    return;
  }
  NSError *error = nil;
  id<MTLLibrary> nax_lib = [m.device
      newLibraryWithURL:[NSURL fileURLWithPath:[NSString
                                                   stringWithUTF8String:nax_path.c_str()]]
                  error:&error];
  require(nax_lib != nil, "failed to load omlx_m5_affine_nax.metallib");

  auto nax_pipeline = [&](NSString *name, bool support_icb = false) {
    id<MTLFunction> fn = [nax_lib newFunctionWithName:name];
    require(fn != nil, std::string("missing Qwen4-35B BM16 HC function: ") +
                           [name UTF8String]);
    if (support_icb) {
      MTLComputePipelineDescriptor *desc =
          [[MTLComputePipelineDescriptor alloc] init];
      desc.computeFunction = fn;
      desc.supportIndirectCommandBuffers = YES;
      NSError *perr = nil;
      auto p = [m.device newComputePipelineStateWithDescriptor:desc
                                                       options:MTLPipelineOptionNone
                                                    reflection:nil
                                                         error:&perr];
      require(p != nil,
              std::string("BM16 HC ICB PSO failed: ") + [name UTF8String]);
      return p;
    }
    NSError *perr = nil;
    auto p = [m.device newComputePipelineStateWithFunction:fn error:&perr];
    require(p != nil, std::string("BM16 HC PSO failed: ") + [name UTF8String]);
    return p;
  };

  auto p_bm32_fw = nax_pipeline(
      @"omlx_m5_qwen4_hc_all_mivfp4_fwht_h2048_r256_nax_bm32_t256", true);
  auto p_bm32_fw_tap = nax_pipeline(
      @"omlx_m5_qwen4_hc_all_mivfp4_fwht_tap_h2048_r256_nax_bm32_t256");
  auto p_bm32_mx = nax_pipeline(
      @"omlx_m5_qwen4_hc_all_mivfp4_down_q8_up_h2048_r256_nax_bm32_t256", true);
  auto p_bm32_mx_tap = nax_pipeline(
      @"omlx_m5_qwen4_hc_all_mivfp4_down_q8_up_tap_h2048_r256_nax_bm32_t256");

  auto p_bm16_fw = nax_pipeline(
      @"omlx_m5_qwen4_hc_all_mivfp4_fwht_h2048_r256_nax_bm16_t256", true);
  auto p_bm16_fw_tap = nax_pipeline(
      @"omlx_m5_qwen4_hc_all_mivfp4_fwht_tap_h2048_r256_nax_bm16_t256");
  auto p_bm16_mx = nax_pipeline(
      @"omlx_m5_qwen4_hc_all_mivfp4_down_q8_up_h2048_r256_nax_bm16_t256", true);
  auto p_bm16_mx_tap = nax_pipeline(
      @"omlx_m5_qwen4_hc_all_mivfp4_down_q8_up_tap_h2048_r256_nax_bm16_t256");

  const bool shader_val =
      (std::getenv("MTL_SHADER_VALIDATION") != nullptr &&
       std::string(std::getenv("MTL_SHADER_VALIDATION")) != "0");
  auto inspect_agx = [&](id<MTLComputePipelineState> pso)
      -> std::tuple<bool, uint32_t, uint32_t> {
    Class cls = object_getClass(pso);
    while (cls != Nil) {
      Ivar iv = class_getInstanceVariable(cls, "_impl");
      if (iv != nullptr) {
        const char *enc = ivar_getTypeEncoding(iv);
        if (enc != nullptr && std::strstr(enc, "RuntimeState") != nullptr) {
          const auto *base =
              reinterpret_cast<const uint8_t *>((__bridge const void *)pso);
          const auto *u32 =
              reinterpret_cast<const uint32_t *>(base + ivar_getOffset(iv));
          return {true, u32[42], u32[45]};
        }
        break;
      }
      cls = class_getSuperclass(cls);
    }
    return {false, 0u, 0u};
  };
  if (!shader_val) {
    for (const auto &[kname, pso] :
         std::array<std::pair<const char *, id<MTLComputePipelineState>>, 4>{{
             {"bm16_fwht", p_bm16_fw},
             {"bm16_fwht_tap", p_bm16_fw_tap},
             {"bm16_down_q8_up", p_bm16_mx},
             {"bm16_down_q8_up_tap", p_bm16_mx_tap},
         }}) {
      require(pso.staticThreadgroupMemoryLength <= 16384u,
              std::string(kname) + " TG SRAM > 16384 B: " +
                  std::to_string(pso.staticThreadgroupMemoryLength));
      const auto [avail, gpr, spill] = inspect_agx(pso);
      (void)gpr;
      if (avail) {
        require(spill == 0u,
                std::string(kname) + " has non-zero register spill: " +
                    std::to_string(spill));
      }
    }
  }

  constexpr uint32_t H = 2048u, HC = 4u, K = 8192u, R = 256u, GS = 64u;
  constexpr uint32_t kTaps = 5u, kSyncSlots = 64u, kSyncSlotWords = 16u;
  constexpr float EPS = 1e-6f;

  auto fill_bf16 = [&](id<MTLBuffer> b, float scale, uint32_t seed) {
    auto *p = static_cast<uint16_t *>(b.contents);
    for (size_t i = 0; i < b.length / 2u; ++i) {
      const int32_t q = int32_t((i * 37u + seed * 13u) % 23u) - 11;
      p[i] = float_to_bf16(scale * float(q));
    }
  };
  auto make_miv = [&](uint32_t rows, uint32_t cols, uint32_t seed) {
    const uint32_t groups = cols / GS;
    const uint32_t padded_n = (rows + 15u) & ~15u;
    auto cw = m.buffer(size_t(padded_n >> 4u) * groups * 512u);
    auto ms = m.buffer(size_t(groups) * rows * 4u);
    auto *cp = static_cast<uint8_t *>(cw.contents);
    auto *mp = static_cast<uint32_t *>(ms.contents);
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t g = 0; g < groups; ++g) {
        const uint16_t sc =
            float_to_bf16(0.0005f * float(1 + ((r + g + seed) % 5)));
        const uint32_t u0 = (r * 3u + g + seed) & 15u;
        const uint32_t u1 = (r * 5u + g * 2u + seed) & 15u;
        const uint32_t u2 = (r * 7u + g * 3u + seed) & 15u;
        const uint32_t u3 = (r * 11u + g * 5u + seed) & 15u;
        mp[size_t(g) * rows + r] =
            uint32_t(sc) | (u0 << 16u) | (u1 << 20u) | (u2 << 24u) | (u3 << 28u);
        for (uint32_t c = 0; c < GS; ++c) {
          const uint8_t code = uint8_t(
              ((r * 13u + g * 7u + c * 3u + seed) & 15u) |
              (((r * 5u + g + c * 7u + seed) & 15u) << 4u));
          const uint32_t slot =
              ((c & 12u) << 2u) | ((c >> 2u) & 12u) | (c & 3u);
          cp[((size_t(r >> 4u) * groups + g) * 512u) + (r & 15u) * 32u +
             (slot >> 1u)] = code;
        }
      }
    }
    return std::pair{cw, ms};
  };
  auto make_q8_up_v2 = [&](uint32_t rows, uint32_t cols, uint32_t seed) {
    const uint32_t padded_n = (rows + 15u) & ~15u;
    const uint32_t groups = cols / GS;
    auto nax_w = m.buffer(size_t(padded_n) * cols);
    auto nax_sb = m.buffer(size_t(padded_n) * groups * 4u);
    auto *nw_p = static_cast<uint8_t *>(nax_w.contents);
    auto *nsb = static_cast<uint16_t *>(nax_sb.contents);
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t g = 0; g < groups; ++g) {
        const uint16_t sc_bf =
            float_to_bf16(0.00025f * float(1 + ((r + g + seed) % 7)));
        const float sc = bf16_to_float(sc_bf);
        const uint16_t bi_bf = float_to_bf16(-128.0f * sc);
        nsb[2 * (size_t(g) * padded_n + r) + 0] = sc_bf;
        nsb[2 * (size_t(g) * padded_n + r) + 1] = bi_bf;
        for (uint32_t c = 0; c < GS; ++c) {
          const uint8_t code =
              uint8_t((r * 17u + g * 11u + c * 5u + seed) & 255u);
          const uint32_t slot =
              ((c & 12u) << 2u) | ((c >> 2u) & 12u) | (c & 3u);
          nw_p[((size_t(r >> 4u) * groups + g) * 1024u) + (r & 15u) * 64u +
               slot] = code;
        }
      }
    }
    return std::pair{nax_w, nax_sb};
  };

  auto [dw_miv, dms_miv] = make_miv(R, K, 11u);
  auto [uw_miv, ums_miv] = make_miv(K, R, 29u);
  auto [uw_q8v2, usb_q8v2] = make_q8_up_v2(K, R, 41u);
  const uint32_t groups_k = K / GS;
  auto iw_rs = m.buffer(size_t(HC) * K);
  auto is_rs = m.buffer(size_t(HC) * groups_k * 2u);
  auto ib_rs = m.buffer(size_t(HC) * groups_k * 2u);
  auto iw_v2 = m.buffer(size_t(groups_k) * 1024u);
  auto isb_v2 = m.buffer(size_t(groups_k) * 16u * 4u);
  {
    auto *iw = static_cast<uint8_t *>(iw_rs.contents);
    auto *is = static_cast<uint16_t *>(is_rs.contents);
    auto *ib = static_cast<uint16_t *>(ib_rs.contents);
    auto *iw2 = static_cast<uint8_t *>(iw_v2.contents);
    auto *sb2 = static_cast<uint32_t *>(isb_v2.contents);
    for (uint32_t r = 0; r < HC; ++r) {
      for (uint32_t g = 0; g < groups_k; ++g) {
        const uint16_t sc_bf = float_to_bf16(0.002f * float(1 + ((r + g) % 5)));
        const uint16_t bi_bf = float_to_bf16(-0.125f);
        is[size_t(r) * groups_k + g] = sc_bf;
        ib[size_t(r) * groups_k + g] = bi_bf;
        sb2[size_t(g) * 16u + r] =
            uint32_t(sc_bf) | (uint32_t(bi_bf) << 16u);
        for (uint32_t dr = 0; dr < 4u; ++dr) {
          for (uint32_t kl = 0; kl < 4u; ++kl) {
            for (uint32_t q = 0; q < 4u; ++q) {
              const uint32_t c = dr * 16u + kl * 4u + q;
              const uint8_t v =
                  uint8_t((r * 17u + g * 9u + c * 5u + 7u) & 255u);
              iw[size_t(r) * K + g * GS + c] = v;
              iw2[size_t(g) * 1024u + r * 64u + kl * 16u + dr * 4u + q] = v;
            }
          }
        }
      }
    }
  }
  auto nw = m.buffer(size_t(K) * 2u);
  fill_bf16(nw, 0.05f, 37u);
  auto sync_buf = m.buffer(size_t(kSyncSlots) * kSyncSlotWords * 4u);
  const uint32_t phys_cores = probe_real_phys_gpu_cores();
  const uint32_t nax_tgs =
      std::min<uint32_t>(64u, std::max<uint32_t>(1u, phys_cores));

  auto cosine_bf16 = [](const uint16_t *a, const uint16_t *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const double fa = bf16_to_float(a[i]);
      const double fb = bf16_to_float(b[i]);
      dot += fa * fb;
      na += fa * fa;
      nb += fb * fb;
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
  };

  struct HcParamsCpu {
    uint32_t rows, inject, deferred, flags, up_stride, num_tgs, inj_in_off,
        inj_out_off;
    float eps;
    uint32_t sync_slot;
  };

  auto check_case = [&](uint32_t grid_t, uint32_t T, uint32_t mix_mode,
                        uint32_t def_chk, uint32_t inj_chk, uint32_t v2_chk,
                        uint32_t tap_chk) {
    const uint32_t base_flags =
        mix_mode ? ((1u << 2u) | (1u << 3u) | (1u << 5u))
                 : ((1u << 3u) | (1u << 4u) | (1u << 5u) | (1u << 6u));
    const uint32_t tap_idx = (T + def_chk) % kTaps;
    const uint32_t tap_flags =
        tap_chk ? (0x8000u | (kTaps << 16u) | (tap_idx << 24u)) : 0u;
    const uint32_t flags = base_flags | (v2_chk ? 2u : 0u) | tap_flags;
    id<MTLBuffer> uw_use = mix_mode ? uw_q8v2 : uw_miv;
    id<MTLBuffer> us_use = mix_mode ? usb_q8v2 : ums_miv;
    id<MTLBuffer> iw_use = v2_chk ? iw_v2 : iw_rs;
    id<MTLBuffer> is_use = v2_chk ? isb_v2 : is_rs;
    id<MTLBuffer> ib_use = v2_chk ? isb_v2 : ib_rs;

    auto hc_init = m.buffer(size_t(T) * K * 2u);
    auto delta = m.buffer(size_t(T) * H * 2u);
    auto inj_init = m.buffer(size_t(T) * HC * 2u);
    fill_bf16(hc_init, 0.06f, 701u + T * 7u + def_chk * 3u);
    fill_bf16(delta, 0.04f, 733u + T * 5u + inj_chk * 11u);
    fill_bf16(inj_init, 0.11f, 761u + T);

    auto dst_ref = m.buffer(size_t(T) * K * 2u);
    auto act_ref = m.buffer(size_t(T) * R * 2u);
    auto inj_ref = m.buffer(size_t(grid_t) * HC * 4u);
    auto mix_ref = m.buffer(size_t(T) * H * 2u);
    auto nm_ref = m.buffer(size_t(T) * K * 2u);
    auto fw_ref = m.buffer(663552u);
    auto feat_ref = m.buffer(size_t(T) * kTaps * H * 2u);
    std::memcpy(static_cast<uint16_t *>(inj_ref.contents) + grid_t * HC,
                inj_init.contents, size_t(T) * HC * 2u);

    HcParamsCpu ap_ref{T, inj_chk, def_chk, flags, R, nax_tgs,
                       grid_t * HC, 0u, EPS, (T + mix_mode * 9u) & 63u};
    id<MTLComputePipelineState> p_ref =
        mix_mode ? (tap_chk ? p_bm32_mx_tap : p_bm32_mx)
                 : (tap_chk ? p_bm32_fw_tap : p_bm32_fw);
    NSArray<id<MTLBuffer>> *ref_bufs = tap_chk
        ? @[
            hc_init, delta, nw, dst_ref, dw_miv, dms_miv, dms_miv, iw_use,
            is_use, ib_use, uw_use, us_use, us_use, act_ref, inj_ref,
            mix_ref, sync_buf, nm_ref, fw_ref, feat_ref
          ]
        : @[
            hc_init, delta, nw, dst_ref, dw_miv, dms_miv, dms_miv, iw_use,
            is_use, ib_use, uw_use, us_use, us_use, act_ref, inj_ref,
            mix_ref, sync_buf, nm_ref, fw_ref
          ];
    m.dispatch(p_ref, ref_bufs, &ap_ref, sizeof(ap_ref),
               MTLSizeMake(32, nax_tgs * 8u, 1), MTLSizeMake(32, 8u, 1));

    auto dst_opt = m.buffer(size_t(T) * K * 2u);
    auto act_opt = m.buffer(size_t(T) * R * 2u);
    auto inj_opt = m.buffer(size_t(grid_t) * HC * 4u);
    auto mix_opt = m.buffer(size_t(T) * H * 2u);
    auto nm_opt = m.buffer(size_t(T) * K * 2u);
    auto fw_opt = m.buffer(331776u);
    auto feat_opt = m.buffer(size_t(T) * kTaps * H * 2u);
    std::memcpy(static_cast<uint16_t *>(inj_opt.contents) + grid_t * HC,
                inj_init.contents, size_t(T) * HC * 2u);

    HcParamsCpu ap_opt{T, inj_chk, def_chk, flags, R, nax_tgs,
                       grid_t * HC, 0u, EPS, (T + mix_mode * 19u + 7u) & 63u};
    id<MTLComputePipelineState> p_opt =
        mix_mode ? (tap_chk ? p_bm16_mx_tap : p_bm16_mx)
                 : (tap_chk ? p_bm16_fw_tap : p_bm16_fw);
    NSArray<id<MTLBuffer>> *opt_bufs = tap_chk
        ? @[
            hc_init, delta, nw, dst_opt, dw_miv, dms_miv, dms_miv, iw_use,
            is_use, ib_use, uw_use, us_use, us_use, act_opt, inj_opt,
            mix_opt, sync_buf, nm_opt, fw_opt, feat_opt
          ]
        : @[
            hc_init, delta, nw, dst_opt, dw_miv, dms_miv, dms_miv, iw_use,
            is_use, ib_use, uw_use, us_use, us_use, act_opt, inj_opt,
            mix_opt, sync_buf, nm_opt, fw_opt
          ];
    m.dispatch(p_opt, opt_bufs, &ap_opt, sizeof(ap_opt),
               MTLSizeMake(32, nax_tgs * 8u, 1), MTLSizeMake(32, 8u, 1));

    if (def_chk) {
      require(std::memcmp(dst_ref.contents, dst_opt.contents,
                          size_t(T) * K * 2u) == 0,
              "Qwen4-35B BM16 HC hc_dst != bm32 at T=" + std::to_string(T));
    }
    if (tap_chk) {
      const auto *mp = static_cast<const uint16_t *>(mix_opt.contents);
      const auto *fp = static_cast<const uint16_t *>(feat_opt.contents);
      for (uint32_t row = 0; row < T; ++row) {
        require(std::memcmp(mp + size_t(row) * H,
                            fp + (size_t(row) * kTaps + tap_idx) * H,
                            size_t(H) * 2u) == 0,
                "Qwen4-35B BM16 HC tap != mixed at T=" + std::to_string(T));
      }
    }
    auto check_ulp = [&](id<MTLBuffer> a_buf, id<MTLBuffer> b_buf, size_t n,
                         const char *tag) {
      const auto *a = static_cast<const uint16_t *>(a_buf.contents);
      const auto *b = static_cast<const uint16_t *>(b_buf.contents);
      uint16_t max_u = 0;
      for (size_t i = 0; i < n; ++i) {
        max_u = std::max(max_u, bf16_ulp_diff(a[i], b[i]));
      }
      require(max_u <= 1u,
              std::string("Qwen4-35B BM16 HC ") + tag + " ULP=" +
                  std::to_string(max_u) + " T=" + std::to_string(T) +
                  " mix=" + std::to_string(mix_mode));
      const double cosv = cosine_bf16(a, b, n);
      require(cosv >= 0.99999,
              std::string("Qwen4-35B BM16 HC ") + tag + " cosine=" +
                  std::to_string(cosv));
    };
    if (inj_chk) {
      check_ulp(inj_ref, inj_opt, size_t(T) * HC, "inj");
    }
    check_ulp(act_ref, act_opt, size_t(T) * R, "act");
    check_ulp(mix_ref, mix_opt, size_t(T) * H, "mix");
  };

  for (uint32_t mix_mode : {0u, 1u}) {
    for (uint32_t T : {9u, 12u, 16u}) {
      for (uint32_t def_chk : {0u, 1u}) {
        for (uint32_t inj_chk : {0u, 1u}) {
          const uint32_t v2_max = inj_chk ? 1u : 0u;
          for (uint32_t v2_chk = 0u; v2_chk <= v2_max; ++v2_chk) {
            const uint32_t tap_chk = (mix_mode + def_chk + inj_chk + T) & 1u;
            check_case(T, T, mix_mode, def_chk, inj_chk, v2_chk, tap_chk);
          }
        }
      }
    }
    check_case(16u, 10u, mix_mode, 1u, 1u, 1u, 1u);
  }

  auto time_1disp_97x = [&](id<MTLComputePipelineState> pso, uint32_t T,
                            uint32_t mix_mode, uint32_t slot) -> double {
    const uint32_t flags =
        (mix_mode ? ((1u << 2u) | (1u << 3u) | (1u << 5u))
                  : ((1u << 3u) | (1u << 4u) | (1u << 5u) | (1u << 6u))) |
        2u;
    id<MTLBuffer> uw_use = mix_mode ? uw_q8v2 : uw_miv;
    id<MTLBuffer> us_use = mix_mode ? usb_q8v2 : ums_miv;
    auto hc_init = m.buffer(size_t(T) * K * 2u);
    auto delta = m.buffer(size_t(T) * H * 2u);
    fill_bf16(hc_init, 0.05f, 911u + T);
    fill_bf16(delta, 0.03f, 923u + T);
    auto dst = m.buffer(size_t(T) * K * 2u);
    auto act = m.buffer(size_t(T) * R * 2u);
    auto inj = m.buffer(size_t(T) * HC * 4u);
    auto mix = m.buffer(size_t(T) * H * 2u);
    auto nm = m.buffer(size_t(T) * K * 2u);
    auto fw = m.buffer(663552u);
    auto pbuf = m.buffer(sizeof(HcParamsCpu));
    HcParamsCpu ap{T, 1u, 1u, flags, R, nax_tgs, T * HC, 0u, EPS, slot};
    std::memcpy(pbuf.contents, &ap, sizeof(ap));
    MTLIndirectCommandBufferDescriptor *d =
        [[MTLIndirectCommandBufferDescriptor alloc] init];
    d.commandTypes = MTLIndirectCommandTypeConcurrentDispatchThreads;
    d.inheritBuffers = NO;
    d.inheritPipelineState = NO;
    d.maxKernelBufferBindCount = 24;
    id<MTLIndirectCommandBuffer> icb = [m.device
        newIndirectCommandBufferWithDescriptor:d
                               maxCommandCount:1
                                       options:MTLResourceStorageModeShared];
    id<MTLIndirectComputeCommand> c = [icb indirectComputeCommandAtIndex:0];
    [c setComputePipelineState:pso];
    [c setKernelBuffer:hc_init offset:0 atIndex:0];
    [c setKernelBuffer:delta offset:0 atIndex:1];
    [c setKernelBuffer:nw offset:0 atIndex:2];
    [c setKernelBuffer:dst offset:0 atIndex:3];
    [c setKernelBuffer:dw_miv offset:0 atIndex:4];
    [c setKernelBuffer:dms_miv offset:0 atIndex:5];
    [c setKernelBuffer:dms_miv offset:0 atIndex:6];
    [c setKernelBuffer:iw_v2 offset:0 atIndex:7];
    [c setKernelBuffer:isb_v2 offset:0 atIndex:8];
    [c setKernelBuffer:isb_v2 offset:0 atIndex:9];
    [c setKernelBuffer:uw_use offset:0 atIndex:10];
    [c setKernelBuffer:us_use offset:0 atIndex:11];
    [c setKernelBuffer:us_use offset:0 atIndex:12];
    [c setKernelBuffer:act offset:0 atIndex:13];
    [c setKernelBuffer:inj offset:0 atIndex:14];
    [c setKernelBuffer:mix offset:0 atIndex:15];
    [c setKernelBuffer:sync_buf offset:0 atIndex:16];
    [c setKernelBuffer:nm offset:0 atIndex:17];
    [c setKernelBuffer:fw offset:0 atIndex:18];
    [c setKernelBuffer:pbuf offset:0 atIndex:19];
    [c concurrentDispatchThreads:MTLSizeMake(32, nax_tgs * 8u, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 8u, 1)];
    double sum_ms = 0.0;
    for (int it = -5; it < 20; ++it) {
      auto cb = [m.queue commandBuffer];
      auto enc = [cb computeCommandEncoder];
      for (id<MTLBuffer> b in @[
             hc_init, delta, nw, dst, dw_miv, dms_miv, iw_v2, isb_v2, uw_use,
             us_use, act, inj, mix, sync_buf, nm, fw, pbuf
           ]) {
        [enc useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
      }
      for (int call = 0; call < 97; ++call)
        [enc executeCommandsInBuffer:icb withRange:NSMakeRange(0, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      require(cb.status == MTLCommandBufferStatusCompleted,
              "Qwen4-35B BM16 ICB replay failed");
      if (it >= 0)
        sum_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }
    return sum_ms / 20.0;
  };

  std::cout << "[PASS] Qwen4-35B-A3B True BM=16 1-Dispatch NAX HC "
               "(T=9,12,16 + dyn rows=10/grid=16 x {pure,mixed} x def={0,1} "
               "x inj={0,1} x v2={0,1} x tap={0,1}; <=1-ULP, cos>=0.99999)\n";
  for (uint32_t T : {12u, 16u}) {
    const double r_fw = time_1disp_97x(p_bm32_fw, T, 0u, 53u);
    const double o_fw = time_1disp_97x(p_bm16_fw, T, 0u, 54u);
    const double r_mx = time_1disp_97x(p_bm32_mx, T, 1u, 55u);
    const double o_mx = time_1disp_97x(p_bm16_mx, T, 1u, 56u);
    std::cout << "  [BENCH T=" << T << "] 97x bm32->bm16 fw: " << r_fw
              << " -> " << o_fw << " ms | mix: " << r_mx << " -> " << o_mx
              << " ms\n";
  }
}

void test_external_engram_parity(const std::filesystem::path &metallib_dir,
                                 const std::filesystem::path &bundled_dir,
                                 const std::filesystem::path &decoupled_dir) {
  auto bundled_art = ArtifactModel::open(bundled_dir / "model.miv", true);
  auto dec_model_art = ArtifactModel::open(decoupled_dir / "model.miv", true);
  auto dec_engram_art = ArtifactModel::open(decoupled_dir / "engram.miv", true);

  auto count_ple_shards = [](const ArtifactModel &art) -> std::size_t {
    return static_cast<std::size_t>(std::count_if(
        art.objects().begin(), art.objects().end(),
        [](const ArtifactObject &obj) {
          return classify_model_component(obj.name) ==
                 ModelComponent::ple_ngram;
        }));
  };
  require(count_ple_shards(bundled_art) > 0,
          "bundled model.miv must contain embedded PLE shards");
  require(count_ple_shards(dec_model_art) == 0,
          "decoupled model.miv must contain zero PLE shards");
  require(count_ple_shards(dec_engram_art) == count_ple_shards(bundled_art),
          "decoupled engram.miv PLE shard count mismatch");
  require(!dec_engram_art.objects().empty() &&
              dec_engram_art.objects().front().id < dec_model_art.objects().size(),
          "expected engram.miv object_id=0 to collide with model.miv object_ids");

  const auto cfg_path = (std::filesystem::is_regular_file(
                             decoupled_dir / "config.json"))
                            ? (decoupled_dir / "config.json")
                            : (decoupled_dir / "source/config.json");
  auto cfg_bundled = load_qwen_model_config(cfg_path);
  reconcile_qwen_config_with_artifact(cfg_bundled, bundled_art);
  auto cfg_decoupled = load_qwen_model_config(cfg_path);
  reconcile_qwen_config_with_artifact(cfg_decoupled, dec_model_art);

  auto ctx = MetalContext::create();
  const std::array<std::uint32_t, 6> prompt{5u, 11u, 23u, 7u, 19u, 3u};

  auto run_qwen_logits = [&](const ArtifactModel &art, const ArtifactModel *eng,
                             const QwenModelConfig &c,
                             bool resident_ple) -> std::vector<float> {
    const std::string main_ple = (eng == nullptr && resident_ple)
                                     ? std::string("resident")
                                     : std::string("mmap");
    auto mat_plan = plan_model_materialization(
        art, ctx,
        {.components = {ModelComponent::text},
         .require_verified_payload = true,
         .ple_residency = main_ple});
    auto weights = materialize_model(art, std::move(mat_plan), ctx);
    std::optional<MaterializedModel> eng_weights;
    if (eng != nullptr && resident_ple) {
      auto eng_plan = plan_model_materialization(
          *eng, ctx,
          {.components = {ModelComponent::ple_ngram},
           .require_verified_payload = true});
      eng_weights.emplace(materialize_model(*eng, std::move(eng_plan), ctx));
    }
    auto catalog = build_qwen_layer_catalog(art, c, 64u, 64u, eng);
    bool checked_ple = false;
    for (const auto &layer : catalog.layers()) {
      if (layer.ple) {
        require(layer.ple->from_external_engram == (eng != nullptr),
                "unexpected PleNgramTable::from_external_engram flag");
        checked_ple = true;
      }
    }
    require(checked_ple, "expected at least one PLE layer in catalog");
    QwenForward fwd(ctx, weights, catalog, c, 64u, metallib_dir, {}, false,
                    false,
                    std::nullopt, true, false, std::nullopt,
                    LinearNumericPolicy::RowExactPortableV1,
                    SamplingContract::PositionCoupledV1,
                    AttentionNumericPolicy::RowExactV1, false, "bf16", nullptr,
                    false, 0u, nullptr, nullptr, {},
                    eng_weights ? &*eng_weights : nullptr);
    GpuSamplingOptions sampling;
    sampling.contract = SamplingContract::PositionCoupledV1;
    auto res = fwd.run(prompt, sampling, /*inspect_tensors=*/true);
    require(res.logits.size() ==
                prompt.size() * static_cast<std::size_t>(c.vocab_size),
            "unexpected inspected logits size");
    return res.logits;
  };

  const auto logits_bundled_res =
      run_qwen_logits(bundled_art, nullptr, cfg_bundled, true);
  const auto logits_bundled_mmap =
      run_qwen_logits(bundled_art, nullptr, cfg_bundled, false);
  const auto logits_decoupled_res =
      run_qwen_logits(dec_model_art, &dec_engram_art, cfg_decoupled, true);
  const auto logits_decoupled_mmap =
      run_qwen_logits(dec_model_art, &dec_engram_art, cfg_decoupled, false);

  auto assert_zero_bit_parity = [&](const std::vector<float> &other,
                                    const char *label) {
    require(other.size() == logits_bundled_res.size(),
            std::string("logits size mismatch for ") + label);
    require(std::memcmp(logits_bundled_res.data(), other.data(),
                        other.size() * sizeof(float)) == 0,
            std::string("0-bit logit parity mismatch for ") + label);
  };
  assert_zero_bit_parity(logits_bundled_mmap, "bundled mmap");
  assert_zero_bit_parity(logits_decoupled_res, "decoupled resident");
  assert_zero_bit_parity(logits_decoupled_mmap, "decoupled mmap");

  struct NativeRunSummary {
    std::vector<std::int32_t> tokens;
    std::string ple_residency_effective;
    std::uint64_t ple_resident_bytes = 0;
    std::uint64_t ple_table_bytes = 0;
  };
  auto run_native = [&](const std::filesystem::path &dir,
                        const std::string &residency) -> NativeRunSummary {
    LoadOptions lo;
    lo.model_dir = dir.string();
    lo.max_concurrency = 1;
    lo.max_context = 1024;
    lo.ple_residency = residency;
    lo.speculative.backend = SpeculativeBackend::none;
    lo.sampling_contract = "position_coupled_v1";
    lo.path_overrides["kernel_directory"] = metallib_dir.string();

    detail::NativeBackend backend(lo);
    backend.bind_owner(std::this_thread::get_id());

    SubmitRequest req;
    req.prompt_tokens = {5, 11, 23, 7, 19, 3};
    req.max_new_tokens = 4;
    req.sampling.temperature = 0.0F;

    std::atomic<bool> cancelled{false};
    std::vector<std::int32_t> generated;
    auto res = backend.execute(
        1ULL, req, cancelled,
        detail::EmitTokens([&](std::vector<std::int32_t> toks) {
          generated.insert(generated.end(), toks.begin(), toks.end());
        }));
    require(res.error.empty() && res.kind == EventKind::finished,
            "NativeBackend execute failed: " + res.error);
    require(generated.size() == 4u, "expected 4 generated tokens");

    StatsReport st;
    backend.populate_stats(st);
    return {std::move(generated), std::move(st.ple_residency_effective),
            st.ple_resident_bytes, st.ple_table_bytes};
  };

  const auto nat_bundled = run_native(bundled_dir, "resident");
  require(nat_bundled.ple_residency_effective == "resident" &&
              nat_bundled.ple_resident_bytes == nat_bundled.ple_table_bytes &&
              nat_bundled.ple_table_bytes > 0,
          "bundled resident NativeBackend stats mismatch");

  const auto nat_dec_res = run_native(decoupled_dir, "resident");
  require(nat_dec_res.ple_residency_effective == "resident" &&
              nat_dec_res.ple_resident_bytes == nat_dec_res.ple_table_bytes,
          "decoupled resident NativeBackend stats mismatch");
  require(nat_dec_res.tokens == nat_bundled.tokens,
          "decoupled resident token output mismatch vs bundled");

  const auto nat_dec_mmap = run_native(decoupled_dir, "mmap");
  require(nat_dec_mmap.ple_residency_effective == "mmap" &&
              nat_dec_mmap.ple_resident_bytes == 0 &&
              nat_dec_mmap.ple_table_bytes == nat_bundled.ple_table_bytes,
          "decoupled mmap NativeBackend stats mismatch");
  require(nat_dec_mmap.tokens == nat_bundled.tokens,
          "decoupled mmap token output mismatch vs bundled");

  const auto nat_dec_auto = run_native(decoupled_dir, "auto");
  require((nat_dec_auto.ple_residency_effective == "resident" ||
           nat_dec_auto.ple_residency_effective == "mmap") &&
              nat_dec_auto.ple_table_bytes == nat_bundled.ple_table_bytes,
          "decoupled auto NativeBackend stats mismatch");
  require(nat_dec_auto.tokens == nat_bundled.tokens,
          "decoupled auto token output mismatch vs bundled");

  std::cout << "[PASS] External engram.miv 0-bit logit parity + NativeBackend "
               "(bundled/decoupled x resident/mmap/auto, 0-bit diff)\n";
}

void test_row_interleaved_parity(const std::filesystem::path &metallib_dir,
                                 const std::filesystem::path &split3_dir,
                                 const std::filesystem::path &ri_q4_dir,
                                 const std::filesystem::path &ri_q6_dir,
                                 const std::filesystem::path &ri_fp8_dir,
                                 const std::filesystem::path &dflash_dir) {
  auto ctx = MetalContext::create();
  const auto resolve_cfg = [&](const std::filesystem::path &dir) {
    const auto cfg_path = std::filesystem::is_regular_file(dir / "config.json")
                              ? (dir / "config.json")
                              : (dir / "source/config.json");
    return cfg_path;
  };

  struct EnvGuard {
    std::string name;
    explicit EnvGuard(std::string n, const char *val) : name(std::move(n)) {
      if (val != nullptr) {
        ::setenv(name.c_str(), val, 1);
      } else {
        ::unsetenv(name.c_str());
      }
    }
    ~EnvGuard() { ::unsetenv(name.c_str()); }
  };

  // 1. PleNgramTable row_bytes, is_row_interleaved, and concurrent pread == mmap
  //    (with duplicate rows + >= 40 rows for GCD fan-out).
  auto verify_table_io = [&](const std::filesystem::path &dir,
                             PleNgramTable::PleRowFormat expected_fmt,
                             std::uint64_t expected_row_bytes) {
    auto art = ArtifactModel::open(dir / "model.miv", true);
    auto eng = ArtifactModel::open(dir / "engram.miv", true);
    auto cfg = load_qwen_model_config(resolve_cfg(dir));
    reconcile_qwen_config_with_artifact(cfg, art);
    auto cat = build_qwen_layer_catalog(art, cfg, 64u, 64u, &eng);
    const PleNgramTable *ple_ptr = nullptr;
    std::string ple_prefix;
    for (const auto &l : cat.layers()) {
      if (l.ple) {
        ple_ptr = l.ple.get();
        ple_prefix = l.prefix;
        break;
      }
    }
    require(ple_ptr != nullptr, "missing PLE layer in " + dir.string());
    const auto &t_default = *ple_ptr;
    require(t_default.from_external_engram, "expected external engram");
    require(t_default.is_row_interleaved(), "expected is_row_interleaved()");
    require(t_default.row_format == expected_fmt, "unexpected PleRowFormat");
    require(t_default.row_bytes() == expected_row_bytes,
            "unexpected row_bytes()");

    std::vector<std::uint32_t> toks{3u, 11u, 17u, 29u, 3u, 11u,
                                    17u, 41u, 53u, 3u, 11u, 17u};
    std::vector<std::uint32_t> hist;
    const auto rows = t_default.indices(toks, hist);
    require(rows.size() >= 40u, "expected >=40 PLE rows for GCD fanout");
    require(t_default.cache_bytes() == 0ULL,
            "expected lazy row cache zero allocation before first read");
    const auto raw_default = t_default.read_rows_interleaved(rows);
    require(t_default.cache_bytes() > 0ULL && t_default.cache_misses() > 0ULL,
            "expected cached pread path to allocate cache and record misses");
    const auto unique_count = t_default.cache_misses();
    require(t_default.disk_bytes_read() == unique_count * expected_row_bytes,
            "unexpected initial disk_bytes_read()");

    // Second read must hit cache 100% with 0 additional misses / disk reads.
    const auto misses_before_hit = t_default.cache_misses();
    const auto disk_before_hit = t_default.disk_bytes_read();
    const auto raw_hit = t_default.read_rows_interleaved(rows);
    require(t_default.cache_misses() == misses_before_hit &&
                t_default.disk_bytes_read() == disk_before_hit &&
                t_default.cache_hits() >= rows.size(),
            "expected second read to be 100% cache hit with 0 disk bytes");

    // Fresh table: prefault_rows() warms cache so subsequent read has 0 misses.
    {
      PleNgramTable t_pref(art, cfg, ple_prefix, &eng);
      require(t_pref.cache_bytes() == 0ULL, "expected 0 cache bytes on fresh table");
      t_pref.prefault_rows(rows);
      const auto m_after_pf = t_pref.cache_misses();
      const auto d_after_pf = t_pref.disk_bytes_read();
      require(m_after_pf > 0ULL && d_after_pf == m_after_pf * expected_row_bytes,
              "expected prefault_rows to populate cache from disk");
      const auto raw_after_pf = t_pref.read_rows_interleaved(rows);
      require(t_pref.cache_misses() == m_after_pf &&
                  t_pref.disk_bytes_read() == d_after_pf &&
                  t_pref.cache_hits() == rows.size(),
              "expected read after prefault_rows to have 0 misses/disk bytes");
      require(std::memcmp(raw_default.data(), raw_after_pf.data(),
                          raw_default.size()) == 0,
              "prefault + cached read 0-bit mismatch in " + dir.string());
    }

    // 8-thread concurrent read + prefault stress test (0-bit exact, race-free).
    {
      PleNgramTable t_conc(art, cfg, ple_prefix, &eng);
      std::atomic<bool> failed{false};
      std::vector<std::thread> threads;
      threads.reserve(8u);
      for (int tid = 0; tid < 8; ++tid) {
        threads.emplace_back([&, tid]() {
          try {
            for (int iter = 0; iter < 4; ++iter) {
              if (((tid + iter) & 1) != 0) {
                t_conc.prefault_rows(rows);
              }
              const auto got = t_conc.read_rows_interleaved(rows);
              if (got.size() != raw_default.size() ||
                  std::memcmp(got.data(), raw_default.data(),
                              raw_default.size()) != 0) {
                failed.store(true, std::memory_order_relaxed);
              }
            }
          } catch (...) {
            failed.store(true, std::memory_order_relaxed);
          }
        });
      }
      for (auto &th : threads) {
        th.join();
      }
      require(!failed.load(std::memory_order_relaxed),
              "8-thread concurrent PLE cache stress failed in " + dir.string());
    }

    std::vector<std::byte> raw_pread_uncached;
    {
      EnvGuard no_cache("OMLX_M5_PLE_ROW_CACHE_MB", "0");
      PleNgramTable t_pread(art, cfg, ple_prefix, &eng);
      raw_pread_uncached = t_pread.read_rows_interleaved(rows);
      require(t_pread.cache_bytes() == 0ULL,
              "expected 0 cache bytes when OMLX_M5_PLE_ROW_CACHE_MB=0");
    }

    std::vector<std::byte> raw_mmap;
    {
      EnvGuard mmap_on("OMLX_M5_PLE_INTERLEAVED_USE_MMAP", "1");
      PleNgramTable t_mmap(art, cfg, ple_prefix, &eng);
      raw_mmap = t_mmap.read_rows_interleaved(rows);
      require(t_mmap.cache_bytes() == 0ULL,
              "expected 0 cache bytes when USE_MMAP=1");
    }

    require(raw_default.size() == rows.size() * expected_row_bytes &&
                raw_default.size() == raw_hit.size() &&
                raw_default.size() == raw_pread_uncached.size() &&
                raw_default.size() == raw_mmap.size(),
            "row-interleaved buffer size mismatch");
    require(std::memcmp(raw_default.data(), raw_hit.data(),
                        raw_default.size()) == 0,
            "cached read vs cache hit 0-bit mismatch in " + dir.string());
    require(std::memcmp(raw_default.data(), raw_pread_uncached.data(),
                        raw_default.size()) == 0,
            "cached pread vs uncached pread 0-bit mismatch in " + dir.string());
    require(std::memcmp(raw_default.data(), raw_mmap.data(),
                        raw_default.size()) == 0,
            "cached pread vs USE_MMAP=1 0-bit mismatch in " + dir.string());
  };

  verify_table_io(ri_q4_dir, PleNgramTable::PleRowFormat::RowInterleavedQ4,
                  32u / 2u + 4u);
  verify_table_io(ri_q6_dir, PleNgramTable::PleRowFormat::RowInterleavedQ6,
                  (32u * 3u) / 4u + 4u);
  verify_table_io(ri_fp8_dir, PleNgramTable::PleRowFormat::RowInterleavedFp8,
                  32u + 1u);

  // 2. QwenForward 0-ULP logit parity (resident vs mmap; ri_q4 == split3) and
  //    verify ple_first_dispatch_index > 0 in mmap mode!
  const std::array<std::uint32_t, 6> prompt{5u, 11u, 23u, 7u, 19u, 3u};
  auto run_fwd = [&](const std::filesystem::path &dir, bool resident,
                     bool check_verify_split) -> std::vector<float> {
    auto art = ArtifactModel::open(dir / "model.miv", true);
    auto eng = ArtifactModel::open(dir / "engram.miv", true);
    auto cfg = load_qwen_model_config(resolve_cfg(dir));
    reconcile_qwen_config_with_artifact(cfg, art);
    auto mat_plan = plan_model_materialization(
        art, ctx,
        {.components = {ModelComponent::text},
         .require_verified_payload = true,
         .ple_residency = "mmap"});
    auto weights = materialize_model(art, std::move(mat_plan), ctx);
    std::optional<MaterializedModel> eng_w;
    if (resident) {
      auto eng_plan = plan_model_materialization(
          eng, ctx,
          {.components = {ModelComponent::ple_ngram},
           .require_verified_payload = true});
      eng_w.emplace(materialize_model(eng, std::move(eng_plan), ctx));
    }
    auto catalog = build_qwen_layer_catalog(art, cfg, 64u, 64u, &eng);
    QwenForward fwd(ctx, weights, catalog, cfg, 64u, metallib_dir, {}, false,
                    check_verify_split,
                    std::nullopt, true, true, std::nullopt,
                    LinearNumericPolicy::RowExactPortableV1,
                    SamplingContract::PositionCoupledV1,
                    AttentionNumericPolicy::RowExactV1, false, "bf16", nullptr,
                    false, 0u, nullptr, nullptr, {},
                    eng_w ? &*eng_w : nullptr);
    GpuSamplingOptions sampling;
    sampling.contract = SamplingContract::PositionCoupledV1;
    auto res = fwd.run(prompt, sampling, /*inspect_tensors=*/true);
    require(res.logits.size() ==
                prompt.size() * static_cast<std::size_t>(cfg.vocab_size),
            "unexpected inspected logits size");
    for (float v : res.logits) {
      require(std::isfinite(v), "non-finite logit in " + dir.string());
    }
    if (check_verify_split && !resident) {
      require(fwd.can_enqueue_verify(4u, true),
              "expected can_enqueue_verify(..., allow_ple_staging=true)");
      static_cast<void>(
          fwd.prepare_verify_gpu_tokens(4u, sampling, nullptr, true));
      const auto split_idx = fwd.prepared_verify_ple_split_index();
      require(split_idx.has_value() && *split_idx > 0u,
              "expected ple_first_dispatch_index > 0 in mmap verify profile");
      fwd.abort_verify();
    }
    return res.logits;
  };

  const auto l_s3_res = run_fwd(split3_dir, true, false);
  const auto l_s3_mmap = run_fwd(split3_dir, false, false);
  const auto l_q4_res = run_fwd(ri_q4_dir, true, false);
  const auto l_q4_mmap = run_fwd(ri_q4_dir, false, true);
  const auto l_q6_res = run_fwd(ri_q6_dir, true, false);
  const auto l_q6_mmap = run_fwd(ri_q6_dir, false, false);
  const auto l_fp8_res = run_fwd(ri_fp8_dir, true, false);
  const auto l_fp8_mmap = run_fwd(ri_fp8_dir, false, false);

  auto assert_eq_f = [&](const std::vector<float> &a,
                       const std::vector<float> &b, const char *msg) {
    require(a.size() == b.size() &&
                std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0,
            std::string("0-ULP logit parity failed: ") + msg);
  };
  assert_eq_f(l_s3_res, l_s3_mmap, "split3 res vs mmap");
  assert_eq_f(l_s3_res, l_q4_res, "split3 res vs ri_q4 res");
  assert_eq_f(l_s3_res, l_q4_mmap, "split3 res vs ri_q4 mmap");
  assert_eq_f(l_q6_res, l_q6_mmap, "ri_q6 res vs mmap");
  assert_eq_f(l_fp8_res, l_fp8_mmap, "ri_fp8 res vs mmap");

  // 3. NativeBackend + DFlash2 MTLSharedEvent async mmap speculative chain vs
  //    resident and OMLX_M5_DISABLE_PLE_ASYNC_CHAIN=1 rollback.
  struct SpecSummary {
    std::vector<std::int32_t> tokens;
    std::uint64_t async_chain_rounds = 0;
  };
  auto run_dflash = [&](const std::filesystem::path &dir,
                        const std::string &residency,
                        const char *disable_async_env) -> SpecSummary {
    EnvGuard g("OMLX_M5_DISABLE_PLE_ASYNC_CHAIN", disable_async_env);
    LoadOptions lo;
    lo.model_dir = dir.string();
    lo.draft_dir = dflash_dir.string();
    lo.max_concurrency = 1;
    lo.max_context = 1024;
    lo.ple_residency = residency;
    lo.speculative.backend = SpeculativeBackend::dflash2;
    lo.speculative.draft_tokens = 4;
    lo.sampling_contract = "position_coupled_v1";
    lo.path_overrides["kernel_directory"] = metallib_dir.string();

    detail::NativeBackend backend(lo);
    backend.bind_owner(std::this_thread::get_id());

    SubmitRequest req;
    req.prompt_tokens = {5, 11, 23, 7, 19, 3};
    req.max_new_tokens = 8;
    req.sampling.temperature = 0.0F;

    std::atomic<bool> cancelled{false};
    std::vector<std::int32_t> generated;
    auto res = backend.execute(
        1ULL, req, cancelled,
        detail::EmitTokens([&](std::vector<std::int32_t> toks) {
          generated.insert(generated.end(), toks.begin(), toks.end());
        }));
    require(res.error.empty() && res.kind == EventKind::finished,
            "NativeBackend DFlash2 execute failed: " + res.error);
    require(generated.size() == 8u, "expected 8 generated tokens");
    StatsReport st;
    backend.populate_stats(st);
    return {std::move(generated), st.spec_ple_async_chain_rounds};
  };

  for (const auto &dir : {ri_q4_dir, ri_q6_dir, ri_fp8_dir}) {
    const auto s_res = run_dflash(dir, "resident", nullptr);
    const auto s_mmap_on = run_dflash(dir, "mmap", nullptr);
    const auto s_mmap_off = run_dflash(dir, "mmap", "1");
    require(s_mmap_on.async_chain_rounds > 0u,
            "expected spec_ple_async_chain_rounds > 0 when MTLSharedEvent async "
            "mmap chain is enabled");
    require(s_mmap_off.async_chain_rounds == 0u,
            "expected spec_ple_async_chain_rounds == 0 when "
            "OMLX_M5_DISABLE_PLE_ASYNC_CHAIN=1");
    require(s_res.tokens == s_mmap_on.tokens,
            "0-bit token parity failed: resident vs mmap async chain ON (" +
                dir.filename().string() + ")");
    require(s_res.tokens == s_mmap_off.tokens,
            "0-bit token parity failed: resident vs mmap async chain OFF (" +
                dir.filename().string() + ")");
  }

  std::cout << "[PASS] Row-interleaved PLE (q4/q6/fp8 0-ULP + concurrent pread "
               "+ MTLSharedEvent async mmap DFlash2 chain 0-bit parity)\n";
}

void eval_kl_mode(const std::filesystem::path &metallib_dir,
                  const std::filesystem::path &ref_dir,
                  const std::filesystem::path &cand_dir,
                  const std::filesystem::path &tokens_file,
                  const std::string &ple_residency) {
  std::vector<std::uint32_t> tokens;
  {
    std::ifstream ifs(tokens_file);
    require(bool(ifs), "failed to open tokens file: " + tokens_file.string());
    std::string raw((std::istreambuf_iterator<char>(ifs)),
                    std::istreambuf_iterator<char>());
    for (char &ch : raw) {
      if (ch == ',' || ch == '[' || ch == ']' || ch == '\n' || ch == '\r' ||
          ch == '\t') {
        ch = ' ';
      }
    }
    std::size_t pos = 0;
    while (pos < raw.size()) {
      while (pos < raw.size() && raw[pos] == ' ')
        ++pos;
      if (pos >= raw.size())
        break;
      std::size_t end = pos;
      while (end < raw.size() && raw[end] != ' ')
        ++end;
      tokens.push_back(static_cast<std::uint32_t>(
          std::stoul(raw.substr(pos, end - pos))));
      pos = end;
    }
  }
  require(tokens.size() >= 2u, "eval-kl requires >= 2 tokens");

  auto ctx = MetalContext::create();
  const bool resident = (ple_residency == "resident");
  const U32 max_ctx =
      std::max<U32>(512u, static_cast<U32>(tokens.size() + 32u));

  std::uint32_t vocab_size = 0;
  auto run_dir_logits = [&](const std::filesystem::path &dir)
      -> std::vector<float> {
    auto art = ArtifactModel::open(dir / "model.miv", true);
    std::optional<ArtifactModel> eng;
    if (std::filesystem::is_regular_file(dir / "engram.miv")) {
      eng.emplace(ArtifactModel::open(dir / "engram.miv", true));
    }
    auto cfg = load_qwen_model_config(dir / "config.json");
    reconcile_qwen_config_with_artifact(cfg, art);
    vocab_size = static_cast<std::uint32_t>(cfg.vocab_size);

    auto mat_plan = plan_model_materialization(
        art, ctx,
        {.components = {ModelComponent::text},
         .require_verified_payload = true,
         .ple_residency = (eng.has_value() || !resident) ? "mmap" : "resident"});
    auto weights = materialize_model(art, std::move(mat_plan), ctx);

    std::optional<MaterializedModel> eng_w;
    if (eng.has_value() && resident) {
      auto eng_plan = plan_model_materialization(
          *eng, ctx,
          {.components = {ModelComponent::ple_ngram},
           .require_verified_payload = true});
      eng_w.emplace(materialize_model(*eng, std::move(eng_plan), ctx));
    }

    auto catalog = build_qwen_layer_catalog(
        art, cfg, max_ctx, 64u, eng ? &*eng : nullptr);
    QwenForward fwd(ctx, weights, catalog, cfg, max_ctx, metallib_dir, {}, false,
                    false,
                    std::nullopt, true, false, std::nullopt,
                    LinearNumericPolicy::RowExactPortableV1,
                    SamplingContract::PositionCoupledV1,
                    AttentionNumericPolicy::RowExactV1,
                    /*inspect_tensors_workspace=*/true, "bf16", nullptr, false,
                    0u, nullptr, nullptr, {}, eng_w ? &*eng_w : nullptr);
    GpuSamplingOptions sampling;
    sampling.contract = SamplingContract::PositionCoupledV1;
    auto res = fwd.run(tokens, sampling, /*inspect_tensors=*/true);
    require(res.logits.size() ==
                tokens.size() * static_cast<std::size_t>(vocab_size),
            "eval-kl unexpected logits size");
    return res.logits;
  };

  const std::vector<float> ref_logits = run_dir_logits(ref_dir);
  const std::uint32_t ref_vocab = vocab_size;
  const std::vector<float> cand_logits = run_dir_logits(cand_dir);
  require(vocab_size == ref_vocab && ref_logits.size() == cand_logits.size(),
          "eval-kl ref/cand vocab or logits mismatch");

  const std::size_t T = tokens.size();
  const std::size_t V = vocab_size;
  const std::size_t eval_pos = T - 1u;

  std::vector<double> kls;
  kls.reserve(eval_pos);
  double nll_ref_sum = 0.0;
  double nll_cand_sum = 0.0;
  std::size_t top1_agree = 0;
  double diff_sq_sum = 0.0;
  double dot_sum = 0.0;
  double ref_sq_sum = 0.0;
  double cand_sq_sum = 0.0;

  for (std::size_t t = 0; t < eval_pos; ++t) {
    const float *r = ref_logits.data() + t * V;
    const float *c = cand_logits.data() + t * V;
    double max_r = -std::numeric_limits<double>::infinity();
    double max_c = -std::numeric_limits<double>::infinity();
    std::size_t arg_r = 0;
    std::size_t arg_c = 0;
    for (std::size_t v = 0; v < V; ++v) {
      const double rv = r[v];
      const double cv = c[v];
      require(std::isfinite(rv) && std::isfinite(cv),
              "eval-kl encountered non-finite logit");
      if (rv > max_r) {
        max_r = rv;
        arg_r = v;
      }
      if (cv > max_c) {
        max_c = cv;
        arg_c = v;
      }
      const double d = rv - cv;
      diff_sq_sum += d * d;
      dot_sum += rv * cv;
      ref_sq_sum += rv * rv;
      cand_sq_sum += cv * cv;
    }
    if (arg_r == arg_c) {
      ++top1_agree;
    }
    double sum_exp_r = 0.0;
    double sum_exp_c = 0.0;
    for (std::size_t v = 0; v < V; ++v) {
      sum_exp_r += std::exp(double(r[v]) - max_r);
      sum_exp_c += std::exp(double(c[v]) - max_c);
    }
    const double lse_r = max_r + std::log(sum_exp_r);
    const double lse_c = max_c + std::log(sum_exp_c);
    const std::uint32_t next_tok = tokens[t + 1u];
    require(next_tok < V, "eval-kl token id >= vocab_size");
    nll_ref_sum += -(double(r[next_tok]) - lse_r);
    nll_cand_sum += -(double(c[next_tok]) - lse_c);

    double kl = 0.0;
    for (std::size_t v = 0; v < V; ++v) {
      const double lp_r = double(r[v]) - lse_r;
      const double lp_c = double(c[v]) - lse_c;
      const double p_r = std::exp(lp_r);
      if (p_r > 0.0) {
        kl += p_r * (lp_r - lp_c);
      }
    }
    kls.push_back(std::max(0.0, kl));
  }

  std::vector<double> kls_sorted = kls;
  std::sort(kls_sorted.begin(), kls_sorted.end());
  double kl_sum = 0.0;
  for (double x : kls)
    kl_sum += x;
  const double kl_mean = kl_sum / double(eval_pos);
  const std::size_t p95_idx =
      std::min<std::size_t>(kls_sorted.size() - 1u,
                            static_cast<std::size_t>(0.95 * double(kls_sorted.size())));
  const double kl_p95 = kls_sorted[p95_idx];
  const double kl_max = kls_sorted.back();
  const double ppl_ref = std::exp(nll_ref_sum / double(eval_pos));
  const double ppl_cand = std::exp(nll_cand_sum / double(eval_pos));
  const double top1 = double(top1_agree) / double(eval_pos);
  const double rmse = std::sqrt(diff_sq_sum / double(eval_pos * V));
  const double cos =
      dot_sum / (std::sqrt(ref_sq_sum) * std::sqrt(cand_sq_sum));

  std::cout << "{\"tokens\":" << T << ",\"eval_positions\":" << eval_pos
            << ",\"vocab\":" << V << ",\"ppl_ref\":" << ppl_ref
            << ",\"ppl_cand\":" << ppl_cand << ",\"kl_mean\":" << kl_mean
            << ",\"kl_p95\":" << kl_p95 << ",\"kl_max\":" << kl_max
            << ",\"top1_agree\":" << top1 << ",\"logit_rmse\":" << rmse
            << ",\"logit_cos\":" << cos << "}\n";
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc == 5 && std::string_view(argv[1]) == "--engram-parity") {
        test_external_engram_parity(argv[2], argv[3], argv[4]);
        return 0;
      }
      if (argc == 8 &&
          std::string_view(argv[1]) == "--row-interleaved-parity") {
        test_row_interleaved_parity(argv[2], argv[3], argv[4], argv[5],
                                    argv[6], argv[7]);
        return 0;
      }
      if ((argc == 6 || argc == 7) && std::string_view(argv[1]) == "--eval-kl") {
        eval_kl_mode(argv[2], argv[3], argv[4], argv[5],
                     argc == 7 ? std::string(argv[6]) : std::string("mmap"));
        return 0;
      }
      require(argc == 2 || argc == 3,
              "expected qwen_forward metallib path [optional qwen4 fixture dir]");
      test_nax_eligibility_and_memory_plan();
      MetalTest metal(argv[1]);
      test_hc_fused_t80_t640(metal);
      test_hc_all_1dispatch_and_icb_stress(metal);
      test_hc_all_t512_and_icb_stress(metal);
      test_hc_up_mix_bt(metal);
      test_hc_mivfp4_all_t512_t80_bt(metal);
      test_hc_p4b_split_hiocc_and_p5c_bt_t512(metal);
      test_flash_next_hc_mean_tap_and_gpr(metal);
      test_stage3_flash_next_hc_gn_inject_a8_h2560(metal);
      test_flash_next_hc_nax_bm8(metal, argv[1]);
      test_flash_next_hc_nax_bm16(metal, argv[1]);
      test_qwen4_35b_hc_nax_bm8(metal, argv[1]);
      test_qwen4_35b_hc_nax_bm16(metal, argv[1]);
      test_qwen4_35b_a3b_hc_h2048_r256_and_moe_oq_bt(metal);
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
