#include "omlx_m5/quantization.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace omlx::m5;
namespace {
void require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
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
    for (auto bm : {8u, 32u, 64u}) {
      auto fn = [NSString stringWithFormat:@"omlx_m5_moe_bucket_512_bm%u", bm];
      auto b = m.pipeline(moe, fn);
      require(b.staticThreadgroupMemoryLength <= 10240,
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
}
} // namespace
int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      require(argc == 4, "expected Qwen, MoE and GDN metallib paths");
      MetalTest metal;
      test_router(metal, argv[1], argv[2]);
      test_mivfp4_routed_rows(metal, argv[2]);
      test_gdn(metal, argv[3]);
    } catch (const std::exception &e) {
      std::cerr << e.what() << '\n';
      return 1;
    }
  }
}
