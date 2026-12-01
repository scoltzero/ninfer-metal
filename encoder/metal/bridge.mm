#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace {
id<MTLDevice> device;
id<MTLCommandQueue> queue;
id<MTLComputePipelineState> pipeline;
id<MTLBuffer> inputs, codes, scales;
std::mutex mutex;
constexpr uint32_t max_groups = 262144;

void reset_unlocked() {
  inputs = nil;
  codes = nil;
  scales = nil;
  pipeline = nil;
  queue = nil;
  device = nil;
}
} // namespace

// The Python adapter serializes no caller state. This lock protects the
// reusable Metal buffers when the normal per-layer worker pool fits multiple
// matrices.
extern "C" int mivfp4_encoder_open(const char *path) {
  @autoreleasepool {
    std::scoped_lock lock(mutex);
    if (!path)
      return 1;
    if (pipeline && queue && inputs && codes && scales)
      return 0;
    reset_unlocked();
    device = MTLCreateSystemDefaultDevice();
    if (!device)
      return 1;
    NSError *error = nil;
    auto url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
    auto lib = [device newLibraryWithURL:url error:&error];
    if (!lib) {
      fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
      reset_unlocked();
      return 2;
    }
    auto fn = [lib newFunctionWithName:@"quant_gauss"];
    if (!fn) {
      reset_unlocked();
      return 3;
    }
    pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
    if (!pipeline || pipeline.threadExecutionWidth != 32) {
      reset_unlocked();
      return 4;
    }
    queue = [device newCommandQueue];
    inputs = [device newBufferWithLength:size_t(max_groups) * 64 * sizeof(float)
                                 options:MTLResourceStorageModeShared];
    codes = [device newBufferWithLength:size_t(max_groups) * 64
                                options:MTLResourceStorageModeShared];
    scales = [device newBufferWithLength:size_t(max_groups) * sizeof(uint32_t)
                                 options:MTLResourceStorageModeShared];
    if (!queue || !inputs || !codes || !scales) {
      reset_unlocked();
      return 5;
    }
    return 0;
  }
}

extern "C" void mivfp4_encoder_close() {
  @autoreleasepool {
    std::scoped_lock lock(mutex);
    reset_unlocked();
  }
}

extern "C" int mivfp4_encoder_fit(const float *w, uint8_t *out_codes,
                                  uint32_t *out_scales, uint32_t groups) {
  @autoreleasepool {
    std::scoped_lock lock(mutex);
    if (!pipeline || !groups || groups > max_groups)
      return 1;
    size_t count = size_t(groups) * 64;
    memcpy(inputs.contents, w, count * sizeof(float));
    auto command = [queue commandBuffer];
    auto encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:inputs offset:0 atIndex:0];
    [encoder setBuffer:codes offset:0 atIndex:1];
    [encoder setBuffer:scales offset:0 atIndex:2];
    [encoder setBytes:&groups length:sizeof(groups) atIndex:3];
    [encoder dispatchThreads:MTLSizeMake(size_t(groups) * 32, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted)
      return 2;
    memcpy(out_codes, codes.contents, count);
    memcpy(out_scales, scales.contents, groups * sizeof(uint32_t));
    return 0;
  }
}

extern "C" void mivfp4_encoder_metrics(const float *w, const uint8_t *codes,
                                       const uint32_t *scales, uint32_t groups,
                                       double *result) {
  static constexpr int8_t levels[] = {0, 1,  3,  5,  7,  10,  13,  18,
                                      0, -1, -3, -5, -7, -10, -13, -18};
  double error[8] = {}, signal[8] = {};
  for (uint32_t group = 0; group < groups; ++group) {
    uint32_t bits = scales[group] << 16;
    float super;
    std::memcpy(&super, &bits, sizeof(super));
    for (uint32_t sub = 0; sub < 4; ++sub) {
      int u = (scales[group] >> (16 + 4 * sub)) & 15;
      size_t base = size_t(group) * 64 + sub * 16;
      for (uint32_t j = 0; j < 16; ++j) {
        float value = w[base + j];
        float diff = super * float(u * levels[codes[base + j]]) - value;
        error[j % 8] += double(diff) * diff;
        signal[j % 8] += double(value) * value;
      }
    }
  }
  result[0] = result[1] = 0;
  for (unsigned j = 0; j < 8; ++j) {
    result[0] += error[j];
    result[1] += signal[j];
  }
}
