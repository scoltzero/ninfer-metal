#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

namespace {
constexpr uint32_t kMaxGroups = 262144;
constexpr uint32_t kMaxSlots = 4;

struct EncoderSlot {
  id<MTLBuffer> inputs = nil;
  id<MTLBuffer> codes = nil;
  id<MTLBuffer> scales = nil;
  id<MTLBuffer> group_metrics = nil;
  bool busy = false;
};

id<MTLDevice> g_device = nil;
id<MTLCommandQueue> g_queue = nil;
id<MTLComputePipelineState> g_pipeline_plain = nil;
id<MTLComputePipelineState> g_pipeline_metrics = nil;
std::vector<EncoderSlot> g_slots;
std::mutex g_pool_mutex;
std::condition_variable g_pool_cv;
uint32_t g_active_ops = 0;
bool g_closing = false;

void reset_unlocked() {
  g_slots.clear();
  g_pipeline_metrics = nil;
  g_pipeline_plain = nil;
  g_queue = nil;
  g_device = nil;
}

uint32_t default_slots_for_device(id<MTLDevice> dev) {
  uint64_t ws = dev ? static_cast<uint64_t>(dev.recommendedMaxWorkingSetSize) : 0;
  constexpr uint64_t kGiB = 1ULL << 30;
  if (ws >= 64ULL * kGiB)
    return 4;
  if (ws >= 24ULL * kGiB)
    return 3;
  return 2;
}

void compute_metrics_cpu_fallback(const float *w, const uint8_t *codes,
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
  result[0] = result[1] = 0.0;
  for (unsigned j = 0; j < 8; ++j) {
    result[0] += error[j];
    result[1] += signal[j];
  }
}

void reduce_group_metrics(const float *gm, uint32_t groups, double *result) {
  double err0 = 0.0, err1 = 0.0, err2 = 0.0, err3 = 0.0;
  double sig0 = 0.0, sig1 = 0.0, sig2 = 0.0, sig3 = 0.0;
  uint32_t i = 0;
  for (; i + 4 <= groups; i += 4) {
    err0 += double(gm[2 * i + 0]);
    sig0 += double(gm[2 * i + 1]);
    err1 += double(gm[2 * i + 2]);
    sig1 += double(gm[2 * i + 3]);
    err2 += double(gm[2 * i + 4]);
    sig2 += double(gm[2 * i + 5]);
    err3 += double(gm[2 * i + 6]);
    sig3 += double(gm[2 * i + 7]);
  }
  for (; i < groups; ++i) {
    err0 += double(gm[2 * i + 0]);
    sig0 += double(gm[2 * i + 1]);
  }
  result[0] = (err0 + err1) + (err2 + err3);
  result[1] = (sig0 + sig1) + (sig2 + sig3);
}
} // namespace

extern "C" int mivfp4_encoder_device_info(char *name_out, uint32_t name_cap,
                                          uint64_t *rec_working_set_out,
                                          int32_t *has_unified_memory_out) {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev)
      return 1;
    if (name_out && name_cap > 0) {
      const char *utf8 = dev.name ? dev.name.UTF8String : "";
      if (!utf8)
        utf8 = "";
      std::snprintf(name_out, static_cast<size_t>(name_cap), "%s", utf8);
    }
    if (rec_working_set_out)
      *rec_working_set_out = static_cast<uint64_t>(dev.recommendedMaxWorkingSetSize);
    if (has_unified_memory_out)
      *has_unified_memory_out = dev.hasUnifiedMemory ? 1 : 0;
    return 0;
  }
}

extern "C" int mivfp4_encoder_thermal_state() {
  @autoreleasepool {
    NSProcessInfoThermalState st = [NSProcessInfo processInfo].thermalState;
    return static_cast<int>(st);
  }
}

extern "C" uint32_t mivfp4_encoder_slot_count() {
  std::scoped_lock lock(g_pool_mutex);
  return static_cast<uint32_t>(g_slots.size());
}

extern "C" int mivfp4_encoder_open_ex(const char *path, uint32_t requested_slots) {
  @autoreleasepool {
    std::unique_lock lock(g_pool_mutex);
    g_pool_cv.wait(lock, [] { return !g_closing; });
    if (!path)
      return 1;
    if (g_pipeline_plain && g_queue && !g_slots.empty()) {
      uint32_t target =
          requested_slots == 0
              ? static_cast<uint32_t>(g_slots.size())
              : std::clamp<uint32_t>(requested_slots, 1, kMaxSlots);
      if (target == g_slots.size())
        return 0;
      if (g_active_ops > 0)
        return 0;
    }
    reset_unlocked();
    g_device = MTLCreateSystemDefaultDevice();
    if (!g_device)
      return 1;
    NSError *error = nil;
    auto url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
    auto lib = [g_device newLibraryWithURL:url error:&error];
    if (!lib) {
      fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
      reset_unlocked();
      return 2;
    }
    auto fn_plain = [lib newFunctionWithName:@"quant_gauss"];
    if (!fn_plain) {
      reset_unlocked();
      return 3;
    }
    g_pipeline_plain = [g_device newComputePipelineStateWithFunction:fn_plain error:&error];
    if (!g_pipeline_plain || g_pipeline_plain.threadExecutionWidth != 32) {
      reset_unlocked();
      return 4;
    }
    auto fn_metrics = [lib newFunctionWithName:@"quant_gauss_metrics"];
    if (fn_metrics) {
      auto pm = [g_device newComputePipelineStateWithFunction:fn_metrics error:&error];
      if (pm && pm.threadExecutionWidth == 32)
        g_pipeline_metrics = pm;
    }
    g_queue = [g_device newCommandQueue];
    if (!g_queue) {
      reset_unlocked();
      return 5;
    }

    uint32_t num_slots =
        requested_slots == 0
            ? default_slots_for_device(g_device)
            : std::clamp<uint32_t>(requested_slots, 1, kMaxSlots);
    g_slots.reserve(num_slots);
    for (uint32_t s = 0; s < num_slots; ++s) {
      EncoderSlot slot;
      slot.inputs = [g_device newBufferWithLength:size_t(kMaxGroups) * 64 * sizeof(float)
                                          options:MTLResourceStorageModeShared];
      slot.codes = [g_device newBufferWithLength:size_t(kMaxGroups) * 64
                                         options:MTLResourceStorageModeShared];
      slot.scales = [g_device newBufferWithLength:size_t(kMaxGroups) * sizeof(uint32_t)
                                          options:MTLResourceStorageModeShared];
      slot.group_metrics = [g_device newBufferWithLength:size_t(kMaxGroups) * 2 * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
      if (!slot.inputs || !slot.codes || !slot.scales || !slot.group_metrics) {
        if (s > 0)
          break;
        reset_unlocked();
        return 5;
      }
      g_slots.push_back(slot);
    }
    if (g_slots.empty()) {
      reset_unlocked();
      return 5;
    }
    return 0;
  }
}

extern "C" int mivfp4_encoder_open(const char *path) {
  return mivfp4_encoder_open_ex(path, 0);
}

extern "C" void mivfp4_encoder_close() {
  @autoreleasepool {
    std::unique_lock lock(g_pool_mutex);
    g_closing = true;
    g_pool_cv.wait(lock, [] { return g_active_ops == 0; });
    reset_unlocked();
    g_closing = false;
    g_pool_cv.notify_all();
  }
}

extern "C" int mivfp4_encoder_fit_with_metrics(const float *w, uint8_t *out_codes,
                                               uint32_t *out_scales, uint32_t groups,
                                               double *metrics_out) {
  @autoreleasepool {
    if (!w || !out_codes || !out_scales || !groups || groups > kMaxGroups)
      return 1;

    size_t slot_idx = 0;
    id<MTLCommandQueue> local_queue = nil;
    id<MTLComputePipelineState> local_pipeline = nil;
    id<MTLBuffer> buf_in = nil;
    id<MTLBuffer> buf_codes = nil;
    id<MTLBuffer> buf_scales = nil;
    id<MTLBuffer> buf_metrics = nil;
    bool use_gpu_metrics = false;

    {
      std::unique_lock lock(g_pool_mutex);
      g_pool_cv.wait(lock, [] {
        if (g_closing || !g_pipeline_plain || !g_queue || g_slots.empty())
          return true;
        return std::any_of(g_slots.begin(), g_slots.end(),
                           [](const EncoderSlot &s) { return !s.busy; });
      });
      if (g_closing || !g_pipeline_plain || !g_queue || g_slots.empty())
        return 1;
      bool found = false;
      for (size_t i = 0; i < g_slots.size(); ++i) {
        if (!g_slots[i].busy) {
          slot_idx = i;
          g_slots[i].busy = true;
          found = true;
          break;
        }
      }
      if (!found)
        return 1;
      ++g_active_ops;
      local_queue = g_queue;
      use_gpu_metrics = (metrics_out != nullptr) && (g_pipeline_metrics != nil);
      local_pipeline = use_gpu_metrics ? g_pipeline_metrics : g_pipeline_plain;
      buf_in = g_slots[slot_idx].inputs;
      buf_codes = g_slots[slot_idx].codes;
      buf_scales = g_slots[slot_idx].scales;
      buf_metrics = g_slots[slot_idx].group_metrics;
    }

    int rc = 0;
    size_t count = size_t(groups) * 64;
    std::memcpy(buf_in.contents, w, count * sizeof(float));
    auto command = [local_queue commandBuffer];
    auto encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:local_pipeline];
    [encoder setBuffer:buf_in offset:0 atIndex:0];
    [encoder setBuffer:buf_codes offset:0 atIndex:1];
    [encoder setBuffer:buf_scales offset:0 atIndex:2];
    [encoder setBytes:&groups length:sizeof(groups) atIndex:3];
    if (use_gpu_metrics)
      [encoder setBuffer:buf_metrics offset:0 atIndex:4];
    [encoder dispatchThreads:MTLSizeMake(size_t(groups) * 32, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
      rc = 2;
    } else {
      std::memcpy(out_codes, buf_codes.contents, count);
      std::memcpy(out_scales, buf_scales.contents, size_t(groups) * sizeof(uint32_t));
      if (metrics_out != nullptr) {
        if (use_gpu_metrics) {
          reduce_group_metrics(static_cast<const float *>(buf_metrics.contents),
                               groups, metrics_out);
        } else {
          compute_metrics_cpu_fallback(w, out_codes, out_scales, groups, metrics_out);
        }
      }
    }

    {
      std::scoped_lock lock(g_pool_mutex);
      if (slot_idx < g_slots.size())
        g_slots[slot_idx].busy = false;
      if (g_active_ops > 0)
        --g_active_ops;
      g_pool_cv.notify_all();
    }
    return rc;
  }
}

extern "C" int mivfp4_encoder_fit(const float *w, uint8_t *out_codes,
                                  uint32_t *out_scales, uint32_t groups) {
  return mivfp4_encoder_fit_with_metrics(w, out_codes, out_scales, groups, nullptr);
}

extern "C" void mivfp4_encoder_metrics(const float *w, const uint8_t *codes,
                                       const uint32_t *scales, uint32_t groups,
                                       double *result) {
  compute_metrics_cpu_fallback(w, codes, scales, groups, result);
}
