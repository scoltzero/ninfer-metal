// [MODEL:DeepSeek-V4.1-Flash] Multi-slot Metal bridge for GPU MIVT SyAv
// tail-biting cyclic Viterbi trellis tile search (t2 / t2p5 / t3).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

namespace {
constexpr uint32_t kMaxTilesPerBatch = 16384;
constexpr uint32_t kMaxSlots = 4;
constexpr uint32_t kMaxWordsPerTile = 24;

struct TrellisSlot {
  id<MTLBuffer> targets = nil;
  id<MTLBuffer> rscales = nil;
  id<MTLBuffer> col_weights = nil;
  id<MTLBuffer> out_words = nil;
  id<MTLBuffer> out_recon = nil;
  id<MTLBuffer> out_metrics = nil;
  bool busy = false;
};

id<MTLDevice> g_device = nil;
id<MTLCommandQueue> g_queue = nil;
std::array<id<MTLComputePipelineState>, 3> g_pipelines = {nil, nil, nil};
std::vector<TrellisSlot> g_slots;
std::mutex g_pool_mutex;
std::condition_variable g_pool_cv;
uint32_t g_active_ops = 0;
bool g_closing = false;

uint32_t words_for_format(uint32_t format_kind) {
  switch (format_kind) {
  case 0:
    return 16;
  case 1:
    return 20;
  case 2:
    return 24;
  default:
    return 0;
  }
}

void reset_unlocked() {
  g_slots.clear();
  for (auto &p : g_pipelines)
    p = nil;
  g_queue = nil;
  g_device = nil;
}

uint32_t default_slots_for_device(id<MTLDevice> dev) {
  const uint64_t ws = dev ? static_cast<uint64_t>(dev.recommendedMaxWorkingSetSize) : 0;
  constexpr uint64_t kGiB = 1ULL << 30;
  if (ws >= 64ULL * kGiB)
    return 4;
  if (ws >= 24ULL * kGiB)
    return 3;
  return 2;
}
} // namespace

extern "C" int mivt_trellis_device_info(char *name_out, uint32_t name_cap,
                                        uint64_t *rec_ws_out,
                                        int32_t *unified_out) {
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
    if (rec_ws_out)
      *rec_ws_out = static_cast<uint64_t>(dev.recommendedMaxWorkingSetSize);
    if (unified_out)
      *unified_out = dev.hasUnifiedMemory ? 1 : 0;
    return 0;
  }
}

extern "C" uint32_t mivt_trellis_slot_count() {
  std::scoped_lock lock(g_pool_mutex);
  return static_cast<uint32_t>(g_slots.size());
}

extern "C" int mivt_trellis_open_ex(const char *path, uint32_t requested_slots) {
  @autoreleasepool {
    std::unique_lock lock(g_pool_mutex);
    g_pool_cv.wait(lock, [] { return !g_closing; });
    if (!path)
      return 1;
    if (g_pipelines[0] && g_pipelines[1] && g_pipelines[2] && g_queue && !g_slots.empty()) {
      const uint32_t target =
          requested_slots == 0
              ? static_cast<uint32_t>(g_slots.size())
              : std::clamp<uint32_t>(requested_slots, 1, kMaxSlots);
      if (target == g_slots.size() || g_active_ops > 0)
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
      fprintf(stderr, "mivt_trellis: %s\n", error.localizedDescription.UTF8String);
      reset_unlocked();
      return 2;
    }
    const std::array<NSString *, 3> fn_names = {
        @"trellis_search_syav_t2",
        @"trellis_search_syav_t2p5",
        @"trellis_search_syav_t3",
    };
    for (size_t i = 0; i < 3; ++i) {
      auto fn = [lib newFunctionWithName:fn_names[i]];
      if (!fn) {
        reset_unlocked();
        return 3;
      }
      auto pso = [g_device newComputePipelineStateWithFunction:fn error:&error];
      if (!pso || pso.maxTotalThreadsPerThreadgroup < 256) {
        if (error) {
          fprintf(stderr, "mivt_trellis pso(%s): %s\n", fn_names[i].UTF8String,
                  error.localizedDescription.UTF8String);
        }
        reset_unlocked();
        return 4;
      }
      g_pipelines[i] = pso;
    }
    g_queue = [g_device newCommandQueue];
    if (!g_queue) {
      reset_unlocked();
      return 5;
    }
    const uint32_t num_slots =
        requested_slots == 0
            ? default_slots_for_device(g_device)
            : std::clamp<uint32_t>(requested_slots, 1, kMaxSlots);
    g_slots.reserve(num_slots);
    for (uint32_t s = 0; s < num_slots; ++s) {
      TrellisSlot slot;
      slot.targets = [g_device newBufferWithLength:size_t(kMaxTilesPerBatch) * 256 * sizeof(float)
                                           options:MTLResourceStorageModeShared];
      slot.rscales = [g_device newBufferWithLength:size_t(kMaxTilesPerBatch) * 16 * sizeof(float)
                                           options:MTLResourceStorageModeShared];
      slot.col_weights = [g_device newBufferWithLength:16 * sizeof(float)
                                               options:MTLResourceStorageModeShared];
      slot.out_words =
          [g_device newBufferWithLength:size_t(kMaxTilesPerBatch) * kMaxWordsPerTile * sizeof(uint32_t)
                                options:MTLResourceStorageModeShared];
      slot.out_recon = [g_device newBufferWithLength:size_t(kMaxTilesPerBatch) * 256 * sizeof(float)
                                             options:MTLResourceStorageModeShared];
      slot.out_metrics =
          [g_device newBufferWithLength:size_t(kMaxTilesPerBatch) * 2 * sizeof(float)
                                options:MTLResourceStorageModeShared];
      if (!slot.targets || !slot.rscales || !slot.col_weights || !slot.out_words ||
          !slot.out_recon || !slot.out_metrics) {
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

extern "C" int mivt_trellis_open(const char *path) {
  return mivt_trellis_open_ex(path, 0);
}

extern "C" void mivt_trellis_close() {
  @autoreleasepool {
    std::unique_lock lock(g_pool_mutex);
    g_closing = true;
    g_pool_cv.wait(lock, [] { return g_active_ops == 0; });
    reset_unlocked();
    g_closing = false;
    g_pool_cv.notify_all();
  }
}

extern "C" int mivt_trellis_search_tiles(uint32_t format_kind,
                                         const float *tile_targets,
                                         const float *tile_rscales,
                                         const float *col_weights_or_null,
                                         uint32_t num_tiles,
                                         uint32_t *out_words,
                                         float *out_recon_or_null,
                                         double *metrics_out_or_null) {
  @autoreleasepool {
    const uint32_t w_words = words_for_format(format_kind);
    if (w_words == 0)
      return 1;
    if (num_tiles == 0) {
      if (metrics_out_or_null) {
        metrics_out_or_null[0] = 0.0;
        metrics_out_or_null[1] = 0.0;
      }
      return 0;
    }
    if (!tile_targets || !tile_rscales || !out_words)
      return 1;

    size_t slot_idx = 0;
    id<MTLCommandQueue> local_queue = nil;
    id<MTLComputePipelineState> local_pipeline = nil;
    TrellisSlot local_slot;
    {
      std::unique_lock lock(g_pool_mutex);
      g_pool_cv.wait(lock, [] {
        if (g_closing || !g_queue || g_slots.empty())
          return true;
        return std::any_of(g_slots.begin(), g_slots.end(),
                           [](const TrellisSlot &s) { return !s.busy; });
      });
      if (g_closing || !g_queue || !g_pipelines[format_kind] || g_slots.empty())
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
      local_pipeline = g_pipelines[format_kind];
      local_slot = g_slots[slot_idx];
    }

    int rc = 0;
    double total_sse = 0.0;
    double total_sig = 0.0;
    float *colw_dst = static_cast<float *>(local_slot.col_weights.contents);
    if (col_weights_or_null != nullptr) {
      std::memcpy(colw_dst, col_weights_or_null, 16 * sizeof(float));
    } else {
      for (int c = 0; c < 16; ++c)
        colw_dst[c] = 1.0f;
    }

    for (uint32_t offset = 0; offset < num_tiles; offset += kMaxTilesPerBatch) {
      const uint32_t batch = std::min<uint32_t>(kMaxTilesPerBatch, num_tiles - offset);
      std::memcpy(local_slot.targets.contents,
                  tile_targets + size_t(offset) * 256,
                  size_t(batch) * 256 * sizeof(float));
      std::memcpy(local_slot.rscales.contents,
                  tile_rscales + size_t(offset) * 16,
                  size_t(batch) * 16 * sizeof(float));

      auto command = [local_queue commandBuffer];
      auto encoder = [command computeCommandEncoder];
      [encoder setComputePipelineState:local_pipeline];
      [encoder setBuffer:local_slot.targets offset:0 atIndex:0];
      [encoder setBuffer:local_slot.rscales offset:0 atIndex:1];
      [encoder setBuffer:local_slot.col_weights offset:0 atIndex:2];
      [encoder setBuffer:local_slot.out_words offset:0 atIndex:3];
      [encoder setBuffer:local_slot.out_recon offset:0 atIndex:4];
      [encoder setBuffer:local_slot.out_metrics offset:0 atIndex:5];
      [encoder setBytes:&batch length:sizeof(batch) atIndex:6];
      [encoder dispatchThreadgroups:MTLSizeMake(batch, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [encoder endEncoding];
      [command commit];
      [command waitUntilCompleted];
      if (command.status != MTLCommandBufferStatusCompleted) {
        rc = 2;
        break;
      }

      std::memcpy(out_words + size_t(offset) * w_words,
                  local_slot.out_words.contents,
                  size_t(batch) * w_words * sizeof(uint32_t));
      if (out_recon_or_null != nullptr) {
        std::memcpy(out_recon_or_null + size_t(offset) * 256,
                    local_slot.out_recon.contents,
                    size_t(batch) * 256 * sizeof(float));
      }
      if (metrics_out_or_null != nullptr) {
        const float *gm = static_cast<const float *>(local_slot.out_metrics.contents);
        for (uint32_t i = 0; i < batch; ++i) {
          total_sse += static_cast<double>(gm[size_t(i) * 2 + 0]);
          total_sig += static_cast<double>(gm[size_t(i) * 2 + 1]);
        }
      }
    }

    if (rc == 0 && metrics_out_or_null != nullptr) {
      metrics_out_or_null[0] = total_sse;
      metrics_out_or_null[1] = total_sig;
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
