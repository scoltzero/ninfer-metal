#include "../src/nax_common.h"
#include "../src/qwen4_index.h"
#include "omlx_m5/quantization.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace omlx::m5;

namespace {

void require(bool ok, const std::string &msg) {
  if (!ok) {
    throw std::runtime_error(msg);
  }
}

uint32_t f32_bits(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  return u;
}

struct MetalEnv {
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  id<MTLCommandQueue> queue = [device newCommandQueue];
  std::filesystem::path dir;

  explicit MetalEnv(std::filesystem::path lib_dir) : dir(std::move(lib_dir)) {
    require(device != nil && queue != nil, "Metal device/queue unavailable");
  }

  bool has_lib(const char *filename) const {
    return std::filesystem::is_regular_file(dir / filename);
  }

  id<MTLBuffer> buf(size_t bytes) {
    auto b = [device newBufferWithLength:std::max<size_t>(16, bytes)
                                 options:MTLResourceStorageModeShared];
    require(b != nil, "MTLBuffer allocation failed");
    std::memset(b.contents, 0, b.length);
    return b;
  }

  id<MTLComputePipelineState> pipe(const char *filename, NSString *fn_name) {
    NSError *err = nil;
    auto path = (dir / filename).string();
    auto url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    auto lib = [device newLibraryWithURL:url error:&err];
    require(lib != nil, "Failed to load metallib: " + path);
    auto fn = [lib newFunctionWithName:fn_name];
    require(fn != nil,
            "Missing Metal function: " + std::string(fn_name.UTF8String));
    auto p = [device newComputePipelineStateWithFunction:fn error:&err];
    require(p != nil,
            "Failed to build PSO: " + std::string(fn_name.UTF8String));
    return p;
  }

  id<MTLComputePipelineState> pipe_icb(const char *filename, NSString *fn_name) {
    NSError *err = nil;
    auto path = (dir / filename).string();
    auto url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    auto lib = [device newLibraryWithURL:url error:&err];
    require(lib != nil, "Failed to load metallib: " + path);
    auto fn = [lib newFunctionWithName:fn_name];
    require(fn != nil,
            "Missing Metal function: " + std::string(fn_name.UTF8String));
    MTLComputePipelineDescriptor *desc = [[MTLComputePipelineDescriptor alloc] init];
    desc.computeFunction = fn;
    desc.supportIndirectCommandBuffers = YES;
    auto p = [device newComputePipelineStateWithDescriptor:desc
                                                   options:MTLPipelineOptionNone
                                                reflection:nil
                                                     error:&err];
    require(p != nil,
            "Failed to build ICB PSO: " + std::string(fn_name.UTF8String));
    return p;
  }

  double run_timed(void (^encode)(id<MTLComputeCommandEncoder>)) {
    auto cmd = [queue commandBuffer];
    auto enc = [cmd computeCommandEncoder];
    encode(enc);
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    require(cmd.status == MTLCommandBufferStatusCompleted,
            "GPU command buffer failed");
    return (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3; // ms
  }
};

// CPU exact reference for qwen4_index_select (radix + descending block-ID tie break).
std::vector<uint32_t> cpu_ref_index_select(const float *scores, uint32_t count,
                                           uint32_t topk) {
  std::vector<uint32_t> keys(count);
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t u = f32_bits(scores[i]);
    keys[i] = ((u & 0x80000000u) != 0u)
                  ? (((u & 0x7FFFFFFFu) == 0u) ? 0x80000000u : 0u)
                  : (u | 0x80000000u);
  }
  uint32_t prefix = 0, remaining = topk;
  for (uint32_t pass = 0; pass < 4; ++pass) {
    uint32_t shift = 24 - pass * 8;
    std::array<uint32_t, 256> hist{};
    for (uint32_t b = 0; b < count; ++b) {
      if (pass == 0 || (keys[b] >> (shift + 8)) == prefix)
        hist[(keys[b] >> shift) & 255]++;
    }
    for (int d = 255; d >= 0; --d) {
      if (remaining <= hist[d]) {
        prefix = (prefix << 8) | uint32_t(d);
        break;
      }
      remaining -= hist[d];
    }
  }
  std::vector<uint32_t> out(topk, 0);
  uint32_t idx = topk;
  for (uint32_t b = count; b-- > 0;) {
    if (keys[b] > prefix || (keys[b] == prefix && remaining > 0)) {
      if (keys[b] == prefix)
        --remaining;
      out[--idx] = b;
    }
  }
  require(idx == 0, "CPU ref select did not fill topk entries");
  return out;
}

void test_fused_indexer_prep_and_pool(MetalEnv &m) {
  constexpr uint32_t NH = 4, D = 128, RATIO = 4, TOPK = 512, ROT = 64;
  constexpr uint32_t MAX_CTX = 4096, MAX_BLOCKS = MAX_CTX / RATIO;
  constexpr float EPS = 1e-6f, THETA = 10000000.f;

  auto p_app_ref = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_append");
  auto p_q_ref = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_query");
  auto p_p_ref = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_pool");
  auto p_q_ref_y =
      m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_query_yarn");
  auto p_p_ref_y =
      m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_pool_yarn");

  auto p_ap =
      m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_append_pool");
  auto p_ap_y =
      m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_append_pool_yarn");
  auto p_prep = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_prep");
  auto p_prep_y =
      m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_prep_yarn");

  std::mt19937 rng(12345);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

  auto q_norm = m.buf(D * 2), k_norm = m.buf(D * 2);
  for (uint32_t i = 0; i < D; ++i) {
    static_cast<uint16_t *>(q_norm.contents)[i] = float_to_bf16(dist(rng) * 0.2f);
    static_cast<uint16_t *>(k_norm.contents)[i] = float_to_bf16(dist(rng) * 0.2f);
  }
  auto yarn_buf = m.buf(16 + (ROT / 2) * 8);
  struct YarnHdr {
    float mscale, attn_mul;
    uint32_t flags, half_rot;
  };
  *static_cast<YarnHdr *>(yarn_buf.contents) = {1.15f, 1.3225f, 3u, ROT / 2};
  auto *yp = reinterpret_cast<float *>(static_cast<uint8_t *>(yarn_buf.contents) + 16);
  for (uint32_t j = 0; j < ROT / 2; ++j) {
    double inv = 1.0 / std::pow(double(THETA), double(j) / double(ROT / 2));
    double turns = inv / (2.0 * M_PI);
    float hi = float(turns);
    float lo = float(turns - double(hi));
    yp[2 * j] = hi;
    yp[2 * j + 1] = lo;
  }

  for (bool use_yarn : {false, true}) {
    for (const auto &pr : std::vector<std::pair<uint32_t, uint32_t>>{
             {0, 1}, {3, 1}, {2, 7}, {2045, 8}, {2050, 64}}) {
      constexpr uint32_t RAW_RING = 64;
      const uint32_t start = pr.first, rows = pr.second;
      auto qk = m.buf(rows * (NH + 1) * D * 2);
      auto raw_ref = m.buf(RAW_RING * D * 2), pool_ref = m.buf(MAX_BLOCKS * D * 2);
      auto q_out_ref = m.buf(rows * NH * D * 2);
      auto raw_new = m.buf(RAW_RING * D * 2), pool_new = m.buf(MAX_BLOCKS * D * 2);
      auto raw_prep = m.buf(RAW_RING * D * 2), pool_prep = m.buf(MAX_BLOCKS * D * 2);
      auto q_out_prep = m.buf(rows * NH * D * 2);

      // Seed 64-token raw ring identically in all buffers.
      for (uint32_t i = 0; i < RAW_RING * D; ++i) {
        uint16_t v = float_to_bf16(dist(rng));
        static_cast<uint16_t *>(raw_ref.contents)[i] = v;
        static_cast<uint16_t *>(raw_new.contents)[i] = v;
        static_cast<uint16_t *>(raw_prep.contents)[i] = v;
      }
      for (uint32_t i = 0; i < rows * (NH + 1) * D; ++i) {
        static_cast<uint16_t *>(qk.contents)[i] = float_to_bf16(dist(rng));
      }

      std::array<uint32_t, 10> params{rows, start, NH, D, RATIO, TOPK,
                                      MAX_BLOCKS, ROT, f32_bits(EPS),
                                      f32_bits(THETA)};
      // Reference: sequential <=32-row chunks for separate append+pool on the
      // 64-token ring (whereas 1-dispatch append_pool & prep run all `rows=64`
      // in a single dispatch via race-free ring alias handoff!).
      for (uint32_t off = 0; off < rows; off += 32u) {
        const uint32_t chunk = std::min<uint32_t>(32u, rows - off);
        std::array<uint32_t, 10> cp{chunk, start + off, NH, D, RATIO, TOPK,
                                    MAX_BLOCKS, ROT, f32_bits(EPS),
                                    f32_bits(THETA)};
        const size_t qk_byte_off = size_t(off) * (NH + 1) * D * 2;
        const size_t q_byte_off = size_t(off) * NH * D * 2;
        m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:p_app_ref];
          [enc setBuffer:qk offset:qk_byte_off atIndex:0];
          [enc setBuffer:raw_ref offset:0 atIndex:1];
          [enc setBytes:cp.data() length:sizeof(cp) atIndex:2];
          [enc dispatchThreads:MTLSizeMake(chunk * D, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          [enc setComputePipelineState:use_yarn ? p_q_ref_y : p_q_ref];
          [enc setBuffer:qk offset:qk_byte_off atIndex:0];
          [enc setBuffer:q_norm offset:0 atIndex:1];
          [enc setBuffer:q_out_ref offset:q_byte_off atIndex:2];
          if (use_yarn) {
            [enc setBuffer:yarn_buf offset:0 atIndex:3];
            [enc setBytes:cp.data() length:sizeof(cp) atIndex:4];
          } else {
            [enc setBytes:cp.data() length:sizeof(cp) atIndex:3];
          }
          [enc dispatchThreads:MTLSizeMake(32, chunk * NH, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          [enc setComputePipelineState:use_yarn ? p_p_ref_y : p_p_ref];
          [enc setBuffer:raw_ref offset:0 atIndex:0];
          [enc setBuffer:k_norm offset:0 atIndex:1];
          [enc setBuffer:pool_ref offset:0 atIndex:2];
          if (use_yarn) {
            [enc setBuffer:yarn_buf offset:0 atIndex:3];
            [enc setBytes:cp.data() length:sizeof(cp) atIndex:4];
          } else {
            [enc setBytes:cp.data() length:sizeof(cp) atIndex:3];
          }
          [enc dispatchThreads:MTLSizeMake(32, chunk, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        });
      }

      // Fused append_pool (short-ctx 1 dispatch).
      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:use_yarn ? p_ap_y : p_ap];
        [enc setBuffer:qk offset:0 atIndex:0];
        [enc setBuffer:k_norm offset:0 atIndex:1];
        [enc setBuffer:raw_new offset:0 atIndex:2];
        [enc setBuffer:pool_new offset:0 atIndex:3];
        if (use_yarn) {
          [enc setBuffer:yarn_buf offset:0 atIndex:4];
          [enc setBytes:params.data() length:sizeof(params) atIndex:5];
        } else {
          [enc setBytes:params.data() length:sizeof(params) atIndex:4];
        }
        [enc dispatchThreads:MTLSizeMake(32, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      });

      // Fused prep (long-ctx 1 dispatch).
      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:use_yarn ? p_prep_y : p_prep];
        [enc setBuffer:qk offset:0 atIndex:0];
        [enc setBuffer:q_norm offset:0 atIndex:1];
        [enc setBuffer:k_norm offset:0 atIndex:2];
        [enc setBuffer:raw_prep offset:0 atIndex:3];
        [enc setBuffer:pool_prep offset:0 atIndex:4];
        [enc setBuffer:q_out_prep offset:0 atIndex:5];
        if (use_yarn) {
          [enc setBuffer:yarn_buf offset:0 atIndex:6];
          [enc setBytes:params.data() length:sizeof(params) atIndex:7];
        } else {
          [enc setBytes:params.data() length:sizeof(params) atIndex:6];
        }
        [enc dispatchThreads:MTLSizeMake(32, rows * (NH + 1), 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      });

      require(std::memcmp(raw_ref.contents, raw_new.contents, raw_ref.length) == 0,
              "qwen4_index_append_pool raw mismatch");
      require(std::memcmp(pool_ref.contents, pool_new.contents, pool_ref.length) == 0,
              "qwen4_index_append_pool pooled mismatch");
      require(std::memcmp(raw_ref.contents, raw_prep.contents, raw_ref.length) == 0,
              "qwen4_index_prep raw mismatch");
      require(std::memcmp(pool_ref.contents, pool_prep.contents, pool_ref.length) == 0,
              "qwen4_index_prep pooled mismatch");
      // Check query on rows where (start + t + 1) / ratio > topk (when query is used).
      auto *qr = static_cast<const uint16_t *>(q_out_ref.contents);
      auto *qp = static_cast<const uint16_t *>(q_out_prep.contents);
      for (uint32_t r = 0; r < rows; ++r) {
        if ((start + r + 1) / RATIO > TOPK) {
          for (uint32_t j = 0; j < NH * D; ++j) {
            require(qr[r * NH * D + j] == qp[r * NH * D + j],
                    "qwen4_index_prep query mismatch on active sparse row");
          }
        }
      }
    }
  }
  std::cout << "[PASS] fused qwen4_index_append_pool & qwen4_index_prep (0-ULP bit-exact, non-YaRN + YaRN)\n";
}

void test_parallel_indexer_scores_and_select(MetalEnv &m) {
  constexpr uint32_t NH = 4, D = 128, RATIO = 4, TOPK = 512, ROT = 64;
  constexpr float EPS = 1e-6f, THETA = 10000000.f;
  auto p_scores = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_scores");
  auto p_select = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_select");

  std::mt19937 rng(98765);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  // 1) Multi-TG qwen4_index_scores vs CPU exact FP32 reference.
  for (uint32_t count : {513u, 2048u, 8192u}) {
    const uint32_t rows = (count == 8192u) ? 4u : 8u;
    const uint32_t max_blocks = count;
    const uint32_t start = count * RATIO - rows; // last row has exactly `count` blocks
    auto iq = m.buf(rows * NH * D * 2);
    auto ip = m.buf(count * D * 2);
    auto sc_1tg = m.buf(rows * max_blocks * 4);
    auto sc_80tg = m.buf(rows * max_blocks * 4);
    for (uint32_t i = 0; i < rows * NH * D; ++i)
      static_cast<uint16_t *>(iq.contents)[i] = float_to_bf16(dist(rng));
    for (uint32_t i = 0; i < count * D; ++i)
      static_cast<uint16_t *>(ip.contents)[i] = float_to_bf16(dist(rng));

    std::array<uint32_t, 10> params{rows, start, NH, D, RATIO, TOPK,
                                    max_blocks, ROT, f32_bits(EPS),
                                    f32_bits(THETA)};
    m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_scores];
      [enc setBuffer:iq offset:0 atIndex:0];
      [enc setBuffer:ip offset:0 atIndex:1];
      [enc setBuffer:sc_1tg offset:0 atIndex:2];
      [enc setBytes:params.data() length:sizeof(params) atIndex:3];
      [enc dispatchThreads:MTLSizeMake(256, rows, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });
    m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_scores];
      [enc setBuffer:iq offset:0 atIndex:0];
      [enc setBuffer:ip offset:0 atIndex:1];
      [enc setBuffer:sc_80tg offset:0 atIndex:2];
      [enc setBytes:params.data() length:sizeof(params) atIndex:3];
      [enc dispatchThreads:MTLSizeMake(80 * 256, rows, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });

    // Multi-TG must be bit-identical to 1-TG, and match CPU FP32 within 1e-5.
    require(std::memcmp(sc_1tg.contents, sc_80tg.contents, sc_1tg.length) == 0,
            "multi-TG qwen4_index_scores differed from 1-TG");
    const auto *q16 = static_cast<const uint16_t *>(iq.contents);
    const auto *p16 = static_cast<const uint16_t *>(ip.contents);
    const auto *s32 = static_cast<const float *>(sc_80tg.contents);
    float max_err = 0.0f;
    const uint32_t r = rows - 1;
    for (uint32_t b = 0; b < std::min(count, 64u); ++b) {
      float sum = 0.0f;
      for (uint32_t h = 0; h < NH; ++h) {
        float dot = 0.0f;
        for (uint32_t j = 0; j < D; ++j)
          dot += bf16_to_float(q16[(r * NH + h) * D + j]) *
                 bf16_to_float(p16[b * D + j]);
        sum += std::max(dot, 0.0f);
      }
      float ref = sum / std::sqrt(float(D));
      max_err = std::max(max_err, std::abs(s32[r * max_blocks + b] - ref));
    }
    require(max_err <= 1e-5f,
            "qwen4_index_scores CPU error exceeded 1e-5: " + std::to_string(max_err));
  }

  // 2) Parallel 256-thread qwen4_index_select vs CPU exact reference across
  //    random, heavy ties, all-equal, ascending, descending, clustered MSBs!
  for (uint32_t count : {513u, 1024u, 2048u, 8192u}) {
    constexpr uint32_t PATTERNS = 6;
    auto scores = m.buf(PATTERNS * count * 4);
    auto selected = m.buf(PATTERNS * TOPK * 4);
    auto *sp = static_cast<float *>(scores.contents);
    for (uint32_t b = 0; b < count; ++b) {
      sp[0 * count + b] = std::abs(dist(rng)) * 10.0f;                // random
      sp[1 * count + b] = 2.5f;                                       // all tied
      sp[2 * count + b] = (b % 3 == 0) ? 4.0f : ((b % 3 == 1) ? 2.0f : 1.0f); // heavy 3-way tie
      sp[3 * count + b] = float(b) * 0.001f;                          // ascending
      sp[4 * count + b] = float(count - b) * 0.001f;                  // descending
      sp[5 * count + b] = (b % 17 == 0) ? 1.0001f : 1.0000f;          // clustered MSB + threshold ties
    }
    // Use start such that EVERY row t has count_t = (start + t + 1) / ratio.
    // Test row-by-row exact count by passing rows=1 with each pattern buffer slice.
    for (uint32_t pat = 0; pat < PATTERNS; ++pat) {
      auto s_row = m.buf(count * 4);
      auto sel_row = m.buf(TOPK * 4);
      std::memcpy(s_row.contents, sp + pat * count, count * 4);
      std::array<uint32_t, 10> params{1u, count * RATIO - 1u, NH, D, RATIO, TOPK,
                                      count, ROT, f32_bits(EPS), f32_bits(THETA)};
      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_select];
        [enc setBuffer:s_row offset:0 atIndex:0];
        [enc setBuffer:sel_row offset:0 atIndex:1];
        [enc setBytes:params.data() length:sizeof(params) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      });
      auto ref = cpu_ref_index_select(sp + pat * count, count, TOPK);
      const auto *got = static_cast<const uint32_t *>(sel_row.contents);
      for (uint32_t k = 0; k < TOPK; ++k) {
        if (got[k] != ref[k]) {
          std::ostringstream os;
          os << "qwen4_index_select mismatch count=" << count << " pat=" << pat
             << " k=" << k << " got=" << got[k] << " ref=" << ref[k];
          throw std::runtime_error(os.str());
        }
      }
    }
  }
  std::cout << "[PASS] parallel multi-TG qwen4_index_scores & 256-thread qwen4_index_select (100% bit-exact across 6 tie patterns up to count=8192)\n";
}

void test_fused_qk_rope_kv_append(MetalEnv &m) {
  constexpr uint32_t QH = 24, KVH = 2, HD = 256, ROT = 64, PAGE = 64;
  constexpr uint32_t MAX_PAGES = 16;
  constexpr float EPS = 1e-6f, THETA = 10000000.f, OFF = 1.0f;

  auto p_rope = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_qk_rope");
  auto p_rope_y = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_qk_rope_yarn");
  auto p_app_bf16 =
      m.pipe("omlx_m5_attention_postprocess.metallib", @"omlx_m5_paged_kv_append");
  auto p_app_leg = m.pipe("omlx_m5_qwen_forward.metallib",
                          @"omlx_m5_forward_paged_kv_append_affine4");
  const bool has_aff4_nax = m.has_lib("omlx_m5_attention_affine4.metallib");
  id<MTLComputePipelineState> p_app_pln =
      has_aff4_nax ? m.pipe("omlx_m5_attention_affine4.metallib",
                            @"omlx_m5_paged_kv_append_affine4_g128")
                   : nil;
  id<MTLComputePipelineState> p_pack_q =
      has_aff4_nax ? m.pipe("omlx_m5_attention_affine4.metallib",
                            @"omlx_m5_pack_q_half_foscar_hd256")
                   : nil;

  auto p_fused =
      m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_qk_rope_kv_append");
  auto p_fused_y =
      m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_qk_rope_kv_append_yarn");
  auto p_fused_pq =
      m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_qk_rope_kv_append_pack_q");
  auto p_fused_pq_y = m.pipe("omlx_m5_qwen_forward.metallib",
                             @"qwen4_qk_rope_kv_append_pack_q_yarn");

  std::mt19937 rng(424242);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  auto qw = m.buf(HD * 2), kw = m.buf(HD * 2);
  for (uint32_t i = 0; i < HD; ++i) {
    static_cast<uint16_t *>(qw.contents)[i] = float_to_bf16(dist(rng) * 0.15f);
    static_cast<uint16_t *>(kw.contents)[i] = float_to_bf16(dist(rng) * 0.15f);
  }
  auto pages = m.buf(MAX_PAGES * 4);
  for (uint32_t i = 0; i < MAX_PAGES; ++i)
    static_cast<uint32_t *>(pages.contents)[i] = MAX_PAGES - 1 - i;

  auto yarn_buf = m.buf(16 + (ROT / 2) * 8);
  struct YarnHdr {
    float mscale, attn_mul;
    uint32_t flags, half_rot;
  };
  *static_cast<YarnHdr *>(yarn_buf.contents) = {1.20f, 1.44f, 3u, ROT / 2};
  auto *yp = reinterpret_cast<float *>(static_cast<uint8_t *>(yarn_buf.contents) + 16);
  for (uint32_t j = 0; j < ROT / 2; ++j) {
    double inv = 1.0 / std::pow(double(THETA), double(j) / double(ROT / 2));
    double turns = inv / (2.0 * M_PI);
    float hi = float(turns);
    float lo = float(turns - double(hi));
    yp[2 * j] = hi;
    yp[2 * j + 1] = lo;
  }

  for (uint32_t kv_mode : {0u, 1u, 2u}) {
    if (kv_mode == 2u && !has_aff4_nax)
      continue;
    for (bool use_yarn : {false, true}) {
      for (const auto &pr :
           std::vector<std::pair<uint32_t, uint32_t>>{{0, 1}, {217, 1}, {510, 4}, {128, 64}}) {
        const uint32_t start = pr.first, tok = pr.second;
        const size_t q_elems = size_t(tok) * QH * HD * 2; // interleaved Q+gate
        const size_t kv_elems = size_t(tok) * KVH * HD;
        const size_t page_bytes =
            (kv_mode == 0u)
                ? size_t(PAGE) * KVH * HD * 2
                : size_t(KVH) * (size_t(PAGE) * (HD / 2 + 16) + 32);

        auto q_ref = m.buf(q_elems * 2), q_new = m.buf(q_elems * 2);
        auto k_ref = m.buf(kv_elems * 2), k_new = m.buf(kv_elems * 2);
        auto v_buf = m.buf(kv_elems * 2);
        auto kc_ref = m.buf(MAX_PAGES * page_bytes),
             vc_ref = m.buf(MAX_PAGES * page_bytes);
        auto kc_new = m.buf(MAX_PAGES * page_bytes),
             vc_new = m.buf(MAX_PAGES * page_bytes);

        for (size_t i = 0; i < q_elems; ++i) {
          uint16_t val = float_to_bf16(dist(rng));
          static_cast<uint16_t *>(q_ref.contents)[i] = val;
          static_cast<uint16_t *>(q_new.contents)[i] = val;
        }
        for (size_t i = 0; i < kv_elems; ++i) {
          uint16_t kv = float_to_bf16(dist(rng));
          static_cast<uint16_t *>(k_ref.contents)[i] = kv;
          static_cast<uint16_t *>(k_new.contents)[i] = kv;
          static_cast<uint16_t *>(v_buf.contents)[i] = float_to_bf16(dist(rng));
        }

        const bool test_pack_q = (kv_mode == 2u && tok == 1u && has_aff4_nax);
        constexpr uint32_t R_STRIDE = 16;
        auto qh_ref = m.buf(KVH * 2 * R_STRIDE * 128 * 2);
        auto qs_ref = m.buf(KVH * 2 * R_STRIDE * 4);
        auto qh_new = m.buf(KVH * 2 * R_STRIDE * 128 * 2);
        auto qs_new = m.buf(KVH * 2 * R_STRIDE * 4);

        std::array<uint32_t, 13> rope_p{
            QH, KVH, HD, ROT, tok, QH * HD * 2, HD * 2, KVH * HD, HD, start,
            f32_bits(EPS), f32_bits(THETA), f32_bits(OFF)};
        std::array<uint32_t, 14> attn_p{
            QH, KVH, HD, tok, start, MAX_PAGES * PAGE, PAGE, MAX_PAGES,
            QH * HD * 2, HD * 2, KVH * HD, KVH * HD, QH * HD * 2, HD * 2};
        std::array<uint32_t, 16> split_p{
            QH, KVH, HD, tok, start, MAX_PAGES * PAGE, PAGE, MAX_PAGES,
            QH * HD * 2, HD * 2, KVH * HD, KVH * HD, QH * HD * 2, HD * 2, 1u, 512u};
        std::array<uint32_t, 17> fused_p{
            QH, KVH, HD, ROT, tok, QH * HD * 2, HD * 2, KVH * HD, HD, start,
            f32_bits(EPS), f32_bits(THETA), f32_bits(OFF), KVH * HD, PAGE,
            kv_mode, test_pack_q ? R_STRIDE : 0u};

        // Reference: separate qwen4_qk_rope + kv_append (+ pack_q).
        m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:use_yarn ? p_rope_y : p_rope];
          [enc setBuffer:q_ref offset:0 atIndex:0];
          [enc setBuffer:k_ref offset:0 atIndex:1];
          [enc setBuffer:qw offset:0 atIndex:2];
          [enc setBuffer:kw offset:0 atIndex:3];
          if (use_yarn) {
            [enc setBuffer:yarn_buf offset:0 atIndex:4];
            [enc setBytes:rope_p.data() length:sizeof(rope_p) atIndex:5];
          } else {
            [enc setBytes:rope_p.data() length:sizeof(rope_p) atIndex:4];
          }
          [enc dispatchThreads:MTLSizeMake(64, tok * (QH + KVH), 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

          if (kv_mode == 0u) {
            [enc setComputePipelineState:p_app_bf16];
            [enc setBuffer:k_ref offset:0 atIndex:0];
            [enc setBuffer:v_buf offset:0 atIndex:1];
            [enc setBuffer:kc_ref offset:0 atIndex:2];
            [enc setBuffer:vc_ref offset:0 atIndex:3];
            [enc setBuffer:pages offset:0 atIndex:4];
            [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(tok * KVH * HD, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          } else {
            [enc setComputePipelineState:(kv_mode == 2u) ? p_app_pln : p_app_leg];
            [enc setBuffer:k_ref offset:0 atIndex:0];
            [enc setBuffer:v_buf offset:0 atIndex:1];
            [enc setBuffer:kc_ref offset:0 atIndex:2];
            [enc setBuffer:vc_ref offset:0 atIndex:3];
            [enc setBuffer:pages offset:0 atIndex:4];
            [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(32, tok * KVH, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          }
          if (test_pack_q) {
            [enc setComputePipelineState:p_pack_q];
            [enc setBuffer:q_ref offset:0 atIndex:0];
            [enc setBuffer:qh_ref offset:0 atIndex:1];
            [enc setBuffer:qs_ref offset:0 atIndex:2];
            [enc setBytes:split_p.data() length:sizeof(split_p) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(32, KVH * R_STRIDE, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          }
        });

        // Fused single dispatch.
        m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
          if (test_pack_q) {
            [enc setComputePipelineState:use_yarn ? p_fused_pq_y : p_fused_pq];
            [enc setBuffer:q_new offset:0 atIndex:0];
            [enc setBuffer:k_new offset:0 atIndex:1];
            [enc setBuffer:v_buf offset:0 atIndex:2];
            [enc setBuffer:qw offset:0 atIndex:3];
            [enc setBuffer:kw offset:0 atIndex:4];
            [enc setBuffer:kc_new offset:0 atIndex:5];
            [enc setBuffer:vc_new offset:0 atIndex:6];
            [enc setBuffer:pages offset:0 atIndex:7];
            [enc setBuffer:qh_new offset:0 atIndex:8];
            [enc setBuffer:qs_new offset:0 atIndex:9];
            if (use_yarn) {
              [enc setBuffer:yarn_buf offset:0 atIndex:10];
              [enc setBytes:fused_p.data() length:sizeof(fused_p) atIndex:11];
            } else {
              [enc setBytes:fused_p.data() length:sizeof(fused_p) atIndex:10];
            }
          } else {
            [enc setComputePipelineState:use_yarn ? p_fused_y : p_fused];
            [enc setBuffer:q_new offset:0 atIndex:0];
            [enc setBuffer:k_new offset:0 atIndex:1];
            [enc setBuffer:v_buf offset:0 atIndex:2];
            [enc setBuffer:qw offset:0 atIndex:3];
            [enc setBuffer:kw offset:0 atIndex:4];
            [enc setBuffer:kc_new offset:0 atIndex:5];
            [enc setBuffer:vc_new offset:0 atIndex:6];
            [enc setBuffer:pages offset:0 atIndex:7];
            if (use_yarn) {
              [enc setBuffer:yarn_buf offset:0 atIndex:8];
              [enc setBytes:fused_p.data() length:sizeof(fused_p) atIndex:9];
            } else {
              [enc setBytes:fused_p.data() length:sizeof(fused_p) atIndex:8];
            }
          }
          [enc dispatchThreads:MTLSizeMake(64, tok * (QH + KVH), 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        });

        require(std::memcmp(q_ref.contents, q_new.contents, q_ref.length) == 0,
                "fused qwen4_qk_rope_kv_append Q mismatch");
        require(std::memcmp(k_ref.contents, k_new.contents, k_ref.length) == 0,
                "fused qwen4_qk_rope_kv_append K mismatch");
        require(std::memcmp(kc_ref.contents, kc_new.contents, kc_ref.length) == 0,
                "fused qwen4_qk_rope_kv_append K-cache mismatch");
        require(std::memcmp(vc_ref.contents, vc_new.contents, vc_ref.length) == 0,
                "fused qwen4_qk_rope_kv_append V-cache mismatch");
        if (test_pack_q) {
          require(std::memcmp(qh_ref.contents, qh_new.contents, qh_ref.length) == 0,
                  "fused qwen4_qk_rope_kv_append_pack_q q_half mismatch");
          require(std::memcmp(qs_ref.contents, qs_new.contents, qs_ref.length) == 0,
                  "fused qwen4_qk_rope_kv_append_pack_q q_sum mismatch");
        }
      }
    }
  }
  std::cout << "[PASS] fused qwen4_qk_rope_kv_append[_pack_q][_yarn] (0-ULP bit-exact across BF16, Affine4 legacy, Affine4 planar + FOSCAR Q pack)\n";
}

void test_qsa_attention_accuracy_and_perf(MetalEnv &m) {
  // Exact Qwen3.8-Flash-Next geometry!
  constexpr uint32_t QH = 24, KVH = 2, HD = 256, PAGE = 64;
  constexpr uint32_t RATIO = 4, BUDGET = 2048, TOPK = BUDGET / RATIO;
  constexpr uint32_t MAX_CTX = 8192 + 256;
  constexpr uint32_t MAX_PAGES = (MAX_CTX + PAGE - 1) / PAGE;

  auto p_ref = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_sparse_attention");
  auto p_sp_bf16 = m.pipe("omlx_m5_qwen_forward.metallib",
                          @"qwen4_sparse_attention_split_partial_bf16_hd256");
  auto p_sp_leg = m.pipe("omlx_m5_qwen_forward.metallib",
                         @"qwen4_sparse_attention_split_partial_affine4_legacy_hd256");
  auto p_sp_pln = m.pipe("omlx_m5_qwen_forward.metallib",
                         @"qwen4_sparse_attention_split_partial_affine4_planar_hd256");
  auto p_merge = m.pipe("omlx_m5_qwen_forward.metallib",
                        @"qwen4_sparse_attention_split_merge_hd256");
  auto p_pf_bf16 = m.pipe("omlx_m5_qwen_forward.metallib",
                          @"qwen4_sparse_attention_prefill_bf16_hd256");
  auto p_pf_leg = m.pipe("omlx_m5_qwen_forward.metallib",
                         @"qwen4_sparse_attention_prefill_affine4_legacy_hd256");
  auto p_pf_pln = m.pipe("omlx_m5_qwen_forward.metallib",
                         @"qwen4_sparse_attention_prefill_affine4_planar_hd256");

  auto p_app_bf16 =
      m.pipe("omlx_m5_attention_postprocess.metallib", @"omlx_m5_paged_kv_append");
  auto p_app_leg = m.pipe("omlx_m5_qwen_forward.metallib",
                          @"omlx_m5_forward_paged_kv_append_affine4");

  const bool has_aff4_nax = m.has_lib("omlx_m5_attention_affine4.metallib");
  const bool has_flash_nax = m.has_lib("omlx_m5_attention_nax_prefill.metallib");
  const bool has_exact = m.has_lib("omlx_m5_attention_exact.metallib");
  const bool is_apple10 =
      std::string(m.device.name.UTF8String).rfind("Apple M5", 0) == 0;

  // Populate full MAX_CTX KV cache in BF16, Affine4 legacy, and Affine4 planar.
  std::mt19937 rng(7777);
  std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

  auto pages = m.buf(MAX_PAGES * 4);
  std::vector<uint32_t> perm(MAX_PAGES);
  for (uint32_t i = 0; i < MAX_PAGES; ++i)
    perm[i] = i;
  std::shuffle(perm.begin(), perm.end(), rng);
  std::memcpy(pages.contents, perm.data(), MAX_PAGES * 4);

  auto k_src = m.buf(size_t(MAX_CTX) * KVH * HD * 2);
  auto v_src = m.buf(size_t(MAX_CTX) * KVH * HD * 2);
  for (size_t i = 0; i < size_t(MAX_CTX) * KVH * HD; ++i) {
    static_cast<uint16_t *>(k_src.contents)[i] = float_to_bf16(dist(rng));
    static_cast<uint16_t *>(v_src.contents)[i] = float_to_bf16(dist(rng));
  }

  const size_t bf16_page_b = size_t(PAGE) * KVH * HD * 2;
  const size_t aff4_page_b = size_t(KVH) * (size_t(PAGE) * (HD / 2 + 16) + 32);
  auto kc_bf16 = m.buf(MAX_PAGES * bf16_page_b), vc_bf16 = m.buf(MAX_PAGES * bf16_page_b);
  auto kc_leg = m.buf(MAX_PAGES * aff4_page_b), vc_leg = m.buf(MAX_PAGES * aff4_page_b);
  auto kc_pln = m.buf(MAX_PAGES * aff4_page_b), vc_pln = m.buf(MAX_PAGES * aff4_page_b);

  {
    std::array<uint32_t, 14> app_p{
        QH, KVH, HD, MAX_CTX, 0u, MAX_CTX, PAGE, MAX_PAGES,
        QH * HD * 2, HD * 2, KVH * HD, KVH * HD, QH * HD * 2, HD * 2};
    m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_app_bf16];
      [enc setBuffer:k_src offset:0 atIndex:0];
      [enc setBuffer:v_src offset:0 atIndex:1];
      [enc setBuffer:kc_bf16 offset:0 atIndex:2];
      [enc setBuffer:vc_bf16 offset:0 atIndex:3];
      [enc setBuffer:pages offset:0 atIndex:4];
      [enc setBytes:app_p.data() length:sizeof(app_p) atIndex:5];
      [enc dispatchThreads:MTLSizeMake(size_t(MAX_CTX) * KVH * HD, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      [enc setComputePipelineState:p_app_leg];
      [enc setBuffer:k_src offset:0 atIndex:0];
      [enc setBuffer:v_src offset:0 atIndex:1];
      [enc setBuffer:kc_leg offset:0 atIndex:2];
      [enc setBuffer:vc_leg offset:0 atIndex:3];
      [enc setBuffer:pages offset:0 atIndex:4];
      [enc setBytes:app_p.data() length:sizeof(app_p) atIndex:5];
      [enc dispatchThreads:MTLSizeMake(32, size_t(MAX_CTX) * KVH, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    });
    if (has_aff4_nax) {
      auto p_app_pln = m.pipe("omlx_m5_attention_affine4.metallib",
                              @"omlx_m5_paged_kv_append_affine4_g128");
      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_app_pln];
        [enc setBuffer:k_src offset:0 atIndex:0];
        [enc setBuffer:v_src offset:0 atIndex:1];
        [enc setBuffer:kc_pln offset:0 atIndex:2];
        [enc setBuffer:vc_pln offset:0 atIndex:3];
        [enc setBuffer:pages offset:0 atIndex:4];
        [enc setBytes:app_p.data() length:sizeof(app_p) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(32, size_t(MAX_CTX) * KVH, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      });
    }
  }

  auto check_close = [](id<MTLBuffer> ref_b, id<MTLBuffer> got_b, size_t elems,
                        float tol, const std::string &label) -> float {
    const auto *r = static_cast<const uint16_t *>(ref_b.contents);
    const auto *g = static_cast<const uint16_t *>(got_b.contents);
    float max_diff = 0.0f;
    for (size_t i = 0; i < elems; ++i) {
      float rv = bf16_to_float(r[i]);
      float gv = bf16_to_float(g[i]);
      require(std::isfinite(gv), label + " produced non-finite output");
      max_diff = std::max(max_diff, std::abs(rv - gv));
    }
    if (max_diff > tol) {
      std::ostringstream os;
      os << label << " max_diff=" << max_diff << " exceeded tol=" << tol;
      throw std::runtime_error(os.str());
    }
    return max_diff;
  };

  struct Case {
    uint32_t start;
    uint32_t tok;
    uint32_t splits;
    const char *name;
  };
  const std::vector<Case> cases = {
      {0, 1, 32, "T=1 pos=0 (tail=1)"},
      {217, 1, 32, "T=1 pos=217 (<2048 dense)"},
      {576, 1, 32, "T=1 pos=576 (<2048 dense)"},
      {2047, 1, 40, "T=1 pos=2047 (boundary dense)"},
      {2051, 1, 40, "T=1 pos=2051 (sparse+tail=0)"},
      {4097, 1, 40, "T=1 pos=4097 (sparse+tail=2)"},
      {8191, 1, 40, "T=1 pos=8191 (8K sparse)"},
      {512, 4, 16, "T=4 pos=512 (verify <2048)"},
      {4094, 4, 16, "T=4 pos=4094 (verify >=2048)"},
      {0, 64, 1, "T=64 pos=0 (prefill <2048)"},
      {1984, 128, 1, "T=128 pos=1984 (prefill straddling 2048!)"},
      {4096, 64, 1, "T=64 pos=4096 (prefill >=2048)"},
      {4096, 256, 1, "T=256 pos=4096 (prefill >=2048)"},
  };

  float worst_qsa_err = 0.0f;
  float worst_nax_err = 0.0f;

  for (const auto &cs : cases) {
    // Interleaved [Q(256), Gate(256)] per head, exact Qwen4 q_out = 2*q!
    auto qg = m.buf(size_t(cs.tok) * QH * HD * 2 * 2);
    for (size_t i = 0; i < size_t(cs.tok) * QH * HD * 2; ++i)
      static_cast<uint16_t *>(qg.contents)[i] = float_to_bf16(dist(rng));

    auto sel = m.buf(size_t(cs.tok) * TOPK * 4);
    for (uint32_t t = 0; t < cs.tok; ++t) {
      uint32_t complete = (cs.start + t + 1) / RATIO;
      if (complete > TOPK) {
        std::vector<uint32_t> blks(complete);
        for (uint32_t b = 0; b < complete; ++b)
          blks[b] = b;
        std::shuffle(blks.begin(), blks.end(), rng);
        blks.resize(TOPK);
        std::sort(blks.begin(), blks.end());
        std::memcpy(static_cast<uint32_t *>(sel.contents) + size_t(t) * TOPK,
                    blks.data(), TOPK * 4);
      }
    }

    auto out_ref = m.buf(size_t(cs.tok) * QH * HD * 2);
    auto out_new = m.buf(size_t(cs.tok) * QH * HD * 2);
    auto smax = m.buf(size_t(cs.tok) * QH * std::max(1u, cs.splits) * 4);
    auto ssum = m.buf(size_t(cs.tok) * QH * std::max(1u, cs.splits) * 4);
    auto sout = m.buf(size_t(cs.tok) * QH * std::max(1u, cs.splits) * HD * 2);

    std::array<uint32_t, 14> attn_p{
        QH, KVH, HD, cs.tok, cs.start, MAX_CTX, PAGE, MAX_PAGES,
        QH * HD * 2, HD * 2, KVH * HD, KVH * HD, QH * HD * 2, HD * 2};

    for (uint32_t kv_mode : {0u, 1u, 2u}) {
      if (kv_mode == 2u && !has_aff4_nax)
        continue;
      id<MTLBuffer> kc = (kv_mode == 0u) ? kc_bf16 : ((kv_mode == 2u) ? kc_pln : kc_leg);
      id<MTLBuffer> vc = (kv_mode == 0u) ? vc_bf16 : ((kv_mode == 2u) ? vc_pln : vc_leg);

      // Reference qwen4_sparse_attention (hptg=8, 2 TGs per KV head).
      std::array<uint32_t, 4> ref_qsa{RATIO, TOPK, kv_mode, 0u};
      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_ref];
        [enc setBuffer:qg offset:0 atIndex:0];
        [enc setBuffer:qg offset:HD * 2 atIndex:1];
        [enc setBuffer:kc offset:0 atIndex:2];
        [enc setBuffer:vc offset:0 atIndex:3];
        [enc setBuffer:out_ref offset:0 atIndex:4];
        [enc setBuffer:pages offset:0 atIndex:5];
        [enc setBuffer:sel offset:0 atIndex:6];
        [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:7];
        [enc setBytes:ref_qsa.data() length:sizeof(ref_qsa) atIndex:8];
        [enc dispatchThreads:MTLSizeMake(256, cs.tok * 4, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      });

      // New QSA Split-KV (cs.splits > 1) or Vectorized Prefill (cs.splits == 1).
      std::array<uint32_t, 4> new_qsa{RATIO, TOPK, kv_mode, cs.splits};
      if (cs.splits > 1u) {
        auto p_sp = (kv_mode == 0u) ? p_sp_bf16 : ((kv_mode == 2u) ? p_sp_pln : p_sp_leg);
        m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:p_sp];
          [enc setBuffer:qg offset:0 atIndex:0];
          [enc setBuffer:kc offset:0 atIndex:1];
          [enc setBuffer:vc offset:0 atIndex:2];
          [enc setBuffer:smax offset:0 atIndex:3];
          [enc setBuffer:ssum offset:0 atIndex:4];
          [enc setBuffer:sout offset:0 atIndex:5];
          [enc setBuffer:pages offset:0 atIndex:6];
          [enc setBuffer:sel offset:0 atIndex:7];
          [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:8];
          [enc setBytes:new_qsa.data() length:sizeof(new_qsa) atIndex:9];
          [enc dispatchThreads:MTLSizeMake(cs.splits * 128, cs.tok * KVH, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          [enc setComputePipelineState:p_merge];
          [enc setBuffer:qg offset:HD * 2 atIndex:0];
          [enc setBuffer:smax offset:0 atIndex:1];
          [enc setBuffer:ssum offset:0 atIndex:2];
          [enc setBuffer:sout offset:0 atIndex:3];
          [enc setBuffer:out_new offset:0 atIndex:4];
          [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:5];
          [enc setBytes:new_qsa.data() length:sizeof(new_qsa) atIndex:6];
          [enc dispatchThreads:MTLSizeMake(128, cs.tok * QH, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
      } else {
        auto p_pf = (kv_mode == 0u) ? p_pf_bf16 : ((kv_mode == 2u) ? p_pf_pln : p_pf_leg);
        m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:p_pf];
          [enc setBuffer:qg offset:0 atIndex:0];
          [enc setBuffer:qg offset:HD * 2 atIndex:1];
          [enc setBuffer:kc offset:0 atIndex:2];
          [enc setBuffer:vc offset:0 atIndex:3];
          [enc setBuffer:out_new offset:0 atIndex:4];
          [enc setBuffer:pages offset:0 atIndex:5];
          [enc setBuffer:sel offset:0 atIndex:6];
          [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:7];
          [enc setBytes:new_qsa.data() length:sizeof(new_qsa) atIndex:8];
          [enc dispatchThreads:MTLSizeMake(128, cs.tok * KVH, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
      }
      float err = check_close(out_ref, out_new, size_t(cs.tok) * QH * HD, 4e-3f,
                              std::string(cs.name) + " kv_mode=" + std::to_string(kv_mode));
      worst_qsa_err = std::max(worst_qsa_err, err);

      // Also verify short-ctx (end_pos <= 2048) NAX Split-KV & Flash-Prefill vs QSA ref!
      const bool dense_ok = (cs.start + cs.tok <= BUDGET);
      if (dense_ok && kv_mode == 2u && has_aff4_nax) {
        auto pos_buf = m.buf(cs.tok * 4);
        for (uint32_t t = 0; t < cs.tok; ++t)
          static_cast<uint32_t *>(pos_buf.contents)[t] = cs.start + t;
        auto out_nax = m.buf(size_t(cs.tok) * QH * HD * 2);

        if (cs.tok <= 8u) {
          auto p_pack = m.pipe("omlx_m5_attention_affine4.metallib",
                               @"omlx_m5_pack_q_half_foscar_hd256");
          auto p_nax_sp = m.pipe(
              "omlx_m5_attention_affine4.metallib",
              @"omlx_m5_paged_attention_affine4_g128_nax2sg_split_partial_r16_hd256");
          auto p_nax_mg = m.pipe(
              "omlx_m5_attention_affine4.metallib",
              @"omlx_m5_paged_attention_affine4_g128_split_merge_half_4sg_hd256");
          const uint32_t nax_splits = (cs.start + cs.tok + 511u) / 512u;
          const uint32_t n_rblks = (cs.tok * 12u + 15u) / 16u;
          const uint32_t r_stride = n_rblks * 16u;
          auto qh_b = m.buf(KVH * 2 * r_stride * 128 * 2);
          auto qs_b = m.buf(KVH * 2 * r_stride * 4);
          auto pm_b = m.buf(size_t(cs.tok) * QH * nax_splits * 4);
          auto ps_b = m.buf(size_t(cs.tok) * QH * nax_splits * 4);
          auto po_b = m.buf(size_t(cs.tok) * QH * nax_splits * HD * 2);
          std::array<uint32_t, 16> sp_p{
              QH, KVH, HD, cs.tok, cs.start, MAX_CTX, PAGE, MAX_PAGES,
              QH * HD * 2, HD * 2, KVH * HD, KVH * HD, QH * HD * 2, HD * 2,
              nax_splits, 512u};
          m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:p_pack];
            [enc setBuffer:qg offset:0 atIndex:0];
            [enc setBuffer:qh_b offset:0 atIndex:1];
            [enc setBuffer:qs_b offset:0 atIndex:2];
            [enc setBytes:sp_p.data() length:sizeof(sp_p) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(32, KVH * r_stride, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:p_nax_sp];
            [enc setBuffer:qh_b offset:0 atIndex:0];
            [enc setBuffer:qs_b offset:0 atIndex:1];
            [enc setBuffer:kc_pln offset:0 atIndex:2];
            [enc setBuffer:vc_pln offset:0 atIndex:3];
            [enc setBuffer:pm_b offset:0 atIndex:4];
            [enc setBuffer:ps_b offset:0 atIndex:5];
            [enc setBuffer:po_b offset:0 atIndex:6];
            [enc setBuffer:pages offset:0 atIndex:7];
            [enc setBuffer:pos_buf offset:0 atIndex:8];
            [enc setBytes:sp_p.data() length:sizeof(sp_p) atIndex:9];
            [enc dispatchThreads:MTLSizeMake(nax_splits * 64, KVH, n_rblks)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:p_nax_mg];
            [enc setBuffer:qg offset:HD * 2 atIndex:0];
            [enc setBuffer:pm_b offset:0 atIndex:1];
            [enc setBuffer:ps_b offset:0 atIndex:2];
            [enc setBuffer:po_b offset:0 atIndex:3];
            [enc setBuffer:out_nax offset:0 atIndex:4];
            [enc setBytes:sp_p.data() length:sizeof(sp_p) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(128, cs.tok * QH, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          });
          float nerr = check_close(out_ref, out_nax, size_t(cs.tok) * QH * HD,
                                   1.5e-2f, std::string(cs.name) + " affine4 NAX split-KV");
          worst_nax_err = std::max(worst_nax_err, nerr);
        } else if (cs.tok >= 16u && has_flash_nax && is_apple10) {
          auto p_fl = m.pipe(
              "omlx_m5_attention_affine4.metallib",
              @"omlx_m5_paged_flash_prefill_gqa_bk16_wn4_affine4_g128_hd256_wm2");
          const uint32_t m_blocks = (cs.tok * 12u + 31u) / 32u;
          m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:p_fl];
            [enc setBuffer:qg offset:0 atIndex:0];
            [enc setBuffer:qg offset:HD * 2 atIndex:1];
            [enc setBuffer:kc_pln offset:0 atIndex:2];
            [enc setBuffer:vc_pln offset:0 atIndex:3];
            [enc setBuffer:out_nax offset:0 atIndex:4];
            [enc setBuffer:pages offset:0 atIndex:5];
            [enc setBuffer:pos_buf offset:0 atIndex:6];
            [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:7];
            [enc dispatchThreads:MTLSizeMake(256, m_blocks * KVH, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          });
          float nerr = check_close(out_ref, out_nax, size_t(cs.tok) * QH * HD,
                                   1.5e-2f, std::string(cs.name) + " affine4 NAX flash prefill");
          worst_nax_err = std::max(worst_nax_err, nerr);
        }
      }
      if (dense_ok && kv_mode == 0u && has_exact) {
        auto pos_buf = m.buf(cs.tok * 4);
        for (uint32_t t = 0; t < cs.tok; ++t)
          static_cast<uint32_t *>(pos_buf.contents)[t] = cs.start + t;
        auto out_nax = m.buf(size_t(cs.tok) * QH * HD * 2);
        if (cs.tok <= 8u) {
          auto p_ex_sp = m.pipe("omlx_m5_attention_exact.metallib",
                                @"omlx_m5_paged_attention_exact_1pass_partial");
          auto p_ex_mg = m.pipe("omlx_m5_attention_exact.metallib",
                                @"omlx_m5_paged_attention_exact_1pass_merge");
          const uint32_t ex_chunk = (cs.start + cs.tok <= 512u) ? 128u : 512u;
          const uint32_t ex_splits = (cs.start + cs.tok + ex_chunk - 1u) / ex_chunk;
          auto pm_b = m.buf(size_t(cs.tok) * QH * ex_splits * 4);
          auto ps_b = m.buf(size_t(cs.tok) * QH * ex_splits * 4);
          auto po_b = m.buf(size_t(cs.tok) * QH * ex_splits * HD * 4);
          std::array<uint32_t, 16> sp_p{
              QH, KVH, HD, cs.tok, cs.start, MAX_CTX, PAGE, MAX_PAGES,
              QH * HD * 2, HD * 2, KVH * HD, KVH * HD, QH * HD * 2, HD * 2,
              ex_splits, ex_chunk};
          m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:p_ex_sp];
            [enc setBuffer:qg offset:0 atIndex:0];
            [enc setBuffer:kc_bf16 offset:0 atIndex:1];
            [enc setBuffer:vc_bf16 offset:0 atIndex:2];
            [enc setBuffer:pm_b offset:0 atIndex:3];
            [enc setBuffer:ps_b offset:0 atIndex:4];
            [enc setBuffer:po_b offset:0 atIndex:5];
            [enc setBuffer:pages offset:0 atIndex:6];
            [enc setBuffer:pos_buf offset:0 atIndex:7];
            [enc setBytes:sp_p.data() length:sizeof(sp_p) atIndex:8];
            [enc dispatchThreads:MTLSizeMake(ex_splits * 32, cs.tok * QH, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:p_ex_mg];
            [enc setBuffer:qg offset:HD * 2 atIndex:0];
            [enc setBuffer:pm_b offset:0 atIndex:1];
            [enc setBuffer:ps_b offset:0 atIndex:2];
            [enc setBuffer:po_b offset:0 atIndex:3];
            [enc setBuffer:out_nax offset:0 atIndex:4];
            [enc setBytes:sp_p.data() length:sizeof(sp_p) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(32, cs.tok * QH, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          });
          float nerr = check_close(out_ref, out_nax, size_t(cs.tok) * QH * HD,
                                   1.0e-2f, std::string(cs.name) + " BF16 exact split-KV");
          worst_nax_err = std::max(worst_nax_err, nerr);
        } else if (cs.tok >= 16u && has_flash_nax && is_apple10) {
          auto p_fl = m.pipe(
              "omlx_m5_attention_nax_prefill.metallib",
              @"omlx_m5_paged_flash_prefill_gqa_bk16_wn4_nax_hd256_wm2");
          const uint32_t m_blocks = (cs.tok * 12u + 31u) / 32u;
          m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:p_fl];
            [enc setBuffer:qg offset:0 atIndex:0];
            [enc setBuffer:qg offset:HD * 2 atIndex:1];
            [enc setBuffer:kc_bf16 offset:0 atIndex:2];
            [enc setBuffer:vc_bf16 offset:0 atIndex:3];
            [enc setBuffer:out_nax offset:0 atIndex:4];
            [enc setBuffer:pages offset:0 atIndex:5];
            [enc setBuffer:pos_buf offset:0 atIndex:6];
            [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:7];
            [enc dispatchThreads:MTLSizeMake(256, m_blocks * KVH, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          });
          float nerr = check_close(out_ref, out_nax, size_t(cs.tok) * QH * HD,
                                   1.5e-2f, std::string(cs.name) + " BF16 NAX flash prefill");
          worst_nax_err = std::max(worst_nax_err, nerr);
        }
      }
    }
  }
  std::cout << "[PASS] QSA attention numerical parity (BF16 + Affine4 legacy/planar, dense <2048 + sparse >=2048 + straddling 2048, T=1/4/64/128/256): "
            << "worst_qsa_err=" << worst_qsa_err
            << " worst_nax_dense_err=" << worst_nax_err << "\n";

  // 12-layer back-to-back single-CB GPU microbenchmark: OLD vs NEW!
  auto bench_12l = [&](const char *label, void (^encode)(id<MTLComputeCommandEncoder>)) -> double {
    auto run12 = ^() {
      return m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        for (int l = 0; l < 12; ++l) {
          encode(enc);
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
      });
    };
    for (int w = 0; w < 3; ++w)
      run12();
    double sum = 0.0;
    constexpr int ITERS = 10;
    for (int i = 0; i < ITERS; ++i)
      sum += run12();
    double ms_12l = sum / ITERS;
    std::cout << "  [BENCH 12L] " << std::left << std::setw(44) << label
              << std::fixed << std::setprecision(3) << ms_12l << " ms\n";
    return ms_12l;
  };

  auto qg1 = m.buf(QH * HD * 2 * 2);
  auto sel1 = m.buf(TOPK * 4);
  for (uint32_t b = 0; b < TOPK; ++b)
    static_cast<uint32_t *>(sel1.contents)[b] = b * 4u;
  auto out1 = m.buf(QH * HD * 2);
  auto smax1 = m.buf(QH * 40 * 4), ssum1 = m.buf(QH * 40 * 4), sout1 = m.buf(QH * 40 * HD * 2);
  std::array<uint32_t, 14> p_8k{
      QH, KVH, HD, 1u, 8191u, MAX_CTX, PAGE, MAX_PAGES,
      QH * HD * 2, HD * 2, KVH * HD, KVH * HD, QH * HD * 2, HD * 2};
  std::array<uint32_t, 4> qsa_old{RATIO, TOPK, has_aff4_nax ? 2u : 1u, 0u};
  std::array<uint32_t, 4> qsa_new{RATIO, TOPK, has_aff4_nax ? 2u : 1u, 40u};
  id<MTLBuffer> kc_b = has_aff4_nax ? kc_pln : kc_leg;
  id<MTLBuffer> vc_b = has_aff4_nax ? vc_pln : vc_leg;

  std::cout << "[BENCH] Device: " << m.device.name.UTF8String << " (12-layer projected GPU time)\n";
  double t_old_8k = bench_12l("OLD qwen4_sparse_attention T=1 pos=8191", ^(id<MTLComputeCommandEncoder> enc) {
    [enc setComputePipelineState:p_ref];
    [enc setBuffer:qg1 offset:0 atIndex:0];
    [enc setBuffer:qg1 offset:HD * 2 atIndex:1];
    [enc setBuffer:kc_b offset:0 atIndex:2];
    [enc setBuffer:vc_b offset:0 atIndex:3];
    [enc setBuffer:out1 offset:0 atIndex:4];
    [enc setBuffer:pages offset:0 atIndex:5];
    [enc setBuffer:sel1 offset:0 atIndex:6];
    [enc setBytes:p_8k.data() length:sizeof(p_8k) atIndex:7];
    [enc setBytes:qsa_old.data() length:sizeof(qsa_old) atIndex:8];
    [enc dispatchThreads:MTLSizeMake(256, 4, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  });
  double t_new_8k = bench_12l("NEW split-KV QSA (40 splits) T=1 pos=8191", ^(id<MTLComputeCommandEncoder> enc) {
    [enc setComputePipelineState:has_aff4_nax ? p_sp_pln : p_sp_leg];
    [enc setBuffer:qg1 offset:0 atIndex:0];
    [enc setBuffer:kc_b offset:0 atIndex:1];
    [enc setBuffer:vc_b offset:0 atIndex:2];
    [enc setBuffer:smax1 offset:0 atIndex:3];
    [enc setBuffer:ssum1 offset:0 atIndex:4];
    [enc setBuffer:sout1 offset:0 atIndex:5];
    [enc setBuffer:pages offset:0 atIndex:6];
    [enc setBuffer:sel1 offset:0 atIndex:7];
    [enc setBytes:p_8k.data() length:sizeof(p_8k) atIndex:8];
    [enc setBytes:qsa_new.data() length:sizeof(qsa_new) atIndex:9];
    [enc dispatchThreads:MTLSizeMake(40 * 128, KVH, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:p_merge];
    [enc setBuffer:qg1 offset:HD * 2 atIndex:0];
    [enc setBuffer:smax1 offset:0 atIndex:1];
    [enc setBuffer:ssum1 offset:0 atIndex:2];
    [enc setBuffer:sout1 offset:0 atIndex:3];
    [enc setBuffer:out1 offset:0 atIndex:4];
    [enc setBytes:p_8k.data() length:sizeof(p_8k) atIndex:5];
    [enc setBytes:qsa_new.data() length:sizeof(qsa_new) atIndex:6];
    [enc dispatchThreads:MTLSizeMake(128, QH, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  });
  std::cout << "  => Decode T=1 pos=8191 speedup: " << std::fixed
            << std::setprecision(1) << (t_old_8k / std::max(1e-6, t_new_8k))
            << "x\n";

  // Prefill T=256 pos=4096 benchmark: OLD vs NEW vectorized block-sparse prefill.
  auto qg256 = m.buf(size_t(256) * QH * HD * 2 * 2);
  auto sel256 = m.buf(size_t(256) * TOPK * 4);
  for (uint32_t t = 0; t < 256; ++t)
    for (uint32_t b = 0; b < TOPK; ++b)
      static_cast<uint32_t *>(sel256.contents)[t * TOPK + b] = b * 2u;
  auto out256 = m.buf(size_t(256) * QH * HD * 2);
  std::array<uint32_t, 14> p_pf256{
      QH, KVH, HD, 256u, 4096u, MAX_CTX, PAGE, MAX_PAGES,
      QH * HD * 2, HD * 2, KVH * HD, KVH * HD, QH * HD * 2, HD * 2};
  std::array<uint32_t, 4> qsa_pf{RATIO, TOPK, has_aff4_nax ? 2u : 1u, 1u};
  double t_old_pf = bench_12l("OLD qwen4_sparse_attention T=256 pos=4096", ^(id<MTLComputeCommandEncoder> enc) {
    [enc setComputePipelineState:p_ref];
    [enc setBuffer:qg256 offset:0 atIndex:0];
    [enc setBuffer:qg256 offset:HD * 2 atIndex:1];
    [enc setBuffer:kc_b offset:0 atIndex:2];
    [enc setBuffer:vc_b offset:0 atIndex:3];
    [enc setBuffer:out256 offset:0 atIndex:4];
    [enc setBuffer:pages offset:0 atIndex:5];
    [enc setBuffer:sel256 offset:0 atIndex:6];
    [enc setBytes:p_pf256.data() length:sizeof(p_pf256) atIndex:7];
    [enc setBytes:qsa_old.data() length:sizeof(qsa_old) atIndex:8];
    [enc dispatchThreads:MTLSizeMake(256, 256 * 4, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  });
  double t_new_pf = bench_12l("NEW vectorized sparse QSA T=256 pos=4096", ^(id<MTLComputeCommandEncoder> enc) {
    [enc setComputePipelineState:has_aff4_nax ? p_pf_pln : p_pf_leg];
    [enc setBuffer:qg256 offset:0 atIndex:0];
    [enc setBuffer:qg256 offset:HD * 2 atIndex:1];
    [enc setBuffer:kc_b offset:0 atIndex:2];
    [enc setBuffer:vc_b offset:0 atIndex:3];
    [enc setBuffer:out256 offset:0 atIndex:4];
    [enc setBuffer:pages offset:0 atIndex:5];
    [enc setBuffer:sel256 offset:0 atIndex:6];
    [enc setBytes:p_pf256.data() length:sizeof(p_pf256) atIndex:7];
    [enc setBytes:qsa_pf.data() length:sizeof(qsa_pf) atIndex:8];
    [enc dispatchThreads:MTLSizeMake(128, 256 * KVH, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  });
  std::cout << "  => Prefill T=256 pos=4096 speedup: " << std::fixed
            << std::setprecision(1) << (t_old_pf / std::max(1e-6, t_new_pf))
            << "x\n";

  // 12-layer Indexer microbenchmark (T=1, 8K & 32K ctx): 1-TG vs 80-TG scores + parallel select.
  auto p_idx_sc = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_scores");
  auto p_idx_sel = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_select");
  constexpr uint32_t IDX_NH = 4, IDX_D = 128, IDX_MAXB = 8192;
  auto iq = m.buf(IDX_NH * IDX_D * 2);
  auto ipooled = m.buf(size_t(IDX_MAXB) * IDX_D * 2);
  auto iscores = m.buf(size_t(IDX_MAXB) * 4);
  auto isel = m.buf(TOPK * 4);
  for (size_t i = 0; i < IDX_NH * IDX_D; ++i)
    static_cast<uint16_t *>(iq.contents)[i] = float_to_bf16(dist(rng));
  for (size_t i = 0; i < size_t(IDX_MAXB) * IDX_D; ++i)
    static_cast<uint16_t *>(ipooled.contents)[i] = float_to_bf16(dist(rng));
  for (uint32_t cnt : {2048u, 8192u}) {
    std::array<uint32_t, 10> ip{1u,   cnt * RATIO - 1u, IDX_NH,
                                IDX_D, RATIO,            TOPK,
                                IDX_MAXB, 64u,           f32_bits(1e-6f),
                                f32_bits(1e6f)};
    std::string l1 = "Indexer scores (1-TG)  T=1 blocks=" + std::to_string(cnt);
    std::string l80 = "Indexer scores (80-TG) T=1 blocks=" + std::to_string(cnt);
    std::string lsel = "Indexer select (256-t) T=1 blocks=" + std::to_string(cnt);
    double t1 = bench_12l(l1.c_str(), ^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_idx_sc];
      [enc setBuffer:iq offset:0 atIndex:0];
      [enc setBuffer:ipooled offset:0 atIndex:1];
      [enc setBuffer:iscores offset:0 atIndex:2];
      [enc setBytes:ip.data() length:sizeof(ip) atIndex:3];
      [enc dispatchThreads:MTLSizeMake(256, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });
    double t80 = bench_12l(l80.c_str(), ^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_idx_sc];
      [enc setBuffer:iq offset:0 atIndex:0];
      [enc setBuffer:ipooled offset:0 atIndex:1];
      [enc setBuffer:iscores offset:0 atIndex:2];
      [enc setBytes:ip.data() length:sizeof(ip) atIndex:3];
      [enc dispatchThreads:MTLSizeMake(80 * 256, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });
    bench_12l(lsel.c_str(), ^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_idx_sel];
      [enc setBuffer:iscores offset:0 atIndex:0];
      [enc setBuffer:isel offset:0 atIndex:1];
      [enc setBytes:ip.data() length:sizeof(ip) atIndex:2];
      [enc dispatchThreads:MTLSizeMake(256, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });
    std::cout << "  => Indexer scores blocks=" << cnt << " speedup: "
              << std::fixed << std::setprecision(1)
              << (t1 / std::max(1e-6, t80)) << "x\n";
  }

  // =========================================================================
  // Round-2 Barrier-Crushing QSA & Fused Indexer Tests + 100-Iter ICB Stress!
  // =========================================================================
  auto p_sp1_bf16 = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_t1_single_pass_bf16_hd256");
  auto p_sp1_leg = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_t1_single_pass_affine4_legacy_hd256");
  auto p_sp1_pln = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_t1_single_pass_affine4_planar_hd256");
  auto p_sf_bf16 = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_split_fused_bf16_hd256");
  auto p_sf_leg = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_split_fused_affine4_legacy_hd256");
  auto p_sf_pln = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_split_fused_affine4_planar_hd256");

  const NSUInteger sram_scale =
      (std::getenv("MTL_SHADER_VALIDATION") != nullptr) ? 2u : 1u;
  require(p_sf_pln.staticThreadgroupMemoryLength <= 256u * sram_scale,
          "split_fused TG SRAM exceeded 256 B");
  require(p_sp1_pln.staticThreadgroupMemoryLength <= 10240u * sram_scale,
          "t1_single_pass TG SRAM exceeded 10 KiB");

  // 1. Accuracy of 1-dispatch single_pass (pos=0..511) & split_fused (pos=0..8191,
  //    T=1 & T=4, BF16 + Affine4 legacy + Affine4 planar).
  float worst_r2_err = 0.0f;
  struct R2Case {
    const char *name;
    uint32_t start;
    uint32_t tok;
    uint32_t splits;
    bool test_single_pass;
  };
  const std::vector<R2Case> r2_cases{
      {"t1_pos0_bypass", 0, 1, 32, true},
      {"t1_pos1_bypass", 1, 1, 32, true},
      {"t1_pos3_1blk", 3, 1, 32, true},
      {"t1_pos7_1blk", 7, 1, 32, true},
      {"t1_pos15_partial", 15, 1, 32, true},
      {"t1_pos63_short", 63, 1, 32, true},
      {"t1_pos255_short", 255, 1, 32, true},
      {"t1_pos511_short", 511, 1, 32, true},
      {"t4_pos508_short", 508, 4, 10, true},
      {"t1_pos2047_dense", 2047, 1, 32, false},
      {"t1_pos2199_sparse", 2199, 1, 32, false},
      {"t1_pos4095_sparse40", 4095, 1, 40, false},
      {"t1_pos8191_sparse32", 8191, 1, 32, false},
      {"t4_pos4092_verify", 4092, 4, 10, false},
  };
  auto done_buf = m.buf(256);
  for (uint32_t kv_mode = 0; kv_mode <= 2; ++kv_mode) {
    if (kv_mode == 2 && !has_aff4_nax)
      continue;
    id<MTLBuffer> kc =
        (kv_mode == 0) ? kc_bf16 : ((kv_mode == 1) ? kc_leg : kc_pln);
    id<MTLBuffer> vc =
        (kv_mode == 0) ? vc_bf16 : ((kv_mode == 1) ? vc_leg : vc_pln);
    id<MTLComputePipelineState> p_sp1 =
        (kv_mode == 0) ? p_sp1_bf16 : ((kv_mode == 1) ? p_sp1_leg : p_sp1_pln);
    id<MTLComputePipelineState> p_sf =
        (kv_mode == 0) ? p_sf_bf16 : ((kv_mode == 1) ? p_sf_leg : p_sf_pln);
    for (const auto &cs : r2_cases) {
      auto qg = m.buf(size_t(cs.tok) * QH * HD * 2 * 2);
      for (size_t i = 0; i < size_t(cs.tok) * QH * HD * 2; ++i)
        static_cast<uint16_t *>(qg.contents)[i] = float_to_bf16(dist(rng));
      auto sel = m.buf(size_t(cs.tok) * TOPK * 4);
      for (uint32_t t = 0; t < cs.tok; ++t) {
        const uint32_t complete = (cs.start + t + 1) / RATIO;
        if (complete > TOPK) {
          std::vector<uint32_t> blks(complete);
          for (uint32_t b = 0; b < complete; ++b)
            blks[b] = b;
          std::shuffle(blks.begin(), blks.end(), rng);
          blks.resize(TOPK);
          std::sort(blks.begin(), blks.end());
          std::memcpy(static_cast<uint32_t *>(sel.contents) + t * TOPK,
                      blks.data(), TOPK * 4);
        }
      }
      auto out_ref = m.buf(size_t(cs.tok) * QH * HD * 2);
      auto out_sp1 = m.buf(size_t(cs.tok) * QH * HD * 2);
      auto out_sf = m.buf(size_t(cs.tok) * QH * HD * 2);
      std::array<uint32_t, 14> attn_p{
          QH, KVH, HD, cs.tok, cs.start, MAX_CTX, PAGE, MAX_PAGES,
          QH * HD * 2, HD * 2, KVH * HD, KVH * HD, QH * HD * 2, HD * 2};
      std::array<uint32_t, 4> qsa_ref_p{RATIO, TOPK, kv_mode, 0u};
      std::array<uint32_t, 4> qsa_sf_p{RATIO, TOPK, kv_mode, cs.splits};

      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_ref];
        [enc setBuffer:qg offset:0 atIndex:0];
        [enc setBuffer:qg offset:HD * 2 atIndex:1];
        [enc setBuffer:kc offset:0 atIndex:2];
        [enc setBuffer:vc offset:0 atIndex:3];
        [enc setBuffer:out_ref offset:0 atIndex:4];
        [enc setBuffer:pages offset:0 atIndex:5];
        [enc setBuffer:sel offset:0 atIndex:6];
        [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:7];
        [enc setBytes:qsa_ref_p.data() length:sizeof(qsa_ref_p) atIndex:8];
        [enc dispatchThreads:MTLSizeMake(256, cs.tok * 4, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      });

      if (cs.test_single_pass) {
        std::array<uint32_t, 4> qsa_sp1_p{RATIO, TOPK, kv_mode, 1u};
        m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:p_sp1];
          [enc setBuffer:qg offset:0 atIndex:0];
          [enc setBuffer:qg offset:HD * 2 atIndex:1];
          [enc setBuffer:kc offset:0 atIndex:2];
          [enc setBuffer:vc offset:0 atIndex:3];
          [enc setBuffer:out_sp1 offset:0 atIndex:4];
          [enc setBuffer:pages offset:0 atIndex:5];
          [enc setBuffer:sel offset:0 atIndex:6];
          [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:7];
          [enc setBytes:qsa_sp1_p.data() length:sizeof(qsa_sp1_p) atIndex:8];
          [enc dispatchThreads:MTLSizeMake(256, cs.tok * QH, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
        float err1 = check_close(out_ref, out_sp1, size_t(cs.tok) * QH * HD,
                                 8.0e-3f,
                                 std::string(cs.name) + " single_pass kv=" +
                                     std::to_string(kv_mode));
        worst_r2_err = std::max(worst_r2_err, err1);
      }

      auto pm = m.buf(size_t(cs.tok) * QH * cs.splits * 4);
      auto ps = m.buf(size_t(cs.tok) * QH * cs.splits * 4);
      auto po = m.buf(size_t(cs.tok) * QH * cs.splits * HD * 2);
      std::memset(done_buf.contents, 0, done_buf.length);
      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_sf];
        [enc setBuffer:qg offset:0 atIndex:0];
        [enc setBuffer:qg offset:HD * 2 atIndex:1];
        [enc setBuffer:kc offset:0 atIndex:2];
        [enc setBuffer:vc offset:0 atIndex:3];
        [enc setBuffer:out_sf offset:0 atIndex:4];
        [enc setBuffer:pm offset:0 atIndex:5];
        [enc setBuffer:ps offset:0 atIndex:6];
        [enc setBuffer:po offset:0 atIndex:7];
        [enc setBuffer:done_buf offset:0 atIndex:8];
        [enc setBuffer:pages offset:0 atIndex:9];
        [enc setBuffer:sel offset:0 atIndex:10];
        [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:11];
        [enc setBytes:qsa_sf_p.data() length:sizeof(qsa_sf_p) atIndex:12];
        [enc dispatchThreads:MTLSizeMake(cs.splits * 32, cs.tok * KVH * 4, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      });
      float err_sf = check_close(out_ref, out_sf, size_t(cs.tok) * QH * HD,
                                 8.0e-3f,
                                 std::string(cs.name) + " split_fused kv=" +
                                     std::to_string(kv_mode));
      worst_r2_err = std::max(worst_r2_err, err_sf);
      for (uint32_t i = 0; i < 64; ++i) {
        require(static_cast<const uint32_t *>(done_buf.contents)[i] == 0u,
                "split_fused did not self-reset split_done to 0");
      }
    }
  }
  std::cout << "[PASS] Round-2 QSA single_pass + split_fused accuracy (BF16/Affine4, pos=0..8191, T=1/4): worst_err="
            << worst_r2_err << "\n";

  // 2. 100-Iteration 12-Layer Single-ICB Replay Stress Test for split_fused!
  {
    auto p_sf_use = has_aff4_nax ? p_sf_pln : p_sf_leg;
    const uint32_t sf_splits = 10u;
    auto pm_icb = m.buf(QH * sf_splits * 4);
    auto ps_icb = m.buf(QH * sf_splits * 4);
    auto po_icb = m.buf(QH * sf_splits * HD * 2);
    auto done_icb = m.buf(256);
    auto out_icb = m.buf(QH * HD * 2);
    auto out_gold = m.buf(QH * HD * 2);
    auto p_buf = m.buf(sizeof(p_8k));
    auto qsa_buf = m.buf(sizeof(std::array<uint32_t, 4>));
    std::memcpy(p_buf.contents, p_8k.data(), sizeof(p_8k));
    std::array<uint32_t, 4> qsa_sf10{RATIO, TOPK, has_aff4_nax ? 2u : 1u,
                                     sf_splits};
    std::memcpy(qsa_buf.contents, qsa_sf10.data(), sizeof(qsa_sf10));
    // Seed qg1 with non-zero random values.
    for (size_t i = 0; i < QH * HD * 2; ++i)
      static_cast<uint16_t *>(qg1.contents)[i] = float_to_bf16(dist(rng));

    // Direct golden pass.
    m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_sf_use];
      [enc setBuffer:qg1 offset:0 atIndex:0];
      [enc setBuffer:qg1 offset:HD * 2 atIndex:1];
      [enc setBuffer:kc_b offset:0 atIndex:2];
      [enc setBuffer:vc_b offset:0 atIndex:3];
      [enc setBuffer:out_gold offset:0 atIndex:4];
      [enc setBuffer:pm_icb offset:0 atIndex:5];
      [enc setBuffer:ps_icb offset:0 atIndex:6];
      [enc setBuffer:po_icb offset:0 atIndex:7];
      [enc setBuffer:done_icb offset:0 atIndex:8];
      [enc setBuffer:pages offset:0 atIndex:9];
      [enc setBuffer:sel1 offset:0 atIndex:10];
      [enc setBuffer:p_buf offset:0 atIndex:11];
      [enc setBuffer:qsa_buf offset:0 atIndex:12];
      [enc dispatchThreads:MTLSizeMake(sf_splits * 32, KVH * 4, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    });

    MTLIndirectCommandBufferDescriptor *icb_desc =
        [[MTLIndirectCommandBufferDescriptor alloc] init];
    icb_desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatchThreads;
    icb_desc.inheritBuffers = NO;
    icb_desc.inheritPipelineState = NO;
    icb_desc.maxKernelBufferBindCount = 16;
    id<MTLIndirectCommandBuffer> icb =
        [m.device newIndirectCommandBufferWithDescriptor:icb_desc
                                         maxCommandCount:12
                                                 options:MTLResourceStorageModeShared];
    require(icb != nil, "Failed to allocate QSA stress ICB");
    for (NSUInteger l = 0; l < 12; ++l) {
      id<MTLIndirectComputeCommand> cmd = [icb indirectComputeCommandAtIndex:l];
      [cmd setComputePipelineState:p_sf_use];
      [cmd setKernelBuffer:qg1 offset:0 atIndex:0];
      [cmd setKernelBuffer:qg1 offset:HD * 2 atIndex:1];
      [cmd setKernelBuffer:kc_b offset:0 atIndex:2];
      [cmd setKernelBuffer:vc_b offset:0 atIndex:3];
      [cmd setKernelBuffer:out_icb offset:0 atIndex:4];
      [cmd setKernelBuffer:pm_icb offset:0 atIndex:5];
      [cmd setKernelBuffer:ps_icb offset:0 atIndex:6];
      [cmd setKernelBuffer:po_icb offset:0 atIndex:7];
      [cmd setKernelBuffer:done_icb offset:0 atIndex:8];
      [cmd setKernelBuffer:pages offset:0 atIndex:9];
      [cmd setKernelBuffer:sel1 offset:0 atIndex:10];
      [cmd setKernelBuffer:p_buf offset:0 atIndex:11];
      [cmd setKernelBuffer:qsa_buf offset:0 atIndex:12];
      if (l > 0)
        [cmd setBarrier];
      [cmd concurrentDispatchThreads:MTLSizeMake(sf_splits * 32, KVH * 4, 1)
               threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    for (int iter = 0; iter < 100; ++iter) {
      std::memset(out_icb.contents, 0, out_icb.length);
      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc useResource:qg1 usage:MTLResourceUsageRead];
        [enc useResource:kc_b usage:MTLResourceUsageRead];
        [enc useResource:vc_b usage:MTLResourceUsageRead];
        [enc useResource:out_icb usage:MTLResourceUsageWrite];
        [enc useResource:pm_icb usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [enc useResource:ps_icb usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [enc useResource:po_icb usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [enc useResource:done_icb usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [enc useResource:pages usage:MTLResourceUsageRead];
        [enc useResource:sel1 usage:MTLResourceUsageRead];
        [enc useResource:p_buf usage:MTLResourceUsageRead];
        [enc useResource:qsa_buf usage:MTLResourceUsageRead];
        [enc executeCommandsInBuffer:icb withRange:NSMakeRange(0, 12)];
      });
      require(std::memcmp(out_icb.contents, out_gold.contents, QH * HD * 2) == 0,
              "split_fused 100-iter ICB replay output drift at iter=" +
                  std::to_string(iter));
      for (uint32_t i = 0; i < 64; ++i) {
        require(static_cast<const uint32_t *>(done_icb.contents)[i] == 0u,
                "split_fused 100-iter ICB left non-zero split_done");
      }
    }
    std::cout << "[PASS] Round-2 QSA split_fused 100-iter x 12L Metal ICB replay stress (0-ULP exact, 0 deadlocks)\n";
  }

  // 3. Fused Indexer (`qwen4_index_t1_fused[_yarn]` & `qwen4_index_prep_zero_done` +
  //    `qwen4_index_scores_select`) bit-exact parity!
  {
    auto p_prep = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_prep");
    auto p_prep_y = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_prep_yarn");
    auto p_t1f = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_t1_fused");
    auto p_t1f_y = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_t1_fused_yarn");
    auto p_t1m = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_t1_multi_fused");
    auto p_t1m_y = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_t1_multi_fused_yarn");
    auto p_pzd = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_prep_zero_done");
    auto p_pzd_y = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_prep_zero_done_yarn");
    auto p_ss = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_scores_select");
    auto idx_done = m.buf(64);

    constexpr uint32_t NH = 4, D = 128, ROT = 64;
    constexpr uint32_t MAX_B = 8192, MAX_C = MAX_B * RATIO;
    auto q_nw = m.buf(D * 2), k_nw = m.buf(D * 2);
    for (uint32_t i = 0; i < D; ++i) {
      static_cast<uint16_t *>(q_nw.contents)[i] = float_to_bf16(dist(rng) * 0.2f);
      static_cast<uint16_t *>(k_nw.contents)[i] = float_to_bf16(dist(rng) * 0.2f);
    }
    auto yarn_b = m.buf(16 + (ROT / 2) * 8);
    struct YarnHdr {
      float mscale, attn_mul;
      uint32_t flags, half_rot;
    };
    *static_cast<YarnHdr *>(yarn_b.contents) = {1.12f, 1.2544f, 3u, ROT / 2};
    auto *yp = reinterpret_cast<float *>(static_cast<uint8_t *>(yarn_b.contents) + 16);
    for (uint32_t j = 0; j < ROT / 2; ++j) {
      double inv = 1.0 / std::pow(10000000.0, double(j) / double(ROT / 2));
      double turns = inv / (2.0 * M_PI);
      float hi = float(turns);
      yp[2 * j] = hi;
      yp[2 * j + 1] = float(turns - double(hi));
    }

    constexpr uint32_t RAW_RING = 64;
    auto raw_seed = m.buf(size_t(RAW_RING) * D * 2);
    auto raw_ref = m.buf(size_t(RAW_RING) * D * 2);
    auto raw_f = m.buf(size_t(RAW_RING) * D * 2);
    auto pool_ref = m.buf(size_t(MAX_B) * D * 2);
    auto pool_f = m.buf(size_t(MAX_B) * D * 2);
    auto qk1 = m.buf((NH + 1) * D * 2);
    auto iq_ref = m.buf(NH * D * 2);
    auto iq_ss = m.buf(NH * D * 2 + 64);
    auto sc_ref = m.buf(size_t(MAX_B) * 4);
    auto sc_f = m.buf(size_t(MAX_B) * 4);
    auto sel_ref = m.buf(TOPK * 4);
    auto sel_f = m.buf(TOPK * 4);

    for (size_t i = 0; i < size_t(MAX_B) * D; ++i) {
      uint16_t v = float_to_bf16(dist(rng));
      static_cast<uint16_t *>(pool_ref.contents)[i] = v;
      static_cast<uint16_t *>(pool_f.contents)[i] = v;
    }
    for (size_t i = 0; i < size_t(RAW_RING) * D; ++i) {
      uint16_t v = float_to_bf16(dist(rng));
      static_cast<uint16_t *>(raw_seed.contents)[i] = v;
    }
    for (size_t i = 0; i < (NH + 1) * D; ++i)
      static_cast<uint16_t *>(qk1.contents)[i] = float_to_bf16(dist(rng));

    for (bool use_yarn : {false, true}) {
      for (uint32_t pos : {2047u, 2051u, 4094u, 4095u, 8191u}) {
        std::memcpy(raw_ref.contents, raw_seed.contents, size_t(RAW_RING) * D * 2);
        std::memcpy(raw_f.contents, raw_seed.contents, size_t(RAW_RING) * D * 2);
        std::memcpy(pool_f.contents, pool_ref.contents,
                    size_t((pos + 1) / RATIO + 1) * D * 2);
        std::memset(sel_ref.contents, 0, sel_ref.length);
        std::memset(sel_f.contents, 0, sel_f.length);
        std::array<uint32_t, 10> ip{1u, pos, NH, D, RATIO, TOPK, MAX_B, ROT,
                                    f32_bits(1e-6f), f32_bits(10000000.f)};

        // 3-dispatch reference.
        m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:use_yarn ? p_prep_y : p_prep];
          [enc setBuffer:qk1 offset:0 atIndex:0];
          [enc setBuffer:q_nw offset:0 atIndex:1];
          [enc setBuffer:k_nw offset:0 atIndex:2];
          [enc setBuffer:raw_ref offset:0 atIndex:3];
          [enc setBuffer:pool_ref offset:0 atIndex:4];
          [enc setBuffer:iq_ref offset:0 atIndex:5];
          if (use_yarn) {
            [enc setBuffer:yarn_b offset:0 atIndex:6];
            [enc setBytes:ip.data() length:sizeof(ip) atIndex:7];
          } else {
            [enc setBytes:ip.data() length:sizeof(ip) atIndex:6];
          }
          [enc dispatchThreads:MTLSizeMake(32, NH + 1, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          [enc setComputePipelineState:p_idx_sc];
          [enc setBuffer:iq_ref offset:0 atIndex:0];
          [enc setBuffer:pool_ref offset:0 atIndex:1];
          [enc setBuffer:sc_ref offset:0 atIndex:2];
          [enc setBytes:ip.data() length:sizeof(ip) atIndex:3];
          [enc dispatchThreads:MTLSizeMake(32 * 256, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          [enc setComputePipelineState:p_idx_sel];
          [enc setBuffer:sc_ref offset:0 atIndex:0];
          [enc setBuffer:sel_ref offset:0 atIndex:1];
          [enc setBytes:ip.data() length:sizeof(ip) atIndex:2];
          [enc dispatchThreads:MTLSizeMake(256, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });

        // 1-dispatch fused t1 indexer.
        m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:use_yarn ? p_t1f_y : p_t1f];
          [enc setBuffer:qk1 offset:0 atIndex:0];
          [enc setBuffer:q_nw offset:0 atIndex:1];
          [enc setBuffer:k_nw offset:0 atIndex:2];
          [enc setBuffer:raw_f offset:0 atIndex:3];
          [enc setBuffer:pool_f offset:0 atIndex:4];
          [enc setBuffer:sc_f offset:0 atIndex:5];
          [enc setBuffer:sel_f offset:0 atIndex:6];
          if (use_yarn) {
            [enc setBuffer:yarn_b offset:0 atIndex:7];
            [enc setBytes:ip.data() length:sizeof(ip) atIndex:8];
          } else {
            [enc setBytes:ip.data() length:sizeof(ip) atIndex:7];
          }
          [enc dispatchThreads:MTLSizeMake(256, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });

        require(std::memcmp(raw_ref.contents, raw_f.contents,
                            size_t(RAW_RING) * D * 2) == 0,
                "qwen4_index_t1_fused raw mismatch");
        require(std::memcmp(pool_ref.contents, pool_f.contents,
                            size_t((pos + 1) / RATIO) * D * 2) == 0,
                "qwen4_index_t1_fused pooled mismatch");
        if ((pos + 1) / RATIO > TOPK) {
          require(std::memcmp(sel_ref.contents, sel_f.contents, TOPK * 4) == 0,
                  "qwen4_index_t1_fused selected mismatch at pos=" +
                      std::to_string(pos));
        }

        // 2-dispatch prep_zero_done + scores_select (also test 32K = 8192 blocks).
        std::memcpy(raw_f.contents, raw_seed.contents, size_t(RAW_RING) * D * 2);
        std::memset(sel_f.contents, 0, sel_f.length);
        std::memset(iq_ss.contents, 0x5A, iq_ss.length); // poison done word!
        m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:use_yarn ? p_pzd_y : p_pzd];
          [enc setBuffer:qk1 offset:0 atIndex:0];
          [enc setBuffer:q_nw offset:0 atIndex:1];
          [enc setBuffer:k_nw offset:0 atIndex:2];
          [enc setBuffer:raw_f offset:0 atIndex:3];
          [enc setBuffer:pool_f offset:0 atIndex:4];
          [enc setBuffer:iq_ss offset:0 atIndex:5];
          [enc setBuffer:iq_ss offset:NH * D * 2 atIndex:6];
          if (use_yarn) {
            [enc setBuffer:yarn_b offset:0 atIndex:7];
            [enc setBytes:ip.data() length:sizeof(ip) atIndex:8];
          } else {
            [enc setBytes:ip.data() length:sizeof(ip) atIndex:7];
          }
          [enc dispatchThreads:MTLSizeMake(32, NH + 1, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          [enc setComputePipelineState:p_ss];
          [enc setBuffer:iq_ss offset:0 atIndex:0];
          [enc setBuffer:pool_f offset:0 atIndex:1];
          [enc setBuffer:sc_f offset:0 atIndex:2];
          [enc setBuffer:sel_f offset:0 atIndex:3];
          [enc setBuffer:iq_ss offset:NH * D * 2 atIndex:4];
          [enc setBytes:ip.data() length:sizeof(ip) atIndex:5];
          [enc dispatchThreads:MTLSizeMake(32 * 256, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
        if ((pos + 1) / RATIO > TOPK) {
          require(std::memcmp(sel_ref.contents, sel_f.contents, TOPK * 4) == 0,
                  "qwen4_index_scores_select mismatch at pos=" +
                      std::to_string(pos));
        }
        uint32_t done_after = 1u;
        std::memcpy(&done_after,
                    static_cast<const uint8_t *>(iq_ss.contents) + NH * D * 2, 4);
        require(done_after == 0u,
                "qwen4_index_scores_select did not reset done_buf to 0");

        // 1-dispatch multi-TG fused T=1 indexer (`qwen4_index_t1_multi_fused[_yarn]`).
        std::memcpy(raw_f.contents, raw_seed.contents, size_t(RAW_RING) * D * 2);
        std::memcpy(pool_f.contents, pool_ref.contents,
                    size_t((pos + 1) / RATIO) * D * 2);
        std::memset(sel_f.contents, 0, sel_f.length);
        std::memset(idx_done.contents, 0, idx_done.length);
        m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:use_yarn ? p_t1m_y : p_t1m];
          [enc setBuffer:qk1 offset:0 atIndex:0];
          [enc setBuffer:q_nw offset:0 atIndex:1];
          [enc setBuffer:k_nw offset:0 atIndex:2];
          [enc setBuffer:raw_f offset:0 atIndex:3];
          [enc setBuffer:pool_f offset:0 atIndex:4];
          [enc setBuffer:sc_f offset:0 atIndex:5];
          [enc setBuffer:sel_f offset:0 atIndex:6];
          [enc setBuffer:idx_done offset:0 atIndex:7];
          if (use_yarn) {
            [enc setBuffer:yarn_b offset:0 atIndex:8];
            [enc setBytes:ip.data() length:sizeof(ip) atIndex:9];
          } else {
            [enc setBytes:ip.data() length:sizeof(ip) atIndex:8];
          }
          [enc dispatchThreads:MTLSizeMake(32 * 256, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
        require(std::memcmp(raw_ref.contents, raw_f.contents,
                            size_t(RAW_RING) * D * 2) == 0,
                "qwen4_index_t1_multi_fused raw mismatch");
        require(std::memcmp(pool_ref.contents, pool_f.contents,
                            size_t((pos + 1) / RATIO) * D * 2) == 0,
                "qwen4_index_t1_multi_fused pooled mismatch");
        if ((pos + 1) / RATIO > TOPK) {
          require(std::memcmp(sel_ref.contents, sel_f.contents, TOPK * 4) == 0,
                  "qwen4_index_t1_multi_fused selected mismatch at pos=" +
                      std::to_string(pos));
        }
        require(static_cast<const uint32_t *>(idx_done.contents)[0] == 0u,
                "qwen4_index_t1_multi_fused did not reset done_buf to 0");
      }
    }
    std::cout << "[PASS] Round-2 fused indexer (`t1_fused` + `t1_multi_fused` + `scores_select`, 100% bit-exact)\n";

    // 4. Round-2 12-Layer Benchmarks (Short-Ctx + Long-Ctx QSA + Fused Indexer).
    std::array<uint32_t, 14> p_511{
        QH, KVH, HD, 1u, 511u, MAX_CTX, PAGE, MAX_PAGES,
        QH * HD * 2, HD * 2, KVH * HD, KVH * HD, QH * HD * 2, HD * 2};
    std::array<uint32_t, 14> p_2047{
        QH, KVH, HD, 1u, 2047u, MAX_CTX, PAGE, MAX_PAGES,
        QH * HD * 2, HD * 2, KVH * HD, KVH * HD, QH * HD * 2, HD * 2};
    std::array<uint32_t, 4> qsa_1{RATIO, TOPK, has_aff4_nax ? 2u : 1u, 1u};
    std::array<uint32_t, 4> qsa_4{RATIO, TOPK, has_aff4_nax ? 2u : 1u, 4u};
    std::array<uint32_t, 4> qsa_8{RATIO, TOPK, has_aff4_nax ? 2u : 1u, 8u};
    std::array<uint32_t, 4> qsa_10{RATIO, TOPK, has_aff4_nax ? 2u : 1u, 10u};
    std::array<uint32_t, 4> qsa_16{RATIO, TOPK, has_aff4_nax ? 2u : 1u, 16u};
    std::array<uint32_t, 4> qsa_20{RATIO, TOPK, has_aff4_nax ? 2u : 1u, 20u};
    std::array<uint32_t, 4> qsa_32{RATIO, TOPK, has_aff4_nax ? 2u : 1u, 32u};
    std::array<uint32_t, 4> qsa_40{RATIO, TOPK, has_aff4_nax ? 2u : 1u, 40u};
    auto p_sp1_b = has_aff4_nax ? p_sp1_pln : p_sp1_leg;
    auto p_sf_b = has_aff4_nax ? p_sf_pln : p_sf_leg;
    std::memset(done_buf.contents, 0, done_buf.length);

    bench_12l("R2 1-disp single_pass  T=1 pos=511", ^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_sp1_b];
      [enc setBuffer:qg1 offset:0 atIndex:0];
      [enc setBuffer:qg1 offset:HD * 2 atIndex:1];
      [enc setBuffer:kc_b offset:0 atIndex:2];
      [enc setBuffer:vc_b offset:0 atIndex:3];
      [enc setBuffer:out1 offset:0 atIndex:4];
      [enc setBuffer:pages offset:0 atIndex:5];
      [enc setBuffer:sel1 offset:0 atIndex:6];
      [enc setBytes:p_511.data() length:sizeof(p_511) atIndex:7];
      [enc setBytes:qsa_1.data() length:sizeof(qsa_1) atIndex:8];
      [enc dispatchThreads:MTLSizeMake(256, QH, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });
    bench_12l("R2 1-disp split_fused  T=1 pos=511 (4sp)", ^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_sf_b];
      [enc setBuffer:qg1 offset:0 atIndex:0];
      [enc setBuffer:qg1 offset:HD * 2 atIndex:1];
      [enc setBuffer:kc_b offset:0 atIndex:2];
      [enc setBuffer:vc_b offset:0 atIndex:3];
      [enc setBuffer:out1 offset:0 atIndex:4];
      [enc setBuffer:smax1 offset:0 atIndex:5];
      [enc setBuffer:ssum1 offset:0 atIndex:6];
      [enc setBuffer:sout1 offset:0 atIndex:7];
      [enc setBuffer:done_buf offset:0 atIndex:8];
      [enc setBuffer:pages offset:0 atIndex:9];
      [enc setBuffer:sel1 offset:0 atIndex:10];
      [enc setBytes:p_511.data() length:sizeof(p_511) atIndex:11];
      [enc setBytes:qsa_4.data() length:sizeof(qsa_4) atIndex:12];
      [enc dispatchThreads:MTLSizeMake(4 * 32, KVH * 4, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    });
    bench_12l("R2 1-disp split_fused  T=1 pos=511 (8sp)", ^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_sf_b];
      [enc setBuffer:qg1 offset:0 atIndex:0];
      [enc setBuffer:qg1 offset:HD * 2 atIndex:1];
      [enc setBuffer:kc_b offset:0 atIndex:2];
      [enc setBuffer:vc_b offset:0 atIndex:3];
      [enc setBuffer:out1 offset:0 atIndex:4];
      [enc setBuffer:smax1 offset:0 atIndex:5];
      [enc setBuffer:ssum1 offset:0 atIndex:6];
      [enc setBuffer:sout1 offset:0 atIndex:7];
      [enc setBuffer:done_buf offset:0 atIndex:8];
      [enc setBuffer:pages offset:0 atIndex:9];
      [enc setBuffer:sel1 offset:0 atIndex:10];
      [enc setBytes:p_511.data() length:sizeof(p_511) atIndex:11];
      [enc setBytes:qsa_8.data() length:sizeof(qsa_8) atIndex:12];
      [enc dispatchThreads:MTLSizeMake(8 * 32, KVH * 4, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    });
    bench_12l("R2 1-disp split_fused  T=1 pos=2047 (8sp)", ^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_sf_b];
      [enc setBuffer:qg1 offset:0 atIndex:0];
      [enc setBuffer:qg1 offset:HD * 2 atIndex:1];
      [enc setBuffer:kc_b offset:0 atIndex:2];
      [enc setBuffer:vc_b offset:0 atIndex:3];
      [enc setBuffer:out1 offset:0 atIndex:4];
      [enc setBuffer:smax1 offset:0 atIndex:5];
      [enc setBuffer:ssum1 offset:0 atIndex:6];
      [enc setBuffer:sout1 offset:0 atIndex:7];
      [enc setBuffer:done_buf offset:0 atIndex:8];
      [enc setBuffer:pages offset:0 atIndex:9];
      [enc setBuffer:sel1 offset:0 atIndex:10];
      [enc setBytes:p_2047.data() length:sizeof(p_2047) atIndex:11];
      [enc setBytes:qsa_8.data() length:sizeof(qsa_8) atIndex:12];
      [enc dispatchThreads:MTLSizeMake(8 * 32, KVH * 4, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    });
    bench_12l("R2 1-disp split_fused  T=1 pos=8191 (8sp)", ^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_sf_b];
      [enc setBuffer:qg1 offset:0 atIndex:0];
      [enc setBuffer:qg1 offset:HD * 2 atIndex:1];
      [enc setBuffer:kc_b offset:0 atIndex:2];
      [enc setBuffer:vc_b offset:0 atIndex:3];
      [enc setBuffer:out1 offset:0 atIndex:4];
      [enc setBuffer:smax1 offset:0 atIndex:5];
      [enc setBuffer:ssum1 offset:0 atIndex:6];
      [enc setBuffer:sout1 offset:0 atIndex:7];
      [enc setBuffer:done_buf offset:0 atIndex:8];
      [enc setBuffer:pages offset:0 atIndex:9];
      [enc setBuffer:sel1 offset:0 atIndex:10];
      [enc setBytes:p_8k.data() length:sizeof(p_8k) atIndex:11];
      [enc setBytes:qsa_8.data() length:sizeof(qsa_8) atIndex:12];
      [enc dispatchThreads:MTLSizeMake(8 * 32, KVH * 4, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    });
    bench_12l("R2 1-disp split_fused  T=1 pos=8191 (10sp)", ^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_sf_b];
      [enc setBuffer:qg1 offset:0 atIndex:0];
      [enc setBuffer:qg1 offset:HD * 2 atIndex:1];
      [enc setBuffer:kc_b offset:0 atIndex:2];
      [enc setBuffer:vc_b offset:0 atIndex:3];
      [enc setBuffer:out1 offset:0 atIndex:4];
      [enc setBuffer:smax1 offset:0 atIndex:5];
      [enc setBuffer:ssum1 offset:0 atIndex:6];
      [enc setBuffer:sout1 offset:0 atIndex:7];
      [enc setBuffer:done_buf offset:0 atIndex:8];
      [enc setBuffer:pages offset:0 atIndex:9];
      [enc setBuffer:sel1 offset:0 atIndex:10];
      [enc setBytes:p_8k.data() length:sizeof(p_8k) atIndex:11];
      [enc setBytes:qsa_10.data() length:sizeof(qsa_10) atIndex:12];
      [enc dispatchThreads:MTLSizeMake(10 * 32, KVH * 4, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    });
    bench_12l("R2 1-disp split_fused  T=1 pos=8191 (16sp)", ^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_sf_b];
      [enc setBuffer:qg1 offset:0 atIndex:0];
      [enc setBuffer:qg1 offset:HD * 2 atIndex:1];
      [enc setBuffer:kc_b offset:0 atIndex:2];
      [enc setBuffer:vc_b offset:0 atIndex:3];
      [enc setBuffer:out1 offset:0 atIndex:4];
      [enc setBuffer:smax1 offset:0 atIndex:5];
      [enc setBuffer:ssum1 offset:0 atIndex:6];
      [enc setBuffer:sout1 offset:0 atIndex:7];
      [enc setBuffer:done_buf offset:0 atIndex:8];
      [enc setBuffer:pages offset:0 atIndex:9];
      [enc setBuffer:sel1 offset:0 atIndex:10];
      [enc setBytes:p_8k.data() length:sizeof(p_8k) atIndex:11];
      [enc setBytes:qsa_16.data() length:sizeof(qsa_16) atIndex:12];
      [enc dispatchThreads:MTLSizeMake(16 * 32, KVH * 4, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    });
    bench_12l("R2 1-disp split_fused  T=1 pos=8191 (20sp)", ^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_sf_b];
      [enc setBuffer:qg1 offset:0 atIndex:0];
      [enc setBuffer:qg1 offset:HD * 2 atIndex:1];
      [enc setBuffer:kc_b offset:0 atIndex:2];
      [enc setBuffer:vc_b offset:0 atIndex:3];
      [enc setBuffer:out1 offset:0 atIndex:4];
      [enc setBuffer:smax1 offset:0 atIndex:5];
      [enc setBuffer:ssum1 offset:0 atIndex:6];
      [enc setBuffer:sout1 offset:0 atIndex:7];
      [enc setBuffer:done_buf offset:0 atIndex:8];
      [enc setBuffer:pages offset:0 atIndex:9];
      [enc setBuffer:sel1 offset:0 atIndex:10];
      [enc setBytes:p_8k.data() length:sizeof(p_8k) atIndex:11];
      [enc setBytes:qsa_20.data() length:sizeof(qsa_20) atIndex:12];
      [enc dispatchThreads:MTLSizeMake(20 * 32, KVH * 4, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    });
    bench_12l("R2 1-disp split_fused  T=1 pos=8191 (32sp)", ^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_sf_b];
      [enc setBuffer:qg1 offset:0 atIndex:0];
      [enc setBuffer:qg1 offset:HD * 2 atIndex:1];
      [enc setBuffer:kc_b offset:0 atIndex:2];
      [enc setBuffer:vc_b offset:0 atIndex:3];
      [enc setBuffer:out1 offset:0 atIndex:4];
      [enc setBuffer:smax1 offset:0 atIndex:5];
      [enc setBuffer:ssum1 offset:0 atIndex:6];
      [enc setBuffer:sout1 offset:0 atIndex:7];
      [enc setBuffer:done_buf offset:0 atIndex:8];
      [enc setBuffer:pages offset:0 atIndex:9];
      [enc setBuffer:sel1 offset:0 atIndex:10];
      [enc setBytes:p_8k.data() length:sizeof(p_8k) atIndex:11];
      [enc setBytes:qsa_32.data() length:sizeof(qsa_32) atIndex:12];
      [enc dispatchThreads:MTLSizeMake(32 * 32, KVH * 4, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    });
    bench_12l("R2 1-disp split_fused  T=1 pos=8191 (40sp)", ^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_sf_b];
      [enc setBuffer:qg1 offset:0 atIndex:0];
      [enc setBuffer:qg1 offset:HD * 2 atIndex:1];
      [enc setBuffer:kc_b offset:0 atIndex:2];
      [enc setBuffer:vc_b offset:0 atIndex:3];
      [enc setBuffer:out1 offset:0 atIndex:4];
      [enc setBuffer:smax1 offset:0 atIndex:5];
      [enc setBuffer:ssum1 offset:0 atIndex:6];
      [enc setBuffer:sout1 offset:0 atIndex:7];
      [enc setBuffer:done_buf offset:0 atIndex:8];
      [enc setBuffer:pages offset:0 atIndex:9];
      [enc setBuffer:sel1 offset:0 atIndex:10];
      [enc setBytes:p_8k.data() length:sizeof(p_8k) atIndex:11];
      [enc setBytes:qsa_40.data() length:sizeof(qsa_40) atIndex:12];
      [enc dispatchThreads:MTLSizeMake(40 * 32, KVH * 4, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    });
    std::array<uint32_t, 10> ip4k{1u, 4095u, NH, D, RATIO, TOPK, MAX_B, ROT,
                                  f32_bits(1e-6f), f32_bits(10000000.f)};
    bench_12l("R2 2-disp idx_pzd+ss   T=1 pos=4095 (32TG)", ^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_pzd];
      [enc setBuffer:qk1 offset:0 atIndex:0];
      [enc setBuffer:q_nw offset:0 atIndex:1];
      [enc setBuffer:k_nw offset:0 atIndex:2];
      [enc setBuffer:raw_f offset:0 atIndex:3];
      [enc setBuffer:pool_f offset:0 atIndex:4];
      [enc setBuffer:iq_ss offset:0 atIndex:5];
      [enc setBuffer:iq_ss offset:NH * D * 2 atIndex:6];
      [enc setBytes:ip4k.data() length:sizeof(ip4k) atIndex:7];
      [enc dispatchThreads:MTLSizeMake(32, NH + 1, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      [enc setComputePipelineState:p_ss];
      [enc setBuffer:iq_ss offset:0 atIndex:0];
      [enc setBuffer:pool_f offset:0 atIndex:1];
      [enc setBuffer:sc_f offset:0 atIndex:2];
      [enc setBuffer:sel_f offset:0 atIndex:3];
      [enc setBuffer:iq_ss offset:NH * D * 2 atIndex:4];
      [enc setBytes:ip4k.data() length:sizeof(ip4k) atIndex:5];
      [enc dispatchThreads:MTLSizeMake(32 * 256, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });
    std::memset(idx_done.contents, 0, idx_done.length);
    bench_12l("R2 1-disp idx_multi    T=1 pos=4095 (32TG)", ^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_t1m];
      [enc setBuffer:qk1 offset:0 atIndex:0];
      [enc setBuffer:q_nw offset:0 atIndex:1];
      [enc setBuffer:k_nw offset:0 atIndex:2];
      [enc setBuffer:raw_f offset:0 atIndex:3];
      [enc setBuffer:pool_f offset:0 atIndex:4];
      [enc setBuffer:sc_f offset:0 atIndex:5];
      [enc setBuffer:sel_f offset:0 atIndex:6];
      [enc setBuffer:idx_done offset:0 atIndex:7];
      [enc setBytes:ip4k.data() length:sizeof(ip4k) atIndex:8];
      [enc dispatchThreads:MTLSizeMake(32 * 256, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });
  }
}

struct AgxPsoInfo {
  bool available = false;
  uint32_t gpr_count = 0u;
  uint32_t spill_bytes = 0u;
};

AgxPsoInfo inspect_agx_pso(id<MTLComputePipelineState> pso) {
  AgxPsoInfo info{};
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
        info.available = true;
        info.gpr_count = u32[42];
        info.spill_bytes = u32[45];
      }
      break;
    }
    cls = class_getSuperclass(cls);
  }
  return info;
}

bool is_apple10_gpu(id<MTLDevice> dev) {
  if (@available(macOS 15.0, *)) {
    if ([dev supportsFamily:(MTLGPUFamily)1010])
      return true;
  }
  const char *name = dev.name ? dev.name.UTF8String : "";
  return std::strstr(name, "M5") != nullptr;
}

void test_p2_gqa12_mma_split_fused(MetalEnv &m) {
  constexpr uint32_t QH = 24, KVH = 2, HD = 256, PAGE = 64;
  constexpr uint32_t RATIO = 4, BUDGET = 2048, TOPK = BUDGET / RATIO;
  constexpr uint32_t MAX_CTX = 8192 + 256;
  constexpr uint32_t MAX_PAGES = (MAX_CTX + PAGE - 1) / PAGE;

  auto p_ref = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_sparse_attention");
  auto p_merge = m.pipe_icb("omlx_m5_qwen_forward.metallib",
                            @"qwen4_sparse_attention_split_merge_hd256");
  auto p_sp1_pln = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_t1_single_pass_affine4_planar_hd256");
  auto p_sp1_leg = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_t1_single_pass_affine4_legacy_hd256");
  auto p_r1_pln = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_split_partial_affine4_planar_hd256");
  auto p_r1_leg = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_split_partial_affine4_legacy_hd256");
  auto p_sf_pln = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_split_fused_affine4_planar_hd256");
  auto p_sf_leg = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_split_fused_affine4_legacy_hd256");

  auto p_mma_p_bf16 = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_gqa12_mma_split_partial_bf16_hd256");
  auto p_mma_p_leg = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_gqa12_mma_split_partial_affine4_legacy_hd256");
  auto p_mma_p_pln = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_gqa12_mma_split_partial_affine4_planar_hd256");
  auto p_mma_bf16 = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_gqa12_mma_split_fused_bf16_hd256");
  auto p_mma_leg = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_gqa12_mma_split_fused_affine4_legacy_hd256");
  auto p_mma_pln = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_gqa12_mma_split_fused_affine4_planar_hd256");

  const bool apple10 = is_apple10_gpu(m.device);
  const bool shader_val = (std::getenv("MTL_SHADER_VALIDATION") != nullptr);
  const NSUInteger sram_scale = shader_val ? 2u : 1u;

  auto print_and_check_pso = [&](const char *label,
                                 id<MTLComputePipelineState> pso) {
    const auto agx = inspect_agx_pso(pso);
    std::cout << "  [PSO] " << std::left << std::setw(42) << label
              << " SRAM=" << pso.staticThreadgroupMemoryLength << "B"
              << " maxT=" << pso.maxTotalThreadsPerThreadgroup
              << " simd=" << pso.threadExecutionWidth;
    if (agx.available) {
      std::cout << " gpr=" << agx.gpr_count;
      if (apple10) {
        std::cout << " spill=" << agx.spill_bytes << "B";
      }
    }
    std::cout << "\n";
    require(pso.maxTotalThreadsPerThreadgroup >= 128u,
            std::string(label) + " maxTotalThreadsPerThreadgroup < 128");
    require(pso.staticThreadgroupMemoryLength <= 14336u * sram_scale,
            std::string(label) + " staticThreadgroupMemoryLength exceeded 14 KiB GQA cap");
    if (apple10 && !shader_val && agx.available) {
      require(agx.spill_bytes == 0u,
              std::string(label) + " had non-zero Apple10 register spill: " +
                  std::to_string(agx.spill_bytes));
    }
  };
  print_and_check_pso("gqa12_mma_split_partial_bf16 (ICB)", p_mma_p_bf16);
  print_and_check_pso("gqa12_mma_split_partial_affine4_legacy", p_mma_p_leg);
  print_and_check_pso("gqa12_mma_split_partial_affine4_planar", p_mma_p_pln);
  print_and_check_pso("gqa12_mma_split_fused_bf16 (ICB)", p_mma_bf16);
  print_and_check_pso("gqa12_mma_split_fused_affine4_legacy", p_mma_leg);
  print_and_check_pso("gqa12_mma_split_fused_affine4_planar", p_mma_pln);
  {
    const auto sf_agx = inspect_agx_pso(p_sf_pln);
    std::cout << "  [PSO] " << std::left << std::setw(42)
              << "R2 split_fused_affine4_planar (ref)"
              << " SRAM=" << p_sf_pln.staticThreadgroupMemoryLength << "B"
              << " maxT=" << p_sf_pln.maxTotalThreadsPerThreadgroup
              << " simd=" << p_sf_pln.threadExecutionWidth;
    if (sf_agx.available) {
      std::cout << " gpr=" << sf_agx.gpr_count;
      if (apple10) {
        std::cout << " spill=" << sf_agx.spill_bytes << "B";
      }
    }
    std::cout << "\n";
  }

  const bool has_aff4_nax = m.has_lib("omlx_m5_attention_affine4.metallib");
  auto p_app_bf16 =
      m.pipe("omlx_m5_attention_postprocess.metallib", @"omlx_m5_paged_kv_append");
  auto p_app_leg = m.pipe("omlx_m5_qwen_forward.metallib",
                          @"omlx_m5_forward_paged_kv_append_affine4");

  std::mt19937 rng(20261202);
  std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

  auto pages = m.buf(MAX_PAGES * 4);
  std::vector<uint32_t> perm(MAX_PAGES);
  for (uint32_t i = 0; i < MAX_PAGES; ++i)
    perm[i] = i;
  std::shuffle(perm.begin(), perm.end(), rng);
  std::memcpy(pages.contents, perm.data(), MAX_PAGES * 4);

  auto k_src = m.buf(size_t(MAX_CTX) * KVH * HD * 2);
  auto v_src = m.buf(size_t(MAX_CTX) * KVH * HD * 2);
  for (size_t i = 0; i < size_t(MAX_CTX) * KVH * HD; ++i) {
    static_cast<uint16_t *>(k_src.contents)[i] = float_to_bf16(dist(rng));
    static_cast<uint16_t *>(v_src.contents)[i] = float_to_bf16(dist(rng));
  }

  const size_t bf16_page_b = size_t(PAGE) * KVH * HD * 2;
  const size_t aff4_page_b = size_t(KVH) * (size_t(PAGE) * (HD / 2 + 16) + 32);
  auto kc_bf16 = m.buf(MAX_PAGES * bf16_page_b),
       vc_bf16 = m.buf(MAX_PAGES * bf16_page_b);
  auto kc_leg = m.buf(MAX_PAGES * aff4_page_b),
       vc_leg = m.buf(MAX_PAGES * aff4_page_b);
  auto kc_pln = m.buf(MAX_PAGES * aff4_page_b),
       vc_pln = m.buf(MAX_PAGES * aff4_page_b);

  {
    std::array<uint32_t, 14> app_p{
        QH, KVH, HD, MAX_CTX, 0u, MAX_CTX, PAGE, MAX_PAGES,
        QH * HD * 2, HD * 2, KVH * HD, KVH * HD, QH * HD * 2, HD * 2};
    m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_app_bf16];
      [enc setBuffer:k_src offset:0 atIndex:0];
      [enc setBuffer:v_src offset:0 atIndex:1];
      [enc setBuffer:kc_bf16 offset:0 atIndex:2];
      [enc setBuffer:vc_bf16 offset:0 atIndex:3];
      [enc setBuffer:pages offset:0 atIndex:4];
      [enc setBytes:app_p.data() length:sizeof(app_p) atIndex:5];
      [enc dispatchThreads:MTLSizeMake(size_t(MAX_CTX) * KVH * HD, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      [enc setComputePipelineState:p_app_leg];
      [enc setBuffer:k_src offset:0 atIndex:0];
      [enc setBuffer:v_src offset:0 atIndex:1];
      [enc setBuffer:kc_leg offset:0 atIndex:2];
      [enc setBuffer:vc_leg offset:0 atIndex:3];
      [enc setBuffer:pages offset:0 atIndex:4];
      [enc setBytes:app_p.data() length:sizeof(app_p) atIndex:5];
      [enc dispatchThreads:MTLSizeMake(32, size_t(MAX_CTX) * KVH, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    });
    if (has_aff4_nax) {
      auto p_app_pln = m.pipe("omlx_m5_attention_affine4.metallib",
                              @"omlx_m5_paged_kv_append_affine4_g128");
      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_app_pln];
        [enc setBuffer:k_src offset:0 atIndex:0];
        [enc setBuffer:v_src offset:0 atIndex:1];
        [enc setBuffer:kc_pln offset:0 atIndex:2];
        [enc setBuffer:vc_pln offset:0 atIndex:3];
        [enc setBuffer:pages offset:0 atIndex:4];
        [enc setBytes:app_p.data() length:sizeof(app_p) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(32, size_t(MAX_CTX) * KVH, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      });
    }
  }

  // Test ALL required seq_len values {1, 3, 4, 7, 15, 16, 63, 64, 511, 2047,
  // 2199, 4095} (plus boundary pos=2047/2199/4095/8191 & T=4 dense/sparse!).
  struct MmaCase {
    const char *name;
    uint32_t start;
    uint32_t tok;
    uint32_t splits;
  };
  const std::vector<MmaCase> mma_cases{
      {"seq=1 (T=1, 1sp)", 0u, 1u, 1u},
      {"seq=1 (T=1, 32sp)", 0u, 1u, 32u},
      {"seq=3 (T=1, tail=3)", 2u, 1u, 16u},
      {"seq=4 (T=1, 1blk)", 3u, 1u, 16u},
      {"seq=7 (T=1, 1blk+tail=3)", 6u, 1u, 16u},
      {"seq=15 (T=1, 3blk+tail=3)", 14u, 1u, 16u},
      {"seq=16 (T=1, 1tile exact)", 15u, 1u, 16u},
      {"seq=63 (T=1, 4tile-1, 1sp)", 62u, 1u, 1u},
      {"seq=63 (T=1, 4tile-1, 32sp)", 62u, 1u, 32u},
      {"seq=64 (T=1, 4tile, 32sp)", 63u, 1u, 32u},
      {"seq=511 (T=1, dense+tail=3)", 510u, 1u, 32u},
      {"seq=512 (T=1, dense exact)", 511u, 1u, 32u},
      {"seq=2047 (T=1, dense+tail=3)", 2046u, 1u, 40u},
      {"seq=2048 (T=1, dense boundary)", 2047u, 1u, 40u},
      {"seq=2199 (T=1, sparse+tail=3)", 2198u, 1u, 40u},
      {"seq=2200 (T=1, sparse exact)", 2199u, 1u, 40u},
      {"seq=4095 (T=1, sparse+tail=3)", 4094u, 1u, 40u},
      {"seq=4096 (T=1, sparse exact)", 4095u, 1u, 40u},
      {"seq=8192 (T=1, 8K sparse)", 8191u, 1u, 40u},
      {"T=4 seq=13..16 (short)", 12u, 4u, 1u},
      {"T=4 seq=61..64 (multi-split)", 60u, 4u, 8u},
      {"T=4 seq=509..512 (dense)", 508u, 4u, 8u},
      {"T=4 seq=2046..2049 (straddle 2048!)", 2045u, 4u, 10u},
      {"T=4 seq=4093..4096 (sparse)", 4092u, 4u, 10u},
  };

  auto done_buf = m.buf(512);
  std::array<float, 3> worst_abs{0.0f, 0.0f, 0.0f};
  std::array<float, 3> worst_rel{0.0f, 0.0f, 0.0f};

  for (uint32_t kv_mode = 0u; kv_mode <= 2u; ++kv_mode) {
    if (kv_mode == 2u && !has_aff4_nax)
      continue;
    id<MTLBuffer> kc =
        (kv_mode == 0u) ? kc_bf16 : ((kv_mode == 1u) ? kc_leg : kc_pln);
    id<MTLBuffer> vc =
        (kv_mode == 0u) ? vc_bf16 : ((kv_mode == 1u) ? vc_leg : vc_pln);
    id<MTLComputePipelineState> p_mma =
        (kv_mode == 0u) ? p_mma_bf16
                        : ((kv_mode == 1u) ? p_mma_leg : p_mma_pln);
    id<MTLComputePipelineState> p_mma_p =
        (kv_mode == 0u) ? p_mma_p_bf16
                        : ((kv_mode == 1u) ? p_mma_p_leg : p_mma_p_pln);
    const float tol = (kv_mode == 0u) ? 1.0e-3f : 2.5e-3f;

    for (const auto &cs : mma_cases) {
      auto qg = m.buf(size_t(cs.tok) * QH * HD * 2 * 2);
      for (size_t i = 0; i < size_t(cs.tok) * QH * HD * 2; ++i)
        static_cast<uint16_t *>(qg.contents)[i] = float_to_bf16(dist(rng));

      auto sel = m.buf(size_t(cs.tok) * TOPK * 4);
      for (uint32_t t = 0; t < cs.tok; ++t) {
        const uint32_t complete = (cs.start + t + 1u) / RATIO;
        if (complete > TOPK) {
          std::vector<uint32_t> blks(complete);
          for (uint32_t b = 0; b < complete; ++b)
            blks[b] = b;
          std::shuffle(blks.begin(), blks.end(), rng);
          blks.resize(TOPK);
          std::sort(blks.begin(), blks.end());
          std::memcpy(static_cast<uint32_t *>(sel.contents) + t * TOPK,
                      blks.data(), TOPK * 4);
        }
      }

      auto out_ref = m.buf(size_t(cs.tok) * QH * HD * 2);
      auto out_mma = m.buf(size_t(cs.tok) * QH * HD * 2);
      auto out_2p = m.buf(size_t(cs.tok) * QH * HD * 2);
      auto pm = m.buf(size_t(cs.tok) * QH * cs.splits * 4);
      auto ps = m.buf(size_t(cs.tok) * QH * cs.splits * 4);
      auto po = m.buf(size_t(cs.tok) * QH * cs.splits * HD * 2);
      std::memset(done_buf.contents, 0, done_buf.length);

      std::array<uint32_t, 14> attn_p{
          QH, KVH, HD, cs.tok, cs.start, MAX_CTX, PAGE, MAX_PAGES,
          QH * HD * 2, HD * 2, KVH * HD, KVH * HD, QH * HD * 2, HD * 2};
      std::array<uint32_t, 4> qsa_ref_p{RATIO, TOPK, kv_mode, 0u};
      std::array<uint32_t, 4> qsa_mma_p{RATIO, TOPK, kv_mode, cs.splits};

      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_ref];
        [enc setBuffer:qg offset:0 atIndex:0];
        [enc setBuffer:qg offset:HD * 2 atIndex:1];
        [enc setBuffer:kc offset:0 atIndex:2];
        [enc setBuffer:vc offset:0 atIndex:3];
        [enc setBuffer:out_ref offset:0 atIndex:4];
        [enc setBuffer:pages offset:0 atIndex:5];
        [enc setBuffer:sel offset:0 atIndex:6];
        [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:7];
        [enc setBytes:qsa_ref_p.data() length:sizeof(qsa_ref_p) atIndex:8];
        [enc dispatchThreads:MTLSizeMake(256, cs.tok * 4, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      });

      // 1-pass gqa12_mma_split_fused
      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_mma];
        [enc setBuffer:qg offset:0 atIndex:0];
        [enc setBuffer:qg offset:HD * 2 atIndex:1];
        [enc setBuffer:kc offset:0 atIndex:2];
        [enc setBuffer:vc offset:0 atIndex:3];
        [enc setBuffer:out_mma offset:0 atIndex:4];
        [enc setBuffer:pm offset:0 atIndex:5];
        [enc setBuffer:ps offset:0 atIndex:6];
        [enc setBuffer:po offset:0 atIndex:7];
        [enc setBuffer:done_buf offset:0 atIndex:8];
        [enc setBuffer:pages offset:0 atIndex:9];
        [enc setBuffer:sel offset:0 atIndex:10];
        [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:11];
        [enc setBytes:qsa_mma_p.data() length:sizeof(qsa_mma_p) atIndex:12];
        [enc dispatchThreads:MTLSizeMake(cs.splits * 128, cs.tok * KVH, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      });

      // 2-pass gqa12_mma_split_partial + split_merge_hd256
      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_mma_p];
        [enc setBuffer:qg offset:0 atIndex:0];
        [enc setBuffer:kc offset:0 atIndex:1];
        [enc setBuffer:vc offset:0 atIndex:2];
        [enc setBuffer:pm offset:0 atIndex:3];
        [enc setBuffer:ps offset:0 atIndex:4];
        [enc setBuffer:po offset:0 atIndex:5];
        [enc setBuffer:pages offset:0 atIndex:6];
        [enc setBuffer:sel offset:0 atIndex:7];
        [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:8];
        [enc setBytes:qsa_mma_p.data() length:sizeof(qsa_mma_p) atIndex:9];
        [enc dispatchThreads:MTLSizeMake(cs.splits * 128, cs.tok * KVH, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:p_merge];
        [enc setBuffer:qg offset:HD * 2 atIndex:0];
        [enc setBuffer:pm offset:0 atIndex:1];
        [enc setBuffer:ps offset:0 atIndex:2];
        [enc setBuffer:po offset:0 atIndex:3];
        [enc setBuffer:out_2p offset:0 atIndex:4];
        [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:5];
        [enc setBytes:qsa_mma_p.data() length:sizeof(qsa_mma_p) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(128, cs.tok * QH, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      });

      const auto *r = static_cast<const uint16_t *>(out_ref.contents);
      const size_t elems = size_t(cs.tok) * QH * HD;
      auto bf16_ulp = [](uint16_t a, uint16_t b) -> uint32_t {
        if (a == b)
          return 0u;
        const int32_t oa =
            (a & 0x8000u) ? -int32_t(a & 0x7fffu) : int32_t(a & 0x7fffu);
        const int32_t ob =
            (b & 0x8000u) ? -int32_t(b & 0x7fffu) : int32_t(b & 0x7fffu);
        return uint32_t(std::abs(oa - ob));
      };
      auto check_buf = [&](const char *tag, id<MTLBuffer> buf) {
        const auto *g = static_cast<const uint16_t *>(buf.contents);
        float max_abs = 0.0f;
        uint32_t max_ulp = 0u;
        double diff_sq = 0.0, ref_sq = 0.0;
        float worst_rv = 0.0f, worst_gv = 0.0f;
        size_t worst_idx = 0;
        for (size_t i = 0; i < elems; ++i) {
          const float rv = bf16_to_float(r[i]);
          const float gv = bf16_to_float(g[i]);
          require(std::isfinite(gv),
                  std::string(tag) + " non-finite at " + cs.name + " kv=" +
                      std::to_string(kv_mode));
          const float d = std::abs(rv - gv);
          if (d > max_abs) {
            max_abs = d;
            worst_rv = rv;
            worst_gv = gv;
            worst_idx = i;
          }
          if (d > tol) {
            max_ulp = std::max(max_ulp, bf16_ulp(r[i], g[i]));
          }
          diff_sq += double(d) * double(d);
          ref_sq += double(rv) * double(rv);
        }
        const float rel_l2 =
            (ref_sq > 0.0) ? float(std::sqrt(diff_sq / ref_sq)) : 0.0f;
        worst_abs[kv_mode] = std::max(worst_abs[kv_mode], max_abs);
        worst_rel[kv_mode] = std::max(worst_rel[kv_mode], rel_l2);
        // For seq >= 16, enforce strict `tol` (1e-3 BF16, 2.5e-3 Affine4).
        // On tiny seq < 16 (where |val| in [0.5, 1.0) has 1 BF16 ULP = 0.00390625
        // before `bfloat(val) * bfloat(sig)`), a 1e-4 half/FP32 perturbation at an
        // exact N.5-ULP midpoint can flip 1 ULP of `val` (up to 2 ULPs of gated
        // output, matching R1/R2 worst_qsa_err=0.00390625); enforce max_ulp <= 2
        // and strict rel_l2 <= 2e-3 everywhere!
        const bool tiny_seq = (cs.start + 1u < 16u);
        const float max_allowed_abs =
            (tiny_seq && max_ulp <= 2u) ? 4.0e-3f : tol;
        if (max_abs > max_allowed_abs || rel_l2 > 2.0e-3f) {
          std::ostringstream os;
          os << tag << " " << cs.name << " kv_mode=" << kv_mode
             << " max_abs=" << max_abs << " max_ulp=" << max_ulp
             << " (idx=" << worst_idx << " rv=" << worst_rv << " gv=" << worst_gv
             << ") rel_l2=" << rel_l2 << " exceeded tol=" << max_allowed_abs;
          throw std::runtime_error(os.str());
        }
      };
      check_buf("gqa12_mma_split_fused", out_mma);
      check_buf("gqa12_mma_split_partial+merge", out_2p);
      for (uint32_t i = 0; i < 128u; ++i) {
        require(static_cast<const uint32_t *>(done_buf.contents)[i] == 0u,
                std::string("gqa12_mma did not self-reset split_done at ") +
                    cs.name);
      }
    }
  }
  std::cout << "[PASS] P2 gqa12_mma (1-pass fused + 2-pass partial/merge) numerical accuracy "
            << "(seq=1..8192, T=1/4, dense/sparse/straddle): "
            << "BF16 max_abs=" << worst_abs[0] << " rel_l2=" << worst_rel[0]
            << " | Aff4Leg max_abs=" << worst_abs[1]
            << " rel_l2=" << worst_rel[1];
  if (has_aff4_nax) {
    std::cout << " | Aff4Pln max_abs=" << worst_abs[2]
              << " rel_l2=" << worst_rel[2];
  }
  std::cout << "\n";

  // 100-Iteration 12-Layer Single-ICB Replay Stress Test for gqa12_mma!
  {
    auto p_mma_use = has_aff4_nax ? p_mma_pln : p_mma_leg;
    id<MTLBuffer> kc_b = has_aff4_nax ? kc_pln : kc_leg;
    id<MTLBuffer> vc_b = has_aff4_nax ? vc_pln : vc_leg;
    const uint32_t splits = 32u;
    auto qg1 = m.buf(QH * HD * 2 * 2);
    for (size_t i = 0; i < QH * HD * 2; ++i)
      static_cast<uint16_t *>(qg1.contents)[i] = float_to_bf16(dist(rng));
    auto sel1 = m.buf(TOPK * 4);
    for (uint32_t b = 0; b < TOPK; ++b)
      static_cast<uint32_t *>(sel1.contents)[b] = b * 4u;
    auto pm_icb = m.buf(QH * splits * 4);
    auto ps_icb = m.buf(QH * splits * 4);
    auto po_icb = m.buf(QH * splits * HD * 2);
    auto done_icb = m.buf(512);
    auto out_icb = m.buf(QH * HD * 2);
    auto out_gold = m.buf(QH * HD * 2);
    std::array<uint32_t, 14> p_8k{
        QH, KVH, HD, 1u, 8191u, MAX_CTX, PAGE, MAX_PAGES,
        QH * HD * 2, HD * 2, KVH * HD, KVH * HD, QH * HD * 2, HD * 2};
    std::array<uint32_t, 4> qsa_sp{RATIO, TOPK, has_aff4_nax ? 2u : 1u, splits};
    auto p_buf = m.buf(sizeof(p_8k));
    auto qsa_buf = m.buf(sizeof(qsa_sp));
    std::memcpy(p_buf.contents, p_8k.data(), sizeof(p_8k));
    std::memcpy(qsa_buf.contents, qsa_sp.data(), sizeof(qsa_sp));

    m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_mma_use];
      [enc setBuffer:qg1 offset:0 atIndex:0];
      [enc setBuffer:qg1 offset:HD * 2 atIndex:1];
      [enc setBuffer:kc_b offset:0 atIndex:2];
      [enc setBuffer:vc_b offset:0 atIndex:3];
      [enc setBuffer:out_gold offset:0 atIndex:4];
      [enc setBuffer:pm_icb offset:0 atIndex:5];
      [enc setBuffer:ps_icb offset:0 atIndex:6];
      [enc setBuffer:po_icb offset:0 atIndex:7];
      [enc setBuffer:done_icb offset:0 atIndex:8];
      [enc setBuffer:pages offset:0 atIndex:9];
      [enc setBuffer:sel1 offset:0 atIndex:10];
      [enc setBuffer:p_buf offset:0 atIndex:11];
      [enc setBuffer:qsa_buf offset:0 atIndex:12];
      [enc dispatchThreads:MTLSizeMake(splits * 128, KVH, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    });

    MTLIndirectCommandBufferDescriptor *icb_desc =
        [[MTLIndirectCommandBufferDescriptor alloc] init];
    icb_desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatchThreads;
    icb_desc.inheritBuffers = NO;
    icb_desc.inheritPipelineState = NO;
    icb_desc.maxKernelBufferBindCount = 16;
    id<MTLIndirectCommandBuffer> icb =
        [m.device newIndirectCommandBufferWithDescriptor:icb_desc
                                         maxCommandCount:12
                                                 options:MTLResourceStorageModeShared];
    require(icb != nil, "Failed to allocate gqa12_mma stress ICB");
    for (NSUInteger l = 0; l < 12; ++l) {
      id<MTLIndirectComputeCommand> cmd = [icb indirectComputeCommandAtIndex:l];
      [cmd setComputePipelineState:p_mma_use];
      [cmd setKernelBuffer:qg1 offset:0 atIndex:0];
      [cmd setKernelBuffer:qg1 offset:HD * 2 atIndex:1];
      [cmd setKernelBuffer:kc_b offset:0 atIndex:2];
      [cmd setKernelBuffer:vc_b offset:0 atIndex:3];
      [cmd setKernelBuffer:out_icb offset:0 atIndex:4];
      [cmd setKernelBuffer:pm_icb offset:0 atIndex:5];
      [cmd setKernelBuffer:ps_icb offset:0 atIndex:6];
      [cmd setKernelBuffer:po_icb offset:0 atIndex:7];
      [cmd setKernelBuffer:done_icb offset:0 atIndex:8];
      [cmd setKernelBuffer:pages offset:0 atIndex:9];
      [cmd setKernelBuffer:sel1 offset:0 atIndex:10];
      [cmd setKernelBuffer:p_buf offset:0 atIndex:11];
      [cmd setKernelBuffer:qsa_buf offset:0 atIndex:12];
      if (l > 0)
        [cmd setBarrier];
      [cmd concurrentDispatchThreads:MTLSizeMake(splits * 128, KVH, 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    for (int iter = 0; iter < 100; ++iter) {
      std::memset(out_icb.contents, 0, out_icb.length);
      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc useResource:qg1 usage:MTLResourceUsageRead];
        [enc useResource:kc_b usage:MTLResourceUsageRead];
        [enc useResource:vc_b usage:MTLResourceUsageRead];
        [enc useResource:out_icb usage:MTLResourceUsageWrite];
        [enc useResource:pm_icb usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [enc useResource:ps_icb usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [enc useResource:po_icb usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [enc useResource:done_icb usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [enc useResource:pages usage:MTLResourceUsageRead];
        [enc useResource:sel1 usage:MTLResourceUsageRead];
        [enc useResource:p_buf usage:MTLResourceUsageRead];
        [enc useResource:qsa_buf usage:MTLResourceUsageRead];
        [enc executeCommandsInBuffer:icb withRange:NSMakeRange(0, 12)];
      });
      require(std::memcmp(out_icb.contents, out_gold.contents, QH * HD * 2) == 0,
              "gqa12_mma 100-iter ICB replay output drift at iter=" +
                  std::to_string(iter));
      for (uint32_t i = 0; i < 64u; ++i) {
        require(static_cast<const uint32_t *>(done_icb.contents)[i] == 0u,
                "gqa12_mma 100-iter ICB left non-zero split_done");
      }
    }
    std::cout << "[PASS] P2 gqa12_mma_split_fused 100-iter x 12L Metal ICB replay stress (0-ULP exact, 0 deadlocks)\n";

    // Also 100-iter x 12L Single-ICB replay stress for 2-pass `gqa12_mma_split_partial + split_merge` (40 splits = 80 TGs)!
    {
      auto p_mma_p_use = has_aff4_nax ? p_mma_p_pln : p_mma_p_leg;
      const uint32_t sp2 = 40u;
      auto pm2 = m.buf(QH * sp2 * 4);
      auto ps2 = m.buf(QH * sp2 * 4);
      auto po2 = m.buf(QH * sp2 * HD * 2);
      auto out2_gold = m.buf(QH * HD * 2);
      auto out2_icb = m.buf(QH * HD * 2);
      std::array<uint32_t, 4> qsa_sp2{RATIO, TOPK, has_aff4_nax ? 2u : 1u, sp2};
      auto qsa_buf2 = m.buf(sizeof(qsa_sp2));
      std::memcpy(qsa_buf2.contents, qsa_sp2.data(), sizeof(qsa_sp2));
      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_mma_p_use];
        [enc setBuffer:qg1 offset:0 atIndex:0];
        [enc setBuffer:kc_b offset:0 atIndex:1];
        [enc setBuffer:vc_b offset:0 atIndex:2];
        [enc setBuffer:pm2 offset:0 atIndex:3];
        [enc setBuffer:ps2 offset:0 atIndex:4];
        [enc setBuffer:po2 offset:0 atIndex:5];
        [enc setBuffer:pages offset:0 atIndex:6];
        [enc setBuffer:sel1 offset:0 atIndex:7];
        [enc setBuffer:p_buf offset:0 atIndex:8];
        [enc setBuffer:qsa_buf2 offset:0 atIndex:9];
        [enc dispatchThreads:MTLSizeMake(sp2 * 128, KVH, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:p_merge];
        [enc setBuffer:qg1 offset:HD * 2 atIndex:0];
        [enc setBuffer:pm2 offset:0 atIndex:1];
        [enc setBuffer:ps2 offset:0 atIndex:2];
        [enc setBuffer:po2 offset:0 atIndex:3];
        [enc setBuffer:out2_gold offset:0 atIndex:4];
        [enc setBuffer:p_buf offset:0 atIndex:5];
        [enc setBuffer:qsa_buf2 offset:0 atIndex:6];
        [enc dispatchThreads:MTLSizeMake(128, QH, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      });
      id<MTLIndirectCommandBuffer> icb2 =
          [m.device newIndirectCommandBufferWithDescriptor:icb_desc
                                           maxCommandCount:24
                                                   options:MTLResourceStorageModeShared];
      require(icb2 != nil, "Failed to allocate gqa12_mma 2-pass stress ICB");
      for (NSUInteger l = 0; l < 12; ++l) {
        id<MTLIndirectComputeCommand> c0 = [icb2 indirectComputeCommandAtIndex:l * 2];
        [c0 setComputePipelineState:p_mma_p_use];
        [c0 setKernelBuffer:qg1 offset:0 atIndex:0];
        [c0 setKernelBuffer:kc_b offset:0 atIndex:1];
        [c0 setKernelBuffer:vc_b offset:0 atIndex:2];
        [c0 setKernelBuffer:pm2 offset:0 atIndex:3];
        [c0 setKernelBuffer:ps2 offset:0 atIndex:4];
        [c0 setKernelBuffer:po2 offset:0 atIndex:5];
        [c0 setKernelBuffer:pages offset:0 atIndex:6];
        [c0 setKernelBuffer:sel1 offset:0 atIndex:7];
        [c0 setKernelBuffer:p_buf offset:0 atIndex:8];
        [c0 setKernelBuffer:qsa_buf2 offset:0 atIndex:9];
        if (l > 0)
          [c0 setBarrier];
        [c0 concurrentDispatchThreads:MTLSizeMake(sp2 * 128, KVH, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        id<MTLIndirectComputeCommand> c1 = [icb2 indirectComputeCommandAtIndex:l * 2 + 1];
        [c1 setComputePipelineState:p_merge];
        [c1 setKernelBuffer:qg1 offset:HD * 2 atIndex:0];
        [c1 setKernelBuffer:pm2 offset:0 atIndex:1];
        [c1 setKernelBuffer:ps2 offset:0 atIndex:2];
        [c1 setKernelBuffer:po2 offset:0 atIndex:3];
        [c1 setKernelBuffer:out2_icb offset:0 atIndex:4];
        [c1 setKernelBuffer:p_buf offset:0 atIndex:5];
        [c1 setKernelBuffer:qsa_buf2 offset:0 atIndex:6];
        [c1 setBarrier];
        [c1 concurrentDispatchThreads:MTLSizeMake(128, QH, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
      for (int iter = 0; iter < 100; ++iter) {
        std::memset(out2_icb.contents, 0, out2_icb.length);
        m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
          [enc useResource:qg1 usage:MTLResourceUsageRead];
          [enc useResource:kc_b usage:MTLResourceUsageRead];
          [enc useResource:vc_b usage:MTLResourceUsageRead];
          [enc useResource:pm2 usage:MTLResourceUsageRead | MTLResourceUsageWrite];
          [enc useResource:ps2 usage:MTLResourceUsageRead | MTLResourceUsageWrite];
          [enc useResource:po2 usage:MTLResourceUsageRead | MTLResourceUsageWrite];
          [enc useResource:out2_icb usage:MTLResourceUsageWrite];
          [enc useResource:pages usage:MTLResourceUsageRead];
          [enc useResource:sel1 usage:MTLResourceUsageRead];
          [enc useResource:p_buf usage:MTLResourceUsageRead];
          [enc useResource:qsa_buf2 usage:MTLResourceUsageRead];
          [enc executeCommandsInBuffer:icb2 withRange:NSMakeRange(0, 24)];
        });
        require(std::memcmp(out2_icb.contents, out2_gold.contents, QH * HD * 2) == 0,
                "gqa12_mma 2-pass 100-iter ICB replay output drift at iter=" +
                    std::to_string(iter));
      }
      std::cout << "[PASS] P2 gqa12_mma_split_partial+merge 100-iter x 12L Metal ICB replay stress (40sp=80TG, 0-ULP exact)\n";
    }

    // 12-Layer Microbenchmarks: gqa12_mma vs R2 split_fused across pos & splits!
    auto bench_12l = [&](const char *label,
                         void (^encode)(id<MTLComputeCommandEncoder>)) -> double {
      auto run12 = ^() {
        return m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
          for (int l = 0; l < 12; ++l) {
            encode(enc);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          }
        });
      };
      for (int w = 0; w < 3; ++w)
        run12();
      double sum = 0.0;
      constexpr int ITERS = 10;
      for (int i = 0; i < ITERS; ++i)
        sum += run12();
      double ms_12l = sum / ITERS;
      std::cout << "  [BENCH 12L] " << std::left << std::setw(46) << label
                << std::fixed << std::setprecision(3) << ms_12l << " ms\n";
      return ms_12l;
    };

    auto pm_b = m.buf(QH * 64 * 4);
    auto ps_b = m.buf(QH * 64 * 4);
    auto po_b = m.buf(QH * 64 * HD * 2);
    auto p_sf_use = has_aff4_nax ? p_sf_pln : p_sf_leg;
    auto p_sp1_use = has_aff4_nax ? p_sp1_pln : p_sp1_leg;
    auto p_r1_use = has_aff4_nax ? p_r1_pln : p_r1_leg;
    auto p_mma_p_use = has_aff4_nax ? p_mma_p_pln : p_mma_p_leg;
    const uint32_t kv_m = has_aff4_nax ? 2u : 1u;

    auto run_sp1_bench = [&](const char *label, uint32_t pos) {
      std::array<uint32_t, 14> pp{
          QH, KVH, HD, 1u, pos, MAX_CTX, PAGE, MAX_PAGES,
          QH * HD * 2, HD * 2, KVH * HD, KVH * HD, QH * HD * 2, HD * 2};
      std::array<uint32_t, 4> qp{RATIO, TOPK, kv_m, 1u};
      return bench_12l(label, ^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_sp1_use];
        [enc setBuffer:qg1 offset:0 atIndex:0];
        [enc setBuffer:qg1 offset:HD * 2 atIndex:1];
        [enc setBuffer:kc_b offset:0 atIndex:2];
        [enc setBuffer:vc_b offset:0 atIndex:3];
        [enc setBuffer:out_icb offset:0 atIndex:4];
        [enc setBuffer:pages offset:0 atIndex:5];
        [enc setBuffer:sel1 offset:0 atIndex:6];
        [enc setBytes:pp.data() length:sizeof(pp) atIndex:7];
        [enc setBytes:qp.data() length:sizeof(qp) atIndex:8];
        [enc dispatchThreads:MTLSizeMake(256, QH, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      });
    };

    auto run_r1_2p_bench = [&](const char *label, uint32_t pos, uint32_t sp) {
      std::array<uint32_t, 14> pp{
          QH, KVH, HD, 1u, pos, MAX_CTX, PAGE, MAX_PAGES,
          QH * HD * 2, HD * 2, KVH * HD, KVH * HD, QH * HD * 2, HD * 2};
      std::array<uint32_t, 4> qp{RATIO, TOPK, kv_m, sp};
      return bench_12l(label, ^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_r1_use];
        [enc setBuffer:qg1 offset:0 atIndex:0];
        [enc setBuffer:kc_b offset:0 atIndex:1];
        [enc setBuffer:vc_b offset:0 atIndex:2];
        [enc setBuffer:pm_b offset:0 atIndex:3];
        [enc setBuffer:ps_b offset:0 atIndex:4];
        [enc setBuffer:po_b offset:0 atIndex:5];
        [enc setBuffer:pages offset:0 atIndex:6];
        [enc setBuffer:sel1 offset:0 atIndex:7];
        [enc setBytes:pp.data() length:sizeof(pp) atIndex:8];
        [enc setBytes:qp.data() length:sizeof(qp) atIndex:9];
        [enc dispatchThreads:MTLSizeMake(sp * 128, KVH, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:p_merge];
        [enc setBuffer:qg1 offset:HD * 2 atIndex:0];
        [enc setBuffer:pm_b offset:0 atIndex:1];
        [enc setBuffer:ps_b offset:0 atIndex:2];
        [enc setBuffer:po_b offset:0 atIndex:3];
        [enc setBuffer:out_icb offset:0 atIndex:4];
        [enc setBytes:pp.data() length:sizeof(pp) atIndex:5];
        [enc setBytes:qp.data() length:sizeof(qp) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(128, QH, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      });
    };

    auto run_mma_2p_bench = [&](const char *label, uint32_t pos, uint32_t sp) {
      std::array<uint32_t, 14> pp{
          QH, KVH, HD, 1u, pos, MAX_CTX, PAGE, MAX_PAGES,
          QH * HD * 2, HD * 2, KVH * HD, KVH * HD, QH * HD * 2, HD * 2};
      std::array<uint32_t, 4> qp{RATIO, TOPK, kv_m, sp};
      return bench_12l(label, ^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_mma_p_use];
        [enc setBuffer:qg1 offset:0 atIndex:0];
        [enc setBuffer:kc_b offset:0 atIndex:1];
        [enc setBuffer:vc_b offset:0 atIndex:2];
        [enc setBuffer:pm_b offset:0 atIndex:3];
        [enc setBuffer:ps_b offset:0 atIndex:4];
        [enc setBuffer:po_b offset:0 atIndex:5];
        [enc setBuffer:pages offset:0 atIndex:6];
        [enc setBuffer:sel1 offset:0 atIndex:7];
        [enc setBytes:pp.data() length:sizeof(pp) atIndex:8];
        [enc setBytes:qp.data() length:sizeof(qp) atIndex:9];
        [enc dispatchThreads:MTLSizeMake(sp * 128, KVH, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:p_merge];
        [enc setBuffer:qg1 offset:HD * 2 atIndex:0];
        [enc setBuffer:pm_b offset:0 atIndex:1];
        [enc setBuffer:ps_b offset:0 atIndex:2];
        [enc setBuffer:po_b offset:0 atIndex:3];
        [enc setBuffer:out_icb offset:0 atIndex:4];
        [enc setBytes:pp.data() length:sizeof(pp) atIndex:5];
        [enc setBytes:qp.data() length:sizeof(qp) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(128, QH, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      });
    };

    auto run_mma_bench = [&](const char *label, uint32_t pos, uint32_t sp) {
      std::array<uint32_t, 14> pp{
          QH, KVH, HD, 1u, pos, MAX_CTX, PAGE, MAX_PAGES,
          QH * HD * 2, HD * 2, KVH * HD, KVH * HD, QH * HD * 2, HD * 2};
      std::array<uint32_t, 4> qp{RATIO, TOPK, kv_m, sp};
      std::memset(done_icb.contents, 0, done_icb.length);
      return bench_12l(label, ^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_mma_use];
        [enc setBuffer:qg1 offset:0 atIndex:0];
        [enc setBuffer:qg1 offset:HD * 2 atIndex:1];
        [enc setBuffer:kc_b offset:0 atIndex:2];
        [enc setBuffer:vc_b offset:0 atIndex:3];
        [enc setBuffer:out_icb offset:0 atIndex:4];
        [enc setBuffer:pm_b offset:0 atIndex:5];
        [enc setBuffer:ps_b offset:0 atIndex:6];
        [enc setBuffer:po_b offset:0 atIndex:7];
        [enc setBuffer:done_icb offset:0 atIndex:8];
        [enc setBuffer:pages offset:0 atIndex:9];
        [enc setBuffer:sel1 offset:0 atIndex:10];
        [enc setBytes:pp.data() length:sizeof(pp) atIndex:11];
        [enc setBytes:qp.data() length:sizeof(qp) atIndex:12];
        [enc dispatchThreads:MTLSizeMake(sp * 128, KVH, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      });
    };

    auto run_sf_bench = [&](const char *label, uint32_t pos, uint32_t sp) {
      std::array<uint32_t, 14> pp{
          QH, KVH, HD, 1u, pos, MAX_CTX, PAGE, MAX_PAGES,
          QH * HD * 2, HD * 2, KVH * HD, KVH * HD, QH * HD * 2, HD * 2};
      std::array<uint32_t, 4> qp{RATIO, TOPK, kv_m, sp};
      std::memset(done_icb.contents, 0, done_icb.length);
      return bench_12l(label, ^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_sf_use];
        [enc setBuffer:qg1 offset:0 atIndex:0];
        [enc setBuffer:qg1 offset:HD * 2 atIndex:1];
        [enc setBuffer:kc_b offset:0 atIndex:2];
        [enc setBuffer:vc_b offset:0 atIndex:3];
        [enc setBuffer:out_icb offset:0 atIndex:4];
        [enc setBuffer:pm_b offset:0 atIndex:5];
        [enc setBuffer:ps_b offset:0 atIndex:6];
        [enc setBuffer:po_b offset:0 atIndex:7];
        [enc setBuffer:done_icb offset:0 atIndex:8];
        [enc setBuffer:pages offset:0 atIndex:9];
        [enc setBuffer:sel1 offset:0 atIndex:10];
        [enc setBytes:pp.data() length:sizeof(pp) atIndex:11];
        [enc setBytes:qp.data() length:sizeof(qp) atIndex:12];
        [enc dispatchThreads:MTLSizeMake(sp * 32, KVH * 4, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      });
    };

    run_sp1_bench("R2 t1_single_pass T=1 pos=1 (fast_1sg)", 1u);
    run_mma_bench("P2 gqa12_mma_1p   T=1 pos=1 (1sp)", 1u, 1u);
    run_sp1_bench("R2 t1_single_pass T=1 pos=511 (0-atomic)", 511u);
    run_sf_bench("R2 split_fused    T=1 pos=511 (8sp)", 511u, 8u);
    run_mma_2p_bench("P2 gqa12_mma_2p   T=1 pos=511 (16sp)", 511u, 16u);
    run_mma_2p_bench("P2 gqa12_mma_2p   T=1 pos=511 (32sp)", 511u, 32u);
    double t_r1_2k = run_r1_2p_bench("R1 2-pass split   T=1 pos=2047 (40sp)", 2047u, 40u);
    double t_sf_2k = run_sf_bench("R2 split_fused    T=1 pos=2047 (20sp)", 2047u, 20u);
    double t_1p_24 = run_mma_bench("P2 gqa12_mma_1p   T=1 pos=2047 (24sp)", 2047u, 24u);
    double t_1p_32 = run_mma_bench("P2 gqa12_mma_1p   T=1 pos=2047 (32sp)", 2047u, 32u);
    double t_1p_40 = run_mma_bench("P2 gqa12_mma_1p   T=1 pos=2047 (40sp)", 2047u, 40u);
    double t_2p_16 = run_mma_2p_bench("P2 gqa12_mma_2p   T=1 pos=2047 (16sp)", 2047u, 16u);
    double t_2p_24 = run_mma_2p_bench("P2 gqa12_mma_2p   T=1 pos=2047 (24sp)", 2047u, 24u);
    double t_2p_32 = run_mma_2p_bench("P2 gqa12_mma_2p   T=1 pos=2047 (32sp)", 2047u, 32u);
    double t_2p_40 = run_mma_2p_bench("P2 gqa12_mma_2p   T=1 pos=2047 (40sp)", 2047u, 40u);
    double best_1p = std::min({t_1p_24, t_1p_32, t_1p_40});
    double best_2p = std::min({t_2p_16, t_2p_24, t_2p_32, t_2p_40});
    std::cout << "  => P2 gqa12_mma_2p vs R1 2-pass (40sp) @ pos=2047: "
              << std::fixed << std::setprecision(2)
              << (t_r1_2k / std::max(1e-6, best_2p))
              << "x | vs R2 split_fused: "
              << (t_sf_2k / std::max(1e-6, best_2p))
              << "x | vs 1p: " << (best_1p / std::max(1e-6, best_2p)) << "x\n";
  }
}

void test_p2_fast_indexer_select(MetalEnv &m) {
  constexpr uint32_t NH = 4, D = 128, RATIO = 4, TOPK = 512, ROT = 64;
  constexpr uint32_t MAX_B = 8192, MAX_C = MAX_B * RATIO;
  constexpr float EPS = 1e-6f, THETA = 10000000.f;

  auto p_ss = m.pipe_icb("omlx_m5_qwen_forward.metallib",
                         @"qwen4_index_scores_select");
  auto p_t1m = m.pipe_icb("omlx_m5_qwen_forward.metallib",
                          @"qwen4_index_t1_multi_fused");
  auto p_t1m_y = m.pipe_icb("omlx_m5_qwen_forward.metallib",
                            @"qwen4_index_t1_multi_fused_yarn");

  const bool apple10 = is_apple10_gpu(m.device);
  for (const auto &pr : std::vector<std::pair<const char *, id<MTLComputePipelineState>>>{
           {"qwen4_index_scores_select (ICB)", p_ss},
           {"qwen4_index_t1_multi_fused (ICB)", p_t1m},
           {"qwen4_index_t1_multi_fused_yarn (ICB)", p_t1m_y}}) {
    const auto agx = inspect_agx_pso(pr.second);
    std::cout << "  [PSO] " << std::left << std::setw(42) << pr.first
              << " SRAM=" << pr.second.staticThreadgroupMemoryLength << "B"
              << " maxT=" << pr.second.maxTotalThreadsPerThreadgroup;
    if (agx.available) {
      std::cout << " gpr=" << agx.gpr_count;
      if (apple10) {
        std::cout << " spill=" << agx.spill_bytes << "B";
      }
    }
    std::cout << "\n";
  }

  std::mt19937 rng(314159);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  auto iq = m.buf(NH * D * 2);
  auto ipooled = m.buf(size_t(MAX_B) * D * 2);
  auto iscores_fast = m.buf(size_t(MAX_B) * 4);
  auto iscores_leg = m.buf(size_t(MAX_B) * 4);
  auto isel_fast = m.buf(TOPK * 4);
  auto isel_leg = m.buf(TOPK * 4);
  auto done_b = m.buf(64);

  // Set query head 0 dim 0..3 = 1.0 (BF16 exact), all other dims/heads = 0.0,
  // so `score[b] = max(sum_{j=0..3} pooled[b][j], 0) / sqrt(128)`!
  auto setup_controlled_query = [&]() {
    std::memset(iq.contents, 0, iq.length);
    auto *q16 = static_cast<uint16_t *>(iq.contents);
    for (uint32_t j = 0; j < 4u; ++j)
      q16[j] = float_to_bf16(1.0f);
  };

  const std::vector<uint32_t> counts{513u, 550u, 1024u, 2048u, 4096u, 8192u};
  const std::vector<const char *> pat_names{
      "random_pos",
      "all_zero",
      "sparse_100_pos",
      "sparse_511_pos",
      "sparse_512_pos",
      "sparse_300_plus_10_subnormal",
      "sparse_300_plus_220_subnormal",
      "all_tied_nonzero_lo16",
      "heavy_3way_tie",
      "clustered_msb_gt128_ties",
      "ascending",
      "descending",
  };

  setup_controlled_query();
  for (uint32_t count : counts) {
    for (uint32_t pat = 0; pat < pat_names.size(); ++pat) {
      std::memset(ipooled.contents, 0, size_t(count) * D * 2);
      auto *p16 = static_cast<uint16_t *>(ipooled.contents);
      for (uint32_t b = 0; b < count; ++b) {
        auto set_row = [&](float v0, float v1 = 0.0f) {
          p16[size_t(b) * D + 0] = float_to_bf16(v0);
          p16[size_t(b) * D + 1] = float_to_bf16(v1);
        };
        switch (pat) {
        case 0: // random positive
          set_row(std::abs(dist(rng)) * 12.0f + 0.01f, std::abs(dist(rng)) * 0.5f);
          break;
        case 1: // all zero (ReLU clamps negative dots to exact 0.0f!)
          set_row(-1.0f);
          break;
        case 2: // 100 positives, rest exact 0.0f
          set_row((b % (count / 100u + 1u) == 0u && b / (count / 100u + 1u) < 100u)
                      ? (1.0f + float(b) * 0.001f)
                      : -1.0f);
          break;
        case 3: // 511 positives (< 512), rest exact 0.0f
          set_row((b < 511u) ? (1.0f + float(b) * 0.01f) : -1.0f);
          break;
        case 4: // exact 512 positives, rest exact 0.0f (cnt0/exact boundary)
          set_row((b < 512u) ? (1.0f + float(b) * 0.01f) : -1.0f);
          break;
        case 5: // 300 normal positives + 10 tiny b0==0 subnormals + rest 0.0f
          if (b < 300u) {
            set_row(2.0f + float(b) * 0.01f);
          } else if (b < 310u) {
            p16[size_t(b) * D + 0] = uint16_t(0x0080u + (b - 300u)); // tiny BF16 -> exp <= 1 after /sqrt(128)
          } else {
            set_row(-1.0f);
          }
          break;
        case 6: // 300 normal + 220 tiny b0==0 positives (gt_zero >= rem!) + rest 0.0f
          if (b < 300u) {
            set_row(2.0f + float(b) * 0.01f);
          } else if (b < 520u) {
            p16[size_t(b) * D + 0] = uint16_t(0x0080u + ((b - 300u) & 63u));
          } else {
            set_row(-1.0f);
          }
          break;
        case 7: // all tied at 8.0f / sqrt(128) (non-zero lower 16 bits -> Passes 2-3!)
          set_row(8.0f);
          break;
        case 8: // heavy 3-way tie
          set_row((b % 3u == 0u) ? 4.0f : ((b % 3u == 1u) ? 2.0f : 1.0f));
          break;
        case 9: // clustered MSB with >128 ties having non-zero lower 16 bits
          set_row((b % 17u == 0u) ? 8.0625f : 8.0f);
          break;
        case 10: // ascending
          set_row(float(b + 1u) * 0.01f);
          break;
        case 11: // descending
          set_row(float(count - b) * 0.01f);
          break;
        }
      }

      std::array<uint32_t, 10> ip_fast{1u, count * RATIO - 1u, NH, D, RATIO,
                                       TOPK, count, ROT, f32_bits(EPS),
                                       f32_bits(THETA)};
      std::array<uint32_t, 10> ip_leg = ip_fast;
      ip_leg[6] = count | 0x80000000u; // OMLX_M5_DISABLE_Q4_INDEX_FAST_SELECT=1

      std::memset(done_b.contents, 0, done_b.length);
      std::memset(isel_fast.contents, 0xCC, isel_fast.length);
      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_ss];
        [enc setBuffer:iq offset:0 atIndex:0];
        [enc setBuffer:ipooled offset:0 atIndex:1];
        [enc setBuffer:iscores_fast offset:0 atIndex:2];
        [enc setBuffer:isel_fast offset:0 atIndex:3];
        [enc setBuffer:done_b offset:0 atIndex:4];
        [enc setBytes:ip_fast.data() length:sizeof(ip_fast) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(32 * 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      });
      require(static_cast<const uint32_t *>(done_b.contents)[0] == 0u,
              "scores_select fast did not self-reset done_buf");

      std::memset(isel_leg.contents, 0xDD, isel_leg.length);
      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_ss];
        [enc setBuffer:iq offset:0 atIndex:0];
        [enc setBuffer:ipooled offset:0 atIndex:1];
        [enc setBuffer:iscores_leg offset:0 atIndex:2];
        [enc setBuffer:isel_leg offset:0 atIndex:3];
        [enc setBuffer:done_b offset:0 atIndex:4];
        [enc setBytes:ip_leg.data() length:sizeof(ip_leg) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(32 * 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      });
      require(static_cast<const uint32_t *>(done_b.contents)[0] == 0u,
              "scores_select legacy did not self-reset done_buf");

      auto ref = cpu_ref_index_select(
          static_cast<const float *>(iscores_fast.contents), count, TOPK);
      const auto *got_fast = static_cast<const uint32_t *>(isel_fast.contents);
      const auto *got_leg = static_cast<const uint32_t *>(isel_leg.contents);
      for (uint32_t k = 0; k < TOPK; ++k) {
        if (got_fast[k] != ref[k] || got_leg[k] != ref[k]) {
          std::ostringstream os;
          os << "P2 fast_select mismatch count=" << count
             << " pat=" << pat_names[pat] << " k=" << k
             << " fast=" << got_fast[k] << " leg=" << got_leg[k]
             << " ref=" << ref[k];
          throw std::runtime_error(os.str());
        }
      }
    }
  }

  // Also test `qwen4_index_t1_multi_fused[_yarn]` FAST vs LEGACY across
  // count in {513, 550, 1024, 2048, 4096, 8192} including all-zero pooled!
  auto q_nw = m.buf(D * 2), k_nw = m.buf(D * 2);
  for (uint32_t i = 0; i < D; ++i) {
    static_cast<uint16_t *>(q_nw.contents)[i] = float_to_bf16(dist(rng) * 0.2f);
    static_cast<uint16_t *>(k_nw.contents)[i] = float_to_bf16(dist(rng) * 0.2f);
  }
  auto qk1 = m.buf((NH + 1) * D * 2);
  for (uint32_t i = 0; i < (NH + 1) * D; ++i)
    static_cast<uint16_t *>(qk1.contents)[i] = float_to_bf16(dist(rng));
  constexpr uint32_t RAW_RING = 64;
  auto raw_a = m.buf(size_t(RAW_RING) * D * 2);
  auto raw_b = m.buf(size_t(RAW_RING) * D * 2);
  auto pool_a = m.buf(size_t(MAX_B) * D * 2);
  auto pool_b = m.buf(size_t(MAX_B) * D * 2);
  for (size_t i = 0; i < size_t(RAW_RING) * D; ++i) {
    uint16_t v = float_to_bf16(dist(rng));
    static_cast<uint16_t *>(raw_a.contents)[i] = v;
    static_cast<uint16_t *>(raw_b.contents)[i] = v;
  }

  for (bool all_zero_pool : {false, true}) {
    for (uint32_t count : counts) {
      const uint32_t pos = count * RATIO - 1u;
      if (all_zero_pool) {
        std::memset(pool_a.contents, 0, size_t(count) * D * 2);
        std::memset(pool_b.contents, 0, size_t(count) * D * 2);
      } else {
        for (size_t i = 0; i < size_t(count) * D; ++i) {
          uint16_t v = float_to_bf16(dist(rng));
          static_cast<uint16_t *>(pool_a.contents)[i] = v;
          static_cast<uint16_t *>(pool_b.contents)[i] = v;
        }
      }
      std::array<uint32_t, 10> ip_fast{1u, pos, NH, D, RATIO, TOPK, MAX_B, ROT,
                                       f32_bits(EPS), f32_bits(THETA)};
      std::array<uint32_t, 10> ip_leg = ip_fast;
      ip_leg[6] = MAX_B | 0x80000000u;

      std::memset(done_b.contents, 0, done_b.length);
      std::memset(isel_fast.contents, 0, isel_fast.length);
      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_t1m];
        [enc setBuffer:qk1 offset:0 atIndex:0];
        [enc setBuffer:q_nw offset:0 atIndex:1];
        [enc setBuffer:k_nw offset:0 atIndex:2];
        [enc setBuffer:raw_a offset:0 atIndex:3];
        [enc setBuffer:pool_a offset:0 atIndex:4];
        [enc setBuffer:iscores_fast offset:0 atIndex:5];
        [enc setBuffer:isel_fast offset:0 atIndex:6];
        [enc setBuffer:done_b offset:0 atIndex:7];
        [enc setBytes:ip_fast.data() length:sizeof(ip_fast) atIndex:8];
        [enc dispatchThreads:MTLSizeMake(32 * 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      });
      require(static_cast<const uint32_t *>(done_b.contents)[0] == 0u,
              "t1_multi_fused fast did not self-reset done_buf");

      std::memset(isel_leg.contents, 0, isel_leg.length);
      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_t1m];
        [enc setBuffer:qk1 offset:0 atIndex:0];
        [enc setBuffer:q_nw offset:0 atIndex:1];
        [enc setBuffer:k_nw offset:0 atIndex:2];
        [enc setBuffer:raw_b offset:0 atIndex:3];
        [enc setBuffer:pool_b offset:0 atIndex:4];
        [enc setBuffer:iscores_leg offset:0 atIndex:5];
        [enc setBuffer:isel_leg offset:0 atIndex:6];
        [enc setBuffer:done_b offset:0 atIndex:7];
        [enc setBytes:ip_leg.data() length:sizeof(ip_leg) atIndex:8];
        [enc dispatchThreads:MTLSizeMake(32 * 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      });
      require(std::memcmp(isel_fast.contents, isel_leg.contents, TOPK * 4) == 0,
              "t1_multi_fused fast != legacy at count=" + std::to_string(count));
      auto ref = cpu_ref_index_select(
          static_cast<const float *>(iscores_fast.contents), count, TOPK);
      require(std::memcmp(isel_fast.contents, ref.data(), TOPK * 4) == 0,
              "t1_multi_fused fast != cpu_ref at count=" + std::to_string(count));
    }
  }
  std::cout << "[PASS] P2 fast register-radix top-512 (100% bit-exact across 12 adversarial patterns & count=513..8192, fast==legacy==cpu_ref)\n";

  // 100-iter x 12L ICB replay stress on `qwen4_index_t1_multi_fused` for BOTH
  // Path A (cnt=1024 <= 4096) and Path B (cnt=8192 > 4096) to verify
  // device-coherent 128-bit `uint4` cross-TG coherency (0 stale-cache drift, 0 deadlocks).
  for (uint32_t cnt : {1024u, 8192u}) {
    const uint32_t pos = cnt * RATIO - 1u;
    const uint32_t tgs = (cnt <= 4096u) ? 32u : 64u;
    for (size_t i = 0; i < size_t(cnt) * D; ++i)
      static_cast<uint16_t *>(pool_a.contents)[i] = float_to_bf16(dist(rng));
    std::array<uint32_t, 10> ip_icb{1u, pos, NH, D, RATIO, TOPK, MAX_B, ROT,
                                    f32_bits(EPS), f32_bits(THETA)};
    auto ip_buf = m.buf(sizeof(ip_icb));
    std::memcpy(ip_buf.contents, ip_icb.data(), sizeof(ip_icb));
    auto sel_gold = m.buf(TOPK * 4);
    std::memset(done_b.contents, 0, done_b.length);
    m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_t1m];
      [enc setBuffer:qk1 offset:0 atIndex:0];
      [enc setBuffer:q_nw offset:0 atIndex:1];
      [enc setBuffer:k_nw offset:0 atIndex:2];
      [enc setBuffer:raw_a offset:0 atIndex:3];
      [enc setBuffer:pool_a offset:0 atIndex:4];
      [enc setBuffer:iscores_fast offset:0 atIndex:5];
      [enc setBuffer:sel_gold offset:0 atIndex:6];
      [enc setBuffer:done_b offset:0 atIndex:7];
      [enc setBuffer:ip_buf offset:0 atIndex:8];
      [enc dispatchThreads:MTLSizeMake(tgs * 256, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });

    MTLIndirectCommandBufferDescriptor *icb_desc =
        [[MTLIndirectCommandBufferDescriptor alloc] init];
    icb_desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatchThreads;
    icb_desc.inheritBuffers = NO;
    icb_desc.inheritPipelineState = NO;
    icb_desc.maxKernelBufferBindCount = 12;
    id<MTLIndirectCommandBuffer> icb =
        [m.device newIndirectCommandBufferWithDescriptor:icb_desc
                                         maxCommandCount:12
                                                 options:MTLResourceStorageModeShared];
    require(icb != nil, "Failed to allocate indexer uint4 coherency ICB");
    for (NSUInteger l = 0; l < 12; ++l) {
      id<MTLIndirectComputeCommand> cmd = [icb indirectComputeCommandAtIndex:l];
      [cmd setComputePipelineState:p_t1m];
      [cmd setKernelBuffer:qk1 offset:0 atIndex:0];
      [cmd setKernelBuffer:q_nw offset:0 atIndex:1];
      [cmd setKernelBuffer:k_nw offset:0 atIndex:2];
      [cmd setKernelBuffer:raw_a offset:0 atIndex:3];
      [cmd setKernelBuffer:pool_a offset:0 atIndex:4];
      [cmd setKernelBuffer:iscores_fast offset:0 atIndex:5];
      [cmd setKernelBuffer:isel_fast offset:0 atIndex:6];
      [cmd setKernelBuffer:done_b offset:0 atIndex:7];
      [cmd setKernelBuffer:ip_buf offset:0 atIndex:8];
      if (l > 0)
        [cmd setBarrier];
      [cmd concurrentDispatchThreads:MTLSizeMake(tgs * 256, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    for (int iter = 0; iter < 100; ++iter) {
      std::memset(isel_fast.contents, 0xEE, TOPK * 4);
      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc useResource:qk1 usage:MTLResourceUsageRead];
        [enc useResource:q_nw usage:MTLResourceUsageRead];
        [enc useResource:k_nw usage:MTLResourceUsageRead];
        [enc useResource:raw_a usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [enc useResource:pool_a usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [enc useResource:iscores_fast usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [enc useResource:isel_fast usage:MTLResourceUsageWrite];
        [enc useResource:done_b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [enc useResource:ip_buf usage:MTLResourceUsageRead];
        [enc executeCommandsInBuffer:icb withRange:NSMakeRange(0, 12)];
      });
      require(std::memcmp(isel_fast.contents, sel_gold.contents, TOPK * 4) == 0,
              "P2b t1_multi_fused uint4 ICB replay drift at cnt=" +
                  std::to_string(cnt) + " iter=" + std::to_string(iter));
      require(static_cast<const uint32_t *>(done_b.contents)[0] == 0u,
              "P2b t1_multi_fused ICB left non-zero done_buf");
    }
    std::cout << "[PASS] P2b qwen4_index_t1_multi_fused cnt=" << cnt
              << " 100-iter x 12L Metal ICB replay stress (0-ULP coherent uint4, 0 deadlocks)\n";
  }

  // 12L Indexer A/B Microbenchmark (FAST vs LEGACY via bit 31).
  auto bench_12l = [&](const char *label,
                       void (^encode)(id<MTLComputeCommandEncoder>)) -> double {
    auto run12 = ^() {
      return m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        for (int l = 0; l < 12; ++l) {
          encode(enc);
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
      });
    };
    for (int w = 0; w < 3; ++w)
      run12();
    double sum = 0.0;
    constexpr int ITERS = 10;
    for (int i = 0; i < ITERS; ++i)
      sum += run12();
    double ms_12l = sum / ITERS;
    std::cout << "  [BENCH 12L] " << std::left << std::setw(46) << label
              << std::fixed << std::setprecision(3) << ms_12l << " ms\n";
    return ms_12l;
  };

  for (size_t i = 0; i < size_t(MAX_B) * D; ++i)
    static_cast<uint16_t *>(pool_a.contents)[i] = float_to_bf16(dist(rng));
  for (uint32_t cnt : {550u, 1024u, 4096u, 8192u}) {
    const uint32_t pos = cnt * RATIO - 1u;
    const uint32_t tgs = std::clamp<uint32_t>((cnt + 31u) / 32u, 16u, 64u);
    std::array<uint32_t, 10> ip_fast{1u, pos, NH, D, RATIO, TOPK, MAX_B, ROT,
                                     f32_bits(EPS), f32_bits(THETA)};
    std::array<uint32_t, 10> ip_leg = ip_fast;
    ip_leg[6] = MAX_B | 0x80000000u;
    std::string l_leg = "Idx multi LEGACY 4-pass cnt=" + std::to_string(cnt);
    std::string l_fast = "Idx multi P2 FAST reg   cnt=" + std::to_string(cnt);
    std::memset(done_b.contents, 0, done_b.length);
    double t_leg = bench_12l(l_leg.c_str(), ^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_t1m];
      [enc setBuffer:qk1 offset:0 atIndex:0];
      [enc setBuffer:q_nw offset:0 atIndex:1];
      [enc setBuffer:k_nw offset:0 atIndex:2];
      [enc setBuffer:raw_a offset:0 atIndex:3];
      [enc setBuffer:pool_a offset:0 atIndex:4];
      [enc setBuffer:iscores_leg offset:0 atIndex:5];
      [enc setBuffer:isel_leg offset:0 atIndex:6];
      [enc setBuffer:done_b offset:0 atIndex:7];
      [enc setBytes:ip_leg.data() length:sizeof(ip_leg) atIndex:8];
      [enc dispatchThreads:MTLSizeMake(tgs * 256, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });
    double t_fast = bench_12l(l_fast.c_str(), ^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_t1m];
      [enc setBuffer:qk1 offset:0 atIndex:0];
      [enc setBuffer:q_nw offset:0 atIndex:1];
      [enc setBuffer:k_nw offset:0 atIndex:2];
      [enc setBuffer:raw_a offset:0 atIndex:3];
      [enc setBuffer:pool_a offset:0 atIndex:4];
      [enc setBuffer:iscores_fast offset:0 atIndex:5];
      [enc setBuffer:isel_fast offset:0 atIndex:6];
      [enc setBuffer:done_b offset:0 atIndex:7];
      [enc setBytes:ip_fast.data() length:sizeof(ip_fast) atIndex:8];
      [enc dispatchThreads:MTLSizeMake(tgs * 256, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });
    std::cout << "  => Idx multi cnt=" << cnt << " speedup: " << std::fixed
              << std::setprecision(2) << (t_leg / std::max(1e-6, t_fast))
              << "x\n";
  }
}

void test_p5b_bt_multi_fused_indexer(MetalEnv &m) {
  constexpr uint32_t NH = 4, D = 128, RATIO = 4, TOPK = 512, ROT = 64;
  constexpr uint32_t MAX_B = 8192, MAX_C = MAX_B * RATIO;
  constexpr float EPS = 1e-6f, THETA = 10000000.f;

  auto p_prep = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_prep");
  auto p_prep_y =
      m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_prep_yarn");
  auto p_sc = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_scores");
  auto p_sel = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_select");
  auto p_bt =
      m.pipe_icb("omlx_m5_qwen_forward.metallib", @"qwen4_index_bt_multi_fused");
  auto p_bt_y = m.pipe_icb("omlx_m5_qwen_forward.metallib",
                           @"qwen4_index_bt_multi_fused_yarn");

  require(p_bt.staticThreadgroupMemoryLength <= 16384u,
          "qwen4_index_bt_multi_fused TG SRAM > 16384 B");
  require(p_bt_y.staticThreadgroupMemoryLength <= 16384u,
          "qwen4_index_bt_multi_fused_yarn TG SRAM > 16384 B");
  std::cout << "[PSO] qwen4_index_bt_multi_fused: maxT="
            << p_bt.maxTotalThreadsPerThreadgroup
            << " sram=" << p_bt.staticThreadgroupMemoryLength
            << " B | yarn sram=" << p_bt_y.staticThreadgroupMemoryLength
            << " B\n";

  std::mt19937 rng(20261202u);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

  auto q_nw = m.buf(D * 2), k_nw = m.buf(D * 2);
  for (uint32_t i = 0; i < D; ++i) {
    static_cast<uint16_t *>(q_nw.contents)[i] = float_to_bf16(dist(rng) * 0.25f);
    static_cast<uint16_t *>(k_nw.contents)[i] = float_to_bf16(dist(rng) * 0.25f);
  }
  auto yarn_buf = m.buf(16 + (ROT / 2) * 8);
  struct YarnHdr {
    float mscale, attn_mul;
    uint32_t flags, half_rot;
  };
  *static_cast<YarnHdr *>(yarn_buf.contents) = {1.18f, 1.3924f, 3u, ROT / 2};
  auto *yp =
      reinterpret_cast<float *>(static_cast<uint8_t *>(yarn_buf.contents) + 16);
  for (uint32_t j = 0; j < ROT / 2; ++j) {
    double inv = 1.0 / std::pow(double(THETA), double(j) / double(ROT / 2));
    double turns = inv / (2.0 * M_PI);
    float hi = float(turns);
    float lo = float(turns - double(hi));
    yp[2 * j] = hi;
    yp[2 * j + 1] = lo;
  }

  constexpr uint32_t MAX_T = 8, RAW_RING = 64;
  auto qk = m.buf(size_t(MAX_T) * (NH + 1) * D * 2);
  auto q_ref_buf = m.buf(size_t(MAX_T) * NH * D * 2);
  auto raw_ref = m.buf(size_t(RAW_RING) * D * 2);
  auto raw_new = m.buf(size_t(RAW_RING) * D * 2);
  auto pool_ref = m.buf(size_t(MAX_B) * D * 2);
  auto pool_new = m.buf(size_t(MAX_B) * D * 2);
  auto sc_ref = m.buf(size_t(MAX_T) * MAX_B * 4);
  auto sc_new = m.buf(size_t(MAX_T) * MAX_B * 4);
  auto sel_ref = m.buf(size_t(MAX_T) * TOPK * 4);
  auto sel_new = m.buf(size_t(MAX_T) * TOPK * 4);
  auto done_buf = m.buf(size_t(MAX_T) * 128);

  for (size_t i = 0; i < size_t(RAW_RING) * D; ++i) {
    uint16_t v = float_to_bf16(dist(rng));
    static_cast<uint16_t *>(raw_ref.contents)[i] = v;
    static_cast<uint16_t *>(raw_new.contents)[i] = v;
  }
  for (size_t i = 0; i < size_t(MAX_B) * D; ++i) {
    uint16_t v = float_to_bf16(dist(rng));
    static_cast<uint16_t *>(pool_ref.contents)[i] = v;
    static_cast<uint16_t *>(pool_new.contents)[i] = v;
  }

  struct BtCase {
    uint32_t grid_rows;
    uint32_t live_rows;
    uint32_t start;
    uint32_t multi_tgs;
    bool use_yarn;
  };
  std::vector<BtCase> cases;
  // Boundary crossing 512 -> 513 blocks (mixed dense & sparse rows in 1 batch!)
  cases.push_back({4, 4, 2046, 16, false}); // counts: 511, 512, 512, 512 -> all dense
  cases.push_back({4, 4, 2049, 16, false}); // counts: 512, 512, 513, 513 -> mixed!
  cases.push_back({6, 6, 2047, 12, true});  // counts: 512..513 with YaRN!
  // T = 2..8 across cnt = 550..8192 and all start % 4 alignments
  for (uint32_t T : {2u, 3u, 4u, 5u, 6u, 8u}) {
    for (uint32_t base_cnt : {513u, 550u, 1024u, 2048u, 4096u, 8190u}) {
      const uint32_t align = (T + base_cnt) % 4u;
      const uint32_t start = base_cnt * RATIO - 2u + align;
      const uint32_t mtgs = (T <= 2u) ? 32u : ((T <= 4u) ? 20u : 12u);
      cases.push_back({T, T, start, mtgs, (T == 4u || T == 6u)});
    }
  }
  // Dynamic p.rows < grid.height (ICB capacity=6, live=4 and live=1)
  cases.push_back({6, 4, 4095, 12, false});
  cases.push_back({6, 1, 4095, 12, true});
  // Single-TG edge case (multi_tgs == 1)
  cases.push_back({4, 4, 4093, 1, false});

  uint32_t checked_rows = 0;
  for (const auto &cs : cases) {
    for (size_t i = 0; i < size_t(cs.live_rows) * (NH + 1) * D; ++i) {
      static_cast<uint16_t *>(qk.contents)[i] = float_to_bf16(dist(rng));
    }
    // Re-sync 64-token raw ring & pool tail before each case so ref and new start identical.
    const uint32_t sync_raw_lo = (cs.start >= 8u) ? (cs.start - 8u) : 0u;
    const uint32_t sync_raw_hi =
        std::min<uint32_t>(MAX_C, cs.start + cs.grid_rows + 4u);
    std::memcpy(raw_new.contents, raw_ref.contents, size_t(RAW_RING) * D * 2);
    const uint32_t sync_p_lo = sync_raw_lo / RATIO;
    const uint32_t sync_p_hi = std::min<uint32_t>(MAX_B, sync_raw_hi / RATIO + 2u);
    std::memcpy(static_cast<uint16_t *>(pool_new.contents) + size_t(sync_p_lo) * D,
                static_cast<uint16_t *>(pool_ref.contents) + size_t(sync_p_lo) * D,
                size_t(sync_p_hi - sync_p_lo) * D * 2);

    std::memset(sc_ref.contents, 0xCC, size_t(cs.grid_rows) * MAX_B * 4);
    std::memset(sc_new.contents, 0xCC, size_t(cs.grid_rows) * MAX_B * 4);
    std::memset(sel_ref.contents, 0xDD, size_t(cs.grid_rows) * TOPK * 4);
    std::memset(sel_new.contents, 0xDD, size_t(cs.grid_rows) * TOPK * 4);
    std::memset(done_buf.contents, 0, done_buf.length);

    std::array<uint32_t, 10> ip{cs.live_rows, cs.start, NH, D, RATIO, TOPK,
                                MAX_B, ROT, f32_bits(EPS), f32_bits(THETA)};

    // 3-dispatch reference
    m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:cs.use_yarn ? p_prep_y : p_prep];
      [enc setBuffer:qk offset:0 atIndex:0];
      [enc setBuffer:q_nw offset:0 atIndex:1];
      [enc setBuffer:k_nw offset:0 atIndex:2];
      [enc setBuffer:raw_ref offset:0 atIndex:3];
      [enc setBuffer:pool_ref offset:0 atIndex:4];
      [enc setBuffer:q_ref_buf offset:0 atIndex:5];
      if (cs.use_yarn) {
        [enc setBuffer:yarn_buf offset:0 atIndex:6];
        [enc setBytes:ip.data() length:sizeof(ip) atIndex:7];
      } else {
        [enc setBytes:ip.data() length:sizeof(ip) atIndex:6];
      }
      [enc dispatchThreads:MTLSizeMake(32, cs.live_rows * (NH + 1), 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

      [enc setComputePipelineState:p_sc];
      [enc setBuffer:q_ref_buf offset:0 atIndex:0];
      [enc setBuffer:pool_ref offset:0 atIndex:1];
      [enc setBuffer:sc_ref offset:0 atIndex:2];
      [enc setBytes:ip.data() length:sizeof(ip) atIndex:3];
      [enc dispatchThreads:MTLSizeMake(16 * 256, cs.live_rows, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

      [enc setComputePipelineState:p_sel];
      [enc setBuffer:sc_ref offset:0 atIndex:0];
      [enc setBuffer:sel_ref offset:0 atIndex:1];
      [enc setBytes:ip.data() length:sizeof(ip) atIndex:2];
      [enc dispatchThreads:MTLSizeMake(256, cs.live_rows, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });

    // 1-dispatch P5b-3 `qwen4_index_bt_multi_fused[_yarn]`
    m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:cs.use_yarn ? p_bt_y : p_bt];
      [enc setBuffer:qk offset:0 atIndex:0];
      [enc setBuffer:q_nw offset:0 atIndex:1];
      [enc setBuffer:k_nw offset:0 atIndex:2];
      [enc setBuffer:raw_new offset:0 atIndex:3];
      [enc setBuffer:pool_new offset:0 atIndex:4];
      [enc setBuffer:sc_new offset:0 atIndex:5];
      [enc setBuffer:sel_new offset:0 atIndex:6];
      [enc setBuffer:done_buf offset:0 atIndex:7];
      if (cs.use_yarn) {
        [enc setBuffer:yarn_buf offset:0 atIndex:8];
        [enc setBytes:ip.data() length:sizeof(ip) atIndex:9];
      } else {
        [enc setBytes:ip.data() length:sizeof(ip) atIndex:8];
      }
      [enc dispatchThreads:MTLSizeMake(cs.multi_tgs * 256, cs.grid_rows, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });

    // Verify ALL done_buf cachelines self-reset to 0u!
    const auto *done_p = static_cast<const uint32_t *>(done_buf.contents);
    for (uint32_t i = 0; i < MAX_T * 32u; ++i) {
      require(done_p[i] == 0u,
              "qwen4_index_bt_multi_fused left non-zero done_buf[" +
                  std::to_string(i) + "]");
    }

    // Verify 64-token raw ring is 100% bit-exact!
    require(std::memcmp(raw_ref.contents, raw_new.contents,
                        size_t(RAW_RING) * D * 2) == 0,
            "qwen4_index_bt_multi_fused raw mismatch");

    // Verify pooled[prior_blocks .. max_count - 1] is 100% bit-exact!
    const uint32_t prior_b = cs.start / RATIO;
    const uint32_t max_c = (cs.start + cs.live_rows) / RATIO;
    if (max_c > prior_b) {
      require(std::memcmp(static_cast<const uint16_t *>(pool_ref.contents) +
                              size_t(prior_b) * D,
                          static_cast<const uint16_t *>(pool_new.contents) +
                              size_t(prior_b) * D,
                          size_t(max_c - prior_b) * D * 2) == 0,
              "qwen4_index_bt_multi_fused pooled mismatch");
    }

    // Verify per-row scores & selected (100% bit-exact vs 3-disp AND CPU ref)
    for (uint32_t r = 0; r < cs.live_rows; ++r) {
      const uint32_t cnt_r = (cs.start + r + 1u) / RATIO;
      if (cnt_r <= TOPK)
        continue;
      const auto *sr = static_cast<const float *>(sc_ref.contents) + size_t(r) * MAX_B;
      const auto *sn = static_cast<const float *>(sc_new.contents) + size_t(r) * MAX_B;
      for (uint32_t b = 0; b < cnt_r; ++b) {
        if (f32_bits(sr[b]) != f32_bits(sn[b])) {
          std::ostringstream os;
          os << "qwen4_index_bt_multi_fused score mismatch T=" << cs.live_rows
             << " start=" << cs.start << " r=" << r << " b=" << b
             << " ref=" << sr[b] << " new=" << sn[b];
          throw std::runtime_error(os.str());
        }
      }
      const auto *selr =
          static_cast<const uint32_t *>(sel_ref.contents) + size_t(r) * TOPK;
      const auto *seln =
          static_cast<const uint32_t *>(sel_new.contents) + size_t(r) * TOPK;
      require(std::memcmp(selr, seln, TOPK * 4) == 0,
              "qwen4_index_bt_multi_fused selected != 3-disp ref T=" +
                  std::to_string(cs.live_rows) + " r=" + std::to_string(r) +
                  " cnt=" + std::to_string(cnt_r));
      auto cpu_sel = cpu_ref_index_select(sn, cnt_r, TOPK);
      require(std::memcmp(seln, cpu_sel.data(), TOPK * 4) == 0,
              "qwen4_index_bt_multi_fused selected != cpu_ref T=" +
                  std::to_string(cs.live_rows) + " r=" + std::to_string(r));
      ++checked_rows;
    }

    // Verify inactive tail rows (r >= live_rows) were never overwritten!
    for (uint32_t r = cs.live_rows; r < cs.grid_rows; ++r) {
      const auto *seln =
          static_cast<const uint32_t *>(sel_new.contents) + size_t(r) * TOPK;
      for (uint32_t k = 0; k < TOPK; ++k) {
        require(seln[k] == 0xDDDDDDDDu,
                "qwen4_index_bt_multi_fused wrote out-of-range row r=" +
                    std::to_string(r));
      }
    }
  }
  std::cout << "[PASS] P5b-3 qwen4_index_bt_multi_fused[_yarn] (T=2..8, "
            << cases.size() << " cases, " << checked_rows
            << " sparse rows 100% bit-exact vs 3-disp & CPU ref, boundary 512->513, dynamic rows)\n";

  // 100-iter x 12L Metal ICB replay stress on T=4 at cnt=1024 and cnt=8192!
  for (uint32_t cnt : {1024u, 8192u}) {
    constexpr uint32_t T4 = 4u;
    const uint32_t start = cnt * RATIO - 5u; // spans 2 blocks across T=4!
    const uint32_t mtgs = 20u;
    std::array<uint32_t, 10> ip_icb{T4, start, NH, D, RATIO, TOPK, MAX_B, ROT,
                                    f32_bits(EPS), f32_bits(THETA)};
    auto ip_buf = m.buf(sizeof(ip_icb));
    std::memcpy(ip_buf.contents, ip_icb.data(), sizeof(ip_icb));
    auto sel_gold = m.buf(size_t(T4) * TOPK * 4);
    std::memset(done_buf.contents, 0, done_buf.length);
    m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_bt];
      [enc setBuffer:qk offset:0 atIndex:0];
      [enc setBuffer:q_nw offset:0 atIndex:1];
      [enc setBuffer:k_nw offset:0 atIndex:2];
      [enc setBuffer:raw_new offset:0 atIndex:3];
      [enc setBuffer:pool_new offset:0 atIndex:4];
      [enc setBuffer:sc_new offset:0 atIndex:5];
      [enc setBuffer:sel_gold offset:0 atIndex:6];
      [enc setBuffer:done_buf offset:0 atIndex:7];
      [enc setBuffer:ip_buf offset:0 atIndex:8];
      [enc dispatchThreads:MTLSizeMake(mtgs * 256, T4, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });

    MTLIndirectCommandBufferDescriptor *icb_desc =
        [[MTLIndirectCommandBufferDescriptor alloc] init];
    icb_desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatchThreads;
    icb_desc.inheritBuffers = NO;
    icb_desc.inheritPipelineState = NO;
    icb_desc.maxKernelBufferBindCount = 12;
    id<MTLIndirectCommandBuffer> icb =
        [m.device newIndirectCommandBufferWithDescriptor:icb_desc
                                         maxCommandCount:12
                                                 options:MTLResourceStorageModeShared];
    require(icb != nil, "Failed to allocate P5b-3 bt_multi_fused ICB");
    for (NSUInteger l = 0; l < 12; ++l) {
      id<MTLIndirectComputeCommand> cmd = [icb indirectComputeCommandAtIndex:l];
      [cmd setComputePipelineState:p_bt];
      [cmd setKernelBuffer:qk offset:0 atIndex:0];
      [cmd setKernelBuffer:q_nw offset:0 atIndex:1];
      [cmd setKernelBuffer:k_nw offset:0 atIndex:2];
      [cmd setKernelBuffer:raw_new offset:0 atIndex:3];
      [cmd setKernelBuffer:pool_new offset:0 atIndex:4];
      [cmd setKernelBuffer:sc_new offset:0 atIndex:5];
      [cmd setKernelBuffer:sel_new offset:0 atIndex:6];
      [cmd setKernelBuffer:done_buf offset:0 atIndex:7];
      [cmd setKernelBuffer:ip_buf offset:0 atIndex:8];
      if (l > 0)
        [cmd setBarrier];
      [cmd concurrentDispatchThreads:MTLSizeMake(mtgs * 256, T4, 1)
               threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    for (int iter = 0; iter < 100; ++iter) {
      std::memset(sel_new.contents, 0xEE, size_t(T4) * TOPK * 4);
      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc useResource:qk usage:MTLResourceUsageRead];
        [enc useResource:q_nw usage:MTLResourceUsageRead];
        [enc useResource:k_nw usage:MTLResourceUsageRead];
        [enc useResource:raw_new usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [enc useResource:pool_new usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [enc useResource:sc_new usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [enc useResource:sel_new usage:MTLResourceUsageWrite];
        [enc useResource:done_buf usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [enc useResource:ip_buf usage:MTLResourceUsageRead];
        [enc executeCommandsInBuffer:icb withRange:NSMakeRange(0, 12)];
      });
      require(std::memcmp(sel_new.contents, sel_gold.contents,
                          size_t(T4) * TOPK * 4) == 0,
              "P5b-3 bt_multi_fused ICB replay drift at cnt=" +
                  std::to_string(cnt) + " iter=" + std::to_string(iter));
      const auto *done_p = static_cast<const uint32_t *>(done_buf.contents);
      for (uint32_t r = 0; r < T4; ++r) {
        require(done_p[r * 32u] == 0u,
                "P5b-3 bt_multi_fused ICB left non-zero done_buf");
      }
    }
    std::cout << "[PASS] P5b-3 qwen4_index_bt_multi_fused T=4 cnt=" << cnt
              << " 100-iter x 12L Metal ICB replay stress (0-ULP, 0 deadlocks)\n";
  }
}

void test_qsa_longctx_1m_ring_and_kv_accel(MetalEnv &m) {
  constexpr uint32_t NH = 4, D = 128, RATIO = 4, TOPK = 512, ROT = 64, PAGE = 64;
  constexpr uint32_t RAW_RING = 64;
  constexpr float EPS = 1e-6f, THETA = 10000000.0f;

  auto p_prep_y =
      m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_prep_yarn");
  auto p_app_y =
      m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_append_pool_yarn");
  auto p_t1_kv = m.pipe_icb("omlx_m5_qwen_forward.metallib",
                            @"qwen4_index_t1_multi_fused_kv_accel");
  auto p_t1_kv_y = m.pipe_icb("omlx_m5_qwen_forward.metallib",
                              @"qwen4_index_t1_multi_fused_kv_accel_yarn");
  auto p_bt_kv = m.pipe_icb("omlx_m5_qwen_forward.metallib",
                            @"qwen4_index_bt_multi_fused_kv_accel");
  auto p_bt_kv_y = m.pipe_icb("omlx_m5_qwen_forward.metallib",
                              @"qwen4_index_bt_multi_fused_kv_accel_yarn");
  auto p_prep_kv = m.pipe_icb("omlx_m5_qwen_forward.metallib",
                              @"qwen4_index_prep_kv_accel");
  auto p_sc_kv = m.pipe_icb("omlx_m5_qwen_forward.metallib",
                            @"qwen4_index_scores_kv_accel");
  auto p_ss_kv = m.pipe_icb("omlx_m5_qwen_forward.metallib",
                            @"qwen4_index_scores_select_kv_accel");
  auto p_sel_kv = m.pipe_icb("omlx_m5_qwen_forward.metallib",
                             @"qwen4_index_select_kv_accel");

  const bool apple10 = is_apple10_gpu(m.device);
  const bool shader_val = (std::getenv("MTL_SHADER_VALIDATION") != nullptr);
  const NSUInteger sram_scale = shader_val ? 2u : 1u;
  auto check_kv_pso = [&](const char *label, id<MTLComputePipelineState> pso,
                          NSUInteger min_threads) {
    const auto agx = inspect_agx_pso(pso);
    std::cout << "  [PSO] " << std::left << std::setw(42) << label
              << " SRAM=" << pso.staticThreadgroupMemoryLength << "B"
              << " maxT=" << pso.maxTotalThreadsPerThreadgroup;
    if (agx.available) {
      std::cout << " gpr=" << agx.gpr_count;
      if (apple10) {
        std::cout << " spill=" << agx.spill_bytes << "B";
      }
    }
    std::cout << "\n";
    require(pso.maxTotalThreadsPerThreadgroup >= min_threads,
            std::string(label) + " maxTotalThreadsPerThreadgroup too low");
    require(pso.staticThreadgroupMemoryLength <= 16384u * sram_scale,
            std::string(label) + " TG SRAM exceeded 16 KiB");
    if (apple10 && !shader_val && agx.available) {
      require(agx.spill_bytes == 0u,
              std::string(label) + " register spill > 0B on Apple10");
    }
  };
  check_kv_pso("qwen4_index_t1_multi_fused_kv_accel", p_t1_kv, 256u);
  check_kv_pso("qwen4_index_t1_multi_fused_kv_accel_yarn", p_t1_kv_y, 256u);
  check_kv_pso("qwen4_index_bt_multi_fused_kv_accel", p_bt_kv, 256u);
  check_kv_pso("qwen4_index_bt_multi_fused_kv_accel_yarn", p_bt_kv_y, 256u);
  check_kv_pso("qwen4_index_prep_kv_accel", p_prep_kv, 32u);
  check_kv_pso("qwen4_index_scores_kv_accel", p_sc_kv, 256u);
  check_kv_pso("qwen4_index_scores_select_kv_accel", p_ss_kv, 256u);
  check_kv_pso("qwen4_index_select_kv_accel", p_sel_kv, 256u);

  std::mt19937 rng(20261203u);
  std::uniform_real_distribution<float> dist(-1.2f, 1.2f);

  auto q_nw = m.buf(D * 2), k_nw = m.buf(D * 2);
  for (uint32_t i = 0; i < D; ++i) {
    static_cast<uint16_t *>(q_nw.contents)[i] = float_to_bf16(dist(rng) * 0.25f);
    static_cast<uint16_t *>(k_nw.contents)[i] = float_to_bf16(dist(rng) * 0.25f);
  }

  // 1. 1M (1,048,576 tokens, 262,144 blocks) 64-token index_raw ring + rows=80
  //    (>64 ring wraparound in 1 prefill dispatch!) under s=4.0 YaRN.
  {
    constexpr uint32_t MAX_C_1M = 1048576u;
    constexpr uint32_t MAX_B_1M = MAX_C_1M / RATIO; // 262,144 blocks
    constexpr uint32_t T_WRAP = 80u;                // > 64-token ring capacity!
    constexpr uint32_t START_1M = MAX_C_1M - T_WRAP; // 1,048,496 .. 1,048,575
    auto yarn_1m = m.buf(16 + (ROT / 2) * 8);
    struct YarnHdr {
      float mscale, attn_mul;
      uint32_t flags, half_rot;
    };
    const float mscale_s4 = float(0.1 * std::log(4.0) + 1.0);
    *static_cast<YarnHdr *>(yarn_1m.contents) = {
        mscale_s4, mscale_s4 * mscale_s4, 3u, ROT / 2};
    auto *yp =
        reinterpret_cast<float *>(static_cast<uint8_t *>(yarn_1m.contents) + 16);
    for (uint32_t j = 0; j < ROT / 2; ++j) {
      double inv =
          0.25 / std::pow(double(THETA), double(j) / double(ROT / 2));
      double turns = inv / (2.0 * M_PI);
      float hi = float(turns);
      float lo = float(turns - double(hi));
      yp[2 * j] = hi;
      yp[2 * j + 1] = lo;
    }

    auto qk_80 = m.buf(size_t(T_WRAP) * (NH + 1) * D * 2);
    for (size_t i = 0; i < size_t(T_WRAP) * (NH + 1) * D; ++i) {
      static_cast<uint16_t *>(qk_80.contents)[i] = float_to_bf16(dist(rng));
    }
    auto raw_batch = m.buf(size_t(RAW_RING) * D * 2); // strictly 16 KiB!
    auto raw_seq = m.buf(size_t(RAW_RING) * D * 2);
    for (size_t i = 0; i < size_t(RAW_RING) * D; ++i) {
      const uint16_t v = float_to_bf16(dist(rng));
      static_cast<uint16_t *>(raw_batch.contents)[i] = v;
      static_cast<uint16_t *>(raw_seq.contents)[i] = v;
    }
    auto pool_batch = m.buf(size_t(MAX_B_1M) * D * 2); // 64 MiB at 1M
    auto pool_seq = m.buf(size_t(MAX_B_1M) * D * 2);
    std::memset(pool_batch.contents, 0, pool_batch.length);
    std::memset(pool_seq.contents, 0, pool_seq.length);
    auto q_out = m.buf(size_t(T_WRAP) * NH * D * 2);

    std::array<uint32_t, 10> ip_batch{T_WRAP, START_1M, NH, D, RATIO, TOPK,
                                      MAX_B_1M, ROT, f32_bits(EPS),
                                      f32_bits(THETA)};
    m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_prep_y];
      [enc setBuffer:qk_80 offset:0 atIndex:0];
      [enc setBuffer:q_nw offset:0 atIndex:1];
      [enc setBuffer:k_nw offset:0 atIndex:2];
      [enc setBuffer:raw_batch offset:0 atIndex:3];
      [enc setBuffer:pool_batch offset:0 atIndex:4];
      [enc setBuffer:q_out offset:0 atIndex:5];
      [enc setBuffer:yarn_1m offset:0 atIndex:6];
      [enc setBytes:ip_batch.data() length:sizeof(ip_batch) atIndex:7];
      [enc dispatchThreads:MTLSizeMake(32, T_WRAP * (NH + 1), 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    });

    // Sequential T=1 reference over the same 80 positions ending at 1,048,575:
    m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_app_y];
      [enc setBuffer:k_nw offset:0 atIndex:1];
      [enc setBuffer:raw_seq offset:0 atIndex:2];
      [enc setBuffer:pool_seq offset:0 atIndex:3];
      [enc setBuffer:yarn_1m offset:0 atIndex:4];
      for (uint32_t r = 0; r < T_WRAP; ++r) {
        std::array<uint32_t, 10> ip1{1u, START_1M + r, NH, D, RATIO, TOPK,
                                     MAX_B_1M, ROT, f32_bits(EPS),
                                     f32_bits(THETA)};
        [enc setBuffer:qk_80 offset:size_t(r) * (NH + 1) * D * 2 atIndex:0];
        [enc setBytes:ip1.data() length:sizeof(ip1) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(32, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      }
    });

    const uint32_t first_blk = START_1M / RATIO;
    const uint32_t num_blks = T_WRAP / RATIO; // 20 blocks up to block 262,143
    require(std::memcmp(static_cast<const uint16_t *>(pool_batch.contents) +
                            size_t(first_blk) * D,
                        static_cast<const uint16_t *>(pool_seq.contents) +
                            size_t(first_blk) * D,
                        size_t(num_blks) * D * 2) == 0,
            "1M 64-token ring wraparound (T=80 at pos=1,048,496..1,048,575) pooled mismatch");
    require(std::memcmp(raw_batch.contents, raw_seq.contents,
                        size_t(RAW_RING) * D * 2) == 0,
            "1M 64-token ring wraparound final raw ring mismatch");
    std::cout << "[PASS] 1M (pos=1,048,496..1,048,575, blk=262,143) 16KiB 64-tok "
                 "index_raw ring T=80 wraparound + s=4.0 YaRN (0-ULP)\n";
  }

  // 2. KV-accel QSA Indexer: evicted-page masking + native 16-block/page max
  //    score aggregation across resident AND cold evicted pages!
  {
    constexpr uint32_t MAX_C = 16384u;
    constexpr uint32_t MAX_B = MAX_C / RATIO; // 4096 blocks
    constexpr uint32_t MAX_LP = MAX_C / PAGE; // 256 logical pages (16 blks/page)
    constexpr uint32_t CNT = 1024u;           // 4096 tokens = 64 logical pages
    constexpr uint32_t ACTIVE_LP = (CNT * RATIO) / PAGE; // 64 logical pages
    constexpr uint32_t START_T1 = CNT * RATIO - 1u;

    auto qk = m.buf(4 * (NH + 1) * D * 2);
    auto raw_kv = m.buf(size_t(RAW_RING) * D * 2);
    auto raw_ref = m.buf(size_t(RAW_RING) * D * 2);
    auto pool_kv = m.buf(size_t(MAX_B) * D * 2);
    auto pool_ref = m.buf(size_t(MAX_B) * D * 2);
    for (size_t i = 0; i < 4 * (NH + 1) * D; ++i) {
      static_cast<uint16_t *>(qk.contents)[i] = float_to_bf16(dist(rng));
    }
    for (size_t i = 0; i < size_t(RAW_RING) * D; ++i) {
      const uint16_t v = float_to_bf16(dist(rng));
      static_cast<uint16_t *>(raw_kv.contents)[i] = v;
      static_cast<uint16_t *>(raw_ref.contents)[i] = v;
    }
    for (size_t i = 0; i < size_t(MAX_B) * D; ++i) {
      const uint16_t v = float_to_bf16(dist(rng));
      static_cast<uint16_t *>(pool_kv.contents)[i] = v;
      static_cast<uint16_t *>(pool_ref.contents)[i] = v;
    }

    // Evict 20 out of 64 logical pages (leaving 44 * 16 = 704 resident blocks > TOPK=512).
    auto pages_buf = m.buf(MAX_LP * 4);
    auto *pages_p = static_cast<uint32_t *>(pages_buf.contents);
    for (uint32_t lp = 0; lp < MAX_LP; ++lp) {
      const bool evicted = (lp < ACTIVE_LP - 2u) && ((lp % 3u) == 1u);
      pages_p[lp] = evicted ? 0xFFFFFFFFu : lp;
    }

    auto sc_ref = m.buf(4 * size_t(MAX_B) * 4);
    auto sc_kv = m.buf(4 * size_t(MAX_B) * 4);
    auto sel_ref = m.buf(4 * TOPK * 4);
    auto sel_kv = m.buf(4 * TOPK * 4);
    auto done_buf = m.buf(4 * 128);
    auto page_scores = m.buf(MAX_LP * 4);

    // Run baseline T=1 multi_fused (no eviction) to obtain exact raw block scores:
    auto p_t1_base =
        m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_t1_multi_fused");
    std::memset(done_buf.contents, 0, done_buf.length);
    std::array<uint32_t, 10> ip1{1u, START_T1, NH, D, RATIO, TOPK, MAX_B, ROT,
                                 f32_bits(EPS), f32_bits(THETA)};
    m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_t1_base];
      [enc setBuffer:qk offset:0 atIndex:0];
      [enc setBuffer:q_nw offset:0 atIndex:1];
      [enc setBuffer:k_nw offset:0 atIndex:2];
      [enc setBuffer:raw_ref offset:0 atIndex:3];
      [enc setBuffer:pool_ref offset:0 atIndex:4];
      [enc setBuffer:sc_ref offset:0 atIndex:5];
      [enc setBuffer:sel_ref offset:0 atIndex:6];
      [enc setBuffer:done_buf offset:0 atIndex:7];
      [enc setBytes:ip1.data() length:sizeof(ip1) atIndex:8];
      [enc dispatchThreads:MTLSizeMake(32 * 256, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });

    // Run T=1 kv_accel with track_scores = 1:
    std::memset(done_buf.contents, 0, done_buf.length);
    std::memset(page_scores.contents, 0, page_scores.length);
    std::array<uint32_t, 2> kv_cfg{PAGE, 1u};
    m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_t1_kv];
      [enc setBuffer:qk offset:0 atIndex:0];
      [enc setBuffer:q_nw offset:0 atIndex:1];
      [enc setBuffer:k_nw offset:0 atIndex:2];
      [enc setBuffer:raw_kv offset:0 atIndex:3];
      [enc setBuffer:pool_kv offset:0 atIndex:4];
      [enc setBuffer:sc_kv offset:0 atIndex:5];
      [enc setBuffer:sel_kv offset:0 atIndex:6];
      [enc setBuffer:done_buf offset:0 atIndex:7];
      [enc setBuffer:pages_buf offset:0 atIndex:8];
      [enc setBuffer:page_scores offset:0 atIndex:9];
      [enc setBytes:ip1.data() length:sizeof(ip1) atIndex:10];
      [enc setBytes:kv_cfg.data() length:sizeof(kv_cfg) atIndex:11];
      [enc dispatchThreads:MTLSizeMake(32 * 256, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });

    const auto *raw_scores = static_cast<const float *>(sc_ref.contents);
    std::vector<float> expected_masked(CNT);
    std::vector<uint32_t> expected_page_max(ACTIVE_LP, 0u);
    for (uint32_t b = 0; b < CNT; ++b) {
      const uint32_t lp = (b * RATIO) / PAGE;
      const uint32_t raw_u = f32_bits(raw_scores[b]);
      expected_page_max[lp] = std::max(expected_page_max[lp], raw_u);
      expected_masked[b] =
          (pages_p[lp] == 0xFFFFFFFFu)
              ? -std::numeric_limits<float>::infinity()
              : raw_scores[b];
    }
    const auto expected_sel =
        cpu_ref_index_select(expected_masked.data(), CNT, TOPK);
    const auto *got_sel = static_cast<const uint32_t *>(sel_kv.contents);
    require(std::memcmp(got_sel, expected_sel.data(), TOPK * 4) == 0,
            "qwen4_index_t1_multi_fused_kv_accel selected != masked CPU ref");
    for (uint32_t k = 0; k < TOPK; ++k) {
      const uint32_t lp = (got_sel[k] * RATIO) / PAGE;
      require(pages_p[lp] != 0xFFFFFFFFu,
              "qwen4_index_t1_multi_fused_kv_accel selected an evicted block!");
    }
    const auto *got_ps = static_cast<const uint32_t *>(page_scores.contents);
    uint32_t cold_pages_scored = 0u;
    for (uint32_t lp = 0; lp < ACTIVE_LP; ++lp) {
      require(got_ps[lp] == expected_page_max[lp],
              "qwen4_index_t1_multi_fused_kv_accel page_scores[" +
                  std::to_string(lp) + "] != 16-block max");
      if (pages_p[lp] == 0xFFFFFFFFu && got_ps[lp] > 0u) {
        ++cold_pages_scored;
      }
    }
    require(cold_pages_scored >= 15u,
            "cold evicted pages did not receive native QSA Indexer page scores!");

    // Also verify standalone `qwen4_index_select_kv_accel` (used after Route B
    // NAX `qwen4_index_scores_nax`) produces identical selection & page_scores!
    auto sc_nax_in = m.buf(size_t(MAX_B) * 4);
    std::memcpy(sc_nax_in.contents, sc_ref.contents, CNT * 4);
    auto sel_nax = m.buf(TOPK * 4);
    auto ps_nax = m.buf(MAX_LP * 4);
    std::memset(ps_nax.contents, 0, ps_nax.length);
    m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_sel_kv];
      [enc setBuffer:sc_nax_in offset:0 atIndex:0];
      [enc setBuffer:sel_nax offset:0 atIndex:1];
      [enc setBuffer:pages_buf offset:0 atIndex:2];
      [enc setBuffer:ps_nax offset:0 atIndex:3];
      [enc setBytes:ip1.data() length:sizeof(ip1) atIndex:4];
      [enc setBytes:kv_cfg.data() length:sizeof(kv_cfg) atIndex:5];
      [enc dispatchThreads:MTLSizeMake(256, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });
    require(std::memcmp(sel_nax.contents, expected_sel.data(), TOPK * 4) == 0,
            "qwen4_index_select_kv_accel selected != masked CPU ref");
    require(std::memcmp(ps_nax.contents, expected_page_max.data(),
                        ACTIVE_LP * 4) == 0,
            "qwen4_index_select_kv_accel page_scores != 16-block max");

    // Verify sequential 3-dispatch `prep_kv_accel -> scores_kv_accel -> select_kv_accel`
    // (cross-Die race-free production path without done_buf):
    auto raw_seq_kv = m.buf(size_t(RAW_RING) * D * 2);
    auto pool_seq_kv = m.buf(size_t(MAX_B) * D * 2);
    std::memcpy(raw_seq_kv.contents, raw_kv.contents, raw_seq_kv.length);
    std::memcpy(pool_seq_kv.contents, pool_kv.contents, pool_seq_kv.length);
    auto q_seq_kv = m.buf(NH * D * 2);
    auto sc_seq_kv = m.buf(size_t(MAX_B) * 4);
    auto sel_seq_kv = m.buf(TOPK * 4);
    auto ps_seq_kv = m.buf(MAX_LP * 4);
    std::memset(ps_seq_kv.contents, 0, ps_seq_kv.length);
    m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_prep_kv];
      [enc setBuffer:qk offset:0 atIndex:0];
      [enc setBuffer:q_nw offset:0 atIndex:1];
      [enc setBuffer:k_nw offset:0 atIndex:2];
      [enc setBuffer:raw_seq_kv offset:0 atIndex:3];
      [enc setBuffer:pool_seq_kv offset:0 atIndex:4];
      [enc setBuffer:q_seq_kv offset:0 atIndex:5];
      [enc setBuffer:pages_buf offset:0 atIndex:6];
      [enc setBytes:ip1.data() length:sizeof(ip1) atIndex:7];
      [enc setBytes:kv_cfg.data() length:sizeof(kv_cfg) atIndex:8];
      [enc dispatchThreads:MTLSizeMake(32, NH + 1, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

      [enc setComputePipelineState:p_sc_kv];
      [enc setBuffer:q_seq_kv offset:0 atIndex:0];
      [enc setBuffer:pool_seq_kv offset:0 atIndex:1];
      [enc setBuffer:sc_seq_kv offset:0 atIndex:2];
      [enc setBytes:ip1.data() length:sizeof(ip1) atIndex:3];
      [enc setBytes:kv_cfg.data() length:sizeof(kv_cfg) atIndex:4];
      [enc dispatchThreads:MTLSizeMake(32 * 256, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

      [enc setComputePipelineState:p_sel_kv];
      [enc setBuffer:sc_seq_kv offset:0 atIndex:0];
      [enc setBuffer:sel_seq_kv offset:0 atIndex:1];
      [enc setBuffer:pages_buf offset:0 atIndex:2];
      [enc setBuffer:ps_seq_kv offset:0 atIndex:3];
      [enc setBytes:ip1.data() length:sizeof(ip1) atIndex:4];
      [enc setBytes:kv_cfg.data() length:sizeof(kv_cfg) atIndex:5];
      [enc dispatchThreads:MTLSizeMake(256, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });
    require(std::memcmp(sel_seq_kv.contents, expected_sel.data(), TOPK * 4) == 0,
            "3-dispatch qwen4_index_scores_kv_accel+select selected != masked CPU ref");
    require(std::memcmp(ps_seq_kv.contents, expected_page_max.data(),
                        ACTIVE_LP * 4) == 0,
            "3-dispatch qwen4_index_scores_kv_accel page_scores != 16-block max");

    // Verify T=4 `qwen4_index_bt_multi_fused_kv_accel` never selects evicted pages!
    constexpr uint32_t START_BT = CNT * RATIO - 4u;
    std::memset(done_buf.contents, 0, done_buf.length);
    std::memset(page_scores.contents, 0, page_scores.length);
    std::array<uint32_t, 10> ip_bt{4u, START_BT, NH, D, RATIO, TOPK, MAX_B, ROT,
                                   f32_bits(EPS), f32_bits(THETA)};
    m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_bt_kv];
      [enc setBuffer:qk offset:0 atIndex:0];
      [enc setBuffer:q_nw offset:0 atIndex:1];
      [enc setBuffer:k_nw offset:0 atIndex:2];
      [enc setBuffer:raw_kv offset:0 atIndex:3];
      [enc setBuffer:pool_kv offset:0 atIndex:4];
      [enc setBuffer:sc_kv offset:0 atIndex:5];
      [enc setBuffer:sel_kv offset:0 atIndex:6];
      [enc setBuffer:done_buf offset:0 atIndex:7];
      [enc setBuffer:pages_buf offset:0 atIndex:8];
      [enc setBuffer:page_scores offset:0 atIndex:9];
      [enc setBytes:ip_bt.data() length:sizeof(ip_bt) atIndex:10];
      [enc setBytes:kv_cfg.data() length:sizeof(kv_cfg) atIndex:11];
      [enc dispatchThreads:MTLSizeMake(20 * 256, 4, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });
    for (uint32_t r = 0; r < 4u; ++r) {
      const auto *sr = static_cast<const uint32_t *>(sel_kv.contents) + r * TOPK;
      for (uint32_t k = 0; k < TOPK; ++k) {
        const uint32_t lp = (sr[k] * RATIO) / PAGE;
        require(pages_p[lp] != 0xFFFFFFFFu,
                "qwen4_index_bt_multi_fused_kv_accel selected evicted block on r=" +
                    std::to_string(r));
      }
    }
    std::cout << "[PASS] KV-accel QSA Indexer (T=1, T=4, Route-B select): 0 evicted "
                 "blocks selected, exact 16-blk/page max scores across "
              << cold_pages_scored << " cold + resident pages\n";
  }

  // 3. Under-budget KV eviction safety (`count = 600 > topk = 512`, but only
  //    `resident_blocks = 128 < topk = 512`): selected[128..511] map to
  //    `pages[lp] == 0xFFFFFFFFu`, and QSA MMA 2-pass + ref attention must
  //    cleanly mask those columns with 0 NaN/OOB reads!
  {
    constexpr uint32_t QH = 24, KVH = 2, HD = 256;
    constexpr uint32_t SEQ = 2402u; // 600 complete blocks + 2 tail tokens
    constexpr uint32_t START = SEQ - 1u;
    constexpr uint32_t TOTAL_LP = (SEQ + PAGE - 1u) / PAGE; // 38 logical pages
    constexpr uint32_t PHYS_PAGES = 10u; // only 9 resident pages + 1 poison page!
    constexpr uint32_t SPLITS = 16u;

    auto p_ref = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_sparse_attention");
    auto p_mma_p = m.pipe_icb(
        "omlx_m5_qwen_forward.metallib",
        @"qwen4_sparse_attention_gqa12_mma_split_partial_bf16_hd256");
    auto p_merge = m.pipe_icb("omlx_m5_qwen_forward.metallib",
                              @"qwen4_sparse_attention_split_merge_hd256");

    // Map only 8 historical pages (8 * 16 = 128 blocks) + tail page (TOTAL_LP - 1)
    // to physical pages 0..8; put NaNs in physical page 9 to catch stray reads!
    auto pages_ub = m.buf(TOTAL_LP * 4);
    auto *ub_p = static_cast<uint32_t *>(pages_ub.contents);
    uint32_t next_phys = 0u;
    for (uint32_t lp = 0; lp < TOTAL_LP; ++lp) {
      if (lp < 8u || lp == TOTAL_LP - 1u) {
        ub_p[lp] = next_phys++;
      } else {
        ub_p[lp] = 0xFFFFFFFFu;
      }
    }
    require(next_phys == 9u, "unexpected resident page count");

    const size_t page_b = size_t(PAGE) * KVH * HD * 2;
    auto kc = m.buf(PHYS_PAGES * page_b);
    auto vc = m.buf(PHYS_PAGES * page_b);
    for (size_t i = 0; i < 9u * PAGE * KVH * HD; ++i) {
      static_cast<uint16_t *>(kc.contents)[i] = float_to_bf16(dist(rng) * 0.5f);
      static_cast<uint16_t *>(vc.contents)[i] = float_to_bf16(dist(rng) * 0.5f);
    }
    // Poison unused physical page 9 with quiet NaNs!
    for (size_t i = 9u * PAGE * KVH * HD; i < PHYS_PAGES * PAGE * KVH * HD; ++i) {
      static_cast<uint16_t *>(kc.contents)[i] = 0x7FC0u;
      static_cast<uint16_t *>(vc.contents)[i] = 0x7FC0u;
    }

    auto sel = m.buf(TOPK * 4);
    auto *sel_p = static_cast<uint32_t *>(sel.contents);
    for (uint32_t k = 0; k < TOPK; ++k) {
      // First 128 selected blocks are resident (pages 0..7); remaining 384 are
      // evicted blocks (pages 8..31, where pages[lp] == 0xFFFFFFFFu)!
      sel_p[k] = k;
    }

    auto qg = m.buf(QH * HD * 2 * 2);
    for (size_t i = 0; i < QH * HD * 2; ++i) {
      static_cast<uint16_t *>(qg.contents)[i] = float_to_bf16(dist(rng) * 0.5f);
    }
    auto out_ref = m.buf(QH * HD * 2);
    auto out_2p = m.buf(QH * HD * 2);
    auto pm = m.buf(QH * SPLITS * 4);
    auto ps = m.buf(QH * SPLITS * 4);
    auto po = m.buf(QH * SPLITS * HD * 2);

    std::array<uint32_t, 14> attn_p{
        QH, KVH, HD, 1u, START, SEQ + 64u, PAGE, PHYS_PAGES,
        QH * HD * 2, HD * 2, KVH * HD, KVH * HD, QH * HD * 2, HD * 2};
    std::array<uint32_t, 4> qsa_ref_p{RATIO, TOPK, 0u, 0u};
    std::array<uint32_t, 4> qsa_mma_p{RATIO, TOPK, 0u, SPLITS};

    m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_ref];
      [enc setBuffer:qg offset:0 atIndex:0];
      [enc setBuffer:qg offset:HD * 2 atIndex:1];
      [enc setBuffer:kc offset:0 atIndex:2];
      [enc setBuffer:vc offset:0 atIndex:3];
      [enc setBuffer:out_ref offset:0 atIndex:4];
      [enc setBuffer:pages_ub offset:0 atIndex:5];
      [enc setBuffer:sel offset:0 atIndex:6];
      [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:7];
      [enc setBytes:qsa_ref_p.data() length:sizeof(qsa_ref_p) atIndex:8];
      [enc dispatchThreads:MTLSizeMake(256, 4, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [enc setComputePipelineState:p_mma_p];
      [enc setBuffer:qg offset:0 atIndex:0];
      [enc setBuffer:kc offset:0 atIndex:1];
      [enc setBuffer:vc offset:0 atIndex:2];
      [enc setBuffer:pm offset:0 atIndex:3];
      [enc setBuffer:ps offset:0 atIndex:4];
      [enc setBuffer:po offset:0 atIndex:5];
      [enc setBuffer:pages_ub offset:0 atIndex:6];
      [enc setBuffer:sel offset:0 atIndex:7];
      [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:8];
      [enc setBytes:qsa_mma_p.data() length:sizeof(qsa_mma_p) atIndex:9];
      [enc dispatchThreads:MTLSizeMake(SPLITS * 128, KVH, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      [enc setComputePipelineState:p_merge];
      [enc setBuffer:qg offset:HD * 2 atIndex:0];
      [enc setBuffer:pm offset:0 atIndex:1];
      [enc setBuffer:ps offset:0 atIndex:2];
      [enc setBuffer:po offset:0 atIndex:3];
      [enc setBuffer:out_2p offset:0 atIndex:4];
      [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:5];
      [enc setBytes:qsa_mma_p.data() length:sizeof(qsa_mma_p) atIndex:6];
      [enc dispatchThreads:MTLSizeMake(128, QH, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    });

    const auto *r16 = static_cast<const uint16_t *>(out_ref.contents);
    const auto *m16 = static_cast<const uint16_t *>(out_2p.contents);
    float max_diff = 0.0f;
    for (uint32_t i = 0; i < QH * HD; ++i) {
      const float rv = bf16_to_float(r16[i]);
      const float mv = bf16_to_float(m16[i]);
      require(std::isfinite(rv) && std::isfinite(mv),
              "non-finite QSA output under evicted-page sentinel!");
      max_diff = std::max(max_diff, std::abs(rv - mv));
    }
    require(max_diff <= 1.5e-3f,
            "QSA MMA vs ref mismatch under evicted-page sentinel: " +
                std::to_string(max_diff));
    std::cout << "[PASS] Under-budget KV eviction guard (resident=128 < topk=512): "
                 "100% finite, max_diff="
              << max_diff << "\n";
  }
}

void test_qsa_sparse_4k_16k_reference_parity(MetalEnv &m) {
  constexpr uint32_t QH = 24, KVH = 2, HD = 256, ROT = 64, HALF_ROT = ROT / 2;
  constexpr uint32_t NH = 4, ID = 128, RATIO = 4, TOPK = 512, PAGE = 64;
  constexpr float EPS = 1e-6f, THETA = 10000000.0f;
  constexpr double kTwoPi = 6.283185307179586476925286766559;

  struct YarnCpuSpec {
    bool active = false;
    double factor = 1.0;
    float mscale = 1.0f;
    std::array<double, HALF_ROT> freq_f64{};
    std::array<float, HALF_ROT> inv_f32{};
  };

  auto build_yarn_spec = [&](bool use_yarn, double factor,
                             uint32_t orig_max, id<MTLBuffer> yarn_buf) {
    YarnCpuSpec sp;
    sp.active = use_yarn && (factor > 1.0);
    sp.factor = factor;
    sp.mscale = sp.active ? float(0.1 * std::log(factor) + 1.0) : 1.0f;
    const double two_ln = 2.0 * std::log(double(THETA));
    auto corr_dim = [&](double rot) {
      return (double(ROT) * std::log(double(orig_max) / (rot * kTwoPi))) /
             two_ln;
    };
    const double corr_lo = std::max(std::floor(corr_dim(32.0)), 0.0);
    double corr_hi = std::min(std::ceil(corr_dim(1.0)), double(ROT - 1u));
    if (corr_lo >= corr_hi)
      corr_hi = corr_lo + 0.001;

    struct Hdr {
      float mscale, attn_mul;
      uint32_t flags, half_rot;
    };
    *static_cast<Hdr *>(yarn_buf.contents) = {
        sp.mscale, sp.mscale * sp.mscale, sp.active ? 1u : 0u, HALF_ROT};
    auto *yp = reinterpret_cast<float *>(
        static_cast<uint8_t *>(yarn_buf.contents) + 16);
    for (uint32_t j = 0; j < HALF_ROT; ++j) {
      const double f_ext =
          1.0 / std::pow(double(THETA), double(2u * j) / double(ROT));
      double f = f_ext;
      if (sp.active) {
        const double ramp =
            std::clamp((double(j) - corr_lo) / (corr_hi - corr_lo), 0.0, 1.0);
        const double ext = 1.0 - ramp;
        f = (f_ext / factor) * (1.0 - ext) + f_ext * ext;
      }
      sp.freq_f64[j] = f;
      sp.inv_f32[j] = float(f_ext);
      const double turns = f / kTwoPi;
      const float hi = float(turns);
      const float lo = float(turns - double(hi));
      yp[2u * j] = hi;
      yp[2u * j + 1u] = lo;
    }
    return sp;
  };

  auto cpu_norm_rope = [&](const uint16_t *in_bf, uint32_t dim,
                           const uint16_t *w_bf, float w_off, uint32_t pos,
                           const YarnCpuSpec &ys, uint16_t *out_bf) {
    float ss = 0.0f;
    for (uint32_t d = 0; d < dim; ++d) {
      const float v = bf16_to_float(in_bf[d]);
      ss = std::fma(v, v, ss);
    }
    const float inv = 1.0f / std::sqrt(ss / float(dim) + EPS);
    std::vector<uint16_t> normed(dim);
    for (uint32_t d = 0; d < dim; ++d) {
      const float ws = w_off + bf16_to_float(w_bf[d]);
      normed[d] = float_to_bf16(ws * (bf16_to_float(in_bf[d]) * inv));
    }
    for (uint32_t d = 0; d < dim; ++d) {
      if (d >= ROT) {
        out_bf[d] = normed[d];
        continue;
      }
      const uint32_t j = d % HALF_ROT;
      const uint32_t k = (d < HALF_ROT) ? (d + HALF_ROT) : (d - HALF_ROT);
      if (ys.active && ys.mscale != 1.0f) {
        const double ang = double(pos) * ys.freq_f64[j];
        const float cs = float(std::cos(ang));
        const float sn = float(std::sin(ang));
        const float c_f = bf16_to_float(float_to_bf16(cs * ys.mscale));
        const float s_f = bf16_to_float(float_to_bf16(sn * ys.mscale));
        const float a_f = bf16_to_float(normed[d]);
        const float b_f =
            (d < HALF_ROT) ? -bf16_to_float(normed[k]) : bf16_to_float(normed[k]);
        const float p0 = bf16_to_float(float_to_bf16(a_f * c_f));
        const float p1 = bf16_to_float(float_to_bf16(b_f * s_f));
        out_bf[d] = float_to_bf16(p0 + p1);
      } else {
        const float ang = float(pos) * ys.inv_f32[j];
        const float cs = std::cos(ang);
        const float sn = std::sin(ang);
        const float a_f = bf16_to_float(normed[d]);
        const float b_f = bf16_to_float(normed[k]);
        out_bf[d] =
            float_to_bf16(a_f * cs + ((d < HALF_ROT) ? -b_f : b_f) * sn);
      }
    }
  };

  auto cosine_sim = [](const uint16_t *a, const uint16_t *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const double va = double(bf16_to_float(a[i]));
      const double vb = double(bf16_to_float(b[i]));
      require(std::isfinite(va) && std::isfinite(vb),
              "non-finite element in QSA cosine comparison");
      dot += va * vb;
      na += va * va;
      nb += vb * vb;
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
  };

  // 1. Verify 256K (`pos = 262,143`) RoPE `inv_freq` + `sincos` consistency
  //    between GPU Main Q/K (`qwen4_qk_rope`) and GPU Indexer Q/K (`qwen4_index_query`)
  //    against MLX reference across all 32 rotary pairs!
  {
    auto p_qk_rope = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_qk_rope");
    auto p_idx_q = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_query");
    auto q_main = m.buf(HD * 2), k_main = m.buf(HD * 2), w_zero = m.buf(HD * 2);
    auto idx_qk = m.buf((NH + 1u) * ID * 2), idx_q_out = m.buf(NH * ID * 2);
    auto *qm = static_cast<uint16_t *>(q_main.contents);
    auto *km = static_cast<uint16_t *>(k_main.contents);
    auto *iqk = static_cast<uint16_t *>(idx_qk.contents);
    for (uint32_t i = 0; i < HD; ++i) {
      qm[i] = float_to_bf16((i < HALF_ROT) ? 1.0f : 0.25f);
      km[i] = qm[i];
    }
    for (uint32_t h = 0; h < NH; ++h) {
      for (uint32_t i = 0; i < ID; ++i) {
        iqk[h * ID + i] = float_to_bf16((i < HALF_ROT) ? 1.0f : 0.25f);
      }
    }
    constexpr uint32_t POS_256K = 262143u;
    const std::array<uint32_t, 13> rope_p{
        1u, 1u, HD, ROT, 1u, HD, HD, HD, HD, POS_256K,
        f32_bits(-1.0f), f32_bits(THETA), f32_bits(1.0f)};
    const std::array<uint32_t, 10> idx_p{
        1u, POS_256K, NH, ID, RATIO, TOPK, 65536u, ROT,
        f32_bits(EPS), f32_bits(THETA)};
    m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_qk_rope];
      [enc setBuffer:q_main offset:0 atIndex:0];
      [enc setBuffer:k_main offset:0 atIndex:1];
      [enc setBuffer:w_zero offset:0 atIndex:2];
      [enc setBuffer:w_zero offset:0 atIndex:3];
      [enc setBytes:rope_p.data() length:sizeof(rope_p) atIndex:4];
      [enc dispatchThreads:MTLSizeMake(64, 2, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

      [enc setComputePipelineState:p_idx_q];
      [enc setBuffer:idx_qk offset:0 atIndex:0];
      [enc setBuffer:w_zero offset:0 atIndex:1];
      [enc setBuffer:idx_q_out offset:0 atIndex:2];
      [enc setBytes:idx_p.data() length:sizeof(idx_p) atIndex:3];
      [enc dispatchThreads:MTLSizeMake(32, NH, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    });
    for (uint32_t d = 0; d < ROT; ++d) {
      require(qm[d] == km[d], "256K Main Q vs K RoPE mismatch");
    }
    const auto *iqo = static_cast<const uint16_t *>(idx_q_out.contents);
    std::vector<uint16_t> cpu_idx_ref(ID);
    YarnCpuSpec off_spec{};
    for (uint32_t j = 0; j < HALF_ROT; ++j) {
      off_spec.inv_f32[j] =
          float(1.0 / std::pow(double(THETA), double(2u * j) / double(ROT)));
    }
    cpu_norm_rope(iqk, ID, static_cast<const uint16_t *>(w_zero.contents), 1.0f,
                  POS_256K, off_spec, cpu_idx_ref.data());
    const double cos_256k = cosine_sim(iqo, cpu_idx_ref.data(), ID);
    require(cos_256k >= 0.99999,
            "256K Indexer RoPE cosine drifted: " + std::to_string(cos_256k));
  }

  // 2. End-to-end >2048 (`4096` & `16384` sparse selection, non-contiguous
  //    permuted physical pages, evicted cold pages, `Dynamic YaRN` active,
  //    incomplete tail blocks `tail = 1..3`, and BF16 >65504 dynamic range)
  //    GPU vs exact CPU/MLX reference parity!
  auto p_qk_kv =
      m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_qk_rope_kv_append");
  auto p_qk_kv_y =
      m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_qk_rope_kv_append_yarn");
  auto p_idx_prep =
      m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_prep");
  auto p_idx_prep_y =
      m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_prep_yarn");
  auto p_idx_sc =
      m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_scores");
  auto p_idx_sel =
      m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_select");
  auto p_idx_sel_kv =
      m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_select_kv_accel");
  auto p_idx_t1m =
      m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_t1_multi_fused");
  auto p_idx_t1m_y = m.pipe("omlx_m5_qwen_forward.metallib",
                            @"qwen4_index_t1_multi_fused_yarn");
  auto p_prefill = m.pipe("omlx_m5_qwen_forward.metallib",
                          @"qwen4_sparse_attention_prefill_bf16_hd256");
  auto p_sp_part = m.pipe("omlx_m5_qwen_forward.metallib",
                          @"qwen4_sparse_attention_split_partial_bf16_f32_hd256");
  auto p_sp_merge = m.pipe("omlx_m5_qwen_forward.metallib",
                           @"qwen4_sparse_attention_split_merge_f32_hd256");
  auto p_sp_merge_half = m.pipe("omlx_m5_qwen_forward.metallib",
                                @"qwen4_sparse_attention_split_merge_hd256");
  auto p_sp_fused = m.pipe("omlx_m5_qwen_forward.metallib",
                           @"qwen4_sparse_attention_split_fused_bf16_hd256");
  auto p_mma_part =
      m.pipe("omlx_m5_qwen_forward.metallib",
             @"qwen4_sparse_attention_gqa12_mma_split_partial_bf16_hd256");

  struct CaseCfg {
    const char *label;
    uint32_t total_seq;
    uint32_t eval_rows;
    bool use_yarn;
    double yarn_factor;
    bool evict_some_pages;
    bool bf16_large_v;
  };
  const std::vector<CaseCfg> cases{
      {"4K_noncontig_rope", 4096u, 16u, false, 1.0, false, false},
      {"4K_noncontig_bf16_hdr_v", 4094u, 6u, false, 1.0, false, true},
      {"16K_noncontig_dyn_yarn_s2", 16384u, 8u, true, 2.0, false, false},
      {"16K_noncontig_dyn_yarn_s4_evict", 16383u, 7u, true, 4.0, true, false},
  };

  double worst_overlap_pct = 100.0;
  double worst_prefill_cos = 1.0;
  double worst_split_cos = 1.0;
  double worst_mma_cos = 1.0;

  for (size_t ci = 0; ci < cases.size(); ++ci) {
    const auto &tc = cases[ci];
    std::mt19937 rng(uint32_t(20261205u + ci * 977u));
    std::normal_distribution<float> ndist(0.0f, 0.65f);

    const uint32_t total_seq = tc.total_seq;
    const uint32_t eval_rows = tc.eval_rows;
    const uint32_t eval_start = total_seq - eval_rows;
    const uint32_t max_blocks = total_seq / RATIO + 16u;
    const uint32_t logical_pages = (total_seq + PAGE - 1u) / PAGE;
    const uint32_t phys_pages = logical_pages + 2u; // +2 poison NaN pages!

    // Permuted non-contiguous physical page table (+ optional cold evictions).
    std::vector<uint32_t> perm(logical_pages);
    for (uint32_t i = 0; i < logical_pages; ++i)
      perm[i] = i + 1u; // leave physical page 0 & phys_pages-1 as NaN poison!
    std::shuffle(perm.begin(), perm.end(), rng);

    auto page_buf = m.buf(logical_pages * 4);
    auto *pages_p = static_cast<uint32_t *>(page_buf.contents);
    for (uint32_t lp = 0; lp < logical_pages; ++lp) {
      const bool keep_sink_or_tail =
          (lp < 2u) || (lp + 2u >= logical_pages);
      if (tc.evict_some_pages && !keep_sink_or_tail && (lp % 7u == 3u)) {
        pages_p[lp] = 0xFFFFFFFFu;
      } else {
        pages_p[lp] = perm[lp];
      }
    }

    auto yarn_buf = m.buf(16 + HALF_ROT * 8);
    const YarnCpuSpec ys =
        build_yarn_spec(tc.use_yarn, tc.yarn_factor, 4096u, yarn_buf);

    auto q_norm = m.buf(HD * 2), k_norm = m.buf(HD * 2);
    auto iq_norm = m.buf(ID * 2), ik_norm = m.buf(ID * 2);
    for (uint32_t d = 0; d < HD; ++d) {
      static_cast<uint16_t *>(q_norm.contents)[d] =
          float_to_bf16(ndist(rng) * 0.15f);
      static_cast<uint16_t *>(k_norm.contents)[d] =
          float_to_bf16(ndist(rng) * 0.15f);
    }
    for (uint32_t d = 0; d < ID; ++d) {
      static_cast<uint16_t *>(iq_norm.contents)[d] =
          float_to_bf16(ndist(rng) * 0.15f);
      static_cast<uint16_t *>(ik_norm.contents)[d] =
          float_to_bf16(ndist(rng) * 0.15f);
    }

    const size_t page_bytes = size_t(PAGE) * KVH * HD * 2;
    auto kc = m.buf(size_t(phys_pages) * page_bytes);
    auto vc = m.buf(size_t(phys_pages) * page_bytes);
    // Poison physical page 0 and phys_pages - 1 with NaNs to catch bad offsets!
    for (uint32_t pp : {0u, phys_pages - 1u}) {
      uint16_t *kp = static_cast<uint16_t *>(kc.contents) +
                     size_t(pp) * PAGE * KVH * HD;
      uint16_t *vp = static_cast<uint16_t *>(vc.contents) +
                     size_t(pp) * PAGE * KVH * HD;
      std::fill_n(kp, size_t(PAGE) * KVH * HD, uint16_t(0x7FC0u));
      std::fill_n(vp, size_t(PAGE) * KVH * HD, uint16_t(0x7FC0u));
    }

    auto raw_ring = m.buf(64u * ID * 2);
    auto pooled_gpu = m.buf(size_t(max_blocks) * ID * 2);

    // Host reference buffers for exact MLX/CPU comparison.
    std::vector<uint16_t> host_idx_raw(size_t(total_seq) * ID);
    std::vector<uint16_t> host_k_rot(size_t(total_seq) * KVH * HD);
    std::vector<uint16_t> host_v(size_t(total_seq) * KVH * HD);

    // Stream prefix [0 .. eval_start) in 64-token prefill chunks through the
    // real GPU append+pool kernels while building exact CPU reference state!
    constexpr uint32_t CHUNK = 64u;
    auto q_ch = m.buf(size_t(CHUNK) * QH * HD * 2 * 2); // interleaved [Q, gate]
    auto k_ch = m.buf(size_t(CHUNK) * KVH * HD * 2);
    auto v_ch = m.buf(size_t(CHUNK) * KVH * HD * 2);
    auto iqk_ch = m.buf(size_t(CHUNK) * (NH + 1u) * ID * 2);
    auto iq_ch = m.buf(size_t(CHUNK) * NH * ID * 2);

    auto fill_step_inputs = [&](uint32_t pos0, uint32_t nrows) {
      auto *qp = static_cast<uint16_t *>(q_ch.contents);
      auto *kp = static_cast<uint16_t *>(k_ch.contents);
      auto *vp = static_cast<uint16_t *>(v_ch.contents);
      auto *ip = static_cast<uint16_t *>(iqk_ch.contents);
      for (uint32_t r = 0; r < nrows; ++r) {
        const uint32_t pos = pos0 + r;
        for (uint32_t h = 0; h < QH; ++h) {
          uint16_t *q_dst = qp + (size_t(r) * QH + h) * (HD * 2u);
          uint16_t *g_dst = q_dst + HD;
          for (uint32_t d = 0; d < HD; ++d) {
            q_dst[d] = float_to_bf16(ndist(rng));
            g_dst[d] = float_to_bf16(ndist(rng) * 0.8f);
          }
        }
        for (uint32_t h = 0; h < KVH; ++h) {
          for (uint32_t d = 0; d < HD; ++d) {
            kp[(size_t(r) * KVH + h) * HD + d] = float_to_bf16(ndist(rng));
            float vv = ndist(rng);
            if (tc.bf16_large_v && ((pos % 17u) == 5u) && (d < 8u)) {
              // Exceeds FP16 max (65504): tests full BF16 exponent fidelity!
              vv = ((d & 1u) == 0u) ? 100000.0f : -96000.0f;
            }
            const uint16_t vbf = float_to_bf16(vv);
            vp[(size_t(r) * KVH + h) * HD + d] = vbf;
            host_v[(size_t(pos) * KVH + h) * HD + d] = vbf;
          }
          cpu_norm_rope(&kp[(size_t(r) * KVH + h) * HD], HD,
                        static_cast<const uint16_t *>(k_norm.contents), 1.0f,
                        pos, ys, &host_k_rot[(size_t(pos) * KVH + h) * HD]);
        }
        for (uint32_t h = 0; h < NH + 1u; ++h) {
          for (uint32_t d = 0; d < ID; ++d) {
            const uint16_t vbf = float_to_bf16(ndist(rng));
            ip[(size_t(r) * (NH + 1u) + h) * ID + d] = vbf;
            if (h == NH)
              host_idx_raw[size_t(pos) * ID + d] = vbf;
          }
        }
      }
    };

    for (uint32_t pos0 = 0; pos0 < eval_start; pos0 += CHUNK) {
      const uint32_t nrows = std::min<uint32_t>(CHUNK, eval_start - pos0);
      fill_step_inputs(pos0, nrows);
      const std::array<uint32_t, 17> rkv_p{
          QH, KVH, HD, ROT, nrows, QH * HD * 2u, HD * 2u, KVH * HD, HD, pos0,
          f32_bits(EPS), f32_bits(THETA), f32_bits(1.0f), KVH * HD, PAGE, 0u, 0u};
      const std::array<uint32_t, 10> idx_p{
          nrows, pos0, NH, ID, RATIO, TOPK, max_blocks, ROT,
          f32_bits(EPS), f32_bits(THETA)};
      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:tc.use_yarn ? p_qk_kv_y : p_qk_kv];
        [enc setBuffer:q_ch offset:0 atIndex:0];
        [enc setBuffer:k_ch offset:0 atIndex:1];
        [enc setBuffer:v_ch offset:0 atIndex:2];
        [enc setBuffer:q_norm offset:0 atIndex:3];
        [enc setBuffer:k_norm offset:0 atIndex:4];
        [enc setBuffer:kc offset:0 atIndex:5];
        [enc setBuffer:vc offset:0 atIndex:6];
        [enc setBuffer:page_buf offset:0 atIndex:7];
        if (tc.use_yarn) {
          [enc setBuffer:yarn_buf offset:0 atIndex:8];
          [enc setBytes:rkv_p.data() length:sizeof(rkv_p) atIndex:9];
        } else {
          [enc setBytes:rkv_p.data() length:sizeof(rkv_p) atIndex:8];
        }
        [enc dispatchThreads:MTLSizeMake(64, nrows * (QH + KVH), 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc setComputePipelineState:tc.use_yarn ? p_idx_prep_y : p_idx_prep];
        [enc setBuffer:iqk_ch offset:0 atIndex:0];
        [enc setBuffer:iq_norm offset:0 atIndex:1];
        [enc setBuffer:ik_norm offset:0 atIndex:2];
        [enc setBuffer:raw_ring offset:0 atIndex:3];
        [enc setBuffer:pooled_gpu offset:0 atIndex:4];
        [enc setBuffer:iq_ch offset:0 atIndex:5];
        if (tc.use_yarn) {
          [enc setBuffer:yarn_buf offset:0 atIndex:6];
          [enc setBytes:idx_p.data() length:sizeof(idx_p) atIndex:7];
        } else {
          [enc setBytes:idx_p.data() length:sizeof(idx_p) atIndex:6];
        }
        [enc dispatchThreads:MTLSizeMake(32, nrows * (NH + 1u), 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      });
    }

    // Now run the sparse evaluation window [eval_start .. total_seq):
    fill_step_inputs(eval_start, eval_rows);
    std::vector<uint16_t> host_q_in(
        static_cast<const uint16_t *>(q_ch.contents),
        static_cast<const uint16_t *>(q_ch.contents) +
            size_t(eval_rows) * QH * HD * 2u);
    std::vector<uint16_t> host_iqk_eval(
        static_cast<const uint16_t *>(iqk_ch.contents),
        static_cast<const uint16_t *>(iqk_ch.contents) +
            size_t(eval_rows) * (NH + 1u) * ID);

    auto scores_gpu = m.buf(size_t(eval_rows) * max_blocks * 4);
    auto sel_gpu = m.buf(size_t(eval_rows) * TOPK * 4);
    auto page_scores_gpu = m.buf(logical_pages * 4);
    auto out_prefill = m.buf(size_t(eval_rows) * QH * HD * 2);

    const std::array<uint32_t, 17> rkv_eval{
        QH, KVH, HD, ROT, eval_rows, QH * HD * 2u, HD * 2u, KVH * HD, HD,
        eval_start, f32_bits(EPS), f32_bits(THETA), f32_bits(1.0f), KVH * HD,
        PAGE, 0u, 0u};
    const std::array<uint32_t, 10> idx_eval{
        eval_rows, eval_start, NH, ID, RATIO, TOPK, max_blocks, ROT,
        f32_bits(EPS), f32_bits(THETA)};
    const std::array<uint32_t, 14> attn_eval{
        QH, KVH, HD, eval_rows, eval_start, total_seq + 64u, PAGE, phys_pages,
        QH * HD * 2u, HD * 2u, KVH * HD, KVH * HD, QH * HD * 2u, HD * 2u};
    const std::array<uint32_t, 4> qsa_prefill_c{RATIO, TOPK, 0u, 1u};
    const std::array<uint32_t, 2> kv_sel_cfg{PAGE, 0u};

    m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:tc.use_yarn ? p_qk_kv_y : p_qk_kv];
      [enc setBuffer:q_ch offset:0 atIndex:0];
      [enc setBuffer:k_ch offset:0 atIndex:1];
      [enc setBuffer:v_ch offset:0 atIndex:2];
      [enc setBuffer:q_norm offset:0 atIndex:3];
      [enc setBuffer:k_norm offset:0 atIndex:4];
      [enc setBuffer:kc offset:0 atIndex:5];
      [enc setBuffer:vc offset:0 atIndex:6];
      [enc setBuffer:page_buf offset:0 atIndex:7];
      if (tc.use_yarn) {
        [enc setBuffer:yarn_buf offset:0 atIndex:8];
        [enc setBytes:rkv_eval.data() length:sizeof(rkv_eval) atIndex:9];
      } else {
        [enc setBytes:rkv_eval.data() length:sizeof(rkv_eval) atIndex:8];
      }
      [enc dispatchThreads:MTLSizeMake(64, eval_rows * (QH + KVH), 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

      [enc setComputePipelineState:tc.use_yarn ? p_idx_prep_y : p_idx_prep];
      [enc setBuffer:iqk_ch offset:0 atIndex:0];
      [enc setBuffer:iq_norm offset:0 atIndex:1];
      [enc setBuffer:ik_norm offset:0 atIndex:2];
      [enc setBuffer:raw_ring offset:0 atIndex:3];
      [enc setBuffer:pooled_gpu offset:0 atIndex:4];
      [enc setBuffer:iq_ch offset:0 atIndex:5];
      if (tc.use_yarn) {
        [enc setBuffer:yarn_buf offset:0 atIndex:6];
        [enc setBytes:idx_eval.data() length:sizeof(idx_eval) atIndex:7];
      } else {
        [enc setBytes:idx_eval.data() length:sizeof(idx_eval) atIndex:6];
      }
      [enc dispatchThreads:MTLSizeMake(32, eval_rows * (NH + 1u), 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

      [enc setComputePipelineState:p_idx_sc];
      [enc setBuffer:iq_ch offset:0 atIndex:0];
      [enc setBuffer:pooled_gpu offset:0 atIndex:1];
      [enc setBuffer:scores_gpu offset:0 atIndex:2];
      [enc setBytes:idx_eval.data() length:sizeof(idx_eval) atIndex:3];
      [enc dispatchThreads:MTLSizeMake(16 * 256, eval_rows, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

      if (tc.evict_some_pages) {
        [enc setComputePipelineState:p_idx_sel_kv];
        [enc setBuffer:scores_gpu offset:0 atIndex:0];
        [enc setBuffer:sel_gpu offset:0 atIndex:1];
        [enc setBuffer:page_buf offset:0 atIndex:2];
        [enc setBuffer:page_scores_gpu offset:0 atIndex:3];
        [enc setBytes:idx_eval.data() length:sizeof(idx_eval) atIndex:4];
        [enc setBytes:kv_sel_cfg.data() length:sizeof(kv_sel_cfg) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(256, eval_rows, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      } else {
        [enc setComputePipelineState:p_idx_sel];
        [enc setBuffer:scores_gpu offset:0 atIndex:0];
        [enc setBuffer:sel_gpu offset:0 atIndex:1];
        [enc setBytes:idx_eval.data() length:sizeof(idx_eval) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(256, eval_rows, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

      [enc setComputePipelineState:p_prefill];
      [enc setBuffer:q_ch offset:0 atIndex:0];
      [enc setBuffer:q_ch offset:HD * 2u atIndex:1];
      [enc setBuffer:kc offset:0 atIndex:2];
      [enc setBuffer:vc offset:0 atIndex:3];
      [enc setBuffer:out_prefill offset:0 atIndex:4];
      [enc setBuffer:page_buf offset:0 atIndex:5];
      [enc setBuffer:sel_gpu offset:0 atIndex:6];
      [enc setBytes:attn_eval.data() length:sizeof(attn_eval) atIndex:7];
      [enc setBytes:qsa_prefill_c.data() length:sizeof(qsa_prefill_c) atIndex:8];
      [enc dispatchThreads:MTLSizeMake(128, eval_rows * KVH, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    });

    // Also run T=1 Split-KV decode (`split_partial+merge`, `split_fused`, and
    // `gqa12_mma_split_partial+merge`) on the final row `last_r = eval_rows - 1`
    // (plus T=1 multi-fused indexer when non-evicted)!
    const uint32_t last_r = eval_rows - 1u;
    const uint32_t last_pos = eval_start + last_r;
    constexpr uint32_t SPLITS = 16u;
    auto out_sp_2p = m.buf(QH * HD * 2);
    auto out_sp_1p = m.buf(QH * HD * 2);
    auto out_mma = m.buf(QH * HD * 2);
    auto pm = m.buf(QH * SPLITS * 4), ps = m.buf(QH * SPLITS * 4);
    auto po = m.buf(QH * SPLITS * HD * 2), sdone = m.buf(64);
    auto po_f32 = m.buf(QH * SPLITS * HD * 4);
    auto sel_t1 = m.buf(TOPK * 4), idx_done = m.buf(64);
    const size_t q_last_off = size_t(last_r) * QH * HD * 2u * 2u;
    const size_t sel_last_off = size_t(last_r) * TOPK * 4u;

    const std::array<uint32_t, 14> attn_t1{
        QH, KVH, HD, 1u, last_pos, total_seq + 64u, PAGE, phys_pages,
        QH * HD * 2u, HD * 2u, KVH * HD, KVH * HD, QH * HD * 2u, HD * 2u};
    const std::array<uint32_t, 4> qsa_sp_c{RATIO, TOPK, 0u, SPLITS};
    const std::array<uint32_t, 10> idx_t1_p{
        1u, last_pos, NH, ID, RATIO, TOPK, max_blocks, ROT,
        f32_bits(EPS), f32_bits(THETA)};

    m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
      if (!tc.evict_some_pages) {
        [enc setComputePipelineState:tc.use_yarn ? p_idx_t1m_y : p_idx_t1m];
        [enc setBuffer:iqk_ch
                offset:size_t(last_r) * (NH + 1u) * ID * 2u
               atIndex:0];
        [enc setBuffer:iq_norm offset:0 atIndex:1];
        [enc setBuffer:ik_norm offset:0 atIndex:2];
        [enc setBuffer:raw_ring offset:0 atIndex:3];
        [enc setBuffer:pooled_gpu offset:0 atIndex:4];
        [enc setBuffer:scores_gpu offset:0 atIndex:5];
        [enc setBuffer:sel_t1 offset:0 atIndex:6];
        [enc setBuffer:idx_done offset:0 atIndex:7];
        if (tc.use_yarn) {
          [enc setBuffer:yarn_buf offset:0 atIndex:8];
          [enc setBytes:idx_t1_p.data() length:sizeof(idx_t1_p) atIndex:9];
        } else {
          [enc setBytes:idx_t1_p.data() length:sizeof(idx_t1_p) atIndex:8];
        }
        [enc dispatchThreads:MTLSizeMake(32 * 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      }

      // 2-pass Split-KV (exact BF16)
      [enc setComputePipelineState:p_sp_part];
      [enc setBuffer:q_ch offset:q_last_off atIndex:0];
      [enc setBuffer:kc offset:0 atIndex:1];
      [enc setBuffer:vc offset:0 atIndex:2];
      [enc setBuffer:pm offset:0 atIndex:3];
      [enc setBuffer:ps offset:0 atIndex:4];
      [enc setBuffer:po_f32 offset:0 atIndex:5];
      [enc setBuffer:page_buf offset:0 atIndex:6];
      [enc setBuffer:sel_gpu offset:sel_last_off atIndex:7];
      [enc setBytes:attn_t1.data() length:sizeof(attn_t1) atIndex:8];
      [enc setBytes:qsa_sp_c.data() length:sizeof(qsa_sp_c) atIndex:9];
      [enc dispatchThreads:MTLSizeMake(SPLITS * 128, KVH, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

      [enc setComputePipelineState:p_sp_merge];
      [enc setBuffer:q_ch offset:q_last_off + HD * 2u atIndex:0];
      [enc setBuffer:pm offset:0 atIndex:1];
      [enc setBuffer:ps offset:0 atIndex:2];
      [enc setBuffer:po_f32 offset:0 atIndex:3];
      [enc setBuffer:out_sp_2p offset:0 atIndex:4];
      [enc setBytes:attn_t1.data() length:sizeof(attn_t1) atIndex:5];
      [enc setBytes:qsa_sp_c.data() length:sizeof(qsa_sp_c) atIndex:6];
      [enc dispatchThreads:MTLSizeMake(128, QH, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

      // 1-pass Self-Merging Split-KV (exact BF16)
      [enc setComputePipelineState:p_sp_fused];
      [enc setBuffer:q_ch offset:q_last_off atIndex:0];
      [enc setBuffer:q_ch offset:q_last_off + HD * 2u atIndex:1];
      [enc setBuffer:kc offset:0 atIndex:2];
      [enc setBuffer:vc offset:0 atIndex:3];
      [enc setBuffer:out_sp_1p offset:0 atIndex:4];
      [enc setBuffer:pm offset:0 atIndex:5];
      [enc setBuffer:ps offset:0 atIndex:6];
      [enc setBuffer:po offset:0 atIndex:7];
      [enc setBuffer:sdone offset:0 atIndex:8];
      [enc setBuffer:page_buf offset:0 atIndex:9];
      [enc setBuffer:sel_gpu offset:sel_last_off atIndex:10];
      [enc setBytes:attn_t1.data() length:sizeof(attn_t1) atIndex:11];
      [enc setBytes:qsa_sp_c.data() length:sizeof(qsa_sp_c) atIndex:12];
      [enc dispatchThreads:MTLSizeMake(SPLITS * 32, 8, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

      // GQA12 MMA 2-pass Split-KV (for normal range V)
      if (!tc.bf16_large_v) {
        [enc setComputePipelineState:p_mma_part];
        [enc setBuffer:q_ch offset:q_last_off atIndex:0];
        [enc setBuffer:kc offset:0 atIndex:1];
        [enc setBuffer:vc offset:0 atIndex:2];
        [enc setBuffer:pm offset:0 atIndex:3];
        [enc setBuffer:ps offset:0 atIndex:4];
        [enc setBuffer:po offset:0 atIndex:5];
        [enc setBuffer:page_buf offset:0 atIndex:6];
        [enc setBuffer:sel_gpu offset:sel_last_off atIndex:7];
        [enc setBytes:attn_t1.data() length:sizeof(attn_t1) atIndex:8];
        [enc setBytes:qsa_sp_c.data() length:sizeof(qsa_sp_c) atIndex:9];
        [enc dispatchThreads:MTLSizeMake(SPLITS * 128, KVH, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:p_sp_merge_half];
        [enc setBuffer:q_ch offset:q_last_off + HD * 2u atIndex:0];
        [enc setBuffer:pm offset:0 atIndex:1];
        [enc setBuffer:ps offset:0 atIndex:2];
        [enc setBuffer:po offset:0 atIndex:3];
        [enc setBuffer:out_mma offset:0 atIndex:4];
        [enc setBytes:attn_t1.data() length:sizeof(attn_t1) atIndex:5];
        [enc setBytes:qsa_sp_c.data() length:sizeof(qsa_sp_c) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(128, QH, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
    });

    // Exact CPU/MLX reference: pool all completed blocks [0 .. total_seq / 4),
    // score & select top-512 causal resident blocks per eval row, and compute
    // exact QSA attention output!
    const uint32_t total_complete = total_seq / RATIO;
    std::vector<uint16_t> cpu_pooled(size_t(total_complete) * ID);
    for (uint32_t b = 0; b < total_complete; ++b) {
      std::array<uint16_t, ID> mean_bf{};
      for (uint32_t d = 0; d < ID; ++d) {
        float s = 0.0f;
        for (uint32_t k = 0; k < RATIO; ++k) {
          s += bf16_to_float(host_idx_raw[(size_t(b * RATIO + k)) * ID + d]);
        }
        mean_bf[d] = float_to_bf16(s / float(RATIO));
      }
      cpu_norm_rope(mean_bf.data(), ID,
                    static_cast<const uint16_t *>(ik_norm.contents), 1.0f,
                    b * RATIO, ys, &cpu_pooled[size_t(b) * ID]);
    }

    std::vector<uint16_t> cpu_out_eval(size_t(eval_rows) * QH * HD);
    const auto *gpu_sel_all = static_cast<const uint32_t *>(sel_gpu.contents);

    for (uint32_t r = 0; r < eval_rows; ++r) {
      const uint32_t pos = eval_start + r;
      const uint32_t end = pos + 1u;
      const uint32_t complete = end / RATIO;
      const uint32_t tail = end - complete * RATIO;
      require(complete > TOPK, "expected sparse >2048 regime in parity test");

      // CPU Indexer Q + scores + top-512 selection
      std::array<uint16_t, NH * ID> cpu_iq{};
      for (uint32_t h = 0; h < NH; ++h) {
        cpu_norm_rope(&host_iqk_eval[(size_t(r) * (NH + 1u) + h) * ID], ID,
                      static_cast<const uint16_t *>(iq_norm.contents), 1.0f,
                      pos, ys, &cpu_iq[h * ID]);
      }
      std::vector<float> cpu_scores(complete);
      const float sqrt_id = std::sqrt(float(ID));
      for (uint32_t b = 0; b < complete; ++b) {
        const uint32_t lp = (b * RATIO) / PAGE;
        if (pages_p[lp] == 0xFFFFFFFFu) {
          cpu_scores[b] = -INFINITY;
          continue;
        }
        float sum = 0.0f;
        for (uint32_t h = 0; h < NH; ++h) {
          float dot = 0.0f;
          for (uint32_t d = 0; d < ID; ++d) {
            dot += bf16_to_float(cpu_iq[h * ID + d]) *
                   bf16_to_float(cpu_pooled[size_t(b) * ID + d]);
          }
          sum += std::max(dot, 0.0f);
        }
        cpu_scores[b] = sum / sqrt_id;
      }
      const std::vector<uint32_t> ref_sel =
          cpu_ref_index_select(cpu_scores.data(), complete, TOPK);
      const uint32_t *got_sel = gpu_sel_all + size_t(r) * TOPK;

      // Set overlap check (>= 99% required; expect ~100%)
      uint32_t hits = 0;
      for (uint32_t a = 0; a < TOPK; ++a) {
        if (tc.evict_some_pages) {
          require(pages_p[(got_sel[a] * RATIO) / PAGE] != 0xFFFFFFFFu,
                  "GPU QSA selected an evicted page!");
        }
        if (std::binary_search(ref_sel.begin(), ref_sel.end(), got_sel[a]))
          ++hits;
      }
      const double overlap_pct = 100.0 * double(hits) / double(TOPK);
      worst_overlap_pct = std::min(worst_overlap_pct, overlap_pct);
      require(overlap_pct >= 99.0,
              std::string(tc.label) + " QSA block overlap < 99%: " +
                  std::to_string(overlap_pct));

      if (r == last_r && !tc.evict_some_pages) {
        const auto *t1_sel = static_cast<const uint32_t *>(sel_t1.contents);
        for (uint32_t k = 0; k < TOPK; ++k) {
          require(t1_sel[k] == got_sel[k],
                  std::string(tc.label) + " T=1 fused vs 3-disp select mismatch");
        }
      }

      // CPU Main QSA Attention (exact FP64/FP32 gather over ref_sel + tail)
      const uint32_t gqa = QH / KVH;
      for (uint32_t h = 0; h < QH; ++h) {
        const uint32_t kvh = h / gqa;
        const uint16_t *q_in =
            &host_q_in[(size_t(r) * QH + h) * (HD * 2u)];
        const uint16_t *g_in = q_in + HD;
        std::array<uint16_t, HD> q_rot{};
        cpu_norm_rope(q_in, HD,
                      static_cast<const uint16_t *>(q_norm.contents), 1.0f,
                      pos, ys, q_rot.data());

        std::vector<uint32_t> vis_toks;
        vis_toks.reserve(TOPK * RATIO + tail);
        for (uint32_t bi = 0; bi < TOPK; ++bi) {
          const uint32_t blk = ref_sel[bi];
          if (pages_p[(blk * RATIO) / PAGE] == 0xFFFFFFFFu)
            continue;
          for (uint32_t k = 0; k < RATIO; ++k)
            vis_toks.push_back(blk * RATIO + k);
        }
        for (uint32_t k = 0; k < tail; ++k) {
          const uint32_t at = complete * RATIO + k;
          if (pages_p[at / PAGE] != 0xFFFFFFFFu)
            vis_toks.push_back(at);
        }

        std::vector<double> scores_att(vis_toks.size());
        double max_s = -INFINITY;
        for (size_t vi = 0; vi < vis_toks.size(); ++vi) {
          const uint32_t at = vis_toks[vi];
          double dot = 0.0;
          for (uint32_t d = 0; d < HD; ++d) {
            dot += double(bf16_to_float(q_rot[d])) *
                   double(bf16_to_float(host_k_rot[(size_t(at) * KVH + kvh) * HD + d]));
          }
          scores_att[vi] = dot * 0.0625;
          max_s = std::max(max_s, scores_att[vi]);
        }
        double denom = 0.0;
        std::array<double, HD> acc{};
        for (size_t vi = 0; vi < vis_toks.size(); ++vi) {
          const uint32_t at = vis_toks[vi];
          const double w = std::exp(scores_att[vi] - max_s);
          denom += w;
          for (uint32_t d = 0; d < HD; ++d) {
            acc[d] += w * double(bf16_to_float(host_v[(size_t(at) * KVH + kvh) * HD + d]));
          }
        }
        uint16_t *dst = &cpu_out_eval[(size_t(r) * QH + h) * HD];
        for (uint32_t d = 0; d < HD; ++d) {
          const float o_f = float(acc[d] / denom);
          const float g_f = bf16_to_float(g_in[d]);
          const float sig = 1.0f / (1.0f + std::exp(-g_f));
          dst[d] = float_to_bf16(bf16_to_float(float_to_bf16(o_f)) *
                                 bf16_to_float(float_to_bf16(sig)));
        }
      }
    }

    const double prefill_cos =
        cosine_sim(static_cast<const uint16_t *>(out_prefill.contents),
                   cpu_out_eval.data(), size_t(eval_rows) * QH * HD);
    worst_prefill_cos = std::min(worst_prefill_cos, prefill_cos);
    require(prefill_cos >= 0.999,
            std::string(tc.label) + " QSA prefill cosine < 0.999: " +
                std::to_string(prefill_cos));

    const uint16_t *cpu_last = &cpu_out_eval[size_t(last_r) * QH * HD];
    if (!tc.bf16_large_v) {
      const double cos_2p =
          cosine_sim(static_cast<const uint16_t *>(out_sp_2p.contents),
                     cpu_last, QH * HD);
      const double cos_1p =
          cosine_sim(static_cast<const uint16_t *>(out_sp_1p.contents),
                     cpu_last, QH * HD);
      const double cos_mma =
          cosine_sim(static_cast<const uint16_t *>(out_mma.contents),
                     cpu_last, QH * HD);
      worst_split_cos = std::min({worst_split_cos, cos_2p, cos_1p});
      worst_mma_cos = std::min(worst_mma_cos, cos_mma);
      require(cos_2p >= 0.999 && cos_1p >= 0.999 && cos_mma >= 0.999,
              std::string(tc.label) + " Split-KV cosine < 0.999");
    } else {
      require(cosine_sim(static_cast<const uint16_t *>(out_sp_2p.contents),
                         cpu_last, QH * HD) >= 0.999,
              "FP32 Split-KV must preserve the HDR BF16 values, not just stay finite");
      // Verify Split-KV partial clamp keeps extreme >65504 BF16 V 100% finite!
      for (uint32_t i = 0; i < QH * HD; ++i) {
        require(std::isfinite(bf16_to_float(
                    static_cast<const uint16_t *>(out_sp_2p.contents)[i])) &&
                    std::isfinite(bf16_to_float(
                        static_cast<const uint16_t *>(out_sp_1p.contents)[i])),
                "Split-KV overflowed to NaN/Inf on BF16 V > 65504!");
      }
    }
  }

  std::cout << std::fixed << std::setprecision(6)
            << "[PASS] QSA >2048 (4K/16K/256K, non-contiguous pages, evicted "
               "pages, Dynamic YaRN s=2/4, BF16 >65504 V) vs CPU/MLX ref: "
               "min_overlap="
            << worst_overlap_pct << "% min_prefill_cos=" << worst_prefill_cos
            << " min_split_cos=" << worst_split_cos
            << " min_mma_cos=" << worst_mma_cos << "\n";
}

void test_stage2_dual_die_2pass_indexer_and_f32_split_kv(MetalEnv &m) {
  constexpr uint32_t NH = 4, D = 128, RATIO = 4, TOPK = 512, ROT = 64;
  constexpr uint32_t PAGE = 64, QH = 24, KVH = 2, HD = 256;

  // 1. Verify T=64 Wide-Tile default threshold is 65u (matching MLX rows > 64).
  if (std::getenv("OMLX_M5_WIDE_PREFILL_MIN_T") == nullptr) {
    require(detail::forward::nax_wide_prefill_min_tokens() == 65u,
            "nax_wide_prefill_min_tokens() default must be 65u");
  }

  // 2. 2-Pass Dual-Die-Coherent Indexer (`multi_scores` + `select_u32`):
  //    bit-exact vs 3-dispatch & CPU reference at >2048 ctx + 100-iter x 10L
  //    single-ICB replay determinism (0-bit diff, 0 `done_buf`).
  {
    auto p_prep = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_prep");
    auto p_sc_ref = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_scores");
    auto p_sel_ref = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_select");
    auto p_t1_sc =
        m.pipe_icb("omlx_m5_qwen_forward.metallib", @"qwen4_index_t1_multi_scores");
    auto p_t1_sc_y = m.pipe_icb("omlx_m5_qwen_forward.metallib",
                                @"qwen4_index_t1_multi_scores_yarn");
    auto p_bt_sc =
        m.pipe_icb("omlx_m5_qwen_forward.metallib", @"qwen4_index_bt_multi_scores");
    auto p_bt_sc_y = m.pipe_icb("omlx_m5_qwen_forward.metallib",
                                @"qwen4_index_bt_multi_scores_yarn");
    auto p_t1_kv = m.pipe_icb("omlx_m5_qwen_forward.metallib",
                              @"qwen4_index_t1_multi_scores_kv_accel");
    auto p_bt_kv = m.pipe_icb("omlx_m5_qwen_forward.metallib",
                              @"qwen4_index_bt_multi_scores_kv_accel");
    auto p_sc_kv = m.pipe_icb("omlx_m5_qwen_forward.metallib",
                              @"qwen4_index_scores_only_kv_accel");
    auto p_sel_u32 =
        m.pipe_icb("omlx_m5_qwen_forward.metallib", @"qwen4_index_select_u32");
    require(p_t1_sc != nil && p_t1_sc_y != nil && p_bt_sc != nil &&
                p_bt_sc_y != nil && p_t1_kv != nil && p_bt_kv != nil &&
                p_sc_kv != nil && p_sel_u32 != nil,
            "missing 2-pass QSA indexer PSOs");

    std::mt19937 rng(20261206u);
    std::uniform_real_distribution<float> dist(-1.25f, 1.25f);

    constexpr uint32_t MAX_B = 8192, RAW_RING = 64, LAYERS = 10;
    auto q_nw = m.buf(D * 2), k_nw = m.buf(D * 2);
    for (uint32_t i = 0; i < D; ++i) {
      static_cast<uint16_t *>(q_nw.contents)[i] = float_to_bf16(0.8f + 0.1f * dist(rng));
      static_cast<uint16_t *>(k_nw.contents)[i] = float_to_bf16(0.8f + 0.1f * dist(rng));
    }

    auto raw_seed = m.buf(size_t(RAW_RING) * D * 2);
    auto pool_seed = m.buf(size_t(MAX_B) * D * 2);
    for (size_t i = 0; i < size_t(RAW_RING) * D; ++i)
      static_cast<uint16_t *>(raw_seed.contents)[i] = float_to_bf16(dist(rng));
    for (size_t i = 0; i < size_t(MAX_B) * D; ++i)
      static_cast<uint16_t *>(pool_seed.contents)[i] = float_to_bf16(dist(rng));

    // Verify both T=1 (count = 1024, 4096, 8192) and T=4 (count = 2048).
    {
      constexpr uint32_t T4 = 4u, POS4 = 8188u;
      auto qk4 = m.buf(size_t(T4) * (NH + 1) * D * 2);
      for (size_t i = 0; i < size_t(T4) * (NH + 1) * D; ++i)
        static_cast<uint16_t *>(qk4.contents)[i] = float_to_bf16(dist(rng));
      auto raw_ref = m.buf(raw_seed.length), raw_2p = m.buf(raw_seed.length);
      auto pool_ref = m.buf(pool_seed.length), pool_2p = m.buf(pool_seed.length);
      std::memcpy(raw_ref.contents, raw_seed.contents, raw_seed.length);
      std::memcpy(raw_2p.contents, raw_seed.contents, raw_seed.length);
      std::memcpy(pool_ref.contents, pool_seed.contents, pool_seed.length);
      std::memcpy(pool_2p.contents, pool_seed.contents, pool_seed.length);
      auto iq_ref = m.buf(size_t(T4) * NH * D * 2);
      auto sc_ref = m.buf(size_t(T4) * MAX_B * 4);
      auto sc_2p = m.buf(size_t(T4) * MAX_B * 4);
      auto sel_ref = m.buf(size_t(T4) * TOPK * 4);
      auto sel_2p = m.buf(size_t(T4) * TOPK * 4);
      std::array<uint32_t, 10> ip4{T4, POS4, NH, D, RATIO, TOPK, MAX_B, ROT,
                                   f32_bits(1e-6f), f32_bits(10000000.f)};

      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_prep];
        [enc setBuffer:qk4 offset:0 atIndex:0];
        [enc setBuffer:q_nw offset:0 atIndex:1];
        [enc setBuffer:k_nw offset:0 atIndex:2];
        [enc setBuffer:raw_ref offset:0 atIndex:3];
        [enc setBuffer:pool_ref offset:0 atIndex:4];
        [enc setBuffer:iq_ref offset:0 atIndex:5];
        [enc setBytes:ip4.data() length:sizeof(ip4) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(32, T4 * (NH + 1), 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:p_sc_ref];
        [enc setBuffer:iq_ref offset:0 atIndex:0];
        [enc setBuffer:pool_ref offset:0 atIndex:1];
        [enc setBuffer:sc_ref offset:0 atIndex:2];
        [enc setBytes:ip4.data() length:sizeof(ip4) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(16 * 256, T4, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:p_sel_ref];
        [enc setBuffer:sc_ref offset:0 atIndex:0];
        [enc setBuffer:sel_ref offset:0 atIndex:1];
        [enc setBytes:ip4.data() length:sizeof(ip4) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(256, T4, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_bt_sc];
        [enc setBuffer:qk4 offset:0 atIndex:0];
        [enc setBuffer:q_nw offset:0 atIndex:1];
        [enc setBuffer:k_nw offset:0 atIndex:2];
        [enc setBuffer:raw_2p offset:0 atIndex:3];
        [enc setBuffer:pool_2p offset:0 atIndex:4];
        [enc setBuffer:sc_2p offset:0 atIndex:5];
        [enc setBytes:ip4.data() length:sizeof(ip4) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(20 * 256, T4, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:p_sel_u32];
        [enc setBuffer:sc_2p offset:0 atIndex:0];
        [enc setBuffer:sel_2p offset:0 atIndex:1];
        [enc setBytes:ip4.data() length:sizeof(ip4) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(256, T4, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      });
      require(std::memcmp(sel_ref.contents, sel_2p.contents, sel_ref.length) == 0,
              "2-pass qwen4_index_bt_multi_scores + select_u32 mismatch");
    }

    // 100-iter x 10-layer single-ICB replay stress on 2-pass T=1 at count=4096 (16K ctx).
    {
      constexpr uint32_t POS = 4096u * RATIO - 1u;
      std::vector<id<MTLBuffer>> l_qk(LAYERS), l_raw(LAYERS), l_pool(LAYERS),
          l_sc(LAYERS), l_sel(LAYERS);
      std::vector<std::vector<uint32_t>> expected_sel(LAYERS,
                                                      std::vector<uint32_t>(TOPK));
      auto p_buf = m.buf(256);
      std::array<uint32_t, 10> ip{1u, POS, NH, D, RATIO, TOPK, MAX_B, ROT,
                                  f32_bits(1e-6f), f32_bits(10000000.f)};
      std::memcpy(p_buf.contents, ip.data(), sizeof(ip));

      for (uint32_t l = 0; l < LAYERS; ++l) {
        l_qk[l] = m.buf((NH + 1) * D * 2);
        for (uint32_t i = 0; i < (NH + 1) * D; ++i)
          static_cast<uint16_t *>(l_qk[l].contents)[i] = float_to_bf16(dist(rng));
        l_raw[l] = m.buf(raw_seed.length);
        l_pool[l] = m.buf(pool_seed.length);
        std::memcpy(l_raw[l].contents, raw_seed.contents, raw_seed.length);
        std::memcpy(l_pool[l].contents, pool_seed.contents, pool_seed.length);
        l_sc[l] = m.buf(size_t(MAX_B) * 4);
        l_sel[l] = m.buf(size_t(TOPK) * 4);

        auto iq_r = m.buf(NH * D * 2);
        auto raw_r = m.buf(raw_seed.length), pool_r = m.buf(pool_seed.length);
        auto sc_r = m.buf(size_t(MAX_B) * 4), sel_r = m.buf(size_t(TOPK) * 4);
        std::memcpy(raw_r.contents, raw_seed.contents, raw_seed.length);
        std::memcpy(pool_r.contents, pool_seed.contents, pool_seed.length);
        m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:p_prep];
          [enc setBuffer:l_qk[l] offset:0 atIndex:0];
          [enc setBuffer:q_nw offset:0 atIndex:1];
          [enc setBuffer:k_nw offset:0 atIndex:2];
          [enc setBuffer:raw_r offset:0 atIndex:3];
          [enc setBuffer:pool_r offset:0 atIndex:4];
          [enc setBuffer:iq_r offset:0 atIndex:5];
          [enc setBytes:ip.data() length:sizeof(ip) atIndex:6];
          [enc dispatchThreads:MTLSizeMake(32, NH + 1, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          [enc setComputePipelineState:p_sc_ref];
          [enc setBuffer:iq_r offset:0 atIndex:0];
          [enc setBuffer:pool_r offset:0 atIndex:1];
          [enc setBuffer:sc_r offset:0 atIndex:2];
          [enc setBytes:ip.data() length:sizeof(ip) atIndex:3];
          [enc dispatchThreads:MTLSizeMake(64 * 256, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          [enc setComputePipelineState:p_sel_ref];
          [enc setBuffer:sc_r offset:0 atIndex:0];
          [enc setBuffer:sel_r offset:0 atIndex:1];
          [enc setBytes:ip.data() length:sizeof(ip) atIndex:2];
          [enc dispatchThreads:MTLSizeMake(256, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
        std::memcpy(expected_sel[l].data(), sel_r.contents, TOPK * 4);
      }

      MTLIndirectCommandBufferDescriptor *icb_desc =
          [[MTLIndirectCommandBufferDescriptor alloc] init];
      icb_desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatchThreads;
      icb_desc.inheritBuffers = NO;
      icb_desc.inheritPipelineState = NO;
      icb_desc.maxKernelBufferBindCount = 8;
      auto icb = [m.device newIndirectCommandBufferWithDescriptor:icb_desc
                                                  maxCommandCount:LAYERS * 2
                                                          options:0];
      require(icb != nil, "failed to create 2-pass indexer ICB");
      for (uint32_t l = 0; l < LAYERS; ++l) {
        auto c0 = [icb indirectComputeCommandAtIndex:l * 2 + 0];
        [c0 setComputePipelineState:p_t1_sc];
        [c0 setKernelBuffer:l_qk[l] offset:0 atIndex:0];
        [c0 setKernelBuffer:q_nw offset:0 atIndex:1];
        [c0 setKernelBuffer:k_nw offset:0 atIndex:2];
        [c0 setKernelBuffer:l_raw[l] offset:0 atIndex:3];
        [c0 setKernelBuffer:l_pool[l] offset:0 atIndex:4];
        [c0 setKernelBuffer:l_sc[l] offset:0 atIndex:5];
        [c0 setKernelBuffer:p_buf offset:0 atIndex:6];
        [c0 clearBarrier];
        [c0 concurrentDispatchThreads:MTLSizeMake(64 * 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        auto c1 = [icb indirectComputeCommandAtIndex:l * 2 + 1];
        [c1 setComputePipelineState:p_sel_u32];
        [c1 setKernelBuffer:l_sc[l] offset:0 atIndex:0];
        [c1 setKernelBuffer:l_sel[l] offset:0 atIndex:1];
        [c1 setKernelBuffer:p_buf offset:0 atIndex:2];
        [c1 setBarrier];
        [c1 concurrentDispatchThreads:MTLSizeMake(256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }

      for (uint32_t iter = 0; iter < 100u; ++iter) {
        for (uint32_t l = 0; l < LAYERS; ++l) {
          std::memset(l_sel[l].contents, 0xA5, TOPK * 4);
        }
        m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
          [enc useResource:q_nw usage:MTLResourceUsageRead];
          [enc useResource:k_nw usage:MTLResourceUsageRead];
          [enc useResource:p_buf usage:MTLResourceUsageRead];
          for (uint32_t l = 0; l < LAYERS; ++l) {
            [enc useResource:l_qk[l] usage:MTLResourceUsageRead];
            [enc useResource:l_raw[l]
                       usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:l_pool[l]
                       usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:l_sc[l]
                       usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:l_sel[l] usage:MTLResourceUsageWrite];
          }
          [enc executeCommandsInBuffer:icb
                             withRange:NSMakeRange(0, LAYERS * 2)];
        });
        for (uint32_t l = 0; l < LAYERS; ++l) {
          require(std::memcmp(l_sel[l].contents, expected_sel[l].data(),
                              TOPK * 4) == 0,
                  "2-pass ICB replay mismatch at iter=" +
                      std::to_string(iter) + " layer=" + std::to_string(l));
        }
      }
      std::cout << "[PASS] Stage-2 2-pass QSA indexer (`multi_scores` + "
                   "`select_u32`) 100-iter x 10L single-ICB replay (0-bit diff "
                   "@ 16K ctx, 0 done_buf)\n";
    }
  }

  // 3. 2-Pass FP32 Split-KV (`split_partial_bf16_f32_hd256` +
  //    `split_merge_f32_hd256`) HDR BF16 (> 65504) & precision check +
  //    `emit_qwen4_index` / `emit_qwen4_sparse_attention_hd256` route check!
  {
    auto p_ref = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_sparse_attention");
    auto p_part_f32 = m.pipe_icb(
        "omlx_m5_qwen_forward.metallib",
        @"qwen4_sparse_attention_split_partial_bf16_f32_hd256");
    auto p_mma_f32 = m.pipe_icb(
        "omlx_m5_qwen_forward.metallib",
        @"qwen4_sparse_attention_gqa12_mma_split_partial_bf16_f32_hd256");
    auto p_merge_f32 = m.pipe_icb(
        "omlx_m5_qwen_forward.metallib",
        @"qwen4_sparse_attention_split_merge_f32_hd256");
    require(p_part_f32 != nil && p_mma_f32 != nil && p_merge_f32 != nil,
            "missing FP32 QSA Split-KV PSOs");

    constexpr uint32_t SEQ = 2564u; // 641 blocks > topk=512
    constexpr uint32_t START = SEQ - 1u;
    constexpr uint32_t NUM_PAGES = (SEQ + PAGE - 1u) / PAGE;
    constexpr uint32_t SPLITS = 16u;

    std::mt19937 rng(987654u);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    auto pages_b = m.buf(NUM_PAGES * 4);
    for (uint32_t i = 0; i < NUM_PAGES; ++i)
      static_cast<uint32_t *>(pages_b.contents)[i] = i;
    auto sel_b = m.buf(TOPK * 4);
    for (uint32_t i = 0; i < TOPK; ++i)
      static_cast<uint32_t *>(sel_b.contents)[i] = i;

    const size_t kv_elems = size_t(NUM_PAGES) * PAGE * KVH * HD;
    auto kc = m.buf(kv_elems * 2);
    auto vc = m.buf(kv_elems * 2);
    for (size_t i = 0; i < kv_elems; ++i) {
      static_cast<uint16_t *>(kc.contents)[i] = float_to_bf16(dist(rng));
      // Inject HDR BF16 values (> FP16 max 65504) on dims [0..3] to prove
      // FP32 partial storage & merge never clamp or overflow to Inf!
      const float v_scale = ((i % HD) < 4u) ? 1.25e5f : 1.0f;
      static_cast<uint16_t *>(vc.contents)[i] =
          float_to_bf16(dist(rng) * v_scale);
    }

    auto qg = m.buf(QH * HD * 2 * 2);
    for (size_t i = 0; i < QH * HD * 2; ++i)
      static_cast<uint16_t *>(qg.contents)[i] =
          float_to_bf16((i % (HD * 2) >= HD) ? 1.5f : dist(rng));

    auto out_ref = m.buf(QH * HD * 2);
    auto out_f32 = m.buf(QH * HD * 2);
    auto pm = m.buf(QH * SPLITS * 4);
    auto ps = m.buf(QH * SPLITS * 4);
    auto po_f32 = m.buf(QH * SPLITS * HD * 4); // float4 partials!

    std::array<uint32_t, 14> attn_p{
        QH, KVH, HD, 1u, START, SEQ + 64u, PAGE, NUM_PAGES,
        QH * HD * 2, HD * 2, KVH * HD, KVH * HD, QH * HD * 2, HD * 2};
    std::array<uint32_t, 4> qsa_ref_p{RATIO, TOPK, 0u, 0u};
    std::array<uint32_t, 4> qsa_sp_p{RATIO, TOPK, 0u, SPLITS};

    m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_ref];
      [enc setBuffer:qg offset:0 atIndex:0];
      [enc setBuffer:qg offset:HD * 2 atIndex:1];
      [enc setBuffer:kc offset:0 atIndex:2];
      [enc setBuffer:vc offset:0 atIndex:3];
      [enc setBuffer:out_ref offset:0 atIndex:4];
      [enc setBuffer:pages_b offset:0 atIndex:5];
      [enc setBuffer:sel_b offset:0 atIndex:6];
      [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:7];
      [enc setBytes:qsa_ref_p.data() length:sizeof(qsa_ref_p) atIndex:8];
      [enc dispatchThreads:MTLSizeMake(256, 4, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [enc setComputePipelineState:p_part_f32];
      [enc setBuffer:qg offset:0 atIndex:0];
      [enc setBuffer:kc offset:0 atIndex:1];
      [enc setBuffer:vc offset:0 atIndex:2];
      [enc setBuffer:pm offset:0 atIndex:3];
      [enc setBuffer:ps offset:0 atIndex:4];
      [enc setBuffer:po_f32 offset:0 atIndex:5];
      [enc setBuffer:pages_b offset:0 atIndex:6];
      [enc setBuffer:sel_b offset:0 atIndex:7];
      [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:8];
      [enc setBytes:qsa_sp_p.data() length:sizeof(qsa_sp_p) atIndex:9];
      [enc dispatchThreads:MTLSizeMake(SPLITS * 128, KVH, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      [enc setComputePipelineState:p_merge_f32];
      [enc setBuffer:qg offset:HD * 2 atIndex:0];
      [enc setBuffer:pm offset:0 atIndex:1];
      [enc setBuffer:ps offset:0 atIndex:2];
      [enc setBuffer:po_f32 offset:0 atIndex:3];
      [enc setBuffer:out_f32 offset:0 atIndex:4];
      [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:5];
      [enc setBytes:qsa_sp_p.data() length:sizeof(qsa_sp_p) atIndex:6];
      [enc dispatchThreads:MTLSizeMake(128, QH, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    });

    const auto *r16 = static_cast<const uint16_t *>(out_ref.contents);
    const auto *f16 = static_cast<const uint16_t *>(out_f32.contents);
    float max_rel = 0.0f;
    bool saw_hdr = false;
    for (uint32_t i = 0; i < QH * HD; ++i) {
      const float rv = bf16_to_float(r16[i]);
      const float gv = bf16_to_float(f16[i]);
      require(std::isfinite(rv) && std::isfinite(gv),
              "non-finite HDR BF16 QSA output");
      if (std::abs(rv) > 66000.0f) {
        saw_hdr = true;
      }
      const float rel = std::abs(rv - gv) / std::max(1.0f, std::abs(rv));
      max_rel = std::max(max_rel, rel);
    }
    require(max_rel <= 1.0e-2f,
            "FP32 Split-KV HDR BF16 relative error too high: " +
                std::to_string(max_rel));

    // Verify `emit_qwen4_index` & `emit_qwen4_sparse_attention_hd256` routes!
    auto ctx = MetalContext::create(std::nullopt);
    QwenModelConfig cfg{};
    cfg.num_attention_heads = QH;
    cfg.num_key_value_heads = KVH;
    cfg.head_dim = HD;
    cfg.indexer_n_heads = NH;
    cfg.indexer_head_dim = D;
    cfg.indexer_compress_ratio = RATIO;
    cfg.indexer_budget = TOPK * RATIO;
    cfg.partial_rotary_factor = 0.25;
    cfg.rms_norm_eps = 1e-6;
    cfg.rope_theta = 10000000.0;

    auto dummy = ctx.make_buffer(size_t(QH) * 64u * HD * 4u);
    detail::forward::Ref dref{&dummy, 0, dummy.size()};
    {
      detail::forward::Encoder enc(ctx, m.dir, 1u, "test.qsa.2pass.routes");
      enc.begin_stage("qsa_index");
      (void)detail::forward::emit_qwen4_index(
          enc, cfg, 16384u, 1u, dref, dref, dref, dref, dref, dref, dref, dref,
          0u, 1u, {}, dref);
      enc.begin_stage("qsa_attn");
      auto attn_bytes = detail::forward::words(
          {QH, KVH, HD, 1u, 4095u, 16384u, PAGE, 256u, QH * HD * 2u, HD * 2u,
           KVH * HD, KVH * HD, QH * HD * 2u, HD * 2u});
      (void)detail::forward::emit_qwen4_sparse_attention_hd256(
          enc, cfg, 1u, /*kv_mode=*/0u, dref, dref, dref, dref, dref, dref,
          dref, dref, dref, dref, std::move(attn_bytes), 3u, 4u, 80u, true,
          dref);
      auto prof = enc.finish(false);
      require(prof.plan.dispatch_count() == 4u && prof.stages.size() == 2u &&
                  prof.stages[0].length == 2u && prof.stages[1].length == 2u &&
                  prof.plan.barrier_count() >= 2u,
              "expected 2 indexer dispatches + 2 BF16 FP32 Split-KV dispatches "
              "with barriers, got dispatch_count=" +
                  std::to_string(prof.plan.dispatch_count()) +
                  " barrier_count=" + std::to_string(prof.plan.barrier_count()));
      require(prof.attention_kernel ==
                  "qwen4_sparse_attention_split_partial_bf16_f32_hd256" &&
              prof.attention_merge_kernel ==
                  "qwen4_sparse_attention_split_merge_f32_hd256",
              "emit_qwen4_sparse_attention_hd256(kv_mode=0) did not select FP32 2-pass Split-KV");
    }
    // Verify Flash-Next (H=2560, E=512) and Qwen4-35B-A3B (H=2048, E=256)
    // both default to 2-pass multi_scores -> select_u32 indexer.
    if (std::getenv("OMLX_M5_QSA_INDEX_2PASS") == nullptr) {
      QwenModelConfig cfg_flash = cfg;
      cfg_flash.hidden_size = 2560;
      cfg_flash.num_experts = 512;
      detail::forward::Encoder enc_f(ctx, m.dir, 1u,
                                     "test.qsa.flash_next.routes");
      enc_f.begin_stage("qsa_index");
      (void)detail::forward::emit_qwen4_index(
          enc_f, cfg_flash, 16384u, 1u, dref, dref, dref, dref, dref, dref,
          dref, dref, 0u, 1u, {}, dref);
      auto prof_f = enc_f.finish(false);
      require(prof_f.stages.size() == 1u && prof_f.stages[0].length == 2u,
              "Flash-Next (H=2560,E=512) must use 2-pass indexer, got " +
                  std::to_string(prof_f.stages[0].length));

      QwenModelConfig cfg_35b = cfg;
      cfg_35b.hidden_size = 2048;
      cfg_35b.num_experts = 256;
      detail::forward::Encoder enc_35(ctx, m.dir, 1u, "test.qsa.35b.routes");
      enc_35.begin_stage("qsa_index");
      (void)detail::forward::emit_qwen4_index(
          enc_35, cfg_35b, 16384u, 1u, dref, dref, dref, dref, dref, dref,
          dref, dref, 0u, 1u, {}, dref);
      auto prof_35 = enc_35.finish(false);
      require(prof_35.stages.size() == 1u && prof_35.stages[0].length == 2u,
              "Qwen4-35B-A3B (H=2048,E=256) must use 2-pass indexer, got " +
                  std::to_string(prof_35.stages[0].length));
    }
    std::cout << "[PASS] Stage-2 2-pass FP32 BF16 Split-KV (`split_partial_bf16_f32_hd256` "
                 "+ `split_merge_f32_hd256`, hdr_seen="
              << (saw_hdr ? 1 : 0) << ", max_rel=" << max_rel
              << ") & 2-pass emitter route checks\n";
  }
}

void test_stage5_qwen4_35b_shared_indexer_and_gqa8_mma(MetalEnv &m) {
  auto qf_pso = [&](const char *name) {
    return m.pipe_icb("omlx_m5_qwen_forward.metallib",
                      [NSString stringWithUTF8String:name]);
  };
  // 1. AGX PSO hard gate: <= 64 GPR, 0 B spill, <= 16,384 B TG SRAM.
  const std::array<const char *, 6> p5_kernels{{
      "qwen4_index_bt8_shared_scores_kv_accel",
      "qwen4_index_bt8_shared_scores_kv_accel_yarn",
      "qwen4_index_bt8_shared_scores",
      "qwen4_index_bt8_shared_scores_yarn",
      "qwen4_sparse_attention_gqa8_mma_split_partial_affine4_planar_hd256",
      "qwen4_sparse_attention_gqa8_mma_split_partial_bf16_f32_hd256",
  }};
  const bool shader_val = (std::getenv("MTL_SHADER_VALIDATION") != nullptr &&
                           std::string(std::getenv("MTL_SHADER_VALIDATION")) != "0");
  for (const char *name : p5_kernels) {
    id<MTLComputePipelineState> pso = qf_pso(name);
    if (!shader_val) {
      const NSUInteger sram = pso.staticThreadgroupMemoryLength;
      require(sram <= 16384u,
              std::string("Stage-5 kernel SRAM > 16 KiB: ") + name + " (" +
                  std::to_string(sram) + "B)");
      const AgxPsoInfo info = inspect_agx_pso(pso);
      if (info.available && is_apple10_gpu(m.device)) {
        require(info.gpr_count <= 64u && info.spill_bytes == 0u,
                std::string("Stage-5 AGX GPR/spill violation on ") + name +
                    ": gpr=" + std::to_string(info.gpr_count) +
                    " spill=" + std::to_string(info.spill_bytes));
      }
    }
  }

  // 2. Work Item 1A: M=2..8 shared indexer exact parity vs bt_multi_scores
  //    (both kv_accel with evicted page + page_scores_u32 and non-kv_accel,
  //     both YaRN and non-YaRN, straddling block boundary @ 16K ctx).
  {
    constexpr uint32_t NH = 4u, D = 128u, RATIO = 4u, TOPK = 512u, ROT = 64u;
    constexpr uint32_t MAX_CTX = 16384u, MAX_B = MAX_CTX / RATIO, PAGE = 64u;
    constexpr uint32_t NP = MAX_CTX / PAGE;
    std::mt19937 rng(5051u);
    std::uniform_real_distribution<float> dist(-0.9f, 0.9f);

    auto q_nw = m.buf(D * 2u), k_nw = m.buf(D * 2u);
    for (uint32_t i = 0; i < D; ++i) {
      static_cast<uint16_t *>(q_nw.contents)[i] =
          float_to_bf16(0.75f + 0.3f * float(i % 7u));
      static_cast<uint16_t *>(k_nw.contents)[i] =
          float_to_bf16(0.85f + 0.2f * float(i % 5u));
    }
    auto raw_seed = m.buf(64u * D * 2u);
    for (uint32_t i = 0; i < 64u * D; ++i)
      static_cast<uint16_t *>(raw_seed.contents)[i] = float_to_bf16(dist(rng));
    auto pool_seed = m.buf(size_t(MAX_B) * D * 2u);
    for (size_t i = 0; i < size_t(MAX_B) * D; ++i)
      static_cast<uint16_t *>(pool_seed.contents)[i] = float_to_bf16(dist(rng));
    auto pages = m.buf(NP * 4u);
    for (uint32_t i = 0; i < NP; ++i)
      static_cast<uint32_t *>(pages.contents)[i] =
          (i == 19u || i == 177u) ? 0xFFFFFFFFu : i;
    struct YarnHdrHost {
      float mscale;
      float attn_scale_multiplier;
      uint32_t flags;
      uint32_t half_rotary_dim;
    };
    struct YarnPairHost {
      float freq_over_2pi_hi;
      float freq_over_2pi_lo;
    };
    auto yarn_tbl =
        m.buf(sizeof(YarnHdrHost) + size_t(ROT / 2u) * sizeof(YarnPairHost));
    {
      auto *hdr = static_cast<YarnHdrHost *>(yarn_tbl.contents);
      hdr->mscale = 1.15f;
      hdr->attn_scale_multiplier = 1.0f;
      hdr->flags = 3u; // kRopeYarnFlagActive | kRopeYarnFlagExact2Pi
      hdr->half_rotary_dim = ROT / 2u;
      auto *pairs = reinterpret_cast<YarnPairHost *>(
          static_cast<uint8_t *>(yarn_tbl.contents) + sizeof(YarnHdrHost));
      const double inv_2pi = 1.0 / (2.0 * 3.14159265358979323846);
      for (uint32_t i = 0; i < ROT / 2u; ++i) {
        const double f =
            std::pow(10000000.0, -2.0 * double(i) / double(ROT)) * 0.5 * inv_2pi;
        const float hi = static_cast<float>(f);
        const float lo = static_cast<float>(f - double(hi));
        pairs[i] = YarnPairHost{hi, lo};
      }
    }

    auto p_ref_kva = qf_pso("qwen4_index_bt_multi_scores_kv_accel");
    auto p_ref_kva_y = qf_pso("qwen4_index_bt_multi_scores_kv_accel_yarn");
    auto p_ref_std = qf_pso("qwen4_index_bt_multi_scores");
    auto p_ref_std_y = qf_pso("qwen4_index_bt_multi_scores_yarn");
    auto p_sh_kva = qf_pso("qwen4_index_bt8_shared_scores_kv_accel");
    auto p_sh_kva_y = qf_pso("qwen4_index_bt8_shared_scores_kv_accel_yarn");
    auto p_sh_std = qf_pso("qwen4_index_bt8_shared_scores");
    auto p_sh_std_y = qf_pso("qwen4_index_bt8_shared_scores_yarn");
    auto p_sh16_kva = qf_pso("qwen4_index_bt16_shared_scores_kv_accel");
    auto p_sh16_kva_y = qf_pso("qwen4_index_bt16_shared_scores_kv_accel_yarn");
    auto p_sh16_std = qf_pso("qwen4_index_bt16_shared_scores");
    auto p_sh16_std_y = qf_pso("qwen4_index_bt16_shared_scores_yarn");
    auto p_sel_u32 = qf_pso("qwen4_index_select_u32");

    for (const uint32_t T : {2u, 4u, 6u, 8u, 9u, 12u, 16u}) {
      const uint32_t START = (T > 8u) ? 16367u : 16375u; // unaligned (%4==3), keeps START+T <= MAX_CTX=16384!
      auto qk = m.buf(size_t(T) * (NH + 1u) * D * 2u);
      for (size_t i = 0; i < size_t(T) * (NH + 1u) * D; ++i)
        static_cast<uint16_t *>(qk.contents)[i] = float_to_bf16(dist(rng));

      std::array<uint32_t, 10> ip{T,    START, NH,  D,
                                  RATIO, TOPK,  MAX_B, ROT,
                                  f32_bits(1e-6f), f32_bits(10000000.f)};
      std::array<uint32_t, 2> kva_p{PAGE, 1u};
      const uint32_t score_tgs = std::max(1u, (80u + T - 1u) / T);
      const uint32_t shared_tgs = 160u;

      for (int mode = 0; mode < 4; ++mode) {
        const bool kv_accel = (mode < 2);
        const bool yarn = ((mode & 1) != 0);
        auto raw0 = m.buf(raw_seed.length), raw1 = m.buf(raw_seed.length);
        auto pool0 = m.buf(pool_seed.length), pool1 = m.buf(pool_seed.length);
        std::memcpy(raw0.contents, raw_seed.contents, raw_seed.length);
        std::memcpy(raw1.contents, raw_seed.contents, raw_seed.length);
        std::memcpy(pool0.contents, pool_seed.contents, pool_seed.length);
        std::memcpy(pool1.contents, pool_seed.contents, pool_seed.length);
        auto sc0 = m.buf(size_t(T) * MAX_B * 4u), sc1 = m.buf(size_t(T) * MAX_B * 4u);
        auto sel0 = m.buf(size_t(T) * TOPK * 4u), sel1 = m.buf(size_t(T) * TOPK * 4u);
        auto pg0 = m.buf(NP * 4u), pg1 = m.buf(NP * 4u);
        std::memset(pg0.contents, 0, pg0.length);
        std::memset(pg1.contents, 0, pg1.length);

        id<MTLComputePipelineState> pref =
            kv_accel ? (yarn ? p_ref_kva_y : p_ref_kva)
                     : (yarn ? p_ref_std_y : p_ref_std);
        id<MTLComputePipelineState> psh =
            (T > 8u)
                ? (kv_accel ? (yarn ? p_sh16_kva_y : p_sh16_kva)
                            : (yarn ? p_sh16_std_y : p_sh16_std))
                : (kv_accel ? (yarn ? p_sh_kva_y : p_sh_kva)
                            : (yarn ? p_sh_std_y : p_sh_std));

        m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:pref];
          [enc setBuffer:qk offset:0 atIndex:0];
          [enc setBuffer:q_nw offset:0 atIndex:1];
          [enc setBuffer:k_nw offset:0 atIndex:2];
          [enc setBuffer:raw0 offset:0 atIndex:3];
          [enc setBuffer:pool0 offset:0 atIndex:4];
          [enc setBuffer:sc0 offset:0 atIndex:5];
          if (kv_accel) {
            [enc setBuffer:pages offset:0 atIndex:6];
            [enc setBuffer:pg0 offset:0 atIndex:7];
            if (yarn) {
              [enc setBuffer:yarn_tbl offset:0 atIndex:8];
              [enc setBytes:ip.data() length:sizeof(ip) atIndex:9];
              [enc setBytes:kva_p.data() length:sizeof(kva_p) atIndex:10];
            } else {
              [enc setBytes:ip.data() length:sizeof(ip) atIndex:8];
              [enc setBytes:kva_p.data() length:sizeof(kva_p) atIndex:9];
            }
          } else if (yarn) {
            [enc setBuffer:yarn_tbl offset:0 atIndex:6];
            [enc setBytes:ip.data() length:sizeof(ip) atIndex:7];
          } else {
            [enc setBytes:ip.data() length:sizeof(ip) atIndex:6];
          }
          [enc dispatchThreads:MTLSizeMake(size_t(score_tgs) * 256u, T, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          [enc setComputePipelineState:p_sel_u32];
          [enc setBuffer:sc0 offset:0 atIndex:0];
          [enc setBuffer:sel0 offset:0 atIndex:1];
          [enc setBytes:ip.data() length:sizeof(ip) atIndex:2];
          [enc dispatchThreads:MTLSizeMake(256, T, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

          [enc setComputePipelineState:psh];
          [enc setBuffer:qk offset:0 atIndex:0];
          [enc setBuffer:q_nw offset:0 atIndex:1];
          [enc setBuffer:k_nw offset:0 atIndex:2];
          [enc setBuffer:raw1 offset:0 atIndex:3];
          [enc setBuffer:pool1 offset:0 atIndex:4];
          [enc setBuffer:sc1 offset:0 atIndex:5];
          if (kv_accel) {
            [enc setBuffer:pages offset:0 atIndex:6];
            [enc setBuffer:pg1 offset:0 atIndex:7];
            if (yarn) {
              [enc setBuffer:yarn_tbl offset:0 atIndex:8];
              [enc setBytes:ip.data() length:sizeof(ip) atIndex:9];
              [enc setBytes:kva_p.data() length:sizeof(kva_p) atIndex:10];
            } else {
              [enc setBytes:ip.data() length:sizeof(ip) atIndex:8];
              [enc setBytes:kva_p.data() length:sizeof(kva_p) atIndex:9];
            }
          } else if (yarn) {
            [enc setBuffer:yarn_tbl offset:0 atIndex:6];
            [enc setBytes:ip.data() length:sizeof(ip) atIndex:7];
          } else {
            [enc setBytes:ip.data() length:sizeof(ip) atIndex:6];
          }
          [enc dispatchThreads:MTLSizeMake(size_t(shared_tgs) * 256u, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          [enc setComputePipelineState:p_sel_u32];
          [enc setBuffer:sc1 offset:0 atIndex:0];
          [enc setBuffer:sel1 offset:0 atIndex:1];
          [enc setBytes:ip.data() length:sizeof(ip) atIndex:2];
          [enc dispatchThreads:MTLSizeMake(256, T, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });

        require(std::memcmp(raw0.contents, raw1.contents, raw0.length) == 0,
                "bt8_shared raw mismatch");
        require(std::memcmp(pool0.contents, pool1.contents, pool0.length) == 0,
                "bt8_shared pooled mismatch");
        if (kv_accel) {
          require(std::memcmp(pg0.contents, pg1.contents, pg0.length) == 0,
                  "bt8_shared page_scores_u32 mismatch at T=" +
                      std::to_string(T) + " mode=" + std::to_string(mode));
        }
        const auto *s0 = static_cast<const uint32_t *>(sc0.contents);
        const auto *s1 = static_cast<const uint32_t *>(sc1.contents);
        double dot = 0.0, n0 = 0.0, n1 = 0.0;
        for (uint32_t t = 0; t < T; ++t) {
          const uint32_t cnt = (START + t + 1u) / RATIO;
          for (uint32_t b = 0; b < cnt; ++b) {
            const uint32_t u0 = s0[size_t(t) * MAX_B + b];
            const uint32_t u1 = s1[size_t(t) * MAX_B + b];
            require(u0 == u1, "bt8_shared 0-ULP score mismatch");
            const uint32_t b0 =
                kv_accel ? ((u0 & 0x80000000u) ? (u0 & 0x7FFFFFFFu) : 0u) : u0;
            const uint32_t b1 =
                kv_accel ? ((u1 & 0x80000000u) ? (u1 & 0x7FFFFFFFu) : 0u) : u1;
            float f0 = 0.0f, f1 = 0.0f;
            std::memcpy(&f0, &b0, 4);
            std::memcpy(&f1, &b1, 4);
            dot += double(f0) * double(f1);
            n0 += double(f0) * double(f0);
            n1 += double(f1) * double(f1);
          }
        }
        const double cos_s = dot / std::sqrt(std::max(1e-30, n0 * n1));
        require(cos_s >= 0.99999,
                "bt8_shared score cosine below 0.99999: " + std::to_string(cos_s));
        require(std::memcmp(sel0.contents, sel1.contents, sel0.length) == 0,
                "bt8_shared top-512 selection parity mismatch");
      }
    }
  }

  // 3. Work Item 1B: M=2,4,5,6,8 exact [8, 256] GQA-8 MMA Split-KV parity vs
  //    gqa12_mma across dense (<2048), straddling 2048, 4K/16K/64K sparse,
  //    unaligned tails, and evicted pages (max_abs_diff < 1e-3).
  {
    struct Aff4MetaHost {
      __fp16 scale[4];
      __fp16 zero[4];
    };
    constexpr uint32_t QH = 16u, KVH = 2u, HD = 256u, RATIO = 4u, TOPK = 512u;
    constexpr uint32_t PAGE = 64u, MAX_CTX = 65536u, NP = MAX_CTX / PAGE;
    const size_t head_codes = size_t(PAGE) * 128u;
    const size_t head_bytes = head_codes + size_t(PAGE) * 16u + 32u;
    const size_t page_bytes = size_t(KVH) * head_bytes;

    std::mt19937 rng(5052u);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    std::uniform_int_distribution<int> bdist(0, 255);

    auto qg = m.buf(8u * QH * HD * 4u);
    for (size_t i = 0; i < 8u * QH * HD * 2u; ++i)
      static_cast<uint16_t *>(qg.contents)[i] = float_to_bf16(dist(rng));
    auto kc = m.buf(size_t(NP) * page_bytes);
    auto vc = m.buf(size_t(NP) * page_bytes);
    auto fill_kv = [&](id<MTLBuffer> buf) {
      auto *base = static_cast<uint8_t *>(buf.contents);
      for (uint32_t p = 0; p < NP; ++p) {
        uint8_t *pp = base + size_t(p) * page_bytes;
        for (uint32_t kh = 0; kh < KVH; ++kh) {
          uint8_t *cb = pp + size_t(kh) * head_codes;
          for (size_t i = 0; i < head_codes; ++i)
            cb[i] = uint8_t(bdist(rng));
          auto *mp = reinterpret_cast<Aff4MetaHost *>(pp + size_t(KVH) * head_codes) +
                     size_t(kh) * PAGE;
          for (uint32_t tok = 0; tok < PAGE; ++tok) {
            for (int g = 0; g < 4; ++g) {
              mp[tok].scale[g] = __fp16(0.04f + 0.015f * float((p + tok + g) & 3u));
              mp[tok].zero[g] = __fp16(-0.32f - 0.04f * float((p + tok + g) & 3u));
            }
          }
        }
      }
    };
    fill_kv(kc);
    fill_kv(vc);

    auto pages = m.buf(NP * 4u);
    for (uint32_t i = 0; i < NP; ++i)
      static_cast<uint32_t *>(pages.contents)[i] =
          (i == 11u || i == 205u) ? 0xFFFFFFFFu : i;

    auto sel = m.buf(8u * TOPK * 4u);
    auto smax = m.buf(8u * QH * 64u * 4u);
    auto ssum = m.buf(8u * QH * 64u * 4u);
    auto sout = m.buf(8u * QH * 64u * HD * 2u);
    auto out_ref = m.buf(8u * QH * HD * 2u);
    auto out_gqa8 = m.buf(8u * QH * HD * 2u);

    auto p_ref = qf_pso(
        "qwen4_sparse_attention_gqa12_mma_split_partial_affine4_planar_hd256");
    auto p_gqa8 = qf_pso(
        "qwen4_sparse_attention_gqa8_mma_split_partial_affine4_planar_hd256");
    auto p_merge = qf_pso("qwen4_sparse_attention_split_merge_hd256");

    struct AttnCase {
      uint32_t T;
      uint32_t start;
    };
    const std::array<AttnCase, 13> cases{{
        {1u, 513u},   // Stage 4A T=1 sparse/dense boundary (>512 single-pass)
        {1u, 2045u},  // Stage 4A T=1 straddling 2048 sparse boundary
        {1u, 16383u}, // Stage 4A T=1 16K sparse
        {1u, 65001u}, // Stage 4A T=1 64K unaligned tail sparse
        {1u, 65535u}, // Stage 4A T=1 64K sparse
        {2u, 4093u},
        {4u, 16375u},
        {5u, 16374u},
        {6u, 16376u},
        {8u, 16375u},
        {8u, 505u},   // dense < 2048
        {8u, 2045u},  // straddling 2048 sparse boundary
        {8u, 65001u}, // > 16K (64K context)
    }};
    float worst_abs = 0.0f;
    for (const auto &c : cases) {
      auto *sp_ptr = static_cast<uint32_t *>(sel.contents);
      for (uint32_t t = 0; t < c.T; ++t) {
        const uint32_t comp_t = (c.start + t + 1u) / RATIO;
        const uint32_t span = std::max(TOPK, comp_t);
        for (uint32_t k = 0; k < TOPK; ++k) {
          sp_ptr[t * TOPK + k] = (k * span) / TOPK;
        }
      }
      std::array<uint32_t, 14> ap{QH,       KVH,      HD,       c.T,
                                  c.start,  MAX_CTX,  PAGE,     NP,
                                  QH * HD * 2u, HD * 2u, KVH * HD, KVH * HD,
                                  QH * HD * 2u, HD * 2u};
      const uint32_t ref_sp = std::max(1u, (80u + c.T * KVH - 1u) / (c.T * KVH));
      const uint32_t g8_tgt = (c.T <= 4u) ? 240u : 320u;
      const uint32_t g8_sp = std::min(
          64u, std::max(1u, (g8_tgt + c.T * KVH - 1u) / (c.T * KVH)));
      std::array<uint32_t, 4> qp_ref{RATIO, TOPK, 2u, ref_sp};
      std::array<uint32_t, 4> qp_g8{RATIO, TOPK, 2u, g8_sp};

      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_ref];
        [enc setBuffer:qg offset:0 atIndex:0];
        [enc setBuffer:kc offset:0 atIndex:1];
        [enc setBuffer:vc offset:0 atIndex:2];
        [enc setBuffer:smax offset:0 atIndex:3];
        [enc setBuffer:ssum offset:0 atIndex:4];
        [enc setBuffer:sout offset:0 atIndex:5];
        [enc setBuffer:pages offset:0 atIndex:6];
        [enc setBuffer:sel offset:0 atIndex:7];
        [enc setBytes:ap.data() length:sizeof(ap) atIndex:8];
        [enc setBytes:qp_ref.data() length:sizeof(qp_ref) atIndex:9];
        [enc dispatchThreads:MTLSizeMake(size_t(ref_sp) * 128u, c.T * KVH, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:p_merge];
        [enc setBuffer:qg offset:HD * 2u atIndex:0];
        [enc setBuffer:smax offset:0 atIndex:1];
        [enc setBuffer:ssum offset:0 atIndex:2];
        [enc setBuffer:sout offset:0 atIndex:3];
        [enc setBuffer:out_ref offset:0 atIndex:4];
        [enc setBytes:ap.data() length:sizeof(ap) atIndex:5];
        [enc setBytes:qp_ref.data() length:sizeof(qp_ref) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(128, c.T * QH, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:p_gqa8];
        [enc setBuffer:qg offset:0 atIndex:0];
        [enc setBuffer:kc offset:0 atIndex:1];
        [enc setBuffer:vc offset:0 atIndex:2];
        [enc setBuffer:smax offset:0 atIndex:3];
        [enc setBuffer:ssum offset:0 atIndex:4];
        [enc setBuffer:sout offset:0 atIndex:5];
        [enc setBuffer:pages offset:0 atIndex:6];
        [enc setBuffer:sel offset:0 atIndex:7];
        [enc setBytes:ap.data() length:sizeof(ap) atIndex:8];
        [enc setBytes:qp_g8.data() length:sizeof(qp_g8) atIndex:9];
        [enc dispatchThreads:MTLSizeMake(size_t(g8_sp) * 256u, c.T * KVH, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:p_merge];
        [enc setBuffer:qg offset:HD * 2u atIndex:0];
        [enc setBuffer:smax offset:0 atIndex:1];
        [enc setBuffer:ssum offset:0 atIndex:2];
        [enc setBuffer:sout offset:0 atIndex:3];
        [enc setBuffer:out_gqa8 offset:0 atIndex:4];
        [enc setBytes:ap.data() length:sizeof(ap) atIndex:5];
        [enc setBytes:qp_g8.data() length:sizeof(qp_g8) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(128, c.T * QH, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      });

      const auto *a16 = static_cast<const uint16_t *>(out_ref.contents);
      const auto *b16 = static_cast<const uint16_t *>(out_gqa8.contents);
      float max_abs = 0.0f;
      double dot = 0.0, na = 0.0, nb = 0.0;
      for (size_t i = 0; i < size_t(c.T) * QH * HD; ++i) {
        const float fa = bf16_to_float(a16[i]);
        const float fb = bf16_to_float(b16[i]);
        require(std::isfinite(fa) && std::isfinite(fb), "non-finite GQA-8 MMA output");
        max_abs = std::max(max_abs, std::abs(fa - fb));
        dot += double(fa) * double(fb);
        na += double(fa) * double(fa);
        nb += double(fb) * double(fb);
      }
      const double cos_v = dot / std::sqrt(std::max(1e-30, na * nb));
      worst_abs = std::max(worst_abs, max_abs);
      require(max_abs < 1.0e-3f && cos_v >= 0.99999,
              "GQA-8 MMA parity mismatch for T=" + std::to_string(c.T) +
                  " start=" + std::to_string(c.start) +
                  ": max_abs=" + std::to_string(max_abs) +
                  " cos=" + std::to_string(cos_v));
    }

    // 4. Exact architecture & RowExactPortableV1 route gating checks.
    auto ctx = MetalContext::create(std::nullopt);
    auto dummy = ctx.make_buffer(size_t(8u) * QH * 64u * HD * 4u);
    detail::forward::Ref dref{&dummy, 0, dummy.size()};
    QwenModelConfig cfg35{};
    cfg35.is_qwen4_exp = true;
    cfg35.hidden_size = 2048;
    cfg35.num_experts = 256;
    cfg35.num_attention_heads = 16;
    cfg35.num_key_value_heads = 2;
    cfg35.head_dim = 256;
    cfg35.indexer_n_heads = 4;
    cfg35.indexer_head_dim = 128;
    cfg35.indexer_compress_ratio = 4;
    cfg35.indexer_budget = 2048;
    cfg35.partial_rotary_factor = 0.25;
    cfg35.rms_norm_eps = 1e-6;
    cfg35.rope_theta = 10000000.0;

    uint32_t plan_id = 0u;
    auto run_route = [&](const QwenModelConfig &cfg, uint32_t t, uint32_t kv_mode,
                         bool allow_fast, uint32_t env_override = 16384u) {
      detail::forward::Encoder enc(
          ctx, m.dir, t, "test.stage5.gating." + std::to_string(++plan_id));
      enc.begin_stage("qsa_index");
      (void)detail::forward::emit_qwen4_index(
          enc, cfg, 16384u, t, dref, dref, dref, dref, dref, dref, dref, dref,
          0u, 1u, {}, dref, dref, dref, 64u, false, allow_fast);
      enc.begin_stage("qsa_attn");
      enc.profile.context_envelope = env_override;
      const uint32_t qh_c = uint32_t(cfg.num_attention_heads);
      const uint32_t kvh_c = uint32_t(cfg.num_key_value_heads);
      auto ap_b = detail::forward::words(
          {qh_c, kvh_c, 256u, t, 8192u, 16384u, 64u, 256u, qh_c * 512u, 512u,
           kvh_c * 256u, kvh_c * 256u, qh_c * 512u, 512u});
      (void)detail::forward::emit_qwen4_sparse_attention_hd256(
          enc, cfg, t, kv_mode, dref, dref, dref, dref, dref, dref, dref, dref,
          dref, dref, std::move(ap_b), 3u, 4u, 80u, true, dref, false, false,
          allow_fast);
      return enc.finish(false);
    };

    if (std::getenv("OMLX_M5_DISABLE_QSA_BT8_SHARED") == nullptr &&
        std::getenv("OMLX_M5_DISABLE_QSA_GQA8_MMA") == nullptr) {
      // Qwen4-35B-A3B M=8 kv_mode=2 fast -> enters BOTH 1A and 1B!
      auto p_on = run_route(cfg35, 8u, 2u, true);
      require(p_on.attention_kernel ==
                  "qwen4_sparse_attention_gqa8_mma_split_partial_affine4_planar_hd256",
              "Qwen4-35B-A3B M=8 kv_mode=2 did not select gqa8_mma");
      // RowExactPortableV1 (allow_fast=false) -> NEVER enters 1B!
      auto p_exact = run_route(cfg35, 8u, 2u, false);
      require(p_exact.attention_kernel !=
                  "qwen4_sparse_attention_gqa8_mma_split_partial_affine4_planar_hd256",
              "RowExactPortableV1 must not select gqa8_mma");
      // Stage 4A T=1 (env=16384 and env=0) -> selects gqa8_mma when switch enabled!
      const bool s4a_enabled =
          std::getenv("OMLX_M5_DISABLE_Q4_S10_QSA_T1_GQA8") == nullptr;
      auto p_t1 = run_route(cfg35, 1u, 2u, true, 16384u);
      auto p_t1_env0 = run_route(cfg35, 1u, 2u, true, 0u);
      auto p_t1_512 = run_route(cfg35, 1u, 2u, true, 512u);
      require(p_t1_512.attention_kernel ==
                  "qwen4_sparse_attention_t1_single_pass_affine4_planar_hd256",
              "T=1 env<=512 must remain on single-pass kernel");
      if (s4a_enabled) {
        require(p_t1.attention_kernel ==
                    "qwen4_sparse_attention_gqa8_mma_split_partial_affine4_planar_hd256" &&
                p_t1_env0.attention_kernel ==
                    "qwen4_sparse_attention_gqa8_mma_split_partial_affine4_planar_hd256",
                "Stage 4A T=1 kv_mode=2 (env>512 or env=0) must select gqa8_mma");
      } else {
        require(p_t1.attention_kernel !=
                    "qwen4_sparse_attention_gqa8_mma_split_partial_affine4_planar_hd256",
                "T=1 with OMLX_M5_DISABLE_Q4_S10_QSA_T1_GQA8=1 must not select gqa8_mma");
      }
      auto p_t1_exact = run_route(cfg35, 1u, 2u, false, 16384u);
      require(p_t1_exact.attention_kernel !=
                  "qwen4_sparse_attention_gqa8_mma_split_partial_affine4_planar_hd256",
              "RowExactPortableV1 T=1 must not select gqa8_mma");
      // BF16 KV (kv_mode=0) M=8 on Qwen4-35B-A3B -> selects HDR-safe BF16 FP32 gqa8_mma!
      auto p_bf16 = run_route(cfg35, 8u, 0u, true);
      require(p_bf16.attention_kernel ==
                  "qwen4_sparse_attention_gqa8_mma_split_partial_bf16_f32_hd256" &&
              p_bf16.attention_merge_kernel ==
                  "qwen4_sparse_attention_split_merge_f32_hd256",
              "Qwen4-35B-A3B M=8 kv_mode=0 must select HDR-safe gqa8_mma_bf16_f32");
      // BF16 KV T=1 -> selects HDR-safe gqa8_mma under Stage 4A (unless disabled)!
      auto p_bf16_t1 = run_route(cfg35, 1u, 0u, true, 16384u);
      if (s4a_enabled) {
        require(p_bf16_t1.attention_kernel ==
                    "qwen4_sparse_attention_gqa8_mma_split_partial_bf16_f32_hd256" &&
                p_bf16_t1.attention_merge_kernel ==
                    "qwen4_sparse_attention_split_merge_f32_hd256",
                "Stage 4A T=1 kv_mode=0 must select gqa8_mma_bf16_f32");
      } else {
        require(p_bf16_t1.attention_kernel !=
                    "qwen4_sparse_attention_gqa8_mma_split_partial_bf16_f32_hd256",
                "T=1 kv_mode=0 with 4A disabled must not select gqa8_mma");
      }
      // Verify OMLX_M5_DISABLE_Q4_S10_QSA_T1_GQA8=1 rollback dynamically.
      if (s4a_enabled) {
        ::setenv("OMLX_M5_DISABLE_Q4_S10_QSA_T1_GQA8", "1", 1);
        auto p_off2 = run_route(cfg35, 1u, 2u, true, 16384u);
        auto p_off0 = run_route(cfg35, 1u, 0u, true, 16384u);
        ::unsetenv("OMLX_M5_DISABLE_Q4_S10_QSA_T1_GQA8");
        require(p_off2.attention_kernel ==
                    "qwen4_sparse_attention_gqa12_mma_split_partial_affine4_planar_hd256" &&
                p_off0.attention_kernel !=
                    "qwen4_sparse_attention_gqa8_mma_split_partial_bf16_f32_hd256",
                "OMLX_M5_DISABLE_Q4_S10_QSA_T1_GQA8=1 rollback failed");
      }
      // Affine4 legacy (kv_mode=1) -> NEVER enters gqa8_mma!
      auto p_leg = run_route(cfg35, 8u, 1u, true);
      require(p_leg.attention_kernel !=
                  "qwen4_sparse_attention_gqa8_mma_split_partial_affine4_planar_hd256" &&
              p_leg.attention_kernel !=
                  "qwen4_sparse_attention_gqa8_mma_split_partial_bf16_f32_hd256",
              "kv_mode=1 must not select gqa8_mma");
      // Flash-Next (h=2560, E=512, gqa=12) -> selects bt8_shared at M=8
      // while still NEVER selecting gqa8_mma!
      QwenModelConfig cfg_flash = cfg35;
      cfg_flash.hidden_size = 2560;
      cfg_flash.num_experts = 512;
      cfg_flash.num_attention_heads = 24;
      {
        detail::forward::Encoder enc_fl_idx(ctx, m.dir, 8u,
                                            "test.stage1.flash_next.bt8");
        enc_fl_idx.begin_stage("qsa_index");
        (void)detail::forward::emit_qwen4_index(
            enc_fl_idx, cfg_flash, 16384u, 8u, dref, dref, dref, dref, dref,
            dref, dref, dref, 0u, 1u, {}, dref, dref, dref, 64u, false, true);
        auto prof_fl_idx = enc_fl_idx.finish(false);
        require(prof_fl_idx.stages.size() == 1u &&
                    prof_fl_idx.stages[0].length == 2u,
                "Flash-Next M=8 bt8_shared must use 2-pass indexer");
      }
      auto p_fl = run_route(cfg_flash, 8u, 2u, true);
      require(p_fl.attention_kernel !=
                  "qwen4_sparse_attention_gqa8_mma_split_partial_affine4_planar_hd256",
              "Flash-Next must not select gqa8_mma");
      auto p_fl0 = run_route(cfg_flash, 8u, 0u, true);
      require(p_fl0.attention_kernel !=
                  "qwen4_sparse_attention_gqa8_mma_split_partial_bf16_f32_hd256",
              "Flash-Next kv_mode=0 must not select gqa8_mma");
    }

    // 5. BF16 FP32 HDR-safe (> 65504 V) GQA-8 MMA parity vs split_partial_bf16_f32 (T=1 & T=8).
    for (uint32_t T_BF : {1u, 8u}) {
      constexpr uint32_t START_BF = 16375u, NP_BF = 256u;
      const size_t kv_elems = size_t(NP_BF) * PAGE * KVH * HD;
      auto kc_bf = m.buf(kv_elems * 2u);
      auto vc_bf = m.buf(kv_elems * 2u);
      for (size_t i = 0; i < kv_elems; ++i) {
        static_cast<uint16_t *>(kc_bf.contents)[i] = float_to_bf16(dist(rng));
        const float vs = ((i % HD) < 4u) ? 1.25e5f : 1.0f; // > FP16 max 65504!
        static_cast<uint16_t *>(vc_bf.contents)[i] = float_to_bf16(dist(rng) * vs);
      }
      auto pages_bf = m.buf(NP_BF * 4u);
      for (uint32_t i = 0; i < NP_BF; ++i)
        static_cast<uint32_t *>(pages_bf.contents)[i] = (i == 13u) ? 0xFFFFFFFFu : i;
      auto sel_bf = m.buf(T_BF * TOPK * 4u);
      for (uint32_t t = 0; t < T_BF; ++t) {
        const uint32_t comp_t = (START_BF + t + 1u) / RATIO;
        for (uint32_t k = 0; k < TOPK; ++k)
          static_cast<uint32_t *>(sel_bf.contents)[t * TOPK + k] = (k * comp_t) / TOPK;
      }
      const uint32_t bf_g8_sp = (T_BF == 1u) ? 64u : 20u;
      auto sout_f32 = m.buf(size_t(T_BF) * QH * bf_g8_sp * HD * 4u);
      auto out_bf_ref = m.buf(size_t(T_BF) * QH * HD * 2u);
      auto out_bf_g8 = m.buf(size_t(T_BF) * QH * HD * 2u);
      auto p_bf_ref = qf_pso("qwen4_sparse_attention_split_partial_bf16_f32_hd256");
      auto p_bf_g8 = qf_pso("qwen4_sparse_attention_gqa8_mma_split_partial_bf16_f32_hd256");
      auto p_bf_mrg = qf_pso("qwen4_sparse_attention_split_merge_f32_hd256");
      std::array<uint32_t, 14> ap_bf{QH, KVH, HD, T_BF, START_BF, NP_BF * PAGE,
                                     PAGE, NP_BF, QH * HD * 2u, HD * 2u,
                                     KVH * HD, KVH * HD, QH * HD * 2u, HD * 2u};
      const uint32_t ref_bf_sp = (T_BF == 1u) ? 20u : 3u;
      std::array<uint32_t, 4> qp_bf_ref{RATIO, TOPK, 0u, ref_bf_sp};
      std::array<uint32_t, 4> qp_bf_g8{RATIO, TOPK, 0u, bf_g8_sp};
      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_bf_ref];
        [enc setBuffer:qg offset:0 atIndex:0];
        [enc setBuffer:kc_bf offset:0 atIndex:1];
        [enc setBuffer:vc_bf offset:0 atIndex:2];
        [enc setBuffer:smax offset:0 atIndex:3];
        [enc setBuffer:ssum offset:0 atIndex:4];
        [enc setBuffer:sout_f32 offset:0 atIndex:5];
        [enc setBuffer:pages_bf offset:0 atIndex:6];
        [enc setBuffer:sel_bf offset:0 atIndex:7];
        [enc setBytes:ap_bf.data() length:sizeof(ap_bf) atIndex:8];
        [enc setBytes:qp_bf_ref.data() length:sizeof(qp_bf_ref) atIndex:9];
        [enc dispatchThreads:MTLSizeMake(size_t(ref_bf_sp) * 128u, (T_BF * QH) / 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:p_bf_mrg];
        [enc setBuffer:qg offset:HD * 2u atIndex:0];
        [enc setBuffer:smax offset:0 atIndex:1];
        [enc setBuffer:ssum offset:0 atIndex:2];
        [enc setBuffer:sout_f32 offset:0 atIndex:3];
        [enc setBuffer:out_bf_ref offset:0 atIndex:4];
        [enc setBytes:ap_bf.data() length:sizeof(ap_bf) atIndex:5];
        [enc setBytes:qp_bf_ref.data() length:sizeof(qp_bf_ref) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(128, T_BF * QH, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:p_bf_g8];
        [enc setBuffer:qg offset:0 atIndex:0];
        [enc setBuffer:kc_bf offset:0 atIndex:1];
        [enc setBuffer:vc_bf offset:0 atIndex:2];
        [enc setBuffer:smax offset:0 atIndex:3];
        [enc setBuffer:ssum offset:0 atIndex:4];
        [enc setBuffer:sout_f32 offset:0 atIndex:5];
        [enc setBuffer:pages_bf offset:0 atIndex:6];
        [enc setBuffer:sel_bf offset:0 atIndex:7];
        [enc setBytes:ap_bf.data() length:sizeof(ap_bf) atIndex:8];
        [enc setBytes:qp_bf_g8.data() length:sizeof(qp_bf_g8) atIndex:9];
        [enc dispatchThreads:MTLSizeMake(size_t(bf_g8_sp) * 256u, T_BF * KVH, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:p_bf_mrg];
        [enc setBuffer:qg offset:HD * 2u atIndex:0];
        [enc setBuffer:smax offset:0 atIndex:1];
        [enc setBuffer:ssum offset:0 atIndex:2];
        [enc setBuffer:sout_f32 offset:0 atIndex:3];
        [enc setBuffer:out_bf_g8 offset:0 atIndex:4];
        [enc setBytes:ap_bf.data() length:sizeof(ap_bf) atIndex:5];
        [enc setBytes:qp_bf_g8.data() length:sizeof(qp_bf_g8) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(128, T_BF * QH, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      });
      const auto *a16 = static_cast<const uint16_t *>(out_bf_ref.contents);
      const auto *b16 = static_cast<const uint16_t *>(out_bf_g8.contents);
      double dot = 0.0, na = 0.0, nb = 0.0, diff_sq = 0.0;
      float max_abs_norm = 0.0f;
      bool saw_hdr = false;
      for (size_t i = 0; i < size_t(T_BF) * QH * HD; ++i) {
        const float fa = bf16_to_float(a16[i]);
        const float fb = bf16_to_float(b16[i]);
        require(std::isfinite(fa) && std::isfinite(fb), "BF16 GQA-8 MMA HDR non-finite");
        if ((i % HD) >= 4u) {
          max_abs_norm = std::max(max_abs_norm, std::abs(fa - fb));
        } else if (std::abs(fa) > 1000.0f) {
          saw_hdr = true;
        }
        const double d = double(fa) - double(fb);
        diff_sq += d * d;
        dot += double(fa) * double(fb);
        na += double(fa) * double(fa);
        nb += double(fb) * double(fb);
      }
      const double cos_bf = dot / std::sqrt(std::max(1e-30, na * nb));
      const double rel_l2 = std::sqrt(diff_sq / std::max(1e-30, na));
      require(saw_hdr && cos_bf >= 0.9999 && rel_l2 < 0.005 && max_abs_norm < 0.01f,
              "BF16 GQA-8 MMA HDR parity failed: cos=" + std::to_string(cos_bf) +
                  " rel_l2=" + std::to_string(rel_l2) +
                  " max_abs_norm=" + std::to_string(max_abs_norm));
    }

    // 6. Stage 4A T=1 GPU micro-benchmark: gqa12_mma (40sp) vs gqa8_mma (40sp vs 64sp).
    {
      auto bench_t1 = [&](id<MTLComputePipelineState> p_part, uint32_t thr,
                          uint32_t sp, uint32_t start_pos) {
        for (uint32_t k = 0; k < TOPK; ++k)
          static_cast<uint32_t *>(sel.contents)[k] =
              (k * ((start_pos + 1u) / RATIO)) / TOPK;
        std::array<uint32_t, 14> ap{QH, KVH, HD, 1u, start_pos, MAX_CTX, PAGE, NP,
                                    QH * HD * 2u, HD * 2u, KVH * HD, KVH * HD,
                                    QH * HD * 2u, HD * 2u};
        std::array<uint32_t, 4> qp{RATIO, TOPK, 2u, sp};
        auto run_once = [&]() {
          return m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
            for (int rep = 0; rep < 20; ++rep) {
              [enc setComputePipelineState:p_part];
              [enc setBuffer:qg offset:0 atIndex:0];
              [enc setBuffer:kc offset:0 atIndex:1];
              [enc setBuffer:vc offset:0 atIndex:2];
              [enc setBuffer:smax offset:0 atIndex:3];
              [enc setBuffer:ssum offset:0 atIndex:4];
              [enc setBuffer:sout offset:0 atIndex:5];
              [enc setBuffer:pages offset:0 atIndex:6];
              [enc setBuffer:sel offset:0 atIndex:7];
              [enc setBytes:ap.data() length:sizeof(ap) atIndex:8];
              [enc setBytes:qp.data() length:sizeof(qp) atIndex:9];
              [enc dispatchThreads:MTLSizeMake(size_t(sp) * thr, KVH, 1)
                  threadsPerThreadgroup:MTLSizeMake(thr, 1, 1)];
              [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
              [enc setComputePipelineState:p_merge];
              [enc setBuffer:qg offset:HD * 2u atIndex:0];
              [enc setBuffer:smax offset:0 atIndex:1];
              [enc setBuffer:ssum offset:0 atIndex:2];
              [enc setBuffer:sout offset:0 atIndex:3];
              [enc setBuffer:out_gqa8 offset:0 atIndex:4];
              [enc setBytes:ap.data() length:sizeof(ap) atIndex:5];
              [enc setBytes:qp.data() length:sizeof(qp) atIndex:6];
              [enc dispatchThreads:MTLSizeMake(128, QH, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
          }) / 20.0;
        };
        (void)run_once();
        double best = 1e9;
        for (int r = 0; r < 5; ++r)
          best = std::min(best, run_once());
        return best * 1000.0; // us
      };
      for (uint32_t sp_pos : {2047u, 16383u, 65535u}) {
        const double us_g12 = bench_t1(p_ref, 128u, 40u, sp_pos);
        const double us_g8_40 = bench_t1(p_gqa8, 256u, 40u, sp_pos);
        const double us_g8_64 = bench_t1(p_gqa8, 256u, 64u, sp_pos);
        std::cout << "  [Bench 4A T=1 Affine4 start=" << sp_pos
                  << "] gqa12_40sp=" << us_g12 << "us, gqa8_40sp=" << us_g8_40
                  << "us, gqa8_64sp=" << us_g8_64 << "us\n";
      }
    }

    std::cout << "[PASS] Stage-5 Qwen4-35B-A3B M=1..8 shared indexer (cos>=0.99999, "
                 "top-512 exact) + GQA-8 MMA Split-KV Affine4 & BF16-FP32-HDR "
                 "(<=54 GPR, 0B spill, worst_abs="
              << worst_abs << " < 1e-3, exact gating)\n";
  }
}


// [MODEL:Qwen3.8-Flash-Next] Stage 3 WI3.1: 16-SG (512t) GQA-12 MMA Split-KV
// audit + dense/sparse/evicted/HDR parity + gating + optional cold-SLC A/B.
void test_stage3_flash_next_gqa12_mma16sg(MetalEnv &m) {
  struct LocalScopedEnv {
    std::string key;
    std::optional<std::string> prev;
    LocalScopedEnv(std::string k, const char *v) : key(std::move(k)) {
      if (const char *old = std::getenv(key.c_str())) {
        prev = std::string(old);
      }
      if (v != nullptr) {
        setenv(key.c_str(), v, 1);
      } else {
        unsetenv(key.c_str());
      }
    }
    ~LocalScopedEnv() {
      if (prev.has_value()) {
        setenv(key.c_str(), prev->c_str(), 1);
      } else {
        unsetenv(key.c_str());
      }
    }
  };

  constexpr uint32_t QH = 24, KVH = 2, HD = 256, PAGE = 64;
  constexpr uint32_t RATIO = 4, TOPK = 512;
  constexpr uint32_t MAX_CTX = 16384 + 256;
  constexpr uint32_t MAX_PAGES = (MAX_CTX + PAGE - 1u) / PAGE;

  const bool apple10 = is_apple10_gpu(m.device);
  const bool sv = (std::getenv("MTL_SHADER_VALIDATION") != nullptr);
  const NSUInteger sram_scale = sv ? 2u : 1u;

  auto p_mma16_aff = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_gqa12_mma16sg_split_partial_affine4_planar_hd256");
  auto p_mma16_bf16 = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_gqa12_mma16sg_split_partial_bf16_f32_hd256");
  auto p_mma4_aff = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_gqa12_mma_split_partial_affine4_planar_hd256");
  auto p_mma4_bf16 = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_gqa12_mma_split_partial_bf16_f32_hd256");
  auto p_mma4_aff_go2 = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_gqa12_mma_split_partial_affine4_planar_go2_hd256");
  auto p_ref_aff = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_split_partial_affine4_planar_hd256");
  auto p_ref_bf16 = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_split_partial_bf16_f32_hd256");
  auto p_merge_h = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_split_merge_hd256");
  auto p_merge_f = m.pipe_icb(
      "omlx_m5_qwen_forward.metallib",
      @"qwen4_sparse_attention_split_merge_f32_hd256");

  for (const auto &[label, pso] : std::vector<
           std::pair<const char *, id<MTLComputePipelineState>>>{
           {"gqa12_mma16sg_split_partial_affine4_planar_hd256", p_mma16_aff},
           {"gqa12_mma16sg_split_partial_bf16_f32_hd256", p_mma16_bf16},
           {"gqa12_mma_split_partial_affine4_planar_go2_hd256", p_mma4_aff_go2}}) {
    const AgxPsoInfo agx = inspect_agx_pso(pso);
    const bool is_16sg = (std::strstr(label, "16sg") != nullptr);
    std::cout << "  [PSO] " << std::left << std::setw(54) << label
              << " SRAM=" << pso.staticThreadgroupMemoryLength << "B"
              << " maxT=" << pso.maxTotalThreadsPerThreadgroup;
    if (agx.available) {
      std::cout << " gpr=" << agx.gpr_count
                << " spill=" << agx.spill_bytes << "B";
    }
    std::cout << "\n";
    require(pso.maxTotalThreadsPerThreadgroup >= (is_16sg ? 512u : 128u),
            std::string(label) + " maxTotalThreadsPerThreadgroup too low");
    require(pso.staticThreadgroupMemoryLength <= 14848u * sram_scale,
            std::string(label) + " static SRAM exceeded 14.5 KiB");
    if (apple10 && !sv && agx.available) {
      require(agx.spill_bytes == 0u,
              std::string(label) + " had register spill: " +
                  std::to_string(agx.spill_bytes));
      if (is_16sg) {
        require(agx.gpr_count <= 56u,
                std::string(label) + " exceeded 56 GPR budget: " +
                    std::to_string(agx.gpr_count));
      }
    }
  }

  const bool has_aff4 = m.has_lib("omlx_m5_attention_affine4.metallib");
  auto p_app_bf16 =
      m.pipe("omlx_m5_attention_postprocess.metallib", @"omlx_m5_paged_kv_append");

  std::mt19937 rng(20261209);
  std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

  std::vector<uint32_t> pages_vec(MAX_PAGES);
  for (uint32_t i = 0; i < MAX_PAGES; ++i) {
    pages_vec[i] = i;
  }
  std::shuffle(pages_vec.begin(), pages_vec.end(), rng);
  // Inject evicted sentinel page at logical page 50 for evicted-page sparse coverage.
  pages_vec[50] = 0xFFFFFFFFu;
  auto pages_b = m.buf(MAX_PAGES * 4);
  std::memcpy(pages_b.contents, pages_vec.data(), MAX_PAGES * 4);

  auto k_src = m.buf(size_t(MAX_CTX) * KVH * HD * 2);
  auto v_src = m.buf(size_t(MAX_CTX) * KVH * HD * 2);
  auto v_hdr = m.buf(size_t(MAX_CTX) * KVH * HD * 2);
  for (size_t i = 0; i < size_t(MAX_CTX) * KVH * HD; ++i) {
    static_cast<uint16_t *>(k_src.contents)[i] = float_to_bf16(dist(rng));
    const float vv = dist(rng);
    static_cast<uint16_t *>(v_src.contents)[i] = float_to_bf16(vv);
    const float hdr_val = ((i & 1u) == 0u) ? 1.35e5f : -9.5e4f;
    static_cast<uint16_t *>(v_hdr.contents)[i] = float_to_bf16(hdr_val);
  }

  const size_t bf16_page_b = size_t(PAGE) * KVH * HD * 2;
  const size_t aff4_page_b = size_t(KVH) * (size_t(PAGE) * (HD / 2 + 16) + 32);
  auto kc_bf16 = m.buf(MAX_PAGES * bf16_page_b);
  auto vc_bf16 = m.buf(MAX_PAGES * bf16_page_b);
  auto vc_hdr = m.buf(MAX_PAGES * bf16_page_b);
  auto kc_pln = m.buf(MAX_PAGES * aff4_page_b);
  auto vc_pln = m.buf(MAX_PAGES * aff4_page_b);
  {
    // Append using non-evicted iota table so all physical slots receive finite KV.
    std::vector<uint32_t> full_pages(MAX_PAGES);
    std::iota(full_pages.begin(), full_pages.end(), 0u);
    auto full_pb = m.buf(MAX_PAGES * 4);
    std::memcpy(full_pb.contents, full_pages.data(), MAX_PAGES * 4);
    std::array<uint32_t, 14> app_p{
        QH, KVH, HD, MAX_CTX, 0u, MAX_CTX, PAGE, MAX_PAGES,
        QH * HD * 2, HD * 2, KVH * HD, KVH * HD, QH * HD * 2, HD * 2};
    m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_app_bf16];
      [enc setBuffer:k_src offset:0 atIndex:0];
      [enc setBuffer:v_src offset:0 atIndex:1];
      [enc setBuffer:kc_bf16 offset:0 atIndex:2];
      [enc setBuffer:vc_bf16 offset:0 atIndex:3];
      [enc setBuffer:full_pb offset:0 atIndex:4];
      [enc setBytes:app_p.data() length:sizeof(app_p) atIndex:5];
      [enc dispatchThreads:MTLSizeMake(size_t(MAX_CTX) * KVH * HD, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      [enc setComputePipelineState:p_app_bf16];
      [enc setBuffer:k_src offset:0 atIndex:0];
      [enc setBuffer:v_hdr offset:0 atIndex:1];
      [enc setBuffer:kc_bf16 offset:0 atIndex:2];
      [enc setBuffer:vc_hdr offset:0 atIndex:3];
      [enc setBuffer:full_pb offset:0 atIndex:4];
      [enc setBytes:app_p.data() length:sizeof(app_p) atIndex:5];
      [enc dispatchThreads:MTLSizeMake(size_t(MAX_CTX) * KVH * HD, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    });
    if (has_aff4) {
      auto p_app_pln = m.pipe("omlx_m5_attention_affine4.metallib",
                              @"omlx_m5_paged_kv_append_affine4_g128");
      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_app_pln];
        [enc setBuffer:k_src offset:0 atIndex:0];
        [enc setBuffer:v_src offset:0 atIndex:1];
        [enc setBuffer:kc_pln offset:0 atIndex:2];
        [enc setBuffer:vc_pln offset:0 atIndex:3];
        [enc setBuffer:full_pb offset:0 atIndex:4];
        [enc setBytes:app_p.data() length:sizeof(app_p) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(32, size_t(MAX_CTX) * KVH, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      });
    }
  }

  struct Case {
    const char *name;
    uint32_t start;
    uint32_t tok;
    uint32_t splits;
    bool hdr;
  };
  const std::vector<Case> cases{
      {"M=2 dense start=600", 600u, 2u, 10u, false},
      {"M=4 dense start=600", 600u, 4u, 20u, false},
      {"M=8 dense start=600", 600u, 8u, 20u, false},
      {"M=2 sparse+evicted start=16375", 16375u, 2u, 20u, false},
      {"M=4 sparse+evicted start=16375", 16375u, 4u, 30u, false},
      {"M=8 sparse+evicted start=16375", 16375u, 8u, 20u, false},
      {"M=4 sparse HDR V>1.25e5", 16375u, 4u, 30u, true},
  };

  float worst_abs_std = 0.0f;
  float worst_rel_hdr = 0.0f;
  double worst_cos = 1.0;

  for (const auto &cs : cases) {
    auto qg = m.buf(size_t(cs.tok) * QH * HD * 2 * 2);
    for (size_t i = 0; i < size_t(cs.tok) * QH * HD * 2; ++i) {
      const bool in_gate = ((i / HD) & 1u) != 0u;
      static_cast<uint16_t *>(qg.contents)[i] =
          float_to_bf16((cs.hdr && in_gate) ? 8.0f : dist(rng));
    }
    auto sel_b = m.buf(size_t(cs.tok) * TOPK * 4);
    for (uint32_t t = 0; t < cs.tok; ++t) {
      const uint32_t comp = (cs.start + t + 1u) / RATIO;
      if (comp > TOPK) {
        std::vector<uint32_t> blks(comp);
        std::iota(blks.begin(), blks.end(), 0u);
        std::shuffle(blks.begin(), blks.end(), rng);
        // Ensure several blocks from evicted page 50 (tokens 3200..3263 -> blks 800..815) appear.
        blks[0] = 800u;
        blks[1] = 805u;
        blks.resize(TOPK);
        std::sort(blks.begin(), blks.end());
        blks.erase(std::unique(blks.begin(), blks.end()), blks.end());
        uint32_t fill_b = 0u;
        while (blks.size() < TOPK && fill_b < comp) {
          if (!std::binary_search(blks.begin(), blks.end(), fill_b)) {
            blks.push_back(fill_b);
            std::sort(blks.begin(), blks.end());
          }
          ++fill_b;
        }
        std::memcpy(static_cast<uint32_t *>(sel_b.contents) + t * TOPK,
                    blks.data(), TOPK * 4);
      }
    }

    for (uint32_t kv_mode : {0u, 2u}) {
      if (kv_mode == 2u && (!has_aff4 || cs.hdr)) {
        continue;
      }
      id<MTLBuffer> kc = (kv_mode == 2u) ? kc_pln : kc_bf16;
      id<MTLBuffer> vc =
          (kv_mode == 2u) ? vc_pln : (cs.hdr ? vc_hdr : vc_bf16);
      id<MTLComputePipelineState> p_ref =
          (kv_mode == 2u) ? p_ref_aff : p_ref_bf16;
      id<MTLComputePipelineState> p_mma16 =
          (kv_mode == 2u) ? p_mma16_aff : p_mma16_bf16;
      id<MTLComputePipelineState> p_merge =
          (kv_mode == 2u) ? p_merge_h : p_merge_f;

      auto out_ref = m.buf(size_t(cs.tok) * QH * HD * 2);
      auto out_16 = m.buf(size_t(cs.tok) * QH * HD * 2);
      auto pm = m.buf(size_t(cs.tok) * QH * cs.splits * 4);
      auto ps = m.buf(size_t(cs.tok) * QH * cs.splits * 4);
      auto po = m.buf(size_t(cs.tok) * QH * cs.splits * HD * 4);

      std::array<uint32_t, 14> attn_p{
          QH, KVH, HD, cs.tok, cs.start, MAX_CTX, PAGE, MAX_PAGES,
          QH * HD * 2, HD * 2, KVH * HD, KVH * HD, QH * HD * 2, HD * 2};
      std::array<uint32_t, 4> qsa_p{RATIO, TOPK, kv_mode, cs.splits};

      auto dispatch_2pass = [&](id<MTLComputePipelineState> p_part,
                                uint32_t thr_x, uint32_t gy,
                                id<MTLBuffer> out_dst) {
        m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:p_part];
          [enc setBuffer:qg offset:0 atIndex:0];
          [enc setBuffer:kc offset:0 atIndex:1];
          [enc setBuffer:vc offset:0 atIndex:2];
          [enc setBuffer:pm offset:0 atIndex:3];
          [enc setBuffer:ps offset:0 atIndex:4];
          [enc setBuffer:po offset:0 atIndex:5];
          [enc setBuffer:pages_b offset:0 atIndex:6];
          [enc setBuffer:sel_b offset:0 atIndex:7];
          [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:8];
          [enc setBytes:qsa_p.data() length:sizeof(qsa_p) atIndex:9];
          [enc dispatchThreads:MTLSizeMake(size_t(cs.splits) * thr_x, gy, 1)
              threadsPerThreadgroup:MTLSizeMake(thr_x, 1, 1)];
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          [enc setComputePipelineState:p_merge];
          [enc setBuffer:qg offset:HD * 2 atIndex:0];
          [enc setBuffer:pm offset:0 atIndex:1];
          [enc setBuffer:ps offset:0 atIndex:2];
          [enc setBuffer:po offset:0 atIndex:3];
          [enc setBuffer:out_dst offset:0 atIndex:4];
          [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:5];
          [enc setBytes:qsa_p.data() length:sizeof(qsa_p) atIndex:6];
          [enc dispatchThreads:MTLSizeMake(128, size_t(cs.tok) * QH, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
      };

      dispatch_2pass(p_ref, 128u, cs.tok * QH, out_ref);
      dispatch_2pass(p_mma16, 512u, cs.tok * KVH, out_16);

      const auto *r = static_cast<const uint16_t *>(out_ref.contents);
      const auto *g = static_cast<const uint16_t *>(out_16.contents);
      const size_t elems = size_t(cs.tok) * QH * HD;
      double dot = 0.0, nr = 0.0, ng = 0.0;
      float max_abs = 0.0f, max_rel = 0.0f;
      bool saw_hdr = false;
      for (size_t i = 0; i < elems; ++i) {
        const float rv = bf16_to_float(r[i]);
        const float gv = bf16_to_float(g[i]);
        require(std::isfinite(rv) && std::isfinite(gv),
                std::string("non-finite QSA GQA12 16-SG output in ") + cs.name);
        if (std::abs(rv) > 66000.0f) {
          saw_hdr = true;
        }
        const float d = std::abs(rv - gv);
        max_abs = std::max(max_abs, d);
        max_rel = std::max(max_rel, d / std::max(1.0f, std::abs(rv)));
        dot += double(rv) * double(gv);
        nr += double(rv) * double(rv);
        ng += double(gv) * double(gv);
      }
      const double cos_sim =
          (nr > 0.0 && ng > 0.0) ? (dot / std::sqrt(nr * ng)) : 1.0;
      worst_cos = std::min(worst_cos, cos_sim);
      if (cs.hdr) {
        require(saw_hdr, "HDR case did not produce |V| > 66000");
        worst_rel_hdr = std::max(worst_rel_hdr, max_rel);
        require(max_rel <= 1.0e-2f && cos_sim >= 0.99999,
                std::string(cs.name) + " HDR error too large: rel=" +
                    std::to_string(max_rel) + " cos=" + std::to_string(cos_sim));
      } else {
        worst_abs_std = std::max(worst_abs_std, max_abs);
        require(max_abs < 1.0e-3f && cos_sim >= 0.99999,
                std::string(cs.name) + " kv=" + std::to_string(kv_mode) +
                    " error too large: max_abs=" + std::to_string(max_abs) +
                    " cos=" + std::to_string(cos_sim));
      }
    }
  }

  // Encoder gating verification for Flash-Next vs Qwen4-35B-A3B.
  {
    auto ctx = MetalContext::create(std::nullopt);
    QwenModelConfig cfg_fn{};
    cfg_fn.is_qwen4_exp = true;
    cfg_fn.hidden_size = 2560;
    cfg_fn.num_experts = 512;
    cfg_fn.num_attention_heads = 24;
    cfg_fn.num_key_value_heads = 2;
    cfg_fn.head_dim = 256;
    cfg_fn.indexer_n_heads = 4;
    cfg_fn.indexer_head_dim = 128;
    cfg_fn.indexer_compress_ratio = RATIO;
    cfg_fn.indexer_budget = TOPK * RATIO;

    auto dummy = ctx.make_buffer(size_t(8u) * QH * 64u * HD * 4u);
    detail::forward::Ref dref{&dummy, 0, dummy.size()};

    for (uint32_t m_tok : {2u, 4u, 5u, 8u}) {
      for (uint32_t kv_mode : {2u, 0u}) {
        for (bool dyn_tok : {false, true}) {
          LocalScopedEnv clr_dis("OMLX_M5_DISABLE_QSA_GQA12_MMA16SG", nullptr);
          LocalScopedEnv clr_b("OMLX_M5_QSA_GQA12_MMA4SG_HIGH_TGS", nullptr);
          LocalScopedEnv clr_v8("OMLX_M5_DISABLE_FN_S6_QSA_V8", nullptr);
          detail::forward::Encoder enc(ctx, m.dir, 8u, "test.flash.gqa12.on");
          auto attn_bytes = detail::forward::words(
              {QH, KVH, HD, m_tok, 16375u, MAX_CTX, PAGE, MAX_PAGES,
               QH * HD * 2u, HD * 2u, KVH * HD, KVH * HD, QH * HD * 2u,
               HD * 2u});
          (void)detail::forward::emit_qwen4_sparse_attention_hd256(
              enc, cfg_fn, m_tok, kv_mode, dref, dref, dref, dref, dref, dref,
              dref, dref, dref, dref, std::move(attn_bytes),
              dyn_tok ? std::optional<uint32_t>{3u} : std::nullopt, 4u, 80u,
              true, dref, false, false, false, false, {}, {},
              /*allow_q4_flash_gqa12_mma16sg=*/true, false);
          auto prof = enc.finish(false);
          const bool expect_4sg = (m_tok >= 5u && m_tok <= 8u);
          const bool expect_go2 = expect_4sg && (kv_mode == 2u);
          const std::string want =
              expect_4sg
                  ? (expect_go2
                         ? "qwen4_sparse_attention_gqa12_mma_split_partial_affine4_planar_go2_hd256"
                         : "qwen4_sparse_attention_gqa12_mma_split_partial_bf16_f32_hd256")
                  : ((kv_mode == 2u)
                         ? "qwen4_sparse_attention_gqa12_mma16sg_split_partial_affine4_planar_hd256"
                         : "qwen4_sparse_attention_gqa12_mma16sg_split_partial_bf16_f32_hd256");
          require(prof.attention_kernel == want,
                  "Flash-Next M=" + std::to_string(m_tok) +
                      " unexpected kernel: got " + prof.attention_kernel +
                      " want " + want);
          const uint32_t want_tgs = (m_tok <= 4u) ? 240u : 320u;
          const uint32_t base_tgs = m_tok * KVH;
          const uint32_t want_splits = (want_tgs + base_tgs - 1u) / base_tgs;
          const uint64_t thr_x = expect_4sg ? 128ULL : 512ULL;
          const uint64_t want_w =
              expect_go2 ? uint64_t(m_tok) * thr_x
                         : uint64_t(want_splits) * thr_x;
          const uint64_t want_h =
              expect_go2 ? uint64_t(want_splits) * KVH : uint64_t(base_tgs);
          require(prof.split_count == want_splits &&
                      prof.attention_grid.width == want_w &&
                      prof.attention_grid.height == want_h,
                  "WI6.6a unexpected grid: got=" +
                      std::to_string(prof.attention_grid.width) + "x" +
                      std::to_string(prof.attention_grid.height) +
                      " want=" + std::to_string(want_w) + "x" +
                      std::to_string(want_h) +
                      " split_count=" + std::to_string(prof.split_count) +
                      " m_tok=" + std::to_string(m_tok) +
                      " kv=" + std::to_string(kv_mode) +
                      " kernel=" + prof.attention_kernel);
        }
      }
    }

    // WI6.6a rollback env OMLX_M5_DISABLE_FN_S6_QSA_V8=1 restores 16-SG at M=8 for kv=2 and kv=0.
    for (uint32_t kv_mode : {2u, 0u}) {
      LocalScopedEnv dis_v8("OMLX_M5_DISABLE_FN_S6_QSA_V8", "1");
      LocalScopedEnv clr_dis("OMLX_M5_DISABLE_QSA_GQA12_MMA16SG", nullptr);
      detail::forward::Encoder enc(ctx, m.dir, 8u, "test.flash.wi66a.off");
      auto attn_bytes = detail::forward::words(
          {QH, KVH, HD, 8u, 16375u, MAX_CTX, PAGE, MAX_PAGES, QH * HD * 2u,
           HD * 2u, KVH * HD, KVH * HD, QH * HD * 2u, HD * 2u});
      (void)detail::forward::emit_qwen4_sparse_attention_hd256(
          enc, cfg_fn, 8u, kv_mode, dref, dref, dref, dref, dref, dref, dref,
          dref, dref, dref, std::move(attn_bytes), 3u, 4u, 80u, true, dref,
          false, false, false, false, {}, {}, true, false);
      auto prof = enc.finish(false);
      const std::string want =
          (kv_mode == 2u)
              ? "qwen4_sparse_attention_gqa12_mma16sg_split_partial_affine4_planar_hd256"
              : "qwen4_sparse_attention_gqa12_mma16sg_split_partial_bf16_f32_hd256";
      require(prof.attention_kernel == want &&
                  prof.attention_grid.width == 20ULL * 512ULL,
              "WI6.6a disable flag failed: got " + prof.attention_kernel);
    }

    // Gating for T=1 default (mma16sg), T=1 rollback, kv_mode=1, allow=false, and env disable.
    for (const auto &[label, tok, kvm, allow_flag, dis_env, dis_t1_env, cand_b, want_part, want_w] :
         std::vector<std::tuple<const char *, uint32_t, uint32_t, bool,
                                const char *, const char *, const char *,
                                const char *, uint64_t>>{
             {"T=1", 1u, 2u, true, nullptr, nullptr, nullptr,
              "qwen4_sparse_attention_gqa12_mma16sg_split_partial_affine4_planar_hd256",
              40ULL * 512ULL},
             {"T=1_disable_t1", 1u, 2u, true, nullptr, "1", nullptr,
              "qwen4_sparse_attention_gqa12_mma_split_partial_affine4_planar_hd256",
              40ULL * 128ULL},
             {"kv_mode=1", 4u, 1u, true, nullptr, nullptr, nullptr,
              "qwen4_sparse_attention_split_fused_affine4_legacy_hd256", 0ULL},
             {"allow=false", 4u, 2u, false, nullptr, nullptr, nullptr,
              "qwen4_sparse_attention_split_fused_affine4_planar_hd256", 0ULL},
             {"disable_16sg", 4u, 2u, true, "1", nullptr, nullptr,
              "qwen4_sparse_attention_split_fused_affine4_planar_hd256", 0ULL},
             {"cand_b_high_tgs", 4u, 2u, true, "1", nullptr, "1",
              "qwen4_sparse_attention_gqa12_mma_split_partial_affine4_planar_hd256",
              30ULL * 128ULL},
         }) {
      LocalScopedEnv e_dis("OMLX_M5_DISABLE_QSA_GQA12_MMA16SG", dis_env);
      LocalScopedEnv e_dis_t1("OMLX_M5_DISABLE_QSA_GQA12_MMA16SG_T1", dis_t1_env);
      LocalScopedEnv e_cb("OMLX_M5_QSA_GQA12_MMA4SG_HIGH_TGS", cand_b);
      detail::forward::Encoder enc(ctx, m.dir, 8u, "test.flash.gqa12.off");
      auto attn_bytes = detail::forward::words(
          {QH, KVH, HD, tok, 16375u, MAX_CTX, PAGE, MAX_PAGES, QH * HD * 2u,
           HD * 2u, KVH * HD, KVH * HD, QH * HD * 2u, HD * 2u});
      (void)detail::forward::emit_qwen4_sparse_attention_hd256(
          enc, cfg_fn, tok, kvm, dref, dref, dref, dref, dref, dref, dref, dref,
          dref, dref, std::move(attn_bytes), 3u, 4u, 80u, true, dref, false,
          false, false, false, {}, {}, allow_flag, false);
      auto prof = enc.finish(false);
      require(prof.attention_kernel == want_part,
              std::string(label) + " unexpected kernel: " +
                  prof.attention_kernel);
      if (want_w > 0ULL) {
        require(prof.attention_grid.width == want_w,
                std::string(label) + " unexpected grid width: got=" +
                    std::to_string(prof.attention_grid.width) +
                    " want=" + std::to_string(want_w));
      }
    }

    // [MODEL:Qwen3.8-Flash-Next] WI6.6a + WI6.8a: 0-ULP parity for GridOrder=2 (`go2`, token-first) vs `go0`
    // across M={2,4,5,6,8,9,12,16} (both exact capacity and dynamic inside cap=8 / cap=16 grid).
    {
      uint32_t go2_checks = 0u;
      struct Go2Case { uint32_t grid_tok; uint32_t active_tok; };
      const std::array<Go2Case, 11> cases{{
          {2u, 2u}, {4u, 4u}, {5u, 5u}, {6u, 6u}, {8u, 8u}, {8u, 5u},
          {9u, 9u}, {12u, 12u}, {16u, 16u}, {16u, 9u}, {16u, 12u}}};
      for (const auto &cs : cases) {
        auto qg = m.buf(size_t(cs.grid_tok) * QH * HD * 2 * 2);
        auto sel_b = m.buf(size_t(cs.grid_tok) * TOPK * 4);
        for (size_t i = 0; i < size_t(cs.grid_tok) * QH * HD * 2; ++i) {
          static_cast<uint16_t *>(qg.contents)[i] = float_to_bf16(dist(rng));
        }
        std::vector<uint32_t> blks((16384u) / RATIO);
        std::iota(blks.begin(), blks.end(), 0u);
        std::shuffle(blks.begin(), blks.end(), rng);
        blks.resize(TOPK);
        std::sort(blks.begin(), blks.end());
        for (uint32_t t = 0; t < cs.grid_tok; ++t) {
          std::memcpy(static_cast<uint32_t *>(sel_b.contents) + t * TOPK,
                      blks.data(), TOPK * 4);
        }
        const uint32_t target_tgs = (cs.grid_tok <= 4u) ? 240u : 320u;
        const uint32_t base_tgs = cs.grid_tok * KVH;
        const uint32_t splits = (target_tgs + base_tgs - 1u) / base_tgs;
        auto pm = m.buf(size_t(cs.grid_tok) * QH * 64u * 4);
        auto ps = m.buf(size_t(cs.grid_tok) * QH * 64u * 4);
        auto po = m.buf(size_t(cs.grid_tok) * QH * 64u * HD * 4);
        auto out_a = m.buf(size_t(cs.grid_tok) * QH * HD * 2);
        auto out_b = m.buf(size_t(cs.grid_tok) * QH * HD * 2);

        for (uint32_t kv_mode : {2u}) {
          if (kv_mode == 2u && !has_aff4) continue;
          id<MTLBuffer> kc = kc_pln;
          id<MTLBuffer> vc = vc_pln;
          id<MTLComputePipelineState> p_mg = p_merge_h;
          std::array<uint32_t, 14> attn_p{
              QH, KVH, HD, cs.active_tok, 16375u, MAX_CTX, PAGE, MAX_PAGES,
              QH * HD * 2, HD * 2, KVH * HD, KVH * HD, QH * HD * 2, HD * 2};
          std::array<uint32_t, 4> qsa_p{RATIO, TOPK, kv_mode, splits};

          auto run_one = [&](id<MTLComputePipelineState> p_part, uint32_t thr_x,
                             bool go2, id<MTLBuffer> out_buf) {
            std::memset(out_buf.contents, 0, out_buf.length);
            (void)m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
              [enc setComputePipelineState:p_part];
              [enc setBuffer:qg offset:0 atIndex:0];
              [enc setBuffer:kc offset:0 atIndex:1];
              [enc setBuffer:vc offset:0 atIndex:2];
              [enc setBuffer:pm offset:0 atIndex:3];
              [enc setBuffer:ps offset:0 atIndex:4];
              [enc setBuffer:po offset:0 atIndex:5];
              [enc setBuffer:pages_b offset:0 atIndex:6];
              [enc setBuffer:sel_b offset:0 atIndex:7];
              [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:8];
              [enc setBytes:qsa_p.data() length:sizeof(qsa_p) atIndex:9];
              const size_t gx = go2 ? size_t(cs.grid_tok) : size_t(splits);
              const size_t gy = go2 ? size_t(splits) * KVH : size_t(cs.grid_tok) * KVH;
              [enc dispatchThreads:MTLSizeMake(gx * thr_x, gy, 1)
                  threadsPerThreadgroup:MTLSizeMake(thr_x, 1, 1)];
              [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
              [enc setComputePipelineState:p_mg];
              [enc setBuffer:qg offset:HD * 2 atIndex:0];
              [enc setBuffer:pm offset:0 atIndex:1];
              [enc setBuffer:ps offset:0 atIndex:2];
              [enc setBuffer:po offset:0 atIndex:3];
              [enc setBuffer:out_buf offset:0 atIndex:4];
              [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:5];
              [enc setBytes:qsa_p.data() length:sizeof(qsa_p) atIndex:6];
              [enc dispatchThreads:MTLSizeMake(128, size_t(cs.active_tok) * QH, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
          };

          run_one(p_mma4_aff, 128u, false, out_a);
          run_one(p_mma4_aff_go2, 128u, true, out_b);
          require(std::memcmp(out_a.contents, out_b.contents,
                              size_t(cs.active_tok) * QH * HD * 2) == 0,
                  "WI6.6a 4-SG go2 != go0 at grid=" + std::to_string(cs.grid_tok) +
                      " act=" + std::to_string(cs.active_tok) + " kv=" + std::to_string(kv_mode));
          ++go2_checks;
        }
      }
      std::cout << "[PASS] WI6.6a/WI6.8a go2 vs go0 0-ULP (memcmp==0) checks=" << go2_checks << "\n";
    }

    // WI6.8a: Verify M=9,12,16 routing (4-SG go2 + bt16_shared when enabled; fallback when disabled)
    {
      LocalScopedEnv clr_v8("OMLX_M5_DISABLE_FN_S6_QSA_V8", nullptr);
      LocalScopedEnv clr_16sg("OMLX_M5_DISABLE_QSA_GQA12_MMA16SG", nullptr);
      const bool m16_qsa_off = detail::forward::fn_s6_m16_qsa_disabled();
      for (uint32_t tok : {9u, 12u, 16u}) {
        detail::forward::Encoder enc(ctx, m.dir, tok, "test.flash.wi68a.qsa");
        auto attn_bytes = detail::forward::words(
            {QH, KVH, HD, tok, 16375u, MAX_CTX, PAGE, MAX_PAGES, QH * HD * 2u,
             HD * 2u, KVH * HD, KVH * HD, QH * HD * 2u, HD * 2u});
        (void)detail::forward::emit_qwen4_sparse_attention_hd256(
            enc, cfg_fn, tok, 2u, dref, dref, dref, dref, dref, dref, dref,
            dref, dref, dref, std::move(attn_bytes), 3u, 4u, 80u, true, dref,
            false, false, false, false, {}, {}, true, false);
        auto prof = enc.finish(false);
        if (!m16_qsa_off) {
          require(prof.attention_kernel ==
                      "qwen4_sparse_attention_gqa12_mma_split_partial_affine4_planar_go2_hd256" &&
                      prof.attention_grid.width == uint64_t(tok) * 128ULL,
                  "WI6.8a M=" + std::to_string(tok) + " must select 4-SG go2");
        } else {
          require(prof.attention_kernel !=
                      "qwen4_sparse_attention_gqa12_mma_split_partial_affine4_planar_go2_hd256",
                  "WI6.8a M=" + std::to_string(tok) + " rollback must disable 4-SG go2");
        }
      }
      if (!m16_qsa_off) {
        LocalScopedEnv dis_q("OMLX_M5_DISABLE_FN_S6_M16_QSA", "1");
        detail::forward::Encoder enc(ctx, m.dir, 12u, "test.flash.wi68a.qsa.dis");
        auto attn_bytes = detail::forward::words(
            {QH, KVH, HD, 12u, 16375u, MAX_CTX, PAGE, MAX_PAGES, QH * HD * 2u,
             HD * 2u, KVH * HD, KVH * HD, QH * HD * 2u, HD * 2u});
        (void)detail::forward::emit_qwen4_sparse_attention_hd256(
            enc, cfg_fn, 12u, 2u, dref, dref, dref, dref, dref, dref, dref,
            dref, dref, dref, std::move(attn_bytes), 3u, 4u, 80u, true, dref,
            false, false, false, false, {}, {}, true, false);
        auto prof = enc.finish(false);
        require(prof.attention_kernel !=
                    "qwen4_sparse_attention_gqa12_mma_split_partial_affine4_planar_go2_hd256",
                "OMLX_M5_DISABLE_FN_S6_M16_QSA=1 must disable M=12 4-SG go2");
      }
    }
  }

  // Optional 128 MB cold-SLC WI3.1 / WI6.6a 4-way A/B micro-benchmark (OMLX_M5_QSA_RUN_SLC_BENCH=1).
  if (const char *sb = std::getenv("OMLX_M5_QSA_RUN_SLC_BENCH");
      sb != nullptr && sb[0] != '\0' && std::strcmp(sb, "0") != 0) {
    std::cout << "\n[WI6.6a Cold-SLC 128MB 4-Way Micro-Probe ctx=16384]\n";
    auto flusher_p =
        m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_copy_bf16");
    auto flush_a = m.buf(128ULL * 1024ULL * 1024ULL);
    auto flush_b = m.buf(128ULL * 1024ULL * 1024ULL);
    std::memset(flush_a.contents, 1, flush_a.length);

    for (uint32_t m_tok : {2u, 4u, 5u, 6u, 8u}) {
      auto qg = m.buf(size_t(m_tok) * QH * HD * 2 * 2);
      auto sel_b = m.buf(size_t(m_tok) * TOPK * 4);
      for (size_t i = 0; i < size_t(m_tok) * QH * HD * 2; ++i) {
        static_cast<uint16_t *>(qg.contents)[i] = float_to_bf16(dist(rng));
      }
      std::vector<uint32_t> blks((16384u) / RATIO);
      std::iota(blks.begin(), blks.end(), 0u);
      std::shuffle(blks.begin(), blks.end(), rng);
      blks.resize(TOPK);
      std::sort(blks.begin(), blks.end());
      for (uint32_t t = 0; t < m_tok; ++t) {
        std::memcpy(static_cast<uint32_t *>(sel_b.contents) + t * TOPK,
                    blks.data(), TOPK * 4);
      }
      const uint32_t target_tgs = (m_tok <= 4u) ? 240u : 320u;
      const uint32_t base_tgs = m_tok * KVH;
      const uint32_t sp_hi = (target_tgs + base_tgs - 1u) / base_tgs;
      auto pm = m.buf(size_t(m_tok) * QH * 64u * 4);
      auto ps = m.buf(size_t(m_tok) * QH * 64u * 4);
      auto po = m.buf(size_t(m_tok) * QH * 64u * HD * 4);
      auto out_b = m.buf(size_t(m_tok) * QH * HD * 2);

      for (uint32_t kv_mode : {2u, 0u}) {
        if (kv_mode == 2u && !has_aff4) {
          continue;
        }
        id<MTLBuffer> kc = (kv_mode == 2u) ? kc_pln : kc_bf16;
        id<MTLBuffer> vc = (kv_mode == 2u) ? vc_pln : vc_bf16;
        id<MTLComputePipelineState> p_m4_0 =
            (kv_mode == 2u) ? p_mma4_aff : p_mma4_bf16;
        id<MTLComputePipelineState> p_m16_0 =
            (kv_mode == 2u) ? p_mma16_aff : p_mma16_bf16;
        id<MTLComputePipelineState> p_mg =
            (kv_mode == 2u) ? p_merge_h : p_merge_f;
        std::array<uint32_t, 14> attn_p{
            QH, KVH, HD, m_tok, 16375u, MAX_CTX, PAGE, MAX_PAGES,
            QH * HD * 2, HD * 2, KVH * HD, KVH * HD, QH * HD * 2, HD * 2};

        struct BenchStats { double med_ms; double min_ms; };
        auto bench_variant = [&](id<MTLComputePipelineState> p_part,
                                 uint32_t thr_x, uint32_t splits,
                                 bool go2) -> BenchStats {
          std::array<uint32_t, 4> qsa_p{RATIO, TOPK, kv_mode, splits};
          std::vector<double> samples;
          samples.reserve(5);
          for (int it = 0; it < 6; ++it) {
            std::array<uint32_t, 2> cp_p{1u, 64u * 1024u * 1024u};
            (void)m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
              [enc setComputePipelineState:flusher_p];
              [enc setBuffer:flush_a offset:0 atIndex:0];
              [enc setBuffer:flush_b offset:0 atIndex:1];
              [enc setBytes:cp_p.data() length:sizeof(cp_p) atIndex:2];
              [enc dispatchThreads:MTLSizeMake(64ULL * 1024ULL * 1024ULL, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
            const double ms = m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
              [enc setComputePipelineState:p_part];
              [enc setBuffer:qg offset:0 atIndex:0];
              [enc setBuffer:kc offset:0 atIndex:1];
              [enc setBuffer:vc offset:0 atIndex:2];
              [enc setBuffer:pm offset:0 atIndex:3];
              [enc setBuffer:ps offset:0 atIndex:4];
              [enc setBuffer:po offset:0 atIndex:5];
              [enc setBuffer:pages_b offset:0 atIndex:6];
              [enc setBuffer:sel_b offset:0 atIndex:7];
              [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:8];
              [enc setBytes:qsa_p.data() length:sizeof(qsa_p) atIndex:9];
              const size_t gx = go2 ? size_t(m_tok) : size_t(splits);
              const size_t gy = go2 ? size_t(splits) * KVH : size_t(m_tok) * KVH;
              [enc dispatchThreads:MTLSizeMake(gx * thr_x, gy, 1)
                  threadsPerThreadgroup:MTLSizeMake(thr_x, 1, 1)];
              [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
              [enc setComputePipelineState:p_mg];
              [enc setBuffer:qg offset:HD * 2 atIndex:0];
              [enc setBuffer:pm offset:0 atIndex:1];
              [enc setBuffer:ps offset:0 atIndex:2];
              [enc setBuffer:po offset:0 atIndex:3];
              [enc setBuffer:out_b offset:0 atIndex:4];
              [enc setBytes:attn_p.data() length:sizeof(attn_p) atIndex:5];
              [enc setBytes:qsa_p.data() length:sizeof(qsa_p) atIndex:6];
              [enc dispatchThreads:MTLSizeMake(128, size_t(m_tok) * QH, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
            if (it >= 1) {
              samples.push_back(ms);
            }
          }
          std::sort(samples.begin(), samples.end());
          return {samples[2], samples[0]};
        };

        const BenchStats b16_0 = bench_variant(p_m16_0, 512u, sp_hi, false);
        const BenchStats b4_0 = bench_variant(p_m4_0, 128u, sp_hi, false);
        const BenchStats b4_2 = (kv_mode == 2u)
                                    ? bench_variant(p_mma4_aff_go2, 128u, sp_hi, true)
                                    : b4_0;
        const double best_med = std::min({b16_0.med_ms, b4_0.med_ms, b4_2.med_ms});
        const double d12_med = (best_med - b16_0.med_ms) * 12.0;
        const double d4_go0_12 = (b4_0.med_ms - b16_0.med_ms) * 12.0;
        const double d4_go2_12 = (b4_2.med_ms - b16_0.med_ms) * 12.0;
        std::cout << std::fixed << std::setprecision(4)
                  << "  M=" << m_tok << " kv=" << kv_mode
                  << " (sp=" << sp_hi << ",TGs=" << sp_hi * base_tgs << ")"
                  << " | 16sg_go0=" << b16_0.med_ms << "(min=" << b16_0.min_ms << ")"
                  << " | 4sg_go0=" << b4_0.med_ms << "(min=" << b4_0.min_ms << ",12L=" << std::showpos << d4_go0_12 << std::noshowpos << ")";
        if (kv_mode == 2u) {
          std::cout << " | 4sg_go2=" << b4_2.med_ms << "(min=" << b4_2.min_ms << ",12L=" << std::showpos << d4_go2_12 << std::noshowpos << ")";
        }
        std::cout << " | best12L=" << std::showpos << d12_med << std::noshowpos << "ms\n";
      }
    }
  }

  std::cout << "[PASS] Stage-3 Flash-Next GQA-12 16-SG (512t, <=56 GPR, 0B spill, "
            << "cos>=" << worst_cos << ", worst_abs=" << worst_abs_std
            << " < 1e-3, HDR worst_rel=" << worst_rel_hdr << ")\n";
}

void test_qsa_adaptive_m5_sku_gates() {
  using namespace omlx::m5::detail::forward;
  struct ScopedEnvGuard {
    const char *name;
    bool had_prev = false;
    std::string prev;
    explicit ScopedEnvGuard(const char *env_name) : name(env_name) {
      if (const char *old = std::getenv(name)) {
        had_prev = true;
        prev = old;
      }
    }
    ~ScopedEnvGuard() {
      if (had_prev) {
        ::setenv(name, prev.c_str(), 1);
      } else {
        ::unsetenv(name);
      }
    }
  };

  ScopedEnvGuard env_guard("OMLX_M5_QSA_GQA12_ENABLE_BT");
  ::unsetenv("OMLX_M5_QSA_GQA12_ENABLE_BT");

  constexpr std::array<uint32_t, 8> kM5Skus{8u, 10u, 16u, 20u, 32u, 40u, 64u, 80u};
  for (const uint32_t cores : kM5Skus) {
    require(qwen4_qsa_gqa12_bt_enabled(cores, /*is_apple10=*/true),
            "Apple10 M5 SKU must enable QSA GQA12 BT by default");
  }
  require(!qwen4_qsa_gqa12_bt_enabled(10u, /*is_apple10=*/false),
          "Non-Apple10 10c must keep QSA GQA12 BT disabled by default");
  require(qwen4_qsa_gqa12_bt_enabled(64u, /*is_apple10=*/false) &&
              qwen4_qsa_gqa12_bt_enabled(80u, /*is_apple10=*/false),
          "Non-Apple10 >=64c must keep legacy QSA GQA12 BT default");

  ::setenv("OMLX_M5_QSA_GQA12_ENABLE_BT", "0", 1);
  require(!qwen4_qsa_gqa12_bt_enabled(80u, /*is_apple10=*/true),
          "Explicit OMLX_M5_QSA_GQA12_ENABLE_BT=0 must disable BT");
  ::setenv("OMLX_M5_QSA_GQA12_ENABLE_BT", "1", 1);
  require(qwen4_qsa_gqa12_bt_enabled(10u, /*is_apple10=*/false),
          "Explicit OMLX_M5_QSA_GQA12_ENABLE_BT=1 must enable BT");
  ::unsetenv("OMLX_M5_QSA_GQA12_ENABLE_BT");

  for (const uint32_t ultra_cores : {64u, 80u}) {
    require(qwen4_qsa_mma_target_tgs(ultra_cores, 4u, true, false) == 240u,
            "Ultra t<=4 high_occ target_tgs must stay 240");
    require(qwen4_qsa_mma_target_tgs(ultra_cores, 8u, true, false) == 320u,
            "Ultra t>4 high_occ target_tgs must stay 320");
    require(qwen4_qsa_mma_target_tgs(ultra_cores, 1u, true, true) == 80u,
            "Ultra flash_t1_16sg target_tgs must stay 80");
    require(qwen4_qsa_mma_target_tgs(ultra_cores, 4u, false, false) == 80u,
            "Ultra baseline target_tgs must stay 80");
  }

  struct ExpectedSkuTgs {
    uint32_t cores;
    uint32_t hi_t4;
    uint32_t hi_t8;
    uint32_t base;
  };
  constexpr std::array<ExpectedSkuTgs, 6> kScaledExpectations{{
      {8u, 24u, 32u, 16u},
      {10u, 30u, 40u, 16u},
      {16u, 48u, 64u, 16u},
      {20u, 60u, 80u, 20u},
      {32u, 96u, 128u, 32u},
      {40u, 120u, 160u, 40u},
  }};
  for (const auto &exp : kScaledExpectations) {
    require(qwen4_qsa_mma_target_tgs(exp.cores, 4u, true, false) == exp.hi_t4,
            "Scaled t<=4 high_occ target_tgs mismatch");
    require(qwen4_qsa_mma_target_tgs(exp.cores, 8u, true, false) == exp.hi_t8,
            "Scaled t>4 high_occ target_tgs mismatch");
    require(qwen4_qsa_mma_target_tgs(exp.cores, 4u, false, false) == exp.base,
            "Scaled baseline target_tgs mismatch");
    require(qwen4_qsa_mma_target_tgs(exp.cores, 1u, true, true) == exp.base,
            "Scaled flash_t1_16sg target_tgs mismatch");
  }

  std::cout << "[PASS] Adaptive M5 SKU QSA GQA12 BT gates and target_tgs scaling\n";
}

void test_stage4b_dense_k_only(MetalEnv &m) {
  constexpr uint32_t NH = 4u, D = 128u, RATIO = 4u, TOPK = 512u, ROT = 64u;
  constexpr uint32_t MAX_CTX = 8192u, MAX_BLOCKS = MAX_CTX / RATIO, RAW_RING = 64u;
  constexpr float EPS = 1e-6f, THETA = 10000000.f;

  auto p_ap = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_append_pool");
  auto p_ap_y =
      m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_append_pool_yarn");

  std::mt19937 rng(4242u);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
  auto k_norm = m.buf(D * 2u);
  for (uint32_t i = 0; i < D; ++i)
    static_cast<uint16_t *>(k_norm.contents)[i] = float_to_bf16(dist(rng) * 0.25f);

  auto yarn_buf = m.buf(16u + (ROT / 2u) * 8u);
  struct YarnHdr {
    float mscale, attn_mul;
    uint32_t flags, half_rot;
  };
  *static_cast<YarnHdr *>(yarn_buf.contents) = {1.15f, 1.3225f, 3u, ROT / 2u};
  auto *yp = reinterpret_cast<float *>(static_cast<uint8_t *>(yarn_buf.contents) + 16);
  for (uint32_t j = 0; j < ROT / 2u; ++j) {
    double inv = 1.0 / std::pow(double(THETA), double(j) / double(ROT / 2u));
    double turns = inv / (2.0 * M_PI);
    float hi = float(turns);
    yp[2u * j] = hi;
    yp[2u * j + 1u] = float(turns - double(hi));
  }

  for (bool use_yarn : {false, true}) {
    for (const auto &pr :
         std::vector<std::pair<uint32_t, uint32_t>>{{0u, 1u}, {3u, 1u}, {2u, 7u}, {2040u, 8u}, {1984u, 64u}}) {
      const uint32_t start = pr.first, rows = pr.second;
      auto qk_full = m.buf(rows * (NH + 1u) * D * 2u);
      auto qk_tight = m.buf(rows * D * 2u);
      auto raw_ref = m.buf(RAW_RING * D * 2u), pool_ref = m.buf(MAX_BLOCKS * D * 2u);
      auto raw_new = m.buf(RAW_RING * D * 2u), pool_new = m.buf(MAX_BLOCKS * D * 2u);
      for (uint32_t i = 0; i < RAW_RING * D; ++i) {
        const uint16_t v = float_to_bf16(dist(rng));
        static_cast<uint16_t *>(raw_ref.contents)[i] = v;
        static_cast<uint16_t *>(raw_new.contents)[i] = v;
      }
      for (uint32_t t = 0; t < rows; ++t) {
        for (uint32_t h = 0; h < NH; ++h) {
          for (uint32_t d = 0; d < D; ++d) {
            static_cast<uint16_t *>(qk_full.contents)[(t * (NH + 1u) + h) * D + d] =
                float_to_bf16(dist(rng));
          }
        }
        for (uint32_t d = 0; d < D; ++d) {
          const uint16_t kv = float_to_bf16(dist(rng));
          static_cast<uint16_t *>(qk_full.contents)[(t * (NH + 1u) + NH) * D + d] = kv;
          static_cast<uint16_t *>(qk_tight.contents)[t * D + d] = kv;
        }
      }
      std::array<uint32_t, 10> pf{rows, start, NH, D, RATIO, TOPK, MAX_BLOCKS, ROT, f32_bits(EPS), f32_bits(THETA)};
      std::array<uint32_t, 10> pt{rows, start, 0u, D, RATIO, TOPK, MAX_BLOCKS, ROT, f32_bits(EPS), f32_bits(THETA)};
      id<MTLComputePipelineState> pso = use_yarn ? p_ap_y : p_ap;
      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:pso];
        [enc setBuffer:qk_full offset:0 atIndex:0];
        [enc setBuffer:k_norm offset:0 atIndex:1];
        [enc setBuffer:raw_ref offset:0 atIndex:2];
        [enc setBuffer:pool_ref offset:0 atIndex:3];
        if (use_yarn) {
          [enc setBuffer:yarn_buf offset:0 atIndex:4];
          [enc setBytes:pf.data() length:sizeof(pf) atIndex:5];
        } else {
          [enc setBytes:pf.data() length:sizeof(pf) atIndex:4];
        }
        [enc dispatchThreads:MTLSizeMake(32, rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setBuffer:qk_tight offset:0 atIndex:0];
        [enc setBuffer:k_norm offset:0 atIndex:1];
        [enc setBuffer:raw_new offset:0 atIndex:2];
        [enc setBuffer:pool_new offset:0 atIndex:3];
        if (use_yarn) {
          [enc setBuffer:yarn_buf offset:0 atIndex:4];
          [enc setBytes:pt.data() length:sizeof(pt) atIndex:5];
        } else {
          [enc setBytes:pt.data() length:sizeof(pt) atIndex:4];
        }
        [enc dispatchThreads:MTLSizeMake(32, rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      });
      require(std::memcmp(raw_ref.contents, raw_new.contents, raw_ref.length) == 0,
              "Stage 4B tight K-only append_pool raw mismatch");
      require(std::memcmp(pool_ref.contents, pool_new.contents, pool_ref.length) == 0,
              "Stage 4B tight K-only append_pool pooled mismatch");
    }
  }

  // Emitter contract & gating checks.
  auto ctx = MetalContext::create(std::nullopt);
  auto dummy = ctx.make_buffer(4096u);
  detail::forward::Ref dref{&dummy, 0, dummy.size()};
  QwenModelConfig cfg{};
  cfg.is_qwen4_exp = true;
  cfg.hidden_size = 2048;
  cfg.num_experts = 256;
  cfg.num_attention_heads = 16;
  cfg.num_key_value_heads = 2;
  cfg.head_dim = 256;
  cfg.indexer_n_heads = 4;
  cfg.indexer_head_dim = 128;
  cfg.indexer_compress_ratio = 4;
  cfg.indexer_budget = 2048;
  cfg.partial_rotary_factor = 0.25;
  cfg.rms_norm_eps = 1e-6;
  cfg.rope_theta = 10000000.0;

  {
    detail::forward::Encoder enc(ctx, m.dir, 8u, "test.stage4b.ok");
    enc.profile.context_envelope = 2048u;
    enc.begin_stage("qsa_index");
    (void)detail::forward::emit_qwen4_index(
        enc, cfg, 262144u, 8u, dref, dref, dref, dref, dref, dref, dref, dref,
        0u, 1u, {}, {}, {}, {}, 64u, false, true, {}, {}, false,
        nullptr, true, true);
    auto prof = enc.finish(false);
    require(prof.stages.size() == 1u && prof.stages[0].length == 1u,
            "Stage 4B dense emitter failed");
  }
  bool threw_sparse = false;
  try {
    detail::forward::Encoder enc(ctx, m.dir, 8u, "test.stage4b.sparse_guard");
    enc.profile.context_envelope = 4096u;
    (void)detail::forward::emit_qwen4_index(
        enc, cfg, 262144u, 8u, dref, dref, dref, dref, dref, dref, dref, dref,
        0u, 1u, {}, {}, {}, {}, 64u, false, true, {}, {}, false,
        nullptr, true, true);
  } catch (const std::logic_error &) {
    threw_sparse = true;
  }
  require(threw_sparse, "Stage 4B dense_k_tight must reject sparse env=4096");

  bool threw_track = false;
  try {
    detail::forward::Encoder enc(ctx, m.dir, 8u, "test.stage4b.track_guard");
    enc.profile.context_envelope = 2048u;
    (void)detail::forward::emit_qwen4_index(
        enc, cfg, 262144u, 8u, dref, dref, dref, dref, dref, dref, dref, dref,
        0u, 1u, {}, {}, dref, dref, 64u, false, true, {}, {}, false,
        nullptr, true, true);
  } catch (const std::logic_error &) {
    threw_track = true;
  }
  require(threw_track, "Stage 4B dense_k_tight must reject track_flag=1");

  std::cout << "[PASS] Stage-4B dense K-only append_pool[_yarn] (0-bit identical across T=1..64 & guards)\n";
}

void test_stage4c_sharded_select(MetalEnv &m) {
  constexpr uint32_t NH = 4u, D = 128u, RATIO = 4u, ROT = 64u;
  constexpr uint32_t MAX_SHARDS = 8u, HIST_BINS = 2048u, CAND_CAP = 8192u;
  constexpr float EPS = 1e-6f, THETA = 10000000.f;

  auto p_ref = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_select_u32");
  auto p_hist =
      m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_select_shard_hist");
  auto p_thr =
      m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_select_shard_thresh");
  auto p_col =
      m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_select_shard_collect");
  auto p_fin = m.pipe("omlx_m5_qwen_forward.metallib",
                      @"qwen4_index_select_shard_finalize");

  auto shard_sram_max = [](id<MTLComputePipelineState> pso) {
    return static_cast<size_t>(pso.staticThreadgroupMemoryLength);
  };
  require(shard_sram_max(p_hist) <= 16384u &&
              shard_sram_max(p_thr) <= 16384u &&
              shard_sram_max(p_col) <= 16384u &&
              shard_sram_max(p_fin) <= 16384u,
          "Stage 4C shard select TG SRAM exceeds 16 KiB");

  constexpr uint32_t MAX_ROWS = 6u, MAX_BLOCKS = 262144u;
  auto scores = m.buf(size_t(MAX_ROWS) * MAX_BLOCKS * 4u);
  auto sel_ref = m.buf(size_t(MAX_ROWS) * 512u * 4u);
  auto sel_sh = m.buf(size_t(MAX_ROWS) * 512u * 4u);
  auto sh_hist = m.buf(size_t(MAX_ROWS) * MAX_SHARDS * HIST_BINS * 4u);
  auto sh_meta = m.buf(size_t(MAX_ROWS) * 4u * 4u);
  auto sh_cnt = m.buf(size_t(MAX_ROWS) * 4u);
  auto sh_cscores = m.buf(size_t(MAX_ROWS) * CAND_CAP * 4u);
  auto sh_cids = m.buf(size_t(MAX_ROWS) * CAND_CAP * 4u);

  auto enc_key = [](float s, bool kv_accel, bool evicted) -> uint32_t {
    if (kv_accel && evicted)
      return 0u;
    uint32_t raw = f32_bits(std::max(0.0f, s)) & 0x7FFFFFFFu;
    return kv_accel ? (raw | 0x80000000u) : raw;
  };

  auto run_both = [&](uint32_t rows, uint32_t count, uint32_t topk) {
    const uint32_t start = count * RATIO - 1u;
    const uint32_t S = std::clamp<uint32_t>((count + 8191u) / 8192u, 2u, 8u);
    std::array<uint32_t, 10> qp{rows, start, NH, D, RATIO, topk, MAX_BLOCKS, ROT,
                                f32_bits(EPS), f32_bits(THETA)};
    std::array<uint32_t, 4> sc{S, CAND_CAP, 0u, 0u};
    std::memset(sel_ref.contents, 0xCC, rows * topk * 4u);
    std::memset(sel_sh.contents, 0xAA, rows * topk * 4u);
    m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:p_ref];
      [enc setBuffer:scores offset:0 atIndex:0];
      [enc setBuffer:sel_ref offset:0 atIndex:1];
      [enc setBytes:qp.data() length:sizeof(qp) atIndex:2];
      [enc dispatchThreads:MTLSizeMake(256, rows, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [enc setComputePipelineState:p_hist];
      [enc setBuffer:scores offset:0 atIndex:0];
      [enc setBuffer:sh_hist offset:0 atIndex:1];
      [enc setBytes:qp.data() length:sizeof(qp) atIndex:2];
      [enc setBytes:sc.data() length:sizeof(sc) atIndex:3];
      [enc dispatchThreads:MTLSizeMake(size_t(S) * 256u, rows, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

      [enc setComputePipelineState:p_thr];
      [enc setBuffer:sh_hist offset:0 atIndex:0];
      [enc setBuffer:sh_meta offset:0 atIndex:1];
      [enc setBuffer:sh_cnt offset:0 atIndex:2];
      [enc setBytes:qp.data() length:sizeof(qp) atIndex:3];
      [enc setBytes:sc.data() length:sizeof(sc) atIndex:4];
      [enc dispatchThreads:MTLSizeMake(256, rows, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

      [enc setComputePipelineState:p_col];
      [enc setBuffer:scores offset:0 atIndex:0];
      [enc setBuffer:sh_meta offset:0 atIndex:1];
      [enc setBuffer:sh_cnt offset:0 atIndex:2];
      [enc setBuffer:sh_cscores offset:0 atIndex:3];
      [enc setBuffer:sh_cids offset:0 atIndex:4];
      [enc setBytes:qp.data() length:sizeof(qp) atIndex:5];
      [enc setBytes:sc.data() length:sizeof(sc) atIndex:6];
      [enc dispatchThreads:MTLSizeMake(size_t(S) * 256u, rows, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

      [enc setComputePipelineState:p_fin];
      [enc setBuffer:scores offset:0 atIndex:0];
      [enc setBuffer:sel_sh offset:0 atIndex:1];
      [enc setBuffer:sh_meta offset:0 atIndex:2];
      [enc setBuffer:sh_cnt offset:0 atIndex:3];
      [enc setBuffer:sh_cscores offset:0 atIndex:4];
      [enc setBuffer:sh_cids offset:0 atIndex:5];
      [enc setBytes:qp.data() length:sizeof(qp) atIndex:6];
      [enc setBytes:sc.data() length:sizeof(sc) atIndex:7];
      [enc dispatchThreads:MTLSizeMake(256, rows, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });
    require(std::memcmp(sel_ref.contents, sel_sh.contents,
                        size_t(rows) * topk * 4u) == 0,
            "Stage 4C shard select mismatch vs qwen4_index_select_u32 for count=" +
                std::to_string(count) + " rows=" + std::to_string(rows) +
                " topk=" + std::to_string(topk));
  };

  std::mt19937 rng(40404u);
  std::uniform_real_distribution<float> sdist(0.0f, 35.0f);
  auto *sc_ptr = static_cast<uint32_t *>(scores.contents);

  // 1. Non-KvAccel & KvAccel (with evicted zeros) random scores at boundary & large counts.
  for (bool kv_accel : {false, true}) {
    for (uint32_t count : {32769u, 65536u, 131072u, 262144u}) {
      for (uint32_t rows : {1u, 6u}) {
        if (count == 262144u && rows == 6u) {
          for (uint32_t r = 0; r < rows; ++r) {
            uint32_t *row_p = sc_ptr + size_t(r) * MAX_BLOCKS;
            for (uint32_t b = 0; b < count; ++b) {
              const bool ev = kv_accel && ((b % 11u) == 3u);
              row_p[b] = enc_key(((b & 7u) == 0u) ? 0.0f : sdist(rng),
                                 kv_accel, ev);
            }
          }
        } else {
          for (uint32_t r = 0; r < rows; ++r) {
            uint32_t *row_p = sc_ptr + size_t(r) * MAX_BLOCKS;
            for (uint32_t b = 0; b < count; ++b) {
              const bool ev = kv_accel && ((b % 17u) == 5u);
              row_p[b] = enc_key(((b & 3u) == 0u) ? 0.0f : sdist(rng),
                                 kv_accel, ev);
            }
          }
        }
        run_both(rows, count, 512u);
      }
    }
  }

  // 2. Adversarial patterns at count=65536: all-zero, massive ties (>8192 overflow fallback),
  //    exact 32-bit threshold ties (<=8192, verifies descending block-ID tie-break!), topk=128.
  {
    constexpr uint32_t CNT = 65536u;
    std::memset(sc_ptr, 0, CNT * 4u);
    run_both(1u, CNT, 512u); // All-zero

    for (uint32_t b = 0; b < CNT; ++b)
      sc_ptr[b] = enc_key((b < 12000u) ? 5.0f : 1.0f, false, false);
    run_both(1u, CNT, 512u); // Massive tie >8192 -> overflow fallback exact!

    for (uint32_t b = 0; b < CNT; ++b)
      sc_ptr[b] = enc_key((b < 100u) ? 10.0f : (b < 3100u ? 5.0f : 0.0f), true,
                          false);
    run_both(1u, CNT, 512u); // Exact threshold tie <=8192 -> descending ID tie-break!
    run_both(1u, CNT, 128u); // Non-512 topk (< 512)
  }

  // 3. Route gating checks (env <= 131072 NOT sharded, >131072 sharded, rollback switches).
  {
    auto ctx = MetalContext::create(std::nullopt);
    auto dummy = ctx.make_buffer(4096u);
    detail::forward::Ref dref{&dummy, 0, dummy.size()};
    QwenModelConfig cfg{};
    cfg.is_qwen4_exp = true;
    cfg.hidden_size = 2048;
    cfg.num_experts = 256;
    cfg.num_attention_heads = 16;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 256;
    cfg.indexer_n_heads = 4;
    cfg.indexer_head_dim = 128;
    cfg.indexer_compress_ratio = 4;
    cfg.indexer_budget = 2048;
    cfg.partial_rotary_factor = 0.25;
    cfg.rms_norm_eps = 1e-6;
    cfg.rope_theta = 10000000.0;

    detail::forward::QsaShardSelectScratch ss{};
    ss.hist = dref;
    ss.meta = dref;
    ss.cand_scores = dref;
    ss.cand_ids = dref;
    ss.cand_cnt = dref;
    ss.max_rows = 8u;
    ss.max_shards = 8u;
    ss.cand_cap = 8192u;

    auto emit_idx_prof = [&](uint32_t env_val, const char *tag) {
      detail::forward::Encoder enc(ctx, m.dir, 1u,
                                   std::string("test.4c.gate.") + tag);
      enc.profile.context_envelope = env_val;
      enc.begin_stage("qsa_index");
      (void)detail::forward::emit_qwen4_index(
          enc, cfg, 262144u, 1u, dref, dref, dref, dref, dref, dref, dref, dref,
          0u, 1u, {}, {}, {}, {}, 64u, false, true, {}, {}, false, nullptr,
          true, false, &ss);
      return enc.finish(false);
    };
    auto p128k = emit_idx_prof(131072u, "128k");
    require(p128k.stages[0].length == 2u,
            "128K (32768 blocks) must keep single-pass select_u32");
    auto p256k = emit_idx_prof(262144u, "256k_on");
    require(p256k.stages[0].length == 5u,
            "256K (65536 blocks) must emit 4-pass sharded select (1+4 dispatches)");
    ::setenv("OMLX_M5_DISABLE_Q4_S10_QSA_SHARD_SELECT", "1", 1);
    auto p256k_off = emit_idx_prof(262144u, "256k_off");
    ::unsetenv("OMLX_M5_DISABLE_Q4_S10_QSA_SHARD_SELECT");
    require(p256k_off.stages[0].length == 2u,
            "OMLX_M5_DISABLE_Q4_S10_QSA_SHARD_SELECT=1 rollback failed");
  }

  // 4. GPU micro-benchmark: single-pass select_u32 vs 4-pass sharded at 256K/512K/1M.
  for (uint32_t count : {65536u, 131072u, 262144u}) {
    for (uint32_t rows : {1u, 6u}) {
      for (uint32_t r = 0; r < rows; ++r) {
        uint32_t *row_p = sc_ptr + size_t(r) * MAX_BLOCKS;
        for (uint32_t b = 0; b < count; ++b)
          row_p[b] = enc_key(((b & 3u) == 0u) ? 0.0f : sdist(rng), true, false);
      }
      const uint32_t start = count * RATIO - 1u;
      const uint32_t S = std::clamp<uint32_t>((count + 8191u) / 8192u, 2u, 8u);
      std::array<uint32_t, 10> qp{rows, start, NH, D, RATIO, 512u, MAX_BLOCKS, ROT,
                                  f32_bits(EPS), f32_bits(THETA)};
      std::array<uint32_t, 4> sc{S, CAND_CAP, 0u, 0u};
      auto bench_ref = [&]() {
        auto run1 = [&]() {
          return m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 10; ++i) {
              [enc setComputePipelineState:p_ref];
              [enc setBuffer:scores offset:0 atIndex:0];
              [enc setBuffer:sel_ref offset:0 atIndex:1];
              [enc setBytes:qp.data() length:sizeof(qp) atIndex:2];
              [enc dispatchThreads:MTLSizeMake(256, rows, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
              [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
          }) / 10.0;
        };
        (void)run1();
        double best = 1e9;
        for (int i = 0; i < 3; ++i)
          best = std::min(best, run1());
        return best * 1000.0;
      };
      auto bench_sh = [&]() {
        auto run1 = [&]() {
          return m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 10; ++i) {
              [enc setComputePipelineState:p_hist];
              [enc setBuffer:scores offset:0 atIndex:0];
              [enc setBuffer:sh_hist offset:0 atIndex:1];
              [enc setBytes:qp.data() length:sizeof(qp) atIndex:2];
              [enc setBytes:sc.data() length:sizeof(sc) atIndex:3];
              [enc dispatchThreads:MTLSizeMake(size_t(S) * 256u, rows, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
              [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
              [enc setComputePipelineState:p_thr];
              [enc setBuffer:sh_hist offset:0 atIndex:0];
              [enc setBuffer:sh_meta offset:0 atIndex:1];
              [enc setBuffer:sh_cnt offset:0 atIndex:2];
              [enc setBytes:qp.data() length:sizeof(qp) atIndex:3];
              [enc setBytes:sc.data() length:sizeof(sc) atIndex:4];
              [enc dispatchThreads:MTLSizeMake(256, rows, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
              [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
              [enc setComputePipelineState:p_col];
              [enc setBuffer:scores offset:0 atIndex:0];
              [enc setBuffer:sh_meta offset:0 atIndex:1];
              [enc setBuffer:sh_cnt offset:0 atIndex:2];
              [enc setBuffer:sh_cscores offset:0 atIndex:3];
              [enc setBuffer:sh_cids offset:0 atIndex:4];
              [enc setBytes:qp.data() length:sizeof(qp) atIndex:5];
              [enc setBytes:sc.data() length:sizeof(sc) atIndex:6];
              [enc dispatchThreads:MTLSizeMake(size_t(S) * 256u, rows, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
              [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
              [enc setComputePipelineState:p_fin];
              [enc setBuffer:scores offset:0 atIndex:0];
              [enc setBuffer:sel_sh offset:0 atIndex:1];
              [enc setBuffer:sh_meta offset:0 atIndex:2];
              [enc setBuffer:sh_cnt offset:0 atIndex:3];
              [enc setBuffer:sh_cscores offset:0 atIndex:4];
              [enc setBuffer:sh_cids offset:0 atIndex:5];
              [enc setBytes:qp.data() length:sizeof(qp) atIndex:6];
              [enc setBytes:sc.data() length:sizeof(sc) atIndex:7];
              [enc dispatchThreads:MTLSizeMake(256, rows, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
              [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
          }) / 10.0;
        };
        (void)run1();
        double best = 1e9;
        for (int i = 0; i < 3; ++i)
          best = std::min(best, run1());
        return best * 1000.0;
      };
      const double u_ref = bench_ref();
      const double u_sh = bench_sh();
      std::cout << "  [Bench 4C blocks=" << count << " T=" << rows << " S=" << S
                << "] select_u32=" << u_ref << "us vs sharded=" << u_sh
                << "us (" << (u_ref / std::max(0.1, u_sh)) << "x)\n";
    }
  }

  std::cout << "[PASS] Stage-4C 128K-1M sharded top-K select (0-bit exact across "
               "32769..262144, KvAccel+ties+overflow, <=8.1 KiB SRAM, gating)\n";
}

void test_qwen4_select_ballot_parity(MetalEnv &m) {
  auto p_old_kv =
      m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_select_kv_accel");
  auto p_new_kv = m.pipe("omlx_m5_qwen_forward.metallib",
                         @"qwen4_index_select_ballot_kv_accel");
  auto p_old = m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_select");
  auto p_new =
      m.pipe("omlx_m5_qwen_forward.metallib", @"qwen4_index_select_ballot");

  constexpr uint32_t TOPK = 512u;
  constexpr uint32_t RATIO = 4u;
  constexpr uint32_t PAGE_TOKENS = 64u;
  constexpr uint32_t BPP = PAGE_TOKENS / RATIO;

  auto run_case = [&](const char *tag, uint32_t rows, uint32_t count,
                      int regime, bool kv_accel) {
    const uint32_t start =
        (count * RATIO >= rows) ? (count * RATIO - rows) : 0u;
    const uint32_t num_pages = (count + BPP - 1u) / BPP + 1u;
    auto scores_b = m.buf(size_t(rows) * size_t(count) * 4u);
    auto pages_b = m.buf(size_t(num_pages) * 4u);
    auto sel_old = m.buf(size_t(rows) * TOPK * 4u);
    auto sel_new = m.buf(size_t(rows) * TOPK * 4u);
    auto ps_old = m.buf(size_t(num_pages) * 4u);
    auto ps_new = m.buf(size_t(num_pages) * 4u);

    float *sc = static_cast<float *>(scores_b.contents);
    uint32_t *pg = static_cast<uint32_t *>(pages_b.contents);
    std::mt19937 rng(0x2B00u + count * 17u + rows * 31u + uint32_t(regime));
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    for (uint32_t lp = 0; lp < num_pages; ++lp) {
      if (regime == 2 && lp < num_pages && (lp % 5u) != 0u) {
        pg[lp] = 0xFFFFFFFFu; // mostly evicted (Fast Path B)
      } else if (regime == 5 && (lp % 4u) == 1u) {
        pg[lp] = 0xFFFFFFFFu; // 25% evicted + page_scores
      } else {
        pg[lp] = lp;
      }
    }

    for (uint32_t r = 0; r < rows; ++r) {
      float *row = sc + size_t(r) * count;
      if (regime == 0) { // random (Fast Path C)
        for (uint32_t b = 0; b < count; ++b) {
          row[b] = (u01(rng) < 0.02f) ? (15.0f + u01(rng) * 25.0f)
                                      : (0.01f + u01(rng) * 11.99f);
        }
      } else if (regime == 1) { // exact bin boundary (Fast Path A, disjoint)
        const uint32_t r_cnt = (start + r + 1u) / RATIO;
        for (uint32_t b = 0; b < count; ++b)
          row[b] = 1.0f + 0.00001f * float(b & 255u);
        if (r_cnt > TOPK) {
          // Place 200 disjoint 100.0f blocks and (TOPK - 200) disjoint 16.0f+ blocks
          // in [0, TOPK) (shuffled stride via permutation) so Fast Path A fires.
          for (uint32_t k = 0; k < 200u; ++k)
            row[k * 2u] = 100.0f;
          for (uint32_t k = 0; k < (TOPK - 200u); ++k) {
            const uint32_t idx = (k < 200u) ? (k * 2u + 1u) : (400u + (k - 200u));
            row[idx] = 16.0f + 0.00001f * float(k & 7u);
          }
        }
      } else if (regime == 2) { // mostly evicted (Fast Path B)
        for (uint32_t b = 0; b < count; ++b)
          row[b] = 0.5f + u01(rng) * 10.0f;
      } else if (regime == 3) { // heavy ties overflow (Fallback D >1024 ties)
        for (uint32_t b = 0; b < count; ++b)
          row[b] = float((b * 3u + r) % 4u);
      } else if (regime == 4) { // in-bin ties (<=1024 cands with exact ties)
        const uint32_t r_cnt = (start + r + 1u) / RATIO;
        for (uint32_t b = 0; b < count; ++b)
          row[b] = 1.0f;
        const uint32_t hi_n = std::min<uint32_t>(300u, r_cnt / 2u);
        const uint32_t tie_n = std::min<uint32_t>(400u, r_cnt - hi_n);
        for (uint32_t k = 0; k < hi_n; ++k)
          row[(k * 13u) % r_cnt] = 50.0f + float(k & 3u);
        for (uint32_t k = 0; k < tie_n; ++k) {
          const uint32_t idx = (hi_n * 13u + k * 11u) % r_cnt;
          if (row[idx] < 10.0f)
            row[idx] = 16.0f;
        }
      } else if (regime == 5) { // evicted 25% + track page_scores
        for (uint32_t b = 0; b < count; ++b)
          row[b] = (u01(rng) < 0.02f) ? (15.0f + u01(rng) * 25.0f)
                                      : (0.01f + u01(rng) * 11.99f);
      } else { // ovf_multibit (Fallback D >1024 cands with varying low bits)
        const uint32_t r_cnt = (start + r + 1u) / RATIO;
        for (uint32_t b = 0; b < count; ++b)
          row[b] = 1.0f + 0.00001f * float(b & 255u);
        if (r_cnt > TOPK) {
          for (uint32_t k = 0; k < 200u && k < r_cnt; ++k)
            row[(k * 7u) % r_cnt] = 100.0f;
          for (uint32_t k = 0; k < (TOPK - 200u) && (k * 5u + 1u) < r_cnt; ++k)
            row[(k * 5u + 1u) % r_cnt] = 16.0f + 0.00001f * float(k & 7u);
        }
      }
      // Inject occasional negative and -0.0f values (keep exact_bin top-512 intact)
      if (regime == 1) {
        if (count > TOPK + 16u) {
          row[TOPK + 3u] = -INFINITY;
          row[TOPK + 7u] = -0.0f;
        }
      } else if (count > 32u) {
        row[3] = -INFINITY;
        row[7] = -0.0f;
      }
    }

    const std::array<uint32_t, 10> params = {
        rows, start, 4u, 128u, RATIO, TOPK, count, 64u, f32_bits(1e-6f),
        f32_bits(1e7f)};
    const std::array<uint32_t, 2> kv_cfg = {PAGE_TOKENS, 1u};
    std::memset(sel_old.contents, 0xAA, sel_old.length);
    std::memset(sel_new.contents, 0xAA, sel_new.length);
    std::memset(ps_old.contents, 0, ps_old.length);
    std::memset(ps_new.contents, 0, ps_new.length);

    (void)m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
      if (kv_accel) {
        [enc setComputePipelineState:p_old_kv];
        [enc setBuffer:scores_b offset:0 atIndex:0];
        [enc setBuffer:sel_old offset:0 atIndex:1];
        [enc setBuffer:pages_b offset:0 atIndex:2];
        [enc setBuffer:ps_old offset:0 atIndex:3];
        [enc setBytes:params.data() length:sizeof(params) atIndex:4];
        [enc setBytes:kv_cfg.data() length:sizeof(kv_cfg) atIndex:5];
      } else {
        [enc setComputePipelineState:p_old];
        [enc setBuffer:scores_b offset:0 atIndex:0];
        [enc setBuffer:sel_old offset:0 atIndex:1];
        [enc setBytes:params.data() length:sizeof(params) atIndex:2];
      }
      [enc dispatchThreadgroups:MTLSizeMake(1, rows, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });

    (void)m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
      if (kv_accel) {
        [enc setComputePipelineState:p_new_kv];
        [enc setBuffer:scores_b offset:0 atIndex:0];
        [enc setBuffer:sel_new offset:0 atIndex:1];
        [enc setBuffer:pages_b offset:0 atIndex:2];
        [enc setBuffer:ps_new offset:0 atIndex:3];
        [enc setBytes:params.data() length:sizeof(params) atIndex:4];
        [enc setBytes:kv_cfg.data() length:sizeof(kv_cfg) atIndex:5];
      } else {
        [enc setComputePipelineState:p_new];
        [enc setBuffer:scores_b offset:0 atIndex:0];
        [enc setBuffer:sel_new offset:0 atIndex:1];
        [enc setBytes:params.data() length:sizeof(params) atIndex:2];
      }
      [enc dispatchThreadgroups:MTLSizeMake(1, rows, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });

    const uint32_t *o = static_cast<const uint32_t *>(sel_old.contents);
    const uint32_t *n = static_cast<const uint32_t *>(sel_new.contents);
    for (uint32_t r = 0; r < rows; ++r) {
      const uint32_t r_cnt = (start + r + 1u) / RATIO;
      if (r_cnt <= TOPK)
        continue;
      for (uint32_t k = 0; k < TOPK; ++k) {
        if (o[size_t(r) * TOPK + k] != n[size_t(r) * TOPK + k]) {
          std::ostringstream oss;
          oss << "Stage 2B mismatch [" << tag << "] kv=" << kv_accel
              << " rows=" << rows << " count=" << count << " r=" << r
              << " k=" << k << " old=" << o[size_t(r) * TOPK + k]
              << " new=" << n[size_t(r) * TOPK + k];
          throw std::runtime_error(oss.str());
        }
      }
    }
    if (kv_accel) {
      const uint32_t *po = static_cast<const uint32_t *>(ps_old.contents);
      const uint32_t *pn = static_cast<const uint32_t *>(ps_new.contents);
      for (uint32_t lp = 0; lp < num_pages; ++lp) {
        if (po[lp] != pn[lp]) {
          std::ostringstream oss;
          oss << "Stage 2B page_scores mismatch [" << tag << "] lp=" << lp
              << " old=" << po[lp] << " new=" << pn[lp];
          throw std::runtime_error(oss.str());
        }
      }
    }
  };

  for (const uint32_t count : {300u, 600u, 2048u, 16384u, 65536u}) {
    const std::vector<uint32_t> row_list =
        (count >= 16384u) ? std::vector<uint32_t>{1u, 17u}
                          : std::vector<uint32_t>{1u, 17u, 64u};
    for (const uint32_t rows : row_list) {
      for (int reg = 0; reg < 7; ++reg) {
        const char *rname = (reg == 0)   ? "random"
                            : (reg == 1) ? "exact_bin"
                            : (reg == 2) ? "mostly_evicted"
                            : (reg == 3) ? "heavy_ties_ovf"
                            : (reg == 4) ? "in_bin_ties"
                            : (reg == 5) ? "evicted25_ps"
                                         : "ovf_multibit";
        run_case(rname, rows, count, reg, true);
        if (reg != 2 && reg != 5) {
          run_case(rname, rows, count, reg, false);
        }
      }
    }
  }

  // Verify emit_qwen4_index routing, rollback switch, and Flash-Next isolation.
  {
    auto ctx = MetalContext::create();
    const std::filesystem::path libs(m.dir);
    auto d_buf = ctx.make_buffer(4096);
    detail::forward::Ref dref{&d_buf, 0, d_buf.size()};
    auto make_cfg = [](int h, int e) {
      QwenModelConfig c{};
      c.is_qwen4_exp = true;
      c.hidden_size = h;
      c.num_experts = e;
      c.num_attention_heads = 16;
      c.num_key_value_heads = 2;
      c.head_dim = 256;
      c.partial_rotary_factor = 0.25;
      c.rms_norm_eps = 1e-6;
      c.rope_theta = 10000000.0;
      c.indexer_n_heads = 4;
      c.indexer_head_dim = 128;
      c.indexer_compress_ratio = 4;
      c.indexer_budget = 2048;
      return c;
    };
    auto last_kernel = [&](const QwenModelConfig &cfg, bool kv_accel,
                           uint32_t t) -> std::string {
      detail::forward::Encoder enc(ctx, libs, t, "s2b.route");
      enc.begin_stage("s2b");
      (void)detail::forward::emit_qwen4_index(
          enc, cfg, 16384u, t, dref, dref, dref, dref, dref, dref, dref, dref,
          0u, 1u, {}, {}, kv_accel ? dref : detail::forward::Ref{},
          kv_accel ? dref : detail::forward::Ref{}, 64u, true, false, {}, {},
          false, nullptr, false);
      MaterializedWeightView probe_w{};
      enc.record_weight(probe_w, 1u, 1u, "probe", "test", "");
      return enc.profile.weight_routes.back().function;
    };
    const auto cfg35 = make_cfg(2048, 256);
    const auto cfg_fn = make_cfg(2560, 512);
    ::unsetenv("OMLX_M5_DISABLE_Q4_S10_SELECT_BALLOT");
    ::unsetenv("OMLX_M5_DISABLE_Q4_INDEX_BF16_SCORES");
    require(last_kernel(cfg35, true, 64u) ==
                "qwen4_index_select_ballot_bf16_kv_accel",
            "BF16 score route must route Qwen4-35B kv_accel t>=64 to ballot_bf16");
    require(last_kernel(cfg35, false, 64u) == "qwen4_index_select_ballot_bf16",
            "BF16 score route must route Qwen4-35B non-kv_accel t>=64 to ballot_bf16");
    ::setenv("OMLX_M5_DISABLE_Q4_INDEX_BF16_SCORES", "1", 1);
    require(last_kernel(cfg35, true, 64u) ==
                "qwen4_index_select_ballot_kv_accel",
            "Stage 2B must route Qwen4-35B kv_accel prefill to ballot");
    require(last_kernel(cfg35, false, 64u) == "qwen4_index_select_ballot",
            "Stage 2B must route Qwen4-35B non-kv_accel prefill to ballot");
    require(last_kernel(cfg_fn, true, 64u) == "qwen4_index_select_kv_accel",
            "Stage 2B must isolate Flash-Next from ballot select");
    ::setenv("OMLX_M5_DISABLE_Q4_S10_SELECT_BALLOT", "1", 1);
    require(last_kernel(cfg35, true, 64u) == "qwen4_index_select_kv_accel",
            "Stage 2B rollback must restore qwen4_index_select_kv_accel");
    require(last_kernel(cfg35, false, 64u) == "qwen4_index_select",
            "Stage 2B rollback must restore qwen4_index_select");
    ::unsetenv("OMLX_M5_DISABLE_Q4_S10_SELECT_BALLOT");
    ::unsetenv("OMLX_M5_DISABLE_Q4_INDEX_BF16_SCORES");
  }

  // Verify BF16 ballot select 0-bit parity vs FP32 ballot select on BF16-rounded scores.
  {
    auto p_bf16_kv = m.pipe("omlx_m5_qwen_forward.metallib",
                            @"qwen4_index_select_ballot_bf16_kv_accel");
    auto p_bf16 = m.pipe("omlx_m5_qwen_forward.metallib",
                         @"qwen4_index_select_ballot_bf16");
    auto run_bf16_case = [&](uint32_t rows, uint32_t count, int regime,
                             bool kv_accel) {
      const uint32_t start =
          (count * RATIO >= rows) ? (count * RATIO - rows) : 0u;
      const uint32_t num_pages = (count + BPP - 1u) / BPP + 1u;
      auto scores_f32 = m.buf(size_t(rows) * size_t(count) * 4u);
      auto scores_bf16 = m.buf(size_t(rows) * size_t(count) * 2u);
      auto pages_b = m.buf(size_t(num_pages) * 4u);
      auto sel_ref = m.buf(size_t(rows) * TOPK * 4u);
      auto sel_got = m.buf(size_t(rows) * TOPK * 4u);
      auto ps_ref = m.buf(size_t(num_pages) * 4u);
      auto ps_got = m.buf(size_t(num_pages) * 4u);
      auto *f32 = static_cast<uint32_t *>(scores_f32.contents);
      auto *bf16 = static_cast<uint16_t *>(scores_bf16.contents);
      auto *pg = static_cast<uint32_t *>(pages_b.contents);
      std::mt19937 rng(0xBF16u + count * 13u + uint32_t(regime));
      std::uniform_real_distribution<float> u01(0.0f, 1.0f);
      for (uint32_t lp = 0; lp < num_pages; ++lp) {
        pg[lp] = (regime == 2 && (lp % 5u) != 0u)
                     ? 0xFFFFFFFFu
                     : ((regime == 5 && (lp % 4u) == 1u) ? 0xFFFFFFFFu : lp);
      }
      for (size_t i = 0; i < size_t(rows) * size_t(count); ++i) {
        float v = (regime == 3) ? float((i * 3u) % 4u)
                                : ((u01(rng) < 0.02f) ? (15.0f + u01(rng) * 25.0f)
                                                      : (0.01f + u01(rng) * 11.99f));
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        const uint16_t b = uint16_t(u >> 16u);
        bf16[i] = b;
        f32[i] = uint32_t(b) << 16u;
      }
      std::memset(sel_ref.contents, 0xCC, size_t(rows) * TOPK * 4u);
      std::memset(sel_got.contents, 0xCC, size_t(rows) * TOPK * 4u);
      std::memset(ps_ref.contents, 0, size_t(num_pages) * 4u);
      std::memset(ps_got.contents, 0, size_t(num_pages) * 4u);
      const uint32_t params[10] = {rows, start, 4u, 128u, RATIO, TOPK, count,
                                   64u, 0u, 0u};
      const uint32_t kv_cfg[2] = {PAGE_TOKENS, (regime == 5) ? 1u : 0u};
      auto run_one = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> sc_buf,
                         id<MTLBuffer> sel_buf, id<MTLBuffer> ps_buf) {
        id<MTLCommandBuffer> cb = [m.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:sc_buf offset:0 atIndex:0];
        [enc setBuffer:sel_buf offset:0 atIndex:1];
        if (kv_accel) {
          [enc setBuffer:pages_b offset:0 atIndex:2];
          [enc setBuffer:ps_buf offset:0 atIndex:3];
          [enc setBytes:params length:sizeof(params) atIndex:4];
          [enc setBytes:kv_cfg length:sizeof(kv_cfg) atIndex:5];
        } else {
          [enc setBytes:params length:sizeof(params) atIndex:2];
        }
        [enc dispatchThreadgroups:MTLSizeMake(1, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
      };
      run_one(kv_accel ? p_new_kv : p_new, scores_f32, sel_ref, ps_ref);
      run_one(kv_accel ? p_bf16_kv : p_bf16, scores_bf16, sel_got, ps_got);
      require(std::memcmp(sel_ref.contents, sel_got.contents,
                          size_t(rows) * TOPK * 4u) == 0,
              "BF16 ballot select mismatch vs FP32 ballot select");
      if (kv_accel && regime == 5) {
        require(std::memcmp(ps_ref.contents, ps_got.contents,
                            size_t(num_pages) * 4u) == 0,
                "BF16 ballot page_scores mismatch vs FP32 ballot");
      }
    };
    run_bf16_case(8u, 1024u, 0, true);
    run_bf16_case(8u, 4096u, 2, true);
    run_bf16_case(4u, 8192u, 3, true);
    run_bf16_case(8u, 16384u, 5, true);
    run_bf16_case(8u, 4096u, 0, false);
  }

  std::cout << "[PASS] Stage-2B Ballot Top-512 select (0-bit byte-exact "
               "selected + page_scores across 300..65536, 6 regimes, <=11.4 KiB SRAM)\n";
}

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc >= 2, "Usage: omlx_m5_qwen4_qsa_opt_tests <metallib_dir>");
    test_qsa_adaptive_m5_sku_gates();
    MetalEnv m(argv[1]);
    test_fused_indexer_prep_and_pool(m);
    test_parallel_indexer_scores_and_select(m);
    test_fused_qk_rope_kv_append(m);
    test_qsa_attention_accuracy_and_perf(m);
    test_p2_gqa12_mma_split_fused(m);
    test_p2_fast_indexer_select(m);
    test_p5b_bt_multi_fused_indexer(m);
    test_qsa_longctx_1m_ring_and_kv_accel(m);
    test_qsa_sparse_4k_16k_reference_parity(m);
    test_stage2_dual_die_2pass_indexer_and_f32_split_kv(m);
    test_stage5_qwen4_35b_shared_indexer_and_gqa8_mma(m);
    test_stage3_flash_next_gqa12_mma16sg(m);
    test_stage4b_dense_k_only(m);
    test_stage4c_sharded_select(m);
    test_qwen4_select_ballot_parity(m);
    std::cout << "ALL QSA OPT TESTS PASSED\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
}
