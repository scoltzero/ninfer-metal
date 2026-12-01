#include "omlx_m5/quantization.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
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
  for (uint32_t i = 0; i < count; ++i)
    keys[i] = f32_bits(scores[i]);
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
      const uint32_t start = pr.first, rows = pr.second;
      auto qk = m.buf(rows * (NH + 1) * D * 2);
      auto raw_ref = m.buf(MAX_CTX * D * 2), pool_ref = m.buf(MAX_BLOCKS * D * 2);
      auto q_out_ref = m.buf(rows * NH * D * 2);
      auto raw_new = m.buf(MAX_CTX * D * 2), pool_new = m.buf(MAX_BLOCKS * D * 2);
      auto raw_prep = m.buf(MAX_CTX * D * 2), pool_prep = m.buf(MAX_BLOCKS * D * 2);
      auto q_out_prep = m.buf(rows * NH * D * 2);

      // Seed prior raw tokens [0..start) identically in all buffers.
      for (uint32_t i = 0; i < start * D; ++i) {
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
      // Reference: 3 separate dispatches.
      m.run_timed(^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_app_ref];
        [enc setBuffer:qk offset:0 atIndex:0];
        [enc setBuffer:raw_ref offset:0 atIndex:1];
        [enc setBytes:params.data() length:sizeof(params) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(rows * D, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:use_yarn ? p_q_ref_y : p_q_ref];
        [enc setBuffer:qk offset:0 atIndex:0];
        [enc setBuffer:q_norm offset:0 atIndex:1];
        [enc setBuffer:q_out_ref offset:0 atIndex:2];
        if (use_yarn) {
          [enc setBuffer:yarn_buf offset:0 atIndex:3];
          [enc setBytes:params.data() length:sizeof(params) atIndex:4];
        } else {
          [enc setBytes:params.data() length:sizeof(params) atIndex:3];
        }
        [enc dispatchThreads:MTLSizeMake(32, rows * NH, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc setComputePipelineState:use_yarn ? p_p_ref_y : p_p_ref];
        [enc setBuffer:raw_ref offset:0 atIndex:0];
        [enc setBuffer:k_norm offset:0 atIndex:1];
        [enc setBuffer:pool_ref offset:0 atIndex:2];
        if (use_yarn) {
          [enc setBuffer:yarn_buf offset:0 atIndex:3];
          [enc setBytes:params.data() length:sizeof(params) atIndex:4];
        } else {
          [enc setBytes:params.data() length:sizeof(params) atIndex:3];
        }
        [enc dispatchThreads:MTLSizeMake(32, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      });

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

    auto raw_ref = m.buf(size_t(MAX_C) * D * 2);
    auto raw_f = m.buf(size_t(MAX_C) * D * 2);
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
    for (size_t i = 0; i < size_t(MAX_C) * D; ++i) {
      uint16_t v = float_to_bf16(dist(rng));
      static_cast<uint16_t *>(raw_ref.contents)[i] = v;
      static_cast<uint16_t *>(raw_f.contents)[i] = v;
    }
    for (size_t i = 0; i < (NH + 1) * D; ++i)
      static_cast<uint16_t *>(qk1.contents)[i] = float_to_bf16(dist(rng));

    for (bool use_yarn : {false, true}) {
      for (uint32_t pos : {2047u, 2051u, 4094u, 4095u, 8191u}) {
        std::memcpy(raw_f.contents, raw_ref.contents, size_t(pos + 1) * D * 2);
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
                            size_t(pos + 1) * D * 2) == 0,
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
        std::memcpy(raw_f.contents, raw_ref.contents, size_t(pos) * D * 2);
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
                            size_t(pos + 1) * D * 2) == 0,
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

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc >= 2, "Usage: omlx_m5_qwen4_qsa_opt_tests <metallib_dir>");
    MetalEnv m(argv[1]);
    test_fused_indexer_prep_and_pool(m);
    test_parallel_indexer_scores_and_select(m);
    test_fused_qk_rope_kv_append(m);
    test_qsa_attention_accuracy_and_perf(m);
    std::cout << "ALL QSA OPT TESTS PASSED\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
}
