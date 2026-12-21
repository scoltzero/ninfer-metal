#include <nlohmann/json.hpp>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using Json = nlohmann::json;

namespace {

struct QsaParamsHost {
  uint32_t rows;
  uint32_t start;
  uint32_t nh;
  uint32_t d;
  uint32_t ratio;
  uint32_t topk;
  uint32_t max_blocks;
  uint32_t rotary;
  float eps;
  float theta;
};
static_assert(sizeof(QsaParamsHost) == 40);

struct Uint2Host {
  uint32_t x;
  uint32_t y;
};
static_assert(sizeof(Uint2Host) == 8);

enum class ScoreDist {
  Random,
  HeavyTies,
  Evicted25Pct,
};

const char *dist_name(ScoreDist d) {
  switch (d) {
  case ScoreDist::Random:
    return "random";
  case ScoreDist::HeavyTies:
    return "heavy_ties";
  case ScoreDist::Evicted25Pct:
    return "evicted_25pct";
  }
  return "unknown";
}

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

uint32_t radix_key(uint32_t u) {
  return ((u & 0x80000000u) != 0u && (u & 0x7FFFFFFFu) != 0u)
             ? 0u
             : (u | 0x80000000u);
}

// Fast deterministic stateless PRNG per (row, col, seed) so CPU verification
// can reproduce any row without keeping a second 1 GiB copy in host RAM.
inline uint32_t splitmix32(uint32_t x) {
  x += 0x9E3779B9u;
  x = (x ^ (x >> 16u)) * 0x85EBCA6Bu;
  x = (x ^ (x >> 13u)) * 0xC2B2AE35u;
  return x ^ (x >> 16u);
}

inline float gen_score(uint32_t row, uint32_t col, ScoreDist dist) {
  const uint32_t h = splitmix32(row * 1664525u + col * 1013904223u +
                                (dist == ScoreDist::HeavyTies ? 0x55AAu : 0x1234u));
  const float u01 = float(h & 0xFFFFFFu) * (1.0f / 16777216.0f);
  if (dist == ScoreDist::HeavyTies) {
    const uint32_t bucket = (h >> 24u) % 10u;
    if (bucket < 8u) {
      return float(bucket); // 80% exact ties in {0..7}
    }
    return u01 * 0.5f; // 20% jitter in [0, 0.5)
  }
  // Random (also used for evicted_25pct; cold pages keep positive scores to
  // mirror real track_flag=1 prefill where pooled[] stays resident).
  if ((h >> 24u) < 5u) { // ~2% high spikes
    return 15.0f + u01 * 25.0f;
  }
  return 0.01f + u01 * 11.99f;
}

// Exact CPU reference matching qwen4_index_select_kv_accel:
// - Evicted pages masked to radix key 0u
// - Descending block-ID tie-breaking (skip first eq_skip ascending ties)
// - Strictly ascending block-ID output
std::vector<uint32_t> cpu_ref_select_kv_accel(uint32_t row, uint32_t count,
                                              uint32_t topk, uint32_t ratio,
                                              uint32_t page_tokens,
                                              const uint32_t *pages,
                                              ScoreDist dist) {
  std::vector<uint32_t> keys(count);
  for (uint32_t b = 0; b < count; ++b) {
    const uint32_t lp = (b * ratio) / page_tokens;
    if (pages[lp] == 0xFFFFFFFFu) {
      keys[b] = 0u;
    } else {
      keys[b] = radix_key(f32_bits(gen_score(row, b, dist)));
    }
  }
  uint32_t prefix = 0u;
  uint32_t remaining = topk;
  uint32_t total_eq = 0u;
  for (uint32_t pass = 0; pass < 4; ++pass) {
    const uint32_t shift = 24u - pass * 8u;
    std::array<uint32_t, 256> hist{};
    for (uint32_t b = 0; b < count; ++b) {
      if (pass == 0u || (keys[b] >> (shift + 8u)) == prefix) {
        hist[(keys[b] >> shift) & 255u]++;
      }
    }
    for (int d = 255; d >= 0; --d) {
      const uint32_t c = hist[size_t(d)];
      if (remaining <= c) {
        prefix = (prefix << 8u) | uint32_t(d);
        if (pass == 3u) {
          total_eq = c;
        }
        break;
      }
      remaining -= c;
    }
  }
  const uint32_t eq_skip = (total_eq > remaining) ? (total_eq - remaining) : 0u;
  std::vector<uint32_t> out;
  out.reserve(topk);
  uint32_t eq_seen = 0u;
  for (uint32_t b = 0; b < count; ++b) {
    if (keys[b] > prefix) {
      out.push_back(b);
    } else if (keys[b] == prefix) {
      if (eq_seen >= eq_skip) {
        out.push_back(b);
      }
      ++eq_seen;
    }
  }
  require(out.size() == topk,
          "CPU ref select produced " + std::to_string(out.size()) +
              " instead of " + std::to_string(topk));
  return out;
}

std::vector<uint32_t> parse_counts(std::string_view csv) {
  std::vector<uint32_t> out;
  size_t pos = 0;
  while (pos < csv.size()) {
    const size_t comma = csv.find(',', pos);
    const std::string tok(csv.substr(
        pos, comma == std::string_view::npos ? csv.size() - pos : comma - pos));
    if (!tok.empty()) {
      out.push_back(uint32_t(std::stoul(tok)));
    }
    if (comma == std::string_view::npos)
      break;
    pos = comma + 1;
  }
  return out;
}

void fill_scores_private(id<MTLCommandQueue> queue, id<MTLBuffer> staging,
                         id<MTLBuffer> scores_priv, uint32_t rows,
                         uint32_t count, uint32_t chunk_rows, ScoreDist dist) {
  const size_t row_bytes = size_t(count) * sizeof(float);
  for (uint32_t r0 = 0; r0 < rows; r0 += chunk_rows) {
    const uint32_t nr = std::min(chunk_rows, rows - r0);
    float *dst = static_cast<float *>(staging.contents);
    for (uint32_t rr = 0; rr < nr; ++rr) {
      const uint32_t r = r0 + rr;
      float *row_ptr = dst + size_t(rr) * count;
      for (uint32_t b = 0; b < count; ++b) {
        row_ptr[b] = gen_score(r, b, dist);
      }
    }
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
      [blit copyFromBuffer:staging
               sourceOffset:0
                   toBuffer:scores_priv
          destinationOffset:NSUInteger(r0) * row_bytes
                       size:NSUInteger(nr) * row_bytes];
      [blit endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      require(cb.status == MTLCommandBufferStatusCompleted,
              "Blit copy to private scores buffer failed");
    }
  }
}

void zero_buffer(id<MTLCommandQueue> queue, id<MTLBuffer> buf, size_t bytes) {
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit fillBuffer:buf range:NSMakeRange(0, bytes) value:0];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    require(cb.status == MTLCommandBufferStatusCompleted,
            "Blit fillBuffer zero failed");
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 2) {
      std::cerr << "usage: omlx_m5_qwen4_select_bench <metallib_dir> "
                   "[--rows N] [--counts C1,C2,...] [--warmups W] [--iters I] "
                   "[--track-page-scores 0|1] [--compare-ballot] [--smoke]\n";
      return 2;
    }
    const std::filesystem::path lib_dir(argv[1]);
    uint32_t rows = 4096u;
    std::vector<uint32_t> counts = {16384u, 32768u, 65536u};
    uint32_t topk = 512u;
    uint32_t ratio = 4u;
    uint32_t page_tokens = 64u;
    uint32_t warmups = 3u;
    uint32_t iters = 10u;
    uint32_t track_page_scores = 1u;
    bool compare_ballot = false;

    for (int i = 2; i < argc; ++i) {
      const std::string_view arg(argv[i]);
      auto next_arg = [&]() -> std::string_view {
        require(i + 1 < argc, "Missing value for " + std::string(arg));
        return std::string_view(argv[++i]);
      };
      if (arg == "--smoke") {
        rows = 64u;
        counts = {2048u, 8192u};
        warmups = 1u;
        iters = 2u;
      } else if (arg == "--compare-ballot") {
        compare_ballot = true;
      } else if (arg == "--rows") {
        rows = uint32_t(std::stoul(std::string(next_arg())));
      } else if (arg == "--counts") {
        counts = parse_counts(next_arg());
      } else if (arg == "--warmups") {
        warmups = uint32_t(std::stoul(std::string(next_arg())));
      } else if (arg == "--iters") {
        iters = uint32_t(std::stoul(std::string(next_arg())));
      } else if (arg == "--track-page-scores") {
        track_page_scores = uint32_t(std::stoul(std::string(next_arg())));
      } else {
        throw std::invalid_argument("Unknown arg: " + std::string(arg));
      }
    }
    require(!counts.empty() && rows > 0 && iters > 0, "Invalid benchmark args");

    uint32_t max_count = 0u;
    for (uint32_t c : counts) {
      require(c > topk, "count must exceed topk");
      max_count = std::max(max_count, c);
    }

    @autoreleasepool {
      id<MTLDevice> device = MTLCreateSystemDefaultDevice();
      require(device != nil, "Metal device unavailable");
      id<MTLCommandQueue> queue = [device newCommandQueue];
      require(queue != nil, "Metal command queue unavailable");

      NSError *err = nil;
      const std::string mpath =
          (lib_dir / "omlx_m5_qwen_forward.metallib").string();
      NSURL *url = [NSURL
          fileURLWithPath:[NSString stringWithUTF8String:mpath.c_str()]];
      id<MTLLibrary> lib = [device newLibraryWithURL:url error:&err];
      require(lib != nil, "Failed to load omlx_m5_qwen_forward.metallib");
      id<MTLFunction> fn =
          [lib newFunctionWithName:@"qwen4_index_select_kv_accel"];
      require(fn != nil, "Missing qwen4_index_select_kv_accel");
      id<MTLComputePipelineState> pso =
          [device newComputePipelineStateWithFunction:fn error:&err];
      require(pso != nil, "Failed to build PSO for qwen4_index_select_kv_accel");
      id<MTLComputePipelineState> pso_ballot = nil;
      if (compare_ballot) {
        id<MTLFunction> fn_b =
            [lib newFunctionWithName:@"qwen4_index_select_ballot_kv_accel"];
        require(fn_b != nil, "Missing qwen4_index_select_ballot_kv_accel");
        pso_ballot =
            [device newComputePipelineStateWithFunction:fn_b error:&err];
        require(pso_ballot != nil,
                "Failed to build PSO for qwen4_index_select_ballot_kv_accel");
      }

      const uint32_t blocks_per_page = page_tokens / ratio;
      const uint32_t max_pages = (max_count + blocks_per_page - 1u) / blocks_per_page + 1u;
      const uint32_t chunk_rows = std::min<uint32_t>(rows, 64u);

      const size_t scores_bytes = size_t(rows) * size_t(max_count) * sizeof(float);
      const size_t staging_bytes = size_t(chunk_rows) * size_t(max_count) * sizeof(float);
      id<MTLBuffer> scores_priv =
          [device newBufferWithLength:scores_bytes
                              options:MTLResourceStorageModePrivate];
      id<MTLBuffer> staging =
          [device newBufferWithLength:staging_bytes
                              options:MTLResourceStorageModeShared];
      id<MTLBuffer> selected_buf =
          [device newBufferWithLength:size_t(rows) * size_t(topk) * sizeof(uint32_t)
                              options:MTLResourceStorageModeShared];
      id<MTLBuffer> selected_ballot_buf =
          compare_ballot
              ? [device newBufferWithLength:size_t(rows) * size_t(topk) *
                                             sizeof(uint32_t)
                                     options:MTLResourceStorageModeShared]
              : nil;
      id<MTLBuffer> pages_buf =
          [device newBufferWithLength:size_t(max_pages) * sizeof(uint32_t)
                              options:MTLResourceStorageModeShared];
      id<MTLBuffer> page_scores_buf =
          [device newBufferWithLength:size_t(max_pages) * sizeof(uint32_t)
                              options:MTLResourceStorageModeShared];
      id<MTLBuffer> page_scores_ballot_buf =
          compare_ballot
              ? [device newBufferWithLength:size_t(max_pages) * sizeof(uint32_t)
                                     options:MTLResourceStorageModeShared]
              : nil;
      require(scores_priv && staging && selected_buf && pages_buf &&
                  page_scores_buf &&
                  (!compare_ballot ||
                   (selected_ballot_buf && page_scores_ballot_buf)),
              "Metal buffer allocation failed");

      Json results = Json::array();
      const std::array<ScoreDist, 3> dists = {
          ScoreDist::Random, ScoreDist::HeavyTies, ScoreDist::Evicted25Pct};

      for (uint32_t count : counts) {
        const uint32_t start =
            (count * ratio >= rows) ? (count * ratio - rows) : 0u;
        const uint32_t num_pages =
            (count + blocks_per_page - 1u) / blocks_per_page;
        const QsaParamsHost params{
            .rows = rows,
            .start = start,
            .nh = 4u,
            .d = 128u,
            .ratio = ratio,
            .topk = topk,
            .max_blocks = count,
            .rotary = 64u,
            .eps = 1e-6f,
            .theta = 10000000.0f,
        };
        const Uint2Host kv_cfg{page_tokens, track_page_scores};

        for (ScoreDist dist : dists) {
          uint32_t *pages_ptr = static_cast<uint32_t *>(pages_buf.contents);
          for (uint32_t lp = 0; lp < max_pages; ++lp) {
            if (dist == ScoreDist::Evicted25Pct && (lp % 4u) == 1u) {
              pages_ptr[lp] = 0xFFFFFFFFu;
            } else {
              pages_ptr[lp] = lp;
            }
          }

          fill_scores_private(queue, staging, scores_priv, rows, count,
                              chunk_rows, dist);

          auto dispatch_pso = [&](id<MTLComputePipelineState> p_cur,
                                  id<MTLBuffer> sel_out_buf,
                                  id<MTLBuffer> ps_out_buf) -> double {
            @autoreleasepool {
              id<MTLCommandBuffer> cb = [queue commandBuffer];
              id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
              [enc setComputePipelineState:p_cur];
              [enc setBuffer:scores_priv offset:0 atIndex:0];
              [enc setBuffer:sel_out_buf offset:0 atIndex:1];
              [enc setBuffer:pages_buf offset:0 atIndex:2];
              [enc setBuffer:ps_out_buf offset:0 atIndex:3];
              [enc setBytes:&params length:sizeof(params) atIndex:4];
              [enc setBytes:&kv_cfg length:sizeof(kv_cfg) atIndex:5];
              [enc dispatchThreadgroups:MTLSizeMake(1, rows, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
              [enc endEncoding];
              [cb commit];
              [cb waitUntilCompleted];
              require(cb.status == MTLCommandBufferStatusCompleted,
                      "select kernel dispatch failed");
              return (cb.GPUEndTime - cb.GPUStartTime) * 1e3; // ms
            }
          };
          auto dispatch_once = [&]() -> double {
            return dispatch_pso(pso, selected_buf, page_scores_buf);
          };

          // 1. Functional bit-exact verification against CPU reference.
          zero_buffer(queue, page_scores_buf,
                      size_t(num_pages) * sizeof(uint32_t));
          (void)dispatch_once();
          const uint32_t *sel_ptr =
              static_cast<const uint32_t *>(selected_buf.contents);
          const std::array<uint32_t, 3> check_rows = {0u, rows / 2u, rows - 1u};
          for (uint32_t r : check_rows) {
            const uint32_t r_cnt = (start + r + 1u) / ratio;
            if (r_cnt <= topk)
              continue;
            const auto ref = cpu_ref_select_kv_accel(
                r, r_cnt, topk, ratio, page_tokens, pages_ptr, dist);
            const uint32_t *got = sel_ptr + size_t(r) * topk;
            for (uint32_t k = 0; k < topk; ++k) {
              if (got[k] != ref[k]) {
                throw std::runtime_error(
                    std::string("Mismatch in ") + dist_name(dist) +
                    " count=" + std::to_string(count) +
                    " row=" + std::to_string(r) + " k=" + std::to_string(k) +
                    " got=" + std::to_string(got[k]) +
                    " exp=" + std::to_string(ref[k]));
              }
            }
          }
          bool evicted_page_scored = false;
          uint32_t nonzero_pages = 0u;
          if (track_page_scores != 0u) {
            const uint32_t *ps_ptr =
                static_cast<const uint32_t *>(page_scores_buf.contents);
            for (uint32_t lp = 0; lp < num_pages; ++lp) {
              if (ps_ptr[lp] != 0u) {
                ++nonzero_pages;
                if (dist == ScoreDist::Evicted25Pct && (lp % 4u) == 1u) {
                  evicted_page_scored = true;
                }
              }
            }
            require(nonzero_pages > 0u, "page_scores remained all zero");
            if (dist == ScoreDist::Evicted25Pct) {
              require(evicted_page_scored,
                      "evicted cold page was not scored in page_scores");
            }
          }

          // 2. Warmup + timed iterations (page_scores zeroed in separate CB).
          for (uint32_t w = 0; w < warmups; ++w) {
            if (track_page_scores != 0u) {
              zero_buffer(queue, page_scores_buf,
                          size_t(num_pages) * sizeof(uint32_t));
            }
            (void)dispatch_once();
          }
          std::vector<double> samples;
          samples.reserve(iters);
          for (uint32_t it = 0; it < iters; ++it) {
            if (track_page_scores != 0u) {
              zero_buffer(queue, page_scores_buf,
                          size_t(num_pages) * sizeof(uint32_t));
            }
            samples.push_back(dispatch_once());
          }
          std::sort(samples.begin(), samples.end());
          const double min_ms = samples.front();
          const double max_ms = samples.back();
          const double med_ms =
              (samples.size() % 2 == 1)
                  ? samples[samples.size() / 2]
                  : 0.5 * (samples[samples.size() / 2 - 1] +
                           samples[samples.size() / 2]);
          const double dram_bytes_5pass =
              double(rows) * double(count) * 4.0 * 5.0;
          const double eff_gbs_5pass =
              med_ms > 0.0 ? (dram_bytes_5pass / (med_ms * 1e-3)) / 1e9 : 0.0;

          Json row_json = {
              {"count", count},
              {"ctx_tokens", count * ratio},
              {"dist", dist_name(dist)},
              {"verified", true},
              {"evicted_page_scored", evicted_page_scored},
              {"nonzero_pages", nonzero_pages},
              {"min_ms", min_ms},
              {"median_ms", med_ms},
              {"max_ms", max_ms},
              {"select_10L_ms", med_ms * 10.0},
              {"eff_gbs_5pass_nom", eff_gbs_5pass},
              {"samples_ms", samples},
          };

          if (compare_ballot) {
            zero_buffer(queue, page_scores_ballot_buf,
                        size_t(num_pages) * sizeof(uint32_t));
            std::memset(selected_ballot_buf.contents, 0xCC,
                        size_t(rows) * size_t(topk) * sizeof(uint32_t));
            (void)dispatch_pso(pso_ballot, selected_ballot_buf,
                               page_scores_ballot_buf);
            const uint32_t *so =
                static_cast<const uint32_t *>(selected_buf.contents);
            const uint32_t *sb =
                static_cast<const uint32_t *>(selected_ballot_buf.contents);
            for (uint32_t r = 0; r < rows; ++r) {
              const uint32_t r_cnt = (start + r + 1u) / ratio;
              if (r_cnt <= topk)
                continue;
              for (uint32_t k = 0; k < topk; ++k) {
                if (so[size_t(r) * topk + k] != sb[size_t(r) * topk + k]) {
                  throw std::runtime_error(
                      std::string("Ballot byte mismatch in ") +
                      dist_name(dist) + " count=" + std::to_string(count) +
                      " row=" + std::to_string(r) + " k=" + std::to_string(k) +
                      " old=" + std::to_string(so[size_t(r) * topk + k]) +
                      " ballot=" + std::to_string(sb[size_t(r) * topk + k]));
                }
              }
            }
            if (track_page_scores != 0u) {
              const uint32_t *po =
                  static_cast<const uint32_t *>(page_scores_buf.contents);
              const uint32_t *pb =
                  static_cast<const uint32_t *>(page_scores_ballot_buf.contents);
              for (uint32_t lp = 0; lp < num_pages; ++lp) {
                require(po[lp] == pb[lp],
                        "Ballot page_scores mismatch lp=" + std::to_string(lp));
              }
            }
            for (uint32_t w = 0; w < warmups; ++w) {
              if (track_page_scores != 0u) {
                zero_buffer(queue, page_scores_ballot_buf,
                            size_t(num_pages) * sizeof(uint32_t));
              }
              (void)dispatch_pso(pso_ballot, selected_ballot_buf,
                                 page_scores_ballot_buf);
            }
            std::vector<double> bsamples;
            bsamples.reserve(iters);
            for (uint32_t it = 0; it < iters; ++it) {
              if (track_page_scores != 0u) {
                zero_buffer(queue, page_scores_ballot_buf,
                            size_t(num_pages) * sizeof(uint32_t));
              }
              bsamples.push_back(dispatch_pso(pso_ballot, selected_ballot_buf,
                                              page_scores_ballot_buf));
            }
            std::sort(bsamples.begin(), bsamples.end());
            const double bmed =
                (bsamples.size() % 2 == 1)
                    ? bsamples[bsamples.size() / 2]
                    : 0.5 * (bsamples[bsamples.size() / 2 - 1] +
                             bsamples[bsamples.size() / 2]);
            row_json["ballot_byte_exact"] = true;
            row_json["ballot_min_ms"] = bsamples.front();
            row_json["ballot_median_ms"] = bmed;
            row_json["ballot_max_ms"] = bsamples.back();
            row_json["ballot_10L_ms"] = bmed * 10.0;
            row_json["speedup_x"] = (bmed > 0.0) ? (med_ms / bmed) : 0.0;
            row_json["saved_10L_ms"] = (med_ms - bmed) * 10.0;
            row_json["ballot_samples_ms"] = bsamples;
          }
          results.push_back(std::move(row_json));
        }
      }

      Json report = {
          {"device", std::string(device.name.UTF8String)},
          {"kernel", "qwen4_index_select_kv_accel"},
          {"rows", rows},
          {"topk", topk},
          {"ratio", ratio},
          {"page_tokens", page_tokens},
          {"track_page_scores", track_page_scores},
          {"warmups", warmups},
          {"iters", iters},
          {"results", results},
      };
      std::cout << report.dump(2) << '\n';
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
