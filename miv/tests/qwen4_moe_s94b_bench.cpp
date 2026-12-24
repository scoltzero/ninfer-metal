// Standalone diagnostic microbenchmark for Stage 9 Step 9-4b:
// routed_chained_m8_bt internal efficiency breakdown (cold-DRAM multi-layer pool).
#include "omlx_m5/metal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace omlx::m5;
using Json = nlohmann::json;

namespace {

constexpr std::uint32_t kMaxExperts = 64u;
constexpr std::uint32_t kH = 2048u;
constexpr std::uint32_t kF = 512u;
constexpr std::uint32_t kRows = 8u;
constexpr std::uint32_t kFlagsFwht = 4u;
constexpr std::uint32_t kFlagForceBm8 = 256u;
constexpr std::uint32_t kFlagDiagOut = 512u;
constexpr std::uint32_t kSyncBytes = 18432u;
constexpr std::uint32_t kSyncWords = kSyncBytes / 4u;
constexpr std::uint32_t kDiagWords = 4097u; // [64*32*2] + [1 takeover counter]

constexpr double kGuBytesPerExpert = 1179648.0;    // gate+up codes+ms (1.179648 MB)
constexpr double kDnBytesPerExpert = 589824.0;     // down codes+ms (0.589824 MB)
constexpr double kTotalBytesPerExpert = 1769472.0; // 1.769472 MB

struct S94bParams {
  std::uint32_t f;
  std::uint32_t h;
  std::uint32_t routed_padded_k;
  std::uint32_t shared_padded_k;
  std::uint32_t shared_tiled; // polls or calib iters
  std::uint32_t num_experts;  // max_tiles / S for exact_grid & slots
  std::uint32_t top_k;
  std::uint32_t flags;
  std::uint32_t rows;
};
static_assert(sizeof(S94bParams) == 36);

void require(bool ok, const std::string &msg) {
  if (!ok) {
    throw std::runtime_error("S94B-BENCH FAIL: " + msg);
  }
}

inline std::uint32_t det_hash(std::uint32_t a, std::uint32_t b) {
  std::uint32_t x = a * 0x9E3779B9u ^ (b + 0x85EBCA6Bu);
  x ^= x >> 16u;
  x *= 0x7FEB352Du;
  x ^= x >> 15u;
  x *= 0x846CA68Bu;
  x ^= x >> 16u;
  return x;
}

inline std::uint16_t float_to_bf16(float v) {
  std::uint32_t bits = 0u;
  std::memcpy(&bits, &v, 4u);
  const std::uint32_t lsb = (bits >> 16u) & 1u;
  bits += 0x7FFFu + lsb;
  return static_cast<std::uint16_t>(bits >> 16u);
}

inline double median_val(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const std::size_t n = v.size();
  return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

inline double pct_val(std::vector<std::uint32_t> &sorted, double p) {
  if (sorted.empty()) return 0.0;
  const double idx = p * double(sorted.size() - 1);
  const std::size_t lo = std::size_t(idx);
  const std::size_t hi = std::min(lo + 1, sorted.size() - 1);
  const double frac = idx - double(lo);
  return double(sorted[lo]) * (1.0 - frac) + double(sorted[hi]) * frac;
}

// Fill host vector for one colocated gate+up codes buffer:
// [E=64, tiles_f=32, groups=32, 1024 B] = 67,108,864 B (64 MiB)
// and colocated gate+up ms buffer:
// [E=64, groups=32, padded_f*2=1024 uints] = 8,388,608 B (8 MiB)
// and down codes:
// [E=64, tiles_h=128, groups=8, 512 B] = 33,554,432 B (32 MiB)
// and down ms:
// [E=64, groups=8, padded_h=2048 uints] = 4,194,304 B (4 MiB)
struct LayerBuffers {
  MetalBuffer gc;
  MetalBuffer gms;
  MetalBuffer dc;
  MetalBuffer dms;
  MetalBuffer sync;
  MetalBuffer mid_f32;
  MetalBuffer expert_out;
  MetalBuffer diag_out;
};

std::vector<std::uint32_t> make_codes_vec(std::size_t bytes, std::uint32_t seed) {
  std::vector<std::uint32_t> v(bytes / 4u);
  for (std::size_t i = 0; i < v.size(); ++i) {
    v[i] = det_hash(seed, std::uint32_t(i));
  }
  return v;
}

std::vector<std::uint32_t> make_ms_vec(std::size_t bytes, std::uint32_t seed, float scale) {
  const std::uint32_t scale_lo = std::uint32_t(float_to_bf16(scale));
  std::vector<std::uint32_t> v(bytes / 4u);
  for (std::size_t i = 0; i < v.size(); ++i) {
    const std::uint32_t h = det_hash(seed + 77u, std::uint32_t(i));
    const std::uint32_t u0 = 1u + (h & 3u);
    const std::uint32_t u1 = 1u + ((h >> 2u) & 3u);
    const std::uint32_t u2 = 1u + ((h >> 4u) & 3u);
    const std::uint32_t u3 = 1u + ((h >> 6u) & 3u);
    const std::uint32_t hi16 = u0 | (u1 << 4u) | (u2 << 8u) | (u3 << 12u);
    v[i] = scale_lo | (hi16 << 16u);
  }
  return v;
}

std::vector<std::uint32_t> make_cnt_pattern(std::uint32_t U, const std::string &dist,
                                            std::uint32_t seed) {
  std::vector<std::uint32_t> cnt;
  cnt.reserve(U);
  if (dist == "all_cnt1") {
    cnt.assign(U, 1u);
  } else if (dist == "all_cnt2") {
    cnt.assign(U, 2u);
  } else if (dist == "all_cnt3") {
    cnt.assign(U, 3u);
  } else if (dist == "all_cnt6") {
    cnt.assign(U, 6u);
  } else if (dist == "all_cnt8") {
    cnt.assign(U, 8u);
  } else if (dist == "real_w2") {
    if (U == 8u) {
      // 5x1 + 2x2 + 1x5 = 14 (62.5 / 25.0 / 12.5%)
      cnt = {1, 1, 1, 1, 1, 2, 2, 5};
    } else if (U == 16u) {
      // 9x1 + 4x2 + 3x6 = 35 (56.3 / 25.0 / 18.8%)
      cnt = {1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 6, 6, 6};
    } else if (U == 29u) {
      // 17x1 + 6x2 + 5x6 + 1x5 = 64 (58.6 / 20.7 / 20.7%, exact sum=64)
      for (int i = 0; i < 17; ++i) cnt.push_back(1u);
      for (int i = 0; i < 6; ++i) cnt.push_back(2u);
      for (int i = 0; i < 5; ++i) cnt.push_back(6u);
      cnt.push_back(5u);
    } else if (U == 40u) {
      // 24x1 + 8x2 + 8x3 = 64 (60.0 / 20.0 / 20.0%, exact sum=64)
      for (int i = 0; i < 24; ++i) cnt.push_back(1u);
      for (int i = 0; i < 8; ++i) cnt.push_back(2u);
      for (int i = 0; i < 8; ++i) cnt.push_back(3u);
    } else if (U == 57u) {
      // ratio-matched timing-only: 33x1 + 13x2 + 11x3 = 92 (57.9 / 22.8 / 19.3%)
      for (int i = 0; i < 33; ++i) cnt.push_back(1u);
      for (int i = 0; i < 13; ++i) cnt.push_back(2u);
      for (int i = 0; i < 11; ++i) cnt.push_back(3u);
    } else {
      throw std::runtime_error("Unsupported U for real_w2: " + std::to_string(U));
    }
  } else if (dist == "real_w2_sum64") {
    require(U == 57u, "real_w2_sum64 only defined for U=57");
    // Physically valid M=8, K=8 routing sum=64: 51x1 + 5x2 + 1x3 = 64
    for (int i = 0; i < 51; ++i) cnt.push_back(1u);
    for (int i = 0; i < 5; ++i) cnt.push_back(2u);
    cnt.push_back(3u);
  } else {
    throw std::runtime_error("Unknown dist: " + dist);
  }
  require(cnt.size() == U, "cnt size mismatch");
  // Deterministic Fisher-Yates shuffle to interleave cnt=1/2/3+ like ascending exp_id order.
  for (std::uint32_t i = U - 1u; i > 0u; --i) {
    const std::uint32_t j = det_hash(seed + i * 17u, U) % (i + 1u);
    std::swap(cnt[i], cnt[j]);
  }
  return cnt;
}

bool build_sync_buf(std::uint32_t U, const std::string &dist, std::uint32_t seed,
                    std::vector<std::uint32_t> &out_sync) {
  out_sync.assign(kSyncWords, 0u);
  const auto cnt = make_cnt_pattern(U, dist, seed);
  std::uint32_t sum_cnt = 0u;
  for (auto c : cnt) sum_cnt += c;
  const bool disjoint = (sum_cnt <= 64u);

  out_sync[0] = U;
  // Populate sync_buf[132..195] with 64 valid (r<<3)|sl entries such that any contiguous
  // window of <= 8 entries has distinct rows r = 0..7.
  for (std::uint32_t i = 0u; i < 64u; ++i) {
    const std::uint32_t r = i & 7u;
    const std::uint32_t sl = i >> 3u;
    out_sync[132u + i] = (r << 3u) | sl;
  }

  std::uint32_t cursor = 0u;
  for (std::uint32_t y = 0u; y < U; ++y) {
    const std::uint32_t c = cnt[y];
    const std::uint32_t exp_id = y; // distinct experts 0..U-1 inside each layer's 64-expert pool
    std::uint32_t first_row = 0u;
    if (disjoint) {
      first_row = cursor;
      cursor += c;
    } else {
      const std::uint32_t max_start = (c < 64u) ? (64u - c) : 1u;
      first_row = cursor % max_start;
      cursor += c;
    }
    require(132u + first_row + c <= 196u, "sync_buf[132..195] bounds exceeded");
    out_sync[4u + y] = (exp_id & 0xFFu) | ((first_row & 0xFFu) << 8u) | ((c & 0xFFu) << 16u);
  }
  return disjoint;
}

void write_params(MetalParameterTable &tbl, const S94bParams &p) {
  std::array<std::byte, 256> buf{};
  std::memcpy(buf.data(), &p, sizeof(p));
  tbl.write("p", buf);
}

struct BenchRunner {
  MetalContext &ctx;
  std::vector<LayerBuffers> &layers;
  MetalBuffer &norm;
  MetalBuffer &route_scores;
  MetalBuffer &sink;
  MetalParameterTable &params;
  MetalIcbProfile reset_prof;
  std::uint32_t warmups;
  std::uint32_t iters;

  // Keep plans alive only for duration of each run helper
  std::unique_ptr<MetalCommandPlan> reset_plan;

  static BenchRunner create(MetalContext &ctx,
                            std::vector<LayerBuffers> &layers,
                            MetalBuffer &norm,
                            MetalBuffer &route_scores,
                            MetalBuffer &sink,
                            MetalParameterTable &params,
                            std::uint32_t warmups,
                            std::uint32_t iters) {
    std::vector<MetalDispatchDescriptor> ds;
    std::vector<MetalBufferBinding> binds;
    std::vector<MetalCommandRangeDescriptor> rs;
    const std::uint32_t nl = std::uint32_t(layers.size());
    for (std::uint32_t l = 0; l < nl; ++l) {
      binds.push_back({l, &layers[l].sync, 0});
      ds.push_back({
          .pipeline_key = "s94b.reset_sync",
          .kind = MetalDispatchKind::threads,
          .barrier_before = false,
          .grid = {.width = 256u, .height = 1u, .depth = 1u},
          .threads_per_threadgroup = {.width = 256u, .height = 1u, .depth = 1u},
          .resources = {{0u, l, kSyncBytes}},
          .dynamic_arguments = {},
      });
    }
    rs.push_back({"full", 0u, nl});
    auto rplan = std::make_unique<MetalCommandPlan>(ctx.prepare_command_plan({
        .key = "s94b.reset_sync.plan",
        .icb_qualified = true,
        .dispatches = std::move(ds),
        .ranges = std::move(rs),
    }));
    auto rprof = ctx.prepare_icb_profile(
        rplan->key(), {.plan = rplan.get(), .bindings = binds, .parameters = nullptr});
    return BenchRunner{ctx, layers, norm, route_scores, sink, params,
                       std::move(rprof), warmups, iters, std::move(rplan)};
  }

  void run_reset() {
    (void)ctx.replay_icb(reset_prof);
  }

  void upload_sync_all(std::uint32_t U, const std::string &dist, std::uint32_t seed_base,
                       bool &all_disjoint_out) {
    std::vector<std::uint32_t> h_sync;
    all_disjoint_out = true;
    for (std::uint32_t l = 0; l < layers.size(); ++l) {
      const bool dj = build_sync_buf(U, dist, seed_base + l * 1009u, h_sync);
      all_disjoint_out &= dj;
      layers[l].sync.write(std::as_bytes(std::span(h_sync)), 0);
    }
  }

  void zero_outputs_l0() {
    layers[0].expert_out.zero();
    layers[0].mid_f32.zero();
  }

  void zero_diag_all() {
    for (auto &lb : layers) {
      lb.diag_out.zero();
    }
  }

  double time_profile(MetalIcbProfile &prof, bool needs_reset) {
    for (std::uint32_t w = 0; w < warmups; ++w) {
      if (needs_reset) run_reset();
      (void)ctx.replay_icb(prof);
    }
    std::vector<double> us_per_layer;
    us_per_layer.reserve(iters);
    const double inv_l = 1000.0 / double(layers.size());
    for (std::uint32_t i = 0; i < iters; ++i) {
      if (needs_reset) run_reset();
      const double gpu_ms = ctx.replay_icb(prof).timing.gpu_ms;
      us_per_layer.push_back(gpu_ms * inv_l);
    }
    return median_val(us_per_layer);
  }

  double run_chained(const std::string &tag, const std::string &pipe_key,
                     std::uint32_t grid_tgs, const S94bParams &p,
                     bool with_diag_buf, bool needs_reset, bool single_shot_only = false) {
    write_params(params, p);
    const std::uint32_t nl = std::uint32_t(layers.size());
    std::vector<MetalBufferBinding> binds;
    binds.push_back({0u, &norm, 0});
    binds.push_back({1u, &route_scores, 0});
    std::vector<MetalDispatchDescriptor> ds;
    ds.reserve(nl);
    for (std::uint32_t l = 0; l < nl; ++l) {
      const std::uint32_t base = 2u + l * (with_diag_buf ? 8u : 7u);
      binds.push_back({base + 0u, &layers[l].gc, 0});
      binds.push_back({base + 1u, &layers[l].gms, 0});
      binds.push_back({base + 2u, &layers[l].dc, 0});
      binds.push_back({base + 3u, &layers[l].dms, 0});
      binds.push_back({base + 4u, &layers[l].mid_f32, 0});
      binds.push_back({base + 5u, &layers[l].expert_out, 0});
      binds.push_back({base + 6u, &layers[l].sync, 0});
      std::vector<MetalResourceArgument> res = {
          {0u, 0u, norm.size()},
          {1u, 1u, route_scores.size()},
          {2u, base + 0u, layers[l].gc.size()},
          {3u, base + 1u, layers[l].gms.size()},
          {4u, base + 2u, layers[l].dc.size()},
          {5u, base + 3u, layers[l].dms.size()},
          {6u, base + 4u, layers[l].mid_f32.size()},
          {7u, base + 5u, layers[l].expert_out.size()},
          {8u, base + 6u, kSyncBytes},
      };
      if (with_diag_buf) {
        binds.push_back({base + 7u, &layers[l].diag_out, 0});
        res.push_back({10u, base + 7u, layers[l].diag_out.size()});
      }
      ds.push_back({
          .pipeline_key = pipe_key,
          .kind = MetalDispatchKind::threads,
          .barrier_before = (l != 0u),
          .grid = {.width = std::uint64_t(grid_tgs) * 256ULL, .height = 1u, .depth = 1u},
          .threads_per_threadgroup = {.width = 256u, .height = 1u, .depth = 1u},
          .resources = std::move(res),
          .dynamic_arguments = {{9u, 0u, sizeof(S94bParams)}},
      });
    }
    auto plan = ctx.prepare_command_plan({
        .key = "s94b.ch." + tag,
        .icb_qualified = true,
        .dispatches = std::move(ds),
        .ranges = {{"full", 0u, nl}},
    });
    auto prof = ctx.prepare_icb_profile(
        plan.key(), {.plan = &plan, .bindings = binds, .parameters = &params});
    if (single_shot_only) {
      if (needs_reset) run_reset();
      return ctx.replay_icb(prof).timing.gpu_ms * (1000.0 / double(nl));
    }
    return time_profile(prof, needs_reset);
  }

  double run_gu_only(const std::string &tag, std::uint32_t grid_tgs, const S94bParams &p) {
    write_params(params, p);
    const std::uint32_t nl = std::uint32_t(layers.size());
    std::vector<MetalBufferBinding> binds;
    binds.push_back({0u, &norm, 0});
    std::vector<MetalDispatchDescriptor> ds;
    ds.reserve(nl);
    for (std::uint32_t l = 0; l < nl; ++l) {
      const std::uint32_t base = 1u + l * 4u;
      binds.push_back({base + 0u, &layers[l].gc, 0});
      binds.push_back({base + 1u, &layers[l].gms, 0});
      binds.push_back({base + 2u, &layers[l].mid_f32, 0});
      binds.push_back({base + 3u, &layers[l].sync, 0});
      ds.push_back({
          .pipeline_key = "s94b.gu_only",
          .kind = MetalDispatchKind::threads,
          .barrier_before = (l != 0u),
          .grid = {.width = std::uint64_t(grid_tgs) * 256ULL, .height = 1u, .depth = 1u},
          .threads_per_threadgroup = {.width = 256u, .height = 1u, .depth = 1u},
          .resources = {
              {0u, 0u, norm.size()},
              {1u, base + 0u, layers[l].gc.size()},
              {2u, base + 1u, layers[l].gms.size()},
              {3u, base + 2u, layers[l].mid_f32.size()},
              {4u, base + 3u, kSyncBytes},
          },
          .dynamic_arguments = {{5u, 0u, sizeof(S94bParams)}},
      });
    }
    auto plan = ctx.prepare_command_plan({
        .key = "s94b.gu." + tag,
        .icb_qualified = true,
        .dispatches = std::move(ds),
        .ranges = {{"full", 0u, nl}},
    });
    auto prof = ctx.prepare_icb_profile(
        plan.key(), {.plan = &plan, .bindings = binds, .parameters = &params});
    return time_profile(prof, false);
  }

  double run_dn_only(const std::string &tag, std::uint32_t grid_tgs, const S94bParams &p) {
    write_params(params, p);
    const std::uint32_t nl = std::uint32_t(layers.size());
    std::vector<MetalBufferBinding> binds;
    binds.push_back({0u, &route_scores, 0});
    std::vector<MetalDispatchDescriptor> ds;
    ds.reserve(nl);
    for (std::uint32_t l = 0; l < nl; ++l) {
      const std::uint32_t base = 1u + l * 5u;
      binds.push_back({base + 0u, &layers[l].dc, 0});
      binds.push_back({base + 1u, &layers[l].dms, 0});
      binds.push_back({base + 2u, &layers[l].mid_f32, 0});
      binds.push_back({base + 3u, &layers[l].expert_out, 0});
      binds.push_back({base + 4u, &layers[l].sync, 0});
      ds.push_back({
          .pipeline_key = "s94b.dn_only",
          .kind = MetalDispatchKind::threads,
          .barrier_before = (l != 0u),
          .grid = {.width = std::uint64_t(grid_tgs) * 256ULL, .height = 1u, .depth = 1u},
          .threads_per_threadgroup = {.width = 256u, .height = 1u, .depth = 1u},
          .resources = {
              {0u, 0u, route_scores.size()},
              {1u, base + 0u, layers[l].dc.size()},
              {2u, base + 1u, layers[l].dms.size()},
              {3u, base + 2u, layers[l].mid_f32.size()},
              {4u, base + 3u, layers[l].expert_out.size()},
              {5u, base + 4u, kSyncBytes},
          },
          .dynamic_arguments = {{6u, 0u, sizeof(S94bParams)}},
      });
    }
    auto plan = ctx.prepare_command_plan({
        .key = "s94b.dn." + tag,
        .icb_qualified = true,
        .dispatches = std::move(ds),
        .ranges = {{"full", 0u, nl}},
    });
    auto prof = ctx.prepare_icb_profile(
        plan.key(), {.plan = &plan, .bindings = binds, .parameters = &params});
    return time_profile(prof, false);
  }

  Json summarize_diag(std::uint32_t U, double ns_per_poll) {
    std::vector<std::uint32_t> all_polls;
    all_polls.reserve(layers.size() * U * 32u);
    std::array<std::uint64_t, 4> outcomes{0, 0, 0, 0};
    std::uint64_t total_takeovers = 0;
    double sum_polls = 0.0;
    for (std::uint32_t l = 0; l < layers.size(); ++l) {
      const auto raw = layers[l].diag_out.read(0, std::uint64_t(kDiagWords) * 4ULL);
      std::vector<std::uint32_t> d(kDiagWords);
      std::memcpy(d.data(), raw.data(), raw.size());
      total_takeovers += d[4096];
      for (std::uint32_t y = 0; y < U; ++y) {
        for (std::uint32_t dx = 0; dx < 32u; ++dx) {
          const std::uint32_t poll = d[(y * 32u + dx) * 2u + 0u];
          const std::uint32_t outc = d[(y * 32u + dx) * 2u + 1u];
          all_polls.push_back(poll);
          sum_polls += double(poll);
          if (outc < 4u) outcomes[outc]++;
        }
      }
    }
    std::sort(all_polls.begin(), all_polls.end());
    const double n = double(all_polls.size());
    const double mean_p = n > 0 ? sum_polls / n : 0.0;
    const double p50_p = pct_val(all_polls, 0.50);
    const double p90_p = pct_val(all_polls, 0.90);
    const double p99_p = pct_val(all_polls, 0.99);
    const double max_p = all_polls.empty() ? 0.0 : double(all_polls.back());
    return Json{
        {"samples", all_polls.size()},
        {"mean_polls", mean_p},
        {"p50_polls", p50_p},
        {"p90_polls", p90_p},
        {"p99_polls", p99_p},
        {"max_polls", max_p},
        {"mean_wait_us", mean_p * ns_per_poll * 1e-3},
        {"p99_wait_us", p99_p * ns_per_poll * 1e-3},
        {"instant_ready_pct", n > 0 ? 100.0 * double(outcomes[0]) / n : 0.0},
        {"spun_ready_pct", n > 0 ? 100.0 * double(outcomes[1]) / n : 0.0},
        {"exch_win_pct", n > 0 ? 100.0 * double(outcomes[2]) / n : 0.0},
        {"gu_takeover_pct", n > 0 ? 100.0 * double(total_takeovers) / n : 0.0},
        {"gu_takeover_count", total_takeovers},
        {"timeout_outcome3_count", outcomes[3]},
    };
  }
};

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 2) {
      throw std::invalid_argument(
          "usage: omlx_m5_qwen4_moe_s94b_bench <metallib_dir> [--layers N] [--iters N] [--warmups N] [--quick] [--json-out <path>]");
    }
    const std::filesystem::path libs = argv[1];
    std::uint32_t n_layers = 20u;
    std::uint32_t iters = 11u;
    std::uint32_t warmups = 3u;
    bool quick = false;
    std::string json_out;
    for (int i = 2; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--quick") {
        quick = true;
      } else if (a == "--layers" && i + 1 < argc) {
        n_layers = std::uint32_t(std::stoul(argv[++i]));
      } else if (a == "--iters" && i + 1 < argc) {
        iters = std::uint32_t(std::stoul(argv[++i]));
      } else if (a == "--warmups" && i + 1 < argc) {
        warmups = std::uint32_t(std::stoul(argv[++i]));
      } else if (a == "--json-out" && i + 1 < argc) {
        json_out = argv[++i];
      } else {
        throw std::invalid_argument("unknown arg: " + a);
      }
    }
    if (quick) {
      n_layers = 2u;
      iters = 3u;
      warmups = 1u;
    }

    auto ctx = MetalContext::create();
    ctx.register_library({.key = "moe_nax", .path = (libs / "omlx_m5_moe_nax.metallib").string()});
    ctx.register_library({.key = "s94b_diag", .path = (libs / "omlx_m5_qwen4_moe_s94b_diag.metallib").string()});

    auto reg = [&](const char *key, const char *lib, const char *fn) {
      auto info = ctx.warmup_pipeline({
          .key = key,
          .library_key = lib,
          .function_name = fn,
          .variant = "icb",
          .support_indirect_command_buffers = true,
      });
      require(info.indirect_command_buffers_enabled, std::string(fn) + " not ICB-enabled");
    };
    reg("s94b.prod", "moe_nax", "omlx_m5_moe9_mivfp4_gauss_q4_routed_chained_m8_bt");
    reg("s94b.gu_only", "s94b_diag", "omlx_m5_s94b_gu_only_m8");
    reg("s94b.dn_only", "s94b_diag", "omlx_m5_s94b_dn_only_m8");
    reg("s94b.exact_grid", "s94b_diag", "omlx_m5_s94b_routed_chained_m8_exact_grid");
    reg("s94b.spin_prof", "s94b_diag", "omlx_m5_s94b_routed_chained_m8_spin_prof");
    reg("s94b.slots", "s94b_diag", "omlx_m5_s94b_routed_chained_m8_slots");
    reg("s94b.poll_calib", "s94b_diag", "omlx_m5_s94b_poll_calib");
    reg("s94b.reset_sync", "s94b_diag", "omlx_m5_s94b_reset_sync");

    constexpr std::size_t kGcBytes = std::size_t(kMaxExperts) * 32u * 32u * 1024u; // 64 MiB
    constexpr std::size_t kGmsBytes = std::size_t(kMaxExperts) * 32u * 1024u * 4u; // 8 MiB
    constexpr std::size_t kDcBytes = std::size_t(kMaxExperts) * 128u * 8u * 512u;  // 32 MiB
    constexpr std::size_t kDmsBytes = std::size_t(kMaxExperts) * 8u * 2048u * 4u;  // 4 MiB
    constexpr std::size_t kMidBytes = 72u * kF * 4u;
    constexpr std::size_t kOutBytes = 64u * kH * 2u;
    constexpr std::size_t kDiagBytes = std::size_t(kDiagWords) * 4u;

    std::cerr << "[s94b] device=" << ctx.capabilities().device_name
              << " layers=" << n_layers
              << " pool_GB=" << std::fixed << std::setprecision(3)
              << (double(n_layers) * double(kGcBytes + kGmsBytes + kDcBytes + kDmsBytes) / 1e9)
              << " iters=" << iters << " warmups=" << warmups << "\n";

    // Build 1 template set of codes/ms and clone per layer (varying scale/codes slightly for layer 0 parity)
    auto tmpl_gc = make_codes_vec(kGcBytes, 1101u);
    auto tmpl_gms = make_ms_vec(kGmsBytes, 2202u, 0.015f);
    auto tmpl_dc = make_codes_vec(kDcBytes, 3303u);
    auto tmpl_dms = make_ms_vec(kDmsBytes, 4404u, 0.015f);

    std::vector<LayerBuffers> layers;
    layers.reserve(n_layers);
    for (std::uint32_t l = 0; l < n_layers; ++l) {
      LayerBuffers lb{
          .gc = ctx.upload(std::as_bytes(std::span(tmpl_gc))),
          .gms = ctx.upload(std::as_bytes(std::span(tmpl_gms))),
          .dc = ctx.upload(std::as_bytes(std::span(tmpl_dc))),
          .dms = ctx.upload(std::as_bytes(std::span(tmpl_dms))),
          .sync = ctx.make_buffer(kSyncBytes),
          .mid_f32 = ctx.make_buffer(kMidBytes),
          .expert_out = ctx.make_buffer(kOutBytes),
          .diag_out = ctx.make_buffer(kDiagBytes),
      };
      lb.sync.zero();
      lb.mid_f32.zero();
      lb.expert_out.zero();
      lb.diag_out.zero();
      layers.push_back(std::move(lb));
    }
    // Free host template vectors immediately
    tmpl_gc.clear(); tmpl_gc.shrink_to_fit();
    tmpl_gms.clear(); tmpl_gms.shrink_to_fit();
    tmpl_dc.clear(); tmpl_dc.shrink_to_fit();
    tmpl_dms.clear(); tmpl_dms.shrink_to_fit();

    std::vector<std::uint16_t> h_norm(std::size_t(kRows) * kH);
    for (std::size_t i = 0; i < h_norm.size(); ++i) {
      const float v = float(int(det_hash(5505u, std::uint32_t(i)) % 2001u) - 1000) * 0.002f;
      h_norm[i] = float_to_bf16(v);
    }
    std::vector<std::uint16_t> h_scores(64u);
    for (std::uint32_t i = 0; i < 64u; ++i) {
      h_scores[i] = float_to_bf16(0.08f + float(i & 7u) * 0.02f);
    }
    auto norm_buf = ctx.upload(std::as_bytes(std::span(h_norm)));
    auto score_buf = ctx.upload(std::as_bytes(std::span(h_scores)));
    auto sink_buf = ctx.make_buffer(160u * 4u);
    sink_buf.zero();

    auto params = ctx.make_parameter_table({
        .key = "s94b.params",
        .byte_size = 256u,
        .fields = {{.key = "p", .offset = 0u, .size = 256u, .alignment = 16u}},
    });

    auto runner = BenchRunner::create(ctx, layers, norm_buf, score_buf, sink_buf, params, warmups, iters);
    auto make_p = [](std::uint32_t polls, std::uint32_t num_exp_or_s, std::uint32_t flags) -> S94bParams {
      return S94bParams{kF, kH, kH, kF, polls, num_exp_or_s, 8u, flags, kRows};
    };

    Json report;
    report["schema"] = "qwen4-moe-s94b-diag-v1";
    report["device"] = ctx.capabilities().device_name;
    report["layers"] = n_layers;
    report["pool_bytes"] = double(n_layers) * double(kGcBytes + kGmsBytes + kDcBytes + kDmsBytes);
    report["iters"] = iters;
    report["warmups"] = warmups;

    // Poll latency calibration (OLS slope over N in {512, 4096, 16384})
    double ns_per_poll = 0.0;
    {
      layers[0].sync.zero();
      const std::array<std::uint32_t, 3> ns{512u, 4096u, 16384u};
      std::vector<double> xs, ys;
      Json calib_rows = Json::array();
      for (std::uint32_t n_it : ns) {
        write_params(params, make_p(n_it, 256u, kFlagsFwht));
        auto plan = ctx.prepare_command_plan({
            .key = "s94b.pcal." + std::to_string(n_it),
            .icb_qualified = true,
            .dispatches = {{
                .pipeline_key = "s94b.poll_calib",
                .kind = MetalDispatchKind::threads,
                .barrier_before = false,
                .grid = {.width = 160ULL * 256ULL, .height = 1u, .depth = 1u},
                .threads_per_threadgroup = {.width = 256u, .height = 1u, .depth = 1u},
                .resources = {{0u, 0u, kSyncBytes}, {1u, 1u, sink_buf.size()}},
                .dynamic_arguments = {{2u, 0u, sizeof(S94bParams)}},
            }},
            .ranges = {{"full", 0u, 1u}},
        });
        auto prof = ctx.prepare_icb_profile(
            plan.key(), {.plan = &plan,
                         .bindings = {{0u, &layers[0].sync, 0}, {1u, &sink_buf, 0}},
                         .parameters = &params});
        for (std::uint32_t w = 0; w < 5u; ++w) (void)ctx.replay_icb(prof);
        std::vector<double> us;
        for (std::uint32_t i = 0; i < 21u; ++i) us.push_back(ctx.replay_icb(prof).timing.gpu_ms * 1000.0);
        const double med_us = median_val(us);
        xs.push_back(double(n_it));
        ys.push_back(med_us);
        calib_rows.push_back({{"iters", n_it}, {"gpu_us", med_us}});
      }
      const double n = double(xs.size());
      double sx = 0, sy = 0, sxx = 0, sxy = 0;
      for (std::size_t i = 0; i < xs.size(); ++i) {
        sx += xs[i]; sy += ys[i]; sxx += xs[i] * xs[i]; sxy += xs[i] * ys[i];
      }
      const double slope_us_per_iter = (n * sxy - sx * sy) / (n * sxx - sx * sx);
      ns_per_poll = slope_us_per_iter * 1000.0;
      report["poll_calib"] = {{"ns_per_poll_iter", ns_per_poll}, {"points", calib_rows}};
      std::cerr << std::fixed << std::setprecision(2)
                << "[s94b] poll_calib: " << ns_per_poll << " ns/poll_iter\n";
    }

    // Suite A: Production routed_chained_m8_bt across U x dist
    std::cerr << "\n=== Suite A: Production routed_chained_m8_bt (2560 TGs, polls=512) ===\n";
    Json suite_a = Json::array();
    const std::vector<std::uint32_t> u_list = quick ? std::vector<std::uint32_t>{16u, 29u}
                                                    : std::vector<std::uint32_t>{8u, 16u, 29u, 40u, 57u};
    for (std::uint32_t U : u_list) {
      std::vector<std::string> dists = {"all_cnt1", "real_w2", "all_cnt3"};
      if (U == 29u && !quick) dists.push_back("all_cnt6");
      if (U == 57u) dists.push_back("real_w2_sum64");
      for (const auto &dist : dists) {
        bool all_dj = false;
        runner.upload_sync_all(U, dist, 1000u + U * 13u, all_dj);
        const std::string tag = "A.U" + std::to_string(U) + "." + dist;
        const double us_1l = runner.run_chained(tag, "s94b.prod", 64u * 40u, make_p(512u, 256u, kFlagsFwht), false, true);
        const double mb_1l = kTotalBytesPerExpert * double(U) / 1e6;
        const double bw_gbs = mb_1l / (us_1l * 1e-3);
        const double ms_40l = us_1l * 40.0 * 1e-3;
        suite_a.push_back({
            {"U", U}, {"dist", dist}, {"disjoint", all_dj},
            {"us_1l", us_1l}, {"ms_40l", ms_40l},
            {"weight_mb_1l", mb_1l}, {"bw_gbs", bw_gbs},
        });
        std::cerr << std::fixed << std::setprecision(2)
                  << "  U=" << std::setw(2) << U << " " << std::setw(14) << dist
                  << " dj=" << (all_dj ? 1 : 0)
                  << " | 1L=" << std::setw(7) << us_1l << " us"
                  << " 40L=" << std::setw(6) << std::setprecision(3) << ms_40l << " ms"
                  << " | MB/L=" << std::setprecision(2) << std::setw(6) << mb_1l
                  << " BW=" << std::setw(7) << bw_gbs << " GB/s\n";
      }
    }
    report["suite_a"] = suite_a;

    // Suite B1: GU-only vs Down-only breakdown
    std::cerr << "\n=== Suite B1: GU-only vs Down-only Breakdown ===\n";
    Json suite_b1 = Json::array();
    for (std::uint32_t U : u_list) {
      std::vector<std::string> dists = (U == 16u || U == 29u || U == 40u)
                                           ? std::vector<std::string>{"all_cnt1", "real_w2", "all_cnt3"}
                                           : std::vector<std::string>{"real_w2"};
      for (const auto &dist : dists) {
        bool all_dj = false;
        runner.upload_sync_all(U, dist, 1000u + U * 13u, all_dj);
        const std::string tag = "B1.U" + std::to_string(U) + "." + dist;
        const double gu_full = runner.run_gu_only(tag + ".gf", 64u * 8u, make_p(512u, 64u, kFlagsFwht));
        const double gu_ex = runner.run_gu_only(tag + ".ge", U * 8u, make_p(512u, U, kFlagsFwht));
        const double dn_full = runner.run_dn_only(tag + ".df", 64u * 32u, make_p(512u, 64u, kFlagsFwht));
        const double dn_ex = runner.run_dn_only(tag + ".de", U * 32u, make_p(512u, U, kFlagsFwht));
        const double gu_mb = kGuBytesPerExpert * double(U) / 1e6;
        const double dn_mb = kDnBytesPerExpert * double(U) / 1e6;
        suite_b1.push_back({
            {"U", U}, {"dist", dist},
            {"gu_full_us", gu_full}, {"gu_exact_us", gu_ex}, {"gu_exact_bw_gbs", gu_mb / (gu_ex * 1e-3)},
            {"dn_full_us", dn_full}, {"dn_exact_us", dn_ex}, {"dn_exact_bw_gbs", dn_mb / (dn_ex * 1e-3)},
            {"sum_full_us", gu_full + dn_full}, {"sum_exact_us", gu_ex + dn_ex},
        });
        std::cerr << std::fixed << std::setprecision(2)
                  << "  U=" << std::setw(2) << U << " " << std::setw(9) << dist
                  << " | GU_full=" << std::setw(6) << gu_full << " GU_ex=" << std::setw(6) << gu_ex
                  << " (" << std::setw(6) << (gu_mb / (gu_ex * 1e-3)) << " GB/s)"
                  << " | DN_full=" << std::setw(6) << dn_full << " DN_ex=" << std::setw(6) << dn_ex
                  << " (" << std::setw(6) << (dn_mb / (dn_ex * 1e-3)) << " GB/s)"
                  << " | sum_ex=" << std::setw(6) << (gu_ex + dn_ex) << " us\n";
      }
    }
    report["suite_b1"] = suite_b1;

    // Suite B2: col1 scalar vs NAX bm8 at IDENTICAL weight bytes
    std::cerr << "\n=== Suite B2: col1 scalar vs NAX bm8 (identical weight bytes) ===\n";
    Json suite_b2 = Json::array();
    const std::vector<std::uint32_t> b2_us = quick ? std::vector<std::uint32_t>{29u}
                                                   : std::vector<std::uint32_t>{16u, 29u, 40u};
    for (std::uint32_t U : b2_us) {
      struct B2Case { std::string label; std::string dist; bool force_bm8; };
      std::vector<B2Case> cases = {
          {"cnt1_col1", "all_cnt1", false},
          {"cnt1_bm8", "all_cnt1", true},
          {"cnt2_bm8", "all_cnt2", false},
          {"cnt3_bm8", "all_cnt3", false},
      };
      if (U == 29u) cases.push_back({"cnt8_bm8", "all_cnt8", false});
      for (const auto &c : cases) {
        bool all_dj = false;
        runner.upload_sync_all(U, c.dist, 2000u + U * 19u, all_dj);
        const std::uint32_t fl = kFlagsFwht | (c.force_bm8 ? kFlagForceBm8 : 0u);
        const std::string tag = "B2.U" + std::to_string(U) + "." + c.label;
        const double gu_ex = runner.run_gu_only(tag + ".ge", U * 8u, make_p(512u, U, fl));
        const double dn_ex = runner.run_dn_only(tag + ".de", U * 32u, make_p(512u, U, fl));
        const double ch_full = runner.run_chained(tag + ".cf", "s94b.exact_grid", 64u * 40u, make_p(512u, 64u, fl), false, true);
        const double ch_ex = runner.run_chained(tag + ".ce", "s94b.exact_grid", U * 40u, make_p(512u, U, fl), false, true);
        const double gu_mb = kGuBytesPerExpert * double(U) / 1e6;
        const double dn_mb = kDnBytesPerExpert * double(U) / 1e6;
        const double tot_mb = kTotalBytesPerExpert * double(U) / 1e6;
        suite_b2.push_back({
            {"U", U}, {"case", c.label},
            {"gu_ex_us", gu_ex}, {"gu_ex_bw_gbs", gu_mb / (gu_ex * 1e-3)},
            {"dn_ex_us", dn_ex}, {"dn_ex_bw_gbs", dn_mb / (dn_ex * 1e-3)},
            {"ch_full_us", ch_full}, {"ch_ex_us", ch_ex}, {"ch_ex_bw_gbs", tot_mb / (ch_ex * 1e-3)},
        });
        std::cerr << std::fixed << std::setprecision(2)
                  << "  U=" << std::setw(2) << U << " " << std::setw(10) << c.label
                  << " | GU_ex=" << std::setw(6) << gu_ex << " (" << std::setw(6) << (gu_mb / (gu_ex * 1e-3)) << ")"
                  << " | DN_ex=" << std::setw(6) << dn_ex << " (" << std::setw(6) << (dn_mb / (dn_ex * 1e-3)) << ")"
                  << " | CH_full=" << std::setw(6) << ch_full << " CH_ex=" << std::setw(6) << ch_ex
                  << " (" << std::setw(6) << (tot_mb / (ch_ex * 1e-3)) << " GB/s)\n";
      }
    }
    report["suite_b2"] = suite_b2;

    // Suite B3: Dead-TG cost + exact_grid parity check vs production
    std::cerr << "\n=== Suite B3: Dead-TG Cost (2560 TGs vs U*40 exact TGs, real_w2) ===\n";
    Json suite_b3 = Json::array();
    bool all_b3_exact = true;
    for (std::uint32_t U : u_list) {
      const std::string dist = "real_w2";
      bool all_dj = false;
      runner.upload_sync_all(U, dist, 1000u + U * 13u, all_dj);

      // Run prod and exact_grid(64) and exact_grid(U) and check memcmp on Layer 0 when disjoint
      runner.zero_outputs_l0();
      const double us_prod = runner.run_chained("B3.U" + std::to_string(U) + ".p", "s94b.prod", 64u * 40u, make_p(512u, 256u, kFlagsFwht), false, true);
      const auto ref_out = layers[0].expert_out.read(0, kOutBytes);

      runner.zero_outputs_l0();
      const double us_eg64 = runner.run_chained("B3.U" + std::to_string(U) + ".e64", "s94b.exact_grid", 64u * 40u, make_p(512u, 64u, kFlagsFwht), false, true);
      const auto eg64_out = layers[0].expert_out.read(0, kOutBytes);

      runner.zero_outputs_l0();
      const double us_egU = runner.run_chained("B3.U" + std::to_string(U) + ".eU", "s94b.exact_grid", U * 40u, make_p(512u, U, kFlagsFwht), false, true);
      const auto egU_out = layers[0].expert_out.read(0, kOutBytes);

      bool exact_64 = true, exact_U = true;
      if (all_dj) {
        exact_64 = (std::memcmp(ref_out.data(), eg64_out.data(), kOutBytes) == 0);
        exact_U = (std::memcmp(ref_out.data(), egU_out.data(), kOutBytes) == 0);
        all_b3_exact &= (exact_64 && exact_U);
        require(exact_64, "exact_grid(64) memcmp mismatch at U=" + std::to_string(U));
        require(exact_U, "exact_grid(U) memcmp mismatch at U=" + std::to_string(U));
      }
      const double dead_tgs = double((64u - U) * 40u);
      const double delta_us = us_eg64 - us_egU;
      const double ns_per_dead = dead_tgs > 0 ? (delta_us * 1000.0 / dead_tgs) : 0.0;
      const double drift_pct = (us_eg64 - us_prod) / us_prod * 100.0;
      suite_b3.push_back({
          {"U", U}, {"dead_tgs", dead_tgs}, {"disjoint", all_dj},
          {"prod_us", us_prod}, {"eg64_us", us_eg64}, {"egU_us", us_egU},
          {"prod_vs_eg64_pct", drift_pct},
          {"delta_1l_us", delta_us}, {"delta_40l_ms", delta_us * 40.0 * 1e-3},
          {"ns_per_dead_tg", ns_per_dead}, {"exact_64", exact_64}, {"exact_U", exact_U},
      });
      std::cerr << std::fixed << std::setprecision(2)
                << "  U=" << std::setw(2) << U << " dead=" << std::setw(4) << int(dead_tgs)
                << " | prod=" << std::setw(6) << us_prod << " eg64=" << std::setw(6) << us_eg64
                << " (drift=" << std::setprecision(2) << drift_pct << "%)"
                << " egU=" << std::setw(6) << us_egU
                << " | d1L=" << std::setw(6) << delta_us << " us"
                << " d40L=" << std::setw(6) << std::setprecision(3) << (delta_us * 40.0 * 1e-3) << " ms"
                << " ns/dead=" << std::setprecision(1) << ns_per_dead
                << " exact=" << (exact_64 && exact_U ? "1" : "0") << "\n";
    }
    report["suite_b3"] = suite_b3;
    report["all_b3_exact"] = all_b3_exact;

    // Suite B4: Spin-wait profiling + polls sweep
    std::cerr << "\n=== Suite B4: Spin-Wait Profiling (polls=512) & polls sweep ===\n";
    Json suite_b4_prof = Json::array();
    for (std::uint32_t U : u_list) {
      std::vector<std::string> dists = (U == 29u && !quick)
                                           ? std::vector<std::string>{"all_cnt1", "real_w2", "all_cnt3"}
                                           : std::vector<std::string>{"real_w2"};
      for (const auto &dist : dists) {
        bool all_dj = false;
        runner.upload_sync_all(U, dist, 1000u + U * 13u, all_dj);
        runner.zero_diag_all();
        (void)runner.run_chained("B4p.U" + std::to_string(U) + "." + dist, "s94b.spin_prof",
                                 64u * 40u, make_p(512u, 256u, kFlagsFwht), true, true, true);
        Json s = runner.summarize_diag(U, ns_per_poll);
        s["U"] = U;
        s["dist"] = dist;
        suite_b4_prof.push_back(s);
        std::cerr << std::fixed << std::setprecision(1)
                  << "  U=" << std::setw(2) << U << " " << std::setw(9) << dist
                  << " | polls mean=" << std::setw(5) << s["mean_polls"].get<double>()
                  << " p50=" << std::setw(4) << s["p50_polls"].get<double>()
                  << " p99=" << std::setw(5) << s["p99_polls"].get<double>()
                  << " max=" << std::setw(5) << s["max_polls"].get<double>()
                  << " | wait mean=" << std::setprecision(2) << s["mean_wait_us"].get<double>()
                  << " p99=" << s["p99_wait_us"].get<double>() << " us"
                  << " | inst=" << std::setprecision(1) << s["instant_ready_pct"].get<double>() << "%"
                  << " spun=" << s["spun_ready_pct"].get<double>() << "%"
                  << " to=" << s["gu_takeover_count"].get<std::uint64_t>()
                  << " (" << s["gu_takeover_pct"].get<double>() << "%)\n";
      }
    }
    report["suite_b4_prof"] = suite_b4_prof;

    Json suite_b4_sweep = Json::array();
    {
      const std::uint32_t U = 29u;
      bool all_dj = false;
      runner.upload_sync_all(U, "real_w2", 1000u + U * 13u, all_dj);
      const std::vector<std::uint32_t> polls_list =
          quick ? std::vector<std::uint32_t>{64u, 512u}
                : std::vector<std::uint32_t>{0u, 16u, 64u, 128u, 256u, 512u, 1024u, 2048u, 4096u};
      std::cerr << "  --- polls sweep (U=29 real_w2, prod) ---\n";
      for (std::uint32_t pv : polls_list) {
        const double us_1l = runner.run_chained("B4s.p" + std::to_string(pv), "s94b.prod",
                                                64u * 40u, make_p(pv, 256u, kFlagsFwht), false, true);
        Json row = {{"polls", pv}, {"us_1l", us_1l}, {"ms_40l", us_1l * 40.0 * 1e-3}};
        if (pv == 64u || pv == 256u || pv == 512u || pv == 2048u) {
          runner.zero_diag_all();
          (void)runner.run_chained("B4sd.p" + std::to_string(pv), "s94b.spin_prof",
                                   64u * 40u, make_p(pv, 256u, kFlagsFwht), true, true, true);
          Json ds = runner.summarize_diag(U, ns_per_poll);
          row["gu_takeover_count"] = ds["gu_takeover_count"];
          row["gu_takeover_pct"] = ds["gu_takeover_pct"];
          row["mean_polls"] = ds["mean_polls"];
          row["p99_polls"] = ds["p99_polls"];
        }
        suite_b4_sweep.push_back(row);
        std::cerr << std::fixed << std::setprecision(2)
                  << "    polls=" << std::setw(4) << pv
                  << " | 1L=" << std::setw(7) << us_1l << " us"
                  << " 40L=" << std::setprecision(3) << std::setw(6) << (us_1l * 40.0 * 1e-3) << " ms";
        if (row.contains("gu_takeover_count")) {
          std::cerr << " | to=" << row["gu_takeover_count"].get<std::uint64_t>()
                    << " (" << std::setprecision(1) << row["gu_takeover_pct"].get<double>() << "%)"
                    << " mean_p=" << row["mean_polls"].get<double>()
                    << " p99_p=" << row["p99_polls"].get<double>();
        }
        std::cerr << "\n";
      }
    }
    report["suite_b4_sweep"] = suite_b4_sweep;

    // Suite C: Static slots S in {16,24,32,48,64} x U in {16,29,40} (real_w2)
    std::cerr << "\n=== Suite C: Static Slots S x U (real_w2, polls=512) ===\n";
    Json suite_c = Json::array();
    bool all_c_exact = true;
    const std::vector<std::uint32_t> s_list = {16u, 24u, 32u, 48u, 64u};
    const std::vector<std::uint32_t> c_us = quick ? std::vector<std::uint32_t>{16u, 29u, 40u}
                                                  : std::vector<std::uint32_t>{16u, 29u, 40u};
    for (std::uint32_t U : c_us) {
      bool all_dj = false;
      runner.upload_sync_all(U, "real_w2", 1000u + U * 13u, all_dj);
      require(all_dj, "Suite C requires disjoint sync_buf for memcmp");

      runner.zero_outputs_l0();
      const double ref_prod_us = runner.run_chained("C.U" + std::to_string(U) + ".ref", "s94b.prod",
                                                    64u * 40u, make_p(512u, 256u, kFlagsFwht), false, true);
      const auto ref_out = layers[0].expert_out.read(0, kOutBytes);

      double s64_us = 0.0;
      std::vector<Json> u_rows;
      for (std::uint32_t S : s_list) {
        runner.zero_outputs_l0();
        const double us_1l = runner.run_chained(
            "C.U" + std::to_string(U) + ".S" + std::to_string(S), "s94b.slots",
            S * 40u, make_p(512u, S, kFlagsFwht), true, true, false);
        const auto cur_out = layers[0].expert_out.read(0, kOutBytes);
        const bool exact = (std::memcmp(ref_out.data(), cur_out.data(), kOutBytes) == 0);
        all_c_exact &= exact;
        require(exact, "slots memcmp mismatch at U=" + std::to_string(U) + " S=" + std::to_string(S));
        if (S == 64u) s64_us = us_1l;

        runner.zero_diag_all();
        (void)runner.run_chained(
            "Cd.U" + std::to_string(U) + ".S" + std::to_string(S), "s94b.slots",
            S * 40u, make_p(512u, S, kFlagsFwht | kFlagDiagOut), true, true, true);
        Json ds = runner.summarize_diag(U, ns_per_poll);

        Json row = {
            {"U", U}, {"S", S}, {"polls", 512u},
            {"us_1l", us_1l}, {"ms_40l", us_1l * 40.0 * 1e-3},
            {"ref_prod_us", ref_prod_us},
            {"exact_memcmp", exact},
            {"max_y_per_slot", (U + S - 1u) / S},
            {"min_y_per_slot", U / S},
            {"gu_takeover_count", ds["gu_takeover_count"]},
            {"gu_takeover_pct", ds["gu_takeover_pct"]},
            {"mean_polls", ds["mean_polls"]},
            {"p99_polls", ds["p99_polls"]},
        };
        u_rows.push_back(row);
      }
      for (auto &row : u_rows) {
        const double d_us = row["us_1l"].get<double>() - s64_us;
        row["delta_vs_s64_1l_us"] = d_us;
        row["delta_vs_s64_40l_ms"] = d_us * 40.0 * 1e-3;
        suite_c.push_back(row);
        std::cerr << std::fixed << std::setprecision(2)
                  << "  U=" << std::setw(2) << row["U"].get<std::uint32_t>()
                  << " S=" << std::setw(2) << row["S"].get<std::uint32_t>()
                  << " (y=" << row["min_y_per_slot"].get<std::uint32_t>()
                  << ".." << row["max_y_per_slot"].get<std::uint32_t>() << ")"
                  << " | 1L=" << std::setw(6) << row["us_1l"].get<double>() << " us"
                  << " 40L=" << std::setprecision(3) << std::setw(6) << row["ms_40l"].get<double>() << " ms"
                  << " d_S64=" << std::showpos << std::setw(6) << row["delta_vs_s64_40l_ms"].get<double>() << std::noshowpos << " ms"
                  << " | to=" << row["gu_takeover_count"].get<std::uint64_t>()
                  << " (" << std::setprecision(1) << row["gu_takeover_pct"].get<double>() << "%)"
                  << " p99=" << row["p99_polls"].get<double>()
                  << " exact=" << (row["exact_memcmp"].get<bool>() ? "1" : "0") << "\n";
      }
    }

    // Extra isolation: U=29, S in {16,24,32} at polls=2048
    if (!quick) {
      std::cerr << "  --- Isolation: U=29 real_w2, S in {16,24,32}, polls=2048 ---\n";
      const std::uint32_t U = 29u;
      bool all_dj = false;
      runner.upload_sync_all(U, "real_w2", 1000u + U * 13u, all_dj);
      runner.zero_outputs_l0();
      (void)runner.run_chained("C2k.ref", "s94b.prod", 64u * 40u, make_p(2048u, 256u, kFlagsFwht), false, true);
      const auto ref_out = layers[0].expert_out.read(0, kOutBytes);
      for (std::uint32_t S : {16u, 24u, 32u}) {
        runner.zero_outputs_l0();
        const double us_1l = runner.run_chained(
            "C2k.S" + std::to_string(S), "s94b.slots",
            S * 40u, make_p(2048u, S, kFlagsFwht), true, true, false);
        const auto cur_out = layers[0].expert_out.read(0, kOutBytes);
        const bool exact = (std::memcmp(ref_out.data(), cur_out.data(), kOutBytes) == 0);
        all_c_exact &= exact;
        require(exact, "slots polls=2048 memcmp mismatch S=" + std::to_string(S));
        runner.zero_diag_all();
        (void)runner.run_chained(
            "C2kd.S" + std::to_string(S), "s94b.slots",
            S * 40u, make_p(2048u, S, kFlagsFwht | kFlagDiagOut), true, true, true);
        Json ds = runner.summarize_diag(U, ns_per_poll);
        Json row = {
            {"U", U}, {"S", S}, {"polls", 2048u},
            {"us_1l", us_1l}, {"ms_40l", us_1l * 40.0 * 1e-3},
            {"exact_memcmp", exact},
            {"gu_takeover_count", ds["gu_takeover_count"]},
            {"gu_takeover_pct", ds["gu_takeover_pct"]},
            {"mean_polls", ds["mean_polls"]},
            {"p99_polls", ds["p99_polls"]},
        };
        suite_c.push_back(row);
        std::cerr << std::fixed << std::setprecision(2)
                  << "    U=29 S=" << std::setw(2) << S << " polls=2048"
                  << " | 1L=" << std::setw(6) << us_1l << " us"
                  << " 40L=" << std::setprecision(3) << std::setw(6) << (us_1l * 40.0 * 1e-3) << " ms"
                  << " | to=" << row["gu_takeover_count"].get<std::uint64_t>()
                  << " (" << std::setprecision(1) << row["gu_takeover_pct"].get<double>() << "%)"
                  << " p99=" << row["p99_polls"].get<double>()
                  << " exact=" << (exact ? "1" : "0") << "\n";
      }
    }
    report["suite_c"] = suite_c;
    report["all_c_exact"] = all_c_exact;

    if (!json_out.empty()) {
      std::ofstream ofs(json_out);
      ofs << report.dump(2) << "\n";
      std::cerr << "[s94b] wrote " << json_out << "\n";
    }
    std::cerr << "[s94b] DONE: all_b3_exact=" << all_b3_exact
              << " all_c_exact=" << all_c_exact << "\n";
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << ex.what() << "\n";
    return 1;
  }
}
