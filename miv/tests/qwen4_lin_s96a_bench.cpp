// Standalone diagnostic microbenchmark for Stage 9 Step 9-6a:
// BM=8 affine_nax linear family cold-pool bandwidth baseline, existing
// (bns/sk/bm/bn) variant sweep, and occupancy sensitivity (TG SRAM sweep).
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

constexpr std::uint32_t kRows = 8u;
constexpr double kDummyBarUs = 3.9;

struct AffineNaxParamsHost {
  std::uint32_t n = 0u;
  std::uint32_t k = 0u;
  std::uint32_t mp = kRows;
  std::uint32_t rows = kRows;
  std::uint32_t padded_n = 0u; // 0 => sb_tiled
  std::uint32_t sk = 8u;
};
static_assert(sizeof(AffineNaxParamsHost) == 24);

struct AffineNaxHybridConcat4ParamsHost {
  std::uint32_t n0 = 0u;
  std::uint32_t n1 = 0u;
  std::uint32_t n2 = 0u;
  std::uint32_t n3 = 0u;
  std::uint32_t k = 0u;
  std::uint32_t rows = kRows;
  std::uint32_t packed_bits = 0u;
  std::uint32_t sb_layout_mask = 0u; // 0 => all sb_tiled
};
static_assert(sizeof(AffineNaxHybridConcat4ParamsHost) == 32);

void require(bool ok, const std::string &msg) {
  if (!ok) {
    throw std::runtime_error("S96A-BENCH FAIL: " + msg);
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

inline float bf16_to_float(std::uint16_t h) {
  std::uint32_t bits = std::uint32_t(h) << 16u;
  float f = 0.0f;
  std::memcpy(&f, &bits, 4u);
  return f;
}

struct Stats {
  double p10 = 0.0;
  double p50 = 0.0;
  double p90 = 0.0;
  double mean = 0.0;
};

Stats calc_stats(std::vector<double> v) {
  Stats s;
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  auto pct = [&](double p) {
    const double idx = p * double(v.size() - 1);
    const std::size_t lo = std::size_t(idx);
    const std::size_t hi = std::min(lo + 1, v.size() - 1);
    const double f = idx - double(lo);
    return v[lo] * (1.0 - f) + v[hi] * f;
  };
  s.p10 = pct(0.10);
  s.p50 = pct(0.50);
  s.p90 = pct(0.90);
  s.mean = std::accumulate(v.begin(), v.end(), 0.0) / double(v.size());
  return s;
}

struct ParityMetrics {
  bool exact_memcmp = false;
  double max_abs = 0.0;
  std::uint32_t max_ulp = 0u;
  double cos_sim = 0.0;
  bool all_finite = true;
};

ParityMetrics compare_bf16(const std::vector<std::byte> &ref_b,
                           const std::vector<std::byte> &got_b) {
  ParityMetrics m;
  require(ref_b.size() == got_b.size() && (ref_b.size() % 2u) == 0u,
          "output size mismatch");
  m.exact_memcmp = (std::memcmp(ref_b.data(), got_b.data(), ref_b.size()) == 0);
  const std::size_t n = ref_b.size() / 2u;
  const auto *r = reinterpret_cast<const std::uint16_t *>(ref_b.data());
  const auto *g = reinterpret_cast<const std::uint16_t *>(got_b.data());
  double dot = 0.0, nr = 0.0, ng = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const float rf = bf16_to_float(r[i]);
    const float gf = bf16_to_float(g[i]);
    if (!std::isfinite(rf) || !std::isfinite(gf)) {
      m.all_finite = false;
    }
    const double diff = std::fabs(double(rf) - double(gf));
    if (diff > m.max_abs) m.max_abs = diff;
    const std::uint32_t ri = std::uint32_t(r[i]);
    const std::uint32_t gi = std::uint32_t(g[i]);
    const std::uint32_t ulp = (ri > gi) ? (ri - gi) : (gi - ri);
    if (ulp < 0x4000u && ulp > m.max_ulp) m.max_ulp = ulp;
    dot += double(rf) * double(gf);
    nr += double(rf) * double(rf);
    ng += double(gf) * double(gf);
  }
  const double denom = std::sqrt(nr * ng);
  m.cos_sim = (denom > 0.0) ? (dot / denom) : (m.max_abs == 0.0 ? 1.0 : 0.0);
  return m;
}

// Generate weight codes + sb_tiled for one (N, K, bits, bn_stored).
// bits: 41 (MIVFP4 gauss) or 8 (Q8).
struct HostWeight {
  std::uint32_t n = 0u;
  std::uint32_t k = 0u;
  std::uint32_t bits = 41u;
  std::vector<std::uint8_t> codes_bns16;
  std::vector<std::uint32_t> sb_bns16;
};

HostWeight make_host_weight(std::uint32_t n, std::uint32_t k, std::uint32_t bits,
                            std::uint32_t seed) {
  HostWeight w;
  w.n = n;
  w.k = k;
  w.bits = bits;
  const std::uint32_t groups = k / 64u;
  const std::uint32_t bpc = (bits == 8u) ? 64u : 32u;
  const std::uint32_t tiles = (n + 15u) / 16u;
  const std::size_t code_bytes = std::size_t(tiles) * groups * 16u * bpc;
  const std::size_t sb_words = std::size_t(tiles) * groups * 16u;
  w.codes_bns16.resize(code_bytes);
  w.sb_bns16.resize(sb_words);

  auto *c32 = reinterpret_cast<std::uint32_t *>(w.codes_bns16.data());
  for (std::size_t i = 0; i < code_bytes / 4u; ++i) {
    c32[i] = det_hash(seed, std::uint32_t(i));
  }
  if (bits == 8u) {
    const float sc = 0.004f;
    const float bi = -0.512f;
    for (std::size_t i = 0; i < sb_words; ++i) {
      const float v = (float(int(det_hash(seed + 11u, std::uint32_t(i)) % 201u) - 100) * 0.0001f);
      const std::uint32_t s_bf = std::uint32_t(float_to_bf16(sc + v * 0.1f));
      const std::uint32_t b_bf = std::uint32_t(float_to_bf16(bi + v));
      w.sb_bns16[i] = s_bf | (b_bf << 16u);
    }
  } else {
    const std::uint32_t ss_lo = std::uint32_t(float_to_bf16(0.015f));
    for (std::size_t i = 0; i < sb_words; ++i) {
      const std::uint32_t h = det_hash(seed + 23u, std::uint32_t(i));
      const std::uint32_t u0 = 1u + (h & 3u);
      const std::uint32_t u1 = 1u + ((h >> 2u) & 3u);
      const std::uint32_t u2 = 1u + ((h >> 4u) & 3u);
      const std::uint32_t u3 = 1u + ((h >> 6u) & 3u);
      w.sb_bns16[i] = ss_lo | ((u0 | (u1 << 4u) | (u2 << 8u) | (u3 << 12u)) << 16u);
    }
  }
  return w;
}

void repack_bns16_to_bns32(const HostWeight &w,
                           std::vector<std::uint8_t> &out_codes,
                           std::vector<std::uint32_t> &out_sb) {
  require((w.n % 32u) == 0u, "bns32 requires N % 32 == 0");
  const std::uint32_t groups = w.k / 64u;
  const std::uint32_t bpc = (w.bits == 8u) ? 64u : 32u;
  const std::uint32_t tiles32 = w.n / 32u;
  out_codes.assign(std::size_t(tiles32) * groups * 32u * bpc, 0u);
  out_sb.assign(std::size_t(tiles32) * groups * 32u, 0u);
  for (std::uint32_t col = 0; col < w.n; ++col) {
    const std::uint32_t t16 = col / 16u, r16 = col % 16u;
    const std::uint32_t t32 = col / 32u, r32 = col % 32u;
    for (std::uint32_t g = 0; g < groups; ++g) {
      const std::size_t src_c = (std::size_t(t16) * groups + g) * (16u * bpc) + r16 * bpc;
      const std::size_t dst_c = (std::size_t(t32) * groups + g) * (32u * bpc) + r32 * bpc;
      std::memcpy(out_codes.data() + dst_c, w.codes_bns16.data() + src_c, bpc);
      const std::size_t src_s = (std::size_t(t16) * groups + g) * 16u + r16;
      const std::size_t dst_s = (std::size_t(t32) * groups + g) * 32u + r32;
      out_sb[dst_s] = w.sb_bns16[src_s];
    }
  }
}

std::vector<std::uint16_t> make_bf16_x(std::uint32_t k, std::uint32_t seed) {
  std::vector<std::uint16_t> x(std::size_t(kRows) * k);
  for (std::size_t i = 0; i < x.size(); ++i) {
    const float v = float(int(det_hash(seed, std::uint32_t(i)) % 2001u) - 1000) * 0.0005f;
    x[i] = float_to_bf16(v);
  }
  return x;
}

void write_param_u32(MetalParameterTable &tbl, const char *key, std::uint32_t v) {
  std::array<std::byte, 4> buf{};
  std::memcpy(buf.data(), &v, 4u);
  tbl.write(key, buf);
}

template <typename T>
void write_param_struct(MetalParameterTable &tbl, const char *key, const T &s) {
  std::array<std::byte, sizeof(T)> buf{};
  std::memcpy(buf.data(), &s, sizeof(T));
  tbl.write(key, buf);
}

struct BuiltProfile {
  std::unique_ptr<MetalCommandPlan> plan;
  MetalIcbProfile prof;
};

BuiltProfile build_flush_profile(MetalContext &ctx, MetalBuffer &buf,
                                 std::uint32_t n_vec4,
                                 MetalParameterTable &params) {
  std::vector<MetalBufferBinding> binds = {{0u, &buf, 0}};
  std::vector<MetalDispatchDescriptor> ds = {{
      .pipeline_key = "s96a.l2_flush",
      .kind = MetalDispatchKind::threads,
      .barrier_before = false,
      .grid = {.width = std::uint64_t(n_vec4), .height = 1u, .depth = 1u},
      .threads_per_threadgroup = {.width = 256u, .height = 1u, .depth = 1u},
      .resources = {{0u, 0u, buf.size()}},
      .dynamic_arguments = {{1u, 112u, 4u}},
  }};
  auto plan = std::make_unique<MetalCommandPlan>(ctx.prepare_command_plan({
      .key = "s96a.l2_flush.plan",
      .icb_qualified = true,
      .dispatches = std::move(ds),
      .ranges = {{"full", 0u, 1u}},
  }));
  auto prof = ctx.prepare_icb_profile(
      plan->key(), {.plan = plan.get(), .bindings = binds, .parameters = &params});
  return {std::move(plan), std::move(prof)};
}

BuiltProfile build_dummy_barrier_profile(MetalContext &ctx, MetalBuffer &sink,
                                         MetalParameterTable &params,
                                         std::uint32_t n_disp) {
  std::vector<MetalBufferBinding> binds = {{0u, &sink, 0}};
  std::vector<MetalDispatchDescriptor> ds;
  for (std::uint32_t i = 0; i < n_disp; ++i) {
    ds.push_back({
        .pipeline_key = "s96a.dummy_barrier",
        .kind = MetalDispatchKind::threads,
        .barrier_before = (i != 0u),
        .grid = {.width = 1u, .height = 1u, .depth = 1u},
        .threads_per_threadgroup = {.width = 1u, .height = 1u, .depth = 1u},
        .resources = {{0u, 0u, sink.size()}},
        .dynamic_arguments = {{1u, 116u, 4u}},
    });
  }
  auto plan = std::make_unique<MetalCommandPlan>(ctx.prepare_command_plan({
      .key = "s96a.dummy." + std::to_string(n_disp),
      .icb_qualified = true,
      .dispatches = std::move(ds),
      .ranges = {{"full", 0u, n_disp}},
  }));
  auto prof = ctx.prepare_icb_profile(
      plan->key(), {.plan = plan.get(), .bindings = binds, .parameters = &params});
  return {std::move(plan), std::move(prof)};
}

struct SingleLayerBuf {
  MetalBuffer codes;
  MetalBuffer sb;
};

struct Hc4LayerBuf {
  std::array<MetalBuffer, 4> codes;
  std::array<MetalBuffer, 4> sb;
};

struct FamilySpec {
  std::string id;
  bool is_hc4 = false;
  bool fwht64 = false;
  std::uint32_t model_layers = 0u;
  std::uint32_t icb_layers = 0u;
  std::uint32_t k = 0u;
  std::uint32_t n = 0u;
  std::uint32_t bits = 41u;
  std::array<std::uint32_t, 4> hc4_n{};
  std::array<std::uint32_t, 4> hc4_bits{};
  double probe_91_ms = 0.0;
};

struct VariantSpec {
  std::string label;
  std::string pipe_key;
  std::uint32_t sk = 8u;
  std::uint32_t bn_compute = 16u;
  bool use_bns32 = false;
  bool is_prod = false;
  std::uint32_t sram_bytes = 3584u;
};

double weight_bytes_single(std::uint32_t n, std::uint32_t k, std::uint32_t bits) {
  const std::uint32_t groups = k / 64u;
  const std::uint32_t bpc = (bits == 8u) ? 64u : 32u;
  return double(n) * double(groups) * double(bpc + 4u);
}

double weight_bytes_family(const FamilySpec &f) {
  if (!f.is_hc4) return weight_bytes_single(f.n, f.k, f.bits);
  double total = 0.0;
  for (std::size_t i = 0; i < 4; ++i) {
    total += weight_bytes_single(f.hc4_n[i], f.k, f.hc4_bits[i]);
  }
  return total;
}

std::string classify_regime(double us_1l, double total_bw_gbs, double net_bw_gbs) {
  if (us_1l <= kDummyBarUs * 2.5) return "dispatch_floor";
  if (net_bw_gbs >= 800.0 || total_bw_gbs >= 700.0) return "bandwidth";
  return "compute_or_latency";
}

BuiltProfile build_single_profile(MetalContext &ctx,
                                  const std::string &tag,
                                  const std::string &pipe_key,
                                  const std::vector<SingleLayerBuf *> &layers,
                                  MetalBuffer &x,
                                  MetalBuffer &y,
                                  MetalParameterTable &params,
                                  std::size_t param_off) {
  const std::uint32_t nl = std::uint32_t(layers.size());
  // Extract n, k, sk, bn_compute from tag? Passed via param_off; caller gives grid via lambda wrapper.
  (void)tag; (void)pipe_key; (void)x; (void)y; (void)params; (void)param_off;
  throw std::runtime_error("unused");
}

BuiltProfile build_single_profile_g(MetalContext &ctx,
                                    const std::string &tag,
                                    const std::string &pipe_key,
                                    std::uint32_t n,
                                    std::uint32_t k,
                                    std::uint32_t sk,
                                    std::uint32_t bn_compute,
                                    const std::vector<SingleLayerBuf *> &layers,
                                    MetalBuffer &x,
                                    MetalBuffer &y,
                                    MetalParameterTable &params,
                                    std::size_t param_off) {
  const std::uint32_t nl = std::uint32_t(layers.size());
  const std::uint32_t x_tiles = (n + bn_compute - 1u) / bn_compute;
  std::vector<MetalBufferBinding> binds;
  std::vector<MetalDispatchDescriptor> ds;
  binds.reserve(2u + std::size_t(nl) * 2u);
  ds.reserve(nl);
  binds.push_back({0u, &x, 0});
  binds.push_back({1u, &y, 0});
  const std::size_t y_bytes = std::size_t(kRows) * n * 2u;
  for (std::uint32_t l = 0; l < nl; ++l) {
    const std::uint32_t b = 2u + l * 2u;
    binds.push_back({b + 0u, &layers[l]->codes, 0});
    binds.push_back({b + 1u, &layers[l]->sb, 0});
    ds.push_back({
        .pipeline_key = pipe_key,
        .kind = MetalDispatchKind::threads,
        .barrier_before = (l != 0u),
        .grid = {.width = std::uint64_t(x_tiles) * 32ULL * sk, .height = 1u, .depth = 1u},
        .threads_per_threadgroup = {.width = 32u * sk, .height = 1u, .depth = 1u},
        .resources = {
            {0u, 0u, x.size()},
            {1u, b + 0u, layers[l]->codes.size()},
            {2u, b + 1u, layers[l]->sb.size()},
            {3u, 1u, y_bytes},
        },
        .dynamic_arguments = {{4u, param_off, sizeof(AffineNaxParamsHost)}},
    });
  }
  auto plan = std::make_unique<MetalCommandPlan>(ctx.prepare_command_plan({
      .key = "s96a.s." + tag,
      .icb_qualified = true,
      .dispatches = std::move(ds),
      .ranges = {{"full", 0u, nl}},
  }));
  auto prof = ctx.prepare_icb_profile(
      plan->key(), {.plan = plan.get(), .bindings = binds, .parameters = &params});
  return {std::move(plan), std::move(prof)};
}

BuiltProfile build_hc4_profile(MetalContext &ctx,
                               const std::string &tag,
                               const std::string &pipe_key,
                               const FamilySpec &f,
                               std::uint32_t sk,
                               const std::vector<Hc4LayerBuf *> &layers,
                               MetalBuffer &x,
                               std::array<MetalBuffer, 4> &outs,
                               MetalParameterTable &params,
                               std::size_t param_off) {
  const std::uint32_t nl = std::uint32_t(layers.size());
  std::uint32_t x_tiles = 0u;
  for (std::size_t i = 0; i < 4; ++i) x_tiles += (f.hc4_n[i] + 15u) / 16u;
  std::vector<MetalBufferBinding> binds;
  std::vector<MetalDispatchDescriptor> ds;
  binds.reserve(5u + std::size_t(nl) * 8u);
  ds.reserve(nl);
  binds.push_back({0u, &x, 0});
  binds.push_back({1u, &outs[0], 0});
  binds.push_back({2u, &outs[1], 0});
  binds.push_back({3u, &outs[2], 0});
  binds.push_back({4u, &outs[3], 0});
  for (std::uint32_t l = 0; l < nl; ++l) {
    const std::uint32_t b = 5u + l * 8u;
    std::vector<MetalResourceArgument> res;
    res.reserve(13u);
    res.push_back({0u, 0u, x.size()});
    for (std::uint32_t i = 0; i < 4u; ++i) {
      binds.push_back({b + i * 2u, &layers[l]->codes[i], 0});
      binds.push_back({b + i * 2u + 1u, &layers[l]->sb[i], 0});
      res.push_back({1u + i * 2u, b + i * 2u, layers[l]->codes[i].size()});
      res.push_back({2u + i * 2u, b + i * 2u + 1u, layers[l]->sb[i].size()});
    }
    for (std::uint32_t i = 0; i < 4u; ++i) {
      res.push_back({9u + i, 1u + i, outs[i].size()});
    }
    ds.push_back({
        .pipeline_key = pipe_key,
        .kind = MetalDispatchKind::threads,
        .barrier_before = (l != 0u),
        .grid = {.width = std::uint64_t(x_tiles) * 32ULL * sk, .height = 1u, .depth = 1u},
        .threads_per_threadgroup = {.width = 32u * sk, .height = 1u, .depth = 1u},
        .resources = std::move(res),
        .dynamic_arguments = {{13u, param_off, sizeof(AffineNaxHybridConcat4ParamsHost)}},
    });
  }
  auto plan = std::make_unique<MetalCommandPlan>(ctx.prepare_command_plan({
      .key = "s96a.h." + tag,
      .icb_qualified = true,
      .dispatches = std::move(ds),
      .ranges = {{"full", 0u, nl}},
  }));
  auto prof = ctx.prepare_icb_profile(
      plan->key(), {.plan = plan.get(), .bindings = binds, .parameters = &params});
  return {std::move(plan), std::move(prof)};
}

std::uint32_t pack_hc4_bits(const std::array<std::uint32_t, 4> &b) {
  return (b[0] & 0xFFu) | ((b[1] & 0xFFu) << 8u) |
         ((b[2] & 0xFFu) << 16u) | ((b[3] & 0xFFu) << 24u);
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 2) {
      throw std::invalid_argument(
          "usage: omlx_m5_qwen4_lin_s96a_bench <metallib_dir> [--parity-only] [--warmups N] [--iters N] [--flush-mb N] [--pool-gib F] [--json-out <path>]");
    }
    const std::filesystem::path libs = argv[1];
    bool parity_only = false;
    std::uint32_t warmups = 5u;
    std::uint32_t iters = 25u;
    std::uint32_t flush_mb = 96u;
    double pool_gib = 2.2;
    std::string json_out;
    for (int i = 2; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--parity-only") parity_only = true;
      else if (a == "--warmups" && i + 1 < argc) warmups = std::uint32_t(std::stoul(argv[++i]));
      else if (a == "--iters" && i + 1 < argc) iters = std::uint32_t(std::stoul(argv[++i]));
      else if (a == "--flush-mb" && i + 1 < argc) flush_mb = std::uint32_t(std::stoul(argv[++i]));
      else if (a == "--pool-gib" && i + 1 < argc) pool_gib = std::stod(argv[++i]);
      else if (a == "--json-out" && i + 1 < argc) json_out = argv[++i];
      else throw std::invalid_argument("unknown arg: " + a);
    }

    auto ctx = MetalContext::create();
    ctx.register_library({.key = "affine_nax", .path = (libs / "omlx_m5_affine_nax.metallib").string()});
    ctx.register_library({.key = "s96a_diag",  .path = (libs / "omlx_m5_qwen4_lin_s96a_diag.metallib").string()});

    auto reg = [&](const std::string &key, const char *lib, const std::string &fn) {
      auto info = ctx.warmup_pipeline({
          .key = key,
          .library_key = lib,
          .function_name = fn,
          .variant = "icb",
          .support_indirect_command_buffers = true,
      });
      require(info.indirect_command_buffers_enabled, fn + " not ICB-enabled");
    };

    // Register all existing affine_nax BM=8/BM=16 variants + standalone diag kernels.
    const std::vector<std::string> prod_fns = {
        "omlx_m5_affine_nax_hybrid_concat4_bm8_bns16_sk4",
        "omlx_m5_affine_nax_hybrid_concat4_bm8_bns16_sk8",
        "omlx_m5_affine_nax_hybrid_concat4_bm16_bns16_sk4",
        "omlx_m5_affine_nax_hybrid_concat4_bm16_bns16_sk8",
        "omlx_m5_affine_nax_mivfp4_gauss_zram_bm8_bns16_sk1",
        "omlx_m5_affine_nax_mivfp4_gauss_zram_bm8_bns16_sk2",
        "omlx_m5_affine_nax_mivfp4_gauss_zram_bm8_bns16_sk4",
        "omlx_m5_affine_nax_mivfp4_gauss_zram_bm8_bns16_sk8",
        "omlx_m5_affine_nax_mivfp4_gauss_zram_bm8_bns32_sk1",
        "omlx_m5_affine_nax_mivfp4_gauss_zram_bm8_bns32_sk2",
        "omlx_m5_affine_nax_mivfp4_gauss_zram_bm8_bns32_sk4",
        "omlx_m5_affine_nax_mivfp4_gauss_zram_bm8_bns32_sk8",
        "omlx_m5_affine_nax_mivfp4_gauss_zram_bm16_bns16_sk4",
        "omlx_m5_affine_nax_mivfp4_gauss_zram_bm16_bns16_sk8",
        "omlx_m5_affine_nax_mivfp4_gauss_zram_bm16_bn32_bns16_sk4",
        "omlx_m5_affine_nax_mivfp4_gauss_zram_bm16_bn32_bns16_sk8",
        "omlx_m5_affine_nax_mivfp4_gauss_zram_bm16_bn32_bns16_sk8_v2",
        "omlx_m5_affine_nax_mivfp4_gauss_zram_bm8_bns16_sk1_fwht64",
        "omlx_m5_affine_nax_mivfp4_gauss_zram_bm8_bns16_sk2_fwht64",
        "omlx_m5_affine_nax_mivfp4_gauss_zram_bm8_bns16_sk4_fwht64",
        "omlx_m5_affine_nax_mivfp4_gauss_zram_bm8_bns16_sk8_fwht64",
        "omlx_m5_affine_nax_mivfp4_gauss_zram_bm8_bns32_sk1_fwht64",
        "omlx_m5_affine_nax_mivfp4_gauss_zram_bm8_bns32_sk2_fwht64",
        "omlx_m5_affine_nax_mivfp4_gauss_zram_bm8_bns32_sk4_fwht64",
        "omlx_m5_affine_nax_mivfp4_gauss_zram_bm8_bns32_sk8_fwht64",
        "omlx_m5_affine_nax_mivfp4_gauss_zram_bm16_bn32_bns16_sk8_fwht64",
        "omlx_m5_affine_nax_q8_zram_bm8_bns16_sk1",
        "omlx_m5_affine_nax_q8_zram_bm8_bns16_sk2",
        "omlx_m5_affine_nax_q8_zram_bm8_bns16_sk4",
        "omlx_m5_affine_nax_q8_zram_bm8_bns16_sk8",
        "omlx_m5_affine_nax_q8_zram_bm8_bns32_sk1",
        "omlx_m5_affine_nax_q8_zram_bm8_bns32_sk2",
        "omlx_m5_affine_nax_q8_zram_bm8_bns32_sk4",
        "omlx_m5_affine_nax_q8_zram_bm8_bns32_sk8",
        "omlx_m5_affine_nax_q8_zram_bm16_bns16_sk2",
        "omlx_m5_affine_nax_q8_zram_bm16_bns16_sk4",
        "omlx_m5_affine_nax_q8_zram_bm16_bns16_sk8",
        "omlx_m5_affine_nax_q8_zram_bm8_bns16_sk1_fwht64",
        "omlx_m5_affine_nax_q8_zram_bm8_bns16_sk2_fwht64",
        "omlx_m5_affine_nax_q8_zram_bm8_bns16_sk4_fwht64",
        "omlx_m5_affine_nax_q8_zram_bm8_bns16_sk8_fwht64",
        "omlx_m5_affine_nax_q8_zram_bm8_bns32_sk1_fwht64",
        "omlx_m5_affine_nax_q8_zram_bm8_bns32_sk2_fwht64",
        "omlx_m5_affine_nax_q8_zram_bm8_bns32_sk4_fwht64",
        "omlx_m5_affine_nax_q8_zram_bm8_bns32_sk8_fwht64",
        "omlx_m5_affine_nax_q8_zram_bm16_bns16_sk2_fwht64",
        "omlx_m5_affine_nax_q8_zram_bm16_bns16_sk4_fwht64",
        "omlx_m5_affine_nax_q8_zram_bm16_bns16_sk8_fwht64",
    };
    for (const auto &fn : prod_fns) reg("p." + fn, "affine_nax", fn);

    const std::vector<std::string> diag_fns = {
        "lin_s96a_hc4_prod", "lin_s96a_hc4_sram_8k", "lin_s96a_hc4_sram_12k",
        "lin_s96a_hc4_sram_16k", "lin_s96a_hc4_sram_20k", "lin_s96a_hc4_sram_24k",
        "lin_s96a_hc4_sram_32k",
        "lin_s96a_miv_prod", "lin_s96a_miv_sram_8k", "lin_s96a_miv_sram_12k",
        "lin_s96a_miv_sram_16k", "lin_s96a_miv_sram_20k", "lin_s96a_miv_sram_24k",
        "lin_s96a_miv_sram_32k",
        "lin_s96a_q8_prod", "lin_s96a_q8_sram_12k", "lin_s96a_q8_sram_16k",
        "lin_s96a_q8_sram_24k", "lin_s96a_q8_sram_32k",
    };
    for (const auto &fn : diag_fns) reg("d." + fn, "s96a_diag", fn);
    reg("s96a.l2_flush", "s96a_diag", "lin_s96a_l2_flush");
    reg("s96a.dummy_barrier", "s96a_diag", "lin_s96a_dummy_barrier");

    auto params = ctx.make_parameter_table({
        .key = "s96a.params",
        .byte_size = 128u,
        .fields = {
            {.key = "lin",   .offset = 0u,   .size = 24u, .alignment = 16u},
            {.key = "hc4",   .offset = 64u,  .size = 32u, .alignment = 16u},
            {.key = "nvec4", .offset = 112u, .size = 4u,  .alignment = 4u},
            {.key = "tag",   .offset = 116u, .size = 4u,  .alignment = 4u},
        },
    });
    const std::size_t flush_bytes = std::size_t(flush_mb) * 1024u * 1024u;
    const std::uint32_t flush_n_vec4 = std::uint32_t(flush_bytes / 16u);
    write_param_u32(params, "nvec4", flush_n_vec4);
    write_param_u32(params, "tag", 1u);

    // Exact 7 projection configs covering all 5 families in Qwen4-35B-A3B serve l16384.
    const std::vector<FamilySpec> families = {
        {.id = "F1_gdn_qkvz_ab",     .is_hc4 = true,  .fwht64 = false, .model_layers = 30u, .icb_layers = 30u, .k = 2048u, .hc4_n = {8192u, 4096u, 32u, 32u},   .hc4_bits = {41u, 41u, 8u, 8u}, .probe_91_ms = 0.8162},
        {.id = "F2a_gdn_out_mivfp4", .is_hc4 = false, .fwht64 = false, .model_layers = 18u, .icb_layers = 18u, .k = 4096u, .n = 2048u, .bits = 41u, .probe_91_ms = 0.4919 * 0.45},
        {.id = "F2b_gdn_out_q8",     .is_hc4 = false, .fwht64 = false, .model_layers = 12u, .icb_layers = 12u, .k = 4096u, .n = 2048u, .bits = 8u,  .probe_91_ms = 0.4919 * 0.55},
        {.id = "F3_attn_qkv",        .is_hc4 = true,  .fwht64 = false, .model_layers = 10u, .icb_layers = 10u, .k = 2048u, .hc4_n = {8192u, 512u, 512u, 640u},  .hc4_bits = {41u, 41u, 8u, 8u}, .probe_91_ms = 0.2369},
        {.id = "F4a_attn_o_mivfp4",  .is_hc4 = false, .fwht64 = true,  .model_layers = 2u,  .icb_layers = 10u, .k = 4096u, .n = 2048u, .bits = 41u, .probe_91_ms = 0.2446 * 0.12},
        {.id = "F4b_attn_o_q8",      .is_hc4 = false, .fwht64 = true,  .model_layers = 8u,  .icb_layers = 8u,  .k = 4096u, .n = 2048u, .bits = 8u,  .probe_91_ms = 0.2446 * 0.88},
        {.id = "F5_moe_w0_concat4",  .is_hc4 = true,  .fwht64 = false, .model_layers = 40u, .icb_layers = 40u, .k = 2048u, .hc4_n = {512u, 512u, 256u, 16u},    .hc4_bits = {41u, 41u, 8u, 8u}, .probe_91_ms = 0.3300},
    };

    auto variants_for = [](const FamilySpec &f) -> std::vector<VariantSpec> {
      std::vector<VariantSpec> vs;
      if (f.is_hc4) {
        vs.push_back({"bm8_bns16_sk8_prod", "p.omlx_m5_affine_nax_hybrid_concat4_bm8_bns16_sk8", 8u, 16u, false, true,  3584u});
        vs.push_back({"bm8_bns16_sk4",      "p.omlx_m5_affine_nax_hybrid_concat4_bm8_bns16_sk4", 4u, 16u, false, false, 1536u});
        vs.push_back({"bm16_bns16_sk8",     "p.omlx_m5_affine_nax_hybrid_concat4_bm16_bns16_sk8", 8u, 16u, false, false, 7168u});
        vs.push_back({"bm16_bns16_sk4",     "p.omlx_m5_affine_nax_hybrid_concat4_bm16_bns16_sk4", 4u, 16u, false, false, 3072u});
      } else if (f.bits == 41u && !f.fwht64) {
        for (std::uint32_t sk : {8u, 4u, 2u, 1u}) {
          vs.push_back({"bm8_bns16_sk" + std::to_string(sk) + (sk == 8u ? "_prod" : ""),
                        "p.omlx_m5_affine_nax_mivfp4_gauss_zram_bm8_bns16_sk" + std::to_string(sk),
                        sk, 16u, false, sk == 8u, sk == 8u ? 3584u : (sk == 4u ? 1536u : 1024u)});
        }
        for (std::uint32_t sk : {8u, 4u, 2u, 1u}) {
          vs.push_back({"bm8_bns32_sk" + std::to_string(sk),
                        "p.omlx_m5_affine_nax_mivfp4_gauss_zram_bm8_bns32_sk" + std::to_string(sk),
                        sk, 16u, true, false, sk == 8u ? 3584u : (sk == 4u ? 1536u : 1024u)});
        }
        vs.push_back({"bm16_bns16_sk8",      "p.omlx_m5_affine_nax_mivfp4_gauss_zram_bm16_bns16_sk8", 8u, 16u, false, false, 7168u});
        vs.push_back({"bm16_bns16_sk4",      "p.omlx_m5_affine_nax_mivfp4_gauss_zram_bm16_bns16_sk4", 4u, 16u, false, false, 3072u});
        vs.push_back({"bm16_bn32_bns16_sk4", "p.omlx_m5_affine_nax_mivfp4_gauss_zram_bm16_bn32_bns16_sk4", 4u, 32u, false, false, 3072u});
        vs.push_back({"bm16_bn32_bns16_sk8", "p.omlx_m5_affine_nax_mivfp4_gauss_zram_bm16_bn32_bns16_sk8", 8u, 32u, false, false, 7168u});
        vs.push_back({"bm16_bn32_bns16_sk8_v2", "p.omlx_m5_affine_nax_mivfp4_gauss_zram_bm16_bn32_bns16_sk8_v2", 8u, 32u, false, false, 7168u});
      } else if (f.bits == 41u && f.fwht64) {
        for (std::uint32_t sk : {8u, 4u, 2u, 1u}) {
          vs.push_back({"bm8_bns16_sk" + std::to_string(sk) + "_fwht" + (sk == 8u ? "_prod" : ""),
                        "p.omlx_m5_affine_nax_mivfp4_gauss_zram_bm8_bns16_sk" + std::to_string(sk) + "_fwht64",
                        sk, 16u, false, sk == 8u, sk == 8u ? 3584u : (sk == 4u ? 1536u : 1024u)});
        }
        for (std::uint32_t sk : {8u, 4u, 2u, 1u}) {
          vs.push_back({"bm8_bns32_sk" + std::to_string(sk) + "_fwht",
                        "p.omlx_m5_affine_nax_mivfp4_gauss_zram_bm8_bns32_sk" + std::to_string(sk) + "_fwht64",
                        sk, 16u, true, false, sk == 8u ? 3584u : (sk == 4u ? 1536u : 1024u)});
        }
        vs.push_back({"bm16_bn32_bns16_sk8_fwht", "p.omlx_m5_affine_nax_mivfp4_gauss_zram_bm16_bn32_bns16_sk8_fwht64", 8u, 32u, false, false, 7168u});
      } else {
        const std::string sfx = f.fwht64 ? "_fwht64" : "";
        for (std::uint32_t sk : {8u, 4u, 2u, 1u}) {
          vs.push_back({"bm8_bns16_sk" + std::to_string(sk) + sfx + (sk == 8u ? "_prod" : ""),
                        "p.omlx_m5_affine_nax_q8_zram_bm8_bns16_sk" + std::to_string(sk) + sfx,
                        sk, 16u, false, sk == 8u, sk == 8u ? 3584u : (sk == 4u ? 1536u : (sk == 2u ? 512u : 0u))});
        }
        for (std::uint32_t sk : {8u, 4u, 2u, 1u}) {
          vs.push_back({"bm8_bns32_sk" + std::to_string(sk) + sfx,
                        "p.omlx_m5_affine_nax_q8_zram_bm8_bns32_sk" + std::to_string(sk) + sfx,
                        sk, 16u, true, false, sk == 8u ? 3584u : (sk == 4u ? 1536u : (sk == 2u ? 512u : 0u))});
        }
        for (std::uint32_t sk : {8u, 4u, 2u}) {
          vs.push_back({"bm16_bns16_sk" + std::to_string(sk) + sfx,
                        "p.omlx_m5_affine_nax_q8_zram_bm16_bns16_sk" + std::to_string(sk) + sfx,
                        sk, 16u, false, false, sk == 8u ? 7168u : (sk == 4u ? 3072u : 1024u)});
        }
      }
      return vs;
    };

    auto occ_variants_for = [](const FamilySpec &f) -> std::vector<VariantSpec> {
      if (f.id == "F1_gdn_qkvz_ab" || f.id == "F5_moe_w0_concat4") {
        return {
            {"sram_3584", "d.lin_s96a_hc4_prod",     8u, 16u, false, true,  3584u},
            {"sram_8k",   "d.lin_s96a_hc4_sram_8k",  8u, 16u, false, false, 8192u},
            {"sram_12k",  "d.lin_s96a_hc4_sram_12k", 8u, 16u, false, false, 12288u},
            {"sram_16k",  "d.lin_s96a_hc4_sram_16k", 8u, 16u, false, false, 16384u},
            {"sram_20k",  "d.lin_s96a_hc4_sram_20k", 8u, 16u, false, false, 20480u},
            {"sram_24k",  "d.lin_s96a_hc4_sram_24k", 8u, 16u, false, false, 24576u},
            {"sram_32k",  "d.lin_s96a_hc4_sram_32k", 8u, 16u, false, false, 32768u},
        };
      }
      if (f.id == "F2a_gdn_out_mivfp4") {
        return {
            {"sram_3584", "d.lin_s96a_miv_prod",     8u, 16u, false, true,  3584u},
            {"sram_8k",   "d.lin_s96a_miv_sram_8k",  8u, 16u, false, false, 8192u},
            {"sram_12k",  "d.lin_s96a_miv_sram_12k", 8u, 16u, false, false, 12288u},
            {"sram_16k",  "d.lin_s96a_miv_sram_16k", 8u, 16u, false, false, 16384u},
            {"sram_20k",  "d.lin_s96a_miv_sram_20k", 8u, 16u, false, false, 20480u},
            {"sram_24k",  "d.lin_s96a_miv_sram_24k", 8u, 16u, false, false, 24576u},
            {"sram_32k",  "d.lin_s96a_miv_sram_32k", 8u, 16u, false, false, 32768u},
        };
      }
      if (f.id == "F2b_gdn_out_q8") {
        return {
            {"sram_3584", "d.lin_s96a_q8_prod",     8u, 16u, false, true,  3584u},
            {"sram_12k",  "d.lin_s96a_q8_sram_12k", 8u, 16u, false, false, 12288u},
            {"sram_16k",  "d.lin_s96a_q8_sram_16k", 8u, 16u, false, false, 16384u},
            {"sram_24k",  "d.lin_s96a_q8_sram_24k", 8u, 16u, false, false, 24576u},
            {"sram_32k",  "d.lin_s96a_q8_sram_32k", 8u, 16u, false, false, 32768u},
        };
      }
      return {};
    };

    std::cerr << "[s96a] device=" << ctx.capabilities().device_name
              << " parity_only=" << parity_only
              << " pool_gib=" << pool_gib
              << " flush_mb=" << flush_mb << "\n";

    std::unique_ptr<MetalBuffer> flush_buf;
    std::unique_ptr<BuiltProfile> flush_prof;
    auto dummy_sink = ctx.make_buffer(64u);
    dummy_sink.zero();
    Json dummy_json = Json::array();

    if (!parity_only) {
      flush_buf = std::make_unique<MetalBuffer>(ctx.make_buffer(flush_bytes));
      flush_buf->zero();
      flush_prof = std::make_unique<BuiltProfile>(
          build_flush_profile(ctx, *flush_buf, flush_n_vec4, params));

      std::cerr << "\n=== Dummy barrier baseline ===\n";
      for (std::uint32_t nd : {8u, 10u, 12u, 18u, 30u, 40u}) {
        auto db = build_dummy_barrier_profile(ctx, dummy_sink, params, nd);
        for (std::uint32_t w = 0; w < 5u; ++w) (void)ctx.replay_icb(db.prof);
        std::vector<double> xs;
        for (std::uint32_t i = 0; i < 25u; ++i) xs.push_back(ctx.replay_icb(db.prof).timing.gpu_ms);
        const Stats st = calc_stats(xs);
        const double us_per = (nd > 1u) ? (st.p50 * 1000.0 / double(nd)) : (st.p50 * 1000.0);
        dummy_json.push_back({{"n_disp", nd}, {"p50_ms", st.p50}, {"us_per_disp", us_per}});
        std::cerr << std::fixed << std::setprecision(4)
                  << "  N=" << std::setw(2) << nd << " p50=" << st.p50
                  << " ms (" << std::setprecision(2) << us_per << " us/disp)\n";
      }
    }

    auto time_cold = [&](const std::vector<BuiltProfile *> &profs) -> Stats {
      for (std::uint32_t w = 0; w < warmups; ++w) {
        (void)ctx.replay_icb(flush_prof->prof);
        (void)ctx.replay_icb(profs[w % profs.size()]->prof);
      }
      std::vector<double> xs;
      xs.reserve(iters);
      for (std::uint32_t i = 0; i < iters; ++i) {
        (void)ctx.replay_icb(flush_prof->prof);
        xs.push_back(ctx.replay_icb(profs[(warmups + i) % profs.size()]->prof).timing.gpu_ms);
      }
      return calc_stats(xs);
    };

    Json report = {
        {"device", ctx.capabilities().device_name},
        {"rows", kRows},
        {"warmups", warmups},
        {"iters", iters},
        {"flush_mb", flush_mb},
        {"pool_gib_target", pool_gib},
        {"dummy_barriers", dummy_json},
        {"families", Json::array()},
    };

    std::uint32_t total_parity = 0u, total_exact = 0u;

    for (const auto &f : families) {
      const double w1l_bytes = weight_bytes_family(f);
      const double w_icb_bytes = w1l_bytes * double(f.icb_layers);
      const std::uint32_t cold_sets =
          parity_only ? 1u : std::max<std::uint32_t>(2u, std::uint32_t(std::ceil(pool_gib * double(1ULL << 30) / w_icb_bytes)));
      const double actual_pool_gib = double(cold_sets) * w_icb_bytes / double(1ULL << 30);

      std::cerr << "\n=== " << f.id
                << " (model_L=" << f.model_layers
                << ", icb_L=" << f.icb_layers
                << ", w1L=" << std::fixed << std::setprecision(3) << (w1l_bytes / 1e6) << " MB"
                << ", pool=" << cold_sets << "x" << f.icb_layers << "L=" << actual_pool_gib << " GiB) ===\n";

      const auto h_x = make_bf16_x(f.k, 100u + f.model_layers * 7u);
      auto d_x = ctx.upload(std::as_bytes(std::span(h_x)));

      const auto vs = variants_for(f);
      const auto occ_vs = occ_variants_for(f);

      Json fam_j = {
          {"id", f.id},
          {"is_hc4", f.is_hc4},
          {"fwht64", f.fwht64},
          {"model_layers", f.model_layers},
          {"icb_layers", f.icb_layers},
          {"k", f.k},
          {"weight_bytes_1l", w1l_bytes},
          {"weight_mb_model", w1l_bytes * double(f.model_layers) / 1e6},
          {"cold_sets", cold_sets},
          {"actual_pool_gib", actual_pool_gib},
          {"probe_91_ms", f.probe_91_ms},
          {"variants", Json::array()},
          {"occupancy", Json::array()},
      };

      if (f.is_hc4) {
        fam_j["hc4_n"] = f.hc4_n;
        fam_j["hc4_bits"] = f.hc4_bits;
        std::array<HostWeight, 4> hw;
        for (std::size_t i = 0; i < 4; ++i) {
          hw[i] = make_host_weight(f.hc4_n[i], f.k, f.hc4_bits[i], 2000u + std::uint32_t(i) * 97u + f.model_layers * 13u);
        }
        std::array<MetalBuffer, 4> outs = {
            ctx.make_buffer(std::size_t(kRows) * f.hc4_n[0] * 2u),
            ctx.make_buffer(std::size_t(kRows) * f.hc4_n[1] * 2u),
            ctx.make_buffer(std::size_t(kRows) * f.hc4_n[2] * 2u),
            ctx.make_buffer(std::size_t(kRows) * f.hc4_n[3] * 2u),
        };
        std::vector<std::vector<Hc4LayerBuf>> pool(cold_sets);
        std::vector<std::vector<Hc4LayerBuf *>> ptrs(cold_sets);
        for (std::uint32_t s = 0; s < cold_sets; ++s) {
          pool[s].reserve(f.icb_layers);
          ptrs[s].reserve(f.icb_layers);
          for (std::uint32_t l = 0; l < f.icb_layers; ++l) {
            Hc4LayerBuf lb{
                .codes = {ctx.upload(std::as_bytes(std::span(hw[0].codes_bns16))),
                          ctx.upload(std::as_bytes(std::span(hw[1].codes_bns16))),
                          ctx.upload(std::as_bytes(std::span(hw[2].codes_bns16))),
                          ctx.upload(std::as_bytes(std::span(hw[3].codes_bns16)))},
                .sb = {ctx.upload(std::as_bytes(std::span(hw[0].sb_bns16))),
                       ctx.upload(std::as_bytes(std::span(hw[1].sb_bns16))),
                       ctx.upload(std::as_bytes(std::span(hw[2].sb_bns16))),
                       ctx.upload(std::as_bytes(std::span(hw[3].sb_bns16)))},
            };
            pool[s].push_back(std::move(lb));
            ptrs[s].push_back(&pool[s].back());
          }
        }
        std::vector<Hc4LayerBuf *> one_ptrs = {ptrs[0][0]};
        auto run_hc4_one = [&](const VariantSpec &v, bool is_occ) -> std::pair<std::array<std::vector<std::byte>, 4>, double> {
          write_param_struct(params, "hc4", AffineNaxHybridConcat4ParamsHost{
              f.hc4_n[0], f.hc4_n[1], f.hc4_n[2], f.hc4_n[3], f.k, kRows, pack_hc4_bits(f.hc4_bits), 0u});
          for (auto &o : outs) o.zero();
          auto p1 = build_hc4_profile(ctx, f.id + "." + v.label + ".par", v.pipe_key, f, v.sk, one_ptrs, d_x, outs, params, 64u);
          (void)ctx.replay_icb(p1.prof);
          std::array<std::vector<std::byte>, 4> snap = {
              outs[0].read(0, outs[0].size()), outs[1].read(0, outs[1].size()),
              outs[2].read(0, outs[2].size()), outs[3].read(0, outs[3].size())};
          double p50_ms = 0.0;
          if (!parity_only) {
            std::vector<BuiltProfile> bps;
            std::vector<BuiltProfile *> bptrs;
            bps.reserve(cold_sets); bptrs.reserve(cold_sets);
            for (std::uint32_t s = 0; s < cold_sets; ++s) {
              bps.push_back(build_hc4_profile(ctx, f.id + "." + (is_occ ? "o." : "v.") + v.label + ".s" + std::to_string(s),
                                              v.pipe_key, f, v.sk, ptrs[s], d_x, outs, params, 64u));
              bptrs.push_back(&bps.back());
            }
            p50_ms = time_cold(bptrs).p50;
          }
          return {snap, p50_ms};
        };

        std::array<std::vector<std::byte>, 4> ref_out;
        std::vector<double> t_p1(vs.size(), 0.0), t_p2(vs.size(), 0.0);
        std::vector<ParityMetrics> pms(vs.size());
        for (std::size_t idx = 0; idx < vs.size(); ++idx) {
          auto [snap, ms] = run_hc4_one(vs[idx], false);
          t_p1[idx] = ms;
          if (idx == 0u) ref_out = std::move(snap);
          ParityMetrics worst{true, 0.0, 0u, 1.0, true};
          for (std::size_t o = 0; o < 4; ++o) {
            auto m = compare_bf16(ref_out[o], idx == 0u ? ref_out[o] : snap[o]);
            if (!m.all_finite) {
              const auto *hp = reinterpret_cast<const std::uint16_t *>(ref_out[o].data());
              std::size_t nf = 0u;
              std::uint16_t first_h = 0u;
              std::size_t first_i = 0u;
              for (std::size_t ii = 0; ii < ref_out[o].size() / 2u; ++ii) {
                if (!std::isfinite(bf16_to_float(hp[ii]))) {
                  if (nf == 0u) { first_h = hp[ii]; first_i = ii; }
                  ++nf;
                }
              }
              std::cerr << "  [NF] " << f.id << " " << vs[idx].label << " out=" << o
                        << " nf=" << nf << "/" << (ref_out[o].size() / 2u)
                        << " first_i=" << first_i << " hex=0x" << std::hex << first_h << std::dec << "\n";
            }
            worst.exact_memcmp &= m.exact_memcmp;
            worst.all_finite &= m.all_finite;
            worst.max_abs = std::max(worst.max_abs, m.max_abs);
            worst.max_ulp = std::max(worst.max_ulp, m.max_ulp);
            worst.cos_sim = std::min(worst.cos_sim, m.cos_sim);
          }
          require(worst.all_finite && worst.cos_sim >= 0.999,
                  f.id + " parity fail on " + vs[idx].label +
                  " finite=" + std::to_string(worst.all_finite) +
                  " cos=" + std::to_string(worst.cos_sim) +
                  " max_abs=" + std::to_string(worst.max_abs));
          pms[idx] = worst;
          ++total_parity;
          if (worst.exact_memcmp) ++total_exact;
        }
        if (!parity_only) {
          for (std::size_t k = vs.size(); k > 0u; --k) {
            const std::size_t idx = k - 1u;
            t_p2[idx] = run_hc4_one(vs[idx], false).second;
          }
        }
        const double prod_ms = 0.5 * (t_p1[0] + t_p2[0]);
        for (std::size_t idx = 0; idx < vs.size(); ++idx) {
          const double ms_icb = 0.5 * (t_p1[idx] + t_p2[idx]);
          const double us_1l = parity_only ? 0.0 : (ms_icb * 1000.0 / double(f.icb_layers));
          const double ms_model = parity_only ? 0.0 : (us_1l * double(f.model_layers) * 1e-3);
          const double d_model = parity_only ? 0.0 : (ms_model - (prod_ms * double(f.model_layers) / double(f.icb_layers)));
          const double tot_bw = us_1l > 0.0 ? (w1l_bytes / (us_1l * 1e-3) / 1e6) : 0.0;
          const double net_bw = us_1l > 0.0 ? (w1l_bytes / std::max(0.5, us_1l - kDummyBarUs) / 1e3) : 0.0;
          const double net_bw_gbs = us_1l > 0.0 ? (w1l_bytes / (std::max(0.5, us_1l - kDummyBarUs) * 1e-6) / 1e9) : 0.0;
          (void)net_bw;
          const double tot_bw_gbs = us_1l > 0.0 ? (w1l_bytes / (us_1l * 1e-6) / 1e9) : 0.0;
          const std::string reg_str = parity_only ? "n/a" : classify_regime(us_1l, tot_bw_gbs, net_bw_gbs);
          fam_j["variants"].push_back({
              {"label", vs[idx].label}, {"fn", vs[idx].pipe_key}, {"is_prod", vs[idx].is_prod},
              {"sram_bytes", vs[idx].sram_bytes},
              {"exact_memcmp", pms[idx].exact_memcmp}, {"max_abs", pms[idx].max_abs},
              {"max_ulp", pms[idx].max_ulp}, {"cos_sim", pms[idx].cos_sim},
              {"p1_ms", t_p1[idx]}, {"p2_ms", t_p2[idx]},
              {"us_1l", us_1l}, {"model_ms", ms_model}, {"delta_model_ms", d_model},
              {"total_bw_gbs", tot_bw_gbs}, {"net_bw_gbs", net_bw_gbs}, {"regime", reg_str},
          });
          std::cerr << std::fixed << std::setprecision(2)
                    << "  " << std::setw(26) << vs[idx].label
                    << " | 1L=" << std::setw(6) << us_1l << " us"
                    << " mod=" << std::setprecision(4) << std::setw(7) << ms_model << " ms"
                    << " (d=" << std::showpos << d_model << std::noshowpos << ")"
                    << " | tot=" << std::setprecision(1) << std::setw(6) << tot_bw_gbs
                    << " net=" << std::setw(6) << net_bw_gbs << " GB/s"
                    << " | " << (pms[idx].exact_memcmp ? "E" : "N")
                    << " " << reg_str << "\n";
          (void)tot_bw;
        }
        // Occupancy sweep
        if (!occ_vs.empty()) {
          std::vector<double> o_p1(occ_vs.size(), 0.0), o_p2(occ_vs.size(), 0.0);
          for (std::size_t idx = 0; idx < occ_vs.size(); ++idx) {
            auto [snap, ms] = run_hc4_one(occ_vs[idx], true);
            o_p1[idx] = ms;
            for (std::size_t o = 0; o < 4; ++o) {
              auto m = compare_bf16(ref_out[o], snap[o]);
              require(m.exact_memcmp, f.id + " diag occ memcmp fail on " + occ_vs[idx].label);
            }
            ++total_parity; ++total_exact;
          }
          if (!parity_only) {
            for (std::size_t k = occ_vs.size(); k > 0u; --k) {
              const std::size_t idx = k - 1u;
              o_p2[idx] = run_hc4_one(occ_vs[idx], true).second;
            }
            const double o_base = 0.5 * (o_p1[0] + o_p2[0]);
            std::cerr << "  --- Occupancy SRAM sweep (" << f.id << ") ---\n";
            for (std::size_t idx = 0; idx < occ_vs.size(); ++idx) {
              const double om = 0.5 * (o_p1[idx] + o_p2[idx]);
              const double us_1l = om * 1000.0 / double(f.icb_layers);
              const double d_ms = (om - o_base) * double(f.model_layers) / double(f.icb_layers);
              fam_j["occupancy"].push_back({
                  {"label", occ_vs[idx].label}, {"sram_bytes", occ_vs[idx].sram_bytes},
                  {"p1_ms", o_p1[idx]}, {"p2_ms", o_p2[idx]},
                  {"us_1l", us_1l}, {"model_ms", us_1l * double(f.model_layers) * 1e-3},
                  {"delta_model_ms", d_ms}, {"exact_memcmp", true},
              });
              std::cerr << std::fixed << std::setprecision(2)
                        << "    " << std::setw(10) << occ_vs[idx].label
                        << " (" << std::setw(5) << occ_vs[idx].sram_bytes << " B)"
                        << " | 1L=" << std::setw(6) << us_1l << " us"
                        << " mod=" << std::setprecision(4) << (us_1l * double(f.model_layers) * 1e-3)
                        << " ms (d=" << std::showpos << d_ms << std::noshowpos << ")\n";
            }
          }
        }
      } else {
        fam_j["n"] = f.n;
        fam_j["bits"] = f.bits;
        const HostWeight hw = make_host_weight(f.n, f.k, f.bits, 3000u + f.model_layers * 17u + f.bits * 3u);
        std::vector<std::uint8_t> codes32;
        std::vector<std::uint32_t> sb32;
        repack_bns16_to_bns32(hw, codes32, sb32);
        auto d_out = ctx.make_buffer(std::size_t(kRows) * f.n * 2u);

        std::vector<std::vector<SingleLayerBuf>> pool16(cold_sets), pool32(cold_sets);
        std::vector<std::vector<SingleLayerBuf *>> ptrs16(cold_sets), ptrs32(cold_sets);
        for (std::uint32_t s = 0; s < cold_sets; ++s) {
          pool16[s].reserve(f.icb_layers); ptrs16[s].reserve(f.icb_layers);
          pool32[s].reserve(f.icb_layers); ptrs32[s].reserve(f.icb_layers);
          for (std::uint32_t l = 0; l < f.icb_layers; ++l) {
            pool16[s].push_back({ctx.upload(std::as_bytes(std::span(hw.codes_bns16))),
                                 ctx.upload(std::as_bytes(std::span(hw.sb_bns16)))});
            ptrs16[s].push_back(&pool16[s].back());
            pool32[s].push_back({ctx.upload(std::as_bytes(std::span(codes32))),
                                 ctx.upload(std::as_bytes(std::span(sb32)))});
            ptrs32[s].push_back(&pool32[s].back());
          }
        }
        std::vector<SingleLayerBuf *> one16 = {ptrs16[0][0]}, one32 = {ptrs32[0][0]};

        auto run_single_one = [&](const VariantSpec &v, bool is_occ) -> std::pair<std::vector<std::byte>, double> {
          write_param_struct(params, "lin", AffineNaxParamsHost{f.n, f.k, kRows, kRows, 0u, v.sk});
          d_out.zero();
          auto &one_p = v.use_bns32 ? one32 : one16;
          auto &all_p = v.use_bns32 ? ptrs32 : ptrs16;
          auto p1 = build_single_profile_g(ctx, f.id + "." + v.label + ".par", v.pipe_key,
                                           f.n, f.k, v.sk, v.bn_compute, one_p, d_x, d_out, params, 0u);
          (void)ctx.replay_icb(p1.prof);
          auto snap = d_out.read(0, d_out.size());
          double p50_ms = 0.0;
          if (!parity_only) {
            std::vector<BuiltProfile> bps;
            std::vector<BuiltProfile *> bptrs;
            bps.reserve(cold_sets); bptrs.reserve(cold_sets);
            for (std::uint32_t s = 0; s < cold_sets; ++s) {
              bps.push_back(build_single_profile_g(ctx, f.id + "." + (is_occ ? "o." : "v.") + v.label + ".s" + std::to_string(s),
                                                   v.pipe_key, f.n, f.k, v.sk, v.bn_compute, all_p[s], d_x, d_out, params, 0u));
              bptrs.push_back(&bps.back());
            }
            p50_ms = time_cold(bptrs).p50;
          }
          return {snap, p50_ms};
        };

        std::vector<std::byte> ref_out;
        std::vector<double> t_p1(vs.size(), 0.0), t_p2(vs.size(), 0.0);
        std::vector<ParityMetrics> pms(vs.size());
        for (std::size_t idx = 0; idx < vs.size(); ++idx) {
          auto [snap, ms] = run_single_one(vs[idx], false);
          t_p1[idx] = ms;
          if (idx == 0u) ref_out = snap;
          auto m = compare_bf16(ref_out, snap);
          require(m.all_finite && m.cos_sim >= 0.999, f.id + " parity fail on " + vs[idx].label +
                  " cos=" + std::to_string(m.cos_sim) + " max_abs=" + std::to_string(m.max_abs));
          pms[idx] = m;
          ++total_parity;
          if (m.exact_memcmp) ++total_exact;
        }
        if (!parity_only) {
          for (std::size_t k = vs.size(); k > 0u; --k) {
            const std::size_t idx = k - 1u;
            t_p2[idx] = run_single_one(vs[idx], false).second;
          }
        }
        const double prod_ms = 0.5 * (t_p1[0] + t_p2[0]);
        for (std::size_t idx = 0; idx < vs.size(); ++idx) {
          const double ms_icb = 0.5 * (t_p1[idx] + t_p2[idx]);
          const double us_1l = parity_only ? 0.0 : (ms_icb * 1000.0 / double(f.icb_layers));
          const double ms_model = parity_only ? 0.0 : (us_1l * double(f.model_layers) * 1e-3);
          const double d_model = parity_only ? 0.0 : (ms_model - (prod_ms * double(f.model_layers) / double(f.icb_layers)));
          const double tot_bw_gbs = us_1l > 0.0 ? (w1l_bytes / (us_1l * 1e-6) / 1e9) : 0.0;
          const double net_bw_gbs = us_1l > 0.0 ? (w1l_bytes / (std::max(0.5, us_1l - kDummyBarUs) * 1e-6) / 1e9) : 0.0;
          const std::string reg_str = parity_only ? "n/a" : classify_regime(us_1l, tot_bw_gbs, net_bw_gbs);
          fam_j["variants"].push_back({
              {"label", vs[idx].label}, {"fn", vs[idx].pipe_key}, {"is_prod", vs[idx].is_prod},
              {"sram_bytes", vs[idx].sram_bytes}, {"use_bns32", vs[idx].use_bns32},
              {"exact_memcmp", pms[idx].exact_memcmp}, {"max_abs", pms[idx].max_abs},
              {"max_ulp", pms[idx].max_ulp}, {"cos_sim", pms[idx].cos_sim},
              {"p1_ms", t_p1[idx]}, {"p2_ms", t_p2[idx]},
              {"us_1l", us_1l}, {"model_ms", ms_model}, {"delta_model_ms", d_model},
              {"total_bw_gbs", tot_bw_gbs}, {"net_bw_gbs", net_bw_gbs}, {"regime", reg_str},
          });
          std::cerr << std::fixed << std::setprecision(2)
                    << "  " << std::setw(26) << vs[idx].label
                    << " | 1L=" << std::setw(6) << us_1l << " us"
                    << " mod=" << std::setprecision(4) << std::setw(7) << ms_model << " ms"
                    << " (d=" << std::showpos << d_model << std::noshowpos << ")"
                    << " | tot=" << std::setprecision(1) << std::setw(6) << tot_bw_gbs
                    << " net=" << std::setw(6) << net_bw_gbs << " GB/s"
                    << " | " << (pms[idx].exact_memcmp ? "E" : "N")
                    << "(ulp=" << pms[idx].max_ulp << ") " << reg_str << "\n";
        }
        if (!occ_vs.empty()) {
          std::vector<double> o_p1(occ_vs.size(), 0.0), o_p2(occ_vs.size(), 0.0);
          for (std::size_t idx = 0; idx < occ_vs.size(); ++idx) {
            auto [snap, ms] = run_single_one(occ_vs[idx], true);
            o_p1[idx] = ms;
            auto m = compare_bf16(ref_out, snap);
            require(m.exact_memcmp, f.id + " diag occ memcmp fail on " + occ_vs[idx].label);
            ++total_parity; ++total_exact;
          }
          if (!parity_only) {
            for (std::size_t k = occ_vs.size(); k > 0u; --k) {
              const std::size_t idx = k - 1u;
              o_p2[idx] = run_single_one(occ_vs[idx], true).second;
            }
            const double o_base = 0.5 * (o_p1[0] + o_p2[0]);
            std::cerr << "  --- Occupancy SRAM sweep (" << f.id << ") ---\n";
            for (std::size_t idx = 0; idx < occ_vs.size(); ++idx) {
              const double om = 0.5 * (o_p1[idx] + o_p2[idx]);
              const double us_1l = om * 1000.0 / double(f.icb_layers);
              const double d_ms = (om - o_base) * double(f.model_layers) / double(f.icb_layers);
              fam_j["occupancy"].push_back({
                  {"label", occ_vs[idx].label}, {"sram_bytes", occ_vs[idx].sram_bytes},
                  {"p1_ms", o_p1[idx]}, {"p2_ms", o_p2[idx]},
                  {"us_1l", us_1l}, {"model_ms", us_1l * double(f.model_layers) * 1e-3},
                  {"delta_model_ms", d_ms}, {"exact_memcmp", true},
              });
              std::cerr << std::fixed << std::setprecision(2)
                        << "    " << std::setw(10) << occ_vs[idx].label
                        << " (" << std::setw(5) << occ_vs[idx].sram_bytes << " B)"
                        << " | 1L=" << std::setw(6) << us_1l << " us"
                        << " mod=" << std::setprecision(4) << (us_1l * double(f.model_layers) * 1e-3)
                        << " ms (d=" << std::showpos << d_ms << std::noshowpos << ")\n";
            }
          }
        }
      }
      report["families"].push_back(std::move(fam_j));
    }

    report["total_parity"] = total_parity;
    report["total_exact"] = total_exact;
    if (!json_out.empty()) {
      std::ofstream ofs(json_out);
      ofs << report.dump(2) << "\n";
      std::cerr << "[s96a] wrote " << json_out << "\n";
    }
    std::cerr << "[s96a] DONE: parity_ok=" << total_parity
              << " exact_memcmp=" << total_exact << "\n";
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << ex.what() << "\n";
    return 1;
  }
}
