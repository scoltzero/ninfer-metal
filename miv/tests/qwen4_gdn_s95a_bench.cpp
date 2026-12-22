// Standalone diagnostic microbenchmark for Stage 9 Step 9-5a:
// omlx_m5_q4_gdn_verify_tree8_s8_deferred cache sensitivity, occupancy
// sensitivity (TG SRAM & GPR), and internal time breakdown.
#include "omlx_m5/metal.h"
#include "../kernels/spec_tree_shared.h"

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

constexpr std::uint32_t kLayers = 30u;
constexpr std::uint32_t kKeyHeads = 16u;
constexpr std::uint32_t kValHeads = 32u;
constexpr std::uint32_t kKeyDim = 128u;
constexpr std::uint32_t kValDim = 128u;
constexpr std::uint32_t kConvWidth = 2u * kKeyHeads * kKeyDim + kValHeads * kValDim; // 8192
constexpr std::uint32_t kConvKernel = 4u;
constexpr std::uint32_t kTokens = 8u;
constexpr std::uint32_t kKeyWidth = kKeyHeads * kKeyDim;  // 2048
constexpr std::uint32_t kValWidth = kValHeads * kValDim;  // 4096

// Exact buffer sizes matching miv/src/qwen_forward.cpp for Qwen4-35B-A3B.
constexpr std::size_t kQkvBytes = std::size_t(kTokens) * kConvWidth * 2u;         // 131,072
constexpr std::size_t kConvWBytes = std::size_t(kConvWidth) * kConvKernel * 2u;   // 65,536
constexpr std::size_t kHistBytes = 3u * std::size_t(kConvWidth) * 2u;             // 49,152
constexpr std::size_t kABytes = std::size_t(kTokens) * kValHeads * 2u;            // 512
constexpr std::size_t kBBytes = std::size_t(kTokens) * kValHeads * 2u;            // 512
constexpr std::size_t kALogBytes = std::size_t(kValHeads) * 2u;                   // 64
constexpr std::size_t kDtBiasBytes = std::size_t(kValHeads) * 2u;                 // 64
constexpr std::size_t kStateBytes = std::size_t(kValHeads) * kValDim * kKeyDim * 4u; // 2,097,152 (2 MiB)
constexpr std::size_t kZBytes = std::size_t(kTokens) * kValWidth * 2u;            // 65,536
constexpr std::size_t kNormWBytes = std::size_t(kValDim) * 2u;                    // 256
constexpr std::size_t kOutBytes = std::size_t(kTokens) * kValWidth * 2u;          // 65,536
constexpr std::size_t kReplayQkvBytes = 2u * 16u * std::size_t(kConvWidth) * 2u;  // 524,288
constexpr std::size_t kReplayKeysBytes = 2u * 16u * std::size_t(kKeyWidth) * 4u;  // 262,144
constexpr std::size_t kReplayDecBytes = 2u * 16u * std::size_t(kValHeads) * 4u;   // 4,096 (alloc 8,192 in prod)
constexpr std::size_t kReplayDecAlloc = 8192u;
constexpr std::size_t kReplayDelBytes = 2u * 16u * std::size_t(kValWidth) * 4u;   // 524,288
constexpr std::size_t kRecScratchBytes = 196608u;
constexpr std::size_t kDoneBytes = 8192u;
constexpr std::size_t kTreeRowsBytes = 8u * sizeof(SpecTreeRow);                  // 64
constexpr std::size_t kAccPathBytes = 32u * sizeof(std::uint32_t);                // 128

constexpr double kStateBytesReadOnly30L = double(kLayers) * double(kStateBytes);        // 62.91456 MB
constexpr double kStateBytesRW30L = double(kLayers) * double(kStateBytes) * 2.0;        // 125.82912 MB

struct GdnLayerParamsHost {
  std::uint32_t key_heads = kKeyHeads;
  std::uint32_t value_heads = kValHeads;
  std::uint32_t key_dim = kKeyDim;
  std::uint32_t value_dim = kValDim;
  std::uint32_t conv_width = kConvWidth;
  std::uint32_t conv_kernel = kConvKernel;
  std::uint32_t tokens = kTokens;
  float epsilon = 1.0e-6f;
};
static_assert(sizeof(GdnLayerParamsHost) == 32);

void require(bool ok, const std::string &msg) {
  if (!ok) {
    throw std::runtime_error("S95A-BENCH FAIL: " + msg);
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

inline float det_f32(std::uint32_t seed, std::uint32_t i, float amp) {
  const std::int32_t r = std::int32_t(det_hash(seed, i) % 2001u) - 1000;
  return float(r) * (amp * 0.001f);
}

inline std::uint16_t float_to_bf16(float v) {
  std::uint32_t bits = 0u;
  std::memcpy(&bits, &v, 4u);
  const std::uint32_t lsb = (bits >> 16u) & 1u;
  bits += 0x7FFFu + lsb;
  return static_cast<std::uint16_t>(bits >> 16u);
}

struct Stats {
  double p10 = 0.0;
  double p50 = 0.0;
  double p90 = 0.0;
  double mean = 0.0;
  double min = 0.0;
  double max = 0.0;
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
  s.min = v.front();
  s.max = v.back();
  s.p10 = pct(0.10);
  s.p50 = pct(0.50);
  s.p90 = pct(0.90);
  s.mean = std::accumulate(v.begin(), v.end(), 0.0) / double(v.size());
  return s;
}

std::vector<SpecTreeRow> make_tree_rows(bool branching) {
  std::vector<SpecTreeRow> rows(kTokens);
  std::array<std::uint16_t, kTokens> parents{};
  if (branching) {
    // Realistic branching DFlash2 tree (8 nodes):
    // 0 (root) <- 1 <- 2 <- 3; 0 <- 4 <- 5; 1 <- 6; 2 <- 7
    parents = {0xFFFFu, 0u, 1u, 2u, 0u, 4u, 1u, 2u};
  } else {
    // Linear chain: 0 -> 1 -> ... -> 7
    parents = {0xFFFFu, 0u, 1u, 2u, 3u, 4u, 5u, 6u};
  }
  for (std::uint32_t i = 0; i < kTokens; ++i) {
    rows[i].parent = parents[i];
    std::uint32_t mask = 1u << i;
    std::uint16_t depth = 0u;
    std::uint16_t cur = parents[i];
    while (cur < kTokens) {
      mask |= (1u << cur);
      ++depth;
      cur = parents[cur];
    }
    rows[i].anc_mask = mask;
    rows[i].depth = depth;
  }
  return rows;
}

struct GdnHostTemplates {
  std::vector<std::uint16_t> qkv;
  std::vector<std::uint16_t> conv_w;
  std::vector<std::uint16_t> hist;
  std::vector<std::uint16_t> a;
  std::vector<std::uint16_t> b;
  std::vector<std::uint16_t> a_log;
  std::vector<std::uint16_t> dt_bias;
  std::vector<float> state0;
  std::vector<std::uint16_t> z;
  std::vector<std::uint16_t> norm_w;
  std::vector<std::uint16_t> replay_qkv;
  std::vector<float> replay_keys;
  std::vector<float> replay_decays;
  std::vector<float> replay_deltas;
  std::vector<std::uint32_t> acc_path;
};

GdnHostTemplates make_templates(std::uint32_t seed) {
  GdnHostTemplates t;
  t.qkv.resize(kQkvBytes / 2u);
  t.conv_w.resize(kConvWBytes / 2u);
  t.hist.resize(kHistBytes / 2u);
  t.a.resize(kABytes / 2u);
  t.b.resize(kBBytes / 2u);
  t.a_log.resize(kALogBytes / 2u);
  t.dt_bias.resize(kDtBiasBytes / 2u);
  t.state0.resize(kStateBytes / 4u);
  t.z.resize(kZBytes / 2u);
  t.norm_w.resize(kNormWBytes / 2u);
  t.replay_qkv.resize(kReplayQkvBytes / 2u);
  t.replay_keys.resize(kReplayKeysBytes / 4u);
  t.replay_decays.resize(kReplayDecAlloc / 4u, 0.75f);
  t.replay_deltas.resize(kReplayDelBytes / 4u);
  t.acc_path.assign(32u, 0u);

  for (std::size_t i = 0; i < t.qkv.size(); ++i)
    t.qkv[i] = float_to_bf16(det_f32(seed + 1u, std::uint32_t(i), 0.12f));
  for (std::size_t i = 0; i < t.conv_w.size(); ++i)
    t.conv_w[i] = float_to_bf16(det_f32(seed + 2u, std::uint32_t(i), 0.08f));
  for (std::size_t i = 0; i < t.hist.size(); ++i)
    t.hist[i] = float_to_bf16(det_f32(seed + 3u, std::uint32_t(i), 0.08f));
  // Choose a, a_log, dt_bias so dec = exp(-exp(a_log) * softplus(a + dt_bias)) is in ~[0.60, 0.85].
  for (std::size_t i = 0; i < t.a.size(); ++i)
    t.a[i] = float_to_bf16(-0.8f + det_f32(seed + 4u, std::uint32_t(i), 0.3f));
  for (std::size_t i = 0; i < t.b.size(); ++i)
    t.b[i] = float_to_bf16(det_f32(seed + 5u, std::uint32_t(i), 0.4f));
  for (std::size_t i = 0; i < t.a_log.size(); ++i)
    t.a_log[i] = float_to_bf16(-0.7f + det_f32(seed + 6u, std::uint32_t(i), 0.2f));
  for (std::size_t i = 0; i < t.dt_bias.size(); ++i)
    t.dt_bias[i] = float_to_bf16(0.2f + det_f32(seed + 7u, std::uint32_t(i), 0.1f));
  for (std::size_t i = 0; i < t.state0.size(); ++i)
    t.state0[i] = det_f32(seed + 8u, std::uint32_t(i), 0.04f);
  for (std::size_t i = 0; i < t.z.size(); ++i)
    t.z[i] = float_to_bf16(det_f32(seed + 9u, std::uint32_t(i), 0.3f));
  for (std::size_t i = 0; i < t.norm_w.size(); ++i)
    t.norm_w[i] = float_to_bf16(0.8f + det_f32(seed + 10u, std::uint32_t(i), 0.15f));
  for (std::size_t i = 0; i < t.replay_qkv.size(); ++i)
    t.replay_qkv[i] = float_to_bf16(det_f32(seed + 11u, std::uint32_t(i), 0.06f));
  for (std::size_t i = 0; i < t.replay_keys.size(); ++i)
    t.replay_keys[i] = det_f32(seed + 12u, std::uint32_t(i), 0.03f);
  for (std::size_t i = 0; i < t.replay_decays.size(); ++i)
    t.replay_decays[i] = 0.65f + 0.18f * float(det_hash(seed + 13u, std::uint32_t(i)) % 1001u) * 0.001f;
  for (std::size_t i = 0; i < t.replay_deltas.size(); ++i)
    t.replay_deltas[i] = det_f32(seed + 14u, std::uint32_t(i), 0.03f);
  // read_slot = 0: valid accepted path nodes [0, 1, 2, 3, 4, 5, 6, 7]
  for (std::uint32_t i = 0; i < 16u; ++i) {
    t.acc_path[i] = i & 7u;
    t.acc_path[16u + i] = i & 7u;
  }
  return t;
}

struct LayerBufs {
  MetalBuffer qkv;
  MetalBuffer conv_w;
  MetalBuffer hist;
  MetalBuffer a;
  MetalBuffer b;
  MetalBuffer a_log;
  MetalBuffer dt_bias;
  MetalBuffer state0;
  MetalBuffer z;
  MetalBuffer norm_w;
  MetalBuffer output;
  MetalBuffer replay_qkv;
  MetalBuffer replay_keys;
  MetalBuffer replay_decays;
  MetalBuffer replay_deltas;
};

LayerBufs alloc_layer(MetalContext &ctx, const GdnHostTemplates &t) {
  LayerBufs lb{
      .qkv = ctx.upload(std::as_bytes(std::span(t.qkv))),
      .conv_w = ctx.upload(std::as_bytes(std::span(t.conv_w))),
      .hist = ctx.upload(std::as_bytes(std::span(t.hist))),
      .a = ctx.upload(std::as_bytes(std::span(t.a))),
      .b = ctx.upload(std::as_bytes(std::span(t.b))),
      .a_log = ctx.upload(std::as_bytes(std::span(t.a_log))),
      .dt_bias = ctx.upload(std::as_bytes(std::span(t.dt_bias))),
      .state0 = ctx.upload(std::as_bytes(std::span(t.state0))),
      .z = ctx.upload(std::as_bytes(std::span(t.z))),
      .norm_w = ctx.upload(std::as_bytes(std::span(t.norm_w))),
      .output = ctx.make_buffer(kOutBytes),
      .replay_qkv = ctx.upload(std::as_bytes(std::span(t.replay_qkv))),
      .replay_keys = ctx.upload(std::as_bytes(std::span(t.replay_keys))),
      .replay_decays = ctx.upload(std::as_bytes(std::span(t.replay_decays))),
      .replay_deltas = ctx.upload(std::as_bytes(std::span(t.replay_deltas))),
  };
  lb.output.zero();
  return lb;
}

void reset_layer_outputs(LayerBufs &lb, const GdnHostTemplates &t) {
  lb.state0.write(std::as_bytes(std::span(t.state0)), 0);
  lb.output.zero();
  lb.replay_qkv.write(std::as_bytes(std::span(t.replay_qkv)), 0);
  lb.replay_keys.write(std::as_bytes(std::span(t.replay_keys)), 0);
  lb.replay_decays.write(std::as_bytes(std::span(t.replay_decays)), 0);
  lb.replay_deltas.write(std::as_bytes(std::span(t.replay_deltas)), 0);
}

bool all_finite_f32(const std::vector<std::byte> &bytes) {
  const std::size_t n = bytes.size() / 4u;
  const auto *p = reinterpret_cast<const float *>(bytes.data());
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(p[i])) return false;
  }
  return true;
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

const char *dp_key_for(std::uint32_t pending_n) {
  if (pending_n == 0u) return "dp0";
  if (pending_n == 3u) return "dp3";
  if (pending_n == 5u) return "dp5";
  throw std::runtime_error("unsupported pending_n");
}

std::size_t dp_offset_for(std::uint32_t pending_n) {
  if (pending_n == 0u) return 64u;
  if (pending_n == 3u) return 80u;
  if (pending_n == 5u) return 96u;
  throw std::runtime_error("unsupported pending_n");
}

// Build a 30-dispatch ICB profile for one set of layers (either 30 distinct or 1 reused 30x).
struct BuiltProfile {
  std::unique_ptr<MetalCommandPlan> plan;
  MetalIcbProfile prof;
};

BuiltProfile build_gdn_profile(
    MetalContext &ctx,
    const std::string &tag,
    const std::string &pipe_key,
    const std::vector<LayerBufs *> &layer_ptrs,
    MetalBuffer &rec_scratch,
    MetalBuffer &done_buf,
    MetalBuffer &tree_rows,
    MetalBuffer &acc_path,
    MetalParameterTable &params,
    std::uint32_t pending_n) {
  std::vector<MetalBufferBinding> binds;
  std::vector<MetalDispatchDescriptor> ds;
  const std::uint32_t nl = std::uint32_t(layer_ptrs.size());
  binds.reserve(4u + std::size_t(nl) * 15u);
  ds.reserve(nl);

  binds.push_back({0u, &rec_scratch, 0});
  binds.push_back({1u, &done_buf, 0});
  binds.push_back({2u, &tree_rows, 0});
  binds.push_back({3u, &acc_path, 0});

  const std::size_t dp_off = dp_offset_for(pending_n);
  for (std::uint32_t l = 0; l < nl; ++l) {
    LayerBufs *lb = layer_ptrs[l];
    const std::uint32_t b = 4u + l * 15u;
    binds.push_back({b + 0u,  &lb->qkv, 0});
    binds.push_back({b + 1u,  &lb->conv_w, 0});
    binds.push_back({b + 2u,  &lb->hist, 0});
    binds.push_back({b + 3u,  &lb->a, 0});
    binds.push_back({b + 4u,  &lb->b, 0});
    binds.push_back({b + 5u,  &lb->a_log, 0});
    binds.push_back({b + 6u,  &lb->dt_bias, 0});
    binds.push_back({b + 7u,  &lb->state0, 0});
    binds.push_back({b + 8u,  &lb->z, 0});
    binds.push_back({b + 9u,  &lb->norm_w, 0});
    binds.push_back({b + 10u, &lb->output, 0});
    binds.push_back({b + 11u, &lb->replay_qkv, 0});
    binds.push_back({b + 12u, &lb->replay_keys, 0});
    binds.push_back({b + 13u, &lb->replay_decays, 0});
    binds.push_back({b + 14u, &lb->replay_deltas, 0});

    ds.push_back({
        .pipeline_key = pipe_key,
        .kind = MetalDispatchKind::threads,
        .barrier_before = (l != 0u),
        .grid = {.width = 8ULL * 128ULL, .height = kValHeads, .depth = 1u},
        .threads_per_threadgroup = {.width = 128u, .height = 1u, .depth = 1u},
        .resources = {
            {0u,  b + 0u,  kQkvBytes},
            {1u,  b + 1u,  kConvWBytes},
            {2u,  b + 2u,  kHistBytes},
            {3u,  b + 3u,  kABytes},
            {4u,  b + 4u,  kBBytes},
            {5u,  b + 5u,  kALogBytes},
            {6u,  b + 6u,  kDtBiasBytes},
            {7u,  b + 7u,  kStateBytes},
            {8u,  b + 8u,  kZBytes},
            {9u,  b + 9u,  kNormWBytes},
            {10u, b + 10u, kOutBytes},
            {11u, b + 11u, kReplayQkvBytes},
            {12u, b + 12u, kReplayKeysBytes},
            {13u, b + 13u, kReplayDecAlloc},
            {14u, b + 14u, kReplayDelBytes},
            {15u, 0u,      kRecScratchBytes},
            {16u, 1u,      kDoneBytes},
            {17u, 2u,      kTreeRowsBytes},
            {18u, 3u,      kAccPathBytes},
        },
        .dynamic_arguments = {
            {19u, 0u,     sizeof(GdnLayerParamsHost)},
            {20u, dp_off, sizeof(GdnTreeDeferredParams)},
        },
    });
  }

  auto plan = std::make_unique<MetalCommandPlan>(ctx.prepare_command_plan({
      .key = "s95a." + tag,
      .icb_qualified = true,
      .dispatches = std::move(ds),
      .ranges = {{"full", 0u, nl}},
  }));
  auto prof = ctx.prepare_icb_profile(
      plan->key(), {.plan = plan.get(), .bindings = binds, .parameters = &params});
  return BuiltProfile{std::move(plan), std::move(prof)};
}

BuiltProfile build_state_rw_profile(
    MetalContext &ctx,
    const std::string &tag,
    const std::vector<LayerBufs *> &layer_ptrs,
    MetalBuffer &sink,
    MetalParameterTable &params,
    std::uint32_t pending_n) {
  std::vector<MetalBufferBinding> binds;
  std::vector<MetalDispatchDescriptor> ds;
  const std::uint32_t nl = std::uint32_t(layer_ptrs.size());
  binds.push_back({0u, &sink, 0});
  const std::size_t dp_off = dp_offset_for(pending_n);
  for (std::uint32_t l = 0; l < nl; ++l) {
    binds.push_back({1u + l, &layer_ptrs[l]->state0, 0});
    ds.push_back({
        .pipeline_key = "s95a.state_rw_floor",
        .kind = MetalDispatchKind::threads,
        .barrier_before = (l != 0u),
        .grid = {.width = 8ULL * 128ULL, .height = kValHeads, .depth = 1u},
        .threads_per_threadgroup = {.width = 128u, .height = 1u, .depth = 1u},
        .resources = {
            {0u, 1u + l, kStateBytes},
            {1u, 0u,     sink.size()},
        },
        .dynamic_arguments = {
            {2u, 0u,     sizeof(GdnLayerParamsHost)},
            {3u, dp_off, sizeof(GdnTreeDeferredParams)},
        },
    });
  }
  auto plan = std::make_unique<MetalCommandPlan>(ctx.prepare_command_plan({
      .key = "s95a.rw." + tag,
      .icb_qualified = true,
      .dispatches = std::move(ds),
      .ranges = {{"full", 0u, nl}},
  }));
  auto prof = ctx.prepare_icb_profile(
      plan->key(), {.plan = plan.get(), .bindings = binds, .parameters = &params});
  return BuiltProfile{std::move(plan), std::move(prof)};
}

BuiltProfile build_flush_profile(
    MetalContext &ctx,
    MetalBuffer &flush_buf,
    std::uint32_t n_vec4,
    MetalParameterTable &params) {
  std::vector<MetalBufferBinding> binds = {{0u, &flush_buf, 0}};
  std::vector<MetalDispatchDescriptor> ds = {{
      .pipeline_key = "s95a.l2_flush",
      .kind = MetalDispatchKind::threads,
      .barrier_before = false,
      .grid = {.width = std::uint64_t(n_vec4), .height = 1u, .depth = 1u},
      .threads_per_threadgroup = {.width = 256u, .height = 1u, .depth = 1u},
      .resources = {{0u, 0u, flush_buf.size()}},
      .dynamic_arguments = {{1u, 112u, 4u}},
  }};
  auto plan = std::make_unique<MetalCommandPlan>(ctx.prepare_command_plan({
      .key = "s95a.l2_flush.plan",
      .icb_qualified = true,
      .dispatches = std::move(ds),
      .ranges = {{"full", 0u, 1u}},
  }));
  auto prof = ctx.prepare_icb_profile(
      plan->key(), {.plan = plan.get(), .bindings = binds, .parameters = &params});
  return BuiltProfile{std::move(plan), std::move(prof)};
}

BuiltProfile build_dummy_barrier_profile(
    MetalContext &ctx,
    MetalBuffer &sink,
    MetalParameterTable &params,
    std::uint32_t n_dispatches,
    bool with_barriers) {
  std::vector<MetalBufferBinding> binds = {{0u, &sink, 0}};
  std::vector<MetalDispatchDescriptor> ds;
  for (std::uint32_t i = 0; i < n_dispatches; ++i) {
    ds.push_back({
        .pipeline_key = "s95a.dummy_barrier",
        .kind = MetalDispatchKind::threads,
        .barrier_before = with_barriers && (i != 0u),
        .grid = {.width = 1u, .height = 1u, .depth = 1u},
        .threads_per_threadgroup = {.width = 1u, .height = 1u, .depth = 1u},
        .resources = {{0u, 0u, sink.size()}},
        .dynamic_arguments = {{1u, 116u, 4u}},
    });
  }
  auto plan = std::make_unique<MetalCommandPlan>(ctx.prepare_command_plan({
      .key = std::string("s95a.dummy.") + (with_barriers ? "bar" : "nobar"),
      .icb_qualified = true,
      .dispatches = std::move(ds),
      .ranges = {{"full", 0u, n_dispatches}},
  }));
  auto prof = ctx.prepare_icb_profile(
      plan->key(), {.plan = plan.get(), .bindings = binds, .parameters = &params});
  return BuiltProfile{std::move(plan), std::move(prof)};
}

Json stats_to_json(const Stats &s, double state_mb) {
  const double bw_gbs = (s.p50 > 0.0 && state_mb > 0.0) ? (state_mb / s.p50) : 0.0;
  return {
      {"p10_ms", s.p10},
      {"p50_ms", s.p50},
      {"p90_ms", s.p90},
      {"mean_ms", s.mean},
      {"min_ms", s.min},
      {"max_ms", s.max},
      {"us_per_layer_p50", s.p50 * 1000.0 / double(kLayers)},
      {"state_mb", state_mb},
      {"state_bw_gbs_p50", bw_gbs},
      {"state_bw_util_1100_pct", bw_gbs / 1100.0 * 100.0},
  };
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 2) {
      throw std::invalid_argument(
          "usage: omlx_m5_qwen4_gdn_s95a_bench <metallib_dir> [--parity-only] [--warmups N] [--iters N] [--cold-sets N] [--flush-mb N] [--json-out <path>]");
    }
    const std::filesystem::path libs = argv[1];
    bool parity_only = false;
    std::uint32_t warmups = 5u;
    std::uint32_t iters = 25u;
    std::uint32_t cold_sets = 35u;
    std::uint32_t flush_mb = 96u;
    std::string json_out;
    for (int i = 2; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--parity-only") {
        parity_only = true;
      } else if (a == "--warmups" && i + 1 < argc) {
        warmups = std::uint32_t(std::stoul(argv[++i]));
      } else if (a == "--iters" && i + 1 < argc) {
        iters = std::uint32_t(std::stoul(argv[++i]));
      } else if (a == "--cold-sets" && i + 1 < argc) {
        cold_sets = std::uint32_t(std::stoul(argv[++i]));
      } else if (a == "--flush-mb" && i + 1 < argc) {
        flush_mb = std::uint32_t(std::stoul(argv[++i]));
      } else if (a == "--json-out" && i + 1 < argc) {
        json_out = argv[++i];
      } else {
        throw std::invalid_argument("unknown arg: " + a);
      }
    }

    auto ctx = MetalContext::create();
    ctx.register_library({.key = "gdn_layer", .path = (libs / "omlx_m5_gdn_layer.metallib").string()});
    ctx.register_library({.key = "s95a_diag", .path = (libs / "omlx_m5_qwen4_gdn_s95a_diag.metallib").string()});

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

    reg("s95a.ref_prod",       "gdn_layer", "omlx_m5_q4_gdn_verify_tree8_s8_deferred");
    reg("s95a.prod",           "s95a_diag", "gdn_s95a_prod");
    reg("s95a.sram_6688",      "s95a_diag", "gdn_s95a_sram_6688");
    reg("s95a.sram_8k",        "s95a_diag", "gdn_s95a_sram_8k");
    reg("s95a.sram_10k",       "s95a_diag", "gdn_s95a_sram_10k");
    reg("s95a.sram_12k",       "s95a_diag", "gdn_s95a_sram_12k");
    reg("s95a.sram_16k",       "s95a_diag", "gdn_s95a_sram_16k");
    reg("s95a.sram_20k",       "s95a_diag", "gdn_s95a_sram_20k");
    reg("s95a.sram_24k",       "s95a_diag", "gdn_s95a_sram_24k");
    reg("s95a.sram_28k",       "s95a_diag", "gdn_s95a_sram_28k");
    reg("s95a.sram_32k",       "s95a_diag", "gdn_s95a_sram_32k");
    reg("s95a.gpr_high",       "s95a_diag", "gdn_s95a_gpr_high");
    reg("s95a.no_phase2",      "s95a_diag", "gdn_s95a_no_phase2");
    reg("s95a.no_sync_phase2", "s95a_diag", "gdn_s95a_no_sync_phase2");
    reg("s95a.phase0_only",    "s95a_diag", "gdn_s95a_phase0_only");
    reg("s95a.state_rw_floor", "s95a_diag", "gdn_s95a_state_rw_floor");
    reg("s95a.l2_flush",       "s95a_diag", "gdn_s95a_l2_flush");
    reg("s95a.dummy_barrier",  "s95a_diag", "gdn_s95a_dummy_barrier");
    reg("s95a.check_atomic",   "s95a_diag", "gdn_s95a_check_atomic_macro");

    auto params = ctx.make_parameter_table({
        .key = "s95a.params",
        .byte_size = 128u,
        .fields = {
            {.key = "gdn_p",  .offset = 0u,   .size = 32u, .alignment = 16u},
            {.key = "dp0",    .offset = 64u,  .size = 16u, .alignment = 16u},
            {.key = "dp3",    .offset = 80u,  .size = 16u, .alignment = 16u},
            {.key = "dp5",    .offset = 96u,  .size = 16u, .alignment = 16u},
            {.key = "nvec4",  .offset = 112u, .size = 4u,  .alignment = 4u},
            {.key = "tag",    .offset = 116u, .size = 4u,  .alignment = 4u},
        },
    });
    const GdnLayerParamsHost gdn_p{};
    write_param_struct(params, "gdn_p", gdn_p);
    write_param_struct(params, "dp0", GdnTreeDeferredParams{0u, 0u, 1u, kTokens});
    write_param_struct(params, "dp3", GdnTreeDeferredParams{3u, 0u, 1u, kTokens});
    write_param_struct(params, "dp5", GdnTreeDeferredParams{5u, 0u, 1u, kTokens});

    const std::size_t flush_bytes = std::size_t(flush_mb) * 1024u * 1024u;
    const std::uint32_t flush_n_vec4 = std::uint32_t(flush_bytes / 16u);
    write_param_u32(params, "nvec4", flush_n_vec4);
    write_param_u32(params, "tag", 1u);

    auto rec_scratch = ctx.make_buffer(kRecScratchBytes);
    auto done_buf = ctx.make_buffer(kDoneBytes);
    auto sink_buf = ctx.make_buffer(kValHeads * 8u * 4u * 4u);
    auto atomic_flag_buf = ctx.make_buffer(16u);
    rec_scratch.zero();
    done_buf.zero();
    sink_buf.zero();
    atomic_flag_buf.zero();

    // Check __HAVE_PARTIAL_ORDER_ATOMIC__ macro on this GPU/compiler.
    std::uint32_t has_partial_order_atomic = 0u;
    {
      std::vector<MetalBufferBinding> binds = {{0u, &atomic_flag_buf, 0}};
      auto plan = ctx.prepare_command_plan({
          .key = "s95a.check_atomic.plan",
          .icb_qualified = true,
          .dispatches = {{
              .pipeline_key = "s95a.check_atomic",
              .kind = MetalDispatchKind::threads,
              .barrier_before = false,
              .grid = {.width = 1u, .height = 1u, .depth = 1u},
              .threads_per_threadgroup = {.width = 1u, .height = 1u, .depth = 1u},
              .resources = {{0u, 0u, 16u}},
              .dynamic_arguments = {},
          }},
          .ranges = {{"full", 0u, 1u}},
      });
      auto prof = ctx.prepare_icb_profile(
          plan.key(), {.plan = &plan, .bindings = binds, .parameters = nullptr});
      (void)ctx.replay_icb(prof);
      const auto out_b = atomic_flag_buf.read(0, 4u);
      std::memcpy(&has_partial_order_atomic, out_b.data(), 4u);
    }

    std::cerr << "[s95a] device=" << ctx.capabilities().device_name
              << " has_partial_order_atomic=" << has_partial_order_atomic
              << " parity_only=" << parity_only << "\n";

    // Mandatory Parity Suite: memcmp == 0 on ALL 6 output buffers across
    // (branching, linear) x (pending_n = 0, 3).
    const auto tmpl = make_templates(4242u);
    auto parity_layer = alloc_layer(ctx, tmpl);
    const auto rows_branch = make_tree_rows(true);
    const auto rows_linear = make_tree_rows(false);
    auto tree_rows_buf = ctx.upload(std::as_bytes(std::span(rows_branch)));
    auto acc_path_buf = ctx.upload(std::as_bytes(std::span(tmpl.acc_path)));

    const std::vector<const char *> parity_variants = {
        "s95a.prod",
        "s95a.sram_6688",
        "s95a.sram_8k",
        "s95a.sram_10k",
        "s95a.sram_12k",
        "s95a.sram_16k",
        "s95a.sram_20k",
        "s95a.sram_24k",
        "s95a.sram_28k",
        "s95a.sram_32k",
        "s95a.gpr_high",
    };

    std::uint32_t parity_cases = 0u;
    std::uint32_t parity_pass = 0u;
    Json parity_json = Json::array();
    std::vector<LayerBufs *> one_layer_vec = {&parity_layer};

    for (bool branching : {true, false}) {
      const auto &rows = branching ? rows_branch : rows_linear;
      tree_rows_buf.write(std::as_bytes(std::span(rows)), 0);
      for (std::uint32_t pn : {0u, 3u}) {
        const std::string ctx_tag =
            std::string(branching ? "branch" : "linear") + "_p" + std::to_string(pn);
        reset_layer_outputs(parity_layer, tmpl);
        done_buf.zero();
        rec_scratch.zero();
        auto ref_prof = build_gdn_profile(
            ctx, "par.ref." + ctx_tag, "s95a.ref_prod", one_layer_vec,
            rec_scratch, done_buf, tree_rows_buf, acc_path_buf, params, pn);
        (void)ctx.replay_icb(ref_prof.prof);
        const auto ref_state = parity_layer.state0.read(0, kStateBytes);
        const auto ref_out   = parity_layer.output.read(0, kOutBytes);
        const auto ref_rqkv  = parity_layer.replay_qkv.read(0, kReplayQkvBytes);
        const auto ref_rkey  = parity_layer.replay_keys.read(0, kReplayKeysBytes);
        const auto ref_rdec  = parity_layer.replay_decays.read(0, kReplayDecAlloc);
        const auto ref_rdel  = parity_layer.replay_deltas.read(0, kReplayDelBytes);
        require(all_finite_f32(ref_state), "ref state0 non-finite in " + ctx_tag);
        require(all_finite_f32(ref_rkey), "ref replay_keys non-finite in " + ctx_tag);
        require(all_finite_f32(ref_rdel), "ref replay_deltas non-finite in " + ctx_tag);

        for (const char *vk : parity_variants) {
          ++parity_cases;
          reset_layer_outputs(parity_layer, tmpl);
          done_buf.zero();
          rec_scratch.zero();
          auto vp = build_gdn_profile(
              ctx, std::string("par.") + vk + "." + ctx_tag, vk, one_layer_vec,
              rec_scratch, done_buf, tree_rows_buf, acc_path_buf, params, pn);
          (void)ctx.replay_icb(vp.prof);

          const bool eq_state = (std::memcmp(ref_state.data(), parity_layer.state0.read(0, kStateBytes).data(), kStateBytes) == 0);
          const bool eq_out   = (std::memcmp(ref_out.data(),   parity_layer.output.read(0, kOutBytes).data(), kOutBytes) == 0);
          const bool eq_rqkv  = (std::memcmp(ref_rqkv.data(),  parity_layer.replay_qkv.read(0, kReplayQkvBytes).data(), kReplayQkvBytes) == 0);
          const bool eq_rkey  = (std::memcmp(ref_rkey.data(),  parity_layer.replay_keys.read(0, kReplayKeysBytes).data(), kReplayKeysBytes) == 0);
          const bool eq_rdec  = (std::memcmp(ref_rdec.data(),  parity_layer.replay_decays.read(0, kReplayDecAlloc).data(), kReplayDecAlloc) == 0);
          const bool eq_rdel  = (std::memcmp(ref_rdel.data(),  parity_layer.replay_deltas.read(0, kReplayDelBytes).data(), kReplayDelBytes) == 0);
          const bool ok = eq_state && eq_out && eq_rqkv && eq_rkey && eq_rdec && eq_rdel;
          if (ok) ++parity_pass;
          parity_json.push_back({
              {"variant", vk}, {"case", ctx_tag}, {"exact", ok},
              {"state0", eq_state}, {"output", eq_out},
              {"replay_qkv", eq_rqkv}, {"replay_keys", eq_rkey},
              {"replay_decays", eq_rdec}, {"replay_deltas", eq_rdel},
          });
          if (!ok) {
            std::cerr << "[PARITY FAIL] " << vk << " " << ctx_tag
                      << " s=" << eq_state << " o=" << eq_out
                      << " qkv=" << eq_rqkv << " k=" << eq_rkey
                      << " dec=" << eq_rdec << " del=" << eq_rdel << "\n";
          }
          require(ok, std::string("memcmp mismatch for ") + vk + " in " + ctx_tag);
        }
      }
    }
    std::cerr << "[s95a] PARITY: " << parity_pass << "/" << parity_cases << " exact (memcmp==0, 6/6 buffers)\n";

    Json report = {
        {"device", ctx.capabilities().device_name},
        {"has_partial_order_atomic", has_partial_order_atomic != 0u},
        {"layers", kLayers},
        {"tokens", kTokens},
        {"parity_pass", parity_pass},
        {"parity_cases", parity_cases},
        {"parity", parity_json},
    };

    if (parity_only) {
      if (!json_out.empty()) {
        std::ofstream ofs(json_out);
        ofs << report.dump(2) << "\n";
      }
      return 0;
    }

    // Use branching DFlash2 tree for all timing suites.
    tree_rows_buf.write(std::as_bytes(std::span(rows_branch)), 0);

    // Allocate cold pool: cold_sets x kLayers distinct layers!
    const std::size_t per_layer_bytes =
        kQkvBytes + kConvWBytes + kHistBytes + kABytes + kBBytes + kALogBytes +
        kDtBiasBytes + kStateBytes + kZBytes + kNormWBytes + kOutBytes +
        kReplayQkvBytes + kReplayKeysBytes + kReplayDecAlloc + kReplayDelBytes;
    const double state_pool_gib =
        double(cold_sets) * double(kLayers) * double(kStateBytes) / double(1ULL << 30);
    const double total_pool_gib =
        double(cold_sets) * double(kLayers) * double(per_layer_bytes) / double(1ULL << 30);
    std::cerr << std::fixed << std::setprecision(3)
              << "[s95a] allocating cold pool: sets=" << cold_sets
              << " x layers=" << kLayers
              << " state0=" << state_pool_gib << " GiB"
              << " total=" << total_pool_gib << " GiB"
              << " flush=" << flush_mb << " MiB"
              << " warmups=" << warmups << " iters=" << iters << "\n";

    std::vector<std::vector<LayerBufs>> pool(cold_sets);
    for (std::uint32_t s = 0; s < cold_sets; ++s) {
      pool[s].reserve(kLayers);
      for (std::uint32_t l = 0; l < kLayers; ++l) {
        pool[s].push_back(alloc_layer(ctx, tmpl));
      }
    }
    std::vector<std::vector<LayerBufs *>> pool_ptrs(cold_sets);
    for (std::uint32_t s = 0; s < cold_sets; ++s) {
      pool_ptrs[s].reserve(kLayers);
      for (std::uint32_t l = 0; l < kLayers; ++l) {
        pool_ptrs[s].push_back(&pool[s][l]);
      }
    }
    std::vector<LayerBufs *> hot1l_ptrs(kLayers, &pool[0][0]);

    auto flush_buf = ctx.make_buffer(flush_bytes);
    flush_buf.zero();
    auto flush_prof = build_flush_profile(ctx, flush_buf, flush_n_vec4, params);
    auto dummy_bar = build_dummy_barrier_profile(ctx, sink_buf, params, kLayers, true);
    auto dummy_nobar = build_dummy_barrier_profile(ctx, sink_buf, params, kLayers, false);

    auto time_profiles = [&](const std::vector<BuiltProfile *> &profs,
                             bool do_flush, bool rotate_sets) -> Stats {
      done_buf.zero();
      for (std::uint32_t w = 0; w < warmups; ++w) {
        const std::size_t idx = rotate_sets ? (w % profs.size()) : 0u;
        if (do_flush) (void)ctx.replay_icb(flush_prof.prof);
        (void)ctx.replay_icb(profs[idx]->prof);
      }
      std::vector<double> samples;
      samples.reserve(iters);
      for (std::uint32_t i = 0; i < iters; ++i) {
        const std::size_t idx = rotate_sets ? ((warmups + i) % profs.size()) : 0u;
        if (do_flush) (void)ctx.replay_icb(flush_prof.prof);
        samples.push_back(ctx.replay_icb(profs[idx]->prof).timing.gpu_ms);
      }
      return calc_stats(samples);
    };

    auto time_variant_cold_and_hot = [&](const std::string &tag,
                                         const std::string &pipe_key,
                                         std::uint32_t pn,
                                         bool want_hot,
                                         bool want_cold) -> std::pair<Stats, Stats> {
      Stats hot_s, cold_s;
      std::vector<BuiltProfile> cold_profs;
      std::vector<BuiltProfile *> cold_ptrs;
      const std::uint32_t n_build = want_cold ? cold_sets : 1u;
      cold_profs.reserve(n_build);
      cold_ptrs.reserve(n_build);
      for (std::uint32_t s = 0; s < n_build; ++s) {
        cold_profs.push_back(build_gdn_profile(
            ctx, tag + ".s" + std::to_string(s), pipe_key, pool_ptrs[s],
            rec_scratch, done_buf, tree_rows_buf, acc_path_buf, params, pn));
        cold_ptrs.push_back(&cold_profs.back());
      }
      if (want_hot) {
        hot_s = time_profiles({cold_ptrs[0]}, false, false);
      }
      if (want_cold) {
        cold_s = time_profiles(cold_ptrs, true, true);
      }
      return {hot_s, cold_s};
    };

    report["pool_state0_gib"] = state_pool_gib;
    report["pool_total_gib"] = total_pool_gib;
    report["cold_sets"] = cold_sets;
    report["flush_mb"] = flush_mb;
    report["warmups"] = warmups;
    report["iters"] = iters;

    // Dummy 30-dispatch barrier overhead baseline
    std::vector<BuiltProfile *> db_ptrs = {&dummy_bar};
    std::vector<BuiltProfile *> dn_ptrs = {&dummy_nobar};
    const Stats dummy_bar_s = time_profiles(db_ptrs, false, false);
    const Stats dummy_nobar_s = time_profiles(dn_ptrs, false, false);
    report["dummy_30_bar"] = stats_to_json(dummy_bar_s, 0.0);
    report["dummy_30_nobar"] = stats_to_json(dummy_nobar_s, 0.0);
    std::cerr << std::fixed << std::setprecision(4)
              << "\n=== Dummy 30-dispatch baseline ===\n"
              << "  30 disp w/  29 bar: p50=" << dummy_bar_s.p50 << " ms (" << (dummy_bar_s.p50 * 1000.0 / 29.0) << " us/bar)\n"
              << "  30 disp w/o    bar: p50=" << dummy_nobar_s.p50 << " ms\n";

    // Suite A: Cache conditions (prod, pending_n in {3, 0, 5})
    std::cerr << "\n=== Suite A: Cache Conditions (gdn_s95a_prod, 30L, M=8 branching) ===\n";
    Json suite_a = Json::array();
    for (std::uint32_t pn : {3u, 0u, 5u}) {
      const double state_mb = (pn > 0u) ? (kStateBytesRW30L / 1e6) : (kStateBytesReadOnly30L / 1e6);
      auto hot1l_prof = build_gdn_profile(
          ctx, "A.hot1l.p" + std::to_string(pn), "s95a.prod", hot1l_ptrs,
          rec_scratch, done_buf, tree_rows_buf, acc_path_buf, params, pn);
      const Stats hot1l_s = time_profiles({&hot1l_prof}, false, false);

      std::vector<BuiltProfile> cold_profs;
      std::vector<BuiltProfile *> cold_ptrs;
      cold_profs.reserve(cold_sets);
      cold_ptrs.reserve(cold_sets);
      for (std::uint32_t s = 0; s < cold_sets; ++s) {
        cold_profs.push_back(build_gdn_profile(
            ctx, "A.p" + std::to_string(pn) + ".s" + std::to_string(s), "s95a.prod", pool_ptrs[s],
            rec_scratch, done_buf, tree_rows_buf, acc_path_buf, params, pn));
        cold_ptrs.push_back(&cold_profs.back());
      }
      const Stats hot30l_s = time_profiles({cold_ptrs[0]}, false, false);
      const Stats flush1_s = time_profiles({cold_ptrs[0]}, true, false);
      const Stats cold_s   = time_profiles(cold_ptrs, true, true);

      auto push_row = [&](const char *cond, const Stats &st) {
        Json row = stats_to_json(st, state_mb);
        row["pending_n"] = pn;
        row["condition"] = cond;
        suite_a.push_back(row);
        std::cerr << std::fixed << std::setprecision(4)
                  << "  p=" << pn << " " << std::setw(16) << cond
                  << " | p50=" << st.p50 << " ms (p10=" << st.p10 << " p90=" << st.p90 << ")"
                  << " | " << std::setprecision(2) << (st.p50 * 1000.0 / kLayers) << " us/L"
                  << " | state_BW=" << std::setprecision(1) << (state_mb / st.p50) << " GB/s"
                  << " (" << (state_mb / st.p50 / 1100.0 * 100.0) << "%)\n";
      };
      push_row("hot_1L", hot1l_s);
      push_row("hot_30L", hot30l_s);
      push_row("cold_flush_1set", flush1_s);
      push_row("cold_2gb_flush", cold_s);
    }
    report["suite_a"] = suite_a;

    // Suite B: Occupancy sensitivity (SRAM sweep + GPR high), forward & reverse passes
    std::cerr << "\n=== Suite B: Occupancy Sensitivity (pending_n=3, cold_2gb_flush + hot_30L, 2-pass fwd+rev) ===\n";
    struct OccSpec {
      const char *name;
      const char *pipe;
      std::uint32_t approx_sram;
    };
    const std::vector<OccSpec> occ_specs = {
        {"sram_6688",  "s95a.sram_6688",  6688u},
        {"sram_8k",    "s95a.sram_8k",    8192u},
        {"sram_10k",   "s95a.sram_10k",   10240u},
        {"prod_10784", "s95a.prod",       10784u},
        {"sram_12k",   "s95a.sram_12k",   12288u},
        {"sram_16k",   "s95a.sram_16k",   16384u},
        {"sram_20k",   "s95a.sram_20k",   20480u},
        {"sram_24k",   "s95a.sram_24k",   24576u},
        {"sram_28k",   "s95a.sram_28k",   28672u},
        {"sram_32k",   "s95a.sram_32k",   32768u},
        {"gpr_high",   "s95a.gpr_high",   10784u},
    };
    const double rw_mb = kStateBytesRW30L / 1e6;
    std::vector<double> b_cold_p1(occ_specs.size(), 0.0), b_cold_p2(occ_specs.size(), 0.0);
    std::vector<double> b_hot_p1(occ_specs.size(), 0.0), b_hot_p2(occ_specs.size(), 0.0);
    for (std::size_t idx = 0; idx < occ_specs.size(); ++idx) {
      auto [hs, cs] = time_variant_cold_and_hot(
          std::string("B1.") + occ_specs[idx].name, occ_specs[idx].pipe, 3u, true, true);
      b_hot_p1[idx] = hs.p50;
      b_cold_p1[idx] = cs.p50;
    }
    for (std::size_t k = occ_specs.size(); k > 0u; --k) {
      const std::size_t idx = k - 1u;
      auto [hs, cs] = time_variant_cold_and_hot(
          std::string("B2.") + occ_specs[idx].name, occ_specs[idx].pipe, 3u, true, true);
      b_hot_p2[idx] = hs.p50;
      b_cold_p2[idx] = cs.p50;
    }
    Json suite_b = Json::array();
    const double prod_cold_mean = 0.5 * (b_cold_p1[3] + b_cold_p2[3]);
    const double prod_hot_mean  = 0.5 * (b_hot_p1[3] + b_hot_p2[3]);
    for (std::size_t idx = 0; idx < occ_specs.size(); ++idx) {
      const double cm = 0.5 * (b_cold_p1[idx] + b_cold_p2[idx]);
      const double hm = 0.5 * (b_hot_p1[idx] + b_hot_p2[idx]);
      const double cn = std::fabs(b_cold_p1[idx] - b_cold_p2[idx]);
      const double hn = std::fabs(b_hot_p1[idx] - b_hot_p2[idx]);
      Json row = {
          {"name", occ_specs[idx].name},
          {"pipe", occ_specs[idx].pipe},
          {"target_sram_bytes", occ_specs[idx].approx_sram},
          {"cold_p1_ms", b_cold_p1[idx]}, {"cold_p2_ms", b_cold_p2[idx]},
          {"cold_mean_ms", cm}, {"cold_noise_ms", cn},
          {"cold_delta_vs_prod_ms", cm - prod_cold_mean},
          {"cold_delta_vs_prod_pct", (cm - prod_cold_mean) / prod_cold_mean * 100.0},
          {"cold_state_bw_gbs", rw_mb / cm},
          {"hot_p1_ms", b_hot_p1[idx]}, {"hot_p2_ms", b_hot_p2[idx]},
          {"hot_mean_ms", hm}, {"hot_noise_ms", hn},
          {"hot_delta_vs_prod_ms", hm - prod_hot_mean},
      };
      suite_b.push_back(row);
      std::cerr << std::fixed << std::setprecision(4)
                << "  " << std::setw(11) << occ_specs[idx].name
                << " (" << std::setw(5) << occ_specs[idx].approx_sram << " B)"
                << " | cold=" << cm << " ms (n=" << cn << ", d=" << std::showpos << (cm - prod_cold_mean) << std::noshowpos
                << " ms, " << std::setprecision(1) << (rw_mb / cm) << " GB/s)"
                << std::setprecision(4)
                << " | hot=" << hm << " ms (d=" << std::showpos << (hm - prod_hot_mean) << std::noshowpos << ")\n";
    }
    report["suite_b"] = suite_b;

    // Suite C: Internal time split (cold_2gb_flush & hot_30L, pending_n in {3, 0})
    std::cerr << "\n=== Suite C: Internal Time Split (30L, M=8 branching) ===\n";
    Json suite_c = Json::array();
    struct SplitSpec {
      const char *name;
      const char *pipe;
      bool is_rw_floor;
    };
    const std::vector<SplitSpec> split_specs = {
        {"state_rw_floor", "s95a.state_rw_floor", true},
        {"phase0_only",    "s95a.phase0_only",    false},
        {"no_phase2",      "s95a.no_phase2",      false},
        {"no_sync_phase2", "s95a.no_sync_phase2", false},
        {"prod",           "s95a.prod",           false},
    };
    for (std::uint32_t pn : {3u, 0u}) {
      const double state_mb = (pn > 0u) ? (kStateBytesRW30L / 1e6) : (kStateBytesReadOnly30L / 1e6);
      for (const auto &sp : split_specs) {
        Stats hot_s, cold_s;
        if (sp.is_rw_floor) {
          std::vector<BuiltProfile> cold_profs;
          std::vector<BuiltProfile *> cold_ptrs;
          cold_profs.reserve(cold_sets);
          cold_ptrs.reserve(cold_sets);
          for (std::uint32_t s = 0; s < cold_sets; ++s) {
            cold_profs.push_back(build_state_rw_profile(
                ctx, "C.p" + std::to_string(pn) + ".s" + std::to_string(s),
                pool_ptrs[s], sink_buf, params, pn));
            cold_ptrs.push_back(&cold_profs.back());
          }
          hot_s = time_profiles({cold_ptrs[0]}, false, false);
          cold_s = time_profiles(cold_ptrs, true, true);
        } else {
          auto res = time_variant_cold_and_hot(
              std::string("C.") + sp.name + ".p" + std::to_string(pn),
              sp.pipe, pn, true, true);
          hot_s = res.first;
          cold_s = res.second;
        }
        Json row = {
            {"pending_n", pn},
            {"name", sp.name},
            {"cold", stats_to_json(cold_s, state_mb)},
            {"hot", stats_to_json(hot_s, state_mb)},
        };
        suite_c.push_back(row);
        std::cerr << std::fixed << std::setprecision(4)
                  << "  p=" << pn << " " << std::setw(15) << sp.name
                  << " | cold=" << cold_s.p50 << " ms (" << std::setprecision(1) << (state_mb / cold_s.p50) << " GB/s)"
                  << std::setprecision(4)
                  << " | hot=" << hot_s.p50 << " ms (" << std::setprecision(1) << (state_mb / hot_s.p50) << " GB/s)\n";
      }
    }
    report["suite_c"] = suite_c;

    // Post-timing finiteness sanity check on pool[0][0]
    const bool post_state_ok = all_finite_f32(pool[0][0].state0.read(0, kStateBytes));
    const bool post_rdel_ok = all_finite_f32(pool[0][0].replay_deltas.read(0, kReplayDelBytes));
    report["post_timing_finite"] = post_state_ok && post_rdel_ok;
    require(post_state_ok && post_rdel_ok, "non-finite values after timing suites");

    if (!json_out.empty()) {
      std::ofstream ofs(json_out);
      ofs << report.dump(2) << "\n";
      std::cerr << "[s95a] wrote " << json_out << "\n";
    }
    std::cerr << "[s95a] DONE: parity=" << parity_pass << "/" << parity_cases
              << " finite=1 has_partial_order_atomic=" << has_partial_order_atomic << "\n";
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << ex.what() << "\n";
    return 1;
  }
}
