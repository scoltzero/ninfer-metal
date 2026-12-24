#include "moe_nax.h"
#include "omlx_m5/metal.h"
#include "silicon_tuning.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace omlx::m5;
using namespace omlx::m5::detail::forward;
using Json = nlohmann::json;

namespace {

constexpr U32 kE = 256u;
constexpr U32 kTopK = 8u;
constexpr U32 kH = 2048u;
constexpr U32 kF = 512u;
constexpr U32 kWarmups = 3u;
constexpr U32 kIters = 10u;

void require(bool ok, const std::string &msg) {
  if (!ok) {
    throw std::runtime_error("S4-BENCH FAIL: " + msg);
  }
}

inline U32 det_hash(U32 a, U32 b) {
  U32 x = a * 0x9E3779B9u ^ (b + 0x85EBCA6Bu);
  x ^= x >> 16u;
  x *= 0x7FEB352Du;
  x ^= x >> 15u;
  x *= 0x846CA68Bu;
  x ^= x >> 16u;
  return x;
}

inline std::uint16_t float_to_bf16(float v) {
  U32 bits = 0u;
  std::memcpy(&bits, &v, 4u);
  const U32 lsb = (bits >> 16u) & 1u;
  bits += 0x7FFFu + lsb;
  return static_cast<std::uint16_t>(bits >> 16u);
}

struct PackedMivWeight {
  MetalBuffer codes;
  MetalBuffer ms;
};

// Allocate exact pretiled mivfp4_gauss_g64_s16_v1 (lane_g64_v2) device buffers
// with deterministic non-zero patterns — zero FP32 ref allocation.
PackedMivWeight make_packed_miv_weight(const MetalContext &ctx, U32 num_exp,
                                       U32 n, U32 k, U32 seed) {
  constexpr U32 kBn = 16u;
  const U32 padded_n = ((n + kBn - 1u) / kBn) * kBn;
  const U32 tiles_n = padded_n / kBn;
  const U32 groups = k / 64u;
  const U64 code_bytes = U64(num_exp) * tiles_n * groups * kBn * 32ULL;
  const U64 ms_bytes = U64(num_exp) * groups * padded_n * 4ULL;

  std::vector<std::uint32_t> h_codes(code_bytes / 4ULL);
  for (U64 i = 0; i < h_codes.size(); ++i) {
    h_codes[i] = det_hash(seed, U32(i));
  }
  const U32 scale_lo = U32(float_to_bf16(0.015f));
  std::vector<std::uint32_t> h_ms(ms_bytes / 4ULL);
  for (U64 i = 0; i < h_ms.size(); ++i) {
    // Valid non-zero sub-scales (1..7) packed in upper 16 bits + BF16 group scale in low 16 bits.
    const U32 h = det_hash(seed + 77u, U32(i));
    const U32 u0 = 1u + (h & 3u);
    const U32 u1 = 1u + ((h >> 2u) & 3u);
    const U32 u2 = 1u + ((h >> 4u) & 3u);
    const U32 u3 = 1u + ((h >> 6u) & 3u);
    const U32 hi16 = u0 | (u1 << 4u) | (u2 << 8u) | (u3 << 12u);
    h_ms[i] = scale_lo | (hi16 << 16u);
  }
  return PackedMivWeight{
      .codes = ctx.upload(std::as_bytes(std::span(h_codes))),
      .ms = ctx.upload(std::as_bytes(std::span(h_ms)))};
}

std::vector<U32> make_route_ids(U32 tokens, bool zipf, U32 seed) {
  std::vector<U32> ids(U64(tokens) * kTopK, 0u);
  std::array<std::uint8_t, kE> used{};
  for (U32 t = 0; t < tokens; ++t) {
    used.fill(0u);
    for (U32 k = 0; k < kTopK; ++k) {
      U32 salt = 0u;
      U32 e = 0u;
      do {
        const U32 h = det_hash(seed + t * 31u + salt * 131u, k);
        if (zipf) {
          // ~50% routed to hot top-32 experts, ~50% across remaining 224 experts.
          e = ((h & 1u) == 0u) ? ((h >> 1u) % 32u) : (32u + ((h >> 1u) % (kE - 32u)));
        } else {
          e = h % kE;
        }
        ++salt;
      } while (used[e] != 0u);
      used[e] = 1u;
      ids[U64(t) * kTopK + k] = e;
    }
  }
  return ids;
}

double time_plan_median_ms(const MetalContext &ctx,
                           const Profile &p) {
  const std::array calls{MetalCommandInvocation{.plan = &p.plan,
                                                .bindings = p.bindings,
                                                .parameters = &p.parameters}};
  for (U32 w = 0; w < kWarmups; ++w) {
    (void)ctx.execute_batch(calls);
  }
  std::vector<double> ts;
  ts.reserve(kIters);
  for (U32 i = 0; i < kIters; ++i) {
    ts.push_back(ctx.execute_batch(calls).timing.gpu_ms);
  }
  std::sort(ts.begin(), ts.end());
  return ts[kIters / 2u];
}

void emit_bucket(Encoder &e, const MoeNaxWorkspace &ws, Ref ids_r, U32 t,
                 U32 max_tiles, const std::string &mode) {
  if (mode == "par64") {
    auto &p1 = e.emit("moe_nax", "omlx_m5_moe_bucket_512_par64_hist",
                      {.width = 64u * 256u}, {.width = 256u},
                      {ids_r, ws.bucket_scratch});
    e.dynamic(p1, 2, words({t, kTopK, kH, max_tiles}));
    auto &p2 = e.emit("moe_nax", "omlx_m5_moe_bucket_512_par64_scan_bm64",
                      {.width = 512u}, {.width = 512u},
                      {ws.bucket_scratch, ws.tile_expert, ws.tile_valid_rows,
                       ws.tile_assign, ws.total_tiles});
    e.dynamic(p2, 5, words({t, kTopK, kH, max_tiles}));
    auto &p3 = e.emit("moe_nax", "omlx_m5_moe_bucket_512_par64_scatter",
                      {.width = 64u * 256u}, {.width = 256u},
                      {ids_r, ws.bucket_scratch, ws.tile_assign});
    e.dynamic(p3, 3, words({t, kTopK, kH, max_tiles}));
  } else {
    const char *fn = (mode == "bm16") ? "omlx_m5_moe_bucket_512_bm16"
                     : (mode == "bm32") ? "omlx_m5_moe_nax_bucket_schedule_bm32"
                                        : "omlx_m5_moe_nax_bucket_schedule_bm64";
    auto &s = e.emit("moe_nax", fn, {.width = 256u}, {.width = 256u},
                     {ids_r, ws.tile_expert, ws.tile_valid_rows, ws.tile_assign,
                      ws.total_tiles});
    e.dynamic(s, 5, words({t, kTopK, kH, max_tiles}));
  }
}

void emit_w4a8_compute(Encoder &e, const MoeNaxWorkspace &ws, Ref qa_r, Ref sa_r,
                       Ref gw_c, Ref gw_ms, Ref uw_c, Ref uw_ms, Ref dw_c,
                       Ref dw_ms, Ref sc_r, Ref out_r, U32 t, U32 mp,
                       U32 max_tiles, U32 wbm) {
  const bool use_gx32 = (t >= 1152u);
  const U32 max_wtiles = std::min<U32>(
      max_tiles,
      U32((U64(t) * U64(kTopK) + U64(wbm - 1u)) / U64(wbm) + U64(kE)));
  const U32 gemm_max_tiles_word = max_tiles | (use_gx32 ? 0x80000000u : 0u);
  const U32 packed_a8_mp = (mp & 0x00FFFFFFu) | (kTopK << 24u);
  // fwht64=true (bit 31 = 0), is_mivfp4=true (bit 30 = 1).
  const U32 mid_reserved = ws.max_rows | 0x40000000u;

  auto make_wide_grid = [&](U32 n_col_tiles, U32 tptg) -> MetalDispatchSize {
    if (use_gx32) {
      return {.width = 32ULL * U64(tptg),
              .height = U64((max_wtiles + 31u) / 32u) * U64(n_col_tiles)};
    }
    return {.width = U64(n_col_tiles) * U64(tptg), .height = max_wtiles};
  };

  const U32 up_x_tiles = (kF + 63u) / 64u;
  const char *up_fn =
      (wbm == 16u)
          ? "omlx_m5_moe_mivfp4_gauss_w4a8_nax_swiglu_bm16_out64_sk1_fwht64_a8"
          : "omlx_m5_moe_mivfp4_gauss_w4a8_nax_swiglu_bm64_out64_sk1_fwht64_a8";
  auto &up = e.emit("w4a8_moe_nax", up_fn, make_wide_grid(up_x_tiles, 128u),
                    {.width = 128u},
                    {qa_r, sa_r, ws.tile_assign, ws.tile_expert,
                     ws.tile_valid_rows, ws.total_tiles, gw_c, gw_ms, uw_c,
                     uw_ms, ws.mid_qa, ws.mid_sa, ws.mid_ra});
  e.dynamic(up, 13,
            words({kF, kH, kH, gemm_max_tiles_word, packed_a8_mp, mid_reserved}));

  const U32 dn_bn = (wbm == 16u || wbm == 32u) ? 128u : 64u;
  const U32 dn_x_tiles = (kH + dn_bn - 1u) / dn_bn;
  const char *dn_fn =
      (wbm == 16u)
          ? "omlx_m5_moe_mivfp4_gauss_w4a8_nax_down_scatter_bm16_bn128_sk1"
          : (wbm == 32u
                 ? "omlx_m5_moe_mivfp4_gauss_w4a8_nax_down_scatter_bm32_bn128_sk1"
                 : "omlx_m5_moe_mivfp4_gauss_w4a8_nax_down_scatter_bm64_bn64_sk1");
  auto &dn = e.emit("w4a8_moe_nax", dn_fn, make_wide_grid(dn_x_tiles, 128u),
                    {.width = 128u},
                    {ws.mid_qa, ws.mid_sa, ws.tile_expert, ws.tile_valid_rows,
                     ws.tile_assign, ws.total_tiles, sc_r, dw_c, dw_ms, out_r});
  e.dynamic(dn, 10,
            words({kH, kF, kF, gemm_max_tiles_word, ws.max_rows, 0x80000000u}));
}

void allocate_e256_ws(const MetalContext &ctx, U32 max_t, MoeNaxWorkspace &ws,
                      std::vector<std::unique_ptr<MetalBuffer>> &bufs) {
  ws.allocate(ctx, max_t, kH, kF, bufs, kE, kTopK);
  auto bs = std::make_unique<MetalBuffer>(
      ctx.make_private_buffer(kBucket512ParScratchBytes));
  ws.bucket_scratch = Ref{bs.get(), 0, kBucket512ParScratchBytes};
  bufs.push_back(std::move(bs));
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2) {
      throw std::invalid_argument(
          "usage: omlx_m5_qwen4_moe_s4_bench <metallib_dir>");
    }
    const std::filesystem::path libs = argv[1];
    auto ctx = MetalContext::create();

    std::cerr << "[s4] allocating Qwen4-35B-A3B (E=256, K=8, H=2048, F=512) weights...\n";
    auto gw = make_packed_miv_weight(ctx, kE, kF, kH, 1001u);
    auto uw = make_packed_miv_weight(ctx, kE, kF, kH, 2002u);
    auto dw = make_packed_miv_weight(ctx, kE, kH, kF, 3003u);
    Ref gw_c{&gw.codes, 0, gw.codes.size()}, gw_ms{&gw.ms, 0, gw.ms.size()};
    Ref uw_c{&uw.codes, 0, uw.codes.size()}, uw_ms{&uw.ms, 0, uw.ms.size()};
    Ref dw_c{&dw.codes, 0, dw.codes.size()}, dw_ms{&dw.ms, 0, dw.ms.size()};

    constexpr U32 kMaxT = 4096u;
    std::vector<std::unique_ptr<MetalBuffer>> ws_bufs;
    MoeNaxWorkspace ws_a, ws_b;
    allocate_e256_ws(ctx, kMaxT, ws_a, ws_bufs);
    allocate_e256_ws(ctx, kMaxT, ws_b, ws_bufs);

    const U32 max_mp = ((kMaxT + 63u) / 64u) * 64u;
    std::vector<int8_t> h_qa(U64(max_mp) * kH);
    for (U64 i = 0; i < h_qa.size(); ++i) {
      h_qa[i] = static_cast<int8_t>(int(det_hash(4004u, U32(i)) % 241u) - 120);
    }
    std::vector<float> h_sa(U64(kH / 64u) * max_mp, 0.02f);
    std::vector<std::uint16_t> h_sc(U64(kMaxT) * kTopK, float_to_bf16(0.125f));
    auto qa_b = ctx.upload(std::as_bytes(std::span(h_qa)));
    auto sa_b = ctx.upload(std::as_bytes(std::span(h_sa)));
    auto sc_b = ctx.upload(std::as_bytes(std::span(h_sc)));
    auto out_a = ctx.make_buffer(U64(kMaxT) * kTopK * kH * 2ULL);
    auto out_b = ctx.make_buffer(U64(kMaxT) * kTopK * kH * 2ULL);
    Ref qa_r{&qa_b, 0, qa_b.size()};
    Ref sa_r{&sa_b, 0, sa_b.size()};
    Ref sc_r{&sc_b, 0, sc_b.size()};
    Ref out_a_r{&out_a, 0, out_a.size()};
    Ref out_b_r{&out_b, 0, out_b.size()};

    Json results = Json::array();
    bool all_par64_exact = true;

    for (const bool zipf : {true, false}) {
      const std::string dist = zipf ? "zipf" : "uniform";
      for (const U32 t : {256u, 512u, 1024u, 4096u}) {
        const U32 mp = ((t + 63u) / 64u) * 64u;
        const U32 max_tiles = moe_nax_max_tiles(t, kTopK, kE);
        const auto h_ids = make_route_ids(t, zipf, 7000u + t + (zipf ? 1u : 99u));
        auto ids_b = ctx.upload(std::as_bytes(std::span(h_ids)));
        Ref ids_r{&ids_b, 0, ids_b.size()};

        // Host histogram for Exp 3 heterogenous pre-partition.
        std::array<U32, kE> counts{};
        for (U32 id : h_ids) counts[id]++;
        U32 exp_le16 = 0u, exp_le32 = 0u, exp_gt32 = 0u;
        for (U32 c : counts) {
          if (c == 0u) continue;
          if (c <= 16u) ++exp_le16;
          if (c <= 32u) ++exp_le32;
          else ++exp_gt32;
        }

        // Exp 1: Bucketing isolated (1-TG vs par64).
        double buck_1tg_ms = 0.0, buck_par64_ms = 0.0;
        {
          Encoder e1(ctx, libs, t, "s4.b1." + dist + "." + std::to_string(t));
          emit_bucket(e1, ws_a, ids_r, t, max_tiles, "bm64");
          buck_1tg_ms = time_plan_median_ms(ctx, e1.finish(false));

          Encoder e2(ctx, libs, t, "s4.bp." + dist + "." + std::to_string(t));
          emit_bucket(e2, ws_b, ids_r, t, max_tiles, "par64");
          buck_par64_ms = time_plan_median_ms(ctx, e2.finish(false));
        }

        // Exp 2: Full W4A8 MoE FFN (bucket + swiglu + down_scatter) + exactness check for par64.
        auto run_full = [&](const std::string &bmode, U32 wbm, MoeNaxWorkspace &ws,
                            MetalBuffer &out_buf, Ref out_ref) -> double {
          out_buf.zero();
          Encoder e(ctx, libs, t, "s4.f." + bmode + "." + dist + "." + std::to_string(t));
          emit_bucket(e, ws, ids_r, t, max_tiles, bmode);
          emit_w4a8_compute(e, ws, qa_r, sa_r, gw_c, gw_ms, uw_c, uw_ms, dw_c,
                            dw_ms, sc_r, out_ref, t, mp, max_tiles, wbm);
          return time_plan_median_ms(ctx, e.finish(false));
        };

        const double full_bm64_1tg_ms = run_full("bm64", 64u, ws_a, out_a, out_a_r);
        const double full_bm64_par64_ms = run_full("par64", 64u, ws_b, out_b, out_b_r);
        const U64 check_bytes = U64(t) * kTopK * kH * 2ULL;
        const auto ba = out_a.read(0, check_bytes);
        const auto bb = out_b.read(0, check_bytes);
        const bool par64_exact = (std::memcmp(ba.data(), bb.data(), check_bytes) == 0);
        all_par64_exact &= par64_exact;
        require(par64_exact, "bm64_par64 != bm64_1tg at " + dist + " T=" + std::to_string(t));

        const double full_bm32_1tg_ms = run_full("bm32", 32u, ws_a, out_a, out_a_r);
        const double full_bm16_1tg_ms = run_full("bm16", 16u, ws_a, out_a, out_a_r);

        // Exp 3: Dual-queue heterogenous lower bound (compute-only, zero split overhead).
        double comp_bm64_ms = 0.0, comp_het32_64_ms = 0.0, comp_het16_64_ms = 0.0;
        {
          // Pre-bucket bm64 into ws_a.
          {
            Encoder eb(ctx, libs, t, "s4.c64.b." + dist + "." + std::to_string(t));
            emit_bucket(eb, ws_a, ids_r, t, max_tiles, "bm64");
            auto pb = eb.finish(false);
            const std::array c{MetalCommandInvocation{.plan = &pb.plan, .bindings = pb.bindings, .parameters = &pb.parameters}};
            (void)ctx.execute_batch(c);
          }
          Encoder ec(ctx, libs, t, "s4.c64." + dist + "." + std::to_string(t));
          emit_w4a8_compute(ec, ws_a, qa_r, sa_r, gw_c, gw_ms, uw_c, uw_ms, dw_c,
                            dw_ms, sc_r, out_a_r, t, mp, max_tiles, 64u);
          comp_bm64_ms = time_plan_median_ms(ctx, ec.finish(false));

          auto bench_hetero = [&](U32 small_bm, U32 thresh) -> double {
            std::vector<U32> sm_ids = h_ids, lg_ids = h_ids;
            for (U64 i = 0; i < h_ids.size(); ++i) {
              if (counts[h_ids[i]] <= thresh) lg_ids[i] = 0xFFFFFFFFu;
              else sm_ids[i] = 0xFFFFFFFFu;
            }
            auto sm_b = ctx.upload(std::as_bytes(std::span(sm_ids)));
            auto lg_b = ctx.upload(std::as_bytes(std::span(lg_ids)));
            Ref sm_r{&sm_b, 0, sm_b.size()}, lg_r{&lg_b, 0, lg_b.size()};
            {
              Encoder ebs(ctx, libs, t, "s4.h.bs." + std::to_string(small_bm));
              emit_bucket(ebs, ws_a, sm_r, t, max_tiles, small_bm == 16u ? "bm16" : "bm32");
              emit_bucket(ebs, ws_b, lg_r, t, max_tiles, "bm64");
              auto pbs = ebs.finish(false);
              const std::array c{MetalCommandInvocation{.plan = &pbs.plan, .bindings = pbs.bindings, .parameters = &pbs.parameters}};
              (void)ctx.execute_batch(c);
            }
            Encoder eh(ctx, libs, t, "s4.h.c." + std::to_string(small_bm) + "." + dist + "." + std::to_string(t));
            emit_w4a8_compute(eh, ws_a, qa_r, sa_r, gw_c, gw_ms, uw_c, uw_ms, dw_c,
                              dw_ms, sc_r, out_a_r, t, mp, max_tiles, small_bm);
            emit_w4a8_compute(eh, ws_b, qa_r, sa_r, gw_c, gw_ms, uw_c, uw_ms, dw_c,
                              dw_ms, sc_r, out_a_r, t, mp, max_tiles, 64u);
            return time_plan_median_ms(ctx, eh.finish(false));
          };
          comp_het32_64_ms = bench_hetero(32u, 32u);
          comp_het16_64_ms = bench_hetero(16u, 16u);
        }

        const double buck_delta_40l = (buck_par64_ms - buck_1tg_ms) * 40.0;
        const double par64_delta_40l = (full_bm64_par64_ms - full_bm64_1tg_ms) * 40.0;
        const double bm32_delta_40l = (full_bm32_1tg_ms - full_bm64_1tg_ms) * 40.0;
        const double bm16_delta_40l = (full_bm16_1tg_ms - full_bm64_1tg_ms) * 40.0;
        const double het32_delta_40l = (comp_het32_64_ms - comp_bm64_ms) * 40.0;
        const double het16_delta_40l = (comp_het16_64_ms - comp_bm64_ms) * 40.0;

        results.push_back({
            {"dist", dist},
            {"t", t},
            {"exp_le16", exp_le16},
            {"exp_le32", exp_le32},
            {"exp_gt32", exp_gt32},
            {"par64_exact", par64_exact},
            {"buck_1tg_1l_ms", buck_1tg_ms},
            {"buck_par64_1l_ms", buck_par64_ms},
            {"buck_delta_40l_ms", buck_delta_40l},
            {"full_bm64_1tg_40l_ms", full_bm64_1tg_ms * 40.0},
            {"full_bm64_par64_40l_ms", full_bm64_par64_ms * 40.0},
            {"full_par64_delta_40l_ms", par64_delta_40l},
            {"full_bm32_1tg_40l_ms", full_bm32_1tg_ms * 40.0},
            {"full_bm32_delta_40l_ms", bm32_delta_40l},
            {"full_bm16_1tg_40l_ms", full_bm16_1tg_ms * 40.0},
            {"full_bm16_delta_40l_ms", bm16_delta_40l},
            {"comp_bm64_40l_ms", comp_bm64_ms * 40.0},
            {"comp_het32_64_40l_ms", comp_het32_64_ms * 40.0},
            {"comp_het32_64_delta_40l_ms", het32_delta_40l},
            {"comp_het16_64_40l_ms", comp_het16_64_ms * 40.0},
            {"comp_het16_64_delta_40l_ms", het16_delta_40l},
        });
        std::cerr << std::fixed << std::setprecision(3)
                  << "[s4] " << dist << " T=" << t
                  << " (le16=" << exp_le16 << " le32=" << exp_le32 << " gt32=" << exp_gt32 << ")"
                  << " | buck40L d=" << buck_delta_40l << "ms"
                  << " | full64=" << (full_bm64_1tg_ms * 40.0)
                  << " par64_d=" << par64_delta_40l
                  << " bm32_d=" << bm32_delta_40l
                  << " bm16_d=" << bm16_delta_40l
                  << " | comp64=" << (comp_bm64_ms * 40.0)
                  << " het32_d=" << het32_delta_40l
                  << " het16_d=" << het16_delta_40l
                  << " | exact=" << (par64_exact ? "1" : "0") << "\n";
      }
    }

    std::cout << Json({{"schema", "qwen4-moe-s4-bench-v1"},
                       {"device", ctx.capabilities().device_name},
                       {"all_par64_exact", all_par64_exact},
                       {"results", results}})
                     .dump(2)
              << "\n";
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << ex.what() << "\n";
    return 1;
  }
}
