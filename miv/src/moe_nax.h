#pragma once

#include "nax_common.h"
#include "affine_nax_cache.h"
#include "mxfp4_nax_cache.h"

#if defined(__APPLE__)
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#endif

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace omlx::m5::detail::forward {

inline bool moe_nax_runtime_eligible(const MetalContext &ctx,
                                     const std::filesystem::path &libs) {
  return nax_apple10_eligible(ctx, libs, "omlx_m5_moe_nax.metallib",
                              "OMLX_M5_DISABLE_MOE_NAX");
}

inline bool moe_w4a8_nax_runtime_eligible(const MetalContext &ctx,
                                          const std::filesystem::path &libs) {
  return nax_apple10_eligible(ctx, libs, "omlx_m5_w4a8_moe_nax.metallib",
                              "OMLX_M5_DISABLE_W4A8_NAX");
}

inline bool moe_w4a4_nax_runtime_eligible(const MetalContext &ctx,
                                          const std::filesystem::path &libs) {
  return nax_apple10_eligible(ctx, libs, "omlx_m5_w4a4_moe_nax.metallib",
                              "OMLX_M5_DISABLE_W4A4_NAX");
}

inline bool moe_nax_swiglu_out64_env_enabled() {
  // WP3.1 Apple10 M5 Ultra verified: 1-pass BN_out=32 MoE out64 (9,472 B SRAM, 0 spills,
  // 128 threads, 3 TGs/core) beats bm64 by up to 1.74x and HEAD out64 (27,904 B) by 1.04x
  // at T=1024 (default ON).
  if (const char *env = std::getenv("OMLX_M5_DISABLE_MOE_SWIGLU_OUT64");
      env != nullptr && std::string_view(env) == "1") {
    return false;
  }
  if (const char *env = std::getenv("OMLX_M5_MOE_SWIGLU_OUT64");
      env != nullptr) {
    if (std::string_view(env) == "0") {
      return false;
    }
    if (std::string_view(env) == "1") {
      return true;
    }
  }
  return true;
}

// Unlocked down to T=1: tight moe_nax_max_tiles(t, top_k, num_experts) bounds
// non-empty BM=8 tiles to at most t * top_k (8 tiles at T=1, 64 at T=8) while
// preserving 0 ULP AR == DFlash2 == Batch == Prefill parity across T=1..1024.
inline U32 moe_nax_min_tokens() {
  if (const char *env = std::getenv("OMLX_M5_MOE_NAX_MIN_T")) {
    const U32 v = U32(std::strtoul(env, nullptr, 10));
    if (v >= 1u) {
      return v;
    }
  }
  return 1u;
}

inline U32 moe_nax_wide_min_tokens(U32 gpu_cores = 64u) {
  if (const char *env = std::getenv("OMLX_M5_MOE_WIDE_MIN_T")) {
    const U32 v = U32(std::strtoul(env, nullptr, 10));
    if (v >= 1u) {
      return v;
    }
  }
  if (gpu_cores >= 48u) {
    return 128u;
  }
  if (gpu_cores >= 28u) {
    return 96u;
  }
  return 64u;
}

inline U32 moe_nax_bm64_min_tokens(U32 gpu_cores = 64u) {
  if (const char *env = std::getenv("OMLX_M5_MOE_BM64_MIN_T")) {
    const U32 v = U32(std::strtoul(env, nullptr, 10));
    if (v >= 1u) {
      return v;
    }
  }
  if (gpu_cores >= 48u) {
    return 256u;
  }
  if (gpu_cores >= 28u) {
    return 192u;
  }
  return 128u;
}

inline U32 moe_nax_max_tiles(U32 tokens, U32 top_k = 8u,
                             U32 num_experts = 256u) {
  if (num_experts == 0u || num_experts > 512u || top_k == 0u || top_k > 16u) {
    throw std::invalid_argument("MoeNaxWorkspace requires 1 <= num_experts <= "
                                "512 and 1 <= top_k <= 16");
  }
  const U64 total_assign = U64(tokens) * U64(top_k);
  const U64 bound = (total_assign + 7ULL) / 8ULL + U64(num_experts);
  const U64 tight = std::min<U64>(std::max<U64>(1ULL, total_assign), bound);
  return U32(tight);
}

inline bool moe_nax_affine_parse(std::string_view format, U32 &bits_out,
                                 U32 &group_out) {
  if (!format.starts_with("oq_affine_q") || !format.ends_with("_bf16_v1")) {
    return false;
  }
  const auto g_pos = format.find("_g");
  if (g_pos == std::string_view::npos) {
    return false;
  }
  bits_out = U32(std::stoul(std::string(format.substr(11, g_pos - 11))));
  const auto v_pos = format.find("_bf16_v1");
  group_out = U32(std::stoul(std::string(format.substr(g_pos + 2, v_pos - (g_pos + 2)))));
  return (bits_out == 3u || bits_out == 4u || bits_out == 5u ||
          bits_out == 6u || bits_out == 8u) &&
         (group_out == 64u || group_out == 128u);
}

inline constexpr bool is_moe_mivfp4_format(std::string_view format) noexcept {
  return format == "mivfp4_e2m1_g64_s16_v1" ||
         format == "mivfp4_gauss_g64_s16_v1";
}

inline constexpr bool is_moe_mivfp4_pretiled_layout(
    std::string_view layout) noexcept {
  return layout == "mivfp4_expert_nax_lane_g64_v2";
}

inline constexpr bool is_moe_mivfp4_colocated_layout(
    std::string_view layout) noexcept {
  return layout == "mivfp4_expert_gate_up_colocated_g64_v1";
}

inline constexpr bool is_moe_mivfp4_colocated_alias_layout(
    std::string_view layout) noexcept {
  return layout == "mivfp4_expert_colocated_alias_v1";
}

inline bool is_moe_mivfp4_colocated_pair(
    const MaterializedWeightView &gw,
    const MaterializedWeightView &uw) noexcept {
  return is_moe_mivfp4_format(gw.format) && gw.format == uw.format &&
         gw.padded_k == uw.padded_k &&
         is_moe_mivfp4_colocated_layout(gw.layout) &&
         is_moe_mivfp4_colocated_alias_layout(uw.layout);
}

inline constexpr bool is_moe_mivfp4_untiled_layout(
    std::string_view layout) noexcept {
  return layout == "mivfp4_expert_rowsplit_g64_v1" ||
         layout == "mivfp4_rowsplit_g64_v1";
}

inline std::string moe_mivfp4_prefix(const MaterializedWeightView &w) {
  const std::string base = (w.format == "mivfp4_gauss_g64_s16_v1")
                               ? "mivfp4_gauss"
                               : "mivfp4_e2m1";
  if (is_moe_mivfp4_colocated_layout(w.layout)) {
    return base + "_coloc";
  }
  return is_moe_mivfp4_pretiled_layout(w.layout) ? base : (base + "_untiled");
}

inline Ref moe_mivfp4_codes_plane(const MaterializedWeightView &w) {
  return plane(w, (is_moe_mivfp4_pretiled_layout(w.layout) ||
                   is_moe_mivfp4_colocated_layout(w.layout))
                      ? "nax_codes"
                      : "codes");
}

inline Ref moe_mivfp4_ms_plane(const MaterializedWeightView &w) {
  return plane(w, (is_moe_mivfp4_pretiled_layout(w.layout) ||
                   is_moe_mivfp4_colocated_layout(w.layout))
                      ? "nax_ms"
                      : "ms");
}

inline bool moe_nax_weight_eligible(const MaterializedWeightView &gw,
                                    const MaterializedWeightView &uw,
                                    const MaterializedWeightView &dw, U32 h,
                                    U32 f) {
  const bool coloc_mivfp4 = is_moe_mivfp4_colocated_pair(gw, uw);
  if (gw.format != uw.format || gw.padded_k != uw.padded_k ||
      (!coloc_mivfp4 && gw.layout != uw.layout)) {
    return false;
  }
  if (is_moe_mivfp4_format(gw.format) && is_moe_mivfp4_format(dw.format)) {
    const bool g_ok = coloc_mivfp4 ||
                      is_moe_mivfp4_pretiled_layout(gw.layout) ||
                      is_moe_mivfp4_untiled_layout(gw.layout);
    const bool d_ok = is_moe_mivfp4_pretiled_layout(dw.layout) ||
                      is_moe_mivfp4_untiled_layout(dw.layout);
    return g_ok && d_ok && (h % 64u) == 0u && (f % 64u) == 0u &&
           (f % 16u) == 0u && (h % 16u) == 0u && h >= 64u && f >= 64u &&
           gw.padded_k >= h && (gw.padded_k % 64u) == 0u &&
           dw.padded_k >= f && (dw.padded_k % 64u) == 0u;
  }
  if (gw.format == "mxfp4_e2m1_g32_e8m0_v1" &&
      dw.format == "mxfp4_e2m1_g32_e8m0_v1") {
    return (h % 128u) == 0u && (f % 128u) == 0u && (f % 16u) == 0u &&
           (h % 16u) == 0u && h >= 256u && f >= 256u;
  }
  U32 ub = 0, ug = 0, db = 0, dg = 0;
  if (moe_nax_affine_parse(gw.format, ub, ug) &&
      moe_nax_affine_parse(dw.format, db, dg)) {
    return (h % ug) == 0u && (f % dg) == 0u && (h % 64u) == 0u &&
           (f % 64u) == 0u && (f % 16u) == 0u && (h % 16u) == 0u &&
           h >= 256u && f >= 128u;
  }
  return false;
}

struct MoeNaxWorkspace {
  Ref tile_expert;
  Ref tile_valid_rows;
  Ref tile_assign;
  Ref total_tiles;
  Ref x_f16;
  Ref row_scale;
  Ref mid_f16;
  Ref mid_f32;
  Ref xsum;
  Ref mid_xsum;
  Ref mid_qa;
  Ref mid_sa;
  Ref mid_ra;
  Ref router_done;
  Ref dedup_table;
  Ref fused_sync;
  Ref bucket_scratch;
  U32 max_t = 0;
  U32 max_rows = 0;
  U32 max_experts = 256;
  U32 max_top_k = 8;
  bool active = false;

  void allocate(const MetalContext &ctx, U32 max_tokens, U32 h, U32 f,
                std::vector<std::unique_ptr<MetalBuffer>> &buffers,
                U32 num_experts = 256u, U32 top_k = 8u) {
    if (num_experts == 0u || num_experts > 512u || top_k == 0u || top_k > 16u) {
      throw std::invalid_argument("MoeNaxWorkspace requires 1 <= num_experts "
                                  "<= 512 and 1 <= top_k <= 16");
    }
    max_t = max_tokens;
    max_experts = num_experts;
    max_top_k = top_k;
    const U32 max_tiles =
        U32((U64(max_tokens) * U64(top_k) + 7ULL) / 8ULL + U64(num_experts));
    max_rows = max_tiles * 8u;
    const U32 h_groups = std::max(1u, (h + 63u) / 64u);
    const U32 f_groups = std::max(1u, (f + 63u) / 64u);
    auto mk = [&](U64 bytes) -> Ref {
      auto buf = std::make_unique<MetalBuffer>(ctx.make_private_buffer(bytes));
      Ref r{buf.get(), 0, bytes};
      buffers.push_back(std::move(buf));
      return r;
    };
    tile_expert = mk(U64(max_tiles) * 4u);
    tile_valid_rows = mk(U64(max_tiles) * 4u);
    tile_assign = mk(U64(max_rows) * 4u);
    total_tiles = mk(16u);
    x_f16 = mk(U64(max_rows) * h * 2u);
    row_scale = mk(U64(max_rows) * 4u);
    mid_f16 = mk(U64(max_rows) * f * 2u);
    // Dedicated FP32 pre-rotated intermediate buffer for P4d moe9 v3 (T=1..8,
    // top_k<=11), Stage 5.5 Q4 v4 (M<=16), and Flash-Next BM<=16 v4 (T=1..16).
    const U64 mid_f32_rows =
        ((num_experts == 512u && f == 640u) ||
         (num_experts == 256u && f == 512u))
            ? 16ULL
            : 8ULL;
    mid_f32 = mk(mid_f32_rows * U64(std::max<U32>(top_k + 1u, 12u)) * U64(f) *
                 4ULL);
    xsum = mk(U64(max_rows) * h_groups * 4u);
    mid_xsum = mk(U64(max_rows) * f_groups * 4u);
    mid_qa = mk(U64(max_rows) * f);
    mid_sa = mk(U64(max_rows) * f_groups * 4u);
    mid_ra = mk(U64(max_rows) * f_groups * 4u);
    {
      // 4 KiB zero-initialized router completion + P5d dedup schedule buffer:
      //   [0..255]    = per-row router TG arrival counters (uint[0..63])
      //   [256..511]  = 128B-isolated cross-row dedup_arrived counter (uint[64])
      //   [512..4095] = Moe9DedupTable (3,584 B >= 2,048 B: header + up to 89
      //                 uint4 entries for rows <= 8, top_k <= 11)
      auto rbuf = std::make_unique<MetalBuffer>(ctx.make_buffer(4096u));
      rbuf->zero();
      router_done = Ref{rbuf.get(), 0, 4096u};
      dedup_table = Ref{rbuf.get(), 512u, 3584u};
      buffers.push_back(std::move(rbuf));
    }
    {
      // 32 KiB+ zero-initialized device-sync & unique-expert plan buffer for
      // persistent fused MoE mega-kernels and Wave-2 atomic FWHT sync:
      //   Qwen4-35B (K=8, F=512, 8 blocks):  8 * 8 * 8 * 64 B   = 32,768 B
      //   Flash-Next (K=10, F=640, 10 blks): 8 * 10 * 10 * 64 B = 51,200 B -> 64 KiB
      const U64 fs_rows = (num_experts == 512u && f == 640u) ? 16ULL : 8ULL;
      const U64 need_fs = fs_rows * U64(top_k) * U64(f_groups) * 64ULL;
      const U64 fs_bytes = (need_fs > 65536ULL)
                               ? 131072ULL
                               : ((need_fs > 32768ULL) ? 65536ULL : 32768ULL);
      auto fbuf = std::make_unique<MetalBuffer>(ctx.make_buffer(fs_bytes));
      fbuf->zero();
      fused_sync = Ref{fbuf.get(), 0, fs_bytes};
      buffers.push_back(std::move(fbuf));
    }
    // [MODEL:Qwen4-35B-A3B] Stage 4 (WI-P4): allocate 130 KiB par64 bucket scratch for E=256 (H=2048, F=512, K=8).
    if (num_experts > 256u ||
        (num_experts == 256u && h == 2048u && f == 512u && top_k == 8u)) {
      auto bs = std::make_unique<MetalBuffer>(
          ctx.make_private_buffer(65ULL * 512ULL * 4ULL));
      bucket_scratch = Ref{bs.get(), 0, 65ULL * 512ULL * 4ULL};
      buffers.push_back(std::move(bs));
    }
    active = true;
  }
};

// [MODEL:Qwen3.8-Flash-Next] WI6.7: Parallel 512-expert BM=64 bucketing helpers & rollback gate.
inline constexpr U64 kBucket512ParScratchBytes = 65ULL * 512ULL * 4ULL;
inline constexpr U32 kBucket512ParMinCap = 768u;

[[nodiscard]] inline bool fn_s6_par_bucket_disabled() noexcept {
  if (const char *env = std::getenv("OMLX_M5_DISABLE_FN_S6_PAR_BUCKET");
      env != nullptr && std::string_view(env) == "1") {
    return true;
  }
  return false;
}

// [MODEL:Qwen4-35B-A3B] Stage 4 (WI-P4): 64-TG parallel BM=64 bucketing for E=256 (par64, E-class 0-bit exact).
inline constexpr U32 kQ4S10Bucket256ParMinCap = 256u;

[[nodiscard]] inline bool q4_s10_moe_par64_disabled() noexcept {
  if (const char *env = std::getenv("OMLX_M5_DISABLE_Q4_S10_MOE_PAR64");
      env != nullptr && std::string_view(env) == "1") {
    return true;
  }
  return false;
}

inline bool emit_moe_bucket_256_par64_bm64(
    Encoder &e, const MoeNaxWorkspace &ws, Ref route_ids, U32 t, U32 top_k,
    U32 h, U32 f, U32 num_experts, U32 max_tiles,
    std::optional<U32> tok_w0) {
  if (num_experts != 256u || top_k != 8u || h != 2048u || f != 512u ||
      e.profile.capacity < kQ4S10Bucket256ParMinCap ||
      ws.bucket_scratch.buffer == nullptr ||
      ws.bucket_scratch.bytes < kBucket512ParScratchBytes ||
      q4_s10_moe_par64_disabled()) {
    return false;
  }
  auto &p1 = e.emit("moe_nax", "omlx_m5_moe_bucket_512_par64_hist",
                    {.width = 64u * 256u}, {.width = 256u},
                    {route_ids, ws.bucket_scratch});
  e.dynamic(p1, 2, words({t, top_k, h, max_tiles}), tok_w0);
  auto &p2 = e.emit("moe_nax", "omlx_m5_moe_bucket_512_par64_scan_bm64",
                    {.width = 512u}, {.width = 512u},
                    {ws.bucket_scratch, ws.tile_expert, ws.tile_valid_rows,
                     ws.tile_assign, ws.total_tiles});
  e.dynamic(p2, 5, words({t, top_k, h, max_tiles}), tok_w0);
  auto &p3 = e.emit("moe_nax", "omlx_m5_moe_bucket_512_par64_scatter",
                    {.width = 64u * 256u}, {.width = 256u},
                    {route_ids, ws.bucket_scratch, ws.tile_assign});
  e.dynamic(p3, 3, words({t, top_k, h, max_tiles}), tok_w0);
  return true;
}

inline void emit_moe_bucket_512_bm64(Encoder &e, const MoeNaxWorkspace &ws,
                                     Ref route_ids, U32 t, U32 top_k, U32 h,
                                     U32 max_tiles,
                                     std::optional<U32> tok_w0) {
  if (fn_s6_par_bucket_disabled()) {
    auto &sched = e.emit("moe_nax", "omlx_m5_moe_bucket_512_bm64",
                         {.width = 256u}, {.width = 256u},
                         {route_ids, ws.tile_expert, ws.tile_valid_rows,
                          ws.tile_assign, ws.total_tiles});
    e.dynamic(sched, 5, words({t, top_k, h, max_tiles}), tok_w0);
    return;
  }
  if (e.profile.capacity >= kBucket512ParMinCap &&
      ws.bucket_scratch.buffer != nullptr &&
      ws.bucket_scratch.bytes >= kBucket512ParScratchBytes) {
    auto &p1 = e.emit("moe_nax", "omlx_m5_moe_bucket_512_par64_hist",
                      {.width = 64u * 256u}, {.width = 256u},
                      {route_ids, ws.bucket_scratch});
    e.dynamic(p1, 2, words({t, top_k, h, max_tiles}), tok_w0);
    auto &p2 = e.emit("moe_nax", "omlx_m5_moe_bucket_512_par64_scan_bm64",
                      {.width = 512u}, {.width = 512u},
                      {ws.bucket_scratch, ws.tile_expert, ws.tile_valid_rows,
                       ws.tile_assign, ws.total_tiles});
    e.dynamic(p2, 5, words({t, top_k, h, max_tiles}), tok_w0);
    auto &p3 = e.emit("moe_nax", "omlx_m5_moe_bucket_512_par64_scatter",
                      {.width = 64u * 256u}, {.width = 256u},
                      {route_ids, ws.bucket_scratch, ws.tile_assign});
    e.dynamic(p3, 3, words({t, top_k, h, max_tiles}), tok_w0);
    return;
  }
  auto &sched = e.emit("moe_nax", "omlx_m5_moe_bucket_512_1tg256_bm64",
                       {.width = 256u}, {.width = 256u},
                       {route_ids, ws.tile_expert, ws.tile_valid_rows,
                        ws.tile_assign, ws.total_tiles});
  e.dynamic(sched, 5, words({t, top_k, h, max_tiles}), tok_w0);
}

// Unified MoE NAX FFN lowering helper supporting both MXFP4 and zero-repack
// oq_affine (q3/q4/q5/q6/q8 x g64/g128) across T=1..2048 and packed B=2..8.
inline bool emit_moe_nax_ffn(Encoder &e, const MoeNaxWorkspace &ws,
                             const MaterializedWeightView &gw,
                             const MaterializedWeightView &uw,
                             const MaterializedWeightView &dw, Ref norm,
                             Ref route_ids, Ref route_scores, Ref expert_output,
                             Ref routed, U32 t, U32 h, U32 f,
                             U32 top_k = 8u, U32 num_experts = 256u,
                             U32 gpu_cores = 64u,
                             std::optional<U32> explicit_t = {},
                             Ref router_logits = {},
                             bool emit_reduce = true,
                             bool use_out64_swiglu = false,
                             bool qwen4_round = false) {
  if (!ws.active || t > ws.max_t || t < moe_nax_min_tokens() ||
      !moe_nax_weight_eligible(gw, uw, dw, h, f)) {
    return false;
  }
  // [MODEL:Qwen4-35B-A3B] Pack bit 31 in down_scatter top_k word for 0-ULP pre-score bfloat rounding.
  const U32 down_top_k_word = top_k | (qwen4_round ? 0x80000000u : 0u);
  const U32 max_tiles = moe_nax_max_tiles(t, top_k, num_experts);
  // Dual-model W4A8 MoE workspace & Mode-B down_scatter coverage:
  // - Qwen4-35B-A3B     (h=2048, f=512, shared_f=512, hc_count=4, hc_lowrank=256, 256x8 MoE, 30L GDN + 10L QSA)
  // - Qwen3.8-Flash-Next (h=2560, f=640, shared_f=640, hc_count=4, hc_lowrank=320, 512x10 MoE, 36L GDN + 12L QSA)
  // MoeNaxWorkspace::allocate sizes max_rows = ((max_t * top_k + 7)/8 + num_experts) * 8 >= max_tiles * 8,
  // guaranteeing 100% use_w4a8_down = true for colocated gate+up + fwht64 down_proj across t=1..max_t.
  if (ws.max_rows < max_tiles * 8u) {
    return false;
  }
  const std::optional<U32> tok_w0 =
      explicit_t.has_value() ? std::optional<U32>{} : std::optional<U32>{0u};
  // Keep capacity <= 64 (up to B=8x8 verify/batch) on narrow BM=8 for 0-ULP parity.
  const U32 wide_min_t = std::max<U32>(65u, moe_nax_wide_min_tokens(gpu_cores));
  const U32 bm64_min_t =
      std::max<U32>(wide_min_t, moe_nax_bm64_min_tokens(gpu_cores));
  const bool use_wide =
      (!explicit_t.has_value() || e.delegated_prefill) &&
      e.profile.capacity >= wide_min_t &&
      ((top_k == 8u && num_experts == 256u) || num_experts > 256u);
  const bool use_wide_bm64 = use_wide && e.profile.capacity >= bm64_min_t;
  const bool eff_out64 =
      use_wide_bm64 && (use_out64_swiglu || moe_nax_swiglu_out64_env_enabled());
  const U32 wbm = use_wide_bm64 ? 64u : 32u;
  const U32 max_wtiles =
      use_wide
          ? std::min<U32>(
                max_tiles,
                U32((U64(t) * U64(top_k) + U64(wbm - 1u)) / U64(wbm) +
                    U64(num_experts)))
          : max_tiles;
  const bool use_gx32 = use_wide_bm64 && e.profile.capacity >= 1152u;
  const U32 gemm_max_tiles_word = max_tiles | (use_gx32 ? 0x80000000u : 0u);
  auto make_wide_grid = [&](U32 n_col_tiles, U32 tptg = 128u) -> MetalDispatchSize {
    if (use_gx32) {
      return {.width = 32ULL * U64(tptg),
              .height = U64((max_wtiles + 31u) / 32u) * U64(n_col_tiles)};
    }
    return {.width = U64(n_col_tiles) * U64(tptg), .height = max_wtiles};
  };

  if (router_logits.buffer != nullptr && top_k == 8u && num_experts == 256u) {
    const char *sched_fn =
        use_wide ? (use_wide_bm64
                        ? "omlx_m5_moe_nax_router_top8_bucket_schedule_bm64"
                        : "omlx_m5_moe_nax_router_top8_bucket_schedule_bm32")
                 : "omlx_m5_moe_nax_router_top8_bucket_schedule";
    auto &sched =
        e.emit("moe_nax", sched_fn, {.width = 256u}, {.width = 256u},
               {router_logits, route_ids, route_scores, ws.tile_expert,
                ws.tile_valid_rows, ws.tile_assign, ws.total_tiles});
    e.dynamic(sched, 7, words({t, top_k, h, max_tiles}), tok_w0);
  } else if (num_experts > 256u && use_wide && use_wide_bm64) {
    emit_moe_bucket_512_bm64(e, ws, route_ids, t, top_k, h, max_tiles, tok_w0);
  } else if (use_wide && use_wide_bm64 &&
             emit_moe_bucket_256_par64_bm64(e, ws, route_ids, t, top_k, h, f,
                                            num_experts, max_tiles, tok_w0)) {
  } else {
    const char *sched_fn =
        num_experts > 256u
            ? (use_wide ? "omlx_m5_moe_bucket_512_bm32"
                        : "omlx_m5_moe_bucket_512_bm8")
        : use_wide ? (use_wide_bm64 ? "omlx_m5_moe_nax_bucket_schedule_bm64"
                                    : "omlx_m5_moe_nax_bucket_schedule_bm32")
                   : "omlx_m5_moe_nax_bucket_schedule";
    auto &sched = e.emit("moe_nax", sched_fn, {.width = 256u}, {.width = 256u},
                         {route_ids, ws.tile_expert, ws.tile_valid_rows,
                          ws.tile_assign, ws.total_tiles});
    e.dynamic(sched, 5, words({t, top_k, h, max_tiles}), tok_w0);
  }

  if (is_moe_mivfp4_format(gw.format) && is_moe_mivfp4_format(dw.format)) {
    const bool coloc = is_moe_mivfp4_colocated_pair(gw, uw);
    const Ref gw_c = moe_mivfp4_codes_plane(gw);
    const Ref gw_ms = moe_mivfp4_ms_plane(gw);
    const Ref uw_c = coloc ? gw_c : moe_mivfp4_codes_plane(uw);
    const Ref uw_ms = coloc ? gw_ms : moe_mivfp4_ms_plane(uw);
    const std::string up_pfx = moe_mivfp4_prefix(gw);
    const std::string dn_pfx = moe_mivfp4_prefix(dw);
    if (use_wide) {
      const char *wide_sfx =
          use_wide_bm64 ? "_bm64_bn64_sk1" : "_bm32_bn64_sk1";
      const std::string up_fn =
          "omlx_m5_moe_" + up_pfx + "_nax_swiglu" + wide_sfx;
      const char *up_tag = use_wide_bm64 ? "moe_mivfp4_nax_swiglu_bm64_sk1_v1"
                                         : "moe_mivfp4_nax_swiglu_wide_sk1_v1";
      const U32 up_x_tiles = (f + 31u) / 32u;
      auto &up_nax = e.emit(
          "moe_nax", up_fn, make_wide_grid(up_x_tiles, 128u), {.width = 128u},
          {norm, ws.tile_assign, ws.tile_expert, ws.tile_valid_rows,
           ws.total_tiles, gw_c, gw_ms, uw_c, uw_ms, ws.mid_f16});
      e.dynamic(up_nax, 10,
                words({f, h, U32(gw.padded_k), gemm_max_tiles_word, top_k}));
      e.record_weight(gw, f, h, "moe_nax_m5_v1", up_tag, {}, "legacy_route_v1",
                      {}, false, explicit_t);
      e.record_weight(uw, f, h, "moe_nax_m5_v1", up_tag, {}, "legacy_route_v1",
                      {}, false, explicit_t);

      if (dw.has_fwht64()) {
        auto &mid_rot = e.emit(
            "moe_nax", "omlx_m5_moe_nax_mid_fwht64_bf16",
            {.width = U64(f / 64u) * 32u, .height = U64(max_tiles) * 8u},
            {.width = 32u}, {ws.mid_f16, ws.total_tiles});
        e.dynamic(mid_rot, 2, words({t, top_k, f, max_tiles}), tok_w0);
      }

      const std::string dn_fn =
          "omlx_m5_moe_" + dn_pfx + "_nax_down_scatter" + wide_sfx;
      const char *dn_tag = use_wide_bm64 ? "moe_mivfp4_nax_down_bm64_sk1_v1"
                                         : "moe_mivfp4_nax_down_wide_sk1_v1";
      const U32 dn_x_tiles = (h + 63u) / 64u;
      auto &dn_nax = e.emit(
          "moe_nax", dn_fn, make_wide_grid(dn_x_tiles, 128u), {.width = 128u},
          {ws.mid_f16, ws.tile_expert, ws.tile_valid_rows, ws.tile_assign,
           ws.total_tiles, route_scores, moe_mivfp4_codes_plane(dw),
           moe_mivfp4_ms_plane(dw), expert_output});
      e.dynamic(dn_nax, 9,
                words({h, f, U32(dw.padded_k), gemm_max_tiles_word,
                       down_top_k_word}));
      e.record_weight(dw, h, f, "moe_nax_m5_v1", dn_tag, {}, "legacy_route_v1",
                      {}, false, explicit_t);
    } else {
      const std::string up_fn = "omlx_m5_moe_" + up_pfx + "_nax_swiglu_n16_sk4";
      const U32 up_x_tiles = (f + 15u) / 16u;
      auto &up_nax = e.emit(
          "moe_nax", up_fn,
          {.width = U64(up_x_tiles) * 128u, .height = max_tiles},
          {.width = 128u},
          {norm, ws.tile_assign, ws.tile_expert, ws.tile_valid_rows,
           ws.total_tiles, gw_c, gw_ms, uw_c, uw_ms, ws.mid_f16});
      e.dynamic(up_nax, 10, words({f, h, U32(gw.padded_k), max_tiles, top_k}));
      e.record_weight(gw, f, h, "moe_nax_m5_v1", "moe_mivfp4_nax_swiglu_v1", {},
                      "legacy_route_v1", {}, false, explicit_t);
      e.record_weight(uw, f, h, "moe_nax_m5_v1", "moe_mivfp4_nax_swiglu_v1", {},
                      "legacy_route_v1", {}, false, explicit_t);

      if (dw.has_fwht64()) {
        auto &mid_rot = e.emit(
            "moe_nax", "omlx_m5_moe_nax_mid_fwht64_bf16",
            {.width = U64(f / 64u) * 32u, .height = U64(max_tiles) * 8u},
            {.width = 32u}, {ws.mid_f16, ws.total_tiles});
        e.dynamic(mid_rot, 2, words({t, top_k, f, max_tiles}), tok_w0);
      }

      const U32 dn_sk = (gpu_cores >= 32u && (f / 64u) >= 4u) ? 4u : 2u;
      const std::string dn_fn = "omlx_m5_moe_" + dn_pfx +
                                "_nax_down_scatter_n32_sk" +
                                std::to_string(dn_sk);
      const U32 dn_x_tiles = (h + 31u) / 32u;
      auto &dn_nax = e.emit(
          "moe_nax", dn_fn,
          {.width = U64(dn_x_tiles) * 32u * dn_sk, .height = max_tiles},
          {.width = 32u * dn_sk},
          {ws.mid_f16, ws.tile_expert, ws.tile_valid_rows, ws.tile_assign,
           ws.total_tiles, route_scores, moe_mivfp4_codes_plane(dw),
           moe_mivfp4_ms_plane(dw), expert_output});
      e.dynamic(dn_nax, 9,
                words({h, f, U32(dw.padded_k), max_tiles, down_top_k_word}));
      e.record_weight(dw, h, f, "moe_nax_m5_v1", "moe_mivfp4_nax_down_v1", {},
                      "legacy_route_v1", {}, false, explicit_t);
    }
  } else if (gw.format == "mxfp4_e2m1_g32_e8m0_v1" &&
             dw.format == "mxfp4_e2m1_g32_e8m0_v1") {
    if (use_wide) {
      const char *up_fn = eff_out64
                              ? "omlx_m5_moe_mxfp4_nax_swiglu_bm64_out64_sk1"
                              : (use_wide_bm64
                                     ? "omlx_m5_moe_mxfp4_nax_swiglu_bm64_bn64_sk1"
                                     : "omlx_m5_moe_mxfp4_nax_swiglu_bm32_bn64_sk1");
      const char *up_tag = eff_out64
                               ? "moe_nax_swiglu_bm64_out64_sk1_v1"
                               : (use_wide_bm64 ? "moe_nax_swiglu_bm64_sk1_v1"
                                                : "moe_nax_swiglu_wide_sk1_v1");
      const U32 up_tptg = 128u;
      const U32 up_x_tiles = (f + 31u) / 32u;
      auto &up_nax = e.emit(
          "moe_nax", up_fn, make_wide_grid(up_x_tiles, up_tptg), {.width = up_tptg},
          {norm, ws.tile_assign, ws.tile_expert, ws.tile_valid_rows,
           ws.total_tiles, plane(gw, "data"), plane(gw, "scale"),
           plane(uw, "data"), plane(uw, "scale"), ws.mid_f16});
      e.dynamic(up_nax, 10,
                words({f, h, U32(gw.padded_k), gemm_max_tiles_word, top_k}));
      e.record_weight(gw, f, h, "moe_nax_m5_v1", up_tag, {}, "legacy_route_v1",
                      {}, false, explicit_t);
      e.record_weight(uw, f, h, "moe_nax_m5_v1", up_tag, {}, "legacy_route_v1",
                      {}, false, explicit_t);

      if (dw.has_fwht64()) {
        auto &mid_rot = e.emit(
            "moe_nax", "omlx_m5_moe_nax_mid_fwht64_bf16",
            {.width = U64(f / 64u) * 32u, .height = U64(max_tiles) * 8u},
            {.width = 32u}, {ws.mid_f16, ws.total_tiles});
        e.dynamic(mid_rot, 2, words({t, top_k, f, max_tiles}), tok_w0);
      }

      const char *dn_fn =
          use_wide_bm64 ? "omlx_m5_moe_mxfp4_nax_down_scatter_bm64_bn64_sk1"
                        : "omlx_m5_moe_mxfp4_nax_down_scatter_bm32_bn64_sk1";
      const char *dn_tag = use_wide_bm64 ? "moe_nax_down_bm64_sk1_v1"
                                         : "moe_nax_down_wide_sk1_v1";
      const U32 dn_x_tiles = (h + 63u) / 64u;
      auto &dn_nax = e.emit(
          "moe_nax", dn_fn, make_wide_grid(dn_x_tiles), {.width = 128u},
          {ws.mid_f16, ws.tile_expert, ws.tile_valid_rows, ws.tile_assign,
           ws.total_tiles, route_scores, plane(dw, "data"), plane(dw, "scale"),
           expert_output});
      e.dynamic(dn_nax, 9,
                words({h, f, U32(dw.padded_k), gemm_max_tiles_word,
                       down_top_k_word}));
      e.record_weight(dw, h, f, "moe_nax_m5_v1", dn_tag, {}, "legacy_route_v1",
                      {}, false, explicit_t);
    } else {
      auto &gather =
          e.emit("moe_nax", "omlx_m5_moe_nax_gather_f16",
                 {.width = 128u, .height = U64(max_tiles) * 8u},
                 {.width = 128u},
                 {norm, ws.tile_assign, ws.total_tiles, ws.x_f16, ws.row_scale});
      e.dynamic(gather, 5, words({t, top_k, h, max_tiles}), tok_w0);

      const U32 up_nsg =
          nax_select_nsg_bn16(f, max_tiles, 4u, gpu_cores, true);
      const std::string up_fn =
          up_nsg == 2u ? "omlx_m5_moe_mxfp4_nax_swiglu_n16_sk4_nsg2"
                       : "omlx_m5_moe_mxfp4_nax_swiglu_n16_sk4";
      const U32 up_x_tiles = ((f / 16u) + up_nsg - 1u) / up_nsg;
      auto &up_nax = e.emit(
          "moe_nax", up_fn,
          {.width = U64(up_x_tiles) * 128u * up_nsg, .height = max_tiles},
          {.width = 128u * up_nsg},
          {ws.x_f16, ws.row_scale, ws.tile_expert, ws.tile_valid_rows,
           ws.total_tiles, plane(gw, "data"), plane(gw, "scale"),
           plane(uw, "data"), plane(uw, "scale"), ws.mid_f16});
      e.dynamic(up_nax, 10, words({f, h, U32(gw.padded_k), max_tiles, top_k}));
      e.record_weight(gw, f, h, "moe_nax_m5_v1", "moe_nax_swiglu_v1", {},
                      "legacy_route_v1", {}, false, explicit_t);
      e.record_weight(uw, f, h, "moe_nax_m5_v1", "moe_nax_swiglu_v1", {},
                      "legacy_route_v1", {}, false, explicit_t);

      if (dw.has_fwht64()) {
        auto &mid_rot = e.emit(
            "moe_nax", "omlx_m5_moe_nax_mid_fwht64_f16",
            {.width = U64(f / 64u) * 32u, .height = U64(max_tiles) * 8u},
            {.width = 32u}, {ws.mid_f16, ws.total_tiles});
        e.dynamic(mid_rot, 2, words({t, top_k, f, max_tiles}), tok_w0);
      }

      const U32 dn_nsg =
          nax_select_nsg_bn16(h, max_tiles, 2u, gpu_cores, true);
      const std::string dn_fn =
          dn_nsg == 2u ? "omlx_m5_moe_mxfp4_nax_down_scatter_n16_sk2_nsg2"
                       : "omlx_m5_moe_mxfp4_nax_down_scatter_n16_sk2";
      const U32 dn_x_tiles = ((h / 16u) + dn_nsg - 1u) / dn_nsg;
      auto &dn_nax = e.emit(
          "moe_nax", dn_fn,
          {.width = U64(dn_x_tiles) * 64u * dn_nsg, .height = max_tiles},
          {.width = 64u * dn_nsg},
          {ws.mid_f16, ws.tile_expert, ws.tile_valid_rows, ws.tile_assign,
           ws.total_tiles, route_scores, plane(dw, "data"), plane(dw, "scale"),
           expert_output});
      e.dynamic(dn_nax, 9,
                words({h, f, U32(dw.padded_k), max_tiles, down_top_k_word}));
      e.record_weight(dw, h, f, "moe_nax_m5_v1", "moe_nax_down_v1", {},
                      "legacy_route_v1", {}, false, explicit_t);
    }
  } else {
    U32 ub = 0, ug = 0, db = 0, dg = 0;
    (void)moe_nax_affine_parse(gw.format, ub, ug);
    (void)moe_nax_affine_parse(dw.format, db, dg);

    auto code_plane = [](const MaterializedWeightView &w, U32 bits) -> Ref {
      if (bits == 3u) return plane(w, "low_2bit");
      if (bits == 8u) return plane(w, "code");
      return plane(w, "base_code");
    };
    auto high_plane = [](const MaterializedWeightView &w, U32 bits) -> Ref {
      if (bits == 3u || bits == 5u) return plane(w, "high_bit");
      return plane(w, "high_2bit");
    };

    if (use_wide) {
      const char *wide_sfx =
          use_wide_bm64 ? "_bm64_bn64_sk1" : "_bm32_bn64_sk1";
      const char *up_sfx = eff_out64 ? "_bm64_out64_sk1" : wide_sfx;
      const char *up_tag =
          eff_out64 ? "moe_affine_nax_swiglu_bm64_out64_sk1_v1"
                    : (use_wide_bm64 ? "moe_affine_nax_swiglu_bm64_sk1_v1"
                                     : "moe_affine_nax_swiglu_wide_sk1_v1");
      const char *dn_tag = use_wide_bm64 ? "moe_affine_nax_down_bm64_sk1_v1"
                                         : "moe_affine_nax_down_wide_sk1_v1";
      const std::string up_fn = "omlx_m5_moe_affine_nax_swiglu_q" +
                                std::to_string(ub) + "_g" + std::to_string(ug) +
                                up_sfx;
      const U32 up_tptg = 128u;
      const U32 up_x_tiles = (f + 31u) / 32u;
      if (ub == 4u || ub == 8u) {
        auto &up_nax = e.emit(
            "moe_nax", up_fn, make_wide_grid(up_x_tiles, up_tptg),
            {.width = up_tptg},
            {norm, ws.tile_assign, ws.tile_expert, ws.tile_valid_rows,
             ws.total_tiles, code_plane(gw, ub), plane(gw, "scale"),
             plane(gw, "bias"), code_plane(uw, ub), plane(uw, "scale"),
             plane(uw, "bias"), ws.mid_f16});
        e.dynamic(up_nax, 12,
                  words({f, h, U32(gw.padded_k), gemm_max_tiles_word, top_k}));
      } else {
        auto &up_nax = e.emit(
            "moe_nax", up_fn, make_wide_grid(up_x_tiles, up_tptg),
            {.width = up_tptg},
            {norm, ws.tile_assign, ws.tile_expert, ws.tile_valid_rows,
             ws.total_tiles, code_plane(gw, ub), high_plane(gw, ub),
             plane(gw, "scale"), plane(gw, "bias"), code_plane(uw, ub),
             high_plane(uw, ub), plane(uw, "scale"), plane(uw, "bias"),
             ws.mid_f16});
        e.dynamic(up_nax, 14,
                  words({f, h, U32(gw.padded_k), gemm_max_tiles_word, top_k}));
      }
      e.record_weight(gw, f, h, "moe_nax_m5_v1", up_tag, {}, "legacy_route_v1",
                      {}, false, explicit_t);
      e.record_weight(uw, f, h, "moe_nax_m5_v1", up_tag, {}, "legacy_route_v1",
                      {}, false, explicit_t);

      if (dw.has_fwht64()) {
        auto &mid_rot = e.emit(
            "moe_nax", "omlx_m5_moe_nax_mid_fwht64_bf16",
            {.width = U64(f / 64u) * 32u, .height = U64(max_tiles) * 8u},
            {.width = 32u}, {ws.mid_f16, ws.total_tiles});
        e.dynamic(mid_rot, 2, words({t, top_k, f, max_tiles}), tok_w0);
      }

      const std::string dn_fn = "omlx_m5_moe_affine_nax_down_scatter_q" +
                                std::to_string(db) + "_g" + std::to_string(dg) +
                                wide_sfx;
      const U32 dn_x_tiles = (h + 63u) / 64u;
      if (db == 4u || db == 8u) {
        auto &dn_nax = e.emit(
            "moe_nax", dn_fn, make_wide_grid(dn_x_tiles), {.width = 128u},
            {ws.mid_f16, ws.tile_expert, ws.tile_valid_rows, ws.tile_assign,
             ws.total_tiles, route_scores, code_plane(dw, db),
             plane(dw, "scale"), plane(dw, "bias"), expert_output});
        e.dynamic(dn_nax, 10,
                  words({h, f, U32(dw.padded_k), gemm_max_tiles_word,
                         down_top_k_word}));
      } else {
        auto &dn_nax = e.emit(
            "moe_nax", dn_fn, make_wide_grid(dn_x_tiles), {.width = 128u},
            {ws.mid_f16, ws.tile_expert, ws.tile_valid_rows, ws.tile_assign,
             ws.total_tiles, route_scores, code_plane(dw, db),
             high_plane(dw, db), plane(dw, "scale"), plane(dw, "bias"),
             expert_output});
        e.dynamic(dn_nax, 11,
                  words({h, f, U32(dw.padded_k), gemm_max_tiles_word,
                         down_top_k_word}));
      }
      e.record_weight(dw, h, f, "moe_nax_m5_v1", dn_tag, {}, "legacy_route_v1",
                      {}, false, explicit_t);
    } else {
      auto &gather = e.emit(
          "moe_nax", "omlx_m5_moe_nax_gather_bf16_xsum_g64",
          {.width = U64(h / 64u) * 32u, .height = U64(max_tiles) * 8u},
          {.width = 32u},
          {norm, ws.tile_assign, ws.total_tiles, ws.x_f16, ws.xsum});
      e.dynamic(gather, 5, words({t, top_k, h, max_tiles}), tok_w0);

      const U32 up_nsg =
          nax_select_nsg_bn16(f, max_tiles, 4u, gpu_cores, true);
      const std::string up_fn = "omlx_m5_moe_affine_nax_swiglu_q" +
                                std::to_string(ub) + "_g" + std::to_string(ug) +
                                (up_nsg == 2u ? "_n16_sk4_nsg2" : "_n16_sk4");
      const U32 up_x_tiles = ((f / 16u) + up_nsg - 1u) / up_nsg;
      if (ub == 4u || ub == 8u) {
        auto &up_nax = e.emit(
            "moe_nax", up_fn,
            {.width = U64(up_x_tiles) * 128u * up_nsg, .height = max_tiles},
            {.width = 128u * up_nsg},
            {ws.x_f16, ws.xsum, ws.tile_expert, ws.tile_valid_rows,
             ws.total_tiles, code_plane(gw, ub), plane(gw, "scale"),
             plane(gw, "bias"), code_plane(uw, ub), plane(uw, "scale"),
             plane(uw, "bias"), ws.mid_f16});
        e.dynamic(up_nax, 12, words({f, h, U32(gw.padded_k), max_tiles, top_k}));
      } else {
        auto &up_nax = e.emit(
            "moe_nax", up_fn,
            {.width = U64(up_x_tiles) * 128u * up_nsg, .height = max_tiles},
            {.width = 128u * up_nsg},
            {ws.x_f16, ws.xsum, ws.tile_expert, ws.tile_valid_rows,
             ws.total_tiles, code_plane(gw, ub), high_plane(gw, ub),
             plane(gw, "scale"), plane(gw, "bias"), code_plane(uw, ub),
             high_plane(uw, ub), plane(uw, "scale"), plane(uw, "bias"),
             ws.mid_f16});
        e.dynamic(up_nax, 14, words({f, h, U32(gw.padded_k), max_tiles, top_k}));
      }
      e.record_weight(gw, f, h, "moe_nax_m5_v1", "moe_affine_nax_swiglu_v1", {},
                      "legacy_route_v1", {}, false, explicit_t);
      e.record_weight(uw, f, h, "moe_nax_m5_v1", "moe_affine_nax_swiglu_v1", {},
                      "legacy_route_v1", {}, false, explicit_t);

      if (dw.has_fwht64()) {
        auto &mid_rot = e.emit(
            "moe_nax", "omlx_m5_moe_nax_mid_fwht64_bf16",
            {.width = U64(f / 64u) * 32u, .height = U64(max_tiles) * 8u},
            {.width = 32u}, {ws.mid_f16, ws.total_tiles});
        e.dynamic(mid_rot, 2, words({t, top_k, f, max_tiles}), tok_w0);
      }

      auto &mid_xs = e.emit(
          "moe_nax", "omlx_m5_moe_nax_mid_xsum_g64",
          {.width = U64(f / 64u) * 32u, .height = U64(max_tiles) * 8u},
          {.width = 32u}, {ws.mid_f16, ws.total_tiles, ws.mid_xsum});
      e.dynamic(mid_xs, 3, words({t, top_k, f, max_tiles}), tok_w0);

      const U32 dn_nsg =
          nax_select_nsg_bn16(h, max_tiles, 2u, gpu_cores, true);
      const std::string dn_fn = "omlx_m5_moe_affine_nax_down_scatter_q" +
                                std::to_string(db) + "_g" + std::to_string(dg) +
                                (dn_nsg == 2u ? "_n16_sk2_nsg2" : "_n16_sk2");
      const U32 dn_x_tiles = ((h / 16u) + dn_nsg - 1u) / dn_nsg;
      if (db == 4u || db == 8u) {
        auto &dn_nax = e.emit(
            "moe_nax", dn_fn,
            {.width = U64(dn_x_tiles) * 64u * dn_nsg, .height = max_tiles},
            {.width = 64u * dn_nsg},
            {ws.mid_f16, ws.mid_xsum, ws.tile_expert, ws.tile_valid_rows,
             ws.tile_assign, ws.total_tiles, route_scores, code_plane(dw, db),
             plane(dw, "scale"), plane(dw, "bias"), expert_output});
        e.dynamic(dn_nax, 11,
                  words({h, f, U32(dw.padded_k), max_tiles, down_top_k_word}));
      } else {
        auto &dn_nax = e.emit(
            "moe_nax", dn_fn,
            {.width = U64(dn_x_tiles) * 64u * dn_nsg, .height = max_tiles},
            {.width = 64u * dn_nsg},
            {ws.mid_f16, ws.mid_xsum, ws.tile_expert, ws.tile_valid_rows,
             ws.tile_assign, ws.total_tiles, route_scores, code_plane(dw, db),
             high_plane(dw, db), plane(dw, "scale"), plane(dw, "bias"),
             expert_output});
        e.dynamic(dn_nax, 12,
                  words({h, f, U32(dw.padded_k), max_tiles, down_top_k_word}));
      }
      e.record_weight(dw, h, f, "moe_nax_m5_v1", "moe_affine_nax_down_v1", {},
                      "legacy_route_v1", {}, false, explicit_t);
    }
  }

  if (emit_reduce) {
    auto &reduce =
        e.emit("mlp", "omlx_m5_moe_topk_reduce", {.width = U64(t) * h},
               {.width = 128u}, {expert_output, routed});
    e.dynamic(reduce, 2, words({t, top_k, h, 0u}), tok_w0);
  }
  return true;
}

// [MODEL:Qwen3.8-Flash-Next] Disable or force small-BM (16/32) W4A8 MoE tiles for A/B & rollback.
[[nodiscard]] inline bool w4a8_moe_small_bm_disabled() noexcept {
  if (const char *env = std::getenv("OMLX_M5_DISABLE_W4A8_MOE_SMALL_BM");
      env != nullptr && std::string_view(env) == "1") {
    return true;
  }
  return false;
}

[[nodiscard]] inline U32 w4a8_moe_force_bm() noexcept {
  if (const char *env = std::getenv("OMLX_M5_W4A8_MOE_FORCE_BM")) {
    const unsigned long parsed = std::strtoul(env, nullptr, 10);
    if (parsed == 16UL || parsed == 32UL || parsed == 64UL) {
      return U32(parsed);
    }
  }
  return 0u;
}

// Route A (WP1 Part B): MoE W4A8 Prefill FFN (Zero-Ws W4A8 out64 Gate+Up+SwiGLU
// + W4A8 down_scatter when dw.has_fwht64() || w4a8_down_proj, else W4A16 down_scatter).
// Consumes shared GS64 INT8 (a8_qa, a8_sa, a8_ra, a8_mp) produced by post_attention_rmsnorm_a8.
inline bool emit_moe_w4a8_nax_ffn(
    Encoder &e, const MoeNaxWorkspace &ws,
    const MaterializedWeightView &gw, const MaterializedWeightView &uw,
    const MaterializedWeightView &dw, Ref a8_qa, Ref a8_sa, Ref a8_ra,
    U32 a8_mp, Ref route_ids, Ref route_scores, Ref expert_output, Ref routed,
    U32 t, U32 h, U32 f, U32 top_k = 8u, U32 num_experts = 256u,
    std::optional<U32> explicit_t = {}, Ref router_logits = {},
    bool emit_reduce = true, bool w4a8_down_proj = false,
    bool qwen4_round = false, bool qwen4_router = false,
    bool norm_topk_prob = true,
    const std::function<void()> &after_router_hist = {}) {
  if (!ws.active || t == 0u || t > ws.max_t || top_k == 0u || top_k > 16u ||
      num_experts == 0u || num_experts > 512u || a8_mp > 0x00FFFFFFu ||
      !moe_nax_weight_eligible(gw, uw, dw, h, f) ||
      a8_qa.buffer == nullptr || a8_sa.buffer == nullptr || a8_mp < t) {
    return false;
  }
  const bool is_mxfp4 = (gw.format == "mxfp4_e2m1_g32_e8m0_v1" &&
                         dw.format == "mxfp4_e2m1_g32_e8m0_v1");
  const bool is_mivfp4 =
      is_moe_mivfp4_format(gw.format) && is_moe_mivfp4_format(dw.format);
  if (!is_mxfp4 && !is_mivfp4 && a8_ra.buffer == nullptr) {
    return false;
  }

  const U32 max_tiles = moe_nax_max_tiles(t, top_k, num_experts);
  // Dual-model W4A8 MoE workspace & Mode-B down_scatter coverage:
  // - Qwen4-35B-A3B     (h=2048, f=512, shared_f=512, hc_count=4, hc_lowrank=256, 256x8 MoE, 30L GDN + 10L QSA)
  // - Qwen3.8-Flash-Next (h=2560, f=640, shared_f=640, hc_count=4, hc_lowrank=320, 512x10 MoE, 36L GDN + 12L QSA)
  // MoeNaxWorkspace::allocate sizes max_rows = ((max_t * top_k + 7)/8 + num_experts) * 8 >= max_tiles * 8,
  // guaranteeing 100% use_w4a8_down = true for colocated gate+up + fwht64 down_proj across t=1..max_t.
  if (ws.max_rows < max_tiles * 8u) {
    return false;
  }
  const std::optional<U32> tok_w0 =
      explicit_t.has_value() ? std::optional<U32>{} : std::optional<U32>{0u};
  const bool use_w4a8_down =
      (dw.has_fwht64() || w4a8_down_proj) && ((f % 64u) == 0u) &&
      (ws.mid_qa.buffer != nullptr) && (ws.mid_sa.buffer != nullptr) &&
      (ws.mid_ra.buffer != nullptr || is_mivfp4) &&
      (ws.max_rows >= max_tiles * 8u);
  // [MODEL:Qwen3.8-Flash-Next] Small-BM (BM=16/32 + BN=128) W4A8 MIVFP4 MoE tiling for E=512, H=2560, F=640.
  const bool flash_next_small_bm =
      is_mivfp4 && use_w4a8_down && num_experts == 512u && h == 2560u &&
      f == 640u && top_k == 10u && !w4a8_moe_small_bm_disabled();
  // [MODEL:Qwen3.8-Flash-Next] Empirical calibration (T=256..4096 on Apple10 80c):
  // swiglu_bm64 (with compact32 TG-SRAM stash) + down_scatter_bm64_bn64 beats
  // bm16/bm32 across all T (88.1 vs 91.8-96.3 ms at T=256; 116.8 vs 127.8-129.5 ms at T=512).
  // Keep BM=16/32 selectable via OMLX_M5_W4A8_MOE_FORCE_BM={16,32,64} for testing.
  U32 wbm = 64u;
  if (flash_next_small_bm) {
    const U32 forced_bm = w4a8_moe_force_bm();
    if (forced_bm == 16u || forced_bm == 32u || forced_bm == 64u) {
      wbm = forced_bm;
    }
  }
  const U32 max_wtiles = std::min<U32>(
      max_tiles,
      U32((U64(t) * U64(top_k) + U64(wbm - 1u)) / U64(wbm) +
          U64(num_experts)));
  const bool use_gx32 = e.profile.capacity >= 1152u;
  const U32 gemm_max_tiles_word = max_tiles | (use_gx32 ? 0x80000000u : 0u);
  const U32 mid_reserved =
      ws.max_rows | (dw.has_fwht64() ? 0u : 0x80000000u) |
      (is_mivfp4 ? 0x40000000u : 0u);
  auto make_wide_grid = [&](U32 n_col_tiles, U32 tptg) -> MetalDispatchSize {
    if (use_gx32) {
      return {.width = 32ULL * U64(tptg),
              .height = U64((max_wtiles + 31u) / 32u) * U64(n_col_tiles)};
    }
    return {.width = U64(n_col_tiles) * U64(tptg), .height = max_wtiles};
  };

  const U32 packed_a8_mp = (a8_mp & 0x00FFFFFFu) | (top_k << 24u);
  if (router_logits.buffer != nullptr && top_k == 8u && num_experts == 256u) {
    if (qwen4_router) {
      const U32 h_word = h | (norm_topk_prob ? 0x80000000u : 0u);
      if (wbm == 64u && ws.bucket_scratch.buffer != nullptr &&
          ws.bucket_scratch.bytes >= (17ULL * 256ULL * 4ULL)) {
        auto &hist = e.emit(
            "moe_nax", "omlx_m5_moe_qwen4_router_top8_par16_hist",
            {.width = 16ULL * 256ULL}, {.width = 256u},
            {router_logits, route_ids, route_scores, ws.bucket_scratch});
        e.dynamic(hist, 4, words({t, top_k, h_word, max_tiles}), tok_w0);
        if (after_router_hist) {
          after_router_hist();
        }
        auto &scan = e.emit(
            "moe_nax", "omlx_m5_moe_bucket_256_par16_scan_bm64",
            {.width = 256u}, {.width = 256u},
            {ws.bucket_scratch, ws.tile_expert, ws.tile_valid_rows,
             ws.tile_assign, ws.total_tiles});
        e.dynamic(scan, 5, words({t, top_k, h, max_tiles}), tok_w0);
        auto &scat = e.emit(
            "moe_nax", "omlx_m5_moe_bucket_256_par16_scatter",
            {.width = 16ULL * 256ULL}, {.width = 256u},
            {route_ids, ws.bucket_scratch, ws.tile_assign});
        e.dynamic(scat, 3, words({t, top_k, h, max_tiles}), tok_w0);
      } else {
        auto &sched = e.emit(
            "moe_nax", "omlx_m5_moe_nax_qwen4_router_top8_bucket_schedule_bm64",
            {.width = 256u}, {.width = 256u},
            {router_logits, route_ids, route_scores, ws.tile_expert,
             ws.tile_valid_rows, ws.tile_assign, ws.total_tiles});
        e.dynamic(sched, 7, words({t, top_k, h_word, max_tiles}), tok_w0);
        if (after_router_hist) {
          after_router_hist();
        }
      }
    } else {
      auto &sched = e.emit(
          "moe_nax", "omlx_m5_moe_nax_router_top8_bucket_schedule_bm64",
          {.width = 256u}, {.width = 256u},
          {router_logits, route_ids, route_scores, ws.tile_expert,
           ws.tile_valid_rows, ws.tile_assign, ws.total_tiles});
      e.dynamic(sched, 7, words({t, top_k, h, max_tiles}), tok_w0);
      if (after_router_hist) {
        after_router_hist();
      }
    }
  } else if (num_experts > 256u && wbm == 64u) {
    emit_moe_bucket_512_bm64(e, ws, route_ids, t, top_k, h, max_tiles, tok_w0);
  } else if (wbm == 64u &&
             emit_moe_bucket_256_par64_bm64(e, ws, route_ids, t, top_k, h, f,
                                            num_experts, max_tiles, tok_w0)) {
  } else {
    const char *sched_fn =
        num_experts > 256u
            ? (wbm == 16u ? "omlx_m5_moe_bucket_512_bm16"
                          : "omlx_m5_moe_bucket_512_bm32")
            : "omlx_m5_moe_nax_bucket_schedule_bm64";
    auto &sched = e.emit(
        "moe_nax", sched_fn, {.width = 256u}, {.width = 256u},
        {route_ids, ws.tile_expert, ws.tile_valid_rows, ws.tile_assign,
         ws.total_tiles});
    e.dynamic(sched, 5, words({t, top_k, h, max_tiles}), tok_w0);
  }

  const U32 up_x_tiles_64 = (f + 63u) / 64u;
  const U32 up_x_tiles_32 = (f + 31u) / 32u;
  const U32 dn_bn = (wbm == 16u || wbm == 32u) ? 128u : 64u;
  const U32 dn_x_tiles = (h + dn_bn - 1u) / dn_bn;
  if (is_mivfp4) {
    const bool coloc = is_moe_mivfp4_colocated_pair(gw, uw);
    const Ref gw_c = moe_mivfp4_codes_plane(gw);
    const Ref gw_ms = moe_mivfp4_ms_plane(gw);
    const Ref uw_c = coloc ? gw_c : moe_mivfp4_codes_plane(uw);
    const Ref uw_ms = coloc ? gw_ms : moe_mivfp4_ms_plane(uw);
    const std::string up_pfx = moe_mivfp4_prefix(gw);
    const std::string dn_pfx = moe_mivfp4_prefix(dw);
    const Ref eff_mid_ra =
        (ws.mid_ra.buffer != nullptr) ? ws.mid_ra : ws.mid_sa;
    if (use_w4a8_down) {
      const char *up_bm_sfx =
          (wbm == 16u) ? "_w4a8_nax_swiglu_bm16_out64_sk1_fwht64_a8"
                       : "_w4a8_nax_swiglu_bm64_out64_sk1_fwht64_a8";
      const char *up_tag =
          (wbm == 16u) ? "moe_mivfp4_w4a8_swiglu_bm16_out64_sk1_fwht64_a8_v2"
                       : "moe_mivfp4_w4a8_swiglu_bm64_out64_sk1_fwht64_a8_v2";
      const std::string up_fn = "omlx_m5_moe_" + up_pfx + up_bm_sfx;
      auto &up_nax = e.emit(
          "w4a8_moe_nax", up_fn, make_wide_grid(up_x_tiles_64, 128u),
          {.width = 128u},
          {a8_qa, a8_sa, ws.tile_assign, ws.tile_expert, ws.tile_valid_rows,
           ws.total_tiles, gw_c, gw_ms, uw_c, uw_ms, ws.mid_qa,
           ws.mid_sa, eff_mid_ra});
      e.dynamic(up_nax, 13,
                words({f, h, U32(gw.padded_k), gemm_max_tiles_word, packed_a8_mp,
                       mid_reserved}));
      e.record_weight(gw, f, h, "moe_w4a8_nax_m5_v2", up_tag, {},
                      "legacy_route_v1", {}, false, explicit_t);
      e.record_weight(uw, f, h, "moe_w4a8_nax_m5_v2", up_tag, {},
                      "legacy_route_v1", {}, false, explicit_t);

      const char *dn_bm_sfx =
          (wbm == 16u)
              ? "_w4a8_nax_down_scatter_bm16_bn128_sk1"
              : (wbm == 32u ? "_w4a8_nax_down_scatter_bm32_bn128_sk1"
                            : "_w4a8_nax_down_scatter_bm64_bn64_sk1");
      const char *dn_tag =
          (wbm == 16u)
              ? "moe_mivfp4_w4a8_down_bm16_bn128_sk1_v2"
              : (wbm == 32u ? "moe_mivfp4_w4a8_down_bm32_bn128_sk1_v2"
                            : "moe_mivfp4_w4a8_down_bm64_bn64_sk1_v2");
      const std::string dn_fn = "omlx_m5_moe_" + dn_pfx + dn_bm_sfx;
      auto &dn_nax = e.emit(
          "w4a8_moe_nax", dn_fn, make_wide_grid(dn_x_tiles, 128u),
          {.width = 128u},
          {ws.mid_qa, ws.mid_sa, ws.tile_expert, ws.tile_valid_rows,
           ws.tile_assign, ws.total_tiles, route_scores,
           moe_mivfp4_codes_plane(dw), moe_mivfp4_ms_plane(dw), expert_output});
      e.dynamic(dn_nax, 10,
                words({h, f, U32(dw.padded_k), gemm_max_tiles_word, ws.max_rows,
                       qwen4_round ? 0x80000000u : 0u}));
      e.record_weight(dw, h, f, "moe_w4a8_nax_m5_v2", dn_tag, {},
                      "legacy_route_v1", {}, false, explicit_t);
    } else {
      const std::string up_fn =
          "omlx_m5_moe_" + up_pfx + "_w4a8_nax_swiglu_bm64_out64_sk1";
      auto &up_nax = e.emit(
          "w4a8_moe_nax", up_fn, make_wide_grid(up_x_tiles_32, 128u),
          {.width = 128u},
          {a8_qa, a8_sa, ws.tile_assign, ws.tile_expert, ws.tile_valid_rows,
           ws.total_tiles, gw_c, gw_ms, uw_c, uw_ms, ws.mid_f16});
      e.dynamic(up_nax, 11,
                words({f, h, U32(gw.padded_k), gemm_max_tiles_word, packed_a8_mp,
                       0u}));
      e.record_weight(gw, f, h, "moe_w4a8_nax_m5_v1",
                      "moe_mivfp4_w4a8_swiglu_bm64_out64_sk1_v1", {},
                      "legacy_route_v1", {}, false, explicit_t);
      e.record_weight(uw, f, h, "moe_w4a8_nax_m5_v1",
                      "moe_mivfp4_w4a8_swiglu_bm64_out64_sk1_v1", {},
                      "legacy_route_v1", {}, false, explicit_t);

      if (dw.has_fwht64()) {
        auto &mid_rot = e.emit(
            "moe_nax", "omlx_m5_moe_nax_mid_fwht64_bf16",
            {.width = U64(f / 64u) * 32u, .height = U64(max_tiles) * 8u},
            {.width = 32u}, {ws.mid_f16, ws.total_tiles});
        e.dynamic(mid_rot, 2, words({t, top_k, f, max_tiles}), tok_w0);
      }

      const std::string dn_fn =
          "omlx_m5_moe_" + dn_pfx + "_nax_down_scatter_bm64_bn64_sk1";
      auto &dn_nax = e.emit(
          "moe_nax", dn_fn, make_wide_grid(dn_x_tiles, 128u), {.width = 128u},
          {ws.mid_f16, ws.tile_expert, ws.tile_valid_rows, ws.tile_assign,
           ws.total_tiles, route_scores, moe_mivfp4_codes_plane(dw),
           moe_mivfp4_ms_plane(dw), expert_output});
      e.dynamic(dn_nax, 9,
                words({h, f, U32(dw.padded_k), gemm_max_tiles_word,
                       top_k | (qwen4_round ? 0x80000000u : 0u)}));
      e.record_weight(dw, h, f, "moe_nax_m5_v1",
                      "moe_mivfp4_nax_down_bm64_sk1_v1", {}, "legacy_route_v1",
                      {}, false, explicit_t);
    }
  } else if (is_mxfp4) {
    if (use_w4a8_down) {
      auto &up_nax = e.emit(
          "w4a8_moe_nax",
          "omlx_m5_moe_mxfp4_w4a8_nax_swiglu_bm64_out64_sk1_fwht64_a8",
          make_wide_grid(up_x_tiles_64, 128u), {.width = 128u},
          {a8_qa, a8_sa, ws.tile_assign, ws.tile_expert, ws.tile_valid_rows,
           ws.total_tiles, plane(gw, "data"), plane(gw, "scale"),
           plane(uw, "data"), plane(uw, "scale"), ws.mid_qa, ws.mid_sa,
           ws.mid_ra});
      e.dynamic(up_nax, 13,
                words({f, h, U32(gw.padded_k), gemm_max_tiles_word, packed_a8_mp,
                       mid_reserved}));
      e.record_weight(gw, f, h, "moe_w4a8_nax_m5_v2",
                      "moe_w4a8_swiglu_bm64_out64_sk1_fwht64_a8_v2", {},
                      "legacy_route_v1", {}, false, explicit_t);
      e.record_weight(uw, f, h, "moe_w4a8_nax_m5_v2",
                      "moe_w4a8_swiglu_bm64_out64_sk1_fwht64_a8_v2", {},
                      "legacy_route_v1", {}, false, explicit_t);

      auto &dn_nax = e.emit(
          "w4a8_moe_nax",
          "omlx_m5_moe_mxfp4_w4a8_nax_down_scatter_bm64_bn64_sk1",
          make_wide_grid(dn_x_tiles, 128u), {.width = 128u},
          {ws.mid_qa, ws.mid_sa, ws.tile_expert, ws.tile_valid_rows,
           ws.tile_assign, ws.total_tiles, route_scores, plane(dw, "data"),
           plane(dw, "scale"), expert_output});
      e.dynamic(dn_nax, 10,
                words({h, f, U32(dw.padded_k), gemm_max_tiles_word, ws.max_rows,
                       qwen4_round ? 0x80000000u : 0u}));
      e.record_weight(dw, h, f, "moe_w4a8_nax_m5_v2",
                      "moe_w4a8_down_bm64_bn64_sk1_v2", {}, "legacy_route_v1",
                      {}, false, explicit_t);
    } else {
      auto &up_nax = e.emit(
          "w4a8_moe_nax", "omlx_m5_moe_mxfp4_w4a8_nax_swiglu_bm64_out64_sk1",
          make_wide_grid(up_x_tiles_32, 128u), {.width = 128u},
          {a8_qa, a8_sa, ws.tile_assign, ws.tile_expert, ws.tile_valid_rows,
           ws.total_tiles, plane(gw, "data"), plane(gw, "scale"),
           plane(uw, "data"), plane(uw, "scale"), ws.mid_f16});
      e.dynamic(up_nax, 11,
                words({f, h, U32(gw.padded_k), gemm_max_tiles_word, packed_a8_mp,
                       0u}));
      e.record_weight(gw, f, h, "moe_w4a8_nax_m5_v1",
                      "moe_w4a8_swiglu_bm64_out64_sk1_v1", {},
                      "legacy_route_v1", {}, false, explicit_t);
      e.record_weight(uw, f, h, "moe_w4a8_nax_m5_v1",
                      "moe_w4a8_swiglu_bm64_out64_sk1_v1", {},
                      "legacy_route_v1", {}, false, explicit_t);

      if (dw.has_fwht64()) {
        auto &mid_rot = e.emit(
            "moe_nax", "omlx_m5_moe_nax_mid_fwht64_bf16",
            {.width = U64(f / 64u) * 32u, .height = U64(max_tiles) * 8u},
            {.width = 32u}, {ws.mid_f16, ws.total_tiles});
        e.dynamic(mid_rot, 2, words({t, top_k, f, max_tiles}), tok_w0);
      }

      auto &dn_nax = e.emit(
          "moe_nax", "omlx_m5_moe_mxfp4_nax_down_scatter_bm64_bn64_sk1",
          make_wide_grid(dn_x_tiles, 128u), {.width = 128u},
          {ws.mid_f16, ws.tile_expert, ws.tile_valid_rows, ws.tile_assign,
           ws.total_tiles, route_scores, plane(dw, "data"), plane(dw, "scale"),
           expert_output});
      e.dynamic(dn_nax, 9,
                words({h, f, U32(dw.padded_k), gemm_max_tiles_word,
                       top_k | (qwen4_round ? 0x80000000u : 0u)}));
      e.record_weight(dw, h, f, "moe_nax_m5_v1", "moe_nax_down_bm64_sk1_v1", {},
                      "legacy_route_v1", {}, false, explicit_t);
    }
  } else {
    U32 ub = 0, ug = 0, db = 0, dg = 0;
    (void)moe_nax_affine_parse(gw.format, ub, ug);
    (void)moe_nax_affine_parse(dw.format, db, dg);

    auto code_plane = [](const MaterializedWeightView &w, U32 bits) -> Ref {
      if (bits == 3u) return plane(w, "low_2bit");
      if (bits == 8u) return plane(w, "code");
      return plane(w, "base_code");
    };
    auto high_plane = [](const MaterializedWeightView &w, U32 bits) -> Ref {
      if (bits == 3u || bits == 5u) return plane(w, "high_bit");
      return plane(w, "high_2bit");
    };

    if (use_w4a8_down) {
      const std::string up_fn = "omlx_m5_moe_affine_w4a8_nax_swiglu_q" +
                                std::to_string(ub) + "_g" + std::to_string(ug) +
                                "_bm64_out64_sk1_fwht64_a8";
      if (ub == 4u || ub == 8u) {
        auto &up_nax = e.emit(
            "w4a8_moe_nax", up_fn, make_wide_grid(up_x_tiles_64, 128u),
            {.width = 128u},
            {a8_qa, a8_sa, a8_ra, ws.tile_assign, ws.tile_expert,
             ws.tile_valid_rows, ws.total_tiles, code_plane(gw, ub),
             plane(gw, "scale"), plane(gw, "bias"), code_plane(uw, ub),
             plane(uw, "scale"), plane(uw, "bias"), ws.mid_qa, ws.mid_sa,
             ws.mid_ra});
        e.dynamic(up_nax, 16,
                  words({f, h, U32(gw.padded_k), gemm_max_tiles_word, packed_a8_mp,
                         mid_reserved}));
      } else {
        auto &up_nax = e.emit(
            "w4a8_moe_nax", up_fn, make_wide_grid(up_x_tiles_64, 128u),
            {.width = 128u},
            {a8_qa, a8_sa, a8_ra, ws.tile_assign, ws.tile_expert,
             ws.tile_valid_rows, ws.total_tiles, code_plane(gw, ub),
             high_plane(gw, ub), plane(gw, "scale"), plane(gw, "bias"),
             code_plane(uw, ub), high_plane(uw, ub), plane(uw, "scale"),
             plane(uw, "bias"), ws.mid_qa, ws.mid_sa, ws.mid_ra});
        e.dynamic(up_nax, 18,
                  words({f, h, U32(gw.padded_k), gemm_max_tiles_word, packed_a8_mp,
                         mid_reserved}));
      }
      e.record_weight(gw, f, h, "moe_w4a8_nax_m5_v2",
                      "moe_affine_w4a8_swiglu_bm64_out64_sk1_fwht64_a8_v2", {},
                      "legacy_route_v1", {}, false, explicit_t);
      e.record_weight(uw, f, h, "moe_w4a8_nax_m5_v2",
                      "moe_affine_w4a8_swiglu_bm64_out64_sk1_fwht64_a8_v2", {},
                      "legacy_route_v1", {}, false, explicit_t);

      const std::string dn_fn = "omlx_m5_moe_affine_w4a8_nax_down_scatter_q" +
                                std::to_string(db) + "_g" + std::to_string(dg) +
                                "_bm64_bn64_sk1";
      if (db == 4u || db == 8u) {
        auto &dn_nax = e.emit(
            "w4a8_moe_nax", dn_fn, make_wide_grid(dn_x_tiles, 128u),
            {.width = 128u},
            {ws.mid_qa, ws.mid_sa, ws.mid_ra, ws.tile_expert,
             ws.tile_valid_rows, ws.tile_assign, ws.total_tiles, route_scores,
             code_plane(dw, db), plane(dw, "scale"), plane(dw, "bias"),
             expert_output});
        e.dynamic(dn_nax, 12,
                  words({h, f, U32(dw.padded_k), gemm_max_tiles_word,
                         ws.max_rows, 0u}));
      } else {
        auto &dn_nax = e.emit(
            "w4a8_moe_nax", dn_fn, make_wide_grid(dn_x_tiles, 128u),
            {.width = 128u},
            {ws.mid_qa, ws.mid_sa, ws.mid_ra, ws.tile_expert,
             ws.tile_valid_rows, ws.tile_assign, ws.total_tiles, route_scores,
             code_plane(dw, db), high_plane(dw, db), plane(dw, "scale"),
             plane(dw, "bias"), expert_output});
        e.dynamic(dn_nax, 13,
                  words({h, f, U32(dw.padded_k), gemm_max_tiles_word,
                         ws.max_rows, 0u}));
      }
      e.record_weight(dw, h, f, "moe_w4a8_nax_m5_v2",
                      "moe_affine_w4a8_down_bm64_bn64_sk1_v2", {},
                      "legacy_route_v1", {}, false, explicit_t);
    } else {
      const std::string up_fn = "omlx_m5_moe_affine_w4a8_nax_swiglu_q" +
                                std::to_string(ub) + "_g" + std::to_string(ug) +
                                "_bm64_out64_sk1";
      if (ub == 4u || ub == 8u) {
        auto &up_nax = e.emit(
            "w4a8_moe_nax", up_fn, make_wide_grid(up_x_tiles_32, 128u),
            {.width = 128u},
            {a8_qa, a8_sa, a8_ra, ws.tile_assign, ws.tile_expert,
             ws.tile_valid_rows, ws.total_tiles, code_plane(gw, ub),
             plane(gw, "scale"), plane(gw, "bias"), code_plane(uw, ub),
             plane(uw, "scale"), plane(uw, "bias"), ws.mid_f16});
        e.dynamic(up_nax, 14,
                  words({f, h, U32(gw.padded_k), gemm_max_tiles_word, packed_a8_mp,
                         0u}));
      } else {
        auto &up_nax = e.emit(
            "w4a8_moe_nax", up_fn, make_wide_grid(up_x_tiles_32, 128u),
            {.width = 128u},
            {a8_qa, a8_sa, a8_ra, ws.tile_assign, ws.tile_expert,
             ws.tile_valid_rows, ws.total_tiles, code_plane(gw, ub),
             high_plane(gw, ub), plane(gw, "scale"), plane(gw, "bias"),
             code_plane(uw, ub), high_plane(uw, ub), plane(uw, "scale"),
             plane(uw, "bias"), ws.mid_f16});
        e.dynamic(up_nax, 16,
                  words({f, h, U32(gw.padded_k), gemm_max_tiles_word, packed_a8_mp,
                         0u}));
      }
      e.record_weight(gw, f, h, "moe_w4a8_nax_m5_v1",
                      "moe_affine_w4a8_swiglu_bm64_out64_sk1_v1", {},
                      "legacy_route_v1", {}, false, explicit_t);
      e.record_weight(uw, f, h, "moe_w4a8_nax_m5_v1",
                      "moe_affine_w4a8_swiglu_bm64_out64_sk1_v1", {},
                      "legacy_route_v1", {}, false, explicit_t);

      if (dw.has_fwht64()) {
        auto &mid_rot = e.emit(
            "moe_nax", "omlx_m5_moe_nax_mid_fwht64_bf16",
            {.width = U64(f / 64u) * 32u, .height = U64(max_tiles) * 8u},
            {.width = 32u}, {ws.mid_f16, ws.total_tiles});
        e.dynamic(mid_rot, 2, words({t, top_k, f, max_tiles}), tok_w0);
      }

      const std::string dn_fn = "omlx_m5_moe_affine_nax_down_scatter_q" +
                                std::to_string(db) + "_g" + std::to_string(dg) +
                                "_bm64_bn64_sk1";
      if (db == 4u || db == 8u) {
        auto &dn_nax = e.emit(
            "moe_nax", dn_fn, make_wide_grid(dn_x_tiles, 128u), {.width = 128u},
            {ws.mid_f16, ws.tile_expert, ws.tile_valid_rows, ws.tile_assign,
             ws.total_tiles, route_scores, code_plane(dw, db),
             plane(dw, "scale"), plane(dw, "bias"), expert_output});
        e.dynamic(dn_nax, 10,
                  words({h, f, U32(dw.padded_k), gemm_max_tiles_word, top_k}));
      } else {
        auto &dn_nax = e.emit(
            "moe_nax", dn_fn, make_wide_grid(dn_x_tiles, 128u), {.width = 128u},
            {ws.mid_f16, ws.tile_expert, ws.tile_valid_rows, ws.tile_assign,
             ws.total_tiles, route_scores, code_plane(dw, db),
             high_plane(dw, db), plane(dw, "scale"), plane(dw, "bias"),
             expert_output});
        e.dynamic(dn_nax, 11,
                  words({h, f, U32(dw.padded_k), gemm_max_tiles_word, top_k}));
      }
      e.record_weight(dw, h, f, "moe_nax_m5_v1",
                      "moe_affine_nax_down_bm64_sk1_v1", {}, "legacy_route_v1",
                      {}, false, explicit_t);
    }
  }

  if (emit_reduce) {
    auto &reduce =
        e.emit("mlp", "omlx_m5_moe_topk_reduce", {.width = U64(t) * h},
               {.width = 128u}, {expert_output, routed});
    e.dynamic(reduce, 2, words({t, top_k, h, 0u}), tok_w0);
  }
  return true;
}

// Phase 3 WP 3A: Hardware-Native MoE MXFP4 W4A4 Prefill FFN (Zero .miv v2 Repack).
// Consumes shared tiled MXFP4 (a4_codes, a4_scales, a4_mp) produced by RMSNorm+A4.
// Mode B reuses existing MoeNaxWorkspace::mid_qa / mid_sa (zero extra workspace!).
inline bool emit_moe_w4a4_nax_ffn(
    Encoder &e, const MoeNaxWorkspace &ws,
    const MaterializedWeightView &gw, const MaterializedWeightView &uw,
    const MaterializedWeightView &dw, Ref a4_codes, Ref a4_scales,
    U32 a4_mp, Ref route_ids, Ref route_scores, Ref expert_output, Ref routed,
    U32 t, U32 h, U32 f, U32 top_k = 8u, U32 num_experts = 256u,
    std::optional<U32> explicit_t = {}, Ref router_logits = {},
    bool emit_reduce = true, bool w4a4_down_proj = true) {
  if (!ws.active || t == 0u || t > ws.max_t || top_k == 0u || top_k > 16u ||
      num_experts == 0u || num_experts > 512u || a4_mp > 0x00FFFFFFu ||
      !moe_nax_weight_eligible(gw, uw, dw, h, f) ||
      gw.format != "mxfp4_e2m1_g32_e8m0_v1" ||
      dw.format != "mxfp4_e2m1_g32_e8m0_v1" ||
      a4_codes.buffer == nullptr || a4_scales.buffer == nullptr || a4_mp < t ||
      (h % 128u) != 0u || (f % 128u) != 0u) {
    return false;
  }

  const U32 max_tiles = moe_nax_max_tiles(t, top_k, num_experts);
  // Dual-model W4A8 MoE workspace & Mode-B down_scatter coverage:
  // - Qwen4-35B-A3B     (h=2048, f=512, shared_f=512, hc_count=4, hc_lowrank=256, 256x8 MoE, 30L GDN + 10L QSA)
  // - Qwen3.8-Flash-Next (h=2560, f=640, shared_f=640, hc_count=4, hc_lowrank=320, 512x10 MoE, 36L GDN + 12L QSA)
  // MoeNaxWorkspace::allocate sizes max_rows = ((max_t * top_k + 7)/8 + num_experts) * 8 >= max_tiles * 8,
  // guaranteeing 100% use_w4a8_down = true for colocated gate+up + fwht64 down_proj across t=1..max_t.
  if (ws.max_rows < max_tiles * 8u) {
    return false;
  }
  const std::optional<U32> tok_w0 =
      explicit_t.has_value() ? std::optional<U32>{} : std::optional<U32>{0u};
  const U32 max_wtiles = std::min<U32>(
      max_tiles,
      U32((U64(t) * U64(top_k) + 63ULL) / 64ULL + U64(num_experts)));
  const bool use_gx32 = e.profile.capacity >= 1152u;
  const U32 gemm_max_tiles_word = max_tiles | (use_gx32 ? 0x80000000u : 0u);
  const bool use_w4a4_down =
      (dw.has_fwht64() || w4a4_down_proj) &&
      (ws.mid_qa.buffer != nullptr) && (ws.mid_sa.buffer != nullptr) &&
      (ws.max_rows >= max_tiles * 8u);
  const U32 mid_reserved =
      ws.max_rows | (dw.has_fwht64() ? 0u : 0x80000000u);
  auto make_wide_grid = [&](U32 n_col_tiles, U32 tptg) -> MetalDispatchSize {
    if (use_gx32) {
      return {.width = 32ULL * U64(tptg),
              .height = U64((max_wtiles + 31u) / 32u) * U64(n_col_tiles)};
    }
    return {.width = U64(n_col_tiles) * U64(tptg), .height = max_wtiles};
  };

  const U32 up_x_tiles_64_a4 = (f + 63u) / 64u;
  (void)up_x_tiles_64_a4;
  const U32 packed_a4_mp = (a4_mp & 0x00FFFFFFu) | (top_k << 24u);
  if (router_logits.buffer != nullptr && top_k == 8u && num_experts == 256u) {
    auto &sched = e.emit(
        "moe_nax", "omlx_m5_moe_nax_router_top8_bucket_schedule_bm64",
        {.width = 256u}, {.width = 256u},
        {router_logits, route_ids, route_scores, ws.tile_expert,
         ws.tile_valid_rows, ws.tile_assign, ws.total_tiles});
    e.dynamic(sched, 7, words({t, top_k, h, max_tiles}), tok_w0);
  } else if (num_experts > 256u) {
    emit_moe_bucket_512_bm64(e, ws, route_ids, t, top_k, h, max_tiles, tok_w0);
  } else {
    auto &sched = e.emit(
        "moe_nax", "omlx_m5_moe_nax_bucket_schedule_bm64", {.width = 256u},
        {.width = 256u},
        {route_ids, ws.tile_expert, ws.tile_valid_rows, ws.tile_assign,
         ws.total_tiles});
    e.dynamic(sched, 5, words({t, top_k, h, max_tiles}), tok_w0);
  }

  const U32 up_x_tiles_64 = (f + 63u) / 64u;
  const U32 up_x_tiles_32 = (f + 31u) / 32u;
  const U32 dn_x_tiles = (h + 63u) / 64u;
  if (use_w4a4_down) {
    auto &up_nax = e.emit(
        "w4a4_moe_nax",
        "omlx_m5_moe_mxfp4_w4a4_nax_swiglu_bm64_out64_sk1_fwht64_a4",
        make_wide_grid(up_x_tiles_64, 128u), {.width = 128u},
        {a4_codes, a4_scales, ws.tile_assign, ws.tile_expert,
         ws.tile_valid_rows, ws.total_tiles, plane(gw, "data"),
         plane(gw, "scale"), plane(uw, "data"), plane(uw, "scale"),
         ws.mid_qa, ws.mid_sa});
    e.dynamic(up_nax, 12,
              words({f, h, U32(gw.padded_k), gemm_max_tiles_word, packed_a4_mp,
                     mid_reserved}));
    e.dynamic(up_nax, 13, nax_mxfp4_byte_lut_sh_bytes());
    e.record_weight(gw, f, h, "moe_w4a4_nax_m5_v1",
                    "moe_w4a4_swiglu_bm64_out64_sk1_fwht64_a4_v1", {},
                    "w4a4_prefill_v1", {}, false, explicit_t);
    e.record_weight(uw, f, h, "moe_w4a4_nax_m5_v1",
                    "moe_w4a4_swiglu_bm64_out64_sk1_fwht64_a4_v1", {},
                    "w4a4_prefill_v1", {}, false, explicit_t);

    auto &dn_nax = e.emit(
        "w4a4_moe_nax",
        "omlx_m5_moe_mxfp4_w4a4_nax_down_scatter_bm64_bn64_sk1",
        make_wide_grid(dn_x_tiles, 128u), {.width = 128u},
        {ws.mid_qa, ws.mid_sa, ws.tile_expert, ws.tile_valid_rows,
         ws.tile_assign, ws.total_tiles, route_scores, plane(dw, "data"),
         plane(dw, "scale"), expert_output});
    e.dynamic(dn_nax, 10,
              words({h, f, U32(dw.padded_k), gemm_max_tiles_word, ws.max_rows,
                     0u}));
    e.dynamic(dn_nax, 11, nax_mxfp4_byte_lut_sh_bytes());
    e.record_weight(dw, h, f, "moe_w4a4_nax_m5_v1",
                    "moe_w4a4_down_bm64_bn64_sk1_v1", {}, "w4a4_prefill_v1",
                    {}, false, explicit_t);
  } else {
    auto &up_nax = e.emit(
        "w4a4_moe_nax", "omlx_m5_moe_mxfp4_w4a4_nax_swiglu_bm64_out64_sk1",
        make_wide_grid(up_x_tiles_32, 128u), {.width = 128u},
        {a4_codes, a4_scales, ws.tile_assign, ws.tile_expert,
         ws.tile_valid_rows, ws.total_tiles, plane(gw, "data"),
         plane(gw, "scale"), plane(uw, "data"), plane(uw, "scale"),
         ws.mid_f16});
    e.dynamic(up_nax, 11,
              words({f, h, U32(gw.padded_k), gemm_max_tiles_word, packed_a4_mp, 0u}));
    e.dynamic(up_nax, 12, nax_mxfp4_byte_lut_sh_bytes());
    e.record_weight(gw, f, h, "moe_w4a4_nax_m5_v1",
                    "moe_w4a4_swiglu_bm64_out64_sk1_v1", {}, "w4a4_prefill_v1",
                    {}, false, explicit_t);
    e.record_weight(uw, f, h, "moe_w4a4_nax_m5_v1",
                    "moe_w4a4_swiglu_bm64_out64_sk1_v1", {}, "w4a4_prefill_v1",
                    {}, false, explicit_t);

    if (dw.has_fwht64()) {
      auto &mid_rot = e.emit(
          "moe_nax", "omlx_m5_moe_nax_mid_fwht64_bf16",
          {.width = U64(f / 64u) * 32u, .height = U64(max_tiles) * 8u},
          {.width = 32u}, {ws.mid_f16, ws.total_tiles});
      e.dynamic(mid_rot, 2, words({t, top_k, f, max_tiles}), tok_w0);
    }

    auto &dn_nax = e.emit(
        "moe_nax", "omlx_m5_moe_mxfp4_nax_down_scatter_bm64_bn64_sk1",
        make_wide_grid(dn_x_tiles, 128u), {.width = 128u},
        {ws.mid_f16, ws.tile_expert, ws.tile_valid_rows, ws.tile_assign,
         ws.total_tiles, route_scores, plane(dw, "data"), plane(dw, "scale"),
         expert_output});
    e.dynamic(dn_nax, 9,
              words({h, f, U32(dw.padded_k), gemm_max_tiles_word, top_k}));
    e.record_weight(dw, h, f, "moe_nax_m5_v1", "moe_nax_down_bm64_sk1_v1", {},
                    "legacy_route_v1", {}, false, explicit_t);
  }

  if (emit_reduce) {
    auto &reduce =
        e.emit("mlp", "omlx_m5_moe_topk_reduce", {.width = U64(t) * h},
               {.width = 128u}, {expert_output, routed});
    e.dynamic(reduce, 2, words({t, top_k, h, 0u}), tok_w0);
  }
  return true;
}

// ===========================================================================
// Dim B T=1 Pure-AR Fused 9-Expert (Top-8 Routed + 1 Shared) Lowering Helpers
// ===========================================================================

inline bool moe9_t1_enabled() {
  if (const char *env = std::getenv("OMLX_M5_DISABLE_MOE9_T1");
      env != nullptr && std::string_view(env) == "1") {
    return false;
  }
  return true;
}

inline bool can_moe9_router_fused_t1(const MaterializedWeightView &router_w,
                                     const AffineNaxCache *affine_cache, U32 h,
                                     U32 num_experts = 256u) {
  if (!moe9_t1_enabled() || num_experts != 256u || router_w.has_fwht64() ||
      router_w.parent_shape.size() != 2u || router_w.row_count != 256u ||
      router_w.in_features != h || h < 64u || (h % 64u) != 0u) {
    return false;
  }
  if (router_w.format == "direct_bf16_v1") {
    return true;
  }
  if (affine_nax_bits(router_w.format) == 8u) {
    if (affine_cache != nullptr) {
      if (const auto *tw = affine_cache->find(router_w.object_id);
          tw != nullptr && tw->bits == 8u && tw->bn == 16u && tw->n == 256u &&
          tw->k == h) {
        return true;
      }
    }
    if (is_oq_nax_pretiled_layout(router_w.layout)) {
      return true;
    }
    const U32 gs = affine_nax_group_size(router_w.format);
    if (router_w.layout == "oq_rowsplit_k128_v1" && (gs == 64u || gs == 128u) &&
        router_w.padded_k >= h && (router_w.padded_k % gs) == 0u) {
      return true;
    }
  }
  return false;
}

inline bool can_moe9_shared_gate_fused_t1(const MaterializedWeightView &sgate_w,
                                          const AffineNaxCache *affine_cache,
                                          U32 h) {
  if (sgate_w.has_fwht64() || sgate_w.parent_shape.size() != 2u ||
      sgate_w.row_count != 1u || sgate_w.in_features != h || h < 64u ||
      (h % 64u) != 0u) {
    return false;
  }
  if (sgate_w.format == "direct_bf16_v1") {
    return true;
  }
  if (affine_nax_bits(sgate_w.format) == 8u) {
    if (affine_cache != nullptr) {
      if (const auto *tw = affine_cache->find(sgate_w.object_id);
          tw != nullptr && tw->bits == 8u && tw->bn == 16u && tw->n == 1u &&
          tw->k == h) {
        return true;
      }
    }
    if (is_oq_nax_pretiled_layout(sgate_w.layout)) {
      return true;
    }
    const U32 gs = affine_nax_group_size(sgate_w.format);
    if (sgate_w.layout == "oq_rowsplit_k128_v1" && (gs == 64u || gs == 128u) &&
        sgate_w.padded_k >= h && (sgate_w.padded_k % gs) == 0u) {
      return true;
    }
  }
  return false;
}

inline bool moe9_resolve_shared_mxfp4(const MaterializedWeightView &w,
                                      const Mxfp4NaxCache *mxfp4_cache, U32 n,
                                      U32 k, Ref *out_codes, Ref *out_scales,
                                      bool *out_tiled) {
  if (w.format != "mxfp4_e2m1_g32_e8m0_v1" || w.parent_shape.size() != 2u ||
      w.row_count != n || w.in_features != k || n >= 65536u || k < 128u ||
      (k % 128u) != 0u) {
    return false;
  }
  if (mxfp4_cache != nullptr) {
    if (const auto *tw = mxfp4_cache->find(w.object_id);
        tw != nullptr && tw->bn == 16u && tw->n == n && tw->k == k) {
      if (out_codes) *out_codes = tw->codes;
      if (out_scales) *out_scales = tw->scales;
      if (out_tiled) *out_tiled = true;
      return true;
    }
  }
  if (w.layout == "mx_nax_tiled_bk128_v1") {
    if (out_codes) *out_codes = plane(w, "nax_data");
    if (out_scales) *out_scales = plane(w, "nax_scale");
    if (out_tiled) *out_tiled = true;
    return true;
  }
  if (w.layout == "mx_rowsplit_k128_v1" && w.padded_k >= k &&
      (w.padded_k % 128u) == 0u) {
    if (out_codes) *out_codes = plane(w, "data");
    if (out_scales) *out_scales = plane(w, "scale");
    if (out_tiled) *out_tiled = false;
    return true;
  }
  return false;
}

inline bool can_moe9_mxfp4_t1(
    const MoeNaxWorkspace &ws, const MaterializedWeightView &gw,
    const MaterializedWeightView &uw, const MaterializedWeightView &dw,
    const MaterializedWeightView &shared_gw,
    const MaterializedWeightView &shared_uw,
    const MaterializedWeightView &shared_dw, const Mxfp4NaxCache *mxfp4_cache,
    U32 t, U32 h, U32 f, U32 shared_f, U32 top_k = 8u, U32 num_experts = 256u) {
  if (!moe9_t1_enabled() || !ws.active || t != 1u || top_k != 8u ||
      num_experts != 256u || shared_f != f || gw.has_fwht64() ||
      uw.has_fwht64() || shared_gw.has_fwht64() || shared_uw.has_fwht64()) {
    return false;
  }
  if (h < 128u || (h % 128u) != 0u || (h % 8u) != 0u || f < 128u ||
      (f % 128u) != 0u || (f % 16u) != 0u) {
    return false;
  }
  const auto is_expert_rowsplit = [](std::string_view layout) {
    return layout == "mx_expert_rowsplit_k128_v1" ||
           layout == "mx_rowsplit_k128_v1";
  };
  if (gw.format != "mxfp4_e2m1_g32_e8m0_v1" ||
      uw.format != "mxfp4_e2m1_g32_e8m0_v1" ||
      dw.format != "mxfp4_e2m1_g32_e8m0_v1" ||
      !is_expert_rowsplit(gw.layout) || !is_expert_rowsplit(uw.layout) ||
      !is_expert_rowsplit(dw.layout) || gw.padded_k != uw.padded_k ||
      gw.padded_k < h || (gw.padded_k % 128u) != 0u || dw.padded_k < f ||
      (dw.padded_k % 128u) != 0u) {
    return false;
  }
  bool tg = false, tu = false, td = false;
  if (!moe9_resolve_shared_mxfp4(shared_gw, mxfp4_cache, f, h, nullptr, nullptr,
                                 &tg) ||
      !moe9_resolve_shared_mxfp4(shared_uw, mxfp4_cache, f, h, nullptr, nullptr,
                                 &tu) ||
      !moe9_resolve_shared_mxfp4(shared_dw, mxfp4_cache, h, f, nullptr, nullptr,
                                 &td)) {
    return false;
  }
  if (tg != tu || (!tg && shared_gw.padded_k != shared_uw.padded_k)) {
    return false;
  }
  return ws.mid_f16.bytes >= U64(top_k + 1u) * U64(f) * 2ULL;
}

// Emits 1-TG omlx_m5_moe9_router_top8_shared_gate_t1 (computing router_logits,
// route_ids[8], route_scores[8], and optionally shared_gate_out[0] in one dispatch).
// Sets *fused_shared_gate_out = true when sgate_w was fused into this dispatch.
inline bool emit_moe9_router_top8_t1(
    Encoder &e, const MaterializedWeightView &router_w,
    const MaterializedWeightView *sgate_w, const AffineNaxCache *affine_cache,
    Ref norm, Ref zero, Ref router_logits_out, Ref route_ids_out,
    Ref route_scores_out, Ref shared_gate_out, U32 h,
    std::optional<U32> explicit_t = {}, bool *fused_shared_gate_out = nullptr) {
  if (fused_shared_gate_out) *fused_shared_gate_out = false;
  if (!can_moe9_router_fused_t1(router_w, affine_cache, h, 256u)) {
    return false;
  }

  U32 r_mode = 0u, r_pad_k = h, r_gs = 64u;
  Ref r_c = zero, r_a0 = zero, r_a1 = zero;
  if (router_w.format == "direct_bf16_v1") {
    r_mode = 0u;
    r_c = plane(router_w, "data");
  } else {
    r_gs = affine_nax_group_size(router_w.format);
    const TiledAffineWeight *tw =
        affine_cache ? affine_cache->find(router_w.object_id) : nullptr;
    if (tw && tw->bits == 8u && tw->bn == 16u && tw->n == 256u && tw->k == h) {
      r_mode = 1u;
      r_c = tw->codes;
      r_a0 = tw->sb;
      r_gs |= 0x80000000u;
    } else if (is_oq_nax_pretiled_layout(router_w.layout)) {
      r_mode = 1u;
      r_c = plane(router_w, "nax_codes");
      r_a0 = plane(router_w, "nax_sb");
      if (is_oq_nax_lane_v2_layout(router_w.layout)) {
        r_gs |= 0x80000000u;
      }
    } else {
      r_mode = 2u;
      r_pad_k = U32(router_w.padded_k);
      r_c = plane(router_w, "code");
      r_a0 = plane(router_w, "scale");
      r_a1 = plane(router_w, "bias");
    }
  }

  U32 sg_mode = 0u, sg_pad_k = h, sg_gs = 64u, sg_pad_n = 16u;
  Ref sg_c = zero, sg_a0 = zero, sg_a1 = zero;
  if (sgate_w != nullptr && shared_gate_out.buffer != nullptr &&
      can_moe9_shared_gate_fused_t1(*sgate_w, affine_cache, h)) {
    if (sgate_w->format == "direct_bf16_v1") {
      sg_mode = 1u;
      sg_c = plane(*sgate_w, "data");
    } else {
      sg_gs = affine_nax_group_size(sgate_w->format);
      const TiledAffineWeight *tw =
          affine_cache ? affine_cache->find(sgate_w->object_id) : nullptr;
      if (tw && tw->bits == 8u && tw->bn == 16u && tw->n == 1u && tw->k == h) {
        sg_mode = 2u;
        sg_c = tw->codes;
        sg_a0 = tw->sb;
        sg_pad_n = tw->padded_n;
        sg_gs |= 0x80000000u;
      } else if (is_oq_nax_pretiled_layout(sgate_w->layout)) {
        sg_mode = 2u;
        sg_c = plane(*sgate_w, "nax_codes");
        sg_a0 = plane(*sgate_w, "nax_sb");
        sg_pad_n = 16u;
        if (is_oq_nax_lane_v2_layout(sgate_w->layout)) {
          sg_gs |= 0x80000000u;
        }
      } else {
        sg_mode = 3u;
        sg_pad_k = U32(sgate_w->padded_k);
        sg_c = plane(*sgate_w, "code");
        sg_a0 = plane(*sgate_w, "scale");
        sg_a1 = plane(*sgate_w, "bias");
      }
    }
    if (fused_shared_gate_out) *fused_shared_gate_out = true;
  }

  Ref out_sg = shared_gate_out.buffer != nullptr ? shared_gate_out : router_logits_out;
  const U32 num_router_tgs = (sg_mode != 0u) ? 65u : 64u;
  const char *router_fn = (r_mode == 1u && (sg_mode == 0u || sg_mode == 2u))
                              ? "omlx_m5_moe9_router_q8_pretiled_65tg_t1"
                              : "omlx_m5_moe9_router_qmv_64tg_t1";
  auto &d = e.emit(
      "moe_nax", router_fn, {.width = U64(num_router_tgs) * 64u},
      {.width = 64u},
      {norm, r_c, r_a0, r_a1, sg_c, sg_a0, sg_a1, router_logits_out, out_sg});
  e.dynamic(d, 9,
            words({h, r_pad_k, r_gs, r_mode, sg_pad_k, sg_gs, sg_pad_n,
                   sg_mode}));
  auto &top8 = e.emit(
      "qwen_forward", "omlx_m5_forward_router_top8_logits",
      {.width = 32u, .height = 1u}, {.width = 32u},
      {router_logits_out, route_ids_out, route_scores_out});
  e.dynamic(top8, 3, words({1u, 256u}),
            explicit_t.has_value() ? std::optional<U32>{}
                                   : std::optional<U32>{0u});
  e.record_weight(router_w, 256u, h, "moe9_t1_v1", "moe9_router_64tg_t1_v2", {},
                  "legacy_route_v1", {}, false, explicit_t);
  if (sg_mode != 0u && sgate_w != nullptr) {
    e.record_weight(*sgate_w, 1u, h, "moe9_t1_v1", "moe9_router_sgate_t1_v2",
                    {}, "legacy_route_v1", {}, false, explicit_t);
  }
  return true;
}

// Emits the 2-dispatch T=1 9-expert (top-8 routed + 1 shared) MXFP4 FFN:
//   1. omlx_m5_moe9_mxfp4_kl16_swiglu_t1  ((f/4)*64, 9, 1) -> ws.mid_f16 (as [9, f] BF16)
//   2. omlx_m5_moe9_mxfp4_kl16_down_sk3_r8_t1 ((h/8)*96, 1, 1) -> delta_out ([1, h] BF16)
// Plugs directly into qwen_forward.cpp's add_normalize(hidden, delta, norm) with 0 extra add dispatch!
inline bool emit_moe9_mxfp4_t1(
    Encoder &e, const MoeNaxWorkspace &ws, const MaterializedWeightView &gw,
    const MaterializedWeightView &uw, const MaterializedWeightView &dw,
    const MaterializedWeightView &shared_gw,
    const MaterializedWeightView &shared_uw,
    const MaterializedWeightView &shared_dw, const Mxfp4NaxCache *mxfp4_cache,
    Ref norm, Ref route_ids, Ref route_scores, Ref shared_gate_logit,
    Ref delta_out, U32 h, U32 f, std::optional<U32> explicit_t = {},
    Ref residual_add_in = {}) {
  if (!can_moe9_mxfp4_t1(ws, gw, uw, dw, shared_gw, shared_uw, shared_dw,
                         mxfp4_cache, 1u, h, f, f, 8u, 256u)) {
    return false;
  }

  Ref sgc{}, sgs{}, suc{}, sus{}, sdc{}, sds{};
  bool up_tiled = false, u_tiled = false, dn_tiled = false;
  (void)moe9_resolve_shared_mxfp4(shared_gw, mxfp4_cache, f, h, &sgc, &sgs,
                                  &up_tiled);
  (void)moe9_resolve_shared_mxfp4(shared_uw, mxfp4_cache, f, h, &suc, &sus,
                                  &u_tiled);
  (void)moe9_resolve_shared_mxfp4(shared_dw, mxfp4_cache, h, f, &sdc, &sds,
                                  &dn_tiled);

  const U32 up_shared_pad_k = up_tiled ? h : U32(shared_gw.padded_k);
  auto &up_d = e.emit(
      "moe_nax", "omlx_m5_moe9_mxfp4_kl16_swiglu_t1",
      {.width = U64((f + 3u) / 4u) * 64u, .height = 9u}, {.width = 64u},
      {norm, route_ids, plane(gw, "data"), plane(gw, "scale"),
       plane(uw, "data"), plane(uw, "scale"), sgc, sgs, suc, sus, ws.mid_f16});
  e.dynamic(up_d, 11,
            words({f, h, U32(gw.padded_k), up_shared_pad_k,
                   up_tiled ? 1u : 0u, 256u, 8u, 0u}));
  e.record_weight(gw, f, h, "moe9_t1_v1", "moe9_mxfp4_swiglu_t1_v1", {},
                  "legacy_route_v1", {}, false, explicit_t);
  e.record_weight(uw, f, h, "moe9_t1_v1", "moe9_mxfp4_swiglu_t1_v1", {},
                  "legacy_route_v1", {}, false, explicit_t);
  e.record_weight(shared_gw, f, h, "moe9_t1_v1", "moe9_mxfp4_swiglu_t1_v1", {},
                  "legacy_route_v1", {}, false, explicit_t);
  e.record_weight(shared_uw, f, h, "moe9_t1_v1", "moe9_mxfp4_swiglu_t1_v1", {},
                  "legacy_route_v1", {}, false, explicit_t);

  const bool add_res = (residual_add_in.buffer != nullptr);
  const Ref norm_or_res = add_res ? residual_add_in : norm;
  const U32 dn_flags = (add_res ? 2u : 0u) | (dw.has_fwht64() ? 4u : 0u) |
                       (shared_dw.has_fwht64() ? 8u : 0u);
  const U32 dn_shared_pad_k = dn_tiled ? f : U32(shared_dw.padded_k);
  auto &dn_d = e.emit(
      "moe_nax", "omlx_m5_moe9_mxfp4_kl16_down_sk3_r8_t1",
      {.width = U64((h + 7u) / 8u) * 96u, .height = 1u}, {.width = 96u},
      {ws.mid_f16, route_ids, route_scores, shared_gate_logit, norm_or_res,
       plane(dw, "data"), plane(dw, "scale"), sdc, sds, delta_out});
  e.dynamic(dn_d, 10,
            words({f, h, U32(dw.padded_k), dn_shared_pad_k,
                   dn_tiled ? 1u : 0u, 256u, 8u, dn_flags}));
  e.record_weight(dw, h, f, "moe9_t1_v1", "moe9_mxfp4_down_t1_v1", {},
                  "legacy_route_v1", {}, false, explicit_t);
  e.record_weight(shared_dw, h, f, "moe9_t1_v1", "moe9_mxfp4_down_t1_v1", {},
                  "legacy_route_v1", {}, false, explicit_t);
  return true;
}

// Emits 1-dispatch 64/65-TG router + atomic-tail top8 + concurrent shared_gate
// (+ optional inline prologue RMSNorm + cooperative norm_out write for moe9_swiglu_t1).
inline bool emit_moe9_router_fused_top8_t1(
    Encoder &e, const MaterializedWeightView &router_w,
    const MaterializedWeightView *sgate_w, const AffineNaxCache *affine_cache,
    bool prologue_norm, Ref x_or_hidden, Ref rms_w, Ref rms_sq_buf,
    Ref norm_out, Ref zero, Ref router_logits_out, Ref route_ids_out,
    Ref route_scores_out, Ref shared_gate_out, Ref moe_tg_done_buf, U32 h,
    U32 sq_slot, U32 moe_slot, float rms_eps, float w_off,
    std::optional<U32> explicit_t = {}, bool *fused_shared_gate_out = nullptr) {
  if (fused_shared_gate_out) *fused_shared_gate_out = false;
  if (!moe_tg_done_buf.buffer ||
      !can_moe9_router_fused_t1(router_w, affine_cache, h, 256u)) {
    return false;
  }
  if (prologue_norm &&
      (h > 16384u || !rms_w.buffer || !rms_sq_buf.buffer || !norm_out.buffer)) {
    return false;
  }

  U32 r_mode = 0u, r_pad_k = h, r_gs = 64u;
  Ref r_c = zero, r_a0 = zero, r_a1 = zero;
  if (router_w.format == "direct_bf16_v1") {
    r_mode = 0u;
    r_c = plane(router_w, "data");
  } else {
    r_gs = affine_nax_group_size(router_w.format);
    const TiledAffineWeight *tw =
        affine_cache ? affine_cache->find(router_w.object_id) : nullptr;
    if (tw && tw->bits == 8u && tw->bn == 16u && tw->n == 256u && tw->k == h) {
      r_mode = 1u;
      r_c = tw->codes;
      r_a0 = tw->sb;
      r_gs |= 0x80000000u;
    } else if (is_oq_nax_pretiled_layout(router_w.layout)) {
      r_mode = 1u;
      r_c = plane(router_w, "nax_codes");
      r_a0 = plane(router_w, "nax_sb");
      if (is_oq_nax_lane_v2_layout(router_w.layout)) {
        r_gs |= 0x80000000u;
      }
    } else {
      r_mode = 2u;
      r_pad_k = U32(router_w.padded_k);
      r_c = plane(router_w, "code");
      r_a0 = plane(router_w, "scale");
      r_a1 = plane(router_w, "bias");
    }
  }

  U32 sg_mode = 0u, sg_pad_k = h, sg_gs = 64u, sg_pad_n = 16u;
  Ref sg_c = zero, sg_a0 = zero, sg_a1 = zero;
  if (sgate_w != nullptr && shared_gate_out.buffer != nullptr &&
      can_moe9_shared_gate_fused_t1(*sgate_w, affine_cache, h)) {
    if (sgate_w->format == "direct_bf16_v1") {
      sg_mode = 1u;
      sg_c = plane(*sgate_w, "data");
    } else {
      sg_gs = affine_nax_group_size(sgate_w->format);
      const TiledAffineWeight *tw =
          affine_cache ? affine_cache->find(sgate_w->object_id) : nullptr;
      if (tw && tw->bits == 8u && tw->bn == 16u && tw->n == 1u && tw->k == h) {
        sg_mode = 2u;
        sg_c = tw->codes;
        sg_a0 = tw->sb;
        sg_pad_n = tw->padded_n;
        sg_gs |= 0x80000000u;
      } else if (is_oq_nax_pretiled_layout(sgate_w->layout)) {
        sg_mode = 2u;
        sg_c = plane(*sgate_w, "nax_codes");
        sg_a0 = plane(*sgate_w, "nax_sb");
        sg_pad_n = 16u;
        if (is_oq_nax_lane_v2_layout(sgate_w->layout)) {
          sg_gs |= 0x80000000u;
        }
      } else {
        sg_mode = 3u;
        sg_pad_k = U32(sgate_w->padded_k);
        sg_c = plane(*sgate_w, "code");
        sg_a0 = plane(*sgate_w, "scale");
        sg_a1 = plane(*sgate_w, "bias");
      }
    }
    if (fused_shared_gate_out) *fused_shared_gate_out = true;
  }

  Ref out_sg =
      shared_gate_out.buffer != nullptr ? shared_gate_out : router_logits_out;
  const U32 num_router_tgs = (sg_mode != 0u) ? 65u : 64u;
  const bool fast_q8 = (r_mode == 1u && (sg_mode == 0u || sg_mode == 2u));
  if (prologue_norm) {
    const char *router_fn =
        fast_q8 ? "omlx_m5_moe9_router_q8_pretiled_norm_fused_top8_t1"
                : "omlx_m5_moe9_router_qmv_norm_fused_top8_t1";
    auto &d = e.emit(
        "moe_nax", router_fn, {.width = U64(num_router_tgs) * 64u},
        {.width = 64u},
        {x_or_hidden, rms_w, rms_sq_buf, norm_out, r_c, r_a0, r_a1, sg_c, sg_a0,
         sg_a1, router_logits_out, route_ids_out, route_scores_out, out_sg,
         moe_tg_done_buf});
    e.dynamic(d, 15,
              words({h, r_pad_k, r_gs, r_mode, sg_pad_k, sg_gs, sg_pad_n,
                     sg_mode, sq_slot, moe_slot, word(1.0f / float(h)),
                     word(rms_eps), word(w_off)}));
  } else {
    const char *router_fn =
        fast_q8 ? "omlx_m5_moe9_router_q8_pretiled_fused_top8_t1"
                : "omlx_m5_moe9_router_qmv_fused_top8_t1";
    auto &d = e.emit(
        "moe_nax", router_fn, {.width = U64(num_router_tgs) * 64u},
        {.width = 64u},
        {x_or_hidden, r_c, r_a0, r_a1, sg_c, sg_a0, sg_a1, router_logits_out,
         route_ids_out, route_scores_out, out_sg, moe_tg_done_buf});
    e.dynamic(d, 12,
              words({h, r_pad_k, r_gs, r_mode, sg_pad_k, sg_gs, sg_pad_n,
                     sg_mode, 0u, moe_slot, 0u, 0u, 0u}));
  }
  e.record_weight(router_w, 256u, h, "moe9_t1_v1", "moe9_router_fused_top8_v3",
                  {}, "legacy_route_v1", {}, false, explicit_t);
  if (sg_mode != 0u && sgate_w != nullptr) {
    e.record_weight(*sgate_w, 1u, h, "moe9_t1_v1", "moe9_router_sgate_t1_v3",
                    {}, "legacy_route_v1", {}, false, explicit_t);
  }
  return true;
}

// Emits the 2-dispatch T=1 9-expert MXFP4 FFN with fused residual-add + RMS sq-sum epilogue:
//   1. omlx_m5_moe9_mxfp4_kl16_swiglu_t1           -> ws.mid_f16
//   2. omlx_m5_moe9_mxfp4_kl16_down_sk3_r8_add_sq_t1 -> hidden_inout += delta, rms_sq_buf[sq_slot] += sq
inline bool emit_moe9_mxfp4_add_sq_t1(
    Encoder &e, const MoeNaxWorkspace &ws, const MaterializedWeightView &gw,
    const MaterializedWeightView &uw, const MaterializedWeightView &dw,
    const MaterializedWeightView &shared_gw,
    const MaterializedWeightView &shared_uw,
    const MaterializedWeightView &shared_dw, const Mxfp4NaxCache *mxfp4_cache,
    Ref norm, Ref route_ids, Ref route_scores, Ref shared_gate_logit,
    Ref hidden_inout, Ref rms_sq_buf, U32 h, U32 f, U32 sq_slot,
    std::optional<U32> explicit_t = {}) {
  if (!rms_sq_buf.buffer ||
      !can_moe9_mxfp4_t1(ws, gw, uw, dw, shared_gw, shared_uw, shared_dw,
                         mxfp4_cache, 1u, h, f, f, 8u, 256u)) {
    return false;
  }

  Ref sgc{}, sgs{}, suc{}, sus{}, sdc{}, sds{};
  bool up_tiled = false, u_tiled = false, dn_tiled = false;
  (void)moe9_resolve_shared_mxfp4(shared_gw, mxfp4_cache, f, h, &sgc, &sgs,
                                  &up_tiled);
  (void)moe9_resolve_shared_mxfp4(shared_uw, mxfp4_cache, f, h, &suc, &sus,
                                  &u_tiled);
  (void)moe9_resolve_shared_mxfp4(shared_dw, mxfp4_cache, h, f, &sdc, &sds,
                                  &dn_tiled);

  const U32 up_shared_pad_k = up_tiled ? h : U32(shared_gw.padded_k);
  auto &up_d = e.emit(
      "moe_nax", "omlx_m5_moe9_mxfp4_kl16_swiglu_t1",
      {.width = U64((f + 3u) / 4u) * 64u, .height = 9u}, {.width = 64u},
      {norm, route_ids, plane(gw, "data"), plane(gw, "scale"),
       plane(uw, "data"), plane(uw, "scale"), sgc, sgs, suc, sus, ws.mid_f16});
  e.dynamic(up_d, 11,
            words({f, h, U32(gw.padded_k), up_shared_pad_k,
                   up_tiled ? 1u : 0u, 256u, 8u, 0u}));
  e.record_weight(gw, f, h, "moe9_t1_v1", "moe9_mxfp4_swiglu_t1_v1", {},
                  "legacy_route_v1", {}, false, explicit_t);
  e.record_weight(uw, f, h, "moe9_t1_v1", "moe9_mxfp4_swiglu_t1_v1", {},
                  "legacy_route_v1", {}, false, explicit_t);
  e.record_weight(shared_gw, f, h, "moe9_t1_v1", "moe9_mxfp4_swiglu_t1_v1", {},
                  "legacy_route_v1", {}, false, explicit_t);
  e.record_weight(shared_uw, f, h, "moe9_t1_v1", "moe9_mxfp4_swiglu_t1_v1", {},
                  "legacy_route_v1", {}, false, explicit_t);

  const U32 dn_shared_pad_k = dn_tiled ? f : U32(shared_dw.padded_k);
  const U32 dn_flags = (sq_slot << 8u) | (dw.has_fwht64() ? 4u : 0u) |
                       (shared_dw.has_fwht64() ? 8u : 0u);
  auto &dn_d = e.emit(
      "moe_nax", "omlx_m5_moe9_mxfp4_kl16_down_sk3_r8_add_sq_t1",
      {.width = U64((h + 7u) / 8u) * 96u, .height = 1u}, {.width = 96u},
      {ws.mid_f16, route_ids, route_scores, shared_gate_logit, norm,
       plane(dw, "data"), plane(dw, "scale"), sdc, sds, hidden_inout,
       rms_sq_buf});
  e.dynamic(dn_d, 11,
            words({f, h, U32(dw.padded_k), dn_shared_pad_k,
                   dn_tiled ? 1u : 0u, 256u, 8u, dn_flags}));
  e.record_weight(dw, h, f, "moe9_t1_v1", "moe9_mxfp4_down_add_sq_t1_v3", {},
                  "legacy_route_v1", {}, false, explicit_t);
  e.record_weight(shared_dw, h, f, "moe9_t1_v1", "moe9_mxfp4_down_add_sq_t1_v3",
                  {}, "legacy_route_v1", {}, false, explicit_t);
  return true;
}

// ===========================================================================
// Dim D Batched (B in [2, 8]) Zero-Spill 3-Dispatch 9-Expert MoE Helpers
// ===========================================================================

inline bool moe9_bt_enabled() {
  if (!moe9_t1_enabled()) {
    return false;
  }
  if (const char *env = std::getenv("OMLX_M5_DISABLE_MOE9_BT");
      env != nullptr && std::string_view(env) == "1") {
    return false;
  }
  return true;
}

inline bool can_moe9_router_fused_bt(const MaterializedWeightView &router_w,
                                     const AffineNaxCache *affine_cache, U32 t,
                                     U32 h, U32 num_experts = 256u) {
  if (!moe9_bt_enabled() || t < 2u || t > 8u) {
    return false;
  }
  return can_moe9_router_fused_t1(router_w, affine_cache, h, num_experts);
}

inline bool can_moe9_mxfp4_bt(
    const MoeNaxWorkspace &ws, const MaterializedWeightView &gw,
    const MaterializedWeightView &uw, const MaterializedWeightView &dw,
    const MaterializedWeightView &shared_gw,
    const MaterializedWeightView &shared_uw,
    const MaterializedWeightView &shared_dw, const Mxfp4NaxCache *mxfp4_cache,
    U32 t, U32 h, U32 f, U32 shared_f, U32 top_k = 8u, U32 num_experts = 256u) {
  if (!moe9_bt_enabled() || !ws.active || t < 2u || t > 8u || top_k != 8u ||
      num_experts != 256u || shared_f != f || gw.has_fwht64() ||
      uw.has_fwht64() || shared_gw.has_fwht64() || shared_uw.has_fwht64()) {
    return false;
  }
  if (h < 128u || (h % 128u) != 0u || (h % 8u) != 0u || f < 128u ||
      (f % 128u) != 0u || (f % 16u) != 0u) {
    return false;
  }
  const auto is_expert_rowsplit = [](std::string_view layout) {
    return layout == "mx_expert_rowsplit_k128_v1" ||
           layout == "mx_rowsplit_k128_v1";
  };
  if (gw.format != "mxfp4_e2m1_g32_e8m0_v1" ||
      uw.format != "mxfp4_e2m1_g32_e8m0_v1" ||
      dw.format != "mxfp4_e2m1_g32_e8m0_v1" ||
      !is_expert_rowsplit(gw.layout) || !is_expert_rowsplit(uw.layout) ||
      !is_expert_rowsplit(dw.layout) || gw.padded_k != uw.padded_k ||
      gw.padded_k < h || (gw.padded_k % 128u) != 0u || dw.padded_k < f ||
      (dw.padded_k % 128u) != 0u) {
    return false;
  }
  bool tg = false, tu = false, td = false;
  if (!moe9_resolve_shared_mxfp4(shared_gw, mxfp4_cache, f, h, nullptr, nullptr,
                                 &tg) ||
      !moe9_resolve_shared_mxfp4(shared_uw, mxfp4_cache, f, h, nullptr, nullptr,
                                 &tu) ||
      !moe9_resolve_shared_mxfp4(shared_dw, mxfp4_cache, h, f, nullptr, nullptr,
                                 &td)) {
    return false;
  }
  if (tg != tu || (!tg && shared_gw.padded_k != shared_uw.padded_k)) {
    return false;
  }
  return ws.mid_f16.bytes >= U64(t) * U64(top_k + 1u) * U64(f) * 2ULL;
}

// Emits 1-dispatch batched (grid = (64/65, rows, 1)) router + self-resetting
// atomic-tail top8 + concurrent shared_gate (+ optional inline prologue RMSNorm
// reading rms_sq_buf[sq_slot * 8 + b] and cooperatively writing norm_out[b]).
// Note: moe_tg_done_buf[moe_slot * 8 + b] self-resets to 0 inside the elected
// last TG for each row b, so callers may reuse moe_slot = 0 across layers (32 B)
// or pass per-layer moe_slot if moe_tg_done_buf.bytes >= (moe_slot * 8 + rows) * 4.
inline bool emit_moe9_router_fused_top8_bt(
    Encoder &e, const MaterializedWeightView &router_w,
    const MaterializedWeightView *sgate_w, const AffineNaxCache *affine_cache,
    bool prologue_norm, Ref x_or_hidden, Ref rms_w, Ref rms_sq_buf,
    Ref norm_out, Ref zero, Ref router_logits_out, Ref route_ids_out,
    Ref route_scores_out, Ref shared_gate_out, Ref moe_tg_done_buf, U32 rows,
    U32 h, U32 sq_slot, U32 moe_slot, float rms_eps, float w_off,
    std::optional<U32> explicit_t = {}, bool *fused_shared_gate_out = nullptr) {
  if (fused_shared_gate_out) *fused_shared_gate_out = false;
  if (!moe_tg_done_buf.buffer ||
      !can_moe9_router_fused_bt(router_w, affine_cache, rows, h, 256u)) {
    return false;
  }
  if (moe_tg_done_buf.bytes < U64(moe_slot * 8u + rows) * 4ULL) {
    return false;
  }
  if (!x_or_hidden.buffer || x_or_hidden.bytes < U64(rows) * U64(h) * 2ULL ||
      !router_logits_out.buffer ||
      router_logits_out.bytes < U64(rows) * 256ULL * 2ULL ||
      !route_ids_out.buffer || route_ids_out.bytes < U64(rows) * 8ULL * 4ULL ||
      !route_scores_out.buffer ||
      route_scores_out.bytes < U64(rows) * 8ULL * 2ULL) {
    return false;
  }
  if (prologue_norm &&
      (h > 16384u || !rms_w.buffer || !rms_sq_buf.buffer ||
       rms_sq_buf.bytes < U64(sq_slot * 8u + rows) * 8ULL ||
       !norm_out.buffer || norm_out.bytes < U64(rows) * U64(h) * 2ULL)) {
    return false;
  }

  U32 r_mode = 0u, r_pad_k = h, r_gs = 64u;
  Ref r_c = zero, r_a0 = zero, r_a1 = zero;
  if (router_w.format == "direct_bf16_v1") {
    r_mode = 0u;
    r_c = plane(router_w, "data");
  } else {
    r_gs = affine_nax_group_size(router_w.format);
    const TiledAffineWeight *tw =
        affine_cache ? affine_cache->find(router_w.object_id) : nullptr;
    if (tw && tw->bits == 8u && tw->bn == 16u && tw->n == 256u && tw->k == h) {
      r_mode = 1u;
      r_c = tw->codes;
      r_a0 = tw->sb;
      r_gs |= 0x80000000u;
    } else if (is_oq_nax_pretiled_layout(router_w.layout)) {
      r_mode = 1u;
      r_c = plane(router_w, "nax_codes");
      r_a0 = plane(router_w, "nax_sb");
      if (is_oq_nax_lane_v2_layout(router_w.layout)) {
        r_gs |= 0x80000000u;
      }
    } else {
      r_mode = 2u;
      r_pad_k = U32(router_w.padded_k);
      r_c = plane(router_w, "code");
      r_a0 = plane(router_w, "scale");
      r_a1 = plane(router_w, "bias");
    }
  }

  U32 sg_mode = 0u, sg_pad_k = h, sg_gs = 64u, sg_pad_n = 16u;
  Ref sg_c = zero, sg_a0 = zero, sg_a1 = zero;
  if (sgate_w != nullptr && shared_gate_out.buffer != nullptr &&
      shared_gate_out.bytes >= U64(rows) * 2ULL &&
      can_moe9_shared_gate_fused_t1(*sgate_w, affine_cache, h)) {
    if (sgate_w->format == "direct_bf16_v1") {
      sg_mode = 1u;
      sg_c = plane(*sgate_w, "data");
    } else {
      sg_gs = affine_nax_group_size(sgate_w->format);
      const TiledAffineWeight *tw =
          affine_cache ? affine_cache->find(sgate_w->object_id) : nullptr;
      if (tw && tw->bits == 8u && tw->bn == 16u && tw->n == 1u && tw->k == h) {
        sg_mode = 2u;
        sg_c = tw->codes;
        sg_a0 = tw->sb;
        sg_pad_n = tw->padded_n;
        sg_gs |= 0x80000000u;
      } else if (is_oq_nax_pretiled_layout(sgate_w->layout)) {
        sg_mode = 2u;
        sg_c = plane(*sgate_w, "nax_codes");
        sg_a0 = plane(*sgate_w, "nax_sb");
        sg_pad_n = 16u;
        if (is_oq_nax_lane_v2_layout(sgate_w->layout)) {
          sg_gs |= 0x80000000u;
        }
      } else {
        sg_mode = 3u;
        sg_pad_k = U32(sgate_w->padded_k);
        sg_c = plane(*sgate_w, "code");
        sg_a0 = plane(*sgate_w, "scale");
        sg_a1 = plane(*sgate_w, "bias");
      }
    }
    if (fused_shared_gate_out) *fused_shared_gate_out = true;
  }

  Ref out_sg =
      shared_gate_out.buffer != nullptr ? shared_gate_out : router_logits_out;
  const U32 num_router_tgs = (sg_mode != 0u) ? 65u : 64u;
  const bool fast_q8 = (r_mode == 1u && (sg_mode == 0u || sg_mode == 2u));
  if (prologue_norm) {
    const char *router_fn =
        fast_q8 ? "omlx_m5_moe9_router_q8_pretiled_norm_fused_top8_bt"
                : "omlx_m5_moe9_router_qmv_norm_fused_top8_bt";
    auto &d = e.emit(
        "moe_nax", router_fn,
        {.width = U64(num_router_tgs) * 64u, .height = rows}, {.width = 64u},
        {x_or_hidden, rms_w, rms_sq_buf, norm_out, r_c, r_a0, r_a1, sg_c, sg_a0,
         sg_a1, router_logits_out, route_ids_out, route_scores_out, out_sg,
         moe_tg_done_buf});
    e.dynamic(d, 15,
              words({h, r_pad_k, r_gs, r_mode, sg_pad_k, sg_gs, sg_pad_n,
                     sg_mode, sq_slot, moe_slot, word(1.0f / float(h)),
                     word(rms_eps), word(w_off), rows}));
  } else {
    const char *router_fn =
        fast_q8 ? "omlx_m5_moe9_router_q8_pretiled_fused_top8_bt"
                : "omlx_m5_moe9_router_qmv_fused_top8_bt";
    auto &d = e.emit(
        "moe_nax", router_fn,
        {.width = U64(num_router_tgs) * 64u, .height = rows}, {.width = 64u},
        {x_or_hidden, r_c, r_a0, r_a1, sg_c, sg_a0, sg_a1, router_logits_out,
         route_ids_out, route_scores_out, out_sg, moe_tg_done_buf});
    e.dynamic(d, 12,
              words({h, r_pad_k, r_gs, r_mode, sg_pad_k, sg_gs, sg_pad_n,
                     sg_mode, 0u, moe_slot, 0u, 0u, 0u, rows}));
  }
  e.record_weight(router_w, 256u, h, "moe9_bt_v1", "moe9_router_fused_top8_bt_v1",
                  {}, "legacy_route_v1", {}, false, explicit_t);
  if (sg_mode != 0u && sgate_w != nullptr) {
    e.record_weight(*sgate_w, 1u, h, "moe9_bt_v1", "moe9_router_sgate_bt_v1", {},
                    "legacy_route_v1", {}, false, explicit_t);
  }
  return true;
}

// Emits the 2-dispatch batched (B in [2, 8]) 9-expert MXFP4 FFN:
//   1. omlx_m5_moe9_mxfp4_kl16_swiglu_bt      ((f/4)*64, 9*rows, 1) -> ws.mid_f16 ([rows, 9, f] BF16)
//   2. omlx_m5_moe9_mxfp4_kl16_down_sk3_r8_bt ((h/8)*96, rows, 1)   -> delta_out ([rows, h] BF16)
inline bool emit_moe9_mxfp4_bt(
    Encoder &e, const MoeNaxWorkspace &ws, const MaterializedWeightView &gw,
    const MaterializedWeightView &uw, const MaterializedWeightView &dw,
    const MaterializedWeightView &shared_gw,
    const MaterializedWeightView &shared_uw,
    const MaterializedWeightView &shared_dw, const Mxfp4NaxCache *mxfp4_cache,
    Ref norm, Ref route_ids, Ref route_scores, Ref shared_gate_logit,
    Ref delta_out, U32 rows, U32 h, U32 f, std::optional<U32> explicit_t = {},
    Ref residual_add_in = {}) {
  if (!can_moe9_mxfp4_bt(ws, gw, uw, dw, shared_gw, shared_uw, shared_dw,
                         mxfp4_cache, rows, h, f, f, 8u, 256u)) {
    return false;
  }
  if (!norm.buffer || norm.bytes < U64(rows) * U64(h) * 2ULL ||
      !route_ids.buffer || route_ids.bytes < U64(rows) * 8ULL * 4ULL ||
      !route_scores.buffer || route_scores.bytes < U64(rows) * 8ULL * 2ULL ||
      !shared_gate_logit.buffer ||
      shared_gate_logit.bytes < U64(rows) * 2ULL || !delta_out.buffer ||
      delta_out.bytes < U64(rows) * U64(h) * 2ULL) {
    return false;
  }
  const bool add_res = (residual_add_in.buffer != nullptr);
  if (add_res && residual_add_in.bytes < U64(rows) * U64(h) * 2ULL) {
    return false;
  }

  Ref sgc{}, sgs{}, suc{}, sus{}, sdc{}, sds{};
  bool up_tiled = false, u_tiled = false, dn_tiled = false;
  (void)moe9_resolve_shared_mxfp4(shared_gw, mxfp4_cache, f, h, &sgc, &sgs,
                                  &up_tiled);
  (void)moe9_resolve_shared_mxfp4(shared_uw, mxfp4_cache, f, h, &suc, &sus,
                                  &u_tiled);
  (void)moe9_resolve_shared_mxfp4(shared_dw, mxfp4_cache, h, f, &sdc, &sds,
                                  &dn_tiled);

  const U32 up_shared_pad_k = up_tiled ? h : U32(shared_gw.padded_k);
  auto &up_d = e.emit(
      "moe_nax", "omlx_m5_moe9_mxfp4_kl16_swiglu_bt",
      {.width = U64((f + 3u) / 4u) * 64u, .height = U64(rows) * 9ULL},
      {.width = 64u},
      {norm, route_ids, plane(gw, "data"), plane(gw, "scale"),
       plane(uw, "data"), plane(uw, "scale"), sgc, sgs, suc, sus, ws.mid_f16});
  e.dynamic(up_d, 11,
            words({f, h, U32(gw.padded_k), up_shared_pad_k,
                   up_tiled ? 1u : 0u, 256u, 8u, 0u, rows}));
  e.record_weight(gw, f, h, "moe9_bt_v1", "moe9_mxfp4_swiglu_bt_v1", {},
                  "legacy_route_v1", {}, false, explicit_t);
  e.record_weight(uw, f, h, "moe9_bt_v1", "moe9_mxfp4_swiglu_bt_v1", {},
                  "legacy_route_v1", {}, false, explicit_t);
  e.record_weight(shared_gw, f, h, "moe9_bt_v1", "moe9_mxfp4_swiglu_bt_v1", {},
                  "legacy_route_v1", {}, false, explicit_t);
  e.record_weight(shared_uw, f, h, "moe9_bt_v1", "moe9_mxfp4_swiglu_bt_v1", {},
                  "legacy_route_v1", {}, false, explicit_t);

  const Ref norm_or_res = add_res ? residual_add_in : norm;
  const U32 dn_flags = (add_res ? 2u : 0u) | (dw.has_fwht64() ? 4u : 0u) |
                       (shared_dw.has_fwht64() ? 8u : 0u);
  const U32 dn_shared_pad_k = dn_tiled ? f : U32(shared_dw.padded_k);
  auto &dn_d = e.emit(
      "moe_nax", "omlx_m5_moe9_mxfp4_kl16_down_sk3_r8_bt",
      {.width = U64((h + 7u) / 8u) * 96u, .height = rows}, {.width = 96u},
      {ws.mid_f16, route_ids, route_scores, shared_gate_logit, norm_or_res,
       plane(dw, "data"), plane(dw, "scale"), sdc, sds, delta_out});
  e.dynamic(dn_d, 10,
            words({f, h, U32(dw.padded_k), dn_shared_pad_k,
                   dn_tiled ? 1u : 0u, 256u, 8u, dn_flags, rows}));
  e.record_weight(dw, h, f, "moe9_bt_v1", "moe9_mxfp4_down_bt_v1", {},
                  "legacy_route_v1", {}, false, explicit_t);
  e.record_weight(shared_dw, h, f, "moe9_bt_v1", "moe9_mxfp4_down_bt_v1", {},
                  "legacy_route_v1", {}, false, explicit_t);
  return true;
}

// Emits the 2-dispatch batched (B in [2, 8]) 9-expert MXFP4 FFN with fused
// residual-add + per-row RMS sq-sum epilogue (accumulating rms_sq_buf[sq_slot * 8 + b]):
//   1. omlx_m5_moe9_mxfp4_kl16_swiglu_bt             -> ws.mid_f16
//   2. omlx_m5_moe9_mxfp4_kl16_down_sk3_r8_add_sq_bt -> hidden_inout += delta, rms_sq_buf[sq_slot*8+b] += sq
inline bool emit_moe9_mxfp4_add_sq_bt(
    Encoder &e, const MoeNaxWorkspace &ws, const MaterializedWeightView &gw,
    const MaterializedWeightView &uw, const MaterializedWeightView &dw,
    const MaterializedWeightView &shared_gw,
    const MaterializedWeightView &shared_uw,
    const MaterializedWeightView &shared_dw, const Mxfp4NaxCache *mxfp4_cache,
    Ref norm, Ref route_ids, Ref route_scores, Ref shared_gate_logit,
    Ref hidden_inout, Ref rms_sq_buf, U32 rows, U32 h, U32 f, U32 sq_slot,
    std::optional<U32> explicit_t = {}) {
  if (!rms_sq_buf.buffer ||
      rms_sq_buf.bytes < U64(sq_slot * 8u + rows) * 8ULL ||
      !can_moe9_mxfp4_bt(ws, gw, uw, dw, shared_gw, shared_uw, shared_dw,
                         mxfp4_cache, rows, h, f, f, 8u, 256u)) {
    return false;
  }
  if (!norm.buffer || norm.bytes < U64(rows) * U64(h) * 2ULL ||
      !route_ids.buffer || route_ids.bytes < U64(rows) * 8ULL * 4ULL ||
      !route_scores.buffer || route_scores.bytes < U64(rows) * 8ULL * 2ULL ||
      !shared_gate_logit.buffer ||
      shared_gate_logit.bytes < U64(rows) * 2ULL || !hidden_inout.buffer ||
      hidden_inout.bytes < U64(rows) * U64(h) * 2ULL) {
    return false;
  }

  Ref sgc{}, sgs{}, suc{}, sus{}, sdc{}, sds{};
  bool up_tiled = false, u_tiled = false, dn_tiled = false;
  (void)moe9_resolve_shared_mxfp4(shared_gw, mxfp4_cache, f, h, &sgc, &sgs,
                                  &up_tiled);
  (void)moe9_resolve_shared_mxfp4(shared_uw, mxfp4_cache, f, h, &suc, &sus,
                                  &u_tiled);
  (void)moe9_resolve_shared_mxfp4(shared_dw, mxfp4_cache, h, f, &sdc, &sds,
                                  &dn_tiled);

  const U32 up_shared_pad_k = up_tiled ? h : U32(shared_gw.padded_k);
  auto &up_d = e.emit(
      "moe_nax", "omlx_m5_moe9_mxfp4_kl16_swiglu_bt",
      {.width = U64((f + 3u) / 4u) * 64u, .height = U64(rows) * 9ULL},
      {.width = 64u},
      {norm, route_ids, plane(gw, "data"), plane(gw, "scale"),
       plane(uw, "data"), plane(uw, "scale"), sgc, sgs, suc, sus, ws.mid_f16});
  e.dynamic(up_d, 11,
            words({f, h, U32(gw.padded_k), up_shared_pad_k,
                   up_tiled ? 1u : 0u, 256u, 8u, 0u, rows}));
  e.record_weight(gw, f, h, "moe9_bt_v1", "moe9_mxfp4_swiglu_bt_v1", {},
                  "legacy_route_v1", {}, false, explicit_t);
  e.record_weight(uw, f, h, "moe9_bt_v1", "moe9_mxfp4_swiglu_bt_v1", {},
                  "legacy_route_v1", {}, false, explicit_t);
  e.record_weight(shared_gw, f, h, "moe9_bt_v1", "moe9_mxfp4_swiglu_bt_v1", {},
                  "legacy_route_v1", {}, false, explicit_t);
  e.record_weight(shared_uw, f, h, "moe9_bt_v1", "moe9_mxfp4_swiglu_bt_v1", {},
                  "legacy_route_v1", {}, false, explicit_t);

  const U32 dn_shared_pad_k = dn_tiled ? f : U32(shared_dw.padded_k);
  const U32 dn_flags = (sq_slot << 8u) | (dw.has_fwht64() ? 4u : 0u) |
                       (shared_dw.has_fwht64() ? 8u : 0u);
  auto &dn_d = e.emit(
      "moe_nax", "omlx_m5_moe9_mxfp4_kl16_down_sk3_r8_add_sq_bt",
      {.width = U64((h + 7u) / 8u) * 96u, .height = rows}, {.width = 96u},
      {ws.mid_f16, route_ids, route_scores, shared_gate_logit, norm,
       plane(dw, "data"), plane(dw, "scale"), sdc, sds, hidden_inout,
       rms_sq_buf});
  e.dynamic(dn_d, 11,
            words({f, h, U32(dw.padded_k), dn_shared_pad_k,
                   dn_tiled ? 1u : 0u, 256u, 8u, dn_flags, rows}));
  e.record_weight(dw, h, f, "moe9_bt_v1", "moe9_mxfp4_down_add_sq_bt_v1", {},
                  "legacy_route_v1", {}, false, explicit_t);
  e.record_weight(shared_dw, h, f, "moe9_bt_v1", "moe9_mxfp4_down_add_sq_bt_v1",
                  {}, "legacy_route_v1", {}, false, explicit_t);
  return true;
}

inline bool moe9_resolve_shared_mivfp4_or_q8(
    const MaterializedWeightView &w, U32 routed_cb,
    const AffineNaxCache *affine_cache, U32 n, U32 k, Ref *out_codes,
    Ref *out_ms, U32 *out_mode, U32 *out_pad_k) {
  if (w.parent_shape.size() != 2u || w.row_count != n || w.in_features != k ||
      n >= 65536u || k < 64u || (k % 64u) != 0u) {
    return false;
  }
  const U32 bits = affine_nax_bits(w.format);
  if (bits == 40u || bits == 41u) {
    const U32 w_cb = (bits == 41u) ? 1u : 0u;
    if (affine_cache != nullptr) {
      if (const auto *tw = affine_cache->find(w.object_id);
          tw != nullptr && tw->bn == 16u && tw->n == n && tw->k == k) {
        if (out_codes) *out_codes = tw->codes;
        if (out_ms) *out_ms = tw->sb;
        if (out_mode) *out_mode = (w_cb == routed_cb) ? 1u : 2u;
        if (out_pad_k) *out_pad_k = k;
        return true;
      }
    }
    if (w.layout == "mivfp4_nax_lane_g64_v2") {
      if (out_codes) *out_codes = plane(w, "nax_codes");
      if (out_ms) *out_ms = plane(w, "nax_ms");
      if (out_mode) *out_mode = (w_cb == routed_cb) ? 1u : 2u;
      if (out_pad_k) *out_pad_k = k;
      return true;
    }
    if (w.layout == "mivfp4_rowsplit_g64_v1" && w_cb == routed_cb &&
        w.padded_k >= k && (w.padded_k % 64u) == 0u) {
      if (out_codes) *out_codes = plane(w, "codes");
      if (out_ms) *out_ms = plane(w, "ms");
      if (out_mode) *out_mode = 0u;
      if (out_pad_k) *out_pad_k = U32(w.padded_k);
      return true;
    }
    return false;
  }
  if (bits == 8u && affine_nax_group_size(w.format) == 64u) {
    if (affine_cache != nullptr) {
      if (const auto *tw = affine_cache->find(w.object_id);
          tw != nullptr && tw->bits == 8u && tw->bn == 16u && tw->n == n &&
          tw->k == k) {
        if (out_codes) *out_codes = tw->codes;
        if (out_ms) *out_ms = tw->sb;
        if (out_mode) *out_mode = 3u;
        if (out_pad_k) *out_pad_k = k;
        return true;
      }
    }
    if (w.layout == "oq_nax_lane_g64_v2") {
      if (out_codes) *out_codes = plane(w, "nax_codes");
      if (out_ms) *out_ms = plane(w, "nax_sb");
      if (out_mode) *out_mode = 3u;
      if (out_pad_k) *out_pad_k = k;
      return true;
    }
  }
  return false;
}

// [MODEL:Qwen4-35B-A3B] Keep E=256, h=2048 on moe9_mivfp4_bt for M<=8 and switch M=9..64 to bucketed moe_nax.
// [MODEL:Qwen3.8-Flash-Next] Keep E=512, h=2560 on MoE v4 for M<=8 and switch M=9..64 to bucketed moe_nax when !RowExactPortableV1.
inline U32 q4_moe9_bt_max_rows(U32 num_experts = 0u, U32 h = 0u) noexcept {
  if (const char *env = std::getenv("OMLX_M5_Q4_MOE9_BT_MAX_T");
      env != nullptr && *env != '\0') {
    const unsigned long v = std::strtoul(env, nullptr, 10);
    return static_cast<U32>(std::clamp<unsigned long>(v, 1UL, 64UL));
  }
  return ((num_experts == 256u && h == 2048u) ||
          (num_experts == 512u && h == 2560u))
             ? 8u
             : 24u;
}

inline bool flash_moe_v4_enabled() noexcept {
  if (const char *env = std::getenv("OMLX_M5_FLASH_MOE_V4");
      env != nullptr &&
      (std::string_view(env) == "0" || std::string_view(env) == "off")) {
    return false;
  }
  return true;
}

inline bool can_moe9_mivfp4(
    const MoeNaxWorkspace &ws, const MaterializedWeightView &gw,
    const MaterializedWeightView &uw, const MaterializedWeightView &dw,
    const MaterializedWeightView &shared_gw,
    const MaterializedWeightView &shared_uw,
    const MaterializedWeightView &shared_dw, const AffineNaxCache *affine_cache,
    U32 t, U32 h, U32 f, U32 shared_f, U32 top_k = 8u, U32 num_experts = 256u,
    Ref fallback_mid = {}, U32 max_allowed_rows = 0u) {
  const U32 max_rows =
      max_allowed_rows > 0u ? max_allowed_rows : q4_moe9_bt_max_rows(num_experts, h);
  if (!moe9_t1_enabled() || (t >= 2u && !moe9_bt_enabled()) ||
      t < 1u || t > max_rows || top_k == 0u || top_k > 11u ||
      num_experts == 0u || num_experts > 512u || shared_f != f ||
      gw.has_fwht64() != shared_gw.has_fwht64() ||
      uw.has_fwht64() != shared_uw.has_fwht64() ||
      gw.has_fwht64() != uw.has_fwht64()) {
    return false;
  }
  const Ref mid_buf = ws.active ? ws.mid_f16 : fallback_mid;
  if (!mid_buf.buffer) {
    return false;
  }
  if (h < 64u || (h % 64u) != 0u || (h % 8u) != 0u || f < 64u ||
      (f % 64u) != 0u || (f % 16u) != 0u) {
    return false;
  }
  const bool coloc_mivfp4 = is_moe_mivfp4_colocated_pair(gw, uw);
  if (!is_moe_mivfp4_format(gw.format) || gw.format != uw.format ||
      (!coloc_mivfp4 && gw.layout != uw.layout) ||
      !is_moe_mivfp4_format(dw.format) ||
      !(coloc_mivfp4 || is_moe_mivfp4_pretiled_layout(gw.layout) ||
        is_moe_mivfp4_untiled_layout(gw.layout)) ||
      !(is_moe_mivfp4_pretiled_layout(dw.layout) ||
        is_moe_mivfp4_untiled_layout(dw.layout)) ||
      gw.padded_k != uw.padded_k || gw.padded_k < h ||
      (gw.padded_k % 64u) != 0u || dw.padded_k < f ||
      (dw.padded_k % 64u) != 0u) {
    return false;
  }
  const U32 up_cb = (gw.format == "mivfp4_gauss_g64_s16_v1") ? 1u : 0u;
  const U32 dn_cb = (dw.format == "mivfp4_gauss_g64_s16_v1") ? 1u : 0u;
  U32 gm = 0u, um = 0u, dm = 0u, gpk = 0u, upk = 0u, dpk = 0u;
  if (!moe9_resolve_shared_mivfp4_or_q8(shared_gw, up_cb, affine_cache, f, h,
                                        nullptr, nullptr, &gm, &gpk) ||
      !moe9_resolve_shared_mivfp4_or_q8(shared_uw, up_cb, affine_cache, f, h,
                                        nullptr, nullptr, &um, &upk) ||
      !moe9_resolve_shared_mivfp4_or_q8(shared_dw, dn_cb, affine_cache, h, f,
                                        nullptr, nullptr, &dm, &dpk)) {
    return false;
  }
  if (gm != um || gpk != upk) {
    return false;
  }
  return mid_buf.bytes >= U64(t) * U64(top_k + 1u) * U64(f) * 2ULL;
}

inline bool can_moe9_router_qwen4_fused_bt(
    const MaterializedWeightView &router_w, const AffineNaxCache *affine_cache,
    U32 rows, U32 h, U32 num_experts, U32 top_k, U32 moe_slot = 0u) {
  // [MODEL:Qwen4-35B-A3B] Lift slot-0 fused Qwen4 router + shared_gate cap to 64 rows (done_buf[0..63] = 256 B < dedup_arrived at 256 B).
  const U32 max_rows = (moe_slot == 0u) ? 64u : 8u;
  if (!moe9_t1_enabled() || (rows >= 2u && !moe9_bt_enabled()) || rows < 1u ||
      rows > max_rows || num_experts == 0u || num_experts > 512u ||
      (num_experts % 2u) != 0u || top_k == 0u || top_k > 16u ||
      router_w.has_fwht64() || router_w.parent_shape.size() != 2u ||
      router_w.row_count != num_experts || router_w.in_features != h ||
      h < 64u || (h % 64u) != 0u) {
    return false;
  }
  if (router_w.format == "direct_bf16_v1") {
    return true;
  }
  if (affine_nax_bits(router_w.format) == 8u) {
    if (affine_cache != nullptr) {
      if (const auto *tw = affine_cache->find(router_w.object_id);
          tw != nullptr && tw->bits == 8u && tw->bn == 16u &&
          tw->n == num_experts && tw->k == h) {
        return true;
      }
    }
    if (is_oq_nax_pretiled_layout(router_w.layout)) {
      return true;
    }
    const U32 gs = affine_nax_group_size(router_w.format);
    if (router_w.layout == "oq_rowsplit_k128_v1" && (gs == 64u || gs == 128u) &&
        router_w.padded_k >= h && (router_w.padded_k % gs) == 0u) {
      return true;
    }
  }
  return false;
}

inline constexpr U64 kMoe9RouterDedupMinBytes = 4096ULL;
inline constexpr U64 kMoe9DedupTableMinBytes = 2048ULL;
inline constexpr U32 kMoe9DedupMaxRows = 8u;
inline constexpr U32 kMoe9DedupSwigluThreads = 64u;
inline constexpr U32 kMoe9DedupDownThreads = 256u;

inline bool moe9_dedup_enabled() {
  if (const char *dis = std::getenv("OMLX_M5_DISABLE_MOE_DEDUP");
      dis != nullptr && std::string_view(dis) == "1") {
    return false;
  }
  const char *en = std::getenv("OMLX_M5_ENABLE_MOE_DEDUP");
  return en != nullptr && std::string_view(en) == "1";
}

inline bool moe9_v3_t1_env_enabled() {
  const char *env = std::getenv("OMLX_M5_ENABLE_MOE9_V3_T1");
  return env != nullptr && std::string_view(env) == "1";
}

// Dual-model Wave-80 T=1 decode occupancy gate for moe9_mivfp4_down_v2_r2_bt
// (2 output rows / 64-thread TG = 2 SGs/TG, 2,728 B TG SRAM <= 16,384 B, 0 B spill):
// - Qwen3.8-Flash-Next (h=2560, 512x10 MoE): GPR-reduced down_v2_r4 (640 TGs x 2 SGs)
//   beats down_v2_r2 by -0.094 ms/tok on 80c M5 Ultra -> default OFF for h > 2048.
// - [MODEL:Qwen4-35B-A3B] (h=2048, 256x8 MoE): down_v2_r2 launches 1,024 TGs x 2 SGs
//   (25.6 SGs/core on 80c Ultra) -> default ON for rows == 1 && h <= 2048 on >=64c.
inline bool moe9_down_r2_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_MOE9_DOWN_R2");
  return env != nullptr &&
         (std::string_view(env) == "1" || std::string_view(env) == "true" ||
          std::string_view(env) == "TRUE" || std::string_view(env) == "on" ||
          std::string_view(env) == "ON");
}

inline bool moe9_down_r2_forced() noexcept {
  const char *env = std::getenv("OMLX_M5_ENABLE_MOE9_DOWN_R2");
  return env != nullptr &&
         (std::string_view(env) == "1" || std::string_view(env) == "true" ||
          std::string_view(env) == "TRUE" || std::string_view(env) == "on" ||
          std::string_view(env) == "ON");
}

inline bool moe9_down_r2_enabled(U32 rows, U32 h, U32 eff_cores) noexcept {
  if (moe9_down_r2_disabled()) {
    return false;
  }
  if (moe9_down_r2_forced()) {
    return rows == 1u;
  }
  return rows == 1u && h <= 2048u && eff_cores >= 64u;
}

inline U32 moe9_fused_physical_gpu_cores() noexcept;

inline U32 moe9_effective_gpu_cores() noexcept {
  if (const char *env = std::getenv("OMLX_M5_GPU_CORES"); env && *env) {
    const auto parsed = std::strtoul(env, nullptr, 10);
    if (parsed > 0 && parsed <= 512) {
      return static_cast<U32>(parsed);
    }
  }
  return moe9_fused_physical_gpu_cores();
}

struct Moe9DedupReadyState {
  const Encoder *encoder = nullptr;
  const MetalBuffer *done_buffer = nullptr;
  U64 done_offset = 0ULL;
  const MetalBuffer *route_ids_buffer = nullptr;
  U64 route_ids_offset = 0ULL;
  U32 rows = 0u;
  U32 top_k = 0u;
  U32 num_experts = 0u;
  bool dynamic_rows = false;
  bool valid = false;
};

inline Moe9DedupReadyState &moe9_tl_dedup_ready() noexcept {
  thread_local Moe9DedupReadyState state{};
  return state;
}

// Standalone 1-TG (32-thr) dedup schedule builder for unit tests / synthetic
// route_ids callers that invoke emit_moe9_mivfp4_bt without router_qwen4_fused_bt.
inline bool emit_moe9_build_dedup_table_bt(
    Encoder &e, const MoeNaxWorkspace &ws, Ref route_ids, U32 rows,
    U32 top_k, U32 num_experts, std::optional<U32> explicit_t = {}) {
  moe9_tl_dedup_ready().valid = false;
  if (!ws.active || !ws.router_done.buffer || !ws.dedup_table.buffer ||
      ws.dedup_table.bytes < kMoe9DedupTableMinBytes || !route_ids.buffer ||
      route_ids.bytes < U64(rows) * U64(top_k) * 4ULL || rows < 1u ||
      rows > kMoe9DedupMaxRows || top_k == 0u || top_k > 11u ||
      num_experts == 0u || num_experts > 512u) {
    return false;
  }
  const std::optional<U32> tok_w0 =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>{0u};
  auto &d = e.emit("moe_nax", "omlx_m5_moe9_build_dedup_table_bt",
                   {.width = 32u, .height = 1u}, {.width = 32u},
                   {route_ids, ws.dedup_table});
  e.dynamic(d, 2, words({rows, top_k, num_experts, 0u}), tok_w0);
  moe9_tl_dedup_ready() = Moe9DedupReadyState{
      .encoder = &e,
      .done_buffer = ws.router_done.buffer,
      .done_offset = ws.router_done.offset,
      .route_ids_buffer = route_ids.buffer,
      .route_ids_offset = route_ids.offset,
      .rows = rows,
      .top_k = top_k,
      .num_experts = num_experts,
      .dynamic_rows = !explicit_t.has_value(),
      .valid = true};
  return true;
}

// Emits 1-dispatch fused Qwen4 router + softmax/bf16/top-k + concurrent shared_gate
// for rows=1..64 at moe_slot=0 (rows=1..8 for moe_slot>0). Self-resets done_buf[moe_slot*8 + b]
// to 0 and, for rows in 2..8 when moe_tg_done_buf >= 4 KiB, builds ws.dedup_table at
// offset 512 B in its epilogue with 0 extra dispatches / 0 extra barriers.
inline bool emit_moe9_router_qwen4_fused_bt(
    Encoder &e, const MaterializedWeightView &router_w,
    const MaterializedWeightView *sgate_w, const AffineNaxCache *affine_cache,
    Ref norm, Ref zero, Ref router_logits_out, Ref route_ids_out,
    Ref route_scores_out, Ref shared_gate_out, Ref moe_tg_done_buf, U32 rows,
    U32 h, U32 num_experts, U32 top_k, bool norm_topk_prob, U32 moe_slot = 0u,
    std::optional<U32> explicit_t = {}, bool *fused_shared_gate_out = nullptr) {
  moe9_tl_dedup_ready().valid = false;
  if (fused_shared_gate_out) *fused_shared_gate_out = false;
  if (!moe_tg_done_buf.buffer ||
      !can_moe9_router_qwen4_fused_bt(router_w, affine_cache, rows, h,
                                      num_experts, top_k, moe_slot)) {
    return false;
  }
  if (moe_tg_done_buf.bytes < U64(moe_slot * 8u + rows) * 4ULL ||
      !norm.buffer || norm.bytes < U64(rows) * U64(h) * 2ULL ||
      !router_logits_out.buffer ||
      router_logits_out.bytes < U64(rows) * U64(num_experts) * 2ULL ||
      !route_ids_out.buffer ||
      route_ids_out.bytes < U64(rows) * U64(top_k) * 4ULL ||
      !route_scores_out.buffer ||
      route_scores_out.bytes < U64(rows) * U64(top_k) * 2ULL) {
    return false;
  }

  U32 r_mode = 0u, r_pad_k = h, r_gs = 64u;
  U32 r_pad_n = (num_experts + 15u) & ~15u;
  Ref r_c = zero, r_a0 = zero, r_a1 = zero;
  if (router_w.format == "direct_bf16_v1") {
    r_mode = 0u;
    r_c = plane(router_w, "data");
  } else {
    r_gs = affine_nax_group_size(router_w.format);
    const TiledAffineWeight *tw =
        affine_cache ? affine_cache->find(router_w.object_id) : nullptr;
    if (tw && tw->bits == 8u && tw->bn == 16u && tw->n == num_experts &&
        tw->k == h) {
      r_mode = 1u;
      r_c = tw->codes;
      r_a0 = tw->sb;
      r_pad_n = tw->padded_n;
      r_gs |= 0x80000000u;
    } else if (is_oq_nax_pretiled_layout(router_w.layout)) {
      r_mode = 1u;
      r_c = plane(router_w, "nax_codes");
      r_a0 = plane(router_w, "nax_sb");
      if (is_oq_nax_lane_v2_layout(router_w.layout)) {
        r_gs |= 0x80000000u;
      }
    } else {
      r_mode = 2u;
      r_pad_k = U32(router_w.padded_k);
      r_c = plane(router_w, "code");
      r_a0 = plane(router_w, "scale");
      r_a1 = plane(router_w, "bias");
    }
  }

  U32 sg_mode = 0u, sg_pad_k = h, sg_gs = 64u, sg_pad_n = 16u;
  Ref sg_c = zero, sg_a0 = zero, sg_a1 = zero;
  if (sgate_w != nullptr && shared_gate_out.buffer != nullptr &&
      shared_gate_out.bytes >= U64(rows) * 2ULL &&
      can_moe9_shared_gate_fused_t1(*sgate_w, affine_cache, h)) {
    if (sgate_w->format == "direct_bf16_v1") {
      sg_mode = 1u;
      sg_c = plane(*sgate_w, "data");
    } else {
      sg_gs = affine_nax_group_size(sgate_w->format);
      const TiledAffineWeight *tw =
          affine_cache ? affine_cache->find(sgate_w->object_id) : nullptr;
      if (tw && tw->bits == 8u && tw->bn == 16u && tw->n == 1u && tw->k == h) {
        sg_mode = 2u;
        sg_c = tw->codes;
        sg_a0 = tw->sb;
        sg_pad_n = tw->padded_n;
        sg_gs |= 0x80000000u;
      } else if (is_oq_nax_pretiled_layout(sgate_w->layout)) {
        sg_mode = 2u;
        sg_c = plane(*sgate_w, "nax_codes");
        sg_a0 = plane(*sgate_w, "nax_sb");
        sg_pad_n = 16u;
        if (is_oq_nax_lane_v2_layout(sgate_w->layout)) {
          sg_gs |= 0x80000000u;
        }
      } else {
        sg_mode = 3u;
        sg_pad_k = U32(sgate_w->padded_k);
        sg_c = plane(*sgate_w, "code");
        sg_a0 = plane(*sgate_w, "scale");
        sg_a1 = plane(*sgate_w, "bias");
      }
    }
    if (fused_shared_gate_out) *fused_shared_gate_out = true;
  }

  Ref out_sg =
      shared_gate_out.buffer != nullptr ? shared_gate_out : router_logits_out;
  const U32 num_r_tgs = (num_experts + 7u) / 8u;
  const U32 grid_x_tgs = (sg_mode != 0u) ? (num_r_tgs + 1u) : num_r_tgs;
  const bool build_dedup = moe9_dedup_enabled() &&
                           moe_tg_done_buf.bytes >= kMoe9RouterDedupMinBytes &&
                           rows >= 2u && rows <= kMoe9DedupMaxRows &&
                           top_k >= 1u && top_k <= 11u &&
                           num_experts <= 512u && moe_slot <= 7u;
  const char *router_fn = build_dedup
                              ? "omlx_m5_moe9_router_qwen4_qmv_fused_dedup_bt"
                              : "omlx_m5_moe9_router_qwen4_qmv_fused_bt";
  if (r_mode == 1u && (sg_mode == 0u || sg_mode == 2u)) {
    router_fn = build_dedup
                    ? "omlx_m5_moe9_router_qwen4_q8_pretiled_fused_dedup_bt"
                    : "omlx_m5_moe9_router_qwen4_q8_pretiled_fused_bt";
  } else if (r_mode == 2u && (sg_mode == 0u || sg_mode == 3u)) {
    router_fn = build_dedup
                    ? "omlx_m5_moe9_router_qwen4_q8_rowsplit_fused_dedup_bt"
                    : "omlx_m5_moe9_router_qwen4_q8_rowsplit_fused_bt";
  }
  const U32 norm_dedup_word =
      (norm_topk_prob ? 1u : 0u) | (build_dedup ? 2u : 0u);
  const std::optional<U32> tok_w13 =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>{13u};
  auto &d = e.emit(
      "moe_nax", router_fn,
      {.width = U64(grid_x_tgs) * 128u, .height = rows}, {.width = 128u},
      {norm, r_c, r_a0, r_a1, sg_c, sg_a0, sg_a1, router_logits_out,
       route_ids_out, route_scores_out, out_sg, moe_tg_done_buf});
  e.dynamic(d, 12,
            words({h, r_pad_k, r_gs, r_mode, sg_pad_k, sg_gs, sg_pad_n, sg_mode,
                   num_experts, top_k, norm_dedup_word, r_pad_n,
                   moe_slot, rows}),
            tok_w13);
  if (build_dedup) {
    moe9_tl_dedup_ready() = Moe9DedupReadyState{
        .encoder = &e,
        .done_buffer = moe_tg_done_buf.buffer,
        .done_offset = moe_tg_done_buf.offset,
        .route_ids_buffer = route_ids_out.buffer,
        .route_ids_offset = route_ids_out.offset,
        .rows = rows,
        .top_k = top_k,
        .num_experts = num_experts,
        .dynamic_rows = !explicit_t.has_value(),
        .valid = true};
  }
  e.record_weight(router_w, num_experts, h, "moe9_bt_v1",
                  "moe9_router_qwen4_fused_bt_v1", {}, "legacy_route_v1", {},
                  false, explicit_t);
  if (sg_mode != 0u && sgate_w != nullptr) {
    e.record_weight(*sgate_w, 1u, h, "moe9_bt_v1",
                    "moe9_router_qwen4_sgate_bt_v1", {}, "legacy_route_v1", {},
                    false, explicit_t);
  }
  return true;
}

inline bool moe9_v3_enabled() {
  const char *env = std::getenv("OMLX_M5_DISABLE_MOE9_V3");
  return !(env != nullptr && std::string_view(env) == "1");
}

// Opt-in A/B toggle for fused `swiglu_fwht_v3_bt` + FP32 `mid_f32`.
// Default OFF: M5 Ultra (80c) pairs high-occupancy `swiglu_v2_bt` (880 TGs at
// T=1, 3,520 at T=4) with `down_v3_bn16_bf16mid_bt` (160 TGs = 2.00 waves).
inline bool moe9_swiglu_v3_enabled() {
  const char *env = std::getenv("OMLX_M5_MOE9_SWIGLU_V3");
  return env != nullptr && std::string_view(env) == "1";
}

inline constexpr U32 kMoe9V3SwigluThreads = 128u;
inline constexpr U32 kMoe9V3DownBn16Threads = 128u;

inline std::string moe_mivfp4_v3_swiglu_fn(const MaterializedWeightView &gw) {
  const std::string cb = (gw.format == "mivfp4_gauss_g64_s16_v1")
                             ? "mivfp4_gauss"
                             : "mivfp4_e2m1";
  const char *layout_tag =
      is_moe_mivfp4_colocated_layout(gw.layout) ? "_coloc" : "_pretiled";
  return "omlx_m5_moe9_" + cb + layout_tag + "_swiglu_fwht_v3_bt";
}

inline std::string moe_mivfp4_v3_down_fn(const MaterializedWeightView &dw,
                                         bool fuse_add_sq,
                                         bool bf16_mid = false) {
  const std::string cb = (dw.format == "mivfp4_gauss_g64_s16_v1")
                             ? "mivfp4_gauss"
                             : "mivfp4_e2m1";
  const char *mid_tag = bf16_mid ? "_bf16mid" : "";
  return "omlx_m5_moe9_" + cb + "_pretiled_down_v3_bn16" + mid_tag +
         (fuse_add_sq ? "_add_sq_bt" : "_bt");
}

inline std::string moe_mivfp4_dedup_swiglu_fn(const MaterializedWeightView &gw) {
  const std::string cb = (gw.format == "mivfp4_gauss_g64_s16_v1")
                             ? "mivfp4_gauss"
                             : "mivfp4_e2m1";
  const char *layout_tag =
      is_moe_mivfp4_colocated_layout(gw.layout) ? "_coloc" : "_pretiled";
  return "omlx_m5_moe9_" + cb + layout_tag + "_swiglu_dedup_bt";
}

inline std::string moe_mivfp4_dedup_down_fn(const MaterializedWeightView &dw,
                                            bool fuse_add_sq) {
  const std::string cb = (dw.format == "mivfp4_gauss_g64_s16_v1")
                             ? "mivfp4_gauss"
                             : "mivfp4_e2m1";
  return "omlx_m5_moe9_" + cb + "_pretiled_down_v3_bn16_dedup" +
         (fuse_add_sq ? "_add_sq_bt" : "_bt");
}

// [MODEL:Qwen4-35B-A3B] Pre-launch shared-expert SwiGLU concurrently alongside
// router+sgate (barrier_override = false, co-reading norm and writing mid_buf
// slot top_k) so routed-only SwiGLU runs <= 56 GPR over rows * top_k TGs.
inline bool emit_moe9_mivfp4_shared_only_bt(
    Encoder &e, const MoeNaxWorkspace &ws, const MaterializedWeightView &gw,
    const MaterializedWeightView &uw, const MaterializedWeightView &dw,
    const MaterializedWeightView &shared_gw,
    const MaterializedWeightView &shared_uw,
    const MaterializedWeightView &shared_dw, const AffineNaxCache *affine_cache,
    Ref norm, Ref route_ids, Ref route_scores, Ref shared_gate_logit,
    Ref delta_out, U32 rows, U32 h, U32 f, std::optional<U32> explicit_t = {},
    Ref rms_sq_buf = {}, U32 sq_slot = 0u, bool fuse_add_sq = false,
    U32 top_k = 8u, U32 num_experts = 256u, Ref fallback_mid = {},
    U32 max_allowed_rows = 0u) {
  if (rows != 1u || moe9_swiglu_v3_enabled() || moe9_dedup_enabled() ||
      !is_moe_mivfp4_colocated_pair(gw, uw)) {
    return false;
  }
  if (!can_moe9_mivfp4(ws, gw, uw, dw, shared_gw, shared_uw, shared_dw,
                       affine_cache, rows, h, f, f, top_k, num_experts,
                       fallback_mid, max_allowed_rows)) {
    return false;
  }
  const Ref mid_buf = ws.active ? ws.mid_f16 : fallback_mid;
  if (!norm.buffer || norm.bytes < U64(rows) * U64(h) * 2ULL ||
      !route_ids.buffer || route_ids.bytes < U64(rows) * U64(top_k) * 4ULL ||
      !route_scores.buffer ||
      route_scores.bytes < U64(rows) * U64(top_k) * 2ULL ||
      !shared_gate_logit.buffer ||
      shared_gate_logit.bytes < U64(rows) * 2ULL || !delta_out.buffer ||
      delta_out.bytes < U64(rows) * U64(h) * 2ULL) {
    return false;
  }
  if (fuse_add_sq &&
      (!rms_sq_buf.buffer ||
       rms_sq_buf.bytes < U64(sq_slot * 8u + rows) * 8ULL)) {
    return false;
  }
  const U32 up_cb = (gw.format == "mivfp4_gauss_g64_s16_v1") ? 1u : 0u;
  Ref sgc{}, sgs{}, suc{}, sus{};
  U32 up_smode = 0u, u_smode = 0u;
  U32 up_spad = h, u_spad = h;
  (void)moe9_resolve_shared_mivfp4_or_q8(shared_gw, up_cb, affine_cache, f, h,
                                         &sgc, &sgs, &up_smode, &up_spad);
  (void)moe9_resolve_shared_mivfp4_or_q8(shared_uw, up_cb, affine_cache, f, h,
                                         &suc, &sus, &u_smode, &u_spad);
  if (up_smode != 1u || u_smode != 1u || up_spad != u_spad) {
    return false;
  }
  const std::optional<U32> tok_w8 =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>{8u};
  const std::string sh_fn =
      "omlx_m5_moe9_" + moe_mivfp4_prefix(gw) + "_shared_swiglu_v2_bt";
  auto &sh_d = e.emit(
      "moe_nax", sh_fn,
      {.width = U64((f + 7u) / 8u) * 64u, .height = U64(rows)},
      {.width = 64u},
      {norm, sgc, sgs, suc, sus, mid_buf},
      std::optional<bool>{false});
  e.dynamic(sh_d, 6,
            words({f, h, U32(gw.padded_k), up_spad, up_smode, num_experts,
                   top_k, 0u, rows}),
            tok_w8);
  e.record_weight(shared_gw, f, h, "moe9_bt_v1",
                  "moe9_mivfp4_shared_swiglu_bt_v1", {}, "legacy_route_v1", {},
                  false, explicit_t);
  e.record_weight(shared_uw, f, h, "moe9_bt_v1",
                  "moe9_mivfp4_shared_swiglu_bt_v1", {}, "legacy_route_v1", {},
                  false, explicit_t);
  return true;
}

inline bool emit_moe9_mivfp4_bt(
    Encoder &e, const MoeNaxWorkspace &ws, const MaterializedWeightView &gw,
    const MaterializedWeightView &uw, const MaterializedWeightView &dw,
    const MaterializedWeightView &shared_gw,
    const MaterializedWeightView &shared_uw,
    const MaterializedWeightView &shared_dw, const AffineNaxCache *affine_cache,
    Ref norm, Ref route_ids, Ref route_scores, Ref shared_gate_logit,
    Ref delta_out, U32 rows, U32 h, U32 f, std::optional<U32> explicit_t = {},
    Ref residual_add_in = {}, Ref rms_sq_buf = {}, U32 sq_slot = 0u,
    bool fuse_add_sq = false, U32 top_k = 8u, U32 num_experts = 256u,
    bool qwen4_round = false, Ref fallback_mid = {}, U32 max_allowed_rows = 0u,
    bool shared_prelaunched = false) {
  bool dedup_table_ready = false;
  {
    auto &st = moe9_tl_dedup_ready();
    if (st.valid && st.encoder == &e && ws.active &&
        ws.router_done.buffer != nullptr && ws.dedup_table.buffer != nullptr &&
        ws.dedup_table.bytes >= kMoe9DedupTableMinBytes &&
        st.done_buffer == ws.router_done.buffer &&
        st.done_offset == ws.router_done.offset &&
        st.route_ids_buffer == route_ids.buffer &&
        st.route_ids_offset == route_ids.offset && st.rows == rows &&
        st.top_k == top_k && st.num_experts == num_experts &&
        st.dynamic_rows == !explicit_t.has_value()) {
      dedup_table_ready = true;
    }
    st.valid = false;
  }
  if (!can_moe9_mivfp4(ws, gw, uw, dw, shared_gw, shared_uw, shared_dw,
                       affine_cache, rows, h, f, f, top_k, num_experts,
                       fallback_mid, max_allowed_rows)) {
    return false;
  }
  const Ref mid_buf = ws.active ? ws.mid_f16 : fallback_mid;
  if (!norm.buffer || norm.bytes < U64(rows) * U64(h) * 2ULL ||
      !route_ids.buffer || route_ids.bytes < U64(rows) * U64(top_k) * 4ULL ||
      !route_scores.buffer ||
      route_scores.bytes < U64(rows) * U64(top_k) * 2ULL ||
      !shared_gate_logit.buffer ||
      shared_gate_logit.bytes < U64(rows) * 2ULL || !delta_out.buffer ||
      delta_out.bytes < U64(rows) * U64(h) * 2ULL) {
    return false;
  }
  if (fuse_add_sq &&
      (!rms_sq_buf.buffer ||
       rms_sq_buf.bytes < U64(sq_slot * 8u + rows) * 8ULL)) {
    return false;
  }
  const bool add_res = (!fuse_add_sq && residual_add_in.buffer != nullptr);
  if (add_res && residual_add_in.bytes < U64(rows) * U64(h) * 2ULL) {
    return false;
  }

  const U32 up_cb = (gw.format == "mivfp4_gauss_g64_s16_v1") ? 1u : 0u;
  const U32 dn_cb = (dw.format == "mivfp4_gauss_g64_s16_v1") ? 1u : 0u;
  Ref sgc{}, sgs{}, suc{}, sus{}, sdc{}, sds{};
  U32 up_smode = 0u, u_smode = 0u, dn_smode = 0u;
  U32 up_spad = h, u_spad = h, dn_spad = f;
  (void)moe9_resolve_shared_mivfp4_or_q8(shared_gw, up_cb, affine_cache, f, h,
                                         &sgc, &sgs, &up_smode, &up_spad);
  (void)moe9_resolve_shared_mivfp4_or_q8(shared_uw, up_cb, affine_cache, f, h,
                                         &suc, &sus, &u_smode, &u_spad);
  (void)moe9_resolve_shared_mivfp4_or_q8(shared_dw, dn_cb, affine_cache, h, f,
                                         &sdc, &sds, &dn_smode, &dn_spad);

  const bool coloc = is_moe_mivfp4_colocated_pair(gw, uw);
  const Ref gw_c = moe_mivfp4_codes_plane(gw);
  const Ref gw_ms = moe_mivfp4_ms_plane(gw);
  const Ref uw_c = coloc ? gw_c : moe_mivfp4_codes_plane(uw);
  const Ref uw_ms = coloc ? gw_ms : moe_mivfp4_ms_plane(uw);
  const std::optional<U32> tok_w8 =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>{8u};
  const U32 q4_flag = qwen4_round ? 16u : 0u;
  const U32 fwht_flags =
      (dw.has_fwht64() ? 4u : 0u) | (shared_dw.has_fwht64() ? 8u : 0u);

  const Ref mid_f32_buf =
      (ws.active && ws.mid_f32.buffer != nullptr) ? ws.mid_f32 : fallback_mid;
  const bool use_swiglu_v3 =
      moe9_v3_enabled() && moe9_swiglu_v3_enabled() && (f % 64u) == 0u &&
      (coloc || is_moe_mivfp4_pretiled_layout(gw.layout)) &&
      is_moe_mivfp4_pretiled_layout(dw.layout) && dn_smode != 0u &&
      mid_f32_buf.buffer != nullptr && (mid_f32_buf.offset & 15ULL) == 0ULL &&
      mid_f32_buf.bytes >= U64(rows) * U64(top_k + 1u) * U64(f) * 4ULL;
  const bool use_dedup =
      !use_swiglu_v3 && dedup_table_ready && moe9_v3_enabled() &&
      moe9_dedup_enabled() && rows >= 2u && rows <= kMoe9DedupMaxRows &&
      top_k <= 11u && num_experts <= 512u && (f % 64u) == 0u &&
      (coloc || is_moe_mivfp4_pretiled_layout(gw.layout)) &&
      is_moe_mivfp4_pretiled_layout(dw.layout) && dn_smode != 0u &&
      mid_buf.buffer != nullptr && (mid_buf.offset & 7ULL) == 0ULL;
  // Stage-3b M5 Ultra (80c) empirical occupancy crossover (#155):
  // - rows >= 2: down_v3_bn16_bf16mid saturates >= 32 SGs/core (-0.351 ms).
  // - rows == 1 on >= 64c: 160 TGs x 4 SGs = only 8 SGs/core; down_v2_r4
  //   (640 TGs x 2 SGs = 16 SGs/core at h=2560) wins by -0.316 ms, while at
  //   h <= 2048 down_v2_r2 launches 1,024 TGs x 2 SGs = 25.6 SGs/core on 80c!
  const U32 phys_cores = moe9_fused_physical_gpu_cores();
  const U32 eff_cores = moe9_effective_gpu_cores();
  const bool use_down_r8 = []() {
    const char *env = std::getenv("OMLX_M5_MOE9_DOWN_R8");
    return env != nullptr && std::string_view(env) == "1";
  }();
  // [MODEL:Qwen4-35B-A3B] Launch 1,024 TGs x 2 SGs (down_v2_r2) for T=1 MoE down_proj when h<=2048 on >=64c Ultra;
  // Flash-Next (h=2560) stays on GPR-reduced down_v2_r4 unless OMLX_M5_ENABLE_MOE9_DOWN_R2=1.
  const bool use_down_r2 =
      !use_swiglu_v3 && !use_dedup && !use_down_r8 &&
      !moe9_v3_t1_env_enabled() &&
      is_moe_mivfp4_pretiled_layout(dw.layout) && dn_smode != 0u &&
      moe9_down_r2_enabled(rows, h, eff_cores);
  const bool use_down_v3_bf16mid =
      !use_swiglu_v3 && !use_dedup && !use_down_r2 && !use_down_r8 &&
      moe9_v3_enabled() &&
      (rows >= 2u || phys_cores < 64u || moe9_v3_t1_env_enabled()) &&
      (f % 64u) == 0u && is_moe_mivfp4_pretiled_layout(dw.layout) &&
      dn_smode != 0u && mid_buf.buffer != nullptr &&
      (mid_buf.offset & 7ULL) == 0ULL;

  if (use_dedup) {
    const std::string up_fn = moe_mivfp4_dedup_swiglu_fn(gw);
    const U64 up_tgs = U64((f + 7u) / 8u);
    auto &up_d = e.emit(
        "moe_nax", up_fn,
        {.width = up_tgs * U64(kMoe9DedupSwigluThreads),
         .height = U64(rows) * U64(top_k) + 1u},
        {.width = kMoe9DedupSwigluThreads},
        {norm, ws.dedup_table, gw_c, gw_ms, uw_c, uw_ms, sgc, sgs, suc, sus,
         mid_buf});
    e.dynamic(up_d, 11,
              words({f, h, U32(gw.padded_k), up_spad, up_smode, num_experts,
                     top_k, 0u, rows}),
              tok_w8);
    e.record_weight(gw, f, h, "moe9_bt_v1", "moe9_mivfp4_swiglu_dedup_bt", {},
                    "legacy_route_v1", {}, false, explicit_t);
    e.record_weight(uw, f, h, "moe9_bt_v1", "moe9_mivfp4_swiglu_dedup_bt", {},
                    "legacy_route_v1", {}, false, explicit_t);
    e.record_weight(shared_gw, f, h, "moe9_bt_v1",
                    "moe9_mivfp4_swiglu_dedup_bt", {}, "legacy_route_v1", {},
                    false, explicit_t);
    e.record_weight(shared_uw, f, h, "moe9_bt_v1",
                    "moe9_mivfp4_swiglu_dedup_bt", {}, "legacy_route_v1", {},
                    false, explicit_t);

    const U64 dn_tgs = U64((h + 15u) / 16u);
    if (fuse_add_sq) {
      const std::string dn_fn = moe_mivfp4_dedup_down_fn(dw, true);
      const U32 dn_flags = (sq_slot << 8u) | fwht_flags | q4_flag;
      auto &dn_d = e.emit(
          "moe_nax", dn_fn,
          {.width = dn_tgs * U64(kMoe9DedupDownThreads), .height = 1u},
          {.width = kMoe9DedupDownThreads},
          {mid_buf, route_ids, route_scores, shared_gate_logit, norm,
           moe_mivfp4_codes_plane(dw), moe_mivfp4_ms_plane(dw), sdc, sds,
           ws.dedup_table, delta_out, rms_sq_buf});
      e.dynamic(dn_d, 12,
                words({f, h, U32(dw.padded_k), dn_spad, dn_smode, num_experts,
                       top_k, dn_flags, rows}),
                tok_w8);
      e.record_weight(dw, h, f, "moe9_bt_v1",
                      "moe9_mivfp4_down_v3_bn16_dedup_add_sq_bt", {},
                      "legacy_route_v1", {}, false, explicit_t);
      e.record_weight(shared_dw, h, f, "moe9_bt_v1",
                      "moe9_mivfp4_down_v3_bn16_dedup_add_sq_bt", {},
                      "legacy_route_v1", {}, false, explicit_t);
    } else {
      const std::string dn_fn = moe_mivfp4_dedup_down_fn(dw, false);
      const Ref norm_or_res = add_res ? residual_add_in : norm;
      const U32 dn_flags = (add_res ? 2u : 0u) | fwht_flags | q4_flag;
      auto &dn_d = e.emit(
          "moe_nax", dn_fn,
          {.width = dn_tgs * U64(kMoe9DedupDownThreads), .height = 1u},
          {.width = kMoe9DedupDownThreads},
          {mid_buf, route_ids, route_scores, shared_gate_logit, norm_or_res,
           moe_mivfp4_codes_plane(dw), moe_mivfp4_ms_plane(dw), sdc, sds,
           ws.dedup_table, delta_out});
      e.dynamic(dn_d, 11,
                words({f, h, U32(dw.padded_k), dn_spad, dn_smode, num_experts,
                       top_k, dn_flags, rows}),
                tok_w8);
      e.record_weight(dw, h, f, "moe9_bt_v1",
                      "moe9_mivfp4_down_v3_bn16_dedup_bt", {},
                      "legacy_route_v1", {}, false, explicit_t);
      e.record_weight(shared_dw, h, f, "moe9_bt_v1",
                      "moe9_mivfp4_down_v3_bn16_dedup_bt", {},
                      "legacy_route_v1", {}, false, explicit_t);
    }
    return true;
  }

  if (use_swiglu_v3) {
    const std::string up_fn = moe_mivfp4_v3_swiglu_fn(gw);
    auto &up_d = e.emit(
        "moe_nax", up_fn,
        {.width = U64(f >> 6u) * U64(kMoe9V3SwigluThreads),
         .height = U64(rows) * U64(top_k + 1u)},
        {.width = kMoe9V3SwigluThreads},
        {norm, route_ids, gw_c, gw_ms, uw_c, uw_ms, sgc, sgs, suc, sus,
         mid_f32_buf});
    e.dynamic(up_d, 11,
              words({f, h, U32(gw.padded_k), up_spad, up_smode, num_experts,
                     top_k, fwht_flags, rows}),
              tok_w8);
    e.record_weight(gw, f, h, "moe9_bt_v1", "moe9_mivfp4_swiglu_fwht_v3_bt", {},
                    "legacy_route_v1", {}, false, explicit_t);
    e.record_weight(uw, f, h, "moe9_bt_v1", "moe9_mivfp4_swiglu_fwht_v3_bt", {},
                    "legacy_route_v1", {}, false, explicit_t);
    e.record_weight(shared_gw, f, h, "moe9_bt_v1",
                    "moe9_mivfp4_swiglu_fwht_v3_bt", {}, "legacy_route_v1", {},
                    false, explicit_t);
    e.record_weight(shared_uw, f, h, "moe9_bt_v1",
                    "moe9_mivfp4_swiglu_fwht_v3_bt", {}, "legacy_route_v1", {},
                    false, explicit_t);
  } else if (shared_prelaunched) {
    // [MODEL:Qwen4-35B-A3B] Shared SwiGLU was already co-dispatched alongside
    // router+sgate; launch <=56 GPR routed-only SwiGLU over rows * top_k TGs.
    const char *routed_sfx =
        (rows == 1u) ? "_routed_swiglu_v2_t1" : "_routed_swiglu_v2_bt";
    const std::string up_fn =
        "omlx_m5_moe9_" + moe_mivfp4_prefix(gw) + routed_sfx;
    auto &up_d = e.emit(
        "moe_nax", up_fn,
        {.width = U64((f + 7u) / 8u) * 64u,
         .height = U64(rows) * U64(top_k)},
        {.width = 64u},
        {norm, route_ids, gw_c, gw_ms, mid_buf});
    e.dynamic(up_d, 5,
              words({f, h, U32(gw.padded_k), up_spad, up_smode, num_experts,
                     top_k, 0u, rows}),
              tok_w8);
    e.record_weight(gw, f, h, "moe9_bt_v1", "moe9_mivfp4_routed_swiglu_bt_v1",
                    {}, "legacy_route_v1", {}, false, explicit_t);
    e.record_weight(uw, f, h, "moe9_bt_v1", "moe9_mivfp4_routed_swiglu_bt_v1",
                    {}, "legacy_route_v1", {}, false, explicit_t);
  } else {
    const bool coloc_miv1 =
        coloc && up_smode == 1u && u_smode == 1u && up_spad == u_spad;
    const std::string up_fn =
        "omlx_m5_moe9_" + moe_mivfp4_prefix(gw) +
        (coloc_miv1 ? "_miv1_swiglu_v2_bt" : "_swiglu_v2_bt");
    auto &up_d = e.emit(
        "moe_nax", up_fn,
        {.width = U64((f + 7u) / 8u) * 64u,
         .height = U64(rows) * U64(top_k + 1u)},
        {.width = 64u},
        {norm, route_ids, gw_c, gw_ms, uw_c, uw_ms, sgc, sgs, suc, sus,
         mid_buf});
    e.dynamic(up_d, 11,
              words({f, h, U32(gw.padded_k), up_spad, up_smode, num_experts,
                     top_k, 0u, rows}),
              tok_w8);
    e.record_weight(gw, f, h, "moe9_bt_v1", "moe9_mivfp4_swiglu_bt_v1", {},
                    "legacy_route_v1", {}, false, explicit_t);
    e.record_weight(uw, f, h, "moe9_bt_v1", "moe9_mivfp4_swiglu_bt_v1", {},
                    "legacy_route_v1", {}, false, explicit_t);
    e.record_weight(shared_gw, f, h, "moe9_bt_v1", "moe9_mivfp4_swiglu_bt_v1", {},
                    "legacy_route_v1", {}, false, explicit_t);
    e.record_weight(shared_uw, f, h, "moe9_bt_v1", "moe9_mivfp4_swiglu_bt_v1", {},
                    "legacy_route_v1", {}, false, explicit_t);
  }

  if (use_swiglu_v3 || use_down_v3_bf16mid) {
    const Ref dn_mid_buf = use_swiglu_v3 ? mid_f32_buf : mid_buf;
    const bool bf16_mid = !use_swiglu_v3;
    const U64 dn_tgs = U64((h + 15u) / 16u);
    if (fuse_add_sq) {
      const std::string dn_fn = moe_mivfp4_v3_down_fn(dw, true, bf16_mid);
      const U32 dn_flags = (sq_slot << 8u) | fwht_flags | q4_flag;
      auto &dn_d = e.emit(
          "moe_nax", dn_fn,
          {.width = dn_tgs * U64(kMoe9V3DownBn16Threads), .height = rows},
          {.width = kMoe9V3DownBn16Threads},
          {dn_mid_buf, route_ids, route_scores, shared_gate_logit, norm,
           moe_mivfp4_codes_plane(dw), moe_mivfp4_ms_plane(dw), sdc, sds,
           delta_out, rms_sq_buf});
      e.dynamic(dn_d, 11,
                words({f, h, U32(dw.padded_k), dn_spad, dn_smode, num_experts,
                       top_k, dn_flags, rows}),
                tok_w8);
      e.record_weight(dw, h, f, "moe9_bt_v1",
                      "moe9_mivfp4_down_v3_bn16_add_sq_bt", {},
                      "legacy_route_v1", {}, false, explicit_t);
      e.record_weight(shared_dw, h, f, "moe9_bt_v1",
                      "moe9_mivfp4_down_v3_bn16_add_sq_bt", {},
                      "legacy_route_v1", {}, false, explicit_t);
    } else {
      const std::string dn_fn = moe_mivfp4_v3_down_fn(dw, false, bf16_mid);
      const Ref norm_or_res = add_res ? residual_add_in : norm;
      const U32 dn_flags = (add_res ? 2u : 0u) | fwht_flags | q4_flag;
      auto &dn_d = e.emit(
          "moe_nax", dn_fn,
          {.width = dn_tgs * U64(kMoe9V3DownBn16Threads), .height = rows},
          {.width = kMoe9V3DownBn16Threads},
          {dn_mid_buf, route_ids, route_scores, shared_gate_logit, norm_or_res,
           moe_mivfp4_codes_plane(dw), moe_mivfp4_ms_plane(dw), sdc, sds,
           delta_out});
      e.dynamic(dn_d, 10,
                words({f, h, U32(dw.padded_k), dn_spad, dn_smode, num_experts,
                       top_k, dn_flags, rows}),
                tok_w8);
      e.record_weight(dw, h, f, "moe9_bt_v1", "moe9_mivfp4_down_v3_bn16_bt", {},
                      "legacy_route_v1", {}, false, explicit_t);
      e.record_weight(shared_dw, h, f, "moe9_bt_v1",
                      "moe9_mivfp4_down_v3_bn16_bt", {}, "legacy_route_v1", {},
                      false, explicit_t);
    }
    return true;
  }

  const U32 down_rows_tg = use_down_r8 ? 8u : (use_down_r2 ? 2u : 4u);
  const char *down_r_tag =
      use_down_r8 ? "_down_v2_r8"
                  : (use_down_r2 ? "_down_v2_r2" : "_down_v2_r4");
  if (fuse_add_sq) {
    const std::string dn_fn =
        "omlx_m5_moe9_" + moe_mivfp4_prefix(dw) + down_r_tag + "_add_sq_bt";
    const U32 dn_flags = (sq_slot << 8u) | fwht_flags | q4_flag;
    auto &dn_d = e.emit(
        "moe_nax", dn_fn,
        {.width = U64((h + down_rows_tg - 1u) / down_rows_tg) * 64u,
         .height = rows},
        {.width = 64u},
        {mid_buf, route_ids, route_scores, shared_gate_logit, norm,
         moe_mivfp4_codes_plane(dw), moe_mivfp4_ms_plane(dw), sdc, sds,
         delta_out, rms_sq_buf});
    e.dynamic(dn_d, 11,
              words({f, h, U32(dw.padded_k), dn_spad, dn_smode, num_experts,
                     top_k, dn_flags, rows}),
              tok_w8);
    e.record_weight(dw, h, f, "moe9_bt_v1",
                    "moe9_mivfp4_down_add_sq_bt_v1", {}, "legacy_route_v1", {},
                    false, explicit_t);
    e.record_weight(shared_dw, h, f, "moe9_bt_v1",
                    "moe9_mivfp4_down_add_sq_bt_v1", {}, "legacy_route_v1", {},
                    false, explicit_t);
  } else {
    const std::string dn_fn =
        "omlx_m5_moe9_" + moe_mivfp4_prefix(dw) + down_r_tag + "_bt";
    const Ref norm_or_res = add_res ? residual_add_in : norm;
    const U32 dn_flags = (add_res ? 2u : 0u) | fwht_flags | q4_flag;
    auto &dn_d = e.emit(
        "moe_nax", dn_fn,
        {.width = U64((h + down_rows_tg - 1u) / down_rows_tg) * 64u,
         .height = rows},
        {.width = 64u},
        {mid_buf, route_ids, route_scores, shared_gate_logit, norm_or_res,
         moe_mivfp4_codes_plane(dw), moe_mivfp4_ms_plane(dw), sdc, sds,
         delta_out});
    e.dynamic(dn_d, 10,
              words({f, h, U32(dw.padded_k), dn_spad, dn_smode, num_experts,
                     top_k, dn_flags, rows}),
              tok_w8);
    e.record_weight(dw, h, f, "moe9_bt_v1", "moe9_mivfp4_down_bt_v1", {},
                    "legacy_route_v1", {}, false, explicit_t);
    e.record_weight(shared_dw, h, f, "moe9_bt_v1", "moe9_mivfp4_down_bt_v1", {},
                    "legacy_route_v1", {}, false, explicit_t);
  }
  return true;
}

// [MODEL:Qwen4-35B-A3B] Stage 4 MoE v4 fast path (h=2048, f=512, E=256, top_k=8):
// - T=1: 3-dispatch MoE (lock-free router_gemv_s1 -> u9_topk_swiglu_fwht_t512 -> 39-GPR par9_r8 down)
// - M=2..8: NAX Wave-1 hybrid_concat4_bm8 -> Wave 1.5 route+shared_swiglu -> Wave 2 hidden 1x-read
//   shared_down_bm8_f32 + routed_notopk_swiglu_t128_a4 -> Wave 3 4-way MLP routed_down_add.
// 0-ULP row-exact across T=1..8 (identical SIMD binary-tree FP32 reduction + bfloat rounding).
inline bool emit_moe9_q4_v4_bt(
    Encoder &e, const MoeNaxWorkspace &ws,
    const MaterializedWeightView &router_w,
    const MaterializedWeightView &sgate_w,
    const MaterializedWeightView &gw, const MaterializedWeightView &uw,
    const MaterializedWeightView &dw, const MaterializedWeightView &shared_gw,
    const MaterializedWeightView &shared_uw,
    const MaterializedWeightView &shared_dw, const AffineNaxCache *affine_cache,
    Ref norm, Ref router_logits, Ref route_ids, Ref route_scores,
    Ref shared_gate_logit, Ref delta_out, U32 rows, U32 h, U32 f, U32 top_k,
    U32 num_experts, bool norm_topk_prob,
    std::optional<U32> explicit_t = {}, Ref fallback_mid = {},
    bool allow_chained = true, Ref forced_router_logits = {}) {
  if (h != 2048u || f != 512u || top_k != 8u || num_experts != 256u ||
      rows == 0u || rows > 16u) {
    return false;
  }
  if (const char *env = std::getenv("OMLX_M5_Q4_MOE_V4");
      env != nullptr &&
      (std::string_view(env) == "0" || std::string_view(env) == "off")) {
    return false;
  }
  if (!ws.active || ws.mid_f32.buffer == nullptr ||
      (ws.mid_f32.offset & 15ULL) != 0ULL ||
      ws.mid_f32.bytes < U64(rows) * 9ULL * 512ULL * 4ULL) {
    return false;
  }
  if (gw.format != "mivfp4_gauss_g64_s16_v1" ||
      dw.format != "mivfp4_gauss_g64_s16_v1" ||
      !is_moe_mivfp4_colocated_pair(gw, uw) ||
      !is_moe_mivfp4_pretiled_layout(dw.layout)) {
    return false;
  }
  if (!can_moe9_mivfp4(ws, gw, uw, dw, shared_gw, shared_uw, shared_dw,
                       affine_cache, rows, h, f, f, top_k, num_experts,
                       fallback_mid, 16u)) {
    return false;
  }
  if (!norm.buffer || norm.bytes < U64(rows) * U64(h) * 2ULL ||
      !router_logits.buffer || router_logits.bytes < U64(rows) * 256ULL * 2ULL ||
      !route_ids.buffer || route_ids.bytes < U64(rows) * 8ULL * 4ULL ||
      !route_scores.buffer || route_scores.bytes < U64(rows) * 8ULL * 2ULL ||
      !shared_gate_logit.buffer || shared_gate_logit.bytes < U64(rows) * 2ULL ||
      !delta_out.buffer || delta_out.bytes < U64(rows) * U64(h) * 2ULL) {
    return false;
  }

  // Require pretiled lane-v2 Q8 router & shared gate (exact Qwen4-35B-A3B layout).
  Ref r_c{}, r_sb{}, sg_c{}, sg_sb{};
  U32 r_pad_n = 256u, sg_pad_n = 16u;
  const TiledAffineWeight *rtw =
      affine_cache ? affine_cache->find(router_w.object_id) : nullptr;
  if (rtw && rtw->bits == 8u && rtw->bn == 16u && rtw->n == 256u &&
      rtw->k == h) {
    r_c = rtw->codes;
    r_sb = rtw->sb;
    r_pad_n = rtw->padded_n;
  } else if (is_oq_nax_pretiled_layout(router_w.layout) &&
             is_oq_nax_lane_v2_layout(router_w.layout)) {
    r_c = plane(router_w, "nax_codes");
    r_sb = plane(router_w, "nax_sb");
  } else {
    return false;
  }
  const TiledAffineWeight *sgtw =
      affine_cache ? affine_cache->find(sgate_w.object_id) : nullptr;
  if (sgtw && sgtw->bits == 8u && sgtw->bn == 16u && sgtw->n == 1u &&
      sgtw->k == h) {
    sg_c = sgtw->codes;
    sg_sb = sgtw->sb;
    sg_pad_n = sgtw->padded_n;
  } else if (is_oq_nax_pretiled_layout(sgate_w.layout) &&
             is_oq_nax_lane_v2_layout(sgate_w.layout)) {
    sg_c = plane(sgate_w, "nax_codes");
    sg_sb = plane(sgate_w, "nax_sb");
  } else {
    return false;
  }

  Ref sgc{}, sgs{}, suc{}, sus{}, sdc{}, sds{};
  U32 up_smode = 0u, u_smode = 0u, dn_smode = 0u;
  U32 up_spad = h, u_spad = h, dn_spad = f;
  (void)moe9_resolve_shared_mivfp4_or_q8(shared_gw, 1u, affine_cache, f, h,
                                         &sgc, &sgs, &up_smode, &up_spad);
  (void)moe9_resolve_shared_mivfp4_or_q8(shared_uw, 1u, affine_cache, f, h,
                                         &suc, &sus, &u_smode, &u_spad);
  (void)moe9_resolve_shared_mivfp4_or_q8(shared_dw, 1u, affine_cache, h, f,
                                         &sdc, &sds, &dn_smode, &dn_spad);
  if (up_smode != 1u || u_smode != 1u || up_spad != u_spad ||
      (dn_smode != 1u && dn_smode != 3u)) {
    return false;
  }

  const std::optional<U32> tok_w8 =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>{8u};
  const U32 fwht_flags = (norm_topk_prob ? 1u : 0u) |
                         (dw.has_fwht64() ? 4u : 0u) |
                         (shared_dw.has_fwht64() ? 8u : 0u);
  const Ref gw_c = moe_mivfp4_codes_plane(gw);
  const Ref gw_ms = moe_mivfp4_ms_plane(gw);

  // M=2..8 champion: Wave 1 Apple10 NAX hybrid_concat4_bm8 -> Wave 1.5 route_e256 +
  // shared_swiglu -> Wave 2 hidden 1x-read shared_down_bm8_f32 + routed_notopk_swiglu ->
  // Wave 3 4-way preloaded MLP routed_down_v4_add_r4_mlp4_s4_bt!
  if (rows >= 2u && affine_cache != nullptr && ws.x_f16.buffer != nullptr &&
      ws.mid_f16.buffer != nullptr &&
      ws.mid_f16.bytes >= U64(rows) * 9ULL * 512ULL * 2ULL &&
      ws.fused_sync.buffer != nullptr && ws.fused_sync.bytes >= 32768ULL) {
    const TiledAffineWeight *sgw_tw = affine_cache->find(shared_gw.object_id);
    const TiledAffineWeight *suw_tw = affine_cache->find(shared_uw.object_id);
    if (sgw_tw != nullptr && suw_tw != nullptr && rtw != nullptr &&
        sgtw != nullptr) {
      const std::array<const TiledAffineWeight *, 4> tws = {sgw_tw, suw_tw, rtw,
                                                            sgtw};
      const std::span<const TiledAffineWeight *const> tw_span(tws.data(), 4u);
      const U64 half_b = U64(rows) * 512ULL * 2ULL;
      const U64 aligned_half = (half_b + 255ULL) & ~255ULL;
      if (ws.x_f16.bytes >= aligned_half + half_b &&
          affine_nax_hybrid_concat4_bm8_eligible(e, tw_span, explicit_t)) {
        const Ref sh_g{ws.x_f16.buffer, ws.x_f16.offset, half_b};
        const Ref sh_u{ws.x_f16.buffer, ws.x_f16.offset + aligned_half, half_b};
        const std::array<Ref, 4> outs = {sh_g, sh_u, router_logits,
                                         shared_gate_logit};
        linear_affine_nax_hybrid_concat4_bm8(e, tw_span, norm, outs, explicit_t);
        e.record_weight(shared_gw, f, h, "affine_nax_m5_v1",
                        "moe9_nax4_shared_router", {},
                        "linear_row_exact_portable_v1", {}, true, explicit_t);
        e.record_weight(shared_uw, f, h, "affine_nax_m5_v1",
                        "moe9_nax4_shared_router", {},
                        "linear_row_exact_portable_v1", {}, true, explicit_t);
        e.record_weight(router_w, 256u, h, "affine_nax_m5_v1",
                        "moe9_nax4_shared_router", {},
                        "linear_row_exact_portable_v1", {}, true, explicit_t);
        e.record_weight(sgate_w, 1u, h, "affine_nax_m5_v1",
                        "moe9_nax4_shared_router", {},
                        "linear_row_exact_portable_v1", {}, true, explicit_t);

        const bool use_m8_opt =
            !detail::forward::env_flag_enabled("OMLX_M5_DISABLE_Q4_S9_VERIFY_M8");
        // [MODEL:Qwen4-35B-A3B] Stage 5B: single-dispatch chained dual-path grouped NAX MoE (M=2..16).
        const bool use_chained =
            allow_chained && use_m8_opt && rows >= 2u && rows <= 16u &&
            fallback_mid.buffer != nullptr &&
            fallback_mid.bytes >= U64(rows) * 8ULL * U64(h) * 2ULL &&
            ws.fused_sync.bytes >= 18432ULL &&
            !detail::forward::env_flag_enabled(
                "OMLX_M5_DISABLE_Q4_S10_MOE_CHAINED");

        // Wave 1.5 (co-dispatched, 0 barrier): standalone route (+ group if chained) + shared SwiGLU+FWHT64.
        const Ref eff_router_logits =
            (forced_router_logits.buffer != nullptr) ? forced_router_logits
                                                     : router_logits;
        const std::optional<bool> rt_barrier =
            (forced_router_logits.buffer != nullptr) ? std::optional<bool>{true}
                                                     : std::nullopt;
        if (use_chained) {
          auto &rt_d = e.emit(
              "moe_nax", "omlx_m5_moe9_q4_route_group_e256_bt",
              {.width = 256ULL, .height = 1ULL}, {.width = 256u},
              {eff_router_logits, route_ids, route_scores, ws.fused_sync},
              rt_barrier);
          e.dynamic(rt_d, 4,
                    words({f, h, U32(gw.padded_k), up_spad, up_smode, 256u, 8u,
                           fwht_flags, rows}),
                    tok_w8);
        } else {
          auto &rt_d = e.emit(
              "moe_nax", "omlx_m5_moe9_q4_route_e256_only_bt",
              {.width = 32ULL, .height = rows}, {.width = 32u},
              {eff_router_logits, route_ids, route_scores}, rt_barrier);
          e.dynamic(rt_d, 3,
                    words({f, h, U32(gw.padded_k), up_spad, up_smode, 256u, 8u,
                           fwht_flags, rows}),
                    tok_w8);
        }
        auto &sh_fg = e.emit(
            "moe_nax",
            "omlx_m5_moe9_mivfp4_gauss_q4_shared_swiglu_fwht_from_gu_bt",
            {.width = 8ULL * 32ULL, .height = rows}, {.width = 32u},
            {sh_g, sh_u, ws.mid_f32}, std::optional<bool>{false});
        e.dynamic(sh_fg, 3,
                  words({f, h, U32(gw.padded_k), up_spad, up_smode, 256u, 8u,
                         fwht_flags, rows}),
                  tok_w8);

        // Wave 2 (co-dispatched, 0 barrier): 1x-read shared_down_bm{8,16}_f32 + routed SwiGLU(+chained Down).
        const char *sh_dn_fn =
            (rows > 8u)
                ? ((dn_smode == 1u)
                       ? "omlx_m5_moe9_mivfp4_gauss_q4_shared_down_bm16_f32_miv"
                       : "omlx_m5_moe9_mivfp4_gauss_q4_shared_down_bm16_f32_q8")
                : ((dn_smode == 1u)
                       ? "omlx_m5_moe9_mivfp4_gauss_q4_shared_down_bm8_f32_miv"
                       : "omlx_m5_moe9_mivfp4_gauss_q4_shared_down_bm8_f32_q8");
        auto &sh_dn = e.emit(
            "moe_nax", sh_dn_fn,
            {.width = U64((h + 3u) / 4u) * 128ULL, .height = 1ULL},
            {.width = 128u},
            {ws.mid_f32, shared_gate_logit, sdc, sds, delta_out});
        e.dynamic(sh_dn, 5,
                  words({f, h, U32(dw.padded_k), dn_spad, dn_smode, 256u, 8u,
                         fwht_flags, rows}),
                  tok_w8);
        e.record_weight(shared_dw, h, f, "moe9_bt_v1",
                        "moe9_mivfp4_q4_v4_shared_down_bm8", {},
                        "legacy_route_v1", {}, false, explicit_t);

        if (use_chained) {
          U32 polls = 512u;
          if (const char *env_p = std::getenv("OMLX_M5_Q4_MOE_CHAINED_POLLS")) {
            const int pv = std::atoi(env_p);
            if (pv >= 0 && pv <= 65535) {
              polls = U32(pv);
            }
          }
          const U64 max_tiles = U64(std::min<U32>(rows * 8u, 256u));
          const char *chained_fn =
              (rows > 8u)
                  ? "omlx_m5_moe9_mivfp4_gauss_q4_routed_chained_m16_bt"
                  : "omlx_m5_moe9_mivfp4_gauss_q4_routed_chained_m8_bt";
          auto &ch_d = e.emit(
              "moe_nax", chained_fn,
              {.width = max_tiles * 40ULL * 256ULL, .height = 1ULL},
              {.width = 256u},
              {norm, route_scores, gw_c, gw_ms, moe_mivfp4_codes_plane(dw),
               moe_mivfp4_ms_plane(dw), ws.mid_f32, fallback_mid,
               ws.fused_sync},
              std::optional<bool>{false});
          e.dynamic(ch_d, 9,
                    words({f, h, U32(gw.padded_k), U32(dw.padded_k), polls,
                           256u, 8u, fwht_flags, rows}),
                    tok_w8);
          e.record_weight(gw, f, h, "moe9_bt_v1",
                          "moe9_mivfp4_q4_v4_swiglu_fwht", {},
                          "legacy_route_v1", {}, false, explicit_t);
          e.record_weight(uw, f, h, "moe9_bt_v1",
                          "moe9_mivfp4_q4_v4_swiglu_fwht", {},
                          "legacy_route_v1", {}, false, explicit_t);
          e.record_weight(dw, h, f, "moe9_bt_v1",
                          "moe9_mivfp4_q4_v4_routed_down_add", {},
                          "legacy_route_v1", {}, false, explicit_t);

          // Wave 3: 128-thr/TG combine8 + add into precomputed shared delta_out.
          auto &cb_d = e.emit(
              "moe_nax", "omlx_m5_moe9_q4_combine8_add_delta_bt",
              {.width = U64(h / 2u), .height = rows}, {.width = 128u},
              {fallback_mid, delta_out});
          e.dynamic(cb_d, 2,
                    words({f, h, U32(gw.padded_k), U32(dw.padded_k), polls,
                           256u, 8u, fwht_flags, rows}),
                    tok_w8);
          return true;
        }

        if (use_m8_opt) {
          auto &up_d = e.emit(
              "moe_nax",
              "omlx_m5_moe9_mivfp4_gauss_q4_routed_swiglu_fwht64_t256_mlp2_k8_bt",
              {.width = U64(rows) * 8ULL * 256ULL,
               .height = U64((f + 63u) / 64u)},
              {.width = 256u},
              {norm, route_ids, gw_c, gw_ms, ws.mid_f32},
              std::optional<bool>{false});
          e.dynamic(up_d, 5,
                    words({f, h, U32(gw.padded_k), up_spad, up_smode, 256u, 8u,
                           fwht_flags, rows}),
                    tok_w8);
        } else {
          auto &up_d = e.emit(
              "moe_nax",
              "omlx_m5_moe9_mivfp4_gauss_q4_routed_notopk_swiglu_fwht_t128_a4_bt",
              {.width = U64(rows) * 8ULL * 128ULL, .height = 32ULL},
              {.width = 128u},
              {norm, route_ids, gw_c, gw_ms, ws.mid_f16, ws.fused_sync,
               ws.mid_f32},
              std::optional<bool>{false});
          e.dynamic(up_d, 7,
                    words({f, h, U32(gw.padded_k), up_spad, up_smode, 256u, 8u,
                           fwht_flags, rows}),
                    tok_w8);
        }
        e.record_weight(gw, f, h, "moe9_bt_v1", "moe9_mivfp4_q4_v4_swiglu_fwht",
                        {}, "legacy_route_v1", {}, false, explicit_t);
        e.record_weight(uw, f, h, "moe9_bt_v1", "moe9_mivfp4_q4_v4_swiglu_fwht",
                        {}, "legacy_route_v1", {}, false, explicit_t);

        // Wave 3: routed down + add into precomputed shared delta_out.
        // Empirical hw_counter_probe A/B: r2 (256*rows TGs) beats r4 by -0.082 ms at M=5 (7.974 vs 8.056 ms),
        // while r4 holds at M>=6 (M=8: 9.370 vs 9.483 ms).
        bool use_down_r2 = use_m8_opt && rows <= 5u;
        if (const char *env = std::getenv("OMLX_M5_Q4_S9_MOE9_DOWN_R2")) {
          use_down_r2 = (std::string_view(env) == "1");
        }
        const U64 dn_tgs =
            use_down_r2 ? U64((h + 7u) / 8u) : U64((h + 15u) / 16u);
        auto &dn_d = e.emit(
            "moe_nax",
            use_down_r2
                ? "omlx_m5_moe9_mivfp4_gauss_q4_routed_down_v4_add_r2_mlp2_s4_bt"
                : "omlx_m5_moe9_mivfp4_gauss_q4_routed_down_v4_add_r4_mlp4_s4_bt",
            {.width = U64(rows) * 128ULL, .height = dn_tgs}, {.width = 128u},
            {ws.mid_f32, route_ids, route_scores, moe_mivfp4_codes_plane(dw),
             moe_mivfp4_ms_plane(dw), delta_out});
        e.dynamic(dn_d, 6,
                  words({f, h, U32(dw.padded_k), dn_spad, dn_smode, 256u, 8u,
                         16u, rows}),
                  tok_w8);
        e.record_weight(dw, h, f, "moe9_bt_v1",
                        "moe9_mivfp4_q4_v4_routed_down_add", {},
                        "legacy_route_v1", {}, false, explicit_t);
        return true;
      }
    }
  }

  // T=1 champion (and M=2..8 fallback when NAX concat4 is ineligible):
  // 1. Lock-free router GEMV + shared gate (0 atomics, 0 fences).
  const std::optional<U32> tok_w13 =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>{13u};
  const bool use_s1 = (rows == 1u);
  auto &rd = e.emit(
      "moe_nax",
      use_s1 ? "omlx_m5_moe9_router_qwen4_q8_pretiled_gemv_s1_bt"
             : "omlx_m5_moe9_router_qwen4_q8_pretiled_gemv_s2_bt",
      {.width = (use_s1 ? 129ULL : 65ULL) * 64ULL, .height = rows},
      {.width = 64u},
      {norm, r_c, r_sb, sg_c, sg_sb, router_logits, shared_gate_logit});
  e.dynamic(rd, 7,
            words({h, h, 0x80000040u, 1u, h, 0x80000040u, sg_pad_n, 2u, 256u,
                   8u, norm_topk_prob ? 1u : 0u, r_pad_n, 0u, rows}),
            tok_w13);
  e.record_weight(router_w, 256u, h, "moe9_bt_v1",
                  "moe9_router_qwen4_v4_gemv", {}, "legacy_route_v1", {}, false,
                  explicit_t);
  e.record_weight(sgate_w, 1u, h, "moe9_bt_v1", "moe9_router_qwen4_v4_sgate",
                  {}, "legacy_route_v1", {}, false, explicit_t);

  // 2. Unified 9-expert single-pass top-8 + SwiGLU + FWHT-64 -> mid_f32 (0 atomics).
  auto &up_d = e.emit(
      "moe_nax", "omlx_m5_moe9_mivfp4_gauss_q4_u9_topk_swiglu_fwht_t512_bt",
      {.width = 8ULL * 512ULL, .height = U64(rows) * 9ULL}, {.width = 512u},
      {norm, router_logits, route_ids, route_scores, gw_c, gw_ms, sgc, sgs,
       suc, sus, ws.mid_f32});
  e.dynamic(up_d, 11,
            words({f, h, U32(gw.padded_k), up_spad, up_smode, 256u, 8u,
                   fwht_flags, rows}),
            tok_w8);
  e.record_weight(gw, f, h, "moe9_bt_v1", "moe9_mivfp4_q4_v4_swiglu_fwht", {},
                  "legacy_route_v1", {}, false, explicit_t);
  e.record_weight(uw, f, h, "moe9_bt_v1", "moe9_mivfp4_q4_v4_swiglu_fwht", {},
                  "legacy_route_v1", {}, false, explicit_t);
  e.record_weight(shared_gw, f, h, "moe9_bt_v1",
                  "moe9_mivfp4_q4_v4_swiglu_fwht", {}, "legacy_route_v1", {},
                  false, explicit_t);
  e.record_weight(shared_uw, f, h, "moe9_bt_v1",
                  "moe9_mivfp4_q4_v4_swiglu_fwht", {}, "legacy_route_v1", {},
                  false, explicit_t);

  // 3. 39-GPR 9-SG parallel-expert zero-FWHT down_v4_par9_r8.
  const char *dn_fn = (dn_smode == 1u)
                          ? "omlx_m5_moe9_mivfp4_gauss_q4_down_v4_par9_miv_r8"
                          : "omlx_m5_moe9_mivfp4_gauss_q4_down_v4_par9_q8_r8";
  const U64 dn_tgs = U64((h + 7u) / 8u);
  auto &dn_d = e.emit(
      "moe_nax", dn_fn, {.width = dn_tgs * 288ULL, .height = rows},
      {.width = 288u},
      {ws.mid_f32, route_ids, route_scores, shared_gate_logit, norm,
       moe_mivfp4_codes_plane(dw), moe_mivfp4_ms_plane(dw), sdc, sds,
       delta_out});
  e.dynamic(dn_d, 10,
            words({f, h, U32(dw.padded_k), dn_spad, dn_smode, 256u, 8u, 16u,
                   rows}),
            tok_w8);
  e.record_weight(dw, h, f, "moe9_bt_v1", "moe9_mivfp4_q4_v4_down", {},
                  "legacy_route_v1", {}, false, explicit_t);
  e.record_weight(shared_dw, h, f, "moe9_bt_v1", "moe9_mivfp4_q4_v4_down", {},
                  "legacy_route_v1", {}, false, explicit_t);
  return true;
}

// [MODEL:Qwen3.8-Flash-Next] Stage 2 MoE v4 fast path (h=2560, f=640, E=512, top_k=10):
// - T=1: 3-dispatch MoE (lock-free router_gemv_{s1,s2} -> u11_topk_swiglu_fwht_t512 -> <=48-GPR par11_{miv,q8}_r8)
// - M=2..8: NAX Wave-1 hybrid_concat4_bm8 -> Wave 1.5 route_e512 + shared_swiglu -> Wave 2 hidden 1x-read
//   shared_down_bm8_f32_{miv,q8}_f640 + routed_notopk_swiglu_fwht_t128_a4_k10 -> Wave 3 4-way MLP routed_down_add.
// - WI6.8a M=9..12: uses v4_bt with shared_down_bm16; M=13..16 routes to bucketed moe_nax n32_sk4 (1,157 GB/s at M=16).
// 0-ULP row-exact across T=1..12 (identical SIMD binary-tree FP32 reduction + bfloat rounding).
inline bool emit_moe11_q4_flash_v4_bt(
    Encoder &e, const MoeNaxWorkspace &ws,
    const MaterializedWeightView &router_w,
    const MaterializedWeightView &sgate_w,
    const MaterializedWeightView &gw, const MaterializedWeightView &uw,
    const MaterializedWeightView &dw, const MaterializedWeightView &shared_gw,
    const MaterializedWeightView &shared_uw,
    const MaterializedWeightView &shared_dw, const AffineNaxCache *affine_cache,
    Ref norm, Ref router_logits, Ref route_ids, Ref route_scores,
    Ref shared_gate_logit, Ref delta_out, U32 rows, U32 h, U32 f, U32 top_k,
    U32 num_experts, bool norm_topk_prob,
    std::optional<U32> explicit_t = {}, Ref fallback_mid = {}) {
  const U32 max_v4_rows = fn_s6_m16_moe_v4_disabled() ? 8u : 12u;
  if (h != 2560u || f != 640u || top_k != 10u || num_experts != 512u ||
      rows == 0u || rows > max_v4_rows || !flash_moe_v4_enabled()) {
    return false;
  }
  if (!ws.active || ws.mid_f32.buffer == nullptr ||
      (ws.mid_f32.offset & 15ULL) != 0ULL ||
      ws.mid_f32.bytes < U64(rows) * 11ULL * 640ULL * 4ULL) {
    return false;
  }
  if (gw.format != "mivfp4_gauss_g64_s16_v1" ||
      dw.format != "mivfp4_gauss_g64_s16_v1" ||
      !is_moe_mivfp4_colocated_pair(gw, uw) ||
      !is_moe_mivfp4_pretiled_layout(dw.layout)) {
    return false;
  }
  if (!can_moe9_mivfp4(ws, gw, uw, dw, shared_gw, shared_uw, shared_dw,
                       affine_cache, rows, h, f, f, top_k, num_experts,
                       fallback_mid, max_v4_rows)) {
    return false;
  }
  if (!norm.buffer || norm.bytes < U64(rows) * U64(h) * 2ULL ||
      !router_logits.buffer ||
      router_logits.bytes < U64(rows) * 512ULL * 2ULL ||
      !route_ids.buffer || route_ids.bytes < U64(rows) * 10ULL * 4ULL ||
      !route_scores.buffer || route_scores.bytes < U64(rows) * 10ULL * 2ULL ||
      !shared_gate_logit.buffer ||
      shared_gate_logit.bytes < U64(rows) * 2ULL ||
      !delta_out.buffer || delta_out.bytes < U64(rows) * U64(h) * 2ULL) {
    return false;
  }

  Ref r_c{}, r_sb{}, sg_c{}, sg_sb{};
  U32 r_pad_n = 512u, sg_pad_n = 16u;
  const TiledAffineWeight *rtw =
      affine_cache ? affine_cache->find(router_w.object_id) : nullptr;
  if (rtw && rtw->bits == 8u && rtw->bn == 16u && rtw->n == 512u &&
      rtw->k == h) {
    r_c = rtw->codes;
    r_sb = rtw->sb;
    r_pad_n = rtw->padded_n;
  } else if (is_oq_nax_pretiled_layout(router_w.layout) &&
             is_oq_nax_lane_v2_layout(router_w.layout)) {
    r_c = plane(router_w, "nax_codes");
    r_sb = plane(router_w, "nax_sb");
  } else {
    return false;
  }
  const TiledAffineWeight *sgtw =
      affine_cache ? affine_cache->find(sgate_w.object_id) : nullptr;
  if (sgtw && sgtw->bits == 8u && sgtw->bn == 16u && sgtw->n == 1u &&
      sgtw->k == h) {
    sg_c = sgtw->codes;
    sg_sb = sgtw->sb;
    sg_pad_n = sgtw->padded_n;
  } else if (is_oq_nax_pretiled_layout(sgate_w.layout) &&
             is_oq_nax_lane_v2_layout(sgate_w.layout)) {
    sg_c = plane(sgate_w, "nax_codes");
    sg_sb = plane(sgate_w, "nax_sb");
  } else {
    return false;
  }

  Ref sgc{}, sgs{}, suc{}, sus{}, sdc{}, sds{};
  U32 up_smode = 0u, u_smode = 0u, dn_smode = 0u;
  U32 up_spad = h, u_spad = h, dn_spad = f;
  (void)moe9_resolve_shared_mivfp4_or_q8(shared_gw, 1u, affine_cache, f, h,
                                         &sgc, &sgs, &up_smode, &up_spad);
  (void)moe9_resolve_shared_mivfp4_or_q8(shared_uw, 1u, affine_cache, f, h,
                                         &suc, &sus, &u_smode, &u_spad);
  (void)moe9_resolve_shared_mivfp4_or_q8(shared_dw, 1u, affine_cache, h, f,
                                         &sdc, &sds, &dn_smode, &dn_spad);
  if (up_smode != 1u || u_smode != 1u || up_spad != u_spad ||
      (dn_smode != 1u && dn_smode != 3u)) {
    return false;
  }

  const std::optional<U32> tok_w8 =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>{8u};
  const U32 fwht_flags = (norm_topk_prob ? 1u : 0u) |
                         (dw.has_fwht64() ? 4u : 0u) |
                         (shared_dw.has_fwht64() ? 8u : 0u);
  const Ref gw_c = moe_mivfp4_codes_plane(gw);
  const Ref gw_ms = moe_mivfp4_ms_plane(gw);
  std::string_view up_mode = "auto";
  if (const char *env = std::getenv("OMLX_M5_FLASH_MOE_UP_MODE");
      env != nullptr && env[0] != '\0') {
    up_mode = std::string_view(env);
  }
  const bool use_up_t256 = (up_mode == "auto" || up_mode == "t256");
  auto emit_routed_notopk_up = [&]() {
    if (use_up_t256) {
      auto &up_d = e.emit(
          "moe_nax",
          "omlx_m5_moe11_mivfp4_gauss_q4_routed_swiglu_fwht64_t256_mlp2_k10_bt",
          {.width = U64(rows) * 10ULL * 256ULL, .height = 10ULL},
          {.width = 256u}, {norm, route_ids, gw_c, gw_ms, ws.mid_f32},
          std::optional<bool>{false});
      e.dynamic(up_d, 5,
                words({f, h, U32(gw.padded_k), up_spad, up_smode, 512u, 10u,
                       fwht_flags, rows}),
                tok_w8);
    } else {
      auto &up_d = e.emit(
          "moe_nax",
          "omlx_m5_moe11_mivfp4_gauss_q4_routed_notopk_swiglu_fwht_t128_a4_k10_bt",
          {.width = U64(rows) * 10ULL * 128ULL, .height = 40ULL},
          {.width = 128u},
          {norm, route_ids, gw_c, gw_ms, ws.mid_f16, ws.fused_sync,
           ws.mid_f32},
          std::optional<bool>{false});
      e.dynamic(up_d, 7,
                words({f, h, U32(gw.padded_k), up_spad, up_smode, 512u, 10u,
                       fwht_flags, rows}),
                tok_w8);
    }
  };

  // M>=nax_min_m (default 2): Wave 1 NAX hybrid_concat4_bm8 -> Wave 1.5 route_e512 + shared_swiglu ->
  // Wave 2 hidden 1x-read shared_down_bm8_f32_{miv,q8}_f640 + routed_notopk_swiglu ->
  // Wave 3 4-way preloaded MLP routed_down_v4_add (r2_1pass for M<=5, r4_1pass for M>=6).
  U32 nax_min_m = 2u;
  if (const char *env = std::getenv("OMLX_M5_FLASH_MOE_NAX_MIN_M")) {
    const unsigned long v = std::strtoul(env, nullptr, 10);
    if (v >= 2UL && v <= 16UL) {
      nax_min_m = static_cast<U32>(v);
    }
  }
  if (rows >= nax_min_m && affine_cache != nullptr && ws.x_f16.buffer != nullptr &&
      ws.mid_f16.buffer != nullptr &&
      ws.mid_f16.bytes >= U64(rows) * 11ULL * 640ULL * 2ULL &&
      ws.fused_sync.buffer != nullptr &&
      ws.fused_sync.bytes >= U64(rows) * 100ULL * 64ULL) {
    const TiledAffineWeight *sgw_tw = affine_cache->find(shared_gw.object_id);
    const TiledAffineWeight *suw_tw = affine_cache->find(shared_uw.object_id);
    if (sgw_tw != nullptr && suw_tw != nullptr && rtw != nullptr &&
        sgtw != nullptr) {
      const std::array<const TiledAffineWeight *, 4> tws = {sgw_tw, suw_tw, rtw,
                                                            sgtw};
      const std::span<const TiledAffineWeight *const> tw_span(tws.data(), 4u);
      const U64 half_b = U64(rows) * 640ULL * 2ULL;
      const U64 aligned_half = (half_b + 255ULL) & ~255ULL;
      if (ws.x_f16.bytes >= aligned_half + half_b &&
          affine_nax_hybrid_concat4_bm8_eligible(e, tw_span, explicit_t)) {
        const Ref sh_g{ws.x_f16.buffer, ws.x_f16.offset, half_b};
        const Ref sh_u{ws.x_f16.buffer, ws.x_f16.offset + aligned_half, half_b};
        const std::array<Ref, 4> outs = {sh_g, sh_u, router_logits,
                                         shared_gate_logit};
        linear_affine_nax_hybrid_concat4_bm8(e, tw_span, norm, outs, explicit_t);
        e.record_weight(shared_gw, f, h, "affine_nax_m5_v1",
                        "moe11_nax4_shared_router", {},
                        "linear_row_exact_portable_v1", {}, true, explicit_t);
        e.record_weight(shared_uw, f, h, "affine_nax_m5_v1",
                        "moe11_nax4_shared_router", {},
                        "linear_row_exact_portable_v1", {}, true, explicit_t);
        e.record_weight(router_w, 512u, h, "affine_nax_m5_v1",
                        "moe11_nax4_shared_router", {},
                        "linear_row_exact_portable_v1", {}, true, explicit_t);
        e.record_weight(sgate_w, 1u, h, "affine_nax_m5_v1",
                        "moe11_nax4_shared_router", {},
                        "linear_row_exact_portable_v1", {}, true, explicit_t);

        // Wave 1.5 (co-dispatched, 0 barrier): route_e512 + shared SwiGLU+FWHT64.
        auto &rt_d = e.emit(
            "moe_nax", "omlx_m5_moe11_q4_route_e512_only_bt",
            {.width = 32ULL, .height = rows}, {.width = 32u},
            {router_logits, route_ids, route_scores});
        e.dynamic(rt_d, 3,
                  words({f, h, U32(gw.padded_k), up_spad, up_smode, 512u, 10u,
                         fwht_flags, rows}),
                  tok_w8);
        auto &sh_fg = e.emit(
            "moe_nax",
            "omlx_m5_moe11_mivfp4_gauss_q4_shared_swiglu_fwht_from_gu_bt",
            {.width = 10ULL * 32ULL, .height = rows}, {.width = 32u},
            {sh_g, sh_u, ws.mid_f32}, std::optional<bool>{false});
        e.dynamic(sh_fg, 3,
                  words({f, h, U32(gw.padded_k), up_spad, up_smode, 512u, 10u,
                         fwht_flags, rows}),
                  tok_w8);

        // Wave 2 (co-dispatched, 0 barrier): 1x-read shared_down_bm{8,16}_f32 + routed SwiGLU.
        const char *sh_dn_fn =
            (rows > 8u)
                ? ((dn_smode == 1u)
                       ? "omlx_m5_moe11_mivfp4_gauss_q4_shared_down_bm16_f32_miv_f640"
                       : "omlx_m5_moe11_mivfp4_gauss_q4_shared_down_bm16_f32_q8_f640")
                : ((dn_smode == 1u)
                       ? "omlx_m5_moe11_mivfp4_gauss_q4_shared_down_bm8_f32_miv_f640"
                       : "omlx_m5_moe11_mivfp4_gauss_q4_shared_down_bm8_f32_q8_f640");
        auto &sh_dn = e.emit(
            "moe_nax", sh_dn_fn,
            {.width = U64((h + 3u) / 4u) * 128ULL, .height = 1ULL},
            {.width = 128u},
            {ws.mid_f32, shared_gate_logit, sdc, sds, delta_out});
        e.dynamic(sh_dn, 5,
                  words({f, h, U32(dw.padded_k), dn_spad, dn_smode, 512u, 10u,
                         fwht_flags, rows}),
                  tok_w8);
        e.record_weight(shared_dw, h, f, "moe9_bt_v1",
                        "moe11_mivfp4_q4_v4_shared_down_bm8", {},
                        "legacy_route_v1", {}, false, explicit_t);

        emit_routed_notopk_up();
        e.record_weight(gw, f, h, "moe9_bt_v1",
                        "moe11_mivfp4_q4_v4_swiglu_fwht", {},
                        "legacy_route_v1", {}, false, explicit_t);
        e.record_weight(uw, f, h, "moe9_bt_v1",
                        "moe11_mivfp4_q4_v4_swiglu_fwht", {},
                        "legacy_route_v1", {}, false, explicit_t);

        // Wave 3: L2-coalesced routed-only down + add into precomputed shared delta_out:
        // - M<=5: 1-pass uint4 10-group r2_1pass (320*rows TGs, 0 tg_v SRAM, -0.23 ms @ M=5)
        // - M>=6: 1-pass uint4 10-group r4_1pass (160*rows TGs, -0.34 ms @ M=8)
        std::string_view down_mode = "auto";
        if (const char *env = std::getenv("OMLX_M5_FLASH_MOE_DOWN_MODE");
            env != nullptr && env[0] != '\0') {
          down_mode = std::string_view(env);
        }
        const bool use_r2_1pass =
            (down_mode == "r2_1pass") || (down_mode == "auto" && rows <= 5u);
        const bool use_r4_1pass =
            (down_mode == "r4_1pass") || (down_mode == "auto" && rows >= 6u);
        const bool use_r2_mlp2 = (down_mode == "r2_mlp2");
        const bool is_r2_grid = use_r2_1pass || use_r2_mlp2;
        const char *dn_fn =
            use_r2_1pass
                ? "omlx_m5_moe11_mivfp4_gauss_q4_routed_down_v4_add_r2_1pass_u4_k10_bt"
                : (use_r4_1pass
                       ? "omlx_m5_moe11_mivfp4_gauss_q4_routed_down_v4_add_r4_1pass_u4_k10_bt"
                       : (use_r2_mlp2
                              ? "omlx_m5_moe11_mivfp4_gauss_q4_routed_down_v4_add_r2_mlp2_s4_k10_bt"
                              : "omlx_m5_moe11_mivfp4_gauss_q4_routed_down_v4_add_r4_mlp4_s4_k10_bt"));
        const U64 dn_tgs =
            is_r2_grid ? U64((h + 7u) / 8u) : U64((h + 15u) / 16u);
        auto &dn_d = e.emit(
            "moe_nax", dn_fn,
            {.width = U64(rows) * 128ULL, .height = dn_tgs}, {.width = 128u},
            {ws.mid_f32, route_ids, route_scores, moe_mivfp4_codes_plane(dw),
             moe_mivfp4_ms_plane(dw), delta_out});
        e.dynamic(dn_d, 6,
                  words({f, h, U32(dw.padded_k), dn_spad, dn_smode, 512u, 10u,
                         16u, rows}),
                  tok_w8);
        e.record_weight(dw, h, f, "moe9_bt_v1",
                        "moe11_mivfp4_q4_v4_routed_down_add", {},
                        "legacy_route_v1", {}, false, explicit_t);
        return true;
      }
    }
  }

  // T=1 (and fallback when NAX concat4 is ineligible or rows < nax_min_m):
  // Wave 1a: Lock-free router GEMV + shared gate (0 atomics, 0 fences).
  const std::optional<U32> tok_w13 =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>{13u};
  bool use_s1 = (rows == 1u);
  if (const char *env = std::getenv("OMLX_M5_FLASH_ROUTER_S2")) {
    if (std::string_view(env) == "1") {
      use_s1 = false;
    } else if (std::string_view(env) == "0") {
      use_s1 = true;
    }
  }
  auto &rd = e.emit(
      "moe_nax",
      use_s1 ? "omlx_m5_moe9_router_qwen4_q8_pretiled_gemv_s1_bt"
             : "omlx_m5_moe9_router_qwen4_q8_pretiled_gemv_s2_bt",
      {.width = (use_s1 ? 257ULL : 129ULL) * 64ULL, .height = rows},
      {.width = 64u},
      {norm, r_c, r_sb, sg_c, sg_sb, router_logits, shared_gate_logit});
  e.dynamic(rd, 7,
            words({h, h, 0x80000040u, 1u, h, 0x80000040u, sg_pad_n, 2u, 512u,
                   10u, norm_topk_prob ? 1u : 0u, r_pad_n, 0u, rows}),
            tok_w13);
  e.record_weight(router_w, 512u, h, "moe9_bt_v1",
                  "moe11_router_qwen4_v4_gemv", {}, "legacy_route_v1", {},
                  false, explicit_t);
  e.record_weight(sgate_w, 1u, h, "moe9_bt_v1", "moe11_router_qwen4_v4_sgate",
                  {}, "legacy_route_v1", {}, false, explicit_t);

  std::string_view t1_mode = "u11";
  if (const char *env = std::getenv("OMLX_M5_FLASH_T1_MODE");
      env != nullptr && env[0] != '\0') {
    t1_mode = std::string_view(env);
  }
  const bool can_split_t1 =
      (t1_mode == "split_w1" || t1_mode == "split_w15") &&
      ws.mid_f16.buffer != nullptr &&
      ws.mid_f16.bytes >= U64(rows) * 11ULL * 640ULL * 2ULL &&
      ws.fused_sync.buffer != nullptr && ws.fused_sync.bytes >= 65536ULL;

  if (can_split_t1 && t1_mode == "split_w1") {
    // Wave 1b (co-dispatched 0 barrier alongside router_s1): shared SwiGLU + FWHT-64.
    auto &sh_up = e.emit(
        "moe_nax",
        "omlx_m5_moe11_mivfp4_gauss_q4_shared_swiglu_fwht_t128_a4_bt",
        {.width = U64(rows) * 128ULL, .height = 40ULL}, {.width = 128u},
        {norm, sgc, sgs, suc, sus, ws.mid_f16, ws.fused_sync, ws.mid_f32},
        std::optional<bool>{false});
    e.dynamic(sh_up, 8,
              words({f, h, U32(gw.padded_k), up_spad, up_smode, 512u, 10u,
                     fwht_flags, rows}),
              tok_w8);
    e.record_weight(shared_gw, f, h, "moe9_bt_v1",
                    "moe11_mivfp4_q4_v4_shared_swiglu_t128", {},
                    "legacy_route_v1", {}, false, explicit_t);
    e.record_weight(shared_uw, f, h, "moe9_bt_v1",
                    "moe11_mivfp4_q4_v4_shared_swiglu_t128", {},
                    "legacy_route_v1", {}, false, explicit_t);

    // Wave 1.5 (after router_s1 + shared_swiglu): 1-SG top-10 + softmax.
    auto &rt_d = e.emit(
        "moe_nax", "omlx_m5_moe11_q4_route_e512_only_bt",
        {.width = 32ULL, .height = rows}, {.width = 32u},
        {router_logits, route_ids, route_scores});
    e.dynamic(rt_d, 3,
              words({f, h, U32(gw.padded_k), up_spad, up_smode, 512u, 10u,
                     fwht_flags, rows}),
              tok_w8);

    // Wave 2: routed SwiGLU+FWHT64 without redundant top-k.
    emit_routed_notopk_up();
    e.record_weight(gw, f, h, "moe9_bt_v1",
                    "moe11_mivfp4_q4_v4_routed_notopk_t128", {},
                    "legacy_route_v1", {}, false, explicit_t);
    e.record_weight(uw, f, h, "moe9_bt_v1",
                    "moe11_mivfp4_q4_v4_routed_notopk_t128", {},
                    "legacy_route_v1", {}, false, explicit_t);
  } else if (can_split_t1) {
    // Wave 1.5 (co-dispatched 0 barrier): 1-SG top-10 + shared SwiGLU + FWHT-64.
    auto &rt_d = e.emit(
        "moe_nax", "omlx_m5_moe11_q4_route_e512_only_bt",
        {.width = 32ULL, .height = rows}, {.width = 32u},
        {router_logits, route_ids, route_scores});
    e.dynamic(rt_d, 3,
              words({f, h, U32(gw.padded_k), up_spad, up_smode, 512u, 10u,
                     fwht_flags, rows}),
              tok_w8);
    auto &sh_up = e.emit(
        "moe_nax",
        "omlx_m5_moe11_mivfp4_gauss_q4_shared_swiglu_fwht_t128_a4_bt",
        {.width = U64(rows) * 128ULL, .height = 40ULL}, {.width = 128u},
        {norm, sgc, sgs, suc, sus, ws.mid_f16, ws.fused_sync, ws.mid_f32},
        std::optional<bool>{false});
    e.dynamic(sh_up, 8,
              words({f, h, U32(gw.padded_k), up_spad, up_smode, 512u, 10u,
                     fwht_flags, rows}),
              tok_w8);
    e.record_weight(shared_gw, f, h, "moe9_bt_v1",
                    "moe11_mivfp4_q4_v4_shared_swiglu_t128", {},
                    "legacy_route_v1", {}, false, explicit_t);
    e.record_weight(shared_uw, f, h, "moe9_bt_v1",
                    "moe11_mivfp4_q4_v4_shared_swiglu_t128", {},
                    "legacy_route_v1", {}, false, explicit_t);

    // Wave 2: routed SwiGLU+FWHT64 without redundant top-k.
    emit_routed_notopk_up();
    e.record_weight(gw, f, h, "moe9_bt_v1",
                    "moe11_mivfp4_q4_v4_routed_notopk_t128", {},
                    "legacy_route_v1", {}, false, explicit_t);
    e.record_weight(uw, f, h, "moe9_bt_v1",
                    "moe11_mivfp4_q4_v4_routed_notopk_t128", {},
                    "legacy_route_v1", {}, false, explicit_t);
  } else {
    // Unified 11-expert single-pass top-10 + SwiGLU + FWHT-64 -> mid_f32 (0 atomics, 4-way MLP).
    auto &up_d = e.emit(
        "moe_nax",
        "omlx_m5_moe11_mivfp4_gauss_q4_u11_topk_swiglu_fwht_t512_bt",
        {.width = 10ULL * 512ULL, .height = U64(rows) * 11ULL}, {.width = 512u},
        {norm, router_logits, route_ids, route_scores, gw_c, gw_ms, sgc, sgs,
         suc, sus, ws.mid_f32});
    e.dynamic(up_d, 11,
              words({f, h, U32(gw.padded_k), up_spad, up_smode, 512u, 10u,
                     fwht_flags, rows}),
              tok_w8);
    e.record_weight(gw, f, h, "moe9_bt_v1", "moe11_mivfp4_q4_v4_swiglu_fwht",
                    {}, "legacy_route_v1", {}, false, explicit_t);
    e.record_weight(uw, f, h, "moe9_bt_v1", "moe11_mivfp4_q4_v4_swiglu_fwht",
                    {}, "legacy_route_v1", {}, false, explicit_t);
    e.record_weight(shared_gw, f, h, "moe9_bt_v1",
                    "moe11_mivfp4_q4_v4_swiglu_fwht", {}, "legacy_route_v1", {},
                    false, explicit_t);
    e.record_weight(shared_uw, f, h, "moe9_bt_v1",
                    "moe11_mivfp4_q4_v4_swiglu_fwht", {}, "legacy_route_v1", {},
                    false, explicit_t);
  }

  // Wave 3: 11-SG parallel-expert zero-FWHT down_v4_par11_{r4_mlp4,r4,r8}.
  std::string_view par11_mode = "r4_mlp4";
  if (const char *env = std::getenv("OMLX_M5_FLASH_PAR11_MODE");
      env != nullptr && env[0] != '\0') {
    par11_mode = std::string_view(env);
  }
  const bool use_par11_r8 = (par11_mode == "r8");
  const bool use_par11_r4_mlp4 = (par11_mode != "r4" && par11_mode != "r8");
  const char *dn_fn =
      use_par11_r8
          ? ((dn_smode == 1u)
                 ? "omlx_m5_moe11_mivfp4_gauss_q4_down_v4_par11_miv_r8"
                 : "omlx_m5_moe11_mivfp4_gauss_q4_down_v4_par11_q8_r8")
          : (use_par11_r4_mlp4
                 ? ((dn_smode == 1u)
                        ? "omlx_m5_moe11_mivfp4_gauss_q4_down_v4_par11_miv_r4_mlp4"
                        : "omlx_m5_moe11_mivfp4_gauss_q4_down_v4_par11_q8_r4_mlp4")
                 : ((dn_smode == 1u)
                        ? "omlx_m5_moe11_mivfp4_gauss_q4_down_v4_par11_miv_r4"
                        : "omlx_m5_moe11_mivfp4_gauss_q4_down_v4_par11_q8_r4"));
  const U64 dn_tgs = use_par11_r8 ? U64((h + 7u) / 8u) : U64((h + 3u) / 4u);
  auto &dn_d = e.emit(
      "moe_nax", dn_fn, {.width = dn_tgs * 352ULL, .height = rows},
      {.width = 352u},
      {ws.mid_f32, route_ids, route_scores, shared_gate_logit, norm,
       moe_mivfp4_codes_plane(dw), moe_mivfp4_ms_plane(dw), sdc, sds,
       delta_out});
  e.dynamic(dn_d, 10,
            words({f, h, U32(dw.padded_k), dn_spad, dn_smode, 512u, 10u, 16u,
                   rows}),
            tok_w8);
  e.record_weight(dw, h, f, "moe9_bt_v1", "moe11_mivfp4_q4_v4_down", {},
                  "legacy_route_v1", {}, false, explicit_t);
  e.record_weight(shared_dw, h, f, "moe9_bt_v1", "moe11_mivfp4_q4_v4_down", {},
                  "legacy_route_v1", {}, false, explicit_t);
  return true;
}

// Empirical Apple10 M5 Ultra (80c) calibration: persistent spin-barrier
// moe9_fused regresses T=1 (+0.302 ms vs unfused moe9_bt_v1) and MTP verify
// T>=2 (6.8x slower due to register/spill throttling; _t256 hangs on 80c).
// Keep OFF by default; opt-in only via OMLX_M5_ENABLE_MOE9_FUSE=1.
inline bool moe9_fused_enabled() {
  if (const char *env = std::getenv("OMLX_M5_DISABLE_MOE9_FUSE");
      env != nullptr && std::string_view(env) == "1") {
    return false;
  }
  if (const char *env = std::getenv("OMLX_M5_ENABLE_MOE9_FUSE");
      env != nullptr && std::string_view(env) == "1") {
    return true;
  }
  return false;
}

inline bool moe9_fused_all_enabled() {
  if (!moe9_fused_enabled()) {
    return false;
  }
  if (const char *env = std::getenv("OMLX_M5_DISABLE_MOE9_FUSE_ALL");
      env != nullptr && std::string_view(env) == "1") {
    return false;
  }
  return true;
}

inline bool moe9_fused_use_t512() {
  if (const char *env = std::getenv("OMLX_M5_MOE9_FUSE_T512"); env != nullptr) {
    if (std::string_view(env) == "0") return false;
    if (std::string_view(env) == "1") return true;
  }
  return true;
}

// Physical-core clamp (immune to spoofed OMLX_M5_GPU_CORES on smaller GPUs):
inline U32 moe9_fused_physical_gpu_cores() noexcept {
#if defined(__APPLE__)
  static const U32 cached = []() noexcept -> U32 {
    CFMutableDictionaryRef matching = IOServiceMatching("AGXAccelerator");
    if (!matching) {
      return 0u;
    }
    io_iterator_t iter = 0;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, matching, &iter) !=
        KERN_SUCCESS) {
      return 0u;
    }
    U32 cores = 0u;
    while (io_object_t service = IOIteratorNext(iter)) {
      CFTypeRef prop = IORegistryEntryCreateCFProperty(
          service, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
      if (prop) {
        if (CFGetTypeID(prop) == CFNumberGetTypeID()) {
          int val = 0;
          if (CFNumberGetValue(static_cast<CFNumberRef>(prop), kCFNumberIntType,
                               &val) &&
              val > 0) {
            cores = static_cast<U32>(val);
          }
        }
        CFRelease(prop);
      }
      IOObjectRelease(service);
      if (cores > 0u) {
        break;
      }
    }
    IOObjectRelease(iter);
    return cores;
  }();
  return cached;
#else
  return 0u;
#endif
}

// Deadlock-free guarantee: grid_tgs is strictly clamped to
// [1, min(real_physical_AGX_gpu_cores, configured_cores, 80)].
// Returns 0 if physical GPU cores cannot be probed (forcing safe unfused fallback).
inline U32 moe9_fused_grid_tgs(U32 gpu_cores) {
  const U32 phys = moe9_fused_physical_gpu_cores();
  if (phys == 0u) {
    return 0u;
  }
  U32 max_safe = std::min<U32>(phys, 80u);
  if (gpu_cores > 0u) {
    max_safe = std::min<U32>(max_safe, gpu_cores);
  }
  if (const char *env = std::getenv("OMLX_M5_MOE9_FUSE_TGS");
      env != nullptr && *env != '\0') {
    const U32 req = U32(std::strtoul(env, nullptr, 10));
    if (req >= 1u) {
      return std::min(req, max_safe);
    }
  }
  return max_safe;
}

// Minimum bytes needed for sync_buf: 4096 barrier words (128 layers x 2 phases
// x 64B cache-line slots) + 1024 plan/tmp words = 20480 bytes (<= 32768 B).
inline constexpr U64 kMoe9FusedSyncMinBytes = 20480ULL;

// Option 2: 1-dispatch FULL MoE Mega-Kernel (Router + SharedGate + Top-K +
// SwiGLU + Down) for Qwen4 MIVFP4 (B=1..8 static or dynamic, -96 ICB barriers
// across 48L, cross-token weight sharing on T=2..8).
inline bool emit_moe9_mivfp4_fused_all_bt(
    Encoder &e, const MoeNaxWorkspace &ws,
    const MaterializedWeightView &router_w,
    const MaterializedWeightView *sgate_w, const MaterializedWeightView &gw,
    const MaterializedWeightView &uw, const MaterializedWeightView &dw,
    const MaterializedWeightView &shared_gw,
    const MaterializedWeightView &shared_uw,
    const MaterializedWeightView &shared_dw, const AffineNaxCache *affine_cache,
    Ref norm, Ref zero, Ref router_logits_out, Ref route_ids_out,
    Ref route_scores_out, Ref shared_gate_out, Ref delta_out, Ref sync_buf,
    U32 rows, U32 h, U32 f, U32 top_k, U32 num_experts, bool norm_topk_prob,
    bool qwen4_round, U32 layer_slot, U32 gpu_cores,
    std::optional<U32> explicit_t = {}, Ref fallback_mid = {}) {
  const bool coloc = is_moe_mivfp4_colocated_pair(gw, uw);
  const bool layout_compat =
      coloc ? is_moe_mivfp4_pretiled_layout(dw.layout)
            : (gw.layout == dw.layout);
  if (!moe9_fused_all_enabled() || rows > 8u || !sync_buf.buffer ||
      sync_buf.bytes < kMoe9FusedSyncMinBytes || gw.has_fwht64() ||
      gw.format != dw.format || !layout_compat || sgate_w == nullptr) {
    return false;
  }
  if (!can_moe9_router_qwen4_fused_bt(router_w, affine_cache, rows, h,
                                      num_experts, top_k) ||
      !can_moe9_shared_gate_fused_t1(*sgate_w, affine_cache, h) ||
      !can_moe9_mivfp4(ws, gw, uw, dw, shared_gw, shared_uw, shared_dw,
                       affine_cache, rows, h, f, f, top_k, num_experts,
                       fallback_mid)) {
    return false;
  }
  const Ref mid_buf = ws.active ? ws.mid_f16 : fallback_mid;
  if (!norm.buffer || norm.bytes < U64(rows) * U64(h) * 2ULL ||
      !router_logits_out.buffer ||
      router_logits_out.bytes < U64(rows) * U64(num_experts) * 2ULL ||
      !route_ids_out.buffer ||
      route_ids_out.bytes < U64(rows) * U64(top_k) * 4ULL ||
      !route_scores_out.buffer ||
      route_scores_out.bytes < U64(rows) * U64(top_k) * 2ULL ||
      !shared_gate_out.buffer ||
      shared_gate_out.bytes < U64(rows) * 2ULL || !delta_out.buffer ||
      delta_out.bytes < U64(rows) * U64(h) * 2ULL || !mid_buf.buffer ||
      mid_buf.bytes < U64(rows) * U64(top_k + 1u) * U64(f) * 2ULL) {
    return false;
  }

  // Resolve router weights
  U32 r_mode = 0u, r_pad_k = h, r_gs = 64u;
  U32 r_pad_n = (num_experts + 15u) & ~15u;
  Ref r_c = zero, r_a0 = zero, r_a1 = zero;
  if (router_w.format == "direct_bf16_v1") {
    r_mode = 0u;
    r_c = plane(router_w, "data");
  } else {
    r_gs = affine_nax_group_size(router_w.format);
    const TiledAffineWeight *tw =
        affine_cache ? affine_cache->find(router_w.object_id) : nullptr;
    if (tw && tw->bits == 8u && tw->bn == 16u && tw->n == num_experts &&
        tw->k == h) {
      r_mode = 1u;
      r_c = tw->codes;
      r_a0 = tw->sb;
      r_pad_n = tw->padded_n;
      r_gs |= 0x80000000u;
    } else if (is_oq_nax_pretiled_layout(router_w.layout)) {
      r_mode = 1u;
      r_c = plane(router_w, "nax_codes");
      r_a0 = plane(router_w, "nax_sb");
      if (is_oq_nax_lane_v2_layout(router_w.layout)) {
        r_gs |= 0x80000000u;
      }
    } else {
      r_mode = 2u;
      r_pad_k = U32(router_w.padded_k);
      r_c = plane(router_w, "code");
      r_a0 = plane(router_w, "scale");
      r_a1 = plane(router_w, "bias");
    }
  }

  // Resolve shared_gate weights
  U32 sg_mode = 0u, sg_pad_k = h, sg_gs = 64u, sg_pad_n = 16u;
  Ref sg_c = zero, sg_a0 = zero, sg_a1 = zero;
  if (sgate_w->format == "direct_bf16_v1") {
    sg_mode = 1u;
    sg_c = plane(*sgate_w, "data");
  } else {
    sg_gs = affine_nax_group_size(sgate_w->format);
    const TiledAffineWeight *tw =
        affine_cache ? affine_cache->find(sgate_w->object_id) : nullptr;
    if (tw && tw->bits == 8u && tw->bn == 16u && tw->n == 1u && tw->k == h) {
      sg_mode = 2u;
      sg_c = tw->codes;
      sg_a0 = tw->sb;
      sg_pad_n = tw->padded_n;
      sg_gs |= 0x80000000u;
    } else if (is_oq_nax_pretiled_layout(sgate_w->layout)) {
      sg_mode = 2u;
      sg_c = plane(*sgate_w, "nax_codes");
      sg_a0 = plane(*sgate_w, "nax_sb");
      sg_pad_n = 16u;
      if (is_oq_nax_lane_v2_layout(sgate_w->layout)) {
        sg_gs |= 0x80000000u;
      }
    } else {
      sg_mode = 3u;
      sg_pad_k = U32(sgate_w->padded_k);
      sg_c = plane(*sgate_w, "code");
      sg_a0 = plane(*sgate_w, "scale");
      sg_a1 = plane(*sgate_w, "bias");
    }
  }

  // Resolve shared expert weights
  const U32 cb = (gw.format == "mivfp4_gauss_g64_s16_v1") ? 1u : 0u;
  Ref sgc{}, sgs{}, suc{}, sus{}, sdc{}, sds{};
  U32 up_smode = 0u, u_smode = 0u, dn_smode = 0u;
  U32 up_spad = h, u_spad = h, dn_spad = f;
  (void)moe9_resolve_shared_mivfp4_or_q8(shared_gw, cb, affine_cache, f, h,
                                         &sgc, &sgs, &up_smode, &up_spad);
  (void)moe9_resolve_shared_mivfp4_or_q8(shared_uw, cb, affine_cache, f, h,
                                         &suc, &sus, &u_smode, &u_spad);
  (void)moe9_resolve_shared_mivfp4_or_q8(shared_dw, cb, affine_cache, h, f,
                                         &sdc, &sds, &dn_smode, &dn_spad);
  if (u_smode != up_smode || u_spad != up_spad) {
    return false;
  }

  const bool pretiled = is_moe_mivfp4_pretiled_layout(gw.layout) || coloc;
  const bool use_t512 = pretiled && moe9_fused_use_t512();
  const U32 tptg = use_t512 ? 512u : 256u;
  const U32 grid_tgs = moe9_fused_grid_tgs(gpu_cores);
  if (grid_tgs == 0u) {
    return false;
  }
  const Ref gw_c = moe_mivfp4_codes_plane(gw);
  const Ref gw_ms = moe_mivfp4_ms_plane(gw);
  const Ref uw_c = coloc ? gw_c : moe_mivfp4_codes_plane(uw);
  const Ref uw_ms = coloc ? gw_ms : moe_mivfp4_ms_plane(uw);
  const bool only_t1 = (rows == 1u);
  const std::string fn = "omlx_m5_moe9_" + moe_mivfp4_prefix(gw) +
                         (use_t512 ? "_all_fused_t512" : "_all_fused_t256") +
                         (only_t1 ? "_t1" : "_bt");
  const U32 flags = (dw.has_fwht64() ? 4u : 0u) |
                    (shared_dw.has_fwht64() ? 8u : 0u) |
                    (qwen4_round ? 16u : 0u) | (norm_topk_prob ? 32u : 0u);
  const std::optional<U32> tok_w21 =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>{21u};
  auto &d = e.emit(
      "moe_nax", fn, {.width = U64(grid_tgs) * U64(tptg), .height = 1u},
      {.width = tptg},
      {norm, r_c, r_a0, r_a1, sg_c, sg_a0, sg_a1,
       gw_c, gw_ms, uw_c, uw_ms,
       moe_mivfp4_codes_plane(dw), moe_mivfp4_ms_plane(dw),
       sgc, sgs, suc, sus, sdc, sds, router_logits_out, route_ids_out,
       route_scores_out, shared_gate_out, mid_buf, delta_out, sync_buf});
  e.dynamic(d, 26,
            words({f, h, U32(gw.padded_k), up_spad, up_smode,
                   U32(dw.padded_k), dn_spad, dn_smode, num_experts, top_k,
                   flags, layer_slot, grid_tgs, r_pad_k, r_gs, r_mode, r_pad_n,
                   sg_pad_k, sg_gs, sg_pad_n, sg_mode, rows}),
            tok_w21);

  e.record_weight(router_w, num_experts, h, "moe9_bt_v1",
                  "moe9_mivfp4_all_fused_router_bt_v2", {}, "legacy_route_v1",
                  {}, false, explicit_t);
  e.record_weight(*sgate_w, 1u, h, "moe9_bt_v1",
                  "moe9_mivfp4_all_fused_sgate_bt_v2", {}, "legacy_route_v1",
                  {}, false, explicit_t);
  e.record_weight(gw, f, h, "moe9_bt_v1", "moe9_mivfp4_all_fused_bt_v2", {},
                  "legacy_route_v1", {}, false, explicit_t);
  e.record_weight(uw, f, h, "moe9_bt_v1", "moe9_mivfp4_all_fused_bt_v2", {},
                  "legacy_route_v1", {}, false, explicit_t);
  e.record_weight(dw, h, f, "moe9_bt_v1", "moe9_mivfp4_all_fused_bt_v2", {},
                  "legacy_route_v1", {}, false, explicit_t);
  e.record_weight(shared_gw, f, h, "moe9_bt_v1", "moe9_mivfp4_all_fused_bt_v2",
                  {}, "legacy_route_v1", {}, false, explicit_t);
  e.record_weight(shared_uw, f, h, "moe9_bt_v1", "moe9_mivfp4_all_fused_bt_v2",
                  {}, "legacy_route_v1", {}, false, explicit_t);
  e.record_weight(shared_dw, h, f, "moe9_bt_v1", "moe9_mivfp4_all_fused_bt_v2",
                  {}, "legacy_route_v1", {}, false, explicit_t);
  return true;
}

// Option 1: 1-dispatch Fused SwiGLU + Down Mega-Kernel (+ residual / ADD_SQ)
// for Qwen4 (when router is separate) AND Qwen3.6-35B-A3B (256x8+1, B=1..8).
inline bool emit_moe9_mivfp4_fused_ffn_bt(
    Encoder &e, const MoeNaxWorkspace &ws, const MaterializedWeightView &gw,
    const MaterializedWeightView &uw, const MaterializedWeightView &dw,
    const MaterializedWeightView &shared_gw,
    const MaterializedWeightView &shared_uw,
    const MaterializedWeightView &shared_dw, const AffineNaxCache *affine_cache,
    Ref norm, Ref route_ids, Ref route_scores, Ref shared_gate_logit,
    Ref delta_out, Ref sync_buf, U32 rows, U32 h, U32 f, U32 layer_slot,
    U32 gpu_cores, std::optional<U32> explicit_t = {},
    Ref residual_add_in = {}, Ref rms_sq_buf = {}, U32 sq_slot = 0u,
    bool fuse_add_sq = false, U32 top_k = 8u, U32 num_experts = 256u,
    bool qwen4_round = false, Ref fallback_mid = {}) {
  const bool coloc = is_moe_mivfp4_colocated_pair(gw, uw);
  const bool layout_compat =
      coloc ? is_moe_mivfp4_pretiled_layout(dw.layout)
            : (gw.layout == dw.layout);
  if (!moe9_fused_enabled() || rows > 8u || !sync_buf.buffer ||
      sync_buf.bytes < kMoe9FusedSyncMinBytes || gw.format != dw.format ||
      !layout_compat) {
    return false;
  }
  if (!can_moe9_mivfp4(ws, gw, uw, dw, shared_gw, shared_uw, shared_dw,
                       affine_cache, rows, h, f, f, top_k, num_experts,
                       fallback_mid)) {
    return false;
  }
  const Ref mid_buf = ws.active ? ws.mid_f16 : fallback_mid;
  if (!norm.buffer || norm.bytes < U64(rows) * U64(h) * 2ULL ||
      !route_ids.buffer || route_ids.bytes < U64(rows) * U64(top_k) * 4ULL ||
      !route_scores.buffer ||
      route_scores.bytes < U64(rows) * U64(top_k) * 2ULL ||
      !shared_gate_logit.buffer ||
      shared_gate_logit.bytes < U64(rows) * 2ULL || !delta_out.buffer ||
      delta_out.bytes < U64(rows) * U64(h) * 2ULL || !mid_buf.buffer ||
      mid_buf.bytes < U64(rows) * U64(top_k + 1u) * U64(f) * 2ULL) {
    return false;
  }
  if (fuse_add_sq &&
      (!rms_sq_buf.buffer ||
       rms_sq_buf.bytes < U64(sq_slot * 8u + rows) * 8ULL)) {
    return false;
  }
  const bool add_res = (!fuse_add_sq && residual_add_in.buffer != nullptr);
  if (add_res && residual_add_in.bytes < U64(rows) * U64(h) * 2ULL) {
    return false;
  }

  const U32 cb = (gw.format == "mivfp4_gauss_g64_s16_v1") ? 1u : 0u;
  Ref sgc{}, sgs{}, suc{}, sus{}, sdc{}, sds{};
  U32 up_smode = 0u, u_smode = 0u, dn_smode = 0u;
  U32 up_spad = h, u_spad = h, dn_spad = f;
  (void)moe9_resolve_shared_mivfp4_or_q8(shared_gw, cb, affine_cache, f, h,
                                         &sgc, &sgs, &up_smode, &up_spad);
  (void)moe9_resolve_shared_mivfp4_or_q8(shared_uw, cb, affine_cache, f, h,
                                         &suc, &sus, &u_smode, &u_spad);
  (void)moe9_resolve_shared_mivfp4_or_q8(shared_dw, cb, affine_cache, h, f,
                                         &sdc, &sds, &dn_smode, &dn_spad);
  if (u_smode != up_smode || u_spad != up_spad) {
    return false;
  }

  const bool pretiled = is_moe_mivfp4_pretiled_layout(gw.layout) || coloc;
  const bool use_t512 = pretiled && moe9_fused_use_t512();
  const U32 tptg = use_t512 ? 512u : 256u;
  const U32 grid_tgs = moe9_fused_grid_tgs(gpu_cores);
  if (grid_tgs == 0u) {
    return false;
  }
  const Ref gw_c = moe_mivfp4_codes_plane(gw);
  const Ref gw_ms = moe_mivfp4_ms_plane(gw);
  const Ref uw_c = coloc ? gw_c : moe_mivfp4_codes_plane(uw);
  const Ref uw_ms = coloc ? gw_ms : moe_mivfp4_ms_plane(uw);
  const bool only_t1 = (rows == 1u);
  const std::string tag = use_t512 ? "_ffn_fused_t512" : "_ffn_fused_t256";
  const std::optional<U32> tok_w13 =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>{13u};
  const U32 q4_flag = qwen4_round ? 16u : 0u;

  if (fuse_add_sq) {
    const std::string fn = "omlx_m5_moe9_" + moe_mivfp4_prefix(gw) + tag +
                           (only_t1 ? "_add_sq_t1" : "_add_sq_bt");
    const U32 flags = (sq_slot << 8u) | (dw.has_fwht64() ? 4u : 0u) |
                      (shared_dw.has_fwht64() ? 8u : 0u) | q4_flag;
    auto &d = e.emit(
        "moe_nax", fn, {.width = U64(grid_tgs) * U64(tptg), .height = 1u},
        {.width = tptg},
        {norm, route_ids, route_scores, shared_gate_logit, norm,
         gw_c, gw_ms, uw_c, uw_ms,
         moe_mivfp4_codes_plane(dw), moe_mivfp4_ms_plane(dw),
         sgc, sgs, suc, sus, sdc, sds, mid_buf, delta_out, sync_buf,
         rms_sq_buf});
    e.dynamic(d, 21,
              words({f, h, U32(gw.padded_k), up_spad, up_smode,
                     U32(dw.padded_k), dn_spad, dn_smode, num_experts, top_k,
                     flags, layer_slot, grid_tgs, rows}),
              tok_w13);
  } else {
    const std::string fn = "omlx_m5_moe9_" + moe_mivfp4_prefix(gw) + tag +
                           (only_t1 ? "_t1" : "_bt");
    const Ref norm_or_res = add_res ? residual_add_in : norm;
    const U32 flags = (add_res ? 2u : 0u) | (dw.has_fwht64() ? 4u : 0u) |
                      (shared_dw.has_fwht64() ? 8u : 0u) | q4_flag;
    auto &d = e.emit(
        "moe_nax", fn, {.width = U64(grid_tgs) * U64(tptg), .height = 1u},
        {.width = tptg},
        {norm, route_ids, route_scores, shared_gate_logit, norm_or_res,
         gw_c, gw_ms, uw_c, uw_ms,
         moe_mivfp4_codes_plane(dw), moe_mivfp4_ms_plane(dw),
         sgc, sgs, suc, sus, sdc, sds, mid_buf, delta_out, sync_buf});
    e.dynamic(d, 20,
              words({f, h, U32(gw.padded_k), up_spad, up_smode,
                     U32(dw.padded_k), dn_spad, dn_smode, num_experts, top_k,
                     flags, layer_slot, grid_tgs, rows}),
              tok_w13);
  }

  const char *rtag =
      fuse_add_sq ? "moe9_mivfp4_ffn_fused_add_sq_bt_v2" : "moe9_mivfp4_ffn_fused_bt_v2";
  e.record_weight(gw, f, h, "moe9_bt_v1", rtag, {}, "legacy_route_v1", {},
                  false, explicit_t);
  e.record_weight(uw, f, h, "moe9_bt_v1", rtag, {}, "legacy_route_v1", {},
                  false, explicit_t);
  e.record_weight(dw, h, f, "moe9_bt_v1", rtag, {}, "legacy_route_v1", {},
                  false, explicit_t);
  e.record_weight(shared_gw, f, h, "moe9_bt_v1", rtag, {}, "legacy_route_v1",
                  {}, false, explicit_t);
  e.record_weight(shared_uw, f, h, "moe9_bt_v1", rtag, {}, "legacy_route_v1",
                  {}, false, explicit_t);
  e.record_weight(shared_dw, h, f, "moe9_bt_v1", rtag, {}, "legacy_route_v1",
                  {}, false, explicit_t);
  return true;
}

inline const char *qwen4_moe_oq_bt_suffix(U32 h, U32 f, U32 shared_f,
                                          U32 top_k,
                                          U32 num_experts) noexcept {
  if (h == 2560u && f == 640u && shared_f == 640u && top_k == 10u &&
      num_experts == 512u) {
    return "_h2560_f640_k10";
  }
  if (h == 2048u && f == 512u && shared_f == 512u && top_k == 8u &&
      num_experts == 256u) {
    return "_h2048_f512_k8";
  }
  return nullptr;
}

inline bool resolve_qwen4_moe_oq_shared_q8(
    const MaterializedWeightView &w, const AffineNaxCache *affine_cache, U32 n,
    U32 k, Ref *out_c, Ref *out_s, Ref *out_b, bool *out_nax_v2) {
  if ((w.format != "oq_affine_q8_g128_bf16_v1" &&
       w.format != "oq_affine_q8_g64_bf16_v1") ||
      w.parent_shape != std::vector<U64>{n, k}) {
    return false;
  }
  if (is_oq_nax_lane_v2_layout(w.layout)) {
    if (out_c) *out_c = plane(w, "nax_codes");
    if (out_s) *out_s = plane(w, "nax_sb");
    if (out_b) *out_b = plane(w, "nax_sb");
    if (out_nax_v2) *out_nax_v2 = true;
    return true;
  }
  if (w.layout == "oq_rowsplit_k128_v1" && w.padded_k == k) {
    if (out_c) *out_c = plane(w, "code");
    if (out_s) *out_s = plane(w, "scale");
    if (out_b) *out_b = plane(w, "bias");
    if (out_nax_v2) *out_nax_v2 = false;
    return true;
  }
  if (affine_cache != nullptr) {
    if (const auto *tw = affine_cache->find(w.object_id);
        tw != nullptr && tw->bits == 8u && tw->bn == 16u && tw->n == n &&
        tw->k == k) {
      if (out_c) *out_c = tw->codes;
      if (out_s) *out_s = tw->sb;
      if (out_b) *out_b = tw->sb;
      if (out_nax_v2) *out_nax_v2 = true;
      return true;
    }
  }
  return false;
}

inline bool can_qwen4_moe_oq_bt(
    const MaterializedWeightView &gw, const MaterializedWeightView &uw,
    const MaterializedWeightView &dw, const MaterializedWeightView &shared_gw,
    const MaterializedWeightView &shared_uw,
    const MaterializedWeightView &shared_dw, const AffineNaxCache *affine_cache,
    U32 rows, U32 h, U32 f, U32 shared_f, U32 top_k, U32 num_experts,
    Ref mid_buf, Ref shared_mid_buf, U32 max_allowed_rows = 0u) {
  const U32 max_rows =
      max_allowed_rows > 0u ? max_allowed_rows : q4_moe9_bt_max_rows(num_experts, h);
  if (!moe9_t1_enabled() || (rows >= 2u && !moe9_bt_enabled()) || rows < 1u ||
      rows > max_rows ||
      qwen4_moe_oq_bt_suffix(h, f, shared_f, top_k, num_experts) == nullptr ||
      !mid_buf.buffer ||
      mid_buf.bytes < U64(rows) * U64(top_k) * U64(f) * 2ULL ||
      !shared_mid_buf.buffer ||
      shared_mid_buf.bytes < U64(rows) * U64(f) * 2ULL) {
    return false;
  }
  const auto matches_routed = [](const MaterializedWeightView &v,
                                 const std::vector<U64> &shape) {
    return v.format == "oq_affine_q4_g64_bf16_v1" && v.parent_shape == shape &&
           v.padded_k == shape.back() &&
           v.layout == "oq_expert_rowsplit_k128_v1";
  };
  if (!matches_routed(gw, {num_experts, f, h}) ||
      !matches_routed(uw, {num_experts, f, h}) ||
      !matches_routed(dw, {num_experts, h, f}) ||
      shared_gw.format != shared_uw.format ||
      gw.has_fwht64() != uw.has_fwht64() ||
      gw.has_fwht64() != shared_gw.has_fwht64() ||
      gw.has_fwht64() != shared_uw.has_fwht64()) {
    return false;
  }
  bool g_nax = false, u_nax = false, d_nax = false;
  if (!resolve_qwen4_moe_oq_shared_q8(shared_gw, affine_cache, f, h, nullptr,
                                      nullptr, nullptr, &g_nax) ||
      !resolve_qwen4_moe_oq_shared_q8(shared_uw, affine_cache, f, h, nullptr,
                                      nullptr, nullptr, &u_nax) ||
      !resolve_qwen4_moe_oq_shared_q8(shared_dw, affine_cache, h, f, nullptr,
                                      nullptr, nullptr, &d_nax)) {
    return false;
  }
  return g_nax == u_nax;
}

inline bool emit_qwen4_moe_oq_bt(
    Encoder &e, const MaterializedWeightView &gw,
    const MaterializedWeightView &uw, const MaterializedWeightView &dw,
    const MaterializedWeightView &shared_gw,
    const MaterializedWeightView &shared_uw,
    const MaterializedWeightView &shared_dw, const AffineNaxCache *affine_cache,
    Ref swiglu_in, Ref route_ids, Ref route_scores, Ref shared_gate_logit,
    Ref mid_buf, Ref shared_mid_buf, Ref delta_out, U32 rows, U32 h, U32 f,
    U32 shared_f, U32 top_k, U32 num_experts,
    std::optional<U32> explicit_t = {}, U32 max_allowed_rows = 0u) {
  if (!can_qwen4_moe_oq_bt(gw, uw, dw, shared_gw, shared_uw, shared_dw,
                           affine_cache, rows, h, f, shared_f, top_k,
                           num_experts, mid_buf, shared_mid_buf,
                           max_allowed_rows)) {
    return false;
  }
  const char *sfx = qwen4_moe_oq_bt_suffix(h, f, shared_f, top_k, num_experts);
  Ref sgc{}, sgs{}, sgb{}, suc{}, sus{}, sub{}, sdc{}, sds{}, sdb{};
  bool up_nax_v2 = false, u_nax_v2 = false, dn_nax_v2 = false;
  (void)resolve_qwen4_moe_oq_shared_q8(shared_gw, affine_cache, f, h, &sgc,
                                       &sgs, &sgb, &up_nax_v2);
  (void)resolve_qwen4_moe_oq_shared_q8(shared_uw, affine_cache, f, h, &suc,
                                       &sus, &sub, &u_nax_v2);
  (void)resolve_qwen4_moe_oq_shared_q8(shared_dw, affine_cache, h, f, &sdc,
                                       &sds, &sdb, &dn_nax_v2);
  const U32 flags =
      (shared_gw.format == "oq_affine_q8_g64_bf16_v1" ? 1u : 0u) |
      (shared_dw.format == "oq_affine_q8_g64_bf16_v1" ? 2u : 0u) |
      (up_nax_v2 ? 4u : 0u) | (dn_nax_v2 ? 8u : 0u);
  const std::optional<U32> tok_w0 =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>{0u};

  auto &sw = e.emit(
      "qwen_forward", std::string("qwen4_moe_oq_swiglu_bt") + sfx,
      {.width = 64u, .height = U64(top_k + 1u) * (f / 4u), .depth = rows},
      {.width = 64u},
      {swiglu_in, route_ids, plane(gw, "base_code"), plane(gw, "scale"),
       plane(gw, "bias"), plane(uw, "base_code"), plane(uw, "scale"),
       plane(uw, "bias"), sgc, sgs, sgb, suc, sus, sub, mid_buf,
       shared_mid_buf});
  e.dynamic(sw, 16, words({rows, flags, 0u, 0u}), tok_w0);

  if (dw.has_fwht64()) {
    emit_fwht64_bf16(e, mid_buf, mid_buf, f, explicit_t, top_k);
  }
  if (shared_dw.has_fwht64()) {
    emit_fwht64_bf16(e, shared_mid_buf, shared_mid_buf, f, explicit_t, 1u);
  }

  auto &dn = e.emit(
      "qwen_forward", std::string("qwen4_moe_oq_down_bt") + sfx,
      {.width = 96u, .height = h / 8u, .depth = rows}, {.width = 96u},
      {mid_buf, shared_mid_buf, route_ids, route_scores, shared_gate_logit,
       plane(dw, "base_code"), plane(dw, "scale"), plane(dw, "bias"), sdc, sds,
       sdb, delta_out});
  e.dynamic(dn, 12, words({rows, flags, 0u, 0u}), tok_w0);

  const char *rtag = "qwen4_moe_oq_bt_v2";
  e.record_weight(gw, f, h, "moe9_bt_v1", rtag, {}, "legacy_route_v1", {},
                  false, explicit_t);
  e.record_weight(uw, f, h, "moe9_bt_v1", rtag, {}, "legacy_route_v1", {},
                  false, explicit_t);
  e.record_weight(dw, h, f, "moe9_bt_v1", rtag, {}, "legacy_route_v1", {},
                  false, explicit_t);
  e.record_weight(shared_gw, f, h, "moe9_bt_v1", rtag, {}, "legacy_route_v1",
                  {}, false, explicit_t);
  e.record_weight(shared_uw, f, h, "moe9_bt_v1", rtag, {}, "legacy_route_v1",
                  {}, false, explicit_t);
  e.record_weight(shared_dw, h, f, "moe9_bt_v1", rtag, {}, "legacy_route_v1",
                  {}, false, explicit_t);
  return true;
}

} // namespace omlx::m5::detail::forward
