#pragma once

#include "affine_nax_cache.h"
#include "mxfp4_nax_cache.h"
#include "nax_common.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace omlx::m5::detail::forward {

inline constexpr U32 kW4A8DefaultMinTokens = 48U;

[[nodiscard]] inline U32 w4a8_nax_mp(U32 t) noexcept {
  return ((t + 63u) / 64u) * 64u;
}

[[nodiscard]] inline U32 w4a8_nax_min_tokens() noexcept {
  if (const char *env = std::getenv("OMLX_M5_W4A8_MIN_TOKENS")) {
    const unsigned long parsed = std::strtoul(env, nullptr, 10);
    if (parsed >= 1UL && parsed <= 4096UL) {
      return static_cast<U32>(parsed);
    }
  }
  return kW4A8DefaultMinTokens;
}

// [MODEL:Qwen4-35B-A3B] Support model-gated default_on while honoring explicit OMLX_M5_W4A8_DOWN_PROJ=0|1 overrides.
[[nodiscard]] inline bool w4a8_down_proj_enabled(bool default_on = false) noexcept {
  if (const char *env = std::getenv("OMLX_M5_W4A8_DOWN_PROJ")) {
    const std::string_view sv(env);
    if (sv == "0" || sv == "false" || sv == "FALSE" || sv == "off" ||
        sv == "OFF") {
      return false;
    }
    if (sv == "1" || sv == "true" || sv == "TRUE" || sv == "on" || sv == "ON") {
      return true;
    }
  }
  return default_on;
}

// Opt-in Apple10 native `int8_t x int4b_format` q4 channel (paired with q5/q6/q8 i8xi8 dual-channel).
// Default (`0`) uses the faster 2x 32x32x32 i8xi8 channel across all bit-widths (166-173 TFLOPS on M5U).
[[nodiscard]] inline bool w4a8_oq4_int4b_enabled() noexcept {
  if (const char *env = std::getenv("OMLX_M5_OQ4_INT4B");
      env != nullptr && std::string_view(env) == "1") {
    return true;
  }
  return false;
}

[[nodiscard]] inline bool w4a8_nax_runtime_eligible(
    const MetalContext &ctx, const std::filesystem::path &libs) {
  return nax_apple10_eligible(ctx, libs, "omlx_m5_w4a8_nax.metallib",
                              "OMLX_M5_DISABLE_W4A8_NAX");
}

struct W4A8WorkspaceLayout {
  U32 mp = 0;
  U32 max_k = 0;
  U64 qa_bytes = 0;
  U64 sa_bytes = 0;
  U64 ra_bytes = 0;
  U64 total_bytes = 0;
};

[[nodiscard]] inline W4A8WorkspaceLayout
w4a8_nax_workspace_layout(U32 max_rows, U32 max_k) {
  const U32 mp = w4a8_nax_mp(max_rows);
  const U32 aligned_k = ((max_k + 63u) / 64u) * 64u;
  const U32 groups = aligned_k / 64u;
  const U64 qa_bytes = mul(U64(mp), U64(aligned_k));
  const U64 sa_bytes = mul(mul(U64(groups), U64(mp)), 4ULL);
  const U64 ra_bytes = sa_bytes;
  return {.mp = mp,
          .max_k = aligned_k,
          .qa_bytes = qa_bytes,
          .sa_bytes = sa_bytes,
          .ra_bytes = ra_bytes,
          .total_bytes = qa_bytes + sa_bytes + ra_bytes};
}

// Single-pass RMSNorm + GS64 INT8 dynamic quantization + Ra.
inline void emit_rmsnorm_a8_g64(Encoder &e, Ref input, Ref weight,
                                Ref opt_out_bf16, Ref qa_out, Ref sa_out,
                                Ref ra_out, U32 k, float eps,
                                float weight_offset, bool write_bf16 = false,
                                std::optional<U32> explicit_t = {},
                                std::optional<U32> mp_override = {},
                                bool fwht64 = false,
                                bool skip_ra = false) {
  if ((k % 64u) != 0u || k == 0u) {
    throw std::invalid_argument("emit_rmsnorm_a8_g64 requires k % 64 == 0");
  }
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 mp = mp_override.value_or(w4a8_nax_mp(t));
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() || t == 1u ? std::nullopt : std::optional<U32>(1u);
  const U32 flags =
      (write_bf16 ? 1u : 0u) | (fwht64 ? 2u : 0u) | (skip_ra ? 4u : 0u);
  auto &d = e.emit("w4a8_nax", "omlx_m5_rmsnorm_a8_g64",
                   {.width = 128u, .height = mp}, {.width = 128u},
                   {input, weight, opt_out_bf16, qa_out, sa_out, ra_out});
  e.dynamic(d, 6,
            words({k, t, mp, word(eps), word(weight_offset), flags}),
            tokens_patch);
}

// Single-pass Residual Add + RMSNorm + GS64 INT8 dynamic quantization + Ra.
inline void emit_add_rmsnorm_a8_g64(Encoder &e, Ref hidden, Ref delta,
                                    Ref weight, Ref opt_out_bf16, Ref qa_out,
                                    Ref sa_out, Ref ra_out, U32 k, float eps,
                                    float weight_offset,
                                    bool write_bf16 = false,
                                    std::optional<U32> explicit_t = {},
                                    std::optional<U32> mp_override = {},
                                    bool fwht64 = false,
                                    bool skip_ra = false) {
  if ((k % 64u) != 0u || k == 0u) {
    throw std::invalid_argument("emit_add_rmsnorm_a8_g64 requires k % 64 == 0");
  }
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 mp = mp_override.value_or(w4a8_nax_mp(t));
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() || t == 1u ? std::nullopt : std::optional<U32>(1u);
  const U32 flags =
      (write_bf16 ? 1u : 0u) | (fwht64 ? 2u : 0u) | (skip_ra ? 4u : 0u);
  auto &d = e.emit("w4a8_nax", "omlx_m5_add_rmsnorm_a8_g64",
                   {.width = 128u, .height = mp}, {.width = 128u},
                   {hidden, delta, weight, opt_out_bf16, qa_out, sa_out,
                    ra_out});
  e.dynamic(d, 7,
            words({k, t, mp, word(eps), word(weight_offset), flags}),
            tokens_patch);
}

// [MODEL:Muse-Glimmer-1.5-30B] Stage 3 (WI3.3): Fused Sandwich Norm
// (hidden += post_norm(delta) -> pre_norm(hidden) -> optional FWHT-64 -> INT8 g64).
inline void emit_sandwich_postnorm_add_prenorm_a8_g64(
    Encoder &e, Ref hidden, Ref delta, Ref post_weight, Ref pre_weight,
    Ref opt_out_bf16, Ref qa_out, Ref sa_out, Ref ra_out, U32 k,
    float post_eps, float post_off, float pre_eps, float pre_off,
    bool write_bf16 = false, std::optional<U32> explicit_t = {},
    std::optional<U32> mp_override = {}, bool fwht64 = false,
    bool skip_ra = false) {
  if ((k % 64u) != 0u || k == 0u) {
    throw std::invalid_argument(
        "emit_sandwich_postnorm_add_prenorm_a8_g64 requires k % 64 == 0");
  }
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 mp = mp_override.value_or(w4a8_nax_mp(t));
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() || t == 1u ? std::nullopt : std::optional<U32>(1u);
  const U32 flags =
      (write_bf16 ? 1u : 0u) | (fwht64 ? 2u : 0u) | (skip_ra ? 4u : 0u);
  auto &d = e.emit("w4a8_nax", "omlx_m5_sandwich_postnorm_add_prenorm_a8_g64",
                   {.width = 128u, .height = mp}, {.width = 128u},
                   {hidden, delta, post_weight, pre_weight, opt_out_bf16,
                    qa_out, sa_out, ra_out});
  e.dynamic(d, 8,
            words({k, t, mp, word(post_eps), word(post_off), word(pre_eps),
                   word(pre_off), flags}),
            tokens_patch);
}

// Standalone BF16 -> GS64 (Qa, Sa, Ra) quantization (e.g. Full-Attn mix -> o_proj).
inline void emit_quantize_a8_g64(Encoder &e, Ref input, Ref qa_out, Ref sa_out,
                                 Ref ra_out, U32 k,
                                 std::optional<U32> explicit_t = {},
                                 std::optional<U32> mp_override = {},
                                 bool fwht64 = false) {
  if ((k % 64u) != 0u || k == 0u) {
    throw std::invalid_argument("emit_quantize_a8_g64 requires k % 64 == 0");
  }
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 mp = mp_override.value_or(w4a8_nax_mp(t));
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(3u);
  const char *fn = fwht64 ? "omlx_m5_quantize_a8_g64_fwht64"
                          : "omlx_m5_quantize_a8_g64";
  auto &d = e.emit("w4a8_nax", fn,
                   {.width = U64(k / 64u) * 32u, .height = mp}, {.width = 32u},
                   {input, qa_out, sa_out, ra_out});
  e.dynamic(d, 4, words({k, mp, 0u, t}), tokens_patch);
}

// Single-pass GDN Stage 3: RMSNorm_128(inout_bf16) * SiLU(z) -> (Qa, Sa, Ra) + optional BF16.
inline void emit_gdn_norm_gate_inplace_a8_g64(
    Encoder &e, U32 capacity, U32 key_heads, U32 value_heads, U32 conv_width,
    Ref inout_bf16, Ref z, Ref norm_weight, Ref qa_out, Ref sa_out, Ref ra_out,
    float eps, bool write_bf16 = false, bool dynamic_tokens = true,
    std::optional<U32> mp_override = {}, bool fwht64 = false,
    bool skip_ra = false) {
  const U32 mp = mp_override.value_or(w4a8_nax_mp(capacity));
  const U64 total_heads = U64(mp) * U64(value_heads);
  const std::optional<U32> tok_word =
      dynamic_tokens ? std::optional<U32>{6U} : std::optional<U32>{};
  const U32 flags =
      (write_bf16 ? 1u : 0u) | (fwht64 ? 2u : 0u) | (skip_ra ? 4u : 0u);
  auto &d = e.emit(
      "w4a8_nax", "omlx_m5_gdn_chunk_norm_gate_inplace_a8_g64_c64",
      {.width = 128u, .height = (total_heads + 3u) / 4u}, {.width = 128u},
      {inout_bf16, z, norm_weight, qa_out, sa_out, ra_out});
  e.dynamic(d, 6,
            words({key_heads, value_heads, 128u, 128u, conv_width, 4u, capacity,
                   word(eps), mp, flags}),
            tok_word);
}

// Dense Affine W4A8 Linear (oQ4e q3/q4/q56/q8 x g64/g128, bns16/bns32, Dual-ANE row_offset).
inline void linear_affine_w4a8_nax(Encoder &e, const TiledAffineWeight &tw,
                                   Ref qa, Ref sa, Ref ra, Ref y,
                                   std::optional<U32> explicit_t = {},
                                   U32 row_offset = 0u, U32 out_stride = 0u,
                                   U32 slice_n = 0u,
                                   std::optional<U32> mp_override = {}) {
  if ((tw.k % 64u) != 0u || (row_offset % 64u) != 0u || row_offset >= tw.n) {
    throw std::invalid_argument(
        "linear_affine_w4a8_nax requires k % 64 == 0, row_offset % 64 == 0, row_offset < n");
  }
  const U32 eff_n = (slice_n > 0u) ? slice_n : (tw.n - row_offset);
  if (row_offset + eff_n > tw.n) {
    throw std::invalid_argument("linear_affine_w4a8_nax slice exceeds weight n");
  }
  const U32 eff_stride = (out_stride > 0u) ? out_stride : tw.n;
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 mp = mp_override.value_or(w4a8_nax_mp(t));
  const U32 eff_gs =
      (tw.group_size == 128u && (tw.k % 128u) == 0u) ? 128u : 64u;
  const std::string tag = (tw.bits == 4u && w4a8_oq4_int4b_enabled())
                              ? std::string("q4_int4b")
                              : affine_nax_mode_tag(tw.bits);
  const std::string fn = "omlx_m5_affine_w4a8_nax_" + tag + "_g" +
                         std::to_string(eff_gs) + "_bm64_bn64_bns" +
                         std::to_string(tw.bn) + "_sk1";
  const U32 x_tiles = (eff_n + 63u) / 64u;
  const U32 y_tiles = (t + 63u) / 64u;
  const MetalDispatchSize grid{.width = U64(x_tiles) * 128u, .height = y_tiles};
  const MetalDispatchSize threads{.width = 128u};
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(3u);
  if (!affine_nax_has_high_plane(tw.bits)) {
    auto &d = e.emit("w4a8_nax", fn, grid, threads,
                     {qa, sa, ra, tw.codes, tw.sb, y});
    e.dynamic(d, 6,
              words({eff_n, tw.k, mp, t, tw.padded_n, row_offset, eff_stride, 0u}),
              tokens_patch);
  } else {
    auto &d = e.emit("w4a8_nax", fn, grid, threads,
                     {qa, sa, ra, tw.codes, tw.high2, tw.sb, y});
    e.dynamic(d, 7,
              words({eff_n, tw.k, mp, t, tw.padded_n, row_offset, eff_stride, 0u}),
              tokens_patch);
  }
}

// Zero-copy 2- or 3-way sibling concat W4A8 Linear for homogeneous mivfp4
// (bn=16, each part n % 64 == 0, k % 64 == 0). Reads original materialized
// nax_codes/nax_ms planes with 0 B extra UMA.
inline void linear_mivfp4_w4a8_nax_concat3(
    Encoder &e, std::span<const TiledAffineWeight *const> parts, Ref qa, Ref sa,
    Ref y, std::optional<U32> explicit_t = {},
    std::optional<U32> mp_override = {}) {
  if (parts.size() < 2u || parts.size() > 3u) {
    throw std::invalid_argument(
        "linear_mivfp4_w4a8_nax_concat3 requires 2..3 parts");
  }
  const auto &p0 = *parts[0];
  const U32 k = p0.k;
  const U32 bits = p0.bits;
  if (!is_mivfp4_bits(bits) || (k % 64u) != 0u) {
    throw std::invalid_argument(
        "linear_mivfp4_w4a8_nax_concat3 requires mivfp4 and k % 64 == 0");
  }
  U32 ns[3] = {0u, 0u, 0u};
  U32 total_n = 0u;
  for (std::size_t i = 0; i < parts.size(); ++i) {
    const auto &pw = *parts[i];
    if (pw.bits != bits || pw.k != k || pw.bn != 16u || (pw.n % 64u) != 0u ||
        pw.padded_n != pw.n) {
      throw std::invalid_argument(
          "linear_mivfp4_w4a8_nax_concat3 requires homogeneous mivfp4 bn=16 n%64==0 parts");
    }
    ns[i] = pw.n;
    total_n += pw.n;
  }
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 mp = mp_override.value_or(w4a8_nax_mp(t));
  const std::string tag = affine_nax_mode_tag(bits);
  const std::string fn = "omlx_m5_affine_w4a8_nax_" + tag +
                         "_g64_concat3_bm64_bn64_bns16_sk1";
  const U32 x_tiles = total_n / 64u;
  const U32 y_tiles = (t + 63u) / 64u;
  const MetalDispatchSize grid{.width = U64(x_tiles) * 128u, .height = y_tiles};
  const MetalDispatchSize threads{.width = 128u};
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(5u);
  const auto &p1 = *parts[1];
  const auto &p2 = (parts.size() >= 3u) ? *parts[2] : p0;
  auto &d = e.emit("w4a8_nax", fn, grid, threads,
                   {qa, sa, p0.codes, p0.sb, p1.codes, p1.sb, p2.codes, p2.sb,
                    y});
  e.dynamic(d, 9, words({ns[0], ns[1], ns[2], k, mp, t, total_n, 0u}),
            tokens_patch);
}

// [MODEL:Qwen3.8-27B] Direct-dest 2..4-way hybrid (mivfp4 + q8) W4A8 Linear (0 concat_out / 0 split).
[[nodiscard]] inline bool w4a8_nax_hybrid_concat4_enabled() noexcept {
  if (const char *disable = std::getenv("OMLX_M5_DISABLE_W4A8_HYBRID_CONCAT4");
      disable && std::string_view(disable) == "1") {
    return false;
  }
  return true;
}

[[nodiscard]] inline bool w4a8_nax_hybrid_concat4_eligible(
    std::span<const TiledAffineWeight *const> parts,
    U32 *out_miv_bits = nullptr) noexcept {
  if (!w4a8_nax_hybrid_concat4_enabled() || parts.size() < 2u ||
      parts.size() > 4u || parts[0] == nullptr) {
    return false;
  }
  const U32 k = parts[0]->k;
  if ((k % 64u) != 0u || k == 0u) {
    return false;
  }
  U32 miv_bits = 0u;
  for (std::size_t i = 0; i < parts.size(); ++i) {
    const auto *pw = parts[i];
    if (pw == nullptr || pw->k != k || pw->bn != 16u || pw->group_size != 64u ||
        pw->n == 0u || pw->padded_n < pw->n) {
      return false;
    }
    if (is_mivfp4_bits(pw->bits)) {
      if (miv_bits == 0u) {
        miv_bits = pw->bits;
      } else if (pw->bits != miv_bits) {
        return false;
      }
    } else if (pw->bits != 8u) {
      return false;
    }
  }
  if (out_miv_bits) {
    *out_miv_bits = (miv_bits != 0u) ? miv_bits : 40u;
  }
  return true;
}

inline void linear_affine_w4a8_nax_hybrid_concat4(
    Encoder &e, std::span<const TiledAffineWeight *const> parts, Ref qa, Ref sa,
    Ref ra, std::span<const Ref> outs, std::optional<U32> explicit_t = {},
    std::optional<U32> mp_override = {}) {
  U32 miv_bits = 40u;
  if (parts.size() != outs.size() ||
      !w4a8_nax_hybrid_concat4_eligible(parts, &miv_bits)) {
    throw std::invalid_argument(
        "linear_affine_w4a8_nax_hybrid_concat4 geometry/format unsupported");
  }
  const U32 k = parts[0]->k;
  U32 n_arr[4] = {0u, 0u, 0u, 0u};
  U32 pn_arr[4] = {0u, 0u, 0u, 0u};
  U32 t_arr[4] = {0u, 0u, 0u, 0u};
  U32 modes = 0u;
  U32 total_x_tiles = 0u;
  const TiledAffineWeight *p_arr[4] = {parts[0], parts[0], parts[0], parts[0]};
  Ref y_arr[4] = {outs[0], outs[0], outs[0], outs[0]};
  for (std::size_t i = 0; i < parts.size(); ++i) {
    p_arr[i] = parts[i];
    y_arr[i] = outs[i];
    n_arr[i] = parts[i]->n;
    pn_arr[i] = parts[i]->padded_n;
    t_arr[i] = (parts[i]->n + 63u) / 64u;
    total_x_tiles += t_arr[i];
    if (parts[i]->bits == 8u) {
      modes |= (1u << i);
    }
  }
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 mp = mp_override.value_or(w4a8_nax_mp(t));
  const U32 y_tiles = (t + 63u) / 64u;
  const std::string tag = (miv_bits == 41u) ? "gauss" : "e2m1";
  const std::string fn = "omlx_m5_affine_w4a8_nax_hybrid_concat4_" + tag +
                         "_bm64_bn64_bns16_sk1";
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(15u);
  auto &d = e.emit("w4a8_nax", fn,
                   {.width = U64(total_x_tiles) * 128u, .height = y_tiles},
                   {.width = 128u},
                   {qa, sa, ra, p_arr[0]->codes, p_arr[0]->sb, p_arr[1]->codes,
                    p_arr[1]->sb, p_arr[2]->codes, p_arr[2]->sb,
                    p_arr[3]->codes, p_arr[3]->sb, y_arr[0], y_arr[1], y_arr[2],
                    y_arr[3]});
  e.dynamic(d, 15,
            words({n_arr[0], n_arr[1], n_arr[2], n_arr[3], pn_arr[0], pn_arr[1],
                   pn_arr[2], pn_arr[3], t_arr[0], t_arr[1], t_arr[2], t_arr[3],
                   modes, k, mp, t}),
            tokens_patch);
}

// Dense Affine W4A8 Fused Gate + Up + SwiGLU (BM=64, BN_out=64, BK=64, Dual-ANE row_offset).
inline void linear_affine_w4a8_nax_swiglu(Encoder &e,
                                          const TiledAffineWeight &gw,
                                          const TiledAffineWeight &uw,
                                          Ref qa, Ref sa, Ref ra, Ref y,
                                          std::optional<U32> explicit_t = {},
                                          U32 row_offset = 0u,
                                          U32 out_stride = 0u,
                                          U32 slice_n = 0u,
                                          std::optional<U32> mp_override = {}) {
  if (gw.n != uw.n || gw.k != uw.k || gw.bn != 16u || uw.bn != 16u ||
      (gw.k % 64u) != 0u || (row_offset % 64u) != 0u || row_offset >= gw.n) {
    throw std::invalid_argument(
        "linear_affine_w4a8_nax_swiglu requires matching bn=16 weights, k % 64 == 0, row_offset % 64 == 0");
  }
  const U32 eff_n = (slice_n > 0u) ? slice_n : (gw.n - row_offset);
  if (row_offset + eff_n > gw.n) {
    throw std::invalid_argument("linear_affine_w4a8_nax_swiglu slice exceeds weight n");
  }
  const U32 eff_stride = (out_stride > 0u) ? out_stride : gw.n;
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 mp = mp_override.value_or(w4a8_nax_mp(t));
  const U32 eff_gs = (gw.group_size == 128u && uw.group_size == 128u &&
                      (gw.k % 128u) == 0u)
                         ? 128u
                         : 64u;
  const std::string tag_g = affine_nax_mode_tag(gw.bits);
  const std::string tag_u = affine_nax_mode_tag(uw.bits);
  const bool use_q4_int4b =
      (gw.bits == 4u && uw.bits == 4u && w4a8_oq4_int4b_enabled());
  const std::string mode_tag =
      use_q4_int4b ? std::string("q4_int4b")
                   : ((tag_g == tag_u) ? tag_g : (tag_g + "_" + tag_u));
  const std::string fn = "omlx_m5_affine_w4a8_nax_" + mode_tag + "_g" +
                         std::to_string(eff_gs) +
                         "_swiglu_bm64_bn64_out64_sk1";
  const U32 x_tiles = (eff_n + 31u) / 32u;
  const U32 y_tiles = (t + 63u) / 64u;
  const MetalDispatchSize grid{.width = U64(x_tiles) * 128u, .height = y_tiles};
  const MetalDispatchSize threads{.width = 128u};
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(3u);
  if (!affine_nax_has_high_plane(gw.bits) &&
      !affine_nax_has_high_plane(uw.bits)) {
    auto &d = e.emit("w4a8_nax", fn, grid, threads,
                     {qa, sa, ra, gw.codes, gw.sb, uw.codes, uw.sb, y});
    e.dynamic(d, 8,
              words({eff_n, gw.k, mp, t, gw.padded_n, row_offset, eff_stride, 0u}),
              tokens_patch);
  } else {
    const Ref g_hi = gw.high2.buffer != nullptr ? gw.high2 : gw.codes;
    const Ref u_hi = uw.high2.buffer != nullptr ? uw.high2 : uw.codes;
    auto &d = e.emit("w4a8_nax", fn, grid, threads,
                     {qa, sa, ra, gw.codes, g_hi, gw.sb, uw.codes, u_hi,
                      uw.sb, y});
    e.dynamic(d, 10,
              words({eff_n, gw.k, mp, t, gw.padded_n, row_offset, eff_stride, 0u}),
              tokens_patch);
  }
}

// Mode B Dense Affine W4A8 Fused Gate + Up + SwiGLU + FWHT-64 + GS64 INT8 epilogue.
inline void linear_affine_w4a8_nax_swiglu_fwht64_a8(
    Encoder &e, const TiledAffineWeight &gw, const TiledAffineWeight &uw,
    Ref qa, Ref sa, Ref ra, Ref qa_out, Ref sa_out, Ref ra_out, Ref opt_y_bf16,
    bool also_write_bf16, std::optional<U32> explicit_t = {},
    U32 row_offset = 0u, U32 out_stride = 0u, U32 slice_n = 0u,
    std::optional<U32> mp_override = {}, bool skip_ra_out = false) {
  if (gw.n != uw.n || gw.k != uw.k || gw.bn != 16u || uw.bn != 16u ||
      (gw.k % 64u) != 0u || (gw.n % 64u) != 0u || (row_offset % 64u) != 0u ||
      row_offset >= gw.n) {
    throw std::invalid_argument(
        "linear_affine_w4a8_nax_swiglu_fwht64_a8 requires bn=16, k%64==0, n%64==0, row_offset%64==0");
  }
  const U32 eff_n = (slice_n > 0u) ? slice_n : (gw.n - row_offset);
  if (row_offset + eff_n > gw.n || (eff_n % 64u) != 0u) {
    throw std::invalid_argument(
        "linear_affine_w4a8_nax_swiglu_fwht64_a8 slice must be 64-aligned within n");
  }
  const U32 eff_stride = (out_stride > 0u) ? out_stride : gw.n;
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 mp = mp_override.value_or(w4a8_nax_mp(t));
  const U32 eff_gs = (gw.group_size == 128u && uw.group_size == 128u &&
                      (gw.k % 128u) == 0u)
                         ? 128u
                         : 64u;
  const std::string tag_g = affine_nax_mode_tag(gw.bits);
  const std::string tag_u = affine_nax_mode_tag(uw.bits);
  const bool use_q4_int4b =
      (gw.bits == 4u && uw.bits == 4u && w4a8_oq4_int4b_enabled());
  const std::string mode_tag =
      use_q4_int4b ? std::string("q4_int4b")
                   : ((tag_g == tag_u) ? tag_g : (tag_g + "_" + tag_u));
  const bool use_bm32 =
      (gw.bits == 41u && uw.bits == 41u && eff_gs == 64u && !use_q4_int4b &&
       t <= 1024u && eff_n <= 640u &&
       !env_flag_enabled("OMLX_M5_DISABLE_W4A8_SWIGLU_BM32"));
  const std::string fn =
      use_bm32
          ? std::string(
                "omlx_m5_affine_w4a8_nax_mivfp4_gauss_g64_swiglu_bm32_bn64_out64_sk1_fwht64_a8")
          : ("omlx_m5_affine_w4a8_nax_" + mode_tag + "_g" +
             std::to_string(eff_gs) +
             "_swiglu_bm64_bn64_out64_sk1_fwht64_a8");
  const U32 x_tiles = eff_n / 64u;
  const U32 y_tiles =
      use_bm32 ? ((std::max(t, mp) + 31u) / 32u)
               : ((std::max(t, mp) + 63u) / 64u);
  const MetalDispatchSize grid{.width = U64(x_tiles) * 128u, .height = y_tiles};
  const MetalDispatchSize threads{.width = 128u};
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(3u);
  const U32 flags = (also_write_bf16 ? 1u : 0u) | (skip_ra_out ? 2u : 0u);
  if (!affine_nax_has_high_plane(gw.bits) &&
      !affine_nax_has_high_plane(uw.bits)) {
    auto &d = e.emit("w4a8_nax", fn, grid, threads,
                     {qa, sa, ra, gw.codes, gw.sb, uw.codes, uw.sb, qa_out,
                      sa_out, ra_out, opt_y_bf16});
    e.dynamic(d, 11,
              words({eff_n, gw.k, mp, t, gw.padded_n, row_offset, eff_stride,
                     flags}),
              tokens_patch);
  } else {
    const Ref g_hi = gw.high2.buffer != nullptr ? gw.high2 : gw.codes;
    const Ref u_hi = uw.high2.buffer != nullptr ? uw.high2 : uw.codes;
    auto &d = e.emit("w4a8_nax", fn, grid, threads,
                     {qa, sa, ra, gw.codes, g_hi, gw.sb, uw.codes, u_hi, uw.sb,
                      qa_out, sa_out, ra_out, opt_y_bf16});
    e.dynamic(d, 13,
              words({eff_n, gw.k, mp, t, gw.padded_n, row_offset, eff_stride,
                     flags}),
              tokens_patch);
  }
}

// Dense MXFP4 W4A8 Linear (k_sub=32, bns16/bns32, Dual-ANE row_offset).
inline void linear_mxfp4_w4a8_nax(Encoder &e, const TiledMxfp4Weight &tw,
                                  Ref qa, Ref sa, Ref y,
                                  std::optional<U32> explicit_t = {},
                                  U32 row_offset = 0u, U32 out_stride = 0u,
                                  U32 slice_n = 0u,
                                  std::optional<U32> mp_override = {}) {
  if ((tw.k % 128u) != 0u || (row_offset % 64u) != 0u || row_offset >= tw.n) {
    throw std::invalid_argument(
        "linear_mxfp4_w4a8_nax requires k % 128 == 0, row_offset % 64 == 0, row_offset < n");
  }
  const U32 eff_n = (slice_n > 0u) ? slice_n : (tw.n - row_offset);
  if (row_offset + eff_n > tw.n) {
    throw std::invalid_argument("linear_mxfp4_w4a8_nax slice exceeds weight n");
  }
  const U32 eff_stride = (out_stride > 0u) ? out_stride : tw.n;
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 mp = mp_override.value_or(w4a8_nax_mp(t));
  const std::string fn = "omlx_m5_mxfp4_w4a8_nax_bm64_bn64_bns" +
                         std::to_string(tw.bn) + "_sk1";
  const U32 x_tiles = (eff_n + 63u) / 64u;
  const U32 y_tiles = (t + 63u) / 64u;
  const MetalDispatchSize grid{.width = U64(x_tiles) * 128u, .height = y_tiles};
  const MetalDispatchSize threads{.width = 128u};
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(3u);
  auto &d = e.emit("w4a8_nax", fn, grid, threads,
                   {qa, sa, tw.codes, tw.scales, y});
  e.dynamic(d, 5,
            words({eff_n, tw.k, mp, t, tw.padded_n, row_offset, eff_stride, 0u}),
            tokens_patch);
}

// Dense MXFP4 W4A8 Fused Gate + Up + SwiGLU (BM=64, BN_out=64, k_sub=32, Dual-ANE row_offset).
inline void linear_mxfp4_w4a8_nax_swiglu(Encoder &e,
                                         const TiledMxfp4Weight &gw,
                                         const TiledMxfp4Weight &uw,
                                         Ref qa, Ref sa, Ref y,
                                         std::optional<U32> explicit_t = {},
                                         U32 row_offset = 0u,
                                         U32 out_stride = 0u,
                                         U32 slice_n = 0u,
                                         std::optional<U32> mp_override = {}) {
  if (gw.n != uw.n || gw.k != uw.k || gw.bn != 16u || uw.bn != 16u ||
      (gw.k % 128u) != 0u || (row_offset % 64u) != 0u || row_offset >= gw.n) {
    throw std::invalid_argument(
        "linear_mxfp4_w4a8_nax_swiglu requires matching bn=16 weights, k % 128 == 0, row_offset % 64 == 0");
  }
  const U32 eff_n = (slice_n > 0u) ? slice_n : (gw.n - row_offset);
  if (row_offset + eff_n > gw.n) {
    throw std::invalid_argument("linear_mxfp4_w4a8_nax_swiglu slice exceeds weight n");
  }
  const U32 eff_stride = (out_stride > 0u) ? out_stride : gw.n;
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 mp = mp_override.value_or(w4a8_nax_mp(t));
  const U32 x_tiles = (eff_n + 31u) / 32u;
  const U32 y_tiles = (t + 63u) / 64u;
  const MetalDispatchSize grid{.width = U64(x_tiles) * 128u, .height = y_tiles};
  const MetalDispatchSize threads{.width = 128u};
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(3u);
  auto &d = e.emit("w4a8_nax",
                   "omlx_m5_mxfp4_w4a8_nax_swiglu_bm64_bn64_out64_sk1",
                   grid, threads,
                   {qa, sa, gw.codes, gw.scales, uw.codes, uw.scales, y});
  e.dynamic(d, 7,
            words({eff_n, gw.k, mp, t, gw.padded_n, row_offset, eff_stride, 0u}),
            tokens_patch);
}

// Mode B Dense MXFP4 W4A8 Single-Pass Zero-DRAM Fused Gate + Up + SwiGLU + FWHT-64 + GS64 INT8.
inline void linear_mxfp4_w4a8_nax_swiglu_fwht64_a8(
    Encoder &e, const TiledMxfp4Weight &gw, const TiledMxfp4Weight &uw,
    Ref qa, Ref sa, Ref qa_out, Ref sa_out, Ref ra_out, Ref opt_y_bf16,
    bool also_write_bf16, std::optional<U32> explicit_t = {},
    U32 row_offset = 0u, U32 out_stride = 0u, U32 slice_n = 0u,
    std::optional<U32> mp_override = {}) {
  if (gw.n != uw.n || gw.k != uw.k || gw.bn != 16u || uw.bn != 16u ||
      (gw.k % 128u) != 0u || (gw.n % 64u) != 0u || (row_offset % 64u) != 0u ||
      row_offset >= gw.n) {
    throw std::invalid_argument(
        "linear_mxfp4_w4a8_nax_swiglu_fwht64_a8 requires bn=16, k%128==0, n%64==0, row_offset%64==0");
  }
  const U32 eff_n = (slice_n > 0u) ? slice_n : (gw.n - row_offset);
  if (row_offset + eff_n > gw.n || (eff_n % 64u) != 0u) {
    throw std::invalid_argument(
        "linear_mxfp4_w4a8_nax_swiglu_fwht64_a8 slice must be 64-aligned within n");
  }
  const U32 eff_stride = (out_stride > 0u) ? out_stride : gw.n;
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 mp = mp_override.value_or(w4a8_nax_mp(t));
  const U32 x_tiles = eff_n / 64u;
  const U32 y_tiles = (std::max(t, mp) + 63u) / 64u;
  const MetalDispatchSize grid{.width = U64(x_tiles) * 128u, .height = y_tiles};
  const MetalDispatchSize threads{.width = 128u};
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(3u);
  const U32 flags = also_write_bf16 ? 1u : 0u;
  auto &d = e.emit(
      "w4a8_nax",
      "omlx_m5_mxfp4_w4a8_nax_swiglu_bm64_bn64_out64_sk1_fwht64_a8",
      grid, threads,
      {qa, sa, gw.codes, gw.scales, uw.codes, uw.scales, qa_out, sa_out, ra_out,
       opt_y_bf16});
  e.dynamic(d, 10,
            words({eff_n, gw.k, mp, t, gw.padded_n, row_offset, eff_stride,
                   flags}),
            tokens_patch);
}

// Single-pass Qwen4 4-stream HC [Write+]GroupNorm -> BF16 hc_normed + GS64 INT8 (Qa, Sa, Ra).
inline void emit_qwen4_group_norm_a8_g64(
    Encoder &e, bool deferred, Ref hc_x, Ref branch, Ref inject, Ref weight,
    Ref y_bf16, Ref qa_out, Ref sa_out, Ref ra_out, U32 h, U32 streams,
    float eps, bool fwht64, std::optional<U32> explicit_t = {},
    std::optional<U32> mp_override = {}) {
  if ((h % 64u) != 0u || h == 0u || streams == 0u) {
    throw std::invalid_argument(
        "emit_qwen4_group_norm_a8_g64 requires h % 64 == 0 and streams > 0");
  }
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 mp = mp_override.value_or(w4a8_nax_mp(t));
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(0u);
  const U32 flags = fwht64 ? 1u : 0u;
  if (deferred) {
    auto &d = e.emit("w4a8_nax", "omlx_m5_qwen4_write_group_norm_a8_g64",
                     {.width = 256u, .height = U64(mp) * U64(streams)},
                     {.width = 256u},
                     {hc_x, branch, inject, weight, y_bf16, qa_out, sa_out,
                      ra_out});
    e.dynamic(d, 8, words({t, h, streams, mp, word(eps), flags}), tokens_patch);
  } else {
    auto &d = e.emit("w4a8_nax", "omlx_m5_qwen4_group_norm_a8_g64",
                     {.width = 256u, .height = U64(mp) * U64(streams)},
                     {.width = 256u},
                     {hc_x, weight, y_bf16, qa_out, sa_out, ra_out});
    e.dynamic(d, 6, words({t, h, streams, mp, word(eps), flags}), tokens_patch);
  }
}

// Single-pass Qwen4 HC mix_activation -> optional BF16 hc_down + GS64 INT8 (Qa, Sa, Ra).
inline void emit_qwen4_mix_activation_a8_g64(
    Encoder &e, Ref hc_down, Ref qa_out, Ref sa_out, Ref ra_out, U32 rank,
    U32 streams, bool write_bf16, bool fwht64,
    std::optional<U32> explicit_t = {},
    std::optional<U32> mp_override = {}) {
  if ((rank % 64u) != 0u || rank == 0u || streams == 0u) {
    throw std::invalid_argument(
        "emit_qwen4_mix_activation_a8_g64 requires rank % 64 == 0");
  }
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 mp = mp_override.value_or(w4a8_nax_mp(t));
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(0u);
  const U32 flags = (write_bf16 ? 1u : 0u) | (fwht64 ? 2u : 0u);
  auto &d = e.emit("w4a8_nax", "omlx_m5_qwen4_mix_activation_a8_g64",
                   {.width = U64(rank / 64u) * 32u, .height = mp},
                   {.width = 32u}, {hc_down, qa_out, sa_out, ra_out});
  e.dynamic(d, 4, words({t, rank, streams, mp, flags}), tokens_patch);
}

// Single-pass Qwen4 HC stream mix -> BF16 norm + GS64 INT8 (Qa, Sa, Ra).
inline void emit_qwen4_mix_a8_g64(
    Encoder &e, Ref hc_up, Ref hc_normed, Ref norm_out, Ref qa_out, Ref sa_out,
    Ref ra_out, U32 h, U32 streams, bool fwht64,
    std::optional<U32> explicit_t = {},
    std::optional<U32> mp_override = {}) {
  if ((h % 64u) != 0u || h == 0u || streams == 0u) {
    throw std::invalid_argument(
        "emit_qwen4_mix_a8_g64 requires h % 64 == 0 and streams > 0");
  }
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 mp = mp_override.value_or(w4a8_nax_mp(t));
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(0u);
  const U32 flags = fwht64 ? 1u : 0u;
  auto &d = e.emit("w4a8_nax", "omlx_m5_qwen4_mix_a8_g64",
                   {.width = U64(h / 64u) * 32u, .height = mp},
                   {.width = 32u},
                   {hc_up, hc_normed, norm_out, qa_out, sa_out, ra_out});
  e.dynamic(d, 6, words({t, h, streams, mp, flags}), tokens_patch);
}

// Fused Qwen4 HC up_w (W4A8 NAX BM=32 BN=64 BK=64) + qwen4_mix[_a8_g64] (WI9.5b).
[[nodiscard]] inline const char *w4a8_nax_qwen4_up_mix_a8_kernel_name(
    const TiledAffineWeight &up_tw) noexcept {
  if (up_tw.bn != 16u || (up_tw.k % 64u) != 0u) {
    return nullptr;
  }
  if (up_tw.bits == 8u && up_tw.group_size == 64u) {
    return "omlx_m5_w4a8_nax_q8_g64_qwen4_up_mix_a8_bm32_bn64_bns16";
  }
  if (up_tw.bits == 41u) {
    return "omlx_m5_w4a8_nax_mivfp4_gauss_g64_qwen4_up_mix_a8_bm32_bn64_bns16";
  }
  return nullptr;
}

inline void emit_w4a8_nax_qwen4_up_mix_a8(
    Encoder &e, const TiledAffineWeight &up_tw, Ref qa_down, Ref sa_down,
    Ref ra_down, Ref hc_normed, Ref norm_out, Ref qa_out, Ref sa_out, Ref ra_out,
    U32 h, U32 streams, bool emit_a8, bool a8_fwht64, bool skip_ra = false,
    std::optional<U32> explicit_t = {}, std::optional<U32> mp_override = {}) {
  const char *fn = w4a8_nax_qwen4_up_mix_a8_kernel_name(up_tw);
  if (fn == nullptr || (h % 64u) != 0u || h == 0u || streams == 0u ||
      up_tw.n != streams * h) {
    throw std::invalid_argument(
        "emit_w4a8_nax_qwen4_up_mix_a8: incompatible geometry or weight format");
  }
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 mp = mp_override.value_or(w4a8_nax_mp(t));
  const U32 x_tiles = h / 64u;
  const U32 y_tiles = mp / 32u;
  const U32 flags =
      (emit_a8 ? 1u : 0u) | (a8_fwht64 ? 2u : 0u) | (skip_ra ? 4u : 0u);
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(0u);
  auto &d = e.emit("w4a8_nax", fn,
                   {.width = U64(x_tiles) * 128u, .height = U64(y_tiles)},
                   {.width = 128u},
                   {qa_down, sa_down, ra_down, up_tw.codes, up_tw.sb, hc_normed,
                    norm_out, qa_out, sa_out, ra_out});
  e.dynamic(d, 10,
            words({t, h, up_tw.k, streams, mp, up_tw.padded_n, flags, 0u}),
            tokens_patch);
}

// Fused Qwen4 HC down_w (MIVFP4 Gauss g64, BM=32 BN=64 BK=64) +
// qwen4_mix_activation + optional FWHT64 + GS64 A8 quant.
// Optional 2-pass Split-K (SK=2 or 4) for t<=1024 to eliminate wave starvation.
[[nodiscard]] inline U32 w4a8_nax_hc_down_sk() noexcept {
  if (const char *env = std::getenv("OMLX_M5_Q4_HC_DOWN_SK")) {
    const std::string_view sv(env);
    if (sv == "1") return 1u;
    if (sv == "2") return 2u;
    if (sv == "4") return 4u;
  }
  return 4u;
}

[[nodiscard]] inline const char *w4a8_nax_hc_down_mix_a8_kernel_name(
    const TiledAffineWeight &down_tw, U32 t) noexcept {
  if (down_tw.bits != 41u || down_tw.bn != 16u ||
      (down_tw.n % 64u) != 0u || (down_tw.k % 64u) != 0u || t > 1024u) {
    return nullptr;
  }
  return "omlx_m5_w4a8_nax_mivfp4_gauss_g64_hc_down_mix_a8_bm32_bn64_bns16";
}

[[nodiscard]] inline const char *w4a8_nax_hc_down_sk_kernel_name(
    const TiledAffineWeight &down_tw, U32 t) noexcept {
  if (w4a8_nax_hc_down_mix_a8_kernel_name(down_tw, t) == nullptr) {
    return nullptr;
  }
  return "omlx_m5_w4a8_nax_mivfp4_gauss_g64_hc_down_bm32_bn64_bns16_sk";
}

[[nodiscard]] inline const char *w4a8_nax_hc_down_sk_reduce_kernel_name() noexcept {
  return "omlx_m5_w4a8_nax_hc_down_sk_reduce_mix_a8";
}

inline void emit_w4a8_nax_hc_down_mix_a8(
    Encoder &e, const TiledAffineWeight &down_tw, Ref qa, Ref sa, Ref qa_out,
    Ref sa_out, Ref ra_out, U32 streams, bool a8_fwht64, bool skip_ra = false,
    std::optional<U32> explicit_t = {}, std::optional<U32> mp_override = {}) {
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const char *fn = w4a8_nax_hc_down_mix_a8_kernel_name(down_tw, t);
  if (fn == nullptr || streams == 0u) {
    throw std::invalid_argument(
        "emit_w4a8_nax_hc_down_mix_a8: incompatible geometry or weight format");
  }
  const U32 mp = mp_override.value_or(w4a8_nax_mp(t));
  const U32 bm = 32u;
  const U32 tptg = 128u;
  const U32 x_tiles = down_tw.n / 64u;
  const U32 y_tiles = mp / bm;
  const U32 flags = (a8_fwht64 ? 2u : 0u) | (skip_ra ? 4u : 0u);
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(0u);
  auto &d = e.emit("w4a8_nax", fn,
                   {.width = U64(x_tiles) * U64(tptg), .height = U64(y_tiles)},
                   {.width = U64(tptg)},
                   {qa, sa, down_tw.codes, down_tw.sb, qa_out, sa_out, ra_out});
  e.dynamic(d, 7,
            words({t, down_tw.n, down_tw.k, streams, mp, down_tw.padded_n,
                   flags, 1u}),
            tokens_patch);
}

inline void emit_w4a8_nax_hc_down_sk_mix_a8(
    Encoder &e, const TiledAffineWeight &down_tw, Ref qa, Ref sa,
    Ref partials_buf, Ref qa_out, Ref sa_out, Ref ra_out, U32 streams,
    U32 split_k, bool a8_fwht64, bool skip_ra = false,
    std::optional<U32> explicit_t = {}, std::optional<U32> mp_override = {}) {
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const char *fn = w4a8_nax_hc_down_sk_kernel_name(down_tw, t);
  if (fn == nullptr || streams == 0u || split_k < 2u ||
      (down_tw.k / 64u) < split_k ||
      partials_buf.bytes < mul(mul(U64(split_k), U64(t)), U64(down_tw.n) * 4ULL)) {
    throw std::invalid_argument(
        "emit_w4a8_nax_hc_down_sk_mix_a8: incompatible geometry, split_k, or partials");
  }
  const U32 mp = mp_override.value_or(w4a8_nax_mp(t));
  const U32 x_tiles = down_tw.n / 64u;
  const U32 y_tiles = (t + 31u) / 32u;
  const U32 flags = (a8_fwht64 ? 2u : 0u) | (skip_ra ? 4u : 0u);
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(0u);
  const auto params = words({t, down_tw.n, down_tw.k, streams, mp,
                             down_tw.padded_n, flags, split_k});
  auto &d0 = e.emit(
      "w4a8_nax", fn,
      {.width = U64(x_tiles) * 128u, .height = U64(y_tiles), .depth = split_k},
      {.width = 128u}, {qa, sa, down_tw.codes, down_tw.sb, partials_buf});
  e.dynamic(d0, 5, params, tokens_patch);
  auto &d1 = e.emit("w4a8_nax", w4a8_nax_hc_down_sk_reduce_kernel_name(),
                    {.width = U64(x_tiles) * 32u, .height = U64(mp)},
                    {.width = 32u}, {partials_buf, qa_out, sa_out, ra_out});
  e.dynamic(d1, 4, params, tokens_patch);
}

} // namespace omlx::m5::detail::forward
