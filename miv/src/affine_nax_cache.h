#pragma once

#include "nax_common.h"

#include <cstdlib>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace omlx::m5::detail::forward {

struct TiledAffineWeight {
  Ref codes;
  Ref high2; // valid when bits == 3 ("nax_high1"), 5, or 6 ("nax_high2")
  Ref sb;
  U32 n = 0;
  U32 k = 0;
  U32 bn = 16;
  U32 padded_n = 0;
  U32 split_k = 1;
  U32 bits = 4;       // 3, 4, 5, 6, or 8
  U32 group_size = 64; // 64 or 128
  Ref sb_tiled = {};
  Ref high1 = {};
};

inline bool affine_nax_has_high_plane(U32 bits);

// Returns a zero-copy row-tile-major slice [row_offset, row_offset + slice_n)
// from a TiledAffineWeight when codes and sb_tiled are both tile_n-outermost.
inline bool make_tiled_affine_row_slice(const TiledAffineWeight &tw,
                                        U32 row_offset, U32 slice_n,
                                        TiledAffineWeight *out) {
  if (out == nullptr || tw.bn == 0u || (row_offset % tw.bn) != 0u ||
      (slice_n % tw.bn) != 0u || slice_n == 0u ||
      row_offset + slice_n > tw.n || affine_nax_has_high_plane(tw.bits) ||
      tw.bits == 3u || tw.sb_tiled.buffer == nullptr || (tw.k % 64u) != 0u) {
    return false;
  }
  const U64 code_bytes_per_row =
      (tw.bits == 8u) ? U64(tw.k) : U64(tw.k / 2u);
  const U64 codes_off = U64(row_offset) * code_bytes_per_row;
  const U64 codes_len = U64(slice_n) * code_bytes_per_row;
  const U64 groups = U64(tw.k / 64u);
  const U64 sb_off = U64(row_offset / tw.bn) * groups * U64(tw.bn) * 4ULL;
  const U64 sb_len = U64(slice_n / tw.bn) * groups * U64(tw.bn) * 4ULL;
  if (codes_off + codes_len > tw.codes.bytes ||
      sb_off + sb_len > tw.sb_tiled.bytes) {
    return false;
  }
  *out = tw;
  out->n = slice_n;
  out->padded_n = slice_n;
  out->codes = Ref{tw.codes.buffer, tw.codes.offset + codes_off, codes_len};
  out->sb_tiled =
      Ref{tw.sb_tiled.buffer, tw.sb_tiled.offset + sb_off, sb_len};
  out->sb = Ref{};
  return true;
}

inline bool affine_nax_runtime_eligible(const MetalContext &ctx,
                                        const std::filesystem::path &libs) {
  return nax_library_available(ctx, libs, "omlx_m5_affine_nax.metallib",
                               "OMLX_M5_DISABLE_AFFINE_NAX");
}

inline constexpr bool is_mivfp4_bits(U32 bits) noexcept {
  return bits == 40u || bits == 41u;
}

inline U32 affine_nax_bits(std::string_view format) {
  if (format == "mivfp4_e2m1_g64_s16_v1") {
    return 40u;
  }
  if (format == "mivfp4_gauss_g64_s16_v1") {
    return 41u;
  }
  if (format == "oq_affine_q3_g64_bf16_v1" ||
      format == "oq_affine_q3_g128_bf16_v1") {
    return 3u;
  }
  if (format == "oq_affine_q4_g64_bf16_v1" ||
      format == "oq_affine_q4_g128_bf16_v1") {
    return 4u;
  }
  if (format == "oq_affine_q5_g64_bf16_v1" ||
      format == "oq_affine_q5_g128_bf16_v1") {
    return 5u;
  }
  if (format == "oq_affine_q6_g64_bf16_v1" ||
      format == "oq_affine_q6_g128_bf16_v1") {
    return 6u;
  }
  if (format == "oq_affine_q8_g64_bf16_v1" ||
      format == "oq_affine_q8_g128_bf16_v1") {
    return 8u;
  }
  return 0u;
}

inline U32 affine_nax_group_size(std::string_view format) {
  if (format.find("_g64_") != std::string_view::npos) {
    return 64u;
  }
  if (format.find("_g128_") != std::string_view::npos) {
    return 128u;
  }
  return 0u;
}

inline std::string affine_nax_mode_tag(U32 bits) {
  if (bits == 40u) return "mivfp4_e2m1";
  if (bits == 41u) return "mivfp4_gauss";
  if (bits == 3u) return "q3";
  if (bits == 4u) return "q4";
  if (bits == 8u) return "q8";
  return "q56";
}

inline bool affine_nax_has_high_plane(U32 bits) {
  return bits == 3u || bits == 5u || bits == 6u;
}

inline U64 affine_nax_code_bytes(U32 padded_n, U32 k, U32 bits) {
  if (bits == 3u) return mul(padded_n, k / 4u);
  if (bits == 8u) return mul(padded_n, k);
  return mul(padded_n, k / 2u);
}

inline U64 affine_nax_high_bytes(U32 padded_n, U32 k, U32 bits) {
  if (bits == 3u) return mul(padded_n, k / 8u);
  if (bits == 5u || bits == 6u) return mul(padded_n, k / 4u);
  return 0ULL;
}

inline bool is_oq_nax_tiled_v1_layout(std::string_view layout) noexcept {
  return layout == "oq_nax_tiled_g64_v1" || layout == "oq_nax_tiled_g128_v1";
}

inline bool is_oq_nax_lane_v2_layout(std::string_view layout) noexcept {
  return layout == "oq_nax_lane_g64_v2" || layout == "oq_nax_lane_g128_v2" ||
         layout == "mivfp4_nax_lane_g64_v2";
}

inline bool is_oq_nax_pretiled_layout(std::string_view layout) noexcept {
  return is_oq_nax_tiled_v1_layout(layout) ||
         is_oq_nax_lane_v2_layout(layout);
}

inline bool affine_nax_weight_eligible(const MaterializedWeightView &w) {
  const U32 bits = affine_nax_bits(w.format);
  const U32 gs = affine_nax_group_size(w.format);
  if (is_mivfp4_bits(bits)) {
    return gs == 64u &&
           (w.layout == "mivfp4_rowsplit_g64_v1" ||
            w.layout == "mivfp4_nax_lane_g64_v2") &&
           w.parent_shape.size() == 2 && w.row_count > 0 &&
           w.in_features >= 64u && (w.in_features % 64u) == 0u &&
           w.padded_k >= w.in_features && (w.padded_k % 64u) == 0u;
  }
  if (bits == 8u && gs == 64u) {
    return (w.layout == "oq_rowsplit_k128_v1" ||
            is_oq_nax_pretiled_layout(w.layout)) &&
           w.parent_shape.size() == 2 && w.row_count > 0 &&
           w.in_features >= 256u && (w.in_features % 64u) == 0u &&
           w.padded_k >= w.in_features && (w.padded_k % 64u) == 0u;
  }
  return bits != 0u && gs != 0u &&
         (w.layout == "oq_rowsplit_k128_v1" ||
          is_oq_nax_pretiled_layout(w.layout)) &&
         w.parent_shape.size() == 2 && w.row_count > 0 &&
         w.in_features >= 512 && (w.in_features % gs) == 0 &&
         (w.in_features % 64u) == 0 && w.padded_k >= w.in_features &&
         (w.padded_k % 128u) == 0;
}

inline U32 affine_nax_bn(U32 n) { return n >= 65536u ? 32u : 16u; }

inline U32 normalize_affine_nax_split_k(U32 target_slices) {
  if (target_slices >= 8u) return 8u;
  if (target_slices >= 4u) return 4u;
  if (target_slices >= 2u) return 2u;
  return 1u;
}

inline U32 affine_nax_split_k(U32 n, U32 k, U32 target_slices = 8u) {
  const U32 groups = k / 64u;
  const U32 base_sk = normalize_affine_nax_split_k(target_slices);
  U32 sk = (n >= 65536u) ? std::min<U32>(2u, base_sk) : base_sk;
  if (n < 65536u) {
    if (const char *env = std::getenv("OMLX_M5_AFFINE_NAX_SK")) {
      const U32 v = U32(std::strtoul(env, nullptr, 10));
      if (v == 1u || v == 2u || v == 4u || v == 8u) {
        sk = v;
      }
    }
  }
  while (sk > 1u && (sk > groups || (groups < 8u && (groups % sk) != 0u))) {
    sk /= 2u;
  }
  return sk;
}

inline U32 affine_nax_mp(U32 t) { return ((t + 7u) / 8u) * 8u; }

[[nodiscard]] inline bool mivfp4_direct_ms_enabled() noexcept {
  if (const char *env = std::getenv("OMLX_M5_DISABLE_MIVFP4_DIRECT_MS");
      env != nullptr && std::string_view(env) == "1") {
    return false;
  }
  return true;
}

[[nodiscard]] inline bool affine_nax_concat4_bm8_enabled() noexcept {
  if (const char *env = std::getenv("OMLX_M5_DISABLE_NAX_CONCAT4_BM8");
      env != nullptr && std::string_view(env) == "1") {
    return false;
  }
  return true;
}

[[nodiscard]] inline bool affine_nax_mivfp4_swiglu_bm32_enabled() noexcept {
  // M5 Ultra verified M=24/32: 78-GPR BM=16 2-pass (18.49 ms) beats 126-GPR
  // BM=32 1-pass (18.85 ms) via higher CU occupancy + SLC reuse; keep opt-in.
  if (const char *env = std::getenv("OMLX_M5_ENABLE_MIVFP4_SWIGLU_BM32");
      env != nullptr && std::string_view(env) == "1") {
    return true;
  }
  return false;
}

[[nodiscard]] inline bool affine_nax_mivfp4_fwht_bm16_hoist_enabled() noexcept {
  if (const char *env = std::getenv("OMLX_M5_DISABLE_MIVFP4_FWHT_BM16_HOIST");
      env != nullptr && std::string_view(env) == "1") {
    return false;
  }
  return true;
}

[[nodiscard]] inline bool affine_nax_inline_fwht_bm8_enabled() noexcept {
  if (const char *env = std::getenv("OMLX_M5_DISABLE_NAX_INLINE_FWHT_BM8");
      env != nullptr && std::string_view(env) == "1") {
    return false;
  }
  return true;
}

[[nodiscard]] inline bool affine_nax_q8_zram_bm16_enabled() noexcept {
  if (const char *env = std::getenv("OMLX_M5_DISABLE_Q8_ZRAM_BM16");
      env != nullptr && std::string_view(env) == "1") {
    return false;
  }
  return true;
}

[[nodiscard]] inline bool q4_s10_wide_verify_enabled() noexcept {
  if (const char *dis = std::getenv("OMLX_M5_DISABLE_Q4_S10_WIDE_VERIFY");
      dis != nullptr && std::string_view(dis) == "1") {
    return false;
  }
  return true;
}

// [MODEL:Qwen4-35B-A3B] Stage 5.5 R6 Target 1 rollback switch.
[[nodiscard]] inline bool q4_s10_r6_attn_opt_enabled() noexcept {
  if (const char *dis = std::getenv("OMLX_M5_DISABLE_Q4_S10_R6_ATTN_OPT");
      dis != nullptr && std::string_view(dis) == "1") {
    return false;
  }
  return true;
}

[[nodiscard]] inline bool
affine_nax_apple10_or_forced(const Encoder &e) noexcept {
  return e.metal_context().capabilities().device.nax_i8_fp8_layout_available;
}

class AffineNaxCache {
public:
  static constexpr bool kIncrementalOwnerCache = true;

  std::recursive_mutex &build_mutex() const noexcept { return build_mutex_; }

  void set_target_split_k(U32 target_slices) {
    std::lock_guard<std::recursive_mutex> lk(build_mutex_);
    target_split_k_ = normalize_affine_nax_split_k(target_slices);
  }

  void register_weight(const MaterializedWeightView &w, Ref zero) {
    std::lock_guard<std::recursive_mutex> lk(build_mutex_);
    if (!affine_nax_weight_eligible(w)) {
      return;
    }
    if (has_entry(w.object_id) || !seen_.insert(w.object_id).second) {
      return;
    }
    if (is_oq_nax_lane_v2_layout(w.layout)) {
      const U32 n = U32(w.row_count);
      const U32 k = U32(w.in_features);
      const U32 bn = affine_nax_bn(n);
      const U32 padded_n = ((n + bn - 1u) / bn) * bn;
      const U32 bits = affine_nax_bits(w.format);
      const U32 gs = affine_nax_group_size(w.format);
      Ref high = bits == 3u                     ? plane(w, "nax_high1")
                 : (bits == 5u || bits == 6u)   ? plane(w, "nax_high2")
                                                : zero;
      const Ref src_sb = plane(w, is_mivfp4_bits(bits) ? "nax_ms" : "nax_sb");
      Ref pre_sb_tiled{};
      for (const auto &pl : w.planes) {
        if ((pl.kind == "nax_sb_tiled" || pl.kind == "nax_ms_tiled") &&
            pl.buffer != nullptr && pl.bytes > 0) {
          pre_sb_tiled = Ref{pl.buffer, pl.offset, pl.bytes};
          break;
        }
      }
      pending_pretiled_.push_back(
          {w.object_id,
           TiledAffineWeight{plane(w, "nax_codes"), high, src_sb, n, k, bn,
                             padded_n,
                             affine_nax_split_k(n, k, target_split_k_), bits,
                             gs, pre_sb_tiled, {}}});
      if (pre_sb_tiled.buffer == nullptr &&
          !(is_mivfp4_bits(bits) && mivfp4_direct_ms_enabled())) {
        pending_sb_transposes_.push_back(
            {w.object_id, src_sb, padded_n, k / 64u, bn});
      }
      if (bits == 5u && high.buffer != nullptr) {
        pending_h1_compacts_.push_back(
            {w.object_id, high, mul(padded_n, k / 8u)});
      }
      return;
    }
    if (is_oq_nax_tiled_v1_layout(w.layout)) {
      const U32 n = U32(w.row_count);
      const U32 k = U32(w.in_features);
      const U32 bn = affine_nax_bn(n);
      const U32 padded_n = ((n + bn - 1u) / bn) * bn;
      const U32 bits = affine_nax_bits(w.format);
      const U32 gs = affine_nax_group_size(w.format);
      Ref high = bits == 3u                     ? plane(w, "nax_high1")
                 : (bits == 5u || bits == 6u)   ? plane(w, "nax_high2")
                                                : zero;
      const Ref src_sb = plane(w, is_mivfp4_bits(bits) ? "nax_ms" : "nax_sb");
      Ref pre_sb_tiled{};
      for (const auto &pl : w.planes) {
        if ((pl.kind == "nax_sb_tiled" || pl.kind == "nax_ms_tiled") &&
            pl.buffer != nullptr && pl.bytes > 0) {
          pre_sb_tiled = Ref{pl.buffer, pl.offset, pl.bytes};
          break;
        }
      }
      pending_v1_repacks_.push_back(
          {w.object_id, plane(w, "nax_codes"), high, src_sb, pre_sb_tiled, n, k,
           bn, padded_n, affine_nax_split_k(n, k, target_split_k_), bits, gs});
      if (pre_sb_tiled.buffer == nullptr &&
          !(is_mivfp4_bits(bits) && mivfp4_direct_ms_enabled())) {
        pending_sb_transposes_.push_back(
            {w.object_id, src_sb, padded_n, k / 64u, bn});
      }
      return;
    }
    pending_.push_back(w);
  }

  // Optional zero-ULP column concatenation helper for homogeneous sibling
  // projections sharing input x (where each non-final slice has row_count % 16 == 0).
  bool register_concat(U32 concat_id,
                       std::span<const MaterializedWeightView> parts,
                       bool allow_large_mivfp4 = false) {
    std::lock_guard<std::recursive_mutex> lk(build_mutex_);
    if (parts.size() < 2 || has_entry(concat_id) || seen_.contains(concat_id)) {
      return false;
    }
    const U32 k = U32(parts.front().in_features);
    const U32 bits = affine_nax_bits(parts.front().format);
    U32 gs = affine_nax_group_size(parts.front().format);
    U32 total_n = 0;
    for (std::size_t i = 0; i < parts.size(); ++i) {
      const auto &w = parts[i];
      if (!affine_nax_weight_eligible(w) || U32(w.in_features) != k ||
          affine_nax_bits(w.format) != bits ||
          w.has_fwht64() != parts.front().has_fwht64()) {
        return false;
      }
      if (i + 1 < parts.size() && (w.row_count % 16u) != 0u) {
        return false;
      }
      gs = std::min(gs, affine_nax_group_size(w.format));
      total_n += U32(w.row_count);
    }
    if (total_n >= 65536u) {
      return false;
    }
    // P3 Zero-Copy Concat: mivfp4 sibling projections with total_n > 256u
    // (QKV, GDN qkvzab, GDN qkvz) use zero-copy zram_concat4 (T=2..32) and
    // w4a8_concat3 (M>=48) directly over the original materialized weight
    // planes, eliminating ~1.4-2.1 GiB of duplicate runtime UMA copies.
    // Keep small <=256-row concats (e.g. GDN a+b = 96 rows, ~13 MiB total)
    // materialized so W4A8 can still fuse non-64-aligned small siblings, while
    // allowing DFlash2 to explicitly opt into 5-layer KV concat (~30 MiB).
    if (is_mivfp4_bits(bits) && total_n > 256u && !allow_large_mivfp4) {
      return false;
    }
    seen_.insert(concat_id);
    pending_concats_.push_back(
        {concat_id, {parts.begin(), parts.end()}, total_n, k, bits, gs});
    return true;
  }

  void build(const MetalContext &ctx, const std::filesystem::path &libs,
             Ref zero) {
    std::lock_guard<std::recursive_mutex> lk(build_mutex_);
    struct PendingResetGuard {
      AffineNaxCache *self;
      ~PendingResetGuard() {
        self->pending_.clear();
        self->pending_pretiled_.clear();
        self->pending_v1_repacks_.clear();
        self->pending_concats_.clear();
        self->pending_sb_transposes_.clear();
        self->pending_h1_compacts_.clear();
        self->seen_.clear();
      }
    } reset_guard{this};

    const bool has_row_exact =
        std::filesystem::exists(libs / "omlx_m5_row_exact.metallib");
    if (!has_row_exact) {
      pending_sb_transposes_.clear();
      pending_h1_compacts_.clear();
    }
    if (pending_.empty() && pending_v1_repacks_.empty() &&
        pending_concats_.empty() && pending_sb_transposes_.empty() &&
        pending_h1_compacts_.empty()) {
      if (!pending_pretiled_.empty()) {
        std::lock_guard<std::mutex> elk(entries_mutex_);
        for (auto &pp : pending_pretiled_) {
          entries_.try_emplace(
              pp.object_id,
              std::make_unique<TiledAffineWeight>(std::move(pp.weight)));
        }
      }
      return;
    }
    NaxSegmentArena arena;

    struct V1RepackPlan {
      U32 object_id = 0;
      Ref src_codes{};
      Ref src_high{};
      Ref src_sb{};
      Ref pre_sb_tiled{};
      U32 n = 0;
      U32 k = 0;
      U32 bn = 16;
      U32 padded_n = 0;
      U32 sk = 1;
      U32 bits = 4;
      U32 gs = 64;
      NaxSegmentArena::Placement codes;
      NaxSegmentArena::Placement high;
      NaxSegmentArena::Placement high1;
    };
    std::vector<V1RepackPlan> v1_plans;
    v1_plans.reserve(pending_v1_repacks_.size());
    for (const auto &pv : pending_v1_repacks_) {
      const U64 code_bytes = affine_nax_code_bytes(pv.padded_n, pv.k, pv.bits);
      NaxSegmentArena::Placement high_p{};
      if (affine_nax_has_high_plane(pv.bits)) {
        high_p = arena.plan_alloc(affine_nax_high_bytes(pv.padded_n, pv.k, pv.bits),
                                  "Affine NAX v1->lane_v2 high");
      }
      NaxSegmentArena::Placement high1_p{};
      if (has_row_exact && pv.bits == 5u) {
        high1_p = arena.plan_alloc(mul(pv.padded_n, pv.k / 8u),
                                   "Affine NAX v1->lane_v2 q5_high1");
      }
      v1_plans.push_back(
          {pv.object_id, pv.src_codes, pv.src_high, pv.src_sb, pv.pre_sb_tiled,
           pv.n, pv.k, pv.bn, pv.padded_n, pv.sk, pv.bits, pv.gs,
           arena.plan_alloc(code_bytes, "Affine NAX v1->lane_v2 codes"),
           high_p, high1_p});
    }

    struct PendingPlan {
      MaterializedWeightView weight;
      U32 n = 0;
      U32 k = 0;
      U32 bn = 16;
      U32 padded_n = 0;
      U32 sk = 1;
      U32 bits = 4;
      U32 gs = 64;
      NaxSegmentArena::Placement codes;
      NaxSegmentArena::Placement high;
      NaxSegmentArena::Placement sb;
      NaxSegmentArena::Placement sb_tiled;
      NaxSegmentArena::Placement high1;
    };
    std::vector<PendingPlan> plans;
    plans.reserve(pending_.size());
    for (const auto &w : pending_) {
      const U32 n = U32(w.row_count);
      const U32 k = U32(w.in_features);
      const U32 bn = affine_nax_bn(n);
      const U32 padded_n = ((n + bn - 1u) / bn) * bn;
      const U32 bits = affine_nax_bits(w.format);
      const U32 gs = affine_nax_group_size(w.format);
      const U64 code_bytes = affine_nax_code_bytes(padded_n, k, bits);
      const U64 sb_bytes = mul(mul(padded_n, k / 64u), 4u);
      NaxSegmentArena::Placement high_p{};
      if (affine_nax_has_high_plane(bits)) {
        high_p = arena.plan_alloc(affine_nax_high_bytes(padded_n, k, bits),
                                  "Affine NAX tiled high plane");
      }
      NaxSegmentArena::Placement sb_tiled_p{};
      NaxSegmentArena::Placement high1_p{};
      if (has_row_exact) {
        if (!(is_mivfp4_bits(bits) && mivfp4_direct_ms_enabled())) {
          sb_tiled_p = arena.plan_alloc(sb_bytes, "Affine NAX tiled sb_tiled");
        }
        if (bits == 5u) {
          high1_p = arena.plan_alloc(mul(padded_n, k / 8u),
                                     "Affine NAX tiled q5_high1");
        }
      }
      plans.push_back(
          {w, n, k, bn, padded_n, affine_nax_split_k(n, k, target_split_k_),
           bits, gs,
           arena.plan_alloc(code_bytes, "Affine NAX tiled codes"), high_p,
           arena.plan_alloc(sb_bytes, "Affine NAX tiled sb"), sb_tiled_p,
           high1_p});
    }

    struct SbTransposePlan {
      U32 object_id = 0;
      Ref src_sb{};
      U32 padded_n = 0;
      U32 groups = 0;
      U32 bn = 16;
      NaxSegmentArena::Placement sb_tiled;
    };
    std::vector<SbTransposePlan> sb_plans;
    struct H1CompactPlan {
      U32 object_id = 0;
      Ref src_high2{};
      U64 h1_bytes = 0;
      NaxSegmentArena::Placement high1;
    };
    std::vector<H1CompactPlan> h1_plans;
    if (has_row_exact) {
      sb_plans.reserve(pending_sb_transposes_.size());
      for (const auto &pt : pending_sb_transposes_) {
        const U64 sb_bytes = mul(mul(pt.padded_n, pt.groups), 4u);
        sb_plans.push_back(
            {pt.object_id, pt.src_sb, pt.padded_n, pt.groups, pt.bn,
             arena.plan_alloc(sb_bytes, "Affine NAX pretiled sb_tiled")});
      }
      h1_plans.reserve(pending_h1_compacts_.size());
      for (const auto &ph : pending_h1_compacts_) {
        if (ph.h1_bytes > 0ULL && (ph.h1_bytes % 4ULL) == 0ULL &&
            ph.src_high2.bytes >= ph.h1_bytes * 2ULL) {
          h1_plans.push_back(
              {ph.object_id, ph.src_high2, ph.h1_bytes,
               arena.plan_alloc(ph.h1_bytes, "Affine NAX pretiled q5_high1")});
        }
      }
    }

    struct ConcatPlan {
      U32 concat_id = 0;
      std::vector<MaterializedWeightView> parts;
      U32 total_n = 0;
      U32 k = 0;
      U32 padded_n = 0;
      U32 sk = 1;
      U32 bits = 4;
      U32 gs = 64;
      NaxSegmentArena::Placement codes;
      NaxSegmentArena::Placement high;
      NaxSegmentArena::Placement sb;
      NaxSegmentArena::Placement sb_tiled;
      NaxSegmentArena::Placement high1;
    };
    std::vector<ConcatPlan> cplans;
    cplans.reserve(pending_concats_.size());
    for (auto &cp : pending_concats_) {
      const U32 padded_n = ((cp.total_n + 15u) / 16u) * 16u;
      const U64 code_bytes = affine_nax_code_bytes(padded_n, cp.k, cp.bits);
      const U64 sb_bytes = mul(mul(padded_n, cp.k / 64u), 4u);
      NaxSegmentArena::Placement high_p{};
      if (affine_nax_has_high_plane(cp.bits)) {
        high_p = arena.plan_alloc(affine_nax_high_bytes(padded_n, cp.k, cp.bits),
                                  "Affine NAX concat high plane");
      }
      NaxSegmentArena::Placement sb_tiled_p{};
      NaxSegmentArena::Placement high1_p{};
      if (has_row_exact) {
        sb_tiled_p = arena.plan_alloc(sb_bytes, "Affine NAX concat sb_tiled");
        if (cp.bits == 5u) {
          high1_p = arena.plan_alloc(mul(padded_n, cp.k / 8u),
                                     "Affine NAX concat q5_high1");
        }
      }
      cplans.push_back(
          {cp.concat_id, std::move(cp.parts), cp.total_n, cp.k, padded_n,
           affine_nax_split_k(cp.total_n, cp.k, target_split_k_), cp.bits,
           cp.gs,
           arena.plan_alloc(code_bytes, "Affine NAX concat codes"), high_p,
           arena.plan_alloc(sb_bytes, "Affine NAX concat sb"), sb_tiled_p,
           high1_p});
    }

    const std::size_t base_seg = segments_.size();
    arena.materialize(ctx, segments_);

    auto src_base_plane = [&](const MaterializedWeightView &w, U32 bits) -> Ref {
      if (bits == 3u) return plane(w, "low_2bit");
      if (bits == 8u) return plane(w, "code");
      return plane(w, "base_code");
    };
    auto src_high_plane = [&](const MaterializedWeightView &w, U32 bits) -> Ref {
      if (bits == 3u || bits == 5u) return plane(w, "high_bit");
      if (bits == 6u) return plane(w, "high_2bit");
      return zero;
    };

    std::unordered_map<U32, std::unique_ptr<TiledAffineWeight>> staged;
    for (auto &pp : pending_pretiled_) {
      staged.emplace(pp.object_id,
                     std::make_unique<TiledAffineWeight>(std::move(pp.weight)));
    }

    static std::atomic<U64> repack_id{0};
    Encoder enc(ctx, libs, 1,
                "affine.nax.repack." + std::to_string(++repack_id));
    if (!plans.empty() || !v1_plans.empty() || !cplans.empty()) {
      enc.begin_stage("repack_affine_g64");
      for (const auto &vp : v1_plans) {
        const Ref dst_codes =
            NaxSegmentArena::resolve(segments_, vp.codes, base_seg);
        const Ref dst_high =
            affine_nax_has_high_plane(vp.bits)
                ? NaxSegmentArena::resolve(segments_, vp.high, base_seg)
                : zero;
        const Ref dst_high1 =
            (has_row_exact && vp.bits == 5u)
                ? NaxSegmentArena::resolve(segments_, vp.high1, base_seg)
                : Ref{};
        const U32 groups = vp.k / 64u;
        const U64 row_groups = mul(U64(vp.padded_n), U64(groups));
        auto &d = enc.emit(
            "affine_nax", "omlx_m5_repack_oq_v1_to_lane_v2",
            {.width = ((row_groups + 255ULL) / 256ULL) * 256ULL},
            {.width = 256u},
            {vp.src_codes, affine_nax_has_high_plane(vp.bits) ? vp.src_high : zero,
             dst_codes, dst_high});
        enc.dynamic(d, 4, words({U32(row_groups), vp.bits}));
        staged.emplace(
            vp.object_id,
            std::make_unique<TiledAffineWeight>(TiledAffineWeight{
                dst_codes, dst_high, vp.src_sb, vp.n, vp.k, vp.bn, vp.padded_n,
                vp.sk, vp.bits, vp.gs, vp.pre_sb_tiled, dst_high1}));
      }
      for (const auto &pp : plans) {
        const Ref dst_codes =
            NaxSegmentArena::resolve(segments_, pp.codes, base_seg);
        const Ref dst_sb = NaxSegmentArena::resolve(segments_, pp.sb, base_seg);
        const Ref dst_high =
            affine_nax_has_high_plane(pp.bits)
                ? NaxSegmentArena::resolve(segments_, pp.high, base_seg)
                : zero;
        const Ref dst_sb_tiled =
            (has_row_exact && pp.sb_tiled.bytes > 0ULL)
                ? NaxSegmentArena::resolve(segments_, pp.sb_tiled, base_seg)
                : Ref{};
        const Ref dst_high1 =
            (has_row_exact && pp.bits == 5u)
                ? NaxSegmentArena::resolve(segments_, pp.high1, base_seg)
                : Ref{};
        const U32 groups = pp.k / 64u;
        if (is_mivfp4_bits(pp.bits)) {
          const std::string fn = pp.bn == 32u ? "omlx_m5_repack_mivfp4_g64_bn32"
                                              : "omlx_m5_repack_mivfp4_g64_bn16";
          auto &d = enc.emit("affine_nax", fn,
                             {.width = groups, .height = pp.padded_n},
                             {.width = std::min(groups, 16u), .height = 16u},
                             {plane(pp.weight, "codes"), plane(pp.weight, "ms"),
                              dst_codes, dst_sb});
          enc.dynamic(d, 4,
                      words({pp.n, pp.k, U32(pp.weight.padded_k), pp.padded_n,
                             pp.bits, pp.gs, 0u}));
        } else {
          const std::string fn = pp.bn == 32u ? "omlx_m5_repack_affine_g64_bn32"
                                              : "omlx_m5_repack_affine_g64_bn16";
          auto &d = enc.emit("affine_nax", fn,
                             {.width = groups, .height = pp.padded_n},
                             {.width = std::min(groups, 16u), .height = 16u},
                             {src_base_plane(pp.weight, pp.bits),
                              src_high_plane(pp.weight, pp.bits),
                              plane(pp.weight, "scale"), plane(pp.weight, "bias"),
                              dst_codes, dst_high, dst_sb});
          enc.dynamic(d, 7,
                      words({pp.n, pp.k, U32(pp.weight.padded_k), pp.padded_n,
                             pp.bits, pp.gs, 0u}));
        }
        staged.emplace(
            pp.weight.object_id,
            std::make_unique<TiledAffineWeight>(TiledAffineWeight{
                dst_codes, dst_high, dst_sb, pp.n, pp.k, pp.bn, pp.padded_n,
                pp.sk, pp.bits, pp.gs, dst_sb_tiled, dst_high1}));
      }
      for (const auto &cp : cplans) {
        const Ref dst_codes =
            NaxSegmentArena::resolve(segments_, cp.codes, base_seg);
        const Ref dst_sb = NaxSegmentArena::resolve(segments_, cp.sb, base_seg);
        const Ref dst_high =
            affine_nax_has_high_plane(cp.bits)
                ? NaxSegmentArena::resolve(segments_, cp.high, base_seg)
                : zero;
        const U32 groups = cp.k / 64u;
        U32 row_off = 0;
        for (const auto &w : cp.parts) {
          const U32 wn = U32(w.row_count);
          const U32 wpadded_n = ((wn + 15u) / 16u) * 16u;
          const U32 wgs = affine_nax_group_size(w.format);
          if (is_oq_nax_lane_v2_layout(w.layout)) {
            const U64 c_off = affine_nax_code_bytes(row_off, cp.k, cp.bits);
            const U64 c_len = affine_nax_code_bytes(wpadded_n, cp.k, cp.bits);
            const U32 c_words = U32(c_len / 4u);
            auto &dc = enc.emit(
                "affine_nax", "omlx_m5_copy_affine_u32_words",
                {.width = c_words}, {.width = 256u},
                {plane(w, "nax_codes"),
                 Ref{dst_codes.buffer, dst_codes.offset + c_off, c_len}});
            enc.dynamic(dc, 2, words({c_words}));
            if (affine_nax_has_high_plane(cp.bits)) {
              const U64 h_off = affine_nax_high_bytes(row_off, cp.k, cp.bits);
              const U64 h_len = affine_nax_high_bytes(wpadded_n, cp.k, cp.bits);
              const U32 h_words = U32(h_len / 4u);
              const Ref wh = cp.bits == 3u ? plane(w, "nax_high1")
                                           : plane(w, "nax_high2");
              auto &dh = enc.emit(
                  "affine_nax", "omlx_m5_copy_affine_u32_words",
                  {.width = h_words}, {.width = 256u},
                  {wh, Ref{dst_high.buffer, dst_high.offset + h_off, h_len}});
              enc.dynamic(dh, 2, words({h_words}));
            }
            auto &dsb = enc.emit(
                "affine_nax", "omlx_m5_copy_affine_sb_slice",
                {.width = groups, .height = wpadded_n},
                {.width = std::min(groups, 16u), .height = 16u},
                {plane(w, is_mivfp4_bits(cp.bits) ? "nax_ms" : "nax_sb"), dst_sb});
            enc.dynamic(dsb, 2,
                        words({groups, wpadded_n, wn, cp.padded_n, row_off}));
          } else if (is_oq_nax_tiled_v1_layout(w.layout)) {
            const U64 c_off = affine_nax_code_bytes(row_off, cp.k, cp.bits);
            const U64 c_len = affine_nax_code_bytes(wpadded_n, cp.k, cp.bits);
            const U64 h_off = affine_nax_high_bytes(row_off, cp.k, cp.bits);
            const U64 h_len = affine_nax_high_bytes(wpadded_n, cp.k, cp.bits);
            const Ref wh = affine_nax_has_high_plane(cp.bits)
                               ? (cp.bits == 3u ? plane(w, "nax_high1")
                                                : plane(w, "nax_high2"))
                               : zero;
            const Ref dst_h_slice =
                affine_nax_has_high_plane(cp.bits)
                    ? Ref{dst_high.buffer, dst_high.offset + h_off, h_len}
                    : zero;
            const U64 row_groups = mul(U64(wpadded_n), U64(groups));
            auto &dr = enc.emit(
                "affine_nax", "omlx_m5_repack_oq_v1_to_lane_v2",
                {.width = ((row_groups + 255ULL) / 256ULL) * 256ULL},
                {.width = 256u},
                {plane(w, "nax_codes"), wh,
                 Ref{dst_codes.buffer, dst_codes.offset + c_off, c_len},
                 dst_h_slice});
            enc.dynamic(dr, 4, words({U32(row_groups), cp.bits}));
            auto &dsb = enc.emit(
                "affine_nax", "omlx_m5_copy_affine_sb_slice",
                {.width = groups, .height = wpadded_n},
                {.width = std::min(groups, 16u), .height = 16u},
                {plane(w, is_mivfp4_bits(cp.bits) ? "nax_ms" : "nax_sb"), dst_sb});
            enc.dynamic(dsb, 2,
                        words({groups, wpadded_n, wn, cp.padded_n, row_off}));
          } else if (is_mivfp4_bits(cp.bits)) {
            auto &d = enc.emit(
                "affine_nax", "omlx_m5_repack_mivfp4_g64_bn16",
                {.width = groups, .height = wpadded_n},
                {.width = std::min(groups, 16u), .height = 16u},
                {plane(w, "codes"), plane(w, "ms"), dst_codes, dst_sb});
            enc.dynamic(d, 4,
                        words({wn, cp.k, U32(w.padded_k), cp.padded_n, cp.bits,
                               wgs, row_off}));
          } else {
            auto &d = enc.emit(
                "affine_nax", "omlx_m5_repack_affine_g64_bn16",
                {.width = groups, .height = wpadded_n},
                {.width = std::min(groups, 16u), .height = 16u},
                {src_base_plane(w, cp.bits), src_high_plane(w, cp.bits),
                 plane(w, "scale"), plane(w, "bias"), dst_codes, dst_high,
                 dst_sb});
            enc.dynamic(d, 7,
                        words({wn, cp.k, U32(w.padded_k), cp.padded_n, cp.bits,
                               wgs, row_off}));
          }
          row_off += wn;
        }
        const Ref dst_sb_tiled =
            has_row_exact
                ? NaxSegmentArena::resolve(segments_, cp.sb_tiled, base_seg)
                : Ref{};
        const Ref dst_high1 =
            (has_row_exact && cp.bits == 5u)
                ? NaxSegmentArena::resolve(segments_, cp.high1, base_seg)
                : Ref{};
        staged.emplace(
            cp.concat_id,
            std::make_unique<TiledAffineWeight>(TiledAffineWeight{
                dst_codes, dst_high, dst_sb, cp.total_n, cp.k, 16u, cp.padded_n,
                cp.sk, cp.bits, cp.gs, dst_sb_tiled, dst_high1}));
      }
    }
    if (has_row_exact &&
        (!plans.empty() || !v1_plans.empty() || !cplans.empty() ||
         !sb_plans.empty() || !h1_plans.empty())) {
      enc.begin_stage("transpose_affine_sb_tiled");
      for (const auto &vp : v1_plans) {
        if (vp.bits == 5u && vp.high1.bytes > 0ULL) {
          const Ref src_h2 = NaxSegmentArena::resolve(segments_, vp.high, base_seg);
          const Ref dst_h1 = NaxSegmentArena::resolve(segments_, vp.high1, base_seg);
          const U32 words_out = U32(vp.high1.bytes / 4ULL);
          auto &dc = enc.emit(
              "row_exact", "omlx_m5_compact_q5_high2_to_high1",
              {.width = ((U64(words_out) + 255ULL) / 256ULL) * 256ULL},
              {.width = 256u}, {src_h2, dst_h1});
          enc.dynamic(dc, 2, words({words_out}));
        }
      }
      for (const auto &pp : plans) {
        if (pp.sb_tiled.bytes > 0ULL) {
          const Ref src_sb = NaxSegmentArena::resolve(segments_, pp.sb, base_seg);
          const Ref dst_sb_tiled =
              NaxSegmentArena::resolve(segments_, pp.sb_tiled, base_seg);
          const U32 groups = pp.k / 64u;
          auto &dt = enc.emit(
              "row_exact", "omlx_m5_transpose_affine_sb_to_tiled",
              {.width = pp.padded_n, .height = groups},
              {.width = 16u, .height = std::min(groups, 16u)},
              {src_sb, dst_sb_tiled});
          enc.dynamic(dt, 2, words({groups, pp.padded_n, pp.bn, 0u}));
        }
        if (pp.bits == 5u && pp.high1.bytes > 0ULL) {
          const Ref src_h2 = NaxSegmentArena::resolve(segments_, pp.high, base_seg);
          const Ref dst_h1 = NaxSegmentArena::resolve(segments_, pp.high1, base_seg);
          const U32 words_out = U32(pp.high1.bytes / 4ULL);
          auto &dc = enc.emit(
              "row_exact", "omlx_m5_compact_q5_high2_to_high1",
              {.width = ((U64(words_out) + 255ULL) / 256ULL) * 256ULL},
              {.width = 256u}, {src_h2, dst_h1});
          enc.dynamic(dc, 2, words({words_out}));
        }
      }
      for (const auto &cp : cplans) {
        const Ref src_sb = NaxSegmentArena::resolve(segments_, cp.sb, base_seg);
        const Ref dst_sb_tiled =
            NaxSegmentArena::resolve(segments_, cp.sb_tiled, base_seg);
        const U32 groups = cp.k / 64u;
        auto &dt = enc.emit(
            "row_exact", "omlx_m5_transpose_affine_sb_to_tiled",
            {.width = cp.padded_n, .height = groups},
            {.width = 16u, .height = std::min(groups, 16u)},
            {src_sb, dst_sb_tiled});
        enc.dynamic(dt, 2, words({groups, cp.padded_n, 16u, 0u}));
        if (cp.bits == 5u && cp.high1.bytes > 0ULL) {
          const Ref src_h2 = NaxSegmentArena::resolve(segments_, cp.high, base_seg);
          const Ref dst_h1 = NaxSegmentArena::resolve(segments_, cp.high1, base_seg);
          const U32 words_out = U32(cp.high1.bytes / 4ULL);
          auto &dc = enc.emit(
              "row_exact", "omlx_m5_compact_q5_high2_to_high1",
              {.width = ((U64(words_out) + 255ULL) / 256ULL) * 256ULL},
              {.width = 256u}, {src_h2, dst_h1});
          enc.dynamic(dc, 2, words({words_out}));
        }
      }
      for (const auto &sp : sb_plans) {
        const Ref dst_sb_tiled =
            NaxSegmentArena::resolve(segments_, sp.sb_tiled, base_seg);
        auto &dt = enc.emit(
            "row_exact", "omlx_m5_transpose_affine_sb_to_tiled",
            {.width = sp.padded_n, .height = sp.groups},
            {.width = 16u, .height = std::min(sp.groups, 16u)},
            {sp.src_sb, dst_sb_tiled});
        enc.dynamic(dt, 2, words({sp.groups, sp.padded_n, sp.bn, 0u}));
        if (auto it = staged.find(sp.object_id); it != staged.end()) {
          it->second->sb_tiled = dst_sb_tiled;
        }
      }
      for (const auto &hp : h1_plans) {
        const Ref dst_h1 =
            NaxSegmentArena::resolve(segments_, hp.high1, base_seg);
        const U32 words_out = U32(hp.h1_bytes / 4ULL);
        auto &dc = enc.emit(
            "row_exact", "omlx_m5_compact_q5_high2_to_high1",
            {.width = ((U64(words_out) + 255ULL) / 256ULL) * 256ULL},
            {.width = 256u}, {hp.src_high2, dst_h1});
        enc.dynamic(dc, 2, words({words_out}));
        if (auto it = staged.find(hp.object_id); it != staged.end()) {
          it->second->high1 = dst_h1;
        }
      }
    }
    auto profile = enc.finish();
    const std::array calls{MetalCommandInvocation{
        .plan = &profile.plan,
        .bindings = profile.bindings,
        .parameters = &profile.parameters}};
    (void)ctx.execute_batch(calls);
    {
      std::lock_guard<std::mutex> elk(entries_mutex_);
      for (auto &[id, entry] : staged) {
        entries_.try_emplace(id, std::move(entry));
      }
    }
  }

  const TiledAffineWeight *find(U32 object_id) const {
    std::lock_guard<std::mutex> elk(entries_mutex_);
    const auto it = entries_.find(object_id);
    return it == entries_.end() ? nullptr : it->second.get();
  }

  bool active() const {
    std::lock_guard<std::mutex> elk(entries_mutex_);
    return !entries_.empty();
  }

  static std::shared_ptr<AffineNaxCache>
  acquire(const void *owner_key, const MetalContext &ctx,
          const std::filesystem::path &libs, Ref zero,
          const std::vector<MaterializedWeightView> &candidates,
          U32 target_split_k = 8u) {
    const U32 norm_sk = normalize_affine_nax_split_k(target_split_k);
    return nax_acquire_owner_cache_variant<AffineNaxCache>(
        owner_key, U64(norm_sk), [&](AffineNaxCache &c) {
          c.set_target_split_k(norm_sk);
          for (const auto &w : candidates) {
            c.register_weight(w, zero);
          }
          c.build(ctx, libs, zero);
        });
  }

private:
  bool has_entry(U32 id) const {
    std::lock_guard<std::mutex> elk(entries_mutex_);
    return entries_.contains(id);
  }

  struct PendingPretiled {
    U32 object_id = 0;
    TiledAffineWeight weight{};
  };
  struct PendingV1Repack {
    U32 object_id = 0;
    Ref src_codes{};
    Ref src_high{};
    Ref src_sb{};
    Ref pre_sb_tiled{};
    U32 n = 0;
    U32 k = 0;
    U32 bn = 16;
    U32 padded_n = 0;
    U32 sk = 1;
    U32 bits = 4;
    U32 gs = 64;
  };
  struct PendingSbTranspose {
    U32 object_id = 0;
    Ref src_sb{};
    U32 padded_n = 0;
    U32 groups = 0;
    U32 bn = 16;
  };
  struct PendingH1Compact {
    U32 object_id = 0;
    Ref src_high2{};
    U64 h1_bytes = 0;
  };
  struct PendingConcat {
    U32 concat_id = 0;
    std::vector<MaterializedWeightView> parts;
    U32 total_n = 0;
    U32 k = 0;
    U32 bits = 4;
    U32 gs = 64;
  };
  mutable std::recursive_mutex build_mutex_;
  mutable std::mutex entries_mutex_;
  U32 target_split_k_ = 8u;
  std::unordered_set<U32> seen_;
  std::vector<MaterializedWeightView> pending_;
  std::vector<PendingPretiled> pending_pretiled_;
  std::vector<PendingV1Repack> pending_v1_repacks_;
  std::vector<PendingSbTranspose> pending_sb_transposes_;
  std::vector<PendingH1Compact> pending_h1_compacts_;
  std::vector<PendingConcat> pending_concats_;
  std::vector<std::unique_ptr<MetalBuffer>> segments_;
  std::unordered_map<U32, std::unique_ptr<TiledAffineWeight>> entries_;
};

inline void emit_affine_rmsnorm_xsum(Encoder &e, Ref input, Ref weight,
                                     Ref output_a16, Ref xs, U32 k,
                                     float eps, float weight_offset,
                                     std::optional<U32> explicit_t = {}) {
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 mp = affine_nax_mp(t);
  const bool dyn_rows = !explicit_t.has_value() && t != 1u;
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() || t == 1u ? std::nullopt : std::optional<U32>(1u);
  auto &d = e.emit("affine_nax", "omlx_m5_affine_rmsnorm_xsum_g64",
                   {.width = 128u, .height = mp}, {.width = 128u},
                   {input, weight, output_a16, xs});
  e.dynamic(d, 4, words({k, t, mp, word(eps), word(weight_offset)}),
            tokens_patch);
  if (t > 1u) {
    const Encoder::GroupSumKey key{xs.buffer, xs.offset, output_a16.buffer,
                                   output_a16.offset, k, 64u, t, dyn_rows, 2u};
    e.set_group_sum(key);
  }
}

inline void emit_affine_add_rmsnorm_xsum(Encoder &e, Ref hidden, Ref delta,
                                         Ref weight, Ref output_a16, Ref xs,
                                         U32 k, float eps, float weight_offset,
                                         std::optional<U32> explicit_t = {}) {
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 mp = affine_nax_mp(t);
  const bool dyn_rows = !explicit_t.has_value() && t != 1u;
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() || t == 1u ? std::nullopt : std::optional<U32>(1u);
  auto &d = e.emit("affine_nax", "omlx_m5_affine_add_rmsnorm_xsum_g64",
                   {.width = 128u, .height = mp}, {.width = 128u},
                   {hidden, delta, weight, output_a16, xs});
  e.dynamic(d, 5, words({k, t, mp, word(eps), word(weight_offset)}),
            tokens_patch);
  if (t > 1u) {
    const Encoder::GroupSumKey key{xs.buffer, xs.offset, output_a16.buffer,
                                   output_a16.offset, k, 64u, t, dyn_rows, 2u};
    e.set_group_sum(key);
  }
}

inline U32 affine_nax_bm(U32 sel_t, U32 rf, U32 bn, U32 sk) {
  if (rf > 1u || (bn == 32u && sk > 2u)) {
    return 8u;
  }
  if (sel_t >= 17u) {
    return 32u;
  }
  if (sel_t >= 9u) {
    return 16u;
  }
  return 8u;
}

inline void ensure_affine_nax_xsum(Encoder &e, Ref x, Ref xs, U32 k,
                                   std::optional<U32> explicit_t = {}) {
  const U32 t = explicit_t.value_or(e.profile.capacity);
  if (t == 1u) {
    // At T=1, affine_nax computes per-group64 xsum inline via simd_sum (0 ULP).
    return;
  }
  const U32 mp = affine_nax_mp(t);
  const bool dyn_rows = !explicit_t.has_value() && t != 1u;
  const Encoder::GroupSumKey key{xs.buffer, xs.offset, x.buffer, x.offset,
                                 k,         64u,       t,        dyn_rows, 2u};
  if (e.has_group_sum(key)) {
    return;
  }
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(3u);
  auto &d = e.emit("affine_nax", "omlx_m5_affine_nax_xsum_g64",
                   {.width = U64(k / 64u) * 32u, .height = mp}, {.width = 32u},
                   {x, xs});
  e.dynamic(d, 2, words({k, mp, 0u, t}), tokens_patch);
  e.set_group_sum(key);
}

// Single-pass FWHT-64 BF16 rotation + GS64 xsum (writes x_rot = x @ H_64 and xs).
inline void ensure_affine_fwht64_xsum(Encoder &e, Ref x, Ref x_rot_dst, Ref xs,
                                      U32 k,
                                      std::optional<U32> explicit_t = {}) {
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 mp = affine_nax_mp(t);
  const bool dyn_rows = !explicit_t.has_value() && t != 1u;
  const Encoder::GroupSumKey key{xs.buffer, xs.offset, x.buffer, x.offset,
                                 k,         64u,       t,        dyn_rows,
                                 2u,        true};
  const Encoder::GroupSumKey rot_key{xs.buffer,        xs.offset,
                                     x_rot_dst.buffer, x_rot_dst.offset,
                                     k,                64u,
                                     t,                dyn_rows,
                                     2u,               false};
  if (e.has_group_sum(key) && e.has_group_sum(rot_key)) {
    return;
  }
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(3u);
  auto &d = e.emit("affine_nax", "omlx_m5_affine_fwht64_xsum_g64",
                   {.width = U64(k / 64u) * 32u, .height = mp}, {.width = 32u},
                   {x, x_rot_dst, xs});
  e.dynamic(d, 3, words({k, mp, 0u, t}), tokens_patch);
  e.set_group_sum(key);
  e.set_group_sum(rot_key);
}

inline NaxWidePrefillTile
affine_nax_select_wide(const TiledAffineWeight &tw, U32 t,
                       std::optional<U32> explicit_t = {},
                       U32 gpu_cores = 64u) {
  if (std::getenv("OMLX_M5_AFFINE_NAX_SK") != nullptr) {
    return NaxWidePrefillTile::none;
  }
  return nax_select_wide_prefill_tile(tw.padded_n, t, explicit_t, gpu_cores);
}

inline bool affine_nax_q5_h1_bm16_eligible(const TiledAffineWeight &tw) {
  if (tw.bits != 5u || tw.high1.buffer == nullptr ||
      tw.sb_tiled.buffer == nullptr || (tw.k / 64u) < 2u) {
    return false;
  }
  if (const char *dis = std::getenv("OMLX_M5_DISABLE_Q5_H1_BM16");
      dis != nullptr && std::string_view(dis) == "1") {
    return false;
  }
  if (std::getenv("OMLX_M5_AFFINE_NAX_SK") != nullptr ||
      std::getenv("OMLX_M5_NAX_MAX_RF") != nullptr) {
    return false;
  }
  return true;
}

inline U32 affine_nax_q5_h1_bm16_linear_sk(const TiledAffineWeight &tw) {
  const U32 groups = tw.k / 64u;
  // WP3.1: Cap SK <= 4 (<= 16.0 KiB TG SRAM on Apple10).
  U32 sk = (tw.n >= 65536u) ? 2u : 4u;
  while (sk > 2u && sk > groups) {
    sk /= 2u;
  }
  return sk;
}

inline U32 affine_nax_q5_h1_bm16_swiglu_sk(const TiledAffineWeight &gw) {
  const U32 groups = gw.k / 64u;
  return (groups >= 4u) ? 4u : 2u;
}

inline bool affine_nax_mivfp4_narrow_eligible(const TiledAffineWeight &tw) {
  return is_mivfp4_bits(tw.bits) &&
         (tw.sb_tiled.buffer != nullptr || tw.sb.buffer != nullptr) &&
         (tw.k >= 64u) && ((tw.k % 64u) == 0u);
}

[[nodiscard]] inline bool affine_nax_mivfp4_zram_eligible(const Encoder &e,
                                            const TiledAffineWeight &tw) {
  if (!affine_nax_mivfp4_narrow_eligible(tw)) {
    return false;
  }
  if (!e.metal_context().capabilities().device.nax_i8_fp8_layout_available) {
    return false;
  }
  if (const char *dis = std::getenv("OMLX_M5_DISABLE_MIVFP4_ZRAM");
      dis != nullptr && std::string_view(dis) == "1") {
    return false;
  }
  return true;
}

// [MODEL:Qwen3.8-27B] BM=16 BN=32 compute-tile MIVFP4 ZRAM kernel toggle.
[[nodiscard]] inline bool affine_nax_mivfp4_zram_bm16_bn32_enabled() noexcept {
  const char *dis = std::getenv("OMLX_M5_DISABLE_Q27B_BM16_BN32");
  return !(dis != nullptr && std::string_view(dis) == "1");
}

// [MODEL:Qwen3.8-27B] Stage 7 (WI7.4): Expand BN=32 to K>=4096 (gdn_out & attn_o).
[[nodiscard]] inline bool affine_nax_mivfp4_zram_bm16_bn32_k4096_enabled() noexcept {
  const char *dis = std::getenv("OMLX_M5_DISABLE_Q27B_PROJ_BN32");
  return !(dis != nullptr && std::string_view(dis) == "1");
}

[[nodiscard]] inline bool affine_nax_mivfp4_zram_bm16_bn32_inline_fwht_enabled() noexcept {
  const char *en = std::getenv("OMLX_M5_ENABLE_Q27B_BN32_INLINE_FWHT");
  return en != nullptr && std::string_view(en) == "1";
}

[[nodiscard]] inline bool affine_nax_mivfp4_zram_bm16_bn32_match(
    const TiledAffineWeight &tw, U32 bm, U32 sk) noexcept {
  const U32 min_k = affine_nax_mivfp4_zram_bm16_bn32_k4096_enabled() ? 4096u : 8192u;
  return bm == 16u && tw.bn == 16u && (sk == 8u || sk == 4u) &&
         (tw.n % 32u) == 0u && tw.k >= min_k && tw.n >= 4096u &&
         affine_nax_mivfp4_zram_bm16_bn32_enabled();
}

inline U32 affine_nax_mivfp4_zram_sk(const TiledAffineWeight &tw, U32 bm) {
  (void)bm;
  const U32 groups = tw.k / 64u;
  // Use uniform SK across BM=8/16/32 (7.0 KiB TG SRAM, 0 B spills on Apple10) so
  // B=4 DFlash2 verify (T=32) is 0-ULP bit-exact with B=1 (T=8) and B=2 (T=16)
  // while keeping 2x lower weight bandwidth via BM=32!
  U32 sk = (tw.n >= 65536u) ? 4u : 8u;
  if (const char *env = std::getenv("OMLX_M5_AFFINE_NAX_SK")) {
    const U32 v = U32(std::strtoul(env, nullptr, 10));
    if (v == 1u || v == 2u || v == 4u || v == 8u) {
      sk = v;
    }
  }
  while (sk > 1u && sk > groups) {
    sk /= 2u;
  }
  return sk;
}

inline U32 affine_nax_mivfp4_narrow_sk(const TiledAffineWeight &tw,
                                       bool is_swiglu = false) {
  (void)is_swiglu;
  const U32 groups = tw.k / 64u;
  // SK=2 fits 256-entry TG half2 LUT + 2*4 KiB Ws = 9,216 B (<= 10 KiB -> 3 TGs/core,
  // 0 B spills on both BM=16 and BM=32, 954 GB/s Lin / 930 GB/s Swi at T=8 on M5 Ultra).
  U32 sk = 2u;
  if (const char *env = std::getenv("OMLX_M5_AFFINE_NAX_SK")) {
    const U32 v = U32(std::strtoul(env, nullptr, 10));
    if (v == 1u || v == 2u || v == 4u) {
      sk = v;
    }
  }
  while (sk > 1u && sk > groups) {
    sk /= 2u;
  }
  return sk;
}

inline bool affine_nax_q8_zram_bm8_eligible(const Encoder &e,
                                            const TiledAffineWeight &tw,
                                            U32 sel_t, U32 t) {
  if (!affine_nax_inline_fwht_bm8_enabled() ||
      !affine_nax_apple10_or_forced(e)) {
    return false;
  }
  const U32 max_t = q4_s10_wide_verify_enabled() ? 32u : 24u;
  return tw.bits == 8u && (tw.bn == 16u || tw.bn == 32u) &&
         (tw.sb_tiled.buffer != nullptr || tw.sb.buffer != nullptr) &&
         tw.k >= 64u && (tw.k % 64u) == 0u && sel_t <= max_t && t <= max_t;
}

inline U32 affine_nax_q8_zram_bm8_sk(const TiledAffineWeight &tw) {
  const U32 groups = tw.k / 64u;
  U32 sk = (tw.n >= 65536u) ? 4u : 8u;
  if (const char *env = std::getenv("OMLX_M5_AFFINE_NAX_SK")) {
    const U32 v = U32(std::strtoul(env, nullptr, 10));
    if (v == 1u || v == 2u || v == 4u || v == 8u) {
      sk = v;
    }
  }
  while (sk > 1u && sk > groups) {
    sk /= 2u;
  }
  return sk;
}

inline bool affine_nax_q4_zram_n32_eligible(const Encoder &e,
                                            const TiledAffineWeight &tw,
                                            U32 sel_t, U32 t,
                                            U32 row_offset = 0u,
                                            U32 out_stride = 0u,
                                            U32 slice_n = 0u) {
  if (!e.metal_context().capabilities().device.nax_i8_fp8_layout_available) {
    return false;
  }
  if (const char *dis = std::getenv("OMLX_M5_DISABLE_Q4_ZRAM_N32");
      dis != nullptr && std::string_view(dis) == "1") {
    return false;
  }
  return tw.bits == 4u && tw.bn == 32u && tw.group_size == 64u &&
         (tw.sb_tiled.buffer != nullptr || tw.sb.buffer != nullptr) &&
         tw.k >= 64u && (tw.k % 64u) == 0u && sel_t <= 16u && t <= 16u &&
         row_offset == 0u && out_stride == 0u && slice_n == 0u;
}

// [MODEL:Qwen3.8-27B] Stage 9 (WI9.3a): M=16 DFlash2 + shared LM-head route tuning
// (Q4_ZRAM N32 sk4->sk2, 5L MLP SwiGLU64 + Down _v2). Rollback: OMLX_M5_DISABLE_Q27B_S9_DRAFT16=1.
inline bool affine_nax_q27b_s9_draft16_enabled() noexcept {
  const char *dis = std::getenv("OMLX_M5_DISABLE_Q27B_S9_DRAFT16");
  return !(dis != nullptr && std::string_view(dis) == "1");
}

// [MODEL:Muse-Glimmer-1.5-30B] Stage 2 rollback toggle for generalized MIVFP4 _v2 NAX kernels.
[[nodiscard]] inline bool affine_nax_muse15_s2_mlp_v2_disabled() noexcept {
  const char *dis = std::getenv("OMLX_M5_DISABLE_MUSE15_S2_MLP_V2");
  return dis != nullptr && std::string_view(dis) == "1";
}

inline U32 affine_nax_q4_zram_n32_sk(const TiledAffineWeight &tw, U32 bm = 8u) {
  if (bm == 16u && tw.n >= 65536u && affine_nax_q27b_s9_draft16_enabled()) {
    return 2u;
  }
  const U32 groups = tw.k / 64u;
  return (groups >= 4u) ? 4u : 2u;
}

inline U32 affine_nax_q8_zram_swiglu_bm8_sk(const TiledAffineWeight &gw) {
  const U32 groups = gw.k / 64u;
  U32 sk = (gw.n >= 65536u) ? 4u : 8u;
  if (const char *env = std::getenv("OMLX_M5_AFFINE_NAX_SK")) {
    const U32 v = U32(std::strtoul(env, nullptr, 10));
    if (v == 1u || v == 2u || v == 4u || v == 8u) {
      sk = v;
    }
  }
  while (sk > 1u && sk > groups) {
    sk /= 2u;
  }
  return sk;
}

inline std::string affine_nax_group(const Encoder &e,
                                    const TiledAffineWeight &tw,
                                    std::optional<U32> explicit_t = {},
                                    U32 gpu_cores = 64u,
                                    U32 peer_group_size = 0u) {
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 sel_t = nax_effective_select_t(e, explicit_t);
  const auto sel_exp = nax_effective_select_explicit_t(e, explicit_t);
  const U32 eff_gs =
      ((peer_group_size == 0u ? tw.group_size
                              : std::min(tw.group_size, peer_group_size)) ==
           128u &&
       (tw.k % 128u) == 0u)
          ? 128u
          : 64u;
  const auto wide = affine_nax_select_wide(tw, sel_t, sel_exp, gpu_cores);
  if (wide != NaxWidePrefillTile::none) {
    const char *tag =
        (wide == NaxWidePrefillTile::bm64_bn64) ? "bm64_bn64" : "bm32_bn32";
    if (is_mivfp4_bits(tw.bits)) {
      return "mivfp4.nax." + affine_nax_mode_tag(tw.bits) + "_g64.bns" +
             std::to_string(tw.bn) + "." + tag + ".sk1.v1";
    }
    return "oq.nax.q" + std::to_string(tw.bits) + "_g" +
           std::to_string(eff_gs) + ".bns" + std::to_string(tw.bn) + "." + tag +
           ".sk1.v1";
  }
  if (affine_nax_mivfp4_zram_eligible(e, tw)) {
    const bool is_swi = (peer_group_size != 0u);
    const U32 bm = is_swi
                       ? ((sel_t <= 8u)
                              ? 8u
                              : ((sel_t <= 16u ||
                                  !affine_nax_mivfp4_swiglu_bm32_enabled())
                                     ? 16u
                                     : 32u))
                       : ((sel_t <= 8u) ? 8u : ((sel_t <= 16u) ? 16u : 32u));
    const U32 sk = affine_nax_mivfp4_zram_sk(tw, bm);
    const bool use_bn32 =
        !is_swi && affine_nax_mivfp4_zram_bm16_bn32_match(tw, bm, sk);
    return "mivfp4.nax." + affine_nax_mode_tag(tw.bits) + "_g64.zram_bm" +
           std::to_string(bm) + (use_bn32 ? "_bn32" : "") + "_bns" +
           std::to_string(tw.bn) + ".sk" + std::to_string(sk) + ".v1";
  }

  if (affine_nax_mivfp4_narrow_eligible(tw)) {
    const U32 sk = affine_nax_mivfp4_narrow_sk(tw, peer_group_size != 0u);
    return "mivfp4.nax." + affine_nax_mode_tag(tw.bits) + "_g64.bm16_bns" +
           std::to_string(tw.bn) + ".sk" + std::to_string(sk) + ".v1";
  }

  if (affine_nax_q5_h1_bm16_eligible(tw)) {
    const U32 sk = (peer_group_size != 0u) ? affine_nax_q5_h1_bm16_swiglu_sk(tw)
                                           : affine_nax_q5_h1_bm16_linear_sk(tw);
    return "oq.nax.q5_h1_g" + std::to_string(tw.group_size) + ".bm16_bns" +
           std::to_string(tw.bn) + ".sk" + std::to_string(sk) + ".v1";
  }
  if (affine_nax_q8_zram_bm8_eligible(e, tw, sel_t, t)) {
    if (peer_group_size == 0u) {
      const U32 sk = affine_nax_q8_zram_bm8_sk(tw);
      const U32 bm16_max_t = q4_s10_wide_verify_enabled() ? 32u : 16u;
      const U32 bm = (affine_nax_q8_zram_bm16_enabled() && sel_t >= 9u &&
                      sel_t <= bm16_max_t && t <= bm16_max_t && sk >= 2u)
                         ? 16u
                         : 8u;
      return "oq.nax.q8_g" + std::to_string(tw.group_size) + ".zram_bm" +
             std::to_string(bm) + "_bns" + std::to_string(tw.bn) + ".sk" +
             std::to_string(sk) + ".v1";
    }
    if (tw.bn == 16u) {
      const U32 sk = affine_nax_q8_zram_swiglu_bm8_sk(tw);
      return "oq.nax.q8_g" + std::to_string(tw.group_size) +
             ".zram_swiglu_bm8_bns16.sk" + std::to_string(sk) + ".v1";
    }
  }
  if (peer_group_size == 0u &&
      affine_nax_q4_zram_n32_eligible(e, tw, sel_t, t)) {
    const U32 bm = (sel_t <= 8u) ? 8u : 16u;
    const U32 sk = affine_nax_q4_zram_n32_sk(tw, bm);
    return "oq.nax.q4_g64.zram_bm" + std::to_string(bm) + "_n32.sk" +
           std::to_string(sk) + ".v1";
  }
  return "oq.nax.q" + std::to_string(tw.bits) + "_g" +
         std::to_string(tw.group_size) + ".n" + std::to_string(tw.bn) + ".sk" +
         std::to_string(tw.split_k) + ".v1";
}

inline bool affine_nax_swiglu_out64_enabled() noexcept {
  // WP3.1 Apple10 M5 Ultra verified: 1-pass BN_out=32 out64 (9,216 B SRAM, 0 spills,
  // 128 threads, 3 TGs/core) beats HEAD out64 (27,648 B) by 1.10-1.16x and beats/matches
  // Split (2x Linear + SwiGLU) & bm64_bn64 across M=512..4096 (default ON).
  if (const char *dis = std::getenv("OMLX_M5_DISABLE_SWIGLU_OUT64");
      dis != nullptr && std::string_view(dis) == "1") {
    return false;
  }
  if (const char *en = std::getenv("OMLX_M5_ENABLE_SWIGLU_OUT64");
      en != nullptr) {
    if (std::string_view(en) == "0") {
      return false;
    }
    if (std::string_view(en) == "1") {
      return true;
    }
  }
  return true;
}

inline void linear_affine_nax(Encoder &e, const TiledAffineWeight &tw, Ref x,
                              Ref xs, Ref y,
                              std::optional<U32> explicit_t = {},
                              U32 gpu_cores = 64u,
                              U32 row_offset = 0u,
                              U32 out_stride = 0u,
                              U32 slice_n = 0u) {
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 mp = affine_nax_mp(t);
  const U32 sel_t = nax_effective_select_t(e, explicit_t);
  const auto sel_exp = nax_effective_select_explicit_t(e, explicit_t);
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(3u);
  const std::string tag = affine_nax_mode_tag(tw.bits);
  if (row_offset > 0u || (out_stride > 0u && out_stride != tw.n) ||
      (slice_n > 0u && slice_n != tw.n)) {
    if ((row_offset % 64u) != 0u || row_offset >= tw.n) {
      throw std::invalid_argument(
          "linear_affine_nax slice requires row_offset % 64 == 0 && row_offset < n");
    }
    const U32 eff_n = (slice_n > 0u) ? slice_n : (tw.n - row_offset);
    if (row_offset + eff_n > tw.n) {
      throw std::invalid_argument("linear_affine_nax slice exceeds weight n");
    }
    const U32 eff_stride = (out_stride > 0u) ? out_stride : tw.n;
    const U32 eff_gs =
        (tw.group_size == 128u && (tw.k % 128u) == 0u) ? 128u : 64u;
    const U32 x_tiles = (eff_n + 63u) / 64u;
    const U32 y_tiles = (t + 63u) / 64u;
    const std::string fn = "omlx_m5_affine_nax_" + tag + "_g" +
                           std::to_string(eff_gs) + "_bm64_bn64_bns" +
                           std::to_string(tw.bn) + "_slice_sk1";
    const MetalDispatchSize grid{.width = U64(x_tiles) * 128u,
                                 .height = y_tiles};
    const MetalDispatchSize threads{.width = 128u};
    e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
    if (!affine_nax_has_high_plane(tw.bits)) {
      auto &d = e.emit("affine_nax", fn, grid, threads,
                       {x, tw.codes, tw.sb, y});
      e.dynamic(d, 4,
                words({eff_n, tw.k, mp, t, tw.padded_n, 1u, row_offset,
                       eff_stride}),
                tokens_patch);
    } else {
      auto &d = e.emit("affine_nax", fn, grid, threads,
                       {x, tw.codes, tw.high2, tw.sb, y});
      e.dynamic(d, 5,
                words({eff_n, tw.k, mp, t, tw.padded_n, 1u, row_offset,
                       eff_stride}),
                tokens_patch);
    }
    return;
  }
  const auto wide = affine_nax_select_wide(tw, sel_t, sel_exp, gpu_cores);
  if (wide != NaxWidePrefillTile::none) {
    const bool is_64 = (wide == NaxWidePrefillTile::bm64_bn64);
    const U32 tile_mn = is_64 ? 64u : 32u;
    const U32 tptg = is_64 ? 128u : 32u;
    const U32 x_tiles = (tw.padded_n + tile_mn - 1u) / tile_mn;
    const U32 y_tiles = (t + tile_mn - 1u) / tile_mn;
    const U32 eff_gs =
        (tw.group_size == 128u && (tw.k % 128u) == 0u) ? 128u : 64u;
    const std::string fn = "omlx_m5_affine_nax_" + tag + "_g" +
                           std::to_string(eff_gs) + "_" +
                           (is_64 ? "bm64_bn64" : "bm32_bn32") + "_bns" +
                           std::to_string(tw.bn) + "_sk1";
    const MetalDispatchSize grid{.width = U64(x_tiles) * tptg,
                                 .height = y_tiles};
    const MetalDispatchSize threads{.width = tptg};
    e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
    if (!affine_nax_has_high_plane(tw.bits)) {
      auto &d = e.emit("affine_nax", fn, grid, threads,
                       {x, tw.codes, tw.sb, y});
      e.dynamic(d, 4, words({tw.n, tw.k, mp, t, tw.padded_n, 1u}),
                tokens_patch);
    } else {
      auto &d = e.emit("affine_nax", fn, grid, threads,
                       {x, tw.codes, tw.high2, tw.sb, y});
      e.dynamic(d, 5, words({tw.n, tw.k, mp, t, tw.padded_n, 1u}),
                tokens_patch);
    }
    return;
  }

  if (affine_nax_mivfp4_zram_eligible(e, tw)) {
    const U32 bm = (sel_t <= 8u) ? 8u : ((sel_t <= 16u) ? 16u : 32u);
    const U32 sk = affine_nax_mivfp4_zram_sk(tw, bm);
    const bool use_bn32 = affine_nax_mivfp4_zram_bm16_bn32_match(tw, bm, sk);
    const U32 x_tiles =
        use_bn32 ? ((tw.padded_n + 31u) / 32u) : ((tw.padded_n + 15u) / 16u);
    const U32 y_tiles = (t + bm - 1u) / bm;
    std::string fn = "omlx_m5_affine_nax_" + tag + "_zram_bm" +
                     std::to_string(bm) + (use_bn32 ? "_bn32" : "") +
                     "_bns" + std::to_string(tw.bn) + "_sk" +
                     std::to_string(sk);
    if (tw.bits == 41u && bm == 16u && use_bn32 && sk == 8u &&
        tw.n == 5120u && tw.k == 17408u &&
        affine_nax_q27b_s9_draft16_enabled()) {
      fn += "_v2";
    }
    const MetalDispatchSize grid{.width = U64(x_tiles) * 32u * sk,
                                 .height = y_tiles};
    const MetalDispatchSize threads{.width = 32u * sk};
    const bool use_sb_tiled = (tw.sb_tiled.buffer != nullptr);
    const Ref sb_ref = use_sb_tiled ? tw.sb_tiled : tw.sb;
    const U32 sb_stride_n = use_sb_tiled ? 0u : tw.padded_n;
    e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
    auto &d = e.emit("affine_nax", fn, grid, threads,
                     {x, tw.codes, sb_ref, y});
    e.dynamic(d, 4, words({tw.n, tw.k, mp, t, sb_stride_n, sk}), tokens_patch);
    return;
  }

  if (affine_nax_mivfp4_narrow_eligible(tw)) {
    const U32 sk = affine_nax_mivfp4_narrow_sk(tw, false);
    const U32 bm = (sel_t >= 17u) ? 32u : 16u;
    const U32 x_tiles = (tw.padded_n + 31u) / 32u;
    const U32 y_tiles = (t + bm - 1u) / bm;
    const std::string fn = "omlx_m5_affine_nax_" + tag + "_bm" +
                           std::to_string(bm) + "_bns" +
                           std::to_string(tw.bn) + "_sk" + std::to_string(sk);
    const MetalDispatchSize grid{.width = U64(x_tiles) * 32u * sk,
                                 .height = y_tiles};
    const MetalDispatchSize threads{.width = 32u * sk};
    const bool use_sb_tiled = (tw.sb_tiled.buffer != nullptr);
    const Ref sb_ref = use_sb_tiled ? tw.sb_tiled : tw.sb;
    const U32 sb_stride_n = use_sb_tiled ? 0u : tw.padded_n;
    e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
    auto &d = e.emit("affine_nax", fn, grid, threads,
                     {x, tw.codes, sb_ref, y});
    e.dynamic(d, 4, words({tw.n, tw.k, mp, t, sb_stride_n, sk}), tokens_patch);
    return;
  }

  if (affine_nax_q5_h1_bm16_eligible(tw)) {
    const U32 sk = affine_nax_q5_h1_bm16_linear_sk(tw);
    const U32 bm = (sel_t >= 17u) ? 32u : 16u;
    const U32 x_tiles = (tw.padded_n + 31u) / 32u;
    const U32 y_tiles = (t + bm - 1u) / bm;
    const std::string fn = "omlx_m5_affine_nax_q5_h1_bm" + std::to_string(bm) +
                           "_bns" + std::to_string(tw.bn) + "_sk" +
                           std::to_string(sk);
    const MetalDispatchSize grid{.width = U64(x_tiles) * 32u * sk,
                                 .height = y_tiles};
    const MetalDispatchSize threads{.width = 32u * sk};
    e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
    auto &d = e.emit("affine_nax", fn, grid, threads,
                     {x, tw.codes, tw.high1, tw.sb_tiled, y});
    e.dynamic(d, 5, words({tw.n, tw.k, mp, t, 0u, sk}), tokens_patch);
    return;
  }

  if (affine_nax_q8_zram_bm8_eligible(e, tw, sel_t, t)) {
    const U32 sk = affine_nax_q8_zram_bm8_sk(tw);
    const U32 bm16_max_t = q4_s10_wide_verify_enabled() ? 32u : 16u;
    const U32 bm = (affine_nax_q8_zram_bm16_enabled() && sel_t >= 9u &&
                    sel_t <= bm16_max_t && t <= bm16_max_t && sk >= 2u)
                       ? 16u
                       : 8u;
    const U32 x_tiles = (tw.padded_n + 15u) / 16u;
    const U32 y_tiles = (t + bm - 1u) / bm;
    const std::string fn = "omlx_m5_affine_nax_q8_zram_bm" +
                           std::to_string(bm) + "_bns" +
                           std::to_string(tw.bn) + "_sk" + std::to_string(sk);
    const MetalDispatchSize grid{.width = U64(x_tiles) * 32u * sk,
                                 .height = y_tiles};
    const MetalDispatchSize threads{.width = 32u * sk};
    const bool use_sb_tiled = (tw.sb_tiled.buffer != nullptr);
    const Ref sb_ref = use_sb_tiled ? tw.sb_tiled : tw.sb;
    const U32 sb_stride_n = use_sb_tiled ? 0u : tw.padded_n;
    e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
    auto &d = e.emit("affine_nax", fn, grid, threads,
                     {x, tw.codes, sb_ref, y});
    e.dynamic(d, 4, words({tw.n, tw.k, mp, t, sb_stride_n, sk}), tokens_patch);
    return;
  }
  if (affine_nax_q4_zram_n32_eligible(e, tw, sel_t, t, row_offset, out_stride,
                                      slice_n)) {
    const U32 bm = (sel_t <= 8u) ? 8u : 16u;
    const U32 sk = affine_nax_q4_zram_n32_sk(tw, bm);
    const std::string fn = "omlx_m5_affine_nax_q4_zram_bm" +
                           std::to_string(bm) + "_n32_sk" + std::to_string(sk);
    const U32 y_tiles = (t + bm - 1u) / bm;
    const U32 x_tiles = tw.padded_n / 32u;
    const MetalDispatchSize grid{.width = U64(x_tiles) * 32u * sk,
                                 .height = y_tiles};
    const MetalDispatchSize threads{.width = 32u * sk};
    const bool use_sb_tiled = (tw.sb_tiled.buffer != nullptr);
    const Ref sb_ref = use_sb_tiled ? tw.sb_tiled : tw.sb;
    const U32 sb_stride_n = use_sb_tiled ? 0u : tw.padded_n;
    e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
    auto &d = e.emit("affine_nax", fn, grid, threads,
                     {x, tw.codes, sb_ref, y});
    e.dynamic(d, 4, words({tw.n, tw.k, mp, t, sb_stride_n, sk}), tokens_patch);
    return;
  }

  ensure_affine_nax_xsum(e, x, xs, tw.k, explicit_t);

  const U32 rf = nax_select_row_factor(sel_t);
  const U32 bm = affine_nax_bm(sel_t, rf, tw.bn, tw.split_k);
  const bool use_sb_tiled = (tw.sb_tiled.buffer != nullptr);
  const Ref sb_ref = use_sb_tiled ? tw.sb_tiled : tw.sb;
  const U32 sb_stride_n = use_sb_tiled ? 0u : tw.padded_n;
  if (bm > 8u) {
    const U32 y_tiles = (mp + bm - 1u) / bm;
    const U32 x_tiles = tw.padded_n / tw.bn;
    const std::string fn = "omlx_m5_affine_nax_" + tag + "_bm" +
                           std::to_string(bm) + "_n" + std::to_string(tw.bn) +
                           "_sk" + std::to_string(tw.split_k);
    const MetalDispatchSize grid{.width = U64(x_tiles) * 32u * tw.split_k,
                                 .height = y_tiles};
    const MetalDispatchSize threads{.width = 32u * tw.split_k};
    e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
    if (!affine_nax_has_high_plane(tw.bits)) {
      auto &d = e.emit("affine_nax", fn, grid, threads,
                       {x, tw.codes, sb_ref, xs, y});
      e.dynamic(d, 5, words({tw.n, tw.k, mp, t, sb_stride_n, tw.split_k}),
                tokens_patch);
    } else {
      auto &d = e.emit("affine_nax", fn, grid, threads,
                       {x, tw.codes, tw.high2, sb_ref, xs, y});
      e.dynamic(d, 6, words({tw.n, tw.k, mp, t, sb_stride_n, tw.split_k}),
                tokens_patch);
    }
    return;
  }

  const U32 sel_y_tiles = nax_y_tiles(affine_nax_mp(sel_t), rf);
  const U32 y_tiles = nax_y_tiles(mp, rf);
  const U32 nsg =
      (tw.bn == 16u) ? nax_select_nsg_bn16(tw.padded_n, sel_y_tiles, tw.split_k,
                                           gpu_cores, true)
                     : 1u;

  std::string fn;
  if (rf == 1u && nsg == 1u) {
    fn = "omlx_m5_affine_nax_" + tag + "_n" + std::to_string(tw.bn) + "_sk" +
         std::to_string(tw.split_k);
  } else if (tw.bn == 16u) {
    fn = "omlx_m5_affine_nax_" + tag + "_n16_sk" +
         std::to_string(tw.split_k) + "_rf" + std::to_string(rf) + "_nsg" +
         std::to_string(nsg);
  } else {
    fn = "omlx_m5_affine_nax_" + tag + "_n32_sk" +
         std::to_string(tw.split_k) + "_rf" + std::to_string(rf);
  }
  const U32 x_tiles = (tw.padded_n / tw.bn + nsg - 1u) / nsg;
  const MetalDispatchSize grid{.width = U64(x_tiles) * 32u * tw.split_k * nsg,
                               .height = y_tiles};
  const MetalDispatchSize threads{.width = 32u * tw.split_k * nsg};
  e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
  if (!affine_nax_has_high_plane(tw.bits)) {
    auto &d = e.emit("affine_nax", fn, grid, threads,
                     {x, tw.codes, sb_ref, xs, y});
    e.dynamic(d, 5, words({tw.n, tw.k, mp, t, sb_stride_n, tw.split_k}),
              tokens_patch);
  } else {
    auto &d = e.emit("affine_nax", fn, grid, threads,
                     {x, tw.codes, tw.high2, sb_ref, xs, y});
    e.dynamic(d, 6, words({tw.n, tw.k, mp, t, sb_stride_n, tw.split_k}),
              tokens_patch);
  }
}

inline bool linear_affine_nax_twospan(Encoder &e, const TiledAffineWeight &tw,
                                      Ref x, Ref xs, Ref y, U32 prefix_n,
                                      U32 tail_start, U32 tail_n,
                                      std::optional<U32> explicit_t = {},
                                      U32 gpu_cores = 64u) {
  (void)gpu_cores;
  if (tw.bits != 4u || tw.bn != 32u || tw.group_size != 64u ||
      (tw.sb_tiled.buffer == nullptr && tw.sb.buffer == nullptr) ||
      tw.k < 64u || (tw.k % 64u) != 0u || (prefix_n % 32u) != 0u ||
      (tail_start % 32u) != 0u || (tail_n % 32u) != 0u ||
      prefix_n > tail_start || U64(tail_start) + U64(tail_n) > tw.n) {
    return false;
  }
  const U32 active_n = prefix_n + tail_n;
  if (active_n == 0u) {
    return false;
  }
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 mp = affine_nax_mp(t);
  const U32 sel_t = nax_effective_select_t(e, explicit_t);
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(3u);
  const bool use_sb_tiled = (tw.sb_tiled.buffer != nullptr);
  const Ref sb_ref = use_sb_tiled ? tw.sb_tiled : tw.sb;
  const U32 sb_stride_n = use_sb_tiled ? 0u : tw.padded_n;
  const U32 prefix_tiles = prefix_n / 32u;
  const U32 tail_start_tile = tail_start / 32u;
  const U32 x_tiles = active_n / 32u;

  if (affine_nax_q4_zram_n32_eligible(e, tw, sel_t, t)) {
    const U32 bm = (sel_t <= 8u) ? 8u : 16u;
    const U32 sk = affine_nax_q4_zram_n32_sk(tw, bm);
    const std::string fn = "omlx_m5_affine_nax_q4_zram_bm" +
                           std::to_string(bm) + "_n32_sk" + std::to_string(sk) +
                           "_twospan";
    const MetalDispatchSize grid{.width = U64(x_tiles) * 32u * sk,
                                 .height = (t + bm - 1u) / bm};
    const MetalDispatchSize threads{.width = 32u * sk};
    e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
    auto &d = e.emit("affine_nax", fn, grid, threads,
                     {x, tw.codes, sb_ref, y});
    e.dynamic(d, 4,
              words({active_n, tw.k, mp, t, sb_stride_n, sk, prefix_tiles,
                     tail_start_tile, tw.n}),
              tokens_patch);
    return true;
  }

  if (affine_nax_apple10_or_forced(e) && sel_t >= 2u && t >= 2u &&
      sel_t <= 64u && t <= 64u && tw.split_k == 2u &&
      (tw.padded_n % 32u) == 0u) {
    ensure_affine_nax_xsum(e, x, xs, tw.k, explicit_t);
    const MetalDispatchSize grid{.width = U64(x_tiles) * 64u,
                                 .height = (mp + 31u) / 32u};
    const MetalDispatchSize threads{.width = 64u};
    e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
    auto &d = e.emit("affine_nax", "omlx_m5_affine_nax_q4_bm32_n32_sk2_twospan",
                     grid, threads, {x, tw.codes, sb_ref, xs, y});
    e.dynamic(d, 5,
              words({active_n, tw.k, mp, t, sb_stride_n, 2u, prefix_tiles,
                     tail_start_tile, tw.n}),
              tokens_patch);
    return true;
  }
  return false;
}

// [MODEL:Muse-Glimmer-1.5-30B] Fused Q4 ZRAM N32 twospan lm_head + softcap.
inline bool linear_affine_nax_twospan_softcap(
    Encoder &e, const TiledAffineWeight &tw, Ref x, Ref y, U32 prefix_n,
    U32 tail_start, U32 tail_n, float output_multiplier, float softcap,
    std::optional<U32> explicit_t = {}) {
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 sel_t = nax_effective_select_t(e, explicit_t);
  if (tw.bits != 4u || tw.bn != 32u || tw.group_size != 64u ||
      (tw.sb_tiled.buffer == nullptr && tw.sb.buffer == nullptr) ||
      tw.k < 64u || (tw.k % 64u) != 0u || (prefix_n % 32u) != 0u ||
      (tail_start % 32u) != 0u || (tail_n % 32u) != 0u ||
      prefix_n > tail_start || U64(tail_start) + U64(tail_n) > tw.n ||
      sel_t < 2u || t < 2u ||
      !affine_nax_q4_zram_n32_eligible(e, tw, sel_t, t)) {
    return false;
  }
  const U32 active_n = prefix_n + tail_n;
  if (active_n == 0u) {
    return false;
  }
  const U32 mp = affine_nax_mp(t);
  const U32 bm = (sel_t <= 8u) ? 8u : 16u;
  const U32 sk = affine_nax_q4_zram_n32_sk(tw, bm);
  const std::string fn = "omlx_m5_affine_nax_q4_zram_bm" +
                         std::to_string(bm) + "_n32_sk" +
                         std::to_string(sk) + "_twospan_softcap";
  const bool use_sb_tiled = (tw.sb_tiled.buffer != nullptr);
  const Ref sb_ref = use_sb_tiled ? tw.sb_tiled : tw.sb;
  const U32 sb_stride_n = use_sb_tiled ? 0u : tw.padded_n;
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(3u);
  const U32 x_tiles = active_n / 32u;
  const MetalDispatchSize grid{.width = U64(x_tiles) * 32u * sk,
                               .height = (t + bm - 1u) / bm};
  const MetalDispatchSize threads{.width = 32u * sk};
  e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
  auto &d = e.emit("affine_nax", fn, grid, threads,
                   {x, tw.codes, sb_ref, y});
  e.dynamic(d, 4,
            words({active_n, tw.k, mp, t, sb_stride_n, sk, prefix_n / 32u,
                   tail_start / 32u, tw.n,
                   std::bit_cast<U32>(output_multiplier),
                   std::bit_cast<U32>(softcap)}),
            tokens_patch);
  return true;
}

// [MODEL:Muse-Glimmer-1.5-30B] Fused Q4 ZRAM N32 lm_head + output multiplier + tanh softcap.
inline bool linear_affine_nax_q4_zram_n32_softcap(
    Encoder &e, const TiledAffineWeight &tw, Ref x, Ref y,
    float output_multiplier, float softcap,
    std::optional<U32> explicit_t = {}) {
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 sel_t = nax_effective_select_t(e, explicit_t);
  if (sel_t < 2u || t < 2u ||
      !affine_nax_q4_zram_n32_eligible(e, tw, sel_t, t)) {
    return false;
  }
  const U32 mp = affine_nax_mp(t);
  const U32 bm = (sel_t <= 8u) ? 8u : 16u;
  const U32 sk = affine_nax_q4_zram_n32_sk(tw, bm);
  const std::string fn = "omlx_m5_affine_nax_q4_zram_bm" +
                         std::to_string(bm) + "_n32_sk" +
                         std::to_string(sk) + "_softcap";
  const U32 y_tiles = (t + bm - 1u) / bm;
  const U32 x_tiles = tw.padded_n / 32u;
  const MetalDispatchSize grid{.width = U64(x_tiles) * 32u * sk,
                               .height = y_tiles};
  const MetalDispatchSize threads{.width = 32u * sk};
  const bool use_sb_tiled = (tw.sb_tiled.buffer != nullptr);
  const Ref sb_ref = use_sb_tiled ? tw.sb_tiled : tw.sb;
  const U32 sb_stride_n = use_sb_tiled ? 0u : tw.padded_n;
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(3u);
  e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
  auto &d = e.emit("affine_nax", fn, grid, threads,
                   {x, tw.codes, sb_ref, y});
  e.dynamic(d, 4,
            words({tw.n, tw.k, mp, t, sb_stride_n, sk,
                   std::bit_cast<U32>(output_multiplier),
                   std::bit_cast<U32>(softcap)}),
            tokens_patch);
  return true;
}

inline void linear_affine_nax_swiglu(Encoder &e, const TiledAffineWeight &gw,
                                     const TiledAffineWeight &uw, Ref x,
                                     Ref xs, Ref y, U32 gpu_cores = 64u,
                                     std::optional<U32> explicit_t = {},
                                     U32 row_offset = 0u,
                                     U32 out_stride = 0u,
                                     U32 slice_n = 0u,
                                     bool fused_fwht_out = false) {
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 mp = affine_nax_mp(t);
  const U32 sel_t = nax_effective_select_t(e, explicit_t);
  const auto sel_exp = nax_effective_select_explicit_t(e, explicit_t);
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(3u);
  const std::string tag_g = affine_nax_mode_tag(gw.bits);
  const std::string tag_u = affine_nax_mode_tag(uw.bits);
  const bool mixed_q4_q56 = (tag_g == "q4" && tag_u == "q56") ||
                            (tag_g == "q56" && tag_u == "q4");
  const bool is_slice = (row_offset > 0u) ||
                        (out_stride > 0u && out_stride != gw.n) ||
                        (slice_n > 0u && slice_n != gw.n);
  const auto wide = affine_nax_select_wide(gw, sel_t, sel_exp, gpu_cores);
  if (is_slice || mixed_q4_q56 ||
      (wide == NaxWidePrefillTile::bm64_bn64 && affine_nax_swiglu_out64_enabled())) {
    if ((row_offset % 64u) != 0u || row_offset >= gw.n) {
      throw std::invalid_argument(
          "linear_affine_nax_swiglu out64 requires row_offset % 64 == 0 && row_offset < n");
    }
    const U32 eff_n = (slice_n > 0u) ? slice_n : (gw.n - row_offset);
    if (row_offset + eff_n > gw.n) {
      throw std::invalid_argument("linear_affine_nax_swiglu slice exceeds weight n");
    }
    const U32 eff_stride = (out_stride > 0u) ? out_stride : gw.n;
    const U32 x_tiles = (eff_n + 31u) / 32u;
    const U32 y_tiles = (t + 63u) / 64u;
    const U32 eff_gs = (gw.group_size == 128u && uw.group_size == 128u &&
                        (gw.k % 128u) == 0u)
                           ? 128u
                           : 64u;
    const std::string mode_tag =
        (tag_g == tag_u) ? tag_g : (tag_g + "_" + tag_u);
    const std::string fn = "omlx_m5_affine_nax_" + mode_tag + "_g" +
                           std::to_string(eff_gs) +
                           "_swiglu_bm64_bn64_out64_sk1";
    const MetalDispatchSize grid{.width = U64(x_tiles) * 128u,
                                 .height = y_tiles};
    const MetalDispatchSize threads{.width = 128u};
    e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
    if (!affine_nax_has_high_plane(gw.bits) &&
        !affine_nax_has_high_plane(uw.bits)) {
      auto &d = e.emit("affine_nax", fn, grid, threads,
                       {x, gw.codes, gw.sb, uw.codes, uw.sb, y});
      e.dynamic(d, 6,
                words({eff_n, gw.k, mp, t, gw.padded_n, 1u, row_offset,
                       eff_stride}),
                tokens_patch);
    } else {
      const Ref g_hi = gw.high2.buffer != nullptr ? gw.high2 : gw.codes;
      const Ref u_hi = uw.high2.buffer != nullptr ? uw.high2 : uw.codes;
      auto &d = e.emit("affine_nax", fn, grid, threads,
                       {x, gw.codes, g_hi, gw.sb, uw.codes, u_hi, uw.sb, y});
      e.dynamic(d, 8,
                words({eff_n, gw.k, mp, t, gw.padded_n, 1u, row_offset,
                       eff_stride}),
                tokens_patch);
    }
    return;
  }
  const std::string tag = tag_g;
  if (wide != NaxWidePrefillTile::none) {
    const bool is_64 = (wide == NaxWidePrefillTile::bm64_bn64);
    const U32 tile_m = is_64 ? 64u : 32u;
    const U32 tile_n = is_64 ? 32u : 16u;
    const U32 tptg = is_64 ? 128u : 32u;
    const U32 x_tiles = (gw.padded_n + tile_n - 1u) / tile_n;
    const U32 y_tiles = (t + tile_m - 1u) / tile_m;
    const U32 eff_gs = (gw.group_size == 128u && uw.group_size == 128u &&
                        (gw.k % 128u) == 0u)
                           ? 128u
                           : 64u;
    const std::string fn = "omlx_m5_affine_nax_" + tag + "_g" +
                           std::to_string(eff_gs) + "_swiglu_" +
                           (is_64 ? "bm64_bn64_sk1" : "bm32_bn32_sk1");
    const MetalDispatchSize grid{.width = U64(x_tiles) * tptg,
                                 .height = y_tiles};
    const MetalDispatchSize threads{.width = tptg};
    e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
    if (!affine_nax_has_high_plane(gw.bits)) {
      auto &d = e.emit("affine_nax", fn, grid, threads,
                       {x, gw.codes, gw.sb, uw.codes, uw.sb, y});
      e.dynamic(d, 6, words({gw.n, gw.k, mp, t, gw.padded_n, 1u}),
                tokens_patch);
    } else {
      auto &d = e.emit("affine_nax", fn, grid, threads,
                       {x, gw.codes, gw.high2, gw.sb, uw.codes, uw.high2, uw.sb,
                        y});
      e.dynamic(d, 8, words({gw.n, gw.k, mp, t, gw.padded_n, 1u}),
                tokens_patch);
    }
    return;
  }

  if (affine_nax_mivfp4_zram_eligible(e, gw) &&
      affine_nax_mivfp4_zram_eligible(e, uw) && gw.bits == uw.bits &&
      gw.bn == 16u && uw.bn == 16u) {
    const bool use_sb_tiled =
        (gw.sb_tiled.buffer != nullptr && uw.sb_tiled.buffer != nullptr);
    const Ref g_sb_ref = use_sb_tiled ? gw.sb_tiled : gw.sb;
    const Ref u_sb_ref = use_sb_tiled ? uw.sb_tiled : uw.sb;
    const U32 sb_stride_n = use_sb_tiled ? 0u : gw.padded_n;
    if (fused_fwht_out && (gw.n % 64u) == 0u) {
      const U32 bm_fwht = (sel_t <= 8u) ? 8u : 16u;
      // [MODEL:Qwen3.8-27B] Stage 8B: Enable SK=1 only when t > 16 (Packed B>=2,
      // >=2 M-tiles = 544 TGs -> Conc B=4 272+ agg), keeping SK=2 for B=1 DFlash2 (2.62 ms).
      const bool use_sk1_packed =
          (bm_fwht == 16u) && (t > 16u) && (gw.n >= 16384u) &&
          (gpu_cores >= 64u) &&
          !(std::getenv("OMLX_M5_DISABLE_Q27B_SWIGLU64_SK1_NORM") != nullptr &&
            std::string_view(
                std::getenv("OMLX_M5_DISABLE_Q27B_SWIGLU64_SK1_NORM")) == "1");
      const U32 sk = use_sk1_packed ? 1u : (((gw.k / 64u) >= 2u) ? 2u : 1u);
      const U32 th = 4u * sk * 32u;
      std::string fn = "omlx_m5_affine_nax_" + tag +
                       "_zram_swiglu64_bm" + std::to_string(bm_fwht) +
                       "_sk" + std::to_string(sk) + "_fwht64";
      const bool is_q27b_swi = (gw.n == 17408u && gw.k == 5120u);
      if (gw.bits == 41u && bm_fwht == 16u && sk == 2u &&
          (gw.n % 64u) == 0u && (gw.k % 64u) == 0u && (gw.k / 64u) >= 2u &&
          (is_q27b_swi
               ? affine_nax_q27b_s9_draft16_enabled()
               : (gpu_cores >= 64u && !affine_nax_muse15_s2_mlp_v2_disabled()))) {
        fn += "_v2";
      }
      const MetalDispatchSize grid{.width = U64(gw.n / 64u) * th,
                                   .height = (t + bm_fwht - 1u) / bm_fwht};
      const MetalDispatchSize threads{.width = th};
      e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
      auto &d = e.emit("affine_nax", fn, grid, threads,
                       {x, gw.codes, g_sb_ref, uw.codes, u_sb_ref, y});
      e.dynamic(d, 6, words({gw.n, gw.k, mp, t, sb_stride_n, sk}), tokens_patch);
      return;
    }
    const U32 bm = (sel_t <= 8u)
                       ? 8u
                       : ((sel_t <= 16u ||
                           !affine_nax_mivfp4_swiglu_bm32_enabled())
                              ? 16u
                              : 32u);
    const U32 sk = affine_nax_mivfp4_zram_sk(gw, bm);
    const std::string fn = "omlx_m5_affine_nax_" + tag + "_zram_swiglu_bm" +
                           std::to_string(bm) + "_sk" + std::to_string(sk);
    const MetalDispatchSize grid{.width = U64(gw.padded_n / 16u) * 32u * sk,
                                 .height = (t + bm - 1u) / bm};
    const MetalDispatchSize threads{.width = 32u * sk};
    e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
    auto &d = e.emit("affine_nax", fn, grid, threads,
                     {x, gw.codes, g_sb_ref, uw.codes, u_sb_ref, y});
    e.dynamic(d, 6, words({gw.n, gw.k, mp, t, sb_stride_n, sk}), tokens_patch);
    return;
  }

  if (affine_nax_mivfp4_narrow_eligible(gw) &&
      affine_nax_mivfp4_narrow_eligible(uw) && gw.bits == uw.bits &&
      gw.bn == 16u && uw.bn == 16u) {
    const U32 sk = affine_nax_mivfp4_narrow_sk(gw, true);
    const U32 bm = (sel_t >= 17u) ? 32u : 16u;
    const std::string fn = "omlx_m5_affine_nax_" + tag + "_swiglu_bm" +
                           std::to_string(bm) + "_sk" + std::to_string(sk);
    const MetalDispatchSize grid{.width = U64(gw.padded_n / 16u) * 32u * sk,
                                 .height = (t + bm - 1u) / bm};
    const MetalDispatchSize threads{.width = 32u * sk};
    const bool use_sb_tiled =
        (gw.sb_tiled.buffer != nullptr && uw.sb_tiled.buffer != nullptr);
    const Ref g_sb_ref = use_sb_tiled ? gw.sb_tiled : gw.sb;
    const Ref u_sb_ref = use_sb_tiled ? uw.sb_tiled : uw.sb;
    const U32 sb_stride_n = use_sb_tiled ? 0u : gw.padded_n;
    e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
    auto &d = e.emit("affine_nax", fn, grid, threads,
                     {x, gw.codes, g_sb_ref, uw.codes, u_sb_ref, y});
    e.dynamic(d, 6, words({gw.n, gw.k, mp, t, sb_stride_n, sk}), tokens_patch);
    return;
  }

  if (affine_nax_q5_h1_bm16_eligible(gw) &&
      affine_nax_q5_h1_bm16_eligible(uw) && gw.bn == 16u && uw.bn == 16u) {
    const U32 sk = affine_nax_q5_h1_bm16_swiglu_sk(gw);
    const U32 bm = (sel_t >= 17u) ? 32u : 16u;
    const std::string fn = "omlx_m5_affine_nax_q5_h1_swiglu_bm" +
                           std::to_string(bm) + "_sk" + std::to_string(sk);
    const MetalDispatchSize grid{.width = U64(gw.padded_n / 16u) * 32u * sk,
                                 .height = (t + bm - 1u) / bm};
    const MetalDispatchSize threads{.width = 32u * sk};
    e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
    auto &d = e.emit("affine_nax", fn, grid, threads,
                     {x, gw.codes, gw.high1, gw.sb_tiled, uw.codes, uw.high1,
                      uw.sb_tiled, y});
    e.dynamic(d, 8, words({gw.n, gw.k, mp, t, 0u, sk}), tokens_patch);
    return;
  }

  if (!is_slice && !fused_fwht_out && gw.bits == 8u && uw.bits == 8u &&
      gw.bn == 16u && uw.bn == 16u &&
      affine_nax_q8_zram_bm8_eligible(e, gw, sel_t, t) &&
      affine_nax_q8_zram_bm8_eligible(e, uw, sel_t, t)) {
    const U32 sk = affine_nax_q8_zram_swiglu_bm8_sk(gw);
    const std::string fn =
        "omlx_m5_affine_nax_q8_zram_swiglu_bm8_bns16_sk" + std::to_string(sk);
    const MetalDispatchSize grid{.width = U64(gw.padded_n / 16u) * 32u * sk,
                                 .height = (t + 7u) / 8u};
    const MetalDispatchSize threads{.width = 32u * sk};
    const bool use_sb_tiled =
        (gw.sb_tiled.buffer != nullptr && uw.sb_tiled.buffer != nullptr);
    const Ref g_sb_ref = use_sb_tiled ? gw.sb_tiled : gw.sb;
    const Ref u_sb_ref = use_sb_tiled ? uw.sb_tiled : uw.sb;
    const U32 sb_stride_n = use_sb_tiled ? 0u : gw.padded_n;
    e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
    auto &d = e.emit("affine_nax", fn, grid, threads,
                     {x, gw.codes, g_sb_ref, uw.codes, u_sb_ref, y});
    e.dynamic(d, 6, words({gw.n, gw.k, mp, t, sb_stride_n, sk}), tokens_patch);
    return;
  }

  ensure_affine_nax_xsum(e, x, xs, gw.k, explicit_t);

  const U32 rf = nax_select_row_factor(sel_t);
  const U32 bm = affine_nax_bm(sel_t, rf, 16u, gw.split_k);
  const bool use_sb_tiled =
      (gw.sb_tiled.buffer != nullptr && uw.sb_tiled.buffer != nullptr);
  const Ref g_sb_ref = use_sb_tiled ? gw.sb_tiled : gw.sb;
  const Ref u_sb_ref = use_sb_tiled ? uw.sb_tiled : uw.sb;
  const U32 sb_stride_n = use_sb_tiled ? 0u : gw.padded_n;
  if (bm > 8u) {
    // WP3.1: Cap SwiGLU bm32_n16 at SK <= 4 (12.0 KiB <= 16.0 KiB TG SRAM).
    const U32 eff_sk = (bm == 32u) ? std::min<U32>(gw.split_k, 4u) : gw.split_k;
    const U32 y_tiles = (mp + bm - 1u) / bm;
    const std::string fn = "omlx_m5_affine_nax_" + tag + "_swiglu_bm" +
                           std::to_string(bm) + "_n16_sk" +
                           std::to_string(eff_sk);
    const MetalDispatchSize grid{.width = U64(gw.padded_n / 16u) * 32u * eff_sk,
                                 .height = y_tiles};
    const MetalDispatchSize threads{.width = 32u * eff_sk};
    e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
    if (!affine_nax_has_high_plane(gw.bits)) {
      auto &d = e.emit("affine_nax", fn, grid, threads,
                       {x, gw.codes, g_sb_ref, uw.codes, u_sb_ref, xs, y});
      e.dynamic(d, 7, words({gw.n, gw.k, mp, t, sb_stride_n, eff_sk}),
                tokens_patch);
    } else {
      auto &d = e.emit("affine_nax", fn, grid, threads,
                       {x, gw.codes, gw.high2, g_sb_ref, uw.codes, uw.high2,
                        u_sb_ref, xs, y});
      e.dynamic(d, 9, words({gw.n, gw.k, mp, t, sb_stride_n, eff_sk}),
                tokens_patch);
    }
    return;
  }

  const U32 y_tiles = nax_y_tiles(mp, rf);
  std::string fn = "omlx_m5_affine_nax_" + tag + "_swiglu_n16_sk" +
                   std::to_string(gw.split_k);
  if (rf > 1u) {
    fn += "_rf" + std::to_string(rf);
  }
  const MetalDispatchSize grid{.width = U64(gw.padded_n / 16u) * 32u * gw.split_k,
                               .height = y_tiles};
  const MetalDispatchSize threads{.width = 32u * gw.split_k};
  e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
  if (!affine_nax_has_high_plane(gw.bits)) {
    auto &d = e.emit("affine_nax", fn, grid, threads,
                     {x, gw.codes, g_sb_ref, uw.codes, u_sb_ref, xs, y});
    e.dynamic(d, 7, words({gw.n, gw.k, mp, t, sb_stride_n, gw.split_k}),
              tokens_patch);
  } else {
    auto &d = e.emit("affine_nax", fn, grid, threads,
                     {x, gw.codes, gw.high2, g_sb_ref, uw.codes, uw.high2,
                      u_sb_ref, xs, y});
    e.dynamic(d, 9, words({gw.n, gw.k, mp, t, sb_stride_n, gw.split_k}),
              tokens_patch);
  }
}

// Zero-copy 2..4-way sibling concat for mivfp4 ZRAM Verify/Decode (T=2..32).
// Reads original materialized nax_codes/sb_tiled planes with 0 B extra UMA.
inline std::string affine_nax_mivfp4_zram_concat4_group(
    const Encoder &e, const TiledAffineWeight &p0, U32 total_n,
    std::optional<U32> explicit_t = {}) {
  const U32 sel_t = nax_effective_select_t(e, explicit_t);
  const U32 bm = (sel_t <= 8u) ? 8u : ((sel_t <= 16u) ? 16u : 32u);
  TiledAffineWeight virt = p0;
  virt.n = total_n;
  const U32 sk = affine_nax_mivfp4_zram_sk(virt, bm);
  return "mivfp4.nax." + affine_nax_mode_tag(p0.bits) +
         "_g64.zram_concat4_bm" + std::to_string(bm) + "_bns16.sk" +
         std::to_string(sk) + ".v1";
}

inline void linear_affine_nax_mivfp4_zram_concat4(
    Encoder &e, std::span<const TiledAffineWeight *const> parts, Ref x, Ref y,
    std::optional<U32> explicit_t = {}, U32 gpu_cores = 64u) {
  (void)gpu_cores;
  if (parts.size() < 2u || parts.size() > 4u) {
    throw std::invalid_argument(
        "linear_affine_nax_mivfp4_zram_concat4 requires 2..4 parts");
  }
  const auto &p0 = *parts[0];
  const U32 k = p0.k;
  const U32 bits = p0.bits;
  U32 ns[4] = {0u, 0u, 0u, 0u};
  U32 x_tiles = 0u;
  U32 total_n = 0u;
  bool all_sb_tiled = true;
  for (std::size_t i = 0; i < parts.size(); ++i) {
    const auto &pw = *parts[i];
    if (!is_mivfp4_bits(pw.bits) || pw.bits != bits || pw.k != k ||
        pw.bn != 16u ||
        (pw.sb_tiled.buffer == nullptr && pw.sb.buffer == nullptr) ||
        (i + 1u < parts.size() && (pw.n % 16u) != 0u)) {
      throw std::invalid_argument(
          "linear_affine_nax_mivfp4_zram_concat4 requires homogeneous mivfp4 bn=16 parts");
    }
    if (pw.sb_tiled.buffer == nullptr) {
      all_sb_tiled = false;
    }
    ns[i] = pw.n;
    x_tiles += (pw.n + 15u) / 16u;
    total_n += pw.n;
  }
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 mp = affine_nax_mp(t) | (all_sb_tiled ? 0u : 0x80000000u);
  const U32 sel_t = nax_effective_select_t(e, explicit_t);
  const U32 bm = (sel_t <= 8u) ? 8u : ((sel_t <= 16u) ? 16u : 32u);
  TiledAffineWeight virt = p0;
  virt.n = total_n;
  virt.padded_n = x_tiles * 16u;
  const U32 sk = affine_nax_mivfp4_zram_sk(virt, bm);
  const U32 y_tiles = (t + bm - 1u) / bm;
  const std::string tag = affine_nax_mode_tag(bits);
  const std::string fn = "omlx_m5_affine_nax_" + tag + "_zram_concat4_bm" +
                         std::to_string(bm) + "_sk" + std::to_string(sk);
  const MetalDispatchSize grid{.width = U64(x_tiles) * 32u * sk,
                               .height = y_tiles};
  const MetalDispatchSize threads{.width = 32u * sk};
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(6u);
  const auto &p1 = *parts[1];
  const auto &p2 = (parts.size() >= 3u) ? *parts[2] : p0;
  const auto &p3 = (parts.size() >= 4u) ? *parts[3] : p0;
  auto pick_sb = [&](const TiledAffineWeight &pw) -> Ref {
    return all_sb_tiled ? pw.sb_tiled : pw.sb;
  };
  e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
  auto &d = e.emit("affine_nax", fn, grid, threads,
                   {x, p0.codes, pick_sb(p0), p1.codes, pick_sb(p1), p2.codes,
                    pick_sb(p2), p3.codes, pick_sb(p3), y});
  e.dynamic(d, 10, words({ns[0], ns[1], ns[2], ns[3], k, mp, t, total_n}),
            tokens_patch);
}

inline bool affine_nax_hybrid_concat4_bm16_32_enabled() noexcept {
  if (const char *env = std::getenv("OMLX_M5_DISABLE_HYBRID_CONCAT4_BM16_32");
      env != nullptr && std::string_view(env) == "1") {
    return false;
  }
  return true;
}

inline U32 affine_nax_hybrid_concat4_select_bm(U32 sel_t) noexcept {
  if (!affine_nax_hybrid_concat4_bm16_32_enabled() || sel_t <= 8u) {
    return 8u;
  }
  if (sel_t <= 16u) {
    return 16u;
  }
  return 32u;
}

// Stage-4 P5b-1: BM=8/16/32 Hybrid 2..4-Output Direct-Dest NAX GEMM (T=1..32).
// Mixes MIVFP4 (e2m1/gauss) + Q8 (inline xsum, 0 standalone xsum_g64) and
// writes directly to separate destinations out0..out3 (0 concat_out, 0 split).
inline bool affine_nax_hybrid_concat4_bm8_eligible(
    const Encoder &e, std::span<const TiledAffineWeight *const> parts,
    std::optional<U32> explicit_t = {}, U32 gpu_cores = 64u) {
  (void)gpu_cores;
  if (!affine_nax_concat4_bm8_enabled() || !affine_nax_apple10_or_forced(e)) {
    return false;
  }
  if (parts.size() < 2u || parts.size() > 4u || parts[0] == nullptr) {
    return false;
  }
  const U32 max_t = affine_nax_hybrid_concat4_bm16_32_enabled() ? 32u : 24u;
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 sel_t = nax_effective_select_t(e, explicit_t);
  if (t < 1u || t > max_t || sel_t > max_t) {
    return false;
  }
  const U32 k = parts[0]->k;
  if (k < 64u || (k % 64u) != 0u) {
    return false;
  }
  U32 total_n = 0u;
  for (std::size_t i = 0; i < parts.size(); ++i) {
    const auto *pw = parts[i];
    if (pw == nullptr || pw->k != k || pw->bn != 16u || pw->n == 0u ||
        (pw->sb_tiled.buffer == nullptr && pw->sb.buffer == nullptr)) {
      return false;
    }
    if (!is_mivfp4_bits(pw->bits) && pw->bits != 8u) {
      return false;
    }
    total_n += pw->n;
  }
  return total_n > 0u && total_n < 65536u;
}

inline U32 affine_nax_hybrid_concat4_bm8_sk(U32 k) {
  const U32 groups = k / 64u;
  U32 sk = (groups >= 8u) ? 8u : 4u;
  if (const char *env = std::getenv("OMLX_M5_AFFINE_NAX_SK")) {
    const U32 v = U32(std::strtoul(env, nullptr, 10));
    if (v == 4u) {
      sk = 4u;
    } else if (v == 8u && groups >= 8u) {
      sk = 8u;
    }
  }
  return sk;
}

inline std::string affine_nax_hybrid_concat4_bm8_group(
    std::span<const TiledAffineWeight *const> parts, U32 k, U32 bm = 8u) {
  const U32 sk = affine_nax_hybrid_concat4_bm8_sk(k);
  std::string grp = "hybrid.nax.concat4_bm" + std::to_string(bm) +
                    "_bns16.sk" + std::to_string(sk);
  for (const auto *pw : parts) {
    if (pw != nullptr) {
      grp += ".";
      grp += affine_nax_mode_tag(pw->bits);
    }
  }
  grp += ".v1";
  return grp;
}

inline void linear_affine_nax_hybrid_concat4_bm8(
    Encoder &e, std::span<const TiledAffineWeight *const> parts, Ref x,
    std::span<const Ref> outs, std::optional<U32> explicit_t = {},
    U32 gpu_cores = 64u) {
  (void)gpu_cores;
  if (parts.size() < 2u || parts.size() > 4u || outs.size() != parts.size()) {
    throw std::invalid_argument(
        "linear_affine_nax_hybrid_concat4_bm8 requires 2..4 parts and matching outs");
  }
  const auto &p0 = *parts[0];
  const U32 k = p0.k;
  U32 ns[4] = {0u, 0u, 0u, 0u};
  U32 x_tiles = 0u;
  U32 packed_bits = 0u;
  U32 sb_layout_mask = 0u;
  for (std::size_t i = 0; i < parts.size(); ++i) {
    const auto &pw = *parts[i];
    if ((!is_mivfp4_bits(pw.bits) && pw.bits != 8u) || pw.k != k ||
        pw.bn != 16u || pw.n == 0u ||
        (pw.sb_tiled.buffer == nullptr && pw.sb.buffer == nullptr)) {
      throw std::invalid_argument(
          "linear_affine_nax_hybrid_concat4_bm8 requires bn=16 mivfp4/q8 parts with matching k");
    }
    ns[i] = pw.n;
    x_tiles += (pw.n + 15u) / 16u;
    packed_bits |= (pw.bits & 0xFFu) << (i * 8u);
    if (pw.sb_tiled.buffer == nullptr) {
      sb_layout_mask |= (1u << i);
    }
  }
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 sel_t = nax_effective_select_t(e, explicit_t);
  const U32 bm = affine_nax_hybrid_concat4_select_bm(sel_t);
  const U32 sk = affine_nax_hybrid_concat4_bm8_sk(k);
  const U32 y_tiles = (t + bm - 1u) / bm;
  const std::string fn = "omlx_m5_affine_nax_hybrid_concat4_bm" +
                         std::to_string(bm) + "_bns16_sk" +
                         std::to_string(sk);
  const MetalDispatchSize grid{.width = U64(x_tiles) * 32u * sk,
                               .height = y_tiles};
  const MetalDispatchSize threads{.width = 32u * sk};
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(5u);
  const auto &p1 = *parts[1];
  const auto &p2 = (parts.size() >= 3u) ? *parts[2] : p0;
  const auto &p3 = (parts.size() >= 4u) ? *parts[3] : p0;
  const Ref o0 = outs[0];
  const Ref o1 = outs[1];
  const Ref o2 = (outs.size() >= 3u) ? outs[2] : o0;
  const Ref o3 = (outs.size() >= 4u) ? outs[3] : o0;
  auto pick_sb = [](const TiledAffineWeight &pw) -> Ref {
    return pw.sb_tiled.buffer != nullptr ? pw.sb_tiled : pw.sb;
  };
  e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
  auto &d = e.emit("affine_nax", fn, grid, threads,
                   {x, p0.codes, pick_sb(p0), p1.codes, pick_sb(p1), p2.codes,
                    pick_sb(p2), p3.codes, pick_sb(p3), o0, o1, o2, o3});
  e.dynamic(d, 13,
            words({ns[0], ns[1], ns[2], ns[3], k, t, packed_bits,
                   sb_layout_mask}),
            tokens_patch);
}

// [MODEL:Qwen3.8-27B] M<=16 Zero-Dispatch Layer Fusion emitters:
//   1. linear_affine_nax_add_sq_m16: hidden += x @ W^T + per-row 64-bit rms_sq
//   2. linear_affine_nax_hybrid_concat4_norm_m16: fused RMSNorm + 2..4-way Q8/MIVFP4 QKV(ZAB)
//   3. linear_affine_nax_swiglu64_fwht_norm_m16: fused RMSNorm + SwiGLU + FWHT64
inline bool affine_nax_q27b_s9_mlp16_enabled() noexcept {
  const char *dis = std::getenv("OMLX_M5_DISABLE_Q27B_S9_MLP16");
  return !(dis != nullptr && std::string_view(dis) == "1");
}

inline bool affine_nax_q27b_s9_gdn16_enabled() noexcept {
  const char *dis = std::getenv("OMLX_M5_DISABLE_Q27B_S9_GDN16");
  return !(dis != nullptr && std::string_view(dis) == "1");
}

inline bool linear_affine_nax_add_sq_m16(Encoder &e, const TiledAffineWeight &tw,
                                         Ref x, Ref hidden_io, Ref rms_sq_buf,
                                         U32 sq_slot_base, bool inline_fwht = false,
                                         std::optional<U32> explicit_t = {}) {
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 sel_t = nax_effective_select_t(e, explicit_t);
  if (t < 1u || t > 16u || sel_t > 16u || tw.bn != 16u ||
      (tw.k % 64u) != 0u || (tw.k / 64u) < 8u ||
      (tw.sb_tiled.buffer == nullptr && tw.sb.buffer == nullptr)) {
    return false;
  }
  const U32 mp = affine_nax_mp(t);
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(3u);
  const bool use_sb_tiled = (tw.sb_tiled.buffer != nullptr);
  const Ref sb_ref = use_sb_tiled ? tw.sb_tiled : tw.sb;
  const U32 sb_stride_n = use_sb_tiled ? 0u : tw.padded_n;

  if (is_mivfp4_bits(tw.bits) && affine_nax_mivfp4_zram_eligible(e, tw)) {
    const U32 sk = affine_nax_mivfp4_zram_sk(tw, 16u);
    if (sk != 8u) {
      return false;
    }
    const bool use_bn32 = affine_nax_mivfp4_zram_bm16_bn32_match(tw, 16u, sk);
    if (inline_fwht && !(use_bn32 && affine_nax_mivfp4_zram_bm16_bn32_inline_fwht_enabled())) {
      return false;
    }
    const std::string tag = affine_nax_mode_tag(tw.bits);
    const bool use_s9_mlp_down_v2 =
        !inline_fwht && use_bn32 && tw.bits == 41u && tw.n == 5120u &&
        tw.k == 17408u && affine_nax_q27b_s9_mlp16_enabled();
    const bool use_s9_gdn_out_v2 =
        !inline_fwht && use_bn32 && tw.bits == 41u && tw.n == 5120u &&
        tw.k == 6144u && affine_nax_q27b_s9_gdn16_enabled();
    const std::string fn =
        (use_s9_mlp_down_v2 || use_s9_gdn_out_v2)
            ? "omlx_m5_affine_nax_mivfp4_gauss_zram_bm16_bn32_bns16_sk8_add_sq_v2"
            : (use_bn32
                   ? ("omlx_m5_affine_nax_" + tag +
                      "_zram_bm16_bn32_bns16_sk8" +
                      (inline_fwht ? "_fwht64_add_sq" : "_add_sq"))
                   : ("omlx_m5_affine_nax_" + tag +
                      "_zram_bm16_bns16_sk8_add_sq"));
    const U32 x_tiles =
        use_bn32 ? ((tw.padded_n + 31u) / 32u) : ((tw.padded_n + 15u) / 16u);
    const MetalDispatchSize grid{.width = U64(x_tiles) * 32u * sk, .height = 1u};
    const MetalDispatchSize threads{.width = 32u * sk};
    e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
    auto &d = e.emit("affine_nax", fn, grid, threads,
                     {x, tw.codes, sb_ref, hidden_io, rms_sq_buf});
    e.dynamic(d, 5, words({tw.n, tw.k, mp, t, sb_stride_n, sk, sq_slot_base}),
              tokens_patch);
    return true;
  }
  if (tw.bits == 8u && affine_nax_q8_zram_bm8_eligible(e, tw, sel_t, t)) {
    const U32 sk = affine_nax_q8_zram_bm8_sk(tw);
    if (sk != 8u) {
      return false;
    }
    const std::string fn =
        std::string("omlx_m5_affine_nax_q8_zram_bm16_bns16_sk8") +
        (inline_fwht ? "_fwht64_add_sq" : "_add_sq");
    const U32 x_tiles = (tw.padded_n + 15u) / 16u;
    const MetalDispatchSize grid{.width = U64(x_tiles) * 32u * sk, .height = 1u};
    const MetalDispatchSize threads{.width = 32u * sk};
    e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
    auto &d = e.emit("affine_nax", fn, grid, threads,
                     {x, tw.codes, sb_ref, hidden_io, rms_sq_buf});
    e.dynamic(d, 5, words({tw.n, tw.k, mp, t, sb_stride_n, sk, sq_slot_base}),
              tokens_patch);
    return true;
  }
  return false;
}

inline bool linear_affine_nax_swiglu64_fwht_norm_m16(
    Encoder &e, const TiledAffineWeight &gw, const TiledAffineWeight &uw,
    Ref hidden, Ref norm_w, Ref rms_sq_buf, Ref y, U32 sq_slot_base,
    float eps, float w_off, std::optional<U32> explicit_t = {}) {
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 sel_t = nax_effective_select_t(e, explicit_t);
  if (t < 1u || t > 16u || sel_t > 16u || gw.bn != 16u || uw.bn != 16u ||
      gw.bits != uw.bits || !is_mivfp4_bits(gw.bits) ||
      (gw.n % 64u) != 0u || (gw.k % 64u) != 0u || (gw.k / 64u) < 2u ||
      !affine_nax_mivfp4_zram_eligible(e, gw) ||
      !affine_nax_mivfp4_zram_eligible(e, uw)) {
    return false;
  }
  const U32 mp = affine_nax_mp(t);
  const bool use_s9_mlp_swi_v2 =
      gw.bits == 41u &&
      ((gw.n == 17408u && gw.k == 5120u)
           ? affine_nax_q27b_s9_mlp16_enabled()
           : ((gw.n % 64u) == 0u && (gw.k % 64u) == 0u && (gw.k / 64u) >= 2u &&
              !affine_nax_muse15_s2_mlp_v2_disabled()));
  // [MODEL:Qwen3.8-27B] Stage 7 (WI7.4): Default ON SK=1 SwiGLU64+norm (-0.717 ms MLP in hw_counter_probe).
  const bool use_sk1 = !use_s9_mlp_swi_v2 && []() noexcept {
    const char *dis = std::getenv("OMLX_M5_DISABLE_Q27B_SWIGLU64_SK1_NORM");
    return !(dis != nullptr && std::string_view(dis) == "1");
  }();
  const U32 sk = use_s9_mlp_swi_v2 ? 2u : (use_sk1 ? 1u : 2u);
  const U32 th = 4u * sk * 32u;
  const bool use_sb_tiled =
      (gw.sb_tiled.buffer != nullptr && uw.sb_tiled.buffer != nullptr);
  const Ref g_sb_ref = use_sb_tiled ? gw.sb_tiled : gw.sb;
  const Ref u_sb_ref = use_sb_tiled ? uw.sb_tiled : uw.sb;
  const U32 sb_stride_n = use_sb_tiled ? 0u : gw.padded_n;
  const std::string tag = affine_nax_mode_tag(gw.bits);
  const std::string fn =
      use_s9_mlp_swi_v2
          ? "omlx_m5_affine_nax_mivfp4_gauss_zram_swiglu64_bm16_sk2_fwht64_norm_v2"
          : ("omlx_m5_affine_nax_" + tag + "_zram_swiglu64_bm16_sk" +
             std::to_string(sk) + "_fwht64_norm");
  const MetalDispatchSize grid{.width = U64(gw.n / 64u) * th, .height = 1u};
  const MetalDispatchSize threads{.width = th};
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(3u);
  e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
  auto &d = e.emit("affine_nax", fn, grid, threads,
                   {hidden, norm_w, rms_sq_buf, gw.codes, g_sb_ref, uw.codes,
                    u_sb_ref, y});
  e.dynamic(d, 8,
            words({gw.n, gw.k, mp, t, sb_stride_n, sk, sq_slot_base,
                   std::bit_cast<U32>(eps), std::bit_cast<U32>(w_off)}),
            tokens_patch);
  return true;
}

// [MODEL:Qwen3.8-27B] Stage 8B (WI8B.3): SK=2 on 3-way Attn QKV+gate concat_norm
// hides Q8 v_proj tail via 4x TG residency (-0.14 ms isolated / -0.12 ms mono in hw_counter_probe);
// 4-way GDN qkvz_ab keeps SK=8 (fastest in hw_counter_probe).
inline bool affine_nax_hybrid_concat3_attn_sk2_enabled() noexcept {
  const char *v = std::getenv("OMLX_M5_DISABLE_Q27B_ATTN_CONCAT3_SK2");
  return !(v != nullptr && std::string_view(v) == "1");
}

inline bool linear_affine_nax_hybrid_concat4_norm_m16(
    Encoder &e, std::span<const TiledAffineWeight *const> parts, Ref hidden,
    Ref norm_w, Ref rms_sq_buf, std::span<const Ref> outs, U32 sq_slot_base,
    float eps, float w_off, std::optional<U32> explicit_t = {}) {
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 sel_t = nax_effective_select_t(e, explicit_t);
  if (t < 2u || t > 16u || sel_t > 16u ||
      !affine_nax_hybrid_concat4_bm8_eligible(e, parts, explicit_t, 64u)) {
    return false;
  }
  const auto &p0 = *parts[0];
  const U32 k = p0.k;
  if (affine_nax_hybrid_concat4_bm8_sk(k) != 8u) {
    return false;
  }
  const bool use_sk2 =
      (parts.size() == 3u) && affine_nax_hybrid_concat3_attn_sk2_enabled();
  const U32 sk = use_sk2 ? 2u : 8u;
  U32 ns[4] = {0u, 0u, 0u, 0u};
  U32 x_tiles = 0u;
  U32 packed_bits = 0u;
  U32 sb_layout_mask = 0u;
  for (std::size_t i = 0; i < parts.size(); ++i) {
    const auto &pw = *parts[i];
    ns[i] = pw.n;
    x_tiles += (pw.n + 15u) / 16u;
    packed_bits |= (pw.bits & 0xFFu) << (i * 8u);
    if (pw.sb_tiled.buffer == nullptr) {
      sb_layout_mask |= (1u << i);
    }
  }
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(5u);
  const auto &p1 = *parts[1];
  const auto &p2 = (parts.size() >= 3u) ? *parts[2] : p0;
  const auto &p3 = (parts.size() >= 4u) ? *parts[3] : p0;
  const Ref o0 = outs[0];
  const Ref o1 = outs[1];
  const Ref o2 = (outs.size() >= 3u) ? outs[2] : o0;
  const Ref o3 = (outs.size() >= 4u) ? outs[3] : o0;
  auto pick_sb = [](const TiledAffineWeight &pw) -> Ref {
    return pw.sb_tiled.buffer != nullptr ? pw.sb_tiled : pw.sb;
  };
  const char *fn =
      use_sk2 ? "omlx_m5_affine_nax_hybrid_concat4_bm16_bns16_sk2_norm"
              : "omlx_m5_affine_nax_hybrid_concat4_bm16_bns16_sk8_norm";
  e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
  auto &d = e.emit("affine_nax", fn,
                   {.width = U64(x_tiles) * 32u * sk, .height = 1u},
                   {.width = 32u * sk},
                   {hidden, norm_w, rms_sq_buf, p0.codes, pick_sb(p0),
                    p1.codes, pick_sb(p1), p2.codes, pick_sb(p2), p3.codes,
                    pick_sb(p3), o0, o1, o2, o3});
  e.dynamic(d, 15,
            words({ns[0], ns[1], ns[2], ns[3], k, t, packed_bits,
                   sb_layout_mask, sq_slot_base, std::bit_cast<U32>(eps),
                   std::bit_cast<U32>(w_off)}),
            tokens_patch);
  return true;
}

inline bool affine_nax_inline_fwht_bm8_eligible(
    const Encoder &e, const TiledAffineWeight &tw,
    std::optional<U32> explicit_t = {}, U32 gpu_cores = 64u,
    U32 row_offset = 0u, U32 out_stride = 0u, U32 slice_n = 0u) {
  if (!affine_nax_inline_fwht_bm8_enabled() ||
      !affine_nax_apple10_or_forced(e)) {
    return false;
  }
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 sel_t = nax_effective_select_t(e, explicit_t);
  const auto sel_exp = nax_effective_select_explicit_t(e, explicit_t);
  const bool is_slice = (row_offset > 0u) ||
                        (out_stride > 0u && out_stride != tw.n) ||
                        (slice_n > 0u && slice_n != tw.n);
  const U32 fwht_max_t = q4_s10_wide_verify_enabled() ? 32u : 24u;
  if (is_slice || sel_t > fwht_max_t || t > fwht_max_t ||
      affine_nax_select_wide(tw, sel_t, sel_exp, gpu_cores) !=
          NaxWidePrefillTile::none) {
    return false;
  }
  if (is_mivfp4_bits(tw.bits)) {
    if (const char *dis = std::getenv("OMLX_M5_DISABLE_MIVFP4_ZRAM");
        dis != nullptr && std::string_view(dis) == "1") {
      return false;
    }
    // [MODEL:Qwen3.8-27B] Hoist single-pass emit_fwht64_bf16 + 53-GPR zram_bm8 /
    // zram_bm{16,32} when M > 8 (avoids 2x-3x DRAM re-reads) OR wide N >= 4096
    // (saves -2.97 ms vs 320-384x redundant in-reg H_64 butterflies at M=8).
    if (affine_nax_mivfp4_fwht_bm16_hoist_enabled() &&
        (sel_t > 8u || t > 8u || tw.n >= 4096u)) {
      return false;
    }
    return affine_nax_mivfp4_narrow_eligible(tw) &&
           (tw.bn == 16u || tw.bn == 32u);
  }
  return affine_nax_q8_zram_bm8_eligible(e, tw, sel_t, t);
}

// FWHT-64 wrapper for W4A16 affine_nax linear (in-register BM=8 on Apple10 when
// eligible; otherwise rotates x -> x_rot_scratch).
inline void linear_affine_nax_fwht64(Encoder &e, const TiledAffineWeight &tw,
                                     Ref x, Ref x_rot_scratch, Ref xs, Ref y,
                                     std::optional<U32> explicit_t = {},
                                     U32 gpu_cores = 64u,
                                     U32 row_offset = 0u,
                                     U32 out_stride = 0u,
                                     U32 slice_n = 0u) {
  {
    // [MODEL:Qwen3.8-27B] Stage 7 (WI7.4): M=16 BN=32 inline FWHT-64 for K>=4096, N>=4096.
    const U32 t = explicit_t.value_or(e.profile.capacity);
    const U32 sel_t = nax_effective_select_t(e, explicit_t);
    const auto sel_exp = nax_effective_select_explicit_t(e, explicit_t);
    const bool is_slice = (row_offset > 0u) ||
                          (out_stride > 0u && out_stride != tw.n) ||
                          (slice_n > 0u && slice_n != tw.n);
    const U32 bm = (sel_t <= 8u) ? 8u : ((sel_t <= 16u) ? 16u : 32u);
    const U32 sk = is_mivfp4_bits(tw.bits) ? affine_nax_mivfp4_zram_sk(tw, bm) : 0u;
    if (!is_slice && is_mivfp4_bits(tw.bits) && t <= 16u && bm == 16u &&
        sk == 8u && affine_nax_mivfp4_zram_eligible(e, tw) &&
        affine_nax_select_wide(tw, sel_t, sel_exp, gpu_cores) ==
            NaxWidePrefillTile::none &&
        affine_nax_mivfp4_zram_bm16_bn32_match(tw, 16u, 8u) &&
        affine_nax_mivfp4_zram_bm16_bn32_inline_fwht_enabled()) {
      const U32 mp = affine_nax_mp(t);
      const std::optional<U32> tokens_patch =
          explicit_t.has_value() ? std::nullopt : std::optional<U32>(3u);
      const U32 x_tiles = (tw.padded_n + 31u) / 32u;
      const U32 y_tiles = (t + 15u) / 16u;
      const std::string tag = affine_nax_mode_tag(tw.bits);
      const std::string fn =
          "omlx_m5_affine_nax_" + tag + "_zram_bm16_bn32_bns16_sk8_fwht64";
      const MetalDispatchSize grid{.width = U64(x_tiles) * 32u * sk,
                                   .height = y_tiles};
      const MetalDispatchSize threads{.width = 32u * sk};
      const bool use_sb_tiled = (tw.sb_tiled.buffer != nullptr);
      const Ref sb_ref = use_sb_tiled ? tw.sb_tiled : tw.sb;
      const U32 sb_stride_n = use_sb_tiled ? 0u : tw.padded_n;
      e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
      auto &d = e.emit("affine_nax", fn, grid, threads,
                       {x, tw.codes, sb_ref, y});
      e.dynamic(d, 4, words({tw.n, tw.k, mp, t, sb_stride_n, sk}), tokens_patch);
      return;
    }
  }
  if (affine_nax_inline_fwht_bm8_eligible(e, tw, explicit_t, gpu_cores,
                                          row_offset, out_stride, slice_n)) {
    const U32 t = explicit_t.value_or(e.profile.capacity);
    const U32 mp = affine_nax_mp(t);
    const std::optional<U32> tokens_patch =
        explicit_t.has_value() ? std::nullopt : std::optional<U32>(3u);
    const U32 sel_t = nax_effective_select_t(e, explicit_t);
    const U32 sk = is_mivfp4_bits(tw.bits) ? affine_nax_mivfp4_zram_sk(tw, 8u)
                                           : affine_nax_q8_zram_bm8_sk(tw);
    const U32 bm16_max_t = q4_s10_wide_verify_enabled() ? 32u : 16u;
    const U32 bm = (!is_mivfp4_bits(tw.bits) && affine_nax_q8_zram_bm16_enabled() &&
                    sel_t >= 9u && sel_t <= bm16_max_t && t <= bm16_max_t &&
                    sk >= 2u)
                       ? 16u
                       : 8u;
    const U32 x_tiles = (tw.padded_n + 15u) / 16u;
    const U32 y_tiles = (t + bm - 1u) / bm;
    const std::string tag = affine_nax_mode_tag(tw.bits);
    const std::string fn = "omlx_m5_affine_nax_" + tag + "_zram_bm" +
                           std::to_string(bm) + "_bns" +
                           std::to_string(tw.bn) + "_sk" + std::to_string(sk) +
                           "_fwht64";
    const MetalDispatchSize grid{.width = U64(x_tiles) * 32u * sk,
                                 .height = y_tiles};
    const MetalDispatchSize threads{.width = 32u * sk};
    const bool use_sb_tiled = (tw.sb_tiled.buffer != nullptr);
    const Ref sb_ref = use_sb_tiled ? tw.sb_tiled : tw.sb;
    const U32 sb_stride_n = use_sb_tiled ? 0u : tw.padded_n;
    e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
    auto &d = e.emit("affine_nax", fn, grid, threads,
                     {x, tw.codes, sb_ref, y});
    e.dynamic(d, 4, words({tw.n, tw.k, mp, t, sb_stride_n, sk}), tokens_patch);
    return;
  }
  const U32 sel_t = nax_effective_select_t(e, explicit_t);
  const auto sel_exp = nax_effective_select_explicit_t(e, explicit_t);
  const bool is_slice = (row_offset > 0u) ||
                        (out_stride > 0u && out_stride != tw.n) ||
                        (slice_n > 0u && slice_n != tw.n);
  const bool uses_bf16_only =
      is_slice ||
      (affine_nax_select_wide(tw, sel_t, sel_exp, gpu_cores) !=
       NaxWidePrefillTile::none) ||
      affine_nax_mivfp4_narrow_eligible(tw) ||
      affine_nax_q5_h1_bm16_eligible(tw);
  if (uses_bf16_only) {
    emit_fwht64_bf16(e, x, x_rot_scratch, tw.k, explicit_t);
  } else {
    ensure_affine_fwht64_xsum(e, x, x_rot_scratch, xs, tw.k, explicit_t);
  }
  linear_affine_nax(e, tw, x_rot_scratch, xs, y, explicit_t, gpu_cores,
                    row_offset, out_stride, slice_n);
}

// WP3.1 Mode B: Zero-Ws W4A16 out64 Gate + Up + SwiGLU + fused FWHT-64 + GS64 INT8 epilogue.
// Directly produces (qa_out, sa_out, ra_out) for a W4A8 fwht64 down_proj with 0 extra dispatches.
// If also_write_bf16 == true (Bypass LoRA / tensor inspection), also writes unrotated SwiGLU to y_bf16.
inline void linear_affine_nax_swiglu_fwht64_a8(
    Encoder &e, const TiledAffineWeight &gw, const TiledAffineWeight &uw, Ref x,
    Ref qa_out, Ref sa_out, Ref ra_out, Ref opt_y_bf16, bool also_write_bf16,
    U32 a8_mp, std::optional<U32> explicit_t = {}, U32 row_offset = 0u,
    U32 out_stride = 0u, U32 slice_n = 0u, bool skip_ra_out = false) {
  if (gw.n != uw.n || gw.k != uw.k || gw.bn != 16u || uw.bn != 16u ||
      (gw.k % 64u) != 0u || (gw.n % 64u) != 0u || (row_offset % 64u) != 0u ||
      row_offset >= gw.n) {
    throw std::invalid_argument(
        "linear_affine_nax_swiglu_fwht64_a8 requires bn=16, k%64==0, n%64==0, row_offset%64==0");
  }
  const U32 eff_n = (slice_n > 0u) ? slice_n : (gw.n - row_offset);
  if (row_offset + eff_n > gw.n || (eff_n % 64u) != 0u) {
    throw std::invalid_argument(
        "linear_affine_nax_swiglu_fwht64_a8 slice must be 64-aligned within n");
  }
  const U32 eff_stride = (out_stride > 0u) ? out_stride : gw.n;
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 x_tiles = eff_n / 64u;
  const U32 y_tiles = (t + 63u) / 64u;
  const U32 eff_gs = (gw.group_size == 128u && uw.group_size == 128u &&
                      (gw.k % 128u) == 0u)
                         ? 128u
                         : 64u;
  const std::string tag_g = affine_nax_mode_tag(gw.bits);
  const std::string tag_u = affine_nax_mode_tag(uw.bits);
  const std::string mode_tag =
      (tag_g == tag_u) ? tag_g : (tag_g + "_" + tag_u);
  const std::string fn = "omlx_m5_affine_nax_" + mode_tag + "_g" +
                         std::to_string(eff_gs) +
                         "_swiglu_bm64_bn64_out64_sk1_fwht64_a8";
  const MetalDispatchSize grid{.width = U64(x_tiles) * 256u, .height = y_tiles};
  const MetalDispatchSize threads{.width = 256u};
  const std::optional<U32> tokens_patch =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>(3u);
  const U32 epi_flags =
      (also_write_bf16 ? 1u : 0u) | (skip_ra_out ? 2u : 0u);
  e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
  if (!affine_nax_has_high_plane(gw.bits) &&
      !affine_nax_has_high_plane(uw.bits)) {
    auto &d = e.emit("affine_nax", fn, grid, threads,
                     {x, gw.codes, gw.sb, uw.codes, uw.sb, qa_out, sa_out,
                      ra_out, opt_y_bf16});
    e.dynamic(d, 9,
              words({eff_n, gw.k, a8_mp, t, gw.padded_n, epi_flags, row_offset,
                     eff_stride}),
              tokens_patch);
  } else {
    const Ref g_hi = gw.high2.buffer != nullptr ? gw.high2 : gw.codes;
    const Ref u_hi = uw.high2.buffer != nullptr ? uw.high2 : uw.codes;
    auto &d = e.emit("affine_nax", fn, grid, threads,
                     {x, gw.codes, g_hi, gw.sb, uw.codes, u_hi, uw.sb, qa_out,
                      sa_out, ra_out, opt_y_bf16});
    e.dynamic(d, 11,
              words({eff_n, gw.k, a8_mp, t, gw.padded_n, epi_flags, row_offset,
                     eff_stride}),
              tokens_patch);
  }
}

inline void linear_affine_nax_q4_swiglu(Encoder &e, const TiledAffineWeight &gw,
                                        const TiledAffineWeight &uw, Ref x,
                                        Ref xs, Ref y) {
  linear_affine_nax_swiglu(e, gw, uw, x, xs, y);
}

} // namespace omlx::m5::detail::forward
