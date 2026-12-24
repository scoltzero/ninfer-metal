#include "omlx_m5/dflash_forward.h"
#include "omlx_m5/attention.h"
#include "omlx_m5/kv_accel.h"
#include "affine_nax_cache.h"
#include "bf16_nax.h"
#include "forward_plan.h"
#include "mxfp4_nax_cache.h"
#include "silicon_tuning.h"
#include "spinquant_r1_cache.h"

#include <array>
#include <cmath>
#include <cstring>
#include <deque>
#include <mutex>
#include <numeric>
#include <set>

namespace omlx::m5 {
using namespace detail::forward;

namespace {
struct SelectorParams {
  U32 vocab, hidden, rank, top_k, blocks, groups, width, anchor, position;
  float temperature;
  float uniforms[15];
};
static_assert(sizeof(SelectorParams) == 100);
struct SelectorTwoSpanParamsHost {
  U32 active_vocab = 0, prefix_n = 0, tail_start = 0, pad = 0;
};
static_assert(sizeof(SelectorTwoSpanParamsHost) == 16);
struct DFlashCompactHeadRowsParamsHost {
  U32 count = 0, h = 0, pad0 = 0, pad1 = 0;
  std::array<U32, 8> src_slots{};
};
static_assert(sizeof(DFlashCompactHeadRowsParamsHost) == 48);
struct SelectorMultiSpanParamsHost {
  U32 span0_active = 0, span0_prefix_n = 0, span0_tail_start = 0;
  U32 span1_elem_off = 0, span1_vocab_start = 0, span1_n = 0;
  U32 span2_elem_off = 0, span2_vocab_start = 0, span2_n = 0;
  U32 pad0 = 0;
  std::array<U32, 8> slot_span_count{};
  std::array<U32, 8> slot_compact_idx{};
};
static_assert(sizeof(SelectorMultiSpanParamsHost) == 104);
struct DFlashVocabSpan {
  U32 prefix_n = 0;
  U32 tail_start = 0;
  U32 tail_n = 0;
  U32 active_vocab = 0;
};
struct ContextGatherOffsetHost {
  U32 tokens = 0, width = 0, position = 0, ring_rows = 0;
  U32 dst_row_offset = 0, pad0 = 0, pad1 = 0, pad2 = 0;
};
static_assert(sizeof(ContextGatherOffsetHost) == 32);
struct ContextRopeAppendOffsetHost {
  U32 tokens = 0, kv_heads = 0, dim = 0, position = 0, capacity = 0;
  float epsilon = 0.0f, theta = 0.0f;
  U32 src_row_offset = 0;
};
static_assert(sizeof(ContextRopeAppendOffsetHost) == 32);
struct BatchedConvParamsHost {
  U32 batch_size = 0, hidden = 0, group_size = 0, output_half = 0;
  std::array<U32, 8> slot_widths{};
};
static_assert(sizeof(BatchedConvParamsHost) == 48);
struct BatchedConvAddNormParamsHost {
  U32 batch_size = 0, hidden = 0, group_size = 0;
  float epsilon = 0.0f;
  std::array<U32, 8> slot_widths{};
};
static_assert(sizeof(BatchedConvAddNormParamsHost) == 48);
struct BatchedQkRopeStridedParamsHost {
  U32 batch_size = 0, q_heads = 0, kv_heads = 0, dim = 0, qkv_stride = 0;
  float epsilon = 0.0f, theta = 0.0f;
  U32 pad = 0;
  std::array<U32, 8> slot_widths{};
  std::array<U32, 8> slot_positions{};
};
static_assert(sizeof(BatchedQkRopeStridedParamsHost) == 96);
struct BatchedRopeParamsHost {
  U32 batch_size = 0, heads = 0, dim = 0, pad = 0;
  float epsilon = 0.0f, theta = 0.0f;
  std::array<U32, 8> slot_widths{};
  std::array<U32, 8> slot_positions{};
};
static_assert(sizeof(BatchedRopeParamsHost) == 88);
struct DraftAheadPatchEntryHost {
  U32 word_offset = 0;
  U32 kind = 0;
  U32 mult = 1;
  U32 pad = 0;
};
static_assert(sizeof(DraftAheadPatchEntryHost) == 16);
struct DraftAheadParamsHost {
  U32 max_ctx_cap = 0;
  U32 local_base_pos = 0;
  U32 slot_offset = 0;
  U32 mask_token_id = 0;
  U32 draft_width = 0;
  U32 num_patches = 0;
  U32 vocab_size = 0;
  U32 pad = 0;
};
static_assert(sizeof(DraftAheadParamsHost) == 32);
struct DraftAheadCopyParamsHost {
  U32 feature_width = 0;
  U32 max_ctx_cap = 0;
  U32 slot_offset = 0;
  U32 max_src_rows = 0;
};
static_assert(sizeof(DraftAheadCopyParamsHost) == 16);

template <class T> std::vector<std::byte> pod_bytes(const T &v) {
  const auto b = std::as_bytes(std::span(&v, 1));
  return {b.begin(), b.end()};
}
template <class T> std::vector<std::byte> pod_span_bytes(std::span<const T> s) {
  const auto b = std::as_bytes(s);
  return {b.begin(), b.end()};
}
Ref df_row_slice_ref(Ref base, U32 row_off, U32 rows, U32 cols,
                     U32 elem_bytes = 2U) {
  const U64 off = mul(mul(U64(row_off), U64(cols)), U64(elem_bytes));
  const U64 len = mul(mul(U64(rows), U64(cols)), U64(elem_bytes));
  if (!base.buffer || off + len > base.bytes)
    throw std::out_of_range("DFlash packed batch row slice out of bounds");
  return Ref{base.buffer, base.offset + off, len};
}
void push_unique_offset(std::vector<U64> &dst, U64 off) {
  if (std::ranges::find(dst, off) == dst.end())
    dst.push_back(off);
}
constexpr U32 selector_chunk = 256;
constexpr U32 selector_stage1_chunks = 64;
constexpr U32 selector_max_top_k = 32;
constexpr U32 kDFlashConcat5LayerKvId = 0xF0000100u;
constexpr U32 kDFlashConcatLayerQkvBaseId = 0xF0000200u;

[[nodiscard]] bool dflash_mivfp4_5l_kv_disabled() noexcept {
  const char *v = std::getenv("OMLX_M5_DISABLE_DFLASH_MIVFP4_5L_KV");
  return v != nullptr && std::string_view(v) == "1";
}
[[nodiscard]] bool dflash_packed_5l_kv_disabled() noexcept {
  const char *v = std::getenv("OMLX_M5_DISABLE_DFLASH_PACKED_5L_KV");
  return v != nullptr && std::string_view(v) == "1";
}
[[nodiscard]] bool dflash_narrow_vocab_disabled() noexcept {
  const char *v = std::getenv("OMLX_M5_DISABLE_Q4_S10_NARROW_DRAFT_VOCAB");
  return v != nullptr && std::string_view(v) == "1";
}
[[nodiscard]] bool dflash_packed_incremental_vocab_enabled() noexcept {
  const char *dis =
      std::getenv("OMLX_M5_DISABLE_Q4_S10_PACKED_INCREMENTAL_VOCAB");
  if (dis != nullptr && std::string_view(dis) == "1") {
    return false;
  }
  const char *en =
      std::getenv("OMLX_M5_ENABLE_Q4_S10_PACKED_INCREMENTAL_VOCAB");
  if (en != nullptr && std::string_view(en) == "0") {
    return false;
  }
  return true;
}
[[nodiscard]] DFlashVocabSpan
resolve_dflash_vocab_span(DFlashVocabTier tier, U32 full_vocab) noexcept {
  if (full_vocab == 248320U) {
    constexpr U32 kTier1Prefix = 95744U;
    constexpr U32 kTier2Prefix = 148288U;
    constexpr U32 kTailStart = 248000U;
    const U32 tail_n = full_vocab - kTailStart;
    if (tier == DFlashVocabTier::Tier1) {
      return {kTier1Prefix, kTailStart, tail_n, kTier1Prefix + tail_n};
    }
    if (tier == DFlashVocabTier::Tier2) {
      return {kTier2Prefix, kTailStart, tail_n, kTier2Prefix + tail_n};
    }
  } else if (full_vocab == 202048U) {
    // [MODEL:Muse-Glimmer-1.5-30B] Stage 4 o200k 32-aligned quantiles
    // (win32<96K=40.31%, <144K=67.62%; special tokens start at 200000).
    constexpr U32 kTier1Prefix = 98304U;
    constexpr U32 kTier2Prefix = 147456U;
    constexpr U32 kTailStart = 200000U;
    const U32 tail_n = full_vocab - kTailStart;
    if (tier == DFlashVocabTier::Tier1) {
      return {kTier1Prefix, kTailStart, tail_n, kTier1Prefix + tail_n};
    }
    if (tier == DFlashVocabTier::Tier2) {
      return {kTier2Prefix, kTailStart, tail_n, kTier2Prefix + tail_n};
    }
  }
  return {full_vocab, full_vocab, 0U, full_vocab};
}
[[nodiscard]] const char *vocab_tier_plan_suffix(DFlashVocabTier tier) noexcept {
  if (tier == DFlashVocabTier::Tier1)
    return ".nv1";
  if (tier == DFlashVocabTier::Tier2)
    return ".nv2";
  return "";
}
[[nodiscard]] bool dflash_b1_gqa8_nax_disabled() noexcept {
  const char *v = std::getenv("OMLX_M5_DISABLE_Q4_S9_DFLASH_B1");
  return v != nullptr && std::string_view(v) == "1";
}
[[nodiscard]] U32 dflash_b1_gqa8_nax_splits(U32 gpu_cores,
                                           U32 kv_heads) noexcept {
  if (const char *v = std::getenv("OMLX_M5_Q4_S9_DFLASH_B1_NAX_SPLITS")) {
    const unsigned long parsed = std::strtoul(v, nullptr, 10);
    if (parsed >= 2UL && parsed <= 64UL) {
      return U32(parsed);
    }
  }
  if (gpu_cores >= 80U) {
    return 16U;
  }
  const U32 kvh = std::max<U32>(1U, kv_heads);
  return std::clamp<U32>((gpu_cores * 2U + kvh - 1U) / kvh, 2U, 32U);
}
// [MODEL:Qwen3.8-Flash-Next] Stage 6 (WI6.4a): B=1 GQA=4 T<=8 Apple10 NAX split-KV.
// Rollback: OMLX_M5_DISABLE_FN_S6_DF2_GQA4_T8=1.
[[nodiscard]] bool dflash_b1_gqa4_t8_nax_disabled() noexcept {
  const char *v = std::getenv("OMLX_M5_DISABLE_FN_S6_DF2_GQA4_T8");
  return v != nullptr && std::string_view(v) == "1";
}
[[nodiscard]] U32 dflash_b1_gqa4_t8_nax_splits(U32 gpu_cores,
                                              U32 kv_heads) noexcept {
  if (const char *v = std::getenv("OMLX_M5_FN_S6_DF2_GQA4_T8_SPLITS")) {
    const unsigned long parsed = std::strtoul(v, nullptr, 10);
    if (parsed >= 2UL && parsed <= 64UL) {
      return U32(parsed);
    }
  }
  if (gpu_cores >= 80U) {
    return 15U;
  }
  const U32 kvh = std::max<U32>(1U, kv_heads);
  return std::clamp<U32>((gpu_cores * 2U + kvh - 1U) / kvh, 2U, 32U);
}
[[nodiscard]] U32 dflash_b1_gqa4_t16_nax_splits(U32 gpu_cores,
                                               U32 kv_heads) noexcept {
  if (gpu_cores >= 80U) {
    return 20U;
  }
  const U32 kvh = std::max<U32>(1U, kv_heads);
  return std::clamp<U32>((gpu_cores * 2U + kvh - 1U) / kvh, 2U, 20U);
}

bool is_supported_dflash_linear_format(std::string_view fmt) noexcept {
  return fmt == "direct_bf16_v1" || fmt == "mxfp4_e2m1_g32_e8m0_v1" ||
         affine_nax_bits(fmt) != 0u;
}

class DFlashBf16QkvCache {
public:
  struct LayerEntry {
    Ref qkv_data;
    Ref kv_data;
    U32 q = 0;
    U32 kv = 0;
    U32 h = 0;
  };

  [[nodiscard]] bool active() const noexcept { return !layers_.empty(); }

  [[nodiscard]] const LayerEntry *find(U32 layer) const noexcept {
    return (layer < layers_.size() && layers_[layer].qkv_data.buffer != nullptr)
               ? &layers_[layer]
               : nullptr;
  }

  [[nodiscard]] Ref all_kv() const noexcept { return all_kv_data_; }

  static std::shared_ptr<DFlashBf16QkvCache>
  acquire(const void *owner_key, const MetalContext &ctx,
          const std::filesystem::path &libs, const MaterializedModel &weights,
          const DFlash2ModelConfig &cfg) {
    return nax_acquire_owner_cache<DFlashBf16QkvCache>(
        owner_key, [&](DFlashBf16QkvCache &cache) {
          cache.build(ctx, libs, weights, cfg);
        });
  }

private:
  void build(const MetalContext &ctx, const std::filesystem::path &libs,
             const MaterializedModel &weights, const DFlash2ModelConfig &cfg) {
    const U32 h = cfg.hidden_size;
    const U32 q = cfg.query_heads * cfg.head_dim;
    const U32 kv = cfg.key_value_heads * cfg.head_dim;
    if (cfg.layer_count == 0u || h < 256u || (h % 64u) != 0u || q < 64u ||
        (q % 64u) != 0u || kv < 64u || (kv % 64u) != 0u) {
      return;
    }
    for (U32 l = 0; l < cfg.layer_count; ++l) {
      const auto p = "dflash2.layers." + std::to_string(l) + ".";
      const auto qw = weights.parent_view(p + "self_attn.q_proj.weight");
      const auto kw = weights.parent_view(p + "self_attn.k_proj.weight");
      const auto vw = weights.parent_view(p + "self_attn.v_proj.weight");
      if (!bf16_nax_weight_eligible(qw, q, h) ||
          !bf16_nax_weight_eligible(kw, kv, h) ||
          !bf16_nax_weight_eligible(vw, kv, h)) {
        return;
      }
    }

    NaxSegmentArena arena;
    std::vector<NaxSegmentArena::Placement> placements;
    placements.reserve(cfg.layer_count);
    const U64 total_rows = U64(q) + 2ULL * U64(kv);
    const U64 layer_bytes = mul(total_rows, mul(U64(h), 2ULL));
    for (U32 l = 0; l < cfg.layer_count; ++l) {
      placements.push_back(arena.plan_alloc(layer_bytes, "DFlash2 BF16 QKV"));
    }
    const U64 kv2_rows = 2ULL * U64(kv);
    const U64 kv2_bytes = mul(kv2_rows, mul(U64(h), 2ULL));
    std::optional<NaxSegmentArena::Placement> all_kv_placement;
    if (cfg.layer_count == 5u) {
      all_kv_placement =
          arena.plan_alloc(mul(5ULL, kv2_bytes), "DFlash2 BF16 All-Layer KV");
    }
    arena.materialize(ctx, segments_);
    layers_.resize(cfg.layer_count);
    if (all_kv_placement.has_value()) {
      all_kv_data_ = NaxSegmentArena::resolve(segments_, *all_kv_placement);
    }

    static std::atomic<U64> pack_id{0};
    Encoder enc(ctx, libs, 1,
                "dflash.bf16.qkv.pack." + std::to_string(++pack_id));
    enc.begin_stage("pack_qkv_bf16");
    const U32 vec_cols = (h & 7u) == 0u ? (h >> 3u) : h;
    const U32 tg_x = std::min<U32>(64u, vec_cols);
    const U32 tg_y = std::max<U32>(1u, std::min<U32>(4u, U32(total_rows)));
    const U32 grid_x = ((vec_cols + tg_x - 1u) / tg_x) * tg_x;
    const U32 grid_y = ((U32(total_rows) + tg_y - 1u) / tg_y) * tg_y;
    const U32 kv_grid_y = ((U32(kv2_rows) + tg_y - 1u) / tg_y) * tg_y;
    const U64 q_bytes = mul(U64(q), mul(U64(h), 2ULL));

    for (U32 l = 0; l < cfg.layer_count; ++l) {
      const Ref qkv_ref = NaxSegmentArena::resolve(segments_, placements[l]);
      const auto p = "dflash2.layers." + std::to_string(l) + ".";
      const Ref wk_ref =
          plane(weights.parent_view(p + "self_attn.k_proj.weight"), "data");
      const Ref wv_ref =
          plane(weights.parent_view(p + "self_attn.v_proj.weight"), "data");
      auto &d = enc.emit(
          "dflash_forward", "omlx_m5_draft_pack_qkv_bf16",
          {.width = grid_x, .height = grid_y}, {.width = tg_x, .height = tg_y},
          {plane(weights.parent_view(p + "self_attn.q_proj.weight"), "data"),
           wk_ref, wv_ref, qkv_ref});
      enc.dynamic(d, 4, words({q, kv, h}));
      if (all_kv_data_.buffer != nullptr) {
        const Ref dst_kv_slice{all_kv_data_.buffer,
                               all_kv_data_.offset + U64(l) * kv2_bytes,
                               kv2_bytes};
        auto &dkv = enc.emit(
            "dflash_forward", "omlx_m5_draft_pack_qkv_bf16",
            {.width = grid_x, .height = kv_grid_y},
            {.width = tg_x, .height = tg_y},
            {wk_ref, wk_ref, wv_ref, dst_kv_slice});
        enc.dynamic(dkv, 4, words({0u, kv, h}));
      }
      layers_[l] = LayerEntry{
          .qkv_data = qkv_ref,
          .kv_data = Ref{qkv_ref.buffer, qkv_ref.offset + q_bytes, kv2_bytes},
          .q = q,
          .kv = kv,
          .h = h,
      };
    }
    auto pack_prof = enc.finish();
    const std::array calls = {
        MetalCommandInvocation{.plan = &pack_prof.plan,
                               .bindings = pack_prof.bindings,
                               .parameters = &pack_prof.parameters}};
    static_cast<void>(ctx.execute_batch(calls));
  }

  std::vector<std::unique_ptr<MetalBuffer>> segments_;
  std::vector<LayerEntry> layers_;
  Ref all_kv_data_;
};

void fnv1a_bytes(U64 &hash, const void *data, std::size_t length) {
  const auto *ptr = static_cast<const unsigned char *>(data);
  for (std::size_t i = 0; i < length; ++i) {
    hash ^= U64(ptr[i]);
    hash *= 1099511628211ULL;
  }
}

void fnv1a_str(U64 &hash, std::string_view text) {
  const U64 len = text.size();
  fnv1a_bytes(hash, &len, sizeof(len));
  fnv1a_bytes(hash, text.data(), text.size());
}

template <class T> void fnv1a_val(U64 &hash, const T &value) {
  fnv1a_bytes(hash, &value, sizeof(value));
}

std::string hex64(U64 value) {
  constexpr char digits[] = "0123456789abcdef";
  std::string out(16, '0');
  for (int i = 15; i >= 0; --i) {
    out[std::size_t(i)] = digits[value & 0xFU];
    value >>= 4U;
  }
  return out;
}

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

std::pair<U64, U64> hash_feature_row(std::span<const std::byte> row) {
#if defined(__ARM_FEATURE_CRC32)
  std::uint32_t c0 = 0xFFFFFFFFU, c1 = 0x9E3779B9U;
  std::uint32_t c2 = 0x85EBCA6BU, c3 = 0xC2B2AE35U;
  const auto *ptr = reinterpret_cast<const unsigned char *>(row.data());
  std::size_t offset = 0;
  const std::size_t n = row.size();
  for (; offset + 32 <= n; offset += 32) {
    U64 w0, w1, w2, w3;
    std::memcpy(&w0, ptr + offset, 8);
    std::memcpy(&w1, ptr + offset + 8, 8);
    std::memcpy(&w2, ptr + offset + 16, 8);
    std::memcpy(&w3, ptr + offset + 24, 8);
    c0 = __crc32cd(c0, w0);
    c1 = __crc32cd(c1, w1);
    c2 = __crc32cd(c2, w2);
    c3 = __crc32cd(c3, w3);
  }
  for (; offset + 8 <= n; offset += 8) {
    U64 w0;
    std::memcpy(&w0, ptr + offset, 8);
    c0 = __crc32cd(c0, w0);
    c1 = __crc32d(c1, w0);
  }
  for (; offset < n; ++offset) {
    c0 = __crc32cb(c0, ptr[offset]);
    c2 = __crc32b(c2, ptr[offset]);
  }
  return {(U64(c0) << 32U) | U64(c1), (U64(c2) << 32U) | U64(c3)};
#else
  U64 lo = 14695981039346656037ULL;
  U64 hi = 0x9E3779B97F4A7C15ULL;
  std::size_t offset = 0;
  while (offset + 8 <= row.size()) {
    U64 chunk = 0;
    std::memcpy(&chunk, row.data() + offset, 8);
    lo = (lo ^ chunk) * 1099511628211ULL;
    hi ^= chunk + 0x9E3779B97F4A7C15ULL + (hi << 6U) + (hi >> 2U);
    offset += 8;
  }
  if (offset < row.size()) {
    fnv1a_bytes(lo, row.data() + offset, row.size() - offset);
    fnv1a_bytes(hi, row.data() + offset, row.size() - offset);
  }
  return {lo, hi};
#endif
}
} // namespace

inline bool dflash_k15_enabled(const DFlash2ModelConfig &c) noexcept {
  const char *env = std::getenv("OMLX_M5_ENABLE_Q27B_DFLASH_K15");
  return env != nullptr && std::string_view(env) == "1" &&
         c.hidden_size == 5120u && c.intermediate_size == 17408u &&
         c.layer_count == 5u;
}

inline bool is_q27b_dflash_cfg(const DFlash2ModelConfig &c) noexcept {
  return c.hidden_size == 5120u && c.intermediate_size == 17408u &&
         c.layer_count == 5u;
}

// [MODEL:Qwen4-35B-A3B] Stage 5.5 (P0-Tree): Single-pass DFlash2 (width=8) feeding
// 16-row hybrid tree expansion + dynamic VerifyBudget + deferred GDN tape.
// Rollback: OMLX_M5_DISABLE_Q4_S10_SPEC_TREE=1.
inline bool is_q4_35b_dflash_cfg(const DFlash2ModelConfig &c) noexcept {
  return c.hidden_size == 2048u && c.vocabulary_size == 248320u &&
         c.layer_count == 5u && c.block_size == 8u && c.selector_rank > 0u;
}

inline bool q4_spec_tree_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_Q4_S10_SPEC_TREE");
  return env != nullptr && std::string_view(env) == "1";
}

// [MODEL:Muse-Glimmer-1.5-30B] Stage 4 native block_size=16 draft + tree16.
inline bool is_muse15_dflash_cfg(const DFlash2ModelConfig &c) noexcept {
  return c.hidden_size == 6656u && c.intermediate_size == 19968u &&
         c.layer_count == 5u && c.block_size == 16u &&
         c.vocabulary_size == 202048u && c.selector_rank > 0u;
}

inline bool muse15_s4_draft_opt_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_MUSE15_S4_DRAFT_OPT");
  return env != nullptr && std::string_view(env) == "1";
}
// [MODEL:Muse-Glimmer-1.5-30B] Stage 5.6 (Step 1): Compact slot_stride=4
// packed DFlash2 batch when all slots draft <= 3 tokens (B=4 -> 16 rows instead of 32).
// Rollback: OMLX_M5_DISABLE_MUSE15_S56_PACKED_FAST=1.
inline bool muse15_s56_packed_fast_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_MUSE15_S56_PACKED_FAST");
  return env != nullptr && std::string_view(env) == "1";
}

inline bool muse15_s4_tree16_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_MUSE15_S4_TREE16");
  return env != nullptr && std::string_view(env) == "1";
}

inline bool dflash_spec_tree_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_Q27B_SPEC_TREE");
  return env != nullptr && std::string_view(env) == "1";
}

// [MODEL:Qwen3.8-27B] Stage 9 (WI9.1a): Default to full w=16 tree draft on
// Qwen3.8-27B (eliminates w=8 thinking & Conc B=1 truncation: +0.33 ms GPU
// buys +5.1% AL and +6.0% W2 tok/s). Rollback: OMLX_M5_DISABLE_Q27B_S9_FULL_W16=1.
inline bool dflash_dual_width_disabled(const DFlash2ModelConfig &c) noexcept {
  if (c.block_size > 8U) {
    return true;
  }
  const char *legacy_dis = std::getenv("OMLX_M5_DISABLE_Q27B_DRAFT_DUAL_WIDTH");
  if (legacy_dis != nullptr && std::string_view(legacy_dis) == "1") {
    return true;
  }
  if (is_q27b_dflash_cfg(c)) {
    const char *dis_s9 = std::getenv("OMLX_M5_DISABLE_Q27B_S9_FULL_W16");
    return !(dis_s9 != nullptr && std::string_view(dis_s9) == "1");
  }
  return false;
}

// [MODEL:Qwen3.8-27B] Stage 9 (WI9.3a): M=16 DFlash2 route tuning
// (conv bf16_nax sk4->sk8, draft attention gqa4_t16_nax_split).
// Rollback: OMLX_M5_DISABLE_Q27B_S9_DRAFT16=1.
inline bool dflash_q27b_s9_draft16_enabled() noexcept {
  const char *dis = std::getenv("OMLX_M5_DISABLE_Q27B_S9_DRAFT16");
  return !(dis != nullptr && std::string_view(dis) == "1");
}
// (also respects legacy OMLX_M5_DISABLE_Q27B_STAGE8_TREE=1).
inline bool dflash_think_w16_switch_disabled() noexcept {
  const char *w16_off = std::getenv("OMLX_M5_DISABLE_Q27B_THINK_W16_SWITCH");
  if (w16_off != nullptr && std::string_view(w16_off) == "1") {
    return true;
  }
  const char *s8_off = std::getenv("OMLX_M5_DISABLE_Q27B_STAGE8_TREE");
  return s8_off != nullptr && std::string_view(s8_off) == "1";
}

inline U32 q27b_tree_draft_depth() noexcept {
  if (const char *env = std::getenv("OMLX_M5_Q27B_TREE_DRAFT_DEPTH")) {
    const long v = std::strtol(env, nullptr, 10);
    if (v >= 7L && v <= 15L) {
      return U32(v);
    }
  }
  return 15U;
}

inline bool dflash_wide_tree_enabled(const DFlash2ModelConfig &c) noexcept {
  return dflash_k15_enabled(c) || c.block_size > 8U ||
         (is_q27b_dflash_cfg(c) && !dflash_spec_tree_disabled() &&
          q27b_tree_draft_depth() > 7U);
}

QwenForwardMemoryPlan plan_dflash_forward_memory(const DFlash2ModelConfig &c,
                                                 U32 max_context) {
  if (!max_context || !c.hidden_size || c.head_dim > 256 || c.head_dim % 2 ||
      c.hidden_size % 64 || c.intermediate_size % 64 || !c.sliding_window ||
      !c.selector_top_k || c.selector_top_k > selector_max_top_k ||
      !c.selector_rank || !c.vocabulary_size)
    throw std::invalid_argument("DFlash execution geometry unsupported");
  QwenForwardMemoryPlan plan;
  const auto add = [&](std::string name, U64 rows, U64 columns, U64 bytes = 2) {
    U64 count = mul(mul(rows, columns), bytes);
    if (count > UINT32_MAX * 2ULL)
      throw std::overflow_error("DFlash Metal indexing overflow");
    plan.buffers.push_back({std::move(name), count, false, false});
    plan.workspace_bytes += count;
    plan.largest_buffer_bytes = std::max(plan.largest_buffer_bytes, count);
  };
  const U32 max_w = dflash_wide_tree_enabled(c) ? 16U : 8U;
  U64 h = c.hidden_size, q = c.query_heads * c.head_dim,
      kv = c.key_value_heads * c.head_dim;
  add("tokens", max_w, 1, 4);
  add("hidden", max_w, h);
  add("norm", max_w, h);
  add("context_input", std::min(max_context, 1024U),
      h * c.target_layer_ids.size());
  add("context_raw", std::min(max_context, 1024U), h);
  add("context_norm", std::min(max_context, 1024U), h);
  add("dynamic", max_w, 4 * h / c.conv_group_size);
  add("prepared", max_w, h);
  add("qkv", max_w, q + 2 * kv);
  add("context_kv", std::min(max_context, 1024U), 2 * kv);
  for (U32 layer = 0; layer < c.layer_count; ++layer) {
    const auto capacity = std::min(max_context, c.sliding_window);
    add("cache_key." + std::to_string(layer), capacity, kv);
    add("cache_value." + std::to_string(layer), capacity, kv);
  }
  add("attention", max_w, q);
  add("projected", max_w, h);
  add("gate", max_w, c.intermediate_size);
  add("up", max_w, c.intermediate_size);
  add("product", max_w, c.intermediate_size);
  add("logits", max_w, c.vocabulary_size);
  add("selector_partial_ids", U64(max_w) * selector_stage1_chunks,
      c.selector_top_k, 4);
  add("selector_partial_scores", U64(max_w) * selector_stage1_chunks,
      c.selector_top_k, 4);
  add("selector_ids", max_w, c.selector_top_k, 4);
  add("selector_scores", max_w, c.selector_top_k, 4);
  add("selector_projected", max_w, c.selector_rank, 4);
  add("selector_tokens", max_w, 1, 4);
  add("selector_probabilities", max_w, c.selector_top_k, 4);
  add("selector_fallback", 1, 1, 4);
  add("sums", max_w,
      (std::max({h, q, U64(c.intermediate_size),
                 h * U64(c.target_layer_ids.size())}) +
       31) /
          32,
      4);
  add("zero", 1, 256, 1);
  add("rope_exact_table", 1, kRopeYarnTableStrideBytes, 1);
  return plan;
}

using DFlashSpinQuantR1Cache = SpinQuantR1Cache;

class DFlashForward::Impl {
public:
  struct ContextProfile {
    Profile profile;
    U64 gather_ring_offset = 0;
  };
  struct FusedProfile {
    Profile profile;
    U32 context_capacity = 0;
    std::size_t context_patch_count = 0;
    U64 gather_ring_offset = 0;
    U64 keyed_sampling_offset = 0;
  };

  Impl(const MetalContext &ctx, const MaterializedModel &w,
       DFlash2ModelConfig c, U32 max, const MaterializedWeightView &emb,
       const MaterializedWeightView &head, const MetalBuffer &features,
       const std::filesystem::path &directory,
       LinearNumericPolicy linear_policy, SamplingContract sampling_contract,
       std::optional<std::filesystem::path> target_rotation_basis_path =
           std::nullopt)
      : context(ctx), weights(w), config(std::move(c)), max_context(max),
        embedding(emb), head(head), features{&features, 0, features.size()},
        directory(directory), linear_policy(linear_policy),
        sampling_contract(sampling_contract) {
    (void)sampling_contract_name(sampling_contract);
    const auto &cfg = config;
    max_w = dflash_wide_tree_enabled(cfg) ? 16U : 8U;
    h = cfg.hidden_size;
    q = cfg.query_heads * cfg.head_dim;
    kv = cfg.key_value_heads * cfg.head_dim;
    feature_row_bytes = mul(U64(cfg.target_layer_ids.size()), U64(h) * 2ULL);
    const U64 min_required_rows = std::min<U64>(max, cfg.sliding_window);
    if (embedding.parent_shape != std::vector<U64>{cfg.vocabulary_size, h} ||
        head.parent_shape != embedding.parent_shape ||
        (feature_row_bytes > 0 &&
         (features.size() < mul(min_required_rows, feature_row_bytes) ||
          (features.size() % feature_row_bytes) != 0)))
      throw std::invalid_argument("DFlash shared target contract mismatch");
    if (feature_row_bytes > 0) {
      const U64 physical_rows = features.size() / feature_row_bytes;
      if (physical_rows < max_context) {
        feature_ring_rows = U32(physical_rows);
      }
    }
    for (const auto &item : plan_dflash_forward_memory(cfg, max).buffers) {
      auto buffer =
          std::make_unique<MetalBuffer>(context.make_buffer(item.bytes));
      refs.emplace(item.name, Ref{buffer.get(), 0, item.bytes});
      buffers.push_back(std::move(buffer));
    }
    tokens_buf = const_cast<MetalBuffer *>(get("tokens").buffer);
    sel_fallback_buf = get("selector_fallback").buffer;
    sel_tokens_buf = get("selector_tokens").buffer;
    sel_ids_buf = get("selector_ids").buffer;
    sel_scores_buf = get("selector_scores").buffer;
    sel_probs_buf = get("selector_probabilities").buffer;
    sel_proj_buf = get("selector_projected").buffer;
    pred_codebook_ref = data("candidate_selector.predecessor_codebook");
    succ_codebook_ref = data("candidate_selector.successor_codebook");
    const_cast<MetalBuffer *>(get("zero").buffer)
        ->write(std::vector<std::byte>(256));
    {
      exact_rope_enabled =
          !detail::forward::env_flag_enabled(
              "OMLX_M5_DISABLE_Q4_S10_EXACT_ROPE") &&
          std::isfinite(config.rope_theta) && config.rope_theta > 1.0F &&
          config.head_dim >= 2U && config.head_dim <= 256U &&
          (config.head_dim % 2U) == 0U;
      std::vector<std::byte> rope_tbl(kRopeYarnTableStrideBytes, std::byte{0});
      if (exact_rope_enabled) {
        const YarnRopeTable ytbl = build_yarn_rope_table(
            config.head_dim, double(config.rope_theta), RopeScalingConfig{},
            EffectiveRopeScaling{});
        pack_rope_yarn_gpu_table(ytbl, rope_tbl, kRopeYarnFlagExact2Pi);
      } else {
        pack_rope_yarn_gpu_table_inactive(rope_tbl, 0U);
      }
      const_cast<MetalBuffer *>(get("rope_exact_table").buffer)
          ->write(rope_tbl, get("rope_exact_table").offset);
    }
    cached_slots.resize(std::min(max_context, cfg.sliding_window));
    const auto silicon_tuning = detail::resolve_silicon_tuning(context);
    gpu_cores = silicon_tuning.gpu_cores;
    linear_split_k_target_slices = silicon_tuning.linear_split_k_target_slices;
    const U32 target_sk = linear_split_k_target_slices;
    bf16_nax_enabled =
        (linear_policy == LinearNumericPolicy::RowExactPortableV1 ||
         linear_policy == LinearNumericPolicy::Legacy) &&
        bf16_nax_runtime_eligible(context, directory);
    selector_nax_f32_enabled =
        bf16_nax_enabled && h >= 256u && (h % 64u) == 0u &&
        cfg.selector_rank >= 16u &&
        std::filesystem::is_regular_file(
            directory / "omlx_m5_attention_nax_prefill.metallib");
    if (bf16_nax_enabled && h >= 256u) {
      dflash_qkv_cache =
          DFlashBf16QkvCache::acquire(&weights, context, directory, weights, cfg);
    }
    if (target_rotation_basis_path.has_value() &&
        std::filesystem::is_regular_file(*target_rotation_basis_path)) {
      spinquant_r1_cache = DFlashSpinQuantR1Cache::acquire(
          *target_rotation_basis_path, context, directory, get("zero"), h);
      if (spinquant_r1_cache) {
        const U64 sq_bytes = mul(U64(max_w), mul(U64(h), 2ULL));
        auto sq_buf = std::make_unique<MetalBuffer>(context.make_buffer(sq_bytes));
        sq_buf->zero();
        refs.emplace("spinquant_tmp", Ref{sq_buf.get(), 0, sq_bytes});
        buffers.push_back(std::move(sq_buf));
      }
    }
    if (linear_policy == LinearNumericPolicy::RowExactPortableV1 &&
        mxfp4_nax_runtime_eligible(context, directory)) {
      std::vector<MaterializedWeightView> candidates;
      candidates.push_back(head);
      candidates.push_back(weight("fc.weight"));
      for (U32 layer = 0; layer < config.layer_count; ++layer) {
        const auto p = "layers." + std::to_string(layer) + ".";
        for (const char *suffix :
             {"attention_conv.kernel_projection.weight",
              "self_attn.q_proj.weight", "self_attn.k_proj.weight",
              "self_attn.v_proj.weight", "self_attn.o_proj.weight",
              "mlp_conv.kernel_projection.weight", "mlp.gate_proj.weight",
              "mlp.up_proj.weight", "mlp.down_proj.weight"}) {
          candidates.push_back(weight(p + suffix));
        }
      }
      mxfp4_nax_cache = Mxfp4NaxCache::acquire(&weights, context, directory,
                                               candidates, target_sk);
      if (mxfp4_nax_cache && mxfp4_nax_cache->active()) {
        const U32 max_mp = mxfp4_nax_mp(std::min(max_context, 1024U));
        const U32 max_k =
            std::max({h, q, config.intermediate_size,
                      U32(config.target_layer_ids.size()) * h});
        const U64 f16_bytes = mul(mul(max_mp, max_k), 2u);
        const U64 rs_bytes = mul(max_mp, 4u);
        auto f16_buf = std::make_unique<MetalBuffer>(
            context.make_private_buffer(f16_bytes));
        auto f16_mid_buf = std::make_unique<MetalBuffer>(
            context.make_private_buffer(f16_bytes));
        auto rs_buf =
            std::make_unique<MetalBuffer>(context.make_private_buffer(rs_bytes));
        auto ones_buf =
            std::make_unique<MetalBuffer>(context.make_buffer(rs_bytes));
        std::vector<float> ones_init(max_mp, 1.0f);
        ones_buf->write(std::as_bytes(std::span(ones_init)));
        f16_scratch = Ref{f16_buf.get(), 0, f16_bytes};
        f16_mid = Ref{f16_mid_buf.get(), 0, f16_bytes};
        f16_row_scale = Ref{rs_buf.get(), 0, rs_bytes};
        f16_ones_scale = Ref{ones_buf.get(), 0, rs_bytes};
        buffers.push_back(std::move(f16_buf));
        buffers.push_back(std::move(f16_mid_buf));
        buffers.push_back(std::move(rs_buf));
        buffers.push_back(std::move(ones_buf));
      }
    }
    if ((linear_policy == LinearNumericPolicy::RowExactPortableV1 ||
         is_oq_nax_pretiled_layout(head.layout)) &&
        affine_nax_runtime_eligible(context, directory) &&
        affine_nax_weight_eligible(head)) {
      const void *head_key =
          head.planes.empty()
              ? static_cast<const void *>(&weights)
              : static_cast<const void *>(head.planes.front().buffer);
      affine_nax_head_cache = AffineNaxCache::acquire(
          head_key, context, directory, get("zero"), {head}, target_sk);
    }
    if (!dflash_narrow_vocab_disabled() &&
        (cfg.vocabulary_size == 248320u ||
         (cfg.vocabulary_size == 202048u && !muse15_s4_draft_opt_disabled())) &&
        !head.has_fwht64() && affine_nax_head_cache &&
        affine_nax_head_cache->active() &&
        affine_nax_runtime_eligible(context, directory) &&
        !(linear_policy == LinearNumericPolicy::RowExactPortableV1 &&
          mxfp4_nax_active() &&
          mxfp4_nax_cache->find(head.object_id) != nullptr)) {
      const char *dis_n32 = std::getenv("OMLX_M5_DISABLE_Q4_ZRAM_N32");
      const bool n32_allowed =
          !(dis_n32 != nullptr && std::string_view(dis_n32) == "1");
      const bool has_nax_layout = device_has_nax_layout(context);
      if (n32_allowed && has_nax_layout) {
        if (const auto *tw = affine_nax_head_cache->find(head.object_id);
            tw && tw->n == cfg.vocabulary_size &&
            tw->padded_n == cfg.vocabulary_size && tw->k == h &&
            tw->k >= 64u && (tw->k % 64u) == 0u && tw->bits == 4u &&
            tw->bn == 32u && tw->group_size == 64u && tw->split_k == 2u &&
            (tw->sb_tiled.buffer != nullptr || tw->sb.buffer != nullptr)) {
          narrow_vocab_eligible = true;
        }
      }
    }
    if (affine_nax_runtime_eligible(context, directory)) {
      std::vector<MaterializedWeightView> draft_candidates;
      auto consider_draft_nax = [&](const MaterializedWeightView &cand) {
        if ((linear_policy == LinearNumericPolicy::RowExactPortableV1 ||
             is_oq_nax_pretiled_layout(cand.layout)) &&
            affine_nax_weight_eligible(cand)) {
          draft_candidates.push_back(cand);
        }
      };
      consider_draft_nax(weight("fc.weight"));
      for (U32 layer = 0; layer < config.layer_count; ++layer) {
        const auto p = "layers." + std::to_string(layer) + ".";
        for (const char *suffix :
             {"self_attn.q_proj.weight", "self_attn.k_proj.weight",
              "self_attn.v_proj.weight", "self_attn.o_proj.weight",
              "mlp.gate_proj.weight", "mlp.up_proj.weight",
              "mlp.down_proj.weight"}) {
          consider_draft_nax(weight(p + suffix));
        }
      }
      auto affine_5l_kv_part_eligible = [&](const MaterializedWeightView &cand,
                                            U32 expected_n, U32 req_bits) {
        const U32 b = affine_nax_bits(cand.format);
        const bool bits_ok = (req_bits == 0u)
                                 ? (b == 8u || (is_mivfp4_bits(b) &&
                                                !dflash_mivfp4_5l_kv_disabled()))
                                 : (b == req_bits);
        return bits_ok && !cand.has_fwht64() && affine_nax_weight_eligible(cand) &&
               U32(cand.row_count) == expected_n && (expected_n % 16u) == 0u &&
               U32(cand.in_features) == h &&
               (linear_policy == LinearNumericPolicy::RowExactPortableV1 ||
                is_oq_nax_pretiled_layout(cand.layout));
      };
      auto q8_concat_part_eligible = [&](const MaterializedWeightView &cand,
                                         U32 expected_n) {
        return affine_nax_bits(cand.format) == 8u && !cand.has_fwht64() &&
               affine_nax_weight_eligible(cand) &&
               U32(cand.row_count) == expected_n && (expected_n % 16u) == 0u &&
               U32(cand.in_features) == h &&
               (linear_policy == LinearNumericPolicy::RowExactPortableV1 ||
                is_oq_nax_pretiled_layout(cand.layout));
      };
      std::vector<MaterializedWeightView> affine_5layer_kv_parts;
      U32 kv_concat_bits = 0u;
      if (config.layer_count == 5u && (kv % 16u) == 0u &&
          U64(kv) * 10ULL < 65536ULL) {
        bool all_kv_compat = true;
        affine_5layer_kv_parts.reserve(10u);
        for (U32 layer = 0; layer < 5u; ++layer) {
          const auto p = "layers." + std::to_string(layer) + ".";
          const auto kw = weight(p + "self_attn.k_proj.weight");
          const auto vw = weight(p + "self_attn.v_proj.weight");
          if (kv_concat_bits == 0u) {
            kv_concat_bits = affine_nax_bits(kw.format);
          }
          if (!affine_5l_kv_part_eligible(kw, kv, kv_concat_bits) ||
              !affine_5l_kv_part_eligible(vw, kv, kv_concat_bits)) {
            all_kv_compat = false;
            break;
          }
          affine_5layer_kv_parts.push_back(kw);
          affine_5layer_kv_parts.push_back(vw);
        }
        if (!all_kv_compat ||
            !(kv_concat_bits == 8u ||
              (is_mivfp4_bits(kv_concat_bits) &&
               !dflash_mivfp4_5l_kv_disabled()))) {
          affine_5layer_kv_parts.clear();
          kv_concat_bits = 0u;
        }
      }
      std::vector<std::pair<U32, std::array<MaterializedWeightView, 3>>>
          q8_layer_qkv_parts;
      if ((q % 16u) == 0u && (kv % 16u) == 0u &&
          U64(q) + 2ULL * U64(kv) < 65536ULL) {
        q8_layer_qkv_parts.reserve(config.layer_count);
        for (U32 layer = 0; layer < config.layer_count; ++layer) {
          const auto p = "layers." + std::to_string(layer) + ".";
          const auto qw = weight(p + "self_attn.q_proj.weight");
          const auto kw = weight(p + "self_attn.k_proj.weight");
          const auto vw = weight(p + "self_attn.v_proj.weight");
          if (q8_concat_part_eligible(qw, q) &&
              q8_concat_part_eligible(kw, kv) &&
              q8_concat_part_eligible(vw, kv)) {
            q8_layer_qkv_parts.push_back(
                {kDFlashConcatLayerQkvBaseId + layer, {qw, kw, vw}});
          }
        }
      }
      if (!draft_candidates.empty()) {
        affine_nax_draft_cache = nax_acquire_owner_cache<AffineNaxCache>(
            &weights, [&](AffineNaxCache &c) {
              c.set_target_split_k(target_sk);
              for (const auto &cand : draft_candidates) {
                c.register_weight(cand, get("zero"));
              }
              if (affine_5layer_kv_parts.size() == 10u) {
                c.register_concat(kDFlashConcat5LayerKvId,
                                  affine_5layer_kv_parts,
                                  is_mivfp4_bits(kv_concat_bits));
              }
              for (const auto &[cid, parts] : q8_layer_qkv_parts) {
                c.register_concat(cid, parts);
              }
              c.build(context, directory, get("zero"));
            });
      }
    }
    if ((affine_nax_head_cache && affine_nax_head_cache->active()) ||
        (affine_nax_draft_cache && affine_nax_draft_cache->active()) ||
        (spinquant_r1_cache && spinquant_r1_cache->nax_active())) {
      const U32 max_mp =
          affine_nax_mp(std::max<U32>(std::min(max_context, 1024U), 64U));
      const U32 max_k =
          (affine_nax_draft_cache && affine_nax_draft_cache->active())
              ? std::max({h, q, config.intermediate_size,
                          U32(config.target_layer_ids.size()) * h})
              : h;
      const U64 xs_bytes = mul(mul(max_mp, (max_k + 63u) / 64u), 4u);
      auto xs_buf = std::make_unique<MetalBuffer>(
          context.make_private_buffer(xs_bytes));
      affine_nax_xs = Ref{xs_buf.get(), 0, xs_bytes};
      buffers.push_back(std::move(xs_buf));
    }
    {
      U32 max_fwht_backbone_k = 0u;
      U32 max_fwht_ctx_k = 0u;
      const auto fc_w = weight("fc.weight");
      if (fc_w.has_fwht64()) {
        max_fwht_ctx_k =
            std::max(max_fwht_ctx_k, U32(config.target_layer_ids.size()) * h);
      }
      for (U32 layer = 0; layer < config.layer_count; ++layer) {
        const auto p = "layers." + std::to_string(layer) + ".";
        for (const char *suffix :
             {"self_attn.q_proj.weight", "self_attn.k_proj.weight",
              "self_attn.v_proj.weight", "self_attn.o_proj.weight",
              "mlp.gate_proj.weight", "mlp.up_proj.weight",
              "mlp.down_proj.weight"}) {
          const auto lw = weight(p + suffix);
          if (lw.has_fwht64()) {
            const U32 lk = U32(lw.in_features);
            max_fwht_backbone_k = std::max(max_fwht_backbone_k, lk);
            if (std::string_view(suffix) == "self_attn.k_proj.weight" ||
                std::string_view(suffix) == "self_attn.v_proj.weight") {
              max_fwht_ctx_k = std::max(max_fwht_ctx_k, lk);
            }
          }
        }
      }
      const U64 fwht_bytes = std::max(
          mul(64ULL, mul(U64(max_fwht_backbone_k), 2ULL)),
          mul(U64(std::min(max_context, 1024U)),
              mul(U64(max_fwht_ctx_k), 2ULL)));
      if (fwht_bytes > 0ULL) {
        auto fwht_buf = std::make_unique<MetalBuffer>(
            context.make_private_buffer(fwht_bytes));
        fwht_rot_scratch = Ref{fwht_buf.get(), 0, fwht_bytes};
        buffers.push_back(std::move(fwht_buf));
      }
    }
    {
      // Non-pretiled affine fallback in `encode_context_body` (`capacity` up to
      // `min(max_context, 1024)` over `feature_width = taps * h`, e.g. 12800 on
      // Qwen3.8-Flash-Next or 10240 on Qwen4-35B-A3B) needs >8 rows of group sums.
      auto needs_legacy_sums = [&](const MaterializedWeightView &wv) {
        return wv.format.starts_with("oq_affine_") &&
               !is_oq_nax_pretiled_layout(wv.layout) &&
               !(affine_nax_draft_active() &&
                 affine_nax_draft_cache->find(wv.object_id) != nullptr);
      };
      bool any_ctx_sums = needs_legacy_sums(weight("fc.weight"));
      for (U32 layer = 0; layer < config.layer_count && !any_ctx_sums; ++layer) {
        const auto p = "layers." + std::to_string(layer) + ".";
        any_ctx_sums = needs_legacy_sums(weight(p + "self_attn.k_proj.weight")) ||
                       needs_legacy_sums(weight(p + "self_attn.v_proj.weight"));
      }
      if (any_ctx_sums) {
        const U64 ctx_rows = std::min<U64>(max_context, 1024ULL);
        const U64 max_ctx_k =
            std::max<U64>(h, U64(h) * U64(config.target_layer_ids.size()));
        const U64 cs_bytes =
            mul(ctx_rows, mul((max_ctx_k + 31ULL) / 32ULL, 4ULL));
        auto cs_buf = std::make_unique<MetalBuffer>(
            context.make_private_buffer(cs_bytes));
        ctx_sums = Ref{cs_buf.get(), 0, cs_bytes};
        buffers.push_back(std::move(cs_buf));
      }
    }
    if (config.head_dim == 128U && config.sliding_window > 64U &&
        config.key_value_heads > 0U &&
        (config.query_heads % config.key_value_heads) == 0U &&
        (config.query_heads / config.key_value_heads) >= 2U) {
      const U32 gqa = config.query_heads / config.key_value_heads;
      // [MODEL:Qwen3.8-Flash-Next] Use GQA=4 4-token/TG split-KV when gqa == 4
      // (q_groups = kv_heads * 2 = 16 -> splits=15 -> 240 TGs = exact 3.0x80c),
      // halving draft KV bandwidth and engaging all 8 SGs 100%.
      const bool disable_gqa4_t4 = []() noexcept {
        const char *v = std::getenv("OMLX_M5_DISABLE_DRAFT_ATTN_GQA4_T4");
        return v != nullptr && std::string_view(v) == "1";
      }();
      const bool use_gqa4_t4 = (gqa == 4U) && !disable_gqa4_t4;
      const U32 g_tiles = use_gqa4_t4 ? 1U : ((gqa + 7U) / 8U);
      const U32 q_groups =
          use_gqa4_t4 ? (config.key_value_heads * (max_w / 4U))
                      : (config.key_value_heads * g_tiles * (max_w / 2U));
      const U32 q_groups_w8 =
          use_gqa4_t4 ? (config.key_value_heads * 2U)
                      : (config.key_value_heads * g_tiles * 4U);
      // Target 3 waves on 80-core M5 Ultra (240 TGs across 80 cores)
      // and 2 waves on smaller GPUs.
      const U32 target_waves = (gpu_cores >= 80U) ? 3U : 2U;
      U32 splits = std::clamp<U32>(
          (gpu_cores * target_waves + q_groups - 1U) / q_groups, 4U, 64U);
      U32 splits_w8 = std::clamp<U32>(
          (gpu_cores * target_waves + q_groups_w8 - 1U) / q_groups_w8, 4U, 64U);
      if (const char *env_sp = std::getenv("OMLX_M5_DRAFT_ATTN_SPLITS")) {
        const unsigned long parsed = std::strtoul(env_sp, nullptr, 10);
        if (parsed <= 64UL) {
          splits = U32(parsed);
          splits_w8 = U32(parsed);
        }
      }
      const bool disable_gqa4_t16_nax = []() noexcept {
        const char *v = std::getenv("OMLX_M5_DISABLE_DRAFT_ATTN_GQA4_T16_NAX");
        return v != nullptr && std::string_view(v) == "1";
      }();
      const bool use_gqa4_t16_nax =
          use_gqa4_t4 && !config.is_causal && config.head_dim == 128U &&
          max_w > 8U && max_w <= 16U &&
          nax_library_available(context, directory,
                                "omlx_m5_attention_nax_prefill.metallib",
                                nullptr) &&
          dflash_q27b_s9_draft16_enabled() &&
          std::getenv("OMLX_M5_DRAFT_ATTN_SPLITS") == nullptr &&
          !disable_gqa4_t16_nax;
      // [MODEL:Qwen4-35B-A3B] Stage 9 WI9.2b: B=1 GQA=8 T<=8 NAX split-KV
      // reads K/V once per KV head across all 8 Q heads (4x KV BW reduction).
      const bool use_gqa8_t8_nax =
          (gqa == 8U) && config.head_dim == 128U && config.sliding_window > 64U &&
          nax_library_available(context, directory,
                                "omlx_m5_attention_nax_prefill.metallib",
                                "OMLX_M5_DISABLE_Q4_S9_DFLASH_B1") &&
          std::getenv("OMLX_M5_DRAFT_ATTN_SPLITS") == nullptr &&
          !dflash_b1_gqa8_nax_disabled();
      // [MODEL:Qwen3.8-Flash-Next] Stage 6 (WI6.4a): B=1 GQA=4 T<=8 NAX
      // split-KV reads K/V once per KV head across all 4 Q heads (2x KV BW reduction).
      const bool use_gqa4_t8_nax =
          (gqa == 4U) && config.head_dim == 128U && config.sliding_window > 64U &&
          nax_library_available(context, directory,
                                "omlx_m5_attention_nax_prefill.metallib",
                                "OMLX_M5_DISABLE_FN_S6_DF2_GQA4_T8") &&
          std::getenv("OMLX_M5_DRAFT_ATTN_SPLITS") == nullptr &&
          !dflash_b1_gqa4_t8_nax_disabled();
      if (splits > 0U) {
        draft_attn_splits = splits;
        draft_attn_splits_w8 = splits_w8;
        draft_attn_gqa4_t4 = use_gqa4_t4;
        draft_attn_gqa4_t16_nax = use_gqa4_t16_nax;
        draft_attn_splits_t16_nax =
            use_gqa4_t16_nax
                ? dflash_b1_gqa4_t16_nax_splits(gpu_cores, config.key_value_heads)
                : 0U;
        draft_attn_gqa8_t8_nax = use_gqa8_t8_nax;
        draft_attn_splits_gqa8_t8_nax =
            use_gqa8_t8_nax
                ? dflash_b1_gqa8_nax_splits(gpu_cores, config.key_value_heads)
                : 0U;
        draft_attn_gqa4_t8_nax = use_gqa4_t8_nax;
        draft_attn_splits_gqa4_t8_nax =
            use_gqa4_t8_nax
                ? dflash_b1_gqa4_t8_nax_splits(gpu_cores, config.key_value_heads)
                : 0U;
        const U64 max_t16_rows =
            draft_attn_gqa4_t16_nax
                ? mul(U64(max_w),
                      mul(U64(config.query_heads), U64(draft_attn_splits_t16_nax)))
                : 0ULL;
        const U64 max_gqa8_nax_rows =
            draft_attn_gqa8_t8_nax
                ? mul(8ULL, mul(U64(config.query_heads),
                                U64(draft_attn_splits_gqa8_t8_nax)))
                : 0ULL;
        const U64 max_gqa4_t8_nax_rows =
            draft_attn_gqa4_t8_nax
                ? mul(8ULL, mul(U64(config.query_heads),
                                U64(draft_attn_splits_gqa4_t8_nax)))
                : 0ULL;
        const U64 total_split_rows = std::max(
            std::max(max_t16_rows, std::max(max_gqa8_nax_rows, max_gqa4_t8_nax_rows)),
            std::max(mul(U64(max_w), mul(U64(config.query_heads), U64(draft_attn_splits))),
                     mul(8ULL, mul(U64(config.query_heads), U64(draft_attn_splits_w8)))));
        const U64 pout_bytes = mul(total_split_rows, 128ULL * 4ULL);
        const U64 plse_bytes = mul(total_split_rows, 8ULL);
        auto pout_buf =
            std::make_unique<MetalBuffer>(context.make_private_buffer(pout_bytes));
        auto plse_buf =
            std::make_unique<MetalBuffer>(context.make_private_buffer(plse_bytes));
        draft_attn_partial_out = Ref{pout_buf.get(), 0, pout_bytes};
        draft_attn_partial_lse = Ref{plse_buf.get(), 0, plse_bytes};
        buffers.push_back(std::move(pout_buf));
        buffers.push_back(std::move(plse_buf));
      }
    }
    const auto install_icb = [&](Profile &installed) {
      if (context.capabilities().profile.compute_icb_eligible)
        installed.icb.emplace(context.prepare_icb_profile(
            installed.plan.key(), {.plan = &installed.plan,
                                   .bindings = installed.bindings,
                                   .parameters = &installed.parameters}));
    };
    profile = compile(true, keyed_sampling_offset);
    install_icb(profile);
    U64 unused_cpu_keyed = 0;
    cpu_profile = compile(false, unused_cpu_keyed);
    install_icb(cpu_profile);

    context_profiles.reserve(11);
    for (U32 capacity :
         {1U, 2U, 4U, 8U, 16U, 32U, 64U, 128U, 256U, 512U, 1024U}) {
      if (capacity > max_context)
        break;
      context_profiles.push_back(compile_context(capacity));
      install_icb(context_profiles.back().profile);
    }
    const U32 final_capacity = std::min(max_context, 1024U);
    if (context_profiles.back().profile.capacity < final_capacity) {
      context_profiles.push_back(compile_context(final_capacity));
      install_icb(context_profiles.back().profile);
    }

    // [MODEL:Qwen3.8-27B] Unlock ctx16 fused DFlash2 context projection when max_w > 8
    // or when 16-row hybrid speculative tree + same-tree PLD is active.
    const bool disable_ctx16 = []() noexcept {
      const char *v = std::getenv("OMLX_M5_DISABLE_Q27B_DFLASH_FUSED_CTX16");
      return v != nullptr && std::string_view(v) == "1";
    }();
    tree_draft_enabled =
        (is_q27b_dflash_cfg(cfg) && !dflash_spec_tree_disabled()) ||
        (is_q4_35b_dflash_cfg(cfg) && !q4_spec_tree_disabled()) ||
        (is_muse15_dflash_cfg(cfg) && !muse15_s4_tree16_disabled());
    const bool allow_ctx16 =
        ((max_w > 8U) || tree_draft_enabled) &&
        (max_context >= 16U) && !disable_ctx16;
    fused_profiles.reserve(allow_ctx16 ? 5U : 4U);
    fused_cpu_profiles.reserve(allow_ctx16 ? 5U : 4U);
    for (U32 ctx_cap : {1U, 2U, 4U, 8U, 16U}) {
      if (ctx_cap == 16U && !allow_ctx16)
        break;
      if (ctx_cap > max_context)
        break;
      fused_profiles.push_back(compile_fused(ctx_cap, true));
      install_icb(fused_profiles.back().profile);
      fused_cpu_profiles.push_back(compile_fused(ctx_cap, false));
      install_icb(fused_cpu_profiles.back().profile);
    }
    const U32 max_small_ctx =
        std::min(max_context, allow_ctx16 ? 16U : 8U);
    if (!fused_profiles.empty() &&
        fused_profiles.back().context_capacity < max_small_ctx) {
      fused_profiles.push_back(compile_fused(max_small_ctx, true));
      install_icb(fused_profiles.back().profile);
      fused_cpu_profiles.push_back(compile_fused(max_small_ctx, false));
      install_icb(fused_cpu_profiles.back().profile);
    }
    if (tree_draft_enabled) {
      tree_profile = compile_tree_draft(max_w);
      install_icb(tree_profile);
      tree_fused_profiles.reserve(fused_profiles.size());
      for (const auto &fp : fused_profiles) {
        tree_fused_profiles.push_back(
            compile_fused_tree_draft(fp.context_capacity, max_w));
        install_icb(tree_fused_profiles.back().profile);
      }
      // [MODEL:Qwen3.8-27B] Stage 7 (WI7.2): Compile native w=8 tree draft fast track
      // (T >= 0.4 uses w=8 + splits_w8=15; T < 0.4 keeps w=16).
      if (max_w > 8U && !dflash_dual_width_disabled(config)) {
        tree_w8_profile = compile_tree_draft(8U);
        install_icb(tree_w8_profile);
        tree_fused_w8_profiles.reserve(fused_profiles.size());
        for (const auto &fp : fused_profiles) {
          tree_fused_w8_profiles.push_back(
              compile_fused_tree_draft(fp.context_capacity, 8U));
          install_icb(tree_fused_w8_profiles.back().profile);
        }
      }
    }
  }
  Ref get(const std::string &name) const { return refs.at(name); }
  MaterializedWeightView weight(const std::string &name) const {
    return weights.parent_view("dflash2." + name);
  }
  Ref data(const std::string &name) const {
    return plane(weight(name), "data");
  }
  std::vector<float> read_weight(const std::string &name) {
    auto ref = data(name);
    auto bytes = ref.buffer->read(ref.offset, ref.bytes);
    std::vector<float> values(bytes.size() / 2);
    for (U64 i = 0; i < values.size(); ++i) {
      std::uint16_t code;
      std::memcpy(&code, bytes.data() + 2 * i, 2);
      values[i] = std::bit_cast<float>(U32(code) << 16);
    }
    return values;
  }
  U64 ensure_cpu_selector() {
    if (!selector.empty())
      return 0;
    selector = read_weight("candidate_selector.hidden_projection.weight");
    predecessor = read_weight("candidate_selector.predecessor_codebook");
    successor = read_weight("candidate_selector.successor_codebook");
    return (selector.size() + predecessor.size() + successor.size()) * 2;
  }
  std::string plan_key_suffix() const {
    const auto fnv_weight = [](U64 &hash, const MaterializedWeightView &w) {
      fnv1a_val(hash, w.object_id);
      fnv1a_str(hash, w.format);
      fnv1a_str(hash, w.layout);
      fnv1a_val(hash, w.padded_k);
      fnv1a_val(hash, w.row_start);
      fnv1a_val(hash, w.row_count);
      fnv1a_val(hash, w.in_features);
      fnv1a_val(hash, w.has_fwht64());
      for (const auto &p : w.planes) {
        fnv1a_str(hash, p.kind);
        fnv1a_val(hash, p.bytes);
      }
    };
    U64 wsig = 14695981039346656037ULL;
    fnv1a_val(wsig, features.bytes);
    fnv_weight(wsig, embedding);
    fnv_weight(wsig, head);
    const bool tied_head =
        !embedding.planes.empty() && !head.planes.empty() &&
        embedding.planes.front().buffer == head.planes.front().buffer &&
        embedding.planes.front().offset == head.planes.front().offset;
    fnv1a_val(wsig, tied_head);
    fnv1a_val(wsig, affine_nax_draft_active());
    fnv1a_val(wsig, spinquant_r1_cache != nullptr);
    if (spinquant_r1_cache) {
      fnv_weight(wsig, spinquant_r1_cache->emb_unrot_w);
      fnv_weight(wsig, spinquant_r1_cache->head_rot_w);
      fnv1a_val(wsig, spinquant_r1_cache->nax_active());
    }
    fnv_weight(wsig, weight("fc.weight"));
    fnv_weight(wsig, weight("hidden_norm.weight"));
    fnv_weight(wsig, weight("norm.weight"));
    fnv_weight(wsig, weight("candidate_selector.hidden_projection.weight"));
    fnv_weight(wsig, weight("candidate_selector.predecessor_codebook"));
    fnv_weight(wsig, weight("candidate_selector.successor_codebook"));
    for (U32 layer = 0; layer < config.layer_count; ++layer) {
      const auto p = "layers." + std::to_string(layer) + ".";
      for (const char *suffix :
           {"input_layernorm.weight", "attention_conv.kernel_projection.weight",
            "self_attn.q_proj.weight", "self_attn.k_proj.weight",
            "self_attn.v_proj.weight", "self_attn.o_proj.weight",
            "post_attention_layernorm.weight",
            "mlp_conv.kernel_projection.weight", "mlp.gate_proj.weight",
            "mlp.up_proj.weight", "mlp.down_proj.weight"}) {
        fnv_weight(wsig, weight(p + suffix));
      }
    }
    std::string taps = config.target_layer_ids.empty() ? "none" : "";
    for (std::size_t i = 0; i < config.target_layer_ids.size(); ++i) {
      if (i)
        taps.push_back('-');
      taps += std::to_string(config.target_layer_ids[i]);
    }
    return ".L" + std::to_string(config.layer_count) + ".h" +
           std::to_string(h) + ".f" +
           std::to_string(config.intermediate_size) + ".v" +
           std::to_string(config.vocabulary_size) + ".qh" +
           std::to_string(config.query_heads) + ".kvh" +
           std::to_string(config.key_value_heads) + ".hd" +
           std::to_string(config.head_dim) + ".cg" +
           std::to_string(config.conv_group_size) + ".sw" +
           std::to_string(config.sliding_window) + ".bs" +
           std::to_string(config.block_size) +
           (max_w > 8u ? (".mw" + std::to_string(max_w)) : std::string{}) +
           ".sr" +
           std::to_string(config.selector_rank) + ".sk" +
           std::to_string(config.selector_top_k) + ".eps" +
           std::to_string(word(config.epsilon)) + ".th" +
           std::to_string(word(config.rope_theta)) + ".ctx" +
           std::to_string(max_context) + ".gc" + std::to_string(gpu_cores) +
           ".lsk" + std::to_string(linear_split_k_target_slices) + ".bf16nax" +
           (bf16_nax_enabled ? "1" : "0") + ".ic" +
           (config.is_causal ? "1" : "0") + ".gas" +
           std::to_string(draft_attn_splits) + ".gas8_" +
           std::to_string(draft_attn_splits_w8) +
           (dflash_dual_width_disabled(config) ? ".dw0" : ".dw1") +
           (draft_attn_gqa4_t4 ? ".gqa4t4" : "") +
           (draft_attn_gqa4_t16_nax
                ? (draft_attn_splits_t16_nax == 20U
                       ? std::string(".gqa4t16nax")
                       : (".gqa4t16nax_" +
                          std::to_string(draft_attn_splits_t16_nax)))
                : std::string{}) +
           (draft_attn_gqa8_t8_nax
                ? (".gqa8t8nax_" + std::to_string(draft_attn_splits_gqa8_t8_nax))
                : "") +
           (draft_attn_gqa4_t8_nax
                ? (".gqa4t8nax_" + std::to_string(draft_attn_splits_gqa4_t8_nax))
                : "") +
           (dflash_q27b_s9_draft16_enabled() ? ".s9d16_1" : ".s9d16_0") +
           (std::getenv("OMLX_M5_ENABLE_MIVFP4_SWIGLU_BM32") ? ".sw32_1" : "") +
           (std::getenv("OMLX_M5_DISABLE_MIVFP4_FWHT_BM16_HOIST") ? ".fwh0" : "") +
           (std::getenv("OMLX_M5_DISABLE_DFLASH_FUSED_SWIGLU64_FWHT") ? ".dfsw64_0" : "") +
           (dflash_mivfp4_5l_kv_disabled() ? ".df4k0" : "") +
           (dflash_packed_5l_kv_disabled() ? ".dfpk0" : "") +
           (affine_nax_mivfp4_zram_bm16_bn32_k4096_enabled() ? ".pbn32_1" : ".pbn32_0") +
           (affine_nax_mivfp4_zram_bm16_bn32_inline_fwht_enabled() ? ".ibf1" : ".ibf0") +
           ((config.output_multiplier != 1.0F ||
             config.final_logit_softcapping > 0.0F)
                ? (".om" + std::to_string(word(config.output_multiplier)) +
                   ".lsc" + std::to_string(word(config.final_logit_softcapping)))
                : std::string{}) +
           (muse15_s4_draft_opt_disabled() ? ".ms4d0" : "") +
           (muse15_s4_tree16_disabled() ? ".ms4t0" : "") +
           (exact_rope_enabled ? ".er1" : ".er0") +
           ".tl-" + taps + ".ws" +
           hex64(wsig) + ".v5";
  }
  U32 dflash_bf16_nax_split_k(U32 n, U32 k, U32 bk, U32 bn, U32 bm,
                              const char *env_override = "OMLX_M5_BF16_NAX_SK") const {
    U32 sk = bf16_nax_split_k(n, k, bk, bn, gpu_cores);
    if (gpu_cores >= 80u && bm == 8u && bn == 16u && bk == 128u &&
        n < 65536u && (k / bk) >= 8u && std::getenv(env_override) == nullptr &&
        std::getenv("OMLX_M5_BF16_NAX_SK") == nullptr) {
      sk = 8u;
    }
    return sk;
  }
  void emit_dflash_bf16_nax(Encoder &e, const MaterializedWeightView &w, Ref x,
                            Ref y, U32 n, U32 k,
                            std::optional<U32> explicit_t = {}) {
    const U32 sel_t = nax_effective_select_t(e, explicit_t);
    const U32 bk = bf16_nax_bk(k);
    const U32 bn = bf16_nax_bn(n, bk);
    if (dflash_q27b_s9_draft16_enabled() && gpu_cores >= 80u && sel_t > 8u &&
        sel_t <= 16u && bn == 16u && bk == 128u && n <= 2048u &&
        (k / bk) >= 8u && !explicit_t.has_value() &&
        std::getenv("OMLX_M5_BF16_NAX_BN") == nullptr &&
        std::getenv("OMLX_M5_BF16_NAX_SK") == nullptr) {
      const U32 t = explicit_t.value_or(e.profile.capacity);
      const U32 mp = bf16_nax_mp(t);
      const std::optional<U32> tokens_patch = std::optional<U32>(3u);
      const U32 sk = 8u;
      const U32 padded_n = ((n + bn - 1u) / bn) * bn;
      const U32 x_tiles = padded_n / bn;
      const U32 y_tiles = (t + 15u) / 16u;
      const MetalDispatchSize grid{.width = U64(x_tiles) * 32u * sk,
                                   .height = y_tiles};
      const MetalDispatchSize threads{.width = 32u * sk};
      e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
      auto &d = e.emit("bf16_nax", "omlx_m5_bf16_nax_bk128_bm16_n16_sk8",
                       grid, threads, {x, plane(w, "data"), y});
      e.dynamic(d, 3, words({n, k, mp, t}), tokens_patch);
      e.record_weight(w, n, k, "bf16_nax_m5_v1", "bf16_nax_m5_v1", {},
                      "linear_row_exact_portable_v1",
                      "bf16.nax.bk128.n16.sk8.v1", true, explicit_t);
      return;
    }
    if (!(gpu_cores >= 80u && sel_t <= 8u && bn == 16u && bk == 128u &&
          n < 65536u && (k / bk) >= 8u &&
          std::getenv("OMLX_M5_BF16_NAX_BN") == nullptr &&
          std::getenv("OMLX_M5_BF16_NAX_SK") == nullptr)) {
      linear_bf16_nax(e, w, x, y, n, k, explicit_t, gpu_cores);
      return;
    }
    const U32 t = explicit_t.value_or(e.profile.capacity);
    const U32 mp = bf16_nax_mp(t);
    const std::optional<U32> tokens_patch =
        explicit_t.has_value() ? std::nullopt : std::optional<U32>(3u);
    const U32 sk = 8u;
    const U32 padded_n = ((n + bn - 1u) / bn) * bn;
    const U32 rf = nax_select_row_factor(sel_t);
    const U32 sel_y_tiles = nax_y_tiles(bf16_nax_mp(sel_t), rf);
    const U32 y_tiles = nax_y_tiles(mp, rf);
    const U32 nsg =
        nax_select_nsg_bn16(padded_n, sel_y_tiles, sk, gpu_cores, true);
    std::string fn = "omlx_m5_bf16_nax_bk128_n16_sk8";
    if (rf > 1u || nsg > 1u) {
      fn += "_rf" + std::to_string(rf) + "_nsg" + std::to_string(nsg);
    }
    const U32 x_tiles = (padded_n / bn + nsg - 1u) / nsg;
    const MetalDispatchSize grid{.width = U64(x_tiles) * 32u * sk * nsg,
                                 .height = y_tiles};
    const MetalDispatchSize threads{.width = 32u * sk * nsg};
    e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
    auto &d = e.emit("bf16_nax", fn, grid, threads, {x, plane(w, "data"), y});
    e.dynamic(d, 3, words({n, k, mp, t}), tokens_patch);
    e.record_weight(w, n, k, "bf16_nax_m5_v1", "bf16_nax_m5_v1", {},
                    "linear_row_exact_portable_v1", "bf16.nax.bk128.n16.sk8.v1",
                    true, explicit_t);
  }
  void emit_dflash_bf16_nax_swiglu(Encoder &e,
                                   const MaterializedWeightView &gw,
                                   const MaterializedWeightView &uw, Ref x,
                                   Ref y, U32 n, U32 k,
                                   std::optional<U32> explicit_t = {}) {
    const U32 sel_t = nax_effective_select_t(e, explicit_t);
    const U32 bk = bf16_nax_bk(k);
    if (!(gpu_cores >= 80u && sel_t <= 8u && bk == 128u && n < 65536u &&
          (k / bk) >= 8u &&
          std::getenv("OMLX_M5_BF16_NAX_SWIGLU_BN") == nullptr &&
          std::getenv("OMLX_M5_BF16_NAX_SWIGLU_SK") == nullptr &&
          std::getenv("OMLX_M5_BF16_NAX_SK") == nullptr)) {
      linear_bf16_nax_swiglu(e, gw, uw, x, y, n, k, gpu_cores, explicit_t);
      return;
    }
    const U32 t = explicit_t.value_or(e.profile.capacity);
    const U32 mp = bf16_nax_mp(t);
    const std::optional<U32> tokens_patch =
        explicit_t.has_value() ? std::nullopt : std::optional<U32>(3u);
    const U32 rf = nax_select_row_factor(sel_t);
    const U32 y_tiles = nax_y_tiles(mp, rf);
    const U32 padded_n = ((n + 15u) / 16u) * 16u;
    std::string fn = "omlx_m5_bf16_nax_swiglu_bk128_n16_sk8";
    if (rf > 1u) {
      fn += "_rf" + std::to_string(rf);
    }
    const MetalDispatchSize grid{.width = U64(padded_n / 16u) * 256u,
                                 .height = y_tiles};
    const MetalDispatchSize threads{.width = 256u};
    e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
    auto &d = e.emit("bf16_nax", fn, grid, threads,
                     {x, plane(gw, "data"), plane(uw, "data"), y});
    e.dynamic(d, 4, words({n, k, mp, t}), tokens_patch);
    e.record_weight(gw, n, k, "bf16_nax_m5_v1", "bf16_nax_m5_v1", {},
                    "linear_row_exact_portable_v1", "bf16.nax.bk128.n16.sk8.v1",
                    true, explicit_t);
    e.record_weight(uw, n, k, "bf16_nax_m5_v1", "bf16_nax_m5_v1", {},
                    "linear_row_exact_portable_v1", "bf16.nax.bk128.n16.sk8.v1",
                    true, explicit_t);
  }
  void emit_bf16_nax_fused(
      Encoder &e, Ref w_data,
      std::initializer_list<std::pair<MaterializedWeightView, U32>> parts,
      Ref x, Ref y, U32 n, U32 k) {
    const U32 t = e.profile.capacity;
    const U32 mp = bf16_nax_mp(t);
    const U32 sel_t = nax_effective_select_t(e, std::nullopt);
    const auto sel_exp = nax_effective_select_explicit_t(e, std::nullopt);
    const U32 bk = bf16_nax_bk(k);
    const std::optional<U32> tokens_patch(3u);
    const U32 default_padded_n = ((n + 15u) / 16u) * 16u;
    const NaxWidePrefillTile wide_tile =
        (std::getenv("OMLX_M5_BF16_NAX_BN") == nullptr &&
         std::getenv("OMLX_M5_BF16_NAX_SK") == nullptr)
            ? nax_select_wide_prefill_tile(default_padded_n, sel_t, sel_exp,
                                           gpu_cores)
            : NaxWidePrefillTile::none;
    std::string grp;
    if (wide_tile != NaxWidePrefillTile::none) {
      const bool is_64 = (wide_tile == NaxWidePrefillTile::bm64_bn64);
      const U32 tile_mn = is_64 ? 64u : 32u;
      const U32 tptg = is_64 ? 128u : 32u;
      const U32 x_tiles = (n + tile_mn - 1u) / tile_mn;
      const U32 y_tiles = (t + tile_mn - 1u) / tile_mn;
      const std::string tag = is_64 ? "bm64_bn64" : "bm32_bn32";
      const std::string fn =
          "omlx_m5_bf16_nax_bk" + std::to_string(bk) + "_" + tag + "_sk1";
      const MetalDispatchSize grid{.width = U64(x_tiles) * tptg,
                                   .height = y_tiles};
      const MetalDispatchSize threads{.width = tptg};
      e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
      auto &d = e.emit("bf16_nax", fn, grid, threads, {x, w_data, y});
      e.dynamic(d, 3, words({n, k, mp, t}), tokens_patch);
      grp = "bf16.nax.bk" + std::to_string(bk) + "." + tag + ".sk1.v1";
    } else {
      const U32 bn = bf16_nax_bn(n, bk);
      const U32 base_sk = bf16_nax_split_k(n, k, bk, bn, gpu_cores);
      const U32 padded_n = ((n + bn - 1u) / bn) * bn;
      const U32 rf = nax_select_row_factor(sel_t);
      const U32 bm =
          (rf == 1u && sel_t >= 9u &&
           ((bn == 16u && (base_sk == 2u || base_sk == 4u || base_sk == 8u)) ||
            (bn == 32u && base_sk == 2u)))
              ? ((sel_t >= 17u) ? 32u : 16u)
              : 8u;
      const U32 sk = dflash_bf16_nax_split_k(n, k, bk, bn, bm);
      const U32 sel_y_tiles =
          (bm > 8u) ? ((sel_t + bm - 1u) / bm)
                    : nax_y_tiles(bf16_nax_mp(sel_t), rf);
      const U32 y_tiles =
          (bm > 8u) ? ((t + bm - 1u) / bm) : nax_y_tiles(mp, rf);
      const U32 nsg =
          (bm == 8u && bn == 16u)
              ? nax_select_nsg_bn16(padded_n, sel_y_tiles, sk, gpu_cores, true)
              : 1u;
      std::string fn = "omlx_m5_bf16_nax_bk" + std::to_string(bk) +
                       (bm > 8u ? ("_bm" + std::to_string(bm)) : std::string{}) +
                       "_n" + std::to_string(bn) + "_sk" + std::to_string(sk);
      if (bm == 8u && bn == 16u && (rf > 1u || nsg > 1u)) {
        fn += "_rf" + std::to_string(rf) + "_nsg" + std::to_string(nsg);
      } else if (bm == 8u && rf > 1u) {
        fn += "_rf" + std::to_string(rf);
      }
      const U32 x_tiles = (padded_n / bn + nsg - 1u) / nsg;
      const MetalDispatchSize grid{.width = U64(x_tiles) * 32u * sk * nsg,
                                   .height = y_tiles};
      const MetalDispatchSize threads{.width = 32u * sk * nsg};
      e.profile.numeric_contract_id = "linear_row_exact_portable_v1";
      auto &d = e.emit("bf16_nax", fn, grid, threads, {x, w_data, y});
      e.dynamic(d, 3, words({n, k, mp, t}), tokens_patch);
      grp = "bf16.nax.bk" + std::to_string(bk) + ".n" + std::to_string(bn) +
            ".sk" + std::to_string(sk) + ".v1";
    }
    for (const auto &[pw, pn] : parts) {
      e.record_weight(pw, pn, k, "bf16_nax_m5_v1", "bf16_nax_m5_v1", {},
                      "linear_row_exact_portable_v1", grp, true);
    }
  }
  void linear_weight_with_sums(Encoder &e, const MaterializedWeightView &w,
                               Ref x, Ref y, U32 n, U32 k, Ref sums_ref) {
    if (bf16_nax_enabled && bf16_nax_weight_eligible(w, n, k)) {
      emit_dflash_bf16_nax(e, w, x, y, n, k);
      return;
    }
    const auto decision = resolve_linear_route(
        w, n, k, e.profile.capacity, context.capabilities().device, {},
        linear_policy);
    detail::forward::linear(e, w, x, y, n, k, sums_ref, get("zero"),
                            decision.route);
    e.record_weight(w, n, k, decision.route.family, decision.source,
                    decision.fallback_reason, decision.route.numeric_contract_id,
                    decision.route.row_exact_group, decision.route.row_exact);
  }
  void linear_spinquant_r1(Encoder &e, const MaterializedWeightView &w,
                           const TiledAffineWeight *tw, Ref x, Ref y, U32 n,
                           U32 k, Ref sums_ref,
                           std::optional<U32> explicit_t = {}) {
    if (tw != nullptr && affine_nax_xs.buffer != nullptr && tw->n == n &&
        tw->k == k) {
      linear_affine_nax(e, *tw, x, affine_nax_xs, y, explicit_t, gpu_cores);
      e.record_weight(w, n, k, "affine_nax_m5_v1", "affine_nax_m5_v1", {},
                      "linear_row_exact_portable_v1",
                      affine_nax_group(e, *tw, explicit_t, gpu_cores), true,
                      explicit_t);
      return;
    }
    if (bf16_nax_enabled && bf16_nax_weight_eligible(w, n, k)) {
      linear_bf16_nax(e, w, x, y, n, k, explicit_t, gpu_cores);
      return;
    }
    const U32 t = explicit_t.value_or(e.profile.capacity);
    const auto decision = resolve_linear_route(
        w, n, k, t, context.capabilities().device, {}, linear_policy);
    detail::forward::linear(e, w, x, y, n, k, sums_ref, get("zero"),
                            decision.route, explicit_t);
    e.record_weight(w, n, k, decision.route.family, decision.source,
                    decision.fallback_reason, decision.route.numeric_contract_id,
                    decision.route.row_exact_group, decision.route.row_exact,
                    explicit_t);
  }
  void linear_with_sums(Encoder &e, const std::string &name, Ref x, Ref y,
                        U32 n, U32 k, Ref sums_ref,
                        bool input_already_fwht64 = false) {
    const auto w = weight(name);
    if (linear_policy == LinearNumericPolicy::RowExactPortableV1 &&
        mxfp4_nax_active()) {
      if (const auto *tw = mxfp4_nax_cache->find(w.object_id);
           tw && tw->n == n && tw->k == k) {
        linear_mxfp4_nax(e, *tw, x, y, f16_scratch, f16_row_scale);
        e.record_weight(
            w, n, k, "mxfp4_nax_m5_v1", "mxfp4_nax_m5_v1", {},
            "linear_row_exact_portable_v1",
            "mxfp4.nax.f16_bk128.sk" + std::to_string(tw->split_k) + ".v1",
            true);
        return;
      }
    }
    if (affine_nax_draft_active() &&
        (linear_policy == LinearNumericPolicy::RowExactPortableV1 ||
         is_oq_nax_pretiled_layout(w.layout))) {
      if (const auto *tw = affine_nax_draft_cache->find(w.object_id);
          tw && tw->n == n && tw->k == k) {
        if (w.has_fwht64() && !input_already_fwht64) {
          linear_affine_nax_fwht64(e, *tw, x, fwht_rot_scratch, affine_nax_xs,
                                   y, std::nullopt, gpu_cores);
        } else {
          linear_affine_nax(e, *tw, x, affine_nax_xs, y, std::nullopt,
                            gpu_cores);
        }
        e.record_weight(w, n, k, "affine_nax_m5_v1", "affine_nax_m5_v1", {},
                        "linear_row_exact_portable_v1",
                        affine_nax_group(e, *tw, std::nullopt, gpu_cores),
                        true);
        return;
      }
    }
    if (bf16_nax_enabled && bf16_nax_weight_eligible(w, n, k)) {
      emit_dflash_bf16_nax(e, w, x, y, n, k);
      return;
    }
    const auto decision = resolve_linear_route(
        w, n, k, e.profile.capacity, context.capabilities().device, {},
        linear_policy);
    Ref x_leg = x;
    const bool pretiled_inline_fwht =
        (w.layout == "mx_nax_tiled_bk128_v1" ||
         is_oq_nax_pretiled_layout(w.layout));
    if (w.has_fwht64() && !input_already_fwht64 && !pretiled_inline_fwht) {
      detail::forward::emit_fwht64_bf16(e, x, fwht_rot_scratch, k);
      x_leg = fwht_rot_scratch;
    }
    detail::forward::linear(e, w, x_leg, y, n, k, sums_ref, get("zero"),
                            decision.route);
    e.record_weight(w, n, k, decision.route.family, decision.source,
                    decision.fallback_reason, decision.route.numeric_contract_id,
                    decision.route.row_exact_group, decision.route.row_exact);
  }
  void linear(Encoder &e, const std::string &name, Ref x, Ref y, U32 n, U32 k,
              bool input_already_fwht64 = false) {
    linear_with_sums(e, name, x, y, n, k, get("sums"), input_already_fwht64);
  }
  bool try_mivfp4_zram_concat(
      Encoder &e, std::span<const MaterializedWeightView> parts,
      std::span<const U32> part_ns, Ref x, Ref dst_concat, U32 k) {
    if (!affine_nax_draft_active() || parts.size() < 2u || parts.size() > 4u ||
        parts.size() != part_ns.size()) {
      return false;
    }
    std::array<const TiledAffineWeight *, 4> tws{};
    U32 total_n = 0u;
    U32 x_tiles = 0u;
    const U32 bits0 = affine_nax_bits(parts[0].format);
    if (!is_mivfp4_bits(bits0)) {
      return false;
    }
    for (std::size_t i = 0; i < parts.size(); ++i) {
      const auto &pw = parts[i];
      if (pw.has_fwht64() ||
          !(linear_policy == LinearNumericPolicy::RowExactPortableV1 ||
            is_oq_nax_pretiled_layout(pw.layout))) {
        return false;
      }
      const auto *tw = affine_nax_draft_cache->find(pw.object_id);
      if (tw == nullptr || tw->bits != bits0 || tw->bn != 16u ||
          tw->n != part_ns[i] || tw->k != k ||
          !affine_nax_mivfp4_zram_eligible(e, *tw) ||
          (i + 1u < parts.size() && (tw->n % 16u) != 0u)) {
        return false;
      }
      tws[i] = tw;
      total_n += tw->n;
      x_tiles += (tw->n + 15u) / 16u;
    }
    TiledAffineWeight virt = *tws[0];
    virt.n = total_n;
    virt.padded_n = x_tiles * 16u;
    const U32 sel_t = nax_effective_select_t(e, std::nullopt);
    const auto sel_exp = nax_effective_select_explicit_t(e, std::nullopt);
    if (affine_nax_select_wide(virt, sel_t, sel_exp, gpu_cores) !=
        NaxWidePrefillTile::none) {
      return false;
    }
    linear_affine_nax_mivfp4_zram_concat4(
        e, std::span<const TiledAffineWeight *const>(tws.data(), parts.size()),
        x, dst_concat, std::nullopt, gpu_cores);
    const std::string grp =
        affine_nax_mivfp4_zram_concat4_group(e, *tws[0], total_n);
    for (std::size_t i = 0; i < parts.size(); ++i) {
      e.record_weight(parts[i], part_ns[i], k, "affine_nax_m5_v1",
                      "affine_nax_m5_v1", {}, "linear_row_exact_portable_v1",
                      grp, true);
    }
    return true;
  }
  bool try_q8_concat_qkv(Encoder &e, U32 layer,
                         const MaterializedWeightView &qw_v,
                         const MaterializedWeightView &kw_v,
                         const MaterializedWeightView &vw_v, Ref x,
                         Ref dst_qkv) {
    if (!affine_nax_draft_active()) {
      return false;
    }
    const auto *qkv_tw =
        affine_nax_draft_cache->find(kDFlashConcatLayerQkvBaseId + layer);
    const U32 qkv_n = q + 2u * kv;
    if (qkv_tw == nullptr || qkv_tw->bits != 8u || qkv_tw->bn != 16u ||
        qkv_tw->n != qkv_n || qkv_tw->k != h) {
      return false;
    }
    linear_affine_nax(e, *qkv_tw, x, affine_nax_xs, dst_qkv, std::nullopt,
                      gpu_cores);
    const std::string grp =
        affine_nax_group(e, *qkv_tw, std::nullopt, gpu_cores);
    e.record_weight(qw_v, q, h, "affine_nax_m5_v1", "affine_nax_m5_v1", {},
                    "linear_row_exact_portable_v1", grp, true);
    e.record_weight(kw_v, kv, h, "affine_nax_m5_v1", "affine_nax_m5_v1", {},
                    "linear_row_exact_portable_v1", grp, true);
    e.record_weight(vw_v, kv, h, "affine_nax_m5_v1", "affine_nax_m5_v1", {},
                    "linear_row_exact_portable_v1", grp, true);
    return true;
  }
  bool try_affine_nax_swiglu_mlp(Encoder &e, const std::string &p,
                                 Ref x_prepared, Ref y_product,
                                 Ref y_projected, Ref sums_ref) {
    if (!affine_nax_draft_active()) {
      return false;
    }
    const auto gw_v = weight(p + "mlp.gate_proj.weight");
    const auto uw_v = weight(p + "mlp.up_proj.weight");
    const auto dw_v = weight(p + "mlp.down_proj.weight");
    if (gw_v.has_fwht64() != uw_v.has_fwht64()) {
      return false;
    }
    if (linear_policy != LinearNumericPolicy::RowExactPortableV1 &&
        (!is_oq_nax_pretiled_layout(gw_v.layout) ||
         !is_oq_nax_pretiled_layout(uw_v.layout))) {
      return false;
    }
    const auto *gw = affine_nax_draft_cache->find(gw_v.object_id);
    const auto *uw = affine_nax_draft_cache->find(uw_v.object_id);
    if (gw == nullptr || uw == nullptr || gw->bits != uw->bits ||
        gw->bn != 16u || uw->bn != 16u ||
        gw->n != config.intermediate_size || gw->k != h ||
        uw->n != config.intermediate_size || uw->k != h ||
        gw->split_k != uw->split_k) {
      return false;
    }
    const auto *dw = affine_nax_draft_cache->find(dw_v.object_id);
    const U32 sel_t = nax_effective_select_t(e, std::nullopt);
    const auto sel_exp = nax_effective_select_explicit_t(e, std::nullopt);
    const char *dis_fused_swi_env =
        std::getenv("OMLX_M5_DISABLE_DFLASH_FUSED_SWIGLU64_FWHT");
    const bool disable_fused_fwht_out =
        dis_fused_swi_env != nullptr && std::string_view(dis_fused_swi_env) == "1";
    const bool can_fuse_fwht_out =
        !disable_fused_fwht_out && sel_t <= 32u &&
        dw != nullptr && dw_v.has_fwht64() && !gw_v.has_fwht64() &&
        !uw_v.has_fwht64() && (config.intermediate_size % 64u) == 0u &&
        dw->n == h && dw->k == config.intermediate_size &&
        (linear_policy == LinearNumericPolicy::RowExactPortableV1 ||
         is_oq_nax_pretiled_layout(dw_v.layout)) &&
        affine_nax_mivfp4_zram_eligible(e, *gw) &&
        affine_nax_mivfp4_zram_eligible(e, *uw) &&
        affine_nax_mivfp4_zram_eligible(e, *dw) &&
        affine_nax_select_wide(*gw, sel_t, sel_exp, gpu_cores) ==
            NaxWidePrefillTile::none &&
        affine_nax_select_wide(*dw, sel_t, sel_exp, gpu_cores) ==
            NaxWidePrefillTile::none;
    Ref x_in = x_prepared;
    if (gw_v.has_fwht64()) {
      detail::forward::emit_fwht64_bf16(e, x_prepared, fwht_rot_scratch, h);
      x_in = fwht_rot_scratch;
    }
    linear_affine_nax_swiglu(e, *gw, *uw, x_in, affine_nax_xs, y_product,
                             gpu_cores, std::nullopt, 0u, 0u, 0u,
                             can_fuse_fwht_out);
    const std::string grp = affine_nax_group(
        e, *gw, std::nullopt, gpu_cores, uw->group_size);
    e.record_weight(gw_v, config.intermediate_size, h, "affine_nax_m5_v1",
                    "affine_nax_m5_v1", {}, "linear_row_exact_portable_v1", grp,
                    true);
    e.record_weight(uw_v, config.intermediate_size, h, "affine_nax_m5_v1",
                    "affine_nax_m5_v1", {}, "linear_row_exact_portable_v1", grp,
                    true);
    linear_with_sums(e, p + "mlp.down_proj.weight", y_product, y_projected, h,
                     config.intermediate_size, sums_ref, can_fuse_fwht_out);
    return true;
  }
  void norm(Encoder &e, const std::string &name, Ref x, Ref y) {
    U32 rows = e.profile.capacity;
    auto &d = e.emit("dflash_forward", "omlx_m5_draft_rmsnorm",
                     {.width = 256, .height = rows}, {.width = 256},
                     {x, data(name), y});
    e.dynamic(d, 3, words({h, rows, word(config.epsilon), 0}), 1);
  }
  void conv(Encoder &e, const std::string &name, Ref x, Ref out, U32 half) {
    const U32 body_w = e.profile.capacity;
    if ((h & 3u) == 0u && (config.conv_group_size & 3u) == 0u) {
      const U32 vec_cols = h >> 2u;
      const U32 grid_x = ((vec_cols + 127u) / 128u) * 128u;
      auto &d = e.emit("dflash_forward", "omlx_m5_draft_conv_vec4",
                       {.width = grid_x, .height = body_w}, {.width = 128},
                       {x, get("dynamic"), data(name + ".base_kernel"), out});
      e.dynamic(d, 4, words({body_w, h, config.conv_group_size, half}), 0);
      return;
    }
    auto &d = e.emit("dflash_forward", "omlx_m5_draft_conv",
                     {.width = U64(body_w) * h}, {.width = 128},
                     {x, get("dynamic"), data(name + ".base_kernel"), out});
    e.dynamic(d, 4, words({body_w, h, config.conv_group_size, half}), 0);
  }
  void conv_add_norm(Encoder &e, const std::string &conv_name,
                     const std::string &norm_name, Ref projected, Ref hidden,
                     Ref norm_out) {
    const U32 body_w = e.profile.capacity;
    auto &d = e.emit("dflash_forward", "omlx_m5_draft_conv_add_rmsnorm",
                     {.width = 256, .height = body_w}, {.width = 256},
                     {projected, get("dynamic"),
                      data(conv_name + ".base_kernel"), hidden,
                      data(norm_name), norm_out});
    e.dynamic(d, 6, words({body_w, h, config.conv_group_size, word(config.epsilon)}),
              0);
  }
  void rope(Encoder &e, Ref x, const std::string &name, U32 heads) {
    auto &d = e.emit("dflash_forward", "omlx_m5_draft_rope",
                     {.width = 32, .height = U64(e.profile.capacity) * heads},
                     {.width = 32}, {x, data(name), get("rope_exact_table")});
    e.dynamic(d, 3,
              words({e.profile.capacity, heads, config.head_dim, 0,
                     word(config.epsilon), word(config.rope_theta)}),
              0, 3);
  }
  void emit_draft_backbone_attention(Encoder &e, U32 layer, Ref q_ref,
                                     Ref nk_ref, Ref nv_ref, U32 q_stride_arg,
                                     U32 nk_stride_arg) {
    const U32 body_w = e.profile.capacity;
    const bool use_t16_nax =
        draft_attn_gqa4_t16_nax && body_w > 8U && body_w <= 16U;
    const bool use_gqa8_t8_nax = draft_attn_gqa8_t8_nax && body_w <= 8U;
    const bool use_gqa4_t8_nax = draft_attn_gqa4_t8_nax && body_w <= 8U;
    const U32 eff_splits =
        use_t16_nax ? draft_attn_splits_t16_nax
                    : (use_gqa8_t8_nax
                           ? draft_attn_splits_gqa8_t8_nax
                           : (use_gqa4_t8_nax
                                  ? draft_attn_splits_gqa4_t8_nax
                                  : ((body_w <= 8U && draft_attn_splits_w8 > 0U)
                                         ? draft_attn_splits_w8
                                         : draft_attn_splits)));
    const Ref ck_ref = get("cache_key." + std::to_string(layer));
    const Ref cv_ref = get("cache_value." + std::to_string(layer));
    const U32 ring_cap = std::min(max_context, config.sliding_window);
    if (eff_splits > 0U && draft_attn_partial_out.buffer != nullptr &&
        draft_attn_partial_lse.buffer != nullptr) {
      if (use_t16_nax) {
        auto &sp = e.emit(
            "attention_nax_prefill", "omlx_m5_draft_attention_gqa4_t16_nax_split",
            {.width = U64(eff_splits) * 256ULL,
             .height = U64(config.key_value_heads)},
            {.width = 256},
            {q_ref, nk_ref, nv_ref, ck_ref, cv_ref, draft_attn_partial_out,
             draft_attn_partial_lse});
        e.dynamic(sp, 7,
                  words({body_w, 0, config.query_heads, config.key_value_heads,
                         config.head_dim, config.sliding_window, ring_cap,
                         q_stride_arg, nk_stride_arg, config.is_causal ? 1U : 0U,
                         eff_splits, 1u}),
                  0, 1);
      } else if (use_gqa8_t8_nax) {
        auto &sp = e.emit(
            "attention_nax_prefill", "omlx_m5_draft_attention_gqa8_t8_nax_split",
            {.width = U64(eff_splits) * 256ULL,
             .height = U64(config.key_value_heads)},
            {.width = 256},
            {q_ref, nk_ref, nv_ref, ck_ref, cv_ref, draft_attn_partial_out,
             draft_attn_partial_lse});
        e.dynamic(sp, 7,
                  words({body_w, 0, config.query_heads, config.key_value_heads,
                         config.head_dim, config.sliding_window, ring_cap,
                         q_stride_arg, nk_stride_arg, config.is_causal ? 1U : 0U,
                         eff_splits, 1u}),
                  0, 1);
      } else if (use_gqa4_t8_nax) {
        auto &sp = e.emit(
            "attention_nax_prefill", "omlx_m5_draft_attention_gqa4_t8_nax_split",
            {.width = U64(eff_splits) * 128ULL,
             .height = U64(config.key_value_heads)},
            {.width = 128},
            {q_ref, nk_ref, nv_ref, ck_ref, cv_ref, draft_attn_partial_out,
             draft_attn_partial_lse});
        e.dynamic(sp, 7,
                  words({body_w, 0, config.query_heads, config.key_value_heads,
                         config.head_dim, config.sliding_window, ring_cap,
                         q_stride_arg, nk_stride_arg, config.is_causal ? 1U : 0U,
                         eff_splits, 1u}),
                  0, 1);
      } else if (draft_attn_gqa4_t4) {
        const U64 q_groups = U64(config.key_value_heads) * U64(body_w / 4u);
        auto &sp = e.emit(
            "dflash_forward", "omlx_m5_draft_attention_gqa4_t4_split",
            {.width = U64(eff_splits) * 256ULL, .height = q_groups},
            {.width = 256},
            {q_ref, nk_ref, nv_ref, ck_ref, cv_ref, draft_attn_partial_out,
             draft_attn_partial_lse});
        e.dynamic(sp, 7,
                  words({body_w, 0, config.query_heads, config.key_value_heads,
                         config.head_dim, config.sliding_window, ring_cap,
                         q_stride_arg, nk_stride_arg, config.is_causal ? 1U : 0U,
                         eff_splits, body_w / 4u}),
                  0, 1);
      } else {
        const U32 gqa = config.query_heads / config.key_value_heads;
        const U32 g_tiles = (gqa + 7U) / 8U;
        const U64 q_groups =
            U64(config.key_value_heads) * U64(g_tiles) * U64(body_w / 2u);
        auto &sp = e.emit(
            "dflash_forward", "omlx_m5_draft_attention_gqa_split",
            {.width = U64(eff_splits) * 256ULL, .height = q_groups},
            {.width = 256},
            {q_ref, nk_ref, nv_ref, ck_ref, cv_ref, draft_attn_partial_out,
             draft_attn_partial_lse});
        e.dynamic(sp, 7,
                  words({body_w, 0, config.query_heads, config.key_value_heads,
                         config.head_dim, config.sliding_window, ring_cap,
                         q_stride_arg, nk_stride_arg, config.is_causal ? 1U : 0U,
                         eff_splits, g_tiles | ((body_w / 2u) << 16u)}),
                  0, 1);
      }
      const U64 merge_tgs = (U64(body_w) * U64(config.query_heads) + 1ULL) / 2ULL;
      auto &mg = e.emit(
          "dflash_forward", "omlx_m5_draft_attention_gqa_merge",
          {.width = 64, .height = merge_tgs}, {.width = 64},
          {draft_attn_partial_out, draft_attn_partial_lse, get("attention")});
      e.dynamic(mg, 3, words({body_w, config.query_heads, eff_splits, 0}), 0);
      return;
    }
    const U64 attn_tg_w =
        (config.sliding_window > 64U &&
         (config.head_dim == 128U || config.head_dim == 256U))
            ? 256ULL
            : 32ULL;
    auto &a = e.emit(
        "dflash_forward", "omlx_m5_draft_attention",
        {.width = attn_tg_w, .height = U64(body_w) * config.query_heads},
        {.width = attn_tg_w},
        {q_ref, nk_ref, nv_ref, ck_ref, cv_ref, get("attention")});
    e.dynamic(a, 6,
              words({body_w, 0, config.query_heads, config.key_value_heads,
                     config.head_dim, config.sliding_window, ring_cap,
                     q_stride_arg, nk_stride_arg, config.is_causal ? 1U : 0U}),
              0, 1);
  }
  U64 encode_context_body(Encoder &e, U32 capacity, bool skip_gather = false) {
    e.begin_stage("draft_context_projection");
    const U32 feature_width = h * U32(config.target_layer_ids.size());
    if (!is_supported_dflash_linear_format(weight("fc.weight").format))
      throw std::invalid_argument(
          "DFlash incremental FC weight format unsupported");
    U64 gather_offset = 0;
    if (!skip_gather) {
      if ((feature_width & 7u) == 0u) {
        const U32 vec_width = feature_width >> 3u;
        const U32 grid_x = ((vec_width + 127u) / 128u) * 128u;
        auto &gather =
            e.emit("dflash_forward", "omlx_m5_draft_context_gather_vec8",
                   {.width = grid_x, .height = capacity}, {.width = 128},
                   {features, get("context_input")});
        gather_offset = e.dynamic(
            gather, 2, words({capacity, feature_width, 0, feature_ring_rows}), 0,
            2);
      } else {
        auto &gather = e.emit("dflash_forward", "omlx_m5_draft_context_gather",
                              {.width = U64(capacity) * feature_width},
                              {.width = 128}, {features, get("context_input")});
        gather_offset = e.dynamic(
            gather, 2, words({capacity, feature_width, 0, feature_ring_rows}), 0,
            2);
      }
    }
    const Ref eff_ctx_sums = ctx_sums.buffer ? ctx_sums : get("sums");
    linear_with_sums(e, "fc.weight", get("context_input"), get("context_raw"),
                     h, feature_width, eff_ctx_sums);
    norm(e, "hidden_norm.weight", get("context_raw"), get("context_norm"));
    const U32 ctx_buf_rows = std::min(max_context, 1024U);
    const U64 ctx_kv_slice_bytes = mul(mul(ctx_buf_rows, kv), 2ULL);
    const Ref ctx_kv = get("context_kv");
    const Ref ctx_k_fallback{ctx_kv.buffer, ctx_kv.offset, ctx_kv_slice_bytes};
    const Ref ctx_v_fallback{ctx_kv.buffer, ctx_kv.offset + ctx_kv_slice_bytes,
                             ctx_kv_slice_bytes};
    const U32 ring_cap = std::min(max_context, config.sliding_window);
    bool can_fuse_5layer_kv =
        config.layer_count == 5u &&
        U64(capacity) * 5ULL <= U64(ctx_buf_rows) && dflash_qkv_cache &&
        dflash_qkv_cache->all_kv().buffer != nullptr;
    if (can_fuse_5layer_kv) {
      for (U32 layer = 0; layer < 5u; ++layer) {
        const auto prefix = "layers." + std::to_string(layer) + ".";
        const auto kw = weight(prefix + "self_attn.k_proj.weight");
        const auto vw = weight(prefix + "self_attn.v_proj.weight");
        if ((mxfp4_nax_active() && (mxfp4_nax_cache->find(kw.object_id) ||
                                    mxfp4_nax_cache->find(vw.object_id))) ||
            (affine_nax_draft_active() &&
             (affine_nax_draft_cache->find(kw.object_id) ||
              affine_nax_draft_cache->find(vw.object_id)))) {
          can_fuse_5layer_kv = false;
          break;
        }
      }
    }
    const TiledAffineWeight *affine_all_kv_tw = nullptr;
    if (config.layer_count == 5u &&
        U64(capacity) * 5ULL <= U64(ctx_buf_rows) &&
        affine_nax_draft_active()) {
      if (const auto *tw =
              affine_nax_draft_cache->find(kDFlashConcat5LayerKvId);
          tw != nullptr &&
          (tw->bits == 8u ||
           (is_mivfp4_bits(tw->bits) && !dflash_mivfp4_5l_kv_disabled())) &&
          tw->bn == 16u && tw->n == 10u * kv && tw->k == h) {
        affine_all_kv_tw = tw;
      }
    }
    if (can_fuse_5layer_kv || affine_all_kv_tw != nullptr) {
      const auto kw0 = weight("layers.0.self_attn.k_proj.weight");
      const auto vw0 = weight("layers.0.self_attn.v_proj.weight");
      const auto kw1 = weight("layers.1.self_attn.k_proj.weight");
      const auto vw1 = weight("layers.1.self_attn.v_proj.weight");
      const auto kw2 = weight("layers.2.self_attn.k_proj.weight");
      const auto vw2 = weight("layers.2.self_attn.v_proj.weight");
      const auto kw3 = weight("layers.3.self_attn.k_proj.weight");
      const auto vw3 = weight("layers.3.self_attn.v_proj.weight");
      const auto kw4 = weight("layers.4.self_attn.k_proj.weight");
      const auto vw4 = weight("layers.4.self_attn.v_proj.weight");
      if (can_fuse_5layer_kv) {
        emit_bf16_nax_fused(
            e, dflash_qkv_cache->all_kv(),
            {{kw0, kv}, {vw0, kv}, {kw1, kv}, {vw1, kv}, {kw2, kv},
             {vw2, kv}, {kw3, kv}, {vw3, kv}, {kw4, kv}, {vw4, kv}},
            get("context_norm"), ctx_kv, 10u * kv, h);
      } else {
        linear_affine_nax(e, *affine_all_kv_tw, get("context_norm"),
                          affine_nax_xs, ctx_kv, std::nullopt, gpu_cores);
        const std::string grp =
            affine_nax_group(e, *affine_all_kv_tw, std::nullopt, gpu_cores);
        for (const auto &pw :
             std::array<MaterializedWeightView, 10>{kw0, vw0, kw1, vw1, kw2,
                                                    vw2, kw3, vw3, kw4, vw4}) {
          e.record_weight(pw, kv, h, "affine_nax_m5_v1", "affine_nax_m5_v1", {},
                          "linear_row_exact_portable_v1", grp, true);
        }
      }
      auto &rope_append5 = e.emit(
          "dflash_forward", "omlx_m5_draft_context_rope_cache_append_5layer",
          {.width = 32, .height = U64(capacity) * 5ULL * config.key_value_heads},
          {.width = 32},
          {ctx_kv,
           data("layers.0.self_attn.k_norm.weight"),
           data("layers.1.self_attn.k_norm.weight"),
           data("layers.2.self_attn.k_norm.weight"),
           data("layers.3.self_attn.k_norm.weight"),
           data("layers.4.self_attn.k_norm.weight"),
           get("cache_key.0"),
           get("cache_value.0"),
           get("cache_key.1"),
           get("cache_value.1"),
           get("cache_key.2"),
           get("cache_value.2"),
           get("cache_key.3"),
           get("cache_value.3"),
           get("cache_key.4"),
           get("cache_value.4"),
           get("rope_exact_table")});
      e.dynamic(rope_append5, 17,
                words({capacity, config.key_value_heads, config.head_dim, 0,
                       ring_cap, word(config.epsilon), word(config.rope_theta),
                       0}),
                0, 3);
      return skip_gather ? 0ULL : (gather_offset + 12ULL);
    }
    for (U32 layer = 0; layer < config.layer_count; ++layer) {
      const auto prefix = "layers." + std::to_string(layer) + ".";
      const auto kw = weight(prefix + "self_attn.k_proj.weight");
      const auto vw = weight(prefix + "self_attn.v_proj.weight");
      if (!is_supported_dflash_linear_format(kw.format) ||
          !is_supported_dflash_linear_format(vw.format))
        throw std::invalid_argument(
            "DFlash incremental KV weight format unsupported");
      const std::array<MaterializedWeightView, 2> kv_parts{kw, vw};
      const std::array<U32, 2> kv_ns{kv, kv};
      bool did_fused_kv = false;
      if (const auto *qkv_entry =
              (dflash_qkv_cache ? dflash_qkv_cache->find(layer) : nullptr);
          qkv_entry && (!mxfp4_nax_active() ||
                        (!mxfp4_nax_cache->find(kw.object_id) &&
                         !mxfp4_nax_cache->find(vw.object_id))) &&
          (!affine_nax_draft_active() ||
           (!affine_nax_draft_cache->find(kw.object_id) &&
            !affine_nax_draft_cache->find(vw.object_id)))) {
        emit_bf16_nax_fused(e, qkv_entry->kv_data, {{kw, kv}, {vw, kv}},
                            get("context_norm"), ctx_kv, 2u * kv, h);
        did_fused_kv = true;
      } else if (try_mivfp4_zram_concat(e, kv_parts, kv_ns,
                                        get("context_norm"), ctx_kv, h)) {
        did_fused_kv = true;
      }
      if (did_fused_kv) {
        auto &rope_append = e.emit(
            "dflash_forward", "omlx_m5_draft_context_rope_cache_append",
            {.width = 32, .height = U64(capacity) * config.key_value_heads},
            {.width = 32},
            {ctx_kv, data(prefix + "self_attn.k_norm.weight"),
             get("cache_key." + std::to_string(layer)),
             get("cache_value." + std::to_string(layer)),
             get("rope_exact_table")});
        e.dynamic(rope_append, 5,
                  words({capacity, config.key_value_heads, config.head_dim, 0,
                         ring_cap, word(config.epsilon),
                         word(config.rope_theta), 0}),
                  0, 3);
      } else {
        linear_with_sums(e, prefix + "self_attn.k_proj.weight",
                         get("context_norm"), ctx_k_fallback, kv, h,
                         eff_ctx_sums);
        linear_with_sums(e, prefix + "self_attn.v_proj.weight",
                         get("context_norm"), ctx_v_fallback, kv, h,
                         eff_ctx_sums);
        rope(e, ctx_k_fallback, prefix + "self_attn.k_norm.weight",
             config.key_value_heads);
        auto &append = e.emit("dflash_forward", "omlx_m5_draft_cache_append",
                              {.width = U64(capacity) * kv}, {.width = 128},
                              {ctx_k_fallback, ctx_v_fallback,
                               get("cache_key." + std::to_string(layer)),
                               get("cache_value." + std::to_string(layer))});
        e.dynamic(append, 4, words({capacity, kv, 0, ring_cap}), 0, 2);
      }
    }
    return skip_gather ? 0ULL : (gather_offset + 12ULL);
  }
  void encode_backbone_trunk(Encoder &e) {
    const U32 body_w = e.profile.capacity;
    e.begin_stage("draft_backbone");
    if (spinquant_r1_cache) {
      embedding_lookup(e, embedding, get("tokens"), get("spinquant_tmp"),
                       get("zero"), config.vocabulary_size, h);
      linear_spinquant_r1(e, spinquant_r1_cache->emb_unrot_w,
                          spinquant_r1_cache->emb_unrot_tw,
                          get("spinquant_tmp"), get("hidden"), h, h,
                          get("sums"));
    } else {
      embedding_lookup(e, embedding, get("tokens"), get("hidden"), get("zero"),
                       config.vocabulary_size, h);
    }
    if (config.layer_count > 0) {
      norm(e, "layers.0.input_layernorm.weight", get("hidden"), get("norm"));
    } else {
      norm(e, "norm.weight", get("hidden"), get("norm"));
    }
    const Ref qkv_buf = get("qkv");
    const U64 q_slice_bytes = mul(U64(body_w), mul(q, 2ULL));
    const U64 kv_slice_bytes = mul(U64(body_w), mul(kv, 2ULL));
    const Ref q_fallback{qkv_buf.buffer, qkv_buf.offset, q_slice_bytes};
    const Ref nk_fallback{qkv_buf.buffer, qkv_buf.offset + q_slice_bytes,
                          kv_slice_bytes};
    const Ref nv_fallback{qkv_buf.buffer,
                          qkv_buf.offset + q_slice_bytes + kv_slice_bytes,
                          kv_slice_bytes};
    for (U32 layer = 0; layer < config.layer_count; ++layer) {
      const auto p = "layers." + std::to_string(layer) + ".";
      linear(e, p + "attention_conv.kernel_projection.weight", get("norm"),
             get("dynamic"), 4 * h / config.conv_group_size, h);
      conv(e, p + "attention_conv", get("norm"), get("prepared"), 0);
      const auto qw_v = weight(p + "self_attn.q_proj.weight");
      const auto kw_v = weight(p + "self_attn.k_proj.weight");
      const auto vw_v = weight(p + "self_attn.v_proj.weight");
      const U32 qkv_stride = q + 2u * kv;
      const std::array<MaterializedWeightView, 3> qkv_parts{qw_v, kw_v, vw_v};
      const std::array<U32, 3> qkv_ns{q, kv, kv};
      bool did_fused_qkv = false;
      if (const auto *qkv_entry =
              (dflash_qkv_cache ? dflash_qkv_cache->find(layer) : nullptr);
          qkv_entry && (!mxfp4_nax_active() ||
                        (!mxfp4_nax_cache->find(qw_v.object_id) &&
                         !mxfp4_nax_cache->find(kw_v.object_id) &&
                         !mxfp4_nax_cache->find(vw_v.object_id))) &&
          (!affine_nax_draft_active() ||
           (!affine_nax_draft_cache->find(qw_v.object_id) &&
            !affine_nax_draft_cache->find(kw_v.object_id) &&
            !affine_nax_draft_cache->find(vw_v.object_id)))) {
        emit_bf16_nax_fused(e, qkv_entry->qkv_data,
                            {{qw_v, q}, {kw_v, kv}, {vw_v, kv}},
                            get("prepared"), qkv_buf, qkv_stride, h);
        did_fused_qkv = true;
      } else if (try_mivfp4_zram_concat(e, qkv_parts, qkv_ns, get("prepared"),
                                        qkv_buf, h)) {
        did_fused_qkv = true;
      } else if (try_q8_concat_qkv(e, layer, qw_v, kw_v, vw_v, get("prepared"),
                                   qkv_buf)) {
        did_fused_qkv = true;
      }
      if (did_fused_qkv) {
        const U64 total_qk_heads =
            U64(body_w) * (config.query_heads + config.key_value_heads);
        const U64 qk_rope_tgs = (total_qk_heads + 3ULL) / 4ULL;
        auto &qk_rope = e.emit(
            "dflash_forward", "omlx_m5_draft_qk_rope_strided",
            {.width = 128, .height = qk_rope_tgs}, {.width = 128},
            {qkv_buf, data(p + "self_attn.q_norm.weight"),
             data(p + "self_attn.k_norm.weight"), get("rope_exact_table")});
        e.dynamic(qk_rope, 4,
                  words({body_w, config.query_heads, config.key_value_heads,
                         config.head_dim, qkv_stride, 0, word(config.epsilon),
                         word(config.rope_theta)}),
                  0, 5);
        const Ref nk_strided = sub(qkv_buf, mul(q, 2ULL));
        const Ref nv_strided = sub(qkv_buf, mul(q + kv, 2ULL));
        emit_draft_backbone_attention(e, layer, qkv_buf, nk_strided, nv_strided,
                                      qkv_stride, qkv_stride);
      } else {
        linear(e, p + "self_attn.q_proj.weight", get("prepared"), q_fallback, q,
               h);
        linear(e, p + "self_attn.k_proj.weight", get("prepared"), nk_fallback,
               kv, h);
        linear(e, p + "self_attn.v_proj.weight", get("prepared"), nv_fallback,
               kv, h);
        rope(e, q_fallback, p + "self_attn.q_norm.weight", config.query_heads);
        rope(e, nk_fallback, p + "self_attn.k_norm.weight",
             config.key_value_heads);
        emit_draft_backbone_attention(e, layer, q_fallback, nk_fallback,
                                      nv_fallback, q, kv);
      }
      linear(e, p + "self_attn.o_proj.weight", get("attention"),
             get("projected"), h, q);
      conv_add_norm(e, p + "attention_conv",
                    p + "post_attention_layernorm.weight", get("projected"),
                    get("hidden"), get("norm"));
      linear(e, p + "mlp_conv.kernel_projection.weight", get("norm"),
             get("dynamic"), 4 * h / config.conv_group_size, h);
      conv(e, p + "mlp_conv", get("norm"), get("prepared"), 0);
      const auto gw_v = weight(p + "mlp.gate_proj.weight");
      const auto uw_v = weight(p + "mlp.up_proj.weight");
      const auto dw_v = weight(p + "mlp.down_proj.weight");
      bool did_fused_mlp = false;
      if (linear_policy == LinearNumericPolicy::RowExactPortableV1 &&
          mxfp4_nax_active()) {
        const auto *gw = mxfp4_nax_cache->find(gw_v.object_id);
        const auto *uw = mxfp4_nax_cache->find(uw_v.object_id);
        const auto *dw = mxfp4_nax_cache->find(dw_v.object_id);
        if (gw && uw && dw && gw->bn == 16u && uw->bn == 16u &&
            gw->n == config.intermediate_size && gw->k == h &&
            uw->n == config.intermediate_size && uw->k == h &&
            gw->split_k == uw->split_k && dw->n == h &&
            dw->k == config.intermediate_size) {
          ensure_f16_cast(e, get("prepared"), f16_scratch, f16_row_scale, h);
          linear_mxfp4_nax_swiglu_direct_f16(e, *gw, *uw, f16_scratch,
                                             f16_row_scale, f16_mid, true);
          const std::string grp = "mxfp4.nax.f16_bk128.n16.sk" +
                                  std::to_string(gw->split_k) + ".v1";
          e.record_weight(gw_v, config.intermediate_size, h, "mxfp4_nax_m5_v1",
                          "mxfp4_nax_m5_v1", {},
                          "linear_row_exact_portable_v1", grp, true);
          e.record_weight(uw_v, config.intermediate_size, h, "mxfp4_nax_m5_v1",
                          "mxfp4_nax_m5_v1", {},
                          "linear_row_exact_portable_v1", grp, true);
          linear_mxfp4_nax_direct_f16(e, *dw, f16_mid, f16_ones_scale,
                                      get("projected"));
          e.record_weight(dw_v, h, config.intermediate_size, "mxfp4_nax_m5_v1",
                          "mxfp4_nax_m5_v1", {}, "linear_row_exact_portable_v1",
                          "mxfp4.nax.f16_bk128.n" + std::to_string(dw->bn) +
                              ".sk" + std::to_string(dw->split_k) + ".v1",
                          true);
          did_fused_mlp = true;
        }
      }
      if (!did_fused_mlp &&
          try_affine_nax_swiglu_mlp(e, p, get("prepared"), get("product"),
                                    get("projected"), get("sums"))) {
        did_fused_mlp = true;
      }
      if (!did_fused_mlp && bf16_nax_enabled &&
          bf16_nax_weight_eligible(gw_v, config.intermediate_size, h) &&
          bf16_nax_weight_eligible(uw_v, config.intermediate_size, h)) {
        emit_dflash_bf16_nax_swiglu(e, gw_v, uw_v, get("prepared"),
                                    get("product"), config.intermediate_size,
                                    h);
        linear(e, p + "mlp.down_proj.weight", get("product"), get("projected"),
               h, config.intermediate_size);
        did_fused_mlp = true;
      }
      if (!did_fused_mlp) {
        linear(e, p + "mlp.gate_proj.weight", get("prepared"), get("gate"),
               config.intermediate_size, h);
        linear(e, p + "mlp.up_proj.weight", get("prepared"), get("up"),
               config.intermediate_size, h);
        auto &activation = e.emit(
            "mlp", "omlx_m5_swiglu_a16",
            {.width = 32, .height = U64(body_w) * config.intermediate_size / 32},
            {.width = 32}, {get("gate"), get("up"), get("product")});
        e.dynamic(activation, 3,
                  words({body_w, config.intermediate_size,
                         config.intermediate_size / 32, 0}),
                  0);
        linear(e, p + "mlp.down_proj.weight", get("product"), get("projected"),
               h, config.intermediate_size);
      }
      const std::string next_norm_name =
          (layer + 1 < config.layer_count)
              ? ("layers." + std::to_string(layer + 1) +
                 ".input_layernorm.weight")
              : std::string("norm.weight");
      conv_add_norm(e, p + "mlp_conv", next_norm_name, get("projected"),
                    get("hidden"), get("norm"));
    }
  }
  U64 encode_backbone_head(Encoder &e, bool gpu_selector,
                           bool skip_selector_finish = false,
                           DFlashVocabTier vocab_tier = DFlashVocabTier::Full) {
    const U32 body_w = e.profile.capacity;
    Ref head_in = get("norm");
    if (spinquant_r1_cache) {
      linear_spinquant_r1(e, spinquant_r1_cache->head_rot_w,
                          spinquant_r1_cache->head_rot_tw, get("norm"),
                          get("spinquant_tmp"), h, h, get("sums"));
      head_in = get("spinquant_tmp");
    }
    bool did_nax_head = false;
    bool did_narrow_head = false;
    bool did_fused_softcap = false;
    const bool want_fused_sc =
        (config.output_multiplier != 1.0F ||
         config.final_logit_softcapping > 0.0F) &&
        !muse15_s4_draft_opt_disabled();
    const bool want_narrow =
        gpu_selector &&
        (!skip_selector_finish || is_q4_35b_dflash_cfg(config) ||
         is_muse15_dflash_cfg(config)) &&
        narrow_vocab_eligible && vocab_tier != DFlashVocabTier::Full;
    const auto vspan =
        want_narrow ? resolve_dflash_vocab_span(vocab_tier, config.vocabulary_size)
                    : DFlashVocabSpan{config.vocabulary_size,
                                      config.vocabulary_size, 0U,
                                      config.vocabulary_size};
    if (want_narrow && vspan.tail_n > 0U) {
      if (const auto *tw = affine_nax_head_cache->find(head.object_id);
          tw && tw->n == config.vocabulary_size && tw->k == h) {
        bool ok_narrow = false;
        if (want_fused_sc) {
          ok_narrow = linear_affine_nax_twospan_softcap(
              e, *tw, head_in, get("logits"), vspan.prefix_n, vspan.tail_start,
              vspan.tail_n, config.output_multiplier,
              config.final_logit_softcapping);
          if (ok_narrow) {
            did_fused_softcap = true;
          }
        }
        if (!ok_narrow) {
          ok_narrow = linear_affine_nax_twospan(
              e, *tw, head_in, affine_nax_xs, get("logits"), vspan.prefix_n,
              vspan.tail_start, vspan.tail_n, std::nullopt, gpu_cores);
        }
        if (ok_narrow) {
          e.record_weight(head, vspan.active_vocab, h, "affine_nax_m5_v1",
                          "affine_nax_m5_v1", {}, "linear_row_exact_portable_v1",
                          affine_nax_group(e, *tw, std::nullopt, gpu_cores),
                          true);
          did_nax_head = true;
          did_narrow_head = true;
        }
      }
    }
    if (!did_nax_head &&
        linear_policy == LinearNumericPolicy::RowExactPortableV1 &&
        mxfp4_nax_active()) {
      if (const auto *tw = mxfp4_nax_cache->find(head.object_id);
          tw && tw->n == config.vocabulary_size && tw->k == h) {
        linear_mxfp4_nax(e, *tw, head_in, get("logits"), f16_scratch,
                         f16_row_scale);
        e.record_weight(
            head, config.vocabulary_size, h, "mxfp4_nax_m5_v1",
            "mxfp4_nax_m5_v1", {}, "linear_row_exact_portable_v1",
            "mxfp4.nax.f16_bk128.n" + std::to_string(tw->bn) + ".sk" +
                std::to_string(tw->split_k) + ".v1",
            true);
        did_nax_head = true;
      }
    }
    if (!did_nax_head &&
        (linear_policy == LinearNumericPolicy::RowExactPortableV1 ||
         is_oq_nax_pretiled_layout(head.layout)) &&
        affine_nax_head_cache && affine_nax_head_cache->active()) {
      if (const auto *tw = affine_nax_head_cache->find(head.object_id);
          tw && tw->n == config.vocabulary_size && tw->k == h) {
        if (want_fused_sc && linear_affine_nax_q4_zram_n32_softcap(
                                 e, *tw, head_in, get("logits"),
                                 config.output_multiplier,
                                 config.final_logit_softcapping)) {
          did_fused_softcap = true;
        } else {
          linear_affine_nax(e, *tw, head_in, affine_nax_xs, get("logits"),
                            std::nullopt, gpu_cores);
        }
        e.record_weight(
            head, config.vocabulary_size, h, "affine_nax_m5_v1",
            "affine_nax_m5_v1", {}, "linear_row_exact_portable_v1",
            affine_nax_group(e, *tw, std::nullopt, gpu_cores),
            true);
        did_nax_head = true;
      }
    }
    if (!did_nax_head && bf16_nax_enabled && !head.has_fwht64() &&
        bf16_nax_weight_eligible(head, config.vocabulary_size, h)) {
      linear_bf16_nax(e, head, head_in, get("logits"), config.vocabulary_size,
                      h, std::nullopt, gpu_cores);
      did_nax_head = true;
    }
    if (!did_nax_head) {
      const auto head_route = resolve_linear_route(
          head, config.vocabulary_size, h, e.profile.capacity,
          context.capabilities().device, {}, linear_policy);
      detail::forward::linear(e, head, head_in, get("logits"),
                              config.vocabulary_size, h, get("sums"),
                              get("zero"), head_route.route);
      e.record_weight(head, config.vocabulary_size, h, head_route.route.family,
                      head_route.source, head_route.fallback_reason,
                      head_route.route.numeric_contract_id,
                      head_route.route.row_exact_group,
                      head_route.route.row_exact);
    }
    if (!did_fused_softcap && (config.output_multiplier != 1.0F ||
                               config.final_logit_softcapping > 0.0F)) {
      auto &sc = e.emit("dflash_forward",
                        "omlx_m5_dflash_logit_scale_softcap_inplace",
                        {.width = vspan.active_vocab, .height = body_w},
                        {.width = 256, .height = 1}, {get("logits")});
      e.dynamic(sc, 1,
                words({vspan.active_vocab, body_w,
                       word(config.output_multiplier),
                       word(config.final_logit_softcapping)}));
    }
    if (!gpu_selector)
      return 0;
    const U32 blocks =
        (U64(config.vocabulary_size) + selector_chunk - 1) / selector_chunk;
    const U32 groups = (U64(blocks) + 31) / 32;
    const SelectorParams selector_params{.vocab = config.vocabulary_size,
                                         .hidden = h,
                                         .rank = config.selector_rank,
                                         .top_k = config.selector_top_k,
                                         .blocks = blocks,
                                         .groups = groups,
                                         .width = body_w};
    const auto bytes = std::as_bytes(std::span(&selector_params, 1));
    const std::vector<std::byte> params(bytes.begin(), bytes.end());
    // Emit selector_projection immediately after lm_head: it reads `norm`
    // (not `logits`), overlapping concurrently behind lm_head with 0 barrier!
    e.begin_stage("selector_projection");
    const auto proj_w = weight("candidate_selector.hidden_projection.weight");
    if (selector_nax_f32_enabled && proj_w.format == "direct_bf16_v1" &&
        proj_w.row_count == config.selector_rank && proj_w.in_features == h &&
        (proj_w.padded_k == 0u || proj_w.padded_k == h)) {
      const U32 bk = (h % 128u) == 0u ? 128u : 64u;
      const U32 padded_n = ((config.selector_rank + 15u) / 16u) * 16u;
      const std::string fn = bk == 128u
                                 ? "omlx_m5_bf16_nax_f32_bk128_n16_sk4"
                                 : "omlx_m5_bf16_nax_f32_bk64_n16_sk4";
      auto &project = e.emit(
          "attention_nax_prefill", fn,
          {.width = U64(padded_n / 16u) * 128u,
           .height = U64((body_w + 7u) / 8u)},
          {.width = 128u},
          {get("norm"), plane(proj_w, "data"), get("selector_projected")});
      e.dynamic(project, 3, words({config.selector_rank, h, body_w, body_w}), 3u);
    } else {
      auto &project = e.emit(
          "dflash_forward", "omlx_m5_selector_project_hidden",
          {.width = 32, .height = config.selector_rank}, {.width = 32},
          {get("norm"), data("candidate_selector.hidden_projection.weight"),
           get("selector_projected")});
      e.dynamic(project, 3, params);
    }
    e.begin_stage("selector_topk_chunks");
    if (did_narrow_head) {
      const SelectorTwoSpanParamsHost two_span_params{
          .active_vocab = vspan.active_vocab,
          .prefix_n = vspan.prefix_n,
          .tail_start = vspan.tail_start,
          .pad = 0u};
      const auto two_span_bytes = pod_bytes(two_span_params);
      auto &stage1 = e.emit(
          "dflash_forward", "omlx_m5_selector_topk16_stage1_twospan",
          {.width = selector_stage1_chunks * 256u, .height = U64(body_w - 1u)},
          {.width = 256u},
          {get("logits"), get("selector_partial_ids"),
           get("selector_partial_scores")});
      e.profile.sampling_offset = e.dynamic(stage1, 3, params);
      e.dynamic(stage1, 4, two_span_bytes);
      e.begin_stage("selector_topk_merge");
      auto &stage2 = e.emit(
          "dflash_forward", "omlx_m5_selector_topk16_stage2_twospan",
          {.width = selector_stage1_chunks, .height = U64(body_w - 1u)},
          {.width = selector_stage1_chunks},
          {get("selector_partial_ids"), get("selector_partial_scores"),
           get("selector_ids"), get("selector_scores")});
      e.dynamic(stage2, 4, params);
      e.dynamic(stage2, 5, two_span_bytes);
    } else {
      auto &stage1 = e.emit(
          "dflash_forward", "omlx_m5_selector_topk16_stage1",
          {.width = selector_stage1_chunks * 256u, .height = U64(body_w - 1u)},
          {.width = 256u},
          {get("logits"), get("selector_partial_ids"),
           get("selector_partial_scores")});
      e.profile.sampling_offset = e.dynamic(stage1, 3, params);
      e.begin_stage("selector_topk_merge");
      auto &stage2 = e.emit(
          "dflash_forward", "omlx_m5_selector_topk16_stage2",
          {.width = selector_stage1_chunks, .height = U64(body_w - 1u)},
          {.width = selector_stage1_chunks},
          {get("selector_partial_ids"), get("selector_partial_scores"),
           get("selector_ids"), get("selector_scores")});
      e.dynamic(stage2, 4, params);
    }
    if (skip_selector_finish)
      return 0;
    e.begin_stage("selector_finish");
    const U64 sel_finish_tptg =
        std::clamp<U64>(U64((config.selector_top_k + 3u) & ~3u) * 32ULL, 256ULL,
                        1024ULL);
    auto &select = e.emit(
        "dflash_forward",
        sampling_contract == SamplingContract::PositionCoupledV1
            ? "omlx_m5_selector_finish_position"
            : "omlx_m5_selector_finish",
        {.width = sel_finish_tptg}, {.width = sel_finish_tptg},
        {get("selector_ids"), get("selector_scores"), get("selector_projected"),
         data("candidate_selector.predecessor_codebook"),
         data("candidate_selector.successor_codebook"), get("selector_tokens"),
         get("selector_probabilities"), get("selector_fallback")});
    e.dynamic(select, 8, params);
    U64 keyed_off = 0;
    if (sampling_contract == SamplingContract::PositionCoupledV1)
      keyed_off = e.dynamic(select, 9,
                            std::vector<std::byte>(sizeof(SelectorPositionKey)));
    return keyed_off;
  }
  U64 encode_backbone_body(Encoder &e, bool gpu_selector,
                           bool skip_selector_finish = false,
                           DFlashVocabTier vocab_tier = DFlashVocabTier::Full) {
    encode_backbone_trunk(e);
    return encode_backbone_head(e, gpu_selector, skip_selector_finish,
                                vocab_tier);
  }
  Profile compile_tree_draft(U32 draft_w,
                             DFlashVocabTier vocab_tier = DFlashVocabTier::Full) {
    Encoder e(
        context, directory, draft_w,
        std::string("dflash.tree.gpu") +
            (draft_w != max_w ? (".tw" + std::to_string(draft_w)) : std::string{}) +
            (sampling_contract == SamplingContract::PositionCoupledV1
                 ? ".position-coupled-v1"
                 : "") +
            (linear_policy == LinearNumericPolicy::RowExactPortableV1
                 ? ".linear-row-exact-v1"
                 : "") +
            std::string(vocab_tier_plan_suffix(vocab_tier)) +
            plan_key_suffix());
    (void)encode_backbone_body(e, /*gpu_selector=*/true,
                               /*skip_selector_finish=*/true, vocab_tier);
    return e.finish();
  }
  FusedProfile compile_fused_tree_draft(
      U32 ctx_capacity, U32 draft_w,
      DFlashVocabTier vocab_tier = DFlashVocabTier::Full) {
    Encoder e(
        context, directory, ctx_capacity,
        std::string("dflash.tree.fused.gpu.ctx") +
            std::to_string(ctx_capacity) +
            (draft_w != max_w ? (".tw" + std::to_string(draft_w)) : std::string{}) +
            (sampling_contract == SamplingContract::PositionCoupledV1
                 ? ".position-coupled-v1"
                 : "") +
            (linear_policy == LinearNumericPolicy::RowExactPortableV1
                 ? ".linear-row-exact-v1"
                 : "") +
            std::string(vocab_tier_plan_suffix(vocab_tier)) +
            plan_key_suffix());
    const U64 gather_ring_off = encode_context_body(e, ctx_capacity);
    const std::size_t ctx_patches = e.profile.patches.size();
    e.clear_dynamic_parameter_cache();
    e.profile.capacity = draft_w;
    (void)encode_backbone_body(e, /*gpu_selector=*/true,
                               /*skip_selector_finish=*/true, vocab_tier);
    return {.profile = e.finish(),
            .context_capacity = ctx_capacity,
            .context_patch_count = ctx_patches,
            .gather_ring_offset = gather_ring_off,
            .keyed_sampling_offset = 0ULL};
  }
  Profile compile(bool gpu_selector, U64 &out_keyed_offset,
                  DFlashVocabTier vocab_tier = DFlashVocabTier::Full) {
    Encoder e(
        context, directory, max_w,
        std::string(gpu_selector ? "dflash.forward.gpu"
                                 : "dflash.forward.cpu") +
            (sampling_contract == SamplingContract::PositionCoupledV1
                 ? ".position-coupled-v1"
                 : "") +
            (linear_policy == LinearNumericPolicy::RowExactPortableV1
                 ? ".linear-row-exact-v1"
                 : "") +
            (gpu_selector ? std::string(vocab_tier_plan_suffix(vocab_tier))
                          : std::string{}) +
            plan_key_suffix());
    out_keyed_offset =
        encode_backbone_body(e, gpu_selector, false, vocab_tier);
    return e.finish();
  }
  ContextProfile compile_context(U32 capacity) {
    Encoder e(
        context, directory, capacity,
        std::string("dflash.context") +
            (sampling_contract == SamplingContract::PositionCoupledV1
                 ? ".position-coupled-v1"
                 : "") +
            (linear_policy == LinearNumericPolicy::RowExactPortableV1
                 ? ".linear-row-exact-v1"
                 : "") +
            plan_key_suffix());
    const U64 gather_ring_off = encode_context_body(e, capacity);
    return {.profile = e.finish(), .gather_ring_offset = gather_ring_off};
  }
  FusedProfile compile_fused(U32 ctx_capacity, bool gpu_selector,
                             DFlashVocabTier vocab_tier = DFlashVocabTier::Full) {
    Encoder e(
        context, directory, ctx_capacity,
        std::string(gpu_selector ? "dflash.fused.gpu" : "dflash.fused.cpu") +
            ".ctx" + std::to_string(ctx_capacity) +
            (sampling_contract == SamplingContract::PositionCoupledV1
                 ? ".position-coupled-v1"
                 : "") +
            (linear_policy == LinearNumericPolicy::RowExactPortableV1
                 ? ".linear-row-exact-v1"
                 : "") +
            (gpu_selector ? std::string(vocab_tier_plan_suffix(vocab_tier))
                          : std::string{}) +
            plan_key_suffix());
    const U64 gather_ring_off = encode_context_body(e, ctx_capacity);
    const std::size_t ctx_patches = e.profile.patches.size();
    e.clear_dynamic_parameter_cache();
    e.profile.capacity = max_w;
    const U64 keyed_off =
        encode_backbone_body(e, gpu_selector, false, vocab_tier);
    return {.profile = e.finish(),
            .context_capacity = ctx_capacity,
            .context_patch_count = ctx_patches,
            .gather_ring_offset = gather_ring_off,
            .keyed_sampling_offset = keyed_off};
  }
  std::pair<MetalSubmission, U32> update_context(U32 count, U32 abs_position,
                                                 U32 local_position,
                                                 bool use_icb) {
    auto found = std::find_if(context_profiles.begin(), context_profiles.end(),
                              [count](const ContextProfile &p) {
                                return count <= p.profile.capacity;
                              });
    if (found == context_profiles.end())
      throw std::out_of_range("DFlash context update capacity");
    auto &selected = found->profile;
    const U64 gather_base_off = found->gather_ring_offset - 12ULL;
    for (const auto &patch : selected.patches) {
      const U32 value =
          patch.position
              ? ((patch.offset == gather_base_off) ? abs_position
                                                   : local_position)
              : count * patch.multiplier;
      std::memcpy(selected.parameter_data.data() + patch.offset +
                      patch.word * 4,
                  &value, 4);
    }
    std::memcpy(selected.parameter_data.data() + found->gather_ring_offset,
                &feature_ring_rows, 4);
    selected.parameters.write("step", selected.parameter_data);
    if (use_icb && selected.icb)
      return {context.replay_icb(*selected.icb), selected.capacity};
    const std::array calls = {
        MetalCommandInvocation{.plan = &selected.plan,
                               .bindings = selected.bindings,
                               .parameters = &selected.parameters}};
    return {context.execute_batch(calls), selected.capacity};
  }
  struct PackedBatchKey {
    std::vector<const Impl *> slots;
    bool has_ctx = false;
    bool cpu_selector = false;
    DFlashVocabTier vocab_tier = DFlashVocabTier::Full;
    std::uint8_t ext1_count = 0;
    std::uint8_t ext2_count = 0;
    bool ext1_is_full_remainder = false;
    std::uint8_t slot_stride = 8;
    bool operator==(const PackedBatchKey &) const = default;
  };
  struct PackedDraftProfile {
    PackedBatchKey key;
    Profile profile;
    std::size_t ctx_patch_count = 0;
    std::vector<U64> gather_offsets;
    std::vector<U64> ctx_append_5layer_offsets;
    std::vector<std::vector<U64>> ctx_append_offsets;
    std::vector<U64> conv_offsets;
    std::vector<U64> conv_add_norm_offsets;
    std::vector<U64> qk_rope_offsets;
    std::vector<U64> rope_q_offsets;
    std::vector<U64> rope_k_offsets;
    std::vector<std::vector<U64>> attn_offsets;
    std::vector<std::vector<U64>> attn_merge_offsets;
    std::vector<U64> selector_params_offsets;
    U64 selector_keys_offset = 0;
    U64 head_gather_offset = 0;
    U64 multispan_selector_offset = 0;
    bool uses_multispan = false;
    SelectorMultiSpanParamsHost multispan_template{};
  };

  Ref pb_get(const std::string &name) const { return pb_refs.at(name); }

  void ensure_packed_workspace(U32 min_b) {
    if (pb_max_b >= min_b)
      return;
    packed_cache_.clear();
    pb_refs.clear();
    pb_buffers.clear();
    const U32 alloc_b = (min_b <= 4U) ? 4U : 8U;
    const U64 rows = U64(alloc_b) * 8ULL;
    const auto add_pb = [&](std::string name, U64 r, U64 cols, U64 elem = 2ULL) {
      const U64 bytes = std::max<U64>(16ULL, mul(mul(r, cols), elem));
      auto buf = std::make_unique<MetalBuffer>(context.make_buffer(bytes));
      buf->zero();
      pb_refs.emplace(std::move(name), Ref{buf.get(), 0, bytes});
      pb_buffers.push_back(std::move(buf));
    };
    const U64 feat_w = U64(h) * U64(config.target_layer_ids.size());
    add_pb("pb_tokens", rows, 1, 4);
    add_pb("pb_hidden", rows, h);
    if (spinquant_r1_cache) {
      add_pb("pb_spinquant_tmp", rows, h);
    }
    add_pb("pb_norm", rows, h);
    add_pb("pb_head_compact", rows, h);
    add_pb("pb_dynamic", rows, 4ULL * h / config.conv_group_size);
    add_pb("pb_prepared", rows, h);
    add_pb("pb_qkv", rows, U64(q) + 2ULL * U64(kv));
    add_pb("pb_attention", rows, q);
    add_pb("pb_projected", rows, h);
    add_pb("pb_gate", rows, config.intermediate_size);
    add_pb("pb_up", rows, config.intermediate_size);
    add_pb("pb_product", rows, config.intermediate_size);
    add_pb("pb_logits", rows, config.vocabulary_size);
    add_pb("pb_selector_partial_ids", rows * selector_stage1_chunks,
           config.selector_top_k, 4);
    add_pb("pb_selector_partial_scores", rows * selector_stage1_chunks,
           config.selector_top_k, 4);
    add_pb("pb_selector_ids", rows, config.selector_top_k, 4);
    add_pb("pb_selector_scores", rows, config.selector_top_k, 4);
    add_pb("pb_selector_projected", rows, config.selector_rank, 4);
    add_pb("pb_selector_tokens", rows, 1, 4);
    add_pb("pb_selector_probabilities", rows, config.selector_top_k, 4);
    add_pb("pb_selector_fallback", alloc_b, 1, 4);
    add_pb("pb_sums", rows,
           (std::max({U64(h), U64(q), U64(config.intermediate_size), feat_w}) +
            31ULL) /
               32ULL,
           4);
    pb_tokens_buf = const_cast<MetalBuffer *>(pb_get("pb_tokens").buffer);
    pb_sel_fallback_buf = pb_get("pb_selector_fallback").buffer;
    pb_sel_tokens_buf = pb_get("pb_selector_tokens").buffer;
    pb_sel_ids_buf = pb_get("pb_selector_ids").buffer;
    pb_sel_scores_buf = pb_get("pb_selector_scores").buffer;
    pb_sel_probs_buf = pb_get("pb_selector_probabilities").buffer;
    pb_sel_proj_buf = pb_get("pb_selector_projected").buffer;
    pb_max_b = alloc_b;
    ++pb_workspace_generation;
  }

  PackedDraftProfile compile_packed_batch(const PackedBatchKey &skey) {
    const U32 B = U32(skey.slots.size());
    const U32 slot_stride = (skey.slot_stride == 4U) ? 4U : 8U;
    const U32 slot_rows_m1 = slot_stride - 1U;
    const U32 total_rows = slot_stride * B;
    Fnv1a64 kh;
    kh.u64(B);
    kh.u64(skey.has_ctx ? 1ULL : 0ULL);
    kh.u64(skey.cpu_selector ? 1ULL : 0ULL);
    kh.u64(U64(skey.vocab_tier));
    kh.u64(U64(skey.ext1_count));
    kh.u64(U64(skey.ext2_count));
    kh.u64(skey.ext1_is_full_remainder ? 1ULL : 0ULL);
    kh.u64(U64(slot_stride));
    for (const auto *sp : skey.slots)
      kh.u64(sp->owner_id);

    const bool q4_s9_dflash_gqa8_pb_disabled = []() noexcept {
      const char *v = std::getenv("OMLX_M5_DISABLE_Q4_S9_DFLASH_GQA8_PB");
      return v != nullptr && v[0] != '\0' && std::string_view(v) != "0";
    }();
    const std::string piv_sfx =
        (skey.ext1_count > 0 && !skey.cpu_selector)
            ? (".piv" + std::to_string(skey.ext1_count) + "_" +
               std::to_string(skey.ext2_count) +
               (skey.ext1_is_full_remainder ? "f" : "m"))
            : std::string{};
    Encoder e(context, directory, total_rows,
              "dflash.packed." + kh.hex() +
                  (skey.has_ctx ? ".ctx" : ".noctx") +
                  (skey.cpu_selector ? ".cpu" : ".gpu") +
                  (sampling_contract == SamplingContract::PositionCoupledV1
                       ? ".position-coupled-v1"
                       : "") +
                  (linear_policy == LinearNumericPolicy::RowExactPortableV1
                       ? ".linear-row-exact-v1"
                       : "") +
                  (skey.cpu_selector
                       ? std::string{}
                       : std::string(vocab_tier_plan_suffix(skey.vocab_tier))) +
                  piv_sfx +
                  (slot_stride == 4U ? ".sw4" : "") +
                  (q4_s9_dflash_gqa8_pb_disabled ? ".noq4s9gqa8pb" : "") +
                  plan_key_suffix());

    PackedDraftProfile out;
    out.key = skey;
    const Ref sums_ref = pb_get("pb_sums");

    // Stage A: Packed context projection across all B slots (sum(rem_b) <= 8*B).
    if (skey.has_ctx) {
      e.begin_stage("packed_draft_context_projection");
      const U32 feature_width = h * U32(config.target_layer_ids.size());
      if (!is_supported_dflash_linear_format(weight("fc.weight").format))
        throw std::invalid_argument(
            "DFlash incremental FC weight format unsupported");
      out.gather_offsets.resize(B);
      for (U32 b = 0; b < B; ++b) {
        const auto &sp = *skey.slots[b];
        const ContextGatherOffsetHost gp{.tokens = 0U,
                                         .width = feature_width,
                                         .position = 0xFF000000U | b,
                                         .ring_rows = sp.feature_ring_rows,
                                         .dst_row_offset = 0U};
        if ((feature_width & 7u) == 0u) {
          const U32 vec_width = feature_width >> 3u;
          const U32 grid_x = ((vec_width + 127u) / 128u) * 128u;
          auto &gather = e.emit("dflash_forward",
                                "omlx_m5_draft_context_gather_vec8_offset",
                                {.width = grid_x, .height = 8U}, {.width = 128},
                                {sp.features, get("context_input")});
          out.gather_offsets[b] = e.dynamic(gather, 2, pod_bytes(gp));
        } else {
          auto &gather =
              e.emit("dflash_forward", "omlx_m5_draft_context_gather_offset",
                     {.width = U64(8U) * feature_width}, {.width = 128},
                     {sp.features, get("context_input")});
          out.gather_offsets[b] = e.dynamic(gather, 2, pod_bytes(gp));
        }
      }
      linear_with_sums(e, "fc.weight", get("context_input"), get("context_raw"),
                       h, feature_width, sums_ref);
      norm(e, "hidden_norm.weight", get("context_raw"), get("context_norm"));

      const U32 ctx_buf_rows = std::min(max_context, 1024U);
      const U64 ctx_kv_slice_bytes = mul(mul(ctx_buf_rows, kv), 2ULL);
      const Ref ctx_kv = get("context_kv");
      const Ref ctx_k_fallback{ctx_kv.buffer, ctx_kv.offset, ctx_kv_slice_bytes};
      const Ref ctx_v_fallback{ctx_kv.buffer, ctx_kv.offset + ctx_kv_slice_bytes,
                               ctx_kv_slice_bytes};
      const U32 ring_cap = std::min(max_context, config.sliding_window);
      bool can_fuse_5layer_kv =
          !dflash_packed_5l_kv_disabled() && config.layer_count == 5u &&
          U64(total_rows) * 5ULL <= U64(ctx_buf_rows) && dflash_qkv_cache &&
          dflash_qkv_cache->all_kv().buffer != nullptr;
      if (can_fuse_5layer_kv) {
        for (U32 layer = 0; layer < 5u; ++layer) {
          const auto prefix = "layers." + std::to_string(layer) + ".";
          const auto kw = weight(prefix + "self_attn.k_proj.weight");
          const auto vw = weight(prefix + "self_attn.v_proj.weight");
          if ((mxfp4_nax_active() && (mxfp4_nax_cache->find(kw.object_id) ||
                                      mxfp4_nax_cache->find(vw.object_id))) ||
              (affine_nax_draft_active() &&
               (affine_nax_draft_cache->find(kw.object_id) ||
                affine_nax_draft_cache->find(vw.object_id)))) {
            can_fuse_5layer_kv = false;
            break;
          }
        }
      }
      const TiledAffineWeight *affine_all_kv_tw = nullptr;
      if (!dflash_packed_5l_kv_disabled() && config.layer_count == 5u &&
          U64(total_rows) * 5ULL <= U64(ctx_buf_rows) &&
          affine_nax_draft_active()) {
        if (const auto *tw =
                affine_nax_draft_cache->find(kDFlashConcat5LayerKvId);
            tw != nullptr &&
            (tw->bits == 8u ||
             (is_mivfp4_bits(tw->bits) && !dflash_mivfp4_5l_kv_disabled())) &&
            tw->bn == 16u && tw->n == 10u * kv && tw->k == h) {
          affine_all_kv_tw = tw;
        }
      }
      if (can_fuse_5layer_kv || affine_all_kv_tw != nullptr) {
        const auto kw0 = weight("layers.0.self_attn.k_proj.weight");
        const auto vw0 = weight("layers.0.self_attn.v_proj.weight");
        const auto kw1 = weight("layers.1.self_attn.k_proj.weight");
        const auto vw1 = weight("layers.1.self_attn.v_proj.weight");
        const auto kw2 = weight("layers.2.self_attn.k_proj.weight");
        const auto vw2 = weight("layers.2.self_attn.v_proj.weight");
        const auto kw3 = weight("layers.3.self_attn.k_proj.weight");
        const auto vw3 = weight("layers.3.self_attn.v_proj.weight");
        const auto kw4 = weight("layers.4.self_attn.k_proj.weight");
        const auto vw4 = weight("layers.4.self_attn.v_proj.weight");
        if (can_fuse_5layer_kv) {
          emit_bf16_nax_fused(
              e, dflash_qkv_cache->all_kv(),
              {{kw0, kv}, {vw0, kv}, {kw1, kv}, {vw1, kv}, {kw2, kv},
               {vw2, kv}, {kw3, kv}, {vw3, kv}, {kw4, kv}, {vw4, kv}},
              get("context_norm"), ctx_kv, 10u * kv, h);
        } else {
          linear_affine_nax(e, *affine_all_kv_tw, get("context_norm"),
                            affine_nax_xs, ctx_kv, std::nullopt, gpu_cores);
          const std::string grp =
              affine_nax_group(e, *affine_all_kv_tw, std::nullopt, gpu_cores);
          for (const auto &pw :
               std::array<MaterializedWeightView, 10>{kw0, vw0, kw1, vw1, kw2,
                                                      vw2, kw3, vw3, kw4, vw4}) {
            e.record_weight(pw, kv, h, "affine_nax_m5_v1", "affine_nax_m5_v1",
                            {}, "linear_row_exact_portable_v1", grp, true);
          }
        }
        out.ctx_append_5layer_offsets.resize(B);
        for (U32 b = 0; b < B; ++b) {
          const auto &sp = *skey.slots[b];
          const ContextRopeAppendOffsetHost ap{
              .tokens = 0U,
              .kv_heads = config.key_value_heads,
              .dim = config.head_dim,
              .position = 0xFF000000U | b,
              .capacity = ring_cap,
              .epsilon = config.epsilon,
              .theta = config.rope_theta,
              .src_row_offset = 0U};
          auto &ra = e.emit(
              "dflash_forward",
              "omlx_m5_draft_context_rope_cache_append_5layer_offset",
              {.width = 32,
               .height = U64(8U) * 5ULL * config.key_value_heads},
              {.width = 32},
              {ctx_kv,
               data("layers.0.self_attn.k_norm.weight"),
               data("layers.1.self_attn.k_norm.weight"),
               data("layers.2.self_attn.k_norm.weight"),
               data("layers.3.self_attn.k_norm.weight"),
               data("layers.4.self_attn.k_norm.weight"),
               sp.get("cache_key.0"),
               sp.get("cache_value.0"),
               sp.get("cache_key.1"),
               sp.get("cache_value.1"),
               sp.get("cache_key.2"),
               sp.get("cache_value.2"),
               sp.get("cache_key.3"),
               sp.get("cache_value.3"),
               sp.get("cache_key.4"),
               sp.get("cache_value.4"),
               get("rope_exact_table")},
              b == 0U);
          out.ctx_append_5layer_offsets[b] = e.dynamic(ra, 17, pod_bytes(ap));
        }
      } else {
        out.ctx_append_offsets.assign(config.layer_count,
                                      std::vector<U64>(B, 0));

        for (U32 layer = 0; layer < config.layer_count; ++layer) {
          const auto prefix = "layers." + std::to_string(layer) + ".";
          const auto kw = weight(prefix + "self_attn.k_proj.weight");
          const auto vw = weight(prefix + "self_attn.v_proj.weight");
          if (!is_supported_dflash_linear_format(kw.format) ||
              !is_supported_dflash_linear_format(vw.format))
            throw std::invalid_argument(
                "DFlash incremental KV weight format unsupported");
          const auto *qkv_entry =
              (dflash_qkv_cache ? dflash_qkv_cache->find(layer) : nullptr);
          const std::array<MaterializedWeightView, 2> kv_parts{kw, vw};
          const std::array<U32, 2> kv_ns{kv, kv};
          bool fused_kv = false;
          if (qkv_entry && (!mxfp4_nax_active() ||
                            (!mxfp4_nax_cache->find(kw.object_id) &&
                             !mxfp4_nax_cache->find(vw.object_id))) &&
              (!affine_nax_draft_active() ||
               (!affine_nax_draft_cache->find(kw.object_id) &&
                !affine_nax_draft_cache->find(vw.object_id)))) {
            emit_bf16_nax_fused(e, qkv_entry->kv_data, {{kw, kv}, {vw, kv}},
                                get("context_norm"), ctx_kv, 2u * kv, h);
            fused_kv = true;
          } else if (try_mivfp4_zram_concat(e, kv_parts, kv_ns,
                                            get("context_norm"), ctx_kv, h)) {
            fused_kv = true;
          } else {
            linear_with_sums(e, prefix + "self_attn.k_proj.weight",
                             get("context_norm"), ctx_k_fallback, kv, h,
                             sums_ref);
            linear_with_sums(e, prefix + "self_attn.v_proj.weight",
                             get("context_norm"), ctx_v_fallback, kv, h,
                             sums_ref);
          }
          for (U32 b = 0; b < B; ++b) {
            const auto &sp = *skey.slots[b];
            const ContextRopeAppendOffsetHost ap{
                .tokens = 0U,
                .kv_heads = config.key_value_heads,
                .dim = config.head_dim,
                .position = 0xFF000000U | (layer << 8U) | b,
                .capacity = ring_cap,
                .epsilon = config.epsilon,
                .theta = config.rope_theta,
                .src_row_offset = 0U};
            if (fused_kv) {
              auto &ra = e.emit(
                  "dflash_forward",
                  "omlx_m5_draft_context_rope_cache_append_offset",
                  {.width = 32, .height = U64(8U) * config.key_value_heads},
                  {.width = 32},
                  {ctx_kv, data(prefix + "self_attn.k_norm.weight"),
                   sp.get("cache_key." + std::to_string(layer)),
                   sp.get("cache_value." + std::to_string(layer)),
                   get("rope_exact_table")});
              out.ctx_append_offsets[layer][b] = e.dynamic(ra, 5, pod_bytes(ap));
            } else {
              auto &ra = e.emit(
                  "dflash_forward",
                  "omlx_m5_draft_context_rope_cache_append_split_offset",
                  {.width = 32, .height = U64(8U) * config.key_value_heads},
                  {.width = 32},
                  {ctx_k_fallback, ctx_v_fallback,
                   data(prefix + "self_attn.k_norm.weight"),
                   sp.get("cache_key." + std::to_string(layer)),
                   sp.get("cache_value." + std::to_string(layer)),
                   get("rope_exact_table")});
              out.ctx_append_offsets[layer][b] = e.dynamic(ra, 6, pod_bytes(ap));
            }
          }
        }
      }
      out.ctx_patch_count = e.profile.patches.size();
      e.clear_dynamic_parameter_cache();
    }

    // Stage B: Packed [8*B, H] 5-layer backbone + shared target lm_head + selector.
    e.profile.capacity = total_rows;
    e.begin_stage("packed_draft_backbone");
    if (spinquant_r1_cache) {
      embedding_lookup(e, embedding, pb_get("pb_tokens"),
                       pb_get("pb_spinquant_tmp"), get("zero"),
                       config.vocabulary_size, h);
      linear_spinquant_r1(e, spinquant_r1_cache->emb_unrot_w,
                          spinquant_r1_cache->emb_unrot_tw,
                          pb_get("pb_spinquant_tmp"), pb_get("pb_hidden"), h, h,
                          sums_ref, total_rows);
    } else {
      embedding_lookup(e, embedding, pb_get("pb_tokens"), pb_get("pb_hidden"),
                       get("zero"), config.vocabulary_size, h);
    }
    if (config.layer_count > 0) {
      norm(e, "layers.0.input_layernorm.weight", pb_get("pb_hidden"),
           pb_get("pb_norm"));
    } else {
      norm(e, "norm.weight", pb_get("pb_hidden"), pb_get("pb_norm"));
    }

    const Ref qkv_buf = pb_get("pb_qkv");
    const U64 q_slice_bytes = mul(U64(total_rows), mul(q, 2ULL));
    const U64 kv_slice_bytes = mul(U64(total_rows), mul(kv, 2ULL));
    const Ref q_fallback{qkv_buf.buffer, qkv_buf.offset, q_slice_bytes};
    const Ref nk_fallback{qkv_buf.buffer, qkv_buf.offset + q_slice_bytes,
                          kv_slice_bytes};
    const Ref nv_fallback{qkv_buf.buffer,
                          qkv_buf.offset + q_slice_bytes + kv_slice_bytes,
                          kv_slice_bytes};
    const BatchedConvParamsHost conv_init{
        .batch_size = B,
        .hidden = h,
        .group_size = config.conv_group_size,
        .output_half = (slot_stride == 4U) ? 0x100U : 0U,
        .slot_widths = {slot_stride, slot_stride, slot_stride, slot_stride,
                        slot_stride, slot_stride, slot_stride, slot_stride}};
    const BatchedConvAddNormParamsHost conv_an_init{
        .batch_size = B,
        .hidden = h,
        .group_size =
            config.conv_group_size | ((slot_stride == 4U) ? 0x10000U : 0U),
        .epsilon = config.epsilon,
        .slot_widths = {slot_stride, slot_stride, slot_stride, slot_stride,
                        slot_stride, slot_stride, slot_stride, slot_stride}};

    auto emit_conv_batched = [&](const std::string &name, Ref x, Ref dst) {
      if ((h & 3u) == 0u && (config.conv_group_size & 3u) == 0u) {
        const U32 vec_cols = h >> 2u;
        const U32 grid_x = ((vec_cols + 127u) / 128u) * 128u;
        auto &d = e.emit("dflash_forward", "omlx_m5_draft_conv_vec4_batched",
                         {.width = grid_x, .height = total_rows},
                         {.width = 128},
                         {x, pb_get("pb_dynamic"),
                          data(name + ".base_kernel"), dst});
        push_unique_offset(out.conv_offsets,
                           e.dynamic(d, 4, pod_bytes(conv_init)));
      } else {
        auto &d = e.emit("dflash_forward", "omlx_m5_draft_conv_batched",
                         {.width = h, .height = total_rows}, {.width = 128},
                         {x, pb_get("pb_dynamic"),
                          data(name + ".base_kernel"), dst});
        push_unique_offset(out.conv_offsets,
                           e.dynamic(d, 4, pod_bytes(conv_init)));
      }
    };
    auto emit_conv_add_norm_batched = [&](const std::string &conv_name,
                                          const std::string &norm_name) {
      auto &d = e.emit(
          "dflash_forward", "omlx_m5_draft_conv_add_rmsnorm_batched",
          {.width = 256, .height = total_rows}, {.width = 256},
          {pb_get("pb_projected"), pb_get("pb_dynamic"),
           data(conv_name + ".base_kernel"), pb_get("pb_hidden"),
           data(norm_name), pb_get("pb_norm")});
      push_unique_offset(out.conv_add_norm_offsets,
                         e.dynamic(d, 6, pod_bytes(conv_an_init)));
    };

    bool use_pb_gqa4_t4 = draft_attn_gqa4_t4 && draft_attn_splits > 0U;
    for (U32 b = 0; b < B && use_pb_gqa4_t4; ++b) {
      const auto &sp = *skey.slots[b];
      if (!sp.draft_attn_gqa4_t4 || sp.draft_attn_splits == 0U ||
          sp.draft_attn_partial_out.buffer == nullptr ||
          sp.draft_attn_partial_lse.buffer == nullptr) {
        use_pb_gqa4_t4 = false;
      }
    }
    bool use_pb_gqa_split =
        !use_pb_gqa4_t4 && !q4_s9_dflash_gqa8_pb_disabled &&
        draft_attn_splits > 0U && config.head_dim == 128U &&
        config.sliding_window > 64U && config.key_value_heads > 0U &&
        (config.query_heads % config.key_value_heads) == 0U &&
        (config.query_heads / config.key_value_heads) >= 2U;
    for (U32 b = 0; b < B && use_pb_gqa_split; ++b) {
      const auto &sp = *skey.slots[b];
      if (sp.draft_attn_splits == 0U ||
          sp.draft_attn_partial_out.buffer == nullptr ||
          sp.draft_attn_partial_lse.buffer == nullptr) {
        use_pb_gqa_split = false;
      }
    }
    const bool has_env_splits =
        std::getenv("OMLX_M5_DRAFT_ATTN_SPLITS") != nullptr;
    const auto compute_pb_gqa_splits = [&](const Impl &sp,
                                           U32 q_groups) -> U32 {
      const U32 sp_max_splits = sp.draft_attn_splits_w8
                                    ? sp.draft_attn_splits_w8
                                    : sp.draft_attn_splits;
      if (has_env_splits || sp_max_splits <= 4U) {
        return sp_max_splits;
      }
      const U32 target_waves = (gpu_cores >= 80U) ? 3U : 2U;
      const U32 total_q_groups = std::max<U32>(1U, B * q_groups);
      return std::clamp<U32>(
          (gpu_cores * target_waves + total_q_groups - 1U) / total_q_groups,
          4U, sp_max_splits);
    };
    const auto emit_pb_layer_attention =
        [&](U32 layer, U32 q_arg_stride, U32 nk_arg_stride, auto &&get_slot_qkv) {
          const U64 attn_tg_w =
              (config.sliding_window > 64U &&
               (config.head_dim == 128U || config.head_dim == 256U))
                  ? 256ULL
                  : 32ULL;
          if (use_pb_gqa4_t4 || use_pb_gqa_split) {
            const U32 gqa = config.query_heads / config.key_value_heads;
            const U32 g_tiles = use_pb_gqa4_t4 ? 1U : ((gqa + 7U) / 8U);
            const U64 q_groups =
                use_pb_gqa4_t4
                    ? (U64(config.key_value_heads) * 2ULL)
                    : (U64(config.key_value_heads) * U64(g_tiles) * 4ULL);
            const char *split_fn =
                use_pb_gqa4_t4 ? "omlx_m5_draft_attention_gqa4_t4_split"
                               : "omlx_m5_draft_attention_gqa_split";
            const U32 g_tiles_word =
                use_pb_gqa4_t4 ? 1U : (g_tiles | (4U << 16U));
            const U64 merge_tgs =
                (U64(slot_stride) * U64(config.query_heads) + 1ULL) / 2ULL;
            for (U32 b = 0; b < B; ++b) {
              const auto &sp = *skey.slots[b];
              const U32 pb_splits =
                  use_pb_gqa4_t4
                      ? (sp.draft_attn_splits_w8 ? sp.draft_attn_splits_w8
                                                 : sp.draft_attn_splits)
                      : compute_pb_gqa_splits(sp, U32(q_groups));
              const auto [slot_q, slot_nk, slot_nv] = get_slot_qkv(b);
              auto &sp_d = e.emit(
                  "dflash_forward", split_fn,
                  {.width = U64(pb_splits) * 256ULL, .height = q_groups},
                  {.width = 256},
                  {slot_q, slot_nk, slot_nv,
                   sp.get("cache_key." + std::to_string(layer)),
                   sp.get("cache_value." + std::to_string(layer)),
                   sp.draft_attn_partial_out, sp.draft_attn_partial_lse},
                  b == 0U);
              out.attn_offsets[layer][b] = e.dynamic(
                  sp_d, 7,
                  words({slot_stride, 0xFF000000U | (layer << 8U) | b,
                         config.query_heads, config.key_value_heads,
                         config.head_dim, config.sliding_window,
                         std::min(max_context, config.sliding_window),
                         q_arg_stride, nk_arg_stride,
                         sp.config.is_causal ? 1U : 0U, pb_splits,
                         g_tiles_word}));
            }
            for (U32 b = 0; b < B; ++b) {
              const auto &sp = *skey.slots[b];
              const U32 pb_splits =
                  use_pb_gqa4_t4
                      ? (sp.draft_attn_splits_w8 ? sp.draft_attn_splits_w8
                                                 : sp.draft_attn_splits)
                      : compute_pb_gqa_splits(sp, U32(q_groups));
              const Ref slot_out = df_row_slice_ref(
                  pb_get("pb_attention"), slot_stride * b, slot_stride, q);
              auto &mg_d = e.emit(
                  "dflash_forward", "omlx_m5_draft_attention_gqa_merge",
                  {.width = 64, .height = merge_tgs}, {.width = 64},
                  {sp.draft_attn_partial_out, sp.draft_attn_partial_lse,
                   slot_out},
                  b == 0U);
              out.attn_merge_offsets[layer][b] = e.dynamic(
                  mg_d, 3,
                  words({slot_stride, config.query_heads, pb_splits,
                         0xFE000000U | (layer << 8U) | b}));
            }
          } else {
            for (U32 b = 0; b < B; ++b) {
              const auto &sp = *skey.slots[b];
              const auto [slot_q, slot_nk, slot_nv] = get_slot_qkv(b);
              const Ref slot_out = df_row_slice_ref(
                  pb_get("pb_attention"), slot_stride * b, slot_stride, q);
              auto &a = e.emit(
                  "dflash_forward", "omlx_m5_draft_attention",
                  {.width = attn_tg_w,
                   .height = U64(slot_stride) * config.query_heads},
                  {.width = attn_tg_w},
                  {slot_q, slot_nk, slot_nv,
                   sp.get("cache_key." + std::to_string(layer)),
                   sp.get("cache_value." + std::to_string(layer)), slot_out});
              out.attn_offsets[layer][b] = e.dynamic(
                  a, 6,
                  words({slot_stride, 0xFF000000U | (layer << 8U) | b,
                         config.query_heads, config.key_value_heads,
                         config.head_dim, config.sliding_window,
                         std::min(max_context, config.sliding_window),
                         q_arg_stride, nk_arg_stride,
                         sp.config.is_causal ? 1U : 0U}));
            }
          }
        };
    out.attn_offsets.assign(config.layer_count, std::vector<U64>(B, 0));
    if (use_pb_gqa4_t4 || use_pb_gqa_split) {
      out.attn_merge_offsets.assign(config.layer_count, std::vector<U64>(B, 0));
    }
    for (U32 layer = 0; layer < config.layer_count; ++layer) {
      const auto p = "layers." + std::to_string(layer) + ".";
      linear_with_sums(e, p + "attention_conv.kernel_projection.weight",
                       pb_get("pb_norm"), pb_get("pb_dynamic"),
                       4 * h / config.conv_group_size, h, sums_ref);
      emit_conv_batched(p + "attention_conv", pb_get("pb_norm"),
                        pb_get("pb_prepared"));

      const auto qw_v = weight(p + "self_attn.q_proj.weight");
      const auto kw_v = weight(p + "self_attn.k_proj.weight");
      const auto vw_v = weight(p + "self_attn.v_proj.weight");
      const U32 qkv_stride = q + 2u * kv;
      const std::array<MaterializedWeightView, 3> qkv_parts{qw_v, kw_v, vw_v};
      const std::array<U32, 3> qkv_ns{q, kv, kv};
      bool did_fused_qkv = false;
      if (const auto *qkv_entry =
              (dflash_qkv_cache ? dflash_qkv_cache->find(layer) : nullptr);
          qkv_entry && (!mxfp4_nax_active() ||
                        (!mxfp4_nax_cache->find(qw_v.object_id) &&
                         !mxfp4_nax_cache->find(kw_v.object_id) &&
                         !mxfp4_nax_cache->find(vw_v.object_id))) &&
          (!affine_nax_draft_active() ||
           (!affine_nax_draft_cache->find(qw_v.object_id) &&
            !affine_nax_draft_cache->find(kw_v.object_id) &&
            !affine_nax_draft_cache->find(vw_v.object_id)))) {
        emit_bf16_nax_fused(e, qkv_entry->qkv_data,
                            {{qw_v, q}, {kw_v, kv}, {vw_v, kv}},
                            pb_get("pb_prepared"), qkv_buf, qkv_stride, h);
        did_fused_qkv = true;
      } else if (try_mivfp4_zram_concat(e, qkv_parts, qkv_ns,
                                        pb_get("pb_prepared"), qkv_buf, h)) {
        did_fused_qkv = true;
      } else if (try_q8_concat_qkv(e, layer, qw_v, kw_v, vw_v,
                                   pb_get("pb_prepared"), qkv_buf)) {
        did_fused_qkv = true;
      }
      if (did_fused_qkv) {
        const U64 total_qk_heads =
            U64(total_rows) * (config.query_heads + config.key_value_heads);
        const U64 qk_rope_tgs = (total_qk_heads + 3ULL) / 4ULL;
        const BatchedQkRopeStridedParamsHost qkr_init{
            .batch_size = B,
            .q_heads = config.query_heads,
            .kv_heads = config.key_value_heads,
            .dim = config.head_dim,
            .qkv_stride = qkv_stride,
            .epsilon = config.epsilon,
            .theta = config.rope_theta,
            .pad = (slot_stride == 4U) ? 0x100U : 0U,
            .slot_widths = {slot_stride, slot_stride, slot_stride, slot_stride,
                            slot_stride, slot_stride, slot_stride, slot_stride},
            .slot_positions = {0, 0, 0, 0, 0, 0, 0, 0}};
        auto &qk_rope = e.emit(
            "dflash_forward", "omlx_m5_draft_qk_rope_strided_batched",
            {.width = 128, .height = qk_rope_tgs}, {.width = 128},
            {qkv_buf, data(p + "self_attn.q_norm.weight"),
             data(p + "self_attn.k_norm.weight"), get("rope_exact_table")});
        push_unique_offset(out.qk_rope_offsets,
                           e.dynamic(qk_rope, 4, pod_bytes(qkr_init)));
        emit_pb_layer_attention(layer, qkv_stride, qkv_stride, [&](U32 b) {
          const Ref slot_q =
              df_row_slice_ref(qkv_buf, slot_stride * b, slot_stride, qkv_stride);
          return std::array<Ref, 3>{slot_q, sub(slot_q, mul(q, 2ULL)),
                                    sub(slot_q, mul(q + kv, 2ULL))};
        });
      } else {
        linear_with_sums(e, p + "self_attn.q_proj.weight",
                         pb_get("pb_prepared"), q_fallback, q, h, sums_ref);
        linear_with_sums(e, p + "self_attn.k_proj.weight",
                         pb_get("pb_prepared"), nk_fallback, kv, h, sums_ref);
        linear_with_sums(e, p + "self_attn.v_proj.weight",
                         pb_get("pb_prepared"), nv_fallback, kv, h, sums_ref);
        const BatchedRopeParamsHost rq_init{
            .batch_size = B,
            .heads = config.query_heads,
            .dim = config.head_dim,
            .pad = (slot_stride == 4U) ? 0x100U : 0U,
            .epsilon = config.epsilon,
            .theta = config.rope_theta,
            .slot_widths = {slot_stride, slot_stride, slot_stride, slot_stride,
                            slot_stride, slot_stride, slot_stride, slot_stride},
            .slot_positions = {0, 0, 0, 0, 0, 0, 0, 0}};
        auto &rq = e.emit(
            "dflash_forward", "omlx_m5_draft_rope_batched",
            {.width = 32, .height = U64(total_rows) * config.query_heads},
            {.width = 32},
            {q_fallback, data(p + "self_attn.q_norm.weight"),
             get("rope_exact_table")});
        push_unique_offset(out.rope_q_offsets,
                           e.dynamic(rq, 3, pod_bytes(rq_init)));
        BatchedRopeParamsHost rk_init = rq_init;
        rk_init.heads = config.key_value_heads;
        auto &rk = e.emit(
            "dflash_forward", "omlx_m5_draft_rope_batched",
            {.width = 32, .height = U64(total_rows) * config.key_value_heads},
            {.width = 32},
            {nk_fallback, data(p + "self_attn.k_norm.weight"),
             get("rope_exact_table")});
        push_unique_offset(out.rope_k_offsets,
                           e.dynamic(rk, 3, pod_bytes(rk_init)));
        emit_pb_layer_attention(layer, q, kv, [&](U32 b) {
          return std::array<Ref, 3>{
              df_row_slice_ref(q_fallback, slot_stride * b, slot_stride, q),
              df_row_slice_ref(nk_fallback, slot_stride * b, slot_stride, kv),
              df_row_slice_ref(nv_fallback, slot_stride * b, slot_stride, kv)};
        });
      }
      linear_with_sums(e, p + "self_attn.o_proj.weight", pb_get("pb_attention"),
                       pb_get("pb_projected"), h, q, sums_ref);
      emit_conv_add_norm_batched(p + "attention_conv",
                                 p + "post_attention_layernorm.weight");
      linear_with_sums(e, p + "mlp_conv.kernel_projection.weight",
                       pb_get("pb_norm"), pb_get("pb_dynamic"),
                       4 * h / config.conv_group_size, h, sums_ref);
      emit_conv_batched(p + "mlp_conv", pb_get("pb_norm"),
                        pb_get("pb_prepared"));

      const auto gw_v = weight(p + "mlp.gate_proj.weight");
      const auto uw_v = weight(p + "mlp.up_proj.weight");
      const auto dw_v = weight(p + "mlp.down_proj.weight");
      bool did_fused_mlp = false;
      if (linear_policy == LinearNumericPolicy::RowExactPortableV1 &&
          mxfp4_nax_active()) {
        const auto *gw = mxfp4_nax_cache->find(gw_v.object_id);
        const auto *uw = mxfp4_nax_cache->find(uw_v.object_id);
        const auto *dw = mxfp4_nax_cache->find(dw_v.object_id);
        if (gw && uw && dw && gw->bn == 16u && uw->bn == 16u &&
            gw->n == config.intermediate_size && gw->k == h &&
            uw->n == config.intermediate_size && uw->k == h &&
            gw->split_k == uw->split_k && dw->n == h &&
            dw->k == config.intermediate_size) {
          ensure_f16_cast(e, pb_get("pb_prepared"), f16_scratch, f16_row_scale,
                          h);
          linear_mxfp4_nax_swiglu_direct_f16(e, *gw, *uw, f16_scratch,
                                             f16_row_scale, f16_mid, true);
          const std::string grp = "mxfp4.nax.f16_bk128.n16.sk" +
                                  std::to_string(gw->split_k) + ".v1";
          e.record_weight(gw_v, config.intermediate_size, h, "mxfp4_nax_m5_v1",
                          "mxfp4_nax_m5_v1", {}, "linear_row_exact_portable_v1",
                          grp, true);
          e.record_weight(uw_v, config.intermediate_size, h, "mxfp4_nax_m5_v1",
                          "mxfp4_nax_m5_v1", {}, "linear_row_exact_portable_v1",
                          grp, true);
          linear_mxfp4_nax_direct_f16(e, *dw, f16_mid, f16_ones_scale,
                                      pb_get("pb_projected"));
          e.record_weight(dw_v, h, config.intermediate_size, "mxfp4_nax_m5_v1",
                          "mxfp4_nax_m5_v1", {}, "linear_row_exact_portable_v1",
                          "mxfp4.nax.f16_bk128.n" + std::to_string(dw->bn) +
                              ".sk" + std::to_string(dw->split_k) + ".v1",
                          true);
          did_fused_mlp = true;
        }
      }
      if (!did_fused_mlp &&
          try_affine_nax_swiglu_mlp(e, p, pb_get("pb_prepared"),
                                    pb_get("pb_product"),
                                    pb_get("pb_projected"), sums_ref)) {
        did_fused_mlp = true;
      }
      if (!did_fused_mlp && bf16_nax_enabled &&
          bf16_nax_weight_eligible(gw_v, config.intermediate_size, h) &&
          bf16_nax_weight_eligible(uw_v, config.intermediate_size, h)) {
        linear_bf16_nax_swiglu(e, gw_v, uw_v, pb_get("pb_prepared"),
                               pb_get("pb_product"), config.intermediate_size, h,
                               gpu_cores);
        linear_with_sums(e, p + "mlp.down_proj.weight", pb_get("pb_product"),
                         pb_get("pb_projected"), h, config.intermediate_size,
                         sums_ref);
        did_fused_mlp = true;
      }
      if (!did_fused_mlp) {
        linear_with_sums(e, p + "mlp.gate_proj.weight", pb_get("pb_prepared"),
                         pb_get("pb_gate"), config.intermediate_size, h,
                         sums_ref);
        linear_with_sums(e, p + "mlp.up_proj.weight", pb_get("pb_prepared"),
                         pb_get("pb_up"), config.intermediate_size, h, sums_ref);
        auto &activation = e.emit(
            "mlp", "omlx_m5_swiglu_a16",
            {.width = 32,
             .height = U64(total_rows) * config.intermediate_size / 32},
            {.width = 32},
            {pb_get("pb_gate"), pb_get("pb_up"), pb_get("pb_product")});
        e.dynamic(activation, 3,
                  words({total_rows, config.intermediate_size,
                         config.intermediate_size / 32, 0}));
        linear_with_sums(e, p + "mlp.down_proj.weight", pb_get("pb_product"),
                         pb_get("pb_projected"), h, config.intermediate_size,
                         sums_ref);
      }
      const std::string next_norm_name =
          (layer + 1 < config.layer_count)
              ? ("layers." + std::to_string(layer + 1) +
                 ".input_layernorm.weight")
              : std::string("norm.weight");
      emit_conv_add_norm_batched(p + "mlp_conv", next_norm_name);
    }

    // Shared target lm_head over all [8*B, H] rows in ONE weight read!
    Ref pb_head_in = pb_get("pb_norm");
    if (spinquant_r1_cache) {
      linear_spinquant_r1(e, spinquant_r1_cache->head_rot_w,
                          spinquant_r1_cache->head_rot_tw, pb_get("pb_norm"),
                          pb_get("pb_spinquant_tmp"), h, h, sums_ref,
                          total_rows);
      pb_head_in = pb_get("pb_spinquant_tmp");
    }
    bool did_nax_head = false;
    bool did_narrow_head = false;
    bool did_fused_softcap = false;
    const bool want_fused_sc =
        (config.output_multiplier != 1.0F ||
         config.final_logit_softcapping > 0.0F) &&
        !muse15_s4_draft_opt_disabled();
    const bool is_q4_vocab = (config.vocabulary_size == 248320U);
    const bool is_muse_vocab = (config.vocabulary_size == 202048U);
    const bool want_multispan =
        !skey.cpu_selector && narrow_vocab_eligible && skey.ext1_count > 0 &&
        (is_q4_vocab || is_muse_vocab) && affine_nax_head_cache &&
        affine_nax_head_cache->active() &&
        (!want_fused_sc || total_rows <= 16U);
    const bool want_narrow = !skey.cpu_selector && narrow_vocab_eligible &&
                             skey.vocab_tier != DFlashVocabTier::Full;
    const auto vspan =
        want_narrow ? resolve_dflash_vocab_span(skey.vocab_tier,
                                                config.vocabulary_size)
                    : DFlashVocabSpan{config.vocabulary_size,
                                      config.vocabulary_size, 0U,
                                      config.vocabulary_size};
    if (want_multispan && vspan.tail_n > 0U &&
        e.metal_context().capabilities().device.nax_i8_fp8_layout_available) {
      if (const auto *tw = affine_nax_head_cache->find(head.object_id);
          tw && tw->n == config.vocabulary_size && tw->k == h && tw->bits == 4u &&
          tw->bn == 32u && tw->group_size == 64u && tw->split_k == 2u &&
          (tw->sb_tiled.buffer != nullptr || tw->sb.buffer != nullptr)) {
        const U32 t1_start = is_muse_vocab ? 98304U : 95744U;
        const U32 t2_start = is_muse_vocab ? 147456U : 148288U;
        const U32 t2_n = is_muse_vocab ? 52544U : 99712U;
        const U32 t1_to_t2_n = is_muse_vocab ? 49152U : 52544U;
        const U32 t1_full_rem_n = is_muse_vocab ? 101696U : 152256U;
        const U32 span1_start =
            (skey.vocab_tier == DFlashVocabTier::Tier2) ? t2_start : t1_start;
        const U32 span1_n = (skey.vocab_tier == DFlashVocabTier::Tier2)
                                ? t2_n
                                : (skey.ext1_is_full_remainder ? t1_full_rem_n
                                                               : t1_to_t2_n);
        const U32 span2_start = t2_start;
        const U32 span2_n = (skey.ext2_count > 0) ? t2_n : 0U;
        const U32 rows1 = slot_rows_m1 * U32(skey.ext1_count);
        const U32 rows2 = slot_rows_m1 * U32(skey.ext2_count);
        const Ref pb_logits = pb_get("pb_logits");
        const U64 span0_bytes =
            mul(mul(U64(total_rows), U64(vspan.active_vocab)), 2ULL);
        const U64 off1_bytes = (span0_bytes + 255ULL) & ~255ULL;
        const U64 span1_bytes = mul(mul(U64(rows1), U64(span1_n)), 2ULL);
        const U64 off2_bytes = (off1_bytes + span1_bytes + 255ULL) & ~255ULL;
        const U64 span2_bytes = mul(mul(U64(rows2), U64(span2_n)), 2ULL);
        const bool can_emit_ms =
            !want_fused_sc ||
            (total_rows >= 2U && total_rows <= 16U && rows1 >= 2U &&
             (rows2 == 0U || rows2 >= 2U));
        if (can_emit_ms && off2_bytes + span2_bytes <= pb_logits.bytes) {
          const Ref pb_head_compact = pb_get("pb_head_compact");
          DFlashCompactHeadRowsParamsHost ghp{.count = U32(skey.ext1_count),
                                              .h = h,
                                              .pad0 = slot_stride};
          for (U32 ci = 0; ci < 8U; ++ci) {
            ghp.src_slots[ci] = ci;
          }
          const U64 gather_w =
              ((h & 3u) == 0u) ? U64(h >> 2u) : U64(h);
          auto &gather_h = e.emit(
              "dflash_forward", "omlx_m5_dflash_gather_head_rows",
              {.width = gather_w, .height = U64(rows1)},
              {.width = std::min<U64>(gather_w, 256ULL), .height = 1ULL},
              {pb_head_in, pb_head_compact});
          out.head_gather_offset = e.dynamic(gather_h, 2, pod_bytes(ghp));

          const Ref y0{pb_logits.buffer, pb_logits.offset, span0_bytes};
          const Ref y1{pb_logits.buffer, pb_logits.offset + off1_bytes,
                       span1_bytes};
          auto emit_span = [&](Ref x_ref, Ref y_ref, U32 pfx_n, U32 t_start,
                               U32 t_n, U32 rows_n) {
            if (want_fused_sc) {
              return linear_affine_nax_twospan_softcap(
                  e, *tw, x_ref, y_ref, pfx_n, t_start, t_n,
                  config.output_multiplier, config.final_logit_softcapping,
                  rows_n);
            }
            return linear_affine_nax_twospan(e, *tw, x_ref, affine_nax_xs,
                                             y_ref, pfx_n, t_start, t_n, rows_n,
                                             gpu_cores);
          };
          bool ok_ms = emit_span(pb_head_in, y0, vspan.prefix_n,
                                 vspan.tail_start, vspan.tail_n, total_rows);
          ok_ms = ok_ms && emit_span(pb_head_compact, y1, 0U, span1_start,
                                     span1_n, rows1);
          if (rows2 > 0U) {
            const Ref y2{pb_logits.buffer, pb_logits.offset + off2_bytes,
                         span2_bytes};
            ok_ms = ok_ms && emit_span(pb_head_compact, y2, 0U, span2_start,
                                       span2_n, rows2);
          }
          if (ok_ms) {
            if (want_fused_sc) {
              did_fused_softcap = true;
            }
            const U32 active_max = vspan.active_vocab + span1_n + span2_n;
            e.record_weight(
                head, active_max, h, "affine_nax_m5_v1", "affine_nax_m5_v1", {},
                "linear_row_exact_portable_v1",
                "oq.nax.q" + std::to_string(tw->bits) + "_g64.n" +
                    std::to_string(tw->bn) + ".sk" +
                    std::to_string(tw->split_k) + ".v1",
                true, total_rows);
            out.uses_multispan = true;
            out.multispan_template = SelectorMultiSpanParamsHost{
                .span0_active = vspan.active_vocab,
                .span0_prefix_n = vspan.prefix_n,
                .span0_tail_start = vspan.tail_start,
                .span1_elem_off = U32(off1_bytes / 2ULL),
                .span1_vocab_start = span1_start,
                .span1_n = span1_n,
                .span2_elem_off = (rows2 > 0U) ? U32(off2_bytes / 2ULL) : 0U,
                .span2_vocab_start = (rows2 > 0U) ? span2_start : 0U,
                .span2_n = span2_n,
                .pad0 = slot_stride,
            };
            did_nax_head = true;
          }
        }
      }
    }
    if (!did_nax_head && want_narrow && vspan.tail_n > 0U) {
      if (const auto *tw = affine_nax_head_cache->find(head.object_id);
          tw && tw->n == config.vocabulary_size && tw->k == h) {
        bool ok_narrow = false;
        if (want_fused_sc) {
          ok_narrow = linear_affine_nax_twospan_softcap(
              e, *tw, pb_head_in, pb_get("pb_logits"), vspan.prefix_n,
              vspan.tail_start, vspan.tail_n, config.output_multiplier,
              config.final_logit_softcapping, total_rows);
          if (ok_narrow) {
            did_fused_softcap = true;
          }
        }
        if (!ok_narrow) {
          ok_narrow = linear_affine_nax_twospan(
              e, *tw, pb_head_in, affine_nax_xs, pb_get("pb_logits"),
              vspan.prefix_n, vspan.tail_start, vspan.tail_n, total_rows,
              gpu_cores);
        }
        if (ok_narrow) {
          e.record_weight(
              head, vspan.active_vocab, h, "affine_nax_m5_v1", "affine_nax_m5_v1",
              {}, "linear_row_exact_portable_v1",
              "oq.nax.q" + std::to_string(tw->bits) + "_g64.n" +
                  std::to_string(tw->bn) + ".sk" + std::to_string(tw->split_k) +
                  ".v1",
              true, total_rows);
          did_nax_head = true;
          did_narrow_head = true;
        }
      }
    }
    if (!did_nax_head &&
        linear_policy == LinearNumericPolicy::RowExactPortableV1 &&
        mxfp4_nax_active()) {
      if (const auto *tw = mxfp4_nax_cache->find(head.object_id);
          tw && tw->n == config.vocabulary_size && tw->k == h) {
        linear_mxfp4_nax(e, *tw, pb_head_in, pb_get("pb_logits"),
                         f16_scratch, f16_row_scale, total_rows, gpu_cores);
        e.record_weight(
            head, config.vocabulary_size, h, "mxfp4_nax_m5_v1",
            "mxfp4_nax_m5_v1", {}, "linear_row_exact_portable_v1",
            "mxfp4.nax.f16_bk128.n" + std::to_string(tw->bn) + ".sk" +
                std::to_string(tw->split_k) + ".v1",
            true, total_rows);
        did_nax_head = true;
      }
    }
    if (!did_nax_head &&
        (linear_policy == LinearNumericPolicy::RowExactPortableV1 ||
         is_oq_nax_pretiled_layout(head.layout)) &&
        affine_nax_head_cache && affine_nax_head_cache->active()) {
      if (const auto *tw = affine_nax_head_cache->find(head.object_id);
          tw && tw->n == config.vocabulary_size && tw->k == h) {
        if (want_fused_sc && linear_affine_nax_q4_zram_n32_softcap(
                                 e, *tw, pb_head_in, pb_get("pb_logits"),
                                 config.output_multiplier,
                                 config.final_logit_softcapping, total_rows)) {
          did_fused_softcap = true;
        } else {
          linear_affine_nax(e, *tw, pb_head_in, affine_nax_xs,
                            pb_get("pb_logits"), total_rows, gpu_cores);
        }
        e.record_weight(
            head, config.vocabulary_size, h, "affine_nax_m5_v1",
            "affine_nax_m5_v1", {}, "linear_row_exact_portable_v1",
            "oq.nax.q" + std::to_string(tw->bits) + "_g64.n" +
                std::to_string(tw->bn) + ".sk" + std::to_string(tw->split_k) +
                ".v1",
            true, total_rows);
        did_nax_head = true;
      }
    }
    if (!did_nax_head && bf16_nax_enabled && !head.has_fwht64() &&
        bf16_nax_weight_eligible(head, config.vocabulary_size, h)) {
      linear_bf16_nax(e, head, pb_head_in, pb_get("pb_logits"),
                      config.vocabulary_size, h, total_rows, gpu_cores);
      did_nax_head = true;
    }
    if (!did_nax_head) {
      const auto head_route = resolve_linear_route(
          head, config.vocabulary_size, h, total_rows,
          context.capabilities().device, {}, linear_policy);
      detail::forward::linear(e, head, pb_head_in, pb_get("pb_logits"),
                              config.vocabulary_size, h, sums_ref, get("zero"),
                              head_route.route, total_rows);
      e.record_weight(head, config.vocabulary_size, h, head_route.route.family,
                      head_route.source, head_route.fallback_reason,
                      head_route.route.numeric_contract_id,
                      head_route.route.row_exact_group,
                      head_route.route.row_exact, total_rows);
    }
    if (!did_fused_softcap && !out.uses_multispan &&
        (config.output_multiplier != 1.0F ||
         config.final_logit_softcapping > 0.0F)) {
      const U32 sc_vocab =
          did_narrow_head ? vspan.active_vocab : config.vocabulary_size;
      auto &sc = e.emit("dflash_forward",
                        "omlx_m5_dflash_logit_scale_softcap_inplace",
                        {.width = sc_vocab, .height = total_rows},
                        {.width = 256, .height = 1}, {pb_get("pb_logits")});
      e.dynamic(sc, 1,
                words({sc_vocab, total_rows, word(config.output_multiplier),
                       word(config.final_logit_softcapping)}));
    }

    if (!skey.cpu_selector) {
      const U32 blocks =
          (U64(config.vocabulary_size) + selector_chunk - 1) / selector_chunk;
      const U32 groups = (U64(blocks) + 31) / 32;
      std::vector<SelectorParams> sp_init(
          B, SelectorParams{
                 .vocab = config.vocabulary_size,
                 .hidden = h,
                 .rank = config.selector_rank,
                 .top_k = config.selector_top_k,
                 .blocks = blocks,
                 .groups = groups | ((slot_stride == 4U) ? 0x80000000U : 0U),
                 .width = slot_stride});
      const auto sp_bytes = pod_span_bytes(std::span<const SelectorParams>(sp_init));

      e.begin_stage("packed_selector_projection");
      const auto proj_w = weight("candidate_selector.hidden_projection.weight");
      if (selector_nax_f32_enabled && proj_w.format == "direct_bf16_v1" &&
          proj_w.row_count == config.selector_rank && proj_w.in_features == h &&
          (proj_w.padded_k == 0u || proj_w.padded_k == h)) {
        const U32 bk = (h % 128u) == 0u ? 128u : 64u;
        const U32 padded_n = ((config.selector_rank + 15u) / 16u) * 16u;
        const std::string fn = bk == 128u
                                   ? "omlx_m5_bf16_nax_f32_bk128_n16_sk4"
                                   : "omlx_m5_bf16_nax_f32_bk64_n16_sk4";
        auto &project = e.emit(
            "attention_nax_prefill", fn,
            {.width = U64(padded_n / 16u) * 128u, .height = B}, {.width = 128u},
            {pb_get("pb_norm"), plane(proj_w, "data"),
             pb_get("pb_selector_projected")});
        e.dynamic(project, 3,
                  words({config.selector_rank, h, total_rows, total_rows}));
      } else {
        auto &project = e.emit(
            "dflash_forward", "omlx_m5_selector_project_hidden_batched",
            {.width = 32, .height = config.selector_rank, .depth = B},
            {.width = 32, .height = 1, .depth = 1},
            {pb_get("pb_norm"),
             data("candidate_selector.hidden_projection.weight"),
             pb_get("pb_selector_projected")});
        push_unique_offset(out.selector_params_offsets,
                           e.dynamic(project, 3, sp_bytes));
      }

      e.begin_stage("packed_selector_topk_chunks");
      if (out.uses_multispan) {
        auto &stage1 = e.emit(
            "dflash_forward",
            "omlx_m5_selector_topk16_stage1_batched_multispan",
            {.width = selector_stage1_chunks * 256u, .height = slot_rows_m1 * B},
            {.width = 256u},
            {pb_get("pb_logits"), pb_get("pb_selector_partial_ids"),
             pb_get("pb_selector_partial_scores")});
        push_unique_offset(out.selector_params_offsets,
                           e.dynamic(stage1, 3, sp_bytes));
        out.multispan_selector_offset =
            e.dynamic(stage1, 4, pod_bytes(out.multispan_template));

        e.begin_stage("packed_selector_topk_merge");
        auto &stage2 = e.emit(
            "dflash_forward", "omlx_m5_selector_topk16_stage2_batched",
            {.width = selector_stage1_chunks, .height = slot_rows_m1 * B},
            {.width = selector_stage1_chunks},
            {pb_get("pb_selector_partial_ids"),
             pb_get("pb_selector_partial_scores"), pb_get("pb_selector_ids"),
             pb_get("pb_selector_scores")});
        push_unique_offset(out.selector_params_offsets,
                           e.dynamic(stage2, 4, sp_bytes));
      } else if (did_narrow_head) {
        const SelectorTwoSpanParamsHost two_span_params{
            .active_vocab = vspan.active_vocab,
            .prefix_n = vspan.prefix_n,
            .tail_start = vspan.tail_start,
            .pad = 0u};
        const auto two_span_bytes = pod_bytes(two_span_params);
        auto &stage1 = e.emit(
            "dflash_forward", "omlx_m5_selector_topk16_stage1_batched_twospan",
            {.width = selector_stage1_chunks * 256u, .height = slot_rows_m1 * B},
            {.width = 256u},
            {pb_get("pb_logits"), pb_get("pb_selector_partial_ids"),
             pb_get("pb_selector_partial_scores")});
        push_unique_offset(out.selector_params_offsets,
                           e.dynamic(stage1, 3, sp_bytes));
        e.dynamic(stage1, 4, two_span_bytes);

        e.begin_stage("packed_selector_topk_merge");
        auto &stage2 = e.emit(
            "dflash_forward", "omlx_m5_selector_topk16_stage2_batched_twospan",
            {.width = selector_stage1_chunks, .height = slot_rows_m1 * B},
            {.width = selector_stage1_chunks},
            {pb_get("pb_selector_partial_ids"),
             pb_get("pb_selector_partial_scores"), pb_get("pb_selector_ids"),
             pb_get("pb_selector_scores")});
        push_unique_offset(out.selector_params_offsets,
                           e.dynamic(stage2, 4, sp_bytes));
        e.dynamic(stage2, 5, two_span_bytes);
      } else {
        auto &stage1 = e.emit(
            "dflash_forward", "omlx_m5_selector_topk16_stage1_batched",
            {.width = selector_stage1_chunks * 256u, .height = slot_rows_m1 * B},
            {.width = 256u},
            {pb_get("pb_logits"), pb_get("pb_selector_partial_ids"),
             pb_get("pb_selector_partial_scores")});
        push_unique_offset(out.selector_params_offsets,
                           e.dynamic(stage1, 3, sp_bytes));

        e.begin_stage("packed_selector_topk_merge");
        auto &stage2 = e.emit(
            "dflash_forward", "omlx_m5_selector_topk16_stage2_batched",
            {.width = selector_stage1_chunks, .height = slot_rows_m1 * B},
            {.width = selector_stage1_chunks},
            {pb_get("pb_selector_partial_ids"),
             pb_get("pb_selector_partial_scores"), pb_get("pb_selector_ids"),
             pb_get("pb_selector_scores")});
        push_unique_offset(out.selector_params_offsets,
                           e.dynamic(stage2, 4, sp_bytes));
      }

      e.begin_stage("packed_selector_finish");
      auto &select = e.emit(
          "dflash_forward",
          sampling_contract == SamplingContract::PositionCoupledV1
              ? "omlx_m5_selector_finish_position_batched"
              : "omlx_m5_selector_finish_batched",
          {.width = 1024, .height = B}, {.width = 1024, .height = 1},
          {pb_get("pb_selector_ids"), pb_get("pb_selector_scores"),
           pb_get("pb_selector_projected"),
           data("candidate_selector.predecessor_codebook"),
           data("candidate_selector.successor_codebook"),
           pb_get("pb_selector_tokens"), pb_get("pb_selector_probabilities"),
           pb_get("pb_selector_fallback")});
      push_unique_offset(out.selector_params_offsets,
                         e.dynamic(select, 8, sp_bytes));
      if (sampling_contract == SamplingContract::PositionCoupledV1) {
        out.selector_keys_offset = e.dynamic(
            select, 9,
            std::vector<std::byte>(U64(B) * sizeof(SelectorPositionKey)));
      }
    }

    out.profile = e.finish();
    ensure_profile_icb(context, out.profile);
    return out;
  }

  PackedDraftProfile &acquire_packed_batch(const PackedBatchKey &key) {
    for (auto it = packed_cache_.begin(); it != packed_cache_.end(); ++it) {
      if (it->key == key) {
        if (it != packed_cache_.begin()) {
          auto hit = std::move(*it);
          packed_cache_.erase(it);
          packed_cache_.push_front(std::move(hit));
        }
        return packed_cache_.front();
      }
    }
    if (packed_cache_.size() >= 16U)
      packed_cache_.pop_back();
    packed_cache_.push_front(compile_packed_batch(key));
    return packed_cache_.front();
  }

  static std::atomic<U64> next_owner_id_;
  U64 owner_id = next_owner_id_.fetch_add(1ULL, std::memory_order_relaxed);
  const MetalContext &context;
  const MaterializedModel &weights;
  DFlash2ModelConfig config;
  U32 max_context, h, q, kv;
  U32 max_w = 8U;
  U64 feature_row_bytes = 0;
  U32 feature_ring_rows = 0;
  U64 target_epoch = 0;
  U64 cached_epoch = 0;
  MaterializedWeightView embedding, head;
  Ref features;
  std::filesystem::path directory;
  LinearNumericPolicy linear_policy = LinearNumericPolicy::Legacy;
  SamplingContract sampling_contract = SamplingContract::LegacyRejectionV1;
  U64 keyed_sampling_offset = 0;
  std::vector<std::unique_ptr<MetalBuffer>> buffers;
  std::map<std::string, Ref> refs;
  MetalBuffer *tokens_buf = nullptr;
  const MetalBuffer *sel_fallback_buf = nullptr;
  const MetalBuffer *sel_tokens_buf = nullptr;
  const MetalBuffer *sel_ids_buf = nullptr;
  const MetalBuffer *sel_scores_buf = nullptr;
  const MetalBuffer *sel_probs_buf = nullptr;
  const MetalBuffer *sel_proj_buf = nullptr;
  Ref pred_codebook_ref{}, succ_codebook_ref{};
  U32 pb_max_b = 0;
  U64 pb_workspace_generation = 0;
  std::vector<std::unique_ptr<MetalBuffer>> pb_buffers;
  std::map<std::string, Ref> pb_refs;
  MetalBuffer *pb_tokens_buf = nullptr;
  const MetalBuffer *pb_sel_fallback_buf = nullptr;
  const MetalBuffer *pb_sel_tokens_buf = nullptr;
  const MetalBuffer *pb_sel_ids_buf = nullptr;
  const MetalBuffer *pb_sel_scores_buf = nullptr;
  const MetalBuffer *pb_sel_probs_buf = nullptr;
  const MetalBuffer *pb_sel_proj_buf = nullptr;
  std::deque<PackedDraftProfile> packed_cache_;
  std::vector<float> selector, predecessor, successor;
  Profile profile, cpu_profile, tree_profile, tree_w8_profile;
  struct TierProfileSet {
    bool initialized = false;
    Profile profile, tree_profile;
    U64 keyed_sampling_offset = 0;
    std::vector<FusedProfile> fused_profiles;
    std::vector<FusedProfile> tree_fused_profiles;
  };
  bool narrow_vocab_eligible = false;
  bool tree_draft_enabled = false;
  std::array<TierProfileSet, 2> narrow_tier_sets_;
  struct TreeAheadPair {
    U32 ctx_cap = 0;
    Profile trunk_profile;
    Profile patch_profile;
    U64 patch_params_offset = 0;
    U64 copy_params_offset = 0;
    U32 num_patches = 0;
    Ref patch_entries_ref{};
  };
  std::array<TreeAheadPair, 2> tree_ahead_pairs_;
  std::array<Profile, 3> tree_ahead_heads_;
  Ref ahead_status_ref_{};
  bool tree_ahead_bound_ = false;
  U32 tree_ahead_verify_max_rows_ = 16U;

  [[nodiscard]] bool keep_rope_anchor_for(U32 max_next_pos) const noexcept {
    if (max_next_pos == 0U || max_next_pos > max_context) {
      return false;
    }
    const U32 first = first_context_row(max_next_pos);
    if (first < cached_begin) {
      return false;
    }
    const U32 ring_cap = std::min(max_context, config.sliding_window);
    const U32 native_cap = config.max_position_embeddings;
    if (max_next_pos <= native_cap) {
      return rope_base == 0U;
    }
    const U32 horizon = std::min<U32>(
        kLocalRopeReanchorHorizon,
        std::max<U32>(native_cap, 2U * std::max<U32>(1U, ring_cap)));
    return (rope_base != 0U) && (first >= rope_base) &&
           (max_next_pos >= rope_base) &&
           ((max_next_pos - rope_base) <= horizon);
  }

  void install_profile_icb(Profile &installed) {
    if (context.capabilities().profile.compute_icb_eligible)
      installed.icb.emplace(context.prepare_icb_profile(
          installed.plan.key(), {.plan = &installed.plan,
                                 .bindings = installed.bindings,
                                 .parameters = &installed.parameters}));
  }
  TierProfileSet &ensure_narrow_tier_set(DFlashVocabTier tier) {
    const std::size_t idx = (tier == DFlashVocabTier::Tier1) ? 0U : 1U;
    auto &ts = narrow_tier_sets_[idx];
    if (ts.initialized)
      return ts;
    ts.profile = compile(true, ts.keyed_sampling_offset, tier);
    install_profile_icb(ts.profile);
    ts.fused_profiles.reserve(fused_profiles.size());
    for (const auto &base_fp : fused_profiles) {
      ts.fused_profiles.push_back(
          compile_fused(base_fp.context_capacity, true, tier));
      install_profile_icb(ts.fused_profiles.back().profile);
    }
    if (tree_draft_enabled) {
      ts.tree_profile = compile_tree_draft(max_w, tier);
      install_profile_icb(ts.tree_profile);
      ts.tree_fused_profiles.reserve(fused_profiles.size());
      for (const auto &base_fp : fused_profiles) {
        ts.tree_fused_profiles.push_back(
            compile_fused_tree_draft(base_fp.context_capacity, max_w, tier));
        install_profile_icb(ts.tree_fused_profiles.back().profile);
      }
    }
    ts.initialized = true;
    return ts;
  }
  std::vector<ContextProfile> context_profiles;
  std::vector<FusedProfile> fused_profiles;
  std::vector<FusedProfile> fused_cpu_profiles;
  std::vector<FusedProfile> tree_fused_profiles;
  std::vector<FusedProfile> tree_fused_w8_profiles;
  struct CachedContextSlot {
    bool valid = false;
    U32 position = 0;
    U64 lo = 0;
    U64 hi = 0;
  };
  std::vector<CachedContextSlot> cached_slots;
  U32 frontier = 0;
  U32 cached_begin = 0;
  bool context_projection_pending = false;
  U32 rope_base = 0;

  U32 first_context_row(U32 position) const noexcept {
    return position >= config.sliding_window
               ? position - config.sliding_window + 1U
               : 0U;
  }

  void record_projection(U32 begin, U32 end) noexcept {
    if (frontier <= cached_begin || begin > frontier || begin < cached_begin)
      cached_begin = begin;
    const auto capacity = static_cast<U32>(cached_slots.size());
    if (end > capacity)
      cached_begin = std::max(cached_begin, end - capacity);
    frontier = end;
    context_projection_pending = false;
  }

  void invalidate_projection(U32 at = 0U) noexcept {
    cached_begin = frontier = at;
    context_projection_pending = false;
  }
  static constexpr U32 kLocalRopeReanchorHorizon = 32768U;

  void ensure_local_rope_anchor(U32 context_tokens, U32 first) noexcept {
    const U32 ring_cap = std::min(max_context, config.sliding_window);
    const U32 native_cap = config.max_position_embeddings;
    if (context_tokens <= native_cap) {
      if (rope_base != 0U) {
        rope_base = 0U;
        invalidate_projection(first);
        std::ranges::fill(cached_slots, CachedContextSlot{});
      }
      return;
    }
    const U32 horizon = std::min<U32>(
        kLocalRopeReanchorHorizon,
        std::max<U32>(native_cap, 2U * std::max<U32>(1U, ring_cap)));
    const bool need_reanchor =
        (rope_base == 0U) || (first < rope_base) ||
        (context_tokens < rope_base) ||
        (context_tokens - rope_base > horizon);
    if (need_reanchor) {
      const U32 new_base =
          (ring_cap > 0U) ? ((first / ring_cap) * ring_cap) : first;
      if (new_base != rope_base) {
        rope_base = new_base;
        invalidate_projection(first);
        std::ranges::fill(cached_slots, CachedContextSlot{});
      }
    }
  }
  bool mxfp4_nax_active() const {
    return mxfp4_nax_cache && mxfp4_nax_cache->active();
  }
  bool affine_nax_draft_active() const {
    return affine_nax_draft_cache && affine_nax_draft_cache->active();
  }
  bool bf16_nax_enabled = false;
  bool exact_rope_enabled = false;
  bool selector_nax_f32_enabled = false;
  U32 gpu_cores = 64u;
  U32 linear_split_k_target_slices = 8u;
  std::shared_ptr<DFlashBf16QkvCache> dflash_qkv_cache;
  std::shared_ptr<Mxfp4NaxCache> mxfp4_nax_cache;
  Ref f16_scratch, f16_mid, f16_row_scale, f16_ones_scale;
  std::shared_ptr<AffineNaxCache> affine_nax_head_cache;
  std::shared_ptr<AffineNaxCache> affine_nax_draft_cache;
  Ref affine_nax_xs;
  Ref fwht_rot_scratch;
  Ref ctx_sums;
  U32 draft_attn_splits = 0u;
  U32 draft_attn_splits_w8 = 0u;
  bool draft_attn_gqa4_t4 = false;
  bool draft_attn_gqa4_t16_nax = false;
  U32 draft_attn_splits_t16_nax = 0u;
  bool draft_attn_gqa8_t8_nax = false;
  U32 draft_attn_splits_gqa8_t8_nax = 0u;
  bool draft_attn_gqa4_t8_nax = false;
  U32 draft_attn_splits_gqa4_t8_nax = 0u;
  Ref draft_attn_partial_out;
  Ref draft_attn_partial_lse;
  std::shared_ptr<DFlashSpinQuantR1Cache> spinquant_r1_cache;

  DFlashPreparedProposal prepare_propose_internal(
      U32 anchor, U32 context_tokens, U32 draft_tokens,
      const SamplingCouplingKey &sampling, bool use_icb, bool inspect_tensors,
      bool cpu_selector, bool tokens_only, bool tree_mode,
      DFlashVocabTier vocab_tier = DFlashVocabTier::Full) {
    auto &p = *this;
    const auto &c = p.config;
    const float temperature = sampling.temperature;
    const U64 seed = sampling.seed;
    if (anchor >= c.vocabulary_size || !context_tokens ||
        context_tokens > p.max_context || !draft_tokens ||
        draft_tokens >= p.max_w ||
        (p.max_w <= 8u && draft_tokens + 1 > c.block_size) ||
        !std::isfinite(temperature) || temperature < 0)
      throw std::invalid_argument("DFlash proposal request invalid");
    const bool use_tree_w8 =
        tree_mode && (draft_tokens + 1U <= 8U) && p.tree_w8_profile.icb.has_value();
    if (tree_mode && !(use_tree_w8 ? p.tree_w8_profile.icb.has_value()
                                   : p.tree_profile.icb.has_value()))
      throw std::logic_error("DFlash tree draft profile unavailable");

    if (p.context_projection_pending)
      p.invalidate_projection();
    const bool use_epoch_fast_path = (p.target_epoch != 0 && !inspect_tensors);
    if (use_epoch_fast_path) {
      if (p.cached_epoch != 0 && p.cached_epoch != p.target_epoch) {
        p.invalidate_projection();
      }
      p.cached_epoch = p.target_epoch;
    }
    if (context_tokens < p.frontier)
      throw std::invalid_argument("DFlash context rewound without reset");

    U32 width = draft_tokens + 1;
    DFlashPreparedProposal prep;
    prep.anchor = anchor;
    prep.context_tokens = context_tokens;
    prep.draft_tokens = draft_tokens;
    prep.width = width;
    prep.sampling = sampling;
    prep.sampling.contract = p.sampling_contract;
    if (p.sampling_contract == SamplingContract::PositionCoupledV1) {
      prep.sampling.purpose = target_sampling_purpose;
    }
    prep.inspect_tensors = inspect_tensors;
    prep.cpu_selector = cpu_selector;
    prep.tokens_only = tokens_only;
    prep.tree_mode = tree_mode;
    auto &result = prep.partial;
    const U32 first = p.first_context_row(context_tokens);
    p.ensure_local_rope_anchor(context_tokens, first);
    if (p.cached_begin > first)
      p.invalidate_projection(first);
    const U32 local_ctx = context_tokens - p.rope_base;
    const U64 row_bytes = p.feature_row_bytes;
    const U32 cache_cap = U32(p.cached_slots.size());
    const auto physical_row = [&](U32 pos) -> U32 {
      return p.feature_ring_rows ? (pos % p.feature_ring_rows) : pos;
    };

    if (!use_epoch_fast_path && p.frontier > first && cache_cap > 0 &&
        row_bytes > 0) {
      const U32 verify_end = std::min(p.frontier, context_tokens);
      for (U32 pos = first; pos < verify_end; ++pos) {
        const auto &slot = p.cached_slots[pos % cache_cap];
        const U32 phys = physical_row(pos);
        const auto row_span = p.features.buffer->view(
            p.features.offset + U64(phys) * row_bytes, row_bytes);
        const auto [lo, hi] = hash_feature_row(row_span);
        if (!slot.valid || slot.position != pos || slot.lo != lo ||
            slot.hi != hi) {
          p.frontier = pos;
          break;
        }
      }
    }

    U32 begin = std::max(first, p.frontier);
    result.context_rows_projected = context_tokens - begin;
    result.context_rows_reused = begin - first;

    const auto record_crc_range = [&](U32 start_pos, U32 count) {
      if (!use_epoch_fast_path && cache_cap > 0 && row_bytes > 0) {
        for (U32 r = 0; r < count; ++r) {
          const U32 pos = start_pos + r;
          const U32 phys = physical_row(pos);
          const auto row_span = p.features.buffer->view(
              p.features.offset + U64(phys) * row_bytes, row_bytes);
          const auto [lo, hi] = hash_feature_row(row_span);
          p.cached_slots[pos % cache_cap] = {true, pos, lo, hi};
        }
      }
    };

    const bool use_narrow_tier =
        (!tree_mode || is_q4_35b_dflash_cfg(p.config) ||
         is_muse15_dflash_cfg(p.config)) &&
        !cpu_selector && !inspect_tensors && p.narrow_vocab_eligible &&
        vocab_tier != DFlashVocabTier::Full;
    TierProfileSet *narrow_set =
        use_narrow_tier ? &p.ensure_narrow_tier_set(vocab_tier) : nullptr;
    auto &fused_table =
        tree_mode
            ? (use_tree_w8 ? p.tree_fused_w8_profiles
                           : (narrow_set ? narrow_set->tree_fused_profiles
                                         : p.tree_fused_profiles))
            : (cpu_selector ? p.fused_cpu_profiles
                            : (narrow_set ? narrow_set->fused_profiles
                                          : p.fused_profiles));
    const U32 max_fused_cap =
        fused_table.empty() ? 0U : fused_table.back().context_capacity;
    while (begin < context_tokens &&
           (context_tokens - begin > max_fused_cap || max_fused_cap == 0U)) {
      const U32 remaining = context_tokens - begin;
      U32 count = std::min({1024U, remaining, c.sliding_window});
      p.context_projection_pending = true;
      auto [submission, capacity] =
          p.update_context(count, begin, begin - p.rope_base, use_icb);
      result.submission.timing.gpu_ms += submission.timing.gpu_ms;
      result.submission.dispatch_count += submission.dispatch_count;
      result.context_rows_launched += capacity;
      record_crc_range(begin, count);
      p.record_projection(begin, begin + count);
      begin += count;
    }

    std::array<U32, 16> tokens{};
    tokens.fill(c.mask_token_id);
    tokens[0] = anchor;
    p.tokens_buf->write(
        std::as_bytes(std::span(tokens).first(use_tree_w8 ? 8U : p.max_w)));

    SelectorParams selector_params{
        .vocab = c.vocabulary_size,
        .hidden = c.hidden_size,
        .rank = c.selector_rank,
        .top_k = c.selector_top_k,
        .blocks =
            U32((U64(c.vocabulary_size) + selector_chunk - 1) / selector_chunk),
        .groups = U32((U64(c.vocabulary_size) + selector_chunk * 32 - 1) /
                      (selector_chunk * 32)),
        .width = width,
        .anchor = anchor,
        .position = context_tokens,
        .temperature = temperature};
    for (U32 t = 0; t < draft_tokens; ++t)
      selector_params.uniforms[t] =
          float(candidate_selector_uniform(seed, U64(context_tokens) + t));

    if (begin < context_tokens) {
      const U32 rem = context_tokens - begin;
      auto found =
          std::find_if(fused_table.begin(), fused_table.end(),
                       [rem](const Impl::FusedProfile &fp) {
                         return rem <= fp.context_capacity;
                       });
      if (found == fused_table.end())
        throw std::out_of_range("DFlash fused context update capacity");
      auto &fp = *found;
      auto &fprof = fp.profile;
      const U64 gather_base_off = fp.gather_ring_offset - 12ULL;
      const U32 local_begin = begin - p.rope_base;
      for (std::size_t idx = 0; idx < fp.context_patch_count; ++idx) {
        const auto &patch = fprof.patches[idx];
        const U32 value =
            patch.position
                ? ((patch.offset == gather_base_off) ? begin : local_begin)
                : rem * patch.multiplier;
        std::memcpy(fprof.parameter_data.data() + patch.offset + patch.word * 4,
                    &value, 4);
      }
      std::memcpy(fprof.parameter_data.data() + fp.gather_ring_offset,
                  &p.feature_ring_rows, 4);
      for (std::size_t idx = fp.context_patch_count; idx < fprof.patches.size();
           ++idx) {
        const auto &patch = fprof.patches[idx];
        const U32 value = patch.position ? local_ctx : width * patch.multiplier;
        std::memcpy(fprof.parameter_data.data() + patch.offset + patch.word * 4,
                    &value, 4);
      }
      if (!cpu_selector) {
        std::memcpy(fprof.parameter_data.data() + fprof.sampling_offset,
                    &selector_params, sizeof(selector_params));
        if (!tree_mode &&
            p.sampling_contract == SamplingContract::PositionCoupledV1) {
          SelectorPositionKey key = make_selector_position_key(
              prep.sampling, U64(context_tokens) + 1ULL);
          key.pad = (tokens_only && !inspect_tensors) ? 1U : 0U;
          std::memcpy(fprof.parameter_data.data() + fp.keyed_sampling_offset,
                      &key, sizeof(key));
        }
      }
      fprof.parameters.write("step", fprof.parameter_data);
      record_crc_range(begin, rem);
      result.context_rows_launched += fp.context_capacity;
      prep.context_projection_begin = begin;
      p.context_projection_pending = true;
      result.short_matrix_calls = fprof.short_matrix_calls;
      result.short_lane_calls = fprof.short_lane_calls;
      prep.execution_profile = &fprof;
      if (use_icb && fprof.icb) {
        prep.icb = &(*fprof.icb);
      }
      return prep;
    }

    auto &profile = tree_mode
                        ? (use_tree_w8
                               ? p.tree_w8_profile
                               : (narrow_set ? narrow_set->tree_profile
                                             : p.tree_profile))
                        : (cpu_selector ? p.cpu_profile
                                        : (narrow_set ? narrow_set->profile
                                                      : p.profile));
    const U64 active_keyed_off =
        narrow_set ? narrow_set->keyed_sampling_offset : p.keyed_sampling_offset;
    for (const auto &patch : profile.patches) {
      U32 value = patch.position ? local_ctx : width * patch.multiplier;
      std::memcpy(profile.parameter_data.data() + patch.offset + patch.word * 4,
                  &value, 4);
    }
    if (!cpu_selector)
      std::memcpy(profile.parameter_data.data() + profile.sampling_offset,
                  &selector_params, sizeof(selector_params));
    if (!tree_mode && !cpu_selector &&
        p.sampling_contract == SamplingContract::PositionCoupledV1) {
      SelectorPositionKey key =
          make_selector_position_key(prep.sampling, U64(context_tokens) + 1ULL);
      key.pad = (tokens_only && !inspect_tensors) ? 1U : 0U;
      std::memcpy(profile.parameter_data.data() + active_keyed_off, &key,
                  sizeof(key));
    }
    profile.parameters.write("step", profile.parameter_data);
    result.short_matrix_calls = profile.short_matrix_calls;
    result.short_lane_calls = profile.short_lane_calls;
    prep.execution_profile = &profile;
    if (use_icb && profile.icb) {
      prep.icb = &(*profile.icb);
    }
    return prep;
  }
};
std::atomic<U64> DFlashForward::Impl::next_owner_id_{1ULL};
DFlashForward::DFlashForward(
    const MetalContext &context, const MaterializedModel &weights,
    DFlash2ModelConfig config, U32 max_context,
    const MaterializedWeightView &embedding, const MaterializedWeightView &head,
    const MetalBuffer &features, const std::filesystem::path &directory,
    LinearNumericPolicy linear_policy, SamplingContract sampling_contract,
    std::optional<std::filesystem::path> target_rotation_basis_path)
    : impl_(std::make_unique<Impl>(context, weights, std::move(config),
                                   max_context, embedding, head, features,
                                   directory, linear_policy, sampling_contract,
                                   std::move(target_rotation_basis_path))) {}
DFlashForward::~DFlashForward() = default;
const DFlash2ModelConfig &DFlashForward::config() const {
  return impl_->config;
}
void DFlashForward::set_target_feature_epoch(U64 epoch) noexcept {
  impl_->target_epoch = epoch;
}
U64 DFlashForward::target_feature_epoch() const noexcept {
  return impl_->target_epoch;
}
void DFlashForward::set_target_feature_ring(U32 ring_rows) {
  auto &p = *impl_;
  if (ring_rows != 0) {
    const U32 min_rows = std::min(p.max_context, p.config.sliding_window);
    if (ring_rows < min_rows ||
        (p.feature_row_bytes > 0 &&
         U64(ring_rows) * p.feature_row_bytes > p.features.bytes))
      throw std::invalid_argument("DFlash feature_ring_rows out of bounds");
  }
  if (p.feature_ring_rows != ring_rows) {
    p.feature_ring_rows = ring_rows;
    p.invalidate_projection();
    p.rope_base = 0;
    p.cached_epoch = 0;
    std::ranges::fill(p.cached_slots, Impl::CachedContextSlot{});
  }
}
U32 DFlashForward::target_feature_ring() const noexcept {
  return impl_->feature_ring_rows;
}
QwenProfileDescription DFlashForward::inspect_profile() const {
  const auto &p = impl_->profile;
  QwenProfileDescription out{.capacity = p.capacity,
                             .dispatch_count = p.plan.dispatch_count(),
                             .barrier_count = p.plan.barrier_count()};
  out.numeric_contract_id = p.numeric_contract_id;
  out.sampling_contract_id =
      std::string(sampling_contract_name(impl_->sampling_contract));
  for (const auto &r : p.weight_routes)
    out.weights.push_back(
        {r.stage, r.object, r.format, r.library, r.function, r.family, r.source,
         r.fallback_reason, r.n, r.k, r.t, r.grid, r.threads,
         r.numeric_contract_id, r.row_exact_group, r.row_exact_eligible});
  return out;
}
std::vector<QwenStageTiming> DFlashForward::profile_stages() {
  auto &p = *impl_;
  if (!p.profile.icb)
    throw std::logic_error("draft stage diagnosis requires recorded ICB");
  std::vector<QwenStageTiming> timings;
  for (const auto &stage : p.profile.stages) {
    const auto run = p.context.replay_icb(*p.profile.icb, stage.name);
    timings.push_back({stage.name, run.timing.gpu_ms, run.timing.wall_ms,
                       run.dispatch_count});
  }
  return timings;
}
bool DFlashForward::supports_narrow_vocab() const noexcept {
  return impl_->narrow_vocab_eligible;
}
bool DFlashForward::supports_tree_draft() const noexcept {
  return impl_->tree_profile.icb.has_value();
}

void DFlashForward::bind_q4_tree_draft_ahead(
    const DFlashTreeAheadInputs &inputs) {
  auto &p = *impl_;
  if (p.tree_ahead_bound_) {
    return;
  }
  const bool cfg_ok =
      (is_q4_35b_dflash_cfg(p.config) && p.max_w == 8U) ||
      (is_muse15_dflash_cfg(p.config) && p.max_w == 16U);
  if (!cfg_ok || !p.tree_draft_enabled ||
      !p.context.capabilities().profile.compute_icb_eligible ||
      inputs.verifier_meta == nullptr || inputs.verifier_licensed == nullptr ||
      inputs.accepted_path_slots == nullptr || inputs.verify_features == nullptr ||
      inputs.verify_features_bytes == 0ULL || inputs.verify_max_rows == 0U) {
    return;
  }
  const U32 feature_width = p.h * U32(p.config.target_layer_ids.size());
  if (p.feature_row_bytes > 0ULL &&
      inputs.verify_features_bytes <
          mul(U64(inputs.verify_max_rows), p.feature_row_bytes)) {
    throw std::invalid_argument(
        "DFlash tree ahead verify_features buffer smaller than verify_max_rows");
  }

  auto status_buf = std::make_unique<MetalBuffer>(p.context.make_buffer(16ULL));
  status_buf->zero();
  p.ahead_status_ref_ = Ref{status_buf.get(), 0ULL, status_buf->size()};
  p.buffers.push_back(std::move(status_buf));
  p.tree_ahead_verify_max_rows_ = inputs.verify_max_rows;

  const std::string key_suffix =
      ".oid" + std::to_string(p.owner_id) +
      (p.sampling_contract == SamplingContract::PositionCoupledV1
           ? ".position-coupled-v1"
           : "") +
      std::string(p.linear_policy == LinearNumericPolicy::RowExactPortableV1
                      ? ".linear-row-exact-v1"
                      : "") +
      p.plan_key_suffix();

  constexpr std::array<U32, 2> kCaps{8U, 16U};
  for (std::size_t idx = 0; idx < kCaps.size(); ++idx) {
    const U32 ctx_cap = kCaps[idx];
    auto &pa = p.tree_ahead_pairs_[idx];
    pa.ctx_cap = ctx_cap;
    {
      Encoder e(p.context, p.directory, ctx_cap,
                "dflash.tree.ahead.trunk.ctx" + std::to_string(ctx_cap) +
                    key_suffix);
      (void)p.encode_context_body(e, ctx_cap, /*skip_gather=*/true);
      const std::size_t ctx_patches = e.profile.patches.size();
      e.clear_dynamic_parameter_cache();
      e.profile.capacity = p.max_w;
      p.encode_backbone_trunk(e);
      pa.trunk_profile = e.finish();
      p.install_profile_icb(pa.trunk_profile);

      std::vector<DraftAheadPatchEntryHost> entries;
      entries.reserve(pa.trunk_profile.patches.size());
      for (std::size_t pi = 0; pi < pa.trunk_profile.patches.size(); ++pi) {
        const auto &patch = pa.trunk_profile.patches[pi];
        const U64 byte_off = patch.offset + U64(patch.word) * 4ULL;
        if ((byte_off & 3ULL) != 0ULL) {
          throw std::logic_error("DFlash trunk parameter patch not 4B aligned");
        }
        const U32 word_off = U32(byte_off >> 2ULL);
        if (pi < ctx_patches) {
          entries.push_back({.word_offset = word_off,
                             .kind = patch.position ? 1U : 0U,
                             .mult = patch.position ? 1U : patch.multiplier,
                             .pad = 0U});
        } else if (patch.position) {
          entries.push_back({.word_offset = word_off,
                             .kind = 2U,
                             .mult = 1U,
                             .pad = 0U});
        }
      }
      if (entries.empty()) {
        entries.push_back({});
        pa.num_patches = 0U;
      } else {
        pa.num_patches = U32(entries.size());
      }
      auto entries_buf = std::make_unique<MetalBuffer>(
          p.context.upload(pod_span_bytes<DraftAheadPatchEntryHost>(entries)));
      pa.patch_entries_ref =
          Ref{entries_buf.get(), 0ULL, entries_buf->size()};
      p.buffers.push_back(std::move(entries_buf));
    }

    {
      Encoder e(p.context, p.directory, ctx_cap,
                "dflash.tree.ahead.patch.ctx" + std::to_string(ctx_cap) +
                    key_suffix);
      e.begin_stage("draft_ahead_patch");
      const DraftAheadParamsHost init_pp{
          .max_ctx_cap = ctx_cap,
          .local_base_pos = 0U,
          .slot_offset = 0U,
          .mask_token_id = p.config.mask_token_id,
          .draft_width = p.max_w,
          .num_patches = pa.num_patches,
          .vocab_size = p.config.vocabulary_size,
          .pad = 0U};
      const auto &trunk_param_buf = pa.trunk_profile.parameters.backing_buffer();
      auto &prep_disp = e.emit(
          "dflash_forward", "omlx_m5_draft_ahead_prepare_and_patch",
          {.width = 32U, .height = 1U}, {.width = 32U},
          {Ref{inputs.verifier_meta, 0ULL, inputs.verifier_meta->size()},
           Ref{inputs.verifier_licensed, 0ULL, inputs.verifier_licensed->size()},
           pa.patch_entries_ref,
           Ref{&trunk_param_buf, 0ULL, trunk_param_buf.size()},
           p.get("tokens"),
           p.ahead_status_ref_});
      pa.patch_params_offset = e.dynamic(prep_disp, 6U, pod_bytes(init_pp));

      const DraftAheadCopyParamsHost init_cp{
          .feature_width = feature_width,
          .max_ctx_cap = ctx_cap,
          .slot_offset = 0U,
          .max_src_rows = inputs.verify_max_rows};
      const Ref vf_ref{inputs.verify_features, inputs.verify_features_offset,
                       inputs.verify_features_bytes};
      const Ref ap_ref{inputs.accepted_path_slots, 0ULL,
                       inputs.accepted_path_slots->size()};
      if ((feature_width & 7U) == 0U) {
        const U32 vec_width = feature_width >> 3U;
        const U32 grid_x = ((vec_width + 127U) / 128U) * 128U;
        auto &cp_disp = e.emit(
            "dflash_forward", "omlx_m5_draft_ahead_copy_features_vec8",
            {.width = grid_x, .height = ctx_cap}, {.width = 128U},
            {vf_ref, ap_ref, p.ahead_status_ref_, p.get("context_input")});
        pa.copy_params_offset = e.dynamic(cp_disp, 4U, pod_bytes(init_cp));
      } else {
        auto &cp_disp = e.emit(
            "dflash_forward", "omlx_m5_draft_ahead_copy_features",
            {.width = U64(ctx_cap) * feature_width}, {.width = 128U},
            {vf_ref, ap_ref, p.ahead_status_ref_, p.get("context_input")});
        pa.copy_params_offset = e.dynamic(cp_disp, 4U, pod_bytes(init_cp));
      }
      pa.patch_profile = e.finish();
      p.install_profile_icb(pa.patch_profile);
    }
  }

  constexpr std::array<DFlashVocabTier, 3> kTiers{
      DFlashVocabTier::Full, DFlashVocabTier::Tier1, DFlashVocabTier::Tier2};
  for (std::size_t ti = 0; ti < kTiers.size(); ++ti) {
    const DFlashVocabTier tier = kTiers[ti];
    if (tier != DFlashVocabTier::Full && !p.narrow_vocab_eligible) {
      continue;
    }
    Encoder e(p.context, p.directory, p.max_w,
              "dflash.tree.ahead.head" +
                  std::string(vocab_tier_plan_suffix(tier)) + key_suffix);
    e.begin_stage("draft_head");
    (void)p.encode_backbone_head(e, /*gpu_selector=*/true,
                                 /*skip_selector_finish=*/true, tier);
    p.tree_ahead_heads_[ti] = e.finish();
    p.install_profile_icb(p.tree_ahead_heads_[ti]);
  }
  p.tree_ahead_bound_ =
      p.tree_ahead_heads_[0].icb.has_value() &&
      p.tree_ahead_pairs_[0].patch_profile.icb.has_value() &&
      p.tree_ahead_pairs_[0].trunk_profile.icb.has_value() &&
      p.tree_ahead_pairs_[1].patch_profile.icb.has_value() &&
      p.tree_ahead_pairs_[1].trunk_profile.icb.has_value();
}

bool DFlashForward::supports_tree_draft_ahead() const noexcept {
  return impl_->tree_ahead_bound_;
}

bool DFlashForward::will_keep_rope_anchor_for(
    U32 max_next_pos) const noexcept {
  return impl_->keep_rope_anchor_for(max_next_pos);
}

DFlashPreparedTreeAhead DFlashForward::prepare_tree_draft_ahead(
    U32 max_new_rows, U32 base_pos, U32 slot_offset) {
  auto &p = *impl_;
  if (!p.tree_ahead_bound_) {
    throw std::logic_error("DFlash tree draft ahead not bound");
  }
  if (base_pos < p.rope_base) {
    throw std::invalid_argument("DFlash tree draft ahead base_pos < rope_base");
  }
  const std::size_t idx = (max_new_rows <= 8U) ? 0U : 1U;
  auto &pa = p.tree_ahead_pairs_[idx];
  const U32 local_base_pos = base_pos - p.rope_base;
  const U32 feature_width = p.h * U32(p.config.target_layer_ids.size());

  const DraftAheadParamsHost pp{
      .max_ctx_cap = pa.ctx_cap,
      .local_base_pos = local_base_pos,
      .slot_offset = slot_offset,
      .mask_token_id = p.config.mask_token_id,
      .draft_width = p.max_w,
      .num_patches = pa.num_patches,
      .vocab_size = p.config.vocabulary_size,
      .pad = 0U};
  const DraftAheadCopyParamsHost cp{
      .feature_width = feature_width,
      .max_ctx_cap = pa.ctx_cap,
      .slot_offset = slot_offset,
      .max_src_rows = p.tree_ahead_verify_max_rows_};
  std::memcpy(pa.patch_profile.parameter_data.data() + pa.patch_params_offset,
              &pp, sizeof(pp));
  std::memcpy(pa.patch_profile.parameter_data.data() + pa.copy_params_offset,
              &cp, sizeof(cp));
  pa.patch_profile.parameters.write("step", pa.patch_profile.parameter_data);
  return DFlashPreparedTreeAhead{
      .patch_icb = &(*pa.patch_profile.icb),
      .trunk_icb = &(*pa.trunk_profile.icb),
      .ctx_cap = pa.ctx_cap};
}

MetalIcbProfile *DFlashForward::tree_draft_head_icb(
    DFlashVocabTier tier) noexcept {
  auto &p = *impl_;
  if (!p.tree_ahead_bound_) {
    return nullptr;
  }
  std::size_t ti = 0U;
  if (p.narrow_vocab_eligible) {
    if (tier == DFlashVocabTier::Tier1) {
      ti = 1U;
    } else if (tier == DFlashVocabTier::Tier2) {
      ti = 2U;
    }
  }
  if (!p.tree_ahead_heads_[ti].icb.has_value()) {
    ti = 0U;
  }
  return p.tree_ahead_heads_[ti].icb.has_value()
             ? &(*p.tree_ahead_heads_[ti].icb)
             : nullptr;
}

void DFlashForward::record_ahead_projection(U32 begin, U32 end) noexcept {
  auto &p = *impl_;
  p.record_projection(begin, end);
  if (p.target_epoch != 0ULL) {
    p.cached_epoch = p.target_epoch;
  }
}

DFlashPreparedProposal DFlashForward::prepare_propose_tree_draft(
    U32 anchor, U32 context_tokens, const SamplingCouplingKey &sampling,
    bool use_icb, bool in_thinking_phase, DFlashVocabTier vocab_tier) {
  auto &p = *impl_;
  const auto &c = p.config;
  // [MODEL:Qwen3.8-27B] Stage 8 (WI8.1): Use w=8 fast track only during active
  // thinking phase at T>=0.4; switch to w=16 immediately after </think> closes.
  const bool w16_switch_disabled = dflash_think_w16_switch_disabled();
  const bool use_w8 = (p.max_w > 8U) && !dflash_dual_width_disabled(c) &&
                      (sampling.temperature >= 0.4F) &&
                      (w16_switch_disabled || in_thinking_phase) &&
                      p.tree_w8_profile.icb.has_value();
  const U32 target_depth = is_q27b_dflash_cfg(c) ? q27b_tree_draft_depth()
                                                 : (c.block_size - 1U);
  const U32 cap_w = use_w8 ? 8U : p.max_w;
  const U32 draft_tokens = std::min(target_depth, cap_w - 1U);
  return p.prepare_propose_internal(anchor, context_tokens, draft_tokens,
                                    sampling, use_icb,
                                    /*inspect_tensors=*/false,
                                    /*cpu_selector=*/false,
                                    /*tokens_only=*/true,
                                    /*tree_mode=*/true, vocab_tier);
}

DFlashPreparedProposal DFlashForward::prepare_propose(
    U32 anchor, U32 context_tokens, U32 draft_tokens,
    const SamplingCouplingKey &sampling, bool use_icb, bool inspect_tensors,
    bool cpu_selector, bool tokens_only, DFlashVocabTier vocab_tier) {
  return impl_->prepare_propose_internal(anchor, context_tokens, draft_tokens,
                                         sampling, use_icb, inspect_tensors,
                                         cpu_selector, tokens_only,
                                         /*tree_mode=*/false, vocab_tier);
}



DFlash2DraftResult DFlashForward::finish_propose(
    DFlashPreparedProposal &&prep, bool already_executed,
    MetalSubmission batched_submission) {
  auto &p = *impl_;
  const auto &c = p.config;
  const U32 width = prep.width;
  const U32 draft_tokens = prep.draft_tokens;
  const U32 anchor = prep.anchor;
  const U32 context_tokens = prep.context_tokens;
  SamplingCouplingKey sampling_key = prep.sampling;
  sampling_key.contract = p.sampling_contract;
  if (p.sampling_contract == SamplingContract::PositionCoupledV1) {
    sampling_key.purpose = target_sampling_purpose;
  }
  const bool inspect_tensors = prep.inspect_tensors;
  const bool cpu_selector = prep.cpu_selector;
  const bool tokens_only = prep.tokens_only && !inspect_tensors;
  const bool tree_mode = prep.tree_mode;
  const auto &exec_profile =
      prep.execution_profile
          ? *static_cast<const Profile *>(prep.execution_profile)
          : (tree_mode ? ((width <= 8U && p.tree_w8_profile.icb.has_value())
                              ? p.tree_w8_profile
                              : p.tree_profile)
                       : (cpu_selector ? p.cpu_profile : p.profile));
  DFlash2DraftResult result = std::move(prep.partial);
  MetalSubmission proposal;
  if (already_executed) {
    proposal = batched_submission;
  } else if (prep.icb) {
    proposal = p.context.replay_icb(*prep.icb);
  } else {
    const std::array calls = {
        MetalCommandInvocation{.plan = &exec_profile.plan,
                               .bindings = exec_profile.bindings,
                               .parameters = &exec_profile.parameters}};
    proposal = p.context.execute_batch(calls);
  }
  if (p.context_projection_pending)
    p.record_projection(prep.context_projection_begin, context_tokens);
  result.submission.timing.gpu_ms += proposal.timing.gpu_ms;
  result.submission.dispatch_count += proposal.dispatch_count;
  if (tree_mode) {
    result.gpu_selector = true;
  } else {
    if (inspect_tensors || cpu_selector) {
      result.hidden =
          bf16_values(*p.get("norm").buffer, U64(width) * c.hidden_size);
      result.logits =
          bf16_values(*p.get("logits").buffer, U64(width) * c.vocabulary_size);
      result.host_read_bytes +=
          U64(width) * (c.hidden_size + c.vocabulary_size) * 2;
    }
    if (cpu_selector) {
    result.host_read_bytes += p.ensure_cpu_selector();
    for (U32 t = 1; t < width; ++t) {
      CandidateRow row;
      row.token_ids.resize(c.vocabulary_size);
      std::iota(row.token_ids.begin(), row.token_ids.end(), 0);
      const auto logits =
          std::span(result.logits)
              .subspan(U64(t) * c.vocabulary_size, c.vocabulary_size);
      std::partial_sort(
          row.token_ids.begin(), row.token_ids.begin() + c.selector_top_k,
          row.token_ids.end(), [&](auto a, auto b) {
            return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
          });
      row.token_ids.resize(c.selector_top_k);
      for (auto id : row.token_ids)
        row.unary_scores.push_back(logits[id]);
      row.projected_hidden.resize(c.selector_rank);
      for (U32 r = 0; r < c.selector_rank; ++r)
        for (U32 f = 0; f < c.hidden_size; ++f)
          row.projected_hidden[r] =
              std::fma(p.selector[U64(r) * c.hidden_size + f],
                       result.hidden[U64(t) * c.hidden_size + f],
                       row.projected_hidden[r]);
      result.candidate_rows.push_back(std::move(row));
    }
    result.selection = select_candidate_path(
        anchor, result.candidate_rows, p.predecessor, p.successor,
        c.vocabulary_size, c.selector_rank, sampling_key,
        U64(context_tokens) +
            U64(p.sampling_contract == SamplingContract::PositionCoupledV1));
  } else {
    const auto view_buf = [&](const MetalBuffer *buf, U64 offset, U64 bytes) {
      result.host_read_bytes += bytes;
      return buf->view(offset, bytes);
    };
    U32 needs_fallback = 0;
    const auto flag = view_buf(p.sel_fallback_buf, 0, 4);
    std::memcpy(&needs_fallback, flag.data(), 4);
    if (needs_fallback) {
      result.compact_cpu_fallback = true;
      result.host_read_bytes += p.ensure_cpu_selector();
      const auto ids = view_buf(p.sel_ids_buf, U64(c.selector_top_k) * 4,
                                U64(draft_tokens) * c.selector_top_k * 4);
      const auto scores = view_buf(p.sel_scores_buf, U64(c.selector_top_k) * 4,
                                   U64(draft_tokens) * c.selector_top_k * 4);
      const auto projected =
          view_buf(p.sel_proj_buf, U64(c.selector_rank) * 4,
                   U64(draft_tokens) * c.selector_rank * 4);
      for (U32 t = 0; t < draft_tokens; ++t) {
        CandidateRow row;
        row.token_ids.resize(c.selector_top_k);
        row.unary_scores.resize(c.selector_top_k);
        row.projected_hidden.resize(c.selector_rank);
        std::memcpy(row.token_ids.data(),
                    ids.data() + U64(t) * c.selector_top_k * 4,
                    U64(c.selector_top_k) * 4);
        std::memcpy(row.unary_scores.data(),
                    scores.data() + U64(t) * c.selector_top_k * 4,
                    U64(c.selector_top_k) * 4);
        std::memcpy(row.projected_hidden.data(),
                    projected.data() + U64(t) * c.selector_rank * 4,
                    U64(c.selector_rank) * 4);
        result.candidate_rows.push_back(std::move(row));
      }
      result.selection = select_candidate_path(
          anchor, result.candidate_rows, p.predecessor, p.successor,
          c.vocabulary_size, c.selector_rank, sampling_key,
          U64(context_tokens) +
              U64(p.sampling_contract == SamplingContract::PositionCoupledV1));
    } else if (tokens_only) {
      const auto tokens = view_buf(p.sel_tokens_buf, 4, U64(draft_tokens) * 4);
      result.selection.tokens.reserve(draft_tokens);
      result.selection.steps.reserve(draft_tokens);
      for (U32 t = 0; t < draft_tokens; ++t) {
        U32 token = 0;
        std::memcpy(&token, tokens.data() + U64(t) * 4, 4);
        if (token >= c.vocabulary_size)
          throw std::runtime_error("GPU selector produced invalid token");
        const auto token_i32 = std::int32_t(token);
        result.selection.tokens.push_back(token_i32);
        result.selection.steps.push_back(SelectorStep{.token = token_i32});
      }
      result.gpu_selector = true;
    } else {
      const auto ids = view_buf(p.sel_ids_buf, U64(c.selector_top_k) * 4,
                                U64(draft_tokens) * c.selector_top_k * 4);
      const auto tokens = view_buf(p.sel_tokens_buf, 4, U64(draft_tokens) * 4);
      const auto probabilities =
          view_buf(p.sel_probs_buf, U64(c.selector_top_k) * 4,
                   U64(draft_tokens) * c.selector_top_k * 4);
      result.selection.tokens.reserve(draft_tokens);
      result.selection.steps.reserve(draft_tokens);
      for (U32 t = 0; t < draft_tokens; ++t) {
        SelectorStep step;
        U32 token = 0;
        std::memcpy(&token, tokens.data() + U64(t) * 4, 4);
        if (token >= c.vocabulary_size)
          throw std::runtime_error("GPU selector produced invalid token");
        step.token = std::int32_t(token);
        step.candidate_ids.resize(c.selector_top_k);
        step.probabilities.resize(c.selector_top_k);
        std::memcpy(step.candidate_ids.data(),
                    ids.data() + U64(t) * c.selector_top_k * 4,
                    U64(c.selector_top_k) * 4);
        std::memcpy(step.probabilities.data(),
                    probabilities.data() + U64(t) * c.selector_top_k * 4,
                    U64(c.selector_top_k) * 4);
        result.selection.tokens.push_back(step.token);
        result.selection.steps.push_back(std::move(step));
      }
      result.gpu_selector = true;
    }
  }
  }
  result.width = width;
  result.draft_dispatches = result.submission.dispatch_count;
  result.position_parallel_threads = 128;
  result.parallel_backbone = true;
  result.dynamic_convolution = true;
  result.conditional_selector = true;
  return result;
}
DFlash2DraftResult DFlashForward::propose(U32 anchor, U32 context_tokens,
                                          U32 draft_tokens,
                                          const SamplingCouplingKey &sampling,
                                          bool use_icb, bool inspect_tensors,
                                          bool cpu_selector, bool tokens_only,
                                          DFlashVocabTier vocab_tier) {
  auto prep =
      prepare_propose(anchor, context_tokens, draft_tokens, sampling, use_icb,
                      inspect_tensors, cpu_selector, tokens_only, vocab_tier);
  return finish_propose(std::move(prep), false);
}

DFlashPackedPreparedBatch DFlashForward::prepare_propose_packed_batch(
    std::span<const DFlashPackedSlotSlice> slices, bool use_icb,
    bool cpu_selector) {
  auto &p = *impl_;
  const auto &c = p.config;
  const U32 B = U32(slices.size());
  if (B < 2U || B > 8U)
    throw std::invalid_argument(
        "DFlashForward::propose_packed_batch requires 2..8 slices");
  U32 max_draft_tokens = 0U;
  for (U32 b = 0; b < B; ++b) {
    max_draft_tokens = std::max(max_draft_tokens, slices[b].draft_tokens);
  }
  const U32 slot_stride =
      (!muse15_s56_packed_fast_disabled() && c.vocabulary_size == 202048U &&
       max_draft_tokens <= 3U)
          ? 4U
          : 8U;
  const U32 total_rows = slot_stride * B;
  if (total_rows > std::min(p.max_context, 1024U))
    throw std::out_of_range(
        "DFlashForward::propose_packed_batch exceeds context buffer capacity");

  DFlashPackedPreparedBatch prep;
  prep.slices.assign(slices.begin(), slices.end());
  prep.use_icb = use_icb;
  prep.cpu_selector = cpu_selector;
  prep.slot_stride = slot_stride;
  DFlashPackedBatchResult &batch_out = prep.partial;
  batch_out.slot_results.resize(B);

  Impl::PackedBatchKey skey;
  skey.slots.reserve(B);
  skey.cpu_selector = cpu_selector;
  skey.slot_stride = std::uint8_t(slot_stride);
  DFlashVocabTier batch_tier =
      (!cpu_selector && p.narrow_vocab_eligible) ? DFlashVocabTier::Tier1
                                                 : DFlashVocabTier::Full;

  std::array<U32, 8> widths{};
  std::array<U32, 8> positions{};
  std::array<U32, 8> begins{};
  std::array<U32, 8> rems{};
  std::array<U32, 8> ctx_offs{};
  U32 total_ctx = 0U;

  for (U32 b = 0; b < B; ++b) {
    const auto &sl = slices[b];
    if (!sl.slot_draft)
      throw std::invalid_argument("DFlash packed slice missing slot_draft");
    auto &sp = *sl.slot_draft->impl_;
    if (sp.h != p.h || sp.q != p.q || sp.kv != p.kv ||
        sp.max_context != p.max_context ||
        sp.config.sliding_window != c.sliding_window ||
        sp.config.is_causal != c.is_causal ||
        sp.config.vocabulary_size != c.vocabulary_size ||
        sp.config.layer_count != c.layer_count ||
        sp.sampling_contract != p.sampling_contract ||
        sp.linear_policy != p.linear_policy)
      throw std::invalid_argument("DFlash packed slice contract mismatch");
    if (std::find(skey.slots.begin(), skey.slots.end(), &sp) !=
        skey.slots.end())
      throw std::invalid_argument("DFlash packed slice duplicate slot_draft");
    if (sl.anchor >= c.vocabulary_size || !sl.context_tokens ||
        sl.context_tokens > sp.max_context || !sl.draft_tokens ||
        sl.draft_tokens > 7 || sl.draft_tokens + 1 > c.block_size ||
        !std::isfinite(sl.sampling.temperature) ||
        sl.sampling.temperature < 0)
      throw std::invalid_argument("DFlash packed proposal request invalid");

    skey.slots.push_back(&sp);
    if (U32(sl.vocab_tier) > U32(batch_tier)) {
      batch_tier = sl.vocab_tier;
    }
    widths[b] = sl.draft_tokens + 1U;
    positions[b] = sl.context_tokens;

    if (sp.context_projection_pending)
      sp.invalidate_projection();
    const bool use_epoch_fast_path = (sp.target_epoch != 0);
    if (use_epoch_fast_path) {
      if (sp.cached_epoch != 0 && sp.cached_epoch != sp.target_epoch) {
        sp.invalidate_projection();
      }
      sp.cached_epoch = sp.target_epoch;
    }
    if (sl.context_tokens < sp.frontier)
      throw std::invalid_argument("DFlash context rewound without reset");

    auto &res = batch_out.slot_results[b];
    const U32 first = sp.first_context_row(sl.context_tokens);
    sp.ensure_local_rope_anchor(sl.context_tokens, first);
    if (sp.cached_begin > first)
      sp.invalidate_projection(first);
    positions[b] = sl.context_tokens - sp.rope_base;
    const U64 row_bytes = sp.feature_row_bytes;
    const U32 cache_cap = U32(sp.cached_slots.size());
    const auto physical_row = [&](U32 pos) -> U32 {
      return sp.feature_ring_rows ? (pos % sp.feature_ring_rows) : pos;
    };

    if (!use_epoch_fast_path && sp.frontier > first && cache_cap > 0 &&
        row_bytes > 0) {
      const U32 verify_end = std::min(sp.frontier, sl.context_tokens);
      for (U32 pos = first; pos < verify_end; ++pos) {
        const auto &cslot = sp.cached_slots[pos % cache_cap];
        const U32 phys = physical_row(pos);
        const auto row_span = sp.features.buffer->view(
            sp.features.offset + U64(phys) * row_bytes, row_bytes);
        const auto [lo, hi] = hash_feature_row(row_span);
        if (!cslot.valid || cslot.position != pos || cslot.lo != lo ||
            cslot.hi != hi) {
          sp.frontier = pos;
          break;
        }
      }
    }

    U32 begin = std::max(first, sp.frontier);
    res.context_rows_projected = sl.context_tokens - begin;
    res.context_rows_reused = begin - first;

    const auto record_crc = [&](U32 start_pos, U32 count) {
      if (!use_epoch_fast_path && cache_cap > 0 && row_bytes > 0) {
        for (U32 r = 0; r < count; ++r) {
          const U32 pos = start_pos + r;
          const U32 phys = physical_row(pos);
          const auto row_span = sp.features.buffer->view(
              sp.features.offset + U64(phys) * row_bytes, row_bytes);
          const auto [lo, hi] = hash_feature_row(row_span);
          sp.cached_slots[pos % cache_cap] = {true, pos, lo, hi};
        }
      }
    };

    while (begin < sl.context_tokens && sl.context_tokens - begin > 8U) {
      const U32 remaining = sl.context_tokens - begin;
      const U32 count = std::min({1024U, remaining, c.sliding_window});
      sp.context_projection_pending = true;
      auto [submission, capacity] =
          sp.update_context(count, begin, begin - sp.rope_base, use_icb);
      res.submission.timing.gpu_ms += submission.timing.gpu_ms;
      res.submission.dispatch_count += submission.dispatch_count;
      res.context_rows_launched += capacity;
      record_crc(begin, count);
      sp.record_projection(begin, begin + count);
      begin += count;
    }

    begins[b] = begin;
    rems[b] = sl.context_tokens - begin;
    ctx_offs[b] = total_ctx;
    total_ctx += rems[b];
  }

  skey.has_ctx = (total_ctx > 0U);
  // [MODEL:Qwen4-35B-A3B] Stage 5C verified (S1B / WI-D1): disjoint incremental
  // vocab slicing beats full-tier fallback on M5 Ultra GPU microbenchmarks
  // (+8.42%..+38.77% total, 0 Top-16 mismatches) and clean warm serve batches
  // (B=4 3xT1+1xT2: +3.48% mean / +4.80% med; B=8 7xT1+1xF: +5.56% mean / +10.73% med).
  // Default ON; rollback via OMLX_M5_DISABLE_Q4_S10_PACKED_INCREMENTAL_VOCAB=1.
  if (!cpu_selector && p.narrow_vocab_eligible &&
      (c.vocabulary_size == 248320U || c.vocabulary_size == 202048U) &&
      dflash_packed_incremental_vocab_enabled()) {
    U32 n_tier1 = 0U, n_tier2 = 0U, n_full = 0U;
    for (U32 b = 0; b < B; ++b) {
      if (slices[b].vocab_tier == DFlashVocabTier::Tier1) {
        ++n_tier1;
      } else if (slices[b].vocab_tier == DFlashVocabTier::Tier2) {
        ++n_tier2;
      } else {
        ++n_full;
      }
    }
    const U32 distinct_tiers =
        U32(n_tier1 > 0U) + U32(n_tier2 > 0U) + U32(n_full > 0U);
    if (distinct_tiers >= 2U) {
      if (n_tier1 > 0U && n_tier2 > 0U && n_full == 0U) {
        skey.vocab_tier = DFlashVocabTier::Tier1;
        skey.ext1_count = std::uint8_t(n_tier2);
        skey.ext2_count = 0;
        skey.ext1_is_full_remainder = false;
      } else if (n_tier1 > 0U && n_tier2 == 0U && n_full > 0U) {
        skey.vocab_tier = DFlashVocabTier::Tier1;
        skey.ext1_count = std::uint8_t(n_full);
        skey.ext2_count = 0;
        skey.ext1_is_full_remainder = true;
      } else if (n_tier1 == 0U && n_tier2 > 0U && n_full > 0U) {
        skey.vocab_tier = DFlashVocabTier::Tier2;
        skey.ext1_count = std::uint8_t(n_full);
        skey.ext2_count = 0;
        skey.ext1_is_full_remainder = true;
      } else {
        skey.vocab_tier = DFlashVocabTier::Tier1;
        skey.ext1_count = std::uint8_t(n_tier2 + n_full);
        skey.ext2_count = std::uint8_t(n_full);
        skey.ext1_is_full_remainder = false;
      }
    } else {
      skey.vocab_tier = batch_tier;
      skey.ext1_count = 0;
      skey.ext2_count = 0;
      skey.ext1_is_full_remainder = false;
    }
  } else {
    skey.vocab_tier = (cpu_selector || !p.narrow_vocab_eligible)
                          ? DFlashVocabTier::Full
                          : batch_tier;
    skey.ext1_count = 0;
    skey.ext2_count = 0;
    skey.ext1_is_full_remainder = false;
  }
  p.ensure_packed_workspace(B);
  auto &entry = p.acquire_packed_batch(skey);
  auto &prof = entry.profile;

  // Stage [slot_stride*B] tokens (anchor + mask tokens per slot).
  std::array<U32, 64> packed_tokens;
  packed_tokens.fill(c.mask_token_id);
  for (U32 b = 0; b < B; ++b) {
    packed_tokens[slot_stride * b] = slices[b].anchor;
  }
  p.pb_tokens_buf->write(
      std::as_bytes(std::span(packed_tokens).first(total_rows)));

  // Patch Stage A (packed context projection) dynamic parameters.
  if (skey.has_ctx) {
    for (std::size_t idx = 0; idx < entry.ctx_patch_count; ++idx) {
      const auto &patch = prof.patches[idx];
      const U32 value = patch.position ? 0U : total_ctx * patch.multiplier;
      std::memcpy(prof.parameter_data.data() + patch.offset + patch.word * 4,
                  &value, 4);
    }
    const U32 feature_width = p.h * U32(c.target_layer_ids.size());
    const U32 ring_cap = std::min(p.max_context, c.sliding_window);
    for (U32 b = 0; b < B; ++b) {
      const auto &sp = *skey.slots[b];
      const ContextGatherOffsetHost gp{.tokens = rems[b],
                                       .width = feature_width,
                                       .position = begins[b],
                                       .ring_rows = sp.feature_ring_rows,
                                       .dst_row_offset = ctx_offs[b]};
      std::memcpy(prof.parameter_data.data() + entry.gather_offsets[b], &gp,
                  sizeof(gp));
      if (!entry.ctx_append_5layer_offsets.empty()) {
        const ContextRopeAppendOffsetHost ap{
            .tokens = rems[b],
            .kv_heads = c.key_value_heads,
            .dim = c.head_dim,
            .position = begins[b] - sp.rope_base,
            .capacity = ring_cap,
            .epsilon = c.epsilon,
            .theta = c.rope_theta,
            .src_row_offset = ctx_offs[b]};
        std::memcpy(
            prof.parameter_data.data() + entry.ctx_append_5layer_offsets[b],
            &ap, sizeof(ap));
      } else {
        for (U32 layer = 0; layer < c.layer_count; ++layer) {
          const ContextRopeAppendOffsetHost ap{
              .tokens = rems[b],
              .kv_heads = c.key_value_heads,
              .dim = c.head_dim,
              .position = begins[b] - sp.rope_base,
              .capacity = ring_cap,
              .epsilon = c.epsilon,
              .theta = c.rope_theta,
              .src_row_offset = ctx_offs[b]};
          std::memcpy(
              prof.parameter_data.data() + entry.ctx_append_offsets[layer][b],
              &ap, sizeof(ap));
        }
      }
    }
  }

  // Patch Stage B (packed [8*B, H] backbone + selector) dynamic parameters.
  for (std::size_t idx = entry.ctx_patch_count; idx < prof.patches.size();
       ++idx) {
    const auto &patch = prof.patches[idx];
    const U32 value = patch.position ? 0U : total_rows * patch.multiplier;
    std::memcpy(prof.parameter_data.data() + patch.offset + patch.word * 4,
                &value, 4);
  }
  {
    const BatchedConvParamsHost cp{
        .batch_size = B,
        .hidden = p.h,
        .group_size = c.conv_group_size,
        .output_half = (slot_stride == 4U) ? 0x100U : 0U,
        .slot_widths = widths};
    for (U64 off : entry.conv_offsets) {
      std::memcpy(prof.parameter_data.data() + off, &cp, sizeof(cp));
    }
    const BatchedConvAddNormParamsHost canp{
        .batch_size = B,
        .hidden = p.h,
        .group_size = c.conv_group_size | ((slot_stride == 4U) ? 0x10000U : 0U),
        .epsilon = c.epsilon,
        .slot_widths = widths};
    for (U64 off : entry.conv_add_norm_offsets) {
      std::memcpy(prof.parameter_data.data() + off, &canp, sizeof(canp));
    }
    const BatchedQkRopeStridedParamsHost qkrp{.batch_size = B,
                                              .q_heads = c.query_heads,
                                              .kv_heads = c.key_value_heads,
                                              .dim = c.head_dim,
                                              .qkv_stride = p.q + 2U * p.kv,
                                              .epsilon = c.epsilon,
                                              .theta = c.rope_theta,
                                              .pad = (slot_stride == 4U) ? 0x100U : 0U,
                                              .slot_widths = widths,
                                              .slot_positions = positions};
    for (U64 off : entry.qk_rope_offsets) {
      std::memcpy(prof.parameter_data.data() + off, &qkrp, sizeof(qkrp));
    }
    if (!entry.rope_q_offsets.empty()) {
      const BatchedRopeParamsHost rqp{.batch_size = B,
                                      .heads = c.query_heads,
                                      .dim = c.head_dim,
                                      .pad = (slot_stride == 4U) ? 0x100U : 0U,
                                      .epsilon = c.epsilon,
                                      .theta = c.rope_theta,
                                      .slot_widths = widths,
                                      .slot_positions = positions};
      for (U64 off : entry.rope_q_offsets) {
        std::memcpy(prof.parameter_data.data() + off, &rqp, sizeof(rqp));
      }
    }
    if (!entry.rope_k_offsets.empty()) {
      const BatchedRopeParamsHost rkp{.batch_size = B,
                                      .heads = c.key_value_heads,
                                      .dim = c.head_dim,
                                      .pad = (slot_stride == 4U) ? 0x100U : 0U,
                                      .epsilon = c.epsilon,
                                      .theta = c.rope_theta,
                                      .slot_widths = widths,
                                      .slot_positions = positions};
      for (U64 off : entry.rope_k_offsets) {
        std::memcpy(prof.parameter_data.data() + off, &rkp, sizeof(rkp));
      }
    }
    for (U32 layer = 0; layer < c.layer_count; ++layer) {
      for (U32 b = 0; b < B; ++b) {
        const U64 off = entry.attn_offsets[layer][b];
        std::memcpy(prof.parameter_data.data() + off + 0U, &widths[b], 4);
        std::memcpy(prof.parameter_data.data() + off + 4U, &positions[b], 4);
        if (!entry.attn_merge_offsets.empty()) {
          const U64 moff = entry.attn_merge_offsets[layer][b];
          std::memcpy(prof.parameter_data.data() + moff + 0U, &widths[b], 4);
        }
      }
    }
    if (!cpu_selector) {
      const U32 blocks =
          U32((U64(c.vocabulary_size) + selector_chunk - 1) / selector_chunk);
      const U32 groups = U32((U64(c.vocabulary_size) + selector_chunk * 32 - 1) /
                             (selector_chunk * 32));
      std::array<SelectorParams, 8> sp_arr{};
      std::array<SelectorPositionKey, 8> keys_arr{};
      for (U32 b = 0; b < B; ++b) {
        const auto &sl = slices[b];
        SamplingCouplingKey sl_key = sl.sampling;
        sl_key.contract = p.sampling_contract;
        if (p.sampling_contract == SamplingContract::PositionCoupledV1) {
          sl_key.purpose = target_sampling_purpose;
        }
        SelectorParams sp_b{
            .vocab = c.vocabulary_size,
            .hidden = c.hidden_size,
            .rank = c.selector_rank,
            .top_k = c.selector_top_k,
            .blocks = blocks,
            .groups = groups | ((slot_stride == 4U) ? 0x80000000U : 0U),
            .width = widths[b],
            .anchor = sl.anchor,
            .position = sl.context_tokens,
            .temperature = sl_key.temperature};
        for (U32 t = 0; t < sl.draft_tokens; ++t) {
          sp_b.uniforms[t] = float(candidate_selector_uniform(
              sl_key.seed, U64(sl.context_tokens) + t));
        }
        sp_arr[b] = sp_b;
        keys_arr[b] =
            make_selector_position_key(sl_key, U64(sl.context_tokens) + 1ULL);
        keys_arr[b].pad = sl.tokens_only ? 1U : 0U;
      }
      for (U64 off : entry.selector_params_offsets) {
        std::memcpy(prof.parameter_data.data() + off, sp_arr.data(),
                    U64(B) * sizeof(SelectorParams));
      }
      if (p.sampling_contract == SamplingContract::PositionCoupledV1) {
        std::memcpy(prof.parameter_data.data() + entry.selector_keys_offset,
                    keys_arr.data(), U64(B) * sizeof(SelectorPositionKey));
      }
      if (entry.uses_multispan) {
        DFlashCompactHeadRowsParamsHost ghp{.count = U32(skey.ext1_count),
                                            .h = p.h,
                                            .pad0 = slot_stride};
        SelectorMultiSpanParamsHost msp = entry.multispan_template;
        U32 ci = 0U;
        if (skey.ext2_count > 0) {
          for (U32 b = 0; b < B; ++b) {
            if (slices[b].vocab_tier == DFlashVocabTier::Full) {
              ghp.src_slots[ci] = b;
              msp.slot_span_count[b] = 3U;
              msp.slot_compact_idx[b] = ci;
              ++ci;
            }
          }
          for (U32 b = 0; b < B; ++b) {
            if (slices[b].vocab_tier == DFlashVocabTier::Tier2) {
              ghp.src_slots[ci] = b;
              msp.slot_span_count[b] = 2U;
              msp.slot_compact_idx[b] = ci;
              ++ci;
            } else if (slices[b].vocab_tier == DFlashVocabTier::Tier1) {
              msp.slot_span_count[b] = 1U;
              msp.slot_compact_idx[b] = 0U;
            }
          }
        } else {
          for (U32 b = 0; b < B; ++b) {
            if (U32(slices[b].vocab_tier) > U32(skey.vocab_tier)) {
              ghp.src_slots[ci] = b;
              msp.slot_span_count[b] = 2U;
              msp.slot_compact_idx[b] = ci;
              ++ci;
            } else {
              msp.slot_span_count[b] = 1U;
              msp.slot_compact_idx[b] = 0U;
            }
          }
        }
        std::memcpy(prof.parameter_data.data() + entry.head_gather_offset, &ghp,
                    sizeof(ghp));
        std::memcpy(prof.parameter_data.data() +
                        entry.multispan_selector_offset,
                    &msp, sizeof(msp));
      }
    }
  }
  prof.parameters.write("step", prof.parameter_data);

  // Update each slot's context frontier & CRC cache.
  for (U32 b = 0; b < B; ++b) {
    auto &sp = *slices[b].slot_draft->impl_;
    if (rems[b] > 0U) {
      const bool use_epoch_fast_path = (sp.target_epoch != 0);
      const U64 row_bytes = sp.feature_row_bytes;
      const U32 cache_cap = U32(sp.cached_slots.size());
      if (!use_epoch_fast_path && cache_cap > 0 && row_bytes > 0) {
        for (U32 r = 0; r < rems[b]; ++r) {
          const U32 pos = begins[b] + r;
          const U32 phys =
              sp.feature_ring_rows ? (pos % sp.feature_ring_rows) : pos;
          const auto row_span = sp.features.buffer->view(
              sp.features.offset + U64(phys) * row_bytes, row_bytes);
          const auto [lo, hi] = hash_feature_row(row_span);
          sp.cached_slots[pos % cache_cap] = {true, pos, lo, hi};
        }
      }
      batch_out.slot_results[b].context_rows_launched += rems[b];
      sp.context_projection_pending = true;
    }
  }

  // Return prepared descriptor before execution so callers can chain in 1 CB.
  prep.widths = widths;
  prep.begins = begins;
  prep.rems = rems;
  prep.short_matrix_calls = prof.short_matrix_calls;
  prep.short_lane_calls = prof.short_lane_calls;
  prep.icb = (use_icb && prof.icb) ? &(*prof.icb) : nullptr;
  prep.execution_profile = &prof;
  return prep;
}

DFlashPackedBatchResult DFlashForward::finish_propose_packed_batch(
    DFlashPackedPreparedBatch &&prep, bool already_executed,
    MetalSubmission batched_submission) {
  auto &p = *impl_;
  const auto &c = p.config;
  const auto &slices = prep.slices;
  const U32 B = U32(slices.size());
  const U32 slot_stride = (prep.slot_stride == 4U) ? 4U : 8U;
  const U32 total_rows = slot_stride * B;
  const auto &widths = prep.widths;
  const auto &begins = prep.begins;
  const auto &rems = prep.rems;
  const bool use_icb = prep.use_icb;
  const bool cpu_selector = prep.cpu_selector;
  const auto &prof = *static_cast<const Profile *>(prep.execution_profile);
  DFlashPackedBatchResult batch_out = std::move(prep.partial);

  // Single CB submission for ALL B slots (packed context + 5L backbone + lm_head + selector)!
  if (already_executed) {
    batch_out.submission = std::move(batched_submission);
  } else if (use_icb && prep.icb) {
    batch_out.submission = p.context.replay_icb(*prep.icb);
  } else {
    const std::array calls = {
        MetalCommandInvocation{.plan = &prof.plan,
                               .bindings = prof.bindings,
                               .parameters = &prof.parameters}};
    batch_out.submission = p.context.execute_batch(calls);
  }

  for (U32 b = 0; b < B; ++b) {
    if (rems[b] > 0U)
      slices[b].slot_draft->impl_->record_projection(begins[b],
                                                    slices[b].context_tokens);
  }
  const double gpu_share = batch_out.submission.timing.gpu_ms / double(B);
  const double wall_share = batch_out.submission.timing.wall_ms / double(B);
  const U64 disp_share =
      std::max<U64>(1ULL, batch_out.submission.dispatch_count / B);

  if (cpu_selector) {
    const auto all_hidden =
        bf16_values(*p.pb_get("pb_norm").buffer, U64(total_rows) * c.hidden_size);
    const auto all_logits = bf16_values(*p.pb_get("pb_logits").buffer,
                                        U64(total_rows) * c.vocabulary_size);
    const U64 sel_w_bytes = p.ensure_cpu_selector();
    for (U32 b = 0; b < B; ++b) {
      const auto &sl = slices[b];
      auto &res = batch_out.slot_results[b];
      res.host_read_bytes +=
          U64(widths[b]) * (c.hidden_size + c.vocabulary_size) * 2 +
          (b == 0U ? sel_w_bytes : 0ULL);
      for (U32 t = 1; t < widths[b]; ++t) {
        const U64 grow = U64(slot_stride * b + t);
        CandidateRow row;
        row.token_ids.resize(c.vocabulary_size);
        std::iota(row.token_ids.begin(), row.token_ids.end(), 0);
        const auto logits =
            std::span(all_logits)
                .subspan(grow * c.vocabulary_size, c.vocabulary_size);
        std::partial_sort(
            row.token_ids.begin(), row.token_ids.begin() + c.selector_top_k,
            row.token_ids.end(), [&](auto a_id, auto b_id) {
              return logits[a_id] > logits[b_id] ||
                     (logits[a_id] == logits[b_id] && a_id < b_id);
            });
        row.token_ids.resize(c.selector_top_k);
        for (auto id : row.token_ids)
          row.unary_scores.push_back(logits[id]);
        row.projected_hidden.resize(c.selector_rank);
        for (U32 r = 0; r < c.selector_rank; ++r)
          for (U32 f_i = 0; f_i < c.hidden_size; ++f_i)
            row.projected_hidden[r] = std::fma(
                p.selector[U64(r) * c.hidden_size + f_i],
                all_hidden[grow * c.hidden_size + f_i], row.projected_hidden[r]);
        res.candidate_rows.push_back(std::move(row));
      }
      SamplingCouplingKey sl_key = sl.sampling;
      sl_key.contract = p.sampling_contract;
      if (p.sampling_contract == SamplingContract::PositionCoupledV1) {
        sl_key.purpose = target_sampling_purpose;
      }
      res.selection = select_candidate_path(
          sl.anchor, res.candidate_rows, p.predecessor, p.successor,
          c.vocabulary_size, c.selector_rank, sl_key,
          U64(sl.context_tokens) +
              U64(p.sampling_contract == SamplingContract::PositionCoupledV1));
    }
  } else {
    const auto fb_raw = p.pb_sel_fallback_buf->view(0, U64(B) * 4U);
    const auto tok_raw = p.pb_sel_tokens_buf->view(0, U64(total_rows) * 4U);
    std::array<U32, 8> fallbacks{};
    std::memcpy(fallbacks.data(), fb_raw.data(), fb_raw.size());
    std::array<U32, 64> all_tokens{};
    std::memcpy(all_tokens.data(), tok_raw.data(), tok_raw.size());

    bool need_probs = false;
    for (U32 b = 0; b < B; ++b) {
      if (!fallbacks[b] && !slices[b].tokens_only) {
        need_probs = true;
        break;
      }
    }
    std::span<const std::byte> all_ids_raw, all_probs_raw;
    if (need_probs) {
      all_ids_raw =
          p.pb_sel_ids_buf->view(0, U64(total_rows) * c.selector_top_k * 4);
      all_probs_raw =
          p.pb_sel_probs_buf->view(0, U64(total_rows) * c.selector_top_k * 4);
    }

    for (U32 b = 0; b < B; ++b) {
      const auto &sl = slices[b];
      auto &res = batch_out.slot_results[b];
      res.host_read_bytes += 4U + U64(sl.draft_tokens) * 4U;
      if (fallbacks[b]) {
        res.compact_cpu_fallback = true;
        res.host_read_bytes += p.ensure_cpu_selector();
        const U64 row_start = U64(slot_stride * b + 1U);
        const auto ids = p.pb_sel_ids_buf->view(
            row_start * c.selector_top_k * 4,
            U64(sl.draft_tokens) * c.selector_top_k * 4);
        const auto scores = p.pb_sel_scores_buf->view(
            row_start * c.selector_top_k * 4,
            U64(sl.draft_tokens) * c.selector_top_k * 4);
        const auto projected = p.pb_sel_proj_buf->view(
            row_start * c.selector_rank * 4,
            U64(sl.draft_tokens) * c.selector_rank * 4);
        res.host_read_bytes += ids.size() + scores.size() + projected.size();
        for (U32 t = 0; t < sl.draft_tokens; ++t) {
          CandidateRow row;
          row.token_ids.resize(c.selector_top_k);
          row.unary_scores.resize(c.selector_top_k);
          row.projected_hidden.resize(c.selector_rank);
          std::memcpy(row.token_ids.data(),
                      ids.data() + U64(t) * c.selector_top_k * 4,
                      U64(c.selector_top_k) * 4);
          std::memcpy(row.unary_scores.data(),
                      scores.data() + U64(t) * c.selector_top_k * 4,
                      U64(c.selector_top_k) * 4);
          std::memcpy(row.projected_hidden.data(),
                      projected.data() + U64(t) * c.selector_rank * 4,
                      U64(c.selector_rank) * 4);
          res.candidate_rows.push_back(std::move(row));
        }
        SamplingCouplingKey sl_key = sl.sampling;
        sl_key.contract = p.sampling_contract;
        if (p.sampling_contract == SamplingContract::PositionCoupledV1) {
          sl_key.purpose = target_sampling_purpose;
        }
        res.selection = select_candidate_path(
            sl.anchor, res.candidate_rows, p.predecessor, p.successor,
            c.vocabulary_size, c.selector_rank, sl_key,
            U64(sl.context_tokens) +
                U64(p.sampling_contract == SamplingContract::PositionCoupledV1));
      } else if (sl.tokens_only) {
        res.selection.tokens.reserve(sl.draft_tokens);
        res.selection.steps.reserve(sl.draft_tokens);
        for (U32 t = 0; t < sl.draft_tokens; ++t) {
          const U32 token = all_tokens[slot_stride * b + 1U + t];
          if (token >= c.vocabulary_size)
            throw std::runtime_error("GPU selector produced invalid token");
          const auto token_i32 = std::int32_t(token);
          res.selection.tokens.push_back(token_i32);
          res.selection.steps.push_back(SelectorStep{.token = token_i32});
        }
        res.gpu_selector = true;
      } else {
        res.host_read_bytes += 2ULL * U64(sl.draft_tokens) * c.selector_top_k * 4;
        res.selection.tokens.reserve(sl.draft_tokens);
        res.selection.steps.reserve(sl.draft_tokens);
        for (U32 t = 0; t < sl.draft_tokens; ++t) {
          const U32 token = all_tokens[slot_stride * b + 1U + t];
          if (token >= c.vocabulary_size)
            throw std::runtime_error("GPU selector produced invalid token");
          SelectorStep step;
          step.token = std::int32_t(token);
          step.candidate_ids.resize(c.selector_top_k);
          step.probabilities.resize(c.selector_top_k);
          const U64 byte_off =
              U64(slot_stride * b + 1U + t) * U64(c.selector_top_k) * 4ULL;
          std::memcpy(step.candidate_ids.data(), all_ids_raw.data() + byte_off,
                      U64(c.selector_top_k) * 4);
          std::memcpy(step.probabilities.data(),
                      all_probs_raw.data() + byte_off,
                      U64(c.selector_top_k) * 4);
          res.selection.tokens.push_back(step.token);
          res.selection.steps.push_back(std::move(step));
        }
        res.gpu_selector = true;
      }
    }
  }

  for (U32 b = 0; b < B; ++b) {
    auto &res = batch_out.slot_results[b];
    res.submission.timing.gpu_ms += gpu_share;
    res.submission.timing.wall_ms += wall_share;
    res.submission.dispatch_count += disp_share;
    res.short_matrix_calls = prep.short_matrix_calls;
    res.short_lane_calls = prep.short_lane_calls;
    res.width = widths[b];
    res.draft_dispatches = res.submission.dispatch_count;
    res.position_parallel_threads = 128;
    res.parallel_backbone = true;
    res.dynamic_convolution = true;
    res.conditional_selector = true;
  }
  return batch_out;
}
DFlashPackedBatchResult DFlashForward::propose_packed_batch(
    std::span<const DFlashPackedSlotSlice> slices, bool use_icb,
    bool cpu_selector) {
  auto prep = prepare_propose_packed_batch(slices, use_icb, cpu_selector);
  return finish_propose_packed_batch(std::move(prep), false);
}
bool DFlashForward::try_retain_frontier(U32 common_end, U32 next_context,
                                       U64 restored_epoch) noexcept {
  auto &p = *impl_;
  const U32 first = p.first_context_row(next_context);
  if (p.context_projection_pending || first < p.cached_begin ||
      common_end <= first || common_end > p.frontier ||
      common_end > next_context || next_context > p.max_context) {
    return false;
  }
  const U32 base = p.rope_base;
  p.ensure_local_rope_anchor(next_context, first);
  if (p.rope_base != base)
    return false;
  p.frontier = common_end;
  p.target_epoch = restored_epoch;
  p.cached_epoch = restored_epoch;
  return true;
}
void DFlashForward::align_after_target_kv_update(U32 logical_rope_tokens,
                                                 U64 feature_epoch) noexcept {
  auto &p = *impl_;
  // DFlash2's sliding_window ring buffer is indexed purely by monotonic
  // logical_rope_tokens and reads target feature_history (not main-model KV).
  // Intra-session KV compaction leaves feature_epoch unchanged and logical
  // position monotonic, so the draft ring buffer stays 100% isolated & intact.
  // Only reset/re-align if a full-session restore changed feature_epoch or
  // rewound logical_rope_tokens below cached frontier.
  if (logical_rope_tokens < p.frontier ||
      (feature_epoch != 0ULL && p.cached_epoch != 0ULL &&
       p.cached_epoch != feature_epoch)) {
    p.invalidate_projection();
    p.rope_base = 0U;
    p.cached_epoch = feature_epoch;
    p.target_epoch = feature_epoch;
    std::ranges::fill(p.cached_slots, Impl::CachedContextSlot{});
    return;
  }
  p.target_epoch = feature_epoch;
}
bool DFlashForward::can_fuse_context_update(U32 context_tokens,
                                            bool cpu_selector) const noexcept {
  const auto &p = *impl_;
  if (context_tokens == 0U || context_tokens > p.max_context ||
      p.context_projection_pending || p.target_epoch == 0ULL ||
      (p.cached_epoch != 0ULL && p.cached_epoch != p.target_epoch) ||
      context_tokens < p.frontier) {
    return false;
  }
  const U32 first = p.first_context_row(context_tokens);
  const U32 ring_cap = std::min(p.max_context, p.config.sliding_window);
  const U32 native_cap = p.config.max_position_embeddings;
  U32 eff_frontier = p.frontier;
  if (context_tokens > native_cap) {
    const U32 horizon = std::min<U32>(
        Impl::kLocalRopeReanchorHorizon,
        std::max<U32>(native_cap, 2U * std::max<U32>(1U, ring_cap)));
    if (p.rope_base == 0U || first < p.rope_base ||
        context_tokens < p.rope_base ||
        (context_tokens - p.rope_base) > horizon) {
      const U32 new_base =
          (ring_cap > 0U) ? ((first / ring_cap) * ring_cap) : first;
      if (new_base != p.rope_base) {
        eff_frontier = first;
      }
    }
  } else if (p.rope_base != 0U) {
    eff_frontier = first;
  }
  if (p.cached_begin > first) {
    eff_frontier = first;
  }
  const U32 begin = std::max(first, eff_frontier);
  if (begin >= context_tokens) {
    return true;
  }
  const auto &fused_table =
      cpu_selector ? p.fused_cpu_profiles : p.fused_profiles;
  const U32 max_fused_cap =
      fused_table.empty() ? 0U : fused_table.back().context_capacity;
  return (context_tokens - begin) <= max_fused_cap;
}
void DFlashForward::reset() {
  impl_->invalidate_projection();
  impl_->rope_base = 0;
  impl_->cached_epoch = 0;
  std::ranges::fill(impl_->cached_slots, Impl::CachedContextSlot{});
}
U32 DFlashForward::cached_context() const {
  return impl_->context_projection_pending ? 0U : impl_->frontier;
}
U32 DFlashForward::rope_anchor_base() const noexcept {
  return impl_->rope_base;
}
DFlashHandoffBuffers DFlashForward::handoff_buffers() const noexcept {
  const auto &p = *impl_;
  return DFlashHandoffBuffers{
      .sel_tokens = p.sel_tokens_buf,
      .sel_ids = p.sel_ids_buf,
      .sel_probs = p.sel_probs_buf,
      .sel_fallback = p.sel_fallback_buf,
      .selector_top_k = p.config.selector_top_k,
      .sel_scores = p.sel_scores_buf,
      .sel_projected = p.sel_proj_buf,
      .predecessor_codebook = p.pred_codebook_ref.buffer,
      .predecessor_offset = p.pred_codebook_ref.offset,
      .predecessor_bytes = p.pred_codebook_ref.bytes,
      .successor_codebook = p.succ_codebook_ref.buffer,
      .successor_offset = p.succ_codebook_ref.offset,
      .successor_bytes = p.succ_codebook_ref.bytes,
      .selector_rank = p.config.selector_rank,
  };
}
DFlashPackedHandoffBuffers DFlashForward::packed_handoff_buffers() const noexcept {
  const auto &p = *impl_;
  return DFlashPackedHandoffBuffers{
      .sel_tokens = p.pb_sel_tokens_buf,
      .sel_ids = p.pb_sel_ids_buf,
      .sel_probs = p.pb_sel_probs_buf,
      .sel_fallback = p.pb_sel_fallback_buf,
      .selector_top_k = p.config.selector_top_k,
      .max_batch = p.pb_max_b,
      .workspace_generation = p.pb_workspace_generation,
  };
}
} // namespace omlx::m5
