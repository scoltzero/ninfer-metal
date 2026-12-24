#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "omlx_m5/model_config.h"

namespace omlx::m5 {

// Forward declarations so kv_accel.h stays free of metal.h, types.h, and
// kv_page_pool.h (allowing types.h and kv_page_pool.h to include kv_accel.h
// with zero circular dependencies).
enum class KvStorageFormat : std::uint8_t;
struct KvAffine4PageSummary;

inline constexpr std::uint32_t kDefaultKvPageTokens = 64;

enum class KvAccelMode : std::uint8_t {
  off = 0,         // "off": strict lossless fast path (0-ULP invariance)
  actkv_lite = 1,  // "actkv_lite": P1 in-UMA page eviction & compaction
  kvmem = 2,       // "kvmem": P2 UMA <-> NVMe session offload & restore
  kvmem_actkv = 3, // "kvmem_actkv": P1 + P2 cooperative session + page recall
};

enum class KvArchAdapterKind : std::uint8_t {
  full_attention = 0,       // Pure Full-Attn (e.g. Llama/Qwen2.5/Qwen3/Mistral)
  hybrid_gdn_full_attn = 1, // Hybrid GDN (linear_attention) + Full-Attn
  qwen4_qsa_hybrid = 3,
  mla_latent = 2,           // DeepSeek MLA latent cache (c_kv + k_pe)
  // [MODEL:DeepSeek-V4.1-Flash] 4-layer shared CSA2 Main KV (FP4/BF16) + 8-layer FP8 Indexer.
  deepseek_v41_csa2 = 4,
  // [MODEL:Muse-Glimmer-1.5-30B] Hybrid SWA (window-bounded, exempt) + Global full attention.
  hybrid_swa_full_attn = 5,
};

namespace kv_accel_detail {

[[nodiscard]] constexpr char ascii_lower(char c) noexcept {
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

[[nodiscard]] constexpr bool ascii_iequals(std::string_view a,
                                           std::string_view b) noexcept {
  if (a.size() != b.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (ascii_lower(a[i]) != ascii_lower(b[i])) {
      return false;
    }
  }
  return true;
}

} // namespace kv_accel_detail

[[nodiscard]] constexpr const char *
kv_accel_mode_to_string(KvAccelMode mode) noexcept {
  switch (mode) {
  case KvAccelMode::off:
    return "off";
  case KvAccelMode::actkv_lite:
    return "actkv_lite";
  case KvAccelMode::kvmem:
    return "kvmem";
  case KvAccelMode::kvmem_actkv:
    return "kvmem_actkv";
  }
  return "off";
}

[[nodiscard]] constexpr const char *to_string(KvAccelMode mode) noexcept {
  return kv_accel_mode_to_string(mode);
}

[[nodiscard]] constexpr std::optional<KvAccelMode>
try_parse_kv_accel_mode(std::string_view value) noexcept {
  if (value.empty() || kv_accel_detail::ascii_iequals(value, "off")) {
    return KvAccelMode::off;
  }
  if (kv_accel_detail::ascii_iequals(value, "actkv_lite")) {
    return KvAccelMode::actkv_lite;
  }
  if (kv_accel_detail::ascii_iequals(value, "kvmem")) {
    return KvAccelMode::kvmem;
  }
  if (kv_accel_detail::ascii_iequals(value, "kvmem_actkv")) {
    return KvAccelMode::kvmem_actkv;
  }
  return std::nullopt;
}

[[nodiscard]] inline KvAccelMode parse_kv_accel_mode(std::string_view value) {
  if (const auto parsed = try_parse_kv_accel_mode(value)) {
    return *parsed;
  }
  throw std::invalid_argument(
      "kv_accel_mode must be 'off', 'actkv_lite', 'kvmem', or 'kvmem_actkv', "
      "got: " +
      std::string(value));
}

[[nodiscard]] constexpr bool kv_accel_uses_actkv(KvAccelMode mode) noexcept {
  return mode == KvAccelMode::actkv_lite || mode == KvAccelMode::kvmem_actkv;
}

[[nodiscard]] constexpr bool kv_accel_uses_kvmem(KvAccelMode mode) noexcept {
  return mode == KvAccelMode::kvmem || mode == KvAccelMode::kvmem_actkv;
}

[[nodiscard]] constexpr const char *
kv_arch_adapter_kind_to_string(KvArchAdapterKind kind) noexcept {
  switch (kind) {
  case KvArchAdapterKind::full_attention:
    return "full_attention";
  case KvArchAdapterKind::hybrid_gdn_full_attn:
    return "hybrid_gdn_full_attn";
  case KvArchAdapterKind::qwen4_qsa_hybrid:
    return "qwen4_qsa_hybrid";
  case KvArchAdapterKind::mla_latent:
    return "mla_latent";
  case KvArchAdapterKind::deepseek_v41_csa2:
    return "deepseek_v41_csa2";
  case KvArchAdapterKind::hybrid_swa_full_attn:
    return "hybrid_swa_full_attn";
  }
  return "full_attention";
}

[[nodiscard]] constexpr const char *to_string(KvArchAdapterKind kind) noexcept {
  return kv_arch_adapter_kind_to_string(kind);
}

[[nodiscard]] constexpr std::optional<KvArchAdapterKind>
try_parse_kv_arch_adapter_kind(std::string_view value) noexcept {
  if (kv_accel_detail::ascii_iequals(value, "full_attention")) {
    return KvArchAdapterKind::full_attention;
  }
  if (kv_accel_detail::ascii_iequals(value, "hybrid_gdn_full_attn")) {
    return KvArchAdapterKind::hybrid_gdn_full_attn;
  }
  if (kv_accel_detail::ascii_iequals(value, "qwen4_qsa_hybrid")) {
    return KvArchAdapterKind::qwen4_qsa_hybrid;
  }
  if (kv_accel_detail::ascii_iequals(value, "mla_latent")) {
    return KvArchAdapterKind::mla_latent;
  }
  if (kv_accel_detail::ascii_iequals(value, "deepseek_v41_csa2")) {
    return KvArchAdapterKind::deepseek_v41_csa2;
  }
  if (kv_accel_detail::ascii_iequals(value, "hybrid_swa_full_attn")) {
    return KvArchAdapterKind::hybrid_swa_full_attn;
  }
  return std::nullopt;
}

// Canonical `kv_accel_inactive_reason` codes shared across miv/, serve/, and
// miv-app/. Empty string means either active or requested mode == "off".
namespace kv_accel_reason {
inline constexpr std::string_view kNoEvictableLayers =
    "no_evictable_attention_layers";
inline constexpr std::string_view kUnsupportedStorageFormat =
    "unsupported_kv_storage_format";
inline constexpr std::string_view kMlaPagedLatentUnavailable =
    "mla_paged_latent_unavailable";
inline constexpr std::string_view kMlaSubpathUnsupported =
    "mla_subpath_unsupported";
inline constexpr std::string_view kNvmeDiskDisabled = "nvme_disk_disabled";
inline constexpr std::string_view kNvmeInitFailed = "nvme_init_failed";
inline constexpr std::string_view kInvalidConfig = "invalid_kv_accel_config";
} // namespace kv_accel_reason

// Per-model KV acceleration configuration (shared across miv/ and serve/).
struct KvAccelConfig {
  KvAccelMode mode = KvAccelMode::off;
  std::uint32_t actkv_budget_tokens = 0; // 0 = auto by architecture & memory
  std::uint32_t actkv_reserve_tokens = 2048;
  std::uint32_t actkv_sink_pages = 2; // 2 pages = 128 tokens at 64 tok/page
  bool actkv_adaptive_budget = true;
  float actkv_lrfu_decay = 0.95F; // Exponential decay lambda in (0, 1]
  std::string kvmem_disk_path;    // Empty => default cache dir
  double kvmem_disk_gb = 32.0;    // NVMe quota in GiB (>= 0)
  std::uint32_t kvmem_recall_top_pages = 16;
};

[[nodiscard]] inline bool
validate_kv_accel_config(const KvAccelConfig &config,
                         std::string *error = nullptr) noexcept {
  const auto fail = [&](std::string_view msg) noexcept {
    if (error != nullptr) {
      *error = std::string(msg);
    }
    return false;
  };
  if (!std::isfinite(config.actkv_lrfu_decay) ||
      !(config.actkv_lrfu_decay > 0.0F) || config.actkv_lrfu_decay > 1.0F) {
    return fail("actkv_lrfu_decay must be finite and in (0, 1]");
  }
  if (!std::isfinite(config.kvmem_disk_gb) || config.kvmem_disk_gb < 0.0) {
    return fail("kvmem_disk_gb must be finite and >= 0");
  }
  if (kv_accel_uses_actkv(config.mode) && config.actkv_budget_tokens > 0U &&
      config.actkv_reserve_tokens >= config.actkv_budget_tokens) {
    return fail(
        "actkv_reserve_tokens must be strictly less than actkv_budget_tokens");
  }
  if (error != nullptr) {
    error->clear();
  }
  return true;
}

inline void check_kv_accel_config(const KvAccelConfig &config) {
  std::string err;
  if (!validate_kv_accel_config(config, &err)) {
    throw std::invalid_argument(err);
  }
}

// Execution boundary guard: eviction and cold-page recall MUST NEVER fire
// inside a Draft -> Verify speculative round.
enum class KvEvictionBoundary : std::uint8_t {
  PrefillEnd = 0,
  VerifyCommit = 1,
  TurnBoundary = 2,
  DraftVerifyInProgress = 3,
  PrefillChunk = 4, // Safe streaming prefill chunk boundary (512K/1M)
};

[[nodiscard]] constexpr bool
is_safe_kv_eviction_boundary(KvEvictionBoundary boundary) noexcept {
  return boundary != KvEvictionBoundary::DraftVerifyInProgress;
}

// ============================================================================
// Dynamic / Static YaRN RoPE Scaling Contract (512K / 1M Ultra-Long Context)
// ============================================================================

enum class RopeScalingMode : std::uint8_t {
  off = 0,          // "off": strict lossless native RoPE (0-ULP invariant)
  dynamic_yarn = 1, // "dynamic_yarn": tiered factor (<=orig_max forced to 1.0x)
  static_yarn = 2,  // "static_yarn": fixed factor (>1.0 or auto target/orig)
};

[[nodiscard]] constexpr const char *
rope_scaling_mode_to_string(RopeScalingMode mode) noexcept {
  switch (mode) {
  case RopeScalingMode::off:
    return "off";
  case RopeScalingMode::dynamic_yarn:
    return "dynamic_yarn";
  case RopeScalingMode::static_yarn:
    return "static_yarn";
  }
  return "off";
}

[[nodiscard]] constexpr const char *to_string(RopeScalingMode mode) noexcept {
  return rope_scaling_mode_to_string(mode);
}

[[nodiscard]] constexpr std::optional<RopeScalingMode>
try_parse_rope_scaling_mode(std::string_view value) noexcept {
  if (value.empty() || kv_accel_detail::ascii_iequals(value, "off")) {
    return RopeScalingMode::off;
  }
  if (kv_accel_detail::ascii_iequals(value, "dynamic_yarn")) {
    return RopeScalingMode::dynamic_yarn;
  }
  if (kv_accel_detail::ascii_iequals(value, "static_yarn")) {
    return RopeScalingMode::static_yarn;
  }
  return std::nullopt;
}

[[nodiscard]] inline RopeScalingMode
parse_rope_scaling_mode(std::string_view value) {
  if (const auto parsed = try_parse_rope_scaling_mode(value)) {
    return *parsed;
  }
  throw std::invalid_argument(
      "rope_scaling_mode must be 'off', 'dynamic_yarn', or 'static_yarn', "
      "got: " +
      std::string(value));
}

struct RopeScalingConfig {
  RopeScalingMode mode = RopeScalingMode::off;
  // 0.0 = auto; static_yarn accepts explicit > 1.0.
  float yarn_factor = 0.0F;
  // 0 = auto from model config.json (e.g. 262144 for Qwen3.8).
  std::uint32_t original_max_position_embeddings = 0;
  float beta_fast = 32.0F;
  float beta_slow = 1.0F;
  // 0.0 = auto (0.1 * ln(factor) + 1.0 when active, 1.0 when inactive).
  float mscale = 0.0F;
};

[[nodiscard]] inline bool
validate_rope_scaling_config(const RopeScalingConfig &cfg,
                             std::string *error = nullptr) noexcept {
  const auto fail = [&](std::string_view msg) noexcept {
    if (error != nullptr) {
      *error = std::string(msg);
    }
    return false;
  };
  if (!std::isfinite(cfg.yarn_factor) || cfg.yarn_factor < 0.0F) {
    return fail("rope_yarn_factor must be finite and >= 0");
  }
  if (cfg.mode == RopeScalingMode::static_yarn && cfg.yarn_factor > 0.0F &&
      !(cfg.yarn_factor > 1.0F)) {
    return fail("rope_yarn_factor must be > 1.0 when explicitly set for "
                "static_yarn (or 0 for auto)");
  }
  if (!std::isfinite(cfg.beta_fast) || !(cfg.beta_fast > 0.0F)) {
    return fail("rope_yarn_beta_fast must be finite and > 0");
  }
  if (!std::isfinite(cfg.beta_slow) || !(cfg.beta_slow > 0.0F)) {
    return fail("rope_yarn_beta_slow must be finite and > 0");
  }
  if (!(cfg.beta_fast > cfg.beta_slow)) {
    return fail("rope_yarn_beta_fast must be strictly greater than "
                "rope_yarn_beta_slow");
  }
  if (!std::isfinite(cfg.mscale) || cfg.mscale < 0.0F) {
    return fail("rope_yarn_mscale must be finite and >= 0");
  }
  if (error != nullptr) {
    error->clear();
  }
  return true;
}

inline void check_rope_scaling_config(const RopeScalingConfig &cfg) {
  std::string err;
  if (!validate_rope_scaling_config(cfg, &err)) {
    throw std::invalid_argument(err);
  }
}

struct EffectiveRopeScaling {
  RopeScalingMode mode = RopeScalingMode::off;
  double effective_factor = 1.0;
  // Attention temperature multiplier m = 0.1 * ln(factor) + 1.0 (or explicit).
  // For partial RoPE (e.g. rotary_dim=64 < head_dim=256) and MLA, YaRN applies
  // `attn_scale_multiplier = effective_mscale * effective_mscale` uniformly to
  // attention softmax scale `rsqrt(head_dim) * attn_scale_multiplier` (keeping
  // RoPE cos/sin unit-norm and preserving Q/K rotated vs unrotated balance;
  // algebraically identical to scaling cos/sin on full RoPE).
  double effective_mscale = 1.0;
  double attn_scale_multiplier = 1.0;
  std::uint32_t original_max_position_embeddings = 0;
  // True when YaRN scaling is armed for extended context (Dynamic YaRN with
  // target_max_context > orig_max or active tier > 0, or Static YaRN with
  // effective_factor > 1.0).
  bool active = false;
  // Discrete tier id (0 = native 1.0x, 1 = 2.0x, 2 = 4.0x, >=3 = ceil(L/L0)).
  std::uint32_t tier_index = 0;
  // True only when frequency/mscale scaling is actually applied
  // (effective_factor > 1.0); false for Dynamic YaRN <= orig_max (lossless 1x).
  bool scaling_applied = false;

  [[nodiscard]] friend bool
  operator==(const EffectiveRopeScaling &,
             const EffectiveRopeScaling &) noexcept = default;
};

// Precomputed per-pair YaRN frequencies strictly over `rotary_dim`
// (`head_dim * partial_rotary_factor` for GQA/Full-Attn, `qk_rope_head_dim`
// for MLA; NEVER full `head_dim = 256` on partial RoPE).
// `freq_over_2pi_hi` + `freq_over_2pi_lo` provide a ~48-bit float-float split
// of `inv_freq / (2 * pi)` so Metal kernels perform exact 2*pi range reduction
// via float32 FMA TwoProd up to pos = 1,048,576+ with ~1-2 ULP accuracy.
struct YarnRopeTable {
  std::uint32_t rotary_dim = 0;
  std::uint32_t half_rotary_dim = 0;
  double rope_theta = 10000.0;
  EffectiveRopeScaling scaling{};
  double correction_low = 0.0;
  double correction_high = 0.0;
  std::vector<double> inv_freq_f64;
  std::vector<float> inv_freq_f32;
  std::vector<float> freq_over_2pi_hi;
  std::vector<float> freq_over_2pi_lo;
};

// Deterministic 64-bit hash isolating Post-RoPE KV across (mode, factor) tiers.
[[nodiscard]] inline std::uint64_t
rope_scaling_tier_hash(RopeScalingMode mode,
                       double effective_yarn_factor) noexcept {
  const double clamped =
      (std::isfinite(effective_yarn_factor) && effective_yarn_factor > 0.0)
          ? effective_yarn_factor
          : 1.0;
  const std::uint64_t quantized = static_cast<std::uint64_t>(
      std::llround(clamped * 1'000'000.0));
  std::uint64_t h = 14695981039346656037ULL;
  auto mix_byte = [&](std::uint8_t b) noexcept {
    h ^= std::uint64_t(b);
    h *= 1099511628211ULL;
  };
  mix_byte(static_cast<std::uint8_t>(mode));
  for (int i = 0; i < 8; ++i) {
    mix_byte(static_cast<std::uint8_t>((quantized >> (i * 8)) & 0xFFULL));
  }
  return h;
}

[[nodiscard]] EffectiveRopeScaling
resolve_effective_rope_scaling(const RopeScalingConfig &cfg,
                               std::uint32_t seq_len,
                               std::uint32_t model_orig_max,
                               std::uint32_t target_max_context = 0) noexcept;

[[nodiscard]] inline EffectiveRopeScaling
resolve_session_effective_rope_scaling(
    const RopeScalingConfig &cfg, std::size_t prompt_len,
    std::int32_t requested_max_new_tokens, std::uint32_t model_orig_max,
    std::uint32_t target_max_context = 0) noexcept {
  const std::uint64_t gen_margin =
      (cfg.mode == RopeScalingMode::dynamic_yarn &&
       requested_max_new_tokens > 0)
          ? static_cast<std::uint64_t>(requested_max_new_tokens)
          : 0ULL;
  const std::uint64_t raw_expected =
      static_cast<std::uint64_t>(prompt_len) + gen_margin;
  const std::uint64_t cap =
      target_max_context > 0U ? static_cast<std::uint64_t>(target_max_context)
                              : 0xFFFFFFFFULL;
  const std::uint32_t expected_len =
      raw_expected < cap ? static_cast<std::uint32_t>(raw_expected)
                         : static_cast<std::uint32_t>(cap);
  return resolve_effective_rope_scaling(cfg, expected_len, model_orig_max,
                                        target_max_context);
}

[[nodiscard]] std::uint32_t
resolve_model_rotary_dim(const QwenModelConfig &config) noexcept;

[[nodiscard]] YarnRopeTable
build_yarn_rope_table(std::uint32_t rotary_dim, double rope_theta,
                      const RopeScalingConfig &cfg,
                      const EffectiveRopeScaling &scaling);

[[nodiscard]] YarnRopeTable
build_model_yarn_rope_table(const QwenModelConfig &config,
                            const RopeScalingConfig &cfg,
                            std::uint32_t seq_len,
                            std::uint32_t target_max_context = 0);

[[nodiscard]] std::string
rope_scaling_cache_tag(RopeScalingMode mode, double effective_yarn_factor);

[[nodiscard]] std::string
rope_scaling_cache_tag(const EffectiveRopeScaling &scaling);

// Opaque handle identifying a cold KV page block stored in NvmeKvTier.
struct NvmePageHandle {
  static constexpr std::uint64_t kInvalidSlot =
      std::numeric_limits<std::uint64_t>::max();

  std::uint64_t slot_id = kInvalidSlot;
  std::uint64_t generation = 0;
  std::uint64_t byte_offset = 0;
  std::uint32_t byte_size = 0;
  std::uint32_t crc32 = 0;
  std::uint64_t rope_tier_hash = 0;

  [[nodiscard]] constexpr bool valid() const noexcept {
    return slot_id != kInvalidSlot && byte_size > 0U;
  }

  constexpr void reset() noexcept {
    slot_id = kInvalidSlot;
    generation = 0;
    byte_offset = 0;
    byte_size = 0;
    crc32 = 0;
    rope_tier_hash = 0;
  }

  [[nodiscard]] friend constexpr bool
  operator==(const NvmePageHandle &, const NvmePageHandle &) noexcept = default;
};

namespace kv_page_flag {
inline constexpr std::uint32_t kNone = 0U;
inline constexpr std::uint32_t kSink = 1U << 0;
inline constexpr std::uint32_t kPinnedPrefix = 1U << 1;
inline constexpr std::uint32_t kActionSpan = 1U << 2;
inline constexpr std::uint32_t kSummaryValid = 1U << 3;
inline constexpr std::uint32_t kArchivedNvme = 1U << 4;
inline constexpr std::uint32_t kRecalledFromNvme = 1U << 5;
inline constexpr std::uint32_t kRecalledFromL1 = 1U << 6;
} // namespace kv_page_flag

// Lightweight per-logical-page metadata tracked alongside KvPagePool::mapping_.
struct KvPageMeta {
  std::uint32_t original_rope_pos = 0;
  std::uint32_t token_count = 0;
  float lrfu_score = 0.0F;
  std::uint64_t last_access_step = 0;
  std::uint32_t flags = kv_page_flag::kNone;
  bool pinned = false;
  bool action_span = false;
  bool summary_dirty = true;
  NvmePageHandle nvme_handle{};
};

// L1 UMA Parked Page entry: evicted from L0 active attention scan mapping[]
// while remaining resident in-place inside KvPagePool with a live physical ref.
struct KvParkedPage {
  std::uint32_t physical_slot = UINT32_MAX;
  KvPageMeta meta{};
};

// Lightweight UMA-resident screening descriptor retained after a cold KV page
// is evicted and archived to NVMe SSD. `subband_minmax_f16` stores flattened
// (layer, kv_head) 8-subband FP16 min + 8-subband FP16 max (16 uint16_t per
// head, layout-identical to KvAffine4PageSummary). Optional `perdim_*` arrays
// store outward-rounded per-dimension int8 key bounding boxes for exact Quest
// cold-page screening (when empty, screening falls back to 8-subband bounds).
struct ColdKvPageSummary {
  std::uint32_t original_rope_pos = 0;
  std::uint32_t token_count = 0;
  float last_lrfu_score = 0.0F;
  bool action_span = false;
  std::uint32_t layer_count = 0;
  std::uint32_t kv_heads = 0;
  RopeScalingMode rope_scaling_mode = RopeScalingMode::off;
  double rope_yarn_factor = 1.0;
  bool is_l1_parked = false;
  std::uint32_t l1_physical_slot = UINT32_MAX;
  NvmePageHandle nvme_handle{};
  std::vector<std::uint16_t> subband_minmax_f16;
  std::uint32_t perdim_head_dim = 0;
  std::vector<float> perdim_scales;        // [layer_count * kv_heads] (max_abs / 127.0f)
  std::vector<std::int8_t> perdim_kmin_i8; // [layer_count * kv_heads * perdim_head_dim]
  std::vector<std::int8_t> perdim_kmax_i8; // [layer_count * kv_heads * perdim_head_dim]

  [[nodiscard]] bool has_backing() const noexcept {
    return (is_l1_parked && l1_physical_slot != UINT32_MAX) ||
           nvme_handle.valid();
  }
};

struct KvEvictedPageInfo {
  std::uint32_t old_logical_page = 0;
  std::uint32_t physical_slot = 0;
  std::uint32_t original_rope_pos = 0;
  std::uint32_t token_count = 0;
  float lrfu_score = 0.0F;
  bool action_span = false;
  bool released_to_pool = false;
};

struct KvCompactionResult {
  std::uint32_t old_active_pages = 0;
  std::uint32_t new_active_pages = 0;
  std::uint32_t old_active_kv_tokens = 0;
  std::uint32_t new_active_kv_tokens = 0;
  std::uint32_t logical_rope_tokens = 0;
  std::uint32_t evicted_page_count = 0;
  std::vector<KvEvictedPageInfo> evicted_pages;
  std::vector<std::uint32_t> old_to_new_logical;
};

// Runtime telemetry reported over UDS SPI -> serve /v1/models, /health, /metrics.
struct KvAccelRuntimeStats {
  std::string kv_arch_adapter;
  std::string kv_accel_mode = "off";
  std::string kv_accel_mode_effective = "off";
  bool kv_accel_active = false;
  std::string kv_accel_inactive_reason;
  std::uint64_t kv_active_pages = 0;
  std::uint64_t kv_evicted_pages_total = 0;
  std::uint64_t kvmem_offloaded_bytes = 0;
  std::uint64_t kvmem_recalled_pages_total = 0;
  std::uint64_t kvmem_session_restores_total = 0;

  // 512K / 1M Dynamic YaRN + decoupled physical/logical pool wire fields.
  std::string rope_scaling_mode = "off";
  double rope_yarn_factor_effective = 1.0;
  bool rope_yarn_active = false;
  std::uint64_t kv_physical_pool_pages = 0;
  std::uint64_t kv_logical_max_pages = 0;

  // Diagnostic host-side state (not required on external JSON wire).
  std::uint32_t logical_rope_tokens = 0;
  std::uint32_t active_kv_tokens = 0;
  std::uint32_t effective_budget_pages = 0;
};

enum class KvLayerEvictionPolicy : std::uint8_t {
  participate_paged_eviction = 0,
  exempt_from_eviction = 1,
};

enum class KvLayerOffloadGranularity : std::uint8_t {
  page_level = 0,
  session_checkpoint_only = 1,
};

struct KvLayerPolicy {
  std::uint32_t layer_index = 0;
  LayerType layer_type = LayerType::full_attention;
  KvLayerEvictionPolicy eviction_policy =
      KvLayerEvictionPolicy::participate_paged_eviction;
  KvLayerOffloadGranularity offload_granularity =
      KvLayerOffloadGranularity::page_level;
  bool exempt_from_eviction = false;
  bool allows_page_recall = true;
  bool requires_session_slab_checkpoint = false;
};

struct KvAccelSupportQuery {
  KvAccelConfig config;
  std::string kv_dtype = "bf16"; // "bf16" | "affine4_g128"
  std::uint32_t max_context = 0;
  std::uint32_t page_tokens = kDefaultKvPageTokens;
  std::uint64_t memory_budget_bytes = 0;
  bool paged_latent_kernel_ready = true;
  bool nvme_tier_ready = true;
  bool speculative_dflash2 = false;
  bool speculative_mtp = false;
};

struct KvAccelResolution {
  KvArchAdapterKind adapter_kind = KvArchAdapterKind::full_attention;
  KvAccelMode requested_mode = KvAccelMode::off;
  KvAccelMode effective_mode = KvAccelMode::off;
  bool active = false;
  bool p1_actkv_enabled = false;
  bool p2_session_offload_enabled = false;
  bool p2_page_recall_enabled = false;
  std::string inactive_reason;
  std::uint32_t resolved_budget_tokens = 0;
  std::uint32_t resolved_reserve_tokens = 2048;
  std::uint32_t resolved_sink_pages = 2;
};

// Model-architecture-agnostic KV acceleration policy interface automatically
// instantiated from QwenModelConfig (`layer_types`, `is_mla`).
class KvArchitectureAdapter {
public:
  virtual ~KvArchitectureAdapter() = default;

  [[nodiscard]] virtual KvArchAdapterKind kind() const noexcept = 0;
  [[nodiscard]] virtual std::string_view name() const noexcept = 0;
  [[nodiscard]] virtual std::uint32_t total_layers() const noexcept = 0;
  [[nodiscard]] virtual std::uint32_t page_tokens() const noexcept = 0;

  [[nodiscard]] virtual const std::vector<KvLayerPolicy> &
  layer_policies() const noexcept = 0;
  [[nodiscard]] virtual const KvLayerPolicy &
  layer_policy(std::uint32_t layer_index) const = 0;

  [[nodiscard]] virtual std::span<const std::uint32_t>
  evictable_layers() const noexcept = 0;
  [[nodiscard]] virtual std::span<const std::uint32_t>
  exempt_layers() const noexcept = 0;

  [[nodiscard]] virtual bool has_recurrent_state() const noexcept = 0;
  [[nodiscard]] virtual bool uses_latent_kv_pages() const noexcept = 0;
  [[nodiscard]] virtual bool
  allows_intra_session_cold_kv_recall() const noexcept = 0;
  [[nodiscard]] virtual bool
  never_backtrack_recurrent_on_recall() const noexcept = 0;

  [[nodiscard]] virtual bool
  supports_storage_format(KvStorageFormat format) const noexcept = 0;
  [[nodiscard]] virtual bool
  supports_kv_dtype(std::string_view kv_dtype) const noexcept = 0;

  // Bytes for one logical page (K+V for full_attention, c_kv+k_pe for MLA).
  [[nodiscard]] virtual std::uint64_t
  kv_page_bytes_per_layer(KvStorageFormat format) const = 0;
  [[nodiscard]] virtual std::uint64_t
  kv_page_bytes_all_evictable_layers(KvStorageFormat format) const = 0;

  [[nodiscard]] virtual std::uint32_t
  recommend_budget_tokens(std::uint32_t max_context,
                          std::uint64_t memory_budget_bytes = 0) const noexcept = 0;

  // Evaluates requested config & runtime subpath support; any unsupported
  // subpath falls back safely to KvAccelMode::off with an explicit
  // `inactive_reason` (never silent failure).
  [[nodiscard]] virtual KvAccelResolution
  resolve(const KvAccelSupportQuery &query) const = 0;
};

class PureFullAttentionAdapter final : public KvArchitectureAdapter {
public:
  explicit PureFullAttentionAdapter(
      const QwenModelConfig &config,
      std::uint32_t page_tokens = kDefaultKvPageTokens);

  [[nodiscard]] KvArchAdapterKind kind() const noexcept override;
  [[nodiscard]] std::string_view name() const noexcept override;
  [[nodiscard]] std::uint32_t total_layers() const noexcept override;
  [[nodiscard]] std::uint32_t page_tokens() const noexcept override;
  [[nodiscard]] const std::vector<KvLayerPolicy> &
  layer_policies() const noexcept override;
  [[nodiscard]] const KvLayerPolicy &
  layer_policy(std::uint32_t layer_index) const override;
  [[nodiscard]] std::span<const std::uint32_t>
  evictable_layers() const noexcept override;
  [[nodiscard]] std::span<const std::uint32_t>
  exempt_layers() const noexcept override;
  [[nodiscard]] bool has_recurrent_state() const noexcept override;
  [[nodiscard]] bool uses_latent_kv_pages() const noexcept override;
  [[nodiscard]] bool allows_intra_session_cold_kv_recall() const noexcept override;
  [[nodiscard]] bool never_backtrack_recurrent_on_recall() const noexcept override;
  [[nodiscard]] bool
  supports_storage_format(KvStorageFormat format) const noexcept override;
  [[nodiscard]] bool
  supports_kv_dtype(std::string_view kv_dtype) const noexcept override;
  [[nodiscard]] std::uint64_t
  kv_page_bytes_per_layer(KvStorageFormat format) const override;
  [[nodiscard]] std::uint64_t
  kv_page_bytes_all_evictable_layers(KvStorageFormat format) const override;
  [[nodiscard]] std::uint32_t
  recommend_budget_tokens(std::uint32_t max_context,
                          std::uint64_t memory_budget_bytes = 0) const noexcept override;
  [[nodiscard]] KvAccelResolution
  resolve(const KvAccelSupportQuery &query) const override;

private:
  std::uint32_t page_tokens_ = kDefaultKvPageTokens;
  std::uint32_t kv_heads_ = 0;
  std::uint32_t head_dim_ = 0;
  std::vector<KvLayerPolicy> policies_;
  std::vector<std::uint32_t> evictable_;
  std::vector<std::uint32_t> exempt_;
};

class HybridGdnFullAttnAdapter final : public KvArchitectureAdapter {
public:
  explicit HybridGdnFullAttnAdapter(
      const QwenModelConfig &config,
      std::uint32_t page_tokens = kDefaultKvPageTokens);

  [[nodiscard]] KvArchAdapterKind kind() const noexcept override;
  [[nodiscard]] std::string_view name() const noexcept override;
  [[nodiscard]] std::uint32_t total_layers() const noexcept override;
  [[nodiscard]] std::uint32_t page_tokens() const noexcept override;
  [[nodiscard]] const std::vector<KvLayerPolicy> &
  layer_policies() const noexcept override;
  [[nodiscard]] const KvLayerPolicy &
  layer_policy(std::uint32_t layer_index) const override;
  [[nodiscard]] std::span<const std::uint32_t>
  evictable_layers() const noexcept override;
  [[nodiscard]] std::span<const std::uint32_t>
  exempt_layers() const noexcept override;
  [[nodiscard]] bool has_recurrent_state() const noexcept override;
  [[nodiscard]] bool uses_latent_kv_pages() const noexcept override;
  [[nodiscard]] bool allows_intra_session_cold_kv_recall() const noexcept override;
  [[nodiscard]] bool never_backtrack_recurrent_on_recall() const noexcept override;
  [[nodiscard]] bool
  supports_storage_format(KvStorageFormat format) const noexcept override;
  [[nodiscard]] bool
  supports_kv_dtype(std::string_view kv_dtype) const noexcept override;
  [[nodiscard]] std::uint64_t
  kv_page_bytes_per_layer(KvStorageFormat format) const override;
  [[nodiscard]] std::uint64_t
  kv_page_bytes_all_evictable_layers(KvStorageFormat format) const override;
  [[nodiscard]] std::uint32_t
  recommend_budget_tokens(std::uint32_t max_context,
                          std::uint64_t memory_budget_bytes = 0) const noexcept override;
  [[nodiscard]] KvAccelResolution
  resolve(const KvAccelSupportQuery &query) const override;

private:
  bool has_qsa_ = false;
  std::uint32_t page_tokens_ = kDefaultKvPageTokens;
  std::uint32_t kv_heads_ = 0;
  std::uint32_t head_dim_ = 0;
  std::vector<KvLayerPolicy> policies_;
  std::vector<std::uint32_t> evictable_;
  std::vector<std::uint32_t> exempt_;
};

class MlaLatentAdapter final : public KvArchitectureAdapter {
public:
  explicit MlaLatentAdapter(const QwenModelConfig &config,
                            std::uint32_t page_tokens = kDefaultKvPageTokens);

  [[nodiscard]] KvArchAdapterKind kind() const noexcept override;
  [[nodiscard]] std::string_view name() const noexcept override;
  [[nodiscard]] std::uint32_t total_layers() const noexcept override;
  [[nodiscard]] std::uint32_t page_tokens() const noexcept override;
  [[nodiscard]] const std::vector<KvLayerPolicy> &
  layer_policies() const noexcept override;
  [[nodiscard]] const KvLayerPolicy &
  layer_policy(std::uint32_t layer_index) const override;
  [[nodiscard]] std::span<const std::uint32_t>
  evictable_layers() const noexcept override;
  [[nodiscard]] std::span<const std::uint32_t>
  exempt_layers() const noexcept override;
  [[nodiscard]] bool has_recurrent_state() const noexcept override;
  [[nodiscard]] bool uses_latent_kv_pages() const noexcept override;
  [[nodiscard]] bool allows_intra_session_cold_kv_recall() const noexcept override;
  [[nodiscard]] bool never_backtrack_recurrent_on_recall() const noexcept override;
  [[nodiscard]] bool
  supports_storage_format(KvStorageFormat format) const noexcept override;
  [[nodiscard]] bool
  supports_kv_dtype(std::string_view kv_dtype) const noexcept override;
  [[nodiscard]] std::uint64_t
  kv_page_bytes_per_layer(KvStorageFormat format) const override;
  [[nodiscard]] std::uint64_t
  kv_page_bytes_all_evictable_layers(KvStorageFormat format) const override;
  [[nodiscard]] std::uint32_t
  recommend_budget_tokens(std::uint32_t max_context,
                          std::uint64_t memory_budget_bytes = 0) const noexcept override;
  [[nodiscard]] KvAccelResolution
  resolve(const KvAccelSupportQuery &query) const override;

  [[nodiscard]] std::uint32_t kv_lora_rank() const noexcept {
    return kv_lora_rank_;
  }
  [[nodiscard]] std::uint32_t qk_rope_head_dim() const noexcept {
    return qk_rope_head_dim_;
  }
  [[nodiscard]] std::uint32_t latent_dim() const noexcept {
    return kv_lora_rank_ + qk_rope_head_dim_;
  }

private:
  std::uint32_t page_tokens_ = kDefaultKvPageTokens;
  std::uint32_t kv_lora_rank_ = 0;
  std::uint32_t qk_rope_head_dim_ = 0;
  std::vector<KvLayerPolicy> policies_;
  std::vector<std::uint32_t> evictable_;
  std::vector<std::uint32_t> exempt_;
};

// [MODEL:DeepSeek-V4.1-Flash] 4-layer shared CSA2 Main KV (FP4 E2M1+E4M3 default,
// or BF16 fallback) + 8-layer FP8 Indexer geometry (~1.7 KiB/tok FP4).
class DeepSeekV41Csa2Adapter final : public KvArchitectureAdapter {
public:
  explicit DeepSeekV41Csa2Adapter(
      const QwenModelConfig &config,
      std::uint32_t page_tokens = kDefaultKvPageTokens);

  [[nodiscard]] KvArchAdapterKind kind() const noexcept override;
  [[nodiscard]] std::string_view name() const noexcept override;
  [[nodiscard]] std::uint32_t total_layers() const noexcept override;
  [[nodiscard]] std::uint32_t page_tokens() const noexcept override;
  [[nodiscard]] const std::vector<KvLayerPolicy> &
  layer_policies() const noexcept override;
  [[nodiscard]] const KvLayerPolicy &
  layer_policy(std::uint32_t layer_index) const override;
  [[nodiscard]] std::span<const std::uint32_t>
  evictable_layers() const noexcept override;
  [[nodiscard]] std::span<const std::uint32_t>
  exempt_layers() const noexcept override;
  [[nodiscard]] bool has_recurrent_state() const noexcept override;
  [[nodiscard]] bool uses_latent_kv_pages() const noexcept override;
  [[nodiscard]] bool allows_intra_session_cold_kv_recall() const noexcept override;
  [[nodiscard]] bool never_backtrack_recurrent_on_recall() const noexcept override;
  [[nodiscard]] bool
  supports_storage_format(KvStorageFormat format) const noexcept override;
  [[nodiscard]] bool
  supports_kv_dtype(std::string_view kv_dtype) const noexcept override;
  [[nodiscard]] std::uint64_t
  kv_page_bytes_per_layer(KvStorageFormat format) const override;
  [[nodiscard]] std::uint64_t
  kv_page_bytes_all_evictable_layers(KvStorageFormat format) const override;
  [[nodiscard]] std::uint32_t
  recommend_budget_tokens(std::uint32_t max_context,
                          std::uint64_t memory_budget_bytes = 0) const noexcept override;
  [[nodiscard]] KvAccelResolution
  resolve(const KvAccelSupportQuery &query) const override;

  [[nodiscard]] std::uint32_t index_owner_layer_count() const noexcept {
    return index_owner_layer_count_;
  }
  [[nodiscard]] std::uint32_t head_dim() const noexcept { return head_dim_; }
  [[nodiscard]] double
  effective_bytes_per_token(KvStorageFormat format) const noexcept;
  [[nodiscard]] std::uint64_t
  estimated_session_kv_bytes(KvStorageFormat format,
                             std::uint32_t tokens) const noexcept;
  [[nodiscard]] static bool
  is_actkv_recommended(KvStorageFormat format, std::uint32_t max_context,
                       std::uint32_t max_concurrency) noexcept;

private:
  std::uint32_t page_tokens_ = kDefaultKvPageTokens;
  std::uint32_t head_dim_ = 512;
  std::uint32_t index_owner_layer_count_ = 0;
  std::uint32_t index_head_dim_ = 64;
  std::uint32_t sliding_window_ = 128;
  std::vector<std::uint32_t> owner_compress_ratios_;
  std::vector<KvLayerPolicy> policies_;
  std::vector<std::uint32_t> evictable_;
  std::vector<std::uint32_t> exempt_;
};

class HybridSwaFullAttnAdapter final : public KvArchitectureAdapter {
public:
  explicit HybridSwaFullAttnAdapter(
      const QwenModelConfig &config,
      std::uint32_t page_tokens = kDefaultKvPageTokens);

  [[nodiscard]] KvArchAdapterKind kind() const noexcept override;
  [[nodiscard]] std::string_view name() const noexcept override;
  [[nodiscard]] std::uint32_t total_layers() const noexcept override;
  [[nodiscard]] std::uint32_t page_tokens() const noexcept override;
  [[nodiscard]] const std::vector<KvLayerPolicy> &
  layer_policies() const noexcept override;
  [[nodiscard]] const KvLayerPolicy &
  layer_policy(std::uint32_t layer_index) const override;
  [[nodiscard]] std::span<const std::uint32_t>
  evictable_layers() const noexcept override;
  [[nodiscard]] std::span<const std::uint32_t>
  exempt_layers() const noexcept override;
  [[nodiscard]] bool has_recurrent_state() const noexcept override;
  [[nodiscard]] bool uses_latent_kv_pages() const noexcept override;
  [[nodiscard]] bool allows_intra_session_cold_kv_recall() const noexcept override;
  [[nodiscard]] bool never_backtrack_recurrent_on_recall() const noexcept override;
  [[nodiscard]] bool
  supports_storage_format(KvStorageFormat format) const noexcept override;
  [[nodiscard]] bool
  supports_kv_dtype(std::string_view kv_dtype) const noexcept override;
  [[nodiscard]] std::uint64_t
  kv_page_bytes_per_layer(KvStorageFormat format) const override;
  [[nodiscard]] std::uint64_t
  kv_page_bytes_all_evictable_layers(KvStorageFormat format) const override;
  [[nodiscard]] std::uint32_t
  recommend_budget_tokens(std::uint32_t max_context,
                          std::uint64_t memory_budget_bytes = 0) const noexcept override;
  [[nodiscard]] KvAccelResolution
  resolve(const KvAccelSupportQuery &query) const override;

private:
  std::uint32_t page_tokens_ = kDefaultKvPageTokens;
  std::uint32_t kv_heads_ = 0;
  std::uint32_t head_dim_ = 0;
  std::vector<KvLayerPolicy> policies_;
  std::vector<std::uint32_t> evictable_;
  std::vector<std::uint32_t> exempt_;
};

// Automatically inspects `config.layer_types` and `config.is_mla` (NO hardcoded
// model-name branches).
[[nodiscard]] KvArchAdapterKind
detect_kv_arch_adapter_kind(const QwenModelConfig &config) noexcept;

[[nodiscard]] std::unique_ptr<KvArchitectureAdapter>
create_kv_architecture_adapter(const QwenModelConfig &config,
                               std::uint32_t page_tokens = kDefaultKvPageTokens);

} // namespace omlx::m5
