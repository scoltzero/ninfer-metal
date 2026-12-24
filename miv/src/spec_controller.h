#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "omlx_m5/types.h"

namespace omlx::m5::detail {

enum class SpecSearchMode {
  Off,
  Auto,
  On,
};

[[nodiscard]] inline SpecSearchMode parse_spec_search_mode(std::string_view text) {
  if (text.empty() || text == "auto" || text == "AUTO")
    return SpecSearchMode::Auto;
  if (text == "on" || text == "ON" || text == "1" || text == "true")
    return SpecSearchMode::On;
  if (text == "off" || text == "OFF" || text == "0" || text == "false")
    return SpecSearchMode::Off;
  throw std::invalid_argument("spec_search must be auto, on, or off");
}

[[nodiscard]] inline SpecSearchMode resolve_spec_search_mode(const LoadOptions &options) {
  if (const auto it = options.path_overrides.find("spec_search");
      it != options.path_overrides.end()) {
    return parse_spec_search_mode(it->second);
  }
  if (const char *env = std::getenv("OMLX_M5_SPEC_SEARCH"); env && *env) {
    return parse_spec_search_mode(env);
  }
  return parse_spec_search_mode(options.spec_search);
}

struct MtpDepthPolicy {
  std::uint32_t max_draft_tokens = kMaxMtpDraftTokens;
  bool fixed_depth = false;
};

[[nodiscard]] inline MtpDepthPolicy
resolve_mtp_depth_policy(const LoadOptions &options, std::uint32_t hidden_size,
                         std::uint32_t max_supported = kMaxMtpDraftTokens,
                         std::uint32_t default_max = kMaxMtpDraftTokens) {
  std::string_view raw;
  if (const auto it = options.path_overrides.find("mtp_draft_tokens");
      it != options.path_overrides.end()) {
    raw = it->second;
  } else if (const char *env = std::getenv("OMLX_M5_MTP_DRAFT_TOKENS");
             env && *env) {
    raw = env;
  }
  bool explicit_k = false;
  bool cli_k = false;
  std::uint32_t k = default_max;
  if (!raw.empty()) {
    std::uint32_t parsed = 0;
    const auto [end, err] =
        std::from_chars(raw.data(), raw.data() + raw.size(), parsed);
    if (err != std::errc{} || end != raw.data() + raw.size() || parsed == 0U ||
        parsed > max_supported) {
      throw std::invalid_argument("mtp_draft_tokens must be in [1, " +
                                  std::to_string(max_supported) + "]");
    }
    k = parsed;
    explicit_k = true;
  } else if (options.speculative.backend == SpeculativeBackend::mtp &&
             options.speculative.draft_tokens > 0U) {
    k = std::min(options.speculative.draft_tokens, max_supported);
    cli_k = true;
  }

  auto is_off_flag = [](std::string_view s) noexcept {
    return s == "0" || s == "off" || s == "OFF" || s == "false" || s == "FALSE";
  };
  auto is_on_flag = [](std::string_view s) noexcept {
    return s == "1" || s == "on" || s == "ON" || s == "true" || s == "TRUE";
  };

  std::string_view fixed_raw;
  if (const auto it = options.path_overrides.find("mtp_fixed_depth");
      it != options.path_overrides.end()) {
    fixed_raw = it->second;
  } else if (const char *env = std::getenv("OMLX_M5_MTP_FIXED_DEPTH");
             env && *env) {
    fixed_raw = env;
  }
  if (!fixed_raw.empty()) {
    if (is_on_flag(fixed_raw)) {
      return {.max_draft_tokens = k, .fixed_depth = true};
    }
    if (is_off_flag(fixed_raw)) {
      return {.max_draft_tokens = k, .fixed_depth = false};
    }
    throw std::invalid_argument(
        "mtp_fixed_depth must be on/1/true or off/0/false");
  }

  const auto spec_mode = resolve_spec_search_mode(options);
  // Tiny unit-test fixtures (hidden_size < 512) stay deterministic unless
  // spec_search="on" is explicitly set. Real models (hidden_size >= 512) enable
  // MtpDepthController by default, locking fixed depth when mtp_draft_tokens /
  // OMLX_M5_MTP_DRAFT_TOKENS is explicitly set without spec_search="on", or
  // when speculative.draft_tokens > 0 is paired with spec_search="off".
  const bool fixed =
      (hidden_size < 512U && spec_mode != SpecSearchMode::On) ||
      (explicit_k && spec_mode != SpecSearchMode::On) ||
      (cli_k && spec_mode == SpecSearchMode::Off);
  return {.max_draft_tokens = k, .fixed_depth = fixed};
}

struct SpecControllerConfig {
  SpecSearchMode mode = SpecSearchMode::Auto;
  std::uint32_t max_draft_tokens = 7;
  std::uint32_t max_slots = 1;
  std::uint32_t hidden_size = 5120;
  std::uint32_t num_layers = 64;
  std::uint32_t full_attn_layers = 16;
  std::uint32_t num_experts = 0;
  std::uint32_t experts_per_token = 0;
  double plain_margin = 1.05;
  std::uint32_t warmup_rounds = 4;
  std::uint32_t max_batch_verify_tokens = 48;
  std::uint32_t gpu_cores = 64;
  double bandwidth_scale_vs_ultra = 1.0;
  bool is_qwen4_exp = false;
  std::uint32_t qsa_kv_budget = 0;
  bool draft_is_q8 = false;
  // [MODEL:Qwen3.8-27B] Stage 1 dual-track DFlash2 MIVFP4 vs Q8 prior selection.
  bool draft_is_mivfp4 = false;
  // [MODEL:Muse-Glimmer-1.5-30B] Stage 4 Dense 52L (H=6656, b=16) priors & K=15.
  bool is_muse_glimmer = false;
  // [MODEL:Qwen3.8-Flash-Next] Distinguishes DFlash2 from embedded 1L MTP.
  bool draft_is_dflash2 = false;
  bool draft_narrow_vocab = false;
  // [MODEL:DeepSeek-V4.1] DSpark 3L MTP dynamic K in {3, 4, 5}.
  bool is_deepseek_v41_dspark = false;
  // [MODEL:DeepSeek-V4.1] S6-B deterministic ConfidenceCut threshold.
  double dsv41_confidence_threshold = 0.60;
  bool dsv41_use_confidence_cut = true;
};

struct SpecSlotQuery {
  std::size_t slot = 0;
  std::uint32_t max_k = 0;
  std::uint32_t context_tokens = 0;
  float temperature = -1.0F;
};

struct SpecSlotDecision {
  std::uint32_t k = 0;
  bool gated = false;
  bool probe = false;
};

// Qwen3.8-Flash-Next (is_qwen4_exp: 48L = 36L GDN + 12L QSA + 4-stream HC +
// 512x10 MoE + 1L MTP) calibrated physical cost model shared by
// AdaptiveSpecController and MtpDepthController.
inline constexpr std::uint32_t kQwen4NumExperts = 512U;
inline constexpr std::uint32_t kQwen4TopK = 10U;
// Finer-grained 512x10 routing pool (F=640, top_k/E=1.95% vs 3.13% on 256x8)
// exhibits steeper cross-token unique-expert divergence than 35B-A3B (0.727).
inline constexpr double kQwen4TokenCorrelation = 0.84;
// M=1 routed expert bytes = 48L * 10 * 3 * 2560 * 640 * 0.5625 B = 1.327 GB
// vs ~2.66 GB non-routed P3 traffic (36L GDN + 12L QSA + P3a HC + shared +
// router + lm_head + GDN state RW); time-weighted share ~0.36 accounting for
// scattered 68 GiB expert gathers vs coalesced dense NAX tiles.
inline constexpr double kQwen4RoutedWeightShare = 0.36;
inline constexpr std::uint32_t kQwen4Bm8SweetSpotRows = 8U;
inline constexpr std::uint32_t kQwen4Moe9MaxRows = 24U;
inline constexpr double kQwen4ArBaseMs = 6.5;
inline constexpr double kQwen4DraftBaseMs = 0.55;
inline constexpr double kQwen4DraftTokMs = 0.42;
inline constexpr double kQwen4CommitMs = 0.25;
inline constexpr double kQwen4DefaultMtpMarginalMs = 2.35;

// Maps the 4-way temperature routing table (request_intent.h: 0.2 direct/tools,
// 0.4 thinking+tools, 0.6 thinking chat, 0.7 direct chat) to an initial
// per-step survival prior before online EMA overrides it.
[[nodiscard]] constexpr double
qwen4_temperature_survival_prior(float temperature) noexcept {
  if (temperature < 0.0F) {
    return 0.72;
  }
  if (temperature <= 0.25F) {
    return 0.84;
  }
  if (temperature <= 0.45F) {
    return 0.72;
  }
  if (temperature <= 0.65F) {
    return 0.62;
  }
  return 0.52;
}

// Non-routed (dense NAX + 4-stream HC + 36L GDN + 12L QSA) dispatch-tier factor
// for is_qwen4_exp across actual Metal kernel row cutoffs:
// - M == 1:     t1 fused kernels (hc_all_t512, concat4_qkv_idx_t1)
// - M in 2..6:  BM=8 NAX + hc_all_mivfp4_bt_t512 (t <= 6) + fused GDN/QSA (t <= 8)
// - M in 7..8:  BM=8 NAX + hc_up_mix_bt (t <= 8, steps off hc_all_bt t <= 6)
// - M in 9..16: BM=16 NAX + unfused HC/GDN/QSA (crosses BM=8 cliff)
// - M in 17..24: BM=32 NAX
// - M > 24:     BM=32/64 NAX + unfused router
[[nodiscard]] constexpr double
qwen4_non_routed_factor(std::uint32_t total_tokens) noexcept {
  if (total_tokens <= 1U) {
    return 1.00;
  }
  if (total_tokens <= 6U) {
    return 1.05;
  }
  if (total_tokens <= 8U) {
    return 1.10;
  }
  if (total_tokens <= 16U) {
    return 1.30;
  }
  if (total_tokens <= 24U) {
    return 1.58;
  }
  return 2.00 + 0.02 * double(total_tokens - 24U);
}

// Routed 512x10 MoE kernel dispatch tier multiplier for is_qwen4_exp:
// - M <= 8:   single-dispatch moe9_mivfp4_ffn_fused_t512_bt (moe_nax.h:3248)
// - M 9..24:  3-dispatch moe9_mivfp4_bt (q4_moe9_bt_max_rows == 24)
// - M > 24:   7-dispatch sparse BM=8 moe_nax fallback (bucket_512_bm8)
[[nodiscard]] constexpr double
qwen4_moe_dispatch_factor(std::uint32_t total_tokens) noexcept {
  if (total_tokens <= kQwen4Bm8SweetSpotRows) {
    return 1.00;
  }
  if (total_tokens <= kQwen4Moe9MaxRows) {
    return 1.12;
  }
  return 1.30;
}

[[nodiscard]] constexpr std::uint32_t
qwen4_symmetric_max_k(std::uint32_t active_slots) noexcept {
  if (active_slots <= 1U) {
    return kMaxMtpDraftTokens;
  }
  if (active_slots <= 3U) {
    return 3U; // B=2 -> M<=8 (BM8); B=3 -> M<=12 (BM16)
  }
  return 2U; // B>=4 -> M<=12..16
}

struct Qwen4MtpBatchSlotInput {
  std::uint32_t max_allowed_k = 0;
  std::uint32_t preferred_k = 0;
  std::array<double, kMaxMtpDraftTokens> marginal_survival{};
  bool fixed_depth = false;
};

// Coordinates per-slot MTP draft depths for concurrent is_qwen4_exp batches
// against the BM=8 + moe9_ffn_fused_t512_bt sweet-spot budget:
// - B=2 (2 MTP slots, non_mtp_rows=0): enforces M_total <= 8 (e.g. (3,3) or
//   (4,2)/(5,1) when slot entropies differ).
// - B=2 heterogeneous (1 MTP slot + 1 T=1 slot, non_mtp_rows=1): remaining
//   budget is 8 - 1 = 7 rows (M_slot0 <= 7 -> K_0 up to 5!).
// - B=3..4: enforces M_total <= 16 (BM16); hard ceiling <= 24 (moe9_bt).
// When over budget, trims the draft token with the lowest marginal cumulative
// survival S(k-1) first, maximizing total expected committed tokens.
[[nodiscard]] inline std::vector<std::uint32_t>
allocate_qwen4_mtp_batch_depths(
    std::span<const Qwen4MtpBatchSlotInput> mtp_slots,
    std::uint32_t non_mtp_rows,
    std::uint32_t total_active_slots) noexcept {
  std::vector<std::uint32_t> ks(mtp_slots.size(), 0U);
  for (std::size_t i = 0; i < mtp_slots.size(); ++i) {
    ks[i] = std::min(mtp_slots[i].preferred_k, mtp_slots[i].max_allowed_k);
  }
  if (mtp_slots.empty() || total_active_slots <= 1U) {
    return ks;
  }
  const std::uint32_t row_budget =
      (total_active_slots <= 2U)
          ? kQwen4Bm8SweetSpotRows
          : (total_active_slots <= 4U ? 16U : kQwen4Moe9MaxRows);
  std::uint32_t total_rows = non_mtp_rows + std::uint32_t(mtp_slots.size());
  for (const std::uint32_t k : ks) {
    total_rows += k;
  }
  while (total_rows > row_budget) {
    std::size_t trim_idx = mtp_slots.size();
    double lowest_marginal = 2.0;
    std::uint32_t deepest_tie = 0U;
    for (std::size_t i = 0; i < mtp_slots.size(); ++i) {
      if (mtp_slots[i].fixed_depth || ks[i] == 0U) {
        continue;
      }
      const std::size_t pos =
          std::min<std::size_t>(ks[i] - 1U, kMaxMtpDraftTokens - 1U);
      const double marg = mtp_slots[i].marginal_survival[pos];
      if (trim_idx == mtp_slots.size() || marg < lowest_marginal - 1e-9 ||
          (std::abs(marg - lowest_marginal) <= 1e-9 && ks[i] > deepest_tie)) {
        trim_idx = i;
        lowest_marginal = marg;
        deepest_tie = ks[i];
      }
    }
    if (trim_idx == mtp_slots.size()) {
      break;
    }
    --ks[trim_idx];
    --total_rows;
  }
  return ks;
}

[[nodiscard]] inline double
compute_expected_unique_experts(std::uint32_t num_experts, std::uint32_t top_k,
                                std::uint32_t total_tokens, double token_corr,
                                std::uint32_t active_slots = 1U) noexcept {
  if (num_experts == 0U || top_k == 0U || total_tokens == 0U) {
    return 0.0;
  }
  if (top_k >= num_experts) {
    return double(num_experts);
  }
  if (total_tokens == 1U) {
    return double(top_k);
  }
  // Independent concurrent slots contribute 1.0 draw each at their slot head,
  // while intra-slot continuation tokens diverge at rate `token_corr`.
  const std::uint32_t slots =
      std::clamp<std::uint32_t>(active_slots, 1U, total_tokens);
  const double m_eff =
      double(slots) + token_corr * double(total_tokens - slots);
  const double miss_one = 1.0 - double(top_k) / double(num_experts);
  const double unique =
      double(num_experts) * (1.0 - std::pow(miss_one, m_eff));
  return std::clamp(unique, double(top_k), double(num_experts));
}

[[nodiscard]] inline double qwen4_verify_cost_multiplier(
    std::uint32_t total_tokens, std::uint32_t active_slots = 1U,
    std::uint32_t num_experts = kQwen4NumExperts,
    std::uint32_t top_k = kQwen4TopK) noexcept {
  if (total_tokens <= 1U) {
    return 1.0;
  }
  const std::uint32_t eff_experts =
      num_experts > 0U ? num_experts : kQwen4NumExperts;
  const std::uint32_t eff_top_k = top_k > 0U ? top_k : kQwen4TopK;
  const double u_m = compute_expected_unique_experts(
      eff_experts, eff_top_k, total_tokens, kQwen4TokenCorrelation,
      active_slots);
  const double expert_ratio = u_m / double(eff_top_k);
  return (1.0 - kQwen4RoutedWeightShare) *
             qwen4_non_routed_factor(total_tokens) +
         kQwen4RoutedWeightShare * expert_ratio *
             qwen4_moe_dispatch_factor(total_tokens);
}

// Per-slot amortized MTP cycle cost estimate (ms) for Qwen3.8-Flash-Next.
// When `other_rows == 0`, models a homogeneous `active_slots`-slot batch of
// depth `depth_k` (M_total = active_slots * (depth_k + 1)).
// When `other_rows > 0`, models a heterogeneous batch where this MTP slot runs
// alongside non-MTP peer rows (e.g. B=2 MTP + T=1 aux -> other_rows=1,
// M_total = depth_k + 2).
[[nodiscard]] inline double qwen4_mtp_cycle_cost_ms(
    std::uint32_t depth_k, std::uint32_t active_slots = 1U,
    std::uint32_t other_rows = 0U, double ar_base_ms = kQwen4ArBaseMs,
    double draft_base_ms = kQwen4DraftBaseMs,
    double draft_tok_ms = kQwen4DraftTokMs,
    double commit_ms = kQwen4CommitMs) noexcept {
  const std::uint32_t slots = std::max<std::uint32_t>(1U, active_slots);
  const std::uint32_t total_m =
      (other_rows > 0U) ? (depth_k + 1U + other_rows) : (slots * (depth_k + 1U));
  const std::uint32_t active_drafts =
      (depth_k == 0U) ? 0U : (other_rows > 0U ? 1U : slots);
  const double verify_ms =
      ar_base_ms * qwen4_verify_cost_multiplier(total_m, slots);
  const double draft_ms =
      (active_drafts == 0U)
          ? 0.0
          : (draft_base_ms + draft_tok_ms * double(depth_k)) *
                (1.0 + 0.35 * double(active_drafts - 1U));
  const double c_ms =
      (active_drafts == 0U)
          ? 0.0
          : commit_ms * (1.0 + 0.15 * double(active_drafts - 1U));
  return std::max(0.05, (verify_ms + draft_ms + c_ms) / double(slots));
}

// Adaptive speculative depth & MoE bandwidth controller combining:
// 1. SpecSearch online position-conditional survival S(1..K) EMA.
// 2. TensorFold DraftDepth plain_guard (plain_margin = 1.05) + exponential probe backoff.
// 3. P12 / H1-M calibrated MoE unique-expert coupon-collector cost U(M)
//    (256x8 rho=0.727 and Qwen3.8-Flash-Next 512x10 rho=0.84 + BM8/moe9 cliffs).
// 4. Non-concave lookahead (and exact B=2) batch goodput allocator.
class AdaptiveSpecController final {
public:
  static constexpr std::size_t kMaxDepth = 7;
  static constexpr std::size_t kMaxExtendedDepth = 15;
  // Calibrated to M5 Ultra H1-M Qwen3.6-35B-A3B route trace:
  // M=1 -> U(1)=8.00, M=8 -> U(8)=45.00, M=32 -> U(32)=134.8.
  static constexpr double kDefaultTokenCorrelation = 0.727;
  static constexpr double kQwen4TokenCorrelationParam = kQwen4TokenCorrelation;
  // [MODEL:Qwen4-35B-A3B] Stage 5 B=1 dynamic draft depth K in {3, 4, 5, 7}
  // (exact zero-pad verify ICB buckets M in {4, 5, 6, 8}; never K=6 -> M=7->8).
  // Parallel BM=8 BF16 DFlash2 + Stage 5 QSA cost curve allows pos-0 survival
  // down to ~0.14 before adversarial backoff [2, 8] rounds to K=0.
  static constexpr double kQwen4_35bAdversarialPos0Floor = 0.14;
  static constexpr std::uint32_t kQwen4_35bInitBackoffRounds = 2U;
  static constexpr std::uint32_t kQwen4_35bMaxBackoffRounds = 8U;
  static constexpr double kQwen4_35bHysteresisMargin = 0.03;
  static constexpr double kQwen4_35bLowTempDownsizeMargin = 0.08;
  static constexpr double kQwen4_35bS9LowTempDownsizeMargin = 0.16;
  static constexpr double kQwen4_35bS9LowTempUpgradeMargin = 0.01;
  static constexpr double kQwen4_35bS9LowTempHoldPos0Floor = 0.62;
  static constexpr std::uint32_t kQwen4_35bS9LowTempProbeInterval = 12U;
  static constexpr double kQwen4_35bS9HighTempPrior = 0.65;
  static constexpr std::uint32_t kQwen4_35bAntiLockProbeInterval = 24U;
  static constexpr double kQwen4_35bSmoothAlpha = 0.06;
  static constexpr double kDsv41SmoothAlpha = 0.18;
  // [MODEL:Qwen3.8-Flash-Next] Stage 5C Phase B.3 post-NAX-HC DFlash2 calibration on M5 Ultra (80c):
  // - Live verify_profiles 20K B=1 GPU curve at M={0,1..8}:
  //   {1.000, 1.000, 1.318, 1.430, 1.590, 1.740, 1.862, 1.981, 2.099} (8.014..16.819 ms).
  // - Empirical packed DFlash2 Q8 draft slot slope ~= 0.15 across B=1..4.
  static constexpr double kFlashNextDflashAdversarialPos0Floor = 0.20;
  static constexpr double kFlashNextDflashSlotSlope = 0.15;
  static constexpr double kFlashNextHighTempPrior = 0.66;
  static constexpr std::uint32_t kFlashNextHighTempWarmK = 5U;
  static constexpr double kFlashNextUpgradeHysteresisMargin = 0.01;
  static constexpr std::uint32_t kFlashNextHighTempProbeInterval = 36U;
  static constexpr std::array<double, 9> kFlashNextDflashB1VerifyMult{
      1.0, 1.0, 1.318, 1.430, 1.590, 1.740, 1.862, 1.981, 2.099};
  // [MODEL:Qwen3.8-27B] Stage 5/6 empirical B=1 verify curve (vs AR=16.318 ms)
  // on M5 Ultra 80c (M=8: 1.244, M=12: 1.339, M=16: 1.392).
  static constexpr std::array<double, 17> kQwen38_27bB1VerifyMult{
      1.0,   1.0,   1.202, 1.208, 1.213, 1.222, 1.225, 1.235, 1.244,
      1.298, 1.312, 1.326, 1.339, 1.353, 1.366, 1.379, 1.392};
  // [MODEL:Muse-Glimmer-1.5-30B] Stage 4 empirical B=1 verify curve (vs AR=18.145 ms)
  // on M5 Ultra 80c: M=8=21.194 (1.168), M=12=19.584 (1.079), M=16=19.796 (1.091).
  // BM=16 + BN=32 + SwiGLU64_v2 makes M=12..16 strictly faster than M=8!
  static constexpr std::array<double, 17> kMuse15_30bB1VerifyMult{
      1.0,   1.0,   1.120, 1.125, 1.130, 1.145, 1.161, 1.164, 1.168,
      1.079, 1.079, 1.079, 1.079, 1.082, 1.085, 1.088, 1.091};
  static constexpr double kQwen38_27bDflashSlotSlope = 0.38;
  static constexpr double kQwen38_27bDynUpgradeHysteresis = 0.02;
  static constexpr double kQwen38_27bDynDowngradeHysteresis = 0.04;
  static constexpr std::uint32_t kQwen38_27bDynProbeInterval = 24U;

  explicit AdaptiveSpecController(const SpecControllerConfig &cfg = {})
      : cfg_(cfg), slots_(std::max<std::size_t>(1, cfg.max_slots)) {
    const bool is_moe = cfg_.num_experts > 0 && cfg_.experts_per_token > 0;
    if (cfg_.is_deepseek_v41_dspark) {
      ema_ar_base_ms_ = 16.5;
      ema_draft_base_ms_ = 2.6;
      ema_draft_tok_ms_ = 0.08;
      ema_commit_ms_ = 0.45;
      dsv41_verify_ema_ms_ = {17.2, 17.2, 24.0, 27.2, 30.4,
                              33.6, 36.8, 40.0, 43.2};
      dsv41_verify_observed_.fill(false);
      dsv41_any_verify_observed_ = false;
    } else if (cfg_.is_qwen4_exp) {
      if (cfg_.hidden_size <= 2048U) {
        // [MODEL:Qwen4-35B-A3B] Post-Stage-5/6B calibrated M5 Ultra 16K priors for
        // h=2048, E=256 (35B-A3B): Pure AR ~5.15 ms, BF16 DFlash2 host round
        // d_host(K) = 1.74 + 0.030*K ms (1.77 ms @ K=1 .. 1.95 ms @ K=7),
        // fused Q8 W8A16 DFlash2 host round d_host(K) = 1.44 + 0.030*K ms
        // (1.47 ms @ K=1 .. 1.65 ms @ K=7), select+commit ~0.08 ms.
        ema_ar_base_ms_ = is_qwen4_35b_a3b() ? 5.15 : 5.85;
        ema_draft_base_ms_ =
            is_qwen4_35b_a3b()
                ? ((cfg_.draft_is_q8 ? 1.44 : 1.74) -
                   (cfg_.draft_narrow_vocab ? 0.18 : 0.0))
                : 1.65;
        ema_draft_tok_ms_ = is_qwen4_35b_a3b() ? 0.030 : 0.02;
        ema_commit_ms_ = is_qwen4_35b_a3b() ? 0.08 : 0.20;
      } else if (is_qwen38_flash_next_dflash2()) {
        // [MODEL:Qwen3.8-Flash-Next] Stage 5C post-NAX-HC calibrated M5 Ultra priors for
        // DFlash2 (Q8: 1.95 host = 1.65 GPU + 0.30, BF16: 2.55, AR: 8.01 ms, commit: 0.17 ms).
        ema_ar_base_ms_ = 8.01;
        ema_draft_base_ms_ = cfg_.draft_is_q8 ? 1.95 : 2.55;
        ema_draft_tok_ms_ = 0.030;
        ema_commit_ms_ = 0.17;
      } else {
        // Priors calibrated to Qwen3.8-Flash-Next-MIVFP4e-P3 (180B-A6.04B,
        // 512x10 MoE + 36L GDN + 12L QSA + 4-stream HC + 1L MTP) on M5 Ultra.
        ema_ar_base_ms_ = kQwen4ArBaseMs;
        ema_draft_base_ms_ = kQwen4DraftBaseMs;
        ema_draft_tok_ms_ = kQwen4DraftTokMs;
        ema_commit_ms_ = kQwen4CommitMs;
      }
    } else if (is_moe) {
      // Priors calibrated from M5 Ultra 35B-A3B + parallel block-diffusion DFlash2:
      // DFlash2 proposes all K<=7 tokens in ONE BM=8 NAX forward + ~0.03ms/tok selector.
      ema_ar_base_ms_ = 7.7;
      ema_draft_base_ms_ = 5.4;
      ema_draft_tok_ms_ = 0.03;
      ema_commit_ms_ = 0.75;
    } else if (is_muse_glimmer_15_30b_dense() && cfg_.draft_is_dflash2 &&
               !muse15_s4_spec_unlock_disabled()) {
      // [MODEL:Muse-Glimmer-1.5-30B] Stage 4 M5 Ultra (80c) calibrated priors:
      // Pure AR = 18.15 ms; standalone K=15 MIVFP4 = 3.26 ms (2.80 + 0.030*15),
      // Q8 ~4.20 ms base, BF16 ~7.85 ms base (+0.030*K); commit ~0.05 ms.
      ema_ar_base_ms_ = 18.15;
      ema_draft_base_ms_ =
          cfg_.draft_is_mivfp4 ? 2.80 : (cfg_.draft_is_q8 ? 4.20 : 7.85);
      ema_draft_tok_ms_ = 0.030;
      ema_commit_ms_ = 0.05;
    } else if (is_qwen38_27b_dense() && cfg_.draft_is_dflash2 &&
               !q27b_spec_priors_disabled()) {
      // [MODEL:Qwen3.8-27B] Stage 4/5 M5 Ultra (80-core) calibrated priors:
      // Pure AR = 16.32 ms; standalone/5L-fused DFlash2 MIVFP4=2.40 ms base / Q8=3.05 ms base / BF16=5.80 ms base (+ 0.030*K); commit=0.25 ms.
      ema_ar_base_ms_ = 16.32;
      ema_draft_base_ms_ =
          cfg_.draft_is_mivfp4 ? 2.40 : (cfg_.draft_is_q8 ? 3.05 : 5.80);
      ema_draft_tok_ms_ = 0.030;
      ema_commit_ms_ = 0.25;
    } else {
      // Priors calibrated from M5 Ultra 64c 27B + DFlash2 parallel block-diffusion:
      // DFlash2 proposes all K<=7 tokens in ONE BM=8 NAX forward (~7.6ms base)
      // plus ~0.03ms per-token GPU selector step.
      ema_ar_base_ms_ = 24.4;
      ema_draft_base_ms_ = 7.4;
      ema_draft_tok_ms_ = 0.03;
      ema_commit_ms_ = 0.80;
    }
    if (cfg_.hidden_size < 1024) {
      const double scale =
          std::max(0.02, double(cfg_.hidden_size) / 5120.0) *
          std::max(0.05, double(cfg_.num_layers) / 64.0);
      ema_ar_base_ms_ *= scale;
      ema_draft_base_ms_ *= scale;
      ema_draft_tok_ms_ *= scale;
      ema_commit_ms_ *= scale;
    }
    const double bw_scale =
        (std::isfinite(cfg_.bandwidth_scale_vs_ultra) &&
         cfg_.bandwidth_scale_vs_ultra > 0.0)
            ? std::clamp(cfg_.bandwidth_scale_vs_ultra, 0.08, 2.0)
            : 1.0;
    const double bw_inv = 1.0 / bw_scale;
    ema_ar_base_ms_ *= bw_inv;
    ema_draft_base_ms_ *= bw_inv;
    if (cfg_.is_qwen4_exp && cfg_.hidden_size > 2048U && !cfg_.draft_is_dflash2) {
      ema_draft_tok_ms_ *= bw_inv;
    }
    kv_unit_base_ms_ = 0.085 * bw_inv;
    for (auto &slot : slots_) {
      reset_slot_state(slot, -1.0F);
      if (is_qwen4_35b_a3b() || is_qwen38_flash_next_dflash2()) {
        slot.backoff_interval = kQwen4_35bInitBackoffRounds;
      }
    }
  }

  [[nodiscard]] SpecSearchMode mode() const noexcept { return cfg_.mode; }
  [[nodiscard]] double kv_unit_base_ms() const noexcept {
    return kv_unit_base_ms_;
  }
  [[nodiscard]] double ema_ar_base_ms() const noexcept {
    return ema_ar_base_ms_;
  }
  [[nodiscard]] double ema_draft_base_ms() const noexcept {
    return ema_draft_base_ms_;
  }

  // [MODEL:Qwen4-35B-A3B] Stage 5B (WI-D4): Decide whether skipping DFlash2
  // draft scoring for a deterministic forced chain of length `forced_len` beats
  // running a full-width DFlash2 speculative round on expected goodput.
  [[nodiscard]] bool should_skip_draft_for_forced_chain(
      const SpecSlotQuery &query, std::uint32_t forced_len,
      bool is_thinking_budget) const noexcept {
    if (forced_len < 2U) {
      return false;
    }
    if (is_thinking_budget) {
      return true;
    }
    if (const char *env = std::getenv("OMLX_M5_Q4_S10_GRAMMAR_SKIP_MIN_M");
        env != nullptr && env[0] != '\0') {
      std::uint32_t parsed = 0U;
      const std::string_view raw(env);
      const auto [end, err] =
          std::from_chars(raw.data(), raw.data() + raw.size(), parsed);
      if (err == std::errc{} && end == raw.data() + raw.size() &&
          parsed >= 2U) {
        return forced_len >= parsed;
      }
    }
    if (cfg_.hidden_size < 512U) {
      return true;
    }
    const auto &st = slots_[std::min(query.slot, slots_.size() - 1U)];
    const std::uint32_t limit =
        std::min<std::uint32_t>(query.max_k, std::uint32_t(kMaxDepth));
    const std::uint32_t ref_k =
        std::min<std::uint32_t>(limit, st.last_b1_k > 0U ? st.last_b1_k : limit);
    if (ref_k == 0U || forced_len >= ref_k) {
      return true;
    }
    const std::uint32_t w = forced_len + 1U;
    const std::uint32_t skip_eff_m =
        (forced_len == 6U && is_qwen4_35b_a3b()) ? 8U : w;
    const double kv_unit_ms =
        (double(cfg_.full_attn_layers) / 16.0) * kv_unit_base_ms_;
    const double row_tiles = double((w + 15U) / 16U);
    const std::uint32_t eff_ctx =
        (cfg_.qsa_kv_budget > 0U)
            ? std::min(query.context_tokens, cfg_.qsa_kv_budget)
            : query.context_tokens;
    const double skip_kv_ms =
        (double(eff_ctx) / 1024.0) * kv_unit_ms * row_tiles;
    const double skip_ms = std::max(
        0.05, ema_ar_base_ms_ * verify_cost_multiplier(skip_eff_m, 1U) +
                  skip_kv_ms + ema_commit_ms_);
    const double skip_goodput = double(w) / skip_ms;

    const std::array<SpecSlotQuery, 1> q_one{query};
    const std::array<std::uint32_t, 1> k_one{ref_k};
    const double dflash_ms = predict_batch_ms(q_one, k_one);
    double dflash_exp = std::max(expected_tokens(query.slot, ref_k),
                                 expected_tokens_smooth(query.slot, ref_k));
    if (st.observed_rounds < cfg_.warmup_rounds && query.temperature >= 0.0F &&
        query.temperature <= 0.25F) {
      dflash_exp = std::max(dflash_exp, std::min(double(ref_k + 1U), 5.8));
    }
    const double dflash_goodput = dflash_exp / dflash_ms;
    return skip_goodput >= dflash_goodput * 1.03;
  }

  void reset_slot(std::size_t slot_idx, float temperature = -1.0F) {
    if (slot_idx < slots_.size()) {
      const bool dflash_dyn =
          is_qwen4_35b_a3b() || is_qwen38_flash_next_dflash2();
      const bool q27b_dyn = is_qwen38_27b_dense_dflash2_dyn() ||
                            is_muse_glimmer_15_30b_dense_dflash2_dyn();
      const bool seed_temp =
          (cfg_.is_qwen4_exp && cfg_.hidden_size > 2048U) || dflash_dyn ||
          q27b_dyn;
      reset_slot_state(slots_[slot_idx], seed_temp ? temperature : -1.0F);
      if (dflash_dyn) {
        auto &st = slots_[slot_idx];
        st.backoff_interval = kQwen4_35bInitBackoffRounds;
        if (temperature >= 0.50F) {
          const double hi_prior =
              is_qwen38_flash_next_dflash2()
                  ? kFlashNextHighTempPrior
                  : (q4_s9_spec_policy_disabled() ? 0.58
                                                  : kQwen4_35bS9HighTempPrior);
          seed_survival_prior(st, hi_prior);
          st.last_b1_k = is_qwen38_flash_next_dflash2()
                             ? kFlashNextHighTempWarmK
                             : 4U;
        } else {
          if (temperature >= 0.0F && temperature <= 0.25F) {
            seed_survival_prior(st, 0.82);
          }
          st.last_b1_k = std::uint32_t(kMaxDepth);
        }
      } else if (q27b_dyn) {
        auto &st = slots_[slot_idx];
        if (temperature >= 0.50F) {
          seed_survival_prior(st, 0.66);
          st.last_b1_k = 7U;
        } else if (temperature >= 0.0F && temperature <= 0.25F) {
          seed_survival_prior(st, 0.82);
          st.last_b1_k = std::min<std::uint32_t>(cfg_.max_draft_tokens, 11U);
        } else {
          seed_survival_prior(st, 0.72);
          st.last_b1_k = 7U;
        }
      }
    }
  }

  // [MODEL:Qwen4-35B-A3B] Immediately exit gated K=0 backoff and reset degraded
  // <think>-phase survival EMA when </think> transitions into answer generation
  // so the answer phase rebounds to full K=max_k on the very next round (even
  // at T=0.6, bypassing the high-T initial thinking warmup cap).
  void on_thinking_phase_exit(std::size_t slot_idx,
                              float temperature = -1.0F) noexcept {
    reset_slot(slot_idx, temperature);
    if ((is_qwen4_35b_a3b() || is_qwen38_flash_next_dflash2()) &&
        slot_idx < slots_.size()) {
      auto &st = slots_[slot_idx];
      seed_survival_prior(st, 0.82);
      st.temp_seeded = true;
      st.post_think_rebound = true;
      st.last_b1_k = std::uint32_t(kMaxDepth);
      st.rounds_below_max_k = 0U;
    } else if ((is_qwen38_27b_dense_dflash2_dyn() ||
                is_muse_glimmer_15_30b_dense_dflash2_dyn()) &&
               slot_idx < slots_.size()) {
      auto &st = slots_[slot_idx];
      seed_survival_prior(st, 0.84);
      st.temp_seeded = true;
      st.post_think_rebound = true;
      st.last_b1_k = std::min<std::uint32_t>(cfg_.max_draft_tokens, 15U);
      st.rounds_below_max_k = 0U;
    }
  }

  [[nodiscard]] static double
  expected_unique_experts(std::uint32_t num_experts, std::uint32_t top_k,
                          std::uint32_t total_tokens,
                          double token_corr = kDefaultTokenCorrelation,
                          std::uint32_t active_slots = 1U) noexcept {
    return compute_expected_unique_experts(num_experts, top_k, total_tokens,
                                           token_corr, active_slots);
  }

  [[nodiscard]] static double nax_band_factor(std::uint32_t total_tokens) noexcept {
    if (total_tokens <= 1)
      return 1.00;
    if (total_tokens <= 8)
      return 1.07; // BM=8 single y-tile
    if (total_tokens <= 16)
      return 1.24; // #5309 Skinny NAX RF=2
    if (total_tokens <= 32)
      return 1.52; // #5309 Skinny NAX RF=4
    if (total_tokens <= 48)
      return 1.85; // #5309 Skinny NAX RF=6
    return 2.35 + 0.015 * double(total_tokens - 48);
  }

  [[nodiscard]] double
  verify_cost_multiplier(std::uint32_t total_m,
                         std::uint32_t active_slots = 1U) const noexcept {
    if (total_m <= 1U)
      return 1.0;
    const bool is_moe = cfg_.num_experts > 0U && cfg_.experts_per_token > 0U;
    if (!is_moe) {
      // [MODEL:Muse-Glimmer-1.5-30B] Stage 4 empirical B=1 verify curve (M=1..16).
      if (is_muse_glimmer_15_30b_dense() && cfg_.draft_is_dflash2 &&
          !muse15_s4_spec_unlock_disabled() && active_slots <= 1U &&
          total_m <= 16U) {
        return kMuse15_30bB1VerifyMult[total_m];
      }
      // [MODEL:Qwen3.8-27B] Use Stage 5/6 calibrated B=1 verify curve (M=1..16).
      if (is_qwen38_27b_dense() && cfg_.draft_is_dflash2 &&
          !q27b_spec_priors_disabled() && active_slots <= 1U && total_m <= 16U) {
        return kQwen38_27bB1VerifyMult[total_m];
      }
      return nax_band_factor(total_m);
    }
    if (cfg_.is_qwen4_exp) {
      if (cfg_.hidden_size <= 2048U) {
        const double u_m = expected_unique_experts(
            cfg_.num_experts, cfg_.experts_per_token, total_m,
            kDefaultTokenCorrelation, active_slots);
        const double expert_ratio = u_m / double(cfg_.experts_per_token);
        if (is_qwen4_35b_a3b() && active_slots <= 1U && total_m <= 8U) {
          // [MODEL:Qwen4-35B-A3B] Post-Stage-5 16K B=1 calibration on M5 Ultra
          // (<= 0.9% error across M in {1,2,3,4,5,6,8}: 1.000, 1.289, 1.413,
          //  1.533, 1.651, 1.766, 1.988). B>=2 keeps the multi-slot curve below.
          return 0.985 + 0.178 * expert_ratio;
        }
        // [MODEL:Qwen4-35B-A3B] Qwen4-35B-A3B (h<=2048, E=256) routed experts are ~22% of verify cost across M=2..64 (no M=8->9 cliff).
        return 0.78 * nax_band_factor(total_m) + 0.22 * expert_ratio;
      }
      if (is_qwen38_flash_next_dflash2()) {
        // [MODEL:Qwen3.8-Flash-Next] Exact Stage 4 16K B=1 curve + smooth multi-slot curve.
        if (active_slots <= 1U && total_m <= 8U) {
          return kFlashNextDflashB1VerifyMult[total_m];
        }
        const double u_m = expected_unique_experts(
            cfg_.num_experts, cfg_.experts_per_token, total_m,
            kQwen4TokenCorrelationParam, active_slots);
        const double expert_ratio = u_m / double(cfg_.experts_per_token);
        return 0.90 * nax_band_factor(total_m) + 0.255 * expert_ratio;
      }
      return qwen4_verify_cost_multiplier(total_m, active_slots,
                                          cfg_.num_experts,
                                          cfg_.experts_per_token);
    }
    // 256x8 MoE: ~40% shared/attention/router + ~60% routed expert weights at M=1.
    // Expert weight bytes scale directly with unique routed experts U(M) / top_k.
    const double u_m = expected_unique_experts(
        cfg_.num_experts, cfg_.experts_per_token, total_m,
        kDefaultTokenCorrelation, active_slots);
    const double expert_ratio = u_m / double(cfg_.experts_per_token);
    return 0.40 * nax_band_factor(total_m) + 0.60 * expert_ratio;
  }

  [[nodiscard]] SpecSlotDecision select_single_depth(const SpecSlotQuery &query) {
    const std::array<SpecSlotQuery, 1> batch{query};
    return select_batch_depths(batch).front();
  }

  [[nodiscard]] std::vector<SpecSlotDecision>
  select_batch_depths(std::span<const SpecSlotQuery> queries) {
    std::vector<SpecSlotDecision> out(queries.size());
    if (queries.empty())
      return out;

    const bool is_qwen4_flash = cfg_.is_qwen4_exp && cfg_.hidden_size > 2048U;
    const bool is_qwen4_35b = cfg_.is_qwen4_exp && cfg_.hidden_size <= 2048U;
    const bool qwen4_35b_a3b = is_qwen4_35b_a3b();
    const bool qwen38_flash_dflash2 = is_qwen38_flash_next_dflash2();
    const bool dynamic_b1 = qwen4_35b_a3b || qwen38_flash_dflash2;

    // Seed temperature-routed survival priors on fresh Flash-Next (h > 2048)
    // slots before any observed rounds arrive (skip B=1 DFlash2, which seeds
    // its dedicated T>=0.50 K=4 warmup inside the dynamic B=1 block below).
    if (is_qwen4_flash && !(qwen38_flash_dflash2 && queries.size() == 1U)) {
      for (const auto &q : queries) {
        if (q.temperature >= 0.0F && q.slot < slots_.size()) {
          auto &st = slots_[q.slot];
          if (st.observed_rounds == 0U && !st.temp_seeded) {
            seed_survival_prior(st, qwen4_temperature_survival_prior(q.temperature));
            st.temp_seeded = true;
          }
        }
      }
    }

    // Off mode, tiny unit-test fixtures, or dense DFlash2 up to
    // B <= max_bounded_slots in Auto mode: deterministic fixed max_k. On dense
    // Apple10 NAX up to B=4 (nax_band_factor(8..32) == 1.07..1.52) on Ultra/Max
    // (gpu_cores > 20), packed DFlash2 drafts all slots in one shared-weight
    // pass and target verification streams weights once, whereas gating to K=0
    // drops into non-T-domain verify(M=1)+commit and hurts goodput. On Pro/Base
    // (gpu_cores <= 20), tighten to B <= 2 so B >= 3 uses bandwidth-aware gating.
    const bool small_fixture = cfg_.hidden_size < 512;
    const bool is_moe = cfg_.num_experts > 0 && cfg_.experts_per_token > 0;

    // [MODEL:DeepSeek-V4.1] S3-C DSpark 3L MTP dynamic K in {3, 4, 5} (M in {4, 5, 6}).
    // Never gates to K=0; uses smooth survival + measured verify_ema[M] + 2% hysteresis
    // + +1 probe every 12 rounds when tail survival >= 0.50.
    if (cfg_.is_deepseek_v41_dspark && cfg_.mode == SpecSearchMode::Auto &&
        queries.size() == 1U) {
      const auto &q = queries[0];
      const std::uint32_t limit = std::min<std::uint32_t>(q.max_k, 5U);
      if (limit <= 3U) {
        out[0].k = limit;
        return out;
      }
      auto &st = slots_[std::min(q.slot, slots_.size() - 1U)];
      if (st.observed_rounds == 0U && !st.temp_seeded && q.temperature >= 0.0F) {
        const double prior = (q.temperature <= 0.25F)
                                 ? 0.90
                                 : ((q.temperature >= 0.50F) ? 0.65 : 0.75);
        seed_survival_prior(st, prior);
        st.temp_seeded = true;
      }
      const std::uint32_t warm_rounds =
          std::min<std::uint32_t>(cfg_.warmup_rounds, 2U);
      if (st.observed_rounds < warm_rounds) {
        const std::uint32_t warm_k =
            (q.temperature >= 0.50F) ? std::min<std::uint32_t>(limit, 4U) : limit;
        st.last_b1_k = warm_k;
        st.rounds_below_max_k = 0U;
        out[0].k = warm_k;
        return out;
      }
      auto goodput_for_k = [&](std::uint32_t k) -> double {
        const double e_toks = expected_tokens_smooth(q.slot, k);
        const double draft_ms =
            ema_draft_base_ms_ + ema_draft_tok_ms_ * double(k);
        const std::size_t m_idx =
            std::min<std::size_t>(k + 1U, dsv41_verify_ema_ms_.size() - 1U);
        const double ver_ms = dsv41_verify_ema_ms_[m_idx];
        const double tot_ms = std::max(0.05, draft_ms + ver_ms + ema_commit_ms_);
        return e_toks / tot_ms;
      };
      const std::uint32_t last_k =
          std::clamp<std::uint32_t>(st.last_b1_k, 3U, limit);
      const double last_gp = goodput_for_k(last_k);
      std::uint32_t best_k = last_k;
      double best_gp = last_gp;
      for (std::uint32_t cand : {3U, 4U, 5U}) {
        if (cand > limit) continue;
        const double gp = goodput_for_k(cand);
        if (gp > best_gp) {
          best_gp = gp;
          best_k = cand;
        }
      }
      std::uint32_t chosen =
          (best_k != last_k && best_gp > last_gp * 1.02) ? best_k : last_k;
      if (chosen < limit) {
        ++st.rounds_below_max_k;
        if (st.rounds_below_max_k >= 12U &&
            st.smooth_survival[chosen - 1U] >= 0.50) {
          chosen += 1U;
          st.rounds_below_max_k = 0U;
          out[0].probe = true;
        }
      } else {
        st.rounds_below_max_k = 0U;
      }
      st.last_b1_k = chosen;
      out[0].k = chosen;
      return out;
    }

    // [MODEL:Qwen4-35B-A3B] Stage 5 Work Item 3: B=1 dynamic draft depth
    // K in {3, 4, 5, 7} (exact verify ICB buckets M in {4, 5, 6, 8}; never K=6
    // which pads M=7 -> M=8).
    // [MODEL:Qwen3.8-Flash-Next] Stage 4 WI4.2 B=1 DFlash2 dynamic K in {3, 4, 5, 7}.
    if (cfg_.mode == SpecSearchMode::Auto && !small_fixture && dynamic_b1 &&
        cfg_.gpu_cores >= 16U && queries.size() == 1U) {
      const auto &q = queries[0];
      const std::uint32_t limit =
          std::min<std::uint32_t>(q.max_k, std::uint32_t(kMaxDepth));
      if (limit == 0U) {
        out[0].k = 0U;
        return out;
      }
      auto &st = slots_[std::min(q.slot, slots_.size() - 1U)];
      if (st.observed_rounds == 0U && !st.temp_seeded && q.temperature >= 0.0F) {
        if (st.post_think_rebound || q.temperature <= 0.25F) {
          seed_survival_prior(st, 0.82);
          st.last_b1_k = std::uint32_t(kMaxDepth);
        } else if (q.temperature >= 0.50F) {
          seed_survival_prior(st, qwen38_flash_dflash2 ? kFlashNextHighTempPrior
                                                      : 0.58);
          st.last_b1_k = qwen38_flash_dflash2 ? kFlashNextHighTempWarmK : 4U;
        } else {
          seed_survival_prior(st, 0.72);
          st.last_b1_k = std::uint32_t(kMaxDepth);
        }
        st.temp_seeded = true;
      }

      // 1. Temperature-aware safe warmup: T<=0.25 (W1/W4) and </think> answer
      //    rebound observe full K=limit (7) immediately; T>=0.50 warms up at
      //    K=4 (M=5) before ramping or pruning cleanly.
      if (st.observed_rounds < cfg_.warmup_rounds) {
        const std::uint32_t warm_k =
            (!st.post_think_rebound && q.temperature >= 0.50F)
                ? std::min<std::uint32_t>(
                      limit,
                      qwen38_flash_dflash2 ? kFlashNextHighTempWarmK : 4U)
                : limit;
        st.in_gated_backoff = false;
        st.backoff_interval = kQwen4_35bInitBackoffRounds;
        st.backoff_remaining = 0U;
        st.last_b1_k = warm_k;
        st.rounds_below_max_k = 0U;
        out[0].k = warm_k;
        return out;
      }
      st.post_think_rebound = false;

      // 2. Preserve Stage 2B/3 adversarial pos-0 collapse floor and bounded
      //    [2, 8]-round backoff-to-K=0 with full BM=8 K=limit probes.
      const double adv_floor = qwen38_flash_dflash2
                                   ? kFlashNextDflashAdversarialPos0Floor
                                   : kQwen4_35bAdversarialPos0Floor;
      if (st.survival[0] < adv_floor) {
        if (!st.in_gated_backoff) {
          st.in_gated_backoff = true;
          st.backoff_interval = kQwen4_35bInitBackoffRounds;
          st.backoff_remaining = st.backoff_interval;
        }
        if (st.backoff_remaining > 0U) {
          --st.backoff_remaining;
          out[0].k = 0U;
          out[0].gated = true;
          return out;
        }
        st.backoff_interval = std::min<std::uint32_t>(
            kQwen4_35bMaxBackoffRounds, st.backoff_interval * 2U);
        st.backoff_remaining = st.backoff_interval;
        st.rounds_below_max_k = 0U;
        out[0].k = limit;
        out[0].probe = true;
        return out;
      }

      // 3. Active goodput optimization over exact zero-pad buckets {3, 4, 5, 7}.
      st.in_gated_backoff = false;
      st.backoff_interval = kQwen4_35bInitBackoffRounds;
      st.backoff_remaining = 0U;

      static constexpr std::array<std::uint32_t, 4> kExactBuckets{3U, 4U, 5U,
                                                                  7U};
      std::array<std::uint32_t, 4> cands{};
      std::size_t n_cands = 0U;
      for (const std::uint32_t b : kExactBuckets) {
        if (b <= limit) {
          cands[n_cands++] = b;
        }
      }
      if (n_cands == 0U) {
        st.last_b1_k = limit;
        st.rounds_below_max_k = 0U;
        out[0].k = limit;
        return out;
      }

      std::uint32_t best_k = cands[0];
      double best_g = -1.0;
      bool prev_valid = false;
      double prev_g = -1.0;
      for (std::size_t idx = 0U; idx < n_cands; ++idx) {
        const std::uint32_t cand = cands[idx];
        const std::array<std::uint32_t, 1> k_one{cand};
        const double ms = predict_batch_ms(queries, k_one);
        const double g = expected_tokens_smooth(q.slot, cand) / ms;
        if (g >= best_g - 1e-12) {
          best_g = g;
          best_k = cand;
        }
        if (cand == st.last_b1_k) {
          prev_valid = true;
          prev_g = g;
        }
      }

      std::uint32_t chosen_k = best_k;
      const bool s9_low_temp = qwen4_35b_a3b && !q4_s9_spec_policy_disabled() &&
                               q.temperature >= 0.0F && q.temperature <= 0.25F;
      const double hyst_margin =
          (qwen38_flash_dflash2 && best_k > st.last_b1_k)
              ? kFlashNextUpgradeHysteresisMargin
              : (s9_low_temp
                     ? ((best_k < st.last_b1_k)
                            ? kQwen4_35bS9LowTempDownsizeMargin
                            : kQwen4_35bS9LowTempUpgradeMargin)
                     : ((best_k < st.last_b1_k && q.temperature >= 0.0F &&
                         q.temperature <= 0.25F)
                            ? kQwen4_35bLowTempDownsizeMargin
                            : kQwen4_35bHysteresisMargin));
      if (prev_valid && best_k != st.last_b1_k &&
          best_g <= prev_g * (1.0 + hyst_margin)) {
        chosen_k = st.last_b1_k;
      }
      if (s9_low_temp && st.last_b1_k == limit && chosen_k < limit &&
          st.smooth_survival[0] >= kQwen4_35bS9LowTempHoldPos0Floor) {
        chosen_k = limit;
      }

      // 4. Periodic anti-lock probe while below probe target so a stream
      //    transitioning from high-entropy prose into structured code
      //    refreshes tail survival directly. For Flash-Next T>=0.50, probe at
      //    K=5 (every 36 rounds) instead of K=7 to avoid the M=8 slowdown cliff.
      const bool fn_high_temp_probe =
          qwen38_flash_dflash2 && !st.post_think_rebound &&
          q.temperature >= 0.50F;
      const std::uint32_t probe_target =
          fn_high_temp_probe ? std::min<std::uint32_t>(limit, 5U) : limit;
      const std::uint32_t probe_interval =
          fn_high_temp_probe
              ? kFlashNextHighTempProbeInterval
              : (s9_low_temp
                     ? kQwen4_35bS9LowTempProbeInterval
                     : AdaptiveSpecController::kQwen4_35bAntiLockProbeInterval);
      if (chosen_k < probe_target &&
          probe_target >= (fn_high_temp_probe ? 5U : std::uint32_t(kMaxDepth))) {
        ++st.rounds_below_max_k;
        if (st.rounds_below_max_k >= probe_interval) {
          st.rounds_below_max_k = 0U;
          out[0].k = probe_target;
          out[0].probe = true;
          return out;
        }
      } else {
        st.rounds_below_max_k = 0U;
      }

      st.last_b1_k = chosen_k;
      out[0].k = chosen_k;
      return out;
    }

    // [MODEL:Muse-Glimmer-1.5-30B] Native block_size=16: M=16 (19.80 ms) beats
    // M=8 (21.19 ms) by 1.40 ms on M5 Ultra, so always lock B=1 to full max_k<=15.
    if (cfg_.mode == SpecSearchMode::Auto && !small_fixture &&
        is_muse_glimmer_15_30b_dense_dflash2_dyn() && cfg_.gpu_cores >= 16U &&
        queries.size() == 1U && queries[0].max_k > 7U) {
      const auto &q = queries[0];
      const std::uint32_t limit = std::min<std::uint32_t>(
          q.max_k, std::uint32_t(kMaxExtendedDepth));
      auto &st = slots_[std::min(q.slot, slots_.size() - 1U)];
      st.last_b1_k = limit;
      st.post_think_rebound = false;
      out[0].k = limit;
      return out;
    }

    // [MODEL:Qwen3.8-27B] Stage 6 WI6.1b-dyn: B=1 dynamic draft depth
    // K in {7, 11, 15} (verify buckets M in {8, 12, 16}) when limit > 7.
    if (cfg_.mode == SpecSearchMode::Auto && !small_fixture &&
        is_qwen38_27b_dense_dflash2_dyn() && cfg_.gpu_cores >= 16U &&
        queries.size() == 1U && queries[0].max_k > 7U) {
      const auto &q = queries[0];
      const std::uint32_t limit = std::min<std::uint32_t>(
          q.max_k, std::uint32_t(kMaxExtendedDepth));
      auto &st = slots_[std::min(q.slot, slots_.size() - 1U)];
      if (st.observed_rounds == 0U && !st.temp_seeded && q.temperature >= 0.0F) {
        if (st.post_think_rebound) {
          seed_survival_prior(st, 0.84);
          st.last_b1_k = std::min<std::uint32_t>(limit, 15U);
        } else if (q.temperature <= 0.25F) {
          seed_survival_prior(st, 0.82);
          st.last_b1_k = std::min<std::uint32_t>(limit, 11U);
        } else if (q.temperature >= 0.50F) {
          seed_survival_prior(st, 0.66);
          st.last_b1_k = 7U;
        } else {
          seed_survival_prior(st, 0.72);
          st.last_b1_k = 7U;
        }
        st.temp_seeded = true;
      }

      if (st.observed_rounds < cfg_.warmup_rounds) {
        const std::uint32_t warm_k =
            st.post_think_rebound
                ? std::min<std::uint32_t>(limit, 15U)
                : ((q.temperature >= 0.0F && q.temperature <= 0.25F)
                       ? std::min<std::uint32_t>(limit, 11U)
                       : 7U);
        st.in_gated_backoff = false;
        st.backoff_remaining = 0U;
        st.last_b1_k = warm_k;
        st.rounds_below_max_k = 0U;
        out[0].k = warm_k;
        return out;
      }
      st.post_think_rebound = false;

      static constexpr std::array<std::uint32_t, 3> kQ27bBuckets{7U, 11U, 15U};
      std::array<std::uint32_t, 3> cands{};
      std::size_t n_cands = 0U;
      for (const std::uint32_t b : kQ27bBuckets) {
        if (b <= limit) {
          cands[n_cands++] = b;
        }
      }
      if (n_cands == 0U) {
        st.last_b1_k = limit;
        st.rounds_below_max_k = 0U;
        out[0].k = limit;
        return out;
      }

      std::uint32_t best_k = cands[0];
      double best_g = -1.0;
      bool prev_valid = false;
      double prev_g = -1.0;
      for (std::size_t idx = 0U; idx < n_cands; ++idx) {
        const std::uint32_t cand = cands[idx];
        const std::array<std::uint32_t, 1> k_one{cand};
        const double ms = predict_batch_ms(queries, k_one);
        const double g = expected_tokens_smooth(q.slot, cand) / ms;
        if (g >= best_g - 1e-12) {
          best_g = g;
          best_k = cand;
        }
        if (cand == st.last_b1_k) {
          prev_valid = true;
          prev_g = g;
        }
      }

      std::uint32_t chosen_k = best_k;
      if (prev_valid && best_k != st.last_b1_k) {
        const double margin = (best_k > st.last_b1_k)
                                  ? kQwen38_27bDynUpgradeHysteresis
                                  : kQwen38_27bDynDowngradeHysteresis;
        if (best_g <= prev_g * (1.0 + margin)) {
          chosen_k = st.last_b1_k;
        }
      }

      if (chosen_k < limit && st.survival[0] >= 0.76) {
        ++st.rounds_below_max_k;
        if (st.rounds_below_max_k >= kQwen38_27bDynProbeInterval) {
          st.rounds_below_max_k = 0U;
          const std::uint32_t next_tier =
              (chosen_k < 11U) ? std::min<std::uint32_t>(limit, 11U) : limit;
          out[0].k = next_tier;
          out[0].probe = true;
          return out;
        }
      } else {
        st.rounds_below_max_k = 0U;
      }

      st.last_b1_k = chosen_k;
      out[0].k = chosen_k;
      return out;
    }

    const std::size_t max_bounded_slots = (cfg_.gpu_cores <= 20u) ? 2U : 4U;
    const bool auto_dense_bounded =
        (cfg_.mode == SpecSearchMode::Auto && !is_moe &&
         queries.size() <= max_bounded_slots);
    // [MODEL:Qwen4-35B-A3B] Keep parallel DFlash2 K active up to B<=8 on M5 Ultra
    // unless all active streams collapse below 14% pos-0 survival.
    // [MODEL:Qwen3.8-Flash-Next] Keep parallel DFlash2 K bounded-active for B<=4
    // unless all active streams collapse below 20% pos-0 survival.
    bool qwen4_all_adversarial = !queries.empty();
    if (qwen4_35b_a3b || qwen38_flash_dflash2) {
      const double adv_floor = qwen38_flash_dflash2
                                   ? kFlashNextDflashAdversarialPos0Floor
                                   : kQwen4_35bAdversarialPos0Floor;
      for (const auto &q : queries) {
        if (q.slot >= slots_.size()) {
          qwen4_all_adversarial = false;
          break;
        }
        const auto &st = slots_[q.slot];
        if (st.observed_rounds < cfg_.warmup_rounds ||
            st.survival[0] >= adv_floor) {
          qwen4_all_adversarial = false;
          break;
        }
      }
    } else if (is_qwen4_35b) {
      for (const auto &q : queries) {
        if (q.slot >= slots_.size()) {
          qwen4_all_adversarial = false;
          break;
        }
        const auto &st = slots_[q.slot];
        if (st.observed_rounds < cfg_.warmup_rounds || st.survival[0] >= 0.35) {
          qwen4_all_adversarial = false;
          break;
        }
      }
    }
    const std::size_t qwen4_ultra_max_bounded_slots =
        (cfg_.gpu_cores >= 64U)
            ? (qwen4_35b_a3b ? 8U : 4U)
            : ((cfg_.gpu_cores >= 28U)
                   ? (qwen4_35b_a3b ? 4U : 2U)
                   : 2U);
    const bool auto_qwen4_ultra_bounded =
        (cfg_.mode == SpecSearchMode::Auto && !small_fixture &&
         (is_qwen4_35b || qwen38_flash_dflash2) && cfg_.gpu_cores >= 16U &&
         queries.size() <= qwen4_ultra_max_bounded_slots &&
         !qwen4_all_adversarial);
    if (cfg_.mode == SpecSearchMode::Off ||
        (cfg_.mode == SpecSearchMode::Auto && small_fixture) ||
        auto_dense_bounded || auto_qwen4_ultra_bounded) {
      const bool allow_concur_tile_trim =
          (cfg_.mode == SpecSearchMode::Auto && !small_fixture &&
           (auto_dense_bounded || auto_qwen4_ultra_bounded) &&
           queries.size() >= 2U);
      for (std::size_t i = 0; i < queries.size(); ++i) {
        const std::uint32_t dense_k_cap =
            (!cfg_.is_qwen4_exp && !is_moe && queries.size() == 1U &&
             ((cfg_.hidden_size == 5120U && cfg_.num_layers == 64U) ||
              (is_muse_glimmer_15_30b_dense() &&
               !muse15_s4_spec_unlock_disabled())))
                ? 15U
                : std::uint32_t(kMaxDepth);
        std::uint32_t limit =
            std::min<std::uint32_t>(queries[i].max_k, dense_k_cap);
        if (auto_qwen4_ultra_bounded && qwen4_35b_a3b &&
            queries.size() >= 5U) {
          // [MODEL:Qwen4-35B-A3B] At B=5..7 on M5 Ultra, cap per-slot verify K<=4
          // (M<=40..48 Skinny NAX RF<=6) within max_batch_verify_tokens share.
          // At B=8, K=4 yields total_m=40 > 32, falling off fused t<=32
          // hc_nax_bm32 and concat4 kernels; cap B>=8 at K<=3 (total_m=32).
          const std::uint32_t share_cap =
              (cfg_.max_batch_verify_tokens > queries.size())
                  ? std::uint32_t(
                        (cfg_.max_batch_verify_tokens / queries.size()) - 1U)
                  : 0U;
          std::uint32_t b5_8_cap = 4U;
          if (queries.size() >= 8U && ![]() noexcept {
                const char *v = std::getenv("OMLX_M5_DISABLE_Q4_B8_K3_CAP");
                return v != nullptr && std::string_view(v) == "1";
              }()) {
            b5_8_cap = 3U;
          }
          limit = std::min<std::uint32_t>({limit, share_cap, b5_8_cap});
        } else if (auto_qwen4_ultra_bounded && qwen4_35b_a3b &&
                   !q4_s9_spec_policy_disabled() && queries.size() == 4U &&
                   queries[i].context_tokens >= 4096U) {
          // [MODEL:Qwen4-35B-A3B] Stage 9 WI9.1a: at B=4 (>=4K ctx), K=7 (M=32)
          // spills out of M<=24 fast paths (hybrid_concat4 / q8_zram). Cap K<=3
          // (M=16) for T>=0.50 and K<=4 (M=20 <= 24) for low-T.
          const std::uint32_t share_cap =
              (cfg_.max_batch_verify_tokens > queries.size())
                  ? std::uint32_t(
                        (cfg_.max_batch_verify_tokens / queries.size()) - 1U)
                  : 0U;
          const std::uint32_t b4_cap =
              (queries[i].temperature >= 0.50F) ? 3U : 4U;
          limit = std::min<std::uint32_t>({limit, share_cap, b4_cap});
        } else if (auto_qwen4_ultra_bounded && qwen4_35b_a3b &&
                   cfg_.gpu_cores < 64U && queries.size() >= 2U) {
          // Tier BM=8 / BM=16 verify caps on M5 Max (32c/40c) and M5 Pro (16c/20c).
          const std::uint32_t share_cap =
              (cfg_.max_batch_verify_tokens > queries.size())
                  ? std::uint32_t(
                        (cfg_.max_batch_verify_tokens / queries.size()) - 1U)
                  : 0U;
          std::uint32_t tier_cap = 3U;
          if (cfg_.gpu_cores >= 28U) {
            if (queries.size() == 2U) {
              tier_cap = 5U;
            } else if (queries.size() == 3U) {
              tier_cap = 4U;
            } else {
              tier_cap = (queries[i].temperature >= 0.50F) ? 3U : 4U;
            }
          }
          limit = std::min<std::uint32_t>({limit, share_cap, tier_cap});
        } else if (auto_qwen4_ultra_bounded && qwen38_flash_dflash2 &&
                   queries.size() >= 2U) {
          // [MODEL:Qwen3.8-Flash-Next] Stage 4 empirical BM8/BM16 caps:
          // B=2 -> K<=3 (M=8 BM=8), B=3 -> K<=4 (M=15 BM=16), B=4 -> K<=3 (M=16 BM=16).
          const std::uint32_t share_cap =
              (cfg_.max_batch_verify_tokens > queries.size())
                  ? std::uint32_t(
                        (cfg_.max_batch_verify_tokens / queries.size()) - 1U)
                  : 0U;
          const std::uint32_t fn_b_cap = (queries.size() == 3U) ? 4U : 3U;
          limit = std::min<std::uint32_t>({limit, share_cap, fn_b_cap});
        } else if (is_muse_glimmer_15_30b_dense() &&
                   !muse15_s4_spec_unlock_disabled() &&
                   queries.size() >= 2U &&
                   ![]() noexcept {
                     const char *v =
                         std::getenv("OMLX_M5_DISABLE_MUSE15_S5_CONC_CAP");
                     return v != nullptr && std::string_view(v) == "1";
                   }()) {
          // [MODEL:Muse-Glimmer-1.5-30B] Stage 5 concurrent cap targeting M<=16
          // single-tile verify sweet spot (override via OMLX_M5_MUSE15_CONC_CAP_K).
          const std::uint32_t share_cap =
              (cfg_.max_batch_verify_tokens > queries.size())
                  ? std::uint32_t(
                        (cfg_.max_batch_verify_tokens / queries.size()) - 1U)
                  : 0U;
          std::uint32_t muse_cap =
              (queries.size() == 2U)
                  ? 7U
                  : ((queries.size() == 3U)
                         ? 4U
                         : ((queries.size() == 4U)
                                ? 3U
                                : ((queries.size() <= 6U) ? 2U : 1U)));
          if (const char *ov = std::getenv("OMLX_M5_MUSE15_CONC_CAP_K")) {
            const unsigned long parsed = std::strtoul(ov, nullptr, 10);
            if (parsed >= 1UL && parsed <= 7UL) {
              muse_cap = std::uint32_t(parsed);
            }
          }
          limit = std::min<std::uint32_t>({limit, share_cap, muse_cap});
        }
        std::uint32_t chosen_k = limit;
        if (allow_concur_tile_trim && limit > 3U &&
            (queries[i].context_tokens >= 8192U ||
             (auto_qwen4_ultra_bounded && qwen4_35b_a3b &&
              queries.size() >= 5U)) &&
            queries[i].slot < slots_.size()) {
          auto &st = slots_[queries[i].slot];
          if (st.observed_rounds >= cfg_.warmup_rounds) {
            if (st.survival[2] < 0.24) {
              st.concur_k_trimmed = true;
            } else if (st.survival[2] >= 0.30) {
              st.concur_k_trimmed = false;
            }
            if (st.concur_k_trimmed) {
              chosen_k = (st.survival[1] < 0.36)
                             ? 3U
                             : std::min<std::uint32_t>(4U, limit);
            }
          }
        }
        if (auto_qwen4_ultra_bounded && chosen_k > 0U &&
            queries[i].slot < slots_.size()) {
          auto &st = slots_[queries[i].slot];
          st.in_gated_backoff = false;
          st.backoff_interval = (qwen4_35b_a3b || qwen38_flash_dflash2)
                                    ? kQwen4_35bInitBackoffRounds
                                    : 8U;
          st.backoff_remaining = 0;
        }
        out[i].k = chosen_k;
      }
      return out;
    }

    const std::uint32_t B = std::uint32_t(queries.size());

    // Check if any active slot with max_k > 0 is still in initial warmup.
    // Exceptions: under 256x8 MoE concurrency (B >= 3) or Qwen4 512x10 MoE
    // concurrency (B >= 2), apply bandwidth-aware allocation immediately even
    // during warmup to avoid crossing BM8 / causing an expert-read storm.
    // For Qwen4-35B-A3B (h<=2048) on M5 Ultra, allow bounded K<=3 warmup at
    // B>=5 so DFlash2 measures real survival instead of cold-gating.
    bool any_warmup = false;
    for (const auto &q : queries) {
      if (q.max_k > 0 && q.slot < slots_.size() &&
          slots_[q.slot].observed_rounds < cfg_.warmup_rounds) {
        any_warmup = true;
        break;
      }
    }
    const bool q4_ultra_high_b_warmup =
        (is_qwen4_35b && cfg_.gpu_cores >= 64u && B >= 5U);
    const bool skip_warmup_for_budget =
        ((is_moe && B >= 3U) || (is_qwen4_flash && B >= 2U)) &&
        !q4_ultra_high_b_warmup;
    if (cfg_.mode == SpecSearchMode::Auto && any_warmup &&
        !skip_warmup_for_budget) {
      std::uint32_t total_m = B;
      const std::uint32_t warmup_k_cap =
          q4_ultra_high_b_warmup ? 3u : std::uint32_t(kMaxDepth);
      for (std::size_t i = 0; i < queries.size(); ++i) {
        std::uint32_t warm_limit = queries[i].max_k;
        if (is_qwen4_flash && queries[i].temperature >= 0.0F) {
          const float temp = queries[i].temperature;
          if (temp <= 0.25F) {
            warm_limit = std::min(warm_limit, 4U);
          } else if (temp <= 0.45F) {
            warm_limit = std::min(warm_limit, 3U);
          } else if (temp <= 0.65F) {
            warm_limit = std::min(warm_limit, 2U);
          } else {
            warm_limit = std::min(warm_limit, 1U);
          }
        }
        const std::uint32_t cap =
            total_m < cfg_.max_batch_verify_tokens
                ? std::min<std::uint32_t>(
                      {warm_limit, warmup_k_cap,
                       cfg_.max_batch_verify_tokens - total_m})
                : 0u;
        out[i].k = cap;
        total_m += cap;
      }
      return out;
    }

    std::vector<std::uint32_t> k_alloc(queries.size(), 0u);
    const double r0 = evaluate_batch_goodput(queries, k_alloc);

    // Coordinate-lookahead greedy search over K_b in [0..max_k_b] subject to
    // sum(K_b + 1) <= max_batch_verify_tokens. Lookahead across delta=1..max_k
    // jumps cleanly across the fixed draft_base_ms startup cost at K=0 -> K>0.
    std::uint32_t total_m = B;
    double current_goodput = r0;
    for (;;) {
      double best_goodput = current_goodput;
      std::size_t best_idx = queries.size();
      std::uint32_t best_next_k = 0;

      for (std::size_t i = 0; i < queries.size(); ++i) {
        const std::uint32_t limit =
            std::min<std::uint32_t>(queries[i].max_k, std::uint32_t(kMaxDepth));
        if (k_alloc[i] >= limit)
          continue;
        for (std::uint32_t cand_k = k_alloc[i] + 1; cand_k <= limit; ++cand_k) {
          const std::uint32_t delta = cand_k - k_alloc[i];
          if (total_m + delta > cfg_.max_batch_verify_tokens)
            break;
          const std::uint32_t prev = k_alloc[i];
          k_alloc[i] = cand_k;
          const double g = evaluate_batch_goodput(queries, k_alloc);
          k_alloc[i] = prev;
          if (g > best_goodput + 1e-9) {
            best_goodput = g;
            best_idx = i;
            best_next_k = cand_k;
          }
        }
      }
      if (best_idx == queries.size())
        break;
      total_m += (best_next_k - k_alloc[best_idx]);
      k_alloc[best_idx] = best_next_k;
      current_goodput = best_goodput;
    }

    // Exact 2-slot search (<= 64 pairs) prevents asymmetric B=2 allocations
    // (e.g. T=0.2 + T=0.4 or MTP + T=1) from getting trapped near BM8 / HC cliffs.
    if (queries.size() == 2U) {
      const std::uint32_t lim0 =
          std::min<std::uint32_t>(queries[0].max_k, std::uint32_t(kMaxDepth));
      const std::uint32_t lim1 =
          std::min<std::uint32_t>(queries[1].max_k, std::uint32_t(kMaxDepth));
      std::array<std::uint32_t, 2> pair_k{0U, 0U};
      for (std::uint32_t k0 = 0U; k0 <= lim0; ++k0) {
        for (std::uint32_t k1 = 0U; k1 <= lim1; ++k1) {
          const std::uint32_t cand_m = 2U + k0 + k1;
          if (cand_m > cfg_.max_batch_verify_tokens) {
            break;
          }
          pair_k = {k0, k1};
          const double g = evaluate_batch_goodput(queries, pair_k);
          if (g > current_goodput + 1e-9) {
            current_goodput = g;
            k_alloc[0] = k0;
            k_alloc[1] = k1;
            total_m = cand_m;
          }
        }
      }
    } else if (queries.size() > 2U) {
      // Joint uniform lookahead across >=3 slots prevents 1-coordinate greedy
      // search from getting trapped below a nax_band_factor step cliff (e.g. M=16->32).
      std::vector<std::uint32_t> uniform_k(queries.size(), 0u);
      for (std::uint32_t cand_k = 1u; cand_k <= std::uint32_t(kMaxDepth); ++cand_k) {
        std::uint32_t cand_m = B;
        for (std::size_t i = 0; i < queries.size(); ++i) {
          const std::uint32_t limit =
              std::min<std::uint32_t>(queries[i].max_k, std::uint32_t(kMaxDepth));
          uniform_k[i] = std::min(cand_k, limit);
          cand_m += uniform_k[i];
        }
        if (cand_m > cfg_.max_batch_verify_tokens)
          break;
        const double g = evaluate_batch_goodput(queries, uniform_k);
        if (g > current_goodput + 1e-9) {
          current_goodput = g;
          k_alloc = uniform_k;
          total_m = cand_m;
        }
      }
    }

    // Scale plain_margin by the fraction of speculable slots (max_k > 0) so
    // heterogeneous batches (e.g. B=2 MTP + T=1 auxiliary stream) are not
    // unfairly gated when the non-speculative peer dilutes the aggregate ratio.
    std::uint32_t speculable_slots = 0U;
    for (const auto &q : queries) {
      if (q.max_k > 0U) {
        ++speculable_slots;
      }
    }
    const double eff_plain_margin =
        (speculable_slots > 0U && speculable_slots < B)
            ? (1.0 + (cfg_.plain_margin - 1.0) *
                         (double(speculable_slots) / double(B)))
            : cfg_.plain_margin;
    const bool wins_over_plain =
        current_goodput >= eff_plain_margin * r0 && total_m > B;

    const std::uint32_t probe_row_cap =
        (is_qwen4_flash && B == 2U)
            ? std::min(cfg_.max_batch_verify_tokens, kQwen4Bm8SweetSpotRows)
            : cfg_.max_batch_verify_tokens;
    // [MODEL:Qwen4-35B-A3B] Cap gated backoff to [2, 8] rounds (never 128) and
    // probe at full BM=8 K<=7 on B=1 (same ~1.46 ms parallel draft cost).
    const std::uint32_t init_backoff =
        qwen4_35b_a3b ? kQwen4_35bInitBackoffRounds : 8U;
    const std::uint32_t max_backoff =
        qwen4_35b_a3b ? kQwen4_35bMaxBackoffRounds : 128U;
    const std::uint32_t max_probe_k =
        (is_qwen4_flash && B >= 2U)
            ? 2U
            : ((qwen4_35b_a3b && B == 1U) ? std::uint32_t(kMaxDepth) : 3U);

    bool probe_scheduled = false;
    for (std::size_t i = 0; i < queries.size(); ++i) {
      const std::uint32_t limit =
          std::min<std::uint32_t>(queries[i].max_k, std::uint32_t(kMaxDepth));
      auto &st = slots_[std::min(queries[i].slot, slots_.size() - 1)];
      if (limit == 0) {
        out[i].k = 0;
        continue;
      }
      if (wins_over_plain && k_alloc[i] > 0) {
        out[i].k = k_alloc[i];
        st.in_gated_backoff = false;
        st.backoff_interval = init_backoff;
        st.backoff_remaining = 0;
      } else {
        // Plain guard triggered for this slot (negative/marginal speculation).
        if (!st.in_gated_backoff) {
          st.in_gated_backoff = true;
          st.backoff_interval = init_backoff;
          st.backoff_remaining = st.backoff_interval;
        }
        if (st.backoff_remaining > 0) {
          --st.backoff_remaining;
          out[i].k = 0;
          out[i].gated = true;
        } else if ((!probe_scheduled || qwen4_35b_a3b) &&
                   total_m + std::min<std::uint32_t>(max_probe_k, limit) <=
                       probe_row_cap) {
          // Periodic lightweight probe to detect reasoning -> code transition.
          const std::uint32_t probe_k =
              std::min<std::uint32_t>(max_probe_k, limit);
          out[i].k = probe_k;
          out[i].probe = true;
          total_m += probe_k;
          probe_scheduled = true;
          st.backoff_interval =
              std::min<std::uint32_t>(max_backoff, st.backoff_interval * 2u);
          st.backoff_remaining = st.backoff_interval;
        } else {
          out[i].k = 0;
          out[i].gated = true;
        }
      }
    }
    return out;
  }

  void observe_ar_step(double decode_ms) noexcept {
    if (decode_ms > 0.01 && std::isfinite(decode_ms)) {
      ema_ar_base_ms_ = 0.80 * ema_ar_base_ms_ + 0.20 * decode_ms;
    }
  }

  void observe_round(std::size_t slot_idx, std::uint32_t depth_k,
                     std::uint32_t accepted_proposals, bool unclipped_by_budget,
                     double draft_ms, double verify_ms, double commit_ms,
                     std::uint32_t batch_total_m = 0,
                     bool cold_context_projection = false,
                     std::uint32_t active_slots = 1U) noexcept {
    auto &st = slots_[std::min(slot_idx, slots_.size() - 1)];
    if (depth_k > 0) {
      ++st.observed_rounds;
      const bool q27b_dyn = is_qwen38_27b_dense_dflash2_dyn() ||
                            is_muse_glimmer_15_30b_dense_dflash2_dyn();
      const std::size_t max_track =
          q27b_dyn ? kMaxExtendedDepth : kMaxDepth;
      const std::size_t observed_positions =
          unclipped_by_budget
              ? std::min<std::size_t>(depth_k, max_track)
              : std::min<std::size_t>(accepted_proposals, max_track);
      for (std::size_t j = 0; j < observed_positions; ++j) {
        const double hit = (accepted_proposals >= j + 1) ? 1.0 : 0.0;
        st.survival[j] = 0.82 * st.survival[j] + 0.18 * hit;
        if (j > 0 && st.survival[j] > st.survival[j - 1])
          st.survival[j] = st.survival[j - 1];
      }
      // Propagate decay to unobserved deeper positions when early rejection occurs
      // so low-acceptance streams quickly pull down tail optimism.
      if (unclipped_by_budget && accepted_proposals < depth_k) {
        for (std::size_t j = depth_k; j < max_track; ++j) {
          const double prev = st.survival[j - 1];
          st.survival[j] = std::min(st.survival[j], prev * 0.85);
        }
      } else if (unclipped_by_budget && accepted_proposals == depth_k &&
                 depth_k < max_track) {
        for (std::size_t j = depth_k; j < max_track; ++j) {
          const double prev = st.survival[j - 1];
          st.survival[j] =
              std::min(prev, 0.82 * st.survival[j] + 0.18 * (prev * 0.82));
        }
      }
      // [MODEL:Qwen4-35B-A3B] Smooth low-variance EMA (alpha=0.06, ~11-round
      // half-life) + zero-censoring geometric tail extrapolation for B=1
      // dynamic K selection so heavy-tail W1/answer sweeps never prematurely
      // drop off K=7 and censored K=3..4 rounds track true tail survival.
      // [MODEL:Qwen3.8-Flash-Next] Enabled for B=1 DFlash2 dynamic K as well.
      // [MODEL:Qwen3.8-27B] Enabled up to kMaxExtendedDepth=15 for K in {7,11,15}.
      const bool dflash_dyn =
          is_qwen4_35b_a3b() || is_qwen38_flash_next_dflash2() || q27b_dyn ||
          cfg_.is_deepseek_v41_dspark;
      if (dflash_dyn) {
        const double smooth_alpha = cfg_.is_deepseek_v41_dspark
                                        ? kDsv41SmoothAlpha
                                        : kQwen4_35bSmoothAlpha;
        for (std::size_t j = 0; j < observed_positions; ++j) {
          const double hit = (accepted_proposals >= j + 1U) ? 1.0 : 0.0;
          st.smooth_survival[j] =
              (1.0 - smooth_alpha) * st.smooth_survival[j] +
              smooth_alpha * hit;
          if (j > 0 && st.smooth_survival[j] > st.smooth_survival[j - 1]) {
            st.smooth_survival[j] = st.smooth_survival[j - 1];
          }
        }
        if (observed_positions >= 2U && observed_positions < max_track) {
          const double prev1 = st.smooth_survival[observed_positions - 1U];
          const double prev2 = st.smooth_survival[observed_positions - 2U];
          const double r_tail =
              (prev2 > 1e-4) ? std::clamp(prev1 / prev2, 0.15, 0.90) : 0.40;
          for (std::size_t j = observed_positions; j < max_track; ++j) {
            const double proj = st.smooth_survival[j - 1U] * r_tail;
            st.smooth_survival[j] = std::min(
                st.smooth_survival[j - 1U],
                (1.0 - smooth_alpha) * st.smooth_survival[j] +
                    smooth_alpha * proj);
          }
        }
      }
      if (!cold_context_projection && draft_ms > 0.01 &&
          std::isfinite(draft_ms)) {
        const double est_base = std::max(0.05, draft_ms - ema_draft_tok_ms_ * double(depth_k));
        ema_draft_base_ms_ = 0.80 * ema_draft_base_ms_ + 0.20 * est_base;
      }
      // [MODEL:Qwen4-35B-A3B] Fast 1-round probe recovery out of gated K=0
      // backoff: any K=7 probe accepting >= 1 proposal already emits >= 2
      // tokens in one BM=8 round (beating K=0 verify(M=1)), so exit gated
      // backoff immediately instead of re-locking for another interval.
      const double adv_floor = is_qwen38_flash_next_dflash2()
                                   ? kFlashNextDflashAdversarialPos0Floor
                                   : kQwen4_35bAdversarialPos0Floor;
      if (!cfg_.is_deepseek_v41_dspark && dflash_dyn && st.in_gated_backoff &&
          accepted_proposals >= 1U) {
        st.survival[0] = std::max(st.survival[0], adv_floor + 0.02);
        if (accepted_proposals >= 2U) {
          st.survival[1] = std::max(st.survival[1], 0.18);
        }
        st.in_gated_backoff = false;
        st.backoff_interval = kQwen4_35bInitBackoffRounds;
        st.backoff_remaining = 0U;
      }
    }
    const std::uint32_t eff_m =
        batch_total_m > 0 ? batch_total_m : (depth_k + 1u);
    if (verify_ms > 0.01 && std::isfinite(verify_ms)) {
      if (cfg_.is_deepseek_v41_dspark) {
        const std::uint32_t m_clamped = std::clamp<std::uint32_t>(eff_m, 1U, 6U);
        if (!dsv41_any_verify_observed_) {
          const double ref_mult = std::max(0.1, dsv41_verify_cost_mult(m_clamped));
          for (std::uint32_t mp = 1U; mp <= 6U; ++mp) {
            dsv41_verify_ema_ms_[mp] = std::max(
                0.05, verify_ms * (dsv41_verify_cost_mult(mp) / ref_mult));
          }
          dsv41_verify_ema_ms_[0] = dsv41_verify_ema_ms_[1];
          dsv41_any_verify_observed_ = true;
          dsv41_verify_observed_[m_clamped] = true;
        } else if (!dsv41_verify_observed_[m_clamped]) {
          dsv41_verify_ema_ms_[m_clamped] = verify_ms;
          dsv41_verify_observed_[m_clamped] = true;
        } else {
          dsv41_verify_ema_ms_[m_clamped] =
              0.75 * dsv41_verify_ema_ms_[m_clamped] + 0.25 * verify_ms;
        }
      }
      const double cost_mult = verify_cost_multiplier(eff_m, active_slots);
      const double implied_ar = verify_ms / std::max(1.0, cost_mult);
      ema_ar_base_ms_ = 0.80 * ema_ar_base_ms_ + 0.20 * implied_ar;
    }
    if (commit_ms > 0.001 && std::isfinite(commit_ms) && depth_k > 0) {
      ema_commit_ms_ = 0.80 * ema_commit_ms_ + 0.20 * commit_ms;
    }
  }

  [[nodiscard]] double expected_tokens(std::size_t slot_idx,
                                       std::uint32_t k) const noexcept {
    const auto &st = slots_[std::min(slot_idx, slots_.size() - 1)];
    double total = 1.0;
    const std::size_t limit = std::min<std::size_t>(k, kMaxExtendedDepth);
    for (std::size_t j = 0; j < limit; ++j)
      total += st.survival[j];
    return total;
  }

  [[nodiscard]] double predict_batch_ms(std::span<const SpecSlotQuery> queries,
                                        std::span<const std::uint32_t> k_alloc) const noexcept {
    std::uint32_t total_m = 0;
    std::uint32_t max_k = 0;
    std::uint32_t active_drafts = 0;
    double kv_ms = 0.0;
    const double kv_unit_ms =
        (double(cfg_.full_attn_layers) / 16.0) * kv_unit_base_ms_; // scaled from ~0.085 ms / 1K ctx / 16-row tile on Ultra

    for (std::size_t i = 0; i < queries.size(); ++i) {
      const std::uint32_t k = k_alloc[i];
      const std::uint32_t w = k + 1u;
      total_m += w;
      max_k = std::max(max_k, k);
      if (k > 0)
        ++active_drafts;
      const double row_tiles = double((w + 15u) / 16u);
      const std::uint32_t eff_ctx =
          (cfg_.qsa_kv_budget > 0U)
              ? std::min(queries[i].context_tokens, cfg_.qsa_kv_budget)
              : queries[i].context_tokens;
      kv_ms += (double(eff_ctx) / 1024.0) * kv_unit_ms * row_tiles;
    }

    const std::uint32_t active_slots =
        std::max<std::uint32_t>(1U, std::uint32_t(queries.size()));
    // [MODEL:Qwen4-35B-A3B] Packed [8*B, 2048] DFlash2 single-CB draft adds ~12% per extra slot on h<=2048.
    // [MODEL:Qwen3.8-Flash-Next] Packed [8*B, 2560] DFlash2-Q8 adds ~15% per extra slot.
    const double draft_slot_slope =
        (cfg_.is_qwen4_exp && cfg_.hidden_size <= 2048U)
            ? 0.12
            : (is_qwen38_flash_next_dflash2()
                   ? kFlashNextDflashSlotSlope
                   : (((is_qwen38_27b_dense() && !q27b_spec_priors_disabled()) ||
                       (is_muse_glimmer_15_30b_dense() &&
                        !muse15_s4_spec_unlock_disabled())) &&
                      cfg_.draft_is_dflash2
                          ? kQwen38_27bDflashSlotSlope
                          : 0.35));
    const double draft_ms =
        active_drafts == 0
            ? 0.0
            : (ema_draft_base_ms_ + ema_draft_tok_ms_ * double(max_k)) *
                  (1.0 + draft_slot_slope * double(active_drafts - 1));
    const double verify_ms =
        ema_ar_base_ms_ * verify_cost_multiplier(total_m, active_slots) + kv_ms;
    const double commit_ms =
        active_drafts == 0
            ? 0.0
            : ema_commit_ms_ * (1.0 + 0.15 * double(active_drafts - 1));
    return std::max(0.05, draft_ms + verify_ms + commit_ms);
  }

  [[nodiscard]] double dsv41_verify_ema_ms(std::uint32_t m) const noexcept {
    return dsv41_verify_ema_ms_[std::min<std::size_t>(m, 8U)];
  }

  // [MODEL:DeepSeek-V4.1] S6-B cost-aware ConfidenceCut: combines exact draft
  // top-1 softmax cumulative reach with calibrated EMA acceptance and measured
  // verify_ms(M) to maximize E[tokens] / (draft_ms + verify_ms(M)), while
  // cutting decisively on low-confidence tails so wasted expert reads drop.
  // Reads zero wall clock during selection (uses only observed round EMAs and
  // draft softmax confidences).
  [[nodiscard]] std::uint32_t choose_dsv41_confidence_depth(
      std::size_t slot_idx, std::span<const float> conf_probs,
      std::uint32_t max_k) const noexcept {
    const std::uint32_t cap = std::max<std::uint32_t>(1U, max_k);
    const auto &st = slots_[std::min(slot_idx, slots_.size() - 1U)];
    if (conf_probs.empty()) {
      return std::clamp<std::uint32_t>(st.dsv41_acc_depth, 1U, cap);
    }
    const std::uint32_t n = std::min<std::uint32_t>(
        {static_cast<std::uint32_t>(conf_probs.size()), cap, 8U});
    const double hard_reach_floor =
        std::clamp(cfg_.dsv41_confidence_threshold * 0.70, 0.25, 0.65);
    const double step_floor =
        std::clamp(cfg_.dsv41_confidence_threshold * 0.93, 0.45, 0.75);
    double reach = 1.0;
    std::uint32_t best_k = 1U;
    double best_goodput = 0.0;
    for (std::uint32_t i = 0U; i < n; ++i) {
      const float pf = conf_probs[i];
      if (!std::isfinite(pf) || pf <= 0.0F) {
        break;
      }
      const double p_step = static_cast<double>(std::min(1.0F, pf));
      reach *= p_step;
      if (i > 0U && (p_step < step_floor || reach < hard_reach_floor)) {
        break;
      }
      const std::uint32_t k = i + 1U;
      double expected_toks = 1.0;
      double r_acc = 1.0;
      for (std::uint32_t j = 0U; j < k; ++j) {
        const double pj =
            static_cast<double>(std::clamp(conf_probs[j], 0.0F, 1.0F));
        r_acc *= pj;
        const double s_j = std::clamp(
            0.90 * r_acc * st.dsv41_conf_calib_ema +
                0.10 * st.dsv41_pos_accept_ema[j],
            0.0, 1.0);
        expected_toks += s_j;
      }
      const double cost_ms = std::max(
          0.1, st.dsv41_draft_ema_ms + dsv41_verify_ema_ms(k + 1U));
      const double goodput = expected_toks / cost_ms;
      if (k == 1U || goodput > best_goodput * 1.005) {
        best_goodput = goodput;
        best_k = k;
      }
    }
    return best_k;
  }

  [[nodiscard]] std::uint32_t choose_dsv41_confidence_depth(
      std::span<const float> conf_probs, std::uint32_t max_k) const noexcept {
    return choose_dsv41_confidence_depth(0U, conf_probs, max_k);
  }

  // [MODEL:DeepSeek-V4.1] S6-B deterministic ContextCopy vs DSpark arbitration
  // comparing expected tokens/ms using the measured verify_ms(M) curve.
  [[nodiscard]] bool allow_dsv41_context_copy(
      std::size_t slot_idx, std::uint32_t copy_len, std::uint32_t match_len,
      std::uint32_t required_block) const noexcept {
    if (required_block == 0U || copy_len < required_block) {
      return false;
    }
    const auto &st = slots_[std::min(slot_idx, slots_.size() - 1U)];
    if (st.dsv41_cc_cooldown > 0U) {
      return false;
    }
    if (st.dsv41_cc_rounds < 2U || match_len >= 24U) {
      return true;
    }
    const double eff_len = static_cast<double>(std::min<std::uint32_t>(copy_len, 7U));
    const double cc_toks = 1.0 + eff_len * st.dsv41_cc_accept_ema;
    const double cc_gp = cc_toks / std::max(0.1, 0.02 + dsv41_verify_ema_ms(copy_len + 1U));
    const double ds_k = static_cast<double>(std::clamp<std::uint32_t>(st.dsv41_acc_depth, 1U, 5U));
    const double ds_toks = 1.0 + ds_k * st.dsv41_dspark_accept_ema;
    const double ds_gp = ds_toks / std::max(0.1, st.dsv41_draft_ema_ms +
                                                      dsv41_verify_ema_ms(static_cast<std::uint32_t>(ds_k) + 1U));
    return cc_gp >= ds_gp * 0.92;
  }

  // [MODEL:DeepSeek-V4.1] S6-B round feedback (updates EMA curves for cost-aware K).
  void observe_dsv41_hybrid_round(
      std::size_t slot_idx, bool used_context_copy, std::uint32_t drafted,
      std::uint32_t accepted, std::uint32_t max_depth,
      double draft_ms_round = 0.0, double verify_ms_round = 0.0,
      std::span<const float> conf_probs = {}) noexcept {
    auto &st = slots_[std::min(slot_idx, slots_.size() - 1U)];
    const std::uint32_t cap = std::max<std::uint32_t>(1U, max_depth);
    st.dsv41_acc_depth = std::min<std::uint32_t>(cap, accepted + 1U);
    if (verify_ms_round > 0.01 && std::isfinite(verify_ms_round)) {
      const std::uint32_t m_clamped =
          std::clamp<std::uint32_t>(drafted + 1U, 1U, 8U);
      if (!dsv41_any_verify_observed_) {
        const double ref_mult = std::max(0.1, dsv41_hybrid_verify_cost_mult(m_clamped));
        for (std::uint32_t mp = 1U; mp <= 8U; ++mp) {
          dsv41_verify_ema_ms_[mp] = std::max(
              0.05, verify_ms_round * (dsv41_hybrid_verify_cost_mult(mp) / ref_mult));
        }
        dsv41_verify_ema_ms_[0] = dsv41_verify_ema_ms_[1];
        dsv41_any_verify_observed_ = true;
        dsv41_verify_observed_[m_clamped] = true;
      } else {
        if (!dsv41_verify_observed_[m_clamped]) {
          dsv41_verify_ema_ms_[m_clamped] = verify_ms_round;
          dsv41_verify_observed_[m_clamped] = true;
        } else {
          dsv41_verify_ema_ms_[m_clamped] =
              0.85 * dsv41_verify_ema_ms_[m_clamped] + 0.15 * verify_ms_round;
        }
        for (std::uint32_t mp = m_clamped + 1U; mp <= 8U; ++mp) {
          if (!dsv41_verify_observed_[mp] &&
              dsv41_verify_ema_ms_[mp] < dsv41_verify_ema_ms_[mp - 1U] + 1.5) {
            dsv41_verify_ema_ms_[mp] = dsv41_verify_ema_ms_[mp - 1U] + 1.5;
          }
        }
        for (std::uint32_t mp = m_clamped; mp > 1U; --mp) {
          const std::uint32_t lo = mp - 1U;
          if (!dsv41_verify_observed_[lo] &&
              dsv41_verify_ema_ms_[lo] > dsv41_verify_ema_ms_[mp] - 1.5) {
            dsv41_verify_ema_ms_[lo] =
                std::max(0.05, dsv41_verify_ema_ms_[mp] - 1.5);
          }
        }
        dsv41_verify_ema_ms_[0] = dsv41_verify_ema_ms_[1];
      }
    }
    const double rate =
        (drafted > 0U) ? (static_cast<double>(accepted) / static_cast<double>(drafted))
                       : 0.0;
    if (used_context_copy) {
      ++st.dsv41_cc_rounds;
      st.dsv41_cc_accept_ema = 0.75 * st.dsv41_cc_accept_ema + 0.25 * rate;
      if (accepted == 0U) {
        if (++st.dsv41_cc_zero_streak >= 4U) {
          st.dsv41_cc_zero_streak = 0U;
          st.dsv41_cc_cooldown = 8U;
        }
      } else {
        st.dsv41_cc_zero_streak = 0U;
      }
    } else {
      st.dsv41_dspark_accept_ema =
          0.75 * st.dsv41_dspark_accept_ema + 0.25 * rate;
      if (draft_ms_round > 0.01 && std::isfinite(draft_ms_round)) {
        st.dsv41_draft_ema_ms =
            0.85 * st.dsv41_draft_ema_ms + 0.15 * draft_ms_round;
      }
      const std::uint32_t track_n = std::min<std::uint32_t>(drafted, 8U);
      for (std::uint32_t j = 0U; j < track_n; ++j) {
        const double hit = (accepted >= j + 1U) ? 1.0 : 0.0;
        st.dsv41_pos_accept_ema[j] =
            0.85 * st.dsv41_pos_accept_ema[j] + 0.15 * hit;
        if (j > 0U && st.dsv41_pos_accept_ema[j] > st.dsv41_pos_accept_ema[j - 1U]) {
          st.dsv41_pos_accept_ema[j] = st.dsv41_pos_accept_ema[j - 1U];
        }
      }
      if (!conf_probs.empty() && drafted > 0U) {
        const std::uint32_t cn =
            std::min<std::uint32_t>({drafted, static_cast<std::uint32_t>(conf_probs.size()), 8U});
        double pred = 0.0;
        double r_acc = 1.0;
        for (std::uint32_t j = 0U; j < cn; ++j) {
          r_acc *= static_cast<double>(std::clamp(conf_probs[j], 0.0F, 1.0F));
          pred += r_acc;
        }
        if (pred > 0.25) {
          const double ratio = std::clamp(static_cast<double>(accepted) / pred, 0.55, 1.10);
          st.dsv41_conf_calib_ema =
              std::clamp(0.85 * st.dsv41_conf_calib_ema + 0.15 * ratio, 0.55, 1.10);
        }
      }
      if (st.dsv41_cc_cooldown > 0U) {
        --st.dsv41_cc_cooldown;
      } else if (st.dsv41_cc_accept_ema < st.dsv41_dspark_accept_ema - 0.15) {
        // Slowly relax EMA back toward neutral so later verbatim spans can re-probe.
        st.dsv41_cc_accept_ema =
            std::min(0.70, st.dsv41_cc_accept_ema + 0.02);
      }
    }
  }

private:
  static double dsv41_hybrid_verify_cost_mult(std::uint32_t m) noexcept {
    return (m <= 1U) ? 1.0 : (1.21 + 0.186 * double(m - 1U));
  }
  static double dsv41_verify_cost_mult(std::uint32_t m) noexcept {
    if (m <= 1U) return 1.0;
    constexpr double kE = 384.0;
    constexpr double kTopK = 6.0;
    constexpr double kRho = 0.78;
    const double u_m =
        kE * (1.0 - std::pow(1.0 - kTopK / kE, 1.0 + kRho * double(m - 1U)));
    return 0.40 + 0.60 * (u_m / kTopK);
  }
  // [MODEL:Qwen4-35B-A3B] Explicit geometry gate (h=2048, E=256) isolating
  // 35B-A3B parallel BM=8 DFlash2 tuning from Qwen3.8-Flash-Next (h=2560, E=512)
  // and Qwen3.8-27B dense (h=5120).
  [[nodiscard]] bool is_qwen4_35b_a3b() const noexcept {
    return cfg_.is_qwen4_exp && cfg_.hidden_size == 2048U &&
           cfg_.num_experts == 256U;
  }

  // [MODEL:Qwen3.8-Flash-Next] Exact geometry + DFlash2 gate isolating Stage 4
  // DFlash2 dynamic-K & B=2..4 calibration from legacy 1L MTP and Qwen4-35B-A3B.
  [[nodiscard]] bool is_qwen38_flash_next_dflash2() const noexcept {
    return cfg_.is_qwen4_exp && cfg_.hidden_size == 2560U &&
           cfg_.num_experts == 512U && cfg_.draft_is_dflash2;
  }

  // [MODEL:Qwen3.8-27B] Exact architecture+geometry predicate (Dense 64L, H=5120).
  [[nodiscard]] bool is_qwen38_27b_dense() const noexcept {
    return !cfg_.is_qwen4_exp && cfg_.num_experts == 0U &&
           cfg_.hidden_size == 5120U && cfg_.num_layers == 64U;
  }

  [[nodiscard]] static bool q27b_spec_priors_disabled() noexcept {
    const char *env = std::getenv("OMLX_M5_DISABLE_Q27B_SPEC_PRIORS");
    return env != nullptr && env[0] != '\0' && std::string_view(env) != "0";
  }

  [[nodiscard]] static bool q27b_dyn_k_disabled() noexcept {
    const char *env = std::getenv("OMLX_M5_DISABLE_Q27B_DYN_K");
    return env != nullptr && env[0] != '\0' && std::string_view(env) != "0";
  }

  [[nodiscard]] static bool q4_s9_spec_policy_disabled() noexcept {
    const char *env = std::getenv("OMLX_M5_DISABLE_Q4_S9_SPEC_POLICY");
    return env != nullptr && env[0] != '\0' && std::string_view(env) != "0";
  }

  [[nodiscard]] bool is_qwen38_27b_dense_dflash2_dyn() const noexcept {
    return is_qwen38_27b_dense() && cfg_.draft_is_dflash2 &&
           !q27b_dyn_k_disabled();
  }

  // [MODEL:Muse-Glimmer-1.5-30B] Stage 4 Dense 52L (H=6656, native b=16).
  [[nodiscard]] bool is_muse_glimmer_15_30b_dense() const noexcept {
    return !cfg_.is_qwen4_exp && cfg_.num_experts == 0U &&
           cfg_.is_muse_glimmer && cfg_.hidden_size == 6656U &&
           cfg_.num_layers == 52U;
  }

  [[nodiscard]] static bool muse15_s4_spec_unlock_disabled() noexcept {
    const char *env = std::getenv("OMLX_M5_DISABLE_MUSE15_S4_SPEC_UNLOCK");
    return env != nullptr && std::string_view(env) == "1";
  }

  [[nodiscard]] bool is_muse_glimmer_15_30b_dense_dflash2_dyn() const noexcept {
    return is_muse_glimmer_15_30b_dense() && cfg_.draft_is_dflash2 &&
           !muse15_s4_spec_unlock_disabled();
  }

  struct SlotState {
    std::array<double, kMaxExtendedDepth> survival{};
    std::array<double, kMaxExtendedDepth> smooth_survival{};
    std::uint32_t observed_rounds = 0;
    bool in_gated_backoff = false;
    bool concur_k_trimmed = false;
    bool temp_seeded = false;
    bool post_think_rebound = false;
    std::uint32_t last_b1_k = std::uint32_t(kMaxDepth);
    std::uint32_t rounds_below_max_k = 0;
    std::uint32_t backoff_interval = 8;
    std::uint32_t backoff_remaining = 0;
    // [MODEL:DeepSeek-V4.1] S6-B isolated state (never read by Qwen paths).
    std::uint32_t dsv41_acc_depth = 5U;
    double dsv41_draft_ema_ms = 2.85;
    double dsv41_cc_accept_ema = 0.85;
    double dsv41_dspark_accept_ema = 0.70;
    double dsv41_conf_calib_ema = 1.0;
    std::array<double, 8> dsv41_pos_accept_ema{
        0.82, 0.72, 0.63, 0.55, 0.48, 0.42, 0.36, 0.30};
    std::uint32_t dsv41_cc_rounds = 0U;
    std::uint32_t dsv41_cc_cooldown = 0U;
    std::uint32_t dsv41_cc_zero_streak = 0U;
  };

  static void seed_survival_prior(SlotState &st, double step_prior) noexcept {
    double p = 1.0;
    for (std::size_t j = 0; j < kMaxExtendedDepth; ++j) {
      p *= step_prior;
      st.survival[j] = p;
      st.smooth_survival[j] = p;
    }
  }

  [[nodiscard]] double expected_tokens_smooth(std::size_t slot_idx,
                                              std::uint32_t k) const noexcept {
    const auto &st = slots_[std::min(slot_idx, slots_.size() - 1U)];
    double total = 1.0;
    const std::size_t limit = std::min<std::size_t>(k, kMaxExtendedDepth);
    for (std::size_t j = 0; j < limit; ++j) {
      total += st.smooth_survival[j];
    }
    return total;
  }

  static void reset_slot_state(SlotState &st, float temperature) noexcept {
    const double step_prior = (temperature >= 0.0F)
                                  ? qwen4_temperature_survival_prior(temperature)
                                  : 0.72;
    seed_survival_prior(st, step_prior);
    st.observed_rounds = 0;
    st.in_gated_backoff = false;
    st.concur_k_trimmed = false;
    st.temp_seeded = (temperature >= 0.0F);
    st.post_think_rebound = false;
    st.last_b1_k = std::uint32_t(kMaxDepth);
    st.rounds_below_max_k = 0;
    st.backoff_interval = 8;
    st.backoff_remaining = 0;
    st.dsv41_acc_depth = 5U;
    st.dsv41_draft_ema_ms = 2.85;
    st.dsv41_cc_accept_ema = 0.85;
    st.dsv41_dspark_accept_ema = 0.70;
    st.dsv41_conf_calib_ema = 1.0;
    st.dsv41_pos_accept_ema = {0.82, 0.72, 0.63, 0.55, 0.48, 0.42, 0.36, 0.30};
    st.dsv41_cc_rounds = 0U;
    st.dsv41_cc_cooldown = 0U;
    st.dsv41_cc_zero_streak = 0U;
  }

  [[nodiscard]] double evaluate_batch_goodput(
      std::span<const SpecSlotQuery> queries,
      std::span<const std::uint32_t> k_alloc) const noexcept {
    double expected_toks = 0.0;
    for (std::size_t i = 0; i < queries.size(); ++i)
      expected_toks += expected_tokens(queries[i].slot, k_alloc[i]);
    const double ms = predict_batch_ms(queries, k_alloc);
    return expected_toks / ms; // tokens per ms
  }

  SpecControllerConfig cfg_;
  std::vector<SlotState> slots_;
  double ema_ar_base_ms_ = 24.0;
  double ema_draft_base_ms_ = 6.2;
  double ema_draft_tok_ms_ = 0.35;
  double ema_commit_ms_ = 0.85;
  double kv_unit_base_ms_ = 0.085;
  std::array<double, 9> dsv41_verify_ema_ms_{
      16.5, 16.5, 19.3, 22.1, 25.0, 31.2, 37.2, 42.5, 47.8};
  std::array<bool, 9> dsv41_verify_observed_{};
  bool dsv41_any_verify_observed_ = false;
};

} // namespace omlx::m5::detail
