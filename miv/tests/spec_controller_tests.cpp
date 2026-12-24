#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "omlx_m5/mtp_forward.h"
#include "omlx_m5/quantization.h"
#include "omlx_m5/target_verify_gpu.h"
#include "spec_controller.h"

namespace {

using namespace omlx::m5;
using namespace omlx::m5::detail;

void require(bool cond, const std::string &msg) {
  if (!cond) {
    throw std::runtime_error("spec_controller_tests FAILED: " + msg);
  }
}

SpecControllerConfig make_qwen4_cfg(SpecSearchMode mode = SpecSearchMode::On,
                                    std::uint32_t max_slots = 2U) {
  SpecControllerConfig cfg;
  cfg.mode = mode;
  cfg.max_draft_tokens = 5U;
  cfg.max_slots = max_slots;
  cfg.hidden_size = 2560U;
  cfg.num_layers = 48U;
  cfg.full_attn_layers = 12U;
  cfg.num_experts = kQwen4NumExperts;
  cfg.experts_per_token = kQwen4TopK;
  cfg.warmup_rounds = 4U;
  cfg.max_batch_verify_tokens = 24U;
  cfg.gpu_cores = 80U;
  cfg.bandwidth_scale_vs_ultra = 1.0;
  cfg.is_qwen4_exp = true;
  cfg.qsa_kv_budget = 2048U;
  return cfg;
}

// Feeds deterministic acceptance rounds matching target step survival p into
// AdaptiveSpecController so slot EMA settles cleanly around p^1..p^K.
void feed_acceptance_profile(AdaptiveSpecController &ctrl, std::size_t slot,
                             std::uint32_t k_obs,
                             std::span<const std::uint32_t> pattern,
                             std::uint32_t repeats,
                             std::uint32_t active_slots = 1U,
                             std::uint32_t batch_m = 0U) {
  const std::uint32_t eff_m = (batch_m > 0U) ? batch_m : (k_obs + 1U);
  const double v_ms =
      kQwen4ArBaseMs * qwen4_verify_cost_multiplier(eff_m, active_slots);
  const double d_ms = kQwen4DraftBaseMs + kQwen4DraftTokMs * double(k_obs);
  for (std::uint32_t r = 0U; r < repeats; ++r) {
    for (const std::uint32_t acc : pattern) {
      ctrl.observe_round(slot, k_obs, std::min(acc, k_obs), true, d_ms, v_ms,
                         kQwen4CommitMs, eff_m, false, active_slots);
    }
  }
}

void test_qwen4_unique_experts_and_cost_cliffs() {
  // 1. 512x10 unique-expert divergence must be strictly steeper than 256x8 (ratio U(M)/top_k).
  const double u1_q4 = AdaptiveSpecController::expected_unique_experts(
      512U, 10U, 1U, kQwen4TokenCorrelation, 1U);
  const double u4_q4 = AdaptiveSpecController::expected_unique_experts(
      512U, 10U, 4U, kQwen4TokenCorrelation, 1U);
  const double u8_q4 = AdaptiveSpecController::expected_unique_experts(
      512U, 10U, 8U, kQwen4TokenCorrelation, 1U);
  const double u8_q35 = AdaptiveSpecController::expected_unique_experts(
      256U, 8U, 8U, AdaptiveSpecController::kDefaultTokenCorrelation, 1U);
  require(std::abs(u1_q4 - 10.0) < 1e-9, "512x10 U(1) must equal 10");
  require(u4_q4 > 33.0 && u4_q4 < 36.0, "512x10 U(4) out of calibrated range");
  require(u8_q4 > 63.0 && u8_q4 < 67.0, "512x10 U(8) out of calibrated range");
  require((u8_q4 / 10.0) > (u8_q35 / 8.0) + 0.5,
          "512x10 U(8)/top_k must diverge steeper than 256x8");

  // 2. Concurrent B=2 independent slot heads increase unique experts vs solo B=1.
  const double u2_b1 = AdaptiveSpecController::expected_unique_experts(
      512U, 10U, 2U, kQwen4TokenCorrelation, 1U);
  const double u2_b2 = AdaptiveSpecController::expected_unique_experts(
      512U, 10U, 2U, kQwen4TokenCorrelation, 2U);
  require(u2_b2 > u2_b1 + 1.0,
          "B=2 independent slot heads must produce higher U(2) than solo B=1");

  // 3. Verify step cliffs at BM=8 (M=8 -> M=9) and moe9_bt (M=24 -> M=25).
  AdaptiveSpecController ctrl(make_qwen4_cfg());
  const double m1 = ctrl.verify_cost_multiplier(1U, 1U);
  const double m6 = ctrl.verify_cost_multiplier(6U, 1U);
  const double m7 = ctrl.verify_cost_multiplier(7U, 1U);
  const double m8 = ctrl.verify_cost_multiplier(8U, 1U);
  const double m9 = ctrl.verify_cost_multiplier(9U, 1U);
  const double m16 = ctrl.verify_cost_multiplier(16U, 1U);
  const double m17 = ctrl.verify_cost_multiplier(17U, 1U);
  const double m24 = ctrl.verify_cost_multiplier(24U, 1U);
  const double m25 = ctrl.verify_cost_multiplier(25U, 1U);

  require(std::abs(m1 - 1.0) < 1e-9, "M=1 multiplier must be 1.0");
  require(m6 < m7 && m7 < m8 && m8 < m9 && m16 < m17 && m24 < m25,
          "verify_cost_multiplier must be strictly monotonic");
  const double step_7_8 = m8 - m7;
  const double cliff_8_9 = m9 - m8;
  require(cliff_8_9 > 2.0 * step_7_8,
          "BM8 + moe9_ffn_fused cliff at M=8->9 must exceed intra-BM8 step");
  const double step_23_24 = m24 - ctrl.verify_cost_multiplier(23U, 1U);
  const double cliff_24_25 = m25 - m24;
  require(cliff_24_25 > 2.5 * step_23_24,
          "moe9_bt ceiling cliff at M=24->25 must exceed intra-moe9 step");
}

void test_qwen4_b1_temperature_routing_and_ema() {
  // Auto-mode warmup respects 4-way temperature caps at B=1.
  {
    AdaptiveSpecController warm_ctrl(make_qwen4_cfg(SpecSearchMode::Auto, 2U));
    const auto d_t02 = warm_ctrl.select_single_depth({0U, 5U, 4096U, 0.2F});
    warm_ctrl.reset_slot(0U, 0.4F);
    const auto d_t04 = warm_ctrl.select_single_depth({0U, 5U, 4096U, 0.4F});
    warm_ctrl.reset_slot(0U, 0.6F);
    const auto d_t06 = warm_ctrl.select_single_depth({0U, 5U, 4096U, 0.6F});
    warm_ctrl.reset_slot(0U, 0.7F);
    const auto d_t07 = warm_ctrl.select_single_depth({0U, 5U, 4096U, 0.7F});
    require(d_t02.k == 4U && d_t04.k == 3U && d_t06.k == 2U && d_t07.k == 1U,
            "B=1 Auto warmup caps must follow 4-way temperature routing");
  }

  // Steady-state EMA depth selection across T=0.2 (high) / T=0.4 (mid) /
  // T=0.6 (moderate) / low-acceptance collapse.
  AdaptiveSpecController ctrl(make_qwen4_cfg(SpecSearchMode::On, 2U));

  // T=0.2 code/tools (high acceptance ~86-90%): pushes to K=3..4.
  ctrl.reset_slot(0U, 0.2F);
  const std::array<std::uint32_t, 5> high_pat{5U, 4U, 4U, 3U, 5U};
  feed_acceptance_profile(ctrl, 0U, 5U, high_pat, 6U);
  const auto dec_high = ctrl.select_single_depth({0U, 5U, 8192U, 0.2F});
  require(!dec_high.gated && dec_high.k >= 3U && dec_high.k <= 5U,
          "B=1 T=0.2 high-acceptance stream must select K in 3..5, got " +
              std::to_string(dec_high.k));

  // T=0.4 thinking+tools (medium acceptance ~72-76%): trims to K=2..3.
  ctrl.reset_slot(0U, 0.4F);
  const std::array<std::uint32_t, 5> mid_pat{2U, 3U, 2U, 1U, 3U};
  feed_acceptance_profile(ctrl, 0U, 4U, mid_pat, 6U);
  const auto dec_mid = ctrl.select_single_depth({0U, 5U, 8192U, 0.4F});
  require(!dec_mid.gated && dec_mid.k >= 2U && dec_mid.k <= 3U &&
              dec_mid.k <= dec_high.k,
          "B=1 T=0.4 medium-acceptance stream must select K in 2..3, got " +
              std::to_string(dec_mid.k));

  // T=0.6 pure thinking (moderate acceptance ~60-65%): conservative K=1..2.
  ctrl.reset_slot(0U, 0.6F);
  const std::array<std::uint32_t, 5> mod_pat{2U, 1U, 1U, 2U, 0U};
  feed_acceptance_profile(ctrl, 0U, 4U, mod_pat, 6U);
  const auto dec_mod = ctrl.select_single_depth({0U, 5U, 8192U, 0.6F});
  require(!dec_mod.gated && dec_mod.k >= 1U && dec_mod.k <= 2U &&
              dec_mod.k <= dec_mid.k,
          "B=1 T=0.6 moderate-acceptance stream must select K in 1..2, got " +
              std::to_string(dec_mod.k));

  // T=0.7 / low-acceptance stream (~20%): gates to K=0 to protect 512x10 MoE BW.
  ctrl.reset_slot(0U, 0.7F);
  const std::array<std::uint32_t, 5> low_pat{0U, 0U, 1U, 0U, 0U};
  feed_acceptance_profile(ctrl, 0U, 4U, low_pat, 6U);
  const auto dec_low = ctrl.select_single_depth({0U, 5U, 8192U, 0.7F});
  require(dec_low.k == 0U && dec_low.gated,
          "B=1 low-acceptance stream must gate to K=0, got k=" +
              std::to_string(dec_low.k));
}

void test_qwen4_b2_homogeneous_vs_heterogeneous() {
  // 1. B=2 Auto-mode warmup must immediately enforce BM8 (M_total <= 8), no M=12 storm.
  {
    AdaptiveSpecController auto_b2(make_qwen4_cfg(SpecSearchMode::Auto, 2U));
    const std::array<SpecSlotQuery, 2> q_homo{{
        {0U, 5U, 4096U, 0.2F},
        {1U, 5U, 4096U, 0.2F},
    }};
    const auto decs = auto_b2.select_batch_depths(q_homo);
    const std::uint32_t m_total = (decs[0].k + 1U) + (decs[1].k + 1U);
    require(m_total <= kQwen4Bm8SweetSpotRows && decs[0].k >= 2U &&
                decs[1].k >= 2U && decs[0].k <= 3U && decs[1].k <= 3U,
            "B=2 Auto warmup must keep dual MTP within BM8 (M<=8, K=2..3)");
  }

  // 2. B=2 Homogeneous steady-state (both high-acceptance T=0.2): stays at M_total <= 8 (K=3,3).
  {
    AdaptiveSpecController ctrl(make_qwen4_cfg(SpecSearchMode::On, 2U));
    ctrl.reset_slot(0U, 0.2F);
    ctrl.reset_slot(1U, 0.2F);
    const std::array<std::uint32_t, 4> very_high{5U, 5U, 5U, 4U};
    feed_acceptance_profile(ctrl, 0U, 5U, very_high, 6U, 2U, 8U);
    feed_acceptance_profile(ctrl, 1U, 5U, very_high, 6U, 2U, 8U);
    const std::array<SpecSlotQuery, 2> q_homo{{
        {0U, 5U, 8192U, 0.2F},
        {1U, 5U, 8192U, 0.2F},
    }};
    const auto decs = ctrl.select_batch_depths(q_homo);
    const std::uint32_t m_total = (decs[0].k + 1U) + (decs[1].k + 1U);
    require(!decs[0].gated && !decs[1].gated &&
                m_total <= kQwen4Bm8SweetSpotRows && decs[0].k == 3U &&
                decs[1].k == 3U,
            "B=2 homogeneous high-acceptance must lock onto (3,3) M=8 BM8 sweet spot, got (" +
                std::to_string(decs[0].k) + "," + std::to_string(decs[1].k) + ")");
  }

  // 3. B=2 Heterogeneous (Slot 0 main MTP T=0.2 + Slot 1 T=1 auxiliary max_k=0):
  //    Slot 0 uses freed BM8 budget (K0 >= 4, M_total <= 8) instead of clamping to 2..3!
  {
    AdaptiveSpecController ctrl(make_qwen4_cfg(SpecSearchMode::On, 2U));
    ctrl.reset_slot(0U, 0.2F);
    ctrl.reset_slot(1U, 0.7F);
    const std::array<std::uint32_t, 4> very_high{5U, 5U, 4U, 5U};
    feed_acceptance_profile(ctrl, 0U, 5U, very_high, 6U, 2U, 6U);
    const std::array<SpecSlotQuery, 2> q_het{{
        {0U, 5U, 8192U, 0.2F},
        {1U, 0U, 2048U, 0.7F},
    }};
    const auto decs = ctrl.select_batch_depths(q_het);
    const std::uint32_t m_total = (decs[0].k + 1U) + (decs[1].k + 1U);
    require(!decs[0].gated && decs[1].k == 0U && decs[0].k >= 4U &&
                m_total <= kQwen4Bm8SweetSpotRows,
            "B=2 heterogeneous MTP+T=1 must grant Slot 0 K>=4 within M<=8, got k0=" +
                std::to_string(decs[0].k));
  }

  // 4. B=2 Heterogeneous T=0.4 medium-acceptance MTP + T=1 aux: must still win (K0>=2)
  //    thanks to speculable-fraction plain_margin scaling.
  {
    AdaptiveSpecController ctrl(make_qwen4_cfg(SpecSearchMode::On, 2U));
    ctrl.reset_slot(0U, 0.4F);
    const std::array<std::uint32_t, 4> mid_high{3U, 2U, 3U, 2U};
    feed_acceptance_profile(ctrl, 0U, 4U, mid_high, 6U, 2U, 4U);
    const std::array<SpecSlotQuery, 2> q_het_mid{{
        {0U, 5U, 8192U, 0.4F},
        {1U, 0U, 2048U, 0.7F},
    }};
    const auto decs = ctrl.select_batch_depths(q_het_mid);
    require(!decs[0].gated && decs[0].k >= 2U && decs[1].k == 0U,
            "B=2 heterogeneous T=0.4 MTP+T=1 must stay active at K0>=2, got k0=" +
                std::to_string(decs[0].k));
  }
}

void test_qwen4_mtp_depth_controller_and_batch_allocator() {
  // 1. B=1 temperature-routed warmup & steady-state depth selection in MtpDepthController.
  {
    MtpDepthController ctrl_t02(5U, false, MtpDepthController::kDefaultMarginalMs,
                                MtpDepthController::kDefaultExitMargin, true);
    ctrl_t02.on_new_request(4096U, 0.2F);
    require(ctrl_t02.select_depth(5U, 1U) == 3U,
            "qwen4 T=0.2 B=1 warmup must start at K=3");
    ctrl_t02.observe(3U, 3U, qwen4_mtp_cycle_cost_ms(3U, 1U), true, 1U);
    require(ctrl_t02.select_depth(5U, 1U) == 4U,
            "qwen4 T=0.2 B=1 warmup step 2 must probe K=4");
    ctrl_t02.observe(4U, 4U, qwen4_mtp_cycle_cost_ms(4U, 1U), true, 1U);
    for (std::uint32_t r = 0U; r < 40U; ++r) {
      const std::uint32_t d = ctrl_t02.select_depth(5U, 1U);
      const std::uint32_t acc = (r % 6U == 0U && d > 2U) ? (d - 1U) : d;
      ctrl_t02.observe(d, acc, qwen4_mtp_cycle_cost_ms(d, 1U), true, 1U);
    }
    while (ctrl_t02.is_probing(1U)) {
      const std::uint32_t d = ctrl_t02.select_depth(5U, 1U);
      ctrl_t02.observe(d, d, qwen4_mtp_cycle_cost_ms(d, 1U), true, 1U);
    }
    const std::uint32_t settled_t02 = ctrl_t02.current_depth(1U);
    require(settled_t02 >= 3U && settled_t02 <= 5U && !ctrl_t02.should_exit(),
            "qwen4 T=0.2 high-accept MtpDepthController must settle at K=3..5, got " +
                std::to_string(settled_t02));

    // T=0.6 moderate thinking stream warms up at {1, 2} and settles at K=1..2.
    MtpDepthController ctrl_t06(5U, false, MtpDepthController::kDefaultMarginalMs,
                                MtpDepthController::kDefaultExitMargin, true);
    ctrl_t06.on_new_request(4096U, 0.6F);
    require(ctrl_t06.select_depth(5U, 1U) == 1U,
            "qwen4 T=0.6 B=1 warmup must start at K=1");
    for (std::uint32_t r = 0U; r < 48U; ++r) {
      const std::uint32_t d = ctrl_t06.select_depth(5U, 1U);
      const std::uint32_t acc =
          (d == 0U) ? 0U : std::min<std::uint32_t>(d, (r % 3U == 0U) ? 2U : 1U);
      ctrl_t06.observe(d, acc, qwen4_mtp_cycle_cost_ms(d, 1U), true, 1U);
    }
    while (ctrl_t06.is_probing(1U)) {
      const std::uint32_t d = ctrl_t06.select_depth(5U, 1U);
      const std::uint32_t acc = (d == 0U) ? 0U : 1U;
      ctrl_t06.observe(d, acc, qwen4_mtp_cycle_cost_ms(d, 1U), true, 1U);
    }
    const std::uint32_t settled_t06 = ctrl_t06.current_depth(1U);
    require(settled_t06 >= 1U && settled_t06 <= 2U && !ctrl_t06.should_exit(),
            "qwen4 T=0.6 moderate-accept MtpDepthController must settle at K=1..2, got " +
                std::to_string(settled_t06));

    // T=0.7 / 0% collapse triggers early K=0 probe and clean exit.
    MtpDepthController ctrl_collapse(
        5U, false, MtpDepthController::kDefaultMarginalMs,
        MtpDepthController::kDefaultExitMargin, true);
    ctrl_collapse.on_new_request(4096U, 0.7F);
    for (std::uint32_t r = 0U; r < 64U && !ctrl_collapse.should_exit(); ++r) {
      const std::uint32_t d = ctrl_collapse.select_depth(5U, 1U);
      ctrl_collapse.observe(d, 0U, qwen4_mtp_cycle_cost_ms(d, 1U), true, 1U);
    }
    require(ctrl_collapse.should_exit(),
            "qwen4 MtpDepthController must exit on sustained 0% acceptance collapse");
  }

  // 2. B=2 homogeneous vs B=2 heterogeneous (MTP + T=1) isolation in MtpDepthController.
  {
    MtpDepthController ctrl(5U, false, MtpDepthController::kDefaultMarginalMs,
                            MtpDepthController::kDefaultExitMargin, true);
    ctrl.on_new_request(8192U, 0.2F);

    // B=2 homogeneous warmup stays inside K in {2, 3} -> M_total <= 8.
    require(ctrl.select_depth(5U, 2U, false) == 2U,
            "qwen4 B=2 homo T=0.2 warmup must start at K=2");
    ctrl.observe(2U, 2U, qwen4_mtp_cycle_cost_ms(2U, 2U, 0U), true, 2U, false);
    require(ctrl.select_depth(5U, 2U, false) == 3U,
            "qwen4 B=2 homo T=0.2 warmup step 2 must be K=3");
    for (std::uint32_t r = 0U; r < 30U; ++r) {
      const std::uint32_t d = ctrl.select_depth(5U, 2U, false);
      require(d <= 3U, "qwen4 B=2 homogeneous depth must not exceed BM8 cap K=3");
      ctrl.observe(d, d, qwen4_mtp_cycle_cost_ms(d, 2U, 0U), true, 2U, false);
    }

    // B=2 heterogeneous (MTP + T=1 aux) uses isolated het_batch_ and reaches K=4..5!
    require(ctrl.select_depth(5U, 2U, true) == 3U,
            "qwen4 B=2 het T=0.2 warmup must start at K=3 (isolated from B=2 homo)");
    ctrl.observe(3U, 3U, qwen4_mtp_cycle_cost_ms(3U, 2U, 1U), true, 2U, true);
    require(ctrl.select_depth(5U, 2U, true) == 4U,
            "qwen4 B=2 het T=0.2 warmup step 2 must reach K=4");
    for (std::uint32_t r = 0U; r < 30U; ++r) {
      const std::uint32_t d = ctrl.select_depth(5U, 2U, true);
      ctrl.observe(d, d, qwen4_mtp_cycle_cost_ms(d, 2U, 1U), true, 2U, true);
    }
    while (ctrl.is_probing(2U, true)) {
      const std::uint32_t d = ctrl.select_depth(5U, 2U, true);
      ctrl.observe(d, d, qwen4_mtp_cycle_cost_ms(d, 2U, 1U), true, 2U, true);
    }
    require(ctrl.current_depth(2U, true) >= 4U,
            "qwen4 B=2 heterogeneous MTP+T=1 high-accept must allow K>=4, got " +
                std::to_string(ctrl.current_depth(2U, true)));
  }

  // 3. Joint BM8 row-budget allocator: homogeneous B=2 vs asymmetric B=2 vs heterogeneous B=2.
  {
    auto make_surv = [](double p) {
      std::array<double, kMaxMtpDraftTokens> s{};
      double run = 1.0;
      for (std::size_t i = 0; i < kMaxMtpDraftTokens; ++i) {
        run *= p;
        s[i] = run;
      }
      return s;
    };

    // Symmetric B=2 both preferring K=5 -> trimmed fairly to (3, 3), M_total = 8.
    const std::array<Qwen4MtpBatchSlotInput, 2> sym{{
        {.max_allowed_k = 5U, .preferred_k = 5U, .marginal_survival = make_surv(0.86)},
        {.max_allowed_k = 5U, .preferred_k = 5U, .marginal_survival = make_surv(0.86)},
    }};
    const auto ks_sym = allocate_qwen4_mtp_batch_depths(sym, 0U, 2U);
    require(ks_sym.size() == 2U && ks_sym[0] == 3U && ks_sym[1] == 3U,
            "symmetric B=2 allocator must converge to (3,3) M=8");

    // Asymmetric B=2 (Slot 0 T=0.2 p=0.90 prefers 5, Slot 1 T=0.6 p=0.58 prefers 2):
    // trims lower marginal survival token first -> (5, 1) M_total = 8.
    const std::array<Qwen4MtpBatchSlotInput, 2> asym{{
        {.max_allowed_k = 5U, .preferred_k = 5U, .marginal_survival = make_surv(0.90)},
        {.max_allowed_k = 5U, .preferred_k = 2U, .marginal_survival = make_surv(0.58)},
    }};
    const auto ks_asym = allocate_qwen4_mtp_batch_depths(asym, 0U, 2U);
    require(ks_asym.size() == 2U && ks_asym[0] == 5U && ks_asym[1] == 1U &&
                (ks_asym[0] + 1U + ks_asym[1] + 1U) == kQwen4Bm8SweetSpotRows,
            "asymmetric B=2 allocator must prioritize higher marginal survival within M<=8");

    // Heterogeneous B=2 (1 MTP slot + 1 T=1 aux slot -> non_mtp_rows=1):
    // remaining budget is 7 rows -> main MTP slot keeps full K=5 (M_total=7 <= 8).
    const std::array<Qwen4MtpBatchSlotInput, 1> het{{
        {.max_allowed_k = 5U, .preferred_k = 5U, .marginal_survival = make_surv(0.90)},
    }};
    const auto ks_het = allocate_qwen4_mtp_batch_depths(het, 1U, 2U);
    require(ks_het.size() == 1U && ks_het[0] == 5U,
            "heterogeneous B=2 MTP+T=1 allocator must preserve full K=5 (M_total=7 <= 8)");
  }
}

void test_legacy_non_qwen4_invariants() {
  // 256x8 H1-M U(M) invariants unchanged.
  const double u1 = AdaptiveSpecController::expected_unique_experts(256U, 8U, 1U);
  const double u8 = AdaptiveSpecController::expected_unique_experts(256U, 8U, 8U);
  const double u32 = AdaptiveSpecController::expected_unique_experts(256U, 8U, 32U);
  require(std::abs(u1 - 8.0) < 1e-6 && u8 > 40.0 && u8 < 50.0 &&
              u32 > 125.0 && u32 < 145.0,
          "256x8 U(M) calibrated invariants regressed");

  // Qwen4 QSA KV clamping at budget preserved.
  {
    AdaptiveSpecController q4_ctrl(make_qwen4_cfg(SpecSearchMode::On, 4U));
    const std::array<SpecSlotQuery, 1> q2k{{{0U, 3U, 2048U}}};
    const std::array<SpecSlotQuery, 1> q32k{{{0U, 3U, 32768U}}};
    const std::array<std::uint32_t, 1> k2{2U};
    require(std::abs(q4_ctrl.predict_batch_ms(q2k, k2) -
                     q4_ctrl.predict_batch_ms(q32k, k2)) < 1e-9,
            "qwen4 QSA KV budget clamping regressed");
  }

  // Default non-qwen4 MtpDepthController warmup {3,4,5} & kDefaultMarginalMs=0.95 unchanged.
  require(std::abs(MtpDepthController::kDefaultMarginalMs - 0.95) < 1e-9,
          "MtpDepthController::kDefaultMarginalMs must remain 0.95");
  MtpDepthController legacy5(5U, false);
  for (std::uint32_t expected : {3U, 4U, 5U}) {
    const std::uint32_t d = legacy5.select_depth(5U);
    require(d == expected, "legacy MtpDepthController warmup {3,4,5} regressed");
    legacy5.observe(d, d, 8.0 + 0.95 * double(d), true);
  }
}

void test_qwen4_35b_dflash2_backoff_and_phase_reset() {
  SpecControllerConfig cfg35;
  cfg35.mode = SpecSearchMode::Auto;
  cfg35.max_draft_tokens = 7U;
  cfg35.max_slots = 8U;
  cfg35.hidden_size = 2048U;
  cfg35.num_layers = 40U;
  cfg35.full_attn_layers = 10U;
  cfg35.num_experts = 256U;
  cfg35.experts_per_token = 8U;
  cfg35.warmup_rounds = 2U;
  cfg35.max_batch_verify_tokens = 64U;
  cfg35.gpu_cores = 80U;
  cfg35.bandwidth_scale_vs_ultra = 1.0;
  cfg35.is_qwen4_exp = true;
  cfg35.qsa_kv_budget = 2048U;

    // 1. Moderate T=0.6 <think> turbulence (pos-0 survival ~0.27, above 0.14
    //    adversarial floor) trims to exact bucket K=3..4 instead of gating to K=0.
    {
      AdaptiveSpecController ctrl(cfg35);
      require(std::abs(ctrl.ema_draft_base_ms() - 1.74) < 1e-9,
              "Qwen4-35B-A3B BF16 DFlash2 draft_base_ms prior must be 1.74 ms");
      ctrl.reset_slot(0U, 0.6F);
      const std::array<std::uint32_t, 5> think_pat{0U, 0U, 1U, 0U, 0U};
      for (const std::uint32_t acc : think_pat) {
        ctrl.observe_round(0U, 7U, acc, true, 1.95, 10.36, 0.08, 8U);
      }
      const auto dec = ctrl.select_single_depth({0U, 7U, 8192U, 0.6F});
      require(!dec.gated && (dec.k == 3U || dec.k == 4U),
              "Qwen4-35B-A3B moderate <think> survival (~0.27) must trim to K=3..4 without gating, got k=" +
                  std::to_string(dec.k));
    }

  // 2. Sustained 0-accept collapse (10 rounds -> survival[0] ~0.099 < 0.14) gates
  //    to K=0, probes after 2 rounds at full BM=8 K=7, caps backoff <= 8 rounds
  //    (never 128), and recovers in 1 round when a probe accepts >= 1 proposal.
  {
    AdaptiveSpecController ctrl(cfg35);
    for (std::uint32_t r = 0U; r < 10U; ++r) {
      ctrl.observe_round(0U, 7U, 0U, true, 1.5, 7.2, 0.2, 8U);
    }
    // Initial gated backoff interval on Qwen4-35B-A3B is 2 K=0 rounds.
    for (std::uint32_t step = 0U; step < 2U; ++step) {
      const auto d = ctrl.select_single_depth({0U, 7U, 8192U, 0.6F});
      require(d.k == 0U && d.gated && !d.probe,
              "Qwen4-35B-A3B initial backoff round " + std::to_string(step) +
                  " must gate to K=0");
    }
    const auto probe1 = ctrl.select_single_depth({0U, 7U, 8192U, 0.6F});
    require(probe1.probe && probe1.k == 7U,
            "Qwen4-35B-A3B B=1 probe after 2 rounds must use full BM=8 K=7");

    // Failed probes double interval 2 -> 4 -> 8 -> capped at 8 (never 16..128).
    ctrl.observe_round(0U, 7U, 0U, true, 1.5, 7.2, 0.2, 8U);
    for (std::uint32_t step = 0U; step < 4U; ++step) {
      const auto d = ctrl.select_single_depth({0U, 7U, 8192U, 0.6F});
      require(d.k == 0U && d.gated, "expected 4-round second backoff");
    }
    const auto probe2 = ctrl.select_single_depth({0U, 7U, 8192U, 0.6F});
    require(probe2.probe && probe2.k == 7U, "expected second probe at round 4");
    ctrl.observe_round(0U, 7U, 0U, true, 1.5, 7.2, 0.2, 8U);

    for (std::uint32_t cycle = 0U; cycle < 2U; ++cycle) {
      for (std::uint32_t step = 0U; step < 8U; ++step) {
        const auto d = ctrl.select_single_depth({0U, 7U, 8192U, 0.6F});
        require(d.k == 0U && d.gated,
                "Qwen4-35B-A3B backoff exceeded 8-round cap");
      }
      const auto pr = ctrl.select_single_depth({0U, 7U, 8192U, 0.6F});
      require(pr.probe && pr.k == 7U,
              "Qwen4-35B-A3B backoff must cap at 8 rounds (no 32/64/128 lockout)");
      if (cycle == 0U) {
        ctrl.observe_round(0U, 7U, 0U, true, 1.5, 7.2, 0.2, 8U);
      } else {
        // Probe accepts >=1 proposal -> immediate 1-round recovery to K=7!
        ctrl.observe_round(0U, 7U, 1U, true, 1.5, 7.2, 0.2, 8U);
      }
    }
    const auto recovered = ctrl.select_single_depth({0U, 7U, 8192U, 0.6F});
    require(!recovered.gated && !recovered.probe && recovered.k >= 3U &&
                recovered.k <= 7U && recovered.k != 6U,
            "Qwen4-35B-A3B probe accepting >=1 proposal must exit backoff immediately to active bucket {3,4,5,7}, got k=" +
                std::to_string(recovered.k));
  }

  // 3. Explicit </think> phase transition reset immediately unlocks gated K=0
  //    slots back to full K=7 on the very next decode round.
  {
    AdaptiveSpecController ctrl(cfg35);
    for (std::uint32_t r = 0U; r < 10U; ++r) {
      ctrl.observe_round(0U, 7U, 0U, true, 1.5, 7.2, 0.2, 8U);
    }
    const auto locked = ctrl.select_single_depth({0U, 7U, 12000U, 0.6F});
    require(locked.k == 0U && locked.gated, "expected gated state before </think>");
    ctrl.on_thinking_phase_exit(0U, 0.6F);
    const auto rebound = ctrl.select_single_depth({0U, 7U, 12001U, 0.6F});
    require(!rebound.gated && rebound.k == 7U,
            "on_thinking_phase_exit must immediately restore full K=7");
  }

  // 4. B=8 concurrent DFlash2 on M5 Ultra stays active inside fused t<=32
  //    kernels (K=3, M=32) instead of spilling to M=40 or gating all slots to K=0.
  {
    AdaptiveSpecController ctrl(cfg35);
    std::array<SpecSlotQuery, 8> q_b8{};
    for (std::size_t s = 0U; s < 8U; ++s) {
      q_b8[s] = SpecSlotQuery{s, 7U, 8040U, 0.6F};
    }
    const auto d_warm = ctrl.select_batch_depths(q_b8);
    for (const auto &d : d_warm) {
      require(!d.gated && d.k == 3U,
              "Qwen4-35B-A3B B=8 Auto must start at K=3 (M=32), got k=" +
                  std::to_string(d.k));
    }
    for (std::uint32_t r = 0U; r < 6U; ++r) {
      for (std::size_t s = 0U; s < 8U; ++s) {
        ctrl.observe_round(s, 3U, 1U, true, 2.8, 22.0, 0.3, 32U, false, 8U);
      }
    }
    const auto d_trim = ctrl.select_batch_depths(q_b8);
    for (const auto &d : d_trim) {
      require(!d.gated && d.k == 3U,
              "Qwen4-35B-A3B B=8 moderate T=0.6 survival must keep K=3 (M=32), got k=" +
                  std::to_string(d.k));
    }
  }

  // 5. Isolation: Qwen3.8-Flash-Next (h=2560, E=512) retains 8-round initial backoff.
  {
    AdaptiveSpecController flash_ctrl(make_qwen4_cfg(SpecSearchMode::On, 2U));
    flash_ctrl.reset_slot(0U, 0.7F);
    const std::array<std::uint32_t, 5> zero_pat{0U, 0U, 0U, 0U, 0U};
    feed_acceptance_profile(flash_ctrl, 0U, 4U, zero_pat, 4U);
    for (std::uint32_t step = 0U; step < 8U; ++step) {
      const auto d = flash_ctrl.select_single_depth({0U, 5U, 8192U, 0.7F});
      require(d.k == 0U && d.gated && !d.probe,
              "Flash-Next 8-round initial backoff altered at step " +
                  std::to_string(step));
    }
    const auto flash_probe =
        flash_ctrl.select_single_depth({0U, 5U, 8192U, 0.7F});
    require(flash_probe.probe && flash_probe.k == 3U,
            "Flash-Next B=1 probe after 8 rounds must remain K=3");
  }

  // 6. [MODEL:Qwen4-35B-A3B] Stage 6B fused Q8 W8A16 draft prior (1.44 ms) &
  //    exact-bucket {3,4,5,7} selection (never K=6), while BF16 stays 1.74 ms.
  {
    SpecControllerConfig cfg35_q8 = cfg35;
    cfg35_q8.draft_is_q8 = true;
    AdaptiveSpecController ctrl_q8(cfg35_q8);
    require(std::abs(ctrl_q8.ema_draft_base_ms() - 1.44) < 1e-9,
            "Qwen4-35B-A3B fused Q8 DFlash2 draft_base_ms prior must be 1.44 ms");
    ctrl_q8.reset_slot(0U, 0.6F);
    const auto warm_w2 = ctrl_q8.select_single_depth({0U, 7U, 16000U, 0.6F});
    require(!warm_w2.gated && warm_w2.k == 4U,
            "Qwen4-35B-A3B Q8 T=0.6 warmup must start at K=4");
    const std::array<std::uint32_t, 5> mod_think{1U, 2U, 1U, 0U, 1U};
    for (const std::uint32_t acc : mod_think) {
      ctrl_q8.observe_round(0U, 4U, acc, true, 1.56, 8.20, 0.08, 5U);
    }
    const auto d_w2 = ctrl_q8.select_single_depth({0U, 7U, 16000U, 0.6F});
    require(!d_w2.gated &&
                (d_w2.k == 3U || d_w2.k == 4U || d_w2.k == 5U || d_w2.k == 7U),
            "Qwen4-35B-A3B Q8 W2 must select exact bucket in {3,4,5,7}, got k=" +
                std::to_string(d_w2.k));
    ctrl_q8.on_thinking_phase_exit(0U, 0.6F);
    const auto d_ans = ctrl_q8.select_single_depth({0U, 7U, 16001U, 0.6F});
    require(!d_ans.gated && d_ans.k == 7U,
            "Qwen4-35B-A3B Q8 </think> exit must immediately restore K=7");
  }
}

void test_qwen4_35b_stage5_b1_dynamic_k() {
  SpecControllerConfig cfg35;
  cfg35.mode = SpecSearchMode::Auto;
  cfg35.max_draft_tokens = 7U;
  cfg35.max_slots = 4U;
  cfg35.hidden_size = 2048U;
  cfg35.num_layers = 40U;
  cfg35.full_attn_layers = 10U;
  cfg35.num_experts = 256U;
  cfg35.experts_per_token = 8U;
  cfg35.warmup_rounds = 4U;
  cfg35.max_batch_verify_tokens = 64U;
  cfg35.gpu_cores = 80U;
  cfg35.bandwidth_scale_vs_ultra = 1.0;
  cfg35.is_qwen4_exp = true;
  cfg35.qsa_kv_budget = 2048U;

  // 1. Post-Plan-1 16K B=1 verify cost curve calibration (< 1.5% vs M5 Ultra)
  //    and B>=2 curve isolation.
  {
    AdaptiveSpecController ctrl(cfg35);
    const std::array<std::pair<std::uint32_t, double>, 7> measured{{
        {1U, 1.000},
        {2U, 1.288},
        {3U, 1.400},
        {4U, 1.526},
        {5U, 1.642},
        {6U, 1.776},
        {8U, 1.990},
    }};
    for (const auto &[m, ref] : measured) {
      const double pred = ctrl.verify_cost_multiplier(m, 1U);
      const double rel = std::abs(pred - ref) / ref;
      require(rel < 0.015,
              "Qwen4-35B-A3B B=1 verify_cost_multiplier drift at M=" +
                  std::to_string(m) + ": pred=" + std::to_string(pred) +
                  " ref=" + std::to_string(ref));
    }
    // B=2 uses multi-slot formula (0.78*1.07 + 0.22*U(8)/8 != B=1 formula).
    require(ctrl.verify_cost_multiplier(8U, 2U) >
                ctrl.verify_cost_multiplier(8U, 1U) + 0.05,
            "Qwen4-35B-A3B B>=2 cost multiplier must stay isolated from B=1");
  }

  // 2. Low-T (T=0.2 W1 / T=0.0 W4): warms up at K=7 and holds K=7 under
  //    realistic heavy-tail W1 acceptance (AL~4.8 with 7-accept code sweeps).
  {
    AdaptiveSpecController ctrl(cfg35);
    ctrl.reset_slot(0U, 0.2F);
    const std::array<std::uint32_t, 4> w1_warm{3U, 7U, 5U, 7U};
    for (std::uint32_t r = 0U; r < 4U; ++r) {
      const auto d = ctrl.select_single_depth({0U, 7U, 8192U, 0.2F});
      require(!d.gated && d.k == 7U,
              "W1 T=0.2 warmup must stay at K=7, got k=" + std::to_string(d.k));
      ctrl.observe_round(0U, 7U, w1_warm[r], true, 1.95, 10.20, 0.08, 8U);
    }
    const std::array<std::uint32_t, 6> w1_steady{2U, 7U, 5U, 7U, 4U, 7U};
    for (std::uint32_t r = 0U; r < 12U; ++r) {
      const auto d = ctrl.select_single_depth({0U, 7U, 8192U, 0.2F});
      require(!d.gated && d.k == 7U,
              "W1 T=0.2 high-AL steady state must hold K=7, got k=" +
                  std::to_string(d.k));
      ctrl.observe_round(0U, d.k, w1_steady[r % w1_steady.size()], true, 1.95,
                         10.20, 0.08, d.k + 1U);
    }
    // Genuinely low-AL T=0.2 regime shift (AL~1.5) still exceeds the 8%
    // downsize hysteresis once smooth EMA converges and cleanly trims to K=3.
    for (std::uint32_t r = 0U; r < 48U; ++r) {
      ctrl.observe_round(0U, 7U, (r % 2U == 0U) ? 1U : 0U, true, 1.95, 10.20,
                         0.08, 8U);
    }
    const auto d_low = ctrl.select_single_depth({0U, 7U, 8192U, 0.2F});
    require(!d_low.gated && d_low.k == 3U,
            "genuinely low-AL T=0.2 stream must still trim to K=3, got k=" +
                std::to_string(d_low.k));
  }

  // 3. High-T (T=0.6 W2 <think>): warms up at K=4, trims to K=3..4 under
  //    AL~2.0..2.3, NEVER picks K=6 (even at limit=6), triggers periodic K=7
  //    anti-lock probe every 20 rounds, and immediately rebounds to K=7 on
  //    </think> phase exit (even at T=0.6).
  {
    AdaptiveSpecController ctrl(cfg35);
    ctrl.reset_slot(0U, 0.6F);
    for (std::uint32_t r = 0U; r < 4U; ++r) {
      const auto d = ctrl.select_single_depth({0U, 7U, 15600U, 0.6F});
      require(!d.gated && d.k == 4U,
              "W2 T=0.6 initial warmup must use K=4, got k=" +
                  std::to_string(d.k));
      ctrl.observe_round(0U, 4U, (r % 2U == 0U) ? 1U : 2U, true, 1.87, 8.56,
                         0.08, 5U);
    }
    // Check limit=6 never emits K=6 (M=7 pads to M=8).
    {
      const auto d6 = ctrl.select_single_depth({0U, 6U, 15600U, 0.6F});
      require(d6.k != 6U && (d6.k == 3U || d6.k == 4U || d6.k == 5U),
              "Qwen4-35B-A3B B=1 must never emit K=6, got k=" +
                  std::to_string(d6.k));
    }
    // Steady-state <think> (AL ~ 2.1): picks K=3 and fires anti-lock K=7 probe
    // on the 24th round below K=7.
    ctrl.reset_slot(0U, 0.6F);
    for (std::uint32_t r = 0U; r < 4U; ++r) {
      (void)ctrl.select_single_depth({0U, 7U, 15600U, 0.6F});
      ctrl.observe_round(0U, 4U, (r % 2U == 0U) ? 1U : 0U, true, 1.87, 8.56,
                         0.08, 5U);
    }
    bool saw_anti_lock_probe = false;
    std::uint32_t low_k_count = 0U;
    for (std::uint32_t r = 0U; r < 28U; ++r) {
      const auto d = ctrl.select_single_depth({0U, 7U, 15600U, 0.6F});
      require(!d.gated && d.k != 6U,
              "W2 <think> must stay active and never pick K=6");
      if (d.probe) {
        require(d.k == 7U, "anti-lock probe must use K=7");
        saw_anti_lock_probe = true;
      } else {
        require(d.k == 3U || d.k == 4U,
                "W2 <think> AL~2.1 must choose K=3..4, got k=" +
                    std::to_string(d.k));
        ++low_k_count;
      }
      ctrl.observe_round(0U, d.k, (r % 3U == 0U) ? 2U : 1U, true, 1.84, 7.97,
                         0.08, d.k + 1U);
    }
    require(saw_anti_lock_probe && low_k_count >= 20U,
            "W2 <think> must run K=3..4 with periodic K=7 anti-lock probe");

    // </think> phase exit at T=0.6 -> immediate rebound to K=7 (bypassing K=4
    // high-T warmup) and stays K=7 when answer phase has high acceptance!
    ctrl.on_thinking_phase_exit(0U, 0.6F);
    const std::array<std::uint32_t, 4> ans_pat{3U, 7U, 5U, 7U};
    for (std::uint32_t r = 0U; r < 8U; ++r) {
      const auto d = ctrl.select_single_depth({0U, 7U, 16000U, 0.6F});
      require(!d.gated && d.k == 7U,
              "W2 answer phase after </think> must hold K=7, got k=" +
                  std::to_string(d.k));
      ctrl.observe_round(0U, 7U, ans_pat[r % ans_pat.size()], true, 1.95, 10.36,
                         0.08, 8U);
    }
  }

  // 4. B=2 concurrency on Qwen4-35B-A3B remains on auto_qwen4_ultra_bounded
  //    (zero regression for B>=2).
  {
    AdaptiveSpecController ctrl(cfg35);
    const std::array<SpecSlotQuery, 2> q_b2{{{0U, 7U, 15600U, 0.6F},
                                             {1U, 7U, 15600U, 0.6F}}};
    const auto d_b2 = ctrl.select_batch_depths(q_b2);
    require(d_b2[0].k == 7U && d_b2[1].k == 7U,
            "Qwen4-35B-A3B B=2 warmup must remain untouched at K=7");
  }

  // 5. [MODEL:Qwen4-35B-A3B] Stage 6C single-CB chained timing split safeguard:
  //    splitting joint batch_ms as `draft_ms = ema_draft_base_ms + 0.030 * k`,
  //    `verify_ms = max(0.1, total_batch_ms - draft_ms)` keeps `ema_draft_base_ms`
  //    unpolluted (1.44 ms for Q8) and matches CHAIN=0 W2 dynamic K in {3,4,5,7}.
  {
    SpecControllerConfig cfg_q8 = cfg35;
    cfg_q8.draft_is_q8 = true;
    AdaptiveSpecController ctrl_unchained(cfg_q8);
    AdaptiveSpecController ctrl_chained(cfg_q8);
    ctrl_unchained.reset_slot(0U, 0.6F);
    ctrl_chained.reset_slot(0U, 0.6F);

    const std::array<std::uint32_t, 12> acc_trace{1U, 0U, 2U, 1U, 1U, 0U,
                                                  2U, 3U, 1U, 1U, 0U, 2U};
    for (std::size_t r = 0; r < acc_trace.size(); ++r) {
      const auto du =
          ctrl_unchained.select_single_depth({0U, 7U, 16000U, 0.6F});
      const auto dc =
          ctrl_chained.select_single_depth({0U, 7U, 16000U, 0.6F});
      require(du.k == dc.k && du.gated == dc.gated && du.probe == dc.probe,
              "Stage 6C chained EMA split diverged from unchained W2 K decision at round " +
                  std::to_string(r) + ": chained=" + std::to_string(dc.k) +
                  " vs unchained=" + std::to_string(du.k));
      const double true_draft_ms = 1.44 + 0.030 * double(du.k);
      const double true_verify_ms =
          5.15 * ctrl_unchained.verify_cost_multiplier(du.k + 1U, 1U);
      const double total_batch_ms = true_draft_ms + true_verify_ms;
      ctrl_unchained.observe_round(0U, du.k, acc_trace[r], true, true_draft_ms,
                                   true_verify_ms, 0.08, du.k + 1U);
      const double split_draft_ms =
          ctrl_chained.ema_draft_base_ms() + 0.030 * double(dc.k);
      const double split_verify_ms =
          std::max(0.1, total_batch_ms - split_draft_ms);
      ctrl_chained.observe_round(0U, dc.k, acc_trace[r], true, split_draft_ms,
                                 split_verify_ms, 0.08, dc.k + 1U);
      require(std::abs(ctrl_chained.ema_draft_base_ms() - 1.44) < 1e-9,
              "Stage 6C chained EMA split polluted ema_draft_base_ms: " +
                  std::to_string(ctrl_chained.ema_draft_base_ms()));
    }
  }

  // 6. [MODEL:Qwen4-35B-A3B] Stage 9 WI9.1a: W1 T=0.2 moderate-high survival
  //    (AL~3.5, smooth_survival[0]>=0.62) holds K=7 without premature K=4/5
  //    downsizing; B=4 (>=4K ctx) caps K<=3 (T>=0.50) / K<=4 (T<0.50); env
  //    rollback OMLX_M5_DISABLE_Q4_S9_SPEC_POLICY=1 restores legacy B=4 K=7.
  {
    unsetenv("OMLX_M5_DISABLE_Q4_S9_SPEC_POLICY");
    AdaptiveSpecController ctrl(cfg35);
    ctrl.reset_slot(0U, 0.2F);
    // Feed mixed code sequence (p0 ~ 0.72, AL ~ 3.5): previously risked
    // downsizing to K=4/5; Stage 9 WI9.1a must hold K=7 while p0 >= 0.62.
    const std::array<std::uint32_t, 8> w1_fluct{4U, 2U, 7U, 0U, 5U, 3U, 0U, 7U};
    for (std::uint32_t r = 0U; r < 24U; ++r) {
      const auto d = ctrl.select_single_depth({0U, 7U, 8192U, 0.2F});
      require(!d.gated && d.k == 7U,
              "Stage 9 WI9.1a W1 T=0.2 fluctuating high survival must hold K=7, got k=" +
                  std::to_string(d.k));
      ctrl.observe_round(0U, d.k, w1_fluct[r % w1_fluct.size()], true, 1.63,
                         9.67, 0.10, d.k + 1U);
    }

    const std::array<SpecSlotQuery, 4> q_b4_8k_hi{
        {{0U, 7U, 8192U, 0.6F},
         {1U, 7U, 8192U, 0.6F},
         {2U, 7U, 8192U, 0.6F},
         {3U, 7U, 8192U, 0.6F}}};
    const auto d_b4_hi = ctrl.select_batch_depths(q_b4_8k_hi);
    for (const auto &d : d_b4_hi) {
      require(!d.gated && d.k == 3U,
              "Stage 9 WI9.1a B=4 8K T=0.6 must cap at K=3 (M=16), got k=" +
                  std::to_string(d.k));
    }

    const std::array<SpecSlotQuery, 4> q_b4_8k_lo{
        {{0U, 7U, 8192U, 0.2F},
         {1U, 7U, 8192U, 0.2F},
         {2U, 7U, 8192U, 0.2F},
         {3U, 7U, 8192U, 0.2F}}};
    const auto d_b4_lo = ctrl.select_batch_depths(q_b4_8k_lo);
    for (const auto &d : d_b4_lo) {
      require(!d.gated && d.k == 4U,
              "Stage 9 WI9.1a B=4 8K T=0.2 must cap at K=4 (M=20), got k=" +
                  std::to_string(d.k));
    }

    const std::array<SpecSlotQuery, 4> q_b4_512{
        {{0U, 7U, 512U, 0.6F},
         {1U, 7U, 512U, 0.6F},
         {2U, 7U, 512U, 0.6F},
         {3U, 7U, 512U, 0.6F}}};
    const auto d_b4_512 = ctrl.select_batch_depths(q_b4_512);
    for (const auto &d : d_b4_512) {
      require(!d.gated && d.k == 7U,
              "Stage 9 WI9.1a B=4 512 must keep K=7, got k=" +
                  std::to_string(d.k));
    }

    setenv("OMLX_M5_DISABLE_Q4_S9_SPEC_POLICY", "1", 1);
    AdaptiveSpecController ctrl_off(cfg35);
    const auto d_b4_off = ctrl_off.select_batch_depths(q_b4_8k_hi);
    for (const auto &d : d_b4_off) {
      require(!d.gated && d.k == 7U,
              "WI9.1a rollback env must restore B=4 K=7, got k=" +
                  std::to_string(d.k));
    }
    unsetenv("OMLX_M5_DISABLE_Q4_S9_SPEC_POLICY");
  }
}

void test_option_a_gpu_lossless_rejection_verifier(const char *argv0) {
  if (argv0 == nullptr) {
    return;
  }
  const auto exe_dir = std::filesystem::path(argv0).parent_path();
  const auto lib_dir = exe_dir / "metallib";
  if (!std::filesystem::is_regular_file(
          lib_dir / "omlx_m5_dflash_forward.metallib") ||
      !std::filesystem::is_regular_file(
          lib_dir / "omlx_m5_position_sampling.metallib")) {
    return;
  }

  constexpr std::uint32_t kVocab = 257U;
  auto ctx = MetalContext::create();
  auto logits_buf = ctx.make_buffer(8ULL * kVocab * 2ULL);
  TargetGpuVerifier verifier(ctx, logits_buf, kVocab, lib_dir,
                             SamplingContract::PositionCoupledV1);

  // Construct BF16 target logits across 8 rows where top_k=48 (>32, exercising
  // kFast64TgMaxTopK=64) + top_p=0.95 retains exactly 4 tokens {10, 20, 30, 40}
  // while draft q_draft proposes over {10, 20, 99} (token 99 is outside Target's
  // top_p support, and tokens 30 & 40 have q_draft == 0!).
  std::vector<std::uint16_t> raw_logits(8ULL * kVocab, float_to_bf16(-24.0F));
  const std::array<std::uint32_t, 5> top_ids{10U, 20U, 30U, 40U, 50U};
  const std::array<float, 5> top_raw_scores{3.2F, 2.5F, 2.1F, 1.8F, 0.4F};
  for (std::uint32_t r = 0U; r < 8U; ++r) {
    for (std::size_t i = 0U; i < top_ids.size(); ++i) {
      raw_logits[std::uint64_t(r) * kVocab + top_ids[i]] =
          float_to_bf16(top_raw_scores[i]);
    }
  }
  logits_buf.write(std::as_bytes(std::span(raw_logits)));

  const float temp = 0.7F;
  const float top_p = 0.95F;
  // Exact BF16-quantized Target distribution after top_k=48 + top_p=0.95.
  std::array<double, 5> w{};
  const float s0 = bf16_to_float(float_to_bf16(top_raw_scores[0]));
  double z0 = 0.0;
  for (std::size_t i = 0U; i < 5U; ++i) {
    const float si = bf16_to_float(float_to_bf16(top_raw_scores[i]));
    w[i] = std::exp((double(si) - double(s0)) / double(temp));
    z0 += w[i];
  }
  std::size_t retained = 5U;
  double cum = 0.0;
  for (std::size_t i = 0U; i < 5U; ++i) {
    cum += w[i] / z0;
    if (cum >= double(top_p)) {
      retained = i + 1U;
      break;
    }
  }
  require(retained == 4U, "expected 4-token top_p=0.95 Target nucleus");
  double kept_z = 0.0;
  for (std::size_t i = 0U; i < retained; ++i) {
    kept_z += w[i];
  }
  std::vector<double> p_exact(kVocab, 0.0);
  for (std::size_t i = 0U; i < retained; ++i) {
    p_exact[top_ids[i]] = w[i] / kept_z;
  }

  // Draft distribution q_draft over {10, 20, 99} (deliberately mismatched +
  // missing 30, 40 and including out-of-nucleus 99 to stress both acceptance
  // and (p_target - q_draft)_+ residual resampling).
  const std::vector<std::int32_t> q_ids{10, 20, 99};
  const std::vector<float> q_probs{0.35F, 0.45F, 0.20F};
  const double expected_accept_rate =
      std::min(p_exact[10], 0.35) + std::min(p_exact[20], 0.45) +
      std::min(p_exact[99], 0.20);

  constexpr std::uint32_t kTrials = 4000U;
  std::vector<std::uint32_t> pos0_counts(kVocab, 0U);
  std::uint32_t pos0_accepted = 0U;

  GpuSamplingOptions sampling{
      .temperature = temp,
      .top_k = 48U, // > 32: exercises kFast64TgMaxTopK=64 stage1/stage2!
      .top_p = top_p,
      .seed = 424242ULL,
      .contract = SamplingContract::PositionCoupledV1,
  };

  for (std::uint32_t t = 0U; t < kTrials; ++t) {
    const float u_d = position_sampling_uniform(
        sampling.seed, 1000ULL + t * 8ULL, 1U, 0x4446325f44524654ULL);
    std::int32_t chosen_tok = q_ids.back();
    if (u_d < q_probs[0]) {
      chosen_tok = q_ids[0];
    } else if (u_d < q_probs[0] + q_probs[1]) {
      chosen_tok = q_ids[1];
    }
    const std::array<SelectorStep, 1> props{{SelectorStep{
        .token = chosen_tok,
        .candidate_ids = q_ids,
        .probabilities = q_probs,
    }}};

    auto pend = verifier.enqueue_select(props, sampling, 1000ULL + t * 8ULL, true);
    const auto icb_res = verifier.finish_select(std::move(pend));
    if (t < 64U) {
      const auto dir_res =
          verifier.select(props, sampling, 1000ULL + t * 8ULL, false);
      require(icb_res.verification.licensed_outputs ==
                      dir_res.verification.licensed_outputs &&
                  icb_res.verification.accepted_proposals ==
                      dir_res.verification.accepted_proposals,
              "Option A async ICB vs direct GPU rejection verify mismatch");
      auto prep = verifier.prepare_select(props, sampling, 1000ULL + t * 8ULL, true);
      require(prep.icb != nullptr, "Option A prepare_select must bind ICB");
      const auto sub = ctx.replay_icb_batch(std::span(&prep.icb, 1U));
      const auto prep_res =
          verifier.finish_prepared_select(std::move(prep), true, sub);
      require(icb_res.verification.licensed_outputs ==
                      prep_res.verification.licensed_outputs &&
                  icb_res.verification.accepted_proposals ==
                      prep_res.verification.accepted_proposals,
              "Option A batched prepare_select vs async ICB verify mismatch");
    }
    require(!icb_res.verification.licensed_outputs.empty(),
            "Option A verifier returned empty licensed_outputs");
    const std::int32_t out0 = icb_res.verification.licensed_outputs[0];
    require(out0 >= 0 && std::uint32_t(out0) < kVocab, "invalid output token");
    ++pos0_counts[std::uint32_t(out0)];
    if (icb_res.verification.accepted_proposals >= 1U) {
      ++pos0_accepted;
      require(icb_res.verification.licensed_outputs.size() == 2U,
              "accepted K=1 round must emit accepted + bonus token");
      const std::int32_t bonus = icb_res.verification.licensed_outputs[1];
      require(p_exact[std::uint32_t(bonus)] > 0.0,
              "bonus token leaked outside Target top_k/top_p support");
    }
  }

  for (std::uint32_t v = 0U; v < kVocab; ++v) {
    const double emp = double(pos0_counts[v]) / double(kTrials);
    if (p_exact[v] == 0.0) {
      require(pos0_counts[v] == 0U,
              "Option A leaked non-zero probability onto truncated token " +
                  std::to_string(v));
    } else {
      require(std::abs(emp - p_exact[v]) < 0.025,
              "Option A marginal distribution drifted from p_target on token " +
                  std::to_string(v) + ": emp=" + std::to_string(emp) +
                  " exact=" + std::to_string(p_exact[v]));
    }
  }
  const double emp_acc = double(pos0_accepted) / double(kTrials);
  require(std::abs(emp_acc - expected_accept_rate) < 0.025,
          "Option A acceptance rate drifted from sum min(p,q): emp=" +
              std::to_string(emp_acc) +
              " expected=" + std::to_string(expected_accept_rate));
}

void test_qwen38_flash_next_stage4_dflash2_controller() {
  SpecControllerConfig cfg{
      .mode = SpecSearchMode::Auto,
      .max_draft_tokens = 7,
      .max_slots = 4,
      .hidden_size = 2560,
      .num_layers = 48,
      .full_attn_layers = 12,
      .num_experts = 512,
      .experts_per_token = 10,
      .plain_margin = 1.05,
      .warmup_rounds = 4,
      .max_batch_verify_tokens = 64,
      .gpu_cores = 80,
      .bandwidth_scale_vs_ultra = 1.0,
      .is_qwen4_exp = true,
      .qsa_kv_budget = 2048,
      .draft_is_q8 = true,
      .draft_is_dflash2 = true,
  };
  AdaptiveSpecController ctrl(cfg);

  // 1. Verify B=1 20K verify_cost_multiplier matches live Stage 5C post-NAX-HC measured M in {1,2,3,4,5,6,8} <= 1.0%
  const std::array<std::pair<std::uint32_t, double>, 7> measured{{
      {1U, 1.0000},
      {2U, 1.3175},
      {3U, 1.4303},
      {4U, 1.5895},
      {5U, 1.7401},
      {6U, 1.8622},
      {8U, 2.0988},
  }};
  for (const auto &[m, meas] : measured) {
    const double pred = ctrl.verify_cost_multiplier(m, 1U);
    require(std::abs(pred - meas) / meas <= 0.01,
            "Flash-Next Stage 5C verify_cost_multiplier drift >1% at M=" +
                std::to_string(m));
  }
  require(ctrl.verify_cost_multiplier(9U, 2U) >=
              ctrl.verify_cost_multiplier(8U, 2U),
          "Multi-slot verify_cost_multiplier must stay monotonic across M=8->9");

  // 2. B=1 T=0.6: warmup at K=5 (M=6), strictly
  //    K in {3,4,5,7} (never 6), K=5 36-round anti-lock probe, 1% upgrade
  //    hysteresis out of K=3, and immediate </think> rebound to K=7.
  ctrl.reset_slot(0U, 0.6F);
  for (int r = 0; r < 4; ++r) {
    const auto d = ctrl.select_single_depth(
        {.slot = 0U, .max_k = 7U, .context_tokens = 16384U, .temperature = 0.6F});
    require(d.k == 5U && !d.gated,
            "Flash-Next Stage 5C T=0.6 must warm up at K=5 (M=6)");
    ctrl.observe_round(0U, d.k, 1U, true, 1.80, 16.9, 0.175);
  }
  bool saw_probe = false;
  for (int r = 0; r < 38; ++r) {
    const auto d = ctrl.select_single_depth(
        {.slot = 0U, .max_k = 7U, .context_tokens = 16384U, .temperature = 0.6F});
    require(d.k == 3U || d.k == 4U || d.k == 5U || d.k == 7U,
            "Flash-Next B=1 DFlash2 chose invalid bucket K=" +
                std::to_string(d.k));
    require(d.k != 6U, "Flash-Next B=1 DFlash2 must never choose K=6");
    if (d.probe) {
      require(d.k == 5U, "Flash-Next T>=0.50 anti-lock probe must use K=5");
      saw_probe = true;
    }
    ctrl.observe_round(0U, d.k, 1U, true, 1.80, 16.0, 0.175);
  }
  require(saw_probe, "Expected 36-round K=5 anti-lock probe when K < 5");
  for (int r = 0; r < 24; ++r) {
    const auto d = ctrl.select_single_depth(
        {.slot = 0U, .max_k = 7U, .context_tokens = 16384U, .temperature = 0.6F});
    ctrl.observe_round(0U, d.k, d.k, true, 1.80, 16.0, 0.175);
  }
  const auto upgraded = ctrl.select_single_depth(
      {.slot = 0U, .max_k = 7U, .context_tokens = 16384U, .temperature = 0.6F});
  require(upgraded.k >= 4U,
          "Rising acceptance T=0.6 stream must upgrade out of K=3");
  ctrl.on_thinking_phase_exit(0U, 0.6F);
  const auto rebound = ctrl.select_single_depth(
      {.slot = 0U, .max_k = 7U, .context_tokens = 16500U, .temperature = 0.6F});
  require(rebound.k == 7U && !rebound.gated,
          "on_thinking_phase_exit() must rebound immediately to K=7");

  // 3. B=1 T=0.2 holds K=7 on high acceptance, enters bounded [2, 8] backoff on
  //    adversarial S[0] < 0.20, and recovers in 1 round on accepting probe.
  ctrl.reset_slot(0U, 0.2F);
  for (int r = 0; r < 8; ++r) {
    const auto d = ctrl.select_single_depth(
        {.slot = 0U, .max_k = 7U, .context_tokens = 8192U, .temperature = 0.2F});
    require(d.k == 7U, "W1 T=0.2 high acceptance must hold K=7");
    ctrl.observe_round(0U, d.k, 5U, true, 2.15, 20.73, 0.176);
  }
  for (int r = 0; r < 24; ++r) {
    ctrl.observe_round(0U, 7U, 0U, true, 2.15, 20.73, 0.176);
  }
  const auto g1 = ctrl.select_single_depth(
      {.slot = 0U, .max_k = 7U, .context_tokens = 8192U, .temperature = 0.2F});
  const auto g2 = ctrl.select_single_depth(
      {.slot = 0U, .max_k = 7U, .context_tokens = 8192U, .temperature = 0.2F});
  const auto p_adv = ctrl.select_single_depth(
      {.slot = 0U, .max_k = 7U, .context_tokens = 8192U, .temperature = 0.2F});
  require(g1.gated && g1.k == 0U && g2.gated && g2.k == 0U &&
              p_adv.probe && p_adv.k == 7U,
          "Adversarial S[0]<0.20 must backoff 2 rounds then probe at K=7");
  ctrl.observe_round(0U, 7U, 2U, true, 2.15, 20.73, 0.176);
  const auto rec = ctrl.select_single_depth(
      {.slot = 0U, .max_k = 7U, .context_tokens = 8192U, .temperature = 0.2F});
  require(!rec.gated && rec.k >= 3U,
          "Accepting probe must recover out of backoff in 1 round");

  // 4. B=2..4 auto_qwen4_ultra_bounded empirical caps: B=2->3, B=3->4, B=4->3.
  auto make_q = [](std::size_t n) {
    std::vector<SpecSlotQuery> qs;
    for (std::size_t i = 0; i < n; ++i) {
      qs.push_back({.slot = i, .max_k = 7U, .context_tokens = 4096U, .temperature = 0.2F});
    }
    return qs;
  };
  for (std::size_t i = 0; i < 4; ++i) ctrl.reset_slot(i, 0.2F);
  const auto d_b2 = ctrl.select_batch_depths(make_q(2U));
  const auto d_b3 = ctrl.select_batch_depths(make_q(3U));
  const auto d_b4 = ctrl.select_batch_depths(make_q(4U));
  require(d_b2[0].k == 3U && d_b2[1].k == 3U, "B=2 must cap at K=3 (M=8 BM=8)");
  require(d_b3[0].k == 4U && d_b3[2].k == 4U, "B=3 must cap at K=4 (M=15 BM=16)");
  require(d_b4[0].k == 3U && d_b4[3].k == 3U, "B=4 must cap at K=3 (M=16 BM=16)");

  // 5. Legacy draft_is_dflash2 == false remains unaffected.
  SpecControllerConfig legacy_cfg = cfg;
  legacy_cfg.draft_is_dflash2 = false;
  AdaptiveSpecController legacy_ctrl(legacy_cfg);
  require(std::abs(legacy_ctrl.ema_ar_base_ms() - kQwen4ArBaseMs) < 1e-6,
          "Legacy Flash-Next MTP priors must stay unchanged when draft_is_dflash2=false");
}

void test_qwen38_27b_dense_dflash2_priors_and_curve() {
  // [MODEL:Qwen3.8-27B] Verify Stage 5 calibrated M5 Ultra priors, M=1..8
  // verify curve, K=7 invariance at B=1 and B=4, and rollback env flag.
  auto make_27b_cfg = [&](bool mivfp4, bool q8, std::uint32_t max_slots = 4U) {
    SpecControllerConfig cfg;
    cfg.mode = SpecSearchMode::Auto;
    cfg.max_draft_tokens = 7U;
    cfg.max_slots = max_slots;
    cfg.hidden_size = 5120U;
    cfg.num_layers = 64U;
    cfg.full_attn_layers = 16U;
    cfg.num_experts = 0U;
    cfg.experts_per_token = 0U;
    cfg.gpu_cores = 80U;
    cfg.is_qwen4_exp = false;
    cfg.draft_is_dflash2 = true;
    cfg.draft_is_mivfp4 = mivfp4;
    cfg.draft_is_q8 = q8;
    return cfg;
  };

  AdaptiveSpecController ctrl_fp4(make_27b_cfg(true, false));
  AdaptiveSpecController ctrl_q8(make_27b_cfg(false, true));
  AdaptiveSpecController ctrl_bf16(make_27b_cfg(false, false));

  require(std::abs(ctrl_fp4.ema_ar_base_ms() - 16.32) < 1e-6,
          "Qwen3.8-27B Stage 5 ema_ar_base_ms must equal 16.32");
  require(ctrl_fp4.ema_draft_base_ms() < ctrl_q8.ema_draft_base_ms() &&
              ctrl_q8.ema_draft_base_ms() < ctrl_bf16.ema_draft_base_ms(),
          "Qwen3.8-27B draft priors must rank MIVFP4 < Q8 < BF16");
  require(std::abs(ctrl_fp4.verify_cost_multiplier(1U, 1U) - 1.0) < 1e-9 &&
              std::abs(ctrl_fp4.verify_cost_multiplier(2U, 1U) - 1.202) < 1e-9 &&
              std::abs(ctrl_fp4.verify_cost_multiplier(8U, 1U) - 1.244) < 1e-9,
          "Qwen3.8-27B B=1 verify_cost_multiplier must match calibrated curve");

  const auto d1 = ctrl_fp4.select_single_depth(
      {.slot = 0U, .max_k = 7U, .context_tokens = 4096U, .temperature = 0.6F});
  require(d1.k == 7U, "Qwen3.8-27B B=1 Auto must keep K=7");

  const std::array<SpecSlotQuery, 4> q_b4{{
      {0U, 7U, 2048U, 0.0F},
      {1U, 7U, 2048U, 0.0F},
      {2U, 7U, 2048U, 0.0F},
      {3U, 7U, 2048U, 0.0F},
  }};
  const auto d_b4 = ctrl_fp4.select_batch_depths(q_b4);
  for (std::size_t i = 0; i < 4U; ++i) {
    require(d_b4[i].k == 7U, "Qwen3.8-27B B=4 Auto must keep K=7");
  }

  setenv("OMLX_M5_DISABLE_Q27B_SPEC_PRIORS", "1", 1);
  AdaptiveSpecController ctrl_fallback(make_27b_cfg(true, false));
  unsetenv("OMLX_M5_DISABLE_Q27B_SPEC_PRIORS");
  require(std::abs(ctrl_fallback.ema_ar_base_ms() - 24.4) < 1e-6,
          "OMLX_M5_DISABLE_Q27B_SPEC_PRIORS=1 must restore legacy 24.4 ms prior");
}

void test_qwen38_27b_stage6_dynamic_k_7_11_15() {
  auto make_cfg = [&](std::uint32_t max_k) {
    SpecControllerConfig cfg;
    cfg.mode = SpecSearchMode::Auto;
    cfg.max_draft_tokens = max_k;
    cfg.max_slots = 4U;
    cfg.hidden_size = 5120U;
    cfg.num_layers = 64U;
    cfg.full_attn_layers = 16U;
    cfg.num_experts = 0U;
    cfg.experts_per_token = 0U;
    cfg.gpu_cores = 80U;
    cfg.is_qwen4_exp = false;
    cfg.draft_is_dflash2 = true;
    cfg.draft_is_mivfp4 = true;
    return cfg;
  };
  AdaptiveSpecController ctrl(make_cfg(15U));

  // 1. M=1..16 verify_cost_multiplier calibration & monotonicity.
  require(std::abs(ctrl.verify_cost_multiplier(8U, 1U) - 1.244) < 1e-9 &&
              std::abs(ctrl.verify_cost_multiplier(12U, 1U) - 1.339) < 1e-9 &&
              std::abs(ctrl.verify_cost_multiplier(16U, 1U) - 1.392) < 1e-9,
          "Qwen3.8-27B Stage 6 verify_cost_multiplier mismatch at M=8/12/16");
  for (std::uint32_t m = 2U; m <= 16U; ++m) {
    require(ctrl.verify_cost_multiplier(m, 1U) >=
                ctrl.verify_cost_multiplier(m - 1U, 1U),
            "verify_cost_multiplier must remain monotonic across M=1..16");
  }

  // 2. T=0.6 max_k=15: warmup at K=7, stay K=7 at acc=2, rebound to K=15 on
  //    </think> exit, upgrade to K>=11 under sustained acc=7.
  ctrl.reset_slot(0U, 0.6F);
  for (int r = 0; r < 4; ++r) {
    const auto d = ctrl.select_single_depth(
        {.slot = 0U, .max_k = 15U, .context_tokens = 16384U, .temperature = 0.6F});
    require(d.k == 7U, "Q27B T=0.6 max_k=15 must warm up at K=7");
    ctrl.observe_round(0U, d.k, 2U, true, 2.55, 22.87, 0.28);
  }
  const auto steady_t06 = ctrl.select_single_depth(
      {.slot = 0U, .max_k = 15U, .context_tokens = 16384U, .temperature = 0.6F});
  require(steady_t06.k == 7U,
          "Q27B T=0.6 low-acceptance acc=2 must remain at K=7");

  ctrl.on_thinking_phase_exit(0U, 0.6F);
  const auto rebound = ctrl.select_single_depth(
      {.slot = 0U, .max_k = 15U, .context_tokens = 16500U, .temperature = 0.6F});
  require(rebound.k == 15U && !rebound.gated,
          "Q27B on_thinking_phase_exit must rebound immediately to K=15");

  ctrl.reset_slot(0U, 0.6F);
  for (int r = 0; r < 4; ++r) {
    const auto d = ctrl.select_single_depth(
        {.slot = 0U, .max_k = 15U, .context_tokens = 16384U, .temperature = 0.6F});
    ctrl.observe_round(0U, d.k, 7U, true, 2.55, 22.87, 0.28);
  }
  for (int r = 0; r < 30; ++r) {
    const auto d = ctrl.select_single_depth(
        {.slot = 0U, .max_k = 15U, .context_tokens = 16384U, .temperature = 0.6F});
    ctrl.observe_round(0U, d.k, std::min(d.k, 11U), true, 2.55, 22.87, 0.28);
  }
  const auto up = ctrl.select_single_depth(
      {.slot = 0U, .max_k = 15U, .context_tokens = 16384U, .temperature = 0.6F});
  require(up.k >= 11U,
          "Q27B T=0.6 sustained high acceptance must upgrade to K>=11");

  // 3. T=0.2 max_k=11: warmup at K=11, hold K=11 at acc=6, downsize to K=7
  //    at acc=1, and fire K=11 anti-lock probe after 24 rounds when S[0]>=0.76.
  AdaptiveSpecController ctrl11(make_cfg(11U));
  ctrl11.reset_slot(0U, 0.2F);
  for (int r = 0; r < 4; ++r) {
    const auto d = ctrl11.select_single_depth(
        {.slot = 0U, .max_k = 11U, .context_tokens = 8192U, .temperature = 0.2F});
    require(d.k == 11U, "Q27B T=0.2 max_k=11 must warm up at K=11");
    ctrl11.observe_round(0U, d.k, 6U, true, 2.55, 22.87, 0.28);
  }
  const auto hold11 = ctrl11.select_single_depth(
      {.slot = 0U, .max_k = 11U, .context_tokens = 8192U, .temperature = 0.2F});
  require(hold11.k == 11U, "Q27B T=0.2 acc=6 must hold K=11");

  for (int r = 0; r < 40; ++r) {
    const auto d = ctrl11.select_single_depth(
        {.slot = 0U, .max_k = 11U, .context_tokens = 8192U, .temperature = 0.2F});
    ctrl11.observe_round(0U, d.k, 1U, true, 2.55, 22.87, 0.28);
  }
  const auto down7 = ctrl11.select_single_depth(
      {.slot = 0U, .max_k = 11U, .context_tokens = 8192U, .temperature = 0.2F});
  require(down7.k == 7U, "Q27B T=0.2 sustained acc=1 must downsize to K=7");

  // While staying at K=7 with pos-0 hitting (acc=1 -> survival[0] -> 1.0),
  // verify the 24-round K=11 anti-lock probe fires.
  bool saw_k11_probe = false;
  for (int r = 0; r < 26; ++r) {
    const auto d = ctrl11.select_single_depth(
        {.slot = 0U, .max_k = 11U, .context_tokens = 8192U, .temperature = 0.2F});
    if (d.probe) {
      require(d.k == 11U, "Q27B anti-lock probe from K=7 must probe K=11");
      saw_k11_probe = true;
      break;
    }
    ctrl11.observe_round(0U, d.k, 1U, true, 2.55, 22.87, 0.28);
  }
  require(saw_k11_probe,
          "Q27B must fire K=11 anti-lock probe within 24 rounds when S[0]>=0.76");

  // 4. B=4 keeps K=7, and OMLX_M5_DISABLE_Q27B_DYN_K=1 pins K=limit.
  const std::array<SpecSlotQuery, 4> q_b4{{
      {0U, 15U, 2048U, 0.0F},
      {1U, 15U, 2048U, 0.0F},
      {2U, 15U, 2048U, 0.0F},
      {3U, 15U, 2048U, 0.0F},
  }};
  const auto d_b4 = ctrl.select_batch_depths(q_b4);
  for (std::size_t i = 0; i < 4U; ++i) {
    require(d_b4[i].k == 7U, "Q27B B=4 must keep K=7 even when max_k=15");
  }

  setenv("OMLX_M5_DISABLE_Q27B_DYN_K", "1", 1);
  AdaptiveSpecController ctrl_pinned(make_cfg(11U));
  const auto dp = ctrl_pinned.select_single_depth(
      {.slot = 0U, .max_k = 11U, .context_tokens = 8192U, .temperature = 0.6F});
  unsetenv("OMLX_M5_DISABLE_Q27B_DYN_K");
  require(dp.k == 11U,
          "OMLX_M5_DISABLE_Q27B_DYN_K=1 must pin K=limit without dynamic trim");
}

void test_qwen4_35b_stage2_narrow_vocab_prior() {
  SpecControllerConfig base_cfg{
      .mode = SpecSearchMode::Auto,
      .max_draft_tokens = 7U,
      .max_slots = 4U,
      .hidden_size = 2048U,
      .num_layers = 40U,
      .full_attn_layers = 10U,
      .num_experts = 256U,
      .experts_per_token = 8U,
      .gpu_cores = 80U,
      .is_qwen4_exp = true,
      .qsa_kv_budget = 512U,
      .draft_is_q8 = true,
      .draft_narrow_vocab = false,
  };
  AdaptiveSpecController ctrl_full(base_cfg);
  require(std::abs(ctrl_full.ema_draft_base_ms() - 1.44) < 1e-9,
          "Stage 2 off must preserve Q8 ema_draft_base_ms=1.44");
  base_cfg.draft_narrow_vocab = true;
  AdaptiveSpecController ctrl_narrow(base_cfg);
  require(std::abs(ctrl_narrow.ema_draft_base_ms() - 1.26) < 1e-9,
          "Stage 2 narrow vocab must lower Q8 ema_draft_base_ms to 1.26");
}

void test_qwen4_35b_b8_k3_cap_and_rollback() {
  struct EnvGuard {
    ~EnvGuard() { unsetenv("OMLX_M5_DISABLE_Q4_B8_K3_CAP"); }
  } guard;

  SpecControllerConfig cfg{
      .mode = SpecSearchMode::Auto,
      .max_draft_tokens = 7U,
      .max_slots = 8U,
      .hidden_size = 2048U,
      .num_layers = 40U,
      .full_attn_layers = 10U,
      .num_experts = 256U,
      .experts_per_token = 8U,
      .max_batch_verify_tokens = 64U,
      .gpu_cores = 80U,
      .is_qwen4_exp = true,
      .qsa_kv_budget = 512U,
      .draft_is_q8 = true,
      .draft_narrow_vocab = true,
  };

  std::array<SpecSlotQuery, 8> q8{};
  for (std::uint32_t i = 0; i < 8U; ++i) {
    q8[i] = SpecSlotQuery{i, 7U, 1024U, 0.2F};
  }
  {
    unsetenv("OMLX_M5_DISABLE_Q4_B8_K3_CAP");
    AdaptiveSpecController ctrl(cfg);
    const auto d8 = ctrl.select_batch_depths(q8);
    for (std::size_t i = 0; i < 8U; ++i) {
      require(d8[i].k <= 3U,
              "Qwen4-35B-A3B B=8 must cap draft depth K<=3 (total_m<=32)");
    }
  }
  {
    setenv("OMLX_M5_DISABLE_Q4_B8_K3_CAP", "1", 1);
    AdaptiveSpecController ctrl(cfg);
    const auto d8 = ctrl.select_batch_depths(q8);
    bool any_k4 = false;
    for (std::size_t i = 0; i < 8U; ++i) {
      if (d8[i].k == 4U) any_k4 = true;
    }
    require(any_k4,
            "OMLX_M5_DISABLE_Q4_B8_K3_CAP=1 must restore B=8 K<=4 cap");
  }
  unsetenv("OMLX_M5_DISABLE_Q4_B8_K3_CAP");
  {
    AdaptiveSpecController ctrl(cfg);
    std::array<SpecSlotQuery, 4> q4{};
    for (std::uint32_t i = 0; i < 4U; ++i) {
      q4[i] = SpecSlotQuery{i, 7U, 1024U, 0.2F};
    }
    const auto d4 = ctrl.select_batch_depths(q4);
    for (std::size_t i = 0; i < 4U; ++i) {
      require(d4[i].k <= 7U && d4[i].k >= 3U,
              "Qwen4-35B-A3B B=4 must not be over-capped by B=8 K<=3 rule");
    }
  }
}

void test_multi_sku_spec_controller_tiering() {
  struct SkuSpec {
    std::uint32_t cores;
    double bw;
    std::uint32_t max_verify;
    std::uint32_t b2_cap;
    std::uint32_t b4_cap_high_t;
  };
  const std::array<SkuSpec, 4> skus{{
      {80U, 1.0, 64U, 7U, 3U},
      {64U, 0.9195, 64U, 7U, 3U},
      {40U, 0.5117, 48U, 5U, 3U},
      {20U, 0.2558, 32U, 3U, 0U},
  }};
  for (const auto &sku : skus) {
    SpecControllerConfig cfg;
    cfg.mode = SpecSearchMode::Auto;
    cfg.max_draft_tokens = 7U;
    cfg.max_slots = 8U;
    cfg.hidden_size = 2048U;
    cfg.num_layers = 40U;
    cfg.full_attn_layers = 10U;
    cfg.num_experts = 256U;
    cfg.experts_per_token = 8U;
    cfg.warmup_rounds = 4U;
    cfg.max_batch_verify_tokens = sku.max_verify;
    cfg.gpu_cores = sku.cores;
    cfg.bandwidth_scale_vs_ultra = sku.bw;
    cfg.is_qwen4_exp = true;
    cfg.qsa_kv_budget = 2048U;
    cfg.draft_is_dflash2 = true;
    AdaptiveSpecController ctrl(cfg);

    const std::array<SpecSlotQuery, 1> q1{{SpecSlotQuery{0U, 7U, 1024U, 0.0F}}};
    const auto d1 = ctrl.select_batch_depths(q1);
    require(d1[0].k == 7U, "dynamic_b1 warmup must stay K=7 across all SKUs");

    const std::array<SpecSlotQuery, 2> q2{{
        SpecSlotQuery{0U, 7U, 1024U, 0.0F},
        SpecSlotQuery{1U, 7U, 1024U, 0.0F},
    }};
    const auto d2 = ctrl.select_batch_depths(q2);
    require(d2[0].k == sku.b2_cap && d2[1].k == sku.b2_cap,
            "Qwen4 B=2 bounded cap mismatch for gpu_cores=" +
                std::to_string(sku.cores));

    if (sku.cores >= 28U) {
      const std::array<SpecSlotQuery, 4> q4{{
          SpecSlotQuery{0U, 7U, 4096U, 0.6F},
          SpecSlotQuery{1U, 7U, 4096U, 0.6F},
          SpecSlotQuery{2U, 7U, 4096U, 0.6F},
          SpecSlotQuery{3U, 7U, 4096U, 0.6F},
      }};
      const auto d4 = ctrl.select_batch_depths(q4);
      require(d4[0].k == sku.b4_cap_high_t && d4[3].k == sku.b4_cap_high_t,
              "Qwen4 B=4 high-T bounded cap mismatch for gpu_cores=" +
                  std::to_string(sku.cores));
    }
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    test_qwen4_unique_experts_and_cost_cliffs();
    test_qwen4_b1_temperature_routing_and_ema();
    test_qwen4_b2_homogeneous_vs_heterogeneous();
    test_qwen4_mtp_depth_controller_and_batch_allocator();
    test_legacy_non_qwen4_invariants();
    test_qwen4_35b_dflash2_backoff_and_phase_reset();
    test_qwen4_35b_stage5_b1_dynamic_k();
    test_qwen4_35b_stage2_narrow_vocab_prior();
    test_qwen4_35b_b8_k3_cap_and_rollback();
    test_multi_sku_spec_controller_tiering();
    test_qwen38_flash_next_stage4_dflash2_controller();
    test_qwen38_27b_dense_dflash2_priors_and_curve();
    test_qwen38_27b_stage6_dynamic_k_7_11_15();
    test_option_a_gpu_lossless_rejection_verifier(argc > 0 ? argv[0] : nullptr);
    std::cout << "{\"passed\":true,\"suite\":\"qwen4_spec_controller\"}\n";
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
