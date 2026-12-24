#include "gdn_prefill.h"
#include "qwen4_index.h"
#include "qwen4_verify_budget.h"
#include "silicon_tuning.h"
#include "spec_controller.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

namespace {

using namespace omlx::m5;
using namespace omlx::m5::detail;
using namespace omlx::m5::detail::forward;

void require(bool cond, const std::string &msg) {
  if (!cond) {
    throw std::runtime_error("multi_sku_adaptation_tests FAILED: " + msg);
  }
}

struct ScopedEnv {
  std::string name;
  std::optional<std::string> prev;
  ScopedEnv(std::string key, const char *val) : name(std::move(key)) {
    if (const char *old = std::getenv(name.c_str())) {
      prev = std::string(old);
    }
    if (val != nullptr) {
      setenv(name.c_str(), val, 1);
    } else {
      unsetenv(name.c_str());
    }
  }
  ~ScopedEnv() {
    if (prev.has_value()) {
      setenv(name.c_str(), prev->c_str(), 1);
    } else {
      unsetenv(name.c_str());
    }
  }
};

std::filesystem::path find_repo_root() {
  std::filesystem::path cur = std::filesystem::current_path();
  for (int i = 0; i < 6; ++i) {
    if (std::filesystem::is_regular_file(
            cur / "docs/backend/silicon-calibrations/apple-m5-ultra-80gpu.json")) {
      return cur;
    }
    if (!cur.has_parent_path() || cur == cur.parent_path()) {
      break;
    }
    cur = cur.parent_path();
  }
  return {};
}

void test_silicon_tuning_defaults_and_calibrations() {
  struct ExpectedSku {
    U32 cores;
    const char *profile_id;
    double bw_scale;
    double compute_scale;
    U32 moe_nax;
    U32 dflash_k;
  };
  const std::array<ExpectedSku, 6> skus{{
      {80U, "apple-m5-ultra-80gpu", 1.0, 1.0, 1U, 7U},
      {64U, "apple-m5-ultra-64gpu", 1.0, 0.80, 1U, 7U},
      {40U, "apple-m5-max-40gpu", 0.5117, 0.50, 1U, 7U},
      {32U, "apple-m5-max-32gpu", 0.3833, 0.40, 1U, 7U},
      {20U, "apple-m5-pro-20gpu", 0.2558, 0.25, 1U, 7U},
      {16U, "apple-m5-pro-16gpu", 0.2558, 0.20, 1U, 7U},
  }};
  for (const auto &s : skus) {
    const auto cfg = resolve_silicon_tuning_for_cores(s.cores, 10U, true);
    require(cfg.profile_id == s.profile_id, "profile_id mismatch for " + std::string(s.profile_id));
    require(std::abs(cfg.bandwidth_scale_vs_ultra - s.bw_scale) < 1e-4,
            "bandwidth_scale_vs_ultra mismatch for " + std::string(s.profile_id));
    require(std::abs(cfg.compute_scale_vs_ultra - s.compute_scale) < 1e-4,
            "compute_scale_vs_ultra mismatch for " + std::string(s.profile_id));
    require(cfg.moe_nax_min_tokens == s.moe_nax,
            "moe_nax_min_tokens mismatch for " + std::string(s.profile_id));
    require(cfg.dflash_draft_tokens == s.dflash_k,
            "dflash_draft_tokens mismatch for " + std::string(s.profile_id));
  }

  const auto repo_root = find_repo_root();
  if (!repo_root.empty()) {
    const auto cal80 =
        repo_root / "docs/backend/silicon-calibrations/apple-m5-ultra-80gpu.json";
    const auto cal64 =
        repo_root / "docs/backend/silicon-calibrations/apple-m5-ultra-64gpu.json";
    const auto t80 = resolve_silicon_tuning_for_cores(80U, 10U, false, cal80);
    const auto t64 = resolve_silicon_tuning_for_cores(64U, 10U, false, cal64);
    require(t80.loaded_from_json && std::abs(t80.bandwidth_scale_vs_ultra - 1.0) < 1e-4 &&
                std::abs(t80.compute_scale_vs_ultra - 1.0) < 1e-4,
            "apple-m5-ultra-80gpu.json calibration mismatch");
    require(t64.loaded_from_json &&
                std::abs(t64.bandwidth_scale_vs_ultra - (890.0 / 967.9)) < 1e-4 &&
                std::abs(t64.compute_scale_vs_ultra - 0.80) < 1e-4,
            "apple-m5-ultra-64gpu.json effective_lm_head fallback mismatch");
  }
}

void test_hc_grid_and_r6_guards() {
  require(hc_all_select_grid_tgs_for_cores(80U, 80U, 80U) == 80U, "80/80 -> 80");
  require(hc_all_select_grid_tgs_for_cores(80U, 64U, 80U) == 64U,
          "configured_cores=64 on 80c host must cap to 64");
  require(hc_all_select_grid_tgs_for_cores(80U, 40U, 80U) == 40U, "80/40 -> 40");
  require(hc_all_select_grid_tgs_for_cores(80U, 20U, 80U) == 20U, "80/20 -> 20");
  require(hc_all_select_grid_tgs_for_cores(64U, 64U, 80U) == 64U, "64/64 -> 64");
  require(hc_all_select_grid_tgs_for_cores(40U, 40U, 80U) == 40U, "40/40 -> 40");
  require(hc_all_select_grid_tgs_for_cores(20U, 20U, 80U) == 20U, "20/20 -> 20");
  require(hc_all_select_grid_tgs_for_cores(20U, 64U, 80U) == 20U,
          "must clamp to physical cores for deadlock safety");

  require(hc_nax_r6_grid_eligible(80U), "_r6 must be enabled at 80 TGs");
  require(!hc_nax_r6_grid_eligible(64U), "_r6 must be disabled at 64 TGs (75% idle wave 2)");
  require(!hc_nax_r6_grid_eligible(40U), "_r6 must be disabled at 40 TGs (silent write omission)");
  require(!hc_nax_r6_grid_eligible(20U), "_r6 must be disabled at 20 TGs (silent write omission)");
}

void test_qsa_and_indexer_wave_exact_grids() {
  // 80c preserved bit-exactly.
  require(qwen4_qsa_mma_target_tgs(80U, 4U, false) == 80U &&
              qwen4_qsa_mma_target_tgs(80U, 4U, true) == 240U &&
              qwen4_qsa_mma_target_tgs(80U, 8U, true) == 320U,
          "80c qsa mma target mismatch");
  require(qwen4_qsa_split_fused_target_tgs(80U, false) == 160U &&
              qwen4_qsa_split_fused_target_tgs(80U, true) == 128U,
          "80c qsa split fused mismatch");
  require(qwen4_qsa_split_2pass_target_tgs(80U) == 80U, "80c 2pass mismatch");
  require(qwen4_index_shared_target_tgs(2048U, 80U) == 80U &&
              qwen4_index_shared_target_tgs(4096U, 80U) == 160U,
          "80c index shared mismatch");

  // 64c wave-exact.
  require(qwen4_qsa_mma_target_tgs(64U, 4U, false) == 64U &&
              qwen4_qsa_mma_target_tgs(64U, 4U, true) == 192U &&
              qwen4_qsa_mma_target_tgs(64U, 8U, true) == 256U,
          "64c qsa mma target must be 64/192/256");
  require(qwen4_qsa_split_fused_target_tgs(64U, false) == 128U &&
              qwen4_qsa_split_fused_target_tgs(64U, true) == 128U,
          "64c qsa split fused must be 128");
  require(qwen4_qsa_split_2pass_target_tgs(64U) == 64U, "64c 2pass must be 64");
  require(qwen4_index_shared_target_tgs(2048U, 64U) == 64U &&
              qwen4_index_shared_target_tgs(4096U, 64U) == 128U,
          "64c index shared must be 64/128");

  // 40c wave-exact.
  require(qwen4_qsa_mma_target_tgs(40U, 4U, false) == 40U &&
              qwen4_qsa_mma_target_tgs(40U, 4U, true) == 120U &&
              qwen4_qsa_mma_target_tgs(40U, 8U, true) == 160U,
          "40c qsa mma target must be 40/120/160");
  require(qwen4_qsa_split_fused_target_tgs(40U, false) == 80U &&
              qwen4_qsa_split_fused_target_tgs(40U, true) == 40U,
          "40c qsa split fused must be 80/40");
  require(qwen4_qsa_split_2pass_target_tgs(40U) == 40U, "40c 2pass must be 40");
  require(qwen4_index_shared_target_tgs(2048U, 40U) == 40U &&
              qwen4_index_shared_target_tgs(4096U, 40U) == 80U,
          "40c index shared must be 40/80");
  require(qwen4_index_t1_multi_target_tgs(64U, 40U) == 40U,
          "40c t1 multi must cap at 40");

  // 20c wave-exact.
  require(qwen4_qsa_mma_target_tgs(20U, 4U, false) == 20U &&
              qwen4_qsa_mma_target_tgs(20U, 4U, true) == 60U &&
              qwen4_qsa_mma_target_tgs(20U, 8U, true) == 80U,
          "20c qsa mma target must be 20/60/80");
  require(qwen4_qsa_split_fused_target_tgs(20U, false) == 40U &&
              qwen4_qsa_split_fused_target_tgs(20U, true) == 24U,
          "20c qsa split fused must be 40/24");
  require(qwen4_qsa_split_2pass_target_tgs(20U) == 20U, "20c 2pass must be 20");
  require(qwen4_index_shared_target_tgs(2048U, 20U) == 20U &&
              qwen4_index_shared_target_tgs(4096U, 20U) == 40U,
          "20c index shared must be 20/40");
  require(qwen4_index_t1_multi_target_tgs(64U, 20U) == 20U,
          "20c t1 multi must cap at 20");
}

void test_gdn_stage2_multi_sku() {
  ScopedEnv clear_slice("OMLX_M5_GDN_STAGE2_SLICE", nullptr);
  ScopedEnv clear_pers("OMLX_M5_GDN_STAGE2_PERSISTENT", nullptr);
  ScopedEnv clear_fake("OMLX_M5_FAKE_GPU_CORES", nullptr);

  // Qwen4 HiLo (Hv=32) must use exact dv=16 K_dv=8 across all 4 SKUs.
  for (const U32 cores : std::array<U32, 4>{{80U, 64U, 40U, 20U}}) {
    const auto s = select_gdn_stage2_schedule(32U, cores, 128U, true);
    require(s.use_dv16 && s.slices_per_head == 8U && s.total_tasks == 256U,
            "Qwen4 HiLo must select K_dv=8 for cores=" + std::to_string(cores));
  }

  // Non-HiLo 16-case matrix preserved verbatim.
  struct Case {
    U32 cores;
    U32 hv;
    U32 k_dv;
  };
  const std::array<Case, 16> m5_matrix{{
      {8U, 48U, 8U},   {8U, 32U, 8U},   {10U, 48U, 10U}, {10U, 32U, 10U},
      {16U, 48U, 8U},  {16U, 32U, 8U},  {20U, 48U, 10U}, {20U, 32U, 10U},
      {32U, 48U, 8U},  {32U, 32U, 8U},  {40U, 48U, 10U}, {40U, 32U, 10U},
      {64U, 48U, 8U},  {64U, 32U, 8U},  {80U, 48U, 8U},  {80U, 32U, 10U},
  }};
  for (const auto &c : m5_matrix) {
    const auto s = select_gdn_stage2_schedule(c.hv, c.cores, 128U, false);
    require(s.use_dv16 && s.slices_per_head == c.k_dv,
            "Non-HiLo GDN matrix mismatch for cores=" + std::to_string(c.cores) +
                " Hv=" + std::to_string(c.hv));
  }
}

void test_spec_controller_multi_sku() {
  const std::array<U32, 4> skus{{80U, 64U, 40U, 20U}};
  for (const U32 cores : skus) {
    const double bw = (cores == 80U) ? 1.0
                      : (cores == 64U) ? (890.0 / 967.9)
                      : (cores == 40U) ? 0.5117
                                       : 0.2558;
    const U32 max_v = (cores >= 64U) ? 64U : ((cores >= 28U) ? 48U : 32U);

    // 1. Qwen4-35B-A3B B=1 dynamic_b1 + B>=2 bounded tiering.
    SpecControllerConfig q35;
    q35.mode = SpecSearchMode::Auto;
    q35.max_draft_tokens = 7U;
    q35.max_slots = 8U;
    q35.hidden_size = 2048U;
    q35.num_layers = 40U;
    q35.full_attn_layers = 10U;
    q35.num_experts = 256U;
    q35.experts_per_token = 8U;
    q35.warmup_rounds = 4U;
    q35.max_batch_verify_tokens = max_v;
    q35.gpu_cores = cores;
    q35.bandwidth_scale_vs_ultra = bw;
    q35.is_qwen4_exp = true;
    q35.qsa_kv_budget = 2048U;
    q35.draft_is_dflash2 = true;
    AdaptiveSpecController ctrl35(q35);

    const std::array<SpecSlotQuery, 1> q1_hi{{SpecSlotQuery{0U, 7U, 1024U, 0.6F}}};
    const auto d1_hi = ctrl35.select_batch_depths(q1_hi);
    require(d1_hi[0].k == 4U,
            "Qwen4-35B dynamic_b1 T=0.6 warmup must pick K=4 for cores=" +
                std::to_string(cores));

    const std::array<SpecSlotQuery, 2> q2{{
        SpecSlotQuery{0U, 7U, 1024U, 0.0F},
        SpecSlotQuery{1U, 7U, 1024U, 0.0F},
    }};
    const auto d2 = ctrl35.select_batch_depths(q2);
    const U32 expect_b2 = (cores >= 64U) ? 7U : ((cores >= 28U) ? 5U : 3U);
    require(d2[0].k == expect_b2 && d2[1].k == expect_b2,
            "Qwen4-35B B=2 cap mismatch for cores=" + std::to_string(cores));

    if (cores >= 28U) {
      const std::array<SpecSlotQuery, 3> q3{{
          SpecSlotQuery{0U, 7U, 1024U, 0.0F},
          SpecSlotQuery{1U, 7U, 1024U, 0.0F},
          SpecSlotQuery{2U, 7U, 1024U, 0.0F},
      }};
      const auto d3 = ctrl35.select_batch_depths(q3);
      const U32 expect_b3 = (cores >= 64U) ? 7U : 4U;
      require(d3[0].k == expect_b3,
              "Qwen4-35B B=3 cap mismatch for cores=" + std::to_string(cores));

      const std::array<SpecSlotQuery, 4> q4_lo{{
          SpecSlotQuery{0U, 7U, 4096U, 0.2F},
          SpecSlotQuery{1U, 7U, 4096U, 0.2F},
          SpecSlotQuery{2U, 7U, 4096U, 0.2F},
          SpecSlotQuery{3U, 7U, 4096U, 0.2F},
      }};
      const auto d4_lo = ctrl35.select_batch_depths(q4_lo);
      require(d4_lo[0].k == 4U,
              "Qwen4-35B B=4 low-T cap must be 4 for cores=" +
                  std::to_string(cores));
    }

    if (cores >= 64U) {
      std::array<SpecSlotQuery, 8> q8{};
      for (U32 i = 0U; i < 8U; ++i) {
        q8[i] = SpecSlotQuery{i, 7U, 1024U, 0.2F};
      }
      const auto d8 = ctrl35.select_batch_depths(q8);
      require(d8[0].k == 3U && d8[7].k == 3U,
              "Ultra B=8 cap must remain K=3");
    }

    // 2. Flash-Next B=1 dynamic_b1 unlocked on all Apple10 SKUs.
    SpecControllerConfig fn = q35;
    fn.hidden_size = 2560U;
    fn.num_layers = 48U;
    fn.full_attn_layers = 12U;
    fn.num_experts = 512U;
    fn.experts_per_token = 10U;
    AdaptiveSpecController ctrl_fn(fn);
    const auto d_fn = ctrl_fn.select_batch_depths(q1_hi);
    require(d_fn[0].k == AdaptiveSpecController::kFlashNextHighTempWarmK,
            "Flash-Next dynamic_b1 T=0.6 warmup must activate for cores=" +
                std::to_string(cores));

    // 3. Qwen3.8-27B B=1 dynamic K in {7, 11, 15} unlocked on all Apple10 SKUs.
    SpecControllerConfig q27;
    q27.mode = SpecSearchMode::Auto;
    q27.max_draft_tokens = 15U;
    q27.max_slots = 4U;
    q27.hidden_size = 5120U;
    q27.num_layers = 64U;
    q27.full_attn_layers = 16U;
    q27.num_experts = 0U;
    q27.experts_per_token = 0U;
    q27.warmup_rounds = 4U;
    q27.max_batch_verify_tokens = max_v;
    q27.gpu_cores = cores;
    q27.bandwidth_scale_vs_ultra = bw;
    q27.draft_is_dflash2 = true;
    AdaptiveSpecController ctrl27(q27);
    const std::array<SpecSlotQuery, 1> q27_lo{{SpecSlotQuery{0U, 15U, 1024U, 0.0F}}};
    const auto d27 = ctrl27.select_batch_depths(q27_lo);
    require(d27[0].k == 11U,
            "Qwen3.8-27B dynamic B=1 T=0 warmup must select K=11 for cores=" +
                std::to_string(cores));
  }
}

void test_verify_budget_multi_sku() {
  Qwen4VerifyBudget b80, b64, b40, b20;
  b80.configure_silicon(80U, 1.0, 1.0);
  b64.configure_silicon(64U, 890.0 / 967.9, 0.80);
  b40.configure_silicon(40U, 0.5117, 0.50);
  b20.configure_silicon(20U, 0.2558, 0.25);

  for (const U32 w : Qwen4VerifyBudget::kWidths) {
    const double c80 = b80.scaled_step_cost_ms(w, 8192U);
    const double c64 = b64.scaled_step_cost_ms(w, 8192U);
    const double c40 = b40.scaled_step_cost_ms(w, 8192U);
    const double c20 = b20.scaled_step_cost_ms(w, 8192U);
    require(c80 == Qwen4VerifyBudget::step_cost_ms(w, 8192U),
            "80c scaled_step_cost_ms must stay bit-exact");
    require(c20 > c40 && c40 > c64 && c64 > c80,
            "SKU step cost must be strictly monotonic");
  }
  const double slope80 =
      b80.scaled_step_cost_ms(16U, 8192U) / b80.scaled_step_cost_ms(8U, 8192U);
  const double slope64 =
      b64.scaled_step_cost_ms(16U, 8192U) / b64.scaled_step_cost_ms(8U, 8192U);
  require(slope64 > slope80, "64c cost(16)/cost(8) slope must exceed 80c");

  const double saved = b40.scaled_step_cost_ms(12U, 4096U);
  b40.reset();
  require(b40.scaled_step_cost_ms(12U, 4096U) == saved,
          "reset() must preserve silicon tuning");
}

} // namespace

int main() {
  try {
    test_silicon_tuning_defaults_and_calibrations();
    test_hc_grid_and_r6_guards();
    test_qsa_and_indexer_wave_exact_grids();
    test_gdn_stage2_multi_sku();
    test_spec_controller_multi_sku();
    test_verify_budget_multi_sku();
    std::cout << "[PASS] multi_sku_adaptation_tests\n";
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
