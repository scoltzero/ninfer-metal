#include "omlx_m5/artifact.h"
#include "omlx_m5/attention.h"
#include "omlx_m5/kv_accel.h"
#include "omlx_m5/metal.h"
#include "omlx_m5/qwen_forward.h"
#include "omlx_m5/target_verify_gpu.h"
#include "../kernels/spec_tree_shared.h"
#include "../src/forward_plan.h"
#include "../src/qwen4_index.h"
#include "../src/qwen4_verify_budget.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace omlx::m5;

namespace {

void require(bool cond, const char *msg) {
  if (!cond) {
    throw std::runtime_error(msg);
  }
}

struct ScopedEnv {
  std::string key;
  std::optional<std::string> prev;
  ScopedEnv(std::string k, const char *val) : key(std::move(k)) {
    if (const char *old = std::getenv(key.c_str())) {
      prev = std::string(old);
    }
    if (val != nullptr) {
      setenv(key.c_str(), val, 1);
    } else {
      unsetenv(key.c_str());
    }
  }
  ~ScopedEnv() {
    if (prev.has_value()) {
      setenv(key.c_str(), prev->c_str(), 1);
    } else {
      unsetenv(key.c_str());
    }
  }
};

std::uint16_t f32_to_bf16(float x) {
  const std::uint32_t u = std::bit_cast<std::uint32_t>(x);
  return static_cast<std::uint16_t>(u >> 16U);
}

void write_bf16_logits(MetalBuffer &buf, std::uint32_t rows,
                       std::uint32_t vocab,
                       const std::vector<float> &host_logits) {
  std::vector<std::uint16_t> bf16(std::size_t(rows) * vocab);
  for (std::size_t i = 0; i < bf16.size(); ++i) {
    bf16[i] = f32_to_bf16(host_logits[i]);
  }
  buf.write(std::as_bytes(std::span(bf16)));
}

std::vector<double> softmax_probs(std::span<const float> row_logits, float temp) {
  std::vector<double> out(row_logits.size(), 0.0);
  double m = -1e30;
  for (float v : row_logits) {
    m = std::max(m, double(v));
  }
  double z = 0.0;
  for (std::size_t i = 0; i < row_logits.size(); ++i) {
    out[i] = std::exp((double(row_logits[i]) - m) / double(temp));
    z += out[i];
  }
  for (double &p : out) {
    p /= z;
  }
  return out;
}

void test_qwen4_verify_budget() {
  Qwen4VerifyBudget b1;
  Qwen4VerifyBudget b2;
  b1.reset();
  b2.reset();

  // Cold AUTO default must choose 8U and never 16U.
  require(b1.choose_width(true, 1024U, 16U) == 8U &&
              b1.choose_width(false, 1024U, 16U) == 8U,
          "Cold AUTO default must choose W=8");

  // Build synthetic 16-row tree with mix of accepted + rejected nodes.
  std::array<SpecTreeRow, 16> rows{};
  std::array<Qwen4TreeNodeObs, 16> obs{};
  rows[0] = SpecTreeRow{1U, 0U, 0U};
  obs[0] = Qwen4TreeNodeObs{1.0F, 1.0F, 1.0F, 0x80000000U};
  for (std::uint32_t r = 1U; r < 16U; ++r) {
    const std::uint32_t p = (r == 1U) ? 0U : ((r <= 8U) ? (r - 1U) : (r - 8U));
    const std::uint32_t d = rows[p].depth + 1U;
    rows[r] = SpecTreeRow{rows[p].anc_mask | (1U << r),
                          static_cast<std::uint16_t>(p),
                          static_cast<std::uint16_t>(d)};
    const float q = 0.85F - 0.04F * float(r);
    const float est = (d > 7U) ? 0.55F : q;
    obs[r] = Qwen4TreeNodeObs{q, est, 0.5F, (d & 0x1FU) | 0x80000000U};
  }
  const std::array<std::uint32_t, 5> apath{0U, 1U, 2U, 3U, 4U};

  for (int i = 0; i < 96; ++i) {
    b1.observe_round(false, 12U, rows, obs, apath);
    b2.observe_round(false, 12U, rows, obs, apath);
  }
  const std::uint32_t w_med = b1.choose_width(false, 8192U, 16U);
  require(w_med != 16U,
          "Moderate-acceptance AUTO width must stay below W=16");
  require(w_med == b2.choose_width(false, 8192U, 16U),
          "Qwen4VerifyBudget width choice not deterministic across instances");
  const auto &st = b1.state_for(false);
  const auto &st2 = b2.state_for(false);
  require(st.ewma_init && st.slope == st2.slope &&
              st.intercepts == st2.intercepts,
          "Qwen4VerifyBudget calibration state not deterministic");
  for (std::size_t i = 1; i < 5; ++i) {
    require(st.ewma_al[i] + 1e-9 >= st.ewma_al[i - 1],
            "Qwen4VerifyBudget counterfactual E[AL(W)] must be non-decreasing");
  }
  require(std::isfinite(st.slope) && st.slope > 0.0,
          "Qwen4VerifyBudget refit slope must stay positive & finite");

  // High-acceptance sequence must reach {12, 16}.
  Qwen4VerifyBudget b_hi;
  b_hi.reset();
  std::array<Qwen4TreeNodeObs, 16> hi_obs = obs;
  for (std::uint32_t r = 1U; r < 16U; ++r) {
    hi_obs[r].q_prob = 0.92F;
    hi_obs[r].estimate = 0.92F;
    hi_obs[r].cap = 0.95F;
  }
  const std::array<std::uint32_t, 8> hi_path{0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U};
  for (int i = 0; i < 40; ++i) {
    b_hi.observe_round(true, 12U, rows, hi_obs, hi_path);
  }
  const std::uint32_t w_hi = b_hi.choose_width(true, 1024U, 16U);
  require(w_hi >= 12U && w_hi <= 16U,
          "High-acceptance AUTO width must reach {12, 16}");

  // Deterministic copy-streak fast-path: T<=0.25 with strong suffix hit picks W=16;
  // T=0.6 does not force W=16 via copy-streak fast-path when cold.
  require(b1.choose_width(true, 4096U, 16U, 12U, 12U, 0.0F) == 16U,
          "Greedy copy-streak fast-path must pick W=16");
  require(b1.choose_width(false, 4096U, 16U, 12U, 12U, 0.6F) != 16U,
          "T=0.6 must not force W=16 on copy-streak fast-path");

  // Moderate-hard T=0.6 sequence where E[AL(8)]/E[AL(6)] < 11.05/10.07 must pick W=6.
  Qwen4VerifyBudget b_w6;
  b_w6.reset();
  std::array<Qwen4TreeNodeObs, 16> w6_obs = obs;
  for (std::uint32_t r = 1U; r < 16U; ++r) {
    float p = 0.01F;
    if (r == 1U) p = 0.85F;
    else if (r == 2U) p = 0.72F;
    else if (r == 3U) p = 0.62F;
    else if (r == 4U) p = 0.55F;
    else if (r == 5U) p = 0.45F;
    else if (r <= 7U) p = 0.03F;
    w6_obs[r].q_prob = p;
    w6_obs[r].estimate = p;
    w6_obs[r].cap = p;
  }
  const std::array<std::uint32_t, 5> w6_path{0U, 1U, 2U, 3U, 4U};
  for (int i = 0; i < 16; ++i) {
    b_w6.observe_round(false, 8U, rows, w6_obs, w6_path);
  }
  require(b_w6.choose_width(false, 8192U, 16U) == 6U,
          "Moderate-hard T=0.6 sequence must cleanly select W=6");

  // Very low-acceptance sequence must step down to 4U or 6U.
  Qwen4VerifyBudget b_lo;
  b_lo.reset();
  std::array<Qwen4TreeNodeObs, 16> lo_obs = obs;
  for (std::uint32_t r = 1U; r < 16U; ++r) {
    lo_obs[r].q_prob = 0.05F;
    lo_obs[r].estimate = 0.05F;
    lo_obs[r].cap = 0.25F;
  }
  const std::array<std::uint32_t, 1> lo_path{0U};
  for (int i = 0; i < 40; ++i) {
    b_lo.observe_round(false, 8U, rows, lo_obs, lo_path);
  }
  const std::uint32_t w_lo = b_lo.choose_width(false, 8192U, 16U);
  require(w_lo == 4U || w_lo == 6U,
          "Low-acceptance AUTO width must step down to 4 or 6");

  // max_w clamp & OMLX_M5_Q4_TREE_FIXED_W override.
  require(b1.choose_width(false, 8192U, 6U) <= 6U &&
              b1.choose_width(false, 8192U, 4U) == 4U,
          "Qwen4VerifyBudget max_w clamp violated");
  ::setenv("OMLX_M5_Q4_TREE_FIXED_W", "16", 1);
  Qwen4VerifyBudget b_fix;
  require(b_fix.choose_width(false, 8192U, 16U) == 16U &&
              b_fix.choose_width(false, 8192U, 12U) == 12U,
          "OMLX_M5_Q4_TREE_FIXED_W=16 override failed");
  ::unsetenv("OMLX_M5_Q4_TREE_FIXED_W");

  require(Qwen4VerifyBudget::suffix_prior_weight(false, 0.6F, 4U) == 0.0F,
          "T=0.6 order=4 suffix prior must be gated to 0");
  require(Qwen4VerifyBudget::suffix_prior_weight(false, 0.6F, 12U) > 0.0F &&
              Qwen4VerifyBudget::suffix_prior_weight(true, 0.0F, 12U) >= 0.6F,
          "High-order suffix prior weight must activate cleanly");

  // Multi-SKU scaled_step_cost_ms: 80c bit-exact; 64c steeper W=16/W=8 ratio; reset preserves silicon config.
  Qwen4VerifyBudget b80, b64, b40, b20;
  b80.configure_silicon(80U, 1.0, 1.0);
  b64.configure_silicon(64U, 890.0 / 967.9, 0.80);
  b40.configure_silicon(40U, 0.5117, 0.50);
  b20.configure_silicon(20U, 0.2558, 0.25);
  for (const std::uint32_t w : Qwen4VerifyBudget::kWidths) {
    const double c80 = b80.scaled_step_cost_ms(w, 8192U);
    const double c64 = b64.scaled_step_cost_ms(w, 8192U);
    const double c40 = b40.scaled_step_cost_ms(w, 8192U);
    const double c20 = b20.scaled_step_cost_ms(w, 8192U);
    require(c80 == Qwen4VerifyBudget::step_cost_ms(w, 8192U),
            "80c scaled_step_cost_ms must be bit-identical to static table");
    require(c20 > c40 && c40 > c64 && c64 > c80,
            "scaled_step_cost_ms must increase monotonically down the SKU ladder");
  }
  const double r80 = b80.scaled_step_cost_ms(16U, 8192U) /
                     b80.scaled_step_cost_ms(8U, 8192U);
  const double r64 = b64.scaled_step_cost_ms(16U, 8192U) /
                     b64.scaled_step_cost_ms(8U, 8192U);
  require(r64 > r80,
          "64c W=16/W=8 cost slope must be steeper than 80c");
  const double c64_before_reset = b64.scaled_step_cost_ms(12U, 8192U);
  b64.reset();
  require(b64.scaled_step_cost_ms(12U, 8192U) == c64_before_reset,
          "Qwen4VerifyBudget::reset() must preserve silicon configuration");
  std::cout << "[PASS] test_qwen4_verify_budget\n";
}

void test_q4_build_hybrid_tree16(const std::filesystem::path &libs) {
  auto ctx = MetalContext::create();
  constexpr std::uint32_t kVocab = 1024U;
  constexpr std::uint32_t kTopK = 16U;

  MetalBuffer sel_ids = ctx.make_buffer(16ULL * kTopK * 4ULL);
  MetalBuffer sel_scores = ctx.make_buffer(16ULL * kTopK * 4ULL);
  MetalBuffer edge_energies = ctx.make_buffer(15ULL * 16ULL * 16ULL * 4ULL);
  MetalBuffer suf_tokens = ctx.make_buffer(16ULL * 4ULL);
  MetalBuffer suf_scores = ctx.make_buffer(64ULL * 4ULL);
  MetalBuffer tree_tokens = ctx.make_buffer(16ULL * 4ULL);
  MetalBuffer tree_rows = ctx.make_buffer(16ULL * sizeof(SpecTreeRow));
  MetalBuffer tree_meta = ctx.make_buffer(16ULL * 4ULL);
  MetalBuffer tree_obs = ctx.make_buffer(16ULL * sizeof(Qwen4TreeNodeObs));
  MetalBuffer verify_rows = ctx.make_buffer(16ULL * sizeof(PositionSamplingRow));
  MetalBuffer cand_ids = ctx.make_buffer(320ULL * 4ULL);
  MetalBuffer cand_q = ctx.make_buffer(320ULL * 4ULL);

  std::vector<std::uint32_t> h_sids(16U * kTopK, 0xFFFFFFFFU);
  std::vector<float> h_ssc(16U * kTopK, -10.0F);
  std::vector<float> h_edges(15U * 16U * 16U, -10.0F);
  for (std::uint32_t d = 0; d < 16U; ++d) {
    for (std::uint32_t k = 0; k < kTopK; ++k) {
      h_sids[d * kTopK + k] = 100U + d * 20U + k;
      // Deliberately prefer k=0 in unconditional selector_scores.
      h_ssc[d * kTopK + k] = (k == 0U) ? 8.0F : (2.0F - 0.1F * float(k));
    }
  }
  // At d=1 (child of depth=1 node, prev_idx=0): edge_energies strongly prefers k=1 (tok 141)
  // over unconditional k=0 (tok 140), proving tg_sel_idx[same] is preserved!
  for (std::uint32_t d = 0; d < 15U; ++d) {
    for (std::uint32_t p_idx = 0; p_idx < 16U; ++p_idx) {
      for (std::uint32_t k = 0; k < kTopK; ++k) {
        float e = (k == 0U) ? 5.0F : (2.0F - 0.1F * float(k));
        if (d == 1U && p_idx == 0U) {
          e = (k == 1U) ? 9.0F : ((k == 0U) ? 1.0F : -4.0F);
        }
        h_edges[(d * 16U + p_idx) * 16U + k] = e;
      }
    }
  }
  std::array<std::uint32_t, 16> h_suf{};
  h_suf.fill(0xFFFFFFFFU);
  for (std::uint32_t d = 0; d < 7U; ++d) {
    // Suffix root = 120 (matches sel_ids[1*16+0], index 0 at depth 1),
    // with depth=2 edge_energies preferring tok 141.
    h_suf[d] = (d == 0U) ? 120U : (900U + d);
  }
  std::array<float, 64> h_suf_rates{};
  h_suf_rates.fill(0.0F);
  Qwen4VerifyBudget budget;

  sel_ids.write(std::as_bytes(std::span(h_sids)));
  sel_scores.write(std::as_bytes(std::span(h_ssc)));
  edge_energies.write(std::as_bytes(std::span(h_edges)));
  suf_tokens.write(std::as_bytes(std::span(h_suf)));
  suf_scores.write(std::as_bytes(std::span(h_suf_rates)));

  Qwen4HybridTreeBuildParams bp{};
  bp.temp = 0.0F;
  bp.top_p = 1.0F;
  bp.sample_top_k = 1U;
  bp.selector_top_k = kTopK;
  bp.greedy = 1U;
  bp.step_index = 1U;
  bp.tree_width = 16U;
  bp.max_depth = 8U;
  bp.max_rows = 16U;
  bp.draft_vocab_size = kVocab;
  bp.suffix_len = 7U;
  bp.anchor = 42U;
  bp.suffix_match_order = 32U;
  budget.fill_build_params(true, bp);
  bp.suffix_prior_weight = 0.75F;
  bp.suffix_prior_cap = 0.85F;
  bp.max_tree_depth = 7U;

  using namespace omlx::m5::detail::forward;
  Encoder enc(ctx, libs, 16U, "test.q4_build_hybrid_tree16");
  auto &bt = enc.emit(
      "dflash_forward", "omlx_m5_q4_build_hybrid_tree16",
      {.width = 32ULL, .height = 1ULL}, {.width = 32ULL},
      {Ref{&sel_ids, 0ULL, sel_ids.size()},
       Ref{&sel_scores, 0ULL, sel_scores.size()},
       Ref{&edge_energies, 0ULL, edge_energies.size()},
       Ref{&suf_tokens, 0ULL, suf_tokens.size()},
       Ref{&suf_scores, 0ULL, suf_scores.size()},
       Ref{&tree_tokens, 0ULL, tree_tokens.size()},
       Ref{&tree_rows, 0ULL, tree_rows.size()},
       Ref{&tree_meta, 0ULL, tree_meta.size()},
       Ref{&tree_obs, 0ULL, tree_obs.size()},
       Ref{&verify_rows, 0ULL, verify_rows.size()},
       Ref{&cand_ids, 0ULL, cand_ids.size()},
       Ref{&cand_q, 0ULL, cand_q.size()}});
  const auto bp_raw = std::as_bytes(std::span(&bp, 1));
  enc.dynamic(bt, 12U, std::vector<std::byte>(bp_raw.begin(), bp_raw.end()));
  auto prof = enc.finish(true);
  require(prof.icb.has_value(), "tree build ICB compilation failed");

  for (int i = 0; i < 4; ++i) {
    (void)ctx.replay_icb(*prof.icb);
  }
  double min_gpu_ms = 1e9;
  for (int i = 0; i < 16; ++i) {
    auto sub = ctx.replay_icb(*prof.icb);
    if (sub.timing.gpu_ms > 0.0) {
      min_gpu_ms = std::min(min_gpu_ms, sub.timing.gpu_ms);
    }
  }

  std::array<std::uint32_t, 16> out_tok{};
  std::array<SpecTreeRow, 16> out_rows{};
  std::array<Qwen4TreeNodeObs, 16> out_obs{};
  {
    auto tv = tree_tokens.view(0, out_tok.size() * sizeof(std::uint32_t));
    auto rv = tree_rows.view(0, out_rows.size() * sizeof(SpecTreeRow));
    auto ov = tree_obs.view(0, out_obs.size() * sizeof(Qwen4TreeNodeObs));
    std::memcpy(out_tok.data(), tv.data(), tv.size());
    std::memcpy(out_rows.data(), rv.data(), rv.size());
    std::memcpy(out_obs.data(), ov.data(), ov.size());
  }
  bool saw_edge_child_141 = false;
  std::uint32_t max_d = 0U;
  for (std::uint32_t r = 1; r < 16U; ++r) {
    require((out_obs[r].pos_and_flags & 0x80000000U) != 0U,
            "tree row should be valid under 15-deep suffix + draft");
    max_d = std::max<std::uint32_t>(max_d, out_rows[r].depth);
    if (out_rows[r].parent == 1U && out_tok[r] == 141U) {
      saw_edge_child_141 = true;
    }
  }
  require(out_tok[1] == 120U, "row 1 should be joined suffix+draft root 120");
  require(saw_edge_child_141,
          "depth=2 child of row 1 must use edge_energies (tok=141), proving tg_sel_idx preserved");
  require(max_d >= 3U && max_d <= 7U,
          "hybrid tree depth must stay within DFlash2 horizon [3, 7]");

  const char *sh_val = std::getenv("MTL_SHADER_VALIDATION");
  const bool val_on = (sh_val != nullptr && std::string_view(sh_val) == "1");
  std::cout << "[PASS] test_q4_build_hybrid_tree16 min_gpu_us="
            << (min_gpu_ms * 1000.0) << " max_d=" << max_d << "\n";
  if (!val_on && min_gpu_ms < 1e8) {
    require(min_gpu_ms * 1000.0 < 250.0,
            "omlx_m5_q4_build_hybrid_tree16 exceeded 250 us regression budget");
  }
}

void test_tree_option_a_sampling(const std::filesystem::path &libs) {
  auto ctx = MetalContext::create();
  struct CaseCfg {
    std::uint32_t vocab;
    std::uint32_t top_k;
    bool expect_cpu_fallback;
    const char *label;
  };
  const std::array<CaseCfg, 2> cases{{
      {128U, 128U, false, "gpu_option_a"},
      {512U, 0U, true, "cpu_fallback_option_a"},
  }};

  for (const auto &cs : cases) {
    MetalBuffer logits_buf = ctx.make_buffer(16ULL * cs.vocab * 2ULL);
    MetalBuffer tree_tokens = ctx.make_buffer(16ULL * 4ULL);
    MetalBuffer tree_rows = ctx.make_buffer(16ULL * sizeof(SpecTreeRow));
    MetalBuffer tree_obs = ctx.make_buffer(16ULL * sizeof(Qwen4TreeNodeObs));
    MetalBuffer cand_ids = ctx.make_buffer(320ULL * 4ULL);
    MetalBuffer cand_q = ctx.make_buffer(320ULL * 4ULL);
    MetalBuffer accepted_slots = ctx.make_buffer(128ULL);

    logits_buf.zero();
    tree_tokens.zero();
    tree_rows.zero();
    tree_obs.zero();
    cand_ids.zero();
    cand_q.zero();
    accepted_slots.zero();

    TargetGpuVerifier vf(ctx, logits_buf, cs.vocab, libs,
                         SamplingContract::PositionCoupledV1);
    vf.bind_q4_tree_inputs(&tree_tokens, &tree_rows, &tree_obs, &cand_ids,
                           &cand_q, &accepted_slots);
    require(vf.can_enqueue_q4_tree_select(true),
            "can_enqueue_q4_tree_select failed");

    // 4-node tree: root=0, 2 children sampled without replacement from
    // normalized candidate distribution q over {0, 1, 2, 4}, grandchild 3 under child 1.
    std::array<std::uint32_t, 16> ttok{};
    ttok[0] = 0U;
    ttok[3] = 3U;
    std::array<SpecTreeRow, 16> trows{};
    trows[0] = SpecTreeRow{1U, 0U, 0U};
    trows[1] = SpecTreeRow{(1U << 0) | (1U << 1), 0U, 1U};
    trows[2] = SpecTreeRow{(1U << 0) | (1U << 2), 0U, 1U};
    trows[3] = SpecTreeRow{(1U << 0) | (1U << 1) | (1U << 3), 1U, 2U};
    std::array<Qwen4TreeNodeObs, 16> tobs{};
    tobs[0] = Qwen4TreeNodeObs{1.0F, 1.0F, 1.0F, 0x80000000U};
    tobs[3] = Qwen4TreeNodeObs{1.0F, 1.0F, 0.0F, 2U | (0U << 16) | 0x80000000U};

    std::array<std::uint32_t, 320> cids{};
    cids.fill(0xFFFFFFFFU);
    std::array<float, 320> cq{};
    const std::array<std::uint32_t, 4> root_cids{0U, 1U, 2U, 4U};
    const std::array<float, 4> root_cq{0.15F, 0.45F, 0.30F, 0.10F};
    for (std::uint32_t j = 0U; j < 4U; ++j) {
      cids[0 * 20 + j] = root_cids[j];
      cq[0 * 20 + j] = root_cq[j];
    }
    cids[1 * 20 + 0] = 3U;
    cq[1 * 20 + 0] = 1.0F;

    tree_rows.write(std::as_bytes(std::span(trows)));
    cand_ids.write(std::as_bytes(std::span(cids)));
    cand_q.write(std::as_bytes(std::span(cq)));

    // Craft exact BF16 target logits across rows 0..3.
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> ud(-1.5F, 1.5F);
    std::vector<float> host_logits(16ULL * cs.vocab, -12.0F);
    for (std::uint32_t r = 0; r < 4U; ++r) {
      for (std::uint32_t v = 0; v < 8U; ++v) {
        host_logits[std::size_t(r) * cs.vocab + v] =
            f32_to_bf16(ud(rng)) == 0U ? 0.1F : std::bit_cast<float>(std::uint32_t(f32_to_bf16(ud(rng))) << 16U);
      }
    }
    // Keep non-trivial probabilities on tokens 0..7 at root row 0.
    const std::array<float, 8> r0_l{0.4F, 1.2F, 0.8F, -0.2F, 0.5F, 0.1F, -0.4F, 0.3F};
    for (std::uint32_t v = 0; v < 8U; ++v) {
      host_logits[v] = r0_l[v];
    }
    write_bf16_logits(logits_buf, 16U, cs.vocab, host_logits);

    // Exact target PMF for root token output under BF16 rounded logits.
    std::vector<float> r0_bf16(cs.vocab);
    for (std::uint32_t v = 0; v < cs.vocab; ++v) {
      r0_bf16[v] = std::bit_cast<float>(std::uint32_t(f32_to_bf16(host_logits[v])) << 16U);
    }
    const auto target_p0 = softmax_probs(r0_bf16, 1.0F);

    const auto vf_hb = vf.tree_handoff_buffers();
    std::array<std::uint32_t, 4> tmeta{4U, 8U, 0U, 0U};
    vf_hb.tree_meta->write(std::as_bytes(std::span(tmeta)));

    // Pre-poison slot 0 / slot 1 sentinels to test write_slot isolation.
    std::array<std::uint32_t, 32> poison{};
    poison.fill(999U);
    accepted_slots.write(std::as_bytes(std::span(poison)));

    constexpr int kDraws = 2000;
    std::mt19937 draw_rng(2026);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<int> first_tok_counts(cs.vocab, 0);
    for (int s = 0; s < kDraws; ++s) {
      // Sample 2 distinct root children without replacement from root_cq.
      double r1 = u01(draw_rng);
      std::uint32_t c1 = 3U;
      double acc = 0.0;
      for (std::uint32_t j = 0U; j < 4U; ++j) {
        acc += root_cq[j];
        if (r1 < acc) {
          c1 = j;
          break;
        }
      }
      double rem_sum = 1.0 - double(root_cq[c1]);
      double r2 = u01(draw_rng) * rem_sum;
      std::uint32_t c2 = (c1 == 3U) ? 2U : 3U;
      acc = 0.0;
      for (std::uint32_t j = 0U; j < 4U; ++j) {
        if (j == c1)
          continue;
        acc += double(root_cq[j]);
        if (r2 < acc) {
          c2 = j;
          break;
        }
      }
      ttok[1] = root_cids[c1];
      ttok[2] = root_cids[c2];
      tobs[1] = Qwen4TreeNodeObs{root_cq[c1], root_cq[c1], 1.0F - root_cq[c1],
                                 1U | (c1 << 16U) | (0U << 21U) | 0x80000000U};
      const float q2_cond = float(double(root_cq[c2]) / rem_sum);
      tobs[2] = Qwen4TreeNodeObs{
          q2_cond, q2_cond, std::max(0.0F, 1.0F - root_cq[c1] - root_cq[c2]),
          1U | (c2 << 16U) | (1U << 21U) | 0x80000000U};
      tree_tokens.write(std::as_bytes(std::span(ttok)));
      tree_obs.write(std::as_bytes(std::span(tobs)));

      std::array<PositionSamplingRow, 16> srows{};
      for (std::uint32_t r = 0; r < 4U; ++r) {
        srows[r].seed = 10000ULL + std::uint64_t(s) * 131ULL;
        srows[r].position = 100ULL + trows[r].depth;
        srows[r].purpose = 0x5134545245453136ULL;
        srows[r].top_k = cs.top_k;
        srows[r].temperature = 1.0F;
        srows[r].top_p = 1.0F;
        srows[r].valid = 1U;
        srows[r].min_p = 0.0F;
        srows[r].reserved = 1U;
      }
      vf_hb.sample_rows->write(std::as_bytes(std::span(srows)));
      const std::uint32_t wslot = std::uint32_t(s & 1);
      auto prep = vf.prepare_select_tree_q4(4U, 4U, wslot, true);
      auto dec = vf.finish_prepared_select_tree_q4(std::move(prep), false);
      require(dec.compact_cpu_fallback == cs.expect_cpu_fallback,
              cs.label);
      require(!dec.verification.licensed_outputs.empty() &&
                  dec.accepted_path.size() == dec.verification.licensed_outputs.size() &&
                  dec.accepted_path[0] == 0U,
              "invalid Option A output shape");
      const std::int32_t tok0 = dec.verification.licensed_outputs[0];
      require(tok0 >= 0 && std::uint32_t(tok0) < cs.vocab, "out-of-range token");
      ++first_tok_counts[std::size_t(tok0)];

      // Repeat same seed on first few draws to check 0-bit determinism.
      if (s < 8) {
        auto prep2 = vf.prepare_select_tree_q4(4U, 4U, wslot, true);
        auto dec2 = vf.finish_prepared_select_tree_q4(std::move(prep2), false);
        require(dec2.verification.licensed_outputs ==
                        dec.verification.licensed_outputs &&
                    dec2.accepted_path == dec.accepted_path,
                "Tree Option A fixed-seed non-determinism");
      }
    }
    double tvd = 0.0;
    for (std::uint32_t v = 0; v < cs.vocab; ++v) {
      const double emp = double(first_tok_counts[v]) / double(kDraws);
      tvd += std::abs(emp - target_p0[v]);
    }
    tvd *= 0.5;
    std::cout << "[INFO] " << cs.label << " TVD=" << tvd << "\n";
    require(tvd < 0.045, "Tree Option A empirical distribution diverged from target PMF");

    // Verify lossless suffix-only bonus continuation + draw_ord precedence.
    // Put suffix-only child at row 1 (cand_idx=31, draw_ord=7, tok=6) and draft
    // draws at row 2 (draw_ord=1, tok=4) and row 3 (draw_ord=0, tok=1).
    ttok.fill(0U);
    ttok[1] = 6U;
    ttok[2] = 4U;
    ttok[3] = 1U;
    ttok[4] = 5U;
    trows[0] = SpecTreeRow{1U, 0U, 0U};
    trows[1] = SpecTreeRow{(1U << 0) | (1U << 1), 0U, 1U};
    trows[2] = SpecTreeRow{(1U << 0) | (1U << 2), 0U, 1U};
    trows[3] = SpecTreeRow{(1U << 0) | (1U << 3), 0U, 1U};
    trows[4] = SpecTreeRow{(1U << 0) | (1U << 1) | (1U << 4), 1U, 2U};
    tobs[0] = Qwen4TreeNodeObs{1.0F, 1.0F, 1.0F, 0x80000000U};
    tobs[1] = Qwen4TreeNodeObs{-1.0F, 0.9F, 1.0F,
                               1U | (31U << 16U) | (7U << 21U) | 0xE0000000U};
    tobs[2] = Qwen4TreeNodeObs{root_cq[3], root_cq[3], 1.0F,
                               1U | (3U << 16U) | (1U << 21U) | 0x80000000U};
    tobs[3] = Qwen4TreeNodeObs{root_cq[1], root_cq[1], 1.0F,
                               1U | (1U << 16U) | (0U << 21U) | 0x80000000U};
    tobs[4] = Qwen4TreeNodeObs{-1.0F, 0.9F, 1.0F,
                               2U | (31U << 16U) | (7U << 21U) | 0xE0000000U};
    tree_tokens.write(std::as_bytes(std::span(ttok)));
    tree_rows.write(std::as_bytes(std::span(trows)));
    tree_obs.write(std::as_bytes(std::span(tobs)));
    tmeta = {5U, 8U, 0U, 0U};
    vf_hb.tree_meta->write(std::as_bytes(std::span(tmeta)));
    bool saw_chain_bonus_walk = false;
    for (int s = 0; s < 128; ++s) {
      std::array<PositionSamplingRow, 16> srows{};
      for (std::uint32_t r = 0; r < 5U; ++r) {
        srows[r].seed = 50000ULL + std::uint64_t(s) * 97ULL;
        srows[r].position = 200ULL + trows[r].depth;
        srows[r].purpose = 0x5134545245453136ULL;
        srows[r].top_k = cs.top_k;
        srows[r].temperature = 1.0F;
        srows[r].top_p = 1.0F;
        srows[r].valid = 1U;
        srows[r].min_p = 0.0F;
        srows[r].reserved = 1U;
      }
      vf_hb.sample_rows->write(std::as_bytes(std::span(srows)));
      auto prep = vf.prepare_select_tree_q4(6U, 6U, 0U, true);
      auto dec = vf.finish_prepared_select_tree_q4(std::move(prep), false);
      if (dec.accepted_path.size() >= 2U && dec.accepted_path[1] == 1U) {
        require(dec.verification.licensed_outputs[0] == 6,
                "suffix-only bonus walk must emit matching bonus token");
        saw_chain_bonus_walk = true;
      }
    }
    require(saw_chain_bonus_walk,
            "suffix-only bonus walk was never triggered across 128 draws");
  }
  std::cout << "[PASS] test_tree_option_a_sampling\n";
}

void test_qwen4_tree_forward_and_deferred_gdn(const std::filesystem::path &dir,
                                              const std::filesystem::path &libs,
                                              const char *kv_dtype,
                                              float tol) {
  ScopedEnv enable_fixture("OMLX_M5_ENABLE_Q4_TREE_FIXTURE_TEST", "1");
  ScopedEnv unset_disable("OMLX_M5_DISABLE_Q4_S10_SPEC_TREE", nullptr);

  auto ctx = MetalContext::create();
  auto artifact = ArtifactModel::open(dir / "model.miv", true);
  auto cfg = load_qwen_model_config(dir / "source/config.json");
  reconcile_qwen_config_with_artifact(cfg, artifact);
  auto catalog = build_qwen_layer_catalog(artifact, cfg, 256);
  auto plan =
      plan_model_materialization(artifact, ctx, {.ple_residency = "resident"});
  auto weights = materialize_model(artifact, std::move(plan), ctx);

  QwenForward tree_fwd(ctx, weights, catalog, cfg, 256, libs, {},
                       /*inspect_routes=*/false, /*speculative=*/true, std::nullopt,
                       /*enable_attention_split=*/true, /*enable_batch=*/false,
                       std::nullopt, LinearNumericPolicy::Legacy,
                       SamplingContract::PositionCoupledV1,
                       AttentionNumericPolicy::RowExactV1, false, kv_dtype);
  QwenForward ref_fwd(ctx, weights, catalog, cfg, 256, libs, {},
                      /*inspect_routes=*/false, /*speculative=*/false, std::nullopt,
                      /*enable_attention_split=*/true, /*enable_batch=*/false,
                      std::nullopt, LinearNumericPolicy::Legacy,
                      SamplingContract::PositionCoupledV1,
                      AttentionNumericPolicy::RowExactV1, false, kv_dtype);

  require(tree_fwd.supports_tree_verify() && tree_fwd.supports_q4_deferred_tree(),
          "QwenForward should report supports_q4_deferred_tree() == true");

  const GpuSamplingOptions greedy_samp{
      .temperature = 0.0F,
      .top_k = 1U,
      .top_p = 1.0F,
      .contract = SamplingContract::PositionCoupledV1,
  };
  // Prefill 24 tokens (beyond indexer_budget=16 so QSA top-k & PLE conv fire).
  std::vector<std::uint32_t> prompt(24);
  for (std::size_t i = 0; i < prompt.size(); ++i) {
    prompt[i] = std::uint32_t((i * 7U + 5U) % 120U) + 1U;
  }
  (void)tree_fwd.run(prompt, greedy_samp);
  (void)ref_fwd.run(prompt, greedy_samp);
  const std::uint32_t vocab = tree_fwd.vocabulary_size();
  const auto q_hb = tree_fwd.tree_handoff_buffers();

  auto check_logits_close = [&](const std::vector<float> &a,
                                const std::vector<float> &b,
                                const char *label) {
    require(a.size() == b.size(), "logit size mismatch");
    float max_diff = 0.0F;
    for (std::size_t i = 0; i < a.size(); ++i) {
      max_diff = std::max(max_diff, std::abs(a[i] - b[i]));
    }
    if (max_diff > tol) {
      std::cerr << "[FAIL] " << label << " kv=" << kv_dtype
                << " max_diff=" << max_diff << " > tol=" << tol << "\n";
      throw std::runtime_error(label);
    }
  };

  auto verify_tree_round =
      [&](std::uint32_t width,
          const std::array<std::uint32_t, 16> &tokens,
          const std::array<SpecTreeRow, 16> &trows,
          const std::vector<std::uint32_t> &accepted_path,
          bool do_abort_after_prepare, bool defer_commit) {
        q_hb.tokens->write(std::as_bytes(std::span(tokens)));
        q_hb.tree_rows->write(std::as_bytes(std::span(trows)));

        std::uint32_t cap = 0U;
        auto *icb =
            tree_fwd.prepare_tree_verify_gpu_tokens(greedy_samp, &cap, width);
        require(icb != nullptr && cap == width, "verify width mismatch");
        if (do_abort_after_prepare) {
          tree_fwd.abort_verify();
          return;
        }
        auto sub = ctx.replay_icb(*icb);
        (void)tree_fwd.finish_prepared_verify(width, std::move(sub));

        const auto tree_logits = tree_fwd.read_logits(width);
        // Check EVERY row in 0..width-1 against sequential ref_fwd along its ancestor path!
        auto ref_ckpt = ref_fwd.checkpoint();
        for (std::uint32_t row = 0; row < width; ++row) {
          std::vector<std::uint32_t> chain;
          std::uint32_t cur = row;
          while (true) {
            chain.push_back(tokens[cur]);
            if (cur == 0U)
              break;
            cur = trows[cur].parent;
          }
          std::reverse(chain.begin(), chain.end());
          ref_fwd.restore(ref_ckpt);
          const auto all_seq_logits = ref_fwd.run(chain, greedy_samp, true).logits;
          const std::ptrdiff_t seq_off =
              std::ptrdiff_t(chain.size() - 1U) * std::ptrdiff_t(vocab);
          std::vector<float> seq_logits(
              all_seq_logits.begin() + seq_off,
              all_seq_logits.begin() + seq_off + std::ptrdiff_t(vocab));
          std::vector<float> row_logits(
              tree_logits.begin() + std::ptrdiff_t(row) * vocab,
              tree_logits.begin() + std::ptrdiff_t(row + 1U) * vocab);
          check_logits_close(row_logits, seq_logits,
                             "tree row logits vs sequential execute()");
        }
        ref_fwd.restore(ref_ckpt);
        ref_fwd.release(ref_ckpt);

        const std::uint32_t count = std::uint32_t(accepted_path.size());
        const std::uint32_t wslot = tree_fwd.current_tree_write_slot();
        std::array<std::uint32_t, 16> ap_pad{};
        for (std::uint32_t i = 0U; i < count; ++i) {
          ap_pad[i] = accepted_path[i];
        }
        q_hb.accepted_path->write(std::as_bytes(std::span(ap_pad)),
                                  std::uint64_t(wslot) * 16ULL * 4ULL);
        auto *c_icb = tree_fwd.prepare_commit_tree_prefix(count, defer_commit);
        if (c_icb != nullptr) {
          (void)ctx.replay_icb(*c_icb);
        }
        (void)tree_fwd.finish_commit_tree_prefix(count, c_icb != nullptr,
                                                 defer_commit);
        require(tree_fwd.current_tree_write_slot() == (wslot ^ 1U),
                "ping-pong write slot did not alternate");

        std::vector<std::uint32_t> committed_toks;
        for (std::uint32_t idx : accepted_path) {
          committed_toks.push_back(tokens[idx]);
        }
        (void)ref_fwd.run(committed_toks, greedy_samp);
      };

  // Round 1 (W=8, slot 0): branching tree, accept alternative branch [0, 4, 5].
  std::array<std::uint32_t, 16> tok1{11, 12, 13, 14, 21, 22, 23, 24};
  std::array<SpecTreeRow, 16> tr1{};
  tr1[0] = SpecTreeRow{1U, 0, 0};
  tr1[1] = SpecTreeRow{(1U << 0) | (1U << 1), 0, 1};
  tr1[2] = SpecTreeRow{(1U << 0) | (1U << 1) | (1U << 2), 1, 2};
  tr1[3] = SpecTreeRow{(1U << 0) | (1U << 1) | (1U << 2) | (1U << 3), 2, 3};
  tr1[4] = SpecTreeRow{(1U << 0) | (1U << 4), 0, 1};
  tr1[5] = SpecTreeRow{(1U << 0) | (1U << 4) | (1U << 5), 4, 2};
  tr1[6] = SpecTreeRow{(1U << 0) | (1U << 4) | (1U << 5) | (1U << 6), 5, 3};
  tr1[7] = SpecTreeRow{(1U << 0) | (1U << 4) | (1U << 7), 4, 2};
  verify_tree_round(8U, tok1, tr1, {0U, 4U, 5U}, false, /*defer=*/true);

  // Abort test while deferred GDN state from Round 1 is pending in slot 0!
  verify_tree_round(4U, tok1, tr1, {}, /*do_abort=*/true, /*defer=*/true);

  // Round 2 (W=12, slot 1): deferred fold from slot 0 happens inside prologue!
  std::array<std::uint32_t, 16> tok2{31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42};
  std::array<SpecTreeRow, 16> tr2{};
  tr2[0] = SpecTreeRow{1U, 0, 0};
  tr2[1] = SpecTreeRow{(1U << 0) | (1U << 1), 0, 1};
  tr2[2] = SpecTreeRow{(1U << 0) | (1U << 2), 0, 1};
  tr2[3] = SpecTreeRow{(1U << 0) | (1U << 1) | (1U << 3), 1, 2};
  tr2[4] = SpecTreeRow{(1U << 0) | (1U << 1) | (1U << 3) | (1U << 4), 3, 3};
  tr2[5] = SpecTreeRow{(1U << 0) | (1U << 2) | (1U << 5), 2, 2};
  tr2[6] = SpecTreeRow{(1U << 0) | (1U << 2) | (1U << 5) | (1U << 6), 5, 3};
  tr2[7] = SpecTreeRow{(1U << 0) | (1U << 7), 0, 1};
  tr2[8] = SpecTreeRow{(1U << 0) | (1U << 2) | (1U << 5) | (1U << 6) | (1U << 8), 6, 4};
  tr2[9] = SpecTreeRow{(1U << 0) | (1U << 2) | (1U << 5) | (1U << 9), 5, 3};
  tr2[10] = SpecTreeRow{(1U << 0) | (1U << 2) | (1U << 10), 2, 2};
  tr2[11] = SpecTreeRow{(1U << 0) | (1U << 1) | (1U << 11), 1, 2};
  verify_tree_round(12U, tok2, tr2, {0U, 2U, 5U, 9U}, false, /*defer=*/true);

  // Round 3 (W=4, back to slot 0): deferred fold from slot 1 + new write to slot 0.
  std::array<std::uint32_t, 16> tok3{51, 52, 53, 54};
  std::array<SpecTreeRow, 16> tr3{};
  tr3[0] = SpecTreeRow{1U, 0, 0};
  tr3[1] = SpecTreeRow{(1U << 0) | (1U << 1), 0, 1};
  tr3[2] = SpecTreeRow{(1U << 0) | (1U << 1) | (1U << 2), 1, 2};
  tr3[3] = SpecTreeRow{(1U << 0) | (1U << 3), 0, 1};
  verify_tree_round(4U, tok3, tr3, {0U, 1U}, false, /*defer=*/true);

  // Checkpoint must implicitly flush deferred GDN state; verify restore & execute parity.
  auto tree_ckpt = tree_fwd.checkpoint();
  const std::array<std::uint32_t, 1> probe{61U};
  const auto after_tree = tree_fwd.run(probe, greedy_samp, true).logits;
  const auto after_ref = ref_fwd.run(probe, greedy_samp, true).logits;
  check_logits_close(after_tree, after_ref,
                     "post-deferred-flush execute() vs sequential ref");

  tree_fwd.restore(tree_ckpt);
  const auto after_restore = tree_fwd.run(probe, greedy_samp, true).logits;
  require(after_restore == after_tree,
          "restore() after deferred GDN flush changed logits");
  tree_fwd.release(tree_ckpt);

  std::cout << "[PASS] test_qwen4_tree_forward_and_deferred_gdn kv=" << kv_dtype
            << "\n";
}

} // namespace

void test_q4_build_hybrid_tree16_r6_envelope(const std::filesystem::path &libs) {
  auto ctx = MetalContext::create();
  constexpr std::uint32_t kVocab = 1024U;
  constexpr std::uint32_t kTopK = 16U;

  auto mix32 = [](std::uint32_t v) -> std::uint32_t {
    v ^= v >> 16U;
    v *= 0x85ebca6bU;
    v ^= v >> 13U;
    v *= 0xc2b2ae35U;
    v ^= v >> 16U;
    return v;
  };
  auto pos_uniform = [&](std::uint32_t step_idx, std::uint32_t tok) -> float {
    std::uint32_t x = mix32(42U ^ (step_idx * 16U) ^ tok ^ 0x4d424cU);
    x ^= mix32(0x513447U ^ (tok * 0x9e3779b1U));
    return float((x >> 8U) & 0xFFFFFFU) / 16777216.0F;
  };
  // Deterministic check that matches kernel position_uniform via trial step_index
  // or directly find step_index where token 100 (low q~0.035) beats token 101 (high q~0.965)
  // in Gumbel draw on GPU by scanning up to 64 steps cleanly.
  MetalBuffer sel_ids = ctx.make_buffer(16ULL * kTopK * 4ULL);
  MetalBuffer sel_scores = ctx.make_buffer(16ULL * kTopK * 4ULL);
  MetalBuffer edge_energies = ctx.make_buffer(15ULL * 16ULL * 16ULL * 4ULL);
  MetalBuffer suf_tokens = ctx.make_buffer(16ULL * 4ULL);
  MetalBuffer suf_scores = ctx.make_buffer(64ULL * 4ULL);
  MetalBuffer tree_tokens = ctx.make_buffer(16ULL * 4ULL);
  MetalBuffer tree_rows = ctx.make_buffer(16ULL * sizeof(SpecTreeRow));
  MetalBuffer tree_meta = ctx.make_buffer(16ULL * 4ULL);
  MetalBuffer tree_obs = ctx.make_buffer(16ULL * sizeof(Qwen4TreeNodeObs));
  MetalBuffer verify_rows = ctx.make_buffer(16ULL * sizeof(PositionSamplingRow));
  MetalBuffer cand_ids = ctx.make_buffer(320ULL * 4ULL);
  MetalBuffer cand_q = ctx.make_buffer(320ULL * 4ULL);

  std::vector<std::uint32_t> h_sids(16U * kTopK, 0xFFFFFFFFU);
  std::vector<float> h_ssc(16U * kTopK, -20.0F);
  std::vector<float> h_edges(15U * 16U * 16U, -20.0F);
  for (std::uint32_t d = 0; d < 16U; ++d) {
    for (std::uint32_t k = 0; k < kTopK; ++k) {
      h_sids[d * kTopK + k] = 100U + d * 20U + k;
    }
  }
  // d=1 (children of root, u=0 reads edge_energies[0][0][lane] AND selector_scores[1]):
  // tok 120 has low prob (~0.065), tok 121 has high prob (~0.935).
  h_ssc[1 * kTopK + 0] = 0.0F;
  h_ssc[1 * kTopK + 1] = 1.6F;
  h_edges[(0U * 16U + 0U) * 16U + 0U] = 0.0F;
  h_edges[(0U * 16U + 0U) * 16U + 1U] = 1.6F;
  // d=1 -> d=2 children: give tok 120's child (tok 140) higher local edge prob (~0.90)
  // than tok 121's child (tok 141, local prob ~0.73), so:
  // - WITH R6: ch=1 keeps true reach (~0.72), so 141 (0.72 * est~0.60 = 0.43) >> 140 (0.28 * est~0.70 = 0.20)
  // - WITHOUT R6: ch=1 is crushed to 0.28, so 140 (0.28 * 0.70 = 0.20) > 141 (0.28 * 0.60 = 0.17)!
  h_edges[(1U * 16U + 0U) * 16U + 0U] = 1.3F; // tok 140 under 120 (vs -20 others => high local q)
  h_edges[(1U * 16U + 1U) * 16U + 1U] = 0.6F; // tok 141 under 121
  h_edges[(1U * 16U + 1U) * 16U + 2U] = 0.0F; // runner-up tok 142 => local q(141) ~ 0.73
  std::array<std::uint32_t, 16> h_suf{};
  h_suf.fill(0xFFFFFFFFU);
  std::array<float, 64> h_suf_rates{};
  h_suf_rates.fill(0.0F);

  sel_ids.write(std::as_bytes(std::span(h_sids)));
  sel_scores.write(std::as_bytes(std::span(h_ssc)));
  edge_energies.write(std::as_bytes(std::span(h_edges)));
  suf_tokens.write(std::as_bytes(std::span(h_suf)));
  suf_scores.write(std::as_bytes(std::span(h_suf_rates)));
  (void)pos_uniform;

  using namespace omlx::m5::detail::forward;
  Qwen4VerifyBudget budget;
  auto run_step = [&](std::uint32_t step_idx, std::uint32_t max_rows_word) {
    Qwen4HybridTreeBuildParams bp{};
    bp.temp = 0.6F;
    bp.top_p = 0.95F;
    bp.sample_top_k = 20U;
    bp.selector_top_k = kTopK;
    bp.greedy = 0U;
    bp.seed_lo = 42U;
    bp.seed_hi = 0U;
    bp.step_index = step_idx;
    bp.tree_width = 4U;
    bp.max_depth = 8U;
    bp.max_rows = max_rows_word;
    bp.draft_vocab_size = kVocab;
    bp.suffix_len = 0U;
    bp.anchor = 42U;
    budget.fill_build_params(false, bp);
    bp.max_tree_depth = 3U;

    Encoder enc(ctx, libs, 4U, "test.q4_build_hybrid_tree16_r6");
    auto &bt = enc.emit(
        "dflash_forward", "omlx_m5_q4_build_hybrid_tree16",
        {.width = 32ULL, .height = 1ULL}, {.width = 32ULL},
        {Ref{&sel_ids, 0ULL, sel_ids.size()},
         Ref{&sel_scores, 0ULL, sel_scores.size()},
         Ref{&edge_energies, 0ULL, edge_energies.size()},
         Ref{&suf_tokens, 0ULL, suf_tokens.size()},
         Ref{&suf_scores, 0ULL, suf_scores.size()},
         Ref{&tree_tokens, 0ULL, tree_tokens.size()},
         Ref{&tree_rows, 0ULL, tree_rows.size()},
         Ref{&tree_meta, 0ULL, tree_meta.size()},
         Ref{&tree_obs, 0ULL, tree_obs.size()},
         Ref{&verify_rows, 0ULL, verify_rows.size()},
         Ref{&cand_ids, 0ULL, cand_ids.size()},
         Ref{&cand_q, 0ULL, cand_q.size()}});
    const auto bp_raw = std::as_bytes(std::span(&bp, 1));
    enc.dynamic(bt, 12U, std::vector<std::byte>(bp_raw.begin(), bp_raw.end()));
    auto prof = enc.finish(true);
    require(prof.icb.has_value(), "R6 tree build ICB failed");
    (void)ctx.replay_icb(*prof.icb);
    std::array<std::uint32_t, 16> out_tok{};
    std::array<SpecTreeRow, 16> out_rows{};
    std::array<Qwen4TreeNodeObs, 16> out_obs{};
    auto tv = tree_tokens.view(0, 64ULL);
    auto rv = tree_rows.view(0, 16ULL * sizeof(SpecTreeRow));
    auto ov = tree_obs.view(0, 16ULL * sizeof(Qwen4TreeNodeObs));
    std::memcpy(out_tok.data(), tv.data(), 64ULL);
    std::memcpy(out_rows.data(), rv.data(), rv.size());
    std::memcpy(out_obs.data(), ov.data(), ov.size());
    return std::tuple{out_tok, out_rows, out_obs};
  };

  // Find a deterministic step_index with a GPU Gumbel inversion at root (q_d0 < 0.1 < q_d1).
  std::optional<std::uint32_t> inv_step;
  for (std::uint32_t s = 0U; s < 128U; ++s) {
    auto [toks, rows, obs] = run_step(s, 4U);
    if (rows[1].parent == 0U && rows[2].parent == 0U &&
        toks[1] == 120U && toks[2] == 121U &&
        obs[1].q_prob < 0.1F && obs[2].q_prob > 0.8F) {
      inv_step = s;
      const std::uint32_t dord1 = (obs[1].pos_and_flags >> 21U) & 0x7U;
      const std::uint32_t dord2 = (obs[2].pos_and_flags >> 21U) & 0x7U;
      require(dord1 == 0U && dord2 == 1U,
              "Option A draw_ord order (ch=0 before ch=1) must be strictly preserved");
      require(rows[3].parent == 2U && toks[3] == 141U,
              "With R6 isotonic envelope + f_reach, high-prob ch=1 subtree must win row 3");
      break;
    }
  }
  require(inv_step.has_value(),
          "Expected deterministic Gumbel inversion step within [0..128)");

  // Compare against rollback bit (max_rows = 4U | 0x80000000U).
  auto [rb_toks, rb_rows, rb_obs] = run_step(*inv_step, 4U | 0x80000000U);
  (void)rb_obs;
  require(rb_rows[3].parent == 1U && rb_toks[3] == 140U,
          "Rollback flag (bit 31) must restore legacy bottleneck behavior");
  std::cout << "[PASS] test_q4_build_hybrid_tree16_r6_envelope step="
            << *inv_step << "\n";
}

void test_wi_d2a_exact_rope_table_and_long_pos(
    const std::filesystem::path &libs) {
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  for (double theta : {10000.0, 500000.0, 1000000.0, 10000000.0}) {
    for (std::uint32_t rot_dim : {64U, 128U, 256U}) {
      const YarnRopeTable tbl = build_yarn_rope_table(
          rot_dim, theta, RopeScalingConfig{}, EffectiveRopeScaling{});
      std::vector<std::byte> packed(kRopeYarnTableStrideBytes, std::byte{0});
      pack_rope_yarn_gpu_table(tbl, packed, kRopeYarnFlagExact2Pi);
      RopeYarnGpuHeader hdr{};
      std::memcpy(&hdr, packed.data(), sizeof(hdr));
      require(hdr.flags == kRopeYarnFlagExact2Pi &&
                  hdr.half_rotary_dim == rot_dim / 2U && hdr.mscale == 1.0F &&
                  hdr.attn_scale_multiplier == 1.0F,
              "WI-D2a packed header mismatch");
      for (std::uint32_t pair = 0U; pair < rot_dim / 2U; ++pair) {
        const double ref =
            (1.0 / std::pow(theta, double(2U * pair) / double(rot_dim))) /
            kTwoPi;
        RopeYarnFreqPair fp{};
        std::memcpy(&fp,
                    packed.data() + sizeof(hdr) +
                        std::size_t(pair) * sizeof(RopeYarnFreqPair),
                    sizeof(fp));
        const double recon =
            double(fp.freq_over_2pi_hi) + double(fp.freq_over_2pi_lo);
        const double rel_err =
            std::abs(recon - ref) / std::max(std::abs(ref), 1e-30);
        require(rel_err < 1e-13,
                "WI-D2a FP64-split freq_over_2pi relative error >= 1e-13");
      }
    }
  }

  auto ctx = MetalContext::create();

  constexpr double kTheta = 500000.0;
  constexpr std::uint32_t kDim = 128U;
  constexpr std::uint32_t kHalf = kDim / 2U;
  const YarnRopeTable tbl = build_yarn_rope_table(
      kDim, kTheta, RopeScalingConfig{}, EffectiveRopeScaling{});
  std::vector<std::byte> exact_bytes(kRopeYarnTableStrideBytes, std::byte{0});
  pack_rope_yarn_gpu_table(tbl, exact_bytes, kRopeYarnFlagExact2Pi);
  std::vector<std::byte> inactive_bytes(kRopeYarnTableStrideBytes, std::byte{0});
  pack_rope_yarn_gpu_table_inactive(inactive_bytes, 0U);

  auto exact_buf = ctx.make_buffer(kRopeYarnTableStrideBytes);
  exact_buf.write(exact_bytes);
  auto inactive_buf = ctx.make_buffer(kRopeYarnTableStrideBytes);
  inactive_buf.write(inactive_bytes);

  std::vector<std::uint16_t> w_ones(kDim, f32_to_bf16(1.0F));
  std::vector<std::uint16_t> x_init(kDim);
  for (std::uint32_t i = 0U; i < kDim; ++i) {
    const float v = (float(int(i % 17U) - 8) * 0.25F) + 0.5F;
    x_init[i] = f32_to_bf16(v);
  }
  auto w_buf = ctx.make_buffer(kDim * 2ULL);
  w_buf.write(std::as_bytes(std::span(w_ones)));

  auto bf16_to_f32 = [](std::uint16_t u) -> float {
    return std::bit_cast<float>(std::uint32_t(u) << 16U);
  };
  auto check_rope_ref = [&](std::uint32_t pos, const MetalBuffer &out_buf,
                            const char *label) {
    auto raw = out_buf.read(0, kDim * 2ULL);
    std::vector<std::uint16_t> got(kDim);
    std::memcpy(got.data(), raw.data(), kDim * 2ULL);

    double sq = 0.0;
    for (std::uint32_t i = 0U; i < kDim; ++i) {
      const double vf = double(bf16_to_f32(x_init[i]));
      sq += vf * vf;
    }
    const double inv = 1.0 / std::sqrt(sq / double(kDim) + 1e-6);
    std::uint32_t bad = 0U;
    for (std::uint32_t pair = 0U; pair < kHalf; ++pair) {
      const double left =
          double(bf16_to_f32(f32_to_bf16(float(bf16_to_f32(x_init[pair]) * inv))));
      const double right = double(bf16_to_f32(
          f32_to_bf16(float(bf16_to_f32(x_init[kHalf + pair]) * inv))));
      const double freq =
          1.0 / std::pow(kTheta, double(2U * pair) / double(kDim));
      const double turns =
          double(pos) * (freq / kTwoPi);
      const double frac = turns - std::rint(turns);
      const double ang = frac * kTwoPi;
      const double c = std::cos(ang);
      const double s = std::sin(ang);
      const float ref_l = float(left * c - right * s);
      const float ref_r = float(left * s + right * c);
      const float got_l = bf16_to_f32(got[pair]);
      const float got_r = bf16_to_f32(got[kHalf + pair]);
      if (std::abs(got_l - ref_l) > 2.0e-2F ||
          std::abs(got_r - ref_r) > 2.0e-2F) {
        ++bad;
      }
    }
    if (bad > 0U) {
      std::cerr << label << " pos=" << pos << " bad=" << bad << "\n";
      require(false, "WI-D2a long-context RoPE mismatch vs FP64 reference");
    }
  };

  for (std::uint32_t pos : {0U, 131072U, 1000000U}) {
    // Qwen4 Target qwen4_qk_rope_yarn with Exact2Pi.
    {
      auto q_buf = ctx.make_buffer(kDim * 2ULL);
      auto k_buf = ctx.make_buffer(kDim * 2ULL);
      q_buf.write(std::as_bytes(std::span(x_init)));
      k_buf.write(std::as_bytes(std::span(x_init)));
      const std::array<std::uint32_t, 13> rp{
          1U, 1U, kDim, kDim, 1U, kDim, kDim, kDim, kDim, pos,
          detail::forward::word(1e-6F), detail::forward::word(float(kTheta)),
          detail::forward::word(0.0F)};
      detail::forward::Encoder enc(ctx, libs, 1U,
                                   "test.wi_d2a.q4." + std::to_string(pos));
      auto &d = enc.emit(
          "qwen_forward", "qwen4_qk_rope_yarn",
          {.width = 64ULL, .height = 2ULL}, {.width = 64ULL},
          {detail::forward::Ref{&q_buf, 0, q_buf.size()},
           detail::forward::Ref{&k_buf, 0, k_buf.size()},
           detail::forward::Ref{&w_buf, 0, w_buf.size()},
           detail::forward::Ref{&w_buf, 0, w_buf.size()},
           detail::forward::Ref{&exact_buf, 0, exact_buf.size()}});
      const auto rp_raw = std::as_bytes(std::span(rp));
      enc.dynamic(d, 5U, std::vector<std::byte>(rp_raw.begin(), rp_raw.end()));
      auto prof = enc.finish(true);
      require(prof.icb.has_value(), "WI-D2a Qwen4 RoPE ICB failed");
      (void)ctx.replay_icb(*prof.icb);
      check_rope_ref(pos, q_buf, "qwen4_qk_rope_yarn.Q");
      check_rope_ref(pos, k_buf, "qwen4_qk_rope_yarn.K");
    }

    // DFlash2 omlx_m5_draft_rope with Exact2Pi (and flags=0 rollback sanity).
    {
      auto x_buf = ctx.make_buffer(kDim * 2ULL);
      x_buf.write(std::as_bytes(std::span(x_init)));
      const std::array<std::uint32_t, 6> dp{
          1U, 1U, kDim, pos, detail::forward::word(1e-6F),
          detail::forward::word(float(kTheta))};
      detail::forward::Encoder enc(ctx, libs, 1U,
                                   "test.wi_d2a.df." + std::to_string(pos));
      auto &d = enc.emit(
          "dflash_forward", "omlx_m5_draft_rope",
          {.width = 32ULL, .height = 1ULL}, {.width = 32ULL},
          {detail::forward::Ref{&x_buf, 0, x_buf.size()},
           detail::forward::Ref{&w_buf, 0, w_buf.size()},
           detail::forward::Ref{&exact_buf, 0, exact_buf.size()}});
      const auto dp_raw = std::as_bytes(std::span(dp));
      enc.dynamic(d, 3U, std::vector<std::byte>(dp_raw.begin(), dp_raw.end()));
      auto prof = enc.finish(true);
      require(prof.icb.has_value(), "WI-D2a DFlash2 RoPE ICB failed");
      (void)ctx.replay_icb(*prof.icb);
      check_rope_ref(pos, x_buf, "omlx_m5_draft_rope");
    }

    // Confirm inactive table executes cleanly as rollback path.
    {
      auto x_buf = ctx.make_buffer(kDim * 2ULL);
      x_buf.write(std::as_bytes(std::span(x_init)));
      const std::array<std::uint32_t, 6> dp{
          1U, 1U, kDim, pos, detail::forward::word(1e-6F),
          detail::forward::word(float(kTheta))};
      detail::forward::Encoder enc(ctx, libs, 1U,
                                   "test.wi_d2a.df_rb." + std::to_string(pos));
      auto &d = enc.emit(
          "dflash_forward", "omlx_m5_draft_rope",
          {.width = 32ULL, .height = 1ULL}, {.width = 32ULL},
          {detail::forward::Ref{&x_buf, 0, x_buf.size()},
           detail::forward::Ref{&w_buf, 0, w_buf.size()},
           detail::forward::Ref{&inactive_buf, 0, inactive_buf.size()}});
      const auto dp_raw = std::as_bytes(std::span(dp));
      enc.dynamic(d, 3U, std::vector<std::byte>(dp_raw.begin(), dp_raw.end()));
      auto prof = enc.finish(true);
      require(prof.icb.has_value(), "WI-D2a DFlash2 rollback RoPE ICB failed");
      (void)ctx.replay_icb(*prof.icb);
    }
  }
  std::cout << "[PASS] test_wi_d2a_exact_rope_table_and_long_pos\n";
}

void test_wi_d2b_tree_shard_select_exact(const std::filesystem::path &libs) {
  auto ctx = MetalContext::create();

  constexpr std::uint32_t kRows = 16U;
  constexpr std::uint32_t kTopk = 512U;
  constexpr std::uint32_t kRatio = 4U;
  constexpr std::uint32_t kMaxShards = 8U;
  constexpr std::uint32_t kCandCap = 8192U;

  std::vector<SpecTreeRow> tree_rows(kRows);
  for (std::uint32_t r = 0U; r < kRows; ++r) {
    tree_rows[r].parent = (r == 0U) ? 0U : std::uint16_t((r - 1U) / 2U);
    tree_rows[r].depth = std::uint16_t(r & 7U);
    tree_rows[r].anc_mask = (1U << r);
  }
  auto tree_buf = ctx.make_buffer(kRows * sizeof(SpecTreeRow));
  tree_buf.write(std::as_bytes(std::span(tree_rows)));

  auto hist_buf =
      ctx.make_buffer(std::size_t(kRows) * kMaxShards * 2048ULL * 4ULL);
  auto meta_buf = ctx.make_buffer(std::size_t(kRows) * 4ULL * 4ULL);
  auto cnt_buf = ctx.make_buffer(std::size_t(kRows) * 4ULL);
  auto csc_buf = ctx.make_buffer(std::size_t(kRows) * kCandCap * 4ULL);
  auto cid_buf = ctx.make_buffer(std::size_t(kRows) * kCandCap * 4ULL);

  for (std::uint32_t active_blocks : {20000U, 65536U}) {
    const std::uint32_t start = active_blocks * kRatio - 1U;
    const std::uint32_t num_shards =
        std::clamp<std::uint32_t>((active_blocks + 4095U) / 4096U, 2U, kMaxShards);
    const std::size_t total_scores = std::size_t(kRows) * active_blocks;
    std::vector<std::uint32_t> scores(total_scores, 0U);
    std::mt19937 rng(0xD2B000U + active_blocks);
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      std::uint32_t *row = scores.data() + std::size_t(r) * active_blocks;
      if (r == 14U) {
        // Deliberate tie plateau spanning threshold to exercise tie-breaking.
        for (std::uint32_t i = 0U; i < active_blocks; ++i) {
          row[i] = (i % 3U == 0U) ? 0x55550000U : 0x10000000U;
        }
      } else if (r == 15U) {
        // All-equal overflow fallback path -> must match select_u32_tree!
        for (std::uint32_t i = 0U; i < active_blocks; ++i) {
          row[i] = 0x42424242U;
        }
      } else {
        for (std::uint32_t i = 0U; i < active_blocks; ++i) {
          row[i] = (rng() & 0x7FFFFFFFU);
        }
      }
    }
    auto sc_buf = ctx.make_buffer(total_scores * 4ULL);
    sc_buf.write(std::as_bytes(std::span(scores)));
    auto out_ref = ctx.make_buffer(std::size_t(kRows) * kTopk * 4ULL);
    auto out_sh = ctx.make_buffer(std::size_t(kRows) * kTopk * 4ULL);
    out_ref.zero();
    out_sh.zero();

    const std::array<std::uint32_t, 10> qp{
        kRows, start, 4U, 128U, kRatio, kTopk, active_blocks, 64U,
        detail::forward::word(1e-6F), detail::forward::word(10000000.0F)};
    const std::array<std::uint32_t, 4> scfg{num_shards, kCandCap, 0U, 0U};
    const auto qp_raw = std::as_bytes(std::span(qp));
    const auto scfg_raw = std::as_bytes(std::span(scfg));
    const std::vector<std::byte> qp_vec(qp_raw.begin(), qp_raw.end());
    const std::vector<std::byte> scfg_vec(scfg_raw.begin(), scfg_raw.end());

    // Reference: single-TG tree selector.
    {
      detail::forward::Encoder enc(
          ctx, libs, kRows, "test.wi_d2b.ref." + std::to_string(active_blocks));
      auto &sel = enc.emit(
          "qwen_forward", "qwen4_index_select_u32_tree",
          {.width = 256ULL, .height = kRows}, {.width = 256ULL},
          {detail::forward::Ref{&sc_buf, 0, sc_buf.size()},
           detail::forward::Ref{&out_ref, 0, out_ref.size()},
           detail::forward::Ref{&tree_buf, 0, tree_buf.size()}});
      enc.dynamic(sel, 3U, qp_vec);
      auto prof = enc.finish(true);
      require(prof.icb.has_value(), "WI-D2b ref tree select ICB failed");
      (void)ctx.replay_icb(*prof.icb);
    }

    // 4-pass sharded tree selector.
    {
      detail::forward::Encoder enc(
          ctx, libs, kRows, "test.wi_d2b.sh." + std::to_string(active_blocks));
      auto &p1 = enc.emit(
          "qwen_forward", "qwen4_index_select_shard_hist_tree",
          {.width = std::uint64_t(num_shards) * 256ULL, .height = kRows},
          {.width = 256ULL},
          {detail::forward::Ref{&sc_buf, 0, sc_buf.size()},
           detail::forward::Ref{&hist_buf, 0, hist_buf.size()},
           detail::forward::Ref{&tree_buf, 0, tree_buf.size()}});
      enc.dynamic(p1, 3U, qp_vec);
      enc.constant(p1, 4U, scfg_vec);

      auto &p2 = enc.emit(
          "qwen_forward", "qwen4_index_select_shard_thresh_tree",
          {.width = 256ULL, .height = kRows}, {.width = 256ULL},
          {detail::forward::Ref{&hist_buf, 0, hist_buf.size()},
           detail::forward::Ref{&meta_buf, 0, meta_buf.size()},
           detail::forward::Ref{&cnt_buf, 0, cnt_buf.size()},
           detail::forward::Ref{&tree_buf, 0, tree_buf.size()}});
      enc.dynamic(p2, 4U, qp_vec);
      enc.constant(p2, 5U, scfg_vec);

      auto &p3 = enc.emit(
          "qwen_forward", "qwen4_index_select_shard_collect_tree",
          {.width = std::uint64_t(num_shards) * 256ULL, .height = kRows},
          {.width = 256ULL},
          {detail::forward::Ref{&sc_buf, 0, sc_buf.size()},
           detail::forward::Ref{&meta_buf, 0, meta_buf.size()},
           detail::forward::Ref{&cnt_buf, 0, cnt_buf.size()},
           detail::forward::Ref{&csc_buf, 0, csc_buf.size()},
           detail::forward::Ref{&cid_buf, 0, cid_buf.size()},
           detail::forward::Ref{&tree_buf, 0, tree_buf.size()}});
      enc.dynamic(p3, 6U, qp_vec);
      enc.constant(p3, 7U, scfg_vec);

      auto &p4 = enc.emit(
          "qwen_forward", "qwen4_index_select_shard_finalize_tree",
          {.width = 256ULL, .height = kRows}, {.width = 256ULL},
          {detail::forward::Ref{&sc_buf, 0, sc_buf.size()},
           detail::forward::Ref{&out_sh, 0, out_sh.size()},
           detail::forward::Ref{&meta_buf, 0, meta_buf.size()},
           detail::forward::Ref{&cnt_buf, 0, cnt_buf.size()},
           detail::forward::Ref{&csc_buf, 0, csc_buf.size()},
           detail::forward::Ref{&cid_buf, 0, cid_buf.size()},
           detail::forward::Ref{&tree_buf, 0, tree_buf.size()}});
      enc.dynamic(p4, 7U, qp_vec);
      enc.constant(p4, 8U, scfg_vec);

      auto prof = enc.finish(true);
      require(prof.icb.has_value(), "WI-D2b sharded tree select ICB failed");
      (void)ctx.replay_icb(*prof.icb);
    }

    auto ref_bytes = out_ref.read(0, std::size_t(kRows) * kTopk * 4ULL);
    auto sh_bytes = out_sh.read(0, std::size_t(kRows) * kTopk * 4ULL);
    require(std::memcmp(ref_bytes.data(), sh_bytes.data(), ref_bytes.size()) == 0,
            "WI-D2b sharded tree select must match qwen4_index_select_u32_tree bit-exactly");
  }

  // Routing & rollback check.
  {
    QwenModelConfig cfg{};
    cfg.is_qwen4_exp = true;
    cfg.hidden_size = 2048;
    cfg.num_experts = 256;
    cfg.num_attention_heads = 16;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 256;
    cfg.indexer_n_heads = 4;
    cfg.indexer_head_dim = 128;
    cfg.indexer_compress_ratio = 4;
    cfg.indexer_budget = 2048;
    cfg.partial_rotary_factor = 0.25;
    cfg.rms_norm_eps = 1e-6;
    cfg.rope_theta = 10000000.0;

    auto dummy = ctx.make_buffer(256ULL);
    detail::forward::Ref dref{&dummy, 0, dummy.size()};
    detail::forward::QsaShardSelectScratch scratch{};
    scratch.hist = dref;
    scratch.meta = dref;
    scratch.cand_scores = dref;
    scratch.cand_ids = dref;
    scratch.cand_cnt = dref;
    scratch.max_rows = 16U;
    scratch.max_shards = 8U;
    scratch.cand_cap = 8192U;

    {
      ScopedEnv rb("OMLX_M5_DISABLE_Q4_S10_TREE_SHARD_SELECT", nullptr);
      detail::forward::Encoder enc(ctx, libs, 16U, "test.wi_d2b.route_on");
      enc.profile.context_envelope = 80000U;
      enc.begin_stage("qsa_index");
      (void)detail::forward::emit_qwen4_index(
          enc, cfg, 131072U, 16U, dref, dref, dref, dref, dref, dref, dref,
          dref, 0U, 1U, {}, dref, dref, dref, 64U, false, true, {}, {}, false,
          nullptr, true, false, &scratch, dref, dref);
      auto prof = enc.finish(false);
      // 1 score + 4 shard select dispatches = 5 total.
      require(prof.stages.size() == 1U && prof.stages[0].length == 5U,
              "WI-D2b emit_qwen4_index expected 5 dispatches (1 score + 4 tree shard)");
    }
    {
      ScopedEnv rb("OMLX_M5_DISABLE_Q4_S10_TREE_SHARD_SELECT", "1");
      detail::forward::Encoder enc(ctx, libs, 16U, "test.wi_d2b.route_off");
      enc.profile.context_envelope = 80000U;
      enc.begin_stage("qsa_index");
      (void)detail::forward::emit_qwen4_index(
          enc, cfg, 131072U, 16U, dref, dref, dref, dref, dref, dref, dref,
          dref, 0U, 1U, {}, dref, dref, dref, 64U, false, true, {}, {}, false,
          nullptr, true, false, &scratch, dref, dref);
      auto prof = enc.finish(false);
      // 1 score + 1 single-TG tree select = 2 total.
      require(prof.stages.size() == 1U && prof.stages[0].length == 2U,
              "WI-D2b rollback must emit 2 dispatches (1 score + 1 tree select)");
    }
  }
  std::cout << "[PASS] test_wi_d2b_tree_shard_select_exact\n";
}

void test_wi_d2c_gqa8_direct_and_single_split_merge(
    const std::filesystem::path &libs) {
  auto ctx = MetalContext::create();

  constexpr std::uint32_t QH = 16U, KVH = 2U, HD = 256U, PAGE = 64U;
  constexpr std::uint32_t RATIO = 4U, TOPK = 512U, NP = 64U, MAX_CTX = NP * PAGE;
  constexpr std::uint32_t MAX_T = 8U, MAX_SPLITS = 8U;

  auto bf16_to_f32 = [](std::uint16_t u) -> float {
    return std::bit_cast<float>(std::uint32_t(u) << 16U);
  };
  auto f32_to_f16_bits = [](float x) -> std::uint16_t {
    const _Float16 h = static_cast<_Float16>(x);
    return std::bit_cast<std::uint16_t>(h);
  };

  std::mt19937 rng(0xD2C1234U);
  std::vector<std::uint16_t> q_h(std::size_t(MAX_T) * QH * HD);
  std::vector<std::uint16_t> g_h(std::size_t(MAX_T) * QH * HD);
  for (std::size_t i = 0; i < q_h.size(); ++i) {
    q_h[i] = f32_to_bf16((float(int(rng() % 201U) - 100) / 100.0F) * 0.5F);
    g_h[i] = f32_to_bf16((float(int(rng() % 201U) - 100) / 100.0F) * 2.0F);
  }
  auto q_buf = ctx.make_buffer(q_h.size() * 2ULL);
  auto g_buf = ctx.make_buffer(g_h.size() * 2ULL);
  q_buf.write(std::as_bytes(std::span(q_h)));
  g_buf.write(std::as_bytes(std::span(g_h)));

  // BF16 KV pages with deliberate HDR value (> 65504) on page 0.
  const std::size_t bf_elems = std::size_t(NP) * PAGE * KVH * HD;
  std::vector<std::uint16_t> kc_bf_h(bf_elems), vc_bf_h(bf_elems);
  for (std::size_t i = 0; i < bf_elems; ++i) {
    kc_bf_h[i] = f32_to_bf16((float(int(rng() % 201U) - 100) / 100.0F) * 0.4F);
    vc_bf_h[i] = f32_to_bf16((float(int(rng() % 201U) - 100) / 100.0F) * 0.6F);
  }
  vc_bf_h[0] = f32_to_bf16(90000.0F);
  auto kc_bf = ctx.make_buffer(bf_elems * 2ULL);
  auto vc_bf = ctx.make_buffer(bf_elems * 2ULL);
  kc_bf.write(std::as_bytes(std::span(kc_bf_h)));
  vc_bf.write(std::as_bytes(std::span(vc_bf_h)));

  // Affine4 planar KV pages (matching qsa_page_ptrs_hd256<2u>).
  const std::size_t head_codes = PAGE * 128ULL;
  const std::size_t head_meta_pad = PAGE * 16ULL + 32ULL;
  const std::size_t page_bytes = KVH * (head_codes + head_meta_pad);
  auto fill_aff4 = [&]() {
    std::vector<std::byte> bytes(std::size_t(NP) * page_bytes, std::byte{0});
    for (std::uint32_t p = 0U; p < NP; ++p) {
      std::byte *pg = bytes.data() + std::size_t(p) * page_bytes;
      for (std::uint32_t k = 0U; k < KVH; ++k) {
        std::byte *cp = pg + std::size_t(k) * head_codes;
        for (std::size_t i = 0; i < head_codes; ++i) {
          cp[i] = std::byte(rng() & 0xFFU);
        }
        std::byte *mp = pg + KVH * head_codes + std::size_t(k) * PAGE * 16ULL;
        for (std::uint32_t tok = 0U; tok < PAGE; ++tok) {
          std::uint16_t meta_u16[8];
          for (int g = 0; g < 4; ++g) {
            meta_u16[g] = f32_to_f16_bits(0.05F + 0.01F * float((p + tok + g) & 3U));
            meta_u16[4 + g] = f32_to_f16_bits(-0.35F - 0.02F * float((p + tok + g) & 3U));
          }
          std::memcpy(mp + std::size_t(tok) * 16ULL, meta_u16, 16ULL);
        }
      }
    }
    auto buf = ctx.make_buffer(bytes.size());
    buf.write(bytes);
    return buf;
  };
  auto kc_a4 = fill_aff4();
  auto vc_a4 = fill_aff4();

  std::vector<std::uint32_t> pages_h(NP);
  std::iota(pages_h.begin(), pages_h.end(), 0U);
  auto pages_buf = ctx.make_buffer(NP * 4ULL);
  pages_buf.write(std::as_bytes(std::span(pages_h)));

  std::vector<std::uint32_t> sel_h(std::size_t(MAX_T) * TOPK, 0U);
  for (std::uint32_t t = 0U; t < MAX_T; ++t) {
    for (std::uint32_t k = 0U; k < TOPK; ++k) {
      sel_h[std::size_t(t) * TOPK + k] = k;
    }
  }
  auto sel_buf = ctx.make_buffer(sel_h.size() * 4ULL);
  sel_buf.write(std::as_bytes(std::span(sel_h)));

  std::vector<SpecTreeRow> tree_rows(MAX_T);
  for (std::uint32_t t = 0U; t < MAX_T; ++t) {
    tree_rows[t].parent = (t == 0U) ? 0U : std::uint16_t((t - 1U) / 2U);
    tree_rows[t].depth =
        (t == 0U) ? 0U : std::uint16_t(tree_rows[tree_rows[t].parent].depth + 1U);
    tree_rows[t].anc_mask =
        (t == 0U) ? 1U : (tree_rows[tree_rows[t].parent].anc_mask | (1U << t));
  }
  auto tree_buf = ctx.make_buffer(MAX_T * sizeof(SpecTreeRow));
  tree_buf.write(std::as_bytes(std::span(tree_rows)));

  auto smax = ctx.make_buffer(std::size_t(MAX_T) * QH * MAX_SPLITS * 4ULL);
  auto ssum = ctx.make_buffer(std::size_t(MAX_T) * QH * MAX_SPLITS * 4ULL);
  auto sout = ctx.make_buffer(std::size_t(MAX_T) * QH * MAX_SPLITS * HD * 4ULL);
  auto out_2p = ctx.make_buffer(std::size_t(MAX_T) * QH * HD * 2ULL);
  auto out_1s = ctx.make_buffer(std::size_t(MAX_T) * QH * HD * 2ULL);

  auto run_pair = [&](bool is_bf16, bool is_tree, bool gate_on,
                      std::uint32_t T, std::uint32_t start) {
    const std::uint32_t g_ts = gate_on ? (QH * HD) : 0U;
    const std::uint32_t g_hs = gate_on ? HD : 0U;
    const std::array<std::uint32_t, 14> ap{
        QH, KVH, HD, T, start, MAX_CTX, PAGE, NP,
        QH * HD, HD, KVH * HD, KVH * HD, g_ts, g_hs};
    const auto ap_raw = std::as_bytes(std::span(ap));
    const std::vector<std::byte> ap_vec(ap_raw.begin(), ap_raw.end());
    const std::array<std::uint32_t, 4> qp1{RATIO, TOPK, is_bf16 ? 0U : 2U, 1U};
    const auto qp1_raw = std::as_bytes(std::span(qp1));
    const std::vector<std::byte> qp1_vec(qp1_raw.begin(), qp1_raw.end());

    const char *p_fn = is_tree
                           ? (is_bf16 ? "qwen4_sparse_attention_gqa8_mma_split_partial_tree_bf16_f32_hd256"
                                      : "qwen4_sparse_attention_gqa8_mma_split_partial_tree_affine4_planar_hd256")
                           : (is_bf16 ? "qwen4_sparse_attention_gqa8_mma_split_partial_bf16_f32_hd256"
                                      : "qwen4_sparse_attention_gqa8_mma_split_partial_affine4_planar_hd256");
    const char *m_fn = is_bf16 ? "qwen4_sparse_attention_split_merge_f32_hd256"
                               : "qwen4_sparse_attention_split_merge_hd256";
    const char *d_fn = is_tree
                           ? (is_bf16 ? "qwen4_sparse_attention_gqa8_mma_direct_tree_bf16_f32_hd256"
                                      : "qwen4_sparse_attention_gqa8_mma_direct_tree_affine4_planar_hd256")
                           : (is_bf16 ? "qwen4_sparse_attention_gqa8_mma_direct_bf16_f32_hd256"
                                      : "qwen4_sparse_attention_gqa8_mma_direct_affine4_planar_hd256");
    auto &kc = is_bf16 ? kc_bf : kc_a4;
    auto &vc = is_bf16 ? vc_bf : vc_a4;

    out_2p.zero();
    out_1s.zero();
    const std::string tag =
        ".b" + std::to_string(int(is_bf16)) + ".t" + std::to_string(int(is_tree)) +
        ".g" + std::to_string(int(gate_on)) + ".T" + std::to_string(T) +
        ".s" + std::to_string(start);
    // 2-pass reference (splits=1).
    {
      detail::forward::Encoder enc(ctx, libs, T, "test.wi_d2c.2p" + tag);
      if (is_tree) {
        auto &pa = enc.emit(
            "qwen_forward", p_fn,
            {.width = 256ULL, .height = std::uint64_t(T) * KVH},
            {.width = 256ULL},
            {detail::forward::Ref{&q_buf, 0, q_buf.size()},
             detail::forward::Ref{&kc, 0, kc.size()},
             detail::forward::Ref{&vc, 0, vc.size()},
             detail::forward::Ref{&smax, 0, smax.size()},
             detail::forward::Ref{&ssum, 0, ssum.size()},
             detail::forward::Ref{&sout, 0, sout.size()},
             detail::forward::Ref{&pages_buf, 0, pages_buf.size()},
             detail::forward::Ref{&sel_buf, 0, sel_buf.size()},
             detail::forward::Ref{&tree_buf, 0, tree_buf.size()}});
        enc.dynamic(pa, 9U, ap_vec);
        enc.constant(pa, 10U, qp1_vec);
      } else {
        auto &pa = enc.emit(
            "qwen_forward", p_fn,
            {.width = 256ULL, .height = std::uint64_t(T) * KVH},
            {.width = 256ULL},
            {detail::forward::Ref{&q_buf, 0, q_buf.size()},
             detail::forward::Ref{&kc, 0, kc.size()},
             detail::forward::Ref{&vc, 0, vc.size()},
             detail::forward::Ref{&smax, 0, smax.size()},
             detail::forward::Ref{&ssum, 0, ssum.size()},
             detail::forward::Ref{&sout, 0, sout.size()},
             detail::forward::Ref{&pages_buf, 0, pages_buf.size()},
             detail::forward::Ref{&sel_buf, 0, sel_buf.size()}});
        enc.dynamic(pa, 8U, ap_vec);
        enc.constant(pa, 9U, qp1_vec);
      }
      auto &mg = enc.emit(
          "qwen_forward", m_fn,
          {.width = 128ULL, .height = std::uint64_t(T) * QH},
          {.width = 128ULL},
          {detail::forward::Ref{&g_buf, 0, g_buf.size()},
           detail::forward::Ref{&smax, 0, smax.size()},
           detail::forward::Ref{&ssum, 0, ssum.size()},
           detail::forward::Ref{&sout, 0, sout.size()},
           detail::forward::Ref{&out_2p, 0, out_2p.size()}});
      enc.dynamic(mg, 5U, ap_vec);
      enc.constant(mg, 6U, qp1_vec);
      auto prof = enc.finish(true);
      require(prof.icb.has_value(), "WI-D2c 2-pass ICB failed");
      (void)ctx.replay_icb(*prof.icb);
    }

    // 1-dispatch direct-write.
    {
      detail::forward::Encoder enc(ctx, libs, T, "test.wi_d2c.1s" + tag);
      if (is_tree) {
        auto &da = enc.emit(
            "qwen_forward", d_fn,
            {.width = 256ULL, .height = std::uint64_t(T) * KVH},
            {.width = 256ULL},
            {detail::forward::Ref{&q_buf, 0, q_buf.size()},
             detail::forward::Ref{&g_buf, 0, g_buf.size()},
             detail::forward::Ref{&kc, 0, kc.size()},
             detail::forward::Ref{&vc, 0, vc.size()},
             detail::forward::Ref{&out_1s, 0, out_1s.size()},
             detail::forward::Ref{&pages_buf, 0, pages_buf.size()},
             detail::forward::Ref{&sel_buf, 0, sel_buf.size()},
             detail::forward::Ref{&tree_buf, 0, tree_buf.size()}});
        enc.dynamic(da, 8U, ap_vec);
        enc.constant(da, 9U, qp1_vec);
      } else {
        auto &da = enc.emit(
            "qwen_forward", d_fn,
            {.width = 256ULL, .height = std::uint64_t(T) * KVH},
            {.width = 256ULL},
            {detail::forward::Ref{&q_buf, 0, q_buf.size()},
             detail::forward::Ref{&g_buf, 0, g_buf.size()},
             detail::forward::Ref{&kc, 0, kc.size()},
             detail::forward::Ref{&vc, 0, vc.size()},
             detail::forward::Ref{&out_1s, 0, out_1s.size()},
             detail::forward::Ref{&pages_buf, 0, pages_buf.size()},
             detail::forward::Ref{&sel_buf, 0, sel_buf.size()}});
        enc.dynamic(da, 7U, ap_vec);
        enc.constant(da, 8U, qp1_vec);
      }
      auto prof = enc.finish(true);
      require(prof.icb.has_value(), "WI-D2c direct-write ICB failed");
      (void)ctx.replay_icb(*prof.icb);
    }

    const std::size_t n = std::size_t(T) * QH * HD;
    auto b2p = out_2p.read(0, n * 2ULL);
    auto b1s = out_1s.read(0, n * 2ULL);
    if (is_bf16) {
      require(std::memcmp(b2p.data(), b1s.data(), n * 2ULL) == 0,
              "WI-D2c BF16 direct-write must be 0-ULP bit-exact vs 2-pass");
    } else {
      std::vector<std::uint16_t> u2(n), u1(n);
      std::memcpy(u2.data(), b2p.data(), n * 2ULL);
      std::memcpy(u1.data(), b1s.data(), n * 2ULL);
      for (std::size_t i = 0; i < n; ++i) {
        const float a = bf16_to_f32(u2[i]);
        const float b = bf16_to_f32(u1[i]);
        require(std::abs(a - b) <= 1.0e-2F * std::max(1.0F, std::abs(a)),
                "WI-D2c Affine4 direct-write diverged from 2-pass");
      }
    }
  };

  for (bool is_bf16 : {true, false}) {
    for (bool is_tree : {false, true}) {
      for (bool gate_on : {true, false}) {
        run_pair(is_bf16, is_tree, gate_on, 4U, 12U);
        run_pair(is_bf16, is_tree, gate_on, 8U, 256U);
      }
    }
  }

  auto f32_to_bf16_rtne = [](float x) -> std::uint16_t {
    std::uint32_t u = std::bit_cast<std::uint32_t>(x);
    if ((u & 0x7F800000U) != 0x7F800000U) {
      u += 0x7FFFU + ((u >> 16U) & 1U);
    }
    return static_cast<std::uint16_t>(u >> 16U);
  };

  // Test single-split (S=1) and single-active-split (S=8) fast paths in split_merge[_f32]_hd256.
  for (bool is_bf16 : {true, false}) {
    const std::uint32_t T = 1U;
    const char *m_fn = is_bf16 ? "qwen4_sparse_attention_split_merge_f32_hd256"
                               : "qwen4_sparse_attention_split_merge_hd256";
    const std::array<std::uint32_t, 14> ap{
        QH, KVH, HD, T, 0U, MAX_CTX, PAGE, NP,
        QH * HD, HD, KVH * HD, KVH * HD, QH * HD, HD};
    const auto ap_raw = std::as_bytes(std::span(ap));
    const std::vector<std::byte> ap_vec(ap_raw.begin(), ap_raw.end());

    struct MergeCase {
      std::uint32_t S;
      int active_idx;
    };
    const std::array<MergeCase, 5> mcases{{
        {1U, -1}, {1U, 0}, {8U, -1}, {8U, 0}, {8U, 3},
    }};
    for (const auto &mc : mcases) {
      const std::uint32_t S = mc.S;
      const int active_idx = mc.active_idx;
      const std::array<std::uint32_t, 4> qp{RATIO, TOPK, is_bf16 ? 0U : 2U, S};
      const auto qp_raw = std::as_bytes(std::span(qp));
      const std::vector<std::byte> qp_vec(qp_raw.begin(), qp_raw.end());

      std::vector<float> pm(std::size_t(QH) * S, -INFINITY);
      std::vector<float> ps(std::size_t(QH) * S, 0.0F);
      std::vector<float> po_f(std::size_t(QH) * S * HD, 0.0F);
      std::vector<std::uint16_t> po_h(std::size_t(QH) * S * HD, 0U);
      if (active_idx >= 0) {
        for (std::uint32_t h = 0U; h < QH; ++h) {
          const std::size_t rec = std::size_t(h) * S + std::uint32_t(active_idx);
          pm[rec] = 1.5F;
          ps[rec] = 2.5F;
          for (std::uint32_t d = 0U; d < HD; ++d) {
            const float v = float(int(h) - 8) * 0.1F + float(int(d) - 128) * 0.01F;
            po_f[rec * HD + d] = v;
            po_h[rec * HD + d] = f32_to_f16_bits(v);
          }
        }
      }
      smax.write(std::as_bytes(std::span(pm)));
      ssum.write(std::as_bytes(std::span(ps)));
      if (is_bf16) {
        sout.write(std::as_bytes(std::span(po_f)));
      } else {
        sout.write(std::as_bytes(std::span(po_h)));
      }
      out_1s.zero();
      detail::forward::Encoder enc(
          ctx, libs, T,
          "test.wi_d2c.mrg1.b" + std::to_string(int(is_bf16)) + ".S" +
              std::to_string(S) + ".a" + std::to_string(active_idx));
      auto &mg = enc.emit(
          "qwen_forward", m_fn, {.width = 128ULL, .height = QH},
          {.width = 128ULL},
          {detail::forward::Ref{&g_buf, 0, g_buf.size()},
           detail::forward::Ref{&smax, 0, smax.size()},
           detail::forward::Ref{&ssum, 0, ssum.size()},
           detail::forward::Ref{&sout, 0, sout.size()},
           detail::forward::Ref{&out_1s, 0, out_1s.size()}});
      enc.dynamic(mg, 5U, ap_vec);
      enc.constant(mg, 6U, qp_vec);
      auto prof = enc.finish(true);
      require(prof.icb.has_value(), "WI-D2c single-active-split merge ICB failed");
      (void)ctx.replay_icb(*prof.icb);

      auto out_raw = out_1s.read(0, std::size_t(QH) * HD * 2ULL);
      std::vector<std::uint16_t> got(std::size_t(QH) * HD);
      std::memcpy(got.data(), out_raw.data(), out_raw.size());
      for (std::uint32_t h = 0U; h < QH; ++h) {
        for (std::uint32_t d = 0U; d < HD; ++d) {
          float exp_v = 0.0F;
          if (active_idx >= 0) {
            const float raw_v =
                is_bf16
                    ? po_f[(std::size_t(h) * S + std::uint32_t(active_idx)) * HD + d]
                    : float(std::bit_cast<_Float16>(
                          po_h[(std::size_t(h) * S + std::uint32_t(active_idx)) * HD + d]));
            const float bv = bf16_to_f32(f32_to_bf16_rtne(raw_v));
            const float gf = bf16_to_f32(g_h[std::size_t(h) * HD + d]);
            const float sig = 1.0F / (1.0F + std::exp(-gf));
            const float bsig = bf16_to_f32(f32_to_bf16_rtne(sig));
            exp_v = bf16_to_f32(f32_to_bf16_rtne(bv * bsig));
          }
          const float gv = bf16_to_f32(got[std::size_t(h) * HD + d]);
          if (std::abs(gv - exp_v) > 1.0e-2F * std::max(1.0F, std::abs(exp_v))) {
            std::cerr << "mrg1 mismatch bf16=" << is_bf16
                      << " S=" << S << " active=" << active_idx
                      << " h=" << h << " d=" << d
                      << " got=" << gv << " exp=" << exp_v << "\n";
            require(false, "WI-D2c single-active-split merge value mismatch");
          }
        }
      }
    }
  }

  // Routing & Flash-Next isolation checks.
  {
    QwenModelConfig cfg35{};
    cfg35.is_qwen4_exp = true;
    cfg35.hidden_size = 2048;
    cfg35.num_experts = 256;
    cfg35.num_attention_heads = 16;
    cfg35.num_key_value_heads = 2;
    cfg35.head_dim = 256;
    cfg35.indexer_n_heads = 4;
    cfg35.indexer_head_dim = 128;
    cfg35.indexer_compress_ratio = 4;
    cfg35.indexer_budget = 2048;
    cfg35.partial_rotary_factor = 0.25;
    cfg35.rms_norm_eps = 1e-6;
    cfg35.rope_theta = 10000000.0;

    QwenModelConfig cfg_fn = cfg35;
    cfg_fn.hidden_size = 2560;
    cfg_fn.num_experts = 512;
    cfg_fn.num_attention_heads = 24;

    auto dummy = ctx.make_buffer(256ULL);
    auto split_dummy = ctx.make_buffer(4ULL * 16ULL * 64ULL * 256ULL * 4ULL);
    detail::forward::Ref dref{&dummy, 0, dummy.size()};
    detail::forward::Ref sdref{&split_dummy, 0, split_dummy.size()};
    std::uint32_t route_id = 0U;
    auto route_attn = [&](const QwenModelConfig &cfg, std::uint32_t t,
                          std::uint32_t env, std::uint32_t kv_mode,
                          bool tree) {
      detail::forward::Encoder enc(
          ctx, libs, t, "test.wi_d2c.route." + std::to_string(++route_id));
      enc.profile.context_envelope = env;
      auto ap_b = detail::forward::words(
          {std::uint32_t(cfg.num_attention_heads),
           std::uint32_t(cfg.num_key_value_heads), 256U, t, 128U, env, 64U,
           256U, std::uint32_t(cfg.num_attention_heads) * 256U, 256U,
           std::uint32_t(cfg.num_key_value_heads) * 256U,
           std::uint32_t(cfg.num_key_value_heads) * 256U,
           std::uint32_t(cfg.num_attention_heads) * 256U, 256U});
      (void)detail::forward::emit_qwen4_sparse_attention_hd256(
          enc, cfg, t, kv_mode, dref, dref, dref, dref, dref, dref, dref, sdref,
          sdref, sdref, std::move(ap_b), 3U, 4U, 80U, true, dref, false, false,
          true, false, {}, {}, false, false, true, tree ? dref : detail::forward::Ref{});
      return enc.finish(false);
    };

    {
      ScopedEnv rb("OMLX_M5_DISABLE_Q4_S10_ATTN_1SPLIT", nullptr);
      ScopedEnv me("OMLX_M5_Q4_S10_ATTN_1SPLIT_MAX_ENV", nullptr);
      auto p_def = route_attn(cfg35, 4U, 512U, 0U, false);
      require(p_def.attention_kernel ==
                      "qwen4_sparse_attention_gqa8_mma_split_partial_bf16_f32_hd256" &&
                  !p_def.attention_merge_kernel.empty(),
              "WI-D2c default must keep 2-pass split_partial + split_merge at T=4 env=512");
    }
    {
      ScopedEnv rb("OMLX_M5_DISABLE_Q4_S10_ATTN_1SPLIT", nullptr);
      ScopedEnv me("OMLX_M5_Q4_S10_ATTN_1SPLIT_MAX_ENV", "512");
      auto p_d = route_attn(cfg35, 4U, 512U, 0U, false);
      require(p_d.attention_kernel ==
                      "qwen4_sparse_attention_gqa8_mma_direct_bf16_f32_hd256" &&
                  p_d.attention_merge_kernel.empty() && p_d.split_count == 1U,
              "WI-D2c opt-in expected direct BF16 kernel at T=4 env=512");
      auto p_dt = route_attn(cfg35, 4U, 512U, 2U, true);
      require(p_dt.attention_kernel ==
                      "qwen4_sparse_attention_gqa8_mma_direct_tree_affine4_planar_hd256" &&
                  p_dt.attention_merge_kernel.empty(),
              "WI-D2c opt-in expected direct tree Affine4 kernel at T=4 env=512");
      auto p_fn = route_attn(cfg_fn, 4U, 512U, 2U, false);
      require(p_fn.attention_kernel.find("gqa8_mma_direct") == std::string::npos,
              "WI-D2c must isolate Flash-Next from gqa8_mma_direct");
    }
    {
      ScopedEnv rb("OMLX_M5_DISABLE_Q4_S10_ATTN_1SPLIT", "1");
      ScopedEnv me("OMLX_M5_Q4_S10_ATTN_1SPLIT_MAX_ENV", "512");
      auto p_off = route_attn(cfg35, 4U, 512U, 0U, false);
      require(p_off.attention_kernel ==
                      "qwen4_sparse_attention_gqa8_mma_split_partial_bf16_f32_hd256" &&
                  !p_off.attention_merge_kernel.empty(),
              "WI-D2c rollback must restore 2-pass split_partial + split_merge");
    }
  }
  std::cout << "[PASS] test_wi_d2c_gqa8_direct_and_single_split_merge\n";
}

int main(int argc, char **argv) {
  if (argc < 3) {
    std::cerr << "Usage: omlx_m5_qwen4_tree_tests <fixture_dir> <metallib_dir>\n";
    return 2;
  }
  const std::filesystem::path fixture_dir = argv[1];
  const std::filesystem::path libs = argv[2];
  test_qwen4_verify_budget();
  test_q4_build_hybrid_tree16(libs);
  test_q4_build_hybrid_tree16_r6_envelope(libs);
  test_tree_option_a_sampling(libs);
  test_wi_d2a_exact_rope_table_and_long_pos(libs);
  test_wi_d2b_tree_shard_select_exact(libs);
  test_wi_d2c_gqa8_direct_and_single_split_merge(libs);
  test_qwen4_tree_forward_and_deferred_gdn(fixture_dir, libs, "bf16", 2e-2F);
  test_qwen4_tree_forward_and_deferred_gdn(fixture_dir, libs, "affine4_g128",
                                           0.15F);
  return 0;
}
