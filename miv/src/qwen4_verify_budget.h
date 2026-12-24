#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <span>

#include "../kernels/spec_tree_shared.h"

namespace omlx::m5 {

// [MODEL:Qwen4-35B-A3B] Stage 5.5 (P0-Tree): Deterministic MoE VerifyBudget.
// Step 3.3 R3B enables dynamic AUTO width selection over {4, 6, 8, 12, 16}
// using exact Splash capped damped-Newton logistic calibration + empirical M5 Ultra
// post-R3B step-cost table + deterministic committed-history copy-streak fast-path
// (zero wall-clock jitter; T=0 and fixed-seed 0-bit deterministic).
// Override with OMLX_M5_Q4_TREE_FIXED_W in {4, 6, 8, 12, 16}.
class Qwen4VerifyBudget final {
public:
  static constexpr std::array<std::uint32_t, 5> kWidths = {4U, 6U, 8U, 12U, 16U};
  static constexpr std::size_t kMaxObs = 4096U;
  static constexpr double kGreedySlopePrior = 0.70;
  static constexpr std::array<double, 8> kGreedyInterceptPrior = {
      0.0, 0.0, -0.35, -0.80, -0.75, -0.75, -0.85, -0.45};
  static constexpr double kSampledSlopePrior = 0.70;
  static constexpr std::array<double, 8> kSampledInterceptPrior = {
      0.0, 0.0, -0.35, -0.80, -0.75, -0.75, -0.85, -0.45};
  static constexpr double kSlopePrecision = 50.0;
  static constexpr double kInterceptPrecision = 4.0;
  static constexpr double kEwmaAlpha = 0.25;
  // [MODEL:Muse-Glimmer-1.5-30B] Stage 5.5 (Step 3.2): Smooth monotonic prior
  // across native block_size=16 draft positions 1..15 (pos 0 unused).
  static constexpr double kMuseSlopePrior = 0.85;
  static constexpr std::array<double, 16> kMuseInterceptPrior = {
      0.0,   0.0,   -0.18, -0.32, -0.44, -0.54, -0.62, -0.68,
      -0.74, -0.80, -0.86, -0.92, -0.98, -1.04, -1.10, -1.16};

  struct CalibState {
    double slope = kGreedySlopePrior;
    std::array<double, 16> intercepts{};
    struct Obs {
      double logit_q = 0.0;
      float cap = 1.0F;
      std::uint8_t pos = 1;
      std::uint8_t accepted = 0;
    };
    std::array<Obs, kMaxObs> ring{};
    std::size_t count = 0;
    std::size_t head = 0;
    std::uint32_t rounds_since_fit = 0;
    std::uint32_t total_rounds = 0;
    std::array<double, 5> ewma_al{};
    bool ewma_init = false;
  };

  Qwen4VerifyBudget() {
    reset();
    load_env();
  }

  void configure_muse_dense_b16(bool enabled) noexcept {
    dense_b16_mode_ = enabled;
    reset();
  }

  void reset() noexcept {
    greedy_ = CalibState{};
    sampled_ = CalibState{};
    if (dense_b16_mode_) {
      greedy_.slope = kMuseSlopePrior;
      greedy_.intercepts = kMuseInterceptPrior;
      sampled_.slope = kMuseSlopePrior;
      sampled_.intercepts = kMuseInterceptPrior;
    } else {
      greedy_.slope = kGreedySlopePrior;
      sampled_.slope = kSampledSlopePrior;
      for (std::size_t i = 0; i < 8; ++i) {
        greedy_.intercepts[i] = kGreedyInterceptPrior[i];
        sampled_.intercepts[i] = kSampledInterceptPrior[i];
      }
      for (std::size_t i = 8; i < 16; ++i) {
        greedy_.intercepts[i] = kGreedyInterceptPrior[7];
        sampled_.intercepts[i] = kSampledInterceptPrior[7];
      }
    }
  }

  [[nodiscard]] const CalibState &state_for(bool greedy) const noexcept {
    return greedy ? greedy_ : sampled_;
  }

  void fill_build_params(bool greedy,
                         Qwen4HybridTreeBuildParams &out) const noexcept {
    const CalibState &st = state_for(greedy);
    out.calib_slope = static_cast<float>(st.slope);
    for (std::size_t i = 0; i < 8; ++i) {
      out.calib_intercepts[i] = static_cast<float>(st.intercepts[i]);
    }
  }

  void fill_muse_intercepts(bool greedy, float out[16]) const noexcept {
    const CalibState &st = state_for(greedy);
    for (std::size_t i = 0; i < 16; ++i) {
      out[i] = static_cast<float>(st.intercepts[i]);
    }
  }

  [[nodiscard]] static float suffix_prior_weight(
      bool greedy, float temp, std::uint32_t match_order) noexcept {
    const bool eff_greedy = greedy || (temp <= 0.0F);
    if (eff_greedy || temp <= 0.25F) {
      if (match_order < 4U) {
        return 0.0F;
      }
      if (match_order < 8U) {
        return 0.55F;
      }
      if (match_order < 12U) {
        return 0.75F;
      }
      if (match_order < 16U) {
        return 0.985F;
      }
      return 0.992F;
    }
    if (match_order < 6U) {
      return 0.0F;
    }
    if (match_order < 12U) {
      return 0.35F;
    }
    return (match_order < 16U) ? 0.55F : 0.75F;
  }

  void configure_silicon(std::uint32_t gpu_cores,
                         double bandwidth_scale_vs_ultra,
                         double compute_scale_vs_ultra = 0.0) noexcept {
    gpu_cores_ = std::max<std::uint32_t>(8U, gpu_cores);
    bandwidth_scale_vs_ultra_ =
        std::clamp(bandwidth_scale_vs_ultra, 0.10, 2.0);
    compute_scale_vs_ultra_ =
        (compute_scale_vs_ultra > 0.0)
            ? std::clamp(compute_scale_vs_ultra, 0.08, 2.0)
            : std::clamp(double(gpu_cores_) / 80.0, 0.08, 2.0);
  }

  [[nodiscard]] double scaled_step_cost_ms(
      std::uint32_t w, std::uint32_t context_tokens) const noexcept {
    const double base = step_cost_ms(w, context_tokens);
    if (gpu_cores_ >= 72U &&
        std::abs(bandwidth_scale_vs_ultra_ - 1.0) < 1e-6 &&
        std::abs(compute_scale_vs_ultra_ - 1.0) < 1e-6) {
      return base;
    }
    constexpr double kFixedMs = 1.20;
    const double alpha_c = (w <= 4U) ? 0.18
                           : (w <= 6U) ? 0.22
                           : (w <= 8U) ? 0.26
                           : (w <= 12U) ? 0.38
                                        : 0.45;
    return kFixedMs +
           std::max(0.0, base - kFixedMs) *
               ((1.0 - alpha_c) / bandwidth_scale_vs_ultra_ +
                alpha_c / compute_scale_vs_ultra_);
  }

  [[nodiscard]] static double step_cost_ms(std::uint32_t w,
                                           std::uint32_t context_tokens) noexcept {
    const bool sparse = (context_tokens > 2048U);
    switch (w) {
    case 4U:
      return sparse ? 9.15 : 8.72;
    case 6U:
      return sparse ? 10.05 : 9.60;
    case 8U:
      return sparse ? 10.83 : 10.45;
    case 12U:
      return sparse ? 12.75 : 12.30;
    default:
      return sparse ? 14.56 : 14.15;
    }
  }

  [[nodiscard]] std::uint32_t choose_width(
      bool greedy, std::uint32_t context_tokens,
      std::uint32_t max_w = 16U,
      std::uint32_t pld_match_order = 0U,
      std::uint32_t pld_count = 0U,
      float temp = 0.0F) const noexcept {
    if (fixed_width_ != 0U) {
      return clamp_supported_width(fixed_width_, max_w);
    }
    const std::uint32_t eff_max = std::min(max_w, 16U);
    if (pld_match_order >= 12U && pld_count >= 12U &&
        (greedy || temp <= 0.25F)) {
      return clamp_supported_width(16U, eff_max);
    }
    const CalibState &st = state_for(greedy);
    if (!st.ewma_init || st.total_rounds < 4U) {
      return clamp_supported_width(8U, eff_max);
    }
    std::array<double, 5> rates{};
    std::size_t best_idx = 2U; // W=8 baseline
    if (kWidths[best_idx] > eff_max) {
      best_idx = 0U;
      for (std::size_t wi = 0; wi < 5U; ++wi) {
        if (kWidths[wi] <= eff_max) {
          best_idx = wi;
        }
      }
    }
    for (std::size_t wi = 0; wi < 5U; ++wi) {
      if (kWidths[wi] <= eff_max) {
        rates[wi] =
            st.ewma_al[wi] / scaled_step_cost_ms(kWidths[wi], context_tokens);
      }
    }
    const double rate8 = (8U <= eff_max) ? rates[2] : 0.0;
    std::size_t chosen = best_idx;
    double chosen_rate = rates[best_idx];
    for (std::size_t wi = 0; wi < 5U; ++wi) {
      const std::uint32_t w = kWidths[wi];
      if (w > eff_max || wi == best_idx) {
        continue;
      }
      double req = chosen_rate;
      if (8U <= eff_max) {
        if (w < 8U && (greedy || temp <= 0.25F)) {
          req = std::max(req, rate8 * 1.02);
        } else if (w == 12U) {
          req = std::max(req, rate8 * 1.02);
        } else if (w == 16U) {
          req = std::max(req, rate8 * 1.03);
        }
      }
      if (rates[wi] > req) {
        chosen = wi;
        chosen_rate = rates[wi];
      }
    }
    return kWidths[chosen];
  }

  // Record accepted/rejected outcomes from verified tree edges and update
  // historical logistic calibration + counterfactual EWMA E[AL(W)].
  void observe_round(bool greedy, std::uint32_t used_width,
                     std::span<const SpecTreeRow> rows,
                     std::span<const Qwen4TreeNodeObs> obs,
                     std::span<const std::uint32_t> accepted_path) noexcept {
    CalibState &st = greedy ? greedy_ : sampled_;
    const std::size_t n_rows =
        std::min<std::size_t>({rows.size(), obs.size(), 16U});
    if (n_rows == 0) {
      return;
    }

    std::array<bool, 16> on_accepted_prefix{};
    for (std::uint32_t slot : accepted_path) {
      if (slot < n_rows) {
        on_accepted_prefix[slot] = true;
      }
    }
    std::array<std::uint32_t, 16> accepted_child_of{};
    accepted_child_of.fill(0xFFFFFFFFu);
    for (std::size_t idx = 1; idx < accepted_path.size(); ++idx) {
      const std::uint32_t child = accepted_path[idx];
      const std::uint32_t parent = accepted_path[idx - 1];
      if (parent < 16U && child < 16U) {
        accepted_child_of[parent] = child;
      }
    }

    const std::size_t verified_n = std::min<std::size_t>(used_width, n_rows);
    for (std::size_t r = 1; r < verified_n; ++r) {
      if ((obs[r].pos_and_flags & 0x80000000u) == 0u) {
        continue;
      }
      const std::uint32_t cand_idx = (obs[r].pos_and_flags >> 16U) & 0x1Fu;
      if (obs[r].q_prob < 0.0F || cand_idx >= 20U) {
        continue;
      }
      const std::uint32_t parent = rows[r].parent;
      if (parent >= verified_n || !on_accepted_prefix[parent]) {
        continue;
      }
      const std::uint32_t acc_child = accepted_child_of[parent];
      if (acc_child != 0xFFFFFFFFu) {
        if (greedy) {
          if (acc_child < r) {
            continue;
          }
        } else if (acc_child < n_rows) {
          const std::uint32_t acc_cand =
              (obs[acc_child].pos_and_flags >> 16U) & 0x1Fu;
          if (acc_cand < 20U) {
            const std::uint32_t r_draw = (obs[r].pos_and_flags >> 21U) & 0x7U;
            const std::uint32_t a_draw =
                (obs[acc_child].pos_and_flags >> 21U) & 0x7U;
            if (r_draw > a_draw || (r_draw == a_draw && acc_child < r)) {
              continue;
            }
          }
        }
      }
      const std::uint32_t pos = obs[r].pos_and_flags & 0x1Fu;
      const std::uint32_t max_pos = dense_b16_mode_ ? 15U : 7U;
      if (pos < 1U || pos > max_pos) {
        continue;
      }
      const double q =
          std::clamp(static_cast<double>(obs[r].q_prob), 1e-5, 1.0 - 1e-5);
      const double lq = std::log(q / (1.0 - q));
      const float cap = std::clamp(obs[r].cap, 0.0F, 1.0F);
      const std::uint8_t acc = (acc_child == r) ? 1 : 0;
      st.ring[st.head] =
          CalibState::Obs{lq, cap, static_cast<std::uint8_t>(pos), acc};
      st.head = (st.head + 1U) % kMaxObs;
      if (st.count < kMaxObs) {
        ++st.count;
      }
    }

    ++st.total_rounds;
    ++st.rounds_since_fit;
    if (st.count >= 24U &&
        (st.total_rounds == 8U || st.total_rounds == 16U ||
         (st.total_rounds >= 32U && st.rounds_since_fit >= 32U))) {
      refit_logistic(greedy, st);
      st.rounds_since_fit = 0U;
    }

    std::array<double, 5> expected_al{};
    expected_al.fill(1.0);
    std::array<double, 16> node_prob{};
    node_prob[0] = 1.0;
    for (std::size_t r = 1; r < n_rows; ++r) {
      if ((obs[r].pos_and_flags & 0x80000000u) == 0u) {
        continue;
      }
      const std::uint32_t parent = rows[r].parent;
      if (parent >= r) {
        continue;
      }
      const double raw_est =
          std::clamp(static_cast<double>(obs[r].estimate), 0.0, 1.0);
      const double cap =
          std::clamp(static_cast<double>(obs[r].cap), 0.0, 1.0);
      const double own = std::min(raw_est, cap);
      const double p_r = node_prob[parent] * own;
      node_prob[r] = p_r;
      for (std::size_t wi = 0; wi < 5; ++wi) {
        if (r < kWidths[wi]) {
          expected_al[wi] += p_r;
        }
      }
    }
    if (!st.ewma_init) {
      st.ewma_al = expected_al;
      st.ewma_init = true;
    } else {
      for (std::size_t wi = 0; wi < 5; ++wi) {
        st.ewma_al[wi] += kEwmaAlpha * (expected_al[wi] - st.ewma_al[wi]);
      }
    }
  }

  [[nodiscard]] static std::uint32_t
  clamp_supported_width(std::uint32_t w, std::uint32_t max_w = 16U) noexcept {
    std::uint32_t best = 4U;
    for (std::uint32_t cw : kWidths) {
      if (cw <= max_w && cw <= w) {
        best = cw;
      }
    }
    return best;
  }

private:
  static double sigmoid(double x) noexcept {
    if (x >= 0.0) {
      const double z = std::exp(-x);
      return 1.0 / (1.0 + z);
    }
    const double z = std::exp(x);
    return z / (1.0 + z);
  }

  static double logit_clamped(double p) noexcept {
    p = std::clamp(p, 1.0e-6, 1.0 - 1.0e-6);
    return std::log(p / (1.0 - p));
  }

  static bool is_capped(double cap, double z) noexcept {
    return cap < 1.0 && z > logit_clamped(cap);
  }

  static double objective(const CalibState &st, const double theta[16],
                          const double prior[16], int dim) noexcept {
    double val = 0.0;
    for (std::size_t idx = 0; idx < st.count; ++idx) {
      const auto &ob = st.ring[idx];
      const int p = int(ob.pos);
      if (p < 1 || p >= dim) {
        continue;
      }
      const double z = theta[0] * ob.logit_q + theta[p];
      if (is_capped(static_cast<double>(ob.cap), z)) {
        const double c =
            std::clamp(static_cast<double>(ob.cap), 1.0e-6, 1.0 - 1.0e-6);
        val -= ob.accepted ? std::log(c) : std::log1p(-c);
        continue;
      }
      const double margin = ob.accepted ? z : -z;
      val += (margin > 0.0) ? std::log1p(std::exp(-margin))
                            : (-margin + std::log1p(std::exp(margin)));
    }
    for (int i = 0; i < dim; ++i) {
      const double prec = (i == 0) ? kSlopePrecision : kInterceptPrecision;
      const double d = theta[i] - prior[i];
      val += 0.5 * prec * d * d;
    }
    return val;
  }

  void refit_logistic(bool greedy, CalibState &st) noexcept {
    const int dim = dense_b16_mode_ ? 16 : 8;
    const double s0 = dense_b16_mode_
                          ? kMuseSlopePrior
                          : (greedy ? kGreedySlopePrior : kSampledSlopePrior);
    double prior[16]{};
    prior[0] = s0;
    double theta[16]{};
    theta[0] = st.slope;
    for (int j = 1; j < dim; ++j) {
      prior[j] = dense_b16_mode_
                     ? kMuseInterceptPrior[std::size_t(j)]
                     : (greedy ? kGreedyInterceptPrior[std::size_t(j)]
                               : kSampledInterceptPrior[std::size_t(j)]);
      theta[j] = st.intercepts[std::size_t(j)];
    }

    double current = objective(st, theta, prior, dim);
    for (int iter = 0; iter < 16; ++iter) {
      double H[16][16]{};
      double g[16]{};

      for (std::size_t idx = 0; idx < st.count; ++idx) {
        const auto &ob = st.ring[idx];
        const int p = int(ob.pos);
        if (p < 1 || p >= dim) {
          continue;
        }
        const double z = theta[0] * ob.logit_q + theta[p];
        if (is_capped(static_cast<double>(ob.cap), z)) {
          continue;
        }
        const double sig = sigmoid(z);
        const double residual = sig - (ob.accepted ? 1.0 : 0.0);
        const double weight = sig * (1.0 - sig);
        g[0] += residual * ob.logit_q;
        g[p] += residual;
        H[0][0] += weight * ob.logit_q * ob.logit_q;
        H[0][p] += weight * ob.logit_q;
        H[p][0] += weight * ob.logit_q;
        H[p][p] += weight;
      }

      for (int j = 0; j < dim; ++j) {
        const double prec = (j == 0) ? kSlopePrecision : kInterceptPrecision;
        g[j] += prec * (theta[j] - prior[j]);
        H[j][j] += prec;
      }

      double A[16][17]{};
      for (int r = 0; r < dim; ++r) {
        for (int c = 0; c < dim; ++c) {
          A[r][c] = H[r][c];
        }
        A[r][dim] = g[r];
      }
      bool ok = true;
      for (int col = 0; col < dim; ++col) {
        int piv = col;
        for (int r = col + 1; r < dim; ++r) {
          if (std::abs(A[r][col]) > std::abs(A[piv][col])) {
            piv = r;
          }
        }
        if (std::abs(A[piv][col]) < 1e-12) {
          ok = false;
          break;
        }
        if (piv != col) {
          for (int c = col; c <= dim; ++c) {
            std::swap(A[piv][c], A[col][c]);
          }
        }
        const double inv = 1.0 / A[col][col];
        for (int c = col; c <= dim; ++c) {
          A[col][c] *= inv;
        }
        for (int r = 0; r < dim; ++r) {
          if (r == col) {
            continue;
          }
          const double f = A[r][col];
          for (int c = col; c <= dim; ++c) {
            A[r][c] -= f * A[col][c];
          }
        }
      }
      if (!ok) {
        break;
      }
      double next[16]{};
      double scale = 1.0;
      double next_obj = current;
      bool moved = false;
      for (int halving = 0; halving < 30 && !moved; ++halving, scale *= 0.5) {
        for (int i = 0; i < dim; ++i) {
          next[i] = theta[i] - scale * A[i][dim];
        }
        next[0] = std::clamp(next[0], 0.10, 4.0);
        for (int i = 1; i < dim; ++i) {
          next[i] = std::clamp(next[i], -4.0, 4.0);
        }
        next_obj = objective(st, next, prior, dim);
        moved = (next_obj <= current);
      }
      if (!moved) {
        break;
      }
      double largest = 0.0;
      for (int i = 0; i < dim; ++i) {
        largest = std::max(largest, std::abs(next[i] - theta[i]));
        theta[i] = next[i];
      }
      current = next_obj;
      if (largest < 1.0e-7) {
        break;
      }
    }
    st.slope = theta[0];
    for (int j = 1; j < dim; ++j) {
      st.intercepts[std::size_t(j)] = theta[j];
    }
  }

  void load_env() noexcept {
    if (const char *v = std::getenv("OMLX_M5_Q4_TREE_FIXED_W")) {
      const unsigned long w = std::strtoul(v, nullptr, 10);
      if (w == 4 || w == 6 || w == 8 || w == 12 || w == 16) {
        fixed_width_ = static_cast<std::uint32_t>(w);
      }
    }
  }

  CalibState greedy_{};
  CalibState sampled_{};
  bool dense_b16_mode_ = false;
  std::uint32_t fixed_width_ = 0U;
  std::uint32_t gpu_cores_ = 80U;
  double bandwidth_scale_vs_ultra_ = 1.0;
  double compute_scale_vs_ultra_ = 1.0;
};

} // namespace omlx::m5
