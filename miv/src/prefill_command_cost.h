#pragma once

// [MODEL:Qwen4-35B-A3B] Stage 6A (WI-S1): Splash 1.9.1-derived online prefill
// command cost model and 64-token aligned dynamic contended chunk slicer.
//
// Models prefill wall/GPU milliseconds as:
//   t(rows, pairs) = fixed + row * rows + pair * pairs
// fitted over recent observations using exponentially decayed least squares
// (kDecay = 0.97, kPriorSamples = 5.0, kMostOverPrice = 2.0) to size contended
// prefill chunks within a target decode gap while keeping chunk sizes >= 64
// (and aligned to 64-token KV-page / S2A BM=64 boundaries).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace omlx::m5 {

struct CommandAttentionReach {
  std::uint32_t full_attention_layers = 0U;
  std::uint32_t window_tokens = 0U;
  std::uint32_t dense_history_tokens = 0U;
  std::uint32_t selected_tokens = 0U;
  std::uint32_t block_tokens = 4U;
  bool include_indexer_pairs = false;
};

[[nodiscard]] inline std::uint64_t
compute_layer_attention_pairs(const CommandAttentionReach &reach,
                              std::uint64_t position,
                              std::uint32_t rows) noexcept {
  if (rows == 0U) {
    return 0ULL;
  }
  const auto causal = [](std::uint64_t first,
                         std::uint64_t count) noexcept -> std::uint64_t {
    return count * first + count * (count + 1ULL) / 2ULL;
  };
  const auto within = [&](std::uint64_t keys) noexcept -> std::uint64_t {
    return position < keys ? std::min<std::uint64_t>(rows, keys - position)
                           : 0ULL;
  };
  if (reach.window_tokens > 0U) {
    const std::uint64_t whole = within(reach.window_tokens);
    return causal(position, whole) +
           (std::uint64_t(rows) - whole) * std::uint64_t(reach.window_tokens);
  }
  if (reach.dense_history_tokens > 0U) {
    const std::uint64_t block = std::max<std::uint64_t>(1ULL, reach.block_tokens);
    const auto tails = [block](std::uint64_t keys) noexcept -> std::uint64_t {
      const std::uint64_t tail = keys % block;
      return (keys / block) * (block * (block - 1ULL) / 2ULL) +
             tail * (tail + 1ULL) / 2ULL;
    };
    const std::uint64_t whole =
        within(std::uint64_t(reach.dense_history_tokens) + block - 1ULL);
    std::uint64_t qsa_pairs =
        causal(position, whole) +
        (std::uint64_t(rows) - whole) * std::uint64_t(reach.selected_tokens) +
        tails(position + rows) - tails(position + whole);
    if (reach.include_indexer_pairs) {
      qsa_pairs += causal(position, rows) / block;
    }
    return qsa_pairs;
  }
  return causal(position, rows);
}

[[nodiscard]] inline std::uint64_t
compute_prefill_attention_pairs(const CommandAttentionReach &reach,
                                std::uint64_t position,
                                std::uint32_t rows) noexcept {
  return std::uint64_t(reach.full_attention_layers) *
         compute_layer_attention_pairs(reach, position, rows);
}

class PrefillCommandCost final {
public:
  static constexpr std::uint32_t kTileRows = 64U;
  static constexpr std::uint32_t kDefaultFloorRows = 512U;
  static constexpr double kDefaultDecodeGapMs = 250.0;
  static constexpr double kDefaultDecodeShare = 0.90;
  static constexpr double kWholeRest = 1.1;
  static constexpr double kDecay = 0.97;
  static constexpr double kPriorSamples = 5.0;
  static constexpr double kMostOverPrice = 2.0;

  struct Line {
    double fixed = 0.0;
    double row = 0.0;
    double pair = 0.0;
    [[nodiscard]] double at(std::uint64_t rows,
                            std::uint64_t pairs) const noexcept {
      return std::max(0.0, fixed + row * double(rows) + pair * double(pairs));
    }
  };

  enum class CutCause : std::uint8_t {
    UnmeasuredFloor,
    Cut,
    Floor,
    Rest,
    HalfRest,
  };

  struct CutDecision {
    std::uint32_t rows = 0U;
    CutCause cause = CutCause::Cut;
  };

  PrefillCommandCost() = default;
  explicit PrefillCommandCost(CommandAttentionReach reach) noexcept
      : reach_(reach) {}

  [[nodiscard]] const CommandAttentionReach &reach() const noexcept {
    return reach_;
  }

  void set_reach(CommandAttentionReach reach) noexcept { reach_ = reach; }

  [[nodiscard]] bool has_observations() const noexcept {
    return sums_[0] > 0.0 && sums_[1] > 0.0;
  }

  [[nodiscard]] std::optional<Line> line() const noexcept {
    const auto [weight, row_sum, pair_sum, time_sum, rows_rows, rows_pairs,
                pairs_pairs, rows_time, pairs_time] = sums_;
    if (weight <= 0.0 || row_sum <= 0.0) {
      return std::nullopt;
    }
    const double rows = row_sum / weight;
    const double pairs = pair_sum / weight;
    const double time = time_sum / weight;
    const double prior =
        kPriorSamples * double(kTileRows) * double(kTileRows) / (rows * rows);
    const double centred = weight - prior;
    const double row_spread = rows_rows - centred * rows * rows;
    const double both = rows_pairs - centred * rows * pairs;
    const double pair_spread = pairs_pairs - (centred - prior) * pairs * pairs;
    const double row_time = rows_time - centred * rows * time;
    const double pair_time = pairs_time - centred * pairs * time;
    if (row_spread <= 1e-12) {
      return Line{.fixed = 0.0, .row = std::max(0.0, time / rows), .pair = 0.0};
    }
    const double det = row_spread * pair_spread - both * both;
    Line out{};
    out.pair = (det > 1e-12)
                   ? std::max((pair_time * row_spread - row_time * both) / det,
                              0.0)
                   : 0.0;
    out.row = std::max((row_time - both * out.pair) / row_spread, 0.0);
    out.fixed = time - out.row * rows - out.pair * pairs;
    return out;
  }

  void observe(std::uint64_t position, std::uint32_t rows, double ms) noexcept {
    if (rows < kTileRows || !(ms > 0.01) || !std::isfinite(ms)) {
      return;
    }
    const std::uint64_t pairs =
        compute_prefill_attention_pairs(reach_, position, rows);
    double t = ms;
    if (const std::optional<Line> fit = line()) {
      const double mean = sums_[3] / sums_[0];
      t = std::min(ms, kMostOverPrice * std::max(fit->at(rows, pairs), mean));
    }
    const double r = double(rows);
    const double p = double(pairs);
    const std::array<double, 9> sample{
        1.0, r, p, t, r * r, r * p, p * p, r * t, p * t};
    for (std::size_t i = 0; i < sums_.size(); ++i) {
      sums_[i] = kDecay * sums_[i] + sample[i];
    }
  }

  [[nodiscard]] double predicted_ms(std::uint64_t position, std::uint32_t rows,
                                    double target_gap_ms,
                                    std::uint32_t floor_rows) const noexcept {
    const double fallback_slope =
        target_gap_ms / double(std::max<std::uint32_t>(kTileRows, floor_rows));
    const Line eff =
        line().value_or(Line{.fixed = 0.0, .row = fallback_slope, .pair = 0.0});
    return eff.at(rows, compute_prefill_attention_pairs(reach_, position, rows));
  }

  [[nodiscard]] std::uint32_t
  rows_within(std::uint64_t position, double target_gap_ms, std::uint32_t most,
              std::uint32_t floor_rows) const noexcept {
    const std::uint32_t tiles = most / kTileRows;
    std::uint32_t first = 1U;
    std::uint32_t last = tiles;
    std::uint32_t found = 0U;
    while (first <= last) {
      const std::uint32_t mid = first + (last - first) / 2U;
      if (predicted_ms(position, mid * kTileRows, target_gap_ms, floor_rows) <=
          target_gap_ms) {
        found = mid;
        first = mid + 1U;
      } else {
        if (mid == 0U) {
          break;
        }
        last = mid - 1U;
      }
    }
    return found * kTileRows;
  }

  [[nodiscard]] CutDecision
  cut_rows(std::uint64_t position, std::uint32_t remaining, std::uint32_t most,
           double target_gap_ms,
           std::uint32_t min_rows = kDefaultFloorRows) const noexcept {
    if (remaining == 0U) {
      return {0U, CutCause::Rest};
    }
    const std::uint32_t eff_most = std::max<std::uint32_t>(kTileRows, most);
    const std::uint32_t floor =
        align_up_64(std::max<std::uint32_t>(kTileRows, min_rows));
    if (remaining <= eff_most && remaining <= floor) {
      return {remaining, CutCause::Rest};
    }
    const std::uint32_t most_aligned =
        (eff_most < remaining)
            ? std::max<std::uint32_t>(kTileRows,
                                        (eff_most / kTileRows) * kTileRows)
            : eff_most;
    const std::uint32_t eff_floor = std::min<std::uint32_t>(floor, most_aligned);
    const std::uint32_t fits =
        rows_within(position, target_gap_ms, most_aligned, eff_floor);
    std::uint32_t unit =
        std::min<std::uint32_t>(std::max<std::uint32_t>(fits, eff_floor),
                                most_aligned);

    auto snap_to_page = [&](std::uint32_t cand) noexcept -> std::uint32_t {
      const std::uint32_t rem_page = std::uint32_t(position % kTileRows);
      if (rem_page == 0U || cand >= remaining) {
        return cand;
      }
      const std::uint32_t to_page = kTileRows - rem_page;
      if (cand >= to_page + kTileRows) {
        const std::uint32_t aligned =
            to_page + ((cand - to_page) / kTileRows) * kTileRows;
        const std::uint32_t clamped = std::clamp<std::uint32_t>(
            aligned, kTileRows, most_aligned);
        if (clamped == remaining || remaining - clamped >= kTileRows) {
          return clamped;
        }
      }
      return cand;
    };

    // 1. Whole rest when remaining fits within eff_most and stays within
    //    kWholeRest of max(target_gap_ms, unit_ms).
    if (remaining <= eff_most) {
      const double unit_ms =
          predicted_ms(position, unit, target_gap_ms, eff_floor);
      const double rest_ms =
          predicted_ms(position, remaining, target_gap_ms, eff_floor);
      if (rest_ms <= kWholeRest * std::max(target_gap_ms, unit_ms)) {
        return {remaining, CutCause::Rest};
      }
    }

    // 2. Balanced half split when two chunks finish the remaining prompt.
    if (fits > 0U && remaining <= 2U * fits) {
      std::uint32_t half = align_up_64((remaining + 1U) / 2U);
      if (half >= eff_floor && half <= most_aligned && remaining > half &&
          (remaining - half) >= kTileRows) {
        half = snap_to_page(half);
        if (half >= kTileRows && half <= most_aligned &&
            (half == remaining || remaining - half >= kTileRows)) {
          return {half, CutCause::HalfRest};
        }
      }
    }

    // 3. Avoid leaving a tiny < 64-token trailing sliver (keeps S2A BM=64).
    if (unit < remaining && (remaining - unit) < kTileRows) {
      if (remaining <= eff_most) {
        return {remaining, CutCause::Rest};
      }
      if (unit >= eff_floor + kTileRows) {
        unit -= kTileRows;
      }
    }

    // 4. Snap non-final cut to a 64-token KV page boundary when position is
    //    unaligned.
    if (unit < remaining) {
      unit = snap_to_page(unit);
    }

    const CutCause cause = !has_observations()
                               ? CutCause::UnmeasuredFloor
                               : (unit > fits ? CutCause::Floor : CutCause::Cut);
    return {std::min<std::uint32_t>(unit, remaining), cause};
  }

private:
  [[nodiscard]] static constexpr std::uint32_t
  align_up_64(std::uint32_t v) noexcept {
    return ((v + kTileRows - 1U) / kTileRows) * kTileRows;
  }

  CommandAttentionReach reach_{};
  // Decayed sums: {1, R, P, t, RR, RP, PP, Rt, Pt}.
  std::array<double, 9> sums_{};
};

} // namespace omlx::m5
