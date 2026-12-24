#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace omlx::m5::detail {

// [MODEL:DeepSeek-V4.1-Flash] Deterministic 3-gram suffix lookup proposer
// (aligned with oMLX ContextCopy / TensorFold SuffixLookupProposer).
// Zero clock reads; stays strictly within the DeepSeek-V4.1 rows<=8 fast
// verify envelope (narrow=5 / vlen=6, verbatim wide=7 / vlen=8).
class Dsv41ContextCopy {
public:
  static constexpr std::uint32_t kKeyBits = 20U;
  static constexpr std::uint64_t kKeyMask = (1ULL << kKeyBits) - 1ULL;
  static constexpr std::uint32_t kMaxTokenExclusive = (1U << kKeyBits);

  static constexpr std::uint32_t kEnterMatch = 12U;
  static constexpr std::uint32_t kMaxMatch = 64U;
  static constexpr std::uint32_t kCandidates = 32U;
  static constexpr std::uint32_t kMinCopy = 2U;
  static constexpr std::uint32_t kNarrowCopy = 5U;
  static constexpr std::uint32_t kWideCopy = 7U;
  static constexpr std::uint32_t kWideMatch = 24U;
  static constexpr std::uint32_t kMissesBeforeQuiet = 4U;
  static constexpr std::uint32_t kQuietCycles = 8U;

  struct Config {
    std::uint32_t enter_match = kEnterMatch;
    std::uint32_t max_match = kMaxMatch;
    std::uint32_t candidates = kCandidates;
    std::uint32_t min_copy = kMinCopy;
    std::uint32_t narrow_copy = kNarrowCopy;
    std::uint32_t wide_copy = kWideCopy;
    std::uint32_t wide_match = kWideMatch;
    std::uint32_t misses_before_quiet = kMissesBeforeQuiet;
    std::uint32_t quiet_cycles = kQuietCycles;
  };

  struct Proposal {
    std::vector<std::int32_t> tokens;
    std::uint32_t match_len = 0U;
    bool is_wide = false;
  };

  Dsv41ContextCopy() = default;
  explicit Dsv41ContextCopy(Config cfg) : cfg_(cfg) {}

  void reset() {
    ids_.clear();
    sorted_keys_.clear();
    sorted_ends_.clear();
    recent_.clear();
    misses_ = 0U;
    quiet_ = 0U;
    wide_armed_ = false;
  }

  // Ensures the index matches `history` exactly.
  // Normal consecutive rounds are O(1); first call / re-entry / fallback
  // bulk-rebuilds the sorted 3-gram prompt index once.
  bool init_or_sync(std::span<const std::int32_t> history) {
    const bool matches =
        (ids_.size() == history.size()) &&
        (ids_.empty() || ids_.back() == history.back());
    if (matches) {
      return false;
    }
    rebuild(history);
    return true;
  }

  void append_committed(std::span<const std::int32_t> committed) {
    for (std::int32_t tok : committed) {
      ids_.push_back(tok);
      const std::size_t end = ids_.size() - 1U;
      if (end >= 2U) {
        std::uint64_t key = 0ULL;
        if (make_key(ids_[end - 2U], ids_[end - 1U], tok, key)) {
          recent_[key].push_back(static_cast<std::uint32_t>(end));
        }
      }
    }
  }

  [[nodiscard]] Proposal propose(std::uint32_t narrow_limit,
                                 std::uint32_t wide_limit) {
    if (quiet_ > 0U) {
      --quiet_;
      return {};
    }
    const std::size_t n = ids_.size();
    if (narrow_limit < cfg_.min_copy || n <= cfg_.enter_match || n < 3U) {
      return {};
    }
    std::uint64_t key = 0ULL;
    if (!make_key(ids_[n - 3U], ids_[n - 2U], ids_[n - 1U], key)) {
      return {};
    }

    const std::uint32_t tail = static_cast<std::uint32_t>(n - 1U);
    const std::uint32_t cand_cap = std::max(1U, cfg_.candidates);
    std::uint32_t cands_seen = 0U;
    std::int64_t best_end = -1;
    std::uint32_t best_len = 0U;

    auto eval_candidate = [&](std::uint32_t end) {
      if (end >= tail || cands_seen >= cand_cap) {
        return;
      }
      ++cands_seen;
      std::uint32_t length = 3U;
      const std::uint32_t max_possible =
          std::min<std::uint32_t>(cfg_.max_match, end + 1U);
      while (length < max_possible &&
             ids_[end - length] == ids_[tail - length]) {
        ++length;
      }
      // Candidates are visited newest-first; strict `>` keeps newest on ties.
      if (length > best_len) {
        best_end = static_cast<std::int64_t>(end);
        best_len = length;
      }
    };

    if (const auto it = recent_.find(key); it != recent_.end()) {
      const auto &bucket = it->second;
      for (auto rit = bucket.rbegin(); rit != bucket.rend() && cands_seen < cand_cap; ++rit) {
        eval_candidate(*rit);
        if (best_len >= cfg_.max_match) {
          break;
        }
      }
    }

    if (cands_seen < cand_cap && best_len < cfg_.max_match &&
        !sorted_keys_.empty()) {
      const auto range = std::equal_range(sorted_keys_.begin(), sorted_keys_.end(), key);
      const std::size_t lo = static_cast<std::size_t>(range.first - sorted_keys_.begin());
      const std::size_t hi = static_cast<std::size_t>(range.second - sorted_keys_.begin());
      for (std::size_t idx = hi; idx > lo && cands_seen < cand_cap;) {
        --idx;
        eval_candidate(sorted_ends_[idx]);
        if (best_len >= cfg_.max_match) {
          break;
        }
      }
    }

    if (best_end < 0 || best_len < cfg_.enter_match) {
      return {};
    }

    const bool verbatim_wide =
        wide_armed_ && (best_len >= cfg_.wide_match) &&
        (wide_limit > narrow_limit) && (cfg_.wide_copy > cfg_.narrow_copy);
    const std::uint32_t take =
        verbatim_wide ? std::min(wide_limit, cfg_.wide_copy)
                      : std::min(narrow_limit, cfg_.narrow_copy);
    const std::size_t start = static_cast<std::size_t>(best_end) + 1U;
    if (start >= n) {
      return {};
    }
    const std::size_t stop = std::min(n, start + static_cast<std::size_t>(take));
    if (stop - start < cfg_.min_copy) {
      return {};
    }

    Proposal out;
    out.tokens.assign(ids_.begin() + static_cast<std::ptrdiff_t>(start),
                      ids_.begin() + static_cast<std::ptrdiff_t>(stop));
    out.match_len = best_len;
    out.is_wide = verbatim_wide && (out.tokens.size() > narrow_limit);
    return out;
  }

  void observe(std::uint32_t accepted, std::uint32_t drafted) noexcept {
    wide_armed_ = (drafted > 0U && accepted == drafted);
    if (accepted > 0U) {
      misses_ = 0U;
      return;
    }
    ++misses_;
    if (misses_ >= cfg_.misses_before_quiet) {
      misses_ = 0U;
      quiet_ = cfg_.quiet_cycles;
    }
  }

  [[nodiscard]] std::size_t size() const noexcept { return ids_.size(); }
  [[nodiscard]] bool is_quiet() const noexcept { return quiet_ > 0U; }

private:
  [[nodiscard]] static bool make_key(std::int32_t a, std::int32_t b,
                                     std::int32_t c,
                                     std::uint64_t &out_key) noexcept {
    if (a < 0 || b < 0 || c < 0) {
      return false;
    }
    const std::uint32_t ua = static_cast<std::uint32_t>(a);
    const std::uint32_t ub = static_cast<std::uint32_t>(b);
    const std::uint32_t uc = static_cast<std::uint32_t>(c);
    if (ua >= kMaxTokenExclusive || ub >= kMaxTokenExclusive ||
        uc >= kMaxTokenExclusive) {
      return false;
    }
    out_key = ((static_cast<std::uint64_t>(ua) & kKeyMask) << (2U * kKeyBits)) |
              ((static_cast<std::uint64_t>(ub) & kKeyMask) << kKeyBits) |
              (static_cast<std::uint64_t>(uc) & kKeyMask);
    return true;
  }

  void rebuild(std::span<const std::int32_t> history) {
    ids_.assign(history.begin(), history.end());
    recent_.clear();
    sorted_keys_.clear();
    sorted_ends_.clear();
    if (history.size() < 3U) {
      return;
    }
    const std::size_t m = history.size() - 2U;
    std::vector<std::pair<std::uint64_t, std::uint32_t>> entries;
    entries.reserve(m);
    for (std::size_t i = 0; i < m; ++i) {
      std::uint64_t key = 0ULL;
      if (make_key(history[i], history[i + 1U], history[i + 2U], key)) {
        entries.emplace_back(key, static_cast<std::uint32_t>(i + 2U));
      }
    }
    std::stable_sort(
        entries.begin(), entries.end(),
        [](const auto &lhs, const auto &rhs) { return lhs.first < rhs.first; });
    sorted_keys_.reserve(entries.size());
    sorted_ends_.reserve(entries.size());
    for (const auto &e : entries) {
      sorted_keys_.push_back(e.first);
      sorted_ends_.push_back(e.second);
    }
  }

  Config cfg_{};
  std::vector<std::int32_t> ids_;
  std::vector<std::uint64_t> sorted_keys_;
  std::vector<std::uint32_t> sorted_ends_;
  std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> recent_;
  std::uint32_t misses_ = 0U;
  std::uint32_t quiet_ = 0U;
  bool wide_armed_ = false;
};

} // namespace omlx::m5::detail
