#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace omlx::m5 {

// Zero-VRAM, 128 KiB L2-resident 4-way set-associative sliding n-gram drafter.
// Indexes 8-grams across full committed history (1024 sets x 4 ways x 16 B = 64 KiB)
// and 4-grams within the recent 4096-token window (1024 sets x 4 ways x 16 B = 64 KiB).
// Total table footprint: 2048 sets x 4 ways x 16 B = 131,072 B (128 KiB).
class PromptLookupDrafter final {
public:
  static constexpr std::uint32_t kPrimaryN = 8U;
  static constexpr std::uint32_t kFallbackN = 4U;
  static constexpr std::uint32_t kRecent4GramWindow = 4096U;
  static constexpr std::uint32_t kSetsPerOrder = 1024U;
  static constexpr std::uint32_t kWays = 4U;
  static constexpr std::uint32_t kMaxDraft = 7U;

  void reset() noexcept {
    indexed_len_ = 0U;
    tail_hash_ = 0ULL;
    ++generation_;
    if (generation_ == 0U) {
      generation_ = 1U;
      sets8_.fill({});
      sets4_.fill({});
    }
  }

  // Incrementally indexes complete n-grams that have at least one continuation token
  // (end_pos + 1 < tokens.size()), automatically resetting on prefix rewind or divergence.
  void ingest(std::span<const std::uint32_t> tokens) noexcept {
    const std::size_t total = tokens.size();
    if (total < 2U) {
      if (indexed_len_ != 0U) {
        reset();
      }
      return;
    }

    const std::uint32_t target_len =
        static_cast<std::uint32_t>(total - 1U); // last index with a known continuation
    if (target_len < indexed_len_) {
      reset();
    } else if (indexed_len_ > 0U &&
               tail_signature(tokens.first(indexed_len_)) != tail_hash_) {
      reset();
    }

    if (indexed_len_ == target_len) {
      return;
    }

    const std::uint32_t recent_floor =
        (target_len > kRecent4GramWindow) ? (target_len - kRecent4GramWindow)
                                          : 0U;

    for (std::uint32_t end = indexed_len_; end < target_len; ++end) {
      if (end + 1U >= kPrimaryN) {
        const std::uint64_t h8 =
            hash_span(tokens.subspan(end + 1U - kPrimaryN, kPrimaryN));
        insert(sets8_, h8, end);
      }
      if (end + 1U >= kFallbackN && end >= recent_floor) {
        const std::uint64_t h4 =
            hash_span(tokens.subspan(end + 1U - kFallbackN, kFallbackN));
        insert(sets4_, h4, end);
      }
    }

    indexed_len_ = target_len;
    tail_hash_ = tail_signature(tokens.first(indexed_len_));
  }

  // Probes trailing 8-gram (full history), then trailing 4-gram (recent 4096-token window)
  // of committed_tokens, writing 1..max_draft_k exact continuation tokens into out_draft.
  // Returns drafted token count (0 on miss; < 0.4 us miss latency, 0% hash false positives).
  std::uint32_t propose(std::span<const std::uint32_t> committed_tokens,
                        std::uint32_t max_draft_k,
                        std::vector<std::uint32_t> &out_draft) {
    out_draft.clear();
    if (max_draft_k == 0U || committed_tokens.size() < kFallbackN + 1U) {
      return 0U;
    }

    ingest(committed_tokens);
    const std::uint32_t limit_k = std::min<std::uint32_t>(max_draft_k, kMaxDraft);

    if (committed_tokens.size() >= kPrimaryN + 1U) {
      const auto query8 = committed_tokens.last(kPrimaryN);
      if (const auto pos = lookup_latest(sets8_, committed_tokens, query8, 0U)) {
        return emit_continuation(committed_tokens, *pos, limit_k, out_draft);
      }
    }

    const std::uint32_t recent_floor =
        (committed_tokens.size() > kRecent4GramWindow)
            ? static_cast<std::uint32_t>(committed_tokens.size() -
                                         kRecent4GramWindow)
            : 0U;
    const auto query4 = committed_tokens.last(kFallbackN);
    if (const auto pos =
            lookup_latest(sets4_, committed_tokens, query4, recent_floor)) {
      return emit_continuation(committed_tokens, *pos, limit_k, out_draft);
    }
    return 0U;
  }

  // Convenience overload when the latest anchor token is not yet appended to committed_tokens.
  std::uint32_t propose(std::span<const std::uint32_t> committed_tokens,
                        std::uint32_t anchor,
                        std::uint32_t max_draft_k,
                        std::vector<std::uint32_t> &out_draft) {
    out_draft.clear();
    if (max_draft_k == 0U || committed_tokens.size() < kFallbackN) {
      return 0U;
    }

    ingest(committed_tokens);
    const std::uint32_t limit_k = std::min<std::uint32_t>(max_draft_k, kMaxDraft);

    if (committed_tokens.size() >= kPrimaryN) {
      std::array<std::uint32_t, kPrimaryN> query8{};
      const std::size_t base = committed_tokens.size() - (kPrimaryN - 1U);
      for (std::uint32_t i = 0U; i < kPrimaryN - 1U; ++i) {
        query8[i] = committed_tokens[base + i];
      }
      query8[kPrimaryN - 1U] = anchor;
      if (const auto pos =
              lookup_latest(sets8_, committed_tokens, std::span(query8), 0U)) {
        return emit_continuation(committed_tokens, *pos, limit_k, out_draft);
      }
    }

    std::array<std::uint32_t, kFallbackN> query4{};
    const std::size_t base4 = committed_tokens.size() - (kFallbackN - 1U);
    for (std::uint32_t i = 0U; i < kFallbackN - 1U; ++i) {
      query4[i] = committed_tokens[base4 + i];
    }
    query4[kFallbackN - 1U] = anchor;
    const std::uint32_t recent_floor =
        (committed_tokens.size() > kRecent4GramWindow)
            ? static_cast<std::uint32_t>(committed_tokens.size() -
                                         kRecent4GramWindow)
            : 0U;
    if (const auto pos = lookup_latest(sets4_, committed_tokens,
                                       std::span(query4), recent_floor)) {
      return emit_continuation(committed_tokens, *pos, limit_k, out_draft);
    }
    return 0U;
  }

  [[nodiscard]] std::uint64_t proposed_tokens() const noexcept {
    return proposed_tokens_;
  }
  [[nodiscard]] std::uint64_t accepted_tokens() const noexcept {
    return accepted_tokens_;
  }
  void record_accepted(std::uint64_t n) noexcept { accepted_tokens_ += n; }

private:
  struct Entry {
    std::uint64_t tag = 0;
    std::uint32_t end_pos = 0;
    std::uint32_t gen = 0;
  };
  static_assert(sizeof(Entry) == 16U);

  using Set = std::array<Entry, kWays>;
  using Table = std::array<Set, kSetsPerOrder>;

  static std::uint64_t hash_span(std::span<const std::uint32_t> s) noexcept {
    std::uint64_t h = 0x9E3779B97F4A7C15ULL ^
                      (static_cast<std::uint64_t>(s.size()) * 0xBF58476D1CE4E5B9ULL);
    for (const std::uint32_t tok : s) {
      h ^= static_cast<std::uint64_t>(tok) + 0x9E3779B97F4A7C15ULL + (h << 6U) +
           (h >> 2U);
    }
    h ^= h >> 30U;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27U;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31U;
    return h | 1ULL;
  }

  static std::uint64_t
  tail_signature(std::span<const std::uint32_t> prefix) noexcept {
    const std::size_t take = std::min<std::size_t>(prefix.size(), kPrimaryN);
    return hash_span(prefix.last(take));
  }

  void insert(Table &table, std::uint64_t h, std::uint32_t end_pos) noexcept {
    auto &set = table[static_cast<std::uint32_t>(h) & (kSetsPerOrder - 1U)];
    const std::uint32_t gen = generation_;
    for (std::uint32_t w = 0U; w < kWays; ++w) {
      if (set[w].gen == gen && set[w].tag == h) {
        for (std::uint32_t j = w; j > 0U; --j) {
          set[j] = set[j - 1U];
        }
        set[0] = Entry{h, end_pos, gen};
        return;
      }
    }
    for (std::uint32_t j = kWays - 1U; j > 0U; --j) {
      set[j] = set[j - 1U];
    }
    set[0] = Entry{h, end_pos, gen};
  }

  [[nodiscard]] std::optional<std::uint32_t>
  lookup_latest(const Table &table,
                std::span<const std::uint32_t> committed,
                std::span<const std::uint32_t> query,
                std::uint32_t min_end_pos) const noexcept {
    const std::uint64_t h = hash_span(query);
    const auto &set = table[static_cast<std::uint32_t>(h) & (kSetsPerOrder - 1U)];
    const std::uint32_t gen = generation_;
    const std::uint32_t n = static_cast<std::uint32_t>(query.size());
    const std::size_t total = committed.size();

    for (std::uint32_t w = 0U; w < kWays; ++w) {
      const Entry e = set[w];
      if (e.gen != gen || e.tag != h) {
        continue;
      }
      if (e.end_pos < min_end_pos || e.end_pos + 1U < n ||
          static_cast<std::size_t>(e.end_pos) + 1U >= total) {
        continue;
      }
      const std::uint32_t start = e.end_pos + 1U - n;
      bool exact = true;
      for (std::uint32_t i = 0U; i < n; ++i) {
        if (committed[start + i] != query[i]) {
          exact = false;
          break;
        }
      }
      if (exact) {
        return e.end_pos;
      }
    }
    return std::nullopt;
  }

  std::uint32_t emit_continuation(std::span<const std::uint32_t> committed,
                                  std::uint32_t end_pos,
                                  std::uint32_t limit_k,
                                  std::vector<std::uint32_t> &out_draft) {
    const std::size_t avail = committed.size() - (static_cast<std::size_t>(end_pos) + 1U);
    const std::uint32_t count =
        static_cast<std::uint32_t>(std::min<std::size_t>(limit_k, avail));
    out_draft.reserve(count);
    for (std::uint32_t i = 0U; i < count; ++i) {
      out_draft.push_back(committed[end_pos + 1U + i]);
    }
    proposed_tokens_ += count;
    return count;
  }

  std::uint32_t generation_ = 1U;
  std::uint32_t indexed_len_ = 0U;
  std::uint64_t tail_hash_ = 0ULL;
  std::uint64_t proposed_tokens_ = 0ULL;
  std::uint64_t accepted_tokens_ = 0ULL;
  Table sets8_{};
  Table sets4_{};

  static_assert(sizeof(sets8_) + sizeof(sets4_) == 131072U);
};

} // namespace omlx::m5
