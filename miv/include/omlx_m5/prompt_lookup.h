#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace omlx::m5 {

// Zero-VRAM multi-order (10-gram -> 6-gram -> 5-gram -> 4-gram) sliding
// prompt-lookup drafter with 8192x4-way set-associative buckets, prompt vs
// generated boundary tracking, branch-aware invariant-stem LCP truncation,
// and a 1024-slot trailing-context lookahead rejection filter.
class PromptLookupDrafter final {
public:
  static constexpr std::uint32_t kLongN = 10U;
  static constexpr std::uint32_t kPrimaryN = 6U;
  static constexpr std::uint32_t kMidN = 5U;
  static constexpr std::uint32_t kFallbackN = 4U;
  static constexpr std::uint32_t kSetsPerOrder = 8192U;
  static constexpr std::uint32_t kWays = 4U;
  static constexpr std::uint32_t kPositionsPerBucket = 4U;
  static constexpr std::uint32_t kRejectSlots = 1024U;
  static constexpr std::uint32_t kRejectTokensPerSlot = 4U;
  static constexpr std::uint32_t kMaxDraft = 23U;

  struct DraftProposal {
    std::uint32_t count = 0U;
    std::uint32_t raw_count = 0U;
    std::uint32_t matched_order = 0U;
    bool from_generated = false;
    bool truncated_by_lcp = false;
    std::uint32_t match_end_pos = 0U;
  };

  PromptLookupDrafter() = default;
  ~PromptLookupDrafter() = default;
  PromptLookupDrafter(PromptLookupDrafter &&) noexcept = default;
  PromptLookupDrafter &operator=(PromptLookupDrafter &&) noexcept = default;

  PromptLookupDrafter(const PromptLookupDrafter &other)
      : generation_(other.generation_), indexed_len_(other.indexed_len_),
        prompt_boundary_pos_(other.prompt_boundary_pos_),
        last_match_ngram_order_(other.last_match_ngram_order_),
        last_match_from_generated_(other.last_match_from_generated_),
        tail_hash_(other.tail_hash_), proposed_tokens_(other.proposed_tokens_),
        accepted_tokens_(other.accepted_tokens_),
        storage_(other.storage_ ? std::make_unique<Storage>(*other.storage_)
                                : nullptr) {}

  PromptLookupDrafter &operator=(const PromptLookupDrafter &other) {
    if (this == &other) {
      return *this;
    }
    generation_ = other.generation_;
    indexed_len_ = other.indexed_len_;
    prompt_boundary_pos_ = other.prompt_boundary_pos_;
    last_match_ngram_order_ = other.last_match_ngram_order_;
    last_match_from_generated_ = other.last_match_from_generated_;
    tail_hash_ = other.tail_hash_;
    proposed_tokens_ = other.proposed_tokens_;
    accepted_tokens_ = other.accepted_tokens_;
    storage_ = other.storage_ ? std::make_unique<Storage>(*other.storage_)
                              : nullptr;
    return *this;
  }

  void reset() noexcept {
    indexed_len_ = 0U;
    prompt_boundary_pos_ = 0U;
    tail_hash_ = 0ULL;
    last_match_ngram_order_ = 0U;
    last_match_from_generated_ = false;
    ++generation_;
    if (generation_ == 0U) {
      generation_ = 1U;
      if (storage_) {
        storage_->sets10.fill({});
        storage_->sets6.fill({});
        storage_->sets5.fill({});
        storage_->sets4.fill({});
        storage_->reject_table.fill({});
      }
    }
  }

  void set_prompt_boundary(std::size_t pos) noexcept {
    prompt_boundary_pos_ = static_cast<std::uint32_t>(pos);
  }

  void ingest_prompt(std::span<const std::uint32_t> prompt_tokens) {
    reset();
    prompt_boundary_pos_ = static_cast<std::uint32_t>(prompt_tokens.size());
    ingest(prompt_tokens);
  }

  void ingest_prompt(std::span<const std::int32_t> prompt_tokens) {
    reset();
    prompt_boundary_pos_ = static_cast<std::uint32_t>(prompt_tokens.size());
    const std::size_t total = prompt_tokens.size();
    if (total < 2U) {
      return;
    }
    Storage &st = ensure_storage();
    const std::uint32_t target_len = static_cast<std::uint32_t>(total - 1U);
    for (std::uint32_t end = 0U; end < target_len; ++end) {
      const std::uint32_t next_tok =
          static_cast<std::uint32_t>(prompt_tokens[end + 1U]);
      if (end + 1U >= kLongN) {
        const std::uint64_t h10 =
            hash_span_i32(prompt_tokens.subspan(end + 1U - kLongN, kLongN));
        insert_i32(st.sets10, prompt_tokens, h10, end, next_tok);
      }
      if (end + 1U >= kPrimaryN) {
        const std::uint64_t h6 =
            hash_span_i32(prompt_tokens.subspan(end + 1U - kPrimaryN, kPrimaryN));
        insert_i32(st.sets6, prompt_tokens, h6, end, next_tok);
      }
      if (end + 1U >= kMidN) {
        const std::uint64_t h5 =
            hash_span_i32(prompt_tokens.subspan(end + 1U - kMidN, kMidN));
        insert_i32(st.sets5, prompt_tokens, h5, end, next_tok);
      }
      if (end + 1U >= kFallbackN) {
        const std::uint64_t h4 =
            hash_span_i32(prompt_tokens.subspan(end + 1U - kFallbackN, kFallbackN));
        insert_i32(st.sets4, prompt_tokens, h4, end, next_tok);
      }
    }
    indexed_len_ = target_len;
    tail_hash_ = tail_signature_i32(prompt_tokens.first(indexed_len_));
  }

  void ingest(std::span<const std::uint32_t> tokens) {
    const std::size_t total = tokens.size();
    if (total < 2U) {
      if (indexed_len_ != 0U) {
        const std::uint32_t saved_boundary = prompt_boundary_pos_;
        reset();
        if (total >= saved_boundary) {
          prompt_boundary_pos_ = saved_boundary;
        }
      }
      return;
    }

    const std::uint32_t target_len = static_cast<std::uint32_t>(total - 1U);
    if (target_len < indexed_len_ ||
        (indexed_len_ > 0U &&
         tail_signature(tokens.first(indexed_len_)) != tail_hash_)) {
      const std::uint32_t saved_boundary = prompt_boundary_pos_;
      reset();
      if (total >= saved_boundary) {
        prompt_boundary_pos_ = saved_boundary;
      }
    }

    if (indexed_len_ == target_len) {
      return;
    }

    Storage &st = ensure_storage();
    for (std::uint32_t end = indexed_len_; end < target_len; ++end) {
      const std::uint32_t next_tok = tokens[end + 1U];
      if (end + 1U >= kLongN) {
        const std::uint64_t h10 =
            hash_span(tokens.subspan(end + 1U - kLongN, kLongN));
        insert(st.sets10, tokens, h10, end, next_tok);
      }
      if (end + 1U >= kPrimaryN) {
        const std::uint64_t h6 =
            hash_span(tokens.subspan(end + 1U - kPrimaryN, kPrimaryN));
        insert(st.sets6, tokens, h6, end, next_tok);
      }
      if (end + 1U >= kMidN) {
        const std::uint64_t h5 =
            hash_span(tokens.subspan(end + 1U - kMidN, kMidN));
        insert(st.sets5, tokens, h5, end, next_tok);
      }
      if (end + 1U >= kFallbackN) {
        const std::uint64_t h4 =
            hash_span(tokens.subspan(end + 1U - kFallbackN, kFallbackN));
        insert(st.sets4, tokens, h4, end, next_tok);
        if (is_generated_pos(end + 1U)) {
          clear_rejection_hashed(h4, next_tok);
        }
      }
    }

    indexed_len_ = target_len;
    tail_hash_ = tail_signature(tokens.first(indexed_len_));
  }

  void record_rejection(std::span<const std::int32_t> context_tail,
                        std::int32_t rejected_first_tok) {
    if (context_tail.empty() || rejected_first_tok < 0) {
      return;
    }
    const std::size_t take = std::min<std::size_t>(context_tail.size(), kFallbackN);
    const std::uint64_t h = hash_span_i32(context_tail.last(take));
    record_rejection_hashed(h, static_cast<std::uint32_t>(rejected_first_tok));
  }

  void record_rejection(std::span<const std::uint32_t> context_tail,
                        std::uint32_t rejected_first_tok) {
    if (context_tail.empty()) {
      return;
    }
    const std::size_t take = std::min<std::size_t>(context_tail.size(), kFallbackN);
    const std::uint64_t h = hash_span(context_tail.last(take));
    record_rejection_hashed(h, rejected_first_tok);
  }

  DraftProposal propose_with_meta(std::span<const std::uint32_t> committed_tokens,
                                  std::uint32_t max_draft_k,
                                  std::vector<std::uint32_t> &out_draft) {
    out_draft.clear();
    last_match_ngram_order_ = 0U;
    last_match_from_generated_ = false;
    if (max_draft_k == 0U || committed_tokens.size() < kFallbackN + 1U) {
      return {};
    }

    ingest(committed_tokens);
    const std::uint32_t limit_k = std::min<std::uint32_t>(max_draft_k, kMaxDraft);
    return select_best_proposal(committed_tokens, committed_tokens.last(
                                    std::min<std::size_t>(committed_tokens.size(), kLongN)),
                                limit_k, out_draft);
  }

  DraftProposal propose_with_meta(std::span<const std::uint32_t> committed_tokens,
                                  std::uint32_t anchor,
                                  std::uint32_t max_draft_k,
                                  std::vector<std::uint32_t> &out_draft) {
    out_draft.clear();
    last_match_ngram_order_ = 0U;
    last_match_from_generated_ = false;
    if (max_draft_k == 0U || committed_tokens.size() < kFallbackN) {
      return {};
    }

    ingest(committed_tokens);
    const std::uint32_t limit_k = std::min<std::uint32_t>(max_draft_k, kMaxDraft);

    std::array<std::uint32_t, kLongN> qbuf{};
    const std::uint32_t avail_ctx = static_cast<std::uint32_t>(
        std::min<std::size_t>(committed_tokens.size(), kLongN - 1U));
    const std::size_t ctx_base = committed_tokens.size() - avail_ctx;
    for (std::uint32_t i = 0U; i < avail_ctx; ++i) {
      qbuf[kLongN - 1U - avail_ctx + i] = committed_tokens[ctx_base + i];
    }
    qbuf[kLongN - 1U] = anchor;
    const auto qspan =
        std::span<const std::uint32_t>(qbuf).last(avail_ctx + 1U);
    return select_best_proposal(committed_tokens, qspan, limit_k, out_draft);
  }

  std::uint32_t propose(std::span<const std::uint32_t> committed_tokens,
                        std::uint32_t max_draft_k,
                        std::vector<std::uint32_t> &out_draft) {
    return propose_with_meta(committed_tokens, max_draft_k, out_draft).count;
  }

  std::uint32_t propose(std::span<const std::uint32_t> committed_tokens,
                        std::uint32_t anchor,
                        std::uint32_t max_draft_k,
                        std::vector<std::uint32_t> &out_draft) {
    return propose_with_meta(committed_tokens, anchor, max_draft_k, out_draft).count;
  }

  [[nodiscard]] std::uint32_t last_match_ngram_order() const noexcept {
    return last_match_ngram_order_;
  }
  [[nodiscard]] bool last_match_from_generated() const noexcept {
    return last_match_from_generated_;
  }
  [[nodiscard]] std::uint32_t prompt_boundary_pos() const noexcept {
    return prompt_boundary_pos_;
  }
  [[nodiscard]] std::uint64_t proposed_tokens() const noexcept {
    return proposed_tokens_;
  }
  [[nodiscard]] std::uint64_t accepted_tokens() const noexcept {
    return accepted_tokens_;
  }
  void record_accepted(std::uint64_t n) noexcept { accepted_tokens_ += n; }

private:
  struct Bucket {
    std::uint64_t tag = 0ULL;
    std::array<std::uint32_t, kPositionsPerBucket> end_positions{};
    std::uint32_t gen = 0U;
    std::uint32_t count = 0U;
  };
  static_assert(sizeof(Bucket) == 32U);

  struct RejectSlot {
    std::uint64_t tag = 0ULL;
    std::array<std::uint32_t, kRejectTokensPerSlot> tokens{};
    std::uint32_t gen = 0U;
    std::uint32_t count = 0U;
  };
  static_assert(sizeof(RejectSlot) == 32U);

  using Set = std::array<Bucket, kWays>;
  using Table = std::array<Set, kSetsPerOrder>;

  struct Storage {
    Table sets10{};
    Table sets6{};
    Table sets5{};
    Table sets4{};
    std::array<RejectSlot, kRejectSlots> reject_table{};
  };

  Storage &ensure_storage() {
    if (!storage_) {
      storage_ = std::make_unique<Storage>();
    }
    return *storage_;
  }

  static std::uint64_t finalize_hash(std::uint64_t h) noexcept {
    h ^= h >> 30U;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27U;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31U;
    return h | 1ULL;
  }

  static std::uint64_t hash_span(std::span<const std::uint32_t> s) noexcept {
    std::uint64_t h = 0x9E3779B97F4A7C15ULL ^
                      (static_cast<std::uint64_t>(s.size()) * 0xBF58476D1CE4E5B9ULL);
    for (const std::uint32_t tok : s) {
      h ^= static_cast<std::uint64_t>(tok) + 0x9E3779B97F4A7C15ULL + (h << 6U) +
           (h >> 2U);
    }
    return finalize_hash(h);
  }

  static std::uint64_t hash_span_i32(std::span<const std::int32_t> s) noexcept {
    std::uint64_t h = 0x9E3779B97F4A7C15ULL ^
                      (static_cast<std::uint64_t>(s.size()) * 0xBF58476D1CE4E5B9ULL);
    for (const std::int32_t tok : s) {
      h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(tok)) +
           0x9E3779B97F4A7C15ULL + (h << 6U) + (h >> 2U);
    }
    return finalize_hash(h);
  }

  static std::uint64_t
  tail_signature(std::span<const std::uint32_t> prefix) noexcept {
    const std::size_t take = std::min<std::size_t>(prefix.size(), kLongN);
    return hash_span(prefix.last(take));
  }

  static std::uint64_t
  tail_signature_i32(std::span<const std::int32_t> prefix) noexcept {
    const std::size_t take = std::min<std::size_t>(prefix.size(), kLongN);
    return hash_span_i32(prefix.last(take));
  }

  template <typename TokT>
  void push_position(Bucket &b, std::span<const TokT> tokens,
                     std::uint32_t end_pos, std::uint32_t next_tok) noexcept {
    const std::uint32_t limit = std::min<std::uint32_t>(b.count, kPositionsPerBucket);
    std::uint32_t same_count = 0U;
    std::uint32_t second_same_idx = limit;
    for (std::uint32_t i = 0U; i < limit; ++i) {
      const std::uint32_t prev_pos = b.end_positions[i];
      if (prev_pos == end_pos) {
        for (std::uint32_t j = i; j > 0U; --j) {
          b.end_positions[j] = b.end_positions[j - 1U];
        }
        b.end_positions[0] = end_pos;
        return;
      }
      if (static_cast<std::size_t>(prev_pos) + 1U < tokens.size() &&
          static_cast<std::uint32_t>(tokens[prev_pos + 1U]) == next_tok) {
        ++same_count;
        if (same_count == 2U) {
          second_same_idx = i;
        }
      }
    }
    if (second_same_idx < limit) {
      for (std::uint32_t j = second_same_idx; j > 0U; --j) {
        b.end_positions[j] = b.end_positions[j - 1U];
      }
      b.end_positions[0] = end_pos;
      return;
    }
    const std::uint32_t new_count =
        std::min<std::uint32_t>(limit + 1U, kPositionsPerBucket);
    for (std::uint32_t j = new_count - 1U; j > 0U; --j) {
      b.end_positions[j] = b.end_positions[j - 1U];
    }
    b.end_positions[0] = end_pos;
    b.count = new_count;
  }

  void insert(Table &table, std::span<const std::uint32_t> tokens,
              std::uint64_t h, std::uint32_t end_pos,
              std::uint32_t next_tok) noexcept {
    auto &set = table[static_cast<std::uint32_t>(h) & (kSetsPerOrder - 1U)];
    const std::uint32_t gen = generation_;
    for (std::uint32_t w = 0U; w < kWays; ++w) {
      if (set[w].gen == gen && set[w].tag == h) {
        Bucket b = set[w];
        push_position(b, tokens, end_pos, next_tok);
        for (std::uint32_t j = w; j > 0U; --j) {
          set[j] = set[j - 1U];
        }
        set[0] = b;
        return;
      }
    }
    for (std::uint32_t j = kWays - 1U; j > 0U; --j) {
      set[j] = set[j - 1U];
    }
    Bucket fresh{};
    fresh.tag = h;
    fresh.end_positions[0] = end_pos;
    fresh.gen = gen;
    fresh.count = 1U;
    set[0] = fresh;
  }

  void insert_i32(Table &table, std::span<const std::int32_t> tokens,
                  std::uint64_t h, std::uint32_t end_pos,
                  std::uint32_t next_tok) noexcept {
    auto &set = table[static_cast<std::uint32_t>(h) & (kSetsPerOrder - 1U)];
    const std::uint32_t gen = generation_;
    for (std::uint32_t w = 0U; w < kWays; ++w) {
      if (set[w].gen == gen && set[w].tag == h) {
        Bucket b = set[w];
        push_position(b, tokens, end_pos, next_tok);
        for (std::uint32_t j = w; j > 0U; --j) {
          set[j] = set[j - 1U];
        }
        set[0] = b;
        return;
      }
    }
    for (std::uint32_t j = kWays - 1U; j > 0U; --j) {
      set[j] = set[j - 1U];
    }
    Bucket fresh{};
    fresh.tag = h;
    fresh.end_positions[0] = end_pos;
    fresh.gen = gen;
    fresh.count = 1U;
    set[0] = fresh;
  }

  void record_rejection_hashed(std::uint64_t h, std::uint32_t rejected_tok) {
    Storage &st = ensure_storage();
    RejectSlot &slot =
        st.reject_table[static_cast<std::uint32_t>(h) & (kRejectSlots - 1U)];
    const std::uint32_t gen = generation_;
    if (slot.gen != gen || slot.tag != h) {
      slot.tag = h;
      slot.gen = gen;
      slot.tokens[0] = rejected_tok;
      slot.count = 1U;
      return;
    }
    const std::uint32_t limit =
        std::min<std::uint32_t>(slot.count, kRejectTokensPerSlot);
    for (std::uint32_t i = 0U; i < limit; ++i) {
      if (slot.tokens[i] == rejected_tok) {
        return;
      }
    }
    const std::uint32_t new_count =
        std::min<std::uint32_t>(limit + 1U, kRejectTokensPerSlot);
    for (std::uint32_t j = new_count - 1U; j > 0U; --j) {
      slot.tokens[j] = slot.tokens[j - 1U];
    }
    slot.tokens[0] = rejected_tok;
    slot.count = new_count;
  }

  void clear_rejection_hashed(std::uint64_t h,
                              std::uint32_t accepted_tok) noexcept {
    if (!storage_) {
      return;
    }
    RejectSlot &slot =
        storage_->reject_table[static_cast<std::uint32_t>(h) &
                               (kRejectSlots - 1U)];
    if (slot.gen != generation_ || slot.tag != h) {
      return;
    }
    const std::uint32_t limit =
        std::min<std::uint32_t>(slot.count, kRejectTokensPerSlot);
    for (std::uint32_t i = 0U; i < limit; ++i) {
      if (slot.tokens[i] == accepted_tok) {
        for (std::uint32_t j = i; j + 1U < limit; ++j) {
          slot.tokens[j] = slot.tokens[j + 1U];
        }
        slot.count = limit - 1U;
        return;
      }
    }
  }

  [[nodiscard]] bool is_rejected(std::uint64_t reject_h,
                                 std::uint32_t candidate_tok) const noexcept {
    if (!storage_) {
      return false;
    }
    const RejectSlot &slot =
        storage_->reject_table[static_cast<std::uint32_t>(reject_h) &
                               (kRejectSlots - 1U)];
    if (slot.gen != generation_ || slot.tag != reject_h) {
      return false;
    }
    const std::uint32_t limit =
        std::min<std::uint32_t>(slot.count, kRejectTokensPerSlot);
    for (std::uint32_t i = 0U; i < limit; ++i) {
      if (slot.tokens[i] == candidate_tok) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] bool is_generated_pos(std::uint32_t next_pos) const noexcept {
    return prompt_boundary_pos_ > 0U && next_pos >= prompt_boundary_pos_;
  }

  struct MatchCandidate {
    std::uint32_t end_pos = 0U;
    std::optional<std::uint32_t> alt_same_end_pos{};
    bool from_generated = false;
  };

  [[nodiscard]] std::optional<std::uint32_t>
  find_recent_generated_same_next(std::span<const std::uint32_t> committed,
                                  std::span<const std::uint32_t> q4,
                                  std::uint32_t expected_next,
                                  std::uint32_t exclude_end_pos) const noexcept {
    if (!storage_ || q4.size() != kFallbackN) {
      return std::nullopt;
    }
    const std::uint64_t h = hash_span(q4);
    const auto &set =
        storage_->sets4[static_cast<std::uint32_t>(h) & (kSetsPerOrder - 1U)];
    const std::uint32_t gen = generation_;
    const std::size_t total = committed.size();
    for (std::uint32_t w = 0U; w < kWays; ++w) {
      const Bucket &b = set[w];
      if (b.gen != gen || b.tag != h) {
        continue;
      }
      const std::uint32_t limit =
          std::min<std::uint32_t>(b.count, kPositionsPerBucket);
      for (std::uint32_t p = 0U; p < limit; ++p) {
        const std::uint32_t pos = b.end_positions[p];
        if (pos == exclude_end_pos || pos + 1U < kFallbackN ||
            static_cast<std::size_t>(pos) + 1U >= total ||
            !is_generated_pos(pos + 1U) ||
            committed[pos + 1U] != expected_next) {
          continue;
        }
        const std::uint32_t start = pos + 1U - kFallbackN;
        bool exact = true;
        for (std::uint32_t i = 0U; i < kFallbackN; ++i) {
          if (committed[start + i] != q4[i]) {
            exact = false;
            break;
          }
        }
        if (exact) {
          return pos;
        }
      }
    }
    return std::nullopt;
  }

  [[nodiscard]] std::optional<MatchCandidate>
  lookup_candidate(const Table &table,
                   std::span<const std::uint32_t> committed,
                   std::span<const std::uint32_t> query,
                   std::uint64_t reject_h) const noexcept {
    const std::uint64_t h = hash_span(query);
    const auto &set = table[static_cast<std::uint32_t>(h) & (kSetsPerOrder - 1U)];
    const std::uint32_t gen = generation_;
    const std::uint32_t n = static_cast<std::uint32_t>(query.size());
    const std::size_t total = committed.size();

    for (std::uint32_t w = 0U; w < kWays; ++w) {
      const Bucket &b = set[w];
      if (b.gen != gen || b.tag != h) {
        continue;
      }
      const std::uint32_t limit =
          std::min<std::uint32_t>(b.count, kPositionsPerBucket);
      for (std::uint32_t p = 0U; p < limit; ++p) {
        const std::uint32_t end_pos = b.end_positions[p];
        if (end_pos + 1U < n || static_cast<std::size_t>(end_pos) + 1U >= total) {
          continue;
        }
        const std::uint32_t next_tok = committed[end_pos + 1U];
        if (is_rejected(reject_h, next_tok)) {
          continue;
        }
        const std::uint32_t start = end_pos + 1U - n;
        bool exact = true;
        for (std::uint32_t i = 0U; i < n; ++i) {
          if (committed[start + i] != query[i]) {
            exact = false;
            break;
          }
        }
        if (!exact) {
          continue;
        }
        const bool best_gen = is_generated_pos(end_pos + 1U);
        std::optional<std::uint32_t> alt_pos;
        bool branching_at_zero = false;
        for (std::uint32_t p2 = p + 1U; p2 < limit; ++p2) {
          const std::uint32_t other = b.end_positions[p2];
          if (other == end_pos || other + 1U < n ||
              static_cast<std::size_t>(other) + 1U >= total) {
            continue;
          }
          const std::uint32_t other_next = committed[other + 1U];
          if (is_rejected(reject_h, other_next)) {
            continue;
          }
          const std::uint32_t ostart = other + 1U - n;
          bool oexact = true;
          for (std::uint32_t i = 0U; i < n; ++i) {
            if (committed[ostart + i] != query[i]) {
              oexact = false;
              break;
            }
          }
          if (!oexact) {
            continue;
          }
          if (other_next == next_tok) {
            if (!alt_pos.has_value()) {
              alt_pos = other;
            }
          } else if (is_generated_pos(other + 1U) == best_gen) {
            branching_at_zero = true;
          }
        }
        if (branching_at_zero) {
          return std::nullopt;
        }
        return MatchCandidate{
            .end_pos = end_pos,
            .alt_same_end_pos = alt_pos,
            .from_generated = best_gen,
        };
      }
    }
    return std::nullopt;
  }

  [[nodiscard]] bool
  is_q4_branching_at_zero(std::span<const std::uint32_t> committed,
                          std::span<const std::uint32_t> q4,
                          std::uint64_t reject_h) const noexcept {
    if (!storage_ || q4.size() != kFallbackN) {
      return false;
    }
    const std::uint64_t h = hash_span(q4);
    const auto &set =
        storage_->sets4[static_cast<std::uint32_t>(h) & (kSetsPerOrder - 1U)];
    const std::uint32_t gen = generation_;
    const std::size_t total = committed.size();
    for (std::uint32_t w = 0U; w < kWays; ++w) {
      const Bucket &b = set[w];
      if (b.gen != gen || b.tag != h) {
        continue;
      }
      const std::uint32_t limit =
          std::min<std::uint32_t>(b.count, kPositionsPerBucket);
      std::optional<std::uint32_t> first_prompt_next;
      std::optional<std::uint32_t> first_gen_next;
      for (std::uint32_t p = 0U; p < limit; ++p) {
        const std::uint32_t pos = b.end_positions[p];
        if (pos + 1U < kFallbackN || static_cast<std::size_t>(pos) + 1U >= total) {
          continue;
        }
        const std::uint32_t nxt = committed[pos + 1U];
        if (is_rejected(reject_h, nxt)) {
          continue;
        }
        const std::uint32_t start = pos + 1U - kFallbackN;
        bool exact = true;
        for (std::uint32_t i = 0U; i < kFallbackN; ++i) {
          if (committed[start + i] != q4[i]) {
            exact = false;
            break;
          }
        }
        if (!exact) {
          continue;
        }
        if (is_generated_pos(pos + 1U)) {
          if (first_gen_next.has_value() && *first_gen_next != nxt) {
            return true;
          }
          first_gen_next = nxt;
        } else {
          if (first_prompt_next.has_value() && *first_prompt_next != nxt) {
            return true;
          }
          first_prompt_next = nxt;
        }
      }
    }
    return false;
  }

  struct CandidateDraft {
    DraftProposal meta{};
    std::array<std::uint32_t, kMaxDraft> tokens{};
  };

  CandidateDraft build_candidate(std::span<const std::uint32_t> committed,
                                 MatchCandidate cand,
                                 std::span<const std::uint32_t> q4,
                                 std::uint64_t reject_h,
                                 std::uint32_t order,
                                 std::uint32_t limit_k) const noexcept {
    if (cand.from_generated && !cand.alt_same_end_pos.has_value()) {
      if (is_q4_branching_at_zero(committed, q4, reject_h)) {
        return {};
      }
      cand.alt_same_end_pos = find_recent_generated_same_next(
          committed, q4, committed[cand.end_pos + 1U], cand.end_pos);
    }
    const std::uint32_t end_pos = cand.end_pos;
    const std::size_t total = committed.size();
    const std::size_t avail = total - (static_cast<std::size_t>(end_pos) + 1U);
    const std::uint32_t raw_count =
        static_cast<std::uint32_t>(std::min<std::size_t>(limit_k, avail));
    CandidateDraft out{};
    std::uint32_t count = 0U;
    bool truncated_by_lcp = false;
    for (std::uint32_t i = 0U; i < raw_count; ++i) {
      const std::size_t pos_i = static_cast<std::size_t>(end_pos) + 1U + i;
      const std::uint32_t tok = committed[pos_i];
      if (i >= 1U) {
        if (pos_i >= kFallbackN) {
          const auto ctx4 = committed.subspan(pos_i - kFallbackN, kFallbackN);
          const std::uint64_t h4 = hash_span(ctx4);
          if (is_rejected(h4, tok)) {
            truncated_by_lcp = true;
            break;
          }
          if (!cand.from_generated && cand.alt_same_end_pos.has_value() &&
              is_q4_branching_at_zero(committed, ctx4, h4)) {
            truncated_by_lcp = true;
            break;
          }
        }
        if (cand.alt_same_end_pos.has_value()) {
          const std::size_t alt_i =
              static_cast<std::size_t>(*cand.alt_same_end_pos) + 1U + i;
          if (alt_i >= total || committed[alt_i] != tok) {
            truncated_by_lcp = true;
            break;
          }
        }
      }
      out.tokens[count++] = tok;
    }
    out.meta = DraftProposal{
        .count = count,
        .raw_count = raw_count,
        .matched_order = order,
        .from_generated = cand.from_generated,
        .truncated_by_lcp = truncated_by_lcp,
        .match_end_pos = end_pos,
    };
    return out;
  }

  DraftProposal select_best_proposal(std::span<const std::uint32_t> committed,
                                     std::span<const std::uint32_t> query_tail,
                                     std::uint32_t limit_k,
                                     std::vector<std::uint32_t> &out_draft) {
    if (!storage_ || query_tail.size() < kFallbackN) {
      return {};
    }
    const auto q4 = query_tail.last(kFallbackN);
    const std::uint64_t reject_h = hash_span(q4);

    CandidateDraft best{};
    auto consider = [&](const Table &table, std::uint32_t n) {
      if (query_tail.size() < n) {
        return;
      }
      const auto qn = query_tail.last(n);
      const auto cand = lookup_candidate(table, committed, qn, reject_h);
      if (!cand.has_value()) {
        return;
      }
      const CandidateDraft cur =
          build_candidate(committed, *cand, q4, reject_h, n, limit_k);
      if (cur.meta.count == 0U) {
        return;
      }
      if (cur.meta.count > best.meta.count ||
          (cur.meta.count == best.meta.count &&
           cur.meta.matched_order > best.meta.matched_order)) {
        best = cur;
      }
    };

    consider(storage_->sets10, kLongN);
    consider(storage_->sets6, kPrimaryN);
    consider(storage_->sets5, kMidN);
    consider(storage_->sets4, kFallbackN);

    if (best.meta.count == 0U) {
      return {};
    }
    out_draft.assign(best.tokens.begin(),
                     best.tokens.begin() + best.meta.count);
    last_match_ngram_order_ = best.meta.matched_order;
    last_match_from_generated_ = best.meta.from_generated;
    proposed_tokens_ += best.meta.count;
    return best.meta;
  }

  std::uint32_t generation_ = 1U;
  std::uint32_t indexed_len_ = 0U;
  std::uint32_t prompt_boundary_pos_ = 0U;
  std::uint32_t last_match_ngram_order_ = 0U;
  bool last_match_from_generated_ = false;
  std::uint64_t tail_hash_ = 0ULL;
  std::uint64_t proposed_tokens_ = 0ULL;
  std::uint64_t accepted_tokens_ = 0ULL;
  std::unique_ptr<Storage> storage_{};
};

} // namespace omlx::m5
