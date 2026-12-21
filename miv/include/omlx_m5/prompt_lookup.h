#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace omlx::m5 {

// [MODEL:Qwen4-35B-A3B] Stage 5A (WI-D3): Compressed reverse prefix trie PLD
// replacing sets10/6/5/4 + TreeSuffixAutomaton (~44 -> ~3.5 MiB/slot @ 256K),
// preserving 3-neighbor branching & LookupAgreement scoring.
// Rollback switch: OMLX_M5_DISABLE_Q4_S10_REVERSE_TRIE_PLD=1.
//
// Zero-VRAM multi-order (10-gram -> 6-gram -> 5-gram -> 4-gram) sliding
// prompt-lookup drafter with prompt vs generated boundary tracking,
// branch-aware invariant-stem LCP truncation, and a 1024-slot trailing-context
// lookahead rejection filter.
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

  // [MODEL:Qwen3.8-27B] Stage 8B (WI8B.2): Tree-aware PLD proposal preserving
  // branching continuations as primary + secondary fork instead of returning 0.
  struct TreeDraftProposal {
    DraftProposal primary{};
    DraftProposal alt{};
    std::uint32_t alt_fork_depth = 0U;
    std::array<std::uint32_t, kMaxDraft> alt_tokens{};
  };

  PromptLookupDrafter() = default;
  explicit PromptLookupDrafter(bool use_reverse_trie) noexcept
      : force_reverse_trie_(use_reverse_trie) {}
  ~PromptLookupDrafter() = default;
  PromptLookupDrafter(PromptLookupDrafter &&) noexcept = default;
  PromptLookupDrafter &operator=(PromptLookupDrafter &&) noexcept = default;

  PromptLookupDrafter(const PromptLookupDrafter &other)
      : generation_(other.generation_), indexed_len_(other.indexed_len_),
        prompt_boundary_pos_(other.prompt_boundary_pos_),
        last_match_ngram_order_(other.last_match_ngram_order_),
        last_match_from_generated_(other.last_match_from_generated_),
        has_rejections_(other.has_rejections_),
        force_reverse_trie_(other.force_reverse_trie_),
        tail_hash_(other.tail_hash_), proposed_tokens_(other.proposed_tokens_),
        accepted_tokens_(other.accepted_tokens_),
        tree_accept_stats_(other.tree_accept_stats_),
        trie_storage_(other.trie_storage_
                          ? std::make_unique<TrieStorage>(*other.trie_storage_)
                          : nullptr),
        legacy_storage_(
            other.legacy_storage_
                ? std::make_unique<LegacyStorage>(*other.legacy_storage_)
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
    has_rejections_ = other.has_rejections_;
    force_reverse_trie_ = other.force_reverse_trie_;
    tail_hash_ = other.tail_hash_;
    proposed_tokens_ = other.proposed_tokens_;
    accepted_tokens_ = other.accepted_tokens_;
    tree_accept_stats_ = other.tree_accept_stats_;
    trie_storage_ = other.trie_storage_
                        ? std::make_unique<TrieStorage>(*other.trie_storage_)
                        : nullptr;
    legacy_storage_ =
        other.legacy_storage_
            ? std::make_unique<LegacyStorage>(*other.legacy_storage_)
            : nullptr;
    return *this;
  }

  static bool reverse_trie_disabled_by_env() noexcept {
    const char *env = std::getenv("OMLX_M5_DISABLE_Q4_S10_REVERSE_TRIE_PLD");
    return env != nullptr && std::string_view(env) == "1";
  }

  [[nodiscard]] bool using_reverse_trie() const noexcept {
    if (trie_storage_) {
      return true;
    }
    if (legacy_storage_) {
      return false;
    }
    return force_reverse_trie_.value_or(!reverse_trie_disabled_by_env());
  }

  [[nodiscard]] std::size_t memory_bytes() const noexcept {
    std::size_t total = sizeof(*this);
    if (trie_storage_) {
      total += sizeof(TrieStorage) + trie_storage_->allocated_bytes();
    }
    if (legacy_storage_) {
      total += sizeof(LegacyStorage) + legacy_storage_->sam.allocated_bytes();
    }
    return total;
  }

  [[nodiscard]] std::size_t logical_memory_bytes() const noexcept {
    std::size_t total = sizeof(*this);
    if (trie_storage_) {
      total += sizeof(TrieStorage) + trie_storage_->logical_bytes();
    }
    if (legacy_storage_) {
      total += sizeof(LegacyStorage) + legacy_storage_->sam.logical_bytes();
    }
    return total;
  }

  void reset() noexcept {
    indexed_len_ = 0U;
    prompt_boundary_pos_ = 0U;
    tail_hash_ = 0ULL;
    last_match_ngram_order_ = 0U;
    last_match_from_generated_ = false;
    has_rejections_ = false;
    tree_accept_stats_.fill({});
    if (trie_storage_) {
      trie_storage_->trie.reset();
    }
    if (legacy_storage_) {
      legacy_storage_->sam.reset();
    }
    ++generation_;
    if (generation_ == 0U) {
      generation_ = 1U;
      if (trie_storage_ && trie_storage_->reject_table) {
        trie_storage_->reject_table->fill({});
      }
      if (legacy_storage_) {
        legacy_storage_->sets10.fill({});
        legacy_storage_->sets6.fill({});
        legacy_storage_->sets5.fill({});
        legacy_storage_->sets4.fill({});
        legacy_storage_->reject_table.fill({});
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
    if (using_reverse_trie()) {
      TrieStorage &st = ensure_trie_storage();
      st.trie.ingest_i32(prompt_tokens);
      indexed_len_ = static_cast<std::uint32_t>(total - 1U);
      tail_hash_ = tail_signature_i32(prompt_tokens.first(indexed_len_));
      return;
    }
    LegacyStorage &st = ensure_legacy_storage();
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
    st.sam.ingest_i32(prompt_tokens);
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
      if (using_reverse_trie()) {
        TrieStorage &st = ensure_trie_storage();
        if (st.trie.indexed_tokens() < total) {
          st.trie.ingest(tokens);
        }
      } else {
        LegacyStorage &st = ensure_legacy_storage();
        st.sam.ingest(tokens);
      }
      return;
    }

    if (using_reverse_trie()) {
      TrieStorage &st = ensure_trie_storage();
      if (has_rejections_) {
        for (std::uint32_t end = indexed_len_; end < target_len; ++end) {
          if (end + 1U >= kFallbackN && is_generated_pos(end + 1U)) {
            const std::uint64_t h4 =
                hash_span(tokens.subspan(end + 1U - kFallbackN, kFallbackN));
            clear_rejection_hashed(h4, tokens[end + 1U]);
          }
        }
      }
      st.trie.ingest(tokens);
      indexed_len_ = target_len;
      tail_hash_ = tail_signature(tokens.first(indexed_len_));
      return;
    }

    LegacyStorage &st = ensure_legacy_storage();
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
    st.sam.ingest(tokens);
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

  // [MODEL:Qwen3.8-27B] Stage 8B: Online Suffix Automaton (match_len 3..64) +
  // per-request empirical acceptance tracking for 16-row hybrid Tree-Spec.
  static constexpr std::uint32_t length_bucket(std::uint32_t match_len) noexcept {
    if (match_len <= 3U) {
      return 0U;
    }
    std::uint32_t lg = 0U;
    std::uint32_t v = match_len;
    while (v > 1U) {
      v >>= 1U;
      ++lg;
    }
    return (lg >= 6U) ? 5U : (lg - 1U);
  }

  void observe_tree_round(std::uint32_t matched_order,
                          std::span<const std::uint32_t> proposed,
                          std::span<const std::int32_t> licensed_outputs) noexcept {
    if (matched_order < 3U || proposed.empty() || licensed_outputs.empty()) {
      return;
    }
    const std::uint32_t lb = length_bucket(matched_order);
    auto &st = tree_accept_stats_[lb];
    std::size_t matched = 0U;
    const std::size_t lim = std::min(proposed.size(), licensed_outputs.size());
    while (matched < lim &&
           licensed_outputs[matched] >= 0 &&
           static_cast<std::uint32_t>(licensed_outputs[matched]) ==
               proposed[matched]) {
      ++matched;
    }
    if (st.s0_prop >= 250U) {
      st.s0_acc >>= 1U;
      st.s0_prop >>= 1U;
    }
    ++st.s0_prop;
    if (matched >= 1U) {
      ++st.s0_acc;
    }
    if (matched >= 1U && proposed.size() > 1U) {
      const std::size_t reached_cont =
          std::min<std::size_t>(matched, proposed.size() - 1U);
      for (std::size_t s = 1U; s <= reached_cont; ++s) {
        if (st.cont_prop >= 250U) {
          st.cont_acc >>= 1U;
          st.cont_prop >>= 1U;
        }
        ++st.cont_prop;
        if (s < matched) {
          ++st.cont_acc;
        }
      }
    }
    accepted_tokens_ += matched;
  }

  [[nodiscard]] std::uint32_t
  pack_tree_empirical_counts(std::uint32_t matched_order) const noexcept {
    if (matched_order < 3U) {
      return 0U;
    }
    const auto &st = tree_accept_stats_[length_bucket(matched_order)];
    return static_cast<std::uint32_t>(st.s0_acc) |
           (static_cast<std::uint32_t>(st.s0_prop) << 8U) |
           (static_cast<std::uint32_t>(st.cont_acc) << 16U) |
           (static_cast<std::uint32_t>(st.cont_prop) << 24U);
  }

  TreeDraftProposal propose_for_tree(
      std::span<const std::uint32_t> committed_tokens, std::uint32_t anchor,
      std::uint32_t max_draft_k, std::vector<std::uint32_t> &out_draft,
      bool use_sam = true) {
    out_draft.clear();
    last_match_ngram_order_ = 0U;
    last_match_from_generated_ = false;
    if (max_draft_k == 0U) {
      return {};
    }
    const std::uint32_t limit_k = std::min<std::uint32_t>(max_draft_k, kMaxDraft);
    if (use_sam) {
      if (committed_tokens.size() < 2U) {
        return {};
      }
      ingest(committed_tokens);
      return select_sam_tree_proposal(committed_tokens, anchor, limit_k, out_draft);
    }
    if (committed_tokens.size() < kFallbackN) {
      return {};
    }

    ingest(committed_tokens);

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
    return select_best_tree_proposal(committed_tokens, qspan, limit_k, out_draft);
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

  struct TreeBucketStats {
    std::uint8_t s0_acc = 0U;
    std::uint8_t s0_prop = 0U;
    std::uint8_t cont_acc = 0U;
    std::uint8_t cont_prop = 0U;
  };

  // [MODEL:Qwen3.8-27B] Stage 8B: Exact O(1)-amortized online Suffix Automaton
  // tracking longest suffix match_len in [3, 64] and recent end positions.
  class TreeSuffixAutomaton final {
  public:
    static constexpr std::uint32_t kNone = 0xFFFFFFFFU;

    struct SamState {
      std::uint32_t len = 0U;
      std::uint32_t link = kNone;
      std::uint32_t first_edge = kNone;
      std::array<std::uint32_t, 3> end_pos{kNone, kNone, kNone};
    };

    struct SamEdge {
      std::uint32_t from = 0U;
      std::uint32_t token = 0U;
      std::uint32_t to = 0U;
      std::uint32_t next = kNone;
    };

    struct QueryHit {
      std::uint32_t match_len = 0U;
      std::array<std::uint32_t, 3> end_pos{kNone, kNone, kNone};
    };

    void reset() noexcept {
      states_.clear();
      edges_.clear();
      if (!table_.empty()) {
        std::fill(table_.begin(), table_.end(), 0U);
      }
      last_state_ = 0U;
      cap64_state_ = 0U;
      sam_len_ = 0U;
      sam_tail_sig_ = 0ULL;
    }

    void ingest(std::span<const std::uint32_t> tokens) {
      const std::uint32_t n = static_cast<std::uint32_t>(tokens.size());
      if (n == 0U) {
        if (sam_len_ != 0U) {
          reset();
        }
        return;
      }
      if (n < sam_len_ ||
          (sam_len_ > 0U &&
           tail_signature(tokens.first(sam_len_)) != sam_tail_sig_)) {
        reset();
      }
      if (sam_len_ == n) {
        return;
      }
      ensure_ready(n);
      for (std::uint32_t i = sam_len_; i < n; ++i) {
        extend(tokens[i], i);
      }
      sam_len_ = n;
      sam_tail_sig_ = tail_signature(tokens);
    }

    void ingest_i32(std::span<const std::int32_t> tokens) {
      reset();
      const std::uint32_t n = static_cast<std::uint32_t>(tokens.size());
      if (n == 0U) {
        return;
      }
      ensure_ready(n);
      for (std::uint32_t i = 0U; i < n; ++i) {
        extend(static_cast<std::uint32_t>(tokens[i]), i);
      }
      sam_len_ = n;
      sam_tail_sig_ = tail_signature_i32(tokens);
    }

    [[nodiscard]] std::size_t allocated_bytes() const noexcept {
      return states_.capacity() * sizeof(SamState) +
             edges_.capacity() * sizeof(SamEdge) +
             table_.capacity() * sizeof(std::uint32_t);
    }

    [[nodiscard]] std::size_t logical_bytes() const noexcept {
      return states_.size() * sizeof(SamState) +
             edges_.size() * sizeof(SamEdge) +
             table_.size() * sizeof(std::uint32_t);
    }

    [[nodiscard]] QueryHit query(std::uint32_t anchor) const noexcept {
      if (sam_len_ < 2U || states_.empty()) {
        return {};
      }
      std::uint32_t s = cap64_state_;
      std::uint32_t lnk = states_[s].link;
      while (lnk != kNone && states_[lnk].len > 63U) {
        s = lnk;
        lnk = states_[s].link;
      }
      std::uint32_t cur_len = std::min<std::uint32_t>(sam_len_, 64U);
      if (cur_len == 64U) {
        if (lnk != kNone && states_[lnk].len == 63U) {
          s = lnk;
        }
        cur_len = 63U;
      }
      int e = find_edge(s, anchor);
      while (e < 0 && s != 0U) {
        s = states_[s].link;
        cur_len = states_[s].len;
        e = find_edge(s, anchor);
      }
      if (e < 0) {
        return {};
      }
      const std::uint32_t match_len = cur_len + 1U;
      if (match_len < 3U) {
        return {};
      }
      const std::uint32_t next_s = edges_[static_cast<std::size_t>(e)].to;
      return QueryHit{
          .match_len = std::min<std::uint32_t>(match_len, 64U),
          .end_pos = states_[next_s].end_pos,
      };
    }

  private:
    static std::uint64_t hash_key(std::uint32_t from,
                                  std::uint32_t token) noexcept {
      std::uint64_t h = (static_cast<std::uint64_t>(from) << 32U) |
                        static_cast<std::uint64_t>(token);
      h ^= h >> 30U;
      h *= 0xBF58476D1CE4E5B9ULL;
      h ^= h >> 27U;
      h *= 0x94D049BB133111EBULL;
      h ^= h >> 31U;
      return h;
    }

    void ensure_ready(std::uint32_t target_tokens) {
      const std::size_t state_cap =
          static_cast<std::size_t>(target_tokens) * 2U + 2048U;
      const std::size_t edge_cap =
          static_cast<std::size_t>(target_tokens) * 3U + 3072U;
      if (states_.empty()) {
        states_.reserve(state_cap);
        edges_.reserve(edge_cap);
        states_.push_back(SamState{});
      } else if (states_.capacity() <
                 static_cast<std::size_t>(target_tokens) * 2U + 64U) {
        states_.reserve(state_cap);
        edges_.reserve(edge_cap);
      }
      if (table_.empty()) {
        std::size_t cap = 4096U;
        const std::size_t need =
            static_cast<std::size_t>(target_tokens) * 8U + 4096U;
        while (cap < need) {
          cap <<= 1U;
        }
        table_.assign(cap, 0U);
      }
    }

    void rehash(std::size_t new_cap) {
      table_.assign(new_cap, 0U);
      const std::size_t mask = new_cap - 1U;
      for (std::uint32_t idx = 0U; idx < edges_.size(); ++idx) {
        const auto &e = edges_[idx];
        std::size_t slot = static_cast<std::size_t>(hash_key(e.from, e.token)) & mask;
        while (table_[slot] != 0U) {
          slot = (slot + 1U) & mask;
        }
        table_[slot] = idx + 1U;
      }
    }

    [[nodiscard]] int find_edge(std::uint32_t from,
                                std::uint32_t token) const noexcept {
      if (table_.empty()) {
        return -1;
      }
      const std::size_t mask = table_.size() - 1U;
      std::size_t slot = static_cast<std::size_t>(hash_key(from, token)) & mask;
      for (;;) {
        const std::uint32_t entry = table_[slot];
        if (entry == 0U) {
          return -1;
        }
        const auto &e = edges_[entry - 1U];
        if (e.from == from && e.token == token) {
          return static_cast<int>(entry - 1U);
        }
        slot = (slot + 1U) & mask;
      }
    }

    void add_edge(std::uint32_t from, std::uint32_t token, std::uint32_t to) {
      if ((edges_.size() + 1U) * 8U > table_.size() * 5U) {
        rehash(std::max<std::size_t>(2048U, table_.size() * 2U));
      }
      const auto eidx = static_cast<std::uint32_t>(edges_.size());
      edges_.push_back(SamEdge{
          .from = from,
          .token = token,
          .to = to,
          .next = states_[from].first_edge,
      });
      states_[from].first_edge = eidx;
      const std::size_t mask = table_.size() - 1U;
      std::size_t slot = static_cast<std::size_t>(hash_key(from, token)) & mask;
      while (table_[slot] != 0U) {
        slot = (slot + 1U) & mask;
      }
      table_[slot] = eidx + 1U;
    }

    void extend(std::uint32_t tok, std::uint32_t pos) {
      const auto cur = static_cast<std::uint32_t>(states_.size());
      SamState cur_st{};
      cur_st.len = states_[last_state_].len + 1U;
      cur_st.end_pos[0] = pos;
      states_.push_back(cur_st);

      std::uint32_t p = last_state_;
      int hit = -1;
      while (p != kNone) {
        hit = find_edge(p, tok);
        if (hit >= 0) {
          break;
        }
        add_edge(p, tok, cur);
        p = states_[p].link;
      }
      if (p == kNone) {
        states_[cur].link = 0U;
      } else {
        const std::uint32_t q = edges_[static_cast<std::size_t>(hit)].to;
        if (states_[p].len + 1U == states_[q].len) {
          states_[cur].link = q;
        } else {
          const auto clone = static_cast<std::uint32_t>(states_.size());
          SamState cl = states_[q];
          cl.len = states_[p].len + 1U;
          cl.first_edge = kNone;
          states_.push_back(cl);
          for (std::uint32_t e = states_[q].first_edge; e != kNone;) {
            const std::uint32_t etok = edges_[e].token;
            const std::uint32_t eto = edges_[e].to;
            const std::uint32_t enext = edges_[e].next;
            add_edge(clone, etok, eto);
            e = enext;
          }
          while (p != kNone) {
            const int ep = find_edge(p, tok);
            if (ep < 0 || edges_[static_cast<std::size_t>(ep)].to != q) {
              break;
            }
            edges_[static_cast<std::size_t>(ep)].to = clone;
            p = states_[p].link;
          }
          states_[q].link = clone;
          states_[cur].link = clone;
        }
      }

      last_state_ = cur;
      if (pos < 64U) {
        cap64_state_ = cur;
      } else {
        std::uint32_t s64 = cap64_state_;
        std::uint32_t lnk = states_[s64].link;
        while (lnk != kNone && states_[lnk].len > 63U) {
          s64 = lnk;
          lnk = states_[s64].link;
        }
        if (lnk != kNone && states_[lnk].len == 63U) {
          s64 = lnk;
        }
        const int e64 = find_edge(s64, tok);
        cap64_state_ =
            (e64 >= 0) ? edges_[static_cast<std::size_t>(e64)].to : cur;
      }

      std::uint32_t u = cap64_state_;
      while (u != 0U && u != kNone && states_[u].len >= 3U) {
        auto &ep = states_[u].end_pos;
        if (ep[0] != pos) {
          ep[2] = ep[1];
          ep[1] = ep[0];
          ep[0] = pos;
        }
        u = states_[u].link;
      }
    }

    std::vector<SamState> states_{};
    std::vector<SamEdge> edges_{};
    std::vector<std::uint32_t> table_{};
    std::uint32_t last_state_ = 0U;
    std::uint32_t cap64_state_ = 0U;
    std::uint32_t sam_len_ = 0U;
    std::uint64_t sam_tail_sig_ = 0ULL;
  };

  // [MODEL:Qwen4-35B-A3B] Stage 5A (WI-D3): Zero-duplicate-buffer compressed
  // reverse prefix trie (Splash LookupIndex design + end_pos[3] tracking).
  // Leaf bit 31 marks a token end position directly without a node allocation;
  // each internal node stores two inline branches before spilling to `table_`.
  class ReversePrefixTrie final {
  public:
    static constexpr std::uint32_t kNone = 0xFFFFFFFFU;
    static constexpr std::uint32_t kMinimumMatch = 3U;
    static constexpr std::uint32_t kLongestMatch = 64U;
    static constexpr std::uint32_t kLeaf = std::uint32_t{1U} << 31U;
    static constexpr std::size_t kInitialSlots = 256U;
    static constexpr std::size_t kMaxRetainedSlots = 4096U;
    static constexpr std::size_t kMaxRetainedNodes = 4096U;

    struct Branch {
      std::uint32_t token = 0U;
      std::uint32_t child = 0U;
    };

    struct Node {
      std::uint32_t depth = 0U;
      std::array<std::uint32_t, 3> end_pos{kNone, kNone, kNone};
      Branch first{};
      Branch second{};
    };
    static_assert(sizeof(Node) == 32U);

    struct Edge {
      std::uint32_t parent = 0U;
      std::uint32_t child = 0U;
    };
    static_assert(sizeof(Edge) == 8U);

    struct QueryHit {
      std::uint32_t match_len = 0U;
      std::array<std::uint32_t, 3> end_pos{kNone, kNone, kNone};
    };

    struct FixedOrderHits {
      std::array<std::uint32_t, 3> ep4{kNone, kNone, kNone};
      std::array<std::uint32_t, 3> ep5{kNone, kNone, kNone};
      std::array<std::uint32_t, 3> ep6{kNone, kNone, kNone};
      std::array<std::uint32_t, 3> ep10{kNone, kNone, kNone};
      bool has4 = false;
      bool has5 = false;
      bool has6 = false;
      bool has10 = false;
    };

    void reset() noexcept {
      trie_len_ = 0U;
      trie_tail_sig_ = 0ULL;
      occupied_ = 0U;
      if (table_.size() > kMaxRetainedSlots) {
        std::vector<Edge>().swap(table_);
      } else if (!table_.empty()) {
        std::fill(table_.begin(), table_.end(), Edge{});
      }
      if (nodes_.capacity() > kMaxRetainedNodes) {
        std::vector<Node>().swap(nodes_);
      } else {
        nodes_.clear();
      }
    }

    [[nodiscard]] std::uint32_t indexed_tokens() const noexcept {
      return trie_len_;
    }

    [[nodiscard]] std::size_t allocated_bytes() const noexcept {
      return nodes_.capacity() * sizeof(Node) +
             table_.capacity() * sizeof(Edge);
    }

    [[nodiscard]] std::size_t logical_bytes() const noexcept {
      return nodes_.size() * sizeof(Node) + table_.size() * sizeof(Edge);
    }

    void ingest(std::span<const std::uint32_t> tokens) {
      if (tokens.size() >= kLeaf) {
        return;
      }
      const auto n = static_cast<std::uint32_t>(tokens.size());
      if (n == 0U) {
        if (trie_len_ != 0U) {
          reset();
        }
        return;
      }
      if (n < trie_len_ ||
          (trie_len_ > 0U &&
           tail_signature(tokens.first(trie_len_)) != trie_tail_sig_)) {
        reset();
      }
      if (trie_len_ == n) {
        return;
      }
      ensure_ready();
      for (std::uint32_t pos = std::max<std::uint32_t>(trie_len_, kMinimumMatch - 1U);
           pos < n; ++pos) {
        extend(tokens, pos);
      }
      trie_len_ = n;
      trie_tail_sig_ = tail_signature(tokens);
    }

    void ingest_i32(std::span<const std::int32_t> tokens) {
      reset();
      if (tokens.size() >= kLeaf) {
        return;
      }
      const auto n = static_cast<std::uint32_t>(tokens.size());
      if (n == 0U) {
        return;
      }
      ensure_ready();
      for (std::uint32_t pos = kMinimumMatch - 1U; pos < n; ++pos) {
        extend(tokens, pos);
      }
      trie_len_ = n;
      trie_tail_sig_ = tail_signature_i32(tokens);
    }

    [[nodiscard]] QueryHit query(std::span<const std::uint32_t> committed,
                                 std::uint32_t anchor) const noexcept {
      const std::size_t n = committed.size();
      if (n < 2U || table_.empty() || nodes_.empty()) {
        return {};
      }
      const std::uint32_t max_qlen = static_cast<std::uint32_t>(
          std::min<std::size_t>(kLongestMatch, n + 1U));
      auto qtok = [&](std::uint32_t d) noexcept -> std::uint32_t {
        return (d == 0U) ? anchor : committed[n - d];
      };
      QueryHit best{};
      std::uint32_t parent = 0U;
      for (;;) {
        const auto &node = nodes_[parent];
        const std::uint32_t parent_depth = node.depth;
        std::uint32_t child = 0U;
        if (parent == 0U) {
          child = find_root_child(committed, qtok(0U), qtok(1U), qtok(2U));
        } else {
          const std::uint32_t tok = qtok(parent_depth);
          if (node.first.child != 0U && node.first.token == tok) {
            child = node.first.child;
          } else if (node.second.child != 0U && node.second.token == tok) {
            child = node.second.child;
          } else {
            child = find_branch_child(committed, parent, tok);
          }
        }
        if (child == 0U) {
          return best;
        }
        const std::uint32_t old = latest_pos(child);
        const std::uint32_t c_depth = child_depth(child);
        const std::uint32_t limit = std::min<std::uint32_t>(c_depth, max_qlen);
        std::uint32_t common = (parent != 0U) ? (parent_depth + 1U) : kMinimumMatch;
        while (common < limit && committed[old - common] == qtok(common)) {
          ++common;
        }
        best = QueryHit{
            .match_len = common,
            .end_pos = child_end_pos(child),
        };
        if ((child & kLeaf) != 0U || common < c_depth || common >= max_qlen) {
          return best;
        }
        parent = child;
      }
    }

    [[nodiscard]] FixedOrderHits
    query_fixed_orders(std::span<const std::uint32_t> committed,
                       std::span<const std::uint32_t> query_tail) const noexcept {
      FixedOrderHits out{};
      const std::size_t qlen = std::min<std::size_t>(query_tail.size(), kLongN);
      if (qlen < kMinimumMatch || table_.empty() || nodes_.empty()) {
        return out;
      }
      auto qtok = [&](std::uint32_t d) noexcept -> std::uint32_t {
        return query_tail[qlen - 1U - d];
      };
      std::uint32_t parent = 0U;
      for (;;) {
        const auto &node = nodes_[parent];
        const std::uint32_t parent_depth = node.depth;
        std::uint32_t child = 0U;
        if (parent == 0U) {
          child = find_root_child(committed, qtok(0U), qtok(1U), qtok(2U));
        } else {
          const std::uint32_t tok = qtok(parent_depth);
          if (node.first.child != 0U && node.first.token == tok) {
            child = node.first.child;
          } else if (node.second.child != 0U && node.second.token == tok) {
            child = node.second.child;
          } else {
            child = find_branch_child(committed, parent, tok);
          }
        }
        if (child == 0U) {
          return out;
        }
        const std::uint32_t old = latest_pos(child);
        const std::uint32_t c_depth = child_depth(child);
        const std::uint32_t limit =
            std::min<std::uint32_t>(c_depth, static_cast<std::uint32_t>(qlen));
        std::uint32_t common = (parent != 0U) ? (parent_depth + 1U) : kMinimumMatch;
        while (common < limit && committed[old - common] == qtok(common)) {
          ++common;
        }
        const auto ep = child_end_pos(child);
        if (4U > parent_depth && 4U <= common) {
          out.ep4 = ep;
          out.has4 = true;
        }
        if (5U > parent_depth && 5U <= common) {
          out.ep5 = ep;
          out.has5 = true;
        }
        if (6U > parent_depth && 6U <= common) {
          out.ep6 = ep;
          out.has6 = true;
        }
        if (10U > parent_depth && 10U <= common) {
          out.ep10 = ep;
          out.has10 = true;
        }
        if ((child & kLeaf) != 0U || common < c_depth ||
            common >= static_cast<std::uint32_t>(qlen)) {
          return out;
        }
        parent = child;
      }
    }

    [[nodiscard]] std::array<std::uint32_t, 3>
    query_exact_4(std::span<const std::uint32_t> committed,
                  std::span<const std::uint32_t> ctx4) const noexcept {
      if (ctx4.size() != kFallbackN || table_.empty() || nodes_.empty()) {
        return {kNone, kNone, kNone};
      }
      const std::uint32_t q0 = ctx4[3];
      const std::uint32_t q1 = ctx4[2];
      const std::uint32_t q2 = ctx4[1];
      const std::uint32_t q3 = ctx4[0];
      std::uint32_t child = find_root_child(committed, q0, q1, q2);
      if (child == 0U) {
        return {kNone, kNone, kNone};
      }
      std::uint32_t old = latest_pos(child);
      std::uint32_t c_depth = child_depth(child);
      if (c_depth >= 4U) {
        return (committed[old - 3U] == q3)
                   ? child_end_pos(child)
                   : std::array<std::uint32_t, 3>{kNone, kNone, kNone};
      }
      if ((child & kLeaf) != 0U) {
        return {kNone, kNone, kNone};
      }
      // c_depth == 3 on an internal node: take one branch step on q3.
      const auto &node = nodes_[child];
      std::uint32_t next_child = 0U;
      if (node.first.child != 0U && node.first.token == q3) {
        next_child = node.first.child;
      } else if (node.second.child != 0U && node.second.token == q3) {
        next_child = node.second.child;
      } else {
        next_child = find_branch_child(committed, child, q3);
      }
      if (next_child == 0U || child_depth(next_child) < 4U) {
        return {kNone, kNone, kNone};
      }
      return child_end_pos(next_child);
    }

  private:
    static std::uint64_t hash_root(std::uint32_t q0, std::uint32_t q1,
                                   std::uint32_t q2) noexcept {
      std::uint64_t key = static_cast<std::uint64_t>(q0);
      key ^= static_cast<std::uint64_t>(q1) * 0xBF58476D1CE4E5B9ULL;
      key ^= static_cast<std::uint64_t>(q2) * 0x94D049BB133111EBULL;
      key = (key ^ (key >> 30U)) * 0xBF58476D1CE4E5B9ULL;
      key = (key ^ (key >> 27U)) * 0x94D049BB133111EBULL;
      return key ^ (key >> 31U);
    }

    static std::uint64_t hash_branch(std::uint32_t parent,
                                     std::uint32_t token) noexcept {
      std::uint64_t key = (static_cast<std::uint64_t>(parent) << 32U) |
                          static_cast<std::uint64_t>(token);
      key = (key ^ (key >> 30U)) * 0xBF58476D1CE4E5B9ULL;
      key = (key ^ (key >> 27U)) * 0x94D049BB133111EBULL;
      return key ^ (key >> 31U);
    }

    [[nodiscard]] std::uint32_t latest_pos(std::uint32_t child) const noexcept {
      return (child & kLeaf) != 0U ? (child ^ kLeaf) : nodes_[child].end_pos[0];
    }

    [[nodiscard]] std::array<std::uint32_t, 3>
    child_end_pos(std::uint32_t child) const noexcept {
      return (child & kLeaf) != 0U
                 ? std::array<std::uint32_t, 3>{child ^ kLeaf, kNone, kNone}
                 : nodes_[child].end_pos;
    }

    [[nodiscard]] std::uint32_t child_depth(std::uint32_t child) const noexcept {
      return (child & kLeaf) != 0U
                 ? std::min<std::uint32_t>(kLongestMatch, (child ^ kLeaf) + 1U)
                 : nodes_[child].depth;
    }

    static void push_end_pos(std::array<std::uint32_t, 3> &ep,
                             std::uint32_t pos) noexcept {
      if (ep[0] != pos) {
        ep[2] = ep[1];
        ep[1] = ep[0];
        ep[0] = pos;
      }
    }

    void ensure_ready() {
      if (nodes_.empty()) {
        nodes_.push_back(Node{});
      }
      if (table_.empty()) {
        table_.assign(kInitialSlots, Edge{});
      }
    }

    void reserve_node_slot() {
      if (nodes_.size() == nodes_.capacity()) {
        const std::size_t cur = nodes_.capacity();
        nodes_.reserve(std::max<std::size_t>(256U, cur + cur / 2U));
      }
    }

    template <typename TokT>
    [[nodiscard]] std::size_t locate_for_insert(std::span<const TokT> tokens,
                                                std::uint32_t parent,
                                                std::uint32_t pos) const noexcept {
      const std::uint32_t depth = nodes_[parent].depth;
      const auto tok0 = static_cast<std::uint32_t>(tokens[pos - depth]);
      std::uint64_t h = 0ULL;
      std::uint32_t t1 = 0U;
      std::uint32_t t2 = 0U;
      if (parent == 0U) {
        t1 = static_cast<std::uint32_t>(tokens[pos - 1U]);
        t2 = static_cast<std::uint32_t>(tokens[pos - 2U]);
        h = hash_root(tok0, t1, t2);
      } else {
        h = hash_branch(parent, tok0);
      }
      const std::size_t mask = table_.size() - 1U;
      for (std::size_t at = static_cast<std::size_t>(h) & mask;;
           at = (at + 1U) & mask) {
        const Edge e = table_[at];
        if (e.child == 0U) {
          return at;
        }
        if (e.parent != parent) {
          continue;
        }
        const std::uint32_t prev = latest_pos(e.child);
        if (static_cast<std::uint32_t>(tokens[prev - depth]) == tok0 &&
            (parent != 0U ||
             (static_cast<std::uint32_t>(tokens[prev - 1U]) == t1 &&
              static_cast<std::uint32_t>(tokens[prev - 2U]) == t2))) {
          return at;
        }
      }
    }

    [[nodiscard]] std::uint32_t
    find_root_child(std::span<const std::uint32_t> committed, std::uint32_t q0,
                    std::uint32_t q1, std::uint32_t q2) const noexcept {
      if (table_.empty()) {
        return 0U;
      }
      const std::size_t mask = table_.size() - 1U;
      for (std::size_t at = static_cast<std::size_t>(hash_root(q0, q1, q2)) & mask;;
           at = (at + 1U) & mask) {
        const Edge e = table_[at];
        if (e.child == 0U) {
          return 0U;
        }
        if (e.parent != 0U) {
          continue;
        }
        const std::uint32_t prev = latest_pos(e.child);
        if (committed[prev] == q0 && committed[prev - 1U] == q1 &&
            committed[prev - 2U] == q2) {
          return e.child;
        }
      }
    }

    [[nodiscard]] std::uint32_t
    find_branch_child(std::span<const std::uint32_t> committed,
                      std::uint32_t parent, std::uint32_t tok) const noexcept {
      if (table_.empty()) {
        return 0U;
      }
      const std::uint32_t depth = nodes_[parent].depth;
      const std::size_t mask = table_.size() - 1U;
      for (std::size_t at = static_cast<std::size_t>(hash_branch(parent, tok)) & mask;;
           at = (at + 1U) & mask) {
        const Edge e = table_[at];
        if (e.child == 0U) {
          return 0U;
        }
        if (e.parent != parent) {
          continue;
        }
        const std::uint32_t prev = latest_pos(e.child);
        if (committed[prev - depth] == tok) {
          return e.child;
        }
      }
    }

    template <typename TokT>
    void grow(std::span<const TokT> tokens) {
      std::vector<Edge> old(table_.size() * 2U);
      table_.swap(old);
      for (const Edge e : old) {
        if (e.child != 0U) {
          table_[locate_for_insert(tokens, e.parent, latest_pos(e.child))] = e;
        }
      }
    }

    template <typename TokT>
    void extend(std::span<const TokT> tokens, std::uint32_t pos) {
      if ((occupied_ + 1U) * 4U > table_.size() * 3U) {
        grow(tokens);
      }
      std::uint32_t parent = 0U;
      for (;;) {
        Node &node = nodes_[parent];
        const std::uint32_t parent_depth = node.depth;
        const auto token = static_cast<std::uint32_t>(tokens[pos - parent_depth]);
        std::uint32_t *link = nullptr;
        if (parent != 0U) {
          if (node.first.child != 0U && node.first.token == token) {
            link = &node.first.child;
          } else if (node.second.child != 0U && node.second.token == token) {
            link = &node.second.child;
          } else if (node.first.child == 0U) {
            node.first = Branch{token, kLeaf | pos};
            return;
          } else if (node.second.child == 0U) {
            node.second = Branch{token, kLeaf | pos};
            return;
          }
        }
        if (link == nullptr) {
          Edge &edge = table_[locate_for_insert(tokens, parent, pos)];
          if (edge.child == 0U) {
            edge = Edge{parent, kLeaf | pos};
            ++occupied_;
            return;
          }
          link = &edge.child;
        }
        const std::uint32_t child = *link;
        const std::uint32_t old = latest_pos(child);
        const std::uint32_t c_depth = child_depth(child);
        std::uint32_t common = (parent != 0U) ? (parent_depth + 1U) : kMinimumMatch;
        while (common < c_depth &&
               static_cast<std::uint32_t>(tokens[pos - common]) ==
                   static_cast<std::uint32_t>(tokens[old - common])) {
          ++common;
        }
        if (common < c_depth) {
          std::array<std::uint32_t, 3> ep = child_end_pos(child);
          push_end_pos(ep, pos);
          const auto idx = static_cast<std::uint32_t>(nodes_.size());
          // Update link before push_back can reallocate nodes_.
          *link = idx;
          Node split{};
          split.depth = common;
          split.end_pos = ep;
          split.first =
              Branch{static_cast<std::uint32_t>(tokens[old - common]), child};
          split.second =
              Branch{static_cast<std::uint32_t>(tokens[pos - common]), kLeaf | pos};
          reserve_node_slot();
          nodes_.push_back(split);
          return;
        }
        if ((child & kLeaf) != 0U) {
          const auto idx = static_cast<std::uint32_t>(nodes_.size());
          // Update link before push_back can reallocate nodes_.
          *link = idx;
          Node promoted{};
          promoted.depth = c_depth;
          promoted.end_pos = {pos, old, kNone};
          if (c_depth < kLongestMatch && pos >= c_depth) {
            promoted.first = Branch{
                static_cast<std::uint32_t>(tokens[pos - c_depth]), kLeaf | pos};
          }
          reserve_node_slot();
          nodes_.push_back(promoted);
          return;
        }
        push_end_pos(nodes_[child].end_pos, pos);
        if (c_depth == kLongestMatch || pos < c_depth) {
          return;
        }
        parent = child;
      }
    }

    std::vector<Node> nodes_{};
    std::vector<Edge> table_{};
    std::size_t occupied_ = 0U;
    std::uint32_t trie_len_ = 0U;
    std::uint64_t trie_tail_sig_ = 0ULL;
  };

  struct TrieStorage {
    ReversePrefixTrie trie{};
    std::unique_ptr<std::array<RejectSlot, kRejectSlots>> reject_table{};

    TrieStorage() = default;
    TrieStorage(const TrieStorage &other)
        : trie(other.trie),
          reject_table(other.reject_table
                           ? std::make_unique<std::array<RejectSlot, kRejectSlots>>(
                                 *other.reject_table)
                           : nullptr) {}
    TrieStorage &operator=(const TrieStorage &other) {
      if (this == &other) {
        return *this;
      }
      trie = other.trie;
      reject_table = other.reject_table
                         ? std::make_unique<std::array<RejectSlot, kRejectSlots>>(
                               *other.reject_table)
                         : nullptr;
      return *this;
    }

    [[nodiscard]] std::size_t allocated_bytes() const noexcept {
      return trie.allocated_bytes() +
             (reject_table ? sizeof(*reject_table) : 0U);
    }

    [[nodiscard]] std::size_t logical_bytes() const noexcept {
      return trie.logical_bytes() +
             (reject_table ? sizeof(*reject_table) : 0U);
    }
  };

  struct LegacyStorage {
    Table sets10{};
    Table sets6{};
    Table sets5{};
    Table sets4{};
    std::array<RejectSlot, kRejectSlots> reject_table{};
    TreeSuffixAutomaton sam{};
  };

  TrieStorage &ensure_trie_storage() {
    if (!trie_storage_) {
      trie_storage_ = std::make_unique<TrieStorage>();
    }
    return *trie_storage_;
  }

  LegacyStorage &ensure_legacy_storage() {
    if (!legacy_storage_) {
      legacy_storage_ = std::make_unique<LegacyStorage>();
    }
    return *legacy_storage_;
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
    has_rejections_ = true;
    std::array<RejectSlot, kRejectSlots> *table = nullptr;
    if (using_reverse_trie()) {
      TrieStorage &st = ensure_trie_storage();
      if (!st.reject_table) {
        st.reject_table =
            std::make_unique<std::array<RejectSlot, kRejectSlots>>();
      }
      table = st.reject_table.get();
    } else {
      table = &ensure_legacy_storage().reject_table;
    }
    RejectSlot &slot =
        (*table)[static_cast<std::uint32_t>(h) & (kRejectSlots - 1U)];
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
    const std::array<RejectSlot, kRejectSlots> *ctable =
        trie_storage_ ? trie_storage_->reject_table.get()
                      : (legacy_storage_ ? &legacy_storage_->reject_table
                                         : nullptr);
    if (!ctable) {
      return;
    }
    auto *table = const_cast<std::array<RejectSlot, kRejectSlots> *>(ctable);
    RejectSlot &slot =
        (*table)[static_cast<std::uint32_t>(h) & (kRejectSlots - 1U)];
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
    if (!has_rejections_) {
      return false;
    }
    const std::array<RejectSlot, kRejectSlots> *table =
        trie_storage_ ? trie_storage_->reject_table.get()
                      : (legacy_storage_ ? &legacy_storage_->reject_table
                                         : nullptr);
    if (!table) {
      return false;
    }
    const RejectSlot &slot =
        (*table)[static_cast<std::uint32_t>(reject_h) & (kRejectSlots - 1U)];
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
    if (q4.size() != kFallbackN) {
      return std::nullopt;
    }
    const std::size_t total = committed.size();
    if (trie_storage_) {
      const auto ep = trie_storage_->trie.query_exact_4(committed, q4);
      for (const std::uint32_t pos : ep) {
        if (pos == ReversePrefixTrie::kNone || pos == exclude_end_pos ||
            pos + 1U < kFallbackN ||
            static_cast<std::size_t>(pos) + 1U >= total ||
            !is_generated_pos(pos + 1U) ||
            committed[pos + 1U] != expected_next) {
          continue;
        }
        return pos;
      }
      return std::nullopt;
    }
    if (!legacy_storage_) {
      return std::nullopt;
    }
    const std::uint64_t h = hash_span(q4);
    const auto &set =
        legacy_storage_->sets4[static_cast<std::uint32_t>(h) & (kSetsPerOrder - 1U)];
    const std::uint32_t gen = generation_;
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
  lookup_candidate_from_positions(std::span<const std::uint32_t> positions,
                                  std::span<const std::uint32_t> committed,
                                  std::span<const std::uint32_t> query,
                                  std::uint64_t reject_h) const noexcept {
    const std::uint32_t n = static_cast<std::uint32_t>(query.size());
    const std::size_t total = committed.size();
    const std::size_t limit = positions.size();
    for (std::size_t p = 0U; p < limit; ++p) {
      const std::uint32_t end_pos = positions[p];
      if (end_pos == ReversePrefixTrie::kNone || end_pos + 1U < n ||
          static_cast<std::size_t>(end_pos) + 1U >= total) {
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
      for (std::size_t p2 = p + 1U; p2 < limit; ++p2) {
        const std::uint32_t other = positions[p2];
        if (other == ReversePrefixTrie::kNone || other == end_pos ||
            other + 1U < n || static_cast<std::size_t>(other) + 1U >= total) {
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
    for (std::uint32_t w = 0U; w < kWays; ++w) {
      const Bucket &b = set[w];
      if (b.gen != gen || b.tag != h) {
        continue;
      }
      const std::uint32_t limit =
          std::min<std::uint32_t>(b.count, kPositionsPerBucket);
      const auto res = lookup_candidate_from_positions(
          std::span<const std::uint32_t>(b.end_positions.data(), limit),
          committed, query, reject_h);
      if (res.has_value()) {
        return res;
      }
      // Preserve exact legacy behavior: if a bucket matched query and hit
      // branching_at_zero, return nullopt immediately without probing other ways.
      const std::uint32_t n = static_cast<std::uint32_t>(query.size());
      const std::size_t total = committed.size();
      for (std::uint32_t p = 0U; p < limit; ++p) {
        const std::uint32_t end_pos = b.end_positions[p];
        if (end_pos + 1U < n || static_cast<std::size_t>(end_pos) + 1U >= total ||
            is_rejected(reject_h, committed[end_pos + 1U])) {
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
        if (exact) {
          return std::nullopt;
        }
      }
    }
    return std::nullopt;
  }

  [[nodiscard]] bool
  is_q4_branching_at_zero(std::span<const std::uint32_t> committed,
                          std::span<const std::uint32_t> q4,
                          std::uint64_t reject_h) const noexcept {
    if (q4.size() != kFallbackN) {
      return false;
    }
    const std::size_t total = committed.size();
    if (trie_storage_) {
      const auto ep = trie_storage_->trie.query_exact_4(committed, q4);
      std::optional<std::uint32_t> first_prompt_next;
      std::optional<std::uint32_t> first_gen_next;
      for (const std::uint32_t pos : ep) {
        if (pos == ReversePrefixTrie::kNone || pos + 1U < kFallbackN ||
            static_cast<std::size_t>(pos) + 1U >= total) {
          continue;
        }
        const std::uint32_t nxt = committed[pos + 1U];
        if (is_rejected(reject_h, nxt)) {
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
      return false;
    }
    if (!legacy_storage_) {
      return false;
    }
    const std::uint64_t h = hash_span(q4);
    const auto &set =
        legacy_storage_->sets4[static_cast<std::uint32_t>(h) & (kSetsPerOrder - 1U)];
    const std::uint32_t gen = generation_;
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
    if ((!trie_storage_ && !legacy_storage_) || query_tail.size() < kFallbackN) {
      return {};
    }
    const auto q4 = query_tail.last(kFallbackN);
    const std::uint64_t reject_h = hash_span(q4);

    CandidateDraft best{};
    auto eval_cand = [&](std::optional<MatchCandidate> cand, std::uint32_t n) {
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

    if (trie_storage_) {
      const auto hits =
          trie_storage_->trie.query_fixed_orders(committed, query_tail);
      if (hits.has10 && query_tail.size() >= kLongN) {
        eval_cand(lookup_candidate_from_positions(hits.ep10, committed,
                                                  query_tail.last(kLongN),
                                                  reject_h),
                  kLongN);
      }
      if (hits.has6 && query_tail.size() >= kPrimaryN) {
        eval_cand(lookup_candidate_from_positions(hits.ep6, committed,
                                                  query_tail.last(kPrimaryN),
                                                  reject_h),
                  kPrimaryN);
      }
      if (hits.has5 && query_tail.size() >= kMidN) {
        eval_cand(lookup_candidate_from_positions(hits.ep5, committed,
                                                  query_tail.last(kMidN),
                                                  reject_h),
                  kMidN);
      }
      if (hits.has4 && query_tail.size() >= kFallbackN) {
        eval_cand(lookup_candidate_from_positions(hits.ep4, committed,
                                                  query_tail.last(kFallbackN),
                                                  reject_h),
                  kFallbackN);
      }
    } else {
      auto consider = [&](const Table &table, std::uint32_t n) {
        if (query_tail.size() < n) {
          return;
        }
        eval_cand(lookup_candidate(table, committed, query_tail.last(n), reject_h),
                  n);
      };
      consider(legacy_storage_->sets10, kLongN);
      consider(legacy_storage_->sets6, kPrimaryN);
      consider(legacy_storage_->sets5, kMidN);
      consider(legacy_storage_->sets4, kFallbackN);
    }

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

  struct TreeMatchCandidate {
    std::uint32_t end_pos = 0U;
    bool from_generated = false;
    std::optional<std::uint32_t> alt_same_end_pos{};
    std::optional<std::uint32_t> alt_diff_end_pos{};
    bool alt_diff_from_generated = false;
  };

  [[nodiscard]] std::optional<TreeMatchCandidate>
  lookup_tree_candidates_from_positions(
      std::span<const std::uint32_t> positions,
      std::span<const std::uint32_t> committed,
      std::span<const std::uint32_t> query,
      std::uint64_t reject_h) const noexcept {
    const std::uint32_t n = static_cast<std::uint32_t>(query.size());
    const std::size_t total = committed.size();
    const std::size_t limit = positions.size();
    for (std::size_t p = 0U; p < limit; ++p) {
      const std::uint32_t end_pos = positions[p];
      if (end_pos == ReversePrefixTrie::kNone || end_pos + 1U < n ||
          static_cast<std::size_t>(end_pos) + 1U >= total) {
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
      std::optional<std::uint32_t> alt_same_pos;
      std::optional<std::uint32_t> alt_diff_pos;
      bool alt_diff_gen = false;
      bool alt_diff_same_domain = false;
      for (std::size_t p2 = p + 1U; p2 < limit; ++p2) {
        const std::uint32_t other = positions[p2];
        if (other == ReversePrefixTrie::kNone || other == end_pos ||
            other + 1U < n || static_cast<std::size_t>(other) + 1U >= total) {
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
          if (!alt_same_pos.has_value()) {
            alt_same_pos = other;
          }
        } else {
          const bool other_gen = is_generated_pos(other + 1U);
          const bool same_dom = (other_gen == best_gen);
          if (!alt_diff_pos.has_value() || (same_dom && !alt_diff_same_domain)) {
            alt_diff_pos = other;
            alt_diff_gen = other_gen;
            alt_diff_same_domain = same_dom;
          }
        }
      }
      return TreeMatchCandidate{
          .end_pos = end_pos,
          .from_generated = best_gen,
          .alt_same_end_pos = alt_same_pos,
          .alt_diff_end_pos = alt_diff_pos,
          .alt_diff_from_generated = alt_diff_gen,
      };
    }
    return std::nullopt;
  }

  [[nodiscard]] std::optional<TreeMatchCandidate>
  lookup_tree_candidates(const Table &table,
                         std::span<const std::uint32_t> committed,
                         std::span<const std::uint32_t> query,
                         std::uint64_t reject_h) const noexcept {
    const std::uint64_t h = hash_span(query);
    const auto &set = table[static_cast<std::uint32_t>(h) & (kSetsPerOrder - 1U)];
    const std::uint32_t gen = generation_;
    for (std::uint32_t w = 0U; w < kWays; ++w) {
      const Bucket &b = set[w];
      if (b.gen != gen || b.tag != h) {
        continue;
      }
      const std::uint32_t limit =
          std::min<std::uint32_t>(b.count, kPositionsPerBucket);
      const auto res = lookup_tree_candidates_from_positions(
          std::span<const std::uint32_t>(b.end_positions.data(), limit),
          committed, query, reject_h);
      if (res.has_value()) {
        return res;
      }
    }
    return std::nullopt;
  }

  struct TreeCandidateDraft {
    TreeDraftProposal prop{};
    std::array<std::uint32_t, kMaxDraft> primary_tokens{};
  };

  TreeCandidateDraft build_tree_candidate(
      std::span<const std::uint32_t> committed, TreeMatchCandidate cand,
      std::uint32_t order, std::uint32_t limit_k) const noexcept {
    const std::uint32_t end_pos = cand.end_pos;
    const std::size_t total = committed.size();
    const std::size_t avail = total - (static_cast<std::size_t>(end_pos) + 1U);
    const std::uint32_t raw_count =
        static_cast<std::uint32_t>(std::min<std::size_t>(limit_k, avail));
    TreeCandidateDraft out{};
    std::uint32_t count = 0U;
    bool truncated = false;
    std::optional<std::uint32_t> ds_fork_depth;
    std::size_t ds_alt_start = 0U;

    for (std::uint32_t i = 0U; i < raw_count; ++i) {
      const std::size_t pos_i = static_cast<std::size_t>(end_pos) + 1U + i;
      const std::uint32_t tok = committed[pos_i];
      if (i >= 1U && pos_i >= kFallbackN) {
        const auto ctx4 = committed.subspan(pos_i - kFallbackN, kFallbackN);
        const std::uint64_t h4 = hash_span(ctx4);
        if (is_rejected(h4, tok)) {
          truncated = true;
          break;
        }
        if (!cand.alt_diff_end_pos.has_value() &&
            cand.alt_same_end_pos.has_value() && !ds_fork_depth.has_value()) {
          const std::size_t alt_i =
              static_cast<std::size_t>(*cand.alt_same_end_pos) + 1U + i;
          if (alt_i < total && committed[alt_i] != tok &&
              !is_rejected(h4, committed[alt_i])) {
            ds_fork_depth = i;
            ds_alt_start = alt_i;
          }
        }
      }
      out.primary_tokens[count++] = tok;
    }

    out.prop.primary = DraftProposal{
        .count = count,
        .raw_count = raw_count,
        .matched_order = order,
        .from_generated = cand.from_generated,
        .truncated_by_lcp = truncated,
        .match_end_pos = end_pos,
    };

    if (count > 0U) {
      std::optional<std::size_t> alt_start;
      std::uint32_t alt_fork_d = 0U;
      bool alt_from_gen = false;
      std::uint32_t alt_match_end = 0U;
      if (cand.alt_diff_end_pos.has_value()) {
        alt_start = static_cast<std::size_t>(*cand.alt_diff_end_pos) + 1U;
        alt_fork_d = 0U;
        alt_from_gen = cand.alt_diff_from_generated;
        alt_match_end = *cand.alt_diff_end_pos;
      } else if (ds_fork_depth.has_value() && *ds_fork_depth < count) {
        alt_start = ds_alt_start;
        alt_fork_d = *ds_fork_depth;
        alt_from_gen = is_generated_pos(static_cast<std::uint32_t>(ds_alt_start));
        alt_match_end = *cand.alt_same_end_pos;
      }
      if (alt_start.has_value() && *alt_start < total && alt_fork_d < limit_k) {
        const std::uint32_t alt_limit = limit_k - alt_fork_d;
        const std::size_t alt_avail = total - *alt_start;
        const std::uint32_t alt_raw = static_cast<std::uint32_t>(
            std::min<std::size_t>(alt_limit, alt_avail));
        std::uint32_t alt_cnt = 0U;
        for (std::uint32_t j = 0U; j < alt_raw; ++j) {
          const std::size_t apos = *alt_start + j;
          const std::uint32_t atok = committed[apos];
          if (j >= 1U && apos >= kFallbackN) {
            const auto ctx4 = committed.subspan(apos - kFallbackN, kFallbackN);
            if (is_rejected(hash_span(ctx4), atok)) {
              break;
            }
          }
          out.prop.alt_tokens[alt_cnt++] = atok;
        }
        if (alt_cnt > 0U) {
          out.prop.alt_fork_depth = alt_fork_d;
          out.prop.alt = DraftProposal{
              .count = alt_cnt,
              .raw_count = alt_raw,
              .matched_order = order,
              .from_generated = alt_from_gen,
              .truncated_by_lcp = false,
              .match_end_pos = alt_match_end,
          };
        }
      }
    }
    return out;
  }

  TreeDraftProposal select_best_tree_proposal(
      std::span<const std::uint32_t> committed,
      std::span<const std::uint32_t> query_tail, std::uint32_t limit_k,
      std::vector<std::uint32_t> &out_draft) {
    if ((!trie_storage_ && !legacy_storage_) || query_tail.size() < kFallbackN) {
      return {};
    }
    const auto q4 = query_tail.last(kFallbackN);
    const std::uint64_t reject_h = hash_span(q4);

    TreeCandidateDraft best{};
    auto eval_cand = [&](std::optional<TreeMatchCandidate> cand, std::uint32_t n) {
      if (!cand.has_value()) {
        return;
      }
      const TreeCandidateDraft cur =
          build_tree_candidate(committed, *cand, n, limit_k);
      if (cur.prop.primary.count == 0U) {
        return;
      }
      if (best.prop.primary.count == 0U ||
          (cur.prop.primary.count > best.prop.primary.count &&
           best.prop.primary.count < 4U)) {
        best = cur;
      }
    };

    if (trie_storage_) {
      const auto hits =
          trie_storage_->trie.query_fixed_orders(committed, query_tail);
      if (hits.has10 && query_tail.size() >= kLongN) {
        eval_cand(lookup_tree_candidates_from_positions(
                      hits.ep10, committed, query_tail.last(kLongN), reject_h),
                  kLongN);
      }
      if (hits.has6 && query_tail.size() >= kPrimaryN) {
        eval_cand(lookup_tree_candidates_from_positions(
                      hits.ep6, committed, query_tail.last(kPrimaryN), reject_h),
                  kPrimaryN);
      }
      if (hits.has5 && query_tail.size() >= kMidN) {
        eval_cand(lookup_tree_candidates_from_positions(
                      hits.ep5, committed, query_tail.last(kMidN), reject_h),
                  kMidN);
      }
      if (hits.has4 && query_tail.size() >= kFallbackN) {
        eval_cand(lookup_tree_candidates_from_positions(
                      hits.ep4, committed, query_tail.last(kFallbackN), reject_h),
                  kFallbackN);
      }
    } else {
      auto consider = [&](const Table &table, std::uint32_t n) {
        if (query_tail.size() < n) {
          return;
        }
        eval_cand(lookup_tree_candidates(table, committed, query_tail.last(n),
                                         reject_h),
                  n);
      };
      consider(legacy_storage_->sets10, kLongN);
      consider(legacy_storage_->sets6, kPrimaryN);
      consider(legacy_storage_->sets5, kMidN);
      consider(legacy_storage_->sets4, kFallbackN);
    }

    if (best.prop.primary.count == 0U) {
      return {};
    }
    out_draft.assign(best.primary_tokens.begin(),
                     best.primary_tokens.begin() + best.prop.primary.count);
    last_match_ngram_order_ = best.prop.primary.matched_order;
    last_match_from_generated_ = best.prop.primary.from_generated;
    proposed_tokens_ += best.prop.primary.count;
    return best.prop;
  }

  // [MODEL:Qwen3.8-27B] Stage 8B: Exact 3..64-gram Suffix Automaton tree proposal
  // (no 8192-bucket collisions, no 4-gram reject_table mid-chain truncation).
  // [MODEL:Qwen4-35B-A3B] Stage 5A (WI-D3): Uses ReversePrefixTrie when enabled.
  TreeDraftProposal select_sam_tree_proposal(
      std::span<const std::uint32_t> committed, std::uint32_t anchor,
      std::uint32_t limit_k, std::vector<std::uint32_t> &out_draft) {
    if ((!trie_storage_ && !legacy_storage_) || committed.size() < 2U ||
        limit_k == 0U) {
      return {};
    }
    std::uint32_t match_len = 0U;
    std::array<std::uint32_t, 3> end_pos{TreeSuffixAutomaton::kNone,
                                         TreeSuffixAutomaton::kNone,
                                         TreeSuffixAutomaton::kNone};
    if (trie_storage_) {
      const auto hit = trie_storage_->trie.query(committed, anchor);
      match_len = hit.match_len;
      end_pos = hit.end_pos;
    } else {
      const auto hit = legacy_storage_->sam.query(anchor);
      match_len = hit.match_len;
      end_pos = hit.end_pos;
    }
    if (match_len < 3U || end_pos[0] == TreeSuffixAutomaton::kNone) {
      return {};
    }
    const std::size_t n = committed.size();
    auto vtok = [&](std::size_t idx) noexcept -> std::uint32_t {
      return (idx < n) ? committed[idx] : anchor;
    };

    std::uint32_t prim_end = end_pos[0];
    if (prim_end >= n) {
      return {};
    }
    if (prim_end + 1U == n && end_pos[1] != TreeSuffixAutomaton::kNone &&
        end_pos[1] + 1U < n) {
      prim_end = end_pos[1];
    }
    const std::size_t avail = n - static_cast<std::size_t>(prim_end);
    const std::uint32_t count =
        static_cast<std::uint32_t>(std::min<std::size_t>(limit_k, avail));
    if (count == 0U) {
      return {};
    }

    out_draft.resize(count);
    for (std::uint32_t i = 0U; i < count; ++i) {
      out_draft[i] = vtok(static_cast<std::size_t>(prim_end) + 1U + i);
    }

    TreeDraftProposal prop{};
    prop.primary = DraftProposal{
        .count = count,
        .raw_count = count,
        .matched_order = match_len,
        .from_generated = is_generated_pos(prim_end + 1U),
        .truncated_by_lcp = false,
        .match_end_pos = prim_end,
    };

    for (std::uint32_t k = 0U; k < 3U; ++k) {
      const std::uint32_t alt_end = end_pos[k];
      if (alt_end == TreeSuffixAutomaton::kNone || alt_end == prim_end ||
          alt_end >= n) {
        continue;
      }
      const std::size_t alt_total_avail = n - static_cast<std::size_t>(alt_end);
      const std::uint32_t shared_lim = static_cast<std::uint32_t>(
          std::min<std::size_t>(count, alt_total_avail));
      std::optional<std::uint32_t> fork_d;
      for (std::uint32_t i = 0U; i < shared_lim; ++i) {
        if (vtok(static_cast<std::size_t>(alt_end) + 1U + i) != out_draft[i]) {
          fork_d = i;
          break;
        }
      }
      if (!fork_d.has_value() || *fork_d >= limit_k) {
        continue;
      }
      const std::uint32_t alt_lim = limit_k - *fork_d;
      const std::size_t alt_start =
          static_cast<std::size_t>(alt_end) + 1U + *fork_d;
      const std::size_t alt_rem = (n + 1U) - alt_start;
      const std::uint32_t alt_cnt =
          static_cast<std::uint32_t>(std::min<std::size_t>(alt_lim, alt_rem));
      if (alt_cnt == 0U) {
        continue;
      }
      for (std::uint32_t j = 0U; j < alt_cnt; ++j) {
        prop.alt_tokens[j] = vtok(alt_start + j);
      }
      prop.alt_fork_depth = *fork_d;
      prop.alt = DraftProposal{
          .count = alt_cnt,
          .raw_count = alt_cnt,
          .matched_order = match_len,
          .from_generated =
              is_generated_pos(static_cast<std::uint32_t>(alt_start)),
          .truncated_by_lcp = false,
          .match_end_pos = alt_end,
      };
      break;
    }

    last_match_ngram_order_ = prop.primary.matched_order;
    last_match_from_generated_ = prop.primary.from_generated;
    proposed_tokens_ += prop.primary.count;
    return prop;
  }

  std::uint32_t generation_ = 1U;
  std::uint32_t indexed_len_ = 0U;
  std::uint32_t prompt_boundary_pos_ = 0U;
  std::uint32_t last_match_ngram_order_ = 0U;
  bool last_match_from_generated_ = false;
  bool has_rejections_ = false;
  std::optional<bool> force_reverse_trie_{};
  std::uint64_t tail_hash_ = 0ULL;
  std::uint64_t proposed_tokens_ = 0ULL;
  std::uint64_t accepted_tokens_ = 0ULL;
  std::array<TreeBucketStats, 6> tree_accept_stats_{};
  std::unique_ptr<TrieStorage> trie_storage_{};
  std::unique_ptr<LegacyStorage> legacy_storage_{};
};

} // namespace omlx::m5
