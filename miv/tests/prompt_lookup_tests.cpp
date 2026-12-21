#include "omlx_m5/prompt_lookup.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using omlx::m5::PromptLookupDrafter;

constexpr std::uint32_t kNone = 0xFFFFFFFFU;
constexpr std::uint32_t kMinMatch = 3U;
constexpr std::uint32_t kLongestMatch = 64U;

void require(bool cond, const std::string &msg) {
  if (!cond) {
    throw std::runtime_error(msg);
  }
}

struct BruteHit {
  std::uint32_t match_len = 0U;
  std::array<std::uint32_t, 3> end_pos{kNone, kNone, kNone};
};

BruteHit brute_query(std::span<const std::uint32_t> committed,
                     std::uint32_t anchor) {
  const std::size_t n = committed.size();
  if (n < 2U) {
    return {};
  }
  const std::uint32_t max_qlen = static_cast<std::uint32_t>(
      std::min<std::size_t>(kLongestMatch, n + 1U));
  auto qtok = [&](std::uint32_t d) -> std::uint32_t {
    return (d == 0U) ? anchor : committed[n - d];
  };
  BruteHit best{};
  for (std::size_t end_s = n; end_s-- > (kMinMatch - 1U);) {
    const std::uint32_t end = static_cast<std::uint32_t>(end_s);
    const std::uint32_t max_len = std::min<std::uint32_t>(max_qlen, end + 1U);
    std::uint32_t len = 0U;
    while (len < max_len && committed[end - len] == qtok(len)) {
      ++len;
    }
    if (len < kMinMatch) {
      continue;
    }
    if (len > best.match_len) {
      best.match_len = len;
      best.end_pos = {end, kNone, kNone};
    } else if (len == best.match_len) {
      if (best.end_pos[1] == kNone) {
        best.end_pos[1] = end;
      } else if (best.end_pos[2] == kNone) {
        best.end_pos[2] = end;
      }
    }
  }
  return best;
}

PromptLookupDrafter::TreeDraftProposal
build_tree_from_hit(std::span<const std::uint32_t> committed,
                    std::uint32_t anchor, std::uint32_t limit_k,
                    std::uint32_t prompt_boundary_pos, const BruteHit &hit,
                    std::vector<std::uint32_t> &out_draft) {
  out_draft.clear();
  if (hit.match_len < 3U || hit.end_pos[0] == kNone || limit_k == 0U) {
    return {};
  }
  const std::size_t n = committed.size();
  auto vtok = [&](std::size_t idx) -> std::uint32_t {
    return (idx < n) ? committed[idx] : anchor;
  };
  auto is_gen = [&](std::uint32_t next_pos) -> bool {
    return prompt_boundary_pos > 0U && next_pos >= prompt_boundary_pos;
  };

  std::uint32_t prim_end = hit.end_pos[0];
  if (prim_end >= n) {
    return {};
  }
  if (prim_end + 1U == n && hit.end_pos[1] != kNone &&
      hit.end_pos[1] + 1U < n) {
    prim_end = hit.end_pos[1];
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
  PromptLookupDrafter::TreeDraftProposal prop{};
  prop.primary = PromptLookupDrafter::DraftProposal{
      .count = count,
      .raw_count = count,
      .matched_order = hit.match_len,
      .from_generated = is_gen(prim_end + 1U),
      .truncated_by_lcp = false,
      .match_end_pos = prim_end,
  };
  for (std::uint32_t k = 0U; k < 3U; ++k) {
    const std::uint32_t alt_end = hit.end_pos[k];
    if (alt_end == kNone || alt_end == prim_end || alt_end >= n) {
      continue;
    }
    const std::size_t alt_total_avail = n - static_cast<std::size_t>(alt_end);
    const std::uint32_t shared_lim = static_cast<std::uint32_t>(
        std::min<std::size_t>(count, alt_total_avail));
    bool found_fork = false;
    std::uint32_t fork_d = 0U;
    for (std::uint32_t i = 0U; i < shared_lim; ++i) {
      if (vtok(static_cast<std::size_t>(alt_end) + 1U + i) != out_draft[i]) {
        fork_d = i;
        found_fork = true;
        break;
      }
    }
    if (!found_fork || fork_d >= limit_k) {
      continue;
    }
    const std::uint32_t alt_lim = limit_k - fork_d;
    const std::size_t alt_start =
        static_cast<std::size_t>(alt_end) + 1U + fork_d;
    const std::size_t alt_rem = (n + 1U) - alt_start;
    const std::uint32_t alt_cnt =
        static_cast<std::uint32_t>(std::min<std::size_t>(alt_lim, alt_rem));
    if (alt_cnt == 0U) {
      continue;
    }
    for (std::uint32_t j = 0U; j < alt_cnt; ++j) {
      prop.alt_tokens[j] = vtok(alt_start + j);
    }
    prop.alt_fork_depth = fork_d;
    prop.alt = PromptLookupDrafter::DraftProposal{
        .count = alt_cnt,
        .raw_count = alt_cnt,
        .matched_order = hit.match_len,
        .from_generated = is_gen(static_cast<std::uint32_t>(alt_start)),
        .truncated_by_lcp = false,
        .match_end_pos = alt_end,
    };
    break;
  }
  return prop;
}

bool draft_meta_eq(const PromptLookupDrafter::DraftProposal &a,
                   const PromptLookupDrafter::DraftProposal &b) {
  return a.count == b.count && a.raw_count == b.raw_count &&
         a.matched_order == b.matched_order &&
         a.from_generated == b.from_generated &&
         a.truncated_by_lcp == b.truncated_by_lcp &&
         a.match_end_pos == b.match_end_pos;
}

void assert_tree_eq(const PromptLookupDrafter::TreeDraftProposal &a,
                    const std::vector<std::uint32_t> &ad,
                    const PromptLookupDrafter::TreeDraftProposal &b,
                    const std::vector<std::uint32_t> &bd,
                    const std::string &ctx) {
  if (!draft_meta_eq(a.primary, b.primary) || ad != bd ||
      !draft_meta_eq(a.alt, b.alt) || a.alt_fork_depth != b.alt_fork_depth) {
    throw std::runtime_error(
        ctx + ": mismatch primary=(" + std::to_string(a.primary.count) + "," +
        std::to_string(a.primary.matched_order) + "," +
        std::to_string(a.primary.match_end_pos) + "," +
        std::to_string(a.primary.from_generated) + ") vs (" +
        std::to_string(b.primary.count) + "," +
        std::to_string(b.primary.matched_order) + "," +
        std::to_string(b.primary.match_end_pos) + "," +
        std::to_string(b.primary.from_generated) + ") alt=(" +
        std::to_string(a.alt.count) + "," + std::to_string(a.alt_fork_depth) +
        "," + std::to_string(a.alt.match_end_pos) + ") vs (" +
        std::to_string(b.alt.count) + "," + std::to_string(b.alt_fork_depth) +
        "," + std::to_string(b.alt.match_end_pos) + ")");
  }
  for (std::uint32_t i = 0U; i < a.alt.count; ++i) {
    if (a.alt_tokens[i] != b.alt_tokens[i]) {
      throw std::runtime_error(ctx + ": alt_tokens[" + std::to_string(i) +
                               "] mismatch");
    }
  }
}

void check_sequence_parity(const std::vector<std::uint32_t> &tokens,
                           const std::string &name,
                           std::uint32_t max_draft_k = 15U,
                           std::size_t boundary = 0U,
                           bool check_brute = true) {
  PromptLookupDrafter trie(true);
  PromptLookupDrafter legacy(false);
  if (boundary > 0U) {
    trie.set_prompt_boundary(boundary);
    legacy.set_prompt_boundary(boundary);
  }
  std::vector<std::uint32_t> td, ld, bd;
  for (std::size_t sz = 2U; sz < tokens.size(); ++sz) {
    const auto committed = std::span<const std::uint32_t>(tokens).first(sz);
    const std::uint32_t anchor = tokens[sz];
    const auto tp = trie.propose_for_tree(committed, anchor, max_draft_k, td, true);
    const auto lp =
        legacy.propose_for_tree(committed, anchor, max_draft_k, ld, true);
    assert_tree_eq(tp, td, lp, ld,
                   name + " [trie vs legacy] sz=" + std::to_string(sz));
    if (check_brute) {
      const BruteHit bh = brute_query(committed, anchor);
      const auto bp = build_tree_from_hit(
          committed, anchor,
          std::min<std::uint32_t>(max_draft_k, PromptLookupDrafter::kMaxDraft),
          static_cast<std::uint32_t>(boundary), bh, bd);
      assert_tree_eq(tp, td, bp, bd,
                     name + " [trie vs brute] sz=" + std::to_string(sz));
    }
    require(trie.last_match_ngram_order() == legacy.last_match_ngram_order() &&
                trie.last_match_from_generated() ==
                    legacy.last_match_from_generated() &&
                trie.proposed_tokens() == legacy.proposed_tokens(),
            name + ": metadata mismatch at sz=" + std::to_string(sz));
  }
}

void test_exhaustive_tree_parity() {
  std::mt19937 rng(20261221U);

  // Single-token run & token ID 0 edge cases.
  check_sequence_parity(std::vector<std::uint32_t>(300U, 7U), "run_7x300");
  check_sequence_parity(std::vector<std::uint32_t>(300U, 0U), "run_0x300");
  {
    std::vector<std::uint32_t> after_other(300U, 7U);
    after_other[0] = 5U;
    check_sequence_parity(after_other, "run_after_other");
  }
  {
    std::vector<std::uint32_t> zero_after_one(160U, 0U);
    zero_after_one[0] = 1U;
    zero_after_one[40] = 2U;
    zero_after_one[80] = 0U;
    zero_after_one[120] = 3U;
    check_sequence_parity(zero_after_one, "zero_after_one");
  }

  // Leaf promotion at pos=2 (old+1 == 3) and at pos=63 (depth == 64).
  {
    std::vector<std::uint32_t> promo = {0U, 1U, 2U, 99U, 0U, 1U, 2U, 88U,
                                        77U, 0U, 1U, 2U, 66U, 0U, 1U, 2U};
    check_sequence_parity(promo, "leaf_promo_pos2");
    std::vector<std::uint32_t> promo64;
    for (std::uint32_t i = 0U; i < 64U; ++i) {
      promo64.push_back(i);
    }
    promo64.push_back(999U);
    for (std::uint32_t i = 0U; i < 64U; ++i) {
      promo64.push_back(i);
    }
    promo64.push_back(888U);
    for (std::uint32_t i = 0U; i < 64U; ++i) {
      promo64.push_back(i);
    }
    check_sequence_parity(promo64, "leaf_promo_pos64");
  }

  // Periods with and without breaks.
  for (const std::uint32_t period : {2U, 3U, 7U, 63U, 64U, 65U}) {
    std::vector<std::uint32_t> seq;
    seq.reserve(320U);
    for (std::uint32_t i = 0U; i < 320U; ++i) {
      seq.push_back(i % period);
    }
    check_sequence_parity(seq, "period_" + std::to_string(period), 15U, 160U);
    for (std::size_t i = 25U; i < seq.size(); i += 50U) {
      seq[i] = 1000U;
    }
    check_sequence_parity(seq, "period_break_" + std::to_string(period), 15U,
                          160U);
  }

  // Random alphabets with copied 150-token stretches.
  for (const std::uint32_t alpha : {2U, 3U, 4U, 8U, 50U, 150000U}) {
    std::uniform_int_distribution<std::uint32_t> dist(0U, alpha - 1U);
    std::vector<std::uint32_t> seq(900U);
    for (auto &v : seq) {
      v = dist(rng);
    }
    for (std::size_t at = 300U; at + 160U < seq.size(); at += 260U) {
      const std::size_t from = rng() % (at - 160U);
      std::copy_n(seq.begin() + static_cast<std::ptrdiff_t>(from), 150U,
                  seq.begin() + static_cast<std::ptrdiff_t>(at));
    }
    check_sequence_parity(seq, "alpha_" + std::to_string(alpha), 15U, 450U);
  }

  // 512+ revisited branches forcing inline first/second + hash table spills & grow.
  {
    std::vector<std::uint32_t> seq{7U, 8U, 9U};
    for (std::uint32_t i = 0U; i < 512U; ++i) {
      seq.push_back(1U);
      seq.push_back(std::numeric_limits<std::uint32_t>::max() - i);
      seq.push_back(7U);
      seq.push_back(8U);
      seq.push_back(9U);
    }
    for (std::uint32_t i = 512U; i > 0U; --i) {
      seq.push_back(2U);
      seq.push_back(std::numeric_limits<std::uint32_t>::max() - (i - 1U));
      seq.push_back(7U);
      seq.push_back(8U);
      seq.push_back(9U);
    }
    // Check vs legacy & brute on sampled tail (full sequence is 5123 tokens).
    PromptLookupDrafter trie(true);
    PromptLookupDrafter legacy(false);
    std::vector<std::uint32_t> td, ld, bd;
    trie.ingest(std::span<const std::uint32_t>(seq).first(1000U));
    legacy.ingest(std::span<const std::uint32_t>(seq).first(1000U));
    for (std::size_t sz = 1000U; sz < seq.size(); sz += 17U) {
      const auto c = std::span<const std::uint32_t>(seq).first(sz);
      const auto tp = trie.propose_for_tree(c, seq[sz], 15U, td, true);
      const auto lp = legacy.propose_for_tree(c, seq[sz], 15U, ld, true);
      assert_tree_eq(tp, td, lp, ld, "revisited_branches sz=" + std::to_string(sz));
      if (sz % 51U == 0U) {
        const auto bp = build_tree_from_hit(c, seq[sz], 15U, 0U,
                                            brute_query(c, seq[sz]), bd);
        assert_tree_eq(tp, td, bp, bd,
                       "revisited_branches_brute sz=" + std::to_string(sz));
      }
    }
  }

  // Bulk vs chunked vs 1-token ingest, int32 ingest_prompt, mismatch reset, copy.
  {
    std::uniform_int_distribution<std::uint32_t> dist(0U, 5U);
    std::vector<std::uint32_t> seq(1000U);
    for (auto &v : seq) {
      v = dist(rng);
    }
    std::vector<std::int32_t> seq_i32(seq.size());
    for (std::size_t i = 0U; i < seq.size(); ++i) {
      seq_i32[i] = static_cast<std::int32_t>(seq[i]);
    }
    PromptLookupDrafter bulk(true);
    PromptLookupDrafter bulk_i32(true);
    PromptLookupDrafter chunked(true);
    bulk.ingest_prompt(seq);
    bulk_i32.ingest_prompt(seq_i32);
    std::size_t at = 0U;
    while (at < seq.size()) {
      const std::size_t step = std::min<std::size_t>(1U + (rng() % 37U), seq.size() - at);
      at += step;
      chunked.ingest(std::span<const std::uint32_t>(seq).first(at));
    }
    PromptLookupDrafter copy_ctor(bulk);
    PromptLookupDrafter copy_assign(false);
    copy_assign = chunked;
    require(copy_assign.using_reverse_trie(), "copy_assign lost trie mode");

    std::vector<std::uint32_t> d1, d2, d3, d4, d5;
    for (std::uint32_t a = 0U; a < 6U; ++a) {
      const auto p1 = bulk.propose_for_tree(seq, a, 15U, d1, true);
      const auto p2 = bulk_i32.propose_for_tree(seq, a, 15U, d2, true);
      const auto p3 = chunked.propose_for_tree(seq, a, 15U, d3, true);
      const auto p4 = copy_ctor.propose_for_tree(seq, a, 15U, d4, true);
      const auto p5 = copy_assign.propose_for_tree(seq, a, 15U, d5, true);
      assert_tree_eq(p1, d1, p2, d2, "bulk_vs_i32");
      assert_tree_eq(p1, d1, p3, d3, "bulk_vs_chunked");
      assert_tree_eq(p1, d1, p4, d4, "bulk_vs_copy_ctor");
      assert_tree_eq(p1, d1, p5, d5, "bulk_vs_copy_assign");
    }

    // Prefix mismatch triggers clean reset.
    std::vector<std::uint32_t> alt(seq.begin(), seq.begin() + 500U);
    alt[499U] ^= 1U;
    chunked.ingest(alt);
    PromptLookupDrafter fresh(true);
    fresh.ingest(alt);
    for (std::uint32_t a = 0U; a < 6U; ++a) {
      const auto p1 = chunked.propose_for_tree(alt, a, 15U, d1, true);
      const auto p2 = fresh.propose_for_tree(alt, a, 15U, d2, true);
      assert_tree_eq(p1, d1, p2, d2, "mismatch_reset");
    }

    // reset() releases large allocations back below small cap.
    std::vector<std::uint32_t> big(40000U);
    for (std::size_t i = 0U; i < big.size(); ++i) {
      big[i] = static_cast<std::uint32_t>(rng() % 50000U);
    }
    fresh.ingest_prompt(big);
    const std::size_t before_reset = fresh.memory_bytes();
    fresh.reset();
    const std::size_t after_reset = fresh.memory_bytes();
    require(after_reset < before_reset / 4U,
            "reset() did not release large trie storage");
  }

  // Empirical observation packing & prim_end+1==n fallback.
  {
    PromptLookupDrafter trie(true);
    PromptLookupDrafter legacy(false);
    const std::vector<std::uint32_t> seq{10U, 11U, 12U, 50U, 51U, 10U, 11U};
    std::vector<std::uint32_t> td, ld;
    const auto tp = trie.propose_for_tree(seq, 12U, 8U, td, true);
    const auto lp = legacy.propose_for_tree(seq, 12U, 8U, ld, true);
    assert_tree_eq(tp, td, lp, ld, "prim_end_at_tail");
    require(tp.primary.match_end_pos == 2U && td[0] == 50U && td[1] == 51U,
            "prim_end+1==n fallback did not select end_pos[1]");

    const std::array<std::int32_t, 4> lic{50, 51, 999, 1000};
    trie.observe_tree_round(tp.primary.matched_order, td, lic);
    legacy.observe_tree_round(lp.primary.matched_order, ld, lic);
    require(trie.pack_tree_empirical_counts(tp.primary.matched_order) ==
                legacy.pack_tree_empirical_counts(lp.primary.matched_order),
            "empirical counts packing mismatch");
  }

  std::cout << "[PASS] exhaustive ReversePrefixTrie vs Legacy SAM & brute-force parity\n";
}

void test_linear_and_fixed_order_pld() {
  // branching_at_zero discard in linear PLD, fork preservation in tree PLD.
  const std::vector<std::uint32_t> prompt_branch0{
      1U,  2U,  3U,  10U, 11U, 12U, 13U, 14U, 15U, 20U, 21U, 22U, 23U, 24U,
      50U, 51U, 52U, 10U, 11U, 12U, 13U, 14U, 15U, 30U, 31U, 32U, 33U, 34U,
      90U, 91U, 92U, 10U, 11U, 12U, 13U, 14U};
  for (const bool use_trie : {false, true}) {
    PromptLookupDrafter pld(use_trie);
    pld.ingest_prompt(prompt_branch0);
    std::vector<std::uint32_t> draft;
    const auto lin = pld.propose_with_meta(prompt_branch0, 15U, 8U, draft);
    require(lin.count == 0U && draft.empty(),
            "linear PLD should discard branching_at_zero");
    const auto tree = pld.propose_for_tree(prompt_branch0, 15U, 8U, draft, false);
    require(tree.primary.count >= 5U && tree.primary.matched_order == 6U &&
                draft[0] == 30U && tree.alt.count >= 5U &&
                tree.alt_fork_depth == 0U && tree.alt_tokens[0] == 20U,
            "fixed-order tree fork mismatch");
  }

  // alt_same_end_pos LCP truncation.
  const std::vector<std::uint32_t> prompt_lcp{
      100U, 101U, 102U, 103U, 104U, 105U, 200U, 201U, 202U, 203U, 204U,
      400U, 401U,
      100U, 101U, 102U, 103U, 104U, 105U, 200U, 201U, 302U, 303U, 304U,
      500U, 501U, 100U, 101U, 102U, 103U, 104U};
  {
    PromptLookupDrafter trie(true);
    PromptLookupDrafter legacy(false);
    trie.ingest_prompt(prompt_lcp);
    legacy.ingest_prompt(prompt_lcp);
    std::vector<std::uint32_t> td, ld;
    const auto tp = trie.propose_with_meta(prompt_lcp, 105U, 8U, td);
    const auto lp = legacy.propose_with_meta(prompt_lcp, 105U, 8U, ld);
    require(draft_meta_eq(tp, lp) && td == ld && tp.truncated_by_lcp &&
                tp.count == 2U && td[0] == 200U && td[1] == 201U,
            "alt_same_end_pos LCP truncation mismatch");
  }

  // Rejection filter + generated-token clearing.
  {
    std::vector<std::uint32_t> seq{1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U, 10U,
                                   11U, 12U, 99U, 1U, 2U, 3U, 4U};
    PromptLookupDrafter trie(true);
    PromptLookupDrafter legacy(false);
    trie.ingest_prompt(seq);
    legacy.ingest_prompt(seq);
    const std::array<std::uint32_t, 4> ctx{1U, 2U, 3U, 4U};
    trie.record_rejection(ctx, 5U);
    legacy.record_rejection(ctx, 5U);
    std::vector<std::uint32_t> td, ld;
    const auto tp_rej = trie.propose_with_meta(seq, 8U, td);
    const auto lp_rej = legacy.propose_with_meta(seq, 8U, ld);
    require(tp_rej.count == 0U && lp_rej.count == 0U && td.empty() && ld.empty(),
            "rejection did not suppress proposal");

    // Generated occurrence of [1,2,3,4,5] clears the rejection.
    seq.push_back(5U);
    seq.push_back(88U);
    seq.push_back(1U);
    seq.push_back(2U);
    seq.push_back(3U);
    seq.push_back(4U);
    trie.ingest(seq);
    legacy.ingest(seq);
    const auto tp_clr = trie.propose_with_meta(seq, 8U, td);
    const auto lp_clr = legacy.propose_with_meta(seq, 8U, ld);
    require(draft_meta_eq(tp_clr, lp_clr) && td == ld && tp_clr.count > 0U,
            "generated acceptance did not clear rejection");
  }

  // Clean random sequences with no hash collisions: linear & fixed-order parity.
  {
    std::mt19937 rng(4242U);
    std::vector<std::uint32_t> seq;
    seq.reserve(500U);
    for (std::uint32_t i = 0U; i < 40U; ++i) {
      seq.push_back(1000U + i);
    }
    for (int rep = 0; rep < 6; ++rep) {
      const std::uint32_t start = static_cast<std::uint32_t>(rng() % 20U);
      const std::uint32_t len = 10U + static_cast<std::uint32_t>(rng() % 12U);
      for (std::uint32_t j = 0U; j < len; ++j) {
        seq.push_back(1000U + start + j);
      }
      seq.push_back(5000U + static_cast<std::uint32_t>(rep));
    }
    PromptLookupDrafter trie(true);
    PromptLookupDrafter legacy(false);
    std::vector<std::uint32_t> td, ld;
    for (std::size_t sz = 50U; sz < seq.size(); ++sz) {
      const auto c = std::span<const std::uint32_t>(seq).first(sz);
      const auto tp = trie.propose_with_meta(c, seq[sz], 12U, td);
      const auto lp = legacy.propose_with_meta(c, seq[sz], 12U, ld);
      require(draft_meta_eq(tp, lp) && td == ld,
              "linear parity mismatch at sz=" + std::to_string(sz));
      const auto ttp = trie.propose_for_tree(c, seq[sz], 12U, td, false);
      const auto ltp = legacy.propose_for_tree(c, seq[sz], 12U, ld, false);
      assert_tree_eq(ttp, td, ltp, ld,
                     "fixed_order_tree sz=" + std::to_string(sz));
    }
  }

  // Env rollback switch check.
  {
    setenv("OMLX_M5_DISABLE_Q4_S10_REVERSE_TRIE_PLD", "1", 1);
    PromptLookupDrafter off_pld;
    require(!off_pld.using_reverse_trie(),
            "env disable flag did not route to LegacyStorage");
    unsetenv("OMLX_M5_DISABLE_Q4_S10_REVERSE_TRIE_PLD");
    PromptLookupDrafter on_pld;
    require(on_pld.using_reverse_trie(),
            "default mode did not route to ReversePrefixTrie");
    const std::vector<std::uint32_t> seq{1U, 2U, 3U, 4U, 5U, 9U, 1U, 2U, 3U, 4U};
    std::vector<std::uint32_t> d_on, d_off;
    const auto p_on = on_pld.propose_for_tree(seq, 5U, 8U, d_on, true);
    const auto p_off = off_pld.propose_for_tree(seq, 5U, 8U, d_off, true);
    assert_tree_eq(p_on, d_on, p_off, d_off, "env_toggle_parity");
  }

  std::cout << "[PASS] linear, fixed-order, rejection & env rollback checks\n";
}

std::vector<std::uint32_t> make_realistic_corpus(std::size_t n) {
  std::mt19937 rng(1337U);
  // Build a pool of code/doc-like multi-token idioms + zipfian vocabulary.
  std::vector<std::vector<std::uint32_t>> idioms;
  idioms.reserve(256U);
  for (std::uint32_t i = 0U; i < 256U; ++i) {
    const std::size_t len = 6U + (rng() % 18U);
    std::vector<std::uint32_t> tok(len);
    for (std::size_t j = 0U; j < len; ++j) {
      tok[j] = 10U + static_cast<std::uint32_t>(rng() % 1200U);
    }
    idioms.push_back(std::move(tok));
  }
  std::vector<std::uint32_t> out;
  out.reserve(n);
  std::uniform_int_distribution<std::uint32_t> pct(0U, 99U);
  while (out.size() < n) {
    const std::uint32_t r = pct(rng);
    if (r < 35U && out.size() > 64U) {
      // Repeat an idiom.
      const auto &id = idioms[rng() % idioms.size()];
      for (const auto t : id) {
        if (out.size() >= n) {
          break;
        }
        out.push_back(t);
      }
    } else if (r < 45U && out.size() > 512U) {
      // Copy an earlier block.
      const std::size_t max_len = std::min<std::size_t>(48U, n - out.size());
      const std::size_t from = rng() % (out.size() - 128U);
      const std::size_t len = 12U + (rng() % (max_len - 11U));
      for (std::size_t j = 0U; j < len && out.size() < n; ++j) {
        out.push_back(out[from + j]);
      }
    } else {
      // Approximate Zipfian token draw over [0, 32000).
      const double u = static_cast<double>(rng()) /
                       static_cast<double>(std::mt19937::max());
      const auto tok = static_cast<std::uint32_t>(
          std::min<double>(31999.0, 1.0 / std::max(1e-5, 1.0 - u) - 1.0));
      out.push_back(tok);
    }
  }
  return out;
}

std::vector<std::uint32_t> make_random_corpus(std::size_t n) {
  std::mt19937 rng(9001U);
  std::uniform_int_distribution<std::uint32_t> tok(0U, 149999U);
  std::vector<std::uint32_t> out(n);
  for (auto &v : out) {
    v = tok(rng);
  }
  for (std::size_t at = 1024U; at + 64U < n; at += 1024U) {
    const std::size_t from = rng() % (at - 64U);
    std::copy_n(out.begin() + static_cast<std::ptrdiff_t>(from), 64U,
                out.begin() + static_cast<std::ptrdiff_t>(at));
  }
  return out;
}

void run_bench_suite(const std::string &label,
                     const std::vector<std::uint32_t> &full,
                     bool enforce_256k_mem) {
  using Clock = std::chrono::steady_clock;
  constexpr double kMiB = 1024.0 * 1024.0;
  std::cout << "\n=== Benchmark: " << label << " ===\n";
  std::cout << std::setw(8) << "tokens" << " | " << std::setw(10) << "leg_alloc"
            << " | " << std::setw(10) << "tri_alloc" << " | " << std::setw(10)
            << "tri_logic" << " | " << std::setw(7) << "mem_x" << " | "
            << std::setw(9) << "leg_ms" << " | " << std::setw(9) << "tri_ms"
            << " | " << std::setw(7) << "bld_x" << " | " << std::setw(9)
            << "tri_q_us" << " | parity\n";

  for (const std::size_t len :
       {std::size_t{4096U}, std::size_t{16384U}, std::size_t{65536U},
        std::size_t{131072U}, std::size_t{262144U}}) {
    const auto span_all = std::span<const std::uint32_t>(full).first(len);
    const std::size_t q_count = 1000U;
    const std::size_t q_start = len - q_count - 1U;
    const auto span_ctx = span_all.first(q_start);

    PromptLookupDrafter legacy(false);
    PromptLookupDrafter trie(true);

    const auto lt0 = Clock::now();
    legacy.ingest_prompt(span_ctx);
    const double leg_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - lt0).count();

    const auto tt0 = Clock::now();
    trie.ingest_prompt(span_ctx);
    const double tri_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - tt0).count();

    const double leg_alloc_mib = static_cast<double>(legacy.memory_bytes()) / kMiB;
    const double tri_alloc_mib = static_cast<double>(trie.memory_bytes()) / kMiB;
    const double tri_logic_mib =
        static_cast<double>(trie.logical_memory_bytes()) / kMiB;

    // 1000 incremental tree queries at tail.
    std::vector<std::uint32_t> td, ld;
    std::size_t mismatches = 0U;
    // Measure trie query latency + verify 100% parity against legacy SAM.
    double tri_q_us_total = 0.0;
    for (std::size_t i = 0U; i < q_count; ++i) {
      const std::size_t sz = q_start + i;
      const auto c = span_all.first(sz);
      const std::uint32_t anchor = span_all[sz];
      const auto qt0 = Clock::now();
      const auto tp = trie.propose_for_tree(c, anchor, 15U, td, true);
      tri_q_us_total +=
          std::chrono::duration<double, std::micro>(Clock::now() - qt0).count();
      const auto lp = legacy.propose_for_tree(c, anchor, 15U, ld, true);
      if (!draft_meta_eq(tp.primary, lp.primary) || td != ld ||
          !draft_meta_eq(tp.alt, lp.alt) ||
          tp.alt_fork_depth != lp.alt_fork_depth) {
        ++mismatches;
      }
    }
    const double tri_q_us = tri_q_us_total / static_cast<double>(q_count);
    const double mem_ratio = leg_alloc_mib / std::max(1e-6, tri_alloc_mib);
    const double bld_speedup = leg_ms / std::max(1e-6, tri_ms);

    std::cout << std::setw(8) << len << " | " << std::fixed
              << std::setprecision(2) << std::setw(10) << leg_alloc_mib << " | "
              << std::setw(10) << tri_alloc_mib << " | " << std::setw(10)
              << tri_logic_mib << " | " << std::setw(6) << mem_ratio << "x | "
              << std::setw(9) << leg_ms << " | " << std::setw(9) << tri_ms
              << " | " << std::setw(6) << bld_speedup << "x | "
              << std::setprecision(3) << std::setw(9) << tri_q_us << " | "
              << (mismatches == 0U ? "100%" : ("FAIL:" + std::to_string(mismatches)))
              << "\n";

    require(mismatches == 0U,
            label + " len=" + std::to_string(len) + " query parity mismatch");
    if (enforce_256k_mem && len == 262144U) {
      std::cout << "  -> 256K realistic check: tri_alloc_mib=" << tri_alloc_mib
                << " MiB, mem_ratio=" << mem_ratio << "x\n";
    }
  }
}

} // namespace

int main() {
  try {
    test_exhaustive_tree_parity();
    test_linear_and_fixed_order_pld();
    const auto realistic = make_realistic_corpus(262144U);
    const auto random_hi = make_random_corpus(262144U);
    run_bench_suite("realistic_code_doc", realistic, true);
    run_bench_suite("high_entropy_random", random_hi, false);
    std::cout << "\nPromptLookupDrafter ReversePrefixTrie tests PASSED\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "PromptLookupDrafter test FAILED: " << e.what() << "\n";
    return 1;
  }
}
