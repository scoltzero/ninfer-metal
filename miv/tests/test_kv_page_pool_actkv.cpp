#include "actkv_manager.h"
#include "omlx_m5/kv_accel.h"
#include "omlx_m5/kv_page_pool.h"
#include "omlx_m5/uma_memory_arbiter.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace omlx::m5;

namespace {

void expect(bool cond, const std::string &msg) {
  if (!cond) {
    throw std::runtime_error("test_kv_page_pool_actkv failed: " + msg);
  }
}

std::vector<std::uint32_t> read_gpu_table(const KvPagePool &pool) {
  const auto bytes = pool.table_buffer().read();
  std::vector<std::uint32_t> values(bytes.size() / sizeof(std::uint32_t));
  std::memcpy(values.data(), bytes.data(), bytes.size());
  return values;
}

void append_tokens(KvPagePool &pool, std::uint32_t count) {
  const auto copies = pool.begin_append(count);
  (void)copies;
  pool.commit(count);
}

void test_decoupled_compaction_and_tail_invariance(const MetalContext &ctx,
                                                   KvStorageFormat fmt) {
  // 16 logical pages x 64 tokens = 1024 active capacity, 20 physical pages.
  KvPagePool pool(ctx, 1024, 64, 20, fmt);
  expect(pool.storage_format() == fmt, "storage format preserved");

  // Append 10 full pages + 19 tail tokens = 659 tokens (11 active pages).
  append_tokens(pool, 659);
  expect(pool.tokens() == 659U, "initial tokens");
  expect(pool.logical_rope_tokens() == 659U, "initial logical_rope_tokens");
  expect(pool.active_kv_tokens() == 659U, "initial active_kv_tokens");
  expect(pool.active_pages() == 11U, "11 active pages");
  expect(!pool.has_evicted_history(), "no eviction yet");
  expect(pool.page_meta(10).original_rope_pos == 640U &&
             pool.page_meta(10).token_count == 19U,
         "partial tail metadata");

  // Pin logical page 3 (shared prefix protection) and record physical slots.
  pool.set_page_pinned(3, true);
  const std::uint32_t slot_sink0 = pool.physical_slot(0);
  const std::uint32_t slot_sink1 = pool.physical_slot(1);
  const std::uint32_t slot_pin3 = pool.physical_slot(3);
  const std::uint32_t slot_keep5 = pool.physical_slot(5);
  const std::uint32_t slot_res8 = pool.physical_slot(8);
  const std::uint32_t slot_res9 = pool.physical_slot(9);
  const std::uint32_t slot_tail10 = pool.physical_slot(10);
  const std::uint32_t free_before = pool.free_pages();

  // Pass ONLY logical page 5 in keep_logical_pages; Sink (0,1), pinned (3),
  // Reserve R=128 tokens (pages 8,9,10 -> 64+64+19=147 >= 128), and partial
  // tail (10) MUST all be protected automatically!
  // Evicted pages must be {2, 4, 6, 7} = 4 pages = 256 tokens.
  const std::array<std::uint32_t, 1> keep_only{5U};
  const auto res = pool.compact_active_pages(keep_only, /*sink=*/2U,
                                             /*reserve_tokens=*/128U);
  expect(res.evicted_page_count == 4U, "expected 4 evicted pages");
  expect(res.old_active_pages == 11U && res.new_active_pages == 7U,
         "compacted page count");
  expect(res.old_active_kv_tokens == 659U && res.new_active_kv_tokens == 403U,
         "compacted active_kv_tokens preserves tail modulo 64");
  expect(res.logical_rope_tokens == 659U, "logical_rope_tokens monotonic");
  expect(pool.logical_rope_tokens() == 659U && pool.tokens() == 659U,
         "pool logical_rope_tokens unchanged");
  expect(pool.active_kv_tokens() == 403U, "pool active_kv_tokens updated");
  expect(pool.has_evicted_history(), "has_evicted_history true");
  expect(pool.free_pages() == free_before + 4U,
         "4 physical pages returned atomically to allocator");

  // Verify compacted CPU & GPU page tables match identically, zero data moves!
  const std::vector<std::uint32_t> expected_slots = {
      slot_sink0, slot_sink1, slot_pin3, slot_keep5,
      slot_res8,  slot_res9,  slot_tail10};
  expect(pool.mapped_slots() == expected_slots, "compacted mapped_slots order");
  const auto gpu_table = read_gpu_table(pool);
  for (std::size_t i = 0; i < expected_slots.size(); ++i) {
    expect(gpu_table[i] == expected_slots[i], "GPU table slot mismatch");
  }
  for (std::size_t i = expected_slots.size(); i < gpu_table.size(); ++i) {
    expect(gpu_table[i] == KvPagePool::unmapped,
           "unmapped tail in GPU table after compaction");
  }

  // Verify preserved original_rope_pos metadata after compaction.
  expect(pool.page_meta(2).original_rope_pos == 192U && pool.page_meta(2).pinned,
         "pinned page 3 compacted to logical 2");
  expect(pool.page_meta(3).original_rope_pos == 320U,
         "kept page 5 compacted to logical 3");
  expect(pool.page_meta(6).original_rope_pos == 640U &&
             pool.page_meta(6).token_count == 19U,
         "partial tail page compacted to logical 6");

  // Append 70 more tokens across the compacted partial tail:
  // active: 403 -> 473 (page 6 fills to 64, page 7 gets 25 tokens starting at
  // RoPE pos 640 + 64 = 704); logical_rope_tokens: 659 -> 729!
  append_tokens(pool, 70);
  expect(pool.active_kv_tokens() == 473U, "post-compaction active append");
  expect(pool.logical_rope_tokens() == 729U, "post-compaction logical append");
  expect(pool.active_pages() == 8U, "8 active pages after append");
  expect(pool.page_meta(6).original_rope_pos == 640U &&
             pool.page_meta(6).token_count == 64U,
         "filled tail page keeps original_rope_pos 640");
  expect(pool.page_meta(7).original_rope_pos == 704U &&
             pool.page_meta(7).token_count == 25U,
         "new page gets monotonic RoPE start 704");

  // Truncate 5 speculative tokens from the tail (729 -> 724).
  pool.truncate(724);
  expect(pool.logical_rope_tokens() == 724U && pool.active_kv_tokens() == 468U,
         "tail truncate preserves eviction delta");
  expect(pool.page_meta(7).token_count == 20U, "truncated tail token_count");

  // Truncating deep into evicted history must throw.
  bool rejected = false;
  try {
    pool.truncate(100);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  expect(rejected, "truncate into evicted history must throw");

  // Exceeding active capacity via logical_rope_tokens across repeated compactions!
  pool.reset();
  expect(pool.logical_rope_tokens() == 0U && pool.active_kv_tokens() == 0U &&
             pool.free_pages() == 20U,
         "reset frees all pages");
  for (int round = 0; round < 6; ++round) {
    append_tokens(pool, 256); // +4 pages per round = 1536 > 1024 capacity!
    if (pool.active_pages() > 8U) {
      static_cast<void>(pool.compact_active_pages({}, 2U, 256U));
    }
  }
  expect(pool.logical_rope_tokens() == 1536U &&
             pool.active_kv_tokens() <= 1024U,
         "logical_rope_tokens scales past active table capacity");
  pool.reset();
  expect(pool.free_pages() == 20U, "zero physical page leak after stress");
}

void test_cow_refcount_safety_and_summary_hooks(const MetalContext &ctx) {
  auto shared_alloc = std::make_shared<SharedPhysicalPageAllocator>(16);
  {
    KvPagePool slot_a(ctx, 512, 64, shared_alloc,
                      KvStorageFormat::Affine4Group128);
    KvPagePool slot_b(ctx, 512, 64, shared_alloc,
                      KvStorageFormat::Affine4Group128);

    // Populate 6 full pages (384 tokens) in slot_a, then share first 4 pages
    // into slot_b via COW shared prefix (unpinned in slot_a so we can test COW
    // eviction safety directly!).
    append_tokens(slot_a, 384);
    const auto a_slots = slot_a.mapped_slots();
    std::vector<std::uint32_t> prefix4(a_slots.begin(), a_slots.begin() + 4);
    slot_b.install_shared_prefix(256, prefix4);

    // Shared pages 0..3 must have ref_count == 2; private pages 4..5 have 1.
    for (std::size_t i = 0; i < 4; ++i) {
      expect(slot_a.ref_count(a_slots[i]) == 2U, "shared refcount == 2");
    }
    expect(slot_a.ref_count(a_slots[4]) == 1U, "private refcount == 1");
    expect(shared_alloc->free_pages() == 10U, "10 free pages before compact");

    // Compact slot_a protecting sink=1 (page 0) and reserve=64 (page 5).
    // Evicts pages 1,2,3 (shared, ref 2->1) and page 4 (private, ref 1->0).
    const auto comp = slot_a.compact_active_pages({}, /*sink=*/1U,
                                                  /*reserve=*/64U);
    expect(comp.evicted_page_count == 4U, "evicted 4 pages");
    for (const auto &ev : comp.evicted_pages) {
      if (ev.old_logical_page <= 3U) {
        expect(!ev.released_to_pool,
               "COW-shared page must NOT return to free pool");
        expect(shared_alloc->ref_count(ev.physical_slot) == 1U,
               "COW-shared page refcount decremented to 1");
      } else {
        expect(ev.released_to_pool,
               "sole-owner evicted page MUST return to free pool");
        expect(shared_alloc->ref_count(ev.physical_slot) == 0U,
               "sole-owner evicted page refcount == 0");
      }
    }
    expect(shared_alloc->free_pages() == 11U,
           "only sole-owner evicted page freed");

    // Verify incremental KvAffine4PageSummary refresh hook!
    std::vector<std::uint32_t> refreshed_logical;
    std::vector<std::uint32_t> refreshed_physical;
    slot_a.set_summary_refresh_hook(
        [&](std::span<const std::uint32_t> lps,
            std::span<const std::uint32_t> phys) {
          refreshed_logical.assign(lps.begin(), lps.end());
          refreshed_physical.assign(phys.begin(), phys.end());
        });
    const auto dirty_before = slot_a.pages_needing_summary_refresh(true);
    expect(dirty_before.size() == 2U, "2 remaining full pages dirty");
    const std::uint32_t flushed = slot_a.flush_dirty_summaries(true);
    expect(flushed == 2U && refreshed_logical.size() == 2U &&
               refreshed_physical.size() == 2U,
           "summary refresh hook invoked with dirty pages");
    expect(slot_a.pages_needing_summary_refresh(true).empty(),
           "dirty flags cleared after flush");
    expect((slot_a.page_meta(0).flags & kv_page_flag::kSummaryValid) != 0U,
           "kSummaryValid flag set after flush");

    // Verify P2 recall splicing into slot_a with a partial tail!
    append_tokens(slot_a, 15); // active: 128 + 15 = 143, logical: 384 + 15 = 399
    auto recalled_slot = slot_a.try_allocate_physical_page();
    expect(recalled_slot.has_value(), "allocate physical slot for recall");
    KvRecalledPage rp;
    rp.physical_slot = *recalled_slot;
    rp.meta.original_rope_pos = 128U; // Historical page from middle
    rp.meta.action_span = true;
    rp.transfer_ownership = true;
    const std::array<KvRecalledPage, 1> batch{rp};
    const std::uint32_t spliced = slot_a.splice_recalled_pages(batch, /*sink=*/1U);
    expect(spliced == 1U, "1 page spliced");
    expect(slot_a.active_kv_tokens() == 207U, "active grew by 64");
    expect(slot_a.logical_rope_tokens() == 399U,
           "logical_rope_tokens unchanged by recall");
    expect(slot_a.page_meta(1).original_rope_pos == 128U &&
               (slot_a.page_meta(1).flags & kv_page_flag::kRecalledFromNvme) != 0U,
           "recalled page inserted chronologically after sink");
    expect(slot_a.page_meta(3).token_count == 15U &&
               slot_a.page_meta(3).original_rope_pos == 384U,
           "partial tail stayed strictly at the end");
  }
  // Both pools destroyed -> 100% of physical slots must be free (zero leak!).
  expect(shared_alloc->free_pages() == 16U,
         "zero physical page leaks after COW + compaction + recall");
}

void test_actkv_manager_lrfu_adaptive_and_screening(const MetalContext &ctx) {
  KvAccelConfig cfg;
  cfg.mode = KvAccelMode::kvmem_actkv;
  cfg.actkv_budget_tokens = 512;  // 8 pages max
  cfg.actkv_reserve_tokens = 128; // 2 reserve pages
  cfg.actkv_sink_pages = 2;       // 2 sink pages
  cfg.actkv_adaptive_budget = true;
  cfg.actkv_lrfu_decay = 0.90F;
  cfg.kvmem_recall_top_pages = 2;

  ActKvManagerOptions opts;
  opts.action_retention_weight = 1.6F;
  opts.confidence_window = 4;
  opts.min_budget_fraction = 0.50F; // min_budget = 4 pages (== sink 2 + reserve 2)

  ActKvLiteManager mgr(cfg, cfg.actkv_budget_tokens, cfg.actkv_reserve_tokens,
                       64U, opts);
  expect(mgr.lambda_action() > mgr.lambda_normal(),
         "action span must have slower decay (longer half-life)");

  KvPagePool pool(ctx, 1024, 64, 20, KvStorageFormat::Affine4Group128);
  // 10 full pages (640 tokens): Sink {0,1}, Middle {2,3,4,5,6,7}, Reserve {8,9}.
  append_tokens(pool, 640);

  // Mark page 3 (RoPE [192, 256)) as tool-call / action span!
  mgr.mark_action_span_range(192U, 256U, pool);
  expect(pool.page_meta(3).action_span && !pool.page_meta(2).action_span,
         "action span marked on page 3 only");

  // Feed identical raw recovery score to page 2 (normal) and page 3 (action),
  // high score to page 4, low scores to pages 5,6,7, then decay for 10 steps.
  std::vector<float> scores(10, 0.01F);
  scores[2] = 1.0F;
  scores[3] = 1.0F;
  scores[4] = 2.0F;
  mgr.observe_page_scores(scores, pool);
  std::vector<float> quiet(10, 0.0F);
  for (int t = 0; t < 10; ++t) {
    mgr.observe_page_scores(quiet, pool);
  }
  expect(pool.page_meta(3).lrfu_score > pool.page_meta(2).lrfu_score,
         "action-span page retains higher LRFU score after decay");

  // HARD GUARD: DraftVerifyInProgress MUST NEVER evict!
  const auto unsafe_plan =
      mgr.plan_eviction(pool, KvEvictionBoundary::DraftVerifyInProgress);
  expect(!unsafe_plan.should_evict,
         "eviction MUST be blocked inside Draft->Verify round");

  // Adaptive budget test: sustained high confidence shrinks effective budget!
  for (int t = 0; t < 4; ++t) {
    mgr.observe_step_confidence(0.99F);
  }
  const std::uint32_t tight_budget = mgr.effective_budget_pages();
  expect(tight_budget < mgr.max_budget_pages() && tight_budget >= 4U,
         "high sustained confidence shrinks budget while protecting Sink+Reserve");

  // A single low-confidence / high-entropy step immediately expands back to B!
  mgr.observe_step_entropy(2.0F); // exp(-2) ~ 0.135 <= 0.50 -> full budget B!
  expect(mgr.effective_budget_pages() == mgr.max_budget_pages(),
         "single uncertain step expands min-pooled budget back to B");

  // Execute safe eviction at VerifyCommit (budget = 8 pages: Sink 2 + Reserve 2
  // + top 4 middle {4, 3, 2, ...}, evicting lowest-LRFU pages!).
  const auto ev_res = mgr.maybe_evict(pool, KvEvictionBoundary::VerifyCommit);
  expect(ev_res.evicted_page_count == 2U, "evicted 2 lowest-scoring middle pages");
  expect(pool.active_pages() == 8U && pool.logical_rope_tokens() == 640U,
         "active shrunk to budget 8 while logical stays 640");
  // Verify page 3 (original_rope_pos 192) and page 4 (256) survived!
  bool saw_action_page = false;
  for (const auto &m : pool.active_page_meta()) {
    if (m.original_rope_pos == 192U) {
      saw_action_page = true;
    }
  }
  expect(saw_action_page, "action-span page survived eviction");

  // Cold-page KvAffine4PageSummary screening test.
  auto make_cold = [&](std::uint32_t rope_pos, std::uint64_t slot_id,
                       float sb0_val, float sb7_val, bool action) {
    ColdKvPageSummary s;
    s.original_rope_pos = rope_pos;
    s.token_count = 64U;
    s.action_span = action;
    s.layer_count = 1U;
    s.kv_heads = 1U;
    s.nvme_handle.slot_id = slot_id;
    s.nvme_handle.generation = 1ULL;
    s.nvme_handle.byte_size = 4096U;
    s.subband_minmax_f16.assign(16U, ActKvLiteManager::float_to_f16_bits(0.0F));
    // Subband 0 min/max and subband 7 min/max.
    s.subband_minmax_f16[0] = ActKvLiteManager::float_to_f16_bits(sb0_val);
    s.subband_minmax_f16[8] = ActKvLiteManager::float_to_f16_bits(sb0_val);
    s.subband_minmax_f16[7] = ActKvLiteManager::float_to_f16_bits(sb7_val);
    s.subband_minmax_f16[15] = ActKvLiteManager::float_to_f16_bits(sb7_val);
    return s;
  };
  mgr.register_cold_page(make_cold(1024U, 10ULL, -1.0F, 0.0F, false));
  mgr.register_cold_page(make_cold(2048U, 11ULL, 3.0F, 0.0F, false));
  mgr.register_cold_page(make_cold(3072U, 12ULL, 0.5F, 2.0F, true));
  // Register one cold page colliding with an already-active page (rope_pos 0)
  // to verify active pages are skipped.
  mgr.register_cold_page(make_cold(0U, 13ULL, 9.0F, 9.0F, true));

  // Query strongly positive in subband 0 -> must pick slot 11 (rope 2048) #1,
  // skip active rope 0, and cap total results at kvmem_recall_top_pages == 2!
  std::vector<float> q_vec(64, 0.0F);
  for (std::size_t d = 0; d < 8; ++d) {
    q_vec[d] = 1.0F;
  }
  const auto q_prof =
      ActKvLiteManager::build_query_subband_profiles(q_vec, 1U, 64U);
  const auto picked = mgr.screen_cold_pages(q_prof, 4096U, &pool);
  expect(picked.size() == 2U, "recall capped at kvmem_recall_top_pages=2");
  expect(picked[0].original_rope_pos == 2048U &&
             picked[0].nvme_handle.slot_id == 11ULL,
         "semantic bounding-box screening ranked matching cold page #1");
  expect(picked[1].original_rope_pos == 3072U,
         "second-best cold page ranked #2");
}

void test_decoupled_physical_lt_logical_1m_streaming(const MetalContext &ctx) {
  // 1M logical context (16,384 logical pages) backed by only 128 physical pages
  // (8,192 active tokens — 128x smaller physical UMA arena!).
  constexpr std::uint32_t kLogicalCap = 1048576U; // 1M tokens
  constexpr std::uint32_t kPhysPages = 128U;      // 8,192 tokens backing
  auto shared_alloc = std::make_shared<SharedPhysicalPageAllocator>(kPhysPages);
  {
    KvPagePool pool(ctx, kLogicalCap, 64U, shared_alloc,
                    KvStorageFormat::Affine4Group128);
    expect(pool.logical_max_pages() == 16384U && pool.logical_pages() == 16384U,
           "1M logical_max_pages == 16384");
    expect(pool.physical_pages() == kPhysPages, "physical_pages == 128");
    expect(pool.is_physical_decoupled(), "is_physical_decoupled true");
    expect(pool.free_pages() == kPhysPages, "all 128 physical pages free");

    // Trying to append more than physical pool capacity in a single uncompacted
    // step must throw overflow_error cleanly with zero state mutation.
    expect(!pool.can_append(kPhysPages * 64U + 64U),
           "can_append false when exceeding physical pool");
    bool threw_oom = false;
    try {
      static_cast<void>(pool.begin_append(kPhysPages * 64U + 64U));
    } catch (const std::overflow_error &) {
      threw_oom = true;
    }
    expect(threw_oom && pool.active_kv_tokens() == 0U &&
               pool.free_pages() == kPhysPages,
           "physical OOM leaves decoupled pool completely untouched");

    // Streaming Chunked Prefill over 64 chunks x 2048 tokens = 131,072 logical
    // tokens (16x larger than the physical pool!) using PrefillChunk boundary.
    KvAccelConfig cfg;
    cfg.mode = KvAccelMode::kvmem_actkv;
    cfg.actkv_budget_tokens = 4096U;  // 64 pages budget B
    cfg.actkv_reserve_tokens = 1024U; // 16 pages reserve R
    cfg.actkv_sink_pages = 2U;
    cfg.actkv_adaptive_budget = false;
    cfg.kvmem_recall_top_pages = 4U;

    ActKvLiteManager mgr(cfg, cfg.actkv_budget_tokens, cfg.actkv_reserve_tokens,
                         64U);
    mgr.set_active_rope_scaling(RopeScalingMode::dynamic_yarn, 2.0);

    constexpr std::uint32_t kChunkTokens = 2048U; // 32 pages per chunk
    for (std::uint32_t chunk = 0U; chunk < 64U; ++chunk) {
      if (!pool.can_append(kChunkTokens) ||
          pool.active_pages() > mgr.max_budget_pages()) {
        // Hard check: DraftVerifyInProgress must remain blocked even under pressure.
        expect(!mgr.plan_eviction(pool, KvEvictionBoundary::DraftVerifyInProgress)
                    .should_evict,
               "DraftVerifyInProgress blocked even in decoupled pool");
        const std::uint32_t target =
            mgr.streaming_eviction_target_pages(pool, kChunkTokens, 2U);
        const auto ev =
            mgr.maybe_evict(pool, KvEvictionBoundary::PrefillChunk, target);
        expect(ev.evicted_page_count > 0U,
               "PrefillChunk streaming eviction must free physical pages");
      }
      expect(pool.can_append(kChunkTokens),
             "streaming eviction freed enough physical pages for next chunk");
      append_tokens(pool, kChunkTokens);
      // Score active pages monotonically so recent/selected pages rank higher.
      const std::uint32_t n_act = pool.active_pages();
      std::vector<float> scores(n_act, 0.1F);
      if (n_act > 4U) {
        scores[2] = 0.5F;
      }
      mgr.observe_page_scores(scores, pool);
    }

    expect(pool.logical_rope_tokens() == 64U * kChunkTokens,
           "logical_rope_tokens reached 131,072 through 128-page physical pool");
    expect(pool.active_pages() <= kPhysPages,
           "active_pages strictly bounded by physical pool");
    // Verify Sink pages (original_rope_pos 0 and 64) survived all 64 chunks!
    expect(pool.page_meta(0).original_rope_pos == 0U &&
               pool.page_meta(1).original_rope_pos == 64U,
           "Sink pages preserved across all streaming prefill chunks");
    // Verify GPU table buffer matches CPU mapping across active pages.
    const auto gpu_tbl = read_gpu_table(pool);
    const auto active_slots = pool.mapped_slots();
    for (std::size_t i = 0; i < active_slots.size(); ++i) {
      expect(gpu_tbl[i] == active_slots[i] && active_slots[i] < kPhysPages,
             "decoupled GPU table slot valid & within physical_pages");
    }

    // Verify COW refcount safety & recall splicing inside decoupled pool.
    const auto lease = pool.retain_prefix();
    const auto comp = mgr.maybe_evict(pool, KvEvictionBoundary::PrefillEnd);
    expect(pool.active_pages() <= mgr.max_budget_pages(),
           "PrefillEnd compacted to budget");
    for (const auto &ev : comp.evicted_pages) {
      expect(!ev.released_to_pool,
             "COW-retained pages stay allocated under decoupled compaction");
    }
    pool.release_prefix(lease);

    // Verify YaRN tier isolation in ActKvLiteManager cold-page screening.
    ColdKvPageSummary wrong_tier;
    wrong_tier.original_rope_pos = 4096U;
    wrong_tier.rope_scaling_mode = RopeScalingMode::dynamic_yarn;
    wrong_tier.rope_yarn_factor = 4.0; // Active tier is 2.0 -> must be rejected!
    wrong_tier.nvme_handle.slot_id = 99ULL;
    wrong_tier.nvme_handle.generation = 1ULL;
    wrong_tier.nvme_handle.byte_size = 4096U;
    mgr.register_cold_page(wrong_tier);
    expect(mgr.cold_page_count() == 0U,
           "cold page from mismatched YaRN tier rejected on register");

    ColdKvPageSummary right_tier = wrong_tier;
    right_tier.rope_yarn_factor = 2.0;
    mgr.register_cold_page(right_tier);
    expect(mgr.cold_page_count() == 1U, "matching YaRN tier cold page accepted");
    // Escalating tier 2.0 -> 4.0 must purge stale 2.0 cold summaries!
    mgr.set_active_rope_scaling(RopeScalingMode::dynamic_yarn, 4.0);
    expect(mgr.cold_page_count() == 0U,
           "tier switch purged stale cold summaries from old YaRN tier");

    // Splice a recalled page into decoupled pool with partial tail.
    append_tokens(pool, 17U);
    const auto before_logical = pool.logical_rope_tokens();
    const auto before_active = pool.active_kv_tokens();
    auto rec_slot = pool.try_allocate_physical_page();
    expect(rec_slot.has_value() && *rec_slot < kPhysPages,
           "allocate physical slot in decoupled pool");
    KvRecalledPage rp;
    rp.physical_slot = *rec_slot;
    rp.meta.original_rope_pos = 1024U;
    rp.transfer_ownership = true;
    const std::array<KvRecalledPage, 1> batch{rp};
    expect(pool.splice_recalled_pages(batch, 2U) == 1U, "splice in decoupled pool");
    expect(pool.active_kv_tokens() == before_active + 64U &&
               pool.logical_rope_tokens() == before_logical,
           "recall preserves decoupled logical_rope_tokens");
  }
  expect(shared_alloc->free_pages() == kPhysPages,
         "ZERO physical page leak after 1M decoupled streaming + COW + recall");
}

void test_streaming_lrfu_no_seniority_wall(const MetalContext &ctx) {
  // Reproduces the streaming prefill seniority-wall regression:
  // Early boring pages observed across 60 chunks with raw=0.005 previously
  // inflated to 0.005 / (1 - 0.95) = 0.100 (20x), beating newly arrived 50%/90%
  // needle pages observed once with raw=0.05 (10x higher instantaneous score!).
  KvAccelConfig cfg;
  cfg.mode = KvAccelMode::actkv_lite;
  cfg.actkv_budget_tokens = 768U;  // 12 pages budget: Sink 2 + Middle 8 + Reserve 2
  cfg.actkv_reserve_tokens = 128U; // 2 reserve pages
  cfg.actkv_sink_pages = 2U;
  cfg.actkv_adaptive_budget = false;
  cfg.actkv_lrfu_decay = 0.95F;

  ActKvLiteManager mgr(cfg, cfg.actkv_budget_tokens, cfg.actkv_reserve_tokens,
                       64U);
  KvPagePool pool(ctx, 4096U, 64U, 64U, KvStorageFormat::Affine4Group128);

  // Start with 12 pages (Sink 0..1, Early boring 2..9, Tail 10..11).
  append_tokens(pool, 12U * 64U);
  for (int step = 0; step < 60; ++step) {
    std::vector<float> scores(pool.active_pages(), 0.005F);
    mgr.observe_page_scores(scores, pool);
  }
  // Under scale-invariant decaying peak, boring incumbents stay at ~0.005,
  // never inflating to 0.100!
  expect(pool.page_meta(3).lrfu_score <= 0.0051F,
         "boring early incumbents MUST NOT inflate 20x under streaming prefill");

  // Append 4 new pages: two mid/late needle pages (rope 768, 832) + 2 reserve
  // tail pages (rope 896, 960). Give the two needle pages ONE observation of
  // 0.05 (10x boring incumbents, half of the old 20x inflated wall).
  append_tokens(pool, 4U * 64U);
  {
    std::vector<float> scores(pool.active_pages(), 0.005F);
    scores[12] = 0.05F; // rope_pos 768 (50% needle)
    scores[13] = 0.05F; // rope_pos 832 (90% needle)
    mgr.observe_page_scores(scores, pool);
  }
  expect(pool.page_meta(12).lrfu_score > pool.page_meta(3).lrfu_score * 5.0F,
         "first-observation needle must beat long-lived boring incumbent");

  // Evict down to budget (12 pages): both needles MUST survive!
  const auto ev = mgr.maybe_evict(pool, KvEvictionBoundary::PrefillChunk);
  expect(ev.evicted_page_count == 4U && pool.active_pages() == 12U,
         "PrefillChunk evicted 4 lowest-scoring boring pages");
  bool saw_needle_50 = false;
  bool saw_needle_90 = false;
  for (const auto &m : pool.active_page_meta()) {
    if (m.original_rope_pos == 768U) {
      saw_needle_50 = true;
    }
    if (m.original_rope_pos == 832U) {
      saw_needle_90 = true;
    }
  }
  expect(saw_needle_50 && saw_needle_90,
         "both newly arrived 50% and 90% needle pages survived streaming eviction");
}

void test_quest_perdim_sparse_head_multi_needle_recall(const MetalContext &ctx) {
  constexpr std::uint32_t kLayers = 4U;
  constexpr std::uint32_t kKvHeads = 4U;
  constexpr std::uint32_t kQHeads = 24U; // GQA repeat = 6 (matches Qwen3.8)
  constexpr std::uint32_t kHeadDim = 256U;
  constexpr std::uint32_t kWindowTokens = 8U;
  constexpr std::uint32_t kPageTokens = 4U; // compact valid tokens per test page
  constexpr std::uint32_t kColdPages = 64U;

  KvAccelConfig cfg;
  cfg.mode = KvAccelMode::kvmem_actkv;
  cfg.actkv_budget_tokens = 512U;
  cfg.actkv_reserve_tokens = 128U;
  cfg.actkv_sink_pages = 2U;
  cfg.kvmem_recall_top_pages = 6U;

  ActKvLiteManager mgr(cfg, cfg.actkv_budget_tokens, cfg.actkv_reserve_tokens,
                       64U);
  mgr.set_active_rope_scaling(RopeScalingMode::dynamic_yarn, 4.0);

  // Active pool holds rope_pos 0 (Sink) to verify active-page deduplication.
  KvPagePool active_pool(ctx, 1024U, 64U, 8U, KvStorageFormat::Affine4Group128);
  append_tokens(active_pool, 64U);

  // Deterministic pseudo-random helper in [-1, 1].
  auto det_noise = [](std::uint64_t seed) -> float {
    seed ^= seed >> 33U;
    seed *= 0xff51afd7ed558ccdULL;
    seed ^= seed >> 33U;
    seed *= 0xc4ceb9fe1a85ec53ULL;
    seed ^= seed >> 33U;
    const double u = static_cast<double>(seed & 0xFFFFFFULL) /
                     static_cast<double>(0xFFFFFFULL);
    return static_cast<float>(u * 2.0 - 1.0);
  };

  // Three distinct needles buried at 10% (page 6), 50% (page 32), 90% (page 58),
  // plus a partial neighbor at page 7 (60% of NORTH) to prove peak-ratio
  // weighting prevents one strong needle's neighbors from crowding out SOUTH!
  constexpr std::uint32_t kNorthPage = 6U;
  constexpr std::uint32_t kNorthNeighbor = 7U;
  constexpr std::uint32_t kCenterPage = 32U;
  constexpr std::uint32_t kSouthPage = 58U;

  // Each needle only activates 2 sparse retrieval heads out of 96 (layer, qh)
  // pairs, using alternating per-dimension signs inside the SAME 32-dim subband
  // (completely invisible to 8-subband min/max averaging!).
  auto needle_pattern = [](std::uint32_t needle_id, std::uint32_t d) -> float {
    // Three mutually orthogonal per-dimension +/-1 Walsh-like patterns.
    if (needle_id == 0U) {
      return ((d & 1U) == 0U) ? 1.0F : -1.0F;
    }
    if (needle_id == 1U) {
      return (((d >> 1U) & 1U) == 0U) ? 1.0F : -1.0F;
    }
    return (((d >> 2U) & 1U) == 0U) ? 1.0F : -1.0F;
  };

  // Sparse retrieval (layer, kv_head) pairs: (1, 1) and (3, 3) -> only 2 of 16
  // KV heads (and only 2 of 96 Q heads)!
  auto register_synthetic_page = [&](std::uint32_t page_idx,
                                     std::uint32_t rope_pos,
                                     std::uint64_t slot_id,
                                     double yarn_factor) {
    std::vector<float> keys(
        static_cast<std::size_t>(kLayers) * kPageTokens * kKvHeads * kHeadDim,
        0.0F);
    for (std::uint32_t l = 0U; l < kLayers; ++l) {
      for (std::uint32_t t = 0U; t < kPageTokens; ++t) {
        for (std::uint32_t h = 0U; h < kKvHeads; ++h) {
          float *row = keys.data() +
                       ((static_cast<std::size_t>(l) * kPageTokens + t) *
                            kKvHeads +
                        h) *
                           kHeadDim;
          for (std::uint32_t d = 0U; d < kHeadDim; ++d) {
            const std::uint64_t s =
                (static_cast<std::uint64_t>(page_idx) * 1000003ULL) ^
                (static_cast<std::uint64_t>(l) * 10007ULL) ^
                (static_cast<std::uint64_t>(t) * 997ULL) ^
                (static_cast<std::uint64_t>(h) * 131ULL) ^
                static_cast<std::uint64_t>(d);
            row[d] = 0.25F * det_noise(s);
          }
          // Embed needle signal ONLY on token t==0 of the 2 sparse retrieval
          // (layer, kv_head) pairs.
          const bool is_ret_head =
              (l == 1U && h == 1U) || (l == 3U && h == 3U);
          if (is_ret_head && t == 0U) {
            if (page_idx == kNorthPage) {
              for (std::uint32_t d = 0U; d < kHeadDim; ++d) {
                row[d] = 1.6F * needle_pattern(0U, d);
              }
            } else if (page_idx == kNorthNeighbor) {
              for (std::uint32_t d = 0U; d < kHeadDim; ++d) {
                row[d] = 0.85F * needle_pattern(0U, d);
              }
            } else if (page_idx == kCenterPage) {
              for (std::uint32_t d = 0U; d < kHeadDim; ++d) {
                row[d] = 1.4F * needle_pattern(1U, d);
              }
            } else if (page_idx == kSouthPage) {
              for (std::uint32_t d = 0U; d < kHeadDim; ++d) {
                row[d] = 1.2F * needle_pattern(2U, d);
              }
            }
          }
        }
      }
    }
    ColdKvPageSummary s;
    s.original_rope_pos = rope_pos;
    s.token_count = 64U;
    s.last_lrfu_score = 0.005F;
    s.rope_scaling_mode = RopeScalingMode::dynamic_yarn;
    s.rope_yarn_factor = yarn_factor;
    s.nvme_handle.slot_id = slot_id;
    s.nvme_handle.generation = 1ULL;
    s.nvme_handle.byte_size = 4096U;
    ActKvLiteManager::populate_perdim_key_summary_f32(
        s, keys, kLayers, kKvHeads, kHeadDim, kPageTokens);
    mgr.register_cold_page(std::move(s));
  };

  for (std::uint32_t p = 0U; p < kColdPages; ++p) {
    register_synthetic_page(p, (p + 2U) * 64U, 100ULL + p, 4.0);
  }
  // Colliding active page (rope_pos 0) and mismatched YaRN tier page (2.0).
  register_synthetic_page(kNorthPage, 0U, 900ULL, 4.0);
  register_synthetic_page(kNorthPage, 99999U, 901ULL, 2.0);

  // Build TailQueryVectors [kLayers][kWindowTokens][kQHeads][kHeadDim].
  // - Token w=1 queries NORTH on sparse heads (l=1, qh=7 -> kvh=1) & (l=3, qh=19 -> kvh=3)
  // - Token w=3 queries CENTER on the same 2 sparse heads
  // - Token w=5 queries SOUTH on the same 2 sparse heads
  // - All other tokens & 94 non-retrieval heads are zero-mean boilerplate noise.
  TailQueryVectors tq;
  tq.layer_count = kLayers;
  tq.query_heads = kQHeads;
  tq.kv_heads = kKvHeads;
  tq.head_dim = kHeadDim;
  tq.window_tokens = kWindowTokens;
  tq.q_f32.resize(static_cast<std::size_t>(kLayers) * kWindowTokens * kQHeads *
                  kHeadDim);
  for (std::uint32_t l = 0U; l < kLayers; ++l) {
    for (std::uint32_t w = 0U; w < kWindowTokens; ++w) {
      for (std::uint32_t qh = 0U; qh < kQHeads; ++qh) {
        float *q = tq.q_f32.data() +
                   ((static_cast<std::size_t>(l) * kWindowTokens + w) *
                        kQHeads +
                    qh) *
                       kHeadDim;
        const bool is_ret_q =
            (l == 1U && qh == 7U) || (l == 3U && qh == 19U);
        if (is_ret_q && (w == 1U || w == 3U || w == 5U)) {
          const std::uint32_t nid = (w == 1U) ? 0U : ((w == 3U) ? 1U : 2U);
          for (std::uint32_t d = 0U; d < kHeadDim; ++d) {
            q[d] = needle_pattern(nid, d);
          }
        } else {
          for (std::uint32_t d = 0U; d < kHeadDim; ++d) {
            const std::uint64_t s =
                (static_cast<std::uint64_t>(l) * 50021ULL) ^
                (static_cast<std::uint64_t>(w) * 3571ULL) ^
                (static_cast<std::uint64_t>(qh) * 257ULL) ^
                static_cast<std::uint64_t>(d);
            q[d] = 0.2F * det_noise(s);
          }
        }
      }
    }
  }

  const auto picked = mgr.screen_cold_pages(tq, 100000U, &active_pool);
  expect(picked.size() == cfg.kvmem_recall_top_pages,
         "Quest screening respected kvmem_recall_top_pages=6");
  // Active rope_pos 0 and wrong-tier rope_pos 99999 MUST NOT appear.
  for (const auto &c : picked) {
    expect(c.original_rope_pos != 0U && c.original_rope_pos != 99999U,
           "Quest screening excluded active page and wrong-YaRN-tier page");
  }
  // ALL 3 needles (NORTH, CENTER, SOUTH) MUST land in the top 3!
  const std::uint32_t north_rope = (kNorthPage + 2U) * 64U;
  const std::uint32_t center_rope = (kCenterPage + 2U) * 64U;
  const std::uint32_t south_rope = (kSouthPage + 2U) * 64U;
  bool top3_north = false;
  bool top3_center = false;
  bool top3_south = false;
  for (std::size_t i = 0U; i < 3U; ++i) {
    if (picked[i].original_rope_pos == north_rope) {
      top3_north = true;
    } else if (picked[i].original_rope_pos == center_rope) {
      top3_center = true;
    } else if (picked[i].original_rope_pos == south_rope) {
      top3_south = true;
    }
  }
  expect(top3_north && top3_center && top3_south,
         "per-dim sparse-head Quest recalled ALL 3 needles (10%/50%/90%) in top 3");

  // Single-layer fallback (layer_count==1 aligned to last layer l==3) must still
  // recover SOUTH cleanly.
  TailQueryVectors tq_last;
  tq_last.layer_count = 1U;
  tq_last.query_heads = kQHeads;
  tq_last.kv_heads = kKvHeads;
  tq_last.head_dim = kHeadDim;
  tq_last.window_tokens = 1U;
  tq_last.q_f32.assign(static_cast<std::size_t>(kQHeads) * kHeadDim, 0.0F);
  for (std::uint32_t d = 0U; d < kHeadDim; ++d) {
    tq_last.q_f32[static_cast<std::size_t>(19U) * kHeadDim + d] =
        needle_pattern(2U, d);
  }
  const auto picked_last =
      mgr.screen_cold_pages(tq_last, 100000U, &active_pool, 3U);
  expect(!picked_last.empty() && picked_last[0].original_rope_pos == south_rope,
         "single-layer TailQueryVectors aligned to last layer recalled SOUTH #1");

  // Multi-threaded path check (N >= 256 cold pages -> spawns worker threads).
  for (std::uint32_t p = kColdPages; p < 300U; ++p) {
    register_synthetic_page(p, (p + 2U) * 64U, 100ULL + p, 4.0);
  }
  const auto picked_mt = mgr.screen_cold_pages(tq, 100000U, &active_pool, 3U);
  expect(picked_mt.size() == 3U, "multi-threaded Quest returned 3 candidates");
  bool mt_north = false;
  bool mt_center = false;
  bool mt_south = false;
  for (const auto &c : picked_mt) {
    if (c.original_rope_pos == north_rope) {
      mt_north = true;
    } else if (c.original_rope_pos == center_rope) {
      mt_center = true;
    } else if (c.original_rope_pos == south_rope) {
      mt_south = true;
    }
  }
  expect(mt_north && mt_center && mt_south,
         "multi-threaded (N=300) Quest recalled ALL 3 needles in top 3");

  // Legacy 8-subband fallback when cold summaries have empty per-dim arrays.
  ActKvLiteManager sub_mgr(cfg, cfg.actkv_budget_tokens,
                           cfg.actkv_reserve_tokens, 64U);
  for (std::uint32_t p = 0U; p < 4U; ++p) {
    ColdKvPageSummary s;
    s.original_rope_pos = (p + 2U) * 64U;
    s.token_count = 64U;
    s.layer_count = 1U;
    s.kv_heads = 1U;
    s.nvme_handle.slot_id = 500ULL + p;
    s.nvme_handle.generation = 1ULL;
    s.nvme_handle.byte_size = 4096U;
    s.subband_minmax_f16.assign(16U, ActKvLiteManager::float_to_f16_bits(0.0F));
    const float v = (p == 2U) ? 4.0F : -1.0F;
    s.subband_minmax_f16[0] = ActKvLiteManager::float_to_f16_bits(v);
    s.subband_minmax_f16[8] = ActKvLiteManager::float_to_f16_bits(v);
    sub_mgr.register_cold_page(std::move(s));
  }
  TailQueryVectors tq_sub;
  tq_sub.layer_count = 1U;
  tq_sub.query_heads = 1U;
  tq_sub.kv_heads = 1U;
  tq_sub.head_dim = 64U;
  tq_sub.window_tokens = 1U;
  tq_sub.q_f32.assign(64U, 0.0F);
  for (std::size_t d = 0U; d < 8U; ++d) {
    tq_sub.q_f32[d] = 1.0F;
  }
  const auto picked_sub = sub_mgr.screen_cold_pages(tq_sub, 4096U, nullptr, 2U);
  expect(!picked_sub.empty() && picked_sub[0].original_rope_pos == 256U,
         "empty per-dim summaries fall back cleanly to 8-subband screening");
}

void test_stage2_l1_uma_parked_and_uma_memory_arbiter(const MetalContext &ctx) {
  // 1) KvPagePool L0 <-> L1 zero-copy demotion, COW lease retention, Quest
  //    L1 screening, cached full-page summary reuse, and L1 -> L2 transition.
  KvPagePool pool(ctx, 1024, 64, 24, KvStorageFormat::Affine4Group128);
  append_tokens(pool, 659); // 10 full pages + 19 tail tokens
  pool.set_page_pinned(3, true);
  pool.set_page_action_span(4, true);
  pool.set_page_lrfu_score(2, 0.2F, 1);
  pool.set_page_lrfu_score(4, 2.5F, 1);
  pool.set_page_lrfu_score(6, 0.9F, 1);
  pool.set_page_lrfu_score(7, 0.1F, 1);

  const std::uint32_t slot_p2 = pool.physical_slot(2);
  const std::uint32_t slot_p4 = pool.physical_slot(4);
  const std::uint32_t slot_p6 = pool.physical_slot(6);
  const std::uint32_t slot_p7 = pool.physical_slot(7);
  const std::uint32_t free_before = pool.free_pages();

  const std::array<std::uint32_t, 1> keep_only{5U};
  const auto demoted = pool.demote_active_pages_to_l1(keep_only, /*sink=*/2U,
                                                      /*reserve_tokens=*/128U);
  expect(demoted.evicted_page_count == 4U, "L1 demote evicted 4 pages");
  expect(pool.l1_parked_pages() == 4U, "4 pages parked in L1");
  expect(!pool.dense_history(), "demotion invalidates dense history");
  expect(pool.free_pages() == free_before,
         "L0->L1 demotion retains physical refs (0 free_pages change)");
  expect(pool.ref_count(slot_p2) == 1U && pool.ref_count(slot_p4) == 1U &&
             pool.ref_count(slot_p6) == 1U && pool.ref_count(slot_p7) == 1U,
         "L1 parked physical slots maintain ref_count == 1");

  // Retain prefix lease -> both L0 and L1 parked pages bump ref_count to 2!
  const auto lease = pool.retain_prefix();
  expect(pool.ref_count(slot_p4) == 2U, "retain_prefix bumps L1 parked ref");

  // Register L1 pages in ActKvLiteManager WITHOUT nvme_handle, verify Quest
  // L1 recall + persistent 64-token summary cache!
  KvAccelConfig cfg{};
  cfg.mode = KvAccelMode::actkv_lite;
  cfg.actkv_budget_tokens = 384U;
  cfg.actkv_reserve_tokens = 128U;
  cfg.actkv_sink_pages = 2U;
  cfg.kvmem_recall_top_pages = 2U;
  ActKvLiteManager mgr(cfg, 384U, 128U, 64U);
  for (const auto &ev : demoted.evicted_pages) {
    ColdKvPageSummary s{};
    s.original_rope_pos = ev.original_rope_pos;
    s.token_count = ev.token_count;
    s.last_lrfu_score = ev.lrfu_score;
    s.action_span = ev.action_span;
    s.is_l1_parked = true;
    s.l1_physical_slot = ev.physical_slot;
    s.layer_count = 1U;
    s.kv_heads = 1U;
    const float v = (ev.original_rope_pos == 256U) ? 8.0F : 0.1F;
    s.subband_minmax_f16.assign(16U, ActKvLiteManager::float_to_f16_bits(v));
    mgr.register_cold_page(std::move(s));
  }
  expect(mgr.find_cached_full_page_summary(256U, RopeScalingMode::off, 1.0) !=
             nullptr,
         "immutable 64-token page summary cached on L1 registration");

  std::array<QuerySubbandHeadProfile, 1> qprof{};
  qprof[0].q_pos[0] = 1.0F;
  const auto cands = mgr.screen_cold_pages(qprof, pool.logical_rope_tokens(),
                                           &pool, 1U);
  expect(cands.size() == 1U && cands[0].is_l1_parked &&
             cands[0].original_rope_pos == 256U &&
             cands[0].l1_physical_slot == slot_p4,
         "Quest L1 screening selected needle page 256 without NVMe handle");

  const std::array<std::uint32_t, 1> promote_pos{256U};
  const std::uint32_t promoted = pool.promote_l1_pages_to_l0(promote_pos, 2U);
  expect(promoted == 1U && pool.l1_parked_pages() == 3U,
         "promote_l1_pages_to_l0 spliced page 256 back into L0");
  expect(mgr.remove_cold_page(256U), "removed promoted page from evicted set");
  expect(mgr.find_cached_full_page_summary(256U, RopeScalingMode::off, 1.0) !=
             nullptr,
         "cached full-page summary persists across L1->L0 promotion");

  // Coldest L1 extraction + L1->L2 transition + release_page.
  const auto coldest = pool.take_coldest_l1_pages(2U);
  expect(coldest.size() == 2U && coldest[0].meta.original_rope_pos == 448U &&
             coldest[1].meta.original_rope_pos == 128U,
         "take_coldest_l1_pages ordered lowest LRFU non-action pages first");
  expect(pool.l1_parked_pages() == 1U, "1 L1 page remains after taking 2");
  NvmePageHandle mock_l2{};
  mock_l2.slot_id = 42ULL;
  mock_l2.generation = 1ULL;
  mock_l2.byte_size = 4096U;
  expect(mgr.transition_l1_to_l2(coldest[0].meta.original_rope_pos, mock_l2),
         "transition_l1_to_l2 updated backing handle cleanly");
  for (const auto &c : coldest) {
    expect(!pool.release_page(c.physical_slot),
           "a cold page with a retained prefix lease is not free yet");
  }
  const auto residency = pool.residency();
  expect(residency.active_pages == 8U && residency.parked_pages == 1U,
         "committed L0/L1 counts follow promote and detach");
  pool.release_prefix(lease);
  expect(pool.free_pages() == free_before + 2U,
         "releasing 2 L1->L2 pages + lease freed exactly 2 physical slots");

  ColdKvPageSummary replacement;
  replacement.original_rope_pos = 256U;
  replacement.token_count = 64U;
  replacement.is_l1_parked = true;
  replacement.l1_physical_slot = slot_p4;
  mgr.restore_evicted_summaries(std::span(&replacement, 1));
  const auto *restored =
      mgr.find_cached_full_page_summary(256U, RopeScalingMode::off, 1.0);
  expect(restored != nullptr && restored->subband_minmax_f16.empty(),
         "snapshot restore must not inherit a prior history's page summary");

  KvPagePool proof(ctx, 512, 64, 8, KvStorageFormat::Affine4Group128);
  const auto primed_bytes = proof.prime_prefix_lease_storage();
  expect(primed_bytes > 0U && !proof.has_prefix_leases() &&
             proof.free_pages() == proof.physical_pages(),
         "priming metadata must not retain any physical pages");
  expect(proof.prime_prefix_lease_storage() == primed_bytes,
         "repeated priming must preserve the metadata capacity bound");
  append_tokens(proof, 192U);
  const auto dense_lease = proof.retain_prefix();
  const std::array<std::uint32_t, 2> keep{0U, 2U};
  expect(proof.demote_active_pages_to_l1(keep).evicted_page_count == 1U,
         "one middle page has been demoted");
  const std::array<std::uint32_t, 1> recall{64U};
  expect(proof.promote_l1_pages_to_l0(recall, 0U) == 1U &&
             proof.active_kv_tokens() == proof.logical_rope_tokens() &&
             !proof.dense_history(),
         "recall does not restore the dense provenance of a history");
  proof.restore_prefix(dense_lease);
  expect(proof.dense_history(), "restoring a dense lease restores its proof");
  proof.release_prefix(dense_lease);
  expect(!proof.has_prefix_leases() && !proof.prefix_lease_pages(dense_lease),
         "retired lease storage owns no live page view");
  expect(proof.demote_active_pages_to_l1(keep).evicted_page_count == 1U,
         "reused lease test parks the middle page");
  const auto parked_slot = proof.parked_page_entries().front().physical_slot;
  const auto parked_refs = proof.ref_count(parked_slot);
  const auto recycled_lease = proof.retain_prefix();
  const auto recycled_pages = proof.prefix_lease_pages(recycled_lease);
  expect(recycled_lease != dense_lease &&
             proof.has_prefix_leases() && recycled_pages &&
             recycled_pages->size() == proof.active_pages() &&
             proof.ref_count(parked_slot) == parked_refs + 1U,
         "recycled storage receives a new ID and owns only the new references");
  bool stale_id_rejected = false;
  try {
    proof.restore_prefix(dense_lease);
  } catch (const std::out_of_range &) {
    stale_id_rejected = true;
  }
  expect(stale_id_rejected, "retired lease ID remains invalid after node reuse");
  proof.restore_prefix(recycled_lease);
  expect(!proof.dense_history() && proof.l1_parked_pages() == 1U,
         "reused storage restores only the new snapshot metadata");
  proof.release_prefix(recycled_lease);
  expect(proof.ref_count(parked_slot) == parked_refs,
         "releasing a recycled lease drops its physical reference exactly once");

  // 2) UmaMemoryArbiter 3-ledger accounting, async 85%->75% high-watermark
  //    drain, and cross-model reserve_pinned reclamation.
  constexpr std::uint64_t kMiB = 1ULL << 20;
  UmaMemoryArbiter arbiter(100ULL * kMiB, 0.85, 0.75);
  std::atomic<std::uint64_t> warm_a{45ULL * kMiB};
  std::atomic<std::uint64_t> warm_b{15ULL * kMiB};
  const auto cid_a = arbiter.register_client(
      "model_a",
      UmaMemoryClientCallbacks{
          .pinned_bytes = [] { return 30ULL * kMiB; },
          .warm_bytes = [&] { return warm_a.load(); },
          .reclaim_warm_bytes =
              [&](std::uint64_t target, bool) {
                std::uint64_t cur = warm_a.load();
                const std::uint64_t take = std::min(cur, target);
                warm_a.store(cur - take);
                return take;
              },
      });
  const auto cid_b = arbiter.register_client(
      "model_b",
      UmaMemoryClientCallbacks{
          .pinned_bytes = [] { return 10ULL * kMiB; },
          .warm_bytes = [&] { return warm_b.load(); },
          .reclaim_warm_bytes =
              [&](std::uint64_t target, bool) {
                std::uint64_t cur = warm_b.load();
                const std::uint64_t take = std::min(cur, target);
                warm_b.store(cur - take);
                return take;
              },
      });
  // Total = (30 + 10) pinned + (45 + 15) warm = 100 MiB > 85 MiB high-watermark!
  expect(arbiter.above_high_watermark(), "100 MiB > 85 MiB triggers high-watermark");
  arbiter.notify_usage_changed();
  for (int i = 0; i < 100; ++i) {
    const auto s = arbiter.snapshot();
    if (s.pinned_bytes + s.warm_reclaimable_bytes <= 75ULL * kMiB) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  const auto after_drain = arbiter.snapshot();
  expect(after_drain.pinned_bytes + after_drain.warm_reclaimable_bytes <=
             75ULL * kMiB &&
             arbiter.high_watermark_drains() >= 1ULL &&
             arbiter.total_reclaimed_bytes() >= 25ULL * kMiB,
         "background async high-watermark worker drained warm UMA to <= 75%");

  // Cross-client reserve_pinned(35 MiB): 40 MiB pinned + 35 MiB new = 75 MiB,
  // so remaining warm memory must be reclaimed down to fit!
  auto res_ok = arbiter.reserve_pinned(35ULL * kMiB);
  expect(bool(res_ok), "reserve_pinned(35 MiB) succeeded after cross-client reclaim");
  auto res_too_big = arbiter.reserve_pinned(30ULL * kMiB);
  expect(!bool(res_too_big),
         "reserve_pinned exceeding rigid budget safely declined");
  res_ok.release();
  arbiter.unregister_client(cid_a);
  arbiter.unregister_client(cid_b);
}

void test_concurrent_residency_snapshot(const MetalContext &ctx) {
  KvPagePool pool(ctx, 512, 64, 8, KvStorageFormat::Affine4Group128);
  append_tokens(pool, 192U);
  const std::array<std::uint32_t, 2> keep{0U, 2U};
  const std::array<std::uint32_t, 1> recall{64U};
  std::barrier<> start(2);
  std::atomic<bool> consistent{true};
  std::jthread observer([&](std::stop_token stop) {
    start.arrive_and_wait();
    while (!stop.stop_requested()) {
      const auto snapshot = pool.residency();
      if (snapshot.active_pages + snapshot.parked_pages != 3U)
        consistent.store(false, std::memory_order_relaxed);
    }
  });
  start.arrive_and_wait();
  for (unsigned i = 0; i < 100U; ++i) {
    expect(pool.demote_active_pages_to_l1(keep).evicted_page_count == 1U,
           "transition to parked residency");
    expect(pool.promote_l1_pages_to_l0(recall, 0U) == 1U,
           "transition to active residency");
  }
  observer.request_stop();
  observer.join();
  expect(consistent.load(), "concurrent reader observed a torn tier transition");
}

void test_concurrent_pinned_reservations() {
  constexpr std::uint64_t kMiB = 1ULL << 20;
  UmaMemoryArbiter arbiter(100ULL * kMiB);
  std::barrier<> both_reading(2);
  std::atomic<unsigned> reads{0};
  const auto client = arbiter.register_client(
      "fixture", UmaMemoryClientCallbacks{
                     .pinned_bytes = [&] {
                       if (reads.fetch_add(1) < 2U)
                         both_reading.arrive_and_wait();
                       return 40ULL * kMiB;
                     },
                     .warm_bytes = {},
                     .reclaim_warm_bytes = {}});
  std::array<UmaMemoryArbiter::PinnedReservation, 2> reservations;
  std::jthread first([&] { reservations[0] = arbiter.reserve_pinned(40ULL * kMiB); });
  std::jthread second([&] { reservations[1] = arbiter.reserve_pinned(40ULL * kMiB); });
  first.join();
  second.join();
  expect(bool(reservations[0]) != bool(reservations[1]),
         "concurrent reservations cannot spend the same headroom");
  expect(arbiter.snapshot().pinned_bytes == 80ULL * kMiB,
         "only the granted reservation is accounted");
  for (auto &reservation : reservations)
    reservation.release();
  arbiter.unregister_client(client);
  expect(arbiter.snapshot().pinned_bytes == 0, "reservation and client fully released");
}

void test_uma_host_guard_three_ceilings_and_pressure() {
  constexpr std::uint64_t kGiB = 1ULL << 30;
  struct MockHost {
    HostMemoryStats stats{};
  } mock;
  mock.stats.total_ram_bytes = 256ULL * kGiB;
  mock.stats.metal_cap_bytes = 243ULL * kGiB;
  mock.stats.valid = true;

  // Verify Safe / Balanced / Aggressive / Custom static reserves.
  {
    UmaMemoryArbiter arb;
    arb.configure_host_guard(UmaHostGuardConfig{
        .enabled = true,
        .tier = UmaGuardTier::Safe,
        .sampler = [&] { return mock.stats; },
    });
    mock.stats.own_phys_footprint_bytes = 10ULL * kGiB;
    mock.stats.free_bytes = 240ULL * kGiB;
    const auto s_safe = arb.snapshot();
    expect(s_safe.static_ceiling_bytes == 224ULL * kGiB,
           "Safe tier reserves max 32 GiB on 256 GiB host");

    mock.stats.free_bytes = 246ULL * kGiB;
    arb.configure_host_guard(UmaHostGuardConfig{
        .enabled = true,
        .tier = UmaGuardTier::Balanced,
        .sampler = [&] { return mock.stats; },
    });
    const auto s_bal = arb.snapshot();
    expect(s_bal.static_ceiling_bytes == 243ULL * kGiB &&
               s_bal.effective_budget_bytes == 243ULL * kGiB,
           "Balanced tier reserves 13 GiB on 256 GiB host (within 243 GiB metal cap)");
    mock.stats.free_bytes = 240ULL * kGiB;

    arb.configure_host_guard(UmaHostGuardConfig{
        .enabled = true,
        .tier = UmaGuardTier::Aggressive,
        .sampler = [&] { return mock.stats; },
    });
    const auto s_agg = arb.snapshot();
    expect(s_agg.static_ceiling_bytes == 250ULL * kGiB,
           "Aggressive tier reserves 6 GiB (max 250 GiB) on 256 GiB host");

    arb.configure_host_guard(UmaHostGuardConfig{
        .enabled = true,
        .tier = UmaGuardTier::Custom,
        .custom_ceiling_bytes = 200ULL * kGiB,
        .sampler = [&] { return mock.stats; },
    });
    const auto s_custom = arb.snapshot();
    expect(s_custom.static_ceiling_bytes == 200ULL * kGiB,
           "Custom tier respects explicit ceiling");

    arb.configure_host_guard(UmaHostGuardConfig{
        .enabled = true,
        .tier = UmaGuardTier::Custom,
        .custom_ceiling_bytes = 254ULL * kGiB,
        .sampler = [&] { return mock.stats; },
    });
    const auto s_custom_clamped = arb.snapshot();
    expect(s_custom_clamped.static_ceiling_bytes == 250ULL * kGiB,
           "Custom tier clamps above 250 GiB safety reserve on 256 GiB host");

    // 512 GiB host sanity checks: Safe=480 GiB, Balanced=486.4 GiB (95%), Aggressive=500 GiB.
    HostMemoryStats stats_512{};
    stats_512.total_ram_bytes = 512ULL * kGiB;
    stats_512.metal_cap_bytes = 486ULL * kGiB;
    stats_512.own_phys_footprint_bytes = 10ULL * kGiB;
    stats_512.free_bytes = 490ULL * kGiB;
    stats_512.valid = true;

    arb.configure_host_guard(UmaHostGuardConfig{
        .enabled = true,
        .tier = UmaGuardTier::Safe,
        .sampler = [&] { return stats_512; },
    });
    expect(arb.snapshot().static_ceiling_bytes == 480ULL * kGiB,
           "Safe tier reserves max 32 GiB on 512 GiB host");

    arb.configure_host_guard(UmaHostGuardConfig{
        .enabled = true,
        .tier = UmaGuardTier::Balanced,
        .sampler = [&] { return stats_512; },
    });
    const auto bal_512 = arb.snapshot().static_ceiling_bytes;
    const std::uint64_t expected_bal_512 = static_cast<std::uint64_t>(512.0 * 0.95 * double(kGiB));
    expect((bal_512 >= expected_bal_512 ? bal_512 - expected_bal_512 : expected_bal_512 - bal_512) <= (1ULL << 20),
           "Balanced tier caps at 95% (486.4 GiB) on 512 GiB host");

    arb.configure_host_guard(UmaHostGuardConfig{
        .enabled = true,
        .tier = UmaGuardTier::Aggressive,
        .sampler = [&] { return stats_512; },
    });
    expect(arb.snapshot().static_ceiling_bytes == 500ULL * kGiB,
           "Aggressive tier reserves max 12 GiB (500 GiB) on 512 GiB host");
  }

  // Verify dynamic ceiling drops under external pressure, release credit
  // gives temporary headroom & decays, and Emergency requires 3 consecutive
  // over-abort polls or OS CRITICAL.
  UmaMemoryArbiter arb;
  arb.configure_host_guard(UmaHostGuardConfig{
      .enabled = true,
      .tier = UmaGuardTier::Balanced, // 13 GiB reserve, 0.25 active reclaim
      .sampler = [&] { return mock.stats; },
  });

  // Balanced pressure transitions:
  mock.stats.own_phys_footprint_bytes = 92ULL * kGiB;
  mock.stats.own_graphics_footprint_bytes = 88ULL * kGiB; // own_cpu = 4 GiB
  mock.stats.free_bytes = 20ULL * kGiB;
  mock.stats.inactive_bytes = 2ULL * kGiB;
  mock.stats.external_bytes = 2ULL * kGiB;
  mock.stats.active_bytes = 4ULL * kGiB; // own_cpu=4 => other active = 0
  // dynamic = 92 + 20 + 2 - 13 = 101 GiB => 92/101 = 91.1% => Soft
  UmaMemorySnapshot snap{};
  auto lvl = arb.evaluate_pressure(&snap);
  expect(snap.dynamic_ceiling_bytes == 101ULL * kGiB,
         "dynamic_ceiling matches 3-ceiling formula");
  expect(snap.metal_cap_effective_bytes == (243ULL + 4ULL) * kGiB,
         "metal_cap_effective adds own_cpu to metal cap");
  expect(lvl == UmaPressureLevel::Soft, "91% usage hits Soft pressure");

  // Push free down to 9 GiB -> dynamic = 92 + 9 + 2 - 13 = 90 GiB -> Hard, NOT Emergency
  mock.stats.free_bytes = 9ULL * kGiB;
  lvl = arb.evaluate_pressure(&snap);
  expect(lvl == UmaPressureLevel::Hard,
         "dynamic ceiling contraction alone stops at Hard, not Emergency");

  // Record 20 GiB release: temporarily adds +20 GiB credit while own_phys lags
  arb.record_memory_release(20ULL * kGiB);
  lvl = arb.evaluate_pressure(&snap);
  expect(snap.release_credit_bytes == 20ULL * kGiB &&
             snap.dynamic_ceiling_bytes == 110ULL * kGiB &&
             lvl == UmaPressureLevel::Ok,
         "release_credit grants temporary headroom until kernel accounting catches up");

  // Kernel catches up by 15 GiB (92 -> 77 GiB): credit decays from 20 -> 5 GiB
  mock.stats.own_phys_footprint_bytes = 77ULL * kGiB;
  lvl = arb.evaluate_pressure(&snap);
  expect(snap.release_credit_bytes == 5ULL * kGiB,
         "release_credit decays proportionally as phys_footprint drops");

  // Hysteresis for abort_limit breach: 3 consecutive polls required at exact
  // abort_limit (min(243, 243) = 243 GiB), whereas +1 GiB (> 512 MiB margin) escalates immediately.
  mock.stats.own_phys_footprint_bytes = 50ULL * kGiB;
  mock.stats.own_graphics_footprint_bytes = 50ULL * kGiB;
  mock.stats.free_bytes = 243ULL * kGiB;
  expect(arb.evaluate_pressure(&snap) == UmaPressureLevel::Ok, "reset streak");
  mock.stats.own_phys_footprint_bytes = 243ULL * kGiB;
  mock.stats.own_graphics_footprint_bytes = 243ULL * kGiB;
  expect(arb.evaluate_pressure(&snap) == UmaPressureLevel::Hard,
         "poll 1 at abort_limit is Hard");
  expect(arb.evaluate_pressure(&snap) == UmaPressureLevel::Hard,
         "poll 2 at abort_limit is Hard");
  expect(arb.evaluate_pressure(&snap) == UmaPressureLevel::Emergency,
         "poll 3 consecutive at abort_limit escalates to Emergency");
  mock.stats.own_phys_footprint_bytes = 50ULL * kGiB;
  mock.stats.own_graphics_footprint_bytes = 50ULL * kGiB;
  expect(arb.evaluate_pressure(&snap) == UmaPressureLevel::Ok, "reset streak 2");
  mock.stats.own_phys_footprint_bytes = 244ULL * kGiB;
  mock.stats.own_graphics_footprint_bytes = 244ULL * kGiB;
  expect(arb.evaluate_pressure(&snap) == UmaPressureLevel::Emergency,
         "spike above abort_limit + margin escalates to Emergency immediately");

  // OS CRITICAL escalates immediately
  mock.stats.own_phys_footprint_bytes = 50ULL * kGiB;
  mock.stats.os_memory_pressure_level = 2;
  expect(arb.evaluate_pressure(&snap) == UmaPressureLevel::Emergency,
         "OS CRITICAL immediately triggers Emergency");

  // Verify tier-aligned Soft / Hard thresholds across Safe / Balanced / Aggressive / Custom.
  mock.stats.os_memory_pressure_level = 0;
  mock.stats.free_bytes = 200ULL * kGiB;
  mock.stats.inactive_bytes = 0ULL;
  mock.stats.external_bytes = 0ULL;
  mock.stats.active_bytes = 0ULL;
  auto set_usage = [&](std::uint64_t gib) {
    mock.stats.own_phys_footprint_bytes = gib * kGiB;
    mock.stats.own_graphics_footprint_bytes = gib * kGiB;
    mock.stats.free_bytes = (250ULL > gib) ? (250ULL - gib) * kGiB : 0ULL;
  };
  // Use Custom ceiling = 100 GiB -> Safe(no custom) vs Balanced(90/96) vs Aggressive(93/97) vs Custom(92/97)
  mock.stats.total_ram_bytes = 108ULL * kGiB;
  mock.stats.metal_cap_bytes = 100ULL * kGiB;
  arb.configure_host_guard(UmaHostGuardConfig{
      .enabled = true,
      .tier = UmaGuardTier::Balanced,
      .sampler = [&] { return mock.stats; },
  });
  set_usage(89ULL); // 89/100 < 90% => Ok in Balanced
  expect(arb.evaluate_pressure(&snap) == UmaPressureLevel::Ok,
         "Balanced 89% stays Ok (< 90% Soft)");
  set_usage(91ULL); // 91/100 >= 90% => Soft in Balanced
  expect(arb.evaluate_pressure(&snap) == UmaPressureLevel::Soft,
         "Balanced 91% hits Soft (>= 90%)");

  arb.configure_host_guard(UmaHostGuardConfig{
      .enabled = true,
      .tier = UmaGuardTier::Aggressive,
      .sampler = [&] { return mock.stats; },
  });
  set_usage(91ULL); // 91/100 < 93% => Ok in Aggressive
  expect(arb.evaluate_pressure(&snap) == UmaPressureLevel::Ok,
         "Aggressive 91% stays Ok (< 93% Soft)");
  set_usage(94ULL); // 94/100 >= 93% => Soft in Aggressive
  expect(arb.evaluate_pressure(&snap) == UmaPressureLevel::Soft,
         "Aggressive 94% hits Soft (>= 93%)");

  arb.configure_host_guard(UmaHostGuardConfig{
      .enabled = true,
      .tier = UmaGuardTier::Safe,
      .sampler = [&] { return mock.stats; },
  });
  // Static ceiling for 108G Safe: 108 - 21.6 = 86.4 GiB => metal_cap=100G, eff_budget=86.4G, Soft=85%(73.4G)
  set_usage(80ULL); // 80/86.4 = 92.6% >= 85% (and < 95% Hard) => Soft in Safe
  expect(arb.evaluate_pressure(&snap) == UmaPressureLevel::Soft,
         "Safe 87% hits Soft (>= 85%)");
}

void test_logical_table_incremental_parity_and_8x204k_bench(
    const MetalContext &ctx) {
  auto read_logical_table = [](const KvPagePool &pool) {
    const auto bytes = pool.logical_table_buffer().read();
    std::vector<std::uint32_t> values(bytes.size() / sizeof(std::uint32_t));
    std::memcpy(values.data(), bytes.data(), bytes.size());
    return values;
  };
  struct EnvGuard {
    const char *prev = nullptr;
    EnvGuard() { prev = std::getenv("OMLX_M5_DISABLE_Q4_S10_KV_HOST_TIER0"); }
    ~EnvGuard() {
      if (prev)
        ::setenv("OMLX_M5_DISABLE_Q4_S10_KV_HOST_TIER0", prev, 1);
      else
        ::unsetenv("OMLX_M5_DISABLE_Q4_S10_KV_HOST_TIER0");
    }
  } env_guard;

  auto run_parity_sequence = [&](bool disable_opt) {
    if (disable_opt)
      ::setenv("OMLX_M5_DISABLE_Q4_S10_KV_HOST_TIER0", "1", 1);
    else
      ::unsetenv("OMLX_M5_DISABLE_Q4_S10_KV_HOST_TIER0");
    auto alloc = std::make_shared<SharedPhysicalPageAllocator>(32U);
    KvPagePool a(ctx, 1024U, 64U, alloc, KvStorageFormat::Affine4Group128);
    KvPagePool b(ctx, 1024U, 64U, alloc, KvStorageFormat::Affine4Group128);
    a.enable_logical_table(ctx);
    b.enable_logical_table(ctx);

    std::vector<std::vector<std::uint32_t>> snapshots;
    auto record = [&](const KvPagePool &p) {
      snapshots.push_back(read_logical_table(p));
    };
    static_cast<void>(a.begin_append(200U));
    record(a);
    a.commit(150U); // 3 pages (0,1,2) partial tail
    record(a);
    static_cast<void>(a.begin_append(30U)); // still fits page 2
    record(a);
    a.abort();
    record(a);
    static_cast<void>(a.begin_append(90U)); // 150+90=240 -> crosses to page 3
    record(a);
    a.commit(20U); // 170 tokens -> page 3 must be unmapped
    record(a);
    b.install_shared_prefix(a.active_kv_tokens(), a.mapped_slots());
    record(b);
    const auto cow_c = b.begin_append(120U); // COW partial tail page 2 + page 3..4
    expect(!cow_c.empty(), "expected COW copy on shared tail");
    record(b);
    b.abort();
    record(b);
    static_cast<void>(b.cow_page_if_shared(1U));
    record(b);
    const std::array<std::uint32_t, 1> keep_p{0U};
    static_cast<void>(b.demote_active_pages_to_l1(keep_p, 1U, 64U));
    record(b);
    static_cast<void>(b.begin_append(100U));
    record(b);
    b.commit(100U);
    record(b);
    b.truncate(140U);
    record(b);
    return snapshots;
  };
  const auto off_snaps = run_parity_sequence(true);
  const auto on_snaps = run_parity_sequence(false);
  expect(off_snaps.size() == on_snaps.size(), "parity snapshot count");
  for (std::size_t i = 0; i < off_snaps.size(); ++i) {
    expect(off_snaps[i] == on_snaps[i],
           "logical_table bit-identical parity mismatch at step " +
               std::to_string(i));
  }

  // 8 x 204,800-token Host Batch-Prep Microbench (3,200 active pages x 8 slots).
  auto run_8x204k_bench = [&](bool disable_opt) -> double {
    if (disable_opt)
      ::setenv("OMLX_M5_DISABLE_Q4_S10_KV_HOST_TIER0", "1", 1);
    else
      ::unsetenv("OMLX_M5_DISABLE_Q4_S10_KV_HOST_TIER0");
    auto shared_alloc = std::make_shared<SharedPhysicalPageAllocator>(32768U);
    std::vector<std::unique_ptr<KvPagePool>> pools;
    pools.reserve(8U);
    for (std::size_t s = 0; s < 8U; ++s) {
      auto p = std::make_unique<KvPagePool>(ctx, 262144U, 64U, shared_alloc,
                                            KvStorageFormat::Affine4Group128);
      p->enable_logical_table(ctx);
      append_tokens(*p, 204800U);
      pools.push_back(std::move(p));
    }
    constexpr int kWarmup = 20;
    constexpr int kSteps = 200;
    std::vector<double> us_samples;
    us_samples.reserve(kSteps);
    for (int step = 0; step < kWarmup + kSteps; ++step) {
      const auto t0 = std::chrono::steady_clock::now();
      std::uint64_t acc = 0ULL;
      for (std::size_t s = 0; s < 8U; ++s) {
        static_cast<void>(pools[s]->begin_append(4U));
        pools[s]->commit(3U);
        const auto res = pools[s]->residency();
        acc += res.active_pages + pools[s]->free_pages();
      }
      const auto t1 = std::chrono::steady_clock::now();
      if (acc == UINT64_MAX)
        throw std::runtime_error("unreachable");
      if (step >= kWarmup) {
        us_samples.push_back(
            std::chrono::duration<double, std::micro>(t1 - t0).count());
      }
    }
    std::sort(us_samples.begin(), us_samples.end());
    return us_samples[us_samples.size() / 2U];
  };
  const double off_med_us = run_8x204k_bench(true);
  const double on_med_us = run_8x204k_bench(false);
  std::cout << "s6a_8x204k_bench: off_med_us=" << off_med_us
            << " on_med_us=" << on_med_us
            << " speedup=" << (off_med_us / std::max(0.001, on_med_us)) << "x\n";
  expect(on_med_us <= 100.0,
         "Stage 6A 8x204.8K host batch-prep median exceeds 0.10 ms (100 us)");
}

} // namespace

int main() {
  try {
    test_concurrent_pinned_reservations();
    test_uma_host_guard_three_ceilings_and_pressure();
    auto ctx = MetalContext::create();
    test_decoupled_compaction_and_tail_invariance(ctx, KvStorageFormat::BFloat16);
    test_decoupled_compaction_and_tail_invariance(
        ctx, KvStorageFormat::Affine4Group128);
    test_cow_refcount_safety_and_summary_hooks(ctx);
    test_actkv_manager_lrfu_adaptive_and_screening(ctx);
    test_decoupled_physical_lt_logical_1m_streaming(ctx);
    test_streaming_lrfu_no_seniority_wall(ctx);
    test_quest_perdim_sparse_head_multi_needle_recall(ctx);
    test_stage2_l1_uma_parked_and_uma_memory_arbiter(ctx);
    test_concurrent_residency_snapshot(ctx);
    test_logical_table_incremental_parity_and_8x204k_bench(ctx);
    std::cout << "test_kv_page_pool_actkv passed\n";
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
