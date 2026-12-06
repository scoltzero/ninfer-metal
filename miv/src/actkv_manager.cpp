#include "actkv_manager.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>
#include <unordered_set>

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#endif

namespace omlx::m5 {
namespace {

using U32 = std::uint32_t;
using U64 = std::uint64_t;

constexpr std::size_t kMaxCachedFullPageSummaries = 16384U;

U64 summary_rope_tier_hash(const ColdKvPageSummary &s) noexcept {
  if (s.nvme_handle.valid() && s.nvme_handle.rope_tier_hash != 0ULL) {
    return s.nvme_handle.rope_tier_hash;
  }
  return rope_scaling_tier_hash(s.rope_scaling_mode, s.rope_yarn_factor);
}

U32 pages_for(U32 tokens, U32 page_tokens) noexcept {
  if (page_tokens == 0U || tokens == 0U) {
    return 0U;
  }
  return static_cast<U32>((U64(tokens) + U64(page_tokens) - 1ULL) /
                          U64(page_tokens));
}

struct ThreadJoinGuard {
  std::vector<std::thread> &threads;
  ~ThreadJoinGuard() {
    for (auto &t : threads) {
      if (t.joinable()) {
        t.join();
      }
    }
  }
};

inline void dot1_i8_pair(const std::int8_t *qp, const std::int8_t *qn,
                         const std::int8_t *kmax, const std::int8_t *kmin,
                         U32 dim, std::int32_t &out_pos,
                         std::int32_t &out_neg) noexcept {
  U32 d = 0U;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
  int32x4_t ap = vdupq_n_s32(0);
  int32x4_t an = vdupq_n_s32(0);
  for (; d + 16U <= dim; d += 16U) {
    ap = vdotq_s32(ap, vld1q_s8(qp + d), vld1q_s8(kmax + d));
    an = vdotq_s32(an, vld1q_s8(qn + d), vld1q_s8(kmin + d));
  }
  std::int32_t sp = vaddvq_s32(ap);
  std::int32_t sn = vaddvq_s32(an);
#else
  std::int32_t sp = 0;
  std::int32_t sn = 0;
#endif
  for (; d < dim; ++d) {
    sp += static_cast<std::int32_t>(qp[d]) * static_cast<std::int32_t>(kmax[d]);
    sn += static_cast<std::int32_t>(qn[d]) * static_cast<std::int32_t>(kmin[d]);
  }
  out_pos = sp;
  out_neg = sn;
}

inline void dot4_i8_pair(const std::int8_t *qp0, const std::int8_t *qn0,
                         const std::int8_t *qp1, const std::int8_t *qn1,
                         const std::int8_t *qp2, const std::int8_t *qn2,
                         const std::int8_t *qp3, const std::int8_t *qn3,
                         const std::int8_t *kmax, const std::int8_t *kmin,
                         U32 dim, std::int32_t (&out_pos)[4],
                         std::int32_t (&out_neg)[4]) noexcept {
  U32 d = 0U;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
  int32x4_t ap0 = vdupq_n_s32(0);
  int32x4_t an0 = vdupq_n_s32(0);
  int32x4_t ap1 = vdupq_n_s32(0);
  int32x4_t an1 = vdupq_n_s32(0);
  int32x4_t ap2 = vdupq_n_s32(0);
  int32x4_t an2 = vdupq_n_s32(0);
  int32x4_t ap3 = vdupq_n_s32(0);
  int32x4_t an3 = vdupq_n_s32(0);
  for (; d + 16U <= dim; d += 16U) {
    const int8x16_t kmx = vld1q_s8(kmax + d);
    const int8x16_t kmn = vld1q_s8(kmin + d);
    ap0 = vdotq_s32(ap0, vld1q_s8(qp0 + d), kmx);
    an0 = vdotq_s32(an0, vld1q_s8(qn0 + d), kmn);
    ap1 = vdotq_s32(ap1, vld1q_s8(qp1 + d), kmx);
    an1 = vdotq_s32(an1, vld1q_s8(qn1 + d), kmn);
    ap2 = vdotq_s32(ap2, vld1q_s8(qp2 + d), kmx);
    an2 = vdotq_s32(an2, vld1q_s8(qn2 + d), kmn);
    ap3 = vdotq_s32(ap3, vld1q_s8(qp3 + d), kmx);
    an3 = vdotq_s32(an3, vld1q_s8(qn3 + d), kmn);
  }
  out_pos[0] = vaddvq_s32(ap0);
  out_neg[0] = vaddvq_s32(an0);
  out_pos[1] = vaddvq_s32(ap1);
  out_neg[1] = vaddvq_s32(an1);
  out_pos[2] = vaddvq_s32(ap2);
  out_neg[2] = vaddvq_s32(an2);
  out_pos[3] = vaddvq_s32(ap3);
  out_neg[3] = vaddvq_s32(an3);
#else
  out_pos[0] = out_pos[1] = out_pos[2] = out_pos[3] = 0;
  out_neg[0] = out_neg[1] = out_neg[2] = out_neg[3] = 0;
#endif
  for (; d < dim; ++d) {
    const std::int32_t mx = static_cast<std::int32_t>(kmax[d]);
    const std::int32_t mn = static_cast<std::int32_t>(kmin[d]);
    out_pos[0] += static_cast<std::int32_t>(qp0[d]) * mx;
    out_neg[0] += static_cast<std::int32_t>(qn0[d]) * mn;
    out_pos[1] += static_cast<std::int32_t>(qp1[d]) * mx;
    out_neg[1] += static_cast<std::int32_t>(qn1[d]) * mn;
    out_pos[2] += static_cast<std::int32_t>(qp2[d]) * mx;
    out_neg[2] += static_cast<std::int32_t>(qn2[d]) * mn;
    out_pos[3] += static_cast<std::int32_t>(qp3[d]) * mx;
    out_neg[3] += static_cast<std::int32_t>(qn3[d]) * mn;
  }
}

std::vector<QuerySubbandHeadProfile>
build_subband_fallback_profiles(const TailQueryVectors &tq) {
  if (tq.layer_count == 0U || tq.query_heads == 0U || tq.kv_heads == 0U ||
      tq.head_dim == 0U || tq.window_tokens == 0U) {
    return {};
  }
  const std::size_t expected =
      static_cast<std::size_t>(tq.layer_count) * tq.window_tokens *
      tq.query_heads * tq.head_dim;
  if (tq.q_f32.size() < expected) {
    return {};
  }
  const U32 sb_width = std::max<U32>(1U, tq.head_dim / 8U);
  const float inv_sqrt_d = 1.0F / std::sqrt(static_cast<float>(tq.head_dim));
  const std::size_t total_kv =
      static_cast<std::size_t>(tq.layer_count) * tq.kv_heads;
  std::vector<QuerySubbandHeadProfile> profiles(total_kv);
  std::vector<U32> counts(total_kv, 0U);
  for (U32 l = 0U; l < tq.layer_count; ++l) {
    for (U32 w = 0U; w < tq.window_tokens; ++w) {
      for (U32 qh = 0U; qh < tq.query_heads; ++qh) {
        const U32 kvh = (qh * tq.kv_heads) / tq.query_heads;
        const std::size_t dst_idx = static_cast<std::size_t>(l) * tq.kv_heads + kvh;
        auto &prof = profiles[dst_idx];
        ++counts[dst_idx];
        const float *q =
            tq.q_f32.data() +
            ((static_cast<std::size_t>(l) * tq.window_tokens + w) *
                 tq.query_heads +
             qh) *
                tq.head_dim;
        for (U32 d = 0U; d < tq.head_dim; ++d) {
          const float v = q[d];
          if (!std::isfinite(v)) {
            continue;
          }
          const U32 sb = std::min<U32>(7U, d / sb_width);
          if (v >= 0.0F) {
            prof.q_pos[sb] += v;
          } else {
            prof.q_neg[sb] += v;
          }
        }
      }
    }
  }
  for (std::size_t i = 0; i < total_kv; ++i) {
    if (counts[i] > 0U) {
      const float scale = inv_sqrt_d / static_cast<float>(counts[i]);
      for (std::size_t sb = 0; sb < 8U; ++sb) {
        profiles[i].q_pos[sb] *= scale;
        profiles[i].q_neg[sb] *= scale;
      }
    }
  }
  return profiles;
}

} // namespace

ActKvLiteManager::ActKvLiteManager(KvAccelConfig config,
                                   U32 resolved_budget_tokens,
                                   U32 resolved_reserve_tokens, U32 page_tokens,
                                   ActKvManagerOptions options)
    : config_(std::move(config)), options_(options),
      page_tokens_(page_tokens ? page_tokens : kDefaultKvPageTokens),
      budget_tokens_(resolved_budget_tokens),
      reserve_tokens_(resolved_reserve_tokens) {
  if (!std::isfinite(config_.actkv_lrfu_decay) ||
      !(config_.actkv_lrfu_decay > 0.0F) || config_.actkv_lrfu_decay > 1.0F) {
    lambda_normal_ = 0.95F;
  } else {
    lambda_normal_ = config_.actkv_lrfu_decay;
  }
  // Action / tool-call spans receive 2x longer exponential half-life:
  // lambda_action^2 == lambda_normal -> H_action = 2 * H_normal.
  lambda_action_ = std::sqrt(lambda_normal_);

  if (options_.action_retention_weight < 1.0F ||
      !std::isfinite(options_.action_retention_weight)) {
    options_.action_retention_weight = 1.5F;
  }
  if (options_.confidence_window == 0U) {
    options_.confidence_window = 16U;
  }
  options_.min_budget_fraction =
      std::clamp(options_.min_budget_fraction, 0.1F, 1.0F);
  if (options_.high_confidence_threshold <= options_.low_confidence_threshold) {
    options_.low_confidence_threshold = 0.50F;
    options_.high_confidence_threshold = 0.95F;
  }

  max_budget_pages_ = pages_for(budget_tokens_, page_tokens_);
  reserve_pages_ = pages_for(reserve_tokens_, page_tokens_);
}

void ActKvLiteManager::reset() {
  step_ = 0;
  confidence_window_.clear();
  cold_pages_.clear();
  cached_full_page_summaries_.clear();
}

void ActKvLiteManager::observe_step_confidence(float top1_confidence) {
  if (!std::isfinite(top1_confidence)) {
    return;
  }
  const float clamped = std::clamp(top1_confidence, 0.0F, 1.0F);
  confidence_window_.push_back(clamped);
  while (confidence_window_.size() > options_.confidence_window) {
    confidence_window_.pop_front();
  }
}

void ActKvLiteManager::observe_step_entropy(float entropy_nats) {
  if (!std::isfinite(entropy_nats)) {
    return;
  }
  const float non_neg = std::max(0.0F, entropy_nats);
  // Map Shannon entropy H >= 0 into confidence in (0, 1]: H=0 -> 1.0,
  // higher entropy -> smoothly decreasing confidence.
  observe_step_confidence(std::exp(-non_neg));
}

float ActKvLiteManager::min_pooled_confidence() const noexcept {
  if (confidence_window_.empty()) {
    return 0.0F;
  }
  float min_val = 1.0F;
  for (float c : confidence_window_) {
    min_val = std::min(min_val, c);
  }
  return min_val;
}

U32 ActKvLiteManager::effective_budget_pages(
    U32 protected_floor_pages) const noexcept {
  const U32 base_floor =
      std::max<U32>(protected_floor_pages, config_.actkv_sink_pages + reserve_pages_);
  if (max_budget_pages_ == 0U) {
    return base_floor;
  }
  const U32 cap = std::max<U32>(max_budget_pages_, base_floor);
  if (!config_.actkv_adaptive_budget || confidence_window_.empty()) {
    return cap;
  }
  const U32 frac_floor = static_cast<U32>(
      std::ceil(static_cast<double>(max_budget_pages_) *
                static_cast<double>(options_.min_budget_fraction)));
  const U32 min_pages = std::clamp<U32>(std::max<U32>(base_floor, frac_floor),
                                        base_floor, cap);
  if (min_pages >= cap) {
    return cap;
  }

  const float c_min = min_pooled_confidence();
  const float span =
      options_.high_confidence_threshold - options_.low_confidence_threshold;
  const float certainty =
      std::clamp((c_min - options_.low_confidence_threshold) / span, 0.0F, 1.0F);
  // High certainty (sustained high min-pooled confidence) tightens budget
  // toward min_pages; any low-confidence step in the window expands to cap (B).
  const double scaled =
      static_cast<double>(min_pages) +
      (1.0 - static_cast<double>(certainty)) * static_cast<double>(cap - min_pages);
  const U32 rounded = static_cast<U32>(std::llround(scaled));
  return std::clamp<U32>(rounded, min_pages, cap);
}

void ActKvLiteManager::observe_page_scores(
    std::span<const float> page_recovery_scores, KvPagePool &pool) {
  ++step_;
  const auto metas = pool.active_page_meta();
  const U32 n_active = static_cast<U32>(metas.size());
  for (U32 i = 0; i < n_active; ++i) {
    const bool is_action = metas[i].action_span;
    const float decay = is_action ? lambda_action_ : lambda_normal_;
    const float weight = is_action ? options_.action_retention_weight : 1.0F;
    float raw = 0.0F;
    if (i < page_recovery_scores.size() &&
        std::isfinite(page_recovery_scores[i]) &&
        page_recovery_scores[i] > 0.0F) {
      raw = page_recovery_scores[i];
    }
    // Scale-invariant decaying peak: eliminates the 1/(1-lambda) (~20x)
    // seniority wall of unnormalized accumulation so newly arriving mid/late
    // context pages compete fairly on first observation while preserving
    // action-span retention weight and longer half-life decay.
    const float decayed = decay * metas[i].lrfu_score;
    const float observed = weight * raw;
    const float updated = std::max(decayed, observed);
    const U64 next_step =
        (observed > 0.0F && observed >= decayed) ? step_
                                                 : metas[i].last_access_step;
    pool.set_page_lrfu_score(i, updated, next_step);
  }
}

void ActKvLiteManager::mark_action_span_range(U32 start_rope_pos,
                                              U32 end_rope_pos,
                                              KvPagePool &pool,
                                              float initial_boost) {
  if (end_rope_pos <= start_rope_pos) {
    return;
  }
  const auto metas = pool.active_page_meta();
  for (U32 i = 0; i < metas.size(); ++i) {
    const U32 p_start = metas[i].original_rope_pos;
    const U32 p_len =
        metas[i].token_count ? metas[i].token_count : pool.page_tokens();
    const U32 p_end = p_start + p_len;
    if (p_end > start_rope_pos && p_start < end_rope_pos) {
      pool.set_page_action_span(i, true);
      if (initial_boost > 0.0F && std::isfinite(initial_boost)) {
        pool.set_page_lrfu_score(
            i, metas[i].lrfu_score +
                   initial_boost * options_.action_retention_weight,
            step_);
      }
    }
  }
}

void ActKvLiteManager::set_active_rope_scaling(RopeScalingMode mode,
                                               double effective_yarn_factor) {
  const double clamped =
      (std::isfinite(effective_yarn_factor) && effective_yarn_factor > 0.0)
          ? effective_yarn_factor
          : 1.0;
  const U64 next_hash = rope_scaling_tier_hash(mode, clamped);
  const bool changed = (next_hash != active_rope_tier_hash_);
  active_rope_mode_ = mode;
  active_rope_yarn_factor_ = clamped;
  active_rope_tier_hash_ = next_hash;
  if (changed) {
    // Drop any cold-page summaries from previous YaRN tiers so Post-RoPE KV
    // from different frequency tiers can never be recalled together.
    std::erase_if(cold_pages_, [&](const ColdKvPageSummary &s) {
      return summary_rope_tier_hash(s) != active_rope_tier_hash_;
    });
  }
}

U32 ActKvLiteManager::extra_pinned_pages(const KvPagePool &pool) const noexcept {
  if (pool.is_physical_decoupled()) {
    return 0U;
  }
  const auto metas = pool.active_page_meta();
  const U32 n_active = static_cast<U32>(metas.size());
  if (n_active == 0U) {
    return 0U;
  }
  const U32 pt = pool.page_tokens();
  const U32 active_tok = pool.active_kv_tokens();
  const U32 sink_end = std::min<U32>(config_.actkv_sink_pages, n_active);
  const U32 first_reserve_page =
      (reserve_tokens_ > 0U)
          ? (((active_tok > reserve_tokens_) ? (active_tok - reserve_tokens_)
                                             : 0U) /
             pt)
          : n_active;
  const U32 non_tail_end =
      ((active_tok % pt) != 0U && n_active > 0U)
          ? std::min<U32>(first_reserve_page, n_active - 1U)
          : std::min<U32>(first_reserve_page, n_active);
  if (non_tail_end <= sink_end) {
    return 0U;
  }
  U32 extra = 0U;
  for (U32 i = sink_end; i < non_tail_end; ++i) {
    if ((metas[i].flags & kv_page_flag::kSink) != 0U) {
      continue;
    }
    if (metas[i].pinned ||
        (metas[i].flags & kv_page_flag::kPinnedPrefix) != 0U) {
      ++extra;
    }
  }
  return extra;
}

U32 ActKvLiteManager::streaming_eviction_target_pages(
    const KvPagePool &pool, U32 next_chunk_tokens,
    U32 safety_margin_pages) const noexcept {
  const U32 active = pool.active_pages();
  const U32 budget = extra_pinned_pages(pool) + effective_budget_pages();
  const U32 chunk_pages = pages_for(next_chunk_tokens, pool.page_tokens());
  const U32 needed_free = chunk_pages + safety_margin_pages;
  const U32 cur_free = pool.free_pages();
  U32 target = budget;
  if (cur_free < needed_free) {
    const U32 deficit = needed_free - cur_free;
    const U32 phys_target = (active > deficit) ? (active - deficit) : 0U;
    target = (target > 0U) ? std::min<U32>(target, phys_target) : phys_target;
  }
  return target;
}

ActKvEvictionPlan
ActKvLiteManager::plan_eviction(const KvPagePool &pool,
                                KvEvictionBoundary boundary,
                                U32 target_max_active_pages) const {
  ActKvEvictionPlan plan;
  if (!is_safe_kv_eviction_boundary(boundary) ||
      !kv_accel_uses_actkv(config_.mode) ||
      (max_budget_pages_ == 0U && target_max_active_pages == 0U)) {
    return plan;
  }

  const auto metas = pool.active_page_meta();
  const U32 n_active = static_cast<U32>(metas.size());
  if (n_active == 0U) {
    return plan;
  }

  const U32 pt = pool.page_tokens();
  const U32 active_tok = pool.active_kv_tokens();
  std::vector<bool> is_protected(n_active, false);

  // 1. Protect initial Sink pages.
  const U32 sink_end = std::min<U32>(config_.actkv_sink_pages, n_active);
  for (U32 i = 0; i < sink_end; ++i) {
    is_protected[i] = true;
  }

  // 2. Protect pinned / Sink-flagged pages.
  for (U32 i = 0; i < n_active; ++i) {
    if (metas[i].pinned ||
        (metas[i].flags & (kv_page_flag::kSink | kv_page_flag::kPinnedPrefix)) != 0U) {
      is_protected[i] = true;
    }
  }

  // 3. Protect Reserve R tail window.
  if (reserve_tokens_ > 0U) {
    const U32 reserve_start_tok =
        (active_tok > reserve_tokens_) ? (active_tok - reserve_tokens_) : 0U;
    const U32 first_reserve_page = reserve_start_tok / pt;
    for (U32 i = first_reserve_page; i < n_active; ++i) {
      is_protected[i] = true;
    }
  }

  // 4. Protect partial tail page.
  if ((active_tok % pt) != 0U) {
    is_protected[n_active - 1U] = true;
  }

  U32 protected_count = 0U;
  std::vector<U32> candidates;
  candidates.reserve(n_active);
  for (U32 i = 0; i < n_active; ++i) {
    if (is_protected[i]) {
      ++protected_count;
    } else {
      candidates.push_back(i);
    }
  }

  const U32 pinned_extra = extra_pinned_pages(pool);
  const U32 unpinned_protected =
      (protected_count > pinned_extra) ? (protected_count - pinned_extra) : 0U;
  U32 eff_budget = pinned_extra + effective_budget_pages(unpinned_protected);
  if (target_max_active_pages > 0U) {
    eff_budget =
        std::max<U32>(protected_count, std::min<U32>(eff_budget, target_max_active_pages));
  }
  plan.effective_budget_pages = eff_budget;
  plan.protected_pages = protected_count;

  if (n_active <= eff_budget || candidates.empty()) {
    plan.should_evict = false;
    return plan;
  }

  const U32 keep_middle_quota =
      (eff_budget > protected_count) ? (eff_budget - protected_count) : 0U;
  if (candidates.size() <= keep_middle_quota) {
    plan.should_evict = false;
    return plan;
  }

  // Rank candidates descending by Action-Oriented LRFU score.
  auto priority_of = [&](U32 idx) noexcept -> double {
    const double base = static_cast<double>(metas[idx].lrfu_score);
    const double mult = metas[idx].action_span
                            ? static_cast<double>(options_.action_retention_weight)
                            : 1.0;
    return base * mult;
  };

  std::stable_sort(candidates.begin(), candidates.end(),
                   [&](U32 a, U32 b) {
                     const double pa = priority_of(a);
                     const double pb = priority_of(b);
                     if (std::abs(pa - pb) > 1e-9) {
                       return pa > pb;
                     }
                     if (metas[a].action_span != metas[b].action_span) {
                       return metas[a].action_span;
                     }
                     if (metas[a].last_access_step != metas[b].last_access_step) {
                       return metas[a].last_access_step > metas[b].last_access_step;
                     }
                     return metas[a].original_rope_pos > metas[b].original_rope_pos;
                   });

  plan.should_evict = true;
  plan.keep_logical_pages.reserve(protected_count + keep_middle_quota);
  for (U32 i = 0; i < n_active; ++i) {
    if (is_protected[i]) {
      plan.keep_logical_pages.push_back(i);
    }
  }
  for (U32 k = 0; k < keep_middle_quota; ++k) {
    plan.keep_logical_pages.push_back(candidates[k]);
  }
  plan.evict_logical_pages.reserve(candidates.size() - keep_middle_quota);
  for (std::size_t k = keep_middle_quota; k < candidates.size(); ++k) {
    plan.evict_logical_pages.push_back(candidates[k]);
  }
  std::sort(plan.keep_logical_pages.begin(), plan.keep_logical_pages.end());
  std::sort(plan.evict_logical_pages.begin(), plan.evict_logical_pages.end());
  return plan;
}

KvCompactionResult ActKvLiteManager::maybe_evict(KvPagePool &pool,
                                                 KvEvictionBoundary boundary,
                                                 U32 target_max_active_pages) {
  const ActKvEvictionPlan plan =
      plan_eviction(pool, boundary, target_max_active_pages);
  if (!plan.should_evict) {
    KvCompactionResult noop;
    noop.old_active_pages = pool.active_pages();
    noop.new_active_pages = noop.old_active_pages;
    noop.old_active_kv_tokens = pool.active_kv_tokens();
    noop.new_active_kv_tokens = noop.old_active_kv_tokens;
    noop.logical_rope_tokens = pool.logical_rope_tokens();
    return noop;
  }
  KvCompactionResult res = pool.compact_active_pages(
      plan.keep_logical_pages, config_.actkv_sink_pages, reserve_tokens_);
  total_evicted_pages_ += res.evicted_page_count;
  return res;
}

void ActKvLiteManager::register_cold_page(ColdKvPageSummary summary) {
  if (!summary.has_backing()) {
    return;
  }
  if (summary.nvme_handle.valid() && summary.nvme_handle.rope_tier_hash == 0ULL) {
    summary.nvme_handle.rope_tier_hash = rope_scaling_tier_hash(
        summary.rope_scaling_mode, summary.rope_yarn_factor);
  }
  if (summary_rope_tier_hash(summary) != active_rope_tier_hash_) {
    // Reject cold pages belonging to a different YaRN tier.
    return;
  }
  if (summary.token_count >= page_tokens_) {
    cache_full_page_summary(summary);
  }
  if (summary.nvme_handle.valid()) {
    std::erase_if(cold_pages_, [&](const ColdKvPageSummary &existing) {
      return existing.original_rope_pos != summary.original_rope_pos &&
             existing.nvme_handle.valid() &&
             existing.nvme_handle.slot_id == summary.nvme_handle.slot_id;
    });
  }
  for (auto &existing : cold_pages_) {
    if (existing.original_rope_pos == summary.original_rope_pos) {
      existing = std::move(summary);
      return;
    }
  }
  cold_pages_.push_back(std::move(summary));
}

bool ActKvLiteManager::transition_l1_to_l2(U32 original_rope_pos,
                                           NvmePageHandle handle) {
  if (!handle.valid()) {
    return false;
  }
  std::erase_if(cold_pages_, [&](const ColdKvPageSummary &existing) {
    return existing.original_rope_pos != original_rope_pos &&
           existing.nvme_handle.valid() &&
           existing.nvme_handle.slot_id == handle.slot_id;
  });
  const auto it = std::find_if(
      cold_pages_.begin(), cold_pages_.end(),
      [&](const ColdKvPageSummary &s) {
        return s.original_rope_pos == original_rope_pos;
      });
  if (it == cold_pages_.end()) {
    return false;
  }
  if (handle.rope_tier_hash == 0ULL) {
    handle.rope_tier_hash =
        rope_scaling_tier_hash(it->rope_scaling_mode, it->rope_yarn_factor);
  }
  it->is_l1_parked = false;
  it->l1_physical_slot = UINT32_MAX;
  it->nvme_handle = handle;
  return true;
}

bool ActKvLiteManager::remove_cold_page(U32 original_rope_pos) {
  const auto it = std::find_if(
      cold_pages_.begin(), cold_pages_.end(),
      [&](const ColdKvPageSummary &s) {
        return s.original_rope_pos == original_rope_pos;
      });
  if (it == cold_pages_.end()) {
    return false;
  }
  cold_pages_.erase(it);
  return true;
}

bool ActKvLiteManager::remove_cold_page_by_slot(U64 nvme_slot_id) {
  const auto it = std::find_if(
      cold_pages_.begin(), cold_pages_.end(),
      [&](const ColdKvPageSummary &s) {
        return s.nvme_handle.valid() && s.nvme_handle.slot_id == nvme_slot_id;
      });
  if (it == cold_pages_.end()) {
    return false;
  }
  cold_pages_.erase(it);
  return true;
}

void ActKvLiteManager::clear_cold_pages() { cold_pages_.clear(); }

void ActKvLiteManager::cache_full_page_summary(
    const ColdKvPageSummary &summary) {
  if (summary.token_count < page_tokens_) {
    return;
  }
  ColdKvPageSummary clean = summary;
  clean.is_l1_parked = false;
  clean.l1_physical_slot = UINT32_MAX;
  clean.nvme_handle.reset();

  const U64 target_tier = rope_scaling_tier_hash(clean.rope_scaling_mode,
                                                 clean.rope_yarn_factor);
  for (auto &existing : cached_full_page_summaries_) {
    if (existing.original_rope_pos == clean.original_rope_pos &&
        rope_scaling_tier_hash(existing.rope_scaling_mode,
                               existing.rope_yarn_factor) == target_tier) {
      if (clean.subband_minmax_f16.empty() &&
          !existing.subband_minmax_f16.empty()) {
        clean.subband_minmax_f16 = std::move(existing.subband_minmax_f16);
      }
      if (clean.perdim_scales.empty() && !existing.perdim_scales.empty()) {
        clean.perdim_head_dim = existing.perdim_head_dim;
        clean.perdim_scales = std::move(existing.perdim_scales);
        clean.perdim_kmin_i8 = std::move(existing.perdim_kmin_i8);
        clean.perdim_kmax_i8 = std::move(existing.perdim_kmax_i8);
      }
      existing = std::move(clean);
      return;
    }
  }
  if (cached_full_page_summaries_.size() >= kMaxCachedFullPageSummaries) {
    cached_full_page_summaries_.erase(cached_full_page_summaries_.begin());
  }
  cached_full_page_summaries_.push_back(std::move(clean));
}

const ColdKvPageSummary *ActKvLiteManager::find_cached_full_page_summary(
    U32 original_rope_pos, RopeScalingMode rope_mode,
    double rope_yarn_factor) const noexcept {
  const U64 target_tier = rope_scaling_tier_hash(rope_mode, rope_yarn_factor);
  for (const auto &s : cached_full_page_summaries_) {
    if (s.original_rope_pos == original_rope_pos &&
        rope_scaling_tier_hash(s.rope_scaling_mode, s.rope_yarn_factor) ==
            target_tier) {
      return &s;
    }
  }
  return nullptr;
}

void ActKvLiteManager::restore_evicted_summaries(
    std::span<const ColdKvPageSummary> summaries) {
  cold_pages_.clear();
  cached_full_page_summaries_.clear();
  for (const auto &s : summaries) {
    register_cold_page(s);
  }
}

float ActKvLiteManager::f16_bits_to_float(std::uint16_t bits) noexcept {
  const U32 sign = (static_cast<U32>(bits) & 0x8000U) << 16U;
  const U32 exp = (static_cast<U32>(bits) >> 10U) & 0x1FU;
  const U32 mant = static_cast<U32>(bits) & 0x03FFU;
  U32 f32_bits = 0U;
  if (exp == 0U) {
    if (mant == 0U) {
      f32_bits = sign;
    } else {
      // Normalize subnormal.
      U32 m = mant;
      int e = -14;
      while ((m & 0x0400U) == 0U) {
        m <<= 1U;
        --e;
      }
      m &= 0x03FFU;
      f32_bits = sign | (static_cast<U32>(e + 127) << 23U) | (m << 13U);
    }
  } else if (exp == 0x1FU) {
    f32_bits = sign | 0x7F800000U | (mant << 13U);
  } else {
    f32_bits = sign | ((exp + (127U - 15U)) << 23U) | (mant << 13U);
  }
  float out = 0.0F;
  std::memcpy(&out, &f32_bits, sizeof(out));
  return out;
}

std::uint16_t ActKvLiteManager::float_to_f16_bits(float value) noexcept {
  U32 bits = 0U;
  std::memcpy(&bits, &value, sizeof(bits));
  const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16U) & 0x8000U);
  const int exp = static_cast<int>((bits >> 23U) & 0xFFU) - 127;
  const U32 mant = bits & 0x007FFFFFU;
  if (exp == 128) {
    // Inf or NaN.
    const std::uint16_t nan_mant =
        mant != 0U ? static_cast<std::uint16_t>(std::max<U32>(1U, mant >> 13U))
                   : std::uint16_t{0U};
    return static_cast<std::uint16_t>(sign | 0x7C00U | nan_mant);
  }
  if (exp > 15) {
    return static_cast<std::uint16_t>(sign | 0x7BFFU); // Clamp to max finite half
  }
  if (exp < -24) {
    return sign;
  }
  if (exp < -14) {
    const U32 shift = static_cast<U32>(-14 - exp);
    const U32 sub = (0x00800000U | mant) >> (shift + 13U);
    return static_cast<std::uint16_t>(sign | static_cast<std::uint16_t>(sub));
  }
  const std::uint16_t h_exp = static_cast<std::uint16_t>((exp + 15) << 10U);
  const std::uint16_t h_mant = static_cast<std::uint16_t>((mant + 0x1000U) >> 13U);
  if (h_mant >= 0x0400U) {
    if (exp + 16 >= 31) {
      return static_cast<std::uint16_t>(sign | 0x7BFFU);
    }
    return static_cast<std::uint16_t>(sign | ((exp + 16) << 10U));
  }
  return static_cast<std::uint16_t>(sign | h_exp | h_mant);
}

std::vector<QuerySubbandHeadProfile>
ActKvLiteManager::build_query_subband_profiles(
    std::span<const float> query_vectors, U32 head_count, U32 head_dim) {
  std::vector<QuerySubbandHeadProfile> profiles(head_count);
  if (head_count == 0U || head_dim == 0U ||
      query_vectors.size() < static_cast<std::size_t>(head_count) * head_dim) {
    return profiles;
  }
  const U32 subband_width = std::max<U32>(1U, head_dim / 8U);
  for (U32 h = 0; h < head_count; ++h) {
    const float *q = query_vectors.data() + static_cast<std::size_t>(h) * head_dim;
    auto &prof = profiles[h];
    for (U32 d = 0; d < head_dim; ++d) {
      const U32 sb = std::min<U32>(7U, d / subband_width);
      const float v = q[d];
      if (!std::isfinite(v)) {
        continue;
      }
      if (v >= 0.0F) {
        prof.q_pos[sb] += v;
      } else {
        prof.q_neg[sb] += v;
      }
    }
  }
  return profiles;
}

std::vector<ColdRecallCandidate> ActKvLiteManager::screen_cold_pages(
    std::span<const QuerySubbandHeadProfile> query_profiles,
    U32 current_logical_rope_tokens, const KvPagePool *active_pool,
    U32 max_pages) const {
  std::vector<ColdRecallCandidate> results;
  if (cold_pages_.empty()) {
    return results;
  }
  const U32 cfg_cap = config_.kvmem_recall_top_pages;
  const U32 cap =
      (max_pages > 0U && cfg_cap > 0U)
          ? std::min<U32>(cfg_cap, max_pages)
          : (max_pages > 0U ? max_pages : cfg_cap);
  if (cap == 0U) {
    return results;
  }

  std::unordered_set<U32> active_rope_starts;
  if (active_pool != nullptr) {
    const auto active_metas = active_pool->active_page_meta();
    active_rope_starts.reserve(active_metas.size());
    for (const auto &m : active_metas) {
      active_rope_starts.insert(m.original_rope_pos);
    }
  }

  results.reserve(cold_pages_.size());
  for (std::size_t idx = 0; idx < cold_pages_.size(); ++idx) {
    const auto &cold = cold_pages_[idx];
    if (!cold.has_backing()) {
      continue;
    }
    const U64 cold_tier_hash = summary_rope_tier_hash(cold);
    if (cold_tier_hash != active_rope_tier_hash_) {
      continue;
    }
    if (active_rope_starts.contains(cold.original_rope_pos)) {
      continue;
    }

    float semantic_score = 0.0F;
    const std::size_t summary_heads = cold.subband_minmax_f16.size() / 16U;
    if (!query_profiles.empty() && summary_heads > 0U) {
      std::size_t head_offset = 0U;
      if (cold.layer_count > 1U && cold.kv_heads > 0U &&
          query_profiles.size() == cold.kv_heads &&
          summary_heads == static_cast<std::size_t>(cold.layer_count) * cold.kv_heads) {
        // Align single-layer tail query profiles to the matching last layer.
        head_offset = static_cast<std::size_t>(cold.layer_count - 1U) * cold.kv_heads;
      }
      const std::size_t n_eval = std::min<std::size_t>(
          query_profiles.size(), summary_heads - head_offset);
      double acc = 0.0;
      for (std::size_t h = 0; h < n_eval; ++h) {
        const std::uint16_t *mins =
            cold.subband_minmax_f16.data() + (head_offset + h) * 16U;
        const std::uint16_t *maxs = mins + 8U;
        const auto &qp = query_profiles[h];
        double head_ub = 0.0;
        for (std::size_t sb = 0; sb < 8U; ++sb) {
          const float kmin = f16_bits_to_float(mins[sb]);
          const float kmax = f16_bits_to_float(maxs[sb]);
          if (std::isfinite(kmin) && std::isfinite(kmax)) {
            head_ub += static_cast<double>(qp.q_pos[sb]) * static_cast<double>(kmax) +
                       static_cast<double>(qp.q_neg[sb]) * static_cast<double>(kmin);
          }
        }
        acc += head_ub;
      }
      semantic_score = static_cast<float>(acc / static_cast<double>(n_eval));
    }

    // Distance-normalized positional prior in (0, 1] + Action-Oriented LRFU prior.
    const double dist =
        (current_logical_rope_tokens > cold.original_rope_pos)
            ? static_cast<double>(current_logical_rope_tokens -
                                  cold.original_rope_pos)
            : 0.0;
    const float pos_prior = static_cast<float>(
        1.0 / (1.0 + dist / static_cast<double>(std::max<U32>(1U, page_tokens_) * 64U)));
    const float action_bonus =
        cold.action_span ? (0.15F * options_.action_retention_weight) : 0.0F;
    const float lrfu_prior =
        std::isfinite(cold.last_lrfu_score) ? std::max(0.0F, cold.last_lrfu_score) * 0.25F : 0.0F;

    const float total_score = semantic_score + lrfu_prior + action_bonus + 0.05F * pos_prior;
    results.push_back(ColdRecallCandidate{
        .cold_index = idx,
        .original_rope_pos = cold.original_rope_pos,
        .token_count = cold.token_count ? cold.token_count : page_tokens_,
        .screen_score = total_score,
        .action_span = cold.action_span,
        .is_l1_parked = cold.is_l1_parked,
        .l1_physical_slot = cold.l1_physical_slot,
        .nvme_handle = cold.nvme_handle,
    });
  }

  std::stable_sort(results.begin(), results.end(),
                   [](const ColdRecallCandidate &a, const ColdRecallCandidate &b) {
                     if (std::abs(a.screen_score - b.screen_score) > 1e-6F) {
                       return a.screen_score > b.screen_score;
                     }
                     if (a.action_span != b.action_span) {
                       return a.action_span;
                     }
                     return a.original_rope_pos > b.original_rope_pos;
                   });
  if (results.size() > cap) {
    results.resize(cap);
  }
  return results;
}

std::vector<ColdRecallCandidate>
ActKvLiteManager::screen_cold_pages_by_logical_scores(
    std::span<const float> logical_page_scores, U32 current_logical_rope_tokens,
    const KvPagePool *active_pool, U32 max_pages) const {
  std::vector<ColdRecallCandidate> results;
  if (cold_pages_.empty()) {
    return results;
  }
  const U32 cfg_cap = config_.kvmem_recall_top_pages;
  const U32 cap =
      (max_pages > 0U && cfg_cap > 0U)
          ? std::min<U32>(cfg_cap, max_pages)
          : (max_pages > 0U ? max_pages : cfg_cap);
  if (cap == 0U) {
    return results;
  }

  std::unordered_set<U32> active_rope_starts;
  if (active_pool != nullptr) {
    const auto active_metas = active_pool->active_page_meta();
    active_rope_starts.reserve(active_metas.size());
    for (const auto &m : active_metas) {
      active_rope_starts.insert(m.original_rope_pos);
    }
  }

  const U32 pt = std::max<U32>(1U, page_tokens_);
  results.reserve(cold_pages_.size());
  for (std::size_t idx = 0; idx < cold_pages_.size(); ++idx) {
    const auto &cold = cold_pages_[idx];
    if (!cold.has_backing()) {
      continue;
    }
    const U64 cold_tier_hash = summary_rope_tier_hash(cold);
    if (cold_tier_hash != active_rope_tier_hash_) {
      continue;
    }
    if (active_rope_starts.contains(cold.original_rope_pos)) {
      continue;
    }

    const U32 lp = cold.original_rope_pos / pt;
    float semantic_score = 0.0F;
    if (lp < logical_page_scores.size() &&
        std::isfinite(logical_page_scores[lp])) {
      semantic_score = std::max(0.0F, logical_page_scores[lp]);
    }

    const double dist =
        (current_logical_rope_tokens > cold.original_rope_pos)
            ? static_cast<double>(current_logical_rope_tokens -
                                  cold.original_rope_pos)
            : 0.0;
    const float pos_prior = static_cast<float>(
        1.0 / (1.0 + dist / static_cast<double>(pt * 64U)));
    const float action_bonus =
        cold.action_span ? (0.15F * options_.action_retention_weight) : 0.0F;
    const float lrfu_prior =
        std::isfinite(cold.last_lrfu_score)
            ? std::max(0.0F, cold.last_lrfu_score) * 0.25F
            : 0.0F;

    const float total_score =
        semantic_score + lrfu_prior + action_bonus + 0.05F * pos_prior;
    results.push_back(ColdRecallCandidate{
        .cold_index = idx,
        .original_rope_pos = cold.original_rope_pos,
        .token_count = cold.token_count ? cold.token_count : page_tokens_,
        .screen_score = total_score,
        .action_span = cold.action_span,
        .is_l1_parked = cold.is_l1_parked,
        .l1_physical_slot = cold.l1_physical_slot,
        .nvme_handle = cold.nvme_handle,
    });
  }

  std::stable_sort(results.begin(), results.end(),
                   [](const ColdRecallCandidate &a,
                      const ColdRecallCandidate &b) {
                     if (std::abs(a.screen_score - b.screen_score) > 1e-6F) {
                       return a.screen_score > b.screen_score;
                     }
                     if (a.action_span != b.action_span) {
                       return a.action_span;
                     }
                     return a.original_rope_pos > b.original_rope_pos;
                   });
  if (results.size() > cap) {
    results.resize(cap);
  }
  return results;
}

void ActKvLiteManager::populate_perdim_key_summary_f32(
    ColdKvPageSummary &dst, std::span<const float> keys_f32, U32 layer_count,
    U32 kv_heads, U32 head_dim, U32 valid_tokens) {
  dst.perdim_head_dim = 0U;
  dst.perdim_scales.clear();
  dst.perdim_kmin_i8.clear();
  dst.perdim_kmax_i8.clear();
  if (layer_count == 0U || kv_heads == 0U || head_dim == 0U ||
      valid_tokens == 0U) {
    return;
  }
  const std::size_t total_heads = static_cast<std::size_t>(layer_count) * kv_heads;
  const std::size_t needed =
      static_cast<std::size_t>(layer_count) * valid_tokens * kv_heads * head_dim;
  if (keys_f32.size() < needed) {
    return;
  }

  dst.layer_count = layer_count;
  dst.kv_heads = kv_heads;
  dst.perdim_head_dim = head_dim;
  dst.perdim_scales.assign(total_heads, 0.0F);
  dst.perdim_kmin_i8.assign(total_heads * head_dim, 0);
  dst.perdim_kmax_i8.assign(total_heads * head_dim, 0);

  std::vector<float> kmin(head_dim);
  std::vector<float> kmax(head_dim);
  for (U32 l = 0U; l < layer_count; ++l) {
    for (U32 h = 0U; h < kv_heads; ++h) {
      std::fill(kmin.begin(), kmin.end(), std::numeric_limits<float>::infinity());
      std::fill(kmax.begin(), kmax.end(), -std::numeric_limits<float>::infinity());
      bool any_finite = false;
      for (U32 t = 0U; t < valid_tokens; ++t) {
        const float *row =
            keys_f32.data() +
            ((static_cast<std::size_t>(l) * valid_tokens + t) * kv_heads + h) *
                head_dim;
        for (U32 d = 0U; d < head_dim; ++d) {
          const float v = row[d];
          if (!std::isfinite(v)) {
            continue;
          }
          any_finite = true;
          if (v < kmin[d]) {
            kmin[d] = v;
          }
          if (v > kmax[d]) {
            kmax[d] = v;
          }
        }
      }
      if (!any_finite) {
        continue;
      }
      float abs_max = 0.0F;
      for (U32 d = 0U; d < head_dim; ++d) {
        if (kmin[d] <= kmax[d]) {
          abs_max = std::max(abs_max, std::max(std::abs(kmin[d]), std::abs(kmax[d])));
        }
      }
      if (!(abs_max > 1e-12F)) {
        continue;
      }
      const std::size_t head_idx = static_cast<std::size_t>(l) * kv_heads + h;
      const float scale = abs_max / 127.0F;
      const float inv_scale = 127.0F / abs_max;
      dst.perdim_scales[head_idx] = scale;
      std::int8_t *dst_min = dst.perdim_kmin_i8.data() + head_idx * head_dim;
      std::int8_t *dst_max = dst.perdim_kmax_i8.data() + head_idx * head_dim;
      for (U32 d = 0U; d < head_dim; ++d) {
        if (kmin[d] > kmax[d]) {
          dst_min[d] = 0;
          dst_max[d] = 0;
          continue;
        }
        const int qlo =
            std::clamp(static_cast<int>(std::floor(kmin[d] * inv_scale)), -127, 127);
        const int qhi =
            std::clamp(static_cast<int>(std::ceil(kmax[d] * inv_scale)), -127, 127);
        dst_min[d] = static_cast<std::int8_t>(qlo);
        dst_max[d] = static_cast<std::int8_t>(qhi);
      }
    }
  }
}

std::vector<ColdRecallCandidate> ActKvLiteManager::screen_cold_pages(
    const TailQueryVectors &tail_queries, U32 current_logical_rope_tokens,
    const KvPagePool *active_pool, U32 max_pages) const {
  std::vector<ColdRecallCandidate> results;
  if (cold_pages_.empty()) {
    return results;
  }
  const U32 cfg_cap = config_.kvmem_recall_top_pages;
  const U32 cap =
      (max_pages > 0U && cfg_cap > 0U)
          ? std::min<U32>(cfg_cap, max_pages)
          : (max_pages > 0U ? max_pages : cfg_cap);
  if (cap == 0U) {
    return results;
  }

  const U32 L_q = tail_queries.layer_count;
  const U32 H_q = tail_queries.query_heads;
  const U32 H_kv = tail_queries.kv_heads;
  const U32 D = tail_queries.head_dim;
  const U32 W = tail_queries.window_tokens;
  const bool valid_tq =
      (L_q > 0U && H_q > 0U && H_kv > 0U && D > 0U && W > 0U &&
       tail_queries.q_f32.size() >=
           static_cast<std::size_t>(L_q) * W * H_q * D);
  if (!valid_tq) {
    return screen_cold_pages(std::span<const QuerySubbandHeadProfile>{},
                             current_logical_rope_tokens, active_pool,
                             max_pages);
  }

  std::unordered_set<U32> active_rope_starts;
  if (active_pool != nullptr) {
    const auto active_metas = active_pool->active_page_meta();
    active_rope_starts.reserve(active_metas.size());
    for (const auto &m : active_metas) {
      active_rope_starts.insert(m.original_rope_pos);
    }
  }

  std::vector<std::size_t> perdim_indices;
  std::vector<std::size_t> fallback_only_indices;
  perdim_indices.reserve(cold_pages_.size());
  for (std::size_t idx = 0; idx < cold_pages_.size(); ++idx) {
    const auto &cold = cold_pages_[idx];
    if (!cold.has_backing()) {
      continue;
    }
    const U64 cold_tier_hash = summary_rope_tier_hash(cold);
    if (cold_tier_hash != active_rope_tier_hash_) {
      continue;
    }
    if (active_rope_starts.contains(cold.original_rope_pos)) {
      continue;
    }

    const bool layers_match =
        (cold.layer_count == L_q) || (L_q == 1U && cold.layer_count >= 1U);
    const std::size_t expected_heads =
        static_cast<std::size_t>(cold.layer_count) * cold.kv_heads;
    const std::size_t expected_elems = expected_heads * D;
    const bool has_perdim =
        layers_match && cold.kv_heads == H_kv && cold.perdim_head_dim == D &&
        expected_heads > 0U && cold.perdim_scales.size() == expected_heads &&
        cold.perdim_kmin_i8.size() == expected_elems &&
        cold.perdim_kmax_i8.size() == expected_elems;
    if (has_perdim) {
      perdim_indices.push_back(idx);
    } else {
      fallback_only_indices.push_back(idx);
    }
  }

  if (perdim_indices.empty()) {
    const auto fallback_profiles = build_subband_fallback_profiles(tail_queries);
    return screen_cold_pages(fallback_profiles, current_logical_rope_tokens,
                             active_pool, max_pages);
  }

  const std::size_t N = perdim_indices.size();
  const float inv_sqrt_d = 1.0F / std::sqrt(static_cast<float>(D));
  const float tau = (N >= 16U) ? 2.0F : ((N >= 6U) ? 1.0F : 0.0F);

  // Map each kv_head to the query heads that attend to it (standard GQA repeat).
  std::vector<std::vector<U32>> kvh_to_qhs(H_kv);
  for (U32 qh = 0U; qh < H_q; ++qh) {
    const U32 kvh = (qh * H_kv) / H_q;
    kvh_to_qhs[kvh].push_back(qh);
  }

  const std::size_t total_kv_tasks = static_cast<std::size_t>(L_q) * H_kv;
  const std::size_t hw_threads =
      std::max<std::size_t>(1U, static_cast<std::size_t>(std::thread::hardware_concurrency()));
  const std::size_t num_workers =
      (N >= 256U && total_kv_tasks > 1U && hw_threads > 1U)
          ? std::min<std::size_t>({hw_threads, total_kv_tasks, 24U})
          : 1U;

  std::vector<std::vector<float>> worker_token_scores(num_workers);
  for (auto &buf : worker_token_scores) {
    buf.assign(static_cast<std::size_t>(W) * N, 0.0F);
  }

  struct PageHeadView {
    const std::int8_t *kmin = nullptr;
    const std::int8_t *kmax = nullptr;
    float scale = 0.0F;
  };

  std::atomic<std::size_t> next_task{0U};

  auto run_worker = [&](std::size_t tid) {
    std::size_t max_q_per_kvh = 1U;
    for (const auto &v : kvh_to_qhs) {
      max_q_per_kvh = std::max(max_q_per_kvh, v.size());
    }
    const std::size_t max_m = static_cast<std::size_t>(W) * max_q_per_kvh;
    // Size query tile so standard Qwen3.8 (32 tokens x 6 GQA heads = 192)
    // completes in a SINGLE pass over all cold pages at <=512K (only 2 passes
    // at 1M), cutting scattered cold-page TLB/L2 misses by 6x while keeping
    // per-worker scratch <= ~6 MiB.
    const std::size_t query_tile =
        std::min<std::size_t>(max_m, (N > 8192U) ? 96U : 192U);
    constexpr std::size_t kPageTile = 64U;

    std::vector<std::int8_t> qp_buf(max_m * D);
    std::vector<std::int8_t> qn_buf(max_m * D);
    std::vector<float> sq_pos(max_m);
    std::vector<float> sq_neg(max_m);
    std::vector<U32> query_w(max_m);
    std::vector<PageHeadView> page_views(N);
    std::vector<float> ub_tile(query_tile * N);
    std::vector<float> ub_block(query_tile * kPageTile);
    float *local_token_scores = worker_token_scores[tid].data();

    for (;;) {
      const std::size_t task = next_task.fetch_add(1U, std::memory_order_relaxed);
      if (task >= total_kv_tasks) {
        break;
      }
      const U32 l = static_cast<U32>(task / H_kv);
      const U32 kvh = static_cast<U32>(task % H_kv);
      const auto &qhs = kvh_to_qhs[kvh];
      if (qhs.empty()) {
        continue;
      }

      // Quantize active queries for this (l, kvh) into non-negative int8 [0, 127].
      std::size_t m_active = 0U;
      for (U32 w = 0U; w < W; ++w) {
        const std::size_t lw_base =
            (static_cast<std::size_t>(l) * W + w) * H_q;
        for (const U32 qh : qhs) {
          const float *q = tail_queries.q_f32.data() + (lw_base + qh) * D;
          float max_pos = 0.0F;
          float max_neg = 0.0F;
          for (U32 d = 0U; d < D; ++d) {
            const float v = q[d];
            if (!std::isfinite(v)) {
              continue;
            }
            if (v > max_pos) {
              max_pos = v;
            } else if (-v > max_neg) {
              max_neg = -v;
            }
          }
          if (!(max_pos > 1e-12F) && !(max_neg > 1e-12F)) {
            continue;
          }
          const float sp = (max_pos > 1e-12F) ? (max_pos / 127.0F) : 0.0F;
          const float sn = (max_neg > 1e-12F) ? (max_neg / 127.0F) : 0.0F;
          const float inv_sp = (sp > 0.0F) ? (127.0F / max_pos) : 0.0F;
          const float inv_sn = (sn > 0.0F) ? (127.0F / max_neg) : 0.0F;
          std::int8_t *dst_qp = qp_buf.data() + m_active * D;
          std::int8_t *dst_qn = qn_buf.data() + m_active * D;
          for (U32 d = 0U; d < D; ++d) {
            const float v = q[d];
            if (!std::isfinite(v) || v == 0.0F) {
              dst_qp[d] = 0;
              dst_qn[d] = 0;
            } else if (v > 0.0F) {
              const int qv = std::clamp(
                  static_cast<int>(std::lround(v * inv_sp)), 0, 127);
              dst_qp[d] = static_cast<std::int8_t>(qv);
              dst_qn[d] = 0;
            } else {
              const int qv = std::clamp(
                  static_cast<int>(std::lround((-v) * inv_sn)), 0, 127);
              dst_qp[d] = 0;
              dst_qn[d] = static_cast<std::int8_t>(qv);
            }
          }
          sq_pos[m_active] = sp;
          sq_neg[m_active] = sn;
          query_w[m_active] = w;
          ++m_active;
        }
      }
      if (m_active == 0U) {
        continue;
      }

      // Gather page pointers & scales once for this (l, kvh).
      for (std::size_t p = 0U; p < N; ++p) {
        const auto &cold = cold_pages_[perdim_indices[p]];
        const U32 cold_layer =
            (L_q == 1U && cold.layer_count > 1U) ? (cold.layer_count - 1U) : l;
        const std::size_t head_idx =
            static_cast<std::size_t>(cold_layer) * H_kv + kvh;
        const float sc = cold.perdim_scales[head_idx];
        page_views[p] = PageHeadView{
            .kmin = cold.perdim_kmin_i8.data() + head_idx * D,
            .kmax = cold.perdim_kmax_i8.data() + head_idx * D,
            .scale = (std::isfinite(sc) && sc > 0.0F) ? sc : 0.0F,
        };
      }

      // Process queries in single-pass L1/L2-friendly tiles and pages in 64-page
      // strips so writes stay contiguous in `ub_block` before sequential scatter
      // to `ub_tile[lm * N + p_base]`, avoiding strided cache-set thrashing.
      for (std::size_t m_base = 0U; m_base < m_active; m_base += query_tile) {
        const std::size_t m_cnt = std::min<std::size_t>(query_tile, m_active - m_base);

        for (std::size_t p_base = 0U; p_base < N; p_base += kPageTile) {
          const std::size_t p_cnt = std::min<std::size_t>(kPageTile, N - p_base);
          for (std::size_t lp = 0U; lp < p_cnt; ++lp) {
            const auto &pv = page_views[p_base + lp];
            if (!(pv.scale > 0.0F)) {
              for (std::size_t lm = 0U; lm < m_cnt; ++lm) {
                ub_block[lm * kPageTile + lp] = 0.0F;
              }
              continue;
            }
            const float k_factor = pv.scale * inv_sqrt_d;
            std::size_t lm = 0U;
            for (; lm + 4U <= m_cnt; lm += 4U) {
              const std::size_t m0 = m_base + lm;
              std::int32_t dp[4];
              std::int32_t dn[4];
              dot4_i8_pair(qp_buf.data() + m0 * D, qn_buf.data() + m0 * D,
                           qp_buf.data() + (m0 + 1U) * D,
                           qn_buf.data() + (m0 + 1U) * D,
                           qp_buf.data() + (m0 + 2U) * D,
                           qn_buf.data() + (m0 + 2U) * D,
                           qp_buf.data() + (m0 + 3U) * D,
                           qn_buf.data() + (m0 + 3U) * D, pv.kmax, pv.kmin, D,
                           dp, dn);
              ub_block[lm * kPageTile + lp] =
                  (static_cast<float>(dp[0]) * sq_pos[m0] -
                   static_cast<float>(dn[0]) * sq_neg[m0]) *
                  k_factor;
              ub_block[(lm + 1U) * kPageTile + lp] =
                  (static_cast<float>(dp[1]) * sq_pos[m0 + 1U] -
                   static_cast<float>(dn[1]) * sq_neg[m0 + 1U]) *
                  k_factor;
              ub_block[(lm + 2U) * kPageTile + lp] =
                  (static_cast<float>(dp[2]) * sq_pos[m0 + 2U] -
                   static_cast<float>(dn[2]) * sq_neg[m0 + 2U]) *
                  k_factor;
              ub_block[(lm + 3U) * kPageTile + lp] =
                  (static_cast<float>(dp[3]) * sq_pos[m0 + 3U] -
                   static_cast<float>(dn[3]) * sq_neg[m0 + 3U]) *
                  k_factor;
            }
            for (; lm < m_cnt; ++lm) {
              const std::size_t m = m_base + lm;
              std::int32_t dp = 0;
              std::int32_t dn = 0;
              dot1_i8_pair(qp_buf.data() + m * D, qn_buf.data() + m * D,
                           pv.kmax, pv.kmin, D, dp, dn);
              ub_block[lm * kPageTile + lp] =
                  (static_cast<float>(dp) * sq_pos[m] -
                   static_cast<float>(dn) * sq_neg[m]) *
                  k_factor;
            }
          }
          for (std::size_t lm = 0U; lm < m_cnt; ++lm) {
            std::memcpy(ub_tile.data() + lm * N + p_base,
                        ub_block.data() + lm * kPageTile,
                        p_cnt * sizeof(float));
          }
        }

        // Z-score each (l, qh, w) across all N candidate cold pages and
        // accumulate squared positive excess above tau.
        for (std::size_t lm = 0U; lm < m_cnt; ++lm) {
          const float *ubs = ub_tile.data() + lm * N;
          const U32 w = query_w[m_base + lm];
          float *w_acc = local_token_scores + static_cast<std::size_t>(w) * N;
          if (N == 1U) {
            if (std::isfinite(ubs[0]) && ubs[0] > 0.0F) {
              w_acc[0] += ubs[0];
            }
            continue;
          }
          double sum = 0.0;
          for (std::size_t p = 0U; p < N; ++p) {
            sum += static_cast<double>(ubs[p]);
          }
          const double mean = sum / static_cast<double>(N);
          double var_sum = 0.0;
          for (std::size_t p = 0U; p < N; ++p) {
            const double diff = static_cast<double>(ubs[p]) - mean;
            var_sum += diff * diff;
          }
          const double std_dev = std::sqrt(var_sum / static_cast<double>(N));
          if (!(std_dev > 1e-6)) {
            continue;
          }
          const float mean_f = static_cast<float>(mean);
          const float inv_std = static_cast<float>(1.0 / std_dev);
          for (std::size_t p = 0U; p < N; ++p) {
            const float z = (ubs[p] - mean_f) * inv_std;
            if (z > tau) {
              const float ex = std::min(z - tau, 12.0F);
              w_acc[p] += ex * ex;
            }
          }
        }
      }
    }
  };

  if (num_workers == 1U) {
    run_worker(0U);
  } else {
    std::vector<std::thread> threads;
    threads.reserve(num_workers - 1U);
    {
      ThreadJoinGuard join_guard{threads};
      for (std::size_t tid = 1U; tid < num_workers; ++tid) {
        threads.emplace_back(run_worker, tid);
      }
      run_worker(0U);
    }
    // Deterministic reduction into worker_token_scores[0].
    auto &dst_scores = worker_token_scores[0];
    for (std::size_t tid = 1U; tid < num_workers; ++tid) {
      const auto &src_scores = worker_token_scores[tid];
      for (std::size_t i = 0U; i < dst_scores.size(); ++i) {
        dst_scores[i] += src_scores[i];
      }
    }
  }

  // Peak-ratio-weighted max_w aggregation across tail tokens so multi-needle
  // queries surface each needle's top page without one strong needle's
  // neighbors crowding out other needles.
  const auto &token_scores = worker_token_scores[0];
  std::vector<float> page_semantic_score(N, 0.0F);
  if (N == 1U) {
    float best = 0.0F;
    const float norm_heads = 1.0F / static_cast<float>(std::max<U32>(1U, L_q * H_q));
    for (U32 w = 0U; w < W; ++w) {
      best = std::max(best, token_scores[w] * norm_heads);
    }
    page_semantic_score[0] = best;
  } else {
    for (U32 w = 0U; w < W; ++w) {
      const float *row = token_scores.data() + static_cast<std::size_t>(w) * N;
      float max_w = 0.0F;
      double sum_w = 0.0;
      for (std::size_t p = 0U; p < N; ++p) {
        const float v = row[p];
        if (v > max_w) {
          max_w = v;
        }
        sum_w += static_cast<double>(v);
      }
      if (!(max_w > 1e-6F)) {
        continue;
      }
      const float mean_w = static_cast<float>(sum_w / static_cast<double>(N));
      // Scale-aware Gaussian background floor (~E[max(0, Z-2)^2] per head)
      // prevents a single faint blip on a boilerplate token at large N (e.g.
      // 8,000 pages) from producing a huge artificial max_w / mean_w ratio.
      const float baseline_floor = std::max(
          1e-4F, 0.005F * static_cast<float>(std::max<U32>(1U, L_q * H_q)));
      const float ratio_w = max_w / std::max(mean_w, baseline_floor);
      const float mag_gate = max_w / (max_w + std::max(1.0F, baseline_floor));
      const float token_weight =
          mag_gate * std::log1p(std::max(0.0F, ratio_w - 1.0F));
      if (!(token_weight > 0.0F)) {
        continue;
      }
      const float inv_max_w = 1.0F / max_w;
      for (std::size_t p = 0U; p < N; ++p) {
        const float weighted = (row[p] * inv_max_w) * token_weight;
        if (weighted > page_semantic_score[p]) {
          page_semantic_score[p] = weighted;
        }
      }
    }
  }

  auto make_prior = [&](const ColdKvPageSummary &cold) noexcept -> float {
    const double dist =
        (current_logical_rope_tokens > cold.original_rope_pos)
            ? static_cast<double>(current_logical_rope_tokens -
                                  cold.original_rope_pos)
            : 0.0;
    const float pos_prior = static_cast<float>(
        1.0 / (1.0 + dist / static_cast<double>(std::max<U32>(1U, page_tokens_) * 64U)));
    const float action_bonus =
        cold.action_span ? (0.08F * options_.action_retention_weight) : 0.0F;
    const float lrfu_raw =
        std::isfinite(cold.last_lrfu_score) ? std::max(0.0F, cold.last_lrfu_score) : 0.0F;
    const float lrfu_prior = 0.10F * std::min(1.0F, lrfu_raw);
    return lrfu_prior + action_bonus + 0.02F * pos_prior;
  };

  results.reserve(N + fallback_only_indices.size());
  for (std::size_t p = 0U; p < N; ++p) {
    const std::size_t idx = perdim_indices[p];
    const auto &cold = cold_pages_[idx];
    const float total_score = page_semantic_score[p] + make_prior(cold);
    results.push_back(ColdRecallCandidate{
        .cold_index = idx,
        .original_rope_pos = cold.original_rope_pos,
        .token_count = cold.token_count ? cold.token_count : page_tokens_,
        .screen_score = total_score,
        .action_span = cold.action_span,
        .is_l1_parked = cold.is_l1_parked,
        .l1_physical_slot = cold.l1_physical_slot,
        .nvme_handle = cold.nvme_handle,
    });
  }
  for (const std::size_t idx : fallback_only_indices) {
    const auto &cold = cold_pages_[idx];
    results.push_back(ColdRecallCandidate{
        .cold_index = idx,
        .original_rope_pos = cold.original_rope_pos,
        .token_count = cold.token_count ? cold.token_count : page_tokens_,
        .screen_score = make_prior(cold),
        .action_span = cold.action_span,
        .is_l1_parked = cold.is_l1_parked,
        .l1_physical_slot = cold.l1_physical_slot,
        .nvme_handle = cold.nvme_handle,
    });
  }

  std::stable_sort(results.begin(), results.end(),
                   [](const ColdRecallCandidate &a, const ColdRecallCandidate &b) {
                     if (std::abs(a.screen_score - b.screen_score) > 1e-6F) {
                       return a.screen_score > b.screen_score;
                     }
                     if (a.action_span != b.action_span) {
                       return a.action_span;
                     }
                     return a.original_rope_pos > b.original_rope_pos;
                   });
  if (results.size() > cap) {
    results.resize(cap);
  }
  return results;
}

} // namespace omlx::m5
