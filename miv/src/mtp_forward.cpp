#include "omlx_m5/mtp_forward.h"
#include "qwen4_index.h"

#include "affine_nax_cache.h"
#include "attention_nax.h"
#include "bf16_nax.h"
#include "forward_plan.h"
#include "moe_nax.h"
#include "mxfp4_nax_cache.h"
#include "silicon_tuning.h"
#include "spec_controller.h"
#include "spinquant_r1_cache.h"
#include "omlx_m5/attention.h"
#include "omlx_m5/kv_page_pool.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace omlx::m5 {
using namespace detail::forward;

namespace {

constexpr U32 kMtpConcatQkvId = 0x4D545130U;

U32 mtp_proposal_k(const GpuSamplingOptions &sampling, bool tokens_only,
                   U32 vocab) noexcept {
  if (tokens_only || sampling.temperature <= 0.0F) {
    return 0U;
  }
  const U32 contract_cap =
      (sampling.contract == SamplingContract::LegacyRejectionV1)
          ? 32U
          : kMaxGpuTopK;
  const U32 eff_k = (sampling.top_k == 0U)
                        ? contract_cap
                        : std::min<U32>(sampling.top_k, contract_cap);
  return std::min<U32>(eff_k, vocab);
}

void populate_mtp_proposal_step(SelectorStep &step, U32 proposal_k, U32 vocab,
                                const U32 *cids, const float *cscores,
                                float temperature, float top_p, float min_p) {
  step.candidate_ids.clear();
  step.probabilities.clear();
  step.candidate_ids.reserve(proposal_k);
  std::vector<float> valid_scores;
  valid_scores.reserve(proposal_k);
  float max_s = -INFINITY;
  for (U32 i = 0U; i < proposal_k; ++i) {
    if (cids[i] >= vocab || !std::isfinite(cscores[i])) {
      continue;
    }
    step.candidate_ids.push_back(std::int32_t(cids[i]));
    valid_scores.push_back(cscores[i]);
    max_s = std::max(max_s, cscores[i]);
  }
  if (step.candidate_ids.empty()) {
    step.candidate_ids = {step.token};
    step.probabilities = {1.0F};
    return;
  }
  const U32 count = U32(step.candidate_ids.size());
  step.probabilities.resize(count, 0.0F);
  // Canonical top_k -> top_p -> min_p filtering matching
  // omlx_m5_position_sample_logits_stage2 FP32 arithmetic.
  std::vector<float> rel(count, 0.0F);
  float total = 0.0F;
  for (U32 i = 0U; i < count; ++i) {
    rel[i] = std::exp((valid_scores[i] - max_s) / temperature);
    total += rel[i];
  }
  U32 keep = count;
  if (top_p < 1.0F && total > 0.0F) {
    float cum = 0.0F;
    for (U32 i = 0U; i < count; ++i) {
      cum += rel[i] / total;
      if (cum >= top_p) {
        keep = i + 1U;
        break;
      }
    }
  }
  if (min_p > 0.0F) {
    U32 min_p_keep = 1U;
    for (U32 i = 1U; i < keep; ++i) {
      if (rel[i] >= min_p) {
        min_p_keep = i + 1U;
      } else {
        break;
      }
    }
    keep = std::min(keep, min_p_keep);
  }
  // Guard against 1-ULP GPU exp() vs host std::exp() drift on razor-edge
  // top_p / min_p cutoffs so step.token is never zeroed out (q_token == 0).
  for (U32 i = keep; i < count; ++i) {
    if (step.candidate_ids[i] == step.token) {
      keep = i + 1U;
      break;
    }
  }
  float kept_sum = 0.0F;
  for (U32 i = 0U; i < keep; ++i) {
    kept_sum += rel[i];
  }
  if (kept_sum > 0.0F) {
    for (U32 i = 0U; i < keep; ++i) {
      step.probabilities[i] = rel[i] / kept_sum;
    }
  } else {
    step.probabilities[0] = 1.0F;
  }
}

bool mtp_kl32_enabled() noexcept {
  if (const char *dis = std::getenv("OMLX_M5_DISABLE_MTP_KL32")) {
    if (std::string_view(dis) == "1" || std::string_view(dis) == "true") {
      return false;
    }
  }
  if (const char *en = std::getenv("OMLX_M5_ENABLE_PRETILED_QMV_T1")) {
    return std::string_view(en) != "0" && !std::string_view(en).empty();
  }
  return true;
}

U32 mtp_mivfp4_hybrid_codebook_3(U32 b0, U32 b1, U32 b2) noexcept {
  U32 cb = 0U;
  for (U32 b : {b0, b1, b2}) {
    if (b == 40U || b == 41U) {
      if (cb != 0U && cb != b)
        return 0U;
      cb = b;
    } else if (b != 8U) {
      return 0U;
    }
  }
  return cb;
}

U32 mtp_mivfp4_hybrid_codebook_4(U32 b0, U32 b1, U32 b2, U32 b3) noexcept {
  U32 cb = 0U;
  for (U32 b : {b0, b1, b2, b3}) {
    if (b == 40U || b == 41U) {
      if (cb != 0U && cb != b)
        return 0U;
      cb = b;
    } else if (b != 8U) {
      return 0U;
    }
  }
  return cb;
}

const char *mtp_mivfp4_concat_t1_fn(U32 cb, bool is4, bool hybrid_q8,
                                    bool use_r4, bool fwht) noexcept {
  const bool g = (cb == 41U);
  if (!is4) {
    if (fwht) {
      return hybrid_q8
                 ? (g ? "omlx_m5_pretiled_qmv_mivfp4_gauss_concat3_hybrid_r4_fwht_t1"
                      : "omlx_m5_pretiled_qmv_mivfp4_e2m1_concat3_hybrid_r4_fwht_t1")
                 : (g ? "omlx_m5_pretiled_qmv_mivfp4_gauss_concat3_r4_fwht_t1"
                      : "omlx_m5_pretiled_qmv_mivfp4_e2m1_concat3_r4_fwht_t1");
    }
    if (use_r4) {
      return hybrid_q8
                 ? (g ? "omlx_m5_pretiled_qmv_mivfp4_gauss_concat3_hybrid_r4_t1"
                      : "omlx_m5_pretiled_qmv_mivfp4_e2m1_concat3_hybrid_r4_t1")
                 : (g ? "omlx_m5_pretiled_qmv_mivfp4_gauss_concat3_r4_t1"
                      : "omlx_m5_pretiled_qmv_mivfp4_e2m1_concat3_r4_t1");
    }
    return hybrid_q8
               ? (g ? "omlx_m5_pretiled_qmv_mivfp4_gauss_concat3_hybrid_r2_t1"
                    : "omlx_m5_pretiled_qmv_mivfp4_e2m1_concat3_hybrid_r2_t1")
               : (g ? "omlx_m5_pretiled_qmv_mivfp4_gauss_concat3_r2_t1"
                    : "omlx_m5_pretiled_qmv_mivfp4_e2m1_concat3_r2_t1");
  }
  if (fwht) {
    return hybrid_q8
               ? (g ? "omlx_m5_pretiled_qmv_mivfp4_gauss_concat4_hybrid_r4_fwht_t1"
                    : "omlx_m5_pretiled_qmv_mivfp4_e2m1_concat4_hybrid_r4_fwht_t1")
               : (g ? "omlx_m5_pretiled_qmv_mivfp4_gauss_concat4_r4_fwht_t1"
                    : "omlx_m5_pretiled_qmv_mivfp4_e2m1_concat4_r4_fwht_t1");
  }
  if (use_r4) {
    return hybrid_q8
               ? (g ? "omlx_m5_pretiled_qmv_mivfp4_gauss_concat4_hybrid_r4_t1"
                    : "omlx_m5_pretiled_qmv_mivfp4_e2m1_concat4_hybrid_r4_t1")
               : (g ? "omlx_m5_pretiled_qmv_mivfp4_gauss_concat4_r4_t1"
                    : "omlx_m5_pretiled_qmv_mivfp4_e2m1_concat4_r4_t1");
  }
  return hybrid_q8
             ? (g ? "omlx_m5_pretiled_qmv_mivfp4_gauss_concat4_hybrid_r2_t1"
                  : "omlx_m5_pretiled_qmv_mivfp4_e2m1_concat4_hybrid_r2_t1")
             : (g ? "omlx_m5_pretiled_qmv_mivfp4_gauss_concat4_r2_t1"
                  : "omlx_m5_pretiled_qmv_mivfp4_e2m1_concat4_r2_t1");
}

const char *mtp_mivfp4_concat4_bn16_t128_fn(U32 cb, bool hybrid_q8) noexcept {
  const bool g = (cb == 41U);
  return hybrid_q8
             ? (g ? "omlx_m5_pretiled_qmv_mivfp4_gauss_concat4_hybrid_bn16_t128_t1"
                  : "omlx_m5_pretiled_qmv_mivfp4_e2m1_concat4_hybrid_bn16_t128_t1")
             : (g ? "omlx_m5_pretiled_qmv_mivfp4_gauss_concat4_bn16_t128_t1"
                  : "omlx_m5_pretiled_qmv_mivfp4_e2m1_concat4_bn16_t128_t1");
}

bool mtp_concat4_bn16_t128_enabled(U32 gpu_cores) noexcept {
  if (detail::forward::env_flag_enabled("OMLX_M5_DISABLE_CONCAT4_T128")) {
    return false;
  }
  if (detail::forward::env_flag_enabled("OMLX_M5_ENABLE_CONCAT4_T128")) {
    return true;
  }
  return gpu_cores < 64U;
}

class MtpQ5High1Cache {
public:
  void ensure_built(const MetalContext &ctx, const std::filesystem::path &libs,
                    const std::vector<MaterializedWeightView> &candidates,
                    const AffineNaxCache *affine_cache) {
    if (!std::filesystem::exists(libs / "omlx_m5_row_exact.metallib")) {
      return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    struct PendingItem {
      U32 object_id = 0;
      Ref src_high2{};
      U64 h1_bytes = 0;
      NaxSegmentArena::Placement place{};
    };
    struct PendingSbItem {
      U32 object_id = 0;
      Ref src_sb{};
      U32 padded_n = 0;
      U32 groups = 0;
      U32 bn = 16;
      NaxSegmentArena::Placement place{};
    };
    NaxSegmentArena arena;
    std::vector<PendingItem> items;
    std::vector<PendingSbItem> sb_items;
    for (const auto &w : candidates) {
      const U32 bits = affine_nax_bits(w.format);
      const U32 min_k = is_mivfp4_bits(bits) ? 64U : 512U;
      if (bits == 0U || w.parent_shape.size() != 2U || w.row_count == 0U ||
          w.in_features < min_k || (w.in_features % 64U) != 0U) {
        continue;
      }
      const U32 bn = affine_nax_bn(U32(w.row_count));
      const U32 padded_n = ((U32(w.row_count) + bn - 1U) / bn) * bn;
      if (bits == 5U && !entries_.contains(w.object_id)) {
        const auto *tw_existing =
            affine_cache ? affine_cache->find(w.object_id) : nullptr;
        if (!(tw_existing && tw_existing->high1.buffer)) {
          Ref src_h2{};
          if (tw_existing && tw_existing->bits == 5U &&
              tw_existing->bn == bn && tw_existing->n == w.row_count &&
              tw_existing->k == w.in_features) {
            src_h2 = tw_existing->high2;
          } else if (is_oq_nax_pretiled_layout(w.layout)) {
            src_h2 = plane(w, "nax_high2");
          }
          const U64 h1_bytes = mul(padded_n, U32(w.in_features) / 8U);
          if (src_h2.buffer && src_h2.bytes >= 2ULL * h1_bytes &&
              (h1_bytes % 4ULL) == 0ULL) {
            items.push_back(
                {w.object_id, src_h2, h1_bytes,
                 arena.plan_alloc(h1_bytes, "MTP Q5 T=1 compacted 1-bit high")});
          }
        }
      }
      if (is_oq_nax_pretiled_layout(w.layout) &&
          !sb_tiled_entries_.contains(w.object_id)) {
        const auto *tw =
            affine_cache ? affine_cache->find(w.object_id) : nullptr;
        if (!(tw && tw->sb_tiled.buffer)) {
          const U32 groups = U32(w.in_features) / 64U;
          const U64 sb_bytes = mul(mul(padded_n, groups), 4U);
          const Ref src_sb =
              plane(w, is_mivfp4_bits(bits) ? "nax_ms" : "nax_sb");
          if (src_sb.buffer && src_sb.bytes >= sb_bytes) {
            sb_items.push_back(
                {w.object_id, src_sb, padded_n, groups, bn,
                 arena.plan_alloc(sb_bytes, "MTP Affine QMV T=1 sb_tiled")});
          }
        }
      }
    }
    if (items.empty() && sb_items.empty()) {
      return;
    }
    const std::size_t base_seg = segments_.size();
    arena.materialize(ctx, segments_);
    static std::atomic<U64> compact_id{0};
    Encoder enc(ctx, libs, 1U,
                "mtp.q5.high1.compact." + std::to_string(++compact_id));
    enc.begin_stage("compact_q5_high1");
    for (const auto &it : items) {
      const Ref dst = NaxSegmentArena::resolve(segments_, it.place, base_seg);
      const U32 num_u32 = U32(it.h1_bytes / 4ULL);
      auto &d = enc.emit("row_exact", "omlx_m5_compact_q5_high2_to_high1",
                         {.width = num_u32}, {.width = 256U},
                         {it.src_high2, dst});
      enc.dynamic(d, 2, words({num_u32}));
      entries_.emplace(it.object_id, dst);
    }
    for (const auto &si : sb_items) {
      const Ref dst = NaxSegmentArena::resolve(segments_, si.place, base_seg);
      auto &d = enc.emit("row_exact", "omlx_m5_transpose_affine_sb_to_tiled",
                         {.width = si.padded_n, .height = si.groups},
                         {.width = 16U, .height = std::min(si.groups, 16U)},
                         {si.src_sb, dst});
      enc.dynamic(d, 2, words({si.groups, si.padded_n, si.bn, 0U}));
      sb_tiled_entries_.emplace(si.object_id, dst);
    }
    auto prof = enc.finish();
    const std::array calls{MetalCommandInvocation{.plan = &prof.plan,
                                                  .bindings = prof.bindings,
                                                  .parameters = &prof.parameters}};
    (void)ctx.execute_batch(calls);
  }

  const Ref *find(U32 object_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = entries_.find(object_id);
    return it == entries_.end() ? nullptr : &it->second;
  }

  const Ref *find_sb_tiled(U32 object_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = sb_tiled_entries_.find(object_id);
    return it == sb_tiled_entries_.end() ? nullptr : &it->second;
  }

  static std::shared_ptr<MtpQ5High1Cache>
  acquire(const void *owner_key, const MetalContext &ctx,
          const std::filesystem::path &libs,
          const std::vector<MaterializedWeightView> &candidates,
          const AffineNaxCache *affine_cache) {
    auto cache = nax_acquire_owner_cache<MtpQ5High1Cache>(
        owner_key, [](MtpQ5High1Cache &) {});
    cache->ensure_built(ctx, libs, candidates, affine_cache);
    return cache;
  }

private:
  mutable std::mutex mu_;
  std::vector<std::unique_ptr<MetalBuffer>> segments_;
  std::unordered_map<U32, Ref> entries_;
  std::unordered_map<U32, Ref> sb_tiled_entries_;
};

struct MtpSaveTrunkParamsHost {
  U32 hidden = 0;
  U32 src_row = 0;
  float epsilon = 0.0F;
  float weight_offset = 0.0F;
};
static_assert(sizeof(MtpSaveTrunkParamsHost) == 16);

struct MtpStemNormsParamsHost {
  U32 hidden = 0;
  U32 rows = 0;
  U32 cond_mode = 0;
  U32 write_concat = 0;
  U32 trunk_row_base = 0;
  float epsilon = 0.0F;
  float target_norm_offset = 0.0F;
  float emb_norm_offset = 0.0F;
  float hid_norm_offset = 0.0F;
};
static_assert(sizeof(MtpStemNormsParamsHost) == 36);

struct MtpFcDualParamsHost {
  U32 n = 0;
  U32 h = 0;
  U32 rows = 0;
  U32 reserved = 0;
};
static_assert(sizeof(MtpFcDualParamsHost) == 16);

struct MtpLatchParamsHost {
  U32 hidden = 0;
  U32 src_row = 0;
  U32 step_index = 0;
  U32 sampled_mode = 0;
  U32 write_chain = 0;
  U32 norm_from_sq = 0;
  U32 sq_slot = 0;
  float inv_k = 0.0F;
  float eps = 0.0F;
  float w_off = 0.0F;
};
static_assert(sizeof(MtpLatchParamsHost) == 40);

struct MtpStemNormsOffsetParamsHost {
  U32 hidden = 0;
  U32 rows = 0;
  U32 cond_mode = 0;
  U32 write_concat = 0;
  U32 trunk_row_base = 0;
  U32 io_row_base = 0;
  float epsilon = 0.0F;
  float target_norm_offset = 0.0F;
  float emb_norm_offset = 0.0F;
  float hid_norm_offset = 0.0F;
};
static_assert(sizeof(MtpStemNormsOffsetParamsHost) == 40);

struct MtpSlotLayoutParamsHost {
  U32 batch_size = 0;
  U32 q_cols = 0;
  U32 kv_cols = 0;
  U32 mixer_cols = 0;
  U32 hidden = 0;
  U32 pad0 = 0;
  U32 pad1 = 0;
  U32 pad2 = 0;
  std::array<U32, 8> fold_counts{};
  std::array<U32, 8> fold_offsets{};
};
static_assert(sizeof(MtpSlotLayoutParamsHost) == 96);

struct MtpLatchBatchParamsHost {
  U32 batch_size = 0;
  U32 hidden = 0;
  U32 step_index = 0;
  U32 write_chain = 0;
};
static_assert(sizeof(MtpLatchBatchParamsHost) == 16);

Ref mtp_row_slice_ref(Ref base, U32 row_off, U32 rows, U32 cols,
                      U32 elem_bytes = 2U) {
  const U64 off = mul(mul(U64(row_off), U64(cols)), U64(elem_bytes));
  const U64 len = mul(mul(U64(rows), U64(cols)), U64(elem_bytes));
  if (!base.buffer || off + len > base.bytes) {
    throw std::out_of_range("MTP packed batch row slice out of bounds");
  }
  return Ref{base.buffer, base.offset + off, len};
}

void mtp_push_unique(std::vector<U64> &dst, U64 off) {
  if (std::ranges::find(dst, off) == dst.end()) {
    dst.push_back(off);
  }
}

template <class StructT> std::vector<std::byte> struct_bytes(const StructT &s) {
  const auto raw = std::as_bytes(std::span(&s, 1));
  return {raw.begin(), raw.end()};
}

double compute_bf16_norm_mean(const MaterializedWeightView &w, U64 expected_len) {
  if (w.format != "direct_bf16_v1") {
    throw std::invalid_argument("MTP RMSNorm weight must be direct_bf16_v1: " +
                                w.name);
  }
  const auto p = plane(w, "data");
  if (p.bytes != mul(expected_len, 2U)) {
    throw std::invalid_argument("MTP RMSNorm weight geometry mismatch: " +
                                w.name);
  }
  const auto raw = p.buffer->read(p.offset, p.bytes);
  double sum = 0.0;
  for (U64 i = 0; i < expected_len; ++i) {
    std::uint16_t code = 0;
    std::memcpy(&code, raw.data() + 2U * i, 2U);
    const float val = std::bit_cast<float>(U32(code) << 16U);
    if (!std::isfinite(val)) {
      throw std::invalid_argument("MTP RMSNorm weight contains nonfinite value: " +
                                  w.name);
    }
    sum += double(val);
  }
  return sum / double(expected_len);
}

MaterializedWeightView resolve_module_or_weight(const MaterializedModel &model,
                                                const std::string &base_name) {
  if (model.has_object(base_name)) {
    return model.parent_view(base_name);
  }
  const std::string weight_name = base_name + ".weight";
  if (model.has_object(weight_name)) {
    return model.parent_view(weight_name);
  }
  throw std::invalid_argument("MTP required weight missing: " + base_name);
}

bool has_module_or_weight(const MaterializedModel &model,
                          const std::string &base_name) noexcept {
  return model.has_object(base_name) ||
         model.has_object(base_name + ".weight");
}

std::string detect_mtp_prefix(const MaterializedModel &model) {
  if (model.has_object("language_model.mtp.norm.weight") ||
      has_module_or_weight(model, "language_model.mtp.fc_embedding")) {
    return "language_model.mtp.";
  }
  if (model.has_object("mtp.norm.weight") ||
      has_module_or_weight(model, "mtp.fc_embedding")) {
    return "mtp.";
  }
  throw std::invalid_argument(
      "MaterializedModel contains no Checkpoint-Embedded MTP head weights");
}

const MaterializedWeightView *
find_stage_weight(const QwenLayerCatalog *catalog,
                  const MaterializedModel *target_weights, U32 layer_idx,
                  std::string_view role,
                  std::optional<MaterializedWeightView> &storage) {
  if (!catalog || !target_weights ||
      layer_idx >= catalog->layers().size()) {
    return nullptr;
  }
  for (const auto &st : catalog->layer(layer_idx).stages) {
    if (st.role == role && target_weights->has_object(st.object_id)) {
      storage.emplace(target_weights->parent_view(st.object_id));
      return &(*storage);
    }
  }
  return nullptr;
}

} // namespace

bool has_mtp_weights(const ArtifactModel &artifact) noexcept {
  return std::ranges::any_of(artifact.objects(), [](const ArtifactObject &obj) {
    return classify_model_component(obj.name) == ModelComponent::mtp;
  });
}

bool has_mtp_weights(const MaterializedModel &model) noexcept {
  if (!model.valid()) {
    return false;
  }
  return model.has_object("language_model.mtp.norm.weight") ||
         model.has_object("mtp.norm.weight") ||
         has_module_or_weight(model, "mtp.fc_embedding") ||
         has_module_or_weight(model, "language_model.mtp.fc_embedding");
}

MtpNormOffsets repair_legacy_head_norms(
    const MaterializedModel &mtp_weights, std::string_view mtp_prefix,
    const QwenModelConfig &config, float target_norm_offset,
    const MaterializedWeightView *anchor_final_norm,
    const MaterializedWeightView *anchor_input_norm,
    const MaterializedWeightView *anchor_post_attn_norm,
    const MaterializedWeightView *anchor_q_norm,
    const MaterializedWeightView *anchor_k_norm) {
  MtpNormOffsets out{};
  if (target_norm_offset >= 0.5F || config.is_qwen4_exp) {
    out.pre_fc_norm_embedding = 1.0F;
    out.pre_fc_norm_hidden = 1.0F;
    out.input_layernorm = 1.0F;
    out.q_norm = 1.0F;
    out.k_norm = 1.0F;
    out.post_attention_layernorm = 1.0F;
    out.final_norm = 1.0F;
    out.repaired_any = false;
    if (config.is_qwen4_exp)
      return out;
    return out;
  }

  const U64 h = U64(config.hidden_size);
  const U64 hd = U64(config.head_dim);
  const std::string p(mtp_prefix);

  const double mean_anchor_final =
      anchor_final_norm ? compute_bf16_norm_mean(*anchor_final_norm, h) : 1.0;
  const double mean_anchor_in =
      anchor_input_norm ? compute_bf16_norm_mean(*anchor_input_norm, h) : 1.0;
  const double mean_anchor_post =
      anchor_post_attn_norm ? compute_bf16_norm_mean(*anchor_post_attn_norm, h)
                            : mean_anchor_in;
  const double mean_anchor_q =
      anchor_q_norm ? compute_bf16_norm_mean(*anchor_q_norm, hd) : 1.0;
  const double mean_anchor_k =
      anchor_k_norm ? compute_bf16_norm_mean(*anchor_k_norm, hd) : 1.0;

  constexpr double kLegacyGapThreshold = 0.4;
  auto check_gap = [&](const std::string &suffix, U64 len,
                       double anchor_mean) -> float {
    const auto w = mtp_weights.parent_view(p + suffix);
    const double m = compute_bf16_norm_mean(w, len);
    if ((anchor_mean - m) > kLegacyGapThreshold) {
      out.repaired_any = true;
      return 1.0F;
    }
    return 0.0F;
  };

  // Match omlx/patches/mlx_lm_mtp/norm_repair.py::_REPAIR_GROUPS:
  // Only head norms whose raw HF mean can exceed the legacy 0.5 shift heuristic
  // (q_norm, k_norm, post_attention_layernorm, mtp.norm) are candidates for +1
  // repair. pre_fc_norm_embedding (shifted mean ~0.54 on Qwen3.8-27B),
  // pre_fc_norm_hidden, and input_layernorm have negative raw means and were
  // always shifted at conversion; shifting them again corrupts draft acceptance.
  (void)mean_anchor_in;
  out.pre_fc_norm_embedding = 0.0F;
  out.pre_fc_norm_hidden = 0.0F;
  out.input_layernorm = 0.0F;
  out.q_norm = check_gap("layers.0.self_attn.q_norm.weight", hd, mean_anchor_q);
  out.k_norm = check_gap("layers.0.self_attn.k_norm.weight", hd, mean_anchor_k);
  out.post_attention_layernorm =
      check_gap("layers.0.post_attention_layernorm.weight", h, mean_anchor_post);
  out.final_norm = check_gap("norm.weight", h, mean_anchor_final);
  return out;
}

// ---------------------------------------------------------------------------
// MtpDepthController
// ---------------------------------------------------------------------------

MtpDepthController::MtpDepthController(std::uint32_t max_depth,
                                       bool fixed_depth, double marginal_ms,
                                       double exit_margin, bool is_qwen4_exp,
                                       double bandwidth_scale_vs_ultra)
    : max_depth_(std::clamp<std::uint32_t>(max_depth, 1U, kMaxSupportedDepth)),
      fixed_depth_(fixed_depth),
      marginal_ms_(marginal_ms > 0.0 ? marginal_ms : kDefaultMarginalMs),
      exit_margin_(std::clamp(exit_margin, 1.0, 2.0)),
      is_qwen4_exp_(is_qwen4_exp) {
  const double bw_scale =
      (std::isfinite(bandwidth_scale_vs_ultra) &&
       bandwidth_scale_vs_ultra > 0.0)
          ? std::clamp(bandwidth_scale_vs_ultra, 0.08, 2.0)
          : 1.0;
  bw_inv_ = 1.0 / bw_scale;
  if (is_qwen4_exp_ && std::abs(marginal_ms_ - kDefaultMarginalMs) < 1e-9) {
    marginal_ms_ = detail::kQwen4DefaultMtpMarginalMs * bw_inv_;
  }
  reset();
}

const MtpDepthController::BatchTimingState &
MtpDepthController::batch_state(std::uint32_t batch_size,
                                bool heterogeneous) const noexcept {
  if (heterogeneous && batch_size >= 2U) {
    return het_batch_;
  }
  const std::uint32_t b_idx =
      std::clamp<std::uint32_t>(batch_size, 1U, kMaxBatchSize) - 1U;
  return batch_[b_idx];
}

MtpDepthController::BatchTimingState &
MtpDepthController::batch_state(std::uint32_t batch_size,
                                bool heterogeneous) noexcept {
  if (heterogeneous && batch_size >= 2U) {
    return het_batch_;
  }
  const std::uint32_t b_idx =
      std::clamp<std::uint32_t>(batch_size, 1U, kMaxBatchSize) - 1U;
  return batch_[b_idx];
}

std::uint32_t
MtpDepthController::effective_max_depth(std::uint32_t batch_size,
                                        bool heterogeneous) const noexcept {
  if (!is_qwen4_exp_ || batch_size <= 1U || heterogeneous) {
    return max_depth_;
  }
  return std::min(max_depth_, detail::qwen4_symmetric_max_k(batch_size));
}

void MtpDepthController::reset_batch_state(BatchTimingState &bs,
                                           std::uint32_t batch_size,
                                           bool heterogeneous) {
  const std::uint32_t eff_max = effective_max_depth(batch_size, heterogeneous);
  bs.cur = eff_max;
  bs.t.fill(std::nullopt);
  bs.t_age.fill(0.0);
  bs.probe_left = 0;
  bs.ms_probe = 0.0;
  bs.ms_explore = 0.0;
  bs.warmup.clear();
  if (!fixed_depth_) {
    if (is_qwen4_exp_) {
      auto push_unique = [&](std::uint32_t d) {
        const std::uint32_t clamped = std::clamp<std::uint32_t>(d, 1U, eff_max);
        if (bs.warmup.empty() || bs.warmup.back() != clamped) {
          bs.warmup.push_back(clamped);
        }
      };
      if (batch_size >= 2U && !heterogeneous) {
        if (request_temperature_ > 0.45F) {
          push_unique(1U);
          push_unique(2U);
        } else {
          push_unique(2U);
          push_unique(3U);
        }
      } else {
        if (request_temperature_ >= 0.0F && request_temperature_ <= 0.25F) {
          push_unique(3U);
          push_unique(4U);
        } else if (request_temperature_ < 0.0F ||
                   request_temperature_ <= 0.45F) {
          push_unique(2U);
          push_unique(3U);
        } else {
          push_unique(1U);
          push_unique(2U);
        }
      }
    } else {
      const std::uint32_t start_d = (eff_max >= 3U) ? 3U : 1U;
      for (std::uint32_t d = start_d; d <= eff_max; ++d) {
        bs.warmup.push_back(d);
      }
    }
    if (!bs.warmup.empty()) {
      bs.cur = bs.warmup.front();
    }
  }
}

void MtpDepthController::reset() {
  p_.fill(is_qwen4_exp_
              ? detail::qwen4_temperature_survival_prior(request_temperature_)
              : 0.78);
  cycles_ = 0;
  exit_streak_ = 0;
  streak_spec_ = 0;
  active_batch_ = 1;
  active_heterogeneous_ = false;
  last_context_tokens_ = 0;
  for (std::uint32_t b = 0U; b < kMaxBatchSize; ++b) {
    reset_batch_state(batch_[b], b + 1U, false);
  }
  reset_batch_state(het_batch_, 2U, true);
}

void MtpDepthController::on_new_request(std::uint32_t context_tokens,
                                        float temperature) noexcept {
  if (fixed_depth_) {
    return;
  }
  const bool temp_changed =
      is_qwen4_exp_ &&
      (std::abs(temperature - request_temperature_) > 1e-4F);
  request_temperature_ = temperature;
  const std::uint32_t prev_ctx = last_context_tokens_;
  const std::uint32_t lo_ctx = std::min(context_tokens, prev_ctx);
  const std::uint32_t hi_ctx = std::max(context_tokens, prev_ctx);
  const bool context_shifted =
      context_tokens > 0U && prev_ctx > 0U &&
      ((hi_ctx - lo_ctx) >= 1024U || (hi_ctx >= 512U && hi_ctx >= lo_ctx * 2U));

  p_.fill(is_qwen4_exp_
              ? detail::qwen4_temperature_survival_prior(request_temperature_)
              : 0.78);
  cycles_ = 0;
  exit_streak_ = 0;
  streak_spec_ = 0;
  if (context_tokens > 0U) {
    last_context_tokens_ = context_tokens;
  }

  if (context_shifted || temp_changed) {
    try {
      for (std::uint32_t b = 0U; b < kMaxBatchSize; ++b) {
        reset_batch_state(batch_[b], b + 1U, false);
      }
      reset_batch_state(het_batch_, 2U, true);
    } catch (...) {
    }
    return;
  }

  auto refresh_state = [&](BatchTimingState &bs, std::uint32_t batch_size,
                           bool heterogeneous) noexcept {
    // Preserve calibrated bs.t[1..max_depth_] and completed warmup across
    // same-regime requests; drop unverified K=0 baseline and probe timers so a
    // shorter-context t[0] never falsely trips speculation_losing().
    bs.t[0].reset();
    bs.t_age[0] = 0.0;
    bs.probe_left = 0;
    bs.ms_probe = 0.0;
    bs.ms_explore = 0.0;
    bs.cur = !bs.warmup.empty() ? bs.warmup.front()
                                : best_depth(bs, batch_size, heterogeneous);
  };
  for (std::uint32_t b = 0U; b < kMaxBatchSize; ++b) {
    refresh_state(batch_[b], b + 1U, false);
  }
  refresh_state(het_batch_, 2U, true);
}

std::uint32_t
MtpDepthController::select_depth(std::uint32_t max_allowed_k,
                                 std::uint32_t batch_size,
                                 bool heterogeneous) const noexcept {
  if (max_allowed_k == 0U) {
    return 0U;
  }
  if (fixed_depth_) {
    return std::min(max_allowed_k, max_depth_);
  }
  const auto &bs = batch_state(batch_size, heterogeneous);
  const std::uint32_t target =
      !bs.warmup.empty() ? bs.warmup.front() : bs.cur;
  return std::min(target, max_allowed_k);
}

bool MtpDepthController::is_probing(std::uint32_t batch_size,
                                    bool heterogeneous) const noexcept {
  if (fixed_depth_) {
    return false;
  }
  const auto &bs = batch_state(batch_size, heterogeneous);
  return !bs.warmup.empty() || bs.probe_left > 0U;
}

std::uint32_t
MtpDepthController::current_depth(std::uint32_t batch_size,
                                  bool heterogeneous) const noexcept {
  const auto &bs = batch_state(batch_size, heterogeneous);
  return !bs.warmup.empty() ? bs.warmup.front() : bs.cur;
}

double MtpDepthController::p_eff(std::uint32_t j) const noexcept {
  std::uint32_t idx = std::min<std::uint32_t>(j, max_depth_ - 1U);
  while (idx > 0U && !p_[idx].has_value()) {
    --idx;
  }
  const double fallback =
      is_qwen4_exp_
          ? detail::qwen4_temperature_survival_prior(request_temperature_)
          : 0.78;
  return p_[idx].value_or(fallback);
}

double MtpDepthController::position_survival(std::uint32_t pos) const noexcept {
  if (pos >= max_depth_) {
    return 0.0;
  }
  double run = 1.0;
  for (std::uint32_t j = 0U; j <= pos; ++j) {
    run *= p_eff(j);
  }
  return run;
}

double
MtpDepthController::marginal_est(const BatchTimingState &bs) const noexcept {
  std::optional<std::uint32_t> lo, hi;
  for (std::uint32_t d = 0U; d <= max_depth_; ++d) {
    if (bs.t[d].has_value()) {
      if (!lo.has_value()) {
        lo = d;
      }
      hi = d;
    }
  }
  if (lo.has_value() && hi.has_value() && *hi > *lo) {
    const double slope = (*bs.t[*hi] - *bs.t[*lo]) / double(*hi - *lo);
    if (slope > 0.0) {
      return slope;
    }
  }
  return marginal_ms_;
}

double MtpDepthController::t_est(const BatchTimingState &bs, std::uint32_t d,
                                 std::uint32_t batch_size,
                                 bool heterogeneous) const noexcept {
  if (d <= max_depth_ && bs.t[d].has_value()) {
    return *bs.t[d];
  }
  bool any = false;
  double min_t = std::numeric_limits<double>::infinity();
  std::uint32_t closest_d = 0U;
  std::uint32_t best_dist = UINT32_MAX;
  for (std::uint32_t cand = 0U; cand <= max_depth_; ++cand) {
    if (!bs.t[cand].has_value()) {
      continue;
    }
    any = true;
    min_t = std::min(min_t, *bs.t[cand]);
    const std::uint32_t dist = (cand > d) ? (cand - d) : (d - cand);
    if (dist < best_dist) {
      best_dist = dist;
      closest_d = cand;
    }
  }
  if (is_qwen4_exp_) {
    const std::uint32_t eff_slots = std::max<std::uint32_t>(1U, batch_size);
    const std::uint32_t other_rows =
        (heterogeneous && eff_slots >= 2U) ? 1U : 0U;
    const double ar_ms = detail::kQwen4ArBaseMs * bw_inv_;
    const double draft_base = detail::kQwen4DraftBaseMs * bw_inv_;
    const double draft_tok = detail::kQwen4DraftTokMs * bw_inv_;
    const double tgt_model = detail::qwen4_mtp_cycle_cost_ms(
        d, eff_slots, other_rows, ar_ms, draft_base, draft_tok,
        detail::kQwen4CommitMs);
    if (!any) {
      return tgt_model;
    }
    const double ref_model = detail::qwen4_mtp_cycle_cost_ms(
        closest_d, eff_slots, other_rows, ar_ms, draft_base, draft_tok,
        detail::kQwen4CommitMs);
    return std::max(1e-3, (*bs.t[closest_d]) *
                              (tgt_model / std::max(1e-6, ref_model)));
  }
  if (!any) {
    return 30.0 + marginal_ms_ * double(d);
  }
  if (d == 0U) {
    return min_t;
  }
  return std::max(
      1e-3, *bs.t[closest_d] +
                marginal_est(bs) * (double(d) - double(closest_d)));
}

double MtpDepthController::score_for(const BatchTimingState &bs,
                                     std::uint32_t d, std::uint32_t batch_size,
                                     bool heterogeneous) const noexcept {
  double expected = 1.0;
  double run = 1.0;
  for (std::uint32_t j = 0U; j < d && j < max_depth_; ++j) {
    run *= p_eff(j);
    expected += run;
  }
  return expected / std::max(1e-6, t_est(bs, d, batch_size, heterogeneous));
}

double MtpDepthController::score(std::uint32_t d, std::uint32_t batch_size,
                                 bool heterogeneous) const noexcept {
  const auto &bs = batch_state(batch_size, heterogeneous);
  return score_for(bs, d, batch_size, heterogeneous);
}

bool MtpDepthController::speculation_losing(
    const BatchTimingState &bs, std::uint32_t batch_size,
    bool heterogeneous) const noexcept {
  if (!bs.warmup.empty() || !bs.t[0].has_value()) {
    return false;
  }
  const double base = score_for(bs, 0U, batch_size, heterogeneous);
  if (base <= 0.0) {
    return false;
  }
  const std::uint32_t eff_max = effective_max_depth(batch_size, heterogeneous);
  double best = 0.0;
  for (std::uint32_t d = 1U; d <= eff_max; ++d) {
    best = std::max(best, score_for(bs, d, batch_size, heterogeneous));
  }
  return best < base * exit_margin_;
}

bool MtpDepthController::should_exit() const noexcept {
  if (fixed_depth_ || exit_streak_ < kExitStreak ||
      streak_spec_ < kExitConfirm) {
    return false;
  }
  const auto &bs = batch_state(active_batch_, active_heterogeneous_);
  return bs.t[0].has_value() && bs.t_age[0] <= kProbePeriodMaxMs;
}

std::uint32_t
MtpDepthController::best_depth(const BatchTimingState &bs,
                               std::uint32_t batch_size,
                               bool heterogeneous) const noexcept {
  const std::uint32_t eff_max = effective_max_depth(batch_size, heterogeneous);
  std::uint32_t best_d =
      (bs.cur <= eff_max && (bs.cur > 0U || bs.t[0].has_value())) ? bs.cur : 1U;
  double best_s = score_for(bs, best_d, batch_size, heterogeneous);
  const std::uint32_t first_d = bs.t[0].has_value() ? 0U : 1U;
  for (std::uint32_t d = first_d; d <= eff_max; ++d) {
    if (d == best_d) {
      continue;
    }
    const double s = score_for(bs, d, batch_size, heterogeneous);
    const double thresh = (d == bs.cur) ? best_s : (best_s * kHysteresis);
    if (s > thresh) {
      best_d = d;
      best_s = s;
    }
  }
  return best_d;
}

std::optional<std::uint32_t>
MtpDepthController::best_rival(const BatchTimingState &bs,
                               std::uint32_t batch_size,
                               bool heterogeneous) const noexcept {
  const double cur_s = score_for(bs, bs.cur, batch_size, heterogeneous);
  if (cur_s <= 0.0) {
    return most_stale(bs, batch_size, heterogeneous);
  }
  const std::uint32_t eff_max = effective_max_depth(batch_size, heterogeneous);
  const double zero_thr = is_qwen4_exp_ ? 0.58 : 0.45;
  const bool allow_zero = p_eff(0) < zero_thr;
  const std::uint32_t max_idx = allow_zero ? eff_max : (eff_max - 1U);
  std::optional<std::uint32_t> rival;
  double rival_s = 0.0;
  for (std::uint32_t idx = 0U; idx <= max_idx; ++idx) {
    const std::uint32_t d = (idx < eff_max) ? (idx + 1U) : 0U;
    if (d == bs.cur) {
      continue;
    }
    const double s = score_for(bs, d, batch_size, heterogeneous);
    if (s > rival_s) {
      rival = d;
      rival_s = s;
    }
  }
  if (rival.has_value() && rival_s >= cur_s / kProbeMargin) {
    return rival;
  }
  return std::nullopt;
}

std::optional<std::uint32_t>
MtpDepthController::most_stale(const BatchTimingState &bs,
                               std::uint32_t batch_size,
                               bool heterogeneous) const noexcept {
  const std::uint32_t eff_max = effective_max_depth(batch_size, heterogeneous);
  const double zero_thr = is_qwen4_exp_ ? 0.58 : 0.45;
  const bool allow_zero = p_eff(0) < zero_thr;
  const std::uint32_t max_idx = allow_zero ? eff_max : (eff_max - 1U);
  std::optional<std::uint32_t> target;
  double max_age = -1.0;
  for (std::uint32_t idx = 0U; idx <= max_idx; ++idx) {
    const std::uint32_t d = (idx < eff_max) ? (idx + 1U) : 0U;
    if (d == bs.cur) {
      continue;
    }
    const double age =
        bs.t[d].has_value() ? bs.t_age[d]
                            : std::numeric_limits<double>::infinity();
    if (age > max_age) {
      max_age = age;
      target = d;
    }
  }
  return target;
}

void MtpDepthController::update_time(BatchTimingState &bs, std::uint32_t used,
                                     double cycle_ms) noexcept {
  cycle_ms = std::max(0.0, cycle_ms);
  if (!bs.t[used].has_value()) {
    bs.t[used] = cycle_ms;
    return;
  }
  const double prev = *bs.t[used];
  if (!bs.warmup.empty()) {
    bs.t[used] = std::min(prev, cycle_ms);
    return;
  }
  double a = 1.0 - std::exp(-cycle_ms / kTauMs);
  if (cycle_ms > kSpikeRatio * prev) {
    a *= kSpikeDamp;
  }
  bs.t[used] = (1.0 - a) * prev + a * cycle_ms;
}

void MtpDepthController::observe(std::uint32_t used, std::uint32_t accepted,
                                 double cycle_ms, bool time_sample,
                                 std::uint32_t batch_size,
                                 bool heterogeneous) noexcept {
  ++cycles_;
  used = std::min(used, max_depth_);
  accepted = std::min(accepted, used);
  const double alpha = (cycles_ <= 16U) ? 0.20 : kAlpha;
  for (std::uint32_t j = 0U; j < used; ++j) {
    if (!p_[j].has_value()) {
      p_[j] = p_eff(j);
    }
    const double hit = (j < accepted) ? 1.0 : 0.0;
    p_[j] = (1.0 - alpha) * (*p_[j]) + alpha * hit;
    if (j >= accepted) {
      break;
    }
  }
  if (fixed_depth_) {
    return;
  }

  active_batch_ = std::clamp<std::uint32_t>(batch_size, 1U, kMaxBatchSize);
  active_heterogeneous_ = heterogeneous && active_batch_ >= 2U;
  auto &bs = batch_state(active_batch_, active_heterogeneous_);
  const std::uint32_t eff_max =
      effective_max_depth(active_batch_, active_heterogeneous_);
  const double zero_probe_thr = is_qwen4_exp_ ? 0.58 : 0.45;
  const double zero_warmup_thr = is_qwen4_exp_ ? 0.60 : 0.48;

  cycle_ms = std::max(0.0, cycle_ms);
  if (time_sample) {
    update_time(bs, used, cycle_ms);
  }
  for (std::uint32_t d = 0U; d <= max_depth_; ++d) {
    if (bs.t[d].has_value()) {
      bs.t_age[d] += cycle_ms;
    }
  }
  if (time_sample && used <= max_depth_) {
    bs.t_age[used] = 0.0;
  }
  bs.ms_probe += cycle_ms;
  bs.ms_explore += cycle_ms;

  if (speculation_losing(bs, active_batch_, active_heterogeneous_)) {
    ++exit_streak_;
    if (used > 0U && time_sample) {
      ++streak_spec_;
    }
  } else {
    exit_streak_ = 0;
    streak_spec_ = 0;
  }

  if (!bs.warmup.empty()) {
    if (!time_sample) {
      return;
    }
    bs.warmup.erase(bs.warmup.begin());
    if (bs.warmup.empty() && !bs.t[0].has_value() &&
        p_eff(0) < zero_warmup_thr) {
      try {
        bs.warmup.push_back(0U);
      } catch (...) {
      }
    }
    if (!bs.warmup.empty()) {
      bs.cur = bs.warmup.front();
      return;
    }
    bs.cur = best_depth(bs, active_batch_, active_heterogeneous_);
    bs.ms_probe = 0.0;
    return;
  }

  if (!bs.t[0].has_value() && p_eff(0) < zero_probe_thr &&
      bs.probe_left == 0U) {
    bs.cur = 0U;
    bs.probe_left = 1U;
    bs.ms_probe = 0.0;
    return;
  }

  if (bs.probe_left == 0U && exit_streak_ >= kExitStreak &&
      bs.t[0].has_value() && bs.t_age[0] > kProbePeriodMs) {
    // Refresh K=0 timing at the current context length before confirming an
    // irreversible MTP exit so mid-request context growth cannot poison t[0].
    bs.cur = 0U;
    bs.probe_left = 1U;
    bs.ms_probe = 0.0;
    return;
  }

  if (bs.probe_left == 0U && exit_streak_ >= kExitStreak &&
      streak_spec_ < kExitConfirm) {
    std::uint32_t best_spec = 1U;
    double best_s = score_for(bs, 1U, active_batch_, active_heterogeneous_);
    for (std::uint32_t d = 2U; d <= eff_max; ++d) {
      const double s = score_for(bs, d, active_batch_, active_heterogeneous_);
      if (s > best_s) {
        best_s = s;
        best_spec = d;
      }
    }
    bs.cur = best_spec;
    bs.probe_left = kExitConfirm - streak_spec_;
    bs.ms_probe = 0.0;
    return;
  }

  if (bs.probe_left > 0U) {
    --bs.probe_left;
    if (bs.probe_left == 0U) {
      bs.cur = best_depth(bs, active_batch_, active_heterogeneous_);
      bs.ms_probe = 0.0;
    }
    return;
  }

  bs.cur = best_depth(bs, active_batch_, active_heterogeneous_);
  if (eff_max > 1U) {
    const double period =
        std::max(kProbePeriodMs, double(kProbeLen) * cycle_ms / kProbeDuty);
    if (bs.ms_probe >= period) {
      const bool explore_due =
          bs.ms_explore >= std::max(kProbePeriodMaxMs, 2.0 * period);
      const auto target =
          explore_due
              ? most_stale(bs, active_batch_, active_heterogeneous_)
              : best_rival(bs, active_batch_, active_heterogeneous_);
      if (target.has_value()) {
        bs.cur = *target;
        bs.probe_left = kProbeLen;
        bs.ms_probe = 0.0;
        if (explore_due) {
          bs.ms_explore = 0.0;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Memory planner
// ---------------------------------------------------------------------------

QwenForwardMemoryPlan plan_mtp_forward_memory(const QwenModelConfig &c,
                                              std::uint32_t max_context,
                                              bool affine4_kv,
                                              std::uint32_t kv_pool_pages,
                                              bool allow_decoupled_kv_pool) {
  if (!max_context || c.hidden_size <= 0 || c.vocab_size <= 0 ||
      c.num_attention_heads <= 0 || c.num_key_value_heads <= 0 ||
      c.head_dim <= 0 || (c.head_dim % 2) != 0) {
    throw std::invalid_argument("MTP execution geometry unsupported");
  }
  const U32 logical_pages = (max_context + 63U) / 64U;
  const bool decoupled = allow_decoupled_kv_pool && kv_pool_pages > 0U &&
                         kv_pool_pages < logical_pages;
  const U32 physical_pages = decoupled ? kv_pool_pages : logical_pages;
  const U32 eff_kv_tokens =
      decoupled ? U32(std::min<U64>(U64(max_context), U64(physical_pages) * 64ULL))
                : max_context;
  QwenForwardMemoryPlan plan;
  const bool is_moe = c.num_experts > 0;
  U32 priming_rows =
      (c.hidden_size >= 1024)
          ? std::min<U32>(max_context, c.is_qwen4_exp ? 1024U : 256U)
          : std::min<U32>(max_context, 64U);
  if (c.is_qwen4_exp && priming_rows > 64U && c.indexer_compress_ratio > 0) {
    const U64 idx_row_bytes =
        U64(max_context / c.indexer_compress_ratio) * 4ULL;
    if (idx_row_bytes > 0ULL) {
      const U64 max_rows_for_idx = (512ULL << 20) / idx_row_bytes;
      priming_rows = std::min<U32>(
          priming_rows, U32(std::max<U64>(64ULL, max_rows_for_idx)));
    }
  }
  plan.workspace_rows = priming_rows;

  const auto add_buf = [&](std::string name, U64 bytes, bool is_state = false,
                           bool clear_reset = false) {
    const U64 aligned = std::max<U64>(16ULL, bytes);
    if (aligned > (2ULL << 30)) {
      throw std::overflow_error("MTP buffer exceeds 2 GiB Apple10 ICB limit: " +
                                name);
    }
    plan.buffers.push_back({std::move(name), aligned, is_state, clear_reset});
    if (is_state) {
      plan.state_bytes += aligned;
    } else {
      plan.workspace_bytes += aligned;
    }
    plan.largest_buffer_bytes = std::max(plan.largest_buffer_bytes, aligned);
  };

  const U64 h = U64(c.hidden_size);
  const U64 f = U64(c.intermediate_size);
  const U64 v = U64(c.vocab_size);
  const U64 q = U64(c.num_attention_heads) * U64(c.head_dim);
  const U64 kv = U64(c.num_key_value_heads) * U64(c.head_dim);
  const U64 shared_f = U64(std::max<std::int32_t>(0, c.shared_expert_intermediate_size));
  const U64 experts = c.is_qwen4_exp ? U64(c.num_experts) : 256U;
  const U64 topk = c.is_qwen4_exp ? U64(c.num_experts_per_token) : 8U;
  const U64 width = mul(h, U64(c.hc_count));
  const U64 mlp_rows = is_moe ? mul(priming_rows, topk) : U64(priming_rows);
  const U64 max_ffn = std::max(f, shared_f);
  if (c.is_qwen4_exp) {
    for (auto name : {"mtp_hyper", "mtp_hc_norm", "mtp_hc_up"})
      add_buf(name, mul(priming_rows, width) * 2);
    add_buf("mtp_hc_down", mul(priming_rows, c.hc_lowrank) * 2);
    add_buf("mtp_inject", mul(priming_rows, c.hc_count) * 2);
    const U32 ratio = c.indexer_compress_ratio, d = c.indexer_head_dim,
              nh = c.indexer_n_heads, top = c.indexer_budget / ratio;
    const bool need_mtp_qsa_index =
        ratio > 0 && d > 0 && nh > 0 &&
        ((max_context / ratio > top) || allow_decoupled_kv_pool);
    if (need_mtp_qsa_index) {
      static constexpr U64 kQsaIndexRawRingTokens = 64ULL;
      const U64 blocks = std::max<U64>(1ULL, U64(max_context / ratio));
      const U64 topk = std::max<U64>(1ULL, U64(top));
      add_buf("idx_qk", U64(priming_rows) * (nh + 1) * d * 2);
      add_buf("idx_q", U64(priming_rows) * nh * d * 2);
      add_buf("idx_scores", U64(priming_rows) * blocks * 4);
      add_buf("idx_sel", U64(priming_rows) * topk * 4);
      add_buf("idx_raw", kQsaIndexRawRingTokens * d * 2, true, true);
      add_buf("idx_pool", blocks * d * 2, true, true);
    }
  }

  add_buf("fold_tokens", mul(priming_rows, 4U));
  add_buf("chain_token", 16U);
  add_buf("embed_out", mul(mul(priming_rows, h), 2U));
  add_buf("pending_trunk_normed", mul(width, 2U), true, true);
  add_buf("chain_hidden", mul(width, 2U));
  add_buf("stem_e", mul(mul(priming_rows, h), 2U));
  add_buf("stem_h", mul(mul(priming_rows, h), 2U));
  add_buf("stem_concat", mul(mul(priming_rows, 2U * h), 2U));
  add_buf("hidden", mul(mul(priming_rows, h), 2U));
  add_buf("norm", mul(mul(priming_rows, h), 2U));
  add_buf("last_norm", mul(h, 2U));
  add_buf("query", mul(mul(priming_rows, 2U * q), 2U));
  add_buf("key", mul(mul(priming_rows, kv), 2U));
  add_buf("value", mul(mul(priming_rows, kv), 2U));
  add_buf("mixer", mul(mul(priming_rows, q), 2U));
  add_buf("delta", mul(mul(priming_rows, h), 2U));
  add_buf("gate", mul(mul(mlp_rows, std::max<U64>(1ULL, max_ffn)), 2U));
  add_buf("up", mul(mul(mlp_rows, std::max<U64>(1ULL, max_ffn)), 2U));
  add_buf("product", mul(mul(mlp_rows, std::max<U64>(1ULL, max_ffn)), 2U));
  if (is_moe) {
    add_buf("router", mul(mul(priming_rows, experts), 2U));
    add_buf("route_ids", mul(mul(priming_rows, topk), 4U));
    add_buf("route_scores", mul(mul(priming_rows, topk), 2U));
    if (c.is_qwen4_exp)
      add_buf("q4_ones", mul(mul(priming_rows, topk), 2U));
    add_buf("expert_output", mul(mul(mul(priming_rows, topk), h), 2U));
    add_buf("routed", mul(mul(priming_rows, h), 2U));
    add_buf("shared", mul(mul(priming_rows, h), 2U));
    add_buf("shared_gate", mul(priming_rows, 2U));
  }
  add_buf("logits", mul(v, 2U));
  add_buf("qkv_concat", mul(mul(priming_rows, 2U * q + 2U * kv), 2U));
  add_buf("argmax_parts", 64U * 16U);
  add_buf("rms_sq", 64U);
  add_buf("rms_moe_dummy", 16U);
  add_buf("sampled", U64(MtpForward::kMaxDraftTokens) * 8ULL);
  add_buf("compact_ids",
          U64(MtpForward::kMaxDraftTokens) * U64(kMaxGpuTopK) * 4ULL);
  add_buf("compact_scores",
          U64(MtpForward::kMaxDraftTokens) * U64(kMaxGpuTopK) * 4ULL);
  add_buf("proposal_out",
          std::max<U64>(64ULL, U64(MtpForward::kMaxDraftTokens) * 8ULL));
  const U64 max_sum_k = std::max({2U * h, width, q, max_ffn});
  add_buf("sums", mul(mul(mlp_rows, (max_sum_k + 31U) / 32U), 4U));
  add_buf("mtp_attn_pos",
          std::max<U64>(mul(priming_rows, 4U),
                        U64(MtpForward::kMaxDraftTokens) * 64ULL));
  if (c.hidden_size >= 1024) {
    constexpr U32 kMaxMtpSplitRows = 8U;
    const U32 qh_u = U32(c.num_attention_heads);
    const U32 kvh_u = U32(c.num_key_value_heads);
    const U32 hd_u = U32(c.head_dim);
    const U32 aff4_splits = (eff_kv_tokens + 511U) / 512U;
    U32 bf16_splits =
        exact_attention_split_count(eff_kv_tokens, eff_kv_tokens, 32U);
    if (c.is_qwen4_exp && !affine4_kv && eff_kv_tokens > 4U) {
      bf16_splits = std::max<U32>(bf16_splits, 8U);
    }
    const U32 max_splits = std::max(aff4_splits, bf16_splits);
    const U64 split_meta_bytes =
        mul(mul(mul(kMaxMtpSplitRows, qh_u), max_splits), 4U);
    U64 split_out_bytes =
        mul(mul(mul(mul(kMaxMtpSplitRows, qh_u), bf16_splits), hd_u), 4U);
    if (affine4_kv && hd_u == 256U) {
      const auto lo = affine4_split_scratch_layout(
          kMaxMtpSplitRows, qh_u, kvh_u, aff4_splits,
          std::numeric_limits<U64>::max());
      split_out_bytes =
          std::max(split_out_bytes, lo.q_sum_offset + lo.q_sum_bytes);
    }
    add_buf("mtp_split_max", split_meta_bytes);
    add_buf("mtp_split_sum", split_meta_bytes);
    add_buf("mtp_split_out", split_out_bytes);
  }
  add_buf("zero", 256U);

  const KvStorageFormat kv_fmt =
      affine4_kv ? KvStorageFormat::Affine4Group128 : KvStorageFormat::BFloat16;
  const U64 slab_bytes = kv_slab_bytes(
      kv_fmt, physical_pages, 64U, U32(c.num_key_value_heads), U32(c.head_dim));
  add_buf("mtp_cache_key", slab_bytes, true, false);
  add_buf("mtp_cache_value", slab_bytes, true, false);
  return plan;
}

// ---------------------------------------------------------------------------
// MtpForward::Impl
// ---------------------------------------------------------------------------

struct MtpPrefixCheckpoint::Lease {
  explicit Lease(std::shared_ptr<KvPagePool> source)
      : pool(std::move(source)), id(pool->retain_prefix()) {}
  ~Lease() {
    try {
      pool->release_prefix(id);
    } catch (...) {
    }
  }
  std::shared_ptr<KvPagePool> pool;
  std::uint64_t id;
};

const void *MtpPrefixCheckpoint::kv_allocator_id() const noexcept {
  return lease_ ? lease_->pool->shared_allocator().get() : nullptr;
}

std::uint64_t MtpPrefixCheckpoint::non_kv_bytes() const noexcept {
  // The retained lease and the cross-slot mapping each store page IDs.
  return sizeof(Lease) + pending_trunk.size() +
         2ULL * kv_pages.size() * sizeof(std::uint32_t) +
         kv_page_rope_positions.size() * sizeof(std::uint32_t);
}

class MtpForward::Impl {
public:
  struct SharedKv {
    SharedKv(const MetalContext &ctx, U32 pages, KvStorageFormat fmt,
             U32 kv_heads, U32 head_dim,
             const std::filesystem::path &libraries)
        : context(ctx),
          format(fmt),
          one_page_bytes(kv_page_bytes(fmt, 64U, kv_heads, head_dim)),
          cow_words16(kv_copy_words16_per_page(fmt, 64U, kv_heads, head_dim)),
          allocator(std::make_shared<SharedPhysicalPageAllocator>(pages)),
          key(ctx.make_buffer(kv_slab_bytes(fmt, pages, 64U, kv_heads,
                                            head_dim))),
          value(ctx.make_buffer(kv_slab_bytes(fmt, pages, 64U, kv_heads,
                                              head_dim))) {
      Encoder e(ctx, libraries, 1U,
                "p05.kv.copy.mtp.kv_cow." +
                    std::string(kv_storage_format_name(fmt)) + "." +
                    std::to_string(kv_heads) + "." + std::to_string(head_dim) +
                    "." + std::to_string(pages));
      auto &d = e.emit("attention_postprocess", "omlx_m5_kv_page_copy",
                       {.width = cow_words16}, {.width = 128U},
                       {Ref{&key, 0, key.size()},
                        Ref{&value, 0, value.size()}});
      e.profile.sampling_offset =
          e.dynamic(d, 2, words({0U, 0U, cow_words16}));
      cow_profile = e.finish(true);
    }

    void execute_cow_copy(KvPageCopy move) {
      const U32 phys = allocator->physical_pages();
      if (move.source >= phys || move.destination >= phys ||
          move.source == move.destination) {
        throw std::invalid_argument("MTP KV copy page ID outside pool");
      }
      const std::array<U32, 3> params{move.source, move.destination,
                                      cow_words16};
      std::memcpy(cow_profile.parameter_data.data() +
                      cow_profile.sampling_offset,
                  params.data(), sizeof(params));
      cow_profile.parameters.write("step", cow_profile.parameter_data);
      if (cow_profile.icb) {
        (void)context.replay_icb(*cow_profile.icb);
      } else {
        const std::array calls{
            MetalCommandInvocation{.plan = &cow_profile.plan,
                                   .bindings = cow_profile.bindings,
                                   .parameters = &cow_profile.parameters}};
        (void)context.execute_batch(calls);
      }
    }

    const MetalContext &context;
    KvStorageFormat format = KvStorageFormat::BFloat16;
    U64 one_page_bytes = 0ULL;
    U32 cow_words16 = 0U;
    std::shared_ptr<SharedPhysicalPageAllocator> allocator;
    MetalBuffer key;
    MetalBuffer value;
    Profile cow_profile;
    bool cow_had_icb = false;
    bool hibernated = false;
    U64 full_key_bytes = 0ULL;
    U64 full_val_bytes = 0ULL;
    std::mutex owners_mu;
    std::vector<Impl *> owners;
  };

  struct StepPatchOffsets {
    std::optional<U64> index_offset;
    U64 qk_rope_offset = 0; // word 4 = rows, word 9 = start_position
    std::vector<U64> attn_param_offsets{}; // word 3 = rows, word 4 = cache_start
    U64 sample_offset = 0;  // PositionSamplingRow or SampleParams
    bool qsa_use_rope_pos = false;
  };

  struct SaveTrunkProfile {
    Profile profile;
    U64 save_params_offset = 0; // word src_row_word = src_row
    U32 src_row_word = 1U;
  };

  struct PrimingProfile {
    Profile profile;
    U32 capacity = 0;
    U32 cond_mode = 0;
    bool uses_delegated_trunk = false;
    U64 embed_offset = 0;       // word 5 = tokens
    U64 stem_offset = 0;        // word 1 = rows
    bool has_trunk_slice = false;
    U64 trunk_slice_offset = 0; // word 0 = rows, word 2 = trunk_row_base
    bool has_fc_dual = false;
    U64 fc_dual_offset = 0;     // word 2 = rows
    StepPatchOffsets attn_patches{};
  };

  struct FoldOnlyProfile {
    Profile profile;
    U32 fold_rows = 0;
    U32 cond_mode = 0;
    StepPatchOffsets attn_patches{};
  };

  struct ChainProfile {
    Profile profile;
    U32 fold_rows = 0;
    U32 draft_k = 0;
    U32 cond_mode = 0;
    std::array<StepPatchOffsets, kMaxDraftTokens> steps{};
  };

  Impl(const MetalContext &ctx, const MaterializedModel &mtp_w,
       QwenModelConfig cfg, U32 max_ctx, const MaterializedWeightView &emb,
       const MaterializedWeightView &hd_w,
       const MaterializedWeightView &tgt_final_norm,
       const MetalBuffer &tgt_trunk_hidden, float tgt_norm_offset,
       const std::filesystem::path &libs, LinearNumericPolicy lin_pol, SamplingContract samp_contract,
       std::string_view kv_dtype, const QwenLayerCatalog *tgt_catalog,
       const MaterializedModel *tgt_weights,
       const MetalBuffer *shared_pf_trunk, const Impl *shared_kv_primary,
       U32 shared_kv_pages,
       std::optional<std::filesystem::path> tgt_rot_basis_path = std::nullopt,
       RopeScalingConfig rope_cfg = {}, bool allow_decoupled = false)
      : context(ctx), mtp_weights(mtp_w), config(std::move(cfg)),
        max_context(max_ctx), embedding(emb), head(hd_w),
        target_final_norm(tgt_final_norm),
        local_trunk_ref{&tgt_trunk_hidden, 0, tgt_trunk_hidden.size()},
        delegated_trunk_ref{shared_pf_trunk, 0,
                            shared_pf_trunk ? shared_pf_trunk->size() : 0},
        target_norm_offset(tgt_norm_offset), libraries(libs),
        linear_policy(lin_pol),
        sampling_contract(samp_contract),
        kv_format(parse_kv_storage_format(kv_dtype)),
        gpu_cores(nax_estimate_gpu_cores(ctx.capabilities().device_name,
                                         detail::probe_host_agx_gpu_cores())),
        rope_scaling_config(rope_cfg),
        allow_decoupled_kv_pool(allow_decoupled),
        rope_yarn_enabled(rope_cfg.mode != RopeScalingMode::off) {
    (void)sampling_contract_name(sampling_contract);
    mtp_prefix = detect_mtp_prefix(mtp_weights);

    h = U32(config.hidden_size);
    v = U32(config.vocab_size);
    q = U32(config.num_attention_heads) * U32(config.head_dim);
    kv = U32(config.num_key_value_heads) * U32(config.head_dim);
    priming_cap = std::min<U32>(max_context, 64U);

    if (embedding.parent_shape != std::vector<U64>{v, h} ||
        head.parent_shape != std::vector<U64>{v, h}) {
      throw std::invalid_argument(
          "MtpForward shared target embedding/head shape mismatch");
    }

    // Resolve stem & Layer 0 weights.
    pre_fc_norm_embedding =
        mtp_weights.parent_view(mtp_prefix + "pre_fc_norm_embedding.weight");
    pre_fc_norm_hidden =
        mtp_weights.parent_view(mtp_prefix + "pre_fc_norm_hidden.weight");
    fc_weight = resolve_module_or_weight(
        mtp_weights,
        mtp_prefix + (config.is_qwen4_exp ? "fc_embedding" : "fc"));
    if (config.is_qwen4_exp) {
      fc_hidden =
          resolve_module_or_weight(mtp_weights, mtp_prefix + "fc_hidden");
      if (fc_hidden.parent_shape != std::vector<U64>{h, h} ||
          fc_weight.parent_shape != std::vector<U64>{h, h})
        throw std::invalid_argument("invalid Qwen4 MTP stem projections");
    } else if (fc_weight.parent_shape != std::vector<U64>{h, 2ULL * h}) {
      throw std::invalid_argument("MtpForward fc shape mismatch: " +
                                  fc_weight.name);
    }

    const std::string l0 = mtp_prefix + "layers.0.";
    if (config.is_qwen4_exp) {
      for (const auto &site :
           {l0 + "attn_hyper_connection.", l0 + "mlp_hyper_connection.",
            mtp_prefix + "hyper_connection_mixer."}) {
        for (const std::string leaf :
             {"hc_norm", "input_mix_weight_down", "input_mix_weight_up",
              "block_inject_weight"}) {
          if (leaf == "block_inject_weight" &&
              site == mtp_prefix + "hyper_connection_mixer.")
            continue;
          q4_weights.emplace(
              site + leaf, resolve_module_or_weight(mtp_weights, site + leaf));
        }
      }
      for (const std::string leaf :
           {"index_qk_proj", "q_layernorm", "k_layernorm"})
        q4_weights.emplace(
            leaf, resolve_module_or_weight(mtp_weights,
                                           l0 + "self_attn.indexer." + leaf));
      mtp_final_norm =
          q4_weights.at(mtp_prefix + "hyper_connection_mixer.hc_norm");
    } else
      input_norm = mtp_weights.parent_view(l0 + "input_layernorm.weight");
    q_proj = resolve_module_or_weight(mtp_weights, l0 + "self_attn.q_proj");
    k_proj = resolve_module_or_weight(mtp_weights, l0 + "self_attn.k_proj");
    v_proj = resolve_module_or_weight(mtp_weights, l0 + "self_attn.v_proj");
    o_proj = resolve_module_or_weight(mtp_weights, l0 + "self_attn.o_proj");
    q_norm = mtp_weights.parent_view(l0 + "self_attn.q_norm.weight");
    k_norm = mtp_weights.parent_view(l0 + "self_attn.k_norm.weight");
    if (!config.is_qwen4_exp) {
      post_attn_norm =
          mtp_weights.parent_view(l0 + "post_attention_layernorm.weight");
      mtp_final_norm = mtp_weights.parent_view(mtp_prefix + "norm.weight");
    }

    moe_layer = has_module_or_weight(mtp_weights,
                                     l0 + "mlp.switch_mlp.gate_proj");
    if (moe_layer) {
      moe_router = resolve_module_or_weight(mtp_weights, l0 + "mlp.gate");
      moe_gate = resolve_module_or_weight(mtp_weights,
                                          l0 + "mlp.switch_mlp.gate_proj");
      moe_up = resolve_module_or_weight(mtp_weights,
                                        l0 + "mlp.switch_mlp.up_proj");
      moe_down = resolve_module_or_weight(mtp_weights,
                                          l0 + "mlp.switch_mlp.down_proj");
      shared_gate_proj = resolve_module_or_weight(
          mtp_weights, l0 + "mlp.shared_expert.gate_proj");
      shared_up_proj = resolve_module_or_weight(
          mtp_weights, l0 + "mlp.shared_expert.up_proj");
      shared_down_proj = resolve_module_or_weight(
          mtp_weights, l0 + "mlp.shared_expert.down_proj");
      shared_expert_gate = resolve_module_or_weight(
          mtp_weights, l0 + "mlp.shared_expert_gate");
      if (moe_gate.parent_shape.size() != 3 ||
          moe_gate.parent_shape[0] !=
              U64(config.is_qwen4_exp ? config.num_experts : 256) ||
          moe_gate.parent_shape[2] != h) {
        throw std::invalid_argument("MtpForward MoE expert gate shape invalid");
      }
      f = U32(moe_gate.parent_shape[1]);
      shared_f = U32(shared_gate_proj.row_count);
      if (!config.is_qwen4_exp) {
        config.num_experts = 256;
        config.num_experts_per_token = 8;
      }
      config.intermediate_size = std::int32_t(f);
      config.shared_expert_intermediate_size = std::int32_t(shared_f);
    } else {
      mlp_gate = resolve_module_or_weight(mtp_weights, l0 + "mlp.gate_proj");
      mlp_up = resolve_module_or_weight(mtp_weights, l0 + "mlp.up_proj");
      mlp_down = resolve_module_or_weight(mtp_weights, l0 + "mlp.down_proj");
      if (mlp_gate.parent_shape.size() != 2 || mlp_gate.in_features != h) {
        throw std::invalid_argument("MtpForward dense MLP gate shape invalid");
      }
      f = U32(mlp_gate.row_count);
      config.num_experts = 0;
      config.intermediate_size = std::int32_t(f);
    }

    // Resolve backbone norm anchors for repair_legacy_head_norms.
    const MaterializedModel *anchor_model =
        tgt_weights ? tgt_weights : &mtp_weights;
    std::optional<MaterializedWeightView> s_in, s_post, s_q, s_k;
    const MaterializedWeightView *anc_in =
        find_stage_weight(tgt_catalog, anchor_model, 0U, "input_norm", s_in);
    const MaterializedWeightView *anc_post = find_stage_weight(
        tgt_catalog, anchor_model, 0U, "post_attention_norm", s_post);
    const MaterializedWeightView *anc_q = nullptr;
    const MaterializedWeightView *anc_k = nullptr;
    if (tgt_catalog) {
      for (const auto &ls : tgt_catalog->layers()) {
        if (ls.type == LayerType::full_attention) {
          anc_q =
              find_stage_weight(tgt_catalog, anchor_model, ls.layer, "q_norm", s_q);
          anc_k =
              find_stage_weight(tgt_catalog, anchor_model, ls.layer, "k_norm", s_k);
          break;
        }
      }
    }
    norm_offsets = repair_legacy_head_norms(
        mtp_weights, mtp_prefix, config, target_norm_offset, &target_final_norm,
        anc_in, anc_post, anc_q, anc_k);

    // Allocate workspace + 1-layer KvPagePool.
    const U32 logical_pages = (max_context + 63U) / 64U;
    U32 plan_kv_pages = 0U;
    if (shared_kv_primary) {
      if (!shared_kv_primary->shared_kv || shared_kv_pages != 0U ||
          &shared_kv_primary->context != &context ||
          shared_kv_primary->kv_format != kv_format ||
          shared_kv_primary->config.num_key_value_heads !=
              config.num_key_value_heads ||
          shared_kv_primary->config.head_dim != config.head_dim ||
          shared_kv_primary->max_context != max_context ||
          shared_kv_primary->allow_decoupled_kv_pool !=
              allow_decoupled_kv_pool ||
          shared_kv_primary->rope_yarn_enabled != rope_yarn_enabled) {
        throw std::invalid_argument("MTP shared KV geometry differs");
      }
      shared_kv = shared_kv_primary->shared_kv;
      plan_kv_pages = shared_kv->allocator->physical_pages();
    } else if (shared_kv_pages != 0U) {
      if (!allow_decoupled_kv_pool && shared_kv_pages <= logical_pages) {
        throw std::invalid_argument("MTP shared KV needs spare physical pages");
      }
      if (allow_decoupled_kv_pool && shared_kv_pages < 8U) {
        throw std::invalid_argument(
            "MTP decoupled shared KV needs at least 8 physical pages");
      }
      shared_kv = std::make_shared<SharedKv>(
          context, shared_kv_pages, kv_format, U32(config.num_key_value_heads),
          U32(config.head_dim), libraries);
      plan_kv_pages = shared_kv_pages;
    } else if (allow_decoupled_kv_pool) {
      const U64 one_page_bytes = kv_page_bytes(
          kv_format, 64U, U32(config.num_key_value_heads), U32(config.head_dim));
      if (one_page_bytes > 0ULL &&
          U64(logical_pages) * one_page_bytes > (1536ULL << 20)) {
        plan_kv_pages = U32(
            std::max<U64>(64ULL, (1536ULL << 20) / one_page_bytes));
      }
    }

    const auto mem_plan = plan_mtp_forward_memory(
        config, max_context, kv_format == KvStorageFormat::Affine4Group128,
        plan_kv_pages, allow_decoupled_kv_pool);
    priming_cap = mem_plan.workspace_rows;

    for (const auto &item : mem_plan.buffers) {
      if (shared_kv && (item.name == "mtp_cache_key" ||
                        item.name == "mtp_cache_value")) {
        const auto &buffer =
            item.name == "mtp_cache_key" ? shared_kv->key : shared_kv->value;
        refs.emplace(item.name, Ref{&buffer, 0, buffer.size()});
        continue;
      }
      auto buf = std::make_unique<MetalBuffer>(context.make_buffer(item.bytes));
      refs.emplace(item.name, Ref{buf.get(), 0, item.bytes});
      if (item.clear_on_reset) {
        clear_on_reset_buffers.push_back(buf.get());
      }
      buffers.push_back(std::move(buf));
    }
    const_cast<MetalBuffer *>(get("zero").buffer)
        ->write(std::vector<std::byte>(256));
    if (config.is_qwen4_exp) {
      constexpr U64 kMtpIdxDoneBytes = 8ULL * 128ULL; // 128 B/row for T <= 8
      auto idx_done =
          std::make_unique<MetalBuffer>(context.make_buffer(kMtpIdxDoneBytes));
      idx_done->zero();
      mtp_idx_done_buf_ = Ref{idx_done.get(), 0, kMtpIdxDoneBytes};
      clear_on_reset_buffers.push_back(idx_done.get());
      buffers.push_back(std::move(idx_done));

      auto split_done =
          std::make_unique<MetalBuffer>(context.make_buffer(512ULL));
      split_done->zero();
      mtp_split_done_buf_ = Ref{split_done.get(), 0, 512ULL};
      clear_on_reset_buffers.push_back(split_done.get());
      buffers.push_back(std::move(split_done));
    }

    effective_rope_scaling_ = resolve_effective_rope_scaling(
        rope_scaling_config, 0U, U32(config.max_position_embeddings),
        max_context);
    if (rope_yarn_enabled) {
      auto yt = std::make_unique<MetalBuffer>(
          context.make_buffer(kRopeYarnTableStrideBytes));
      rope_yarn_table_ref = Ref{yt.get(), 0, kRopeYarnTableStrideBytes};
      buffers.push_back(std::move(yt));
      upload_rope_yarn_table(effective_rope_scaling_);
    }

    if (tgt_rot_basis_path.has_value() &&
        std::filesystem::is_regular_file(*tgt_rot_basis_path)) {
      spinquant_r1_cache = SpinQuantR1Cache::acquire(
          *tgt_rot_basis_path, context, libraries, get("zero"), h);
      if (spinquant_r1_cache) {
        if (spinquant_r1_cache->has_norm_final) {
          norm_offsets = repair_legacy_head_norms(
              mtp_weights, mtp_prefix, config, target_norm_offset,
              &spinquant_r1_cache->norm_final_w, anc_in, anc_post, anc_q,
              anc_k);
        }
        const U32 sq_max_rows = std::max<U32>(priming_cap, 48U);
        const U64 sq_rows_bytes = mul(mul(sq_max_rows, h), 2U);
        const U64 sq_head_bytes = mul(mul(8U, h), 2U);
        auto add_sq_buf = [&](std::string nm, U64 bytes) {
          auto b = std::make_unique<MetalBuffer>(
              context.make_private_buffer(std::max<U64>(16ULL, bytes)));
          refs.emplace(std::move(nm), Ref{b.get(), 0, bytes});
          buffers.push_back(std::move(b));
        };
        add_sq_buf("spinquant_emb_rot", sq_rows_bytes);
        add_sq_buf("spinquant_trunk_rot", sq_rows_bytes);
        add_sq_buf("spinquant_trunk_unrot", sq_rows_bytes);
        add_sq_buf("spinquant_head_rot", sq_head_bytes);
      }
    }

    if (config.is_qwen4_exp && moe_layer) {
      const auto ref = get("q4_ones");
      const std::vector<uint16_t> ones(ref.bytes / 2, 0x3f80);
      const_cast<MetalBuffer *>(ref.buffer)
          ->write(std::as_bytes(std::span(ones)));
    }
    if (shared_kv) {
      mtp_kv_pool = std::make_shared<KvPagePool>(
          context, max_context, 64U, shared_kv->allocator, kv_format);
    } else {
      const U32 pool_phys_pages =
          (allow_decoupled_kv_pool && plan_kv_pages > 0U &&
           plan_kv_pages < logical_pages)
              ? plan_kv_pages
              : logical_pages;
      mtp_kv_pool = std::make_shared<KvPagePool>(
          context, max_context, 64U, pool_phys_pages, kv_format);
    }
    if (config.is_qwen4_exp &&
        (allow_decoupled_kv_pool || mtp_kv_pool->is_physical_decoupled())) {
      mtp_kv_pool->enable_logical_table(context);
    }

    affine4_nax_ok =
        config.hidden_size >= 1024 &&
        kv_format == KvStorageFormat::Affine4Group128 &&
        affine4_kv_runtime_eligible(context, libraries,
                                    U32(config.num_attention_heads),
                                    U32(config.num_key_value_heads),
                                    U32(config.head_dim));
    flash_nax_prefill_ok =
        config.hidden_size >= 1024 &&
        flash_nax_prefill_runtime_eligible(context, libraries,
                                           U32(config.head_dim));
    split_attn_ok =
        config.hidden_size >= 1024 &&
        context.capabilities().device.is_apple10_or_newer &&
        std::filesystem::is_regular_file(
            libraries / "omlx_m5_attention_split_kv.metallib");

    // Acquire NAX caches (reusing target's cache for shared head -> 0 B head duplication!).
    bf16_nax_enabled =
        linear_policy == LinearNumericPolicy::RowExactPortableV1 &&
        bf16_nax_runtime_eligible(context, libraries);

    if (moe_layer &&
        moe_nax_runtime_eligible(context, libraries) &&
        moe_nax_weight_eligible(moe_gate, moe_up, moe_down, h, f)) {
      moe_nax_ws.allocate(context, priming_cap, h, f, buffers,
                          config.num_experts, config.num_experts_per_token);
    }

    std::vector<MaterializedWeightView> mtp_candidates{
        fc_weight, q_proj, k_proj, v_proj, o_proj};
    if (config.is_qwen4_exp) {
      mtp_candidates.push_back(fc_hidden);
      for (const auto &[key, weight] : q4_weights)
        mtp_candidates.push_back(weight);
    }
    if (moe_layer) {
      mtp_candidates.push_back(moe_router);
      mtp_candidates.push_back(shared_gate_proj);
      mtp_candidates.push_back(shared_up_proj);
      mtp_candidates.push_back(shared_down_proj);
      mtp_candidates.push_back(shared_expert_gate);
    } else {
      mtp_candidates.push_back(mlp_gate);
      mtp_candidates.push_back(mlp_up);
      mtp_candidates.push_back(mlp_down);
    }
    bool any_pretiled_mx = (head.layout == "mx_nax_tiled_bk128_v1");
    bool any_pretiled_oq = is_oq_nax_pretiled_layout(head.layout);
    bool any_fwht64 = head.has_fwht64() || (moe_layer && moe_down.has_fwht64());
    for (const auto &cw : mtp_candidates) {
      any_pretiled_mx |= (cw.layout == "mx_nax_tiled_bk128_v1");
      any_pretiled_oq |= is_oq_nax_pretiled_layout(cw.layout);
      any_fwht64 |= cw.has_fwht64();
    }

    const void *head_buf_ptr =
        head.planes.empty() ? nullptr : head.planes.front().buffer;
    bool head_is_overridden = false;
    if (tgt_weights != nullptr && head_buf_ptr != nullptr) {
      try {
        const auto orig_head = tgt_weights->parent_view(head.object_id);
        head_is_overridden =
            orig_head.planes.empty() ||
            orig_head.planes.front().buffer != head_buf_ptr;
      } catch (...) {
        head_is_overridden = true;
      }
    }
    const void *head_owner_key =
        head_is_overridden
            ? head_buf_ptr
            : (tgt_weights ? static_cast<const void *>(tgt_weights)
                           : static_cast<const void *>(&mtp_weights));
    const void *mtp_owner_key = reinterpret_cast<const void *>(
        reinterpret_cast<std::uintptr_t>(&mtp_weights) ^ 0x4D545035ULL);

    kl32_enabled = mtp_kl32_enabled() &&
                   std::filesystem::exists(libraries / "omlx_m5_row_exact.metallib");

    const std::array<MaterializedWeightView, 3> qkv_parts{q_proj, k_proj,
                                                          v_proj};

    const auto mtp_silicon_tuning = detail::resolve_silicon_tuning(context);
    if (mxfp4_nax_runtime_eligible(context, libraries) &&
        (linear_policy == LinearNumericPolicy::RowExactPortableV1 ||
         any_pretiled_mx || kl32_enabled)) {
      if (linear_policy == LinearNumericPolicy::RowExactPortableV1 ||
          head.layout == "mx_nax_tiled_bk128_v1" || kl32_enabled) {
        head_mxfp4_cache = Mxfp4NaxCache::acquire(
            head_owner_key, context, libraries, {head},
            mtp_silicon_tuning.linear_split_k_target_slices);
      }
      mtp_mxfp4_cache = nax_acquire_owner_cache<Mxfp4NaxCache>(
          mtp_owner_key, [&](Mxfp4NaxCache &c) {
            c.set_target_split_k(
                mtp_silicon_tuning.linear_split_k_target_slices);
            for (const auto &w : mtp_candidates) {
              c.register_weight(w);
            }
            c.register_concat(kMtpConcatQkvId, qkv_parts);
            c.build(context, libraries);
          });
      if ((head_mxfp4_cache && head_mxfp4_cache->active()) ||
          (mtp_mxfp4_cache && mtp_mxfp4_cache->active())) {
        const U32 max_mp = mxfp4_nax_mp(priming_cap);
        const U32 max_k = std::max({2U * h, trunk_width(), f, q, shared_f});
        const U64 f16_bytes = mul(mul(max_mp, max_k), 2U);
        const U64 rs_bytes = mul(max_mp, 4U);
        auto f16_buf = std::make_unique<MetalBuffer>(
            context.make_private_buffer(f16_bytes));
        auto rs_buf = std::make_unique<MetalBuffer>(
            context.make_private_buffer(rs_bytes));
        f16_scratch = Ref{f16_buf.get(), 0, f16_bytes};
        f16_row_scale = Ref{rs_buf.get(), 0, rs_bytes};
        buffers.push_back(std::move(f16_buf));
        buffers.push_back(std::move(rs_buf));
      }
    }

    if (affine_nax_runtime_eligible(context, libraries) &&
        (linear_policy == LinearNumericPolicy::RowExactPortableV1 ||
         any_pretiled_oq || kl32_enabled ||
         (spinquant_r1_cache && spinquant_r1_cache->nax_active()))) {
      if (linear_policy == LinearNumericPolicy::RowExactPortableV1 ||
          is_oq_nax_pretiled_layout(head.layout) || kl32_enabled) {
        head_affine_cache = AffineNaxCache::acquire(
            head_owner_key, context, libraries, get("zero"), {head},
            mtp_silicon_tuning.linear_split_k_target_slices);
      }
      mtp_affine_cache = nax_acquire_owner_cache<AffineNaxCache>(
          mtp_owner_key, [&](AffineNaxCache &c) {
            c.set_target_split_k(
                mtp_silicon_tuning.linear_split_k_target_slices);
            for (const auto &w : mtp_candidates) {
              c.register_weight(w, get("zero"));
            }
            c.register_concat(kMtpConcatQkvId, qkv_parts);
            c.build(context, libraries, get("zero"));
          });
      if ((head_affine_cache && head_affine_cache->active()) ||
          (mtp_affine_cache && mtp_affine_cache->active()) ||
          (spinquant_r1_cache && spinquant_r1_cache->nax_active())) {
        const U32 max_mp = affine_nax_mp(std::max<U32>(priming_cap, 48U));
        const U32 max_k = std::max({2U * h, trunk_width(), f, q, shared_f});
        const U64 xs_bytes = mul(mul(max_mp, std::max(1U, max_k / 64U)), 4U);
        auto xs_buf = std::make_unique<MetalBuffer>(
            context.make_private_buffer(xs_bytes));
        affine_nax_xs = Ref{xs_buf.get(), 0, xs_bytes};
        buffers.push_back(std::move(xs_buf));
      }
    }

    if (any_fwht64) {
      if (f16_scratch.buffer != nullptr) {
        fwht_scratch = f16_scratch;
      } else {
        const U32 max_k = std::max({2U * h, trunk_width(), f, q, shared_f});
        const U64 fw_bytes = mul(mul(priming_cap, max_k), 2ULL);
        auto fw_buf = std::make_unique<MetalBuffer>(
            context.make_private_buffer(fw_bytes));
        fwht_scratch = Ref{fw_buf.get(), 0, fw_bytes};
        buffers.push_back(std::move(fw_buf));
      }
    }

    if (kl32_enabled) {
      head_q5_cache = MtpQ5High1Cache::acquire(head_owner_key, context,
                                               libraries, {head},
                                               head_affine_cache.get());
      mtp_q5_cache = MtpQ5High1Cache::acquire(mtp_owner_key, context, libraries,
                                              mtp_candidates,
                                              mtp_affine_cache.get());
    }

    reset();

    // Allocate slot-1 pipe staging buffers for double-buffered async MTP priming.
    {
      const U64 pipe_tok_bytes = std::max<U64>(64ULL, mul(priming_cap, 4U));
      auto p1_tok =
          std::make_unique<MetalBuffer>(context.make_buffer(pipe_tok_bytes));
      p1_tok->zero();
      fold_tokens_pipe1_ = Ref{p1_tok.get(), 0, pipe_tok_bytes};
      buffers.push_back(std::move(p1_tok));

      auto p1_pos =
          std::make_unique<MetalBuffer>(context.make_buffer(pipe_tok_bytes));
      p1_pos->zero();
      mtp_attn_pos_pipe1_ = Ref{p1_pos.get(), 0, pipe_tok_bytes};
      buffers.push_back(std::move(p1_pos));
    }

    // Compile immutable ICB profiles once at load time (pipe slot 0 + slot 1).
    save_local_trunk = compile_save_trunk(local_trunk_ref, "local");
    save_local_trunk_pipe1 = compile_save_trunk(local_trunk_ref, "local.pipe1");
    if (delegated_trunk_ref.buffer != nullptr &&
        delegated_trunk_ref.buffer != local_trunk_ref.buffer) {
      save_delegated_trunk = compile_save_trunk(delegated_trunk_ref, "delegated");
      save_delegated_trunk_pipe1 =
          compile_save_trunk(delegated_trunk_ref, "delegated.pipe1");
    }

    const U32 local_trunk_max_rows = U32(std::min<U64>(
        priming_cap, local_trunk_ref.bytes / mul(trunk_width(), 2U)));
    for (U32 cond_mode : {0U, 1U}) {
      for (U32 cap :
           {1U, 2U, 4U, 8U, 16U, 32U, 64U, 128U, 256U, 512U, 1024U}) {
        if (cap > priming_cap) {
          break;
        }
        if (cap <= local_trunk_max_rows) {
          local_priming_profiles[cond_mode].push_back(
              compile_priming(cap, cond_mode, local_trunk_ref, false));
          local_priming_profiles_pipe1[cond_mode].push_back(compile_priming(
              cap, cond_mode, local_trunk_ref, false, fold_tokens_pipe1_,
              mtp_attn_pos_pipe1_, ".pipe1"));
        }
        if (delegated_trunk_ref.buffer != nullptr &&
            delegated_trunk_ref.buffer != local_trunk_ref.buffer) {
          delegated_priming_profiles[cond_mode].push_back(
              compile_priming(cap, cond_mode, delegated_trunk_ref, true));
          delegated_priming_profiles_pipe1[cond_mode].push_back(
              compile_priming(cap, cond_mode, delegated_trunk_ref, true,
                              fold_tokens_pipe1_, mtp_attn_pos_pipe1_, ".pipe1"));
        }
      }
      if (!local_priming_profiles[cond_mode].empty() &&
          local_priming_profiles[cond_mode].back().capacity <
              local_trunk_max_rows) {
        local_priming_profiles[cond_mode].push_back(compile_priming(
            local_trunk_max_rows, cond_mode, local_trunk_ref, false));
        local_priming_profiles_pipe1[cond_mode].push_back(compile_priming(
            local_trunk_max_rows, cond_mode, local_trunk_ref, false,
            fold_tokens_pipe1_, mtp_attn_pos_pipe1_, ".pipe1"));
      }
      if (delegated_trunk_ref.buffer != nullptr &&
          delegated_trunk_ref.buffer != local_trunk_ref.buffer &&
          (delegated_priming_profiles[cond_mode].empty() ||
           delegated_priming_profiles[cond_mode].back().capacity < priming_cap)) {
        delegated_priming_profiles[cond_mode].push_back(
            compile_priming(priming_cap, cond_mode, delegated_trunk_ref, true));
        delegated_priming_profiles_pipe1[cond_mode].push_back(compile_priming(
            priming_cap, cond_mode, delegated_trunk_ref, true,
            fold_tokens_pipe1_, mtp_attn_pos_pipe1_, ".pipe1"));
      }
    }

    for (U32 c_fold = 1U; c_fold <= kMaxFoldTokens; ++c_fold) {
      if (c_fold > max_context) {
        break;
      }
      fold_only_profiles[0][c_fold - 1U] = compile_fold_only(c_fold, 0U);
      if (c_fold == 1U) {
        fold_only_profiles[1][0] = compile_fold_only(1U, 1U);
      }
      for (U32 k_draft = 1U; k_draft <= kMaxDraftTokens; ++k_draft) {
        if (c_fold + k_draft - 1U > max_context) {
          break;
        }
        chain_profiles[0][c_fold - 1U][k_draft - 1U] =
            compile_chain(c_fold, k_draft, 0U);
        if (c_fold == 1U) {
          chain_profiles[1][0][k_draft - 1U] = compile_chain(1U, k_draft, 1U);
        }
      }
    }
    if (shared_kv) {
      std::scoped_lock lock(shared_kv->owners_mu);
      shared_kv->owners.push_back(this);
    }
  }

  ~Impl() {
    if (shared_kv) {
      std::scoped_lock lock(shared_kv->owners_mu);
      auto &v_own = shared_kv->owners;
      v_own.erase(std::remove(v_own.begin(), v_own.end(), this), v_own.end());
    }
  }

  Ref get(std::string_view name) const { return refs.at(std::string(name)); }

  Ref direct(const MaterializedWeightView &w, U64 count) const {
    if (w.format != "direct_bf16_v1" || plane(w, "data").bytes != mul(count, 2U)) {
      throw std::invalid_argument("MTP direct BF16 weight mismatch: " + w.name);
    }
    return plane(w, "data");
  }

  const TiledMxfp4Weight *find_mxfp4_nax(const MaterializedWeightView &w) const {
    if (mtp_mxfp4_cache) {
      if (const auto *tw = mtp_mxfp4_cache->find(w.object_id)) {
        return tw;
      }
    }
    if (head_mxfp4_cache && w.object_id == head.object_id &&
        w.name == head.name) {
      return head_mxfp4_cache->find(w.object_id);
    }
    return nullptr;
  }

  const TiledAffineWeight *find_affine_nax(const MaterializedWeightView &w) const {
    if (mtp_affine_cache) {
      if (const auto *tw = mtp_affine_cache->find(w.object_id)) {
        return tw;
      }
    }
    if (head_affine_cache && w.object_id == head.object_id &&
        w.name == head.name) {
      return head_affine_cache->find(w.object_id);
    }
    return nullptr;
  }

  const Ref *find_q5_high1(const MaterializedWeightView &w) const {
    if (const auto *tw = find_affine_nax(w); tw && tw->high1.buffer) {
      return &tw->high1;
    }
    if (mtp_q5_cache) {
      if (const auto *r = mtp_q5_cache->find(w.object_id)) {
        return r;
      }
    }
    if (head_q5_cache && w.object_id == head.object_id && w.name == head.name) {
      return head_q5_cache->find(w.object_id);
    }
    return nullptr;
  }

  const Ref *find_sb_tiled_fallback(const MaterializedWeightView &w) const {
    if (mtp_q5_cache) {
      if (const auto *r = mtp_q5_cache->find_sb_tiled(w.object_id)) {
        return r;
      }
    }
    if (head_q5_cache && w.object_id == head.object_id && w.name == head.name) {
      return head_q5_cache->find_sb_tiled(w.object_id);
    }
    return nullptr;
  }

  Ref affine_high_plane(const MaterializedWeightView &w, U32 bits) const {
    return bits == 3U                   ? plane(w, "nax_high1")
           : (bits == 5U || bits == 6U) ? plane(w, "nax_high2")
                                        : get("zero");
  }

  bool resolve_pretiled_mxfp4_t1(const MaterializedWeightView &w, U32 t,
                                 Ref *out_codes = nullptr,
                                 Ref *out_scales = nullptr) const {
    if (!(kl32_enabled && t == 1U && h >= 512U &&
          w.format == "mxfp4_e2m1_g32_e8m0_v1" && w.parent_shape.size() == 2U &&
          w.row_count > 0U && w.in_features >= 512U &&
          (w.in_features % 128U) == 0U)) {
      return false;
    }
    if (w.layout == "mx_nax_tiled_bk128_v1") {
      if (out_codes)
        *out_codes = plane(w, "nax_data");
      if (out_scales)
        *out_scales = plane(w, "nax_scale");
      return true;
    }
    if (const auto *tw = find_mxfp4_nax(w)) {
      const U32 exp_bn = mxfp4_nax_bn(U32(w.row_count));
      if (tw->n == w.row_count && tw->k == w.in_features && tw->bn == exp_bn) {
        if (out_codes)
          *out_codes = tw->codes;
        if (out_scales)
          *out_scales = tw->scales;
        return true;
      }
    }
    return false;
  }

  static U32 pretiled_k_flags(U32 k, bool lane_v2, bool fwht64) noexcept {
    return (k & 0x1FFFFFFFU) | (mivfp4_direct_ms_enabled() ? 0x20000000U : 0U) |
           (lane_v2 ? 0x40000000U : 0U) | (fwht64 ? 0x80000000U : 0U);
  }

  bool resolve_pretiled_affine_t1(const MaterializedWeightView &w, U32 t,
                                  Ref *out_codes = nullptr,
                                  Ref *out_high = nullptr,
                                  Ref *out_sb = nullptr,
                                  bool *out_lane_v2 = nullptr) const {
    const U32 bits = affine_nax_bits(w.format);
    const U32 min_k = is_mivfp4_bits(bits) ? 64U : 512U;
    if (!(kl32_enabled && t == 1U && bits != 0U && h >= min_k &&
          w.parent_shape.size() == 2U && w.row_count > 0U &&
          w.in_features >= min_k && (w.in_features % 64U) == 0U)) {
      return false;
    }
    const Ref *q5_h1 = (bits == 5U) ? find_q5_high1(w) : nullptr;
    if (bits == 5U && q5_h1 == nullptr) {
      return false;
    }
    const bool direct_ms = is_mivfp4_bits(bits) && mivfp4_direct_ms_enabled();
    if (const auto *tw = find_affine_nax(w)) {
      const U32 exp_bn = affine_nax_bn(U32(w.row_count));
      if (tw->n == w.row_count && tw->k == w.in_features && tw->bn == exp_bn &&
          tw->bits == bits &&
          (direct_ms ? (tw->sb.buffer != nullptr)
                     : (tw->sb_tiled.buffer != nullptr))) {
        if (out_codes)
          *out_codes = tw->codes;
        if (out_high)
          *out_high = (bits == 5U)
                          ? *q5_h1
                          : (affine_nax_has_high_plane(bits) ? tw->high2
                                                             : get("zero"));
        if (out_sb)
          *out_sb = direct_ms ? tw->sb : tw->sb_tiled;
        if (out_lane_v2)
          *out_lane_v2 = true;
        return true;
      }
    }
    if (is_oq_nax_pretiled_layout(w.layout)) {
      Ref sb_use{};
      if (direct_ms) {
        sb_use = plane(w, "nax_ms");
        if (!sb_use.buffer) {
          return false;
        }
      } else {
        const Ref *sb_tl = find_sb_tiled_fallback(w);
        if (!sb_tl || !sb_tl->buffer) {
          return false;
        }
        sb_use = *sb_tl;
      }
      if (out_codes)
        *out_codes = plane(w, "nax_codes");
      if (out_high)
        *out_high = (bits == 5U) ? *q5_h1 : affine_high_plane(w, bits);
      if (out_sb)
        *out_sb = sb_use;
      if (out_lane_v2)
        *out_lane_v2 = is_oq_nax_lane_v2_layout(w.layout);
      return true;
    }
    return false;
  }

  bool use_mxfp4_nax(const MaterializedWeightView &w) const {
    if (!f16_scratch.buffer) {
      return false;
    }
    if (w.layout == "mx_nax_tiled_bk128_v1") {
      return find_mxfp4_nax(w) != nullptr;
    }
    return linear_policy == LinearNumericPolicy::RowExactPortableV1 &&
           find_mxfp4_nax(w) != nullptr;
  }

  bool use_affine_nax(const MaterializedWeightView &w) const {
    if (!affine_nax_xs.buffer) {
      return false;
    }
    if (is_oq_nax_pretiled_layout(w.layout)) {
      return find_affine_nax(w) != nullptr;
    }
    return linear_policy == LinearNumericPolicy::RowExactPortableV1 &&
           find_affine_nax(w) != nullptr;
  }

  std::vector<std::byte> fused_norm_params(U32 n0, U32 n1, U32 n2, U32 n3,
                                           U32 k_in, U32 bits_packed,
                                           U32 sq_slot, float w_off) const {
    const U32 k_eff = k_in & 0x1FFFFFFFU;
    return words({n0, n1, n2, n3, k_in, bits_packed, sq_slot,
                  word(1.0F / float(k_eff)), word(float(config.rms_norm_eps)),
                  word(w_off)});
  }

  bool can_linear_norm_t1(const MaterializedWeightView &w, U32 n, U32 k) const {
    return w.row_count == n && w.in_features == k &&
           (resolve_pretiled_mxfp4_t1(w, 1U) ||
            resolve_pretiled_affine_t1(w, 1U));
  }

  bool can_linear_swiglu_norm_t1(const MaterializedWeightView &gate_w,
                                 const MaterializedWeightView &up_w, U32 n,
                                 U32 k) const {
    if (n >= 65536U || gate_w.padded_k != up_w.padded_k ||
        gate_w.row_count != n || gate_w.in_features != k ||
        up_w.row_count != n || up_w.in_features != k) {
      return false;
    }
    return (resolve_pretiled_mxfp4_t1(gate_w, 1U) &&
            resolve_pretiled_mxfp4_t1(up_w, 1U)) ||
           (resolve_pretiled_affine_t1(gate_w, 1U) &&
            resolve_pretiled_affine_t1(up_w, 1U));
  }

  bool try_linear_add_sq_t1(Encoder &e, const MaterializedWeightView &w, Ref x,
                            Ref hidden_io, U32 n, U32 k, U32 sq_slot) {
    if (n >= 65536U || w.row_count != n || w.in_features != k) {
      return false;
    }
    Ref mx_c{}, mx_s{};
    if (resolve_pretiled_mxfp4_t1(w, 1U, &mx_c, &mx_s)) {
      const U32 rows_per_tg = (n >= 2048U) ? 8U : 4U;
      const U32 tgs = (n + rows_per_tg - 1U) / rows_per_tg;
      const bool fwht = w.has_fwht64();
      const char *fn =
          fwht ? ((n >= 2048U)
                      ? "omlx_m5_pretiled_qmv_mxfp4_bn16_r4_fwht_add_sq_t1"
                      : "omlx_m5_pretiled_qmv_mxfp4_bn16_r2_fwht_add_sq_t1")
               : ((n >= 2048U) ? "omlx_m5_pretiled_qmv_mxfp4_bn16_r4_add_sq_t1"
                               : "omlx_m5_pretiled_qmv_mxfp4_bn16_r2_add_sq_t1");
      auto &d = e.emit("row_exact", fn, {.width = U64(tgs) * 64U},
                       {.width = 64U},
                       {x, mx_c, mx_s, hidden_io, get("rms_sq")});
      e.dynamic(d, 5,
                fused_norm_params(n, 0U, 0U, 0U,
                                  pretiled_k_flags(k, false, fwht),
                                  0U, sq_slot, 0.0F));
      e.record_weight(w, n, k, "pretiled_qmv_t1",
                      "pretiled_mxfp4_qmv_add_sq_t1_v4", {}, "legacy_route_v1",
                      {}, false, 1U);
      return true;
    }
    Ref aff_c{}, aff_h{}, aff_sb{};
    bool lane_v2 = false;
    if (resolve_pretiled_affine_t1(w, 1U, &aff_c, &aff_h, &aff_sb, &lane_v2)) {
      const U32 bits = affine_nax_bits(w.format);
      const bool fwht = w.has_fwht64();
      const U32 rows_per_tg = (n >= 2048U) ? 8U : 4U;
      const U32 tgs = (n + rows_per_tg - 1U) / rows_per_tg;
      const char *fn = "omlx_m5_pretiled_qmv_affine_add_sq_t1";
      if (bits == 40U) {
        if (!fwht)
          fn = (n >= 2048U) ? "omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r4_add_sq_t1"
                            : "omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r2_add_sq_t1";
        else if (n >= 2048U)
          fn = "omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r4_fwht_add_sq_t1";
      } else if (bits == 41U) {
        if (!fwht)
          fn = (n >= 2048U) ? "omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r4_add_sq_t1"
                            : "omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r2_add_sq_t1";
        else if (n >= 2048U)
          fn = "omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r4_fwht_add_sq_t1";
      } else if (fwht && bits == 8U && n >= 2048U) {
        fn = "omlx_m5_pretiled_qmv_affine_q8_bn16_r4_fwht_add_sq_t1";
      } else if (!fwht && n >= 2048U) {
        if (bits == 4U)
          fn = "omlx_m5_pretiled_qmv_affine_q4_bn16_r4_add_sq_t1";
        else if (bits == 5U)
          fn = "omlx_m5_pretiled_qmv_affine_q5_bn16_r4_add_sq_t1";
        else if (bits == 6U)
          fn = "omlx_m5_pretiled_qmv_affine_q6_bn16_r4_add_sq_t1";
        else if (bits == 8U)
          fn = "omlx_m5_pretiled_qmv_affine_q8_bn16_r4_add_sq_t1";
      }
      auto &d = e.emit("row_exact", fn, {.width = U64(tgs) * 64U},
                       {.width = 64U},
                       {x, aff_c, aff_h, aff_sb, hidden_io, get("rms_sq")});
      e.dynamic(d, 6,
                fused_norm_params(n, 0U, 0U, 0U,
                                  pretiled_k_flags(k, lane_v2, w.has_fwht64()),
                                  bits, sq_slot, 0.0F));
      e.record_weight(w, n, k, "pretiled_qmv_t1",
                      "pretiled_affine_qmv_add_sq_t1_v4", {}, "legacy_route_v1",
                      {}, false, 1U);
      return true;
    }
    return false;
  }

  bool try_linear_norm_t1(Encoder &e, const MaterializedWeightView &w,
                          const MaterializedWeightView &norm_w, float w_off,
                          Ref hidden_in, Ref y, U32 n, U32 k, U32 sq_slot) {
    if (w.row_count != n || w.in_features != k) {
      return false;
    }
    Ref mx_c{}, mx_s{};
    if (!w.has_fwht64() && resolve_pretiled_mxfp4_t1(w, 1U, &mx_c, &mx_s)) {
      const Ref nw_ref = direct(norm_w, k);
      const U32 rows_per_tg = (n >= 2048U) ? 8U : 4U;
      const U32 tgs = (n + rows_per_tg - 1U) / rows_per_tg;
      const char *fn =
          (n >= 65536U)  ? "omlx_m5_pretiled_qmv_mxfp4_bn32_r4_norm_t1"
          : (n >= 2048U) ? "omlx_m5_pretiled_qmv_mxfp4_bn16_r4_norm_t1"
                         : "omlx_m5_pretiled_qmv_mxfp4_bn16_r2_norm_t1";
      auto &d = e.emit("row_exact", fn, {.width = U64(tgs) * 64U},
                       {.width = 64U},
                       {hidden_in, nw_ref, get("rms_sq"), mx_c, mx_s, y});
      e.dynamic(d, 6,
                fused_norm_params(n, 0U, 0U, 0U,
                                  pretiled_k_flags(k, false, false),
                                  0U, sq_slot, w_off));
      e.record_weight(w, n, k, "pretiled_qmv_t1",
                      "pretiled_mxfp4_qmv_norm_t1_v4", {}, "legacy_route_v1",
                      {}, false, 1U);
      return true;
    }
    Ref aff_c{}, aff_h{}, aff_sb{};
    bool lane_v2 = false;
    if (resolve_pretiled_affine_t1(w, 1U, &aff_c, &aff_h, &aff_sb, &lane_v2)) {
      const Ref nw_ref = direct(norm_w, k);
      const U32 bits = affine_nax_bits(w.format);
      const bool fwht = w.has_fwht64();
      const U32 rows_per_tg = (n >= 2048U) ? 8U : 4U;
      const U32 tgs = (n + rows_per_tg - 1U) / rows_per_tg;
      const char *fn = "omlx_m5_pretiled_qmv_affine_norm_t1";
      if (bits == 40U) {
        if (!fwht)
          fn = (n >= 65536U)  ? "omlx_m5_pretiled_qmv_mivfp4_e2m1_bn32_r4_norm_t1"
               : (n >= 2048U) ? "omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r4_norm_t1"
                              : "omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r2_norm_t1";
        else if (n >= 65536U)
          fn = "omlx_m5_pretiled_qmv_mivfp4_e2m1_bn32_r4_fwht_norm_t1";
        else if (n >= 2048U)
          fn = "omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r4_fwht_norm_t1";
      } else if (bits == 41U) {
        if (!fwht)
          fn = (n >= 65536U)  ? "omlx_m5_pretiled_qmv_mivfp4_gauss_bn32_r4_norm_t1"
               : (n >= 2048U) ? "omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r4_norm_t1"
                              : "omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r2_norm_t1";
        else if (n >= 65536U)
          fn = "omlx_m5_pretiled_qmv_mivfp4_gauss_bn32_r4_fwht_norm_t1";
        else if (n >= 2048U)
          fn = "omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r4_fwht_norm_t1";
      } else if (!fwht && n >= 65536U) {
        if (bits == 4U)
          fn = "omlx_m5_pretiled_qmv_affine_q4_bn32_r4_norm_t1";
        else if (bits == 5U)
          fn = "omlx_m5_pretiled_qmv_affine_q5_bn32_r4_norm_t1";
        else if (bits == 6U)
          fn = "omlx_m5_pretiled_qmv_affine_q6_bn32_r4_norm_t1";
        else if (bits == 8U)
          fn = "omlx_m5_pretiled_qmv_affine_q8_bn32_r4_norm_t1";
      } else if (!fwht && n >= 2048U) {
        if (bits == 4U)
          fn = "omlx_m5_pretiled_qmv_affine_q4_bn16_r4_norm_t1";
        else if (bits == 5U)
          fn = "omlx_m5_pretiled_qmv_affine_q5_bn16_r4_norm_t1";
        else if (bits == 6U)
          fn = "omlx_m5_pretiled_qmv_affine_q6_bn16_r4_norm_t1";
        else if (bits == 8U)
          fn = "omlx_m5_pretiled_qmv_affine_q8_bn16_r4_norm_t1";
      }
      auto &d = e.emit(
          "row_exact", fn, {.width = U64(tgs) * 64U}, {.width = 64U},
          {hidden_in, nw_ref, get("rms_sq"), aff_c, aff_h, aff_sb, y});
      e.dynamic(d, 7,
                fused_norm_params(n, 0U, 0U, 0U,
                                  pretiled_k_flags(k, lane_v2, w.has_fwht64()),
                                  bits, sq_slot, w_off));
      e.record_weight(w, n, k, "pretiled_qmv_t1",
                      "pretiled_affine_qmv_norm_t1_v4", {}, "legacy_route_v1",
                      {}, false, 1U);
      return true;
    }
    return false;
  }

  bool try_linear_swiglu_norm_t1(Encoder &e,
                                 const MaterializedWeightView &gate_w,
                                 const MaterializedWeightView &up_w,
                                 const MaterializedWeightView &norm_w,
                                 float w_off, Ref hidden_in, Ref y, U32 n,
                                 U32 k, U32 sq_slot) {
    if (n >= 65536U || gate_w.padded_k != up_w.padded_k ||
        gate_w.row_count != n || gate_w.in_features != k ||
        up_w.row_count != n || up_w.in_features != k) {
      return false;
    }
    Ref gc{}, gs{}, uc{}, us{};
    if (!gate_w.has_fwht64() && !up_w.has_fwht64() &&
        resolve_pretiled_mxfp4_t1(gate_w, 1U, &gc, &gs) &&
        resolve_pretiled_mxfp4_t1(up_w, 1U, &uc, &us)) {
      const Ref nw_ref = direct(norm_w, k);
      const U32 rows_per_tg = (n >= 2048U) ? 8U : 4U;
      const U32 tgs = (n + rows_per_tg - 1U) / rows_per_tg;
      const char *fn =
          (n >= 2048U) ? "omlx_m5_pretiled_qmv_mxfp4_swiglu_bn16_r4_norm_t1"
                       : "omlx_m5_pretiled_qmv_mxfp4_swiglu_bn16_r2_norm_t1";
      auto &d = e.emit("row_exact", fn, {.width = U64(tgs) * 64U},
                       {.width = 64U},
                       {hidden_in, nw_ref, get("rms_sq"), gc, gs, uc, us, y});
      e.dynamic(d, 8, fused_norm_params(n, 0U, 0U, 0U, k, 0U, sq_slot, w_off));
      e.record_weight(gate_w, n, k, "pretiled_qmv_t1",
                      "pretiled_mxfp4_qmv_swiglu_norm_t1_v4", {},
                      "legacy_route_v1", {}, false, 1U);
      e.record_weight(up_w, n, k, "pretiled_qmv_t1",
                      "pretiled_mxfp4_qmv_swiglu_norm_t1_v4", {},
                      "legacy_route_v1", {}, false, 1U);
      return true;
    }
    Ref agc{}, agh{}, agsb{}, auc{}, auh{}, ausb{};
    bool g_v2 = false, u_v2 = false;
    if (resolve_pretiled_affine_t1(gate_w, 1U, &agc, &agh, &agsb, &g_v2) &&
        resolve_pretiled_affine_t1(up_w, 1U, &auc, &auh, &ausb, &u_v2) &&
        g_v2 == u_v2 && gate_w.has_fwht64() == up_w.has_fwht64()) {
      const Ref nw_ref = direct(norm_w, k);
      const U32 g_bits = affine_nax_bits(gate_w.format);
      const U32 u_bits = affine_nax_bits(up_w.format);
      const bool fwht = gate_w.has_fwht64();
      const bool miv_same = (g_bits == u_bits) && (g_bits == 40U || g_bits == 41U);
      const U32 rows_per_tg = miv_same ? 4U : ((n >= 2048U) ? 8U : 4U);
      const U32 tgs = (n + rows_per_tg - 1U) / rows_per_tg;
      const U32 packed_bits = g_bits | (u_bits << 8U);
      const char *fn = "omlx_m5_pretiled_qmv_affine_swiglu_norm_t1";
      if (miv_same) {
        if (g_bits == 40U)
          fn = fwht ? "omlx_m5_pretiled_qmv_mivfp4_e2m1_swiglu_r2_fwht_norm_t1"
                    : "omlx_m5_pretiled_qmv_mivfp4_e2m1_swiglu_r2_norm_t1";
        else
          fn = fwht ? "omlx_m5_pretiled_qmv_mivfp4_gauss_swiglu_r2_fwht_norm_t1"
                    : "omlx_m5_pretiled_qmv_mivfp4_gauss_swiglu_r2_norm_t1";
      } else if (!fwht && g_bits == u_bits && n >= 2048U) {
        if (g_bits == 4U)
          fn = "omlx_m5_pretiled_qmv_affine_swiglu_q4_r4_norm_t1";
        else if (g_bits == 5U)
          fn = "omlx_m5_pretiled_qmv_affine_swiglu_q5_r4_norm_t1";
        else if (g_bits == 6U)
          fn = "omlx_m5_pretiled_qmv_affine_swiglu_q6_r4_norm_t1";
        else if (g_bits == 8U)
          fn = "omlx_m5_pretiled_qmv_affine_swiglu_q8_r4_norm_t1";
      }
      auto &d = e.emit("row_exact", fn, {.width = U64(tgs) * 64U},
                       {.width = 64U},
                       {hidden_in, nw_ref, get("rms_sq"), agc, agh, agsb, auc,
                        auh, ausb, y});
      e.dynamic(
          d, 10,
          fused_norm_params(n, 0U, 0U, 0U,
                            pretiled_k_flags(k, g_v2, gate_w.has_fwht64()),
                            packed_bits, sq_slot, w_off));
      e.record_weight(gate_w, n, k, "pretiled_qmv_t1",
                      "pretiled_affine_qmv_swiglu_norm_t1_v4", {},
                      "legacy_route_v1", {}, false, 1U);
      e.record_weight(up_w, n, k, "pretiled_qmv_t1",
                      "pretiled_affine_qmv_swiglu_norm_t1_v4", {},
                      "legacy_route_v1", {}, false, 1U);
      return true;
    }
    return false;
  }

  bool try_linear_swiglu(Encoder &e, const MaterializedWeightView &gate_w,
                         const MaterializedWeightView &up_w, Ref x, Ref y,
                         U32 n, U32 k, std::optional<U32> explicit_t) {
    if (gate_w.padded_k != up_w.padded_k || gate_w.row_count != n ||
        gate_w.in_features != k || up_w.row_count != n ||
        up_w.in_features != k) {
      return false;
    }
    const U32 t = explicit_t.value_or(e.profile.capacity);
    if (explicit_t.has_value() && *explicit_t == 1U) {
      Ref gc{}, gs{}, uc{}, us{};
      if (!gate_w.has_fwht64() && !up_w.has_fwht64() &&
          resolve_pretiled_mxfp4_t1(gate_w, 1U, &gc, &gs) &&
          resolve_pretiled_mxfp4_t1(up_w, 1U, &uc, &us)) {
        const U32 rows_per_tg = (n >= 2048U) ? 8U : 4U;
        const U32 tgs = (n + rows_per_tg - 1U) / rows_per_tg;
        const char *fn =
            (n >= 65536U)  ? "omlx_m5_pretiled_qmv_mxfp4_swiglu_t1"
            : (n >= 2048U) ? "omlx_m5_pretiled_qmv_mxfp4_swiglu_bn16_r4_t1"
                           : "omlx_m5_pretiled_qmv_mxfp4_swiglu_bn16_r2_t1";
        auto &d = e.emit("row_exact", fn, {.width = U64(tgs) * 64U},
                         {.width = 64U}, {x, gc, gs, uc, us, y});
        e.dynamic(d, 6, words({n, k, U32(gate_w.padded_k), 1U}));
        e.record_weight(gate_w, n, k, "pretiled_qmv_t1",
                        "pretiled_mxfp4_qmv_swiglu_t1_v3", {},
                        "legacy_route_v1", {}, false, 1U);
        e.record_weight(up_w, n, k, "pretiled_qmv_t1",
                        "pretiled_mxfp4_qmv_swiglu_t1_v3", {},
                        "legacy_route_v1", {}, false, 1U);
        return true;
      }
      Ref agc{}, agh{}, agsb{}, auc{}, auh{}, ausb{};
      bool g_v2 = false, u_v2 = false;
      if (resolve_pretiled_affine_t1(gate_w, 1U, &agc, &agh, &agsb, &g_v2) &&
          resolve_pretiled_affine_t1(up_w, 1U, &auc, &auh, &ausb, &u_v2) &&
          g_v2 == u_v2 && gate_w.has_fwht64() == up_w.has_fwht64()) {
        const U32 g_bits = affine_nax_bits(gate_w.format);
        const U32 u_bits = affine_nax_bits(up_w.format);
        const bool fwht = gate_w.has_fwht64();
        const bool miv_same =
            (g_bits == u_bits) && (g_bits == 40U || g_bits == 41U) && n < 65536U;
        const U32 rows_per_tg = miv_same ? 4U : ((n >= 2048U) ? 8U : 4U);
        const U32 tgs = (n + rows_per_tg - 1U) / rows_per_tg;
        const U32 packed_bits = g_bits | (u_bits << 8U);
        const char *fn = "omlx_m5_pretiled_qmv_affine_swiglu_t1";
        if (miv_same) {
          if (g_bits == 40U) {
            fn = fwht ? "omlx_m5_pretiled_qmv_mivfp4_e2m1_swiglu_r2_fwht_t1"
                      : "omlx_m5_pretiled_qmv_mivfp4_e2m1_swiglu_r2_t1";
          } else {
            fn = fwht ? "omlx_m5_pretiled_qmv_mivfp4_gauss_swiglu_r2_fwht_t1"
                      : "omlx_m5_pretiled_qmv_mivfp4_gauss_swiglu_r2_t1";
          }
        } else if (!fwht && g_bits == u_bits && n < 65536U) {
          if (g_bits == 4U) {
            fn = (n >= 2048U) ? "omlx_m5_pretiled_qmv_affine_swiglu_q4_r4_t1"
                              : "omlx_m5_pretiled_qmv_affine_swiglu_q4_r2_t1";
          } else if (g_bits == 5U) {
            fn = (n >= 2048U) ? "omlx_m5_pretiled_qmv_affine_swiglu_q5_r4_t1"
                              : "omlx_m5_pretiled_qmv_affine_swiglu_q5_r2_t1";
          } else if (g_bits == 6U) {
            fn = (n >= 2048U) ? "omlx_m5_pretiled_qmv_affine_swiglu_q6_r4_t1"
                              : "omlx_m5_pretiled_qmv_affine_swiglu_q6_r2_t1";
          } else if (g_bits == 8U) {
            fn = (n >= 2048U) ? "omlx_m5_pretiled_qmv_affine_swiglu_q8_r4_t1"
                              : "omlx_m5_pretiled_qmv_affine_swiglu_q8_r2_t1";
          }
        }
        auto &d = e.emit("row_exact", fn, {.width = U64(tgs) * 64U},
                         {.width = 64U}, {x, agc, agh, agsb, auc, auh, ausb, y});
        e.dynamic(d, 8,
                  words({n, 1U, 0U,
                         pretiled_k_flags(k, g_v2, gate_w.has_fwht64()),
                         packed_bits}));
        e.record_weight(gate_w, n, k, "pretiled_qmv_t1",
                        "pretiled_affine_qmv_swiglu_t1_v3", {},
                        "legacy_route_v1", {}, false, 1U);
        e.record_weight(up_w, n, k, "pretiled_qmv_t1",
                        "pretiled_affine_qmv_swiglu_t1_v3", {},
                        "legacy_route_v1", {}, false, 1U);
        return true;
      }
    }
    if (gate_w.format != up_w.format ||
        gate_w.has_fwht64() != up_w.has_fwht64() ||
        (explicit_t.has_value() && t > e.profile.capacity)) {
      return false;
    }
    if (gate_w.format == "direct_bf16_v1" && bf16_nax_enabled &&
        bf16_nax_weight_eligible(gate_w, n, k) &&
        bf16_nax_weight_eligible(up_w, n, k)) {
      Ref x_in = x;
      if (gate_w.has_fwht64()) {
        detail::forward::emit_fwht64_bf16(e, x, fwht_scratch, k, explicit_t);
        x_in = fwht_scratch;
      }
      linear_bf16_nax_swiglu(e, gate_w, up_w, x_in, y, n, k, gpu_cores,
                             explicit_t);
      return true;
    }
    if (use_mxfp4_nax(gate_w) && use_mxfp4_nax(up_w)) {
      const auto *gw = find_mxfp4_nax(gate_w);
      const auto *uw = find_mxfp4_nax(up_w);
      if (gw && uw && gw->bn == 16U && uw->bn == 16U && gw->n == n &&
          gw->k == k && uw->n == n && uw->k == k &&
          gw->split_k == uw->split_k) {
        Ref x_in = x;
        if (gate_w.has_fwht64()) {
          detail::forward::emit_fwht64_bf16(e, x, fwht_scratch, k, explicit_t);
          x_in = fwht_scratch;
        }
        linear_mxfp4_nax_swiglu(e, *gw, *uw, x_in, f16_scratch, f16_row_scale,
                                y, gpu_cores, explicit_t);
        const std::string grp =
            mxfp4_nax_group(e, *gw, explicit_t, gpu_cores, true);
        e.record_weight(gate_w, n, k, "mxfp4_nax_m5_v1", "mxfp4_nax_m5_v1", {},
                        "linear_row_exact_portable_v1", grp, true, explicit_t);
        e.record_weight(up_w, n, k, "mxfp4_nax_m5_v1", "mxfp4_nax_m5_v1", {},
                        "linear_row_exact_portable_v1", grp, true, explicit_t);
        return true;
      }
    }
    if (use_affine_nax(gate_w) && use_affine_nax(up_w)) {
      const auto *gw = find_affine_nax(gate_w);
      const auto *uw = find_affine_nax(up_w);
      if (gw && uw && gw->bits == uw->bits && gw->bn == 16U && uw->bn == 16U &&
          gw->n == n && gw->k == k && uw->n == n && uw->k == k &&
          gw->split_k == uw->split_k) {
        Ref x_in = x;
        if (gate_w.has_fwht64()) {
          detail::forward::emit_fwht64_bf16(e, x, fwht_scratch, k, explicit_t);
          x_in = fwht_scratch;
        }
        linear_affine_nax_swiglu(e, *gw, *uw, x_in, affine_nax_xs, y, gpu_cores,
                                 explicit_t);
        const std::string grp =
            affine_nax_group(e, *gw, explicit_t, gpu_cores, uw->group_size);
        e.record_weight(gate_w, n, k, "affine_nax_m5_v1", "affine_nax_m5_v1",
                        {}, "linear_row_exact_portable_v1", grp, true,
                        explicit_t);
        e.record_weight(up_w, n, k, "affine_nax_m5_v1", "affine_nax_m5_v1", {},
                        "linear_row_exact_portable_v1", grp, true, explicit_t);
        return true;
      }
    }
    return false;
  }

  bool try_concat4_qkv_idx_t1(Encoder &e) {
    if (!config.is_qwen4_exp || !q4_weights.contains("index_qk_proj") ||
        !refs.contains("idx_qk")) {
      return false;
    }
    const auto &idx_w = q4_weights.at("index_qk_proj");
    const U32 idx_n =
        (config.indexer_n_heads > 0 && config.indexer_head_dim > 0)
            ? U32(config.indexer_n_heads + 1) * U32(config.indexer_head_dim)
            : 0U;
    if (idx_n == 0U || q_proj.row_count != 2U * q || k_proj.row_count != kv ||
        v_proj.row_count != kv || idx_w.row_count != idx_n ||
        q_proj.in_features != h || k_proj.in_features != h ||
        v_proj.in_features != h || idx_w.in_features != h ||
        2U * q >= 65536U || kv >= 65536U || idx_n >= 65536U ||
        q_proj.has_fwht64() || k_proj.has_fwht64() || v_proj.has_fwht64() ||
        idx_w.has_fwht64()) {
      return false;
    }
    Ref d0{}, h0{}, s0{}, d1{}, h1{}, s1{}, d2{}, h2{}, s2{}, d3{}, h3{}, s3{};
    bool lv0 = false, lv1 = false, lv2 = false, lv3 = false;
    if (!resolve_pretiled_affine_t1(q_proj, 1U, &d0, &h0, &s0, &lv0) ||
        !resolve_pretiled_affine_t1(k_proj, 1U, &d1, &h1, &s1, &lv1) ||
        !resolve_pretiled_affine_t1(v_proj, 1U, &d2, &h2, &s2, &lv2) ||
        !resolve_pretiled_affine_t1(idx_w, 1U, &d3, &h3, &s3, &lv3) || !lv0 ||
        !lv1 || !lv2 || !lv3) {
      return false;
    }
    const U32 b0 = affine_nax_bits(q_proj.format);
    const U32 b1 = affine_nax_bits(k_proj.format);
    const U32 b2 = affine_nax_bits(v_proj.format);
    const U32 b3 = affine_nax_bits(idx_w.format);
    const U32 miv_cb = mtp_mivfp4_hybrid_codebook_4(b0, b1, b2, b3);
    if (miv_cb == 0U) {
      return false;
    }
    const U32 packed_bits = b0 | (b1 << 8U) | (b2 << 16U) | (b3 << 24U);
    const bool has_q8 = (b0 == 8U || b1 == 8U || b2 == 8U || b3 == 8U);
    const bool use_r4 = ((2U * q + 2U * kv + idx_n) >= 2048U);
    const char *t128_fn =
        (use_r4 && mtp_concat4_bn16_t128_enabled(gpu_cores))
            ? mtp_mivfp4_concat4_bn16_t128_fn(miv_cb, has_q8)
            : nullptr;
    const bool use_t128 =
        (t128_fn != nullptr && has_optional_kernel("row_exact", t128_fn));
    const U32 rows_per_tg = use_t128 ? 16U : (use_r4 ? 8U : 4U);
    const U32 tptg = use_t128 ? 128U : 64U;
    const U32 tgs = ((2U * q + rows_per_tg - 1U) / rows_per_tg) +
                    2U * ((kv + rows_per_tg - 1U) / rows_per_tg) +
                    ((idx_n + rows_per_tg - 1U) / rows_per_tg);
    const char *fn = use_t128
                         ? t128_fn
                         : mtp_mivfp4_concat_t1_fn(miv_cb, /*is4=*/true, has_q8,
                                                   use_r4, /*fwht=*/false);
    auto &d = e.emit("row_exact", fn, {.width = U64(tgs) * U64(tptg)},
                     {.width = tptg},
                     {get("norm"), d0, h0, s0, d1, h1, s1, d2, h2, s2, d3, h3,
                      s3, get("query"), get("key"), get("value"),
                      get("idx_qk")});
    e.dynamic(d, 17,
              words({2U * q, kv, kv, idx_n, pretiled_k_flags(h, lv0, false),
                     packed_bits}));
    const std::array<MaterializedWeightView, 4> parts{q_proj, k_proj, v_proj,
                                                      idx_w};
    const std::array<U32, 4> part_ns{2U * q, kv, kv, idx_n};
    for (std::size_t i = 0; i < 4; ++i) {
      e.record_weight(parts[i], part_ns[i], h, "pretiled_qmv_t1",
                      "pretiled_affine_qmv_concat4_t1_v3", {},
                      "legacy_route_v1", {}, false, 1U);
    }
    return true;
  }

  bool try_concat3_qkv_t1(Encoder &e) {
    if (q_proj.row_count != 2U * q || k_proj.row_count != kv ||
        v_proj.row_count != kv || q_proj.in_features != h ||
        k_proj.in_features != h || v_proj.in_features != h ||
        2U * q >= 65536U || kv >= 65536U) {
      return false;
    }
    const std::array<MaterializedWeightView, 3> parts{q_proj, k_proj, v_proj};
    const std::array<U32, 3> part_ns{2U * q, kv, kv};
    Ref d0{}, s0{}, d1{}, s1{}, d2{}, s2{};
    if (resolve_pretiled_mxfp4_t1(q_proj, 1U, &d0, &s0) &&
        resolve_pretiled_mxfp4_t1(k_proj, 1U, &d1, &s1) &&
        resolve_pretiled_mxfp4_t1(v_proj, 1U, &d2, &s2)) {
      const bool use_r4 = ((2U * q + 2U * kv) >= 2048U);
      const U32 rows_per_tg = use_r4 ? 8U : 4U;
      const U32 tgs = ((2U * q + rows_per_tg - 1U) / rows_per_tg) +
                      2U * ((kv + rows_per_tg - 1U) / rows_per_tg);
      const char *fn = use_r4 ? "omlx_m5_pretiled_qmv_mxfp4_concat3_bn16_r4_t1"
                              : "omlx_m5_pretiled_qmv_mxfp4_concat3_bn16_r2_t1";
      auto &d = e.emit("row_exact", fn, {.width = U64(tgs) * 64U},
                       {.width = 64U},
                       {get("norm"), d0, s0, d1, s1, d2, s2, get("query"),
                        get("key"), get("value")});
      e.dynamic(d, 10, words({2U * q, kv, kv, h}));
      for (std::size_t i = 0; i < 3; ++i) {
        e.record_weight(parts[i], part_ns[i], h, "pretiled_qmv_t1",
                        "pretiled_mxfp4_qmv_concat3_t1_v3", {},
                        "legacy_route_v1", {}, false, 1U);
      }
      return true;
    }
    Ref h0{}, h1{}, h2{};
    bool lv0 = false, lv1 = false, lv2 = false;
    if (resolve_pretiled_affine_t1(q_proj, 1U, &d0, &h0, &s0, &lv0) &&
        resolve_pretiled_affine_t1(k_proj, 1U, &d1, &h1, &s1, &lv1) &&
        resolve_pretiled_affine_t1(v_proj, 1U, &d2, &h2, &s2, &lv2) &&
        lv0 == lv1 && lv1 == lv2 &&
        q_proj.has_fwht64() == k_proj.has_fwht64() &&
        k_proj.has_fwht64() == v_proj.has_fwht64()) {
      const U32 b0 = affine_nax_bits(q_proj.format);
      const U32 b1 = affine_nax_bits(k_proj.format);
      const U32 b2 = affine_nax_bits(v_proj.format);
      const U32 packed_bits = b0 | (b1 << 8U) | (b2 << 16U);
      const bool fwht = q_proj.has_fwht64();
      const U32 miv_cb = mtp_mivfp4_hybrid_codebook_3(b0, b1, b2);
      const bool use_r4 = ((2U * q + 2U * kv) >= 2048U);
      const U32 rows_per_tg = use_r4 ? 8U : 4U;
      const U32 tgs = ((2U * q + rows_per_tg - 1U) / rows_per_tg) +
                      2U * ((kv + rows_per_tg - 1U) / rows_per_tg);
      const bool all_q456 = (b0 >= 4U && b0 <= 6U) && (b1 >= 4U && b1 <= 6U) &&
                            (b2 >= 4U && b2 <= 6U);
      const char *fn = "omlx_m5_pretiled_qmv_affine_concat3_t1";
      if (miv_cb != 0U && (!fwht || use_r4)) {
        const bool has_q8 = (b0 == 8U || b1 == 8U || b2 == 8U);
        fn = mtp_mivfp4_concat_t1_fn(miv_cb, /*is4=*/false, has_q8, use_r4,
                                     fwht);
      } else if (!fwht && use_r4 && b0 == b1 && b1 == b2 &&
                 (b0 == 4U || b0 == 5U || b0 == 6U || b0 == 8U)) {
        fn = (b0 == 5U)   ? "omlx_m5_pretiled_qmv_affine_concat3_q5_r4_t1"
             : (b0 == 4U) ? "omlx_m5_pretiled_qmv_affine_concat3_q4_r4_t1"
             : (b0 == 8U) ? "omlx_m5_pretiled_qmv_affine_concat3_q8_r4_t1"
                          : "omlx_m5_pretiled_qmv_affine_concat3_q6_r4_t1";
      } else if (!fwht && all_q456) {
        fn = use_r4 ? "omlx_m5_pretiled_qmv_affine_concat3_q456_r4_t1"
                    : "omlx_m5_pretiled_qmv_affine_concat3_q456_r2_t1";
      }
      auto &d = e.emit("row_exact", fn, {.width = U64(tgs) * 64U},
                       {.width = 64U},
                       {get("norm"), d0, h0, s0, d1, h1, s1, d2, h2, s2,
                        get("query"), get("key"), get("value")});
      e.dynamic(d, 13,
                words({2U * q, kv, kv,
                       pretiled_k_flags(h, lv0, q_proj.has_fwht64()),
                       packed_bits}));
      for (std::size_t i = 0; i < 3; ++i) {
        e.record_weight(parts[i], part_ns[i], h, "pretiled_qmv_t1",
                        "pretiled_affine_qmv_concat3_t1_v3", {},
                        "legacy_route_v1", {}, false, 1U);
      }
      return true;
    }
    return false;
  }

  bool try_concat_qkv_nax(Encoder &e, std::optional<U32> explicit_t) {
    if (q_proj.has_fwht64() != k_proj.has_fwht64() ||
        k_proj.has_fwht64() != v_proj.has_fwht64()) {
      return false;
    }
    const U32 total_n = 2U * q + 2U * kv;
    const std::array<MaterializedWeightView, 3> parts{q_proj, k_proj, v_proj};
    const std::array<U32, 3> part_ns{2U * q, kv, kv};
    if (use_mxfp4_nax(q_proj) && mtp_mxfp4_cache) {
      if (const auto *tw = mtp_mxfp4_cache->find(kMtpConcatQkvId);
          tw && tw->n == total_n && tw->k == h) {
        linear_mxfp4_nax(e, *tw, get("norm"), get("qkv_concat"), f16_scratch,
                         f16_row_scale, explicit_t, gpu_cores, 0u, 0u, 0u,
                         q_proj.has_fwht64());
        const std::string grp = mxfp4_nax_group(e, *tw, explicit_t, gpu_cores);
        for (std::size_t i = 0; i < 3; ++i) {
          e.record_weight(parts[i], part_ns[i], h, "mxfp4_nax_m5_v1",
                          "mxfp4_nax_m5_v1", {}, "linear_row_exact_portable_v1",
                          grp, true, explicit_t);
        }
        return true;
      }
    }
    if (use_affine_nax(q_proj) && mtp_affine_cache) {
      if (const auto *tw = mtp_affine_cache->find(kMtpConcatQkvId);
          tw && tw->n == total_n && tw->k == h) {
        if (q_proj.has_fwht64()) {
          linear_affine_nax_fwht64(e, *tw, get("norm"), fwht_scratch,
                                   affine_nax_xs, get("qkv_concat"), explicit_t,
                                   gpu_cores);
        } else {
          linear_affine_nax(e, *tw, get("norm"), affine_nax_xs,
                            get("qkv_concat"), explicit_t, gpu_cores);
        }
        const std::string grp = affine_nax_group(e, *tw, explicit_t, gpu_cores);
        for (std::size_t i = 0; i < 3; ++i) {
          e.record_weight(parts[i], part_ns[i], h, "affine_nax_m5_v1",
                          "affine_nax_m5_v1", {},
                          "linear_row_exact_portable_v1", grp, true,
                          explicit_t);
        }
        return true;
      }
    }
    return false;
  }

  bool try_hybrid_concat4_qkv_idx_bm8(Encoder &e,
                                      std::optional<U32> explicit_t) {
    if (!config.is_qwen4_exp || !refs.contains("idx_raw") || !mtp_affine_cache) {
      return false;
    }
    const auto it = q4_weights.find("index_qk_proj");
    if (it == q4_weights.end()) {
      return false;
    }
    const MaterializedWeightView &idx_w = it->second;
    const U32 idx_n =
        U32(config.indexer_n_heads + 1) * U32(config.indexer_head_dim);
    const std::array<MaterializedWeightView, 4> parts{q_proj, k_proj, v_proj,
                                                      idx_w};
    const std::array<U32, 4> part_ns{2U * q, kv, kv, idx_n};
    const std::array<Ref, 4> outs{get("query"), get("key"), get("value"),
                                  get("idx_qk")};
    std::array<const TiledAffineWeight *, 4> tws{};
    for (std::size_t i = 0; i < 4; ++i) {
      if (parts[i].has_fwht64() || !use_affine_nax(parts[i])) {
        return false;
      }
      const auto *tw = mtp_affine_cache->find(parts[i].object_id);
      if (!tw || tw->n != part_ns[i] || tw->k != h) {
        return false;
      }
      tws[i] = tw;
    }
    if (!affine_nax_hybrid_concat4_bm8_eligible(e, tws, explicit_t, gpu_cores)) {
      return false;
    }
    linear_affine_nax_hybrid_concat4_bm8(e, tws, get("norm"), outs, explicit_t,
                                         gpu_cores);
    const std::string grp = affine_nax_hybrid_concat4_bm8_group(tws, h);
    for (std::size_t i = 0; i < 4; ++i) {
      e.record_weight(parts[i], part_ns[i], h, "affine_nax_m5_v1",
                      "affine_nax_m5_v1", {}, "linear_row_exact_portable_v1",
                      grp, true, explicit_t);
    }
    return true;
  }

  bool try_hybrid_concat3_qkv_bm8(Encoder &e, std::optional<U32> explicit_t) {
    if (!mtp_affine_cache) {
      return false;
    }
    const std::array<MaterializedWeightView, 3> parts{q_proj, k_proj, v_proj};
    const std::array<U32, 3> part_ns{2U * q, kv, kv};
    const std::array<Ref, 3> outs{get("query"), get("key"), get("value")};
    std::array<const TiledAffineWeight *, 3> tws{};
    for (std::size_t i = 0; i < 3; ++i) {
      if (parts[i].has_fwht64() || !use_affine_nax(parts[i])) {
        return false;
      }
      const auto *tw = mtp_affine_cache->find(parts[i].object_id);
      if (!tw || tw->n != part_ns[i] || tw->k != h) {
        return false;
      }
      tws[i] = tw;
    }
    if (!affine_nax_hybrid_concat4_bm8_eligible(e, tws, explicit_t, gpu_cores)) {
      return false;
    }
    linear_affine_nax_hybrid_concat4_bm8(e, tws, get("norm"), outs, explicit_t,
                                         gpu_cores);
    const std::string grp = affine_nax_hybrid_concat4_bm8_group(tws, h);
    for (std::size_t i = 0; i < 3; ++i) {
      e.record_weight(parts[i], part_ns[i], h, "affine_nax_m5_v1",
                      "affine_nax_m5_v1", {}, "linear_row_exact_portable_v1",
                      grp, true, explicit_t);
    }
    return true;
  }

  void emit_split3(Encoder &e, Ref src, Ref dst0, Ref dst1, Ref dst2, U32 n0,
                   U32 n1, U32 n2, std::optional<U32> explicit_t) {
    const U32 t = explicit_t.value_or(e.profile.capacity);
    auto &d = e.emit("qwen_forward", "omlx_m5_forward_split3_cols",
                     {.width = U64(t) * (n0 + n1 + n2)}, {.width = 128U},
                     {src, dst0, dst1, dst2});
    e.dynamic(d, 4, words({t, n0, n1, n2}),
              explicit_t.has_value() ? std::optional<U32>{}
                                     : std::optional<U32>{0U});
  }

  void emit_linear(Encoder &e, const MaterializedWeightView &w, Ref x, Ref y,
                   U32 n, U32 k, std::optional<U32> explicit_t) {
    const U32 t = explicit_t.value_or(e.profile.capacity);
    if (explicit_t.has_value() && *explicit_t == 1U && w.row_count == n &&
        w.in_features == k) {
      Ref mx_c{}, mx_s{};
      if (resolve_pretiled_mxfp4_t1(w, 1U, &mx_c, &mx_s) &&
          (!w.has_fwht64() || n < 65536U)) {
        const U32 rows_per_tg = (n >= 2048U) ? 8U : 4U;
        const U32 tgs = (n + rows_per_tg - 1U) / rows_per_tg;
        const bool fwht = w.has_fwht64();
        const char *fn =
            fwht ? ((n >= 2048U) ? "omlx_m5_pretiled_qmv_mxfp4_bn16_r4_fwht_t1"
                                 : "omlx_m5_pretiled_qmv_mxfp4_bn16_r2_fwht_t1")
                 : ((n >= 65536U)  ? "omlx_m5_pretiled_qmv_mxfp4_bn32_r4_t1"
                    : (n >= 2048U) ? "omlx_m5_pretiled_qmv_mxfp4_bn16_r4_t1"
                                   : "omlx_m5_pretiled_qmv_mxfp4_bn16_r2_t1");
        auto &d = e.emit("row_exact", fn, {.width = U64(tgs) * 64U},
                         {.width = 64U}, {x, mx_c, mx_s, y});
        e.dynamic(d, 4,
                  words({n, pretiled_k_flags(k, false, fwht),
                         U32(w.padded_k), 1U}));
        e.record_weight(w, n, k, "pretiled_qmv_t1", "pretiled_mxfp4_qmv_t1_v3",
                        {}, "legacy_route_v1", {}, false, explicit_t);
        return;
      }
      Ref aff_c{}, aff_h{}, aff_sb{};
      bool lane_v2 = false;
      if (resolve_pretiled_affine_t1(w, 1U, &aff_c, &aff_h, &aff_sb, &lane_v2)) {
        const U32 bits = affine_nax_bits(w.format);
        const bool fwht = w.has_fwht64();
        const bool q8_fwht_spec =
            lane_v2 && n < 65536U &&
            std::getenv("OMLX_M5_DISABLE_Q8_FWHT_SPEC") == nullptr;
        const bool r1_fmt_ok =
            (bits == 40U || bits == 41U || (bits == 8U && (!fwht || q8_fwht_spec)));
        U32 r_sg = (n >= 2048U) ? 4U : 2U;
        // [MODEL:Qwen4-35B-A3B] Use 1-row/SG bn16_r1 QMV on >=64-core Ultra for h<=2048 when n<=2048 to saturate 80 GPU cores
        if (config.is_qwen4_exp && config.hidden_size <= 2048 &&
            gpu_cores >= 64U && n <= 2048U && r1_fmt_ok &&
            !qwen4_index_env_enabled("OMLX_M5_DISABLE_QMV_BN16_R1") &&
            has_optional_kernel(
                "row_exact", "omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r1_t1")) {
          r_sg = 1U;
          if (const char *env_r = std::getenv("OMLX_M5_QMV_H2048_R")) {
            const int rv = std::atoi(env_r);
            if (rv == 1 || rv == 2 || rv == 4)
              r_sg = U32(rv);
          }
        }
        const U32 rows_per_tg =
            (bits == 8U && fwht && !q8_fwht_spec) ? ((n >= 2048U) ? 8U : 4U)
                                                  : (r_sg * 2U);
        const U32 tgs = (n + rows_per_tg - 1U) / rows_per_tg;
        const char *fn = "omlx_m5_pretiled_qmv_affine_t1";
        if (!fwht && bits == 4U) {
          fn = (n >= 65536U)  ? "omlx_m5_pretiled_qmv_affine_q4_bn32_r4_t1"
               : (n >= 2048U) ? "omlx_m5_pretiled_qmv_affine_q4_bn16_r4_t1"
                              : "omlx_m5_pretiled_qmv_affine_q4_bn16_r2_t1";
        } else if (!fwht && bits == 5U) {
          fn = (n >= 65536U)  ? "omlx_m5_pretiled_qmv_affine_q5_bn32_r4_t1"
               : (n >= 2048U) ? "omlx_m5_pretiled_qmv_affine_q5_bn16_r4_t1"
                              : "omlx_m5_pretiled_qmv_affine_q5_bn16_r2_t1";
        } else if (!fwht && bits == 6U) {
          fn = (n >= 65536U)  ? "omlx_m5_pretiled_qmv_affine_q6_bn32_r4_t1"
               : (n >= 2048U) ? "omlx_m5_pretiled_qmv_affine_q6_bn16_r4_t1"
                              : "omlx_m5_pretiled_qmv_affine_q6_bn16_r2_t1";
        } else if (bits == 8U) {
          if (fwht) {
            if (q8_fwht_spec) {
              fn = (r_sg == 4U)   ? "omlx_m5_pretiled_qmv_affine_q8_bn16_r4_fwht_t1"
                   : (r_sg == 2U) ? "omlx_m5_pretiled_qmv_affine_q8_bn16_r2_fwht_t1"
                                  : "omlx_m5_pretiled_qmv_affine_q8_bn16_r1_fwht_t1";
            }
          } else {
            fn = (n >= 65536U)  ? "omlx_m5_pretiled_qmv_affine_q8_bn32_r4_t1"
                 : (r_sg == 4U) ? "omlx_m5_pretiled_qmv_affine_q8_bn16_r4_t1"
                 : (r_sg == 2U) ? "omlx_m5_pretiled_qmv_affine_q8_bn16_r2_t1"
                                : "omlx_m5_pretiled_qmv_affine_q8_bn16_r1_t1";
          }
        } else if (bits == 40U) {
          if (fwht) {
            fn = (n >= 65536U)  ? "omlx_m5_pretiled_qmv_mivfp4_e2m1_bn32_r4_fwht_t1"
                 : (r_sg == 4U) ? "omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r4_fwht_t1"
                 : (r_sg == 2U) ? "omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r2_fwht_t1"
                                : "omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r1_fwht_t1";
          } else {
            fn = (n >= 65536U)  ? "omlx_m5_pretiled_qmv_mivfp4_e2m1_bn32_r4_t1"
                 : (r_sg == 4U) ? "omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r4_t1"
                 : (r_sg == 2U) ? "omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r2_t1"
                                : "omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r1_t1";
          }
        } else if (bits == 41U) {
          if (fwht) {
            fn = (n >= 65536U)  ? "omlx_m5_pretiled_qmv_mivfp4_gauss_bn32_r4_fwht_t1"
                 : (r_sg == 4U) ? "omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r4_fwht_t1"
                 : (r_sg == 2U) ? "omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r2_fwht_t1"
                                : "omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r1_fwht_t1";
          } else {
            fn = (n >= 65536U)  ? "omlx_m5_pretiled_qmv_mivfp4_gauss_bn32_r4_t1"
                 : (r_sg == 4U) ? "omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r4_t1"
                 : (r_sg == 2U) ? "omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r2_t1"
                                : "omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r1_t1";
          }
        }
        auto &d = e.emit("row_exact", fn, {.width = U64(tgs) * 64U},
                         {.width = 64U}, {x, aff_c, aff_h, aff_sb, y});
        e.dynamic(d, 5,
                  words({n, 1U, 0U, pretiled_k_flags(k, lane_v2, w.has_fwht64()),
                         bits}));
        e.record_weight(w, n, k, "pretiled_qmv_t1", "pretiled_affine_qmv_t1_v3",
                        {}, "legacy_route_v1", {}, false, explicit_t);
        return;
      }
    }
    if (use_mxfp4_nax(w)) {
      if (const auto *tw = find_mxfp4_nax(w); tw && tw->n == n && tw->k == k) {
        linear_mxfp4_nax(e, *tw, x, y, f16_scratch, f16_row_scale, explicit_t,
                         gpu_cores, 0u, 0u, 0u, w.has_fwht64());
        e.record_weight(
            w, n, k, "mxfp4_nax_m5_v1", "mxfp4_nax_m5_v1", {},
            "linear_row_exact_portable_v1",
            "mxfp4.nax.f16_bk128.n" + std::to_string(tw->bn) + ".sk" +
                std::to_string(tw->split_k) + ".v1",
            true, explicit_t);
        return;
      }
    }
    if (use_affine_nax(w)) {
      if (const auto *tw = find_affine_nax(w); tw && tw->n == n && tw->k == k) {
        if (w.has_fwht64()) {
          linear_affine_nax_fwht64(e, *tw, x, fwht_scratch, affine_nax_xs, y,
                                   explicit_t, gpu_cores);
        } else {
          linear_affine_nax(e, *tw, x, affine_nax_xs, y, explicit_t, gpu_cores);
        }
        e.record_weight(
            w, n, k, "affine_nax_m5_v1", "affine_nax_m5_v1", {},
            "linear_row_exact_portable_v1",
            affine_nax_group(e, *tw, explicit_t, gpu_cores),
            true, explicit_t);
        return;
      }
    }
    if (bf16_nax_enabled && bf16_nax_weight_eligible(w, n, k)) {
      Ref x_in = x;
      if (w.has_fwht64()) {
        detail::forward::emit_fwht64_bf16(e, x, fwht_scratch, k, explicit_t);
        x_in = fwht_scratch;
      }
      linear_bf16_nax(e, w, x_in, y, n, k, explicit_t, gpu_cores);
      return;
    }
    const auto decision = resolve_linear_route(
        w, n, k, t, context.capabilities().device, {}, linear_policy);
    Ref x_leg = x;
    if (w.has_fwht64()) {
      detail::forward::emit_fwht64_bf16(e, x, fwht_scratch, k, explicit_t);
      x_leg = fwht_scratch;
    }
    detail::forward::linear(e, w, x_leg, y, n, k, get("sums"), get("zero"),
                            decision.route, explicit_t);
    e.record_weight(w, n, k, decision.route.family, decision.source,
                    decision.fallback_reason, decision.route.numeric_contract_id,
                    decision.route.row_exact_group, decision.route.row_exact,
                    explicit_t);
  }

  void emit_norm(Encoder &e, const MaterializedWeightView &w, float w_off, Ref x,
                 Ref y, U32 rows, bool dynamic_rows) {
    auto &d = e.emit("rmsnorm_projection", "omlx_m5_rmsnorm_a16",
                     {.width = 128U, .height = rows}, {.width = 128U},
                     {x, direct(w, h), y});
    e.dynamic(d, 3,
              words({h, rows, word(float(config.rms_norm_eps)), word(w_off)}),
              dynamic_rows ? std::optional<U32>(1U) : std::nullopt);
  }

  void emit_norm_init_zero_t1(Encoder &e, const MaterializedWeightView &w,
                              float w_off, Ref x, Ref y) {
    auto &d = e.emit("rmsnorm_projection", "omlx_m5_rmsnorm_a16_init_zero_t1",
                     {.width = 128U, .height = 1U}, {.width = 128U},
                     {x, direct(w, h), y, get("rms_sq"), get("rms_moe_dummy")});
    e.dynamic(d, 5,
              words({h, 2U, word(float(config.rms_norm_eps)), word(w_off), 0U}));
  }

  void emit_add_norm(Encoder &e, const MaterializedWeightView &w, float w_off,
                     Ref x, Ref res_delta, Ref y, U32 rows, bool dynamic_rows) {
    auto &d = e.emit("rmsnorm_projection", "omlx_m5_add_rmsnorm_a16",
                     {.width = 128U, .height = rows}, {.width = 128U},
                     {x, res_delta, direct(w, h), y});
    e.dynamic(d, 4,
              words({h, rows, word(float(config.rms_norm_eps)), word(w_off)}),
              dynamic_rows ? std::optional<U32>(1U) : std::nullopt);
  }

  StepPatchOffsets emit_mtp_attention_core(Encoder &e, const Impl &sp,
                                           Ref slot_q, Ref slot_k, Ref slot_v,
                                           Ref slot_mixer, Ref attn_pos_ref,
                                           U32 rows, bool dynamic_rows,
                                           U32 unique_tag,
                                           bool idx_qk_precomputed = false,
                                           Ref custom_idx_qk = {}) {
    StepPatchOffsets patches{};
    const U32 rotary_dim = resolve_model_rotary_dim(config);
    const auto qk_params =
        words({U32(config.num_attention_heads),
               U32(config.num_key_value_heads), U32(config.head_dim),
               rotary_dim, rows, q * 2U, U32(config.head_dim * 2), kv,
               U32(config.head_dim), unique_tag,
               word(float(config.rms_norm_eps)), word(float(config.rope_theta)),
               word(norm_offsets.q_norm), word(norm_offsets.k_norm)});
    const U32 kv_cap = sp.effective_kv_capacity_tokens();
    const bool q4_logical_table =
        config.is_qwen4_exp && sp.mtp_kv_pool->has_logical_table();
    patches.qsa_use_rope_pos = q4_logical_table;
    Ref table_ref =
        q4_logical_table
            ? Ref{&sp.mtp_kv_pool->logical_table_buffer(), 0,
                  sp.mtp_kv_pool->logical_table_buffer().size()}
            : Ref{&sp.mtp_kv_pool->table_buffer(), 0,
                  sp.mtp_kv_pool->table_buffer().size()};
    const bool q4_has_idx = config.is_qwen4_exp && sp.refs.contains("idx_raw");
    const bool q4_affine = (sp.kv_format == KvStorageFormat::Affine4Group128);
    const bool q4_planar_affine = q4_affine && sp.affine4_nax_ok;
    const U32 q4_kv_mode = q4_affine ? (q4_planar_affine ? 2U : 1U) : 0U;
    const bool fuse_q4_qk_kv =
        q4_has_idx && (!sp.allow_decoupled_kv_pool || q4_logical_table) &&
        (!q4_affine || config.head_dim == 256 || config.head_dim == 128);
    if (config.is_qwen4_exp) {
      if (fuse_q4_qk_kv) {
        const auto q4_kv_params = words(
            {U32(config.num_attention_heads), U32(config.num_key_value_heads),
             U32(config.head_dim), rotary_dim, rows, q * 2U,
             U32(config.head_dim * 2), kv, U32(config.head_dim), unique_tag,
             word(float(config.rms_norm_eps)), word(float(config.rope_theta)),
             word(norm_offsets.q_norm), kv, 64U, q4_kv_mode, 0U});
        if (sp.rope_yarn_enabled && sp.rope_yarn_table_ref.buffer != nullptr) {
          auto &post = e.emit(
              "qwen_forward", "qwen4_qk_rope_kv_append_yarn",
              {.width = 64,
               .height = U64(rows) * (config.num_attention_heads +
                                      config.num_key_value_heads)},
              {.width = 64},
              {slot_q, slot_k, slot_v, direct(q_norm, U64(config.head_dim)),
               direct(k_norm, U64(config.head_dim)), sp.get("mtp_cache_key"),
               sp.get("mtp_cache_value"), table_ref, sp.rope_yarn_table_ref});
          patches.qk_rope_offset =
              e.dynamic(post, 9, q4_kv_params,
                        dynamic_rows ? std::optional<U32>{4} : std::nullopt);
        } else {
          auto &post = e.emit(
              "qwen_forward", "qwen4_qk_rope_kv_append",
              {.width = 64,
               .height = U64(rows) * (config.num_attention_heads +
                                      config.num_key_value_heads)},
              {.width = 64},
              {slot_q, slot_k, slot_v, direct(q_norm, U64(config.head_dim)),
               direct(k_norm, U64(config.head_dim)), sp.get("mtp_cache_key"),
               sp.get("mtp_cache_value"), table_ref});
          patches.qk_rope_offset =
              e.dynamic(post, 8, q4_kv_params,
                        dynamic_rows ? std::optional<U32>{4} : std::nullopt);
        }
      } else if (sp.rope_yarn_enabled &&
                 sp.rope_yarn_table_ref.buffer != nullptr) {
        auto &post = e.emit(
            "qwen_forward", "qwen4_qk_rope_yarn",
            {.width = 64,
             .height = U64(rows) * (config.num_attention_heads +
                                    config.num_key_value_heads)},
            {.width = 64},
            {slot_q, slot_k, direct(q_norm, U64(config.head_dim)),
             direct(k_norm, U64(config.head_dim)), sp.rope_yarn_table_ref});
        patches.qk_rope_offset =
            e.dynamic(post, 5, qk_params,
                      dynamic_rows ? std::optional<U32>{4} : std::nullopt);
      } else {
        auto &post = e.emit(
            "qwen_forward", "qwen4_qk_rope",
            {.width = 64,
             .height = U64(rows) * (config.num_attention_heads +
                                    config.num_key_value_heads)},
            {.width = 64},
            {slot_q, slot_k, direct(q_norm, U64(config.head_dim)),
             direct(k_norm, U64(config.head_dim))});
        patches.qk_rope_offset =
            e.dynamic(post, 4, qk_params,
                      dynamic_rows ? std::optional<U32>{4} : std::nullopt);
      }
    } else if (sp.rope_yarn_enabled) {
      auto &post = e.emit(
          "mtp_forward", "omlx_m5_mtp_qk_norm_rope_yarn",
          {.width = 32U,
           .height = U64(rows) *
                     U64(config.num_attention_heads +
                         config.num_key_value_heads)},
          {.width = 32U},
          {slot_q, slot_k, direct(q_norm, U64(config.head_dim)),
           direct(k_norm, U64(config.head_dim)), sp.rope_yarn_table_ref});
      patches.qk_rope_offset = e.dynamic(
          post, 5, qk_params,
          dynamic_rows ? std::optional<U32>(4U) : std::nullopt);
    } else {
      auto &post = e.emit(
          "mtp_forward", "omlx_m5_mtp_qk_norm_rope",
          {.width = 32U,
           .height = U64(rows) *
                     U64(config.num_attention_heads +
                         config.num_key_value_heads)},
          {.width = 32U},
          {slot_q, slot_k, direct(q_norm, U64(config.head_dim)),
           direct(k_norm, U64(config.head_dim))});
      patches.qk_rope_offset = e.dynamic(
          post, 4, qk_params,
          dynamic_rows ? std::optional<U32>(4U) : std::nullopt);
    }

    Ref gate_ref = sub(slot_q, U64(config.head_dim) * 2U);
    auto attn_params = words({U32(config.num_attention_heads),
                              U32(config.num_key_value_heads),
                              U32(config.head_dim),
                              rows,
                              unique_tag,
                              q4_logical_table ? sp.max_context : kv_cap,
                              64U,
                              sp.mtp_kv_pool->physical_pages(),
                              q * 2U,
                              U32(config.head_dim * 2),
                              kv,
                              kv,
                              q * 2U,
                              U32(config.head_dim * 2)});
    const std::optional<U32> tok_w3 =
        dynamic_rows ? std::optional<U32>(3U) : std::nullopt;
    const std::optional<U32> pos_w4 =
        dynamic_rows ? std::optional<U32>(4U) : std::nullopt;

    std::vector<std::pair<U64, U32>> raw_pos_patches;
    auto *pos_patch_ptr = dynamic_rows ? nullptr : &raw_pos_patches;

    e.clear_dynamic_parameter_cache();
    if (q4_has_idx) {
      const U32 d = config.indexer_head_dim, nh = config.indexer_n_heads;
      const auto fixed = dynamic_rows ? std::nullopt : std::optional<U32>{rows};
      const Ref idx_qk_ref =
          custom_idx_qk.buffer ? custom_idx_qk : sp.get("idx_qk");
      if (!idx_qk_precomputed) {
        emit_linear(e, q4_weights.at("index_qk_proj"), get("norm"),
                    idx_qk_ref, (nh + 1) * d, h, fixed);
      }
      patches.index_offset = emit_qwen4_index(
          e, config, sp.max_context, rows, idx_qk_ref, sp.get("idx_raw"),
          sp.get("idx_pool"), direct(q4_weights.at("q_layernorm"), d),
          direct(q4_weights.at("k_layernorm"), d), sp.get("idx_q"),
          sp.get("idx_scores"), sp.get("idx_sel"),
          dynamic_rows ? std::optional<U32>{0} : std::nullopt, std::nullopt,
          sp.rope_yarn_enabled ? sp.rope_yarn_table_ref : Ref{}, Ref{},
          q4_logical_table ? table_ref : Ref{}, Ref{}, 64U, false, false,
          Ref{}, Ref{}, false, nullptr, true, false, nullptr, Ref{}, Ref{},
          false, gpu_cores);
      if (!fuse_q4_qk_kv) {
        if (q4_planar_affine) {
          emit_paged_kv_append_affine4_g128(
              e, config, rows, slot_k, slot_v, sp.get("mtp_cache_key"),
              sp.get("mtp_cache_value"), table_ref, attn_params, tok_w3, pos_w4,
              pos_patch_ptr);
        } else {
          auto &app =
              q4_affine
                  ? e.emit("qwen_forward",
                           "omlx_m5_forward_paged_kv_append_affine4",
                           {.width = 32,
                            .height = U64(rows) * config.num_key_value_heads},
                           {.width = 32},
                           {slot_k, slot_v, sp.get("mtp_cache_key"),
                            sp.get("mtp_cache_value"), table_ref})
                  : e.emit("attention_postprocess", "omlx_m5_paged_kv_append",
                           {.width = U64(rows) * kv}, {.width = 128},
                           {slot_k, slot_v, sp.get("mtp_cache_key"),
                            sp.get("mtp_cache_value"), table_ref});
          mtp_push_unique(patches.attn_param_offsets,
                          e.dynamic(app, 5, attn_params, tok_w3, pos_w4));
        }
      }
      if (config.head_dim == 256) {
        const bool has_mtp_split = sp.refs.contains("mtp_split_max") &&
                                   sp.refs.contains("mtp_split_sum") &&
                                   sp.refs.contains("mtp_split_out");
        const auto offs = emit_qwen4_sparse_attention_hd256(
            e, config, rows, q4_kv_mode, slot_q, gate_ref,
            sp.get("mtp_cache_key"), sp.get("mtp_cache_value"), slot_mixer,
            table_ref, sp.get("idx_sel"),
            has_mtp_split ? sp.get("mtp_split_max") : Ref{},
            has_mtp_split ? sp.get("mtp_split_sum") : Ref{},
            has_mtp_split ? sp.get("mtp_split_out") : Ref{}, attn_params,
            tok_w3, pos_w4, gpu_cores, /*allow_split=*/rows <= 8U,
            has_mtp_split ? sp.mtp_split_done_buf_ : Ref{});
        for (const U64 off : offs)
          mtp_push_unique(patches.attn_param_offsets, off);
        for (const auto &[off, _] : raw_pos_patches)
          mtp_push_unique(patches.attn_param_offsets, off);
        return patches;
      }
      const U32 qsa_gqa =
          U32(config.num_attention_heads / config.num_key_value_heads);
      const U32 qsa_hptg = std::min(8U, std::max(1U, qsa_gqa));
      const U32 qsa_tgs_per_tok =
          U32(config.num_key_value_heads) *
          ((qsa_gqa + qsa_hptg - 1U) / qsa_hptg);
      auto &att = e.emit(
          "qwen_forward", "qwen4_sparse_attention",
          {.width = 32U * qsa_hptg, .height = U64(rows) * qsa_tgs_per_tok},
          {.width = 32U * qsa_hptg},
          {slot_q, gate_ref, sp.get("mtp_cache_key"), sp.get("mtp_cache_value"),
           slot_mixer, table_ref, sp.get("idx_sel")});
      mtp_push_unique(patches.attn_param_offsets,
                      e.dynamic(att, 7, attn_params, tok_w3, pos_w4));
      e.constant(
          att, 8,
          words({U32(config.indexer_compress_ratio),
                 U32(config.indexer_budget / config.indexer_compress_ratio),
                 q4_kv_mode, 0}));
      for (const auto &[off, _] : raw_pos_patches)
        mtp_push_unique(patches.attn_param_offsets, off);
      return patches;
    }
    if (sp.kv_format == KvStorageFormat::Affine4Group128 && sp.affine4_nax_ok) {
      emit_paged_kv_append_affine4_g128(
          e, config, rows, slot_k, slot_v, sp.get("mtp_cache_key"),
          sp.get("mtp_cache_value"), table_ref, attn_params, tok_w3, pos_w4,
          pos_patch_ptr);
      e.clear_dynamic_parameter_cache();
      if (dynamic_rows && rows >= 16U && config.head_dim == 256 &&
          sp.flash_nax_prefill_ok) {
        emit_paged_flash_prefill_affine4_g128(
            e, config, rows, slot_q, gate_ref, sp.get("mtp_cache_key"),
            sp.get("mtp_cache_value"), slot_mixer, table_ref, attn_pos_ref,
            std::move(attn_params));
      } else {
        const bool use_split = rows <= 8U;
        emit_paged_attention_affine4_g128(
            e, config, rows, use_split, kv_cap, kv_cap,
            sp.mtp_kv_pool->physical_pages(), slot_q, gate_ref,
            sp.get("mtp_cache_key"), sp.get("mtp_cache_value"), slot_mixer,
            table_ref, attn_pos_ref,
            use_split ? sp.get("mtp_split_max") : Ref{},
            use_split ? sp.get("mtp_split_sum") : Ref{},
            use_split ? sp.get("mtp_split_out") : Ref{}, std::move(attn_params),
            tok_w3, pos_w4, pos_patch_ptr, false);
      }
    } else if (sp.kv_format == KvStorageFormat::Affine4Group128) {
      auto &app = e.emit(
          "qwen_forward", "omlx_m5_forward_paged_kv_append_affine4",
          {.width = 32U, .height = U64(rows) * U64(config.num_key_value_heads)},
          {.width = 32U},
          {slot_k, slot_v, sp.get("mtp_cache_key"), sp.get("mtp_cache_value"),
           table_ref});
      const U64 off_app = e.dynamic(app, 5, attn_params, tok_w3, pos_w4);
      if (!dynamic_rows) {
        mtp_push_unique(patches.attn_param_offsets, off_app);
      }
      e.clear_dynamic_parameter_cache();
      auto &att = e.emit(
          "qwen_forward", "omlx_m5_forward_paged_causal_attention_affine4_exact",
          {.width = 32U, .height = U64(rows) * U64(config.num_attention_heads)},
          {.width = 32U},
          {slot_q, gate_ref, sp.get("mtp_cache_key"), sp.get("mtp_cache_value"),
           slot_mixer, table_ref});
      const U64 off_att =
          e.dynamic(att, 6, std::move(attn_params), tok_w3, pos_w4);
      if (!dynamic_rows) {
        mtp_push_unique(patches.attn_param_offsets, off_att);
      }
    } else {
      auto &app = e.emit("attention_postprocess", "omlx_m5_paged_kv_append",
                         {.width = U64(rows) * kv}, {.width = 128U},
                         {slot_k, slot_v, sp.get("mtp_cache_key"),
                          sp.get("mtp_cache_value"), table_ref});
      const U64 off_app = e.dynamic(app, 5, attn_params, tok_w3, pos_w4);
      if (!dynamic_rows) {
        mtp_push_unique(patches.attn_param_offsets, off_app);
      }
      e.clear_dynamic_parameter_cache();
      if (dynamic_rows && rows >= 16U && sp.flash_nax_prefill_ok) {
        emit_paged_flash_prefill_nax(
            e, config, rows, slot_q, gate_ref, sp.get("mtp_cache_key"),
            sp.get("mtp_cache_value"), slot_mixer, table_ref, attn_pos_ref,
            std::move(attn_params));
      } else if (sp.split_attn_ok && rows <= 8U) {
        const U32 chunk_tokens =
            exact_attention_split_chunk_tokens(kv_cap, 32U);
        const U32 splits =
            exact_attention_split_count(kv_cap, kv_cap, 32U);
        auto split_params = words({U32(config.num_attention_heads),
                                   U32(config.num_key_value_heads),
                                   U32(config.head_dim),
                                   rows,
                                   unique_tag,
                                   kv_cap,
                                   64U,
                                   sp.mtp_kv_pool->physical_pages(),
                                   q * 2U,
                                   U32(config.head_dim * 2),
                                   kv,
                                   kv,
                                   q * 2U,
                                   U32(config.head_dim * 2),
                                   splits,
                                   chunk_tokens});
        auto &partial = e.emit(
            "attention_split_kv", "omlx_m5_paged_attention_split_partial",
            {.width = U64(splits) * 32U,
             .height = U64(rows) * U64(config.num_attention_heads)},
            {.width = 32U},
            {slot_q, sp.get("mtp_cache_key"), sp.get("mtp_cache_value"),
             sp.get("mtp_split_max"), sp.get("mtp_split_sum"),
             sp.get("mtp_split_out"), table_ref});
        const U64 off_p = e.dynamic(partial, 7, split_params, tok_w3, pos_w4);
        auto &merge = e.emit(
            "attention_split_kv", "omlx_m5_paged_attention_split_merge",
            {.width = 32U,
             .height = U64(rows) * U64(config.num_attention_heads)},
            {.width = 32U},
            {gate_ref, sp.get("mtp_split_max"), sp.get("mtp_split_sum"),
             sp.get("mtp_split_out"), slot_mixer});
        const U64 off_m =
            e.dynamic(merge, 5, std::move(split_params), tok_w3, pos_w4);
        if (!dynamic_rows) {
          mtp_push_unique(patches.attn_param_offsets, off_p);
          mtp_push_unique(patches.attn_param_offsets, off_m);
        }
      } else {
        auto &att = e.emit(
            "attention_postprocess", "omlx_m5_paged_causal_attention",
            {.width = 32U,
             .height = U64(rows) * U64(config.num_attention_heads)},
            {.width = 32U},
            {slot_q, gate_ref, sp.get("mtp_cache_key"),
             sp.get("mtp_cache_value"), slot_mixer, table_ref});
        const U64 off_att =
            e.dynamic(att, 6, std::move(attn_params), tok_w3, pos_w4);
        if (!dynamic_rows) {
          mtp_push_unique(patches.attn_param_offsets, off_att);
        }
      }
    }

    for (const auto &[off, _] : raw_pos_patches) {
      mtp_push_unique(patches.attn_param_offsets, off);
    }
    return patches;
  }

#include "qwen4_mtp_ops.h"

  StepPatchOffsets emit_mtp_layer0(Encoder &e, U32 rows, bool dynamic_rows,
                                   bool defer_final_norm = false,
                                   bool *out_deferred_final_norm = nullptr,
                                   Ref custom_attn_pos = {}) {
    if (out_deferred_final_norm) {
      *out_deferred_final_norm = false;
    }
    const std::optional<U32> explicit_t =
        dynamic_rows ? std::nullopt : std::optional<U32>(rows);

    if (config.is_qwen4_exp) {
      q4_hc_read(e, mtp_prefix + "layers.0.attn_hyper_connection.", rows,
                 dynamic_rows, true);
    } else if (rows == 1U && !dynamic_rows) {
      emit_norm_init_zero_t1(e, input_norm, norm_offsets.input_layernorm,
                             get("hidden"), get("norm"));
    } else {
      emit_norm(e, input_norm, norm_offsets.input_layernorm, get("hidden"),
                get("norm"), rows, dynamic_rows);
    }

    bool fused_qkv_idx = false;
    const bool q4_has_idx = config.is_qwen4_exp && refs.contains("idx_raw");
    if (rows == 1U && !dynamic_rows && q4_has_idx &&
        std::getenv("OMLX_M5_DISABLE_QKV_IDX_CONCAT4") == nullptr &&
        try_concat4_qkv_idx_t1(e)) {
      fused_qkv_idx = true;
    } else if (rows >= 2U && rows <= 24U && q4_has_idx &&
               std::getenv("OMLX_M5_DISABLE_QKV_IDX_CONCAT4") == nullptr &&
               try_hybrid_concat4_qkv_idx_bm8(e, explicit_t)) {
      fused_qkv_idx = true;
    } else if (rows == 1U && !dynamic_rows && try_concat3_qkv_t1(e)) {
      // Q, K, V emitted in a single fused KL32 concat3 dispatch.
    } else if (rows >= 2U && rows <= 24U &&
               try_hybrid_concat3_qkv_bm8(e, explicit_t)) {
      // Q, K, V emitted directly via BM=8 hybrid NAX (0 concat_out, 0 split3).
    } else if (try_concat_qkv_nax(e, explicit_t)) {
      emit_split3(e, get("qkv_concat"), get("query"), get("key"), get("value"),
                  2U * q, kv, kv, explicit_t);
    } else {
      emit_linear(e, q_proj, get("norm"), get("query"), 2U * q, h, explicit_t);
      emit_linear(e, k_proj, get("norm"), get("key"), kv, h, explicit_t);
      emit_linear(e, v_proj, get("norm"), get("value"), kv, h, explicit_t);
    }

    Ref attn_pos_ref =
        custom_attn_pos.buffer ? custom_attn_pos : get("mtp_attn_pos");
    StepPatchOffsets patches =
        emit_mtp_attention_core(e, *this, get("query"), get("key"),
                                get("value"), get("mixer"), attn_pos_ref, rows,
                                dynamic_rows, 0U, fused_qkv_idx);

    if (!moe_layer && rows == 1U && !dynamic_rows &&
        can_linear_swiglu_norm_t1(mlp_gate, mlp_up, f, h) &&
        try_linear_add_sq_t1(e, o_proj, get("mixer"), get("hidden"), h, q,
                             0U)) {
      (void)try_linear_swiglu_norm_t1(
          e, mlp_gate, mlp_up, post_attn_norm,
          norm_offsets.post_attention_layernorm, get("hidden"), get("product"),
          f, h, 0U);
      if (defer_final_norm && can_linear_norm_t1(head, v, h) &&
          try_linear_add_sq_t1(e, mlp_down, get("product"), get("hidden"), h, f,
                               1U)) {
        if (out_deferred_final_norm) {
          *out_deferred_final_norm = true;
        }
        return patches;
      }
      emit_linear(e, mlp_down, get("product"), get("delta"), h, f, 1U);
      emit_add_norm(e, mtp_final_norm, norm_offsets.final_norm, get("hidden"),
                    get("delta"), get("norm"), 1U, false);
      return patches;
    }

    emit_linear(e, o_proj, get("mixer"), get("delta"), h, q, explicit_t);
    if (config.is_qwen4_exp) {
      q4_write(e, rows, dynamic_rows);
      q4_hc_read(e, mtp_prefix + "layers.0.mlp_hyper_connection.", rows,
                 dynamic_rows, true);
    } else
      emit_add_norm(e, post_attn_norm, norm_offsets.post_attention_layernorm,
                    get("hidden"), get("delta"), get("norm"), rows,
                    dynamic_rows);

    // Layer 0 MLP (dense or MoE) + final mtp.norm -> get("norm")[0..rows-1, h].
    if (!moe_layer) {
      if (!try_linear_swiglu(e, mlp_gate, mlp_up, get("norm"), get("product"),
                             f, h, explicit_t)) {
        emit_linear(e, mlp_gate, get("norm"), get("gate"), f, h, explicit_t);
        emit_linear(e, mlp_up, get("norm"), get("up"), f, h, explicit_t);
        auto &sw = e.emit("mlp", "omlx_m5_swiglu_a16",
                          {.width = 32U, .height = U64(rows) * (f / 32U)},
                          {.width = 32U},
                          {get("gate"), get("up"), get("product")});
        if (dynamic_rows) {
          e.dynamic(sw, 3, words({rows, f, f / 32U, 0U}), 0U, {}, 1U);
        } else {
          e.dynamic(sw, 3, words({rows, f, f / 32U, 0U}));
        }
      }
      emit_linear(e, mlp_down, get("product"), get("delta"), h, f, explicit_t);
    } else {
      emit_moe_mlp(e, rows, dynamic_rows, explicit_t);
    }

    if (config.is_qwen4_exp) {
      q4_write(e, rows, dynamic_rows);
      q4_hc_read(e, mtp_prefix + "hyper_connection_mixer.", rows, dynamic_rows,
                 false);
      return patches;
    }
    emit_add_norm(e, mtp_final_norm, norm_offsets.final_norm, get("hidden"),
                  get("delta"), get("norm"), rows, dynamic_rows);
    return patches;
  }

  void emit_moe_mlp(Encoder &e, U32 rows, bool dynamic_rows,
                    std::optional<U32> explicit_t) {
    const std::optional<U32> tok_w0 =
        dynamic_rows ? std::optional<U32>(0U) : std::nullopt;
    const std::optional<U32> tok_w5 =
        dynamic_rows ? std::optional<U32>(5U) : std::nullopt;

    const U32 experts = config.num_experts, top = config.num_experts_per_token;
    if (moe_gate.has_fwht64() != moe_up.has_fwht64()) {
      throw std::invalid_argument(
          "MTP MoE gate_proj and up_proj must share identical fwht64 state");
    }
    const std::optional<U32> m9_explicit_t =
        dynamic_rows ? std::nullopt : std::optional<U32>{rows};
    const U32 m9_max_rows = dynamic_rows ? 24U : 0U;
    if (config.is_qwen4_exp && rows >= 1U && rows <= 24U &&
        !shared_expert_gate.planes.empty() &&
        can_moe9_mivfp4(moe_nax_ws, moe_gate, moe_up, moe_down,
                        shared_gate_proj, shared_up_proj, shared_down_proj,
                        mtp_affine_cache.get(), rows, h, f, shared_f, top,
                        experts, get("expert_output"), m9_max_rows)) {
      if (!moe_gate.has_fwht64() &&
          emit_moe9_mivfp4_fused_all_bt(
              e, moe_nax_ws, moe_router, &shared_expert_gate, moe_gate, moe_up,
              moe_down, shared_gate_proj, shared_up_proj, shared_down_proj,
              mtp_affine_cache.get(), get("norm"), get("zero"), get("router"),
              get("route_ids"), get("route_scores"), get("shared_gate"),
              get("delta"), moe_nax_ws.fused_sync, rows, h, f, top, experts,
              config.norm_topk_prob, /*qwen4_round=*/true, /*layer_slot=*/0U,
              gpu_cores, m9_explicit_t, get("expert_output"))) {
        return;
      }
      bool fused_sgate = false;
      if (!emit_moe9_router_qwen4_fused_bt(
              e, moe_router, &shared_expert_gate, mtp_affine_cache.get(),
              get("norm"), get("zero"), get("router"), get("route_ids"),
              get("route_scores"), get("shared_gate"), moe_nax_ws.router_done,
              rows, h, experts, top, config.norm_topk_prob, 0U, m9_explicit_t,
              &fused_sgate)) {
        emit_linear(e, moe_router, get("norm"), get("router"), experts, h,
                    explicit_t);
        auto &rt = e.emit("qwen_forward", "qwen4_router",
                          {.width = 32, .height = rows}, {.width = 32},
                          {get("router"), get("route_ids"),
                           get("route_scores")});
        e.dynamic(rt, 3,
                  words({rows, experts, top, U32(config.norm_topk_prob)}),
                  tok_w0);
      }
      if (!fused_sgate) {
        emit_linear(e, shared_expert_gate, get("norm"), get("shared_gate"), 1U,
                    h, explicit_t);
      }
      Ref m9_in = get("norm");
      if (moe_gate.has_fwht64()) {
        detail::forward::emit_fwht64_bf16(e, get("norm"), fwht_scratch, h,
                                          explicit_t);
        m9_in = fwht_scratch;
      }
      if (emit_moe9_mivfp4_fused_ffn_bt(
              e, moe_nax_ws, moe_gate, moe_up, moe_down, shared_gate_proj,
              shared_up_proj, shared_down_proj, mtp_affine_cache.get(), m9_in,
              get("route_ids"), get("route_scores"), get("shared_gate"),
              get("delta"), moe_nax_ws.fused_sync, rows, h, f,
              /*layer_slot=*/0U, gpu_cores, m9_explicit_t, Ref{}, Ref{}, 0u,
              /*fuse_add_sq=*/false, top, experts, /*qwen4_round=*/true,
              get("expert_output")) ||
          emit_moe9_mivfp4_bt(
              e, moe_nax_ws, moe_gate, moe_up, moe_down, shared_gate_proj,
              shared_up_proj, shared_down_proj, mtp_affine_cache.get(), m9_in,
              get("route_ids"), get("route_scores"), get("shared_gate"),
              get("delta"), rows, h, f, m9_explicit_t, Ref{}, Ref{}, 0u,
              /*fuse_add_sq=*/false, top, experts, /*qwen4_round=*/true,
              get("expert_output"), m9_max_rows)) {
        return;
      }
    }
    if (config.is_qwen4_exp && rows >= 1U && rows <= 24U &&
        !shared_expert_gate.planes.empty() &&
        can_qwen4_moe_oq_bt(moe_gate, moe_up, moe_down, shared_gate_proj,
                            shared_up_proj, shared_down_proj,
                            mtp_affine_cache.get(), rows, h, f, shared_f, top,
                            experts, get("product"), get("gate"),
                            m9_max_rows)) {
      bool fused_sgate = false;
      if (!(moe_nax_ws.router_done.buffer != nullptr &&
            emit_moe9_router_qwen4_fused_bt(
                e, moe_router, &shared_expert_gate, mtp_affine_cache.get(),
                get("norm"), get("zero"), get("router"), get("route_ids"),
                get("route_scores"), get("shared_gate"), moe_nax_ws.router_done,
                rows, h, experts, top, config.norm_topk_prob, 0U, m9_explicit_t,
                &fused_sgate))) {
        emit_linear(e, moe_router, get("norm"), get("router"), experts, h,
                    explicit_t);
        auto &rt = e.emit("qwen_forward", "qwen4_router",
                          {.width = 32, .height = rows}, {.width = 32},
                          {get("router"), get("route_ids"),
                           get("route_scores")});
        e.dynamic(rt, 3,
                  words({rows, experts, top, U32(config.norm_topk_prob)}),
                  tok_w0);
      }
      if (!fused_sgate) {
        emit_linear(e, shared_expert_gate, get("norm"), get("shared_gate"), 1U,
                    h, explicit_t);
      }
      Ref sw_in = get("norm");
      if (moe_gate.has_fwht64()) {
        detail::forward::emit_fwht64_bf16(e, get("norm"), fwht_scratch, h,
                                          explicit_t);
        sw_in = fwht_scratch;
      }
      if (emit_qwen4_moe_oq_bt(
              e, moe_gate, moe_up, moe_down, shared_gate_proj, shared_up_proj,
              shared_down_proj, mtp_affine_cache.get(), sw_in, get("route_ids"),
              get("route_scores"), get("shared_gate"), get("product"),
              get("gate"), get("delta"), rows, h, f, shared_f, top, experts,
              m9_explicit_t, m9_max_rows)) {
        return;
      }
    }
    emit_linear(e, moe_router, get("norm"), get("router"), experts, h,
                explicit_t);

    Ref moe_in = get("norm");
    if (moe_gate.has_fwht64()) {
      detail::forward::emit_fwht64_bf16(e, get("norm"), fwht_scratch, h,
                                        explicit_t);
      moe_in = fwht_scratch;
    }

    bool handled = false;
    bool wrote_expert_output = false;
    if (config.is_qwen4_exp) {
      auto &rt = e.emit("qwen_forward", "qwen4_router",
                        {.width = 32, .height = rows}, {.width = 32},
                        {get("router"), get("route_ids"), get("route_scores")});
      e.dynamic(rt, 3, words({rows, experts, top, U32(config.norm_topk_prob)}),
                tok_w0);
    }
    if (moe_nax_ws.active &&
        emit_moe_nax_ffn(
            e, moe_nax_ws, moe_gate, moe_up, moe_down, moe_in, get("route_ids"),
            config.is_qwen4_exp ? get("q4_ones") : get("route_scores"),
            get("expert_output"), get("routed"), rows, h, f, top, experts,
            gpu_cores, explicit_t, config.is_qwen4_exp ? Ref{} : get("router"),
            /*emit_reduce=*/false)) {
      handled = true;
      wrote_expert_output = true;
    }
    if (!handled && config.is_qwen4_exp) {
      if (is_moe_mivfp4_colocated_pair(moe_gate, moe_up)) {
        const std::string up_tag =
            std::string((moe_gate.format == "mivfp4_e2m1_g64_s16_v1") ? "e2m1"
                                                                      : "gauss") +
            "_coloc";
        const auto up_params =
            words({experts, top, f, h, U32(moe_gate.padded_k), rows, 0U, 0U});
        const Ref gw_c = moe_mivfp4_codes_plane(moe_gate);
        const Ref gw_ms = moe_mivfp4_ms_plane(moe_gate);
        auto &d1 = e.emit(
            "moe", "omlx_m5_mivfp4_" + up_tag + "_moe_w4a16_swiglu_grouped",
            {.width = U64(rows) * top * ((f + 15U) / 16U) * 128U},
            {.width = 128U},
            {moe_in, get("route_ids"), gw_c, gw_ms, gw_c, gw_ms,
             get("product")});
        e.dynamic(d1, 7, up_params, tok_w5);
        if (moe_down.has_fwht64()) {
          detail::forward::emit_fwht64_bf16(e, get("product"), get("product"),
                                            f, explicit_t, top);
        }
        auto dn_name =
            detail::forward::select_grouped_expert_kernel(moe_down.format);
        if (is_moe_mivfp4_pretiled_layout(moe_down.layout)) {
          dn_name.insert(dn_name.find("_moe_w4a16_"), "_pretiled");
        }
        const auto dn_params =
            words({experts, top, h, f, U32(moe_down.padded_k), rows, 1U, 1U});
        auto &d2 = e.emit(
            "moe", dn_name,
            {.width = U64(rows) * top * ((h + 3U) / 4U) * 128U},
            {.width = 128U},
            {get("product"), get("route_ids"), get("q4_ones"),
             moe_mivfp4_codes_plane(moe_down), moe_mivfp4_ms_plane(moe_down),
             get("expert_output")});
        e.dynamic(d2, 6, dn_params, tok_w5);
      } else {
        q4_moe_fallback(e, moe_in, rows, dynamic_rows, explicit_t);
      }
      handled = true;
      wrote_expert_output = true;
    }
    if (!handled) {
      auto &rt = e.emit("qwen_forward", "omlx_m5_forward_router_top8_logits",
                        {.width = 32U, .height = rows}, {.width = 32U},
                        {get("router"), get("route_ids"), get("route_scores")});
      e.dynamic(rt, 3, words({rows, 256U}), tok_w0);
    }
    if (!handled && moe_gate.format == "mxfp4_e2m1_g32_e8m0_v1" &&
        moe_down.format == "mxfp4_e2m1_g32_e8m0_v1") {
      const auto up_params =
          words({256U, 8U, f, h, U32(moe_gate.padded_k), rows, 0U, 0U});
      const auto down_params =
          words({256U, 8U, h, f, U32(moe_down.padded_k), rows, 1U, 1U});
      auto &d1 = e.emit("moe", "omlx_m5_mxfp4_moe_w4a16_swiglu_grouped",
                        {.width = U64(rows) * 8U * ((f + 3U) / 4U) * 128U},
                        {.width = 128U},
                        {moe_in, get("route_ids"), plane(moe_gate, "data"),
                         plane(moe_gate, "scale"), plane(moe_up, "data"),
                         plane(moe_up, "scale"), get("product")});
      e.dynamic(d1, 7, up_params, tok_w5);
      if (moe_down.has_fwht64()) {
        detail::forward::emit_fwht64_bf16(e, get("product"), get("product"), f,
                                          explicit_t, 8U);
      }
      auto &d2 = e.emit("moe", "omlx_m5_mxfp4_moe_w4a16_down_reduce",
                        {.width = U64(rows) * ((h + 7U) / 8U) * 256U},
                        {.width = 256U},
                        {get("product"), get("route_ids"), get("route_scores"),
                         plane(moe_down, "data"), plane(moe_down, "scale"),
                         get("routed")});
      e.dynamic(d2, 6, down_params, tok_w5);
      handled = true;
    }
    const bool mtp_coloc_miv = is_moe_mivfp4_colocated_pair(moe_gate, moe_up);
    if (!handled && is_moe_mivfp4_format(moe_gate.format) &&
        is_moe_mivfp4_format(moe_down.format) &&
        moe_gate.format == moe_up.format &&
        (mtp_coloc_miv ||
         (moe_gate.layout == moe_up.layout &&
          (is_moe_mivfp4_untiled_layout(moe_gate.layout) ||
           is_moe_mivfp4_pretiled_layout(moe_gate.layout)))) &&
        (is_moe_mivfp4_untiled_layout(moe_down.layout) ||
         is_moe_mivfp4_pretiled_layout(moe_down.layout))) {
      const std::string up_tag =
          std::string((moe_gate.format == "mivfp4_e2m1_g64_s16_v1") ? "e2m1"
                                                                    : "gauss") +
          (mtp_coloc_miv
               ? "_coloc"
               : (is_moe_mivfp4_pretiled_layout(moe_gate.layout) ? "_pretiled"
                                                                 : ""));
      const std::string down_tag =
          std::string((moe_down.format == "mivfp4_e2m1_g64_s16_v1") ? "e2m1"
                                                                    : "gauss") +
          (is_moe_mivfp4_pretiled_layout(moe_down.layout) ? "_pretiled" : "");
      const auto up_params =
          words({256U, 8U, f, h, U32(moe_gate.padded_k), rows, 0U, 0U});
      const auto down_params =
          words({256U, 8U, h, f, U32(moe_down.padded_k), rows, 1U, 1U});
      const Ref gw_c = moe_mivfp4_codes_plane(moe_gate);
      const Ref gw_ms = moe_mivfp4_ms_plane(moe_gate);
      const Ref uw_c = mtp_coloc_miv ? gw_c : moe_mivfp4_codes_plane(moe_up);
      const Ref uw_ms = mtp_coloc_miv ? gw_ms : moe_mivfp4_ms_plane(moe_up);
      auto &d1 = e.emit(
          "moe",
          "omlx_m5_mivfp4_" + up_tag + "_moe_w4a16_swiglu_grouped",
          {.width = U64(rows) * 8U * ((f + 15U) / 16U) * 128U}, {.width = 128U},
          {moe_in, get("route_ids"), gw_c, gw_ms, uw_c, uw_ms, get("product")});
      e.dynamic(d1, 7, up_params, tok_w5);
      if (moe_down.has_fwht64()) {
        detail::forward::emit_fwht64_bf16(e, get("product"), get("product"), f,
                                          explicit_t, 8U);
      }
      auto &d2 = e.emit(
          "moe",
          "omlx_m5_mivfp4_" + down_tag + "_moe_w4a16_down_reduce",
          {.width = U64(rows) * ((h + 7U) / 8U) * 256U}, {.width = 256U},
          {get("product"), get("route_ids"), get("route_scores"),
           moe_mivfp4_codes_plane(moe_down), moe_mivfp4_ms_plane(moe_down),
           get("routed")});
      e.dynamic(d2, 6, down_params, tok_w5);
      handled = true;
    }
    if (!handled && moe_gate.format.starts_with("oq_affine_q") &&
        moe_down.format.starts_with("oq_affine_q")) {
      const U32 u_bits = U32(std::stoul(moe_gate.format.substr(11)));
      const U32 u_group =
          U32(std::stoul(moe_gate.format.substr(moe_gate.format.find("_g") + 2)));
      const U32 d_bits = U32(std::stoul(moe_down.format.substr(11)));
      const U32 d_group =
          U32(std::stoul(moe_down.format.substr(moe_down.format.find("_g") + 2)));
      if (u_bits >= 4U && d_bits >= 4U) {
        const auto up_params =
            words({256U, 8U, f, h, U32(moe_gate.padded_k), rows, 0U, 0U});
        const auto down_params =
            words({256U, 8U, h, f, U32(moe_down.padded_k), rows, 1U, 1U});
        Ref g_high = u_bits == 5U   ? plane(moe_gate, "high_bit")
                     : u_bits == 6U ? plane(moe_gate, "high_2bit")
                                    : get("zero");
        Ref u_high = u_bits == 5U   ? plane(moe_up, "high_bit")
                     : u_bits == 6U ? plane(moe_up, "high_2bit")
                                    : get("zero");
        Ref d_high = d_bits == 5U   ? plane(moe_down, "high_bit")
                     : d_bits == 6U ? plane(moe_down, "high_2bit")
                                    : get("zero");
        auto &s1 =
            e.emit("moe", "omlx_m5_moe_group_sum_g" + std::to_string(u_group),
                   {.width = U64(rows) * (h / u_group) * 32U}, {.width = 32U},
                   {moe_in, get("sums")});
        e.dynamic(s1, 2, up_params, tok_w5);
        auto &d1 = e.emit(
            "moe",
            "omlx_m5_oq_q" + std::to_string(u_bits) + "_g" +
                std::to_string(u_group) + "_moe_swiglu_grouped",
            {.width = U64(rows) * 8U * ((f + 3U) / 4U) * 128U}, {.width = 128U},
            {moe_in, get("route_ids"),
             plane(moe_gate, u_bits == 8U ? "code" : "base_code"), g_high,
             plane(moe_gate, "scale"), plane(moe_gate, "bias"),
             plane(moe_up, u_bits == 8U ? "code" : "base_code"), u_high,
             plane(moe_up, "scale"), plane(moe_up, "bias"), get("sums"),
             get("product")});
        e.dynamic(d1, 12, up_params, tok_w5);

        if (moe_down.has_fwht64()) {
          detail::forward::emit_fwht64_bf16(e, get("product"), get("product"),
                                            f, explicit_t, 8U);
        }
        auto &s2 =
            e.emit("moe", "omlx_m5_moe_group_sum_g" + std::to_string(d_group),
                   {.width = U64(rows) * 8U * (f / d_group) * 32U},
                   {.width = 32U}, {get("product"), get("sums")});
        e.dynamic(s2, 2, down_params, tok_w5);
        auto &d2 = e.emit(
            "moe",
            "omlx_m5_oq_q" + std::to_string(d_bits) + "_g" +
                std::to_string(d_group) + "_moe_down_reduce",
            {.width = U64(rows) * h * 256U}, {.width = 256U},
            {get("product"), get("route_ids"), get("route_scores"),
             plane(moe_down, d_bits == 8U ? "code" : "base_code"), d_high,
             plane(moe_down, "scale"), plane(moe_down, "bias"), get("sums"),
             get("routed")});
        e.dynamic(d2, 9, down_params, tok_w5);
        handled = true;
      }
    }
    if (!handled) {
      throw std::invalid_argument("Unsupported MTP MoE expert weight format: " +
                                  moe_gate.format);
    }

    if (!try_linear_swiglu(e, shared_gate_proj, shared_up_proj, get("norm"),
                           get("product"), shared_f, h, explicit_t)) {
      emit_linear(e, shared_gate_proj, get("norm"), get("gate"), shared_f, h,
                  explicit_t);
      emit_linear(e, shared_up_proj, get("norm"), get("up"), shared_f, h,
                  explicit_t);
      auto &sw = e.emit("mlp", "omlx_m5_swiglu_a16",
                        {.width = 32U, .height = U64(rows) * (shared_f / 32U)},
                        {.width = 32U},
                        {get("gate"), get("up"), get("product")});
      if (dynamic_rows) {
        e.dynamic(sw, 3, words({rows, shared_f, shared_f / 32U, 0U}), 0U, {},
                  1U);
      } else {
        e.dynamic(sw, 3, words({rows, shared_f, shared_f / 32U, 0U}));
      }
    }
    emit_linear(e, shared_down_proj, get("product"), get("shared"), h, shared_f,
                explicit_t);
    emit_linear(e, shared_expert_gate, get("norm"), get("shared_gate"), 1U, h,
                explicit_t);
    if (wrote_expert_output) {
      if (config.is_qwen4_exp) {
        auto &weight = e.emit("qwen_forward", "qwen4_weight_experts",
                              {.width = U64(rows) * top * h}, {.width = 128},
                              {get("expert_output"), get("route_scores")});
        e.dynamic(weight, 2, words({rows, top, h, 0}), tok_w0);
      }
      auto &comb =
          e.emit(config.is_qwen4_exp ? "qwen_forward" : "mlp",
                 config.is_qwen4_exp ? "qwen4_shared_combine"
                                     : "omlx_m5_moe_topk_shared_combine",
                 {.width = U64(rows) * h}, {.width = 128U},
                 {get("expert_output"), get("shared"), get("shared_gate"),
                  get("delta")});
      e.dynamic(comb, 4, words({rows, top, h, 0U}), tok_w0);
    } else {
      auto &comb = e.emit("mlp", "omlx_m5_moe_shared_combine",
                          {.width = U64(rows) * h}, {.width = 128U},
                          {get("routed"), get("shared"), get("shared_gate"),
                           get("delta")});
      e.dynamic(comb, 4, words({rows, top, h, 0U}), tok_w0);
    }
  }

  bool use_fc_dual_bf16(U32 rows) const {
    if (fc_weight.format != "direct_bf16_v1") {
      return false;
    }
    if (bf16_nax_enabled && rows >= 8U &&
        bf16_nax_weight_eligible(fc_weight, h, 2U * h)) {
      return false;
    }
    return true;
  }

  Ref effective_target_norm_ref() const {
    return spinquant_r1_cache ? spinquant_r1_cache->norm_final_ref
                              : direct(target_final_norm, h);
  }

  float effective_target_norm_offset() const noexcept {
    return spinquant_r1_cache ? 0.0F : target_norm_offset;
  }

  void linear_spinquant_r1(Encoder &e, const MaterializedWeightView &w,
                           const TiledAffineWeight *tw, Ref x, Ref y,
                           std::optional<U32> explicit_t) {
    if (explicit_t.has_value() && *explicit_t == 1U && kl32_enabled &&
        tw != nullptr && tw->sb_tiled.buffer != nullptr && tw->bits == 8U &&
        tw->bn == 16U && tw->n == h && tw->k == h) {
      const U32 rows_per_tg = (h >= 2048U) ? 8U : 4U;
      const U32 tgs = (h + rows_per_tg - 1U) / rows_per_tg;
      const char *fn = (h >= 2048U) ? "omlx_m5_pretiled_qmv_affine_q8_bn16_r4_t1"
                                    : "omlx_m5_pretiled_qmv_affine_q8_bn16_r2_t1";
      auto &d = e.emit("row_exact", fn, {.width = U64(tgs) * 64U},
                       {.width = 64U}, {x, tw->codes, get("zero"), tw->sb_tiled, y});
      e.dynamic(d, 5, words({h, 1U, 0U, pretiled_k_flags(h, true, false), 8U}));
      e.record_weight(w, h, h, "pretiled_qmv_t1", "pretiled_affine_qmv_t1_v3",
                      {}, "legacy_route_v1", {}, false, 1U);
      return;
    }
    if (tw != nullptr && affine_nax_xs.buffer != nullptr && tw->n == h &&
        tw->k == h) {
      linear_affine_nax(e, *tw, x, affine_nax_xs, y, explicit_t, gpu_cores);
      e.record_weight(w, h, h, "affine_nax_m5_v1", "affine_nax_m5_v1", {},
                      "linear_row_exact_portable_v1",
                      affine_nax_group(e, *tw, explicit_t, gpu_cores), true,
                      explicit_t);
      return;
    }
    emit_linear(e, w, x, y, h, h, explicit_t);
  }

  void emit_embedding_only(Encoder &e, Ref tok_buf, U32 rows, bool dynamic_rows,
                           U64 *out_embed_off = nullptr) {
    Ref emb_dst =
        spinquant_r1_cache ? get("spinquant_emb_rot") : get("embed_out");
    std::string emb_fn = "omlx_m5_embedding_";
    auto emb_params =
        words({v, 0U, v, h, U32(embedding.padded_k), rows, 0U, 0U});
    const std::optional<U32> emb_tok_patch =
        dynamic_rows ? std::optional<U32>(5U) : std::nullopt;
    U64 emb_off = 0;
    if (embedding.format == "direct_bf16_v1") {
      auto &d = e.emit("vocab", emb_fn + "bf16", {.width = U64(rows) * h},
                       {.width = 256U},
                       {tok_buf, plane(embedding, "data"), emb_dst});
      emb_off = e.dynamic(d, 3, emb_params, emb_tok_patch);
    } else if (embedding.format == "mxfp4_e2m1_g32_e8m0_v1") {
      auto &d = e.emit("vocab", emb_fn + "mxfp4", {.width = U64(rows) * h},
                       {.width = 256U},
                       {tok_buf, plane(embedding, "data"),
                        plane(embedding, "scale"), emb_dst});
      emb_off = e.dynamic(d, 4, emb_params, emb_tok_patch);
    } else if (embedding.format == "mivfp4_e2m1_g64_s16_v1" ||
               embedding.format == "mivfp4_gauss_g64_s16_v1") {
      const bool nax_lane = (embedding.layout == "mivfp4_nax_lane_g64_v2");
      auto miv_params = words({v, 0U, v, h, U32(embedding.padded_k), rows,
                               nax_lane ? 1U : 0U, 0U});
      const char *cb_tag = (embedding.format == "mivfp4_e2m1_g64_s16_v1")
                               ? "mivfp4_e2m1"
                               : "mivfp4_gauss";
      auto &d = e.emit(
          "vocab", emb_fn + cb_tag, {.width = U64(rows) * h}, {.width = 256U},
          {tok_buf, plane(embedding, nax_lane ? "nax_codes" : "codes"),
           plane(embedding, nax_lane ? "nax_ms" : "ms"), emb_dst});
      emb_off = e.dynamic(d, 4, miv_params, emb_tok_patch);
    } else if (embedding.format.starts_with("oq_affine_q")) {
      const U32 bits = U32(std::stoul(embedding.format.substr(11)));
      const U32 group = U32(std::stoul(
          embedding.format.substr(embedding.format.find("_g") + 2)));
      if (bits == 3U) {
        auto &d =
            e.emit("qwen_forward",
                   "omlx_m5_forward_embedding_q3_g" + std::to_string(group),
                   {.width = U64(rows) * h}, {.width = 256U},
                   {tok_buf, plane(embedding, "low_2bit"),
                    plane(embedding, "high_bit"), plane(embedding, "scale"),
                    plane(embedding, "bias"), emb_dst});
        emb_off = e.dynamic(d, 6, emb_params, emb_tok_patch);
      } else {
        Ref high = bits == 5U   ? plane(embedding, "high_bit")
                   : bits == 6U ? plane(embedding, "high_2bit")
                                : get("zero");
        auto &d = e.emit(
            "vocab",
            emb_fn + "q" + std::to_string(bits) + "_g" + std::to_string(group),
            {.width = U64(rows) * h}, {.width = 256U},
            {tok_buf, plane(embedding, bits == 8U ? "code" : "base_code"), high,
             plane(embedding, "scale"), plane(embedding, "bias"), emb_dst});
        emb_off = e.dynamic(d, 6, emb_params, emb_tok_patch);
      }
    } else {
      throw std::invalid_argument("Unsupported MTP shared embedding format: " +
                                  embedding.format);
    }
    if (spinquant_r1_cache) {
      linear_spinquant_r1(
          e, spinquant_r1_cache->emb_unrot_w, spinquant_r1_cache->emb_unrot_tw,
          get("spinquant_emb_rot"), get("embed_out"),
          dynamic_rows ? std::nullopt : std::optional<U32>(rows));
    }
    if (out_embed_off) {
      *out_embed_off = emb_off;
    }
  }

  void emit_fc_only(Encoder &e, U32 rows, bool dynamic_rows,
                    bool *out_has_fc_dual = nullptr,
                    U64 *out_fc_dual_off = nullptr) {
    const bool dual_fc = use_fc_dual_bf16(rows);
    if (dual_fc) {
      const bool use_2col_t1 =
          !dynamic_rows && rows == 1U && (h & 127U) == 0U;
      const MtpFcDualParamsHost fc_p{
          .n = h, .h = h, .rows = rows, .reserved = use_2col_t1 ? 1U : 0U};
      const U64 grid_w = use_2col_t1 ? U64((h + 7U) / 8U) * 128U
                                     : U64((h + 3U) / 4U) * 128U;
      const U64 grid_h = use_2col_t1 ? 1ULL : U64((rows + 7U) / 8U);
      auto &fcd = e.emit("mtp_forward", "omlx_m5_mtp_fc_dual_bf16",
                         {.width = grid_w, .height = grid_h}, {.width = 128U},
                         {get("stem_e"), get("stem_h"),
                          plane(fc_weight, "data"), get("hidden")});
      const U64 fc_off = e.dynamic(
          fcd, 4, struct_bytes(fc_p),
          dynamic_rows ? std::optional<U32>(2U) : std::nullopt);
      e.record_weight(fc_weight, h, 2U * h, "mtp_fc_dual_bf16",
                      "mtp_fc_dual_bf16", {}, "linear_row_exact_portable_v1",
                      "bf16.simd32.sequential_fma.v1", true,
                      dynamic_rows ? std::nullopt : std::optional<U32>(rows));
      if (out_has_fc_dual) {
        *out_has_fc_dual = true;
      }
      if (out_fc_dual_off) {
        *out_fc_dual_off = fc_off;
      }
    } else {
      if (out_has_fc_dual) {
        *out_has_fc_dual = false;
      }
      emit_linear(e, fc_weight, get("stem_concat"), get("hidden"), h, 2U * h,
                  dynamic_rows ? std::nullopt : std::optional<U32>(rows));
    }
  }

  void emit_stem(Encoder &e, Ref tok_buf, Ref trunk_buf, U32 rows,
                 U32 cond_mode, bool dynamic_rows, U64 *out_embed_off = nullptr,
                 U64 *out_stem_off = nullptr, bool *out_has_fc_dual = nullptr,
                 U64 *out_fc_dual_off = nullptr,
                 Ref chain_hidden_override = {},
                 bool *out_has_trunk_slice = nullptr,
                 U64 *out_trunk_slice_off = nullptr) {
    emit_embedding_only(e, tok_buf, rows, dynamic_rows, out_embed_off);

    if (config.is_qwen4_exp) {
      q4_stem(e, trunk_buf, rows, cond_mode, dynamic_rows, out_stem_off);
      return;
    }
    Ref eff_trunk_buf = trunk_buf;
    if (out_has_trunk_slice) {
      *out_has_trunk_slice = false;
    }
    if (spinquant_r1_cache && cond_mode != 2U) {
      if (dynamic_rows) {
        auto &sl = e.emit("qwen_forward", "omlx_m5_forward_slice_rows",
                          {.width = U64(rows) * h}, {.width = 128U},
                          {trunk_buf, get("spinquant_trunk_rot")});
        const U64 sl_off = e.dynamic(sl, 2, words({rows, h, 0U}));
        if (out_has_trunk_slice) {
          *out_has_trunk_slice = true;
        }
        if (out_trunk_slice_off) {
          *out_trunk_slice_off = sl_off;
        }
        linear_spinquant_r1(e, spinquant_r1_cache->emb_unrot_w,
                            spinquant_r1_cache->emb_unrot_tw,
                            get("spinquant_trunk_rot"),
                            get("spinquant_trunk_unrot"), std::nullopt);
        eff_trunk_buf = get("spinquant_trunk_unrot");
      } else {
        const U32 unrot_rows = (cond_mode == 1U) ? (rows > 0U ? rows - 1U : 0U)
                                                 : rows;
        if (unrot_rows > 0U) {
          linear_spinquant_r1(e, spinquant_r1_cache->emb_unrot_w,
                              spinquant_r1_cache->emb_unrot_tw, trunk_buf,
                              get("spinquant_trunk_unrot"), unrot_rows);
          eff_trunk_buf = get("spinquant_trunk_unrot");
        }
      }
    }

    // 2. Fused stem RMSNorms (pre_fc_norm_embedding + target_final_norm/pre_fc_norm_hidden).
    const bool dual_fc = use_fc_dual_bf16(rows);
    const MtpStemNormsParamsHost stem_p{
        .hidden = h,
        .rows = rows,
        .cond_mode = cond_mode,
        .write_concat = dual_fc ? 0U : 1U,
        .trunk_row_base = 0U,
        .epsilon = float(config.rms_norm_eps),
        .target_norm_offset = effective_target_norm_offset(),
        .emb_norm_offset = norm_offsets.pre_fc_norm_embedding,
        .hid_norm_offset = norm_offsets.pre_fc_norm_hidden,
    };
    const Ref chain_ref =
        chain_hidden_override.buffer ? chain_hidden_override : get("chain_hidden");
    auto &sn = e.emit("mtp_forward", "omlx_m5_mtp_stem_norms",
                      {.width = 128U, .height = rows, .depth = 2U},
                      {.width = 128U, .height = 1U, .depth = 1U},
                      {get("embed_out"), eff_trunk_buf,
                       get("pending_trunk_normed"), chain_ref,
                       effective_target_norm_ref(),
                       direct(pre_fc_norm_embedding, h),
                       direct(pre_fc_norm_hidden, h), get("stem_e"),
                       get("stem_h"), get("stem_concat")});
    const U64 st_off = e.dynamic(
        sn, 10, struct_bytes(stem_p),
        dynamic_rows ? std::optional<U32>(1U) : std::nullopt);
    if (out_stem_off) {
      *out_stem_off = st_off;
    }

    // 3. mtp.fc projection ([e, h] -> hidden).
    emit_fc_only(e, rows, dynamic_rows, out_has_fc_dual, out_fc_dual_off);
  }

  std::string plan_key_suffix() const {
    Fnv1a64 sig;
    auto add_w = [&](const MaterializedWeightView &w) {
      sig.weight(w);
      for (const auto &pl : w.planes) {
        sig.str(pl.kind);
        sig.u64(pl.bytes);
      }
    };
    sig.str(mtp_prefix);
    add_w(embedding);
    add_w(head);
    add_w(target_final_norm);
    add_w(pre_fc_norm_embedding);
    add_w(pre_fc_norm_hidden);
    add_w(fc_weight);
    add_w(input_norm);
    add_w(q_proj);
    add_w(k_proj);
    add_w(v_proj);
    add_w(o_proj);
    add_w(q_norm);
    add_w(k_norm);
    add_w(post_attn_norm);
    add_w(mtp_final_norm);
    if (moe_layer) {
      add_w(moe_router);
      add_w(moe_gate);
      add_w(moe_up);
      add_w(moe_down);
      add_w(shared_gate_proj);
      add_w(shared_up_proj);
      add_w(shared_down_proj);
      add_w(shared_expert_gate);
    } else {
      add_w(mlp_gate);
      add_w(mlp_up);
      add_w(mlp_down);
    }
    sig.u64(local_trunk_ref.bytes);
    sig.u64(delegated_trunk_ref.bytes);
    sig.u64(U64(priming_cap));
    sig.u64(U64(gpu_cores));
    sig.u64(bf16_nax_enabled ? 1ULL : 0ULL);
    sig.u64(kl32_enabled ? 1ULL : 0ULL);
    sig.u64(moe_nax_ws.active ? 1ULL : 0ULL);
    sig.u64(f16_scratch.bytes);
    sig.u64(affine_nax_xs.bytes);
    sig.u64(U64(word(target_norm_offset)));
    sig.u64(spinquant_r1_cache ? 1ULL : 0ULL);
    if (spinquant_r1_cache) {
      add_w(spinquant_r1_cache->emb_unrot_w);
      add_w(spinquant_r1_cache->head_rot_w);
      sig.u64(spinquant_r1_cache->nax_active() ? 1ULL : 0ULL);
    }
    sig.u64(U64(word(norm_offsets.pre_fc_norm_embedding)));
    sig.u64(U64(word(norm_offsets.pre_fc_norm_hidden)));
    sig.u64(U64(word(norm_offsets.input_layernorm)));
    sig.u64(U64(word(norm_offsets.q_norm)));
    sig.u64(U64(word(norm_offsets.k_norm)));
    sig.u64(U64(word(norm_offsets.post_attention_layernorm)));
    sig.u64(U64(word(norm_offsets.final_norm)));
    sig.u64(U64(max_context));
    sig.u64(U64(kv_format));
    sig.u64(U64(sampling_contract));
    sig.u64(U64(linear_policy));
    sig.u64(affine4_nax_ok ? 1ULL : 0ULL);
    sig.u64(flash_nax_prefill_ok ? 1ULL : 0ULL);
    sig.u64(split_attn_ok ? 1ULL : 0ULL);
    sig.u64(mtp_hc_t1_mode() == MtpHcT1Mode::SplitHiOcc ? 1ULL : 0ULL);
    sig.u64(mtp_hc_all_bt_enabled() ? 1ULL : 0ULL);
    sig.u64(mtp_hc_80tg_enabled() ? 1ULL : 0ULL);
    sig.u64(moe9_v3_enabled() ? 1ULL : 0ULL);
    sig.u64(moe9_swiglu_v3_enabled() ? 1ULL : 0ULL);
    sig.u64(mtp_concat4_bn16_t128_enabled(gpu_cores) ? 1ULL : 0ULL);
    std::string s4_flags;
    if (!mtp_hc_80tg_enabled()) {
      s4_flags += ".hc80off";
    }
    const bool is_q4_flash_key =
        (config.hidden_size == 2560 && config.num_experts == 512);
    if (!qwen4_index_env_bool("OMLX_M5_QSA_INDEX_2PASS", !is_q4_flash_key)) {
      s4_flags += ".idx2p0";
    }
    if (qwen4_index_env_enabled("OMLX_M5_QSA_ALLOW_SELF_MERGE")) {
      s4_flags += ".qsasm1";
    }
    if (qwen4_index_env_enabled("OMLX_M5_QSA_BF16_GQA12_MMA")) {
      s4_flags += ".qsabfmma1";
    }
    if (!affine_nax_concat4_bm8_enabled()) {
      s4_flags += ".naxc4b0";
    }
    if (!affine_nax_inline_fwht_bm8_enabled()) {
      s4_flags += ".naxfw0";
    }
    if (qwen4_index_env_enabled("OMLX_M5_DISABLE_INDEX_BT_FUSED")) {
      s4_flags += ".idxbt0";
    }
    if (qwen4_qsa_gqa12_bt_enabled(
            gpu_cores,
            context.capabilities().device.nax_i8_fp8_layout_available)) {
      s4_flags += ".gqa12bt1";
    } else {
      s4_flags += ".gqa12bt0";
    }
    if (moe9_dedup_enabled()) {
      s4_flags += ".moedd1";
    }
    if (qwen4_index_env_enabled("OMLX_M5_ENABLE_MOE9_V3_T1")) {
      s4_flags += ".m9v3t1";
    }
    if (qwen4_index_env_enabled("OMLX_M5_DISABLE_GDN_VERIFY_MEGA")) {
      s4_flags += ".gdnvm0";
    }
    if (moe9_down_r2_disabled())
      s4_flags += ".m9dr20";
    if (moe9_down_r2_forced())
      s4_flags += ".m9dr21";
    if (qwen4_index_env_enabled("OMLX_M5_DISABLE_QMV_BN16_R1"))
      s4_flags += ".qmvr10";
    if (const char *env_qr = std::getenv("OMLX_M5_QMV_H2048_R"))
      s4_flags += ".qmvh2r" + std::string(env_qr);
    if (!s4_flags.empty()) {
      sig.str(s4_flags);
    }
    if (rope_yarn_enabled) {
      sig.str(".yarn1");
    }
    if (allow_decoupled_kv_pool) {
      sig.str(".decoupled");
      sig.u64(U64(effective_kv_capacity_tokens()));
    }
    return ".mtp.v3." + sig.hex() + s4_flags;
  }

  SaveTrunkProfile compile_save_trunk(Ref trunk_buf, std::string_view tag) {
    SaveTrunkProfile out;
    Encoder e(context, libraries, 1U,
              "mtp.save_trunk." + std::string(tag) + plan_key_suffix());
    e.begin_stage("save_trunk");
    if (config.is_qwen4_exp) {
      auto &sl = e.emit("qwen_forward", "omlx_m5_forward_slice_rows",
                        {.width = trunk_width()}, {.width = 128},
                        {trunk_buf, get("pending_trunk_normed")});
      out.save_params_offset = e.dynamic(sl, 2, words({1, trunk_width(), 0}));
      out.src_row_word = 2;
      out.profile = e.finish(true);
      return out;
    }
    if (spinquant_r1_cache) {
      auto &sl = e.emit("qwen_forward", "omlx_m5_forward_slice_rows",
                        {.width = h}, {.width = 128U},
                        {trunk_buf, get("spinquant_trunk_rot")});
      out.save_params_offset = e.dynamic(sl, 2, words({1U, h, 0U}));
      out.src_row_word = 2U;
      linear_spinquant_r1(e, spinquant_r1_cache->emb_unrot_w,
                          spinquant_r1_cache->emb_unrot_tw,
                          get("spinquant_trunk_rot"),
                          get("spinquant_trunk_unrot"), 1U);
      const MtpSaveTrunkParamsHost p{
          .hidden = h,
          .src_row = 0U,
          .epsilon = float(config.rms_norm_eps),
          .weight_offset = 0.0F,
      };
      auto &d = e.emit("mtp_forward", "omlx_m5_mtp_save_trunk_row",
                       {.width = 128U, .height = 1U}, {.width = 128U},
                       {get("spinquant_trunk_unrot"),
                        spinquant_r1_cache->norm_final_ref,
                        get("pending_trunk_normed")});
      (void)e.dynamic(d, 3, struct_bytes(p));
      out.profile = e.finish(true);
      return out;
    }
    const MtpSaveTrunkParamsHost p{
        .hidden = h,
        .src_row = 0U,
        .epsilon = float(config.rms_norm_eps),
        .weight_offset = target_norm_offset,
    };
    auto &d = e.emit("mtp_forward", "omlx_m5_mtp_save_trunk_row",
                     {.width = 128U, .height = 1U}, {.width = 128U},
                     {trunk_buf, direct(target_final_norm, h),
                      get("pending_trunk_normed")});
    out.save_params_offset = e.dynamic(d, 3, struct_bytes(p));
    out.src_row_word = 1U;
    out.profile = e.finish(true);
    return out;
  }

  PrimingProfile compile_priming(U32 cap, U32 cond_mode, Ref trunk_buf,
                                 bool is_delegated, Ref custom_fold_tokens = {},
                                 Ref custom_attn_pos = {},
                                 std::string_view pipe_tag = {}) {
    PrimingProfile out;
    out.capacity = cap;
    out.cond_mode = cond_mode;
    out.uses_delegated_trunk = is_delegated;
    Encoder e(context, libraries, cap,
              "mtp.prime.m" + std::to_string(cond_mode) +
                  (is_delegated ? ".del" : ".loc") + std::string(pipe_tag) +
                  plan_key_suffix());
    e.begin_stage("prime_stem");
    emit_stem(e,
              custom_fold_tokens.buffer ? custom_fold_tokens
                                        : get("fold_tokens"),
              trunk_buf, cap, cond_mode, true, &out.embed_offset,
              &out.stem_offset, &out.has_fc_dual, &out.fc_dual_offset, {},
              &out.has_trunk_slice, &out.trunk_slice_offset);
    e.begin_stage("prime_layer0");
    out.attn_patches =
        emit_mtp_layer0(e, cap, true, false, nullptr, custom_attn_pos);
    out.profile = e.finish(true);
    return out;
  }

  FoldOnlyProfile compile_fold_only(U32 c_fold, U32 cond_mode) {
    FoldOnlyProfile out;
    out.fold_rows = c_fold;
    out.cond_mode = cond_mode;
    Encoder e(context, libraries, c_fold,
              "mtp.fold_only.m" + std::to_string(cond_mode) + ".c" +
                  std::to_string(c_fold) + plan_key_suffix());
    e.begin_stage("fold_stem");
    emit_stem(e, get("fold_tokens"), local_trunk_ref, c_fold, cond_mode, false);
    e.begin_stage("fold_layer0");
    out.attn_patches = emit_mtp_layer0(e, c_fold, false);
    out.profile = e.finish(true);
    return out;
  }

  ChainProfile compile_chain(U32 c_fold, U32 k_draft, U32 cond_mode) {
    ChainProfile out;
    out.fold_rows = c_fold;
    out.draft_k = k_draft;
    out.cond_mode = cond_mode;
    Encoder e(context, libraries, c_fold,
              "mtp.chain.m" + std::to_string(cond_mode) + ".c" +
                  std::to_string(c_fold) + ".k" + std::to_string(k_draft) +
                  plan_key_suffix());

    for (U32 d = 0U; d < k_draft; ++d) {
      const U32 step_rows = (d == 0U) ? c_fold : 1U;
      const U32 step_cond = (d == 0U) ? cond_mode : 2U;
      e.profile.capacity = step_rows;
      e.clear_dynamic_parameter_cache();

      e.begin_stage("chain.d" + std::to_string(d) + ".stem");
      Ref step_tok_buf = (d == 0U) ? get("fold_tokens") : get("chain_token");
      emit_stem(e, step_tok_buf, local_trunk_ref, step_rows, step_cond, false);

      e.begin_stage("chain.d" + std::to_string(d) + ".layer0");
      e.clear_dynamic_parameter_cache();
      bool deferred_final_norm = false;
      Ref step_attn_pos{get("mtp_attn_pos").buffer, U64(d) * 64ULL, 64ULL};
      out.steps[d] = emit_mtp_layer0(e, step_rows, false,
                                     /*defer_final_norm=*/!spinquant_r1_cache,
                                     &deferred_final_norm, step_attn_pos);

      e.begin_stage("chain.d" + std::to_string(d) + ".head_sample");
      e.profile.capacity = 1U;
      e.clear_dynamic_parameter_cache();
      if (deferred_final_norm) {
        (void)try_linear_norm_t1(
            e, head, mtp_final_norm, norm_offsets.final_norm,
            Ref{get("hidden").buffer, 0, mul(h, 2U)}, get("logits"), v, h, 1U);
      } else {
        Ref head_in = get("norm");
        if (step_rows > 1U) {
          auto &sl = e.emit("qwen_forward", "omlx_m5_forward_slice_rows",
                            {.width = h}, {.width = 128U},
                            {get("norm"), get("last_norm")});
          e.dynamic(sl, 2, words({1U, h, step_rows - 1U}));
          head_in = get("last_norm");
        } else {
          head_in = Ref{get("norm").buffer, 0, mul(h, 2U)};
        }
        if (spinquant_r1_cache) {
          linear_spinquant_r1(e, spinquant_r1_cache->head_rot_w,
                              spinquant_r1_cache->head_rot_tw, head_in,
                              get("spinquant_head_rot"), 1U);
          head_in = get("spinquant_head_rot");
        }
        emit_linear(e, head, head_in, get("logits"), v, h, 1U);
      }

      // 2-stage 64-TG greedy argmax + stochastic fallback on GPU:
      // Stage 1 fans out 64 TGs across all GPU cores when temperature == 0 or
      // top_k <= 1 (0.014 ms vs 0.28 ms 1-TG!), and early-exits in 0 DRAM reads
      // when stochastic so Stage 2 runs exact top-k/top-p sampling.
      Ref step_parts = get("argmax_parts");
      Ref step_sampled{get("sampled").buffer, U64(d) * 8U, 8U};
      Ref step_cids{get("compact_ids").buffer,
                    U64(d) * U64(kMaxGpuTopK) * 4ULL,
                    U64(kMaxGpuTopK) * 4ULL};
      Ref step_cscores{get("compact_scores").buffer,
                       U64(d) * U64(kMaxGpuTopK) * 4ULL,
                       U64(kMaxGpuTopK) * 4ULL};
      const std::vector<std::byte> srow_init(sizeof(PositionSamplingRow));
      auto &smp1 = e.emit(
          "position_sampling", "omlx_m5_position_sample_logits_stage1",
          {.width = 64U * 256U, .height = 1U}, {.width = 256U},
          {get("logits"), step_parts});
      out.steps[d].sample_offset = e.dynamic(smp1, 2, srow_init);
      e.constant(smp1, 3, words({v, 1U, 1U, 0U}));

      auto &smp2 = e.emit(
          "position_sampling", "omlx_m5_position_sample_logits_stage2",
          {.width = 256U, .height = 1U}, {.width = 256U},
          {get("logits"), step_parts, step_sampled, step_cids, step_cscores});
      (void)e.dynamic(smp2, 5, srow_init);
      e.constant(smp2, 6, words({v, 1U, 1U, 0U}));

      // Seed chain_token & chain_hidden for step d + 1 (only when d + 1 < k_draft;
      // final step reads directly from `sampled`, saving 1 dispatch + 1 barrier
      // and avoiding latch_chain_step's 4-slot proposal_out cap at d == 4).
      if (d + 1U < k_draft) {
        const MtpLatchParamsHost latch_p{
            .hidden = trunk_width(),
            .src_row = deferred_final_norm ? 0U : (step_rows - 1U),
            .step_index = d,
            .sampled_mode = 0U,
            .write_chain = 1U,
            .norm_from_sq = deferred_final_norm ? 1U : 0U,
            .sq_slot = 1U,
            .inv_k = 1.0F / float(h),
            .eps = float(config.rms_norm_eps),
            .w_off = norm_offsets.final_norm,
        };
        const U64 latch_w = U64(trunk_width());
        Ref latch_src = config.is_qwen4_exp   ? get("mtp_hyper")
                        : deferred_final_norm ? get("hidden")
                                              : get("norm");
        auto &lt = e.emit(
            "mtp_forward", "omlx_m5_mtp_latch_chain_step", {.width = latch_w},
            {.width = std::min<U64>(256ULL, latch_w)},
            {get("sampled"), latch_src, direct(mtp_final_norm, trunk_width()),
             get("rms_sq"), get("proposal_out"), get("chain_token"),
             get("chain_hidden")});
        e.dynamic(lt, 7, struct_bytes(latch_p));
      }
    }
    e.profile.capacity = c_fold;
    out.profile = e.finish(true);
    return out;
  }

  U32 effective_kv_capacity_tokens() const noexcept {
    if (!mtp_kv_pool) {
      return max_context;
    }
    if (allow_decoupled_kv_pool && mtp_kv_pool->is_physical_decoupled()) {
      const U64 phys_tok = U64(mtp_kv_pool->physical_pages()) * 64ULL;
      return U32(std::min<U64>(U64(max_context), phys_tok));
    }
    return max_context;
  }

  void upload_rope_yarn_table(const EffectiveRopeScaling &scaling) {
    const bool scaling_applied =
        (scaling.effective_factor > 1.0F || scaling.tier_index > 0U);
    effective_rope_scaling_ = scaling;
    if (!rope_yarn_enabled || rope_yarn_table_ref.buffer == nullptr) {
      return;
    }
    std::vector<std::byte> bytes(kRopeYarnTableStrideBytes, std::byte{0});
    if (scaling_applied) {
      const U32 rot_dim = resolve_model_rotary_dim(config);
      const YarnRopeTable tbl = build_yarn_rope_table(
          rot_dim, config.rope_theta, rope_scaling_config, scaling);
      pack_rope_yarn_gpu_table(tbl, bytes, 0U);
    } else {
      pack_rope_yarn_gpu_table_inactive(bytes, 0U);
    }
    const_cast<MetalBuffer *>(rope_yarn_table_ref.buffer)->write(bytes, 0U);
  }

  static void patch_u32(Profile &prof, U64 base_off, U32 word_idx, U32 val) {
    std::memcpy(prof.parameter_data.data() + base_off + U64(word_idx) * 4U,
                &val, 4U);
  }

  static void patch_step_position(Profile &prof, const StepPatchOffsets &sp,
                                  U32 rope_pos, U32 kv_pos) {
    const U32 eff_kv_pos = sp.qsa_use_rope_pos ? rope_pos : kv_pos;
    if (sp.index_offset)
      patch_u32(prof, *sp.index_offset, 1U, eff_kv_pos);
    patch_u32(prof, sp.qk_rope_offset, 9U, rope_pos);
    for (const U64 off : sp.attn_param_offsets) {
      patch_u32(prof, off, 4U, eff_kv_pos);
    }
  }

  static void patch_step_tokens_and_pos(Profile &prof,
                                        const StepPatchOffsets &sp, U32 rows,
                                        U32 rope_pos, U32 kv_pos) {
    const U32 eff_kv_pos = sp.qsa_use_rope_pos ? rope_pos : kv_pos;
    patch_u32(prof, sp.qk_rope_offset, 4U, rows);
    if (sp.index_offset) {
      patch_u32(prof, *sp.index_offset, 0U, rows);
      patch_u32(prof, *sp.index_offset, 1U, eff_kv_pos);
    }
    patch_u32(prof, sp.qk_rope_offset, 9U, rope_pos);
    for (const U64 off : sp.attn_param_offsets) {
      patch_u32(prof, off, 3U, rows);
      patch_u32(prof, off, 4U, eff_kv_pos);
    }
  }

  void rewind_speculative_tail() {
    if (mtp_kv_pool->tokens() > hist_offset) {
      mtp_kv_pool->truncate(hist_offset);
    }
  }

  void ensure_kv_capacity_for_append(U32 append_tokens) {
    if (append_tokens == 0U || !mtp_kv_pool) {
      return;
    }
    if (!allow_decoupled_kv_pool && !mtp_kv_pool->is_physical_decoupled()) {
      return;
    }
    const U32 kv_cap = effective_kv_capacity_tokens();
    const U32 max_active_pages = kv_cap / 64U;
    const auto fits = [&]() {
      return mtp_kv_pool->can_append(append_tokens) &&
             (mtp_kv_pool->active_kv_tokens() + append_tokens <= kv_cap);
    };
    while (!fits() && kv_reclaimer) {
      if (!kv_reclaimer()) {
        break;
      }
    }
    for (U32 attempt = 0U; attempt < 3U && !fits(); ++attempt) {
      const U32 needed_pages = (append_tokens + 63U) / 64U + 2U + attempt * 2U;
      const U32 cur_active = mtp_kv_pool->active_pages();
      const U32 free_now = mtp_kv_pool->free_pages();
      const U32 need_free =
          (needed_pages > free_now) ? (needed_pages - free_now) : 0U;
      const U32 target_by_free =
          (cur_active > need_free) ? (cur_active - need_free) : 1U;
      const U32 target_by_cap =
          (max_active_pages > needed_pages) ? (max_active_pages - needed_pages)
                                            : 1U;
      const U32 target = std::min(target_by_free, target_by_cap);
      const U32 sink = std::min<U32>(2U, target);
      const U32 reserve_pages = (target > sink) ? (target - sink) : 0U;
      const auto res =
          mtp_kv_pool->compact_active_pages({}, sink, reserve_pages * 64U);
      if (res.evicted_pages.empty()) {
        break;
      }
    }
  }

  void reserve_and_commit_kv(U32 append_tokens) {
    if (append_tokens == 0U) {
      return;
    }
    std::vector<KvPageCopy> copies;
    for (;;) {
      try {
        copies = mtp_kv_pool->begin_append(append_tokens);
        break;
      } catch (const std::overflow_error &error) {
        if (std::string_view(error.what()) !=
                "KV physical page pool exhausted" ||
            !kv_reclaimer || !kv_reclaimer()) {
          throw;
        }
      }
    }
    try {
      for (const auto &move : copies) {
        if (!shared_kv)
          throw std::logic_error("MTP private KV pool triggered unexpected COW");
        shared_kv->execute_cow_copy(move);
      }
    } catch (...) {
      mtp_kv_pool->abort();
      throw;
    }
    mtp_kv_pool->commit(append_tokens);
  }

  void drain_async_prime_if_needed() {
    if (prime_in_flight_count_ > 0U) {
      (void)context.submit_barrier();
      prime_in_flight_count_ = 0U;
    }
  }

  void reset() {
    drain_async_prime_if_needed();
    mtp_kv_pool->reset();
    if (state_dirty_) {
      for (auto *buf : clear_on_reset_buffers) {
        buf->zero();
      }
      state_dirty_ = false;
    }
    hist_offset = 0U;
    pending_trunk_valid = false;
    unprimed_broken = false;
  }

  struct PackedBatchKey {
    std::vector<const Impl *> slots;
    U32 max_k = 0;
    std::uint8_t slot_yarn_mask = 0;
    std::uint8_t slot_kv_accel_mask = 0;
    bool operator==(const PackedBatchKey &) const = default;
  };

  struct PackedBatchProfile {
    PackedBatchKey key;
    Profile profile;
    std::size_t d0_patch_count = 0;
    std::vector<U64> d0_stem_offsets;
    std::vector<U64> d0_layout_offsets;
    std::vector<U64> d0_hyper_layout_offsets;
    std::vector<U64> d0_idx_layout_offsets;
    std::vector<StepPatchOffsets> d0_slot_attn;
    std::array<std::vector<StepPatchOffsets>, kMaxDraftTokens> chain_slot_attn;
    std::array<std::vector<U64>, kMaxDraftTokens> step_sample_offsets;
  };

  Ref pb_get(std::string_view name) const { return pb_refs.at(std::string(name)); }

  void ensure_packed_workspace() {
    if (!pb_refs.empty()) {
      return;
    }
    const auto add_pb = [&](std::string name, U64 bytes) {
      const U64 aligned = std::max<U64>(16ULL, bytes);
      auto buf = std::make_unique<MetalBuffer>(context.make_buffer(aligned));
      buf->zero();
      pb_refs.emplace(std::move(name), Ref{buf.get(), 0, aligned});
      pb_buffers.push_back(std::move(buf));
    };
    const U64 max_fold = 40ULL; // 8 slots * 5 fold tokens (>= 24 rows)
    const U32 tw = trunk_width();
    add_pb("pb_slot_query", mul(mul(max_fold, 2U * q), 2U));
    add_pb("pb_slot_key", mul(mul(max_fold, kv), 2U));
    add_pb("pb_slot_value", mul(mul(max_fold, kv), 2U));
    add_pb("pb_slot_mixer", mul(mul(max_fold, q), 2U));
    add_pb("pb_chain_tokens", 8ULL * 4ULL);
    add_pb("pb_chain_hidden", mul(mul(8ULL, tw), 2U));
    add_pb("pb_last_norm", mul(mul(8ULL, h), 2U));
    add_pb("pb_logits", mul(mul(8ULL, v), 2U));
    add_pb("pb_argmax_parts", 8ULL * 64ULL * 16ULL);
    add_pb("pb_sampled", U64(kMaxDraftTokens) * 8ULL * 8ULL);
    add_pb("pb_compact_ids",
           U64(kMaxDraftTokens) * 8ULL * U64(kMaxGpuTopK) * 4ULL);
    add_pb("pb_compact_scores",
           U64(kMaxDraftTokens) * 8ULL * U64(kMaxGpuTopK) * 4ULL);
    add_pb("pb_proposal_out", 8ULL * 8ULL * 4ULL);
    add_pb("pb_attn_pos", U64(kMaxDraftTokens) * 8ULL * 64ULL);
    if (config.is_qwen4_exp) {
      add_pb("pb_slot_hyper", mul(mul(max_fold, tw), 2U));
      add_pb("pb_hc_hidden", mul(mul(max_fold, tw), 2U));
      add_pb("pb_hc_up", mul(mul(max_fold, tw), 2U));
      add_pb("pb_hc_normed", mul(mul(max_fold, tw), 2U));
      add_pb("pb_hc_normed_fwht", mul(mul(max_fold, tw), 2U));
      add_pb("pb_hc_down", mul(mul(max_fold, U32(config.hc_lowrank)), 2U));
      add_pb("pb_hc_inject_pp",
             mul(mul(max_fold, U32(config.hc_count) * 2U), 2U));
      add_pb("pb_hc_inject", mul(mul(max_fold, U32(config.hc_count)), 2U));
      if (refs.contains("idx_raw")) {
        const U32 idx_cols =
            U32(config.indexer_n_heads + 1) * U32(config.indexer_head_dim);
        add_pb("pb_slot_idx_qk", mul(mul(max_fold, idx_cols), 2U));
      }
    }
    if (spinquant_r1_cache) {
      add_pb("pb_slot_trunk_unrot", mul(mul(max_fold, h), 2U));
      add_pb("pb_spinquant_head", mul(mul(8ULL, h), 2U));
    }
  }

  Q4HcBuffers make_packed_q4_hc_buffers(Ref hyper_ref, Ref out_norm_ref) const {
    return Q4HcBuffers{
        .hyper = hyper_ref,
        .hc_up = pb_get("pb_hc_up"),
        .hc_norm = pb_get("pb_hc_normed"),
        .hc_norm_fwht = pb_get("pb_hc_normed_fwht"),
        .hc_down = pb_get("pb_hc_down"),
        .inject_pp = pb_get("pb_hc_inject_pp"),
        .inject_unfused = pb_get("pb_hc_inject"),
        .out_norm = out_norm_ref,
    };
  }

  std::vector<StepPatchOffsets> emit_qwen4_packed_qsa_slots(
      Encoder &e, const PackedBatchKey &skey, const std::vector<Ref> &slot_qs,
      const std::vector<Ref> &slot_ks, const std::vector<Ref> &slot_vs,
      const std::vector<Ref> &slot_idx_qks,
      const std::vector<Ref> &slot_mixers,
      const std::vector<Ref> &slot_attn_pos, U32 rows, U32 tag_base) {
    const U32 B = U32(skey.slots.size());
    std::vector<StepPatchOffsets> out_patches(B);
    const bool q4_has_idx = refs.contains("idx_raw");
    if (!q4_has_idx) {
      for (U32 b = 0U; b < B; ++b) {
        e.clear_dynamic_parameter_cache();
        out_patches[b] = emit_mtp_attention_core(
            e, *skey.slots[b], slot_qs[b], slot_ks[b], slot_vs[b],
            slot_mixers[b], slot_attn_pos[b], rows, false, tag_base | b, false);
      }
      return out_patches;
    }

    const U32 rotary_dim = resolve_model_rotary_dim(config);
    const U32 d = U32(config.indexer_head_dim);
    const U32 ratio = U32(config.indexer_compress_ratio);
    const U32 topk = U32(config.indexer_budget / config.indexer_compress_ratio);

    struct SlotQsaMeta {
      bool q4_logical_table = false;
      bool use_yarn = false;
      bool q4_affine = false;
      bool q4_planar_affine = false;
      bool fuse_q4_qk_kv = false;
      U32 q4_kv_mode = 0U;
      U32 kv_cap = 0U;
      Ref table_ref{};
      std::vector<std::byte> attn_params;
    };
    std::vector<SlotQsaMeta> metas(B);

    // Wave A.1: Concurrent per-slot QK RMSNorm + RoPE [+ Paged KV Append].
    for (U32 b = 0U; b < B; ++b) {
      e.clear_dynamic_parameter_cache();
      const auto &sp = *skey.slots[b];
      auto &m = metas[b];
      m.kv_cap = sp.effective_kv_capacity_tokens();
      m.q4_logical_table =
          ((skey.slot_kv_accel_mask & std::uint8_t(1U << b)) != 0U) &&
          sp.mtp_kv_pool->has_logical_table();
      m.use_yarn = ((skey.slot_yarn_mask & std::uint8_t(1U << b)) != 0U) &&
                   sp.rope_yarn_enabled &&
                   sp.rope_yarn_table_ref.buffer != nullptr;
      out_patches[b].qsa_use_rope_pos = m.q4_logical_table;
      m.table_ref = m.q4_logical_table
                        ? Ref{&sp.mtp_kv_pool->logical_table_buffer(), 0,
                              sp.mtp_kv_pool->logical_table_buffer().size()}
                        : Ref{&sp.mtp_kv_pool->table_buffer(), 0,
                              sp.mtp_kv_pool->table_buffer().size()};
      m.q4_affine = (sp.kv_format == KvStorageFormat::Affine4Group128);
      m.q4_planar_affine = m.q4_affine && sp.affine4_nax_ok;
      m.q4_kv_mode = m.q4_affine ? (m.q4_planar_affine ? 2U : 1U) : 0U;
      m.fuse_q4_qk_kv =
          (!sp.allow_decoupled_kv_pool || m.q4_logical_table) &&
          (!m.q4_affine || config.head_dim == 256 || config.head_dim == 128);
      const U32 unique_tag = tag_base | b;
      m.attn_params = words({U32(config.num_attention_heads),
                             U32(config.num_key_value_heads),
                             U32(config.head_dim),
                             rows,
                             unique_tag,
                             m.q4_logical_table ? sp.max_context : m.kv_cap,
                             64U,
                             sp.mtp_kv_pool->physical_pages(),
                             q * 2U,
                             U32(config.head_dim * 2),
                             kv,
                             kv,
                             q * 2U,
                             U32(config.head_dim * 2)});

      if (m.fuse_q4_qk_kv) {
        const auto q4_kv_params = words(
            {U32(config.num_attention_heads), U32(config.num_key_value_heads),
             U32(config.head_dim), rotary_dim, rows, q * 2U,
             U32(config.head_dim * 2), kv, U32(config.head_dim), unique_tag,
             word(float(config.rms_norm_eps)), word(float(config.rope_theta)),
             word(norm_offsets.q_norm), kv, 64U, m.q4_kv_mode, 0U});
        if (m.use_yarn) {
          auto &post = e.emit(
              "qwen_forward", "qwen4_qk_rope_kv_append_yarn",
              {.width = 64,
               .height = U64(rows) * (config.num_attention_heads +
                                      config.num_key_value_heads)},
              {.width = 64},
              {slot_qs[b], slot_ks[b], slot_vs[b],
               direct(q_norm, U64(config.head_dim)),
               direct(k_norm, U64(config.head_dim)), sp.get("mtp_cache_key"),
               sp.get("mtp_cache_value"), m.table_ref, sp.rope_yarn_table_ref},
              (b == 0U));
          out_patches[b].qk_rope_offset = e.dynamic(post, 9, q4_kv_params);
        } else {
          auto &post = e.emit(
              "qwen_forward", "qwen4_qk_rope_kv_append",
              {.width = 64,
               .height = U64(rows) * (config.num_attention_heads +
                                      config.num_key_value_heads)},
              {.width = 64},
              {slot_qs[b], slot_ks[b], slot_vs[b],
               direct(q_norm, U64(config.head_dim)),
               direct(k_norm, U64(config.head_dim)), sp.get("mtp_cache_key"),
               sp.get("mtp_cache_value"), m.table_ref},
              (b == 0U));
          out_patches[b].qk_rope_offset = e.dynamic(post, 8, q4_kv_params);
        }
      } else {
        const auto qk_params =
            words({U32(config.num_attention_heads),
                   U32(config.num_key_value_heads), U32(config.head_dim),
                   rotary_dim, rows, q * 2U, U32(config.head_dim * 2), kv,
                   U32(config.head_dim), unique_tag,
                   word(float(config.rms_norm_eps)),
                   word(float(config.rope_theta)), word(norm_offsets.q_norm),
                   word(norm_offsets.k_norm)});
        if (m.use_yarn) {
          auto &post = e.emit(
              "qwen_forward", "qwen4_qk_rope_yarn",
              {.width = 64,
               .height = U64(rows) * (config.num_attention_heads +
                                      config.num_key_value_heads)},
              {.width = 64},
              {slot_qs[b], slot_ks[b], direct(q_norm, U64(config.head_dim)),
               direct(k_norm, U64(config.head_dim)), sp.rope_yarn_table_ref},
              (b == 0U));
          out_patches[b].qk_rope_offset = e.dynamic(post, 5, qk_params);
        } else {
          auto &post = e.emit(
              "qwen_forward", "qwen4_qk_rope",
              {.width = 64,
               .height = U64(rows) * (config.num_attention_heads +
                                      config.num_key_value_heads)},
              {.width = 64},
              {slot_qs[b], slot_ks[b], direct(q_norm, U64(config.head_dim)),
               direct(k_norm, U64(config.head_dim))},
              (b == 0U));
          out_patches[b].qk_rope_offset = e.dynamic(post, 4, qk_params);
        }
      }
    }

    // Wave A.2: Concurrent per-slot QSA Indexer (slot-owned 64-tok idx_raw ring,
    // idx_pool, idx_q/scores/sel -> 0 cross-slot hazards).
    for (U32 b = 0U; b < B; ++b) {
      e.clear_dynamic_parameter_cache();
      const auto &sp = *skey.slots[b];
      const auto &m = metas[b];
      out_patches[b].index_offset = emit_qwen4_index(
          e, config, sp.max_context, rows, slot_idx_qks[b], sp.get("idx_raw"),
          sp.get("idx_pool"), direct(q4_weights.at("q_layernorm"), d),
          direct(q4_weights.at("k_layernorm"), d), sp.get("idx_q"),
          sp.get("idx_scores"), sp.get("idx_sel"), std::nullopt, std::nullopt,
          m.use_yarn ? sp.rope_yarn_table_ref : Ref{}, Ref{},
          m.q4_logical_table ? m.table_ref : Ref{}, Ref{}, 64U, false, false,
          Ref{}, Ref{}, false, nullptr, true, false, nullptr, Ref{}, Ref{},
          false, gpu_cores);
    }

    // Optional separate KV append if !fuse_q4_qk_kv (synthetic small head_dim).
    bool emitted_any_app = false;
    for (U32 b = 0U; b < B; ++b) {
      const auto &sp = *skey.slots[b];
      const auto &m = metas[b];
      if (m.fuse_q4_qk_kv)
        continue;
      e.clear_dynamic_parameter_cache();
      if (m.q4_planar_affine) {
        std::vector<std::pair<U64, U32>> raw_pos_patches;
        emit_paged_kv_append_affine4_g128(
            e, config, rows, slot_ks[b], slot_vs[b], sp.get("mtp_cache_key"),
            sp.get("mtp_cache_value"), m.table_ref, m.attn_params,
            std::nullopt, std::nullopt, &raw_pos_patches);
        for (const auto &[off, _] : raw_pos_patches)
          mtp_push_unique(out_patches[b].attn_param_offsets, off);
      } else {
        auto &app =
            m.q4_affine
                ? e.emit("qwen_forward",
                         "omlx_m5_forward_paged_kv_append_affine4",
                         {.width = 32,
                          .height = U64(rows) * config.num_key_value_heads},
                         {.width = 32},
                         {slot_ks[b], slot_vs[b], sp.get("mtp_cache_key"),
                          sp.get("mtp_cache_value"), m.table_ref},
                         !emitted_any_app)
                : e.emit("attention_postprocess", "omlx_m5_paged_kv_append",
                         {.width = U64(rows) * kv}, {.width = 128},
                         {slot_ks[b], slot_vs[b], sp.get("mtp_cache_key"),
                          sp.get("mtp_cache_value"), m.table_ref},
                         !emitted_any_app);
        emitted_any_app = true;
        mtp_push_unique(out_patches[b].attn_param_offsets,
                        e.dynamic(app, 5, m.attn_params));
      }
    }

    // Wave B: Concurrent per-slot QSA Sparse Attention (2-pass Wave B1 + B2 by
    // default on Qwen4-35B-A3B; Flash-Next keeps 5fixes self-merge for Affine4).
    const bool is_q4_35b_waveb =
        (config.hidden_size == 2048 && config.num_experts == 256);
    const bool disable_gqa12_mma =
        qwen4_index_env_enabled("OMLX_M5_DISABLE_QSA_GQA12_MMA");
    const bool gqa12_use_2pass =
        qwen4_index_env_bool("OMLX_M5_QSA_GQA12_2PASS", is_q4_35b_waveb);
    const bool allow_self_merge =
        is_q4_35b_waveb
            ? qwen4_index_env_enabled("OMLX_M5_QSA_ALLOW_SELF_MERGE")
            : true;
    const bool bf16_allow_gqa12_mma =
        qwen4_index_env_enabled("OMLX_M5_QSA_BF16_GQA12_MMA");
    const bool gqa12_enable_bt = qwen4_qsa_gqa12_bt_enabled(
        gpu_cores, context.capabilities().device.nax_i8_fp8_layout_available);

    struct PendingMtpMerge {
      U32 b = 0U;
      U32 kv_mode = 0U;
      U32 splits = 0U;
    };
    std::vector<PendingMtpMerge> pending_merges;
    bool first_wave_b1 = true;
    for (U32 b = 0U; b < B; ++b) {
      e.clear_dynamic_parameter_cache();
      const auto &sp = *skey.slots[b];
      const auto &m = metas[b];
      const Ref gate_ref = sub(slot_qs[b], U64(config.head_dim) * 2U);
      if (config.head_dim == 256) {
        const U32 qh = U32(config.num_attention_heads);
        const U32 kvh = U32(config.num_key_value_heads);
        const U32 gqa = qh / kvh;
        const U32 tgs_per_kv = (gqa + 11U) / 12U;
        const bool has_mtp_split = sp.refs.contains("mtp_split_max") &&
                                   sp.refs.contains("mtp_split_sum") &&
                                   sp.refs.contains("mtp_split_out");
        const bool gqa12_tok_ok =
            (rows == 1U) || (is_q4_35b_waveb && gqa12_enable_bt && rows <= 8U);
        const bool gqa12_kv_ok = (m.q4_kv_mode != 0U) || bf16_allow_gqa12_mma;
        const U32 mma_base_tgs = rows * kvh * tgs_per_kv;
        if (!disable_gqa12_mma && gqa12_kv_ok && gqa12_tok_ok && gqa >= 6U &&
            gqa <= 12U && ratio == 4U && mma_base_tgs <= 128U &&
            has_mtp_split) {
          const U64 mma_elem_bytes = (m.q4_kv_mode == 0U) ? 4ULL : 2ULL;
          const U64 meta_unit = U64(rows) * U64(qh) * 4ULL;
          const U64 out_unit = U64(rows) * U64(qh) * 256ULL * mma_elem_bytes;
          const U64 max_meta =
              std::min(sp.get("mtp_split_max").bytes,
                       sp.get("mtp_split_sum").bytes) /
              meta_unit;
          const U64 max_out = sp.get("mtp_split_out").bytes / out_unit;
          const U32 max_fit = U32(std::min<U64>({max_meta, max_out, 64ULL}));
          const U32 total_target_tgs =
              qwen4_qsa_mma_target_tgs(gpu_cores, rows, false);
          const U32 slot_target_tgs =
              std::max<U32>(16U, total_target_tgs / std::max<U32>(1U, B));
          const U32 target_splits = std::max<U32>(
              1U, (slot_target_tgs + mma_base_tgs - 1U) / mma_base_tgs);
          const U32 max_tiles = std::max<U32>(1U, (topk + 4U) / 4U);
          const U32 mma_splits = std::min({target_splits, max_fit, max_tiles});
          if (gqa12_use_2pass && mma_splits >= 2U) {
            const char *partial_fn =
                (m.q4_kv_mode == 2U)
                    ? "qwen4_sparse_attention_gqa12_mma_split_partial_affine4_planar_hd256"
                    : (m.q4_kv_mode == 1U)
                          ? "qwen4_sparse_attention_gqa12_mma_split_partial_affine4_legacy_hd256"
                          : "qwen4_sparse_attention_gqa12_mma_split_partial_bf16_f32_hd256";
            auto &partial = e.emit(
                "qwen_forward", partial_fn,
                {.width = U64(mma_splits) * 128U, .height = mma_base_tgs},
                {.width = 128U},
                {slot_qs[b], sp.get("mtp_cache_key"), sp.get("mtp_cache_value"),
                 sp.get("mtp_split_max"), sp.get("mtp_split_sum"),
                 sp.get("mtp_split_out"), m.table_ref, sp.get("idx_sel")},
                first_wave_b1);
            first_wave_b1 = false;
            mtp_push_unique(out_patches[b].attn_param_offsets,
                            e.dynamic(partial, 8, m.attn_params));
            e.constant(partial, 9,
                       words({ratio, topk, m.q4_kv_mode, mma_splits}));
            pending_merges.push_back(
                PendingMtpMerge{b, m.q4_kv_mode, mma_splits});
            continue;
          }
          if (allow_self_merge && !gqa12_use_2pass && mma_splits >= 1U &&
              sp.mtp_split_done_buf_.buffer != nullptr &&
              sp.mtp_split_done_buf_.bytes >= U64(mma_base_tgs) * 4ULL) {
            const char *mma_fn =
                (m.q4_kv_mode == 2U)
                    ? "qwen4_sparse_attention_gqa12_mma_split_fused_affine4_planar_hd256"
                    : (m.q4_kv_mode == 1U)
                          ? "qwen4_sparse_attention_gqa12_mma_split_fused_affine4_legacy_hd256"
                          : "qwen4_sparse_attention_gqa12_mma_split_fused_bf16_hd256";
            auto &mma = e.emit(
                "qwen_forward", mma_fn,
                {.width = U64(mma_splits) * 128U, .height = mma_base_tgs},
                {.width = 128U},
                {slot_qs[b], gate_ref, sp.get("mtp_cache_key"),
                 sp.get("mtp_cache_value"), slot_mixers[b],
                 sp.get("mtp_split_max"), sp.get("mtp_split_sum"),
                 sp.get("mtp_split_out"), sp.mtp_split_done_buf_, m.table_ref,
                 sp.get("idx_sel")},
                first_wave_b1);
            first_wave_b1 = false;
            mtp_push_unique(out_patches[b].attn_param_offsets,
                            e.dynamic(mma, 11, m.attn_params));
            e.constant(mma, 12,
                       words({ratio, topk, m.q4_kv_mode, mma_splits}));
            continue;
          }
        }
        const U32 fused_tgs_per_kv = (gqa + 2U) / 3U;
        const U32 fused_base_tgs = rows * kvh * fused_tgs_per_kv;
        U32 fused_splits = 0U;
        if (allow_self_merge && m.q4_kv_mode != 0U && rows <= 8U &&
            has_mtp_split && sp.mtp_split_done_buf_.buffer != nullptr &&
            sp.mtp_split_done_buf_.bytes >= U64(fused_base_tgs) * 4ULL &&
            fused_base_tgs <= 128U) {
          const U64 meta_unit = U64(rows) * U64(qh) * 4ULL;
          const U64 out_unit = U64(rows) * U64(qh) * 256ULL * 2ULL;
          const U64 max_meta =
              std::min(sp.get("mtp_split_max").bytes,
                       sp.get("mtp_split_sum").bytes) /
              meta_unit;
          const U64 max_out = sp.get("mtp_split_out").bytes / out_unit;
          const U32 max_fit = U32(std::min<U64>({max_meta, max_out, 64ULL}));
          const U32 target_tgs =
              qwen4_qsa_split_fused_target_tgs(gpu_cores, false);
          const U32 target_splits = std::max<U32>(
              1U, (target_tgs + fused_base_tgs - 1U) / fused_base_tgs);
          fused_splits =
              std::min({target_splits, max_fit, std::max<U32>(1U, topk)});
        }
        if (fused_splits >= 1U) {
          const char *fused_fn =
              (m.q4_kv_mode == 2U)
                  ? "qwen4_sparse_attention_split_fused_affine4_planar_hd256"
                  : (m.q4_kv_mode == 1U)
                        ? "qwen4_sparse_attention_split_fused_affine4_legacy_hd256"
                        : "qwen4_sparse_attention_split_fused_bf16_hd256";
          auto &fused = e.emit(
              "qwen_forward", fused_fn,
              {.width = U64(fused_splits) * 32U, .height = fused_base_tgs},
              {.width = 32U},
              {slot_qs[b], gate_ref, sp.get("mtp_cache_key"),
               sp.get("mtp_cache_value"), slot_mixers[b],
               sp.get("mtp_split_max"), sp.get("mtp_split_sum"),
               sp.get("mtp_split_out"), sp.mtp_split_done_buf_, m.table_ref,
               sp.get("idx_sel")},
              first_wave_b1);
          first_wave_b1 = false;
          mtp_push_unique(out_patches[b].attn_param_offsets,
                          e.dynamic(fused, 11, m.attn_params));
          e.constant(fused, 12,
                     words({ratio, topk, m.q4_kv_mode, fused_splits}));
          continue;
        }
        const U32 tgs_per_tok = kvh * tgs_per_kv;
        const U64 base_tgs = U64(rows) * U64(tgs_per_tok);
        const U32 num_sg = std::min<U32>(4U, (std::min<U32>(12U, gqa) + 2U) / 3U);
        const U32 tg_threads = std::max<U32>(1U, num_sg) * 32U;
        U32 qsa_splits = 1U;
        if (rows <= 8U && base_tgs < 64ULL && has_mtp_split) {
          const U64 meta_unit = U64(rows) * U64(qh) * 4ULL;
          const U64 out_unit =
              U64(rows) * U64(qh) * 256ULL * (m.q4_kv_mode == 0U ? 4ULL : 2ULL);
          const U64 max_meta =
              std::min(sp.get("mtp_split_max").bytes,
                       sp.get("mtp_split_sum").bytes) /
              meta_unit;
          const U64 max_out = sp.get("mtp_split_out").bytes / out_unit;
          const U32 max_fit = U32(std::min<U64>({max_meta, max_out, 64ULL}));
          const U32 total_target_tgs =
              qwen4_qsa_split_2pass_target_tgs(gpu_cores);
          const U32 slot_target_tgs =
              std::max<U32>(16U, total_target_tgs / std::max<U32>(1U, B));
          const U32 target_splits =
              U32((U64(slot_target_tgs) + base_tgs - 1ULL) / base_tgs);
          qsa_splits =
              std::min({target_splits, max_fit, std::max<U32>(1U, topk)});
        }
        if (qsa_splits >= 2U) {
          const char *partial_fn =
              (m.q4_kv_mode == 2U)
                  ? "qwen4_sparse_attention_split_partial_affine4_planar_hd256"
                  : (m.q4_kv_mode == 1U)
                        ? "qwen4_sparse_attention_split_partial_affine4_legacy_hd256"
                        : "qwen4_sparse_attention_split_partial_bf16_f32_hd256";
          auto &partial = e.emit(
              "qwen_forward", partial_fn,
              {.width = U64(qsa_splits) * U64(tg_threads), .height = base_tgs},
              {.width = tg_threads},
              {slot_qs[b], sp.get("mtp_cache_key"), sp.get("mtp_cache_value"),
               sp.get("mtp_split_max"), sp.get("mtp_split_sum"),
               sp.get("mtp_split_out"), m.table_ref, sp.get("idx_sel")},
              first_wave_b1);
          first_wave_b1 = false;
          mtp_push_unique(out_patches[b].attn_param_offsets,
                          e.dynamic(partial, 8, m.attn_params));
          e.constant(partial, 9,
                     words({ratio, topk, m.q4_kv_mode, qsa_splits}));
          pending_merges.push_back(
              PendingMtpMerge{b, m.q4_kv_mode, qsa_splits});
          continue;
        }
        const char *prefill_fn =
            (m.q4_kv_mode == 2U)
                ? "qwen4_sparse_attention_prefill_affine4_planar_hd256"
                : (m.q4_kv_mode == 1U)
                      ? "qwen4_sparse_attention_prefill_affine4_legacy_hd256"
                      : "qwen4_sparse_attention_prefill_bf16_hd256";
        auto &att = e.emit(
            "qwen_forward", prefill_fn,
            {.width = tg_threads, .height = base_tgs},
            {.width = tg_threads},
            {slot_qs[b], gate_ref, sp.get("mtp_cache_key"),
             sp.get("mtp_cache_value"), slot_mixers[b], m.table_ref,
             sp.get("idx_sel")},
            first_wave_b1);
        first_wave_b1 = false;
        mtp_push_unique(out_patches[b].attn_param_offsets,
                        e.dynamic(att, 7, m.attn_params));
        e.constant(att, 8, words({ratio, topk, m.q4_kv_mode, 1U}));
        continue;
      }
      const U32 qsa_gqa =
          U32(config.num_attention_heads / config.num_key_value_heads);
      const U32 qsa_hptg = std::min(8U, std::max(1U, qsa_gqa));
      const U32 qsa_tgs_per_tok =
          U32(config.num_key_value_heads) *
          ((qsa_gqa + qsa_hptg - 1U) / qsa_hptg);
      auto &att = e.emit(
          "qwen_forward", "qwen4_sparse_attention",
          {.width = 32U * qsa_hptg, .height = U64(rows) * qsa_tgs_per_tok},
          {.width = 32U * qsa_hptg},
          {slot_qs[b], gate_ref, sp.get("mtp_cache_key"),
           sp.get("mtp_cache_value"), slot_mixers[b], m.table_ref,
           sp.get("idx_sel")},
          first_wave_b1);
      first_wave_b1 = false;
      mtp_push_unique(out_patches[b].attn_param_offsets,
                      e.dynamic(att, 7, m.attn_params));
      e.constant(att, 8, words({ratio, topk, m.q4_kv_mode, 0U}));
    }
    const U32 qh = U32(config.num_attention_heads);
    for (std::size_t m_idx = 0; m_idx < pending_merges.size(); ++m_idx) {
      e.clear_dynamic_parameter_cache();
      const auto &pm = pending_merges[m_idx];
      const auto &sp = *skey.slots[pm.b];
      const auto &m = metas[pm.b];
      const Ref gate_ref = sub(slot_qs[pm.b], U64(config.head_dim) * 2U);
      const char *merge_fn =
          (pm.kv_mode == 0U) ? "qwen4_sparse_attention_split_merge_f32_hd256"
                             : "qwen4_sparse_attention_split_merge_hd256";
      auto &merge = e.emit(
          "qwen_forward", merge_fn,
          {.width = 128U, .height = U64(rows) * U64(qh)}, {.width = 128U},
          {gate_ref, sp.get("mtp_split_max"), sp.get("mtp_split_sum"),
           sp.get("mtp_split_out"), slot_mixers[pm.b]},
          (m_idx == 0U));
      mtp_push_unique(out_patches[pm.b].attn_param_offsets,
                      e.dynamic(merge, 5, m.attn_params));
      e.constant(merge, 6, words({ratio, topk, pm.kv_mode, pm.splits}));
    }
    return out_patches;
  }

  StepPatchOffsets emit_slot_attention_only(Encoder &e, const Impl &sp,
                                            Ref slot_q, Ref slot_k, Ref slot_v,
                                            Ref slot_mixer, Ref slot_attn_pos,
                                            U32 max_rows, U32 unique_tag) {
    return emit_mtp_attention_core(e, sp, slot_q, slot_k, slot_v, slot_mixer,
                                   slot_attn_pos, max_rows, false, unique_tag);
  }

  static constexpr U32 kMaxPackedFoldTokens = 5U;

  PackedBatchProfile compile_packed_batch(const PackedBatchKey &skey) {
    const U32 B = U32(skey.slots.size());
    const U32 max_k = skey.max_k;
    const U32 fold_cap = kMaxPackedFoldTokens * B;
    Fnv1a64 kh;
    kh.u64(B);
    kh.u64(max_k);
    kh.u64(skey.slot_yarn_mask);
    kh.u64(skey.slot_kv_accel_mask);
    for (const auto *sp : skey.slots) {
      kh.u64(sp->owner_id);
    }

    PackedBatchProfile out;
    out.key = skey;
    Encoder e(context, libraries, fold_cap,
              "mtp.packed.b" + std::to_string(B) + ".k" +
                  std::to_string(max_k) + "." + kh.hex() + plan_key_suffix());

    auto emit_shared_head_sample_latch = [&](U32 d, Ref head_in,
                                             Ref chain_src = {},
                                             U32 chain_cols = 0U,
                                             bool copy_chain_hidden = true) {
      e.begin_stage("packed.d" + std::to_string(d) + ".head_sample");
      e.profile.capacity = B;
      e.clear_dynamic_parameter_cache();
      Ref head_proj_in = head_in;
      if (spinquant_r1_cache) {
        linear_spinquant_r1(e, spinquant_r1_cache->head_rot_w,
                            spinquant_r1_cache->head_rot_tw, head_in,
                            pb_get("pb_spinquant_head"), B);
        head_proj_in = pb_get("pb_spinquant_head");
      }
      emit_linear(e, head, head_proj_in, pb_get("pb_logits"), v, h, B);

      Ref step_sampled{pb_get("pb_sampled").buffer, U64(d) * B * 8ULL,
                       U64(B) * 8ULL};
      Ref step_cids{pb_get("pb_compact_ids").buffer,
                    U64(d) * B * U64(kMaxGpuTopK) * 4ULL,
                    U64(B) * U64(kMaxGpuTopK) * 4ULL};
      Ref step_cscores{pb_get("pb_compact_scores").buffer,
                       U64(d) * B * U64(kMaxGpuTopK) * 4ULL,
                       U64(B) * U64(kMaxGpuTopK) * 4ULL};
      std::vector<PositionSamplingRow> srow_init(B);
      for (U32 b = 0U; b < B; ++b) {
        srow_init[b].seed = 0x10000ULL + U64(d) * 16ULL + U64(b);
      }
      const auto srow_raw =
          std::as_bytes(std::span<const PositionSamplingRow>(srow_init));
      const std::vector<std::byte> srow_bytes(srow_raw.begin(), srow_raw.end());

      auto &smp1 = e.emit("position_sampling",
                          "omlx_m5_position_sample_logits_stage1",
                          {.width = 64U * 256U, .height = B}, {.width = 256U},
                          {pb_get("pb_logits"), pb_get("pb_argmax_parts")});
      mtp_push_unique(out.step_sample_offsets[d], e.dynamic(smp1, 2, srow_bytes));
      e.constant(smp1, 3, words({v, B, B, 0U}));

      auto &smp2 = e.emit(
          "position_sampling", "omlx_m5_position_sample_logits_stage2",
          {.width = 256U, .height = B}, {.width = 256U},
          {pb_get("pb_logits"), pb_get("pb_argmax_parts"), step_sampled,
           step_cids, step_cscores});
      mtp_push_unique(out.step_sample_offsets[d], e.dynamic(smp2, 5, srow_bytes));
      e.constant(smp2, 6, words({v, B, B, 0U}));

      const bool write_chain = (d + 1U < max_k);
      if (write_chain) {
        const Ref latch_src = chain_src.buffer ? chain_src : head_in;
        const U32 eff_cols =
            copy_chain_hidden ? (chain_cols ? chain_cols : h) : 0U;
        const MtpLatchBatchParamsHost latch_p{.batch_size = B,
                                              .hidden = eff_cols,
                                              .step_index = d,
                                              .write_chain = 1U};
        const U64 latch_w =
            copy_chain_hidden ? (U64((eff_cols + 255U) / 256U) * 256ULL) : 32ULL;
        auto &lt = e.emit("mtp_forward", "omlx_m5_mtp_latch_chain_batch",
                          {.width = latch_w, .height = B},
                          {.width = std::min<U64>(256ULL, latch_w), .height = 1U},
                          {step_sampled, latch_src, pb_get("pb_proposal_out"),
                           pb_get("pb_chain_tokens"), pb_get("pb_chain_hidden")});
        e.dynamic(lt, 5, struct_bytes(latch_p));
      }
    };

    if (config.is_qwen4_exp) {
      const U32 w = trunk_width();
      const U32 streams = U32(config.hc_count);
      const bool q4_has_idx = refs.contains("idx_raw");
      const U32 idx_cols =
          q4_has_idx
              ? (U32(config.indexer_n_heads + 1) * U32(config.indexer_head_dim))
              : 0U;
      const MtpSlotLayoutParamsHost q4_layout_init{.batch_size = B,
                                                   .q_cols = 2U * q,
                                                   .kv_cols = kv,
                                                   .mixer_cols = q,
                                                   .hidden = w};
      const MtpSlotLayoutParamsHost q4_hyper_layout_init{.batch_size = B,
                                                         .q_cols = 0U,
                                                         .kv_cols = 0U,
                                                         .mixer_cols = w,
                                                         .hidden = w};
      const MtpSlotLayoutParamsHost q4_idx_layout_init{.batch_size = B,
                                                       .q_cols = idx_cols,
                                                       .kv_cols = 0U,
                                                       .mixer_cols = 0U,
                                                       .hidden = 0U};
      const Q4HcBuffers pb_hc_bufs =
          make_packed_q4_hc_buffers(pb_get("pb_hc_hidden"), get("norm"));

      auto emit_q4_shared_qkv_idx = [&](std::optional<U32> explicit_t) {
        const U32 t_rows = explicit_t.value_or(fold_cap);
        if (t_rows >= 2U && t_rows <= 24U && q4_has_idx &&
            std::getenv("OMLX_M5_DISABLE_QKV_IDX_CONCAT4") == nullptr &&
            try_hybrid_concat4_qkv_idx_bm8(e, explicit_t)) {
          return;
        }
        if (t_rows >= 2U && t_rows <= 24U &&
            try_hybrid_concat3_qkv_bm8(e, explicit_t)) {
          if (q4_has_idx) {
            emit_linear(e, q4_weights.at("index_qk_proj"), get("norm"),
                        get("idx_qk"), idx_cols, h, explicit_t);
          }
          return;
        }
        if (try_concat_qkv_nax(e, explicit_t)) {
          emit_split3(e, get("qkv_concat"), get("query"), get("key"),
                      get("value"), 2U * q, kv, kv, explicit_t);
        } else {
          emit_linear(e, q_proj, get("norm"), get("query"), 2U * q, h,
                      explicit_t);
          emit_linear(e, k_proj, get("norm"), get("key"), kv, h, explicit_t);
          emit_linear(e, v_proj, get("norm"), get("value"), kv, h, explicit_t);
        }
        if (q4_has_idx) {
          emit_linear(e, q4_weights.at("index_qk_proj"), get("norm"),
                      get("idx_qk"), idx_cols, h, explicit_t);
        }
      };

      auto emit_q4_shared_mlp = [&](U32 rows, bool dynamic_rows,
                                    std::optional<U32> explicit_t) {
        if (!moe_layer) {
          if (!try_linear_swiglu(e, mlp_gate, mlp_up, get("norm"),
                                 get("product"), f, h, explicit_t)) {
            emit_linear(e, mlp_gate, get("norm"), get("gate"), f, h,
                        explicit_t);
            emit_linear(e, mlp_up, get("norm"), get("up"), f, h, explicit_t);
            auto &sw = e.emit("mlp", "omlx_m5_swiglu_a16",
                              {.width = 32U, .height = U64(rows) * (f / 32U)},
                              {.width = 32U},
                              {get("gate"), get("up"), get("product")});
            if (dynamic_rows) {
              e.dynamic(sw, 3, words({rows, f, f / 32U, 0U}), 0U, {}, 1U);
            } else {
              e.dynamic(sw, 3, words({rows, f, f / 32U, 0U}));
            }
          }
          emit_linear(e, mlp_down, get("product"), get("delta"), h, f,
                      explicit_t);
        } else {
          emit_moe_mlp(e, rows, dynamic_rows, explicit_t);
        }
      };

      // -------------------------------------------------------------------
      // Qwen4 Step d = 0: Packed 4-stream dynamic fold (M0 <= 5*B) + [B, V]
      // -------------------------------------------------------------------
      e.profile.capacity = fold_cap;
      e.begin_stage("packed.d0.stem");
      emit_embedding_only(e, get("fold_tokens"), fold_cap, true);

      out.d0_stem_offsets.resize(B);
      for (U32 b = 0U; b < B; ++b) {
        e.clear_dynamic_parameter_cache();
        const auto &sp = *skey.slots[b];
        Ref dst_slot = mtp_row_slice_ref(
            pb_get("pb_slot_hyper"), b * kMaxPackedFoldTokens,
            kMaxPackedFoldTokens, w);
        auto &sel = e.emit(
            "qwen_forward", "qwen4_stem_select",
            {.width = U64(kMaxPackedFoldTokens) * w}, {.width = 128U},
            {sp.local_trunk_ref, sp.get("pending_trunk_normed"),
             sp.get("chain_hidden"), dst_slot},
            b > 0U ? std::optional<bool>{false} : std::nullopt);
        out.d0_stem_offsets[b] =
            e.dynamic(sel, 4, words({w, 1U, 0U, streams, 0xFF000000U | b}));
      }
      {
        e.clear_dynamic_parameter_cache();
        const U64 grid_x = U64((w + 127U) / 128U) * 128U;
        auto &gh = e.emit("mtp_forward", "omlx_m5_mtp_gather_mixer_slots",
                          {.width = grid_x, .height = U64(fold_cap)},
                          {.width = 128U},
                          {pb_get("pb_slot_hyper"), pb_get("pb_hc_hidden")});
        mtp_push_unique(out.d0_hyper_layout_offsets,
                        e.dynamic(gh, 2, struct_bytes(q4_hyper_layout_init)));
      }
      e.clear_dynamic_parameter_cache();
      q4_stem_from_hyper(e, pb_get("pb_hc_hidden"), pb_get("pb_hc_hidden"),
                         pb_get("pb_hc_normed"), pb_get("pb_hc_up"), fold_cap,
                         true);

      e.begin_stage("packed.d0.layer0");
      e.clear_dynamic_parameter_cache();
      q4_hc_read_with(e, mtp_prefix + "layers.0.attn_hyper_connection.",
                      fold_cap, true, true, pb_hc_bufs);
      emit_q4_shared_qkv_idx(std::nullopt);

      {
        e.clear_dynamic_parameter_cache();
        const U32 max_cols = std::max(2U * q, kv);
        const U64 grid_x = U64((max_cols + 127U) / 128U) * 128U;
        auto &sc = e.emit("mtp_forward", "omlx_m5_mtp_scatter_qkv_slots",
                          {.width = grid_x, .height = U64(fold_cap)},
                          {.width = 128U},
                          {get("query"), get("key"), get("value"),
                           pb_get("pb_slot_query"), pb_get("pb_slot_key"),
                           pb_get("pb_slot_value")},
                          true);
        mtp_push_unique(out.d0_layout_offsets,
                        e.dynamic(sc, 6, struct_bytes(q4_layout_init)));
      }
      if (q4_has_idx) {
        e.clear_dynamic_parameter_cache();
        const U64 grid_x = U64((idx_cols + 127U) / 128U) * 128U;
        auto &sc_idx = e.emit(
            "mtp_forward", "omlx_m5_mtp_scatter_qkv_slots",
            {.width = grid_x, .height = U64(fold_cap)}, {.width = 128U},
            {get("idx_qk"), get("idx_qk"), get("idx_qk"),
             pb_get("pb_slot_idx_qk"), pb_get("pb_slot_idx_qk"),
             pb_get("pb_slot_idx_qk")},
            false);
        mtp_push_unique(out.d0_idx_layout_offsets,
                        e.dynamic(sc_idx, 6, struct_bytes(q4_idx_layout_init)));
      }

      {
        std::vector<Ref> s_q(B), s_k(B), s_v(B), s_idx(B), s_mix(B), s_pos(B);
        for (U32 b = 0U; b < B; ++b) {
          s_q[b] = mtp_row_slice_ref(pb_get("pb_slot_query"), 5U * b, 5U, 2U * q);
          s_k[b] = mtp_row_slice_ref(pb_get("pb_slot_key"), 5U * b, 5U, kv);
          s_v[b] = mtp_row_slice_ref(pb_get("pb_slot_value"), 5U * b, 5U, kv);
          if (q4_has_idx) {
            s_idx[b] = mtp_row_slice_ref(pb_get("pb_slot_idx_qk"), 5U * b, 5U,
                                         idx_cols);
          }
          s_mix[b] = mtp_row_slice_ref(pb_get("pb_slot_mixer"), 5U * b, 5U, q);
          s_pos[b] = Ref{pb_get("pb_attn_pos").buffer, U64(b) * 64ULL, 64ULL};
        }
        out.d0_slot_attn = emit_qwen4_packed_qsa_slots(
            e, skey, s_q, s_k, s_v, s_idx, s_mix, s_pos, kMaxPackedFoldTokens,
            0xFF000000U);
      }

      {
        e.clear_dynamic_parameter_cache();
        const U64 grid_x = U64((q + 127U) / 128U) * 128U;
        auto &ga = e.emit("mtp_forward", "omlx_m5_mtp_gather_mixer_slots",
                          {.width = grid_x, .height = U64(fold_cap)},
                          {.width = 128U},
                          {pb_get("pb_slot_mixer"), get("mixer")});
        mtp_push_unique(out.d0_layout_offsets,
                        e.dynamic(ga, 2, struct_bytes(q4_layout_init)));
      }

      e.clear_dynamic_parameter_cache();
      emit_linear(e, o_proj, get("mixer"), get("delta"), h, q, std::nullopt);
      q4_write_with(e, fold_cap, true, pb_hc_bufs);
      q4_hc_read_with(e, mtp_prefix + "layers.0.mlp_hyper_connection.",
                      fold_cap, true, true, pb_hc_bufs);
      emit_q4_shared_mlp(fold_cap, true, std::nullopt);
      q4_materialize_post_mlp_hyper(e, fold_cap, true, pb_hc_bufs);
      out.d0_patch_count = e.profile.patches.size();

      e.profile.capacity = B;
      e.clear_dynamic_parameter_cache();
      {
        const U64 grid_x = U64((w + 127U) / 128U) * 128U;
        auto &ex = e.emit("mtp_forward", "omlx_m5_mtp_extract_last_rows",
                          {.width = grid_x, .height = B}, {.width = 128U},
                          {pb_get("pb_hc_hidden"), pb_get("pb_chain_hidden")});
        mtp_push_unique(out.d0_layout_offsets,
                        e.dynamic(ex, 2, struct_bytes(q4_layout_init)));
      }
      {
        const Q4HcBuffers final_d0_bufs = make_packed_q4_hc_buffers(
            pb_get("pb_chain_hidden"), pb_get("pb_last_norm"));
        q4_hc_read_with(e, mtp_prefix + "hyper_connection_mixer.", B, false,
                        false, final_d0_bufs);
      }
      emit_shared_head_sample_latch(0U, pb_get("pb_last_norm"),
                                    pb_get("pb_chain_hidden"), w,
                                    /*copy_chain_hidden=*/false);

      // -------------------------------------------------------------------
      // Qwen4 Steps d = 1 .. max_k - 1: Fixed [B, 4*H] chained drafts
      // -------------------------------------------------------------------
      for (U32 d = 1U; d < max_k; ++d) {
        e.profile.capacity = B;
        e.clear_dynamic_parameter_cache();
        e.begin_stage("packed.d" + std::to_string(d) + ".stem");
        emit_embedding_only(e, pb_get("pb_chain_tokens"), B, false);
        q4_stem_from_hyper(e, pb_get("pb_chain_hidden"), pb_get("pb_hc_hidden"),
                           pb_get("pb_hc_normed"), pb_get("pb_hc_up"), B,
                           false);

        e.begin_stage("packed.d" + std::to_string(d) + ".layer0");
        e.clear_dynamic_parameter_cache();
        q4_hc_read_with(e, mtp_prefix + "layers.0.attn_hyper_connection.", B,
                        false, true, pb_hc_bufs);
        emit_q4_shared_qkv_idx(B);

        {
          std::vector<Ref> s_q(B), s_k(B), s_v(B), s_idx(B), s_mix(B), s_pos(B);
          for (U32 b = 0U; b < B; ++b) {
            s_q[b] = mtp_row_slice_ref(get("query"), b, 1U, 2U * q);
            s_k[b] = mtp_row_slice_ref(get("key"), b, 1U, kv);
            s_v[b] = mtp_row_slice_ref(get("value"), b, 1U, kv);
            if (q4_has_idx) {
              s_idx[b] = mtp_row_slice_ref(get("idx_qk"), b, 1U, idx_cols);
            }
            s_mix[b] = mtp_row_slice_ref(get("mixer"), b, 1U, q);
            s_pos[b] = Ref{pb_get("pb_attn_pos").buffer,
                           U64(d * 8U + b) * 64ULL, 64ULL};
          }
          out.chain_slot_attn[d] = emit_qwen4_packed_qsa_slots(
              e, skey, s_q, s_k, s_v, s_idx, s_mix, s_pos, 1U,
              0xFF000000U | (d << 8U));
        }

        e.clear_dynamic_parameter_cache();
        emit_linear(e, o_proj, get("mixer"), get("delta"), h, q, B);
        q4_write_with(e, B, false, pb_hc_bufs);
        q4_hc_read_with(e, mtp_prefix + "layers.0.mlp_hyper_connection.", B,
                        false, true, pb_hc_bufs);
        emit_q4_shared_mlp(B, false, B);
        q4_write_with(e, B, false, pb_hc_bufs);
        q4_hc_read_with(e, mtp_prefix + "hyper_connection_mixer.", B, false,
                        false, pb_hc_bufs);

        emit_shared_head_sample_latch(d, get("norm"), pb_get("pb_hc_hidden"), w,
                                      /*copy_chain_hidden=*/true);
      }

      e.profile.capacity = fold_cap;
      out.profile = e.finish(true);
      return out;
    }

    const MtpSlotLayoutParamsHost layout_init{
        .batch_size = B,
        .q_cols = 2U * q,
        .kv_cols = kv,
        .mixer_cols = q,
        .hidden = h};

    // ---------------------------------------------------------------------
    // Step d = 0: Packed dynamic fold (M0 = sum(c_b) <= 5*B) + [B, V] head
    // ---------------------------------------------------------------------
    e.profile.capacity = fold_cap;
    e.begin_stage("packed.d0.stem");
    emit_embedding_only(e, get("fold_tokens"), fold_cap, true);

    const bool d0_dual_fc = use_fc_dual_bf16(fold_cap);
    out.d0_stem_offsets.resize(B);
    for (U32 b = 0U; b < B; ++b) {
      const auto &sp = *skey.slots[b];
      Ref slot_trunk_ref = sp.local_trunk_ref;
      if (spinquant_r1_cache) {
        Ref dst_slot = mtp_row_slice_ref(
            pb_get("pb_slot_trunk_unrot"), b * kMaxPackedFoldTokens,
            kMaxPackedFoldTokens, h);
        linear_spinquant_r1(e, spinquant_r1_cache->emb_unrot_w,
                            spinquant_r1_cache->emb_unrot_tw,
                            sp.local_trunk_ref, dst_slot, kMaxPackedFoldTokens);
        slot_trunk_ref = dst_slot;
      }
      const MtpStemNormsOffsetParamsHost stem_p{
          .hidden = h,
          .rows = 1U,
          .cond_mode = 0U,
          .write_concat = d0_dual_fc ? 0U : 1U,
          .trunk_row_base = 0U,
          .io_row_base = 0xFF000000U | b,
          .epsilon = float(config.rms_norm_eps),
          .target_norm_offset = effective_target_norm_offset(),
          .emb_norm_offset = norm_offsets.pre_fc_norm_embedding,
          .hid_norm_offset = norm_offsets.pre_fc_norm_hidden,
      };
      auto &sn = e.emit(
          "mtp_forward", "omlx_m5_mtp_stem_norms_offset",
          {.width = 128U, .height = kMaxPackedFoldTokens, .depth = 2U},
          {.width = 128U, .height = 1U, .depth = 1U},
          {get("embed_out"), slot_trunk_ref,
           sp.get("pending_trunk_normed"), pb_get("pb_chain_hidden"),
           effective_target_norm_ref(), direct(pre_fc_norm_embedding, h),
           direct(pre_fc_norm_hidden, h), get("stem_e"), get("stem_h"),
           get("stem_concat")});
      out.d0_stem_offsets[b] = e.dynamic(sn, 10, struct_bytes(stem_p));
    }
    emit_fc_only(e, fold_cap, true);

    e.begin_stage("packed.d0.layer0");
    e.clear_dynamic_parameter_cache();
    emit_norm(e, input_norm, norm_offsets.input_layernorm, get("hidden"),
              get("norm"), fold_cap, true);
    if (try_concat_qkv_nax(e, std::nullopt)) {
      emit_split3(e, get("qkv_concat"), get("query"), get("key"), get("value"),
                  2U * q, kv, kv, std::nullopt);
    } else {
      emit_linear(e, q_proj, get("norm"), get("query"), 2U * q, h, std::nullopt);
      emit_linear(e, k_proj, get("norm"), get("key"), kv, h, std::nullopt);
      emit_linear(e, v_proj, get("norm"), get("value"), kv, h, std::nullopt);
    }

    {
      const U32 max_cols = std::max(2U * q, kv);
      const U64 grid_x = U64((max_cols + 127U) / 128U) * 128U;
      auto &sc = e.emit("mtp_forward", "omlx_m5_mtp_scatter_qkv_slots",
                        {.width = grid_x, .height = U64(fold_cap)},
                        {.width = 128U},
                        {get("query"), get("key"), get("value"),
                         pb_get("pb_slot_query"), pb_get("pb_slot_key"),
                         pb_get("pb_slot_value")});
      mtp_push_unique(out.d0_layout_offsets,
                      e.dynamic(sc, 6, struct_bytes(layout_init)));
    }
    out.d0_slot_attn.resize(B);
    for (U32 b = 0U; b < B; ++b) {
      Ref slot_pos{pb_get("pb_attn_pos").buffer, U64(b) * 64ULL, 64ULL};
      out.d0_slot_attn[b] = emit_slot_attention_only(
          e, *skey.slots[b],
          mtp_row_slice_ref(pb_get("pb_slot_query"), 5U * b, 5U, 2U * q),
          mtp_row_slice_ref(pb_get("pb_slot_key"), 5U * b, 5U, kv),
          mtp_row_slice_ref(pb_get("pb_slot_value"), 5U * b, 5U, kv),
          mtp_row_slice_ref(pb_get("pb_slot_mixer"), 5U * b, 5U, q), slot_pos,
          kMaxPackedFoldTokens, 0xFF000000U | b);
    }
    {
      const U64 grid_x = U64((q + 127U) / 128U) * 128U;
      auto &ga = e.emit("mtp_forward", "omlx_m5_mtp_gather_mixer_slots",
                        {.width = grid_x, .height = U64(fold_cap)},
                        {.width = 128U},
                        {pb_get("pb_slot_mixer"), get("mixer")});
      mtp_push_unique(out.d0_layout_offsets,
                      e.dynamic(ga, 2, struct_bytes(layout_init)));
    }

    emit_linear(e, o_proj, get("mixer"), get("delta"), h, q, std::nullopt);
    emit_add_norm(e, post_attn_norm, norm_offsets.post_attention_layernorm,
                  get("hidden"), get("delta"), get("norm"), fold_cap, true);
    if (!moe_layer) {
      if (!try_linear_swiglu(e, mlp_gate, mlp_up, get("norm"), get("product"),
                             f, h, std::nullopt)) {
        emit_linear(e, mlp_gate, get("norm"), get("gate"), f, h, std::nullopt);
        emit_linear(e, mlp_up, get("norm"), get("up"), f, h, std::nullopt);
        auto &sw = e.emit("mlp", "omlx_m5_swiglu_a16",
                          {.width = 32U, .height = U64(fold_cap) * (f / 32U)},
                          {.width = 32U},
                          {get("gate"), get("up"), get("product")});
        e.dynamic(sw, 3, words({fold_cap, f, f / 32U, 0U}), 0U, {}, 1U);
      }
      emit_linear(e, mlp_down, get("product"), get("delta"), h, f, std::nullopt);
    } else {
      emit_moe_mlp(e, fold_cap, true, std::nullopt);
    }
    emit_add_norm(e, mtp_final_norm, norm_offsets.final_norm, get("hidden"),
                  get("delta"), get("norm"), fold_cap, true);
    out.d0_patch_count = e.profile.patches.size();

    e.profile.capacity = B;
    e.clear_dynamic_parameter_cache();
    {
      const U64 grid_x = U64((h + 127U) / 128U) * 128U;
      auto &ex = e.emit("mtp_forward", "omlx_m5_mtp_extract_last_rows",
                        {.width = grid_x, .height = B}, {.width = 128U},
                        {get("norm"), pb_get("pb_last_norm")});
      mtp_push_unique(out.d0_layout_offsets,
                      e.dynamic(ex, 2, struct_bytes(layout_init)));
    }
    emit_shared_head_sample_latch(0U, pb_get("pb_last_norm"));

    // ---------------------------------------------------------------------
    // Steps d = 1 .. max_k - 1: Fixed [B, H] chained drafts (NO scatter/gather!)
    // ---------------------------------------------------------------------
    for (U32 d = 1U; d < max_k; ++d) {
      e.profile.capacity = B;
      e.clear_dynamic_parameter_cache();
      e.begin_stage("packed.d" + std::to_string(d) + ".stem");
      emit_stem(e, pb_get("pb_chain_tokens"), local_trunk_ref, B, 2U, false,
                nullptr, nullptr, nullptr, nullptr, pb_get("pb_chain_hidden"));

      e.begin_stage("packed.d" + std::to_string(d) + ".layer0");
      e.clear_dynamic_parameter_cache();
      emit_norm(e, input_norm, norm_offsets.input_layernorm, get("hidden"),
                get("norm"), B, false);
      if (try_concat_qkv_nax(e, B)) {
        emit_split3(e, get("qkv_concat"), get("query"), get("key"), get("value"),
                    2U * q, kv, kv, B);
      } else {
        emit_linear(e, q_proj, get("norm"), get("query"), 2U * q, h, B);
        emit_linear(e, k_proj, get("norm"), get("key"), kv, h, B);
        emit_linear(e, v_proj, get("norm"), get("value"), kv, h, B);
      }

      out.chain_slot_attn[d].resize(B);
      for (U32 b = 0U; b < B; ++b) {
        Ref slot_pos{pb_get("pb_attn_pos").buffer,
                     U64(d * 8U + b) * 64ULL, 64ULL};
        out.chain_slot_attn[d][b] = emit_slot_attention_only(
            e, *skey.slots[b],
            mtp_row_slice_ref(get("query"), b, 1U, 2U * q),
            mtp_row_slice_ref(get("key"), b, 1U, kv),
            mtp_row_slice_ref(get("value"), b, 1U, kv),
            mtp_row_slice_ref(get("mixer"), b, 1U, q), slot_pos, 1U,
            0xFF000000U | (d << 8U) | b);
      }

      emit_linear(e, o_proj, get("mixer"), get("delta"), h, q, B);
      emit_add_norm(e, post_attn_norm, norm_offsets.post_attention_layernorm,
                    get("hidden"), get("delta"), get("norm"), B, false);
      if (!moe_layer) {
        if (!try_linear_swiglu(e, mlp_gate, mlp_up, get("norm"), get("product"),
                               f, h, B)) {
          emit_linear(e, mlp_gate, get("norm"), get("gate"), f, h, B);
          emit_linear(e, mlp_up, get("norm"), get("up"), f, h, B);
          auto &sw = e.emit("mlp", "omlx_m5_swiglu_a16",
                            {.width = 32U, .height = U64(B) * (f / 32U)},
                            {.width = 32U},
                            {get("gate"), get("up"), get("product")});
          e.dynamic(sw, 3, words({B, f, f / 32U, 0U}));
        }
        emit_linear(e, mlp_down, get("product"), get("delta"), h, f, B);
      } else {
        emit_moe_mlp(e, B, false, B);
      }
      emit_add_norm(e, mtp_final_norm, norm_offsets.final_norm, get("hidden"),
                    get("delta"), get("norm"), B, false);

      emit_shared_head_sample_latch(d, get("norm"));
    }

    e.profile.capacity = fold_cap;
    out.profile = e.finish(true);
    return out;
  }

  PackedBatchProfile &acquire_packed_batch(const PackedBatchKey &key) {
    for (auto it = packed_cache_.begin(); it != packed_cache_.end(); ++it) {
      if (it->key == key) {
        if (it != packed_cache_.begin()) {
          auto hit = std::move(*it);
          packed_cache_.erase(it);
          packed_cache_.push_front(std::move(hit));
        }
        return packed_cache_.front();
      }
    }
    if (packed_cache_.size() >= 8U) {
      packed_cache_.pop_back();
    }
    packed_cache_.push_front(compile_packed_batch(key));
    return packed_cache_.front();
  }

  static std::atomic<U64> next_owner_id_;
  U64 owner_id = next_owner_id_.fetch_add(1ULL, std::memory_order_relaxed);
  const MetalContext &context;
  const MaterializedModel &mtp_weights;
  QwenModelConfig config;
  U32 max_context = 0;
  MaterializedWeightView embedding, head, target_final_norm;
  Ref local_trunk_ref{}, delegated_trunk_ref{};
  float target_norm_offset = 0.0F;
  std::filesystem::path libraries;
  LinearNumericPolicy linear_policy = LinearNumericPolicy::Legacy;
  SamplingContract sampling_contract = SamplingContract::LegacyRejectionV1;
  KvStorageFormat kv_format = KvStorageFormat::BFloat16;
  U32 gpu_cores = 64U;
  RopeScalingConfig rope_scaling_config{};
  EffectiveRopeScaling effective_rope_scaling_{};
  bool allow_decoupled_kv_pool = false;
  bool rope_yarn_enabled = false;
  Ref rope_yarn_table_ref{};

  std::string mtp_prefix;
  U32 h = 0, f = 0, shared_f = 0, v = 0, q = 0, kv = 0, priming_cap = 0;
  bool moe_layer = false;

  MaterializedWeightView pre_fc_norm_embedding, pre_fc_norm_hidden, fc_weight,
      fc_hidden;
  std::map<std::string, MaterializedWeightView> q4_weights;
  U32 trunk_width() const { return h * U32(config.hc_count); }
  MaterializedWeightView input_norm, q_proj, k_proj, v_proj, o_proj, q_norm,
      k_norm, post_attn_norm, mtp_final_norm;
  MaterializedWeightView mlp_gate, mlp_up, mlp_down;
  MaterializedWeightView moe_router, moe_gate, moe_up, moe_down,
      shared_gate_proj, shared_up_proj, shared_down_proj, shared_expert_gate;
  MtpNormOffsets norm_offsets{};

  std::vector<std::unique_ptr<MetalBuffer>> buffers;
  std::vector<MetalBuffer *> clear_on_reset_buffers;
  std::map<std::string, Ref> refs;
  std::vector<std::unique_ptr<MetalBuffer>> pb_buffers;
  std::map<std::string, Ref> pb_refs;
  std::deque<PackedBatchProfile> packed_cache_;
  std::shared_ptr<SharedKv> shared_kv;
  std::shared_ptr<KvPagePool> mtp_kv_pool;
  std::function<bool()> kv_reclaimer;

  bool affine4_nax_ok = false;
  bool flash_nax_prefill_ok = false;
  bool split_attn_ok = false;
  bool bf16_nax_enabled = false;
  bool kl32_enabled = false;
  MoeNaxWorkspace moe_nax_ws;
  std::unordered_map<std::string, bool> optional_kernel_cache_{};

  bool has_optional_kernel(const std::string &lib, const std::string &fn) {
    const std::string key = lib + "." + fn;
    if (const auto it = optional_kernel_cache_.find(key);
        it != optional_kernel_cache_.end()) {
      return it->second;
    }
    bool ok = false;
    const auto path = libraries / ("omlx_m5_" + lib + ".metallib");
    if (std::filesystem::is_regular_file(path) && !context.warmup_sealed()) {
      try {
        const std::string lib_key = "qwen.forward.library." + lib;
        context.register_library({.key = lib_key, .path = path});
        (void)context.warmup_pipeline(
            {.key = "qwen.forward." + fn,
             .library_key = lib_key,
             .function_name = fn,
             .variant = "fixed-qwen",
             .support_indirect_command_buffers =
                 context.capabilities().profile.compute_icb_eligible});
        ok = true;
      } catch (const std::exception &) {
        ok = false;
      }
    }
    optional_kernel_cache_.emplace(key, ok);
    return ok;
  }
  std::shared_ptr<Mxfp4NaxCache> head_mxfp4_cache, mtp_mxfp4_cache;
  std::shared_ptr<AffineNaxCache> head_affine_cache, mtp_affine_cache;
  std::shared_ptr<MtpQ5High1Cache> head_q5_cache, mtp_q5_cache;
  std::shared_ptr<SpinQuantR1Cache> spinquant_r1_cache;
  Ref f16_scratch{}, f16_row_scale{}, affine_nax_xs{}, fwht_scratch{};
  Ref mtp_idx_done_buf_{}, mtp_split_done_buf_{};

  Ref fold_tokens_pipe1_{}, mtp_attn_pos_pipe1_{};
  SaveTrunkProfile save_local_trunk;
  SaveTrunkProfile save_local_trunk_pipe1;
  std::optional<SaveTrunkProfile> save_delegated_trunk;
  std::optional<SaveTrunkProfile> save_delegated_trunk_pipe1;
  std::array<std::vector<PrimingProfile>, 2> local_priming_profiles;
  std::array<std::vector<PrimingProfile>, 2> local_priming_profiles_pipe1;
  std::array<std::vector<PrimingProfile>, 2> delegated_priming_profiles;
  std::array<std::vector<PrimingProfile>, 2> delegated_priming_profiles_pipe1;
  std::array<std::array<FoldOnlyProfile, kMaxFoldTokens>, 2>
      fold_only_profiles{};
  std::array<std::array<std::array<ChainProfile, kMaxDraftTokens>,
                        kMaxFoldTokens>,
             2>
      chain_profiles{};

  U32 prime_in_flight_count_ = 0U;
  bool private_kv_hibernated_ = false;
  U64 private_full_key_bytes_ = 0ULL;
  U64 private_full_val_bytes_ = 0ULL;
  std::unordered_set<Profile *> hibernated_icb_profiles_;

  [[nodiscard]] bool valid_sampling_options(
      const GpuSamplingOptions &s) const noexcept {
    if (!std::isfinite(s.temperature) || s.temperature < 0.0F)
      return false;
    if (!std::isfinite(s.top_p) || s.top_p < 0.0F || s.top_p > 1.0F)
      return false;
    if (!std::isfinite(s.min_p) || s.min_p < 0.0F || s.min_p > 1.0F)
      return false;
    if (s.top_k > kMaxGpuTopK)
      return false;
    return true;
  }

  void toggle_kv_icbs(const MetalBuffer *key_ptr, const MetalBuffer *val_ptr,
                      bool rebuild_icbs) {
    auto touch_one = [&](Profile &prof) {
      if (prof.bindings.empty())
        return;
      bool uses_kv = false;
      for (const auto &b : prof.bindings) {
        if (b.buffer == key_ptr || b.buffer == val_ptr) {
          uses_kv = true;
          break;
        }
      }
      if (!uses_kv)
        return;
      if (!rebuild_icbs) {
        if (prof.icb.has_value()) {
          hibernated_icb_profiles_.insert(&prof);
          prof.icb.reset();
        }
      } else if (hibernated_icb_profiles_.contains(&prof)) {
        ensure_profile_icb(context, prof);
      }
    };
    touch_one(save_local_trunk.profile);
    touch_one(save_local_trunk_pipe1.profile);
    if (save_delegated_trunk)
      touch_one(save_delegated_trunk->profile);
    if (save_delegated_trunk_pipe1)
      touch_one(save_delegated_trunk_pipe1->profile);
    for (U32 m = 0U; m < 2U; ++m) {
      for (auto &pr : local_priming_profiles[m])
        touch_one(pr.profile);
      for (auto &pr : local_priming_profiles_pipe1[m])
        touch_one(pr.profile);
      for (auto &pr : delegated_priming_profiles[m])
        touch_one(pr.profile);
      for (auto &pr : delegated_priming_profiles_pipe1[m])
        touch_one(pr.profile);
      for (auto &fp : fold_only_profiles[m])
        touch_one(fp.profile);
      for (auto &row : chain_profiles[m]) {
        for (auto &cp : row)
          touch_one(cp.profile);
      }
    }
    for (auto &pb : packed_cache_) {
      touch_one(pb.profile);
    }
    if (rebuild_icbs) {
      hibernated_icb_profiles_.clear();
    }
  }

  void ensure_kv_awake() {
    if (shared_kv) {
      if (!shared_kv->hibernated)
        return;
      const MetalBuffer *k_ptr = &shared_kv->key;
      const MetalBuffer *v_ptr = &shared_kv->value;
      shared_kv->key = MetalBuffer{};
      shared_kv->value = MetalBuffer{};
      shared_kv->key = context.make_buffer(shared_kv->full_key_bytes);
      shared_kv->value = context.make_buffer(shared_kv->full_val_bytes);
      if (shared_kv->cow_had_icb) {
        ensure_profile_icb(context, shared_kv->cow_profile);
        shared_kv->cow_had_icb = false;
      }
      {
        std::scoped_lock lock(shared_kv->owners_mu);
        for (Impl *own : shared_kv->owners) {
          if (!own)
            continue;
          own->refs["mtp_cache_key"] =
              Ref{k_ptr, 0, shared_kv->full_key_bytes};
          own->refs["mtp_cache_value"] =
              Ref{v_ptr, 0, shared_kv->full_val_bytes};
          own->toggle_kv_icbs(k_ptr, v_ptr, /*rebuild_icbs=*/true);
        }
      }
      shared_kv->hibernated = false;
      return;
    }
    if (!private_kv_hibernated_)
      return;
    auto *k_buf = const_cast<MetalBuffer *>(get("mtp_cache_key").buffer);
    auto *v_buf = const_cast<MetalBuffer *>(get("mtp_cache_value").buffer);
    *k_buf = MetalBuffer{};
    *v_buf = MetalBuffer{};
    *k_buf = context.make_buffer(private_full_key_bytes_);
    *v_buf = context.make_buffer(private_full_val_bytes_);
    refs["mtp_cache_key"] = Ref{k_buf, 0, private_full_key_bytes_};
    refs["mtp_cache_value"] = Ref{v_buf, 0, private_full_val_bytes_};
    toggle_kv_icbs(k_buf, v_buf, /*rebuild_icbs=*/true);
    state_dirty_ = true;
    private_kv_hibernated_ = false;
  }

  U32 hist_offset = 0U;
  bool pending_trunk_valid = false;
  bool state_dirty_ = true;
  bool unprimed_broken = false;
};
std::atomic<U64> MtpForward::Impl::next_owner_id_{1ULL};

// ---------------------------------------------------------------------------
// MtpForward public interface
// ---------------------------------------------------------------------------

MtpForward::MtpForward(
    const MetalContext &context, const MaterializedModel &mtp_weights,
    QwenModelConfig config, std::uint32_t max_context,
    const MaterializedWeightView &embedding, const MaterializedWeightView &head,
    const MaterializedWeightView &target_final_norm,
    const MetalBuffer &target_trunk_hidden, float target_norm_offset,
    const std::filesystem::path &libraries,
    LinearNumericPolicy linear_policy, SamplingContract sampling_contract,
    std::string_view kv_dtype, const QwenLayerCatalog *target_catalog,
    const MaterializedModel *target_weights,
    const MetalBuffer *shared_prefill_trunk, const MtpForward *shared_kv_primary,
    std::uint32_t shared_kv_pages,
    std::optional<std::filesystem::path> target_rotation_basis_path,
    RopeScalingConfig rope_scaling_config, bool allow_decoupled_kv_pool)
    : impl_(std::make_unique<Impl>(
          context, mtp_weights, std::move(config), max_context, embedding, head,
          target_final_norm, target_trunk_hidden, target_norm_offset, libraries,
          linear_policy, sampling_contract, kv_dtype,
          target_catalog, target_weights, shared_prefill_trunk,
          shared_kv_primary ? shared_kv_primary->impl_.get() : nullptr,
          shared_kv_pages, std::move(target_rotation_basis_path),
          rope_scaling_config, allow_decoupled_kv_pool)) {}

MtpForward::~MtpForward() = default;
MtpForward::MtpForward(MtpForward &&) noexcept = default;
MtpForward &MtpForward::operator=(MtpForward &&) noexcept = default;

void MtpForward::reset() { impl_->reset(); }

std::vector<std::byte> MtpForward::snapshot_pending_trunk() const {
  const auto &p = *impl_;
  if (!p.pending_trunk_valid || p.unprimed_broken) {
    return {};
  }
  std::vector<std::byte> result;
  result.reserve(p.mtp_frontier_size(p.hist_offset));
  for (auto ref : p.mtp_frontier_refs(p.hist_offset)) {
    const auto bytes = ref.buffer->view(ref.offset, ref.bytes);
    result.insert(result.end(), bytes.begin(), bytes.end());
  }
  return result;
}

void MtpForward::restore_frontier(
    std::uint32_t committed_hist_tokens,
    std::span<const std::byte> pending_trunk_bytes) {
  auto &p = *impl_;
  p.ensure_kv_awake();
  p.drain_async_prime_if_needed();
  const U64 expected_bytes = p.mtp_frontier_size(committed_hist_tokens);
  if (committed_hist_tokens > p.mtp_kv_pool->tokens() ||
      committed_hist_tokens > p.max_context ||
      pending_trunk_bytes.size() != expected_bytes) {
    throw std::invalid_argument("MtpForward::restore_frontier invalid snapshot");
  }
  p.mtp_kv_pool->truncate(committed_hist_tokens);
  p.write_mtp_frontier(committed_hist_tokens, pending_trunk_bytes);
  p.hist_offset = committed_hist_tokens;
  p.pending_trunk_valid = true;
  p.unprimed_broken = false;
  p.state_dirty_ = true;
}

std::optional<MtpPrefixCheckpoint> MtpForward::checkpoint_prefix() {
  auto &p = *impl_;
  p.drain_async_prime_if_needed();
  if (!p.shared_kv || !p.pending_trunk_valid || p.unprimed_broken)
    return std::nullopt;

  p.rewind_speculative_tail();
  if (p.mtp_kv_pool->tokens() != p.hist_offset)
    throw std::logic_error("MTP shared prefix has an inconsistent frontier");

  MtpPrefixCheckpoint snapshot;
  snapshot.tokens = p.hist_offset;
  snapshot.active_kv_tokens = p.mtp_kv_pool->active_kv_tokens();
  snapshot.kv_page_bytes = 2ULL * kv_page_bytes(
      p.kv_format, 64U, U32(p.config.num_key_value_heads),
      U32(p.config.head_dim));
  snapshot.kv_pages = p.mtp_kv_pool->mapped_slots();
  const auto metas = p.mtp_kv_pool->active_page_meta();
  snapshot.kv_page_rope_positions.reserve(metas.size());
  for (const auto &m : metas) {
    snapshot.kv_page_rope_positions.push_back(m.original_rope_pos);
  }
  snapshot.pending_trunk = snapshot_pending_trunk();
  snapshot.lease_ = std::make_shared<MtpPrefixCheckpoint::Lease>(p.mtp_kv_pool);
  return snapshot;
}

void MtpForward::restore_prefix(const MtpPrefixCheckpoint &checkpoint,
                                std::uint32_t committed_hist_tokens) {
  auto &p = *impl_;
  p.ensure_kv_awake();
  p.drain_async_prime_if_needed();
  if (!p.shared_kv || !checkpoint.lease_ ||
      checkpoint.kv_allocator_id() != p.shared_kv->allocator.get() ||
      checkpoint.tokens != committed_hist_tokens ||
      checkpoint.tokens > p.max_context ||
      checkpoint.pending_trunk.size() !=
          p.mtp_frontier_size(checkpoint.tokens)) {
    throw std::invalid_argument("MTP shared prefix checkpoint is incompatible");
  }
  const U32 active_tok = checkpoint.active_kv_tokens
                             ? checkpoint.active_kv_tokens
                             : checkpoint.tokens;
  p.mtp_kv_pool->install_shared_prefix(active_tok, checkpoint.kv_pages,
                                       checkpoint.tokens, false,
                                       checkpoint.kv_page_rope_positions);
  p.write_mtp_frontier(checkpoint.tokens, checkpoint.pending_trunk);
  p.hist_offset = checkpoint.tokens;
  p.pending_trunk_valid = true;
  p.unprimed_broken = false;
  p.state_dirty_ = true;
}

namespace {

struct MtpSerializedPrefixHeader {
  std::uint32_t magic = 0x4D545043U; // "MTPC"
  std::uint32_t version = 2U;
  std::uint32_t tokens = 0U;
  std::uint32_t page_count = 0U;
  std::uint64_t single_plane_page_bytes = 0ULL;
  std::uint64_t pending_trunk_bytes = 0ULL;
  std::uint32_t kv_format = 0U;
  std::uint32_t active_kv_tokens = 0U;
};
static_assert(sizeof(MtpSerializedPrefixHeader) == 40U);

std::vector<std::byte> serialize_mtp_pages_blob(
    const MetalBuffer &key_buf, const MetalBuffer &val_buf,
    KvStorageFormat kv_format, std::uint32_t tokens,
    std::uint32_t active_kv_tokens, std::span<const std::uint32_t> pages,
    std::span<const std::uint32_t> page_rope_positions,
    std::uint64_t single_plane_page_bytes,
    std::span<const std::byte> pending_trunk) {
  const std::uint32_t page_count = static_cast<std::uint32_t>(pages.size());
  const std::uint64_t rope_bytes =
      static_cast<std::uint64_t>(page_count) * sizeof(std::uint32_t);
  const std::uint64_t kv_bytes_total =
      static_cast<std::uint64_t>(page_count) * single_plane_page_bytes * 2ULL;
  const std::uint64_t total_bytes = sizeof(MtpSerializedPrefixHeader) +
                                    pending_trunk.size() + rope_bytes +
                                    kv_bytes_total;
  std::vector<std::byte> out(static_cast<std::size_t>(total_bytes));
  MtpSerializedPrefixHeader hdr{
      .magic = 0x4D545043U,
      .version = 2U,
      .tokens = tokens,
      .page_count = page_count,
      .single_plane_page_bytes = single_plane_page_bytes,
      .pending_trunk_bytes = static_cast<std::uint64_t>(pending_trunk.size()),
      .kv_format = static_cast<std::uint32_t>(kv_format),
      .active_kv_tokens = active_kv_tokens ? active_kv_tokens : tokens,
  };
  std::size_t cursor = 0;
  std::memcpy(out.data() + cursor, &hdr, sizeof(hdr));
  cursor += sizeof(hdr);
  if (!pending_trunk.empty()) {
    std::memcpy(out.data() + cursor, pending_trunk.data(),
                pending_trunk.size());
    cursor += pending_trunk.size();
  }
  for (std::uint32_t pg = 0U; pg < page_count; ++pg) {
    const std::uint32_t rpos =
        (pg < page_rope_positions.size()) ? page_rope_positions[pg] : (pg * 64U);
    std::memcpy(out.data() + cursor, &rpos, sizeof(rpos));
    cursor += sizeof(rpos);
  }
  for (const std::uint32_t phys : pages) {
    const std::uint64_t off =
        static_cast<std::uint64_t>(phys) * single_plane_page_bytes;
    const auto k_span = key_buf.view(off, single_plane_page_bytes);
    const auto v_span = val_buf.view(off, single_plane_page_bytes);
    std::memcpy(out.data() + cursor, k_span.data(),
                static_cast<std::size_t>(single_plane_page_bytes));
    cursor += static_cast<std::size_t>(single_plane_page_bytes);
    std::memcpy(out.data() + cursor, v_span.data(),
                static_cast<std::size_t>(single_plane_page_bytes));
    cursor += static_cast<std::size_t>(single_plane_page_bytes);
  }
  return out;
}

} // namespace

std::vector<std::byte> MtpForward::serialize_prefix_checkpoint(
    const MtpPrefixCheckpoint &checkpoint) const {
  const auto &p = *impl_;
  if (!p.shared_kv || p.shared_kv->hibernated || !checkpoint.lease_ ||
      checkpoint.kv_allocator_id() != p.shared_kv->allocator.get()) {
    return {};
  }
  const std::uint32_t active_tok = checkpoint.active_kv_tokens
                                       ? checkpoint.active_kv_tokens
                                       : checkpoint.tokens;
  const std::uint64_t single_plane = kv_page_bytes(
      p.kv_format, 64U, U32(p.config.num_key_value_heads),
      U32(p.config.head_dim));
  const std::uint32_t expected_pages = (active_tok + 63U) / 64U;
  if (checkpoint.kv_pages.size() != expected_pages ||
      checkpoint.pending_trunk.size() !=
          p.mtp_frontier_size(checkpoint.tokens)) {
    return {};
  }
  return serialize_mtp_pages_blob(
      p.shared_kv->key, p.shared_kv->value, p.kv_format, checkpoint.tokens,
      active_tok, checkpoint.kv_pages, checkpoint.kv_page_rope_positions,
      single_plane, checkpoint.pending_trunk);
}

std::vector<std::byte> MtpForward::serialize_live_prefix() const {
  const auto &p = *impl_;
  if (!p.pending_trunk_valid || p.unprimed_broken || !p.mtp_kv_pool ||
      is_kv_hibernated()) {
    return {};
  }
  if (p.mtp_kv_pool->tokens() < p.hist_offset) {
    return {};
  }
  const std::uint32_t spec_tail = p.mtp_kv_pool->tokens() - p.hist_offset;
  if (spec_tail > 0U && p.mtp_kv_pool->has_evicted_history()) {
    return {};
  }
  const std::uint32_t active_tok =
      p.mtp_kv_pool->has_evicted_history()
          ? p.mtp_kv_pool->active_kv_tokens()
          : p.hist_offset;
  const std::uint32_t expected_pages = (active_tok + 63U) / 64U;
  auto pages = p.mtp_kv_pool->mapped_slots();
  if (pages.size() < expected_pages) {
    return {};
  }
  pages.resize(expected_pages);
  std::vector<std::uint32_t> rope_positions;
  const auto metas = p.mtp_kv_pool->active_page_meta();
  rope_positions.reserve(expected_pages);
  for (std::uint32_t i = 0U; i < expected_pages; ++i) {
    rope_positions.push_back(
        i < metas.size() ? metas[i].original_rope_pos : (i * 64U));
  }
  const std::uint64_t single_plane = kv_page_bytes(
      p.kv_format, 64U, U32(p.config.num_key_value_heads),
      U32(p.config.head_dim));
  const auto trunk = snapshot_pending_trunk();
  const auto k_ref = p.get("mtp_cache_key");
  const auto v_ref = p.get("mtp_cache_value");
  return serialize_mtp_pages_blob(*k_ref.buffer, *v_ref.buffer, p.kv_format,
                                  p.hist_offset, active_tok, pages,
                                  rope_positions, single_plane, trunk);
}

bool MtpForward::restore_serialized_prefix(
    std::span<const std::byte> blob, std::uint32_t committed_hist_tokens) {
  auto &p = *impl_;
  p.ensure_kv_awake();
  p.drain_async_prime_if_needed();
  if (blob.size() < sizeof(MtpSerializedPrefixHeader) || !p.mtp_kv_pool) {
    return false;
  }
  MtpSerializedPrefixHeader hdr{};
  std::memcpy(&hdr, blob.data(), sizeof(hdr));
  if (hdr.magic != 0x4D545043U || (hdr.version != 1U && hdr.version != 2U)) {
    return false;
  }
  const std::uint32_t active_tok =
      (hdr.version >= 2U && hdr.active_kv_tokens != 0U)
          ? hdr.active_kv_tokens
          : hdr.tokens;
  const std::uint64_t expected_single = kv_page_bytes(
      p.kv_format, 64U, U32(p.config.num_key_value_heads),
      U32(p.config.head_dim));
  const std::uint32_t expected_pages = (active_tok + 63U) / 64U;
  const std::uint64_t expected_trunk = p.mtp_frontier_size(hdr.tokens);
  if (hdr.tokens != committed_hist_tokens || hdr.tokens > p.max_context ||
      active_tok > hdr.tokens || hdr.page_count != expected_pages ||
      hdr.single_plane_page_bytes != expected_single ||
      hdr.pending_trunk_bytes != expected_trunk ||
      hdr.kv_format != static_cast<std::uint32_t>(p.kv_format)) {
    return false;
  }
  const std::uint64_t rope_bytes =
      (hdr.version >= 2U)
          ? (static_cast<std::uint64_t>(hdr.page_count) * sizeof(std::uint32_t))
          : 0ULL;
  const std::uint64_t expected_total =
      sizeof(MtpSerializedPrefixHeader) + hdr.pending_trunk_bytes + rope_bytes +
      static_cast<std::uint64_t>(hdr.page_count) * expected_single * 2ULL;
  if (blob.size() != expected_total) {
    return false;
  }
  p.mtp_kv_pool->reset();
  if (active_tok > 0U) {
    for (;;) {
      try {
        static_cast<void>(p.mtp_kv_pool->begin_append(active_tok));
        break;
      } catch (const std::overflow_error &) {
        if (!p.kv_reclaimer || !p.kv_reclaimer()) {
          p.mtp_kv_pool->reset();
          p.hist_offset = 0U;
          p.pending_trunk_valid = false;
          p.unprimed_broken = true;
          return false;
        }
      }
    }
    p.mtp_kv_pool->commit(active_tok);
  }
  const auto dst_pages = p.mtp_kv_pool->mapped_slots();
  if (dst_pages.size() != hdr.page_count) {
    p.mtp_kv_pool->reset();
    p.hist_offset = 0U;
    p.pending_trunk_valid = false;
    p.unprimed_broken = true;
    return false;
  }
  std::size_t cursor = sizeof(MtpSerializedPrefixHeader);
  const auto trunk_span =
      blob.subspan(cursor, static_cast<std::size_t>(hdr.pending_trunk_bytes));
  cursor += static_cast<std::size_t>(hdr.pending_trunk_bytes);
  std::vector<std::uint32_t> rope_positions;
  if (hdr.version >= 2U && hdr.page_count > 0U) {
    rope_positions.resize(hdr.page_count);
    std::memcpy(rope_positions.data(), blob.data() + cursor,
                static_cast<std::size_t>(rope_bytes));
    cursor += static_cast<std::size_t>(rope_bytes);
  }
  if (!rope_positions.empty() || active_tok != hdr.tokens) {
    p.mtp_kv_pool->install_shared_prefix(active_tok, dst_pages, hdr.tokens,
                                         false, rope_positions);
  }
  auto *key_buf = const_cast<MetalBuffer *>(p.get("mtp_cache_key").buffer);
  auto *val_buf = const_cast<MetalBuffer *>(p.get("mtp_cache_value").buffer);
  for (std::uint32_t pg = 0U; pg < hdr.page_count; ++pg) {
    const std::uint64_t off =
        static_cast<std::uint64_t>(dst_pages[pg]) * expected_single;
    key_buf->write(blob.subspan(cursor, static_cast<std::size_t>(expected_single)),
                   off);
    cursor += static_cast<std::size_t>(expected_single);
    val_buf->write(blob.subspan(cursor, static_cast<std::size_t>(expected_single)),
                   off);
    cursor += static_cast<std::size_t>(expected_single);
  }
  p.write_mtp_frontier(hdr.tokens, trunk_span);
  p.hist_offset = hdr.tokens;
  p.pending_trunk_valid = true;
  p.unprimed_broken = false;
  p.state_dirty_ = true;
  return true;
}

void MtpForward::set_kv_reclaimer(std::function<bool()> reclaimer) {
  impl_->kv_reclaimer = std::move(reclaimer);
}

MetalSubmission MtpForward::seal_post_verify_frontier(
    std::span<const std::uint32_t> committed_round_tokens, bool use_icb) {
  auto &p = *impl_;
  p.ensure_kv_awake();
  p.drain_async_prime_if_needed();
  if (committed_round_tokens.empty() ||
      committed_round_tokens.size() > kMaxFoldTokens) {
    throw std::invalid_argument(
        "MtpForward::seal_post_verify_frontier requires 1..6 tokens");
  }
  if (p.unprimed_broken) {
    return {};
  }
  const U32 chunk_len = U32(committed_round_tokens.size());
  const U32 local_max_rows =
      U32(p.local_trunk_ref.bytes / mul(p.trunk_width(), 2U));
  if (chunk_len > local_max_rows) {
    throw std::out_of_range(
        "MtpForward::seal_post_verify_frontier exceeds local trunk capacity");
  }
  p.rewind_speculative_tail();

  const std::span<const U32> fold_toks = committed_round_tokens.subspan(1U);
  const U32 fold_total = U32(fold_toks.size());
  if (p.hist_offset + fold_total > p.max_context) {
    throw std::out_of_range(
        "MtpForward::seal_post_verify_frontier exceeds max_context");
  }

  MetalSubmission total_sub{};
  auto accumulate_sub = [&](const MetalSubmission &s) {
    total_sub.dispatch_count += s.dispatch_count;
    total_sub.timing.gpu_ms += s.timing.gpu_ms;
    total_sub.timing.wall_ms += s.timing.wall_ms;
  };

  if (fold_total > 0U) {
    p.ensure_kv_capacity_for_append(fold_total);
    const U32 kv_start = p.mtp_kv_pool->active_kv_tokens();
    const_cast<MetalBuffer *>(p.get("fold_tokens").buffer)
        ->write(std::as_bytes(fold_toks), 0U);
    std::array<U32, kMaxFoldTokens> pos_buf{};
    for (U32 r = 0U; r < fold_total; ++r) {
      pos_buf[r] = kv_start + r;
    }
    const_cast<MetalBuffer *>(p.get("mtp_attn_pos").buffer)
        ->write(std::as_bytes(std::span<const U32>(pos_buf).first(fold_total)),
                0U);

    auto &fp = p.fold_only_profiles[0][fold_total - 1U];
    Impl::patch_step_position(fp.profile, fp.attn_patches, p.hist_offset,
                              kv_start);
    fp.profile.parameters.write("step", fp.profile.parameter_data);
    p.reserve_and_commit_kv(fold_total);
    if (use_icb && fp.profile.icb) {
      accumulate_sub(p.context.replay_icb(*fp.profile.icb));
    } else {
      const std::array calls{
          MetalCommandInvocation{.plan = &fp.profile.plan,
                                 .bindings = fp.profile.bindings,
                                 .parameters = &fp.profile.parameters}};
      accumulate_sub(p.context.execute_batch(calls));
    }
    p.hist_offset += fold_total;
  }

  auto &sv = p.save_local_trunk;
  Impl::patch_u32(sv.profile, sv.save_params_offset, sv.src_row_word,
                  chunk_len - 1U);
  sv.profile.parameters.write("step", sv.profile.parameter_data);
  if (use_icb && sv.profile.icb) {
    accumulate_sub(p.context.replay_icb(*sv.profile.icb));
  } else {
    const std::array calls{
        MetalCommandInvocation{.plan = &sv.profile.plan,
                               .bindings = sv.profile.bindings,
                               .parameters = &sv.profile.parameters}};
    accumulate_sub(p.context.execute_batch(calls));
  }
  p.pending_trunk_valid = true;
  p.state_dirty_ = true;
  return total_sub;
}

std::uint32_t MtpForward::committed_tokens() const noexcept {
  return impl_->hist_offset;
}

std::uint32_t MtpForward::kv_tokens() const noexcept {
  return impl_->mtp_kv_pool->tokens();
}

bool MtpForward::has_pending_trunk() const noexcept {
  return impl_->pending_trunk_valid;
}

bool MtpForward::ready_for_target_position(
    std::uint32_t target_pos) const noexcept {
  if (impl_->unprimed_broken || target_pos == 0U) {
    return false;
  }
  if (impl_->pending_trunk_valid) {
    return impl_->hist_offset + 1U == target_pos;
  }
  return impl_->hist_offset <= target_pos &&
         (target_pos - impl_->hist_offset) <= kMaxFoldTokens;
}

void MtpForward::configure_rope_scaling(const EffectiveRopeScaling &scaling) {
  auto &p = *impl_;
  const bool prev_applied = (p.effective_rope_scaling_.effective_factor > 1.0F ||
                             p.effective_rope_scaling_.tier_index > 0U);
  const bool next_applied =
      (scaling.effective_factor > 1.0F || scaling.tier_index > 0U);
  const bool table_changed =
      (prev_applied != next_applied) ||
      (next_applied &&
       (p.effective_rope_scaling_.tier_index != scaling.tier_index ||
        p.effective_rope_scaling_.effective_factor != scaling.effective_factor ||
        p.effective_rope_scaling_.effective_mscale != scaling.effective_mscale ||
        p.effective_rope_scaling_.attn_scale_multiplier !=
            scaling.attn_scale_multiplier));
  if (!table_changed) {
    p.effective_rope_scaling_ = scaling;
    return;
  }
  p.upload_rope_yarn_table(scaling);
}

const EffectiveRopeScaling &
MtpForward::effective_rope_scaling() const noexcept {
  return impl_->effective_rope_scaling_;
}

std::uint32_t MtpForward::kv_physical_pool_pages() const noexcept {
  return impl_->mtp_kv_pool ? impl_->mtp_kv_pool->physical_pages() : 0U;
}

std::uint32_t MtpForward::kv_logical_max_pages() const noexcept {
  return impl_->mtp_kv_pool ? impl_->mtp_kv_pool->logical_max_pages() : 0U;
}

bool MtpForward::is_kv_pool_decoupled() const noexcept {
  return impl_->mtp_kv_pool && impl_->mtp_kv_pool->is_physical_decoupled();
}

std::uint64_t MtpForward::current_kv_arena_bytes() const noexcept {
  const auto &p = *impl_;
  if (p.shared_kv) {
    return p.shared_kv->key.size() + p.shared_kv->value.size();
  }
  const auto k_it = p.refs.find("mtp_cache_key");
  const auto v_it = p.refs.find("mtp_cache_value");
  const U64 kb =
      (k_it != p.refs.end() && k_it->second.buffer) ? k_it->second.buffer->size()
                                                    : 0ULL;
  const U64 vb =
      (v_it != p.refs.end() && v_it->second.buffer) ? v_it->second.buffer->size()
                                                    : 0ULL;
  return kb + vb;
}

std::uint64_t MtpForward::kv_allocated_bytes() const noexcept {
  const auto &p = *impl_;
  if (p.shared_kv && p.shared_kv->allocator) {
    const U32 phys = p.shared_kv->allocator->physical_pages();
    const U32 free_p = p.shared_kv->allocator->free_pages();
    const U64 used = (phys > free_p) ? U64(phys - free_p) : 0ULL;
    return used * 2ULL * p.shared_kv->one_page_bytes;
  }
  if (!p.mtp_kv_pool) {
    return 0ULL;
  }
  const U32 phys = p.mtp_kv_pool->physical_pages();
  const U32 free_p = p.mtp_kv_pool->free_pages();
  const U64 used = (phys > free_p) ? U64(phys - free_p) : 0ULL;
  const U64 one_b =
      kv_page_bytes(p.kv_format, 64U, U32(p.config.num_key_value_heads),
                    U32(p.config.head_dim));
  return used * 2ULL * one_b;
}

std::string_view MtpForward::prefix() const noexcept {
  return impl_->mtp_prefix;
}

bool MtpForward::is_moe_layer() const noexcept { return impl_->moe_layer; }

const MtpNormOffsets &MtpForward::norm_offsets() const noexcept {
  return impl_->norm_offsets;
}

MetalSubmission
MtpForward::prime_prefill_chunk(std::span<const std::uint32_t> chunk_tokens,
                                bool is_first_chunk, bool use_icb,
                                std::uint32_t trunk_row_offset,
                                bool force_delegated) {
  auto &p = *impl_;
  p.ensure_kv_awake();
  p.drain_async_prime_if_needed();
  if (chunk_tokens.empty()) {
    throw std::invalid_argument("MtpForward::prime_prefill_chunk empty chunk");
  }
  if (is_first_chunk) {
    p.reset();
  } else if (!p.pending_trunk_valid || p.unprimed_broken) {
    p.unprimed_broken = true;
    return {};
  }

  const U32 chunk_len = U32(chunk_tokens.size());
  const U32 local_max_rows =
      U32(p.local_trunk_ref.bytes / mul(p.trunk_width(), 2U));
  const U32 delegated_max_rows =
      p.delegated_trunk_ref.buffer
          ? U32(p.delegated_trunk_ref.bytes / mul(p.trunk_width(), 2U))
          : 0U;
  const bool use_delegated =
      (force_delegated || trunk_row_offset + chunk_len > local_max_rows) &&
      p.save_delegated_trunk.has_value();
  const U32 trunk_max_rows = use_delegated ? delegated_max_rows : local_max_rows;
  if (trunk_row_offset + chunk_len > trunk_max_rows) {
    throw std::out_of_range("MtpForward prefill chunk exceeds trunk capacity");
  }

  p.rewind_speculative_tail();

  const std::span<const U32> fold_toks =
      is_first_chunk ? chunk_tokens.subspan(1U) : chunk_tokens;
  const U32 fold_total = U32(fold_toks.size());
  if (p.hist_offset + fold_total > p.max_context) {
    throw std::out_of_range("MtpForward priming exceeds max_context");
  }

  MetalSubmission total_sub{};
  auto accumulate_sub = [&](const MetalSubmission &s) {
    total_sub.dispatch_count += s.dispatch_count;
    total_sub.timing.gpu_ms += s.timing.gpu_ms;
    total_sub.timing.wall_ms += s.timing.wall_ms;
  };

  U32 sub_off = 0U;
  while (sub_off < fold_total) {
    const U32 sub_len = std::min<U32>(p.priming_cap, fold_total - sub_off);
    const U32 cond_mode = (!is_first_chunk && sub_off == 0U) ? 1U : 0U;
    const U32 trunk_row_base =
        trunk_row_offset +
        (is_first_chunk ? sub_off : (sub_off == 0U ? 0U : (sub_off - 1U)));
    const auto sub_toks = fold_toks.subspan(sub_off, sub_len);

    p.ensure_kv_capacity_for_append(sub_len);
    const U32 kv_start = p.mtp_kv_pool->active_kv_tokens();

    const_cast<MetalBuffer *>(p.get("fold_tokens").buffer)
        ->write(std::as_bytes(sub_toks), 0U);
    {
      std::array<U32, 1024> pos_buf{};
      for (U32 r = 0U; r < sub_len; ++r) {
        pos_buf[r] = kv_start + r;
      }
      const_cast<MetalBuffer *>(p.get("mtp_attn_pos").buffer)
          ->write(std::as_bytes(std::span<const U32>(pos_buf).first(sub_len)),
                  0U);
    }

    auto &table = use_delegated ? p.delegated_priming_profiles[cond_mode]
                                : p.local_priming_profiles[cond_mode];
    auto it = std::find_if(table.begin(), table.end(), [&](const auto &entry) {
      return entry.capacity >= sub_len;
    });
    if (it == table.end()) {
      throw std::out_of_range("MtpForward priming bucket unavailable");
    }

    auto &prof = it->profile;
    for (const auto &patch : prof.patches) {
      const U32 val =
          patch.position ? kv_start : sub_len * patch.multiplier;
      Impl::patch_u32(prof, patch.offset, patch.word, val);
    }
    Impl::patch_u32(prof, it->embed_offset, 5U, sub_len);
    Impl::patch_u32(prof, it->stem_offset, 1U, sub_len);
    if (it->has_trunk_slice) {
      const U32 slice_rows =
          (cond_mode == 1U) ? (sub_len > 0U ? sub_len - 1U : 0U) : sub_len;
      Impl::patch_u32(prof, it->trunk_slice_offset, 0U, slice_rows);
      Impl::patch_u32(prof, it->trunk_slice_offset, 2U, trunk_row_base);
      Impl::patch_u32(prof, it->stem_offset, 4U, 0U);
    } else {
      Impl::patch_u32(prof, it->stem_offset, 4U, trunk_row_base);
    }
    if (it->has_fc_dual) {
      Impl::patch_u32(prof, it->fc_dual_offset, 2U, sub_len);
    }
    Impl::patch_step_position(prof, it->attn_patches, p.hist_offset, kv_start);
    prof.parameters.write("step", prof.parameter_data);

    p.reserve_and_commit_kv(sub_len);
    if (use_icb && prof.icb) {
      accumulate_sub(p.context.replay_icb(*prof.icb));
    } else {
      const std::array calls{
          MetalCommandInvocation{.plan = &prof.plan,
                                 .bindings = prof.bindings,
                                 .parameters = &prof.parameters}};
      accumulate_sub(p.context.execute_batch(calls));
    }
    p.hist_offset += sub_len;
    sub_off += sub_len;
  }

  // Latch pending_trunk_normed = norm(trunk[trunk_row_offset + chunk_len - 1])
  // for the next chunk or Cycle 1.
  auto &sv = use_delegated ? *p.save_delegated_trunk : p.save_local_trunk;
  Impl::patch_u32(sv.profile, sv.save_params_offset, sv.src_row_word,
                  trunk_row_offset + chunk_len - 1U);
  sv.profile.parameters.write("step", sv.profile.parameter_data);
  if (use_icb && sv.profile.icb) {
    accumulate_sub(p.context.replay_icb(*sv.profile.icb));
  } else {
    const std::array calls{
        MetalCommandInvocation{.plan = &sv.profile.plan,
                               .bindings = sv.profile.bindings,
                               .parameters = &sv.profile.parameters}};
    accumulate_sub(p.context.execute_batch(calls));
  }
  p.pending_trunk_valid = true;
  p.state_dirty_ = true;
  return total_sub;
}

std::optional<MtpPreparedPrime> MtpForward::prepare_prime_prefill_chunk(
    std::span<const std::uint32_t> chunk_tokens, bool is_first_chunk,
    bool use_icb, std::uint32_t trunk_row_offset, bool force_delegated) {
  auto &p = *impl_;
  p.ensure_kv_awake();
  p.drain_async_prime_if_needed();
  if (!use_icb || chunk_tokens.empty()) {
    return std::nullopt;
  }
  if (!is_first_chunk && (!p.pending_trunk_valid || p.unprimed_broken)) {
    return std::nullopt;
  }

  const U32 chunk_len = U32(chunk_tokens.size());
  const U32 local_max_rows =
      U32(p.local_trunk_ref.bytes / mul(p.trunk_width(), 2U));
  const U32 delegated_max_rows =
      p.delegated_trunk_ref.buffer
          ? U32(p.delegated_trunk_ref.bytes / mul(p.trunk_width(), 2U))
          : 0U;
  const bool use_delegated =
      (force_delegated || trunk_row_offset + chunk_len > local_max_rows) &&
      p.save_delegated_trunk.has_value();
  const U32 trunk_max_rows = use_delegated ? delegated_max_rows : local_max_rows;
  if (trunk_row_offset + chunk_len > trunk_max_rows) {
    return std::nullopt;
  }

  const std::span<const U32> fold_toks =
      is_first_chunk ? chunk_tokens.subspan(1U) : chunk_tokens;
  const U32 fold_total = U32(fold_toks.size());
  if (fold_total > p.priming_cap) {
    return std::nullopt;
  }
  const U32 base_hist = is_first_chunk ? 0U : p.hist_offset;
  if (base_hist + fold_total > p.max_context) {
    return std::nullopt;
  }

  auto &sv = use_delegated ? *p.save_delegated_trunk : p.save_local_trunk;
  if (!sv.profile.icb) {
    return std::nullopt;
  }

  Impl::PrimingProfile *prime_entry = nullptr;
  if (fold_total > 0U) {
    const U32 cond_mode = is_first_chunk ? 0U : 1U;
    auto &table = use_delegated ? p.delegated_priming_profiles[cond_mode]
                                : p.local_priming_profiles[cond_mode];
    auto it = std::find_if(table.begin(), table.end(), [&](const auto &entry) {
      return entry.capacity >= fold_total;
    });
    if (it == table.end() || !it->profile.icb) {
      return std::nullopt;
    }
    prime_entry = &(*it);
  }

  if (is_first_chunk) {
    p.reset();
  }
  p.state_dirty_ = true;
  p.rewind_speculative_tail();

  MetalIcbProfile *prime_icb = nullptr;
  if (prime_entry) {
    p.ensure_kv_capacity_for_append(fold_total);
    const U32 kv_start = p.mtp_kv_pool->active_kv_tokens();
    const_cast<MetalBuffer *>(p.get("fold_tokens").buffer)
        ->write(std::as_bytes(fold_toks), 0U);
    {
      std::array<U32, 1024> pos_buf{};
      for (U32 r = 0U; r < fold_total; ++r) {
        pos_buf[r] = kv_start + r;
      }
      const_cast<MetalBuffer *>(p.get("mtp_attn_pos").buffer)
          ->write(std::as_bytes(std::span<const U32>(pos_buf).first(fold_total)),
                  0U);
    }
    auto &prof = prime_entry->profile;
    for (const auto &patch : prof.patches) {
      const U32 val =
          patch.position ? kv_start : fold_total * patch.multiplier;
      Impl::patch_u32(prof, patch.offset, patch.word, val);
    }
    Impl::patch_u32(prof, prime_entry->embed_offset, 5U, fold_total);
    Impl::patch_u32(prof, prime_entry->stem_offset, 1U, fold_total);
    if (prime_entry->has_trunk_slice) {
      const U32 slice_rows =
          (prime_entry->cond_mode == 1U)
              ? (fold_total > 0U ? fold_total - 1U : 0U)
              : fold_total;
      Impl::patch_u32(prof, prime_entry->trunk_slice_offset, 0U, slice_rows);
      Impl::patch_u32(prof, prime_entry->trunk_slice_offset, 2U,
                      trunk_row_offset);
      Impl::patch_u32(prof, prime_entry->stem_offset, 4U, 0U);
    } else {
      Impl::patch_u32(prof, prime_entry->stem_offset, 4U, trunk_row_offset);
    }
    if (prime_entry->has_fc_dual) {
      Impl::patch_u32(prof, prime_entry->fc_dual_offset, 2U, fold_total);
    }
    Impl::patch_step_position(prof, prime_entry->attn_patches, p.hist_offset,
                              kv_start);
    prof.parameters.write("step", prof.parameter_data);
    p.reserve_and_commit_kv(fold_total);
    p.hist_offset += fold_total;
    prime_icb = &(*prof.icb);
  }

  Impl::patch_u32(sv.profile, sv.save_params_offset, sv.src_row_word,
                  trunk_row_offset + chunk_len - 1U);
  sv.profile.parameters.write("step", sv.profile.parameter_data);
  p.pending_trunk_valid = true;
  return MtpPreparedPrime{.prime_icb = prime_icb,
                          .save_icb = &(*sv.profile.icb),
                          .fold_len = fold_total};
}

bool MtpForward::can_pipeline_mtp_prime(
    std::size_t chunk_len, bool is_first_chunk,
    bool force_delegated) const noexcept {
  if (chunk_len == 0U ||
      detail::forward::env_flag_enabled("OMLX_M5_DISABLE_ASYNC_PREFILL")) {
    return false;
  }
  const_cast<Impl *>(impl_.get())->ensure_kv_awake();
  const auto &p = *impl_;
  if (p.prime_in_flight_count_ >= 2U) {
    return false;
  }
  if (!is_first_chunk && (!p.pending_trunk_valid || p.unprimed_broken)) {
    return false;
  }

  const U32 local_max_rows =
      U32(p.local_trunk_ref.bytes / mul(p.trunk_width(), 2U));
  const U32 delegated_max_rows =
      p.delegated_trunk_ref.buffer
          ? U32(p.delegated_trunk_ref.bytes / mul(p.trunk_width(), 2U))
          : 0U;
  const bool use_delegated =
      (force_delegated || chunk_len > local_max_rows) &&
      p.save_delegated_trunk.has_value() &&
      p.save_delegated_trunk_pipe1.has_value();
  const U32 trunk_max_rows = use_delegated ? delegated_max_rows : local_max_rows;
  if (chunk_len > trunk_max_rows) {
    return false;
  }

  const U32 fold_total =
      is_first_chunk ? U32(chunk_len - 1U) : U32(chunk_len);
  if (fold_total > p.priming_cap) {
    return false;
  }
  const U32 base_hist = is_first_chunk ? 0U : p.hist_offset;
  if (base_hist + fold_total > p.max_context) {
    return false;
  }

  const auto &sv0 =
      use_delegated ? *p.save_delegated_trunk : p.save_local_trunk;
  const auto &sv1 =
      use_delegated ? *p.save_delegated_trunk_pipe1 : p.save_local_trunk_pipe1;
  if (!sv0.profile.icb || !sv1.profile.icb) {
    return false;
  }

  if (fold_total > 0U) {
    const U32 cond_mode = is_first_chunk ? 0U : 1U;
    const auto &t0 = use_delegated ? p.delegated_priming_profiles[cond_mode]
                                   : p.local_priming_profiles[cond_mode];
    const auto &t1 = use_delegated
                         ? p.delegated_priming_profiles_pipe1[cond_mode]
                         : p.local_priming_profiles_pipe1[cond_mode];
    const auto it0 = std::find_if(t0.begin(), t0.end(), [&](const auto &e) {
      return e.capacity >= fold_total;
    });
    const auto it1 = std::find_if(t1.begin(), t1.end(), [&](const auto &e) {
      return e.capacity >= fold_total;
    });
    if (it0 == t0.end() || !it0->profile.icb || it1 == t1.end() ||
        !it1->profile.icb) {
      return false;
    }

    if (!p.mtp_kv_pool) {
      return false;
    }
    const U32 kv_cap = p.effective_kv_capacity_tokens();
    if (is_first_chunk) {
      const U32 needed_pages = (fold_total + 63U) / 64U;
      if (fold_total > kv_cap ||
          needed_pages > p.mtp_kv_pool->free_pages() +
                             p.mtp_kv_pool->active_pages()) {
        return false;
      }
    } else {
      if (!p.mtp_kv_pool->can_append(fold_total) ||
          p.mtp_kv_pool->active_kv_tokens() + fold_total > kv_cap) {
        return false;
      }
      // Tail-page CoW guard: if the restored active frontier is not 64-token
      // page-aligned and shares its partial tail page with a cached prefix
      // (ref_count > 1), run this first chunk synchronously so CoW page copy
      // never submits an inline execute_batch while target prefill is in-flight.
      if ((p.mtp_kv_pool->active_kv_tokens() % 64U) != 0U) {
        const U32 active_pages = p.mtp_kv_pool->active_pages();
        if (active_pages > 0U) {
          const U32 tail_slot =
              p.mtp_kv_pool->physical_slot(active_pages - 1U);
          if (tail_slot != KvPagePool::unmapped &&
              p.mtp_kv_pool->ref_count(tail_slot) > 1U) {
            return false;
          }
        }
      }
    }
  }
  return true;
}

MtpAsyncPrimeStep MtpForward::enqueue_prime_prefill_chunk(
    std::span<const std::uint32_t> chunk_tokens, bool is_first_chunk,
    std::uint32_t pipe_slot, std::uint32_t trunk_row_offset,
    bool force_delegated) {
  auto &p = *impl_;
  p.ensure_kv_awake();
  if (chunk_tokens.empty() ||
      !can_pipeline_mtp_prime(chunk_tokens.size(), is_first_chunk,
                              force_delegated)) {
    throw std::invalid_argument(
        "MtpForward::enqueue_prime_prefill_chunk ineligible");
  }

  const U32 slot_i = pipe_slot & 1U;
  const U32 chunk_len = U32(chunk_tokens.size());
  const U32 local_max_rows =
      U32(p.local_trunk_ref.bytes / mul(p.trunk_width(), 2U));
  const U32 delegated_max_rows =
      p.delegated_trunk_ref.buffer
          ? U32(p.delegated_trunk_ref.bytes / mul(p.trunk_width(), 2U))
          : 0U;
  const bool use_delegated =
      (force_delegated || trunk_row_offset + chunk_len > local_max_rows) &&
      p.save_delegated_trunk.has_value() &&
      p.save_delegated_trunk_pipe1.has_value();
  const U32 trunk_max_rows = use_delegated ? delegated_max_rows : local_max_rows;
  if (trunk_row_offset + chunk_len > trunk_max_rows) {
    throw std::out_of_range(
        "MtpForward async prefill chunk exceeds trunk capacity");
  }

  if (is_first_chunk) {
    p.reset();
  }
  p.state_dirty_ = true;
  p.rewind_speculative_tail();

  const std::span<const U32> fold_toks =
      is_first_chunk ? chunk_tokens.subspan(1U) : chunk_tokens;
  const U32 fold_total = U32(fold_toks.size());

  MtpAsyncPrimeStep step;
  if (fold_total > 0U) {
    const U32 cond_mode = is_first_chunk ? 0U : 1U;
    auto &table =
        (slot_i == 0U)
            ? (use_delegated ? p.delegated_priming_profiles[cond_mode]
                             : p.local_priming_profiles[cond_mode])
            : (use_delegated ? p.delegated_priming_profiles_pipe1[cond_mode]
                             : p.local_priming_profiles_pipe1[cond_mode]);
    auto it = std::find_if(table.begin(), table.end(), [&](const auto &entry) {
      return entry.capacity >= fold_total;
    });
    if (it == table.end() || !it->profile.icb) {
      throw std::out_of_range("MtpForward async priming ICB unavailable");
    }

    const U32 kv_start = p.mtp_kv_pool->active_kv_tokens();
    const Ref tok_ref =
        (slot_i == 0U) ? p.get("fold_tokens") : p.fold_tokens_pipe1_;
    const Ref pos_ref =
        (slot_i == 0U) ? p.get("mtp_attn_pos") : p.mtp_attn_pos_pipe1_;

    const_cast<MetalBuffer *>(tok_ref.buffer)
        ->write(std::as_bytes(fold_toks), 0U);
    {
      std::array<U32, 1024> pos_buf{};
      for (U32 r = 0U; r < fold_total; ++r) {
        pos_buf[r] = kv_start + r;
      }
      const_cast<MetalBuffer *>(pos_ref.buffer)
          ->write(std::as_bytes(std::span<const U32>(pos_buf).first(fold_total)),
                  0U);
    }

    auto &prof = it->profile;
    for (const auto &patch : prof.patches) {
      const U32 val =
          patch.position ? kv_start : fold_total * patch.multiplier;
      Impl::patch_u32(prof, patch.offset, patch.word, val);
    }
    Impl::patch_u32(prof, it->embed_offset, 5U, fold_total);
    Impl::patch_u32(prof, it->stem_offset, 1U, fold_total);
    if (it->has_trunk_slice) {
      const U32 slice_rows =
          (it->cond_mode == 1U) ? (fold_total > 0U ? fold_total - 1U : 0U)
                                : fold_total;
      Impl::patch_u32(prof, it->trunk_slice_offset, 0U, slice_rows);
      Impl::patch_u32(prof, it->trunk_slice_offset, 2U, trunk_row_offset);
      Impl::patch_u32(prof, it->stem_offset, 4U, 0U);
    } else {
      Impl::patch_u32(prof, it->stem_offset, 4U, trunk_row_offset);
    }
    if (it->has_fc_dual) {
      Impl::patch_u32(prof, it->fc_dual_offset, 2U, fold_total);
    }
    Impl::patch_step_position(prof, it->attn_patches, p.hist_offset, kv_start);
    prof.parameters.write("step", prof.parameter_data);

    p.reserve_and_commit_kv(fold_total);
    step.prime_sub = p.context.replay_icb_async(*prof.icb);
    p.hist_offset += fold_total;
  }

  auto &sv =
      (slot_i == 0U)
          ? (use_delegated ? *p.save_delegated_trunk : p.save_local_trunk)
          : (use_delegated ? *p.save_delegated_trunk_pipe1
                           : p.save_local_trunk_pipe1);
  Impl::patch_u32(sv.profile, sv.save_params_offset, sv.src_row_word,
                  trunk_row_offset + chunk_len - 1U);
  sv.profile.parameters.write("step", sv.profile.parameter_data);
  step.save_sub = p.context.replay_icb_async(*sv.profile.icb);
  p.pending_trunk_valid = true;
  ++p.prime_in_flight_count_;
  return step;
}

MetalSubmission MtpForward::drain_prime_prefill_step(MtpAsyncPrimeStep &&step) {
  auto &p = *impl_;
  MetalSubmission total{};
  const bool was_valid = step.valid();
  if (step.prime_sub.valid()) {
    const auto s = p.context.wait_submission(std::move(step.prime_sub));
    total.dispatch_count += s.dispatch_count;
    total.timing.gpu_ms += s.timing.gpu_ms;
    total.timing.wall_ms += s.timing.wall_ms;
    total.shared_event_value = s.shared_event_value;
  }
  if (step.save_sub.valid()) {
    const auto s = p.context.wait_submission(std::move(step.save_sub));
    total.dispatch_count += s.dispatch_count;
    total.timing.gpu_ms += s.timing.gpu_ms;
    total.timing.wall_ms += s.timing.wall_ms;
    total.shared_event_value = s.shared_event_value;
  }
  if (was_valid && p.prime_in_flight_count_ > 0U) {
    --p.prime_in_flight_count_;
  }
  return total;
}

std::uint64_t
MtpForward::shrink_kv_pool_when_idle(std::uint32_t standby_pages) {
  auto &p = *impl_;
  if (!p.mtp_kv_pool || is_kv_hibernated()) {
    return 0ULL;
  }
  const U32 standby = std::max<U32>(1U, standby_pages);
  if (p.shared_kv) {
    auto &skv = *p.shared_kv;
    if (skv.allocator->free_pages() != skv.allocator->physical_pages() ||
        standby >= skv.allocator->physical_pages()) {
      return 0ULL;
    }
    {
      std::scoped_lock lock(skv.owners_mu);
      for (const Impl *own : skv.owners) {
        if (!own)
          continue;
        if (own->hist_offset != 0U || own->pending_trunk_valid ||
            own->prime_in_flight_count_ != 0U) {
          return 0ULL;
        }
      }
    }
    const U64 full_k = skv.key.size();
    const U64 full_v = skv.value.size();
    const U64 standby_b = std::max<U64>(256ULL, mul(U64(standby), skv.one_page_bytes));
    if (standby_b >= full_k || standby_b >= full_v) {
      return 0ULL;
    }
    const MetalBuffer *k_ptr = &skv.key;
    const MetalBuffer *v_ptr = &skv.value;
    if (skv.cow_profile.icb.has_value()) {
      skv.cow_had_icb = true;
      skv.cow_profile.icb.reset();
    }
    {
      std::scoped_lock lock(skv.owners_mu);
      for (Impl *own : skv.owners) {
        if (own)
          own->toggle_kv_icbs(k_ptr, v_ptr, /*rebuild_icbs=*/false);
      }
    }
    skv.full_key_bytes = full_k;
    skv.full_val_bytes = full_v;
    skv.key = MetalBuffer{};
    skv.value = MetalBuffer{};
    skv.key = p.context.make_buffer(standby_b);
    skv.value = p.context.make_buffer(standby_b);
    {
      std::scoped_lock lock(skv.owners_mu);
      for (Impl *own : skv.owners) {
        if (!own)
          continue;
        own->refs["mtp_cache_key"] = Ref{k_ptr, 0, standby_b};
        own->refs["mtp_cache_value"] = Ref{v_ptr, 0, standby_b};
      }
    }
    skv.hibernated = true;
    return (full_k - standby_b) + (full_v - standby_b);
  }

  if (p.hist_offset != 0U || p.pending_trunk_valid ||
      p.prime_in_flight_count_ != 0U ||
      p.mtp_kv_pool->free_pages() != p.mtp_kv_pool->physical_pages() ||
      standby >= p.mtp_kv_pool->physical_pages()) {
    return 0ULL;
  }
  const U64 one_page_b = kv_page_bytes(
      p.kv_format, 64U, U32(p.config.num_key_value_heads),
      U32(p.config.head_dim));
  const U64 standby_b = std::max<U64>(256ULL, mul(U64(standby), one_page_b));
  auto *k_buf = const_cast<MetalBuffer *>(p.get("mtp_cache_key").buffer);
  auto *v_buf = const_cast<MetalBuffer *>(p.get("mtp_cache_value").buffer);
  const U64 full_k = k_buf->size();
  const U64 full_v = v_buf->size();
  if (standby_b >= full_k || standby_b >= full_v) {
    return 0ULL;
  }
  p.toggle_kv_icbs(k_buf, v_buf, /*rebuild_icbs=*/false);
  p.private_full_key_bytes_ = full_k;
  p.private_full_val_bytes_ = full_v;
  *k_buf = MetalBuffer{};
  *v_buf = MetalBuffer{};
  *k_buf = p.context.make_buffer(standby_b);
  *v_buf = p.context.make_buffer(standby_b);
  p.refs["mtp_cache_key"] = Ref{k_buf, 0, standby_b};
  p.refs["mtp_cache_value"] = Ref{v_buf, 0, standby_b};
  p.private_kv_hibernated_ = true;
  return (full_k - standby_b) + (full_v - standby_b);
}

void MtpForward::expand_kv_pool_on_wake() { impl_->ensure_kv_awake(); }

bool MtpForward::is_kv_hibernated() const noexcept {
  if (impl_->shared_kv) {
    return impl_->shared_kv->hibernated;
  }
  return impl_->private_kv_hibernated_;
}

MetalSubmission MtpForward::fold_committed_only(
    std::span<const std::uint32_t> committed_tokens, bool use_icb) {
  auto &p = *impl_;
  p.ensure_kv_awake();
  p.drain_async_prime_if_needed();
  const U32 c = U32(committed_tokens.size());
  if (c == 0U || c > kMaxFoldTokens) {
    throw std::invalid_argument("MtpForward::fold_committed_only requires 1..6 tokens");
  }
  if (p.unprimed_broken) {
    return {};
  }
  p.rewind_speculative_tail();
  const U32 cond_mode = p.pending_trunk_valid ? 1U : 0U;
  if (cond_mode == 1U && c != 1U) {
    throw std::logic_error("MtpForward pending trunk fold expects 1 anchor token");
  }
  if (p.hist_offset + c > p.max_context) {
    throw std::out_of_range("MtpForward fold exceeds max_context");
  }
  p.ensure_kv_capacity_for_append(c);
  const U32 kv_start = p.mtp_kv_pool->active_kv_tokens();
  const_cast<MetalBuffer *>(p.get("fold_tokens").buffer)
      ->write(std::as_bytes(committed_tokens), 0U);
  {
    std::array<U32, kMaxFoldTokens> pos_buf{};
    for (U32 r = 0U; r < c; ++r) {
      pos_buf[r] = kv_start + r;
    }
    const_cast<MetalBuffer *>(p.get("mtp_attn_pos").buffer)
        ->write(std::as_bytes(std::span<const U32>(pos_buf).first(c)), 0U);
  }

  auto &fp = p.fold_only_profiles[cond_mode][c - 1U];
  Impl::patch_step_position(fp.profile, fp.attn_patches, p.hist_offset,
                            kv_start);
  fp.profile.parameters.write("step", fp.profile.parameter_data);

  p.reserve_and_commit_kv(c);

  MetalSubmission sub;
  if (use_icb && fp.profile.icb) {
    sub = p.context.replay_icb(*fp.profile.icb);
  } else {
    const std::array calls{
        MetalCommandInvocation{.plan = &fp.profile.plan,
                               .bindings = fp.profile.bindings,
                               .parameters = &fp.profile.parameters}};
    sub = p.context.execute_batch(calls);
  }
  p.hist_offset += c;
  p.pending_trunk_valid = false;
  p.state_dirty_ = true;
  return sub;
}

MtpPreparedProposal
MtpForward::prepare_propose(std::span<const std::uint32_t> committed_tokens,
                            std::uint32_t target_position,
                            std::uint32_t draft_tokens,
                            const GpuSamplingOptions &sampling, bool use_icb,
                            bool tokens_only) {
  auto &p = *impl_;
  p.ensure_kv_awake();
  p.drain_async_prime_if_needed();
  p.state_dirty_ = true;
  const U32 c = U32(committed_tokens.size());
  if (c == 0U || c > kMaxFoldTokens || draft_tokens == 0U ||
      draft_tokens > kMaxDraftTokens) {
    throw std::invalid_argument(
        "MtpForward::prepare_propose requires c in 1..6 and draft_tokens in 1..5");
  }
  if (p.unprimed_broken) {
    throw std::logic_error("MtpForward state is unprimed");
  }
  if (!p.valid_sampling_options(sampling)) {
    throw std::invalid_argument("MtpForward sampling options invalid");
  }

  // O(1) speculative KV rollback of any rejected drafts from the previous cycle!
  p.rewind_speculative_tail();

  const U32 cond_mode = p.pending_trunk_valid ? 1U : 0U;
  if (cond_mode == 1U && c != 1U) {
    throw std::logic_error("MtpForward first cycle with pending trunk requires c=1");
  }
  if (p.hist_offset + c != target_position) {
    throw std::logic_error(
        "MtpForward history frontier misaligned with target position: hist=" +
        std::to_string(p.hist_offset) + " c=" + std::to_string(c) +
        " target=" + std::to_string(target_position));
  }
  const U32 total_kv_append = c + (draft_tokens - 1U);
  if (p.hist_offset + total_kv_append > p.max_context) {
    throw std::out_of_range("MtpForward draft chain exceeds max_context");
  }
  p.ensure_kv_capacity_for_append(total_kv_append);
  const U32 kv_start = p.mtp_kv_pool->active_kv_tokens();

  const_cast<MetalBuffer *>(p.get("fold_tokens").buffer)
      ->write(std::as_bytes(committed_tokens), 0U);
  {
    std::array<U32, kMaxDraftTokens * 16U> pos_buf{};
    for (U32 r = 0U; r < c; ++r) {
      pos_buf[r] = kv_start + r;
    }
    for (U32 d = 1U; d < draft_tokens; ++d) {
      pos_buf[d * 16U] = kv_start + c + (d - 1U);
    }
    const_cast<MetalBuffer *>(p.get("mtp_attn_pos").buffer)
        ->write(std::as_bytes(
                    std::span<const U32>(pos_buf).first(draft_tokens * 16U)),
                0U);
  }

  auto &cp = p.chain_profiles[cond_mode][c - 1U][draft_tokens - 1U];
  auto &prof = cp.profile;

  const U32 eff_top_k =
      (sampling.temperature > 0.0F)
          ? (sampling.contract == SamplingContract::LegacyRejectionV1
                 ? (sampling.top_k == 0U
                        ? 32U
                        : std::min<U32>(sampling.top_k, 32U))
                 : sampling.top_k)
          : 1U;

  SamplingCouplingKey ckey =
      make_target_coupling_key(sampling, sampling.contract, /*legacy_draft=*/true);
  ckey.top_k = eff_top_k;

  for (U32 d = 0U; d < draft_tokens; ++d) {
    const U32 rope_pos =
        (d == 0U) ? p.hist_offset : (p.hist_offset + c + (d - 1U));
    const U32 kv_pos = (d == 0U) ? kv_start : (kv_start + c + (d - 1U));
    Impl::patch_step_position(prof, cp.steps[d], rope_pos, kv_pos);

    const PositionSamplingRow srow = make_position_sampling_row(
        ckey, U64(target_position) + U64(d) + 1ULL);
    std::memcpy(prof.parameter_data.data() + cp.steps[d].sample_offset, &srow,
                sizeof(srow));
  }
  prof.parameters.write("step", prof.parameter_data);

  // Reserve all c + (K - 1) KV positions; hist_offset only advances by c so
  // next cycle's truncate(hist_offset) rewinds the K - 1 speculative entries in O(1)!
  p.reserve_and_commit_kv(total_kv_append);
  p.hist_offset += c;
  p.pending_trunk_valid = false;

  MtpPreparedProposal prep;
  prep.partial.width = draft_tokens;
  prep.partial.short_matrix_calls = prof.short_matrix_calls;
  prep.partial.short_lane_calls = prof.short_lane_calls;
  prep.partial.gpu_selector = true;
  prep.icb = (use_icb && prof.icb) ? &(*prof.icb) : nullptr;
  prep.execution_profile = &cp;
  prep.committed_fold_count = c;
  prep.draft_tokens = draft_tokens;
  prep.target_position = target_position;
  prep.sampling = sampling;
  prep.tokens_only = tokens_only;
  return prep;
}

DFlash2DraftResult MtpForward::finish_propose(
    MtpPreparedProposal &&prepared, bool already_executed,
    MetalSubmission batched_submission) {
  auto &p = *impl_;
  const auto *cp =
      static_cast<const Impl::ChainProfile *>(prepared.execution_profile);
  if (!cp) {
    throw std::logic_error("MtpForward::finish_propose missing profile");
  }
  DFlash2DraftResult result = std::move(prepared.partial);
  if (already_executed) {
    result.submission = std::move(batched_submission);
  } else if (prepared.icb) {
    result.submission = p.context.replay_icb(*prepared.icb);
  } else {
    const std::array calls{
        MetalCommandInvocation{.plan = &cp->profile.plan,
                               .bindings = cp->profile.bindings,
                               .parameters = &cp->profile.parameters}};
    result.submission = p.context.execute_batch(calls);
  }
  result.draft_dispatches = result.submission.dispatch_count;

  const U32 k = prepared.draft_tokens;
  const auto raw = p.get("sampled").buffer->read(0U, U64(k) * 8ULL);
  result.host_read_bytes += raw.size();
  std::array<U32, kMaxDraftTokens * 2U> sampled_words{};
  std::memcpy(sampled_words.data(), raw.data(), raw.size());
  for (U32 d = 0U; d < k; ++d) {
    if ((sampled_words[2U * d + 1U] & 2U) != 0U) {
      throw std::runtime_error("nonfinite MTP draft logits");
    }
    if (sampled_words[2U * d] >= p.v) {
      throw std::runtime_error("MTP draft token out of vocabulary bounds");
    }
  }

  std::vector<U32> all_cids;
  std::vector<float> all_cscores;
  const U32 proposal_k =
      mtp_proposal_k(prepared.sampling, prepared.tokens_only, p.v);
  if (proposal_k > 0U) {
    const U64 stride = U64(kMaxGpuTopK);
    const auto raw_ids =
        p.get("compact_ids").buffer->read(0U, U64(k) * stride * 4ULL);
    const auto raw_sc =
        p.get("compact_scores").buffer->read(0U, U64(k) * stride * 4ULL);
    result.host_read_bytes += raw_ids.size() + raw_sc.size();
    all_cids.resize(U64(k) * stride);
    all_cscores.resize(U64(k) * stride);
    std::memcpy(all_cids.data(), raw_ids.data(), raw_ids.size());
    std::memcpy(all_cscores.data(), raw_sc.data(), raw_sc.size());
  }

  result.selection.tokens.resize(k);
  result.selection.steps.resize(k);
  for (U32 d = 0U; d < k; ++d) {
    const auto tok = std::int32_t(sampled_words[2U * d]);
    result.selection.tokens[d] = tok;
    SelectorStep step{.token = tok};
    if (!prepared.tokens_only) {
      if (proposal_k == 0U) {
        step.candidate_ids = {tok};
        step.probabilities = {1.0F};
      } else {
        const U32 base = d * kMaxGpuTopK;
        populate_mtp_proposal_step(step, proposal_k, p.v, all_cids.data() + base,
                                   all_cscores.data() + base,
                                   prepared.sampling.temperature,
                                   prepared.sampling.top_p,
                                   prepared.sampling.min_p);
      }
    }
    result.selection.steps[d] = std::move(step);
  }
  return result;
}

DFlash2DraftResult MtpForward::propose(
    std::span<const std::uint32_t> committed_tokens,
    std::uint32_t target_position, std::uint32_t draft_tokens,
    const GpuSamplingOptions &sampling, bool use_icb, bool tokens_only) {
  auto prep = prepare_propose(committed_tokens, target_position, draft_tokens,
                              sampling, use_icb, tokens_only);
  return finish_propose(std::move(prep), false);
}

bool MtpForward::can_propose_packed_batch(
    std::uint32_t batch_size) const noexcept {
  if (!impl_) {
    return false;
  }
  if (impl_->config.is_qwen4_exp && impl_->q4_weights.empty()) {
    return false;
  }
  return batch_size >= 2U && batch_size <= 8U &&
         (Impl::kMaxPackedFoldTokens * batch_size) <= impl_->priming_cap;
}

MtpPackedBatchResult MtpForward::propose_packed_batch(
    std::span<const MtpPackedSlotSlice> slices, bool use_icb) {
  auto &p = *impl_;
  p.ensure_kv_awake();
  p.drain_async_prime_if_needed();
  const U32 B = U32(slices.size());
  if (!can_propose_packed_batch(B)) {
    throw std::invalid_argument(
        "MtpForward::propose_packed_batch batch size unsupported");
  }

  std::vector<const Impl *> slot_ptrs;
  slot_ptrs.reserve(B);
  std::array<U32, 8> fold_counts{};
  std::array<U32, 8> fold_offsets{};
  std::array<U32, 8> cond_modes{};
  std::array<U32, 8> hist_before{};
  std::vector<U32> flat_tokens;
  flat_tokens.reserve(U64(B) * Impl::kMaxPackedFoldTokens);
  U32 total_fold = 0U;
  U32 max_k = 0U;
  std::uint8_t slot_yarn_mask = 0U;
  std::uint8_t slot_kv_accel_mask = 0U;
  bool any_probs = false;
  bool any_exceeds_packed_fold = false;

  for (U32 b = 0U; b < B; ++b) {
    const auto &sl = slices[b];
    if (!sl.slot_mtp || !sl.slot_mtp->impl_) {
      throw std::invalid_argument(
          "MtpForward::propose_packed_batch null slot_mtp");
    }
    const auto &sp = *sl.slot_mtp->impl_;
    if (sp.h != p.h || sp.q != p.q || sp.kv != p.kv || sp.v != p.v ||
        sp.moe_layer != p.moe_layer || sp.kv_format != p.kv_format ||
        sp.config.is_qwen4_exp != p.config.is_qwen4_exp ||
        sp.refs.contains("idx_raw") != p.refs.contains("idx_raw")) {
      throw std::invalid_argument(
          "MtpForward::propose_packed_batch incompatible slot geometry");
    }
    for (const auto *prev : slot_ptrs) {
      if (prev == &sp) {
        throw std::invalid_argument(
            "MtpForward::propose_packed_batch duplicate slot");
      }
    }
    const U32 c = U32(sl.committed_tokens.size());
    const U32 k = sl.draft_tokens;
    if (c == 0U || c > kMaxFoldTokens || k == 0U || k > kMaxDraftTokens) {
      throw std::invalid_argument(
          "MtpForward::propose_packed_batch requires c in 1..6 and k in 1..5");
    }
    if (c > Impl::kMaxPackedFoldTokens) {
      any_exceeds_packed_fold = true;
    }
    sl.slot_mtp->impl_->ensure_kv_awake();
    sl.slot_mtp->impl_->state_dirty_ = true;
    sl.slot_mtp->impl_->drain_async_prime_if_needed();
    if (sp.unprimed_broken) {
      throw std::logic_error("MtpForward packed slot state is unprimed");
    }
    if (!sp.valid_sampling_options(sl.sampling)) {
      throw std::invalid_argument(
          "MtpForward::propose_packed_batch sampling options invalid");
    }
    const U32 cond_mode = sp.pending_trunk_valid ? 1U : 0U;
    if (cond_mode == 1U && c != 1U) {
      throw std::logic_error(
          "MtpForward packed first cycle with pending trunk requires c=1");
    }
    if (sp.hist_offset + c != sl.target_position) {
      throw std::logic_error(
          "MtpForward packed history frontier misaligned with target position");
    }
    if (sp.hist_offset + c + (k - 1U) > sp.max_context) {
      throw std::out_of_range("MtpForward packed draft chain exceeds max_context");
    }
    slot_ptrs.push_back(&sp);
    if (sp.rope_yarn_enabled && sp.rope_yarn_table_ref.buffer != nullptr &&
        (sp.effective_rope_scaling_.effective_factor > 1.0F ||
         sp.effective_rope_scaling_.tier_index > 0U)) {
      slot_yarn_mask |= std::uint8_t(1U << b);
    }
    if (p.config.is_qwen4_exp && sp.mtp_kv_pool &&
        sp.mtp_kv_pool->has_logical_table()) {
      slot_kv_accel_mask |= std::uint8_t(1U << b);
    }
    fold_counts[b] = c;
    fold_offsets[b] = total_fold;
    cond_modes[b] = cond_mode;
    hist_before[b] = sp.hist_offset;
    flat_tokens.insert(flat_tokens.end(), sl.committed_tokens.begin(),
                       sl.committed_tokens.end());
    total_fold += c;
    max_k = std::max(max_k, k);
    if (!sl.tokens_only && sl.sampling.temperature > 0.0F) {
      any_probs = true;
    }
  }

  // Packed scatter/gather Metal kernels use a 5-row per-slot stride; when any
  // slot folds c == 6 tokens (d == 5 full acceptance), fall back transparently
  // to a single batched ICB replay across the per-slot chain profiles.
  if (any_exceeds_packed_fold) {
    MtpPackedBatchResult fallback;
    fallback.slot_results.resize(B);
    std::vector<MtpPreparedProposal> preps;
    preps.reserve(B);
    std::vector<MetalIcbProfile *> icbs;
    icbs.reserve(B);
    bool all_icb = use_icb;
    for (U32 b = 0U; b < B; ++b) {
      const auto &sl = slices[b];
      preps.push_back(sl.slot_mtp->prepare_propose(
          sl.committed_tokens, sl.target_position, sl.draft_tokens, sl.sampling,
          use_icb, sl.tokens_only));
      if (preps.back().icb == nullptr) {
        all_icb = false;
      } else {
        icbs.push_back(preps.back().icb);
      }
    }
    if (all_icb) {
      fallback.submission = p.context.replay_icb_batch(icbs);
      for (U32 b = 0U; b < B; ++b) {
        MetalSubmission sub = fallback.submission;
        sub.timing.gpu_ms /= double(B);
        sub.timing.wall_ms /= double(B);
        sub.dispatch_count /= B;
        fallback.slot_results[b] =
            slices[b].slot_mtp->finish_propose(std::move(preps[b]), true, sub);
      }
    } else {
      for (U32 b = 0U; b < B; ++b) {
        fallback.slot_results[b] =
            slices[b].slot_mtp->finish_propose(std::move(preps[b]), false);
        fallback.submission.timing.gpu_ms +=
            fallback.slot_results[b].submission.timing.gpu_ms;
        fallback.submission.timing.wall_ms +=
            fallback.slot_results[b].submission.timing.wall_ms;
        fallback.submission.dispatch_count +=
            fallback.slot_results[b].submission.dispatch_count;
      }
    }
    return fallback;
  }

  p.ensure_packed_workspace();
  auto &pb = p.acquire_packed_batch(
      {std::move(slot_ptrs), max_k, slot_yarn_mask, slot_kv_accel_mask});
  auto &prof = pb.profile;

  const_cast<MetalBuffer *>(p.get("fold_tokens").buffer)
      ->write(std::as_bytes(std::span<const U32>(flat_tokens)), 0U);

  for (std::size_t pi = 0; pi < pb.d0_patch_count; ++pi) {
    const auto &patch = prof.patches[pi];
    if (!patch.position) {
      Impl::patch_u32(prof, patch.offset, patch.word,
                      total_fold * patch.multiplier);
    }
  }

  if (p.config.is_qwen4_exp) {
    const U32 w = p.trunk_width();
    const U32 streams = U32(p.config.hc_count);
    for (U32 b = 0U; b < B; ++b) {
      const std::array<U32, 5> q4_stem_p{w, fold_counts[b], cond_modes[b],
                                         streams, 0U};
      std::memcpy(prof.parameter_data.data() + pb.d0_stem_offsets[b],
                  q4_stem_p.data(), sizeof(q4_stem_p));
    }
    MtpSlotLayoutParamsHost q4_layout_p{
        .batch_size = B,
        .q_cols = 2U * p.q,
        .kv_cols = p.kv,
        .mixer_cols = p.q,
        .hidden = w,
    };
    q4_layout_p.fold_counts = fold_counts;
    q4_layout_p.fold_offsets = fold_offsets;
    for (const U64 off : pb.d0_layout_offsets) {
      std::memcpy(prof.parameter_data.data() + off, &q4_layout_p,
                  sizeof(q4_layout_p));
    }
    MtpSlotLayoutParamsHost q4_hyper_p{
        .batch_size = B,
        .q_cols = 0U,
        .kv_cols = 0U,
        .mixer_cols = w,
        .hidden = w,
    };
    q4_hyper_p.fold_counts = fold_counts;
    q4_hyper_p.fold_offsets = fold_offsets;
    for (const U64 off : pb.d0_hyper_layout_offsets) {
      std::memcpy(prof.parameter_data.data() + off, &q4_hyper_p,
                  sizeof(q4_hyper_p));
    }
    if (!pb.d0_idx_layout_offsets.empty()) {
      const U32 idx_cols =
          U32(p.config.indexer_n_heads + 1) * U32(p.config.indexer_head_dim);
      MtpSlotLayoutParamsHost q4_idx_p{
          .batch_size = B,
          .q_cols = idx_cols,
          .kv_cols = 0U,
          .mixer_cols = 0U,
          .hidden = 0U,
      };
      q4_idx_p.fold_counts = fold_counts;
      q4_idx_p.fold_offsets = fold_offsets;
      for (const U64 off : pb.d0_idx_layout_offsets) {
        std::memcpy(prof.parameter_data.data() + off, &q4_idx_p,
                    sizeof(q4_idx_p));
      }
    }
  } else {
    const bool d0_dual_fc = p.use_fc_dual_bf16(Impl::kMaxPackedFoldTokens * B);
    for (U32 b = 0U; b < B; ++b) {
      const MtpStemNormsOffsetParamsHost stem_p{
          .hidden = p.h,
          .rows = fold_counts[b],
          .cond_mode = cond_modes[b],
          .write_concat = d0_dual_fc ? 0U : 1U,
          .trunk_row_base = 0U,
          .io_row_base = fold_offsets[b],
          .epsilon = float(p.config.rms_norm_eps),
          .target_norm_offset = p.effective_target_norm_offset(),
          .emb_norm_offset = p.norm_offsets.pre_fc_norm_embedding,
          .hid_norm_offset = p.norm_offsets.pre_fc_norm_hidden,
      };
      std::memcpy(prof.parameter_data.data() + pb.d0_stem_offsets[b], &stem_p,
                  sizeof(stem_p));
    }

    MtpSlotLayoutParamsHost layout_p{
        .batch_size = B,
        .q_cols = 2U * p.q,
        .kv_cols = p.kv,
        .mixer_cols = p.q,
        .hidden = p.h,
    };
    layout_p.fold_counts = fold_counts;
    layout_p.fold_offsets = fold_offsets;
    for (const U64 off : pb.d0_layout_offsets) {
      std::memcpy(prof.parameter_data.data() + off, &layout_p, sizeof(layout_p));
    }
  }

  std::array<U32, 8> kv_before{};
  for (U32 b = 0U; b < B; ++b) {
    auto &sp = *slices[b].slot_mtp->impl_;
    sp.rewind_speculative_tail();
    sp.ensure_kv_capacity_for_append(fold_counts[b] +
                                     (slices[b].draft_tokens - 1U));
    kv_before[b] = sp.mtp_kv_pool->active_kv_tokens();
  }

  {
    std::array<U32, kMaxDraftTokens * 8U * 16U> pb_pos{};
    for (U32 b = 0U; b < B; ++b) {
      const U32 pos_base =
          pb.d0_slot_attn[b].qsa_use_rope_pos ? hist_before[b] : kv_before[b];
      for (U32 r = 0U; r < fold_counts[b]; ++r) {
        pb_pos[b * 16U + r] = pos_base + r;
      }
      Impl::patch_step_tokens_and_pos(prof, pb.d0_slot_attn[b], fold_counts[b],
                                      hist_before[b], kv_before[b]);
    }
    for (U32 d = 1U; d < max_k; ++d) {
      for (U32 b = 0U; b < B; ++b) {
        const bool active = (d < slices[b].draft_tokens);
        const U32 tok_d = active ? 1U : 0U;
        const U32 rope_pos_d =
            active ? (hist_before[b] + fold_counts[b] + (d - 1U)) : 0U;
        const U32 kv_pos_d =
            active ? (kv_before[b] + fold_counts[b] + (d - 1U)) : 0U;
        pb_pos[(d * 8U + b) * 16U] =
            pb.chain_slot_attn[d][b].qsa_use_rope_pos ? rope_pos_d : kv_pos_d;
        Impl::patch_step_tokens_and_pos(prof, pb.chain_slot_attn[d][b], tok_d,
                                        rope_pos_d, kv_pos_d);
      }
    }
    const_cast<MetalBuffer *>(p.pb_get("pb_attn_pos").buffer)
        ->write(
            std::as_bytes(std::span<const U32>(pb_pos).first(max_k * 8U * 16U)),
            0U);
  }

  std::vector<PositionSamplingRow> srows(B);
  for (U32 d = 0U; d < max_k; ++d) {
    for (U32 b = 0U; b < B; ++b) {
      const auto &sl = slices[b];
      const bool active = (d < sl.draft_tokens);
      const U32 eff_top_k =
          (sl.sampling.temperature > 0.0F)
              ? (sl.sampling.contract == SamplingContract::LegacyRejectionV1
                     ? (sl.sampling.top_k == 0U
                            ? 32U
                            : std::min<U32>(sl.sampling.top_k, 32U))
                     : sl.sampling.top_k)
              : 1U;
      SamplingCouplingKey ckey = make_target_coupling_key(
          sl.sampling, sl.sampling.contract, /*legacy_draft=*/true);
      ckey.top_k = eff_top_k;
      srows[b] = make_position_sampling_row(
          ckey, U64(sl.target_position) + U64(d) + 1ULL, active);
    }
    for (const U64 off : pb.step_sample_offsets[d]) {
      std::memcpy(prof.parameter_data.data() + off, srows.data(),
                  B * sizeof(PositionSamplingRow));
    }
  }
  prof.parameters.write("step", prof.parameter_data);

  for (U32 b = 0U; b < B; ++b) {
    auto &sp = *slices[b].slot_mtp->impl_;
    sp.reserve_and_commit_kv(fold_counts[b] + (slices[b].draft_tokens - 1U));
    sp.hist_offset += fold_counts[b];
    sp.pending_trunk_valid = false;
  }

  MtpPackedBatchResult out;
  if (use_icb && prof.icb) {
    out.submission = p.context.replay_icb(*prof.icb);
  } else {
    const std::array calls{
        MetalCommandInvocation{.plan = &prof.plan,
                               .bindings = prof.bindings,
                               .parameters = &prof.parameters}};
    out.submission = p.context.execute_batch(calls);
  }

  const auto raw_sampled =
      p.pb_get("pb_sampled").buffer->read(0U, U64(max_k) * B * 8ULL);
  std::vector<U32> sampled_words(U64(max_k) * B * 2ULL);
  std::memcpy(sampled_words.data(), raw_sampled.data(), raw_sampled.size());

  std::vector<U32> all_cids;
  std::vector<float> all_cscores;
  std::size_t compact_read_bytes = 0U;
  if (any_probs) {
    const U64 n_entries = U64(max_k) * B * U64(kMaxGpuTopK);
    const auto raw_ids =
        p.pb_get("pb_compact_ids").buffer->read(0U, n_entries * 4ULL);
    const auto raw_sc =
        p.pb_get("pb_compact_scores").buffer->read(0U, n_entries * 4ULL);
    compact_read_bytes = raw_ids.size() + raw_sc.size();
    all_cids.resize(n_entries);
    all_cscores.resize(n_entries);
    std::memcpy(all_cids.data(), raw_ids.data(), raw_ids.size());
    std::memcpy(all_cscores.data(), raw_sc.data(), raw_sc.size());
  }

  const std::size_t total_read_bytes = raw_sampled.size() + compact_read_bytes;
  out.slot_results.resize(B);
  for (U32 b = 0U; b < B; ++b) {
    const auto &sl = slices[b];
    const U32 k = sl.draft_tokens;
    auto &res = out.slot_results[b];
    res.width = k;
    res.short_matrix_calls = prof.short_matrix_calls;
    res.short_lane_calls = prof.short_lane_calls;
    res.gpu_selector = true;
    res.submission = out.submission;
    res.submission.timing.gpu_ms /= double(B);
    res.submission.timing.wall_ms /= double(B);
    res.submission.dispatch_count /= B;
    res.draft_dispatches = res.submission.dispatch_count;
    res.host_read_bytes = (b == 0U) ? total_read_bytes : 0U;

    for (U32 d = 0U; d < k; ++d) {
      const U64 s_idx = (U64(d) * B + U64(b)) * 2ULL;
      if ((sampled_words[s_idx + 1ULL] & 2U) != 0U) {
        throw std::runtime_error("nonfinite packed MTP draft logits");
      }
      if (sampled_words[s_idx] >= p.v) {
        throw std::runtime_error(
            "packed MTP draft token out of vocabulary bounds");
      }
    }

    const U32 proposal_k = mtp_proposal_k(sl.sampling, sl.tokens_only, p.v);

    res.selection.tokens.resize(k);
    res.selection.steps.resize(k);
    for (U32 d = 0U; d < k; ++d) {
      const U64 s_idx = (U64(d) * B + U64(b)) * 2ULL;
      const auto tok = std::int32_t(sampled_words[s_idx]);
      res.selection.tokens[d] = tok;
      SelectorStep step{.token = tok};
      if (!sl.tokens_only) {
        if (proposal_k == 0U) {
          step.candidate_ids = {tok};
          step.probabilities = {1.0F};
        } else {
          const U64 base = (U64(d) * B + U64(b)) * U64(kMaxGpuTopK);
          populate_mtp_proposal_step(
              step, proposal_k, p.v, all_cids.data() + base,
              all_cscores.data() + base, sl.sampling.temperature,
              sl.sampling.top_p, sl.sampling.min_p);
        }
      }
      res.selection.steps[d] = std::move(step);
    }
  }
  return out;
}

QwenProfileDescription MtpForward::inspect_profile(std::uint32_t fold_tokens,
                                                   std::uint32_t draft_tokens) const {
  const auto &p = *impl_;
  if (fold_tokens == 0U || fold_tokens > kMaxFoldTokens || draft_tokens == 0U ||
      draft_tokens > kMaxDraftTokens) {
    throw std::invalid_argument("MtpForward::inspect_profile out of range");
  }
  const auto &prof =
      p.chain_profiles[0][fold_tokens - 1U][draft_tokens - 1U].profile;
  QwenProfileDescription desc;
  desc.capacity = fold_tokens;
  desc.verify = false;
  desc.dispatch_count = prof.plan.dispatch_count();
  desc.barrier_count = prof.plan.barrier_count();
  desc.numeric_contract_id = prof.numeric_contract_id;
  desc.sampling_contract_id =
      std::string(sampling_contract_name(p.sampling_contract));
  for (const auto &st : prof.stages) {
    desc.stages.push_back({st.name, st.length});
  }
  for (const auto &wr : prof.weight_routes) {
    desc.weights.push_back({wr.stage, wr.object, wr.format, wr.library,
                            wr.function, wr.family, wr.source,
                            wr.fallback_reason, wr.n, wr.k, wr.t, wr.grid,
                            wr.threads, wr.numeric_contract_id,
                            wr.row_exact_group, wr.row_exact_eligible});
  }
  return desc;
}

} // namespace omlx::m5
