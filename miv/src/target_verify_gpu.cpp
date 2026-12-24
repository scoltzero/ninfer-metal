#include "omlx_m5/target_verify_gpu.h"

#include "forward_plan.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace omlx::m5 {
namespace {
using namespace detail::forward;
constexpr U32 max_topk = kMaxLegacyVerifyTopK, max_proposal_k = 32,
              max_legacy_width = 8, max_coupled_rows = kMaxVerifyRows;
constexpr U64 kFast64TgMaxTopK = 64ULL;
constexpr U32 chunk = 256;
struct VerifyParams {
  U32 vocab, topk, blocks, groups, width, proposal_k, position;
  float temperature, top_p;
  float accept_uniform[7], correction_uniform[7], bonus_uniform;
  float min_p = 0.0F;
};
static_assert(sizeof(VerifyParams) == 100);
} // namespace

std::uint64_t target_gpu_verify_workspace_bytes(U32 vocabulary,SamplingContract contract) {
  if (!vocabulary)
    throw std::invalid_argument("target verifier vocabulary is empty");
  if (contract == SamplingContract::PositionCoupledV1) {
    return (max_coupled_rows - 1ULL) * 4ULL + max_coupled_rows * 4ULL + 16ULL +
           max_coupled_rows * 8ULL +
           2ULL * max_coupled_rows * kMaxGpuTopK * 4ULL +
           max_coupled_rows * 64ULL * 16ULL +
           2ULL * max_coupled_rows * kFast64TgMaxTopK * 64ULL * 4ULL +
           2ULL * (max_coupled_rows - 1ULL) * max_proposal_k * 4ULL;
  }
  (void)sampling_contract_name(contract);
  const U64 blocks = (U64(vocabulary) + chunk - 1) / chunk;
  const U64 groups = (blocks + 31) / 32;
  return (2 * max_legacy_width * (blocks + groups + 1) * max_topk +
          max_legacy_width + 7 + 2 * 7 * max_proposal_k + 4) *
         4;
}

class TargetGpuVerifier::Impl {
public:
  struct CoupledProfile {
    Profile profile;
    U64 options_offset = 0;
  };

  Impl(const MetalContext &selected, const MetalBuffer &target_logits,
       U32 vocabulary,const std::filesystem::path &libraries,SamplingContract contract)
      : context(selected), logits(target_logits), vocab(vocabulary),libraries(libraries),contract(contract) {
    (void)sampling_contract_name(contract);
    if(contract==SamplingContract::PositionCoupledV1) {
      if(!vocab || logits.size()<mul(mul(8U,vocab),2U))
        throw std::invalid_argument("position sampler geometry");
      const U64 row_bytes = mul(U64(vocab), 2ULL);
      max_coupled_width = std::min<U32>(
          max_coupled_rows, U32(logits.size() / row_bytes));
      fast_64tg_topk = std::filesystem::is_regular_file(
          libraries / "omlx_m5_dflash_forward.metallib");
      allocate("parts", U64(max_coupled_width) * 64ULL * 16ULL);
      if (fast_64tg_topk) {
        allocate("partial_ids",
                 U64(max_coupled_width) * kFast64TgMaxTopK * 64ULL * 4ULL);
        allocate("partial_scores",
                 U64(max_coupled_width) * kFast64TgMaxTopK * 64ULL * 4ULL);
        allocate("proposal_ids",
                 U64(max_coupled_width - 1U) * max_proposal_k * 4ULL);
        allocate("proposal_q",
                 U64(max_coupled_width - 1U) * max_proposal_k * 4ULL);
        proposal_ids_buf =
            const_cast<MetalBuffer *>(get("proposal_ids").buffer);
        proposal_q_buf = const_cast<MetalBuffer *>(get("proposal_q").buffer);
      }
      allocate("sampled", U64(max_coupled_width) * 8ULL);
      allocate("compact_ids", U64(max_coupled_width) * kMaxGpuTopK * 4ULL);
      allocate("compact_scores", U64(max_coupled_width) * kMaxGpuTopK * 4ULL);
      allocate("proposal_tokens", U64(max_coupled_width - 1U) * 4ULL);
      allocate("licensed", U64(max_coupled_width) * 4ULL);
      allocate("meta", 16ULL);
      if (max_coupled_width >= 16U && fast_64tg_topk) {
        allocate("tree_sample_rows", 16ULL * sizeof(PositionSamplingRow));
        allocate("tree_meta_in", 16ULL);
        allocate("default_tree_accepted_path", 64ULL);
        tree_sample_rows_buf =
            const_cast<MetalBuffer *>(get("tree_sample_rows").buffer);
        tree_meta_in_buf =
            const_cast<MetalBuffer *>(get("tree_meta_in").buffer);
        tree_accepted_path_buf = const_cast<MetalBuffer *>(
            get("default_tree_accepted_path").buffer);
      }
      sampled_buf = const_cast<MetalBuffer *>(get("sampled").buffer);
      compact_ids_buf = get("compact_ids").buffer;
      compact_scores_buf = get("compact_scores").buffer;
      proposal_tokens_buf =
          const_cast<MetalBuffer *>(get("proposal_tokens").buffer);
      licensed_buf = get("licensed").buffer;
      meta_buf = get("meta").buffer;
      const Ref logits_ref{&logits,0,logits.size()};
      for(U32 w=1;w<=max_coupled_width;++w) {
        auto &cp=coupled_profiles[w-1];
        Encoder e(context,libraries,w,
                  std::string(fast_64tg_topk
                                  ? "target.verify.position-coupled-v5.mcw"
                                  : "target.verify.position-coupled-v2.mcw") +
                      std::to_string(max_coupled_width) + ".ls" +
                      std::to_string(logits.size()) + ".w" + std::to_string(w));
        const std::vector<std::byte> init_opts(U64(w)*sizeof(PositionSamplingRow));
        const auto geom=words({vocab,w,w,0});
        e.begin_stage("sample_logits");
        if (fast_64tg_topk) {
          auto &s1 = e.emit(
              "dflash_forward", "omlx_m5_coupled_verify_stage1",
              {.width = 64U * 256U, .height = w}, {.width = 256U},
              {logits_ref, get("parts"), get("partial_ids"),
               get("partial_scores")});
          cp.options_offset = e.dynamic(s1, 4, init_opts);
          e.constant(s1, 5, geom);
          auto &s2 = e.emit(
              "dflash_forward", "omlx_m5_coupled_verify_stage2",
              {.width = 256U, .height = w}, {.width = 256U},
              {logits_ref, get("parts"), get("partial_ids"),
               get("partial_scores"), get("sampled"), get("compact_ids"),
               get("compact_scores")});
          (void)e.dynamic(s2, 7, init_opts);
          e.constant(s2, 8, geom);
          e.begin_stage("verify_equality");
          auto &eq = e.emit(
              "dflash_forward", "omlx_m5_coupled_verify_select",
              {.width = 32U}, {.width = 32U},
              {get("sampled"), get("proposal_tokens"), get("compact_ids"),
               get("compact_scores"), get("proposal_ids"), get("proposal_q"),
               get("licensed"), get("meta")});
          (void)e.dynamic(eq, 8, init_opts);
          e.constant(eq, 9, words({w, vocab, max_proposal_k, 0U}));
        } else {
          auto &s1=e.emit("position_sampling","omlx_m5_position_sample_logits_stage1",
            {.width=64U*256U,.height=w},{.width=256U},{logits_ref,get("parts")});
          cp.options_offset=e.dynamic(s1,2,init_opts);
          e.constant(s1,3,geom);
          auto &s2=e.emit("position_sampling","omlx_m5_position_sample_logits_stage2",
            {.width=256U,.height=w},{.width=256U},
            {logits_ref,get("parts"),get("sampled"),get("compact_ids"),get("compact_scores")});
          (void)e.dynamic(s2,5,init_opts);
          e.constant(s2,6,geom);
          e.begin_stage("verify_equality");
          auto &eq=e.emit("position_sampling","omlx_m5_position_verify_equality",
            {.width=1U},{.width=32U},
            {get("sampled"),get("proposal_tokens"),get("licensed"),get("meta")});
          e.constant(eq,4,words({w}));
        }
        cp.profile=e.finish(true);
      }
      {
        Encoder e(context,libraries,max_coupled_width,"target.verify.position-coupled-v2.eq-only.mcw"+std::to_string(max_coupled_width)+".ls"+std::to_string(logits.size()));
        auto &d=e.emit("position_sampling","omlx_m5_position_verify_equality",
          {.width=1U},{.width=32U},
          {get("sampled"),get("proposal_tokens"),get("licensed"),get("meta")});
        e.profile.sampling_offset=e.dynamic(d,4,words({max_coupled_width}));
        equality_only_profile=e.finish(true);
      }
      return;
    }
    if (vocab < max_topk || U64(max_legacy_width) * vocab * 2 > logits.size() ||
        target_gpu_verify_workspace_bytes(vocab) >
            context.capabilities().max_buffer_length)
      throw std::invalid_argument("target verifier resource geometry invalid");
    const U64 blocks = (U64(vocab) + chunk - 1) / chunk;
    const U64 groups = (blocks + 31) / 32;
    allocate("partial_ids", max_legacy_width * blocks * max_topk * 4);
    allocate("partial_scores", max_legacy_width * blocks * max_topk * 4);
    allocate("group_ids", max_legacy_width * groups * max_topk * 4);
    allocate("group_scores", max_legacy_width * groups * max_topk * 4);
    allocate("ids", max_legacy_width * max_topk * 4);
    allocate("scores", max_legacy_width * max_topk * 4);
    allocate("proposal_tokens", 7 * 4);
    allocate("proposal_ids", 7 * max_proposal_k * 4);
    allocate("proposal_q", 7 * max_proposal_k * 4);
    allocate("licensed", max_legacy_width * 4);
    allocate("meta", 4 * 4);
    Encoder e(context, libraries, 8,
              "target.verify.selector.v1.ls" + std::to_string(logits.size()));
    const VerifyParams initial{.vocab = vocab,
                               .topk = max_topk,
                               .blocks = U32(blocks),
                               .groups = U32(groups),
                               .width = max_legacy_width};
    const auto raw = std::as_bytes(std::span(&initial, 1));
    const std::vector<std::byte> params(raw.begin(), raw.end());
    e.begin_stage("target_topk_chunks");
    auto &chunks =
        e.emit("target_verify_gpu", "omlx_m5_target_topk_chunks",
               {.width = blocks, .height = max_legacy_width}, {.width = 128},
               {{&logits, 0, logits.size()},
                get("partial_ids"),
                get("partial_scores")});
    e.profile.sampling_offset = e.dynamic(chunks, 3, params);
    e.begin_stage("target_topk_reduce");
    auto &reduce =
        e.emit("target_verify_gpu", "omlx_m5_target_topk_reduce32",
               {.width = groups, .height = max_legacy_width}, {.width = 128},
               {get("partial_ids"), get("partial_scores"), get("group_ids"),
                get("group_scores")});
    e.dynamic(reduce, 4, params);
    e.begin_stage("target_topk_merge");
    auto &merge = e.emit(
        "target_verify_gpu", "omlx_m5_target_topk_merge",
        {.width = max_legacy_width}, {.width = 32},
        {get("group_ids"), get("group_scores"), get("ids"), get("scores")});
    e.dynamic(merge, 4, params);
    e.begin_stage("target_verify_decision");
    auto &decision = e.emit("target_verify_gpu", "omlx_m5_target_verify_select",
                            {.width = 1}, {.width = 32},
                            {get("ids"), get("scores"), get("proposal_tokens"),
                             get("proposal_ids"), get("proposal_q"),
                             get("licensed"), get("meta")});
    e.dynamic(decision, 7, params);
    profile = e.finish();
    if (context.capabilities().profile.compute_icb_eligible)
      profile.icb.emplace(context.prepare_icb_profile(
          profile.plan.key(), {.plan = &profile.plan,
                               .bindings = profile.bindings,
                               .parameters = &profile.parameters}));
  }

  void validate_coupled_row(const PositionSamplingRow &r) const {
    if(!std::isfinite(r.temperature)||r.temperature<0||
       !std::isfinite(r.top_p)||r.top_p<0||r.top_p>1||
       !std::isfinite(r.min_p)||r.min_p<0||r.min_p>1||
       r.top_k>kMaxGpuTopK||(r.temperature>0&&r.top_k>vocab)||r.valid>1||
       (r.purpose!=target_sampling_purpose&&r.purpose!=draft_sampling_purpose))
      throw std::invalid_argument("position sampling row/options invalid");
  }

  U64 resolve_coupled_compact_rows(std::span<const PositionSamplingRow> rows) {
    const U32 count=U32(rows.size());
    auto raw=sampled_buf->view(0,U64(count)*8);
    U64 read_bytes=raw.size();
    for(U32 i=0;i<count;++i) {
      std::array<U32,2> m{};
      std::memcpy(m.data(),raw.data()+U64(i)*8,8);
      if(m[1]&2U)throw std::runtime_error("nonfinite coupled target logits");
      if(m[1]&4U) {
        auto rb=logits.view(U64(i)*vocab*2ULL,U64(vocab)*2ULL);
        read_bytes+=rb.size();
        std::vector<U32> all_ids(vocab);std::iota(all_ids.begin(),all_ids.end(),0U);
        std::vector<float> all_scores(vocab);
        for(U32 t=0;t<vocab;++t) {
          std::uint16_t code=0;std::memcpy(&code,rb.data()+U64(t)*2ULL,2);
          all_scores[t]=std::bit_cast<float>(U32(code)<<16U);
        }
        const U32 tok=position_sample_candidates(all_ids,all_scores,rows[i]);
        const std::array<U32,2> resolved{tok,0U};
        sampled_buf->write(std::as_bytes(std::span(resolved)),U64(i)*8);
      } else if(m[1]&1U) {
        const U32 exported=m[1]>>8U;
        const U32 eff_k=rows[i].top_k==0U?std::min<U32>(vocab,kMaxGpuTopK)
                                         :std::min<U32>(rows[i].top_k,std::min<U32>(vocab,kMaxGpuTopK));
        const U32 k=exported?std::min<U32>(exported,kMaxGpuTopK):eff_k;
        auto ib=compact_ids_buf->view(U64(i)*kMaxGpuTopK*4,U64(k)*4);
        auto sb=compact_scores_buf->view(U64(i)*kMaxGpuTopK*4,U64(k)*4);
        std::vector<U32> cids(k);
        std::vector<float> cscores(k);
        std::memcpy(cids.data(),ib.data(),ib.size());
        std::memcpy(cscores.data(),sb.data(),sb.size());
        PositionSamplingRow sub_row=rows[i];
        if(sub_row.top_k>k)sub_row.top_k=k;
        const U32 tok=position_sample_candidates(cids,cscores,sub_row);
        read_bytes+=ib.size()+sb.size();
        const std::array<U32,2> resolved{tok,0U};
        sampled_buf->write(std::as_bytes(std::span(resolved)),U64(i)*8);
      }
    }
    return read_bytes;
  }

  MetalSubmission run_equality_only(U32 width, bool use_icb) {
    auto &cp=coupled_profiles[width-1];
    if(use_icb&&cp.profile.icb) {
      return context.replay_icb(*cp.profile.icb,"verify_equality");
    }
    auto &eq=equality_only_profile;
    std::memcpy(eq.parameter_data.data()+eq.sampling_offset,&width,4);
    eq.parameters.write("step",eq.parameter_data);
    const std::array calls{MetalCommandInvocation{
        .plan=&eq.plan,.bindings=eq.bindings,.parameters=&eq.parameters}};
    return context.execute_batch(calls);
  }

  bool prepare_coupled_proposals(
      std::span<const SelectorStep> proposals,
      const GpuSamplingOptions &sampling, U64 absolute_position, U32 width,
      std::span<PositionSamplingRow> out_rows) {
    const bool rejection =
        fast_64tg_topk && sampling.temperature > 0.0F && !proposals.empty() &&
        !proposals.front().probabilities.empty();
    const SamplingCouplingKey ckey =
        make_target_coupling_key(sampling, contract);
    for (U32 r = 0; r < width; ++r) {
      out_rows[r] = make_position_sampling_row(ckey, absolute_position + r + 1);
      validate_coupled_row(out_rows[r]);
      out_rows[r].reserved = rejection ? 1U : 0U;
    }
    std::array<U32, max_coupled_rows - 1U> tokens{};
    for (U32 r = 0; r < proposals.size(); ++r) {
      if (proposals[r].token < 0 || U32(proposals[r].token) >= vocab)
        throw std::invalid_argument("position proposal token invalid");
      tokens[r] = U32(proposals[r].token);
    }
    if (!proposals.empty()) {
      proposal_tokens_buf->write(
          std::as_bytes(std::span(tokens).first(proposals.size())));
    }
    if (rejection) {
      std::array<U32, (max_coupled_rows - 1U) * max_proposal_k> q_ids;
      std::array<float, (max_coupled_rows - 1U) * max_proposal_k> q_probs;
      q_ids.fill(0xffffffffU);
      q_probs.fill(0.0F);
      for (U32 r = 0; r < proposals.size(); ++r) {
        const auto &step = proposals[r];
        if (step.candidate_ids.size() != step.probabilities.size() ||
            step.candidate_ids.empty() ||
            step.candidate_ids.size() > max_proposal_k) {
          throw std::invalid_argument(
              "coupled rejection proposal candidate width invalid");
        }
        for (U32 j = 0; j < step.candidate_ids.size(); ++j) {
          const auto cid = step.candidate_ids[j];
          const float cp = step.probabilities[j];
          if (cid < 0 || U32(cid) >= vocab || !std::isfinite(cp) || cp < 0.0F) {
            throw std::invalid_argument(
                "coupled rejection proposal candidate invalid");
          }
          q_ids[r * max_proposal_k + j] = U32(cid);
          q_probs[r * max_proposal_k + j] = cp;
        }
      }
      const std::size_t q_elems = proposals.size() * max_proposal_k;
      proposal_ids_buf->write(
          std::as_bytes(std::span(q_ids).first(q_elems)));
      proposal_q_buf->write(
          std::as_bytes(std::span(q_probs).first(q_elems)));
    }
    return rejection;
  }

  TargetGpuVerifyDecision resolve_rejection_full_vocab_fallback(
      std::span<const PositionSamplingRow> rows,
      std::span<const SelectorStep> proposals,
      const GpuSamplingOptions &sampling, U32 width,
      MetalSubmission &&initial_sub) {
    constexpr std::uint64_t kRejectPurpose = 0x52454a31554e4946ULL;
    TargetGpuVerifyDecision result;
    result.submission = std::move(initial_sub);
    result.compact_cpu_fallback = true;
    std::vector<U32> all_ids(vocab);
    std::vector<float> all_scores(vocab);
    for (U32 r = 0; r < width; ++r) {
      auto rb = logits.view(U64(r) * vocab * 2ULL, U64(vocab) * 2ULL);
      result.host_read_bytes += rb.size();
      for (U32 t = 0; t < vocab; ++t) {
        std::uint16_t code = 0;
        std::memcpy(&code, rb.data() + U64(t) * 2ULL, 2);
        all_scores[t] = std::bit_cast<float>(U32(code) << 16U);
        if (!std::isfinite(all_scores[t]))
          throw std::runtime_error("nonfinite coupled target logits");
      }
      std::iota(all_ids.begin(), all_ids.end(), 0U);
      const U32 count =
          sampling.top_k == 0U ? vocab : std::min<U32>(sampling.top_k, vocab);
      std::partial_sort(
          all_ids.begin(), all_ids.begin() + count, all_ids.end(),
          [&](U32 a, U32 b) {
            return all_scores[a] > all_scores[b] ||
                   (all_scores[a] == all_scores[b] && a < b);
          });
      const double max_s = double(all_scores[all_ids[0]]);
      std::vector<double> w(count, 0.0);
      double z0 = 0.0;
      for (U32 i = 0; i < count; ++i) {
        w[i] = std::exp((double(all_scores[all_ids[i]]) - max_s) /
                        double(sampling.temperature));
        z0 += w[i];
      }
      U32 retained = count;
      if (sampling.top_p < 1.0F && z0 > 0.0) {
        double cum = 0.0;
        for (U32 i = 0; i < count; ++i) {
          cum += w[i] / z0;
          if (cum >= double(sampling.top_p)) {
            retained = i + 1U;
            break;
          }
        }
      }
      if (sampling.min_p > 0.0F) {
        U32 keep = 1U;
        for (U32 i = 1U; i < retained; ++i) {
          if (w[i] >= double(sampling.min_p))
            keep = i + 1U;
          else
            break;
        }
        retained = std::min(retained, keep);
      }
      double kept_z = 0.0;
      for (U32 i = 0; i < retained; ++i)
        kept_z += w[i];
      std::vector<float> p_prob(retained, 0.0F);
      for (U32 i = 0; i < retained; ++i)
        p_prob[i] = float(w[i] / kept_z);

      if (r < proposals.size()) {
        const auto &step = proposals[r];
        const U32 x = U32(step.token);
        float q_x = 0.0F;
        for (std::size_t j = 0; j < step.candidate_ids.size(); ++j) {
          if (U32(step.candidate_ids[j]) == x)
            q_x += step.probabilities[j];
        }
        float p_x = 0.0F;
        for (U32 i = 0; i < retained; ++i) {
          if (all_ids[i] == x) {
            p_x = p_prob[i];
            break;
          }
        }
        const float u_acc = position_sampling_uniform(
            rows[r].seed, rows[r].position, 0xACCE9701U, kRejectPurpose);
        const bool accept =
            (q_x > 0.0F) ? (p_x >= q_x || (u_acc * q_x < p_x)) : (p_x >= 1.0F);
        if (accept) {
          result.verification.licensed_outputs.push_back(std::int32_t(x));
          ++result.verification.accepted_proposals;
          continue;
        }
        std::vector<float> res(retained, 0.0F);
        float res_total = 0.0F;
        for (U32 i = 0; i < retained; ++i) {
          float q_i = 0.0F;
          for (std::size_t j = 0; j < step.candidate_ids.size(); ++j) {
            if (U32(step.candidate_ids[j]) == all_ids[i])
              q_i += step.probabilities[j];
          }
          res[i] = std::max(0.0F, p_prob[i] - q_i);
          res_total += res[i];
        }
        U32 corr = all_ids[0];
        if (res_total > 1e-12F) {
          const float u_res = position_sampling_uniform(
              rows[r].seed, rows[r].position, 0xC022EC71U, kRejectPurpose);
          const float thresh = u_res * res_total;
          float cum = 0.0F;
          U32 last_pos = 0U;
          bool picked = false;
          for (U32 i = 0; i < retained; ++i) {
            if (res[i] > 0.0F) {
              last_pos = i;
              cum += res[i];
              if (thresh < cum) {
                corr = all_ids[i];
                picked = true;
                break;
              }
            }
          }
          if (!picked)
            corr = all_ids[last_pos];
        }
        result.verification.licensed_outputs.push_back(std::int32_t(corr));
        result.verification.used_correction = true;
        return result;
      }

      const float u_bon = position_sampling_uniform(
          rows[r].seed, rows[r].position, 0xB0A05EEDU, kRejectPurpose);
      float cum = 0.0F;
      U32 bonus = all_ids[retained - 1U];
      for (U32 i = 0; i < retained; ++i) {
        cum += p_prob[i];
        if (u_bon < cum) {
          bonus = all_ids[i];
          break;
        }
      }
      result.verification.licensed_outputs.push_back(std::int32_t(bonus));
    }
    return result;
  }

  TargetGpuVerifyDecision finish_coupled_submission(
      std::span<const PositionSamplingRow> rows, U32 width, U32 proposal_count,
      bool use_icb, MetalSubmission &&initial_sub,
      std::span<const SelectorStep> rejection_proposals = {},
      const GpuSamplingOptions *rejection_sampling = nullptr) {
    TargetGpuVerifyDecision result;
    result.submission=std::move(initial_sub);
    auto read_meta=[&]{
      auto raw=meta_buf->view(0,16);
      result.host_read_bytes+=16;
      std::array<U32,4> m{};
      std::memcpy(m.data(),raw.data(),16);
      return m;
    };
    auto meta=read_meta();
    if(meta[3]&2U)throw std::runtime_error("nonfinite coupled target logits");
    if(meta[3]&5U) {
      if (!rows.empty() && (rows[0].reserved & 1U) != 0U &&
          rejection_sampling != nullptr) {
        auto fb = resolve_rejection_full_vocab_fallback(
            rows, rejection_proposals, *rejection_sampling, width,
            std::move(result.submission));
        fb.host_read_bytes += result.host_read_bytes;
        return fb;
      }
      result.host_read_bytes+=resolve_coupled_compact_rows(rows);
      result.compact_cpu_fallback=true;
      auto rerun=run_equality_only(width,use_icb);
      result.submission.dispatch_count+=rerun.dispatch_count;
      result.submission.timing.gpu_ms+=rerun.timing.gpu_ms;
      result.submission.timing.wall_ms+=rerun.timing.wall_ms;
      meta=read_meta();
    }
    if(!meta[0]||meta[0]>width||meta[1]>proposal_count||meta[3])
      throw std::runtime_error("position verification metadata invalid");
    auto licensed=licensed_buf->view(0,U64(meta[0])*4);
    result.host_read_bytes+=licensed.size();
    result.verification.licensed_outputs.resize(meta[0]);
    std::memcpy(result.verification.licensed_outputs.data(),licensed.data(),licensed.size());
    result.verification.accepted_proposals=meta[1];
    result.verification.used_correction=meta[2]!=0;
    return result;
  }

  Ref get(std::string_view name) const { return refs.at(std::string(name)); }
  void allocate(std::string name, U64 bytes) {
    auto buffer = std::make_unique<MetalBuffer>(context.make_buffer(bytes));
    refs.emplace(std::move(name), Ref{buffer.get(), 0, bytes});
    buffers.push_back(std::move(buffer));
  }
  const MetalContext &context;
  const MetalBuffer &logits;
  U32 vocab;
  std::filesystem::path libraries;
  U32 max_coupled_width = max_coupled_rows;
  bool fast_64tg_topk = false;
  std::vector<std::unique_ptr<MetalBuffer>> buffers;
  std::map<std::string, Ref> refs;
  MetalBuffer *sampled_buf = nullptr;
  const MetalBuffer *compact_ids_buf = nullptr;
  const MetalBuffer *compact_scores_buf = nullptr;
  MetalBuffer *proposal_tokens_buf = nullptr;
  MetalBuffer *proposal_ids_buf = nullptr;
  MetalBuffer *proposal_q_buf = nullptr;
  const MetalBuffer *licensed_buf = nullptr;
  const MetalBuffer *meta_buf = nullptr;
  MetalBuffer *tree_sample_rows_buf = nullptr;
  MetalBuffer *tree_meta_in_buf = nullptr;
  MetalBuffer *tree_accepted_path_buf = nullptr;
  const MetalBuffer *bound_tree_tokens = nullptr;
  const MetalBuffer *bound_tree_rows = nullptr;
  const MetalBuffer *bound_q4_tree_obs = nullptr;
  const MetalBuffer *bound_q4_cand_ids = nullptr;
  const MetalBuffer *bound_q4_cand_q = nullptr;
  std::array<Profile, 5> q4_tree_profiles{};
  std::array<U64, 5> q4_tree_select_offsets{};
  const MetalBuffer *bound_mt4_meta = nullptr;
  MetalBuffer *bound_mt4_accepted_paths = nullptr;
  U32 mt4_slot_idx = 0;
  Profile mt4_profile;
  U64 mt4_options_offset = 0;
  U64 mt4_select_offset = 0;
  Profile tree16_profile;
  U64 tree16_select_offset = 0;
  Profile profile;
  std::array<CoupledProfile, max_coupled_rows> coupled_profiles{};
  Profile equality_only_profile;
  SamplingContract contract;
};

TargetGpuVerifier::TargetGpuVerifier(const MetalContext &context,
                                     const MetalBuffer &logits, U32 vocabulary,
                                     const std::filesystem::path &libraries,SamplingContract contract)
    : impl_(std::make_unique<Impl>(context,logits,vocabulary,libraries,contract)) {}
TargetGpuVerifier::~TargetGpuVerifier() = default;

bool TargetGpuVerifier::can_enqueue_select(bool use_icb) const noexcept {
  const auto &p = *impl_;
  return use_icb && p.contract == SamplingContract::PositionCoupledV1 &&
         p.coupled_profiles[0].profile.icb.has_value();
}

TargetGpuVerifyHandoffBuffers
TargetGpuVerifier::handoff_buffers() const noexcept {
  const auto &p = *impl_;
  return TargetGpuVerifyHandoffBuffers{
      .proposal_tokens = p.proposal_tokens_buf,
      .proposal_ids = p.proposal_ids_buf,
      .proposal_q = p.proposal_q_buf,
      .max_proposal_k = max_proposal_k,
  };
}

void TargetGpuVerifier::bind_tree_inputs(const MetalBuffer *tree_tokens,
                                         const MetalBuffer *tree_rows,
                                         MetalBuffer *accepted_path) {
  auto &p = *impl_;
  if (p.contract != SamplingContract::PositionCoupledV1 ||
      !p.fast_64tg_topk || p.max_coupled_width < 16U ||
      tree_tokens == nullptr || tree_rows == nullptr) {
    throw std::invalid_argument("TargetGpuVerifier tree binding unsupported");
  }
  if (accepted_path != nullptr) {
    p.tree_accepted_path_buf = accepted_path;
  }
  p.bound_tree_tokens = tree_tokens;
  p.bound_tree_rows = tree_rows;
  Encoder e(p.context, p.libraries, 16U,
            "target.verify.tree16.v1.ls" + std::to_string(p.logits.size()) +
                ".v" + std::to_string(p.vocab));
  const Ref logits_ref{&p.logits, 0, p.logits.size()};
  const auto geom = words({p.vocab, 16U, 16U, 0U});
  e.begin_stage("sample_logits");
  auto &s1 = e.emit(
      "dflash_forward", "omlx_m5_coupled_verify_stage1_dev",
      {.width = 64U * 256U, .height = 16U}, {.width = 256U},
      {logits_ref, p.get("parts"), p.get("partial_ids"),
       p.get("partial_scores"), p.get("tree_sample_rows")});
  e.constant(s1, 5, geom);
  auto &s2 = e.emit(
      "dflash_forward", "omlx_m5_coupled_verify_stage2_dev",
      {.width = 256U, .height = 16U}, {.width = 256U},
      {logits_ref, p.get("parts"), p.get("partial_ids"),
       p.get("partial_scores"), p.get("sampled"), p.get("compact_ids"),
       p.get("compact_scores"), p.get("tree_sample_rows")});
  e.constant(s2, 8, geom);
  e.begin_stage("verify_equality");
  auto &eq = e.emit(
      "dflash_forward", "omlx_m5_coupled_verify_select_tree",
      {.width = 32U}, {.width = 32U},
      {p.get("sampled"), Ref{p.bound_tree_tokens, 0, p.bound_tree_tokens->size()},
       Ref{p.bound_tree_rows, 0, p.bound_tree_rows->size()},
       p.get("tree_meta_in"), p.get("licensed"),
       Ref{p.tree_accepted_path_buf, 0, 64ULL}, p.get("meta")});
  p.tree16_select_offset = e.dynamic(eq, 7, words({16U, p.vocab, 0U, 0U}));
  p.tree16_profile = e.finish(true);
}

bool TargetGpuVerifier::can_enqueue_tree_select(bool use_icb) const noexcept {
  const auto &p = *impl_;
  return use_icb && p.contract == SamplingContract::PositionCoupledV1 &&
         p.tree16_profile.icb.has_value();
}

TargetGpuTreeHandoffBuffers
TargetGpuVerifier::tree_handoff_buffers() const noexcept {
  const auto &p = *impl_;
  return TargetGpuTreeHandoffBuffers{
      .sample_rows = p.tree_sample_rows_buf,
      .tree_meta = p.tree_meta_in_buf,
      .accepted_path = p.tree_accepted_path_buf,
      .licensed = p.licensed_buf,
      .meta = p.meta_buf,
  };
}

TargetGpuPreparedSelect
TargetGpuVerifier::prepare_select_tree16(U32 max_emit, bool use_icb) {
  auto &p = *impl_;
  if (p.contract != SamplingContract::PositionCoupledV1 ||
      p.bound_tree_tokens == nullptr || p.bound_tree_rows == nullptr ||
      !p.tree16_profile.icb.has_value()) {
    throw std::logic_error("TargetGpuVerifier tree16 profile not bound");
  }
  const U32 eff_emit = std::clamp(max_emit, 1U, 16U);
  const std::array<U32, 4> sp{eff_emit, p.vocab, 0U, 0U};
  std::memcpy(p.tree16_profile.parameter_data.data() + p.tree16_select_offset,
              sp.data(), sizeof(sp));
  p.tree16_profile.parameters.write("step", p.tree16_profile.parameter_data);
  TargetGpuPreparedSelect prep;
  prep.width = 16U;
  prep.proposal_count = eff_emit - 1U;
  prep.use_icb = use_icb;
  prep.coupled = true;
  prep.icb = (use_icb && p.tree16_profile.icb) ? &(*p.tree16_profile.icb)
                                               : nullptr;
  return prep;
}

TargetGpuVerifyDecision TargetGpuVerifier::finish_prepared_select_tree16(
    TargetGpuPreparedSelect &&prep, bool already_executed,
    MetalSubmission batched_submission) {
  auto &p = *impl_;
  TargetGpuVerifyDecision result;
  if (already_executed) {
    result.submission = std::move(batched_submission);
  } else if (prep.icb) {
    result.submission = p.context.replay_icb(*prep.icb);
  } else {
    const std::array calls{
        MetalCommandInvocation{.plan = &p.tree16_profile.plan,
                               .bindings = p.tree16_profile.bindings,
                               .parameters = &p.tree16_profile.parameters}};
    result.submission = p.context.execute_batch(calls);
  }
  auto read_meta = [&] {
    auto raw = p.meta_buf->view(0, 16);
    result.host_read_bytes += 16;
    std::array<U32, 4> m{};
    std::memcpy(m.data(), raw.data(), 16);
    return m;
  };
  const auto meta = read_meta();
  if (meta[3] & 2U)
    throw std::runtime_error("nonfinite coupled target logits");
  const U32 eff_emit = std::clamp(prep.proposal_count + 1U, 1U, 16U);
  if ((meta[3] & 5U) != 0U) {
    result.compact_cpu_fallback = true;
    std::array<PositionSamplingRow, 16> srows{};
    {
      auto sr = p.tree_sample_rows_buf->view(0, 16ULL * sizeof(PositionSamplingRow));
      result.host_read_bytes += sr.size();
      std::memcpy(srows.data(), sr.data(), sr.size());
    }
    result.host_read_bytes += p.resolve_coupled_compact_rows(srows);

    std::array<U32, 4> tmeta{};
    {
      auto tm = p.tree_meta_in_buf->view(0, 16);
      result.host_read_bytes += tm.size();
      std::memcpy(tmeta.data(), tm.data(), 16);
    }
    const U32 tree_size = std::min(tmeta[0], 16U);
    std::array<U32, 16> ttoks{};
    std::array<SpecTreeRow, 16> trows{};
    {
      auto tk = p.bound_tree_tokens->view(0, 16ULL * 4ULL);
      auto tr = p.bound_tree_rows->view(0, 16ULL * sizeof(SpecTreeRow));
      result.host_read_bytes += tk.size() + tr.size();
      std::memcpy(ttoks.data(), tk.data(), 16ULL * 4ULL);
      std::memcpy(trows.data(), tr.data(), 16ULL * sizeof(SpecTreeRow));
    }
    std::array<std::array<U32, 2>, 16> sampled{};
    {
      auto sb = p.sampled_buf->view(0, 16ULL * 8ULL);
      result.host_read_bytes += sb.size();
      std::memcpy(sampled.data(), sb.data(), sb.size());
    }
    if (tree_size == 0U || sampled[0][1] != 0U)
      throw std::runtime_error("tree16 CPU fallback sampling failed");
    U32 cur = 0U;
    std::array<U32, 16> apath{};
    result.verification.licensed_outputs.push_back(std::int32_t(sampled[0][0]));
    result.accepted_path.push_back(0U);
    apath[0] = 0U;
    bool stopped_early = false;
    for (U32 step = 1U; step < eff_emit; ++step) {
      const U32 want_tok = sampled[cur][0];
      U32 match_row = 0U;
      bool found = false;
      bool has_child = false;
      for (U32 c = cur + 1U; c < tree_size; ++c) {
        if (U32(trows[c].parent) == cur) {
          has_child = true;
          if (ttoks[c] == want_tok) {
            match_row = c;
            found = true;
            break;
          }
        }
      }
      if (!found) {
        stopped_early = has_child;
        break;
      }
      if (sampled[match_row][1] != 0U)
        throw std::runtime_error("tree16 child CPU fallback sampling failed");
      const U32 plen = U32(result.accepted_path.size());
      apath[plen] = match_row;
      result.accepted_path.push_back(match_row);
      result.verification.licensed_outputs.push_back(
          std::int32_t(sampled[match_row][0]));
      ++result.verification.accepted_proposals;
      cur = match_row;
    }
    result.verification.used_correction = stopped_early;
    p.tree_accepted_path_buf->write(std::as_bytes(
        std::span(apath).first(result.accepted_path.size())));
    return result;
  }

  if (!meta[0] || meta[0] > eff_emit || meta[1] > prep.proposal_count || meta[3])
    throw std::runtime_error("tree16 verification metadata invalid");
  auto licensed = p.licensed_buf->view(0, U64(meta[0]) * 4);
  auto apath_view = p.tree_accepted_path_buf->view(0, U64(meta[0]) * 4);
  result.host_read_bytes += licensed.size() + apath_view.size();
  result.verification.licensed_outputs.resize(meta[0]);
  result.accepted_path.resize(meta[0]);
  std::memcpy(result.verification.licensed_outputs.data(), licensed.data(),
              licensed.size());
  std::memcpy(result.accepted_path.data(), apath_view.data(),
              apath_view.size());
  result.verification.accepted_proposals = meta[1];
  result.verification.used_correction = meta[2] != 0;
  return result;
}

void TargetGpuVerifier::bind_conc_microtree4_inputs(
    const MetalBuffer *slot_tree_meta, U32 slot_idx,
    MetalBuffer *accepted_path_slots) {
  auto &p = *impl_;
  if (p.contract != SamplingContract::PositionCoupledV1 ||
      !p.fast_64tg_topk || p.max_coupled_width < 4U ||
      slot_tree_meta == nullptr || accepted_path_slots == nullptr ||
      slot_idx >= 8U || slot_tree_meta->size() < 128ULL ||
      accepted_path_slots->size() < 128ULL) {
    throw std::invalid_argument("TargetGpuVerifier conc mt4 binding invalid");
  }
  if (p.bound_mt4_meta == slot_tree_meta &&
      p.bound_mt4_accepted_paths == accepted_path_slots &&
      p.mt4_slot_idx == slot_idx && p.mt4_profile.icb.has_value()) {
    return;
  }
  p.bound_mt4_meta = slot_tree_meta;
  p.bound_mt4_accepted_paths = accepted_path_slots;
  p.mt4_slot_idx = slot_idx;

  const U32 w = 4U;
  Encoder e(p.context, p.libraries, w,
            "target.verify.conc_mt4.v1.s" + std::to_string(slot_idx) + ".ls" +
                std::to_string(p.logits.size()) + ".v" +
                std::to_string(p.vocab));
  const Ref logits_ref{&p.logits, 0, p.logits.size()};
  const std::vector<std::byte> init_opts(U64(w) * sizeof(PositionSamplingRow));
  const auto geom = words({p.vocab, w, w, 0U});
  e.begin_stage("sample_logits");
  auto &s1 = e.emit("dflash_forward", "omlx_m5_coupled_verify_stage1",
                    {.width = 64U * 256U, .height = w}, {.width = 256U},
                    {logits_ref, p.get("parts"), p.get("partial_ids"),
                     p.get("partial_scores")});
  p.mt4_options_offset = e.dynamic(s1, 4, init_opts);
  e.constant(s1, 5, geom);
  auto &s2 = e.emit(
      "dflash_forward", "omlx_m5_coupled_verify_stage2",
      {.width = 256U, .height = w}, {.width = 256U},
      {logits_ref, p.get("parts"), p.get("partial_ids"),
       p.get("partial_scores"), p.get("sampled"), p.get("compact_ids"),
       p.get("compact_scores")});
  (void)e.dynamic(s2, 7, init_opts);
  e.constant(s2, 8, geom);
  e.begin_stage("verify_microtree4");
  const Ref apath_slice{p.bound_mt4_accepted_paths, U64(slot_idx) * 16ULL,
                        16ULL};
  auto &eq = e.emit(
      "dflash_forward", "omlx_m5_coupled_verify_select_microtree4",
      {.width = 32U}, {.width = 32U},
      {p.get("sampled"), p.get("proposal_tokens"), p.get("compact_ids"),
       p.get("compact_scores"), p.get("proposal_ids"), p.get("proposal_q"),
       p.get("licensed"), p.get("meta"),
       Ref{p.bound_mt4_meta, 0, p.bound_mt4_meta->size()}, apath_slice});
  (void)e.dynamic(eq, 10, init_opts);
  p.mt4_select_offset =
      e.dynamic(eq, 11, words({w, p.vocab, max_proposal_k, slot_idx}));
  p.mt4_profile = e.finish(true);
}

bool TargetGpuVerifier::can_enqueue_conc_microtree4(
    bool use_icb) const noexcept {
  const auto &p = *impl_;
  return use_icb && p.contract == SamplingContract::PositionCoupledV1 &&
         p.bound_mt4_meta != nullptr && p.mt4_profile.icb.has_value();
}

TargetGpuPreparedSelect TargetGpuVerifier::prepare_select_conc_microtree4(
    U32 width, const GpuSamplingOptions &sampling, U64 absolute_position,
    bool rejection, bool use_icb) {
  auto &p = *impl_;
  if (width != 4U || !p.mt4_profile.icb.has_value() ||
      p.contract != SamplingContract::PositionCoupledV1 ||
      sampling.contract != p.contract) {
    throw std::invalid_argument("conc microtree4 prepare invalid");
  }
  const bool use_rejection =
      rejection && p.fast_64tg_topk && sampling.temperature > 0.0F;
  TargetGpuPreparedSelect prep;
  prep.absolute_position = absolute_position;
  prep.width = 4U;
  prep.proposal_count = 3U;
  prep.use_icb = use_icb;
  prep.coupled = true;
  prep.conc_mt4 = true;
  prep.q4_write_slot = p.mt4_slot_idx;
  const SamplingCouplingKey ckey =
      make_target_coupling_key(sampling, p.contract);
  for (U32 r = 0; r < 4U; ++r) {
    prep.rows[r] = make_position_sampling_row(ckey, absolute_position + r + 1);
    p.validate_coupled_row(prep.rows[r]);
    prep.rows[r].reserved = use_rejection ? 1U : 0U;
  }
  std::memcpy(p.mt4_profile.parameter_data.data() + p.mt4_options_offset,
              prep.rows.data(), 4ULL * sizeof(PositionSamplingRow));
  const std::array<U32, 4> sp{4U, p.vocab, max_proposal_k, p.mt4_slot_idx};
  std::memcpy(p.mt4_profile.parameter_data.data() + p.mt4_select_offset,
              sp.data(), sizeof(sp));
  p.mt4_profile.parameters.write("step", p.mt4_profile.parameter_data);
  prep.icb = use_icb ? &(*p.mt4_profile.icb) : nullptr;
  return prep;
}

TargetGpuVerifyDecision TargetGpuVerifier::finish_prepared_select_conc_microtree4(
    TargetGpuPreparedSelect &&prep, bool already_executed,
    MetalSubmission batched_submission) {
  auto &p = *impl_;
  TargetGpuVerifyDecision result;
  if (already_executed) {
    result.submission = std::move(batched_submission);
  } else if (prep.icb) {
    result.submission = p.context.replay_icb(*prep.icb);
  } else {
    const std::array calls{
        MetalCommandInvocation{.plan = &p.mt4_profile.plan,
                               .bindings = p.mt4_profile.bindings,
                               .parameters = &p.mt4_profile.parameters}};
    result.submission = p.context.execute_batch(calls);
  }
  auto read_meta = [&] {
    auto raw = p.meta_buf->view(0, 16);
    result.host_read_bytes += 16;
    std::array<U32, 4> m{};
    std::memcpy(m.data(), raw.data(), 16);
    return m;
  };
  const auto meta = read_meta();
  if (meta[3] & 2U)
    throw std::runtime_error("nonfinite coupled target logits");
  if ((meta[3] & 5U) != 0U) {
    // Full-vocab compact fallback on rare high-entropy tail rows.
    result.compact_cpu_fallback = true;
    constexpr std::uint64_t kRejectPurpose = 0x52454a31554e4946ULL;
    const U32 slot_idx = prep.q4_write_slot & 7U;
    std::array<U32, 4> mt_meta{};
    {
      auto mv = p.bound_mt4_meta->view(U64(slot_idx) * 16ULL, 16ULL);
      result.host_read_bytes += mv.size();
      std::memcpy(mt_meta.data(), mv.data(), 16ULL);
    }
    const bool is_121 =
        (mt_meta[0] == 1U) && ((prep.rows[0].reserved & 1U) != 0U);
    std::array<U32, 3> ptoks{};
    std::array<U32, 3 * max_proposal_k> pids{};
    std::array<float, 3 * max_proposal_k> pqs{};
    {
      auto tv = p.proposal_tokens_buf->view(0, 12ULL);
      auto iv = p.proposal_ids_buf->view(0, 3ULL * max_proposal_k * 4ULL);
      auto qv = p.proposal_q_buf->view(0, 3ULL * max_proposal_k * 4ULL);
      result.host_read_bytes += tv.size() + iv.size() + qv.size();
      std::memcpy(ptoks.data(), tv.data(), tv.size());
      std::memcpy(pids.data(), iv.data(), iv.size());
      std::memcpy(pqs.data(), qv.data(), qv.size());
    }
    std::vector<U32> all_ids(p.vocab);
    std::vector<float> all_scores(p.vocab);
    auto compute_row = [&](U32 row, std::vector<float> &probs, U32 &ret_out) {
      auto rb = p.logits.view(U64(row) * p.vocab * 2ULL, U64(p.vocab) * 2ULL);
      result.host_read_bytes += rb.size();
      for (U32 t = 0; t < p.vocab; ++t) {
        std::uint16_t code = 0;
        std::memcpy(&code, rb.data() + U64(t) * 2ULL, 2);
        all_scores[t] = std::bit_cast<float>(U32(code) << 16U);
        if (!std::isfinite(all_scores[t]))
          throw std::runtime_error("nonfinite coupled target logits");
      }
      std::iota(all_ids.begin(), all_ids.end(), 0U);
      const auto &sr = prep.rows[row];
      if (sr.temperature <= 0.0F || sr.top_k == 1U) {
        auto best_it = std::max_element(all_ids.begin(), all_ids.end(),
                                        [&](U32 a, U32 b) {
                                          return all_scores[a] < all_scores[b] ||
                                                 (all_scores[a] == all_scores[b] && a > b);
                                        });
        probs.assign(1U, 1.0F);
        all_ids[0] = *best_it;
        ret_out = 1U;
        return;
      }
      const U32 count =
          sr.top_k == 0U ? p.vocab : std::min<U32>(sr.top_k, p.vocab);
      std::partial_sort(all_ids.begin(), all_ids.begin() + count, all_ids.end(),
                        [&](U32 a, U32 b) {
                          return all_scores[a] > all_scores[b] ||
                                 (all_scores[a] == all_scores[b] && a < b);
                        });
      const double max_s = double(all_scores[all_ids[0]]);
      std::vector<double> w(count, 0.0);
      double z0 = 0.0;
      for (U32 i = 0; i < count; ++i) {
        w[i] = std::exp((double(all_scores[all_ids[i]]) - max_s) /
                        double(sr.temperature));
        z0 += w[i];
      }
      U32 retained = count;
      if (sr.top_p < 1.0F && z0 > 0.0) {
        double cum = 0.0;
        for (U32 i = 0; i < count; ++i) {
          cum += w[i] / z0;
          if (cum >= double(sr.top_p)) {
            retained = i + 1U;
            break;
          }
        }
      }
      if (sr.min_p > 0.0F) {
        U32 keep = 1U;
        for (U32 i = 1U; i < retained; ++i) {
          if (w[i] >= double(sr.min_p))
            keep = i + 1U;
          else
            break;
        }
        retained = std::min(retained, keep);
      }
      double kept_z = 0.0;
      for (U32 i = 0; i < retained; ++i)
        kept_z += w[i];
      probs.resize(retained);
      for (U32 i = 0; i < retained; ++i)
        probs[i] = float(w[i] / kept_z);
      ret_out = retained;
    };
    auto sample_from = [&](const std::vector<float> &probs, U32 ret,
                           const PositionSamplingRow &sr, U32 salt) {
      const float u = position_sampling_uniform(sr.seed, sr.position, salt,
                                                kRejectPurpose);
      float cum = 0.0F;
      U32 tok = all_ids[ret - 1U];
      for (U32 i = 0; i < ret; ++i) {
        cum += probs[i];
        if (u < cum) {
          tok = all_ids[i];
          break;
        }
      }
      return tok;
    };
    auto write_apath = [&](const std::vector<U32> &ap) {
      std::array<U32, 4> buf{0U, 1U, 2U, 3U};
      for (std::size_t i = 0; i < ap.size() && i < 4U; ++i)
        buf[i] = ap[i];
      p.bound_mt4_accepted_paths->write(
          std::as_bytes(std::span(buf)), U64(slot_idx) * 16ULL);
      result.accepted_path = ap;
    };
    std::vector<float> probs;
    U32 ret = 0U;
    if (!is_121) {
      for (U32 r = 0; r < 3U; ++r) {
        compute_row(r, probs, ret);
        if ((prep.rows[0].reserved & 1U) == 0U) {
          const U32 tok = sample_from(probs, ret, prep.rows[r], 0xB0A05EEDU);
          result.verification.licensed_outputs.push_back(std::int32_t(tok));
          result.accepted_path.push_back(r);
          if (tok != ptoks[r]) {
            result.verification.used_correction = true;
            write_apath(result.accepted_path);
            return result;
          }
          ++result.verification.accepted_proposals;
          continue;
        }
        float q_x = 0.0F;
        for (U32 j = 0; j < max_proposal_k; ++j)
          if (pids[r * max_proposal_k + j] == ptoks[r])
            q_x += pqs[r * max_proposal_k + j];
        float p_x = 0.0F;
        for (U32 i = 0; i < ret; ++i)
          if (all_ids[i] == ptoks[r]) {
            p_x = probs[i];
            break;
          }
        const float u_acc = position_sampling_uniform(
            prep.rows[r].seed, prep.rows[r].position, 0xACCE9701U, kRejectPurpose);
        result.accepted_path.push_back(r);
        if (q_x > 0.0F ? (p_x >= q_x || u_acc * q_x < p_x) : (p_x >= 1.0F)) {
          result.verification.licensed_outputs.push_back(std::int32_t(ptoks[r]));
          ++result.verification.accepted_proposals;
          continue;
        }
        float sum_res = 0.0F;
        for (U32 i = 0; i < ret; ++i) {
          float q_i = 0.0F;
          for (U32 j = 0; j < max_proposal_k; ++j)
            if (pids[r * max_proposal_k + j] == all_ids[i])
              q_i += pqs[r * max_proposal_k + j];
          probs[i] = std::max(0.0F, probs[i] - q_i);
          sum_res += probs[i];
        }
        if (sum_res > 1e-12F)
          for (U32 i = 0; i < ret; ++i)
            probs[i] /= sum_res;
        const U32 corr = sample_from(probs, ret, prep.rows[r], 0xC022EC71U);
        result.verification.licensed_outputs.push_back(std::int32_t(corr));
        result.verification.used_correction = true;
        write_apath(result.accepted_path);
        return result;
      }
      compute_row(3U, probs, ret);
      result.accepted_path.push_back(3U);
      result.verification.licensed_outputs.push_back(
          std::int32_t(sample_from(probs, ret, prep.rows[3], 0xB0A05EEDU)));
      write_apath(result.accepted_path);
      return result;
    }

    // 1-2-1 lossless full-vocab fallback
    compute_row(0U, probs, ret);
    const U32 c0 = ptoks[0], c1 = ptoks[1], c00 = ptoks[2];
    float q0_tot = 0.0F, q0_c0_raw = 0.0F, left_1 = 0.0F, q0_c1_raw = 0.0F;
    for (U32 j = 0; j < max_proposal_k; ++j) {
      if (pids[j] < p.vocab) {
        q0_tot += pqs[j];
        if (pids[j] == c0)
          q0_c0_raw += pqs[j];
        else {
          left_1 += pqs[j];
          if (pids[j] == c1)
            q0_c1_raw += pqs[j];
        }
      }
    }
    const float inv_qt = q0_tot > 1e-12F ? 1.0F / q0_tot : 0.0F;
    const float q0_c0 = q0_c0_raw * inv_qt;
    float p0_c0 = 0.0F;
    for (U32 i = 0; i < ret; ++i)
      if (all_ids[i] == c0)
        p0_c0 += probs[i];
    const float u0 = position_sampling_uniform(
        prep.rows[0].seed, prep.rows[0].position, 0xACCE9701U, kRejectPurpose);
    if (q0_c0 > 0.0F ? (p0_c0 >= q0_c0 || u0 * q0_c0 < p0_c0)
                     : (p0_c0 >= 1.0F)) {
      result.verification.licensed_outputs.push_back(std::int32_t(c0));
      result.accepted_path = {0U, 1U};
      ++result.verification.accepted_proposals;
      compute_row(1U, probs, ret);
      float q_c00 = 0.0F;
      for (U32 j = 0; j < max_proposal_k; ++j)
        if (pids[max_proposal_k + j] == c00)
          q_c00 += pqs[max_proposal_k + j];
      float p_c00 = 0.0F;
      for (U32 i = 0; i < ret; ++i)
        if (all_ids[i] == c00)
          p_c00 += probs[i];
      const float u_c00 = position_sampling_uniform(
          prep.rows[1].seed, prep.rows[1].position, 0xACCE9701U, kRejectPurpose);
      if (q_c00 > 0.0F ? (p_c00 >= q_c00 || u_c00 * q_c00 < p_c00)
                       : (p_c00 >= 1.0F)) {
        result.verification.licensed_outputs.push_back(std::int32_t(c00));
        result.accepted_path.push_back(3U);
        ++result.verification.accepted_proposals;
        compute_row(3U, probs, ret);
        result.verification.licensed_outputs.push_back(
            std::int32_t(sample_from(probs, ret, prep.rows[3], 0xB0A05EEDU)));
      } else {
        float sum_r = 0.0F;
        for (U32 i = 0; i < ret; ++i) {
          float q_i = 0.0F;
          for (U32 j = 0; j < max_proposal_k; ++j)
            if (pids[max_proposal_k + j] == all_ids[i])
              q_i += pqs[max_proposal_k + j];
          probs[i] = std::max(0.0F, probs[i] - q_i);
          sum_r += probs[i];
        }
        if (sum_r > 1e-12F)
          for (U32 i = 0; i < ret; ++i)
            probs[i] /= sum_r;
        result.verification.licensed_outputs.push_back(
            std::int32_t(sample_from(probs, ret, prep.rows[1], 0xC022EC71U)));
        result.verification.used_correction = true;
      }
      write_apath(result.accepted_path);
      return result;
    }
    // Rejected c0 -> residual #1
    float sum_p1 = 0.0F;
    for (U32 i = 0; i < ret; ++i) {
      float q_i = 0.0F;
      for (U32 j = 0; j < max_proposal_k; ++j)
        if (pids[j] == all_ids[i])
          q_i += pqs[j] * inv_qt;
      probs[i] = std::max(0.0F, probs[i] - q_i);
      sum_p1 += probs[i];
    }
    if (sum_p1 > 1e-12F)
      for (U32 i = 0; i < ret; ++i)
        probs[i] /= sum_p1;
    else
      for (U32 i = 0; i < ret; ++i)
        probs[i] = (i == 0U) ? 1.0F : 0.0F;
    const float inv_l1 = left_1 > 1e-12F ? 1.0F / left_1 : 0.0F;
    const float q1_c1 = (c1 != c0) ? (q0_c1_raw * inv_l1) : 0.0F;
    float p1_c1 = 0.0F;
    for (U32 i = 0; i < ret; ++i)
      if (all_ids[i] == c1)
        p1_c1 += probs[i];
    const float u1 = position_sampling_uniform(
        prep.rows[0].seed, prep.rows[0].position, 0xACCE9702U, kRejectPurpose);
    if (left_1 > 1e-12F && q1_c1 > 0.0F &&
        (p1_c1 >= q1_c1 || u1 * q1_c1 < p1_c1)) {
      result.verification.licensed_outputs.push_back(std::int32_t(c1));
      ++result.verification.accepted_proposals;
      result.verification.used_correction = true;
      compute_row(2U, probs, ret);
      auto bopt = prep.rows[2];
      bopt.position = prep.rows[1].position;
      result.verification.licensed_outputs.push_back(
          std::int32_t(sample_from(probs, ret, bopt, 0xB0A05EEDU)));
      write_apath({0U, 2U});
      return result;
    }
    float sum_p2 = 0.0F;
    for (U32 i = 0; i < ret; ++i) {
      float q_i = 0.0F;
      if (left_1 > 1e-12F && all_ids[i] != c0) {
        for (U32 j = 0; j < max_proposal_k; ++j)
          if (pids[j] == all_ids[i])
            q_i += pqs[j] * inv_l1;
      }
      probs[i] = std::max(0.0F, probs[i] - q_i);
      sum_p2 += probs[i];
    }
    if (sum_p2 > 1e-12F)
      for (U32 i = 0; i < ret; ++i)
        probs[i] /= sum_p2;
    result.verification.licensed_outputs.push_back(
        std::int32_t(sample_from(probs, ret, prep.rows[0], 0xC022EC71U)));
    result.verification.used_correction = true;
    write_apath({0U});
    return result;
  }

  if (!meta[0] || meta[0] > 4U || meta[1] > 3U || meta[3])
    throw std::runtime_error("conc microtree4 verification metadata invalid");
  const U32 slot_idx = prep.q4_write_slot & 7U;
  auto licensed = p.licensed_buf->view(0, U64(meta[0]) * 4ULL);
  auto apath_view =
      p.bound_mt4_accepted_paths->view(U64(slot_idx) * 16ULL, U64(meta[0]) * 4ULL);
  result.host_read_bytes += licensed.size() + apath_view.size();
  result.verification.licensed_outputs.resize(meta[0]);
  result.accepted_path.resize(meta[0]);
  std::memcpy(result.verification.licensed_outputs.data(), licensed.data(),
              licensed.size());
  std::memcpy(result.accepted_path.data(), apath_view.data(),
              apath_view.size());
  result.verification.accepted_proposals = meta[1];
  result.verification.used_correction = meta[2] != 0;
  return result;
}

namespace {
constexpr std::array<U32, 5> kQ4TreeWidths = {4U, 6U, 8U, 12U, 16U};
U32 q4_width_bucket(U32 width) noexcept {
  if (width <= 4U)
    return 0U;
  if (width <= 6U)
    return 1U;
  if (width <= 8U)
    return 2U;
  if (width <= 12U)
    return 3U;
  return 4U;
}
} // namespace

void TargetGpuVerifier::bind_q4_tree_inputs(const MetalBuffer *tree_tokens,
                                            const MetalBuffer *tree_rows,
                                            const MetalBuffer *tree_obs,
                                            const MetalBuffer *tree_cand_ids,
                                            const MetalBuffer *tree_cand_q,
                                            MetalBuffer *accepted_path_slots) {
  auto &p = *impl_;
  if (p.contract != SamplingContract::PositionCoupledV1 ||
      !p.fast_64tg_topk || p.max_coupled_width < 16U ||
      tree_tokens == nullptr || tree_rows == nullptr || tree_obs == nullptr ||
      tree_cand_ids == nullptr || tree_cand_q == nullptr) {
    throw std::invalid_argument("TargetGpuVerifier Q4 tree binding unsupported");
  }
  if (accepted_path_slots != nullptr) {
    if (accepted_path_slots->size() < 128ULL) {
      throw std::invalid_argument(
          "TargetGpuVerifier Q4 tree accepted_path_slots requires >= 128 bytes");
    }
    p.tree_accepted_path_buf = accepted_path_slots;
  }
  p.bound_tree_tokens = tree_tokens;
  p.bound_tree_rows = tree_rows;
  p.bound_q4_tree_obs = tree_obs;
  p.bound_q4_cand_ids = tree_cand_ids;
  p.bound_q4_cand_q = tree_cand_q;

  const Ref logits_ref{&p.logits, 0, p.logits.size()};
  for (U32 idx = 0U; idx < 5U; ++idx) {
    const U32 w = kQ4TreeWidths[idx];
    Encoder e(p.context, p.libraries, w,
              "target.verify.q4tree.v1.w" + std::to_string(w) + ".ls" +
                  std::to_string(p.logits.size()) + ".v" +
                  std::to_string(p.vocab));
    const auto geom = words({p.vocab, w, 16U, 0U});
    e.begin_stage("sample_logits");
    auto &s1 = e.emit(
        "dflash_forward", "omlx_m5_coupled_verify_stage1_dev",
        {.width = 64U * 256U, .height = w}, {.width = 256U},
        {logits_ref, p.get("parts"), p.get("partial_ids"),
         p.get("partial_scores"), p.get("tree_sample_rows")});
    e.constant(s1, 5, geom);
    auto &s2 = e.emit(
        "dflash_forward", "omlx_m5_coupled_verify_stage2_dev",
        {.width = 256U, .height = w}, {.width = 256U},
        {logits_ref, p.get("parts"), p.get("partial_ids"),
         p.get("partial_scores"), p.get("sampled"), p.get("compact_ids"),
         p.get("compact_scores"), p.get("tree_sample_rows")});
    e.constant(s2, 8, geom);
    e.begin_stage("verify_option_a");
    auto &sel = e.emit(
        "dflash_forward", "omlx_m5_q4_verify_select_tree_option_a",
        {.width = 32U}, {.width = 32U},
        {p.get("sampled"), p.get("compact_ids"), p.get("compact_scores"),
         Ref{p.bound_tree_tokens, 0, p.bound_tree_tokens->size()},
         Ref{p.bound_tree_rows, 0, p.bound_tree_rows->size()},
         Ref{p.bound_q4_tree_obs, 0, p.bound_q4_tree_obs->size()},
         Ref{p.bound_q4_cand_ids, 0, p.bound_q4_cand_ids->size()},
         Ref{p.bound_q4_cand_q, 0, p.bound_q4_cand_q->size()},
         p.get("tree_meta_in"), p.get("tree_sample_rows"), p.get("licensed"),
         Ref{p.tree_accepted_path_buf, 0, p.tree_accepted_path_buf->size()},
         p.get("meta")});
    p.q4_tree_select_offsets[idx] = e.dynamic(sel, 13, words({w, 0U, 0U, 0U}));
    p.q4_tree_profiles[idx] = e.finish(true);
  }
}

bool TargetGpuVerifier::can_enqueue_q4_tree_select(bool use_icb) const noexcept {
  const auto &p = *impl_;
  if (!use_icb || p.contract != SamplingContract::PositionCoupledV1 ||
      p.bound_q4_tree_obs == nullptr) {
    return false;
  }
  for (const auto &prof : p.q4_tree_profiles) {
    if (!prof.icb.has_value())
      return false;
  }
  return true;
}

TargetGpuPreparedSelect TargetGpuVerifier::prepare_select_tree_q4(
    U32 width, U32 max_emit, U32 write_slot, bool use_icb) {
  auto &p = *impl_;
  if (p.contract != SamplingContract::PositionCoupledV1 ||
      p.bound_q4_tree_obs == nullptr) {
    throw std::logic_error("TargetGpuVerifier Q4 tree profiles not bound");
  }
  const U32 bidx = q4_width_bucket(width);
  auto &prof = p.q4_tree_profiles[bidx];
  if (!prof.icb.has_value()) {
    throw std::logic_error("TargetGpuVerifier Q4 tree ICB profile unavailable");
  }
  const U32 eff_emit = std::clamp(max_emit, 1U, kQ4TreeWidths[bidx]);
  const U32 slot = write_slot & 1U;
  const std::array<U32, 4> tp{eff_emit, slot * 16U, 0U, 0U};
  std::memcpy(prof.parameter_data.data() + p.q4_tree_select_offsets[bidx],
              tp.data(), sizeof(tp));
  prof.parameters.write("step", prof.parameter_data);
  TargetGpuPreparedSelect prep;
  prep.width = kQ4TreeWidths[bidx];
  prep.proposal_count = eff_emit - 1U;
  prep.use_icb = use_icb;
  prep.coupled = true;
  prep.q4_write_slot = slot;
  prep.icb = use_icb ? &(*prof.icb) : nullptr;
  return prep;
}

TargetGpuVerifyDecision TargetGpuVerifier::finish_prepared_select_tree_q4(
    TargetGpuPreparedSelect &&prep, bool already_executed,
    MetalSubmission batched_submission) {
  auto &p = *impl_;
  const U32 bidx = q4_width_bucket(prep.width);
  auto &prof = p.q4_tree_profiles[bidx];
  TargetGpuVerifyDecision result;
  if (already_executed) {
    result.submission = std::move(batched_submission);
  } else if (prep.icb) {
    result.submission = p.context.replay_icb(*prep.icb);
  } else {
    const std::array calls{
        MetalCommandInvocation{.plan = &prof.plan,
                               .bindings = prof.bindings,
                               .parameters = &prof.parameters}};
    result.submission = p.context.execute_batch(calls);
  }
  auto read_meta = [&] {
    auto raw = p.meta_buf->view(0, 16);
    result.host_read_bytes += 16;
    std::array<U32, 4> m{};
    std::memcpy(m.data(), raw.data(), 16);
    return m;
  };
  const auto meta = read_meta();
  if (meta[3] & 2U)
    throw std::runtime_error("nonfinite coupled target logits");
  const U32 eff_emit = std::clamp(prep.proposal_count + 1U, 1U, prep.width);
  const U32 slot = prep.q4_write_slot & 1U;
  const U64 apath_byte_off = U64(slot) * 16ULL * 4ULL;

  if ((meta[3] & 5U) != 0U) {
    result.compact_cpu_fallback = true;
    constexpr std::uint64_t kRejectPurpose = 0x52454a31554e4946ULL;
    std::array<PositionSamplingRow, 16> srows{};
    {
      auto sr = p.tree_sample_rows_buf->view(0, 16ULL * sizeof(PositionSamplingRow));
      result.host_read_bytes += sr.size();
      std::memcpy(srows.data(), sr.data(), sr.size());
    }
    std::array<U32, 4> tmeta{};
    {
      auto tm = p.tree_meta_in_buf->view(0, 16);
      result.host_read_bytes += tm.size();
      std::memcpy(tmeta.data(), tm.data(), 16);
    }
    const U32 tree_size = std::min(tmeta[0], 16U);
    const bool is_greedy = (tmeta[3] != 0U);
    std::array<U32, 16> ttoks{};
    std::array<SpecTreeRow, 16> trows{};
    std::array<Qwen4TreeNodeObs, 16> tobs{};
    std::array<U32, 320> cids{};
    std::array<float, 320> cq{};
    {
      auto tk = p.bound_tree_tokens->view(0, 64ULL);
      auto tr = p.bound_tree_rows->view(0, 16ULL * sizeof(SpecTreeRow));
      auto to = p.bound_q4_tree_obs->view(0, 16ULL * sizeof(Qwen4TreeNodeObs));
      auto ci = p.bound_q4_cand_ids->view(0, 320ULL * 4ULL);
      auto cqv = p.bound_q4_cand_q->view(0, 320ULL * 4ULL);
      result.host_read_bytes +=
          tk.size() + tr.size() + to.size() + ci.size() + cqv.size();
      std::memcpy(ttoks.data(), tk.data(), 64ULL);
      std::memcpy(trows.data(), tr.data(), tr.size());
      std::memcpy(tobs.data(), to.data(), to.size());
      std::memcpy(cids.data(), ci.data(), ci.size());
      std::memcpy(cq.data(), cqv.data(), cqv.size());
    }
    std::vector<U32> all_ids(p.vocab);
    std::vector<float> all_scores(p.vocab);
    auto compute_full_dist = [&](U32 row, std::vector<float> &p_prob,
                                 U32 &retained_out) {
      auto rb = p.logits.view(U64(row) * p.vocab * 2ULL, U64(p.vocab) * 2ULL);
      result.host_read_bytes += rb.size();
      for (U32 t = 0; t < p.vocab; ++t) {
        std::uint16_t code = 0;
        std::memcpy(&code, rb.data() + U64(t) * 2ULL, 2);
        all_scores[t] = std::bit_cast<float>(U32(code) << 16U);
        if (!std::isfinite(all_scores[t]))
          throw std::runtime_error("nonfinite coupled target logits");
      }
      std::iota(all_ids.begin(), all_ids.end(), 0U);
      if (is_greedy || srows[row].temperature <= 0.0F || srows[row].top_k == 1U) {
        auto best_it = std::max_element(all_ids.begin(), all_ids.end(),
                                        [&](U32 a, U32 b) {
                                          return all_scores[a] < all_scores[b] ||
                                                 (all_scores[a] == all_scores[b] && a > b);
                                        });
        p_prob.assign(1U, 1.0F);
        all_ids[0] = *best_it;
        retained_out = 1U;
        return;
      }
      const U32 count = srows[row].top_k == 0U
                            ? p.vocab
                            : std::min<U32>(srows[row].top_k, p.vocab);
      std::partial_sort(all_ids.begin(), all_ids.begin() + count, all_ids.end(),
                        [&](U32 a, U32 b) {
                          return all_scores[a] > all_scores[b] ||
                                 (all_scores[a] == all_scores[b] && a < b);
                        });
      const double max_s = double(all_scores[all_ids[0]]);
      std::vector<double> w(count, 0.0);
      double z0 = 0.0;
      for (U32 i = 0; i < count; ++i) {
        w[i] = std::exp((double(all_scores[all_ids[i]]) - max_s) /
                        double(srows[row].temperature));
        z0 += w[i];
      }
      U32 retained = count;
      if (srows[row].top_p < 1.0F && z0 > 0.0) {
        double cum = 0.0;
        for (U32 i = 0; i < count; ++i) {
          cum += w[i] / z0;
          if (cum >= double(srows[row].top_p)) {
            retained = i + 1U;
            break;
          }
        }
      }
      if (srows[row].min_p > 0.0F) {
        U32 keep = 1U;
        for (U32 i = 1U; i < retained; ++i) {
          if (w[i] >= double(srows[row].min_p))
            keep = i + 1U;
          else
            break;
        }
        retained = std::min(retained, keep);
      }
      double kept_z = 0.0;
      for (U32 i = 0; i < retained; ++i)
        kept_z += w[i];
      p_prob.resize(retained);
      for (U32 i = 0; i < retained; ++i)
        p_prob[i] = (kept_z > 0.0) ? float(w[i] / kept_z) : 0.0F;
      retained_out = retained;
    };

    if (tree_size == 0U)
      throw std::runtime_error("q4 tree CPU fallback: empty tree");
    std::array<U32, 16> apath{};
    apath[0] = 0U;
    result.accepted_path.push_back(0U);
    U32 cur = 0U;
    std::vector<float> p_prob;
    while (result.accepted_path.size() <= eff_emit) {
      U32 retained = 0U;
      compute_full_dist(cur, p_prob, retained);
      if (is_greedy) {
        const U32 want_tok = all_ids[0];
        result.verification.licensed_outputs.push_back(std::int32_t(want_tok));
        if (result.accepted_path.size() >= eff_emit)
          break;
        U32 match_row = 0U;
        bool found = false;
        bool has_child = false;
        for (U32 c = cur + 1U; c < tree_size; ++c) {
          if (U32(trows[c].parent) == cur &&
              (tobs[c].pos_and_flags & 0x80000000U) != 0U) {
            has_child = true;
            if (ttoks[c] == want_tok) {
              match_row = c;
              found = true;
              break;
            }
          }
        }
        if (!found) {
          result.verification.used_correction = has_child;
          break;
        }
        const U32 plen = U32(result.accepted_path.size());
        apath[plen] = match_row;
        result.accepted_path.push_back(match_row);
        ++result.verification.accepted_proposals;
        cur = match_row;
        continue;
      }

      U32 used_mask = 0U;
      bool had_child = false;
      bool accepted_child = false;
      if (result.accepted_path.size() < eff_emit) {
        for (U32 child = cur + 1U; child < tree_size; ++child) {
          if (U32(trows[child].parent) == cur &&
              (tobs[child].pos_and_flags & 0x80000000U) != 0U) {
            had_child = true;
            break;
          }
        }
        for (U32 want_ord = 0U; want_ord < 4U && !accepted_child; ++want_ord) {
          for (U32 child = cur + 1U; child < tree_size; ++child) {
            const U32 pflags = tobs[child].pos_and_flags;
            if (U32(trows[child].parent) != cur ||
                (pflags & 0x80000000U) == 0U)
              continue;
            const U32 cand_idx = (pflags >> 16U) & 0x1FU;
            const U32 draw_ord = (pflags >> 21U) & 0x7U;
            if (cand_idx >= 20U || draw_ord != want_ord)
              continue;
            const U32 tok = ttoks[child];
            float left_k = 0.0F;
            for (U32 j = 0U; j < 20U; ++j) {
              if ((used_mask & (1U << j)) == 0U)
                left_k += cq[cur * 20U + j];
            }
            float p_match = 0.0F;
            for (U32 i = 0U; i < retained; ++i) {
              if (all_ids[i] == tok)
                p_match += p_prob[i];
            }
            const float q_tok =
                (left_k > 1e-12F) ? (cq[cur * 20U + cand_idx] / left_k) : 0.0F;
            const float alpha =
                (q_tok > 1e-12F) ? std::min(1.0F, p_match / q_tok) : 0.0F;
            const float u_k = position_sampling_uniform(
                srows[cur].seed, srows[cur].position, (cur << 8U) | child,
                kRejectPurpose);
            if (u_k < alpha) {
              const U32 plen = U32(result.accepted_path.size());
              result.verification.licensed_outputs.push_back(std::int32_t(tok));
              apath[plen] = child;
              result.accepted_path.push_back(child);
              ++result.verification.accepted_proposals;
              cur = child;
              accepted_child = true;
              break;
            }
            if (left_k > 1e-12F) {
              const float inv_left = 1.0F / left_k;
              double z_rem = 0.0;
              for (U32 i = 0U; i < retained; ++i) {
                const U32 tid_i = all_ids[i];
                float q_x = 0.0F;
                for (U32 j = 0U; j < 20U; ++j) {
                  if ((used_mask & (1U << j)) == 0U &&
                      cids[cur * 20U + j] == tid_i) {
                    q_x += cq[cur * 20U + j] * inv_left;
                  }
                }
                p_prob[i] = std::max(0.0F, p_prob[i] - q_x);
                z_rem += p_prob[i];
              }
              if (z_rem > 1e-12) {
                const float inv_z = float(1.0 / z_rem);
                for (U32 i = 0U; i < retained; ++i)
                  p_prob[i] *= inv_z;
              } else {
                std::fill(p_prob.begin(), p_prob.end(), 0.0F);
                p_prob[0] = 1.0F;
              }
            }
            used_mask |= (1U << cand_idx);
          }
        }
      }
      if (!accepted_child) {
        const float u_bon = position_sampling_uniform(
            srows[cur].seed, srows[cur].position, 0xB0A05EEDU, kRejectPurpose);
        float cum = 0.0F;
        U32 bonus = all_ids[retained - 1U];
        for (U32 i = 0U; i < retained; ++i) {
          cum += p_prob[i];
          if (u_bon < cum) {
            bonus = all_ids[i];
            break;
          }
        }
        result.verification.licensed_outputs.push_back(std::int32_t(bonus));
        U32 match_chain = 0xFFFFFFFFU;
        if (result.accepted_path.size() < eff_emit) {
          for (U32 c = cur + 1U; c < tree_size; ++c) {
            const U32 cflags = tobs[c].pos_and_flags;
            if (U32(trows[c].parent) == cur &&
                (cflags & 0x80000000U) != 0U &&
                ((cflags >> 16U) & 0x1FU) >= 20U &&
                ttoks[c] == bonus) {
              match_chain = c;
              break;
            }
          }
        }
        if (match_chain != 0xFFFFFFFFU) {
          const U32 plen = U32(result.accepted_path.size());
          apath[plen] = match_chain;
          result.accepted_path.push_back(match_chain);
          ++result.verification.accepted_proposals;
          cur = match_chain;
          continue;
        }
        result.verification.used_correction = had_child;
        break;
      }
    }
    p.tree_accepted_path_buf->write(
        std::as_bytes(std::span(apath).first(result.accepted_path.size())),
        apath_byte_off);
    return result;
  }

  if (!meta[0] || meta[0] > eff_emit || meta[1] > prep.proposal_count || meta[3])
    throw std::runtime_error("q4 tree verification metadata invalid");
  auto licensed = p.licensed_buf->view(0, U64(meta[0]) * 4);
  auto apath_view = p.tree_accepted_path_buf->view(apath_byte_off, U64(meta[0]) * 4);
  result.host_read_bytes += licensed.size() + apath_view.size();
  result.verification.licensed_outputs.resize(meta[0]);
  result.accepted_path.resize(meta[0]);
  std::memcpy(result.verification.licensed_outputs.data(), licensed.data(),
              licensed.size());
  std::memcpy(result.accepted_path.data(), apath_view.data(),
              apath_view.size());
  result.verification.accepted_proposals = meta[1];
  result.verification.used_correction = meta[2] != 0;
  return result;
}

TargetGpuPreparedSelect TargetGpuVerifier::prepare_select_gpu_proposals(
    U32 width, const GpuSamplingOptions &sampling, U64 absolute_position,
    bool rejection, bool use_icb) {
  auto &p = *impl_;
  if (p.contract != SamplingContract::PositionCoupledV1 ||
      sampling.contract != p.contract)
    throw std::invalid_argument("target verification contract mismatch");
  if (width < 1U || width > p.max_coupled_width ||
      absolute_position > UINT64_MAX - width)
    throw std::invalid_argument("position verify width/position overflow");
  const bool use_rejection =
      rejection && p.fast_64tg_topk && sampling.temperature > 0.0F &&
      width > 1U;
  TargetGpuPreparedSelect prep;
  prep.absolute_position = absolute_position;
  prep.width = width;
  prep.proposal_count = width - 1U;
  prep.use_icb = use_icb;
  prep.coupled = true;
  const SamplingCouplingKey ckey =
      make_target_coupling_key(sampling, p.contract);
  for (U32 r = 0; r < width; ++r) {
    prep.rows[r] = make_position_sampling_row(ckey, absolute_position + r + 1);
    p.validate_coupled_row(prep.rows[r]);
    prep.rows[r].reserved = use_rejection ? 1U : 0U;
  }
  auto &cp = p.coupled_profiles[width - 1];
  std::memcpy(cp.profile.parameter_data.data() + cp.options_offset,
              prep.rows.data(), U64(width) * sizeof(PositionSamplingRow));
  cp.profile.parameters.write("step", cp.profile.parameter_data);
  prep.icb = (use_icb && cp.profile.icb) ? &(*cp.profile.icb) : nullptr;
  return prep;
}

TargetGpuPendingSelect
TargetGpuVerifier::enqueue_select(std::span<const SelectorStep> proposals,
                                  const GpuSamplingOptions &sampling,
                                  U64 absolute_position, bool use_icb) {
  auto &p = *impl_;
  if (!can_enqueue_select(use_icb) ||
      (p.fast_64tg_topk && sampling.temperature > 0.0F &&
       sampling.top_k == 0U && !proposals.empty() &&
       !proposals.front().probabilities.empty())) {
    TargetGpuPendingSelect out;
    out.sync_result = select(proposals, sampling, absolute_position, use_icb);
    return out;
  }
  const U32 width = U32(proposals.size()) + 1;
  if (sampling.contract != p.contract)
    throw std::invalid_argument("target verification contract mismatch");
  if (width > p.max_coupled_width || absolute_position > UINT64_MAX - width)
    throw std::invalid_argument("position verify width/position overflow");
  TargetGpuPendingSelect out;
  out.width = width;
  out.proposal_count = U32(proposals.size());
  out.use_icb = use_icb;
  (void)p.prepare_coupled_proposals(
      proposals, sampling, absolute_position, width,
      std::span<PositionSamplingRow>(out.rows).first(width));
  auto &cp = p.coupled_profiles[width - 1];
  std::memcpy(cp.profile.parameter_data.data() + cp.options_offset,
              out.rows.data(), U64(width) * sizeof(PositionSamplingRow));
  cp.profile.parameters.write("step", cp.profile.parameter_data);
  out.pending = p.context.replay_icb_async(*cp.profile.icb);
  out.async_icb = true;
  return out;
}

TargetGpuVerifyDecision
TargetGpuVerifier::finish_select(TargetGpuPendingSelect &&pending) {
  if (!pending.async_icb) {
    return std::move(pending.sync_result);
  }
  auto &p = *impl_;
  auto sub = p.context.wait_submission(std::move(pending.pending));
  return p.finish_coupled_submission(
      std::span<const PositionSamplingRow>(pending.rows).first(pending.width),
      pending.width, pending.proposal_count, pending.use_icb, std::move(sub));
}

TargetGpuPreparedSelect
TargetGpuVerifier::prepare_select(std::span<const SelectorStep> proposals,
                                  const GpuSamplingOptions &sampling,
                                  U64 absolute_position, bool use_icb) {
  auto &p = *impl_;
  const U32 width = U32(proposals.size()) + 1;
  if (sampling.contract != p.contract)
    throw std::invalid_argument("target verification contract mismatch");
  TargetGpuPreparedSelect prep;
  prep.absolute_position = absolute_position;
  prep.width = width;
  prep.proposal_count = U32(proposals.size());
  prep.use_icb = use_icb;
  if (p.contract == SamplingContract::PositionCoupledV1) {
    if (width > p.max_coupled_width || absolute_position > UINT64_MAX - width)
      throw std::invalid_argument("position verify width/position overflow");
    prep.coupled = true;
    const bool rejection = p.prepare_coupled_proposals(
        proposals, sampling, absolute_position, width,
        std::span<PositionSamplingRow>(prep.rows).first(width));
    if (rejection && sampling.top_k == 0U) {
      prep.legacy_proposals.assign(proposals.begin(), proposals.end());
      prep.legacy_sampling = sampling;
    }
    auto &cp = p.coupled_profiles[width - 1];
    std::memcpy(cp.profile.parameter_data.data() + cp.options_offset,
                prep.rows.data(), U64(width) * sizeof(PositionSamplingRow));
    cp.profile.parameters.write("step", cp.profile.parameter_data);
    prep.icb = (use_icb && cp.profile.icb) ? &(*cp.profile.icb) : nullptr;
    return prep;
  }
  if (width > max_legacy_width || absolute_position > UINT32_MAX ||
      !std::isfinite(sampling.temperature) || sampling.temperature < 0 ||
      !std::isfinite(sampling.top_p) || sampling.top_p < 0 ||
      sampling.top_p > 1 || !std::isfinite(sampling.min_p) ||
      sampling.min_p < 0 || sampling.min_p > 1 ||
      sampling.top_k > kMaxGpuTopK)
    throw std::invalid_argument("target GPU verification request invalid");
  const U32 topk =
      sampling.temperature > 0
          ? std::min<U32>(sampling.top_k == 0U ? max_topk : sampling.top_k,
                          std::min<U32>(max_topk, p.vocab))
          : 1U;
  const U32 proposal_k =
      proposals.empty() ? 0 : U32(proposals.front().candidate_ids.size());
  if (proposal_k > max_proposal_k || (!proposals.empty() && !proposal_k))
    throw std::invalid_argument("target GPU proposal width invalid");
  std::array<U32, 7> proposed{};
  std::array<U32, 7 * max_proposal_k> ids{};
  std::array<float, 7 * max_proposal_k> q{};
  for (U32 row = 0; row < proposals.size(); ++row) {
    const auto &step = proposals[row];
    if (step.token < 0 || U32(step.token) >= p.vocab ||
        step.candidate_ids.size() != proposal_k ||
        step.probabilities.size() != proposal_k)
      throw std::invalid_argument("target GPU proposal geometry mismatch");
    proposed[row] = U32(step.token);
    for (U32 index = 0; index < proposal_k; ++index) {
      if (step.candidate_ids[index] < 0 ||
          U32(step.candidate_ids[index]) >= p.vocab ||
          !std::isfinite(step.probabilities[index]) ||
          step.probabilities[index] < 0)
        throw std::invalid_argument("target GPU proposal candidate invalid");
      ids[row * max_proposal_k + index] = U32(step.candidate_ids[index]);
      q[row * max_proposal_k + index] = step.probabilities[index];
    }
  }
  const auto upload = [&](std::string_view name, auto &values) {
    const auto ref = p.get(name);
    const_cast<MetalBuffer *>(ref.buffer)
        ->write(std::as_bytes(std::span(values)), ref.offset);
  };
  upload("proposal_tokens", proposed);
  upload("proposal_ids", ids);
  upload("proposal_q", q);
  VerifyParams params{.vocab = p.vocab,
                      .topk = topk,
                      .blocks = U32((U64(p.vocab) + chunk - 1) / chunk),
                      .groups =
                          U32((U64(p.vocab) + chunk * 32 - 1) / (chunk * 32)),
                      .width = width,
                      .proposal_k = proposal_k,
                      .position = U32(absolute_position),
                      .temperature = sampling.temperature,
                      .top_p = sampling.top_p};
  for (U32 row = 0; row < proposals.size(); ++row) {
    params.accept_uniform[row] = float(speculative_uniform(
        sampling.seed, absolute_position + row, 0xACCE9701ULL));
    params.correction_uniform[row] = float(speculative_uniform(
        sampling.seed, absolute_position + row, 0xC022EC71ULL));
  }
  params.bonus_uniform = float(speculative_uniform(
      sampling.seed, absolute_position + proposals.size(), 0xB0A05EEDULL));
  params.min_p = sampling.min_p;
  auto &profile = p.profile;
  std::memcpy(profile.parameter_data.data() + profile.sampling_offset, &params,
              sizeof(params));
  profile.parameters.write("step", profile.parameter_data);
  prep.legacy_proposals.assign(proposals.begin(), proposals.end());
  prep.legacy_sampling = sampling;
  prep.legacy_topk = topk;
  prep.icb = (use_icb && profile.icb) ? &(*profile.icb) : nullptr;
  return prep;
}

TargetGpuVerifyDecision
TargetGpuVerifier::finish_prepared_select(
    TargetGpuPreparedSelect &&prep, bool already_executed,
    MetalSubmission batched_submission,
    std::span<const SelectorStep> fallback_proposals,
    const GpuSamplingOptions *fallback_sampling) {
  auto &p = *impl_;
  const U32 width = prep.width;
  if (prep.coupled) {
    MetalSubmission sub;
    if (already_executed) {
      sub = std::move(batched_submission);
    } else if (prep.icb) {
      sub = p.context.replay_icb(*prep.icb);
    } else {
      auto &cp = p.coupled_profiles[width - 1];
      const std::array calls{
          MetalCommandInvocation{.plan = &cp.profile.plan,
                                 .bindings = cp.profile.bindings,
                                 .parameters = &cp.profile.parameters}};
      sub = p.context.execute_batch(calls);
    }
    const auto fb_props =
        prep.legacy_proposals.empty()
            ? fallback_proposals
            : std::span<const SelectorStep>(prep.legacy_proposals);
    const auto *fb_samp =
        prep.legacy_proposals.empty() ? fallback_sampling : &prep.legacy_sampling;
    return p.finish_coupled_submission(
        std::span<const PositionSamplingRow>(prep.rows).first(width), width,
        prep.proposal_count, prep.use_icb, std::move(sub), fb_props, fb_samp);
  }
  TargetGpuVerifyDecision result;
  if (already_executed) {
    result.submission = std::move(batched_submission);
  } else if (prep.icb) {
    result.submission = p.context.replay_icb(*prep.icb);
  } else {
    auto &profile = p.profile;
    const std::array calls = {
        MetalCommandInvocation{.plan = &profile.plan,
                               .bindings = profile.bindings,
                               .parameters = &profile.parameters}};
    result.submission = p.context.execute_batch(calls);
  }
  const auto status = p.get("meta").buffer->read(0, 16);
  result.host_read_bytes += status.size();
  std::array<U32, 4> meta;
  std::memcpy(meta.data(), status.data(), status.size());
  if (!meta[0] || meta[0] > width || meta[1] > prep.proposal_count ||
      meta[2] > 1 || meta[3] > 1)
    throw std::runtime_error("target GPU verification metadata invalid");
  if (meta[3]) {
    result.compact_cpu_fallback = true;
    const auto top_ids =
        p.get("ids").buffer->read(0, U64(width) * max_topk * 4);
    const auto top_scores =
        p.get("scores").buffer->read(0, U64(width) * max_topk * 4);
    result.host_read_bytes += top_ids.size() + top_scores.size();
    std::vector<TargetDistribution> distributions;
    distributions.reserve(width);
    for (U32 row = 0; row < width; ++row) {
      std::array<U32, max_topk> row_ids;
      std::array<float, max_topk> row_scores;
      const auto offset = U64(row) * max_topk * 4;
      std::memcpy(row_ids.data(), top_ids.data() + offset,
                  prep.legacy_topk * 4);
      std::memcpy(row_scores.data(), top_scores.data() + offset,
                  prep.legacy_topk * 4);
      auto dist = target_distribution_from_topk(
          std::span(row_ids).first(prep.legacy_topk),
          std::span(row_scores).first(prep.legacy_topk), p.vocab,
          prep.legacy_sampling.temperature, prep.legacy_sampling.top_p);
      if (prep.legacy_sampling.temperature > 0.0F &&
          prep.legacy_sampling.min_p > 0.0F) {
        const double s0 = double(row_scores[0]);
        for (U32 i = 1U; i < prep.legacy_topk; ++i) {
          if (row_ids[i] < p.vocab &&
              (!std::isfinite(row_scores[i]) ||
               std::exp((double(row_scores[i]) - s0) /
                        double(prep.legacy_sampling.temperature)) <
                   double(prep.legacy_sampling.min_p))) {
            dist.probabilities[row_ids[i]] = 0.0F;
          }
        }
      }
      distributions.push_back(std::move(dist));
    }
    result.verification = verify_speculative(
        prep.legacy_proposals, distributions, prep.legacy_sampling.temperature,
        prep.legacy_sampling.seed, prep.absolute_position);
  } else {
    const auto data = p.get("licensed").buffer->read(0, U64(meta[0]) * 4);
    result.host_read_bytes += data.size();
    result.verification.licensed_outputs.resize(meta[0]);
    std::memcpy(result.verification.licensed_outputs.data(), data.data(),
                data.size());
    result.verification.accepted_proposals = meta[1];
    result.verification.used_correction = meta[2] != 0;
    for (auto token : result.verification.licensed_outputs)
      if (token < 0 || U32(token) >= p.vocab)
        throw std::runtime_error("target GPU licensed token invalid");
  }
  return result;
}

TargetGpuVerifyDecision
TargetGpuVerifier::select(std::span<const SelectorStep> proposals,
                          const GpuSamplingOptions &sampling,
                          U64 absolute_position, bool use_icb) {
  auto prep = prepare_select(proposals, sampling, absolute_position, use_icb);
  return finish_prepared_select(std::move(prep), false);
}

} // namespace omlx::m5
