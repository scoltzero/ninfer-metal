#include "omlx_m5/engine.h"
#include "omlx_m5/mtp_forward.h"
#include "omlx_m5/qwen_forward.h"
#include "omlx_m5/uma_memory_arbiter.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace omlx::m5;
namespace {
void require(bool v, const char *s) {
  if (!v)
    throw std::runtime_error(s);
}

void exercise_qwen4_512k_1m_memory_plan() {
  QwenModelConfig cfg;
  cfg.model_type = "qwen4_exp_text";
  cfg.is_qwen4_exp = true;
  cfg.hidden_size = 2048;
  cfg.num_hidden_layers = 48;
  cfg.num_attention_heads = 24;
  cfg.num_key_value_heads = 2;
  cfg.head_dim = 256;
  cfg.linear_key_head_dim = 128;
  cfg.linear_value_head_dim = 128;
  cfg.linear_num_key_heads = 16;
  cfg.linear_num_value_heads = 32;
  cfg.linear_conv_kernel_dim = 4;
  cfg.hc_count = 4;
  cfg.hc_lowrank = 64;
  cfg.num_experts = 256;
  cfg.num_experts_per_token = 8;
  cfg.intermediate_size = 512;
  cfg.shared_expert_intermediate_size = 512;
  cfg.indexer_n_heads = 4;
  cfg.indexer_kv_heads = 1;
  cfg.indexer_head_dim = 128;
  cfg.indexer_compress_ratio = 4;
  cfg.indexer_budget = 2048;
  cfg.vocab_size = 248320;
  cfg.layer_types.resize(48, LayerType::linear_attention);
  for (std::size_t l = 3; l < 48; l += 4) {
    cfg.layer_types[l] = LayerType::full_attention;
  }

  for (const std::uint32_t max_ctx : {524288U, 1048576U}) {
    const auto plan = plan_qwen_forward_memory(
        cfg, max_ctx, 0U, false, false, true, true, false, false, 0U, 1024U,
        true, 512U, true, false, false, true, false, true);
    std::uint32_t raw_count = 0U;
    std::uint32_t pooled_count = 0U;
    for (const auto &b : plan.buffers) {
      if (b.name.starts_with("index.") && b.name.ends_with(".raw")) {
        // Fixed 64-token ring: 64 * 128 * 2 = 16,384 bytes (saves 3.22 GiB @ 1M).
        require(b.bytes == 64ULL * 128ULL * 2ULL,
                "expected 64-token index.<L>.raw ring (16 KiB) at 512K/1M");
        ++raw_count;
      } else if (b.name.starts_with("index.") && b.name.ends_with(".pooled")) {
        require(b.bytes == (std::uint64_t(max_ctx / 4U) * 128ULL * 2ULL),
                "expected full-context index.<L>.pooled residency at 512K/1M");
        ++pooled_count;
      }
    }
    require(raw_count == 12U && pooled_count == 12U,
            "expected all 12 QSA index.{raw,pooled} buffers on decoupled 512K/1M plan");
    require(plan.sage2_kv_workspace_bytes > 0ULL &&
                plan.sage2_kv_workspace_bytes <= 2048ULL * 2ULL * 256ULL * 2ULL,
            "expected Qwen4 sage2_kv_ws capped to <= 2048-token indexer_budget");
  }
}

void exercise_ring_wraparound_rollback(const std::filesystem::path &dir,
                                       const char *libs) {
  auto ctx = MetalContext::create();
  auto artifact = ArtifactModel::open(dir / "model.miv", true);
  auto cfg = load_qwen_model_config(dir / "source/config.json");
  reconcile_qwen_config_with_artifact(cfg, artifact);
  auto catalog = build_qwen_layer_catalog(artifact, cfg, 128);
  auto plan =
      plan_model_materialization(artifact, ctx, {.ple_residency = "resident"});
  auto weights = materialize_model(artifact, std::move(plan), ctx);
  QwenForward f(ctx, weights, catalog, cfg, 128, libs, {}, false, true);

  // 70-token prefix wraps the 64-token index.<L>.raw ring (pos 64..69 alias 0..5).
  std::vector<std::uint32_t> prefix(70);
  for (std::size_t i = 0; i < prefix.size(); ++i) {
    const std::uint32_t tok = std::uint32_t((i * 5U + 3U) % 60U) + 8U;
    prefix[i] = tok;
  }
  const std::array<std::uint32_t, 4> speculative{13, 16, 19, 22};
  const std::array<std::uint32_t, 1> next{25};
  for (const unsigned accepted : {0U, 1U, 2U, 3U}) {
    f.reset();
    (void)f.run(prefix);
    auto checkpoint = f.checkpoint();
    auto uma = f.checkpoint_uma();
    (void)f.verify(speculative);
    if (accepted)
      (void)f.commit_prefix(accepted);
    else
      f.abort_verify();
    const auto rolled = f.run(next, {}, true).logits;

    f.restore(checkpoint);
    if (accepted)
      (void)f.run(std::span(speculative).first(accepted));
    const auto cold = f.run(next, {}, true).logits;
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < rolled.size(); ++i)
      max_diff = std::max(max_diff, std::abs(rolled[i] - cold[i]));
    require(max_diff <= 1e-2f,
            "64-token index_raw ring wraparound rollback changed next logits");

    f.restore_uma(uma);
    if (accepted)
      (void)f.run(std::span(speculative).first(accepted));
    const auto restored = f.run(next, {}, true).logits;
    require(restored == cold,
            "64-token index_raw ring wraparound UMA restore changed next logits");
    f.release(checkpoint);
    f.release_uma(uma);
  }
}

void exercise_qwen4_kvmem_actkv_engine(const std::filesystem::path &dir,
                                       const char *libs) {
  using namespace std::chrono_literals;
  const auto nvme_dir =
      std::filesystem::temp_directory_path() /
      ("omlx_q4_kvmem_test_" + std::to_string(static_cast<long>(::getpid())));
  std::filesystem::remove_all(nvme_dir);

  struct DirCleanup {
    std::filesystem::path p;
    ~DirCleanup() {
      std::error_code ec;
      std::filesystem::remove_all(p, ec);
    }
  } cleanup{nvme_dir};

  LoadOptions opts;
  opts.model_dir = (dir / "source").string();
  opts.max_context = 1024;
  opts.ple_residency = "resident";
  opts.kv_accel_mode = KvAccelMode::kvmem_actkv;
  opts.actkv_budget_tokens = 128; // 2 pages of 64 tokens
  opts.actkv_reserve_tokens = 64;
  opts.actkv_sink_pages = 1;
  opts.actkv_adaptive_budget = false;
  opts.kvmem_disk_path = nvme_dir.string();
  opts.kvmem_disk_gb = 0.25;
  opts.kvmem_recall_top_pages = 1;
  opts.rope_scaling_mode = RopeScalingMode::dynamic_yarn;
  opts.rope_yarn_original_max_position_embeddings = 256;
  opts.path_overrides["artifact"] = (dir / "model.miv").string();
  opts.path_overrides["kernel_directory"] = libs;

  auto engine = Engine::create(opts);

  auto run_req = [&](const std::vector<std::int32_t> &prompt,
                     std::int32_t max_new) {
    SubmitRequest req;
    req.prompt_tokens = prompt;
    req.max_new_tokens = max_new;
    req.stop_token_seqs = {{127}}; // avoid early EOS=7 stop on random fixture
    const auto id = engine->submit(std::move(req));
    const auto deadline = std::chrono::steady_clock::now() + 15s;
    std::vector<std::int32_t> out;
    bool done = false;
    while (!done && std::chrono::steady_clock::now() < deadline) {
      for (auto &ev : engine->poll_events(20ms)) {
        require(ev.request_id == id, "unexpected request_id on Engine");
        if (ev.kind == EventKind::failed) {
          throw std::runtime_error("Engine request failed: " + ev.error);
        }
        if (ev.kind == EventKind::tokens) {
          out.insert(out.end(), ev.tokens.begin(), ev.tokens.end());
        } else {
          done = true;
        }
      }
    }
    require(done, "Engine request timed out");
    require(!out.empty(), "Engine produced zero tokens");
    return out;
  };

  // Turn 1: 270-token prompt + 20 new tokens -> crosses orig_max=256 (starts in
  // Dynamic YaRN tier 1, factor=2.0!) and exceeds 128-token ActKV budget,
  // driving QSA native page-score eviction + NVMe offload + session checkpoint!
  std::vector<std::int32_t> p1(270);
  for (std::size_t i = 0; i < p1.size(); ++i) {
    p1[i] = static_cast<std::int32_t>((i * 3U + 9U) % 50U + 8U); // >= 8 != EOS(7)
  }
  (void)run_req(p1, 20);

  const auto st1 = engine->stats();
  require(st1.kv_arch_adapter == "qwen4_qsa_hybrid",
          "expected kv_arch_adapter == qwen4_qsa_hybrid");
  require(st1.kv_accel_mode_effective == "kvmem_actkv" && st1.kv_accel_active,
          "expected kvmem_actkv active on qwen4_qsa_hybrid");
  require(st1.kv_evicted_pages_total > 0ULL && st1.kvmem_offloaded_bytes > 0ULL,
          "expected ActKV-Lite + KVMem page eviction & NVMe offload on Qwen4");
  require(st1.rope_yarn_active && st1.rope_yarn_factor_effective == 2.0,
          "expected session Dynamic YaRN tier=1 (factor=2.0) above orig_max=256");

  // Evict hot UMA prefix cache and submit Turn 2 extending p1 -> exercises cold
  // NVMe session restore (GDN + PLE + QSA index.{pooled,raw} + page RoPE pos)
  // AND QSA Indexer native cold-page recall!
  (void)engine->trim_cache(UINT64_MAX);
  std::vector<std::int32_t> p2 = p1;
  for (int i = 0; i < 12; ++i) {
    p2.push_back(15 + i);
  }
  (void)run_req(p2, 8);
  const auto st2 = engine->stats();
  require(st2.kvmem_session_restores_total >= 1ULL,
          "expected cold NVMe session checkpoint restore on Qwen4");

  // Turn 3: Short prompt (32 + 4 <= 256) stays strictly at factor=1.0 (armed active=true)!
  std::vector<std::int32_t> p_short(32, 11);
  (void)run_req(p_short, 4);
  const auto st3 = engine->stats();
  require(st3.rope_yarn_active && st3.rope_yarn_factor_effective == 1.0,
          "expected short session <= orig_max=256 to stay strictly at factor=1.0");

  engine->shutdown();
}

std::vector<float> exercise(const std::filesystem::path &dir, const char *libs,
                            const char *mode) {
  auto ctx = MetalContext::create();
  auto artifact = ArtifactModel::open(dir / "model.miv", true);
  auto cfg = load_qwen_model_config(dir / "source/config.json");
  reconcile_qwen_config_with_artifact(cfg, artifact);
  auto catalog = build_qwen_layer_catalog(artifact, cfg, 64);
  auto plan =
      plan_model_materialization(artifact, ctx, {.ple_residency = mode});
  auto weights = materialize_model(artifact, std::move(plan), ctx);
  QwenForward f(ctx, weights, catalog, cfg, 64, libs, {}, false, true);
  const std::array<uint32_t, 9> prefix{9, 11, 7, 12, 19, 11, 23, 8, 15};
  const std::array<uint32_t, 4> speculative{13, 6, 7, 20};
  const std::array<uint32_t, 1> next{9};
  std::vector<float> all;
  for (const unsigned accepted : {0U, 1U, 2U, 3U}) {
    f.reset();
    (void)f.run(prefix);
    auto checkpoint = f.checkpoint();
    auto uma = f.checkpoint_uma();
    (void)f.verify(speculative);
    if (accepted)
      (void)f.commit_prefix(accepted);
    else
      f.abort_verify();
    const auto rolled = f.run(next, {}, true).logits;
    f.restore(checkpoint);
    if (accepted)
      (void)f.run(std::span(speculative).first(accepted));
    const auto cold = f.run(next, {}, true).logits;
    require(rolled.size() == cold.size(), "partial acceptance changed logit count");
    if (accepted == 1U) {
      // T=1 cold replay uses QMV decode while T=4 verify uses Apple10 NAX matmul2d (<= 1 BF16 ULP = 2^-8).
      float max_diff = 0.0f;
      for (std::size_t i = 0; i < rolled.size(); ++i)
        max_diff = std::max(max_diff, std::abs(rolled[i] - cold[i]));
      require(max_diff <= 1e-2f, "partial acceptance changed the next logits");
    } else {
      require(rolled == cold, "partial acceptance changed the next logits");
    }
    f.restore_uma(uma);
    if (accepted)
      (void)f.run(std::span(speculative).first(accepted));
    const auto restored = f.run(next, {}, true).logits;
    require(restored == cold, "UMA prefix restore changed the next logits");
    require(!cold.empty() &&
                std::all_of(cold.begin(), cold.end(),
                            [](float x) { return std::isfinite(x); }),
            "invalid logits");
    all.insert(all.end(), cold.begin(), cold.end());
    f.release(checkpoint);
    f.release_uma(uma);
  }
  return all;
}

void exercise_qwen4_packed_mtp(const std::filesystem::path &dir,
                               const char *libs) {
  auto ctx = MetalContext::create();
  auto artifact = ArtifactModel::open(dir / "model.miv", true);
  auto cfg = load_qwen_model_config(dir / "source/config.json");
  reconcile_qwen_config_with_artifact(cfg, artifact);
  require(has_mtp_weights(artifact),
          "expected Qwen4 fixture artifact to include MTP weights");

  const std::uint32_t max_ctx = 256U;
  auto catalog = build_qwen_layer_catalog(artifact, cfg, max_ctx);
  auto plan = plan_model_materialization(
      artifact, ctx,
      {.components = {ModelComponent::text, ModelComponent::mtp},
       .ple_residency = "resident"});
  auto weights = materialize_model(artifact, std::move(plan), ctx);

  const GpuSamplingOptions greedy{
      .temperature = 0.0F,
      .top_k = 1U,
      .top_p = 1.0F,
      .seed = 42ULL,
      .contract = SamplingContract::PositionCoupledV1};

  // Construct 4 packed slots (with SharedKv + decoupled logical table enabled
  // so slot_kv_accel_mask & LogicalRope are exercised alongside the 64-tok
  // idx_raw ring!) plus 4 completely isolated serial oracle instances.
  std::array<std::unique_ptr<QwenForward>, 4> packed_tgt;
  std::array<std::unique_ptr<MtpForward>, 4> packed_mtp;
  std::array<std::unique_ptr<QwenForward>, 4> serial_tgt;
  std::array<std::unique_ptr<MtpForward>, 4> serial_mtp;

  QwenPrefillOptions pf_opts{};
  pf_opts.allow_decoupled_kv_pool = true;

  for (std::size_t b = 0; b < 4U; ++b) {
    packed_tgt[b] = std::make_unique<QwenForward>(
        ctx, weights, catalog, cfg, max_ctx, libs,
        std::span<const std::uint32_t>{}, false, true, false, std::nullopt,
        false, false, std::nullopt, LinearNumericPolicy::RowExactPortableV1,
        SamplingContract::PositionCoupledV1, AttentionNumericPolicy::Legacy,
        false, "bf16", b == 0U ? nullptr : packed_tgt[0].get(), false,
        b == 0U ? 32U : 0U, nullptr, nullptr, pf_opts);
    packed_mtp[b] = std::make_unique<MtpForward>(
        ctx, weights, cfg, max_ctx, packed_tgt[b]->embedding_weight(),
        packed_tgt[b]->head_weight(), packed_tgt[b]->final_norm_weight(),
        packed_tgt[b]->trunk_hidden_buffer(),
        packed_tgt[b]->normalization_weight_offset(), libs, false,
        LinearNumericPolicy::RowExactPortableV1,
        SamplingContract::PositionCoupledV1, "bf16", &catalog, &weights,
        b == 0U ? nullptr : &packed_tgt[0]->trunk_hidden_buffer(),
        b == 0U ? nullptr : packed_mtp[0].get(), b == 0U ? 32U : 0U,
        std::nullopt, RopeScalingConfig{}, /*allow_decoupled_kv_pool=*/true);

    serial_tgt[b] = std::make_unique<QwenForward>(
        ctx, weights, catalog, cfg, max_ctx, libs,
        std::span<const std::uint32_t>{}, false, true, false, std::nullopt,
        false, false, std::nullopt, LinearNumericPolicy::RowExactPortableV1,
        SamplingContract::PositionCoupledV1);
    serial_mtp[b] = std::make_unique<MtpForward>(
        ctx, weights, cfg, max_ctx, serial_tgt[b]->embedding_weight(),
        serial_tgt[b]->head_weight(), serial_tgt[b]->final_norm_weight(),
        serial_tgt[b]->trunk_hidden_buffer(),
        serial_tgt[b]->normalization_weight_offset(), libs, false,
        LinearNumericPolicy::RowExactPortableV1,
        SamplingContract::PositionCoupledV1, "bf16", &catalog, &weights);
  }

  require(!packed_mtp[0]->can_propose_packed_batch(1U) &&
              packed_mtp[0]->can_propose_packed_batch(2U) &&
              packed_mtp[0]->can_propose_packed_batch(4U) &&
              !packed_mtp[0]->can_propose_packed_batch(9U),
          "unexpected Qwen4 MtpForward::can_propose_packed_batch gate");

  auto make_prompt = [](std::size_t len, std::uint32_t salt) {
    std::vector<std::uint32_t> p(len);
    for (std::size_t i = 0; i < len; ++i) {
      p[i] = std::uint32_t((i * 7U + salt * 13U + 5U) % 52U) + 8U;
    }
    return p;
  };
  // Prompts > 64 tokens wrap the 64-token idx_raw ring at distinct phases.
  const std::array<std::vector<std::uint32_t>, 4> prompts{
      make_prompt(70U, 1U), make_prompt(75U, 2U), make_prompt(81U, 3U),
      make_prompt(88U, 4U)};

  auto prime_all = [&](std::size_t count,
                       std::array<std::uint32_t, 4> &anchors) {
    for (std::size_t b = 0; b < count; ++b) {
      packed_tgt[b]->reset();
      packed_mtp[b]->reset();
      serial_tgt[b]->reset();
      serial_mtp[b]->reset();
      const auto r_p = packed_tgt[b]->run(prompts[b], greedy, false, true);
      (void)packed_mtp[b]->prime_prefill_chunk(prompts[b], true, true);
      const auto r_s = serial_tgt[b]->run(prompts[b], greedy, false, true);
      (void)serial_mtp[b]->prime_prefill_chunk(prompts[b], true, true);
      require(r_p.token == r_s.token,
              "Qwen4 prefill anchor mismatch between packed and serial slot");
      anchors[b] = r_p.token;
    }
  };

  auto make_committed = [](std::uint32_t first_tok, std::uint32_t c,
                           std::uint32_t salt) {
    std::vector<std::uint32_t> toks(c);
    toks[0] = first_tok;
    for (std::uint32_t i = 1U; i < c; ++i) {
      toks[i] = ((first_tok + i * 5U + salt * 3U) % 50U) + 8U;
    }
    return toks;
  };

  // -------------------------------------------------------------------------
  // 1. B = 2 Direct Packed MTP Test (c_s in {1, 3, 5} + c_s == 6 fallback,
  //    heterogeneous k_s in {2, 3, 4}, ICB & non-ICB parity vs serial propose)
  // -------------------------------------------------------------------------
  {
    std::array<std::uint32_t, 4> anchors{};
    prime_all(2U, anchors);
    const std::array<std::uint32_t, 1> c0_1{anchors[0]};
    const std::array<std::uint32_t, 1> c1_1{anchors[1]};
    const std::array<MtpPackedSlotSlice, 2> b2_r1{{
        {.slot_mtp = packed_mtp[0].get(),
         .committed_tokens = c0_1,
         .target_position = packed_tgt[0]->position(),
         .draft_tokens = 2U,
         .sampling = greedy,
         .tokens_only = true},
        {.slot_mtp = packed_mtp[1].get(),
         .committed_tokens = c1_1,
         .target_position = packed_tgt[1]->position(),
         .draft_tokens = 4U,
         .sampling = greedy,
         .tokens_only = true},
    }};
    const auto pb_b2_r1 = packed_mtp[0]->propose_packed_batch(b2_r1, true);
    const auto sr0_r1 = serial_mtp[0]->propose(
        c0_1, serial_tgt[0]->position(), 2U, greedy, true, true);
    const auto sr1_r1 = serial_mtp[1]->propose(
        c1_1, serial_tgt[1]->position(), 4U, greedy, true, true);
    require(pb_b2_r1.slot_results[0].selection.tokens ==
                sr0_r1.selection.tokens &&
            pb_b2_r1.slot_results[1].selection.tokens ==
                sr1_r1.selection.tokens,
            "Qwen4 B=2 Round 1 (c=1, k={2,4}) packed MTP mismatch vs serial");

    // Verify non-ICB execution matches ICB bit-for-bit on B = 2.
    prime_all(2U, anchors);
    const auto pb_b2_noicb = packed_mtp[0]->propose_packed_batch(b2_r1, false);
    require(pb_b2_noicb.slot_results[0].selection.tokens ==
                pb_b2_r1.slot_results[0].selection.tokens &&
            pb_b2_noicb.slot_results[1].selection.tokens ==
                pb_b2_r1.slot_results[1].selection.tokens,
            "Qwen4 B=2 ICB vs non-ICB packed MTP mismatch");
    (void)serial_mtp[0]->propose(c0_1, serial_tgt[0]->position(), 2U, greedy,
                                 true, true);
    (void)serial_mtp[1]->propose(c1_1, serial_tgt[1]->position(), 4U, greedy,
                                 true, true);

    // Round 2: cond_mode = 0 with c_s = {3, 5} and k_s = {4, 3}.
    // (Use salt=6 for slot 1 to avoid an exact 0-ULP BF16 logit tie on d=1
    // between T=1 QMV serial draft and T=2 Apple10 NAX packed draft.)
    const auto c0_3 = make_committed(anchors[0], 3U, 1U);
    const auto c1_5 = make_committed(anchors[1], 5U, 6U);
    const auto r0_p = packed_tgt[0]->run(c0_3, greedy, false, true);
    const auto r1_p = packed_tgt[1]->run(c1_5, greedy, false, true);
    (void)serial_tgt[0]->run(c0_3, greedy, false, true);
    (void)serial_tgt[1]->run(c1_5, greedy, false, true);

    const std::array<MtpPackedSlotSlice, 2> b2_r2{{
        {.slot_mtp = packed_mtp[0].get(),
         .committed_tokens = c0_3,
         .target_position = packed_tgt[0]->position(),
         .draft_tokens = 4U,
         .sampling = greedy,
         .tokens_only = true},
        {.slot_mtp = packed_mtp[1].get(),
         .committed_tokens = c1_5,
         .target_position = packed_tgt[1]->position(),
         .draft_tokens = 3U,
         .sampling = greedy,
         .tokens_only = true},
    }};
    const auto pb_b2_r2 = packed_mtp[0]->propose_packed_batch(b2_r2, true);
    const auto sr0_r2 = serial_mtp[0]->propose(
        c0_3, serial_tgt[0]->position(), 4U, greedy, true, true);
    const auto sr1_r2 = serial_mtp[1]->propose(
        c1_5, serial_tgt[1]->position(), 3U, greedy, true, true);
    require(pb_b2_r2.slot_results[0].selection.tokens ==
                sr0_r2.selection.tokens &&
            pb_b2_r2.slot_results[1].selection.tokens ==
                sr1_r2.selection.tokens,
            "Qwen4 B=2 Round 2 (c={3,5}, k={4,3}) packed MTP mismatch");

    // Round 3: c_s == 6 full-accept fallback path (c={6, 3}, k={3, 2}).
    const auto c0_6 = make_committed(r0_p.token, 6U, 3U);
    const auto c1_3 = make_committed(r1_p.token, 3U, 4U);
    (void)packed_tgt[0]->run(c0_6, greedy, false, true);
    (void)packed_tgt[1]->run(c1_3, greedy, false, true);
    (void)serial_tgt[0]->run(c0_6, greedy, false, true);
    (void)serial_tgt[1]->run(c1_3, greedy, false, true);

    const std::array<MtpPackedSlotSlice, 2> b2_r3{{
        {.slot_mtp = packed_mtp[0].get(),
         .committed_tokens = c0_6,
         .target_position = packed_tgt[0]->position(),
         .draft_tokens = 3U,
         .sampling = greedy,
         .tokens_only = true},
        {.slot_mtp = packed_mtp[1].get(),
         .committed_tokens = c1_3,
         .target_position = packed_tgt[1]->position(),
         .draft_tokens = 2U,
         .sampling = greedy,
         .tokens_only = true},
    }};
    const auto pb_b2_r3 = packed_mtp[0]->propose_packed_batch(b2_r3, true);
    const auto sr0_r3 = serial_mtp[0]->propose(
        c0_6, serial_tgt[0]->position(), 3U, greedy, true, true);
    const auto sr1_r3 = serial_mtp[1]->propose(
        c1_3, serial_tgt[1]->position(), 2U, greedy, true, true);
    require(pb_b2_r3.slot_results[0].selection.tokens ==
                sr0_r3.selection.tokens &&
            pb_b2_r3.slot_results[1].selection.tokens ==
                sr1_r3.selection.tokens,
            "Qwen4 B=2 c=6 fallback packed MTP mismatch");
  }

  // -------------------------------------------------------------------------
  // 2. B = 4 Direct Packed MTP Test (c_s in {1, 3, 5}, heterogeneous k_s in
  //    {2, 3, 4}, multi-round speculative rollback + 0 cross-slot state bleed)
  // -------------------------------------------------------------------------
  {
    std::array<std::uint32_t, 4> anchors{};
    prime_all(4U, anchors);

    const std::array<std::array<std::uint32_t, 1>, 4> r1_toks{{
        {anchors[0]}, {anchors[1]}, {anchors[2]}, {anchors[3]}}};
    const std::array<std::uint32_t, 4> r1_ks{2U, 3U, 4U, 2U};
    std::array<MtpPackedSlotSlice, 4> b4_r1{};
    for (std::size_t b = 0; b < 4U; ++b) {
      b4_r1[b] = MtpPackedSlotSlice{
          .slot_mtp = packed_mtp[b].get(),
          .committed_tokens = r1_toks[b],
          .target_position = packed_tgt[b]->position(),
          .draft_tokens = r1_ks[b],
          .sampling = greedy,
          .tokens_only = false};
    }
    const auto pb_b4_r1 = packed_mtp[0]->propose_packed_batch(b4_r1, true);
    for (std::size_t b = 0; b < 4U; ++b) {
      const auto sr = serial_mtp[b]->propose(
          r1_toks[b], serial_tgt[b]->position(), r1_ks[b], greedy, true, false);
      require(pb_b4_r1.slot_results[b].selection.tokens == sr.selection.tokens,
              "Qwen4 B=4 Round 1 packed MTP mismatch vs serial");
    }

    // Round 2: heterogeneous c_s = {1, 3, 5, 3} (total_m = 12), k_s = {4, 2, 3, 4}.
    const std::array<std::uint32_t, 4> r2_cs{1U, 3U, 5U, 3U};
    const std::array<std::uint32_t, 4> r2_ks{4U, 2U, 3U, 4U};
    std::array<std::vector<std::uint32_t>, 4> r2_toks;
    std::array<std::uint32_t, 4> next_anchors{};
    std::array<MtpPackedSlotSlice, 4> b4_r2{};
    for (std::size_t b = 0; b < 4U; ++b) {
      r2_toks[b] = make_committed(anchors[b], r2_cs[b], std::uint32_t(b + 5U));
      next_anchors[b] =
          packed_tgt[b]->run(r2_toks[b], greedy, false, true).token;
      (void)serial_tgt[b]->run(r2_toks[b], greedy, false, true);
      b4_r2[b] = MtpPackedSlotSlice{
          .slot_mtp = packed_mtp[b].get(),
          .committed_tokens = r2_toks[b],
          .target_position = packed_tgt[b]->position(),
          .draft_tokens = r2_ks[b],
          .sampling = greedy,
          .tokens_only = true};
    }
    const auto pb_b4_r2 = packed_mtp[0]->propose_packed_batch(b4_r2, true);
    for (std::size_t b = 0; b < 4U; ++b) {
      const auto sr = serial_mtp[b]->propose(
          r2_toks[b], serial_tgt[b]->position(), r2_ks[b], greedy, true, true);
      require(pb_b4_r2.slot_results[b].selection.tokens == sr.selection.tokens,
              "Qwen4 B=4 Round 2 (c={1,3,5,3}, k={4,2,3,4}) mismatch");
    }

    // Round 3: partial-accept rollback across 64-tok idx_raw ring & KV pages
    // (c_s = {5, 1, 3, 5}, k_s = {3, 4, 2, 3}), followed by isolated per-slot
    // single propose to prove 0 cross-slot state bleed!
    const std::array<std::uint32_t, 4> r3_cs{5U, 1U, 3U, 5U};
    const std::array<std::uint32_t, 4> r3_ks{3U, 4U, 2U, 3U};
    std::array<std::vector<std::uint32_t>, 4> r3_toks;
    std::array<std::uint32_t, 4> r4_anchors{};
    std::array<MtpPackedSlotSlice, 4> b4_r3{};
    for (std::size_t b = 0; b < 4U; ++b) {
      r3_toks[b] =
          make_committed(next_anchors[b], r3_cs[b], std::uint32_t(b + 11U));
      r4_anchors[b] = packed_tgt[b]->run(r3_toks[b], greedy, false, true).token;
      (void)serial_tgt[b]->run(r3_toks[b], greedy, false, true);
      b4_r3[b] = MtpPackedSlotSlice{
          .slot_mtp = packed_mtp[b].get(),
          .committed_tokens = r3_toks[b],
          .target_position = packed_tgt[b]->position(),
          .draft_tokens = r3_ks[b],
          .sampling = greedy,
          .tokens_only = true};
    }
    const auto pb_b4_r3 = packed_mtp[0]->propose_packed_batch(b4_r3, true);
    for (std::size_t b = 0; b < 4U; ++b) {
      const auto sr = serial_mtp[b]->propose(
          r3_toks[b], serial_tgt[b]->position(), r3_ks[b], greedy, true, true);
      require(pb_b4_r3.slot_results[b].selection.tokens == sr.selection.tokens,
              "Qwen4 B=4 Round 3 speculative rollback mismatch");
    }

    // Isolated follow-up single-slot propose on each slot proves 0 state bleed
    // in idx_raw (64-tok ring), idx_pool, and SharedKv physical pages.
    const std::array<std::uint32_t, 4> iso_cs{3U, 5U, 1U, 3U};
    for (std::size_t b = 0; b < 4U; ++b) {
      const auto iso_toks =
          make_committed(r4_anchors[b], iso_cs[b], std::uint32_t(b + 21U));
      (void)packed_tgt[b]->run(iso_toks, greedy, false, true);
      (void)serial_tgt[b]->run(iso_toks, greedy, false, true);
      const auto iso_p = packed_mtp[b]->propose(
          iso_toks, packed_tgt[b]->position(), 4U, greedy, true, true);
      const auto iso_s = serial_mtp[b]->propose(
          iso_toks, serial_tgt[b]->position(), 4U, greedy, true, true);
      require(iso_p.selection.tokens == iso_s.selection.tokens,
              "Qwen4 B=4 cross-slot state bleed detected on post-packed propose");
    }
  }

  // -------------------------------------------------------------------------
  // 3. Mixed Dynamic YaRN (slot 0 s=1.0 inactive + slot 1 s=2.0 active) Test
  // -------------------------------------------------------------------------
  {
    const std::uint32_t yarn_max_ctx = 512U;
    auto yarn_cat = build_qwen_layer_catalog(artifact, cfg, yarn_max_ctx);
    RopeScalingConfig rope_cfg{};
    rope_cfg.mode = RopeScalingMode::dynamic_yarn;
    rope_cfg.original_max_position_embeddings = 128U;

    QwenPrefillOptions yarn_pf{};
    yarn_pf.rope_scaling_config = rope_cfg;

    std::array<std::unique_ptr<QwenForward>, 2> y_ptgt, y_stgt;
    std::array<std::unique_ptr<MtpForward>, 2> y_pmtp, y_smtp;
    for (std::size_t b = 0; b < 2U; ++b) {
      y_ptgt[b] = std::make_unique<QwenForward>(
          ctx, weights, yarn_cat, cfg, yarn_max_ctx, libs,
          std::span<const std::uint32_t>{}, false, true, false, std::nullopt,
          false, false, std::nullopt, LinearNumericPolicy::RowExactPortableV1,
          SamplingContract::PositionCoupledV1, AttentionNumericPolicy::Legacy,
          false, "bf16", b == 0U ? nullptr : y_ptgt[0].get(), false, 0U,
          nullptr, nullptr, yarn_pf);
      y_pmtp[b] = std::make_unique<MtpForward>(
          ctx, weights, cfg, yarn_max_ctx, y_ptgt[b]->embedding_weight(),
          y_ptgt[b]->head_weight(), y_ptgt[b]->final_norm_weight(),
          y_ptgt[b]->trunk_hidden_buffer(),
          y_ptgt[b]->normalization_weight_offset(), libs, false,
          LinearNumericPolicy::RowExactPortableV1,
          SamplingContract::PositionCoupledV1, "bf16", &yarn_cat, &weights,
          b == 0U ? nullptr : &y_ptgt[0]->trunk_hidden_buffer(), nullptr, 0U,
          std::nullopt, rope_cfg);

      y_stgt[b] = std::make_unique<QwenForward>(
          ctx, weights, yarn_cat, cfg, yarn_max_ctx, libs,
          std::span<const std::uint32_t>{}, false, true, false, std::nullopt,
          false, false, std::nullopt, LinearNumericPolicy::RowExactPortableV1,
          SamplingContract::PositionCoupledV1, AttentionNumericPolicy::Legacy,
          false, "bf16", nullptr, false, 0U, nullptr, nullptr, yarn_pf);
      y_smtp[b] = std::make_unique<MtpForward>(
          ctx, weights, cfg, yarn_max_ctx, y_stgt[b]->embedding_weight(),
          y_stgt[b]->head_weight(), y_stgt[b]->final_norm_weight(),
          y_stgt[b]->trunk_hidden_buffer(),
          y_stgt[b]->normalization_weight_offset(), libs, false,
          LinearNumericPolicy::RowExactPortableV1,
          SamplingContract::PositionCoupledV1, "bf16", &yarn_cat, &weights,
          nullptr, nullptr, 0U, std::nullopt, rope_cfg);
    }

    const auto s_1x = resolve_effective_rope_scaling(
        rope_cfg, 88U, 128U, yarn_max_ctx);
    const auto s_2x = resolve_effective_rope_scaling(
        rope_cfg, 180U, 128U, yarn_max_ctx);
    require(s_1x.active && !s_1x.scaling_applied &&
                s_1x.effective_factor == 1.0 && s_2x.active &&
                s_2x.scaling_applied && s_2x.effective_factor == 2.0,
            "expected Dynamic YaRN s=1.0 (armed, unscaled) and s=2.0 (scaled)");

    y_ptgt[0]->configure_rope_scaling(s_1x);
    y_pmtp[0]->configure_rope_scaling(s_1x);
    y_stgt[0]->configure_rope_scaling(s_1x);
    y_smtp[0]->configure_rope_scaling(s_1x);

    y_ptgt[1]->configure_rope_scaling(s_2x);
    y_pmtp[1]->configure_rope_scaling(s_2x);
    y_stgt[1]->configure_rope_scaling(s_2x);
    y_smtp[1]->configure_rope_scaling(s_2x);

    const auto p_short = make_prompt(72U, 7U); // <= 128 -> s=1.0
    const auto p_long = make_prompt(150U, 9U); // > 128  -> s=2.0 (2x ring wrap)
    const auto a0 = y_ptgt[0]->run(p_short, greedy, false, true).token;
    (void)y_pmtp[0]->prime_prefill_chunk(p_short, true, true);
    (void)y_stgt[0]->run(p_short, greedy, false, true);
    (void)y_smtp[0]->prime_prefill_chunk(p_short, true, true);

    const auto a1 = y_ptgt[1]->run(p_long, greedy, false, true).token;
    (void)y_pmtp[1]->prime_prefill_chunk(p_long, true, true);
    (void)y_stgt[1]->run(p_long, greedy, false, true);
    (void)y_smtp[1]->prime_prefill_chunk(p_long, true, true);

    const std::array<std::uint32_t, 1> ya0{a0};
    const std::array<std::uint32_t, 1> ya1{a1};
    const std::array<MtpPackedSlotSlice, 2> y_r1{{
        {.slot_mtp = y_pmtp[0].get(),
         .committed_tokens = ya0,
         .target_position = y_ptgt[0]->position(),
         .draft_tokens = 3U,
         .sampling = greedy,
         .tokens_only = true},
        {.slot_mtp = y_pmtp[1].get(),
         .committed_tokens = ya1,
         .target_position = y_ptgt[1]->position(),
         .draft_tokens = 4U,
         .sampling = greedy,
         .tokens_only = true},
    }};
    const auto y_pb1 = y_pmtp[0]->propose_packed_batch(y_r1, true);
    const auto y_sr0_1 = y_smtp[0]->propose(
        ya0, y_stgt[0]->position(), 3U, greedy, true, true);
    const auto y_sr1_1 = y_smtp[1]->propose(
        ya1, y_stgt[1]->position(), 4U, greedy, true, true);
    require(y_pb1.slot_results[0].selection.tokens ==
                y_sr0_1.selection.tokens &&
            y_pb1.slot_results[1].selection.tokens ==
                y_sr1_1.selection.tokens,
            "Qwen4 mixed Dynamic YaRN (s=1.0 + s=2.0) Round 1 mismatch");

    const auto yc0 = make_committed(a0, 3U, 31U);
    const auto yc1 = make_committed(a1, 5U, 37U);
    (void)y_ptgt[0]->run(yc0, greedy, false, true);
    (void)y_ptgt[1]->run(yc1, greedy, false, true);
    (void)y_stgt[0]->run(yc0, greedy, false, true);
    (void)y_stgt[1]->run(yc1, greedy, false, true);
    const std::array<MtpPackedSlotSlice, 2> y_r2{{
        {.slot_mtp = y_pmtp[0].get(),
         .committed_tokens = yc0,
         .target_position = y_ptgt[0]->position(),
         .draft_tokens = 4U,
         .sampling = greedy,
         .tokens_only = true},
        {.slot_mtp = y_pmtp[1].get(),
         .committed_tokens = yc1,
         .target_position = y_ptgt[1]->position(),
         .draft_tokens = 2U,
         .sampling = greedy,
         .tokens_only = true},
    }};
    const auto y_pb2 = y_pmtp[0]->propose_packed_batch(y_r2, true);
    const auto y_sr0_2 = y_smtp[0]->propose(
        yc0, y_stgt[0]->position(), 4U, greedy, true, true);
    const auto y_sr1_2 = y_smtp[1]->propose(
        yc1, y_stgt[1]->position(), 2U, greedy, true, true);
    require(y_pb2.slot_results[0].selection.tokens ==
                y_sr0_2.selection.tokens &&
            y_pb2.slot_results[1].selection.tokens ==
                y_sr1_2.selection.tokens,
            "Qwen4 mixed Dynamic YaRN (s=1.0 + s=2.0) Round 2 mismatch");
  }
}

void exercise_qwen4_engine_b1_and_disable_packed_fallback(
    const std::filesystem::path &dir, const char *libs) {
  using namespace std::chrono_literals;

  auto make_opts = [&](std::int32_t max_conc) {
    LoadOptions opts;
    opts.model_dir = (dir / "source").string();
    opts.max_concurrency = max_conc;
    opts.max_context = 1024;
    opts.ple_residency = "resident";
    opts.sampling_contract = "position_coupled_v1";
    opts.spec_search = "off";
    opts.speculative.backend = SpeculativeBackend::mtp;
    opts.speculative.draft_tokens = 4U;
    opts.path_overrides["artifact"] = (dir / "model.miv").string();
    opts.path_overrides["kernel_directory"] = libs;
    return opts;
  };

  std::array<std::vector<std::int32_t>, 4> prompts;
  const std::array<std::size_t, 4> lens{68U, 73U, 79U, 84U};
  for (std::size_t r = 0; r < 4U; ++r) {
    prompts[r].resize(lens[r]);
    for (std::size_t i = 0; i < lens[r]; ++i) {
      prompts[r][i] =
          static_cast<std::int32_t>((i * 5U + r * 11U + 3U) % 48U + 8U);
    }
  }

  // 1. B = 1 Engine zero-regression check with MTP speculative decoding.
  std::array<std::vector<std::int32_t>, 4> b1_outputs;
  {
    auto engine = Engine::create(make_opts(1));
    for (std::size_t r = 0; r < 4U; ++r) {
      SubmitRequest req;
      req.prompt_tokens = prompts[r];
      req.max_new_tokens = 12;
      req.sampling.temperature = 0.0F;
      req.sampling.top_k = 1;
      req.sampling.top_p = 1.0F;
      req.sampling.seed = 100ULL + r;
      req.stop_token_seqs = {{127}};
      const auto id = engine->submit(std::move(req));
      const auto deadline = std::chrono::steady_clock::now() + 15s;
      bool done = false;
      while (!done && std::chrono::steady_clock::now() < deadline) {
        for (auto &ev : engine->poll_events(20ms)) {
          require(ev.request_id == id, "unexpected B=1 Engine request_id");
          if (ev.kind == EventKind::failed) {
            throw std::runtime_error("B=1 Qwen4 Engine failed: " + ev.error);
          }
          if (ev.kind == EventKind::tokens) {
            b1_outputs[r].insert(b1_outputs[r].end(), ev.tokens.begin(),
                                 ev.tokens.end());
          } else {
            done = true;
          }
        }
      }
      require(done && b1_outputs[r].size() == 12U,
              "B=1 Qwen4 Engine did not produce 12 tokens");
    }
    const auto st = engine->stats();
    require(st.speculative_backend == "mtp" && st.spec_rounds > 0ULL,
            "expected B=1 Qwen4 Engine to execute MTP speculative rounds");
    engine->shutdown();
  }

  // 2. OMLX_M5_DISABLE_QWEN4_PACKED_BATCH=1 multi-slot (B = 4) fallback check.
  struct ScopedEnv {
    const char *name;
    std::string prev;
    bool had_prev = false;
    ScopedEnv(const char *n, const char *val) : name(n) {
      if (const char *old = std::getenv(n)) {
        had_prev = true;
        prev = old;
      }
      ::setenv(n, val, 1);
    }
    ~ScopedEnv() {
      if (had_prev) {
        ::setenv(name, prev.c_str(), 1);
      } else {
        ::unsetenv(name);
      }
    }
  } disable_guard("OMLX_M5_DISABLE_QWEN4_PACKED_BATCH", "1");

  {
    auto engine = Engine::create(make_opts(4));
    std::map<std::uint64_t, std::size_t> id_to_idx;
    std::array<std::vector<std::int32_t>, 4> fb_outputs;
    for (std::size_t r = 0; r < 4U; ++r) {
      SubmitRequest req;
      req.prompt_tokens = prompts[r];
      req.max_new_tokens = 12;
      req.sampling.temperature = 0.0F;
      req.sampling.top_k = 1;
      req.sampling.top_p = 1.0F;
      req.sampling.seed = 100ULL + r;
      req.stop_token_seqs = {{127}};
      const auto id = engine->submit(std::move(req));
      id_to_idx[id] = r;
    }
    std::size_t finished = 0U;
    const auto deadline = std::chrono::steady_clock::now() + 20s;
    while (finished < 4U && std::chrono::steady_clock::now() < deadline) {
      for (auto &ev : engine->poll_events(20ms)) {
        const auto it = id_to_idx.find(ev.request_id);
        require(it != id_to_idx.end(), "unexpected B=4 fallback request_id");
        if (ev.kind == EventKind::failed) {
          throw std::runtime_error("B=4 fallback Engine failed: " + ev.error);
        }
        if (ev.kind == EventKind::tokens) {
          auto &dst = fb_outputs[it->second];
          dst.insert(dst.end(), ev.tokens.begin(), ev.tokens.end());
        } else {
          ++finished;
        }
      }
    }
    require(finished == 4U, "B=4 fallback Engine timed out");
    const auto st = engine->stats();
    require(st.packed_batch_calls == 0ULL && st.spec_rounds > 0ULL,
            "expected OMLX_M5_DISABLE_QWEN4_PACKED_BATCH=1 to bypass packed_batch");
    for (std::size_t r = 0; r < 4U; ++r) {
      require(fb_outputs[r] == b1_outputs[r],
              "OMLX_M5_DISABLE_QWEN4_PACKED_BATCH=1 B=4 output diverged from B=1");
    }
    engine->shutdown();
  }
}

void exercise_wsc_mmap_packed_ple_and_uma_ledger(
    const std::filesystem::path &dir, const char *libs) {
  using namespace std::chrono_literals;

  // 1. 2-slot mmap stage_ple_packed cross-slot N-gram isolation & byte-exact
  //    BF16 parity vs independent per-slot stage_ple AND resident GPU lookup.
  {
    auto ctx = MetalContext::create();
    auto artifact = ArtifactModel::open(dir / "model.miv", true);
    auto cfg = load_qwen_model_config(dir / "source/config.json");
    reconcile_qwen_config_with_artifact(cfg, artifact);
    const std::uint32_t max_ctx = 256U;
    auto catalog = build_qwen_layer_catalog(artifact, cfg, max_ctx);

    auto mmap_plan = plan_model_materialization(
        artifact, ctx,
        {.components = {ModelComponent::text}, .ple_residency = "mmap"});
    auto res_plan = plan_model_materialization(
        artifact, ctx,
        {.components = {ModelComponent::text}, .ple_residency = "resident"});
    auto mmap_weights = materialize_model(artifact, std::move(mmap_plan), ctx);
    auto res_weights = materialize_model(artifact, std::move(res_plan), ctx);

    const GpuSamplingOptions greedy{
        .temperature = 0.0F,
        .top_k = 1U,
        .top_p = 1.0F,
        .seed = 77ULL,
        .contract = SamplingContract::PositionCoupledV1};

    QwenPrefillOptions pf_opts{};
    std::array<std::unique_ptr<QwenForward>, 2> packed_mmap;
    std::array<std::unique_ptr<QwenForward>, 2> serial_mmap;
    std::array<std::unique_ptr<QwenForward>, 2> serial_res;
    for (std::size_t s = 0; s < 2U; ++s) {
      packed_mmap[s] = std::make_unique<QwenForward>(
          ctx, mmap_weights, catalog, cfg, max_ctx, libs,
          std::span<const std::uint32_t>{}, false, true, false, std::nullopt,
          false, false, std::nullopt, LinearNumericPolicy::RowExactPortableV1,
          SamplingContract::PositionCoupledV1, AttentionNumericPolicy::Legacy,
          false, "bf16", s == 0U ? nullptr : packed_mmap[0].get(), false,
          s == 0U ? 16U : 0U, nullptr, nullptr, pf_opts);
      serial_mmap[s] = std::make_unique<QwenForward>(
          ctx, mmap_weights, catalog, cfg, max_ctx, libs,
          std::span<const std::uint32_t>{}, false, true, false, std::nullopt,
          false, false, std::nullopt, LinearNumericPolicy::RowExactPortableV1,
          SamplingContract::PositionCoupledV1, AttentionNumericPolicy::Legacy,
          false, "bf16", nullptr, false, 0U, nullptr, nullptr, pf_opts);
      serial_res[s] = std::make_unique<QwenForward>(
          ctx, res_weights, catalog, cfg, max_ctx, libs,
          std::span<const std::uint32_t>{}, false, true, false, std::nullopt,
          false, false, std::nullopt, LinearNumericPolicy::RowExactPortableV1,
          SamplingContract::PositionCoupledV1, AttentionNumericPolicy::Legacy,
          false, "bf16", nullptr, false, 0U, nullptr, nullptr, pf_opts);
    }

    const std::uint32_t vocab_u32 = static_cast<std::uint32_t>(cfg.vocab_size);
    const std::uint32_t eos_tok =
        (cfg.eos_token_id >= 0 && std::uint32_t(cfg.eos_token_id) < vocab_u32)
            ? std::uint32_t(cfg.eos_token_id)
            : 2U;

    // Distinct lengths & boundary histories: Slot 0 ends on a regular token
    // while Slot 1 contains an interior EOS boundary; then swap so Slot 0 ends
    // directly on `eos_tok` while Slot 1 starts on a non-EOS token (any cross-
    // slot N-gram bleed from Slot 0 tail into Slot 1 head changes 2/3-gram IDs).
    const std::array<std::uint32_t, 5> hist0{{7U, 13U, 19U, 23U, eos_tok}};
    const std::array<std::uint32_t, 7> hist1{
        {5U, 11U, eos_tok, 29U, 31U, 37U, 41U}};
    for (auto *p : {packed_mmap[0].get(), serial_mmap[0].get(), serial_res[0].get()})
      (void)p->run(hist0, greedy, false, true);
    for (auto *p : {packed_mmap[1].get(), serial_mmap[1].get(), serial_res[1].get()})
      (void)p->run(hist1, greedy, false, true);

    // (a) [1, 1] mmap packed decode vs serial mmap & serial resident:
    const std::array<std::uint32_t, 1> d0{{17U}};
    const std::array<std::uint32_t, 1> d1{{21U}};
    const std::array<PackedSlotSlice, 2> ar_slices{{
        {.slot_program = packed_mmap[0].get(),
         .slot_index = 0U,
         .tokens = d0,
         .sampling = greedy,
         .verify = false},
        {.slot_program = packed_mmap[1].get(),
         .slot_index = 1U,
         .tokens = d1,
         .sampling = greedy,
         .verify = false},
    }};
    const auto pb_ar = packed_mmap[0]->run_packed_batch(ar_slices, true, true);
    require(pb_ar.slot_results.size() == 2U,
            "mmap stage_ple_packed must return 2 slot results");
    (void)serial_mmap[0]->run(d0, greedy, false, true);
    (void)serial_mmap[1]->run(d1, greedy, false, true);
    (void)serial_res[0]->run(d0, greedy, false, true);
    (void)serial_res[1]->run(d1, greedy, false, true);

    for (std::size_t s = 0; s < 2U; ++s) {
      const auto got_pb = packed_mmap[s]->read_last_logits_bf16();
      const auto exp_mm = serial_mmap[s]->read_last_logits_bf16();
      const auto exp_rs = serial_res[s]->read_last_logits_bf16();
      require(!got_pb.empty() && got_pb == exp_mm && got_pb == exp_rs,
              "2-slot mmap stage_ple_packed BF16 logits diverged from serial");
    }

    // (b) [4, 3] mmap packed verify + partial commit_prefix + follow-up [1, 1]:
    const std::array<std::uint32_t, 4> v0{{9U, eos_tok, 14U, 27U}};
    const std::array<std::uint32_t, 3> v1{{15U, 22U, 33U}};
    const std::array<PackedSlotSlice, 2> v_slices{{
        {.slot_program = packed_mmap[0].get(),
         .slot_index = 0U,
         .tokens = v0,
         .sampling = greedy,
         .verify = true},
        {.slot_program = packed_mmap[1].get(),
         .slot_index = 1U,
         .tokens = v1,
         .sampling = greedy,
         .verify = true},
    }};
    const auto pb_v = packed_mmap[0]->run_packed_batch(v_slices, true, false);
    require(pb_v.slot_results.size() == 2U,
            "mmap packed verify must return 2 slot results across total_m=7");
    (void)serial_mmap[0]->verify(v0, greedy, true);
    (void)serial_mmap[1]->verify(v1, greedy, true);

    const std::uint64_t row_bytes = std::uint64_t(vocab_u32) * 2ULL;
    const auto pb_v0_bytes =
        packed_mmap[0]->packed_logits_buffer().read(0ULL, 4ULL * row_bytes);
    const auto pb_v1_bytes = packed_mmap[0]->packed_logits_buffer().read(
        4ULL * row_bytes, 3ULL * row_bytes);
    const auto sr_v0_bytes =
        serial_mmap[0]->verification_logits_buffer().read(0ULL, 4ULL * row_bytes);
    const auto sr_v1_bytes =
        serial_mmap[1]->verification_logits_buffer().read(0ULL, 3ULL * row_bytes);
    require(pb_v0_bytes == sr_v0_bytes && pb_v1_bytes == sr_v1_bytes,
            "2-slot mmap packed verify [4, 3] BF16 logits diverged from serial");

    // Commit partial prefix across both slots and verify post-rollback state.
    (void)packed_mmap[0]->commit_prefix(2U);
    (void)packed_mmap[1]->commit_prefix(1U);
    (void)serial_mmap[0]->commit_prefix(2U);
    (void)serial_mmap[1]->commit_prefix(1U);
    require(!serial_mmap[0]->can_enqueue_verify(3U),
            "mmap PLE must keep async single-slot enqueue_verify disabled");

    // Follow-up [1, 1] decode after partial speculative rollback:
    const std::array<std::uint32_t, 1> f0{{30U}};
    const std::array<std::uint32_t, 1> f1{{35U}};
    const std::array<PackedSlotSlice, 2> f_slices{{
        {.slot_program = packed_mmap[0].get(),
         .slot_index = 0U,
         .tokens = f0,
         .sampling = greedy,
         .verify = false},
        {.slot_program = packed_mmap[1].get(),
         .slot_index = 1U,
         .tokens = f1,
         .sampling = greedy,
         .verify = false},
    }};
    (void)packed_mmap[0]->run_packed_batch(f_slices, true, true);
    (void)serial_mmap[0]->run(f0, greedy, false, true);
    (void)serial_mmap[1]->run(f1, greedy, false, true);
    require(packed_mmap[0]->read_last_logits_bf16() ==
                    serial_mmap[0]->read_last_logits_bf16() &&
                packed_mmap[1]->read_last_logits_bf16() ==
                    serial_mmap[1]->read_last_logits_bf16(),
            "mmap post-rollback packed decode BF16 logits diverged from serial");
  }

  // 2. Tier-aligned auto PLE residency policy (resolve_auto_ple_residency & Engine).
  {
    constexpr std::uint64_t kGiB = 1ULL << 30;
    constexpr std::uint64_t kRealPleBytes = 32000153600ULL; // ~29.80 GiB
    const AutoPleResidencyInputs m5_ultra_b2_256k{
        .physical_memory_bytes = 256ULL * kGiB,
        .available_uma_budget_bytes = 240ULL * kGiB,
        .base_model_and_runtime_bytes = 88ULL * kGiB,
        .ple_table_bytes = kRealPleBytes,
        .max_concurrency = 2U,
        .max_context = 262144U,
        .peer_model_count = 0U,
        .high_watermark_ratio = 0.90,
    };
    require(resolve_auto_ple_residency(m5_ultra_b2_256k),
            "256 GiB M5 Ultra B=2 256K single-model must select resident PLE");

    auto m5_ultra_b4_256k = m5_ultra_b2_256k;
    m5_ultra_b4_256k.max_concurrency = 4U;
    m5_ultra_b4_256k.base_model_and_runtime_bytes = 94ULL * kGiB;
    require(resolve_auto_ple_residency(m5_ultra_b4_256k),
            "256 GiB M5 Ultra B=4 256K single-model must select resident PLE");

    auto m5_ultra_b8_35b = m5_ultra_b2_256k;
    m5_ultra_b8_35b.max_concurrency = 8U;
    m5_ultra_b8_35b.base_model_and_runtime_bytes = 46ULL * kGiB;
    m5_ultra_b8_35b.ple_table_bytes = 12ULL * kGiB;
    require(resolve_auto_ple_residency(m5_ultra_b8_35b),
            "256 GiB B=8 35B single-model must select resident PLE under auto");

    // 64 GiB boundary: 35B B=1..4 fits Balanced (90% of 48G = 43.2G), fails Safe (85% = 40.8G).
    AutoPleResidencyInputs mac_64g{
        .physical_memory_bytes = 64ULL * kGiB,
        .available_uma_budget_bytes = 48ULL * kGiB,
        .base_model_and_runtime_bytes = 30ULL * kGiB,
        .ple_table_bytes = 12ULL * kGiB,
        .max_concurrency = 4U,
        .max_context = 65536U,
        .peer_model_count = 0U,
        .high_watermark_ratio = uma_guard_tier_soft_ratio(UmaGuardTier::Balanced),
    };
    require(resolve_auto_ple_residency(mac_64g),
            "64 GiB 35B within Balanced 90% headroom must select resident PLE");
    mac_64g.high_watermark_ratio = uma_guard_tier_soft_ratio(UmaGuardTier::Safe);
    require(!resolve_auto_ple_residency(mac_64g),
            "64 GiB 35B exceeding Safe 85% headroom must fall back to mmap PLE");

    // 48 GiB boundary: 35B B=1 exceeds Balanced 90% (32.4G) but fits Aggressive 93% (33.48G).
    AutoPleResidencyInputs mac_48g{
        .physical_memory_bytes = 48ULL * kGiB,
        .available_uma_budget_bytes = 36ULL * kGiB,
        .base_model_and_runtime_bytes = 21500ULL * (1ULL << 20), // ~21.0 GiB
        .ple_table_bytes = 12ULL * kGiB,
        .max_concurrency = 1U,
        .max_context = 32768U,
        .peer_model_count = 0U,
        .high_watermark_ratio = uma_guard_tier_soft_ratio(UmaGuardTier::Balanced),
    };
    require(!resolve_auto_ple_residency(mac_48g),
            "48 GiB 35B exceeding Balanced 90% must fall back to mmap PLE");
    mac_48g.high_watermark_ratio = uma_guard_tier_soft_ratio(UmaGuardTier::Aggressive);
    require(resolve_auto_ple_residency(mac_48g),
            "48 GiB 35B fitting Aggressive 93% must select resident PLE");

    // 128 GiB: Flash-Next exceeds 90% headroom -> mmap, while 35B B=8 fits -> resident.
    AutoPleResidencyInputs mac_128g_flash{
        .physical_memory_bytes = 128ULL * kGiB,
        .available_uma_budget_bytes = 109ULL * kGiB,
        .base_model_and_runtime_bytes = 88ULL * kGiB,
        .ple_table_bytes = kRealPleBytes,
        .max_concurrency = 2U,
        .max_context = 262144U,
        .peer_model_count = 0U,
        .high_watermark_ratio = uma_guard_tier_soft_ratio(UmaGuardTier::Balanced),
    };
    require(!resolve_auto_ple_residency(mac_128g_flash),
            "128 GiB Flash-Next exceeding 90% headroom must fall back to mmap PLE");

    auto ultra_ctx = m5_ultra_b2_256k;
    ultra_ctx.max_context = 524288U;
    require(!resolve_auto_ple_residency(ultra_ctx),
            "max_context > 262144 must fall back to mmap PLE");

    auto multi_model = m5_ultra_b2_256k;
    multi_model.peer_model_count = 1U;
    require(!resolve_auto_ple_residency(multi_model),
            "multi-model coexistence must fall back to mmap PLE");

    auto over_hwm = m5_ultra_b2_256k;
    over_hwm.base_model_and_runtime_bytes = 190ULL * kGiB;
    require(!resolve_auto_ple_residency(over_hwm),
            "exceeding Balanced 90% UMA high-watermark must fall back to mmap PLE");
  }

  // 3. Engine auto residency, UmaMemoryArbiter ledger, & SharedPinned watermark yield.
  {
    constexpr std::uint64_t kGiB = 1ULL << 30;
    auto make_eng_opts = [&](const std::string &residency, std::int32_t conc) {
      LoadOptions opts;
      opts.model_dir = (dir / "source").string();
      opts.max_concurrency = conc;
      opts.max_context = 1024U;
      opts.ple_residency = residency;
      opts.sampling_contract = "position_coupled_v1";
      opts.spec_search = "off";
      opts.speculative.backend = SpeculativeBackend::none;
      opts.path_overrides["artifact"] = (dir / "model.miv").string();
      opts.path_overrides["kernel_directory"] = libs;
      return opts;
    };

    auto opts_auto_res = make_eng_opts("auto", 2);
    opts_auto_res.path_overrides["physical_memory_override_bytes"] =
        std::to_string(256ULL * kGiB);
    auto eng_auto_res = Engine::create(opts_auto_res);
    require(eng_auto_res->stats().ple_residency_effective == "resident",
            "Engine auto residency with 256 GiB override & B=2 must resolve resident");
    eng_auto_res->shutdown();

    auto opts_auto_b8 = make_eng_opts("auto", 8);
    opts_auto_b8.path_overrides["physical_memory_override_bytes"] =
        std::to_string(256ULL * kGiB);
    auto eng_auto_b8 = Engine::create(opts_auto_b8);
    require(eng_auto_b8->stats().ple_residency_effective == "resident",
            "Engine auto residency with 256 GiB override & B=8 must resolve resident");
    eng_auto_b8->shutdown();

    auto opts_auto_ctx = make_eng_opts("auto", 2);
    opts_auto_ctx.max_context = 524288U;
    opts_auto_ctx.rope_scaling_mode = RopeScalingMode::dynamic_yarn;
    opts_auto_ctx.path_overrides["physical_memory_override_bytes"] =
        std::to_string(256ULL * kGiB);
    auto eng_auto_ctx = Engine::create(opts_auto_ctx);
    require(eng_auto_ctx->stats().ple_residency_effective == "mmap",
            "Engine auto residency with >256K max_context must fall back to mmap");
    eng_auto_ctx->shutdown();

    auto opts_auto_peer = make_eng_opts("auto", 2);
    opts_auto_peer.path_overrides["physical_memory_override_bytes"] =
        std::to_string(256ULL * kGiB);
    opts_auto_peer.path_overrides["peer_model_count"] = "1";
    auto eng_auto_peer = Engine::create(opts_auto_peer);
    require(eng_auto_peer->stats().ple_residency_effective == "mmap",
            "Engine auto residency with peer_model_count=1 must fall back to mmap");
    eng_auto_peer->shutdown();

    auto arb_res = std::make_shared<UmaMemoryArbiter>(512ULL << 20, 0.85, 0.75);
    auto opts_res_led = make_eng_opts("resident", 2);
    opts_res_led.uma_arbiter = arb_res;
    auto eng_res = Engine::create(opts_res_led);
    const std::uint64_t res_mem = eng_res->resident_memory_bytes();
    const std::uint64_t res_pin = arb_res->snapshot().pinned_bytes;
    eng_res->shutdown();

    auto arb_mm = std::make_shared<UmaMemoryArbiter>(512ULL << 20, 0.85, 0.75);
    auto opts_mm_led = make_eng_opts("mmap", 2);
    opts_mm_led.uma_arbiter = arb_mm;
    auto eng_mm = Engine::create(opts_mm_led);
    const std::uint64_t mm_mem = eng_mm->resident_memory_bytes();
    const std::uint64_t mm_pin = arb_mm->snapshot().pinned_bytes;
    require(res_mem > mm_mem && res_pin > mm_pin,
            "UmaMemoryArbiter pinned_bytes & resident_memory_bytes must include resident PLE");
    eng_mm->shutdown();

    // SharedPinned prefix admission yield under UmaMemoryArbiter ceiling (B=2, kv_accel=off):
    auto arb_yield = std::make_shared<UmaMemoryArbiter>(2ULL << 30, 0.85, 0.75);
    auto opts_yield = make_eng_opts("mmap", 2);
    opts_yield.uma_arbiter = arb_yield;
    opts_yield.prefix_cache_nvme_spill = false;
    opts_yield.prefix_cache_persist_on_shutdown = false;
    opts_yield.path_overrides["prefix_cache_bytes"] = std::to_string(64ULL << 20);
    opts_yield.path_overrides["pin_prefix_min_tokens"] = "64";
    auto eng_yield = Engine::create(opts_yield);

    // Materialize slot 1 while the arbiter has headroom so the tight-watermark
    // B=2 wave below exercises the 2-slot packed batch + SharedPinned yield path.
    (void)eng_yield->expand_slots_to_budget(2U);
    {
      const auto slot_deadline = std::chrono::steady_clock::now() + 30s;
      while (std::chrono::steady_clock::now() < slot_deadline) {
        if (eng_yield->stats().ready_slots >= 2) {
          break;
        }
        std::this_thread::sleep_for(10ms);
      }
      require(eng_yield->stats().ready_slots >= 2,
              "expected 2 slots ready before B=2 SharedPinned yield wave");
    }

    auto run_sync = [&](std::vector<SubmitRequest> reqs) {
      std::map<std::uint64_t, std::size_t> ids;
      for (std::size_t i = 0; i < reqs.size(); ++i) {
        ids[eng_yield->submit(std::move(reqs[i]))] = i;
      }
      std::size_t done = 0U;
      const auto deadline = std::chrono::steady_clock::now() + 15s;
      while (done < ids.size() && std::chrono::steady_clock::now() < deadline) {
        for (const auto &ev : eng_yield->poll_events(20ms)) {
          if (ev.kind == EventKind::failed || ev.kind == EventKind::aborted) {
            throw std::runtime_error("eng_yield request failed: " + ev.error);
          }
          if (ev.kind == EventKind::finished) {
            ++done;
          }
        }
      }
      require(done == ids.size(), "eng_yield request timed out");
    };

    // Seed a SharedPinned prefix (allocates a 16 MiB UmaCheckpointPool slab + KV pages).
    SubmitRequest seed_pin;
    seed_pin.prompt_tokens.resize(192U);
    for (std::size_t i = 0; i < 192U; ++i) {
      seed_pin.prompt_tokens[i] = static_cast<std::int32_t>((i * 7U + 5U) % 48U + 8U);
    }
    seed_pin.max_new_tokens = 2;
    seed_pin.pin_prefix = true;
    seed_pin.sampling.temperature = 0.0F;
    seed_pin.sampling.top_k = 1;
    seed_pin.sampling.top_p = 1.0F;
    run_sync({seed_pin});

    const auto st_seeded = eng_yield->stats();
    require(st_seeded.prefix_pinned_entries >= 1ULL,
            "expected SharedPinned prefix entry to be seeded");
    const auto snap_seeded = arb_yield->snapshot();
    const std::uint64_t used_seeded =
        snap_seeded.pinned_bytes + snap_seeded.warm_reclaimable_bytes;
    require(snap_seeded.effective_budget_bytes > used_seeded + 1024ULL,
            "expected headroom in 2 GiB test arbiter after seeding");

    // Reserve sibling pinned UMA so remaining budget is just 1 KiB — forcing
    // the next B=2 disjoint prefill wave to breach effective_budget_bytes unless
    // the unleased SharedPinned entry yields its KV pages + 16 MiB checkpoint slab!
    const std::uint64_t tight_pin_bytes =
        snap_seeded.effective_budget_bytes - used_seeded - 1024ULL;
    auto sibling_res = arb_yield->reserve_pinned(tight_pin_bytes);
    require(bool(sibling_res), "expected tight sibling reservation to succeed");

    std::vector<SubmitRequest> wave_b2(2);
    for (std::size_t s = 0; s < 2U; ++s) {
      wave_b2[s].prompt_tokens.resize(192U);
      for (std::size_t i = 0; i < 192U; ++i) {
        wave_b2[s].prompt_tokens[i] =
            static_cast<std::int32_t>((i * 11U + s * 19U + 3U) % 48U + 8U);
      }
      wave_b2[s].max_new_tokens = 4;
      wave_b2[s].sampling.temperature = 0.0F;
      wave_b2[s].sampling.top_k = 1;
      wave_b2[s].sampling.top_p = 1.0F;
      wave_b2[s].sampling.auto_generated_seed = true;
    }
    run_sync(std::move(wave_b2));

    const auto st_after = eng_yield->stats();
    require(st_after.prefix_evictions >= 1ULL &&
                st_after.prefix_pinned_entries == 0ULL,
            "unleased SharedPinned prefix must yield at UMA admission watermark");
    require(st_after.packed_batch_calls > 0ULL,
            "B=2 mmap wave must execute 2-slot packed batch");
    require(st_after.kvmem_written_bytes_total == 0ULL,
            "kv_accel=off SharedPinned yield must write 0 bytes to NVMe");

    sibling_res.release();
    eng_yield->shutdown();
  }
}

void exercise_qwen4_sparse_nvme_restore_exact(const std::filesystem::path &dir,
                                              const char *libs) {
  using namespace std::chrono_literals;
  const auto nvme_dir =
      std::filesystem::temp_directory_path() /
      ("omlx_q4_s7a_sparse_" + std::to_string(static_cast<long>(::getpid())));
  std::filesystem::remove_all(nvme_dir);

  struct EnvGuard {
    std::string name;
    bool had = false;
    std::string old_val;
    EnvGuard(const char *n, const char *v) : name(n) {
      if (const char *cur = std::getenv(n); cur != nullptr) {
        had = true;
        old_val = cur;
      }
      if (v != nullptr) {
        ::setenv(n, v, 1);
      } else {
        ::unsetenv(n);
      }
    }
    ~EnvGuard() {
      if (had) {
        ::setenv(name.c_str(), old_val.c_str(), 1);
      } else {
        ::unsetenv(name.c_str());
      }
    }
  };
  struct DirCleanup {
    std::filesystem::path p;
    ~DirCleanup() {
      std::error_code ec;
      std::filesystem::remove_all(p, ec);
    }
  } cleanup{nvme_dir};

  auto cfg = load_qwen_model_config(dir / "source/config.json");
  const std::uint32_t prompt_len =
      std::max<std::uint32_t>(std::uint32_t(cfg.indexer_budget) + 256U, 1024U);
  const std::uint32_t max_ctx =
      std::max<std::uint32_t>(prompt_len + 128U, 2048U);
  std::vector<std::int32_t> p1(prompt_len);
  for (std::size_t i = 0; i < p1.size(); ++i) {
    p1[i] = static_cast<std::int32_t>((i * 7U + 13U) % 50U + 8U);
  }
  std::vector<std::int32_t> p2 = p1;
  for (int i = 0; i < 4; ++i) {
    p2.push_back(20 + i);
  }

  auto make_opts = [&]() {
    LoadOptions opts;
    opts.model_dir = (dir / "source").string();
    opts.max_context = max_ctx;
    opts.ple_residency = "resident";
    opts.kv_accel_mode = KvAccelMode::off;
    opts.prefix_cache_nvme_spill = true;
    opts.prefix_cache_persist_on_shutdown = true;
    opts.path_overrides["prefix_cache_bytes"] = std::to_string(64ULL << 20);
    opts.kvmem_disk_path = nvme_dir.string();
    opts.kvmem_disk_gb = 0.25;
    opts.path_overrides["artifact"] = (dir / "model.miv").string();
    opts.path_overrides["kernel_directory"] = libs;
    return opts;
  };
  auto run_req = [](Engine &eng, const std::vector<std::int32_t> &prompt,
                    std::int32_t max_new, bool pin_prefix = false) {
    SubmitRequest req;
    req.prompt_tokens = prompt;
    req.max_new_tokens = max_new;
    req.pin_prefix = pin_prefix;
    req.stop_token_seqs = {{127}};
    const auto id = eng.submit(std::move(req));
    const auto deadline = std::chrono::steady_clock::now() + 20s;
    std::vector<std::int32_t> out;
    bool done = false;
    while (!done && std::chrono::steady_clock::now() < deadline) {
      for (auto &ev : eng.poll_events(20ms)) {
        require(ev.request_id == id, "unexpected request_id in sparse test");
        if (ev.kind == EventKind::failed) {
          throw std::runtime_error("sparse NVMe test failed: " + ev.error);
        }
        if (ev.kind == EventKind::tokens) {
          out.insert(out.end(), ev.tokens.begin(), ev.tokens.end());
        } else {
          done = true;
        }
      }
    }
    require(done && !out.empty(), "sparse NVMe test request timed out/empty");
    return out;
  };

  EnvGuard g_force("OMLX_M5_Q4_S10_SPARSE_NVME_FORCE_FOR_TEST", "1");
  EnvGuard g_min("OMLX_M5_Q4_S10_SPARSE_NVME_MIN_PAGES", "4");

  {
    EnvGuard g_dis("OMLX_M5_DISABLE_Q4_S10_SPARSE_NVME_RESTORE", nullptr);
    auto eng_seed = Engine::create(make_opts());
    (void)run_req(*eng_seed, p1, 1, /*pin_prefix=*/true);
    for (int w = 0; w < 100 && eng_seed->stats().kvmem_offloaded_bytes == 0ULL;
         ++w) {
      std::this_thread::sleep_for(20ms);
    }
    eng_seed->shutdown();
  }

  std::vector<std::int32_t> tokens_on;
  {
    EnvGuard g_dis("OMLX_M5_DISABLE_Q4_S10_SPARSE_NVME_RESTORE", nullptr);
    auto eng_on = Engine::create(make_opts());
    tokens_on = run_req(*eng_on, p2, 4);
    const auto st_on = eng_on->stats();
    require(st_on.kvmem_session_restores_total >= 1ULL,
            "sparse ON must restore session from NVMe");
    require(st_on.kvmem_sparse_kv_bytes_read_total > 0ULL &&
                st_on.kvmem_sparse_kv_bytes_read_total <
                    st_on.kvmem_sparse_kv_bytes_full_total,
            "sparse ON must read strictly fewer KV bytes than full blob");
    eng_on->shutdown();
  }

  std::vector<std::int32_t> tokens_off;
  {
    EnvGuard g_dis("OMLX_M5_DISABLE_Q4_S10_SPARSE_NVME_RESTORE", "1");
    auto eng_off = Engine::create(make_opts());
    tokens_off = run_req(*eng_off, p2, 4);
    const auto st_off = eng_off->stats();
    require(st_off.kvmem_session_restores_total >= 1ULL,
            "sparse OFF must restore v3 session via full read fallback");
    require(st_off.kvmem_sparse_kv_bytes_read_total == 0ULL,
            "sparse OFF must not use sparse demand-paged KV reads");
    eng_off->shutdown();
  }

  require(tokens_on == tokens_off,
          "Stage 7A sparse NVMe restore tokens must match OFF 0-bit identically");
}

void test_stage7b_idle_scratch_release_and_wake(const std::filesystem::path &dir,
                                                const char *libs) {
  using namespace std::chrono_literals;
  struct EnvGuard {
    const char *key;
    std::optional<std::string> prev;
    EnvGuard(const char *k, const char *val) : key(k) {
      if (const char *old = std::getenv(k)) {
        prev = std::string(old);
      }
      if (val != nullptr) {
        setenv(k, val, 1);
      } else {
        unsetenv(k);
      }
    }
    ~EnvGuard() {
      if (prev.has_value()) {
        setenv(key, prev->c_str(), 1);
      } else {
        unsetenv(key);
      }
    }
  };

  auto ctx = MetalContext::create();
  auto artifact = ArtifactModel::open(dir / "model.miv", true);
  auto cfg = load_qwen_model_config(dir / "source/config.json");
  reconcile_qwen_config_with_artifact(cfg, artifact);
  const std::uint32_t max_ctx = 512U;
  std::vector<std::uint32_t> prompt(96U);
  for (std::size_t i = 0; i < prompt.size(); ++i) {
    prompt[i] = static_cast<std::uint32_t>((i * 11U + 5U) % 50U + 8U);
  }
  const std::array<std::uint32_t, 1> next_tok{19U};
  const GpuSamplingOptions samp{.temperature = 0.0F, .top_k = 1U, .top_p = 1.0F};

  // Part 1: Direct QwenForward release_idle_scratch() + transparent wake parity.
  {
    EnvGuard g_force("OMLX_M5_Q4_S10_STAGE7B_FORCE_FOR_TEST", "1");
    EnvGuard g_dis("OMLX_M5_DISABLE_Q4_S10_IDLE_SCRATCH_RELEASE", nullptr);
    auto catalog = build_qwen_layer_catalog(artifact, cfg, max_ctx);
    auto plan =
        plan_model_materialization(artifact, ctx, {.ple_residency = "resident"});
    auto weights = materialize_model(artifact, std::move(plan), ctx);
    QwenForward fwd(ctx, weights, catalog, cfg, max_ctx, libs, {}, false, true);

    const std::uint64_t alloc_before_run = ctx.context_allocated_bytes();
    (void)fwd.run(prompt, samp, false, true);
    const auto tok_ref = fwd.run(next_tok, samp, false, true).token;
    const auto logits_ref = fwd.read_last_logits_bf16();
    const std::uint64_t alloc_active = ctx.context_allocated_bytes();
    require(alloc_active >= alloc_before_run, "unexpected alloc drop");

    fwd.reset();
    const std::uint64_t freed =
        fwd.release_idle_scratch(/*also_hibernate_empty_kv=*/true, 64U);
    require(fwd.is_scratch_released(), "expected is_scratch_released() == true");
    require(freed > 0ULL, "expected release_idle_scratch() to free > 0 bytes");
    const std::uint64_t alloc_released = ctx.context_allocated_bytes();
    require(alloc_released < alloc_active,
            "expected context_allocated_bytes() to drop after scratch release");

    // Transparent wake on next run must reproduce exact 0-bit logits & tokens.
    (void)fwd.run(prompt, samp, false, true);
    require(!fwd.is_scratch_released(), "expected scratch awake after run()");
    const auto tok_after = fwd.run(next_tok, samp, false, true).token;
    const auto logits_after = fwd.read_last_logits_bf16();
    require(tok_after == tok_ref, "Stage 7B post-wake token mismatch");
    require(logits_after == logits_ref,
            "Stage 7B post-wake BF16 logits must be 0-bit identical");
  }

  // Part 2: Engine 200ms idle timer + warm prefix cache preservation.
  auto run_engine_req = [](Engine &eng, const std::vector<std::int32_t> &p,
                           std::int32_t max_new, bool pin = false)
      -> std::pair<std::vector<std::int32_t>, std::uint64_t> {
    SubmitRequest req;
    req.prompt_tokens = p;
    req.max_new_tokens = max_new;
    req.pin_prefix = pin;
    req.stop_token_seqs = {{127}};
    const auto id = eng.submit(std::move(req));
    const auto deadline = std::chrono::steady_clock::now() + 20s;
    std::vector<std::int32_t> out;
    std::uint64_t cached = 0ULL;
    bool done = false;
    while (!done && std::chrono::steady_clock::now() < deadline) {
      for (auto &ev : eng.poll_events(20ms)) {
        require(ev.request_id == id, "unexpected request_id in Stage 7B test");
        if (ev.kind == EventKind::failed) {
          throw std::runtime_error("Stage 7B engine test failed: " + ev.error);
        }
        if (ev.kind == EventKind::tokens) {
          out.insert(out.end(), ev.tokens.begin(), ev.tokens.end());
        } else {
          if (ev.request_stats.has_value()) {
            cached = ev.request_stats->prefix_restored_tokens;
          }
          done = true;
        }
      }
    }
    require(done && !out.empty(), "Stage 7B engine request timed out/empty");
    return {std::move(out), cached};
  };

  auto make_opts = [&]() {
    LoadOptions opts;
    opts.model_dir = (dir / "source").string();
    opts.max_context = 1024U;
    opts.ple_residency = "resident";
    opts.kv_accel_mode = KvAccelMode::off;
    opts.path_overrides["prefix_cache_bytes"] = std::to_string(64ULL << 20);
    opts.path_overrides["artifact"] = (dir / "model.miv").string();
    opts.path_overrides["kernel_directory"] = libs;
    return opts;
  };
  std::vector<std::int32_t> ep(128U);
  for (std::size_t i = 0; i < ep.size(); ++i) {
    ep[i] = static_cast<std::int32_t>((i * 13U + 7U) % 50U + 8U);
  }
  std::vector<std::int32_t> ep2 = ep;
  ep2.push_back(22);
  ep2.push_back(23);

  std::vector<std::int32_t> ref_toks;
  {
    EnvGuard g_force("OMLX_M5_Q4_S10_STAGE7B_FORCE_FOR_TEST", "1");
    EnvGuard g_ms("OMLX_M5_Q4_S10_IDLE_SCRATCH_RELEASE_MS", "200");
    EnvGuard g_dis("OMLX_M5_DISABLE_Q4_S10_IDLE_SCRATCH_RELEASE", "1");
    auto eng_off = Engine::create(make_opts());
    (void)run_engine_req(*eng_off, ep, 1, /*pin=*/true);
    std::this_thread::sleep_for(400ms);
    auto [toks, _] = run_engine_req(*eng_off, ep2, 4);
    ref_toks = std::move(toks);
    eng_off->shutdown();
  }
  {
    EnvGuard g_force("OMLX_M5_Q4_S10_STAGE7B_FORCE_FOR_TEST", "1");
    EnvGuard g_ms("OMLX_M5_Q4_S10_IDLE_SCRATCH_RELEASE_MS", "200");
    EnvGuard g_dis("OMLX_M5_DISABLE_Q4_S10_IDLE_SCRATCH_RELEASE", nullptr);
    auto eng_on = Engine::create(make_opts());
    (void)run_engine_req(*eng_on, ep, 1, /*pin=*/true);
    const std::uint64_t mem_peak = eng_on->resident_memory_bytes();
    std::this_thread::sleep_for(450ms);
    const std::uint64_t mem_idle = eng_on->resident_memory_bytes();
    require(mem_idle < mem_peak,
            "Stage 7B 200ms idle timer must reduce resident_memory_bytes");
    auto [toks, cached] = run_engine_req(*eng_on, ep2, 4);
    require(cached > 0ULL,
            "Stage 7B idle scratch release must preserve warm prefix cache");
    require(toks == ref_toks,
            "Stage 7B engine post-idle tokens must match OFF 0-bit identically");
    eng_on->shutdown();
  }

  // Part 3: Model gate — non-35B fixture without FORCE_FOR_TEST must NOT release.
  {
    EnvGuard g_force("OMLX_M5_Q4_S10_STAGE7B_FORCE_FOR_TEST", nullptr);
    EnvGuard g_ms("OMLX_M5_Q4_S10_IDLE_SCRATCH_RELEASE_MS", "200");
    EnvGuard g_dis("OMLX_M5_DISABLE_Q4_S10_IDLE_SCRATCH_RELEASE", nullptr);
    auto catalog = build_qwen_layer_catalog(artifact, cfg, max_ctx);
    auto plan =
        plan_model_materialization(artifact, ctx, {.ple_residency = "resident"});
    auto weights = materialize_model(artifact, std::move(plan), ctx);
    QwenForward fwd(ctx, weights, catalog, cfg, max_ctx, libs, {}, false, true);
    if (!(cfg.hidden_size == 2048 && cfg.num_experts == 256)) {
      const std::uint64_t freed = fwd.release_idle_scratch(true, 64U);
      require(freed == 0ULL && !fwd.is_scratch_released(),
              "Stage 7B model gate must not release scratch on non-35B model");
    }
  }
}

void test_stage7b_mmap_ple_layer0_overlap_parity(
    const std::filesystem::path &dir, const char *libs) {
  struct EnvGuard {
    const char *key;
    std::optional<std::string> prev;
    EnvGuard(const char *k, const char *val) : key(k) {
      if (const char *old = std::getenv(k)) {
        prev = std::string(old);
      }
      if (val != nullptr) {
        setenv(k, val, 1);
      } else {
        unsetenv(k);
      }
    }
    ~EnvGuard() {
      if (prev.has_value()) {
        setenv(key, prev->c_str(), 1);
      } else {
        unsetenv(key);
      }
    }
  };

  EnvGuard g_force("OMLX_M5_Q4_S10_STAGE7B_FORCE_FOR_TEST", "1");
  auto ctx = MetalContext::create();
  auto artifact = ArtifactModel::open(dir / "model.miv", true);
  auto cfg = load_qwen_model_config(dir / "source/config.json");
  reconcile_qwen_config_with_artifact(cfg, artifact);
  const std::uint32_t max_ctx = 512U;
  auto catalog = build_qwen_layer_catalog(artifact, cfg, max_ctx);
  auto plan =
      plan_model_materialization(artifact, ctx, {.ple_residency = "mmap"});
  auto weights = materialize_model(artifact, std::move(plan), ctx);

  std::vector<std::uint32_t> prompt(160U);
  for (std::size_t i = 0; i < prompt.size(); ++i) {
    prompt[i] = static_cast<std::uint32_t>((i * 17U + 3U) % 50U + 8U);
  }
  const auto chunk0 = std::span<const std::uint32_t>(prompt).subspan(0, 96);
  const auto chunk1 = std::span<const std::uint32_t>(prompt).subspan(96, 64);
  const GpuSamplingOptions samp{.temperature = 0.0F, .top_k = 1U, .top_p = 1.0F};

  std::uint32_t tok_on = 0U;
  std::vector<std::byte> logits_on;
  {
    EnvGuard g_dis("OMLX_M5_DISABLE_Q4_S10_PLE_LAYER0_PREFETCH", nullptr);
    QwenForward prog_on(ctx, weights, catalog, cfg, max_ctx, libs, {}, false,
                        true);
    prog_on.set_next_ple_prefetch_hint(chunk0, chunk1);
    (void)prog_on.run_trunk(chunk0, true);
    tok_on = prog_on.run(chunk1, samp, false, true).token;
    logits_on = prog_on.read_last_logits_bf16();
    require(prog_on.ple_layer0_overlap_chunks() >= 2ULL,
            "Stage 7B mmap PLE Layer-0 overlap must engage on both chunks");
  }

  std::uint32_t tok_off = 0U;
  std::vector<std::byte> logits_off;
  {
    EnvGuard g_dis("OMLX_M5_DISABLE_Q4_S10_PLE_LAYER0_PREFETCH", "1");
    QwenForward prog_off(ctx, weights, catalog, cfg, max_ctx, libs, {}, false,
                         true);
    (void)prog_off.run_trunk(chunk0, true);
    tok_off = prog_off.run(chunk1, samp, false, true).token;
    logits_off = prog_off.read_last_logits_bf16();
    require(prog_off.ple_layer0_overlap_chunks() == 0ULL,
            "Stage 7B OFF must not use mmap PLE Layer-0 overlap");
  }

  require(tok_on == tok_off,
          "Stage 7B mmap PLE Layer-0 overlap token mismatch");
  require(logits_on == logits_off,
          "Stage 7B mmap PLE Layer-0 overlap logits must be 0-bit identical");
}
} // namespace
int main(int argc, char **argv) {
  try {
    require(argc == 3, "expected model and kernel directories");
    {
      auto ctx = MetalContext::create();
      auto artifact = ArtifactModel::open(std::filesystem::path(argv[1]) / "model.miv", true);
      const auto mmap_plan =
          plan_model_materialization(artifact, ctx, {.ple_residency = "mmap"});
      const auto res_plan =
          plan_model_materialization(artifact, ctx, {.ple_residency = "resident"});
      require(res_plan.resident_bytes > mmap_plan.resident_bytes,
              "expected resident PLE plan to exceed mmap plan");
      const auto auto_hi = plan_model_materialization(
          artifact, ctx,
          {.ple_residency = "auto",
           .physical_memory_override_bytes = 256ULL << 30});
      require(auto_hi.resident_bytes == res_plan.resident_bytes,
              "expected auto residency on 256 GiB host to select resident");
      const auto auto_budget = plan_model_materialization(
          artifact, ctx,
          {.ple_residency = "auto",
           .memory_budget_bytes = mmap_plan.resident_bytes + 256ULL,
           .physical_memory_override_bytes = 256ULL << 30});
      require(auto_budget.resident_bytes == mmap_plan.resident_bytes,
              "expected auto residency with tight memory budget to fall back to mmap");
    }
    require(exercise(argv[1], argv[2], "mmap") ==
                exercise(argv[1], argv[2], "resident"),
            "SSD and resident logits differ");
    exercise_qwen4_512k_1m_memory_plan();
    exercise_ring_wraparound_rollback(argv[1], argv[2]);
    exercise_qwen4_kvmem_actkv_engine(argv[1], argv[2]);
    exercise_qwen4_packed_mtp(argv[1], argv[2]);
    exercise_qwen4_engine_b1_and_disable_packed_fallback(argv[1], argv[2]);
    exercise_wsc_mmap_packed_ple_and_uma_ledger(argv[1], argv[2]);
    exercise_qwen4_sparse_nvme_restore_exact(argv[1], argv[2]);
    test_stage7b_idle_scratch_release_and_wake(argv[1], argv[2]);
    test_stage7b_mmap_ple_layer0_overlap_parity(argv[1], argv[2]);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
