#include "omlx_m5/engine.h"
#include "omlx_m5/mtp_forward.h"
#include "omlx_m5/qwen_forward.h"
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
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
