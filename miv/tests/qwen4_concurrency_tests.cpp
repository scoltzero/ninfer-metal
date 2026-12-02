#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "omlx_m5/engine.h"
#include "omlx_m5/metal.h"
#include "omlx_m5/mtp_forward.h"
#include "omlx_m5/qwen_forward.h"
#include "../src/native_backend.h"
#include "../src/spec_controller.h"

using namespace omlx::m5;
using namespace std::chrono_literals;

namespace {

void require(bool value, const std::string &why) {
  if (!value)
    throw std::runtime_error(why);
}

LoadOptions make_options(
    const std::filesystem::path &fixture_dir,
    const std::filesystem::path &libraries, int concurrency, bool use_mtp,
    const std::string &ple_residency, std::uint64_t prefix_cache_bytes = 0ULL,
    const std::string &kv_dtype = "bf16",
    const std::string &sampling_contract = "position_coupled_v1",
    PrefillLinearMode linear_mode = PrefillLinearMode::BFloat16,
    bool rolling_prefix = false) {
  LoadOptions o;
  o.model_dir = (fixture_dir / "source").string();
  o.max_context = 1024;
  o.max_concurrency = concurrency;
  o.ple_residency = ple_residency;
  o.kv_dtype = kv_dtype;
  o.sampling_contract = sampling_contract;
  o.prefill_linear_mode = linear_mode;
  o.speculative.backend =
      use_mtp ? SpeculativeBackend::mtp : SpeculativeBackend::none;
  o.path_overrides["artifact"] = (fixture_dir / "model.miv").string();
  o.path_overrides["qwen_ar_metallib"] =
      (libraries / "omlx_m5_qwen_ar.metallib").string();
  if (concurrency >= 2)
    o.path_overrides["batch_mode"] = "on";
  if (prefix_cache_bytes > 0ULL)
    o.path_overrides["prefix_cache_bytes"] = std::to_string(prefix_cache_bytes);
  if (rolling_prefix)
    o.path_overrides["rolling_prefix_cache"] = "on";
  return o;
}

SubmitRequest make_request(std::uint32_t seed, std::size_t length,
                           std::int32_t generated) {
  SubmitRequest r;
  r.prompt_tokens.reserve(length);
  for (std::size_t i = 0; i < length; ++i) {
    // Keep token IDs within synthetic vocab (128) and avoid EOS (7) on every
    // position so multi-token n-gram PLE histories exercise non-reset states.
    std::uint32_t tok = (37U * std::uint32_t(i) + seed * 13U + 1U) % 128U;
    if (tok == 7U && (i % 19U) != 11U)
      tok = 8U;
    r.prompt_tokens.push_back(std::int32_t(tok));
  }
  r.max_new_tokens = generated;
  r.sampling.temperature = 0.0F;
  r.sampling.top_k = 1;
  r.sampling.top_p = 1.0F;
  r.sampling.seed = seed;
  return r;
}

struct CollectedResult {
  std::vector<std::int32_t> tokens;
  EventKind terminal = EventKind::tokens;
  std::string reason;
  std::string error;
};

std::map<std::uint64_t, CollectedResult>
collect(Engine &engine, const std::vector<std::uint64_t> &ids) {
  std::map<std::uint64_t, CollectedResult> out;
  const std::set<std::uint64_t> expected(ids.begin(), ids.end());
  const auto deadline = std::chrono::steady_clock::now() + 120s;
  while (std::chrono::steady_clock::now() < deadline) {
    for (const auto &ev : engine.poll_events(20ms)) {
      require(expected.contains(ev.request_id), "unexpected foreign event");
      auto &row = out[ev.request_id];
      if (ev.kind == EventKind::tokens) {
        row.tokens.insert(row.tokens.end(), ev.tokens.begin(), ev.tokens.end());
      } else {
        require(row.terminal == EventKind::tokens, "duplicate terminal event");
        row.terminal = ev.kind;
        row.reason = ev.finish_reason;
        row.error = ev.error;
      }
    }
    if (out.size() == ids.size()) {
      bool all_done = true;
      for (auto id : ids)
        all_done &= (out.at(id).terminal != EventKind::tokens);
      if (all_done)
        return out;
    }
  }
  throw std::runtime_error("Engine request timeout");
}

void test_delegated_prefill_and_packed_batch_gate(
    const std::filesystem::path &fixture_dir,
    const std::filesystem::path &libraries, const char *ple_mode) {
  auto ctx = MetalContext::create();
  auto artifact = ArtifactModel::open(fixture_dir / "model.miv", true);
  auto cfg = load_qwen_model_config(fixture_dir / "source/config.json");
  reconcile_qwen_config_with_artifact(cfg, artifact);
  require(cfg.is_qwen4_exp, "expected qwen4_exp test fixture");

  constexpr std::uint32_t kMaxCtx = 1024U;
  auto catalog = build_qwen_layer_catalog(artifact, cfg, kMaxCtx);
  auto plan = plan_model_materialization(
      artifact, ctx, {.ple_residency = std::string(ple_mode)});
  auto weights = materialize_model(artifact, std::move(plan), ctx);

  // Primary slot with shared KV pool, plus secondary slot sharing primary
  // (workspace_rows_ = 16).
  QwenForward primary(ctx, weights, catalog, cfg, kMaxCtx, libraries, {}, false,
                      true, false, std::nullopt, true, false, std::nullopt,
                      LinearNumericPolicy::RowExactPortableV1,
                      SamplingContract::PositionCoupledV1,
                      AttentionNumericPolicy::RowExactV1, false, "bf16", nullptr,
                      false, 64U);
  QwenForward secondary(ctx, weights, catalog, cfg, kMaxCtx, libraries, {},
                        false, true, false, std::nullopt, true, false,
                        std::nullopt, LinearNumericPolicy::RowExactPortableV1,
                        SamplingContract::PositionCoupledV1,
                        AttentionNumericPolicy::RowExactV1, false, "bf16",
                        &primary, false, 0U);
  require(secondary.memory_plan().workspace_rows == 16U,
          "expected secondary slot to use 16-row local scratch");

  const GpuSamplingOptions samp{
      .temperature = 0.0F,
      .top_k = 1U,
      .top_p = 1.0F,
      .seed = 42ULL,
      .contract = SamplingContract::PositionCoupledV1,
  };

  // 1. Direct run_packed_batch / run_packed_batch_and_sample MUST reject
  // qwen4_exp cleanly with invalid_argument (never std::out_of_range map::at).
  {
    const std::array<std::uint32_t, 4> s0{1U, 2U, 3U, 4U};
    const std::array<std::uint32_t, 4> s1{5U, 6U, 8U, 9U};
    const std::array<PackedSlotSlice, 2> slices{{
        {.slot_program = &primary,
         .slot_index = 0U,
         .tokens = s0,
         .sampling = samp,
         .verify = false},
        {.slot_program = &secondary,
         .slot_index = 1U,
         .tokens = s1,
         .sampling = samp,
         .verify = false},
    }};
    bool caught_packed = false;
    try {
      (void)primary.run_packed_batch(slices, true, true);
    } catch (const std::invalid_argument &) {
      caught_packed = true;
    }
    require(caught_packed,
            "run_packed_batch on qwen4_exp must throw std::invalid_argument");

    bool caught_fused = false;
    try {
      (void)primary.run_packed_batch_and_sample(slices, true);
    } catch (const std::invalid_argument &) {
      caught_fused = true;
    }
    require(caught_fused, "run_packed_batch_and_sample on qwen4_exp must throw "
                          "std::invalid_argument");
  }

  // 2. Delegated prefill on secondary slot (> 16 tokens, across run_trunk +
  // run + follow-up decode) must match primary slot oracle identically.
  std::vector<std::uint32_t> prompt_a;
  std::vector<std::uint32_t> prompt_b;
  for (std::uint32_t i = 0; i < 64U; ++i) {
    prompt_a.push_back((17U * i + 3U) % 128U);
    prompt_b.push_back((29U * i + 11U) % 128U);
  }
  const auto chunk_b0 = std::span(prompt_b).subspan(0U, 40U);
  const auto chunk_b1 = std::span(prompt_b).subspan(40U, 24U);

  // Oracle on primary alone for prompt_b.
  primary.reset();
  (void)primary.run_trunk(chunk_b0, true);
  const auto oracle_b_pf = primary.run(chunk_b1, samp, false, true);
  const auto oracle_b_logits = primary.read_last_logits_bf16();
  const std::array<std::uint32_t, 1> dec_b0{oracle_b_pf.token};
  const auto oracle_b_dec1 = primary.run(dec_b0, samp, false, true);
  const std::array<std::uint32_t, 1> dec_b1{oracle_b_dec1.token};
  const auto oracle_b_dec2 = primary.run(dec_b1, samp, false, true);

  // Oracle on primary alone for prompt_a.
  primary.reset();
  const auto oracle_a_pf = primary.run(prompt_a, samp, false, true);
  const std::array<std::uint32_t, 1> dec_a0{oracle_a_pf.token};
  const auto oracle_a_dec1 = primary.run(dec_a0, samp, false, true);

  // Now interleave primary (prompt_a) and secondary (prompt_b delegated > 16).
  primary.reset();
  secondary.reset();
  const auto live_a_pf = primary.run(prompt_a, samp, false, true);
  (void)secondary.run_trunk(chunk_b0, true);
  const std::array<std::uint32_t, 1> live_a_in{live_a_pf.token};
  const auto live_a_dec1 = primary.run(live_a_in, samp, false, true);
  const auto live_b_pf = secondary.run(chunk_b1, samp, false, true);
  const auto live_b_logits = secondary.read_last_logits_bf16();
  const std::array<std::uint32_t, 1> live_b_in0{live_b_pf.token};
  const auto live_b_dec1 = secondary.run(live_b_in0, samp, false, true);
  const std::array<std::uint32_t, 1> live_b_in1{live_b_dec1.token};
  const auto live_b_dec2 = secondary.run(live_b_in1, samp, false, true);

  require(live_a_pf.token == oracle_a_pf.token &&
              live_a_dec1.token == oracle_a_dec1.token,
          std::string("primary slot drifted during secondary delegated "
                      "prefill (ple=") +
              ple_mode + ")");
  require(live_b_pf.token == oracle_b_pf.token &&
              live_b_dec1.token == oracle_b_dec1.token &&
              live_b_dec2.token == oracle_b_dec2.token,
          std::string("secondary delegated prefill diverged from oracle (ple=") +
              ple_mode + ")");
  require(live_b_logits == oracle_b_logits,
          std::string("secondary delegated last_logits differed (ple=") +
              ple_mode + ")");
}

void test_direct_advance_batch_safe(const std::filesystem::path &fixture_dir,
                                    const std::filesystem::path &libraries) {
  auto serial_opts =
      make_options(fixture_dir, libraries, 1, /*use_mtp=*/true, "resident");
  auto serial = Engine::create(serial_opts);

  std::vector<SubmitRequest> reqs = {
      make_request(101U, 40U, 6),
      make_request(102U, 48U, 6),
      make_request(103U, 56U, 6),
      make_request(104U, 64U, 6),
  };
  std::vector<std::vector<std::int32_t>> oracle;
  for (const auto &r : reqs) {
    const auto id = serial->submit(r);
    const auto res = collect(*serial, {id}).at(id);
    require(res.terminal == EventKind::finished,
            "serial oracle failed: " + res.error);
    oracle.push_back(res.tokens);
  }
  serial->shutdown();

  // Directly drive NativeBackend::advance_batch() with B=4 and batch_mode=on.
  auto batch_opts =
      make_options(fixture_dir, libraries, 4, /*use_mtp=*/true, "resident");
  detail::NativeBackend backend(batch_opts);
  backend.bind_owner(std::this_thread::get_id());
  require(!backend.batch_enabled(),
          "qwen4_exp NativeBackend::batch_enabled() must be false");

  std::vector<std::vector<std::int32_t>> outputs(reqs.size());
  std::vector<std::unique_ptr<detail::BackendTask>> tasks;
  for (std::size_t i = 0; i < reqs.size(); ++i) {
    auto cancel = std::make_shared<std::atomic<bool>>(false);
    tasks.push_back(backend.start(
        reqs[i], cancel, [&, i](std::vector<std::int32_t> toks) {
          outputs[i].insert(outputs[i].end(), toks.begin(), toks.end());
        }));
  }
  std::vector<bool> done(reqs.size(), false);
  for (int iter = 0; iter < 128; ++iter) {
    std::vector<detail::BackendTask *> active;
    std::vector<std::size_t> active_idx;
    for (std::size_t i = 0; i < tasks.size(); ++i) {
      if (!done[i]) {
        active.push_back(tasks[i].get());
        active_idx.push_back(i);
      }
    }
    if (active.empty())
      break;
    auto outcomes = backend.advance_batch(active);
    require(outcomes.size() == active.size(),
            "advance_batch outcome size mismatch");
    for (std::size_t k = 0; k < outcomes.size(); ++k) {
      if (outcomes[k].has_value()) {
        require(outcomes[k]->kind == EventKind::finished,
                "direct advance_batch failed on qwen4_exp: " +
                    outcomes[k]->error);
        done[active_idx[k]] = true;
        tasks[active_idx[k]].reset();
      }
    }
  }
  for (std::size_t i = 0; i < reqs.size(); ++i) {
    require(done[i], "direct advance_batch task did not complete");
    require(outputs[i] == oracle[i],
            "direct advance_batch output diverged from serial oracle on slot " +
                std::to_string(i));
  }
  StatsReport st{};
  backend.populate_stats(st);
  require(st.packed_batch_calls == 0U,
          "qwen4_exp must never record packed_batch_calls");
}

void test_engine_concurrency_matrix(const std::filesystem::path &fixture_dir,
                                    const std::filesystem::path &libraries,
                                    bool use_mtp, const std::string &ple_mode) {
  // Include prompts spanning multiple 256-token chunks (up to 512 tokens,
  // matching the M5 Ultra B=4 repro!) plus a short prompt on slot 0 to force
  // slot 0 MTP decode interleaved with slots 1..3 delegated prefill!
  std::vector<SubmitRequest> reqs = {
      make_request(201U, 12U, 10),  // short -> reaches decode/MTP first on slot 0
      make_request(202U, 512U, 6),  // multi-chunk (256+256) delegated prefill
      make_request(203U, 300U, 6),  // multi-chunk (256+44) delegated prefill
      make_request(204U, 512U, 6),  // multi-chunk (256+256) delegated prefill
  };

  auto serial_opts =
      make_options(fixture_dir, libraries, 1, use_mtp, ple_mode, 64ULL << 20);
  auto serial = Engine::create(serial_opts);
  const auto serial_stats_init = serial->stats();

  std::vector<std::vector<std::int32_t>> oracle;
  for (const auto &r : reqs) {
    const auto id = serial->submit(r);
    const auto res = collect(*serial, {id}).at(id);
    require(res.terminal == EventKind::finished,
            "serial engine failed: " + res.error);
    oracle.push_back(res.tokens);
  }
  serial->shutdown();

  auto conc_opts =
      make_options(fixture_dir, libraries, 4, use_mtp, ple_mode, 64ULL << 20);
  auto conc = Engine::create(conc_opts);
  const auto conc_stats_init = conc->stats();

  // Verify PLE table is shared across slots (zero multi-slot duplication).
  require(conc_stats_init.ple_table_bytes == serial_stats_init.ple_table_bytes,
          "PLE table_bytes must not duplicate with max_concurrency=4");
  require(conc_stats_init.ple_resident_bytes ==
              serial_stats_init.ple_resident_bytes,
          "PLE resident_bytes must not duplicate with max_concurrency=4");
  require(conc_stats_init.ple_residency_effective == ple_mode,
          "unexpected PLE residency mode");

  std::vector<std::uint64_t> ids;
  for (const auto &r : reqs)
    ids.push_back(conc->submit(r));
  const auto results = collect(*conc, ids);
  for (std::size_t i = 0; i < reqs.size(); ++i) {
    const auto &row = results.at(ids[i]);
    require(row.terminal == EventKind::finished,
            "concurrent qwen4_exp request " + std::to_string(i) +
                " failed (mtp=" + std::to_string(use_mtp) +
                ", ple=" + ple_mode + "): " + row.error);
    require(row.tokens == oracle[i],
            "concurrent qwen4_exp request " + std::to_string(i) +
                " diverged from serial oracle (mtp=" + std::to_string(use_mtp) +
                ", ple=" + ple_mode + ")");
  }

  // Re-submit identical prompts to exercise prefix-cache reuse (including
  // seal_post_verify_frontier on MTP) across all 4 slots.
  std::vector<std::uint64_t> reuse_ids;
  for (const auto &r : reqs)
    reuse_ids.push_back(conc->submit(r));
  const auto reuse_results = collect(*conc, reuse_ids);
  for (std::size_t i = 0; i < reqs.size(); ++i) {
    const auto &row = reuse_results.at(reuse_ids[i]);
    require(row.terminal == EventKind::finished,
            "prefix-reused qwen4_exp request " + std::to_string(i) +
                " failed: " + row.error);
    require(row.tokens == oracle[i],
            "prefix-reused qwen4_exp request " + std::to_string(i) +
                " diverged from serial oracle");
  }

  const auto final_stats = conc->stats();
  require(final_stats.packed_batch_calls == 0U,
          "qwen4_exp must not execute packed_batch_calls");
  if (use_mtp) {
    require(final_stats.spec_rounds > 0U,
            "expected MTP spec_rounds > 0 on concurrent qwen4_exp");
  }
  conc->shutdown();
}

void test_miv_default_toml_b4_512_affine4_and_controls(
    const std::filesystem::path &fixture_dir,
    const std::filesystem::path &libraries) {
  // Mirrors MIV.app default ninfer-metal.toml:
  // max_concurrency=4, kv_dtype=affine4_g128, rolling_prefix_cache=true,
  // prefix_cache, speculative=auto(mtp), batch_mode=on, plus 512-tok x 4
  // simultaneous requests, stochastic sampling, repetition penalty (exercising
  // secondary.last_logits_row()), and a 5th queued request reusing a slot.
  std::vector<SubmitRequest> reqs = {
      make_request(301U, 512U, 6),
      make_request(302U, 512U, 6),
      make_request(303U, 512U, 6),
      make_request(304U, 512U, 6),
      make_request(305U, 100U, 5),
  };
  // Request 1 (secondary slot): stochastic top-k/top-p sampling.
  reqs[1].sampling = {.temperature = 0.7F, .top_p = 0.9F, .top_k = 16, .seed = 777};
  // Request 2 (secondary slot): repetition penalty (uses controlled_sampler on
  // secondary slot's last_logits_row after delegated prefill).
  reqs[2].sampling = {.temperature = 0.0F,
                      .top_p = 1.0F,
                      .top_k = 1,
                      .seed = 888,
                      .repetition_penalty = 1.15F};

  auto serial_opts = make_options(fixture_dir, libraries, 1, /*use_mtp=*/true,
                                  "resident", 64ULL << 20, "affine4_g128",
                                  "position_coupled_v1", PrefillLinearMode::BFloat16,
                                  /*rolling_prefix=*/true);
  auto serial = Engine::create(serial_opts);
  std::vector<std::vector<std::int32_t>> oracle;
  for (const auto &r : reqs) {
    const auto id = serial->submit(r);
    const auto res = collect(*serial, {id}).at(id);
    require(res.terminal == EventKind::finished,
            "affine4 serial oracle failed: " + res.error);
    oracle.push_back(res.tokens);
  }
  serial->shutdown();

  for (const auto lin_mode :
       {PrefillLinearMode::BFloat16, PrefillLinearMode::W4A8}) {
    auto conc_opts = make_options(fixture_dir, libraries, 4, /*use_mtp=*/true,
                                  "resident", 64ULL << 20, "affine4_g128",
                                  "position_coupled_v1", lin_mode,
                                  /*rolling_prefix=*/true);
    auto conc = Engine::create(conc_opts);
    std::vector<std::uint64_t> ids;
    for (const auto &r : reqs)
      ids.push_back(conc->submit(r));
    const auto results = collect(*conc, ids);
    for (std::size_t i = 0; i < reqs.size(); ++i) {
      const auto &row = results.at(ids[i]);
      require(row.terminal == EventKind::finished,
              "affine4 B=4 request " + std::to_string(i) +
                  " failed: " + row.error);
      if (lin_mode == PrefillLinearMode::BFloat16) {
        require(row.tokens == oracle[i],
                "affine4 B=4 request " + std::to_string(i) +
                    " diverged from serial oracle");
      } else {
        require(row.tokens.size() == std::size_t(reqs[i].max_new_tokens),
                "w4a8 B=4 request token count mismatch");
      }
    }
    require(conc->stats().packed_batch_calls == 0U,
            "affine4 qwen4_exp must not execute packed_batch_calls");
    conc->shutdown();
  }

  // LegacyRejectionV1 sampling contract with B=2 delegated prefill.
  auto leg_serial_opts = make_options(
      fixture_dir, libraries, 1, /*use_mtp=*/false, "resident", 0ULL, "bf16",
      "legacy_rejection_v1");
  auto leg_conc_opts = make_options(
      fixture_dir, libraries, 2, /*use_mtp=*/false, "resident", 0ULL, "bf16",
      "legacy_rejection_v1");
  std::vector<SubmitRequest> leg_reqs = {make_request(401U, 48U, 4),
                                         make_request(402U, 64U, 4)};
  auto leg_s = Engine::create(leg_serial_opts);
  std::vector<std::vector<std::int32_t>> leg_oracle;
  for (const auto &r : leg_reqs) {
    const auto id = leg_s->submit(r);
    const auto res = collect(*leg_s, {id}).at(id);
    require(res.terminal == EventKind::finished,
            "legacy serial failed: " + res.error);
    leg_oracle.push_back(res.tokens);
  }
  leg_s->shutdown();

  auto leg_c = Engine::create(leg_conc_opts);
  std::vector<std::uint64_t> leg_ids;
  for (const auto &r : leg_reqs)
    leg_ids.push_back(leg_c->submit(r));
  const auto leg_res = collect(*leg_c, leg_ids);
  for (std::size_t i = 0; i < leg_reqs.size(); ++i) {
    const auto &row = leg_res.at(leg_ids[i]);
    require(row.terminal == EventKind::finished && row.tokens == leg_oracle[i],
            "legacy_rejection_v1 B=2 qwen4_exp diverged: " + row.error);
  }
  leg_c->shutdown();
}

struct ScopedEnv {
  std::string key;
  std::optional<std::string> prev;
  ScopedEnv(std::string k, const char *val) : key(std::move(k)) {
    if (const char *old = std::getenv(key.c_str()))
      prev = old;
    if (val)
      ::setenv(key.c_str(), val, 1);
    else
      ::unsetenv(key.c_str());
  }
  ~ScopedEnv() {
    if (prev.has_value())
      ::setenv(key.c_str(), prev->c_str(), 1);
    else
      ::unsetenv(key.c_str());
  }
};

// Wave 2B: Verify resident PLE unlocks 2-slot async AR, 2-slot async prefill +
// real trunk-only run_trunk(), async verify (with capacity=5 profile), and
// T=1 t_domain under speculative_enabled=true, while mmap PLE stays strictly
// synchronous.
void test_wave2b_async_pipes_cap5_and_tdom(
    const std::filesystem::path &fixture_dir,
    const std::filesystem::path &libraries) {
  auto context = MetalContext::create();
  auto config = load_qwen_model_config(fixture_dir / "source/config.json");
  auto artifact = ArtifactModel::open(fixture_dir / "model.miv", true);
  reconcile_qwen_config_with_artifact(config, artifact);
  const auto layers = build_qwen_layer_catalog(artifact, config, 512U);

  const auto make_weights = [&](const std::string &residency) {
    auto mat = plan_model_materialization(
        artifact, context,
        {.components = {ModelComponent::text},
         .require_verified_payload = false,
         .ple_residency = residency});
    return materialize_model(artifact, std::move(mat), context);
  };

  auto resident_weights = make_weights("resident");
  auto mmap_weights = make_weights("mmap");

  const GpuSamplingOptions greedy{
      .temperature = 0.0F,
      .top_k = 1U,
      .top_p = 1.0F,
      .seed = 42U,
      .stream = 0U,
      .contract = SamplingContract::PositionCoupledV1,
  };

  // 1) Resident AR: async 2-slot AR pipeline + async 2-slot prefill + real run_trunk().
  {
    QwenForward sync_oracle(
        context, resident_weights, layers, config, 512, libraries, {}, false,
        false, false, std::nullopt, true, false, std::nullopt,
        LinearNumericPolicy::RowExactPortableV1,
        SamplingContract::PositionCoupledV1);
    QwenForward async_prog(
        context, resident_weights, layers, config, 512, libraries, {}, false,
        false, false, std::nullopt, true, false, std::nullopt,
        LinearNumericPolicy::RowExactPortableV1,
        SamplingContract::PositionCoupledV1);

    const bool icb_ok = context.capabilities().profile.compute_icb_eligible;
    require(async_prog.can_pipeline_ar(greedy) == icb_ok,
            "qwen4_exp resident PLE can_pipeline_ar mismatch");
    require(async_prog.can_pipeline_prefill(64) == icb_ok,
            "qwen4_exp resident PLE can_pipeline_prefill mismatch");

    // Compare 2x64 async prefill + 16 final prompt + 6 async AR decode steps
    // against synchronous run() oracle.
    std::vector<std::uint32_t> prompt(144);
    for (std::size_t i = 0; i < prompt.size(); ++i)
      prompt[i] = std::uint32_t((i * 19U + 5U) % std::uint32_t(config.vocab_size));

    auto o_pf0 = sync_oracle.run(std::span(prompt).subspan(0, 64), greedy);
    auto o_pf1 = sync_oracle.run(std::span(prompt).subspan(64, 64), greedy);
    auto o_last = sync_oracle.run(std::span(prompt).subspan(128, 16), greedy);
    std::vector<std::uint32_t> oracle_toks{o_last.token};
    for (int s = 0; s < 6; ++s) {
      const std::array<std::uint32_t, 1> tok{oracle_toks.back()};
      oracle_toks.push_back(sync_oracle.run(tok, greedy).token);
    }

    if (icb_ok) {
      auto pf0 = async_prog.enqueue_prefill_step(std::span(prompt).subspan(0, 64));
      auto pf1 = async_prog.enqueue_prefill_step(std::span(prompt).subspan(64, 64));
      auto r_pf0 = async_prog.finish_prefill_step(std::move(pf0));
      auto r_pf1 = async_prog.finish_prefill_step(std::move(pf1));
      require(r_pf0.host_read_bytes == 0U && r_pf1.host_read_bytes == 0U,
              "async prefill steps should not read back logits");
      require(r_pf0.submission.dispatch_count < o_pf0.submission.dispatch_count &&
                  r_pf1.submission.dispatch_count < o_pf1.submission.dispatch_count,
              "qwen4_exp trunk-only prefill_pipe_ should skip lm_head + sample");

      auto a_last = async_prog.run(std::span(prompt).subspan(128, 16), greedy);
      require(a_last.token == oracle_toks[0],
              "async prefill first token diverged from sync oracle");

      std::vector<std::uint32_t> async_toks{a_last.token};
      auto inflight = async_prog.enqueue_ar_step(greedy, true, async_toks.back());
      for (int s = 0; s < 6; ++s) {
        std::optional<QwenAsyncArStep> next;
        if (s + 1 < 6) {
          next = async_prog.enqueue_ar_step(greedy, false, 0U);
        }
        auto finished = async_prog.finish_ar_step(std::move(inflight));
        async_toks.push_back(finished.token);
        if (next.has_value())
          inflight = std::move(*next);
      }
      require(async_toks == oracle_toks,
              "qwen4_exp resident 2-slot async AR diverged from sync oracle");
    }

    // Verify synchronous run_trunk() skips lm_head (host_read_bytes == 0, fewer dispatches).
    async_prog.reset();
    auto trunk_res = async_prog.run_trunk(std::span(prompt).subspan(0, 64), true);
    require(trunk_res.host_read_bytes == 0U &&
                trunk_res.submission.dispatch_count <
                    o_pf0.submission.dispatch_count,
            "qwen4_exp resident run_trunk() fell back to run() with lm_head");
  }

  // 2) Resident Speculative: capacity=5 verify profile, async enqueue_verify,
  //    and T=1 t_domain active under speculative_enabled=true (without affecting M>=2).
  {
    ScopedEnv td_env("OMLX_M5_T_DOMAIN_DISPATCH", "1");
    QwenForward spec_prog(
        context, resident_weights, layers, config, 512, libraries, {}, false,
        true, false, std::nullopt, true, false, std::nullopt,
        LinearNumericPolicy::RowExactPortableV1,
        SamplingContract::PositionCoupledV1);
    const auto p5 = spec_prog.inspect_profile(5U, /*verify=*/true);
    require(p5.capacity == 5U,
            "qwen4_exp verify_profiles must include exact capacity=5, got " +
                std::to_string(p5.capacity));
    const auto sp5 = spec_prog.inspect_split_profile(5U, 256U, /*verify=*/true);
    require(sp5.capacity == 5U,
            "qwen4_exp split_verify_profiles must include exact capacity=5, got " +
                std::to_string(sp5.capacity));

    // Verify M>=2 verify profiles never use pretiled_qmv_t1.
    for (const auto &w : p5.weights) {
      require(w.family != "pretiled_qmv_t1",
              "M=5 verify profile must never enter pretiled_qmv_t1");
    }

    const bool icb_ok = context.capabilities().profile.compute_icb_eligible;
    require(spec_prog.can_enqueue_verify(4U) == icb_ok &&
                spec_prog.can_enqueue_verify(5U) == icb_ok,
            "qwen4_exp resident PLE can_enqueue_verify mismatch");

    if (icb_ok) {
      QwenForward sync_spec(
          context, resident_weights, layers, config, 512, libraries, {}, false,
          true, false, std::nullopt, true, false, std::nullopt,
          LinearNumericPolicy::RowExactPortableV1,
          SamplingContract::PositionCoupledV1);
      std::vector<std::uint32_t> seed_prompt{1, 2, 3, 4, 5, 6, 7, 8};
      (void)sync_spec.run(seed_prompt, greedy);
      (void)spec_prog.run(seed_prompt, greedy);

      const std::array<std::uint32_t, 5> ver_toks{9, 10, 11, 12, 13};
      (void)sync_spec.verify(ver_toks, greedy);
      const auto ref_logits = sync_spec.read_logits(5U);
      auto pend = spec_prog.enqueue_verify(ver_toks, greedy);
      auto ver_res = spec_prog.finish_verify(std::move(pend), 5U);
      require(ver_res.tokens == 5U, "async verify token count mismatch");
      const auto got_logits = spec_prog.read_logits(5U);
      require(got_logits == ref_logits,
              "qwen4_exp resident enqueue_verify diverged from sync verify");
      (void)sync_spec.commit_prefix(3U);
      (void)spec_prog.commit_prefix(3U);
    }
  }

  // 3) mmap PLE must stay strictly synchronous across AR, prefill, and verify.
  {
    QwenForward mmap_ar(
        context, mmap_weights, layers, config, 512, libraries, {}, false,
        false, false, std::nullopt, true, false, std::nullopt,
        LinearNumericPolicy::RowExactPortableV1,
        SamplingContract::PositionCoupledV1);
    require(!mmap_ar.can_pipeline_ar(greedy),
            "qwen4_exp mmap PLE must NOT enable async AR pipeline");
    require(!mmap_ar.can_pipeline_prefill(64),
            "qwen4_exp mmap PLE must NOT enable async prefill pipeline");

    QwenForward mmap_spec(
        context, mmap_weights, layers, config, 512, libraries, {}, false,
        true, false, std::nullopt, true, false, std::nullopt,
        LinearNumericPolicy::RowExactPortableV1,
        SamplingContract::PositionCoupledV1);
    require(!mmap_spec.can_enqueue_verify(4U),
            "qwen4_exp mmap PLE must NOT enable async verify pipeline");
  }

  // 4) Solo Engine MTP on resident qwen4_exp: exercises default max_draft_tokens=3,
  //    pipelined verify+select, and batched q4_stem against AR serial oracle.
  {
    auto ar_opts = make_options(fixture_dir, libraries, 1, /*use_mtp=*/false,
                                "resident");
    auto mtp_opts = make_options(fixture_dir, libraries, 1, /*use_mtp=*/true,
                                 "resident");
    auto ar_eng = Engine::create(ar_opts);
    auto mtp_eng = Engine::create(mtp_opts);
    require(mtp_eng->stats().max_draft_tokens ==
                MtpForward::kDefaultQwen4MaxDraftTokens,
            "qwen4_exp default MTP max_draft_tokens must be 3, got " +
                std::to_string(mtp_eng->stats().max_draft_tokens));
    const auto req = make_request(555U, 96U, 12);
    const auto ar_id = ar_eng->submit(req);
    const auto mtp_id = mtp_eng->submit(req);
    const auto ar_res = collect(*ar_eng, {ar_id}).at(ar_id);
    const auto mtp_res = collect(*mtp_eng, {mtp_id}).at(mtp_id);
    require(ar_res.terminal == EventKind::finished &&
                mtp_res.terminal == EventKind::finished,
            "Wave 2B solo resident AR/MTP failed");
    require(mtp_res.tokens == ar_res.tokens,
            "Wave 2B solo resident MTP (pipelined verify + batched q4_stem) "
            "diverged from async AR");
    ar_eng->shutdown();
    mtp_eng->shutdown();
  }
}

void test_wave2b_mtp_depth_spec_and_priming_plan() {
  // 1) MtpDepthController long-context transition regression (#21):
  //    Short-context t[0] (~25ms at pos=128) must NOT poison pos=2200 (~73ms)
  //    or pos=1900->2048 into prematurely triggering should_exit() when MTP
  //    still has healthy 50% / 34% acceptance.
  {
    MtpDepthController ctrl(3U, false);
    ctrl.on_new_request(128U);
    // Warmup starts at d=3 (max_depth=3); 3 zero-acceptance rounds drive p_eff(0) < 0.45
    // so t[0] gets sampled at 25ms.
    require(ctrl.select_depth(3U) == 3U, "warmup order mismatch");
    for (std::uint32_t step = 0U; step < 3U; ++step) {
      const std::uint32_t d = ctrl.select_depth(3U);
      ctrl.observe(d, 0U, 28.0 + 3.0 * double(d), true);
    }
    if (ctrl.select_depth(3U) == 0U) {
      ctrl.observe(0U, 0U, 25.0, true);
    }

    // Transition 128 -> 2200 (previously missed >= 8192 threshold!).
    ctrl.on_new_request(2200U);
    for (std::uint32_t r = 0U; r < 60U; ++r) {
      require(!ctrl.should_exit(),
              "MtpDepthController prematurely exited at pos=2200 round " +
                  std::to_string(r));
      const std::uint32_t d = ctrl.select_depth(3U);
      // Realistic pos=2200 timings (#21): d=0 ~69ms, d=1 ~73ms, d=2 ~80ms, d=3 ~81ms;
      // alternating 1/2 accepted -> ~1.5 tok/rd (+35% vs AR!).
      const std::uint32_t acc =
          (d == 0U) ? 0U : std::min<std::uint32_t>(d, (r % 2U == 0U) ? 1U : 2U);
      const double ms =
          (d == 0U) ? 69.0 : (d == 1U ? 73.0 : (d == 2U ? 80.0 : 81.0));
      ctrl.observe(d, acc, ms, true);
    }
    require(ctrl.select_depth(3U) >= 1U && !ctrl.should_exit(),
            "MtpDepthController must stay active on winning pos=2200 stream");

    // Transition 1900 -> 2048 (diff=148 < 1024, crossing QSA boundary):
    // stale t[0] from 1900 must still be cleared on new request!
    ctrl.on_new_request(1900U);
    ctrl.observe(1U, 0U, 58.0, true);
    ctrl.observe(0U, 0U, 55.0, true);
    ctrl.on_new_request(2048U);
    for (std::uint32_t r = 0U; r < 40U; ++r) {
      require(!ctrl.should_exit(),
              "MtpDepthController falsely exited across 1900->2048 transition");
      const std::uint32_t d = ctrl.select_depth(3U);
      const std::uint32_t acc = (d == 0U) ? 0U : 1U; // 50%+ gain on d=1 (1.5+ tok/rd)
      const double ms = (d == 0U) ? 69.0 : (73.0 + 3.0 * double(d - 1U));
      ctrl.observe(d, acc, ms, true);
    }

    // Mid-request stale t[0] refresh: if context crosses 2048 mid-generation
    // (no on_new_request()), stale t[0] (~25ms, t_age > 1000ms) must be
    // refreshed before permanently exiting, then resume d >= 1 when winning.
    {
      MtpDepthController mid_ctrl(3U, false);
      mid_ctrl.on_new_request(1900U);
      for (std::uint32_t step = 0U; step < 3U; ++step) {
        const std::uint32_t d = mid_ctrl.select_depth(3U);
        mid_ctrl.observe(d, 0U, 28.0 + 3.0 * double(d), true);
      }
      require(mid_ctrl.select_depth(3U) == 0U, "expected t[0] warmup probe");
      mid_ctrl.observe(0U, 0U, 25.0, true);
      bool saw_t0_refresh = false;
      for (std::uint32_t r = 0U; r < 40U; ++r) {
        require(!mid_ctrl.should_exit(),
                "mid-request stale t[0] falsely triggered should_exit");
        const std::uint32_t d = mid_ctrl.select_depth(3U);
        if (d == 0U) {
          saw_t0_refresh = true;
          mid_ctrl.observe(0U, 0U, 69.0, true);
        } else {
          const std::uint32_t acc = std::min<std::uint32_t>(d, 1U);
          mid_ctrl.observe(d, acc, 73.0 + 3.0 * double(d - 1U), true);
        }
      }
      require(saw_t0_refresh && mid_ctrl.select_depth(3U) >= 1U &&
                  !mid_ctrl.should_exit(),
              "mid-request stale t[0] failed to refresh and resume speculation");
    }

    // Genuine 0% acceptance collapse at pos=2200 MUST still trigger should_exit().
    MtpDepthController random_ctrl(3U, false);
    random_ctrl.on_new_request(2200U);
    for (std::uint32_t r = 0U; r < 80U && !random_ctrl.should_exit(); ++r) {
      const std::uint32_t d = random_ctrl.select_depth(3U);
      const double ms = (d == 0U) ? 65.0 : (73.0 + 4.0 * double(d));
      random_ctrl.observe(d, 0U, ms, true);
    }
    require(random_ctrl.should_exit(),
            "MtpDepthController failed to exit on genuine 0% random collapse");
  }

  // 2) AdaptiveSpecController Qwen4 QSA KV clamping & 30% routed MoE calibration.
  {
    detail::AdaptiveSpecController q4_ctrl(detail::SpecControllerConfig{
        .mode = detail::SpecSearchMode::On,
        .max_draft_tokens = 3,
        .max_slots = 4,
        .hidden_size = 2560,
        .num_layers = 48,
        .full_attn_layers = 12,
        .num_experts = 512,
        .experts_per_token = 10,
        .gpu_cores = 80,
        .is_qwen4_exp = true,
        .qsa_kv_budget = 2048,
    });
    const std::array<detail::SpecSlotQuery, 1> q2k{{{0, 3, 2048}}};
    const std::array<detail::SpecSlotQuery, 1> q32k{{{0, 3, 32768}}};
    const std::array<std::uint32_t, 1> k2{2};
    require(std::abs(q4_ctrl.predict_batch_ms(q2k, k2) -
                     q4_ctrl.predict_batch_ms(q32k, k2)) < 1e-9,
            "qwen4_exp AdaptiveSpecController must clamp QSA KV cost at budget");
  }

  // 3) plan_mtp_forward_memory: priming_cap=1024 on Qwen3.8-Flash-Next @ 256K,
  //    auto-clamped to 512 @ 1M so idx_scores stays <= 512 MiB (no 2 GiB overflow).
  {
    QwenModelConfig q4_cfg;
    q4_cfg.is_qwen4_exp = true;
    q4_cfg.hidden_size = 2560;
    q4_cfg.intermediate_size = 640;
    q4_cfg.shared_expert_intermediate_size = 640;
    q4_cfg.vocab_size = 248320;
    q4_cfg.num_attention_heads = 24;
    q4_cfg.num_key_value_heads = 2;
    q4_cfg.head_dim = 256;
    q4_cfg.num_experts = 512;
    q4_cfg.num_experts_per_token = 10;
    q4_cfg.hc_count = 4;
    q4_cfg.hc_lowrank = 320;
    q4_cfg.indexer_n_heads = 4;
    q4_cfg.indexer_kv_heads = 1;
    q4_cfg.indexer_head_dim = 128;
    q4_cfg.indexer_budget = 2048;
    q4_cfg.indexer_compress_ratio = 4;

    const auto p256k = plan_mtp_forward_memory(q4_cfg, 262144U, true);
    require(p256k.workspace_rows == 1024U,
            "qwen4_exp MTP priming_cap @ 256K must be 1024, got " +
                std::to_string(p256k.workspace_rows));
    require(p256k.largest_buffer_bytes <= (512ULL << 20),
            "qwen4_exp MTP buffer @ 256K exceeded 512 MiB");

    const auto p1m = plan_mtp_forward_memory(q4_cfg, 1048576U, true);
    require(p1m.workspace_rows == 512U,
            "qwen4_exp MTP priming_cap @ 1M must clamp to 512, got " +
                std::to_string(p1m.workspace_rows));
    require(p1m.largest_buffer_bytes <= (512ULL << 20),
            "qwen4_exp MTP buffer @ 1M exceeded 512 MiB");
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 3, "expected <qwen4_fixture_dir> <metallib_dir>");
    const std::filesystem::path fixture_dir(argv[1]);
    const std::filesystem::path libraries(argv[2]);

    test_delegated_prefill_and_packed_batch_gate(fixture_dir, libraries,
                                                 "resident");
    test_delegated_prefill_and_packed_batch_gate(fixture_dir, libraries,
                                                 "mmap");
    test_direct_advance_batch_safe(fixture_dir, libraries);
    test_engine_concurrency_matrix(fixture_dir, libraries, /*use_mtp=*/false,
                                   "resident");
    test_engine_concurrency_matrix(fixture_dir, libraries, /*use_mtp=*/true,
                                   "resident");
    test_engine_concurrency_matrix(fixture_dir, libraries, /*use_mtp=*/true,
                                   "mmap");
    test_miv_default_toml_b4_512_affine4_and_controls(fixture_dir, libraries);
    test_wave2b_async_pipes_cap5_and_tdom(fixture_dir, libraries);
    test_wave2b_mtp_depth_spec_and_priming_plan();

    std::cout << "qwen4_concurrency_tests: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "qwen4_concurrency_tests FAILED: " << error.what() << '\n';
    return 1;
  }
}
