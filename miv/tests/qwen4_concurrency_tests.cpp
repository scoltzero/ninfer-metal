#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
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
#include "omlx_m5/qwen_forward.h"
#include "../src/native_backend.h"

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

    std::cout << "qwen4_concurrency_tests: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "qwen4_concurrency_tests FAILED: " << error.what() << '\n';
    return 1;
  }
}
